//! Shared Qwen3.5 / Qwen3-ASR / Qwen4 runtime row-packet & MTP adapter.
use crate::{
    CreateRequest, CreatedPlan,
    adapter::Adapter,
    artifact::Result,
    execution::{BufferView, Invocation},
    model::{Manifest, Operation},
    packet::{Operands, append, append_with_operands},
    ple::PleInputs,
};
use orinfer_model_sdk::{architecture::BatchSegment, packet};
use std::collections::{BTreeMap, BTreeSet};

const CAPACITY: usize = 4096;
const LANES: usize = 128;

const QWEN35_PACKET_COLUMNS: &[&str] = &[
    "Input",
    "Token",
    "TokenStatus",
    "Logits",
    "Step",
    "Positions",
    "SeqLength",
    "SegmentLength",
    "LastIndex",
    "Requests",
    "MRopePositions",
    "Features",
    "FeatureIndex",
    "AudioFeatures",
    "AudioFeatureIndex",
    "MtpTargetHidden",
];

const QWEN4_PACKET_COLUMNS: &[&str] = &[
    "Input",
    "Token",
    "TokenStatus",
    "Logits",
    "Step",
    "Positions",
    "SeqLength",
    "SegmentLength",
    "LastIndex",
    "Requests",
    "MRopePositions",
    "Features",
    "FeatureIndex",
    "PleInput",
    "MtpTargetHidden",
];

const QWEN35_DEFAULT_COMMIT_COLUMNS: &[&str] = &[
    "VerifyK",
    "VerifyG",
    "VerifyUpdate",
    "AcceptedInputs",
    "SegmentLength",
    "State",
    "HistoryPrefixes",
    "History",
];

struct QwenRowSpec {
    prefix: &'static str,
    label: &'static str,
    packet_columns: &'static [&'static str],
    has_ple: bool,
    has_hc_head_mix: bool,
    decode_private_non_gdn: bool,
    filter_append_operands: bool,
    allow_mixed_decode_parallel: bool,
    support_warm_head: bool,
    mtp_draft:
        fn(&Manifest, &[BatchSegment], packet::BatchOperation, bool) -> Result<packet::BatchPlan>,
    mtp_commit: fn(&Manifest, &[BatchSegment], bool) -> Result<packet::BatchPlan>,
}

static QWEN35_SPEC: QwenRowSpec = QwenRowSpec {
    prefix: "qwen_rows",
    label: "Qwen",
    packet_columns: QWEN35_PACKET_COLUMNS,
    has_ple: false,
    has_hc_head_mix: false,
    decode_private_non_gdn: false,
    filter_append_operands: false,
    allow_mixed_decode_parallel: false,
    support_warm_head: false,
    mtp_draft: qwen35_mtp_draft,
    mtp_commit: qwen35_mtp_commit,
};

static QWEN4_SPEC: QwenRowSpec = QwenRowSpec {
    prefix: "qwen4_rows",
    label: "Qwen4",
    packet_columns: QWEN4_PACKET_COLUMNS,
    has_ple: true,
    has_hc_head_mix: true,
    decode_private_non_gdn: true,
    filter_append_operands: true,
    allow_mixed_decode_parallel: true,
    support_warm_head: true,
    mtp_draft: qwen4_mtp_draft,
    mtp_commit: qwen4_mtp_commit,
};

fn head_capacity(m: &Manifest) -> usize {
    m.buffers
        .iter()
        .find(|b| b.name == "HeadHidden")
        .and_then(|b| b.shape.first())
        .copied()
        .unwrap_or(LANES)
}

fn private_roles(m: &Manifest) -> Vec<Option<String>> {
    let Some(layout) = m.batch_layout.as_ref() else {
        return Vec::new();
    };
    let buffers: BTreeSet<_> = m.buffers.iter().map(|b| b.name.as_str()).collect();
    (0..layout.layers.len())
        .flat_map(|layer| {
            let buffers = &buffers;
            layout.state_columns.iter().map(move |column| {
                let per_layer = format!("L{layer}_{column}");
                if buffers.contains(per_layer.as_str()) {
                    Some(per_layer)
                } else {
                    buffers.contains(column.as_str()).then(|| column.clone())
                }
            })
        })
        .collect()
}

pub(crate) fn create(request: CreateRequest) -> Result<crate::registry::Built> {
    let is_qwen4 = request.architecture == "qwen4";
    let spec = if is_qwen4 { &QWEN4_SPEC } else { &QWEN35_SPEC };
    let ple = if is_qwen4 {
        Some(PleInputs::open(
            &request.model_root,
            request.metadata.input_assets.as_ref(),
            request.verify_weights,
        )?)
    } else {
        None
    };
    Ok(QwenRowAdapter::build(
        spec,
        request.metadata,
        request.operands,
        request.expert_banks,
        ple,
    ))
}

struct QwenRowAdapter {
    spec: &'static QwenRowSpec,
    manifest: Manifest,
    private_roles: Vec<Option<String>>,
    packet_col_roles: Vec<Option<String>>,
    verify_roles: Vec<Option<String>>,
    operands: Operands,
    ple: Option<PleInputs>,
}

impl QwenRowAdapter {
    fn build(
        spec: &'static QwenRowSpec,
        mut metadata: Manifest,
        operands: Operands,
        expert_banks: Vec<orinfer_model_sdk::architecture::ExpertBank>,
        ple: Option<PleInputs>,
    ) -> crate::registry::Built {
        if metadata
            .programs
            .contains_key(&format!("{}/packet/begin", spec.prefix))
            && !metadata.batch_profiles.is_empty()
            && !metadata.batch_profiles.contains(&1)
        {
            metadata.batch_profiles.insert(0, 1);
        }
        let names: BTreeSet<_> = metadata.buffers.iter().map(|b| b.name.as_str()).collect();
        let packet_col_roles = spec
            .packet_columns
            .iter()
            .map(|name| names.contains(name).then(|| (*name).to_owned()))
            .collect();
        let verify_roles = metadata
            .mtp
            .as_ref()
            .and_then(|s| s.verification_table.as_ref())
            .zip(metadata.batch_layout.as_ref())
            .map(|(table, layout)| {
                crate::packet::layer_roles(
                    &metadata,
                    layout.layers.len(),
                    &table.columns,
                    |role, layer| [format!("L{layer}_{role}"), role.to_owned()],
                )
            })
            .unwrap_or_default();
        let adapter = Self {
            spec,
            private_roles: private_roles(&metadata),
            packet_col_roles,
            verify_roles,
            manifest: metadata.clone(),
            operands,
            ple,
        };
        (
            Box::new(adapter),
            CreatedPlan {
                metadata,
                expert_banks,
            },
        )
    }

    fn state_bindings(&self, segments: &[BatchSegment]) -> packet::StateBindings {
        let decoders: Vec<_> = segments.iter().filter(|s| s.tokens == 1).cloned().collect();
        let begin_key = format!("{}/packet/begin", self.spec.prefix);
        if self.manifest.programs.contains_key(&begin_key) {
            let mut bindings =
                crate::packet::private_bindings(&decoders, LANES, &self.private_roles);
            bindings.extend(crate::packet::private_bindings(
                &decoders,
                LANES,
                &self.packet_col_roles,
            ));
            bindings
        } else {
            crate::packet::private_bindings(&decoders, decoders.len(), &self.private_roles)
        }
    }

    fn append_private(
        &self,
        out: &mut Vec<Invocation>,
        program: &str,
        rows: usize,
        owner: Option<usize>,
        views: &BTreeMap<String, BufferView>,
    ) -> Result<()> {
        let filter = self.spec.filter_append_operands.then_some(&self.operands);
        append_with_operands(&self.manifest, out, program, rows, owner, views, filter)
    }

    fn packet(
        &self,
        segments: &[BatchSegment],
        prefills: Option<usize>,
        include_plan: bool,
    ) -> Result<packet::BatchPlan> {
        let m = &self.manifest;
        let prefix = self.spec.prefix;
        let ordered: Vec<_> = if prefills.is_none() {
            segments
                .iter()
                .filter(|s| s.tokens == 1)
                .chain(segments.iter().filter(|s| s.tokens != 1))
                .cloned()
                .collect()
        } else {
            segments.to_vec()
        };
        let segments = ordered.as_slice();
        let rows = crate::packet::Rows::packet(segments, LANES, CAPACITY)?;
        let total = rows.total;
        let verified = |lane: usize| prefills.is_some_and(|n| lane >= n);
        let decode_only = self.spec.allow_mixed_decode_parallel
            && prefills.is_some_and(|n| n > 0 && segments[..n].iter().all(|s| s.tokens == 1));
        let decoders = segments.iter().take_while(|s| s.tokens == 1).count();
        let parallel = (prefills.is_none() || decode_only) && decoders > 0;
        let causal = prefills.and_then(|_| m.mtp.as_ref()?.verification_table.as_ref());
        let mut causal_groups = BTreeMap::<&str, Vec<BatchSegment>>::new();
        if let Some(table) = causal {
            for segment in &segments[prefills.unwrap()..] {
                let program = if table.attention.is_empty() {
                    ""
                } else {
                    table
                        .attention
                        .iter()
                        .find(|choice| {
                            (choice.min_tokens..=choice.max_tokens).contains(&segment.tokens)
                        })
                        .ok_or("Missing causal attention selection")?
                        .program
                        .as_str()
                };
                causal_groups
                    .entry(program)
                    .or_default()
                    .push(BatchSegment {
                        slot: segment.slot,
                        tokens: segment.tokens,
                    });
            }
        }
        let packet_bindings = || {
            if causal.is_some() {
                let verified_segs: Vec<_> = causal_groups.values().flatten().cloned().collect();
                let mut bindings = crate::packet::private_bindings(
                    &verified_segs,
                    verified_segs.len(),
                    &self.verify_roles,
                );
                if parallel {
                    bindings.extend(self.state_bindings(&segments[..decoders]));
                }
                bindings
            } else if prefills.is_none() {
                self.state_bindings(segments)
            } else {
                vec![]
            }
        };
        let heads = crate::packet::Rows::new(
            segments
                .iter()
                .enumerate()
                .map(|(lane, s)| if verified(lane) { s.tokens } else { 1 }),
            head_capacity(m),
        )?;
        let head_rows = heads.total;
        if segments.iter().enumerate().any(|(lane, s)| {
            verified(lane)
                && !m
                    .mtp
                    .as_ref()
                    .is_some_and(|spec| spec.batch_verification_tokens.contains(&s.tokens))
        }) {
            return Err(format!("Invalid {} verification rows", self.spec.label));
        }
        if !include_plan {
            return Ok((vec![], packet_bindings()));
        }
        let layout = m
            .batch_layout
            .as_ref()
            .ok_or_else(|| format!("Missing {} row arena", self.spec.label))?;
        let packet_begin = format!("{prefix}/packet/begin");
        let packet = parallel && m.programs.contains_key(&packet_begin);
        let (mut out, mut views) = (Vec::new(), Vec::new());
        let empty = BTreeMap::new();
        if packet {
            append(m, &mut out, &packet_begin, decoders, None, &empty)?;
        }
        for (lane, segment) in segments.iter().enumerate() {
            let v = crate::packet::views(
                rows.starts[lane],
                layout
                    .row_strides
                    .iter()
                    .map(|(name, &stride)| (name.as_str(), stride)),
            )?;
            if packet && lane < decoders {
                views.push(v);
                continue;
            }
            if segment.tokens == 1 {
                out.push(Invocation {
                    operation: Operation::Copy {
                        source: m.token.clone(),
                        destination: m.input.clone(),
                        bytes: 4,
                    },
                    sequence: Some(segment.slot),
                    launch: None,
                    views: BTreeMap::new(),
                });
            }
            self.append_private(
                &mut out,
                &format!("{prefix}/begin"),
                segment.tokens,
                Some(segment.slot),
                &v,
            )?;
            views.push(v);
        }
        for (layer, layer_type) in layout.layers.iter().enumerate() {
            if self.spec.has_ple && layer == 1 {
                append(
                    m,
                    &mut out,
                    &format!("{prefix}/layer1/ple_shared"),
                    total,
                    None,
                    &empty,
                )?;
                if parallel {
                    append(
                        m,
                        &mut out,
                        &format!("{prefix}/state/layer1/ple"),
                        decoders,
                        None,
                        &empty,
                    )?;
                }
                if causal.is_some() {
                    append(
                        m,
                        &mut out,
                        &format!("{prefix}/verify_state/layer1/ple"),
                        segments.len() - prefills.unwrap(),
                        None,
                        &empty,
                    )?;
                }
                for (lane, (segment, v)) in
                    segments
                        .iter()
                        .zip(&views)
                        .enumerate()
                        .filter(|(lane, (s, _))| {
                            (!parallel || s.tokens != 1) && !(causal.is_some() && verified(*lane))
                        })
                {
                    let prog = if verified(lane) {
                        format!("{prefix}/verify/layer1/ple_private")
                    } else {
                        format!("{prefix}/layer1/ple_private")
                    };
                    self.append_private(&mut out, &prog, segment.tokens, Some(segment.slot), v)?;
                }
            }
            append(
                m,
                &mut out,
                &format!("{prefix}/layer{layer}/pre"),
                total,
                None,
                &empty,
            )?;
            if parallel {
                append(
                    m,
                    &mut out,
                    &format!("{prefix}/state/layer{layer}"),
                    decoders,
                    None,
                    &empty,
                )?;
            }
            if let Some(table) = causal {
                append(
                    m,
                    &mut out,
                    &format!("{prefix}/verify_state/layer{layer}"),
                    segments.len() - prefills.unwrap(),
                    None,
                    &empty,
                )?;
                if layer_type != "linear_attention" && !table.attention.is_empty() {
                    let stride = layout.layers.len() * table.columns.len() * 8;
                    let mut first = 0;
                    for (program, group) in &causal_groups {
                        let view = BTreeMap::from([(
                            table.buffer.clone(),
                            BufferView {
                                buffer: table.buffer.clone(),
                                offset: first * stride,
                            },
                        )]);
                        append(
                            m,
                            &mut out,
                            &format!("{prefix}/verify_state/layer{layer}/{program}"),
                            group.len(),
                            None,
                            &view,
                        )?;
                        first += group.len();
                    }
                }
            }
            for (lane, (segment, v)) in
                segments
                    .iter()
                    .zip(&views)
                    .enumerate()
                    .filter(|(lane, (s, _))| {
                        (!parallel || s.tokens != 1) && !(causal.is_some() && verified(*lane))
                    })
            {
                let prog = if verified(lane) {
                    format!("{prefix}/verify/layer{layer}/private")
                } else if self.spec.decode_private_non_gdn
                    && segment.tokens == 1
                    && layer_type != "linear_attention"
                {
                    format!("{prefix}/layer{layer}/private_decode")
                } else {
                    format!("{prefix}/layer{layer}/private")
                };
                self.append_private(&mut out, &prog, segment.tokens, Some(segment.slot), v)?;
            }
            append(
                m,
                &mut out,
                &format!("{prefix}/layer{layer}/post"),
                total,
                None,
                &empty,
            )?;
        }
        if packet {
            append(
                m,
                &mut out,
                &format!("{prefix}/packet/end"),
                decoders,
                None,
                &empty,
            )?;
        }
        let (gather_buf, gather_stride) = if self.spec.has_hc_head_mix {
            ("HeadResidual", layout.hidden * 4 * 2)
        } else {
            ("HeadHidden", layout.hidden * 2)
        };
        for (lane, (segment, v)) in segments.iter().zip(&views).enumerate() {
            if packet && lane < decoders {
                continue;
            }
            self.append_private(
                &mut out,
                &format!("{prefix}/end"),
                segment.tokens,
                Some(segment.slot),
                v,
            )?;
            if m.mtp.is_some() {
                self.append_private(&mut out, "capture", segment.tokens, Some(segment.slot), v)?;
            }
            let mut gather = v.clone();
            gather.insert(
                gather_buf.into(),
                crate::packet::view(gather_buf, heads.starts[lane], gather_stride)?,
            );
            let prog = if verified(lane) {
                format!("{prefix}/verify/gather")
            } else {
                format!("{prefix}/gather")
            };
            self.append_private(&mut out, &prog, segment.tokens, Some(segment.slot), &gather)?;
        }
        if self.spec.has_hc_head_mix {
            append(
                m,
                &mut out,
                &format!("{prefix}/head_mix"),
                head_rows,
                None,
                &empty,
            )?;
        }
        append(
            m,
            &mut out,
            &format!("{prefix}/head"),
            head_rows,
            None,
            &empty,
        )?;
        if packet {
            append(
                m,
                &mut out,
                &format!("{prefix}/packet/outputs"),
                decoders,
                None,
                &empty,
            )?;
        }
        for (lane, segment) in segments.iter().enumerate() {
            if packet && lane < decoders {
                continue;
            }
            let count = if verified(lane) { segment.tokens } else { 1 };
            let v = crate::packet::views(
                heads.starts[lane],
                [("HeadLogits", m.vocab * 4), ("Pairs", 8)],
            )?;
            out.push(Invocation {
                operation: Operation::Copy {
                    source: "HeadLogits".into(),
                    destination: if verified(lane) {
                        m.mtp.as_ref().unwrap().verification_logits.clone()
                    } else {
                        m.logits.clone()
                    },
                    bytes: count * m.vocab * 4,
                },
                sequence: Some(segment.slot),
                launch: None,
                views: v.clone(),
            });
            let prog = if verified(lane) {
                format!("{prefix}/verify/select")
            } else {
                format!("{prefix}/select")
            };
            append(m, &mut out, &prog, count, Some(segment.slot), &v)?;
        }
        Ok((out, packet_bindings()))
    }
}

impl Adapter for QwenRowAdapter {
    fn prefetch_inputs(&self, tokens: &[u32], history: &[u32]) {
        if let Some(ple) = &self.ple {
            ple.prefetch(tokens, history);
        }
    }

    fn warm_inputs(&self) {
        if let Some(ple) = &self.ple {
            ple.warm();
        }
    }

    fn batch_operation(
        &self,
        segments: &[BatchSegment],
        operation: packet::BatchOperation,
        include_plan: bool,
    ) -> Result<packet::BatchPlan> {
        let result = match operation {
            packet::BatchOperation::Ordinary => self.packet(segments, None, include_plan),
            packet::BatchOperation::Verification => self.packet(segments, Some(0), include_plan),
            packet::BatchOperation::MixedRows { prefills }
                if prefills > 0 && usize::from(prefills) < segments.len() =>
            {
                self.packet(segments, Some(usize::from(prefills)), include_plan)
            }
            packet::BatchOperation::Draft
            | packet::BatchOperation::Warm
            | packet::BatchOperation::DraftHead => {
                (self.spec.mtp_draft)(&self.manifest, segments, operation, include_plan)
            }
            packet::BatchOperation::WarmHead if self.spec.support_warm_head => {
                (self.spec.mtp_draft)(&self.manifest, segments, operation, include_plan)
            }
            packet::BatchOperation::Commit => {
                (self.spec.mtp_commit)(&self.manifest, segments, include_plan)
            }
            _ => Err(format!("Unsupported {} packet operation", self.spec.label)),
        }?;
        crate::packet::indirect(&self.manifest, segments, &self.operands, result)
    }

    fn prepare(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Vec<(String, Vec<u8>)>> {
        if let Some(ple) = &self.ple {
            return ple.prepare(program, tokens, history);
        }
        if tokens.is_empty() {
            return Err("Empty Qwen causal segment".into());
        }
        let length =
            u32::try_from(tokens.len()).map_err(|_| "Qwen causal segment length overflow")?;
        let name = if program == "mtp_warm" || program == "mtp_draft" {
            "MtpSegmentLength"
        } else {
            "SegmentLength"
        };
        Ok(vec![(name.into(), length.to_le_bytes().to_vec())])
    }

    fn prepare_batch(
        &self,
        items: &[(&str, &[u32], &[u32])],
    ) -> Result<Vec<Vec<(String, Vec<u8>)>>> {
        if let Some(ple) = &self.ple {
            return ple.prepare_batch(items);
        }
        items
            .iter()
            .map(|&(p, t, h)| self.prepare(p, t, h))
            .collect()
    }

    fn visual(
        &self,
        tokens: &[u32],
        images: &[orinfer_model_sdk::architecture::ImageGrid],
        capacity: usize,
    ) -> Result<(Vec<i32>, Vec<u32>)> {
        crate::vision::layout(
            self.manifest
                .vision
                .as_ref()
                .ok_or("Model has no vision adapter")?,
            tokens,
            images,
            capacity,
        )
    }

    fn batch(&self, segments: &[BatchSegment], include_plan: bool) -> Result<packet::BatchPlan> {
        self.packet(segments, None, include_plan)
    }
}

// --- Runtime MTP packet builders for Qwen3.5 and Qwen4 ---

fn mtp_commit(
    m: &Manifest,
    prefix: &str,
    default_columns: Option<&[&str]>,
    segments: &[BatchSegment],
    include: bool,
) -> Result<packet::BatchPlan> {
    let spec = m.mtp.as_ref().ok_or("Missing Qwen MTP")?;
    let mut owners = BTreeSet::new();
    if !(1..=LANES).contains(&segments.len())
        || segments
            .iter()
            .any(|s| !owners.insert(s.slot) || !spec.batch_verification_tokens.contains(&s.tokens))
    {
        return Err("Invalid Qwen MTP commit packet".into());
    }
    let mut out = vec![];
    if spec.commit_state_table.is_some() {
        let columns: Vec<&str> = match (&spec.verification_table, default_columns) {
            (Some(t), _) => t.columns.iter().map(String::as_str).collect(),
            (None, Some(defaults)) => defaults.to_vec(),
            (None, None) => return Err("Missing verification table".into()),
        };
        let roles = crate::packet::layer_roles(
            m,
            m.batch_layout.as_ref().unwrap().layers.len(),
            &columns,
            |role, layer| [format!("L{layer}_{role}"), role.to_owned()],
        );
        let bindings = crate::packet::private_bindings(segments, segments.len(), &roles);
        if include {
            append(
                m,
                &mut out,
                &format!("{prefix}/commit"),
                segments.len(),
                None,
                &BTreeMap::new(),
            )?;
        }
        return Ok((out, bindings));
    }
    if include {
        for s in segments {
            append(
                m,
                &mut out,
                "restore",
                s.tokens,
                Some(s.slot),
                &BTreeMap::new(),
            )?;
        }
    }
    Ok((out, vec![]))
}

fn qwen35_mtp_commit(
    m: &Manifest,
    segments: &[BatchSegment],
    include: bool,
) -> Result<packet::BatchPlan> {
    mtp_commit(
        m,
        "qwen_rows",
        Some(QWEN35_DEFAULT_COMMIT_COLUMNS),
        segments,
        include,
    )
}

fn qwen4_mtp_commit(
    m: &Manifest,
    segments: &[BatchSegment],
    include: bool,
) -> Result<packet::BatchPlan> {
    mtp_commit(m, "qwen4_rows", None, segments, include)
}

fn mtp_spec_warm_capacity(m: &Manifest) -> usize {
    m.mtp
        .as_ref()
        .map_or(LANES, |s| s.batch_warm_capacity.max(LANES))
}

fn mtp_push_copy(
    out: &mut Vec<Invocation>,
    source: &str,
    destination: &str,
    bytes: usize,
    owner: usize,
    views: &BTreeMap<String, BufferView>,
) {
    out.push(Invocation {
        operation: Operation::Copy {
            source: source.into(),
            destination: destination.into(),
            bytes,
        },
        sequence: Some(owner),
        views: views.clone(),
        launch: None,
    });
}

fn mtp_append_head_and_select(
    m: &Manifest,
    prefix: &str,
    segments: &[BatchSegment],
    out: &mut Vec<Invocation>,
) -> Result<()> {
    append(
        m,
        out,
        &format!("{prefix}/head"),
        segments.len(),
        None,
        &BTreeMap::new(),
    )?;
    for (lane, s) in segments.iter().enumerate() {
        let v = crate::packet::views(lane, [("HeadLogits", m.vocab * 4), ("Pairs", 8)])?;
        mtp_push_copy(out, "HeadLogits", "MtpLogits", m.vocab * 4, s.slot, &v);
        append(m, out, "mtp_select", 1, Some(s.slot), &v)?;
    }
    Ok(())
}

fn mtp_row_views(
    m: &Manifest,
    names: &[&str],
    require_all: bool,
    starts: &[usize],
) -> Result<Vec<BTreeMap<String, BufferView>>> {
    let mut strides = Vec::with_capacity(names.len());
    for &name in names {
        match m.buffers.iter().find(|b| b.name == name) {
            Some(b) => strides.push((
                name,
                b.shape[1..].iter().product::<usize>() * b.dtype.bytes(),
            )),
            None if require_all => return Err("Missing draft row buffer".into()),
            None => {}
        }
    }
    starts
        .iter()
        .map(|&start| {
            crate::packet::views(start, strides.iter().map(|&(name, stride)| (name, stride)))
        })
        .collect()
}

fn qwen35_mtp_draft(
    m: &Manifest,
    segments: &[BatchSegment],
    operation: packet::BatchOperation,
    include: bool,
) -> Result<packet::BatchPlan> {
    let body = operation != packet::BatchOperation::DraftHead;
    let head = operation != packet::BatchOperation::Warm;
    let rows = crate::packet::Rows::packet(
        segments,
        LANES,
        if operation == packet::BatchOperation::Warm {
            mtp_spec_warm_capacity(m)
        } else {
            LANES
        },
    )?;
    let total = rows.total;
    if segments
        .iter()
        .any(|s| operation != packet::BatchOperation::Warm && s.tokens != 1)
    {
        return Err("Invalid Qwen draft packet".into());
    }
    let mut out = vec![];
    if !include {
        return Ok((out, vec![]));
    }
    let empty = BTreeMap::new();
    let hidden = m.batch_layout.as_ref().ok_or("Missing Qwen layout")?.hidden;
    let views = mtp_row_views(
        m,
        &[
            "MtpEmbedding",
            "MtpConcat",
            "MtpHidden",
            "MtpNorm",
            "MtpR0",
            "MtpR1",
            "MtpFullX",
            "MtpFullQ",
            "MtpFullGate",
            "MtpMixer",
            "MtpMix",
            "MtpGateUp",
        ],
        true,
        &rows.starts,
    )?;
    if body {
        for (s, v) in segments.iter().zip(&views) {
            if operation == packet::BatchOperation::Draft {
                mtp_push_copy(&mut out, "MtpToken", "MtpInput", 4, s.slot, &empty);
            }
            let begin = &m.programs["mtp_begin"];
            let begin = if operation == packet::BatchOperation::Draft {
                &begin[1..]
            } else {
                &begin[..]
            };
            let rows = m.row_execution.as_ref().ok_or("Missing draft rows")?;
            let mut calls =
                rows.specialize("mtp_begin", begin, &m.dynamic_batch_kernels, s.tokens)?;
            for call in &mut calls {
                call.sequence = Some(s.slot);
                call.views = v.clone();
            }
            out.extend(calls);
        }
        append(m, &mut out, "mtp_pre", total, None, &empty)?;
        for (s, v) in segments.iter().zip(&views) {
            append(m, &mut out, "mtp_private", s.tokens, Some(s.slot), v)?;
        }
        append(m, &mut out, "mtp_post", total, None, &empty)?;
    }
    for (lane, (s, v)) in segments.iter().zip(&views).enumerate() {
        let hv = crate::packet::views(lane, [("HeadHidden", hidden * 2)])?;
        if body {
            append(m, &mut out, "mtp_advance", s.tokens, Some(s.slot), v)?;
            append(m, &mut out, "mtp_gather", 1, Some(s.slot), v)?;
            mtp_push_copy(
                &mut out,
                "MtpLastHidden",
                "MtpCondition",
                hidden * 2,
                s.slot,
                &empty,
            );
        }
        if head {
            mtp_push_copy(
                &mut out,
                "MtpCondition",
                "HeadHidden",
                hidden * 2,
                s.slot,
                &hv,
            );
        }
    }
    if head {
        mtp_append_head_and_select(m, "qwen_rows", segments, &mut out)?;
    }
    Ok((out, vec![]))
}

fn qwen4_mtp_draft(
    m: &Manifest,
    segments: &[BatchSegment],
    operation: packet::BatchOperation,
    include: bool,
) -> Result<packet::BatchPlan> {
    let body = operation != packet::BatchOperation::DraftHead;
    let head = operation != packet::BatchOperation::Warm;
    let is_warm = matches!(
        operation,
        packet::BatchOperation::Warm | packet::BatchOperation::WarmHead
    );
    let rows = crate::packet::Rows::packet(
        segments,
        LANES,
        if is_warm {
            mtp_spec_warm_capacity(m)
        } else {
            LANES
        },
    )?;
    let total = rows.total;
    if segments.iter().any(|s| !is_warm && s.tokens != 1) {
        return Err("Invalid Qwen4 draft packet".into());
    }
    let mut out = vec![];
    if !include {
        return Ok((out, vec![]));
    }
    let empty = BTreeMap::new();
    let hidden = m
        .batch_layout
        .as_ref()
        .ok_or("Missing Qwen4 layout")?
        .hidden;
    let hc_width = hidden * 4;
    let views = mtp_row_views(
        m,
        &[
            "MtpEmbedding",
            "MtpNormEmb",
            "MtpNormHid",
            "MtpFcEmb",
            "MtpFcHid",
            "MtpHidden",
            "MtpHcNorm",
            "MtpHcInject",
            "MtpNorm",
            "MtpBlockOut",
            "MtpFullQG",
            "MtpFullK",
            "MtpFullV",
            "MtpIndexQK",
            "MtpFullQ",
            "MtpFullGate",
            "MtpIndexQ",
            "MtpSelected",
            "MtpMixerIn",
            "MtpGateUp",
        ],
        false,
        &rows.starts,
    )?;
    if body {
        let rows_exec = m.row_execution.as_ref().ok_or("Missing Qwen4 draft rows")?;
        for (s, v) in segments.iter().zip(&views) {
            if operation == packet::BatchOperation::Draft {
                mtp_push_copy(&mut out, "MtpToken", "MtpInput", 4, s.slot, &empty);
            }
            let begin = &m.programs["mtp_begin_private"];
            let begin = if operation == packet::BatchOperation::Draft {
                &begin[1..]
            } else {
                &begin[..]
            };
            let mut calls = rows_exec.specialize(
                "mtp_begin_private",
                begin,
                &m.dynamic_batch_kernels,
                s.tokens,
            )?;
            for call in &mut calls {
                call.sequence = Some(s.slot);
                call.views = v.clone();
            }
            out.extend(calls);
        }
        append(m, &mut out, "mtp_begin_shared", total, None, &empty)?;
        append(m, &mut out, "mtp_pre", total, None, &empty)?;
        for (s, v) in segments.iter().zip(&views) {
            let private_prog = if operation == packet::BatchOperation::Draft || s.tokens == 1 {
                "mtp_private_draft"
            } else {
                "mtp_private"
            };
            append(m, &mut out, private_prog, s.tokens, Some(s.slot), v)?;
        }
        append(m, &mut out, "mtp_post", total, None, &empty)?;
    }
    let batched_mixer = m
        .buffers
        .iter()
        .find(|b| b.name == "MtpLastResidual")
        .and_then(|b| b.shape.first().copied())
        .is_some_and(|cap| cap >= segments.len())
        && m.dynamic_batch_kernels
            .keys()
            .any(|k| k.starts_with("qwen4_rows/mtp/mixer_norm/rows/"));
    if batched_mixer {
        for (lane, (s, v)) in segments.iter().zip(&views).enumerate() {
            let lv = crate::packet::views(lane, [("MtpLastResidual", hc_width * 2)])?;
            if body {
                append(m, &mut out, "mtp_advance", s.tokens, Some(s.slot), v)?;
                let mut gv = v.clone();
                gv.extend(lv.clone());
                append(m, &mut out, "mtp_gather_only", 1, Some(s.slot), &gv)?;
                mtp_push_copy(
                    &mut out,
                    "MtpLastResidual",
                    "MtpCondition",
                    hc_width * 2,
                    s.slot,
                    &lv,
                );
            } else if head {
                mtp_push_copy(
                    &mut out,
                    "MtpCondition",
                    "MtpLastResidual",
                    hc_width * 2,
                    s.slot,
                    &lv,
                );
            }
        }
        if head {
            append(
                m,
                &mut out,
                "mtp_mixer_shared",
                segments.len(),
                None,
                &empty,
            )?;
            out.push(Invocation {
                operation: Operation::Copy {
                    source: "MtpLastHidden".into(),
                    destination: "HeadHidden".into(),
                    bytes: segments.len() * hidden * 2,
                },
                sequence: None,
                views: empty.clone(),
                launch: None,
            });
        }
    } else {
        for (lane, (s, v)) in segments.iter().zip(&views).enumerate() {
            let hv = crate::packet::views(lane, [("HeadHidden", hidden * 2)])?;
            if body {
                append(m, &mut out, "mtp_advance", s.tokens, Some(s.slot), v)?;
                append(m, &mut out, "mtp_gather", 1, Some(s.slot), v)?;
                mtp_push_copy(
                    &mut out,
                    "MtpLastResidual",
                    "MtpCondition",
                    hc_width * 2,
                    s.slot,
                    &empty,
                );
            }
            if head {
                if !body {
                    let mix_ops = &m.programs["mtp_gather"][1..];
                    let rows_exec = m.row_execution.as_ref().ok_or("Missing Qwen4 draft rows")?;
                    mtp_push_copy(
                        &mut out,
                        "MtpCondition",
                        "MtpLastResidual",
                        hc_width * 2,
                        s.slot,
                        &empty,
                    );
                    let mut calls =
                        rows_exec.specialize("mtp_gather", mix_ops, &m.dynamic_batch_kernels, 1)?;
                    for call in &mut calls {
                        call.sequence = Some(s.slot);
                    }
                    out.extend(calls);
                }
                mtp_push_copy(
                    &mut out,
                    "MtpLastHidden",
                    "HeadHidden",
                    hidden * 2,
                    s.slot,
                    &hv,
                );
            }
        }
    }
    if head {
        mtp_append_head_and_select(m, "qwen4_rows", segments, &mut out)?;
    }
    Ok((out, vec![]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use orinfer_model_sdk::{
        architecture::BatchLayout,
        operators::{
            dynamic::{DynamicBatchKernel, RowArgument, RowExpression},
            rows::RowExecution,
        },
    };

    fn dyn_k(name: &str, capacity: usize) -> DynamicBatchKernel {
        DynamicBatchKernel {
            name: name.into(),
            capacity,
            grid: [
                RowExpression::Rows,
                RowExpression::Constant { value: 1 },
                RowExpression::Constant { value: 1 },
            ],
            arguments: vec![RowArgument {
                index: 0,
                value: RowExpression::Rows,
            }],
        }
    }

    fn qwen_manifest(prefix: &str) -> Manifest {
        let mut m: Manifest = serde_json::from_value(serde_json::json!({
            "schema_version": 2, "target": "sm_87", "model": "test", "chunk_tokens": 4096,
            "max_context": 262144, "vocab": 16, "toolchain": {"t": "1"}, "buffers": [
                {"name": "Input", "dtype": "i32", "shape": [4096], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "Token", "dtype": "i32", "shape": [1], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "TokenStatus", "dtype": "i32", "shape": [1], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "Logits", "dtype": "f32", "shape": [16], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "Step", "dtype": "i32", "shape": [1], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "L0_State", "dtype": "f32", "shape": [4], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "Hidden", "dtype": "f16", "shape": [4096, 8], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "HeadHidden", "dtype": "f16", "shape": [128, 8], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "HeadLogits", "dtype": "f32", "shape": [128, 16], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null},
                {"name": "Pairs", "dtype": "i32", "shape": [128, 2], "layout": "native_contiguous", "alignment": 256, "access": "read_write", "data": null}
            ],
            "reset_buffers": ["Step"], "input": "Input", "token": "Token", "status": "TokenStatus",
            "logits": "Logits", "position": "Step", "weight_bytes": 0, "weight_parameters": 1, "weight_scope": "test"
        }))
        .unwrap();
        m.batch_layout = Some(BatchLayout {
            layers: vec!["linear_attention".into()],
            row_strides: BTreeMap::from([("Hidden".into(), 16)]),
            profiles: BTreeMap::new(),
            hidden: 8,
            segment_tokens: 0,
            state_columns: vec!["State".into(), "Step".into()],
            preparation_programs: BTreeMap::new(),
        });
        let mut programs = BTreeSet::new();
        for suffix in [
            "begin",
            "layer0/pre",
            "state/layer0",
            "layer0/private",
            "layer0/post",
            "end",
            "gather",
            "head",
            "select",
        ] {
            let name = format!("{prefix}/{suffix}");
            m.programs
                .insert(name.clone(), vec![Operation::Kernel { name: name.clone() }]);
            m.dynamic_batch_kernels
                .insert(name.clone(), dyn_k(&name, 4096));
            programs.insert(name);
        }
        m.row_execution = Some(RowExecution {
            capacity: 4096,
            programs,
            program_capacities: BTreeMap::new(),
            variants: BTreeMap::new(),
        });
        m
    }

    #[test]
    fn mixed_packet_reorders_decoders_first_and_binds_private_state() {
        let m = qwen_manifest("qwen_rows");
        let (adapter, _) =
            QwenRowAdapter::build(&QWEN35_SPEC, m, Operands::default(), vec![], None);
        let segments = [
            BatchSegment { slot: 9, tokens: 3 },
            BatchSegment { slot: 2, tokens: 1 },
            BatchSegment { slot: 5, tokens: 1 },
        ];
        let (plan, bindings) = adapter.batch(&segments, true).unwrap();
        // Decoders (slots 2 and 5) are reordered before the 3-token prefill (slot 9).
        assert_eq!(
            bindings,
            vec![
                Some((2, "L0_State".into())),
                Some((2, "Step".into())),
                Some((5, "L0_State".into())),
                Some((5, "Step".into())),
            ]
        );
        // Shared pre/post run over all 5 rows; parallel decoder state runs over 2 lanes.
        let pre = plan
            .iter()
            .find(|c| matches!(&c.operation, Operation::Kernel { name } if name == "qwen_rows/layer0/pre"))
            .unwrap();
        assert_eq!(pre.launch.as_ref().unwrap().arguments, [(0, 5)]);
        let state = plan
            .iter()
            .find(|c| matches!(&c.operation, Operation::Kernel { name } if name == "qwen_rows/state/layer0"))
            .unwrap();
        assert_eq!(state.launch.as_ref().unwrap().arguments, [(0, 2)]);
        // Private layer op runs only for the 3-token prefill segment at row offset 2.
        let private: Vec<_> = plan
            .iter()
            .filter(|c| matches!(&c.operation, Operation::Kernel { name } if name == "qwen_rows/layer0/private"))
            .collect();
        assert_eq!(private.len(), 1);
        assert_eq!(private[0].sequence, Some(9));
        assert_eq!(private[0].views["Hidden"].offset, 2 * 16);
    }

    #[test]
    fn prepare_writes_segment_length_for_target_and_mtp() {
        let m = qwen_manifest("qwen_rows");
        let (adapter, _) =
            QwenRowAdapter::build(&QWEN35_SPEC, m, Operands::default(), vec![], None);
        assert_eq!(
            adapter.prepare("prefill", &[1, 2, 3], &[]).unwrap(),
            vec![("SegmentLength".into(), 3u32.to_le_bytes().to_vec())]
        );
        assert_eq!(
            adapter.prepare("mtp_warm", &[1, 2], &[]).unwrap(),
            vec![("MtpSegmentLength".into(), 2u32.to_le_bytes().to_vec())]
        );
        assert!(adapter.prepare("prefill", &[], &[]).is_err());
    }

    #[test]
    fn packet_adapter_advertises_single_row_batch_profile() {
        let mut m = qwen_manifest("qwen_rows");
        m.batch_profiles = vec![128];
        m.programs.insert("qwen_rows/packet/begin".into(), vec![]);
        let (_, created) =
            QwenRowAdapter::build(&QWEN35_SPEC, m, Operands::default(), vec![], None);
        assert_eq!(created.metadata.batch_profiles, vec![1, 128]);
    }
}
