//! Native Qwen4 MTP Layer 0 (QSA + E8P-Q4 MoE + HC) and exact-prefix commit.
use super::*;

pub(super) fn register(m: &mut Manifest) -> Result<()> {
    let Some(spec) = m.mtp.as_ref() else {
        return Ok(());
    };
    if spec.draft_program != "mtp_draft"
        || !spec.commit_always
        || !spec.shared_verification_state
        || spec.position != "MtpStep"
        || spec.target_length != "SeqLength"
        || spec.accepted_inputs != "AcceptedInputs"
        || spec.hidden_ring.as_deref() != Some("MtpTargetHidden")
        || spec.draft_snapshot_program.as_deref() != Some("mtp_snapshot")
        || spec.draft_restore_program.as_deref() != Some("mtp_restore_draft")
        || spec.warm_plans.len() != 1
        || !matches!(spec.warm_plans[0].tokens, 512 | 1024 | 2048 | 4096)
        || spec.warm_plans[0].min_tokens != 1
        || spec.verification_plans.len() != 1
        || !(8..=24).contains(&spec.verification_plans[0].tokens)
        || spec.verification_plans[0].min_tokens != 2
    {
        return Err("Unsupported Qwen4 compact MTP contract".into());
    }
    let warm_max = spec.warm_plans[0].tokens;
    let verify_max = spec.verification_plans[0].tokens;
    let layout = m.batch_layout.as_ref().ok_or("Missing Qwen4 layout")?;
    let hidden = layout.hidden;
    let hc_width = hidden * 4;
    let has_vision = m.vision.is_some();
    let has_expanded = m.buffers.iter().any(|b| b.name == "MoeExpanded");
    let has_planes = m.buffers.iter().any(|b| b.name == "MoeLow");
    let has_cold = m.buffers.iter().any(|b| b.name == "MoeColdTileCount");

    let mut begin_private = vec!["gather", "prepare", "embedding"];
    if has_vision {
        begin_private.push("overlay");
    }
    begin_private.push("norm_hid");
    let begin_shared = ["norm_emb", "fc_emb", "fc_hid", "fuse"];
    let mut begin_names = vec!["gather", "prepare", "embedding"];
    if has_vision {
        begin_names.push("overlay");
    }
    begin_names.extend(["norm_emb", "norm_hid", "fc_emb", "fc_hid", "fuse"]);

    let pre_names = [
        "hc_norm",
        "hc_inject",
        "hc_down",
        "hc_up",
        "quant",
        "q",
        "k",
        "v",
        "idx_qk",
    ];
    let qsa_warm_names = [
        "index_query",
        "index_compress",
        "index_pending",
        "index_scores",
        "select_partial",
        "select_merge",
        "qk_norm",
        "kv_store",
        "sparse_attn",
        "sparse_merge",
    ];
    let qsa_draft_names = [
        "index_query",
        "index_compress",
        "index_pending",
        "index_scores_draft",
        "select_partial_draft",
        "select_merge_draft",
        "qk_norm",
        "kv_store",
        "sparse_attn",
        "sparse_merge",
    ];
    let post_names = post_op_names(has_expanded, has_planes, has_cold);

    let mut warm = kernels("qwen4_rows/mtp", &begin_names);
    warm.extend(kernels("qwen4_rows/mtp/pre", &pre_names));
    warm.extend(kernels("qwen4_rows/mtp", &qsa_warm_names));
    warm.extend(kernels("qwen4_rows/mtp/post", &post_names));
    warm.extend(kernels("qwen4_rows/mtp", &["advance"]));

    let mut head = kernels(
        "qwen4_rows/mtp",
        &["gather_last", "mixer_norm", "mixer_down", "mixer_up"],
    );
    head.push(Operation::Copy {
        source: "MtpLastResidual".into(),
        destination: "MtpCondition".into(),
        bytes: hc_width * 2,
    });
    head.push(Operation::Copy {
        source: "MtpLastHidden".into(),
        destination: "HeadHidden".into(),
        bytes: hidden * 2,
    });
    head.extend(m.programs["qwen4_rows/head_last"].clone());
    head.push(Operation::Copy {
        source: "HeadLogits".into(),
        destination: "MtpLogits".into(),
        bytes: m.vocab * 4,
    });
    head.extend(kernels("qwen4_rows/mtp", &["selection"]));

    let mut draft = vec![Operation::Copy {
        source: "MtpToken".into(),
        destination: "MtpInput".into(),
        bytes: 4,
    }];
    // Skip "gather" on draft: MtpCondition already contains the previous 4-stream residual.
    draft.extend(kernels("qwen4_rows/mtp", &begin_names[1..]));
    draft.extend(kernels("qwen4_rows/mtp/pre", &pre_names));
    draft.extend(kernels("qwen4_rows/mtp", &qsa_draft_names));
    draft.extend(kernels("qwen4_rows/mtp/post", &post_names));
    draft.extend(kernels("qwen4_rows/mtp", &["advance"]));
    draft.extend(head.clone());

    m.programs.insert("mtp_warm".into(), warm);
    m.programs.insert("mtp_head".into(), head);
    m.programs.insert("mtp_draft".into(), draft);
    m.programs
        .insert("capture".into(), kernels("qwen4_rows/capture", &["hidden"]));
    for (program, source, destination) in [
        ("mtp_snapshot", "MtpPending", "MtpPendingSaved"),
        ("mtp_restore_draft", "MtpPendingSaved", "MtpPending"),
    ] {
        m.programs.insert(
            program.into(),
            vec![Operation::Copy {
                source: source.into(),
                destination: destination.into(),
                bytes: 4 * 128 * 2,
            }],
        );
    }

    let mut verify = m.programs["qwen4_rows/begin"].clone();
    let mut restore = vec![];
    let layers = m.batch_layout.as_ref().unwrap().layers.clone();
    for (layer, kind) in layers.iter().enumerate() {
        if layer == 1 {
            verify.extend(m.programs["qwen4_rows/layer1/ple_shared"].clone());
            let ple_verify = kernels(
                "qwen4_rows/verify/layer1",
                &["ple_prefix", "ple_conv", "ple_history", "ple_add"],
            );
            m.programs.insert(
                "qwen4_rows/verify/layer1/ple_private".into(),
                ple_verify.clone(),
            );
            verify.extend(ple_verify);
            restore.extend(kernels("qwen4_rows/restore/layer1", &["ple_history"]));
        }
        verify.extend(m.programs[&format!("qwen4_rows/layer{layer}/pre")].clone());
        let mut private = if kind == "linear_attention" {
            let mut ops = kernels(&format!("qwen4_rows/layer{layer}/private"), &["gates"]);
            ops.extend(kernels(
                &format!("qwen4_rows/verify/layer{layer}"),
                &["history"],
            ));
            ops.extend(kernels(
                &format!("qwen4_rows/layer{layer}/private"),
                &["conv"],
            ));
            if super::deferred_gdn(m) {
                ops.extend(kernels(
                    &format!("qwen4_rows/layer{layer}/private"),
                    &["recurrent_materialize"],
                ));
            }
            ops.extend(kernels(
                &format!("qwen4_rows/verify/layer{layer}"),
                &["recurrent", "factors"],
            ));
            ops.extend(kernels(
                &format!("qwen4_rows/layer{layer}/private"),
                &["gated_norm"],
            ));
            restore.extend(kernels(
                &format!("qwen4_rows/restore/layer{layer}"),
                &["state", "history"],
            ));
            ops
        } else {
            let ops = kernels(
                &format!("qwen4_rows/verify/layer{layer}"),
                &[
                    "index_query",
                    "index_compress",
                    "pending_prefix",
                    "index_pending",
                    "index_scores",
                    "select_partial",
                    "select_merge",
                    "qk_norm",
                    "kv_store",
                    "sparse_attn",
                    "sparse_merge",
                ],
            );
            restore.extend(kernels(
                &format!("qwen4_rows/restore/layer{layer}"),
                &["pending"],
            ));
            ops
        };
        m.programs.insert(
            format!("qwen4_rows/verify/layer{layer}/private"),
            private.clone(),
        );
        verify.append(&mut private);
        verify.extend(m.programs[&format!("qwen4_rows/layer{layer}/post")].clone());
    }
    verify.extend(m.programs["qwen4_rows/end"].clone());
    verify.extend(kernels("qwen4_rows/verify", &["gather_all"]));
    verify.extend(m.programs["qwen4_rows/head_mix"].clone());
    verify.extend(m.programs["qwen4_rows/head"].clone());
    verify.extend(kernels("qwen4_rows/verify", &["logits", "selections"]));
    m.programs.insert("verify".into(), verify);
    m.programs.insert("restore".into(), restore);
    m.programs.insert(
        "qwen4_rows/verify/gather".into(),
        kernels("qwen4_rows/verify", &["gather_all"]),
    );
    m.programs.insert(
        "qwen4_rows/verify/select".into(),
        kernels("qwen4_rows/verify", &["selections"]),
    );

    m.programs
        .insert("mtp_begin".into(), kernels("qwen4_rows/mtp", &begin_names));
    m.programs.insert(
        "mtp_begin_private".into(),
        kernels("qwen4_rows/mtp", &begin_private),
    );
    m.programs.insert(
        "mtp_begin_shared".into(),
        kernels("qwen4_rows/mtp", &begin_shared),
    );
    m.programs.insert(
        "mtp_gather_only".into(),
        kernels("qwen4_rows/mtp", &["gather_last"]),
    );
    m.programs.insert(
        "mtp_mixer_shared".into(),
        kernels("qwen4_rows/mtp", &["mixer_norm", "mixer_down", "mixer_up"]),
    );
    m.programs
        .insert("mtp_pre".into(), kernels("qwen4_rows/mtp/pre", &pre_names));
    m.programs.insert(
        "mtp_private".into(),
        kernels("qwen4_rows/mtp", &qsa_warm_names),
    );
    m.programs.insert(
        "mtp_private_draft".into(),
        kernels("qwen4_rows/mtp", &qsa_draft_names),
    );
    m.programs.insert(
        "mtp_post".into(),
        kernels("qwen4_rows/mtp/post", &post_names),
    );
    m.programs.insert(
        "mtp_advance".into(),
        kernels("qwen4_rows/mtp", &["advance"]),
    );
    m.programs.insert(
        "mtp_gather".into(),
        kernels(
            "qwen4_rows/mtp",
            &["gather_last", "mixer_norm", "mixer_down", "mixer_up"],
        ),
    );
    m.programs.insert(
        "mtp_select".into(),
        kernels("qwen4_rows/mtp", &["selection"]),
    );

    let mut batch_programs: Vec<String> = m
        .programs
        .keys()
        .filter(|name| name.starts_with("mtp_") || name.starts_with("qwen4_rows/verify/"))
        .cloned()
        .collect();

    let commit_table = m.mtp.as_ref().and_then(|s| s.verification_table.as_ref());
    let table_name = commit_table
        .map_or("Qwen4CommitPointers", |t| t.buffer.as_str())
        .to_owned();
    if let Some(table) = m.buffers.iter().find(|b| b.name == table_name) {
        let col_count = commit_table.map_or(11, |t| t.columns.len());
        if table.dtype != Dtype::U64 || table.shape != [LANES * layers.len() * col_count] {
            return Err("Invalid Qwen4 commit address table".into());
        }
        let mut operations = vec![];
        for (layer, kind) in layers.iter().enumerate() {
            if layer == 1 {
                operations.extend(kernels("qwen4_rows/commit/layer1", &["ple_history"]));
            }
            if kind == "linear_attention" {
                operations.extend(kernels(
                    &format!("qwen4_rows/commit/layer{layer}"),
                    &["state", "history"],
                ));
            } else {
                operations.extend(kernels(
                    &format!("qwen4_rows/commit/layer{layer}"),
                    &["pending"],
                ));
            }
        }
        m.programs.insert("qwen4_rows/commit".into(), operations);
        batch_programs.push("qwen4_rows/commit".into());
    }

    let deferred = super::deferred_gdn(m);
    let spec = m.mtp.as_mut().unwrap();
    spec.batch_verification_tokens = (2..=verify_max).collect();
    spec.mixed_verification_tokens = spec.batch_verification_tokens.clone();
    spec.batch_draft_profiles = vec![LANES];
    spec.batch_commit = true;
    spec.commit_state_table = m
        .buffers
        .iter()
        .find(|b| b.name == table_name)
        .map(|b| b.name.clone());
    spec.batch_warm = true;
    spec.batch_warm_capacity = m
        .buffers
        .iter()
        .find(|b| b.name == "MtpHidden")
        .and_then(|b| b.shape.first())
        .copied()
        .unwrap_or(LANES);
    spec.batch_programs = batch_programs;

    if let Some(table) = &spec.verification_table {
        if table.columns.is_empty()
            || table.columns.iter().collect::<BTreeSet<_>>().len() != table.columns.len()
            || !m.buffers.iter().any(|b| {
                b.name == table.buffer
                    && b.dtype == Dtype::U64
                    && b.shape == [LANES * layers.len() * table.columns.len()]
            })
            || !m
                .buffers
                .iter()
                .any(|b| b.name == table.row_offset && b.dtype == Dtype::I32 && b.shape == [1])
        {
            return Err("Invalid Qwen4 causal verification pointer table".into());
        }
        for (layer, kind) in layers.iter().enumerate() {
            if layer == 1 {
                let program = "qwen4_rows/verify_state/layer1/ple".to_owned();
                m.programs.insert(
                    program.clone(),
                    kernels(
                        &program,
                        &["ple_prefix", "ple_conv", "ple_history", "ple_add"],
                    ),
                );
                spec.batch_programs.push(program);
            }
            let names: Vec<&str> = if kind == "linear_attention" {
                let mut names = vec!["gates", "history", "conv"];
                if table.deferred != deferred {
                    names.push("recurrent_materialize");
                }
                names.extend(["recurrent", "factors", "gated_norm"]);
                names
            } else {
                vec![
                    "index_query",
                    "index_compress",
                    "pending_prefix",
                    "index_pending",
                    "index_scores",
                    "select_partial",
                    "select_merge",
                    "qk_norm",
                    "kv_store",
                    "sparse_attn",
                    "sparse_merge",
                ]
            };
            let program = format!("qwen4_rows/verify_state/layer{layer}");
            m.programs
                .insert(program.clone(), kernels(&program, &names));
            spec.batch_programs.push(program);
        }
    }

    let kv = m.kv_cache.as_mut().ok_or("Missing Qwen4 MTP KV storage")?;
    for (name, position, tokens, length, score_bufs) in [
        (
            "mtp_warm",
            "MtpStep",
            warm_max,
            Some("MtpSegmentLength"),
            &["DraftIndexScores", "DraftM1IndexScores"][..],
        ),
        ("mtp_draft", "MtpStep", 1, None, &["DraftM1IndexScores"][..]),
        (
            "verify",
            "Step",
            verify_max,
            Some("SegmentLength"),
            &["VerifyIndexScores"][..],
        ),
    ] {
        let mut buffers: Vec<String> = kv
            .buffers
            .keys()
            .filter(|n| n.starts_with("Mtp") == position.starts_with("Mtp"))
            .cloned()
            .collect();
        for &score_buf in score_bufs {
            if kv.prefill_workspace.contains_key(score_buf) {
                buffers.push(score_buf.into());
            }
        }
        kv.growth.insert(
            name.into(),
            KvGrowth {
                position: position.into(),
                tokens,
                length: length.map(str::to_owned),
                buffers,
            },
        );
    }
    Ok(())
}

pub(super) fn commit(
    m: &Manifest,
    segments: &[BatchSegment],
    include: bool,
) -> Result<packet::BatchPlan> {
    let spec = m.mtp.as_ref().ok_or("Missing Qwen4 MTP")?;
    let mut owners = BTreeSet::new();
    if !(1..=LANES).contains(&segments.len())
        || segments
            .iter()
            .any(|s| !owners.insert(s.slot) || !spec.batch_verification_tokens.contains(&s.tokens))
    {
        return Err("Invalid Qwen4 MTP commit packet".into());
    }
    let mut out = vec![];
    if spec.commit_state_table.is_some() {
        let table = spec
            .verification_table
            .as_ref()
            .ok_or("Missing Qwen4 verification table")?;
        let columns: Vec<_> = table.columns.iter().map(String::as_str).collect();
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
                "qwen4_rows/commit",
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

pub(super) fn draft(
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
            spec_warm_capacity(m)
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
    let strides: Vec<(&str, usize)> = [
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
    ]
    .iter()
    .filter_map(|&name| {
        m.buffers.iter().find(|b| b.name == name).map(|b| {
            (
                name,
                b.shape[1..].iter().product::<usize>() * b.dtype.bytes(),
            )
        })
    })
    .collect();
    let views: Vec<BTreeMap<String, BufferView>> = segments
        .iter()
        .enumerate()
        .map(|(lane, _)| {
            crate::packet::views(
                rows.starts[lane],
                strides.iter().map(|&(name, stride)| (name, stride)),
            )
        })
        .collect::<Result<_>>()?;
    let copy = |out: &mut Vec<Invocation>,
                source: &str,
                destination: &str,
                bytes: usize,
                owner: usize,
                views: &BTreeMap<String, BufferView>| {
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
    };
    if body {
        let rows_exec = m.row_execution.as_ref().ok_or("Missing Qwen4 draft rows")?;
        for (s, v) in segments.iter().zip(&views) {
            if operation == packet::BatchOperation::Draft {
                copy(&mut out, "MtpToken", "MtpInput", 4, s.slot, &empty);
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
                copy(
                    &mut out,
                    "MtpLastResidual",
                    "MtpCondition",
                    hc_width * 2,
                    s.slot,
                    &lv,
                );
            } else if head {
                copy(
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
                copy(
                    &mut out,
                    "MtpLastResidual",
                    "MtpCondition",
                    hc_width * 2,
                    s.slot,
                    &empty,
                );
            }
            if head {
                if body {
                    copy(
                        &mut out,
                        "MtpLastHidden",
                        "HeadHidden",
                        hidden * 2,
                        s.slot,
                        &hv,
                    );
                } else {
                    // DraftHead reuses MtpCondition -> mix via mtp_gather[1..] -> HeadHidden
                    let mix_ops = &m.programs["mtp_gather"][1..];
                    let rows_exec = m.row_execution.as_ref().ok_or("Missing Qwen4 draft rows")?;
                    copy(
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
                    copy(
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
    }
    if head {
        append(m, &mut out, "qwen4_rows/head", segments.len(), None, &empty)?;
        for (lane, s) in segments.iter().enumerate() {
            let v = crate::packet::views(lane, [("HeadLogits", m.vocab * 4), ("Pairs", 8)])?;
            copy(&mut out, "HeadLogits", "MtpLogits", m.vocab * 4, s.slot, &v);
            append(m, &mut out, "mtp_select", 1, Some(s.slot), &v)?;
        }
    }
    Ok((out, vec![]))
}

fn spec_warm_capacity(m: &Manifest) -> usize {
    m.mtp
        .as_ref()
        .map_or(LANES, |s| s.batch_warm_capacity.max(LANES))
}
