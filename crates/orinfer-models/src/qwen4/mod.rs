//! Qwen4-35B-A3B (GDN + QSA + 4-stream HC + PLE + E8P-Q4A8 MoE + MTP) adapter.
mod config;
mod mtp;
mod ple;

use self::config::Configuration;
use crate::packet::{append, append_with_operands};
use crate::{CreateRequest, CreatedPlan};
use crate::{
    adapter::Adapter,
    artifact::{Access, Dtype, Result},
    execution::{BufferView, Invocation},
    model::{KvGrowth, Manifest, Operation, PrefillPlan, SegmentControls},
};
use orinfer_model_sdk::{
    architecture::{BatchLayout, BatchSegment},
    operators::rows::RowExecution,
    packet,
};
use std::collections::{BTreeMap, BTreeSet};

const CAPACITY: usize = 4096;
const LANES: usize = 128;
const PREFIX: &str = "qwen4_rows";

// Appended after the per-layer state table; shared with python/orinfer_build/models/qwen4/packet.py.
const PACKET_COLUMNS: &[&str] = &[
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

const DEFERRED_COLUMNS: &[&str] = &["GdnLogCount", "GdnLogDelta", "GdnLogGate", "GdnLogKey"];

const PRE_GDN: &[&str] = &[
    "hc_norm",
    "hc_inject",
    "hc_down",
    "hc_up",
    "quant",
    "qkv",
    "z",
    "ab",
];
const PRE_QSA: &[&str] = &[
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
const PRIVATE_GDN: &[&str] = &["gates", "conv", "history", "recurrent", "gated_norm"];
const PRIVATE_QSA_PREFILL: &[&str] = &[
    "index_query",
    "index_compress",
    "index_pending",
    "index_scores",
    "select_partial",
    "select_merge",
    "qk_norm",
    "kv_store",
    "expand_kv",
    "dense_attn",
    "sparse_blockq",
    "sparse_attn",
    "sparse_merge",
];
const PRIVATE_QSA_DECODE: &[&str] = &[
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
const PLE_SHARED: &[&str] = &[
    "ple_quant",
    "ple_key",
    "ple_val",
    "ple_norm_gate",
    "ple_norm_conv",
];
const PLE_PRIVATE: &[&str] = &["ple_conv", "ple_history", "ple_add"];
const HEAD_MIX: &[&str] = &["mixer_norm", "mixer_down", "mixer_up"];
const HEAD: &[&str] = &["quant", "project", "partials", "merge"];

fn head_capacity(m: &Manifest) -> usize {
    m.buffers
        .iter()
        .find(|b| b.name == "HeadHidden")
        .and_then(|b| b.shape.first())
        .copied()
        .unwrap_or(LANES)
}

fn deferred_gdn(m: &Manifest) -> bool {
    m.gdn_execution
        .as_ref()
        .is_some_and(|g| g.deferred_capacity().is_some())
}

fn chunked_gdn(m: &Manifest) -> bool {
    m.gdn_execution
        .as_ref()
        .is_some_and(|g| g.prefill == orinfer_model_sdk::operators::gdn::Prefill::Chunked)
}

fn post_op_names(expanded: bool, planes: bool, cold: bool) -> Vec<&'static str> {
    let mut names = vec![
        "out_quant",
        "out",
        "hc_combine_norm",
        "hc_inject",
        "hc_down",
        "hc_up",
        "mlp_quant",
        "mlp_rotate",
        "router",
        "topk",
        "histogram_local",
        "histogram_offsets",
        "histogram_finish",
        "offsets",
        "tiles",
        "dispatch",
        "shared_gate",
        "shared_up",
        "shared_swiglu_quant",
        "shared_down",
    ];
    if cold {
        names.extend(["expert_up_cold_planes", "expert_up_cold"]);
    }
    if expanded {
        names.push("expert_up_expand");
    }
    if planes {
        names.push("expert_up_planes");
    }
    names.extend(["expert_up", "expert_rotate"]);
    if cold {
        names.extend(["expert_down_cold_planes", "expert_down_cold"]);
    }
    if expanded {
        names.push("expert_down_expand");
    }
    if planes {
        names.push("expert_down_planes");
    }
    names.extend(["expert_down", "combine", "hc_combine"]);
    names
}

fn kernels(prefix: &str, names: &[&str]) -> Vec<Operation> {
    names
        .iter()
        .map(|name| Operation::Kernel {
            name: format!("{prefix}/{name}"),
        })
        .collect()
}

fn section(m: &mut Manifest, suffix: &str, names: &[&str]) -> Vec<Operation> {
    let name = format!("{PREFIX}/{suffix}");
    let ops = kernels(&name, names);
    m.programs.insert(name, ops.clone());
    ops
}

fn private_roles(m: &Manifest) -> Vec<Option<String>> {
    let layout = m.batch_layout.as_ref().unwrap();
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

fn validate_weights(m: &Manifest, config: &Configuration) -> Result<()> {
    let t = config.text();
    let map: BTreeMap<_, _> = m.buffers.iter().map(|b| (b.name.as_str(), b)).collect();
    let check = |name: &str, dtype: Dtype, shape: &[usize], access: Access| -> Result<()> {
        if map.get(name).is_none_or(|b| {
            b.dtype != dtype
                || b.shape != shape
                || b.access != access
                || b.data.is_some() != (access == Access::Read)
        }) {
            return Err(format!("Invalid Qwen4 buffer contract: {name}"));
        }
        Ok(())
    };
    let weight = |name: String, dtype, shape: Vec<usize>| check(&name, dtype, &shape, Access::Read);
    weight("orinfer.e8p_q4.basis".into(), Dtype::I8, vec![256, 8])?;
    weight("orinfer.e8p_q4.selectors".into(), Dtype::U32, vec![256, 1])?;

    let w8 = |name: &str, n: usize, k: usize| -> Result<()> {
        weight(format!("{name}.int8"), Dtype::I8, vec![n, k])?;
        weight(format!("{name}.scale"), Dtype::F16, vec![n])
    };
    let w8_or_q4 = |name: &str, n: usize, k: usize| -> Result<()> {
        let has_w8 = map.contains_key(format!("{name}.int8").as_str());
        let has_q4 = map.contains_key(format!("{name}.q4_packed").as_str());
        match (has_w8, has_q4) {
            (true, false) => w8(name, n, k),
            (false, true) => {
                if !k.is_multiple_of(128) {
                    return Err(format!("Invalid Q4 width for {name}: {k}"));
                }
                weight(format!("{name}.q4_packed"), Dtype::U16, vec![n, k / 4])?;
                weight(format!("{name}.q4_scale"), Dtype::F16, vec![n])
            }
            (true, true) => Err(format!("Duplicate W8 and Q4 weights for {name}")),
            (false, false) => Err(format!("Missing W8 or Q4 weights for {name}")),
        }
    };
    let bf16_or_w8_hc = |name: &str, down: bool| -> Result<()> {
        let has_bf16 = map.contains_key(name);
        let has_w8 = map.contains_key(format!("{name}.int8").as_str());
        let (bf16_shape, i8_shape, sc_shape) = if down {
            (
                vec![t.hc_lowrank, t.hc_width()],
                vec![t.hc_count * t.hc_lowrank, t.hidden_size],
                vec![t.hc_count, t.hc_lowrank],
            )
        } else {
            (
                vec![t.hc_width(), t.hc_lowrank],
                vec![t.hc_width(), t.hc_lowrank],
                vec![t.hc_width()],
            )
        };
        match (has_bf16, has_w8) {
            (true, false) => weight(name.to_string(), Dtype::Bf16, bf16_shape),
            (false, true) => {
                weight(format!("{name}.int8"), Dtype::I8, i8_shape)?;
                weight(format!("{name}.scale"), Dtype::F16, sc_shape)
            }
            (false, false) => Err(format!("Missing BF16 or W8 HC weights for {name}")),
            (true, true) => Err(format!("Duplicate BF16 and W8 HC weights for {name}")),
        }
    };
    w8(
        "model.language_model.embed_tokens.weight",
        t.vocab_size,
        t.hidden_size,
    )?;
    w8_or_q4("lm_head.weight", t.vocab_size, t.hidden_size)?;

    for (layer, kind) in t.layer_types.iter().enumerate() {
        let p = format!("model.language_model.layers.{layer}");
        for hc_attr in ["attn_hyper_connection", "mlp_hyper_connection"] {
            bf16_or_w8_hc(&format!("{p}.{hc_attr}.input_mix_weight_down.weight"), true)?;
            bf16_or_w8_hc(&format!("{p}.{hc_attr}.input_mix_weight_up.weight"), false)?;
        }
        if layer == t.ple_layer() {
            w8(
                &format!("{p}.ple.key_proj.weight"),
                t.hc_width(),
                t.hidden_size,
            )?;
            w8(
                &format!("{p}.ple.value_proj.weight"),
                t.hidden_size,
                t.hidden_size,
            )?;
        }
        if kind == "linear_attention" {
            let qkvz_base = format!("{p}.linear_attn.in_proj_qkvz.weight");
            let has_qkvz = map.contains_key(format!("{qkvz_base}.q4_packed").as_str())
                || map.contains_key(format!("{qkvz_base}.int8").as_str());
            let has_sep = map
                .contains_key(format!("{p}.linear_attn.in_proj_qkv.weight.q4_packed").as_str())
                || map.contains_key(format!("{p}.linear_attn.in_proj_qkv.weight.int8").as_str())
                || map.contains_key(format!("{p}.linear_attn.in_proj_z.weight.q4_packed").as_str())
                || map.contains_key(format!("{p}.linear_attn.in_proj_z.weight.int8").as_str());
            match (has_qkvz, has_sep) {
                (true, false) => w8_or_q4(&qkvz_base, t.qkv() + t.mixer(), t.hidden_size)?,
                (false, true) => {
                    w8_or_q4(
                        &format!("{p}.linear_attn.in_proj_qkv.weight"),
                        t.qkv(),
                        t.hidden_size,
                    )?;
                    w8_or_q4(
                        &format!("{p}.linear_attn.in_proj_z.weight"),
                        t.mixer(),
                        t.hidden_size,
                    )?;
                }
                (true, true) => {
                    return Err(format!(
                        "Duplicate fused and separate GDN qkv/z weights in layer {layer}"
                    ));
                }
                (false, false) => {
                    return Err(format!("Missing GDN qkv/z weights in layer {layer}"));
                }
            }
            w8_or_q4(
                &format!("{p}.linear_attn.out_proj.weight"),
                t.hidden_size,
                t.mixer(),
            )?;
        } else {
            w8_or_q4(
                &format!("{p}.self_attn.q_proj.weight"),
                2 * t.full_q(),
                t.hidden_size,
            )?;
            w8(
                &format!("{p}.self_attn.k_proj.weight"),
                t.kv(),
                t.hidden_size,
            )?;
            w8(
                &format!("{p}.self_attn.v_proj.weight"),
                t.kv(),
                t.hidden_size,
            )?;
            w8_or_q4(
                &format!("{p}.self_attn.o_proj.weight"),
                t.hidden_size,
                t.full_q(),
            )?;
            w8(
                &format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim,
                t.hidden_size,
            )?;
        }
        w8_or_q4(
            &format!("{p}.mlp.shared_expert.gate_proj.weight"),
            t.shared_expert_intermediate_size,
            t.hidden_size,
        )?;
        w8_or_q4(
            &format!("{p}.mlp.shared_expert.up_proj.weight"),
            t.shared_expert_intermediate_size,
            t.hidden_size,
        )?;
        w8_or_q4(
            &format!("{p}.mlp.shared_expert.down_proj.weight"),
            t.hidden_size,
            t.shared_expert_intermediate_size,
        )?;
        for (name, n, k) in [
            ("gate_up_proj", 2 * t.moe_intermediate_size, t.hidden_size),
            ("down_proj", t.hidden_size, t.moe_intermediate_size),
        ] {
            let base = format!("{p}.mlp.experts.{name}");
            let packed = format!("{base}.packed");
            weight(
                packed.clone(),
                Dtype::U32,
                vec![t.num_experts, k / 128, n, 16],
            )?;
            if map[packed.as_str()].layout != "e8p-q4-k128-u32" {
                return Err(format!("Invalid Qwen4 MoE E8P physical layout: {packed}"));
            }
            weight(format!("{base}.scale"), Dtype::F16, vec![t.num_experts, n])?;
            weight(format!("{base}.signs"), Dtype::I8, vec![k])?;
        }
    }
    Ok(())
}

fn vision(m: &mut Manifest, depth: usize, hidden: usize) -> Result<()> {
    let Some(v) = m.vision.as_ref() else {
        return Ok(());
    };
    if depth != 27
        || v.hidden != hidden
        || v.max_patches > 32768
        || v.plans.len() != 1
        || v.plans[0].min_patches != 4
        || v.plans[0].patches != v.max_patches
        || v.plans[0].program != "vision"
    {
        return Err("Unsupported Qwen4 vision contract".into());
    }
    let mut operations = kernels("qwen4_rows/vision/begin", &["patch", "position"]);
    for layer in 0..depth {
        operations.extend(kernels(
            &format!("qwen4_rows/vision/layer{layer}"),
            &[
                "norm1",
                "qkv",
                "rope",
                "attention",
                "projection",
                "residual1",
                "norm2",
                "fc1",
                "fc2",
                "residual2",
            ],
        ));
    }
    operations.extend(kernels(
        "qwen4_rows/vision/end",
        &["norm", "merge1", "merge2"],
    ));
    m.programs.insert("vision".into(), operations);
    Ok(())
}

struct Qwen4 {
    manifest: Manifest,
    private_roles: Vec<Option<String>>,
    packet_col_roles: Vec<Option<String>>,
    verify_roles: Vec<Option<String>>,
    operands: crate::packet::Operands,
    ple: ple::PleInputs,
}

pub(crate) fn create(mut request: CreateRequest) -> Result<crate::registry::Built> {
    let quant = &request.config["quantization_config"];
    if quant["quant_method"] != "orinfer_e8p_q4_int8"
        || quant["coefficients"] != serde_json::json!([4, 1])
        || quant["basis_tensor"] != "orinfer.e8p_q4.basis"
        || quant["layout"] != "u32-low-coarse-high-residual"
    {
        return Err("Unsupported Qwen4 E8P-Q4 codec contract".into());
    }
    for (key, value) in [
        ("version", serde_json::json!(1)),
        ("rotation", serde_json::json!("signed-block128")),
        ("scale", serde_json::json!("fp16-output-row")),
        ("compute_dtype", serde_json::json!("int8_quality")),
    ] {
        if quant[key] != value {
            return Err(format!("Unsupported Qwen4 quantization_config.{key}"));
        }
    }
    let c = Configuration::parse(request.config)?;
    if request.architecture != "qwen4" || c.signature != request.expected_signature {
        return Err("Qwen4 architecture or config signature differs".into());
    }
    if request.prefill_profiles.len() != 1
        || request.prefill_profiles[0].tokens != CAPACITY
        || request.prefill_profiles[0].min_tokens != 1
        || request.prefill_profiles[0].kind != "qwen4_rows"
    {
        return Err("Expected Qwen4 compact 1..4096 row profile".into());
    }
    let t = c.text();
    let m = &mut request.metadata;
    if m.gdn_execution.is_none() || m.max_context > t.max_position_embeddings {
        return Err("Missing explicit Qwen4 GDN execution contract or invalid context".into());
    }
    if !m.buffers.iter().any(|b| {
        b.name == "PleHistory"
            && b.dtype == Dtype::F16
            && b.shape == [t.ple_history(), t.hc_width()]
    }) {
        return Err("Invalid Qwen4 PleHistory buffer contract".into());
    }
    if request.verify_weights || request.build_bindings {
        validate_weights(m, &c)?;
    }

    m.programs.clear();
    let mut begin_ops = vec!["prepare", "embedding"];
    if m.vision.is_some() {
        begin_ops.push("overlay");
    }
    begin_ops.extend(["hc_init", "ple_gather"]);
    let mut forward = section(m, "begin", &begin_ops);
    let mut decode_forward = forward.clone();

    let has_expanded = m.buffers.iter().any(|b| b.name == "MoeExpanded");
    let has_planes = m.buffers.iter().any(|b| b.name == "MoeLow");
    let has_cold = m.buffers.iter().any(|b| b.name == "MoeColdTileCount");
    let post_names = post_op_names(has_expanded, has_planes, has_cold);

    let mut layer_ends = Vec::with_capacity(t.layer_types.len());
    for (layer, kind) in t.layer_types.iter().enumerate() {
        let gdn = kind == "linear_attention";
        if layer == t.ple_layer() {
            let ple_s = section(m, "layer1/ple_shared", PLE_SHARED);
            let ple_p = section(m, "layer1/ple_private", PLE_PRIVATE);
            forward.extend(ple_s.clone());
            forward.extend(ple_p.clone());
            decode_forward.extend(ple_s);
            decode_forward.extend(ple_p);
        }
        let pre = section(
            m,
            &format!("layer{layer}/pre"),
            if gdn { PRE_GDN } else { PRE_QSA },
        );
        forward.extend(pre.clone());
        decode_forward.extend(pre);

        if gdn {
            let mut private_names = PRIVATE_GDN.to_vec();
            if deferred_gdn(m) {
                for column in DEFERRED_COLUMNS {
                    let name = format!("L{layer}_{column}");
                    if !m.reset_buffers.contains(&name) {
                        return Err(format!("Missing reset for deferred GDN state: {name}"));
                    }
                }
                private_names.insert(3, "recurrent_materialize");
            }
            let decode_private_names = private_names.clone();
            if chunked_gdn(m) {
                let index = private_names
                    .iter()
                    .position(|name| *name == "recurrent")
                    .unwrap();
                private_names[index] = "recurrent_chunk";
                private_names.insert(index, "recurrent_prepare");
            }
            let mut private = section(m, &format!("layer{layer}/private"), &private_names);
            private[2] = Operation::Copy {
                source: "HistoryOut".into(),
                destination: format!("L{layer}_History"),
                bytes: 3 * t.qkv() * 2,
            };
            m.programs
                .insert(format!("{PREFIX}/layer{layer}/private"), private.clone());
            forward.extend(private);

            // Decode uses non-chunked recurrent path.
            let mut dec_priv = kernels(
                &format!("{PREFIX}/layer{layer}/private"),
                &decode_private_names,
            );
            dec_priv[2] = Operation::Copy {
                source: "HistoryOut".into(),
                destination: format!("L{layer}_History"),
                bytes: 3 * t.qkv() * 2,
            };
            decode_forward.extend(dec_priv);
        } else {
            let prefill_qsa = section(m, &format!("layer{layer}/private"), PRIVATE_QSA_PREFILL);
            forward.extend(prefill_qsa);
            let decode_qsa = section(
                m,
                &format!("layer{layer}/private_decode"),
                PRIVATE_QSA_DECODE,
            );
            decode_forward.extend(decode_qsa);
        }

        let post = section(m, &format!("layer{layer}/post"), &post_names);
        forward.extend(post.clone());
        decode_forward.extend(post);
        layer_ends.push(forward.len());
    }

    let end_ops = section(m, "end", &["advance"]);
    forward.extend(end_ops.clone());
    decode_forward.extend(end_ops);

    let gather = section(m, "gather", &["gather_last"]);
    let head_mix = section(m, "head_mix", HEAD_MIX);
    let head_mix_last = section(m, "head_mix_last", HEAD_MIX);
    section(m, "head", HEAD);
    let head_last = section(m, "head_last", HEAD);
    let select = section(m, "select", &["selection"]);

    let mut head_prog = gather;
    head_prog.extend(head_mix_last);
    head_prog.extend(head_last);
    head_prog.push(Operation::Copy {
        source: "HeadLogits".into(),
        destination: m.logits.clone(),
        bytes: m.vocab * 4,
    });
    head_prog.extend(select);
    m.programs.insert("head".into(), head_prog);
    m.programs.insert("prefill".into(), forward);
    let _ = head_mix;

    let mut decode = vec![Operation::Copy {
        source: m.token.clone(),
        destination: m.input.clone(),
        bytes: 4,
    }];
    decode.extend(decode_forward);
    decode.extend(m.programs["head"].clone());
    m.programs.insert("decode".into(), decode);

    m.prefill_plans = vec![PrefillPlan {
        chunk_tokens: CAPACITY,
        min_tokens: 1,
        prefill_program: "prefill".into(),
        head_program: "head".into(),
        stages: vec![],
        live_buffers: vec![],
    }];
    m.batch_profiles = vec![1, LANES];
    m.prefill_batch_profiles = request.prefill_profiles.clone();
    m.segment_controls = Some(SegmentControls {
        length: "SegmentLength".into(),
        last_index: "LastIndex".into(),
    });

    let mut strides = BTreeMap::new();
    for (name, width, size) in [
        ("Embed", t.hidden_size, 2),
        ("Hidden", t.hc_width(), 2),
        ("HcNorm", t.hc_width(), 2),
        ("HcInject", t.hc_count, 2),
        ("Norm", t.hidden_size, 2),
        ("BlockOut", t.hidden_size, 2),
        ("Ple", t.hidden_size, 2),
        ("PleKey", t.hc_width(), 2),
        ("PleVal", t.hidden_size, 2),
        ("PleGated", t.hc_width(), 2),
        ("PleNormed", t.hc_width(), 2),
        ("PleAdd", t.hc_width(), 2),
        ("QKV", t.qkv(), 2),
        ("Zout", t.mixer(), 2),
        ("AB", 2 * t.linear_num_value_heads, 2),
        ("FullQG", 2 * t.full_q(), 2),
        ("FullK", t.kv(), 2),
        ("FullV", t.kv(), 2),
        (
            "IndexQK",
            (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim,
            2,
        ),
        ("FullQ", t.full_q(), 2),
        ("FullGate", t.full_q(), 2),
        ("IndexQ", t.indexer_n_heads * t.indexer_head_dim, 2),
        ("Selected", 2051, 4),
        ("MixerIn", t.mixer(), 2),
        ("GateUp", 2 * t.shared_expert_intermediate_size, 2),
    ] {
        strides.insert(name.into(), width * size);
    }

    let state_columns = m
        .batch_layout
        .as_ref()
        .map_or_else(Vec::new, |l| l.state_columns.clone());
    m.batch_layout = Some(BatchLayout {
        layers: t.layer_types.clone(),
        row_strides: strides,
        profiles: BTreeMap::from([(CAPACITY, "qwen4_rows".into())]),
        hidden: t.hidden_size,
        segment_tokens: CAPACITY,
        state_columns,
        preparation_programs: BTreeMap::from([(1, "decode".into()), (CAPACITY, "prefill".into())]),
    });

    // Register M1 parallel state pointer table and per-layer parallel state programs.
    {
        let columns = &m.batch_layout.as_ref().unwrap().state_columns;
        let packet_columns = if request
            .kernel_contracts
            .iter()
            .any(|k| k.name == "qwen4_rows/packet/tokens")
        {
            PACKET_COLUMNS.len()
        } else {
            0
        };
        if columns.is_empty()
            || m.buffers
                .iter()
                .find(|b| b.name == "Qwen4RowPointers")
                .is_none_or(|b| {
                    b.dtype != Dtype::U64
                        || b.shape
                            != [LANES * (t.layer_types.len() * columns.len() + packet_columns)]
                })
        {
            return Err("Invalid Qwen4 private address table".into());
        }
        m.state_pointer_table = Some(crate::model::StatePointerTable {
            buffer: "Qwen4RowPointers".into(),
            max_rows: LANES,
        });
        for (layer, kind) in t.layer_types.iter().enumerate() {
            if layer == t.ple_layer() {
                m.programs.insert(
                    format!("{PREFIX}/state/layer{layer}/ple"),
                    kernels(&format!("{PREFIX}/state/layer{layer}/ple"), PLE_PRIVATE),
                );
            }
            let names: &[&str] = if kind == "linear_attention" {
                &["gates", "conv", "recurrent", "gated_norm"]
            } else {
                PRIVATE_QSA_DECODE
            };
            m.programs.insert(
                format!("{PREFIX}/state/layer{layer}"),
                kernels(&format!("{PREFIX}/state/layer{layer}"), names),
            );
        }
    }

    mtp::register(m)?;

    if request
        .kernel_contracts
        .iter()
        .any(|k| k.name == "qwen4_rows/packet/tokens")
    {
        let mut begin = vec!["tokens", "prepare", "embedding"];
        if m.vision.is_some() {
            begin.push("overlay");
        }
        begin.extend(["hc_init", "ple_gather"]);
        m.programs.insert(
            "qwen4_rows/packet/begin".into(),
            kernels("qwen4_rows/packet", &begin),
        );
        let mut end = vec!["advance"];
        if m.mtp.is_some() {
            end.push("capture");
        }
        end.push("gather_last");
        m.programs.insert(
            "qwen4_rows/packet/end".into(),
            kernels("qwen4_rows/packet", &end),
        );
        m.programs.insert(
            "qwen4_rows/packet/outputs".into(),
            kernels("qwen4_rows/packet", &["outputs"]),
        );
    }

    vision(m, c.vision_depth, t.hidden_size)?;
    crate::packet::register_indirect(m);

    let programs: BTreeSet<String> = m
        .programs
        .keys()
        .filter(|name| name.as_str() != "mtp_packet_indirect")
        .cloned()
        .collect();
    m.row_execution = Some(RowExecution {
        capacity: m
            .vision
            .as_ref()
            .map_or(CAPACITY, |v| CAPACITY.max(v.max_patches)),
        programs: programs.clone(),
        program_capacities: programs
            .iter()
            .map(|p| {
                (
                    p.clone(),
                    match p.as_str() {
                        "vision" => m.vision.as_ref().map_or(CAPACITY, |v| v.max_patches),
                        "decode"
                        | "mtp_draft"
                        | "mtp_head"
                        | "mtp_gather"
                        | "mtp_gather_only"
                        | "mtp_select"
                        | "mtp_private_draft"
                        | "qwen4_rows/select"
                        | "qwen4_rows/head_mix_last"
                        | "qwen4_rows/head_last" => 1,
                        "mtp_warm" | "mtp_begin" | "mtp_begin_private" | "mtp_begin_shared"
                        | "mtp_pre" | "mtp_private" | "mtp_post" | "mtp_advance" => m
                            .mtp
                            .as_ref()
                            .and_then(|s| s.warm_plans.first())
                            .map_or(512, |p| p.tokens),
                        "verify" | "restore" => m
                            .mtp
                            .as_ref()
                            .and_then(|s| s.verification_plans.first())
                            .map_or(8, |p| p.tokens),
                        name if name.starts_with("qwen4_rows/state/") => LANES,
                        name if name.starts_with("qwen4_rows/packet/") => LANES,
                        name if name.starts_with("qwen4_rows/verify_state/") => LANES,
                        name if name.starts_with("qwen4_rows/verify/") => m
                            .mtp
                            .as_ref()
                            .and_then(|s| s.verification_plans.first())
                            .map_or(8, |p| p.tokens),
                        "qwen4_rows/head" | "qwen4_rows/head_mix" | "mtp_mixer_shared" => {
                            head_capacity(m)
                        }
                        "qwen4_rows/commit" => LANES,
                        _ => CAPACITY,
                    },
                )
            })
            .collect(),
        variants: BTreeMap::new(),
    });

    let slots = m
        .programs
        .iter()
        .flat_map(|(program, operations)| {
            let capacity = m.row_execution.as_ref().unwrap().program_capacity(program);
            operations.iter().filter_map(move |op| match op {
                Operation::Kernel { name } => Some((name.as_str(), capacity)),
                _ => None,
            })
        })
        .fold(
            BTreeMap::<_, usize>::new(),
            |mut slots, (name, capacity)| {
                slots
                    .entry(name)
                    .and_modify(|bound| *bound = (*bound).max(capacity))
                    .or_insert(capacity);
                slots
            },
        );
    let rows = m
        .row_execution
        .as_mut()
        .ok_or("Missing Qwen4 dynamic rows")?;
    let mut measured: BTreeMap<(String, usize, usize, usize), BTreeMap<usize, String>> =
        BTreeMap::new();
    for kernel in &request.kernel_contracts {
        if let Some((slot, choice)) = kernel.name.split_once("/choice/") {
            let Some(&capacity) = slots.get(slot) else {
                return Err(format!("Qwen4 local choice has no slot: {slot}"));
            };
            let mut parts = choice.split('/');
            let (Some(interval), Some(multiple), Some(step), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Err(format!("Invalid Qwen4 row choice: {}", kernel.name));
            };
            let (low, high) = interval
                .split_once('-')
                .ok_or("Invalid Qwen4 row choice interval")?;
            let min_rows: usize = low
                .parse()
                .map_err(|_| "Invalid Qwen4 row choice minimum")?;
            let max_rows: usize = high
                .parse()
                .map_err(|_| "Invalid Qwen4 row choice maximum")?;
            let multiple_of: usize = multiple
                .parse()
                .map_err(|_| "Invalid Qwen4 row choice multiple")?;
            if min_rows == 0 || min_rows > max_rows || max_rows > CAPACITY || multiple_of == 0 {
                return Err(format!("Invalid Qwen4 row choice bounds: {}", kernel.name));
            }
            if min_rows > capacity {
                continue;
            }
            let steps = measured
                .entry((slot.into(), min_rows, max_rows.min(capacity), multiple_of))
                .or_default();
            if step == "skip" {
                if !steps.is_empty() {
                    return Err(format!("Mixed skip/kernel Qwen4 choice: {}", kernel.name));
                }
            } else {
                let at: usize = step
                    .strip_prefix('k')
                    .ok_or("Invalid Qwen4 row choice step")?
                    .parse()
                    .map_err(|_| "Invalid Qwen4 row choice step")?;
                if steps.insert(at, kernel.name.clone()).is_some() {
                    return Err(format!("Duplicate Qwen4 row choice step: {}", kernel.name));
                }
            }
            continue;
        }
        let Some((slot, mut choice)) =
            orinfer_model_sdk::operators::rows::specialization(&kernel.name, CAPACITY)?
        else {
            continue;
        };
        let capacity = *slots
            .get(slot)
            .ok_or_else(|| format!("Qwen4 local row choice has no slot: {slot}"))?;
        if choice.min_rows > capacity {
            continue;
        }
        choice.max_rows = choice.max_rows.min(capacity);
        rows.variants.entry(slot.into()).or_default().push(choice);
    }
    for ((slot, min_rows, max_rows, multiple_of), steps) in measured {
        if steps.keys().copied().ne(0..steps.len()) {
            return Err(format!("Noncontiguous Qwen4 row choice steps: {slot}"));
        }
        rows.variants.entry(slot).or_default().push(
            orinfer_model_sdk::operators::rows::KernelVariant {
                min_rows,
                max_rows,
                multiple_of,
                kernels: steps.into_values().collect(),
            },
        );
    }
    for choices in rows.variants.values_mut() {
        choices.sort_by_key(|v| (v.min_rows, v.max_rows));
    }

    let kv = m
        .kv_cache
        .as_mut()
        .ok_or("Qwen4 requires demand-mapped INT8 KV and QSA index storage")?;
    let mut prefill_kv: Vec<String> = kv
        .buffers
        .keys()
        .filter(|name| !name.starts_with("Mtp"))
        .cloned()
        .collect();
    if kv.prefill_workspace.contains_key("TargetIndexScores") {
        prefill_kv.push("TargetIndexScores".into());
    }
    kv.growth.insert(
        "prefill".into(),
        KvGrowth {
            position: m.position.clone(),
            tokens: CAPACITY,
            length: Some("SegmentLength".into()),
            buffers: prefill_kv,
        },
    );
    let mut decode_kv: Vec<String> = kv
        .buffers
        .keys()
        .filter(|name| !name.starts_with("Mtp"))
        .cloned()
        .collect();
    if kv.prefill_workspace.contains_key("DecodeIndexScores") {
        decode_kv.push("DecodeIndexScores".into());
    }
    kv.growth.insert(
        "decode".into(),
        KvGrowth {
            position: m.position.clone(),
            tokens: 1,
            length: None,
            buffers: decode_kv,
        },
    );

    *layer_ends
        .last_mut()
        .ok_or("Missing Qwen4 layer boundary")? = m.programs["prefill"].len();
    let mut first = 0;
    let stages = layer_ends
        .into_iter()
        .map(|last| {
            let operations = m.programs["prefill"][first..last].to_vec();
            first = last;
            operations
        })
        .collect();
    // Hidden + Ple cross Stage 0 -> Stage 1 boundary; PleInput is request-private.
    // When layer{i}/post/combine fuses layer{i+1}/pre/hc_norm across stage cuts,
    // keep only the HC workspace buffers actually written by the prefill combine kernel
    // intact across suspend/resume (skipping unmapped deferred workspaces).
    let mut live = vec!["Hidden".into(), "Ple".into()];
    if let Some(combine) = m.kernels.iter().find(|k| {
        k.name
            .starts_with("qwen4_rows/layer1/post/combine/rows/33-")
    }) {
        for ws in [
            "HcNormBF",
            "HcNormA8",
            "HcNormAS",
            "HcInvRms",
            "HcInjPartials",
        ] {
            let referenced = combine.args.iter().any(|arg| match arg {
                crate::artifact::Argument::Buffer { name }
                | crate::artifact::Argument::BufferSlice { name, .. } => name == ws,
                _ => false,
            });
            if referenced && m.buffers.iter().any(|b| b.name == ws && b.data.is_none()) {
                live.push(ws.into());
            }
        }
    }
    crate::prefill::register(m, "prefill", stages, live)?;

    let ple = ple::PleInputs::open(
        &request.model_root,
        m.input_assets.as_ref(),
        request.verify_weights,
    )?;
    let metadata = request.metadata;
    #[cfg(test)]
    if request.operands.is_empty() {
        request.operands = crate::packet::Operands::from_kernels(&request.kernel_contracts);
    }
    let packet_col_roles = {
        let names: BTreeSet<_> = metadata.buffers.iter().map(|b| b.name.as_str()).collect();
        PACKET_COLUMNS
            .iter()
            .map(|name| names.contains(name).then(|| (*name).to_owned()))
            .collect()
    };
    let verify_roles = metadata
        .mtp
        .as_ref()
        .and_then(|s| s.verification_table.as_ref())
        .map(|table| {
            crate::packet::layer_roles(
                &metadata,
                metadata.batch_layout.as_ref().unwrap().layers.len(),
                &table.columns,
                |role, layer| [format!("L{layer}_{role}"), role.to_owned()],
            )
        })
        .unwrap_or_default();
    Ok((
        Box::new(Qwen4 {
            private_roles: private_roles(&metadata),
            packet_col_roles,
            verify_roles,
            manifest: metadata.clone(),
            operands: request.operands,
            ple,
        }),
        CreatedPlan {
            metadata,
            expert_banks: vec![],
        },
    ))
}

impl Adapter for Qwen4 {
    fn prefetch_inputs(&self, tokens: &[u32], history: &[u32]) {
        self.ple.prefetch(tokens, history);
    }

    fn warm_inputs(&self) {
        self.ple.warm();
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
            | packet::BatchOperation::WarmHead
            | packet::BatchOperation::DraftHead => {
                mtp::draft(&self.manifest, segments, operation, include_plan)
            }
            packet::BatchOperation::Commit => mtp::commit(&self.manifest, segments, include_plan),
            _ => Err("Unsupported Qwen4 packet operation".into()),
        }?;
        crate::packet::indirect(&self.manifest, segments, &self.operands, result)
    }

    fn prepare(
        &self,
        program: &str,
        tokens: &[u32],
        history: &[u32],
    ) -> Result<Vec<(String, Vec<u8>)>> {
        self.ple.prepare(program, tokens, history)
    }

    fn prepare_batch(
        &self,
        items: &[(&str, &[u32], &[u32])],
    ) -> Result<Vec<Vec<(String, Vec<u8>)>>> {
        self.ple.prepare_batch(items)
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

impl Qwen4 {
    fn state_bindings(&self, segments: &[BatchSegment]) -> packet::StateBindings {
        let decoders: Vec<_> = segments.iter().filter(|s| s.tokens == 1).cloned().collect();
        if self
            .manifest
            .programs
            .contains_key("qwen4_rows/packet/begin")
        {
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

    fn packet(
        &self,
        segments: &[BatchSegment],
        prefills: Option<usize>,
        include_plan: bool,
    ) -> Result<packet::BatchPlan> {
        let m = &self.manifest;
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
        let decode_only =
            prefills.is_some_and(|n| n > 0 && segments[..n].iter().all(|s| s.tokens == 1));
        let decoders = segments.iter().take_while(|s| s.tokens == 1).count();
        let parallel = (prefills.is_none() || decode_only) && decoders > 0;
        let causal = prefills.and_then(|_| m.mtp.as_ref()?.verification_table.as_ref());
        let packet_bindings = || {
            if causal.is_some() {
                let verified_segs: Vec<_> = segments[prefills.unwrap()..].to_vec();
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
            return Err("Invalid Qwen4 verification rows".into());
        }
        if !include_plan {
            return Ok((vec![], packet_bindings()));
        }

        let layout = m.batch_layout.as_ref().ok_or("Missing Qwen4 row arena")?;
        let hc_width = layout.hidden * 4;
        let packet = parallel && m.programs.contains_key("qwen4_rows/packet/begin");
        let (mut out, mut views) = (Vec::new(), Vec::new());
        let empty = BTreeMap::new();

        if packet {
            append(
                m,
                &mut out,
                "qwen4_rows/packet/begin",
                decoders,
                None,
                &empty,
            )?;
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
            append_with_operands(
                m,
                &mut out,
                &format!("{PREFIX}/begin"),
                segment.tokens,
                Some(segment.slot),
                &v,
                Some(&self.operands),
            )?;
            views.push(v);
        }

        for (layer, layer_type) in layout.layers.iter().enumerate() {
            if layer == 1 {
                append(
                    m,
                    &mut out,
                    &format!("{PREFIX}/layer1/ple_shared"),
                    total,
                    None,
                    &empty,
                )?;
                if parallel {
                    append(
                        m,
                        &mut out,
                        &format!("{PREFIX}/state/layer1/ple"),
                        decoders,
                        None,
                        &empty,
                    )?;
                }
                if causal.is_some() {
                    append(
                        m,
                        &mut out,
                        &format!("{PREFIX}/verify_state/layer1/ple"),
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
                    append_with_operands(
                        m,
                        &mut out,
                        if verified(lane) {
                            "qwen4_rows/verify/layer1/ple_private"
                        } else {
                            "qwen4_rows/layer1/ple_private"
                        },
                        segment.tokens,
                        Some(segment.slot),
                        v,
                        Some(&self.operands),
                    )?;
                }
            }

            append(
                m,
                &mut out,
                &format!("{PREFIX}/layer{layer}/pre"),
                total,
                None,
                &empty,
            )?;
            if parallel {
                append(
                    m,
                    &mut out,
                    &format!("{PREFIX}/state/layer{layer}"),
                    decoders,
                    None,
                    &empty,
                )?;
            }
            if causal.is_some() {
                append(
                    m,
                    &mut out,
                    &format!("{PREFIX}/verify_state/layer{layer}"),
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
                    format!("{PREFIX}/verify/layer{layer}/private")
                } else if segment.tokens == 1 && layer_type != "linear_attention" {
                    format!("{PREFIX}/layer{layer}/private_decode")
                } else {
                    format!("{PREFIX}/layer{layer}/private")
                };
                append_with_operands(
                    m,
                    &mut out,
                    &prog,
                    segment.tokens,
                    Some(segment.slot),
                    v,
                    Some(&self.operands),
                )?;
            }
            append(
                m,
                &mut out,
                &format!("{PREFIX}/layer{layer}/post"),
                total,
                None,
                &empty,
            )?;
        }

        if packet {
            append(m, &mut out, "qwen4_rows/packet/end", decoders, None, &empty)?;
        }
        for (lane, (segment, v)) in segments.iter().zip(&views).enumerate() {
            if packet && lane < decoders {
                continue;
            }
            append_with_operands(
                m,
                &mut out,
                &format!("{PREFIX}/end"),
                segment.tokens,
                Some(segment.slot),
                v,
                Some(&self.operands),
            )?;
            if m.mtp.is_some() {
                append_with_operands(
                    m,
                    &mut out,
                    "capture",
                    segment.tokens,
                    Some(segment.slot),
                    v,
                    Some(&self.operands),
                )?;
            }
            let mut gather = v.clone();
            gather.insert(
                "HeadResidual".into(),
                crate::packet::view("HeadResidual", heads.starts[lane], hc_width * 2)?,
            );
            append_with_operands(
                m,
                &mut out,
                &if verified(lane) {
                    format!("{PREFIX}/verify/gather")
                } else {
                    format!("{PREFIX}/gather")
                },
                segment.tokens,
                Some(segment.slot),
                &gather,
                Some(&self.operands),
            )?;
        }

        append(
            m,
            &mut out,
            &format!("{PREFIX}/head_mix"),
            head_rows,
            None,
            &empty,
        )?;
        append(
            m,
            &mut out,
            &format!("{PREFIX}/head"),
            head_rows,
            None,
            &empty,
        )?;
        if packet {
            append(
                m,
                &mut out,
                "qwen4_rows/packet/outputs",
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
            append(
                m,
                &mut out,
                &if verified(lane) {
                    format!("{PREFIX}/verify/select")
                } else {
                    format!("{PREFIX}/select")
                },
                count,
                Some(segment.slot),
                &v,
            )?;
        }
        Ok((out, packet_bindings()))
    }
}
