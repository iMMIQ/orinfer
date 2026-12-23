"""Offline Schema-3 CompiledPlan builders for CUDA execution packages."""

from __future__ import annotations

import re

CAPACITY = 4096
LANES = 128

_ROWS_RE = re.compile(r"^(.*)/(rows|skip)/([0-9]+)-([0-9]+)$")
_CHOICE_RE = re.compile(r"^(.*)/choice/([0-9]+)-([0-9]+)/([0-9]+)/(skip|k[0-9]+)$")


def kernel_op(name: str) -> dict:
    return {"kind": "kernel", "name": name}


def copy_op(source: str, destination: str, nbytes: int) -> dict:
    return {"kind": "copy", "source": source, "destination": destination, "bytes": nbytes}


def zero_op(destination: str, nbytes: int) -> dict:
    return {"kind": "zero", "destination": destination, "bytes": nbytes}


def kernel_ops(prefix: str, names) -> list[dict]:
    return [kernel_op(f"{prefix}/{name}") for name in names]


def build_row_variants(
    programs: dict[str, list[dict]],
    kernel_names,
    *,
    capacity: int,
    program_capacities: dict[str, int] | None = None,
    parse_choice: bool = True,
) -> dict:
    """Build a Schema-3 RowExecution dict from program definitions and kernel names."""
    prog_caps = dict(program_capacities or {})
    slots: dict[str, int] = {}
    for prog, ops in programs.items():
        cap = prog_caps.get(prog, capacity)
        for op in ops:
            if op["kind"] == "kernel":
                name = op["name"]
                slots[name] = max(slots.get(name, 0), cap)

    variants: dict[str, list[dict]] = {}
    measured: dict[tuple[str, int, int, int], dict[int, str]] = {}

    for kname in kernel_names:
        if parse_choice:
            m = _CHOICE_RE.match(kname)
            if m:
                slot, lo, hi, mult, step = (
                    m.group(1),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                    m.group(5),
                )
                cap = slots.get(slot)
                if cap is None:
                    raise ValueError(f"Row choice has no slot: {slot}")
                if lo > cap:
                    continue
                key = (slot, lo, min(hi, cap), mult)
                steps = measured.setdefault(key, {})
                if step == "skip":
                    if steps:
                        raise ValueError(f"Mixed skip/kernel row choice: {kname}")
                else:
                    idx = int(step[1:])
                    if idx in steps:
                        raise ValueError(f"Duplicate row choice step: {kname}")
                    steps[idx] = kname
                continue
        m = _ROWS_RE.match(kname)
        if m:
            slot, kind, lo, hi = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
            cap = slots.get(slot)
            if cap is None:
                continue
            if lo > cap:
                continue
            variants.setdefault(slot, []).append(
                dict(
                    min_rows=lo,
                    max_rows=min(hi, cap),
                    multiple_of=1,
                    kernels=[] if kind == "skip" else [kname],
                )
            )

    for (slot, lo, hi, mult), steps in measured.items():
        if sorted(steps) != list(range(len(steps))):
            raise ValueError(f"Noncontiguous row choice steps: {slot}")
        variants.setdefault(slot, []).append(
            dict(
                min_rows=lo,
                max_rows=hi,
                multiple_of=mult,
                kernels=[steps[i] for i in range(len(steps))],
            )
        )

    for choices in variants.values():
        choices.sort(key=lambda v: (v["min_rows"], v["max_rows"]))

    prog_names = sorted(p for p in programs if p != "mtp_packet_indirect")
    out: dict = dict(capacity=capacity, programs=prog_names)
    if prog_caps:
        out["program_capacities"] = prog_caps
    if variants:
        out["variants"] = variants
    return out


def refresh_row_variants(plan: dict, kernels: list[dict], *, parse_choice: bool = True) -> dict:
    """Refresh RowExecution variants inside an existing Schema-3 CompiledPlan."""
    rows = plan.get("row_execution")
    if not rows:
        return plan
    updated = build_row_variants(
        {p: plan["programs"][p] for p in rows["programs"] if p in plan["programs"]},
        [k["name"] for k in kernels],
        capacity=rows["capacity"],
        program_capacities=rows.get("program_capacities"),
        parse_choice=parse_choice,
    )
    plan["row_execution"] = updated
    return plan


def _transformer_ops(prefix: str, layers: int, packed_rows: bool, rope_role: str) -> list[dict]:
    roles = (
        [
            "norm1",
            "rotate_qkv",
            "qkv",
            rope_role,
            "attention",
            "quantize_o",
            "o",
            "add1",
            "norm2",
            "rotate_gateup",
            "gate_up",
            "swiglu",
            "rotate_down",
            "down",
            "add2",
        ]
        if packed_rows
        else [
            "norm1",
            "rotate_qkv",
            "q",
            "k",
            "v",
            rope_role,
            "attention",
            "quantize_o",
            "o",
            "add1",
            "norm2",
            "rotate_gateup",
            "gate",
            "up",
            "swiglu",
            "rotate_down",
            "down",
            "add2",
        ]
    )
    return [kernel_op(f"{prefix}/layer{layer}/{role}") for layer in range(layers) for role in roles]


def encoder_plan(architecture: str, metadata: dict, kernels: list[dict]) -> dict:
    """Build a Schema-3 CompiledPlan for Nemotron embedding or Qwen3 reranker."""
    chunk = metadata["chunk_tokens"]
    if architecture == "nemotron_embed":
        spec = metadata["embedding"]
        packed = spec.get("rows") is not None
        text = [
            kernel_op("nemotron/text/embedding"),
            kernel_op("nemotron/text/overlay"),
            *_transformer_ops("nemotron/text", 16, packed, "rope"),
            *kernel_ops("nemotron/text", ["final_norm", "pool", "normalize"]),
        ]
        vision = [
            kernel_op("nemotron/vision/patch"),
            kernel_op("nemotron/vision/pre_norm"),
            *_transformer_ops("nemotron/vision", 24, packed, "rope"),
            *kernel_ops(
                "nemotron/vision",
                [
                    "projector_norm",
                    "merge",
                    "merger_input",
                    "merger",
                    "linear1_input",
                    "linear1",
                    "gelu",
                    "linear2_input",
                    "linear2",
                ],
            ),
        ]
        programs = {"embed": text, "embed_vision": vision}
        patches = spec["max_patches"]
        capacity = max(chunk, patches)
        prog_caps = {"embed": chunk, "embed_vision": patches}
    elif architecture == "qwen3_embed":
        spec = metadata["embedding"]
        packed = spec.get("rows") is not None
        kernel_names = {k["name"] for k in kernels}
        embed = [kernel_op("qwen3_embed/embedding")]
        for op in _transformer_ops("qwen3_embed", 36, packed, "qk_rope"):
            # W8A16 attention-sink down_proj layers omit the online A8 rotation kernel.
            if op["name"].endswith("/rotate_down") and op["name"] not in kernel_names:
                continue
            embed.append(op)
        embed.extend(kernel_ops("qwen3_embed", ["final_norm", "last_token_normalize"]))
        programs = {"embed": embed}
        capacity = chunk
        prog_caps = {}
    elif architecture == "qwen3_reranker":
        spec = metadata["reranking"]
        packed = spec.get("rows") is not None
        rerank = [
            kernel_op("qwen_reranker/embedding"),
            *_transformer_ops("qwen_reranker", 28, packed, "qk_rope"),
            kernel_op("qwen_reranker/final_norm"),
            kernel_op("qwen_reranker/classifier"),
        ]
        programs = {"rerank": rerank}
        capacity = chunk
        prog_caps = {}
    else:
        raise ValueError(f"Unsupported encoder architecture: {architecture}")

    row_execution = build_row_variants(
        programs,
        [k["name"] for k in kernels],
        capacity=capacity,
        program_capacities=prog_caps,
        parse_choice=False,
    )
    return dict(programs=programs, row_execution=row_execution)


def _decision_packed_layer_ops(prefix: str, i: int, kind: str, mode: str = "full") -> list[dict]:
    ops = [kernel_op(f"{prefix}/layer{i}/norm_rotate")]
    if kind == "linear_attention":
        conv = {"full": "conv", "prefix": "conv_prefix", "suffix": "conv_suffix"}[mode]
        rec = {
            "full": "recurrent_chunk",
            "prefix": "recurrent_prefix",
            "suffix": "recurrent_suffix",
        }[mode]
        ops.extend(
            [
                kernel_op(f"{prefix}/layer{i}/qkv_z"),
                kernel_op(f"{prefix}/layer{i}/ab"),
                kernel_op(f"{prefix}/layer{i}/gates"),
                kernel_op(f"{prefix}/layer{i}/{conv}"),
                kernel_op(f"{prefix}/layer{i}/recurrent_prepare"),
                kernel_op(f"{prefix}/layer{i}/{rec}"),
                kernel_op(f"{prefix}/layer{i}/gated_norm_a8"),
            ]
        )
    else:
        ops.extend(
            [
                kernel_op(f"{prefix}/layer{i}/qkv"),
                kernel_op(f"{prefix}/layer{i}/prepare_full"),
                kernel_op(f"{prefix}/layer{i}/attention"),
                kernel_op(f"{prefix}/layer{i}/gate_a8"),
            ]
        )
    ops.extend(
        [
            kernel_op(f"{prefix}/layer{i}/out"),
            kernel_op(f"{prefix}/layer{i}/post_norm_rotate"),
            kernel_op(f"{prefix}/layer{i}/gate_up"),
            kernel_op(f"{prefix}/layer{i}/swiglu_rotate"),
            kernel_op(f"{prefix}/layer{i}/down"),
        ]
    )
    return ops


def decision_plan(config: dict, metadata: dict, kernels: list[dict]) -> dict:
    """Build a Schema-3 CompiledPlan for Qwen3.5 d3-code-readout-v1 decision models."""
    prefix = "qwen_decision"
    text = config["text_config"]
    layers = list(text["layer_types"])
    hv = text["linear_num_value_heads"]
    buf_names = {b["name"] for b in metadata["buffers"]}
    chunk = metadata["chunk_tokens"]
    decision_meta = metadata.get("decision") or {}
    packed = bool(decision_meta.get("rows"))
    has_vision = bool(metadata.get("vision"))

    if packed:
        ops = [kernel_op(f"{prefix}/begin/prepare"), kernel_op(f"{prefix}/begin/embedding")]
        if has_vision:
            ops.append(kernel_op(f"{prefix}/begin/overlay"))
        for i, kind in enumerate(layers):
            ops.extend(_decision_packed_layer_ops(prefix, i, kind, "full"))
        ops.extend(
            [
                kernel_op(f"{prefix}/end/final_norm"),
                kernel_op(f"{prefix}/end/readout"),
            ]
        )
        programs: dict[str, list[dict]] = {"decision": ops}
        prog_caps: dict[str, int] = {"decision": chunk}
        prefix_split = decision_meta.get("prefix_split")
        if prefix_split:
            split_layers = int(prefix_split["split_layers"])
            p_ops = [kernel_op(f"{prefix}/begin/prepare"), kernel_op(f"{prefix}/begin/embedding")]
            if has_vision:
                p_ops.append(kernel_op(f"{prefix}/begin/overlay"))
            for i in range(split_layers):
                p_ops.extend(_decision_packed_layer_ops(prefix, i, layers[i], "prefix"))
            p_ops.append(kernel_op(f"{prefix}/prefix_split/save_prefix"))

            s_ops = [kernel_op(f"{prefix}/begin/prepare"), kernel_op(f"{prefix}/begin/embedding")]
            for i in range(split_layers):
                s_ops.extend(_decision_packed_layer_ops(prefix, i, layers[i], "suffix"))
            s_ops.append(kernel_op(f"{prefix}/prefix_split/save_suffix"))

            t_ops = [kernel_op(f"{prefix}/prefix_split/merge")]
            for i in range(split_layers, len(layers)):
                t_ops.extend(_decision_packed_layer_ops(prefix, i, layers[i], "full"))
            t_ops.extend(
                [
                    kernel_op(f"{prefix}/end/final_norm"),
                    kernel_op(f"{prefix}/end/readout"),
                ]
            )
            programs[prefix_split["prefix_program"]] = p_ops
            programs[prefix_split["suffix_program"]] = s_ops
            programs[prefix_split["tail_program"]] = t_ops
            prog_caps[prefix_split["prefix_program"]] = chunk
            prog_caps[prefix_split["suffix_program"]] = chunk
            prog_caps[prefix_split["tail_program"]] = chunk
    else:
        ops = [kernel_op(f"{prefix}/begin/prepare"), kernel_op(f"{prefix}/begin/embedding")]
        if has_vision:
            ops.append(kernel_op(f"{prefix}/begin/overlay"))

        for i, kind in enumerate(layers):
            ops.append(kernel_op(f"{prefix}/layer{i}/norm_rotate"))
            if kind == "linear_attention":
                ops.extend(
                    [
                        kernel_op(f"{prefix}/layer{i}/qkv"),
                        kernel_op(f"{prefix}/layer{i}/z"),
                        kernel_op(f"{prefix}/layer{i}/ab"),
                        kernel_op(f"{prefix}/layer{i}/gates"),
                        kernel_op(f"{prefix}/layer{i}/conv"),
                        zero_op("GdnState", hv * 128 * 128 * 4),
                        kernel_op(f"{prefix}/layer{i}/recurrent_prepare"),
                        kernel_op(f"{prefix}/layer{i}/recurrent_chunk"),
                        kernel_op(f"{prefix}/layer{i}/gated_norm"),
                    ]
                )
            else:
                ops.extend(
                    [
                        kernel_op(f"{prefix}/layer{i}/qkv"),
                        kernel_op(f"{prefix}/layer{i}/prepare_full"),
                        kernel_op(f"{prefix}/layer{i}/attention"),
                        kernel_op(f"{prefix}/layer{i}/gate"),
                    ]
                )
            ops.extend(
                [
                    kernel_op(f"{prefix}/layer{i}/quantize_out"),
                    kernel_op(f"{prefix}/layer{i}/out"),
                    kernel_op(f"{prefix}/layer{i}/post_norm_rotate"),
                    kernel_op(f"{prefix}/layer{i}/gate_up"),
                    kernel_op(f"{prefix}/layer{i}/swiglu_rotate"),
                    kernel_op(f"{prefix}/layer{i}/down"),
                ]
            )

        ops.extend(
            [
                kernel_op(f"{prefix}/end/final_norm"),
                kernel_op(f"{prefix}/end/readout"),
            ]
        )

        programs = {"decision": ops}
        prog_caps = {"decision": chunk}

    capacity = chunk
    if has_vision:
        vision_cfg = config["vision_config"]
        quantized = config.get("quantization_config", {}).get("vision") == "e8p_q4"
        fused_vision = packed and "VProduct" not in buf_names
        programs["vision"] = _vision_program(
            prefix, metadata, buf_names, vision_cfg["depth"], quantized, fused_bias=fused_vision
        )
        patches = metadata["vision"]["max_patches"]
        prog_caps["vision"] = patches
        capacity = max(capacity, patches)

    row_execution = build_row_variants(
        programs,
        [k["name"] for k in kernels],
        capacity=capacity,
        program_capacities=prog_caps,
        parse_choice=packed,
    )
    return dict(programs=programs, row_execution=row_execution)


def wemm_embed_plan(config: dict, metadata: dict, kernels: list[dict]) -> dict:
    """Build a Schema-3 CompiledPlan for WeMM-Embedding-2B S3 multimodal embedding."""
    prefix = "wemm_embed"
    text = config["text_config"]
    layers = list(text["layer_types"])
    buf_names = {b["name"] for b in metadata["buffers"]}
    chunk = metadata["chunk_tokens"]
    protected = set(config.get("quantization_config", {}).get("rotated_w8_layers", []))

    ops = [
        kernel_op(f"{prefix}/begin/prepare"),
        kernel_op(f"{prefix}/begin/embedding"),
        kernel_op(f"{prefix}/begin/special_embed"),
        kernel_op(f"{prefix}/begin/overlay"),
    ]
    for i, kind in enumerate(layers):
        ops.append(kernel_op(f"{prefix}/layer{i}/norm_rotate"))
        if kind == "linear_attention":
            ops.extend(
                [
                    kernel_op(f"{prefix}/layer{i}/qkv_z"),
                    kernel_op(f"{prefix}/layer{i}/ab"),
                    kernel_op(f"{prefix}/layer{i}/gates"),
                    kernel_op(f"{prefix}/layer{i}/conv"),
                    kernel_op(f"{prefix}/layer{i}/recurrent_prepare"),
                    kernel_op(f"{prefix}/layer{i}/recurrent_chunk"),
                    kernel_op(f"{prefix}/layer{i}/gated_norm_rotate_a8"),
                ]
            )
        else:
            if i in protected:
                ops.append(kernel_op(f"{prefix}/layer{i}/qkv"))
            else:
                ops.extend(
                    [
                        kernel_op(f"{prefix}/layer{i}/q"),
                        kernel_op(f"{prefix}/layer{i}/kv"),
                    ]
                )
            ops.extend(
                [
                    kernel_op(f"{prefix}/layer{i}/prepare_full"),
                    kernel_op(f"{prefix}/layer{i}/attention"),
                    kernel_op(f"{prefix}/layer{i}/gate_rotate_a8"),
                ]
            )
        ops.extend(
            [
                kernel_op(f"{prefix}/layer{i}/out"),
                kernel_op(f"{prefix}/layer{i}/post_norm_rotate"),
                kernel_op(f"{prefix}/layer{i}/gate_up"),
                kernel_op(f"{prefix}/layer{i}/swiglu_rotate"),
                kernel_op(f"{prefix}/layer{i}/down"),
            ]
        )
    ops.append(kernel_op(f"{prefix}/end/final_norm_l2"))

    programs: dict[str, list[dict]] = {"embed": ops}
    prog_caps: dict[str, int] = {"embed": chunk}

    vision_cfg = config["vision_config"]
    vis_quant = config.get("quantization_config", {}).get("vision") in ("e8p_q4", "w8-rotated")
    if metadata["vision"].get("batch"):
        programs["vision"] = _wemm_fused_vision_program(prefix, vision_cfg["depth"])
    else:
        programs["vision"] = _vision_program(
            prefix, metadata, buf_names, vision_cfg["depth"], vis_quant, fused_bias=True
        )
    patches = metadata["vision"]["max_patches"]
    prog_caps["vision"] = patches
    capacity = max(chunk, patches)

    row_execution = build_row_variants(
        programs,
        [k["name"] for k in kernels],
        capacity=capacity,
        program_capacities=prog_caps,
        parse_choice=True,
    )
    return dict(programs=programs, row_execution=row_execution)


def _dtype_bytes(dtype: str) -> int:
    return {
        "i8": 1,
        "u8": 1,
        "f16": 2,
        "bf16": 2,
        "u16": 2,
        "i32": 4,
        "u32": 4,
        "f32": 4,
        "u64": 8,
        "f64": 8,
    }[dtype]


def _buffer_row_stride(buf: dict) -> int:
    prod = 1
    for dim in buf["shape"][1:]:
        prod *= dim
    return prod * _dtype_bytes(buf["dtype"])


def _wemm_fused_vision_program(prefix: str, depth: int) -> list[dict]:
    """Fused batched Vision program for WeMM-Embedding-2B S3 (residual+LN+rotate & QKV+RoPE fused)."""
    ops = kernel_ops(f"{prefix}/vision/begin", ["patch", "position"])
    for layer in range(depth):
        norm_in = "norm1_rotate" if layer == 0 else "res2_norm1_rotate"
        ops.extend(
            kernel_ops(
                f"{prefix}/vision/layer{layer}",
                [
                    norm_in,
                    "qkv",
                    "attention",
                    "projection_rotate",
                    "projection",
                    "res1_norm2_rotate",
                    "fc1",
                    "fc2_rotate",
                    "fc2",
                ],
            )
        )
    ops.extend(
        kernel_ops(
            f"{prefix}/vision/end",
            ["merger_res2_norm_rotate", "merge1", "merge2_rotate", "merge2"],
        )
    )
    return ops


def _vision_program(
    prefix: str,
    metadata: dict,
    buffers: set[str],
    depth: int,
    quantized: bool,
    *,
    fused_bias: bool = False,
) -> list[dict]:
    ops = kernel_ops(f"{prefix}/vision/begin", ["patch", "position"])

    def append_op(section: str, role: str, weight: str | None = None):
        if quantized and weight and f"model.visual.{weight}.weight.packed" in buffers:
            if fused_bias:
                ops.extend(
                    kernel_ops(
                        f"{prefix}/vision/{section}",
                        [f"{role}_rotate", f"{role}_unpack", role],
                    )
                )
                return
            ops.extend(
                kernel_ops(f"{prefix}/vision/{section}", [f"{role}_rotate", f"{role}_project"])
            )
        elif quantized and weight and f"model.visual.{weight}.weight.int8" in buffers:
            if fused_bias:
                ops.extend(kernel_ops(f"{prefix}/vision/{section}", [f"{role}_rotate", role]))
                return
            ops.extend(
                kernel_ops(f"{prefix}/vision/{section}", [f"{role}_rotate", f"{role}_project"])
            )
        ops.append(kernel_op(f"{prefix}/vision/{section}/{role}"))

    weight_map = {
        "qkv": "attn.qkv",
        "projection": "attn.proj",
        "fc1": "mlp.linear_fc1",
        "fc2": "mlp.linear_fc2",
    }
    for layer in range(depth):
        for role in (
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
        ):
            w = f"blocks.{layer}.{weight_map[role]}" if role in weight_map else None
            append_op(f"layer{layer}", role, w)
    append_op("end", "norm")
    append_op("end", "merge1", "merger.linear_fc1")
    append_op("end", "merge2", "merger.linear_fc2")
    return ops


def _moe_expert_ops(expanded: bool, planes: bool, cold: bool) -> list[str]:
    names: list[str] = []
    if cold:
        names.extend(["expert_up_cold_planes", "expert_up_cold"])
    if expanded:
        names.append("expert_up_expand")
    if planes:
        names.append("expert_up_planes")
    names.extend(["expert_up", "expert_rotate"])
    if cold:
        names.extend(["expert_down_cold_planes", "expert_down_cold"])
    if expanded:
        names.append("expert_down_expand")
    if planes:
        names.append("expert_down_planes")
    names.extend(["expert_down", "combine"])
    return names


def qwen_rows_plan(
    architecture: str,
    config: dict,
    metadata: dict,
    kernels: list[dict],
) -> dict:
    """Build a complete self-contained Schema-3 CompiledPlan for Qwen3.5 / Qwen3-ASR / Qwen4."""
    is_qwen4 = architecture == "qwen4"
    is_asr = architecture == "qwen3_asr"
    prefix = "qwen4_rows" if is_qwen4 else "qwen_rows"
    text = config.get("text_config", config)
    layers = list(text["layer_types"])
    moe = bool(text.get("num_experts"))
    buf_map = {b["name"]: b for b in metadata["buffers"]}
    buf_names = set(buf_map)
    kernel_names = {k["name"] for k in kernels}
    gdn = metadata.get("gdn_execution") or {}
    deferred_gdn = bool(
        isinstance(gdn.get("decode"), dict) and gdn["decode"].get("kind") == "deferred"
    )
    chunked_gdn = gdn.get("prefill") == "chunked"

    expanded = "MoeExpanded" in buf_names
    planes = "MoeLow" in buf_names
    cold = "MoeColdTileCount" in buf_names

    programs: dict[str, list[dict]] = {}
    begin = ["prepare", "embedding"]
    if metadata.get("vision") or metadata.get("audio"):
        begin.append("overlay")
    if is_qwen4:
        begin.append("hc_init")
    programs[f"{prefix}/begin"] = kernel_ops(f"{prefix}/begin", begin)
    programs[f"{prefix}/end"] = kernel_ops(f"{prefix}/end", ["advance"])
    programs[f"{prefix}/gather"] = kernel_ops(
        f"{prefix}/end", ["gather_last"] if is_qwen4 else ["norm"]
    )
    if is_qwen4:
        programs[f"{prefix}/head_mix"] = kernel_ops(
            f"{prefix}/head", ["mixer_norm", "mixer_down", "mixer_up"]
        )
        programs[f"{prefix}/head"] = kernel_ops(
            f"{prefix}/head", ["quant", "project", "partials", "merge"]
        )
        programs[f"{prefix}/head_last"] = kernel_ops(
            f"{prefix}/head", ["quant", "project", "partials", "merge"]
        )
        programs[f"{prefix}/select"] = kernel_ops(f"{prefix}/end", ["selection"])
    else:
        programs[f"{prefix}/head"] = kernel_ops(
            f"{prefix}/head", ["rotate", "project", "partials", "merge"]
        )
        programs[f"{prefix}/select"] = kernel_ops(f"{prefix}/end", ["selection"])

    prefill_ops = list(programs[f"{prefix}/begin"])
    decode_ops = [copy_op(metadata["token"], metadata["input"], 4), *programs[f"{prefix}/begin"]]
    layer_ends: list[int] = []

    pre_gdn = (
        ["hc_norm", "hc_inject", "hc_down", "hc_up", "quant", "qkv", "z", "ab"]
        if is_qwen4
        else ["norm_rotate", "qkv", "z", "ab"]
    )
    pre_attn = (
        ["hc_norm", "hc_inject", "hc_down", "hc_up", "quant", "q", "k", "v", "idx_qk"]
        if is_qwen4
        else ["norm_rotate", "q", "k", "v"]
    )
    priv_gdn = ["gates", "conv", "history", "recurrent", "gated_norm"]
    priv_qsa_pre = [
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
    ]
    priv_qsa_dec = [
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
    ]
    priv_attn = ["prepare", "attention", "attention_merge"]

    def post_ops(layer: int) -> list[dict]:
        p = f"{prefix}/layer{layer}/post"
        if is_qwen4:
            names = [
                "out_quant",
                "out",
                "hc_combine_norm",
                "hc_inject",
                "hc_down",
                "hc_up",
                "hc_pre_norm",
                "hc_pre_inject",
                "hc_pre_down",
                "hc_pre_up",
                "mlp_quant",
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
                "shared_swiglu",
                "shared_down_quant",
                "shared_down",
                "shared_gate_mul",
                *_moe_expert_ops(expanded, planes, cold),
                "hc_post_norm",
                "hc_post_inject",
                "hc_post_down",
                "hc_post_up",
            ]
            return kernel_ops(p, names)
        names = ["out_quant", "out", "residual1", "post_norm_rotate"]
        if moe:
            names.extend(
                [
                    "router",
                    "topk",
                    "histogram_local",
                    "histogram_offsets",
                    "histogram_finish",
                    "offsets",
                    "tiles",
                    "dispatch",
                ]
            )
        names.extend(["gate", "up", "swiglu_rotate", "swiglu_quantize"])
        if moe:
            names.extend(
                [
                    "shared_down",
                    "shared_gate",
                    "shared_scale",
                    *_moe_expert_ops(expanded, planes, cold),
                ]
            )
        else:
            names.append("down")
        names.append("residual2")
        return kernel_ops(p, names)

    for layer, kind in enumerate(layers):
        if is_qwen4 and layer == 1:
            ple_shared = kernel_ops(
                f"{prefix}/layer1/ple",
                ["ple_quant", "ple_key", "ple_val", "ple_norm_gate", "ple_norm_conv"],
            )
            ple_priv = kernel_ops(f"{prefix}/layer1/ple", ["ple_conv", "ple_history", "ple_add"])
            programs[f"{prefix}/layer1/ple_shared"] = ple_shared
            programs[f"{prefix}/layer1/ple_private"] = ple_priv
            prefill_ops.extend(ple_shared)
            prefill_ops.extend(ple_priv)
            decode_ops.extend(ple_shared)
            decode_ops.extend(ple_priv)
            if f"{prefix}/state/layer1/ple/ple_conv" in kernel_names:
                programs[f"{prefix}/state/layer1/ple"] = kernel_ops(
                    f"{prefix}/state/layer1/ple", ["ple_conv", "ple_history", "ple_add"]
                )

        pre = kernel_ops(
            f"{prefix}/layer{layer}/pre", pre_gdn if kind == "linear_attention" else pre_attn
        )
        programs[f"{prefix}/layer{layer}/pre"] = pre
        if kind == "linear_attention":
            gdn_pre = (
                [
                    "gates",
                    "conv",
                    "history",
                    "chunk_prepare",
                    "chunk_intra",
                    "chunk_state",
                    "chunk_output",
                    "gated_norm",
                ]
                if chunked_gdn
                else list(priv_gdn)
            )
            if (
                deferred_gdn
                and f"{prefix}/layer{layer}/private/recurrent_materialize" in kernel_names
            ):
                idx = (
                    gdn_pre.index("recurrent")
                    if "recurrent" in gdn_pre
                    else gdn_pre.index("chunk_prepare")
                )
                gdn_pre.insert(idx, "recurrent_materialize")
            priv_pre = kernel_ops(f"{prefix}/layer{layer}/private", gdn_pre)
            priv_dec = kernel_ops(f"{prefix}/layer{layer}/private", priv_gdn)
            programs[f"{prefix}/layer{layer}/private"] = priv_pre
        elif is_qwen4:
            priv_pre = kernel_ops(f"{prefix}/layer{layer}/private", priv_qsa_pre)
            priv_dec = kernel_ops(f"{prefix}/layer{layer}/private_decode", priv_qsa_dec)
            programs[f"{prefix}/layer{layer}/private"] = priv_pre
            programs[f"{prefix}/layer{layer}/private_decode"] = priv_dec
        else:
            priv_pre = kernel_ops(f"{prefix}/layer{layer}/private", priv_attn)
            priv_dec = priv_pre
            programs[f"{prefix}/layer{layer}/private"] = priv_pre

        post = post_ops(layer)
        programs[f"{prefix}/layer{layer}/post"] = post

        if (
            f"{prefix}/state/layer{layer}/gates" in kernel_names
            or f"{prefix}/state/layer{layer}/prepare" in kernel_names
            or f"{prefix}/state/layer{layer}/index_query" in kernel_names
        ):
            if kind == "linear_attention":
                st = ["gates", "conv"]
                if f"{prefix}/state/layer{layer}/history" in kernel_names:
                    st.append("history")
                st.extend(["recurrent", "gated_norm"])
            elif is_qwen4:
                st = list(priv_qsa_dec)
            else:
                st = list(priv_attn)
            programs[f"{prefix}/state/layer{layer}"] = kernel_ops(
                f"{prefix}/state/layer{layer}", st
            )

        prefill_ops.extend(pre)
        prefill_ops.extend(priv_pre)
        prefill_ops.extend(post)
        decode_ops.extend(pre)
        decode_ops.extend(priv_dec)
        decode_ops.extend(post)
        if (layer + 1) % 8 == 0 or layer + 1 == len(layers):
            layer_ends.append(len(prefill_ops))

    prefill_ops.extend(programs[f"{prefix}/end"])
    decode_ops.extend(programs[f"{prefix}/end"])
    head_ops = list(programs[f"{prefix}/gather"])
    if is_qwen4:
        head_ops.extend(programs[f"{prefix}/head_mix"])
    head_ops.extend(programs[f"{prefix}/head"])
    head_ops.append(copy_op("HeadLogits", metadata["logits"], metadata["vocab"] * 4))
    head_ops.extend(programs[f"{prefix}/select"])
    decode_ops.extend(head_ops)

    programs["prefill"] = prefill_ops
    programs["head"] = head_ops
    programs["decode"] = decode_ops

    # Packet programs (if compiled)
    if f"{prefix}/packet/tokens" in kernel_names:
        p_begin = ["tokens", "prepare", "embedding"]
        if metadata.get("vision") or metadata.get("audio"):
            p_begin.append("overlay")
        if is_qwen4:
            p_begin.append("hc_init")
        programs[f"{prefix}/packet/begin"] = kernel_ops(f"{prefix}/packet", p_begin)
        p_end = ["advance"]
        if metadata.get("mtp"):
            p_end.append("capture")
        p_end.append("gather_last" if is_qwen4 else "norm")
        programs[f"{prefix}/packet/end"] = kernel_ops(f"{prefix}/packet", p_end)
        programs[f"{prefix}/packet/outputs"] = kernel_ops(f"{prefix}/packet", ["outputs"])

    # Vision & audio programs
    if metadata.get("vision"):
        depth = int(config["vision_config"]["depth"])
        programs["vision"] = _vision_program(prefix, metadata, buf_names, depth, not is_qwen4)
    if is_asr and metadata.get("audio"):
        programs["audio_stem"] = kernel_ops(
            f"{prefix}/audio/stem", ["conv1", "conv2", "conv3", "out"]
        )
        audio_enc = kernel_ops(f"{prefix}/audio/begin", ["position"])
        for layer in range(24):
            audio_enc.extend(
                kernel_ops(
                    f"{prefix}/audio/layer{layer}",
                    ["norm1", "qkv", "attention", "o", "res1", "norm2", "fc1", "fc2", "res2"],
                )
            )
        audio_enc.extend(kernel_ops(f"{prefix}/audio/end", ["norm", "proj1", "proj2"]))
        programs["audio_encoder"] = audio_enc

    # Prefill stages
    stages: list[str] = []
    if layer_ends:
        layer_ends[-1] = len(prefill_ops)
        start = 0
        for idx, end in enumerate(layer_ends):
            stage_name = f"prefill/stage{idx}"
            programs[stage_name] = prefill_ops[start:end]
            stages.append(stage_name)
            start = end
    live_buffers = ["Hidden"] if "Hidden" in buf_names else []
    prefill_plans = [
        dict(
            chunk_tokens=CAPACITY,
            min_tokens=1,
            prefill_program="prefill",
            head_program="head",
            stages=stages,
            live_buffers=live_buffers,
        )
    ]

    # KV growth
    kv = metadata.get("kv_cache") or {}
    base_kv = [n for n in kv.get("buffers", {}) if not n.startswith("Mtp")]
    kv_growth: dict[str, dict] = {}
    if base_kv:
        ws = kv.get("prefill_workspace", {})
        prefill_extra = [n for n in ("IndexScores", "M1IndexScores") if n in ws] if is_qwen4 else []
        decode_extra = [n for n in ("M1IndexScores",) if n in ws] if is_qwen4 else []
        kv_growth["prefill"] = dict(
            position=metadata["position"],
            tokens=CAPACITY,
            length="SegmentLength",
            buffers=base_kv + prefill_extra,
        )
        kv_growth["decode"] = dict(
            position=metadata["position"],
            tokens=1,
            length=None,
            buffers=base_kv + decode_extra,
        )
        for stage in stages:
            kv_growth[stage] = dict(kv_growth["prefill"])

    # Batch layout row strides & state pointer table
    layout = dict(metadata.get("batch_layout") or {})
    if layout:
        row_strides = dict(layout.get("row_strides") or {})
        for b in metadata["buffers"]:
            if (
                b.get("data") is None
                and b["shape"]
                and b["shape"][0] == CAPACITY
                and b["name"] not in row_strides
            ):
                if b["name"] in (
                    "Hidden",
                    "Residual",
                    "Norm",
                    "Qkv",
                    "Z",
                    "AB",
                    "FullX",
                    "FullQ",
                    "FullGate",
                    "Mixer",
                    "Mix",
                    "GateUp",
                    "PleEmb",
                    "PleKey",
                    "PleVal",
                    "PleOut",
                    "HcNorm",
                    "HcInject",
                    "BlockOut",
                    "FullQG",
                    "FullK",
                    "FullV",
                    "IndexQK",
                    "IndexQ",
                    "Selected",
                    "MixerIn",
                ):
                    row_strides[b["name"]] = _buffer_row_stride(b)
        layout["row_strides"] = row_strides

    state_pointer_table = None
    for candidate in ("Qwen4BatchPointers", "QwenBatchPointers"):
        if candidate in buf_names:
            state_pointer_table = dict(buffer=candidate, max_rows=LANES)
            break

    # MTP compiled runtime (if present)
    compiled_mtp = None
    if metadata.get("mtp"):
        spec = metadata["mtp"]
        verify_max = spec["verification_plans"][0]["tokens"]
        warm_max = spec["warm_plans"][0]["tokens"]
        programs["capture"] = kernel_ops(f"{prefix}/capture", ["hidden"])
        if is_qwen4:
            programs["mtp_snapshot"] = [copy_op("MtpPending", "MtpPendingSaved", 4 * 128 * 2)]
            programs["mtp_restore_draft"] = [copy_op("MtpPendingSaved", "MtpPending", 4 * 128 * 2)]
        batch_programs = sorted(p for p in programs if p.startswith(("mtp_", f"{prefix}/verify/")))
        warm_cap = buf_map["MtpHidden"]["shape"][0] if "MtpHidden" in buf_map else LANES
        vtable = spec.get("verification_table")
        table_name = (
            vtable["buffer"]
            if vtable
            else ("Qwen4CommitPointers" if is_qwen4 else "QwenCommitPointers")
        )
        compiled_mtp = dict(
            batch_verification_tokens=list(range(2, verify_max + 1)),
            mixed_verification_tokens=list(range(2, verify_max + 1)),
            batch_draft_profiles=[LANES],
            batch_commit=True,
            commit_state_table=table_name if table_name in buf_names else None,
            batch_warm=True,
            batch_warm_capacity=warm_cap,
            batch_programs=batch_programs,
        )
        if base_kv:
            mtp_kv = [n for n in kv.get("buffers", {}) if n.startswith("Mtp")]
            ws = kv.get("prefill_workspace", {})
            kv_growth["mtp_warm"] = dict(
                position="MtpStep",
                tokens=warm_max,
                length="MtpSegmentLength",
                buffers=mtp_kv + [n for n in ("DraftIndexScores", "DraftM1IndexScores") if n in ws],
            )
            kv_growth["mtp_draft"] = dict(
                position="MtpStep",
                tokens=1,
                length=None,
                buffers=mtp_kv + [n for n in ("DraftM1IndexScores",) if n in ws],
            )
            kv_growth["verify"] = dict(
                position="Step",
                tokens=verify_max,
                length="SegmentLength",
                buffers=base_kv + [n for n in ("VerifyIndexScores",) if n in ws],
            )

    max_cap = CAPACITY
    if metadata.get("vision"):
        max_cap = max(max_cap, metadata["vision"]["max_patches"])
    if metadata.get("audio"):
        max_cap = max(max_cap, metadata["audio"]["max_features"])
    prog_caps: dict[str, int] = {}
    for prog in programs:
        if prog == "vision" and metadata.get("vision"):
            prog_caps[prog] = metadata["vision"]["max_patches"]
        elif prog == "audio_stem" and metadata.get("audio"):
            prog_caps[prog] = metadata["audio"]["stem_chunks"]
        elif prog == "audio_encoder" and metadata.get("audio"):
            prog_caps[prog] = metadata["audio"]["max_features"]
        elif prog.startswith((f"{prefix}/packet/", f"{prefix}/state/", f"{prefix}/head")):
            prog_caps[prog] = LANES
        else:
            prog_caps[prog] = CAPACITY

    row_execution = build_row_variants(
        programs,
        [k["name"] for k in kernels],
        capacity=max_cap,
        program_capacities=prog_caps,
        parse_choice=is_qwen4,
    )

    plan: dict = dict(
        programs=programs,
        prefill_plans=prefill_plans,
        row_execution=row_execution,
        kv_growth=kv_growth,
        segment_controls=dict(length="SegmentLength", last_index="LastIndex"),
    )
    if state_pointer_table:
        plan["state_pointer_table"] = state_pointer_table
    if layout:
        plan["batch_layout"] = layout
    if compiled_mtp:
        plan["mtp"] = compiled_mtp
    return plan
