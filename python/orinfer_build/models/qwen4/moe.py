"""Qwen4 MoE FFN: W8 shared expert + 256E/top-8 E8P-Q4 routed experts (per-layer signs)."""

from orinfer_build.compiler.compile import primitive
from orinfer_build.models.qwen35.moe import (
    banks as qwen35_banks,
    emitter,
    projections as qwen35_projections,
    workspace as qwen35_workspace,
)


def build(
    b,
    section,
    prefix,
    *,
    norm="Norm",
    gate_up="GateUp",
    output="BlockOut",
    residual="Hidden",
    inject="HcInject",
    rows=4096,
):
    from kernels.cuda.model import hyperconnection as hc, moe, qwen4, rotation_a8
    from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile
    from orinfer_build.common.gpu import gpu_lock
    from orinfer_build.tuning.expert_tuning import MoeTuner

    qwen35_workspace(b)
    w, h, f = b.weights, b.h, b.f
    e, top = b.text["num_experts"], b.text["num_experts_per_tok"]
    bank_up, bank_down = qwen35_banks(b, prefix, draft=False)
    signs_up = w.immutable(prefix + ".experts.gate_up_proj.signs")
    signs_down = w.immutable(prefix + ".experts.down_proj.signs")
    emit = emitter(b, section, rows)

    # 1. Unrotated A8 quantization of Norm for W8 shared_expert.{gate,up}_proj
    emit(
        "mlp_quant",
        a8_compile,
        dict(X=norm, Mask="UnusedA8Mask", Q="A8", S="AS"),
        h,
        h,
        False,
        False,
        256,
    )
    # 2. Rotated A8 quantization of Norm using THIS layer's gate_up_proj.signs for routed E8P-Q4 experts
    with gpu_lock(b.lock):
        rot_in = b.row_tuner.activation_rotation(h, False)
    rot_in_cfg = rot_in["configs"][int(rot_in["default"])]
    emit(
        "mlp_rotate",
        rotation_a8.rotate_activation_a8,
        dict(X=norm, Signs=signs_up, Q="MoeRotA8", S="MoeRotAS"),
        rows,
        h,
        False,
        **rot_in_cfg,
    )

    # 3. Router + shared_expert_gate (BF16 -> FP16 combined weight, FP32 logits)
    router = w.combined(
        prefix + ".router", [prefix + ".gate.weight", prefix + ".shared_expert_gate.weight"]
    )
    if not hasattr(b, "moe_router_tuner"):
        b.moe_router_tuner = MoeTuner(b.output / "moe-tuning", b.aot.identity)
    with gpu_lock(b.lock):
        router_selection = b.moe_router_tuner.router(h, e)
        topk_selection = b.moe_router_tuner.topk(e, top)
    for suffix, config in b.row_choices(router_selection, rows):
        emit(
            "router",
            moe.router_projection,
            dict(X=norm, W=router, Logits="MoeLogits", SharedGate="MoeGate"),
            rows,
            h,
            e,
            suffix=suffix,
            **config,
        )
    for suffix, config in b.row_choices(topk_selection, rows):
        options = {k: v for k, v in config.items() if k != "algorithm"}
        emit(
            "topk",
            moe.router_topk_warp if config["algorithm"] == "warp" else moe.router_topk,
            dict(Logits="MoeLogits", IDs="MoeIDs", Prob="MoeProb"),
            rows,
            e,
            top,
            suffix=suffix,
            **options,
        )
    emit(
        "histogram_local",
        moe.expert_histogram_local,
        dict(IDs="MoeIDs", Partial="MoePartial", Slots="MoeRelative"),
        rows,
        e,
        top,
    )
    emit(
        "histogram_offsets",
        moe.expert_histogram_offsets,
        dict(Partial="MoePartial", Offsets="MoeSegmentOffsets", Counts="MoeCounts"),
        rows,
        e,
        top,
    )
    emit(
        "histogram_finish",
        moe.expert_histogram_finish,
        dict(IDs="MoeIDs", Offsets="MoeSegmentOffsets", Slots="MoeRelative"),
        rows,
        e,
        top,
    )
    # 4. Dispatch rotated MoeRotA8/MoeRotAS to MoeA8/MoeAS
    emit(
        "dispatch",
        moe.expert_dispatch,
        dict(
            A="MoeRotA8",
            Scale="MoeRotAS",
            IDs="MoeIDs",
            RelativeSlot="MoeRelative",
            RowOffsets="MoeOffsets",
            D="MoeA8",
            DS="MoeAS",
            SlotMap="MoeSlots",
        ),
        rows,
        h,
        e,
        top,
        h,
    )

    # 5. W8 Shared Expert (unrotated!)
    for role, offset in (("gate", 0), ("up", f)):
        b.projection(
            section + "/shared_" + role,
            prefix + ".shared_expert." + role + "_proj.weight",
            f,
            h,
            gate_up,
            stride=2 * f,
            offset=offset,
            rows=rows,
            kind="w8",
        )
    emit(
        "shared_swiglu_quant",
        a8_compile,
        dict(X=gate_up, Mask="UnusedA8Mask", Q="A8", S="AS"),
        f,
        f,
        False,
        True,
        256,
    )
    b.projection(
        section + "/shared_down",
        prefix + ".shared_expert.down_proj.weight",
        h,
        f,
        "MoeShared",
        rows=rows,
        kind="w8",
    )

    # 6. Routed E8P-Q4 experts (using per-layer down_proj.signs for expert_rotate!)
    with gpu_lock(b.lock):
        rot_dn = b.row_tuner.activation_rotation(f, True, multiplier=top)
    rot_dn_cfg = rot_dn["configs"][int(rot_dn["default"])]
    emit(
        "expert_rotate",
        rotation_a8.rotate_activation_a8,
        dict(X="MoeGateUp", Signs=signs_down, Q="MoeDownA8", S="MoeDownAS"),
        rows * top,
        f,
        True,
        multiplier=top,
        **rot_dn_cfg,
    )
    qwen35_projections(b, section, bank_up, bank_down, rows=rows, draft=False)

    # 7. Combine routed + shared expert -> BlockOut (vec4 for decode, standard for prefill)
    emit(
        "combine",
        moe.moe_combine,
        dict(
            Expert="MoeOutput",
            SlotMap="MoeSlots",
            Prob="MoeProb",
            Shared="MoeShared",
            SharedGate="MoeGate",
            Output=output,
        ),
        rows,
        h,
        rows * top,
        top,
    )
    b.emit(
        f"{section}/combine/rows/1-{min(rows, 128)}",
        f"moe-combine-vec4-{h}-{top}-{min(rows, 128)}",
        lambda: primitive(hc.moe_combine_vec4, min(rows, 128), H=h, top_k=top, dynamic_rows=True),
        dict(
            Expert="MoeOutput",
            Output=output,
            Prob="MoeProb",
            Shared="MoeShared",
            SharedGate="MoeGate",
            SlotMap="MoeSlots",
        ),
        min(rows, 128),
    )

    # 8. Inject BlockOut back into 4-stream HC residual
    b.emit(
        section + "/hc_combine",
        f"hc-combine-only-{h}-{rows}",
        lambda: primitive(qwen4.hc_combine_only, rows, h, streams=4, dynamic_rows=True),
        dict(Block=output, Hidden=residual, Inject=inject),
        rows,
    )
