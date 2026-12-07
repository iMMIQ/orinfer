"""Qwen4 MTP Layer 0 (QSA + 256E/top-8 E8P-Q4 MoE + HC) and exact-prefix verification."""

from orinfer_build.compiler.compile import primitive
from orinfer_build.models.qwen4 import hc, moe, qsa

WARM = 4096
VERIFY = 24
RING = 4096


def build(b):
    from kernels.cuda.model import (
        control,
        flash_control,
        flash_mtp,
        hyperconnection,
        ple,
        qwen4,
        speculation,
        speculative_factors,
    )
    from kernels.cuda.model.gdn_sequence import _gdn_sequence, gdn_commit
    from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile
    from kernels.cuda.vision.features import overlay

    w = b.weights
    h, hc_w = b.h, 4 * b.h
    for name, dtype, shape, scope in [
        ("MtpStep", "i32", [1], "sequence"),
        ("MtpInput", "i32", [WARM], "sequence"),
        ("MtpToken", "i32", [1], "sequence"),
        ("MtpStatus", "i32", [1], "sequence"),
        ("MtpSeqLength", "i32", [1], "sequence"),
        ("MtpSegmentLength", "i32", [1], "sequence"),
        ("MtpLastIndex", "i32", [1], "sequence"),
        ("MtpPositions", "i32", [WARM], "sequence"),
        ("MtpCondition", "f16", [WARM, hc_w], "sequence"),
        ("MtpTargetHidden", "f16", [RING, hc_w], "sequence"),
        ("MtpFeatureIndex", "i32", [b.context], "sequence"),
        ("MtpPending", "f16", [4, 128], "sequence"),
        ("MtpPendingSaved", "f16", [4, 128], "sequence"),
        ("MtpLogits", "f32", [1, b.v], "sequence"),
        ("VerificationLogits", "f32", [VERIFY, b.v], "sequence"),
        ("VerificationTokens", "i32", [VERIFY], "sequence"),
        ("VerificationStatus", "i32", [VERIFY], "sequence"),
        ("AcceptedInputs", "i32", [1], "sequence"),
        ("PleHistoryPrefix", "f16", [VERIFY, 9, hc_w], "sequence"),
        ("MtpEmbedding", "f16", [WARM, h], "workspace"),
        ("MtpNormEmb", "f16", [WARM, h], "workspace"),
        ("MtpNormHid", "f16", [WARM, hc_w], "workspace"),
        ("MtpFcEmb", "f16", [WARM, h], "workspace"),
        ("MtpFcHid", "f16", [WARM, 4, h], "workspace"),
        ("MtpHidden", "f16", [WARM, 4, h], "workspace"),
        ("MtpHcNorm", "f16", [WARM, 4, h], "workspace"),
        ("MtpHcDown", "f16", [WARM, b.hc_rank], "workspace"),
        ("MtpHcInject", "f16", [WARM, 4], "workspace"),
        ("MtpNorm", "f16", [WARM, h], "workspace"),
        ("MtpBlockOut", "f16", [WARM, h], "workspace"),
        ("MtpFullQG", "f16", [WARM, 2 * b.full_q], "workspace"),
        ("MtpFullK", "f16", [WARM, b.kv_width], "workspace"),
        ("MtpFullV", "f16", [WARM, b.kv_width], "workspace"),
        ("MtpIndexQK", "f16", [WARM, b.idx_qk_dim], "workspace"),
        ("MtpFullQ", "f16", [WARM, b.qh, 256], "workspace"),
        ("MtpFullGate", "f16", [WARM, b.qh, 256], "workspace"),
        ("MtpIndexQ", "f16", [WARM, 4, 128], "workspace"),
        ("MtpSelected", "i32", [WARM, 2051], "workspace"),
        ("MtpMixerIn", "f16", [WARM, b.full_q], "workspace"),
        ("MtpGateUp", "f16", [WARM, 2 * b.f], "workspace"),
        ("MtpLastResidual", "f16", [1, 4, h], "workspace"),
        ("MtpLastHcNorm", "f16", [1, 4, h], "workspace"),
        ("MtpLastHcDown", "f16", [1, b.hc_rank], "workspace"),
        ("MtpLastHidden", "f16", [1, h], "workspace"),
    ]:
        w.fixed(name, dtype, shape, scope)

    b.reset.extend(["MtpStep", "MtpToken", "MtpStatus", "MtpCondition", "MtpPending"])

    # MTP QSA KV + group-4 index storage (demand-mapped!)
    for suffix, dtype, shape, stride in [
        ("KPages", "i8", [b.context, 2, 256], 512),
        ("VPages", "i8", [b.context, 2, 256], 512),
        ("KPagesScale", "f16", [b.context, 2, 4], 16),
        ("VPagesScale", "f16", [b.context, 2, 4], 16),
        ("Index", "f16", [b.context // 4, 128], 64),
    ]:
        name = "Mtp" + suffix
        w.fixed(name, dtype, shape, "sequence")
        b.kv[name] = stride
        b.reset.append(name)
    b.kv_divisors["MtpIndex"] = 4

    # Demand-mapped QSA score buffers for Draft (512), DraftM1 (1), Verify (8)
    for score_name, stride in [
        ("DraftIndexScores", WARM),
        ("DraftM1IndexScores", 1),
        ("VerifyIndexScores", VERIFY),
    ]:
        w.fixed(score_name, "f32", [b.context // 4 * stride], "workspace")
        b.kv_workspace[score_name] = stride

    def emit(role, key, fn, args, rows=WARM, *, dynamic=True, row_multiplier=1):
        return b.emit(
            "mtp/" + role, key, fn, args, rows, dynamic=dynamic, row_multiplier=row_multiplier
        )

    # 1. MTP Begin: gather -> prepare -> embedding -> [overlay] -> norm_emb -> norm_hid -> fc_emb -> fc_hid -> fuse
    emit(
        "gather",
        f"mtp-gather-{hc_w}-{RING}",
        lambda: primitive(
            speculation.gather_target_hidden, WARM, hc_w, RING, ring=True, dynamic_rows=True
        ),
        dict(Target="MtpTargetHidden", Step="MtpStep", Out="MtpCondition"),
    )
    emit(
        "prepare",
        f"mtp-prepare-{b.context}",
        lambda: primitive(qwen4.prepare, WARM, b.context, mrope_input=True),
        dict(
            Step="MtpStep",
            Positions="MtpPositions",
            Length="MtpSeqLength",
            SegmentLength="MtpSegmentLength",
            Last="MtpLastIndex",
            Requests="Requests",
            MRope="MRopePositions",
        ),
    )
    b.embedding("mtp/embedding", "MtpInput", "MtpEmbedding", WARM)
    if b.vision is not None:
        emit(
            "overlay",
            f"mtp-overlay-{b.context}",
            lambda: primitive(
                overlay, WARM, h, b.context, b.vision["max_features"], dynamic_rows=True
            ),
            dict(
                Embedding="MtpEmbedding",
                Features="Features",
                Index="MtpFeatureIndex",
                Position="MtpStep",
            ),
        )
    emit(
        "norm_emb",
        f"mtp-norm-{h}",
        lambda: primitive(flash_mtp.norm, WARM, h, dynamic_rows=True),
        dict(
            X="MtpEmbedding",
            Gamma=w.plus_one_f32("mtp.pre_fc_norm_embedding.weight"),
            Out="MtpNormEmb",
        ),
    )
    emit(
        "norm_hid",
        f"mtp-norm-{hc_w}",
        lambda: primitive(flash_mtp.norm, WARM, hc_w, dynamic_rows=True),
        dict(
            X="MtpCondition",
            Gamma=w.plus_one_f32("mtp.pre_fc_norm_hidden.weight"),
            Out="MtpNormHid",
        ),
    )
    emit(
        "fc_emb",
        f"mtp-fc-emb-{h}",
        lambda: primitive(qwen4.bf16_linear, WARM, h, h, dynamic_rows=True),
        dict(
            X="MtpNormEmb",
            W=w.immutable("mtp.fc_embedding.weight"),
            Out="MtpFcEmb",
        ),
    )
    emit(
        "fc_hid",
        f"mtp-fc-hid-{h}",
        lambda: primitive(qwen4.bf16_linear, WARM * 4, h, h, dynamic_rows=True),
        dict(
            X="MtpNormHid",
            W=w.immutable("mtp.fc_hidden.weight"),
            Out="MtpFcHid",
        ),
        rows=WARM * 4,
        row_multiplier=4,
    )
    emit(
        "fuse",
        f"mtp-fuse-{h}",
        lambda: primitive(flash_mtp.fuse, WARM, h, branches=4, dynamic_rows=True),
        dict(Embedding="MtpFcEmb", Hidden="MtpFcHid", Out="MtpHidden"),
    )

    # 2. MTP Pre (attn HC + QSA W8 projections)
    lp = "mtp.layers.0"
    hc.emit_hc_read(
        b,
        "mtp/pre",
        lp + ".attn_hyper_connection",
        residual="MtpHidden",
        normed="MtpHcNorm",
        down="MtpHcDown",
        out="MtpNorm",
        inject="MtpHcInject",
        rows=WARM,
    )
    b.emit(
        "mtp/pre/quant",
        f"mtp-a8-{h}",
        lambda: primitive(a8_compile, h, h, False, False, 256),
        dict(X="MtpNorm", Mask="UnusedA8Mask", Q="A8", S="AS"),
        WARM,
    )
    sa = lp + ".self_attn"
    b.projection(
        "mtp/pre/q", sa + ".q_proj.weight", 2 * b.full_q, h, "MtpFullQG", rows=WARM, kind="w8"
    )
    b.projection(
        "mtp/pre/k",
        sa + ".k_proj.weight",
        b.kv_width,
        h,
        "MtpFullK",
        rows=WARM,
        kind="w8",
        min_row=33,
    )
    b.projection(
        "mtp/pre/v",
        sa + ".v_proj.weight",
        b.kv_width,
        h,
        "MtpFullV",
        rows=WARM,
        kind="w8",
        min_row=33,
    )
    b.projection(
        "mtp/pre/idx_qk",
        sa + ".indexer.index_qk_proj.weight",
        b.idx_qk_dim,
        h,
        "MtpIndexQK",
        rows=WARM,
        kind="w8",
        min_row=33,
    )
    # Fuse k + v + idx_qk for small M (1..32) via qsa_kvi_fused!
    b.emit(
        "mtp/pre/k/rows/1-32",
        f"qsa-kvi-fused-{h}-{WARM}",
        lambda: primitive(hyperconnection.qsa_kvi_fused, WARM, dynamic_rows=True, K=h),
        dict(
            A="A8",
            AS="AS",
            Wk=w.immutable(sa + ".k_proj.weight.int8"),
            WSk=w.immutable(sa + ".k_proj.weight.scale"),
            Ok="MtpFullK",
            Wv=w.immutable(sa + ".v_proj.weight.int8"),
            WSv=w.immutable(sa + ".v_proj.weight.scale"),
            Ov="MtpFullV",
            Wi=w.immutable(sa + ".indexer.index_qk_proj.weight.int8"),
            WSi=w.immutable(sa + ".indexer.index_qk_proj.weight.scale"),
            Oi="MtpIndexQK",
        ),
        WARM,
    )
    for skip_role in ("v", "idx_qk"):
        b.emit_skip(f"mtp/pre/{skip_role}/skip/1-32", WARM)

    # 3. MTP Private QSA (warm 1..512 + draft M=1)
    qsa.emit_qsa_private(
        b,
        "mtp",
        sa,
        state_prefix="Mtp",
        position="MtpStep",
        mrope="MRopePositions",
        qg="MtpFullQG",
        k_in="MtpFullK",
        v_in="MtpFullV",
        idx_qk="MtpIndexQK",
        q_buf="MtpFullQ",
        gate_buf="MtpFullGate",
        idx_q_buf="MtpIndexQ",
        selected_buf="MtpSelected",
        scores_buf="DraftIndexScores",
        output_buf="MtpMixerIn",
        rows=WARM,
        dynamic=True,
        prefill_fast=False,
    )
    # Dedicated M=1 score/select kernels for mtp_draft using DraftM1IndexScores
    from kernels.cuda.model import qsa as qsa_k, qsa_selection

    emit(
        "index_scores_draft",
        f"qsa-idx-scores-m1-{b.context}",
        lambda: primitive(
            qsa_k.index_scores,
            1,
            b.context,
            dynamic_rows=False,
            stripes=8,
            query_major=True,
            query_tile=4,
            key_tile=64,
        ),
        dict(Query="MtpIndexQ", Cache="MtpIndex", Position="MtpStep", Scores="DraftM1IndexScores"),
        rows=1,
        dynamic=False,
    )
    emit(
        "select_partial_draft",
        f"qsa-sel-stream-m1-{b.context}",
        lambda: primitive(
            qsa_selection.select_streaming,
            1,
            b.context,
            False,
            parts=2,
            query_major=True,
            dense_scores=True,
            direct_blocks=2048,
        ),
        dict(Scores="DraftM1IndexScores", Position="MtpStep", Selected="QsaCandidates"),
        rows=1,
        dynamic=False,
    )
    emit(
        "select_merge_draft",
        f"qsa-sel-merge-m1-{b.context}",
        lambda: primitive(
            qsa_selection.merge,
            1,
            2,
            False,
            threads=256,
            warp_sort=True,
            score_capacity=b.context,
            direct_blocks=2048,
        ),
        dict(
            Candidates="QsaCandidates",
            Position="MtpStep",
            Selected="MtpSelected",
            Scores="DraftM1IndexScores",
        ),
        rows=1,
        dynamic=False,
    )

    # 4. MTP Post (o_proj + MLP HC + E8P-Q4 MoE + W8 shared_expert)
    b.emit(
        "mtp/post/out_quant",
        f"mtp-a8-{b.full_q}",
        lambda: primitive(a8_compile, b.full_q, b.full_q, False, False, 256),
        dict(X="MtpMixerIn", Mask="UnusedA8Mask", Q="A8", S="AS"),
        WARM,
    )
    b.projection(
        "mtp/post/out", sa + ".o_proj.weight", h, b.full_q, "MtpBlockOut", rows=WARM, kind="w8"
    )
    hc.emit_hc_read(
        b,
        "mtp/post",
        lp + ".mlp_hyper_connection",
        residual="MtpHidden",
        normed="MtpHcNorm",
        down="MtpHcDown",
        out="MtpNorm",
        inject="MtpHcInject",
        combine_block="MtpBlockOut",
        prev_inject="MtpHcInject",
        rows=WARM,
    )
    moe.build(
        b,
        "mtp/post",
        lp + ".mlp",
        norm="MtpNorm",
        gate_up="MtpGateUp",
        output="MtpBlockOut",
        residual="MtpHidden",
        inject="MtpHcInject",
        rows=WARM,
    )

    # 5. MTP Advance + Gather + Mixer + Selection
    emit(
        "advance",
        "mtp-advance",
        lambda: primitive(control.advance, WARM, dynamic_rows=True),
        dict(Step="MtpStep"),
    )
    emit(
        "gather_last",
        f"mtp-gather-last-{hc_w}",
        lambda: primitive(qwen4.gather_hc_last, WARM, hc_w, dynamic_rows=False),
        dict(Hidden="MtpHidden", Last="MtpLastIndex", Out="MtpLastResidual"),
        rows=1,
        dynamic=False,
    )
    hc.emit_hc_read(
        b,
        "mtp",
        "mtp.hyper_connection_mixer",
        residual="MtpLastResidual",
        normed="MtpLastHcNorm",
        down="MtpLastHcDown",
        out="MtpLastHidden",
        inject=None,
        rows=1,
        dynamic=False,
    )
    emit(
        "selection",
        "mtp-selection",
        lambda: primitive(flash_control.selection),
        dict(Pair="Pairs", Token="MtpToken", Status="MtpStatus"),
        rows=1,
        dynamic=False,
    )

    # 6. Target capture -> MtpTargetHidden ring
    b.emit(
        "capture/hidden",
        f"capture-hc-{hc_w}-{RING}",
        lambda: primitive(flash_control.capture, 4096, hc_w, ring=RING, dynamic_rows=True),
        dict(Hidden="Hidden", Position="Step", Ring="MtpTargetHidden"),
    )

    # 7. Single-request Verification & Restore programs across all 40 layers
    for layer, kind in enumerate(b.text["layer_types"]):
        if layer == 1:
            ple_base = "model.language_model.layers.1.ple"
            b.emit(
                "verify/layer1/ple_prefix",
                f"ple-history-prefix-{hc_w}",
                lambda: primitive(flash_mtp.history_prefix, VERIFY, hc_w, 9, dynamic_rows=True),
                dict(X="PleNormed", State="PleHistory", Prefix="PleHistoryPrefix"),
                VERIFY,
            )
            b.emit(
                "verify/layer1/ple_conv",
                f"ple-conv-{hc_w}-v{VERIFY}",
                lambda: primitive(
                    ple.ple_conv,
                    VERIFY,
                    hc_w,
                    taps=4,
                    dilation=3,
                    dtype="float16",
                    dynamic_rows=True,
                ),
                dict(
                    Normed="PleNormed",
                    Gated="PleGated",
                    State="PleHistory",
                    Weight=w.immutable(
                        ple_base + ".conv1d.weight", cast="float16", shape=[hc_w, 4]
                    ),
                    Output="PleAdd",
                ),
                VERIFY,
            )
            b.emit(
                "verify/layer1/ple_history",
                f"ple-history-{hc_w}-v{VERIFY}",
                lambda: primitive(
                    ple.ple_history, VERIFY, hc_w, history=9, dtype="float16", dynamic_rows=True
                ),
                dict(Normed="PleNormed", State="PleHistory", NextState="PleHistory"),
                VERIFY,
            )
            b.emit(
                "verify/layer1/ple_add",
                f"ple-add-{hc_w}-v{VERIFY}",
                lambda: primitive(qwen4.ple_add, VERIFY, hc_w, dynamic_rows=True),
                dict(Hidden="Hidden", Add="PleAdd"),
                VERIFY,
            )
            b.emit(
                "restore/layer1/ple_history",
                f"ple-restore-{hc_w}",
                lambda: primitive(
                    speculation.select_prefix, VERIFY, 9 * hc_w, "float16", dynamic_rows=True
                ),
                dict(Prefix="PleHistoryPrefix", Count="AcceptedInputs", State="PleHistory"),
                VERIFY,
            )

        if kind == "linear_attention":
            for suffix, dtype, shape in [
                ("HistoryPrefixes", "f16", [VERIFY, 3, b.qkv]),
                ("VerifyK", "f16", [b.hk, VERIFY, 128]),
                ("VerifyG", "f32", [VERIFY, b.hv]),
                ("VerifyUpdate", "f32", [VERIFY, b.hv, 128]),
            ]:
                w.fixed(f"L{layer}_{suffix}", dtype, shape, "sequence")
            b.emit(
                f"verify/layer{layer}/history",
                f"gdn-history-prefix-{b.qkv}",
                lambda: primitive(flash_mtp.history_prefix, VERIFY, b.qkv, 3, dynamic_rows=True),
                dict(X="QKV", State=f"L{layer}_History", Prefix=f"L{layer}_HistoryPrefixes"),
                VERIFY,
            )
            b.emit(
                f"verify/layer{layer}/recurrent",
                f"gdn-verify-seq-{b.hk}-{b.hv}",
                lambda: primitive(
                    _gdn_sequence,
                    VERIFY,
                    value_tile=16,
                    threads=32,
                    compact=True,
                    dynamic_rows=True,
                    key_heads=b.hk,
                    value_heads=b.hv,
                ),
                dict(
                    Q="Q",
                    K="K",
                    V="V",
                    G="g",
                    Beta="Beta",
                    State=f"L{layer}_State",
                    Prefix=f"L{layer}_VerifyUpdate",
                    Out="Y",
                ),
                VERIFY,
            )
            b.emit(
                f"verify/layer{layer}/factors",
                f"gdn-factors-{b.hk}-{b.hv}",
                lambda: primitive(
                    speculative_factors.save_gdn_factors,
                    VERIFY,
                    dynamic_rows=True,
                    key_heads=b.hk,
                    value_heads=b.hv,
                ),
                dict(
                    K="K",
                    G="g",
                    SavedK=f"L{layer}_VerifyK",
                    SavedG=f"L{layer}_VerifyG",
                ),
                VERIFY,
            )
            b.emit(
                f"restore/layer{layer}/state",
                f"gdn-commit-{b.hk}-{b.hv}",
                lambda: primitive(
                    gdn_commit,
                    VERIFY,
                    value_tile=16,
                    key_heads=b.hk,
                    value_heads=b.hv,
                    dynamic_rows=True,
                ),
                dict(
                    K=f"L{layer}_VerifyK",
                    G=f"L{layer}_VerifyG",
                    Update=f"L{layer}_VerifyUpdate",
                    Accepted="AcceptedInputs",
                    State=f"L{layer}_State",
                ),
                VERIFY,
            )
            b.emit(
                f"restore/layer{layer}/history",
                f"gdn-restore-hist-{b.qkv}",
                lambda: primitive(
                    speculation.select_prefix, VERIFY, 3 * b.qkv, "float16", dynamic_rows=True
                ),
                dict(
                    Prefix=f"L{layer}_HistoryPrefixes",
                    Count="AcceptedInputs",
                    State=f"L{layer}_History",
                ),
                VERIFY,
            )
        else:
            w.fixed(f"L{layer}_PendingPrefix", "f16", [VERIFY, 4, 128], "sequence")
            qsa.emit_qsa_private(
                b,
                f"verify/layer{layer}",
                f"model.language_model.layers.{layer}.self_attn",
                state_prefix=f"L{layer}_",
                position="Step",
                mrope="MRopePositions",
                qg="FullQG",
                k_in="FullK",
                v_in="FullV",
                idx_qk="IndexQK",
                q_buf="FullQ",
                gate_buf="FullGate",
                idx_q_buf="IndexQ",
                selected_buf="Selected",
                scores_buf="VerifyIndexScores",
                output_buf="MixerIn",
                rows=VERIFY,
                dynamic=True,
                prefill_fast=False,
                pending_prefix=f"L{layer}_PendingPrefix",
            )
            b.emit(
                f"restore/layer{layer}/pending",
                "qsa-restore-pending",
                lambda: primitive(
                    speculation.select_prefix, VERIFY, 4 * 128, "float16", dynamic_rows=True
                ),
                dict(
                    Prefix=f"L{layer}_PendingPrefix",
                    Count="AcceptedInputs",
                    State=f"L{layer}_Pending",
                ),
                VERIFY,
            )

    b.emit(
        "verify/gather_all",
        f"gather-hc-all-{hc_w}",
        lambda: primitive(qwen4.gather_hc_all, VERIFY, hc_w, dynamic_rows=True),
        dict(Hidden="Hidden", Out="HeadResidual"),
        VERIFY,
    )
    from kernels.cuda.model import causal_rows

    b.emit(
        "verify/logits",
        f"verify-logits-{b.v}",
        lambda: primitive(causal_rows.copy, VERIFY, b.v, "float32"),
        dict(Source="HeadLogits", Destination="VerificationLogits"),
        VERIFY,
    )
    b.emit(
        "verify/selections",
        f"verify-selections-{VERIFY}",
        lambda: primitive(flash_control.selections, VERIFY, dynamic_rows=True),
        dict(Pair="Pairs", Tokens="VerificationTokens", Status="VerificationStatus"),
        VERIFY,
    )

    b.mtp = dict(
        draft_program="mtp_draft",
        position="MtpStep",
        input="MtpInput",
        token="MtpToken",
        status="MtpStatus",
        draft_logits="MtpLogits",
        verification_tokens="VerificationTokens",
        verification_status="VerificationStatus",
        verification_logits="VerificationLogits",
        accepted_inputs="AcceptedInputs",
        target_length="SeqLength",
        hidden_ring="MtpTargetHidden",
        feature_index="MtpFeatureIndex" if b.vision is not None else None,
        commit_always=True,
        shared_verification_state=True,
        default_verification_tokens=4,
        draft_snapshot_program="mtp_snapshot",
        draft_restore_program="mtp_restore_draft",
        warm_plans=[dict(tokens=WARM, min_tokens=1, program="mtp_warm", head_program="mtp_head")],
        verification_plans=[
            dict(
                tokens=VERIFY,
                min_tokens=2,
                program="verify",
                restore_program="restore",
                capture_program="capture",
            )
        ],
        capture_plans=[dict(tokens=1, program="capture"), dict(tokens=4096, program="capture")],
    )
