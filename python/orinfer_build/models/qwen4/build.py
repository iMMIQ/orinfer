"""Build Qwen4-35B-A3B E8P-Q4A8-HQ Schema-2 Rust/TileLang CUDA execution package.

Consumes our quantized Qwen4-35B-A3B E8P-Q4A8-HQ checkpoint:
  - 256 routed experts/layer + MTP Layer 0: lossless K128-repacked E8P-Q4 [4,1] + per-layer signs
  - Dense projections, shared_expert, embed_tokens, lm_head: Hessian-GPTQ W8 (unrotated)
  - HC, norms, routers, conv1d, A_log, dt_bias, vision: BF16/FP32/FP16
  - PLE Layer 1: zero-duplication linked safetensors shards + cache/cpu/inputs.json for mmap NEON
"""

import hashlib
import json
import math

import numpy as np

from orinfer_build.common.gpu import gpu_lock
from orinfer_build.compiler.compile import primitive
from orinfer_build.models.qwen35.build import Builder as Qwen35Builder, run_builder_cli
from orinfer_build.models.qwen4.storage import Weights

CAPACITY = 4096
LANES = 128
HEAD_ROWS = 128


def configuration(config, context):
    if config.get("model_type") not in ("qwen4_moe", "qwen4_moe_text"):
        raise ValueError("Expected Qwen4 MoE checkpoint")
    t = config["text_config"]
    expected = dict(
        hidden_size=2048,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        hc_count=4,
        hc_lowrank=256,
        num_hidden_layers=40,
        vocab_size=248320,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_head_dim=128,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ple_embed_dim=2048,
        ngram_size=3,
        heads_per_ngram=8,
        split_ngram_parts=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        output_gate_type="sigmoid",
        tie_word_embeddings=False,
    )
    layers = [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(expected["num_hidden_layers"])
    ]
    if any(t.get(k) != v for k, v in expected.items()) or t.get("layer_types") != layers:
        raise ValueError("Unsupported Qwen4 arithmetic geometry")
    q = config.get("quantization_config", {})
    for k, v in dict(
        quant_method="orinfer_e8p_q4_int8",
        version=1,
        coefficients=[4, 1],
        rotation="signed-block128",
        scale="fp16-output-row",
        compute_dtype="int8_quality",
        basis_tensor="orinfer.e8p_q4.basis",
        layout="u32-low-coarse-high-residual",
    ).items():
        if q.get(k) != v:
            raise ValueError(f"Unsupported Qwen4 quantization_config.{k}")
    if type(context) is not int or context % 4 != 0 or not 4096 <= context <= 262144:
        raise ValueError("Invalid Qwen4 context capacity (must be a multiple of 4 in 4096..262144)")
    return t


class Builder(Qwen35Builder):
    PREFIX = "qwen4_rows/"
    DEFAULT_PROJECTION_KIND = "w8"

    def __init__(self, source, root, output, cache, context, lock):
        from orinfer_build.models.qwen35 import commit, vision
        from orinfer_build.models.qwen35.compiler import Aot
        from orinfer_build.models.qwen4 import (
            causal_parallel,
            mtp,
            packet,
            parallel,
        )
        from orinfer_build.tuning.row_tuning import RowTuner

        self.source, self.root, self.output = source, root, output
        self.config = json.loads((source / "config.json").read_text())
        self.text = configuration(self.config, context)
        t = self.text
        self.h = t["hidden_size"]
        self.hc_rank = t["hc_lowrank"]
        self.v = t["vocab_size"]
        self.f = t["moe_intermediate_size"]
        self.hk, self.hv = t["linear_num_key_heads"], t["linear_num_value_heads"]
        self.qh, self.kvh = t["num_attention_heads"], t["num_key_value_heads"]
        self.dimension = t["head_dim"]
        self.qkv = (2 * self.hk + self.hv) * 128
        self.mixdim = self.hv * 128
        self.full_q = self.qh * self.dimension
        self.kv_width = self.kvh * self.dimension
        self.idx_qk_dim = (t["indexer_n_heads"] + t["indexer_kv_heads"]) * t["indexer_head_dim"]
        self.architecture = "qwen4"
        self.embedding_q4 = False
        self.context = context
        self.lock = lock
        self.gdn_execution = dict(prefill="sequential", decode=dict(kind="dense"))
        self.weights = Weights(source, root, packed_k=128)
        self.input_assets = self.weights.write_ple_manifest(self.config)

        # Build deterministic weight fingerprint from shard hashes
        idx_meta = self.weights.index.get("metadata", {}).get("orinfer.sha256", {})
        weight_sig = hashlib.sha256(json.dumps(idx_meta, sort_keys=True).encode()).hexdigest()

        self.aot = Aot(
            root / "cache",
            output,
            cache,
            self.weights.buffers,
            compile_lock=lambda: gpu_lock(lock),
            source_modules=(
                "orinfer_build.models.qwen35.compiler",
                "orinfer_build.models.qwen4.build",
                "orinfer_build.models.qwen4.hc",
                "orinfer_build.models.qwen4.qsa",
                "orinfer_build.models.qwen4.moe",
                "orinfer_build.models.qwen4.mtp",
            ),
        )
        self.aot.identity["weights"] = weight_sig
        self.aot.identity["context"] = str(context)
        self.row_tuner = RowTuner(output / "row-tuning", self.aot.identity, self.text)

        self.workspace()
        self.vision = None
        if self.config.get("vision_config"):
            vision.build(self, prefix="qwen4_rows", embed_buffer="Embed", quantized=False)
        self.forward()
        self.head()
        self.mtp = None
        mtp.build(self)
        parallel.build(self)
        packet.build(self)
        causal_parallel.build(self)
        commit.build(self, verify=24, key_prefix="qwen4-commit-", has_ple_qsa=True)
        self.packet_spec = {}
        packet.build_indirect(self)

    def workspace(self):
        from orinfer_build.models.qwen4.qsa import EXPANDED_CAPACITY
        from orinfer_build.quantization.e8p import basis
        from orinfer_build.quantization.vq import e8p_selector_table

        w = self.weights
        h, f, v, c = self.h, self.f, self.v, CAPACITY
        hc_w = 4 * h
        limit = min(self.context, EXPANDED_CAPACITY)

        for name, dtype, shape in [
            ("Embed", "f16", [c, h]),
            ("Hidden", "f16", [c, 4, h]),
            ("HcNorm", "f16", [c, 4, h]),
            ("HcDown", "f16", [c, self.hc_rank]),
            ("HcInject", "f16", [c, 4]),
            ("Norm", "f16", [c, h]),
            ("BlockOut", "f16", [c, h]),
            ("Ple", "f16", [c, h]),
            ("PleKey", "f16", [c, 4, h]),
            ("PleVal", "f16", [c, h]),
            ("PleGated", "f16", [c, 4, h]),
            ("PleNormed", "f16", [c, 4, h]),
            ("PleAdd", "f16", [c, hc_w]),
            ("QKV", "f16", [c, self.qkv]),
            ("Zout", "f16", [c, self.mixdim]),
            ("AB", "f16", [c, 2 * self.hv]),
            ("g", "f32", [c, self.hv]),
            ("Beta", "f32", [c, self.hv]),
            ("Q", "f16", [self.hk, c, 128]),
            ("K", "f16", [self.hk, c, 128]),
            ("V", "f16", [self.hv, c, 128]),
            ("HistoryOut", "f16", [1, 3, self.qkv]),
            ("PositionOut", "i32", [1]),
            ("GdnScratch", "f32", [1]),
            ("Y", "f16", [c, self.mixdim]),
            ("MixerIn", "f16", [c, self.mixdim]),
            ("FullQG", "f16", [c, 2 * self.full_q]),
            ("FullK", "f16", [c, self.kv_width]),
            ("FullV", "f16", [c, self.kv_width]),
            ("IndexQK", "f16", [c, self.idx_qk_dim]),
            ("FullQ", "f16", [c, self.qh, 256]),
            ("FullGate", "f16", [c, self.qh, 256]),
            ("IndexQ", "f16", [c, 4, 128]),
            ("QsaCandidates", "i32", [c, 2048]),
            ("Selected", "i32", [c, 2051]),
            ("QsaKScratch", "f16", [c, 2, 256]),
            ("QsaVScratch", "f16", [c, 2, 256]),
            ("QsaExpandedK", "f16", [limit, 2, 256]),
            ("QsaExpandedV", "f16", [limit, 2, 256]),
            ("QsaMax", "f32", [c, self.qh, 8]),
            ("QsaDen", "f32", [c, self.qh, 8]),
            ("QsaOut", "f32", [c, self.qh, 8, 256]),
            ("GateUp", "f16", [c, 2 * f]),
            ("A8", "i8", [c * max(f, h, self.mixdim, self.full_q)]),
            ("AS", "f16", [c]),
            ("MoeRotA8", "i8", [c, h]),
            ("MoeRotAS", "f16", [c]),
            ("UnusedA8Mask", "u8", [max(f, h, self.mixdim, self.full_q)]),
            ("HeadResidual", "f16", [HEAD_ROWS, 4, h]),
            ("HeadHcNorm", "f16", [HEAD_ROWS, 4, h]),
            ("HeadHcDown", "f16", [HEAD_ROWS, self.hc_rank]),
            ("HeadHidden", "f16", [HEAD_ROWS, h]),
            ("HeadA8", "i8", [HEAD_ROWS, h]),
            ("HeadAS", "f16", [HEAD_ROWS]),
            ("HeadLogits", "f32", [HEAD_ROWS, v]),
            ("GreedyValues", "f32", [HEAD_ROWS * math.ceil(v / 1024)]),
            ("GreedyIndices", "i32", [HEAD_ROWS * math.ceil(v / 1024)]),
            ("GreedyInvalid", "i32", [HEAD_ROWS * math.ceil(v / 1024)]),
            ("Pairs", "i32", [HEAD_ROWS, 2]),
        ]:
            w.fixed(name, dtype, shape)

        for name, dtype, shape in [
            ("Input", "i32", [c]),
            ("Token", "i32", [1]),
            ("TokenStatus", "i32", [1]),
            ("Step", "i32", [1]),
            ("Positions", "i32", [c]),
            ("SeqLength", "i32", [1]),
            ("SegmentLength", "i32", [1]),
            ("LastIndex", "i32", [1]),
            ("Requests", "i32", [c]),
            ("MRopePositions", "i32", [self.context, 3]),
            ("Logits", "f32", [v]),
            ("PleInput", "f16", [c, h]),
            ("PleHistory", "f16", [9, hc_w]),
        ]:
            w.fixed(name, dtype, shape, "sequence")

        self.reset = ["Step", "Token", "TokenStatus", "PleHistory"]
        self.kv = {}
        self.kv_divisors = {}
        self.kv_workspace = {}

        # Demand-mapped QSA score buffers for target prefill (4096) and M1 decode (1)
        for score_name, stride in [
            ("TargetIndexScores", c),
            ("DecodeIndexScores", 1),
        ]:
            w.fixed(score_name, "f32", [self.context // 4 * stride], "workspace")
            self.kv_workspace[score_name] = stride

        for i, kind in enumerate(self.text["layer_types"]):
            if kind == "linear_attention":
                for suffix, dtype, shape in [
                    ("History", "f16", [1, 3, self.qkv]),
                    ("State", "f32", [self.hv, 128, 128]),
                ]:
                    name = f"L{i}_{suffix}"
                    w.fixed(name, dtype, shape, "sequence")
                    self.reset.append(name)
            else:
                for suffix, dtype, shape, stride in [
                    ("KPages", "i8", [self.context, 2, 256], 512),
                    ("VPages", "i8", [self.context, 2, 256], 512),
                    ("KPagesScale", "f16", [self.context, 2, 4], 16),
                    ("VPagesScale", "f16", [self.context, 2, 4], 16),
                    ("Index", "f16", [self.context // 4, 128], 64),
                ]:
                    name = f"L{i}_{suffix}"
                    w.fixed(name, dtype, shape, "sequence")
                    self.kv[name] = stride
                    self.reset.append(name)
                self.kv_divisors[f"L{i}_Index"] = 4
                pend = f"L{i}_Pending"
                w.fixed(pend, "f16", [4, 128], "sequence")
                self.reset.append(pend)

        table = w.array("orinfer.e8p_q4.basis")
        if table.dtype != np.int8 or not np.array_equal(table, basis()):
            raise ValueError("E8P-Q4 basis differs from compiled decoder")
        w.constant("orinfer.e8p_q4.basis", table)
        self.book = w.constant("orinfer.e8p_q4.selectors", e8p_selector_table(table))

    def forward(self):
        from kernels.cuda.model import control, hyperconnection, ple, qwen4
        from kernels.cuda.model.gdn_sequence import _gdn_sequence
        from kernels.cuda.operators.op07_gdn_ab import gdn_ab_tensorcore
        from kernels.cuda.operators.op09_gdn_gates import _compile_gates
        from kernels.cuda.operators.op17_gdn_gated_norm import _compile_gated_norm
        from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile
        from orinfer_build.models.qwen35.gdn import prefill as gdn_prefill
        from orinfer_build.models.qwen4 import hc, moe, qsa

        w = self.weights
        hc_w = 4 * self.h

        self.emit(
            "begin/prepare",
            f"qwen4-prepare-{self.context}",
            lambda: primitive(qwen4.prepare, CAPACITY, self.context, mrope_input=True),
            dict(
                Step="Step",
                Positions="Positions",
                Length="SeqLength",
                SegmentLength="SegmentLength",
                Last="LastIndex",
                Requests="Requests",
                MRope="MRopePositions",
            ),
        )
        self.embedding("begin/embedding", "Input", "Embed")
        self.emit(
            "begin/hc_init",
            f"qwen4-hc-init-{self.h}",
            lambda: primitive(qwen4.hc_init, CAPACITY, self.h, streams=4, dynamic_rows=True),
            dict(Embed="Embed", Hidden="Hidden"),
        )
        self.emit(
            "begin/ple_gather",
            f"qwen4-ple-gather-{self.h}",
            lambda: primitive(qwen4.ple_gather, CAPACITY, self.h, dynamic_rows=True),
            dict(Src="PleInput", Dst="Ple"),
        )

        for i, kind in enumerate(self.text["layer_types"]):
            p = f"model.language_model.layers.{i}"
            pre = f"layer{i}/pre"
            private = f"layer{i}/private"
            post = f"layer{i}/post"

            if i == 1:
                ple_base = p + ".ple"
                self.emit(
                    "layer1/ple_shared/ple_quant",
                    f"a8-{self.h}",
                    lambda: primitive(a8_compile, self.h, self.h, False, False, 256),
                    dict(X="Ple", Mask="UnusedA8Mask", Q="A8", S="AS"),
                )
                self.projection(
                    "layer1/ple_shared/ple_key",
                    ple_base + ".key_proj.weight",
                    hc_w,
                    self.h,
                    "PleKey",
                    kind="w8",
                )
                self.projection(
                    "layer1/ple_shared/ple_val",
                    ple_base + ".value_proj.weight",
                    self.h,
                    self.h,
                    "PleVal",
                    kind="w8",
                )
                self.emit(
                    "layer1/ple_shared/ple_norm_gate",
                    f"ple-norm-gate-{self.h}",
                    lambda: primitive(
                        ple.ple_norm_gate,
                        CAPACITY,
                        self.h,
                        streams=4,
                        dtype="float16",
                        dynamic_rows=True,
                    ),
                    dict(
                        Key="PleKey",
                        Query="Hidden",
                        KeyWeight=w.immutable(
                            ple_base + ".norm_key.weight", cast="float32", shape=[4, self.h]
                        ),
                        QueryWeight=w.immutable(
                            ple_base + ".norm_query.weight", cast="float32", shape=[4, self.h]
                        ),
                        Value="PleVal",
                        Gated="PleGated",
                    ),
                )
                self.emit(
                    "layer1/ple_shared/ple_norm_conv",
                    f"hc-norm-{self.h}-ple",
                    lambda: primitive(
                        hyperconnection.hc_norm,
                        CAPACITY,
                        self.h,
                        streams=4,
                        dtype="float16",
                        dynamic_rows=True,
                    ),
                    dict(
                        Residual="PleGated",
                        Weight=w.immutable(
                            ple_base + ".norm_conv.weight", cast="float32", shape=[4, self.h]
                        ),
                        Normed="PleNormed",
                    ),
                )
                self.emit(
                    "layer1/ple_private/ple_conv",
                    f"ple-conv-{hc_w}",
                    lambda: primitive(
                        ple.ple_conv,
                        CAPACITY,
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
                )
                self.emit(
                    "layer1/ple_private/ple_history",
                    f"ple-history-{hc_w}",
                    lambda: primitive(
                        ple.ple_history,
                        CAPACITY,
                        hc_w,
                        history=9,
                        dtype="float16",
                        dynamic_rows=True,
                    ),
                    dict(Normed="PleNormed", State="PleHistory", NextState="PleHistory"),
                )
                self.emit(
                    "layer1/ple_private/ple_add",
                    f"ple-add-{hc_w}",
                    lambda: primitive(qwen4.ple_add, CAPACITY, hc_w, dynamic_rows=True),
                    dict(Hidden="Hidden", Add="PleAdd"),
                )

            # Attention HC read
            hc.emit_hc_read(
                self,
                pre,
                p + ".attn_hyper_connection",
                residual="Hidden",
                normed="HcNorm",
                down="HcDown",
                out="Norm",
                inject="HcInject",
                rows=CAPACITY,
            )
            self.emit(
                pre + "/quant",
                f"a8-{self.h}",
                lambda: primitive(a8_compile, self.h, self.h, False, False, 256),
                dict(X="Norm", Mask="UnusedA8Mask", Q="A8", S="AS"),
            )

            if kind == "linear_attention":
                base = p + ".linear_attn"
                self.projection(
                    pre + "/qkv", base + ".in_proj_qkv.weight", self.qkv, self.h, "QKV", kind="w8"
                )
                self.projection(
                    pre + "/z", base + ".in_proj_z.weight", self.mixdim, self.h, "Zout", kind="w8"
                )
                ab = w.combined(
                    f"L{i}_AB", [base + ".in_proj_a.weight", base + ".in_proj_b.weight"]
                )
                with gpu_lock(self.lock):
                    ab_sel = self.row_tuner.gdn_ab()
                for suffix, cfg in self.row_choices(ab_sel, CAPACITY):
                    self.emit(
                        pre + "/ab" + suffix,
                        "gdn-ab-" + json.dumps(cfg, sort_keys=True),
                        lambda cfg=cfg: primitive(
                            gdn_ab_tensorcore,
                            __import__("tilelang.language", fromlist=["dynamic"]).dynamic("m"),
                            N=2 * self.hv,
                            K=self.h,
                            **cfg,
                        ),
                        dict(X="Norm", W_ab=ab, Y="AB"),
                    )
                self.emit(
                    private + "/gates",
                    f"gdn-gates-{self.hv}",
                    lambda: primitive(_compile_gates, packed_ab=True, heads=self.hv),
                    dict(
                        A="AB",
                        B="AB",
                        Parameter=w.immutable(base + ".A_log", cast="float32"),
                        DtBias=w.immutable(base + ".dt_bias", cast="float32"),
                        G="g",
                        Beta="Beta",
                    ),
                )
                self.convolution(
                    private + "/conv",
                    dict(
                        X="QKV",
                        W=w.immutable(base + ".conv1d.weight", cast="float16", shape=[self.qkv, 4]),
                        HI=f"L{i}_History",
                        lengths="SegmentLength",
                        positions="Step",
                        Q="Q",
                        K="K",
                        V="V",
                        HO="HistoryOut",
                        positions_out="PositionOut",
                    ),
                )
                with gpu_lock(self.lock):
                    seq_sel = self.row_tuner.gdn_sequence()
                rec_bind = dict(
                    Q="Q",
                    K="K",
                    V="V",
                    G="g",
                    Beta="Beta",
                    State=f"L{i}_State",
                    Prefix="GdnScratch",
                    Out="Y",
                )
                for suffix, cfg in self.row_choices(seq_sel, CAPACITY):
                    self.emit(
                        private + "/recurrent" + suffix,
                        "gdn-recurrent-" + str(cfg["token_unroll"]),
                        lambda cfg=cfg: primitive(
                            _gdn_sequence,
                            CAPACITY,
                            in_place=True,
                            value_tile=16,
                            threads=32,
                            prefetch_qk=True,
                            dynamic_rows=True,
                            key_heads=self.hk,
                            value_heads=self.hv,
                            **cfg,
                        ),
                        rec_bind,
                    )
                gdn_prefill(self, private, i)
                self.emit(
                    private + "/gated_norm",
                    f"gdn-gated-norm-{self.hv}-sigmoid",
                    lambda: primitive(_compile_gated_norm, None, heads=self.hv, gate="sigmoid"),
                    dict(
                        X="Y",
                        Z="Zout",
                        W=w.immutable(base + ".norm.weight", cast="float16"),
                        Y="MixerIn",
                    ),
                )
            else:
                base = p + ".self_attn"
                self.projection(
                    pre + "/q",
                    base + ".q_proj.weight",
                    2 * self.full_q,
                    self.h,
                    "FullQG",
                    kind="w8",
                )
                self.projection(
                    pre + "/k",
                    base + ".k_proj.weight",
                    self.kv_width,
                    self.h,
                    "FullK",
                    kind="w8",
                    min_row=33,
                )
                self.projection(
                    pre + "/v",
                    base + ".v_proj.weight",
                    self.kv_width,
                    self.h,
                    "FullV",
                    kind="w8",
                    min_row=33,
                )
                self.projection(
                    pre + "/idx_qk",
                    base + ".indexer.index_qk_proj.weight",
                    self.idx_qk_dim,
                    self.h,
                    "IndexQK",
                    kind="w8",
                    min_row=33,
                )
                # Fuse k + v + idx_qk for M=1..32 via qsa_kvi_fused!
                self.emit(
                    pre + "/k/rows/1-32",
                    f"qsa-kvi-fused-{self.h}-{CAPACITY}",
                    lambda: primitive(
                        hyperconnection.qsa_kvi_fused, CAPACITY, dynamic_rows=True, K=self.h
                    ),
                    dict(
                        A="A8",
                        AS="AS",
                        Wk=w.immutable(base + ".k_proj.weight.int8"),
                        WSk=w.immutable(base + ".k_proj.weight.scale"),
                        Ok="FullK",
                        Wv=w.immutable(base + ".v_proj.weight.int8"),
                        WSv=w.immutable(base + ".v_proj.weight.scale"),
                        Ov="FullV",
                        Wi=w.immutable(base + ".indexer.index_qk_proj.weight.int8"),
                        WSi=w.immutable(base + ".indexer.index_qk_proj.weight.scale"),
                        Oi="IndexQK",
                    ),
                    CAPACITY,
                )
                self.emit_skip(pre + "/v/skip/1-32", CAPACITY)
                self.emit_skip(pre + "/idx_qk/skip/1-32", CAPACITY)

                # Prefill QSA (fast block-Q dense+sparse + fallback)
                qsa.emit_qsa_private(
                    self,
                    private,
                    base,
                    state_prefix=f"L{i}_",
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
                    scores_buf="TargetIndexScores",
                    output_buf="MixerIn",
                    rows=CAPACITY,
                    dynamic=True,
                    prefill_fast=True,
                )
                # Single-token decode QSA (uses small DecodeIndexScores!)
                qsa.emit_qsa_private(
                    self,
                    f"layer{i}/private_decode",
                    base,
                    state_prefix=f"L{i}_",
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
                    scores_buf="DecodeIndexScores",
                    output_buf="MixerIn",
                    rows=1,
                    dynamic=False,
                    prefill_fast=False,
                )

            # Post: out_proj + MLP HC read (with fused attn HC combine+norm!) + MoE + HC combine
            out_k = self.mixdim if kind == "linear_attention" else self.full_q
            self.emit(
                post + "/out_quant",
                f"a8-{out_k}",
                lambda out_k=out_k: primitive(a8_compile, out_k, out_k, False, False, 256),
                dict(X="MixerIn", Mask="UnusedA8Mask", Q="A8", S="AS"),
            )
            self.projection(
                post + "/out",
                base + (".out_proj.weight" if kind == "linear_attention" else ".o_proj.weight"),
                self.h,
                out_k,
                "BlockOut",
                kind="w8",
            )
            hc.emit_hc_read(
                self,
                post,
                p + ".mlp_hyper_connection",
                residual="Hidden",
                normed="HcNorm",
                down="HcDown",
                out="Norm",
                inject="HcInject",
                combine_block="BlockOut",
                prev_inject="HcInject",
                rows=CAPACITY,
            )
            moe.build(self, post, p + ".mlp", rows=CAPACITY)
            print("BOUND Qwen4 layer", i, kind, flush=True)

        self.emit(
            "end/advance",
            "advance",
            lambda: primitive(control.advance, CAPACITY, dynamic_rows=True),
            dict(Step="Step"),
        )

    def head(self):
        from kernels.cuda.model import qwen4
        from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile
        from orinfer_build.models.qwen4 import hc

        hc_w = 4 * self.h
        self.emit(
            "gather/gather_last",
            f"gather-hc-last-{hc_w}",
            lambda: primitive(qwen4.gather_hc_last, CAPACITY, hc_w, dynamic_rows=False),
            dict(Hidden="Hidden", Last="LastIndex", Out="HeadResidual"),
            CAPACITY,
            dynamic=False,
        )
        for mix_name, rows, dynamic in [
            ("head_mix", HEAD_ROWS, True),
            ("head_mix_last", 1, False),
        ]:
            hc.emit_hc_read(
                self,
                mix_name,
                "model.language_model.hyper_connection_mixer",
                residual="HeadResidual",
                normed="HeadHcNorm",
                down="HeadHcDown",
                out="HeadHidden",
                inject=None,
                rows=rows,
                dynamic=dynamic,
            )
        for name, rows, dynamic in [("head", HEAD_ROWS, True), ("head_last", 1, False)]:
            self.emit(
                name + "/quant",
                f"head-a8-{self.h}-{rows}-{dynamic}",
                lambda: primitive(a8_compile, self.h, self.h, False, False, 256),
                dict(X="HeadHidden", Mask="UnusedA8Mask", Q="HeadA8", S="HeadAS"),
                rows,
                dynamic=dynamic,
            )
            self.projection(
                name + "/project",
                "lm_head.weight",
                self.v,
                self.h,
                "HeadLogits",
                rows=rows,
                dynamic=dynamic,
                head=True,
                kind="w8",
            )
            self.emit_greedy_head(name, rows, dynamic)
        self.emit_selection()

    def _publish_spec(self):
        return dict(
            model="Qwen4-35B-A3B-Orinfer-E8P-Q4A8-HQ",
            weight_parameters=35_000_000_000,
            weight_scope="Qwen4-35B-A3B E8P-Q4A8-HQ: 256E/top-8 E8P-Q4A8 experts + W8 dense/embed/lm_head + BF16 HC/vision + mmap NEON Walsh-128 E8P-Q4 PLE + MTP Layer 0",
            prefill_kind="qwen4_rows",
            extra_metadata=dict(input_assets=self.input_assets),
            extra_kv=dict(prefix_divisors=self.kv_divisors, prefill_workspace=self.kv_workspace),
            include_choice_contracts=True,
            prefer_compat_tokenizer=True,
        )


def main():
    run_builder_cli(__doc__, Builder, "qwen4", 65536)


if __name__ == "__main__":
    main()
