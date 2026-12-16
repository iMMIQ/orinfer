"""Build a complete-sequence Qwen3.5 d3-code-readout-v1 E8P execution package."""

import hashlib
import json
import math
import shutil
import subprocess

import numpy as np

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.common.gpu import gpu_lock
from orinfer_build.compiler.compile import primitive
from orinfer_build.contracts.plan import decision_plan
from orinfer_build.contracts.projection_policy import encoder_configs
from orinfer_build.contracts.vision import validate_vision
from orinfer_build.models.encoder import encoder_parser, validate_row_choices
from orinfer_build.models.qwen35_decision.config import (
    configuration,
    signature,
    validate_decision_config,
)
from orinfer_build.packaging.compact import compact_package
from orinfer_build.packaging.frontend import prepare_chat_template, prepare_tokenizer
from orinfer_build.packaging.publication import atomic_model

DEFAULT_CONTEXT = 8192
DEFAULT_PATCHES = 8192
GDN_CHUNK_C = 32
GDN_CHUNK_BV = 32


class Builder:
    kernel_prefix = "qwen_decision"

    def __init__(self, args, root):
        from orinfer_build.models.qwen35.compiler import Aot
        from orinfer_build.models.qwen35.storage import Weights
        from orinfer_build.quantization.e8p import basis
        from orinfer_build.quantization.vq import e8p_selector_table

        self.args = args
        self.root = root
        self.config = json.loads((args.source / "config.json").read_text())
        self.decision_config = validate_decision_config(
            json.loads((args.source / "decision_config.json").read_text())
        )
        self.text = configuration(self.config, self.decision_config, quantized=True)
        self.vision_cfg = self.config["vision_config"]
        validate_vision(self.vision_cfg, self.text["hidden_size"])

        self.state = json.loads((args.source / "progress.json").read_text())
        if not self.state.get("complete"):
            raise ValueError("Quantization must finish before building")

        t = self.text
        self.capacity = args.context
        self.patches = args.patches
        self.h = t["hidden_size"]
        self.f = t["intermediate_size"]
        self.vocab = t["vocab_size"]
        self.hk = t["linear_num_key_heads"]
        self.hv = t["linear_num_value_heads"]
        self.qh = t["num_attention_heads"]
        self.kvh = t["num_key_value_heads"]
        self.dim = t["head_dim"]
        self.qkv = (2 * self.hk + self.hv) * 128
        self.mixdim = self.hv * 128
        self.qproj = self.qh * self.dim * 2
        self.kv_width = self.kvh * self.dim
        self.fullx = self.qproj + 2 * self.kv_width
        self.classes = len(self.decision_config["codes"])
        self.attention_mode = self.decision_config["attention_mode"]
        if self.mixdim != self.qh * self.dim:
            raise ValueError("Expected equal GDN and full-attention output widths")

        self.w = Weights(args.source, root, packed_k=128)
        self.lock = None if args.gpu_lock_held else args.gpu_lock
        self.aot = Aot(
            root / "cache",
            args.output,
            args.cache,
            self.w.buffers,
            compile_lock=lambda: gpu_lock(self.lock),
            source_modules=(
                "orinfer_build.models.qwen35.compiler",
                "orinfer_build.models.qwen35_decision.config",
                "orinfer_build.models.qwen35_decision.build",
                "kernels.cuda.model.decision",
            ),
        )
        self.aot.identity["weights"] = hashlib.sha256(self.state["contract"].encode()).hexdigest()
        self.aot.identity["decision_capacity"] = str(self.capacity)
        self.aot.identity["decision_patches"] = str(self.patches)
        self.aot.identity["decision_attention_mode"] = self.attention_mode
        self.tuned = {}

        v = self.vision_cfg
        widths = {self.h, self.f}
        if self.config["quantization_config"].get("vision") == "e8p_q4":
            widths.update(
                k
                for k in (v["hidden_size"], v["intermediate_size"], 4 * v["hidden_size"])
                if k % 128 == 0
            )
        self.signs = {}
        for k in sorted(widths):
            name = f"orinfer.rotation.k{k}.signs"
            signs = self.w.array(name)
            if signs.dtype != np.int8 or signs.shape != (k,) or not np.isin(signs, [-1, 1]).all():
                raise ValueError(f"Invalid rotation signs for width {k}")
            self.signs[k] = self.w.constant(name, signs)

        original_basis = self.w.array("orinfer.e8p_q4.basis")
        if original_basis.dtype != np.int8 or not np.array_equal(original_basis, basis()):
            raise ValueError("Encoded E8P basis differs from compiled decoder")
        self.w.constant("orinfer.e8p_q4.basis", original_basis)
        self.book = self.w.constant("E8PBook", e8p_selector_table(original_basis))

        self.workspace()
        self.build_vision()
        self.build_text()

    def workspace(self):
        w = self.w
        c = self.capacity
        for name, dtype, shape in [
            ("Input", "i32", [c]),
            ("Control", "i32", [1]),
            ("Step", "i32", [1]),
            ("Positions", "i32", [c]),
            ("SeqLength", "i32", [1]),
            ("SegmentLength", "i32", [1]),
            ("LastIndex", "i32", [1]),
            ("Hidden", "f16", [c, self.h]),
            ("R0", "f32", [c, self.h]),
            ("R1", "f32", [c, self.h]),
            ("Norm", "f16", [c, self.h]),
            ("QKV", "f16", [c, self.qkv]),
            ("Zout", "f16", [c, self.mixdim]),
            ("AB", "f16", [c, 2 * self.hv]),
            ("g", "f32", [c, self.hv]),
            ("Beta", "f32", [c, self.hv]),
            ("Q", "f16", [self.hk, c, 128]),
            ("K", "f16", [self.hk, c, 128]),
            ("V", "f16", [self.hv, c, 128]),
            ("ZeroHistory", "f16", [1, 3, self.qkv]),
            ("HistoryOut", "f16", [1, 3, self.qkv]),
            ("PositionOut", "i32", [1]),
            ("GdnState", "f32", [self.hv, 128, 128]),
            ("GdnChunkW", "f16", [self.hv, c, 128]),
            ("GdnChunkU", "f16", [self.hv, c, 128]),
            ("GdnChunkD", "f16", [self.hv, c, GDN_CHUNK_C]),
            ("GdnChunkG", "f32", [self.hv, c, 2]),
            ("Y", "f16", [c, self.mixdim]),
            ("MixerIn", "f16", [c, self.mixdim]),
            ("FullX", "f16", [c, self.fullx]),
            ("FullQ", "f16", [c, self.qh * self.dim]),
            ("FullGate", "f16", [c, self.qh * self.dim]),
            ("FullK", "f16", [c, self.kv_width]),
            ("FullV", "f16", [c, self.kv_width]),
            ("FullAtt", "f16", [c, self.qh * self.dim]),
            ("Mix", "f16", [c, self.h]),
            ("GateUp", "f16", [c, 2 * self.f]),
            ("A8", "i8", [c * max(self.h, self.f, self.mixdim)]),
            ("AS", "f16", [c]),
            ("UnusedA8Mask", "u8", [self.mixdim]),
            ("HeadHidden", "f32", [1, self.h]),
            ("DecisionLogits", "f32", [self.classes]),
        ]:
            w.fixed(name, dtype, shape)
        w.fixed("MRopePositions", "i32", [c, 3])

        rotary_dim = 64
        theta = float(self.text["rope_parameters"]["rope_theta"])
        freq = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
        angles = np.arange(c, dtype=np.float32)[:, None] * freq[None]
        w.constant(
            "Rotary",
            np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float16),
        )

    def emit(self, name, key, build, args, *, vision=False, divisor=1, dynamic=True):
        rows = (self.patches if vision else self.capacity) // divisor
        return self.aot.emit(
            f"{self.kernel_prefix}/{name}",
            f"{self.kernel_prefix}-{key}",
            build,
            args,
            rows,
            dynamic=dynamic,
            row_divisor=divisor,
        )

    def tune_projection(
        self,
        weight,
        kind,
        n,
        k,
        capacity,
        *,
        output_dtype="float16",
        stride=None,
        with_choices=True,
    ):
        key = (kind, n, k, stride, capacity, output_dtype, with_choices)
        if key not in self.tuned:
            import torch
            from orinfer_build.tuning.projection_tuning import ProjectionTuner

            suffix = ".packed" if kind == "e8p_q4" else ".int8"
            data = self.w.immutable(weight + suffix)
            self.w.immutable(weight + ".scale")
            with gpu_lock(self.lock):
                actual = dict(
                    W=torch.from_numpy(self.w.array(weight + suffix).copy()).cuda(),
                    WS=torch.from_numpy(self.w.array(weight + ".scale").copy()).cuda(),
                )
                if kind == "e8p_q4":
                    actual["Book"] = torch.from_numpy(self.w.extra[self.book].copy()).cuda()
                tuner = ProjectionTuner(self.args.output / "tuning", self.args.cache / "tuning")
                identity = self.w.buffers[data]["data"]["sha256"]
                measure = sorted(
                    {min(capacity, r) for r in (64, 128, 256, 512, 1024, 2048, 4096, capacity)}
                )
                options = dict(
                    dynamic=True,
                    weights=actual,
                    weight_identity=identity,
                    measure_rows=measure,
                    objective="total_latency",
                    output_stride=stride,
                    packed_k=128 if kind == "e8p_q4" else 0,
                    candidate_configs=encoder_configs(kind),
                )
                kernel, config = tuner.compile(kind, capacity, n, k, output_dtype, **options)
                choices = []
                if with_choices:
                    local_options = dict(
                        options,
                        measure_rows=sorted(
                            set(measure) | set(range(32, min(capacity, 512) + 1, 32))
                        ),
                    )
                    choices = [
                        (row_suffix, choice, compiled)
                        for row_suffix, choice, compiled in tuner.compile_choices(
                            kind, capacity, n, k, output_dtype, **local_options
                        )
                        if choice != config
                    ]
                self.tuned[key] = (kernel, choices)
                write_json(
                    self.args.output / f"projection-{kind}-{n}-{k}-{output_dtype}-{capacity}.json",
                    dict(
                        default=config,
                        selections=[
                            dict(range=row_suffix, config=choice)
                            for row_suffix, choice, _ in choices
                        ],
                    ),
                )
        return self.tuned[key]

    def projection(self, name, weight, n, k, dest, *, kind=None):
        w = self.w
        if kind is None:
            kind = (
                "e8p_q4"
                if weight + ".packed" in w.index["weight_map"] or weight + ".packed" in w.buffers
                else "w8"
            )
        compressed = kind == "e8p_q4"
        suffix = ".packed" if compressed else ".int8"
        data = w.immutable(weight + suffix)
        scale = w.immutable(weight + ".scale")
        kernel, choices = self.tune_projection(
            weight, kind, n, k, self.capacity, output_dtype="float16", with_choices=True
        )
        bindings = (
            dict(A="A8", W=data, S=scale, AS="AS", Out=dest, Book=self.book)
            if compressed
            else dict(A="A8", Weight=data, WeightScale=scale, TokenScale="AS", Output=dest)
        )
        key = f"proj-{kind}-{n}-{k}-{self.capacity}"
        self.emit(name, key, lambda kernel=kernel: kernel, bindings)
        for row_suffix, config, compiled in choices:
            self.emit(
                name + row_suffix,
                f"{key}-{json.dumps(config, sort_keys=True)}",
                lambda compiled=compiled: compiled,
                bindings,
            )

    def build_vision(self):
        from kernels.cuda.model.rotation_a8 import rotate_activation_a8
        from kernels.cuda.vision import encoder as ve
        from kernels.cuda.vision.features import overlay

        v = self.vision_cfg
        w = self.w
        patches = self.patches
        vh, vf, out = v["hidden_size"], v["intermediate_size"], v["out_hidden_size"]
        quantized = self.config["quantization_config"].get("vision") == "e8p_q4"

        for name, shape, dtype in [
            ("VPixels", [patches, 1536], "f16"),
            ("VGrid", [2], "i32"),
            ("VLength", [1], "i32"),
            ("VHidden", [patches, vh], "f16"),
            ("VNorm", [patches, vh], "f16"),
            ("VQKV", [patches, 3 * vh], "f16"),
            ("VQ", [patches, vh], "f16"),
            ("VK", [patches, vh], "f16"),
            ("VV", [patches, vh], "f16"),
            ("VAttention", [patches, vh], "f16"),
            ("VProjection", [patches, vh], "f16"),
            ("VFFN", [patches, vf], "f16"),
            ("VMerged", [patches // 4, 4 * vh], "f16"),
            ("VOutput", [patches // 4, out], "f16"),
        ]:
            w.fixed(name, dtype, shape)
        w.fixed("Features", "f16", [self.capacity, out])
        w.fixed("FeatureIndex", "i32", [self.capacity])
        if quantized:
            width = max(vh, vf, 4 * vh)
            w.fixed("VActivationA8", "i8", [patches * width])
            w.fixed("VActivationScale", "f16", [patches])
            w.fixed("VProduct", "f32", [patches * max(3 * vh, vf, 4 * vh, out)])

        def vweight(name, shape=None):
            return w.immutable("model.visual." + name, cast="float16", shape=shape)

        def vemit(section, role, key, fn, args, *, divisor=1):
            self.emit(
                f"vision/{section}/{role}", f"vision-{key}", fn, args, vision=True, divisor=divisor
            )

        def dense(
            section,
            role,
            n,
            k,
            inp,
            dest,
            prefix,
            activation="none",
            divisor=1,
            separate_bias=False,
        ):
            source_weight = "model.visual." + prefix + ".weight"
            if quantized and source_weight + ".packed" in w.index["weight_map"]:
                cap = patches // divisor
                if separate_bias:
                    raise ValueError(
                        "Quantized patch embedding needs an explicit convolution boundary"
                    )
                vemit(
                    section,
                    role + "_rotate",
                    f"rotation-a8-{k}",
                    lambda k=k: primitive(rotate_activation_a8, patches, k, dynamic_rows=True),
                    dict(X=inp, Signs=self.signs[k], Q="VActivationA8", S="VActivationScale"),
                    divisor=divisor,
                )
                kernel, _ = self.tune_projection(
                    source_weight,
                    "e8p_q4",
                    n,
                    k,
                    cap,
                    output_dtype="float32",
                    with_choices=False,
                )
                vemit(
                    section,
                    role + "_project",
                    f"q4-a8-{cap}-{n}-{k}",
                    lambda kernel=kernel: kernel,
                    dict(
                        A="VActivationA8",
                        W=w.immutable(source_weight + ".packed"),
                        Book=self.book,
                        S=w.immutable(source_weight + ".scale"),
                        AS="VActivationScale",
                        Out="VProduct",
                    ),
                    divisor=divisor,
                )
                vemit(
                    section,
                    role,
                    f"bias-{n}-{activation}",
                    lambda n=n, activation=activation: primitive(ve.bias_activation, n, activation),
                    dict(X="VProduct", Bias=vweight(prefix + ".bias"), Y=dest),
                    divisor=divisor,
                )
                return
            vemit(
                section,
                role,
                f"linear-{n}-{k}-{activation}-{separate_bias}",
                lambda n=n, k=k, activation=activation, separate_bias=separate_bias: primitive(
                    ve.linear, n, k, activation, separate_bias=separate_bias
                ),
                dict(
                    X=inp,
                    W=vweight(prefix + ".weight", [n, k]),
                    Bias=vweight(prefix + ".bias"),
                    Y=dest,
                ),
                divisor=divisor,
            )

        def vnorm(section, role, inp, dest, prefix):
            vemit(
                section,
                role,
                f"norm-{vh}",
                lambda: primitive(ve.layer_norm, vh),
                dict(X=inp, W=vweight(prefix + ".weight"), B=vweight(prefix + ".bias"), Y=dest),
            )

        dense(
            "begin", "patch", vh, 1536, "VPixels", "VNorm", "patch_embed.proj", separate_bias=True
        )
        vemit(
            "begin",
            "position",
            f"position-{vh}",
            lambda: primitive(ve.position, vh, math.isqrt(v["num_position_embeddings"])),
            dict(
                X="VNorm",
                W=vweight("pos_embed.weight"),
                Grid="VGrid",
                Length="VLength",
                Y="VHidden",
            ),
        )
        for i in range(v["depth"]):
            s = f"layer{i}"
            p = f"blocks.{i}"
            vnorm(s, "norm1", "VHidden", "VNorm", p + ".norm1")
            dense(s, "qkv", 3 * vh, vh, "VNorm", "VQKV", p + ".attn.qkv")
            vemit(
                s,
                "rope",
                f"rope-{vh}-{v['num_heads']}",
                lambda: primitive(ve.qkv_rope, vh, v["num_heads"]),
                dict(X="VQKV", Grid="VGrid", Length="VLength", Q="VQ", K="VK", V="VV"),
            )
            vemit(
                s,
                "attention",
                f"attention-{vh}-{v['num_heads']}-b64",
                lambda: primitive(
                    ve.attention, vh, v["num_heads"], bm=64, bn=64, base2=True, full_row=True
                ),
                dict(Q="VQ", K="VK", V="VV", Length="VLength", Y="VAttention"),
            )
            dense(s, "projection", vh, vh, "VAttention", "VProjection", p + ".attn.proj")
            vemit(
                s,
                "residual1",
                f"add-{vh}",
                lambda: primitive(ve.add, vh),
                dict(X="VProjection", Residual="VHidden", Y="VHidden"),
            )
            vnorm(s, "norm2", "VHidden", "VNorm", p + ".norm2")
            dense(s, "fc1", vf, vh, "VNorm", "VFFN", p + ".mlp.linear_fc1", "gelu_tanh")
            dense(s, "fc2", vh, vf, "VFFN", "VProjection", p + ".mlp.linear_fc2")
            vemit(
                s,
                "residual2",
                f"add-{vh}",
                lambda: primitive(ve.add, vh),
                dict(X="VProjection", Residual="VHidden", Y="VHidden"),
            )
        vnorm("end", "norm", "VHidden", "VNorm", "merger.norm")
        dense(
            "end",
            "merge1",
            4 * vh,
            4 * vh,
            "VNorm",
            "VMerged",
            "merger.linear_fc1",
            "gelu",
            divisor=4,
        )
        dense("end", "merge2", out, 4 * vh, "VMerged", "VOutput", "merger.linear_fc2", divisor=4)

        self.emit(
            "begin/overlay",
            f"vision-overlay-{self.capacity}",
            lambda: primitive(
                overlay, self.capacity, self.h, self.capacity, self.capacity, dynamic_rows=True
            ),
            dict(Embedding="Hidden", Features="Features", Index="FeatureIndex", Position="Step"),
        )
        self.vision = dict(
            dtype="f16",
            hidden=out,
            patch_size=v["patch_size"],
            temporal_patch_size=v["temporal_patch_size"],
            merge_size=v["spatial_merge_size"],
            max_patches=patches,
            max_features=self.capacity,
            pixels="VPixels",
            grid="VGrid",
            length="VLength",
            output="VOutput",
            features="Features",
            feature_index="FeatureIndex",
            mrope_positions="MRopePositions",
            plans=[dict(patches=patches, min_patches=4, program="vision")],
            **{
                k: self.config[k]
                for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id")
            },
        )

    def build_text(self):
        import tilelang.language as T

        from kernels.cuda.model import decision as dec, e8p_q4, gdn_chunk
        from kernels.cuda.model.rotation_a8 import residual_norm_rotate_a8, rotate_activation_a8
        from kernels.cuda.operators.op07_gdn_ab import gdn_ab_tensorcore
        from kernels.cuda.operators.op08_gdn_conv_prep import gdn_conv_prep
        from kernels.cuda.operators.op09_gdn_gates import _compile_gates
        from kernels.cuda.operators.op30_activation_quantization import _compile as a8_compile
        from kernels.cuda.vision import encoder as ve

        w = self.w
        self.emit(
            "begin/prepare",
            f"prepare-{self.h}",
            lambda: primitive(dec.prepare_decision, self.capacity, self.h),
            dict(
                Step="Step",
                Positions="Positions",
                Length="SeqLength",
                SegmentLength="SegmentLength",
                Last="LastIndex",
                Residual="R0",
            ),
        )
        embed = "model.language_model.embed_tokens.weight"
        self.emit(
            "begin/embedding",
            f"embedding-{self.vocab}-{self.h}",
            lambda: primitive(e8p_q4.embedding, self.capacity, self.vocab, self.h),
            dict(
                IDs="Input",
                Weight=w.immutable(embed + ".packed"),
                Scale=w.immutable(embed + ".scale"),
                Book=self.book,
                Signs=self.signs[self.h],
                Output="Hidden",
            ),
        )

        causal_full = self.attention_mode == "causal"
        for i, kind in enumerate(self.text["layer_types"]):
            p = f"model.language_model.layers.{i}"
            sec = f"layer{i}"
            self.emit(
                f"{sec}/norm_rotate",
                f"norm-rotate-{self.h}",
                lambda: primitive(
                    residual_norm_rotate_a8,
                    self.capacity,
                    self.h,
                    dynamic_rows=True,
                    zero_centered=True,
                ),
                dict(
                    X="Hidden",
                    R="R0",
                    W=w.immutable(p + ".input_layernorm.weight", cast="float16"),
                    Y="Norm",
                    RO="R1",
                    Signs=self.signs[self.h],
                    Q="A8",
                    S="AS",
                ),
            )
            if kind == "linear_attention":
                base = p + ".linear_attn"
                self.projection(f"{sec}/qkv", base + ".in_proj_qkv.weight", self.qkv, self.h, "QKV")
                self.projection(f"{sec}/z", base + ".in_proj_z.weight", self.mixdim, self.h, "Zout")
                ab = w.combined(
                    f"L{i}_AB", [base + ".in_proj_a.weight", base + ".in_proj_b.weight"]
                )
                self.emit(
                    f"{sec}/ab",
                    f"gdn-ab-{2 * self.hv}-{self.h}",
                    lambda: primitive(
                        gdn_ab_tensorcore,
                        T.dynamic("m"),
                        N=2 * self.hv,
                        K=self.h,
                        BM=32,
                        BN=64,
                        BK=64,
                        stages=2,
                        threads=128,
                    ),
                    dict(X="Norm", W_ab=ab, Y="AB"),
                )
                self.emit(
                    f"{sec}/gates",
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
                self.emit(
                    f"{sec}/conv",
                    f"gdn-conv-{self.hk}-{self.hv}",
                    lambda: primitive(
                        gdn_conv_prep,
                        1,
                        self.capacity,
                        tile_tokens=16,
                        dynamic_tokens=True,
                        key_heads=self.hk,
                        value_heads=self.hv,
                    ),
                    dict(
                        X="QKV",
                        W=w.immutable(base + ".conv1d.weight", cast="float16", shape=[self.qkv, 4]),
                        HI="ZeroHistory",
                        lengths="SegmentLength",
                        positions="Step",
                        Q="Q",
                        K="K",
                        V="V",
                        HO="HistoryOut",
                        positions_out="PositionOut",
                    ),
                )
                common = dict(
                    Q="Q",
                    K="K",
                    W="GdnChunkW",
                    U="GdnChunkU",
                    D="GdnChunkD",
                    GP="GdnChunkG",
                )
                self.emit(
                    f"{sec}/recurrent_prepare",
                    f"gdn-wy-prepare-{self.hk}-{self.hv}-c{GDN_CHUNK_C}",
                    lambda: primitive(
                        gdn_chunk.prepare,
                        self.capacity,
                        HK=self.hk,
                        HV=self.hv,
                        C=GDN_CHUNK_C,
                        dynamic_rows=True,
                    ),
                    dict(common, V="V", G="g", Beta="Beta"),
                )
                self.emit(
                    f"{sec}/recurrent_chunk",
                    f"gdn-wy-recurrent-{self.hk}-{self.hv}-c{GDN_CHUNK_C}-bv{GDN_CHUNK_BV}",
                    lambda: primitive(
                        gdn_chunk.recurrent,
                        self.capacity,
                        HK=self.hk,
                        HV=self.hv,
                        C=GDN_CHUNK_C,
                        BV=GDN_CHUNK_BV,
                        dynamic_rows=True,
                    ),
                    dict(common, State="GdnState", Out="Y"),
                )
                self.emit(
                    f"{sec}/gated_norm",
                    f"gdn-gated-norm-{self.hv}",
                    lambda: primitive(dec.gdn_gated_norm, heads=self.hv, gate="silu"),
                    dict(
                        X="Y",
                        Z="Zout",
                        W=w.immutable(base + ".norm.weight", cast="float16"),
                        Y="MixerIn",
                    ),
                )
                out_weight = base + ".out_proj.weight"
            else:
                base = p + ".self_attn"
                combined_qkv = w.combined_projection(
                    base + ".qkv_proj.weight",
                    [base + ".q_proj.weight", base + ".k_proj.weight", base + ".v_proj.weight"],
                )
                self.projection(f"{sec}/qkv", combined_qkv, self.fullx, self.h, "FullX")
                self.emit(
                    f"{sec}/prepare_full",
                    f"full-prepare-{self.capacity}-{self.qh}-{self.kvh}-{self.dim}",
                    lambda: primitive(
                        dec.full_prepare_mrope_fp16,
                        self.capacity,
                        (11, 11, 10),
                        max_position=self.capacity,
                        query_heads=self.qh,
                        kv_heads=self.kvh,
                        dimension=self.dim,
                        rotary_dim=64,
                        gated=True,
                        zero_centered=True,
                    ),
                    dict(
                        X="FullX",
                        WQ=w.immutable(base + ".q_norm.weight", cast="float16"),
                        WK=w.immutable(base + ".k_norm.weight", cast="float16"),
                        Cache="Rotary",
                        MRope="MRopePositions",
                        Q="FullQ",
                        Gate="FullGate",
                        K="FullK",
                        V="FullV",
                    ),
                )
                self.emit(
                    f"{sec}/attention",
                    f"full-attention-{self.qh}-{self.kvh}-{self.dim}-causal{causal_full}",
                    lambda: primitive(
                        ve.attention,
                        self.qh * self.dim,
                        self.qh,
                        bm=16,
                        bn=32,
                        kv_heads=self.kvh,
                        causal=causal_full,
                        segmented=False,
                        head_group=self.qh // self.kvh,
                        stages=0,
                        base2=True,
                        full_row=True,
                    ),
                    dict(Q="FullQ", K="FullK", V="FullV", Length="SeqLength", Y="FullAtt"),
                )
                self.emit(
                    f"{sec}/gate",
                    f"full-gate-{self.qh * self.dim}",
                    lambda: primitive(dec.apply_sigmoid_gate, self.capacity, self.qh * self.dim),
                    dict(X="FullAtt", Gate="FullGate", Y="MixerIn"),
                )
                out_weight = base + ".o_proj.weight"

            self.emit(
                f"{sec}/quantize_out",
                f"a8-{self.mixdim}",
                lambda: primitive(a8_compile, self.mixdim, self.mixdim, False, False, 256),
                dict(X="MixerIn", Mask="UnusedA8Mask", Q="A8", S="AS"),
            )
            self.projection(f"{sec}/out", out_weight, self.h, self.mixdim, "Mix", kind="w8")
            self.emit(
                f"{sec}/post_norm_rotate",
                f"norm-rotate-{self.h}",
                lambda: primitive(
                    residual_norm_rotate_a8,
                    self.capacity,
                    self.h,
                    dynamic_rows=True,
                    zero_centered=True,
                ),
                dict(
                    X="Mix",
                    R="R1",
                    W=w.immutable(p + ".post_attention_layernorm.weight", cast="float16"),
                    Y="Norm",
                    RO="R0",
                    Signs=self.signs[self.h],
                    Q="A8",
                    S="AS",
                ),
            )
            combined_mlp = w.combined_projection(
                p + ".mlp.gate_up_proj.weight",
                [p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight"],
            )
            self.projection(f"{sec}/gate_up", combined_mlp, 2 * self.f, self.h, "GateUp")
            self.emit(
                f"{sec}/swiglu_rotate",
                f"swiglu-rotate-{self.f}",
                lambda: primitive(
                    rotate_activation_a8,
                    self.capacity,
                    self.f,
                    swiglu=True,
                    dynamic_rows=True,
                    registers=True,
                ),
                dict(X="GateUp", Signs=self.signs[self.f], Q="A8", S="AS"),
            )
            self.projection(f"{sec}/down", p + ".mlp.down_proj.weight", self.h, self.f, "Hidden")
            print("BOUND decision layer", i, kind, flush=True)

        self.emit(
            "end/final_norm",
            f"last-norm-fp32-{self.capacity}-{self.h}",
            lambda: primitive(dec.last_norm_fp32, self.capacity, self.h, zero_centered=True),
            dict(
                X="Hidden",
                R="R0",
                I="LastIndex",
                W=w.immutable("model.language_model.norm.weight", cast="float16"),
                Y="HeadHidden",
            ),
            dynamic=False,
        )
        self.emit(
            "end/readout",
            f"readout-fp32-{self.h}-{self.classes}",
            lambda: primitive(dec.readout_head, self.h, self.classes),
            dict(
                X="HeadHidden",
                W=w.immutable("orinfer.decision.readout.weight"),
                Y="DecisionLogits",
            ),
            dynamic=False,
        )

    def publish(self):
        total = self.w.finish()
        copy_files = [
            "config.json",
            "decision_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "README.md",
            "LICENSE",
        ]
        for name in copy_files:
            if (self.args.source / name).is_file():
                shutil.copyfile(self.args.source / name, self.root / name)
        prepare_tokenizer(self.args.source, self.root / "tokenizer.json")
        prepare_chat_template(self.args.source, self.root / "chat_template.jinja")

        frontend_files = [
            name
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "decision_config.json",
            )
            if (self.root / name).is_file()
        ]
        decision_spec = dict(
            program="decision",
            length="SeqLength",
            output="DecisionLogits",
            classes=self.classes,
            codes=list(self.decision_config["codes"]),
            temperature=float(self.decision_config.get("temperature", 1.0)),
            attention_mode=self.attention_mode,
        )
        source_repo = self.config.get("quantization_config", {}).get("source", "Qwen3.5-Decision")
        metadata = dict(
            schema_version=2,
            target="sm_87",
            model=f"{source_repo}-E8P-Q4A8",
            chunk_tokens=self.capacity,
            max_context=self.capacity,
            vocab=self.vocab,
            toolchain=self.aot.identity,
            buffers=list(self.w.buffers.values()),
            reset_buffers=[],
            input="Input",
            token="Control",
            status="Control",
            logits="DecisionLogits",
            position="Control",
            weight_bytes=total,
            weight_parameters=self.state["parameters"],
            weight_scope=(
                "Original BF16 -> signed-block128 e8p_q4 Q4A8; attention/GDN output projections W8; "
                "norms FP16; 255-way decision readout FP32; single-pass vision reuse"
            ),
            vision=self.vision,
            decision=decision_spec,
        )
        package = dict(
            target="sm_87",
            architecture="qwen35_decision",
            compute_policy="int8_quality",
            config_signature=signature(self.config),
            prefill_profiles=[],
            kernels=self.aot.kernels,
            dynamic_batch_kernels=self.aot.dynamic,
            buffer_contracts=[
                {k: v for k, v in b.items() if k != "data"} for b in self.w.buffers.values()
            ],
            toolchain=self.aot.identity,
            plan=decision_plan(self.config, metadata, self.aot.kernels),
        )
        digest = compact_package(self.root / "cache", package, self.root / "cache/packages")
        write_json(
            self.root / "cache/model.json",
            dict(
                schema_version=1,
                architecture="qwen35_decision",
                compute_policy="int8_quality",
                execution_package=digest,
                buffer_scopes=self.w.scopes,
                metadata=metadata,
                frontend_assets={name: file_hash(self.root / name) for name in frontend_files},
            ),
        )
        subprocess.run([str(self.args.engine), "validate-model", str(self.root)], check=True)
        result = subprocess.run(
            [str(self.args.engine), "plan-model", str(self.root)],
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(result.stdout)["manifest"]
        selected = [k["name"] for k in self.aot.kernels if "/rows/" in k["name"]]
        validate_row_choices(plan, selected)
        write_json(self.args.output / "published-rows.json", plan["row_execution"])
        write_json(
            self.args.output / "result.json",
            dict(
                weight_bytes=total,
                parameters=self.state["parameters"],
                effective_weight_bits=total * 8 / self.state["parameters"],
                execution_package=digest,
            ),
        )


def main():
    p = encoder_parser(__doc__, "qwen35-decision")
    p.set_defaults(context=DEFAULT_CONTEXT)
    p.add_argument("--patches", type=int, default=DEFAULT_PATCHES)
    args = p.parse_args()
    if not 512 <= args.context <= 16384 or args.context % 32:
        p.error("Context must be a multiple of 32 in 512..16384")
    if not 1024 <= args.patches <= 32768 or args.patches % 4:
        p.error("Patches must be a multiple of 4 in 1024..32768")
    args.engine = args.engine.resolve(strict=True)
    with atomic_model(args.model_output) as root:
        Builder(args, root).publish()


if __name__ == "__main__":
    main()
