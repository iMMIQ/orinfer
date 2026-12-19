"""Build a packed, fused WeMM-Embedding-2B S3 E8P Q4A8 Schema-2 execution package."""

import hashlib
import json
import math
import shutil
import subprocess

import numpy as np

from orinfer_build.common.files import file_hash, write_json
from orinfer_build.common.gpu import gpu_lock
from orinfer_build.compiler.compile import primitive
from orinfer_build.contracts.plan import wemm_embed_plan
from orinfer_build.contracts.projection_policy import encoder_configs
from orinfer_build.contracts.vision import validate_vision
from orinfer_build.models.encoder import encoder_parser, validate_row_choices
from orinfer_build.models.qwen35_decision.build import WorkspaceArena, _align256
from orinfer_build.models.wemm_embed.config import (
    MATRYOSHKA_DIMENSIONS,
    SPECIAL_FP16_TOKENS,
    configuration,
    signature,
)
from orinfer_build.packaging.compact import compact_package
from orinfer_build.packaging.frontend import prepare_chat_template, prepare_tokenizer
from orinfer_build.packaging.publication import atomic_model

DEFAULT_CONTEXT = 8192
DEFAULT_PATCHES = 8192
GDN_CHUNK_C = 32
GDN_CHUNK_BV = 32
MAX_SEQUENCES = 128
ROW_ALIGNMENT = 32


class Builder:
    kernel_prefix = "wemm_embed"

    def __init__(self, args, root):
        from orinfer_build.models.qwen35.compiler import Aot
        from orinfer_build.models.qwen35.storage import Weights
        from orinfer_build.quantization.e8p import basis
        from orinfer_build.quantization.vq import e8p_selector_table

        self.args = args
        self.root = root
        self.config = json.loads((args.source / "config.json").read_text())
        self.text = configuration(self.config, quantized=True)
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
        self.protected = set(self.config["quantization_config"]["rotated_w8_layers"])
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
                "orinfer_build.models.wemm_embed.config",
                "orinfer_build.models.wemm_embed.build",
                "kernels.cuda.model.wemm_embed",
                "kernels.cuda.model.decision",
                "kernels.cuda.model.int8_projection",
                "kernels.cuda.model.e8p_q4",
                "kernels.cuda.vision.encoder",
            ),
        )
        self.aot.identity["weights"] = hashlib.sha256(self.state["contract"].encode()).hexdigest()
        self.aot.identity["context"] = str(self.capacity)
        self.aot.identity["patches"] = str(self.patches)
        self.aot.identity["wemm_s3"] = "v1"
        self.tuned = {}
        self.arena = WorkspaceArena("Workspace")

        v = self.vision_cfg
        widths = {self.h, self.f, v["hidden_size"], v["intermediate_size"], 4 * v["hidden_size"]}
        self.signs = {k: self.w.immutable(f"orinfer.rotation.k{k}.signs") for k in sorted(widths)}
        original_basis = self.w.array("orinfer.e8p_q4.basis")
        if not np.array_equal(original_basis, basis()):
            raise ValueError("Encoded E8P basis differs from the kernel codebook")
        self.book = self.w.constant("E8PBook", e8p_selector_table(original_basis))

        self.allocate_buffers()
        self.build_vision()
        self.build_text()

    def buf(self, role: str):
        return self.arena.get(role)

    def allocate_buffers(self):
        w = self.w
        a = self.arena
        c = self.capacity
        p = self.patches
        v = self.vision_cfg
        vh, vf, vout = v["hidden_size"], v["intermediate_size"], v["out_hidden_size"]

        for name, dtype, shape in [
            ("Input", "i32", [c]),
            ("Control", "i32", [1]),
            ("SeqLength", "i32", [1]),
            ("Step", "i32", [1]),
            ("RowRanges", "i32", [c, 2]),
            ("Segments", "i32", [MAX_SEQUENCES, 2]),
            ("SequenceCount", "i32", [1]),
            ("MRopePositions", "i32", [c, 3]),
            ("FeatureIndex", "i32", [c]),
            ("Features", "f16", [c, vout]),
            ("Hidden", "f16", [c, self.h]),
            ("R0", "f32", [c, self.h]),
            ("R1", "f32", [c, self.h]),
            ("Norm", "f16", [c, self.h]),
            ("Embedding", "f32", [MAX_SEQUENCES, self.h]),
            ("VPixels", "f16", [p, 1536]),
            ("VGrid", "i32", [2]),
            ("VLength", "i32", [1]),
            ("VOutput", "f16", [p // 4, vout]),
        ]:
            w.fixed(name, dtype, shape)

        sz_q = _align256(self.hk * c * 128 * 2)
        sz_k = _align256(self.hk * c * 128 * 2)
        sz_a8 = _align256(max(c * max(self.h, self.f, self.mixdim), sz_q + sz_k))
        sz_as = _align256(c * 2)
        sz_ab = _align256(c * 2 * self.hv * 2)
        sz_g = _align256(c * self.hv * 4)
        sz_beta = _align256(c * self.hv * 4)

        off_a8 = 0
        off_as = off_a8 + sz_a8
        off_ab = off_as + sz_as
        off_g = off_ab + sz_ab
        off_beta = off_g + sz_g
        base_mid = off_beta + sz_beta

        a.define("A8", off_a8, sz_a8)
        a.define("AS", off_as, sz_as)
        a.define("AB", off_ab, sz_ab)
        a.define("g", off_g, sz_g)
        a.define("Beta", off_beta, sz_beta)

        # GDN transient slices
        sz_z = _align256(c * self.mixdim * 2)
        sz_qkv = _align256(c * self.qkv * 2)
        sz_v = _align256(self.hv * c * 128 * 2)
        sz_cw = _align256(self.hv * c * 128 * 2)
        sz_cu = _align256(self.hv * c * 128 * 2)
        sz_cd = _align256(self.hv * c * GDN_CHUNK_C * 2)
        sz_cg = _align256(self.hv * c * 2 * 4)
        sz_y = _align256(c * self.mixdim * 2)

        assert sz_q + sz_k <= sz_a8, "Q+K must fit inside dead A8 slot"
        assert sz_cw + sz_cu <= sz_qkv, "GdnChunkW+U must fit inside dead QKV slot"
        assert sz_y <= sz_v, "Y must fit inside dead V slot"

        a.define("Zout", base_mid, sz_z)
        a.define("QKV", base_mid + sz_z, sz_qkv)
        a.define("Q", 0, sz_q)
        a.define("K", sz_q, sz_k)
        a.define("V", base_mid + sz_z + sz_qkv, sz_v)
        a.define("GdnChunkW", base_mid + sz_z, sz_cw)
        a.define("GdnChunkU", base_mid + sz_z + sz_cw, sz_cu)
        a.define("GdnChunkD", base_mid + sz_z + sz_qkv + sz_v, sz_cd)
        a.define("GdnChunkG", base_mid + sz_z + sz_qkv + sz_v + sz_cd, sz_cg)
        a.define("Y", base_mid + sz_z + sz_qkv, sz_y)
        gdn_end = base_mid + sz_z + sz_qkv + sz_v + sz_cd + sz_cg

        # Full Attention transient slices
        sz_fx = _align256(c * self.fullx * 2)
        sz_fq = _align256(c * self.qh * self.dim * 2)
        sz_fk = _align256(c * self.kv_width * 2)
        sz_fv = _align256(c * self.kv_width * 2)
        sz_fg = _align256(c * self.qh * self.dim * 2)
        sz_fa = _align256(c * self.qh * self.dim * 2)

        assert sz_fq <= sz_a8, "FullQ must fit inside dead A8 slot"
        assert sz_fa <= sz_fx, "FullAtt must fit inside dead FullX slot"
        assert (self.qproj * 2) % 256 == 0, "FullX KV slice offset must be 256-byte aligned"

        a.define("FullX", base_mid, sz_fx)
        self.fullx_kv_slice = dict(
            kind="buffer_slice", name=a.name, offset=base_mid + self.qproj * 2
        )
        a.define("FullQ", 0, sz_fq)
        a.define("FullK", base_mid + sz_fx, sz_fk)
        a.define("FullV", base_mid + sz_fx + sz_fk, sz_fv)
        a.define("FullGate", base_mid + sz_fx + sz_fk + sz_fv, sz_fg)
        a.define("FullAtt", base_mid, sz_fa)
        full_end = base_mid + sz_fx + sz_fk + sz_fv + sz_fg

        # Common output + MLP slices
        sz_mix = _align256(c * self.h * 2)
        sz_gu = _align256(c * 2 * self.f * 2)
        a.define("Mix", base_mid, sz_mix)
        a.define("GateUp", base_mid, sz_gu)
        mlp_end = base_mid + sz_gu

        # Vision transient slices (vision runs before text, aliases [0..vis_off))
        vis_off = 0
        for role, nbytes in [
            ("VHidden", p * vh * 2),
            ("VNorm", p * vh * 2),
            ("VActivationA8", p * max(vh, vf, 4 * vh)),
            ("VActivationScale", p * 2),
            ("VQKV", p * 3 * vh * 2),
            ("VQ", p * vh * 2),
            ("VK", p * vh * 2),
            ("VV", p * vh * 2),
            ("VAttention", p * vh * 2),
            ("VProjection", p * vh * 2),
            ("VFFN", p * vf * 2),
            ("VMerged", (p // 4) * 4 * vh * 2),
        ]:
            sz = _align256(nbytes)
            a.define(role, vis_off, sz)
            vis_off += sz

        off_unp = max(gdn_end, full_end, mlp_end, vis_off)
        max_w8_bytes = max(
            2 * self.f * self.h,
            self.h * self.f,
            (self.qkv + self.mixdim) * self.h,
            self.fullx * self.h,
            self.h * self.mixdim,
        )
        a.define("UnpackedW8", off_unp, _align256(max_w8_bytes))
        w.fixed("Workspace", "u8", [a.size])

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
        resolved = {k: self.buf(v) if isinstance(v, str) else v for k, v in args.items()}
        return self.aot.emit(
            f"{self.kernel_prefix}/{name}",
            f"{self.kernel_prefix}-{key}",
            build,
            resolved,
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
                kernel, default_cfg = tuner.compile(kind, capacity, n, k, output_dtype, **options)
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
                        if choice != default_cfg
                    ]
            self.tuned[key] = (kernel, default_cfg, choices)
        return self.tuned[key]

    def _compile_split(self, kind, n, k, split_n, config):
        if kind == "e8p_q4":
            from kernels.cuda.model import e8p_q4

            cfg = {key: val for key, val in config.items() if key != "algorithm"}
            return primitive(
                e8p_q4.projection,
                self.capacity,
                n,
                k,
                packed_k=128,
                dynamic_rows=True,
                output_dtype="float16",
                split_n=split_n,
                **cfg,
            )
        from kernels.cuda.model.int8_projection import int8_projection

        cfg = {key: val for key, val in config.items() if key != "algorithm"}
        return primitive(
            int8_projection,
            self.capacity,
            n,
            k,
            dynamic_rows=True,
            output_dtype="float16",
            split_n=split_n,
            **cfg,
        )

    def projection(
        self,
        name,
        weight,
        n,
        k,
        dest,
        *,
        kind=None,
        stride=None,
        split_n=0,
        dest2=None,
        unpack_min_rows=None,
    ):
        from kernels.cuda.model import e8p_q4
        from kernels.cuda.model.int8_projection import int8_projection_swiz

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
        kernel, default_cfg, choices = self.tune_projection(
            weight,
            kind,
            n,
            k,
            self.capacity,
            output_dtype="float16",
            stride=stride,
            with_choices=True,
        )

        swiz_min = unpack_min_rows
        if stride is not None or (swiz_min is not None and swiz_min > self.capacity):
            swiz_min = None

        if split_n:
            if dest2 is None:
                raise ValueError("split_n requires dest2")
            bindings = (
                dict(A="A8", W=data, Book=self.book, S=scale, AS="AS", Out1=dest, Out2=dest2)
                if compressed
                else dict(
                    A="A8", Weight=data, WeightScale=scale, TokenScale="AS", Out1=dest, Out2=dest2
                )
            )
            key = f"proj-{kind}-split{split_n}-{n}-{k}-{self.capacity}"
            self.emit(
                name,
                f"{key}-{json.dumps(default_cfg, sort_keys=True)}",
                lambda kind=kind, n=n, k=k, split_n=split_n, cfg=default_cfg: self._compile_split(
                    kind, n, k, split_n, cfg
                ),
                bindings,
            )
            for row_suffix, config, _ in choices:
                lo, hi = map(int, row_suffix.removeprefix("/rows/").split("-"))
                if swiz_min is not None:
                    if lo >= swiz_min:
                        continue
                    hi = min(hi, swiz_min - 1)
                self.emit(
                    f"{name}/rows/{lo}-{hi}",
                    f"{key}-{json.dumps(config, sort_keys=True)}",
                    lambda kind=kind, n=n, k=k, split_n=split_n, cfg=config: self._compile_split(
                        kind, n, k, split_n, cfg
                    ),
                    bindings,
                )
            if swiz_min is not None:
                choice_base = f"{name}/choice/{swiz_min}-{self.capacity}/1"
                if compressed:
                    self.emit(
                        f"{choice_base}/k0",
                        f"e8p-unpack-{n}-{k}-k128",
                        lambda n=n, k=k: primitive(e8p_q4.unpack, n, k, packed_k=128),
                        dict(W=data, Book=self.book, Output="UnpackedW8"),
                        dynamic=False,
                    )
                    w_arg = "UnpackedW8"
                    step_name = f"{choice_base}/k1"
                else:
                    w_arg = data
                    step_name = f"{choice_base}/k0"
                self.emit(
                    step_name,
                    f"int8-swiz-split{split_n}-{n}-{k}-{self.capacity}-128x128x128-s2-g4",
                    lambda n=n, k=k, split_n=split_n: primitive(
                        int8_projection_swiz,
                        self.capacity,
                        n,
                        k,
                        block_m=128,
                        block_n=128,
                        block_k=128,
                        stages=2,
                        group_m=4,
                        threads=128,
                        dynamic_rows=True,
                        split_n=split_n,
                    ),
                    dict(
                        A="A8",
                        Weight=w_arg,
                        WeightScale=scale,
                        TokenScale="AS",
                        Out1=dest,
                        Out2=dest2,
                    ),
                )
            return

        bindings = (
            dict(A="A8", W=data, S=scale, AS="AS", Out=dest, Book=self.book)
            if compressed
            else dict(A="A8", Weight=data, WeightScale=scale, TokenScale="AS", Output=dest)
        )
        stride_tag = f"-st{stride}" if stride is not None else ""
        key = f"proj-{kind}-{n}-{k}{stride_tag}-{self.capacity}"
        self.emit(name, key, lambda kernel=kernel: kernel, bindings)
        for row_suffix, config, compiled in choices:
            lo, hi = map(int, row_suffix.removeprefix("/rows/").split("-"))
            if swiz_min is not None:
                if lo >= swiz_min:
                    continue
                hi = min(hi, swiz_min - 1)
            self.emit(
                f"{name}/rows/{lo}-{hi}",
                f"{key}-{json.dumps(config, sort_keys=True)}",
                lambda compiled=compiled: compiled,
                bindings,
            )
        if swiz_min is not None:
            choice_base = f"{name}/choice/{swiz_min}-{self.capacity}/1"
            if compressed:
                self.emit(
                    f"{choice_base}/k0",
                    f"e8p-unpack-{n}-{k}-k128",
                    lambda n=n, k=k: primitive(e8p_q4.unpack, n, k, packed_k=128),
                    dict(W=data, Book=self.book, Output="UnpackedW8"),
                    dynamic=False,
                )
                w_arg = "UnpackedW8"
                step_name = f"{choice_base}/k1"
            else:
                w_arg = data
                step_name = f"{choice_base}/k0"
            self.emit(
                step_name,
                f"int8-swiz-{n}-{k}-{self.capacity}-128x128x128-s2-g4",
                lambda n=n, k=k: primitive(
                    int8_projection_swiz,
                    self.capacity,
                    n,
                    k,
                    block_m=128,
                    block_n=128,
                    block_k=128,
                    stages=2,
                    group_m=4,
                    threads=128,
                    dynamic_rows=True,
                ),
                dict(
                    A="A8",
                    Weight=w_arg,
                    WeightScale=scale,
                    TokenScale="AS",
                    Output=dest,
                ),
            )

    def build_vision(self):
        from kernels.cuda.model.int8_projection import int8_projection_swiz_bias
        from kernels.cuda.model.rotation_a8 import rotate_activation_a8
        from kernels.cuda.vision import encoder as ve
        from kernels.cuda.vision.features import overlay

        v = self.vision_cfg
        w = self.w
        patches = self.patches
        vh, vf, out = v["hidden_size"], v["intermediate_size"], v["out_hidden_size"]

        def vweight(name, shape=None):
            return w.immutable("model.visual." + name, cast="float16", shape=shape)

        def vemit(section, role, key, fn, args, *, divisor=1, dynamic=True):
            self.emit(
                f"vision/{section}/{role}",
                f"vision-{key}",
                fn,
                args,
                vision=True,
                divisor=divisor,
                dynamic=dynamic,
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
            if source_weight + ".int8" in w.index["weight_map"]:
                cap = patches // divisor
                if separate_bias:
                    raise ValueError("Quantized patch embedding needs an explicit conv boundary")
                vemit(
                    section,
                    role + "_rotate",
                    f"rotation-a8-reg-{k}",
                    lambda k=k: primitive(
                        rotate_activation_a8, patches, k, dynamic_rows=True, registers=True
                    ),
                    dict(X=inp, Signs=self.signs[k], Q="VActivationA8", S="VActivationScale"),
                    divisor=divisor,
                )
                int8_w = w.immutable(source_weight + ".int8")
                scale_w = w.immutable(source_weight + ".scale")
                bias_w = vweight(prefix + ".bias")
                proj_bindings = dict(
                    A="VActivationA8",
                    Weight=int8_w,
                    WeightScale=scale_w,
                    TokenScale="VActivationScale",
                    Bias=bias_w,
                    Output=dest,
                )
                vemit(
                    section,
                    role,
                    f"swiz-bias-{cap}-{n}-{k}-{activation}-128x128x128-s2-g4",
                    lambda cap=cap, n=n, k=k, act=activation: primitive(
                        int8_projection_swiz_bias,
                        cap,
                        n,
                        k,
                        activation=act,
                        block_m=128,
                        block_n=128,
                        block_k=128,
                        stages=2,
                        group_m=4,
                        threads=128,
                        dynamic_rows=True,
                    ),
                    proj_bindings,
                    divisor=divisor,
                )
                if 256 < cap:
                    vemit(
                        section,
                        f"{role}/rows/1-256",
                        f"swiz-bias-{cap}-{n}-{k}-{activation}-64x128x128-s2-g4",
                        lambda cap=cap, n=n, k=k, act=activation: primitive(
                            int8_projection_swiz_bias,
                            cap,
                            n,
                            k,
                            activation=act,
                            block_m=64,
                            block_n=128,
                            block_k=128,
                            stages=2,
                            group_m=4,
                            threads=128,
                            dynamic_rows=True,
                        ),
                        proj_bindings,
                        divisor=divisor,
                    )
                    vemit(
                        section,
                        f"{role}/rows/257-{cap}",
                        f"swiz-bias-{cap}-{n}-{k}-{activation}-128x128x128-s2-g4",
                        lambda cap=cap, n=n, k=k, act=activation: primitive(
                            int8_projection_swiz_bias,
                            cap,
                            n,
                            k,
                            activation=act,
                            block_m=128,
                            block_n=128,
                            block_k=128,
                            stages=2,
                            group_m=4,
                            threads=128,
                            dynamic_rows=True,
                        ),
                        proj_bindings,
                        divisor=divisor,
                    )
                return
            vemit(
                section,
                role,
                f"linear-{n}-{k}-{activation}-{separate_bias}",
                lambda n=n, k=k, act=activation, sb=separate_bias: primitive(
                    ve.linear, n, k, act, separate_bias=sb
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
                f"attention-{vh}-{v['num_heads']}-b128x64-s1",
                lambda: primitive(
                    ve.attention,
                    vh,
                    v["num_heads"],
                    bm=128,
                    bn=64,
                    stages=1,
                    base2=True,
                    full_row=True,
                ),
                dict(
                    Q="VQ",
                    K="VK",
                    V="VV",
                    live_k="VK",
                    live_v="VV",
                    Length="VLength",
                    Y="VAttention",
                ),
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

        from kernels.cuda.model import decision as dec, e8p_q4, wemm_embed as wemm
        from kernels.cuda.model.rotation_a8 import residual_norm_rotate_a8
        from kernels.cuda.operators.op07_gdn_ab import gdn_ab_tensorcore
        from kernels.cuda.operators.op09_gdn_gates import _compile_gates
        from kernels.cuda.vision import encoder as ve

        w = self.w
        self.emit(
            "begin/prepare",
            f"prepare-packed-{self.h}",
            lambda: primitive(dec.prepare_decision_packed, self.capacity, self.h),
            dict(Step="Step", Residual="R0"),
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
        self.emit(
            "begin/special_embed",
            f"special-embed-{self.h}-{len(SPECIAL_FP16_TOKENS)}",
            lambda: primitive(
                wemm.special_token_overlay, self.h, len(SPECIAL_FP16_TOKENS), threads=256
            ),
            dict(
                IDs="Input",
                SpecialIDs=w.immutable("orinfer.wemm.special_token_ids"),
                SpecialWeights=w.immutable("orinfer.wemm.special_embeddings.weight"),
                Hidden="Hidden",
            ),
        )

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
                combined_qkv_z = w.combined_projection(
                    base + ".in_proj_qkv_z.weight",
                    [base + ".in_proj_qkv.weight", base + ".in_proj_z.weight"],
                )
                self.projection(
                    f"{sec}/qkv_z",
                    combined_qkv_z,
                    self.qkv + self.mixdim,
                    self.h,
                    "QKV",
                    split_n=self.qkv,
                    dest2="Zout",
                    unpack_min_rows=2049 if i not in self.protected else 257,
                )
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
                conv_w = w.immutable(base + ".conv1d.weight", cast="float16", shape=[self.qkv, 4])
                self.emit(
                    f"{sec}/conv",
                    f"gdn-conv-packed-{self.hk}-{self.hv}-none",
                    lambda: primitive(
                        dec.gdn_conv_prep_packed,
                        key_heads=self.hk,
                        value_heads=self.hv,
                        tile_tokens=16,
                        history_mode="none",
                    ),
                    dict(X="QKV", W=conv_w, Ranges="RowRanges", Q="Q", K="K", V="V"),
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
                    f"gdn-wy-prepare-packed-{self.hk}-{self.hv}-c{GDN_CHUNK_C}",
                    lambda: primitive(
                        dec.gdn_chunk_prepare_packed,
                        self.capacity,
                        HK=self.hk,
                        HV=self.hv,
                        C=GDN_CHUNK_C,
                        dynamic_rows=True,
                    ),
                    dict(common, V="V", G="g", Beta="Beta", Ranges="RowRanges"),
                )
                self.emit(
                    f"{sec}/recurrent_chunk",
                    f"gdn-wy-rec-packed-flat-{self.hk}-{self.hv}-c{GDN_CHUNK_C}-bv{GDN_CHUNK_BV}-zero",
                    lambda: primitive(
                        dec.gdn_chunk_recurrent_packed,
                        self.capacity,
                        HK=self.hk,
                        HV=self.hv,
                        C=GDN_CHUNK_C,
                        BV=GDN_CHUNK_BV,
                        max_sequences=MAX_SEQUENCES,
                        state_mode="zero",
                        dynamic_rows=True,
                    ),
                    dict(common, Ranges="RowRanges", Out="Y"),
                )
                self.emit(
                    f"{sec}/gated_norm_rotate_a8",
                    f"gdn-gated-norm-rot-a8-{self.hv}",
                    lambda: primitive(wemm.gdn_gated_norm_rotate_a8, heads=self.hv, gate="silu"),
                    dict(
                        X="Y",
                        Z="Zout",
                        W=w.immutable(base + ".norm.weight", cast="float16"),
                        Signs=self.signs[self.mixdim],
                        Q="A8",
                        S="AS",
                    ),
                )
                out_weight = base + ".out_proj.weight"
            else:
                base = p + ".self_attn"
                if i in self.protected:
                    combined_qkv = w.combined_projection(
                        base + ".qkv_proj.weight",
                        [base + ".q_proj.weight", base + ".k_proj.weight", base + ".v_proj.weight"],
                    )
                    self.projection(
                        f"{sec}/qkv",
                        combined_qkv,
                        self.fullx,
                        self.h,
                        "FullX",
                        unpack_min_rows=257,
                    )
                else:
                    self.projection(
                        f"{sec}/q",
                        base + ".q_proj.weight",
                        self.qproj,
                        self.h,
                        "FullX",
                        stride=self.fullx,
                    )
                    combined_kv = w.combined_projection(
                        base + ".kv_proj.weight",
                        [base + ".k_proj.weight", base + ".v_proj.weight"],
                    )
                    self.projection(
                        f"{sec}/kv",
                        combined_kv,
                        2 * self.kv_width,
                        self.h,
                        self.fullx_kv_slice,
                        stride=self.fullx,
                    )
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
                    f"full-att-seg-{self.qh}-{self.kvh}-{self.dim}-causalTrue-s1",
                    lambda: primitive(
                        ve.attention,
                        self.qh * self.dim,
                        self.qh,
                        bm=16,
                        bn=32,
                        kv_heads=self.kvh,
                        causal=True,
                        segmented=True,
                        head_group=self.qh // self.kvh,
                        stages=1,
                        base2=True,
                        full_row=True,
                    ),
                    dict(
                        Q="FullQ",
                        K="FullK",
                        V="FullV",
                        live_k="FullK",
                        live_v="FullV",
                        Length="RowRanges",
                        Y="FullAtt",
                    ),
                )
                self.emit(
                    f"{sec}/gate_rotate_a8",
                    f"full-gate-rot-a8-{self.qh * self.dim}",
                    lambda: primitive(wemm.sigmoid_gate_rotate_a8, width=self.qh * self.dim),
                    dict(
                        X="FullAtt",
                        Gate="FullGate",
                        Signs=self.signs[self.mixdim],
                        Q="A8",
                        S="AS",
                    ),
                )
                out_weight = base + ".o_proj.weight"

            self.projection(
                f"{sec}/out",
                out_weight,
                self.h,
                self.mixdim,
                "Mix",
                kind="w8",
                unpack_min_rows=257,
            )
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
            self.projection(
                f"{sec}/gate_up",
                combined_mlp,
                2 * self.f,
                self.h,
                "GateUp",
                unpack_min_rows=2049 if i not in self.protected else 257,
            )
            self.emit(
                f"{sec}/swiglu_rotate",
                f"swiglu-rotate-smem-{self.f}",
                lambda: primitive(dec.swiglu_rotate_a8, self.capacity, self.f, threads=256),
                dict(X="GateUp", Signs=self.signs[self.f], Q="A8", S="AS"),
            )
            self.projection(
                f"{sec}/down",
                p + ".mlp.down_proj.weight",
                self.h,
                self.f,
                "Hidden",
                unpack_min_rows=1281 if i not in self.protected else 257,
            )
            print(
                "BOUND wemm_embed layer", i, kind, "w8" if i in self.protected else "q4", flush=True
            )

        self.emit(
            "end/final_norm_l2",
            f"last-norm-l2-fp32-packed-{self.capacity}-{self.h}-s{MAX_SEQUENCES}",
            lambda: primitive(
                wemm.last_norm_l2_fp32_packed,
                self.capacity,
                self.h,
                max_sequences=MAX_SEQUENCES,
                zero_centered=True,
            ),
            dict(
                X="Hidden",
                R="R0",
                Segments="Segments",
                Count="SequenceCount",
                W=w.immutable("model.language_model.norm.weight", cast="float16"),
                Y="Embedding",
            ),
            dynamic=False,
        )

    def publish(self):
        total = self.w.finish()
        copy_files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "embedding_chat_template.jinja",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
            "modules.json",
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
                "processor_config.json",
                "chat_template.jinja",
            )
            if (self.root / name).is_file()
        ]
        embedding_spec = dict(
            rows=dict(
                ranges="RowRanges",
                segments="Segments",
                count="SequenceCount",
                max_sequences=MAX_SEQUENCES,
                alignment=ROW_ALIGNMENT,
            ),
            dimension=self.h,
            output="Embedding",
            program="embed",
            length="SeqLength",
            matryoshka_dimensions=list(MATRYOSHKA_DIMENSIONS),
        )
        metadata = dict(
            schema_version=2,
            target="sm_87",
            model="WeMM-Embedding-2B-E8P-Q4A8-S3",
            chunk_tokens=self.capacity,
            max_context=self.capacity,
            vocab=self.vocab,
            toolchain=self.aot.identity,
            buffers=list(self.w.buffers.values()),
            reset_buffers=[],
            input="Input",
            token="Control",
            status="Control",
            logits="Embedding",
            position="Control",
            weight_bytes=total,
            weight_parameters=self.state["parameters"],
            weight_scope=(
                "WeMM-Embedding-2B S3: lm_head dropped; vision tower, rotated out/o_proj, "
                "full-attention K/V, and text layers [0,5,19,23] in rotated W8; remaining dense "
                "text and embed_tokens in two-stage E8P Q4 ([4,1] beam8) + 7 special FP16 rows"
            ),
            vision=self.vision,
            embedding=embedding_spec,
        )
        package = dict(
            target="sm_87",
            architecture="wemm_embed",
            compute_policy="int8_quality",
            config_signature=signature(self.config),
            prefill_profiles=[],
            kernels=self.aot.kernels,
            dynamic_batch_kernels=self.aot.dynamic,
            buffer_contracts=[
                {k: v for k, v in b.items() if k != "data"} for b in self.w.buffers.values()
            ],
            toolchain=self.aot.identity,
            plan=wemm_embed_plan(self.config, metadata, self.aot.kernels),
        )
        digest = compact_package(self.root / "cache", package, self.root / "cache/packages")
        write_json(
            self.root / "cache/model.json",
            dict(
                schema_version=1,
                architecture="wemm_embed",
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
        selected = [
            k["name"] for k in self.aot.kernels if "/rows/" in k["name"] or "/choice/" in k["name"]
        ]
        validate_row_choices(plan, selected)
        write_json(self.args.output / "published-rows.json", plan["row_execution"])
        write_json(
            self.args.output / "result.json",
            dict(
                weight_bytes=total,
                parameters=self.state["parameters"],
                effective_weight_bits=total * 8 / self.state["parameters"],
                execution_package=digest,
                workspace_bytes=self.arena.size,
            ),
        )


def main():
    p = encoder_parser(__doc__, "wemm-embed")
    p.set_defaults(context=DEFAULT_CONTEXT)
    p.add_argument("--patches", type=int, default=DEFAULT_PATCHES)
    args = p.parse_args()
    if not 512 <= args.context <= 32768 or args.context % 32:
        p.error("Context must be a multiple of 32 in 512..32768")
    if not 1024 <= args.patches <= 32768 or args.patches % 4:
        p.error("Patches must be a multiple of 4 in 1024..32768")
    args.engine = args.engine.resolve(strict=True)
    with atomic_model(args.model_output, engine=args.engine) as root:
        Builder(args, root).publish()


if __name__ == "__main__":
    main()
