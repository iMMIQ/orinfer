"""Build a packed, fused Qwen3.5 d3-code-readout-v1 E8P execution package."""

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
MAX_SEQUENCES = 128
ROW_ALIGNMENT = 32
PREFIX_SPLIT_LAYERS = 3


def _align256(nbytes: int) -> int:
    return ((nbytes + 255) // 256) * 256


class WorkspaceArena:
    """256-byte aligned BufferSlice allocator for mutually-exclusive scratch tensors."""

    def __init__(self, name: str = "Workspace"):
        self.name = name
        self.size = 0
        self.slices: dict[str, dict] = {}

    def define(self, role: str, offset: int, nbytes: int) -> dict:
        if offset % 256 != 0 or nbytes <= 0:
            raise ValueError(f"Invalid arena slice {role}: offset={offset}, nbytes={nbytes}")
        end = _align256(offset + nbytes)
        self.size = max(self.size, end)
        ref = dict(kind="buffer_slice", name=self.name, offset=offset)
        self.slices[role] = ref
        return ref

    def get(self, role: str):
        return self.slices.get(role, role)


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
        self.out_proj_q4 = bool(getattr(args, "out_proj_q4", False))
        if self.mixdim != self.qh * self.dim:
            raise ValueError("Expected equal GDN and full-attention output widths")

        self.has_prefix_split = len(t["layer_types"]) > PREFIX_SPLIT_LAYERS and all(
            lt == "linear_attention" for lt in t["layer_types"][:PREFIX_SPLIT_LAYERS]
        )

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
                "kernels.cuda.model.int8_projection",
                "kernels.cuda.model.e8p_q4",
                "kernels.cuda.vision.encoder",
            ),
        )
        self.aot.identity["weights"] = hashlib.sha256(self.state["contract"].encode()).hexdigest()
        self.aot.identity["context"] = str(self.capacity)
        self.aot.identity["patches"] = str(self.patches)
        self.aot.identity["attention_mode"] = self.attention_mode
        self.aot.identity["packed_decision"] = "v2"
        self.aot.identity["out_proj_q4"] = str(self.out_proj_q4)
        self.tuned = {}
        self.arena = WorkspaceArena("Workspace")

        widths = {self.h, self.f}
        if self.config["quantization_config"].get("vision") == "e8p_q4":
            v = self.vision_cfg
            widths |= {v["hidden_size"], v["intermediate_size"], 4 * v["hidden_size"]}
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

        # 1. Persistent / runtime-uploaded / copy-endpoint top-level buffers
        for name, dtype, shape in [
            ("Input", "i32", [c]),
            ("Control", "i32", [1]),
            ("SeqLength", "i32", [1]),
            ("Step", "i32", [1]),
            ("RowRanges", "i32", [c, 2]),
            ("Segments", "i32", [MAX_SEQUENCES, 2]),
            ("SequenceCount", "i32", [1]),
            ("MergeSource", "i32", [c]),
            ("MRopePositions", "i32", [c, 3]),
            ("FeatureIndex", "i32", [c]),
            ("Features", "f16", [c, vout]),
            ("Hidden", "f16", [c, self.h]),
            ("R0", "f32", [c, self.h]),
            ("R1", "f32", [c, self.h]),
            ("Norm", "f16", [c, self.h]),
            ("HeadHidden", "f32", [MAX_SEQUENCES, self.h]),
            ("DecisionLogits", "f32", [MAX_SEQUENCES, self.classes]),
            ("VPixels", "f16", [p, 1536]),
            ("VGrid", "i32", [2]),
            ("VLength", "i32", [1]),
            ("VOutput", "f16", [p // 4, vout]),
        ]:
            w.fixed(name, dtype, shape)

        if self.has_prefix_split:
            w.fixed("PrefixH", "f16", [c, self.h])
            w.fixed("PrefixR", "f32", [c, self.h])
            w.fixed("SuffixH", "f16", [c, self.h])
            w.fixed("SuffixR", "f32", [c, self.h])
            for i in range(PREFIX_SPLIT_LAYERS):
                w.fixed(f"ConvHistory{i}", "f16", [3, self.qkv])
                w.fixed(f"PrefixGdnState{i}", "f32", [self.hv, 128, 128])

        # 2. Mutually-exclusive transient text scratch inside shared Workspace arena
        sz_a8 = _align256(c * max(self.h, self.f, self.mixdim))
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

        # GDN transient slices (disjoint per live stage)
        sz_z = _align256(c * self.mixdim * 2)
        sz_qkv = _align256(c * self.qkv * 2)
        sz_q = _align256(self.hk * c * 128 * 2)
        sz_k = _align256(self.hk * c * 128 * 2)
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

        # Full Attention transient slices (disjoint per live stage)
        sz_fx = _align256(c * self.fullx * 2)
        sz_fq = _align256(c * self.qh * self.dim * 2)
        sz_fk = _align256(c * self.kv_width * 2)
        sz_fv = _align256(c * self.kv_width * 2)
        sz_fg = _align256(c * self.qh * self.dim * 2)
        sz_fa = _align256(c * self.qh * self.dim * 2)

        assert sz_fq <= sz_a8, "FullQ must fit inside dead A8 slot"
        assert sz_fa <= sz_fx, "FullAtt must fit inside dead FullX slot"

        a.define("FullX", base_mid, sz_fx)
        a.define("FullQ", 0, sz_fq)
        a.define("FullK", base_mid + sz_fx, sz_fk)
        a.define("FullV", base_mid + sz_fx + sz_fk, sz_fv)
        a.define("FullGate", base_mid + sz_fx + sz_fk + sz_fv, sz_fg)
        a.define("FullAtt", base_mid, sz_fa)
        full_end = base_mid + sz_fx + sz_fk + sz_fv + sz_fg

        # Common layer output + MLP slices
        sz_mix = _align256(c * self.h * 2)
        sz_gu = _align256(c * 2 * self.f * 2)
        a.define("Mix", base_mid, sz_mix)
        a.define("GateUp", base_mid, sz_gu)
        mlp_end = base_mid + sz_gu

        # 3. Vision transient slices (vision executes before text, so aliases [0..vis_end))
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

        # 4. Transient unpacked W8 weight buffer placed strictly past ALL live text & vision tensors
        off_unp = max(gdn_end, full_end, mlp_end, vis_off)
        max_w8_bytes = max(
            2 * self.f * self.h,
            self.h * self.f,
            (self.qkv + self.mixdim) * self.h,
            self.fullx * self.h,
            self.h * self.mixdim,
            4 * vh * 4 * vh,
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
                self.tuned[key] = (kernel, config, choices)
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

    def _compile_e8p_split(self, n, k, split_n, config):
        from kernels.cuda.model import e8p_q4

        cfg = dict(config)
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

    def projection(
        self,
        name,
        weight,
        n,
        k,
        dest,
        *,
        kind=None,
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
            weight, kind, n, k, self.capacity, output_dtype="float16", with_choices=True
        )

        # Resolve large-M swizzled choice threshold.
        swiz_min = unpack_min_rows
        if swiz_min is not None and swiz_min > self.capacity:
            swiz_min = None

        if split_n:
            if not compressed or dest2 is None:
                raise ValueError("split_n requires compressed e8p_q4 projection and dest2")
            bindings = dict(A="A8", W=data, Book=self.book, S=scale, AS="AS", Out1=dest, Out2=dest2)
            key = f"proj-{kind}-split{split_n}-{n}-{k}-{self.capacity}"
            self.emit(
                name,
                f"{key}-{json.dumps(default_cfg, sort_keys=True)}",
                lambda n=n, k=k, split_n=split_n, cfg=default_cfg: self._compile_e8p_split(
                    n, k, split_n, cfg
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
                    lambda n=n, k=k, split_n=split_n, cfg=config: self._compile_e8p_split(
                        n, k, split_n, cfg
                    ),
                    bindings,
                )
            if swiz_min is not None:
                choice_base = f"{name}/choice/{swiz_min}-{self.capacity}/1"
                self.emit(
                    f"{choice_base}/k0",
                    f"e8p-unpack-{n}-{k}-k128",
                    lambda n=n, k=k: primitive(e8p_q4.unpack, n, k, packed_k=128),
                    dict(W=data, Book=self.book, Output="UnpackedW8"),
                    dynamic=False,
                )
                self.emit(
                    f"{choice_base}/k1",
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
                        Weight="UnpackedW8",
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
        key = f"proj-{kind}-{n}-{k}-{self.capacity}"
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
                self.emit(
                    f"{choice_base}/k1",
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
                        Weight="UnpackedW8",
                        WeightScale=scale,
                        TokenScale="AS",
                        Output=dest,
                    ),
                )
            else:
                self.emit(
                    f"{choice_base}/k0",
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
                    bindings,
                )

    def projection_out_q4(self, name, weight, n, k, dest):
        """Optional P2 evaluation path: Row-Q4 (16-level symmetric codebook) of W8 out_proj/o_proj."""
        from kernels.cuda.model.int8_projection import int8_projection_swiz
        from kernels.cuda.model.q4_projection import MAGNITUDES, q4_projection_swiz, unpack_q4

        w = self.w
        q4_name = weight + ".row_q4"
        if q4_name + ".packed" not in w.buffers:
            w_int8 = w.array(weight + ".int8").astype(np.int32)
            w_scale = w.array(weight + ".scale").astype(np.float16)
            mags = np.array(MAGNITUDES, dtype=np.int32)
            abs_w = np.abs(w_int8)
            idx = np.argmin(np.abs(abs_w[:, :, None] - mags[None, None, :]), axis=-1).astype(
                np.uint16
            )
            sign = np.where(w_int8 < 0, np.uint16(8), np.uint16(0))
            nibbles = (idx | sign).reshape(n, k // 4, 4)
            packed = (
                nibbles[:, :, 0]
                | (nibbles[:, :, 1] << 4)
                | (nibbles[:, :, 2] << 8)
                | (nibbles[:, :, 3] << 12)
            )
            w.constant(q4_name + ".packed", np.ascontiguousarray(packed, dtype=np.uint16))
            w.constant(q4_name + ".scale", np.ascontiguousarray(w_scale, dtype=np.float16))

        data = q4_name + ".packed"
        scale = q4_name + ".scale"
        self.emit(
            name,
            f"q4-swiz-{n}-{k}-{self.capacity}-128x128x128-s2-g4",
            lambda n=n, k=k: primitive(
                q4_projection_swiz,
                self.capacity,
                n,
                k,
                block_m=128,
                block_n=128,
                block_k=128,
                stages=2,
                group_m=4,
                threads=128,
                output_dtype="float16",
                dynamic_rows=True,
            ),
            dict(A="A8", W=data, S=scale, AS="AS", Out=dest),
        )
        if 1025 <= self.capacity:
            choice_base = f"{name}/choice/1025-{self.capacity}/1"
            self.emit(
                f"{choice_base}/k0",
                f"q4-unpack-{n}-{k}",
                lambda n=n, k=k: primitive(unpack_q4, n, k),
                dict(W=data, Output="UnpackedW8"),
                dynamic=False,
            )
            self.emit(
                f"{choice_base}/k1",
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
                dict(A="A8", Weight="UnpackedW8", WeightScale=scale, TokenScale="AS", Output=dest),
            )

    def build_vision(self):
        from kernels.cuda.model import e8p_q4
        from kernels.cuda.model.int8_projection import int8_projection_swiz_bias
        from kernels.cuda.model.rotation_a8 import rotate_activation_a8
        from kernels.cuda.vision import encoder as ve
        from kernels.cuda.vision.features import overlay

        v = self.vision_cfg
        w = self.w
        patches = self.patches
        vh, vf, out = v["hidden_size"], v["intermediate_size"], v["out_hidden_size"]
        quantized = self.config["quantization_config"].get("vision") == "e8p_q4"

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
            if quantized and source_weight + ".packed" in w.index["weight_map"]:
                cap = patches // divisor
                if separate_bias:
                    raise ValueError(
                        "Quantized patch embedding needs an explicit convolution boundary"
                    )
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
                packed_w = w.immutable(source_weight + ".packed")
                scale_w = w.immutable(source_weight + ".scale")
                bias_w = vweight(prefix + ".bias")
                vemit(
                    section,
                    role + "_unpack",
                    f"e8p-unpack-{n}-{k}-k128",
                    lambda n=n, k=k: primitive(e8p_q4.unpack, n, k, packed_k=128),
                    dict(W=packed_w, Book=self.book, Output="UnpackedW8"),
                    dynamic=False,
                )
                proj_bindings = dict(
                    A="VActivationA8",
                    Weight="UnpackedW8",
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
                small_max = min(patches, 512 * divisor)
                if small_max < patches:
                    vemit(
                        section,
                        f"{role}/rows/1-{small_max}",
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

        from kernels.cuda.model import decision as dec, e8p_q4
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
                    unpack_min_rows=2049,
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
                if self.has_prefix_split and i < PREFIX_SPLIT_LAYERS:
                    self.emit(
                        f"{sec}/conv_prefix",
                        f"gdn-conv-packed-{self.hk}-{self.hv}-out",
                        lambda: primitive(
                            dec.gdn_conv_prep_packed,
                            key_heads=self.hk,
                            value_heads=self.hv,
                            tile_tokens=16,
                            history_mode="out",
                        ),
                        dict(
                            X="QKV",
                            W=conv_w,
                            Ranges="RowRanges",
                            Q="Q",
                            K="K",
                            V="V",
                            HO=f"ConvHistory{i}",
                        ),
                    )
                    self.emit(
                        f"{sec}/conv_suffix",
                        f"gdn-conv-packed-{self.hk}-{self.hv}-in",
                        lambda: primitive(
                            dec.gdn_conv_prep_packed,
                            key_heads=self.hk,
                            value_heads=self.hv,
                            tile_tokens=16,
                            history_mode="in",
                        ),
                        dict(
                            X="QKV",
                            W=conv_w,
                            HI=f"ConvHistory{i}",
                            Ranges="RowRanges",
                            Q="Q",
                            K="K",
                            V="V",
                        ),
                    )
                    self.emit(
                        f"{sec}/recurrent_prefix",
                        f"gdn-wy-rec-packed-flat-{self.hk}-{self.hv}-c{GDN_CHUNK_C}-bv{GDN_CHUNK_BV}-write",
                        lambda: primitive(
                            dec.gdn_chunk_recurrent_packed,
                            self.capacity,
                            HK=self.hk,
                            HV=self.hv,
                            C=GDN_CHUNK_C,
                            BV=GDN_CHUNK_BV,
                            max_sequences=MAX_SEQUENCES,
                            state_mode="write",
                            dynamic_rows=True,
                        ),
                        dict(common, Ranges="RowRanges", State=f"PrefixGdnState{i}", Out="Y"),
                    )
                    self.emit(
                        f"{sec}/recurrent_suffix",
                        f"gdn-wy-rec-packed-flat-{self.hk}-{self.hv}-c{GDN_CHUNK_C}-bv{GDN_CHUNK_BV}-read",
                        lambda: primitive(
                            dec.gdn_chunk_recurrent_packed,
                            self.capacity,
                            HK=self.hk,
                            HV=self.hv,
                            C=GDN_CHUNK_C,
                            BV=GDN_CHUNK_BV,
                            max_sequences=MAX_SEQUENCES,
                            state_mode="read",
                            dynamic_rows=True,
                        ),
                        dict(
                            common,
                            Ranges="RowRanges",
                            State=f"PrefixGdnState{i}",
                            Out="Y",
                        ),
                    )
                self.emit(
                    f"{sec}/gated_norm_a8",
                    f"gdn-gated-norm-a8-{self.hv}",
                    lambda: primitive(dec.gdn_gated_norm_a8, heads=self.hv, gate="silu"),
                    dict(
                        X="Y",
                        Z="Zout",
                        W=w.immutable(base + ".norm.weight", cast="float16"),
                        Q="A8",
                        S="AS",
                    ),
                )
                out_weight = base + ".out_proj.weight"
            else:
                base = p + ".self_attn"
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
                    unpack_min_rows=2049,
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
                    f"full-att-seg-{self.qh}-{self.kvh}-{self.dim}-causal{causal_full}-s1",
                    lambda: primitive(
                        ve.attention,
                        self.qh * self.dim,
                        self.qh,
                        bm=16,
                        bn=32,
                        kv_heads=self.kvh,
                        causal=causal_full,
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
                    f"{sec}/gate_a8",
                    f"full-gate-a8-{self.qh * self.dim}",
                    lambda: primitive(dec.sigmoid_gate_a8, width=self.qh * self.dim),
                    dict(X="FullAtt", Gate="FullGate", Q="A8", S="AS"),
                )
                out_weight = base + ".o_proj.weight"

            if self.out_proj_q4:
                self.projection_out_q4(f"{sec}/out", out_weight, self.h, self.mixdim, "Mix")
            else:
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
                unpack_min_rows=2049,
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
                unpack_min_rows=1281,
            )
            print("BOUND decision layer", i, kind, flush=True)

        if self.has_prefix_split:
            self.emit(
                "prefix_split/save_prefix",
                f"copy-stream-{self.capacity}-{self.h}",
                lambda: primitive(dec.copy_hidden_residual, self.capacity, self.h),
                dict(SrcH="Hidden", SrcR="R0", DstH="PrefixH", DstR="PrefixR"),
            )
            self.emit(
                "prefix_split/save_suffix",
                f"copy-stream-{self.capacity}-{self.h}",
                lambda: primitive(dec.copy_hidden_residual, self.capacity, self.h),
                dict(SrcH="Hidden", SrcR="R0", DstH="SuffixH", DstR="SuffixR"),
            )
            self.emit(
                "prefix_split/merge",
                f"merge-prefix-suffix-{self.capacity}-{self.h}",
                lambda: primitive(dec.merge_prefix_suffix, self.capacity, self.h),
                dict(
                    PrefixH="PrefixH",
                    PrefixR="PrefixR",
                    SuffixH="SuffixH",
                    SuffixR="SuffixR",
                    MergeSource="MergeSource",
                    OutH="Hidden",
                    OutR="R0",
                ),
            )

        self.emit(
            "end/final_norm",
            f"last-norm-fp32-packed-{self.capacity}-{self.h}-s{MAX_SEQUENCES}",
            lambda: primitive(
                dec.last_norm_fp32_packed,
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
                Y="HeadHidden",
            ),
            dynamic=False,
        )
        self.emit(
            "end/readout",
            f"readout-fp32-packed-{self.h}-{self.classes}-s{MAX_SEQUENCES}",
            lambda: primitive(
                dec.readout_head_packed,
                self.h,
                self.classes,
                max_sequences=MAX_SEQUENCES,
            ),
            dict(
                X="HeadHidden",
                W=w.immutable("orinfer.decision.readout.weight"),
                Count="SequenceCount",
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
            rows=dict(
                ranges="RowRanges",
                segments="Segments",
                count="SequenceCount",
                max_sequences=MAX_SEQUENCES,
                alignment=ROW_ALIGNMENT,
            ),
            program="decision",
            length="SeqLength",
            output="DecisionLogits",
            classes=self.classes,
            codes=list(self.decision_config["codes"]),
            temperature=float(self.decision_config.get("temperature", 1.0)),
            attention_mode=self.attention_mode,
        )
        if self.has_prefix_split:
            decision_spec["prefix_split"] = dict(
                prefix_program="decision_prefix",
                suffix_program="decision_suffix",
                tail_program="decision_tail",
                merge_source="MergeSource",
                split_layers=PREFIX_SPLIT_LAYERS,
            )

        source_repo = self.config.get("quantization_config", {}).get("source", "Qwen3.5-Decision")
        out_desc = "Row-Q4" if self.out_proj_q4 else "W8"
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
                f"Original BF16 -> signed-block128 e8p_q4 Q4A8; attention/GDN output projections {out_desc}; "
                "norms FP16; 255-way decision readout FP32; packed multi-sequence + Layer 0..2 prefix split"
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
    p = encoder_parser(__doc__, "qwen35-decision")
    p.set_defaults(context=DEFAULT_CONTEXT)
    p.add_argument("--patches", type=int, default=DEFAULT_PATCHES)
    p.add_argument(
        "--out-proj-q4",
        action="store_true",
        help="Quantize W8 attention/GDN output projections to Row-Q4 for A/B quality/latency evaluation",
    )
    args = p.parse_args()
    if not 512 <= args.context <= 16384 or args.context % 32:
        p.error("Context must be a multiple of 32 in 512..16384")
    if not 1024 <= args.patches <= 32768 or args.patches % 4:
        p.error("Patches must be a multiple of 4 in 1024..32768")
    args.engine = args.engine.resolve(strict=True)
    with atomic_model(args.model_output, engine=args.engine) as root:
        Builder(args, root).publish()


if __name__ == "__main__":
    main()
