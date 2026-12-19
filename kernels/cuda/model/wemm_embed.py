"""TileLang kernels specific to WeMM-Embedding-2B S3 E8P Q4A8 execution.

Provides:
- gdn_gated_norm_rotate_a8: Fused GDN gated RMSNorm + signed-block128 register Hadamard + A8
- sigmoid_gate_rotate_a8: Fused full-attention sigmoid gate + signed-block128 register Hadamard + A8
- special_token_overlay: Exact FP16 overwrite for <embedding> and special boundary token rows
- last_norm_l2_fp32_packed: Fused last-token zero-centered RMSNorm + FP32 L2 normalization
- residual_norm_rotate_a8_fast: Zero-SMEM register-FHT residual RMSNorm + optional Norm output + A8
- full_prepare_mrope_fp16_fast: Warp-per-head Q/K RMSNorm + 3D MRoPE (contiguous or split Q/KV)
- swiglu_rotate_a8_fast: High-bandwidth SwiGLU + register FHT128 + A8
- vision_position_rope_packed: Batched multi-image 2D bilinear pos_embed + precomputed 2D RoPE table
- vision_layernorm_rotate_a8: Fused Vision LayerNorm + register FHT128 + A8
- vision_residual_layernorm_rotate_a8: Fused Vision residual add + LayerNorm + register FHT128 + A8
- vision_merger_residual_norm_rotate_a8: Fused Layer-23 residual + merger LayerNorm + 4x FHT128 + A8
- vision_qkv_rope_packed: Fast Vision QKV split + cached 2D RoPE
- vision_attention_packed: Segmented FlashAttention-2 Vision kernel (register P + stages=2)
"""

import math
import tilelang.language as T

from kernels.cuda.model.decision import WARP_REDUCE_SOURCE
from kernels.cuda.model.rotation_a8 import (
    REGISTER_ROTATION_SOURCE,
    _rotation_code,
    _rotation_scale,
)
from kernels.shared.rows import row_count
from orinfer_build.compiler.cuda.common import orin_jit

COMBINED_ROTATE_SOURCE = WARP_REDUCE_SOURCE + "\n" + REGISTER_ROTATION_SOURCE

EX2_ACTIVATION_SOURCE = """
__device__ __forceinline__ float orinfer_silu_ex2(float x) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    return __fdividef(x, 1.0f + e);
}
__device__ __forceinline__ float orinfer_sig_ex2(float x) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    return __fdividef(1.0f, 1.0f + e);
}
"""

BF16_HELPER_SOURCE = """
__device__ __forceinline__ float orinfer_bf16_to_f32(unsigned short h) {
    return __uint_as_float(static_cast<unsigned>(h) << 16);
}
__device__ __forceinline__ unsigned short orinfer_f32_to_bf16(float x) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}
__device__ __forceinline__ float orinfer_fast_silu_f32(float x) {
    return (x < -80.0f) ? 0.0f : __fdividef(x, 1.0f + __expf(-x));
}
"""

COMBINED_BF16_ROTATE_SOURCE = COMBINED_ROTATE_SOURCE + "\n" + BF16_HELPER_SOURCE


@orin_jit
def gdn_gated_norm_rotate_a8(heads: int = 16, threads: int = 256, gate: str = "silu"):
    """Fused per-head GDN RMSNorm + SiLU gate + signed-block128 rotation + row A8."""
    from kernels.cuda.operators.op17_gdn_gated_norm import WIDTH, gated_norm_epilogue

    warps = threads // 32
    if heads <= 0 or threads not in (128, 256) or heads % warps != 0 or WIDTH != 128:
        raise ValueError("Invalid fused GDN gated-norm rotate-A8 geometry")
    if gate not in ("silu", "sigmoid"):
        raise ValueError("Invalid GDN output gate type")
    heads_per_warp = heads // warps
    local_elems = heads_per_warp * 4
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, heads, WIDTH), T.float16),
        Z: T.Tensor((rows, heads, WIDTH), T.float16),
        W: T.Tensor((WIDTH,), T.float16),
        Signs: T.Tensor((heads * WIDTH,), T.int8),
        Q: T.Tensor((rows, heads * WIDTH), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(COMBINED_ROTATE_SOURCE + "\n" + EX2_ACTIVATION_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_max = T.alloc_shared((warps,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            for hw in T.unroll(heads_per_warp):
                h = warp * heads_per_warp + hw
                sq = T.alloc_local((1,), T.float32)
                sq[0] = 0.0
                for r in T.unroll(4):
                    d = r * 32 + lane
                    xv = T.cast(X[row, h, d], T.float32)
                    vals[hw * 4 + r] = xv
                    sq[0] += xv * xv
                sum_sq = T.call_pure_extern("float32", "orinfer_warp_sum_f32", sq[0])
                rstd = T.rsqrt(sum_sq / 128.0 + 1e-6)
                for r in T.unroll(4):
                    d = r * 32 + lane
                    if gate == "silu":
                        nv = T.cast(
                            T.cast((vals[hw * 4 + r] * rstd) * T.cast(W[d], T.float32), T.float16),
                            T.float32,
                        )
                        sg = T.cast(
                            T.cast(
                                T.call_pure_extern(
                                    "float32", "orinfer_silu_ex2", T.cast(Z[row, h, d], T.float32)
                                ),
                                T.float16,
                            ),
                            T.float32,
                        )
                        yv = T.cast(T.cast(nv * sg, T.float16), T.float32)
                    else:
                        yv = T.cast(
                            gated_norm_epilogue(
                                vals[hw * 4 + r], Z[row, h, d], W[d], rstd, gate=gate
                            ),
                            T.float32,
                        )
                    vals[hw * 4 + r] = yv * T.cast(Signs[h * 128 + d], T.float32)
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            if lane == 0:
                warp_max[warp] = wmax
            T.sync_threads()
            row_max[0] = warp_max[0]
            for w_idx in T.unroll(1, warps):
                row_max[0] = T.max(row_max[0], warp_max[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[row] = scale[0]
            inv = T.alloc_local((1,), T.float32)
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for hw in T.unroll(heads_per_warp):
                h = warp * heads_per_warp + hw
                for r in T.unroll(4):
                    d = r * 32 + lane
                    Q[row, h * 128 + d] = T.cast(
                        _rotation_code(vals[hw * 4 + r], scale[0], inv[0]), T.int8
                    )

    return main


@orin_jit
def sigmoid_gate_rotate_a8(width: int = 2048, threads: int = 256):
    """Fused full-attention sigmoid gate + signed-block128 rotation + row A8."""
    warps = threads // 32
    if width <= 0 or threads not in (128, 256) or width % (warps * 128) != 0:
        raise ValueError("Invalid fused sigmoid-gate rotate-A8 geometry")
    blocks_per_warp = (width // 128) // warps
    local_elems = blocks_per_warp * 4
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, width), T.float16),
        Gate: T.Tensor((rows, width), T.float16),
        Signs: T.Tensor((width,), T.int8),
        Q: T.Tensor((rows, width), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(REGISTER_ROTATION_SOURCE + "\n" + EX2_ACTIVATION_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_max = T.alloc_shared((warps,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    val = T.cast(X[row, col], T.float32)
                    raw = T.cast(Gate[row, col], T.float32)
                    sig = T.call_pure_extern("float32", "orinfer_sig_ex2", raw)
                    yv = T.cast(
                        T.cast(val * T.cast(T.cast(sig, T.float16), T.float32), T.float16),
                        T.float32,
                    )
                    vals[bw * 4 + r] = yv * T.cast(Signs[col], T.float32)
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            if lane == 0:
                warp_max[warp] = wmax
            T.sync_threads()
            row_max[0] = warp_max[0]
            for w_idx in T.unroll(1, warps):
                row_max[0] = T.max(row_max[0], warp_max[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[row] = scale[0]
            inv = T.alloc_local((1,), T.float32)
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = T.cast(_rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8)

    return main


@orin_jit
def special_token_overlay(hidden: int = 2048, num_special: int = 7, threads: int = 256):
    """Overwrite exact FP16 embedding rows for <embedding> and special boundary tokens."""
    if hidden <= 0 or num_special <= 0 or threads not in (128, 256) or hidden % threads != 0:
        raise ValueError("Invalid special_token_overlay geometry")
    elems = hidden // threads
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        IDs: T.Tensor((rows,), T.int32),
        SpecialIDs: T.Tensor((num_special,), T.int32),
        SpecialWeights: T.Tensor((num_special, hidden), T.float16),
        Hidden: T.Tensor((rows, hidden), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            tid = T.get_thread_binding()
            token = IDs[row]
            match = T.alloc_local((1,), T.int32)
            match[0] = -1
            for s in T.unroll(num_special):
                if token == SpecialIDs[s]:
                    match[0] = s
            if match[0] >= 0:
                idx = match[0]
                for r in T.unroll(elems):
                    col = r * threads + tid
                    Hidden[row, col] = SpecialWeights[idx, col]

    return main


@orin_jit
def last_norm_l2_fp32_packed(
    capacity: int,
    hidden: int = 2048,
    max_sequences: int = 128,
    epsilon: float = 1e-6,
    threads: int = 256,
    zero_centered: bool = True,
):
    """Gather each packed sequence's final token, RMSNorm in FP32, and L2-normalize."""
    if (
        capacity <= 0
        or hidden <= 0
        or not 1 <= max_sequences <= 128
        or epsilon <= 0
        or threads not in (128, 256, 512)
    ):
        raise ValueError("Invalid packed last_norm_l2 geometry")
    columns = ((hidden + threads - 1) // threads) * threads

    @T.prim_func
    def kernel(
        X: T.Tensor((capacity, hidden), T.float16),
        R: T.Tensor((capacity, hidden), T.float32),
        Segments: T.Tensor((max_sequences, 2), T.int32),
        Count: T.Tensor((1,), T.int32),
        W: T.Tensor((hidden,), T.float16),
        Y: T.Tensor((max_sequences, hidden), T.float32),
    ):
        with T.Kernel(max_sequences, threads=threads) as seq:
            if seq < Count[0]:
                value = T.alloc_fragment((columns,), T.float32)
                square = T.alloc_fragment((columns,), T.float32)
                normed = T.alloc_fragment((columns,), T.float32)
                norm_sq = T.alloc_fragment((columns,), T.float32)
                total = T.alloc_fragment((1,), T.float32)
                l2_total = T.alloc_fragment((1,), T.float32)
                row = Segments[seq, 1] - 1
                for j in T.Parallel(columns):
                    value[j] = 0.0
                    if j < hidden:
                        value[j] = T.cast(X[row, j], T.float32) + R[row, j]
                    square[j] = value[j] * value[j]
                T.reduce_sum(square, total, dim=0)
                rstd = T.rsqrt(total[0] / hidden + epsilon)
                for j in T.Parallel(columns):
                    normed[j] = 0.0
                    if j < hidden:
                        normed[j] = (value[j] * rstd) * (
                            T.cast(W[j], T.float32) + (1.0 if zero_centered else 0.0)
                        )
                    norm_sq[j] = normed[j] * normed[j]
                T.reduce_sum(norm_sq, l2_total, dim=0)
                inv_l2 = T.rsqrt(T.max(l2_total[0], 1e-24))
                for j in T.Parallel(columns):
                    if j < hidden:
                        Y[seq, j] = normed[j] * inv_l2

    return kernel


@orin_jit
def residual_norm_rotate_a8_fast(
    capacity: int,
    hidden: int = 2048,
    *,
    write_norm: bool = True,
    zero_centered: bool = True,
    epsilon: float = 1e-6,
    threads: int = 256,
):
    """Register-FHT128 residual RMSNorm + signed rotation + row A8 (optional Norm store)."""
    warps = threads // 32
    if capacity <= 0 or hidden <= 0 or threads not in (128, 256) or hidden % (warps * 128) != 0:
        raise ValueError("Invalid fast residual_norm_rotate_a8 geometry")
    blocks_per_warp = (hidden // 128) // warps
    local_elems = blocks_per_warp * 4
    inv_hidden = 1.0 / hidden
    m = row_count(capacity, True)

    @T.macro
    def _body(X, R, W, Y, RO, Signs, Q, S):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(COMBINED_ROTATE_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_buf = T.alloc_shared((warps,), T.float32)
            row_acc = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            sq = T.alloc_local((1,), T.float32)
            sq[0] = 0.0
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    v = T.cast(X[row, col], T.float32) + R[row, col]
                    RO[row, col] = v
                    vals[bw * 4 + r] = v
                    sq[0] += v * v
            wsum = T.call_pure_extern("float32", "orinfer_warp_sum_f32", sq[0])
            if lane == 0:
                warp_buf[warp] = wsum
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] += warp_buf[w_idx]
            rstd = T.rsqrt(row_acc[0] * inv_hidden + epsilon)
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    w_val = T.cast(W[col], T.float32) + (1.0 if zero_centered else 0.0)
                    nv_f16 = T.cast((vals[bw * 4 + r] * rstd) * w_val, T.float16)
                    if write_norm:
                        Y[row, col] = nv_f16
                    vals[bw * 4 + r] = T.cast(nv_f16, T.float32) * T.cast(Signs[col], T.float32)
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            T.sync_threads()
            if lane == 0:
                warp_buf[warp] = wmax
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] = T.max(row_acc[0], warp_buf[w_idx])
            scale[0] = _rotation_scale(row_acc[0])
            if tid == 0:
                S[row] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = T.cast(_rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8)

    if write_norm:

        @T.prim_func
        def main_norm(
            X: T.Tensor((m, hidden), T.float16),
            R: T.Tensor((m, hidden), T.float32),
            W: T.Tensor((hidden,), T.float16),
            Y: T.Tensor((m, hidden), T.float16),
            RO: T.Tensor((m, hidden), T.float32),
            Signs: T.Tensor((hidden,), T.int8),
            Q: T.Tensor((m, hidden), T.int8),
            S: T.Tensor((m,), T.float16),
        ):
            _body(X, R, W, Y, RO, Signs, Q, S)

        return main_norm

    @T.prim_func
    def main_nonorm(
        X: T.Tensor((m, hidden), T.float16),
        R: T.Tensor((m, hidden), T.float32),
        W: T.Tensor((hidden,), T.float16),
        RO: T.Tensor((m, hidden), T.float32),
        Signs: T.Tensor((hidden,), T.int8),
        Q: T.Tensor((m, hidden), T.int8),
        S: T.Tensor((m,), T.float16),
    ):
        _body(X, R, W, X, RO, Signs, Q, S)

    return main_nonorm


@orin_jit
def full_prepare_mrope_fp16_fast(
    context: int,
    section: tuple[int, int, int],
    max_position: int,
    query_heads: int = 8,
    kv_heads: int = 2,
    dimension: int = 256,
    rotary_dim: int = 64,
    gated: bool = True,
    zero_centered: bool = True,
    split_qkv: bool = False,
):
    """Warp-per-head zero-centered Q/K RMSNorm + 3D MRoPE with zero SMEM norm round-trip."""
    if min(context, max_position, query_heads, kv_heads) <= 0 or query_heads % kv_heads:
        raise ValueError("Invalid fast full-attention head geometry")
    if dimension != 256 or rotary_dim != 64:
        raise ValueError("Fast warp-per-head MRoPE requires dimension=256 and rotary_dim=64")
    if query_heads != 8 or kv_heads != 2 or not gated:
        raise ValueError("Fast warp-per-head MRoPE requires Qwen3.5-2B 8Q/2KV gated layout")
    qwidth = query_heads * dimension * 2
    kv_width = kv_heads * dimension
    vstart = qwidth + kv_width
    width = vstart + kv_width
    rows = T.dynamic("rows")
    inv_dim = 1.0 / dimension

    @T.macro
    def _body(X, QIn, KVIn, WQ, WK, Cache, MRope, Q, Gate, K, V):
        with T.Kernel(rows, threads=256) as row:
            T.import_source(WARP_REDUCE_SOURCE)
            cos_s = T.alloc_shared((32,), T.float32)
            sin_s = T.alloc_shared((32,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            if tid < 32:
                axis = T.if_then_else(
                    tid % 3 == 1 and tid < section[1] * 3,
                    1,
                    T.if_then_else(tid % 3 == 2 and tid < section[2] * 3, 2, 0),
                )
                pos = MRope[row, axis]
                cos_s[tid] = T.cast(Cache[pos, tid], T.float32)
                sin_s[tid] = T.cast(Cache[pos, tid + 32], T.float32)
            T.sync_threads()
            # All 8 warps process the 8 Q heads in parallel (r=0 holds 0..31, r=1 holds 32..63).
            sq = T.alloc_local((1,), T.float32)
            sq[0] = 0.0
            for r in T.unroll(8):
                j = r * 32 + lane
                v = T.cast(
                    QIn[row, warp * 512 + j] if split_qkv else X[row, warp * 512 + j],
                    T.float32,
                )
                Gate[row, warp * 256 + j] = (
                    QIn[row, warp * 512 + 256 + j] if split_qkv else X[row, warp * 512 + 256 + j]
                )
                vals[r] = v
                sq[0] += v * v
            sum_sq = T.call_pure_extern("float32", "orinfer_warp_sum_f32", sq[0])
            rstd = T.rsqrt(sum_sq * inv_dim + 1e-6)
            for r in T.unroll(8):
                j = r * 32 + lane
                w_val = T.cast(WQ[j], T.float32) + (1.0 if zero_centered else 0.0)
                vals[r] = T.cast(T.cast((vals[r] * rstd) * w_val, T.float16), T.float32)
            c = cos_s[lane]
            s = sin_s[lane]
            a0 = T.cast(T.cast(vals[0] * c, T.float16), T.float32)
            b0 = T.cast(T.cast(vals[1] * s, T.float16), T.float32)
            a1 = T.cast(T.cast(vals[1] * c, T.float16), T.float32)
            b1 = T.cast(T.cast(vals[0] * s, T.float16), T.float32)
            Q[row, warp * 256 + lane] = T.cast(a0 - b0, T.float16)
            Q[row, warp * 256 + 32 + lane] = T.cast(a1 + b1, T.float16)
            for r in T.unroll(2, 8):
                Q[row, warp * 256 + r * 32 + lane] = T.cast(vals[r], T.float16)

            # Warps 0..1 process the 2 KV heads in parallel.
            if warp < kv_heads:
                sq_k = T.alloc_local((1,), T.float32)
                sq_k[0] = 0.0
                for r in T.unroll(8):
                    j = r * 32 + lane
                    kv_val = T.cast(
                        KVIn[row, warp * 256 + j] if split_qkv else X[row, qwidth + warp * 256 + j],
                        T.float32,
                    )
                    V[row, warp * 256 + j] = (
                        KVIn[row, kv_width + warp * 256 + j]
                        if split_qkv
                        else X[row, vstart + warp * 256 + j]
                    )
                    vals[r] = kv_val
                    sq_k[0] += kv_val * kv_val
                sum_k = T.call_pure_extern("float32", "orinfer_warp_sum_f32", sq_k[0])
                rstd_k = T.rsqrt(sum_k * inv_dim + 1e-6)
                for r in T.unroll(8):
                    j = r * 32 + lane
                    wk_val = T.cast(WK[j], T.float32) + (1.0 if zero_centered else 0.0)
                    vals[r] = T.cast(T.cast((vals[r] * rstd_k) * wk_val, T.float16), T.float32)
                ka0 = T.cast(T.cast(vals[0] * c, T.float16), T.float32)
                kb0 = T.cast(T.cast(vals[1] * s, T.float16), T.float32)
                ka1 = T.cast(T.cast(vals[1] * c, T.float16), T.float32)
                kb1 = T.cast(T.cast(vals[0] * s, T.float16), T.float32)
                K[row, warp * 256 + lane] = T.cast(ka0 - kb0, T.float16)
                K[row, warp * 256 + 32 + lane] = T.cast(ka1 + kb1, T.float16)
                for r in T.unroll(2, 8):
                    K[row, warp * 256 + r * 32 + lane] = T.cast(vals[r], T.float16)

    if split_qkv:

        @T.prim_func
        def kernel_split(
            QIn: T.Tensor((rows, qwidth), T.float16),
            KVIn: T.Tensor((rows, 2 * kv_width), T.float16),
            WQ: T.Tensor((dimension,), T.float16),
            WK: T.Tensor((dimension,), T.float16),
            Cache: T.Tensor((max_position, rotary_dim), T.float16),
            MRope: T.Tensor((context, 3), T.int32),
            Q: T.Tensor((rows, query_heads * dimension), T.float16),
            Gate: T.Tensor((rows, query_heads * dimension), T.float16),
            K: T.Tensor((rows, kv_width), T.float16),
            V: T.Tensor((rows, kv_width), T.float16),
        ):
            _body(QIn, QIn, KVIn, WQ, WK, Cache, MRope, Q, Gate, K, V)

        return kernel_split

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, width), T.float16),
        WQ: T.Tensor((dimension,), T.float16),
        WK: T.Tensor((dimension,), T.float16),
        Cache: T.Tensor((max_position, rotary_dim), T.float16),
        MRope: T.Tensor((context, 3), T.int32),
        Q: T.Tensor((rows, query_heads * dimension), T.float16),
        Gate: T.Tensor((rows, query_heads * dimension), T.float16),
        K: T.Tensor((rows, kv_width), T.float16),
        V: T.Tensor((rows, kv_width), T.float16),
    ):
        _body(X, X, X, WQ, WK, Cache, MRope, Q, Gate, K, V)

    return kernel


@orin_jit
def swiglu_rotate_a8_fast(capacity: int, inputs: int = 6144, threads: int = 256):
    """High-bandwidth SwiGLU + block128 register FHT + row A8 without excessive unroll bloat."""
    warps = threads // 32
    blocks = inputs // 128
    if (
        capacity <= 0
        or inputs <= 0
        or inputs % 128 != 0
        or threads not in (128, 256)
        or blocks % warps != 0
    ):
        raise ValueError("Invalid fast SwiGLU rotation geometry")
    blocks_per_warp = blocks // warps
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        X: T.Tensor((m, inputs * 2), T.float16),
        Signs: T.Tensor((inputs,), T.int8),
        Q: T.Tensor((m, inputs), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(COMBINED_BF16_ROTATE_SOURCE)
            buf = T.alloc_shared((inputs,), T.float16)
            warp_max = T.alloc_shared((warps,), T.float32)
            vals = T.alloc_local((4,), T.float32)
            local_max = T.alloc_local((1,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            local_max[0] = 0.0
            for bw in T.unroll(blocks_per_warp):
                base = (bw * warps + warp) * 128
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    gate = T.cast(X[row, col], T.float32)
                    up = T.cast(X[row, col + inputs], T.float32)
                    s_g = T.call_pure_extern("float32", "orinfer_fast_silu_f32", gate)
                    val = T.cast(T.cast(s_g * up, T.float16), T.float32)
                    vals[r] = val * T.cast(Signs[col], T.float32)
                T.evaluate(
                    T.call_extern("void", "orinfer_fht128", T.access_ptr(vals[0], "rw", 4), 4)
                )
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    rot = T.cast(T.cast(vals[r] * 0.08838834764831845, T.float16), T.float32)
                    buf[col] = T.cast(rot, T.float16)
                    local_max[0] = T.max(local_max[0], T.abs(rot))
            wmax = T.call_pure_extern("float32", "orinfer_warp_max_f32", local_max[0])
            if lane == 0:
                warp_max[warp] = wmax
            T.sync_threads()
            row_max[0] = warp_max[0]
            for w_idx in T.unroll(1, warps):
                row_max[0] = T.max(row_max[0], warp_max[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[row, 0] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                base = (bw * warps + warp) * 128
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    Q[row, col] = T.cast(
                        _rotation_code(T.cast(buf[col], T.float32), scale[0], inv[0]), T.int8
                    )

    return main


@orin_jit
def vision_position_rope_packed(
    hidden: int = 1024,
    heads: int = 16,
    grid_side: int = 48,
    merge: int = 2,
    dtype: str = "float16",
):
    """Batched multi-image 2D bilinear pos_embed + one-shot 2D RoPE cos/sin table."""
    dim = hidden // heads
    half = dim // 2
    quarter = dim // 4
    log2_base = -math.log2(10000.0) / quarter
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, hidden), dtype),
        W: T.Tensor((grid_side * grid_side, hidden), dtype),
        Ranges: T.Tensor((rows, 2), T.int32),
        Grids: T.Tensor((rows, 2), T.int32),
        Y: T.Tensor((rows, hidden), dtype),
        CosSin: T.Tensor((rows, dim), T.float32),
    ):
        with T.Kernel(rows, threads=256) as row:
            tid = T.get_thread_binding()
            start = Ranges[row, 0]
            end = Ranges[row, 1]
            if row < end:
                local = row - start
                gh = Grids[row, 0]
                gw = Grids[row, 1]
                h = (local // (merge * merge) // (gw // merge)) * merge + (
                    local % (merge * merge)
                ) // merge
                w = (local // (merge * merge) % (gw // merge)) * merge + local % merge
                if tid < half:
                    pos = T.if_then_else(tid < quarter, h, w)
                    angle = T.cast(pos, T.float32) * T.exp2(
                        log2_base * T.cast(tid % quarter, T.float32)
                    )
                    CosSin[row, tid] = T.cos(angle)
                    CosSin[row, half + tid] = T.sin(angle)
                hf = T.cast(h, T.float32) * (grid_side - 1) / T.max(gh - 1, 1)
                wf = T.cast(w, T.float32) * (grid_side - 1) / T.max(gw - 1, 1)
                h0 = T.cast(T.floor(hf), T.int32)
                w0 = T.cast(T.floor(wf), T.int32)
                h1 = T.min(h0 + 1, grid_side - 1)
                w1 = T.min(w0 + 1, grid_side - 1)
                dh = hf - T.cast(h0, T.float32)
                dw = wf - T.cast(w0, T.float32)
                i00 = h0 * grid_side + w0
                i01 = h0 * grid_side + w1
                i10 = h1 * grid_side + w0
                i11 = h1 * grid_side + w1
                w00 = T.cast(T.cast((1.0 - dh) * (1.0 - dw), dtype), T.float32)
                w01 = T.cast(T.cast((1.0 - dh) * dw, dtype), T.float32)
                w10 = T.cast(T.cast(dh * (1.0 - dw), dtype), T.float32)
                w11 = T.cast(T.cast(dh * dw, dtype), T.float32)
                for r in T.unroll(hidden // 256):
                    j = r * 256 + tid
                    a = T.cast(T.cast(W[i00, j], T.float32) * w00, dtype)
                    b = T.cast(T.cast(W[i01, j], T.float32) * w01, dtype)
                    c = T.cast(T.cast(W[i10, j], T.float32) * w10, dtype)
                    d = T.cast(T.cast(W[i11, j], T.float32) * w11, dtype)
                    ab = T.cast(T.cast(a, T.float32) + T.cast(b, T.float32), dtype)
                    abc = T.cast(T.cast(ab, T.float32) + T.cast(c, T.float32), dtype)
                    total = T.cast(T.cast(abc, T.float32) + T.cast(d, T.float32), dtype)
                    Y[row, j] = T.cast(X[row, j], T.float32) + T.cast(total, T.float32)
            else:
                if tid < dim:
                    CosSin[row, tid] = 0.0
                for r in T.unroll(hidden // 256):
                    Y[row, r * 256 + tid] = 0.0

    return kernel


@orin_jit
def vision_layernorm_rotate_a8(
    hidden: int = 1024,
    *,
    with_residual: bool = False,
    epsilon: float = 1e-6,
    threads: int = 256,
):
    """Fused Vision [residual add +] LayerNorm + signed block128 register FHT + row A8."""
    warps = threads // 32
    if hidden <= 0 or threads not in (128, 256) or hidden % (warps * 128) != 0:
        raise ValueError("Invalid fused Vision LayerNorm+rotate geometry")
    blocks_per_warp = (hidden // 128) // warps
    local_elems = blocks_per_warp * 4
    inv_hidden = 1.0 / hidden
    rows = T.dynamic("rows")

    @T.macro
    def _body(X, R, W, B, Signs, Q, S):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(COMBINED_ROTATE_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_buf = T.alloc_shared((warps,), T.float32)
            row_acc = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            s_val = T.alloc_local((1,), T.float32)
            s_val[0] = 0.0
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    if with_residual:
                        h_f16 = T.cast(
                            T.cast(X[row, col], T.float32) + T.cast(R[row, col], T.float32),
                            T.float16,
                        )
                        R[row, col] = h_f16
                        v = T.cast(h_f16, T.float32)
                    else:
                        v = T.cast(X[row, col], T.float32)
                    vals[bw * 4 + r] = v
                    s_val[0] += v
            wsum = T.call_pure_extern("float32", "orinfer_warp_sum_f32", s_val[0])
            if lane == 0:
                warp_buf[warp] = wsum
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] += warp_buf[w_idx]
            mu = row_acc[0] * inv_hidden
            s_val[0] = 0.0
            for i in T.unroll(local_elems):
                centered = vals[i] - mu
                vals[i] = centered
                s_val[0] += centered * centered
            wvar = T.call_pure_extern("float32", "orinfer_warp_sum_f32", s_val[0])
            T.sync_threads()
            if lane == 0:
                warp_buf[warp] = wvar
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] += warp_buf[w_idx]
            rstd = T.rsqrt(row_acc[0] * inv_hidden + epsilon)
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    nv_f16 = T.cast(
                        vals[bw * 4 + r] * rstd * T.cast(W[col], T.float32)
                        + T.cast(B[col], T.float32),
                        T.float16,
                    )
                    vals[bw * 4 + r] = T.cast(nv_f16, T.float32) * T.cast(Signs[col], T.float32)
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            T.sync_threads()
            if lane == 0:
                warp_buf[warp] = wmax
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] = T.max(row_acc[0], warp_buf[w_idx])
            scale[0] = _rotation_scale(row_acc[0])
            if tid == 0:
                S[row] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = T.cast(_rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8)

    if with_residual:

        @T.prim_func
        def main_res(
            X: T.Tensor((rows, hidden), T.float16),
            R: T.Tensor((rows, hidden), T.float16),
            W: T.Tensor((hidden,), T.float16),
            B: T.Tensor((hidden,), T.float16),
            Signs: T.Tensor((hidden,), T.int8),
            Q: T.Tensor((rows, hidden), T.int8),
            S: T.Tensor((rows,), T.float16),
        ):
            _body(X, R, W, B, Signs, Q, S)

        return main_res

    @T.prim_func
    def main_nores(
        X: T.Tensor((rows, hidden), T.float16),
        W: T.Tensor((hidden,), T.float16),
        B: T.Tensor((hidden,), T.float16),
        Signs: T.Tensor((hidden,), T.int8),
        Q: T.Tensor((rows, hidden), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        _body(X, X, W, B, Signs, Q, S)

    return main_nores


@orin_jit
def vision_merger_residual_norm_rotate_a8(
    hidden: int = 1024,
    epsilon: float = 1e-6,
):
    """Fused final residual2 + per-patch merger.norm + 4x spatial merge FHT128 + A8."""
    if hidden != 1024:
        raise ValueError("Fused merger residual-norm-rotate requires hidden=1024")
    inv_hidden = 1.0 / hidden
    merged_rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((merged_rows * 4, hidden), T.float16),
        R: T.Tensor((merged_rows * 4, hidden), T.float16),
        W: T.Tensor((hidden,), T.float16),
        B: T.Tensor((hidden,), T.float16),
        Signs: T.Tensor((4 * hidden,), T.int8),
        Q: T.Tensor((merged_rows, 4 * hidden), T.int8),
        S: T.Tensor((merged_rows,), T.float16),
    ):
        # 8 warps = 2 warps per sub-patch (4 sub-patches per merged token, 4 block128s per warp)
        with T.Kernel(merged_rows, threads=256) as mrow:
            T.import_source(COMBINED_ROTATE_SOURCE)
            vals = T.alloc_local((16,), T.float32)
            pair_buf = T.alloc_shared((8,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            sub = warp // 2
            half_w = warp % 2
            patch_row = mrow * 4 + sub
            s_val = T.alloc_local((1,), T.float32)
            s_val[0] = 0.0
            for bw in T.unroll(4):
                blk = half_w * 4 + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    v = T.cast(
                        T.cast(
                            T.cast(X[patch_row, col], T.float32)
                            + T.cast(R[patch_row, col], T.float32),
                            T.float16,
                        ),
                        T.float32,
                    )
                    vals[bw * 4 + r] = v
                    s_val[0] += v
            wsum = T.call_pure_extern("float32", "orinfer_warp_sum_f32", s_val[0])
            if lane == 0:
                pair_buf[warp] = wsum
            T.sync_threads()
            mu = (pair_buf[sub * 2] + pair_buf[sub * 2 + 1]) * inv_hidden
            s_val[0] = 0.0
            for i in T.unroll(16):
                centered = vals[i] - mu
                vals[i] = centered
                s_val[0] += centered * centered
            wvar = T.call_pure_extern("float32", "orinfer_warp_sum_f32", s_val[0])
            T.sync_threads()
            if lane == 0:
                pair_buf[warp] = wvar
            T.sync_threads()
            rstd = T.rsqrt((pair_buf[sub * 2] + pair_buf[sub * 2 + 1]) * inv_hidden + epsilon)
            for bw in T.unroll(4):
                blk = half_w * 4 + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    nv_f16 = T.cast(
                        vals[bw * 4 + r] * rstd * T.cast(W[col], T.float32)
                        + T.cast(B[col], T.float32),
                        T.float16,
                    )
                    vals[bw * 4 + r] = T.cast(nv_f16, T.float32) * T.cast(
                        Signs[sub * hidden + col], T.float32
                    )
            T.evaluate(T.call_extern("void", "orinfer_fht128", T.access_ptr(vals[0], "rw", 16), 16))
            for i in T.unroll(16):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32", "orinfer_rotation_max", T.access_ptr(vals[0], "r", 16), 16
            )
            T.sync_threads()
            if lane == 0:
                pair_buf[warp] = wmax
            T.sync_threads()
            row_max[0] = pair_buf[0]
            for w_idx in T.unroll(1, 8):
                row_max[0] = T.max(row_max[0], pair_buf[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[mrow] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(4):
                blk = half_w * 4 + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[mrow, sub * hidden + col] = T.cast(
                        _rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8
                    )

    return main


@orin_jit
def vision_qkv_rope_packed(hidden: int = 1024, heads: int = 16):
    """Fast Vision QKV split + cached 2D RoPE using precomputed CosSin[rows, dim]."""
    dim = hidden // heads
    half = dim // 2
    if hidden != 1024 or heads != 16 or dim != 64:
        raise ValueError("Fast Vision QKV RoPE requires hidden=1024, heads=16")
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, 3 * hidden), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        CosSin: T.Tensor((rows, dim), T.float32),
        Q: T.Tensor((rows, hidden), T.float16),
        K: T.Tensor((rows, hidden), T.float16),
        V: T.Tensor((rows, hidden), T.float16),
    ):
        # 256 threads = 8 warps; each warp handles 2 heads (each lane owns pair (lane, lane+32))!
        with T.Kernel(rows, threads=256) as row:
            cos_s = T.alloc_shared((half,), T.float32)
            sin_s = T.alloc_shared((half,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            if tid < half:
                cos_s[tid] = CosSin[row, tid]
                sin_s[tid] = CosSin[row, half + tid]
            T.sync_threads()
            end = Ranges[row, 1]
            if row < end:
                c = cos_s[lane]
                s = sin_s[lane]
                for hh in T.unroll(2):
                    h = warp * 2 + hh
                    base_h = h * dim
                    q0 = T.cast(X[row, base_h + lane], T.float32)
                    q1 = T.cast(X[row, base_h + half + lane], T.float32)
                    Q[row, base_h + lane] = T.cast(q0 * c - q1 * s, T.float16)
                    Q[row, base_h + half + lane] = T.cast(q1 * c + q0 * s, T.float16)
                    k0 = T.cast(X[row, hidden + base_h + lane], T.float32)
                    k1 = T.cast(X[row, hidden + base_h + half + lane], T.float32)
                    K[row, base_h + lane] = T.cast(k0 * c - k1 * s, T.float16)
                    K[row, base_h + half + lane] = T.cast(k1 * c + k0 * s, T.float16)
                    V[row, base_h + lane] = X[row, 2 * hidden + base_h + lane]
                    V[row, base_h + half + lane] = X[row, 2 * hidden + base_h + half + lane]
            else:
                for hh in T.unroll(2):
                    h = warp * 2 + hh
                    base_h = h * dim
                    Q[row, base_h + lane] = 0.0
                    Q[row, base_h + half + lane] = 0.0
                    K[row, base_h + lane] = 0.0
                    K[row, base_h + half + lane] = 0.0
                    V[row, base_h + lane] = 0.0
                    V[row, base_h + half + lane] = 0.0

    return kernel


@orin_jit
def vision_rotate_a8_fast(width: int = 1024, threads: int = 256):
    """256-thread zero-spill signed block128 register FHT + row A8 for Vision projections."""
    warps = threads // 32
    if width <= 0 or threads not in (128, 256) or width % (warps * 128) != 0:
        raise ValueError("Invalid fast Vision rotate_a8 geometry")
    blocks_per_warp = (width // 128) // warps
    local_elems = blocks_per_warp * 4
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, width), T.float16),
        Signs: T.Tensor((width,), T.int8),
        Q: T.Tensor((rows, width), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(COMBINED_ROTATE_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_max = T.alloc_shared((warps,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    vals[bw * 4 + r] = T.cast(X[row, col], T.float32) * T.cast(
                        Signs[col], T.float32
                    )
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            if lane == 0:
                warp_max[warp] = wmax
            T.sync_threads()
            row_max[0] = warp_max[0]
            for w_idx in T.unroll(1, warps):
                row_max[0] = T.max(row_max[0], warp_max[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[row] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = T.cast(_rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8)

    return main


@orin_jit
def vision_attention_packed(
    hidden: int = 1024,
    heads: int = 16,
    bm: int = 64,
    bn: int = 64,
    threads: int = 128,
    fp16_acc: bool = False,
    prescale_q: bool = False,
):
    """Segmented split-tail FlashAttention-2 for batched multi-image Vision (register P)."""
    dim = hidden // heads
    if hidden % heads or dim != 64 or bm not in (64, 128) or bn not in (64, 128):
        raise ValueError("Invalid packed Vision FlashAttention-2 geometry")
    scale = math.sqrt(1.0 / dim) * 1.4426950408889634
    rows = T.dynamic("rows")
    acc_dt = T.float16 if fp16_acc else T.float32

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, hidden), T.float16),
        K: T.Tensor((rows, hidden), T.float16),
        V: T.Tensor((rows, hidden), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Y: T.Tensor((rows, hidden), T.float16),
    ):
        with T.Kernel(T.ceildiv(rows, bm), heads, threads=threads) as (qb, head):
            query = qb * bm
            base = Ranges[query, 0]
            end = Ranges[query, 1]
            q = T.alloc_shared((bm, dim), T.float16)
            k = T.alloc_shared((bn, dim), T.float16)
            v = T.alloc_shared((bn, dim), T.float16)
            score_acc = T.alloc_fragment((bm, bn), acc_dt)
            score = T.alloc_fragment((bm, bn), T.float32)
            p = T.alloc_fragment((bm, bn), T.float16)
            out = T.alloc_fragment((bm, dim), acc_dt)
            maximum = T.alloc_fragment((bm,), T.float32)
            previous = T.alloc_fragment((bm,), T.float32)
            denom = T.alloc_fragment((bm,), T.float32)
            correction = T.alloc_fragment((bm,), T.float32)
            corr_h = T.alloc_fragment((bm,), T.float16)
            rowsum = T.alloc_fragment((bm,), T.float32)
            T.fill(maximum, -1e30)
            T.clear(denom)
            T.clear(out)
            T.copy(Q[query, head * dim], q)
            if prescale_q:
                T.sync_threads()
                for i, d in T.Parallel(bm, dim):
                    q[i, d] = T.cast(T.cast(q[i, d], T.float32) * scale, T.float16)
                T.sync_threads()
            full_blocks = (end - base) // bn
            total_blocks = T.ceildiv(end - base, bn)
            for kb in T.Pipelined(full_blocks, num_stages=1):
                T.copy(K[base + kb * bn, head * dim], k)
                T.copy(V[base + kb * bn, head * dim], v)
                T.clear(score_acc)
                T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(bm):
                    previous[i] = maximum[i]
                for i, j in T.Parallel(bm, bn):
                    score[i, j] = (
                        T.cast(score_acc[i, j], T.float32)
                        if prescale_q
                        else T.cast(score_acc[i, j], T.float32) * scale
                    )
                T.reduce_max(score, maximum, dim=1, clear=False)
                for i, j in T.Parallel(bm, bn):
                    e = T.exp2(score[i, j] - maximum[i])
                    score[i, j] = e
                    p[i, j] = T.cast(e, T.float16)
                T.reduce_sum(score, rowsum, dim=1)
                for i in T.Parallel(bm):
                    correction[i] = T.exp2(previous[i] - maximum[i])
                    denom[i] = denom[i] * correction[i] + rowsum[i]
                if fp16_acc:
                    for i in T.Parallel(bm):
                        corr_h[i] = T.cast(correction[i], T.float16)
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * corr_h[i]
                else:
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * correction[i]
                T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
            for kb in T.serial(full_blocks, total_blocks):
                T.copy(K[base + kb * bn, head * dim], k)
                T.copy(V[base + kb * bn, head * dim], v)
                T.clear(score_acc)
                T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(bm):
                    previous[i] = maximum[i]
                for i, j in T.Parallel(bm, bn):
                    score[i, j] = T.if_then_else(
                        base + kb * bn + j < end,
                        T.cast(score_acc[i, j], T.float32)
                        if prescale_q
                        else T.cast(score_acc[i, j], T.float32) * scale,
                        -1e30,
                    )
                T.reduce_max(score, maximum, dim=1, clear=False)
                for i, j in T.Parallel(bm, bn):
                    e = T.if_then_else(
                        base + kb * bn + j < end, T.exp2(score[i, j] - maximum[i]), 0.0
                    )
                    score[i, j] = e
                    p[i, j] = T.cast(e, T.float16)
                T.reduce_sum(score, rowsum, dim=1)
                for i in T.Parallel(bm):
                    correction[i] = T.exp2(previous[i] - maximum[i])
                    denom[i] = denom[i] * correction[i] + rowsum[i]
                if fp16_acc:
                    for i in T.Parallel(bm):
                        corr_h[i] = T.cast(correction[i], T.float16)
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * corr_h[i]
                else:
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * correction[i]
                T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(bm, dim):
                if query + i < rows:
                    Y[query + i, head * dim + d] = T.if_then_else(
                        query + i < end,
                        T.cast(T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16),
                        0.0,
                    )

    return kernel


@orin_jit
def vision_qkv_rope_gemm(
    M: int,
    hidden: int = 1024,
    heads: int = 16,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 128,
    stages: int = 2,
    group_m: int = 8,
    threads: int = 128,
):
    """Fused Vision QKV W8A8 swizzled GEMM + bias + 2D RoPE + direct split into Q/K/V."""
    from kernels.cuda.model.integer_core import rescale

    dim = hidden // heads
    half = dim // 2
    n_total = 3 * hidden
    if (
        hidden != 1024
        or heads != 16
        or dim != 64
        or block_n != 128
        or block_m not in (64, 128)
        or block_k != 128
        or threads != 128
    ):
        raise ValueError("Invalid fused Vision QKV+RoPE GEMM geometry")
    m_sym = row_count(M, True)
    tiles_m = T.ceildiv(m_sym, block_m)
    tiles_n = n_total // block_n  # 24: 0..7 -> Q, 8..15 -> K, 16..23 -> V

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, hidden), T.int8),
        Weight: T.Tensor((n_total, hidden), T.int8),
        WeightScale: T.Tensor((n_total,), T.float16),
        TokenScale: T.Tensor((m_sym,), T.float16),
        Bias: T.Tensor((n_total,), T.float16),
        Ranges: T.Tensor((m_sym, 2), T.int32),
        CosSin: T.Tensor((m_sym, dim), T.float32),
        Q: T.Tensor((m_sym, hidden), T.float16),
        K: T.Tensor((m_sym, hidden), T.float16),
        V: T.Tensor((m_sym, hidden), T.float16),
    ):
        with T.Kernel(tiles_n, tiles_m, threads=threads) as (bx, by):
            if group_m > 1:
                T.use_swizzle(panel_size=group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            T.clear(acc)
            for kg in T.Pipelined(hidden // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(Weight[bx * block_n, kg * block_k], w)
                T.gemm(a, w, acc, transpose_B=True)
            ws = T.alloc_fragment((block_n,), T.float32)
            bs = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WeightScale[bx * block_n + j], T.float32)
                bs[j] = T.cast(Bias[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(TokenScale[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            out_s = T.alloc_shared((block_m, block_n + 8), T.float16)
            for i, j in T.Parallel(block_m, block_n):
                prod = rescale(acc[i, j], ws[j], ts[i])
                out_s[i, j] = T.cast(prod + bs[j], T.float16)
            T.sync_threads()
            if bx < 16:
                for i, jh in T.Parallel(block_m, 64):
                    row = by * block_m + i
                    h_loc = jh // half
                    d = jh % half
                    c0 = h_loc * dim + d
                    c1 = c0 + half
                    safe_row = T.min(row, m_sym - 1)
                    active = row < m_sym and row < Ranges[safe_row, 1]
                    x0 = T.cast(out_s[i, c0], T.float32)
                    x1 = T.cast(out_s[i, c1], T.float32)
                    c = CosSin[safe_row, d]
                    s = CosSin[safe_row, half + d]
                    r0 = T.if_then_else(active, x0 * c - x1 * s, 0.0)
                    r1 = T.if_then_else(active, x1 * c + x0 * s, 0.0)
                    out_s[i, c0] = T.cast(r0, T.float16)
                    out_s[i, c1] = T.cast(r1, T.float16)
                T.sync_threads()
                if bx < 8:
                    T.copy(out_s[:, :block_n], Q[by * block_m, bx * block_n])
                else:
                    T.copy(out_s[:, :block_n], K[by * block_m, (bx - 8) * block_n])
            else:
                for i, j in T.Parallel(block_m, block_n):
                    row = by * block_m + i
                    safe_row = T.min(row, m_sym - 1)
                    active = row < m_sym and row < Ranges[safe_row, 1]
                    out_s[i, j] = T.if_then_else(active, out_s[i, j], T.float16(0.0))
                T.sync_threads()
                T.copy(out_s[:, :block_n], V[by * block_m, (bx - 16) * block_n])

    return main


@orin_jit
def prepare_decision_packed_bf16(capacity: int, hidden: int):
    """Zero BF16 (u16) residual stream and reset Step=0 for packed embedding passes."""
    if capacity <= 0 or hidden <= 0:
        raise ValueError("Invalid packed BF16 preparation geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        Step: T.Tensor((1,), T.int32),
        Residual: T.Tensor((m, hidden), T.uint16),
    ):
        with T.Kernel(m, threads=256) as row:
            for col in T.Parallel(hidden):
                Residual[row, col] = T.uint16(0)
            if row == 0 and T.get_thread_binding() == 0:
                Step[0] = 0

    return main


@orin_jit
def residual_norm_rotate_a8_bf16(
    capacity: int,
    hidden: int = 2048,
    *,
    write_norm: bool = True,
    zero_centered: bool = True,
    epsilon: float = 1e-6,
    threads: int = 256,
):
    """BF16-residual register-FHT128 residual RMSNorm + signed rotation + row A8."""
    warps = threads // 32
    if capacity <= 0 or hidden <= 0 or threads not in (128, 256) or hidden % (warps * 128) != 0:
        raise ValueError("Invalid BF16 residual_norm_rotate_a8 geometry")
    blocks_per_warp = (hidden // 128) // warps
    local_elems = blocks_per_warp * 4
    inv_hidden = 1.0 / hidden
    m = row_count(capacity, True)

    @T.macro
    def _body(X, R, W, Y, RO, Signs, Q, S):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(COMBINED_BF16_ROTATE_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_buf = T.alloc_shared((warps,), T.float32)
            row_acc = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            sq = T.alloc_local((1,), T.float32)
            sq[0] = 0.0
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    r_val = T.call_pure_extern("float32", "orinfer_bf16_to_f32", R[row, col])
                    v = T.cast(X[row, col], T.float32) + r_val
                    RO[row, col] = T.call_pure_extern("uint16", "orinfer_f32_to_bf16", v)
                    vals[bw * 4 + r] = v
                    sq[0] += v * v
            wsum = T.call_pure_extern("float32", "orinfer_warp_sum_f32", sq[0])
            if lane == 0:
                warp_buf[warp] = wsum
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] += warp_buf[w_idx]
            rstd = T.rsqrt(row_acc[0] * inv_hidden + epsilon)
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    w_val = T.cast(W[col], T.float32) + (1.0 if zero_centered else 0.0)
                    nv_f16 = T.cast((vals[bw * 4 + r] * rstd) * w_val, T.float16)
                    if write_norm:
                        Y[row, col] = nv_f16
                    vals[bw * 4 + r] = T.cast(nv_f16, T.float32) * T.cast(Signs[col], T.float32)
            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(vals[0], "rw", local_elems),
                    local_elems,
                )
            )
            for i in T.unroll(local_elems):
                vals[i] = T.cast(T.cast(vals[i] * 0.08838834764831845, T.float16), T.float32)
            wmax = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(vals[0], "r", local_elems),
                local_elems,
            )
            T.sync_threads()
            if lane == 0:
                warp_buf[warp] = wmax
            T.sync_threads()
            row_acc[0] = warp_buf[0]
            for w_idx in T.unroll(1, warps):
                row_acc[0] = T.max(row_acc[0], warp_buf[w_idx])
            scale[0] = _rotation_scale(row_acc[0])
            if tid == 0:
                S[row] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = T.cast(_rotation_code(vals[bw * 4 + r], scale[0], inv[0]), T.int8)

    if write_norm:

        @T.prim_func
        def main_norm(
            X: T.Tensor((m, hidden), T.float16),
            R: T.Tensor((m, hidden), T.uint16),
            W: T.Tensor((hidden,), T.float16),
            Y: T.Tensor((m, hidden), T.float16),
            RO: T.Tensor((m, hidden), T.uint16),
            Signs: T.Tensor((hidden,), T.int8),
            Q: T.Tensor((m, hidden), T.int8),
            S: T.Tensor((m,), T.float16),
        ):
            _body(X, R, W, Y, RO, Signs, Q, S)

        return main_norm

    @T.prim_func
    def main_nonorm(
        X: T.Tensor((m, hidden), T.float16),
        R: T.Tensor((m, hidden), T.uint16),
        W: T.Tensor((hidden,), T.float16),
        RO: T.Tensor((m, hidden), T.uint16),
        Signs: T.Tensor((hidden,), T.int8),
        Q: T.Tensor((m, hidden), T.int8),
        S: T.Tensor((m,), T.float16),
    ):
        _body(X, R, W, X, RO, Signs, Q, S)

    return main_nonorm


@orin_jit
def last_norm_l2_bf16_packed(
    capacity: int,
    hidden: int = 2048,
    max_sequences: int = 128,
    epsilon: float = 1e-6,
    threads: int = 256,
    zero_centered: bool = True,
):
    """Gather each packed sequence's final token (BF16 residual), RMSNorm in FP32, L2-normalize."""
    if (
        capacity <= 0
        or hidden <= 0
        or not 1 <= max_sequences <= 128
        or epsilon <= 0
        or threads not in (128, 256, 512)
    ):
        raise ValueError("Invalid packed BF16 last_norm_l2 geometry")
    columns = ((hidden + threads - 1) // threads) * threads

    @T.prim_func
    def kernel(
        X: T.Tensor((capacity, hidden), T.float16),
        R: T.Tensor((capacity, hidden), T.uint16),
        Segments: T.Tensor((max_sequences, 2), T.int32),
        Count: T.Tensor((1,), T.int32),
        W: T.Tensor((hidden,), T.float16),
        Y: T.Tensor((max_sequences, hidden), T.float32),
    ):
        with T.Kernel(max_sequences, threads=threads) as seq:
            T.import_source(BF16_HELPER_SOURCE)
            if seq < Count[0]:
                value = T.alloc_fragment((columns,), T.float32)
                square = T.alloc_fragment((columns,), T.float32)
                normed = T.alloc_fragment((columns,), T.float32)
                norm_sq = T.alloc_fragment((columns,), T.float32)
                total = T.alloc_fragment((1,), T.float32)
                l2_total = T.alloc_fragment((1,), T.float32)
                row = Segments[seq, 1] - 1
                for j in T.Parallel(columns):
                    value[j] = 0.0
                    if j < hidden:
                        r_val = T.call_pure_extern("float32", "orinfer_bf16_to_f32", R[row, j])
                        value[j] = T.cast(X[row, j], T.float32) + r_val
                    square[j] = value[j] * value[j]
                T.reduce_sum(square, total, dim=0)
                rstd = T.rsqrt(total[0] / hidden + epsilon)
                for j in T.Parallel(columns):
                    normed[j] = 0.0
                    if j < hidden:
                        normed[j] = (value[j] * rstd) * (
                            T.cast(W[j], T.float32) + (1.0 if zero_centered else 0.0)
                        )
                    norm_sq[j] = normed[j] * normed[j]
                T.reduce_sum(norm_sq, l2_total, dim=0)
                inv_l2 = T.rsqrt(T.max(l2_total[0], 1e-24))
                for j in T.Parallel(columns):
                    if j < hidden:
                        Y[seq, j] = normed[j] * inv_l2

    return kernel


@orin_jit
def gdn_chunk_prepare_fast(capacity: int, HK: int = 16, HV: int = 16, C: int = 32):
    """Coalesced 128-bit T.copy WY chunk preparation (Q/K/V/W/U/D) with fast __expf."""
    if not 1 <= capacity <= 32768 or HK != HV or HK <= 0 or C != 32:
        raise ValueError("Fast GDN prepare requires HK == HV and C == 32")
    m = row_count(capacity, True)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        Ranges: T.Tensor((m, 2), T.int32),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
    ):
        with T.Kernel(nc, HV, threads=128) as (chunk, h):
            start = chunk * C
            seg_end = Ranges[start, 1]
            qs = T.alloc_shared((C, 128), T.float16)
            ks = T.alloc_shared((C, 128), T.float16)
            vs = T.alloc_shared((C, 128), T.float16)
            gates = T.alloc_fragment((C,), T.float32)
            g = T.alloc_shared((C,), T.float32)
            eg0 = T.alloc_shared((C,), T.float32)
            b = T.alloc_shared((C,), T.float32)
            dot = T.alloc_fragment((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            ih = T.alloc_shared((C, C), T.float16)
            ds = T.alloc_shared((C, C), T.float16)
            wy_w = T.alloc_fragment((C, 128), T.float32)
            wy_u = T.alloc_fragment((C, 128), T.float32)
            T.copy(Q[h, start, 0], qs)
            T.copy(K[h, start, 0], ks)
            T.copy(V[h, start, 0], vs)
            for i in T.Parallel(C):
                gates[i] = T.if_then_else(start + i < seg_end, G[start + i, h], T.float32(0))
                b[i] = T.if_then_else(start + i < seg_end, Beta[start + i, h], T.float32(0))
            T.cumsum(gates, dim=0)
            for i in T.Parallel(C):
                g[i] = gates[i]
            T.sync_threads()
            for i in T.Parallel(C):
                e0 = T.call_pure_extern("float32", "__expf", g[i])
                e1 = T.call_pure_extern("float32", "__expf", g[C - 1] - g[i])
                eg0[i] = e0
                GP[h, chunk, i, 0] = e0
                GP[h, chunk, i, 1] = e1
            T.clear(dot)
            T.gemm(qs, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                ds[i, j] = T.if_then_else(
                    j <= i,
                    dot[i, j]
                    * T.call_pure_extern("float32", "__expf", g[i] - g[j])
                    * T.float32(128**-0.5),
                    T.float32(0),
                )
            T.sync_threads()
            T.copy(ds, D[h, chunk, :, :])
            T.clear(dot)
            T.gemm(ks, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                lower[i, j] = T.if_then_else(
                    i > j,
                    b[i] * dot[i, j] * T.call_pure_extern("float32", "__expf", g[i] - g[j]),
                    T.float32(0),
                )
            T.sync_threads()
            column = T.get_thread_binding() % C
            solved = T.alloc_local((C,), T.float32)
            T.clear(solved)
            scalar = T.alloc_local((1,), T.float32)
            if T.get_thread_binding() < C:
                for i in T.unroll(C):
                    scalar[0] = T.if_then_else(i == column, T.float32(1), T.float32(0))
                    for k in T.unroll(i):
                        scalar[0] -= lower[i, k] * solved[k]
                    solved[i] = scalar[0]
                for i in T.unroll(C):
                    ih[i, column] = solved[i]
            for i, j in T.Parallel(C, 128):
                ks[i, j] = T.cast(b[i] * T.cast(ks[i, j], T.float32) * eg0[i], T.float16)
                vs[i, j] = T.cast(b[i] * T.cast(vs[i, j], T.float32), T.float16)
            T.sync_threads()
            T.clear(wy_w)
            T.clear(wy_u)
            T.gemm(ih, ks, wy_w)
            T.gemm(ih, vs, wy_u)
            T.sync_threads()
            for i, j in T.Parallel(C, 128):
                qs[i, j] = T.cast(wy_w[i, j], T.float16)
                ks[i, j] = T.cast(wy_u[i, j], T.float16)
            T.sync_threads()
            T.copy(qs, W[h, chunk, :, :])
            T.copy(ks, U[h, chunk, :, :])

    return main


@orin_jit
def gdn_chunk_recurrent_inplace(
    capacity: int,
    HK: int = 16,
    HV: int = 16,
    C: int = 32,
    BV: int = 64,
):
    """Coalesced 128-bit T.copy in-place BV=64 chunkwise GDN recurrence (zero update fragment)."""
    if not 1 <= capacity <= 32768 or HK != HV or HK <= 0 or C != 32 or BV not in (32, 64):
        raise ValueError("Invalid in-place GDN recurrent geometry")
    m = row_count(capacity, True)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
        Ranges: T.Tensor((m, 2), T.int32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        with T.Kernel(128 // BV, HV, threads=128) as (bv, h):
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            w_s = T.alloc_shared((C, 128), T.float16)
            q_s = T.alloc_shared((C, 128), T.float16)
            k_s = T.alloc_shared((C, 128), T.float16)
            u_s = T.alloc_shared((C, BV), T.float16)
            ds = T.alloc_shared((C, BV), T.float16)
            d = T.alloc_shared((C, C), T.float16)
            delta = T.alloc_fragment((C, BV), T.float32)
            out = T.alloc_fragment((C, BV), T.float32)
            g = T.alloc_shared((C, 2), T.float32)
            T.clear(state)
            for chunk in T.serial(nc):
                if Ranges[chunk * C, 0] == chunk * C:
                    T.clear(state)
                for i, j in T.Parallel(128, BV):
                    sh[i, j] = state[i, j]
                T.copy(W[h, chunk, :, :], w_s)
                T.copy(U[h, chunk, :, bv * BV : (bv + 1) * BV], u_s)
                T.copy(D[h, chunk, :, :], d)
                T.copy(GP[h, chunk, :, :], g)
                T.copy(Q[h, chunk * C, 0], q_s)
                T.copy(K[h, chunk * C, 0], k_s)
                T.clear(delta)
                T.gemm(w_s, sh, delta)
                for i, j in T.Parallel(C, BV):
                    ds[i, j] = T.cast(u_s[i, j], T.float32) - delta[i, j]
                for i, j in T.Parallel(C, 128):
                    q_s[i, j] = T.cast(
                        T.cast(q_s[i, j], T.float32) * g[i, 0] * T.float32(128**-0.5), T.float16
                    )
                    k_s[i, j] = T.cast(T.cast(k_s[i, j], T.float32) * g[i, 1], T.float16)
                T.sync_threads()
                T.clear(out)
                T.gemm(q_s, sh, out)
                T.gemm(d, ds, out)
                for i, j in T.Parallel(C, BV):
                    u_s[i, j] = T.cast(out[i, j], T.float16)
                T.sync_threads()
                T.copy(u_s, Out[chunk * C, h * 128 + bv * BV])
                decay = g[C - 1, 0]
                for i, j in T.Parallel(128, BV):
                    state[i, j] = state[i, j] * decay
                T.gemm(k_s, ds, state, transpose_A=True)

    return main


@orin_jit
def gdn_conv_prep_fast(key_heads: int = 16, value_heads: int = 16, tile_tokens: int = 16):
    """Hoisted-Ranges + fast exp2 width-4 causal conv1d + SiLU + Q/K L2 norm."""
    import tilelang
    from kernels.cuda.operators.op08_gdn_conv_prep import VECTOR_LOAD_SOURCE

    if min(key_heads, value_heads) <= 0 or value_heads % key_heads or tile_tokens not in (8, 16):
        raise ValueError("Invalid fast GDN conv geometry")
    dim = 128
    channels = (2 * key_heads + value_heads) * dim
    rows = T.dynamic("rows")
    threads = min(128, tile_tokens * 16)
    lanes_per_token = dim // 8
    token_slots = tile_tokens // (threads // lanes_per_token)
    weight_coordinates = 2
    weight_vector_elements = 8
    neg_log2e = -1.4426950408889634

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), T.float16),
        W: T.Tensor((channels, 4), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Q: T.Tensor((key_heads, rows, dim), T.float16),
        K: T.Tensor((key_heads, rows, dim), T.float16),
        V: T.Tensor((value_heads, rows, dim), T.float16),
    ):
        with T.Kernel(
            T.ceildiv(rows, tile_tokens),
            2 * key_heads + value_heads,
            threads=threads,
        ) as (bt, head):
            T.import_source(VECTOR_LOAD_SOURCE)
            input_words = T.alloc_local((token_slots, 8), T.float16)
            weight_words = T.alloc_local((8, 4), T.float16)
            tid = T.get_thread_binding()
            t_in_blk = tid // lanes_per_token
            d_lane = tid % lanes_per_token
            for vector in T.unroll(8 // weight_coordinates):
                T.evaluate(
                    T.call_extern(
                        "void",
                        "orinfer_conv_load128",
                        T.access_ptr(
                            W[head * dim + d_lane * 8 + vector * weight_coordinates, 0],
                            "r",
                            weight_vector_elements,
                        ),
                        T.access_ptr(
                            weight_words[vector * weight_coordinates, 0],
                            "w",
                            weight_vector_elements,
                        ),
                    )
                )
            r_rel = T.alloc_local((token_slots,), T.int32)
            r_valid = T.alloc_local((token_slots,), T.int32)
            for i in T.unroll(token_slots):
                ti_g = bt * tile_tokens + i * (threads // lanes_per_token) + t_in_blk
                if ti_g < rows:
                    ss = Ranges[ti_g, 0]
                    se = Ranges[ti_g, 1]
                    r_rel[i] = ti_g - ss
                    r_valid[i] = T.if_then_else(ti_g < se, 1, 0)
                else:
                    r_rel[i] = -4
                    r_valid[i] = 0
            acc = T.alloc_fragment((tile_tokens, dim), T.float32)
            activated = T.alloc_fragment((tile_tokens, dim), T.float16)
            value = T.alloc_fragment((tile_tokens, dim), T.float32)
            square = T.alloc_fragment((tile_tokens, dim), T.float32)
            total = T.alloc_fragment((tile_tokens,), T.float32)
            normalized = T.alloc_fragment((tile_tokens, dim), T.float16)
            layout = tilelang.Fragment(
                (tile_tokens, dim),
                forward_thread_fn=lambda t_i, d_i: (t_i % (threads // 16)) * 16 + d_i // 8,
                forward_index_fn=lambda t_i, d_i: (t_i // (threads // 16)) * 8 + d_i % 8,
            )
            T.annotate_layout(
                {acc: layout, activated: layout, value: layout, square: layout, normalized: layout}
            )
            T.clear(acc)
            col = head * dim + d_lane * 8
            for tap in T.unroll(4):
                for i in T.unroll(token_slots):
                    ti_g = bt * tile_tokens + i * (threads // lanes_per_token) + t_in_blk
                    if r_valid[i] == 1 and r_rel[i] + tap >= 3:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "orinfer_conv_load128",
                                T.access_ptr(X[ti_g + tap - 3, col], "r", 8),
                                T.access_ptr(input_words[i, 0], "w", 8),
                            )
                        )
                        for j in T.unroll(8):
                            ti_l = i * (threads // lanes_per_token) + t_in_blk
                            d = d_lane * 8 + j
                            prod = T.cast(
                                T.cast(input_words[i, j], T.float32)
                                * T.cast(weight_words[j, tap], T.float32),
                                T.float16,
                            )
                            acc[ti_l, d] += T.cast(prod, T.float32)
            for ti, d in T.Parallel(tile_tokens, dim):
                activated[ti, d] = T.cast(
                    acc[ti, d] / (1.0 + T.exp2(neg_log2e * acc[ti, d])), T.float16
                )
                value[ti, d] = T.cast(activated[ti, d], T.float32)
                square[ti, d] = value[ti, d] * value[ti, d]
            if head < 2 * key_heads:
                T.reduce_sum(square, total, dim=1)
                for ti, d in T.Parallel(tile_tokens, dim):
                    normalized[ti, d] = value[ti, d] * T.rsqrt(total[ti] + 1e-6)
                    if bt * tile_tokens + ti < rows:
                        if head < key_heads:
                            Q[head, bt * tile_tokens + ti, d] = normalized[ti, d]
                        else:
                            K[head - key_heads, bt * tile_tokens + ti, d] = normalized[ti, d]
            else:
                for ti, d in T.Parallel(tile_tokens, dim):
                    if bt * tile_tokens + ti < rows:
                        V[head - 2 * key_heads, bt * tile_tokens + ti, d] = activated[ti, d]

    return kernel


@orin_jit
def full_attention_packed_fast(
    qh: int = 8,
    kvh: int = 2,
    dim: int = 256,
    bm: int = 64,
    bn: int = 32,
    threads: int = 128,
    fp16_acc: bool = True,
):
    """Causal segmented FlashAttention-2 for D=256 text full-attention with FP16 accumulation."""
    if qh <= 0 or kvh <= 0 or qh % kvh != 0 or dim != 256 or bm not in (64, 128) or bn != 32:
        raise ValueError("Invalid fast text full-attention geometry")
    group = qh // kvh
    scale = math.sqrt(1.0 / dim) * 1.4426950408889634
    rows = T.dynamic("rows")
    acc_dt = T.float16 if fp16_acc else T.float32

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, qh * dim), T.float16),
        K: T.Tensor((rows, kvh * dim), T.float16),
        V: T.Tensor((rows, kvh * dim), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Y: T.Tensor((rows, qh * dim), T.float16),
    ):
        with T.Kernel(T.ceildiv(rows, bm), qh, threads=threads) as (qb, head):
            query = qb * bm
            kv_head = head // group
            last_q = T.min(query + bm - 1, rows - 1)
            seg_start = Ranges[query, 0]
            seg_end = Ranges[query, 1]
            same_seg = (seg_start == Ranges[last_q, 0]) and (seg_end == Ranges[last_q, 1])
            q = T.alloc_shared((bm, dim), T.float16)
            k = T.alloc_shared((bn, dim), T.float16)
            v = T.alloc_shared((bn, dim), T.float16)
            score_acc = T.alloc_fragment((bm, bn), acc_dt)
            score = T.alloc_fragment((bm, bn), T.float32)
            p = T.alloc_fragment((bm, bn), T.float16)
            out = T.alloc_fragment((bm, dim), acc_dt)
            maximum = T.alloc_fragment((bm,), T.float32)
            previous = T.alloc_fragment((bm,), T.float32)
            denom = T.alloc_fragment((bm,), T.float32)
            correction = T.alloc_fragment((bm,), T.float32)
            rowsum = T.alloc_fragment((bm,), T.float32)
            T.fill(maximum, -1e30)
            T.clear(denom)
            T.clear(out)
            T.copy(Q[query, head * dim], q)
            if same_seg:
                valid_q_end = T.min(query + bm, seg_end)
                full_blocks = T.max(query - seg_start, 0) // bn
                total_blocks = T.ceildiv(T.max(valid_q_end - seg_start, 0), bn)
                corr_h = T.alloc_fragment((bm,), T.float16)
                for kb in T.Pipelined(full_blocks, num_stages=1):
                    kbase = seg_start + kb * bn
                    T.copy(K[kbase, kv_head * dim], k)
                    T.copy(V[kbase, kv_head * dim], v)
                    T.clear(score_acc)
                    T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        score[i, j] = T.cast(score_acc[i, j], T.float32) * scale
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        e = T.exp2(score[i, j] - maximum[i])
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                    if fp16_acc:
                        for i in T.Parallel(bm):
                            corr_h[i] = T.cast(correction[i], T.float16)
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * corr_h[i]
                    else:
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * correction[i]
                    T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
                for kb in T.serial(full_blocks, total_blocks):
                    kbase = seg_start + kb * bn
                    T.copy(K[kbase, kv_head * dim], k)
                    T.copy(V[kbase, kv_head * dim], v)
                    T.clear(score_acc)
                    T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        kpos = kbase + j
                        qpos = query + i
                        ok = kpos <= qpos and kpos < seg_end
                        score[i, j] = T.if_then_else(
                            ok, T.cast(score_acc[i, j], T.float32) * scale, -1e30
                        )
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        kpos = kbase + j
                        qpos = query + i
                        ok = kpos <= qpos and kpos < seg_end
                        e = T.if_then_else(ok, T.exp2(score[i, j] - maximum[i]), 0.0)
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                    if fp16_acc:
                        for i in T.Parallel(bm):
                            corr_h[i] = T.cast(correction[i], T.float16)
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * corr_h[i]
                    else:
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * correction[i]
                    T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(bm, dim):
                    if query + i < rows:
                        Y[query + i, head * dim + d] = T.if_then_else(
                            query + i < seg_end,
                            T.cast(
                                T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16
                            ),
                            0.0,
                        )
            else:
                min_start = seg_start
                max_end = T.min(query + bm, rows)
                total_blocks = T.ceildiv(T.max(max_end - min_start, 0), bn)
                q_s = T.alloc_shared((bm,), T.int32)
                q_e = T.alloc_shared((bm,), T.int32)
                corr_h = T.alloc_fragment((bm,), T.float16)
                for i in T.Parallel(bm):
                    r = T.min(query + i, rows - 1)
                    q_s[i] = Ranges[r, 0]
                    q_e[i] = Ranges[r, 1]
                T.sync_threads()
                for kb in T.serial(total_blocks):
                    kbase = min_start + kb * bn
                    T.copy(K[kbase, kv_head * dim], k)
                    T.copy(V[kbase, kv_head * dim], v)
                    T.clear(score_acc)
                    T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        kpos = kbase + j
                        qpos = query + i
                        ok = (
                            qpos < rows
                            and qpos < q_e[i]
                            and kpos >= q_s[i]
                            and kpos <= qpos
                            and kpos < q_e[i]
                        )
                        score[i, j] = T.if_then_else(
                            ok, T.cast(score_acc[i, j], T.float32) * scale, -1e30
                        )
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        kpos = kbase + j
                        qpos = query + i
                        ok = (
                            qpos < rows
                            and qpos < q_e[i]
                            and kpos >= q_s[i]
                            and kpos <= qpos
                            and kpos < q_e[i]
                        )
                        e = T.if_then_else(ok, T.exp2(score[i, j] - maximum[i]), 0.0)
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                    if fp16_acc:
                        for i in T.Parallel(bm):
                            corr_h[i] = T.cast(correction[i], T.float16)
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * corr_h[i]
                    else:
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * correction[i]
                    T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(bm, dim):
                    if query + i < rows:
                        Y[query + i, head * dim + d] = T.if_then_else(
                            query + i < q_e[i],
                            T.cast(
                                T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16
                            ),
                            0.0,
                        )

    return kernel


SILU_EXPF_SOURCE = """
__device__ __forceinline__ float orinfer_silu_expf(float x) {
    return x / (1.0f + __expf(-x));
}
"""

E8P_U64_SWIGLU_SOURCE = (
    SILU_EXPF_SOURCE
    + """
__device__ __forceinline__ unsigned e8p_q4_flags(unsigned code) {
    unsigned parity = __popc(code) & 1u;
    unsigned signs = code ^ parity;
    unsigned lo = ((signs & 0x11u) << 2u) | ((signs & 0x22u) << 9u);
    unsigned hi = (((signs >> 2u) & 0x11u) << 2u) | (((signs >> 2u) & 0x22u) << 9u);
    return (parity * 0x0a0a0a0au) | lo | (hi << 16u);
}
__device__ __forceinline__ unsigned long long e8p_q4_decode_pair_smem(
    unsigned b0, unsigned b1, unsigned f0, unsigned f1
) {
    unsigned sel0 = b0 ^ (f0 & 0x44444444u);
    unsigned sel1 = b1 ^ (f1 & 0x44444444u);
    unsigned sh0 = f0 & 0x08080808u;
    unsigned sh1 = f1 & 0x02020202u;
    unsigned cp = 0x749c8c7cu - sh0;
    unsigned cn = 0x744c5c6cu - sh0;
    unsigned fp = 0x111b1713u - sh1;
    unsigned fn = 0x11070b0fu - sh1;
    unsigned c0, d0, c1, d1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c0) : "r"(cp), "r"(cn), "r"(sel0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d0) : "r"(fp), "r"(fn), "r"(sel1));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c1) : "r"(cp), "r"(cn), "r"(sel0 >> 16u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d1) : "r"(fp), "r"(fn), "r"(sel1 >> 16u));
    unsigned lo = (c0 + d0) ^ 0x80808080u;
    unsigned hi = (c1 + d1) ^ 0x80808080u;
    return (static_cast<unsigned long long>(hi) << 32) | static_cast<unsigned long long>(lo);
}
"""
)


@orin_jit
def int8_projection_swiz_swiglu(
    M: int,
    F: int,
    K: int,
    *,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 128,
    stages: int = 2,
    group_m: int = 8,
    threads: int = 128,
):
    """Interleaved-32 [32 gate, 32 up] INT8 swizzled GEMM with fused SwiGLU epilogue."""
    from kernels.cuda.model.integer_core import rescale

    if block_n not in (64, 128) or F % 32 != 0 or K % block_k != 0 or threads != 128:
        raise ValueError("Invalid int8_projection_swiz_swiglu geometry")
    m = row_count(M, True)
    tiles_m = T.ceildiv(m, block_m)
    out_bn = block_n // 2
    tiles_n = F // out_bn

    @T.prim_func
    def main(
        A: T.Tensor((m, K), T.int8),
        Weight: T.Tensor((2 * F, K), T.int8),
        WeightScale: T.Tensor((2 * F,), T.float16),
        TokenScale: T.Tensor((m,), T.float16),
        Output: T.Tensor((m, F), T.float16),
    ):
        with T.Kernel(tiles_n, tiles_m, threads=threads) as (bx, by):
            T.import_source(EX2_ACTIVATION_SOURCE)
            if group_m > 1:
                T.use_swizzle(panel_size=group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(Weight[bx * block_n, kg * block_k], w)
                T.gemm(a, w, acc, transpose_B=True)
            ws = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WeightScale[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m,
                    T.cast(TokenScale[T.min(by * block_m + i, m - 1)], T.float32),
                    0.0,
                )
            tmp_s = T.alloc_shared((block_m, block_n + 8), T.float16)
            for i, j in T.Parallel(block_m, block_n):
                tmp_s[i, j] = T.cast(rescale(acc[i, j], ws[j], ts[i]), T.float16)
            T.sync_threads()
            out_s = T.alloc_shared((block_m, out_bn + 8), T.float16)
            for i, j in T.Parallel(block_m, out_bn):
                g_col = (j // 32) * 64 + (j % 32)
                g = T.cast(tmp_s[i, g_col], T.float32)
                u = T.cast(tmp_s[i, g_col + 32], T.float32)
                out_s[i, j] = T.cast(
                    T.call_pure_extern("float32", "orinfer_silu_ex2", g) * u, T.float16
                )
            T.sync_threads()
            T.copy(out_s[:, :out_bn], Output[by * block_m, bx * out_bn])

    return main


@orin_jit
def e8p_q4_swiglu_fast(
    M: int,
    F: int,
    K: int,
    *,
    block_m: int = 256,
    block_n: int = 64,
    block_k: int = 128,
    stages: int = 1,
    group_m: int = 8,
):
    """Interleaved-32 [32 gate, 32 up] E8P-Q4 pair-decode GEMM with fused SwiGLU epilogue."""
    from kernels.cuda.model.integer_core import rescale

    if block_n not in (64, 128) or block_k != 128 or F % 32 != 0 or K % 128 != 0:
        raise ValueError("Invalid e8p_q4_swiglu_fast geometry")
    m = row_count(M, True)
    tiles_m = T.ceildiv(m, block_m)
    out_bn = block_n // 2
    tiles_n = F // out_bn

    @T.prim_func
    def main(
        A: T.Tensor((m, K), T.int8),
        W: T.Tensor((K // 128, 2 * F, 16), T.uint32),
        Book: T.Tensor((256, 1), T.uint32),
        S: T.Tensor((2 * F,), T.float16),
        AS: T.Tensor((m,), T.float16),
        Out: T.Tensor((m, F), T.float16),
    ):
        with T.Kernel(tiles_n, tiles_m, threads=128) as (bx, by):
            T.import_source(E8P_U64_SWIGLU_SOURCE + "\n" + EX2_ACTIVATION_SOURCE)
            if group_m > 1:
                T.use_swizzle(panel_size=group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            encoded = T.alloc_shared((block_n, 16), T.uint32)
            book = T.alloc_shared((512, 1), T.uint32)
            for i in T.Parallel(256):
                book[i, 0] = Book[i, 0]
                book[i + 256, 0] = T.call_pure_extern("uint32", "e8p_q4_flags", T.cast(i, T.uint32))
            acc = T.alloc_fragment((block_n, block_m), T.int32)
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(W[kg, bx * block_n : bx * block_n + block_n, 0:16], encoded)
                dec = T.alloc_fragment((block_n, 16), T.uint64)
                for j, v in T.Parallel(block_n, 16):
                    code = encoded[j, v]
                    dec[j, v] = T.call_pure_extern(
                        "uint64",
                        "e8p_q4_decode_pair_smem",
                        book[(code >> 8) & 255, 0],
                        book[code >> 24, 0],
                        book[256 + (code & 255), 0],
                        book[256 + ((code >> 16) & 255), 0],
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast(
                        (dec[j, k // 8] >> T.cast((k % 8) * 8, T.uint64)) & T.uint64(255), T.int8
                    )
                T.gemm(w, a, acc, transpose_B=True)
            ws = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(S[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m,
                    T.cast(AS[T.min(by * block_m + i, m - 1)], T.float32),
                    0.0,
                )
            tmp_s = T.alloc_shared((block_m, block_n + 8), T.float16)
            for i, j in T.Parallel(block_m, block_n):
                tmp_s[i, j] = T.cast(rescale(acc[j, i], ws[j], ts[i]), T.float16)
            T.sync_threads()
            out_s = T.alloc_shared((block_m, out_bn), T.float16)
            for i, j in T.Parallel(block_m, out_bn):
                g_col = (j // 32) * 64 + (j % 32)
                g = T.cast(tmp_s[i, g_col], T.float32)
                u = T.cast(tmp_s[i, g_col + 32], T.float32)
                out_s[i, j] = T.cast(
                    T.call_pure_extern("float32", "orinfer_silu_ex2", g) * u, T.float16
                )
            T.sync_threads()
            T.copy(out_s, Out[by * block_m, bx * out_bn])

    return main


@orin_jit
def e8p_q4_unpack_fast(N: int, K: int, *, rows_per_blk: int = 64, packed_k: int = 128):
    """High-bandwidth 64-bit pair-decode E8P-Q4 -> INT8 unpack kernel (~166 GB/s on Orin)."""
    if N <= 0 or K <= 0 or packed_k != 128 or K % packed_k != 0 or rows_per_blk not in (32, 64):
        raise ValueError("Invalid fast E8P-Q4 unpack geometry")

    @T.prim_func
    def main(
        W: T.Tensor((K // packed_k, N, packed_k // 8), T.uint32),
        Book: T.Tensor((256, 1), T.uint32),
        Output: T.Tensor((N, K // 8), T.uint64),
    ):
        with T.Kernel(K // packed_k, T.ceildiv(N, rows_per_blk), threads=128) as (kg, bn):
            T.import_source(E8P_U64_SWIGLU_SOURCE)
            book = T.alloc_shared((512, 1), T.uint32)
            for i in T.Parallel(256):
                book[i, 0] = Book[i, 0]
                book[i + 256, 0] = T.call_pure_extern("uint32", "e8p_q4_flags", T.cast(i, T.uint32))
            T.sync_threads()
            for r, v in T.Parallel(rows_per_blk, packed_k // 8):
                row = bn * rows_per_blk + r
                if row < N:
                    code = W[kg, row, v]
                    Output[row, kg * (packed_k // 8) + v] = T.call_pure_extern(
                        "uint64",
                        "e8p_q4_decode_pair_smem",
                        book[(code >> 8) & 255, 0],
                        book[code >> 24, 0],
                        book[256 + (code & 255), 0],
                        book[256 + ((code >> 16) & 255), 0],
                    )

    return main


@orin_jit
def full_attention_gqa_packed(
    qh: int = 8,
    kvh: int = 2,
    dim: int = 256,
    bm: int = 128,
    bn: int = 32,
    threads: int = 256,
):
    """GQA-packed causal FlashAttention-2 (bm // group tokens x group Q heads per block).

    Because bm_tok = bm // group (16 or 32) divides ROW_ALIGNMENT=32, every query block lies
    inside a single packed sequence segment, eliminating boundary branches and duplicate drift
    while sharing K/V loads across all GQA query heads and scheduling longest blocks first.
    """
    if qh <= 0 or kvh <= 0 or qh % kvh != 0 or dim != 256 or bn != 32:
        raise ValueError("Invalid GQA-packed full-attention geometry")
    group = qh // kvh
    if bm not in (64, 128) or bm % group != 0 or 32 % (bm // group) != 0:
        raise ValueError("GQA-packed full-attention requires bm_tok dividing ROW_ALIGNMENT=32")
    bm_tok = bm // group
    scale = math.sqrt(1.0 / dim) * 1.4426950408889634
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, qh * dim), T.float16),
        K: T.Tensor((rows, kvh * dim), T.float16),
        V: T.Tensor((rows, kvh * dim), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Y: T.Tensor((rows, qh * dim), T.float16),
    ):
        num_qb = T.ceildiv(rows, bm_tok)
        with T.Kernel(kvh, num_qb, threads=threads) as (kv_head, by):
            qb = num_qb - 1 - by
            query = qb * bm_tok
            seg_start = Ranges[query, 0]
            seg_end = Ranges[query, 1]
            q = T.alloc_shared((bm, dim), T.float16)
            k = T.alloc_shared((bn, dim), T.float16)
            v = T.alloc_shared((bn, dim), T.float16)
            score_acc = T.alloc_fragment((bm, bn), T.float16)
            score = T.alloc_fragment((bm, bn), T.float32)
            p = T.alloc_fragment((bm, bn), T.float16)
            out = T.alloc_fragment((bm, dim), T.float16)
            maximum = T.alloc_fragment((bm,), T.float32)
            previous = T.alloc_fragment((bm,), T.float32)
            denom = T.alloc_fragment((bm,), T.float32)
            correction = T.alloc_fragment((bm,), T.float32)
            corr_h = T.alloc_fragment((bm,), T.float16)
            rowsum = T.alloc_fragment((bm,), T.float32)
            T.fill(maximum, -1e30)
            T.clear(denom)
            T.clear(out)
            for h_off in T.unroll(group):
                T.copy(
                    Q[query, (kv_head * group + h_off) * dim],
                    q[h_off * bm_tok : (h_off + 1) * bm_tok, :],
                )
            valid_q_end = T.min(query + bm_tok, seg_end)
            full_blocks = T.max(query - seg_start, 0) // bn
            total_blocks = T.ceildiv(T.max(valid_q_end - seg_start, 0), bn)
            for kb in T.Pipelined(full_blocks, num_stages=1):
                kbase = seg_start + kb * bn
                T.copy(K[kbase, kv_head * dim], k)
                T.copy(V[kbase, kv_head * dim], v)
                T.clear(score_acc)
                T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(bm):
                    previous[i] = maximum[i]
                for i, j in T.Parallel(bm, bn):
                    score[i, j] = T.cast(score_acc[i, j], T.float32) * scale
                T.reduce_max(score, maximum, dim=1, clear=False)
                for i, j in T.Parallel(bm, bn):
                    e = T.exp2(score[i, j] - maximum[i])
                    score[i, j] = e
                    p[i, j] = T.cast(e, T.float16)
                T.reduce_sum(score, rowsum, dim=1)
                for i in T.Parallel(bm):
                    correction[i] = T.exp2(previous[i] - maximum[i])
                    denom[i] = denom[i] * correction[i] + rowsum[i]
                    corr_h[i] = T.cast(correction[i], T.float16)
                for i, d in T.Parallel(bm, dim):
                    out[i, d] = out[i, d] * corr_h[i]
                T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
            for kb in T.serial(full_blocks, total_blocks):
                kbase = seg_start + kb * bn
                T.copy(K[kbase, kv_head * dim], k)
                T.copy(V[kbase, kv_head * dim], v)
                T.clear(score_acc)
                T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i in T.Parallel(bm):
                    previous[i] = maximum[i]
                for i, j in T.Parallel(bm, bn):
                    kpos = kbase + j
                    qpos = query + (i % bm_tok)
                    ok = kpos <= qpos and kpos < seg_end
                    score[i, j] = T.if_then_else(
                        ok, T.cast(score_acc[i, j], T.float32) * scale, -1e30
                    )
                T.reduce_max(score, maximum, dim=1, clear=False)
                for i, j in T.Parallel(bm, bn):
                    kpos = kbase + j
                    qpos = query + (i % bm_tok)
                    ok = kpos <= qpos and kpos < seg_end
                    e = T.if_then_else(ok, T.exp2(score[i, j] - maximum[i]), 0.0)
                    score[i, j] = e
                    p[i, j] = T.cast(e, T.float16)
                T.reduce_sum(score, rowsum, dim=1)
                for i in T.Parallel(bm):
                    correction[i] = T.exp2(previous[i] - maximum[i])
                    denom[i] = denom[i] * correction[i] + rowsum[i]
                    corr_h[i] = T.cast(correction[i], T.float16)
                for i, d in T.Parallel(bm, dim):
                    out[i, d] = out[i, d] * corr_h[i]
                T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(bm, dim):
                h_off = i // bm_tok
                tok = i % bm_tok
                if query + tok < rows:
                    Y[query + tok, (kv_head * group + h_off) * dim + d] = T.if_then_else(
                        query + tok < seg_end,
                        T.cast(T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16),
                        0.0,
                    )

    return kernel


@orin_jit
def vision_attention_packed_128_s2(
    hidden: int = 1024,
    heads: int = 16,
    bm: int = 128,
    bn: int = 64,
    threads: int = 128,
    chunk: int = 8,
    stages: int = 2,
):
    """Chunk-pipelined 128x64 stages=2 prescaled-Q Vision FlashAttention-2 with align-64 guard."""
    dim = hidden // heads
    if hidden % heads or dim != 64 or bm != 128 or bn != 64 or chunk <= 0 or stages != 2:
        raise ValueError("Invalid chunk-pipelined 128x64 Vision FlashAttention-2 geometry")
    scale = math.sqrt(1.0 / dim) * 1.4426950408889634
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        Q: T.Tensor((rows, hidden), T.float16),
        K: T.Tensor((rows, hidden), T.float16),
        V: T.Tensor((rows, hidden), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Y: T.Tensor((rows, hidden), T.float16),
    ):
        with T.Kernel(T.ceildiv(rows, bm), heads, threads=threads) as (qb, head):
            query = qb * bm
            base0 = Ranges[query, 0]
            end0 = Ranges[query, 1]
            r64 = T.min(query + 64, rows - 1)
            base1 = Ranges[r64, 0]
            end1 = Ranges[r64, 1]
            same_seg = (base0 == base1) and (end0 == end1)
            q = T.alloc_shared((bm, dim), T.float16)
            k = T.alloc_shared((bn, dim), T.float16)
            v = T.alloc_shared((bn, dim), T.float16)
            kt = T.alloc_shared((bn, dim), T.float16)
            vt = T.alloc_shared((bn, dim), T.float16)
            score_acc = T.alloc_fragment((bm, bn), T.float16)
            score = T.alloc_fragment((bm, bn), T.float32)
            p = T.alloc_fragment((bm, bn), T.float16)
            out = T.alloc_fragment((bm, dim), T.float16)
            maximum = T.alloc_fragment((bm,), T.float32)
            previous = T.alloc_fragment((bm,), T.float32)
            denom = T.alloc_fragment((bm,), T.float32)
            correction = T.alloc_fragment((bm,), T.float32)
            corr_h = T.alloc_fragment((bm,), T.float16)
            rowsum = T.alloc_fragment((bm,), T.float32)
            T.fill(maximum, -1e30)
            T.clear(denom)
            T.clear(out)
            T.copy(Q[query, head * dim], q)
            T.sync_threads()
            for i, d in T.Parallel(bm, dim):
                q[i, d] = T.cast(T.cast(q[i, d], T.float32) * scale, T.float16)
            T.sync_threads()
            if same_seg:
                full_blocks = (end0 - base0) // bn
                total_blocks = T.ceildiv(end0 - base0, bn)
                outer_n = full_blocks // chunk
                for ob in T.serial(outer_n):
                    for ib in T.Pipelined(chunk, num_stages=stages):
                        kb = ob * chunk + ib
                        T.copy(K[base0 + kb * bn, head * dim], k)
                        T.copy(V[base0 + kb * bn, head * dim], v)
                        T.clear(score_acc)
                        T.gemm(q, k, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        for i in T.Parallel(bm):
                            previous[i] = maximum[i]
                        for i, j in T.Parallel(bm, bn):
                            score[i, j] = T.cast(score_acc[i, j], T.float32)
                        T.reduce_max(score, maximum, dim=1, clear=False)
                        for i, j in T.Parallel(bm, bn):
                            e = T.exp2(score[i, j] - maximum[i])
                            score[i, j] = e
                            p[i, j] = T.cast(e, T.float16)
                        T.reduce_sum(score, rowsum, dim=1)
                        for i in T.Parallel(bm):
                            correction[i] = T.exp2(previous[i] - maximum[i])
                            denom[i] = denom[i] * correction[i] + rowsum[i]
                            corr_h[i] = T.cast(correction[i], T.float16)
                        for i, d in T.Parallel(bm, dim):
                            out[i, d] = out[i, d] * corr_h[i]
                        T.gemm(p, v, out, policy=T.GemmWarpPolicy.FullRow)
                for kb in T.serial(outer_n * chunk, total_blocks):
                    T.copy(K[base0 + kb * bn, head * dim], kt)
                    T.copy(V[base0 + kb * bn, head * dim], vt)
                    T.clear(score_acc)
                    T.gemm(q, kt, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        score[i, j] = T.if_then_else(
                            base0 + kb * bn + j < end0,
                            T.cast(score_acc[i, j], T.float32),
                            -1e30,
                        )
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        e = T.if_then_else(
                            base0 + kb * bn + j < end0,
                            T.exp2(score[i, j] - maximum[i]),
                            0.0,
                        )
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                        corr_h[i] = T.cast(correction[i], T.float16)
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * corr_h[i]
                    T.gemm(p, vt, out, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(bm, dim):
                    if query + i < rows:
                        Y[query + i, head * dim + d] = T.if_then_else(
                            query + i < end0,
                            T.cast(
                                T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16
                            ),
                            0.0,
                        )
            else:
                tot0 = T.ceildiv(end0 - base0, bn)
                for kb in T.serial(tot0):
                    T.copy(K[base0 + kb * bn, head * dim], kt)
                    T.copy(V[base0 + kb * bn, head * dim], vt)
                    T.clear(score_acc)
                    T.gemm(q, kt, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        ok = i < 64 and base0 + kb * bn + j < end0
                        score[i, j] = T.if_then_else(ok, T.cast(score_acc[i, j], T.float32), -1e30)
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        ok = i < 64 and base0 + kb * bn + j < end0
                        e = T.if_then_else(ok, T.exp2(score[i, j] - maximum[i]), 0.0)
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                        corr_h[i] = T.cast(correction[i], T.float16)
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * corr_h[i]
                    T.gemm(p, vt, out, policy=T.GemmWarpPolicy.FullRow)
                tot1 = T.ceildiv(end1 - base1, bn)
                for kb in T.serial(tot1):
                    T.copy(K[base1 + kb * bn, head * dim], kt)
                    T.copy(V[base1 + kb * bn, head * dim], vt)
                    T.clear(score_acc)
                    T.gemm(q, kt, score_acc, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for i in T.Parallel(bm):
                        previous[i] = maximum[i]
                    for i, j in T.Parallel(bm, bn):
                        ok = i >= 64 and base1 + kb * bn + j < end1
                        score[i, j] = T.if_then_else(ok, T.cast(score_acc[i, j], T.float32), -1e30)
                    T.reduce_max(score, maximum, dim=1, clear=False)
                    for i, j in T.Parallel(bm, bn):
                        ok = i >= 64 and base1 + kb * bn + j < end1
                        e = T.if_then_else(ok, T.exp2(score[i, j] - maximum[i]), 0.0)
                        score[i, j] = e
                        p[i, j] = T.cast(e, T.float16)
                    T.reduce_sum(score, rowsum, dim=1)
                    for i in T.Parallel(bm):
                        correction[i] = T.exp2(previous[i] - maximum[i])
                        denom[i] = denom[i] * correction[i] + rowsum[i]
                        corr_h[i] = T.cast(correction[i], T.float16)
                    for i, d in T.Parallel(bm, dim):
                        out[i, d] = out[i, d] * corr_h[i]
                    T.gemm(p, vt, out, policy=T.GemmWarpPolicy.FullRow)
                for i, d in T.Parallel(bm, dim):
                    if query + i < rows:
                        lim = T.if_then_else(i < 64, end0, end1)
                        Y[query + i, head * dim + d] = T.if_then_else(
                            query + i < lim,
                            T.cast(
                                T.cast(out[i, d], T.float32) / T.max(denom[i], 1e-30), T.float16
                            ),
                            0.0,
                        )

    return kernel


@orin_jit
def vision_patch_linear_fast(
    n: int = 1024,
    k: int = 1536,
    bm: int = 128,
    bn: int = 128,
    bk: int = 64,
    stages: int = 2,
):
    """Swizzled FP16->FP32->FP16 patch embedding linear projection with separate bias rounding."""
    if n <= 0 or k <= 0 or n % bn != 0 or k % bk != 0 or bm not in (64, 128) or bn != 128:
        raise ValueError("Invalid fast Vision patch linear geometry")
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, k), T.float16),
        W: T.Tensor((n, k), T.float16),
        Bias: T.Tensor((n,), T.float16),
        Y: T.Tensor((rows, n), T.float16),
    ):
        with T.Kernel(n // bn, T.ceildiv(rows, bm), threads=128) as (bx, by):
            T.use_swizzle(panel_size=8)
            a = T.alloc_shared((bm, bk), T.float16)
            b = T.alloc_shared((bn, bk), T.float16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(k // bk, num_stages=stages):
                T.copy(X[by * bm, kg * bk], a)
                T.copy(W[bx * bn, kg * bk], b)
                T.gemm(a, b, acc, transpose_B=True)
            bs = T.alloc_fragment((bn,), T.float32)
            for j in T.Parallel(bn):
                bs[j] = T.cast(Bias[bx * bn + j], T.float32)
            out_s = T.alloc_shared((bm, bn + 8), T.float16)
            for i, j in T.Parallel(bm, bn):
                out_s[i, j] = T.cast(
                    T.cast(T.cast(acc[i, j], T.float16), T.float32) + bs[j], T.float16
                )
            T.sync_threads()
            T.copy(out_s[:, :bn], Y[by * bm, bx * bn])

    return kernel
