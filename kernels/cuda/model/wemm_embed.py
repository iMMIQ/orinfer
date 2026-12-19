"""TileLang kernels specific to WeMM-Embedding-2B S3 E8P Q4A8 execution.

Provides:
- gdn_gated_norm_rotate_a8: Fused GDN gated RMSNorm + signed-block128 register Hadamard + A8
- sigmoid_gate_rotate_a8: Fused full-attention sigmoid gate + signed-block128 register Hadamard + A8
- special_token_overlay: Exact FP16 overwrite for <embedding> and special boundary token rows
- last_norm_l2_fp32_packed: Fused last-token zero-centered RMSNorm + FP32 L2 normalization
"""

import tilelang.language as T

from kernels.cuda.model.decision import WARP_REDUCE_SOURCE
from kernels.cuda.model.rotation_a8 import REGISTER_ROTATION_SOURCE
from orinfer_build.compiler.cuda.common import orin_jit

COMBINED_ROTATE_SOURCE = WARP_REDUCE_SOURCE + "\n" + REGISTER_ROTATION_SOURCE


@orin_jit
def gdn_gated_norm_rotate_a8(heads: int = 16, threads: int = 256, gate: str = "silu"):
    """Fused per-head GDN RMSNorm + SiLU gate + signed-block128 rotation + row A8."""
    from kernels.cuda.operators.op17_gdn_gated_norm import WIDTH, gated_norm_epilogue
    from kernels.cuda.operators.op30_activation_quantization import quantized_code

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
            T.import_source(COMBINED_ROTATE_SOURCE)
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
                    yv = T.cast(
                        gated_norm_epilogue(vals[hw * 4 + r], Z[row, h, d], W[d], rstd, gate=gate),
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
            scale[0] = T.if_then_else(
                row_max[0] > 0.0,
                T.max(T.call_extern("float32", "__fdiv_rn", row_max[0], 127.0), 2**-24),
                1.0,
            )
            if tid == 0:
                S[row] = scale[0]
            for hw in T.unroll(heads_per_warp):
                h = warp * heads_per_warp + hw
                for r in T.unroll(4):
                    d = r * 32 + lane
                    Q[row, h * 128 + d] = quantized_code(vals[hw * 4 + r], scale[0])

    return main


@orin_jit
def sigmoid_gate_rotate_a8(width: int = 2048, threads: int = 256):
    """Fused full-attention sigmoid gate + signed-block128 rotation + row A8."""
    from kernels.cuda.operators.op30_activation_quantization import quantized_code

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
            T.import_source(REGISTER_ROTATION_SOURCE)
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
                    e = T.exp(-T.abs(raw))
                    sig = T.if_then_else(raw >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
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
            scale[0] = T.if_then_else(
                row_max[0] > 0.0,
                T.max(T.call_extern("float32", "__fdiv_rn", row_max[0], 127.0), 2**-24),
                1.0,
            )
            if tid == 0:
                S[row] = scale[0]
            for bw in T.unroll(blocks_per_warp):
                blk = warp * blocks_per_warp + bw
                for r in T.unroll(4):
                    col = blk * 128 + r * 32 + lane
                    Q[row, col] = quantized_code(vals[bw * 4 + r], scale[0])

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
