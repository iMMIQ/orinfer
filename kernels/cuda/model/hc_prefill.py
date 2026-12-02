"""HC prefill uses reusable BF16 operands with explicit FP16 rounding.

Norm retains its FP32 inverse RMS. The up/mix epilogue reconstructs the exact
FP16 normalized operand from the rounded residual and stored inverse RMS;
this avoids materializing both FP16 and BF16 copies of the full activation.
BF16 projection inputs preserve the same Tensor Core accumulation traversal.
"""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.cuda.model.hyperconnection import _dtype, _prepare_hc_projection, combine_fragment
from kernels.shared.rows import row_count
from kernels.cuda.model.half_math import SOURCE as HALF_MATH, stream_sigmoid


_BF16_STORE_SOURCE = r"""
__device__ __forceinline__ void hc_store_bf16_from_f32(void* dst, float fv) {
    unsigned short hb;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hb) : "f"(fv));
    *reinterpret_cast<unsigned short*>(dst) = hb;
}
"""


@orin_jit
def hc_norm_prefill(
    M: int,
    H: int,
    streams: int = 4,
    eps: float = 1e-6,
    dtype: str = "float16",
    dynamic_rows: bool = False,
):
    """Build (Residual[M,streams,H], Weight[streams,H], Normed), dtype/F32/dtype."""
    _dtype(dtype)
    if dtype != "float16":
        raise ValueError("HC prefill retains the original FP16 normalization boundary")
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)) or not 0 < eps < 1:
        raise ValueError("Invalid HC normalization dimensions/epsilon")
    width = 1 << (H - 1).bit_length()
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_prefill_norm(
        Residual: T.Tensor((M, streams, H), dtype),
        Weight: T.Tensor((streams, H), T.float32),
        NormedBF: T.Tensor((M, streams, H), T.bfloat16),
        InvRms: T.Tensor((M, streams), T.float32),
    ):
        with T.Kernel(M, streams, threads=min(256, width)) as (row, branch):
            T.import_source(_BF16_STORE_SOURCE)
            values = T.alloc_fragment((width,), T.float32)
            square = T.alloc_fragment((width,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            for j in T.Parallel(width):
                values[j] = T.if_then_else(j < H, T.cast(Residual[row, branch, j], T.float32), 0.0)
                square[j] = values[j] * values[j]
            T.reduce_sum(square, total, dim=0)
            inverse = T.rsqrt(total[0] / H + eps)
            InvRms[row, branch] = inverse
            for j in T.Parallel(H):
                rounded_norm = T.cast((values[j] * inverse * (1.0 + Weight[branch, j])), dtype)
                T.call_extern(
                    "void",
                    "hc_store_bf16_from_f32",
                    T.address_of(NormedBF[row, branch, j]),
                    T.cast(rounded_norm, T.float32),
                )

    return hc_prefill_norm


@orin_jit
def hc_combine_norm_prefill(
    M: int,
    H: int,
    streams: int = 4,
    eps: float = 1e-6,
    dtype: str = "float16",
    dynamic_rows: bool = False,
):
    """Combine residuals and normalize, retaining the rounded residual output.

    Output may alias Residual. Normed must remain disjoint from all inputs and
    Output. Each CTA owns one whole row/stream, including the FP32 reduction.
    The intervening stream-dtype rounding matches hc_combine then hc_norm.
    """
    _dtype(dtype)
    if dtype != "float16":
        raise ValueError("HC prefill retains the original FP16 normalization boundary")
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)) or not 0 < eps < 1:
        raise ValueError("Invalid HC combination/normalization dimensions")
    width = 1 << (H - 1).bit_length()
    M = row_count(M, dynamic_rows)
    combine = combine_fragment(H, streams, dtype)

    @T.prim_func
    def hc_prefill_combine_norm(
        Block: T.Tensor((M, H), dtype),
        Residual: T.Tensor((M, streams, H), dtype),
        Inject: T.Tensor((M, streams), dtype),
        Weight: T.Tensor((streams, H), T.float32),
        Output: T.Tensor((M, streams, H), dtype),
        NormedBF: T.Tensor((M, streams, H), T.bfloat16),
        InvRms: T.Tensor((M, streams), T.float32),
    ):
        with T.Kernel(M, streams, threads=min(256, width)) as (row, branch):
            T.import_source(HALF_MATH + _BF16_STORE_SOURCE)
            values = T.alloc_fragment((width,), T.float32)
            square = T.alloc_fragment((width,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            combine(Block, Residual, Inject, Output, values, square, total, row, branch)
            inverse = T.rsqrt(total[0] / H + eps)
            InvRms[row, branch] = inverse
            for j in T.Parallel(H):
                rounded_norm = T.cast((values[j] * inverse * (1.0 + Weight[branch, j])), dtype)
                T.call_extern(
                    "void",
                    "hc_store_bf16_from_f32",
                    T.address_of(NormedBF[row, branch, j]),
                    T.cast(rounded_norm, T.float32),
                )

    return hc_prefill_combine_norm


@orin_jit
def hc_projection_prefill(
    M: int,
    N: int,
    K: int,
    block_m: int = 16,
    dtype: str = "float16",
    block_n: int = 64,
    silu: bool = False,
    streams: int = 4,
    group_m: int = 0,
    dynamic_rows: bool = False,
    stages: int = 2,
    output_dtype: str = "float16",
    reduction_groups: int = 1,
):
    """Build (A[M,K], W[N,K], C[M,N]), stream dtype/BF16/stream dtype.

    FP32 accumulation, BF16 Tensor Core arithmetic, explicit output rounding.
    This preserves the original BF16 HC weights. N tails are supported for
    the four-stream injection projection; K must be a multiple of 64.
    Four reduction groups retain the decode stream summation order, including
    the FP16 projection/SiLU boundaries before cached BF16 operands are written.
    """
    _dtype(dtype)
    _dtype(output_dtype)
    if dtype != "float16" or (output_dtype == "bfloat16" and not silu):
        raise ValueError("HC prefill keeps FP16 rounding before BF16 projection operands")
    M, threads, project = _prepare_hc_projection(
        M,
        N,
        K,
        block_m=block_m,
        dtype=dtype,
        block_n=block_n,
        silu=silu,
        streams=streams,
        group_m=group_m,
        dynamic_rows=dynamic_rows,
        stages=stages,
        cast_input=False,
        cast_silu=True,
        coalesced_silu=True,
        reduction_groups=reduction_groups,
    )
    if group_m:
        mt, nt = (M + block_m - 1) // block_m, (N + block_n - 1) // block_n

        @T.prim_func
        def hc_prefill_projection_grouped(
            A: T.Tensor((M, K), T.bfloat16),
            W: T.Tensor((N, K), T.bfloat16),
            C: T.Tensor((M, N), output_dtype),
        ):
            with T.Kernel(mt * nt, threads=threads) as pid:
                first = (pid // (group_m * nt)) * group_m
                actual = T.min(mt - first, group_m)
                by = first + (pid % (group_m * nt)) % actual
                bx = (pid % (group_m * nt)) // actual
                project(A, W, C, by, bx)

        return hc_prefill_projection_grouped

    @T.prim_func
    def hc_prefill_projection(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, K), T.bfloat16),
        C: T.Tensor((M, N), output_dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=threads) as (
            by,
            bx,
        ):
            project(A, W, C, by, bx)

    return hc_prefill_projection


@orin_jit
def hc_down_fused_prefill(
    M: int,
    N: int = 320,
    K: int = 10240,
    block_m: int = 128,
    block_n: int = 64,
    threads: int = 128,
    streams: int = 4,
    dynamic_rows: bool = True,
    swizzle: int = 0,
):
    """Exact fused 4-branch HC down projection + SiLU with optional L2 swizzle."""
    if (
        any(type(x) is not int or x <= 0 for x in (M, N, K, block_m, block_n, threads, streams))
        or K % (streams * 64)
        or (swizzle == 0 and N % block_n)
    ):
        raise ValueError("Invalid fused HC down prefill geometry")
    M = row_count(M, dynamic_rows)
    nt = T.ceildiv(N, block_n)
    k_per_branch = K // streams

    @T.prim_func
    def hc_prefill_down_fused(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, K), T.bfloat16),
        C: T.Tensor((M, N), T.bfloat16),
    ):
        if swizzle > 0:
            with T.Kernel(T.ceildiv(M, block_m), nt, threads=threads) as (by, bx):
                T.use_swizzle(panel_size=swizzle)
                a = T.alloc_shared((block_m, 64), T.bfloat16)
                w = T.alloc_shared((block_n, 64), T.bfloat16)
                acc = T.alloc_fragment((block_m, block_n), T.float32)
                total = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(total)
                for branch in T.serial(streams):
                    T.clear(acc)
                    for kg in T.Pipelined(k_per_branch // 64, num_stages=2):
                        offset = branch * k_per_branch + kg * 64
                        T.copy(A[by * block_m, offset], a)
                        T.copy(W[bx * block_n, offset], w)
                        T.gemm(a, w, acc, transpose_B=True)
                    for i, j in T.Parallel(block_m, block_n):
                        total[i, j] += acc[i, j]
                for i, j in T.Parallel(block_m, block_n):
                    if by * block_m + i < M and bx * block_n + j < N:
                        rounded = T.cast(total[i, j], T.float16)
                        v = T.cast(
                            T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32
                        )
                        C[by * block_m + i, bx * block_n + j] = T.cast(
                            v / (1.0 + T.exp(-v)), T.float16
                        )
        else:
            with T.Kernel(nt, T.ceildiv(M, block_m), threads=threads) as (bx, by):
                a = T.alloc_shared((block_m, 64), T.bfloat16)
                w = T.alloc_shared((block_n, 64), T.bfloat16)
                acc = T.alloc_fragment((block_m, block_n), T.float32)
                total = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(total)
                for branch in T.serial(streams):
                    T.clear(acc)
                    for kg in T.Pipelined(k_per_branch // 64, num_stages=2):
                        offset = branch * k_per_branch + kg * 64
                        T.copy(A[by * block_m, offset], a)
                        T.copy(W[bx * block_n, offset], w)
                        T.gemm(a, w, acc, transpose_B=True)
                    for i, j in T.Parallel(block_m, block_n):
                        total[i, j] += acc[i, j]
                for i, j in T.Parallel(block_m, block_n):
                    if by * block_m + i < M and bx * block_n + j < N:
                        rounded = T.cast(total[i, j], T.float16)
                        v = T.cast(
                            T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32
                        )
                        C[by * block_m + i, bx * block_n + j] = T.cast(
                            v / (1.0 + T.exp(-v)), T.float16
                        )

    return hc_prefill_down_fused


@orin_jit
def hc_up_mix_prefill(
    M,
    H,
    rank,
    block_m=128,
    block_n=32,
    stages=2,
    dynamic_rows=False,
    aligned_rows=False,
    padded_inputs=False,
):
    if (
        any(type(x) is not int or x <= 0 for x in (M, H, rank, block_m, block_n, stages))
        or block_m not in (16, 32, 64, 128)
        or block_n != 32
        or H % block_n
        or rank % 64
        or stages > 8
    ):
        raise ValueError("Invalid HC prefill up/mix dimensions or pipeline")
    BM, BN = block_m, block_n
    M = row_count(M, dynamic_rows)
    if type(aligned_rows) is not bool or aligned_rows and not dynamic_rows:
        raise ValueError("Aligned HC views require a symbolic row contract")
    if type(padded_inputs) is not bool or padded_inputs and (not dynamic_rows or aligned_rows):
        raise ValueError("Padded HC inputs require a distinct symbolic row contract")
    actual_rows = M
    if aligned_rows or padded_inputs:
        M = T.ceildiv(M, BM) * BM

    @T.prim_func
    def hc_prefill_up_mix(
        A: T.Tensor((M, rank), T.bfloat16),
        W: T.Tensor((4 * H, rank), T.bfloat16),
        Residual: T.Tensor((M, 4, H), T.float16),
        Weight: T.Tensor((4, H), T.float32),
        InvRms: T.Tensor((M, 4), T.float32),
        Out: T.Tensor((actual_rows if padded_inputs else M, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(M, BM), H // BN, threads=128) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(HALF_MATH)
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((4 * BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, 4 * BN), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            inv = T.alloc_shared((BM, 4), T.float32)
            weight_s = T.alloc_shared((4, BN), T.float32)
            total = T.alloc_fragment((BM, BN), T.float32)
            T.annotate_layout(
                {
                    total: tilelang.Fragment(
                        (BM, BN),
                        forward_thread_fn=lambda i, j: (i % 4) * 32 + j,
                        forward_index_fn=lambda i, j: i // 4,
                    )
                }
            )
            T.clear(acc)
            for kg in T.Pipelined(rank // 64, num_stages=stages):
                T.copy(A[by * BM, kg * 64], a)
                for b in T.unroll(4):
                    T.copy(W[b * H + bx * BN, kg * 64], w[b * BN : (b + 1) * BN, :])
                T.gemm(a, w, acc, transpose_B=True)
            T.copy(acc, rounded)
            T.copy(InvRms[by * BM, 0], inv)
            for b in T.unroll(4):
                T.copy(Weight[b, bx * BN : bx * BN + BN], weight_s[b, :])
            T.clear(total)
            for branch in T.serial(4):
                for i, j in T.Parallel(BM, BN):
                    if aligned_rows or padded_inputs or by * BM + i < M:
                        normed = T.cast(
                            T.cast(Residual[by * BM + i, branch, bx * BN + j], T.float32)
                            * inv[i, branch]
                            * (1.0 + weight_s[branch, j]),
                            T.float16,
                        )
                        gate = stream_sigmoid(
                            T.cast(rounded[i, branch * BN + j], T.float32), "float16"
                        )
                        product = T.cast(
                            T.cast(gate, T.float32) * T.cast(normed, T.float32), T.float16
                        )
                        total[i, j] += T.cast(product, T.float32)
            for i, j in T.Parallel(BM, BN):
                if aligned_rows or by * BM + i < actual_rows:
                    Out[by * BM + i, bx * BN + j] = total[i, j] / 4

    return hc_prefill_up_mix


@orin_jit
def hc_up_mix_packet(M: int, H: int, rank: int, dynamic_rows: bool = False):
    """Mix streams from the packet's materialized FP16 normalization."""
    if not 1 <= M <= 1024 or H != 2560 or rank != 320:
        raise ValueError("Invalid Flash packet HC geometry")
    M = row_count(M, dynamic_rows)
    BM, BN = 64, 32

    @T.prim_func
    def hc_packet_up_mix(
        A: T.Tensor((M, rank), T.float16),
        W: T.Tensor((4 * H, rank), T.bfloat16),
        Normed: T.Tensor((M, 4, H), T.float16),
        Out: T.Tensor((M, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(M, BM), H // BN, threads=128) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(HALF_MATH)
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((4 * BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, 4 * BN), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            total = T.alloc_fragment((BM, BN), T.float32)
            T.annotate_layout(
                {
                    total: tilelang.Fragment(
                        (BM, BN),
                        forward_thread_fn=lambda i, j: (i % 4) * 32 + j,
                        forward_index_fn=lambda i, j: i // 4,
                    )
                }
            )
            T.clear(acc)
            for kg in T.Pipelined(rank // 64, num_stages=2):
                for i, j in T.Parallel(BM, 64, coalesced_width=T.int32(1)):
                    a[i, j] = T.if_then_else(
                        by * BM + i < M, A[by * BM + i, kg * 64 + j], T.float16(0)
                    )
                for b in T.unroll(4):
                    T.copy(W[b * H + bx * BN, kg * 64], w[b * BN : (b + 1) * BN, :])
                T.gemm(a, w, acc, transpose_B=True)
            T.copy(acc, rounded)
            T.clear(total)
            for branch in T.serial(4):
                for i, j in T.Parallel(BM, BN):
                    if by * BM + i < M:
                        normed = Normed[by * BM + i, branch, bx * BN + j]
                        gate = stream_sigmoid(
                            T.cast(rounded[i, branch * BN + j], T.float32), "float16"
                        )
                        product = T.cast(
                            T.cast(gate, T.float32) * T.cast(normed, T.float32), T.float16
                        )
                        total[i, j] += T.cast(product, T.float32)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < M:
                    Out[by * BM + i, bx * BN + j] = total[i, j] / 4

    return hc_packet_up_mix


@orin_jit
def hc_up_mix_packet_padded(
    M: int,
    H: int = 2560,
    rank: int = 320,
    *,
    block_m: int = 64,
    stages: int = 2,
    threads: int = 128,
):
    """Vectorized padded-input HC up/mix for packet arenas (capacity=M).

    Workspace buffers A and Normed are allocated for full capacity M rows; inactive
    rows beyond actual_rows are safe to read in vectorized cp.async loads while Out
    writes are strictly predicated on actual_rows.
    """
    if (
        not 1 <= M <= 1024
        or H != 2560
        or rank != 320
        or block_m not in (16, 32, 64, 128)
        or threads not in (128, 256)
    ):
        raise ValueError("Invalid padded Flash packet HC geometry")
    cap = M
    actual_rows = row_count(M, True)
    BM, BN = block_m, 32
    warps = threads // 32

    @T.prim_func
    def hc_packet_up_mix_padded(
        A: T.Tensor((cap, rank), T.float16),
        W: T.Tensor((4 * H, rank), T.bfloat16),
        Normed: T.Tensor((cap, 4, H), T.float16),
        Out: T.Tensor((actual_rows, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(actual_rows, BM), H // BN, threads=threads) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(HALF_MATH)
            a_f16 = T.alloc_shared((BM, 64), T.float16)
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((4 * BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, 4 * BN), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            total = T.alloc_fragment((BM, BN), T.float32)
            T.annotate_layout(
                {
                    total: tilelang.Fragment(
                        (BM, BN),
                        forward_thread_fn=lambda i, j: (i % warps) * 32 + j,
                        forward_index_fn=lambda i, j: i // warps,
                    )
                }
            )
            T.clear(acc)
            for kg in T.Pipelined(rank // 64, num_stages=stages):
                T.copy(A[by * BM, kg * 64], a_f16)
                for b in T.unroll(4):
                    T.copy(W[b * H + bx * BN, kg * 64], w[b * BN : (b + 1) * BN, :])
                for i, j in T.Parallel(BM, 64):
                    a[i, j] = T.cast(a_f16[i, j], T.bfloat16)
                T.gemm(a, w, acc, transpose_B=True)
            T.copy(acc, rounded)
            T.clear(total)
            for branch in T.serial(4):
                for i, j in T.Parallel(BM, BN):
                    normed = Normed[by * BM + i, branch, bx * BN + j]
                    gate = stream_sigmoid(T.cast(rounded[i, branch * BN + j], T.float32), "float16")
                    product = T.cast(T.cast(gate, T.float32) * T.cast(normed, T.float32), T.float16)
                    total[i, j] += T.cast(product, T.float32)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < actual_rows:
                    Out[by * BM + i, bx * BN + j] = total[i, j] / 4

    return hc_packet_up_mix_padded


_HC_VEC_INJECT_SOURCE = (
    HALF_MATH
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float hc_load_vec8_sq(const void* res_p, float* vals_out) {
    uint4 rv = *reinterpret_cast<const uint4*>(res_p);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float vf = __half2float(rh[i]);
        vals_out[i] = vf;
        sq = fmaf(vf, vf, sq);
    }
    return sq;
}
__device__ __forceinline__ float hc_combine_vec8_sq(
    const void* blk_p, const void* res_p, float gate, void* out_p, float* vals_out
) {
    uint4 bv = *reinterpret_cast<const uint4*>(blk_p);
    uint4 rv = *reinterpret_cast<const uint4*>(res_p);
    const __half* bh = reinterpret_cast<const __half*>(&bv);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
    __half oh[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half inj = __float2half_rn(__half2float(bh[i]) * gate);
        __half sum = __float2half_rn(__half2float(rh[i]) + __half2float(inj));
        oh[i] = sum;
        float vf = __half2float(sum);
        vals_out[i] = vf;
        sq = fmaf(vf, vf, sq);
    }
    *reinterpret_cast<uint4*>(out_p) = *reinterpret_cast<const uint4*>(oh);
    return sq;
}
__device__ __forceinline__ void hc_norm_store8_bf16_and_dot(
    const float* vals, const float* w_p, float inv, void* bf_dst,
    const void* inj_w0, const void* inj_w1, const void* inj_w2, const void* inj_w3,
    float* dot4
) {
    float4 w0 = *reinterpret_cast<const float4*>(w_p);
    float4 w1 = *reinterpret_cast<const float4*>(w_p + 4);
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    unsigned short hb[8];
    float bff[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half h = __float2half_rn(vals[i] * inv * (1.0f + wf[i]));
        float hf = __half2float(h);
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hb[i]) : "f"(hf));
        bff[i] = __uint_as_float(static_cast<unsigned>(hb[i]) << 16);
    }
    *reinterpret_cast<uint4*>(bf_dst) = *reinterpret_cast<const uint4*>(hb);
    const void* wptrs[4] = {inj_w0, inj_w1, inj_w2, inj_w3};
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        uint4 iw = *reinterpret_cast<const uint4*>(wptrs[o]);
        const unsigned short* iwh = reinterpret_cast<const unsigned short*>(&iw);
        float d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float iwf = __uint_as_float(static_cast<unsigned>(iwh[i]) << 16);
            d = fmaf(bff[i], iwf, d);
        }
        dot4[o] += d;
    }
}
__device__ __forceinline__ float hc_vec_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
"""
)


@orin_jit
def hc_norm_inject_prefill_vec(
    M: int,
    H: int = 2560,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized 320-thread HC norm + BF16 store + 4-branch injection partial dots (10-warp shuffle)."""
    if H != 2560 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid vectorized HC norm-inject dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_prefill_norm_inject_vec(
        Residual: T.Tensor((M, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        NormedBF: T.Tensor((M, streams, H), T.bfloat16),
        InvRms: T.Tensor((M, streams), T.float32),
        InjPartials: T.Tensor((M, streams, 4), T.float32),
    ):
        with T.Kernel(streams, M, threads=320) as (branch, row):
            T.import_source(_HC_VEC_INJECT_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            vals = T.alloc_local((8,), T.float32)
            w_sq = T.alloc_shared((10,), T.float32)
            w_dot = T.alloc_shared((4, 10), T.float32)
            col = tid * 8
            local_sq = T.call_extern(
                "float32",
                "hc_load_vec8_sq",
                T.access_ptr(Residual[row, branch, col], "r", 8),
                T.access_ptr(vals[0], "w", 8),
            )
            ws = T.call_extern("float32", "hc_vec_warp_sum", local_sq)
            if lane == 0:
                w_sq[warp] = ws
            T.sync_threads()
            tot_sq = (
                w_sq[0]
                + w_sq[1]
                + w_sq[2]
                + w_sq[3]
                + w_sq[4]
                + w_sq[5]
                + w_sq[6]
                + w_sq[7]
                + w_sq[8]
                + w_sq[9]
            )
            inv = T.rsqrt(tot_sq / H + eps)
            if tid == 0:
                InvRms[row, branch] = inv
            dot4 = T.alloc_local((4,), T.float32)
            for o in T.unroll(4):
                dot4[o] = 0.0
            T.call_extern(
                "void",
                "hc_norm_store8_bf16_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(NormedBF[row, branch, col], "w", 8),
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            if tid < 4:
                InjPartials[row, branch, tid] = (
                    w_dot[tid, 0]
                    + w_dot[tid, 1]
                    + w_dot[tid, 2]
                    + w_dot[tid, 3]
                    + w_dot[tid, 4]
                    + w_dot[tid, 5]
                    + w_dot[tid, 6]
                    + w_dot[tid, 7]
                    + w_dot[tid, 8]
                    + w_dot[tid, 9]
                )

    return hc_prefill_norm_inject_vec


@orin_jit
def hc_combine_norm_inject_prefill_vec(
    M: int,
    H: int = 2560,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized 320-thread HC combine + norm + BF16 store + 4-branch injection partial dots (10-warp shuffle)."""
    if H != 2560 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid vectorized HC combine-norm-inject dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_prefill_combine_norm_inject_vec(
        Block: T.Tensor((M, H), T.float16),
        Residual: T.Tensor((M, streams, H), T.float16),
        Inject: T.Tensor((M, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((M, streams, H), T.float16),
        NormedBF: T.Tensor((M, streams, H), T.bfloat16),
        InvRms: T.Tensor((M, streams), T.float32),
        InjPartials: T.Tensor((M, streams, 4), T.float32),
    ):
        with T.Kernel(streams, M, threads=320) as (branch, row):
            T.import_source(_HC_VEC_INJECT_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            raw = T.cast(
                T.cast(T.cast(Inject[row, branch], T.float32) / streams, T.float16), T.float32
            )
            gate = T.cast(
                T.cast(2.0 * T.cast(stream_sigmoid(raw, "float16"), T.float32), T.float16),
                T.float32,
            )
            vals = T.alloc_local((8,), T.float32)
            w_sq = T.alloc_shared((10,), T.float32)
            w_dot = T.alloc_shared((4, 10), T.float32)
            col = tid * 8
            local_sq = T.call_extern(
                "float32",
                "hc_combine_vec8_sq",
                T.access_ptr(Block[row, col], "r", 8),
                T.access_ptr(Residual[row, branch, col], "r", 8),
                gate,
                T.access_ptr(Output[row, branch, col], "w", 8),
                T.access_ptr(vals[0], "w", 8),
            )
            ws = T.call_extern("float32", "hc_vec_warp_sum", local_sq)
            if lane == 0:
                w_sq[warp] = ws
            T.sync_threads()
            tot_sq = (
                w_sq[0]
                + w_sq[1]
                + w_sq[2]
                + w_sq[3]
                + w_sq[4]
                + w_sq[5]
                + w_sq[6]
                + w_sq[7]
                + w_sq[8]
                + w_sq[9]
            )
            inv = T.rsqrt(tot_sq / H + eps)
            if tid == 0:
                InvRms[row, branch] = inv
            dot4 = T.alloc_local((4,), T.float32)
            for o in T.unroll(4):
                dot4[o] = 0.0
            T.call_extern(
                "void",
                "hc_norm_store8_bf16_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(NormedBF[row, branch, col], "w", 8),
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            if tid < 4:
                InjPartials[row, branch, tid] = (
                    w_dot[tid, 0]
                    + w_dot[tid, 1]
                    + w_dot[tid, 2]
                    + w_dot[tid, 3]
                    + w_dot[tid, 4]
                    + w_dot[tid, 5]
                    + w_dot[tid, 6]
                    + w_dot[tid, 7]
                    + w_dot[tid, 8]
                    + w_dot[tid, 9]
                )

    return hc_prefill_combine_norm_inject_vec


@orin_jit
def hc_inject_reduce_prefill(M: int, streams: int = 4, dynamic_rows: bool = True):
    """Sum the 4 stream partial dots from hc_*_inject_prefill_vec into FP16 C[M, 4]."""
    if streams != 4:
        raise ValueError("Invalid HC inject reduction streams")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_prefill_inject_reduce(
        Partials: T.Tensor((M, 4, 4), T.float32),
        C: T.Tensor((M, 4), T.float16),
    ):
        with T.Kernel(T.ceildiv(M * 4, 128), threads=128) as bx:
            for i in T.Parallel(128):
                idx = bx * 128 + i
                if idx < M * 4:
                    row = idx // 4
                    o = idx % 4
                    C[row, o] = (
                        Partials[row, 0, o]
                        + Partials[row, 1, o]
                        + Partials[row, 2, o]
                        + Partials[row, 3, o]
                    )

    return hc_prefill_inject_reduce


@orin_jit
def hc_projection_partial(M: int, N: int, K: int, dynamic_rows: bool = False):
    """Project four streams independently, preserving each K accumulation."""
    if any(type(n) is not int or n <= 0 for n in (M, N, K)) or K % 256:
        raise ValueError("Invalid HC stream projection geometry")
    M = row_count(M, dynamic_rows)
    BM, BN = 128, 128

    @T.prim_func
    def hc_prefill_partial(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, K), T.bfloat16),
        P: T.Tensor((4, M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N, BN), 4, threads=128) as (by, bx, branch):
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, BN), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(K // 256, num_stages=2):
                offset = branch * (K // 4) + kg * 64
                T.copy(A[by * BM, offset], a)
                T.copy(W[bx * BN, offset], w)
                T.gemm(a, w, acc, transpose_B=True)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < M and bx * BN + j < N:
                    P[branch, by * BM + i, bx * BN + j] = acc[i, j]

    return hc_prefill_partial


@orin_jit
def hc_projection_finish(M: int, N: int, dynamic_rows: bool = False):
    """Sum in stream order, then retain the FP16 SiLU/BF16 boundary."""
    if any(type(n) is not int or n <= 0 for n in (M, N)):
        raise ValueError("Invalid HC stream finish geometry")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_prefill_finish(
        P: T.Tensor((4, M, N), T.float32),
        C: T.Tensor((M, N), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(M * N, 128), threads=128) as bx:
            total = T.alloc_fragment((128,), T.float32)
            T.clear(total)
            for stream in T.serial(4):
                for i in T.Parallel(128):
                    index = bx * 128 + i
                    if index < M * N:
                        total[i] += P[stream, index // N, index % N]
            for i in T.Parallel(128):
                index = bx * 128 + i
                if index < M * N:
                    rounded = T.cast(total[i], T.float16)
                    v = T.cast(T.cast(T.cast(rounded, T.float32) / 4, T.float16), T.float32)
                    C[index // N, index % N] = T.cast(v / (1 + T.exp(-v)), T.float16)

    return hc_prefill_finish


_HEAD_LAST_ROW_SOURCE = (
    HALF_MATH
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float hc_bf16_bits_to_f32(unsigned short bits) {
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}
__device__ __forceinline__ float hc_dot_f16_bf16_vec8(uint4 a_raw, uint4 w_raw) {
    const __half2* ah = reinterpret_cast<const __half2*>(&a_raw);
    const unsigned short* wb = reinterpret_cast<const unsigned short*>(&w_raw);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 af = __half22float2(ah[i]);
        acc += af.x * hc_bf16_bits_to_f32(wb[2 * i + 0]);
        acc += af.y * hc_bf16_bits_to_f32(wb[2 * i + 1]);
    }
    return acc;
}
__device__ __forceinline__ float hc_head_down_row(
    const void* __restrict__ a_row,
    const void* __restrict__ w_row
) {
    // K = 10240 = 4 branches * 2560 = 4 * 320 uint4 (10 vec8 per lane per branch)
    const int lane = threadIdx.x & 31;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    float total = 0.0f;
    #pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
        float part = 0.0f;
        const int base = branch * 320;
        #pragma unroll
        for (int it = 0; it < 10; ++it) {
            int idx = base + it * 32 + lane;
            part += hc_dot_f16_bf16_vec8(a4[idx], w4[idx]);
        }
        part += __shfl_xor_sync(0xffffffffu, part, 16);
        part += __shfl_xor_sync(0xffffffffu, part, 8);
        part += __shfl_xor_sync(0xffffffffu, part, 4);
        part += __shfl_xor_sync(0xffffffffu, part, 2);
        part += __shfl_xor_sync(0xffffffffu, part, 1);
        total += part;
    }
    return total;
}
__device__ __forceinline__ float hc_head_up_row(
    const void* __restrict__ a_row,
    const void* __restrict__ w_row
) {
    // K = 320 = 40 uint4 (lanes 0..31 load idx 0..31; lanes 0..7 load idx 32..39)
    const int lane = threadIdx.x & 31;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    float part = hc_dot_f16_bf16_vec8(a4[lane], w4[lane]);
    if (lane < 8) {
        part += hc_dot_f16_bf16_vec8(a4[32 + lane], w4[32 + lane]);
    }
    part += __shfl_xor_sync(0xffffffffu, part, 16);
    part += __shfl_xor_sync(0xffffffffu, part, 8);
    part += __shfl_xor_sync(0xffffffffu, part, 4);
    part += __shfl_xor_sync(0xffffffffu, part, 2);
    part += __shfl_xor_sync(0xffffffffu, part, 1);
    return part;
}
"""
)


@orin_jit
def hc_head_last_row_norm(M: int, H: int = 2560, streams: int = 4, eps: float = 1e-6):
    """Exact output_hc_norm on ONLY the final live prefill row (m - 1 -> row 0)."""
    width = 1 << (H - 1).bit_length()
    M = row_count(M, True)

    @T.prim_func
    def main(
        Residual: T.Tensor((M, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        Normed: T.Tensor((M, streams, H), T.float16),
    ):
        with T.Kernel(1, streams, threads=min(256, width)) as (_one, branch):
            row = M - 1
            values = T.alloc_fragment((width,), T.float32)
            square = T.alloc_fragment((width,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            for j in T.Parallel(width, coalesced_width=T.int32(1)):
                values[j] = T.if_then_else(j < H, T.cast(Residual[row, branch, j], T.float32), 0.0)
                square[j] = values[j] * values[j]
            T.reduce_sum(square, total, dim=0)
            inverse = T.rsqrt(total[0] / H + eps)
            for j in T.Parallel(H, coalesced_width=T.int32(1)):
                Normed[0, branch, j] = T.cast(
                    values[j] * inverse * (1.0 + Weight[branch, j]), T.float16
                )

    return main


@orin_jit
def hc_head_last_row_down(M: int, N: int = 320, K: int = 10240, streams: int = 4):
    """Exact output_hc_down + SiLU on ONLY row 0 (staged by hc_head_last_row_norm)."""
    if N % 4 != 0 or K != 10240:
        raise ValueError("Unsupported output_hc_down dimensions")
    M = row_count(M, True)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        W: T.Tensor((N, K), T.bfloat16),
        C: T.Tensor((M, N), T.float16),
    ):
        with T.Kernel(N // 4, 1, threads=128) as (bx, _by):
            T.import_source(_HEAD_LAST_ROW_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = bx * 4 + warp
            dot = T.call_pure_extern(
                "float32",
                "hc_head_down_row",
                T.access_ptr(A[0, 0], "r", K),
                T.access_ptr(W[col, 0], "r", K),
            )
            if lane == 0:
                rounded = T.cast(dot, T.float16)
                v = T.cast(T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32)
                C[0, col] = T.cast(v / (1.0 + T.exp(-v)), T.float16)

    return main


@orin_jit
def hc_head_last_row_up(M: int, N: int = 10240, K: int = 320):
    """Exact output_hc_up on ONLY row 0 (staged by hc_head_last_row_down)."""
    if N % 4 != 0 or K != 320:
        raise ValueError("Unsupported output_hc_up dimensions")
    M = row_count(M, True)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        W: T.Tensor((N, K), T.bfloat16),
        C: T.Tensor((M, N), T.float16),
    ):
        with T.Kernel(N // 4, 1, threads=128) as (bx, _by):
            T.import_source(_HEAD_LAST_ROW_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = bx * 4 + warp
            dot = T.call_pure_extern(
                "float32",
                "hc_head_up_row",
                T.access_ptr(A[0, 0], "r", K),
                T.access_ptr(W[col, 0], "r", K),
            )
            if lane == 0:
                C[0, col] = T.cast(dot, T.float16)

    return main


@orin_jit
def hc_head_last_row_mix(M: int, H: int = 2560, streams: int = 4):
    """Exact output_hc_mix reading row 0 and writing Mixed[m - 1] for logical_gather."""
    M = row_count(M, True)

    @T.prim_func
    def main(
        Normed: T.Tensor((M, streams, H), T.float16),
        Up: T.Tensor((M, streams, H), T.float16),
        Mixed: T.Tensor((M, H), T.float16),
    ):
        with T.Kernel(1, T.ceildiv(H, 256), threads=128) as (_one, block):
            T.import_source(HALF_MATH)
            total = T.alloc_fragment((256,), T.float32)
            T.clear(total)
            for branch in T.serial(streams):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    col = block * 256 + j
                    if col < H:
                        gate = stream_sigmoid(T.cast(Up[0, branch, col], T.float32), "float16")
                        product = T.cast(
                            T.cast(gate, T.float32) * T.cast(Normed[0, branch, col], T.float32),
                            T.float16,
                        )
                        total[j] += T.cast(product, T.float32)
            for j in T.Parallel(256, coalesced_width=T.int32(1)):
                if block * 256 + j < H:
                    Mixed[M - 1, block * 256 + j] = total[j] / streams

    return main
