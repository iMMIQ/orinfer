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


_HC_UP_VEC_SOURCE = (
    HALF_MATH
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void hc_up_mix_epilogue8(
    const void* __restrict__ res0,
    const void* __restrict__ res1,
    const void* __restrict__ res2,
    const void* __restrict__ res3,
    const void* __restrict__ rnd0,
    const void* __restrict__ rnd1,
    const void* __restrict__ rnd2,
    const void* __restrict__ rnd3,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    float inv0, float inv1, float inv2, float inv3,
    void* __restrict__ out_ptr
) {
    const uint4 r_raw[4] = {
        *reinterpret_cast<const uint4*>(res0),
        *reinterpret_cast<const uint4*>(res1),
        *reinterpret_cast<const uint4*>(res2),
        *reinterpret_cast<const uint4*>(res3),
    };
    const uint4 g_raw[4] = {
        *reinterpret_cast<const uint4*>(rnd0),
        *reinterpret_cast<const uint4*>(rnd1),
        *reinterpret_cast<const uint4*>(rnd2),
        *reinterpret_cast<const uint4*>(rnd3),
    };
    const float* w_ptr[4] = {w0, w1, w2, w3};
    const float invs[4] = {inv0, inv1, inv2, inv3};
    float tot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const __half2* rh = reinterpret_cast<const __half2*>(&r_raw[b]);
        const __half2* gh = reinterpret_cast<const __half2*>(&g_raw[b]);
        const float* wb = w_ptr[b];
        const float iv = invs[b];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rv = __half22float2(rh[i]);
            float2 gv = __half22float2(gh[i]);
            float n0 = __half2float(__float2half(rv.x * iv * (1.0f + wb[2 * i + 0])));
            float n1 = __half2float(__float2half(rv.y * iv * (1.0f + wb[2 * i + 1])));
            float s0 = __half2float(__float2half(orinfer_sigmoid_half(gv.x)));
            float s1 = __half2float(__float2half(orinfer_sigmoid_half(gv.y)));
            tot[2 * i + 0] += __half2float(__float2half(s0 * n0));
            tot[2 * i + 1] += __half2float(__float2half(s1 * n1));
        }
    }
    uint4 out_v;
    __half2* oh = reinterpret_cast<__half2*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        oh[i] = __halves2half2(
            __float2half(tot[2 * i + 0] * 0.25f),
            __float2half(tot[2 * i + 1] * 0.25f)
        );
    }
    *reinterpret_cast<uint4*>(out_ptr) = out_v;
}
"""
)


@orin_jit
def hc_up_mix_prefill_vec(
    M,
    H,
    rank,
    block_m=64,
    block_n=32,
    stages=2,
    threads=128,
    dynamic_rows=True,
    padded_inputs=True,
):
    """Vectorized uint4-epilogue HC prefill up/mix (bit-exact with hc_up_mix_prefill)."""
    if (
        any(type(x) is not int or x <= 0 for x in (M, H, rank, block_m, block_n, stages, threads))
        or block_m not in (32, 64, 128)
        or block_n not in (32, 64)
        or H % block_n
        or rank % 64
        or threads not in (128, 256)
        or (threads * 8) % block_n != 0
    ):
        raise ValueError("Invalid vectorized HC prefill up/mix geometry")
    BM, BN = block_m, block_n
    M = row_count(M, dynamic_rows)
    actual_rows = M
    if padded_inputs:
        M = T.ceildiv(M, BM) * BM
    vecs_per_row = BN // 8
    rows_per_wave = threads // vecs_per_row
    row_iters = BM // rows_per_wave

    @T.prim_func
    def hc_prefill_up_mix_vec(
        A: T.Tensor((M, rank), T.bfloat16),
        W: T.Tensor((4 * H, rank), T.bfloat16),
        Residual: T.Tensor((M, 4, H), T.float16),
        Weight: T.Tensor((4, H), T.float32),
        InvRms: T.Tensor((M, 4), T.float32),
        Out: T.Tensor((actual_rows if padded_inputs else M, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(M, BM), H // BN, threads=threads) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(_HC_UP_VEC_SOURCE)
            tid = T.get_thread_binding()
            a = T.alloc_shared((BM, 64), T.bfloat16)
            w = T.alloc_shared((4 * BN, 64), T.bfloat16)
            acc = T.alloc_fragment((BM, 4 * BN), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            inv = T.alloc_shared((BM, 4), T.float32)
            weight_s = T.alloc_shared((4, BN), T.float32)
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
            T.sync_threads()
            vcol = (tid % vecs_per_row) * 8
            rbase = tid // vecs_per_row
            for it in T.unroll(row_iters):
                r = rbase + it * rows_per_wave
                grow = by * BM + r
                if grow < actual_rows:
                    T.call_extern(
                        "void",
                        "hc_up_mix_epilogue8",
                        T.access_ptr(Residual[grow, 0, bx * BN + vcol], "r", 8),
                        T.access_ptr(Residual[grow, 1, bx * BN + vcol], "r", 8),
                        T.access_ptr(Residual[grow, 2, bx * BN + vcol], "r", 8),
                        T.access_ptr(Residual[grow, 3, bx * BN + vcol], "r", 8),
                        T.access_ptr(rounded[r, 0 * BN + vcol], "r", 8),
                        T.access_ptr(rounded[r, 1 * BN + vcol], "r", 8),
                        T.access_ptr(rounded[r, 2 * BN + vcol], "r", 8),
                        T.access_ptr(rounded[r, 3 * BN + vcol], "r", 8),
                        T.access_ptr(weight_s[0, vcol], "r", 8),
                        T.access_ptr(weight_s[1, vcol], "r", 8),
                        T.access_ptr(weight_s[2, vcol], "r", 8),
                        T.access_ptr(weight_s[3, vcol], "r", 8),
                        inv[r, 0],
                        inv[r, 1],
                        inv[r, 2],
                        inv[r, 3],
                        T.access_ptr(Out[grow, bx * BN + vcol], "w", 8),
                    )

    return hc_prefill_up_mix_vec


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
        not 1 <= M <= 4096
        or H not in (2048, 2560)
        or rank not in (256, 320)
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
__device__ __forceinline__ void hc_moe8_accum(const void* exp_ptr, float prob, float* acc8) {
    uint4 ev = *reinterpret_cast<const uint4*>(exp_ptr);
    const __half* eh = reinterpret_cast<const __half*>(&ev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc8[i] = fmaf(__half2float(eh[i]), prob, acc8[i]);
    }
}
__device__ __forceinline__ void hc_moe8_finish(
    const float* acc8, const void* sh_ptr, float sh_gate, float* blk8
) {
    uint4 sv = *reinterpret_cast<const uint4*>(sh_ptr);
    const __half* sh = reinterpret_cast<const __half*>(&sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        blk8[i] = __half2float(__float2half_rn(acc8[i] + sh_gate * __half2float(sh[i])));
    }
}
__device__ __forceinline__ float hc_moe_comb8_sq_f32(
    const float* blk8, const void* res_p, float gate, void* out_p, float* vals_out
) {
    uint4 rv = *reinterpret_cast<const uint4*>(res_p);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
    __half oh[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half inj = __float2half_rn(blk8[i] * gate);
        __half sum = __float2half_rn(__half2float(rh[i]) + __half2float(inj));
        oh[i] = sum;
        float vf = __half2float(sum);
        vals_out[i] = vf;
        sq = fmaf(vf, vf, sq);
    }
    *reinterpret_cast<uint4*>(out_p) = *reinterpret_cast<const uint4*>(oh);
    return sq;
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def moe_combine_hc_norm_inject_prefill_vec(
    M: int,
    H: int = 2048,
    top_k: int = 8,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Fused prefill MoE combine + 4-stream HC residual inject + next-layer norm/BF16/inject dots.

    1 CTA per row (H/8 threads): reads Expert[top_k] and Shared once, updates Hidden in place
    across all 4 streams, and directly emits next-layer NormedBF, InvRms, and InjPartials
    (eliminating 4*H FP16 residual DRAM re-reads between layers; bit-exact).
    """
    if H not in (2048, 2560) or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid fused prefill MoE+HC combine-norm-inject geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def moe_hc_prefill_combine_norm_inject_vec(
        Expert: T.Tensor((slots, H), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        NormedBF: T.Tensor((m_sym, streams, H), T.bfloat16),
        InvRms: T.Tensor((m_sym, streams), T.float32),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(m_sym, threads=threads) as row:
            T.import_source(_HC_VEC_INJECT_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            w_sq = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
            acc = T.alloc_local((8,), T.float32)
            blk = T.alloc_local((8,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            for i in T.unroll(8):
                acc[i] = 0.0
            for rank in T.serial(top_k):
                sl = SlotMap[row, rank]
                pr = Prob[row, rank]
                if sl >= 0 and sl < slots:
                    T.call_extern(
                        "void",
                        "hc_moe8_accum",
                        T.access_ptr(Expert[sl, col], "r", 8),
                        pr,
                        T.access_ptr(acc[0], "rw", 8),
                    )
            sg = 1.0 / (1.0 + T.exp(-T.cast(SharedGate[row], T.float32)))
            T.call_extern(
                "void",
                "hc_moe8_finish",
                T.access_ptr(acc[0], "r", 8),
                T.access_ptr(Shared[row, col], "r", 8),
                sg,
                T.access_ptr(blk[0], "w", 8),
            )
            for branch in T.serial(streams):
                raw = T.cast(
                    T.cast(T.cast(Inject[row, branch], T.float32) / streams, T.float16), T.float32
                )
                gate = T.cast(
                    T.cast(2.0 * T.cast(stream_sigmoid(raw, "float16"), T.float32), T.float16),
                    T.float32,
                )
                local_sq = T.call_extern(
                    "float32",
                    "hc_moe_comb8_sq_f32",
                    T.access_ptr(blk[0], "r", 8),
                    T.access_ptr(Residual[row, branch, col], "r", 8),
                    gate,
                    T.access_ptr(Output[row, branch, col], "w", 8),
                    T.access_ptr(vals[0], "w", 8),
                )
                ws = T.call_extern("float32", "hc_vec_warp_sum", local_sq)
                if lane == 0:
                    w_sq[warp] = ws
                T.sync_threads()
                tot_sq = T.alloc_local((1,), T.float32)
                tot_sq[0] = 0.0
                for w_idx in T.unroll(warps):
                    tot_sq[0] += w_sq[w_idx]
                inv = T.rsqrt(tot_sq[0] / H + eps)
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
                    d_acc = T.alloc_local((1,), T.float32)
                    d_acc[0] = 0.0
                    for w_idx in T.unroll(warps):
                        d_acc[0] += w_dot[tid, w_idx]
                    InjPartials[row, branch, tid] = d_acc[0]
                T.sync_threads()

    return moe_hc_prefill_combine_norm_inject_vec


@orin_jit
def hc_norm_inject_prefill_vec(
    M: int,
    H: int = 2560,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized H/8-thread HC norm + BF16 store + 4-branch injection partial dots."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid vectorized HC norm-inject dimensions")
    M = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def hc_prefill_norm_inject_vec(
        Residual: T.Tensor((M, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        NormedBF: T.Tensor((M, streams, H), T.bfloat16),
        InvRms: T.Tensor((M, streams), T.float32),
        InjPartials: T.Tensor((M, streams, 4), T.float32),
    ):
        with T.Kernel(streams, M, threads=threads) as (branch, row):
            T.import_source(_HC_VEC_INJECT_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            vals = T.alloc_local((8,), T.float32)
            w_sq = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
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
            tot_sq = T.alloc_local((1,), T.float32)
            tot_sq[0] = 0.0
            for w_idx in T.unroll(warps):
                tot_sq[0] += w_sq[w_idx]
            inv = T.rsqrt(tot_sq[0] / H + eps)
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
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                InjPartials[row, branch, tid] = d_acc[0]

    return hc_prefill_norm_inject_vec


@orin_jit
def hc_combine_norm_inject_prefill_vec(
    M: int,
    H: int = 2560,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized H/8-thread HC combine + norm + BF16 store + 4-branch injection partial dots."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid vectorized HC combine-norm-inject dimensions")
    M = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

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
        with T.Kernel(streams, M, threads=threads) as (branch, row):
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
            w_sq = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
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
            tot_sq = T.alloc_local((1,), T.float32)
            tot_sq[0] = 0.0
            for w_idx in T.unroll(warps):
                tot_sq[0] += w_sq[w_idx]
            inv = T.rsqrt(tot_sq[0] / H + eps)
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
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                InjPartials[row, branch, tid] = d_acc[0]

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
    const void* __restrict__ w_row,
    int K
) {
    // K = 4 * H (e.g. 8192 = 4*256 uint4, or 10240 = 4*320 uint4)
    const int lane = threadIdx.x & 31;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    const int branch_vec = (K >> 2) >> 3;
    const int iters = branch_vec >> 5;
    float total = 0.0f;
    #pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
        float part = 0.0f;
        const int base = branch * branch_vec;
        for (int it = 0; it < iters; ++it) {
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
    const void* __restrict__ w_row,
    int K
) {
    // K = 256 (32 uint4) or 320 (40 uint4)
    const int lane = threadIdx.x & 31;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    const int nvec = K >> 3;
    float part = hc_dot_f16_bf16_vec8(a4[lane], w4[lane]);
    if (32 + lane < nvec) {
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
    if N % 4 != 0 or K not in (8192, 10240):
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
                K,
            )
            if lane == 0:
                rounded = T.cast(dot, T.float16)
                v = T.cast(T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32)
                C[0, col] = T.cast(v / (1.0 + T.exp(-v)), T.float16)

    return main


@orin_jit
def hc_head_last_row_up(M: int, N: int = 10240, K: int = 320):
    """Exact output_hc_up on ONLY row 0 (staged by hc_head_last_row_down)."""
    if N % 4 != 0 or K not in (256, 320):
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
                K,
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
