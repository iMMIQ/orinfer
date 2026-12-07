"""Single-resident W8 (INT8) Hyper-Connection down/up/norm kernels for SM87.

Replaces BF16 input_mix_weight_down [4, rank, H] and input_mix_weight_up [4, H, rank]
with single-resident per-branch/per-row INT8 + FP16 scales (halving HC weight DRAM and
unlocking 2x INT8 Tensor Core TOPS on prefill + vectorized DP4A on decode/verify).
"""

import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.half_math import SOURCE as HALF_MATH, stream_sigmoid
from kernels.cuda.model.hc_prefill import _HC_UP_VEC_SOURCE, _HC_VEC_INJECT_SOURCE


_HC_W8_NORM_SOURCE = (
    _HC_VEC_INJECT_SOURCE
    + r"""
__device__ __forceinline__ float hc_w8_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ float hc_w8_inj_gate(
    const float* __restrict__ inj_partials, int row, int branch
) {
    const size_t base = static_cast<size_t>(row) * 16 + branch;
    float s = inj_partials[base] + inj_partials[base + 4]
            + inj_partials[base + 8] + inj_partials[base + 12];
    __half inj_h = __float2half_rn(s);
    float raw = __half2float(__float2half_rn(__half2float(inj_h) * 0.25f));
    float sig = orinfer_sigmoid_half(raw);
    return __half2float(__float2half_rn(2.0f * __half2float(__float2half_rn(sig))));
}
__device__ __forceinline__ float hc_w8_norm8_and_dot(
    const float* vals, const float* w_p, float inv,
    const void* inj_w0, const void* inj_w1, const void* inj_w2, const void* inj_w3,
    float* normed_out, float* dot4
) {
    float4 w0 = *reinterpret_cast<const float4*>(w_p);
    float4 w1 = *reinterpret_cast<const float4*>(w_p + 4);
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float bff[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half h = __float2half_rn(vals[i] * inv * (1.0f + wf[i]));
        float hf = __half2float(h);
        normed_out[i] = hf;
        lmax = fmaxf(lmax, fabsf(hf));
        unsigned short hb;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hb) : "f"(hf));
        bff[i] = __uint_as_float(static_cast<unsigned>(hb) << 16);
    }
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
    return lmax;
}
__device__ __forceinline__ float hc_w8_norm8_f16(
    const float* vals, const float* w_p, float inv, void* normed_f16_dst, float* normed_out
) {
    float4 w0 = *reinterpret_cast<const float4*>(w_p);
    float4 w1 = *reinterpret_cast<const float4*>(w_p + 4);
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __half nh[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half h = __float2half_rn(vals[i] * inv * (1.0f + wf[i]));
        nh[i] = h;
        float hf = __half2float(h);
        normed_out[i] = hf;
        lmax = fmaxf(lmax, fabsf(hf));
    }
    *reinterpret_cast<uint4*>(normed_f16_dst) = *reinterpret_cast<const uint4*>(nh);
    return lmax;
}
__device__ __forceinline__ float hc_w8_norm8_f16_and_dot(
    const float* vals, const float* w_p, float inv,
    const void* inj_w0, const void* inj_w1, const void* inj_w2, const void* inj_w3,
    void* normed_f16_dst, float* normed_out, float* dot4
) {
    float4 w0 = *reinterpret_cast<const float4*>(w_p);
    float4 w1 = *reinterpret_cast<const float4*>(w_p + 4);
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    __half nh[8];
    float bff[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half h = __float2half_rn(vals[i] * inv * (1.0f + wf[i]));
        nh[i] = h;
        float hf = __half2float(h);
        normed_out[i] = hf;
        lmax = fmaxf(lmax, fabsf(hf));
        unsigned short hb;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hb) : "f"(hf));
        bff[i] = __uint_as_float(static_cast<unsigned>(hb) << 16);
    }
    *reinterpret_cast<uint4*>(normed_f16_dst) = *reinterpret_cast<const uint4*>(nh);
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
    return lmax;
}
__device__ __forceinline__ void hc_w8_quant8_store(
    const float* normed, float inv_s, void* dst_i8
) {
    signed char q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float r = rintf(normed[i] * inv_s);
        q[i] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
    }
    *reinterpret_cast<uint2*>(dst_i8) = *reinterpret_cast<const uint2*>(q);
}
"""
)


_HC_W8_REDUCE_QUANT_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void hc_down_red_q256(
    const float* __restrict__ Partials,
    int total_splits, int m_sym, int row,
    signed char* __restrict__ OutQ,
    void* __restrict__ OutS_v
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float s = 0.0f;
    for (int sp = 0; sp < total_splits; ++sp) {
        s += Partials[(static_cast<size_t>(sp) * m_sym + row) * 256 + tid];
    }
    __half rounded = __float2half_rn(s);
    float v = __half2float(__float2half_rn(__half2float(rounded) * 0.25f));
    float act = __half2float(__float2half_rn(v / (1.0f + expf(-v))));
    float mx = fabsf(act);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    __shared__ float wmax[8];
    if (lane == 0) wmax[warp] = mx;
    __syncthreads();
    float rmax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, wmax[w]);
    __half sc_h = __float2half_rn((rmax > 0.0f) ? fmaxf(rmax / 127.0f, 5.960464477539063e-8f) : 1.0f);
    if (tid == 0) static_cast<__half*>(OutS_v)[row] = sc_h;
    float inv_s = 1.0f / __half2float(sc_h);
    int q = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, rintf(act * inv_s))));
    OutQ[static_cast<size_t>(row) * 256 + tid] = static_cast<signed char>(q);
}
"""


@orin_jit
def hc_down_w8_tc_decode(
    M: int,
    rank: int = 256,
    H: int = 2048,
    *,
    splits_per_branch: int = 1,
    block_m: int = 16,
    block_n: int = 32,
    block_k: int = 128,
    stages: int = 3,
    threads: int = 64,
    dynamic_rows: bool = True,
):
    """INT8 Tensor Core split-K HC down -> FP32 Partials[4 * splits_per_branch, M, rank]."""
    k_chunk = H // splits_per_branch
    if H % splits_per_branch or k_chunk % block_k or rank % block_n:
        raise ValueError("Invalid W8 TC HC down decode geometry")
    total_splits = 4 * splits_per_branch
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, 4 * H), T.int8),
        AS: T.Tensor((m_sym, 4), T.float16),
        W: T.Tensor((4 * rank, H), T.int8),
        WS: T.Tensor((4, rank), T.float16),
        Partials: T.Tensor((total_splits, m_sym, rank), T.float32),
    ):
        with T.Kernel(
            rank // block_n, total_splits, T.ceildiv(m_sym, block_m), threads=threads
        ) as (bx, sp, by):
            branch = sp // splits_per_branch
            sub = sp % splits_per_branch
            k_base = sub * k_chunk
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            ts = T.alloc_fragment((block_m,), T.float32)
            ws = T.alloc_fragment((block_n,), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(k_chunk // block_k, num_stages=stages):
                T.copy(A[by * block_m, branch * H + k_base + kg * block_k], a)
                T.copy(W[branch * rank + bx * block_n, k_base + kg * block_k], w)
                T.gemm(a, w, acc, transpose_B=True)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(AS[T.min(by * block_m + i, m_sym - 1), branch], T.float32),
                    0.0,
                )
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WS[branch, bx * block_n + j], T.float32)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    Partials[sp, by * block_m + i, bx * block_n + j] = T.cast(
                        acc[i, j], T.float32
                    ) * (ts[i] * ws[j])

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_down_reduce_quant_w8(
    M: int, total_splits: int = 4, rank: int = 256, dynamic_rows: bool = True
):
    """Reduce HC down FP32 partials + /4 + SiLU + per-row A8 quantization for M=1..32."""
    if rank != 256 or total_splits <= 0:
        raise ValueError("Invalid W8 HC down reduce-quant geometry")
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        Partials: T.Tensor((total_splits, m_sym, rank), T.float32),
        OutQ: T.Tensor((m_sym, rank), T.int8),
        OutS: T.Tensor((m_sym,), T.float16),
    ):
        with T.Kernel(m_sym, threads=256) as row:
            T.import_source(_HC_W8_REDUCE_QUANT_SOURCE)
            T.call_extern(
                "void",
                "hc_down_red_q256",
                T.access_ptr(Partials[0, 0, 0], "r", total_splits * m_sym * rank),
                total_splits,
                m_sym,
                row,
                T.access_ptr(OutQ[0, 0], "w", m_sym * rank),
                T.access_ptr(OutS[0], "w", m_sym),
            )

    return main


@orin_jit
def hc_up_w8_tc_decode(
    M: int,
    H: int = 2048,
    rank: int = 256,
    *,
    block_m: int = 16,
    block_n: int = 32,
    block_k: int = 256,
    stages: int = 1,
    threads: int = 128,
    dynamic_rows: bool = True,
):
    """INT8 Tensor Core HC up + sigmoid stream mix reading DownQ/DownS for M=1..32."""
    if rank % block_k or H % block_n:
        raise ValueError("Invalid W8 TC HC up decode geometry")
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        DownQ: T.Tensor((m_sym, rank), T.int8),
        DownS: T.Tensor((m_sym,), T.float16),
        W: T.Tensor((4 * H, rank), T.int8),
        WS: T.Tensor((4 * H,), T.float16),
        Normed: T.Tensor((m_sym, 4, H), T.float16),
        Out: T.Tensor((m_sym, H), T.float16),
    ):
        with T.Kernel(H // block_n, T.ceildiv(m_sym, block_m), threads=threads) as (bx, by):
            T.import_source(HALF_MATH)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((4 * block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, 4 * block_n), T.int32)
            a_s = T.alloc_fragment((block_m,), T.float32)
            ws_f = T.alloc_fragment((4 * block_n,), T.float32)
            gates = T.alloc_shared((block_m, 4 * block_n), T.float16)
            total = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(rank // block_k, num_stages=stages):
                T.copy(DownQ[by * block_m, kg * block_k], a)
                for b in T.unroll(4):
                    T.copy(
                        W[b * H + bx * block_n, kg * block_k], w[b * block_n : (b + 1) * block_n, :]
                    )
                T.gemm(a, w, acc, transpose_B=True)
            for i in T.Parallel(block_m):
                a_s[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(DownS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            for j in T.Parallel(4 * block_n):
                ws_f[j] = T.cast(WS[(j // block_n) * H + bx * block_n + (j % block_n)], T.float32)
            for i, j in T.Parallel(block_m, 4 * block_n):
                gates[i, j] = T.cast(T.cast(acc[i, j], T.float32) * (a_s[i] * ws_f[j]), T.float16)
            T.clear(total)
            for b in T.serial(4):
                for i, j in T.Parallel(block_m, block_n):
                    if by * block_m + i < m_sym:
                        g = stream_sigmoid(T.cast(gates[i, b * block_n + j], T.float32), "float16")
                        nrm = Normed[by * block_m + i, b, bx * block_n + j]
                        prod = T.cast(T.cast(g, T.float32) * T.cast(nrm, T.float32), T.float16)
                        total[i, j] += T.cast(prod, T.float32)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    Out[by * block_m + i, bx * block_n + j] = T.cast(total[i, j] * 0.25, T.float16)

    return main


@orin_jit
def hc_down_w8_prefill(
    M: int,
    rank: int = 256,
    H: int = 2048,
    *,
    block_m: int = 64,
    block_k: int = 128,
    stages: int = 2,
    threads: int = 256,
    dynamic_rows: bool = True,
    padded_inputs: bool = True,
):
    """INT8 Tensor Core HC down projection + /4 + SiLU + per-row A8 quantization for prefill.

    Emits OutQ[M, rank] (int8) and OutS[M] (float16), consumed directly by single-scale
    hc_up_w8_prefill without register spilling or extra quantization pass.
    """
    if H % block_k or rank != 256:
        raise ValueError("Invalid W8 HC down prefill geometry")
    m_sym = row_count(M, dynamic_rows)
    actual_rows = m_sym
    m_in = T.ceildiv(m_sym, block_m) * block_m if padded_inputs else m_sym

    @T.prim_func
    def main(
        A: T.Tensor((m_in, 4 * H), T.int8),
        AS: T.Tensor((m_in, 4), T.float16),
        W: T.Tensor((4 * rank, H), T.int8),
        WS: T.Tensor((4, rank), T.float16),
        OutQ: T.Tensor((actual_rows, rank), T.int8),
        OutS: T.Tensor((actual_rows,), T.float16),
    ):
        with T.Kernel(T.ceildiv(actual_rows, block_m), threads=threads) as by:
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((rank, block_k), T.int8)
            acc = T.alloc_fragment((block_m, rank), T.int32)
            total = T.alloc_fragment((block_m, rank), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            ws = T.alloc_fragment((rank,), T.float32)
            row_max = T.alloc_fragment((block_m,), T.float32)
            inv_s = T.alloc_fragment((block_m,), T.float32)
            T.clear(total)
            for branch in T.serial(4):
                T.clear(acc)
                for kg in T.Pipelined(H // block_k, num_stages=stages):
                    T.copy(A[by * block_m, branch * H + kg * block_k], a)
                    T.copy(W[branch * rank, kg * block_k], w)
                    T.gemm(a, w, acc, transpose_B=True)
                for i in T.Parallel(block_m):
                    if padded_inputs:
                        ts[i] = T.cast(AS[by * block_m + i, branch], T.float32)
                    else:
                        ts[i] = T.if_then_else(
                            by * block_m + i < actual_rows,
                            T.cast(AS[T.min(by * block_m + i, actual_rows - 1), branch], T.float32),
                            0.0,
                        )
                for j in T.Parallel(rank):
                    ws[j] = T.cast(WS[branch, j], T.float32)
                for i, j in T.Parallel(block_m, rank):
                    total[i, j] += T.cast(acc[i, j], T.float32) * (ts[i] * ws[j])
            for i, j in T.Parallel(block_m, rank):
                rounded = T.cast(total[i, j], T.float16)
                v = T.cast(T.cast(T.cast(rounded, T.float32) * 0.25, T.float16), T.float32)
                total[i, j] = T.cast(T.cast(v / (1.0 + T.exp(-v)), T.float16), T.float32)
            T.reduce_absmax(total, row_max, dim=1)
            for i in T.Parallel(block_m):
                sc = T.if_then_else(
                    row_max[i] > 0.0,
                    T.max(row_max[i] / 127.0, 5.960464477539063e-8),
                    1.0,
                )
                sc_h = T.cast(sc, T.float16)
                if by * block_m + i < actual_rows:
                    OutS[by * block_m + i] = sc_h
                inv_s[i] = 1.0 / T.cast(sc_h, T.float32)
            for i, j in T.Parallel(block_m, rank):
                if by * block_m + i < actual_rows:
                    q = T.round(total[i, j] * inv_s[i])
                    OutQ[by * block_m + i, j] = T.cast(T.max(-127.0, T.min(127.0, q)), T.int8)

    return main


@orin_jit
def hc_up_w8_prefill(
    M: int,
    H: int = 2048,
    rank: int = 256,
    *,
    block_m: int = 64,
    block_n: int = 32,
    block_k: int = 128,
    stages: int = 2,
    threads: int = 128,
    dynamic_rows: bool = True,
    padded_inputs: bool = True,
):
    """Single-scale INT8 Tensor Core HC up projection + fused uint4 sigmoid-norm-mix (M >= 33)."""
    if (
        rank % block_k
        or block_k not in (64, 128)
        or H % block_n
        or block_n not in (32, 64)
        or threads != 128
    ):
        raise ValueError("Invalid W8 HC up prefill geometry")
    BM, BN, BK = block_m, block_n, block_k
    m_sym = row_count(M, dynamic_rows)
    actual_rows = m_sym
    m_in = T.ceildiv(m_sym, BM) * BM if padded_inputs else m_sym
    vecs_per_row = BN // 8
    rows_per_wave = threads // vecs_per_row
    row_iters = BM // rows_per_wave

    @T.prim_func
    def main(
        DownQ: T.Tensor((m_in, rank), T.int8),
        DownS: T.Tensor((m_in,), T.float16),
        W: T.Tensor((4 * H, rank), T.int8),
        WS: T.Tensor((4 * H,), T.float16),
        Residual: T.Tensor((m_in, 4, H), T.float16),
        Weight: T.Tensor((4, H), T.float32),
        InvRms: T.Tensor((m_in, 4), T.float32),
        Out: T.Tensor((actual_rows, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(actual_rows, BM), H // BN, threads=threads) as (by, bx):
            T.use_swizzle(panel_size=8)
            T.import_source(_HC_UP_VEC_SOURCE)
            tid = T.get_thread_binding()
            a = T.alloc_shared((BM, BK), T.int8)
            w = T.alloc_shared((4 * BN, BK), T.int8)
            acc = T.alloc_fragment((BM, 4 * BN), T.int32)
            a_s = T.alloc_fragment((BM,), T.float32)
            ws_f = T.alloc_fragment((4 * BN,), T.float32)
            rounded = T.alloc_shared((BM, 4 * BN), T.float16)
            inv = T.alloc_shared((BM, 4), T.float32)
            weight_s = T.alloc_shared((4, BN), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(rank // BK, num_stages=stages):
                T.copy(DownQ[by * BM, kg * BK], a)
                for b in T.unroll(4):
                    T.copy(W[b * H + bx * BN, kg * BK], w[b * BN : (b + 1) * BN, :])
                T.gemm(a, w, acc, transpose_B=True)
            for i in T.Parallel(BM):
                if padded_inputs:
                    a_s[i] = T.cast(DownS[by * BM + i], T.float32)
                else:
                    a_s[i] = T.if_then_else(
                        by * BM + i < actual_rows,
                        T.cast(DownS[T.min(by * BM + i, actual_rows - 1)], T.float32),
                        0.0,
                    )
            for j in T.Parallel(4 * BN):
                ws_f[j] = T.cast(WS[(j // BN) * H + bx * BN + (j % BN)], T.float32)
            for i, j in T.Parallel(BM, 4 * BN):
                rounded[i, j] = T.cast(T.cast(acc[i, j], T.float32) * (a_s[i] * ws_f[j]), T.float16)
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

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_norm_w8_decode(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized HC norm emitting FP16 Normed + INT8 NormedA8 + FP16 NormedAS for M=1..32."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC norm decode geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            w_buf = T.alloc_shared((warps,), T.float32)
            local_sq = T.call_extern(
                "float32",
                "hc_load_vec8_sq",
                T.access_ptr(Residual[row, branch, col], "r", 8),
                T.access_ptr(vals[0], "w", 8),
            )
            ws = T.call_extern("float32", "hc_vec_warp_sum", local_sq)
            if lane == 0:
                w_buf[warp] = ws
            T.sync_threads()
            tot_sq = T.alloc_local((1,), T.float32)
            tot_sq[0] = 0.0
            for w_idx in T.unroll(warps):
                tot_sq[0] += w_buf[w_idx]
            inv = T.rsqrt(tot_sq[0] / H + eps)
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            T.sync_threads()
            if lane == 0:
                w_buf[warp] = wm
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_buf[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_combine_norm_w8_decode(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized HC combine + norm emitting FP16 Normed + INT8 NormedA8 + FP16 NormedAS for M=1..32."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC combine-norm decode geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Block: T.Tensor((m_sym, H), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            raw = T.cast(
                T.cast(T.cast(Inject[row, branch], T.float32) / streams, T.float16), T.float32
            )
            gate = T.cast(
                T.cast(2.0 * T.cast(stream_sigmoid(raw, "float16"), T.float32), T.float16),
                T.float32,
            )
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            w_buf = T.alloc_shared((warps,), T.float32)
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
                w_buf[warp] = ws
            T.sync_threads()
            tot_sq = T.alloc_local((1,), T.float32)
            tot_sq[0] = 0.0
            for w_idx in T.unroll(warps):
                tot_sq[0] += w_buf[w_idx]
            inv = T.rsqrt(tot_sq[0] / H + eps)
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            T.sync_threads()
            if lane == 0:
                w_buf[warp] = wm
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_buf[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def moe_combine_hc_norm_w8_decode(
    M: int,
    H: int = 2048,
    top_k: int = 8,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Fused MoE combine + HC inject + next-layer FP16/INT8 norm for decode/verify M=1..32."""
    if H not in (2048, 2560) or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 MoE+HC combine-norm decode geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Expert: T.Tensor((slots, H), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            w_buf = T.alloc_shared((warps,), T.float32)
            acc = T.alloc_local((8,), T.float32)
            blk = T.alloc_local((8,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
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
                w_buf[warp] = ws
            T.sync_threads()
            tot_sq = T.alloc_local((1,), T.float32)
            tot_sq[0] = 0.0
            for w_idx in T.unroll(warps):
                tot_sq[0] += w_buf[w_idx]
            inv = T.rsqrt(tot_sq[0] / H + eps)
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            T.sync_threads()
            if lane == 0:
                w_buf[warp] = wm
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_buf[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_norm_inject_w8_decode(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """4*M CTA fused HC norm + FP16 Normed + INT8 NormedA8/AS + NextInjPartials (M=1..32)."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC norm-inject decode geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        NextInjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            dot4 = T.alloc_local((4,), T.float32)
            for o in T.unroll(4):
                dot4[o] = 0.0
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
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            if lane == 0:
                w_max[warp] = wm
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_max[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )
            if tid < 4:
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                NextInjPartials[row, branch, tid] = d_acc[0]

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_combine_norm_inject_w8_decode(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """4*M CTA fused HC combine (from InjPartials) + norm + FP16/INT8 + NextInjPartials (M=1..32)."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC combine-norm-inject decode geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Block: T.Tensor((m_sym, H), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        NextInjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            gate = T.call_extern(
                "float32",
                "hc_w8_inj_gate",
                T.access_ptr(InjPartials[0, 0, 0], "r", m_sym * streams * 4),
                row,
                branch,
            )
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            dot4 = T.alloc_local((4,), T.float32)
            for o in T.unroll(4):
                dot4[o] = 0.0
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
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            if lane == 0:
                w_max[warp] = wm
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_max[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )
            if tid < 4:
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                NextInjPartials[row, branch, tid] = d_acc[0]

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def moe_combine_hc_norm_inject_w8_decode(
    M: int,
    H: int = 2048,
    top_k: int = 8,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """4*M CTA fused MoE combine + HC inject (from InjPartials) + next-layer norm + NextInjPartials (M=1..32)."""
    if H not in (2048, 2560) or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 MoE+HC combine-norm-inject decode geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Expert: T.Tensor((slots, H), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        NextInjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
            acc = T.alloc_local((8,), T.float32)
            blk = T.alloc_local((8,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            dot4 = T.alloc_local((4,), T.float32)
            for i in T.unroll(8):
                acc[i] = 0.0
            for o in T.unroll(4):
                dot4[o] = 0.0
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
            gate = T.call_extern(
                "float32",
                "hc_w8_inj_gate",
                T.access_ptr(InjPartials[0, 0, 0], "r", m_sym * streams * 4),
                row,
                branch,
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
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_f16_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(Normed[row, branch, col], "w", 8),
                T.access_ptr(nvals[0], "w", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            if lane == 0:
                w_max[warp] = wm
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_max[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )
            if tid < 4:
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                NextInjPartials[row, branch, tid] = d_acc[0]

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_norm_inject_w8_prefill(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized HC norm + INT8 NormedA8/NormedAS + InvRms + 4-branch injection partial dots."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC norm-inject prefill geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        InvRms: T.Tensor((m_sym, streams), T.float32),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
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
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(nvals[0], "w", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            if lane == 0:
                w_max[warp] = wm
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_max[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )
            if tid < 4:
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                InjPartials[row, branch, tid] = d_acc[0]

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def hc_combine_norm_inject_w8_prefill(
    M: int,
    H: int = 2048,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Vectorized HC combine + norm + INT8 NormedA8/NormedAS + InvRms + 4-branch injection dots."""
    if H not in (2048, 2560) or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 HC combine-norm-inject prefill geometry")
    m_sym = row_count(M, dynamic_rows)
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Block: T.Tensor((m_sym, H), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        InvRms: T.Tensor((m_sym, streams), T.float32),
        NextInjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(streams, m_sym, threads=threads) as (branch, row):
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            gate = T.call_extern(
                "float32",
                "hc_w8_inj_gate",
                T.access_ptr(InjPartials[0, 0, 0], "r", m_sym * streams * 4),
                row,
                branch,
            )
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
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
            lmax = T.call_extern(
                "float32",
                "hc_w8_norm8_and_dot",
                T.access_ptr(vals[0], "r", 8),
                T.access_ptr(Weight[branch, col], "r", 8),
                inv,
                T.access_ptr(InjWeight[0, branch, col], "r", 8),
                T.access_ptr(InjWeight[1, branch, col], "r", 8),
                T.access_ptr(InjWeight[2, branch, col], "r", 8),
                T.access_ptr(InjWeight[3, branch, col], "r", 8),
                T.access_ptr(nvals[0], "w", 8),
                T.access_ptr(dot4[0], "rw", 4),
            )
            wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
            if lane == 0:
                w_max[warp] = wm
            for o in T.unroll(4):
                wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                if lane == 0:
                    w_dot[o, warp] = wd
            T.sync_threads()
            rmax = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            for w_idx in T.unroll(warps):
                rmax[0] = T.max(rmax[0], w_max[w_idx])
            sc = T.if_then_else(rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0)
            sc_h = T.cast(sc, T.float16)
            if tid == 0:
                NormedAS[row, branch] = sc_h
            inv_s = 1.0 / T.cast(sc_h, T.float32)
            T.call_extern(
                "void",
                "hc_w8_quant8_store",
                T.access_ptr(nvals[0], "r", 8),
                inv_s,
                T.access_ptr(NormedA8[row, branch, col], "w", 8),
            )
            if tid < 4:
                d_acc = T.alloc_local((1,), T.float32)
                d_acc[0] = 0.0
                for w_idx in T.unroll(warps):
                    d_acc[0] += w_dot[tid, w_idx]
                NextInjPartials[row, branch, tid] = d_acc[0]

    return main


@orin_jit(
    pass_configs={"tl.disable_thread_storage_sync": True, "tl.disable_shared_memory_reuse": True}
)
def moe_combine_hc_norm_inject_w8_prefill(
    M: int,
    H: int = 2048,
    top_k: int = 8,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Fused prefill MoE combine + HC inject (from InjPartials) + next-layer INT8 NormedA8/AS + InvRms + NextInjPartials."""
    if H not in (2048, 2560) or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid W8 MoE+HC combine-norm-inject prefill geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k
    threads = H // 8
    warps = threads // 32

    @T.prim_func
    def main(
        Expert: T.Tensor((slots, H), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        InjPartials: T.Tensor((m_sym, streams, 4), T.float32),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((4, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        NormedA8: T.Tensor((m_sym, streams, H), T.int8),
        NormedAS: T.Tensor((m_sym, streams), T.float16),
        InvRms: T.Tensor((m_sym, streams), T.float32),
        NextInjPartials: T.Tensor((m_sym, streams, 4), T.float32),
    ):
        with T.Kernel(m_sym, threads=threads) as row:
            T.import_source(_HC_W8_NORM_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            w_sq = T.alloc_shared((warps,), T.float32)
            w_max = T.alloc_shared((warps,), T.float32)
            w_dot = T.alloc_shared((4, warps), T.float32)
            acc = T.alloc_local((8,), T.float32)
            blk = T.alloc_local((8,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            nvals = T.alloc_local((8,), T.float32)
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
                gate = T.call_extern(
                    "float32",
                    "hc_w8_inj_gate",
                    T.access_ptr(InjPartials[0, 0, 0], "r", m_sym * streams * 4),
                    row,
                    branch,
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
                lmax = T.call_extern(
                    "float32",
                    "hc_w8_norm8_and_dot",
                    T.access_ptr(vals[0], "r", 8),
                    T.access_ptr(Weight[branch, col], "r", 8),
                    inv,
                    T.access_ptr(InjWeight[0, branch, col], "r", 8),
                    T.access_ptr(InjWeight[1, branch, col], "r", 8),
                    T.access_ptr(InjWeight[2, branch, col], "r", 8),
                    T.access_ptr(InjWeight[3, branch, col], "r", 8),
                    T.access_ptr(nvals[0], "w", 8),
                    T.access_ptr(dot4[0], "rw", 4),
                )
                wm = T.call_extern("float32", "hc_w8_warp_max", lmax)
                if lane == 0:
                    w_max[warp] = wm
                for o in T.unroll(4):
                    wd = T.call_extern("float32", "hc_vec_warp_sum", dot4[o])
                    if lane == 0:
                        w_dot[o, warp] = wd
                T.sync_threads()
                rmax = T.alloc_local((1,), T.float32)
                rmax[0] = 0.0
                for w_idx in T.unroll(warps):
                    rmax[0] = T.max(rmax[0], w_max[w_idx])
                sc = T.if_then_else(
                    rmax[0] > 0.0, T.max(rmax[0] / 127.0, 5.960464477539063e-8), 1.0
                )
                sc_h = T.cast(sc, T.float16)
                if tid == 0:
                    NormedAS[row, branch] = sc_h
                inv_s = 1.0 / T.cast(sc_h, T.float32)
                T.call_extern(
                    "void",
                    "hc_w8_quant8_store",
                    T.access_ptr(nvals[0], "r", 8),
                    inv_s,
                    T.access_ptr(NormedA8[row, branch, col], "w", 8),
                )
                if tid < 4:
                    d_acc = T.alloc_local((1,), T.float32)
                    d_acc[0] = 0.0
                    for w_idx in T.unroll(warps):
                        d_acc[0] += w_dot[tid, w_idx]
                    NextInjPartials[row, branch, tid] = d_acc[0]
                T.sync_threads()

    return main
