"""GDN ordinary per-value-head RMSNorm then SiLU gate; SM87 TileLang.

X[M,48,128] FP16/FP32, Z same shape FP16, shared ordinary W[128]
FP16, Y same shape FP16. All arrays contiguous, nonaliasing; eps=1e-6.
FP32 arithmetic throughout; only the final output is rounded to FP16.
"""

import tilelang
import tilelang.language as T

HEADS, WIDTH = 48, 128


@T.macro
def gated_norm_epilogue(x, z, weight, rstd, gate="silu"):
    """Fusion expression after the owner CTA computes full-head FP32 rstd.

    rstd=rsqrt(sum(x.float()**2)/128 + 1e-6). Do not round recurrent
    output/norm/gate intermediates; this expression explicitly rounds Y.
    """
    xf = T.cast(x, T.float32)
    zf = T.cast(z, T.float32)
    wf = T.cast(weight, T.float32)
    sigmoid = 1.0 / (1.0 + T.exp(-zf))
    gated = sigmoid if gate == "sigmoid" else (zf * sigmoid)
    return T.cast(((xf * rstd) * wf) * gated, T.float16)


@tilelang.jit(out_idx=[], execution_backend="nvrtc", target={"kind": "cuda", "arch": "sm_87"})
def _compile_gated_norm(
    M: int | None = None,
    x_dtype: str = "float16",
    heads_per_block: int = 4,
    threads: int = 128,
    heads: int = 48,
    gate: str = "silu",
):
    HEADS = heads
    if type(HEADS) is not int or HEADS <= 0:
        raise ValueError("Invalid GDN value heads")
    if gate not in ("silu", "sigmoid"):
        raise ValueError("Invalid GDN output gate type")
    assert x_dtype in ("float16", "float32")
    assert heads_per_block in (1, 2, 4, 8)
    assert threads in (32, 64, 128, 256)
    assert M is None or M > 0
    rows = T.dynamic("rows") if M is None else M

    @T.prim_func
    def main(
        X: T.Tensor((rows, HEADS, WIDTH), x_dtype),
        Z: T.Tensor((rows, HEADS, WIDTH), T.float16),
        W: T.Tensor((WIDTH,), T.float16),
        Y: T.Tensor((rows, HEADS, WIDTH), T.float16),
    ):
        with T.Kernel(T.ceildiv(rows * HEADS, heads_per_block), threads=threads) as bx:
            values = T.alloc_fragment((heads_per_block, WIDTH), T.float32)
            square = T.alloc_fragment((heads_per_block, WIDTH), T.float32)
            sums = T.alloc_fragment((heads_per_block,), T.float32)
            for h, j in T.Parallel(heads_per_block, WIDTH):
                index = bx * heads_per_block + h
                values[h, j] = 0.0
                if index < rows * HEADS:
                    values[h, j] = T.cast(X[index // HEADS, index % HEADS, j], T.float32)
                square[h, j] = values[h, j] * values[h, j]
            T.reduce_sum(square, sums, dim=1)
            for h, j in T.Parallel(heads_per_block, WIDTH):
                index = bx * heads_per_block + h
                if index < rows * HEADS:
                    rstd = T.rsqrt(sums[h] / WIDTH + 1e-6)
                    Y[index // HEADS, index % HEADS, j] = gated_norm_epilogue(
                        values[h, j], Z[index // HEADS, index % HEADS, j], W[j], rstd, gate
                    )

    return main


_GATED_NORM_QUANT_A8_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_gdn_gated_norm_quant_a8(
    const void* __restrict__ X_v,
    const void* __restrict__ Z_v,
    const void* __restrict__ W_v,
    void* __restrict__ Q_v,
    void* __restrict__ S_v,
    int row,
    int heads,
    int use_sigmoid,
    float* __restrict__ s_max
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = heads * 128;
    const __half* xp = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * stride;
    const __half* zp = static_cast<const __half*>(Z_v) + static_cast<size_t>(row) * stride;
    const __half* wp = static_cast<const __half*>(W_v);
    uint2 wv = *reinterpret_cast<const uint2*>(wp + lane * 4);
    const __half* wh = reinterpret_cast<const __half*>(&wv);
    float wf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __half2float(wh[j]);

    // 4 warps cooperate across `heads` heads (each warp handles heads/4 heads, 4 cols/lane).
    const int heads_per_warp = heads >> 2;
    float yvals[32];
    float mx = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < heads_per_warp) {
            int h = b * 4 + warp;
            int off = h * 128 + lane * 4;
            uint2 xv = *reinterpret_cast<const uint2*>(xp + off);
            uint2 zv = *reinterpret_cast<const uint2*>(zp + off);
            const __half* xh = reinterpret_cast<const __half*>(&xv);
            const __half* zh = reinterpret_cast<const __half*>(&zv);
            float xf[4], zf[4];
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xf[j] = __half2float(xh[j]);
                zf[j] = __half2float(zh[j]);
                sq = fmaf(xf[j], xf[j], sq);
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, mask);
            }
            float rstd = rsqrtf(sq * (1.0f / 128.0f) + 1.0e-6f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float sig = 1.0f / (1.0f + expf(-zf[j]));
                float g = use_sigmoid ? sig : (zf[j] * sig);
                float y = __half2float(__float2half_rn(((xf[j] * rstd) * wf[j]) * g));
                yvals[b * 4 + j] = y;
                mx = fmaxf(mx, fabsf(y));
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
    }
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    float tot = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    __half sc_h = __float2half_rn(
        (tot > 0.0f) ? fmaxf(__fdiv_rn(tot, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    if (tid == 0) static_cast<__half*>(S_v)[row] = sc_h;
    float div = __half2float(sc_h);
    float inv = __fdiv_rn(1.0f, div);
    signed char* qp = static_cast<signed char*>(Q_v) + static_cast<size_t>(row) * stride;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < heads_per_warp) {
            int h = b * 4 + warp;
            int off = h * 128 + lane * 4;
            signed char pq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = yvals[b * 4 + j];
                float ratio = v * inv;
                float r = rintf(ratio);
                if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, div));
                pq[j] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
            }
            *reinterpret_cast<int*>(qp + off) = *reinterpret_cast<const int*>(pq);
        }
    }
}
"""


def gated_norm_quant_a8(
    M: int,
    *,
    heads: int = 32,
    gate: str = "sigmoid",
    dynamic_rows: bool = True,
):
    """Bit-exact fused GDN gated RMSNorm + per-row A8 quantization (eliminates Y DRAM roundtrip)."""
    from kernels.shared.rows import row_count

    if type(M) is not int or M <= 0 or heads % 4 != 0 or heads > 32:
        raise ValueError("Invalid fused GDN gated-norm A8 geometry")
    if gate not in ("silu", "sigmoid"):
        raise ValueError("Invalid GDN output gate type")
    m = row_count(M, dynamic_rows)
    use_sigmoid = 1 if gate == "sigmoid" else 0
    k = heads * WIDTH

    @T.prim_func
    def gated_norm_a8(
        X: T.Tensor((m, heads, WIDTH), T.float16),
        Z: T.Tensor((m, heads, WIDTH), T.float16),
        W: T.Tensor((WIDTH,), T.float16),
        Q: T.Tensor((m, k), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=128) as row:
            T.import_source(_GATED_NORM_QUANT_A8_SOURCE)
            s_max = T.alloc_shared((4,), T.float32)
            T.call_extern(
                "void",
                "orinfer_gdn_gated_norm_quant_a8",
                T.access_ptr(X[0, 0, 0], "r", m * k),
                T.access_ptr(Z[0, 0, 0], "r", m * k),
                T.access_ptr(W[0], "r", WIDTH),
                T.access_ptr(Q[0, 0], "w", m * k),
                T.access_ptr(S[0, 0], "w", m),
                row,
                heads,
                use_sigmoid,
                T.access_ptr(s_max[0], "rw", 4),
            )

    return gated_norm_a8
