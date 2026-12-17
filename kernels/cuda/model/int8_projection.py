"""Shared row-scaled dense INT8 projections for model adapters.

Only the final INT32 accumulator is rescaled. Weights remain stored INT8,
including the output head; no persistent FP16 or expanded expert copy exists.
"""

import tilelang.language as T

from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.integer_core import dp4a, rescale, tensor_core_tiles, tile_coordinates


@orin_jit
def int8_projection(
    M: int,
    N: int,
    K: int,
    output_dtype: str = "float16",
    block_m: int = 16,
    block_n: int = 64,
    block_k: int = 64,
    group_m: int = 0,
    dynamic_rows: bool = False,
    output_stride: int | None = None,
    tail_m: int = 0,
    cache_scales: bool = False,
    threads: int = 128,
    stages: int = 2,
    split_n: int = 0,
):
    if any(type(v) is not int or v <= 0 for v in (M, N, K)) or K % 64 or K * 128 * 128 > 2**31 - 1:
        raise ValueError("Invalid INT8 projection geometry")
    if output_dtype not in ("float16", "float32"):
        raise ValueError("Invalid INT8 projection output dtype")
    if block_m not in (16, 32, 64, 128, 256):
        raise ValueError("Invalid INT8 row tile")
    if block_n not in (64, 128) or block_k not in (64, 128) or K % block_k:
        raise ValueError("Invalid INT8 column/reduction tile")
    if type(cache_scales) is not bool:
        raise ValueError("Invalid INT8 scale-cache choice")
    if type(group_m) is not int or group_m not in (0, 1, 2, 4, 8):
        raise ValueError("Invalid INT8 row grouping")
    if threads not in (128, 256):
        raise ValueError("Invalid INT8 thread count")
    if stages not in (1, 2, 3, 4):
        raise ValueError("Invalid INT8 pipeline stages")
    M = row_count(M, dynamic_rows)
    stride = N if output_stride is None else output_stride
    if type(stride) is not int or stride < N:
        raise ValueError("INT8 output stride must contain the complete output row")
    nt = (N + block_n - 1) // block_n
    mt, project = tensor_core_tiles(
        M,
        N,
        K,
        block_m,
        block_n,
        block_k,
        stages=stages,
        tail_m=tail_m,
        cache_scales=cache_scales,
        split_n=split_n,
    )

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((M, K), T.int8),
            Weight: T.Tensor((N, K), T.int8),
            WeightScale: T.Tensor((N,), T.float16),
            TokenScale: T.Tensor((M,), T.float16),
            Out1: T.Tensor((M, split_n), output_dtype),
            Out2: T.Tensor((M, N - split_n), output_dtype),
        ):
            with T.Kernel(mt * nt, threads=threads) as pid:
                by, bx = tile_coordinates(pid, mt, nt, group_m)
                project(A, Weight, Weight, WeightScale, WeightScale, TokenScale, Out1, Out2, by, bx)

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.int8),
        Weight: T.Tensor((N, K), T.int8),
        WeightScale: T.Tensor((N,), T.float16),
        TokenScale: T.Tensor((M,), T.float16),
        Output: T.Tensor((M, stride), output_dtype),
    ):
        with T.Kernel(mt * nt, threads=threads) as pid:
            by, bx = tile_coordinates(pid, mt, nt, group_m)
            project(A, Weight, Weight, WeightScale, WeightScale, TokenScale, Output, by, bx)

    return main


@orin_jit
def int8_small_projection(
    M: int,
    N: int,
    K: int,
    output_dtype: str = "float16",
    dynamic_rows: bool = False,
    block_m: int | None = None,
    block_n: int = 4,
    output_stride: int | None = None,
):
    """Row-tiled DP4A projections; packed views alias the original INT8.

    Each warp reduces one output, reusing its weight words across four token
    rows. INT32 accumulation is exact; rescaling keeps the Tensor Core path's
    FP32 multiply order and final output rounding.
    """
    if any(type(v) is not int or v <= 0 for v in (M, N, K)) or K % 128 or K * 128 * 128 > 2**31 - 1:
        raise ValueError("Invalid small INT8 projection geometry")
    if output_dtype not in ("float16", "float32"):
        raise ValueError("Invalid small INT8 projection output dtype")
    bm, bn = min(M, 4) if block_m is None else block_m, block_n
    if not 1 <= bm <= 8 or bn not in (4, 8, 16):
        raise ValueError("Invalid INT8 DP4A tile")
    M = row_count(M, dynamic_rows)
    stride = N if output_stride is None else output_stride
    if type(stride) is not int or stride < N:
        raise ValueError("INT8 output stride must contain the complete output row")

    project = dp4a(M, N, K, bm, bn)

    @T.prim_func
    def main(
        A: T.Tensor((M, K // 4), T.int32),
        Weight: T.Tensor((N, K // 4), T.int32),
        WeightScale: T.Tensor((N,), T.float16),
        TokenScale: T.Tensor((M,), T.float16),
        Output: T.Tensor((M, stride), output_dtype),
    ):
        with T.Kernel(T.ceildiv(M, bm), T.ceildiv(N, bn), threads=128) as (by, bx):
            project(A, Weight, Weight, WeightScale, WeightScale, TokenScale, Output, by, bx)

    return main


@orin_jit
def int8_projection_swiz(
    M: int,
    N: int,
    K: int,
    output_dtype: str = "float16",
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 128,
    stages: int = 2,
    group_m: int = 4,
    threads: int = 128,
    dynamic_rows: bool = True,
    split_n: int = 0,
):
    """Direct TileLang-swizzled pipelined W8A8 INT8 Tensor Core GEMM (bit-exact with int8_projection)."""
    if (
        any(type(v) is not int or v <= 0 for v in (M, N, K))
        or block_m not in (64, 128)
        or block_n not in (64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % block_k
        or stages not in (2, 3, 4)
        or group_m not in (1, 2, 4, 8)
        or threads not in (128, 256)
        or output_dtype not in ("float16", "float32")
    ):
        raise ValueError("Invalid swizzled INT8 projection tile")
    if split_n and (split_n <= 0 or split_n >= N or split_n % block_n):
        raise ValueError("Invalid swizzled INT8 split_n boundary")
    m_sym = row_count(M, dynamic_rows)
    tiles_m = T.ceildiv(m_sym, block_m)
    tiles_n = N // block_n

    @T.macro
    def _body(A, Weight, WeightScale, TokenScale, Out1, Out2):
        with T.Kernel(tiles_m * tiles_n, threads=threads) as pid:
            by, bx = tile_coordinates(pid, tiles_m, tiles_n, group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            ws = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WeightScale[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(TokenScale[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(Weight[bx * block_n, kg * block_k], w)
                T.gemm(a, w, acc, transpose_B=True)
            if split_n:
                if bx * block_n < split_n:
                    for i, j in T.Parallel(block_m, block_n):
                        if by * block_m + i < m_sym:
                            Out1[by * block_m + i, bx * block_n + j] = rescale(
                                acc[i, j], ws[j], ts[i]
                            )
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        if by * block_m + i < m_sym:
                            Out2[by * block_m + i, bx * block_n - split_n + j] = rescale(
                                acc[i, j], ws[j], ts[i]
                            )
            else:
                for i, j in T.Parallel(block_m, block_n):
                    if by * block_m + i < m_sym:
                        Out1[by * block_m + i, bx * block_n + j] = rescale(acc[i, j], ws[j], ts[i])

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((m_sym, K), T.int8),
            Weight: T.Tensor((N, K), T.int8),
            WeightScale: T.Tensor((N,), T.float16),
            TokenScale: T.Tensor((m_sym,), T.float16),
            Out1: T.Tensor((m_sym, split_n), output_dtype),
            Out2: T.Tensor((m_sym, N - split_n), output_dtype),
        ):
            _body(A, Weight, WeightScale, TokenScale, Out1, Out2)

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        Weight: T.Tensor((N, K), T.int8),
        WeightScale: T.Tensor((N,), T.float16),
        TokenScale: T.Tensor((m_sym,), T.float16),
        Output: T.Tensor((m_sym, N), output_dtype),
    ):
        _body(A, Weight, WeightScale, TokenScale, Output, Output)

    return main


TANH_APPROX_SOURCE = """
__device__ __forceinline__ float orinfer_tanh_approx_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
"""


@orin_jit
def int8_projection_swiz_bias(
    M: int,
    N: int,
    K: int,
    activation: str = "none",
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 128,
    stages: int = 2,
    group_m: int = 4,
    threads: int = 128,
    dynamic_rows: bool = True,
):
    """Swizzled pipelined W8A8 GEMM with fused FP16 bias + activation (exact bias_activation boundary)."""
    from kernels.cuda.vision.encoder import activation_value

    if (
        any(type(v) is not int or v <= 0 for v in (M, N, K))
        or activation not in ("none", "gelu", "gelu_tanh")
        or block_m not in (64, 128)
        or block_n not in (64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % block_k
        or stages not in (2, 3, 4)
        or group_m not in (1, 2, 4, 8)
        or threads not in (128, 256)
    ):
        raise ValueError("Invalid swizzled INT8 bias projection tile")
    m_sym = row_count(M, dynamic_rows)
    tiles_m = T.ceildiv(m_sym, block_m)
    tiles_n = N // block_n

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        Weight: T.Tensor((N, K), T.int8),
        WeightScale: T.Tensor((N,), T.float16),
        TokenScale: T.Tensor((m_sym,), T.float16),
        Bias: T.Tensor((N,), T.float16),
        Output: T.Tensor((m_sym, N), T.float16),
    ):
        with T.Kernel(tiles_m * tiles_n, threads=threads) as pid:
            if activation == "gelu_tanh":
                T.import_source(TANH_APPROX_SOURCE)
            by, bx = tile_coordinates(pid, tiles_m, tiles_n, group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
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
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    prod = rescale(acc[i, j], ws[j], ts[i])
                    biased = T.cast(T.cast(prod + bs[j], T.float16), T.float32)
                    if activation == "gelu_tanh":
                        inner = 0.7978845608028654 * (biased + 0.044715 * biased * biased * biased)
                        Output[by * block_m + i, bx * block_n + j] = (
                            0.5
                            * biased
                            * (
                                1.0
                                + T.call_pure_extern("float32", "orinfer_tanh_approx_f32", inner)
                            )
                        )
                    else:
                        Output[by * block_m + i, bx * block_n + j] = activation_value(
                            biased, activation
                        )

    return main
