"""Row-scaled scalar Q4 indices decoded to INT8 for full-K accumulation.

Each nibble stores three magnitude bits and one sign bit. A fixed symmetric
16-point integer codebook allows two byte-permute instructions to unpack four
weights without group scale operations inside the dot-product loop.
"""

import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.integer_core import (
    DP4A_SOURCE,
    dp4a,
    rescale,
    swiglu,
    tensor_core_tiles,
    tile_coordinates,
)


MAGNITUDES = (3, 10, 19, 31, 46, 67, 93, 127)


def decode_source(magnitudes=MAGNITUDES):
    if len(magnitudes) != 8 or any(type(v) is not int or not 0 < v <= 127 for v in magnitudes):
        raise ValueError("Q4 needs eight positive INT8 magnitudes")
    if tuple(sorted(set(magnitudes))) != tuple(magnitudes):
        raise ValueError("Q4 magnitudes must be strictly increasing")
    lo = sum(v << (8 * i) for i, v in enumerate(magnitudes[:4]))
    hi = sum(v << (8 * i) for i, v in enumerate(magnitudes[4:]))
    return f"""
__device__ __forceinline__ unsigned q4_decode(unsigned p) {{
    unsigned v = __byte_perm({lo}u, {hi}u, p & 0x7777u);
    unsigned signs = __byte_perm(0u, 0xffffffffu, (p >> 1) & 0x4444u);
    return (v ^ signs) + (signs & 0x01010101u);
}}
"""


def validate_shape(M, N, K):
    if min(M, N, K) <= 0 or K % 128 or K * 128 * 127 > 2**31 - 1:
        raise ValueError("Q4 projection requires block128 geometry and bounded INT32 accumulation")


@orin_jit
def q4_gemv(
    M,
    N,
    K,
    BN=16,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=False,
    block_m=None,
    output_stride=None,
):
    validate_shape(M, N, K)
    BM = min(M, 8) if block_m is None else block_m
    if type(BM) is not int or not 1 <= BM <= 8 or BN not in (4, 8, 16):
        raise ValueError("Q4 DP4A requires BM=1..8 and BN=4/8/16")
    M = row_count(M, dynamic_rows)
    stride = N if output_stride is None else output_stride
    if type(stride) is not int or stride < N:
        raise ValueError("Q4 output stride must contain the complete output row")
    source = decode_source(magnitudes)

    project = dp4a(M, N, K, BM, BN, codec="q4", source=source)

    @T.prim_func
    def main(
        A: T.Tensor((M, K // 4), T.int32),
        W: T.Tensor((N, K // 4), T.uint16),
        S: T.Tensor((N,), T.float16),
        AS: T.Tensor((M,), T.float16),
        Out: T.Tensor((M, stride), output_dtype),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            project(A, W, W, S, S, AS, Out, by, bx)

    return main


def q4_decode(
    rows,
    outputs,
    inputs,
    *,
    algorithm,
    block_m,
    block_n,
    block_k=128,
    stages=2,
    output_dtype="float16",
    dynamic_rows=False,
    output_stride=None,
    tail_m=0,
    group_m=0,
    split_n=0,
):
    """One AOT entry point; tiling selects DP4A or Tensor Core at build time."""
    if algorithm == "dp4a":
        if tail_m or group_m or split_n:
            raise ValueError("Tail/group/split scheduling requires the INT8 Tensor Core path")
        return q4_gemv.__wrapped__(
            rows,
            outputs,
            inputs,
            block_n,
            output_dtype,
            dynamic_rows=dynamic_rows,
            block_m=block_m,
            output_stride=output_stride,
        )
    if algorithm == "tensor_core":
        return q4_projection.__wrapped__(
            rows,
            outputs,
            inputs,
            block_n,
            block_k,
            output_dtype,
            dynamic_rows=dynamic_rows,
            block_m=block_m,
            stages=stages,
            output_stride=output_stride,
            tail_m=tail_m,
            group_m=group_m,
            split_n=split_n,
        )
    raise ValueError("Unknown Q4 decode implementation")


@orin_jit
def q4_projection(
    M,
    N,
    K,
    BN=64,
    BK=128,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    block_m=8,
    dynamic_rows=False,
    stages=2,
    output_stride=None,
    tail_m=0,
    group_m=0,
    split_n=0,
):
    validate_shape(M, N, K)
    if BN not in (32, 64, 128) or BK % 128 or K % BK:
        raise ValueError("Invalid Q4 Tensor Core tile")
    if block_m not in (8, 16, 32, 64, 128):
        raise ValueError("Invalid Q4 row tile")
    if type(stages) is not int or stages not in (1, 2):
        raise ValueError("Invalid Q4 pipeline depth")
    if type(group_m) is not int or group_m not in (0, 1, 2, 4, 8):
        raise ValueError("Invalid Q4 row grouping")
    BM = block_m
    M = row_count(M, dynamic_rows)
    stride = N if output_stride is None else output_stride
    if type(stride) is not int or stride < N:
        raise ValueError("Q4 output stride must contain the complete output row")
    threads = 64 if BN == 32 else 128
    source = decode_source(magnitudes)

    tiles, project = tensor_core_tiles(
        M,
        N,
        K,
        BM,
        BN,
        BK,
        stages=stages,
        codec="q4",
        source=source,
        tail_m=tail_m,
        split_n=split_n,
    )

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((M, K), T.int8),
            W: T.Tensor((N, K // 4), T.uint16),
            S: T.Tensor((N,), T.float16),
            AS: T.Tensor((M,), T.float16),
            Out1: T.Tensor((M, split_n), output_dtype),
            Out2: T.Tensor((M, N - split_n), output_dtype),
        ):
            if group_m:
                with T.Kernel(tiles * T.ceildiv(N, BN), threads=threads) as pid:
                    by, bx = tile_coordinates(pid, tiles, T.ceildiv(N, BN), group_m)
                    project(A, W, W, S, S, AS, Out1, Out2, by, bx)
            else:
                with T.Kernel(tiles, T.ceildiv(N, BN), threads=threads) as (by, bx):
                    project(A, W, W, S, S, AS, Out1, Out2, by, bx)

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        S: T.Tensor((N,), T.float16),
        AS: T.Tensor((M,), T.float16),
        Out: T.Tensor((M, stride), output_dtype),
    ):
        if group_m:
            with T.Kernel(tiles * T.ceildiv(N, BN), threads=threads) as pid:
                by, bx = tile_coordinates(pid, tiles, T.ceildiv(N, BN), group_m)
                project(A, W, W, S, S, AS, Out, by, bx)
        else:
            with T.Kernel(tiles, T.ceildiv(N, BN), threads=threads) as (by, bx):
                project(A, W, W, S, S, AS, Out, by, bx)

    return main


@orin_jit
def unpack_q4(N: int, K: int, magnitudes=MAGNITUDES):
    """Expand one projection into caller-owned, temporary INT8 storage.

    Packed INT32 stores preserve the exact signed integer codebook. Scales and
    rotations stay with the consuming projection; no new quantization occurs.
    """
    validate_shape(1, N, K)
    source = decode_source(magnitudes)
    words = N * (K // 4)

    @T.prim_func
    def main(
        W: T.Tensor((N, K // 4), T.uint16),
        Output: T.Tensor((N, K // 4), T.int32),
    ):
        with T.Kernel(T.ceildiv(words, 256), threads=128) as block:
            T.import_source(source)
            for offset in T.Parallel(256):
                word = block * 256 + offset
                if word < words:
                    n, k = word // (K // 4), word % (K // 4)
                    Output[n, k] = T.cast(
                        T.call_pure_extern("uint32", "q4_decode", T.cast(W[n, k], T.uint32)),
                        T.int32,
                    )

    return main


def _q4_vec4_source(magnitudes=MAGNITUDES):
    return (
        DP4A_SOURCE
        + decode_source(magnitudes)
        + r"""
__device__ __forceinline__ void q4_dp4a_vec8_multi(
    const void* __restrict__ a_base, int row_stride_bytes, int m_live,
    const void* __restrict__ w_ptr, int* acc_arr
) {
    uint4 wv = *reinterpret_cast<const uint4*>(w_ptr);
    unsigned d0 = q4_decode(wv.x & 0xffffu);
    unsigned d1 = q4_decode(wv.x >> 16);
    unsigned d2 = q4_decode(wv.y & 0xffffu);
    unsigned d3 = q4_decode(wv.y >> 16);
    unsigned d4 = q4_decode(wv.z & 0xffffu);
    unsigned d5 = q4_decode(wv.z >> 16);
    unsigned d6 = q4_decode(wv.w & 0xffffu);
    unsigned d7 = q4_decode(wv.w >> 16);
    const char* ap = reinterpret_cast<const char*>(a_base);
    #pragma unroll
    for (int r = 0; r < m_live; ++r) {
        const char* rp = ap + r * row_stride_bytes;
        uint4 a0 = *reinterpret_cast<const uint4*>(rp);
        uint4 a1 = *reinterpret_cast<const uint4*>(rp + 16);
        int acc = acc_arr[r];
        acc = __dp4a(static_cast<int>(a0.x), static_cast<int>(d0), acc);
        acc = __dp4a(static_cast<int>(a0.y), static_cast<int>(d1), acc);
        acc = __dp4a(static_cast<int>(a0.z), static_cast<int>(d2), acc);
        acc = __dp4a(static_cast<int>(a0.w), static_cast<int>(d3), acc);
        acc = __dp4a(static_cast<int>(a1.x), static_cast<int>(d4), acc);
        acc = __dp4a(static_cast<int>(a1.y), static_cast<int>(d5), acc);
        acc = __dp4a(static_cast<int>(a1.z), static_cast<int>(d6), acc);
        acc = __dp4a(static_cast<int>(a1.w), static_cast<int>(d7), acc);
        acc_arr[r] = acc;
    }
}
__device__ __forceinline__ int q4_wsum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
"""
    )


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def q4_dp4a_vec4(
    M,
    N,
    K,
    block_m=1,
    block_n=16,
    output_dtype="float32",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=False,
    split_n=0,
):
    """Vectorized uint4-load Q4 DP4A projection for single-token high-N GEMVs (e.g. LM head)."""
    validate_shape(M, N, K)
    if block_m not in (1, 2, 3, 4) or block_n not in (8, 16):
        raise ValueError("Invalid Q4 vec4 DP4A tile")
    if split_n and (split_n <= 0 or split_n >= N or split_n % block_n):
        raise ValueError("Invalid Q4 vec4 split_n boundary")
    m_sym = row_count(M, dynamic_rows)
    per_warp = block_n // 4
    k_chunks = K // 32
    source = _q4_vec4_source(magnitudes)

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((m_sym, K), T.int8),
            W: T.Tensor((N, K // 4), T.uint16),
            S: T.Tensor((N,), T.float16),
            AS: T.Tensor((m_sym,), T.float16),
            Out1: T.Tensor((m_sym, split_n), output_dtype),
            Out2: T.Tensor((m_sym, N - split_n), output_dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(m_sym, block_m), threads=128) as (
                bx,
                by,
            ):
                T.import_source(source)
                tid = T.get_thread_binding()
                warp = tid // 32
                lane = tid % 32
                row0 = by * block_m
                m_live = T.min(block_m, m_sym - row0)
                for p in T.unroll(per_warp):
                    col = bx * block_n + warp * per_warp + p
                    if col < N:
                        acc = T.alloc_local((block_m,), T.int32)
                        for r in T.unroll(block_m):
                            acc[r] = 0
                        for step in T.unroll(T.ceildiv(k_chunks, 32)):
                            ck = step * 32 + lane
                            if ck < k_chunks:
                                T.call_extern(
                                    "void",
                                    "q4_dp4a_vec8_multi",
                                    T.access_ptr(A[row0, ck * 32], "r", 32),
                                    K,
                                    m_live,
                                    T.access_ptr(W[col, ck * 8], "r", 8),
                                    T.access_ptr(acc[0], "rw", block_m),
                                )
                        ws = T.cast(S[col], T.float32)
                        for r in T.unroll(block_m):
                            tot = T.call_extern("int32", "q4_wsum_i32", acc[r])
                            if lane == 0 and r < m_live:
                                val = rescale(tot, ws, T.cast(AS[row0 + r], T.float32))
                                if bx * block_n < split_n:
                                    Out1[row0 + r, col] = val
                                else:
                                    Out2[row0 + r, col - split_n] = val

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        S: T.Tensor((N,), T.float16),
        AS: T.Tensor((m_sym,), T.float16),
        Out: T.Tensor((m_sym, N), output_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(m_sym, block_m), threads=128) as (bx, by):
            T.import_source(source)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            row0 = by * block_m
            m_live = T.min(block_m, m_sym - row0)
            for p in T.unroll(per_warp):
                col = bx * block_n + warp * per_warp + p
                if col < N:
                    acc = T.alloc_local((block_m,), T.int32)
                    for r in T.unroll(block_m):
                        acc[r] = 0
                    for step in T.unroll(T.ceildiv(k_chunks, 32)):
                        ck = step * 32 + lane
                        if ck < k_chunks:
                            T.call_extern(
                                "void",
                                "q4_dp4a_vec8_multi",
                                T.access_ptr(A[row0, ck * 32], "r", 32),
                                K,
                                m_live,
                                T.access_ptr(W[col, ck * 8], "r", 8),
                                T.access_ptr(acc[0], "rw", block_m),
                            )
                    ws = T.cast(S[col], T.float32)
                    for r in T.unroll(block_m):
                        tot = T.call_extern("int32", "q4_wsum_i32", acc[r])
                        if lane == 0 and r < m_live:
                            Out[row0 + r, col] = rescale(tot, ws, T.cast(AS[row0 + r], T.float32))

    return main


@orin_jit
def q4_projection_swiz(
    M,
    N,
    K,
    block_m=128,
    block_n=128,
    block_k=64,
    stages=3,
    group_m=4,
    threads=128,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=True,
    split_n=0,
):
    """Direct TileLang-swizzled pipelined W4A8 INT8 Tensor Core GEMM (bit-exact with unpack+i8)."""
    validate_shape(M, N, K)
    if (
        block_m not in (64, 128)
        or block_n not in (64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % block_k
        or stages not in (2, 3)
        or group_m not in (1, 2, 4, 8)
    ):
        raise ValueError("Invalid swizzled Q4 projection tile")
    if split_n and (split_n <= 0 or split_n >= N or split_n % block_n):
        raise ValueError("Invalid swizzled Q4 split_n boundary")
    m_sym = row_count(M, dynamic_rows)
    tiles_m = T.ceildiv(m_sym, block_m)
    tiles_n = N // block_n
    source = decode_source(magnitudes)

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((m_sym, K), T.int8),
            W: T.Tensor((N, K // 4), T.uint16),
            S: T.Tensor((N,), T.float16),
            AS: T.Tensor((m_sym,), T.float16),
            Out1: T.Tensor((m_sym, split_n), output_dtype),
            Out2: T.Tensor((m_sym, N - split_n), output_dtype),
        ):
            with T.Kernel(tiles_m * tiles_n, threads=threads) as pid:
                T.import_source(source)
                by, bx = tile_coordinates(pid, tiles_m, tiles_n, group_m)
                a = T.alloc_shared((block_m, block_k), T.int8)
                wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
                w = T.alloc_shared((block_n, block_k), T.int8)
                acc = T.alloc_fragment((block_m, block_n), T.int32)
                ws = T.alloc_fragment((block_n,), T.float32)
                ts = T.alloc_fragment((block_m,), T.float32)
                for j in T.Parallel(block_n):
                    ws[j] = T.cast(S[bx * block_n + j], T.float32)
                for i in T.Parallel(block_m):
                    ts[i] = T.if_then_else(
                        by * block_m + i < m_sym,
                        T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                        0.0,
                    )
                T.clear(acc)
                for kg in T.Pipelined(K // block_k, num_stages=stages):
                    T.copy(A[by * block_m, kg * block_k], a)
                    T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                    dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                    for j, k in T.Parallel(block_n, block_k // 4):
                        dec[j, k] = T.call_pure_extern(
                            "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                        )
                    for j, k in T.Parallel(block_n, block_k):
                        w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                    T.gemm(a, w, acc, transpose_B=True)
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

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        S: T.Tensor((N,), T.float16),
        AS: T.Tensor((m_sym,), T.float16),
        Out: T.Tensor((m_sym, N), output_dtype),
    ):
        with T.Kernel(tiles_m * tiles_n, threads=threads) as pid:
            T.import_source(source)
            by, bx = tile_coordinates(pid, tiles_m, tiles_n, group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            ws = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(S[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, acc, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    Out[by * block_m + i, bx * block_n + j] = rescale(acc[i, j], ws[j], ts[i])

    return main


@orin_jit
def q4_swiglu_gemv(
    M,
    N,
    K,
    BN=16,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=False,
    block_m=None,
):
    """Fused Q4 gate+up DP4A projection + SwiGLU for small-batch decode."""
    validate_shape(M, N, K)
    BM = min(M, 8) if block_m is None else block_m
    if type(BM) is not int or not 1 <= BM <= 8 or BN not in (4, 8, 16):
        raise ValueError("Q4 SwiGLU DP4A requires BM=1..8 and BN=4/8/16")
    M = row_count(M, dynamic_rows)
    source = decode_source(magnitudes)
    project = dp4a(M, N, K, BM, BN, codec="q4", source=source, dual=True)

    @T.prim_func
    def main(
        A: T.Tensor((M, K // 4), T.int32),
        W: T.Tensor((N, K // 4), T.uint16),
        U: T.Tensor((N, K // 4), T.uint16),
        WS: T.Tensor((N,), T.float16),
        US: T.Tensor((N,), T.float16),
        AS: T.Tensor((M,), T.float16),
        Out: T.Tensor((M, N), output_dtype),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            project(A, W, U, WS, US, AS, Out, by, bx)

    return main


@orin_jit
def q4_swiglu_projection(
    M,
    N,
    K,
    BN=64,
    BK=128,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    block_m=16,
    dynamic_rows=False,
    stages=2,
    group_m=0,
):
    """Fused Q4 gate+up Tensor Core projection + SwiGLU."""
    validate_shape(M, N, K)
    if BN not in (32, 64, 128) or BK % 128 or K % BK:
        raise ValueError("Invalid Q4 SwiGLU Tensor Core tile")
    if block_m not in (8, 16, 32, 64, 128):
        raise ValueError("Invalid Q4 SwiGLU row tile")
    if type(stages) is not int or stages not in (1, 2):
        raise ValueError("Invalid Q4 SwiGLU pipeline depth")
    BM = block_m
    M = row_count(M, dynamic_rows)
    threads = 64 if BN == 32 else 128
    source = decode_source(magnitudes)
    tiles, project = tensor_core_tiles(
        M, N, K, BM, BN, BK, stages=stages, codec="q4", source=source, dual=True, cache_scales=True
    )

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        U: T.Tensor((N, K // 4), T.uint16),
        WS: T.Tensor((N,), T.float16),
        US: T.Tensor((N,), T.float16),
        AS: T.Tensor((M,), T.float16),
        Out: T.Tensor((M, N), output_dtype),
    ):
        if group_m:
            with T.Kernel(tiles * T.ceildiv(N, BN), threads=threads) as pid:
                by, bx = tile_coordinates(pid, tiles, T.ceildiv(N, BN), group_m)
                project(A, W, U, WS, US, AS, Out, by, bx)
        else:
            with T.Kernel(tiles, T.ceildiv(N, BN), threads=threads) as (by, bx):
                project(A, W, U, WS, US, AS, Out, by, bx)

    return main


@orin_jit
def q4_swiglu_swiz(
    M,
    N,
    K,
    block_m=128,
    block_n=64,
    block_k=64,
    stages=2,
    group_m=4,
    threads=128,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=True,
):
    """Pipelined swizzled fused Q4 gate+up+SwiGLU for prefill."""
    validate_shape(M, N, K)
    if (
        block_m not in (64, 128)
        or block_n not in (64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % block_k
        or stages not in (2, 3)
        or group_m not in (1, 2, 4, 8)
    ):
        raise ValueError("Invalid swizzled Q4 SwiGLU tile")
    m_sym = row_count(M, dynamic_rows)
    tiles_m = T.ceildiv(m_sym, block_m)
    tiles_n = N // block_n
    source = decode_source(magnitudes)

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        U: T.Tensor((N, K // 4), T.uint16),
        WS: T.Tensor((N,), T.float16),
        US: T.Tensor((N,), T.float16),
        AS: T.Tensor((m_sym,), T.float16),
        Out: T.Tensor((m_sym, N), output_dtype),
    ):
        with T.Kernel(tiles_m * tiles_n, threads=threads) as pid:
            T.import_source(source)
            by, bx = tile_coordinates(pid, tiles_m, tiles_n, group_m)
            a = T.alloc_shared((block_m, block_k), T.int8)
            wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
            up_p = T.alloc_shared((block_n, block_k // 4), T.uint16)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            up_acc = T.alloc_fragment((block_m, block_n), T.int32)
            ws = T.alloc_fragment((block_n,), T.float32)
            us = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WS[bx * block_n + j], T.float32)
                us[j] = T.cast(US[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            T.clear(acc)
            T.clear(up_acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                T.copy(U[bx * block_n, kg * (block_k // 4)], up_p)
                dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, acc, transpose_B=True)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(up_p[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, up_acc, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    g = rescale(acc[i, j], ws[j], ts[i])
                    v = rescale(up_acc[i, j], us[j], ts[i])
                    Out[by * block_m + i, bx * block_n + j] = swiglu(g, v)

    return main


@orin_jit
def q4_linear_staged(
    M,
    N,
    K,
    block_m=16,
    block_n=64,
    block_k=128,
    stages=2,
    threads=128,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=True,
    split_n=0,
):
    """Pipelined cp.async-staged row-Q4 INT8 Tensor Core linear projection for decode/verify."""
    validate_shape(M, N, K)
    if (
        block_m not in (16, 32)
        or block_n not in (32, 64)
        or block_k not in (64, 128, 256)
        or K % block_k
        or stages not in (2, 3)
        or threads not in (64, 128)
    ):
        raise ValueError("Invalid staged Q4 linear tile")
    if split_n and (split_n <= 0 or split_n >= N or split_n % block_n):
        raise ValueError("Invalid staged Q4 split_n boundary")
    m_sym = row_count(M, dynamic_rows)
    source = decode_source(magnitudes)

    if split_n:

        @T.prim_func
        def main_split(
            A: T.Tensor((m_sym, K), T.int8),
            W: T.Tensor((N, K // 4), T.uint16),
            S: T.Tensor((N,), T.float16),
            AS: T.Tensor((m_sym,), T.float16),
            Out1: T.Tensor((m_sym, split_n), output_dtype),
            Out2: T.Tensor((m_sym, N - split_n), output_dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(m_sym, block_m), threads=threads) as (
                bx,
                by,
            ):
                T.import_source(source)
                a = T.alloc_shared((block_m, block_k), T.int8)
                wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
                w = T.alloc_shared((block_n, block_k), T.int8)
                acc = T.alloc_fragment((block_m, block_n), T.int32)
                ws = T.alloc_fragment((block_n,), T.float32)
                ts = T.alloc_fragment((block_m,), T.float32)
                for j in T.Parallel(block_n):
                    ws[j] = T.if_then_else(
                        bx * block_n + j < N,
                        T.cast(S[T.min(bx * block_n + j, N - 1)], T.float32),
                        0.0,
                    )
                for i in T.Parallel(block_m):
                    ts[i] = T.if_then_else(
                        by * block_m + i < m_sym,
                        T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                        0.0,
                    )
                T.clear(acc)
                for kg in T.Pipelined(K // block_k, num_stages=stages):
                    T.copy(A[by * block_m, kg * block_k], a)
                    T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                    dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                    for j, k in T.Parallel(block_n, block_k // 4):
                        dec[j, k] = T.call_pure_extern(
                            "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                        )
                    for j, k in T.Parallel(block_n, block_k):
                        w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                    T.gemm(a, w, acc, transpose_B=True)
                if bx * block_n < split_n:
                    for i, j in T.Parallel(block_m, block_n):
                        if by * block_m + i < m_sym and bx * block_n + j < split_n:
                            Out1[by * block_m + i, bx * block_n + j] = rescale(
                                acc[i, j], ws[j], ts[i]
                            )
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        if by * block_m + i < m_sym and bx * block_n + j < N:
                            Out2[by * block_m + i, bx * block_n - split_n + j] = rescale(
                                acc[i, j], ws[j], ts[i]
                            )

        return main_split

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        S: T.Tensor((N,), T.float16),
        AS: T.Tensor((m_sym,), T.float16),
        Out: T.Tensor((m_sym, N), output_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_n), T.ceildiv(m_sym, block_m), threads=threads) as (
            bx,
            by,
        ):
            T.import_source(source)
            a = T.alloc_shared((block_m, block_k), T.int8)
            wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            ws = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.if_then_else(
                    bx * block_n + j < N,
                    T.cast(S[T.min(bx * block_n + j, N - 1)], T.float32),
                    0.0,
                )
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, acc, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym and bx * block_n + j < N:
                    Out[by * block_m + i, bx * block_n + j] = rescale(acc[i, j], ws[j], ts[i])

    return main


@orin_jit
def q4_swiglu_staged(
    M,
    N,
    K,
    block_m=16,
    block_n=16,
    block_k=128,
    stages=2,
    threads=64,
    output_dtype="float16",
    magnitudes=MAGNITUDES,
    *,
    dynamic_rows=True,
):
    """Pipelined cp.async-staged fused row-Q4 gate+up+SwiGLU for decode/verify."""
    validate_shape(M, N, K)
    if (
        block_m not in (16, 32)
        or block_n not in (16, 32)
        or block_k not in (64, 128, 256)
        or N % block_n
        or K % block_k
        or stages not in (2, 3)
        or threads not in (64, 128)
    ):
        raise ValueError("Invalid staged Q4 SwiGLU tile")
    m_sym = row_count(M, dynamic_rows)
    source = decode_source(magnitudes)

    @T.prim_func
    def main(
        A: T.Tensor((m_sym, K), T.int8),
        W: T.Tensor((N, K // 4), T.uint16),
        U: T.Tensor((N, K // 4), T.uint16),
        WS: T.Tensor((N,), T.float16),
        US: T.Tensor((N,), T.float16),
        AS: T.Tensor((m_sym,), T.float16),
        Out: T.Tensor((m_sym, N), output_dtype),
    ):
        with T.Kernel(N // block_n, T.ceildiv(m_sym, block_m), threads=threads) as (bx, by):
            T.import_source(source)
            a = T.alloc_shared((block_m, block_k), T.int8)
            wp = T.alloc_shared((block_n, block_k // 4), T.uint16)
            up_p = T.alloc_shared((block_n, block_k // 4), T.uint16)
            w = T.alloc_shared((block_n, block_k), T.int8)
            acc = T.alloc_fragment((block_m, block_n), T.int32)
            up_acc = T.alloc_fragment((block_m, block_n), T.int32)
            ws = T.alloc_fragment((block_n,), T.float32)
            us = T.alloc_fragment((block_n,), T.float32)
            ts = T.alloc_fragment((block_m,), T.float32)
            for j in T.Parallel(block_n):
                ws[j] = T.cast(WS[bx * block_n + j], T.float32)
                us[j] = T.cast(US[bx * block_n + j], T.float32)
            for i in T.Parallel(block_m):
                ts[i] = T.if_then_else(
                    by * block_m + i < m_sym,
                    T.cast(AS[T.min(by * block_m + i, m_sym - 1)], T.float32),
                    0.0,
                )
            T.clear(acc)
            T.clear(up_acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(A[by * block_m, kg * block_k], a)
                T.copy(W[bx * block_n, kg * (block_k // 4)], wp)
                T.copy(U[bx * block_n, kg * (block_k // 4)], up_p)
                dec = T.alloc_fragment((block_n, block_k // 4), T.uint32)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(wp[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, acc, transpose_B=True)
                for j, k in T.Parallel(block_n, block_k // 4):
                    dec[j, k] = T.call_pure_extern(
                        "uint32", "q4_decode", T.cast(up_p[j, k], T.uint32)
                    )
                for j, k in T.Parallel(block_n, block_k):
                    w[j, k] = T.cast((dec[j, k // 4] >> ((k % 4) * 8)) & 255, T.int8)
                T.gemm(a, w, up_acc, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m_sym:
                    g = rescale(acc[i, j], ws[j], ts[i])
                    v = rescale(up_acc[i, j], us[j], ts[i])
                    Out[by * block_m + i, bx * block_n + j] = swiglu(g, v)

    return main
