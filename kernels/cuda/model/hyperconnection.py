"""Qwen4 gated residual streams with explicit low-precision boundaries.

Norm weights are zero-centered FP32. Linear projections retain BF16 weights;
state/output dtype is chosen by the caller. FP32 reductions do not change the
materialization boundaries of norm, SiLU, sigmoid, product or residual updates.

Elementwise loops use scalar coalescing: the pinned TileLang/NVRTC combination
can lower vectorized BF16 conversions to trap-only cubins on SM87. Keeping
coalesced_width as an explicit IntImm avoids that lowering; the projections
still use BF16 Tensor Cores.
"""

import tilelang
import tilelang.language as T

from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.half_math import SOURCE as HALF_MATH, stream_sigmoid
from kernels.cuda.model.floating_core import mma_loop


def _dtype(value):
    if value not in ("float16", "bfloat16"):
        raise ValueError("HC stream dtype must be FP16 or BF16")
    return value


def combine_fragment(H, streams, dtype):
    """Residual injection and its FP32 norm reduction, retaining stream rounding."""
    width = 1 << (H - 1).bit_length()
    vec_fp16 = dtype == "float16"

    @T.macro
    def combine(Block, Residual, Inject, Output, values, square, total, row, branch):
        raw = T.cast(T.cast(T.cast(Inject[row, branch], T.float32) / streams, dtype), T.float32)
        gate_val = T.alloc_local((1,), T.float32)
        gate_val[0] = T.cast(
            T.cast(2.0 * T.cast(stream_sigmoid(raw, dtype), T.float32), dtype), T.float32
        )
        if vec_fp16:
            for j in T.Parallel(width):
                values[j] = 0.0
                if j < H:
                    injection = T.cast(T.cast(Block[row, j], T.float32) * gate_val[0], dtype)
                    values[j] = T.cast(
                        T.cast(
                            T.cast(Residual[row, branch, j], T.float32)
                            + T.cast(injection, T.float32),
                            dtype,
                        ),
                        T.float32,
                    )
                    Output[row, branch, j] = T.cast(values[j], dtype)
                square[j] = values[j] * values[j]
        else:
            for j in T.Parallel(width, coalesced_width=T.int32(1)):
                values[j] = 0.0
                if j < H:
                    injection = T.cast(T.cast(Block[row, j], T.float32) * gate_val[0], dtype)
                    values[j] = T.cast(
                        T.cast(
                            T.cast(Residual[row, branch, j], T.float32)
                            + T.cast(injection, T.float32),
                            dtype,
                        ),
                        T.float32,
                    )
                    Output[row, branch, j] = T.cast(values[j], dtype)
                square[j] = values[j] * values[j]
        T.reduce_sum(square, total, dim=0)

    return combine


def norm_fragment(H, eps, dtype):
    """Keep the HC norm tree and stream rounding when consumed by a fusion."""
    width = 1 << (H - 1).bit_length()

    @T.macro
    def normalize(Residual, Weight, Normed, row, branch):
        values = T.alloc_fragment((width,), T.float32)
        square = T.alloc_fragment((width,), T.float32)
        total = T.alloc_fragment((1,), T.float32)
        for j in T.Parallel(width, coalesced_width=T.int32(1)):
            values[j] = T.if_then_else(j < H, T.cast(Residual[row, branch, j], T.float32), 0.0)
            square[j] = values[j] * values[j]
        T.reduce_sum(square, total, dim=0)
        for j in T.Parallel(width, coalesced_width=T.int32(1)):
            Normed[j] = 0
            if j < H:
                Normed[j] = T.cast(
                    values[j] * T.rsqrt(total[0] / H + eps) * (1.0 + Weight[branch, j]), dtype
                )

    return normalize


@orin_jit
def hc_norm(
    M: int,
    H: int,
    streams: int = 4,
    eps: float = 1e-6,
    dtype: str = "bfloat16",
    dynamic_rows: bool = False,
):
    """Build (Residual[M,streams,H], Weight[streams,H], Normed), dtype/F32/dtype."""
    _dtype(dtype)
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)) or not 0 < eps < 1:
        raise ValueError("Invalid HC normalization dimensions/epsilon")
    width = 1 << (H - 1).bit_length()
    M = row_count(M, dynamic_rows)
    normalize = norm_fragment(H, eps, dtype)

    @T.prim_func
    def main(
        Residual: T.Tensor((M, streams, H), dtype),
        Weight: T.Tensor((streams, H), T.float32),
        Normed: T.Tensor((M, streams, H), dtype),
    ):
        with T.Kernel(M, streams, threads=min(256, width)) as (row, branch):
            normalized = T.alloc_fragment((width,), dtype)
            normalize(Residual, Weight, normalized, row, branch)
            for j in T.Parallel(H, coalesced_width=T.int32(1)):
                Normed[row, branch, j] = normalized[j]

    return main


@orin_jit
def hc_silu(
    M: int, rank: int, streams: int = 4, dtype: str = "bfloat16", dynamic_rows: bool = False
):
    """Build (Down[M,rank], Activated), dividing by stream count before SiLU."""
    _dtype(dtype)
    if any(type(x) is not int or x <= 0 for x in (M, rank, streams)):
        raise ValueError("Invalid HC low-rank dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(Down: T.Tensor((M, rank), dtype), Activated: T.Tensor((M, rank), dtype)):
        with T.Kernel(M, threads=128) as row:
            for j in T.Parallel(rank, coalesced_width=T.int32(1)):
                v = T.cast(T.cast(T.cast(Down[row, j], T.float32) / streams, dtype), T.float32)
                Activated[row, j] = v / (1.0 + T.exp(-v))

    return main


@orin_jit
def hc_mix(M: int, H: int, streams: int = 4, dtype: str = "bfloat16", dynamic_rows: bool = False):
    """Build (Normed[M,streams,H], Up[M,streams,H], Mixed[M,H])."""
    _dtype(dtype)
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)):
        raise ValueError("Invalid HC mixing dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        Normed: T.Tensor((M, streams, H), dtype),
        Up: T.Tensor((M, streams, H), dtype),
        Mixed: T.Tensor((M, H), dtype),
    ):
        with T.Kernel(M, T.ceildiv(H, 256), threads=128) as (row, block):
            T.import_source(HALF_MATH)
            total = T.alloc_fragment((256,), T.float32)
            T.clear(total)
            for branch in T.serial(streams):
                for j in T.Parallel(256, coalesced_width=T.int32(1)):
                    col = block * 256 + j
                    if col < H:
                        gate = stream_sigmoid(T.cast(Up[row, branch, col], T.float32), dtype)
                        product = T.cast(
                            T.cast(gate, T.float32) * T.cast(Normed[row, branch, col], T.float32),
                            dtype,
                        )
                        total[j] += T.cast(product, T.float32)
            for j in T.Parallel(256, coalesced_width=T.int32(1)):
                if block * 256 + j < H:
                    Mixed[row, block * 256 + j] = total[j] / streams

    return main


@orin_jit
def hc_combine(
    M: int, H: int, streams: int = 4, dtype: str = "bfloat16", dynamic_rows: bool = False
):
    """Build (Block[M,H], Residual[M,streams,H], Inject[M,streams], Output).

    Inject is the linear projection of normed residuals before division/sigmoid.
    Output may alias Residual: each element has exactly one owner and is read
    before its write. The Block and Inject inputs must remain disjoint.
    """
    _dtype(dtype)
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)):
        raise ValueError("Invalid HC combination dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        Block: T.Tensor((M, H), dtype),
        Residual: T.Tensor((M, streams, H), dtype),
        Inject: T.Tensor((M, streams), dtype),
        Output: T.Tensor((M, streams, H), dtype),
    ):
        with T.Kernel(M, streams, T.ceildiv(H, 256), threads=128) as (row, branch, block):
            T.import_source(HALF_MATH)
            raw = T.cast(T.cast(T.cast(Inject[row, branch], T.float32) / streams, dtype), T.float32)
            gate = T.cast(2.0 * T.cast(stream_sigmoid(raw, dtype), T.float32), dtype)
            for j in T.Parallel(256, coalesced_width=T.int32(1)):
                col = block * 256 + j
                if col < H:
                    injection = T.cast(
                        T.cast(Block[row, col], T.float32) * T.cast(gate, T.float32), dtype
                    )
                    Output[row, branch, col] = T.cast(
                        Residual[row, branch, col], T.float32
                    ) + T.cast(injection, T.float32)

    return main


@orin_jit
def hc_combine_norm(
    M: int,
    H: int,
    streams: int = 4,
    eps: float = 1e-6,
    dtype: str = "bfloat16",
    dynamic_rows: bool = False,
):
    """Combine residuals and normalize, retaining the rounded residual output.

    Output may alias Residual. Normed must remain disjoint from all inputs and
    Output. Each CTA owns one whole row/stream, including the FP32 reduction.
    The intervening stream-dtype rounding matches hc_combine then hc_norm.
    """
    _dtype(dtype)
    if any(type(x) is not int or x <= 0 for x in (M, H, streams)) or not 0 < eps < 1:
        raise ValueError("Invalid HC combination/normalization dimensions")
    width = 1 << (H - 1).bit_length()
    M = row_count(M, dynamic_rows)
    combine = combine_fragment(H, streams, dtype)
    vec_fp16 = dtype == "float16"

    @T.macro
    def body(Block, Residual, Inject, Weight, Output, Normed):
        with T.Kernel(M, streams, threads=min(256, width)) as (row, branch):
            T.import_source(HALF_MATH)
            values = T.alloc_fragment((width,), T.float32)
            square = T.alloc_fragment((width,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            combine(Block, Residual, Inject, Output, values, square, total, row, branch)
            inverse = T.rsqrt(total[0] / H + eps)
            if vec_fp16:
                for j in T.Parallel(H):
                    Normed[row, branch, j] = values[j] * inverse * (1.0 + Weight[branch, j])
            else:
                for j in T.Parallel(H, coalesced_width=T.int32(1)):
                    Normed[row, branch, j] = values[j] * inverse * (1.0 + Weight[branch, j])

    if dynamic_rows:

        @T.prim_func
        def hc_combine_norm_rows(
            Block: T.Tensor((M, H), dtype),
            Residual: T.Tensor((M, streams, H), dtype),
            Inject: T.Tensor((M, streams), dtype),
            Weight: T.Tensor((streams, H), T.float32),
            Output: T.Tensor((M, streams, H), dtype),
            Normed: T.Tensor((M, streams, H), dtype),
        ):
            body(Block, Residual, Inject, Weight, Output, Normed)

        return hc_combine_norm_rows

    @T.prim_func
    def hc_combine_norm(
        Block: T.Tensor((M, H), dtype),
        Residual: T.Tensor((M, streams, H), dtype),
        Inject: T.Tensor((M, streams), dtype),
        Weight: T.Tensor((streams, H), T.float32),
        Output: T.Tensor((M, streams, H), dtype),
        Normed: T.Tensor((M, streams, H), dtype),
    ):
        body(Block, Residual, Inject, Weight, Output, Normed)

    return hc_combine_norm


def _prepare_hc_projection(
    M: int,
    N: int,
    K: int,
    *,
    block_m: int,
    dtype: str,
    block_n: int,
    silu: bool,
    streams: int,
    group_m: int,
    dynamic_rows: bool,
    stages: int,
    cast_input: bool,
    cast_silu: bool,
    coalesced_silu: bool,
    reduction_groups: int,
):
    _dtype(dtype)
    if (
        any(type(x) is not int or x <= 0 for x in (M, N, K))
        or K % 64
        or block_m not in (16, 32, 64, 128)
    ):
        raise ValueError("Invalid HC projection dimensions")
    if block_n not in (16, 32, 64, 128):
        raise ValueError("Invalid HC output tile")
    if type(group_m) is not int or group_m not in (0, 1, 2, 4, 8):
        raise ValueError("Invalid HC row grouping")
    if (
        type(reduction_groups) is not int
        or reduction_groups not in (1, 4)
        or K % (64 * reduction_groups)
    ):
        raise ValueError("Invalid HC reduction grouping")
    threads = 64 if block_n == 16 else 128
    M = row_count(M, dynamic_rows)
    accumulate = mma_loop(
        M,
        K,
        block_m,
        block_n,
        64,
        stages=stages,
        reduction_groups=reduction_groups,
        cast_input=cast_input,
    )

    @T.macro
    def project(A, W, C, by, bx):
        acc = T.alloc_fragment((block_m, block_n), T.float32)
        accumulate(A, W, acc, by, bx, 0)
        if silu:
            if coalesced_silu:
                for i, j in T.Parallel(block_m, block_n, coalesced_width=T.int32(1)):
                    if by * block_m + i < M and bx * block_n + j < N:
                        rounded = T.cast(acc[i, j], dtype)
                        v = T.cast(T.cast(T.cast(rounded, T.float32) / streams, dtype), T.float32)
                        value = v / (1 + T.exp(-v))
                        C[by * block_m + i, bx * block_n + j] = (
                            T.cast(value, dtype) if cast_silu else value
                        )
            else:
                for i, j in T.Parallel(block_m, block_n):
                    if by * block_m + i < M and bx * block_n + j < N:
                        rounded = T.cast(acc[i, j], dtype)
                        v = T.cast(T.cast(T.cast(rounded, T.float32) / streams, dtype), T.float32)
                        value = v / (1 + T.exp(-v))
                        C[by * block_m + i, bx * block_n + j] = (
                            T.cast(value, dtype) if cast_silu else value
                        )
        else:
            T.copy(acc, C[by * block_m, bx * block_n])

    return M, threads, project


@orin_jit
def hc_projection(
    M: int,
    N: int,
    K: int,
    block_m: int = 16,
    dtype: str = "bfloat16",
    block_n: int = 64,
    silu: bool = False,
    streams: int = 4,
    group_m: int = 0,
    dynamic_rows: bool = False,
    reduction_groups: int = 1,
):
    """Build (A[M,K], W[N,K], C[M,N]), stream dtype/BF16/stream dtype.

    FP32 accumulation, BF16 Tensor Core arithmetic, explicit output rounding.
    This preserves the original BF16 HC weights. N tails are supported for
    the four-stream injection projection; K must be a multiple of 64.
    Four reduction groups match the decode HC down partials: accumulate each
    contiguous stream in FP32, then add streams in order before FP16 rounding.
    """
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
        stages=2,
        cast_input=True,
        cast_silu=False,
        coalesced_silu=False,
        reduction_groups=reduction_groups,
    )
    if group_m:
        mt, nt = (M + block_m - 1) // block_m, (N + block_n - 1) // block_n

        @T.prim_func
        def grouped(
            A: T.Tensor((M, K), dtype), W: T.Tensor((N, K), T.bfloat16), C: T.Tensor((M, N), dtype)
        ):
            with T.Kernel(mt * nt, threads=threads) as pid:
                first = (pid // (group_m * nt)) * group_m
                actual = T.min(mt - first, group_m)
                by = first + (pid % (group_m * nt)) % actual
                bx = (pid % (group_m * nt)) // actual
                project(A, W, C, by, bx)

        return grouped

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype), W: T.Tensor((N, K), T.bfloat16), C: T.Tensor((M, N), dtype)
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=threads) as (
            by,
            bx,
        ):
            project(A, W, C, by, bx)

    return main


@orin_jit
def hc_up_mix(
    M: int,
    H: int,
    rank: int,
    streams: int = 4,
    dynamic_rows: bool = False,
    block_m: int | None = None,
):
    """BF16 up projection and branch mix, preserving every FP16 boundary."""
    assert M >= 1 and H % 32 == 0 and rank % 64 == 0 and streams == 4
    small = M <= 8
    bm, bn = (8 if small else 16), 32
    if block_m is not None:
        if small or block_m not in (16, 32, 64, 128):
            raise ValueError("Unsupported HC up row tile")
        bm = block_m
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        A: T.Tensor((M, rank), T.float16),
        W: T.Tensor((streams * H, rank), T.bfloat16),
        Normed: T.Tensor((M, streams, H), T.float16),
        Out: T.Tensor((M, H), T.float16),
    ):
        with T.Kernel(T.ceildiv(M, bm), T.ceildiv(H, bn), threads=128) as (by, bx):
            T.import_source(HALF_MATH)
            a = T.alloc_shared((bm, 64), T.bfloat16)
            w = T.alloc_shared((streams * bn, 64), T.bfloat16)
            shape = (streams * bn, bm) if small else (bm, streams * bn)
            acc = T.alloc_fragment(shape, T.float32)
            rounded_up = T.alloc_shared(shape, T.float16)
            total = T.alloc_fragment((bm, bn), T.float32)
            T.annotate_layout(
                {
                    total: tilelang.Fragment(
                        (bm, bn),
                        forward_thread_fn=lambda i, j: (i % 4) * 32 + j,
                        forward_index_fn=lambda i, j: i // 4,
                    )
                }
            )
            T.clear(acc)
            T.clear(total)
            for kg in T.Pipelined(rank // 64, num_stages=2):
                for i, j in T.Parallel(bm, 64):
                    a[i, j] = 0
                    if by * bm + i < M:
                        a[i, j] = A[by * bm + i, kg * 64 + j]
                for n, j in T.Parallel(streams * bn, 64):
                    w[n, j] = W[(n // bn) * H + bx * bn + n % bn, kg * 64 + j]
                # N x 8 MMA avoids the sixteen-row activation tile for small
                # decode/verification batches. Preserve the same K traversal.
                if small:
                    T.gemm(w, a, acc, transpose_B=True)
                else:
                    T.gemm(a, w, acc, transpose_B=True)
            T.copy(acc, rounded_up)
            for branch in T.serial(streams):
                for i, j in T.Parallel(bm, bn, coalesced_width=T.int32(1)):
                    if by * bm + i < M:
                        up = (
                            rounded_up[branch * bn + j, i]
                            if small
                            else rounded_up[i, branch * bn + j]
                        )
                        gate = stream_sigmoid(T.cast(up, T.float32), "float16")
                        product = T.cast(
                            T.cast(gate, T.float32)
                            * T.cast(Normed[by * bm + i, branch, bx * bn + j], T.float32),
                            T.float16,
                        )
                        total[i, j] += T.cast(product, T.float32)
            for i, j in T.Parallel(bm, bn, coalesced_width=T.int32(1)):
                if by * bm + i < M:
                    Out[by * bm + i, bx * bn + j] = total[i, j] / streams

    return main


@orin_jit
def hc_injection(
    M: int, N: int, K: int, dtype: str = "float16", dynamic_rows: bool = False, block_m: int = 1
):
    """Narrow BF16 MMA with the same K16 accumulation as bulk projection.

    Cache a token tile and one weight row; each output channel owns a CTA.
    No split-K or floating sum changes with the logical token count.
    """
    from kernels.cuda.model.flash_next import scalar_bf16_projection

    if N != 4:
        raise ValueError("HC injection requires four stream gates")
    return scalar_bf16_projection.__wrapped__(
        M, K, dynamic_rows, outputs=N, block_m=block_m, dtype=dtype
    )


@orin_jit
def hc_down_partial(M: int, N: int, K: int, splits: int = 4, dynamic_rows: bool = False):
    """BF16 Tensor Core HC Down slices with FP32 partial sums.

    Partials are transient plan workspace, overwritten completely on every
    call. Do not round partials or apply SiLU before the final reduction.
    """
    if (
        any(type(x) is not int or x <= 0 for x in (M, N, K))
        or splits not in (2, 4, 8, 16)
        or K % (64 * splits)
    ):
        raise ValueError("Invalid HC split-K dimensions")
    # Small verification profiles repeatedly convert padded activation rows
    # within each K tile. Cache only live rows, retaining the four split sums
    # and the original BF16 MMA traversal. Large dynamic capacities keep the
    # streaming plan instead of reserving an oversized activation cache.
    cached = M <= 8
    live_rows = M if cached else 0
    bm, bn = 16, 64 if cached else 32
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        W: T.Tensor((N, K), T.bfloat16),
        Partials: T.Tensor((splits, M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(M, bm), T.ceildiv(N, bn), splits, threads=128) as (by, bx, part):
            a = T.alloc_shared((bm, 64), T.bfloat16)
            w = T.alloc_shared((bn, 64), T.bfloat16)
            acc = T.alloc_fragment((bm, bn), T.float32)
            if cached:
                live = T.alloc_shared((live_rows, K // splits), T.bfloat16)
                for i, j in T.Parallel(live_rows, K // splits):
                    live[i, j] = 0
                    if by * bm + i < M:
                        live[i, j] = A[by * bm + i, part * (K // splits) + j]
            T.clear(acc)
            for kg in T.Pipelined(K // (64 * splits), num_stages=2):
                for i, j in T.Parallel(bm, 64, coalesced_width=T.int32(1)):
                    a[i, j] = 0
                    if by * bm + i < M:
                        if cached:
                            a[i, j] = live[i, kg * 64 + j]
                        else:
                            a[i, j] = A[by * bm + i, part * (K // splits) + kg * 64 + j]
                T.copy(W[bx * bn, part * (K // splits) + kg * 64], w)
                T.gemm(a, w, acc, transpose_B=True)
            for i, j in T.Parallel(bm, bn):
                if by * bm + i < M and bx * bn + j < N:
                    Partials[part, by * bm + i, bx * bn + j] = acc[i, j]

    return main


@orin_jit
def hc_down_finish(M: int, N: int, splits: int = 4, streams: int = 4, dynamic_rows: bool = False):
    """Reduce FP32 HC Down slices, then round/divide/SiLU in original order."""
    if any(type(x) is not int or x <= 0 for x in (M, N, streams)) or splits not in (2, 4, 8, 16):
        raise ValueError("Invalid HC split-K epilogue dimensions")
    M = row_count(M, dynamic_rows)

    @T.prim_func
    def main(Partials: T.Tensor((splits, M, N), T.float32), Out: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(M * N, 128), threads=128) as block:
            acc = T.alloc_fragment((128,), T.float32)
            T.clear(acc)
            for part in T.serial(splits):
                for i in T.Parallel(128):
                    index = block * 128 + i
                    if index < M * N:
                        acc[i] += Partials[part, index // N, index % N]
            for i in T.Parallel(128):
                index = block * 128 + i
                if index < M * N:
                    rounded = T.cast(acc[i], T.float16)
                    value = T.cast(
                        T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32
                    )
                    Out[index // N, index % N] = value / (1 + T.exp(-value))

    return main


@orin_jit
def bf16_projection_small(
    M: int,
    N: int,
    K: int,
    *,
    splits: int = 1,
    block_m: int = 8,
    block_n: int = 16,
    block_k: int = 128,
    stages: int = 2,
    threads: int = 64,
    dynamic_rows: bool = False,
    padded_inputs: bool = False,
):
    """Weight-left BF16 Tensor Core projection for decode, lookup, and mixed packets.

    Preserves the exact m16n8k16 K-traversal and 4-stream split layout of
    bf16_rows_kernel_kernel while raising SM occupancy on small M and using
    vectorized cp.async loads on full-capacity workspaces when padded_inputs=True.
    """
    if (
        any(
            type(x) is not int or x <= 0
            for x in (M, N, K, splits, block_m, block_n, block_k, stages, threads)
        )
        or splits not in (1, 4)
        or block_m not in (8, 16, 32, 64)
        or block_n not in (16, 32, 64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % (block_k * splits)
        or threads not in (32, 64, 128)
        or (padded_inputs and (not dynamic_rows or M % block_m))
    ):
        raise ValueError("Invalid small BF16 projection tile")
    sub_k = K // splits
    cap = M
    M = row_count(M, dynamic_rows)
    a_rows = cap if padded_inputs else M

    if splits == 1:

        @T.prim_func
        def bf16_small_router(
            A: T.Tensor((a_rows, K), T.float16),
            Weight: T.Tensor((N, K), T.bfloat16),
            Output: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(T.ceildiv(M, block_m), N // block_n, 1, threads=threads) as (by, bx, _):
                w = T.alloc_shared((block_n, block_k), T.bfloat16)
                a_f16 = T.alloc_shared((block_m, block_k), T.float16) if padded_inputs else None
                a = T.alloc_shared((block_m, block_k), T.bfloat16)
                acc = T.alloc_fragment((block_n, block_m), T.float32)
                T.clear(acc)
                for kg in T.Pipelined(sub_k // block_k, num_stages=stages):
                    T.copy(Weight[bx * block_n, kg * block_k], w)
                    if padded_inputs:
                        T.copy(A[by * block_m, kg * block_k], a_f16)
                        for i, j in T.Parallel(block_m, block_k):
                            a[i, j] = T.cast(a_f16[i, j], T.bfloat16)
                    else:
                        for i, j in T.Parallel(block_m, block_k, coalesced_width=T.int32(1)):
                            a[i, j] = 0
                            if by * block_m + i < M:
                                a[i, j] = A[by * block_m + i, kg * block_k + j]
                    T.gemm(w, a, acc, transpose_B=True)
                for n, m_idx in T.Parallel(block_n, block_m, coalesced_width=T.int32(1)):
                    if by * block_m + m_idx < M:
                        Output[by * block_m + m_idx, bx * block_n + n] = acc[n, m_idx]

        return bf16_small_router

    @T.prim_func
    def bf16_small_split(
        A: T.Tensor((a_rows, K), T.float16),
        Weight: T.Tensor((N, K), T.bfloat16),
        Output: T.Tensor((splits, M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(M, block_m), N // block_n, splits, threads=threads) as (
            by,
            bx,
            part,
        ):
            w = T.alloc_shared((block_n, block_k), T.bfloat16)
            a_f16 = T.alloc_shared((block_m, block_k), T.float16) if padded_inputs else None
            a = T.alloc_shared((block_m, block_k), T.bfloat16)
            acc = T.alloc_fragment((block_n, block_m), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(sub_k // block_k, num_stages=stages):
                offset = part * sub_k + kg * block_k
                T.copy(Weight[bx * block_n, offset], w)
                if padded_inputs:
                    T.copy(A[by * block_m, offset], a_f16)
                    for i, j in T.Parallel(block_m, block_k):
                        a[i, j] = T.cast(a_f16[i, j], T.bfloat16)
                else:
                    for i, j in T.Parallel(block_m, block_k, coalesced_width=T.int32(1)):
                        a[i, j] = 0
                        if by * block_m + i < M:
                            a[i, j] = A[by * block_m + i, offset + j]
                T.gemm(w, a, acc, transpose_B=True)
            for n, m_idx in T.Parallel(block_n, block_m, coalesced_width=T.int32(1)):
                if by * block_m + m_idx < M:
                    Output[part, by * block_m + m_idx, bx * block_n + n] = acc[n, m_idx]

    return bf16_small_split


_HC_INJECT_DOT8 = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float hc_dot8_f16_bf16(const void* a_ptr, const void* w_ptr) {
    uint4 av = *reinterpret_cast<const uint4*>(a_ptr);
    uint4 wv = *reinterpret_cast<const uint4*>(w_ptr);
    const __half* ah = reinterpret_cast<const __half*>(&av);
    const unsigned short* wh = reinterpret_cast<const unsigned short*>(&wv);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float fa = __half2float(ah[i]);
        unsigned short ab;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(ab) : "f"(fa));
        float af = __uint_as_float(static_cast<unsigned>(ab) << 16);
        float wf = __uint_as_float(static_cast<unsigned>(wh[i]) << 16);
        sum = fmaf(af, wf, sum);
    }
    return sum;
}
"""


@orin_jit
def hc_injection_fast(
    M: int,
    K: int = 10240,
    outputs: int = 4,
    dynamic_rows: bool = False,
):
    """Full-SM 128-bit vectorized HC injection dot product with BF16 input rounding."""
    if any(type(x) is not int or x <= 0 for x in (M, K, outputs)) or K % 1024:
        raise ValueError("Invalid fast HC injection geometry")
    M = row_count(M, dynamic_rows)
    chunks = K // 1024  # 128 threads * 8 elements = 1024 elements per step

    @T.prim_func
    def hc_inject_vec(
        A: T.Tensor((M, K), T.float16),
        Weight: T.Tensor((outputs, K), T.bfloat16),
        Output: T.Tensor((M, outputs), T.float16),
    ):
        with T.Kernel(M, outputs, threads=128) as (row, col):
            T.import_source(_HC_INJECT_DOT8)
            partial = T.alloc_fragment((128,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            T.clear(partial)
            for step in T.unroll(chunks):
                for t in T.Parallel(128):
                    offset = step * 1024 + t * 8
                    partial[t] += T.call_pure_extern(
                        "float32",
                        "hc_dot8_f16_bf16",
                        T.access_ptr(A[row, offset], "r", 8),
                        T.access_ptr(Weight[col, offset], "r", 8),
                    )
            T.reduce_sum(partial, total, dim=0)
            if T.get_thread_binding() == 0:
                Output[row, col] = T.cast(total[0], T.float16)

    return hc_inject_vec


@orin_jit
def shexp_gate_fast(
    M: int,
    K: int = 2560,
    dynamic_rows: bool = False,
):
    """Vectorized 128-bit shared-expert gate dot product with BF16 input rounding."""
    if any(type(x) is not int or x <= 0 for x in (M, K)) or K % 512:
        raise ValueError("Invalid fast shared-expert gate geometry")
    M = row_count(M, dynamic_rows)
    chunks = K // 512  # 64 threads * 8 elements = 512 elements per step

    @T.prim_func
    def shexp_gate_vec(
        A: T.Tensor((M, K), T.float16),
        Weight: T.Tensor((1, K), T.bfloat16),
        Output: T.Tensor((M, 1), T.float16),
    ):
        with T.Kernel(M, threads=64) as row:
            T.import_source(_HC_INJECT_DOT8)
            partial = T.alloc_fragment((64,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            T.clear(partial)
            for step in T.unroll(chunks):
                for t in T.Parallel(64):
                    offset = step * 512 + t * 8
                    partial[t] += T.call_pure_extern(
                        "float32",
                        "hc_dot8_f16_bf16",
                        T.access_ptr(A[row, offset], "r", 8),
                        T.access_ptr(Weight[0, offset], "r", 8),
                    )
            T.reduce_sum(partial, total, dim=0)
            if T.get_thread_binding() == 0:
                Output[row, 0] = T.cast(total[0], T.float16)

    return shexp_gate_vec


@orin_jit
def hc_down_direct_silu(
    M: int,
    N: int = 320,
    K: int = 10240,
    *,
    streams: int = 4,
    block_m: int = 8,
    block_n: int = 32,
    block_k: int = 128,
    stages: int = 4,
    threads: int = 64,
    dynamic_rows: bool = True,
    padded_inputs: bool = True,
):
    """Single-kernel weight-left BF16 Tensor Core HC down + /streams + SiLU.

    Eliminates split-K Partials DRAM traffic and the separate hc_down_finish kernel
    on small decode/verify batches while preserving exact FP16 rounding boundaries
    before division and SiLU.
    """
    if (
        any(
            type(x) is not int or x <= 0
            for x in (M, N, K, streams, block_m, block_n, block_k, stages, threads)
        )
        or block_m not in (8, 16, 32, 64)
        or block_n not in (16, 32, 64, 128)
        or block_k not in (64, 128)
        or N % block_n
        or K % block_k
        or threads not in (32, 64, 128)
        or stages > 6
        or (padded_inputs and (not dynamic_rows or M % block_m))
    ):
        raise ValueError("Invalid fused HC down + SiLU geometry")
    cap = M
    M = row_count(M, dynamic_rows)
    a_rows = cap if padded_inputs else M

    @T.prim_func
    def hc_down_silu_direct(
        A: T.Tensor((a_rows, K), T.float16),
        Weight: T.Tensor((N, K), T.bfloat16),
        Output: T.Tensor((M, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(M, block_m), N // block_n, threads=threads) as (by, bx):
            w = T.alloc_shared((block_n, block_k), T.bfloat16)
            a_f16 = T.alloc_shared((block_m, block_k), T.float16) if padded_inputs else None
            a = T.alloc_shared((block_m, block_k), T.bfloat16)
            acc = T.alloc_fragment((block_n, block_m), T.float32)
            T.clear(acc)
            for kg in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(Weight[bx * block_n, kg * block_k], w)
                if padded_inputs:
                    T.copy(A[by * block_m, kg * block_k], a_f16)
                    for i, j in T.Parallel(block_m, block_k):
                        a[i, j] = T.cast(a_f16[i, j], T.bfloat16)
                else:
                    for i, j in T.Parallel(block_m, block_k, coalesced_width=T.int32(1)):
                        a[i, j] = 0
                        if by * block_m + i < M:
                            a[i, j] = A[by * block_m + i, kg * block_k + j]
                T.gemm(w, a, acc, transpose_B=True)
            for n, m_idx in T.Parallel(block_n, block_m, coalesced_width=T.int32(1)):
                if by * block_m + m_idx < M:
                    rounded = T.cast(acc[n, m_idx], T.float16)
                    value = T.cast(
                        T.cast(T.cast(rounded, T.float32) / streams, T.float16), T.float32
                    )
                    Output[by * block_m + m_idx, bx * block_n + n] = value / (1.0 + T.exp(-value))

    return hc_down_silu_direct


_HC13_EXPAND_SOURCE = (
    HALF_MATH
    + r"""
__device__ __forceinline__ unsigned long long hc_expand13_four(unsigned m, unsigned q, unsigned e) {
    unsigned s0 = (m & 255u) | ((m & 0xff00u) << 8);
    unsigned s1 = ((m >> 16) & 255u) | ((m & 0xff000000u) >> 8);
    unsigned q0 = (q & 31u) | ((q & 0x3e0u) << 11);
    unsigned q1 = ((q >> 10) & 31u) | ((q & 0xf8000u) << 1);
    unsigned base = e | (e << 16);
    unsigned v0 = (s0 & 0x007f007fu) | ((s0 & 0x00800080u) << 8) | ((q0 + base) << 7);
    unsigned v1 = (s1 & 0x007f007fu) | ((s1 & 0x00800080u) << 8) | ((q1 + base) << 7);
    return v0 | (static_cast<unsigned long long>(v1) << 32);
}
__device__ __forceinline__ unsigned hc_extract_q20(const unsigned* hi_row, int col16) {
    int bit = col16 * 20;
    int w = bit >> 5;
    int sh = bit & 31;
    unsigned lo_w = hi_row[w];
    unsigned hi_w = hi_row[w < 9 ? w + 1 : 9];
    return __funnelshift_r(lo_w, hi_w, sh) & 0xfffffu;
}
__device__ __forceinline__ void hc_store13_four_raw(void* p, unsigned long long v) {
    *reinterpret_cast<unsigned long long*>(p) = v;
}
__device__ __forceinline__ void hc_store_bf_bits_raw(void* p, unsigned int bits) {
    *reinterpret_cast<unsigned short*>(p) = static_cast<unsigned short>(bits);
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def hc_up13_vector_project(
    M: int,
    H: int = 2560,
    rank: int = 320,
    *,
    block_m: int = 8,
    dynamic_rows: bool = True,
    from_partials: bool = False,
    num_patches: int = 0,
):
    """Build 13-bit packed HC up projection + sigmoid stream mix without inner sync barriers.

    When from_partials=True, fuses the 4-split hc_down_finish reduction + /4 + SiLU
    directly into the A tile load prologue (bit-identical to hc_down_finish + hc_up13).
    When num_patches > 0, applies exact BF16 outlier patches to the expanded weight tile.
    """
    if (
        any(type(x) is not int or x <= 0 for x in (M, H, rank, block_m))
        or block_m not in (8, 16, 32)
        or H % 32
        or rank % 64
        or type(num_patches) is not int
        or num_patches < 0
    ):
        raise ValueError("Invalid HC13 vector projection geometry")
    BM, BN, BK = block_m, 32, 64
    tiles_n = H // BN
    kg_count = rank // BK
    M = row_count(M, dynamic_rows)

    @T.macro
    def body(A, Partials, Hi, Lo, Normed, Out, Patches, base_exp):
        with T.Kernel(T.ceildiv(M, BM), tiles_n, threads=128) as (by, bx):
            T.import_source(_HC13_EXPAND_SOURCE)
            tid = T.get_thread_binding()
            lo = T.alloc_shared((4 * BN, 16), T.uint32)
            hi = T.alloc_shared((4 * BN, 10), T.uint32)
            w = T.alloc_shared((4 * BN, BK), T.bfloat16)
            a = T.alloc_shared((BM, BK), T.bfloat16)
            rounded = T.alloc_shared((4 * BN, BM), T.float16)
            acc = T.alloc_fragment((4 * BN, BM), T.float32)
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
            for i in T.unroll(4):
                idx = i * 512 + tid * 4
                T.ptx_cp_async(
                    T.access_ptr(lo[idx // 16, idx % 16], "w", 4),
                    T.access_ptr(Lo[bx, 0, idx // 16, idx % 16], "r", 4),
                    4,
                )
            for i in T.unroll(5):
                idx = i * 256 + tid * 2
                T.ptx_cp_async(
                    T.access_ptr(hi[idx // 10, idx % 10], "w", 2),
                    T.access_ptr(Hi[bx, 0, idx // 10, idx % 10], "r", 2),
                    2,
                )
            T.ptx_commit_group()
            for kg in T.serial(kg_count):
                for r, c in T.Parallel(BM, BK):
                    if by * BM + r < M:
                        if from_partials:
                            acc_p = (
                                Partials[0, by * BM + r, kg * BK + c]
                                + Partials[1, by * BM + r, kg * BK + c]
                                + Partials[2, by * BM + r, kg * BK + c]
                                + Partials[3, by * BM + r, kg * BK + c]
                            )
                            rounded_p = T.cast(acc_p, T.float16)
                            val_p = T.cast(
                                T.cast(T.cast(rounded_p, T.float32) * 0.25, T.float16),
                                T.float32,
                            )
                            silu_p = T.cast(val_p / (1.0 + T.exp(-val_p)), T.float16)
                            a[r, c] = T.cast(silu_p, T.bfloat16)
                        else:
                            a[r, c] = T.cast(A[by * BM + r, kg * BK + c], T.bfloat16)
                    else:
                        a[r, c] = T.bfloat16(0)
                T.ptx_wait_group(0)
                T.sync_threads()
                row_off = tid >> 4
                col16 = tid & 15
                for g in T.unroll(16):
                    row = g * 8 + row_off
                    q = T.call_pure_extern(
                        "uint32", "hc_extract_q20", T.access_ptr(hi[row, 0], "r", 10), col16
                    )
                    v = T.call_pure_extern(
                        "uint64",
                        "hc_expand13_four",
                        lo[row, col16],
                        q,
                        T.cast(base_exp, T.uint32),
                    )
                    T.call_extern(
                        "void", "hc_store13_four_raw", T.access_ptr(w[row, col16 * 4], "w", 4), v
                    )
                if num_patches > 0:
                    T.sync_threads()
                    if tid == 0:
                        for pid in T.unroll(num_patches):
                            patch = Patches[pid]
                            tile_id = T.cast(patch >> T.uint64(16), T.int32) >> 13
                            if tile_id == bx * kg_count + kg:
                                local = T.cast(patch >> T.uint64(16), T.int32) & 8191
                                p_row = local >> 6
                                p_col = local & 63
                                bits = T.cast(patch & T.uint64(65535), T.uint32)
                                T.call_extern(
                                    "void",
                                    "hc_store_bf_bits_raw",
                                    T.access_ptr(w[p_row, p_col], "w", 1),
                                    bits,
                                )
                T.sync_threads()
                if kg + 1 < kg_count:
                    for i in T.unroll(4):
                        idx = i * 512 + tid * 4
                        T.ptx_cp_async(
                            T.access_ptr(lo[idx // 16, idx % 16], "w", 4),
                            T.access_ptr(Lo[bx, kg + 1, idx // 16, idx % 16], "r", 4),
                            4,
                        )
                    for i in T.unroll(5):
                        idx = i * 256 + tid * 2
                        T.ptx_cp_async(
                            T.access_ptr(hi[idx // 10, idx % 10], "w", 2),
                            T.access_ptr(Hi[bx, kg + 1, idx // 10, idx % 10], "r", 2),
                            2,
                        )
                    T.ptx_commit_group()
                T.gemm(w, a, acc, transpose_B=True)
                T.sync_threads()
            T.copy(acc, rounded)
            T.clear(total)
            T.sync_threads()
            for branch in T.serial(4):
                for i, j in T.Parallel(BM, BN):
                    if by * BM + i < M:
                        gate = stream_sigmoid(
                            T.cast(rounded[branch * BN + j, i], T.float32), "float16"
                        )
                        prod = T.cast(
                            T.cast(gate, T.float32)
                            * T.cast(Normed[by * BM + i, branch, bx * BN + j], T.float32),
                            T.float16,
                        )
                        total[i, j] += T.cast(prod, T.float32)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < M:
                    Out[by * BM + i, bx * BN + j] = total[i, j] / 4

    if from_partials and num_patches > 0:

        @T.prim_func
        def hc_up13_vector_project(
            Partials: T.Tensor((4, M, rank), T.float32),
            Hi: T.Tensor((tiles_n, kg_count, 4 * BN, 10), T.uint32),
            Lo: T.Tensor((tiles_n, kg_count, 4 * BN, 16), T.uint32),
            Normed: T.Tensor((M, 4, H), T.float16),
            Out: T.Tensor((M, H), T.float16),
            Patches: T.Tensor((num_patches,), T.uint64),
            base_exp: T.int32,
        ):
            body(Out, Partials, Hi, Lo, Normed, Out, Patches, base_exp)

        return hc_up13_vector_project
    if from_partials:

        @T.prim_func
        def hc_up13_vector_project(
            Partials: T.Tensor((4, M, rank), T.float32),
            Hi: T.Tensor((tiles_n, kg_count, 4 * BN, 10), T.uint32),
            Lo: T.Tensor((tiles_n, kg_count, 4 * BN, 16), T.uint32),
            Normed: T.Tensor((M, 4, H), T.float16),
            Out: T.Tensor((M, H), T.float16),
            base_exp: T.int32,
        ):
            body(Out, Partials, Hi, Lo, Normed, Out, Hi, base_exp)

        return hc_up13_vector_project
    if num_patches > 0:

        @T.prim_func
        def hc_up13_vector_project(
            A: T.Tensor((M, rank), T.float16),
            Hi: T.Tensor((tiles_n, kg_count, 4 * BN, 10), T.uint32),
            Lo: T.Tensor((tiles_n, kg_count, 4 * BN, 16), T.uint32),
            Normed: T.Tensor((M, 4, H), T.float16),
            Out: T.Tensor((M, H), T.float16),
            Patches: T.Tensor((num_patches,), T.uint64),
            base_exp: T.int32,
        ):
            body(A, Out, Hi, Lo, Normed, Out, Patches, base_exp)

        return hc_up13_vector_project

    @T.prim_func
    def hc_up13_vector_project(
        A: T.Tensor((M, rank), T.float16),
        Hi: T.Tensor((tiles_n, kg_count, 4 * BN, 10), T.uint32),
        Lo: T.Tensor((tiles_n, kg_count, 4 * BN, 16), T.uint32),
        Normed: T.Tensor((M, 4, H), T.float16),
        Out: T.Tensor((M, H), T.float16),
        base_exp: T.int32,
    ):
        body(A, Out, Hi, Lo, Normed, Out, Hi, base_exp)

    return hc_up13_vector_project


_SSM_AB_GB_FUSED_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_ssm_ab_gb_dp4a(
    const signed char* __restrict__ A,
    const void* __restrict__ AS_v,
    const signed char* __restrict__ Wa,
    const void* __restrict__ WSa_v,
    const signed char* __restrict__ Wb,
    const void* __restrict__ WSb_v,
    const float* __restrict__ DtBias,
    const float* __restrict__ ALog,
    float* __restrict__ G_out,
    float* __restrict__ Beta_out,
    int M, int head_block
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = head_block * 4 + warp;
    const int* wa_p = reinterpret_cast<const int*>(Wa + static_cast<size_t>(head) * 2560);
    const int* wb_p = reinterpret_cast<const int*>(Wb + static_cast<size_t>(head) * 2560);
    const __half* as_p = static_cast<const __half*>(AS_v);
    float wsa = __half2float(static_cast<const __half*>(WSa_v)[head]);
    float wsb = __half2float(static_cast<const __half*>(WSb_v)[head]);
    float dt_b = DtBias[head];
    float neg_exp_a = -expf(ALog[head]);

    int acc_a[16];
    int acc_b[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { acc_a[r] = 0; acc_b[r] = 0; }

    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        int w_idx = step * 128 + lane * 4;
        int4 wa4 = *reinterpret_cast<const int4*>(wa_p + w_idx);
        int4 wb4 = *reinterpret_cast<const int4*>(wb_p + w_idx);
        for (int r = 0; r < M; ++r) {
            int4 a4 = *reinterpret_cast<const int4*>(
                reinterpret_cast<const int*>(A + static_cast<size_t>(r) * 2560) + w_idx
            );
            acc_a[r] = __dp4a(a4.x, wa4.x, acc_a[r]);
            acc_a[r] = __dp4a(a4.y, wa4.y, acc_a[r]);
            acc_a[r] = __dp4a(a4.z, wa4.z, acc_a[r]);
            acc_a[r] = __dp4a(a4.w, wa4.w, acc_a[r]);
            acc_b[r] = __dp4a(a4.x, wb4.x, acc_b[r]);
            acc_b[r] = __dp4a(a4.y, wb4.y, acc_b[r]);
            acc_b[r] = __dp4a(a4.z, wb4.z, acc_b[r]);
            acc_b[r] = __dp4a(a4.w, wb4.w, acc_b[r]);
        }
    }
    for (int r = 0; r < M; ++r) {
        int sa = acc_a[r], sb = acc_b[r];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sa += __shfl_xor_sync(0xffffffffu, sa, mask);
            sb += __shfl_xor_sync(0xffffffffu, sb, mask);
        }
        if (lane == 0) {
            float asc = __half2float(as_p[r]);
            float alpha = __half2float(__float2half_rn(static_cast<float>(sa) * (wsa * asc)));
            float beta_raw = __half2float(__float2half_rn(static_cast<float>(sb) * (wsb * asc)));
            float x = alpha + dt_b;
            float sp = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
            G_out[static_cast<size_t>(r) * 48 + head] = neg_exp_a * sp;
            float eb = expf(-fabsf(beta_raw));
            Beta_out[static_cast<size_t>(r) * 48 + head] =
                (beta_raw >= 0.0f) ? (1.0f / (1.0f + eb)) : (eb / (1.0f + eb));
        }
    }
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def ssm_alpha_beta_g_beta_fused(M: int, dynamic_rows: bool = True):
    """Fused ssm_alpha + ssm_beta + g/beta decay kernel for M <= 16 decode/lookup."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused SSM alpha/beta/g_beta rows")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def ssm_ab_gb_fused(
        A: T.Tensor((m, 2560), T.int8),
        AS: T.Tensor((m, 1), T.float16),
        Wa: T.Tensor((48, 2560), T.int8),
        WSa: T.Tensor((48,), T.float16),
        Wb: T.Tensor((48, 2560), T.int8),
        WSb: T.Tensor((48,), T.float16),
        DtBias: T.Tensor((48,), T.float32),
        ALog: T.Tensor((48,), T.float32),
        G: T.Tensor((m, 48), T.float32),
        Beta: T.Tensor((m, 48), T.float32),
    ):
        with T.Kernel(12, threads=128) as hb:
            T.import_source(_SSM_AB_GB_FUSED_SOURCE)
            T.call_extern(
                "void",
                "orinfer_ssm_ab_gb_dp4a",
                T.access_ptr(A[0, 0], "r", m * 2560),
                T.access_ptr(AS[0, 0], "r", m),
                T.access_ptr(Wa[0, 0], "r", 48 * 2560),
                T.access_ptr(WSa[0], "r", 48),
                T.access_ptr(Wb[0, 0], "r", 48 * 2560),
                T.access_ptr(WSb[0], "r", 48),
                T.access_ptr(DtBias[0], "r", 48),
                T.access_ptr(ALog[0], "r", 48),
                T.access_ptr(G[0, 0], "w", m * 48),
                T.access_ptr(Beta[0, 0], "w", m * 48),
                m,
                hb,
            )

    return ssm_ab_gb_fused


_SSM_AB_ONLY_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ int ssm_dp4a4(int4 a, int4 w, int acc) {
    acc = __dp4a(a.x, w.x, acc);
    acc = __dp4a(a.y, w.y, acc);
    acc = __dp4a(a.z, w.z, acc);
    acc = __dp4a(a.w, w.w, acc);
    return acc;
}
__device__ __forceinline__ int ssm_wsum(int s) {
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}
__device__ __forceinline__ void orinfer_ssm_ab_dp4a(
    const signed char* __restrict__ A,
    const void* __restrict__ AS_v,
    const signed char* __restrict__ Wa,
    const void* __restrict__ WSa_v,
    const signed char* __restrict__ Wb,
    const void* __restrict__ WSb_v,
    void* __restrict__ OutA_v,
    void* __restrict__ OutB_v,
    int M, int head_block, int row_block
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = head_block * 4 + warp;
    const int r0 = row_block * 4;
    const int m_live = (M - r0 < 4) ? (M - r0) : 4;
    if (m_live <= 0) return;
    const int* wa_p = reinterpret_cast<const int*>(Wa + static_cast<size_t>(head) * 2560);
    const int* wb_p = reinterpret_cast<const int*>(Wb + static_cast<size_t>(head) * 2560);
    const int* a0_p = reinterpret_cast<const int*>(A + static_cast<size_t>(r0) * 2560);
    const int* a1_p = reinterpret_cast<const int*>(A + static_cast<size_t>(r0 + (m_live > 1 ? 1 : 0)) * 2560);
    const int* a2_p = reinterpret_cast<const int*>(A + static_cast<size_t>(r0 + (m_live > 2 ? 2 : 0)) * 2560);
    const int* a3_p = reinterpret_cast<const int*>(A + static_cast<size_t>(r0 + (m_live > 3 ? 3 : 0)) * 2560);
    const __half* as_p = static_cast<const __half*>(AS_v);
    float wsa = __half2float(static_cast<const __half*>(WSa_v)[head]);
    float wsb = __half2float(static_cast<const __half*>(WSb_v)[head]);
    __half* oa = static_cast<__half*>(OutA_v);
    __half* ob = static_cast<__half*>(OutB_v);
    int aa0 = 0, aa1 = 0, aa2 = 0, aa3 = 0;
    int ab0 = 0, ab1 = 0, ab2 = 0, ab3 = 0;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        int w_idx = step * 128 + lane * 4;
        int4 wa4 = *reinterpret_cast<const int4*>(wa_p + w_idx);
        int4 wb4 = *reinterpret_cast<const int4*>(wb_p + w_idx);
        int4 x0 = *reinterpret_cast<const int4*>(a0_p + w_idx);
        aa0 = ssm_dp4a4(x0, wa4, aa0); ab0 = ssm_dp4a4(x0, wb4, ab0);
        if (m_live > 1) {
            int4 x1 = *reinterpret_cast<const int4*>(a1_p + w_idx);
            aa1 = ssm_dp4a4(x1, wa4, aa1); ab1 = ssm_dp4a4(x1, wb4, ab1);
        }
        if (m_live > 2) {
            int4 x2 = *reinterpret_cast<const int4*>(a2_p + w_idx);
            aa2 = ssm_dp4a4(x2, wa4, aa2); ab2 = ssm_dp4a4(x2, wb4, ab2);
        }
        if (m_live > 3) {
            int4 x3 = *reinterpret_cast<const int4*>(a3_p + w_idx);
            aa3 = ssm_dp4a4(x3, wa4, aa3); ab3 = ssm_dp4a4(x3, wb4, ab3);
        }
    }
    auto emit = [&](int r_off, int sa, int sb) {
        sa = ssm_wsum(sa);
        sb = ssm_wsum(sb);
        if (lane == 0) {
            int r = r0 + r_off;
            float asc = __half2float(as_p[r]);
            oa[static_cast<size_t>(r) * 48 + head] = __float2half_rn(static_cast<float>(sa) * (wsa * asc));
            ob[static_cast<size_t>(r) * 48 + head] = __float2half_rn(static_cast<float>(sb) * (wsb * asc));
        }
    };
    emit(0, aa0, ab0);
    if (m_live > 1) emit(1, aa1, ab1);
    if (m_live > 2) emit(2, aa2, ab2);
    if (m_live > 3) emit(3, aa3, ab3);
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def ssm_alpha_beta_fused(M: int, dynamic_rows: bool = True):
    """Fused ssm_alpha + ssm_beta (48+48 x 2560 W8 DP4A) with spill-free BM=4 register tiles."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused SSM alpha/beta rows")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def ssm_ab_fused(
        A: T.Tensor((m, 2560), T.int8),
        AS: T.Tensor((m, 1), T.float16),
        Wa: T.Tensor((48, 2560), T.int8),
        WSa: T.Tensor((48,), T.float16),
        Wb: T.Tensor((48, 2560), T.int8),
        WSb: T.Tensor((48,), T.float16),
        OutA: T.Tensor((m, 48), T.float16),
        OutB: T.Tensor((m, 48), T.float16),
    ):
        with T.Kernel(12, T.ceildiv(m, 4), threads=128) as (hb, rb):
            T.import_source(_SSM_AB_ONLY_SOURCE)
            T.call_extern(
                "void",
                "orinfer_ssm_ab_dp4a",
                T.access_ptr(A[0, 0], "r", m * 2560),
                T.access_ptr(AS[0, 0], "r", m),
                T.access_ptr(Wa[0, 0], "r", 48 * 2560),
                T.access_ptr(WSa[0], "r", 48),
                T.access_ptr(Wb[0, 0], "r", 48 * 2560),
                T.access_ptr(WSb[0], "r", 48),
                T.access_ptr(OutA[0, 0], "w", m * 48),
                T.access_ptr(OutB[0, 0], "w", m * 48),
                m,
                hb,
                rb,
            )

    return ssm_ab_fused


_QSA_KVI_FUSED_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ int qsa_dp4a4(int4 a, int4 w, int acc) {
    acc = __dp4a(a.x, w.x, acc);
    acc = __dp4a(a.y, w.y, acc);
    acc = __dp4a(a.z, w.z, acc);
    acc = __dp4a(a.w, w.w, acc);
    return acc;
}
__device__ __forceinline__ int qsa_wsum(int s) {
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}
__device__ __forceinline__ void orinfer_qsa_kvi_dp4a(
    const signed char* __restrict__ A,
    const void* __restrict__ AS_v,
    const signed char* __restrict__ Wk, const void* __restrict__ WSk_v, void* __restrict__ Ok_v,
    const signed char* __restrict__ Wv, const void* __restrict__ WSv_v, void* __restrict__ Ov_v,
    const signed char* __restrict__ Wi, const void* __restrict__ WSi_v, void* __restrict__ Oi_v,
    int M, int out_block, int row_block
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = row_block * 8;
    const int m_live = (M - r0 < 8) ? (M - r0) : 8;
    if (m_live <= 0) return;
    const int g_out = out_block * 4 + warp;
    const signed char* Wp;
    float ws;
    __half* Op;
    int out_stride, out_col;
    if (g_out < 512) {
        out_col = g_out; out_stride = 512;
        Wp = Wk + static_cast<size_t>(out_col) * 2560;
        ws = __half2float(static_cast<const __half*>(WSk_v)[out_col]);
        Op = static_cast<__half*>(Ok_v);
    } else if (g_out < 1024) {
        out_col = g_out - 512; out_stride = 512;
        Wp = Wv + static_cast<size_t>(out_col) * 2560;
        ws = __half2float(static_cast<const __half*>(WSv_v)[out_col]);
        Op = static_cast<__half*>(Ov_v);
    } else {
        out_col = g_out - 1024; out_stride = 640;
        Wp = Wi + static_cast<size_t>(out_col) * 2560;
        ws = __half2float(static_cast<const __half*>(WSi_v)[out_col]);
        Op = static_cast<__half*>(Oi_v);
    }
    const int* wi = reinterpret_cast<const int*>(Wp);
    const __half* asp = static_cast<const __half*>(AS_v);
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int acc4 = 0, acc5 = 0, acc6 = 0, acc7 = 0;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        int idx = step * 128 + lane * 4;
        int4 w4 = *reinterpret_cast<const int4*>(wi + idx);
        auto load_a = [&](int off) -> int4 {
            return *reinterpret_cast<const int4*>(
                reinterpret_cast<const int*>(A + static_cast<size_t>(r0 + off) * 2560) + idx
            );
        };
        acc0 = qsa_dp4a4(load_a(0), w4, acc0);
        if (m_live > 1) acc1 = qsa_dp4a4(load_a(1), w4, acc1);
        if (m_live > 2) acc2 = qsa_dp4a4(load_a(2), w4, acc2);
        if (m_live > 3) acc3 = qsa_dp4a4(load_a(3), w4, acc3);
        if (m_live > 4) acc4 = qsa_dp4a4(load_a(4), w4, acc4);
        if (m_live > 5) acc5 = qsa_dp4a4(load_a(5), w4, acc5);
        if (m_live > 6) acc6 = qsa_dp4a4(load_a(6), w4, acc6);
        if (m_live > 7) acc7 = qsa_dp4a4(load_a(7), w4, acc7);
    }
    auto emit = [&](int off, int s) {
        s = qsa_wsum(s);
        if (lane == 0) {
            int r = r0 + off;
            Op[static_cast<size_t>(r) * out_stride + out_col] =
                __float2half_rn(static_cast<float>(s) * (ws * __half2float(asp[r])));
        }
    };
    emit(0, acc0);
    if (m_live > 1) emit(1, acc1);
    if (m_live > 2) emit(2, acc2);
    if (m_live > 3) emit(3, acc3);
    if (m_live > 4) emit(4, acc4);
    if (m_live > 5) emit(5, acc5);
    if (m_live > 6) emit(6, acc6);
    if (m_live > 7) emit(7, acc7);
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def qsa_kvi_fused(M: int, dynamic_rows: bool = True):
    """Fused QSA attn_k(512) + attn_v(512) + index_qk(640) W8 DP4A with spill-free BM=8 register tiles."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused QSA KVI rows")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def qsa_kvi_dp4a(
        A: T.Tensor((m, 2560), T.int8),
        AS: T.Tensor((m, 1), T.float16),
        Wk: T.Tensor((512, 2560), T.int8),
        WSk: T.Tensor((512,), T.float16),
        Ok: T.Tensor((m, 512), T.float16),
        Wv: T.Tensor((512, 2560), T.int8),
        WSv: T.Tensor((512,), T.float16),
        Ov: T.Tensor((m, 512), T.float16),
        Wi: T.Tensor((640, 2560), T.int8),
        WSi: T.Tensor((640,), T.float16),
        Oi: T.Tensor((m, 640), T.float16),
    ):
        with T.Kernel(416, T.ceildiv(m, 8), threads=128) as (ob, rb):
            T.import_source(_QSA_KVI_FUSED_SOURCE)
            T.call_extern(
                "void",
                "orinfer_qsa_kvi_dp4a",
                T.access_ptr(A[0, 0], "r", m * 2560),
                T.access_ptr(AS[0, 0], "r", m),
                T.access_ptr(Wk[0, 0], "r", 512 * 2560),
                T.access_ptr(WSk[0], "r", 512),
                T.access_ptr(Ok[0, 0], "w", m * 512),
                T.access_ptr(Wv[0, 0], "r", 512 * 2560),
                T.access_ptr(WSv[0], "r", 512),
                T.access_ptr(Ov[0, 0], "w", m * 512),
                T.access_ptr(Wi[0, 0], "r", 640 * 2560),
                T.access_ptr(WSi[0], "r", 640),
                T.access_ptr(Oi[0, 0], "w", m * 640),
                m,
                ob,
                rb,
            )

    return qsa_kvi_dp4a


_MOE_HC_DECODE_FUSED_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float orinfer_mh_sig_f16_2x(float inj_f16_val) {
    float raw = __half2float(__float2half_rn(inj_f16_val * 0.25f));
    float sig = __half2float(__float2half_rn(1.0f / (1.0f + __expf(-raw))));
    return __half2float(__float2half_rn(2.0f * sig));
}
__device__ __forceinline__ float orinfer_mh_comb8_sq(
    const void* blk_ptr, const void* res_ptr, void* out_ptr, float gate, float* vals8
) {
    uint4 bv = *reinterpret_cast<const uint4*>(blk_ptr);
    uint4 rv = *reinterpret_cast<const uint4*>(res_ptr);
    const __half* bh = reinterpret_cast<const __half*>(&bv);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float inj = __half2float(__float2half_rn(__half2float(bh[i]) * gate));
        __half yh = __float2half_rn(__half2float(rh[i]) + inj);
        oh[i] = yh;
        float y = __half2float(yh);
        vals8[i] = y;
        sq = fmaf(y, y, sq);
    }
    *reinterpret_cast<uint4*>(out_ptr) = ov;
    return sq;
}
__device__ __forceinline__ float orinfer_mh_comb8_sq_f32(
    const float* blk8, const void* res_ptr, void* out_ptr, float gate, float* vals8
) {
    uint4 rv = *reinterpret_cast<const uint4*>(res_ptr);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float inj = __half2float(__float2half_rn(blk8[i] * gate));
        __half yh = __float2half_rn(__half2float(rh[i]) + inj);
        oh[i] = yh;
        float y = __half2float(yh);
        vals8[i] = y;
        sq = fmaf(y, y, sq);
    }
    *reinterpret_cast<uint4*>(out_ptr) = ov;
    return sq;
}
__device__ __forceinline__ void orinfer_mh_norm8_dot4(
    const float* vals8, float inv_rms, const void* w_ptr, void* normed_ptr,
    const void* iw0, const void* iw1, const void* iw2, const void* iw3,
    float* d0, float* d1, float* d2, float* d3
) {
    const float* wf = reinterpret_cast<const float*>(w_ptr);
    uint4 w0 = *reinterpret_cast<const uint4*>(iw0);
    uint4 w1 = *reinterpret_cast<const uint4*>(iw1);
    uint4 w2 = *reinterpret_cast<const uint4*>(iw2);
    uint4 w3 = *reinterpret_cast<const uint4*>(iw3);
    const unsigned short* p0 = reinterpret_cast<const unsigned short*>(&w0);
    const unsigned short* p1 = reinterpret_cast<const unsigned short*>(&w1);
    const unsigned short* p2 = reinterpret_cast<const unsigned short*>(&w2);
    const unsigned short* p3 = reinterpret_cast<const unsigned short*>(&w3);
    uint4 nv;
    __half* nh = reinterpret_cast<__half*>(&nv);
    float s0 = *d0, s1 = *d1, s2 = *d2, s3 = *d3;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __half n_h = __float2half_rn(vals8[i] * inv_rms * (1.0f + wf[i]));
        nh[i] = n_h;
        float nf = __half2float(n_h);
        unsigned short nb;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(nb) : "f"(nf));
        float af = __uint_as_float(static_cast<unsigned>(nb) << 16);
        s0 = fmaf(af, __uint_as_float(static_cast<unsigned>(p0[i]) << 16), s0);
        s1 = fmaf(af, __uint_as_float(static_cast<unsigned>(p1[i]) << 16), s1);
        s2 = fmaf(af, __uint_as_float(static_cast<unsigned>(p2[i]) << 16), s2);
        s3 = fmaf(af, __uint_as_float(static_cast<unsigned>(p3[i]) << 16), s3);
    }
    *reinterpret_cast<uint4*>(normed_ptr) = nv;
    *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
}
__device__ __forceinline__ void orinfer_mh_moe8_accum(
    const void* exp_ptr, float prob, float* acc8
) {
    uint4 ev = *reinterpret_cast<const uint4*>(exp_ptr);
    const __half* eh = reinterpret_cast<const __half*>(&ev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc8[i] = fmaf(__half2float(eh[i]), prob, acc8[i]);
    }
}
__device__ __forceinline__ void orinfer_mh_moe8_finish(
    const float* acc8, const void* sh_ptr, float sh_gate, float* blk8
) {
    uint4 sv = *reinterpret_cast<const uint4*>(sh_ptr);
    const __half* sh = reinterpret_cast<const __half*>(&sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        blk8[i] = __half2float(__float2half_rn(acc8[i] + sh_gate * __half2float(sh[i])));
    }
}
__device__ __forceinline__ void orinfer_mh_moe8_finish_store(
    const float* acc8, const void* sh_ptr, float sh_gate, void* out_ptr
) {
    uint4 sv = *reinterpret_cast<const uint4*>(sh_ptr);
    const __half* sh = reinterpret_cast<const __half*>(&sv);
    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        oh[i] = __float2half_rn(acc8[i] + sh_gate * __half2float(sh[i]));
    }
    *reinterpret_cast<uint4*>(out_ptr) = ov;
}
__device__ __forceinline__ void orinfer_mh_norm8_only(
    const float* vals8, float inv_rms, const void* w_ptr, void* normed_ptr
) {
    const float* wf = reinterpret_cast<const float*>(w_ptr);
    uint4 nv;
    __half* nh = reinterpret_cast<__half*>(&nv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nh[i] = __float2half_rn(vals8[i] * inv_rms * (1.0f + wf[i]));
    }
    *reinterpret_cast<uint4*>(normed_ptr) = nv;
}
__device__ __forceinline__ float orinfer_mh_wsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def hc_combine_norm_fast_4m(
    M: int, H: int = 2560, streams: int = 4, eps: float = 1e-6, dynamic_rows: bool = True
):
    """Vectorized uint4 HC combine + RMSNorm (4*M CTAs, 320 threads; keeps hc_inject on side stream)."""
    if H != 2560 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid fast 4M HC combine-norm geometry")
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_dec_combine_norm_4m(
        Block: T.Tensor((m_sym, H), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
    ):
        with T.Kernel(m_sym, streams, threads=320) as (row, b):
            T.import_source(_MOE_HC_DECODE_FUSED_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            wred = T.alloc_shared((10,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            gate = T.call_pure_extern(
                "float32", "orinfer_mh_sig_f16_2x", T.cast(Inject[row, b], T.float32)
            )
            sq = T.call_extern(
                "float32",
                "orinfer_mh_comb8_sq",
                T.access_ptr(Block[row, col], "r", 8),
                T.access_ptr(Residual[row, b, col], "r", 8),
                T.access_ptr(Output[row, b, col], "w", 8),
                gate,
                T.access_ptr(vals[0], "w", 8),
            )
            ws = T.call_extern("float32", "orinfer_mh_wsum", sq)
            if lane == 0:
                wred[warp] = ws
            T.sync_threads()
            tot = (
                wred[0]
                + wred[1]
                + wred[2]
                + wred[3]
                + wred[4]
                + wred[5]
                + wred[6]
                + wred[7]
                + wred[8]
                + wred[9]
            )
            inv = T.rsqrt(tot / float(H) + eps)
            T.call_extern(
                "void",
                "orinfer_mh_norm8_only",
                T.access_ptr(vals[0], "r", 8),
                inv,
                T.access_ptr(Weight[b, col], "r", 8),
                T.access_ptr(Normed[row, b, col], "w", 8),
            )

    return hc_dec_combine_norm_4m


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def moe_combine_hc_norm_4m(
    M: int,
    H: int = 2560,
    top_k: int = 10,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Fused moe_combine + HC combine + RMSNorm (4*M CTAs, 320 threads; keeps hc_inject on side stream)."""
    if H != 2560 or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid fast 4M MoE+HC combine-norm geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k

    @T.prim_func
    def moe_hc_dec_combine_norm_4m(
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
    ):
        with T.Kernel(m_sym, streams, threads=320) as (row, b):
            T.import_source(_MOE_HC_DECODE_FUSED_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            wred = T.alloc_shared((10,), T.float32)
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
                        "orinfer_mh_moe8_accum",
                        T.access_ptr(Expert[sl, col], "r", 8),
                        pr,
                        T.access_ptr(acc[0], "rw", 8),
                    )
            sg = 1.0 / (1.0 + T.exp(-T.cast(SharedGate[row], T.float32)))
            T.call_extern(
                "void",
                "orinfer_mh_moe8_finish",
                T.access_ptr(acc[0], "r", 8),
                T.access_ptr(Shared[row, col], "r", 8),
                sg,
                T.access_ptr(blk[0], "w", 8),
            )
            gate = T.call_pure_extern(
                "float32", "orinfer_mh_sig_f16_2x", T.cast(Inject[row, b], T.float32)
            )
            sq = T.call_extern(
                "float32",
                "orinfer_mh_comb8_sq_f32",
                T.access_ptr(blk[0], "r", 8),
                T.access_ptr(Residual[row, b, col], "r", 8),
                T.access_ptr(Output[row, b, col], "w", 8),
                gate,
                T.access_ptr(vals[0], "w", 8),
            )
            ws = T.call_extern("float32", "orinfer_mh_wsum", sq)
            if lane == 0:
                wred[warp] = ws
            T.sync_threads()
            tot = (
                wred[0]
                + wred[1]
                + wred[2]
                + wred[3]
                + wred[4]
                + wred[5]
                + wred[6]
                + wred[7]
                + wred[8]
                + wred[9]
            )
            inv = T.rsqrt(tot / float(H) + eps)
            T.call_extern(
                "void",
                "orinfer_mh_norm8_only",
                T.access_ptr(vals[0], "r", 8),
                inv,
                T.access_ptr(Weight[b, col], "r", 8),
                T.access_ptr(Normed[row, b, col], "w", 8),
            )

    return moe_hc_dec_combine_norm_4m


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def moe_combine_vec4(M: int, H: int = 2560, top_k: int = 10, dynamic_rows: bool = True):
    """Vectorized uint4 MoE expert + gated shared expert combine (1 CTA/row, 320 threads)."""
    if H != 2560 or top_k <= 0:
        raise ValueError("Invalid vectorized MoE combine geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k

    @T.prim_func
    def moe_combine_v4(
        Expert: T.Tensor((slots, H), T.float16),
        Output: T.Tensor((m_sym, H), T.float16),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
    ):
        with T.Kernel(m_sym, threads=320) as row:
            T.import_source(_MOE_HC_DECODE_FUSED_SOURCE)
            tid = T.get_thread_binding()
            col = tid * 8
            acc = T.alloc_local((8,), T.float32)
            for i in T.unroll(8):
                acc[i] = 0.0
            for rank in T.serial(top_k):
                sl = SlotMap[row, rank]
                pr = Prob[row, rank]
                if sl >= 0 and sl < slots:
                    T.call_extern(
                        "void",
                        "orinfer_mh_moe8_accum",
                        T.access_ptr(Expert[sl, col], "r", 8),
                        pr,
                        T.access_ptr(acc[0], "rw", 8),
                    )
            sg = 1.0 / (1.0 + T.exp(-T.cast(SharedGate[row], T.float32)))
            T.call_extern(
                "void",
                "orinfer_mh_moe8_finish_store",
                T.access_ptr(acc[0], "r", 8),
                T.access_ptr(Shared[row, col], "r", 8),
                sg,
                T.access_ptr(Output[row, col], "w", 8),
            )

    return moe_combine_v4


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def hc_combine_norm_inject_decode(
    M: int, H: int = 2560, streams: int = 4, eps: float = 1e-6, dynamic_rows: bool = True
):
    """Fused HC combine + RMSNorm + BF16-rounded 4-stream injection dot (1 CTA/row, 320 threads).

    Output may alias Residual and InjOut may alias Inject: all 4 input Inject values and
    each Residual slice are read before the corresponding output is written.
    """
    if H != 2560 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid fused decode HC combine-norm-inject geometry")
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def hc_dec_combine_norm_inject(
        Block: T.Tensor((m_sym, H), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((streams, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        InjOut: T.Tensor((m_sym, streams), T.float16),
    ):
        with T.Kernel(m_sym, threads=320) as row:
            T.import_source(_MOE_HC_DECODE_FUSED_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            wred = T.alloc_shared((10,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            d = T.alloc_local((4,), T.float32)
            for c in T.unroll(4):
                d[c] = 0.0
            for b in T.serial(4):
                gate = T.call_pure_extern(
                    "float32", "orinfer_mh_sig_f16_2x", T.cast(Inject[row, b], T.float32)
                )
                sq = T.call_extern(
                    "float32",
                    "orinfer_mh_comb8_sq",
                    T.access_ptr(Block[row, col], "r", 8),
                    T.access_ptr(Residual[row, b, col], "r", 8),
                    T.access_ptr(Output[row, b, col], "w", 8),
                    gate,
                    T.access_ptr(vals[0], "w", 8),
                )
                ws = T.call_extern("float32", "orinfer_mh_wsum", sq)
                if lane == 0:
                    wred[warp] = ws
                T.sync_threads()
                tot = (
                    wred[0]
                    + wred[1]
                    + wred[2]
                    + wred[3]
                    + wred[4]
                    + wred[5]
                    + wred[6]
                    + wred[7]
                    + wred[8]
                    + wred[9]
                )
                inv = T.rsqrt(tot / float(H) + eps)
                T.call_extern(
                    "void",
                    "orinfer_mh_norm8_dot4",
                    T.access_ptr(vals[0], "r", 8),
                    inv,
                    T.access_ptr(Weight[b, col], "r", 8),
                    T.access_ptr(Normed[row, b, col], "w", 8),
                    T.access_ptr(InjWeight[0, b, col], "r", 8),
                    T.access_ptr(InjWeight[1, b, col], "r", 8),
                    T.access_ptr(InjWeight[2, b, col], "r", 8),
                    T.access_ptr(InjWeight[3, b, col], "r", 8),
                    T.access_ptr(d[0], "rw", 1),
                    T.access_ptr(d[1], "rw", 1),
                    T.access_ptr(d[2], "rw", 1),
                    T.access_ptr(d[3], "rw", 1),
                )
                T.sync_threads()
            for c in T.unroll(4):
                ws = T.call_extern("float32", "orinfer_mh_wsum", d[c])
                if lane == 0:
                    wred[warp] = ws
                T.sync_threads()
                if tid == 0:
                    InjOut[row, c] = T.cast(
                        wred[0]
                        + wred[1]
                        + wred[2]
                        + wred[3]
                        + wred[4]
                        + wred[5]
                        + wred[6]
                        + wred[7]
                        + wred[8]
                        + wred[9],
                        T.float16,
                    )
                T.sync_threads()

    return hc_dec_combine_norm_inject


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def moe_combine_hc_norm_inject_decode(
    M: int,
    H: int = 2560,
    top_k: int = 10,
    streams: int = 4,
    eps: float = 1e-6,
    dynamic_rows: bool = True,
):
    """Fused moe_combine + HC combine + RMSNorm + 4-stream injection dot (1 CTA/row, 320 threads).

    Eliminates intermediate Block[M, H] DRAM write/read and Normed[M, 4, H] re-read.
    Output may alias Residual and InjOut may alias Inject.
    """
    if H != 2560 or top_k <= 0 or streams != 4 or not 0 < eps < 1:
        raise ValueError("Invalid fused MoE+HC combine-norm-inject geometry")
    m_sym = row_count(M, dynamic_rows)
    slots = m_sym * top_k

    @T.prim_func
    def moe_hc_dec_combine_norm_inject(
        Expert: T.Tensor((slots, H), T.float16),
        SlotMap: T.Tensor((m_sym, top_k), T.int32),
        Prob: T.Tensor((m_sym, top_k), T.float32),
        Shared: T.Tensor((m_sym, H), T.float16),
        SharedGate: T.Tensor((m_sym,), T.float16),
        Residual: T.Tensor((m_sym, streams, H), T.float16),
        Inject: T.Tensor((m_sym, streams), T.float16),
        Weight: T.Tensor((streams, H), T.float32),
        InjWeight: T.Tensor((streams, streams, H), T.bfloat16),
        Output: T.Tensor((m_sym, streams, H), T.float16),
        Normed: T.Tensor((m_sym, streams, H), T.float16),
        InjOut: T.Tensor((m_sym, streams), T.float16),
    ):
        with T.Kernel(m_sym, threads=320) as row:
            T.import_source(_MOE_HC_DECODE_FUSED_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            col = tid * 8
            wred = T.alloc_shared((10,), T.float32)
            acc = T.alloc_local((8,), T.float32)
            blk = T.alloc_local((8,), T.float32)
            vals = T.alloc_local((8,), T.float32)
            d = T.alloc_local((4,), T.float32)
            for i in T.unroll(8):
                acc[i] = 0.0
            for rank in T.serial(top_k):
                sl = SlotMap[row, rank]
                pr = Prob[row, rank]
                if sl >= 0 and sl < slots:
                    T.call_extern(
                        "void",
                        "orinfer_mh_moe8_accum",
                        T.access_ptr(Expert[sl, col], "r", 8),
                        pr,
                        T.access_ptr(acc[0], "rw", 8),
                    )
            sg = 1.0 / (1.0 + T.exp(-T.cast(SharedGate[row], T.float32)))
            T.call_extern(
                "void",
                "orinfer_mh_moe8_finish",
                T.access_ptr(acc[0], "r", 8),
                T.access_ptr(Shared[row, col], "r", 8),
                sg,
                T.access_ptr(blk[0], "w", 8),
            )
            for c in T.unroll(4):
                d[c] = 0.0
            for b in T.serial(4):
                gate = T.call_pure_extern(
                    "float32", "orinfer_mh_sig_f16_2x", T.cast(Inject[row, b], T.float32)
                )
                sq = T.call_extern(
                    "float32",
                    "orinfer_mh_comb8_sq_f32",
                    T.access_ptr(blk[0], "r", 8),
                    T.access_ptr(Residual[row, b, col], "r", 8),
                    T.access_ptr(Output[row, b, col], "w", 8),
                    gate,
                    T.access_ptr(vals[0], "w", 8),
                )
                ws = T.call_extern("float32", "orinfer_mh_wsum", sq)
                if lane == 0:
                    wred[warp] = ws
                T.sync_threads()
                tot = (
                    wred[0]
                    + wred[1]
                    + wred[2]
                    + wred[3]
                    + wred[4]
                    + wred[5]
                    + wred[6]
                    + wred[7]
                    + wred[8]
                    + wred[9]
                )
                inv = T.rsqrt(tot / float(H) + eps)
                T.call_extern(
                    "void",
                    "orinfer_mh_norm8_dot4",
                    T.access_ptr(vals[0], "r", 8),
                    inv,
                    T.access_ptr(Weight[b, col], "r", 8),
                    T.access_ptr(Normed[row, b, col], "w", 8),
                    T.access_ptr(InjWeight[0, b, col], "r", 8),
                    T.access_ptr(InjWeight[1, b, col], "r", 8),
                    T.access_ptr(InjWeight[2, b, col], "r", 8),
                    T.access_ptr(InjWeight[3, b, col], "r", 8),
                    T.access_ptr(d[0], "rw", 1),
                    T.access_ptr(d[1], "rw", 1),
                    T.access_ptr(d[2], "rw", 1),
                    T.access_ptr(d[3], "rw", 1),
                )
                T.sync_threads()
            for c in T.unroll(4):
                ws = T.call_extern("float32", "orinfer_mh_wsum", d[c])
                if lane == 0:
                    wred[warp] = ws
                T.sync_threads()
                if tid == 0:
                    InjOut[row, c] = T.cast(
                        wred[0]
                        + wred[1]
                        + wred[2]
                        + wred[3]
                        + wred[4]
                        + wred[5]
                        + wred[6]
                        + wred[7]
                        + wred[8]
                        + wred[9],
                        T.float16,
                    )
                T.sync_threads()

    return moe_hc_dec_combine_norm_inject
