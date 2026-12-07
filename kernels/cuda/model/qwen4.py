"""Qwen4-specific lightweight row control, HC, PLE, and BF16 linear kernels."""

import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.half_math import SOURCE as HALF_MATH, stream_sigmoid
from kernels.cuda.model.floating_core import mma_loop


@orin_jit
def prepare(capacity: int, context: int, mrope_input: bool = True):
    """Initialize Qwen4 segment positions and control scalars without FP32 residual zeroing."""
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        Step: T.Tensor((1,), T.int32),
        Positions: T.Tensor((m,), T.int32),
        Length: T.Tensor((1,), T.int32),
        SegmentLength: T.Tensor((1,), T.int32),
        Last: T.Tensor((1,), T.int32),
        Requests: T.Tensor((m,), T.int32),
        MRope: T.Tensor((context, 3), T.int32),
    ):
        with T.Kernel(m, threads=32) as row:
            if T.get_thread_binding() == 0:
                Positions[row] = Step[0] + row
                Requests[row] = 0
                if not mrope_input:
                    for axis in T.unroll(3):
                        MRope[Step[0] + row, axis] = Step[0] + row
                if row == 0:
                    Length[0] = Step[0] + m
                    SegmentLength[0] = m
                    Last[0] = m - 1

    return main


@orin_jit
def hc_init(capacity: int, hidden: int, streams: int = 4, dynamic_rows: bool = True):
    """Broadcast token embeddings [m, H] into all 4 HC residual streams [m, 4, H]."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Embed: T.Tensor((m, hidden), T.float16),
        Hidden: T.Tensor((m, streams, hidden), T.float16),
    ):
        with T.Kernel(m, T.ceildiv(hidden, 256), threads=128) as (row, block):
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < hidden:
                    val = Embed[row, col]
                    for b in T.unroll(streams):
                        Hidden[row, b, col] = val

    return main


@orin_jit
def ple_gather(capacity: int, hidden: int, dynamic_rows: bool = True):
    """Copy request-private PleInput [m, H] into shared row arena Ple [m, H]."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Src: T.Tensor((m, hidden), T.float16),
        Dst: T.Tensor((m, hidden), T.float16),
    ):
        with T.Kernel(m, T.ceildiv(hidden, 256), threads=128) as (row, block):
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < hidden:
                    Dst[row, col] = Src[row, col]

    return main


@orin_jit
def ple_add(capacity: int, width: int, dynamic_rows: bool = True):
    """Add PLE residual output [m, 4*H] into HC Hidden [m, 4*H] in place."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Hidden: T.Tensor((m, width), T.float16),
        Add: T.Tensor((m, width), T.float16),
    ):
        with T.Kernel(m, T.ceildiv(width, 256), threads=128) as (row, block):
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < width:
                    Hidden[row, col] = T.cast(Hidden[row, col], T.float32) + T.cast(
                        Add[row, col], T.float32
                    )

    return main


@orin_jit
def hc_combine_only(capacity: int, hidden: int, streams: int = 4, dynamic_rows: bool = True):
    """In-place gated residual injection Hidden[row, b, col] += 2*sigmoid(Inject/4) * Block."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Block: T.Tensor((m, hidden), T.float16),
        Hidden: T.Tensor((m, streams, hidden), T.float16),
        Inject: T.Tensor((m, streams), T.float16),
    ):
        with T.Kernel(m, streams, T.ceildiv(hidden, 256), threads=128) as (row, branch, block):
            T.import_source(HALF_MATH)
            raw = T.cast(
                T.cast(T.cast(Inject[row, branch], T.float32) / streams, T.float16), T.float32
            )
            gate = T.cast(
                T.cast(2.0 * T.cast(stream_sigmoid(raw, "float16"), T.float32), T.float16),
                T.float32,
            )
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < hidden:
                    inj = T.cast(T.cast(Block[row, col], T.float32) * gate, T.float16)
                    Hidden[row, branch, col] = T.cast(Hidden[row, branch, col], T.float32) + T.cast(
                        inj, T.float32
                    )

    return main


@orin_jit
def gather_hc_last(capacity: int, width: int, dynamic_rows: bool = True):
    """Copy the segment's last-token 4-stream HC residual Hidden[Last[0]] -> Out[0]."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Hidden: T.Tensor((m, width), T.float16),
        Last: T.Tensor((1,), T.int32),
        Out: T.Tensor((1, width), T.float16),
    ):
        with T.Kernel(T.ceildiv(width, 256), threads=128) as block:
            idx = Last[0]
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < width:
                    Out[0, col] = Hidden[idx, col]

    return main


@orin_jit
def gather_hc_all(capacity: int, width: int, dynamic_rows: bool = True):
    """Copy all m rows of 4-stream HC residual Hidden[0..m] -> Out[0..m] for verification."""
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Hidden: T.Tensor((m, width), T.float16),
        Out: T.Tensor((m, width), T.float16),
    ):
        with T.Kernel(m, T.ceildiv(width, 256), threads=128) as (row, block):
            for j in T.Parallel(256):
                col = block * 256 + j
                if col < width:
                    Out[row, col] = Hidden[row, col]

    return main


@orin_jit
def bf16_linear(
    capacity: int,
    N: int,
    K: int,
    *,
    block_m: int = 32,
    block_n: int = 64,
    block_k: int = 64,
    stages: int = 2,
    dynamic_rows: bool = True,
):
    """BF16-weight FP16-in/FP16-out Tensor Core linear (used for MTP fc_embedding/fc_hidden)."""
    m = row_count(capacity, dynamic_rows)
    product = mma_loop(
        m, K, block_m, block_n, block_k, dtype="bfloat16", stages=stages, cast_input=True
    )

    @T.prim_func
    def main(
        X: T.Tensor((m, K), T.float16),
        W: T.Tensor((N, K), T.bfloat16),
        Out: T.Tensor((m, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(m, block_m), T.ceildiv(N, block_n), threads=128) as (by, bx):
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            product(X, W, acc, by, bx, 0)
            for i, j in T.Parallel(block_m, block_n):
                if by * block_m + i < m and bx * block_n + j < N:
                    Out[by * block_m + i, bx * block_n + j] = T.cast(acc[i, j], T.float16)

    return main
