"""TileLang SM87 kernels for non-causal Qwen3.5 decision models (d3-code-readout-v1).

All buffers are caller-owned and non-aliasing. Full-attention layers use
bidirectional FP16 attention without a KV cache, while Gated DeltaNet layers
remain causal with a single zeroed FP32 scratch state reused across layers.
"""

import tilelang.language as T

from kernels.shared.rows import row_count
from orinfer_build.compiler.cuda.common import orin_jit


@orin_jit
def prepare_decision(capacity: int, hidden: int):
    """Initialize single-pass sequence controls and zero the FP32 residual stream."""
    if capacity <= 0 or hidden <= 0:
        raise ValueError("Invalid decision preparation geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        Step: T.Tensor((1,), T.int32),
        Positions: T.Tensor((m,), T.int32),
        Length: T.Tensor((1,), T.int32),
        SegmentLength: T.Tensor((1,), T.int32),
        Last: T.Tensor((1,), T.int32),
        Residual: T.Tensor((m, hidden), T.float32),
    ):
        with T.Kernel(m, threads=256) as row:
            for column in T.Parallel(hidden):
                Residual[row, column] = 0.0
            if T.get_thread_binding() == 0:
                Positions[row] = row
                if row == 0:
                    Step[0] = 0
                    Length[0] = m
                    SegmentLength[0] = m
                    Last[0] = m - 1

    return main


@orin_jit
def full_prepare_mrope_fp16(
    context: int,
    section: tuple[int, int, int],
    max_position: int,
    query_heads: int = 16,
    kv_heads: int = 4,
    dimension: int = 256,
    rotary_dim: int = 64,
    gated: bool = True,
    zero_centered: bool = True,
):
    """Zero-centered Q/K RMSNorm + interleaved 3D MRoPE into flat FP16 Q/Gate/K/V."""
    if min(context, max_position, query_heads, kv_heads) <= 0 or query_heads % kv_heads:
        raise ValueError("Invalid full-attention head geometry")
    if dimension % 64 or not 0 < rotary_dim <= dimension or rotary_dim % 2:
        raise ValueError("Invalid Q/K normalization or rotary geometry")
    qwidth = query_heads * dimension * (2 if gated else 1)
    vstart = qwidth + kv_heads * dimension
    width = vstart + kv_heads * dimension
    heads = query_heads + kv_heads
    rows = T.dynamic("rows")

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, width), T.float16),
        WQ: T.Tensor((dimension,), T.float16),
        WK: T.Tensor((dimension,), T.float16),
        Cache: T.Tensor((max_position, rotary_dim), T.float16),
        MRope: T.Tensor((context, 3), T.int32),
        Q: T.Tensor((rows, query_heads * dimension), T.float16),
        Gate: T.Tensor((rows, query_heads * dimension), T.float16),
        K: T.Tensor((rows, kv_heads * dimension), T.float16),
        V: T.Tensor((rows, kv_heads * dimension), T.float16),
    ):
        with T.Kernel(rows * heads, threads=128) as work:
            row = work // heads
            head = work % heads
            values = T.alloc_fragment((dimension,), T.float32)
            square = T.alloc_fragment((dimension,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            norm = T.alloc_shared((dimension,), T.float16)
            for j in T.Parallel(dimension):
                if head < query_heads:
                    values[j] = T.cast(
                        X[row, head * dimension * (2 if gated else 1) + j], T.float32
                    )
                    Gate[row, head * dimension + j] = (
                        X[row, head * dimension * 2 + dimension + j] if gated else 0.0
                    )
                else:
                    kv_head = head - query_heads
                    values[j] = T.cast(X[row, qwidth + kv_head * dimension + j], T.float32)
                    V[row, kv_head * dimension + j] = X[row, vstart + kv_head * dimension + j]
                square[j] = values[j] * values[j]
            T.reduce_sum(square, total, dim=0)
            for j in T.Parallel(dimension):
                weight = T.if_then_else(head < query_heads, WQ[j], WK[j])
                norm[j] = (values[j] * T.rsqrt(total[0] / dimension + 1e-6)) * (
                    (1.0 if zero_centered else 0.0) + T.cast(weight, T.float32)
                )
            T.sync_threads()
            for j in T.Parallel(dimension):
                values[j] = T.cast(norm[j], T.float32)
                if j < rotary_dim:
                    idx = j % (rotary_dim // 2)
                    partner = T.if_then_else(
                        j < rotary_dim // 2, j + rotary_dim // 2, j - rotary_dim // 2
                    )
                    axis = T.if_then_else(
                        idx % 3 == 1 and idx < section[1] * 3,
                        1,
                        T.if_then_else(idx % 3 == 2 and idx < section[2] * 3, 2, 0),
                    )
                    position = MRope[row, axis]
                    a = T.cast(
                        T.cast(norm[j], T.float32) * T.cast(Cache[position, idx], T.float32),
                        T.float16,
                    )
                    b = T.cast(
                        T.cast(norm[partner], T.float32)
                        * T.cast(Cache[position, idx + rotary_dim // 2], T.float32),
                        T.float16,
                    )
                    values[j] = T.if_then_else(
                        j < rotary_dim // 2,
                        T.cast(a, T.float32) - T.cast(b, T.float32),
                        T.cast(a, T.float32) + T.cast(b, T.float32),
                    )
                if head < query_heads:
                    Q[row, head * dimension + j] = values[j]
                else:
                    K[row, (head - query_heads) * dimension + j] = values[j]

    return kernel


@orin_jit
def apply_sigmoid_gate(capacity: int, width: int, block_size: int = 256):
    """Apply Qwen3.5 full-attention output sigmoid gate with exact FP16 boundaries."""
    if capacity <= 0 or width <= 0 or block_size <= 0:
        raise ValueError("Invalid sigmoid gate geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        X: T.Tensor((m, width), T.float16),
        Gate: T.Tensor((m, width), T.float16),
        Y: T.Tensor((m, width), T.float16),
    ):
        with T.Kernel(m, T.ceildiv(width, block_size), threads=128) as (row, block):
            for j in T.Parallel(block_size):
                col = block * block_size + j
                if col < width:
                    val = T.cast(X[row, col], T.float32)
                    raw = T.cast(Gate[row, col], T.float32)
                    e = T.exp(-T.abs(raw))
                    sig = T.if_then_else(raw >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    Y[row, col] = val * T.cast(T.cast(sig, T.float16), T.float32)

    return main


@orin_jit
def gdn_gated_norm(
    heads: int = 32,
    heads_per_block: int = 4,
    threads: int = 128,
    gate: str = "silu",
):
    """Per-value-head GDN RMSNorm followed by SiLU or sigmoid gating."""
    from kernels.cuda.operators.op17_gdn_gated_norm import WIDTH, gated_norm_epilogue

    if type(heads) is not int or heads <= 0 or heads % heads_per_block:
        raise ValueError("Invalid GDN value heads")
    if gate not in ("silu", "sigmoid"):
        raise ValueError("Invalid GDN output gate type")
    if threads not in (32, 64, 128, 256):
        raise ValueError("Invalid GDN gated-norm thread count")
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, heads, WIDTH), T.float16),
        Z: T.Tensor((rows, heads, WIDTH), T.float16),
        W: T.Tensor((WIDTH,), T.float16),
        Y: T.Tensor((rows, heads, WIDTH), T.float16),
    ):
        with T.Kernel(T.ceildiv(rows * heads, heads_per_block), threads=threads) as bx:
            values = T.alloc_fragment((heads_per_block, WIDTH), T.float32)
            square = T.alloc_fragment((heads_per_block, WIDTH), T.float32)
            sums = T.alloc_fragment((heads_per_block,), T.float32)
            for h, j in T.Parallel(heads_per_block, WIDTH):
                index = bx * heads_per_block + h
                values[h, j] = 0.0
                if index < rows * heads:
                    values[h, j] = T.cast(X[index // heads, index % heads, j], T.float32)
                square[h, j] = values[h, j] * values[h, j]
            T.reduce_sum(square, sums, dim=1)
            for h, j in T.Parallel(heads_per_block, WIDTH):
                index = bx * heads_per_block + h
                if index < rows * heads:
                    row = index // heads
                    head = index % heads
                    rstd = T.rsqrt(sums[h] / WIDTH + 1e-6)
                    Y[row, head, j] = gated_norm_epilogue(
                        values[h, j], Z[row, head, j], W[j], rstd, gate=gate
                    )

    return main


@orin_jit
def last_norm_fp32(
    capacity: int,
    hidden: int = 2560,
    epsilon: float = 1e-6,
    threads: int = 256,
    zero_centered: bool = True,
):
    """Gather the final token row, add FP32 residual, and apply RMSNorm in FP32."""
    if capacity <= 0 or hidden <= 0 or epsilon <= 0 or threads not in (128, 256, 512):
        raise ValueError("Invalid final norm geometry")
    columns = ((hidden + threads - 1) // threads) * threads

    @T.prim_func
    def kernel(
        X: T.Tensor((capacity, hidden), T.float16),
        R: T.Tensor((capacity, hidden), T.float32),
        I: T.Tensor((1,), T.int32),
        W: T.Tensor((hidden,), T.float16),
        Y: T.Tensor((1, hidden), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            value = T.alloc_fragment((columns,), T.float32)
            square = T.alloc_fragment((columns,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            row = I[0]
            for j in T.Parallel(columns):
                value[j] = 0.0
                if j < hidden:
                    value[j] = T.cast(X[row, j], T.float32) + R[row, j]
                square[j] = value[j] * value[j]
            T.reduce_sum(square, total, dim=0)
            rstd = T.rsqrt(total[0] / hidden + epsilon)
            for j in T.Parallel(columns):
                if j < hidden:
                    Y[0, j] = (value[j] * rstd) * (
                        T.cast(W[j], T.float32) + (1.0 if zero_centered else 0.0)
                    )

    return kernel


@orin_jit
def readout_head(hidden: int = 2560, classes: int = 255, threads: int = 256):
    """Exact FP32 linear readout from normalized final-token hidden state to class logits."""
    if hidden <= 0 or classes <= 0 or threads not in (128, 256, 512):
        raise ValueError("Invalid decision readout geometry")
    columns = ((hidden + threads - 1) // threads) * threads

    @T.prim_func
    def kernel(
        X: T.Tensor((1, hidden), T.float32),
        W: T.Tensor((classes, hidden), T.float32),
        Y: T.Tensor((classes,), T.float32),
    ):
        with T.Kernel(classes, threads=threads) as cls:
            products = T.alloc_fragment((columns,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            for j in T.Parallel(columns):
                products[j] = T.if_then_else(j < hidden, X[0, j] * W[cls, j], 0.0)
            T.reduce_sum(products, total, dim=0)
            if T.get_thread_binding() == 0:
                Y[cls] = total[0]

    return kernel
