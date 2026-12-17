"""TileLang SM87 kernels for non-causal Qwen3.5 decision models (d3-code-readout-v1).

All buffers are caller-owned and non-aliasing. Full-attention layers use
bidirectional FP16 attention without a KV cache, while Gated DeltaNet layers
remain causal with a single zeroed FP32 scratch state reused across layers.
"""

import tilelang
import tilelang.language as T

from kernels.shared.rows import row_count
from orinfer_build.compiler.cuda.common import orin_jit

WARP_REDUCE_SOURCE = """
__device__ __forceinline__ float orinfer_warp_sum_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    return v;
}
__device__ __forceinline__ float orinfer_warp_max_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    return v;
}
"""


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


@orin_jit
def prepare_decision_packed(capacity: int, hidden: int):
    """Zero FP32 residual stream and reset Step=0 for packed multi-sequence decision passes."""
    if capacity <= 0 or hidden <= 0:
        raise ValueError("Invalid packed decision preparation geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        Step: T.Tensor((1,), T.int32),
        Residual: T.Tensor((m, hidden), T.float32),
    ):
        with T.Kernel(m, threads=256) as row:
            for column in T.Parallel(hidden):
                Residual[row, column] = 0.0
            if row == 0 and T.get_thread_binding() == 0:
                Step[0] = 0

    return main


@orin_jit
def gdn_conv_prep_packed(
    key_heads: int = 16,
    value_heads: int = 32,
    tile_tokens: int = 16,
    history_mode: str = "none",
):
    """Packed multi-sequence width-4 causal conv1d + SiLU + Q/K L2 norm with segment boundaries.

    history_mode:
      - 'none': independent zero-history sequences delimited by Ranges[row] = [start, end).
      - 'out':  single prefix sequence [0..end) that also writes raw 3-token tail into HO[3, qkv].
      - 'in':   packed suffix sequences sharing one prefix raw 3-token tail HI[3, qkv].
    """
    from kernels.cuda.operators.op08_gdn_conv_prep import VECTOR_LOAD_SOURCE

    if min(key_heads, value_heads) <= 0 or value_heads % key_heads:
        raise ValueError("Invalid GDN head geometry")
    if tile_tokens not in (8, 16, 32):
        raise ValueError("Invalid packed conv tile_tokens")
    if history_mode not in ("none", "out", "in"):
        raise ValueError("Invalid packed conv history_mode")
    dim = 128
    channels = (2 * key_heads + value_heads) * dim
    rows = T.dynamic("rows")
    threads = min(128, tile_tokens * 16)
    lanes_per_token = dim // 8
    token_slots = tile_tokens // (threads // lanes_per_token)
    weight_coordinates = 2
    weight_vector_elements = 8

    @T.macro
    def _body(X, W, HI, Ranges, Q, K, V, HO):
        with T.Kernel(
            T.ceildiv(rows, tile_tokens),
            2 * key_heads + value_heads,
            threads=threads,
        ) as (bt, head):
            T.import_source(VECTOR_LOAD_SOURCE)
            input_words = T.alloc_local((token_slots, 8), T.float16)
            weight_words = T.alloc_local((8, 4), T.float16)
            for vector in T.unroll(8 // weight_coordinates):
                T.evaluate(
                    T.call_extern(
                        "void",
                        "orinfer_conv_load128",
                        T.access_ptr(
                            W[
                                head * dim
                                + (T.get_thread_binding() % lanes_per_token) * 8
                                + vector * weight_coordinates,
                                0,
                            ],
                            "r",
                            weight_vector_elements,
                        ),
                        T.access_ptr(
                            weight_words[vector * weight_coordinates, 0],
                            "w",
                            weight_vector_elements,
                        ),
                    )
                )
            acc = T.alloc_fragment((tile_tokens, dim), T.float32)
            raw = T.alloc_fragment((tile_tokens, dim), T.float32)
            activated = T.alloc_fragment((tile_tokens, dim), T.float16)
            value = T.alloc_fragment((tile_tokens, dim), T.float32)
            square = T.alloc_fragment((tile_tokens, dim), T.float32)
            total = T.alloc_fragment((tile_tokens,), T.float32)
            normalized = T.alloc_fragment((tile_tokens, dim), T.float16)
            product = T.alloc_fragment((tile_tokens, dim), T.float16)
            layout = tilelang.Fragment(
                (tile_tokens, dim),
                forward_thread_fn=lambda ti, d: (ti % (threads // 16)) * 16 + d // 8,
                forward_index_fn=lambda ti, d: (ti // (threads // 16)) * 8 + d % 8,
            )
            T.annotate_layout(
                {
                    acc: layout,
                    raw: layout,
                    activated: layout,
                    value: layout,
                    square: layout,
                    normalized: layout,
                    product: layout,
                }
            )
            T.clear(acc)
            for tap in T.unroll(4):
                for i in T.unroll(token_slots):
                    ti = (
                        bt * tile_tokens
                        + i * (threads // lanes_per_token)
                        + T.get_thread_binding() // lanes_per_token
                    )
                    col = head * dim + (T.get_thread_binding() % lanes_per_token) * 8
                    for j in T.unroll(8):
                        input_words[i, j] = 0
                    if ti < rows:
                        seg_start = Ranges[ti, 0]
                        seg_end = Ranges[ti, 1]
                        if ti < seg_end:
                            rel = ti - seg_start
                            if rel + tap >= 3:
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "orinfer_conv_load128",
                                        T.access_ptr(X[ti + tap - 3, col], "r", 8),
                                        T.access_ptr(input_words[i, 0], "w", 8),
                                    )
                                )
                            elif history_mode == "in":
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "orinfer_conv_load128",
                                        T.access_ptr(HI[rel + tap, col], "r", 8),
                                        T.access_ptr(input_words[i, 0], "w", 8),
                                    )
                                )
                for i in T.unroll(token_slots):
                    for j in T.unroll(8):
                        ti = (
                            i * (threads // lanes_per_token)
                            + T.get_thread_binding() // lanes_per_token
                        )
                        d = (T.get_thread_binding() % lanes_per_token) * 8 + j
                        raw[ti, d] = T.cast(input_words[i, j], T.float32)
                        product[ti, d] = raw[ti, d] * T.cast(weight_words[j, tap], T.float32)
                        acc[ti, d] += T.cast(product[ti, d], T.float32)
            for ti, d in T.Parallel(tile_tokens, dim):
                activated[ti, d] = acc[ti, d] / (1.0 + T.exp(-acc[ti, d]))
                value[ti, d] = T.cast(activated[ti, d], T.float32)
                square[ti, d] = value[ti, d] * value[ti, d]
            if head < 2 * key_heads:
                T.reduce_sum(square, total, dim=1)
                for ti, d in T.Parallel(tile_tokens, dim):
                    normalized[ti, d] = value[ti, d] * T.rsqrt(total[ti] + 1e-6)
                    if bt * tile_tokens + ti < rows:
                        if head < key_heads:
                            Q[head, bt * tile_tokens + ti, d] = normalized[ti, d]
                        else:
                            K[head - key_heads, bt * tile_tokens + ti, d] = normalized[ti, d]
            else:
                for ti, d in T.Parallel(tile_tokens, dim):
                    if bt * tile_tokens + ti < rows:
                        V[head - 2 * key_heads, bt * tile_tokens + ti, d] = activated[ti, d]
            if history_mode == "out" and bt == 0:
                plen = Ranges[0, 1]
                for i, d in T.Parallel(3, dim):
                    HO[i, head * dim + d] = T.if_then_else(
                        plen + i >= 3,
                        X[T.max(plen + i - 3, 0), head * dim + d],
                        T.float16(0),
                    )

    if history_mode == "out":

        @T.prim_func
        def kernel_out(
            X: T.Tensor((rows, channels), T.float16),
            W: T.Tensor((channels, 4), T.float16),
            Ranges: T.Tensor((rows, 2), T.int32),
            Q: T.Tensor((key_heads, rows, dim), T.float16),
            K: T.Tensor((key_heads, rows, dim), T.float16),
            V: T.Tensor((value_heads, rows, dim), T.float16),
            HO: T.Tensor((3, channels), T.float16),
        ):
            _body(X, W, HO, Ranges, Q, K, V, HO)

        return kernel_out

    if history_mode == "in":

        @T.prim_func
        def kernel_in(
            X: T.Tensor((rows, channels), T.float16),
            W: T.Tensor((channels, 4), T.float16),
            HI: T.Tensor((3, channels), T.float16),
            Ranges: T.Tensor((rows, 2), T.int32),
            Q: T.Tensor((key_heads, rows, dim), T.float16),
            K: T.Tensor((key_heads, rows, dim), T.float16),
            V: T.Tensor((value_heads, rows, dim), T.float16),
        ):
            _body(X, W, HI, Ranges, Q, K, V, HI)

        return kernel_in

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, channels), T.float16),
        W: T.Tensor((channels, 4), T.float16),
        Ranges: T.Tensor((rows, 2), T.int32),
        Q: T.Tensor((key_heads, rows, dim), T.float16),
        K: T.Tensor((key_heads, rows, dim), T.float16),
        V: T.Tensor((value_heads, rows, dim), T.float16),
    ):
        _body(X, W, X, Ranges, Q, K, V, X)

    return kernel


@orin_jit
def gdn_chunk_prepare_packed(
    capacity: int, HK: int = 16, HV: int = 32, C: int = 32, dynamic_rows: bool = False
):
    """Packed multi-sequence WY chunk preparation; each C-aligned chunk belongs to one segment."""
    if not 1 <= capacity <= 32768 or min(HK, HV) <= 0 or HV % HK or C != 32:
        raise ValueError("Invalid packed chunkwise GDN geometry")
    m = row_count(capacity, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        Ranges: T.Tensor((m, 2), T.int32),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
    ):
        with T.Kernel(nc, HV, threads=128) as (chunk, h):
            kh = h // (HV // HK)
            start = chunk * C
            seg_end = Ranges[start, 1]
            qs = T.alloc_shared((C, 128), T.float16)
            ks = T.alloc_shared((C, 128), T.float16)
            gates = T.alloc_fragment((C,), T.float32)
            g = T.alloc_shared((C,), T.float32)
            b = T.alloc_shared((C,), T.float32)
            dot = T.alloc_fragment((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            ih = T.alloc_shared((C, C), T.float16)
            rhs = T.alloc_shared((C, 256), T.float16)
            wy = T.alloc_fragment((C, 256), T.float32)
            for i, j in T.Parallel(C, 128):
                qs[i, j] = T.if_then_else(start + i < m, Q[kh, start + i, j], T.float16(0))
                ks[i, j] = T.if_then_else(start + i < m, K[kh, start + i, j], T.float16(0))
            for i in T.Parallel(C):
                gates[i] = T.if_then_else(start + i < seg_end, G[start + i, h], T.float32(0))
                b[i] = T.if_then_else(start + i < seg_end, Beta[start + i, h], T.float32(0))
            T.cumsum(gates, dim=0)
            for i in T.Parallel(C):
                g[i] = gates[i]
            for i in T.Parallel(C):
                GP[h, chunk, i, 0] = T.exp(g[i])
                GP[h, chunk, i, 1] = T.exp(g[C - 1] - g[i])
            T.clear(dot)
            T.gemm(ks, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                lower[i, j] = T.if_then_else(
                    i > j, b[i] * dot[i, j] * T.exp(g[i] - g[j]), T.float32(0)
                )
            T.sync_threads()
            column = T.get_thread_binding() % C
            solved = T.alloc_local((C,), T.float32)
            scalar = T.alloc_local((1,), T.float32)
            if T.get_thread_binding() < C:
                for i in T.unroll(C):
                    scalar[0] = T.if_then_else(i == column, T.float32(1), T.float32(0))
                    for k in T.unroll(i):
                        scalar[0] -= lower[i, k] * solved[k]
                    solved[i] = scalar[0]
                for i in T.unroll(C):
                    ih[i, column] = solved[i]
            T.sync_threads()
            for i, j in T.Parallel(C, 256):
                if j < 128:
                    rhs[i, j] = b[i] * T.cast(ks[i, j], T.float32) * T.exp(g[i])
                else:
                    rhs[i, j] = T.if_then_else(
                        start + i < m,
                        b[i] * T.cast(V[h, start + i, j - 128], T.float32),
                        T.float32(0),
                    )
            T.clear(wy)
            T.gemm(ih, rhs, wy)
            for i, j in T.Parallel(C, 256):
                if j < 128:
                    W[h, chunk, i, j] = wy[i, j]
                else:
                    U[h, chunk, i, j - 128] = wy[i, j]
            T.clear(dot)
            T.gemm(qs, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                D[h, chunk, i, j] = T.if_then_else(
                    j <= i, dot[i, j] * T.exp(g[i] - g[j]) * T.float32(128**-0.5), T.float32(0)
                )

    return main


@orin_jit
def gdn_chunk_recurrent_packed(
    capacity: int,
    HK: int = 16,
    HV: int = 32,
    C: int = 32,
    BV: int = 32,
    max_sequences: int = 128,
    state_mode: str = "zero",
    dynamic_rows: bool = False,
):
    """Packed multi-sequence chunkwise GDN recurrence executing flat over nc chunks.

    Every C-aligned chunk belongs to one segment Ranges[chunk * C] = [seg_start, seg_end).
    state_mode:
      - 'zero':  reset FP32 register state to zero at each segment start (no global State).
      - 'write': single prefix sequence starting from zero and exporting final FP32 State.
      - 'read':  packed suffix sequences reloading shared prefix FP32 State at each segment start.
    """
    if (
        not 1 <= capacity <= 32768
        or min(HK, HV) <= 0
        or HV % HK
        or C != 32
        or BV not in (16, 32, 64, 128)
        or not 1 <= max_sequences <= 128
        or state_mode not in ("zero", "write", "read")
    ):
        raise ValueError("Invalid packed recurrent GDN geometry")
    m = row_count(capacity, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.macro
    def _body(Q, K, W, U, D, GP, Ranges, State, Out):
        with T.Kernel(128 // BV, HV, threads=128) as (bv, h):
            kh = h // (HV // HK)
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            w = T.alloc_shared((C, 128), T.float16)
            q = T.alloc_shared((C, 128), T.float16)
            k = T.alloc_shared((C, 128), T.float16)
            delta = T.alloc_fragment((C, BV), T.float32)
            ds = T.alloc_shared((C, BV), T.float16)
            d = T.alloc_shared((C, C), T.float16)
            out = T.alloc_fragment((C, BV), T.float32)
            update = T.alloc_fragment((128, BV), T.float32)
            g = T.alloc_shared((C, 2), T.float32)
            T.clear(state)
            for chunk in T.serial(nc):
                if state_mode == "read":
                    if chunk * C == Ranges[chunk * C, 0]:
                        for i, j in T.Parallel(128, BV):
                            state[i, j] = State[h, i, bv * BV + j]
                elif state_mode == "zero":
                    keep = T.if_then_else(
                        chunk * C == Ranges[chunk * C, 0], T.float32(0), T.float32(1)
                    )
                    for i, j in T.Parallel(128, BV):
                        state[i, j] = state[i, j] * keep
                for i, j in T.Parallel(128, BV):
                    sh[i, j] = state[i, j]
                T.copy(W[h, chunk, :, :], w)
                T.copy(D[h, chunk, :, :], d)
                T.copy(GP[h, chunk, :, :], g)
                # Padding rows >= seg_end are already zeroed by gdn_conv_prep_packed and
                # gdn_chunk_prepare_packed, so checking chunk * C + i < m matches gdn_chunk.recurrent
                # exactly with zero nested branch overhead.
                for i, j in T.Parallel(C, 128):
                    q[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        T.cast(Q[kh, chunk * C + i, j], T.float32) * g[i, 0] * T.float32(128**-0.5),
                        T.float32(0),
                    )
                    k[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        T.cast(K[kh, chunk * C + i, j], T.float32) * g[i, 1],
                        T.float32(0),
                    )
                T.clear(delta)
                T.gemm(w, sh, delta)
                for i, j in T.Parallel(C, BV):
                    ds[i, j] = T.cast(U[h, chunk, i, bv * BV + j], T.float32) - delta[i, j]
                T.clear(out)
                T.gemm(q, sh, out)
                T.gemm(d, ds, out)
                for i, j in T.Parallel(C, BV):
                    if chunk * C + i < m:
                        Out[chunk * C + i, h * 128 + bv * BV + j] = out[i, j]
                T.clear(update)
                T.gemm(k, ds, update, transpose_A=True)
                for i, j in T.Parallel(128, BV):
                    state[i, j] = state[i, j] * g[C - 1, 0] + update[i, j]
            if state_mode == "write":
                for i, j in T.Parallel(128, BV):
                    State[h, i, bv * BV + j] = state[i, j]

    if state_mode == "write":

        @T.prim_func
        def main_write(
            Q: T.Tensor((HK, m, 128), T.float16),
            K: T.Tensor((HK, m, 128), T.float16),
            W: T.Tensor((HV, nc, C, 128), T.float16),
            U: T.Tensor((HV, nc, C, 128), T.float16),
            D: T.Tensor((HV, nc, C, C), T.float16),
            GP: T.Tensor((HV, nc, C, 2), T.float32),
            Ranges: T.Tensor((m, 2), T.int32),
            State: T.Tensor((HV, 128, 128), T.float32),
            Out: T.Tensor((m, HV * 128), T.float16),
        ):
            _body(Q, K, W, U, D, GP, Ranges, State, Out)

        return main_write

    if state_mode == "read":

        @T.prim_func
        def main_read(
            Q: T.Tensor((HK, m, 128), T.float16),
            K: T.Tensor((HK, m, 128), T.float16),
            W: T.Tensor((HV, nc, C, 128), T.float16),
            U: T.Tensor((HV, nc, C, 128), T.float16),
            D: T.Tensor((HV, nc, C, C), T.float16),
            GP: T.Tensor((HV, nc, C, 2), T.float32),
            Ranges: T.Tensor((m, 2), T.int32),
            State: T.Tensor((HV, 128, 128), T.float32),
            Out: T.Tensor((m, HV * 128), T.float16),
        ):
            _body(Q, K, W, U, D, GP, Ranges, State, Out)

        return main_read

    @T.prim_func
    def main_zero(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
        Ranges: T.Tensor((m, 2), T.int32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        _body(Q, K, W, U, D, GP, Ranges, Q, Out)

    return main_zero


@orin_jit
def gdn_gated_norm_a8(heads: int = 32, threads: int = 256, gate: str = "silu"):
    """Fused per-value-head GDN RMSNorm + SiLU gate + exact per-row INT8 A8 quantization."""
    from kernels.cuda.operators.op17_gdn_gated_norm import WIDTH, gated_norm_epilogue
    from kernels.cuda.operators.op30_activation_quantization import quantized_code

    warps = threads // 32
    if heads <= 0 or threads not in (128, 256) or heads % warps != 0 or WIDTH != 128:
        raise ValueError("Invalid fused GDN gated-norm A8 geometry")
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
        Q: T.Tensor((rows, heads * WIDTH), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(WARP_REDUCE_SOURCE)
            vals = T.alloc_local((local_elems,), T.float32)
            warp_max = T.alloc_shared((warps,), T.float32)
            local_max = T.alloc_local((1,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            local_max[0] = 0.0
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
                    # Preserve exact FP16 materialization boundary before A8 quantization.
                    yv = T.cast(
                        gated_norm_epilogue(vals[hw * 4 + r], Z[row, h, d], W[d], rstd, gate=gate),
                        T.float32,
                    )
                    vals[hw * 4 + r] = yv
                    local_max[0] = T.max(local_max[0], T.abs(yv))
            wmax = T.call_pure_extern("float32", "orinfer_warp_max_f32", local_max[0])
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
def sigmoid_gate_a8(width: int = 4096, threads: int = 256):
    """Fused full-attention output sigmoid gate + exact per-row INT8 A8 quantization."""
    from kernels.cuda.operators.op30_activation_quantization import quantized_code

    warps = threads // 32
    if width <= 0 or threads not in (128, 256) or width % threads != 0:
        raise ValueError("Invalid fused sigmoid-gate A8 geometry")
    elems = width // threads
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, width), T.float16),
        Gate: T.Tensor((rows, width), T.float16),
        Q: T.Tensor((rows, width), T.int8),
        S: T.Tensor((rows,), T.float16),
    ):
        with T.Kernel(rows, threads=threads) as row:
            T.import_source(WARP_REDUCE_SOURCE)
            vals = T.alloc_local((elems,), T.float32)
            warp_max = T.alloc_shared((warps,), T.float32)
            local_max = T.alloc_local((1,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            local_max[0] = 0.0
            for r in T.unroll(elems):
                col = r * threads + tid
                val = T.cast(X[row, col], T.float32)
                raw = T.cast(Gate[row, col], T.float32)
                e = T.exp(-T.abs(raw))
                sig = T.if_then_else(raw >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                yv = T.cast(
                    T.cast(val * T.cast(T.cast(sig, T.float16), T.float32), T.float16),
                    T.float32,
                )
                vals[r] = yv
                local_max[0] = T.max(local_max[0], T.abs(yv))
            wmax = T.call_pure_extern("float32", "orinfer_warp_max_f32", local_max[0])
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
            for r in T.unroll(elems):
                col = r * threads + tid
                Q[row, col] = quantized_code(vals[r], scale[0])

    return main


@orin_jit
def last_norm_fp32_packed(
    capacity: int,
    hidden: int = 2560,
    max_sequences: int = 128,
    epsilon: float = 1e-6,
    threads: int = 256,
    zero_centered: bool = True,
):
    """Gather each packed sequence's final token, add FP32 residual, and RMSNorm in FP32."""
    if (
        capacity <= 0
        or hidden <= 0
        or not 1 <= max_sequences <= 128
        or epsilon <= 0
        or threads not in (128, 256, 512)
    ):
        raise ValueError("Invalid packed final norm geometry")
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
                total = T.alloc_fragment((1,), T.float32)
                row = Segments[seq, 1] - 1
                for j in T.Parallel(columns):
                    value[j] = 0.0
                    if j < hidden:
                        value[j] = T.cast(X[row, j], T.float32) + R[row, j]
                    square[j] = value[j] * value[j]
                T.reduce_sum(square, total, dim=0)
                rstd = T.rsqrt(total[0] / hidden + epsilon)
                for j in T.Parallel(columns):
                    if j < hidden:
                        Y[seq, j] = (value[j] * rstd) * (
                            T.cast(W[j], T.float32) + (1.0 if zero_centered else 0.0)
                        )

    return kernel


@orin_jit
def readout_head_packed(
    hidden: int = 2560, classes: int = 255, max_sequences: int = 128, threads: int = 256
):
    """Exact FP32 linear readout for up to max_sequences packed decision prompts."""
    if (
        hidden <= 0
        or classes <= 0
        or not 1 <= max_sequences <= 128
        or threads not in (128, 256, 512)
    ):
        raise ValueError("Invalid packed decision readout geometry")
    columns = ((hidden + threads - 1) // threads) * threads

    @T.prim_func
    def kernel(
        X: T.Tensor((max_sequences, hidden), T.float32),
        W: T.Tensor((classes, hidden), T.float32),
        Count: T.Tensor((1,), T.int32),
        Y: T.Tensor((max_sequences, classes), T.float32),
    ):
        with T.Kernel(classes, threads=threads) as cls:
            products = T.alloc_fragment((columns,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            n_seq = Count[0]
            for seq in T.serial(n_seq):
                for j in T.Parallel(columns):
                    products[j] = T.if_then_else(j < hidden, X[seq, j] * W[cls, j], 0.0)
                T.reduce_sum(products, total, dim=0)
                if T.get_thread_binding() == 0:
                    Y[seq, cls] = total[0]

    return kernel


@orin_jit
def merge_prefix_suffix(capacity: int, hidden: int = 2560):
    """Assemble full packed Hidden and FP32 Residual rows from shared Layer 0..2 prefix and suffixes.

    MergeSource[row]:
      - 0 .. capacity-1:   copy from PrefixH[src], PrefixR[src]
      - -1 .. -capacity:   copy from SuffixH[-src - 1], SuffixR[-src - 1]
      - < -capacity:       alignment padding row -> write zero
    """
    if capacity <= 0 or hidden <= 0:
        raise ValueError("Invalid prefix/suffix merge geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        PrefixH: T.Tensor((capacity, hidden), T.float16),
        PrefixR: T.Tensor((capacity, hidden), T.float32),
        SuffixH: T.Tensor((capacity, hidden), T.float16),
        SuffixR: T.Tensor((capacity, hidden), T.float32),
        MergeSource: T.Tensor((m,), T.int32),
        OutH: T.Tensor((m, hidden), T.float16),
        OutR: T.Tensor((m, hidden), T.float32),
    ):
        with T.Kernel(m, threads=256) as row:
            src = MergeSource[row]
            if src >= 0:
                for col in T.Parallel(hidden):
                    OutH[row, col] = PrefixH[src, col]
                    OutR[row, col] = PrefixR[src, col]
            elif src >= -capacity:
                s = -src - 1
                for col in T.Parallel(hidden):
                    OutH[row, col] = SuffixH[s, col]
                    OutR[row, col] = SuffixR[s, col]
            else:
                for col in T.Parallel(hidden):
                    OutH[row, col] = T.float16(0)
                    OutR[row, col] = T.float32(0)

    return main


@orin_jit
def copy_hidden_residual(capacity: int, hidden: int = 2560):
    """Copy live rows 0..m of Hidden (FP16) and Residual (FP32) for prefix/suffix checkpoints."""
    if capacity <= 0 or hidden <= 0:
        raise ValueError("Invalid stream copy geometry")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        SrcH: T.Tensor((m, hidden), T.float16),
        SrcR: T.Tensor((m, hidden), T.float32),
        DstH: T.Tensor((capacity, hidden), T.float16),
        DstR: T.Tensor((capacity, hidden), T.float32),
    ):
        with T.Kernel(m, threads=256) as row:
            for col in T.Parallel(hidden):
                DstH[row, col] = SrcH[row, col]
                DstR[row, col] = SrcR[row, col]

    return main


@orin_jit
def swiglu_rotate_a8(capacity: int, inputs: int = 9216, threads: int = 256):
    """Zero-spill streamed SMEM SwiGLU + block128 Hadamard rotation + exact row A8 quantization."""
    from kernels.cuda.model.rotation_a8 import (
        REGISTER_ROTATION_SOURCE,
        _rotation_code,
        _rotation_scale,
    )

    warps = threads // 32
    blocks = inputs // 128
    if (
        capacity <= 0
        or inputs <= 0
        or inputs % 128 != 0
        or threads not in (128, 256)
        or blocks % warps != 0
    ):
        raise ValueError("Invalid streamed SwiGLU rotation geometry")
    blocks_per_warp = blocks // warps
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        X: T.Tensor((m, inputs * 2), T.float16),
        Signs: T.Tensor((inputs,), T.int8),
        Q: T.Tensor((m, inputs), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(REGISTER_ROTATION_SOURCE + WARP_REDUCE_SOURCE)
            buf = T.alloc_shared((inputs,), T.float16)
            warp_max = T.alloc_shared((warps,), T.float32)
            vals = T.alloc_local((4,), T.float32)
            local_max = T.alloc_local((1,), T.float32)
            row_max = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            local_max[0] = 0.0
            for bw in T.unroll(blocks_per_warp):
                base = (bw * warps + warp) * 128
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    gate = T.cast(X[row, col], T.float32)
                    e = T.exp(-T.abs(gate))
                    sigmoid = T.if_then_else(gate >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    val = T.cast(
                        T.cast(
                            (gate * sigmoid) * T.cast(X[row, col + inputs], T.float32), T.float16
                        ),
                        T.float32,
                    )
                    vals[r] = val * T.cast(Signs[col], T.float32)
                T.evaluate(
                    T.call_extern("void", "orinfer_fht128", T.access_ptr(vals[0], "rw", 4), 4)
                )
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    rot = T.cast(T.cast(vals[r] * 0.08838834764831845, T.float16), T.float32)
                    buf[col] = T.cast(rot, T.float16)
                    local_max[0] = T.max(local_max[0], T.abs(rot))
            wmax = T.call_pure_extern("float32", "orinfer_warp_max_f32", local_max[0])
            if lane == 0:
                warp_max[warp] = wmax
            T.sync_threads()
            row_max[0] = warp_max[0]
            for w_idx in T.unroll(1, warps):
                row_max[0] = T.max(row_max[0], warp_max[w_idx])
            scale[0] = _rotation_scale(row_max[0])
            if tid == 0:
                S[row, 0] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for bw in T.unroll(blocks_per_warp):
                base = (bw * warps + warp) * 128
                for r in T.unroll(4):
                    col = base + r * 32 + lane
                    Q[row, col] = T.cast(
                        _rotation_code(T.cast(buf[col], T.float32), scale[0], inv[0]), T.int8
                    )

    return main
