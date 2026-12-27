"""SM87 TileLang kernels for causal Qwen3-8B last-token embedding (CLM-v0.1-8B)."""

import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count


@orin_jit
def w8_embedding(capacity, vocab, hidden):
    """Gather and dequantize selected rows of a row-wise INT8 + FP16-scale embedding table."""
    if hidden <= 0 or hidden % 256:
        raise ValueError("Invalid W8 embedding hidden width")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        IDs: T.Tensor((m,), T.int32),
        Weight: T.Tensor((vocab, hidden), T.int8),
        Scale: T.Tensor((vocab,), T.float16),
        Output: T.Tensor((m, hidden), T.float16),
    ):
        with T.Kernel(m, hidden // 256, threads=256) as (row, block):
            for d in T.Parallel(256):
                col = block * 256 + d
                tok = IDs[row]
                if 0 <= tok and tok < vocab:
                    Output[row, col] = T.cast(Weight[tok, col], T.float16) * Scale[tok]
                else:
                    Output[row, col] = T.cast(0.0, T.float16)

    return main


@orin_jit
def qk_rope_8b(capacity, dynamic_rows=True, head_group=16):
    """Qwen3-8B per-head Q/K RMSNorm + RoPE for 32 Q heads, 8 K heads, 8 V heads (head_dim=128)."""
    if head_group not in (1, 2, 4, 8, 16):
        raise ValueError("Invalid Qwen3-8B head group")
    m = row_count(capacity, dynamic_rows)

    @T.prim_func
    def main(
        Ranges: T.Tensor((m, 2), T.int32),
        X: T.Tensor((m, 6144), T.float16),
        QNorm: T.Tensor((128,), T.float16),
        KNorm: T.Tensor((128,), T.float16),
        Cos: T.Tensor((capacity, 128), T.float16),
        Sin: T.Tensor((capacity, 128), T.float16),
        Q: T.Tensor((m, 4096), T.float16),
        K: T.Tensor((m, 1024), T.float16),
        V: T.Tensor((m, 1024), T.float16),
    ):
        with T.Kernel(m, 48 // head_group, threads=128) as (row, group):
            values = T.alloc_fragment((head_group, 128), T.float32)
            squares = T.alloc_fragment((head_group, 128), T.float32)
            total = T.alloc_fragment((head_group,), T.float32)
            normalized = T.alloc_shared((head_group, 128), T.float16)
            for h, d in T.Parallel(head_group, 128):
                values[h, d] = T.cast(X[row, (group * head_group + h) * 128 + d], T.float32)
                squares[h, d] = values[h, d] * values[h, d]
            T.reduce_sum(squares, total, dim=1)
            for h, d in T.Parallel(head_group, 128):
                head = group * head_group + h
                v = T.cast(values[h, d] * T.rsqrt(total[h] / 128 + 1e-6), T.float16)
                normalized[h, d] = v * T.if_then_else(head < 32, QNorm[d], KNorm[d])
            T.sync_threads()
            for h, d in T.Parallel(head_group, 128):
                head = group * head_group + h
                if head < 40:
                    a = T.cast(normalized[h, d] * Cos[row - Ranges[row, 0], d], T.float16)
                    b = T.cast(
                        normalized[h, (d + 64) % 128]
                        * T.if_then_else(
                            d < 64, -Sin[row - Ranges[row, 0], d], Sin[row - Ranges[row, 0], d]
                        ),
                        T.float16,
                    )
                    value = T.cast(T.cast(a, T.float32) + T.cast(b, T.float32), T.float16)
                    if head < 32:
                        Q[row, head * 128 + d] = value
                    else:
                        K[row, (head - 32) * 128 + d] = value
                else:
                    V[row, (head - 40) * 128 + d] = X[row, head * 128 + d]

    return main


@orin_jit
def w8a16_linear(capacity, n=4096, k=12288, bm=32, bn=64, bk=64, stages=2):
    """SM87 FP16 Tensor Core GEMM for W8A16 attention-sink down_proj (eliminates A8 cancellation)."""
    if n <= 0 or k <= 0 or n % bn or k % bk:
        raise ValueError("Invalid W8A16 linear shape or tile alignment")
    m = row_count(capacity, True)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), T.float16),
        Weight: T.Tensor((n, k), T.int8),
        WeightScale: T.Tensor((n,), T.float16),
        Output: T.Tensor((m, n), T.float16),
    ):
        with T.Kernel(T.ceildiv(m, bm), T.ceildiv(n, bn), threads=128) as (by, bx):
            a_shared = T.alloc_shared((bm, bk), T.float16)
            w_i8 = T.alloc_shared((bn, bk), T.int8)
            w_f16 = T.alloc_fragment((bn, bk), T.float16)
            accum = T.alloc_fragment((bm, bn), T.float32)
            T.clear(accum)
            for ko in T.Pipelined(k // bk, num_stages=stages):
                T.copy(A[by * bm, ko * bk], a_shared)
                T.copy(Weight[bx * bn, ko * bk], w_i8)
                for j, d in T.Parallel(bn, bk):
                    w_f16[j, d] = T.cast(w_i8[j, d], T.float16)
                T.gemm(a_shared, w_f16, accum, transpose_B=True)
            for i, j in T.Parallel(bm, bn):
                row = by * bm + i
                col = bx * bn + j
                if row < m and col < n:
                    Output[row, col] = T.cast(
                        accum[i, j] * T.cast(WeightScale[col], T.float32), T.float16
                    )

    return main


@orin_jit
def last_token_normalize(hidden=4096, sequences=128):
    """Extract each sequence's last-token hidden state and L2-normalize to FP32 in one kernel."""
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        X: T.Tensor((rows, hidden), T.float16),
        Segments: T.Tensor((sequences, 2), T.int32),
        Count: T.Tensor((1,), T.int32),
        Output: T.Tensor((sequences, hidden), T.float32),
    ):
        with T.Kernel(sequences, threads=256) as owner:
            if owner < Count[0]:
                vals = T.alloc_fragment((hidden,), T.float32)
                squares = T.alloc_fragment((hidden,), T.float32)
                total = T.alloc_fragment((1,), T.float32)
                last_row = Segments[owner, 1] - 1
                for d in T.Parallel(hidden):
                    v = T.cast(X[last_row, d], T.float32)
                    vals[d] = v
                    squares[d] = v * v
                T.reduce_sum(squares, total, dim=0)
                inv = T.rsqrt(T.max(total[0], 1e-24))
                for d in T.Parallel(hidden):
                    Output[owner, d] = vals[d] * inv

    return main
