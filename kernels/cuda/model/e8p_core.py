"""Exact E8P arithmetic shared by row-major, K-major and cached-input schedules."""

from pathlib import Path

import tilelang.language as T
from kernels.cuda.model.integer_core import rescale

COMPONENT_HEADERS = (
    "kernels/cuda/include/sm87/e8p_mma.cuh",
    "kernels/cuda/include/sm87/e8p_dense.cuh",
)

_INCLUDE_DIR = Path(__file__).resolve().parents[1] / "include" / "sm87"

SOURCE = "\n" + (_INCLUDE_DIR / "e8p_mma.cuh").read_text()

# Exact row sums and selector-to-nibble conversion for dense direct operands.
DENSE_SOURCE = "\n" + (_INCLUDE_DIR / "e8p_dense.cuh").read_text()


def low_plane(x, y):
    return (
        (x & T.uint32(0x00000F0F))
        | ((x >> 12) & T.uint32(0x0000F0F0))
        | ((y << 16) & T.uint32(0x0F0F0000))
        | ((y << 4) & T.uint32(0xF0F00000))
    )


def high_plane(x, y):
    return (
        ((x >> 4) & T.uint32(0x00000F0F))
        | ((x >> 16) & T.uint32(0x0000F0F0))
        | ((y << 12) & T.uint32(0x0F0F0000))
        | (y & T.uint32(0xF0F00000))
    )


def mma_pair(bm):
    @T.macro
    def product(lo, hi, v, a, nt, stripe):
        T.evaluate(
            T.call_extern(
                "void",
                "nib_mma_low",
                T.access_ptr(lo[nt * (bm // 2) + stripe * 4], "rw", 4),
                v[0],
                v[1],
                v[2],
                v[3],
                a[stripe * 2],
                a[stripe * 2 + 1],
            )
        )
        T.evaluate(
            T.call_extern(
                "void",
                "nib_mma_high",
                T.access_ptr(hi[nt * (bm // 2) + stripe * 4], "rw", 4),
                v[0],
                v[1],
                v[2],
                v[3],
                a[bm // 4 + stripe * 2],
                a[bm // 4 + 1 + stripe * 2],
            )
        )

    return product


def folded_pair(bm):
    """Keep the full A8 product in one INT32 bank across E8P stages."""

    @T.macro
    def product(acc, v, a, nt, stripe, coefficient):
        partial = T.alloc_local((4,), T.int32)
        T.evaluate(
            T.call_extern(
                "void",
                "e8p_fold_low",
                T.access_ptr(partial[0], "w", 4),
                v[0],
                v[1],
                v[2],
                v[3],
                a[stripe * 2],
                a[stripe * 2 + 1],
            )
        )
        for j in T.unroll(4):
            acc[nt * (bm // 2) + stripe * 4 + j] += coefficient * partial[j]
        T.evaluate(
            T.call_extern(
                "void",
                "e8p_fold_high",
                T.access_ptr(partial[0], "w", 4),
                v[0],
                v[1],
                v[2],
                v[3],
                a[bm // 4 + stripe * 2],
                a[bm // 4 + stripe * 2 + 1],
            )
        )
        for j in T.unroll(4):
            acc[nt * (bm // 2) + stripe * 4 + j] += (coefficient * 16) * partial[j]

    return product


def store_folded_rows(bm, bn, n, coefficient_sum):
    @T.macro
    def store(acc, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset):
        for nt in T.unroll(2):
            for stripe in T.unroll(bm // 8):
                for r in T.unroll(2):
                    col = bx * bn + warp * 32 + nt * 16 + lane // 4 + r * 8
                    for t in T.unroll(2):
                        row = stripe * 8 + (lane % 4) * 2 + t
                        if row < count and col < n:
                            j = nt * (bm // 2) + stripe * 4 + r * 2 + t
                            value = acc[j] + coefficient_sum * Sum[offset + row]
                            Out[offset + row, col] = rescale(
                                value, WS[expert, col], AS[offset + row]
                            )

    return store


def store_rows(bm, bn, n):
    @T.macro
    def store(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, input_offset):
        for nt in T.unroll(2):
            for stripe in T.unroll(bm // 8):
                for r in T.unroll(2):
                    col = bx * bn + warp * 32 + nt * 16 + lane // 4 + r * 8
                    for t in T.unroll(2):
                        row = stripe * 8 + (lane % 4) * 2 + t
                        if row < count and col < n:
                            j = nt * (bm // 2) + stripe * 4 + r * 2 + t
                            value = 2 * (lo[j] + 16 * hi[j]) + Sum[input_offset + row]
                            Out[offset + row, col] = rescale(
                                value, WS[expert, col], AS[input_offset + row]
                            )

    return store
