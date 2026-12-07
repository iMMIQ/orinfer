"""Exact grouped E8P products with K64-major activation planes.

All warps decode directly into MMA registers. Four activation stages accompany
four compressed K64 stages for Q2 or two compressed K128 stages for Q4.
Cooperative copies hide cp.async completion waits without a producer warp.
Integer products and rounding match the row-major exact expert recipe.
"""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit

from kernels.cuda.model.e8p_core import (
    SOURCE as EXACT_SOURCE,
    DENSE_SOURCE,
    folded_pair,
    store_folded_rows,
    store_unfolded_q4_rows,
    mma_pair,
    store_rows,
    low_plane,
    high_plane,
)
from kernels.cuda.model.integer_core import rescale
from kernels.shared.rows import row_count

SOURCE = (
    EXACT_SOURCE
    + DENSE_SOURCE
    + r"""
// Move parity out of the selector: flipping its first bit changes the low
// nibble by 0xe, while parity changes every decoded nibble by 0x1.
__device__ __forceinline__ unsigned nib_prefill(unsigned c,unsigned b){unsigned pp=__popc(c&255u)&1u;unsigned sel=(c&0x33u)|((c&0xccu)<<6);return b^__byte_perm(0xeee00e00u,0u,sel)^(pp*0x1111111fu);}
"""
)


def _split_a8_block(K):
    width = max(32, 1 << ((K // 8 - 1).bit_length()))

    @T.macro
    def pack(A, Low, High, Sum, first, count):
        T.import_source(SOURCE)
        sums = T.alloc_fragment((4, width), T.int32)
        total = T.alloc_fragment((4,), T.int32)
        T.annotate_layout(
            {
                sums: tilelang.Fragment(
                    (4, width),
                    forward_thread_fn=lambda i, j: i * 32 + j % 32,
                    forward_index_fn=lambda i, j: j // 32,
                )
            }
        )
        for i, j in T.Parallel(4, width):
            sums[i, j] = 0
            if i < count and j < K // 8:
                x = T.ldg32(A[first + i, j * 8])
                y = T.ldg32(A[first + i, j * 8 + 4])
                Low[j // 8, first + i, j % 8] = low_plane(x, y)
                High[j // 8, first + i, j % 8] = high_plane(x, y)
                sums[i, j] = T.call_pure_extern("int32", "nib_sum", x, y)
        T.reduce_sum(sums, total, dim=1)
        for i in T.Parallel(4):
            if i < count:
                Sum[first + i] = total[i]

    return pack


@orin_jit
def split_prefill_a8(rows, K, dynamic_rows=False):
    if any(type(x) is not int or x <= 0 for x in (rows, K)) or K % 128:
        raise ValueError("Invalid K64-major A8 geometry")
    rows = row_count(rows, dynamic_rows)
    pack = _split_a8_block(K)

    @T.prim_func
    def pack_exact_a8(
        A: T.Tensor((rows, K), T.int8),
        Low: T.Tensor((K // 64, rows, 8), T.uint32),
        High: T.Tensor((K // 64, rows, 8), T.uint32),
        Sum: T.Tensor((rows,), T.int32),
    ):
        with T.Kernel(T.ceildiv(rows, 4), threads=128) as by:
            pack(A, Low, High, Sum, by * 4, T.min(4, rows - by * 4))

    return pack_exact_a8


@orin_jit
def split_routed_prefill_a8(rows, K, experts, block_m, dynamic_rows=False):
    if (
        any(type(x) is not int or x <= 0 for x in (rows, K, experts, block_m))
        or K % 128
        or block_m % 4
    ):
        raise ValueError("Invalid routed A8 plane geometry")
    capacity = (rows + block_m - 1) // block_m + min(experts, rows)
    rows = row_count(rows, dynamic_rows)
    pack = _split_a8_block(K)

    @T.prim_func
    def main(
        A: T.Tensor((rows, K), T.int8),
        Counts: T.Tensor((experts,), T.int32),
        Offsets: T.Tensor((experts,), T.int32),
        TE: T.Tensor((capacity,), T.int32),
        TR: T.Tensor((capacity,), T.int32),
        TC: T.Tensor((1,), T.int32),
        Low: T.Tensor((K // 64, rows, 8), T.uint32),
        High: T.Tensor((K // 64, rows, 8), T.uint32),
        Sum: T.Tensor((rows,), T.int32),
    ):
        with T.Kernel(T.ceildiv(rows, block_m) + T.min(experts, rows), threads=128) as tile:
            metadata = T.alloc_local((3,), T.int32)
            if tile < TC[0]:
                metadata[0] = TE[tile]
                metadata[1] = Offsets[metadata[0]] + TR[tile]
                metadata[2] = T.min(block_m, Counts[metadata[0]] - TR[tile])
                for group in T.serial(block_m // 4):
                    pack(
                        A,
                        Low,
                        High,
                        Sum,
                        metadata[1] + group * 4,
                        T.min(4, metadata[2] - group * 4),
                    )

    return main


@orin_jit(
    pass_configs={
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.if_stmt_binding_inline_replayable_binds": False,
    }
)
def e8p_prefill_grouped(
    rows,
    E,
    tiles,
    N,
    K,
    dynamic_rows=False,
    sparse_rows=False,
    row_major=False,
    codec="e8p_q2",
    minimum_blocks=1,
    block_m=16,
    block_n=128,
    specialize_tails=False,
    merge_routed_tiles=False,
):
    """One routed-tile mainloop; optionally predicate empty MMA row stripes.

    Routing and computation share the selected row tile. Sparse candidates
    mask complete hardware M8 stripes inside this body. Offline tuning selects
    both row reuse and whether masking pays off. The wide Q2 tail variant
    uses constant M8/M16 loops when a routed tile has at most 16 live rows.
    Gate/up can merge adjacent 16-row tiles from a shared routing table.
    """
    if (
        any(type(x) is not int or x <= 0 for x in (rows, E, tiles, N, K))
        or type(sparse_rows) is not bool
        or type(row_major) is not bool
        or codec not in ("e8p_q2", "e8p_q4")
        or type(minimum_blocks) is not int
        or not 1 <= minimum_blocks <= 16
        or block_m not in (16, 32)
        or block_n not in (64, 128)
        or block_n != 128
        and codec != "e8p_q2"
        or type(specialize_tails) is not bool
        or specialize_tails
        and block_m != 32
        or type(merge_routed_tiles) is not bool
        or merge_routed_tiles
        and not specialize_tails
        or K % 128
        or K * 128 * 128 > 2**31 - 1
    ):
        raise ValueError("Invalid exact E8P geometry")
    BM, BN, BK = block_m, block_n, 64
    q4 = codec == "e8p_q4"
    packed_k, packed_dtype = (128, T.uint32) if q4 else (64, T.uint16)
    # Matching swizzle for sixteen-byte activation halves and ldmatrix reads.
    input_stride, input_mask = 32, 16
    rows = row_count(rows, dynamic_rows)
    # Group-major strides depend on live rows, rather than allocation capacity.
    group_stride, row_stride = (32, K // 2) if row_major else (rows * 32, 32)
    routing_rows = BM // 2 if merge_routed_tiles else BM
    launch_tiles = (
        T.min(tiles, T.ceildiv(rows, routing_rows) + T.min(E, rows)) if dynamic_rows else tiles
    )

    @T.macro
    def prefetch_weight(P, packed, slot, step, bx, expert, tid):
        if q4:
            # Four lanes fetch a complete physical K128 row. Pair slots retain
            # both K64 operands until their consumers pass the CTA barrier.
            for group in T.unroll(4):
                weight_row = tid // 4 + group * (BN // 4)
                col = (tid % 4) * 4
                T.ptx_cp_async(
                    T.access_ptr(
                        packed[(step // 2) % 2, weight_row, col ^ (((weight_row // 2) % 4) * 4)],
                        "w",
                        4,
                    ),
                    T.access_ptr(
                        P[expert, step // 2, T.min(bx * BN + weight_row, N - 1), col], "r", 4
                    ),
                    4,
                    predicate=bx * BN + weight_row < N,
                )
        else:
            T.ptx_cp_async(
                T.access_ptr(packed[slot, tid, 0], "w", 8),
                T.access_ptr(P[expert, step, T.min(bx * BN + tid, N - 1), 0], "r", 8),
                8,
                predicate=bx * BN + tid < N,
            )

    multiply = folded_pair(BM) if q4 else mma_pair(BM)
    store = store_folded_rows(BM, BN, N, 5) if q4 else store_rows(BM, BN, N)
    multiply_short = folded_pair(8) if q4 else mma_pair(8)
    store_short = store_folded_rows(8, BN, N, 5) if q4 else store_rows(8, BN, N)

    @T.macro
    def project(
        Low,
        High,
        Sum,
        P,
        WS,
        AS,
        Out,
        packed,
        inputs,
        book,
        bx,
        expert,
        offset,
        count,
        tile_rows,
        stripes,
    ):
        tid = T.get_thread_binding()
        lane, warp = tid % 32, tid // 32
        lo = T.alloc_local((tile_rows,), T.int32)
        if not q4:
            hi = T.alloc_local((tile_rows,), T.int32)
        v = T.alloc_local((4,), T.uint32)
        a = T.alloc_local((tile_rows // 2,), T.uint32)
        for i in T.unroll(tile_rows):
            lo[i] = 0
            if not q4:
                hi[i] = 0
        T.sync_threads()
        for initial in T.unroll(min(3, K // BK)):
            if not q4 or initial % 2 == 0:
                prefetch_weight(P, packed, initial, initial, bx, expert, tid)
            if tid < stripes * 16:
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[
                            initial,
                            0,
                            tid // 2,
                            ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                        ],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        Low[
                            (initial) * group_stride
                            + T.min(offset + tid // 2, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + tid // 2 < rows,
                )
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[
                            initial,
                            1,
                            tid // 2,
                            ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                        ],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        High[
                            (initial) * group_stride
                            + T.min(offset + tid // 2, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + tid // 2 < rows,
                )
            T.ptx_commit_group()
        # Four static input positions avoid repeated address calculations.
        # The leading barrier also protects previous input/weight readers
        # before their shared slots are prefetched again.
        for group in T.serial(T.ceildiv(K // BK, 4)):
            for sub in T.unroll(4):
                step = group * 4 + sub
                if step < K // BK:
                    slot = step % 4
                    if q4 and step >= 4 and step % 2 == 0:
                        # The first half shares the next group's K128 copy.
                        if step + 2 < K // BK:
                            T.ptx_wait_group(1)
                        else:
                            T.ptx_wait_group(0)
                    elif step + 2 < K // BK:
                        T.ptx_wait_group(2)
                    elif step + 1 < K // BK:
                        T.ptx_wait_group(1)
                    else:
                        T.ptx_wait_group(0)
                    T.sync_threads()
                    if step + 3 < K // BK:
                        nxt = (step + 3) % 4
                        # In steady state, refill only after both halves
                        # of the old pair have completed their reads.
                        if not q4 or (step >= 2 and step % 2 == 0):
                            prefetch_weight(P, packed, nxt, step + 3, bx, expert, tid)
                        if tid < stripes * 16:
                            T.ptx_cp_async(
                                T.access_ptr(
                                    inputs[
                                        nxt,
                                        0,
                                        tid // 2,
                                        ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                                    ],
                                    "w",
                                    16,
                                ),
                                T.access_ptr(
                                    Low[
                                        (step + 3) * group_stride
                                        + T.min(offset + tid // 2, rows - 1) * row_stride
                                        + (tid % 2) * 16
                                    ],
                                    "r",
                                    16,
                                ),
                                16,
                                predicate=offset + tid // 2 < rows,
                            )
                            T.ptx_cp_async(
                                T.access_ptr(
                                    inputs[
                                        nxt,
                                        1,
                                        tid // 2,
                                        ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                                    ],
                                    "w",
                                    16,
                                ),
                                T.access_ptr(
                                    High[
                                        (step + 3) * group_stride
                                        + T.min(offset + tid // 2, rows - 1) * row_stride
                                        + (tid % 2) * 16
                                    ],
                                    "r",
                                    16,
                                ),
                                16,
                                predicate=offset + tid // 2 < rows,
                            )
                        T.ptx_commit_group()
                    for stripe in T.unroll(stripes):
                        if not sparse_rows or stripe * 8 < count:
                            r_index = lane % 8 + stripe * 8
                            col = (lane // 8 % 2) * 16
                            address = col ^ (((r_index // 4) % 2) * input_mask)
                            if specialize_tails:
                                # Lanes 0–15 supply low-plane addresses and
                                # lanes 16–31 supply high-plane addresses.
                                planes = T.alloc_local((4,), T.uint32)
                                T.evaluate(
                                    T.call_extern(
                                        "void",
                                        "nib_ldm4",
                                        T.access_ptr(
                                            inputs[slot, lane // 16, r_index, address], "r", 16
                                        ),
                                        T.access_ptr(planes[0], "w", 4),
                                    )
                                )
                                for word in T.unroll(2):
                                    a[stripe * 2 + word] = planes[word]
                                    a[tile_rows // 4 + stripe * 2 + word] = planes[word + 2]
                            else:
                                for plane in T.unroll(2):
                                    T.evaluate(
                                        T.call_extern(
                                            "void",
                                            "nib_ldm2",
                                            T.access_ptr(
                                                inputs[slot, plane, r_index, address], "r", 16
                                            ),
                                            T.access_ptr(
                                                a[plane * (tile_rows // 4) + stripe * 2], "w", 2
                                            ),
                                        )
                                    )
                    for nt in T.unroll(2):
                        for level in T.unroll(2 if q4 else 1):
                            for rr in T.unroll(4):
                                n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                                col = lane % 4 + (rr // 2) * 4
                                if q4:
                                    code = (
                                        packed[
                                            (step // 2) % 2,
                                            n,
                                            ((step % 2) * 8 + col) ^ (((n // 2) % 4) * 4),
                                        ]
                                        >> (level * 16)
                                    ) & T.uint32(65535)
                                    v[rr] = T.call_pure_extern(
                                        "uint32", "nib_fast", code, book[code >> 8]
                                    )
                                else:
                                    code = T.cast(packed[slot, n, col], T.uint32)
                                    v[rr] = T.call_pure_extern(
                                        "uint32", "nib_prefill", code, book[code >> 8]
                                    )
                            for stripe in T.unroll(stripes):
                                if not sparse_rows or stripe * 8 < count:
                                    if q4:
                                        if tile_rows == 8:
                                            if level == 0:
                                                multiply_short(lo, v, a, nt, stripe, 8)
                                            else:
                                                multiply_short(lo, v, a, nt, stripe, 2)
                                        elif level == 0:
                                            multiply(lo, v, a, nt, stripe, 8)
                                        else:
                                            multiply(lo, v, a, nt, stripe, 2)
                                    elif tile_rows == 8:
                                        multiply_short(lo, hi, v, a, nt, stripe)
                                    else:
                                        multiply(lo, hi, v, a, nt, stripe)
        if q4:
            if tile_rows == 8:
                store_short(lo, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset)
            else:
                store(lo, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset)
        elif tile_rows == 8:
            store_short(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset)
        else:
            store(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset)

    @T.prim_func
    def exact_e8p_int4(
        Low: T.Tensor((rows * K // 2,), T.int8),
        High: T.Tensor((rows * K // 2,), T.int8),
        Sum: T.Tensor((rows,), T.int32),
        P: T.Tensor((E, K // packed_k, N, packed_k // 8), packed_dtype),
        Book: T.Tensor((256, 1) if q4 else (1, 256, 1), T.uint32),
        WS: T.Tensor((E, N), T.float16),
        AS: T.Tensor((rows,), T.float16),
        Counts: T.Tensor((E,), T.int32),
        Offsets: T.Tensor((E,), T.int32),
        TE: T.Tensor((tiles,), T.int32),
        TR: T.Tensor((tiles,), T.int32),
        TC: T.Tensor((1,), T.int32),
        Out: T.Tensor((rows, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, BN), launch_tiles, threads=BN) as (bx, tile):
            T.import_source(SOURCE)
            T.annotate_min_blocks_per_sm(minimum_blocks)
            tid = T.get_thread_binding()
            packed = T.alloc_shared((2, BN, 16) if q4 else (4, BN, 8), packed_dtype)
            inputs = T.alloc_shared((4, 2, BM, input_stride), T.int8)
            book = T.alloc_shared((256,), T.uint32)
            # Each pair has consecutive offsets in one expert. The second
            # entry remains available to the 16-row down projection.
            if tile < TC[0] and (not merge_routed_tiles or TR[tile] % BM == 0):
                if q4:
                    metadata = T.alloc_local((3,), T.int32)
                    metadata[0] = TE[tile]
                    metadata[1] = Offsets[metadata[0]] + TR[tile]
                    metadata[2] = T.min(BM, Counts[metadata[0]] - TR[tile])
                    expert, offset, count = metadata[0], metadata[1], metadata[2]
                    for i in T.Parallel(256):
                        book[i] = T.call_pure_extern("uint32", "direct_nibble_basis", Book[i, 0])
                else:
                    expert, first = TE[tile], TR[tile]
                    offset = Offsets[expert] + first
                    count = T.min(BM, Counts[expert] - first)
                    for i in T.unroll(256 // BN):
                        book[tid + i * BN] = Book[0, tid + i * BN, 0]
                if specialize_tails and count <= 8:
                    project(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        8 if (merge_routed_tiles or q4) else BM,
                        1,
                    )
                elif specialize_tails and count <= 16:
                    project(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        BM,
                        2,
                    )
                else:
                    project(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        BM,
                        BM // 8,
                    )

    return exact_e8p_int4


def _folded_q2_pair(bm):
    @T.macro
    def product(acc, v, a, nt, stripe):
        partial = T.alloc_local((4,), T.int32)
        T.evaluate(
            T.call_extern(
                "void",
                "nib_mma_low",
                T.access_ptr(acc[nt * (bm // 2) + stripe * 4], "rw", 4),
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
                "e8p_fold_high",
                T.access_ptr(partial[0], "w", 4),
                v[0],
                v[1],
                v[2],
                v[3],
                a[bm // 4 + stripe * 2],
                a[bm // 4 + 1 + stripe * 2],
            )
        )
        for j in T.unroll(4):
            acc[nt * (bm // 2) + stripe * 4 + j] += 16 * partial[j]

    return product


def _store_folded_q2_rows(bm, bn, n):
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
                            value = 2 * acc[j] + Sum[offset + row]
                            Out[offset + row, col] = rescale(
                                value, WS[expert, col], AS[offset + row]
                            )

    return store


@orin_jit(
    pass_configs={
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.if_stmt_binding_inline_replayable_binds": False,
    }
)
def e8p_prefill_fold64(
    rows,
    E,
    tiles,
    N,
    K,
    dynamic_rows=False,
    merge_routed_tiles=False,
    minimum_blocks=1,
    block_n=64,
):
    """Exact Q2 E8P grouped prefill with BM=64 folded accumulators (BN=64 or 128).

    Merges adjacent 32-row routed tiles when merge_routed_tiles=True so large-M
    gate/up projections read each expert's compressed weights once for up to 64
    routed tokens while preserving bit-exact unfolded paths for count <= 32.
    """
    if (
        any(type(x) is not int or x <= 0 for x in (rows, E, tiles, N, K))
        or type(merge_routed_tiles) is not bool
        or type(minimum_blocks) is not int
        or not 1 <= minimum_blocks <= 16
        or block_n not in (64, 128)
        or K % 128
        or K * 128 * 128 > 2**31 - 1
    ):
        raise ValueError("Invalid folded BM=64 E8P geometry")
    BM, BN, BK = 64, block_n, 64
    input_stride, input_mask = 32, 16
    rows = row_count(rows, dynamic_rows)
    group_stride, row_stride = rows * 32, 32
    routing_rows = 32 if merge_routed_tiles else 64
    launch_tiles = (
        T.min(tiles, T.ceildiv(rows, routing_rows) + T.min(E, rows)) if dynamic_rows else tiles
    )
    mul_8 = mma_pair(8)
    st_8 = store_rows(8, BN, N)
    mul_32 = mma_pair(32)
    st_32 = store_rows(32, BN, N)
    mul_64 = _folded_q2_pair(64)
    st_64 = _store_folded_q2_rows(64, BN, N)

    @T.macro
    def load_inputs(Low, High, inputs, slot, step, offset, stripes, tid):
        if BN == 128 or stripes <= 4:
            if tid < stripes * 16:
                r = tid // 2
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[slot, 0, r, ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask)],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        Low[
                            step * group_stride
                            + T.min(offset + r, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows,
                )
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[slot, 1, r, ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask)],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        High[
                            step * group_stride
                            + T.min(offset + r, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows,
                )
        else:
            for half in T.unroll(2):
                r = half * 32 + tid // 2
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[slot, 0, r, ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask)],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        Low[
                            step * group_stride
                            + T.min(offset + r, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows,
                )
                T.ptx_cp_async(
                    T.access_ptr(
                        inputs[slot, 1, r, ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask)],
                        "w",
                        16,
                    ),
                    T.access_ptr(
                        High[
                            step * group_stride
                            + T.min(offset + r, rows - 1) * row_stride
                            + (tid % 2) * 16
                        ],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows,
                )

    @T.macro
    def project_unfolded(
        Low,
        High,
        Sum,
        P,
        WS,
        AS,
        Out,
        packed,
        inputs,
        book,
        bx,
        expert,
        offset,
        count,
        tile_rows,
        stripes,
    ):
        tid = T.get_thread_binding()
        lane, warp = tid % 32, tid // 32
        lo = T.alloc_local((tile_rows,), T.int32)
        hi = T.alloc_local((tile_rows,), T.int32)
        v = T.alloc_local((4,), T.uint32)
        a = T.alloc_local((tile_rows // 2,), T.uint32)
        for i in T.unroll(tile_rows):
            lo[i] = 0
            hi[i] = 0
        T.sync_threads()
        for initial in T.unroll(min(3, K // BK)):
            T.ptx_cp_async(
                T.access_ptr(packed[initial, tid, 0], "w", 8),
                T.access_ptr(P[expert, initial, T.min(bx * BN + tid, N - 1), 0], "r", 8),
                8,
                predicate=bx * BN + tid < N,
            )
            load_inputs(Low, High, inputs, initial, initial, offset, stripes, tid)
            T.ptx_commit_group()
        for step in T.serial(K // BK):
            slot = step % 4
            if step + 2 < K // BK:
                T.ptx_wait_group(2)
            elif step + 1 < K // BK:
                T.ptx_wait_group(1)
            else:
                T.ptx_wait_group(0)
            T.sync_threads()
            if step + 3 < K // BK:
                nxt = (step + 3) % 4
                T.ptx_cp_async(
                    T.access_ptr(packed[nxt, tid, 0], "w", 8),
                    T.access_ptr(P[expert, step + 3, T.min(bx * BN + tid, N - 1), 0], "r", 8),
                    8,
                    predicate=bx * BN + tid < N,
                )
                load_inputs(Low, High, inputs, nxt, step + 3, offset, stripes, tid)
                T.ptx_commit_group()
            for stripe in T.unroll(stripes):
                r_index = lane % 8 + stripe * 8
                col = (lane // 8 % 2) * 16
                address = col ^ (((r_index // 4) % 2) * input_mask)
                planes = T.alloc_local((4,), T.uint32)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "nib_ldm4",
                        T.access_ptr(inputs[slot, lane // 16, r_index, address], "r", 16),
                        T.access_ptr(planes[0], "w", 4),
                    )
                )
                for word in T.unroll(2):
                    a[stripe * 2 + word] = planes[word]
                    a[tile_rows // 4 + stripe * 2 + word] = planes[word + 2]
            for nt in T.unroll(2):
                for rr in T.unroll(4):
                    n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                    col = lane % 4 + (rr // 2) * 4
                    code = T.cast(packed[slot, n, col], T.uint32)
                    v[rr] = T.call_pure_extern("uint32", "nib_prefill", code, book[code >> 8])
                for stripe in T.unroll(stripes):
                    if tile_rows == 8:
                        mul_8(lo, hi, v, a, nt, stripe)
                    else:
                        mul_32(lo, hi, v, a, nt, stripe)
        if tile_rows == 8:
            st_8(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset)
        else:
            st_32(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset)

    @T.macro
    def project_folded64(
        Low, High, Sum, P, WS, AS, Out, packed, inputs, book, bx, expert, offset, count
    ):
        tid = T.get_thread_binding()
        lane, warp = tid % 32, tid // 32
        acc = T.alloc_local((64,), T.int32)
        v = T.alloc_local((4,), T.uint32)
        a = T.alloc_local((32,), T.uint32)
        for i in T.unroll(64):
            acc[i] = 0
        T.sync_threads()
        for initial in T.unroll(min(3, K // BK)):
            T.ptx_cp_async(
                T.access_ptr(packed[initial, tid, 0], "w", 8),
                T.access_ptr(P[expert, initial, T.min(bx * BN + tid, N - 1), 0], "r", 8),
                8,
                predicate=bx * BN + tid < N,
            )
            load_inputs(Low, High, inputs, initial, initial, offset, 8, tid)
            T.ptx_commit_group()
        for step in T.serial(K // BK):
            slot = step % 4
            if step + 2 < K // BK:
                T.ptx_wait_group(2)
            elif step + 1 < K // BK:
                T.ptx_wait_group(1)
            else:
                T.ptx_wait_group(0)
            T.sync_threads()
            if step + 3 < K // BK:
                nxt = (step + 3) % 4
                T.ptx_cp_async(
                    T.access_ptr(packed[nxt, tid, 0], "w", 8),
                    T.access_ptr(P[expert, step + 3, T.min(bx * BN + tid, N - 1), 0], "r", 8),
                    8,
                    predicate=bx * BN + tid < N,
                )
                load_inputs(Low, High, inputs, nxt, step + 3, offset, 8, tid)
                T.ptx_commit_group()
            for stripe in T.unroll(8):
                r_index = lane % 8 + stripe * 8
                col = (lane // 8 % 2) * 16
                address = col ^ (((r_index // 4) % 2) * input_mask)
                planes = T.alloc_local((4,), T.uint32)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "nib_ldm4",
                        T.access_ptr(inputs[slot, lane // 16, r_index, address], "r", 16),
                        T.access_ptr(planes[0], "w", 4),
                    )
                )
                for word in T.unroll(2):
                    a[stripe * 2 + word] = planes[word]
                    a[16 + stripe * 2 + word] = planes[word + 2]
            for nt in T.unroll(2):
                for rr in T.unroll(4):
                    n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                    col = lane % 4 + (rr // 2) * 4
                    code = T.cast(packed[slot, n, col], T.uint32)
                    v[rr] = T.call_pure_extern("uint32", "nib_prefill", code, book[code >> 8])
                for stripe in T.unroll(8):
                    mul_64(acc, v, a, nt, stripe)
        st_64(acc, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset)

    @T.prim_func
    def exact_e8p_int4(
        Low: T.Tensor((rows * K // 2,), T.int8),
        High: T.Tensor((rows * K // 2,), T.int8),
        Sum: T.Tensor((rows,), T.int32),
        P: T.Tensor((E, K // 64, N, 8), T.uint16),
        Book: T.Tensor((1, 256, 1), T.uint32),
        WS: T.Tensor((E, N), T.float16),
        AS: T.Tensor((rows,), T.float16),
        Counts: T.Tensor((E,), T.int32),
        Offsets: T.Tensor((E,), T.int32),
        TE: T.Tensor((tiles,), T.int32),
        TR: T.Tensor((tiles,), T.int32),
        TC: T.Tensor((1,), T.int32),
        Out: T.Tensor((rows, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, BN), launch_tiles, threads=BN) as (bx, tile):
            T.import_source(SOURCE)
            T.annotate_min_blocks_per_sm(minimum_blocks)
            tid = T.get_thread_binding()
            packed = T.alloc_shared((4, BN, 8), T.uint16)
            inputs = T.alloc_shared((4, 2, BM, input_stride), T.int8)
            book = T.alloc_shared((256,), T.uint32)
            if tile < TC[0] and (not merge_routed_tiles or TR[tile] % BM == 0):
                expert, first = TE[tile], TR[tile]
                offset = Offsets[expert] + first
                count = T.min(BM, Counts[expert] - first)
                for i in T.unroll(256 // BN):
                    book[tid + i * BN] = Book[0, tid + i * BN, 0]
                if count <= 8:
                    project_unfolded(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        8,
                        1,
                    )
                elif count <= 16:
                    project_unfolded(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        32,
                        2,
                    )
                elif count <= 32:
                    project_unfolded(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                        32,
                        4,
                    )
                else:
                    project_folded64(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx,
                        expert,
                        offset,
                        count,
                    )

    return exact_e8p_int4


def pack_expert_tokens(M, K, E, top_k):
    """Pack each live source token once and record the inverse dispatch map."""
    m = row_count(M, True)
    pack = _split_a8_block(K)

    @T.prim_func
    def pack_tokens(
        A: T.Tensor((m, K), T.int8),
        IDs: T.Tensor((m, top_k), T.int32),
        RelativeSlot: T.Tensor((m, top_k), T.int32),
        RowOffsets: T.Tensor((E,), T.int32),
        Low: T.Tensor((K // 64, m, 8), T.uint32),
        High: T.Tensor((K // 64, m, 8), T.uint32),
        Sum: T.Tensor((m,), T.int32),
        Sources: T.Tensor((m * top_k,), T.int32),
        SlotMap: T.Tensor((m, top_k), T.int32),
    ):
        with T.Kernel(T.ceildiv(m, 4), threads=128) as block:
            first = block * 4
            pack(A, Low, High, Sum, first, T.min(4, m - first))
            for i, rank in T.Parallel(4, top_k):
                row = first + i
                if row < m:
                    slot = RowOffsets[IDs[row, rank]] + RelativeSlot[row, rank]
                    SlotMap[row, rank] = slot
                    Sources[slot] = row

    return pack_tokens


def expand_expert_slots(M, K, top_k):
    """Copy packed activations to contiguous K64-major expert slots."""
    m = row_count(M, True)
    assignments = m * top_k
    tile = 64

    @T.prim_func
    def expand_slots(
        SrcLow: T.Tensor((K // 64, m, 8), T.uint32),
        SrcHigh: T.Tensor((K // 64, m, 8), T.uint32),
        SrcSum: T.Tensor((m,), T.int32),
        Scale: T.Tensor((m, 1), T.float16),
        Sources: T.Tensor((assignments,), T.int32),
        Low: T.Tensor((K // 64, assignments, 8), T.uint32),
        High: T.Tensor((K // 64, assignments, 8), T.uint32),
        Sum: T.Tensor((assignments,), T.int32),
        DS: T.Tensor((assignments, 1), T.float16),
    ):
        with T.Kernel(T.ceildiv(assignments, tile), K // 64, threads=128) as (block, group):
            for i, word in T.Parallel(tile, 8):
                slot = block * tile + i
                if slot < assignments:
                    token = Sources[slot]
                    Low[group, slot, word] = SrcLow[group, token, word]
                    High[group, slot, word] = SrcHigh[group, token, word]
            if group == 0:
                for i in T.Parallel(tile):
                    slot = block * tile + i
                    if slot < assignments:
                        token = Sources[slot]
                        Sum[slot] = SrcSum[token]
                        DS[slot, 0] = Scale[token, 0]

    return expand_slots


def dispatch_planes_fused(M, K, E, top_k):
    """Single-kernel fused expert dispatch + K64-major A8 plane packing (1 CTA/token).

    Reads each rotated source token A[row, K] once, computes Low/High/Sum once,
    and writes all top_k routed expert slots + SlotMap + DS directly without
    materializing the intermediate MoeA8[m*top_k, K] buffer.
    """
    if any(type(x) is not int or x <= 0 for x in (M, K, E, top_k)) or K % 128 != 0 or K // 8 > 256:
        raise ValueError("Invalid fused dispatch_planes geometry")
    m = row_count(M, True)
    assignments = m * top_k
    threads = K // 8

    @T.prim_func
    def dispatch_planes(
        A: T.Tensor((m, K), T.int8),
        Scale: T.Tensor((m, 1), T.float16),
        IDs: T.Tensor((m, top_k), T.int32),
        RelativeSlot: T.Tensor((m, top_k), T.int32),
        RowOffsets: T.Tensor((E,), T.int32),
        Low: T.Tensor((K // 64, assignments, 8), T.uint32),
        High: T.Tensor((K // 64, assignments, 8), T.uint32),
        Sum: T.Tensor((assignments,), T.int32),
        DS: T.Tensor((assignments, 1), T.float16),
        SlotMap: T.Tensor((m, top_k), T.int32),
    ):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(SOURCE)
            tid = T.get_thread_binding()
            s_slots = T.alloc_shared((top_k,), T.int32)
            s_part = T.alloc_shared((threads,), T.int32)
            if tid < top_k:
                sl = RowOffsets[IDs[row, tid]] + RelativeSlot[row, tid]
                s_slots[tid] = sl
                SlotMap[row, tid] = sl
                DS[sl, 0] = Scale[row, 0]
            x = T.ldg32(A[row, tid * 8])
            y = T.ldg32(A[row, tid * 8 + 4])
            lo = low_plane(x, y)
            hi = high_plane(x, y)
            s_part[tid] = T.call_pure_extern("int32", "nib_sum", x, y)
            T.sync_threads()
            if tid < top_k:
                tot = T.alloc_local((1,), T.int32)
                tot[0] = 0
                for j in T.serial(threads):
                    tot[0] += s_part[j]
                Sum[s_slots[tid]] = tot[0]
            grp = tid // 8
            word = tid % 8
            for rank in T.unroll(top_k):
                sl = s_slots[rank]
                Low[grp, sl, word] = lo
                High[grp, sl, word] = hi

    return dispatch_planes


@orin_jit(
    pass_configs={
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.if_stmt_binding_inline_replayable_binds": False,
    }
)
def e8p_q4_unfolded_grouped(
    rows,
    E,
    tiles,
    N,
    K,
    *,
    block_m=8,
    minimum_blocks=2,
    dynamic_rows=True,
    sparse_rows=False,
    row_major=False,
):
    """Exact two-stage E8P-Q4 grouped GEMM with four unfolded INT4-MMA accumulators.

    Eliminates all per-K64 INT32 folding IMADs by accumulating low/high nibble planes
    for stage 0 and stage 1 independently, folding once in the epilogue (bit-exact).
    """
    if (
        any(type(x) is not int or x <= 0 for x in (rows, E, tiles, N, K))
        or block_m not in (8, 16, 32)
        or type(minimum_blocks) is not int
        or not 1 <= minimum_blocks <= 16
        or type(sparse_rows) is not bool
        or type(row_major) is not bool
        or K % 128
        or K * 128 * 128 > 2**31 - 1
    ):
        raise ValueError("Invalid unfolded E8P-Q4 geometry")
    sub_passes = 2 if block_m == 32 else 1
    BM, BN, BK = (16 if block_m == 32 else block_m), 128, 64
    stripes = BM // 8
    input_stride, input_mask = 32, 16
    rows = row_count(rows, dynamic_rows)
    group_stride, row_stride = (32, K // 2) if row_major else (rows * 32, 32)
    launch_tiles = (
        T.min(tiles, T.ceildiv(rows, block_m) + T.min(E, rows)) if dynamic_rows else tiles
    )
    multiply = mma_pair(BM)
    store = store_unfolded_q4_rows(BM, BN, N)

    @T.macro
    def prefetch_weight_q4(P, packed, step, bx, expert, tid):
        for group in T.unroll(4):
            weight_row = tid // 4 + group * (BN // 4)
            col = (tid % 4) * 4
            T.ptx_cp_async(
                T.access_ptr(
                    packed[(step // 2) % 2, weight_row, col ^ (((weight_row // 2) % 4) * 4)],
                    "w",
                    4,
                ),
                T.access_ptr(P[expert, step // 2, T.min(bx * BN + weight_row, N - 1), col], "r", 4),
                4,
                predicate=bx * BN + weight_row < N,
            )

    @T.prim_func
    def exact_e8p_q4_unfolded(
        Low: T.Tensor((rows * K // 2,), T.int8),
        High: T.Tensor((rows * K // 2,), T.int8),
        Sum: T.Tensor((rows,), T.int32),
        P: T.Tensor((E, K // 128, N, 16), T.uint32),
        Book: T.Tensor((256, 1), T.uint32),
        WS: T.Tensor((E, N), T.float16),
        AS: T.Tensor((rows,), T.float16),
        Counts: T.Tensor((E,), T.int32),
        Offsets: T.Tensor((E,), T.int32),
        TE: T.Tensor((tiles,), T.int32),
        TR: T.Tensor((tiles,), T.int32),
        TC: T.Tensor((1,), T.int32),
        Out: T.Tensor((rows, N), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, BN), launch_tiles, threads=BN) as (bx, tile):
            T.import_source(SOURCE)
            T.annotate_min_blocks_per_sm(minimum_blocks)
            tid = T.get_thread_binding()
            lane, warp = tid % 32, tid // 32
            packed = T.alloc_shared((2, BN, 16), T.uint32)
            inputs = T.alloc_shared((4, 2, BM, input_stride), T.int8)
            book = T.alloc_shared((256,), T.uint32)
            if tile < TC[0]:
                metadata = T.alloc_local((3,), T.int32)
                metadata[0] = TE[tile]
                metadata[1] = Offsets[metadata[0]] + TR[tile]
                metadata[2] = T.min(block_m, Counts[metadata[0]] - TR[tile])
                expert = metadata[0]
                for i in T.Parallel(256):
                    book[i] = T.call_pure_extern("uint32", "direct_nibble_basis", Book[i, 0])
                lo0 = T.alloc_local((BM,), T.int32)
                hi0 = T.alloc_local((BM,), T.int32)
                lo1 = T.alloc_local((BM,), T.int32)
                hi1 = T.alloc_local((BM,), T.int32)
                v = T.alloc_local((4,), T.uint32)
                a = T.alloc_local((BM // 2,), T.uint32)
                for sub_pass in T.serial(sub_passes):
                    if sub_pass * BM < metadata[2]:
                        offset = metadata[1] + sub_pass * BM
                        count = T.min(BM, metadata[2] - sub_pass * BM)
                        for i in T.unroll(BM):
                            lo0[i] = 0
                            hi0[i] = 0
                            lo1[i] = 0
                            hi1[i] = 0
                        T.sync_threads()
                        for initial in T.unroll(min(3, K // BK)):
                            if initial % 2 == 0:
                                prefetch_weight_q4(P, packed, initial, bx, expert, tid)
                            if tid < stripes * 16:
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        inputs[
                                            initial,
                                            0,
                                            tid // 2,
                                            ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        Low[
                                            initial * group_stride
                                            + T.min(offset + tid // 2, rows - 1) * row_stride
                                            + (tid % 2) * 16
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    predicate=offset + tid // 2 < rows,
                                )
                                T.ptx_cp_async(
                                    T.access_ptr(
                                        inputs[
                                            initial,
                                            1,
                                            tid // 2,
                                            ((tid % 2) * 16) ^ (((tid // 8) % 2) * input_mask),
                                        ],
                                        "w",
                                        16,
                                    ),
                                    T.access_ptr(
                                        High[
                                            initial * group_stride
                                            + T.min(offset + tid // 2, rows - 1) * row_stride
                                            + (tid % 2) * 16
                                        ],
                                        "r",
                                        16,
                                    ),
                                    16,
                                    predicate=offset + tid // 2 < rows,
                                )
                            T.ptx_commit_group()
                        for group in T.serial(T.ceildiv(K // BK, 4)):
                            for sub in T.unroll(4):
                                step = group * 4 + sub
                                if step < K // BK:
                                    slot = step % 4
                                    if step >= 4 and step % 2 == 0:
                                        if step + 2 < K // BK:
                                            T.ptx_wait_group(1)
                                        else:
                                            T.ptx_wait_group(0)
                                    elif step + 2 < K // BK:
                                        T.ptx_wait_group(2)
                                    elif step + 1 < K // BK:
                                        T.ptx_wait_group(1)
                                    else:
                                        T.ptx_wait_group(0)
                                    T.sync_threads()
                                    if step + 3 < K // BK:
                                        nxt = (step + 3) % 4
                                        if step >= 2 and step % 2 == 0:
                                            prefetch_weight_q4(P, packed, step + 3, bx, expert, tid)
                                        if tid < stripes * 16:
                                            T.ptx_cp_async(
                                                T.access_ptr(
                                                    inputs[
                                                        nxt,
                                                        0,
                                                        tid // 2,
                                                        ((tid % 2) * 16)
                                                        ^ (((tid // 8) % 2) * input_mask),
                                                    ],
                                                    "w",
                                                    16,
                                                ),
                                                T.access_ptr(
                                                    Low[
                                                        (step + 3) * group_stride
                                                        + T.min(offset + tid // 2, rows - 1)
                                                        * row_stride
                                                        + (tid % 2) * 16
                                                    ],
                                                    "r",
                                                    16,
                                                ),
                                                16,
                                                predicate=offset + tid // 2 < rows,
                                            )
                                            T.ptx_cp_async(
                                                T.access_ptr(
                                                    inputs[
                                                        nxt,
                                                        1,
                                                        tid // 2,
                                                        ((tid % 2) * 16)
                                                        ^ (((tid // 8) % 2) * input_mask),
                                                    ],
                                                    "w",
                                                    16,
                                                ),
                                                T.access_ptr(
                                                    High[
                                                        (step + 3) * group_stride
                                                        + T.min(offset + tid // 2, rows - 1)
                                                        * row_stride
                                                        + (tid % 2) * 16
                                                    ],
                                                    "r",
                                                    16,
                                                ),
                                                16,
                                                predicate=offset + tid // 2 < rows,
                                            )
                                        T.ptx_commit_group()
                                    for stripe in T.unroll(stripes):
                                        if not sparse_rows or stripe * 8 < count:
                                            r_index = lane % 8 + stripe * 8
                                            col = (lane // 8 % 2) * 16
                                            address = col ^ (((r_index // 4) % 2) * input_mask)
                                            planes = T.alloc_local((4,), T.uint32)
                                            T.evaluate(
                                                T.call_extern(
                                                    "void",
                                                    "nib_ldm4",
                                                    T.access_ptr(
                                                        inputs[slot, lane // 16, r_index, address],
                                                        "r",
                                                        16,
                                                    ),
                                                    T.access_ptr(planes[0], "w", 4),
                                                )
                                            )
                                            for word in T.unroll(2):
                                                a[stripe * 2 + word] = planes[word]
                                                a[BM // 4 + stripe * 2 + word] = planes[word + 2]
                                    for nt in T.unroll(2):
                                        for rr in T.unroll(4):
                                            n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                                            col = lane % 4 + (rr // 2) * 4
                                            code = packed[
                                                (step // 2) % 2,
                                                n,
                                                ((step % 2) * 8 + col) ^ (((n // 2) % 4) * 4),
                                            ] & T.uint32(65535)
                                            v[rr] = T.call_pure_extern(
                                                "uint32", "nib_fast", code, book[code >> 8]
                                            )
                                        for stripe in T.unroll(stripes):
                                            if not sparse_rows or stripe * 8 < count:
                                                multiply(lo0, hi0, v, a, nt, stripe)
                                        for rr in T.unroll(4):
                                            n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                                            col = lane % 4 + (rr // 2) * 4
                                            code = (
                                                packed[
                                                    (step // 2) % 2,
                                                    n,
                                                    ((step % 2) * 8 + col) ^ (((n // 2) % 4) * 4),
                                                ]
                                                >> 16
                                            ) & T.uint32(65535)
                                            v[rr] = T.call_pure_extern(
                                                "uint32", "nib_fast", code, book[code >> 8]
                                            )
                                        for stripe in T.unroll(stripes):
                                            if not sparse_rows or stripe * 8 < count:
                                                multiply(lo1, hi1, v, a, nt, stripe)
                        store(
                            lo0,
                            hi0,
                            lo1,
                            hi1,
                            Sum,
                            WS,
                            AS,
                            Out,
                            bx,
                            warp,
                            lane,
                            count,
                            expert,
                            offset,
                        )

    return exact_e8p_q4_unfolded


@orin_jit(
    pass_configs={
        "tl.disable_thread_storage_sync": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.if_stmt_binding_inline_replayable_binds": False,
    }
)
def e8p_down_kcached(
    rows,
    E,
    tiles,
    N=2560,
    K=640,
    *,
    n_mult=5,
    minimum_blocks=2,
    dynamic_rows=True,
    row_major=False,
    merge_routed_tiles=False,
    codec="e8p_q2",
    block_m=32,
    unfolded=False,
):
    """Exact grouped E8P down projection caching all K64 activation planes in SMEM.

    Loads all K//64 input planes once into SMEM and sweeps `n_mult` contiguous
    BN=128 output tiles in a single pipelined weight loop (reducing input traffic and
    CTA count by `n_mult`x while remaining bit-exact with `e8p_prefill_grouped`).
    Supports both `e8p_q2` (K=640) and `e8p_q4` (K in {512, 640}), including
    `block_m in (8, 16, 32)` and `unfolded=True` (zero-IMAD 4-bank INT4-MMA for Q4).
    """
    if (
        any(type(x) is not int or x <= 0 for x in (rows, E, tiles, N, K, n_mult))
        or codec not in ("e8p_q2", "e8p_q4")
        or (codec == "e8p_q2" and (K != 640 or block_m != 32 or unfolded))
        or (codec == "e8p_q4" and (K % 128 != 0 or K > 640 or block_m not in (8, 16, 32)))
        or N % (128 * n_mult)
        or type(row_major) is not bool
        or type(merge_routed_tiles) is not bool
        or type(unfolded) is not bool
        or (merge_routed_tiles and block_m != 32)
        or not 1 <= minimum_blocks <= 16
    ):
        raise ValueError("Invalid K-cached E8P down geometry")
    BM, BN, BK = block_m, 128, 64
    q4 = codec == "e8p_q4"
    k_steps = K // BK
    k_pairs = K // 128
    input_stride, input_mask = 32, 16
    rows_sym = row_count(rows, dynamic_rows)
    group_stride, row_stride = (32, K // 2) if row_major else (rows_sym * 32, 32)
    routing_rows = BM // 2 if merge_routed_tiles else BM
    launch_tiles = (
        T.min(tiles, T.ceildiv(rows_sym, routing_rows) + T.min(E, rows_sym))
        if dynamic_rows
        else tiles
    )
    if q4:
        mul_q4 = folded_pair(BM)
        st_q4 = store_folded_rows(BM, BN, N, 5)
        mul_q4_s = folded_pair(8)
        st_q4_s = store_folded_rows(8, BN, N, 5)
        mul_u8 = mma_pair(8)
        st_u8 = store_unfolded_q4_rows(8, BN, N)
        mul_u16 = mma_pair(16)
        st_u16 = store_unfolded_q4_rows(16, BN, N)

        @T.macro
        def prefetch_q4(P, packed, pslot, kp, bx, expert, tid):
            for group in T.unroll(4):
                weight_row = tid // 4 + group * (BN // 4)
                col = (tid % 4) * 4
                T.ptx_cp_async(
                    T.access_ptr(
                        packed[pslot, weight_row, col ^ (((weight_row // 2) % 4) * 4)], "w", 4
                    ),
                    T.access_ptr(P[expert, kp, T.min(bx * BN + weight_row, N - 1), col], "r", 4),
                    4,
                    predicate=bx * BN + weight_row < N,
                )

        @T.macro
        def run_kcached_q4_unfolded(
            Low,
            High,
            Sum,
            P,
            WS,
            AS,
            Out,
            packed,
            inputs,
            book,
            bx_group,
            expert,
            offset,
            count,
            tile_rows,
            stripes,
        ):
            tid = T.get_thread_binding()
            lane, warp = tid % 32, tid // 32
            lo0 = T.alloc_local((tile_rows,), T.int32)
            hi0 = T.alloc_local((tile_rows,), T.int32)
            lo1 = T.alloc_local((tile_rows,), T.int32)
            hi1 = T.alloc_local((tile_rows,), T.int32)
            v = T.alloc_local((4,), T.uint32)
            a = T.alloc_local((tile_rows // 2,), T.uint32)

            T.sync_threads()
            if tid < stripes * 16:
                r = tid // 2
                c = (tid % 2) * 16
                c_swiz = c ^ (((tid // 8) % 2) * input_mask)
                for ks in T.unroll(k_steps):
                    T.ptx_cp_async(
                        T.access_ptr(inputs[ks, 0, r, c_swiz], "w", 16),
                        T.access_ptr(
                            Low[
                                ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c
                            ],
                            "r",
                            16,
                        ),
                        16,
                        predicate=offset + r < rows_sym,
                    )
                    T.ptx_cp_async(
                        T.access_ptr(inputs[ks, 1, r, c_swiz], "w", 16),
                        T.access_ptr(
                            High[
                                ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c
                            ],
                            "r",
                            16,
                        ),
                        16,
                        predicate=offset + r < rows_sym,
                    )
            T.ptx_commit_group()
            bx0 = bx_group * n_mult
            prefetch_q4(P, packed, 0, 0, bx0, expert, tid)
            T.ptx_commit_group()

            total_pairs = n_mult * k_pairs
            for gpair in T.serial(total_pairs):
                nt_sub = gpair // k_pairs
                kp = gpair % k_pairs
                bx = bx_group * n_mult + nt_sub
                pslot = gpair % 2
                if kp == 0:
                    for i in T.unroll(tile_rows):
                        lo0[i] = 0
                        hi0[i] = 0
                        lo1[i] = 0
                        hi1[i] = 0
                T.ptx_wait_group(0)
                T.sync_threads()
                if gpair + 1 < total_pairs:
                    nxt_g = gpair + 1
                    nxt_bx = bx_group * n_mult + (nxt_g // k_pairs)
                    nxt_kp = nxt_g % k_pairs
                    prefetch_q4(P, packed, nxt_g % 2, nxt_kp, nxt_bx, expert, tid)
                    T.ptx_commit_group()

                for half in T.unroll(2):
                    ks = kp * 2 + half
                    for stripe in T.unroll(stripes):
                        r_index = lane % 8 + stripe * 8
                        col = (lane // 8 % 2) * 16
                        address = col ^ (((r_index // 4) % 2) * input_mask)
                        planes = T.alloc_local((4,), T.uint32)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "nib_ldm4",
                                T.access_ptr(inputs[ks, lane // 16, r_index, address], "r", 16),
                                T.access_ptr(planes[0], "w", 4),
                            )
                        )
                        for word in T.unroll(2):
                            a[stripe * 2 + word] = planes[word]
                            a[tile_rows // 4 + stripe * 2 + word] = planes[word + 2]
                    for nt in T.unroll(2):
                        for rr in T.unroll(4):
                            n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                            col = lane % 4 + (rr // 2) * 4
                            code = packed[
                                pslot,
                                n,
                                (half * 8 + col) ^ (((n // 2) % 4) * 4),
                            ] & T.uint32(65535)
                            v[rr] = T.call_pure_extern("uint32", "nib_fast", code, book[code >> 8])
                        for stripe in T.unroll(stripes):
                            if tile_rows == 8:
                                mul_u8(lo0, hi0, v, a, nt, stripe)
                            else:
                                mul_u16(lo0, hi0, v, a, nt, stripe)
                        for rr in T.unroll(4):
                            n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                            col = lane % 4 + (rr // 2) * 4
                            code = (
                                packed[
                                    pslot,
                                    n,
                                    (half * 8 + col) ^ (((n // 2) % 4) * 4),
                                ]
                                >> 16
                            ) & T.uint32(65535)
                            v[rr] = T.call_pure_extern("uint32", "nib_fast", code, book[code >> 8])
                        for stripe in T.unroll(stripes):
                            if tile_rows == 8:
                                mul_u8(lo1, hi1, v, a, nt, stripe)
                            else:
                                mul_u16(lo1, hi1, v, a, nt, stripe)

                if kp == k_pairs - 1:
                    if tile_rows == 8:
                        st_u8(
                            lo0,
                            hi0,
                            lo1,
                            hi1,
                            Sum,
                            WS,
                            AS,
                            Out,
                            bx,
                            warp,
                            lane,
                            count,
                            expert,
                            offset,
                        )
                    else:
                        st_u16(
                            lo0,
                            hi0,
                            lo1,
                            hi1,
                            Sum,
                            WS,
                            AS,
                            Out,
                            bx,
                            warp,
                            lane,
                            count,
                            expert,
                            offset,
                        )

        @T.macro
        def run_kcached_q4(
            Low,
            High,
            Sum,
            P,
            WS,
            AS,
            Out,
            packed,
            inputs,
            book,
            bx_group,
            expert,
            offset,
            count,
            tile_rows,
            stripes,
        ):
            tid = T.get_thread_binding()
            lane, warp = tid % 32, tid // 32
            lo = T.alloc_local((tile_rows,), T.int32)
            v = T.alloc_local((4,), T.uint32)
            a = T.alloc_local((tile_rows // 2,), T.uint32)

            T.sync_threads()
            if tid < stripes * 16:
                r = tid // 2
                c = (tid % 2) * 16
                c_swiz = c ^ (((tid // 8) % 2) * input_mask)
                for ks in T.unroll(k_steps):
                    T.ptx_cp_async(
                        T.access_ptr(inputs[ks, 0, r, c_swiz], "w", 16),
                        T.access_ptr(
                            Low[
                                ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c
                            ],
                            "r",
                            16,
                        ),
                        16,
                        predicate=offset + r < rows_sym,
                    )
                    T.ptx_cp_async(
                        T.access_ptr(inputs[ks, 1, r, c_swiz], "w", 16),
                        T.access_ptr(
                            High[
                                ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c
                            ],
                            "r",
                            16,
                        ),
                        16,
                        predicate=offset + r < rows_sym,
                    )
            T.ptx_commit_group()
            bx0 = bx_group * n_mult
            prefetch_q4(P, packed, 0, 0, bx0, expert, tid)
            T.ptx_commit_group()

            total_pairs = n_mult * k_pairs
            for gpair in T.serial(total_pairs):
                nt_sub = gpair // k_pairs
                kp = gpair % k_pairs
                bx = bx_group * n_mult + nt_sub
                pslot = gpair % 2
                if kp == 0:
                    for i in T.unroll(tile_rows):
                        lo[i] = 0
                T.ptx_wait_group(0)
                T.sync_threads()
                if gpair + 1 < total_pairs:
                    nxt_g = gpair + 1
                    nxt_bx = bx_group * n_mult + (nxt_g // k_pairs)
                    nxt_kp = nxt_g % k_pairs
                    prefetch_q4(P, packed, nxt_g % 2, nxt_kp, nxt_bx, expert, tid)
                    T.ptx_commit_group()

                for half in T.unroll(2):
                    ks = kp * 2 + half
                    for stripe in T.unroll(stripes):
                        r_index = lane % 8 + stripe * 8
                        col = (lane // 8 % 2) * 16
                        address = col ^ (((r_index // 4) % 2) * input_mask)
                        planes = T.alloc_local((4,), T.uint32)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "nib_ldm4",
                                T.access_ptr(inputs[ks, lane // 16, r_index, address], "r", 16),
                                T.access_ptr(planes[0], "w", 4),
                            )
                        )
                        for word in T.unroll(2):
                            a[stripe * 2 + word] = planes[word]
                            a[tile_rows // 4 + stripe * 2 + word] = planes[word + 2]
                    for nt in T.unroll(2):
                        for level in T.unroll(2):
                            for rr in T.unroll(4):
                                n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                                col = lane % 4 + (rr // 2) * 4
                                code = (
                                    packed[
                                        pslot,
                                        n,
                                        (half * 8 + col) ^ (((n // 2) % 4) * 4),
                                    ]
                                    >> (level * 16)
                                ) & T.uint32(65535)
                                v[rr] = T.call_pure_extern(
                                    "uint32", "nib_fast", code, book[code >> 8]
                                )
                            for stripe in T.unroll(stripes):
                                if tile_rows == 8:
                                    if level == 0:
                                        mul_q4_s(lo, v, a, nt, stripe, 8)
                                    else:
                                        mul_q4_s(lo, v, a, nt, stripe, 2)
                                elif level == 0:
                                    mul_q4(lo, v, a, nt, stripe, 8)
                                else:
                                    mul_q4(lo, v, a, nt, stripe, 2)

                if kp == k_pairs - 1:
                    if tile_rows == 8:
                        st_q4_s(lo, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset)
                    else:
                        st_q4(lo, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset)

        @T.prim_func
        def exact_e8p_down_kcached_q4(
            Low: T.Tensor((rows_sym * K // 2,), T.int8),
            High: T.Tensor((rows_sym * K // 2,), T.int8),
            Sum: T.Tensor((rows_sym,), T.int32),
            P: T.Tensor((E, K // 128, N, 16), T.uint32),
            Book: T.Tensor((256, 1), T.uint32),
            WS: T.Tensor((E, N), T.float16),
            AS: T.Tensor((rows_sym,), T.float16),
            Counts: T.Tensor((E,), T.int32),
            Offsets: T.Tensor((E,), T.int32),
            TE: T.Tensor((tiles,), T.int32),
            TR: T.Tensor((tiles,), T.int32),
            TC: T.Tensor((1,), T.int32),
            Out: T.Tensor((rows_sym, N), T.float16),
        ):
            with T.Kernel(N // (BN * n_mult), launch_tiles, threads=BN) as (bx_group, tile):
                T.import_source(SOURCE)
                T.annotate_min_blocks_per_sm(minimum_blocks)
                packed = T.alloc_shared((2, BN, 16), T.uint32)
                inputs = T.alloc_shared((k_steps, 2, BM, input_stride), T.int8)
                book = T.alloc_shared((256,), T.uint32)
                if tile < TC[0] and (not merge_routed_tiles or TR[tile] % BM == 0):
                    metadata = T.alloc_local((3,), T.int32)
                    metadata[0] = TE[tile]
                    metadata[1] = Offsets[metadata[0]] + TR[tile]
                    metadata[2] = T.min(BM, Counts[metadata[0]] - TR[tile])
                    expert, offset, count = metadata[0], metadata[1], metadata[2]
                    for i in T.Parallel(256):
                        book[i] = T.call_pure_extern("uint32", "direct_nibble_basis", Book[i, 0])
                    if BM == 8:
                        if unfolded:
                            run_kcached_q4_unfolded(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                8,
                                1,
                            )
                        else:
                            run_kcached_q4(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                8,
                                1,
                            )
                    elif BM == 16:
                        if unfolded:
                            if count <= 8:
                                run_kcached_q4_unfolded(
                                    Low,
                                    High,
                                    Sum,
                                    P,
                                    WS,
                                    AS,
                                    Out,
                                    packed,
                                    inputs,
                                    book,
                                    bx_group,
                                    expert,
                                    offset,
                                    count,
                                    8,
                                    1,
                                )
                            else:
                                run_kcached_q4_unfolded(
                                    Low,
                                    High,
                                    Sum,
                                    P,
                                    WS,
                                    AS,
                                    Out,
                                    packed,
                                    inputs,
                                    book,
                                    bx_group,
                                    expert,
                                    offset,
                                    count,
                                    16,
                                    2,
                                )
                        else:
                            if count <= 8:
                                run_kcached_q4(
                                    Low,
                                    High,
                                    Sum,
                                    P,
                                    WS,
                                    AS,
                                    Out,
                                    packed,
                                    inputs,
                                    book,
                                    bx_group,
                                    expert,
                                    offset,
                                    count,
                                    8,
                                    1,
                                )
                            else:
                                run_kcached_q4(
                                    Low,
                                    High,
                                    Sum,
                                    P,
                                    WS,
                                    AS,
                                    Out,
                                    packed,
                                    inputs,
                                    book,
                                    bx_group,
                                    expert,
                                    offset,
                                    count,
                                    16,
                                    2,
                                )
                    elif count <= 8:
                        if unfolded:
                            run_kcached_q4_unfolded(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                8,
                                1,
                            )
                        else:
                            run_kcached_q4(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                8,
                                1,
                            )
                    elif count <= 16:
                        if unfolded:
                            run_kcached_q4_unfolded(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                16,
                                2,
                            )
                        else:
                            run_kcached_q4(
                                Low,
                                High,
                                Sum,
                                P,
                                WS,
                                AS,
                                Out,
                                packed,
                                inputs,
                                book,
                                bx_group,
                                expert,
                                offset,
                                count,
                                BM,
                                2,
                            )
                    else:
                        run_kcached_q4(
                            Low,
                            High,
                            Sum,
                            P,
                            WS,
                            AS,
                            Out,
                            packed,
                            inputs,
                            book,
                            bx_group,
                            expert,
                            offset,
                            count,
                            BM,
                            4,
                        )

        return exact_e8p_down_kcached_q4

    multiply = mma_pair(BM)
    store = store_rows(BM, BN, N)
    multiply_short = mma_pair(8)
    store_short = store_rows(8, BN, N)

    @T.macro
    def run_kcached(
        Low,
        High,
        Sum,
        P,
        WS,
        AS,
        Out,
        packed,
        inputs,
        book,
        bx_group,
        expert,
        offset,
        count,
        tile_rows,
        stripes,
    ):
        tid = T.get_thread_binding()
        lane, warp = tid % 32, tid // 32
        lo = T.alloc_local((tile_rows,), T.int32)
        hi = T.alloc_local((tile_rows,), T.int32)
        v = T.alloc_local((4,), T.uint32)
        a = T.alloc_local((tile_rows // 2,), T.uint32)

        T.sync_threads()
        if tid < stripes * 16:
            r = tid // 2
            c = (tid % 2) * 16
            c_swiz = c ^ (((tid // 8) % 2) * input_mask)
            for ks in T.unroll(k_steps):
                T.ptx_cp_async(
                    T.access_ptr(inputs[ks, 0, r, c_swiz], "w", 16),
                    T.access_ptr(
                        Low[ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows_sym,
                )
                T.ptx_cp_async(
                    T.access_ptr(inputs[ks, 1, r, c_swiz], "w", 16),
                    T.access_ptr(
                        High[ks * group_stride + T.min(offset + r, rows_sym - 1) * row_stride + c],
                        "r",
                        16,
                    ),
                    16,
                    predicate=offset + r < rows_sym,
                )
        T.ptx_commit_group()
        bx0 = bx_group * n_mult
        for initial in T.unroll(3):
            T.ptx_cp_async(
                T.access_ptr(packed[initial, tid, 0], "w", 8),
                T.access_ptr(P[expert, initial, T.min(bx0 * BN + tid, N - 1), 0], "r", 8),
                8,
                predicate=bx0 * BN + tid < N,
            )
            T.ptx_commit_group()

        total_steps = n_mult * k_steps
        for gstep in T.serial(total_steps):
            nt_sub = gstep // k_steps
            ks = gstep % k_steps
            bx = bx_group * n_mult + nt_sub
            slot = gstep % 4
            if ks == 0:
                for i in T.unroll(tile_rows):
                    lo[i] = 0
                    hi[i] = 0
            if gstep + 2 < total_steps:
                T.ptx_wait_group(2)
            elif gstep + 1 < total_steps:
                T.ptx_wait_group(1)
            else:
                T.ptx_wait_group(0)
            T.sync_threads()
            if gstep + 3 < total_steps:
                nxt_g = gstep + 3
                nxt_bx = bx_group * n_mult + (nxt_g // k_steps)
                nxt_ks = nxt_g % k_steps
                nxt_slot = nxt_g % 4
                T.ptx_cp_async(
                    T.access_ptr(packed[nxt_slot, tid, 0], "w", 8),
                    T.access_ptr(P[expert, nxt_ks, T.min(nxt_bx * BN + tid, N - 1), 0], "r", 8),
                    8,
                    predicate=nxt_bx * BN + tid < N,
                )
                T.ptx_commit_group()

            for stripe in T.unroll(stripes):
                r_index = lane % 8 + stripe * 8
                col = (lane // 8 % 2) * 16
                address = col ^ (((r_index // 4) % 2) * input_mask)
                planes = T.alloc_local((4,), T.uint32)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "nib_ldm4",
                        T.access_ptr(inputs[ks, lane // 16, r_index, address], "r", 16),
                        T.access_ptr(planes[0], "w", 4),
                    )
                )
                for word in T.unroll(2):
                    a[stripe * 2 + word] = planes[word]
                    a[tile_rows // 4 + stripe * 2 + word] = planes[word + 2]

            for nt in T.unroll(2):
                for rr in T.unroll(4):
                    n = warp * 32 + nt * 16 + lane // 4 + (rr % 2) * 8
                    col = lane % 4 + (rr // 2) * 4
                    code = T.cast(packed[slot, n, col], T.uint32)
                    v[rr] = T.call_pure_extern("uint32", "nib_prefill", code, book[code >> 8])
                for stripe in T.unroll(stripes):
                    if tile_rows == 8:
                        multiply_short(lo, hi, v, a, nt, stripe)
                    else:
                        multiply(lo, hi, v, a, nt, stripe)

            if ks == k_steps - 1:
                if tile_rows == 8:
                    store_short(
                        lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset
                    )
                else:
                    store(lo, hi, Sum, WS, AS, Out, bx, warp, lane, count, expert, offset, offset)

    @T.prim_func
    def exact_e8p_down_kcached(
        Low: T.Tensor((rows_sym * K // 2,), T.int8),
        High: T.Tensor((rows_sym * K // 2,), T.int8),
        Sum: T.Tensor((rows_sym,), T.int32),
        P: T.Tensor((E, K // 64, N, 8), T.uint16),
        Book: T.Tensor((1, 256, 1), T.uint32),
        WS: T.Tensor((E, N), T.float16),
        AS: T.Tensor((rows_sym,), T.float16),
        Counts: T.Tensor((E,), T.int32),
        Offsets: T.Tensor((E,), T.int32),
        TE: T.Tensor((tiles,), T.int32),
        TR: T.Tensor((tiles,), T.int32),
        TC: T.Tensor((1,), T.int32),
        Out: T.Tensor((rows_sym, N), T.float16),
    ):
        with T.Kernel(N // (BN * n_mult), launch_tiles, threads=BN) as (bx_group, tile):
            T.import_source(SOURCE)
            T.annotate_min_blocks_per_sm(minimum_blocks)
            tid = T.get_thread_binding()
            packed = T.alloc_shared((4, BN, 8), T.uint16)
            inputs = T.alloc_shared((k_steps, 2, BM, input_stride), T.int8)
            book = T.alloc_shared((256,), T.uint32)
            if tile < TC[0] and (not merge_routed_tiles or TR[tile] % BM == 0):
                expert, first = TE[tile], TR[tile]
                offset = Offsets[expert] + first
                count = T.min(BM, Counts[expert] - first)
                for i in T.unroll(256 // BN):
                    book[tid + i * BN] = Book[0, tid + i * BN, 0]
                if count <= 8:
                    run_kcached(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx_group,
                        expert,
                        offset,
                        count,
                        8,
                        1,
                    )
                elif count <= 16:
                    run_kcached(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx_group,
                        expert,
                        offset,
                        count,
                        BM,
                        2,
                    )
                else:
                    run_kcached(
                        Low,
                        High,
                        Sum,
                        P,
                        WS,
                        AS,
                        Out,
                        packed,
                        inputs,
                        book,
                        bx_group,
                        expert,
                        offset,
                        count,
                        BM,
                        4,
                    )

    return exact_e8p_down_kcached
