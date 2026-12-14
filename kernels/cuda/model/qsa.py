"""Original QSA semantics on SM87: group-4 index, exact radix top-k, sparse GQA.

The index stores the mean of raw projected keys, normalized with zero-centered
RMS gamma and rotated at the FIRST token of each complete group. Scores are
sum_h relu(q_h @ k) / sqrt(128). Selection is exact, with lower block IDs winning
score ties; selected blocks plus the incomplete causal tail feed attention.
All arithmetic is TileLang; allocations and request positions belong to callers.
"""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count, explicit_scalar


def geometry(m, capacity):
    if type(m) is not int or type(capacity) is not int or not 1 <= m <= capacity <= 262144:
        raise ValueError("QSA requires 1 <= rows <= capacity <= 262144")
    return (capacity + 3) // 4


@orin_jit
def index_query(m: int, capacity: int = 0, dynamic_rows: bool = False):
    mrope = capacity > 0

    m = row_count(m, dynamic_rows)

    @T.macro
    def prepare(QK, Weight, Position, Query, Coordinates):
        with T.Kernel(m, 4, threads=128) as (row, head):
            x = T.alloc_fragment((128,), T.float32)
            square = T.alloc_fragment((128,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            normalized = T.alloc_shared((128,), T.float32)
            for d in T.Parallel(128):
                x[d] = T.cast(QK[row, head, d], T.float32)
                square[d] = x[d] * x[d]
            T.reduce_sum(square, total, dim=0)
            for d in T.Parallel(128):
                normalized[d] = x[d] * T.rsqrt(total[0] / 128 + 1e-6) * Weight[d]
            for d in T.Parallel(128):
                pair = T.if_then_else(d < 32, d, T.if_then_else(d < 64, d - 32, 0))
                coordinate = T.alloc_var(T.int32)
                coordinate = Position[0] + row
                if mrope:
                    axis = T.if_then_else(
                        pair % 3 == 1 and pair < 33,
                        1,
                        T.if_then_else(pair % 3 == 2 and pair < 30, 2, 0),
                    )
                    coordinate = Coordinates[Position[0] + row, axis]
                angle = T.cast(coordinate, T.float32) * T.pow(1e7, -2.0 * pair / 64)
                if d < 32:
                    Query[row, head, d] = normalized[d] * T.cos(angle) - normalized[d + 32] * T.sin(
                        angle
                    )
                elif d < 64:
                    Query[row, head, d] = normalized[d] * T.cos(angle) + normalized[d - 32] * T.sin(
                        angle
                    )
                else:
                    Query[row, head, d] = normalized[d]

    if mrope:

        @T.prim_func
        def main(
            QK: T.Tensor((m, 5, 128), T.float16),
            Weight: T.Tensor((128,), T.float32),
            Position: T.Tensor((1,), T.int32),
            Query: T.Tensor((m, 4, 128), T.float16),
            Coordinates: T.Tensor((capacity, 3), T.int32),
        ):
            prepare(QK, Weight, Position, Query, Coordinates)
    else:

        @T.prim_func
        def main(
            QK: T.Tensor((m, 5, 128), T.float16),
            Weight: T.Tensor((128,), T.float32),
            Position: T.Tensor((1,), T.int32),
            Query: T.Tensor((m, 4, 128), T.float16),
        ):
            prepare(QK, Weight, Position, Query, Position)

    return main


@orin_jit
def index_compress(
    m: int,
    capacity: int,
    mrope: bool = False,
    dynamic_rows: bool = False,
):
    blocks = geometry(m, capacity)

    m = count = row_count(m, dynamic_rows)

    @T.macro
    def prepare(QK, Pending, Weight, Position, Cache, Coordinates):
        with T.Kernel(T.ceildiv(m + 3, 4), threads=128) as group:
            block = Position[0] // 4 + group
            if (block + 1) * 4 <= Position[0] + count:
                x = T.alloc_fragment((128,), T.float32)
                square = T.alloc_fragment((128,), T.float32)
                total = T.alloc_fragment((1,), T.float32)
                normalized = T.alloc_shared((128,), T.float32)
                T.clear(x)
                for offset in T.serial(4):
                    token = block * 4 + offset
                    for d in T.Parallel(128):
                        if token < Position[0]:
                            x[d] += T.cast(Pending[token % 4, d], T.float32)
                        else:
                            x[d] += T.cast(QK[token - Position[0], 4, d], T.float32)
                for d in T.Parallel(128):
                    x[d] = T.cast(T.cast(x[d] * 0.25, T.float16), T.float32)
                    square[d] = x[d] * x[d]
                T.reduce_sum(square, total, dim=0)
                for d in T.Parallel(128):
                    normalized[d] = x[d] * T.rsqrt(total[0] / 128 + 1e-6) * Weight[d]
                for d in T.Parallel(128):
                    pair = T.if_then_else(d < 32, d, T.if_then_else(d < 64, d - 32, 0))
                    coordinate = T.alloc_var(T.int32)
                    coordinate = block * 4
                    if mrope:
                        axis = T.if_then_else(
                            pair % 3 == 1 and pair < 33,
                            1,
                            T.if_then_else(pair % 3 == 2 and pair < 30, 2, 0),
                        )
                        coordinate = Coordinates[block * 4, axis]
                    angle = T.cast(coordinate, T.float32) * T.pow(1e7, -2.0 * pair / 64)
                    if d < 32:
                        Cache[block, d] = normalized[d] * T.cos(angle) - normalized[d + 32] * T.sin(
                            angle
                        )
                    elif d < 64:
                        Cache[block, d] = normalized[d] * T.cos(angle) + normalized[d - 32] * T.sin(
                            angle
                        )
                    else:
                        Cache[block, d] = normalized[d]

    if mrope:

        @T.prim_func
        def main(
            QK: T.Tensor((m, 5, 128), T.float16),
            Pending: T.Tensor((4, 128), T.float16),
            Weight: T.Tensor((128,), T.float32),
            Position: T.Tensor((1,), T.int32),
            Cache: T.Tensor((blocks, 128), T.float16),
            Coordinates: T.Tensor((capacity, 3), T.int32),
        ):
            prepare(QK, Pending, Weight, Position, Cache, Coordinates)
    else:

        @T.prim_func
        def main(
            QK: T.Tensor((m, 5, 128), T.float16),
            Pending: T.Tensor((4, 128), T.float16),
            Weight: T.Tensor((128,), T.float32),
            Position: T.Tensor((1,), T.int32),
            Cache: T.Tensor((blocks, 128), T.float16),
        ):
            prepare(QK, Pending, Weight, Position, Cache, Position)

    return main


@orin_jit
def index_pending(m: int, dynamic_rows: bool = False):
    """Run after compression. One owner per ring slot, including arbitrary chunks."""

    m = count = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        QK: T.Tensor((m, 5, 128), T.float16),
        Position: T.Tensor((1,), T.int32),
        Pending: T.Tensor((4, 128), T.float16),
    ):
        with T.Kernel(4, threads=128) as slot:
            last = Position[0] + count - 1
            token = last - (last - slot) % 4
            if token >= Position[0]:
                for d in T.Parallel(128):
                    Pending[slot, d] = QK[token - Position[0], 4, d]

    return main


@orin_jit
def index_scores(
    m: int,
    capacity: int,
    dynamic_rows: bool = False,
    stripes: int | None = 8,
    *,
    query_major: bool = False,
    query_tile: int = 4,
    key_tile: int = 64,
):
    blocks = geometry(m, capacity)
    if stripes is not None and (type(stripes) is not int or stripes <= 0):
        raise ValueError("Invalid QSA stripe count")
    if query_tile not in (4, 8) or key_tile not in (64, 128):
        raise ValueError("Invalid QSA index score tile")
    heads = query_tile * 4
    symbolic_stripes = stripes is None
    stripes = (
        T.dynamic("stripes")
        if symbolic_stripes
        else min((blocks + key_tile - 1) // key_tile, stripes)
    )

    m = count = row_count(m, dynamic_rows)
    score_shape = (m * blocks,) if query_major else (blocks, m)

    @T.prim_func
    def main(
        Query: T.Tensor((m, 4, 128), T.float16),
        Cache: T.Tensor((blocks, 128), T.float16),
        Position: T.Tensor((1,), T.int32),
        Scores: T.Tensor(score_shape, T.float32),
    ):
        with T.Kernel(T.ceildiv(m, query_tile), stripes, threads=128) as (qr, stripe):
            q = T.alloc_shared((heads, 128), T.float16)
            k = T.alloc_shared((key_tile, 128), T.float16)
            acc = T.alloc_fragment((heads, key_tile), T.float32)
            reduced = T.alloc_fragment((query_tile, key_tile), T.float32)
            view = T.reshape(acc, (query_tile, 4, key_tile))
            live_blocks = (Position[0] + count) // 4
            # Stable graph/workspace addresses, but only live causal tiles run.
            for turn in T.serial(
                T.ceildiv(
                    T.max(
                        0,
                        T.ceildiv(
                            (Position[0] + T.min(count, (qr + 1) * query_tile)) // 4, key_tile
                        )
                        - stripe,
                    ),
                    stripes,
                )
            ):
                kb = stripe + turn * stripes
                T.clear(reduced)
                for i, d in T.Parallel(heads, 128):
                    row = qr * query_tile + i // 4
                    q[i, d] = 0
                    if row < count:
                        q[i, d] = Query[row, i % 4, d]
                for i, d in T.Parallel(key_tile, 128):
                    block = kb * key_tile + i
                    k[i, d] = 0
                    if block < live_blocks:
                        k[i, d] = Cache[block, d]
                T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(heads, key_tile):
                    acc[i, j] = T.max(acc[i, j], 0.0)
                T.reduce_sum(view, reduced, dim=1)
                for i, j in T.Parallel(query_tile, key_tile):
                    row = qr * query_tile + i
                    block = kb * key_tile + j
                    if row < m and block < (Position[0] + row + 1) // 4:
                        if query_major:
                            # Demand mapping covers only the live score prefix.
                            Scores[row * live_blocks + block] = reduced[i, j] * 128**-0.5
                        else:
                            Scores[block, row] = reduced[i, j] * 128**-0.5

    return explicit_scalar(main, stripes) if symbolic_stripes else main


@orin_jit
def radix_histogram(
    m: int,
    capacity: int,
    shift: int | None,
    tile: int = 1024,
    dynamic_rows: bool = False,
):
    blocks = geometry(m, capacity)
    segments = (blocks + tile - 1) // tile
    stripes = min(segments, 2)
    if shift is not None and shift not in (24, 16, 8, 0):
        raise ValueError("Invalid radix byte")

    symbolic_shift = shift is None
    shift = T.dynamic("shift") if symbolic_shift else shift

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Scores: T.Tensor((blocks, m), T.float32),
        Prefix: T.Tensor((m,), T.int32),
        Position: T.Tensor((1,), T.int32),
        Hist: T.Tensor((m, segments, 256), T.int32),
    ):
        with T.Kernel(m, stripes, threads=128) as (row, stripe):
            hist = T.alloc_shared((256,), T.int32)
            for turn in T.serial(
                T.ceildiv(T.max(0, T.ceildiv((Position[0] + row + 1) // 4, tile) - stripe), stripes)
            ):
                segment = stripe + turn * stripes
                T.clear(hist)
                for i in T.Parallel(tile):
                    block = segment * tile + i
                    if block < (Position[0] + row + 1) // 4:
                        key = T.reinterpret(T.int32, Scores[block, row])
                        if shift == 24 or key >> (shift + 8) == Prefix[row] >> (shift + 8):
                            T.atomic_add(hist[(key >> shift) & 255], 1)
                T.copy(hist, Hist[row, segment, :])

    return explicit_scalar(main, shift) if symbolic_shift else main


@orin_jit
def radix_choose(
    m: int,
    capacity: int,
    shift: int | None,
    tile: int = 1024,
    dynamic_rows: bool = False,
):
    blocks = geometry(m, capacity)
    segments = (blocks + tile - 1) // tile
    if shift is not None and shift not in (24, 16, 8, 0):
        raise ValueError("Invalid radix byte")

    symbolic_shift = shift is None
    shift = T.dynamic("shift") if symbolic_shift else shift

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Hist: T.Tensor((m, segments, 256), T.int32),
        Prefix: T.Tensor((m,), T.int32),
        Remaining: T.Tensor((m,), T.int32),
        Position: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(m, threads=128) as row:
            total = T.alloc_fragment((256,), T.int32)
            shared = T.alloc_shared((256,), T.int32)
            T.clear(total)
            for s in T.serial(T.ceildiv((Position[0] + row + 1) // 4, tile)):
                for b in T.Parallel(256):
                    total[b] += Hist[row, s, b]
            T.copy(total, shared)
            if T.get_thread_binding() == 0:
                remain = T.alloc_var(T.int32)
                prefix = T.alloc_var(T.int32)
                found = T.alloc_var(T.int32)
                remain = T.if_then_else(
                    shift == 24, T.min(512, (Position[0] + row + 1) // 4), Remaining[row]
                )
                prefix = T.if_then_else(shift == 24, 0, Prefix[row])
                found = 0
                for b in T.serial(256):
                    bucket = 255 - b
                    if found == 0:
                        if remain > shared[bucket]:
                            remain -= shared[bucket]
                        else:
                            prefix = prefix | (bucket << shift)
                            found = 1
                Prefix[row] = prefix
                Remaining[row] = remain

    return explicit_scalar(main, shift) if symbolic_shift else main


@orin_jit
def selection_counts(m: int, capacity: int, tile: int = 1024, dynamic_rows: bool = False):
    blocks = geometry(m, capacity)
    segments = (blocks + tile - 1) // tile
    stripes = min(segments, 2)

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Scores: T.Tensor((blocks, m), T.float32),
        Prefix: T.Tensor((m,), T.int32),
        Position: T.Tensor((1,), T.int32),
        Counts: T.Tensor((m, 2, segments), T.int32),
    ):
        with T.Kernel(m, stripes, threads=128) as (row, stripe):
            greater = T.alloc_fragment((tile,), T.int32)
            equal = T.alloc_fragment((tile,), T.int32)
            g = T.alloc_fragment((1,), T.int32)
            e = T.alloc_fragment((1,), T.int32)
            for turn in T.serial(
                T.ceildiv(T.max(0, T.ceildiv((Position[0] + row + 1) // 4, tile) - stripe), stripes)
            ):
                segment = stripe + turn * stripes
                for i in T.Parallel(tile):
                    greater[i] = 0
                    equal[i] = 0
                    block = segment * tile + i
                    if block < (Position[0] + row + 1) // 4:
                        key = T.reinterpret(T.int32, Scores[block, row])
                        greater[i] = T.cast(key > Prefix[row], T.int32)
                        equal[i] = T.cast(key == Prefix[row], T.int32)
                T.reduce_sum(greater, g, dim=0)
                T.reduce_sum(equal, e, dim=0)
                if T.get_thread_binding() == 0:
                    Counts[row, 0, segment] = g[0]
                    Counts[row, 1, segment] = e[0]

    return main


@orin_jit
def selection_offsets(m: int, capacity: int, tile: int = 1024, dynamic_rows: bool = False):
    blocks = geometry(m, capacity)
    segments = (blocks + tile - 1) // tile
    padded = 1 << (segments - 1).bit_length()

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Counts: T.Tensor((m, 2, segments), T.int32),
        Offsets: T.Tensor((m, 2, segments), T.int32),
        Greater: T.Tensor((m,), T.int32),
        Position: T.Tensor((1,), T.int32),
        Selected: T.Tensor((m, 2051), T.int32),
    ):
        with T.Kernel(m, threads=128) as row:
            g = T.alloc_fragment((padded,), T.int32)
            e = T.alloc_fragment((padded,), T.int32)
            for s in T.Parallel(padded):
                g[s] = 0
                e[s] = 0
                if s < segments and s * tile < (Position[0] + row + 1) // 4:
                    g[s] = Counts[row, 0, s]
                    e[s] = Counts[row, 1, s]
            T.cumsum(g, dim=0)
            T.cumsum(e, dim=0)
            for s in T.Parallel(segments):
                if s * tile < (Position[0] + row + 1) // 4:
                    Offsets[row, 0, s] = g[s] - Counts[row, 0, s]
                    Offsets[row, 1, s] = e[s] - Counts[row, 1, s]
            for s in T.Parallel(padded):
                if s == padded - 1:
                    Greater[row] = g[s]
            for i in T.Parallel(2051):
                Selected[row, i] = -1
                full = (Position[0] + row + 1) // 4
                tail = (Position[0] + row + 1) % 4
                if i >= T.min(full, 512) * 4 and i < T.min(full, 512) * 4 + tail:
                    Selected[row, i] = full * 4 + i - T.min(full, 512) * 4

    return main


@orin_jit
def selection_scatter(m: int, capacity: int, tile: int = 1024, dynamic_rows: bool = False):
    blocks = geometry(m, capacity)
    segments = (blocks + tile - 1) // tile
    stripes = min(segments, 2)

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Scores: T.Tensor((blocks, m), T.float32),
        Prefix: T.Tensor((m,), T.int32),
        Offsets: T.Tensor((m, 2, segments), T.int32),
        Greater: T.Tensor((m,), T.int32),
        Position: T.Tensor((1,), T.int32),
        Selected: T.Tensor((m, 2051), T.int32),
    ):
        with T.Kernel(m, stripes, threads=128) as (row, stripe):
            g = T.alloc_fragment((tile,), T.int32)
            e = T.alloc_fragment((tile,), T.int32)
            gp = T.alloc_fragment((tile,), T.int32)
            ep = T.alloc_fragment((tile,), T.int32)
            for turn in T.serial(
                T.ceildiv(T.max(0, T.ceildiv((Position[0] + row + 1) // 4, tile) - stripe), stripes)
            ):
                segment = stripe + turn * stripes
                for i in T.Parallel(tile):
                    g[i] = 0
                    e[i] = 0
                    block = segment * tile + i
                    if block < (Position[0] + row + 1) // 4:
                        key = T.reinterpret(T.int32, Scores[block, row])
                        g[i] = T.cast(key > Prefix[row], T.int32)
                        e[i] = T.cast(key == Prefix[row], T.int32)
                    gp[i] = g[i]
                    ep[i] = e[i]
                T.cumsum(gp, dim=0)
                T.cumsum(ep, dim=0)
                for i in T.Parallel(tile):
                    rank = T.alloc_var(T.int32)
                    rank = -1
                    if g[i] != 0:
                        rank = Offsets[row, 0, segment] + gp[i] - 1
                    elif e[i] != 0:
                        rank = Greater[row] + Offsets[row, 1, segment] + ep[i] - 1
                    if rank >= 0 and rank < T.min(512, (Position[0] + row + 1) // 4):
                        for offset in T.unroll(4):
                            Selected[row, rank * 4 + offset] = (segment * tile + i) * 4 + offset

    return main


@orin_jit
def sparse_attention(m: int, capacity: int, splits: int = 8, query_heads: int = 24):
    geometry(m, capacity)
    if splits not in (1, 2, 4, 8):
        raise ValueError("Invalid QSA splits")
    if type(query_heads) is not int or query_heads not in (16, 24):
        raise ValueError("Invalid QSA query head count")
    group_heads = query_heads // 2

    @T.prim_func
    def main(
        Query: T.Tensor((m, query_heads, 256), T.float16),
        K: T.Tensor((capacity, 2, 256), T.int8),
        V: T.Tensor((capacity, 2, 256), T.int8),
        KS: T.Tensor((capacity, 2, 4), T.float16),
        VS: T.Tensor((capacity, 2, 4), T.float16),
        Selected: T.Tensor((m, 2051), T.int32),
        Position: T.Tensor((1,), T.int32),
        Max: T.Tensor((m, query_heads, splits), T.float32),
        Den: T.Tensor((m, query_heads, splits), T.float32),
        Out: T.Tensor((m, query_heads, splits, 256), T.float32),
    ):
        with T.Kernel(m, query_heads, splits, threads=128) as (row, head, split):
            products = T.alloc_fragment((16, 256), T.float32)
            scores = T.alloc_fragment((16,), T.float32)
            probs = T.alloc_fragment((16,), T.float32)
            acc = T.alloc_fragment((256,), T.float32)
            update = T.alloc_fragment((256,), T.float32)
            max_ = T.alloc_fragment((1,), T.float32)
            den = T.alloc_fragment((1,), T.float32)
            tile_max = T.alloc_fragment((1,), T.float32)
            tile_sum = T.alloc_fragment((1,), T.float32)
            new_max = T.alloc_fragment((1,), T.float32)
            alpha = T.alloc_fragment((1,), T.float32)
            T.annotate_layout(
                {
                    products: tilelang.Fragment(
                        (16, 256),
                        forward_thread_fn=lambda i, d: (i % 4) * 32 + d % 32,
                        forward_index_fn=lambda i, d: (i // 4) * 8 + d // 32,
                    ),
                    scores: tilelang.Fragment(
                        (16,),
                        forward_thread_fn=lambda i, rep: (i % 4) * 32 + rep,
                        forward_index_fn=lambda i: i // 4,
                        replicate=32,
                    ),
                    probs: tilelang.Fragment(
                        (16,),
                        forward_thread_fn=lambda i, rep: (i % 4) * 32 + rep,
                        forward_index_fn=lambda i: i // 4,
                        replicate=32,
                    ),
                    update: tilelang.Fragment(
                        (256,),
                        forward_thread_fn=lambda d, rep: rep * 32 + d % 32,
                        forward_index_fn=lambda d: d // 32,
                        replicate=4,
                    ),
                    acc: tilelang.Fragment(
                        (256,),
                        forward_thread_fn=lambda d: d % 128,
                        forward_index_fn=lambda d: d // 128,
                    ),
                    max_: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                    den: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                    tile_max: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                    tile_sum: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                    new_max: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                    alpha: tilelang.Fragment(
                        (1,), forward_thread_fn=lambda j, rep: rep, replicate=128
                    ),
                }
            )
            T.clear(acc)
            max_[0] = -3.402823466e38
            den[0] = 0
            length = T.min((Position[0] + row + 1) // 4, 512) * 4 + (Position[0] + row + 1) % 4
            count = T.ceildiv(length, splits)
            start = split * count
            end = T.min(start + count, length)
            for tile in T.serial(T.ceildiv(T.max(0, end - start), 16)):
                for i, d in T.Parallel(16, 256):
                    slot = start + tile * 16 + i
                    products[i, d] = 0
                    if slot < end:
                        token = Selected[row, slot]
                        if token >= 0 and token <= Position[0] + row:
                            products[i, d] = T.cast(Query[row, head, d], T.float32) * (
                                T.cast(K[token, head // group_heads, d], T.float32)
                                * T.cast(KS[token, head // group_heads, d // 64], T.float32)
                            )
                T.reduce_sum(products, scores, dim=1)
                for i in T.Parallel(16):
                    slot = start + tile * 16 + i
                    scores[i] *= 0.0625
                    if slot >= end:
                        scores[i] = -3.402823466e38
                T.reduce_max(scores, tile_max, dim=0)
                new_max[0] = T.max(max_[0], tile_max[0])
                alpha[0] = T.exp(max_[0] - new_max[0])
                for i in T.Parallel(16):
                    probs[i] = 0
                    if start + tile * 16 + i < end:
                        probs[i] = T.exp(scores[i] - new_max[0])
                T.reduce_sum(probs, tile_sum, dim=0)
                for i, d in T.Parallel(16, 256):
                    slot = start + tile * 16 + i
                    products[i, d] = 0
                    if slot < end:
                        token = Selected[row, slot]
                        if token >= 0 and token <= Position[0] + row:
                            products[i, d] = probs[i] * (
                                T.cast(V[token, head // group_heads, d], T.float32)
                                * T.cast(VS[token, head // group_heads, d // 64], T.float32)
                            )
                T.reduce_sum(products, update, dim=0)
                for d in T.Parallel(256):
                    acc[d] = acc[d] * alpha[0] + update[d]
                den[0] = den[0] * alpha[0] + tile_sum[0]
                max_[0] = new_max[0]
            T.copy(acc, Out[row, head, split, :])
            if T.get_thread_binding() == 0:
                Max[row, head, split] = max_[0]
                Den[row, head, split] = den[0]

    return main


@orin_jit
def sparse_merge(
    m: int,
    splits: int = 8,
    dynamic_rows: bool = False,
    split_size: int | None = None,
    dense_limit: int = 0,
    skip_below_limit: int = 0,
    query_heads: int = 24,
):

    m = count = row_count(m, dynamic_rows)
    from tvm import tirx as tir

    position = tir.decl_buffer((1,), "int32", name="Position")
    if split_size is not None and (split_size != 256 or splits != 8):
        raise ValueError("Bounded merge requires eight fixed 256-token QSA partitions")
    if type(query_heads) is not int or query_heads <= 0 or query_heads % 2 != 0:
        raise ValueError("Invalid QSA query head count")

    @T.prim_func
    def main(
        Max: T.Tensor((m, query_heads, splits), T.float32),
        Den: T.Tensor((m, query_heads, splits), T.float32),
        Out: T.Tensor((m, query_heads, splits, 256), T.float32),
        Gate: T.Tensor((m, query_heads, 256), T.float16),
        Output: T.Tensor((m, query_heads, 256), T.float16),
    ):
        with T.Kernel(m, query_heads, threads=128) as (row, head):
            if skip_below_limit == 0 or position[0] + count > skip_below_limit:
                if row < count:
                    active = (
                        T.if_then_else(
                            position[0] + row < dense_limit,
                            1,
                            T.min(
                                splits, T.ceildiv(T.min(position[0] + row + 1, 2051), split_size)
                            ),
                        )
                        if split_size is not None and dense_limit > 0
                        else (
                            T.min(splits, T.ceildiv(T.min(position[0] + row + 1, 2051), split_size))
                            if split_size is not None
                            else splits
                        )
                    )
                    maximum = T.alloc_local((1,), T.float32)
                    den = T.alloc_local((1,), T.float32)
                    acc = T.alloc_fragment((256,), T.float32)
                    maximum[0] = -3.402823466e38
                    den[0] = 0
                    T.clear(acc)
                    for s in T.serial(active):
                        maximum[0] = T.max(maximum[0], Max[row, head, s])
                    for s in T.serial(active):
                        scale = T.exp(Max[row, head, s] - maximum[0])
                        den[0] += Den[row, head, s] * scale
                        for d in T.Parallel(256):
                            acc[d] += Out[row, head, s, d] * scale
                    for d in T.Parallel(256):
                        Output[row, head, d] = (
                            acc[d]
                            / T.max(den[0], 1e-30)
                            / (1 + T.exp(-T.cast(Gate[row, head, d], T.float32)))
                        )
                else:
                    for d in T.Parallel(256):
                        Output[row, head, d] = 0

    if split_size is not None:
        parameter = tir.Var("Position_handle", "handle")
        main = tir.PrimFunc(
            [*main.params, parameter],
            main.body,
            main.ret_type,
            {**main.buffer_map, parameter: position},
            main.attrs,
        )
    return main


@orin_jit
def kv_store(m: int, capacity: int, dynamic_rows: bool = False):
    """Group-64 symmetric INT8 K/V; quantize the exact prepared FP16 values."""
    geometry(m, capacity)

    m = row_count(m, dynamic_rows)

    @T.prim_func
    def main(
        Key: T.Tensor((m, 2, 256), T.float16),
        Value: T.Tensor((m, 2, 256), T.float16),
        Position: T.Tensor((1,), T.int32),
        K: T.Tensor((capacity, 2, 256), T.int8),
        V: T.Tensor((capacity, 2, 256), T.int8),
        KS: T.Tensor((capacity, 2, 4), T.float16),
        VS: T.Tensor((capacity, 2, 4), T.float16),
    ):
        with T.Kernel(m, 2, threads=128) as (row, head):
            ka = T.alloc_fragment((4, 64), T.float32)
            va = T.alloc_fragment((4, 64), T.float32)
            km = T.alloc_fragment((4,), T.float32)
            vm = T.alloc_fragment((4,), T.float32)
            ks = T.alloc_shared((4,), T.float16)
            vs = T.alloc_shared((4,), T.float16)
            for g, d in T.Parallel(4, 64):
                ka[g, d] = T.abs(T.cast(Key[row, head, g * 64 + d], T.float32))
                va[g, d] = T.abs(T.cast(Value[row, head, g * 64 + d], T.float32))
            T.reduce_max(ka, km, dim=1)
            T.reduce_max(va, vm, dim=1)
            for g in T.Parallel(4):
                ks[g] = T.max(km[g] / 127.0, 2**-24)
                vs[g] = T.max(vm[g] / 127.0, 2**-24)
            if Position[0] >= 0 and Position[0] + row < capacity:
                for g in T.Parallel(4):
                    KS[Position[0] + row, head, g] = ks[g]
                    VS[Position[0] + row, head, g] = vs[g]
                for d in T.Parallel(256):
                    kr = T.call_extern(
                        "float32",
                        "__fdiv_rn",
                        T.cast(Key[row, head, d], T.float32),
                        T.cast(ks[d // 64], T.float32),
                    )
                    vr = T.call_extern(
                        "float32",
                        "__fdiv_rn",
                        T.cast(Value[row, head, d], T.float32),
                        T.cast(vs[d // 64], T.float32),
                    )
                    K[Position[0] + row, head, d] = T.cast(
                        T.max(-127.0, T.min(127.0, T.round(kr))), T.int8
                    )
                    V[Position[0] + row, head, d] = T.cast(
                        T.max(-127.0, T.min(127.0, T.round(vr))), T.int8
                    )

    return main


_ATTN_QK_INV_FREQS = ", ".join(f"{1e7 ** (-2.0 * p / 64.0):.9e}f" for p in range(32))
_ATTN_QK_WARP_SOURCE = (
    r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_attn_qk_norm_warp(
    const int* __restrict__ Coords,
    void* __restrict__ Gate_v,
    void* __restrict__ KCache_v,
    const float* __restrict__ KWeight,
    const void* __restrict__ Key_v,
    const int* __restrict__ Position,
    const void* __restrict__ QGate_v,
    const float* __restrict__ QWeight,
    void* __restrict__ Query_v,
    void* __restrict__ VCache_v,
    const void* __restrict__ Value_v,
    int row, int head_pair, int capacity, int query_heads
) {
    static constexpr float kInvFreq[32] = { """
    + _ATTN_QK_INV_FREQS
    + r""" };
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = head_pair * 2 + warp;
    const int d0 = lane * 8;
    const int pos0 = Position[0];
    const int pos = pos0 + row;
    const size_t q_stride = static_cast<size_t>(query_heads) * 256;
    const size_t qg_stride = q_stride * 2;

    uint4 xv;
    const float* wp;
    if (head < query_heads) {
        const __half* qgp = static_cast<const __half*>(QGate_v) + static_cast<size_t>(row) * qg_stride + head * 512;
        xv = *reinterpret_cast<const uint4*>(qgp + d0);
        uint4 gv = *reinterpret_cast<const uint4*>(qgp + 256 + d0);
        *reinterpret_cast<uint4*>(static_cast<__half*>(Gate_v) + static_cast<size_t>(row) * q_stride + head * 256 + d0) = gv;
        wp = QWeight + d0;
    } else {
        const int kh = head - query_heads;
        xv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(Key_v) + static_cast<size_t>(row) * 512 + kh * 256 + d0);
        if (pos0 >= 0 && pos < capacity) {
            uint4 vv = *reinterpret_cast<const uint4*>(static_cast<const __half*>(Value_v) + static_cast<size_t>(row) * 512 + kh * 256 + d0);
            *reinterpret_cast<uint4*>(static_cast<__half*>(VCache_v) + static_cast<size_t>(row) * 512 + kh * 256 + d0) = vv;
        }
        wp = KWeight + d0;
    }

    const __half* xh = reinterpret_cast<const __half*>(&xv);
    float x[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = __half2float(xh[i]);
        sq = fmaf(x[i], x[i], sq);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    float inv = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);

    float4 w0 = *reinterpret_cast<const float4*>(wp);
    float4 w1 = *reinterpret_cast<const float4*>(wp + 4);
    float n[8] = {
        x[0] * inv * w0.x, x[1] * inv * w0.y, x[2] * inv * w0.z, x[3] * inv * w0.w,
        x[4] * inv * w1.x, x[5] * inv * w1.y, x[6] * inv * w1.z, x[7] * inv * w1.w
    };

    // All 32 lanes compute one (sin, cos) pair in parallel (1 sincosf/warp
    // instead of 8 sequential calls on lanes 0..7) and broadcast via shfl.sync.
    float lane_s = 0.0f, lane_c = 1.0f;
    {
        bool in_bounds = (pos >= 0 && pos < capacity);
        int axis = ((lane % 3) == 1) ? 1 : (((lane % 3) == 2 && lane < 30) ? 2 : 0);
        int coord = in_bounds ? Coords[static_cast<size_t>(pos) * 3 + axis] : 0;
        sincosf(static_cast<float>(coord) * kInvFreq[lane], &lane_s, &lane_c);
    }
    const int base_pair = (lane & 3) * 8;
    const bool hi_half = (lane >= 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s = __shfl_sync(0xffffffffu, lane_s, base_pair + i);
        float c = __shfl_sync(0xffffffffu, lane_c, base_pair + i);
        float partner = __shfl_xor_sync(0xffffffffu, n[i], 4);
        if (lane < 8) {
            n[i] = hi_half ? (partner * s + n[i] * c) : (n[i] * c - partner * s);
        }
    }

    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    #pragma unroll
    for (int i = 0; i < 8; ++i) oh[i] = __float2half_rn(n[i]);

    if (head < query_heads) {
        *reinterpret_cast<uint4*>(static_cast<__half*>(Query_v) + static_cast<size_t>(row) * q_stride + head * 256 + d0) = ov;
    } else if (pos0 >= 0 && pos < capacity) {
        *reinterpret_cast<uint4*>(static_cast<__half*>(KCache_v) + static_cast<size_t>(row) * 512 + (head - query_heads) * 256 + d0) = ov;
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def attn_qk_norm_warp_fast(
    M: int, capacity: int = 262144, dynamic_rows: bool = True, query_heads: int = 24
):
    """1-warp/head uint4 warp-shuffle QK RMSNorm + MRoPE + Gate/Value copy (zero SMEM/sync)."""
    if (
        type(M) is not int
        or M <= 0
        or type(capacity) is not int
        or capacity <= 0
        or type(query_heads) is not int
        or query_heads <= 0
        or query_heads % 2 != 0
    ):
        raise ValueError("Invalid QK norm warp geometry")
    m = row_count(M, dynamic_rows)
    q_dim = query_heads * 256
    qg_dim = q_dim * 2
    head_pairs = (query_heads + 2) // 2

    @T.prim_func
    def attn_qk_norm_warp(
        Coordinates: T.Tensor((capacity, 3), T.int32),
        Gate: T.Tensor((m, q_dim), T.float16),
        KCache: T.Tensor((m, 512), T.float16),
        KWeight: T.Tensor((256,), T.float32),
        Key: T.Tensor((m, 512), T.float16),
        Position: T.Tensor((1,), T.int32),
        QGate: T.Tensor((m, qg_dim), T.float16),
        QWeight: T.Tensor((256,), T.float32),
        Query: T.Tensor((m, q_dim), T.float16),
        VCache: T.Tensor((m, 512), T.float16),
        Value: T.Tensor((m, 512), T.float16),
    ):
        with T.Kernel(m, head_pairs, threads=64) as (row, hp):
            T.import_source(_ATTN_QK_WARP_SOURCE)
            T.call_extern(
                "void",
                "orinfer_attn_qk_norm_warp",
                T.access_ptr(Coordinates[0, 0], "r", capacity * 3),
                T.access_ptr(Gate[0, 0], "w", m * q_dim),
                T.access_ptr(KCache[0, 0], "w", m * 512),
                T.access_ptr(KWeight[0], "r", 256),
                T.access_ptr(Key[0, 0], "r", m * 512),
                T.access_ptr(Position[0], "r", 1),
                T.access_ptr(QGate[0, 0], "r", m * qg_dim),
                T.access_ptr(QWeight[0], "r", 256),
                T.access_ptr(Query[0, 0], "w", m * q_dim),
                T.access_ptr(VCache[0, 0], "w", m * 512),
                T.access_ptr(Value[0, 0], "r", m * 512),
                row,
                hp,
                capacity,
                query_heads,
            )

    return attn_qk_norm_warp
