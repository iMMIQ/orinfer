"""Stream causal INT8 index scores into exact local TopK with bounded scratch."""

import tilelang.language as T


@T.macro
def _select_chunk_hoisted(
    x,
    pairs,
    pair_lanes,
    gather_offsets,
    selected_indices,
    selected_values,
    selected_mask,
    valid,
    start,
    selected,
    block,
    tmp,
):
    """Exact local TopK reusing precomputed gather offsets (caller masks x[valid:])."""
    if valid <= 512:
        T.tile.topk(pairs, x, selected, 512, tmp=tmp)
    elif valid <= 1024:
        T.tile.topk(pairs, x, selected, 1024, tmp=tmp)
    elif valid <= 2048:
        T.tile.topk(pairs, x, selected, 2048, tmp=tmp)
    else:
        T.tile.topk(pairs, x, selected, block, tmp=tmp)
    T.tile.gather_mask(selected_indices, pairs, "P1010")
    T.tile.gather_mask(selected_values, pairs, "P0101")
    T.tile.add(selected_indices, selected_indices, T.cast(start, "float32"))
    T.tile.compare(selected_mask, selected_values, -T.infinity("float32"), "GT")
    T.tile.select(
        selected_indices, selected_mask, selected_indices, -1.0, "VSEL_TENSOR_SCALAR_MODE"
    )
    T.copy(selected_values, pair_lanes[:selected])
    T.copy(selected_indices, pair_lanes[selected:])
    T.tile.gather(pairs, pair_lanes, gather_offsets, 0)


def _causal_topk_lanes64_fast(
    rows,
    length,
    tile_rows,
    tile_s,
    chunk_size,
    query_group,
    emit_block_scores=False,
    candidate_block_size=8,
):
    """Explicit-sync, ping-pong raw/staging/TopK causal TopK for tile_rows=8, query_group=4, block=4096."""
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    result_stride = 2 * selected + (block // candidate_block_size if emit_block_scores else 0)
    chunks, lanes = (length + block - 1) // block, tile_s // 2
    vector_rows = query_group
    stage_tiles = 4
    stage_width = stage_tiles * tile_s
    factor = dimension**-0.5 * heads**-0.5

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        query_scale: T.Tensor((rows, heads), "float16"),
        keys: T.Tensor((length, dimension), "int8"),
        key_scale: T.Tensor((length,), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        indices: T.Tensor((rows, 1), "int32"),
        candidates: T.Tensor((rows, chunks, result_stride), "float32"),
        cube_workspace: T.Tensor((slots, tile_rows * heads, tile_s), "int32"),
        score_workspace: T.Tensor((slots, tile_rows, block), "float32"),
    ):
        with T.Kernel(slots, is_npu=True) as (cid, vid):
            work_slots = 20
            T.reads(
                query[:, :],
                query_scale[:, :],
                keys[:, :],
                key_scale[:],
                weights[:, :],
                indices[:, :],
                cube_workspace[:, :, :],
                score_workspace[:, :, :],
            )
            T.writes(candidates[:, :, :], cube_workspace[:, :, :], score_workspace[:, :, :])
            if cid < work_slots:
                live_chunks = T.max(
                    1, T.ceildiv(T.min(length, T.max(0, indices[rows - 1, 0])), block)
                )
                row_groups = T.ceildiv(rows, tile_rows)
                total_iters = T.ceildiv(row_groups * live_chunks - cid, work_slots)
                with T.Scope("C"):
                    a = T.alloc_L1((tile_rows * heads, dimension), "int8")
                    b = T.alloc_L1((tile_s, dimension), "int8")
                    c = T.alloc_L0C((tile_rows * heads, tile_s), "int32")
                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        chunk = logical // row_groups
                        first = (logical % row_groups) * tile_rows
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        valid_keys = T.min(
                            block,
                            T.max(0, T.min(length, indices[first + valid_rows - 1, 0]) - start),
                        )
                        if valid_keys > 0:
                            T.copy(
                                query[first * heads : (first + valid_rows) * heads, :],
                                a[: valid_rows * heads, :],
                            )
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        for tile in T.serial(n_tiles):
                            column = start + tile * tile_s
                            valid = T.min(tile_s, length - column)
                            T.copy(keys[column : column + valid, :], b[:valid, :])
                            T.set_flag("MTE2", "MTE1", 0)
                            T.wait_flag("MTE2", "MTE1", 0)
                            T.gemm_v0(a, b, c, transpose_B=True, init=True)
                            T.set_flag("MTE1", "MTE2", 1)
                            T.wait_flag("MTE1", "MTE2", 1)
                            T.set_flag("M", "FIX", 0)
                            T.wait_flag("M", "FIX", 0)
                            if tile >= 2:
                                if tile % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            if tile % 2 == 0:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2 + 1, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 2)
                            T.set_flag("FIX", "M", 1)
                            T.wait_flag("FIX", "M", 1)
                        if n_tiles >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif n_tiles == 1:
                            T.wait_cross_flag(1)
                with T.Scope("V"):
                    phase = T.alloc_ub((4 * block,), "int32")
                    raw_pp = _contiguous_view(phase, (2, vector_rows * heads, lanes))
                    raw_1row = _contiguous_view(phase, (heads, lanes))
                    dots = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    dots_h = _contiguous_view(dots, (heads, vector_rows * lanes))
                    dots_1row = _contiguous_view(dots, (heads, lanes))
                    x0 = _contiguous_view(dots, (block,))
                    qs_exp = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    qs_exp_1row = _contiguous_view(qs_exp, (heads, lanes))
                    positions = _contiguous_view(qs_exp, (block,))
                    scores_stage = T.alloc_ub((2, vector_rows, stage_width), "float32")
                    qs_half = T.alloc_ub((vector_rows, heads), "float16")
                    qs_half_1d = _contiguous_view(qs_half, (vector_rows * heads, 1))
                    qs = T.alloc_ub((vector_rows * heads, 1), "float32")
                    w_bf = T.alloc_ub((vector_rows, heads), "bfloat16")
                    w_bf_1d = _contiguous_view(w_bf, (vector_rows * heads, 1))
                    w_half = T.alloc_ub((vector_rows * heads, 1), "float16")
                    w = T.alloc_ub((vector_rows * heads, 1), "float32")
                    ks_half = T.alloc_ub((tile_s,), "float16")
                    ks = T.alloc_ub((tile_s,), "float32")
                    total = T.alloc_ub((vector_rows, lanes), "float32")
                    total_h = _contiguous_view(total, (1, vector_rows * lanes))
                    total_1row = _contiguous_view(total, (1, lanes))
                    row_ends = T.alloc_ub((vector_rows,), "int32")
                    mask = T.alloc_ub((block // 8,), "uint8")
                    pairs0 = T.alloc_ub((2 * selected,), "float32")
                    pairs1 = T.alloc_ub((2 * selected,), "float32")
                    empty_pairs = T.alloc_ub((2 * selected,), "float32")
                    pair_lanes = T.alloc_ub((2 * selected,), "float32")
                    gather_offsets = T.alloc_ub((2 * selected,), "uint32")
                    selected_indices = T.alloc_ub((selected,), "float32")
                    selected_values = T.alloc_ub((selected,), "float32")
                    selected_mask = T.alloc_ub((256,), "uint8")
                    block_maxima = T.alloc_ub(
                        (block // candidate_block_size if emit_block_scores else 1,), "float32"
                    )
                    block_view = _contiguous_view(
                        x0, (block // candidate_block_size, candidate_block_size)
                    )

                    halves = _contiguous_view(dots, (2 * selected,))
                    floor_int = _contiguous_view(phase, (2 * selected,))
                    floor_float = _contiguous_view(qs_exp, (2 * selected,))
                    T.tile.createvecindex(pair_lanes, T.float32(0.0))
                    T.pipe_barrier("V")
                    T.tile.mul(halves, pair_lanes, 0.5)
                    T.pipe_barrier("V")
                    T.tile.cast(floor_int, halves, "CAST_FLOOR", 2 * selected)
                    T.pipe_barrier("V")
                    T.tile.cast(floor_float, floor_int, "CAST_NONE", 2 * selected)
                    T.pipe_barrier("V")
                    T.tile.mul(halves, floor_float, 2.0)
                    T.pipe_barrier("V")
                    T.tile.sub(halves, pair_lanes, halves)
                    T.pipe_barrier("V")
                    T.tile.mul(halves, halves, float(selected))
                    T.pipe_barrier("V")
                    T.tile.add(halves, halves, floor_float)
                    T.pipe_barrier("V")
                    T.tile.mul(halves, halves, 4.0)
                    T.pipe_barrier("V")
                    T.tile.cast(floor_int, halves, "CAST_RINT", 2 * selected)
                    T.pipe_barrier("V")
                    gather_tmp = T.alloc_ub((2 * selected,), "uint32")
                    T.reinterpretcast(gather_tmp, floor_int, "uint32_t")
                    T.copy(gather_tmp, gather_offsets)
                    T.tile.fill(pair_lanes[:selected], -T.infinity("float32"))
                    T.tile.fill(pair_lanes[selected:], -1.0)
                    T.pipe_barrier("V")
                    T.tile.gather(empty_pairs, pair_lanes, gather_offsets, 0)
                    T.set_flag("V", "MTE3", 0)
                    T.wait_flag("V", "MTE3", 0)

                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        row = flat // T.max(1, chunks - live_chunks)
                        ch = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(empty_pairs, candidates[row, ch, : 2 * selected])

                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        chunk = logical // row_groups
                        first = (logical % row_groups) * tile_rows
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        valid_keys = T.min(
                            block,
                            T.max(0, T.min(length, indices[first + valid_rows - 1, 0]) - start),
                        )
                        my_base = first + vid * vector_rows
                        my_rows = T.max(0, T.min(vector_rows, rows - my_base))
                        for r_i in T.serial(my_rows):
                            row_ends[r_i] = T.min(length, indices[my_base + r_i, 0])

                        if valid_keys > 0 and my_rows > 0:
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)
                            T.copy(
                                query_scale[my_base : my_base + my_rows, :], qs_half[:my_rows, :]
                            )
                            T.copy(weights[my_base : my_base + my_rows, :], w_bf[:my_rows, :])
                            T.set_flag("MTE2", "V", 0)
                            T.wait_flag("MTE2", "V", 0)
                            T.tile.cast(qs, qs_half_1d, "CAST_NONE", vector_rows * heads)
                            T.tile.cast(w, w_bf_1d, "CAST_NONE", vector_rows * heads)
                            T.pipe_barrier("V")
                            T.tile.mul(w, w, factor)
                            T.pipe_barrier("V")
                            T.tile.cast(w_half, w, "CAST_RINT", vector_rows * heads)
                            T.pipe_barrier("V")
                            T.tile.cast(w, w_half, "CAST_NONE", vector_rows * heads)
                            T.pipe_barrier("V")
                            T.tile.mul(qs, qs, w)
                            T.pipe_barrier("V")
                            if my_rows == vector_rows:
                                T.tile.broadcast(qs_exp, qs, tmp=phase)
                                T.pipe_barrier("V")

                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        row0 = vid * vector_rows * heads
                        for tile in T.serial(n_tiles):
                            tile_col = start + tile * tile_s
                            blk = tile // stage_tiles
                            in_blk = tile % stage_tiles
                            sbuf = blk % 2
                            if tile % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            if my_rows == vector_rows:
                                live_tile = T.min(tile_s, T.max(0, valid_keys - tile * tile_s))
                                T.tile.fill(ks_half, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                                if live_tile > 0:
                                    T.copy(
                                        key_scale[tile_col : tile_col + live_tile],
                                        ks_half[:live_tile],
                                    )
                                if tile % 2 == 0:
                                    T.copy(
                                        cube_workspace[cid * 2, row0 : row0 + 128, 0:64],
                                        raw_pp[0, :, :],
                                    )
                                else:
                                    T.copy(
                                        cube_workspace[cid * 2 + 1, row0 : row0 + 128, 0:64],
                                        raw_pp[0, :, :],
                                    )
                                T.set_flag("MTE2", "V", 0)
                                if tile % 2 == 0:
                                    T.copy(
                                        cube_workspace[cid * 2, row0 : row0 + 128, 64:128],
                                        raw_pp[1, :, :],
                                    )
                                else:
                                    T.copy(
                                        cube_workspace[cid * 2 + 1, row0 : row0 + 128, 64:128],
                                        raw_pp[1, :, :],
                                    )
                                T.set_flag("MTE2", "V", 1)
                                if tile % 2 == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)

                                if in_blk == 0 and blk >= 2:
                                    if sbuf == 0:
                                        T.wait_flag("MTE3", "V", 4)
                                    else:
                                        T.wait_flag("MTE3", "V", 5)

                                for half in T.unroll(2):
                                    T.wait_flag("MTE2", "V", half)
                                    T.pipe_barrier("V")
                                    if half == 0:
                                        T.tile.cast(ks, ks_half, "CAST_NONE", tile_s)
                                    T.tile.cast(
                                        dots,
                                        raw_pp[half, :, :],
                                        "CAST_RINT",
                                        vector_rows * heads * lanes,
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.max(dots, dots, 0.0)
                                    T.pipe_barrier("V")
                                    T.tile.mul(dots, dots, qs_exp)
                                    T.pipe_barrier("V")
                                    T.tile.add(dots_h[0:16, :], dots_h[0:16, :], dots_h[16:32, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(dots_h[0:8, :], dots_h[0:8, :], dots_h[8:16, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(dots_h[0:4, :], dots_h[0:4, :], dots_h[4:8, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(dots_h[0:2, :], dots_h[0:2, :], dots_h[2:4, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(total_h[0, :], dots_h[0, :], dots_h[1, :])
                                    T.pipe_barrier("V")
                                    st_off = in_blk * tile_s + half * lanes
                                    for r_i in T.unroll(vector_rows):
                                        T.tile.mul(
                                            scores_stage[sbuf, r_i, st_off : st_off + lanes],
                                            total[r_i, :],
                                            ks[half * lanes : (half + 1) * lanes],
                                        )
                                if in_blk == stage_tiles - 1 or tile == n_tiles - 1:
                                    if sbuf == 0:
                                        T.set_flag("V", "MTE3", 4)
                                        T.wait_flag("V", "MTE3", 4)
                                    else:
                                        T.set_flag("V", "MTE3", 5)
                                        T.wait_flag("V", "MTE3", 5)
                                    for r_i in T.serial(vector_rows):
                                        T.copy(
                                            scores_stage[sbuf, r_i, :],
                                            score_workspace[
                                                cid,
                                                vid * vector_rows + r_i,
                                                blk * stage_width : (blk + 1) * stage_width,
                                            ],
                                        )
                                    if (blk + 2) * stage_tiles < n_tiles:
                                        if sbuf == 0:
                                            T.set_flag("MTE3", "V", 4)
                                        else:
                                            T.set_flag("MTE3", "V", 5)
                            elif my_rows > 0:
                                live_tile = T.min(tile_s, T.max(0, valid_keys - tile * tile_s))
                                T.tile.fill(ks_half, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                                if live_tile > 0:
                                    T.copy(
                                        key_scale[tile_col : tile_col + live_tile],
                                        ks_half[:live_tile],
                                    )
                                T.set_flag("MTE2", "V", 1)
                                T.wait_flag("MTE2", "V", 1)
                                T.tile.cast(ks, ks_half, "CAST_NONE", tile_s)
                                T.pipe_barrier("V")
                                for r_i in T.serial(my_rows):
                                    T.tile.broadcast(
                                        qs_exp_1row,
                                        qs[r_i * heads : (r_i + 1) * heads, :],
                                        tmp=phase,
                                    )
                                    T.pipe_barrier("V")
                                    for half in T.unroll(2):
                                        T.set_flag("V", "MTE2", 0)
                                        T.wait_flag("V", "MTE2", 0)
                                        if tile % 2 == 0:
                                            T.copy(
                                                cube_workspace[
                                                    cid * 2,
                                                    row0 + r_i * heads : row0 + (r_i + 1) * heads,
                                                    half * lanes : (half + 1) * lanes,
                                                ],
                                                raw_1row,
                                            )
                                        else:
                                            T.copy(
                                                cube_workspace[
                                                    cid * 2 + 1,
                                                    row0 + r_i * heads : row0 + (r_i + 1) * heads,
                                                    half * lanes : (half + 1) * lanes,
                                                ],
                                                raw_1row,
                                            )
                                        T.set_flag("MTE2", "V", 0)
                                        T.wait_flag("MTE2", "V", 0)
                                        T.tile.cast(dots_1row, raw_1row, "CAST_RINT", heads * lanes)
                                        T.pipe_barrier("V")
                                        T.tile.max(dots_1row, dots_1row, 0.0)
                                        T.pipe_barrier("V")
                                        T.tile.mul(dots_1row, dots_1row, qs_exp_1row)
                                        T.pipe_barrier("V")
                                        T.tile.add(
                                            dots_1row[0:16, :],
                                            dots_1row[0:16, :],
                                            dots_1row[16:32, :],
                                        )
                                        T.pipe_barrier("V")
                                        T.tile.add(
                                            dots_1row[0:8, :],
                                            dots_1row[0:8, :],
                                            dots_1row[8:16, :],
                                        )
                                        T.pipe_barrier("V")
                                        T.tile.add(
                                            dots_1row[0:4, :],
                                            dots_1row[0:4, :],
                                            dots_1row[4:8, :],
                                        )
                                        T.pipe_barrier("V")
                                        T.tile.add(
                                            dots_1row[0:2, :],
                                            dots_1row[0:2, :],
                                            dots_1row[2:4, :],
                                        )
                                        T.pipe_barrier("V")
                                        T.tile.add(
                                            total_1row[0, :], dots_1row[0, :], dots_1row[1, :]
                                        )
                                        T.pipe_barrier("V")
                                        T.tile.mul(
                                            total_1row[0, :],
                                            total_1row[0, :],
                                            ks[half * lanes : (half + 1) * lanes],
                                        )
                                        T.set_flag("V", "MTE3", 4)
                                        T.wait_flag("V", "MTE3", 4)
                                        T.copy(
                                            total_1row[0, :],
                                            score_workspace[
                                                cid,
                                                vid * vector_rows + r_i,
                                                tile * tile_s + half * lanes : tile * tile_s
                                                + (half + 1) * lanes,
                                            ],
                                        )
                                        T.set_flag("MTE3", "V", 4)
                                        T.wait_flag("MTE3", "V", 4)
                                if tile % 2 == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)
                            else:
                                if tile % 2 == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)

                        if n_tiles > 0:
                            T.pipe_barrier("ALL")
                        if valid_keys > 0 and my_rows > 0 and row_ends[0] - start < block:
                            T.tile.createvecindex(positions, T.float32(0.0))
                            T.pipe_barrier("V")

                        for r_i in T.serial(my_rows):
                            row = my_base + r_i
                            valid = T.min(block, T.max(0, row_ends[r_i] - start))
                            pbuf = r_i % 2
                            if valid > 0:
                                T.set_flag("V", "MTE2", 6)
                                T.wait_flag("V", "MTE2", 6)
                                T.copy(score_workspace[cid, vid * vector_rows + r_i, :], x0)
                                T.set_flag("MTE2", "V", 6)
                                T.wait_flag("MTE2", "V", 6)
                                if valid < block:
                                    T.tile.compare(mask, positions, T.cast(valid, "float32"), "LT")
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        x0,
                                        mask,
                                        x0,
                                        -T.infinity("float32"),
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.pipe_barrier("V")
                                if emit_block_scores:
                                    T.reduce_max(block_view, block_maxima, dim=1)
                                    T.set_flag("V", "MTE3", 7)
                                    T.wait_flag("V", "MTE3", 7)
                                    T.copy(block_maxima, candidates[row, chunk, 2 * selected :])
                                    T.set_flag("MTE3", "V", 7)
                                    T.wait_flag("MTE3", "V", 7)
                                if r_i >= 2:
                                    if pbuf == 0:
                                        T.wait_flag("MTE3", "V", 2)
                                    else:
                                        T.wait_flag("MTE3", "V", 3)
                                if pbuf == 0:
                                    if valid <= 512:
                                        T.tile.topk(pairs0, x0, selected, 512, tmp=phase)
                                    elif valid <= 1024:
                                        T.tile.topk(pairs0, x0, selected, 1024, tmp=phase)
                                    elif valid <= 2048:
                                        T.tile.topk(pairs0, x0, selected, 2048, tmp=phase)
                                    else:
                                        T.tile.topk(pairs0, x0, selected, block, tmp=phase)
                                    T.pipe_barrier("V")
                                    T.tile.gather_mask(selected_indices, pairs0, "P1010")
                                    T.tile.gather_mask(selected_values, pairs0, "P0101")
                                else:
                                    if valid <= 512:
                                        T.tile.topk(pairs1, x0, selected, 512, tmp=phase)
                                    elif valid <= 1024:
                                        T.tile.topk(pairs1, x0, selected, 1024, tmp=phase)
                                    elif valid <= 2048:
                                        T.tile.topk(pairs1, x0, selected, 2048, tmp=phase)
                                    else:
                                        T.tile.topk(pairs1, x0, selected, block, tmp=phase)
                                    T.pipe_barrier("V")
                                    T.tile.gather_mask(selected_indices, pairs1, "P1010")
                                    T.tile.gather_mask(selected_values, pairs1, "P0101")
                                T.pipe_barrier("V")
                                T.tile.add(
                                    selected_indices,
                                    selected_indices,
                                    T.cast(start, "float32"),
                                )
                                if valid < selected:
                                    T.tile.compare(
                                        selected_mask,
                                        selected_values,
                                        -T.infinity("float32"),
                                        "GT",
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        selected_indices,
                                        selected_mask,
                                        selected_indices,
                                        -1.0,
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                T.pipe_barrier("V")
                                T.copy(selected_values, pair_lanes[:selected])
                                T.copy(selected_indices, pair_lanes[selected:])
                                T.pipe_barrier("V")
                                if pbuf == 0:
                                    T.tile.gather(pairs0, pair_lanes, gather_offsets, 0)
                                    T.set_flag("V", "MTE3", 2)
                                    T.wait_flag("V", "MTE3", 2)
                                    T.copy(pairs0, candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 2)
                                else:
                                    T.tile.gather(pairs1, pair_lanes, gather_offsets, 0)
                                    T.set_flag("V", "MTE3", 3)
                                    T.wait_flag("V", "MTE3", 3)
                                    T.copy(pairs1, candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 3)
                            else:
                                if r_i >= 2:
                                    if pbuf == 0:
                                        T.wait_flag("MTE3", "V", 2)
                                    else:
                                        T.wait_flag("MTE3", "V", 3)
                                T.copy(empty_pairs, candidates[row, chunk, : 2 * selected])
                                if r_i + 2 < my_rows:
                                    if pbuf == 0:
                                        T.set_flag("MTE3", "V", 2)
                                    else:
                                        T.set_flag("MTE3", "V", 3)
                                if emit_block_scores:
                                    T.tile.fill(block_maxima, -T.infinity("float32"))
                                    T.set_flag("V", "MTE3", 7)
                                    T.wait_flag("V", "MTE3", 7)
                                    T.copy(block_maxima, candidates[row, chunk, 2 * selected :])
                                    T.set_flag("MTE3", "V", 7)
                                    T.wait_flag("MTE3", "V", 7)
                        if my_rows > 0:
                            T.pipe_barrier("ALL")

    return (
        main.with_attr("orinfer.coupled_resources", True)
        .with_attr("orinfer.explicit_cross_sync", True)
        .with_attr("orinfer.explicit_sync", True)
        .with_attr(
            "orinfer.component_sources",
            [
                "kernels/ascend/indexer_cube.py",
                "kernels/ascend/topk.py",
                "kernels/ascend/candidate.py",
                "kernels/ascend/kv_int8.py",
            ],
        )
    )


def _causal_topk_grouped_fast(
    rows,
    length,
    tile_rows,
    tile_s,
    chunk_size,
    query_group,
    emit_block_scores=False,
    candidate_block_size=8,
):
    """Key-stationary, Cube/TopK-decoupled, reduce_sum-accelerated causal TopK."""
    if tile_rows == 8 and query_group == 4 and tile_s == 128 and chunk_size == 4096:
        return _causal_topk_lanes64_fast(
            rows,
            length,
            tile_rows,
            tile_s,
            chunk_size,
            query_group,
            emit_block_scores=emit_block_scores,
            candidate_block_size=candidate_block_size,
        )
    from kernels.ascend.indexer_cube import weighted_head_sum
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    result_stride = 2 * selected + (block // candidate_block_size if emit_block_scores else 0)
    chunks, lanes = (length + block - 1) // block, tile_s // 2
    vector_rows = query_group
    phase_elements = max(4 * block, 2 * vector_rows * heads * lanes)
    factor = dimension**-0.5 * heads**-0.5

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        query_scale: T.Tensor((rows, heads), "float16"),
        keys: T.Tensor((length, dimension), "int8"),
        key_scale: T.Tensor((length,), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        indices: T.Tensor((rows, 1), "int32"),
        candidates: T.Tensor((rows, chunks, result_stride), "float32"),
        cube_workspace: T.Tensor((slots, tile_rows * heads, tile_s), "int32"),
        score_workspace: T.Tensor((slots, tile_rows, block), "float32"),
    ):
        with T.Kernel(slots, is_npu=True) as (cid, vid):
            work_slots = 20
            T.reads(
                query[:, :],
                query_scale[:, :],
                keys[:, :],
                key_scale[:],
                weights[:, :],
                indices[:, :],
                cube_workspace[:, :, :],
                score_workspace[:, :, :],
            )
            T.writes(candidates[:, :, :], cube_workspace[:, :, :], score_workspace[:, :, :])
            if cid < work_slots:
                live_chunks = T.max(
                    1, T.ceildiv(T.min(length, T.max(0, indices[rows - 1, 0])), block)
                )
                row_groups = T.ceildiv(rows, tile_rows)
                total_iters = T.ceildiv(row_groups * live_chunks - cid, work_slots)
                with T.Scope("C"):
                    a = T.alloc_L1((tile_rows * heads, dimension), "int8")
                    b = T.alloc_L1((tile_s, dimension), "int8")
                    c = T.alloc_L0C((tile_rows * heads, tile_s), "int32")
                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        chunk = logical // row_groups
                        first = (logical % row_groups) * tile_rows
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        valid_keys = T.min(
                            block,
                            T.max(0, T.min(length, indices[first + valid_rows - 1, 0]) - start),
                        )
                        if valid_keys > 0:
                            T.copy(
                                query[first * heads : (first + valid_rows) * heads, :],
                                a[: valid_rows * heads, :],
                            )
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        for tile in T.serial(n_tiles):
                            column = start + tile * tile_s
                            valid = T.min(tile_s, length - column)
                            T.copy(keys[column : column + valid, :], b[:valid, :])
                            T.gemm_v0(a, b, c, transpose_B=True, init=True)
                            if tile >= 2:
                                if tile % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            if tile % 2 == 0:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2 + 1, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 2)
                        if n_tiles >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif n_tiles == 1:
                            T.wait_cross_flag(1)
                        # 1-iteration lagged handshake overlaps Cube's next chunk with Vector TopK.
                        if iteration >= 1:
                            T.wait_cross_flag(5)
                        T.set_cross_flag("FIX", 4)
                    if total_iters >= 1:
                        T.wait_cross_flag(5)
                with T.Scope("V"):
                    phase = T.alloc_ub((phase_elements,), "int32")
                    raw = _contiguous_view(phase, (vector_rows * heads, lanes))
                    dots = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    dots_h = _contiguous_view(dots, (heads, vector_rows * lanes))
                    expanded = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    qs_half = T.alloc_ub((tile_rows * heads, 1), "float16")
                    qs = T.alloc_ub((tile_rows * heads, 1), "float32")
                    ks_half = T.alloc_ub((lanes,), "float16")
                    ks = T.alloc_ub((1, lanes), "float32")
                    ks_exp = T.alloc_ub((vector_rows, lanes), "float32")
                    w_bf = T.alloc_ub((tile_rows * heads, 1), "bfloat16")
                    w_half = T.alloc_ub((tile_rows * heads, 1), "float16")
                    w = T.alloc_ub((tile_rows * heads, 1), "float32")
                    partial = T.alloc_ub((vector_rows, lanes), "float32")
                    total = T.alloc_ub((vector_rows, lanes), "float32")
                    total_h = _contiguous_view(total, (1, vector_rows * lanes))
                    row_ends = T.alloc_ub((tile_rows,), "int32")
                    row_raw = _contiguous_view(raw, (heads, lanes))
                    row_dots = _contiguous_view(dots, (heads, lanes))
                    row_partial = _contiguous_view(partial, (1, lanes))
                    row_total = _contiguous_view(total, (1, lanes))
                    row_expanded = _contiguous_view(expanded, (heads, lanes))
                    x = _contiguous_view(dots, (block,))
                    positions = _contiguous_view(expanded, (block,))
                    mask = T.alloc_ub((block // 8,), "uint8")
                    pairs = T.alloc_ub((2 * selected,), "float32")
                    empty_pairs = T.alloc_ub((2 * selected,), "float32")
                    pair_lanes = T.alloc_ub((2 * selected,), "float32")
                    halves = T.alloc_ub((2 * selected,), "float32")
                    floor_int = T.alloc_ub((2 * selected,), "int32")
                    floor_float = T.alloc_ub((2 * selected,), "float32")
                    gather_offsets_tmp = T.alloc_ub((2 * selected,), "uint32")
                    gather_offsets = T.alloc_ub((2 * selected,), "uint32")
                    selected_indices = T.alloc_ub((selected,), "float32")
                    selected_values = T.alloc_ub((selected,), "float32")
                    selected_mask = T.alloc_ub((selected // 8,), "uint8")
                    block_maxima = T.alloc_ub(
                        (block // candidate_block_size if emit_block_scores else 1,), "float32"
                    )
                    block_view = _contiguous_view(
                        x, (block // candidate_block_size, candidate_block_size)
                    )

                    T.tile.createvecindex(pair_lanes, T.float32(0.0))
                    T.tile.mul(halves, pair_lanes, 0.5)
                    T.tile.cast(floor_int, halves, "CAST_FLOOR", 2 * selected)
                    T.tile.cast(floor_float, floor_int, "CAST_NONE", 2 * selected)
                    T.tile.mul(halves, floor_float, 2.0)
                    T.tile.sub(halves, pair_lanes, halves)
                    T.tile.mul(halves, halves, float(selected))
                    T.tile.add(halves, halves, floor_float)
                    T.tile.mul(halves, halves, 4.0)
                    T.tile.cast(floor_int, halves, "CAST_RINT", 2 * selected)
                    T.reinterpretcast(gather_offsets_tmp, floor_int, "uint32_t")
                    T.copy(gather_offsets_tmp, gather_offsets)
                    T.tile.fill(pair_lanes[:selected], -T.infinity("float32"))
                    T.tile.fill(pair_lanes[selected:], -1.0)
                    T.tile.gather(empty_pairs, pair_lanes, gather_offsets, 0)

                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        row = flat // T.max(1, chunks - live_chunks)
                        ch = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(empty_pairs, candidates[row, ch, : 2 * selected])

                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        chunk = logical // row_groups
                        first = (logical % row_groups) * tile_rows
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        for r_i in T.serial(valid_rows):
                            row_ends[r_i] = T.min(length, indices[first + r_i, 0])
                        valid_keys = T.min(block, T.max(0, row_ends[valid_rows - 1] - start))
                        sw_slot = cid * 2 + (iteration % 2)
                        if valid_keys > 0:
                            for row_offset in T.serial(valid_rows):
                                T.copy(
                                    query_scale[first + row_offset, :],
                                    qs_half[row_offset * heads : (row_offset + 1) * heads, 0],
                                )
                                T.copy(
                                    weights[first + row_offset, :],
                                    w_bf[row_offset * heads : (row_offset + 1) * heads, 0],
                                )
                            T.tile.cast(qs, qs_half, "CAST_NONE", tile_rows * heads)
                            T.tile.cast(w, w_bf, "CAST_NONE", tile_rows * heads)
                            T.tile.mul(w, w, factor)
                            T.tile.cast(w_half, w, "CAST_RINT", tile_rows * heads)
                            T.tile.cast(w, w_half, "CAST_NONE", tile_rows * heads)
                            T.tile.mul(qs, qs, w)
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        for tile in T.serial(n_tiles):
                            column = start + tile * tile_s + vid * lanes
                            if tile % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            live = T.min(lanes, T.max(0, valid_keys - tile * tile_s - vid * lanes))
                            T.tile.fill(ks_half, 0.0)
                            if live > 0:
                                T.copy(key_scale[column : column + live], ks_half[:live])
                            T.tile.cast(ks, ks_half, "CAST_NONE", lanes)
                            T.tile.broadcast(ks_exp, ks, tmp=phase)
                            for group in T.serial(T.ceildiv(valid_rows, vector_rows)):
                                group_begin = group * vector_rows
                                live_rows = T.min(vector_rows, valid_rows - group_begin)
                                if live_rows == vector_rows:
                                    if tile % 2 == 0:
                                        T.copy(
                                            cube_workspace[
                                                cid * 2,
                                                group_begin * heads : (group_begin + vector_rows)
                                                * heads,
                                                vid * lanes : (vid + 1) * lanes,
                                            ],
                                            raw,
                                        )
                                    else:
                                        T.copy(
                                            cube_workspace[
                                                cid * 2 + 1,
                                                group_begin * heads : (group_begin + vector_rows)
                                                * heads,
                                                vid * lanes : (vid + 1) * lanes,
                                            ],
                                            raw,
                                        )
                                    T.tile.cast(dots, raw, "CAST_RINT", vector_rows * heads * lanes)
                                    T.tile.max(dots, dots, 0.0)
                                    T.tile.broadcast(
                                        expanded,
                                        qs[
                                            group_begin * heads : (group_begin + vector_rows)
                                            * heads,
                                            :,
                                        ],
                                        tmp=phase,
                                    )
                                    T.tile.mul(dots, dots, expanded)
                                    T.reduce_sum(dots_h, total_h, dim=0)
                                    T.tile.mul(total, total, ks_exp)
                                    if column + lanes <= row_ends[group_begin]:
                                        for group_offset in T.serial(vector_rows):
                                            T.copy(
                                                total[group_offset, :],
                                                score_workspace[
                                                    sw_slot,
                                                    group_begin + group_offset,
                                                    tile * tile_s + vid * lanes : tile * tile_s
                                                    + vid * lanes
                                                    + lanes,
                                                ],
                                            )
                                    else:
                                        for group_offset in T.serial(vector_rows):
                                            row_offset = group_begin + group_offset
                                            valid = T.min(lanes, row_ends[row_offset] - column)
                                            if valid > 0:
                                                T.copy(
                                                    total[group_offset, :valid],
                                                    score_workspace[
                                                        sw_slot,
                                                        row_offset,
                                                        tile * tile_s + vid * lanes : tile * tile_s
                                                        + vid * lanes
                                                        + valid,
                                                    ],
                                                )
                                else:
                                    for group_offset in T.serial(live_rows):
                                        row_offset = group_begin + group_offset
                                        valid = T.min(lanes, row_ends[row_offset] - column)
                                        if valid > 0:
                                            if tile % 2 == 0:
                                                T.copy(
                                                    cube_workspace[
                                                        cid * 2,
                                                        row_offset * heads : (row_offset + 1)
                                                        * heads,
                                                        vid * lanes : (vid + 1) * lanes,
                                                    ],
                                                    row_raw,
                                                )
                                            else:
                                                T.copy(
                                                    cube_workspace[
                                                        cid * 2 + 1,
                                                        row_offset * heads : (row_offset + 1)
                                                        * heads,
                                                        vid * lanes : (vid + 1) * lanes,
                                                    ],
                                                    row_raw,
                                                )
                                            T.tile.cast(
                                                row_dots, row_raw, "CAST_RINT", heads * lanes
                                            )
                                            weighted_head_sum(
                                                row_dots,
                                                row_total,
                                                row_partial,
                                                qs[
                                                    row_offset * heads : (row_offset + 1) * heads, :
                                                ],
                                                ks,
                                                w[row_offset * heads : (row_offset + 1) * heads, :],
                                                row_expanded,
                                                True,
                                                True,
                                                heads,
                                                tmp=phase,
                                                qsw_premultiplied=True,
                                            )
                                            T.copy(
                                                row_total[0, :valid],
                                                score_workspace[
                                                    sw_slot,
                                                    row_offset,
                                                    tile * tile_s + vid * lanes : tile * tile_s
                                                    + vid * lanes
                                                    + valid,
                                                ],
                                            )
                            if tile % 2 == 0:
                                T.set_cross_flag("MTE3", 1)
                            else:
                                T.set_cross_flag("MTE3", 3)
                        T.wait_cross_flag(4)
                        if valid_keys > 0 and row_ends[0] - start < block:
                            T.tile.createvecindex(positions, T.float32(0.0))
                        for group in T.serial(T.ceildiv(tile_rows, 2)):
                            row_offset = group * 2 + vid
                            if row_offset < valid_rows:
                                row = first + row_offset
                                valid = T.min(block, T.max(0, row_ends[row_offset] - start))
                                if valid > 0:
                                    T.copy(score_workspace[sw_slot, row_offset, :], x)
                                    if valid < block:
                                        T.tile.compare(
                                            mask, positions, T.cast(valid, "float32"), "LT"
                                        )
                                        T.tile.select(
                                            x,
                                            mask,
                                            x,
                                            -T.infinity("float32"),
                                            "VSEL_TENSOR_SCALAR_MODE",
                                        )
                                    if emit_block_scores:
                                        T.reduce_max(block_view, block_maxima, dim=1)
                                        T.copy(
                                            block_maxima,
                                            candidates[row, chunk, 2 * selected :],
                                        )
                                    _select_chunk_hoisted(
                                        x,
                                        pairs,
                                        pair_lanes,
                                        gather_offsets,
                                        selected_indices,
                                        selected_values,
                                        selected_mask,
                                        valid,
                                        start,
                                        selected,
                                        block,
                                        phase,
                                    )
                                    T.copy(pairs, candidates[row, chunk, : 2 * selected])
                                else:
                                    T.copy(empty_pairs, candidates[row, chunk, : 2 * selected])
                                    if emit_block_scores:
                                        T.tile.fill(block_maxima, -T.infinity("float32"))
                                        T.copy(
                                            block_maxima,
                                            candidates[row, chunk, 2 * selected :],
                                        )
                        T.set_cross_flag("MTE3", 5)

    return (
        main.with_attr("orinfer.coupled_resources", True)
        .with_attr("orinfer.explicit_cross_sync", True)
        .with_attr(
            "orinfer.component_sources",
            [
                "kernels/ascend/indexer_cube.py",
                "kernels/ascend/topk.py",
                "kernels/ascend/candidate.py",
                "kernels/ascend/kv_int8.py",
            ],
        )
    )


def causal_topk(
    rows,
    length,
    tile_rows=8,
    tile_s=128,
    candidate_blocks=0,
    candidate_block_size=8,
    chunk_size=4096,
    emit_block_scores=False,
    query_group=1,
):
    """Consume query groups from prepare_queries; partial groups keep query-major rows."""
    from kernels.ascend.candidate import load_keys, load_scales, mask_scores
    from kernels.ascend.indexer_cube import weighted_head_sum
    from kernels.ascend.topk import select_chunk
    from kernels.ascend.kv_int8 import _contiguous_view

    if length < 1 or length > 1 << 24 or tile_rows not in (1, 2, 4, 8) or tile_s not in (64, 128):
        raise ValueError("Invalid fused causal index geometry")
    if chunk_size not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid fused index chunk size")
    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    if candidate_blocks and (tile_rows != 1 or candidate_block_size != 8):
        raise ValueError("Candidate fusion requires one query and eight-key blocks")
    if emit_block_scores and candidate_blocks:
        raise ValueError("Block score emission requires the full-history source")
    result_stride = 2 * selected + (block // candidate_block_size if emit_block_scores else 0)
    score_length = (
        min(length, candidate_blocks * candidate_block_size) if candidate_blocks else length
    )
    chunks, lanes = (score_length + block - 1) // block, tile_s // 2
    if (
        query_group not in (1, 2, 4)
        or tile_rows % query_group
        or (candidate_blocks and query_group != 1)
    ):
        raise ValueError("Grouped index scores require complete full-history query groups")
    if candidate_blocks == 0 and query_group > 1 and query_group * heads * lanes >= block:
        return _causal_topk_grouped_fast(
            rows,
            length,
            tile_rows,
            tile_s,
            chunk_size,
            query_group,
            emit_block_scores=emit_block_scores,
            candidate_block_size=candidate_block_size,
        )
    vector_rows = query_group
    phase_elements = (
        max(4 * block, 2 * vector_rows * heads * lanes) if query_group > 1 else heads * lanes
    )
    factor = dimension**-0.5 * heads**-0.5

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        query_scale: T.Tensor((rows, heads), "float16"),
        keys: T.Tensor((length, dimension), "int8"),
        key_scale: T.Tensor((length,), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        indices: T.Tensor((rows, candidate_blocks + 8 if candidate_blocks != 0 else 1), "int32"),
        candidates: T.Tensor((rows, chunks, result_stride), "float32"),
        cube_workspace: T.Tensor((slots, tile_rows * heads, tile_s), "int32"),
        score_workspace: T.Tensor((slots, tile_rows, block), "float32"),
    ):
        with T.Kernel(
            T.min(slots, T.ceildiv(rows, tile_rows) * chunks) if candidate_blocks != 0 else slots,
            is_npu=True,
        ) as (cid, vid):
            work_slots = (
                T.min(20, T.ceildiv(rows, tile_rows) * chunks) if candidate_blocks != 0 else 20
            )
            T.reads(
                query[:, :],
                query_scale[:, :],
                keys[:, :],
                key_scale[:],
                weights[:, :],
                indices[:, :],
                cube_workspace[:, :, :],
                score_workspace[:, :, :],
            )
            T.writes(candidates[:, :, :], cube_workspace[:, :, :], score_workspace[:, :, :])
            if cid < work_slots:
                live_chunks = T.max(
                    1, T.ceildiv(T.min(score_length, T.max(0, indices[rows - 1, 0])), block)
                )
                total_iters = T.ceildiv(T.ceildiv(rows, tile_rows) * live_chunks - cid, work_slots)
                with T.Scope("C"):
                    a = T.alloc_L1((tile_rows * heads, dimension), "int8")
                    b = T.alloc_L1((tile_s, dimension), "int8")
                    c = T.alloc_L0C((tile_rows * heads, tile_s), "int32")
                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        first, chunk = logical // live_chunks * tile_rows, logical % live_chunks
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        valid_keys = T.min(
                            block,
                            T.max(
                                0, T.min(score_length, indices[first + valid_rows - 1, 0]) - start
                            ),
                        )
                        if valid_keys > 0:
                            T.copy(
                                query[first * heads : (first + valid_rows) * heads, :],
                                a[: valid_rows * heads, :],
                            )
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        for tile in T.serial(n_tiles):
                            column = start + tile * tile_s
                            valid = T.min(tile_s, score_length - column)
                            if candidate_blocks != 0:
                                load_keys(
                                    keys,
                                    indices,
                                    first,
                                    column,
                                    b,
                                    tile_s,
                                    dimension,
                                    candidate_block_size,
                                )
                            else:
                                T.copy(keys[column : column + valid, :], b[:valid, :])
                            T.gemm_v0(a, b, c, transpose_B=True, init=True)
                            if tile >= 2:
                                if tile % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            if tile % 2 == 0:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.copy(
                                    c[: valid_rows * heads, :],
                                    cube_workspace[cid * 2 + 1, : valid_rows * heads, :],
                                )
                                T.set_cross_flag("FIX", 2)
                        if n_tiles >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif n_tiles == 1:
                            T.wait_cross_flag(1)
                        T.set_cross_flag("FIX", 0)
                        T.wait_cross_flag(1)
                with T.Scope("V"):
                    phase = T.alloc_ub((phase_elements,), "int32")
                    raw = _contiguous_view(phase, (vector_rows * heads, lanes))
                    dots = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    qs_half = T.alloc_ub((tile_rows * heads, 1), "float16")
                    qs = T.alloc_ub((tile_rows * heads, 1), "float32")
                    ks_half = T.alloc_ub((lanes,), "float16")
                    ks = T.alloc_ub((1, lanes), "float32")
                    w_bf = T.alloc_ub((tile_rows * heads, 1), "bfloat16")
                    w_half = T.alloc_ub((tile_rows * heads, 1), "float16")
                    w = T.alloc_ub((tile_rows * heads, 1), "float32")
                    partial = T.alloc_ub((vector_rows, lanes), "float32")
                    total = T.alloc_ub((vector_rows, lanes), "float32")
                    expanded = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    row_raw = raw if vector_rows == 1 else _contiguous_view(raw, (heads, lanes))
                    row_dots = dots if vector_rows == 1 else _contiguous_view(dots, (heads, lanes))
                    row_partial = (
                        partial if vector_rows == 1 else _contiguous_view(partial, (1, lanes))
                    )
                    row_total = total if vector_rows == 1 else _contiguous_view(total, (1, lanes))
                    row_expanded = (
                        expanded if vector_rows == 1 else _contiguous_view(expanded, (heads, lanes))
                    )
                    x = T.alloc_ub((block,), "float32")
                    # Head scaling and TopK run in separate phases of the same CTA.
                    positions = (
                        _contiguous_view(expanded, (block,))
                        if query_group > 1 and vector_rows * heads * lanes >= block
                        else T.alloc_ub((block,), "float32")
                    )
                    mask = T.alloc_ub((block // 8,), "uint8")
                    pairs = T.alloc_ub((2 * selected,), "float32")
                    pair_lanes = T.alloc_ub((2 * selected,), "float32")
                    halves = T.alloc_ub((2 * selected,), "float32")
                    floor_int = T.alloc_ub((2 * selected,), "int32")
                    floor_float = T.alloc_ub((2 * selected,), "float32")
                    offsets = T.alloc_ub((2 * selected,), "float32")
                    gather_offsets = T.alloc_ub((2 * selected,), "uint32")
                    selected_indices = T.alloc_ub((selected,), "float32")
                    selected_values = T.alloc_ub((selected,), "float32")
                    selected_mask = T.alloc_ub((selected // 8,), "uint8")
                    block_maxima = T.alloc_ub((block // candidate_block_size,), "float32")
                    block_view = _contiguous_view(
                        x, (block // candidate_block_size, candidate_block_size)
                    )
                    select_chunk(
                        x,
                        pairs,
                        positions,
                        mask,
                        pair_lanes,
                        halves,
                        floor_int,
                        floor_float,
                        offsets,
                        gather_offsets,
                        selected_indices,
                        selected_values,
                        selected_mask,
                        0,
                        0,
                        selected,
                        block,
                        tmp=phase if query_group > 1 else None,
                    )
                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        row = flat // T.max(1, chunks - live_chunks)
                        chunk = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(pairs, candidates[row, chunk, : 2 * selected])
                    for iteration in T.serial(total_iters):
                        logical = cid + iteration * work_slots
                        first, chunk = logical // live_chunks * tile_rows, logical % live_chunks
                        valid_rows = T.min(tile_rows, rows - first)
                        start = chunk * block
                        valid_keys = T.min(
                            block,
                            T.max(
                                0, T.min(score_length, indices[first + valid_rows - 1, 0]) - start
                            ),
                        )
                        for row_offset in T.serial(valid_rows):
                            T.copy(
                                query_scale[first + row_offset, :],
                                qs_half[row_offset * heads : (row_offset + 1) * heads, 0],
                            )
                            T.copy(
                                weights[first + row_offset, :],
                                w_bf[row_offset * heads : (row_offset + 1) * heads, 0],
                            )
                        T.tile.cast(qs, qs_half, "CAST_NONE", tile_rows * heads)
                        T.tile.cast(w, w_bf, "CAST_NONE", tile_rows * heads)
                        T.tile.mul(w, w, factor)
                        T.tile.cast(w_half, w, "CAST_RINT", tile_rows * heads)
                        T.tile.cast(w, w_half, "CAST_NONE", tile_rows * heads)
                        T.tile.mul(qs, qs, w)
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        for tile in T.serial(n_tiles):
                            column = start + tile * tile_s + vid * lanes
                            if tile % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            for group in T.serial(T.ceildiv(valid_rows, vector_rows)):
                                group_begin = group * vector_rows
                                live_rows = T.min(vector_rows, valid_rows - group_begin)
                                if query_group > 1 and live_rows == vector_rows:
                                    if tile % 2 == 0:
                                        T.copy(
                                            cube_workspace[
                                                cid * 2,
                                                group_begin * heads : (group_begin + vector_rows)
                                                * heads,
                                                vid * lanes : (vid + 1) * lanes,
                                            ],
                                            raw,
                                        )
                                    else:
                                        T.copy(
                                            cube_workspace[
                                                cid * 2 + 1,
                                                group_begin * heads : (group_begin + vector_rows)
                                                * heads,
                                                vid * lanes : (vid + 1) * lanes,
                                            ],
                                            raw,
                                        )
                                    T.tile.cast(dots, raw, "CAST_RINT", vector_rows * heads * lanes)
                                    live = T.min(
                                        lanes, T.max(0, valid_keys - tile * tile_s - vid * lanes)
                                    )
                                    T.tile.fill(ks_half, 0.0)
                                    if live > 0:
                                        T.copy(key_scale[column : column + live], ks_half[:live])
                                    T.tile.cast(ks, ks_half, "CAST_NONE", lanes)
                                    weighted_head_sum(
                                        dots,
                                        total,
                                        partial,
                                        qs[
                                            group_begin * heads : (group_begin + vector_rows)
                                            * heads,
                                            :,
                                        ],
                                        ks,
                                        w[
                                            group_begin * heads : (group_begin + vector_rows)
                                            * heads,
                                            :,
                                        ],
                                        expanded,
                                        True,
                                        True,
                                        heads,
                                        query_rows=vector_rows,
                                        tmp=phase if query_group > 1 else None,
                                        qsw_premultiplied=True,
                                    )
                                    for group_offset in T.serial(
                                        live_rows if query_group > 1 else 1
                                    ):
                                        row_offset = group_begin + group_offset
                                        valid = T.min(
                                            lanes,
                                            T.min(score_length, indices[first + row_offset, 0])
                                            - column,
                                        )
                                        if valid > 0:
                                            T.copy(
                                                total[group_offset, :valid],
                                                score_workspace[
                                                    cid,
                                                    row_offset,
                                                    tile * tile_s + vid * lanes : tile * tile_s
                                                    + vid * lanes
                                                    + valid,
                                                ],
                                            )
                                else:
                                    for group_offset in T.serial(
                                        live_rows if query_group > 1 else 1
                                    ):
                                        row_offset = group_begin + group_offset
                                        valid = T.min(
                                            lanes,
                                            T.min(score_length, indices[first + row_offset, 0])
                                            - column,
                                        )
                                        if valid > 0:
                                            if tile % 2 == 0:
                                                T.copy(
                                                    cube_workspace[
                                                        cid * 2,
                                                        row_offset * heads : (row_offset + 1)
                                                        * heads,
                                                        vid * lanes : (vid + 1) * lanes,
                                                    ],
                                                    row_raw,
                                                )
                                            else:
                                                T.copy(
                                                    cube_workspace[
                                                        cid * 2 + 1,
                                                        row_offset * heads : (row_offset + 1)
                                                        * heads,
                                                        vid * lanes : (vid + 1) * lanes,
                                                    ],
                                                    row_raw,
                                                )
                                            T.tile.cast(
                                                row_dots, row_raw, "CAST_RINT", heads * lanes
                                            )
                                            if candidate_blocks != 0:
                                                load_scales(
                                                    key_scale,
                                                    indices,
                                                    first + row_offset,
                                                    column,
                                                    length,
                                                    ks,
                                                    lanes,
                                                    candidate_block_size,
                                                )
                                            else:
                                                T.copy(
                                                    key_scale[column : column + valid],
                                                    ks_half[:valid],
                                                )
                                                T.tile.cast(ks, ks_half, "CAST_NONE", lanes)
                                            weighted_head_sum(
                                                row_dots,
                                                row_total,
                                                row_partial,
                                                qs[
                                                    row_offset * heads : (row_offset + 1) * heads, :
                                                ],
                                                ks,
                                                w[row_offset * heads : (row_offset + 1) * heads, :],
                                                row_expanded,
                                                True,
                                                True,
                                                heads,
                                                tmp=phase if query_group > 1 else None,
                                                qsw_premultiplied=True,
                                            )
                                            if candidate_blocks != 0:
                                                mask_scores(
                                                    row_total,
                                                    indices,
                                                    first + row_offset,
                                                    column,
                                                    lanes,
                                                    candidate_block_size,
                                                )
                                            T.copy(
                                                row_total[0, :valid],
                                                score_workspace[
                                                    cid,
                                                    row_offset,
                                                    tile * tile_s + vid * lanes : tile * tile_s
                                                    + vid * lanes
                                                    + valid,
                                                ],
                                            )
                            if tile % 2 == 0:
                                T.set_cross_flag("MTE3", 1)
                            else:
                                T.set_cross_flag("MTE3", 3)
                        T.wait_cross_flag(0)
                        for group in T.serial(T.ceildiv(tile_rows, 2)):
                            row_offset = group * 2 + vid
                            if row_offset < valid_rows:
                                row = first + row_offset
                                valid = T.min(
                                    block, T.max(0, T.min(score_length, indices[row, 0]) - start)
                                )
                                if valid > 0:
                                    T.copy(score_workspace[cid, row_offset, :], x)
                                select_chunk(
                                    x,
                                    pairs,
                                    positions,
                                    mask,
                                    pair_lanes,
                                    halves,
                                    floor_int,
                                    floor_float,
                                    offsets,
                                    gather_offsets,
                                    selected_indices,
                                    selected_values,
                                    selected_mask,
                                    valid,
                                    start,
                                    selected,
                                    block,
                                    tmp=phase if query_group > 1 else None,
                                )
                                T.copy(pairs, candidates[row, chunk, : 2 * selected])
                                if emit_block_scores:
                                    if valid > 0:
                                        T.reduce_max(block_view, block_maxima, dim=1)
                                    else:
                                        T.tile.fill(block_maxima, -T.infinity("float32"))
                                    T.copy(block_maxima, candidates[row, chunk, 2 * selected :])
                        T.set_cross_flag("MTE3", 1)
                        T.pipe_barrier("ALL")

    return (
        main.with_attr("orinfer.coupled_resources", True)
        .with_attr("orinfer.explicit_cross_sync", True)
        .with_attr(
            "orinfer.component_sources",
            [
                "kernels/ascend/indexer_cube.py",
                "kernels/ascend/topk.py",
                "kernels/ascend/candidate.py",
                "kernels/ascend/kv_int8.py",
            ],
        )
    )


def prepare_queries(rows, query_group=4):
    """Pack query/head rows once per owner, retaining ordinary tail query rows."""
    if query_group not in (2, 4):
        raise ValueError("Indexer query groups must contain two or four rows")
    heads, dimension = 32, 128

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        scales: T.Tensor((rows, heads), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        packed_query: T.Tensor((rows * heads, dimension), "int8"),
        packed_scales: T.Tensor((rows, heads), "float16"),
        packed_weights: T.Tensor((rows, heads), "bfloat16"),
    ):
        with T.Kernel(64, is_npu=True) as (cid, vid):
            values = T.alloc_ub((1, dimension), "int8")
            scale = T.alloc_ub((1,), "float16")
            weight = T.alloc_ub((1,), "bfloat16")
            for item in T.serial(T.ceildiv(rows * heads - cid * 2 - vid, 128)):
                target = cid * 2 + vid + item * 128
                group = target // (query_group * heads)
                local = target % (query_group * heads)
                source = T.if_then_else(
                    (group + 1) * query_group <= rows,
                    (group * query_group + local % query_group) * heads + local // query_group,
                    target,
                )
                T.copy(query[source : source + 1, :], values)
                T.copy(scales[source // heads, source % heads : source % heads + 1], scale)
                T.copy(weights[source // heads, source % heads : source % heads + 1], weight)
                T.copy(values, packed_query[target : target + 1, :])
                T.copy(scale, packed_scales[target // heads, target % heads : target % heads + 1])
                T.copy(weight, packed_weights[target // heads, target % heads : target % heads + 1])

    return main
