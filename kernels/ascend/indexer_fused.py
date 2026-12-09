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


def _causal_topk_lanes64_deqf16_batched(
    rows,
    length,
    tile_rows,
    tile_s,
    chunk_size,
    query_group,
    emit_block_scores=False,
    candidate_block_size=8,
):
    """Batched cross-sync (batch_k=3, zero extra HBM) + 2-buf ping-pong FP16-headsum + UB x_all + exact pruned TopK-512."""
    from tilelang import tvm
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    batch_k = 3  # 20 AICs x 2 pp x 3 tiles = 120 <= 128 f16 slots inside existing (64, 256, 128) i32 cube_workspace
    result_stride = 2 * selected + (block // candidate_block_size if emit_block_scores else 0)
    chunks = (length + block - 1) // block
    vector_rows = query_group
    half_m = (tile_rows * heads) // 2
    factor = dimension**-0.5 * heads**-0.5
    deq_bits = 0x3A000000  # 2^-11 = 1/2048.0 exact power-of-two FP16 scale

    def _mma_half(a_l1, b_l1, c_l0):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_mma_pipe<int8_t, int32_t, {half_m}, {tile_s}, {dimension}, 64, 1>",
            a_l1.access_ptr("r"),
            b_l1.access_ptr("r"),
            c_l0.access_ptr("rw"),
            0,
            0,
        )

    def _fix_f16(c_l0, ws, slot_idx, m_valid):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_fixpipe_i32_to_f16<{half_m}, {tile_s}, {deq_bits}, true>",
            ws.access_ptr("w"),
            c_l0.access_ptr("r"),
            c_l0.access_ptr("r"),
            slot_idx,
            m_valid,
        )

    def _load_f16(ws, dst_ub, slot_idx, row_off, n_rows):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_load_ws_f16<{half_m}, {n_rows}, {tile_s}>",
            ws.access_ptr("r"),
            dst_ub.access_ptr("w"),
            dst_ub.access_ptr("w"),
            slot_idx,
            row_off,
        )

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
                total_work = row_groups * live_chunks
                total_iters = T.ceildiv(total_work - cid, work_slots)

                with T.Scope("C"):
                    a0 = T.alloc_L1((half_m, dimension), "int8")
                    a1 = T.alloc_L1((half_m, dimension), "int8")
                    b0 = T.alloc_L1((tile_s, dimension), "int8")
                    b1 = T.alloc_L1((tile_s, dimension), "int8")
                    c0 = T.alloc_L0C((half_m, tile_s), "int32")
                    c1 = T.alloc_L0C((half_m, tile_s), "int32")
                    g_seq = T.alloc_var("int32", 0)
                    g_seq = 0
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
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        n_batches = T.ceildiv(n_tiles, batch_k)
                        if n_tiles > 0:
                            r0_n = T.min(half_m, valid_rows * heads)
                            T.copy(query[first * heads : first * heads + r0_n, :], a0)
                            if valid_rows * heads > half_m:
                                r1_n = valid_rows * heads - half_m
                                T.copy(
                                    query[
                                        first * heads + half_m : first * heads + half_m + r1_n, :
                                    ],
                                    a1,
                                )
                            v0 = T.min(tile_s, length - start)
                            T.copy(keys[start : start + v0, :], b0)
                            T.set_flag("MTE2", "MTE1", 0)
                        for bi in T.serial(n_batches):
                            pp = g_seq % 2
                            if g_seq >= 2:
                                if pp == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            t_end = T.min(batch_k, n_tiles - bi * batch_k)
                            for tk in T.serial(t_end):
                                tile = bi * batch_k + tk
                                if tile + 1 < n_tiles:
                                    ncol = start + (tile + 1) * tile_s
                                    nv = T.min(tile_s, length - ncol)
                                    if (tile + 1) % 2 == 0:
                                        T.wait_flag("MTE1", "MTE2", 0)
                                        T.copy(keys[ncol : ncol + nv, :], b0)
                                        T.set_flag("MTE2", "MTE1", 0)
                                    else:
                                        if tile >= 1:
                                            T.wait_flag("MTE1", "MTE2", 1)
                                        T.copy(keys[ncol : ncol + nv, :], b1)
                                        T.set_flag("MTE2", "MTE1", 1)
                                if tile >= 1:
                                    T.wait_flag("FIX", "M", 2)
                                if tile % 2 == 0:
                                    T.wait_flag("MTE2", "MTE1", 0)
                                    T.evaluate(_mma_half(a0, b0, c0))
                                else:
                                    T.wait_flag("MTE2", "MTE1", 1)
                                    T.evaluate(_mma_half(a0, b1, c0))
                                T.set_flag("M", "FIX", 2)
                                if valid_rows * heads > half_m:
                                    if tile >= 1:
                                        T.wait_flag("FIX", "M", 3)
                                    if tile % 2 == 0:
                                        T.evaluate(_mma_half(a1, b0, c1))
                                    else:
                                        T.evaluate(_mma_half(a1, b1, c1))
                                    T.set_flag("M", "FIX", 3)
                                if tile + 2 < n_tiles:
                                    if tile % 2 == 0:
                                        T.set_flag("MTE1", "MTE2", 0)
                                    else:
                                        T.set_flag("MTE1", "MTE2", 1)
                                ws_f16_tile = (cid * 2 + pp) * batch_k + tk
                                r0_w = T.min(half_m, valid_rows * heads)
                                T.wait_flag("M", "FIX", 2)
                                T.evaluate(_fix_f16(c0, cube_workspace, ws_f16_tile * 2, r0_w))
                                if tile + 1 < n_tiles:
                                    T.set_flag("FIX", "M", 2)
                                if valid_rows * heads > half_m:
                                    r1_w = valid_rows * heads - half_m
                                    T.wait_flag("M", "FIX", 3)
                                    T.evaluate(
                                        _fix_f16(c1, cube_workspace, ws_f16_tile * 2 + 1, r1_w)
                                    )
                                    if tile + 1 < n_tiles:
                                        T.set_flag("FIX", "M", 3)
                            if pp == 0:
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.set_cross_flag("FIX", 2)
                            g_seq = g_seq + 1
                        if n_tiles > 0:
                            T.pipe_barrier("ALL")
                    if g_seq >= 2:
                        T.wait_cross_flag(1)
                        T.wait_cross_flag(3)
                    elif g_seq == 1:
                        T.wait_cross_flag(1)

                with T.Scope("V"):
                    x_all = T.alloc_ub((vector_rows, block), "float32")
                    x_blocks = _contiguous_view(
                        x_all, (vector_rows, block // candidate_block_size, candidate_block_size)
                    )
                    raw_pp = T.alloc_ub((32768,), "float16")
                    qs_compact = T.alloc_ub((128 * 16,), "float16")
                    acc_f32 = T.alloc_ub((block,), "float32")
                    positions = _contiguous_view(acc_f32, (block,))
                    pairs_pp = T.alloc_ub((2, 2 * selected), "float32")
                    block_maxima = T.alloc_ub((block // candidate_block_size,), "float32")
                    ks_chunk_half = T.alloc_ub((block,), "float16")
                    ks_tile = T.alloc_ub((tile_s,), "float32")
                    empty_pairs = T.alloc_ub((result_stride,), "float32")
                    qs_half = T.alloc_ub((vector_rows, heads), "float16")
                    qs_half_1d = _contiguous_view(qs_half, (vector_rows * heads,))
                    qs = T.alloc_ub((vector_rows * heads,), "float32")
                    qs_f16_1d = T.alloc_ub((vector_rows * heads,), "float16")
                    w_bf = T.alloc_ub((vector_rows, heads), "bfloat16")
                    w_bf_1d = _contiguous_view(w_bf, (vector_rows * heads,))
                    w_half = T.alloc_ub((vector_rows * heads,), "float16")
                    w = T.alloc_ub((vector_rows * heads,), "float32")
                    row_ends = T.alloc_ub((vector_rows,), "int32")
                    mask = T.alloc_ub((block // 8,), "uint8")

                    T.tile.fill(empty_pairs, -T.infinity("float32"))
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for k_i in T.serial(selected):
                        empty_pairs[k_i * 2 + 1] = -1.0
                    T.set_flag("S", "MTE3", 0)
                    T.wait_flag("S", "MTE3", 0)

                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        row = flat // T.max(1, chunks - live_chunks)
                        ch = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(empty_pairs, candidates[row, ch, :])

                    vg_seq = T.alloc_var("int32", 0)
                    vg_seq = 0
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
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        n_batches = T.ceildiv(n_tiles, batch_k)

                        if valid_keys > 0 and my_rows > 0:
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)
                            if my_rows < vector_rows:
                                T.tile.fill(qs_half, 0.0)
                                T.tile.fill(w_bf, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            T.copy(
                                query_scale[my_base : my_base + my_rows, :], qs_half[:my_rows, :]
                            )
                            T.copy(weights[my_base : my_base + my_rows, :], w_bf[:my_rows, :])
                            if valid_keys < block:
                                T.tile.fill(ks_chunk_half, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            T.copy(
                                key_scale[start : start + valid_keys], ks_chunk_half[:valid_keys]
                            )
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
                            T.tile.mul(w, w, 32.0)
                            T.pipe_barrier("V")
                            T.tile.mul(qs, qs, w)
                            T.pipe_barrier("V")
                            T.tile.cast(qs_f16_1d, qs, "CAST_RINT", vector_rows * heads)
                            T.pipe_barrier("V")
                            T.evaluate(
                                tvm.tir.call_intrin(
                                    "handle",
                                    tvm.ir.Op.get("tl.ascend_mma"),
                                    "orinfer_bcast_qs_128x16_f16",
                                    qs_compact.access_ptr("w"),
                                    qs_f16_1d.access_ptr("r"),
                                    qs_f16_1d.access_ptr("r"),
                                    0,
                                    0,
                                )
                            )
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)

                        for bi in T.serial(n_batches):
                            pp = vg_seq % 2
                            if pp == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            t_end = T.min(batch_k, n_tiles - bi * batch_k)
                            if my_rows == vector_rows:
                                ws0 = (cid * 2 + pp) * batch_k
                                T.evaluate(_load_f16(cube_workspace, raw_pp, ws0 * 2 + vid, 0, 128))
                                T.set_flag("MTE2", "V", 0)
                                for tk in T.serial(t_end):
                                    tile = bi * batch_k + tk
                                    pbuf = tk % 2
                                    if tk + 1 < t_end:
                                        ws_next = (cid * 2 + pp) * batch_k + (tk + 1)
                                        npbuf = (tk + 1) % 2
                                        if tk >= 1:
                                            if npbuf == 0:
                                                T.wait_flag("V", "MTE2", 0)
                                            else:
                                                T.wait_flag("V", "MTE2", 1)
                                        T.evaluate(
                                            _load_f16(
                                                cube_workspace,
                                                raw_pp,
                                                ws_next * 2 + vid,
                                                (npbuf * 128) << 16,
                                                128,
                                            )
                                        )
                                        if npbuf == 0:
                                            T.set_flag("MTE2", "V", 0)
                                        else:
                                            T.set_flag("MTE2", "V", 1)
                                    elif tk == t_end - 1:
                                        if pp == 0:
                                            T.set_cross_flag("MTE2", 1)
                                        else:
                                            T.set_cross_flag("MTE2", 3)
                                    T.tile.cast(
                                        ks_tile,
                                        ks_chunk_half[tile * tile_s : (tile + 1) * tile_s],
                                        "CAST_NONE",
                                        tile_s,
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.mul(ks_tile, ks_tile, 64.0)
                                    if pbuf == 0:
                                        T.wait_flag("MTE2", "V", 0)
                                    else:
                                        T.wait_flag("MTE2", "V", 1)
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            "orinfer_score_f16_reduce4_pp",
                                            raw_pp.access_ptr("rw"),
                                            qs_compact.access_ptr("r"),
                                            acc_f32.access_ptr("w"),
                                            pbuf,
                                            0,
                                        )
                                    )
                                    if tk + 2 < t_end:
                                        if pbuf == 0:
                                            T.set_flag("V", "MTE2", 0)
                                        else:
                                            T.set_flag("V", "MTE2", 1)
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            "orinfer_mul_ks_4x128_to_xall",
                                            x_all.access_ptr("w"),
                                            acc_f32.access_ptr("r"),
                                            ks_tile.access_ptr("r"),
                                            tile * tile_s,
                                            0,
                                        )
                                    )
                                T.set_flag("V", "MTE2", 0)
                                T.wait_flag("V", "MTE2", 0)
                            elif my_rows > 0:
                                for tk in T.serial(t_end):
                                    tile = bi * batch_k + tk
                                    ws_t = (cid * 2 + pp) * batch_k + tk
                                    T.tile.cast(
                                        ks_tile,
                                        ks_chunk_half[tile * tile_s : (tile + 1) * tile_s],
                                        "CAST_NONE",
                                        tile_s,
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.mul(ks_tile, ks_tile, 64.0)
                                    T.pipe_barrier("V")
                                    for r_i in T.serial(my_rows):
                                        T.evaluate(
                                            _load_f16(
                                                cube_workspace,
                                                raw_pp,
                                                ws_t * 2 + vid,
                                                r_i * heads,
                                                heads,
                                            )
                                        )
                                        T.set_flag("MTE2", "V", 0)
                                        T.wait_flag("MTE2", "V", 0)
                                        T.evaluate(
                                            tvm.tir.call_intrin(
                                                "handle",
                                                tvm.ir.Op.get("tl.ascend_mma"),
                                                "orinfer_score_f16_reduce1_compact",
                                                raw_pp.access_ptr("rw"),
                                                qs_compact.access_ptr("r"),
                                                acc_f32.access_ptr("w"),
                                                r_i,
                                                0,
                                            )
                                        )
                                        T.set_flag("V", "MTE2", 0)
                                        T.wait_flag("V", "MTE2", 0)
                                        T.tile.mul(
                                            x_all[r_i, tile * tile_s : (tile + 1) * tile_s],
                                            acc_f32[:tile_s],
                                            ks_tile,
                                        )
                                        T.pipe_barrier("V")
                                if pp == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)
                            else:
                                if pp == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)
                            vg_seq = vg_seq + 1

                        if valid_keys > 0 and my_rows > 0:
                            if row_ends[0] - start < block:
                                T.tile.createvecindex(positions, T.float32(0.0))
                                T.pipe_barrier("V")
                        for r_i in T.serial(my_rows):
                            row = my_base + r_i
                            valid = T.min(block, T.max(0, row_ends[r_i] - start))
                            pbuf = r_i % 2
                            if valid > 0:
                                if valid < block:
                                    T.tile.compare(mask, positions, T.cast(valid, "float32"), "LT")
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        x_all[r_i, :],
                                        mask,
                                        x_all[r_i, :],
                                        -T.infinity("float32"),
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.pipe_barrier("V")
                                if emit_block_scores:
                                    T.reduce_max(x_blocks[r_i, :, :], block_maxima, dim=1)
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
                                T.evaluate(
                                    tvm.tir.call_intrin(
                                        "handle",
                                        tvm.ir.Op.get("tl.ascend_mma"),
                                        "orinfer_topk512_pruned_xall",
                                        pairs_pp.access_ptr("rw"),
                                        x_all.access_ptr("r"),
                                        raw_pp.access_ptr("rw"),
                                        r_i * 65536 + valid,
                                        start,
                                    )
                                )
                                if pbuf == 0:
                                    T.set_flag("V", "MTE3", 2)
                                    T.wait_flag("V", "MTE3", 2)
                                    T.copy(pairs_pp[0, :], candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 2)
                                else:
                                    T.set_flag("V", "MTE3", 3)
                                    T.wait_flag("V", "MTE3", 3)
                                    T.copy(pairs_pp[1, :], candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 3)
                            else:
                                if r_i >= 2:
                                    if pbuf == 0:
                                        T.wait_flag("MTE3", "V", 2)
                                    else:
                                        T.wait_flag("MTE3", "V", 3)
                                T.copy(empty_pairs, candidates[row, chunk, :])
                                if r_i + 2 < my_rows:
                                    if pbuf == 0:
                                        T.set_flag("MTE3", "V", 2)
                                    else:
                                        T.set_flag("MTE3", "V", 3)
                        if my_rows > 0:
                            T.pipe_barrier("ALL")

    return (
        main.with_attr("orinfer.coupled_resources", True)
        .with_attr("orinfer.explicit_cross_sync", True)
        .with_attr("orinfer.explicit_sync", True)
        .with_attr("orinfer.linear_allocation", True)
        .with_attr(
            "orinfer.component_sources",
            [
                "kernels/ascend/indexer_cube.py",
                "kernels/ascend/topk.py",
                "kernels/ascend/candidate.py",
                "kernels/ascend/kv_int8.py",
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
            ],
        )
    )


def _causal_topk_lanes64_fast(
    rows,
    length,
    tile_rows,
    tile_s,
    chunk_size,
    query_group,
    emit_block_scores=False,
    candidate_block_size=8,
    deqf16=False,
):
    """Explicit-sync dual-L0C Cube + head-half vector score + early-stop TopK512 for tile_rows=8, query_group=4, block=4096."""
    if deqf16 and tile_rows == 8 and tile_s == 128 and chunk_size == 4096 and query_group == 4:
        return _causal_topk_lanes64_deqf16_batched(
            rows,
            length,
            tile_rows,
            tile_s,
            chunk_size,
            query_group,
            emit_block_scores=emit_block_scores,
            candidate_block_size=candidate_block_size,
        )
    from tilelang import tvm
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    result_stride = 2 * selected + (block // candidate_block_size if emit_block_scores else 0)
    chunks, lanes = (length + block - 1) // block, tile_s // 2
    vector_rows = query_group
    half_m = (tile_rows * heads) // 2
    half_heads = heads // 2
    stage_tiles = 2
    stage_width = stage_tiles * tile_s
    factor = dimension**-0.5 * heads**-0.5
    deq_bits = 0x3A000000  # 2^-11 = 1/2048.0 exact power-of-two FP16 scale

    def _mma_half(a_l1, b_l1, c_l0):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_mma_pipe<int8_t, int32_t, {half_m}, {tile_s}, {dimension}, 64, 1>",
            a_l1.access_ptr("r"),
            b_l1.access_ptr("r"),
            c_l0.access_ptr("rw"),
            0,
            0,
        )

    def _fix_f16(c_l0, ws, slot_idx, m_valid):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_fixpipe_i32_to_f16<{half_m}, {tile_s}, {deq_bits}, true>",
            ws.access_ptr("w"),
            c_l0.access_ptr("r"),
            c_l0.access_ptr("r"),
            slot_idx,
            m_valid,
        )

    def _load_f16(ws, dst_ub, slot_idx, row_off, n_rows):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_load_ws_f16<{half_m}, {n_rows}, {tile_s}>",
            ws.access_ptr("r"),
            dst_ub.access_ptr("w"),
            dst_ub.access_ptr("w"),
            slot_idx,
            row_off,
        )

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
                    a0 = T.alloc_L1((half_m, dimension), "int8")
                    a1 = T.alloc_L1((half_m, dimension), "int8")
                    b0 = T.alloc_L1((tile_s, dimension), "int8")
                    b1 = T.alloc_L1((tile_s, dimension), "int8")
                    c0 = T.alloc_L0C((half_m, tile_s), "int32")
                    c1 = T.alloc_L0C((half_m, tile_s), "int32")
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
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        if n_tiles > 0:
                            r0_n = T.min(half_m, valid_rows * heads)
                            T.copy(query[first * heads : first * heads + r0_n, :], a0)
                            if valid_rows * heads > half_m:
                                r1_n = valid_rows * heads - half_m
                                T.copy(
                                    query[
                                        first * heads + half_m : first * heads + half_m + r1_n, :
                                    ],
                                    a1,
                                )
                            v0 = T.min(tile_s, length - start)
                            T.copy(keys[start : start + v0, :], b0)
                            T.set_flag("MTE2", "MTE1", 0)
                        for tile in T.serial(n_tiles):
                            if tile + 1 < n_tiles:
                                ncol = start + (tile + 1) * tile_s
                                nv = T.min(tile_s, length - ncol)
                                if (tile + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 0)
                                    T.copy(keys[ncol : ncol + nv, :], b0)
                                    T.set_flag("MTE2", "MTE1", 0)
                                else:
                                    if tile >= 1:
                                        T.wait_flag("MTE1", "MTE2", 1)
                                    T.copy(keys[ncol : ncol + nv, :], b1)
                                    T.set_flag("MTE2", "MTE1", 1)
                            if tile >= 1:
                                T.wait_flag("FIX", "M", 2)
                            if tile % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 0)
                                T.evaluate(_mma_half(a0, b0, c0))
                                if valid_rows * heads <= half_m and tile + 2 < n_tiles:
                                    T.set_flag("MTE1", "MTE2", 0)
                            else:
                                T.wait_flag("MTE2", "MTE1", 1)
                                T.evaluate(_mma_half(a0, b1, c0))
                                if valid_rows * heads <= half_m and tile + 2 < n_tiles:
                                    T.set_flag("MTE1", "MTE2", 1)
                            if tile >= 2:
                                if tile % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            T.set_flag("M", "FIX", 2)
                            T.wait_flag("M", "FIX", 2)
                            r0_w = T.min(half_m, valid_rows * heads)
                            ws_slot = cid * 2 + (tile % 2)
                            if deqf16:
                                T.evaluate(_fix_f16(c0, cube_workspace, ws_slot * 2, r0_w))
                            else:
                                if tile % 2 == 0:
                                    T.copy(c0[:r0_w, :], cube_workspace[cid * 2, 0:r0_w, :])
                                else:
                                    T.copy(c0[:r0_w, :], cube_workspace[cid * 2 + 1, 0:r0_w, :])
                            if tile + 1 < n_tiles:
                                T.set_flag("FIX", "M", 2)
                            if valid_rows * heads > half_m:
                                if tile >= 1:
                                    T.wait_flag("FIX", "M", 3)
                                if tile % 2 == 0:
                                    T.evaluate(_mma_half(a1, b0, c1))
                                    if tile + 2 < n_tiles:
                                        T.set_flag("MTE1", "MTE2", 0)
                                else:
                                    T.evaluate(_mma_half(a1, b1, c1))
                                    if tile + 2 < n_tiles:
                                        T.set_flag("MTE1", "MTE2", 1)
                                T.set_flag("M", "FIX", 3)
                                T.wait_flag("M", "FIX", 3)
                                r1_w = valid_rows * heads - half_m
                                if deqf16:
                                    T.evaluate(_fix_f16(c1, cube_workspace, ws_slot * 2 + 1, r1_w))
                                else:
                                    if tile % 2 == 0:
                                        T.copy(
                                            c1[:r1_w, :],
                                            cube_workspace[cid * 2, half_m : half_m + r1_w, :],
                                        )
                                    else:
                                        T.copy(
                                            c1[:r1_w, :],
                                            cube_workspace[cid * 2 + 1, half_m : half_m + r1_w, :],
                                        )
                                if tile + 1 < n_tiles:
                                    T.set_flag("FIX", "M", 3)
                            if tile % 2 == 0:
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.set_cross_flag("FIX", 2)
                        if n_tiles >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif n_tiles == 1:
                            T.wait_cross_flag(1)
                        if n_tiles > 0:
                            T.pipe_barrier("ALL")
                with T.Scope("V"):
                    phase = (
                        T.alloc_ub((8 * block,), "float16")
                        if deqf16
                        else T.alloc_ub((4 * block,), "int32")
                    )
                    raw_pp = _contiguous_view(phase, (2, half_heads * vector_rows, tile_s))
                    dots = T.alloc_ub((half_heads * vector_rows, tile_s), "float32")
                    x_pp = _contiguous_view(dots, (2, block))
                    x_blocks = _contiguous_view(
                        dots, (2, block // candidate_block_size, candidate_block_size)
                    )
                    acc = T.alloc_ub((half_heads * vector_rows, tile_s), "float32")
                    acc_h = _contiguous_view(acc, (half_heads, vector_rows * tile_s))
                    positions = _contiguous_view(acc, (block,))
                    qs_exp = T.alloc_ub((vector_rows * heads, lanes), "float32")
                    pairs_pp = _contiguous_view(qs_exp, (2, 2 * selected))
                    scores_stage = T.alloc_ub((2, vector_rows, stage_width), "float32")
                    block_maxima = _contiguous_view(scores_stage, (block // candidate_block_size,))
                    ks_chunk_half = T.alloc_ub((block,), "float16")
                    ks_tile = T.alloc_ub((tile_s,), "float32")
                    empty_pairs = T.alloc_ub((2 * selected,), "float32")
                    qs_half = T.alloc_ub((vector_rows, heads), "float16")
                    qs_half_1d = _contiguous_view(qs_half, (vector_rows * heads, 1))
                    qs = T.alloc_ub((vector_rows * heads, 1), "float32")
                    w_bf = T.alloc_ub((vector_rows, heads), "bfloat16")
                    w_bf_1d = _contiguous_view(w_bf, (vector_rows * heads, 1))
                    w_half = T.alloc_ub((vector_rows * heads, 1), "float16")
                    w = T.alloc_ub((vector_rows * heads, 1), "float32")
                    total = T.alloc_ub((vector_rows, tile_s), "float32")
                    total_h = _contiguous_view(total, (1, vector_rows * tile_s))
                    row_ends = T.alloc_ub((vector_rows,), "int32")
                    mask = T.alloc_ub((block // 8,), "uint8")

                    T.tile.fill(empty_pairs, -T.infinity("float32"))
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for k_i in T.serial(selected):
                        empty_pairs[k_i * 2 + 1] = -1.0
                    T.set_flag("S", "MTE3", 0)
                    T.wait_flag("S", "MTE3", 0)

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
                            if my_rows < vector_rows:
                                T.tile.fill(qs_half, 0.0)
                                T.tile.fill(w_bf, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            T.copy(
                                query_scale[my_base : my_base + my_rows, :], qs_half[:my_rows, :]
                            )
                            T.copy(weights[my_base : my_base + my_rows, :], w_bf[:my_rows, :])
                            if valid_keys < block:
                                T.tile.fill(ks_chunk_half, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            T.copy(
                                key_scale[start : start + valid_keys], ks_chunk_half[:valid_keys]
                            )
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
                            if deqf16:
                                T.tile.mul(w, w, 2048.0)
                                T.pipe_barrier("V")
                            T.tile.mul(qs, qs, w)
                            T.pipe_barrier("V")
                            T.tile.broadcast(qs_exp, qs, tmp=phase)
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)
                            T.pipe_barrier("V")

                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        row0 = vid * vector_rows * heads
                        for tile in T.serial(n_tiles):
                            blk = tile // stage_tiles
                            in_blk = tile % stage_tiles
                            sbuf = blk % 2
                            if tile % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            if my_rows == vector_rows:
                                ws_slot = cid * 2 + (tile % 2)
                                if tile >= 1:
                                    T.wait_flag("V", "MTE2", 0)
                                if deqf16:
                                    T.evaluate(
                                        _load_f16(cube_workspace, raw_pp, ws_slot * 2 + vid, 0, 64)
                                    )
                                else:
                                    if tile % 2 == 0:
                                        T.copy(
                                            cube_workspace[cid * 2, row0 : row0 + 64, 0:128],
                                            raw_pp[0, :, :],
                                        )
                                    else:
                                        T.copy(
                                            cube_workspace[cid * 2 + 1, row0 : row0 + 64, 0:128],
                                            raw_pp[0, :, :],
                                        )
                                T.set_flag("MTE2", "V", 0)
                                if tile >= 1:
                                    T.wait_flag("V", "MTE2", 1)
                                if deqf16:
                                    T.evaluate(
                                        _load_f16(
                                            cube_workspace,
                                            raw_pp,
                                            ws_slot * 2 + vid,
                                            (64 << 16) + 64,
                                            64,
                                        )
                                    )
                                else:
                                    if tile % 2 == 0:
                                        T.copy(
                                            cube_workspace[cid * 2, row0 + 64 : row0 + 128, 0:128],
                                            raw_pp[1, :, :],
                                        )
                                    else:
                                        T.copy(
                                            cube_workspace[
                                                cid * 2 + 1, row0 + 64 : row0 + 128, 0:128
                                            ],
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

                                T.wait_flag("MTE2", "V", 0)
                                T.tile.cast(
                                    ks_tile,
                                    ks_chunk_half[tile * tile_s : (tile + 1) * tile_s],
                                    "CAST_NONE",
                                    tile_s,
                                )
                                if deqf16:
                                    T.tile.cast(acc, raw_pp[0, :, :], "CAST_NONE", 64 * tile_s)
                                else:
                                    T.tile.cast(acc, raw_pp[0, :, :], "CAST_RINT", 64 * tile_s)
                                if tile + 1 < n_tiles:
                                    T.set_flag("V", "MTE2", 0)
                                T.pipe_barrier("V")
                                if not deqf16:
                                    T.tile.max(acc, acc, 0.0)
                                    T.pipe_barrier("V")
                                T.evaluate(
                                    tvm.tir.call_intrin(
                                        "handle",
                                        tvm.ir.Op.get("tl.ascend_mma"),
                                        "orinfer_mul_qs_64x128_vec",
                                        acc.access_ptr("rw"),
                                        qs_exp.access_ptr("r"),
                                        qs_exp.access_ptr("r"),
                                        0,
                                        0,
                                    )
                                )
                                T.wait_flag("MTE2", "V", 1)
                                if deqf16:
                                    T.tile.cast(dots, raw_pp[1, :, :], "CAST_NONE", 64 * tile_s)
                                else:
                                    T.tile.cast(dots, raw_pp[1, :, :], "CAST_RINT", 64 * tile_s)
                                if tile + 1 < n_tiles:
                                    T.set_flag("V", "MTE2", 1)
                                T.pipe_barrier("V")
                                if not deqf16:
                                    T.tile.max(dots, dots, 0.0)
                                    T.pipe_barrier("V")
                                T.evaluate(
                                    tvm.tir.call_intrin(
                                        "handle",
                                        tvm.ir.Op.get("tl.ascend_mma"),
                                        "orinfer_mul_qs_64x128_vec",
                                        dots.access_ptr("rw"),
                                        qs_exp.access_ptr("r"),
                                        qs_exp.access_ptr("r"),
                                        4096,
                                        0,
                                    )
                                )
                                T.tile.add(acc, acc, dots)
                                T.pipe_barrier("V")
                                T.tile.add(acc_h[0:8, :], acc_h[0:8, :], acc_h[8:16, :])
                                T.pipe_barrier("V")
                                T.tile.add(acc_h[0:4, :], acc_h[0:4, :], acc_h[4:8, :])
                                T.pipe_barrier("V")
                                T.tile.add(acc_h[0:2, :], acc_h[0:2, :], acc_h[2:4, :])
                                T.pipe_barrier("V")
                                T.tile.add(total_h[0, :], acc_h[0, :], acc_h[1, :])
                                T.pipe_barrier("V")
                                st_off = in_blk * tile_s
                                for r_i in T.unroll(vector_rows):
                                    T.tile.mul(
                                        scores_stage[sbuf, r_i, st_off : st_off + tile_s],
                                        total[r_i, :],
                                        ks_tile,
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
                                ws_slot = cid * 2 + (tile % 2)
                                if in_blk == 0 and blk >= 2:
                                    if sbuf == 0:
                                        T.wait_flag("MTE3", "V", 4)
                                    else:
                                        T.wait_flag("MTE3", "V", 5)
                                T.tile.cast(
                                    ks_tile,
                                    ks_chunk_half[tile * tile_s : (tile + 1) * tile_s],
                                    "CAST_NONE",
                                    tile_s,
                                )
                                T.pipe_barrier("V")
                                for r_i in T.serial(my_rows):
                                    if deqf16:
                                        T.evaluate(
                                            _load_f16(
                                                cube_workspace,
                                                raw_pp,
                                                ws_slot * 2 + vid,
                                                r_i * heads,
                                                heads,
                                            )
                                        )
                                    else:
                                        if tile % 2 == 0:
                                            T.copy(
                                                cube_workspace[
                                                    cid * 2,
                                                    row0 + r_i * heads : row0 + (r_i + 1) * heads,
                                                    0:128,
                                                ],
                                                raw_pp[0, :heads, :],
                                            )
                                        else:
                                            T.copy(
                                                cube_workspace[
                                                    cid * 2 + 1,
                                                    row0 + r_i * heads : row0 + (r_i + 1) * heads,
                                                    0:128,
                                                ],
                                                raw_pp[0, :heads, :],
                                            )
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                    if deqf16:
                                        T.tile.cast(
                                            acc[:heads, :],
                                            raw_pp[0, :heads, :],
                                            "CAST_NONE",
                                            heads * tile_s,
                                        )
                                    else:
                                        T.tile.cast(
                                            acc[:heads, :],
                                            raw_pp[0, :heads, :],
                                            "CAST_RINT",
                                            heads * tile_s,
                                        )
                                    T.set_flag("V", "MTE2", 0)
                                    T.wait_flag("V", "MTE2", 0)
                                    T.pipe_barrier("V")
                                    if not deqf16:
                                        T.tile.max(acc[:heads, :], acc[:heads, :], 0.0)
                                        T.pipe_barrier("V")
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            "orinfer_mul_qs_64x128_vec",
                                            acc.access_ptr("rw"),
                                            qs_exp.access_ptr("r"),
                                            qs_exp.access_ptr("r"),
                                            r_i * heads * lanes,
                                            0,
                                        )
                                    )
                                    T.tile.add(acc[0:16, :], acc[0:16, :], acc[16:32, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(acc[0:8, :], acc[0:8, :], acc[8:16, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(acc[0:4, :], acc[0:4, :], acc[4:8, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(acc[0:2, :], acc[0:2, :], acc[2:4, :])
                                    T.pipe_barrier("V")
                                    T.tile.add(acc[0:1, :], acc[0:1, :], acc[1:2, :])
                                    T.pipe_barrier("V")
                                    st_off = in_blk * tile_s
                                    T.tile.mul(
                                        scores_stage[sbuf, r_i, st_off : st_off + tile_s],
                                        acc[0, :],
                                        ks_tile,
                                    )
                                    T.pipe_barrier("V")
                                if tile % 2 == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)
                                if in_blk == stage_tiles - 1 or tile == n_tiles - 1:
                                    if sbuf == 0:
                                        T.set_flag("V", "MTE3", 4)
                                        T.wait_flag("V", "MTE3", 4)
                                    else:
                                        T.set_flag("V", "MTE3", 5)
                                        T.wait_flag("V", "MTE3", 5)
                                    for r_i in T.serial(my_rows):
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
                            else:
                                if tile % 2 == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)

                        if n_tiles > 0:
                            T.pipe_barrier("ALL")
                        if valid_keys > 0 and my_rows > 0:
                            if row_ends[0] - start < block:
                                T.tile.createvecindex(positions, T.float32(0.0))
                                T.pipe_barrier("V")
                            T.copy(score_workspace[cid, vid * vector_rows, :], x_pp[0, :])
                            T.set_flag("MTE2", "V", 6)

                        for r_i in T.serial(my_rows):
                            row = my_base + r_i
                            valid = T.min(block, T.max(0, row_ends[r_i] - start))
                            pbuf = r_i % 2
                            if valid_keys > 0 and r_i + 1 < my_rows:
                                if (r_i + 1) % 2 == 0:
                                    T.wait_flag("V", "MTE2", 6)
                                    T.copy(
                                        score_workspace[cid, vid * vector_rows + r_i + 1, :],
                                        x_pp[0, :],
                                    )
                                    T.set_flag("MTE2", "V", 6)
                                else:
                                    if r_i >= 1:
                                        T.wait_flag("V", "MTE2", 7)
                                    T.copy(
                                        score_workspace[cid, vid * vector_rows + r_i + 1, :],
                                        x_pp[1, :],
                                    )
                                    T.set_flag("MTE2", "V", 7)
                            if valid > 0:
                                if pbuf == 0:
                                    T.wait_flag("MTE2", "V", 6)
                                else:
                                    T.wait_flag("MTE2", "V", 7)
                                if valid < block:
                                    T.tile.compare(mask, positions, T.cast(valid, "float32"), "LT")
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        x_pp[pbuf, :],
                                        mask,
                                        x_pp[pbuf, :],
                                        -T.infinity("float32"),
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.pipe_barrier("V")
                                if emit_block_scores:
                                    if pbuf == 0:
                                        T.reduce_max(x_blocks[0, :, :], block_maxima, dim=1)
                                    else:
                                        T.reduce_max(x_blocks[1, :, :], block_maxima, dim=1)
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
                                T.evaluate(
                                    tvm.tir.call_intrin(
                                        "handle",
                                        tvm.ir.Op.get("tl.ascend_mma"),
                                        "orinfer_topk512_from_i32tmp",
                                        pairs_pp.access_ptr("rw"),
                                        x_pp.access_ptr("r"),
                                        phase.access_ptr("rw"),
                                        pbuf * 65536 + valid,
                                        start,
                                    )
                                )
                                if r_i + 2 < my_rows:
                                    if pbuf == 0:
                                        T.set_flag("V", "MTE2", 6)
                                    else:
                                        T.set_flag("V", "MTE2", 7)
                                if pbuf == 0:
                                    T.set_flag("V", "MTE3", 2)
                                    T.wait_flag("V", "MTE3", 2)
                                    T.copy(pairs_pp[0, :], candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 2)
                                else:
                                    T.set_flag("V", "MTE3", 3)
                                    T.wait_flag("V", "MTE3", 3)
                                    T.copy(pairs_pp[1, :], candidates[row, chunk, : 2 * selected])
                                    if r_i + 2 < my_rows:
                                        T.set_flag("MTE3", "V", 3)
                            else:
                                if valid_keys > 0:
                                    if pbuf == 0:
                                        T.wait_flag("MTE2", "V", 6)
                                        if r_i + 2 < my_rows:
                                            T.set_flag("V", "MTE2", 6)
                                    else:
                                        T.wait_flag("MTE2", "V", 7)
                                        if r_i + 2 < my_rows:
                                            T.set_flag("V", "MTE2", 7)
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
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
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
    deqf16=False,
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
            deqf16=deqf16,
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
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
            ],
        )
    )


def _causal_topk_candidate_pair_fast(
    rows,
    length,
    tile_s=128,
    candidate_blocks=2048,
    candidate_block_size=8,
    chunk_size=1024,
    workspace_slots=640,
):
    """100% bit-exact chunk-pair even/odd AIV candidate indexer (1 cross-sync per chunk-pair, zero score_workspace)."""
    from tilelang import tvm
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    score_length = min(length, candidate_blocks * candidate_block_size)
    chunks = (score_length + block - 1) // block
    tiles_per_chunk = block // tile_s  # 8
    blocks_per_chunk = block // candidate_block_size  # 128
    blocks_per_tile = tile_s // candidate_block_size  # 16
    factor = dimension**-0.5 * heads**-0.5
    sub_batch = tiles_per_chunk if workspace_slots >= 640 else (tiles_per_chunk // 2)
    n_sub_batches = tiles_per_chunk // sub_batch

    def _mma(a_l1, b_l1, c_l0):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_mma_pipe<int8_t, int32_t, {heads}, {tile_s}, {dimension}, 64, 1>",
            a_l1.access_ptr("r"),
            b_l1.access_ptr("r"),
            c_l0.access_ptr("rw"),
            0,
            0,
        )

    @T.macro
    def _load_b_tile(keys_t, indices_t, row_idx, col_start, live_len, b_dst, part_v, run_v):
        if live_len <= score_length:
            valid = T.min(tile_s, length - col_start)
            T.copy(keys_t[col_start : col_start + valid, :], b_dst[:valid, :])
        else:
            b0 = col_start // candidate_block_size
            part_v = 0
            while part_v < blocks_per_tile:
                id0 = indices_t[row_idx, 8 + b0 + part_v]
                p0 = id0 * candidate_block_size
                if p0 >= 0 and p0 < length:
                    run_v = 1
                    while (
                        part_v + run_v < blocks_per_tile
                        and indices_t[row_idx, 8 + b0 + part_v + run_v] == id0 + run_v
                        and (id0 + run_v) * candidate_block_size < length
                    ):
                        run_v = run_v + 1
                    n_keys = run_v * candidate_block_size
                    T.copy(
                        keys_t[p0 : p0 + n_keys, :],
                        b_dst[
                            part_v * candidate_block_size : part_v * candidate_block_size + n_keys,
                            :,
                        ],
                    )
                    part_v = part_v + run_v
                else:
                    part_v = part_v + 1

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        query_scale: T.Tensor((rows, heads), "float16"),
        keys: T.Tensor((length, dimension), "int8"),
        key_scale: T.Tensor((length,), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        indices: T.Tensor((rows, candidate_blocks + 8), "int32"),
        candidates: T.Tensor((rows, chunks, 2 * selected), "float32"),
        cube_workspace: T.Tensor((workspace_slots, heads, tile_s), "int32"),
        score_workspace: T.Tensor((slots, 1, block), "float32"),
    ):
        with T.Kernel(T.min(slots, rows * chunks), is_npu=True) as (cid, vid):
            work_slots = T.min(20, rows * chunks)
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
                total_work = rows * live_chunks
                base_work = (total_work * cid) // work_slots
                end_work = (total_work * (cid + 1)) // work_slots
                n_my = end_work - base_work
                n_pairs = T.ceildiv(n_my, 2)

                with T.Scope("C"):
                    a = T.alloc_L1((heads, dimension), "int8")
                    b0 = T.alloc_L1((tile_s, dimension), "int8")
                    b1 = T.alloc_L1((tile_s, dimension), "int8")
                    c0 = T.alloc_L0C((heads, tile_s), "int32")
                    c1 = T.alloc_L0C((heads, tile_s), "int32")
                    prev_row = T.alloc_var("int32", -1)
                    part_v = T.alloc_var("int32", 0)
                    run_v = T.alloc_var("int32", 1)
                    g_seq = T.alloc_var("int32", 0)
                    prev_row = -1
                    g_seq = 0

                    for pair_i in T.serial(n_pairs):
                        for sb in T.serial(n_sub_batches):
                            pp = g_seq % 2
                            if g_seq >= 2:
                                if pp == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            t_lo = sb * sub_batch
                            for sub in T.serial(2):
                                it = pair_i * 2 + sub
                                if it < n_my:
                                    logical = base_work + it
                                    first = logical // live_chunks
                                    chunk = logical % live_chunks
                                    start = chunk * block
                                    live = indices[first, 0]
                                    valid_keys = T.min(
                                        block, T.max(0, T.min(score_length, live) - start)
                                    )
                                    n_tiles = T.ceildiv(valid_keys, tile_s)
                                    t_cnt = T.max(0, T.min(sub_batch, n_tiles - t_lo))
                                    if t_cnt > 0:
                                        if first != prev_row:
                                            if prev_row >= 0:
                                                T.set_flag("MTE1", "MTE2", 4)
                                                T.wait_flag("MTE1", "MTE2", 4)
                                            T.copy(query[first * heads : (first + 1) * heads, :], a)
                                            prev_row = first
                                        _load_b_tile(
                                            keys,
                                            indices,
                                            first,
                                            start + t_lo * tile_s,
                                            live,
                                            b0,
                                            part_v,
                                            run_v,
                                        )
                                        T.set_flag("MTE2", "MTE1", 0)
                                    ws_base = ((cid * 2 + pp) * 2 + sub) * sub_batch
                                    for tk in T.serial(t_cnt):
                                        tile = t_lo + tk
                                        if tk + 1 < t_cnt:
                                            ncol = start + (tile + 1) * tile_s
                                            if (tk + 1) % 2 == 0:
                                                T.wait_flag("MTE1", "MTE2", 0)
                                                _load_b_tile(
                                                    keys,
                                                    indices,
                                                    first,
                                                    ncol,
                                                    live,
                                                    b0,
                                                    part_v,
                                                    run_v,
                                                )
                                                T.set_flag("MTE2", "MTE1", 0)
                                            else:
                                                if tk >= 1:
                                                    T.wait_flag("MTE1", "MTE2", 1)
                                                _load_b_tile(
                                                    keys,
                                                    indices,
                                                    first,
                                                    ncol,
                                                    live,
                                                    b1,
                                                    part_v,
                                                    run_v,
                                                )
                                                T.set_flag("MTE2", "MTE1", 1)
                                        if tk >= 2:
                                            if tk % 2 == 0:
                                                T.wait_flag("FIX", "M", 2)
                                            else:
                                                T.wait_flag("FIX", "M", 3)
                                        if tk % 2 == 0:
                                            T.wait_flag("MTE2", "MTE1", 0)
                                            T.evaluate(_mma(a, b0, c0))
                                            if tk + 2 < t_cnt:
                                                T.set_flag("MTE1", "MTE2", 0)
                                            T.set_flag("M", "FIX", 2)
                                        else:
                                            T.wait_flag("MTE2", "MTE1", 1)
                                            T.evaluate(_mma(a, b1, c1))
                                            if tk + 2 < t_cnt:
                                                T.set_flag("MTE1", "MTE2", 1)
                                            T.set_flag("M", "FIX", 3)
                                        if tk >= 1:
                                            pt = tk - 1
                                            if pt % 2 == 0:
                                                T.wait_flag("M", "FIX", 2)
                                                T.copy(c0, cube_workspace[ws_base + pt, :, :])
                                                if tk + 1 < t_cnt:
                                                    T.set_flag("FIX", "M", 2)
                                            else:
                                                T.wait_flag("M", "FIX", 3)
                                                T.copy(c1, cube_workspace[ws_base + pt, :, :])
                                                if tk + 1 < t_cnt:
                                                    T.set_flag("FIX", "M", 3)
                                    if t_cnt > 0:
                                        lt = t_cnt - 1
                                        if lt % 2 == 0:
                                            T.wait_flag("M", "FIX", 2)
                                            T.copy(c0, cube_workspace[ws_base + lt, :, :])
                                        else:
                                            T.wait_flag("M", "FIX", 3)
                                            T.copy(c1, cube_workspace[ws_base + lt, :, :])
                                        T.pipe_barrier("ALL")
                            if pp == 0:
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.set_cross_flag("FIX", 2)
                            g_seq = g_seq + 1
                    if g_seq >= 2:
                        T.wait_cross_flag(1)
                        T.wait_cross_flag(3)
                    elif g_seq == 1:
                        T.wait_cross_flag(1)

                with T.Scope("V"):
                    tmp_topk = T.alloc_ub((10240,), "int32")
                    raw_pp = _contiguous_view(tmp_topk, (2, heads, tile_s))
                    dots = T.alloc_ub((heads, tile_s), "float32")
                    qs_half = T.alloc_ub((heads,), "float16")
                    qs = T.alloc_ub((heads,), "float32")
                    w_bf = T.alloc_ub((heads,), "bfloat16")
                    w_half = T.alloc_ub((heads,), "float16")
                    w = T.alloc_ub((heads,), "float32")
                    ks_pad_all = T.alloc_ub((tiles_per_chunk, blocks_per_tile, 16), "float16")
                    ks_pad_f_all = T.alloc_ub((tiles_per_chunk, tile_s * 2), "float32")
                    ks_chunk_h = T.alloc_ub((block,), "float16")
                    ks_all = T.alloc_ub((tiles_per_chunk, tile_s), "float32")
                    blk_ids = T.alloc_ub((blocks_per_chunk,), "int32")
                    x = T.alloc_ub((block,), "float32")
                    pairs = T.alloc_ub((2 * selected,), "float32")
                    empty_pairs = T.alloc_ub((2 * selected,), "float32")

                    spos = T.alloc_ub((tile_s,), "float32")
                    soff_f = T.alloc_ub((tile_s,), "float32")
                    soff_i = T.alloc_ub((tile_s,), "int32")
                    scale_gather_idx = T.alloc_ub((tile_s,), "uint32")
                    T.tile.createvecindex(spos, T.float32(0.0))
                    T.pipe_barrier("V")
                    T.tile.mul(soff_f, spos, T.float32(1.0 / float(candidate_block_size)))
                    T.pipe_barrier("V")
                    T.tile.cast(soff_i, soff_f, "CAST_FLOOR", tile_s)
                    T.pipe_barrier("V")
                    T.tile.cast(soff_f, soff_i, "CAST_NONE", tile_s)
                    T.pipe_barrier("V")
                    T.tile.mul(soff_f, soff_f, T.float32(float(candidate_block_size)))
                    T.pipe_barrier("V")
                    T.tile.add(spos, spos, soff_f)
                    T.pipe_barrier("V")
                    T.tile.mul(spos, spos, T.float32(4.0))
                    T.pipe_barrier("V")
                    T.tile.cast(soff_i, spos, "CAST_RINT", tile_s)
                    T.pipe_barrier("V")
                    T.reinterpretcast(scale_gather_idx, soff_i, "uint32_t")

                    T.tile.fill(empty_pairs, -T.infinity("float32"))
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for k_i in T.serial(selected):
                        empty_pairs[k_i * 2 + 1] = -1.0
                    T.set_flag("S", "MTE3", 0)
                    T.wait_flag("S", "MTE3", 0)
                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        r_c = flat // T.max(1, chunks - live_chunks)
                        ch_c = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(empty_pairs, candidates[r_c, ch_c, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

                    prev_vrow = T.alloc_var("int32", -1)
                    vg_seq = T.alloc_var("int32", 0)
                    prev_vrow = -1
                    vg_seq = 0
                    for pair_i in T.serial(n_pairs):
                        it = pair_i * 2 + vid
                        has_work = it < n_my
                        first = (base_work + it) // live_chunks
                        chunk = (base_work + it) % live_chunks
                        start = chunk * block
                        live = T.if_then_else(has_work, indices[first, 0], 0)
                        valid_keys = T.if_then_else(
                            has_work,
                            T.min(block, T.max(0, T.min(score_length, live) - start)),
                            0,
                        )
                        n_tiles = T.ceildiv(valid_keys, tile_s)

                        if has_work and n_tiles > 0:
                            if first != prev_vrow:
                                if prev_vrow >= 0:
                                    T.set_flag("V", "MTE2", 4)
                                    T.wait_flag("V", "MTE2", 4)
                                T.copy(query_scale[first, :], qs_half)
                                T.copy(weights[first, :], w_bf)
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                T.tile.cast(qs, qs_half, "CAST_NONE", heads)
                                T.tile.cast(w, w_bf, "CAST_NONE", heads)
                                T.pipe_barrier("V")
                                T.tile.mul(w, w, factor)
                                T.pipe_barrier("V")
                                T.tile.cast(w_half, w, "CAST_RINT", heads)
                                T.pipe_barrier("V")
                                T.tile.cast(w, w_half, "CAST_NONE", heads)
                                T.pipe_barrier("V")
                                T.tile.mul(qs, qs, w)
                                T.set_flag("V", "S", 4)
                                T.wait_flag("V", "S", 4)
                                prev_vrow = first

                            T.copy(
                                indices[
                                    first,
                                    8 + start // candidate_block_size : 8
                                    + start // candidate_block_size
                                    + blocks_per_chunk,
                                ],
                                blk_ids,
                            )
                            if live <= score_length:
                                T.set_flag("V", "MTE2", 4)
                                T.wait_flag("V", "MTE2", 4)
                                T.copy(
                                    key_scale[start : start + valid_keys], ks_chunk_h[:valid_keys]
                                )
                                T.set_flag("MTE2", "S", 4)
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                for t_i in T.serial(n_tiles):
                                    T.tile.cast(
                                        ks_all[t_i, :],
                                        ks_chunk_h[t_i * tile_s : (t_i + 1) * tile_s],
                                        "CAST_NONE",
                                        tile_s,
                                    )
                                T.wait_flag("MTE2", "S", 4)
                            else:
                                T.tile.fill(ks_pad_all, 0.0)
                                T.set_flag("MTE2", "S", 4)
                                T.set_flag("V", "MTE2", 4)
                                T.wait_flag("MTE2", "S", 4)
                                T.wait_flag("V", "MTE2", 4)
                                for t_i in T.serial(n_tiles):
                                    blk_base = t_i * blocks_per_tile
                                    for part in T.serial(blocks_per_tile):
                                        ks_pos = blk_ids[blk_base + part] * candidate_block_size
                                        if ks_pos >= 0 and ks_pos < length:
                                            T.copy(
                                                key_scale[ks_pos : ks_pos + candidate_block_size],
                                                ks_pad_all[t_i, part, :candidate_block_size],
                                            )
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                T.tile.cast(
                                    ks_pad_f_all,
                                    ks_pad_all,
                                    "CAST_NONE",
                                    tiles_per_chunk * tile_s * 2,
                                )
                                T.pipe_barrier("V")
                                for t_i in T.serial(n_tiles):
                                    T.tile.gather(
                                        ks_all[t_i, :],
                                        ks_pad_f_all[t_i, :],
                                        scale_gather_idx,
                                        0,
                                    )
                                T.pipe_barrier("V")

                        for sb in T.serial(n_sub_batches):
                            pp = vg_seq % 2
                            if pp == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            t_lo = sb * sub_batch
                            t_cnt = T.if_then_else(
                                has_work, T.max(0, T.min(sub_batch, n_tiles - t_lo)), 0
                            )
                            ws_base = ((cid * 2 + pp) * 2 + vid) * sub_batch
                            if t_cnt > 0:
                                T.copy(cube_workspace[ws_base, :, :], raw_pp[0, :, :])
                                T.set_flag("MTE2", "V", 0)
                                for tk in T.serial(t_cnt):
                                    tile = t_lo + tk
                                    tbuf = tk % 2
                                    if tk + 1 < t_cnt:
                                        ntbuf = (tk + 1) % 2
                                        if tk >= 1:
                                            if ntbuf == 0:
                                                T.wait_flag("V", "MTE2", 0)
                                            else:
                                                T.wait_flag("V", "MTE2", 1)
                                        T.copy(
                                            cube_workspace[ws_base + tk + 1, :, :],
                                            raw_pp[ntbuf, :, :],
                                        )
                                        if ntbuf == 0:
                                            T.set_flag("MTE2", "V", 0)
                                        else:
                                            T.set_flag("MTE2", "V", 1)
                                    else:
                                        if pp == 0:
                                            T.set_cross_flag("MTE2", 1)
                                        else:
                                            T.set_cross_flag("MTE2", 3)
                                    if tbuf == 0:
                                        T.wait_flag("MTE2", "V", 0)
                                    else:
                                        T.wait_flag("MTE2", "V", 1)
                                    T.tile.cast(
                                        dots, raw_pp[tbuf, :, :], "CAST_RINT", heads * tile_s
                                    )
                                    if tk + 2 < t_cnt:
                                        if tbuf == 0:
                                            T.set_flag("V", "MTE2", 0)
                                        else:
                                            T.set_flag("V", "MTE2", 1)
                                    T.pipe_barrier("V")
                                    T.tile.relu(dots, dots)
                                    T.pipe_barrier("V")
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            "orinfer_weighted_sum_32x128_to_x",
                                            dots.access_ptr("rw"),
                                            qs.access_ptr("r"),
                                            x.access_ptr("w"),
                                            tile * tile_s,
                                            0,
                                        )
                                    )
                                    T.tile.mul(
                                        x[tile * tile_s : (tile + 1) * tile_s],
                                        x[tile * tile_s : (tile + 1) * tile_s],
                                        ks_all[tile, :],
                                    )
                                    T.pipe_barrier("V")
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            "orinfer_mask_cand128",
                                            x.access_ptr("rw"),
                                            blk_ids.access_ptr("r"),
                                            x.access_ptr("r"),
                                            tile * 65536 + tile * blocks_per_tile,
                                            live,
                                        )
                                    )
                                T.set_flag("V", "MTE2", 0)
                                T.wait_flag("V", "MTE2", 0)
                            else:
                                if pp == 0:
                                    T.set_cross_flag("MTE2", 1)
                                else:
                                    T.set_cross_flag("MTE2", 3)
                            vg_seq = vg_seq + 1

                        if has_work:
                            if valid_keys > 0:
                                T.evaluate(
                                    tvm.tir.call_intrin(
                                        "handle",
                                        tvm.ir.Op.get("tl.ascend_mma"),
                                        "orinfer_topk512_cand1024",
                                        pairs.access_ptr("w"),
                                        x.access_ptr("rw"),
                                        tmp_topk.access_ptr("rw"),
                                        valid_keys,
                                        start,
                                    )
                                )
                                T.set_flag("V", "MTE3", 2)
                                T.wait_flag("V", "MTE3", 2)
                                T.copy(pairs, candidates[first, chunk, :])
                                T.set_flag("MTE3", "V", 2)
                                T.wait_flag("MTE3", "V", 2)
                            else:
                                T.copy(empty_pairs, candidates[first, chunk, :])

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
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
            ],
        )
    )


def _causal_topk_candidate_fast(
    rows,
    length,
    tile_s=128,
    candidate_blocks=2048,
    candidate_block_size=8,
    chunk_size=1024,
    workspace_slots=64,
):
    """Explicit-sync dual-L1/L0C Cube + hoisted-scale 2-buf Vector + overlapped TopK512 candidate indexer."""
    if workspace_slots >= 320:
        return _causal_topk_candidate_pair_fast(
            rows,
            length,
            tile_s=tile_s,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            chunk_size=chunk_size,
            workspace_slots=workspace_slots,
        )
    from tilelang import tvm
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension, block, selected, slots = 32, 128, chunk_size, 512, 64
    score_length = min(length, candidate_blocks * candidate_block_size)
    chunks, lanes = (score_length + block - 1) // block, tile_s // 2
    factor = dimension**-0.5 * heads**-0.5
    blocks_per_tile = tile_s // candidate_block_size
    blocks_per_half = lanes // candidate_block_size
    blocks_per_chunk = block // candidate_block_size
    tiles_per_chunk = block // tile_s

    def _mma(a_l1, b_l1, c_l0):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            f"orinfer_mma_pipe<int8_t, int32_t, {heads}, {tile_s}, {dimension}, 64, 1>",
            a_l1.access_ptr("r"),
            b_l1.access_ptr("r"),
            c_l0.access_ptr("rw"),
            0,
            0,
        )

    def _wsum(dots_ub, qs_ub, total_ub, tbuf):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            "orinfer_weighted_sum_32x64",
            dots_ub.access_ptr("rw"),
            qs_ub.access_ptr("r"),
            total_ub.access_ptr("w"),
            tbuf,
            0,
        )

    def _mask_cand64(total_ub, blk_ids_ub, blk_base_and_tbuf, live):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            "orinfer_mask_cand64",
            total_ub.access_ptr("rw"),
            blk_ids_ub.access_ptr("r"),
            total_ub.access_ptr("rw"),
            blk_base_and_tbuf,
            live,
        )

    def _topk_cand1024(pairs_ub, x_ub, tmp_ub, valid, start):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.ascend_mma"),
            "orinfer_topk512_cand1024",
            pairs_ub.access_ptr("w"),
            x_ub.access_ptr("r"),
            tmp_ub.access_ptr("rw"),
            valid,
            start,
        )

    @T.macro
    def _load_b_tile(keys, indices, first, col, live, b_dst):
        if live <= score_length:
            nv = T.min(tile_s, score_length - col)
            T.copy(keys[col : col + nv, :], b_dst[:nv, :])
        else:
            base_b = 8 + col // candidate_block_size
            for pair in T.serial(blocks_per_tile // 2):
                b_i0 = indices[first, base_b + pair * 2]
                b_i1 = indices[first, base_b + pair * 2 + 1]
                if b_i0 >= 0 and b_i1 == b_i0 + 1 and (b_i0 + 2) * candidate_block_size <= length:
                    T.copy(
                        keys[
                            b_i0 * candidate_block_size : (b_i0 + 2) * candidate_block_size,
                            :,
                        ],
                        b_dst[
                            pair * (2 * candidate_block_size) : (pair + 1)
                            * (2 * candidate_block_size),
                            :,
                        ],
                    )
                else:
                    sk0 = T.max(0, b_i0 * candidate_block_size)
                    sk1 = T.max(0, b_i1 * candidate_block_size)
                    T.copy(
                        keys[sk0 : sk0 + candidate_block_size, :],
                        b_dst[
                            pair * (2 * candidate_block_size) : pair * (2 * candidate_block_size)
                            + candidate_block_size,
                            :,
                        ],
                    )
                    T.copy(
                        keys[sk1 : sk1 + candidate_block_size, :],
                        b_dst[
                            pair * (2 * candidate_block_size) + candidate_block_size : (pair + 1)
                            * (2 * candidate_block_size),
                            :,
                        ],
                    )

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "int8"),
        query_scale: T.Tensor((rows, heads), "float16"),
        keys: T.Tensor((length, dimension), "int8"),
        key_scale: T.Tensor((length,), "float16"),
        weights: T.Tensor((rows, heads), "bfloat16"),
        indices: T.Tensor((rows, candidate_blocks + 8), "int32"),
        candidates: T.Tensor((rows, chunks, 2 * selected), "float32"),
        cube_workspace: T.Tensor((slots, heads, tile_s), "int32"),
        score_workspace: T.Tensor((slots, 1, block), "float32"),
    ):
        with T.Kernel(T.min(slots, rows * chunks), is_npu=True) as (cid, vid):
            work_slots = T.min(20, rows * chunks)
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
                total_work = rows * live_chunks
                base_work = (total_work * cid) // work_slots
                end_work = (total_work * (cid + 1)) // work_slots
                n_my = end_work - base_work

                with T.Scope("C"):
                    a = T.alloc_L1((heads, dimension), "int8")
                    b0 = T.alloc_L1((tile_s, dimension), "int8")
                    b1 = T.alloc_L1((tile_s, dimension), "int8")
                    c0 = T.alloc_L0C((heads, tile_s), "int32")
                    c1 = T.alloc_L0C((heads, tile_s), "int32")
                    prev_row = T.alloc_var("int32", -1)

                    for it in T.serial(n_my):
                        logical = base_work + it
                        first = logical // live_chunks
                        chunk = logical % live_chunks
                        start = chunk * block
                        live = indices[first, 0]
                        valid_keys = T.min(block, T.max(0, T.min(score_length, live) - start))
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        if n_tiles > 0:
                            if first != prev_row:
                                if prev_row >= 0:
                                    T.set_flag("MTE1", "MTE2", 4)
                                    T.wait_flag("MTE1", "MTE2", 4)
                                T.copy(query[first * heads : (first + 1) * heads, :], a)
                                prev_row = first
                            _load_b_tile(keys, indices, first, start, live, b0)
                            T.set_flag("MTE2", "MTE1", 0)
                        for tile in T.serial(n_tiles):
                            if tile + 1 < n_tiles:
                                ncol = start + (tile + 1) * tile_s
                                if (tile + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 0)
                                    _load_b_tile(keys, indices, first, ncol, live, b0)
                                    T.set_flag("MTE2", "MTE1", 0)
                                else:
                                    if tile >= 1:
                                        T.wait_flag("MTE1", "MTE2", 1)
                                    _load_b_tile(keys, indices, first, ncol, live, b1)
                                    T.set_flag("MTE2", "MTE1", 1)
                            if tile >= 2:
                                if tile % 2 == 0:
                                    T.wait_flag("FIX", "M", 2)
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_flag("FIX", "M", 3)
                                    T.wait_cross_flag(3)
                            ws_slot = cid * 2 + (tile % 2)
                            if tile % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 0)
                                T.evaluate(_mma(a, b0, c0))
                                if tile + 2 < n_tiles:
                                    T.set_flag("MTE1", "MTE2", 0)
                                T.set_flag("M", "FIX", 2)
                                T.wait_flag("M", "FIX", 2)
                                T.copy(c0, cube_workspace[ws_slot, :, :])
                                if tile + 2 < n_tiles:
                                    T.set_flag("FIX", "M", 2)
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.wait_flag("MTE2", "MTE1", 1)
                                T.evaluate(_mma(a, b1, c1))
                                if tile + 2 < n_tiles:
                                    T.set_flag("MTE1", "MTE2", 1)
                                T.set_flag("M", "FIX", 3)
                                T.wait_flag("M", "FIX", 3)
                                T.copy(c1, cube_workspace[ws_slot, :, :])
                                if tile + 2 < n_tiles:
                                    T.set_flag("FIX", "M", 3)
                                T.set_cross_flag("FIX", 2)
                        if n_tiles >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif n_tiles == 1:
                            T.wait_cross_flag(1)
                        if n_tiles > 0:
                            T.set_flag("MTE1", "MTE2", 5)
                            T.wait_flag("MTE1", "MTE2", 5)
                            T.set_flag("FIX", "M", 5)
                            T.wait_flag("FIX", "M", 5)
                        if it >= 1:
                            T.wait_cross_flag(5)
                        T.set_cross_flag("FIX", 4)
                    if n_my >= 1:
                        T.wait_cross_flag(5)

                with T.Scope("V"):
                    tmp_topk = T.alloc_ub((10240,), "int32")
                    raw_pp = _contiguous_view(tmp_topk, (2, heads, lanes))
                    dots = T.alloc_ub((heads, lanes), "float32")
                    qs_half = T.alloc_ub((heads,), "float16")
                    qs = T.alloc_ub((heads,), "float32")
                    w_bf = T.alloc_ub((heads,), "bfloat16")
                    w_half = T.alloc_ub((heads,), "float16")
                    w = T.alloc_ub((heads,), "float32")
                    total = T.alloc_ub((2, lanes), "float32")
                    ks_pad_all = T.alloc_ub((tiles_per_chunk, blocks_per_half, 16), "float16")
                    ks_pad_f_all = T.alloc_ub((tiles_per_chunk, lanes * 2), "float32")
                    ks_chunk_h = T.alloc_ub((block,), "float16")
                    ks_all = T.alloc_ub((tiles_per_chunk, lanes), "float32")
                    blk_ids = T.alloc_ub((blocks_per_chunk,), "int32")
                    x = T.alloc_ub((block,), "float32")
                    pairs = T.alloc_ub((2 * selected,), "float32")
                    empty_pairs = T.alloc_ub((2 * selected,), "float32")

                    spos = T.alloc_ub((lanes,), "float32")
                    soff_f = T.alloc_ub((lanes,), "float32")
                    soff_i = T.alloc_ub((lanes,), "int32")
                    scale_gather_idx = T.alloc_ub((lanes,), "uint32")
                    T.tile.createvecindex(spos, T.float32(0.0))
                    T.pipe_barrier("V")
                    T.tile.mul(soff_f, spos, T.float32(1.0 / float(candidate_block_size)))
                    T.pipe_barrier("V")
                    T.tile.cast(soff_i, soff_f, "CAST_FLOOR", lanes)
                    T.pipe_barrier("V")
                    T.tile.cast(soff_f, soff_i, "CAST_NONE", lanes)
                    T.pipe_barrier("V")
                    T.tile.mul(soff_f, soff_f, T.float32(float(candidate_block_size)))
                    T.pipe_barrier("V")
                    T.tile.add(spos, spos, soff_f)
                    T.pipe_barrier("V")
                    T.tile.mul(spos, spos, T.float32(4.0))
                    T.pipe_barrier("V")
                    T.tile.cast(soff_i, spos, "CAST_RINT", lanes)
                    T.pipe_barrier("V")
                    T.reinterpretcast(scale_gather_idx, soff_i, "uint32_t")

                    T.tile.fill(empty_pairs, -T.infinity("float32"))
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for k_i in T.serial(selected):
                        empty_pairs[k_i * 2 + 1] = -1.0
                    T.set_flag("S", "MTE3", 0)
                    T.wait_flag("S", "MTE3", 0)
                    for item in T.serial(
                        T.ceildiv(rows * (chunks - live_chunks) - cid * 2 - vid, work_slots * 2)
                    ):
                        flat = cid * 2 + vid + item * work_slots * 2
                        r_c = flat // T.max(1, chunks - live_chunks)
                        ch_c = live_chunks + flat % T.max(1, chunks - live_chunks)
                        T.copy(empty_pairs, candidates[r_c, ch_c, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

                    prev_vrow = T.alloc_var("int32", -1)
                    for it in T.serial(n_my):
                        logical = base_work + it
                        first = logical // live_chunks
                        chunk = logical % live_chunks
                        start = chunk * block
                        live = indices[first, 0]
                        valid_keys = T.min(block, T.max(0, T.min(score_length, live) - start))
                        n_tiles = T.ceildiv(valid_keys, tile_s)
                        sw_slot = cid * 2 + (it % 2)

                        if n_tiles > 0:
                            if first != prev_vrow:
                                if prev_vrow >= 0:
                                    T.set_flag("V", "MTE2", 4)
                                    T.wait_flag("V", "MTE2", 4)
                                T.copy(query_scale[first, :], qs_half)
                                T.copy(weights[first, :], w_bf)
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                T.tile.cast(qs, qs_half, "CAST_NONE", heads)
                                T.tile.cast(w, w_bf, "CAST_NONE", heads)
                                T.pipe_barrier("V")
                                T.tile.mul(w, w, factor)
                                T.pipe_barrier("V")
                                T.tile.cast(w_half, w, "CAST_RINT", heads)
                                T.pipe_barrier("V")
                                T.tile.cast(w, w_half, "CAST_NONE", heads)
                                T.pipe_barrier("V")
                                T.tile.mul(qs, qs, w)
                                T.set_flag("V", "S", 4)
                                T.wait_flag("V", "S", 4)
                                prev_vrow = first

                            T.copy(
                                indices[
                                    first,
                                    8 + start // candidate_block_size : 8
                                    + start // candidate_block_size
                                    + blocks_per_chunk,
                                ],
                                blk_ids,
                            )
                            if live <= score_length:
                                T.set_flag("V", "MTE2", 4)
                                T.wait_flag("V", "MTE2", 4)
                                T.copy(
                                    key_scale[start : start + valid_keys], ks_chunk_h[:valid_keys]
                                )
                                T.set_flag("MTE2", "S", 4)
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                for t_i in T.serial(n_tiles):
                                    T.tile.cast(
                                        ks_all[t_i, :],
                                        ks_chunk_h[
                                            t_i * tile_s + vid * lanes : t_i * tile_s
                                            + vid * lanes
                                            + lanes
                                        ],
                                        "CAST_NONE",
                                        lanes,
                                    )
                                T.wait_flag("MTE2", "S", 4)
                            else:
                                T.tile.fill(ks_pad_all, 0.0)
                                T.set_flag("MTE2", "S", 4)
                                T.set_flag("V", "MTE2", 4)
                                T.wait_flag("MTE2", "S", 4)
                                T.wait_flag("V", "MTE2", 4)
                                for t_i in T.serial(n_tiles):
                                    blk_base = t_i * blocks_per_tile + vid * blocks_per_half
                                    for part in T.serial(blocks_per_half):
                                        ks_pos = blk_ids[blk_base + part] * candidate_block_size
                                        if ks_pos >= 0 and ks_pos < length:
                                            T.copy(
                                                key_scale[ks_pos : ks_pos + candidate_block_size],
                                                ks_pad_all[t_i, part, :candidate_block_size],
                                            )
                                T.set_flag("MTE2", "V", 4)
                                T.wait_flag("MTE2", "V", 4)
                                T.tile.cast(
                                    ks_pad_f_all,
                                    ks_pad_all,
                                    "CAST_NONE",
                                    tiles_per_chunk * lanes * 2,
                                )
                                T.pipe_barrier("V")
                                for t_i in T.serial(n_tiles):
                                    T.tile.gather(
                                        ks_all[t_i, :],
                                        ks_pad_f_all[t_i, :],
                                        scale_gather_idx,
                                        0,
                                    )
                                T.pipe_barrier("V")

                        my_tiles = T.ceildiv(T.max(0, valid_keys - vid * lanes), tile_s)
                        for tile in T.serial(n_tiles):
                            valid = T.min(lanes, T.max(0, valid_keys - tile * tile_s - vid * lanes))
                            ws_slot = cid * 2 + (tile % 2)
                            tbuf = tile % 2
                            if tile % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            if valid > 0:
                                if tile >= 2:
                                    if tbuf == 0:
                                        T.wait_flag("MTE3", "V", 0)
                                    else:
                                        T.wait_flag("MTE3", "V", 1)
                                if tile >= 2:
                                    if tbuf == 0:
                                        T.wait_flag("V", "MTE2", 0)
                                    else:
                                        T.wait_flag("V", "MTE2", 1)
                                T.copy(
                                    cube_workspace[ws_slot, :, vid * lanes : (vid + 1) * lanes],
                                    raw_pp[tbuf, :, :],
                                )
                                if tbuf == 0:
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                else:
                                    T.set_flag("MTE2", "V", 1)
                                    T.wait_flag("MTE2", "V", 1)
                                T.tile.cast(dots, raw_pp[tbuf, :, :], "CAST_RINT", heads * lanes)
                                if tile + 2 < my_tiles:
                                    if tbuf == 0:
                                        T.set_flag("V", "MTE2", 0)
                                    else:
                                        T.set_flag("V", "MTE2", 1)
                                T.pipe_barrier("V")
                                T.tile.relu(dots, dots)
                                T.pipe_barrier("V")
                                T.evaluate(_wsum(dots, qs, total, tbuf))
                                T.tile.mul(total[tbuf, :], total[tbuf, :], ks_all[tile, :])
                                T.pipe_barrier("V")
                                T.evaluate(
                                    _mask_cand64(
                                        total,
                                        blk_ids,
                                        (tbuf * 65536)
                                        + tile * blocks_per_tile
                                        + vid * blocks_per_half,
                                        live,
                                    )
                                )
                                if tbuf == 0:
                                    T.set_flag("V", "MTE3", 0)
                                    T.wait_flag("V", "MTE3", 0)
                                else:
                                    T.set_flag("V", "MTE3", 1)
                                    T.wait_flag("V", "MTE3", 1)
                                T.copy(
                                    total[tbuf, :valid],
                                    score_workspace[
                                        sw_slot,
                                        0,
                                        tile * tile_s + vid * lanes : tile * tile_s
                                        + vid * lanes
                                        + valid,
                                    ],
                                )
                                if tile + 2 < my_tiles:
                                    if tbuf == 0:
                                        T.set_flag("MTE3", "V", 0)
                                    else:
                                        T.set_flag("MTE3", "V", 1)
                            if tile % 2 == 0:
                                T.set_cross_flag("MTE3", 1)
                            else:
                                T.set_cross_flag("MTE3", 3)

                        if n_tiles > 0:
                            T.set_flag("MTE3", "V", 7)
                            T.wait_flag("MTE3", "V", 7)
                        T.wait_cross_flag(4)
                        if vid == 0:
                            if valid_keys > 0:
                                T.copy(score_workspace[sw_slot, 0, :valid_keys], x[:valid_keys])
                                T.set_flag("MTE2", "V", 2)
                                T.wait_flag("MTE2", "V", 2)
                                T.evaluate(_topk_cand1024(pairs, x, tmp_topk, valid_keys, start))
                                T.set_flag("V", "MTE3", 2)
                                T.wait_flag("V", "MTE3", 2)
                                T.copy(pairs, candidates[first, chunk, :])
                                T.set_flag("MTE3", "V", 2)
                                T.wait_flag("MTE3", "V", 2)
                                T.set_flag("V", "MTE2", 2)
                                T.wait_flag("V", "MTE2", 2)
                            else:
                                T.copy(empty_pairs, candidates[first, chunk, :])
                        T.set_cross_flag("MTE3", 5)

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
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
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
    deqf16=False,
    workspace_slots=64,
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
    if (
        candidate_blocks != 0
        and tile_rows == 1
        and tile_s == 128
        and chunk_size == 1024
        and candidate_block_size == 8
        and (not emit_block_scores)
        and query_group == 1
        and candidate_blocks >= (chunk_size // candidate_block_size)
        and candidate_blocks % (chunk_size // candidate_block_size) == 0
    ):
        return _causal_topk_candidate_fast(
            rows,
            length,
            tile_s=tile_s,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            chunk_size=chunk_size,
            workspace_slots=workspace_slots,
        )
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
            deqf16=deqf16,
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
                "kernels/ascend/include/cube_gemm.h",
                "kernels/ascend/include/indexer_fast.h",
            ],
        )
    )


def prepare_queries(rows, query_group=4):
    """Pack query/head rows once per owner via UB gather transpose, retaining tail rows."""
    if query_group not in (2, 4):
        raise ValueError("Indexer query groups must contain two or four rows")
    from kernels.ascend.kv_int8 import _contiguous_view

    heads, dimension = 32, 128
    u32_per_row = dimension // 4
    group_u32 = query_group * heads * u32_per_row
    group_sw = query_group * heads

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
            if cid < 20:
                aiv = cid * 2 + vid
                q_in = T.alloc_ub((query_group * heads, dimension), "int8")
                q_out = T.alloc_ub((query_group * heads, dimension), "int8")
                q_in_u32 = T.alloc_ub((group_u32,), "uint32")
                q_out_u32 = T.alloc_ub((group_u32,), "uint32")
                T.reinterpretcast(q_in_u32, _contiguous_view(q_in, (group_u32 * 4,)), "uint32_t")
                T.reinterpretcast(q_out_u32, _contiguous_view(q_out, (group_u32 * 4,)), "uint32_t")

                s_in = T.alloc_ub((query_group, heads), "float16")
                s_out = T.alloc_ub((query_group, heads), "float16")
                s_in_flat = _contiguous_view(s_in, (group_sw,))
                s_out_flat = _contiguous_view(s_out, (group_sw,))

                w_in = T.alloc_ub((query_group, heads), "bfloat16")
                w_out = T.alloc_ub((query_group, heads), "bfloat16")
                w_in_f16 = T.alloc_ub((group_sw,), "float16")
                w_out_f16 = T.alloc_ub((group_sw,), "float16")
                T.reinterpretcast(w_in_f16, _contiguous_view(w_in, (group_sw,)), "half")
                T.reinterpretcast(w_out_f16, _contiguous_view(w_out, (group_sw,)), "half")

                tf = T.alloc_ub((group_u32,), "float32")
                t1 = T.alloc_ub((group_u32,), "float32")
                t2 = T.alloc_ub((group_u32,), "float32")
                ti = T.alloc_ub((group_u32,), "int32")
                q_idx = T.alloc_ub((group_u32,), "uint32")

                sf = T.alloc_ub((group_sw,), "float32")
                st1 = T.alloc_ub((group_sw,), "float32")
                si = T.alloc_ub((group_sw,), "int32")
                sw_idx = T.alloc_ub((group_sw,), "uint32")

                full_groups = rows // query_group
                if aiv < full_groups:
                    T.tile.createvecindex(tf, T.float32(0.0))
                    T.pipe_barrier("V")
                    T.tile.mul(t1, tf, T.float32(1.0 / float(u32_per_row)))
                    T.pipe_barrier("V")
                    T.tile.cast(ti, t1, "CAST_FLOOR", group_u32)
                    T.pipe_barrier("V")
                    T.tile.cast(t1, ti, "CAST_NONE", group_u32)
                    T.pipe_barrier("V")
                    T.tile.mul(t2, t1, T.float32(float(u32_per_row)))
                    T.pipe_barrier("V")
                    T.tile.sub(tf, tf, t2)
                    T.pipe_barrier("V")
                    T.tile.mul(t2, t1, T.float32(1.0 / float(query_group)))
                    T.pipe_barrier("V")
                    T.tile.cast(ti, t2, "CAST_FLOOR", group_u32)
                    T.pipe_barrier("V")
                    T.tile.cast(t2, ti, "CAST_NONE", group_u32)
                    T.pipe_barrier("V")
                    T.tile.mul(t1, t1, T.float32(float(heads)))
                    T.pipe_barrier("V")
                    T.tile.mul(t2, t2, T.float32(float(query_group * heads - 1)))
                    T.pipe_barrier("V")
                    T.tile.sub(t1, t1, t2)
                    T.pipe_barrier("V")
                    T.tile.mul(t1, t1, T.float32(float(u32_per_row)))
                    T.pipe_barrier("V")
                    T.tile.add(t1, t1, tf)
                    T.pipe_barrier("V")
                    T.tile.mul(t1, t1, T.float32(4.0))
                    T.pipe_barrier("V")
                    T.tile.cast(ti, t1, "CAST_RINT", group_u32)
                    T.pipe_barrier("V")
                    T.reinterpretcast(q_idx, ti, "uint32_t")

                    T.tile.createvecindex(sf, T.float32(0.0))
                    T.pipe_barrier("V")
                    T.tile.mul(st1, sf, T.float32(1.0 / float(query_group)))
                    T.pipe_barrier("V")
                    T.tile.cast(si, st1, "CAST_FLOOR", group_sw)
                    T.pipe_barrier("V")
                    T.tile.cast(st1, si, "CAST_NONE", group_sw)
                    T.pipe_barrier("V")
                    T.tile.mul(sf, sf, T.float32(float(heads)))
                    T.pipe_barrier("V")
                    T.tile.mul(st1, st1, T.float32(float(query_group * heads - 1)))
                    T.pipe_barrier("V")
                    T.tile.sub(sf, sf, st1)
                    T.pipe_barrier("V")
                    T.tile.mul(sf, sf, T.float32(2.0))
                    T.pipe_barrier("V")
                    T.tile.cast(si, sf, "CAST_RINT", group_sw)
                    T.pipe_barrier("V")
                    T.reinterpretcast(sw_idx, si, "uint32_t")

                    n_iters = T.ceildiv(full_groups - aiv, 40)
                    for it in T.serial(n_iters):
                        g = aiv + it * 40
                        r0_g = g * query_group
                        if it >= 1:
                            T.wait_flag("MTE3", "MTE2", 0)
                        T.copy(
                            query[r0_g * heads : (r0_g + query_group) * heads, :],
                            q_in,
                        )
                        T.copy(scales[r0_g : r0_g + query_group, :], s_in)
                        T.copy(weights[r0_g : r0_g + query_group, :], w_in)
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.gather(q_out_u32, q_in_u32, q_idx, 0)
                        T.tile.gather(s_out_flat, s_in_flat, sw_idx, 0)
                        T.tile.gather(w_out_f16, w_in_f16, sw_idx, 0)
                        T.set_flag("V", "MTE3", 0)
                        T.wait_flag("V", "MTE3", 0)
                        T.copy(
                            q_out,
                            packed_query[r0_g * heads : (r0_g + query_group) * heads, :],
                        )
                        T.copy(s_out, packed_scales[r0_g : r0_g + query_group, :])
                        T.copy(w_out, packed_weights[r0_g : r0_g + query_group, :])
                        if it + 1 < n_iters:
                            T.set_flag("MTE3", "MTE2", 0)
                    T.pipe_barrier("ALL")

                tail_rows = rows - full_groups * query_group
                if aiv < tail_rows:
                    tr = full_groups * query_group + aiv
                    T.copy(query[tr * heads : (tr + 1) * heads, :], q_in[:heads, :])
                    T.copy(scales[tr : tr + 1, :], s_in[:1, :])
                    T.copy(weights[tr : tr + 1, :], w_in[:1, :])
                    T.set_flag("MTE2", "MTE3", 2)
                    T.wait_flag("MTE2", "MTE3", 2)
                    T.copy(q_in[:heads, :], packed_query[tr * heads : (tr + 1) * heads, :])
                    T.copy(s_in[:1, :], packed_scales[tr : tr + 1, :])
                    T.copy(w_in[:1, :], packed_weights[tr : tr + 1, :])
                    T.pipe_barrier("ALL")

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources",
        ["kernels/ascend/kv_int8.py"],
    )
