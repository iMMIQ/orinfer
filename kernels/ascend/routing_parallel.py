"""Stable expert regrouping with parallel bounded chunks and a small prefix scan."""

import tilelang.language as T


def clear(rows, experts=384, selected=6):
    lanes = (selected + 7) // 8 * 8
    chunk = 128

    @T.prim_func
    def main(
        indices: T.Tensor((rows, lanes), "int32"),
        gather: T.Tensor((rows * selected,), "int32"),
        restore: T.Tensor((rows, lanes), "int32"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                ids = T.alloc_ub((chunk, lanes), "int32")
                ids_f = T.alloc_ub((chunk, lanes), "float32")
                mask_lo = T.alloc_ub((chunk * lanes // 8,), "uint8")
                mask_hi = T.alloc_ub((chunk * lanes // 8,), "uint8")
                bad_f = T.alloc_ub((chunk, lanes), "float32")
                bad_hi = T.alloc_ub((chunk, lanes), "float32")
                lane_mask_f = T.alloc_ub((chunk, lanes), "float32")
                row_bad = T.alloc_ub((chunk, 1), "float32")
                errs = T.alloc_ub((chunk,), "int32")
                minus_r = T.alloc_ub((chunk, lanes), "int32")
                minus_g = T.alloc_ub((chunk * selected,), "int32")
                T.tile.fill(minus_r, -1)
                T.tile.fill(minus_g, -1)
                T.tile.fill(lane_mask_f, 1.0)
                T.pipe_barrier("V")
                T.set_flag("V", "S", 0)
                T.wait_flag("V", "S", 0)
                for j in T.serial(chunk):
                    for lane in T.serial(selected, lanes):
                        lane_mask_f[j, lane] = 0.0
                T.set_flag("S", "V", 0)
                T.wait_flag("S", "V", 0)
                T.set_flag("V", "MTE3", 0)
                T.wait_flag("V", "MTE3", 0)
                aiv = cid * 2 + vid
                chunks = T.ceildiv(rows, chunk)
                for s in T.serial(T.ceildiv(T.max(0, chunks - aiv), 40)):
                    part = aiv + s * 40
                    base = part * chunk
                    valid = T.min(chunk, rows - base)
                    T.copy(indices[base : base + valid, :], ids[:valid, :])
                    T.copy(minus_r[:valid, :], restore[base : base + valid, :])
                    T.copy(
                        minus_g[: valid * selected],
                        gather[base * selected : (base + valid) * selected],
                    )
                    T.set_flag("MTE2", "V", 1)
                    T.wait_flag("MTE2", "V", 1)
                    T.tile.cast(ids_f, ids, "CAST_NONE", chunk * lanes)
                    T.pipe_barrier("V")
                    T.tile.compare(mask_lo, ids_f, 0.0, "LT")
                    T.tile.compare(mask_hi, ids_f, T.cast(experts, "float32"), "GE")
                    T.pipe_barrier("V")
                    T.tile.fill(bad_f, 0.0)
                    T.tile.fill(bad_hi, 0.0)
                    T.pipe_barrier("V")
                    T.tile.select(bad_f, mask_lo, lane_mask_f, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.select(bad_hi, mask_hi, lane_mask_f, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.pipe_barrier("V")
                    T.tile.max(bad_f, bad_f, bad_hi)
                    T.pipe_barrier("V")
                    T.reduce_max(bad_f, row_bad, dim=1)
                    T.pipe_barrier("V")
                    T.tile.cast(errs, row_bad, "CAST_RINT", chunk)
                    T.set_flag("V", "MTE3", 1)
                    T.wait_flag("V", "MTE3", 1)
                    T.copy(errs[:valid], errors[base : base + valid])
                    T.set_flag("MTE3", "V", 1)
                    T.wait_flag("MTE3", "V", 1)
                    T.set_flag("V", "MTE2", 1)
                    T.wait_flag("V", "MTE2", 1)

    return main.with_attr("orinfer.explicit_sync", True)


def _compact_routes_fast(destination, positions, masks, width, live):
    from tilelang import tvm

    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.ascend_mma"),
        f"orinfer_compact_routes_fast<{width}>",
        destination.access_ptr("rw"),
        positions.access_ptr("r"),
        masks.access_ptr("rw"),
        False,
        live,
    )


def _restore_chunk(ids, starts, res_cur, experts, selected, chunk):
    from tilelang import tvm

    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.ascend_mma"),
        f"orinfer_restore_chunk<{experts}, {selected}, {chunk}>",
        ids.access_ptr("r"),
        starts.access_ptr("r"),
        res_cur.access_ptr("rw"),
        False,
        0,
    )


def local(rows, base=0, experts=48, selected=6, chunk=32):
    """Compact per-chunk expert routes via single-pass scalar (large batches) or GatherMask (small batches).

    For chunks >= 40 (prefill/mixed), each AIV processes consecutive 32-token chunks in one
    scalar pass with zero Vector contention and coalesced count stores; for chunks < 40
    (decode/verify), retains 40-AIV expert-group parallelism via hardware GatherMask.
    """
    if not 1 <= selected <= 8 or chunk != 32:
        raise ValueError("Parallel regroup requires 1–8 routes and 32-token chunks")
    from tilelang import tvm

    chunks = T.ceildiv(rows, chunk)
    width = chunk * 8
    lane_mask_val = ((1 << selected) - 1) * 257
    pos_cap = ((chunk * selected + experts * 7 + 7) // 8) * 8

    @T.prim_func
    def main(
        indices: T.Tensor((rows * 8,), "int32"),
        positions: T.Tensor((experts, chunks, width), "int32"),
        counts: T.Tensor((experts, chunks), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                T.reads(indices[0 : rows * 8])
                T.writes(positions[0:experts, 0:chunks, 0:width], counts[0:experts, 0:chunks])
                aiv = cid * 2 + vid
                if chunks >= 40:
                    ids0 = T.alloc_ub((width,), "int32")
                    ids1 = T.alloc_ub((width,), "int32")
                    pos0 = T.alloc_ub((pos_cap,), "int32")
                    pos1 = T.alloc_ub((pos_cap,), "int32")
                    meta0 = T.alloc_ub((experts * 2,), "int32")
                    meta1 = T.alloc_ub((experts * 2,), "int32")
                    cnt_batch = T.alloc_ub((experts, 8), "int32")
                    p_start = aiv * (chunks // 40) + T.min(aiv, chunks % 40)
                    p_cnt = (chunks // 40) + T.if_then_else(aiv < (chunks % 40), 1, 0)
                    if p_cnt > 0:
                        n_sb = T.ceildiv(p_cnt, 8)
                        for sb in T.serial(n_sb):
                            sb_p0 = p_start + sb * 8
                            sb_n = T.min(8, p_cnt - sb * 8)
                            avail0 = T.min(chunk, rows - sb_p0 * chunk)
                            T.copy(
                                indices[sb_p0 * width : sb_p0 * width + avail0 * 8],
                                ids0[: avail0 * 8],
                            )
                            T.set_flag("MTE2", "S", 0)
                            for ci in T.serial(sb_n):
                                part = sb_p0 + ci
                                buf = ci % 2
                                avail = T.min(chunk, rows - part * chunk)
                                if ci + 1 < sb_n:
                                    npart = part + 1
                                    navail = T.min(chunk, rows - npart * chunk)
                                    if (ci + 1) % 2 == 0:
                                        if ci >= 1:
                                            T.wait_flag("S", "MTE2", 0)
                                        T.copy(
                                            indices[npart * width : npart * width + navail * 8],
                                            ids0[: navail * 8],
                                        )
                                        T.set_flag("MTE2", "S", 0)
                                    else:
                                        if ci >= 1:
                                            T.wait_flag("S", "MTE2", 1)
                                        T.copy(
                                            indices[npart * width : npart * width + navail * 8],
                                            ids1[: navail * 8],
                                        )
                                        T.set_flag("MTE2", "S", 1)
                                if buf == 0:
                                    T.wait_flag("MTE2", "S", 0)
                                    if ci >= 2:
                                        T.wait_flag("MTE3", "S", 2)
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            f"orinfer_local_chunk_scalar<{experts}, {selected}, {chunk}>",
                                            ids0.access_ptr("r"),
                                            pos0.access_ptr("w"),
                                            meta0.access_ptr("w"),
                                            part,
                                            base * 65536 + avail,
                                        )
                                    )
                                    if ci + 2 < sb_n:
                                        T.set_flag("S", "MTE2", 0)
                                    for e in T.serial(experts):
                                        cnt_batch[e, ci] = meta0[e]
                                    T.set_flag("S", "MTE3", 2)
                                    T.wait_flag("S", "MTE3", 2)
                                    for e in T.serial(experts):
                                        cnt = meta0[e]
                                        if cnt > 0:
                                            off = meta0[experts + e]
                                            aligned = T.ceildiv(cnt, 8) * 8
                                            T.copy(
                                                pos0[off : off + aligned],
                                                positions[e, part, :aligned],
                                            )
                                    if ci + 2 < sb_n:
                                        T.set_flag("MTE3", "S", 2)
                                else:
                                    T.wait_flag("MTE2", "S", 1)
                                    if ci >= 2:
                                        T.wait_flag("MTE3", "S", 3)
                                    T.evaluate(
                                        tvm.tir.call_intrin(
                                            "handle",
                                            tvm.ir.Op.get("tl.ascend_mma"),
                                            f"orinfer_local_chunk_scalar<{experts}, {selected}, {chunk}>",
                                            ids1.access_ptr("r"),
                                            pos1.access_ptr("w"),
                                            meta1.access_ptr("w"),
                                            part,
                                            base * 65536 + avail,
                                        )
                                    )
                                    if ci + 2 < sb_n:
                                        T.set_flag("S", "MTE2", 1)
                                    for e in T.serial(experts):
                                        cnt_batch[e, ci] = meta1[e]
                                    T.set_flag("S", "MTE3", 3)
                                    T.wait_flag("S", "MTE3", 3)
                                    for e in T.serial(experts):
                                        cnt = meta1[e]
                                        if cnt > 0:
                                            off = meta1[experts + e]
                                            aligned = T.ceildiv(cnt, 8) * 8
                                            T.copy(
                                                pos1[off : off + aligned],
                                                positions[e, part, :aligned],
                                            )
                                    if ci + 2 < sb_n:
                                        T.set_flag("MTE3", "S", 3)
                            T.set_flag("S", "MTE3", 4)
                            T.wait_flag("S", "MTE3", 4)
                            for e in T.serial(experts):
                                T.copy(cnt_batch[e, :sb_n], counts[e, sb_p0 : sb_p0 + sb_n])
                            T.pipe_barrier("ALL")
                else:
                    ids = T.alloc_ub((width,), "int32")
                    values = T.alloc_ub((width,), "float32")
                    lanes = T.alloc_ub((width,), "int32")
                    masks = T.alloc_ub((width // 4,), "uint8")
                    sel_u16 = T.alloc_ub((width // 8,), "uint16")
                    ordered0 = T.alloc_ub((width + 8,), "int32")
                    ordered1 = T.alloc_ub((width + 8,), "int32")
                    T.reinterpretcast(sel_u16, masks, "uint16_t")
                    T.tile.fill(sel_u16[width // 16 :], T.uint16(lane_mask_val))
                    T.pipe_barrier("V")
                    gs = T.if_then_else(chunks >= 20, T.min(24, experts), T.min(12, experts))
                    expert_groups = T.ceildiv(experts, gs)
                    total_tasks = expert_groups * chunks
                    for step in T.serial(T.ceildiv(T.max(0, total_tasks - aiv), 40)):
                        task = aiv + step * 40
                        group = task // chunks
                        part = task % chunks
                        available = T.min(chunk, rows - part * chunk)
                        T.tile.fill(ids, -1)
                        T.pipe_barrier("V")
                        T.set_flag("V", "MTE2", 6)
                        T.wait_flag("V", "MTE2", 6)
                        T.copy(
                            indices[part * width : part * width + available * 8],
                            ids[: available * 8],
                        )
                        T.set_flag("MTE2", "V", 6)
                        T.wait_flag("MTE2", "V", 6)
                        T.tile.cast(values, ids, "CAST_NONE", width)
                        T.tile.createvecindex(lanes, T.cast(part * width, "int32"))
                        T.pipe_barrier("V")
                        g_end = T.min(gs, experts - group * gs)
                        for offset in T.serial(g_end):
                            expert = group * gs + offset
                            buf = offset % 2
                            if offset >= 2:
                                if buf == 0:
                                    T.wait_flag("MTE3", "V", 4)
                                else:
                                    T.wait_flag("MTE3", "V", 5)
                            T.tile.compare(
                                masks[: width // 8],
                                values,
                                T.cast(base + expert, "float32"),
                                "EQ",
                            )
                            T.pipe_barrier("V")
                            if buf == 0:
                                T.evaluate(
                                    _compact_routes_fast(
                                        ordered0, lanes, masks, width, available * 8
                                    )
                                )
                                T.set_flag("V", "MTE3", 4)
                                T.set_flag("S", "MTE3", 4)
                                T.wait_flag("V", "MTE3", 4)
                                T.wait_flag("S", "MTE3", 4)
                                T.copy(ordered0[width : width + 1], counts[expert, part : part + 1])
                                cnt = ordered0[width]
                                if cnt > 0:
                                    aligned = T.min(width, T.ceildiv(cnt, 8) * 8)
                                    T.copy(ordered0[:aligned], positions[expert, part, :aligned])
                                if offset + 2 < g_end:
                                    T.set_flag("MTE3", "V", 4)
                            else:
                                T.evaluate(
                                    _compact_routes_fast(
                                        ordered1, lanes, masks, width, available * 8
                                    )
                                )
                                T.set_flag("V", "MTE3", 5)
                                T.set_flag("S", "MTE3", 5)
                                T.wait_flag("V", "MTE3", 5)
                                T.wait_flag("S", "MTE3", 5)
                                T.copy(ordered1[width : width + 1], counts[expert, part : part + 1])
                                cnt = ordered1[width]
                                if cnt > 0:
                                    aligned = T.min(width, T.ceildiv(cnt, 8) * 8)
                                    T.copy(ordered1[:aligned], positions[expert, part, :aligned])
                                if offset + 2 < g_end:
                                    T.set_flag("MTE3", "V", 5)
                        T.pipe_barrier("ALL")

    return (
        main.with_attr("orinfer.component_sources", ["kernels/ascend/include/route_mask.h"])
        .with_attr("orinfer.explicit_sync", True)
        .with_attr("orinfer.linear_allocation", True)
    )


def prefix(rows, experts=48, selected=6, chunk=32, pad_last=False, scan_rows=0):
    if scan_rows:
        return _vector_prefix(rows, experts, selected, chunk, pad_last, scan_rows)
    chunks = T.ceildiv(rows, chunk)

    @T.prim_func
    def main(
        counts: T.Tensor((experts, chunks), "int32"),
        offsets: T.Tensor((experts, chunks), "int32"),
        groups: T.Tensor((experts,), "int64"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            errors[rows] = 0
            for expert in T.serial(experts):
                groups[expert] = 0
                for part in T.serial(chunks):
                    offsets[expert, part] = errors[rows]
                    errors[rows] = errors[rows] + counts[expert, part]
                    groups[expert] = groups[expert] + T.cast(counts[expert, part], "int64")
            if pad_last:
                groups[experts - 1] = groups[experts - 1] + rows * selected - errors[rows]
            for row in T.serial(1, rows):
                if errors[row] != 0:
                    errors[0] = 1

    return main


@T.macro
def _scan_gather_step(values_pad, shifted, base_lanes, lanes, work, addresses, width, distance, n):
    if distance < n:
        T.tile.add(lanes, base_lanes, T.float32(64.0 - float(distance)))
        T.pipe_barrier("V")
        T.tile.mul(lanes, lanes, 4.0)
        T.pipe_barrier("V")
        T.tile.cast(work, lanes, "CAST_RINT", width)
        T.pipe_barrier("V")
        T.reinterpretcast(addresses, work, "uint32_t")
        T.tile.gather(shifted, values_pad, addresses, 0)
        T.pipe_barrier("V")
        T.tile.add(values_pad[0, 64 : 64 + width], values_pad[0, 64 : 64 + width], shifted[0, :])
        T.pipe_barrier("V")


@T.macro
def _scan_shift_add(values_pad, shifted, width, distance, n):
    if distance < width:
        if distance < n:
            T.copy(values_pad[0, 64 : 64 + width - distance], shifted[0, 0 : width - distance])
            T.pipe_barrier("V")
            T.tile.add(
                values_pad[0, 64 + distance : 64 + width],
                values_pad[0, 64 + distance : 64 + width],
                shifted[0, 0 : width - distance],
            )
            T.pipe_barrier("V")


def _vector_prefix_tiled(rows, experts, selected, chunk, pad_last, scan_rows):
    """Tiled bounded vector prefix scan for large capacities (4096 < scan_rows <= 8192)."""
    if (
        not 1 <= scan_rows <= 8192
        or not 1 <= experts <= 128
        or not 1 <= selected <= 8
        or chunk != 32
    ):
        raise ValueError(
            "Tiled vector regroup scan requires E1–128/top1–8/chunk32 and <= 8192 rows"
        )
    max_chunks = (scan_rows + chunk - 1) // chunk
    tile_experts = max(1, min(experts, 4096 // max_chunks))
    width = ((tile_experts * max_chunks + 63) // 64) * 64
    chunks = T.ceildiv(rows, chunk)
    num_tiles = (experts + tile_experts - 1) // tile_experts

    if scan_rows >= 4096 and experts == 48 and chunk == 32 and max_chunks % 64 == 0:
        from tilelang import tvm
        from kernels.ascend.kv_int8 import _contiguous_view

        n_exp_aiv = 16
        per_aiv_e = 3
        c_pad = max_chunks
        w_local = ((per_aiv_e * c_pad + 63) // 64) * 64
        w_err = 2048

        @T.prim_func
        def main_par16(
            counts: T.Tensor((experts * chunks,), "int32"),
            offsets: T.Tensor((experts * chunks,), "int32"),
            groups: T.Tensor((experts,), "int64"),
            errors: T.Tensor((rows + 1,), "int32"),
        ):
            with T.Kernel(9, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    aiv = cid * 2 + vid
                    if aiv == n_exp_aiv:
                        wk_e = T.alloc_ub((w_err,), "int32")
                        ln_e = T.alloc_ub((1, w_err), "float32")
                        mx_e = T.alloc_ub((1, 1), "float32")
                        sm_e = T.alloc_ub((8,), "int32")
                        sm_e[0] = 0
                        for seg in T.serial(T.ceildiv(rows, w_err)):
                            sb = seg * w_err
                            sl = T.min(w_err, rows - sb)
                            T.tile.fill(wk_e, 0)
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)
                            T.copy(errors[sb : sb + sl], wk_e[:sl])
                            T.set_flag("MTE2", "S", 0)
                            T.wait_flag("MTE2", "S", 0)
                            if seg == 0:
                                sm_e[0] = wk_e[0]
                                wk_e[0] = 0
                            T.set_flag("S", "V", 0)
                            T.wait_flag("S", "V", 0)
                            T.tile.cast(ln_e, wk_e, "CAST_NONE", w_err)
                            T.pipe_barrier("V")
                            T.tile.abs(ln_e, ln_e)
                            T.pipe_barrier("V")
                            T.reduce_max(ln_e, mx_e, dim=1)
                            T.set_flag("V", "S", 1)
                            T.wait_flag("V", "S", 1)
                            if mx_e[0, 0] != 0.0:
                                sm_e[0] = 1
                            T.set_flag("S", "V", 2)
                            T.wait_flag("S", "V", 2)
                        T.set_flag("S", "MTE3", 1)
                        T.wait_flag("S", "MTE3", 1)
                        T.copy(sm_e[:1], errors[:1])
                    elif aiv < n_exp_aiv:
                        if chunks <= 32:
                            all_c = T.alloc_ub((experts * 32,), "int32")
                            loc_off = T.alloc_ub((per_aiv_e * 32,), "int32")
                            grp_v2 = T.alloc_ub((experts + 2,), "int64")
                            tot_b2 = T.alloc_ub((8,), "int32")
                            total_c = experts * chunks
                            T.copy(counts[:total_c], all_c[:total_c])
                            T.set_flag("MTE2", "S", 0)
                            T.wait_flag("MTE2", "S", 0)
                            pad_tot = rows * selected if pad_last else 0
                            T.evaluate(
                                tvm.tir.call_intrin(
                                    "handle",
                                    tvm.ir.Op.get("tl.ascend_mma"),
                                    f"orinfer_prefix_par16<{experts}, {per_aiv_e}>",
                                    all_c.access_ptr("r"),
                                    loc_off.access_ptr("w"),
                                    grp_v2.access_ptr("w"),
                                    aiv * 65536 + chunks,
                                    pad_tot,
                                )
                            )
                            if aiv == 0:
                                tot_b2[0] = T.cast(grp_v2[experts], "int32")
                            T.set_flag("S", "MTE3", 0)
                            T.wait_flag("S", "MTE3", 0)
                            e0 = aiv * per_aiv_e
                            loc_n = per_aiv_e * chunks
                            T.copy(loc_off[:loc_n], offsets[e0 * chunks : e0 * chunks + loc_n])
                            if aiv == 0:
                                T.copy(grp_v2[:experts], groups)
                                T.copy(tot_b2[:1], errors[rows : rows + 1])
                        else:
                            all_i = T.alloc_ub((experts, c_pad), "int32")
                            all_f = T.alloc_ub((experts, c_pad), "float32")
                            row_sums = T.alloc_ub((experts, 1), "float32")
                            vp = T.alloc_ub((1, w_local + 64), "float32")
                            orig = T.alloc_ub((1, w_local), "float32")
                            sh = T.alloc_ub((1, w_local), "float32")
                            bl = T.alloc_ub((1, w_local), "float32")
                            ln = T.alloc_ub((1, w_local), "float32")
                            wk = T.alloc_ub((w_local,), "int32")
                            addr = T.alloc_ub((w_local,), "uint32")
                            grp_v = T.alloc_ub((experts,), "int64")
                            tot_b = T.alloc_ub((8,), "int32")
                            base_sum = T.alloc_ub((8,), "int32")
                            e0 = aiv * per_aiv_e
                            if chunks == c_pad:
                                T.copy(counts[: experts * c_pad], all_i)
                                T.set_flag("MTE2", "V", 0)
                                T.wait_flag("MTE2", "V", 0)
                                T.tile.cast(all_f, all_i, "CAST_NONE", experts * c_pad)
                                T.pipe_barrier("V")
                                T.reduce_sum(all_f, row_sums, dim=1)
                                T.set_flag("V", "S", 0)
                                T.wait_flag("V", "S", 0)
                                base_sum[0] = 0
                                tot_b[0] = 0
                                for e in T.serial(experts):
                                    es = T.cast(row_sums[e, 0], "int32")
                                    if e < e0:
                                        base_sum[0] = base_sum[0] + es
                                    tot_b[0] = tot_b[0] + es
                                    if aiv == 0:
                                        grp_v[e] = T.cast(es, "int64")
                                if aiv == 0:
                                    if pad_last:
                                        grp_v[experts - 1] = (
                                            grp_v[experts - 1] + rows * selected - tot_b[0]
                                        )
                                    T.set_flag("S", "MTE3", 0)
                                    T.wait_flag("S", "MTE3", 0)
                                    T.copy(grp_v, groups)
                                    T.copy(tot_b[:1], errors[rows : rows + 1])
                            else:
                                if aiv == 0:
                                    T.tile.fill(all_i, 0)
                                    T.set_flag("V", "MTE2", 0)
                                    T.wait_flag("V", "MTE2", 0)
                                    for e in T.serial(experts):
                                        T.copy(
                                            counts[e * chunks : (e + 1) * chunks],
                                            all_i[e, :chunks],
                                        )
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                    T.tile.cast(all_f, all_i, "CAST_NONE", experts * c_pad)
                                    T.pipe_barrier("V")
                                    T.reduce_sum(all_f, row_sums, dim=1)
                                    T.set_flag("V", "S", 0)
                                    T.wait_flag("V", "S", 0)
                                    base_sum[0] = 0
                                    tot_b[0] = 0
                                    for e in T.serial(experts):
                                        es = T.cast(row_sums[e, 0], "int32")
                                        tot_b[0] = tot_b[0] + es
                                        grp_v[e] = T.cast(es, "int64")
                                    if pad_last:
                                        grp_v[experts - 1] = (
                                            grp_v[experts - 1] + rows * selected - tot_b[0]
                                        )
                                    T.set_flag("S", "MTE3", 0)
                                    T.wait_flag("S", "MTE3", 0)
                                    T.copy(grp_v, groups)
                                    T.copy(tot_b[:1], errors[rows : rows + 1])
                                else:
                                    n_pre = e0 * chunks
                                    all_i_1d = _contiguous_view(all_i, (experts * c_pad,))
                                    T.tile.fill(all_i_1d, 0)
                                    T.set_flag("V", "MTE2", 0)
                                    T.wait_flag("V", "MTE2", 0)
                                    T.copy(counts[:n_pre], all_i_1d[:n_pre])
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                    T.tile.cast(all_f, all_i, "CAST_NONE", experts * c_pad)
                                    T.pipe_barrier("V")
                                    T.reduce_sum(all_f, row_sums, dim=1)
                                    T.set_flag("V", "S", 0)
                                    T.wait_flag("V", "S", 0)
                                    base_sum[0] = 0
                                    for e in T.serial(experts):
                                        base_sum[0] = base_sum[0] + T.cast(row_sums[e, 0], "int32")
                            loc_n = per_aiv_e * chunks
                            T.tile.fill(vp, 0.0)
                            T.tile.fill(wk, 0)
                            T.set_flag("V", "MTE2", 1)
                            T.wait_flag("V", "MTE2", 1)
                            T.copy(counts[e0 * chunks : e0 * chunks + loc_n], wk[:loc_n])
                            T.set_flag("MTE2", "V", 1)
                            T.wait_flag("MTE2", "V", 1)
                            T.tile.cast(vp[0, 64 : 64 + w_local], wk, "CAST_NONE", w_local)
                            T.pipe_barrier("V")
                            T.copy(vp[0, 64 : 64 + w_local], orig[0, :])
                            T.tile.createvecindex(bl, 0.0)
                            T.pipe_barrier("V")
                            for s in T.serial(3):
                                dist_f = T.cast(1 << s, "float32")
                                T.tile.add(ln, bl, T.float32(64.0) - dist_f)
                                T.pipe_barrier("V")
                                T.tile.mul(ln, ln, 4.0)
                                T.pipe_barrier("V")
                                T.tile.cast(wk, ln, "CAST_RINT", w_local)
                                T.pipe_barrier("V")
                                T.reinterpretcast(addr, wk, "uint32_t")
                                T.tile.gather(sh, vp, addr, 0)
                                T.pipe_barrier("V")
                                T.tile.add(
                                    vp[0, 64 : 64 + w_local],
                                    vp[0, 64 : 64 + w_local],
                                    sh[0, :],
                                )
                                T.pipe_barrier("V")
                            _scan_shift_add(vp, sh, w_local, 8, loc_n)
                            _scan_shift_add(vp, sh, w_local, 16, loc_n)
                            _scan_shift_add(vp, sh, w_local, 32, loc_n)
                            _scan_shift_add(vp, sh, w_local, 64, loc_n)
                            _scan_shift_add(vp, sh, w_local, 128, loc_n)
                            _scan_shift_add(vp, sh, w_local, 256, loc_n)
                            _scan_shift_add(vp, sh, w_local, 512, loc_n)
                            T.pipe_barrier("V")
                            T.tile.sub(
                                vp[0, 64 : 64 + w_local], vp[0, 64 : 64 + w_local], orig[0, :]
                            )
                            T.pipe_barrier("V")
                            bf = T.cast(base_sum[0], "float32")
                            T.tile.add(vp[0, 64 : 64 + w_local], vp[0, 64 : 64 + w_local], bf)
                            T.pipe_barrier("V")
                            T.tile.cast(wk, vp[0, 64 : 64 + w_local], "CAST_RINT", w_local)
                            T.set_flag("V", "MTE3", 1)
                            T.wait_flag("V", "MTE3", 1)
                            T.copy(wk[:loc_n], offsets[e0 * chunks : e0 * chunks + loc_n])
                    T.pipe_barrier("ALL")

        return (
            main_par16.with_attr(
                "orinfer.component_sources", ["kernels/ascend/include/route_mask.h"]
            )
            .with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
        )

    @T.prim_func
    def main(
        counts: T.Tensor((experts * chunks,), "int32"),
        offsets: T.Tensor((experts * chunks,), "int32"),
        groups: T.Tensor((experts,), "int64"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                values_pad = T.alloc_ub((1, width + 64), "float32")
                orig = T.alloc_ub((1, width), "float32")
                shifted = T.alloc_ub((1, width), "float32")
                base_lanes = T.alloc_ub((1, width), "float32")
                lanes = T.alloc_ub((1, width), "float32")
                work = T.alloc_ub((width,), "int32")
                addresses = T.alloc_ub((width,), "uint32")
                group_values = T.alloc_ub((experts,), "int64")
                summary = T.alloc_ub((8,), "int32")
                total = T.alloc_ub((8,), "int32")
                prev = T.alloc_ub((8,), "int64")
                maximum = T.alloc_ub((1, 1), "float32")
                if vid == 0:
                    T.tile.createvecindex(base_lanes, 0.0)
                    T.pipe_barrier("V")
                    total[0] = 0
                    for tile in T.serial(num_tiles):
                        e_start = tile * tile_experts
                        e_cnt = T.min(tile_experts, experts - e_start)
                        tile_n = e_cnt * chunks
                        start_idx = e_start * chunks
                        T.tile.fill(values_pad, 0.0)
                        T.tile.fill(work, 0)
                        T.pipe_barrier("V")
                        T.set_flag("V", "MTE2", 0)
                        T.wait_flag("V", "MTE2", 0)
                        T.copy(counts[start_idx : start_idx + tile_n], work[:tile_n])
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.cast(values_pad[0, 64 : 64 + width], work, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.copy(values_pad[0, 64 : 64 + width], orig[0, :])
                        T.pipe_barrier("V")
                        _scan_gather_step(
                            values_pad,
                            shifted,
                            base_lanes,
                            lanes,
                            work,
                            addresses,
                            width,
                            1,
                            tile_n,
                        )
                        _scan_gather_step(
                            values_pad,
                            shifted,
                            base_lanes,
                            lanes,
                            work,
                            addresses,
                            width,
                            2,
                            tile_n,
                        )
                        _scan_gather_step(
                            values_pad,
                            shifted,
                            base_lanes,
                            lanes,
                            work,
                            addresses,
                            width,
                            4,
                            tile_n,
                        )
                        _scan_shift_add(values_pad, shifted, width, 8, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 16, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 32, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 64, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 128, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 256, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 512, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 1024, tile_n)
                        _scan_shift_add(values_pad, shifted, width, 2048, tile_n)
                        T.set_flag("V", "S", 1)
                        T.wait_flag("V", "S", 1)
                        prev[0] = T.int64(0)
                        for le in T.serial(e_cnt):
                            cur = T.cast(values_pad[0, 64 + (le + 1) * chunks - 1], "int64")
                            group_values[e_start + le] = cur - prev[0]
                            prev[0] = cur
                        tile_sum = T.cast(values_pad[0, 64 + tile_n - 1], "int32")
                        base_f = T.cast(total[0], "float32")
                        total[0] = total[0] + tile_sum
                        T.set_flag("S", "V", 1)
                        T.wait_flag("S", "V", 1)
                        T.tile.sub(
                            values_pad[0, 64 : 64 + width],
                            values_pad[0, 64 : 64 + width],
                            orig[0, :],
                        )
                        T.pipe_barrier("V")
                        T.tile.add(
                            values_pad[0, 64 : 64 + width],
                            values_pad[0, 64 : 64 + width],
                            base_f,
                        )
                        T.pipe_barrier("V")
                        T.tile.cast(work, values_pad[0, 64 : 64 + width], "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 2)
                        T.wait_flag("V", "MTE3", 2)
                        T.copy(work[:tile_n], offsets[start_idx : start_idx + tile_n])
                        T.set_flag("MTE3", "V", 2)
                        T.wait_flag("MTE3", "V", 2)
                    if pad_last:
                        group_values[experts - 1] = (
                            group_values[experts - 1] + rows * selected - total[0]
                        )
                    T.set_flag("S", "MTE3", 1)
                    T.wait_flag("S", "MTE3", 1)
                    T.copy(group_values, groups)
                    T.copy(total[:1], errors[rows : rows + 1])
                    T.pipe_barrier("ALL")
                else:
                    summary[0] = 0
                    for seg in T.serial(T.ceildiv(rows, width)):
                        seg_base = seg * width
                        seg_len = T.min(width, rows - seg_base)
                        T.tile.fill(work, 0)
                        T.pipe_barrier("V")
                        T.set_flag("V", "MTE2", 0)
                        T.wait_flag("V", "MTE2", 0)
                        T.copy(errors[seg_base : seg_base + seg_len], work[:seg_len])
                        T.set_flag("MTE2", "S", 0)
                        T.wait_flag("MTE2", "S", 0)
                        if seg == 0:
                            summary[0] = work[0]
                            work[0] = 0
                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)
                        T.tile.cast(lanes, work, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.abs(lanes, lanes)
                        T.pipe_barrier("V")
                        T.reduce_max(lanes, maximum, dim=1)
                        T.set_flag("V", "S", 1)
                        T.wait_flag("V", "S", 1)
                        if maximum[0, 0] != 0.0:
                            summary[0] = 1
                        T.set_flag("S", "V", 2)
                        T.wait_flag("S", "V", 2)
                    T.set_flag("S", "MTE3", 1)
                    T.wait_flag("S", "MTE3", 1)
                    T.copy(summary[:1], errors[:1])
                    T.pipe_barrier("ALL")

    return main.with_attr("orinfer.explicit_sync", True)


def _vector_prefix(rows, experts, selected, chunk, pad_last, scan_rows):
    """Exact bounded scan over the model's local experts and selected routes."""
    max_chunks = (scan_rows + chunk - 1) // chunk
    max_width = max(
        ((experts * max_chunks + 63) // 64) * 64,
        ((scan_rows + 63) // 64) * 64,
    )
    if (
        not 1 <= scan_rows <= 8192
        or not 1 <= experts <= 128
        or not 1 <= selected <= 8
        or chunk != 32
    ):
        raise ValueError("Vector regroup scan requires E1–128/top1–8/chunk32 and at most 8192 rows")
    if max_width > 6144:
        return _vector_prefix_tiled(rows, experts, selected, chunk, pad_last, scan_rows)
    chunks = T.ceildiv(rows, chunk)
    width = max_width

    @T.prim_func
    def main(
        counts: T.Tensor((experts * chunks,), "int32"),
        offsets: T.Tensor((experts * chunks,), "int32"),
        groups: T.Tensor((experts,), "int64"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                values_pad = T.alloc_ub((1, width + 64), "float32")
                orig = T.alloc_ub((1, width), "float32")
                shifted = T.alloc_ub((1, width), "float32")
                base_lanes = T.alloc_ub((1, width), "float32")
                lanes = T.alloc_ub((1, width), "float32")
                work = T.alloc_ub((width,), "int32")
                addresses = T.alloc_ub((width,), "uint32")
                group_values = T.alloc_ub((experts,), "int64")
                summary = T.alloc_ub((8,), "int32")
                total = T.alloc_ub((8,), "int32")
                prev = T.alloc_ub((8,), "int64")
                maximum = T.alloc_ub((1, 1), "float32")
                if vid == 0:
                    n = experts * chunks
                    T.tile.fill(values_pad, 0.0)
                    T.tile.fill(work, 0)
                    T.pipe_barrier("V")
                    T.set_flag("V", "MTE2", 0)
                    T.wait_flag("V", "MTE2", 0)
                    T.copy(counts[:n], work[:n])
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    T.tile.cast(values_pad[0, 64 : 64 + width], work, "CAST_NONE", width)
                    T.pipe_barrier("V")
                    T.copy(values_pad[0, 64 : 64 + width], orig[0, :])
                    T.tile.createvecindex(base_lanes, 0.0)
                    T.pipe_barrier("V")
                    _scan_gather_step(
                        values_pad, shifted, base_lanes, lanes, work, addresses, width, 1, n
                    )
                    _scan_gather_step(
                        values_pad, shifted, base_lanes, lanes, work, addresses, width, 2, n
                    )
                    _scan_gather_step(
                        values_pad, shifted, base_lanes, lanes, work, addresses, width, 4, n
                    )
                    _scan_shift_add(values_pad, shifted, width, 8, n)
                    _scan_shift_add(values_pad, shifted, width, 16, n)
                    _scan_shift_add(values_pad, shifted, width, 32, n)
                    _scan_shift_add(values_pad, shifted, width, 64, n)
                    _scan_shift_add(values_pad, shifted, width, 128, n)
                    _scan_shift_add(values_pad, shifted, width, 256, n)
                    _scan_shift_add(values_pad, shifted, width, 512, n)
                    _scan_shift_add(values_pad, shifted, width, 1024, n)
                    _scan_shift_add(values_pad, shifted, width, 2048, n)
                    _scan_shift_add(values_pad, shifted, width, 4096, n)
                    _scan_shift_add(values_pad, shifted, width, 8192, n)
                    T.set_flag("V", "S", 1)
                    T.wait_flag("V", "S", 1)
                    total[0] = T.cast(values_pad[0, 64 + n - 1], "int32")
                    prev[0] = T.int64(0)
                    for expert in T.serial(experts):
                        cur = T.cast(values_pad[0, 64 + (expert + 1) * chunks - 1], "int64")
                        group_values[expert] = cur - prev[0]
                        prev[0] = cur
                    if pad_last:
                        group_values[experts - 1] = (
                            group_values[experts - 1] + rows * selected - total[0]
                        )
                    T.set_flag("S", "MTE3", 1)
                    T.wait_flag("S", "MTE3", 1)
                    T.copy(group_values, groups)
                    T.copy(total[:1], errors[rows : rows + 1])
                    T.tile.sub(
                        values_pad[0, 64 : 64 + width],
                        values_pad[0, 64 : 64 + width],
                        orig[0, :],
                    )
                    T.pipe_barrier("V")
                    T.tile.cast(work, values_pad[0, 64 : 64 + width], "CAST_RINT", width)
                    T.set_flag("V", "MTE3", 2)
                    T.wait_flag("V", "MTE3", 2)
                    T.copy(work[:n], offsets[:n])
                    T.pipe_barrier("ALL")
                else:
                    T.tile.fill(work, 0)
                    T.pipe_barrier("V")
                    T.set_flag("V", "MTE2", 0)
                    T.wait_flag("V", "MTE2", 0)
                    T.copy(errors[:rows], work[:rows])
                    T.set_flag("MTE2", "S", 0)
                    T.wait_flag("MTE2", "S", 0)
                    summary[0] = work[0]
                    work[0] = 0
                    T.set_flag("S", "V", 0)
                    T.wait_flag("S", "V", 0)
                    T.tile.cast(lanes, work, "CAST_NONE", width)
                    T.pipe_barrier("V")
                    T.tile.abs(lanes, lanes)
                    T.pipe_barrier("V")
                    T.reduce_max(lanes, maximum, dim=1)
                    T.set_flag("V", "S", 1)
                    T.wait_flag("V", "S", 1)
                    if maximum[0, 0] != 0.0:
                        summary[0] = 1
                    T.set_flag("S", "MTE3", 1)
                    T.wait_flag("S", "MTE3", 1)
                    T.copy(summary[:1], errors[:1])
                    T.pipe_barrier("ALL")

    return main.with_attr("orinfer.explicit_sync", True)


def pack(rows, experts=48, selected=6, chunk=32):
    chunks = T.ceildiv(rows, chunk)
    width = chunk * 8
    splits_per_expert = 4
    total_tasks = experts * splits_per_expert

    @T.prim_func
    def main(
        positions: T.Tensor((experts, chunks, width), "int32"),
        counts: T.Tensor((experts, chunks), "int32"),
        offsets: T.Tensor((experts, chunks), "int32"),
        gather: T.Tensor((rows * selected,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                ids0 = T.alloc_ub((width,), "int32")
                ids1 = T.alloc_ub((width,), "int32")
                original = T.alloc_ub((width,), "float32")
                row_f = T.alloc_ub((width,), "float32")
                row_i0 = T.alloc_ub((width,), "int32")
                row_i1 = T.alloc_ub((width,), "int32")
                c_ub = T.alloc_ub((256,), "int32")
                o_ub = T.alloc_ub((256,), "int32")
                aiv = cid * 2 + vid
                for step in T.serial(T.ceildiv(T.max(0, total_tasks - aiv), 40)):
                    task = aiv + step * 40
                    expert = task // splits_per_expert
                    seg = task % splits_per_expert
                    seg_len = T.ceildiv(chunks, splits_per_expert)
                    p_start = seg * seg_len
                    p_end = T.min(chunks, p_start + seg_len)
                    n_parts = T.max(0, p_end - p_start)
                    if n_parts > 0:
                        if n_parts <= 256:
                            T.copy(counts[expert, p_start:p_end], c_ub[:n_parts])
                            T.copy(offsets[expert, p_start:p_end], o_ub[:n_parts])
                            T.set_flag("MTE2", "S", 5)
                            T.wait_flag("MTE2", "S", 5)
                            c0 = c_ub[0]
                            if c0 > 0:
                                al0 = T.min(width, T.ceildiv(c0, 8) * 8)
                                T.copy(positions[expert, p_start, :al0], ids0[:al0])
                            T.set_flag("MTE2", "V", 0)
                            for i in T.serial(n_parts):
                                part = p_start + i
                                count = c_ub[i]
                                start = o_ub[i]
                                if i + 1 < n_parts:
                                    nc = c_ub[i + 1]
                                    if (i + 1) % 2 == 0:
                                        T.wait_flag("V", "MTE2", 0)
                                        if nc > 0:
                                            nal = T.min(width, T.ceildiv(nc, 8) * 8)
                                            T.copy(positions[expert, part + 1, :nal], ids0[:nal])
                                        T.set_flag("MTE2", "V", 0)
                                    else:
                                        if i >= 1:
                                            T.wait_flag("V", "MTE2", 1)
                                        if nc > 0:
                                            nal = T.min(width, T.ceildiv(nc, 8) * 8)
                                            T.copy(positions[expert, part + 1, :nal], ids1[:nal])
                                        T.set_flag("MTE2", "V", 1)
                                if i % 2 == 0:
                                    T.wait_flag("MTE2", "V", 0)
                                    if count > 0:
                                        aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                        T.tile.cast(original, ids0, "CAST_NONE", aligned)
                                    if i + 2 < n_parts:
                                        T.set_flag("V", "MTE2", 0)
                                    if count > 0:
                                        aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                        T.pipe_barrier("V")
                                        T.tile.mul(row_f, original, 0.125)
                                        T.pipe_barrier("V")
                                        if i >= 2:
                                            T.wait_flag("MTE3", "V", 2)
                                        T.tile.cast(row_i0, row_f, "CAST_FLOOR", aligned)
                                        T.set_flag("V", "MTE3", 2)
                                        T.wait_flag("V", "MTE3", 2)
                                        T.copy(row_i0[:count], gather[start : start + count])
                                        if i + 2 < n_parts:
                                            T.set_flag("MTE3", "V", 2)
                                    else:
                                        if i >= 2:
                                            T.wait_flag("MTE3", "V", 2)
                                        if i + 2 < n_parts:
                                            T.set_flag("MTE3", "V", 2)
                                else:
                                    T.wait_flag("MTE2", "V", 1)
                                    if count > 0:
                                        aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                        T.tile.cast(original, ids1, "CAST_NONE", aligned)
                                    if i + 2 < n_parts:
                                        T.set_flag("V", "MTE2", 1)
                                    if count > 0:
                                        aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                        T.pipe_barrier("V")
                                        T.tile.mul(row_f, original, 0.125)
                                        T.pipe_barrier("V")
                                        if i >= 2:
                                            T.wait_flag("MTE3", "V", 3)
                                        T.tile.cast(row_i1, row_f, "CAST_FLOOR", aligned)
                                        T.set_flag("V", "MTE3", 3)
                                        T.wait_flag("V", "MTE3", 3)
                                        T.copy(row_i1[:count], gather[start : start + count])
                                        if i + 2 < n_parts:
                                            T.set_flag("MTE3", "V", 3)
                                    else:
                                        if i >= 2:
                                            T.wait_flag("MTE3", "V", 3)
                                        if i + 2 < n_parts:
                                            T.set_flag("MTE3", "V", 3)
                            T.pipe_barrier("ALL")
                        else:
                            for i in T.serial(n_parts):
                                part = p_start + i
                                count = counts[expert, part]
                                start = offsets[expert, part]
                                if count > 0:
                                    aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                    T.copy(positions[expert, part, :aligned], ids0[:aligned])
                                    T.set_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE2", "V", 0)
                                    T.tile.cast(original, ids0, "CAST_NONE", aligned)
                                    T.pipe_barrier("V")
                                    T.tile.mul(row_f, original, 0.125)
                                    T.pipe_barrier("V")
                                    T.tile.cast(row_i0, row_f, "CAST_FLOOR", aligned)
                                    T.set_flag("V", "MTE3", 0)
                                    T.wait_flag("V", "MTE3", 0)
                                    T.copy(row_i0[:count], gather[start : start + count])
                                    T.set_flag("MTE3", "V", 0)
                                    T.wait_flag("MTE3", "V", 0)
                                    T.set_flag("V", "MTE2", 0)
                                    T.wait_flag("V", "MTE2", 0)

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.linear_allocation", True
    )


def restore(rows, base=0, experts=48, selected=6, chunk=32, scan_rows=2048):
    """Persistent chunk-level scalar cursor scan loading flat_offsets once per AIV."""
    from kernels.ascend.kv_int8 import _contiguous_view

    if not 1 <= selected <= 8 or chunk != 32 or scan_rows < chunk:
        raise ValueError("Restore scan requires 1–8 routes and 32-token chunks")
    chunks = T.ceildiv(rows, chunk)
    capacity = min((max(scan_rows, 8192) + chunk - 1) // chunk, max(1, 32768 // experts))
    width = chunk * 8
    rc_len = width + ((experts + 15) // 8) * 8

    @T.prim_func
    def main(
        indices: T.Tensor((rows * 8,), "int32"),
        offsets: T.Tensor((experts, chunks), "int32"),
        restore: T.Tensor((rows, 8), "int32"),
    ):
        flat_offsets = _contiguous_view(offsets, (experts * chunks,))
        flat_restore = _contiguous_view(restore, (rows * 8,))
        with T.Kernel(20, is_npu=True) as (cid, vid):
            T.reads(indices[0 : rows * 8], offsets[0:experts, 0:chunks])
            T.writes(restore[0:rows, 0:8])
            with T.Scope("V"):
                ids0 = T.alloc_ub((width,), "int32")
                ids1 = T.alloc_ub((width,), "int32")
                starts = T.alloc_ub((experts * capacity,), "int32")
                rc0 = T.alloc_ub((rc_len,), "int32")
                rc1 = T.alloc_ub((rc_len,), "int32")
                aiv = cid * 2 + vid
                n_steps = T.ceildiv(T.max(0, chunks - aiv), 40)
                if n_steps > 0:
                    if chunks <= capacity:
                        T.copy(flat_offsets[:], starts[: experts * chunks])
                        p0 = aiv
                        av0 = T.min(chunk, rows - p0 * chunk)
                        T.copy(indices[p0 * width : p0 * width + av0 * 8], ids0[: av0 * 8])
                        T.set_flag("MTE2", "S", 0)
                        rc0[width + experts + 0] = chunks
                        rc0[width + experts + 3] = base
                        rc1[width + experts + 0] = chunks
                        rc1[width + experts + 3] = base
                        for step in T.serial(n_steps):
                            part = aiv + step * 40
                            avail = T.min(chunk, rows - part * chunk)
                            buf = step % 2
                            nxt = step + 1
                            if nxt < n_steps:
                                np_i = aiv + nxt * 40
                                nav = T.min(chunk, rows - np_i * chunk)
                                if nxt >= 2:
                                    if nxt % 2 == 0:
                                        T.wait_flag("S", "MTE2", 0)
                                    else:
                                        T.wait_flag("S", "MTE2", 1)
                                if nxt % 2 == 0:
                                    T.copy(
                                        indices[np_i * width : np_i * width + nav * 8],
                                        ids0[: nav * 8],
                                    )
                                    T.set_flag("MTE2", "S", 0)
                                else:
                                    T.copy(
                                        indices[np_i * width : np_i * width + nav * 8],
                                        ids1[: nav * 8],
                                    )
                                    T.set_flag("MTE2", "S", 1)
                            if step >= 2:
                                if buf == 0:
                                    T.wait_flag("MTE3", "V", 2)
                                else:
                                    T.wait_flag("MTE3", "V", 3)
                            if buf == 0:
                                T.tile.fill(rc0[:width], -1)
                                T.set_flag("V", "S", 2)
                                T.wait_flag("MTE2", "S", 0)
                                T.wait_flag("V", "S", 2)
                                rc0[width + experts + 1] = part
                                rc0[width + experts + 2] = avail
                                T.evaluate(
                                    _restore_chunk(ids0, starts, rc0, experts, selected, chunk)
                                )
                                if step + 2 < n_steps:
                                    T.set_flag("S", "MTE2", 0)
                                T.set_flag("S", "MTE3", 2)
                                T.wait_flag("S", "MTE3", 2)
                                T.copy(
                                    rc0[: avail * 8],
                                    flat_restore[part * width : part * width + avail * 8],
                                )
                                if step + 2 < n_steps:
                                    T.set_flag("MTE3", "V", 2)
                            else:
                                T.tile.fill(rc1[:width], -1)
                                T.set_flag("V", "S", 3)
                                T.wait_flag("MTE2", "S", 1)
                                T.wait_flag("V", "S", 3)
                                rc1[width + experts + 1] = part
                                rc1[width + experts + 2] = avail
                                T.evaluate(
                                    _restore_chunk(ids1, starts, rc1, experts, selected, chunk)
                                )
                                if step + 2 < n_steps:
                                    T.set_flag("S", "MTE2", 1)
                                T.set_flag("S", "MTE3", 3)
                                T.wait_flag("S", "MTE3", 3)
                                T.copy(
                                    rc1[: avail * 8],
                                    flat_restore[part * width : part * width + avail * 8],
                                )
                                if step + 2 < n_steps:
                                    T.set_flag("MTE3", "V", 3)
                        T.pipe_barrier("ALL")
                    else:
                        for step in T.serial(n_steps):
                            part = aiv + step * 40
                            avail = T.min(chunk, rows - part * chunk)
                            T.copy(
                                indices[part * width : part * width + avail * 8],
                                ids0[: avail * 8],
                            )
                            T.tile.fill(rc0[:width], -1)
                            T.pipe_barrier("V")
                            T.set_flag("MTE2", "S", 5)
                            T.wait_flag("MTE2", "S", 5)
                            T.set_flag("V", "S", 5)
                            T.wait_flag("V", "S", 5)
                            for expert in T.serial(experts):
                                rc0[width + expert] = offsets[expert, part]
                            for row in T.serial(avail):
                                for lane in T.serial(selected):
                                    expert = ids0[row * 8 + lane] - base
                                    if 0 <= expert and expert < experts:
                                        pos = rc0[width + expert]
                                        rc0[row * 8 + lane] = pos
                                        rc0[width + expert] = pos + 1
                            T.set_flag("S", "MTE3", 5)
                            T.wait_flag("S", "MTE3", 5)
                            T.copy(
                                rc0[: avail * 8],
                                flat_restore[part * width : part * width + avail * 8],
                            )
                            T.set_flag("MTE3", "V", 7)
                            T.wait_flag("MTE3", "V", 7)
                            T.set_flag("S", "MTE2", 5)
                            T.wait_flag("S", "MTE2", 5)

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources", ["kernels/ascend/include/route_mask.h"]
    )


def small_regroup(
    rows,
    base=0,
    experts=48,
    selected=6,
    total_experts=384,
    pad_last=False,
    max_rows=128,
):
    """Single-kernel bit-exact MoE regrouping for small decode/tail batches (rows <= 384).

    Replaces the 5-kernel clear/local/prefix/pack/restore chain with one UB pass
    eliminating 4 inter-kernel launches/barriers and intermediate GM traffic per layer.
    """
    if not 1 <= selected <= 8 or not 1 <= max_rows <= 384 or not 1 <= experts <= 128:
        raise ValueError("Small regroup requires top1-8, E1-128 and max_rows <= 384")
    lanes = (selected + 7) // 8 * 8
    exp_ub = (experts + 7) // 8 * 8

    @T.prim_func
    def main(
        indices: T.Tensor((rows, lanes), "int32"),
        gather: T.Tensor((rows * selected,), "int32"),
        restore: T.Tensor((rows, lanes), "int32"),
        groups: T.Tensor((experts,), "int64"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            T.reads(indices[0:rows, 0:lanes])
            T.writes(
                gather[0 : rows * selected],
                restore[0:rows, 0:lanes],
                groups[0:experts],
                errors[0 : rows + 1],
            )
            with T.Scope("V"):
                ids = T.alloc_ub((max_rows, lanes), "int32")
                gather_ub = T.alloc_ub((max_rows * selected,), "int32")
                restore_ub = T.alloc_ub((max_rows, lanes), "int32")
                counts = T.alloc_ub((exp_ub,), "int32")
                cursor = T.alloc_ub((exp_ub,), "int32")
                grp_ub = T.alloc_ub((exp_ub,), "int64")
                err_ub = T.alloc_ub((max_rows + 8,), "int32")
                state = T.alloc_ub((8,), "int32")
                if vid == 0:
                    T.copy(indices[:rows, :], ids[:rows, :])
                    T.tile.fill(gather_ub, -1)
                    T.tile.fill(restore_ub, -1)
                    T.tile.fill(counts, 0)
                    T.tile.fill(err_ub, 0)
                    T.tile.fill(state, 0)
                    T.pipe_barrier("V")
                    T.set_flag("MTE2", "S", 5)
                    T.wait_flag("MTE2", "S", 5)
                    T.set_flag("V", "S", 5)
                    T.wait_flag("V", "S", 5)
                    for r in T.serial(rows):
                        for l in T.serial(selected):
                            raw = ids[r, l]
                            if raw < 0 or raw >= total_experts:
                                state[0] = 1
                            e = raw - base
                            if 0 <= e and e < experts:
                                counts[e] = counts[e] + 1
                    for e in T.serial(experts):
                        c = counts[e]
                        cursor[e] = state[1]
                        grp_ub[e] = T.cast(c, "int64")
                        state[1] = state[1] + c
                    if pad_last:
                        grp_ub[experts - 1] = grp_ub[experts - 1] + T.cast(
                            rows * selected - state[1], "int64"
                        )
                    for r in T.serial(rows):
                        for l in T.serial(selected):
                            e = ids[r, l] - base
                            if 0 <= e and e < experts:
                                pos = cursor[e]
                                cursor[e] = pos + 1
                                gather_ub[pos] = r
                                restore_ub[r, l] = pos
                    err_ub[0] = state[0]
                    err_ub[rows] = state[1]
                    T.set_flag("S", "MTE3", 5)
                    T.wait_flag("S", "MTE3", 5)
                    T.copy(gather_ub[: rows * selected], gather[: rows * selected])
                    T.copy(restore_ub[:rows, :], restore[:rows, :])
                    T.copy(grp_ub[:experts], groups[:experts])
                    T.copy(err_ub[: rows + 1], errors[: rows + 1])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.explicit_sync", True)
