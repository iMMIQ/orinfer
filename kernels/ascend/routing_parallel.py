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


def _compact_routes(destination, positions, masks, width, selected, live):
    from tilelang import tvm

    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.ascend_mma"),
        f"orinfer_compact_routes<{width}, {selected}>",
        destination.access_ptr("rw"),
        positions.access_ptr("r"),
        masks.access_ptr("rw"),
        False,
        live,
    )


def local(rows, base=0, experts=48, selected=6, chunk=32):
    """Compact per-chunk expert routes via hardware GatherMask.

    Persistent 20-core kernel grouping up to 24 experts per task to minimize
    redundant `indices` GM reads, with double-buffered ordered outputs so MTE3
    overlaps with the next expert's compare+compact.
    """
    if not 1 <= selected <= 8 or chunk != 32:
        raise ValueError("Parallel regroup requires 1–8 routes and 32-token chunks")
    chunks = T.ceildiv(rows, chunk)
    width = chunk * 8
    group_size = min(24, experts)
    expert_groups = (experts + group_size - 1) // group_size

    @T.prim_func
    def main(
        indices: T.Tensor((rows * 8,), "int32"),
        positions: T.Tensor((experts, chunks, width), "int32"),
        counts: T.Tensor((experts, chunks), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                ids = T.alloc_ub((width,), "int32")
                values = T.alloc_ub((width,), "float32")
                lanes = T.alloc_ub((width,), "int32")
                masks = T.alloc_ub((width // 4,), "uint8")
                ordered0 = T.alloc_ub((width + 8,), "int32")
                ordered1 = T.alloc_ub((width + 8,), "int32")
                T.reads(indices[0 : rows * 8])
                T.writes(positions[0:experts, 0:chunks, 0:width], counts[0:experts, 0:chunks])
                aiv = cid * 2 + vid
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
                        indices[part * width : part * width + available * 8], ids[: available * 8]
                    )
                    T.set_flag("MTE2", "V", 6)
                    T.wait_flag("MTE2", "V", 6)
                    T.tile.cast(values, ids, "CAST_NONE", width)
                    T.tile.createvecindex(lanes, T.cast(part * width, "int32"))
                    T.pipe_barrier("V")
                    g_end = T.min(group_size, experts - group * group_size)
                    for offset in T.serial(g_end):
                        expert = group * group_size + offset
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
                                _compact_routes(
                                    ordered0, lanes, masks, width, selected, available * 8
                                )
                            )
                            T.set_flag("V", "MTE3", 4)
                            T.wait_flag("V", "MTE3", 4)
                            T.set_flag("S", "MTE3", 4)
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
                                _compact_routes(
                                    ordered1, lanes, masks, width, selected, available * 8
                                )
                            )
                            T.set_flag("V", "MTE3", 5)
                            T.wait_flag("V", "MTE3", 5)
                            T.set_flag("S", "MTE3", 5)
                            T.wait_flag("S", "MTE3", 5)
                            T.copy(ordered1[width : width + 1], counts[expert, part : part + 1])
                            cnt = ordered1[width]
                            if cnt > 0:
                                aligned = T.min(width, T.ceildiv(cnt, 8) * 8)
                                T.copy(ordered1[:aligned], positions[expert, part, :aligned])
                            if offset + 2 < g_end:
                                T.set_flag("MTE3", "V", 5)
                    T.pipe_barrier("ALL")

    return main.with_attr(
        "orinfer.component_sources", ["kernels/ascend/include/route_mask.h"]
    ).with_attr("orinfer.explicit_sync", True)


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
    max_width = max(
        ((experts * ((scan_rows + chunk - 1) // chunk) + 63) // 64) * 64,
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

    @T.prim_func
    def main(
        positions: T.Tensor((experts, chunks, width), "int32"),
        counts: T.Tensor((experts, chunks), "int32"),
        offsets: T.Tensor((experts, chunks), "int32"),
        gather: T.Tensor((rows * selected,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                ids = T.alloc_ub((width,), "int32")
                original = T.alloc_ub((width,), "float32")
                row_f = T.alloc_ub((width,), "float32")
                row_i = T.alloc_ub((width,), "int32")
                c_ub = T.alloc_ub((256,), "int32")
                o_ub = T.alloc_ub((256,), "int32")
                aiv = cid * 2 + vid
                for step in T.serial(T.ceildiv(T.max(0, experts - aiv), 40)):
                    expert = aiv + step * 40
                    if chunks <= 256:
                        T.copy(counts[expert, :chunks], c_ub[:chunks])
                        T.copy(offsets[expert, :chunks], o_ub[:chunks])
                        T.set_flag("MTE2", "S", 5)
                        T.wait_flag("MTE2", "S", 5)
                        for part in T.serial(chunks):
                            count = c_ub[part]
                            start = o_ub[part]
                            if count > 0:
                                aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                T.copy(positions[expert, part, :aligned], ids[:aligned])
                                T.set_flag("MTE2", "V", 0)
                                T.wait_flag("MTE2", "V", 0)
                                T.tile.cast(original, ids, "CAST_NONE", aligned)
                                T.pipe_barrier("V")
                                T.tile.mul(row_f, original, 0.125)
                                T.pipe_barrier("V")
                                T.tile.cast(row_i, row_f, "CAST_FLOOR", aligned)
                                T.set_flag("V", "MTE3", 0)
                                T.wait_flag("V", "MTE3", 0)
                                T.copy(row_i[:count], gather[start : start + count])
                                T.set_flag("MTE3", "V", 0)
                                T.wait_flag("MTE3", "V", 0)
                                T.set_flag("V", "MTE2", 0)
                                T.wait_flag("V", "MTE2", 0)
                        T.pipe_barrier("ALL")
                    else:
                        for part in T.serial(chunks):
                            count = counts[expert, part]
                            start = offsets[expert, part]
                            if count > 0:
                                aligned = T.min(width, T.ceildiv(count, 8) * 8)
                                T.copy(positions[expert, part, :aligned], ids[:aligned])
                                T.set_flag("MTE2", "V", 0)
                                T.wait_flag("MTE2", "V", 0)
                                T.tile.cast(original, ids, "CAST_NONE", aligned)
                                T.pipe_barrier("V")
                                T.tile.mul(row_f, original, 0.125)
                                T.pipe_barrier("V")
                                T.tile.cast(row_i, row_f, "CAST_FLOOR", aligned)
                                T.set_flag("V", "MTE3", 0)
                                T.wait_flag("V", "MTE3", 0)
                                T.copy(row_i[:count], gather[start : start + count])
                                T.set_flag("MTE3", "V", 0)
                                T.wait_flag("MTE3", "V", 0)
                                T.set_flag("V", "MTE2", 0)
                                T.wait_flag("V", "MTE2", 0)

    return main.with_attr("orinfer.explicit_sync", True)


def restore(rows, base=0, experts=48, selected=6, chunk=32, scan_rows=2048):
    """Persistent chunk-level scalar cursor scan loading flat_offsets once per AIV."""
    from kernels.ascend.kv_int8 import _contiguous_view

    if not 1 <= selected <= 8 or chunk != 32 or scan_rows < chunk:
        raise ValueError("Restore scan requires 1–8 routes and 32-token chunks")
    chunks = T.ceildiv(rows, chunk)
    capacity = (max(scan_rows, 4096) + chunk - 1) // chunk
    width = chunk * 8
    expert_capacity = (experts + 7) // 8 * 8

    @T.prim_func
    def main(
        indices: T.Tensor((rows * 8,), "int32"),
        offsets: T.Tensor((experts, chunks), "int32"),
        restore: T.Tensor((rows, 8), "int32"),
    ):
        flat_offsets = _contiguous_view(offsets, (experts * chunks,))
        with T.Kernel(20, is_npu=True) as (cid, vid):
            T.reads(indices[0 : rows * 8], offsets[0:experts, 0:chunks])
            T.writes(restore[0:rows, 0:8])
            with T.Scope("V"):
                ids = T.alloc_ub((width,), "int32")
                starts = T.alloc_ub((experts * capacity,), "int32")
                cursor = T.alloc_ub((expert_capacity,), "int32")
                result = T.alloc_ub((chunk, 8), "int32")
                aiv = cid * 2 + vid
                if aiv < chunks:
                    if chunks <= capacity:
                        T.copy(flat_offsets[:], starts[: experts * chunks])
                    for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                        part = aiv + step * 40
                        available = T.min(chunk, rows - part * chunk)
                        T.copy(
                            indices[part * width : part * width + available * 8],
                            ids[: available * 8],
                        )
                        T.tile.fill(result, -1)
                        T.pipe_barrier("V")
                        T.set_flag("MTE2", "S", 5)
                        T.wait_flag("MTE2", "S", 5)
                        T.set_flag("V", "S", 5)
                        T.wait_flag("V", "S", 5)
                        if chunks <= capacity:
                            for expert in T.serial(experts):
                                cursor[expert] = starts[expert * chunks + part]
                        else:
                            for expert in T.serial(experts):
                                cursor[expert] = offsets[expert, part]
                        for row in T.serial(available):
                            for lane in T.serial(selected):
                                expert = ids[row * 8 + lane] - base
                                if 0 <= expert and expert < experts:
                                    result[row, lane] = cursor[expert]
                                    cursor[expert] = cursor[expert] + 1
                        T.set_flag("S", "MTE3", 5)
                        T.wait_flag("S", "MTE3", 5)
                        T.copy(
                            result[:available, :],
                            restore[part * chunk : part * chunk + available, :],
                        )
                        T.set_flag("MTE3", "V", 7)
                        T.wait_flag("MTE3", "V", 7)
                        T.set_flag("S", "MTE2", 5)
                        T.wait_flag("S", "MTE2", 5)

    return main.with_attr("orinfer.explicit_sync", True)


def small_regroup(
    rows,
    base=0,
    experts=48,
    selected=6,
    total_experts=384,
    pad_last=False,
    max_rows=128,
):
    """Single-kernel bit-exact MoE regrouping for small decode/tail batches (rows <= 128).

    Replaces the 5-kernel clear/local/prefix/pack/restore chain with one UB pass
    eliminating 4 inter-kernel launches/barriers and intermediate GM traffic per layer.
    """
    if not 1 <= selected <= 8 or not 1 <= max_rows <= 256 or not 1 <= experts <= 128:
        raise ValueError("Small regroup requires top1-8, E1-128 and max_rows <= 256")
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
