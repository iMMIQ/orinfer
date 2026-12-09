"""Group-64 INT8 attention cache with FP16 scales and BF16 compute boundaries."""

import tilelang.language as T

from kernels.ascend.vector_math import div_127_fp32, div_fp32_rows


def _contiguous_view(buffer, shape):
    # The pinned wheel's T.reshape still calls an obsolete Buffer constructor.
    # A declared view shares the original data pointer and allocation scope.
    from tilelang import tvm

    return tvm.tir.decl_buffer(
        shape,
        buffer.dtype,
        name=buffer.name + "_contiguous",
        data=buffer.data,
        scope=buffer.scope(),
    )


@T.macro
def decode_values(q, half_values, values, half_scales, scale, broadcast, y, groups):
    if groups > 128:
        output_groups = _contiguous_view(y, (groups, 64))
        for part in T.serial(groups // 128):
            first = part * 128
            T.tile.cast(half_values, q[first : first + 128, :], "CAST_NONE", 128 * 64)
            T.tile.cast(values, half_values, "CAST_NONE", 128 * 64)
            T.tile.cast(scale, half_scales[first : first + 128, :], "CAST_NONE", 128)
            T.tile.broadcast(broadcast, scale)
            T.tile.mul(values, values, broadcast)
            T.tile.cast(output_groups[first : first + 128, :], values, "CAST_RINT", 128 * 64)
    else:
        T.tile.cast(half_values, q, "CAST_NONE", groups * 64)
        T.tile.cast(values, half_values, "CAST_NONE", groups * 64)
        T.tile.cast(scale, half_scales, "CAST_NONE", groups)
        T.tile.broadcast(broadcast, scale)
        T.tile.mul(values, values, broadcast)
        T.tile.cast(y, values, "CAST_RINT", groups * 64)


@T.macro
def decode_row(cache, scales, index, q, half_values, values, half_scales, scale, broadcast, y):
    T.copy(cache[index, :, :], q)
    T.copy(scales[index, :], half_scales[:, 0])
    decode_values(q, half_values, values, half_scales, scale, broadcast, y, 8)


def _scatter(
    rows, table_rows, reference_bf16=False, logical_capacity=0, staging_rows=0, retain_tail=False
):
    """Round against the published FP16 scale before storing a unique cache row.

    ``-1`` skips a row; other invalid indices set the existing error flag. The
    reference variant retains the same quantized values in a BF16 cache solely
    for validating physical layouts and state transitions.
    """
    dtype = "bfloat16" if reference_bf16 else "int8"

    if not staging_rows and not reference_bf16:
        tile_rows = 8
        groups = tile_rows * 8
        cap = logical_capacity or table_rows

        @T.prim_func
        def main_fast(
            source: T.Tensor((rows, 8, 64), "bfloat16"),
            indices: T.Tensor((rows,), "int32"),
            cache: T.Tensor((table_rows, 8, 64), "int8"),
            scales: T.Tensor((table_rows, 8), "float16"),
            errors: T.Tensor((rows,), "int32"),
        ):
            with T.Kernel(T.min(20, T.ceildiv(rows, tile_rows * 2)), is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    xb = T.alloc_ub((groups, 64), "bfloat16")
                    x = T.alloc_ub((groups, 64), "float32")
                    absolute = T.alloc_ub((groups, 64), "float32")
                    q_lo = T.alloc_ub((groups, 64), "float32")
                    inv_hi_tile = T.alloc_ub((groups, 64), "float32")
                    inv_lo_tile = T.alloc_ub((groups, 64), "float32")
                    maximum = T.alloc_ub((groups, 1), "float32")
                    scale = T.alloc_ub((groups, 1), "float32")
                    divisor = T.alloc_ub((groups, 1), "float32")
                    ones = T.alloc_ub((groups, 1), "float32")
                    tmp_hi = T.alloc_ub((groups, 1), "float32")
                    tmp_lo = T.alloc_ub((groups, 1), "float32")
                    inv0 = T.alloc_ub((groups, 1), "float32")
                    inv_hi = T.alloc_ub((groups, 1), "float32")
                    inv_lo = T.alloc_ub((groups, 1), "float32")
                    half_scales = T.alloc_ub((groups, 1), "float16")
                    row_hs = T.alloc_ub((16,), "float16")
                    floor_half = T.alloc_ub((groups, 1), "float16")
                    floor = T.alloc_ub((groups, 1), "float32")
                    rounded = T.alloc_ub((groups, 64), "float16")
                    q = T.alloc_ub((groups, 64), "int8")
                    idx_ub = T.alloc_ub((tile_rows,), "int32")
                    err_ub = T.alloc_ub((tile_rows,), "int32")
                    zero_err = T.alloc_ub((tile_rows,), "int32")
                    contig = T.alloc_ub((8,), "int32")
                    flat_src = _contiguous_view(source, (rows * 8, 64))
                    flat_cache = _contiguous_view(cache, (table_rows * 8, 64))
                    flat_scales = _contiguous_view(scales, (table_rows * 8,))
                    hs_flat = _contiguous_view(half_scales, (groups,))
                    T.tile.fill(xb, 0.0)
                    T.tile.fill(divisor, 127.0)
                    T.tile.fill(ones, 1.0)
                    T.tile.fill(floor_half, 2.0**-24)
                    T.pipe_barrier("V")
                    T.tile.cast(floor, floor_half, "CAST_NONE", groups)
                    T.tile.fill(zero_err, 0)
                    T.set_flag("V", "MTE2", 0)
                    T.wait_flag("V", "MTE2", 0)
                    T.set_flag("V", "MTE3", 0)
                    T.wait_flag("V", "MTE3", 0)
                    slots = T.min(20, T.ceildiv(rows, tile_rows * 2))
                    lanes = slots * 2
                    aiv = cid * 2 + vid
                    n_tiles = T.ceildiv(rows, tile_rows)
                    if aiv < n_tiles:
                        for step in T.serial(T.ceildiv(n_tiles - aiv, lanes)):
                            base = (aiv + step * lanes) * tile_rows
                            valid = T.min(tile_rows, rows - base)
                            T.copy(flat_src[base * 8 : (base + valid) * 8, :], xb[: valid * 8, :])
                            T.copy(indices[base : base + valid], idx_ub[:valid])
                            T.set_flag("MTE2", "V", 1)
                            T.set_flag("MTE2", "S", 1)
                            T.wait_flag("MTE2", "V", 1)
                            T.tile.cast(x, xb, "CAST_NONE", groups * 64)
                            T.pipe_barrier("V")
                            T.tile.min(x, x, 8319008.0)
                            T.pipe_barrier("V")
                            T.tile.max(x, x, -8319008.0)
                            T.pipe_barrier("V")
                            T.tile.abs(absolute, x)
                            T.pipe_barrier("V")
                            T.reduce_max(absolute, maximum, dim=1)
                            T.pipe_barrier("V")
                            # Pure-vector Veltkamp-Dekker m/127 on 64 groups (1 vector repeat).
                            T.tile.div(scale, maximum, divisor)
                            T.pipe_barrier("V")
                            T.tile.mul(tmp_hi, scale, 4097.0)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_lo, tmp_hi, scale)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_hi, tmp_hi, tmp_lo)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_lo, scale, tmp_hi)
                            T.pipe_barrier("V")
                            T.tile.mul(tmp_hi, tmp_hi, 127.0)
                            T.tile.mul(tmp_lo, tmp_lo, 127.0)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_hi, maximum, tmp_hi)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_lo, tmp_hi, tmp_lo)
                            T.pipe_barrier("V")
                            T.tile.div(tmp_lo, tmp_lo, divisor)
                            T.pipe_barrier("V")
                            T.tile.add(scale, scale, tmp_lo)
                            T.pipe_barrier("V")
                            T.tile.max(scale, scale, floor)
                            T.pipe_barrier("V")
                            T.tile.min(scale, scale, 65504.0)
                            T.pipe_barrier("V")
                            T.tile.cast(half_scales, scale, "CAST_RINT", groups)
                            T.pipe_barrier("V")
                            T.tile.cast(scale, half_scales, "CAST_NONE", groups)
                            T.pipe_barrier("V")
                            # Pure-vector Dekker 1/scale on 64 groups (FP16 scale has <=11 bits -> s_lo == 0).
                            T.tile.div(inv0, ones, scale)
                            T.pipe_barrier("V")
                            T.tile.mul(inv_hi, inv0, 4097.0)
                            T.pipe_barrier("V")
                            T.tile.sub(inv_lo, inv_hi, inv0)
                            T.pipe_barrier("V")
                            T.tile.sub(inv_hi, inv_hi, inv_lo)
                            T.pipe_barrier("V")
                            T.tile.mul(tmp_hi, inv_hi, scale)
                            T.pipe_barrier("V")
                            T.tile.sub(tmp_hi, ones, tmp_hi)
                            T.pipe_barrier("V")
                            T.tile.div(inv_lo, tmp_hi, scale)
                            T.pipe_barrier("V")
                            T.tile.broadcast(inv_hi_tile, inv_hi)
                            T.tile.broadcast(inv_lo_tile, inv_lo)
                            T.pipe_barrier("V")
                            T.tile.mul(q_lo, x, inv_lo_tile)
                            T.tile.mul(x, x, inv_hi_tile)
                            T.pipe_barrier("V")
                            T.tile.add(x, x, q_lo)
                            T.pipe_barrier("V")
                            T.tile.min(x, x, 127.0)
                            T.pipe_barrier("V")
                            T.tile.max(x, x, -127.0)
                            T.pipe_barrier("V")
                            T.tile.round(x, x, groups * 64)
                            T.pipe_barrier("V")
                            T.tile.cast(rounded, x, "CAST_RINT", groups * 64)
                            T.pipe_barrier("V")
                            T.tile.cast(q, rounded, "CAST_RINT", groups * 64)
                            T.wait_flag("MTE2", "S", 1)
                            src0 = idx_ub[0]
                            contig[0] = 0
                            if (
                                src0 >= 0
                                and src0 + valid <= cap
                                and (src0 % table_rows) + valid <= table_rows
                                and (not retain_tail or base >= rows - table_rows)
                            ):
                                contig[0] = 1
                                for r in T.serial(1, valid):
                                    if idx_ub[r] != src0 + r:
                                        contig[0] = 0
                            if contig[0] != 0:
                                dst0 = src0 % table_rows if logical_capacity else src0
                                T.set_flag("V", "MTE3", 5)
                                T.wait_flag("V", "MTE3", 5)
                                T.copy(
                                    q[: valid * 8, :], flat_cache[dst0 * 8 : (dst0 + valid) * 8, :]
                                )
                                T.copy(
                                    hs_flat[: valid * 8], flat_scales[dst0 * 8 : (dst0 + valid) * 8]
                                )
                                T.copy(zero_err[:valid], errors[base : base + valid])
                            else:
                                T.set_flag("V", "S", 4)
                                T.wait_flag("V", "S", 4)
                                T.set_flag("V", "MTE3", 5)
                                T.wait_flag("V", "MTE3", 5)
                                for r in T.serial(valid):
                                    src_idx = idx_ub[r]
                                    if (
                                        src_idx >= 0
                                        and src_idx < cap
                                        and (not retain_tail or base + r >= rows - table_rows)
                                    ):
                                        dst_idx = (
                                            src_idx % table_rows if logical_capacity else src_idx
                                        )
                                        for g in T.serial(8):
                                            row_hs[g] = hs_flat[r * 8 + g]
                                        T.set_flag("S", "MTE3", 4)
                                        T.wait_flag("S", "MTE3", 4)
                                        T.copy(q[r * 8 : (r + 1) * 8, :], cache[dst_idx, :, :])
                                        T.copy(row_hs[:8], scales[dst_idx, :])
                                        T.set_flag("MTE3", "S", 4)
                                        T.wait_flag("MTE3", "S", 4)
                                        err_ub[r] = 0
                                    else:
                                        err_ub[r] = T.if_then_else(
                                            src_idx < -1 or src_idx >= cap, 1, 0
                                        )
                                T.set_flag("S", "MTE3", 5)
                                T.wait_flag("S", "MTE3", 5)
                                T.copy(err_ub[:valid], errors[base : base + valid])
                            T.set_flag("S", "MTE2", 7)
                            T.set_flag("MTE3", "V", 7)
                            T.set_flag("MTE3", "S", 7)
                            T.set_flag("MTE3", "MTE2", 7)
                            T.wait_flag("S", "MTE2", 7)
                            T.wait_flag("MTE3", "V", 7)
                            T.wait_flag("MTE3", "S", 7)
                            T.wait_flag("MTE3", "MTE2", 7)

        return main_fast.with_attr("orinfer.explicit_sync", True)

    @T.macro
    def run(source, indices, cache, scales, errors, staged):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            xb = T.alloc_ub((8, 64), "bfloat16")
            x = T.alloc_ub((8, 64), "float32")
            absolute = T.alloc_ub((8, 64), "float32")
            maximum = T.alloc_ub((8, 1), "float32")
            scale = T.alloc_ub((8, 1), "float32")
            divisor = T.alloc_ub((8, 1), "float32")
            scale_high = T.alloc_ub((8, 1), "float32")
            scale_low = T.alloc_ub((8, 1), "float32")
            half_scales = T.alloc_ub((8, 1), "float16")
            floor_half = T.alloc_ub((8, 1), "float16")
            floor = T.alloc_ub((8, 1), "float32")
            broadcast = T.alloc_ub((8, 64), "float32")
            zero = T.alloc_ub((8, 64), "float32")
            residual = T.alloc_ub((8, 64), "float32")
            high = T.alloc_ub((8, 64), "float32")
            low = T.alloc_ub((8, 64), "float32")
            product = T.alloc_ub((8, 64), "float32")
            rounded = T.alloc_ub((8, 64), "float16")
            q = T.alloc_ub((8, 64), "int8")
            y = T.alloc_ub((8, 64), "bfloat16")
            flag = T.alloc_ub((8,), "int32")
            row = cid * 2 + vid
            if row < rows:
                if staging_rows:
                    end = T.min(logical_capacity, T.max(0, indices[0]))
                    begin = T.max(0, end - 127)
                    for part in T.serial(T.ceildiv(end - begin, rows)):
                        history_index = begin + row + part * rows
                        if history_index < end:
                            physical = history_index % table_rows
                            decode_row(
                                cache,
                                scales,
                                physical,
                                q,
                                rounded,
                                x,
                                half_scales,
                                scale,
                                broadcast,
                                y,
                            )
                            T.copy(y, staged[physical, :, :])
                            T.pipe_barrier("ALL")
                source_index = indices[row]
                index = source_index % table_rows if logical_capacity else source_index
                if (
                    source_index >= 0
                    and source_index < (logical_capacity or table_rows)
                    and (not retain_tail or row >= rows - table_rows)
                ):
                    T.copy(source[row, :, :], xb)
                    T.tile.cast(x, xb, "CAST_NONE", 512)
                    T.tile.min(x, x, 8319008.0)
                    T.tile.max(x, x, -8319008.0)
                    T.tile.abs(absolute, x)
                    T.reduce_max(absolute, maximum, dim=1)
                    T.tile.fill(divisor, 127.0)
                    div_127_fp32(maximum, divisor, scale, scale_high, scale_low)
                    T.tile.fill(floor_half, 2.0**-24)
                    T.tile.cast(floor, floor_half, "CAST_NONE", 8)
                    T.tile.max(scale, scale, floor)
                    T.tile.min(scale, scale, 65504.0)
                    T.tile.cast(half_scales, scale, "CAST_RINT", 8)
                    T.tile.cast(scale, half_scales, "CAST_NONE", 8)
                    T.tile.broadcast(broadcast, scale)
                    T.tile.fill(zero, 0.0)
                    # FP16 scales fit the scalar refiner's high component
                    # exactly; the low component is zero.
                    div_fp32_rows(x, broadcast, broadcast, zero, x, residual, high, low, product)
                    T.tile.min(x, x, 127.0)
                    T.tile.max(x, x, -127.0)
                    T.tile.round(x, x, 512)
                    T.tile.cast(rounded, x, "CAST_RINT", 512)
                    T.tile.cast(q, rounded, "CAST_RINT", 512)
                    if reference_bf16:
                        T.tile.cast(rounded, q, "CAST_NONE", 512)
                        T.tile.cast(x, rounded, "CAST_NONE", 512)
                        T.tile.mul(x, x, broadcast)
                        T.tile.cast(y, x, "CAST_RINT", 512)
                        T.copy(y, cache[index, :, :])
                    else:
                        T.copy(q, cache[index, :, :])
                    if staging_rows:
                        T.tile.cast(rounded, q, "CAST_NONE", 512)
                        T.tile.cast(x, rounded, "CAST_NONE", 512)
                        T.tile.mul(x, x, broadcast)
                        T.tile.cast(y, x, "CAST_RINT", 512)
                        T.copy(y, staged[index, :, :])
                    T.copy(half_scales[:, 0], scales[index, :])
                flag[0] = T.if_then_else(
                    source_index < -1 or source_index >= (logical_capacity or table_rows), 1, 0
                )
                T.copy(flag[:1], errors[row : row + 1])
                T.pipe_barrier("ALL")

    if staging_rows:
        if reference_bf16 or staging_rows != table_rows or not logical_capacity:
            raise ValueError("Staged scatter requires matching INT8 circular cache geometry")

        @T.prim_func
        def main(
            source: T.Tensor((rows, 8, 64), "bfloat16"),
            indices: T.Tensor((rows,), "int32"),
            cache: T.Tensor((table_rows, 8, 64), dtype),
            scales: T.Tensor((table_rows, 8), "float16"),
            errors: T.Tensor((rows,), "int32"),
            staged: T.Tensor((staging_rows, 8, 64), "bfloat16"),
        ):
            run(source, indices, cache, scales, errors, staged)
    else:

        @T.prim_func
        def main(
            source: T.Tensor((rows, 8, 64), "bfloat16"),
            indices: T.Tensor((rows,), "int32"),
            cache: T.Tensor((table_rows, 8, 64), dtype),
            scales: T.Tensor((table_rows, 8), "float16"),
            errors: T.Tensor((rows,), "int32"),
        ):
            run(source, indices, cache, scales, errors, cache)

    return main


def scatter(rows, table_rows, reference_bf16=False, logical_capacity=0, retain_tail=False):
    return _scatter(rows, table_rows, reference_bf16, logical_capacity, retain_tail=retain_tail)


def scatter_staged(rows, table_rows, logical_capacity):
    """Stage contiguous current rows and their prior 127 rows without new storage."""
    return _scatter(rows, table_rows, False, logical_capacity, table_rows)


def decode_prefix(rows, capacity, ratio=1, windowed=False):
    """Decode only the aligned prefix/window needed by a prefill packet.

    One shared BF16 workspace serves all SWA layers. A compressed source's
    decoded prefix is reused by its following consumer layers.
    """
    if ratio not in (1, 2) or capacity < 1:
        raise ValueError("Invalid INT8 KV prefix geometry")

    @T.prim_func
    def main(
        cache: T.Tensor((capacity, 8, 64), "int8"),
        scales: T.Tensor((capacity, 8), "float16"),
        positions: T.Tensor((rows,), "int32"),
        out: T.Tensor((capacity, 8, 64), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(capacity, 2), is_npu=True) as (cid, vid):
            q = T.alloc_ub((8, 64), "int8")
            half_values = T.alloc_ub((8, 64), "float16")
            values = T.alloc_ub((8, 64), "float32")
            half_scales = T.alloc_ub((8, 1), "float16")
            scale = T.alloc_ub((8, 1), "float32")
            broadcast = T.alloc_ub((8, 64), "float32")
            y = T.alloc_ub((8, 64), "bfloat16")
            index = cid * 2 + vid
            begin = T.max(0, (positions[0] - 127) // 128) * 128 if windowed else 0
            end = T.min(capacity, T.ceildiv((positions[rows - 1] + 1) // ratio, 128) * 128)
            if index >= begin and index < end:
                decode_row(
                    cache,
                    scales,
                    index,
                    q,
                    half_values,
                    values,
                    half_scales,
                    scale,
                    broadcast,
                    y,
                )
                T.copy(y, out[index, :, :])
                T.pipe_barrier("ALL")

    return main


@T.macro
def gather_tile(
    swa,
    swa_scales,
    long_kv,
    long_scales,
    swa_indices,
    long_indices,
    out,
    mask,
    q,
    zeros,
    half_values,
    values,
    half_scales,
    scale,
    broadcast,
    y,
    flag,
    row,
    first,
    capacity,
    compressed_capacity,
    compressed,
    storage,
    tile_slots,
    bulk_store,
    groups,
    staged_swa,
    staged,
    staged_rows,
    async_gather,
    dma_scales,
):
    if tile_slots == 1 or not bulk_store or staged:
        T.tile.fill(y, 0.0)
    contiguous = T.alloc_ub((8,), "int32")
    scale_packets = T.alloc_ub((tile_slots * 16,), "float16")
    scale_lanes = T.alloc_ub((groups,), "float32")
    scale_blocks = T.alloc_ub((groups,), "float32")
    scale_indices = T.alloc_ub((groups,), "int32")
    scale_addresses = T.alloc_ub((groups,), "uint32")
    flat_half_scales = _contiguous_view(half_scales, (groups,))
    flat_swa_scales = _contiguous_view(swa_scales, (storage * 8,))
    flat_long_scales = _contiguous_view(long_scales, (compressed_capacity * 8,))
    if dma_scales:
        T.tile.fill(scale_packets, 0.0)
    if tile_slots > 1 and bulk_store and not staged:
        contiguous[0] = 0
        if first + tile_slots <= 128:
            # The usual SWA window is a contiguous logical interval. Verify
            # every index and the physical ring boundary before using one DMA
            # for all values and one for their group-64 FP16 scales.
            T.copy(swa_indices[row, first : first + tile_slots], flag[:tile_slots])
            source_begin = flag[0]
            if (
                source_begin >= 0
                and source_begin + tile_slots <= capacity
                and source_begin % storage + tile_slots <= storage
            ):
                contiguous[0] = 1
                for lane in T.serial(1, tile_slots):
                    if flag[lane] != source_begin + lane:
                        contiguous[0] = 0
    if tile_slots > 1 and (not staged or first >= 128):
        T.reinterpretcast(q, zeros, "int8_t")
        if tile_slots > 1 and bulk_store and not staged:
            if contiguous[0] == 0:
                T.tile.fill(zeros, 0)
                T.tile.fill(half_scales, 0.0)
            else:
                packed_scales = T.alloc_ub((tile_slots * 8,), "float16")
                T.reinterpretcast(packed_scales, half_scales, "half")
                source_begin = swa_indices[row, first] % storage
                # The pinned A2 copy lowering consumes two-dimensional regions.
                # Flatten token/group dimensions explicitly for the full tile.
                flat_swa = _contiguous_view(swa, (storage * 8, 64))
                flat_scales = _contiguous_view(swa_scales, (storage * 8,))
                T.copy(flat_swa[source_begin * 8 : (source_begin + tile_slots) * 8, :], q)
                # A flattened scale burst also avoids the 32-byte pitch of
                # narrow multi-row GM-to-UB transfers on A2.
                T.copy(
                    flat_scales[source_begin * 8 : (source_begin + tile_slots) * 8], packed_scales
                )
                T.tile.fill(flag, 0)
        else:
            T.tile.fill(zeros, 0)
            T.tile.fill(half_scales, 0.0)
    if async_gather:
        # Reserve a compiler-visible S->MTE2 event pair for this DMA-only
        # region. Offline lowering removes it and the redundant inner fences;
        # the full fences around the complete tile remain in the final code.
        T.pipe_barrier("ALL")
        T.set_flag("S", "MTE2", 7)
    for lane in T.serial(
        T.if_then_else(contiguous[0] != 0, 0, tile_slots)
        if tile_slots > 1 and bulk_store and not staged
        else tile_slots
    ):
        slot = first + lane
        flag[lane] = -1
        if slot < 128:
            source = swa_indices[row, slot]
            if source >= 0 and source < capacity:
                if staged:
                    T.copy(
                        staged_swa[source % storage, :, :],
                        staged_rows[lane * 8 : (lane + 1) * 8, :],
                    )
                else:
                    T.copy(swa[source % storage, :, :], q[lane * 8 : (lane + 1) * 8, :])
                    if tile_slots == 1:
                        T.copy(swa_scales[source % storage, :], half_scales[:, 0])
                    elif dma_scales:
                        # Give each 16-byte scale row a separate aligned UB
                        # slot; compact the live halves after all reads finish.
                        T.copy(
                            flat_swa_scales[(source % storage) * 8 : (source % storage + 1) * 8],
                            scale_packets[lane * 16 : lane * 16 + 8],
                        )
                    else:
                        # FP16 scale rows are 16 bytes; scalar packing
                        # avoids unaligned 32-byte UB DMA destinations.
                        for group in T.unroll(8):
                            half_scales[lane * 8 + group, 0] = swa_scales[source % storage, group]
                    if tile_slots == 1:
                        decode_values(
                            q, half_values, values, half_scales, scale, broadcast, y, groups
                        )
                flag[lane] = 0
        else:
            if compressed:
                source = long_indices[row, slot - 128]
                if source >= 0 and source < compressed_capacity:
                    T.copy(long_kv[source, :, :], q[lane * 8 : (lane + 1) * 8, :])
                    if tile_slots == 1:
                        T.copy(long_scales[source, :], half_scales[:, 0])
                    elif dma_scales:
                        T.copy(
                            flat_long_scales[source * 8 : (source + 1) * 8],
                            scale_packets[lane * 16 : lane * 16 + 8],
                        )
                    else:
                        for group in T.unroll(8):
                            half_scales[lane * 8 + group, 0] = long_scales[source, group]
                    if tile_slots == 1:
                        decode_values(
                            q,
                            half_values,
                            values,
                            half_scales,
                            scale,
                            broadcast,
                            y,
                            groups,
                        )
                    flag[lane] = 0
    if async_gather:
        T.wait_flag("S", "MTE2", 7)
        T.pipe_barrier("ALL")
    if dma_scales:
        if contiguous[0] == 0:
            T.tile.createvecindex(scale_lanes, 0.0)
            T.tile.mul(scale_blocks, scale_lanes, 0.125)
            T.tile.cast(scale_indices, scale_blocks, "CAST_FLOOR", groups)
            T.tile.cast(scale_blocks, scale_indices, "CAST_NONE", groups)
            T.tile.mul(scale_blocks, scale_blocks, 8.0)
            T.tile.add(scale_lanes, scale_lanes, scale_blocks)
            T.tile.mul(scale_lanes, scale_lanes, 2.0)
            T.tile.cast(scale_indices, scale_lanes, "CAST_RINT", groups)
            T.reinterpretcast(scale_addresses, scale_indices, "uint32_t")
            T.tile.gather(flat_half_scales, scale_packets, scale_addresses, 0)
    if tile_slots > 1 and (not staged or first >= 128):
        decode_values(q, half_values, values, half_scales, scale, broadcast, y, groups)
    if bulk_store:
        T.copy(y, out[row, first : first + tile_slots, :])
    else:
        for lane in T.serial(tile_slots):
            T.copy(y[lane, :], out[row, first + lane, :])
    T.copy(flag[:tile_slots], mask[row, first : first + tile_slots])
    T.pipe_barrier("ALL")


def gather_attention(
    rows,
    capacity,
    compressed_capacity,
    compressed=True,
    swa_storage_rows=0,
    tile_slots=1,
    bulk_store=False,
    reuse_long=False,
    long_selected=512,
    async_gather=False,
):
    """Gather cache rows and decode groups using one shared quantization body.

    The selected-slot tile is an offline schedule choice. Larger tiles batch
    casts and scale broadcasts across slots; every group keeps the same FP16
    scale and BF16 rounding boundary as the one-slot schedule.
    ``reuse_long`` preserves the previously gathered long slots and mask. The
    offline plan must prove their inputs and owner layout have not changed
    since a complete gather in this packet; only the SWA slots are updated.
    """
    selected = 128 + long_selected if compressed else 128
    if reuse_long and not compressed:
        raise ValueError("Long KV reuse requires compressed attention")
    storage = swa_storage_rows or capacity
    if storage < 128 or storage > capacity:
        raise ValueError("SWA storage must cover the complete sliding window")
    if tile_slots not in (1, 4, 8, 16, 32):
        raise ValueError("KV slot tiles must fit the A2 UB and divide both selected widths")
    if async_gather and tile_slots == 1:
        raise ValueError("Asynchronous gather requires independent multi-slot DMA tiles")
    groups = tile_slots * 8
    tiles = (128 if reuse_long else selected) // tile_slots

    @T.prim_func
    def main(
        swa: T.Tensor((storage, 8, 64), "int8"),
        swa_scales: T.Tensor((storage, 8), "float16"),
        long_kv: T.Tensor((compressed_capacity, 8, 64), "int8"),
        long_scales: T.Tensor((compressed_capacity, 8), "float16"),
        swa_indices: T.Tensor((rows, 128), "int32"),
        long_indices: T.Tensor((rows, long_selected), "int32"),
        out: T.Tensor((rows, selected, 512), "bfloat16"),
        mask: T.Tensor((rows, selected), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows * tiles, 2), is_npu=True) as (cid, vid):
            q = T.alloc_ub((groups, 64), "int8")
            zeros = T.alloc_ub((groups, 16), "int32")
            half_values = T.alloc_ub((min(groups, 128), 64), "float16")
            values = T.alloc_ub((min(groups, 128), 64), "float32")
            half_scales = T.alloc_ub((groups, 1), "float16")
            scale = T.alloc_ub((min(groups, 128), 1), "float32")
            broadcast = T.alloc_ub((min(groups, 128), 64), "float32")
            y = T.alloc_ub((tile_slots, 512), "bfloat16")
            staged_rows = _contiguous_view(y, (groups, 64))
            flag = T.alloc_ub((max(8, tile_slots),), "int32")
            flat = cid * 2 + vid
            row, first = flat // tiles, flat % tiles * tile_slots
            if row < rows:
                gather_tile(
                    swa,
                    swa_scales,
                    long_kv,
                    long_scales,
                    swa_indices,
                    long_indices,
                    out,
                    mask,
                    q,
                    zeros,
                    half_values,
                    values,
                    half_scales,
                    scale,
                    broadcast,
                    y,
                    flag,
                    row,
                    first,
                    capacity,
                    compressed_capacity,
                    compressed,
                    storage,
                    tile_slots,
                    bulk_store,
                    groups,
                    swa,
                    False,
                    staged_rows,
                    async_gather,
                    False,
                )

    return main.with_attr("orinfer.gather_pipeline", async_gather)
