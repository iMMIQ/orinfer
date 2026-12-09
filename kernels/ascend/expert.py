"""Shared A8 bit decomposition and fused grouped-GMM SwiGLU/A8 boundary.

GMM applies channel scales before its FP16 partial boundary. The epilogue
combines those scaled planes before the existing BF16 projection/activation.
"""

import tilelang.language as T

from kernels.ascend.quantization import COMPONENT_SOURCES, quantize_bf16_row


@T.macro
def split_row(x, packed, row, reduction):
    xf = T.alloc_ub((reduction,), "float16")
    high = T.alloc_ub((reduction,), "float16")
    high4 = T.alloc_ub((reduction,), "int4")
    low4 = T.alloc_ub((reduction,), "int4")
    high_bytes = T.alloc_ub((reduction // 2,), "int8")
    low_bytes = T.alloc_ub((reduction // 2,), "int8")
    T.tile.cast(xf, x, "CAST_NONE", reduction)
    T.tile.mul(high, xf, 0.0625)
    T.tile.cast(high4, high, "CAST_FLOOR", reduction)
    T.tile.cast(high, high4, "CAST_NONE", reduction)
    T.tile.mul(high, high, 16.0)
    T.tile.sub(xf, xf, high)
    T.tile.add(xf, xf, -8.0)
    T.tile.cast(low4, xf, "CAST_NONE", reduction)
    T.set_flag("V", "MTE3", 7)
    T.wait_flag("V", "MTE3", 7)
    T.reinterpretcast(high_bytes, high4, "int8_t")
    T.reinterpretcast(low_bytes, low4, "int8_t")
    T.copy(high_bytes, packed[row * 2, :])
    T.copy(low_bytes, packed[row * 2 + 1, :])


@T.macro
def _dequant_swiglu_row(
    raw,
    bias,
    token_scale,
    row,
    width,
    ri0,
    ri1,
    high,
    low,
    projected,
    gb,
    ub,
    gate,
    up,
    exponential,
    gated,
):
    T.copy(raw[row * 2 : row * 2 + 1, :], ri0)
    T.copy(raw[row * 2 + 1 : row * 2 + 2, :], ri1)
    T.tile.cast(high, ri0, "CAST_NONE", width * 2)
    T.tile.cast(low, ri1, "CAST_NONE", width * 2)
    T.tile.mul(high, high, 16.0)
    T.tile.add(high, high, low)
    T.tile.add(high, high, bias)
    T.tile.mul(high, high, token_scale[row])
    T.tile.cast(projected, high, "CAST_RINT", width * 2)
    T.copy(projected[:, :width], gb)
    T.copy(projected[:, width:], ub)
    T.tile.cast(gate, gb, "CAST_NONE", width)
    T.tile.cast(up, ub, "CAST_NONE", width)
    T.tile.min(gate, gate, 10.0)
    T.tile.min(up, up, 10.0)
    T.tile.max(up, up, -10.0)
    T.tile.mul(exponential, gate, -1.0)
    T.tile.exp(exponential, exponential)
    T.tile.add(exponential, exponential, 1.0)
    T.tile.div(gate, gate, exponential)
    T.tile.mul(up, up, gate)
    T.tile.cast(gated, up, "CAST_RINT", width)


def gather_split(rows, table_rows, width, experts, table_stride=0, slots=20):
    """Gather live rows directly into paired signed INT4 planes and counts.

    Persistent 20-slot (40-AIV) 1-wave schedule sums active rows from `groups`,
    balances `[0..active)` evenly across all 40 AIVs with targeted pipe flags,
    and vector-zeros trailing `[active..rows)` metadata without touching dead
    5 KB activation rows.
    """
    stride = table_stride or width
    if width % 64 or stride < width or stride % 32 or experts < 1 or experts % 4:
        raise ValueError("Split gather requires aligned K, stride and expert counts")
    if slots not in (20, 24, 32, 48, 64):
        raise ValueError("Unsupported split gather slot count")
    block = 64

    @T.prim_func
    def main(
        table: T.Tensor((table_rows, stride), "int8"),
        scales: T.Tensor((table_rows,), "float32"),
        indices: T.Tensor((rows,), "int32"),
        groups: T.Tensor((experts,), "int64"),
        packed: T.Tensor((rows * 2, width // 2), "int8"),
        out_scales: T.Tensor((rows,), "float32"),
        errors: T.Tensor((rows,), "int32"),
        split_groups: T.Tensor((experts,), "int64"),
    ):
        with T.Kernel(slots, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                x = T.alloc_ub((width,), "int8")
                zeros = T.alloc_ub((width // 2,), "int16")
                xf = T.alloc_ub((width,), "float16")
                high = T.alloc_ub((width,), "float16")
                high4 = T.alloc_ub((width,), "int4")
                low4 = T.alloc_ub((width,), "int4")
                hi_b = T.alloc_ub((width // 2,), "int8")
                lo_b = T.alloc_ub((width // 2,), "int8")
                scale = T.alloc_ub((8,), "float32")
                idx_ub = T.alloc_ub((block,), "int32")
                scale_ub = T.alloc_ub((block,), "float32")
                err_ub = T.alloc_ub((block,), "int32")
                zero_f = T.alloc_ub((block,), "float32")
                zero_i = T.alloc_ub((block,), "int32")
                counts64 = T.alloc_ub((experts,), "int64")
                counts32 = T.alloc_ub((experts * 2,), "int32")
                doubled64 = T.alloc_ub((experts,), "int64")
                total_buf = T.alloc_ub((8,), "int32")
                T.reinterpretcast(x, zeros, "int8_t")
                T.reinterpretcast(counts32, counts64, "int32_t")
                T.reinterpretcast(doubled64, counts32, "int64_t")
                lane = cid * 2 + vid
                lanes = slots * 2

                T.copy(groups, counts64)
                T.set_flag("MTE2", "S", 5)
                T.wait_flag("MTE2", "S", 5)
                total_buf[0] = 0
                for e in T.serial(experts):
                    total_buf[0] = total_buf[0] + T.cast(counts64[e], "int32")
                active = T.max(0, T.min(rows, total_buf[0]))
                if lane == 0:
                    T.set_flag("S", "V", 5)
                    T.wait_flag("S", "V", 5)
                    T.tile.mul(counts32, counts32, 2)
                    T.set_flag("V", "MTE3", 7)
                    T.wait_flag("V", "MTE3", 7)
                    T.copy(doubled64, split_groups)

                per_aiv = T.ceildiv(active, lanes)
                my_start = lane * per_aiv
                my_end = T.min(active, my_start + per_aiv)
                my_count = T.max(0, my_end - my_start)
                n_chunks = T.ceildiv(my_count, block)
                for ch in T.serial(n_chunks):
                    base = my_start + ch * block
                    valid = T.min(block, my_end - base)
                    T.tile.fill(scale_ub, 0.0)
                    T.tile.fill(err_ub, 0)
                    T.copy(indices[base : base + valid], idx_ub[:valid])
                    T.set_flag("MTE2", "S", 4)
                    T.wait_flag("MTE2", "S", 4)
                    T.set_flag("V", "S", 4)
                    T.wait_flag("V", "S", 4)
                    for j in T.serial(valid):
                        index = idx_ub[j]
                        if index != -1:
                            if index >= 0 and index < table_rows:
                                T.copy(table[index, :width], x)
                                T.copy(scales[index : index + 1], scale[:1])
                                T.set_flag("MTE2", "V", 3)
                                T.set_flag("MTE2", "S", 3)
                                T.wait_flag("MTE2", "V", 3)
                                T.tile.cast(xf, x, "CAST_NONE", width)
                                T.wait_flag("MTE2", "S", 3)
                                scale_ub[j] = scale[0]
                                T.set_flag("S", "MTE2", 1)
                                T.wait_flag("S", "MTE2", 1)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            else:
                                T.tile.fill(zeros, 0)
                                err_ub[j] = 1
                                T.pipe_barrier("V")
                                T.tile.cast(xf, x, "CAST_NONE", width)
                            T.pipe_barrier("V")
                            T.tile.mul(high, xf, 0.0625)
                            T.pipe_barrier("V")
                            T.tile.cast(high4, high, "CAST_FLOOR", width)
                            T.pipe_barrier("V")
                            T.tile.cast(high, high4, "CAST_NONE", width)
                            T.pipe_barrier("V")
                            T.tile.mul(high, high, 16.0)
                            T.pipe_barrier("V")
                            T.tile.sub(xf, xf, high)
                            T.pipe_barrier("V")
                            T.tile.add(xf, xf, -8.0)
                            T.pipe_barrier("V")
                            T.tile.cast(low4, xf, "CAST_NONE", width)
                            T.set_flag("V", "MTE3", 7)
                            T.wait_flag("V", "MTE3", 7)
                            T.reinterpretcast(hi_b, high4, "int8_t")
                            T.reinterpretcast(lo_b, low4, "int8_t")
                            T.copy(hi_b, packed[(base + j) * 2, :])
                            T.copy(lo_b, packed[(base + j) * 2 + 1, :])
                            T.set_flag("MTE3", "V", 6)
                            T.wait_flag("MTE3", "V", 6)
                    T.set_flag("S", "MTE3", 4)
                    T.wait_flag("S", "MTE3", 4)
                    T.set_flag("S", "MTE2", 2)
                    T.wait_flag("S", "MTE2", 2)
                    T.copy(scale_ub[:valid], out_scales[base : base + valid])
                    T.copy(err_ub[:valid], errors[base : base + valid])
                    T.set_flag("MTE3", "V", 5)
                    T.wait_flag("MTE3", "V", 5)

                tail = rows - active
                if tail > 0:
                    T.tile.fill(zero_f, 0.0)
                    T.tile.fill(zero_i, 0)
                    T.set_flag("V", "MTE3", 2)
                    T.wait_flag("V", "MTE3", 2)
                    tail_chunks = T.ceildiv(tail, block)
                    for step in T.serial(T.ceildiv(T.max(0, tail_chunks - lane), lanes)):
                        tb = active + (lane + step * lanes) * block
                        tv = T.min(block, rows - tb)
                        T.copy(zero_f[:tv], out_scales[tb : tb + tv])
                        T.copy(zero_i[:tv], errors[tb : tb + tv])

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources", COMPONENT_SOURCES
    )


def finish(rows, width, experts, tile_n=256, slots=20):
    if width % tile_n or tile_n % 32 or slots not in (20, 24, 32, 48, 64):
        raise ValueError("Invalid grouped epilogue geometry")
    # Default 24-slot callers from existing plans map cleanly to 20 slots (40 AIVs = 1 wave on 910B3).
    launch_slots = 20 if slots == 24 else slots

    @T.prim_func
    def main_full(
        raw: T.Tensor((rows * 2, width * 2), "float16"),
        assist: T.Tensor((experts, width * 2), "float32"),
        token_scale: T.Tensor((rows,), "float32"),
        groups: T.Tensor((experts,), "int64"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(launch_slots, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                prefix = T.alloc_ub((8,), "int32")
                prefix[0] = 0
                ri0 = T.alloc_ub((1, width * 2), "float16")
                ri1 = T.alloc_ub((1, width * 2), "float16")
                high = T.alloc_ub((1, width * 2), "float32")
                low = T.alloc_ub((1, width * 2), "float32")
                bias = T.alloc_ub((1, width * 2), "float32")
                projected = T.alloc_ub((1, width * 2), "bfloat16")
                gb = T.alloc_ub((1, width), "bfloat16")
                ub = T.alloc_ub((1, width), "bfloat16")
                gate = T.alloc_ub((1, width), "float32")
                up = T.alloc_ub((1, width), "float32")
                exponential = T.alloc_ub((1, width), "float32")
                gated = T.alloc_ub((1, width), "bfloat16")
                lane = cid * 2 + vid
                lanes = launch_slots * 2
                for expert in T.serial(experts):
                    start = prefix[0]
                    cursor = start % lanes
                    count = T.min(rows - start, T.max(0, T.cast(groups[expert], "int32")))
                    if lane >= cursor:
                        prefix[1] = lane - cursor
                    else:
                        prefix[1] = lane + lanes - cursor
                    first = prefix[1]
                    items = T.ceildiv(T.max(0, count - first), lanes)
                    if items > 0:
                        T.copy(assist[expert : expert + 1, :], bias)
                    for item in T.serial(items):
                        row = start + first + item * lanes
                        _dequant_swiglu_row(
                            raw,
                            bias,
                            token_scale,
                            row,
                            width,
                            ri0,
                            ri1,
                            high,
                            low,
                            projected,
                            gb,
                            ub,
                            gate,
                            up,
                            exponential,
                            gated,
                        )
                        quantize_bf16_row(gated, out, scales, row, width)
                    prefix[0] = start + count

    if tile_n == width:
        return main_full.with_attr("orinfer.explicit_cross_sync", True).with_attr(
            "orinfer.component_sources", COMPONENT_SOURCES
        )

    @T.prim_func
    def main(
        raw: T.Tensor((rows * 2, width * 2), "float16"),
        assist: T.Tensor((experts, width * 2), "float32"),
        token_scale: T.Tensor((rows,), "float32"),
        groups: T.Tensor((experts,), "int64"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(launch_slots, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                prefix = T.alloc_ub((8,), "int32")
                prefix[0] = 0
                ri = T.alloc_ub((2, width * 2), "float16")
                rf = T.alloc_ub((2, width * 2), "float32")
                high = T.alloc_ub((1, tile_n * 2), "float32")
                low = T.alloc_ub((1, tile_n * 2), "float32")
                bias = T.alloc_ub((1, tile_n * 2), "float32")
                projected = T.alloc_ub((1, tile_n * 2), "bfloat16")
                gb = T.alloc_ub((1, tile_n), "bfloat16")
                ub = T.alloc_ub((1, tile_n), "bfloat16")
                gate = T.alloc_ub((1, tile_n), "float32")
                up = T.alloc_ub((1, tile_n), "float32")
                exponential = T.alloc_ub((1, tile_n), "float32")
                boundary = T.alloc_ub((1, tile_n), "bfloat16")
                gated = T.alloc_ub((1, width), "bfloat16")
                for expert in T.serial(experts):
                    start = prefix[0]
                    cursor = start % (launch_slots * 2)
                    count = T.min(rows - start, T.max(0, T.cast(groups[expert], "int32")))
                    lane = cid * 2 + vid
                    if lane >= cursor:
                        prefix[1] = lane - cursor
                    else:
                        prefix[1] = lane + launch_slots * 2 - cursor
                    first = prefix[1]
                    for item in T.serial(T.ceildiv(T.max(0, count - first), launch_slots * 2)):
                        row = start + first + item * launch_slots * 2
                        T.copy(raw[row * 2 : row * 2 + 2, :], ri)
                        T.tile.cast(rf, ri, "CAST_NONE", width * 4)
                        for column in T.serial(width // tile_n):
                            T.copy(rf[0, column * tile_n : (column + 1) * tile_n], high[0, :tile_n])
                            T.copy(
                                rf[0, width + column * tile_n : width + (column + 1) * tile_n],
                                high[0, tile_n:],
                            )
                            T.copy(rf[1, column * tile_n : (column + 1) * tile_n], low[0, :tile_n])
                            T.copy(
                                rf[1, width + column * tile_n : width + (column + 1) * tile_n],
                                low[0, tile_n:],
                            )
                            T.tile.mul(high, high, 16.0)
                            T.tile.add(high, high, low)
                            T.copy(
                                assist[expert, column * tile_n : (column + 1) * tile_n],
                                bias[0, :tile_n],
                            )
                            T.copy(
                                assist[
                                    expert, width + column * tile_n : width + (column + 1) * tile_n
                                ],
                                bias[0, tile_n:],
                            )
                            T.tile.add(high, high, bias)
                            T.tile.mul(high, high, token_scale[row])
                            T.tile.cast(projected, high, "CAST_RINT", 2 * tile_n)
                            T.copy(projected[:, :tile_n], gb)
                            T.copy(projected[:, tile_n:], ub)
                            T.tile.cast(gate, gb, "CAST_NONE", tile_n)
                            T.tile.cast(up, ub, "CAST_NONE", tile_n)
                            T.tile.min(gate, gate, 10.0)
                            T.tile.min(up, up, 10.0)
                            T.tile.max(up, up, -10.0)
                            T.tile.mul(exponential, gate, -1.0)
                            T.tile.exp(exponential, exponential)
                            T.tile.add(exponential, exponential, 1.0)
                            T.tile.div(gate, gate, exponential)
                            T.tile.mul(up, up, gate)
                            T.tile.cast(boundary, up, "CAST_RINT", tile_n)
                            T.copy(boundary, gated[:, column * tile_n : (column + 1) * tile_n])
                        quantize_bf16_row(gated, out, scales, row, width)
                    prefix[0] = start + count

    return main.with_attr("orinfer.explicit_cross_sync", True).with_attr(
        "orinfer.component_sources", COMPONENT_SOURCES
    )


def finish_split(rows, width, experts, slots=20):
    """Fused up_proj W4A4 epilogue + SwiGLU + A8 quantization directly into paired INT4 planes."""
    if width % 64 or slots not in (20, 24, 32, 48, 64):
        raise ValueError("Invalid split grouped epilogue geometry")
    launch_slots = 20 if slots == 24 else slots
    # Contiguous per-AIV 2-row batched SwiGLU/quant/split with double-buffered MTE2/MTE3 and
    # exact S-pipe Dekker reciprocal multiplication fits <= 156 KiB UB for width <= 2304 (bit-exact).
    if width <= 2304:
        from kernels.ascend.kv_int8 import _contiguous_view

        ts_block = 64
        w2 = width * 2

        @T.prim_func
        def main_contig_2buf(
            raw: T.Tensor((rows * 2, width * 2), "float16"),
            assist: T.Tensor((experts, width * 2), "float32"),
            token_scale: T.Tensor((rows,), "float32"),
            groups: T.Tensor((experts,), "int64"),
            packed: T.Tensor((rows * 2, width // 2), "int8"),
            scales: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(launch_slots, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    prefix = T.alloc_ub((8,), "int32")
                    grp_ub = T.alloc_ub((experts,), "int64")
                    ri0 = T.alloc_ub((2, w2), "float16")
                    ri1 = T.alloc_ub((2, w2), "float16")
                    bias = T.alloc_ub((1, w2), "float32")
                    high = T.alloc_ub((1, w2), "float32")
                    low = T.alloc_ub((1, w2), "float32")
                    a2 = _contiguous_view(high, (2, width))
                    res2 = _contiguous_view(low, (2, width))
                    prod2 = T.alloc_ub((2, width), "float32")
                    gb2 = T.alloc_ub((2, width), "bfloat16")
                    ub2 = T.alloc_ub((2, width), "bfloat16")
                    rnd2 = T.alloc_ub((2, width), "float16")
                    hif2 = T.alloc_ub((2, width), "float16")
                    hi4_0 = T.alloc_ub((2, width), "int4")
                    lo4_0 = T.alloc_ub((2, width), "int4")
                    hi4_1 = T.alloc_ub((2, width), "int4")
                    lo4_1 = T.alloc_ub((2, width), "int4")
                    hi_b0 = T.alloc_ub((2, width // 2), "int8")
                    lo_b0 = T.alloc_ub((2, width // 2), "int8")
                    hi_b1 = T.alloc_ub((2, width // 2), "int8")
                    lo_b1 = T.alloc_ub((2, width // 2), "int8")
                    max2 = T.alloc_ub((2, 1), "float32")
                    ts_buf = T.alloc_ub((ts_block,), "float32")
                    out_sc_buf = T.alloc_ub((ts_block,), "float32")
                    inv_hi_b = T.alloc_ub((8,), "float32")
                    inv_lo_b = T.alloc_ub((8,), "float32")
                    T.copy(groups, grp_ub)
                    T.set_flag("MTE2", "S", 4)
                    T.wait_flag("MTE2", "S", 4)
                    prefix[0] = 0
                    for e in T.serial(experts):
                        prefix[0] = prefix[0] + T.max(0, T.cast(grp_ub[e], "int32"))
                    active = T.min(rows, prefix[0])
                    lane = cid * 2 + vid
                    lanes = launch_slots * 2
                    per_aiv = T.ceildiv(active, lanes)
                    my_start = lane * per_aiv
                    my_end = T.min(active, my_start + per_aiv)
                    prefix[0] = 0
                    for expert_idx in T.serial(experts):
                        e_start = prefix[0]
                        count = T.min(rows - e_start, T.max(0, T.cast(grp_ub[expert_idx], "int32")))
                        e_end = e_start + count
                        lo = T.max(e_start, my_start)
                        hi = T.min(e_end, my_end)
                        n_rows = T.max(0, hi - lo)
                        if n_rows > 0:
                            T.copy(assist[expert_idx : expert_idx + 1, :], bias)
                            T.set_flag("MTE2", "V", 0)
                            T.wait_flag("MTE2", "V", 0)
                            n_chunks = T.ceildiv(n_rows, ts_block)
                            for ch in T.serial(n_chunks):
                                ch_base = lo + ch * ts_block
                                ch_len = T.min(ts_block, hi - ch_base)
                                T.copy(token_scale[ch_base : ch_base + ch_len], ts_buf[:ch_len])
                                T.set_flag("MTE2", "S", 5)
                                T.wait_flag("MTE2", "S", 5)
                                T.copy(raw[ch_base * 2 : ch_base * 2 + 2, :], ri0)
                                T.set_flag("MTE2", "V", 1)
                                if ch_len > 1:
                                    T.copy(
                                        raw[(ch_base + 1) * 2 : (ch_base + 1) * 2 + 2, :],
                                        ri1,
                                    )
                                    T.set_flag("MTE2", "V", 2)
                                n_pairs = T.ceildiv(ch_len, 2)
                                for p in T.serial(n_pairs):
                                    j0 = p * 2
                                    row0 = ch_base + j0
                                    has1 = j0 + 1 < ch_len
                                    T.wait_flag("MTE2", "V", 1)
                                    T.tile.cast(high, ri0[0:1, :], "CAST_NONE", w2)
                                    T.tile.cast(low, ri0[1:2, :], "CAST_NONE", w2)
                                    if j0 + 2 < ch_len:
                                        T.set_flag("V", "MTE2", 1)
                                    T.pipe_barrier("V")
                                    T.tile.mul(high, high, 16.0)
                                    T.pipe_barrier("V")
                                    T.tile.add(high, high, low)
                                    T.pipe_barrier("V")
                                    T.tile.add(high, high, bias)
                                    T.pipe_barrier("V")
                                    T.tile.mul(high, high, ts_buf[j0])
                                    T.pipe_barrier("V")
                                    T.tile.cast(gb2[0:1, :], high[:, :width], "CAST_RINT", width)
                                    T.tile.cast(ub2[0:1, :], high[:, width:], "CAST_RINT", width)
                                    if j0 + 2 < ch_len:
                                        T.wait_flag("V", "MTE2", 1)
                                        T.copy(
                                            raw[(row0 + 2) * 2 : (row0 + 2) * 2 + 2, :],
                                            ri0,
                                        )
                                        T.set_flag("MTE2", "V", 1)
                                    if has1:
                                        T.wait_flag("MTE2", "V", 2)
                                        T.pipe_barrier("V")
                                        T.tile.cast(high, ri1[0:1, :], "CAST_NONE", w2)
                                        T.tile.cast(low, ri1[1:2, :], "CAST_NONE", w2)
                                        if j0 + 3 < ch_len:
                                            T.set_flag("V", "MTE2", 2)
                                        T.pipe_barrier("V")
                                        T.tile.mul(high, high, 16.0)
                                        T.pipe_barrier("V")
                                        T.tile.add(high, high, low)
                                        T.pipe_barrier("V")
                                        T.tile.add(high, high, bias)
                                        T.pipe_barrier("V")
                                        T.tile.mul(high, high, ts_buf[j0 + 1])
                                        T.pipe_barrier("V")
                                        T.tile.cast(
                                            gb2[1:2, :], high[:, :width], "CAST_RINT", width
                                        )
                                        T.tile.cast(
                                            ub2[1:2, :], high[:, width:], "CAST_RINT", width
                                        )
                                        if j0 + 3 < ch_len:
                                            T.wait_flag("V", "MTE2", 2)
                                            T.copy(
                                                raw[(row0 + 3) * 2 : (row0 + 3) * 2 + 2, :],
                                                ri1,
                                            )
                                            T.set_flag("MTE2", "V", 2)
                                    T.pipe_barrier("V")
                                    T.tile.cast(a2, gb2, "CAST_NONE", w2)
                                    T.tile.cast(res2, ub2, "CAST_NONE", w2)
                                    T.pipe_barrier("V")
                                    T.tile.min(a2, a2, 10.0)
                                    T.tile.min(res2, res2, 10.0)
                                    T.pipe_barrier("V")
                                    T.tile.max(res2, res2, -10.0)
                                    T.tile.mul(prod2, a2, -1.0)
                                    T.pipe_barrier("V")
                                    T.tile.exp(prod2, prod2)
                                    T.pipe_barrier("V")
                                    T.tile.add(prod2, prod2, 1.0)
                                    T.pipe_barrier("V")
                                    T.tile.div(a2, a2, prod2)
                                    T.pipe_barrier("V")
                                    T.tile.mul(res2, res2, a2)
                                    T.pipe_barrier("V")
                                    T.tile.cast(gb2, res2, "CAST_RINT", w2)
                                    T.pipe_barrier("V")
                                    T.tile.cast(a2, gb2, "CAST_NONE", w2)
                                    T.pipe_barrier("V")
                                    T.tile.abs(prod2, a2)
                                    T.pipe_barrier("V")
                                    T.reduce_max(prod2, max2, dim=1)
                                    T.set_flag("V", "S", 2)
                                    T.wait_flag("V", "S", 2)
                                    for bi in T.serial(2):
                                        m_val = T.max(max2[bi, 0], T.float32(1e-12))
                                        s0 = m_val / T.float32(127.0)
                                        s0_hi = T.reinterpret(
                                            "float32",
                                            T.bitwise_and(
                                                T.reinterpret("uint32", s0), T.uint32(4294963200)
                                            ),
                                        )
                                        s0_lo = s0 - s0_hi
                                        s_rem = (
                                            m_val - s0_hi * T.float32(127.0)
                                        ) - s0_lo * T.float32(127.0)
                                        s_val = s0 + s_rem / T.float32(127.0)
                                        if j0 + bi < ch_len:
                                            out_sc_buf[j0 + bi] = s_val
                                        s_hi = T.reinterpret(
                                            "float32",
                                            T.bitwise_and(
                                                T.reinterpret("uint32", s_val),
                                                T.uint32(4294963200),
                                            ),
                                        )
                                        s_lo = s_val - s_hi
                                        inv0 = T.float32(1.0) / s_val
                                        inv_hi = T.reinterpret(
                                            "float32",
                                            T.bitwise_and(
                                                T.reinterpret("uint32", inv0),
                                                T.uint32(4294963200),
                                            ),
                                        )
                                        rem = (T.float32(1.0) - s_hi * inv_hi) - s_lo * inv_hi
                                        inv_hi_b[bi] = inv_hi
                                        inv_lo_b[bi] = rem * inv0
                                    T.set_flag("S", "V", 2)
                                    T.wait_flag("S", "V", 2)
                                    T.tile.mul(prod2[0:1, :], a2[0:1, :], inv_lo_b[0])
                                    T.tile.mul(a2[0:1, :], a2[0:1, :], inv_hi_b[0])
                                    T.tile.mul(prod2[1:2, :], a2[1:2, :], inv_lo_b[1])
                                    T.tile.mul(a2[1:2, :], a2[1:2, :], inv_hi_b[1])
                                    T.pipe_barrier("V")
                                    T.tile.add(a2, a2, prod2)
                                    T.pipe_barrier("V")
                                    T.tile.min(a2, a2, 127.0)
                                    T.pipe_barrier("V")
                                    T.tile.max(a2, a2, -127.0)
                                    T.pipe_barrier("V")
                                    T.tile.round(a2, a2, w2)
                                    T.pipe_barrier("V")
                                    T.tile.cast(rnd2, a2, "CAST_RINT", w2)
                                    T.pipe_barrier("V")
                                    T.tile.mul(hif2, rnd2, 0.0625)
                                    T.pipe_barrier("V")
                                    if p % 2 == 0:
                                        if p >= 2:
                                            T.wait_flag("MTE3", "V", 3)
                                        T.tile.cast(hi4_0, hif2, "CAST_FLOOR", w2)
                                        T.pipe_barrier("V")
                                        T.tile.cast(hif2, hi4_0, "CAST_NONE", w2)
                                        T.pipe_barrier("V")
                                        T.tile.mul(hif2, hif2, 16.0)
                                        T.pipe_barrier("V")
                                        T.tile.sub(rnd2, rnd2, hif2)
                                        T.pipe_barrier("V")
                                        T.tile.add(rnd2, rnd2, -8.0)
                                        T.pipe_barrier("V")
                                        T.tile.cast(lo4_0, rnd2, "CAST_NONE", w2)
                                        T.set_flag("V", "MTE3", 3)
                                        T.wait_flag("V", "MTE3", 3)
                                        T.reinterpretcast(hi_b0, hi4_0, "int8_t")
                                        T.reinterpretcast(lo_b0, lo4_0, "int8_t")
                                        T.copy(hi_b0[0, :], packed[row0 * 2, :])
                                        T.copy(lo_b0[0, :], packed[row0 * 2 + 1, :])
                                        if has1:
                                            T.copy(hi_b0[1, :], packed[(row0 + 1) * 2, :])
                                            T.copy(lo_b0[1, :], packed[(row0 + 1) * 2 + 1, :])
                                        if p + 2 < n_pairs:
                                            T.set_flag("MTE3", "V", 3)
                                    else:
                                        if p >= 2:
                                            T.wait_flag("MTE3", "V", 4)
                                        T.tile.cast(hi4_1, hif2, "CAST_FLOOR", w2)
                                        T.pipe_barrier("V")
                                        T.tile.cast(hif2, hi4_1, "CAST_NONE", w2)
                                        T.pipe_barrier("V")
                                        T.tile.mul(hif2, hif2, 16.0)
                                        T.pipe_barrier("V")
                                        T.tile.sub(rnd2, rnd2, hif2)
                                        T.pipe_barrier("V")
                                        T.tile.add(rnd2, rnd2, -8.0)
                                        T.pipe_barrier("V")
                                        T.tile.cast(lo4_1, rnd2, "CAST_NONE", w2)
                                        T.set_flag("V", "MTE3", 4)
                                        T.wait_flag("V", "MTE3", 4)
                                        T.reinterpretcast(hi_b1, hi4_1, "int8_t")
                                        T.reinterpretcast(lo_b1, lo4_1, "int8_t")
                                        T.copy(hi_b1[0, :], packed[row0 * 2, :])
                                        T.copy(lo_b1[0, :], packed[row0 * 2 + 1, :])
                                        if has1:
                                            T.copy(hi_b1[1, :], packed[(row0 + 1) * 2, :])
                                            T.copy(lo_b1[1, :], packed[(row0 + 1) * 2 + 1, :])
                                        if p + 2 < n_pairs:
                                            T.set_flag("MTE3", "V", 4)
                                T.pipe_barrier("ALL")
                                T.copy(out_sc_buf[:ch_len], scales[ch_base : ch_base + ch_len])
                                T.pipe_barrier("ALL")
                        prefix[0] = e_end

        return (
            main_contig_2buf.with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr("orinfer.component_sources", COMPONENT_SOURCES)
        )

    @T.prim_func
    def main(
        raw: T.Tensor((rows * 2, width * 2), "float16"),
        assist: T.Tensor((experts, width * 2), "float32"),
        token_scale: T.Tensor((rows,), "float32"),
        groups: T.Tensor((experts,), "int64"),
        packed: T.Tensor((rows * 2, width // 2), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(launch_slots, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                prefix = T.alloc_ub((8,), "int32")
                prefix[0] = 0
                grp_ub = T.alloc_ub((experts,), "int64")
                ri = T.alloc_ub((2, width * 2), "float16")
                high = T.alloc_ub((1, width * 2), "float32")
                low = T.alloc_ub((1, width * 2), "float32")
                bias = T.alloc_ub((1, width * 2), "float32")
                gb = T.alloc_ub((1, width), "bfloat16")
                ub = T.alloc_ub((1, width), "bfloat16")
                gate = T.alloc_ub((1, width), "float32")
                up = T.alloc_ub((1, width), "float32")
                exponential = T.alloc_ub((1, width), "float32")
                gated = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((8,), "float32")
                rounded = T.alloc_ub((width,), "float16")
                hi_f = T.alloc_ub((width,), "float16")
                hi4 = T.alloc_ub((width,), "int4")
                lo4 = T.alloc_ub((width,), "int4")
                hi_b = T.alloc_ub((width // 2,), "int8")
                lo_b = T.alloc_ub((width // 2,), "int8")
                ts_ub = T.alloc_ub((8,), "float32")
                T.copy(groups, grp_ub)
                T.set_flag("MTE2", "S", 4)
                T.wait_flag("MTE2", "S", 4)
                lane = cid * 2 + vid
                lanes = launch_slots * 2
                for expert_idx in T.serial(experts):
                    start = prefix[0]
                    cursor = start % lanes
                    count = T.min(rows - start, T.max(0, T.cast(grp_ub[expert_idx], "int32")))
                    if lane >= cursor:
                        prefix[1] = lane - cursor
                    else:
                        prefix[1] = lane + lanes - cursor
                    first = prefix[1]
                    items = T.ceildiv(T.max(0, count - first), lanes)
                    if items > 0:
                        T.copy(assist[expert_idx : expert_idx + 1, :], bias)
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                    for item in T.serial(items):
                        row = start + first + item * lanes
                        T.copy(raw[row * 2 : row * 2 + 2, :], ri)
                        T.copy(token_scale[row : row + 1], ts_ub[:1])
                        T.set_flag("MTE2", "V", 1)
                        T.set_flag("MTE2", "S", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(high, ri[0:1, :], "CAST_NONE", width * 2)
                        T.tile.cast(low, ri[1:2, :], "CAST_NONE", width * 2)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(high, high, 16.0)
                        T.pipe_barrier("V")
                        T.tile.add(high, high, low)
                        T.pipe_barrier("V")
                        T.tile.add(high, high, bias)
                        T.wait_flag("MTE2", "S", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(high, high, ts_ub[0])
                        T.set_flag("S", "MTE2", 1)
                        T.wait_flag("S", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.cast(gb, high[:, :width], "CAST_RINT", width)
                        T.tile.cast(ub, high[:, width:], "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(gate, gb, "CAST_NONE", width)
                        T.tile.cast(up, ub, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.min(gate, gate, 10.0)
                        T.tile.min(up, up, 10.0)
                        T.pipe_barrier("V")
                        T.tile.max(up, up, -10.0)
                        T.tile.mul(exponential, gate, -1.0)
                        T.pipe_barrier("V")
                        T.tile.exp(exponential, exponential)
                        T.pipe_barrier("V")
                        T.tile.add(exponential, exponential, 1.0)
                        T.pipe_barrier("V")
                        T.tile.div(gate, gate, exponential)
                        T.pipe_barrier("V")
                        T.tile.mul(up, up, gate)
                        T.pipe_barrier("V")
                        T.tile.cast(gated, up, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(a, gated, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.abs(product, a)
                        T.pipe_barrier("V")
                        T.reduce_max(product, maximum, dim=1)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        m_val = T.max(maximum[0, 0], T.float32(1e-12))
                        s0 = m_val / T.float32(127.0)
                        s0_hi = T.reinterpret(
                            "float32",
                            T.bitwise_and(T.reinterpret("uint32", s0), T.uint32(4294963200)),
                        )
                        s0_lo = s0 - s0_hi
                        s_rem = (m_val - s0_hi * T.float32(127.0)) - s0_lo * T.float32(127.0)
                        s_val = s0 + s_rem / T.float32(127.0)
                        scale[0] = s_val
                        s_hi = T.reinterpret(
                            "float32",
                            T.bitwise_and(T.reinterpret("uint32", s_val), T.uint32(4294963200)),
                        )
                        s_lo = s_val - s_hi
                        inv0 = T.float32(1.0) / s_val
                        inv_hi = T.reinterpret(
                            "float32",
                            T.bitwise_and(T.reinterpret("uint32", inv0), T.uint32(4294963200)),
                        )
                        rem = (T.float32(1.0) - s_hi * inv_hi) - s_lo * inv_hi
                        inv_lo = rem * inv0
                        T.set_flag("S", "MTE3", 2)
                        T.tile.mul(product, a, inv_lo)
                        T.tile.mul(a, a, inv_hi)
                        T.wait_flag("S", "MTE3", 2)
                        T.copy(scale[:1], scales[row : row + 1])
                        T.pipe_barrier("V")
                        T.tile.add(a, a, product)
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a[0, :], "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.mul(hi_f, rounded, 0.0625)
                        T.pipe_barrier("V")
                        T.tile.cast(hi4, hi_f, "CAST_FLOOR", width)
                        T.pipe_barrier("V")
                        T.tile.cast(hi_f, hi4, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.mul(hi_f, hi_f, 16.0)
                        T.pipe_barrier("V")
                        T.tile.sub(rounded, rounded, hi_f)
                        T.pipe_barrier("V")
                        T.tile.add(rounded, rounded, -8.0)
                        T.pipe_barrier("V")
                        T.tile.cast(lo4, rounded, "CAST_NONE", width)
                        T.set_flag("V", "MTE3", 3)
                        T.wait_flag("V", "MTE3", 3)
                        T.reinterpretcast(hi_b, hi4, "int8_t")
                        T.reinterpretcast(lo_b, lo4, "int8_t")
                        T.copy(hi_b, packed[row * 2, :])
                        T.copy(lo_b, packed[row * 2 + 1, :])
                        T.set_flag("MTE3", "V", 3)
                        T.set_flag("MTE3", "S", 2)
                        T.wait_flag("MTE3", "V", 3)
                        T.wait_flag("MTE3", "S", 2)
                    if items > 0:
                        T.set_flag("V", "MTE2", 0)
                        T.wait_flag("V", "MTE2", 0)
                    prefix[0] = start + count

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources", COMPONENT_SOURCES
    )
