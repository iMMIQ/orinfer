"""DSv4.1 sqrt-softplus routing, correction bias and normalized top-6 weights."""

import tilelang.language as T

from kernels.ascend.vector_math import rsqrt_fp32


@T.macro
def _score_and_select(
    x, b, padding, zero, indices, weights, row, experts, selected, output_stride, routed_scale
):
    score = T.alloc_ub((experts,), "float32")
    exponential = T.alloc_ub((experts,), "float32")
    tail = T.alloc_ub((experts,), "float32")
    correction = T.alloc_ub((experts,), "float32")
    root = T.alloc_ub((experts,), "float32")
    mask = T.alloc_ub((((experts + 255) // 256) * 32,), "uint8")
    corrected = T.alloc_ub((experts,), "float32")
    top = T.alloc_ub((2 * output_stride,), "float32")
    idx = T.alloc_ub((output_stride,), "float32")
    offsets = T.alloc_ub((output_stride,), "int32")
    unsigned_offsets = T.alloc_ub((output_stride,), "uint32")
    oi = T.alloc_ub((output_stride,), "int32")
    ow = T.alloc_ub((1, output_stride), "float32")
    denominator = T.alloc_ub((1, 1), "float32")
    T.tile.abs(exponential, x)
    T.tile.mul(exponential, exponential, -1.0)
    T.tile.exp(exponential, exponential)
    # Compensated log1p keeps negative-tail scores before selection.
    T.tile.add(tail, exponential, 1.0)
    T.tile.sub(correction, tail, 1.0)
    T.tile.sub(correction, exponential, correction)
    T.tile.div(correction, correction, tail)
    T.tile.ln(exponential, tail)
    T.tile.add(exponential, exponential, correction)
    T.tile.max(score, x, 0.0)
    T.tile.add(score, score, exponential)
    T.tile.max(score, score, 1e-30)
    rsqrt_fp32(score, root, correction)
    T.tile.mul(score, score, root)
    # Preserve tiny scores in the negative tail when 1+exp(x) rounds to 1.
    T.tile.mul(tail, x, 0.5)
    T.tile.exp(tail, tail)
    T.tile.compare(mask, x, -20.0, "LT")
    T.tile.select(score, mask, tail, score, "VSEL_TENSOR_TENSOR_MODE")
    T.tile.add(corrected, score, b)
    T.tile.topk(top, corrected, selected, experts)
    T.tile.gather_mask(idx, top, "P1010")
    for i in T.Parallel(output_stride - selected):
        idx[selected + i] = 0.0
    T.tile.mul(idx, idx, 4.0)
    T.tile.cast(offsets, idx, "CAST_RINT", output_stride)
    T.reinterpretcast(unsigned_offsets, offsets, "uint32_t")
    T.tile.gather(ow, score, unsigned_offsets, 0)
    # Vector masking keeps every UB address 32-byte aligned and
    # avoids this compiler's scalar-store cast loss after aliasing.
    T.tile.select(ow, padding, ow, zero, "VSEL_TENSOR_TENSOR_MODE")
    T.reduce_sum(ow, denominator, dim=1)
    T.tile.div(ow, ow, denominator[0, 0])
    T.tile.mul(ow, ow, routed_scale)
    T.tile.div(idx, idx, 4.0)
    T.tile.cast(oi, idx, "CAST_RINT", output_stride)
    for i in T.Parallel(output_stride - selected):
        oi[selected + i] = -1
    T.copy(oi, indices[row, :])
    T.copy(ow[0, :], weights[row, :])


def route(rows, experts=384, selected=6, routed_scale=1.5, vision_bias=False):
    output_stride = (selected + 7) // 8 * 8

    @T.macro
    def compute(logits, b, indices, weights, row):
        x = T.alloc_ub((experts,), "float32")
        lanes = T.alloc_ub((64,), "float32")
        padding = T.alloc_ub((32,), "uint8")
        zero = T.alloc_ub((1, output_stride), "float32")
        T.copy(logits[row, :], x)
        T.tile.createvecindex(lanes, 0.0)
        T.tile.fill(zero, 0.0)
        T.tile.compare(padding, lanes, float(selected), "LT")
        _score_and_select(
            x,
            b,
            padding,
            zero,
            indices,
            weights,
            row,
            experts,
            selected,
            output_stride,
            routed_scale,
        )

    if vision_bias:

        @T.prim_func
        def main(
            logits: T.Tensor((rows, experts), "float32"),
            bias: T.Tensor((experts,), "float32"),
            indices: T.Tensor((rows, output_stride), "int32"),
            weights: T.Tensor((rows, output_stride), "float32"),
            image_bias: T.Tensor((experts,), "float32"),
            image_rows: T.Tensor((rows,), "int32"),
        ):
            with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
                b = T.alloc_ub((experts,), "float32")
                row = cid * 2 + vid
                if row < rows:
                    if image_rows[row] != 0:
                        T.copy(image_bias, b)
                    else:
                        T.copy(bias, b)
                    compute(logits, b, indices, weights, row)
    else:

        @T.prim_func
        def main(
            logits: T.Tensor((rows, experts), "float32"),
            bias: T.Tensor((experts,), "float32"),
            indices: T.Tensor((rows, output_stride), "int32"),
            weights: T.Tensor((rows, output_stride), "float32"),
        ):
            with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
                b = T.alloc_ub((experts,), "float32")
                row = cid * 2 + vid
                if row < rows:
                    T.copy(bias, b)
                    compute(logits, b, indices, weights, row)

    return main


def reduce_route(
    rows,
    experts=384,
    tile_n=128,
    splits=5,
    selected=6,
    routed_scale=1.5,
    vision_bias=False,
):
    """Fused split-K partial reduction and DSv4.1 sqrt-softplus routing (20-AIC persistent)."""
    if experts % tile_n or tile_n not in (32, 64, 128) or splits not in (5, 8, 10):
        raise ValueError("Invalid fused router partial layout")
    blocks = experts // tile_n
    output_stride = (selected + 7) // 8 * 8

    if vision_bias and blocks * splits * tile_n * 4 * 2 <= 98304:
        from kernels.ascend.kv_int8 import _contiguous_view

        @T.prim_func
        def main_fast(
            partials: T.Tensor((rows, blocks, splits, tile_n), "float32"),
            bias: T.Tensor((experts,), "float32"),
            indices: T.Tensor((rows, output_stride), "int32"),
            weights: T.Tensor((rows, output_stride), "float32"),
            image_bias: T.Tensor((experts,), "float32"),
            image_rows: T.Tensor((rows,), "int32"),
        ):
            flat_partials = _contiguous_view(partials, (rows, blocks * splits, tile_n))
            with T.Kernel(20, is_npu=True) as (cid, vid):
                T.reads(
                    partials[0:rows, 0:blocks, 0:splits, 0:tile_n],
                    bias[0:experts],
                    image_bias[0:experts],
                    image_rows[0:rows],
                )
                T.writes(indices[0:rows, 0:output_stride], weights[0:rows, 0:output_stride])
                with T.Scope("V"):
                    b_txt = T.alloc_ub((experts,), "float32")
                    b_img = T.alloc_ub((experts,), "float32")
                    p0 = T.alloc_ub((blocks * splits, tile_n), "float32")
                    p1 = T.alloc_ub((blocks * splits, tile_n), "float32")
                    red = T.alloc_ub((1, tile_n), "float32")
                    x = T.alloc_ub((experts,), "float32")
                    score = T.alloc_ub((experts,), "float32")
                    exponential = T.alloc_ub((experts,), "float32")
                    tail = T.alloc_ub((experts,), "float32")
                    correction = T.alloc_ub((experts,), "float32")
                    root = T.alloc_ub((experts,), "float32")
                    mask = T.alloc_ub((((experts + 255) // 256) * 32,), "uint8")
                    corrected = T.alloc_ub((experts,), "float32")
                    top = T.alloc_ub((2 * output_stride,), "float32")
                    idx = T.alloc_ub((output_stride,), "float32")
                    offsets = T.alloc_ub((output_stride,), "int32")
                    unsigned_offsets = T.alloc_ub((output_stride,), "uint32")
                    oi0 = T.alloc_ub((output_stride,), "int32")
                    ow0 = T.alloc_ub((1, output_stride), "float32")
                    oi1 = T.alloc_ub((output_stride,), "int32")
                    ow1 = T.alloc_ub((1, output_stride), "float32")
                    denominator = T.alloc_ub((1, 1), "float32")
                    lanes = T.alloc_ub((64,), "float32")
                    padding = T.alloc_ub((32,), "uint8")
                    zero = T.alloc_ub((1, output_stride), "float32")
                    aiv = cid * 2 + vid
                    n_steps = T.ceildiv(T.max(0, rows - aiv), 40)
                    if n_steps > 0:
                        T.copy(bias, b_txt)
                        T.copy(image_bias, b_img)
                        T.tile.createvecindex(lanes, 0.0)
                        T.tile.fill(zero, 0.0)
                        T.pipe_barrier("V")
                        T.tile.compare(padding, lanes, float(selected), "LT")
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.copy(flat_partials[aiv, :, :], p0)
                        T.set_flag("MTE2", "V", 1)
                        for step in T.serial(n_steps):
                            row = aiv + step * 40
                            if step + 1 < n_steps:
                                nrow = row + 40
                                if (step + 1) % 2 == 0:
                                    T.wait_flag("V", "MTE2", 1)
                                    T.copy(flat_partials[nrow, :, :], p0)
                                    T.set_flag("MTE2", "V", 1)
                                else:
                                    if step >= 1:
                                        T.wait_flag("V", "MTE2", 2)
                                    T.copy(flat_partials[nrow, :, :], p1)
                                    T.set_flag("MTE2", "V", 2)
                            if step % 2 == 0:
                                T.wait_flag("MTE2", "V", 1)
                                for blk in T.unroll(blocks):
                                    T.reduce_sum(
                                        p0[blk * splits : (blk + 1) * splits, :], red, dim=0
                                    )
                                    T.pipe_barrier("V")
                                    T.copy(red[0, :], x[blk * tile_n : (blk + 1) * tile_n])
                                    T.pipe_barrier("V")
                                if step + 2 < n_steps:
                                    T.set_flag("V", "MTE2", 1)
                            else:
                                T.wait_flag("MTE2", "V", 2)
                                for blk in T.unroll(blocks):
                                    T.reduce_sum(
                                        p1[blk * splits : (blk + 1) * splits, :], red, dim=0
                                    )
                                    T.pipe_barrier("V")
                                    T.copy(red[0, :], x[blk * tile_n : (blk + 1) * tile_n])
                                    T.pipe_barrier("V")
                                if step + 2 < n_steps:
                                    T.set_flag("V", "MTE2", 2)
                            T.tile.abs(exponential, x)
                            T.pipe_barrier("V")
                            T.tile.mul(exponential, exponential, -1.0)
                            T.pipe_barrier("V")
                            T.tile.exp(exponential, exponential)
                            T.pipe_barrier("V")
                            T.tile.add(tail, exponential, 1.0)
                            T.pipe_barrier("V")
                            T.tile.sub(correction, tail, 1.0)
                            T.pipe_barrier("V")
                            T.tile.sub(correction, exponential, correction)
                            T.pipe_barrier("V")
                            T.tile.div(correction, correction, tail)
                            T.tile.ln(exponential, tail)
                            T.pipe_barrier("V")
                            T.tile.add(exponential, exponential, correction)
                            T.tile.max(score, x, 0.0)
                            T.pipe_barrier("V")
                            T.tile.add(score, score, exponential)
                            T.pipe_barrier("V")
                            T.tile.max(score, score, 1e-30)
                            T.pipe_barrier("V")
                            rsqrt_fp32(score, root, correction)
                            T.pipe_barrier("V")
                            T.tile.mul(score, score, root)
                            T.tile.mul(tail, x, 0.5)
                            T.pipe_barrier("V")
                            T.tile.exp(tail, tail)
                            T.tile.compare(mask, x, -20.0, "LT")
                            T.pipe_barrier("V")
                            T.tile.select(score, mask, tail, score, "VSEL_TENSOR_TENSOR_MODE")
                            T.pipe_barrier("V")
                            if image_rows[row] != 0:
                                T.tile.add(corrected, score, b_img)
                            else:
                                T.tile.add(corrected, score, b_txt)
                            T.pipe_barrier("V")
                            T.tile.topk(top, corrected, selected, experts)
                            T.pipe_barrier("V")
                            T.tile.gather_mask(idx, top, "P1010")
                            T.set_flag("V", "S", 3)
                            T.wait_flag("V", "S", 3)
                            for i in T.serial(output_stride - selected):
                                idx[selected + i] = 0.0
                            T.set_flag("S", "V", 3)
                            T.wait_flag("S", "V", 3)
                            T.tile.mul(idx, idx, 4.0)
                            T.pipe_barrier("V")
                            T.tile.cast(offsets, idx, "CAST_RINT", output_stride)
                            T.pipe_barrier("V")
                            T.reinterpretcast(unsigned_offsets, offsets, "uint32_t")
                            if step % 2 == 0:
                                if step >= 2:
                                    T.wait_flag("MTE3", "V", 4)
                                    T.wait_flag("MTE3", "S", 4)
                                T.tile.gather(ow0, score, unsigned_offsets, 0)
                                T.pipe_barrier("V")
                                T.tile.select(ow0, padding, ow0, zero, "VSEL_TENSOR_TENSOR_MODE")
                                T.pipe_barrier("V")
                                T.reduce_sum(ow0, denominator, dim=1)
                                T.tile.div(idx, idx, 4.0)
                                T.set_flag("V", "S", 4)
                                T.wait_flag("V", "S", 4)
                                T.tile.div(ow0, ow0, denominator[0, 0])
                                T.tile.cast(oi0, idx, "CAST_RINT", output_stride)
                                T.pipe_barrier("V")
                                T.tile.mul(ow0, ow0, routed_scale)
                                T.set_flag("V", "S", 5)
                                T.wait_flag("V", "S", 5)
                                for i in T.serial(output_stride - selected):
                                    oi0[selected + i] = -1
                                T.set_flag("V", "MTE3", 4)
                                T.set_flag("S", "MTE3", 4)
                                T.wait_flag("V", "MTE3", 4)
                                T.wait_flag("S", "MTE3", 4)
                                T.copy(oi0, indices[row, :])
                                T.copy(ow0[0, :], weights[row, :])
                                if step + 2 < n_steps:
                                    T.set_flag("MTE3", "V", 4)
                                    T.set_flag("MTE3", "S", 4)
                            else:
                                if step >= 2:
                                    T.wait_flag("MTE3", "V", 5)
                                    T.wait_flag("MTE3", "S", 5)
                                T.tile.gather(ow1, score, unsigned_offsets, 0)
                                T.pipe_barrier("V")
                                T.tile.select(ow1, padding, ow1, zero, "VSEL_TENSOR_TENSOR_MODE")
                                T.pipe_barrier("V")
                                T.reduce_sum(ow1, denominator, dim=1)
                                T.tile.div(idx, idx, 4.0)
                                T.set_flag("V", "S", 4)
                                T.wait_flag("V", "S", 4)
                                T.tile.div(ow1, ow1, denominator[0, 0])
                                T.tile.cast(oi1, idx, "CAST_RINT", output_stride)
                                T.pipe_barrier("V")
                                T.tile.mul(ow1, ow1, routed_scale)
                                T.set_flag("V", "S", 5)
                                T.wait_flag("V", "S", 5)
                                for i in T.serial(output_stride - selected):
                                    oi1[selected + i] = -1
                                T.set_flag("V", "MTE3", 5)
                                T.set_flag("S", "MTE3", 5)
                                T.wait_flag("V", "MTE3", 5)
                                T.wait_flag("S", "MTE3", 5)
                                T.copy(oi1, indices[row, :])
                                T.copy(ow1[0, :], weights[row, :])
                                if step + 2 < n_steps:
                                    T.set_flag("MTE3", "V", 5)
                                    T.set_flag("MTE3", "S", 5)
                        T.pipe_barrier("ALL")

        return (
            main_fast.with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr(
                "orinfer.component_sources",
                ["kernels/ascend/vector_math.py", "kernels/ascend/kv_int8.py"],
            )
        )

    @T.macro
    def _reduce_and_route(partials, b, indices, weights, row, padding, zero):
        p = T.alloc_ub((splits, tile_n), "float32")
        red = T.alloc_ub((1, tile_n), "float32")
        x = T.alloc_ub((experts,), "float32")
        for blk in T.serial(blocks):
            T.copy(partials[row, blk, :, :], p)
            T.reduce_sum(p, red, dim=0)
            T.copy(red[0, :], x[blk * tile_n : (blk + 1) * tile_n])
        _score_and_select(
            x,
            b,
            padding,
            zero,
            indices,
            weights,
            row,
            experts,
            selected,
            output_stride,
            routed_scale,
        )
        T.set_flag("MTE3", "V", 7)
        T.wait_flag("MTE3", "V", 7)

    if vision_bias:

        @T.prim_func
        def main(
            partials: T.Tensor((rows, blocks, splits, tile_n), "float32"),
            bias: T.Tensor((experts,), "float32"),
            indices: T.Tensor((rows, output_stride), "int32"),
            weights: T.Tensor((rows, output_stride), "float32"),
            image_bias: T.Tensor((experts,), "float32"),
            image_rows: T.Tensor((rows,), "int32"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                b = T.alloc_ub((experts,), "float32")
                lanes = T.alloc_ub((64,), "float32")
                padding = T.alloc_ub((32,), "uint8")
                zero = T.alloc_ub((1, output_stride), "float32")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.tile.createvecindex(lanes, 0.0)
                    T.tile.fill(zero, 0.0)
                    T.tile.compare(padding, lanes, float(selected), "LT")
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        if image_rows[row] != 0:
                            T.copy(image_bias, b)
                        else:
                            T.copy(bias, b)
                        _reduce_and_route(partials, b, indices, weights, row, padding, zero)
    else:

        @T.prim_func
        def main(
            partials: T.Tensor((rows, blocks, splits, tile_n), "float32"),
            bias: T.Tensor((experts,), "float32"),
            indices: T.Tensor((rows, output_stride), "int32"),
            weights: T.Tensor((rows, output_stride), "float32"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                b = T.alloc_ub((experts,), "float32")
                lanes = T.alloc_ub((64,), "float32")
                padding = T.alloc_ub((32,), "uint8")
                zero = T.alloc_ub((1, output_stride), "float32")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(bias, b)
                    T.tile.createvecindex(lanes, 0.0)
                    T.tile.fill(zero, 0.0)
                    T.tile.compare(padding, lanes, float(selected), "LT")
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        _reduce_and_route(partials, b, indices, weights, row, padding, zero)

    return main


def regroup(rows, experts=384, local=48, selected=6, base=0, pad_last=True):
    """Regroup router indices into expert-major rows for this rank.

    The scan order matches the host reference exactly: local experts in
    ascending order, then token row, then route lane. Unmatched gather lanes
    stay -1. With pad_last, the final expert absorbs unused row capacity for
    compatibility with host-routed packets. Otherwise counts describe only
    valid routes; consumers must accept a total below the tensor capacity.
    Only the first `selected` lanes carry routes.
    """
    lanes = (selected + 7) // 8 * 8
    packed = rows * selected

    @T.prim_func
    def main(
        indices: T.Tensor((rows, lanes), "int32"),
        gather: T.Tensor((packed,), "int32"),
        restore: T.Tensor((rows, lanes), "int32"),
        counts: T.Tensor((local,), "int64"),
        errors: T.Tensor((rows + 1,), "int32"),
    ):
        with T.Kernel(1, is_npu=True) as (cid, vid):
            # Keep the flag and counter on the same scalar core. A Vector
            # copy of the flag would race the Cube scalar counter's GM cache
            # line, especially when both fit in a single 32-byte span.
            errors[0] = 0
            # The scan counter lives in the last errors slot: a global scalar
            # read-modify-write, because this codegen cannot pre-allocate a
            # unified-buffer cell that only scalar code mutates.
            errors[rows] = 0
            for slot in T.serial(packed):
                gather[slot] = -1
            for row in T.serial(rows):
                for lane in T.serial(lanes):
                    restore[row, lane] = -1
            for expert in T.serial(local):
                begin = errors[rows]
                for row in T.serial(rows):
                    for lane in T.serial(selected):
                        if indices[row, lane] == base + expert:
                            position = errors[rows]
                            gather[position] = row
                            restore[row, lane] = position
                            errors[rows] = position + 1
                counts[expert] = T.cast(errors[rows] - begin, "int64")
            if pad_last:
                counts[local - 1] = counts[local - 1] + T.cast(packed - errors[rows], "int64")
            for row in T.serial(rows):
                for lane in T.serial(selected):
                    if indices[row, lane] < 0 or indices[row, lane] >= experts:
                        errors[0] = 1

    return main
