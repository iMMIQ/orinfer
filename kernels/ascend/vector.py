"""A2 vector kernels. Python is used only for offline compilation and validation.

All reductions and activation arithmetic use FP32. BF16 stores are explicit
model boundaries; the integer projection inputs retain signed A8 precision.
"""

import math

import tilelang.language as T

from kernels.ascend.quantization import COMPONENT_SOURCES, quantize_bf16_row, row_quantizer
from kernels.ascend.vector_math import div_127_fp32, div_fp32_rows, rsqrt_fp32


def mean_sections(rows, width=5120, branches=4, sections=3, section=0):
    """Capture one HC-mean feature into a shared, row-major feature packet."""

    @T.prim_func
    def main(
        residual: T.Tensor((rows, branches, width), "bfloat16"),
        features: T.Tensor((rows, sections, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            half = T.alloc_ub((1, width), "bfloat16")
            value = T.alloc_ub((1, width), "float32")
            total = T.alloc_ub((1, width), "float32")
            row = cid * 2 + vid
            if row < rows:
                T.tile.fill(total, 0.0)
                for branch in T.serial(branches):
                    T.copy(residual[row, branch : branch + 1, :], half)
                    T.tile.cast(value, half, "CAST_NONE", width)
                    T.tile.add(total, total, value)
                T.tile.mul(total, total, 1.0 / branches)
                T.tile.cast(half, total, "CAST_RINT", width)
                T.copy(half, features[row, section : section + 1, :])

    return main


def confidence(rows, width=5120, rank=256, block_size=5):
    """FP32 confidence from pre-norm draft hidden and the previous-token embedding."""
    size = width + rank

    @T.prim_func
    def main(
        hidden: T.Tensor((rows * block_size, width), "bfloat16"),
        embedding: T.Tensor((rows, rank), "bfloat16"),
        weight: T.Tensor((size,), "float32"),
        probabilities: T.Tensor((rows * block_size,), "float32"),
        step_index: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            half = T.alloc_ub((1, size), "bfloat16")
            value = T.alloc_ub((1, size), "float32")
            w = T.alloc_ub((1, size), "float32")
            total = T.alloc_ub((1, 1), "float32")
            one = T.alloc_ub((1, 1), "float32")
            result = T.alloc_ub((1, 1), "float32")
            row = cid * 2 + vid
            if row < rows:
                step = step_index[0]
                T.copy(
                    hidden[row * block_size + step : row * block_size + step + 1, :],
                    half[:, :width],
                )
                T.copy(embedding[row : row + 1, :], half[:, width:])
                T.copy(weight[:], w[0, :])
                T.tile.cast(value, half, "CAST_NONE", size)
                T.tile.mul(value, value, w)
                T.reduce_sum(value, total, dim=1)
                T.tile.mul(total, total, -1.0)
                T.tile.min(total, total, 80.0)
                T.tile.exp(total, total)
                T.tile.add(total, total, 1.0)
                T.tile.fill(one, 1.0)
                T.tile.div(result, one, total)
                T.copy(
                    result[:, :1],
                    probabilities[row * block_size + step : row * block_size + step + 1],
                )

    return main


def rms_norm(rows, width, eps=1e-20):
    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "bfloat16"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            xb = T.alloc_ub((1, width), "bfloat16")
            wb = T.alloc_ub((1, width), "bfloat16")
            a = T.alloc_ub((1, width), "float32")
            w = T.alloc_ub((1, width), "float32")
            square = T.alloc_ub((1, width), "float32")
            total = T.alloc_ub((1, 1), "float32")
            root = T.alloc_ub((1, 1), "float32")
            correction = T.alloc_ub((1, 1), "float32")
            inverse = T.alloc_ub((1, width), "float32")
            y = T.alloc_ub((1, width), "bfloat16")
            row = cid * 2 + vid
            if row < rows:
                T.copy(x[row : row + 1, :], xb)
                T.copy(weight[:], wb)
                T.tile.cast(a, xb, "CAST_NONE", width)
                T.tile.cast(w, wb, "CAST_NONE", width)
                T.tile.mul(square, a, a)
                T.reduce_sum(square, total, dim=1)
                T.tile.div(total, total, float(width))
                T.tile.add(total, total, eps)
                rsqrt_fp32(total, root, correction)
                T.tile.broadcast(inverse, root)
                T.tile.mul(a, a, inverse)
                T.tile.mul(a, a, w)
                T.tile.cast(y, a, "CAST_RINT", width)
                T.copy(y, out[row : row + 1, :])

    return main


def quantize(rows, width, fp16_query_scale=False, tile_rows=1):
    if tile_rows != 1:
        return _quantize_rows(rows, width, fp16_query_scale, tile_rows)
    scale_dtype = "float16" if fp16_query_scale else "float32"
    quantize_row = row_quantizer(width, fp16_query_scale)

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), scale_dtype),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((1, width), "bfloat16")
            scale = T.alloc_ub((1, 1), "float32")
            half_scale = T.alloc_ub((1, 1), "float16")
            y = T.alloc_ub((1, width), "int8")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(x[row : row + 1, :], xb)
                    quantize_row(xb, y, scale, half_scale)
                    T.copy(y, out[row : row + 1, :])
                    if fp16_query_scale:
                        T.tile.cast(half_scale, scale, "CAST_RINT", 1)
                        T.copy(half_scale, scales[row : row + 1])
                    else:
                        T.copy(scale, scales[row : row + 1])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def _quantize_rows(rows, width, fp16_query_scale, tile_rows):
    if tile_rows not in (2, 4, 8, 16, 32) or width % 32 or tile_rows * width > 4096:
        raise ValueError("A2 quantization rows require an aligned tile of at most 4096 elements")
    scale_dtype = "float16" if fp16_query_scale else "float32"

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), scale_dtype),
    ):
        with T.Kernel(T.ceildiv(rows, tile_rows * 2), is_npu=True) as (cid, vid):
            xb = T.alloc_ub((tile_rows, width), "bfloat16")
            a = T.alloc_ub((tile_rows, width), "float32")
            absolute = T.alloc_ub((tile_rows, width), "float32")
            maximum = T.alloc_ub((tile_rows, 1), "float32")
            scale = T.alloc_ub((tile_rows, 1), "float32")
            divisor = T.alloc_ub((tile_rows, 1), "float32")
            scale_residual = T.alloc_ub((tile_rows, 1), "float32")
            scale_negative = T.alloc_ub((tile_rows, 1), "float32")
            scale_high = T.alloc_ub((tile_rows, 1), "float32")
            scale_low = T.alloc_ub((tile_rows, 1), "float32")
            half_scale = T.alloc_ub((tile_rows, 1), "float16")
            scale_tile = T.alloc_ub((tile_rows, width), "float32")
            high_tile = T.alloc_ub((tile_rows, width), "float32")
            low_tile = T.alloc_ub((tile_rows, width), "float32")
            residual = T.alloc_ub((tile_rows, width), "float32")
            quotient_low = T.alloc_ub((tile_rows, width), "float32")
            product = T.alloc_ub((tile_rows, width), "float32")
            rounded = T.alloc_ub((tile_rows, width), "float16")
            y = T.alloc_ub((tile_rows, width), "int8")
            first = (cid * 2 + vid) * tile_rows
            if first < rows:
                valid = T.min(tile_rows, rows - first)
                T.tile.fill(xb, 0.0)
                T.copy(x[first : first + valid, :], xb[:valid, :])
                T.tile.cast(a, xb, "CAST_NONE", tile_rows * width)
                T.tile.abs(absolute, a)
                T.reduce_max(absolute, maximum, dim=1)
                T.tile.max(maximum, maximum, 1e-12)
                T.tile.fill(divisor, 127.0)
                div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                if fp16_query_scale:
                    T.tile.fill(half_scale, 2.0**-24)
                    T.tile.cast(scale_negative, half_scale, "CAST_NONE", tile_rows)
                    T.tile.cast(half_scale, scale, "CAST_RINT", tile_rows)
                    T.tile.cast(scale, half_scale, "CAST_NONE", tile_rows)
                    T.tile.max(scale, scale, scale_negative)
                for h in T.serial(tile_rows):
                    scale_high[h, 0] = T.reinterpret(
                        "float32",
                        T.bitwise_and(T.reinterpret("uint32", scale[h, 0]), T.uint32(4294963200)),
                    )
                T.tile.sub(scale_low, scale, scale_high)
                T.tile.broadcast(scale_tile, scale)
                T.tile.broadcast(high_tile, scale_high)
                T.tile.broadcast(low_tile, scale_low)
                div_fp32_rows(
                    a,
                    scale_tile,
                    high_tile,
                    low_tile,
                    a,
                    residual,
                    absolute,
                    quotient_low,
                    product,
                )
                T.tile.min(a, a, 127.0)
                T.tile.max(a, a, -127.0)
                T.tile.round(a, a, tile_rows * width)
                T.tile.cast(rounded, a, "CAST_RINT", tile_rows * width)
                T.tile.cast(y, rounded, "CAST_RINT", tile_rows * width)
                T.copy(y[:valid, :], out[first : first + valid, :])
                if fp16_query_scale:
                    T.tile.cast(half_scale, scale, "CAST_RINT", tile_rows)
                    T.copy(half_scale[:valid, 0], scales[first : first + valid])
                else:
                    T.copy(scale[:valid, 0], scales[first : first + valid])

    return main


def swiglu(rows, width, limit=10.0):
    @T.prim_func
    def main(
        gate: T.Tensor((rows, width), "bfloat16"),
        up: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            gb = T.alloc_ub((1, width), "bfloat16")
            ub = T.alloc_ub((1, width), "bfloat16")
            g = T.alloc_ub((1, width), "float32")
            u = T.alloc_ub((1, width), "float32")
            exponential = T.alloc_ub((1, width), "float32")
            y = T.alloc_ub((1, width), "bfloat16")
            row = cid * 2 + vid
            if row < rows:
                T.copy(gate[row : row + 1, :], gb)
                T.copy(up[row : row + 1, :], ub)
                T.tile.cast(g, gb, "CAST_NONE", width)
                T.tile.cast(u, ub, "CAST_NONE", width)
                T.tile.min(g, g, limit)
                T.tile.min(u, u, limit)
                T.tile.max(u, u, -limit)
                T.tile.mul(exponential, g, -1.0)
                T.tile.exp(exponential, exponential)
                T.tile.add(exponential, exponential, 1.0)
                T.tile.div(g, g, exponential)
                T.tile.mul(u, g, u)
                T.tile.cast(y, u, "CAST_RINT", width)
                T.copy(y, out[row : row + 1, :])

    return main


def swiglu_quant(rows, width, limit=10.0):
    """Fused SiLU-and-up gate with per-row INT8 quantization.

    Bit-exact with the separate swiglu -> quantize pair: the gated FP32 row
    rounds through BF16 exactly as the standalone kernels do.
    """

    @T.prim_func
    def main(
        gate: T.Tensor((rows, width), "bfloat16"),
        up: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            gb = T.alloc_ub((1, width), "bfloat16")
            ub = T.alloc_ub((1, width), "bfloat16")
            g = T.alloc_ub((1, width), "float32")
            u = T.alloc_ub((1, width), "float32")
            exponential = T.alloc_ub((1, width), "float32")
            y = T.alloc_ub((1, width), "bfloat16")
            row = cid * 2 + vid
            if row < rows:
                T.copy(gate[row, :], gb)
                T.copy(up[row, :], ub)
                T.tile.cast(g, gb, "CAST_NONE", width)
                T.tile.cast(u, ub, "CAST_NONE", width)
                T.tile.min(g, g, limit)
                T.tile.min(u, u, limit)
                T.tile.max(u, u, -limit)
                T.tile.mul(exponential, g, -1.0)
                T.tile.exp(exponential, exponential)
                T.tile.add(exponential, exponential, 1.0)
                T.tile.div(g, g, exponential)
                T.tile.mul(u, g, u)
                T.tile.cast(y, u, "CAST_RINT", width)
                quantize_bf16_row(y, out, scales, row, width)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def mhc_split_sinkhorn(rows, iterations=20, eps=1e-6, vector_rows=True, tile_rows=1):
    """Padded row strides: 24 mixes in 32 lanes, four gates in eight lanes."""
    if tile_rows != 1:
        return _mhc_split_sinkhorn_rows(rows, iterations, eps, tile_rows)

    @T.prim_func
    def main(
        mixes: T.Tensor((rows, 32), "float32"),
        scale: T.Tensor((8,), "float32"),
        base: T.Tensor((32,), "float32"),
        pre: T.Tensor((rows, 8), "float32"),
        post: T.Tensor((rows, 8), "float32"),
        combination: T.Tensor((rows, 16), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            m = T.alloc_ub((32,), "float32")
            s = T.alloc_ub((8,), "float32")
            b = T.alloc_ub((32,), "float32")
            expanded_scale = T.alloc_ub((32,), "float32")
            p = T.alloc_ub((8,), "float32")
            q = T.alloc_ub((8,), "float32")
            # A2 vector rows require 32-byte UB alignment, including 4x4 HC.
            a = T.alloc_ub((4, 8), "float32")
            r = T.alloc_ub((8,), "float32")
            c = T.alloc_ub((1, 8), "float32")
            row_divisor = T.alloc_ub((4, 8), "float32")
            column_divisor = T.alloc_ub((4, 8), "float32")
            indices = T.alloc_ub((32,), "float32")
            integer_indices = T.alloc_ub((32,), "int32")
            offsets = T.alloc_ub((32,), "uint32")
            row = cid * 2 + vid
            if row < rows:
                T.copy(mixes[row, :], m)
                T.copy(scale, s)
                T.copy(base, b)
                T.tile.fill(expanded_scale, 0.0)
                for i in T.serial(4):
                    expanded_scale[i] = s[0]
                    expanded_scale[4 + i] = s[1]
                for i in T.serial(16):
                    expanded_scale[8 + i] = s[2]
                T.tile.mul(m, m, expanded_scale)
                T.tile.add(m, m, b)
                T.tile.fill(p, 0.0)
                T.tile.fill(q, 0.0)
                for i in T.serial(4):
                    p[i] = m[i]
                    q[i] = m[4 + i]
                T.tile.sigmoid(p, p)
                T.tile.sigmoid(q, q)
                T.tile.add(p, p, eps)
                T.tile.mul(q, q, 2.0)
                for i in T.Parallel(4):
                    p[4 + i] = 0.0
                    q[4 + i] = 0.0
                T.tile.fill(a, 0.0)
                for i in T.serial(4):
                    for j in T.serial(4):
                        a[i, j] = m[8 + i * 4 + j]
                if vector_rows:
                    T.tile.createvecindex(indices, 0.0)
                    T.tile.mul(indices, indices, 0.125)
                    T.tile.cast(integer_indices, indices, "CAST_FLOOR", 32)
                    T.tile.cast(indices, integer_indices, "CAST_NONE", 32)
                    T.tile.mul(indices, indices, 4.0)
                    T.tile.cast(integer_indices, indices, "CAST_RINT", 32)
                    T.reinterpretcast(offsets, integer_indices, "uint32_t")
                T.reduce_max(a, r, dim=1, real_shape=[4, 4])
                if vector_rows:
                    T.tile.gather(row_divisor, r, offsets, 0)
                else:
                    for i in T.serial(4):
                        T.tile.fill(row_divisor[i, :], r[i])
                T.tile.sub(a, a, row_divisor)
                T.tile.exp(a, a)
                T.reduce_sum(a, r, dim=1, real_shape=[4, 4])
                if vector_rows:
                    T.tile.gather(row_divisor, r, offsets, 0)
                else:
                    for i in T.serial(4):
                        T.tile.fill(row_divisor[i, :], r[i])
                T.tile.div(a, a, row_divisor)
                T.tile.add(a, a, eps)
                T.reduce_sum(a, c, dim=0)
                T.tile.add(c, c, eps)
                T.tile.broadcast(column_divisor, c)
                T.tile.div(a, a, column_divisor)
                for _ in T.serial(iterations - 1):
                    T.reduce_sum(a, r, dim=1, real_shape=[4, 4])
                    T.tile.add(r, r, eps)
                    if vector_rows:
                        T.tile.gather(row_divisor, r, offsets, 0)
                    else:
                        for i in T.serial(4):
                            T.tile.fill(row_divisor[i, :], r[i])
                    T.tile.div(a, a, row_divisor)
                    T.reduce_sum(a, c, dim=0)
                    T.tile.add(c, c, eps)
                    T.tile.broadcast(column_divisor, c)
                    T.tile.div(a, a, column_divisor)
                T.copy(p, pre[row, :])
                T.copy(q, post[row, :])
                for i in T.serial(4):
                    T.copy(a[i, :4], combination[row, i * 4 : i * 4 + 4])

    return main


def mhc_normalized_sinkhorn(
    rows, width=5120, iterations=20, eps=1e-6, tile_rows=32, splits=8, fast_sync=False
):
    """Normalize and emit mHC gates in one pass with identical FP32 boundaries."""
    return _mhc_split_sinkhorn_rows(
        rows,
        iterations,
        eps,
        tile_rows,
        normalization_width=width,
        splits=splits,
        fast_sync=fast_sync,
    )


def _mhc_split_sinkhorn_rows(
    rows, iterations, eps, tile_rows, normalization_width=None, splits=8, fast_sync=False
):
    """Batch independent 4x4 matrices with the original row/column reductions."""
    if tile_rows not in (2, 4, 8, 16, 32):
        raise ValueError("mHC Sinkhorn row tile must be 2, 4, 8, 16 or 32")
    normalized_input = normalization_width is not None
    if normalized_input and (
        (tile_rows == 8 and splits == 10) or (fast_sync and tile_rows in (2, 4, 8))
    ):
        from kernels.ascend.kv_int8 import _contiguous_view
        from kernels.ascend.vector_math import rsqrt_fp32

        sub_tile = tile_rows
        count = sub_tile * 32
        norm_eps = 1e-20
        input_rows = rows * splits
        use_broadcast_div = fast_sync

        @T.prim_func
        def main_fast(
            mixes: T.Tensor((input_rows, 32), "float32"),
            scale: T.Tensor((8,), "float32"),
            base: T.Tensor((32,), "float32"),
            pre: T.Tensor((rows, 8), "float32"),
            post: T.Tensor((rows, 8), "float32"),
            combination: T.Tensor((rows, 16), "float32"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    norm_p = T.alloc_ub((sub_tile * splits, 32), "float32")
                    norm_variance = T.alloc_ub((sub_tile, 32), "float32")
                    norm_inverse = T.alloc_ub((sub_tile, 32), "float32")
                    norm_correction = T.alloc_ub((sub_tile, 32), "float32")
                    norm_lane = T.alloc_ub((sub_tile, 32), "float32")
                    norm_floor_f = T.alloc_ub((sub_tile, 32), "float32")
                    norm_floor_i = T.alloc_ub((sub_tile, 32), "int32")
                    norm_offsets = T.alloc_ub((sub_tile, 32), "uint32")
                    norm_mask = T.alloc_ub((count // 8,), "uint8")

                    m = T.alloc_ub((sub_tile, 32), "float32")
                    flat_m = _contiguous_view(m, (count,))
                    s = T.alloc_ub((8,), "float32")
                    b = T.alloc_ub((1, 32), "float32")
                    scale_row = T.alloc_ub((1, 32), "float32")
                    scale_exp = T.alloc_ub((sub_tile, 32), "float32")
                    b_exp = T.alloc_ub((sub_tile, 32), "float32")
                    p = T.alloc_ub((sub_tile, 8), "float32")
                    q = T.alloc_ub((sub_tile, 8), "float32")
                    a = T.alloc_ub((4 * sub_tile, 8), "float32")
                    column_a = _contiguous_view(a, (4, sub_tile * 8))
                    r = T.alloc_ub((4 * sub_tile,), "float32")
                    c = T.alloc_ub((1, sub_tile * 8), "float32")
                    row_divisor = T.alloc_ub((4 * sub_tile, 8), "float32")
                    column_divisor = _contiguous_view(row_divisor, (4, sub_tile * 8))
                    packed = T.alloc_ub((sub_tile, 16), "float32")
                    lanes = T.alloc_ub((count,), "float32")
                    row_f = T.alloc_ub((count,), "float32")
                    path_f = T.alloc_ub((count,), "float32")
                    indices = T.alloc_ub((count,), "float32")
                    int_p = T.alloc_ub((count,), "int32")
                    int_q = T.alloc_ub((count,), "int32")
                    int_a = T.alloc_ub((count,), "int32")
                    int_out = T.alloc_ub((count,), "int32")
                    int_row = T.alloc_ub((count,), "int32")
                    offsets_p = T.alloc_ub((count,), "uint32")
                    offsets_q = T.alloc_ub((count,), "uint32")
                    offsets_a = T.alloc_ub((count,), "uint32")
                    offsets_out = T.alloc_ub((count,), "uint32")
                    row_offsets = T.alloc_ub((count,), "uint32")
                    mask = T.alloc_ub((count // 8,), "uint8")

                    aiv = cid * 2 + vid
                    chunks = T.ceildiv(rows, sub_tile)
                    if aiv < chunks:
                        T.copy(scale, s)
                        T.copy(base, b[0, :])
                        T.tile.fill(scale_row, 0.0)
                        T.set_flag("MTE2", "S", 0)
                        T.wait_flag("MTE2", "S", 0)
                        T.set_flag("V", "S", 0)
                        T.wait_flag("V", "S", 0)
                        for i in T.serial(4):
                            scale_row[0, i] = s[0]
                            scale_row[0, 4 + i] = s[1]
                        for i in T.serial(16):
                            scale_row[0, 8 + i] = s[2]
                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.broadcast(scale_exp, scale_row)
                        T.tile.broadcast(b_exp, b)

                        T.tile.createvecindex(norm_lane, 0.0)
                        T.pipe_barrier("V")
                        T.tile.mul(norm_floor_f, norm_lane, 0.03125)
                        T.pipe_barrier("V")
                        T.tile.cast(norm_floor_i, norm_floor_f, "CAST_FLOOR", count)
                        T.pipe_barrier("V")
                        T.tile.cast(norm_floor_f, norm_floor_i, "CAST_NONE", count)
                        T.pipe_barrier("V")
                        T.tile.mul(norm_floor_f, norm_floor_f, 32.0)
                        T.pipe_barrier("V")
                        T.tile.sub(norm_lane, norm_lane, norm_floor_f)
                        T.pipe_barrier("V")
                        T.tile.add(norm_floor_f, norm_floor_f, 24.0)
                        T.pipe_barrier("V")
                        T.tile.mul(norm_floor_f, norm_floor_f, 4.0)
                        T.pipe_barrier("V")
                        T.tile.cast(norm_floor_i, norm_floor_f, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(norm_offsets, norm_floor_i, "uint32_t")
                        T.tile.compare(norm_mask, norm_lane, 24.0, "LT")

                        T.tile.createvecindex(lanes, 0.0)
                        T.pipe_barrier("V")
                        T.tile.mul(row_f, lanes, 0.125)
                        T.pipe_barrier("V")
                        T.tile.cast(int_row, row_f, "CAST_FLOOR", count)
                        T.pipe_barrier("V")
                        T.tile.cast(row_f, int_row, "CAST_NONE", count)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, row_f, 4.0)
                        T.pipe_barrier("V")
                        T.tile.cast(int_row, indices, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(row_offsets, int_row, "uint32_t")
                        T.tile.mul(indices, row_f, 24.0)
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, lanes)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, indices, 4.0)
                        T.pipe_barrier("V")
                        T.tile.cast(int_p, indices, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(offsets_p, int_p, "uint32_t")
                        T.tile.add(indices, indices, 16.0)
                        T.pipe_barrier("V")
                        T.tile.cast(int_q, indices, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(offsets_q, int_q, "uint32_t")
                        T.tile.mul(indices, row_f, 8.0)
                        T.pipe_barrier("V")
                        T.tile.sub(indices, lanes, indices)
                        T.pipe_barrier("V")
                        T.tile.compare(mask, indices, 4.0, "LT")
                        T.tile.mul(path_f, lanes, 1.0 / (sub_tile * 8))
                        T.pipe_barrier("V")
                        T.tile.cast(int_a, path_f, "CAST_FLOOR", count)
                        T.pipe_barrier("V")
                        T.tile.cast(path_f, int_a, "CAST_NONE", count)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, row_f, 24.0)
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, lanes)
                        T.pipe_barrier("V")
                        T.tile.mul(path_f, path_f, float(4 - 32 * sub_tile))
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, path_f)
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, 8.0)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, indices, 4.0)
                        T.pipe_barrier("V")
                        T.tile.cast(int_a, indices, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(offsets_a, int_a, "uint32_t")
                        T.tile.mul(indices, lanes, 0.25)
                        T.pipe_barrier("V")
                        T.tile.cast(int_out, indices, "CAST_FLOOR", count)
                        T.pipe_barrier("V")
                        T.tile.cast(indices, int_out, "CAST_NONE", count)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, indices, float(sub_tile * 8 - 4))
                        T.tile.mul(path_f, lanes, 0.0625)
                        T.pipe_barrier("V")
                        T.tile.cast(int_out, path_f, "CAST_FLOOR", count)
                        T.pipe_barrier("V")
                        T.tile.cast(path_f, int_out, "CAST_NONE", count)
                        T.pipe_barrier("V")
                        T.tile.mul(path_f, path_f, float(8 - sub_tile * 32))
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, path_f)
                        T.pipe_barrier("V")
                        T.tile.add(indices, indices, lanes)
                        T.pipe_barrier("V")
                        T.tile.mul(indices, indices, 4.0)
                        T.pipe_barrier("V")
                        T.tile.cast(int_out, indices, "CAST_RINT", count)
                        T.pipe_barrier("V")
                        T.reinterpretcast(offsets_out, int_out, "uint32_t")
                        T.pipe_barrier("V")

                        for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                            first = (aiv + step * 40) * sub_tile
                            valid = T.min(sub_tile, rows - first)
                            T.tile.fill(m, 0.0)
                            T.set_flag("V", "MTE2", 1)
                            T.wait_flag("V", "MTE2", 1)
                            T.copy(
                                mixes[first * splits : (first + valid) * splits, :],
                                norm_p[: valid * splits, :],
                            )
                            T.set_flag("MTE2", "V", 1)
                            T.wait_flag("MTE2", "V", 1)
                            for row in T.serial(valid):
                                T.reduce_sum(
                                    norm_p[row * splits : (row + 1) * splits, :],
                                    m[row : row + 1, :],
                                    dim=0,
                                )
                            T.pipe_barrier("V")
                            T.tile.gather(norm_variance, m, norm_offsets, 0)
                            T.pipe_barrier("V")
                            T.tile.div(norm_variance, norm_variance, float(4 * normalization_width))
                            T.pipe_barrier("V")
                            T.tile.add(norm_variance, norm_variance, norm_eps)
                            T.pipe_barrier("V")
                            rsqrt_fp32(norm_variance, norm_inverse, norm_correction)
                            T.pipe_barrier("V")
                            T.tile.mul(m, m, norm_inverse)
                            T.pipe_barrier("V")
                            T.tile.select(m, norm_mask, m, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.pipe_barrier("V")
                            T.tile.mul(m, m, scale_exp)
                            T.pipe_barrier("V")
                            T.tile.add(m, m, b_exp)
                            T.pipe_barrier("V")
                            T.tile.gather(p, flat_m, offsets_p[: sub_tile * 8], 0)
                            T.tile.gather(q, flat_m, offsets_q[: sub_tile * 8], 0)
                            T.tile.gather(a, flat_m, offsets_a, 0)
                            T.pipe_barrier("V")
                            T.tile.sigmoid(p, p)
                            T.tile.sigmoid(q, q)
                            T.tile.select(a, mask, a, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.pipe_barrier("V")
                            T.tile.add(p, p, eps)
                            T.tile.mul(q, q, 2.0)
                            T.reduce_max(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                            T.pipe_barrier("V")
                            T.tile.select(p, mask, p, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.tile.select(q, mask, q, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                            T.tile.gather(row_divisor, r, row_offsets, 0)
                            T.pipe_barrier("V")
                            T.tile.sub(a, a, row_divisor)
                            T.pipe_barrier("V")
                            T.tile.exp(a, a)
                            T.pipe_barrier("V")
                            T.reduce_sum(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                            T.pipe_barrier("V")
                            T.tile.gather(row_divisor, r, row_offsets, 0)
                            T.pipe_barrier("V")
                            T.tile.div(a, a, row_divisor)
                            T.pipe_barrier("V")
                            T.tile.add(a, a, eps)
                            T.pipe_barrier("V")
                            T.tile.add(c[0, :], column_a[0, :], column_a[1, :])
                            T.pipe_barrier("V")
                            T.tile.add(c[0, :], c[0, :], column_a[2, :])
                            T.pipe_barrier("V")
                            T.tile.add(c[0, :], c[0, :], column_a[3, :])
                            T.pipe_barrier("V")
                            T.tile.add(c[0, :], c[0, :], eps)
                            T.pipe_barrier("V")
                            if use_broadcast_div:
                                T.tile.broadcast(column_divisor, c)
                                T.pipe_barrier("V")
                                T.tile.div(a, a, row_divisor)
                            else:
                                for path in T.unroll(4):
                                    T.tile.div(column_a[path, :], column_a[path, :], c[0, :])
                            T.pipe_barrier("V")
                            for _ in T.serial(iterations - 1):
                                T.reduce_sum(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                                T.pipe_barrier("V")
                                T.tile.add(r, r, eps)
                                T.pipe_barrier("V")
                                T.tile.gather(row_divisor, r, row_offsets, 0)
                                T.pipe_barrier("V")
                                T.tile.div(a, a, row_divisor)
                                T.pipe_barrier("V")
                                T.tile.add(c[0, :], column_a[0, :], column_a[1, :])
                                T.pipe_barrier("V")
                                T.tile.add(c[0, :], c[0, :], column_a[2, :])
                                T.pipe_barrier("V")
                                T.tile.add(c[0, :], c[0, :], column_a[3, :])
                                T.pipe_barrier("V")
                                T.tile.add(c[0, :], c[0, :], eps)
                                T.pipe_barrier("V")
                                if use_broadcast_div:
                                    T.tile.broadcast(column_divisor, c)
                                    T.pipe_barrier("V")
                                    T.tile.div(a, a, row_divisor)
                                else:
                                    for path in T.unroll(4):
                                        T.tile.div(column_a[path, :], column_a[path, :], c[0, :])
                                T.pipe_barrier("V")
                            T.tile.gather(packed, a, offsets_out[: sub_tile * 16], 0)
                            T.set_flag("V", "MTE3", 2)
                            T.wait_flag("V", "MTE3", 2)
                            T.copy(p[:valid, :], pre[first : first + valid, :])
                            T.copy(q[:valid, :], post[first : first + valid, :])
                            T.copy(packed[:valid, :], combination[first : first + valid, :])
                            T.set_flag("MTE3", "V", 2)
                            T.wait_flag("MTE3", "V", 2)

        return main_fast.with_attr(
            "orinfer.component_sources",
            [
                "kernels/ascend/hc_prefill.py",
                "kernels/ascend/vector_math.py",
                "kernels/ascend/kv_int8.py",
            ],
        ).with_attr("orinfer.explicit_sync", True)

    # Persistent 20-slot (40-AIV) schedule with 4-row sub-tiles saturates all 40 AIVs
    # across both 32/64-row Decode and 256-row SP Trunk while hoisting constant indices.
    sub_tile = min(tile_rows, 4)
    width = sub_tile * 32
    input_rows = rows * splits if normalized_input else rows
    if normalized_input:
        from kernels.ascend.hc_prefill import normalization

        normalize = normalization(sub_tile, normalization_width, splits=splits)

    @T.prim_func
    def main(
        mixes: T.Tensor((input_rows, 32), "float32"),
        scale: T.Tensor((8,), "float32"),
        base: T.Tensor((32,), "float32"),
        pre: T.Tensor((rows, 8), "float32"),
        post: T.Tensor((rows, 8), "float32"),
        combination: T.Tensor((rows, 16), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            m = T.alloc_ub((sub_tile, 32), "float32")
            flat_m = T.alloc_ub((width,), "float32")
            s = T.alloc_ub((8,), "float32")
            b = T.alloc_ub((1, 32), "float32")
            scale_row = T.alloc_ub((1, 32), "float32")
            expanded = T.alloc_ub((sub_tile, 32), "float32")
            p = T.alloc_ub((sub_tile, 8), "float32")
            q = T.alloc_ub((sub_tile, 8), "float32")
            # Path-major storage lets RA reduce exactly four HC paths for
            # each token/column, while AR sees independent padded 8-lane rows.
            a = T.alloc_ub((4 * sub_tile, 8), "float32")
            column_a = T.alloc_ub((4, sub_tile * 8), "float32")
            r = T.alloc_ub((4 * sub_tile,), "float32")
            c = T.alloc_ub((1, sub_tile * 8), "float32")
            row_divisor = T.alloc_ub((4 * sub_tile, 8), "float32")
            column_divisor = T.alloc_ub((4, sub_tile * 8), "float32")
            row_column_divisor = T.alloc_ub((4 * sub_tile, 8), "float32")
            packed = T.alloc_ub((sub_tile, 16), "float32")
            lanes = T.alloc_ub((width,), "float32")
            row_f = T.alloc_ub((width,), "float32")
            path_f = T.alloc_ub((width,), "float32")
            indices = T.alloc_ub((width,), "float32")
            int_p = T.alloc_ub((width,), "int32")
            int_q = T.alloc_ub((width,), "int32")
            int_a = T.alloc_ub((width,), "int32")
            int_out = T.alloc_ub((width,), "int32")
            int_row = T.alloc_ub((width,), "int32")
            offsets_p = T.alloc_ub((width,), "uint32")
            offsets_q = T.alloc_ub((width,), "uint32")
            offsets_a = T.alloc_ub((width,), "uint32")
            offsets_out = T.alloc_ub((width,), "uint32")
            row_offsets = T.alloc_ub((width,), "uint32")
            mask = T.alloc_ub((width // 8,), "uint8")

            # Hoist invariant scale/base loads and permutation offsets once per AIV.
            T.copy(scale, s)
            T.copy(base, b[0, :])
            T.tile.fill(scale_row, 0.0)
            for i in T.serial(4):
                scale_row[0, i] = s[0]
                scale_row[0, 4 + i] = s[1]
            for i in T.serial(16):
                scale_row[0, 8 + i] = s[2]
            T.reinterpretcast(flat_m, m, "float")
            T.reinterpretcast(column_a, a, "float")
            T.reinterpretcast(row_column_divisor, column_divisor, "float")
            T.tile.createvecindex(lanes, 0.0)
            T.tile.mul(row_f, lanes, 0.125)
            T.tile.cast(int_row, row_f, "CAST_FLOOR", width)
            T.tile.cast(row_f, int_row, "CAST_NONE", width)
            T.tile.mul(indices, row_f, 4.0)
            T.tile.cast(int_row, indices, "CAST_RINT", width)
            T.reinterpretcast(row_offsets, int_row, "uint32_t")
            T.tile.mul(indices, row_f, 24.0)
            T.tile.add(indices, indices, lanes)
            T.tile.mul(indices, indices, 4.0)
            T.tile.cast(int_p, indices, "CAST_RINT", width)
            T.reinterpretcast(offsets_p, int_p, "uint32_t")
            T.tile.add(indices, indices, 16.0)
            T.tile.cast(int_q, indices, "CAST_RINT", width)
            T.reinterpretcast(offsets_q, int_q, "uint32_t")
            T.tile.mul(indices, row_f, 8.0)
            T.tile.sub(indices, lanes, indices)
            T.tile.compare(mask, indices, 4.0, "LT")
            T.tile.mul(path_f, lanes, 1.0 / (sub_tile * 8))
            T.tile.cast(int_a, path_f, "CAST_FLOOR", width)
            T.tile.cast(path_f, int_a, "CAST_NONE", width)
            T.tile.mul(indices, row_f, 24.0)
            T.tile.add(indices, indices, lanes)
            T.tile.mul(path_f, path_f, float(4 - 32 * sub_tile))
            T.tile.add(indices, indices, path_f)
            T.tile.add(indices, indices, 8.0)
            T.tile.mul(indices, indices, 4.0)
            T.tile.cast(int_a, indices, "CAST_RINT", width)
            T.reinterpretcast(offsets_a, int_a, "uint32_t")
            T.tile.mul(indices, lanes, 0.25)
            T.tile.cast(int_out, indices, "CAST_FLOOR", width)
            T.tile.cast(indices, int_out, "CAST_NONE", width)
            T.tile.mul(indices, indices, float(sub_tile * 8 - 4))
            T.tile.mul(path_f, lanes, 0.0625)
            T.tile.cast(int_out, path_f, "CAST_FLOOR", width)
            T.tile.cast(path_f, int_out, "CAST_NONE", width)
            T.tile.mul(path_f, path_f, float(8 - sub_tile * 32))
            T.tile.add(indices, indices, path_f)
            T.tile.add(indices, indices, lanes)
            T.tile.mul(indices, indices, 4.0)
            T.tile.cast(int_out, indices, "CAST_RINT", width)
            T.reinterpretcast(offsets_out, int_out, "uint32_t")
            T.pipe_barrier("V")

            aiv = cid * 2 + vid
            chunks = T.ceildiv(rows, sub_tile)
            if aiv < chunks:
                for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                    first = (aiv + step * 40) * sub_tile
                    valid = T.min(sub_tile, rows - first)
                    T.tile.fill(m, 0.0)
                    if normalized_input:
                        normalize(mixes, m, first, valid)
                    else:
                        T.copy(mixes[first : first + valid, :], m[:valid, :])
                    T.tile.broadcast(expanded, scale_row)
                    T.tile.mul(m, m, expanded)
                    T.tile.broadcast(expanded, b)
                    T.tile.add(m, m, expanded)
                    T.pipe_barrier("V")
                    T.tile.gather(p, flat_m, offsets_p[: sub_tile * 8], 0)
                    T.tile.gather(q, flat_m, offsets_q[: sub_tile * 8], 0)
                    T.tile.sigmoid(p, p)
                    T.tile.sigmoid(q, q)
                    T.tile.add(p, p, eps)
                    T.tile.mul(q, q, 2.0)
                    T.tile.select(p, mask, p, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.select(q, mask, q, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.gather(a, flat_m, offsets_a, 0)
                    T.tile.select(a, mask, a, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.reduce_max(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                    T.tile.gather(row_divisor, r, row_offsets, 0)
                    T.tile.sub(a, a, row_divisor)
                    T.tile.exp(a, a)
                    T.reduce_sum(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                    T.tile.gather(row_divisor, r, row_offsets, 0)
                    T.tile.div(a, a, row_divisor)
                    T.tile.add(a, a, eps)
                    T.pipe_barrier("V")
                    T.reduce_sum(column_a, c, dim=0)
                    T.tile.add(c, c, eps)
                    T.tile.broadcast(column_divisor, c)
                    T.pipe_barrier("V")
                    T.tile.div(a, a, row_column_divisor)
                    for _ in T.serial(iterations - 1):
                        T.reduce_sum(a, r, dim=1, real_shape=[4 * sub_tile, 4])
                        T.tile.add(r, r, eps)
                        T.tile.gather(row_divisor, r, row_offsets, 0)
                        T.tile.div(a, a, row_divisor)
                        T.pipe_barrier("V")
                        T.reduce_sum(column_a, c, dim=0)
                        T.tile.add(c, c, eps)
                        T.tile.broadcast(column_divisor, c)
                        T.pipe_barrier("V")
                        T.tile.div(a, a, row_column_divisor)
                    T.pipe_barrier("V")
                    T.tile.gather(packed, a, offsets_out[: sub_tile * 16], 0)
                    T.copy(p[:valid, :], pre[first : first + valid, :])
                    T.copy(q[:valid, :], post[first : first + valid, :])
                    T.copy(packed[:valid, :], combination[first : first + valid, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    if normalized_input:
        main = main.with_attr("orinfer.component_sources", ["kernels/ascend/hc_prefill.py"])
    return main


def mhc_expand(rows, width):
    block = math.gcd(width, 256)
    blocks = width // block

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, 4, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2) * blocks, is_npu=True) as (cid, vid):
            a = T.alloc_ub((block,), "bfloat16")
            row = cid // blocks * 2 + vid
            column = cid % blocks * block
            if row < rows:
                T.copy(x[row, column : column + block], a)
                for path in T.serial(4):
                    T.copy(a, out[row, path, column : column + block])

    return main


def mhc_pre_apply(rows, width):
    block = math.gcd(width, 256)
    blocks = width // block

    @T.prim_func
    def main(
        residual: T.Tensor((rows, 4, width), "bfloat16"),
        mix: T.Tensor((rows, 8), "float32"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2) * blocks, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((4, block), "bfloat16")
            x = T.alloc_ub((4, block), "float32")
            weights = T.alloc_ub((8,), "float32")
            a = T.alloc_ub((block,), "float32")
            y = T.alloc_ub((block,), "bfloat16")
            row = cid // blocks * 2 + vid
            column = cid % blocks * block
            if row < rows:
                T.copy(residual[row, :, column : column + block], xb)
                T.copy(mix[row, :], weights)
                T.tile.cast(x, xb, "CAST_NONE", 4 * block)
                for path in T.serial(4):
                    T.tile.mul(x[path, :], x[path, :], weights[path])
                T.tile.add(a, x[0, :], x[1, :])
                T.tile.add(a, a, x[2, :])
                T.tile.add(a, a, x[3, :])
                T.tile.cast(y, a, "CAST_RINT", block)
                T.copy(y, out[row, column : column + block])

    return main


def mhc_post(rows, width):
    tile = 5120 if width <= 5120 else 2560
    block = math.gcd(width, tile)
    blocks = width // block

    @T.prim_func
    def main(
        layer: T.Tensor((rows, width), "bfloat16"),
        residual: T.Tensor((rows, 4, width), "bfloat16"),
        post: T.Tensor((rows, 8), "float32"),
        combination: T.Tensor((rows, 16), "float32"),
        out: T.Tensor((rows, 4, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((4, block), "bfloat16")
            lb = T.alloc_ub((block,), "bfloat16")
            x = T.alloc_ub((4, block), "float32")
            l = T.alloc_ub((block,), "float32")
            p = T.alloc_ub((8,), "float32")
            c = T.alloc_ub((16,), "float32")
            temporary = T.alloc_ub((block,), "float32")
            a = T.alloc_ub((block,), "float32")
            aiv = cid * 2 + vid
            items = rows * blocks
            if aiv < items:
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    index = aiv + step * 40
                    row = index // blocks
                    column = (index % blocks) * block
                    T.copy(residual[row, :, column : column + block], xb)
                    T.copy(layer[row, column : column + block], lb)
                    T.copy(post[row, :], p)
                    T.copy(combination[row, :], c)
                    T.tile.cast(x, xb, "CAST_NONE", 4 * block)
                    T.tile.cast(l, lb, "CAST_NONE", block)
                    for path in T.serial(4):
                        T.tile.mul(a, x[0, :], c[path])
                        for source in T.serial(1, 4):
                            T.tile.mul(temporary, x[source, :], c[source * 4 + path])
                            T.tile.add(a, a, temporary)
                        T.tile.mul(temporary, l, p[path])
                        T.tile.add(a, temporary, a)
                        T.tile.cast(xb[path, :], a, "CAST_RINT", block)
                    if blocks == 1:
                        T.copy(xb, out[row, :, :])
                    else:
                        for path in T.serial(4):
                            T.copy(xb[path, :], out[row, path, column : column + block])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def mhc_post_pre(rows, width, tile=256, reuse_residual=False, fast_sync=False):
    """Keep the post BF16 boundary, then collapse using the next pre-mix."""
    if tile not in (256, 512, 1024, 1280, 2560) and not (reuse_residual and tile == 5120):
        raise ValueError("mHC post/pre tile must fit the A2 unified buffer")
    block = math.gcd(width, tile)
    blocks = width // block

    # Full-width 1-burst zero-PIPE_ALL path when 5*W*bf16 + 7*W*f32 fits <= 192 KiB UB (W <= 5120).
    if (
        width % 32 == 0
        and (5 * width * 2 + 7 * width * 4 + 256) <= 196608
        and (fast_sync or (reuse_residual and tile == 5120))
    ):
        from tilelang import tvm

        def _post4(bf, work, params):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mhc_post_4path<{width}>",
                bf.access_ptr("rw"),
                work.access_ptr("rw"),
                params.access_ptr("r"),
                False,
                0,
            )

        def _pre4(bf, work, params):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mhc_pre_4path<{width}>",
                bf.access_ptr("rw"),
                work.access_ptr("rw"),
                params.access_ptr("r"),
                False,
                0,
            )

        @T.prim_func
        def main_zero_stall(
            layer: T.Tensor((rows, width), "bfloat16"),
            residual: T.Tensor((rows, 4, width), "bfloat16"),
            post: T.Tensor((rows, 8), "float32"),
            combination: T.Tensor((rows, 16), "float32"),
            out: T.Tensor((rows, 4, width), "bfloat16"),
            mix: T.Tensor((rows, 8), "float32"),
            collapsed: T.Tensor((rows, width), "bfloat16"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    bf = T.alloc_ub((5, width), "bfloat16")
                    work = T.alloc_ub((7, width), "float32")
                    params = T.alloc_ub((32,), "float32")
                    aiv = cid * 2 + vid
                    n_steps = T.ceildiv(T.max(0, rows - aiv), 40)
                    for step in T.serial(n_steps):
                        row = aiv + step * 40
                        T.copy(residual[row, :, :], bf[0:4, :])
                        T.copy(layer[row, :], bf[4, :])
                        T.copy(post[row, :], params[0:8])
                        T.copy(mix[row, :], params[8:16])
                        T.copy(combination[row, :], params[16:32])
                        T.set_flag("MTE2", "V", 0)
                        T.set_flag("MTE2", "S", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.cast(work[0:5, :], bf[0:5, :], "CAST_NONE", 5 * width)
                        T.wait_flag("MTE2", "S", 0)
                        T.pipe_barrier("V")
                        T.evaluate(_post4(bf, work, params))
                        T.set_flag("V", "MTE3", 0)
                        T.tile.cast(work[0:4, :], bf[0:4, :], "CAST_NONE", 4 * width)
                        T.wait_flag("V", "MTE3", 0)
                        T.copy(bf[0:4, :], out[row, :, :])
                        T.pipe_barrier("V")
                        T.evaluate(_pre4(bf, work, params))
                        T.set_flag("V", "MTE3", 1)
                        T.wait_flag("V", "MTE3", 1)
                        T.copy(bf[4, :], collapsed[row, :])
                        T.set_flag("MTE3", "MTE2", 0)
                        T.wait_flag("MTE3", "MTE2", 0)
                        T.set_flag("S", "MTE2", 0)
                        T.wait_flag("S", "MTE2", 0)
                    T.pipe_barrier("ALL")

        return (
            main_zero_stall.with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
        )

    if fast_sync and not reuse_residual and tile in (1280, 2560):

        @T.prim_func
        def main_fast(
            layer: T.Tensor((rows, width), "bfloat16"),
            residual: T.Tensor((rows, 4, width), "bfloat16"),
            post: T.Tensor((rows, 8), "float32"),
            combination: T.Tensor((rows, 16), "float32"),
            out: T.Tensor((rows, 4, width), "bfloat16"),
            mix: T.Tensor((rows, 8), "float32"),
            collapsed: T.Tensor((rows, width), "bfloat16"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    xb = T.alloc_ub((4, block), "bfloat16")
                    lb = T.alloc_ub((block,), "bfloat16")
                    out_bf = T.alloc_ub((4, block), "bfloat16")
                    x = T.alloc_ub((4, block), "float32")
                    l = T.alloc_ub((block,), "float32")
                    p = T.alloc_ub((8,), "float32")
                    c = T.alloc_ub((16,), "float32")
                    weights = T.alloc_ub((8,), "float32")
                    temporary = T.alloc_ub((block,), "float32")
                    a = T.alloc_ub((block,), "float32")
                    acc = T.alloc_ub((block,), "float32")
                    y = T.alloc_ub((block,), "bfloat16")
                    aiv = cid * 2 + vid
                    items = rows * blocks
                    if aiv < items:
                        for step in T.serial(T.ceildiv(items - aiv, 40)):
                            index = aiv + step * 40
                            row, column = index // blocks, (index % blocks) * block
                            T.copy(residual[row, :, column : column + block], xb)
                            T.copy(layer[row, column : column + block], lb)
                            T.copy(post[row, :], p)
                            T.copy(mix[row, :], weights)
                            T.copy(combination[row, :], c)
                            T.set_flag("MTE2", "V", 0)
                            T.set_flag("MTE2", "S", 0)
                            T.wait_flag("MTE2", "V", 0)
                            T.tile.cast(x, xb, "CAST_NONE", 4 * block)
                            T.tile.cast(l, lb, "CAST_NONE", block)
                            T.set_flag("V", "MTE2", 0)
                            T.wait_flag("V", "MTE2", 0)
                            T.wait_flag("MTE2", "S", 0)
                            T.pipe_barrier("V")
                            for path in T.unroll(4):
                                T.tile.mul(a, x[0, :], c[path])
                                T.pipe_barrier("V")
                                for source in T.unroll(1, 4):
                                    T.tile.mul(temporary, x[source, :], c[source * 4 + path])
                                    T.pipe_barrier("V")
                                    T.tile.add(a, a, temporary)
                                    T.pipe_barrier("V")
                                T.tile.mul(temporary, l, p[path])
                                T.pipe_barrier("V")
                                T.tile.add(a, temporary, a)
                                T.pipe_barrier("V")
                                T.tile.cast(out_bf[path, :], a, "CAST_RINT", block)
                                T.set_flag("V", "MTE3", path)
                                T.wait_flag("V", "MTE3", path)
                                T.copy(out_bf[path, :], out[row, path, column : column + block])
                                T.pipe_barrier("V")
                                T.tile.cast(temporary, out_bf[path, :], "CAST_NONE", block)
                                T.pipe_barrier("V")
                                T.tile.mul(temporary, temporary, weights[path])
                                T.pipe_barrier("V")
                                if path == 0:
                                    T.tile.add(acc, temporary, 0.0)
                                else:
                                    T.tile.add(acc, acc, temporary)
                                T.pipe_barrier("V")
                            T.tile.cast(y, acc, "CAST_RINT", block)
                            T.set_flag("V", "MTE3", 4)
                            T.wait_flag("V", "MTE3", 4)
                            T.copy(y, collapsed[row, column : column + block])
                            T.set_flag("MTE3", "V", 4)
                            T.wait_flag("MTE3", "V", 4)
                            T.set_flag("S", "MTE2", 0)
                            T.wait_flag("S", "MTE2", 0)

        return main_fast.with_attr("orinfer.explicit_sync", True)

    @T.prim_func
    def main(
        layer: T.Tensor((rows, width), "bfloat16"),
        residual: T.Tensor((rows, 4, width), "bfloat16"),
        post: T.Tensor((rows, 8), "float32"),
        combination: T.Tensor((rows, 16), "float32"),
        out: T.Tensor((rows, 4, width), "bfloat16"),
        mix: T.Tensor((rows, 8), "float32"),
        collapsed: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((4, block), "bfloat16")
            lb = T.alloc_ub((16 if reuse_residual else block,), "bfloat16")
            x = T.alloc_ub((4, block), "float32")
            l = T.alloc_ub((block,), "float32")
            p = T.alloc_ub((8,), "float32")
            c = T.alloc_ub((16,), "float32")
            temporary = T.alloc_ub((block,), "float32")
            a = T.alloc_ub((block,), "float32")
            term = T.alloc_ub((16 if reuse_residual else block,), "float32")
            y = T.alloc_ub((block,), "bfloat16")
            weights = T.alloc_ub((8,), "float32")
            weighted = T.alloc_ub((1, 8) if reuse_residual else (4, block), "float32")
            aiv = cid * 2 + vid
            items = rows * blocks
            if aiv < items:
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    index = aiv + step * 40
                    row, column = index // blocks, (index % blocks) * block
                    T.copy(residual[row, :, column : column + block], xb)
                    if reuse_residual:
                        T.copy(layer[row, column : column + block], y)
                    else:
                        T.copy(layer[row, column : column + block], lb)
                    T.copy(post[row, :], p)
                    T.copy(mix[row, :], weights)
                    T.copy(combination[row, :], c)
                    T.tile.cast(x, xb, "CAST_NONE", 4 * block)
                    if reuse_residual:
                        T.tile.cast(l, y, "CAST_NONE", block)
                    else:
                        T.tile.cast(l, lb, "CAST_NONE", block)
                    for path in T.serial(4):
                        T.tile.mul(a, x[0, :], c[path])
                        for source in T.serial(1, 4):
                            T.tile.mul(temporary, x[source, :], c[source * 4 + path])
                            T.tile.add(a, a, temporary)
                        if reuse_residual:
                            T.tile.mul(temporary, l, p[path])
                            T.tile.add(a, temporary, a)
                            # The input residual is already held in x. Reuse its
                            # BF16 copy for the rounded post-mix, then reuse x once
                            # all four paths have consumed the original values.
                            T.tile.cast(xb[path, :], a, "CAST_RINT", block)
                            if blocks != 1:
                                T.copy(xb[path, :], out[row, path, column : column + block])
                        else:
                            T.tile.mul(term, l, p[path])
                            T.tile.add(a, term, a)
                            T.tile.cast(y, a, "CAST_RINT", block)
                            T.copy(y, out[row, path, column : column + block])
                            T.tile.cast(weighted[path, :], y, "CAST_NONE", block)
                            T.tile.mul(weighted[path, :], weighted[path, :], weights[path])
                    if reuse_residual:
                        if blocks == 1:
                            T.copy(xb, out[row, :, :])
                        T.tile.cast(x, xb, "CAST_NONE", 4 * block)
                        for path in T.serial(4):
                            T.tile.mul(x[path, :], x[path, :], weights[path])
                        T.tile.add(a, x[0, :], x[1, :])
                        T.tile.add(a, a, x[2, :])
                        T.tile.add(a, a, x[3, :])
                    else:
                        T.tile.add(a, weighted[0, :], weighted[1, :])
                        T.tile.add(a, a, weighted[2, :])
                        T.tile.add(a, a, weighted[3, :])
                    T.tile.cast(y, a, "CAST_RINT", block)
                    T.copy(y, collapsed[row, column : column + block])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def mhc_prenorm_partials(rows, width, splits=8, lanes=32):
    """FP32 fn arithmetic, split over K with persistent 8-row weight reuse.

    The padded fn has 24 valid rows. Output lane 24 stores sum(x*x), lanes
    25..31 are reserved zeros. Splitting output lanes distributes the same
    per-lane K reduction across more cores without changing its arithmetic.
    The reduction kernel owns the RMS boundary.
    """
    reduction = 4 * width
    chunk = math.gcd(reduction // splits, 256)
    if reduction % splits:
        raise ValueError("mHC K must be divisible by split count")
    loops = reduction // splits // chunk
    if lanes not in (8, 16, 32):
        raise ValueError("mHC output lane tile must be 8, 16 or 32")
    groups = 32 // lanes
    row_tile = 8

    @T.prim_func
    def main(
        residual: T.Tensor((rows, reduction), "bfloat16"),
        fn: T.Tensor((32, reduction), "float32"),
        out: T.Tensor((rows, splits, 32), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((row_tile, chunk), "bfloat16")
            x = T.alloc_ub((row_tile, chunk), "float32")
            square = T.alloc_ub((row_tile, chunk), "float32")
            sq = T.alloc_ub((1, 1), "float32")
            sq_acc = T.alloc_ub((row_tile, 1), "float32")
            broadcast = T.alloc_ub((lanes, chunk), "float32")
            w = T.alloc_ub((lanes, chunk), "float32")
            product = T.alloc_ub((lanes, chunk), "float32")
            partial = T.alloc_ub((lanes, 1), "float32")
            total = T.alloc_ub((row_tile, lanes), "float32")
            aiv = cid * 2 + vid
            row_blocks = T.ceildiv(rows, row_tile)
            tasks = row_blocks * splits * groups
            if aiv < tasks:
                for step in T.serial(T.ceildiv(tasks - aiv, 40)):
                    index = aiv + step * 40
                    rb = index // (splits * groups)
                    split = index // groups % splits
                    group = index % groups
                    first = rb * row_tile
                    valid = T.min(row_tile, rows - first)
                    T.tile.fill(total, 0.0)
                    T.tile.fill(sq_acc, 0.0)
                    for k in T.serial(loops):
                        offset = (split * loops + k) * chunk
                        T.copy(fn[group * lanes : (group + 1) * lanes, offset : offset + chunk], w)
                        T.copy(
                            residual[first : first + valid, offset : offset + chunk], xb[:valid, :]
                        )
                        T.tile.cast(x, xb, "CAST_NONE", row_tile * chunk)
                        T.tile.mul(square, x, x)
                        for r in T.serial(valid):
                            T.reduce_sum(square[r : r + 1, :], sq, dim=1)
                            sq_acc[r, 0] = sq_acc[r, 0] + sq[0, 0]
                            T.tile.broadcast(broadcast, x[r : r + 1, :])
                            T.tile.mul(product, w, broadcast)
                            T.reduce_sum(product, partial, dim=1)
                            T.tile.add(total[r : r + 1, :], total[r : r + 1, :], partial[:, 0])
                    if group == 24 // lanes:
                        for r in T.serial(valid):
                            total[r, 24 % lanes] = sq_acc[r, 0]
                            for i in T.serial(7):
                                total[r, 24 % lanes + 1 + i] = 0.0
                    for r in T.serial(valid):
                        T.copy(
                            total[r : r + 1, :],
                            out[first + r, split, group * lanes : (group + 1) * lanes],
                        )
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def mhc_prenorm_reduce(rows, width, splits=8, eps=1e-20):
    @T.prim_func
    def main(
        partials: T.Tensor((rows, splits, 32), "float32"),
        out: T.Tensor((rows, 32), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            p = T.alloc_ub((splits, 32), "float32")
            total = T.alloc_ub((1, 32), "float32")
            inverse = T.alloc_ub((1, 1), "float32")
            variance = T.alloc_ub((1, 1), "float32")
            correction = T.alloc_ub((1, 1), "float32")
            row = cid * 2 + vid
            if row < rows:
                T.copy(partials[row, :, :], p)
                T.reduce_sum(p, total, dim=0)
                variance[0, 0] = total[0, 24]
                T.tile.div(variance, variance, float(4 * width))
                T.tile.add(variance, variance, eps)
                rsqrt_fp32(variance, inverse, correction)
                T.tile.mul(total, total, inverse[0, 0])
                for i in T.Parallel(8):
                    total[0, 24 + i] = 0.0
                T.copy(total, out[row, :])

    return main


def mhc_head_mix(rows, eps=1e-6):
    @T.prim_func
    def main(
        mixes: T.Tensor((rows, 8), "float32"),
        scale: T.Tensor((8,), "float32"),
        base: T.Tensor((8,), "float32"),
        out: T.Tensor((rows, 8), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            x = T.alloc_ub((8,), "float32")
            s = T.alloc_ub((8,), "float32")
            b = T.alloc_ub((8,), "float32")
            row = cid * 2 + vid
            if row < rows:
                T.copy(mixes[row, :], x)
                T.copy(scale, s)
                T.copy(base, b)
                T.tile.mul(x, x, s[0])
                T.tile.add(x, x, b)
                T.tile.sigmoid(x, x)
                T.tile.add(x, x, eps)
                for i in T.serial(4):
                    x[4 + i] = 0.0
                T.copy(x, out[row, :])

    return main
