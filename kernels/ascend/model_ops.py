"""Model packet boundaries preserving checkpoint FP32 and packed row layouts."""

import math

import tilelang.language as T

from kernels.ascend.quantization import COMPONENT_SOURCES, quantize_bf16_row
from kernels.ascend.vector_math import rsqrt_fp32


def causal_indices(rows, capacity, ratio=1, dense=True):
    """Build the full-coverage causal index view on device from token positions."""
    length = capacity // ratio
    block = 128
    tiles = (length + block - 1) // block if dense else 1

    @T.prim_func
    def main(
        positions: T.Tensor((rows,), "int32"),
        indices: T.Tensor((rows, length if dense else 1), "int32"),
        lengths: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows * tiles, 2), is_npu=True) as (cid, vid):
            ids = T.alloc_ub((block,), "float32")
            mask = T.alloc_ub((block // 8,), "uint8")
            out = T.alloc_ub((block,), "int32")
            length_value = T.alloc_ub((8,), "int32")
            index = cid * 2 + vid
            row, tile = index // tiles, index % tiles
            if row < rows:
                count = (positions[row] + 1) // ratio
                if dense:
                    T.tile.createvecindex(ids, T.float32(0.0))
                    T.tile.add(ids, ids, T.cast(tile * block, "float32"))
                    T.tile.compare(mask, ids, T.cast(count, "float32"), "LT")
                    T.tile.select(ids, mask, ids, -1.0, "VSEL_TENSOR_SCALAR_MODE")
                    T.tile.cast(out, ids, "CAST_RINT", block)
                    valid = T.min(block, length - tile * block)
                    T.copy(out[:valid], indices[row, tile * block : tile * block + valid])
                if tile == 0:
                    length_value[0] = count
                    T.copy(length_value[:1], lengths[row : row + 1])

    return main


def norm(rows, width, eps=1e-20):
    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "bfloat16"),
        precise: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((1, width), "bfloat16")
            a = T.alloc_ub((1, width), "float32")
            w = T.alloc_ub((1, width), "float32")
            squared = T.alloc_ub((1, width), "float32")
            variance = T.alloc_ub((1, 1), "float32")
            inverse = T.alloc_ub((1, 1), "float32")
            correction = T.alloc_ub((1, 1), "float32")
            y = T.alloc_ub((1, width), "bfloat16")
            aiv = cid * 2 + vid
            if aiv < rows:
                T.copy(weight[:], w)
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(x[row, :], xb)
                    T.tile.cast(a, xb, "CAST_NONE", width)
                    T.tile.mul(squared, a, a)
                    T.reduce_sum(squared, variance, dim=1)
                    T.tile.mul(variance, variance, 1.0 / width)
                    T.tile.add(variance, variance, eps)
                    rsqrt_fp32(variance, inverse, correction)
                    T.tile.mul(a, a, inverse[0, 0])
                    T.tile.mul(a, a, w)
                    T.copy(a, precise[row, :])
                    T.tile.cast(y, a, "CAST_RINT", width)
                    T.copy(y, out[row, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def norm_quant(rows, width, eps=1e-20):
    """Fused zero-centered RMSNorm and per-row INT8 quantization.

    Bit-exact with the separate norm -> quantize pair: the normalized FP32
    row rounds through BF16 exactly as the standalone kernels do before the
    activation scale is fitted.
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                squared = T.alloc_ub((1, width), "float32")
                variance = T.alloc_ub((1, 1), "float32")
                inverse = T.alloc_ub((1, 1), "float32")
                correction = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                absolute = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                divisor = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((1, 1), "float32")
                scale_residual = T.alloc_ub((1, 1), "float32")
                scale_negative = T.alloc_ub((1, 1), "float32")
                scale_high = T.alloc_ub((1, 1), "float32")
                scale_low = T.alloc_ub((1, 1), "float32")
                scale_tile = T.alloc_ub((1, width), "float32")
                residual = T.alloc_ub((1, width), "float32")
                quotient_low = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq = T.alloc_ub((1, width), "int8")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(weight[:], w)
                    T.tile.fill(divisor, 127.0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(x[row, :], xb)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(norm_a, xb, "CAST_NONE", width)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(squared, norm_a, norm_a)
                        T.pipe_barrier("V")
                        T.reduce_sum(squared, variance, dim=1)
                        T.pipe_barrier("V")
                        T.tile.mul(variance, variance, 1.0 / width)
                        T.pipe_barrier("V")
                        T.tile.add(variance, variance, eps)
                        T.pipe_barrier("V")
                        rsqrt_fp32(variance, inverse, correction)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        T.tile.mul(norm_a, norm_a, inverse[0, 0])
                        T.pipe_barrier("V")
                        T.tile.mul(norm_a, norm_a, w)
                        T.pipe_barrier("V")
                        T.tile.cast(y, norm_a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(a, y, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.abs(absolute, a)
                        T.pipe_barrier("V")
                        T.reduce_max(absolute, maximum, dim=1)
                        T.pipe_barrier("V")
                        T.tile.max(maximum, maximum, 1e-12)
                        T.pipe_barrier("V")
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        scale_high[0, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)
                            ),
                        )
                        T.set_flag("S", "V", 3)
                        T.wait_flag("S", "V", 3)
                        T.tile.sub(scale_low, scale, scale_high)
                        T.tile.broadcast(scale_tile, scale)
                        T.pipe_barrier("V")
                        div_fp32_scalar(
                            a,
                            scale_tile,
                            scale_high,
                            scale_low,
                            a,
                            residual,
                            absolute,
                            quotient_low,
                            product,
                        )
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(yq, rounded, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 1)
                        T.wait_flag("V", "MTE3", 1)
                        T.copy(yq, out[row : row + 1, :])
                        T.copy(scale, scales[row : row + 1])
                        T.set_flag("MTE3", "V", 1)
                        T.wait_flag("MTE3", "V", 1)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES).with_attr(
        "orinfer.explicit_sync", True
    )


def norm_quant_split(rows, width, eps=1e-20):
    """Fused zero-centered RMSNorm + per-row INT8 quantization + 3-plane BF16 FP32 split.

    Bit-exact with norm -> (floating.split on precise FP32, vector.quantize on BF16).
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
        parts: T.Tensor((3, rows, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                sq = T.alloc_ub((1, width), "float32")
                var = T.alloc_ub((1, 1), "float32")
                inv = T.alloc_ub((1, 1), "float32")
                corr = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                p1 = T.alloc_ub((1, width), "bfloat16")
                p2 = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                divisor = T.alloc_ub((1, 1), "float32")
                scale_residual = T.alloc_ub((1, 1), "float32")
                scale_negative = T.alloc_ub((1, 1), "float32")
                scale_high = T.alloc_ub((1, 1), "float32")
                scale_low = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((1, 1), "float32")
                scale_tile = T.alloc_ub((1, width), "float32")
                quotient_low = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq = T.alloc_ub((1, width), "int8")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(weight[:], w[0, :])
                    T.tile.fill(divisor, 127.0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(x[row : row + 1, :], xb)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(norm_a, xb, "CAST_NONE", width)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(sq, norm_a, norm_a)
                        T.pipe_barrier("V")
                        T.reduce_sum(sq, var, dim=1)
                        T.pipe_barrier("V")
                        T.tile.mul(var, var, 1.0 / width)
                        T.pipe_barrier("V")
                        T.tile.add(var, var, eps)
                        T.pipe_barrier("V")
                        rsqrt_fp32(var, inv, corr)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        T.tile.mul(norm_a, norm_a, inv[0, 0])
                        T.pipe_barrier("V")
                        T.tile.mul(norm_a, norm_a, w)
                        T.pipe_barrier("V")
                        T.tile.cast(y, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 1)
                        T.pipe_barrier("V")
                        T.tile.cast(a, y, "CAST_NONE", width)
                        T.wait_flag("V", "MTE3", 1)
                        T.copy(y, parts[0, row : row + 1, :])
                        T.pipe_barrier("V")
                        T.tile.sub(norm_a, norm_a, a)
                        T.pipe_barrier("V")
                        T.tile.cast(p1, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 2)
                        T.pipe_barrier("V")
                        T.tile.cast(sq, p1, "CAST_NONE", width)
                        T.wait_flag("V", "MTE3", 2)
                        T.copy(p1, parts[1, row : row + 1, :])
                        T.pipe_barrier("V")
                        T.tile.sub(norm_a, norm_a, sq)
                        T.pipe_barrier("V")
                        T.tile.cast(p2, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 3)
                        T.pipe_barrier("V")
                        T.tile.abs(sq, a)
                        T.wait_flag("V", "MTE3", 3)
                        T.copy(p2, parts[2, row : row + 1, :])
                        T.set_flag("MTE3", "V", 3)
                        T.pipe_barrier("V")
                        T.reduce_max(sq, maximum, dim=1)
                        T.pipe_barrier("V")
                        T.tile.max(maximum, maximum, 1e-12)
                        T.pipe_barrier("V")
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        scale_high[0, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)
                            ),
                        )
                        T.set_flag("S", "V", 3)
                        T.wait_flag("S", "V", 3)
                        T.tile.sub(scale_low, scale, scale_high)
                        T.tile.broadcast(scale_tile, scale)
                        T.wait_flag("MTE3", "V", 3)
                        T.pipe_barrier("V")
                        div_fp32_scalar(
                            a,
                            scale_tile,
                            scale_high,
                            scale_low,
                            a,
                            norm_a,
                            sq,
                            quotient_low,
                            product,
                        )
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(yq, rounded, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 4)
                        T.wait_flag("V", "MTE3", 4)
                        T.copy(yq, out[row : row + 1, :])
                        T.copy(scale, scales[row : row + 1])
                        T.set_flag("MTE3", "V", 4)
                        T.wait_flag("MTE3", "V", 4)

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources", COMPONENT_SOURCES
    )


def norm_partial_rope(rows, dimension=512, eps=1e-20):
    """Fused single-head RMSNorm and trailing-64 partial RoPE (KV cache boundary).

    Bit-exact with model_ops.norm(dimension) -> model_ops.partial_rope(heads=1, dimension).
    """
    rotary, half = 64, 32

    @T.prim_func
    def main(
        x: T.Tensor((rows, dimension), "bfloat16"),
        weight: T.Tensor((dimension,), "float32"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((rows, dimension), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((1, dimension), "bfloat16")
            a = T.alloc_ub((1, dimension), "float32")
            w = T.alloc_ub((1, dimension), "float32")
            sq = T.alloc_ub((1, dimension), "float32")
            var = T.alloc_ub((1, 1), "float32")
            inv = T.alloc_ub((1, 1), "float32")
            corr = T.alloc_ub((1, 1), "float32")
            normed = T.alloc_ub((dimension,), "bfloat16")
            rot_bf = T.alloc_ub((rotary,), "bfloat16")
            rot_f = T.alloc_ub((rotary,), "float32")
            even = T.alloc_ub((half,), "float32")
            odd = T.alloc_ub((half,), "float32")
            co = T.alloc_ub((half,), "float32")
            si = T.alloc_ub((half,), "float32")
            prod = T.alloc_ub((half,), "float32")
            res = T.alloc_ub((2, half), "float32")
            offsets = T.alloc_ub((rotary,), "uint32")
            lane = T.alloc_ub((rotary,), "float32")
            half_idx = T.alloc_ub((rotary,), "float32")
            floor_idx = T.alloc_ub((rotary,), "int32")
            parity = T.alloc_ub((rotary,), "float32")
            y = T.alloc_ub((rotary,), "bfloat16")
            aiv = cid * 2 + vid
            if aiv < rows:
                T.copy(weight[:], w[0, :])
                T.tile.createvecindex(lane, 0.0)
                T.tile.mul(half_idx, lane, 0.5)
                T.tile.cast(floor_idx, half_idx, "CAST_FLOOR", rotary)
                T.tile.cast(half_idx, floor_idx, "CAST_NONE", rotary)
                T.tile.mul(parity, half_idx, 2.0)
                T.tile.sub(lane, lane, parity)
                T.tile.mul(lane, lane, float(half))
                T.tile.add(lane, lane, half_idx)
                T.tile.mul(lane, lane, 4.0)
                T.tile.cast(floor_idx, lane, "CAST_RINT", rotary)
                T.reinterpretcast(offsets, floor_idx, "uint32_t")
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(x[row : row + 1, :], xb)
                    T.tile.cast(a, xb, "CAST_NONE", dimension)
                    T.tile.mul(sq, a, a)
                    T.reduce_sum(sq, var, dim=1)
                    T.tile.mul(var, var, 1.0 / dimension)
                    T.tile.add(var, var, eps)
                    rsqrt_fp32(var, inv, corr)
                    T.tile.mul(a, a, inv[0, 0])
                    T.tile.mul(a, a, w)
                    T.tile.cast(normed, a[0, :], "CAST_RINT", dimension)
                    T.copy(normed[dimension - rotary :], rot_bf)
                    T.copy(cosine[row, :], co)
                    T.copy(sine[row, :], si)
                    T.tile.cast(rot_f, rot_bf, "CAST_NONE", rotary)
                    T.tile.gather_mask(even, rot_f, "P0101")
                    T.tile.gather_mask(odd, rot_f, "P1010")
                    T.tile.mul(res[0, :], even, co)
                    T.tile.mul(prod, odd, si)
                    T.tile.sub(res[0, :], res[0, :], prod)
                    T.tile.mul(res[1, :], odd, co)
                    T.tile.mul(prod, even, si)
                    T.tile.add(res[1, :], res[1, :], prod)
                    T.tile.gather(rot_f, res, offsets, 0)
                    T.tile.cast(y, rot_f, "CAST_RINT", rotary)
                    T.copy(normed[: dimension - rotary], out[row, : dimension - rotary])
                    T.copy(y, out[row, dimension - rotary :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def convert(rows, width, source_dtype, destination_dtype, scale=1.0, tile=256):
    if tile < 16 or tile > 8192 or tile % 16:
        raise ValueError("Conversion tile must be 16-aligned and at most 8192")
    block = math.gcd(width, tile)
    blocks = width // block

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), source_dtype),
        out: T.Tensor((rows, width), destination_dtype),
    ):
        with T.Kernel(T.ceildiv(rows * blocks, 2), is_npu=True) as (cid, vid):
            a = T.alloc_ub((block,), source_dtype)
            f = T.alloc_ub((block,), "float32")
            y = T.alloc_ub((block,), destination_dtype)
            index = cid * 2 + vid
            row = index // blocks
            start = index % blocks * block
            if row < rows:
                T.copy(x[row, start : start + block], a)
                if source_dtype == "float32":
                    T.tile.add(f, a, 0.0)
                else:
                    T.tile.cast(f, a, "CAST_NONE", block)
                T.tile.mul(f, f, scale)
                if destination_dtype == "float32":
                    T.tile.add(y, f, 0.0)
                else:
                    T.tile.cast(y, f, "CAST_RINT", block)
                T.copy(y, out[row, start : start + block])

    return main


def partial_rope(rows, heads, dimension, inverse=False, vector_indices=True, batch_heads=False):
    if batch_heads:
        return _partial_rope_heads(rows, heads, dimension, inverse)
    rotary, half = 64, 32
    sign = -1.0 if inverse else 1.0

    @T.prim_func
    def main(
        x: T.Tensor((rows, heads, dimension), "bfloat16"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((rows, heads, dimension), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows * heads, 2), is_npu=True) as (cid, vid):
            source = T.alloc_ub((dimension,), "bfloat16")
            xb = T.alloc_ub((rotary,), "bfloat16")
            a = T.alloc_ub((rotary,), "float32")
            even = T.alloc_ub((half,), "float32")
            odd = T.alloc_ub((half,), "float32")
            co = T.alloc_ub((half,), "float32")
            si = T.alloc_ub((half,), "float32")
            product = T.alloc_ub((half,), "float32")
            result = T.alloc_ub((2, half), "float32")
            offsets = T.alloc_ub((rotary,), "uint32")
            lane = T.alloc_ub((rotary,), "float32")
            half_index = T.alloc_ub((rotary,), "float32")
            floor_index = T.alloc_ub((rotary,), "int32")
            y = T.alloc_ub((rotary,), "bfloat16")
            index = cid * 2 + vid
            row = index // heads
            head = index % heads
            if row < rows:
                T.copy(x[row, head, :], source)
                T.copy(source[dimension - rotary :], xb)
                T.copy(cosine[row, :], co)
                T.copy(sine[row, :], si)
                T.tile.mul(si, si, sign)
                T.tile.cast(a, xb, "CAST_NONE", rotary)
                T.tile.gather_mask(even, a, "P0101")
                T.tile.gather_mask(odd, a, "P1010")
                T.tile.mul(result[0, :], even, co)
                T.tile.mul(product, odd, si)
                T.tile.sub(result[0, :], result[0, :], product)
                T.tile.mul(result[1, :], odd, co)
                T.tile.mul(product, even, si)
                T.tile.add(result[1, :], result[1, :], product)
                if vector_indices:
                    T.tile.createvecindex(lane, 0.0)
                    T.tile.mul(half_index, lane, 0.5)
                    T.tile.cast(floor_index, half_index, "CAST_FLOOR", rotary)
                    T.tile.cast(half_index, floor_index, "CAST_NONE", rotary)
                    T.tile.mul(a, half_index, 2.0)
                    T.tile.sub(lane, lane, a)
                    T.tile.mul(lane, lane, float(half))
                    T.tile.add(lane, lane, half_index)
                    T.tile.mul(lane, lane, 4.0)
                    T.tile.cast(floor_index, lane, "CAST_RINT", rotary)
                    T.reinterpretcast(offsets, floor_index, "uint32_t")
                else:
                    for i in T.Parallel(rotary):
                        offsets[i] = T.cast((i % 2 * half + i // 2) * 4, "uint32")
                T.tile.gather(a, result, offsets, 0)
                T.tile.cast(y, a, "CAST_RINT", rotary)
                T.copy(source[: dimension - rotary], out[row, head, : dimension - rotary])
                T.copy(y, out[row, head, dimension - rotary :])

    return main


def _partial_rope_heads(rows, heads, dimension, inverse):
    rotary, half = 64, 32
    count = heads * rotary
    sign = -1.0 if inverse else 1.0
    slots = 20

    @T.prim_func
    def main(
        x: T.Tensor((rows * heads, dimension), "bfloat16"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((rows * heads, dimension), "bfloat16"),
    ):
        with T.Kernel(T.min(slots, T.ceildiv(rows, 2)), is_npu=True) as (cid, vid):
            source = T.alloc_ub((heads, dimension), "bfloat16")
            xb = T.alloc_ub((heads, rotary), "bfloat16")
            a = T.alloc_ub((heads, rotary), "float32")
            even = T.alloc_ub((heads, half), "float32")
            odd = T.alloc_ub((heads, half), "float32")
            co_row = T.alloc_ub((1, half), "float32")
            si_row = T.alloc_ub((1, half), "float32")
            co = T.alloc_ub((heads, half), "float32")
            si = T.alloc_ub((heads, half), "float32")
            product = T.alloc_ub((heads, half), "float32")
            result = T.alloc_ub((2, heads, half), "float32")
            offsets = T.alloc_ub((count,), "uint32")
            lane = T.alloc_ub((count,), "float32")
            half_index = T.alloc_ub((count,), "float32")
            floor_index = T.alloc_ub((count,), "int32")
            parity = T.alloc_ub((count,), "float32")
            y = T.alloc_ub((heads, rotary), "bfloat16")
            active_lanes = T.min(slots, T.ceildiv(rows, 2)) * 2
            lane_id = cid * 2 + vid
            # Hoist rotary interleave gather offsets once per persistent AIV.
            T.tile.createvecindex(lane, 0.0)
            T.tile.mul(half_index, lane, 0.5)
            T.tile.cast(floor_index, half_index, "CAST_FLOOR", count)
            T.tile.cast(half_index, floor_index, "CAST_NONE", count)
            T.tile.mul(parity, half_index, 2.0)
            T.tile.sub(lane, lane, parity)
            T.tile.mul(lane, lane, float(heads * half))
            T.tile.add(lane, lane, half_index)
            T.tile.mul(lane, lane, 4.0)
            T.tile.cast(floor_index, lane, "CAST_RINT", count)
            T.reinterpretcast(offsets, floor_index, "uint32_t")
            for step in T.serial(T.ceildiv(T.max(0, rows - lane_id), active_lanes)):
                row = lane_id + step * active_lanes
                first = row * heads
                T.copy(x[first : first + heads, :], source)
                T.copy(source[:, dimension - rotary :], xb)
                T.copy(cosine[row : row + 1, :], co_row)
                T.copy(sine[row : row + 1, :], si_row)
                T.tile.broadcast(co, co_row)
                T.tile.broadcast(si, si_row)
                T.tile.mul(si, si, sign)
                T.tile.cast(a, xb, "CAST_NONE", count)
                T.tile.gather_mask(even, a, "P0101")
                T.tile.gather_mask(odd, a, "P1010")
                T.tile.mul(result[0, :, :], even, co)
                T.tile.mul(product, odd, si)
                T.tile.sub(result[0, :, :], result[0, :, :], product)
                T.tile.mul(result[1, :, :], odd, co)
                T.tile.mul(product, even, si)
                T.tile.add(result[1, :, :], result[1, :, :], product)
                T.tile.gather(a, result, offsets, 0)
                T.tile.cast(y, a, "CAST_RINT", count)
                # The pinned UB->GM copy assumes a compact UB source. Store
                # the complete head before replacing its rotary suffix.
                T.copy(source, out[first : first + heads, :])
                T.copy(y, out[first : first + heads, dimension - rotary :])
                T.set_flag("MTE3", "V", 7)
                T.wait_flag("MTE3", "V", 7)

    return main


def partial_rope_partition(rows, heads=8, dimension=512, stride=8, inverse=False):
    """Fused partial RoPE + interleaved all-partition packing for query AllToAllv.

    Bit-exact with model_ops.partial_rope(batch_heads=True) followed by
    memory.partition_rows(all_partitions=True, dynamic_count=True, stride=stride).
    """
    if heads < 1 or dimension < 64 or stride < 1:
        raise ValueError("Invalid fused partial RoPE partition geometry")
    rotary, half = 64, 32
    count_elems = heads * rotary
    sign = -1.0 if inverse else 1.0
    slots = 20
    per_rank = T.ceildiv(rows, stride)
    total_rows = per_rank * stride

    @T.prim_func
    def main(
        x: T.Tensor((rows * heads, dimension), "bfloat16"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((total_rows * heads, dimension), "bfloat16"),
    ):
        with T.Kernel(slots, is_npu=True) as (cid, vid):
            source = T.alloc_ub((heads, dimension), "bfloat16")
            zeros = T.alloc_ub((heads, dimension), "bfloat16")
            xb = T.alloc_ub((heads, rotary), "bfloat16")
            a = T.alloc_ub((heads, rotary), "float32")
            even = T.alloc_ub((heads, half), "float32")
            odd = T.alloc_ub((heads, half), "float32")
            co_row = T.alloc_ub((1, half), "float32")
            si_row = T.alloc_ub((1, half), "float32")
            co = T.alloc_ub((heads, half), "float32")
            si = T.alloc_ub((heads, half), "float32")
            product = T.alloc_ub((heads, half), "float32")
            result = T.alloc_ub((2, heads, half), "float32")
            offsets = T.alloc_ub((count_elems,), "uint32")
            lane = T.alloc_ub((count_elems,), "float32")
            half_index = T.alloc_ub((count_elems,), "float32")
            floor_index = T.alloc_ub((count_elems,), "int32")
            parity = T.alloc_ub((count_elems,), "float32")
            y = T.alloc_ub((heads, rotary), "bfloat16")
            lanes = slots * 2
            lane_id = cid * 2 + vid
            T.tile.createvecindex(lane, 0.0)
            T.tile.mul(half_index, lane, 0.5)
            T.tile.cast(floor_index, half_index, "CAST_FLOOR", count_elems)
            T.tile.cast(half_index, floor_index, "CAST_NONE", count_elems)
            T.tile.mul(parity, half_index, 2.0)
            T.tile.sub(lane, lane, parity)
            T.tile.mul(lane, lane, float(heads * half))
            T.tile.add(lane, lane, half_index)
            T.tile.mul(lane, lane, 4.0)
            T.tile.cast(floor_index, lane, "CAST_RINT", count_elems)
            T.reinterpretcast(offsets, floor_index, "uint32_t")
            for step in T.serial(T.ceildiv(T.max(0, rows - lane_id), lanes)):
                row = lane_id + step * lanes
                src_first = row * heads
                dst_row = (row % stride) * per_rank + (row // stride)
                dst_first = dst_row * heads
                T.copy(x[src_first : src_first + heads, :], source)
                T.copy(source[:, dimension - rotary :], xb)
                T.copy(cosine[row : row + 1, :], co_row)
                T.copy(sine[row : row + 1, :], si_row)
                T.tile.broadcast(co, co_row)
                T.tile.broadcast(si, si_row)
                T.tile.mul(si, si, sign)
                T.tile.cast(a, xb, "CAST_NONE", count_elems)
                T.tile.gather_mask(even, a, "P0101")
                T.tile.gather_mask(odd, a, "P1010")
                T.tile.mul(result[0, :, :], even, co)
                T.tile.mul(product, odd, si)
                T.tile.sub(result[0, :, :], result[0, :, :], product)
                T.tile.mul(result[1, :, :], odd, co)
                T.tile.mul(product, even, si)
                T.tile.add(result[1, :, :], result[1, :, :], product)
                T.tile.gather(a, result, offsets, 0)
                T.tile.cast(y, a, "CAST_RINT", count_elems)
                T.copy(source, out[dst_first : dst_first + heads, :])
                T.copy(y, out[dst_first : dst_first + heads, dimension - rotary :])
                T.set_flag("MTE3", "V", 7)
                T.wait_flag("MTE3", "V", 7)
            tail = total_rows - rows
            if tail > 0 and lane_id < tail:
                T.tile.fill(zeros, 0)
                T.pipe_barrier("ALL")
                pad_row = rows + lane_id
                dst_row = (pad_row % stride) * per_rank + (pad_row // stride)
                dst_first = dst_row * heads
                T.copy(zeros, out[dst_first : dst_first + heads, :])

    return main


def interleave_partial_rope(
    rows, heads=8, dimension=512, ranks=8, inverse=True, split_halves=False, half_offset=0
):
    """Fused interleaved partition restore + inverse partial RoPE after attention AllToAllv.

    Bit-exact with memory.interleave_rows(ranks=ranks, dynamic_count=True) followed by
    model_ops.partial_rope(batch_heads=True, inverse=inverse). When ``split_halves=True``,
    writes directly into split-half ReduceScatter order ``[R0_h0..R7_h0, R0_h1..R7_h1]``
    (with half 1 anchored at ``half_offset`` rows when ``half_offset > 0`` so half 0 and
    half 1 occupy statically disjoint buffer slices) and zeroes any padded tail rows
    ``[rows..ranks*ceil(rows/ranks))`` so downstream ``wo_a -> wo_b -> ReduceScatter`` can
    overlap across two halves with zero copies.
    """
    if heads < 1 or dimension < 64 or ranks < 1:
        raise ValueError("Invalid fused interleave partial RoPE geometry")
    rotary, half = 64, 32
    count_elems = heads * rotary
    sign = -1.0 if inverse else 1.0
    slots = 20
    per_rank = T.ceildiv(rows, ranks)
    if split_halves:
        padded = ranks * per_rank
        out_rows = 2 * half_offset if half_offset > 0 else padded

        @T.prim_func
        def main_split(
            x: T.Tensor((padded * heads, dimension), "bfloat16"),
            cosine: T.Tensor((rows, half), "float32"),
            sine: T.Tensor((rows, half), "float32"),
            out: T.Tensor((out_rows * heads, dimension), "bfloat16"),
        ):
            with T.Kernel(slots, is_npu=True) as (cid, vid):
                source = T.alloc_ub((heads, dimension), "bfloat16")
                zero_out = T.alloc_ub((heads, dimension), "bfloat16")
                xb = T.alloc_ub((heads, rotary), "bfloat16")
                a = T.alloc_ub((heads, rotary), "float32")
                even = T.alloc_ub((heads, half), "float32")
                odd = T.alloc_ub((heads, half), "float32")
                co_row = T.alloc_ub((1, half), "float32")
                si_row = T.alloc_ub((1, half), "float32")
                co = T.alloc_ub((heads, half), "float32")
                si = T.alloc_ub((heads, half), "float32")
                product = T.alloc_ub((heads, half), "float32")
                result = T.alloc_ub((2, heads, half), "float32")
                offsets = T.alloc_ub((count_elems,), "uint32")
                lane = T.alloc_ub((count_elems,), "float32")
                half_index = T.alloc_ub((count_elems,), "float32")
                floor_index = T.alloc_ub((count_elems,), "int32")
                parity = T.alloc_ub((count_elems,), "float32")
                y = T.alloc_ub((heads, rotary), "bfloat16")
                lanes = slots * 2
                lane_id = cid * 2 + vid
                h0 = per_rank // 2
                h1 = per_rank - h0
                h1_base = half_offset if half_offset > 0 else ranks * h0
                T.tile.fill(zero_out, 0.0)
                T.tile.createvecindex(lane, 0.0)
                T.tile.mul(half_index, lane, 0.5)
                T.tile.cast(floor_index, half_index, "CAST_FLOOR", count_elems)
                T.tile.cast(half_index, floor_index, "CAST_NONE", count_elems)
                T.tile.mul(parity, half_index, 2.0)
                T.tile.sub(lane, lane, parity)
                T.tile.mul(lane, lane, float(heads * half))
                T.tile.add(lane, lane, half_index)
                T.tile.mul(lane, lane, 4.0)
                T.tile.cast(floor_index, lane, "CAST_RINT", count_elems)
                T.reinterpretcast(offsets, floor_index, "uint32_t")
                for step in T.serial(T.ceildiv(T.max(0, padded - lane_id), lanes)):
                    row = lane_id + step * lanes
                    r = row // per_rank
                    l = row % per_rank
                    dst_row = T.if_then_else(l < h0, r * h0 + l, h1_base + r * h1 + (l - h0))
                    dst_first = dst_row * heads
                    if row < rows:
                        src_row = (row % ranks) * per_rank + (row // ranks)
                        src_first = src_row * heads
                        T.copy(x[src_first : src_first + heads, :], source)
                        T.copy(source[:, dimension - rotary :], xb)
                        T.copy(cosine[row : row + 1, :], co_row)
                        T.copy(sine[row : row + 1, :], si_row)
                        T.tile.broadcast(co, co_row)
                        T.tile.broadcast(si, si_row)
                        T.tile.mul(si, si, sign)
                        T.tile.cast(a, xb, "CAST_NONE", count_elems)
                        T.tile.gather_mask(even, a, "P0101")
                        T.tile.gather_mask(odd, a, "P1010")
                        T.tile.mul(result[0, :, :], even, co)
                        T.tile.mul(product, odd, si)
                        T.tile.sub(result[0, :, :], result[0, :, :], product)
                        T.tile.mul(result[1, :, :], odd, co)
                        T.tile.mul(product, even, si)
                        T.tile.add(result[1, :, :], result[1, :, :], product)
                        T.tile.gather(a, result, offsets, 0)
                        T.tile.cast(y, a, "CAST_RINT", count_elems)
                        T.copy(source, out[dst_first : dst_first + heads, :])
                        T.copy(y, out[dst_first : dst_first + heads, dimension - rotary :])
                    else:
                        T.copy(zero_out, out[dst_first : dst_first + heads, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

        return main_split

    @T.prim_func
    def main(
        x: T.Tensor((ranks * per_rank * heads, dimension), "bfloat16"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((rows * heads, dimension), "bfloat16"),
    ):
        with T.Kernel(slots, is_npu=True) as (cid, vid):
            source = T.alloc_ub((heads, dimension), "bfloat16")
            xb = T.alloc_ub((heads, rotary), "bfloat16")
            a = T.alloc_ub((heads, rotary), "float32")
            even = T.alloc_ub((heads, half), "float32")
            odd = T.alloc_ub((heads, half), "float32")
            co_row = T.alloc_ub((1, half), "float32")
            si_row = T.alloc_ub((1, half), "float32")
            co = T.alloc_ub((heads, half), "float32")
            si = T.alloc_ub((heads, half), "float32")
            product = T.alloc_ub((heads, half), "float32")
            result = T.alloc_ub((2, heads, half), "float32")
            offsets = T.alloc_ub((count_elems,), "uint32")
            lane = T.alloc_ub((count_elems,), "float32")
            half_index = T.alloc_ub((count_elems,), "float32")
            floor_index = T.alloc_ub((count_elems,), "int32")
            parity = T.alloc_ub((count_elems,), "float32")
            y = T.alloc_ub((heads, rotary), "bfloat16")
            lanes = slots * 2
            lane_id = cid * 2 + vid
            T.tile.createvecindex(lane, 0.0)
            T.tile.mul(half_index, lane, 0.5)
            T.tile.cast(floor_index, half_index, "CAST_FLOOR", count_elems)
            T.tile.cast(half_index, floor_index, "CAST_NONE", count_elems)
            T.tile.mul(parity, half_index, 2.0)
            T.tile.sub(lane, lane, parity)
            T.tile.mul(lane, lane, float(heads * half))
            T.tile.add(lane, lane, half_index)
            T.tile.mul(lane, lane, 4.0)
            T.tile.cast(floor_index, lane, "CAST_RINT", count_elems)
            T.reinterpretcast(offsets, floor_index, "uint32_t")
            for step in T.serial(T.ceildiv(T.max(0, rows - lane_id), lanes)):
                row = lane_id + step * lanes
                src_row = (row % ranks) * per_rank + (row // ranks)
                src_first = src_row * heads
                dst_first = row * heads
                T.copy(x[src_first : src_first + heads, :], source)
                T.copy(source[:, dimension - rotary :], xb)
                T.copy(cosine[row : row + 1, :], co_row)
                T.copy(sine[row : row + 1, :], si_row)
                T.tile.broadcast(co, co_row)
                T.tile.broadcast(si, si_row)
                T.tile.mul(si, si, sign)
                T.tile.cast(a, xb, "CAST_NONE", count_elems)
                T.tile.gather_mask(even, a, "P0101")
                T.tile.gather_mask(odd, a, "P1010")
                T.tile.mul(result[0, :, :], even, co)
                T.tile.mul(product, odd, si)
                T.tile.sub(result[0, :, :], result[0, :, :], product)
                T.tile.mul(result[1, :, :], odd, co)
                T.tile.mul(product, even, si)
                T.tile.add(result[1, :, :], result[1, :, :], product)
                T.tile.gather(a, result, offsets, 0)
                T.tile.cast(y, a, "CAST_RINT", count_elems)
                T.copy(source, out[dst_first : dst_first + heads, :])
                T.copy(y, out[dst_first : dst_first + heads, dimension - rotary :])
                T.set_flag("MTE3", "V", 7)
                T.wait_flag("MTE3", "V", 7)

    return main


def gather_attention(rows, capacity, compressed_capacity, compressed=True):
    selected = 640 if compressed else 128

    @T.prim_func
    def main(
        swa: T.Tensor((capacity, 512), "bfloat16"),
        long_kv: T.Tensor((compressed_capacity, 512), "bfloat16"),
        swa_indices: T.Tensor((rows, 128), "int32"),
        long_indices: T.Tensor((rows, 512), "int32"),
        out: T.Tensor((rows, selected, 512), "bfloat16"),
        mask: T.Tensor((rows, selected), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows * selected, 2), is_npu=True) as (cid, vid):
            values = T.alloc_ub((512,), "bfloat16")
            flag = T.alloc_ub((8,), "int32")
            index = cid * 2 + vid
            row = index // selected
            slot = index % selected
            if row < rows:
                T.tile.fill(values, 0.0)
                flag[0] = -1
                if slot < 128:
                    source = swa_indices[row, slot]
                    if source >= 0 and source < capacity:
                        T.copy(swa[source, :], values)
                        flag[0] = 0
                else:
                    if compressed:
                        source = long_indices[row, slot - 128]
                        if source >= 0 and source < compressed_capacity:
                            T.copy(long_kv[source, :], values)
                            flag[0] = 0
                T.set_flag("S", "MTE3", 6)
                T.wait_flag("S", "MTE3", 6)
                T.copy(values, out[row, slot, :])
                T.copy(flag[:1], mask[row, slot : slot + 1])
                # A bounded physical block handles successive query rows.
                # Both producers must wait until DMA has consumed their UB.
                T.set_flag("MTE3", "V", 7)
                T.wait_flag("MTE3", "V", 7)
                T.set_flag("MTE3", "S", 7)
                T.wait_flag("MTE3", "S", 7)

    return main


def swiglu_packed(rows, width, limit=10.0):
    @T.prim_func
    def main(
        packed: T.Tensor((rows, 2 * width), "bfloat16"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            gb = T.alloc_ub((width,), "bfloat16")
            ub = T.alloc_ub((width,), "bfloat16")
            g = T.alloc_ub((width,), "float32")
            u = T.alloc_ub((width,), "float32")
            exp = T.alloc_ub((width,), "float32")
            y = T.alloc_ub((width,), "bfloat16")
            row = cid * 2 + vid
            if row < rows:
                T.copy(packed[row, :width], gb)
                T.copy(packed[row, width:], ub)
                T.tile.cast(g, gb, "CAST_NONE", width)
                T.tile.cast(u, ub, "CAST_NONE", width)
                T.tile.min(g, g, limit)
                T.tile.min(u, u, limit)
                T.tile.max(u, u, -limit)
                T.tile.mul(exp, g, -1.0)
                T.tile.exp(exp, exp)
                T.tile.add(exp, exp, 1.0)
                T.tile.div(g, g, exp)
                T.tile.mul(u, u, g)
                T.tile.cast(y, u, "CAST_RINT", width)
                T.copy(y, out[row, :])

    return main


def _swiglu_packed_quant_grid(rows, width, limit=10.0):
    @T.prim_func
    def main(
        packed: T.Tensor((rows, 2 * width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            gb = T.alloc_ub((width,), "bfloat16")
            ub = T.alloc_ub((width,), "bfloat16")
            g = T.alloc_ub((width,), "float32")
            u = T.alloc_ub((width,), "float32")
            exp = T.alloc_ub((width,), "float32")
            y = T.alloc_ub((width,), "bfloat16")
            yb = T.alloc_ub((1, width), "bfloat16")
            row = cid * 2 + vid
            if row < rows:
                T.copy(packed[row, :width], gb)
                T.copy(packed[row, width:], ub)
                T.tile.cast(g, gb, "CAST_NONE", width)
                T.tile.cast(u, ub, "CAST_NONE", width)
                T.tile.min(g, g, limit)
                T.tile.min(u, u, limit)
                T.tile.max(u, u, -limit)
                T.tile.mul(exp, g, -1.0)
                T.tile.exp(exp, exp)
                T.tile.add(exp, exp, 1.0)
                T.tile.div(g, g, exp)
                T.tile.mul(u, u, g)
                T.tile.cast(y, u, "CAST_RINT", width)
                T.copy(y[:], yb[0, :])
                quantize_bf16_row(yb, out, scales, row, width)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def swiglu_packed_quant(rows, width, limit=10.0):
    """Fused packed SiLU-and-up gate with per-row INT8 quantization.

    Bit-exact with the separate swiglu_packed -> quantize pair: the gated FP32
    row rounds through BF16 exactly as the standalone kernels do. Uses a 20-slot
    (40-AIV) 1-wave persistent loop with 8-row UB batching for large batches
    (`width <= 512` and `rows >= 80`) and 1-row fast path for small decode batches.
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_rows

    if width > 512:

        @T.prim_func
        def main_wide(
            packed: T.Tensor((rows, 2 * width), "bfloat16"),
            out: T.Tensor((rows, width), "int8"),
            scales: T.Tensor((rows,), "float32"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                gb = T.alloc_ub((1, width), "bfloat16")
                ub = T.alloc_ub((1, width), "bfloat16")
                g = T.alloc_ub((1, width), "float32")
                u = T.alloc_ub((1, width), "float32")
                exp = T.alloc_ub((1, width), "float32")
                yb = T.alloc_ub((1, width), "bfloat16")
                aiv = cid * 2 + vid
                if aiv < rows:
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(packed[row : row + 1, :width], gb)
                        T.copy(packed[row : row + 1, width:], ub)
                        T.tile.cast(g, gb, "CAST_NONE", width)
                        T.tile.cast(u, ub, "CAST_NONE", width)
                        T.tile.min(g, g, limit)
                        T.tile.min(u, u, limit)
                        T.tile.max(u, u, -limit)
                        T.tile.mul(exp, g, -1.0)
                        T.tile.exp(exp, exp)
                        T.tile.add(exp, exp, 1.0)
                        T.tile.div(g, g, exp)
                        T.tile.mul(u, u, g)
                        T.tile.cast(yb, u, "CAST_RINT", width)
                        quantize_bf16_row(yb, out, scales, row, width)
                        T.set_flag("MTE3", "V", 7)
                        T.wait_flag("MTE3", "V", 7)

        return main_wide.with_attr("orinfer.component_sources", COMPONENT_SOURCES)

    row_tile = 8

    @T.prim_func
    def main(
        packed: T.Tensor((rows, 2 * width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            aiv = cid * 2 + vid
            if rows < 80:
                gb1 = T.alloc_ub((1, width), "bfloat16")
                ub1 = T.alloc_ub((1, width), "bfloat16")
                g1 = T.alloc_ub((1, width), "float32")
                u1 = T.alloc_ub((1, width), "float32")
                exp1 = T.alloc_ub((1, width), "float32")
                yb1 = T.alloc_ub((1, width), "bfloat16")
                if aiv < rows:
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(packed[row : row + 1, :width], gb1)
                        T.copy(packed[row : row + 1, width:], ub1)
                        T.tile.cast(g1, gb1, "CAST_NONE", width)
                        T.tile.cast(u1, ub1, "CAST_NONE", width)
                        T.tile.min(g1, g1, limit)
                        T.tile.min(u1, u1, limit)
                        T.tile.max(u1, u1, -limit)
                        T.tile.mul(exp1, g1, -1.0)
                        T.tile.exp(exp1, exp1)
                        T.tile.add(exp1, exp1, 1.0)
                        T.tile.div(g1, g1, exp1)
                        T.tile.mul(u1, u1, g1)
                        T.tile.cast(yb1, u1, "CAST_RINT", width)
                        quantize_bf16_row(yb1, out, scales, row, width)
                        T.set_flag("MTE3", "V", 7)
                        T.wait_flag("MTE3", "V", 7)
            else:
                b_gb = T.alloc_ub((row_tile, width), "bfloat16")
                b_ub = T.alloc_ub((row_tile, width), "bfloat16")
                b_g = T.alloc_ub((row_tile, width), "float32")
                b_u = T.alloc_ub((row_tile, width), "float32")
                b_exp = T.alloc_ub((row_tile, width), "float32")
                b_yb = T.alloc_ub((row_tile, width), "bfloat16")
                b_maximum = T.alloc_ub((row_tile, 1), "float32")
                b_divisor = T.alloc_ub((row_tile, 1), "float32")
                b_scale_residual = T.alloc_ub((row_tile, 1), "float32")
                b_scale_negative = T.alloc_ub((row_tile, 1), "float32")
                b_scale_high = T.alloc_ub((row_tile, 1), "float32")
                b_scale_low = T.alloc_ub((row_tile, 1), "float32")
                b_scale = T.alloc_ub((row_tile, 1), "float32")
                b_scale_tile = T.alloc_ub((row_tile, width), "float32")
                b_scale_high_tile = T.alloc_ub((row_tile, width), "float32")
                b_scale_low_tile = T.alloc_ub((row_tile, width), "float32")
                b_residual = T.alloc_ub((row_tile, width), "float32")
                b_quotient_low = T.alloc_ub((row_tile, width), "float32")
                b_product = T.alloc_ub((row_tile, width), "float32")
                b_rounded = T.alloc_ub((row_tile, width), "float16")
                b_yq = T.alloc_ub((row_tile, width), "int8")
                blocks = T.ceildiv(rows, row_tile)
                T.tile.fill(b_divisor, 127.0)
                for step in T.serial(T.ceildiv(T.max(0, blocks - aiv), 40)):
                    base = (aiv + step * 40) * row_tile
                    valid = T.min(row_tile, rows - base)
                    if valid < row_tile:
                        T.tile.fill(b_gb, 0.0)
                        T.tile.fill(b_ub, 0.0)
                    T.copy(packed[base : base + valid, :width], b_gb[:valid, :])
                    T.copy(packed[base : base + valid, width:], b_ub[:valid, :])
                    T.tile.cast(b_g, b_gb, "CAST_NONE", row_tile * width)
                    T.tile.cast(b_u, b_ub, "CAST_NONE", row_tile * width)
                    T.tile.min(b_g, b_g, limit)
                    T.tile.min(b_u, b_u, limit)
                    T.tile.max(b_u, b_u, -limit)
                    T.tile.mul(b_exp, b_g, -1.0)
                    T.tile.exp(b_exp, b_exp)
                    T.tile.add(b_exp, b_exp, 1.0)
                    T.tile.div(b_g, b_g, b_exp)
                    T.tile.mul(b_u, b_u, b_g)
                    T.tile.cast(b_yb, b_u, "CAST_RINT", row_tile * width)
                    T.tile.cast(b_g, b_yb, "CAST_NONE", row_tile * width)
                    T.tile.abs(b_u, b_g)
                    T.reduce_max(b_u, b_maximum, dim=1)
                    T.tile.max(b_maximum, b_maximum, 1e-12)
                    div_127_fp32(b_maximum, b_divisor, b_scale, b_scale_negative, b_scale_residual)
                    for r in T.serial(row_tile):
                        b_scale_high[r, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", b_scale[r, 0]), T.uint32(4294963200)
                            ),
                        )
                    T.tile.sub(b_scale_low, b_scale, b_scale_high)
                    T.tile.broadcast(b_scale_tile, b_scale)
                    T.tile.broadcast(b_scale_high_tile, b_scale_high)
                    T.tile.broadcast(b_scale_low_tile, b_scale_low)
                    div_fp32_rows(
                        b_g,
                        b_scale_tile,
                        b_scale_high_tile,
                        b_scale_low_tile,
                        b_g,
                        b_residual,
                        b_u,
                        b_quotient_low,
                        b_product,
                    )
                    T.tile.min(b_g, b_g, 127.0)
                    T.tile.max(b_g, b_g, -127.0)
                    T.tile.round(b_g, b_g, row_tile * width)
                    T.tile.cast(b_rounded, b_g, "CAST_RINT", row_tile * width)
                    T.tile.cast(b_yq, b_rounded, "CAST_RINT", row_tile * width)
                    T.copy(b_yq[:valid, :], out[base : base + valid, :])
                    T.copy(b_scale[:valid, 0], scales[base : base + valid])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def swiglu_packed_quant_active(rows, width, limit=10.0, selected=6):
    """Apply the shared arithmetic to the routed prefix, with a GPU-owned bound.

    The routing prefix scan writes its live count after the token error rows.
    Capacity and the scalar row ABI remain fixed for ACL Graph replay.
    """
    from tilelang import tvm

    tir = tvm.tir
    function = _swiglu_packed_quant_grid(rows, width, limit)
    handle = tir.Var("active_counts_handle", "handle")
    counts = tir.decl_buffer((rows // selected + 1,), "int32", name="active_counts")
    active = tir.Max(0, tir.Min(rows, tir.BufferLoad(counts, [rows // selected])))
    guarded = 0

    def guard(node):
        nonlocal guarded
        if isinstance(node, tir.IfThenElse):
            if not isinstance(node.condition, tir.LT):
                raise ValueError("Unexpected packed quantization row guard")
            guarded += 1
            return tir.IfThenElse(
                tir.And(node.condition, node.condition.a < active),
                node.then_case,
                node.else_case,
            )
        return None

    body = tir.stmt_functor.ir_transform(function.body, None, guard, ["tir.IfThenElse"])
    if guarded != 1:
        raise ValueError("Packed quantization must have one shared row boundary")

    def live_grid(node):
        if not (
            isinstance(node, tir.AttrStmt)
            and node.attr_key == "thread_extent"
            and node.node.thread_tag == "blockIdx.x"
        ):
            return None
        wave = tir.Var("live_wave", "int32")
        logical = node.node.var + wave * 64
        body = tir.stmt_functor.substitute(node.body, {node.node.var: logical})
        body = tir.For(wave, 0, tir.floordiv(active + 127, 128), tir.ForKind.SERIAL, body)
        return tir.AttrStmt(node.node, node.attr_key, 64, body)

    body = tir.stmt_functor.ir_transform(body, None, live_grid, ["tir.AttrStmt"])
    return tir.PrimFunc(
        list(function.params) + [handle],
        body,
        function.ret_type,
        dict(function.buffer_map) | {handle: counts},
        function.attrs,
    )


def swiglu_packed_quant_active_p20(rows, width, limit=10.0, selected=6):
    """20-AIC (40-AIV) persistent active-bounded SwiGLU + INT8 quantization."""

    @T.prim_func
    def main(
        packed: T.Tensor((rows, 2 * width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
        active_counts: T.Tensor((rows // selected + 1,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            gb = T.alloc_ub((1, width), "bfloat16")
            ub = T.alloc_ub((1, width), "bfloat16")
            g = T.alloc_ub((1, width), "float32")
            u = T.alloc_ub((1, width), "float32")
            exp = T.alloc_ub((1, width), "float32")
            yb = T.alloc_ub((1, width), "bfloat16")
            aiv = cid * 2 + vid
            active = T.max(0, T.min(rows, active_counts[rows // selected]))
            if aiv < active:
                for step in T.serial(T.ceildiv(active - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(packed[row : row + 1, :width], gb)
                    T.copy(packed[row : row + 1, width:], ub)
                    T.tile.cast(g, gb, "CAST_NONE", width)
                    T.tile.cast(u, ub, "CAST_NONE", width)
                    T.tile.min(g, g, limit)
                    T.tile.min(u, u, limit)
                    T.tile.max(u, u, -limit)
                    T.tile.mul(exp, g, -1.0)
                    T.tile.exp(exp, exp)
                    T.tile.add(exp, exp, 1.0)
                    T.tile.div(g, g, exp)
                    T.tile.mul(u, u, g)
                    T.tile.cast(yb, u, "CAST_RINT", width)
                    quantize_bf16_row(yb, out, scales, row, width)
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def add_shared(rows, width):
    block = math.gcd(width, 256)
    blocks = width // block

    @T.prim_func
    def main(
        routed: T.Tensor((rows, width), "float32"),
        shared: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows * blocks, 2), is_npu=True) as (cid, vid):
            r = T.alloc_ub((block,), "float32")
            rb = T.alloc_ub((block,), "bfloat16")
            sb = T.alloc_ub((block,), "bfloat16")
            s = T.alloc_ub((block,), "float32")
            y = T.alloc_ub((block,), "bfloat16")
            index = cid * 2 + vid
            row = index // blocks
            start = index % blocks * block
            if row < rows:
                T.copy(routed[row, start : start + block], r)
                T.copy(shared[row, start : start + block], sb)
                T.tile.cast(rb, r, "CAST_RINT", block)
                T.tile.cast(r, rb, "CAST_NONE", block)
                T.tile.cast(s, sb, "CAST_NONE", block)
                T.tile.add(r, r, s)
                T.tile.cast(y, r, "CAST_RINT", block)
                T.copy(y, out[row, start : start + block])

    return main


def split(rows, left, right):
    total = left + right
    if total * 2 <= 131072 and left % 16 == 0 and right % 16 == 0:

        @T.prim_func
        def main_fast(
            packed: T.Tensor((rows, total), "bfloat16"),
            first: T.Tensor((rows, left), "bfloat16"),
            second: T.Tensor((rows, right), "bfloat16"),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                with T.Scope("V"):
                    buf = T.alloc_ub((total,), "bfloat16")
                    aiv = cid * 2 + vid
                    if aiv < rows:
                        for step in T.serial(T.ceildiv(rows - aiv, 40)):
                            row = aiv + step * 40
                            T.copy(packed[row, :], buf)
                            T.set_flag("MTE2", "MTE3", 0)
                            T.wait_flag("MTE2", "MTE3", 0)
                            T.copy(buf[:left], first[row, :])
                            T.copy(buf[left:], second[row, :])
                            T.set_flag("MTE3", "MTE2", 0)
                            T.wait_flag("MTE3", "MTE2", 0)

        return main_fast.with_attr("orinfer.explicit_sync", True)

    block = math.gcd(math.gcd(left, right), 256)
    blocks = (left + right) // block

    @T.prim_func
    def main(
        packed: T.Tensor((rows, left + right), "bfloat16"),
        first: T.Tensor((rows, left), "bfloat16"),
        second: T.Tensor((rows, right), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows * blocks, 2), is_npu=True) as (cid, vid):
            a = T.alloc_ub((block,), "bfloat16")
            index = cid * 2 + vid
            row = index // blocks
            start = index % blocks * block
            if row < rows:
                T.copy(packed[row, start : start + block], a)
                if start < left:
                    T.copy(a, first[row, start : start + block])
                else:
                    T.copy(a, second[row, start - left : start - left + block])

    return main


def block_first(rows, block_size=5):
    """Select each fixed-size packet's anchor without a host round trip."""

    @T.prim_func
    def main(
        source: T.Tensor((rows * block_size,), "int32"),
        out: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, 2), is_npu=True) as (cid, vid):
            data = T.alloc_ub((8,), "int32")
            row = cid * 2 + vid
            if row < rows:
                T.copy(source[row * block_size : row * block_size + 1], data[:1])
                T.copy(data[:1], out[row : row + 1])

    return main


def norm_quant_dual(rows, width, eps=1e-20):
    """Fused RMSNorm + per-row INT8 quant returning both BF16 normed and INT8 outputs.

    Bit-exact with model_ops.norm(rows, width) -> vector.quantize(rows, width).
    Used on non-KV-source indexer layers where weights_proj reads BF16 normed
    hidden states while wkv/wq_a read the INT8 quantized activations.
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        normed: T.Tensor((rows, width), "bfloat16"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                squared = T.alloc_ub((1, width), "float32")
                variance = T.alloc_ub((1, 1), "float32")
                inverse = T.alloc_ub((1, 1), "float32")
                correction = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                absolute = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                divisor = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((1, 1), "float32")
                scale_residual = T.alloc_ub((1, 1), "float32")
                scale_negative = T.alloc_ub((1, 1), "float32")
                scale_high = T.alloc_ub((1, 1), "float32")
                scale_low = T.alloc_ub((1, 1), "float32")
                scale_tile = T.alloc_ub((1, width), "float32")
                residual = T.alloc_ub((1, width), "float32")
                quotient_low = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq = T.alloc_ub((1, width), "int8")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(weight[:], w)
                    T.tile.fill(divisor, 127.0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(x[row, :], xb)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(norm_a, xb, "CAST_NONE", width)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(squared, norm_a, norm_a)
                        T.pipe_barrier("V")
                        T.reduce_sum(squared, variance, dim=1)
                        T.pipe_barrier("V")
                        T.tile.mul(variance, variance, 1.0 / width)
                        T.pipe_barrier("V")
                        T.tile.add(variance, variance, eps)
                        T.pipe_barrier("V")
                        rsqrt_fp32(variance, inverse, correction)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        T.tile.mul(norm_a, norm_a, inverse[0, 0])
                        T.pipe_barrier("V")
                        T.tile.mul(norm_a, norm_a, w)
                        T.pipe_barrier("V")
                        T.tile.cast(y, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 0)
                        T.wait_flag("V", "MTE3", 0)
                        # Overlap BF16 store on MTE3 while V runs INT8 quant from y.
                        T.copy(y, normed[row : row + 1, :])
                        T.pipe_barrier("V")
                        T.tile.cast(a, y, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.abs(absolute, a)
                        T.pipe_barrier("V")
                        T.reduce_max(absolute, maximum, dim=1)
                        T.pipe_barrier("V")
                        T.tile.max(maximum, maximum, 1e-12)
                        T.pipe_barrier("V")
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        scale_high[0, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)
                            ),
                        )
                        T.set_flag("S", "V", 3)
                        T.wait_flag("S", "V", 3)
                        T.tile.sub(scale_low, scale, scale_high)
                        T.tile.broadcast(scale_tile, scale)
                        T.pipe_barrier("V")
                        div_fp32_scalar(
                            a,
                            scale_tile,
                            scale_high,
                            scale_low,
                            a,
                            residual,
                            absolute,
                            quotient_low,
                            product,
                        )
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(yq, rounded, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 1)
                        T.wait_flag("V", "MTE3", 1)
                        T.copy(yq, out[row : row + 1, :])
                        T.copy(scale, scales[row : row + 1])
                        T.set_flag("MTE3", "V", 1)
                        T.wait_flag("MTE3", "V", 1)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES).with_attr(
        "orinfer.explicit_sync", True
    )


def norm_rope_quant_f16(rows, dimension=128, eps=1e-20):
    """Fused Indexer-Key chain: RMSNorm + trailing-64 RoPE + INT8 quant + FP16 scale.

    Bit-exact with model_ops.norm(128) -> model_ops.partial_rope(1, 128) ->
    vector.quantize(128, fp16_query_scale=False) -> model_ops.convert(f32->f16).
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    if dimension < 64 or dimension % 32:
        raise ValueError("Invalid indexer key dimension")
    rotary, half = 64, 32

    @T.prim_func
    def main(
        x: T.Tensor((rows, dimension), "bfloat16"),
        weight: T.Tensor((dimension,), "float32"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((rows, dimension), "int8"),
        scales: T.Tensor((rows, 1), "float16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((1, dimension), "bfloat16")
            norm_a = T.alloc_ub((1, dimension), "float32")
            w = T.alloc_ub((1, dimension), "float32")
            sq = T.alloc_ub((1, dimension), "float32")
            var = T.alloc_ub((1, 1), "float32")
            inv = T.alloc_ub((1, 1), "float32")
            corr = T.alloc_ub((1, 1), "float32")
            normed = T.alloc_ub((1, dimension), "bfloat16")
            rot_bf = T.alloc_ub((rotary,), "bfloat16")
            rot_f = T.alloc_ub((rotary,), "float32")
            even = T.alloc_ub((half,), "float32")
            odd = T.alloc_ub((half,), "float32")
            co = T.alloc_ub((half,), "float32")
            si = T.alloc_ub((half,), "float32")
            prod = T.alloc_ub((half,), "float32")
            res = T.alloc_ub((2, half), "float32")
            offsets = T.alloc_ub((rotary,), "uint32")
            lane = T.alloc_ub((rotary,), "float32")
            half_idx = T.alloc_ub((rotary,), "float32")
            floor_idx = T.alloc_ub((rotary,), "int32")
            parity = T.alloc_ub((rotary,), "float32")
            rot_y = T.alloc_ub((rotary,), "bfloat16")
            a = T.alloc_ub((1, dimension), "float32")
            absolute = T.alloc_ub((1, dimension), "float32")
            maximum = T.alloc_ub((1, 1), "float32")
            divisor = T.alloc_ub((1, 1), "float32")
            scale = T.alloc_ub((1, 1), "float32")
            half_scale = T.alloc_ub((1, 1), "float16")
            scale_residual = T.alloc_ub((1, 1), "float32")
            scale_negative = T.alloc_ub((1, 1), "float32")
            scale_high = T.alloc_ub((1, 1), "float32")
            scale_low = T.alloc_ub((1, 1), "float32")
            scale_tile = T.alloc_ub((1, dimension), "float32")
            residual = T.alloc_ub((1, dimension), "float32")
            quotient_low = T.alloc_ub((1, dimension), "float32")
            product = T.alloc_ub((1, dimension), "float32")
            rounded = T.alloc_ub((1, dimension), "float16")
            yq = T.alloc_ub((1, dimension), "int8")
            aiv = cid * 2 + vid
            if aiv < rows:
                T.copy(weight[:], w[0, :])
                T.tile.fill(divisor, 127.0)
                T.tile.createvecindex(lane, 0.0)
                T.tile.mul(half_idx, lane, 0.5)
                T.tile.cast(floor_idx, half_idx, "CAST_FLOOR", rotary)
                T.tile.cast(half_idx, floor_idx, "CAST_NONE", rotary)
                T.tile.mul(parity, half_idx, 2.0)
                T.tile.sub(lane, lane, parity)
                T.tile.mul(lane, lane, float(half))
                T.tile.add(lane, lane, half_idx)
                T.tile.mul(lane, lane, 4.0)
                T.tile.cast(floor_idx, lane, "CAST_RINT", rotary)
                T.reinterpretcast(offsets, floor_idx, "uint32_t")
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(x[row : row + 1, :], xb)
                    T.copy(cosine[row, :], co)
                    T.copy(sine[row, :], si)
                    # Stage 1: RMSNorm -> BF16
                    T.tile.cast(norm_a, xb, "CAST_NONE", dimension)
                    T.tile.mul(sq, norm_a, norm_a)
                    T.reduce_sum(sq, var, dim=1)
                    T.tile.mul(var, var, 1.0 / dimension)
                    T.tile.add(var, var, eps)
                    rsqrt_fp32(var, inv, corr)
                    T.tile.mul(norm_a, norm_a, inv[0, 0])
                    T.tile.mul(norm_a, norm_a, w)
                    T.tile.cast(normed, norm_a, "CAST_RINT", dimension)
                    # Stage 2: Partial RoPE on trailing 64 -> BF16
                    T.copy(normed[0, dimension - rotary :], rot_bf)
                    T.tile.cast(rot_f, rot_bf, "CAST_NONE", rotary)
                    T.tile.gather_mask(even, rot_f, "P0101")
                    T.tile.gather_mask(odd, rot_f, "P1010")
                    T.tile.mul(res[0, :], even, co)
                    T.tile.mul(prod, odd, si)
                    T.tile.sub(res[0, :], res[0, :], prod)
                    T.tile.mul(res[1, :], odd, co)
                    T.tile.mul(prod, even, si)
                    T.tile.add(res[1, :], res[1, :], prod)
                    T.tile.gather(rot_f, res, offsets, 0)
                    T.tile.cast(rot_y, rot_f, "CAST_RINT", rotary)
                    T.copy(rot_y, normed[0, dimension - rotary :])
                    # Stage 3: Per-row INT8 quant (FP32 scale during division)
                    T.tile.cast(a, normed, "CAST_NONE", dimension)
                    T.tile.abs(absolute, a)
                    T.reduce_max(absolute, maximum, dim=1)
                    T.tile.max(maximum, maximum, 1e-12)
                    div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                    scale_high[0, 0] = T.reinterpret(
                        "float32",
                        T.bitwise_and(T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)),
                    )
                    T.tile.sub(scale_low, scale, scale_high)
                    T.tile.broadcast(scale_tile, scale)
                    div_fp32_scalar(
                        a,
                        scale_tile,
                        scale_high,
                        scale_low,
                        a,
                        residual,
                        absolute,
                        quotient_low,
                        product,
                    )
                    T.tile.min(a, a, 127.0)
                    T.tile.max(a, a, -127.0)
                    T.tile.round(a, a, dimension)
                    T.tile.cast(rounded, a, "CAST_RINT", dimension)
                    T.tile.cast(yq, rounded, "CAST_RINT", dimension)
                    # Stage 4: Convert FP32 scale to FP16
                    T.tile.cast(half_scale, scale, "CAST_RINT", 1)
                    T.copy(yq, out[row : row + 1, :])
                    T.copy(half_scale, scales[row : row + 1, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def partial_rope_quant_partition(rows, heads=32, dimension=128, first=0, stride=1, head_tile=8):
    """Fused Indexer-Query partial RoPE + FP16-scale INT8 quant + row partition.

    Bit-exact with model_ops.partial_rope(heads, dimension, batch_heads=True) ->
    vector.quantize(rows * heads, dimension, fp16_query_scale=True) ->
    memory.partition_rows(first=first, stride=stride, dynamic_count=True).

    When stride > 1 (non-SP replicated packets), each rank executes RoPE+Quant
    only on its own strided row partition (1/stride compute) and zero-fills any
    trailing uneven partition row identically to partition_rows.
    """
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_rows

    if (
        head_tile < 1
        or head_tile > 16
        or heads % head_tile
        or dimension < 64
        or dimension % 32
        or stride < 1
        or not 0 <= first < stride
    ):
        raise ValueError("Invalid partial_rope_quant_partition geometry")
    rotary, half = 64, 32
    head_groups = heads // head_tile
    rot_elems = head_tile * rotary
    out_rows = T.ceildiv(rows, stride) if stride > 1 else rows

    @T.prim_func
    def main(
        x: T.Tensor((rows * heads, dimension), "bfloat16"),
        cosine: T.Tensor((rows, half), "float32"),
        sine: T.Tensor((rows, half), "float32"),
        out: T.Tensor((out_rows * heads, dimension), "int8"),
        scales: T.Tensor((out_rows * heads,), "float16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            source = T.alloc_ub((head_tile, dimension), "bfloat16")
            xb = T.alloc_ub((head_tile, rotary), "bfloat16")
            rot_f = T.alloc_ub((head_tile, rotary), "float32")
            even = T.alloc_ub((head_tile, half), "float32")
            odd = T.alloc_ub((head_tile, half), "float32")
            co_row = T.alloc_ub((1, half), "float32")
            si_row = T.alloc_ub((1, half), "float32")
            co = T.alloc_ub((head_tile, half), "float32")
            si = T.alloc_ub((head_tile, half), "float32")
            prod = T.alloc_ub((head_tile, half), "float32")
            res = T.alloc_ub((2, head_tile, half), "float32")
            offsets = T.alloc_ub((rot_elems,), "uint32")
            lane = T.alloc_ub((rot_elems,), "float32")
            half_idx = T.alloc_ub((rot_elems,), "float32")
            floor_idx = T.alloc_ub((rot_elems,), "int32")
            parity = T.alloc_ub((rot_elems,), "float32")
            rot_y = T.alloc_ub((head_tile, rotary), "bfloat16")
            a = T.alloc_ub((head_tile, dimension), "float32")
            absolute = T.alloc_ub((head_tile, dimension), "float32")
            maximum = T.alloc_ub((head_tile, 1), "float32")
            scale = T.alloc_ub((head_tile, 1), "float32")
            divisor = T.alloc_ub((head_tile, 1), "float32")
            scale_residual = T.alloc_ub((head_tile, 1), "float32")
            scale_negative = T.alloc_ub((head_tile, 1), "float32")
            scale_high = T.alloc_ub((head_tile, 1), "float32")
            scale_low = T.alloc_ub((head_tile, 1), "float32")
            half_scale = T.alloc_ub((head_tile, 1), "float16")
            subnormal_h = T.alloc_ub((head_tile, 1), "float16")
            subnormal_f = T.alloc_ub((head_tile, 1), "float32")
            scale_tile = T.alloc_ub((head_tile, dimension), "float32")
            high_tile = T.alloc_ub((head_tile, dimension), "float32")
            low_tile = T.alloc_ub((head_tile, dimension), "float32")
            residual = T.alloc_ub((head_tile, dimension), "float32")
            quotient_low = T.alloc_ub((head_tile, dimension), "float32")
            product = T.alloc_ub((head_tile, dimension), "float32")
            rounded = T.alloc_ub((head_tile, dimension), "float16")
            yq = T.alloc_ub((head_tile, dimension), "int8")
            zero_i8 = T.alloc_ub((head_tile, dimension), "int8")
            zero_i16 = T.alloc_ub((head_tile * dimension // 2,), "int16")
            zero_f16 = T.alloc_ub((head_tile,), "float16")
            aiv = cid * 2 + vid
            items = out_rows * head_groups
            if aiv < items:
                T.tile.fill(divisor, 127.0)
                T.tile.fill(subnormal_h, 2.0**-24)
                T.tile.cast(subnormal_f, subnormal_h, "CAST_NONE", head_tile)
                if stride > 1:
                    T.reinterpretcast(zero_i8, zero_i16, "int8_t")
                    T.tile.fill(zero_i16, 0)
                    T.tile.fill(zero_f16, 0.0)
                T.tile.createvecindex(lane, 0.0)
                T.tile.mul(half_idx, lane, 0.5)
                T.tile.cast(floor_idx, half_idx, "CAST_FLOOR", rot_elems)
                T.tile.cast(half_idx, floor_idx, "CAST_NONE", rot_elems)
                T.tile.mul(parity, half_idx, 2.0)
                T.tile.sub(lane, lane, parity)
                T.tile.mul(lane, lane, float(head_tile * half))
                T.tile.add(lane, lane, half_idx)
                T.tile.mul(lane, lane, 4.0)
                T.tile.cast(floor_idx, lane, "CAST_RINT", rot_elems)
                T.reinterpretcast(offsets, floor_idx, "uint32_t")
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    flat = aiv + step * 40
                    out_row = flat // head_groups
                    hg = flat % head_groups
                    src_row = first + out_row * stride if stride > 1 else out_row
                    dst_first = out_row * heads + hg * head_tile
                    if stride == 1 or src_row < rows:
                        src_first = src_row * heads + hg * head_tile
                        T.copy(x[src_first : src_first + head_tile, :], source)
                        T.copy(source[:, dimension - rotary :], xb)
                        T.copy(cosine[src_row : src_row + 1, :], co_row)
                        T.copy(sine[src_row : src_row + 1, :], si_row)
                        T.tile.broadcast(co, co_row)
                        T.tile.broadcast(si, si_row)
                        T.tile.cast(rot_f, xb, "CAST_NONE", rot_elems)
                        T.tile.gather_mask(even, rot_f, "P0101")
                        T.tile.gather_mask(odd, rot_f, "P1010")
                        T.tile.mul(res[0, :, :], even, co)
                        T.tile.mul(prod, odd, si)
                        T.tile.sub(res[0, :, :], res[0, :, :], prod)
                        T.tile.mul(res[1, :, :], odd, co)
                        T.tile.mul(prod, even, si)
                        T.tile.add(res[1, :, :], res[1, :, :], prod)
                        T.tile.gather(rot_f, res, offsets, 0)
                        T.tile.cast(rot_y, rot_f, "CAST_RINT", rot_elems)
                        for h in T.unroll(head_tile):
                            T.copy(rot_y[h, :], source[h, dimension - rotary :])
                        T.tile.cast(a, source, "CAST_NONE", head_tile * dimension)
                        T.tile.abs(absolute, a)
                        T.reduce_max(absolute, maximum, dim=1)
                        T.tile.max(maximum, maximum, 1e-12)
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.tile.cast(half_scale, scale, "CAST_RINT", head_tile)
                        T.tile.cast(scale, half_scale, "CAST_NONE", head_tile)
                        T.tile.max(scale, scale, subnormal_f)
                        for h in T.serial(head_tile):
                            scale_high[h, 0] = T.reinterpret(
                                "float32",
                                T.bitwise_and(
                                    T.reinterpret("uint32", scale[h, 0]), T.uint32(4294963200)
                                ),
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
                        T.tile.round(a, a, head_tile * dimension)
                        T.tile.cast(rounded, a, "CAST_RINT", head_tile * dimension)
                        T.tile.cast(yq, rounded, "CAST_RINT", head_tile * dimension)
                        T.tile.cast(half_scale, scale, "CAST_RINT", head_tile)
                        T.copy(yq, out[dst_first : dst_first + head_tile, :])
                        T.copy(half_scale[:, 0], scales[dst_first : dst_first + head_tile])
                    else:
                        T.copy(zero_i8, out[dst_first : dst_first + head_tile, :])
                        T.copy(zero_f16, scales[dst_first : dst_first + head_tile])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def norm_quant_packed(rows, width, eps=1e-20):
    """Fused RMSNorm + per-row INT8 quantization packing each FP32 scale at byte offset ``width``.

    Bit-exact with ``norm_quant``, writing ``out[row, :width]`` (int8) and the
    32-byte-aligned trailing scale header ``out[row, width : width + 4]`` (f32)
    so SP8 AllGather transmits activation + scale in one collective.
    """
    if width % 32:
        raise ValueError("Packed norm_quant requires 32-byte aligned width")
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    stride = width + 32

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, stride), "int8"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                squared = T.alloc_ub((1, width), "float32")
                variance = T.alloc_ub((1, 1), "float32")
                inverse = T.alloc_ub((1, 1), "float32")
                correction = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                absolute = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                divisor = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((1, 1), "float32")
                scale_residual = T.alloc_ub((1, 1), "float32")
                scale_negative = T.alloc_ub((1, 1), "float32")
                scale_high = T.alloc_ub((1, 1), "float32")
                scale_low = T.alloc_ub((1, 1), "float32")
                scale_tile = T.alloc_ub((1, width), "float32")
                residual = T.alloc_ub((1, width), "float32")
                quotient_low = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq = T.alloc_ub((1, width), "int8")
                scale_pad = T.alloc_ub((1, 8), "float32")
                scale_bytes = T.alloc_ub((1, 32), "int8")
                T.reinterpretcast(scale_bytes, scale_pad, "int8_t")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(weight[:], w)
                    T.tile.fill(divisor, 127.0)
                    T.tile.fill(scale_pad, 0.0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(x[row, :], xb)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(norm_a, xb, "CAST_NONE", width)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(squared, norm_a, norm_a)
                        T.pipe_barrier("V")
                        T.reduce_sum(squared, variance, dim=1)
                        T.pipe_barrier("V")
                        T.tile.mul(variance, variance, 1.0 / width)
                        T.pipe_barrier("V")
                        T.tile.add(variance, variance, eps)
                        T.pipe_barrier("V")
                        rsqrt_fp32(variance, inverse, correction)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        T.tile.mul(norm_a, norm_a, inverse[0, 0])
                        T.pipe_barrier("V")
                        T.tile.mul(norm_a, norm_a, w)
                        T.pipe_barrier("V")
                        T.tile.cast(y, norm_a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(a, y, "CAST_NONE", width)
                        T.pipe_barrier("V")
                        T.tile.abs(absolute, a)
                        T.pipe_barrier("V")
                        T.reduce_max(absolute, maximum, dim=1)
                        T.pipe_barrier("V")
                        T.tile.max(maximum, maximum, 1e-12)
                        T.pipe_barrier("V")
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        scale_pad[0, 0] = scale[0, 0]
                        scale_high[0, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)
                            ),
                        )
                        T.set_flag("S", "V", 3)
                        T.wait_flag("S", "V", 3)
                        T.tile.sub(scale_low, scale, scale_high)
                        T.tile.broadcast(scale_tile, scale)
                        T.pipe_barrier("V")
                        div_fp32_scalar(
                            a,
                            scale_tile,
                            scale_high,
                            scale_low,
                            a,
                            residual,
                            absolute,
                            quotient_low,
                            product,
                        )
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(yq, rounded, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 1)
                        T.wait_flag("V", "MTE3", 1)
                        T.set_flag("S", "MTE3", 2)
                        T.wait_flag("S", "MTE3", 2)
                        T.copy(yq, out[row : row + 1, :width])
                        T.copy(scale_bytes, out[row : row + 1, width:stride])
                        T.set_flag("MTE3", "V", 1)
                        T.wait_flag("MTE3", "V", 1)
                        T.set_flag("MTE3", "S", 2)
                        T.wait_flag("MTE3", "S", 2)

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES).with_attr(
        "orinfer.explicit_sync", True
    )


def norm_quant_split_packed(rows, width, eps=1e-20):
    """Fused RMSNorm + packed INT8/scale + 3-plane BF16 split for single-AllGather FFN transport."""
    if width % 32:
        raise ValueError("Packed norm_quant_split requires 32-byte aligned width")
    from kernels.ascend.vector_math import div_127_fp32, div_fp32_scalar

    stride = width + 32

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, stride), "int8"),
        parts: T.Tensor((3, rows, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                sq = T.alloc_ub((1, width), "float32")
                var = T.alloc_ub((1, 1), "float32")
                inv = T.alloc_ub((1, 1), "float32")
                corr = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                p1 = T.alloc_ub((1, width), "bfloat16")
                p2 = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                divisor = T.alloc_ub((1, 1), "float32")
                scale_residual = T.alloc_ub((1, 1), "float32")
                scale_negative = T.alloc_ub((1, 1), "float32")
                scale_high = T.alloc_ub((1, 1), "float32")
                scale_low = T.alloc_ub((1, 1), "float32")
                scale = T.alloc_ub((1, 1), "float32")
                scale_tile = T.alloc_ub((1, width), "float32")
                quotient_low = T.alloc_ub((1, width), "float32")
                product = T.alloc_ub((1, width), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq = T.alloc_ub((1, width), "int8")
                scale_pad = T.alloc_ub((1, 8), "float32")
                scale_bytes = T.alloc_ub((1, 32), "int8")
                T.reinterpretcast(scale_bytes, scale_pad, "int8_t")
                aiv = cid * 2 + vid
                if aiv < rows:
                    T.copy(weight[:], w[0, :])
                    T.tile.fill(divisor, 127.0)
                    T.tile.fill(scale_pad, 0.0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    T.set_flag("V", "S", 0)
                    T.wait_flag("V", "S", 0)
                    for step in T.serial(T.ceildiv(rows - aiv, 40)):
                        row = aiv + step * 40
                        T.copy(x[row : row + 1, :], xb)
                        T.set_flag("MTE2", "V", 1)
                        T.wait_flag("MTE2", "V", 1)
                        T.tile.cast(norm_a, xb, "CAST_NONE", width)
                        T.set_flag("V", "MTE2", 1)
                        T.wait_flag("V", "MTE2", 1)
                        T.pipe_barrier("V")
                        T.tile.mul(sq, norm_a, norm_a)
                        T.pipe_barrier("V")
                        T.reduce_sum(sq, var, dim=1)
                        T.pipe_barrier("V")
                        T.tile.mul(var, var, 1.0 / width)
                        T.pipe_barrier("V")
                        T.tile.add(var, var, eps)
                        T.pipe_barrier("V")
                        rsqrt_fp32(var, inv, corr)
                        T.set_flag("V", "S", 2)
                        T.wait_flag("V", "S", 2)
                        T.tile.mul(norm_a, norm_a, inv[0, 0])
                        T.pipe_barrier("V")
                        T.tile.mul(norm_a, norm_a, w)
                        T.pipe_barrier("V")
                        T.tile.cast(y, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 1)
                        T.pipe_barrier("V")
                        T.tile.cast(a, y, "CAST_NONE", width)
                        T.wait_flag("V", "MTE3", 1)
                        T.copy(y, parts[0, row : row + 1, :])
                        T.pipe_barrier("V")
                        T.tile.sub(norm_a, norm_a, a)
                        T.pipe_barrier("V")
                        T.tile.cast(p1, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 2)
                        T.pipe_barrier("V")
                        T.tile.cast(sq, p1, "CAST_NONE", width)
                        T.wait_flag("V", "MTE3", 2)
                        T.copy(p1, parts[1, row : row + 1, :])
                        T.pipe_barrier("V")
                        T.tile.sub(norm_a, norm_a, sq)
                        T.pipe_barrier("V")
                        T.tile.cast(p2, norm_a, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 3)
                        T.pipe_barrier("V")
                        T.tile.abs(sq, a)
                        T.wait_flag("V", "MTE3", 3)
                        T.copy(p2, parts[2, row : row + 1, :])
                        T.set_flag("MTE3", "V", 3)
                        T.pipe_barrier("V")
                        T.reduce_max(sq, maximum, dim=1)
                        T.pipe_barrier("V")
                        T.tile.max(maximum, maximum, 1e-12)
                        T.pipe_barrier("V")
                        div_127_fp32(maximum, divisor, scale, scale_negative, scale_residual)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        scale_pad[0, 0] = scale[0, 0]
                        scale_high[0, 0] = T.reinterpret(
                            "float32",
                            T.bitwise_and(
                                T.reinterpret("uint32", scale[0, 0]), T.uint32(4294963200)
                            ),
                        )
                        T.set_flag("S", "V", 3)
                        T.wait_flag("S", "V", 3)
                        T.tile.sub(scale_low, scale, scale_high)
                        T.tile.broadcast(scale_tile, scale)
                        T.wait_flag("MTE3", "V", 3)
                        T.pipe_barrier("V")
                        div_fp32_scalar(
                            a,
                            scale_tile,
                            scale_high,
                            scale_low,
                            a,
                            norm_a,
                            sq,
                            quotient_low,
                            product,
                        )
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        T.tile.cast(yq, rounded, "CAST_RINT", width)
                        T.set_flag("V", "MTE3", 4)
                        T.wait_flag("V", "MTE3", 4)
                        T.set_flag("S", "MTE3", 5)
                        T.wait_flag("S", "MTE3", 5)
                        T.copy(yq, out[row : row + 1, :width])
                        T.copy(scale_bytes, out[row : row + 1, width:stride])
                        T.set_flag("MTE3", "V", 4)
                        T.wait_flag("MTE3", "V", 4)
                        T.set_flag("MTE3", "S", 5)
                        T.wait_flag("MTE3", "S", 5)

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.component_sources", COMPONENT_SOURCES
    )
