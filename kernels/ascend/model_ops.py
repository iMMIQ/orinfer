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


@T.macro
def _norm_quant_store(yq, sc, rounded, out, scales, s_val, row, width, step, n_steps, ev):
    if step >= 2:
        T.wait_flag("MTE3", "V", ev)
        T.wait_flag("MTE3", "S", ev)
    sc[0] = s_val
    T.tile.cast(yq, rounded, "CAST_RINT", width)
    T.set_flag("V", "MTE3", ev)
    T.set_flag("S", "MTE3", ev)
    T.wait_flag("V", "MTE3", ev)
    T.wait_flag("S", "MTE3", ev)
    T.copy(yq, out[row : row + 1, :])
    T.copy(sc[:1], scales[row : row + 1])
    if step + 2 < n_steps:
        T.set_flag("MTE3", "V", ev)
        T.set_flag("MTE3", "S", ev)


def norm_quant(rows, width, eps=1e-20):
    """Fused zero-centered RMSNorm and per-row INT8 quantization.

    Bit-exact with the separate norm -> quantize pair: the normalized FP32
    row rounds through BF16 exactly as the standalone kernels do before the
    activation scale is fitted.
    """

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "bfloat16"),
        weight: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            with T.Scope("V"):
                xb0 = T.alloc_ub((1, width), "bfloat16")
                xb1 = T.alloc_ub((1, width), "bfloat16")
                norm_a = T.alloc_ub((1, width), "float32")
                w = T.alloc_ub((1, width), "float32")
                squared = T.alloc_ub((1, width), "float32")
                variance = T.alloc_ub((1, 1), "float32")
                inverse = T.alloc_ub((1, 1), "float32")
                correction = T.alloc_ub((1, 1), "float32")
                y = T.alloc_ub((1, width), "bfloat16")
                a = T.alloc_ub((1, width), "float32")
                maximum = T.alloc_ub((1, 1), "float32")
                rounded = T.alloc_ub((1, width), "float16")
                yq0 = T.alloc_ub((1, width), "int8")
                yq1 = T.alloc_ub((1, width), "int8")
                sc0 = T.alloc_ub((8,), "float32")
                sc1 = T.alloc_ub((8,), "float32")
                aiv = cid * 2 + vid
                n_steps = T.ceildiv(T.max(0, rows - aiv), 40)
                if n_steps > 0:
                    T.copy(weight[:], w)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "V", 0)
                    T.copy(x[aiv, :], xb0)
                    T.set_flag("MTE2", "V", 1)
                    for step in T.serial(n_steps):
                        row = aiv + step * 40
                        if step + 1 < n_steps:
                            nxt = row + 40
                            if (step + 1) % 2 == 0:
                                T.wait_flag("V", "MTE2", 1)
                                T.copy(x[nxt, :], xb0)
                                T.set_flag("MTE2", "V", 1)
                            else:
                                if step >= 1:
                                    T.wait_flag("V", "MTE2", 2)
                                T.copy(x[nxt, :], xb1)
                                T.set_flag("MTE2", "V", 2)
                        if step % 2 == 0:
                            T.wait_flag("MTE2", "V", 1)
                            T.tile.cast(norm_a, xb0, "CAST_NONE", width)
                            if step + 2 < n_steps:
                                T.set_flag("V", "MTE2", 1)
                        else:
                            T.wait_flag("MTE2", "V", 2)
                            T.tile.cast(norm_a, xb1, "CAST_NONE", width)
                            if step + 2 < n_steps:
                                T.set_flag("V", "MTE2", 2)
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
                        T.tile.abs(squared, a)
                        T.pipe_barrier("V")
                        T.reduce_max(squared, maximum, dim=1)
                        T.set_flag("V", "S", 3)
                        T.wait_flag("V", "S", 3)
                        m_val = T.max(maximum[0, 0], T.float32(1e-12))
                        s0 = m_val / T.float32(127.0)
                        s0_hi = T.reinterpret(
                            "float32",
                            T.bitwise_and(T.reinterpret("uint32", s0), T.uint32(4294963200)),
                        )
                        s0_lo = s0 - s0_hi
                        s_rem = (m_val - s0_hi * T.float32(127.0)) - s0_lo * T.float32(127.0)
                        s_val = s0 + s_rem / T.float32(127.0)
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
                        T.tile.mul(squared, a, inv_lo)
                        T.tile.mul(a, a, inv_hi)
                        T.pipe_barrier("V")
                        T.tile.add(a, a, squared)
                        T.pipe_barrier("V")
                        T.tile.min(a, a, 127.0)
                        T.pipe_barrier("V")
                        T.tile.max(a, a, -127.0)
                        T.pipe_barrier("V")
                        T.tile.round(a, a, width)
                        T.pipe_barrier("V")
                        T.tile.cast(rounded, a, "CAST_RINT", width)
                        T.pipe_barrier("V")
                        if step % 2 == 0:
                            _norm_quant_store(
                                yq0, sc0, rounded, out, scales, s_val, row, width, step, n_steps, 4
                            )
                        else:
                            _norm_quant_store(
                                yq1, sc1, rounded, out, scales, s_val, row, width, step, n_steps, 5
                            )
                    T.pipe_barrier("ALL")

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES).with_attr(
        "orinfer.explicit_sync", True
    )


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


@T.macro
def _rotary_offsets(lane, half_index, floor_index, scratch, offsets, count, half_span):
    T.tile.createvecindex(lane, 0.0)
    T.tile.mul(half_index, lane, 0.5)
    T.tile.cast(floor_index, half_index, "CAST_FLOOR", count)
    T.tile.cast(half_index, floor_index, "CAST_NONE", count)
    T.tile.mul(scratch, half_index, 2.0)
    T.tile.sub(lane, lane, scratch)
    T.tile.mul(lane, lane, float(half_span))
    T.tile.add(lane, lane, half_index)
    T.tile.mul(lane, lane, 4.0)
    T.tile.cast(floor_index, lane, "CAST_RINT", count)
    T.reinterpretcast(offsets, floor_index, "uint32_t")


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
                    _rotary_offsets(lane, half_index, floor_index, a, offsets, rotary, half)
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
            _rotary_offsets(lane, half_index, floor_index, parity, offsets, count, heads * half)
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


@T.macro
def _swiglu_row(gb, ub, g, u, exp, y, width, limit):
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
                _swiglu_row(gb, ub, g, u, exp, y, width, limit)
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
                _swiglu_row(gb, ub, g, u, exp, y, width, limit)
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

    @T.prim_func
    def main(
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
                    _swiglu_row(gb, ub, g, u, exp, yb, width, limit)
                    quantize_bf16_row(yb, out, scales, row, width)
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
