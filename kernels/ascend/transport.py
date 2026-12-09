"""Transport routed A8 rows without a contiguous activation unpack."""

import tilelang.language as T

from kernels.ascend.quantization import COMPONENT_SOURCES, row_quantizer


def routed_layout(width, routes, ranks):
    if width < 32 or width % 32 or routes < 8 or routes % 8 or ranks < 1:
        raise ValueError("Routed transport requires aligned activation and route widths")
    words = width // 4
    pitch = ((words + 2 * routes + 1 + 7) // 8) * 8
    return words, pitch


def quantize_routed(rows, width, routes=8, ranks=8):
    words, pitch = routed_layout(width, routes, ranks)
    count = T.ceildiv(rows, ranks)
    quantize_row = row_quantizer(width)

    @T.prim_func
    def main(
        x: T.Tensor((count, width), "bfloat16"),
        indices: T.Tensor((count, routes), "int32"),
        weights: T.Tensor((count, routes), "float32"),
        out: T.Tensor((count, pitch), "int32"),
    ):
        with T.Kernel(T.ceildiv(count, 2), is_npu=True) as (cid, vid):
            packed = T.alloc_ub((pitch,), "int32")
            xb = T.alloc_ub((1, width), "bfloat16")
            y = T.alloc_ub((1, width), "int8")
            scale = T.alloc_ub((1, 1), "float32")
            half_scale = T.alloc_ub((1, 1), "float16")
            wb = T.alloc_ub((routes,), "float32")
            wi = T.alloc_ub((routes,), "int32")
            T.reinterpretcast(y, packed, "int8_t")
            T.reinterpretcast(wi, wb, "int32_t")
            row = cid * 2 + vid
            if row < count:
                T.tile.fill(packed, 0)
                T.pipe_barrier("ALL")
                T.copy(x[row : row + 1, :], xb)
                quantize_row(xb, y, scale, half_scale)
                T.pipe_barrier("ALL")
                T.copy(indices[row, :], packed[words : words + routes])
                T.copy(weights[row, :], wb)
                T.pipe_barrier("ALL")
                T.copy(wi, packed[words + routes : words + 2 * routes])
                packed[words + 2 * routes] = T.reinterpret("int32", scale[0, 0])
                T.pipe_barrier("ALL")
                T.copy(packed, out[row, :])
                T.pipe_barrier("ALL")

    return main.with_attr("orinfer.component_sources", COMPONENT_SOURCES)


def pack_routed_quantized(rows, width, routes=8, ranks=8):
    """Pack already-quantized local A8 rows, scales, and route metadata for one AllGather."""
    words, pitch = routed_layout(width, routes, ranks)
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        x: T.Tensor((count, width), "int8"),
        scales: T.Tensor((count,), "float32"),
        indices: T.Tensor((count, routes), "int32"),
        weights: T.Tensor((count, routes), "float32"),
        out: T.Tensor((count, pitch), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            packed = T.alloc_ub((pitch,), "int32")
            xb = T.alloc_ub((width,), "int8")
            wb = T.alloc_ub((routes,), "float32")
            wi = T.alloc_ub((routes,), "int32")
            sb = T.alloc_ub((8,), "float32")
            si = T.alloc_ub((8,), "int32")
            T.reinterpretcast(xb, packed, "int8_t")
            T.reinterpretcast(wi, wb, "int32_t")
            T.reinterpretcast(si, sb, "int32_t")
            aiv = cid * 2 + vid
            if aiv < count:
                T.tile.fill(packed, 0)
                T.pipe_barrier("ALL")
                for step in T.serial(T.ceildiv(count - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(x[row, :], xb)
                    T.copy(indices[row, :], packed[words : words + routes])
                    T.copy(weights[row, :], wb)
                    T.copy(scales[row : row + 1], sb[:1])
                    T.pipe_barrier("ALL")
                    T.copy(wi, packed[words + routes : words + 2 * routes])
                    packed[words + 2 * routes] = si[0]
                    T.pipe_barrier("ALL")
                    T.copy(packed, out[row, :])
                    T.pipe_barrier("ALL")

    return main


def unpack_routed_metadata(rows, width, routes=8, ranks=8):
    words, pitch = routed_layout(width, routes, ranks)
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        source: T.Tensor((ranks * count, pitch), "int32"),
        scales: T.Tensor((rows,), "float32"),
        indices: T.Tensor((rows, routes), "int32"),
        weights: T.Tensor((rows, routes), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            ib = T.alloc_ub((routes,), "int32")
            wb = T.alloc_ub((routes,), "float32")
            wi = T.alloc_ub((routes,), "int32")
            sb = T.alloc_ub((8,), "float32")
            si = T.alloc_ub((8,), "int32")
            T.reinterpretcast(wb, wi, "float")
            T.reinterpretcast(sb, si, "float")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(source[row, words : words + routes], ib)
                    T.copy(source[row, words + routes : words + 2 * routes], wi)
                    T.copy(source[row, words + 2 * routes : words + 2 * routes + 1], si[:1])
                    T.pipe_barrier("ALL")
                    T.copy(ib, indices[row, :])
                    T.copy(wb, weights[row, :])
                    T.copy(sb[:1], scales[row : row + 1])
                    T.pipe_barrier("ALL")

    return main


def attn_shared_layout(kv_width=512, q_width=1280, ranks=8):
    if kv_width < 32 or kv_width % 32 or q_width < 32 or q_width % 32 or ranks < 1:
        raise ValueError("Attention shared transport requires aligned KV and Q widths")
    kv_words = kv_width // 2
    q_words = q_width // 4
    pitch = ((kv_words + q_words + 1 + 7) // 8) * 8
    return kv_words, q_words, pitch


def pack_attn_shared(rows, kv_width=512, q_width=1280, ranks=8):
    """Pack local kv.rope (bf16), q.norm.quant (i8), and q.scale (f32) into one AllGather."""
    kv_words, q_words, pitch = attn_shared_layout(kv_width, q_width, ranks)
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        kv: T.Tensor((count, kv_width), "bfloat16"),
        q: T.Tensor((count, q_width), "int8"),
        scales: T.Tensor((count,), "float32"),
        out: T.Tensor((count, pitch), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            packed = T.alloc_ub((pitch,), "int32")
            kvi = T.alloc_ub((kv_words,), "int32")
            kvb = T.alloc_ub((kv_width,), "bfloat16")
            qi = T.alloc_ub((q_words,), "int32")
            qb = T.alloc_ub((q_width,), "int8")
            sb = T.alloc_ub((8,), "float32")
            si = T.alloc_ub((8,), "int32")
            T.reinterpretcast(kvb, kvi, "bfloat16_t")
            T.reinterpretcast(qb, qi, "int8_t")
            T.reinterpretcast(si, sb, "int32_t")
            aiv = cid * 2 + vid
            if aiv < count:
                T.tile.fill(packed, 0)
                T.pipe_barrier("ALL")
                for step in T.serial(T.ceildiv(count - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(kv[row, :], kvb)
                    T.copy(q[row, :], qb)
                    T.copy(scales[row : row + 1], sb[:1])
                    T.pipe_barrier("ALL")
                    T.copy(kvi, packed[:kv_words])
                    T.copy(qi, packed[kv_words : kv_words + q_words])
                    packed[kv_words + q_words] = si[0]
                    T.pipe_barrier("ALL")
                    T.copy(packed, out[row, :])
                    T.pipe_barrier("ALL")

    return main


def unpack_attn_shared(rows, kv_width=512, q_width=1280, ranks=8):
    """Unpack gathered kv.rope (bf16), q.norm.quant (i8), and q.scale (f32)."""
    kv_words, q_words, pitch = attn_shared_layout(kv_width, q_width, ranks)
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        source: T.Tensor((ranks * count, pitch), "int32"),
        kv: T.Tensor((rows, kv_width), "bfloat16"),
        q: T.Tensor((rows, q_width), "int8"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            packed = T.alloc_ub((pitch,), "int32")
            kvi = T.alloc_ub((kv_words,), "int32")
            kvb = T.alloc_ub((kv_width,), "bfloat16")
            qi = T.alloc_ub((q_words,), "int32")
            qb = T.alloc_ub((q_width,), "int8")
            sb = T.alloc_ub((8,), "float32")
            si = T.alloc_ub((8,), "int32")
            T.reinterpretcast(kvb, kvi, "bfloat16_t")
            T.reinterpretcast(qb, qi, "int8_t")
            T.reinterpretcast(sb, si, "float")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(source[row, :], packed)
                    T.pipe_barrier("ALL")
                    T.copy(packed[:kv_words], kvi)
                    T.copy(packed[kv_words : kv_words + q_words], qi)
                    si[0] = packed[kv_words + q_words]
                    T.pipe_barrier("ALL")
                    T.copy(kvb, kv[row, :])
                    T.copy(qb, q[row, :])
                    T.copy(sb[:1], scales[row : row + 1])
                    T.pipe_barrier("ALL")

    return main


def pack_pair_fp32(rows, width=512, ranks=8):
    """Pack two local FP32 row tensors into one buffer for a single AllGather."""
    if width < 16 or width % 16 or ranks < 1:
        raise ValueError("Paired FP32 transport requires aligned width")
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        first: T.Tensor((count, width), "float32"),
        second: T.Tensor((count, width), "float32"),
        out: T.Tensor((count, width * 2), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            a = T.alloc_ub((width,), "float32")
            b = T.alloc_ub((width,), "float32")
            aiv = cid * 2 + vid
            if aiv < count:
                for step in T.serial(T.ceildiv(count - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(first[row, :], a)
                    T.copy(second[row, :], b)
                    T.pipe_barrier("ALL")
                    T.copy(a, out[row, :width])
                    T.copy(b, out[row, width:])
                    T.pipe_barrier("ALL")

    return main


def unpack_pair_fp32(rows, width=512, ranks=8):
    """Unpack two gathered FP32 row tensors from one combined buffer."""
    if width < 16 or width % 16 or ranks < 1:
        raise ValueError("Paired FP32 transport requires aligned width")
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        source: T.Tensor((ranks * count, width * 2), "float32"),
        first: T.Tensor((rows, width), "float32"),
        second: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            a = T.alloc_ub((width,), "float32")
            b = T.alloc_ub((width,), "float32")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(source[row, :width], a)
                    T.copy(source[row, width:], b)
                    T.pipe_barrier("ALL")
                    T.copy(a, first[row, :])
                    T.copy(b, second[row, :])
                    T.pipe_barrier("ALL")

    return main


def pack_pair_bf16(rows, width=512, ranks=8):
    """Pack two local BF16 row tensors into one buffer for a single AllGather."""
    if width < 32 or width % 32 or ranks < 1:
        raise ValueError("Paired BF16 transport requires aligned width")
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        first: T.Tensor((count, width), "bfloat16"),
        second: T.Tensor((count, width), "bfloat16"),
        out: T.Tensor((count, width * 2), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            a = T.alloc_ub((width,), "bfloat16")
            b = T.alloc_ub((width,), "bfloat16")
            aiv = cid * 2 + vid
            if aiv < count:
                for step in T.serial(T.ceildiv(count - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(first[row, :], a)
                    T.copy(second[row, :], b)
                    T.pipe_barrier("ALL")
                    T.copy(a, out[row, :width])
                    T.copy(b, out[row, width:])
                    T.pipe_barrier("ALL")

    return main


def unpack_pair_bf16(rows, width=512, ranks=8):
    """Unpack two gathered BF16 row tensors from one combined buffer."""
    if width < 32 or width % 32 or ranks < 1:
        raise ValueError("Paired BF16 transport requires aligned width")
    count = T.ceildiv(rows, ranks)

    @T.prim_func
    def main(
        source: T.Tensor((ranks * count, width * 2), "bfloat16"),
        first: T.Tensor((rows, width), "bfloat16"),
        second: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            a = T.alloc_ub((width,), "bfloat16")
            b = T.alloc_ub((width,), "bfloat16")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(source[row, :width], a)
                    T.copy(source[row, width:], b)
                    T.pipe_barrier("ALL")
                    T.copy(a, first[row, :])
                    T.copy(b, second[row, :])
                    T.pipe_barrier("ALL")

    return main


def pack_router_pair(rows, routes=8, ranks=8):
    """Pack local router indices (i32) and weights (f32) into one AllGather buffer."""
    if routes < 8 or routes % 8 or ranks < 1:
        raise ValueError("Router pair transport requires aligned route width")
    count = T.ceildiv(rows, ranks)
    width2 = routes * 2
    tile = 16

    @T.prim_func
    def main(
        indices: T.Tensor((count, routes), "int32"),
        weights: T.Tensor((count, routes), "float32"),
        out: T.Tensor((count, width2), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            ib = T.alloc_ub((tile, routes), "int32")
            wb = T.alloc_ub((tile, routes), "float32")
            wi = T.alloc_ub((tile, routes), "int32")
            packed = T.alloc_ub((tile, width2), "int32")
            T.reinterpretcast(wi, wb, "int32_t")
            aiv = cid * 2 + vid
            chunks = T.ceildiv(count, tile)
            if aiv < chunks:
                for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                    ch = aiv + step * 40
                    base = ch * tile
                    valid = T.min(tile, count - base)
                    T.copy(indices[base : base + valid, :], ib[:valid, :])
                    T.copy(weights[base : base + valid, :], wb[:valid, :])
                    T.pipe_barrier("ALL")
                    T.copy(ib, packed[:, :routes])
                    T.copy(wi, packed[:, routes:])
                    T.pipe_barrier("ALL")
                    T.copy(packed[:valid, :], out[base : base + valid, :])
                    T.pipe_barrier("ALL")

    return main


def unpack_router_pair(rows, routes=8, ranks=8):
    """Unpack gathered router indices (i32) and weights (f32) from one combined buffer."""
    from kernels.ascend.kv_int8 import _contiguous_view

    if routes < 8 or routes % 8 or ranks < 1:
        raise ValueError("Router pair transport requires aligned route width")
    count = T.ceildiv(rows, ranks)
    width2 = routes * 2
    tile = 160
    n_out = tile * routes

    @T.prim_func
    def main(
        source: T.Tensor((ranks * count, width2), "int32"),
        indices: T.Tensor((rows, routes), "int32"),
        weights: T.Tensor((rows, routes), "float32"),
    ):
        flat_src = _contiguous_view(source, (ranks * count * width2,))
        flat_idx = _contiguous_view(indices, (rows * routes,))
        flat_wt = _contiguous_view(weights, (rows * routes,))
        with T.Kernel(20, is_npu=True) as (cid, vid):
            T.reads(source[0 : ranks * count, 0:width2])
            T.writes(indices[0:rows, 0:routes], weights[0:rows, 0:routes])
            with T.Scope("V"):
                packed = T.alloc_ub((tile * width2,), "int32")
                ib = T.alloc_ub((n_out,), "int32")
                wi = T.alloc_ub((n_out,), "int32")
                wb = T.alloc_ub((n_out,), "float32")
                idx_i = T.alloc_ub((n_out,), "uint32")
                idx_w = T.alloc_ub((n_out,), "uint32")
                lane_f = T.alloc_ub((n_out,), "float32")
                r_f = T.alloc_ub((n_out,), "float32")
                r_i = T.alloc_ub((n_out,), "int32")
                off_f = T.alloc_ub((n_out,), "float32")
                off_i = T.alloc_ub((n_out,), "int32")
                T.reinterpretcast(wb, wi, "float")
                T.tile.createvecindex(lane_f, 0.0)
                T.pipe_barrier("V")
                T.tile.mul(r_f, lane_f, 1.0 / float(routes))
                T.pipe_barrier("V")
                T.tile.cast(r_i, r_f, "CAST_FLOOR", n_out)
                T.pipe_barrier("V")
                T.tile.cast(r_f, r_i, "CAST_NONE", n_out)
                T.pipe_barrier("V")
                T.tile.mul(r_f, r_f, float(routes))
                T.pipe_barrier("V")
                T.tile.add(off_f, lane_f, r_f)
                T.pipe_barrier("V")
                T.tile.mul(off_f, off_f, 4.0)
                T.pipe_barrier("V")
                T.tile.cast(off_i, off_f, "CAST_RINT", n_out)
                T.pipe_barrier("V")
                T.reinterpretcast(idx_i, off_i, "uint32_t")
                T.tile.add(off_f, off_f, float(routes * 4))
                T.pipe_barrier("V")
                T.tile.cast(r_i, off_f, "CAST_RINT", n_out)
                T.pipe_barrier("V")
                T.reinterpretcast(idx_w, r_i, "uint32_t")
                aiv = cid * 2 + vid
                chunks = T.ceildiv(rows, tile)
                if aiv < chunks:
                    for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                        ch = aiv + step * 40
                        base = ch * tile
                        valid = T.min(tile, rows - base)
                        T.copy(
                            flat_src[base * width2 : (base + valid) * width2],
                            packed[: valid * width2],
                        )
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.gather(ib, packed, idx_i, 0)
                        T.tile.gather(wi, packed, idx_w, 0)
                        T.set_flag("V", "MTE3", 0)
                        T.wait_flag("V", "MTE3", 0)
                        T.copy(
                            ib[: valid * routes],
                            flat_idx[base * routes : (base + valid) * routes],
                        )
                        T.copy(
                            wb[: valid * routes],
                            flat_wt[base * routes : (base + valid) * routes],
                        )
                        T.set_flag("MTE3", "MTE2", 0)
                        T.wait_flag("MTE3", "MTE2", 0)
                    T.pipe_barrier("ALL")

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.linear_allocation", True
    )


def unpack_packed_scale(rows, width, stride=0):
    """Extract per-row FP32 scales embedded at byte offset ``width`` in a packed int32/int8 table."""
    actual_stride = stride or (width + 32)
    if width % 32 or actual_stride < width + 32 or actual_stride % 32:
        raise ValueError("Packed scale unpack requires 32-byte aligned width and stride")
    words = actual_stride // 4
    scale_word = width // 4
    tile = 16

    @T.prim_func
    def main(
        source: T.Tensor((rows, words), "int32"),
        scales: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            si = T.alloc_ub((8,), "int32")
            sf = T.alloc_ub((8,), "float32")
            out_tile = T.alloc_ub((tile,), "float32")
            T.reinterpretcast(sf, si, "float")
            aiv = cid * 2 + vid
            chunks = T.ceildiv(rows, tile)
            if aiv < chunks:
                for step in T.serial(T.ceildiv(chunks - aiv, 40)):
                    ch = aiv + step * 40
                    base = ch * tile
                    valid = T.min(tile, rows - base)
                    for r in T.serial(valid):
                        T.copy(source[base + r, scale_word : scale_word + 8], si)
                        T.pipe_barrier("ALL")
                        out_tile[r] = sf[0]
                    T.pipe_barrier("ALL")
                    T.copy(out_tile[:valid], scales[base : base + valid])
                    T.pipe_barrier("ALL")

    return main
