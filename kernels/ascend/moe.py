"""Restore routed expert rows and combine them with the shared expert on A2."""

import math

import tilelang.language as T


def combine(rows, expert_rows, width, selected=6, output_dtype="bfloat16", tile=256):
    """Restore a packet; dynamic expert rows retain the producer row expression."""
    if isinstance(expert_rows, int) and expert_rows <= 0:
        raise ValueError("Expert row capacity must be positive")
    if tile not in (256, 512, 1024, 1280, 2560, 5120):
        raise ValueError("Unsupported expert combine column tile")
    block = math.gcd(width, tile)
    blocks = width // block
    stride = (selected + 7) // 8 * 8

    @T.prim_func
    def main(
        experts: T.Tensor((expert_rows, width), "bfloat16"),
        shared: T.Tensor((rows, width), "bfloat16"),
        row_map: T.Tensor((rows, stride), "int32"),
        weights: T.Tensor((rows, stride), "float32"),
        out: T.Tensor((rows, width), output_dtype),
        errors: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((block,), "bfloat16")
            sb = T.alloc_ub((block,), "bfloat16")
            x = T.alloc_ub((block,), "float32")
            total = T.alloc_ub((block,), "float32")
            s = T.alloc_ub((block,), "float32")
            ids = T.alloc_ub((stride,), "int32")
            w = T.alloc_ub((stride,), "float32")
            flag = T.alloc_ub((8,), "int32")
            y = T.alloc_ub((block,), output_dtype)
            aiv = cid * 2 + vid
            items = rows * blocks
            if aiv < items:
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    flat = aiv + step * 40
                    row = flat // blocks
                    column = (flat % blocks) * block
                    T.copy(shared[row, column : column + block], sb)
                    T.copy(row_map[row, :], ids)
                    T.copy(weights[row, :], w)
                    flag[0] = 0
                    flag[1] = 0
                    for route in T.serial(selected):
                        index = ids[route]
                        if index >= 0 and index < expert_rows:
                            T.copy(experts[index, column : column + block], xb)
                            T.tile.cast(x, xb, "CAST_NONE", block)
                            T.tile.mul(x, x, w[route])
                            if flag[1] == 0:
                                T.copy(x, total)
                                flag[1] = 1
                            else:
                                T.tile.add(total, total, x)
                        else:
                            if index < -1 or index >= expert_rows:
                                flag[0] = 1
                    if flag[1] == 0 and output_dtype == "bfloat16":
                        T.copy(sb, out[row, column : column + block])
                    else:
                        T.tile.cast(s, sb, "CAST_NONE", block)
                        if flag[1] == 0:
                            T.copy(s, total)
                        else:
                            T.tile.add(total, total, s)
                        if output_dtype == "float32":
                            T.copy(total, y)
                        else:
                            T.tile.cast(y, total, "CAST_RINT", block)
                        T.copy(y, out[row, column : column + block])
                    if column == 0:
                        T.copy(flag[:1], errors[row : row + 1])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def combine_a4(
    rows,
    expert_rows,
    width,
    experts,
    base=0,
    selected=6,
    output_dtype="bfloat16",
):
    """Fused down_proj W4A4 partial recombine and MoE weighted combine with shared output."""
    if isinstance(expert_rows, int) and expert_rows <= 0:
        raise ValueError("Expert row capacity must be positive")
    if width % 32 or output_dtype not in ("bfloat16", "float32"):
        raise ValueError("Unsupported fused A4 expert combine geometry")
    stride = (selected + 7) // 8 * 8

    @T.prim_func
    def main(
        raw: T.Tensor((expert_rows * 2, width), "float16"),
        assist: T.Tensor((experts, width), "float32"),
        token_scale: T.Tensor((expert_rows,), "float32"),
        shared: T.Tensor((rows, width), "bfloat16"),
        row_map: T.Tensor((rows, stride), "int32"),
        route_ids: T.Tensor((rows, stride), "int32"),
        weights: T.Tensor((rows, stride), "float32"),
        out: T.Tensor((rows, width), output_dtype),
        errors: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            ri0 = T.alloc_ub((width,), "float16")
            ri1 = T.alloc_ub((width,), "float16")
            hi = T.alloc_ub((width,), "float32")
            lo = T.alloc_ub((width,), "float32")
            xb = T.alloc_ub((width,), "bfloat16")
            sb = T.alloc_ub((width,), "bfloat16")
            total = T.alloc_ub((width,), "float32")
            ids = T.alloc_ub((stride,), "int32")
            eids = T.alloc_ub((stride,), "int32")
            w = T.alloc_ub((stride,), "float32")
            flag = T.alloc_ub((8,), "int32")
            aiv = cid * 2 + vid
            if aiv < rows:
                for step in T.serial(T.ceildiv(rows - aiv, 40)):
                    row = aiv + step * 40
                    T.copy(shared[row, :], sb)
                    T.copy(row_map[row, :], ids)
                    T.copy(route_ids[row, :], eids)
                    T.copy(weights[row, :], w)
                    flag[0] = 0
                    flag[1] = 0
                    for route in T.serial(selected):
                        index = ids[route]
                        if index >= 0 and index < expert_rows:
                            exp_local = eids[route] - base
                            T.copy(raw[index * 2, :], ri0)
                            T.copy(raw[index * 2 + 1, :], ri1)
                            T.tile.cast(hi, ri0, "CAST_NONE", width)
                            T.tile.cast(lo, ri1, "CAST_NONE", width)
                            T.tile.mul(hi, hi, 16.0)
                            T.tile.add(hi, hi, lo)
                            T.copy(assist[exp_local, :], lo)
                            T.tile.add(hi, hi, lo)
                            T.tile.mul(hi, hi, token_scale[index])
                            T.tile.cast(xb, hi, "CAST_RINT", width)
                            T.tile.cast(hi, xb, "CAST_NONE", width)
                            T.tile.mul(hi, hi, w[route])
                            if flag[1] == 0:
                                T.copy(hi, total)
                                flag[1] = 1
                            else:
                                T.tile.add(total, total, hi)
                        else:
                            if index < -1 or index >= expert_rows:
                                flag[0] = 1
                    if flag[1] == 0 and output_dtype == "bfloat16":
                        T.copy(sb, out[row, :])
                    else:
                        T.tile.cast(lo, sb, "CAST_NONE", width)
                        if flag[1] == 0:
                            T.copy(lo, total)
                        else:
                            T.tile.add(total, total, lo)
                        if output_dtype == "float32":
                            T.copy(total, out[row, :])
                        else:
                            T.tile.cast(xb, total, "CAST_RINT", width)
                            T.copy(xb, out[row, :])
                    T.copy(flag[:1], errors[row : row + 1])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def combine_a4_half(
    rows,
    expert_rows,
    width,
    experts,
    base=0,
    selected=6,
    ranks=8,
    half=0,
    output_dtype="bfloat16",
):
    """Split-half W4A4 MoE combine writing direct ReduceScatter half-slice ``half in (0, 1)``.

    Bit-exact with ``combine_a4`` per token, permuting rows into rank-major half
    slices ``[R0_h, R1_h, ..., R7_h]`` and zeroing tail rows ``>= rows`` so
    ``combine_a4_half(half=1)`` overlaps with ``ReduceScatter(half=0)``.
    """
    if isinstance(expert_rows, int) and expert_rows <= 0:
        raise ValueError("Expert row capacity must be positive")
    if width % 32 or output_dtype not in ("bfloat16", "float32") or half not in (0, 1) or ranks < 1:
        raise ValueError("Unsupported split-half A4 expert combine geometry")
    stride = (selected + 7) // 8 * 8
    per_rank = T.ceildiv(rows, ranks)
    h0 = per_rank // 2
    h1 = per_rank - h0
    h = h0 if half == 0 else h1
    out_rows = ranks * h

    @T.prim_func
    def main(
        raw: T.Tensor((expert_rows * 2, width), "float16"),
        assist: T.Tensor((experts, width), "float32"),
        token_scale: T.Tensor((expert_rows,), "float32"),
        shared: T.Tensor((rows, width), "bfloat16"),
        row_map: T.Tensor((rows, stride), "int32"),
        route_ids: T.Tensor((rows, stride), "int32"),
        weights: T.Tensor((rows, stride), "float32"),
        out: T.Tensor((out_rows, width), output_dtype),
        errors: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            ri0 = T.alloc_ub((width,), "float16")
            ri1 = T.alloc_ub((width,), "float16")
            hi = T.alloc_ub((width,), "float32")
            lo = T.alloc_ub((width,), "float32")
            xb = T.alloc_ub((width,), "bfloat16")
            sb = T.alloc_ub((width,), "bfloat16")
            zero_row = T.alloc_ub((width,), output_dtype)
            total = T.alloc_ub((width,), "float32")
            ids = T.alloc_ub((stride,), "int32")
            eids = T.alloc_ub((stride,), "int32")
            w = T.alloc_ub((stride,), "float32")
            flag = T.alloc_ub((8,), "int32")
            T.tile.fill(zero_row, 0.0)
            aiv = cid * 2 + vid
            if aiv < out_rows:
                for step in T.serial(T.ceildiv(out_rows - aiv, 40)):
                    dst = aiv + step * 40
                    r = dst // h
                    l = (dst % h) + (0 if half == 0 else h0)
                    row = r * per_rank + l
                    if row < rows:
                        T.copy(shared[row, :], sb)
                        T.copy(row_map[row, :], ids)
                        T.copy(route_ids[row, :], eids)
                        T.copy(weights[row, :], w)
                        flag[0] = 0
                        flag[1] = 0
                        for route in T.serial(selected):
                            index = ids[route]
                            if index >= 0 and index < expert_rows:
                                exp_local = eids[route] - base
                                T.copy(raw[index * 2, :], ri0)
                                T.copy(raw[index * 2 + 1, :], ri1)
                                T.tile.cast(hi, ri0, "CAST_NONE", width)
                                T.tile.cast(lo, ri1, "CAST_NONE", width)
                                T.tile.mul(hi, hi, 16.0)
                                T.tile.add(hi, hi, lo)
                                T.copy(assist[exp_local, :], lo)
                                T.tile.add(hi, hi, lo)
                                T.tile.mul(hi, hi, token_scale[index])
                                T.tile.cast(xb, hi, "CAST_RINT", width)
                                T.tile.cast(hi, xb, "CAST_NONE", width)
                                T.tile.mul(hi, hi, w[route])
                                if flag[1] == 0:
                                    T.copy(hi, total)
                                    flag[1] = 1
                                else:
                                    T.tile.add(total, total, hi)
                            else:
                                if index < -1 or index >= expert_rows:
                                    flag[0] = 1
                        if flag[1] == 0 and output_dtype == "bfloat16":
                            T.copy(sb, out[dst, :])
                        else:
                            T.tile.cast(lo, sb, "CAST_NONE", width)
                            if flag[1] == 0:
                                T.copy(lo, total)
                            else:
                                T.tile.add(total, total, lo)
                            if output_dtype == "float32":
                                T.copy(total, out[dst, :])
                            else:
                                T.tile.cast(xb, total, "CAST_RINT", width)
                                T.copy(xb, out[dst, :])
                        T.copy(flag[:1], errors[row : row + 1])
                    else:
                        T.copy(zero_row, out[dst, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main
