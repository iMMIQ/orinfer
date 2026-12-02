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
    blk = 32
    max_hits = blk * selected

    if width <= 5120 and output_dtype == "bfloat16" and selected <= 8:

        @T.prim_func
        def main_full_db(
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
                with T.Scope("V"):
                    ri0 = T.alloc_ub((2, width), "float16")
                    ri1 = T.alloc_ub((2, width), "float16")
                    as0 = T.alloc_ub((width,), "float32")
                    as1 = T.alloc_ub((width,), "float32")
                    hi = T.alloc_ub((width,), "float32")
                    lo = T.alloc_ub((width,), "float32")
                    xb = T.alloc_ub((width,), "bfloat16")
                    total = T.alloc_ub((width,), "float32")
                    sb0 = T.alloc_ub((width,), "bfloat16")
                    sb1 = T.alloc_ub((width,), "bfloat16")
                    out0 = T.alloc_ub((width,), output_dtype)
                    ids_blk = T.alloc_ub((blk, stride), "int32")
                    eids_blk = T.alloc_ub((blk, stride), "int32")
                    w_blk = T.alloc_ub((blk, stride), "float32")
                    err_blk = T.alloc_ub((blk,), "int32")
                    hit_cnt = T.alloc_ub((blk,), "int32")
                    hit_idx = T.alloc_ub((max_hits,), "int32")
                    hit_exp = T.alloc_ub((max_hits,), "int32")
                    hit_w = T.alloc_ub((max_hits,), "float32")
                    ts0 = T.alloc_ub((8,), "float32")
                    ts1 = T.alloc_ub((8,), "float32")
                    meta_s = T.alloc_ub((8,), "int32")
                    aiv = cid * 2 + vid
                    r_start = aiv * (rows // 40) + T.min(aiv, rows % 40)
                    r_cnt = (rows // 40) + T.if_then_else(aiv < (rows % 40), 1, 0)
                    n_chunks = T.ceildiv(r_cnt, blk)
                    for c_idx in T.serial(n_chunks):
                        c_off = c_idx * blk
                        c_len = T.min(blk, r_cnt - c_off)
                        c_row0 = r_start + c_off
                        T.copy(row_map[c_row0 : c_row0 + c_len, :], ids_blk[:c_len, :])
                        T.copy(route_ids[c_row0 : c_row0 + c_len, :], eids_blk[:c_len, :])
                        T.copy(weights[c_row0 : c_row0 + c_len, :], w_blk[:c_len, :])
                        T.copy(shared[c_row0, :], sb0)
                        T.set_flag("MTE2", "S", 0)
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "S", 0)
                        meta_s[0] = 0
                        for jj in T.serial(c_len):
                            err_blk[jj] = 0
                            hit_cnt[jj] = 0
                            for route in T.serial(selected):
                                idx = ids_blk[jj, route]
                                if idx >= 0 and idx < expert_rows:
                                    pos = meta_s[0]
                                    hit_idx[pos] = idx
                                    hit_exp[pos] = eids_blk[jj, route] - base
                                    hit_w[pos] = w_blk[jj, route]
                                    meta_s[0] = pos + 1
                                    hit_cnt[jj] = hit_cnt[jj] + 1
                                elif idx < -1 or idx >= expert_rows:
                                    err_blk[jj] = 1
                        n_tot = meta_s[0]
                        if n_tot > 0:
                            i0 = hit_idx[0]
                            e0 = hit_exp[0]
                            T.copy(raw[i0 * 2 : i0 * 2 + 2, :], ri0)
                            T.copy(assist[e0, :], as0)
                            T.copy(token_scale[i0 : i0 + 1], ts0[:1])
                            T.set_flag("MTE2", "V", 2)
                            T.set_flag("MTE2", "S", 2)
                        meta_s[1] = 0
                        for j in T.serial(c_len):
                            row = c_row0 + j
                            buf = j % 2
                            if j + 1 < c_len:
                                if j + 1 >= 2:
                                    if (j + 1) % 2 == 0:
                                        T.wait_flag("V", "MTE2", 0)
                                    else:
                                        T.wait_flag("V", "MTE2", 1)
                                if (j + 1) % 2 == 0:
                                    T.copy(shared[row + 1, :], sb0)
                                    T.set_flag("MTE2", "V", 0)
                                else:
                                    T.copy(shared[row + 1, :], sb1)
                                    T.set_flag("MTE2", "V", 1)
                            nh = hit_cnt[j]
                            for h_i in T.serial(nh):
                                k = meta_s[1]
                                hbuf = k % 2
                                if k + 1 < n_tot:
                                    nk = k + 1
                                    nbuf = nk % 2
                                    ni = hit_idx[nk]
                                    ne = hit_exp[nk]
                                    if k >= 1:
                                        if nbuf == 0:
                                            T.wait_flag("V", "MTE2", 2)
                                            T.wait_flag("S", "MTE2", 2)
                                        else:
                                            T.wait_flag("V", "MTE2", 3)
                                            T.wait_flag("S", "MTE2", 3)
                                    if nbuf == 0:
                                        T.copy(raw[ni * 2 : ni * 2 + 2, :], ri0)
                                        T.copy(assist[ne, :], as0)
                                        T.copy(token_scale[ni : ni + 1], ts0[:1])
                                        T.set_flag("MTE2", "V", 2)
                                        T.set_flag("MTE2", "S", 2)
                                    else:
                                        T.copy(raw[ni * 2 : ni * 2 + 2, :], ri1)
                                        T.copy(assist[ne, :], as1)
                                        T.copy(token_scale[ni : ni + 1], ts1[:1])
                                        T.set_flag("MTE2", "V", 3)
                                        T.set_flag("MTE2", "S", 3)
                                if hbuf == 0:
                                    T.wait_flag("MTE2", "V", 2)
                                    T.tile.cast(hi, ri0[0, :], "CAST_NONE", width)
                                    T.tile.cast(lo, ri0[1, :], "CAST_NONE", width)
                                    T.pipe_barrier("V")
                                    T.tile.mul(hi, hi, 16.0)
                                    T.pipe_barrier("V")
                                    T.tile.add(hi, hi, lo)
                                    T.pipe_barrier("V")
                                    T.tile.add(hi, hi, as0)
                                    T.wait_flag("MTE2", "S", 2)
                                    t_sc0 = ts0[0]
                                    T.pipe_barrier("V")
                                    T.tile.mul(hi, hi, t_sc0)
                                    if k + 2 < n_tot:
                                        T.set_flag("V", "MTE2", 2)
                                        T.set_flag("S", "MTE2", 2)
                                else:
                                    T.wait_flag("MTE2", "V", 3)
                                    T.tile.cast(hi, ri1[0, :], "CAST_NONE", width)
                                    T.tile.cast(lo, ri1[1, :], "CAST_NONE", width)
                                    T.pipe_barrier("V")
                                    T.tile.mul(hi, hi, 16.0)
                                    T.pipe_barrier("V")
                                    T.tile.add(hi, hi, lo)
                                    T.pipe_barrier("V")
                                    T.tile.add(hi, hi, as1)
                                    T.wait_flag("MTE2", "S", 3)
                                    t_sc1 = ts1[0]
                                    T.pipe_barrier("V")
                                    T.tile.mul(hi, hi, t_sc1)
                                    if k + 2 < n_tot:
                                        T.set_flag("V", "MTE2", 3)
                                        T.set_flag("S", "MTE2", 3)
                                w_r = hit_w[k]
                                T.pipe_barrier("V")
                                T.tile.cast(xb, hi, "CAST_RINT", width)
                                T.pipe_barrier("V")
                                T.tile.cast(hi, xb, "CAST_NONE", width)
                                T.pipe_barrier("V")
                                T.tile.mul(hi, hi, w_r)
                                T.pipe_barrier("V")
                                if h_i == 0:
                                    T.copy(hi, total)
                                else:
                                    T.tile.add(total, total, hi)
                                T.pipe_barrier("V")
                                meta_s[1] = k + 1
                            if buf == 0:
                                T.wait_flag("MTE2", "V", 0)
                            else:
                                T.wait_flag("MTE2", "V", 1)
                            if nh == 0:
                                if buf == 0:
                                    T.set_flag("V", "MTE3", 0)
                                    T.wait_flag("V", "MTE3", 0)
                                    T.copy(sb0, out[row, :])
                                    if j + 2 < c_len:
                                        T.set_flag("V", "MTE2", 0)
                                        T.set_flag("MTE3", "MTE2", 0)
                                        T.wait_flag("MTE3", "MTE2", 0)
                                else:
                                    T.set_flag("V", "MTE3", 1)
                                    T.wait_flag("V", "MTE3", 1)
                                    T.copy(sb1, out[row, :])
                                    if j + 2 < c_len:
                                        T.set_flag("V", "MTE2", 1)
                                        T.set_flag("MTE3", "MTE2", 1)
                                        T.wait_flag("MTE3", "MTE2", 1)
                            else:
                                if buf == 0:
                                    T.tile.cast(lo, sb0, "CAST_NONE", width)
                                else:
                                    T.tile.cast(lo, sb1, "CAST_NONE", width)
                                if j + 2 < c_len:
                                    if buf == 0:
                                        T.set_flag("V", "MTE2", 0)
                                    else:
                                        T.set_flag("V", "MTE2", 1)
                                T.pipe_barrier("V")
                                T.tile.add(total, total, lo)
                                T.pipe_barrier("V")
                                T.tile.cast(out0, total, "CAST_RINT", width)
                                T.set_flag("V", "MTE3", 0)
                                T.wait_flag("V", "MTE3", 0)
                                T.copy(out0, out[row, :])
                                T.set_flag("MTE3", "V", 0)
                                T.wait_flag("MTE3", "V", 0)
                        T.set_flag("S", "MTE3", 3)
                        T.wait_flag("S", "MTE3", 3)
                        T.copy(err_blk[:c_len], errors[c_row0 : c_row0 + c_len])
                        T.pipe_barrier("ALL")
                    T.pipe_barrier("ALL")

        return main_full_db.with_attr("orinfer.explicit_sync", True).with_attr(
            "orinfer.linear_allocation", True
        )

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
            with T.Scope("V"):
                ri = T.alloc_ub((2, width), "float16")
                hi = T.alloc_ub((width,), "float32")
                lo = T.alloc_ub((width,), "float32")
                assist_ub = T.alloc_ub((width,), "float32")
                xb = T.alloc_ub((width,), "bfloat16")
                out0 = T.alloc_ub((width,), output_dtype)
                out1 = T.alloc_ub((width,), output_dtype)
                sb0 = T.alloc_ub((width,), "bfloat16")
                sb1 = T.alloc_ub((width,), "bfloat16")
                total = T.alloc_ub((width,), "float32")
                ids_blk = T.alloc_ub((blk, stride), "int32")
                eids_blk = T.alloc_ub((blk, stride), "int32")
                w_blk = T.alloc_ub((blk, stride), "float32")
                err_blk = T.alloc_ub((blk,), "int32")
                ts_ub = T.alloc_ub((8,), "float32")
                has_any = T.alloc_ub((8,), "int32")
                aiv = cid * 2 + vid
                r_start = aiv * (rows // 40) + T.min(aiv, rows % 40)
                r_cnt = (rows // 40) + T.if_then_else(aiv < (rows % 40), 1, 0)
                n_chunks = T.ceildiv(r_cnt, blk)
                for c_idx in T.serial(n_chunks):
                    c_off = c_idx * blk
                    c_len = T.min(blk, r_cnt - c_off)
                    c_row0 = r_start + c_off
                    T.copy(row_map[c_row0 : c_row0 + c_len, :], ids_blk[:c_len, :])
                    T.copy(route_ids[c_row0 : c_row0 + c_len, :], eids_blk[:c_len, :])
                    T.copy(weights[c_row0 : c_row0 + c_len, :], w_blk[:c_len, :])
                    T.copy(shared[c_row0, :], sb0)
                    T.set_flag("MTE2", "S", 0)
                    T.set_flag("MTE2", "V", 0)
                    T.wait_flag("MTE2", "S", 0)
                    for j in T.serial(c_len):
                        row = c_row0 + j
                        buf = j % 2
                        if j + 1 < c_len:
                            if j + 1 >= 2:
                                if (j + 1) % 2 == 0:
                                    T.wait_flag("V", "MTE2", 0)
                                else:
                                    T.wait_flag("V", "MTE2", 1)
                            if (j + 1) % 2 == 0:
                                T.copy(shared[row + 1, :], sb0)
                                T.set_flag("MTE2", "V", 0)
                            else:
                                T.copy(shared[row + 1, :], sb1)
                                T.set_flag("MTE2", "V", 1)
                        err_blk[j] = 0
                        has_any[0] = 0
                        for route in T.serial(selected):
                            index = ids_blk[j, route]
                            if index >= 0 and index < expert_rows:
                                exp_local = eids_blk[j, route] - base
                                T.copy(raw[index * 2 : index * 2 + 2, :], ri)
                                T.copy(assist[exp_local, :], assist_ub)
                                T.copy(token_scale[index : index + 1], ts_ub[:1])
                                T.set_flag("MTE2", "V", 2)
                                T.set_flag("MTE2", "S", 2)
                                T.wait_flag("MTE2", "V", 2)
                                T.tile.cast(hi, ri[0, :], "CAST_NONE", width)
                                T.tile.cast(lo, ri[1, :], "CAST_NONE", width)
                                T.pipe_barrier("V")
                                T.tile.mul(hi, hi, 16.0)
                                T.pipe_barrier("V")
                                T.tile.add(hi, hi, lo)
                                T.pipe_barrier("V")
                                T.tile.add(hi, hi, assist_ub)
                                T.wait_flag("MTE2", "S", 2)
                                t_sc = ts_ub[0]
                                w_r = w_blk[j, route]
                                T.pipe_barrier("V")
                                T.tile.mul(hi, hi, t_sc)
                                T.pipe_barrier("V")
                                T.tile.cast(xb, hi, "CAST_RINT", width)
                                T.pipe_barrier("V")
                                T.tile.cast(hi, xb, "CAST_NONE", width)
                                T.pipe_barrier("V")
                                T.tile.mul(hi, hi, w_r)
                                T.pipe_barrier("V")
                                if has_any[0] == 0:
                                    T.copy(hi, total)
                                    has_any[0] = 1
                                else:
                                    T.tile.add(total, total, hi)
                                T.set_flag("V", "MTE2", 2)
                                T.wait_flag("V", "MTE2", 2)
                            else:
                                if index < -1 or index >= expert_rows:
                                    err_blk[j] = 1
                        if buf == 0:
                            T.wait_flag("MTE2", "V", 0)
                        else:
                            T.wait_flag("MTE2", "V", 1)
                        if j >= 2:
                            if buf == 0:
                                T.wait_flag("MTE3", "V", 0)
                            else:
                                T.wait_flag("MTE3", "V", 1)
                        if has_any[0] == 0 and output_dtype == "bfloat16":
                            if buf == 0:
                                T.copy(sb0, out0)
                            else:
                                T.copy(sb1, out1)
                        else:
                            if buf == 0:
                                T.tile.cast(lo, sb0, "CAST_NONE", width)
                            else:
                                T.tile.cast(lo, sb1, "CAST_NONE", width)
                            T.pipe_barrier("V")
                            if has_any[0] == 0:
                                T.copy(lo, total)
                            else:
                                T.tile.add(total, total, lo)
                            T.pipe_barrier("V")
                            if output_dtype == "float32":
                                if buf == 0:
                                    T.copy(total, out0)
                                else:
                                    T.copy(total, out1)
                            else:
                                if buf == 0:
                                    T.tile.cast(out0, total, "CAST_RINT", width)
                                else:
                                    T.tile.cast(out1, total, "CAST_RINT", width)
                        if j + 2 < c_len:
                            if buf == 0:
                                T.set_flag("V", "MTE2", 0)
                            else:
                                T.set_flag("V", "MTE2", 1)
                        if buf == 0:
                            T.set_flag("V", "MTE3", 0)
                            T.wait_flag("V", "MTE3", 0)
                            T.copy(out0, out[row, :])
                            if j + 2 < c_len:
                                T.set_flag("MTE3", "V", 0)
                        else:
                            T.set_flag("V", "MTE3", 1)
                            T.wait_flag("V", "MTE3", 1)
                            T.copy(out1, out[row, :])
                            if j + 2 < c_len:
                                T.set_flag("MTE3", "V", 1)
                    T.set_flag("S", "MTE3", 3)
                    T.wait_flag("S", "MTE3", 3)
                    T.copy(err_blk[:c_len], errors[c_row0 : c_row0 + c_len])
                    T.pipe_barrier("ALL")
                T.pipe_barrier("ALL")

    return main.with_attr("orinfer.explicit_sync", True).with_attr(
        "orinfer.linear_allocation", True
    )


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
