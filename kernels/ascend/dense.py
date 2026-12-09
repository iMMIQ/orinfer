"""A2 NT integer/BF16 projections with a common Cube/Vector epilogue contract."""

import math

import tilelang.language as T


def projection(
    rows,
    output,
    reduction,
    integer=False,
    block_k=128,
    tile_n=64,
    tile_m=16,
    pipeline_stages=0,
    unit_scale=False,
    activation_stride=0,
    mma_pipe=False,
):
    if integer and unit_scale:
        raise ValueError("Direct BF16 output requires a BF16 projection with unit scales")
    if mma_pipe and (not integer and not unit_scale):
        raise ValueError("Pipelined Cube MMA requires a BF16 unit-scale or INT8 projection")
    alignment = 32 if integer else 128
    stride = activation_stride or reduction
    if stride < reduction or stride % alignment:
        raise ValueError("A2 projection activation stride must cover aligned K")
    if (isinstance(rows, int) and rows < 1) or output % 32 or reduction % alignment:
        raise ValueError("A2 projection requires positive rows and aligned N/K")
    if tile_n not in (32, 64, 96, 128, 192, 256):
        raise ValueError("A2 projection N tile must be 32, 64, 96, 128, 192 or 256")
    if tile_m not in (16, 32, 64, 128, 256) or (tile_m == 256 and not integer and not mma_pipe):
        raise ValueError("A2 projection M tile must fit the INT8/BF16 L0A slot")
    block_m, block_n = tile_m, math.gcd(output, tile_n)
    vector_m = block_m // 2
    elem_bytes = 1 if integer else 2
    kl0_align = 32 if integer else 16
    max_kl0 = 32768 // (max(block_m, block_n) * elem_bytes)
    # Pick largest L0 K split dividing block_k and aligned to hardware K0 (32 for i8, 16 for bf16).
    auto_int8_pipe = False
    auto_bf16_pipe = False
    bk_l1 = block_k
    if (
        integer
        and not unit_scale
        and not mma_pipe
        and block_n % 32 == 0
        and 2 * block_k * (block_m + block_n) <= 524032
    ):
        cand = [
            k
            for k in range(min(block_k, max_kl0, 128), kl0_align - 1, -kl0_align)
            if block_k % k == 0
        ]
        if cand:
            auto_int8_pipe = True
            kl0 = cand[0]
        else:
            kl0 = 128
    elif (not integer) and unit_scale and not mma_pipe and block_n % 32 == 0:
        while bk_l1 >= 128 and 2 * bk_l1 * (block_m + block_n) * 2 > 524032:
            bk_l1 //= 2
        if (
            bk_l1 >= 128
            and reduction % bk_l1 == 0
            and 2 * bk_l1 * (block_m + block_n) * 2 <= 524032
        ):
            cand = [
                k
                for k in range(min(bk_l1, max_kl0), max(32, kl0_align) - 1, -kl0_align)
                if bk_l1 % k == 0
            ]
            if cand:
                auto_bf16_pipe = True
                kl0 = cand[0]
            else:
                bk_l1 = block_k
                kl0 = 128
        else:
            bk_l1 = block_k
            kl0 = 128
    elif mma_pipe:
        cand = [
            k
            for k in range(min(block_k, max_kl0), max(32, kl0_align) - 1, -kl0_align)
            if block_k % k == 0
        ]
        kl0 = cand[0] if cand else 0
    else:
        kl0 = 128
    use_pipe = mma_pipe or auto_int8_pipe or auto_bf16_pipe
    if mma_pipe and (kl0 < 32 or kl0 % kl0_align != 0 or block_k % kl0 != 0):
        raise ValueError("Pipelined Cube MMA requires an aligned L0 K split dividing block_k")
    if block_n * kl0 * elem_bytes > 32768:
        raise ValueError("A2 projection B tile exceeds the L0B ping-pong slot")
    if block_m * kl0 * elem_bytes > 32768 or block_m * block_n * 4 > 131072:
        raise ValueError("A2 projection tile exceeds its L0A/L0C allocation")
    legal_k = 0 < block_k <= 512 and block_k % alignment == 0
    if not legal_k or reduction % block_k:
        raise ValueError("A2 projection K tile must be aligned, divide K and be <=512")
    if pipeline_stages not in (0, 2, 3) or (
        pipeline_stages and reduction // block_k < pipeline_stages
    ):
        raise ValueError("Projection pipeline requires enough K iterations for its stages")
    l1_stages = 2 if use_pipe else max(1, pipeline_stages)
    if l1_stages * bk_l1 * (block_m + block_n) * elem_bytes > 524032:
        raise ValueError("Projection pipeline exceeds the A2 L1 allocation")
    m_blocks = (rows + block_m - 1) // block_m
    n_blocks = output // block_n
    total_blocks = m_blocks * n_blocks
    input_dtype = "int8" if integer else "bfloat16"
    accum_dtype = "int32" if integer else "float32"
    swizzle_m = (unit_scale and (pipeline_stages == 0 or use_pipe)) or (integer and use_pipe)

    if use_pipe and integer:
        from tilelang import tvm

        k_steps = reduction // block_k

        def _mma_i8(a_buf, b_buf, c_buf, k_idx):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mma_pipe<int8_t, int32_t, {block_m}, {block_n}, {block_k}, {kl0}, {k_steps}>",
                a_buf.access_ptr("r"),
                b_buf.access_ptr("r"),
                c_buf.access_ptr("rw"),
                k_idx,
                0,
            )

        def _scale_rows_i8(sa_buf, sw_buf, acc_buf):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_i8_scale_rows<{vector_m}, {block_n}>",
                sa_buf.access_ptr("r"),
                sw_buf.access_ptr("r"),
                acc_buf.access_ptr("rw"),
                False,
                0,
            )

        use_custom_mma = block_n >= 64 and block_m * block_n >= 1536
        sw_g = 4
        full_blocks = (m_blocks // sw_g) * sw_g * n_blocks

        def _swizzle(blk):
            rem = blk % (sw_g * n_blocks)
            bm_sw = (blk // (sw_g * n_blocks)) * sw_g + (rem % sw_g)
            bn_sw = rem // sw_g
            tail = blk - full_blocks
            bm_tl = (m_blocks // sw_g) * sw_g + (tail // n_blocks)
            bn_tl = tail % n_blocks
            bm = T.if_then_else(blk < full_blocks, bm_sw, bm_tl)
            bn = T.if_then_else(blk < full_blocks, bn_sw, bn_tl)
            return bm, bn

        if k_steps == 1:

            @T.prim_func
            def main_i8_mma_pipe_k1(
                activation: T.Tensor((rows, stride), input_dtype),
                weight: T.Tensor((output, reduction), input_dtype),
                token_scale: T.Tensor((rows,), "float32"),
                channel_scale: T.Tensor((output,), "float32"),
                out: T.Tensor((rows, output), "bfloat16"),
                workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
            ):
                with T.Kernel(20, is_npu=True) as (cid, vid):
                    iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
                    with T.Scope("C"):
                        a0 = T.alloc_L1((block_m, block_k), input_dtype)
                        w0 = T.alloc_L1((block_n, block_k), input_dtype)
                        a1 = T.alloc_L1((block_m, block_k), input_dtype)
                        w1 = T.alloc_L1((block_n, block_k), input_dtype)
                        c = T.alloc_L0C((block_m, block_n), accum_dtype)
                        if iters > 0:
                            bm0, bn0 = _swizzle(cid)
                            vr0 = T.min(block_m, rows - bm0 * block_m)
                            T.copy(activation[bm0 * block_m : bm0 * block_m + vr0, 0:block_k], a0)
                            T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:block_k], w0)
                            T.set_flag("MTE2", "MTE1", 2)
                        for step in T.serial(iters):
                            blk = cid + step * 20
                            bm, bn = _swizzle(blk)
                            slot = cid * 2 + (step % 2)
                            slot_bm = slot // n_blocks
                            slot_bn = slot % n_blocks
                            if step + 1 < iters:
                                nbm, nbn = _swizzle(blk + 20)
                                nvr = T.min(block_m, rows - nbm * block_m)
                                if (step + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        activation[nbm * block_m : nbm * block_m + nvr, 0:block_k],
                                        a0,
                                    )
                                    T.copy(
                                        weight[nbn * block_n : (nbn + 1) * block_n, 0:block_k], w0
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if step >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        activation[nbm * block_m : nbm * block_m + nvr, 0:block_k],
                                        a1,
                                    )
                                    T.copy(
                                        weight[nbn * block_n : (nbn + 1) * block_n, 0:block_k], w1
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if step >= 1:
                                T.wait_flag("FIX", "M", 4)
                            if step % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 2)
                                if use_custom_mma:
                                    T.evaluate(_mma_i8(a0, w0, c, 0))
                                else:
                                    T.gemm_v0(a0, w0, c, transpose_B=True, init=True)
                                if step + 2 < iters:
                                    T.set_flag("MTE1", "MTE2", 2)
                            else:
                                T.wait_flag("MTE2", "MTE1", 3)
                                if use_custom_mma:
                                    T.evaluate(_mma_i8(a1, w1, c, 0))
                                else:
                                    T.gemm_v0(a1, w1, c, transpose_B=True, init=True)
                                if step + 2 < iters:
                                    T.set_flag("MTE1", "MTE2", 3)
                            if step >= 2:
                                if step % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            T.set_flag("M", "FIX", 4)
                            T.wait_flag("M", "FIX", 4)
                            if total_blocks >= 40:
                                T.copy(
                                    c,
                                    workspace[
                                        slot_bm * block_m : (slot_bm + 1) * block_m,
                                        slot_bn * block_n : (slot_bn + 1) * block_n,
                                    ],
                                )
                            else:
                                T.copy(
                                    c,
                                    workspace[
                                        bm * block_m : (bm + 1) * block_m,
                                        bn * block_n : (bn + 1) * block_n,
                                    ],
                                )
                            if step + 1 < iters:
                                T.set_flag("FIX", "M", 4)
                            if step % 2 == 0:
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.set_cross_flag("FIX", 2)
                        if iters >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif iters == 1:
                            T.wait_cross_flag(1)
                        T.pipe_barrier("ALL")
                    with T.Scope("V"):
                        raw = T.alloc_ub((vector_m, block_n), accum_dtype)
                        accumulator = T.alloc_ub((vector_m, block_n), "float32")
                        sa = T.alloc_ub((vector_m, 1), "float32")
                        sw = T.alloc_ub((1, block_n), "float32")
                        y = T.alloc_ub((vector_m, block_n), "bfloat16")
                        for step in T.serial(iters):
                            blk = cid + step * 20
                            bm, bn = _swizzle(blk)
                            slot = cid * 2 + (step % 2)
                            slot_bm = slot // n_blocks
                            slot_bn = slot % n_blocks
                            start = bm * block_m + vid * vector_m
                            slot_start = slot_bm * block_m + vid * vector_m
                            if step % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            if start < rows:
                                valid = T.min(vector_m, rows - start)
                                if valid < vector_m:
                                    T.tile.fill(sa, 0.0)
                                    T.set_flag("V", "MTE2", 1)
                                    T.wait_flag("V", "MTE2", 1)
                                if total_blocks >= 40:
                                    T.copy(
                                        workspace[
                                            slot_start : slot_start + vector_m,
                                            slot_bn * block_n : (slot_bn + 1) * block_n,
                                        ],
                                        raw,
                                    )
                                else:
                                    T.copy(
                                        workspace[
                                            start : start + vector_m,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                        raw,
                                    )
                                T.copy(token_scale[start : start + valid], sa[:valid, :])
                                T.copy(channel_scale[bn * block_n : (bn + 1) * block_n], sw)
                                T.set_flag("MTE2", "V", 1)
                                T.set_flag("MTE2", "S", 1)
                                T.wait_flag("MTE2", "V", 1)
                                T.wait_flag("MTE2", "S", 1)
                                T.tile.cast(accumulator, raw, "CAST_RINT", vector_m * block_n)
                                T.pipe_barrier("V")
                                T.evaluate(_scale_rows_i8(sa, sw, accumulator))
                                T.tile.cast(y, accumulator, "CAST_RINT", vector_m * block_n)
                                T.set_flag("V", "MTE3", 1)
                                T.wait_flag("V", "MTE3", 1)
                                T.copy(
                                    y[:valid, :],
                                    out[start : start + valid, bn * block_n : (bn + 1) * block_n],
                                )
                                T.set_flag("MTE3", "V", 1)
                                T.wait_flag("MTE3", "V", 1)
                            if step % 2 == 0:
                                T.set_cross_flag("MTE3", 1)
                            else:
                                T.set_cross_flag("MTE3", 3)
                        T.pipe_barrier("ALL")

            return (
                main_i8_mma_pipe_k1.with_attr("orinfer.coupled_resources", True)
                .with_attr("orinfer.explicit_cross_sync", True)
                .with_attr("orinfer.explicit_sync", True)
                .with_attr("orinfer.linear_allocation", True)
                .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
            )

        # Flattened cross-step L1 prefetch (+ dual-L0C when <=64 KiB/slot) for k_steps > 1
        # (silicon-verified 1.07x on wq_b Trunk & 1.03x on 1478b1cd Decode, bit-exact).
        if block_m * block_n * 4 * 2 <= 131072:

            @T.prim_func
            def main_i8_mma_pipe_dual(
                activation: T.Tensor((rows, stride), input_dtype),
                weight: T.Tensor((output, reduction), input_dtype),
                token_scale: T.Tensor((rows,), "float32"),
                channel_scale: T.Tensor((output,), "float32"),
                out: T.Tensor((rows, output), "bfloat16"),
                workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
            ):
                with T.Kernel(20, is_npu=True) as (cid, vid):
                    iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
                    total_g = iters * k_steps
                    with T.Scope("C"):
                        a0 = T.alloc_L1((block_m, block_k), input_dtype)
                        w0 = T.alloc_L1((block_n, block_k), input_dtype)
                        a1 = T.alloc_L1((block_m, block_k), input_dtype)
                        w1 = T.alloc_L1((block_n, block_k), input_dtype)
                        c0 = T.alloc_L0C((block_m, block_n), accum_dtype)
                        c1 = T.alloc_L0C((block_m, block_n), accum_dtype)
                        if total_g > 0:
                            bm0, bn0 = _swizzle(cid)
                            vr0 = T.min(block_m, rows - bm0 * block_m)
                            T.copy(activation[bm0 * block_m : bm0 * block_m + vr0, 0:block_k], a0)
                            T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:block_k], w0)
                            T.set_flag("MTE2", "MTE1", 2)
                        for g in T.serial(total_g):
                            step = g // k_steps
                            k = g % k_steps
                            blk = cid + step * 20
                            bm, bn = _swizzle(blk)
                            slot = cid * 2 + (step % 2)
                            slot_bm = slot // n_blocks
                            slot_bn = slot % n_blocks
                            if g + 1 < total_g:
                                nstep = (g + 1) // k_steps
                                nk = (g + 1) % k_steps
                                nbm, nbn = _swizzle(cid + nstep * 20)
                                nvr = T.min(block_m, rows - nbm * block_m)
                                if (g + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        activation[
                                            nbm * block_m : nbm * block_m + nvr,
                                            nk * block_k : (nk + 1) * block_k,
                                        ],
                                        a0,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * block_k : (nk + 1) * block_k,
                                        ],
                                        w0,
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if g >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        activation[
                                            nbm * block_m : nbm * block_m + nvr,
                                            nk * block_k : (nk + 1) * block_k,
                                        ],
                                        a1,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * block_k : (nk + 1) * block_k,
                                        ],
                                        w1,
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if k == 0 and step >= 2:
                                if step % 2 == 0:
                                    T.wait_flag("FIX", "M", 4)
                                else:
                                    T.wait_flag("FIX", "M", 5)
                            if g % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 2)
                                if step % 2 == 0:
                                    if use_custom_mma:
                                        T.evaluate(_mma_i8(a0, w0, c0, k))
                                    else:
                                        T.gemm_v0(a0, w0, c0, transpose_B=True, init=(k == 0))
                                else:
                                    if use_custom_mma:
                                        T.evaluate(_mma_i8(a0, w0, c1, k))
                                    else:
                                        T.gemm_v0(a0, w0, c1, transpose_B=True, init=(k == 0))
                                if g + 2 < total_g:
                                    T.set_flag("MTE1", "MTE2", 2)
                            else:
                                T.wait_flag("MTE2", "MTE1", 3)
                                if step % 2 == 0:
                                    if use_custom_mma:
                                        T.evaluate(_mma_i8(a1, w1, c0, k))
                                    else:
                                        T.gemm_v0(a1, w1, c0, transpose_B=True, init=(k == 0))
                                else:
                                    if use_custom_mma:
                                        T.evaluate(_mma_i8(a1, w1, c1, k))
                                    else:
                                        T.gemm_v0(a1, w1, c1, transpose_B=True, init=(k == 0))
                                if g + 2 < total_g:
                                    T.set_flag("MTE1", "MTE2", 3)
                            if k == k_steps - 1:
                                if step >= 2:
                                    if step % 2 == 0:
                                        T.wait_cross_flag(1)
                                    else:
                                        T.wait_cross_flag(3)
                                if step % 2 == 0:
                                    T.set_flag("M", "FIX", 4)
                                    T.wait_flag("M", "FIX", 4)
                                    if total_blocks >= 40:
                                        T.copy(
                                            c0,
                                            workspace[
                                                slot_bm * block_m : (slot_bm + 1) * block_m,
                                                slot_bn * block_n : (slot_bn + 1) * block_n,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            c0,
                                            workspace[
                                                bm * block_m : (bm + 1) * block_m,
                                                bn * block_n : (bn + 1) * block_n,
                                            ],
                                        )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 4)
                                    T.set_cross_flag("FIX", 0)
                                else:
                                    T.set_flag("M", "FIX", 5)
                                    T.wait_flag("M", "FIX", 5)
                                    if total_blocks >= 40:
                                        T.copy(
                                            c1,
                                            workspace[
                                                slot_bm * block_m : (slot_bm + 1) * block_m,
                                                slot_bn * block_n : (slot_bn + 1) * block_n,
                                            ],
                                        )
                                    else:
                                        T.copy(
                                            c1,
                                            workspace[
                                                bm * block_m : (bm + 1) * block_m,
                                                bn * block_n : (bn + 1) * block_n,
                                            ],
                                        )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 5)
                                    T.set_cross_flag("FIX", 2)
                        if iters >= 2:
                            T.wait_cross_flag(1)
                            T.wait_cross_flag(3)
                        elif iters == 1:
                            T.wait_cross_flag(1)
                        T.pipe_barrier("ALL")
                    with T.Scope("V"):
                        raw = T.alloc_ub((vector_m, block_n), accum_dtype)
                        accumulator = T.alloc_ub((vector_m, block_n), "float32")
                        sa = T.alloc_ub((vector_m, 1), "float32")
                        sw = T.alloc_ub((1, block_n), "float32")
                        y = T.alloc_ub((vector_m, block_n), "bfloat16")
                        for step in T.serial(iters):
                            blk = cid + step * 20
                            bm, bn = _swizzle(blk)
                            slot = cid * 2 + (step % 2)
                            slot_bm = slot // n_blocks
                            slot_bn = slot % n_blocks
                            start = bm * block_m + vid * vector_m
                            slot_start = slot_bm * block_m + vid * vector_m
                            if step % 2 == 0:
                                T.wait_cross_flag(0)
                            else:
                                T.wait_cross_flag(2)
                            if start < rows:
                                valid = T.min(vector_m, rows - start)
                                if valid < vector_m:
                                    T.tile.fill(sa, 0.0)
                                    T.set_flag("V", "MTE2", 1)
                                    T.wait_flag("V", "MTE2", 1)
                                if total_blocks >= 40:
                                    T.copy(
                                        workspace[
                                            slot_start : slot_start + vector_m,
                                            slot_bn * block_n : (slot_bn + 1) * block_n,
                                        ],
                                        raw,
                                    )
                                else:
                                    T.copy(
                                        workspace[
                                            start : start + vector_m,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                        raw,
                                    )
                                T.copy(token_scale[start : start + valid], sa[:valid, :])
                                T.copy(channel_scale[bn * block_n : (bn + 1) * block_n], sw)
                                T.set_flag("MTE2", "V", 1)
                                T.set_flag("MTE2", "S", 1)
                                T.wait_flag("MTE2", "V", 1)
                                T.wait_flag("MTE2", "S", 1)
                                T.tile.cast(accumulator, raw, "CAST_RINT", vector_m * block_n)
                                T.pipe_barrier("V")
                                T.evaluate(_scale_rows_i8(sa, sw, accumulator))
                                T.tile.cast(y, accumulator, "CAST_RINT", vector_m * block_n)
                                T.set_flag("V", "MTE3", 1)
                                T.wait_flag("V", "MTE3", 1)
                                T.copy(
                                    y[:valid, :],
                                    out[start : start + valid, bn * block_n : (bn + 1) * block_n],
                                )
                                T.set_flag("MTE3", "V", 1)
                                T.wait_flag("MTE3", "V", 1)
                            if step % 2 == 0:
                                T.set_cross_flag("MTE3", 1)
                            else:
                                T.set_cross_flag("MTE3", 3)
                        T.pipe_barrier("ALL")

            return (
                main_i8_mma_pipe_dual.with_attr("orinfer.coupled_resources", True)
                .with_attr("orinfer.explicit_cross_sync", True)
                .with_attr("orinfer.explicit_sync", True)
                .with_attr("orinfer.linear_allocation", True)
                .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
            )

        @T.prim_func
        def main_i8_mma_pipe(
            activation: T.Tensor((rows, stride), input_dtype),
            weight: T.Tensor((output, reduction), input_dtype),
            token_scale: T.Tensor((rows,), "float32"),
            channel_scale: T.Tensor((output,), "float32"),
            out: T.Tensor((rows, output), "bfloat16"),
            workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
                total_g = iters * k_steps
                with T.Scope("C"):
                    a0 = T.alloc_L1((block_m, block_k), input_dtype)
                    w0 = T.alloc_L1((block_n, block_k), input_dtype)
                    a1 = T.alloc_L1((block_m, block_k), input_dtype)
                    w1 = T.alloc_L1((block_n, block_k), input_dtype)
                    c = T.alloc_L0C((block_m, block_n), accum_dtype)
                    if total_g > 0:
                        bm0, bn0 = _swizzle(cid)
                        vr0 = T.min(block_m, rows - bm0 * block_m)
                        T.copy(activation[bm0 * block_m : bm0 * block_m + vr0, 0:block_k], a0)
                        T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:block_k], w0)
                        T.set_flag("MTE2", "MTE1", 2)
                    for g in T.serial(total_g):
                        step = g // k_steps
                        k = g % k_steps
                        blk = cid + step * 20
                        bm, bn = _swizzle(blk)
                        slot = cid * 2 + (step % 2)
                        slot_bm = slot // n_blocks
                        slot_bn = slot % n_blocks
                        if g + 1 < total_g:
                            nstep = (g + 1) // k_steps
                            nk = (g + 1) % k_steps
                            nbm, nbn = _swizzle(cid + nstep * 20)
                            nvr = T.min(block_m, rows - nbm * block_m)
                            if (g + 1) % 2 == 0:
                                T.wait_flag("MTE1", "MTE2", 2)
                                T.copy(
                                    activation[
                                        nbm * block_m : nbm * block_m + nvr,
                                        nk * block_k : (nk + 1) * block_k,
                                    ],
                                    a0,
                                )
                                T.copy(
                                    weight[
                                        nbn * block_n : (nbn + 1) * block_n,
                                        nk * block_k : (nk + 1) * block_k,
                                    ],
                                    w0,
                                )
                                T.set_flag("MTE2", "MTE1", 2)
                            else:
                                if g >= 1:
                                    T.wait_flag("MTE1", "MTE2", 3)
                                T.copy(
                                    activation[
                                        nbm * block_m : nbm * block_m + nvr,
                                        nk * block_k : (nk + 1) * block_k,
                                    ],
                                    a1,
                                )
                                T.copy(
                                    weight[
                                        nbn * block_n : (nbn + 1) * block_n,
                                        nk * block_k : (nk + 1) * block_k,
                                    ],
                                    w1,
                                )
                                T.set_flag("MTE2", "MTE1", 3)
                        if k == 0 and step >= 1:
                            T.wait_flag("FIX", "M", 4)
                        if g % 2 == 0:
                            T.wait_flag("MTE2", "MTE1", 2)
                            if use_custom_mma:
                                T.evaluate(_mma_i8(a0, w0, c, k))
                            else:
                                T.gemm_v0(a0, w0, c, transpose_B=True, init=(k == 0))
                            if g + 2 < total_g:
                                T.set_flag("MTE1", "MTE2", 2)
                        else:
                            T.wait_flag("MTE2", "MTE1", 3)
                            if use_custom_mma:
                                T.evaluate(_mma_i8(a1, w1, c, k))
                            else:
                                T.gemm_v0(a1, w1, c, transpose_B=True, init=(k == 0))
                            if g + 2 < total_g:
                                T.set_flag("MTE1", "MTE2", 3)
                        if k == k_steps - 1:
                            if step >= 2:
                                if step % 2 == 0:
                                    T.wait_cross_flag(1)
                                else:
                                    T.wait_cross_flag(3)
                            T.set_flag("M", "FIX", 4)
                            T.wait_flag("M", "FIX", 4)
                            if total_blocks >= 40:
                                T.copy(
                                    c,
                                    workspace[
                                        slot_bm * block_m : (slot_bm + 1) * block_m,
                                        slot_bn * block_n : (slot_bn + 1) * block_n,
                                    ],
                                )
                            else:
                                T.copy(
                                    c,
                                    workspace[
                                        bm * block_m : (bm + 1) * block_m,
                                        bn * block_n : (bn + 1) * block_n,
                                    ],
                                )
                            if step + 1 < iters:
                                T.set_flag("FIX", "M", 4)
                            if step % 2 == 0:
                                T.set_cross_flag("FIX", 0)
                            else:
                                T.set_cross_flag("FIX", 2)
                    if iters >= 2:
                        T.wait_cross_flag(1)
                        T.wait_cross_flag(3)
                    elif iters == 1:
                        T.wait_cross_flag(1)
                    T.pipe_barrier("ALL")
                with T.Scope("V"):
                    raw = T.alloc_ub((vector_m, block_n), accum_dtype)
                    accumulator = T.alloc_ub((vector_m, block_n), "float32")
                    sa = T.alloc_ub((vector_m, 1), "float32")
                    sw = T.alloc_ub((1, block_n), "float32")
                    y = T.alloc_ub((vector_m, block_n), "bfloat16")
                    for step in T.serial(iters):
                        blk = cid + step * 20
                        bm, bn = _swizzle(blk)
                        slot = cid * 2 + (step % 2)
                        slot_bm = slot // n_blocks
                        slot_bn = slot % n_blocks
                        start = bm * block_m + vid * vector_m
                        slot_start = slot_bm * block_m + vid * vector_m
                        if step % 2 == 0:
                            T.wait_cross_flag(0)
                        else:
                            T.wait_cross_flag(2)
                        if start < rows:
                            valid = T.min(vector_m, rows - start)
                            if valid < vector_m:
                                T.tile.fill(sa, 0.0)
                                T.set_flag("V", "MTE2", 1)
                                T.wait_flag("V", "MTE2", 1)
                            if total_blocks >= 40:
                                T.copy(
                                    workspace[
                                        slot_start : slot_start + vector_m,
                                        slot_bn * block_n : (slot_bn + 1) * block_n,
                                    ],
                                    raw,
                                )
                            else:
                                T.copy(
                                    workspace[
                                        start : start + vector_m,
                                        bn * block_n : (bn + 1) * block_n,
                                    ],
                                    raw,
                                )
                            T.copy(token_scale[start : start + valid], sa[:valid, :])
                            T.copy(channel_scale[bn * block_n : (bn + 1) * block_n], sw)
                            T.set_flag("MTE2", "V", 1)
                            T.set_flag("MTE2", "S", 1)
                            T.wait_flag("MTE2", "V", 1)
                            T.wait_flag("MTE2", "S", 1)
                            T.tile.cast(accumulator, raw, "CAST_RINT", vector_m * block_n)
                            T.pipe_barrier("V")
                            T.evaluate(_scale_rows_i8(sa, sw, accumulator))
                            T.tile.cast(y, accumulator, "CAST_RINT", vector_m * block_n)
                            T.set_flag("V", "MTE3", 1)
                            T.wait_flag("V", "MTE3", 1)
                            T.copy(
                                y[:valid, :],
                                out[start : start + valid, bn * block_n : (bn + 1) * block_n],
                            )
                            T.set_flag("MTE3", "V", 1)
                            T.wait_flag("MTE3", "V", 1)
                        if step % 2 == 0:
                            T.set_cross_flag("MTE3", 1)
                        else:
                            T.set_cross_flag("MTE3", 3)
                    T.pipe_barrier("ALL")

        return (
            main_i8_mma_pipe.with_attr("orinfer.coupled_resources", True)
            .with_attr("orinfer.explicit_cross_sync", True)
            .with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
        )

    if use_pipe:
        from tilelang import tvm

        k_steps = reduction // bk_l1
        sw_g = 4
        full_blocks = (m_blocks // sw_g) * sw_g * n_blocks

        def _swizzle_bf16(blk):
            rem = blk % (sw_g * n_blocks)
            bm_sw = (blk // (sw_g * n_blocks)) * sw_g + (rem % sw_g)
            bn_sw = rem // sw_g
            tail = blk - full_blocks
            bm_tl = (m_blocks // sw_g) * sw_g + (tail // n_blocks)
            bn_tl = tail % n_blocks
            return (
                T.if_then_else(blk < full_blocks, bm_sw, bm_tl),
                T.if_then_else(blk < full_blocks, bn_sw, bn_tl),
            )

        def _mma_bf16(a_buf, b_buf, c_buf, k_idx):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mma_pipe<bfloat16_t, float, {block_m}, {block_n}, {bk_l1}, {kl0}, {k_steps}>",
                a_buf.access_ptr("r"),
                b_buf.access_ptr("r"),
                c_buf.access_ptr("rw"),
                k_idx,
                0,
            )

        if (
            block_m == 256
            and block_n == 128
            and output >= 3200
            and reduction <= 2048
            and reduction % 512 == 0
        ):
            sub_m = 128
            bk_sub = 512
            kl0_sub = 64
            k_steps_sub = reduction // bk_sub
            m_sub = T.ceildiv(rows, sub_m)
            total_sub = m_sub * n_blocks
            full_sub = (m_sub // sw_g) * sw_g * n_blocks

            def _swizzle_sub(blk):
                rem = blk % (sw_g * n_blocks)
                bm_sw = (blk // (sw_g * n_blocks)) * sw_g + (rem % sw_g)
                bn_sw = rem // sw_g
                tail = blk - full_sub
                bm_tl = (m_sub // sw_g) * sw_g + (tail // n_blocks)
                bn_tl = tail % n_blocks
                return (
                    T.if_then_else(blk < full_sub, bm_sw, bm_tl),
                    T.if_then_else(blk < full_sub, bn_sw, bn_tl),
                )

            def _mma_bf16_sub(a_buf, b_buf, c_buf, k_idx):
                return tvm.tir.call_intrin(
                    "handle",
                    tvm.ir.Op.get("tl.ascend_mma"),
                    f"orinfer_mma_pipe<bfloat16_t, float, {sub_m}, {block_n}, {bk_sub}, {kl0_sub}, {k_steps_sub}>",
                    a_buf.access_ptr("r"),
                    b_buf.access_ptr("r"),
                    c_buf.access_ptr("rw"),
                    k_idx,
                    0,
                )

            @T.prim_func
            def main_mma_pipe_2x128_dual(
                activation: T.Tensor((rows, stride), input_dtype),
                weight: T.Tensor((output, reduction), input_dtype),
                token_scale: T.Tensor((rows,), "float32"),
                channel_scale: T.Tensor((output,), "float32"),
                out: T.Tensor((rows, output), "bfloat16"),
                workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
            ):
                with T.Kernel(20, is_npu=True) as (cid, vid):
                    iters = T.ceildiv(T.max(0, total_sub - cid), 20)
                    with T.Scope("C"):
                        a0 = T.alloc_L1((sub_m, bk_sub), input_dtype)
                        w0 = T.alloc_L1((block_n, bk_sub), input_dtype)
                        a1 = T.alloc_L1((sub_m, bk_sub), input_dtype)
                        w1 = T.alloc_L1((block_n, bk_sub), input_dtype)
                        c0 = T.alloc_L0C((sub_m, block_n), accum_dtype)
                        c1 = T.alloc_L0C((sub_m, block_n), accum_dtype)
                        total_k = iters * k_steps_sub
                        if total_k > 0:
                            bm0, bn0 = _swizzle_sub(cid)
                            vr0 = T.min(sub_m, rows - bm0 * sub_m)
                            T.copy(activation[bm0 * sub_m : bm0 * sub_m + vr0, 0:bk_sub], a0)
                            T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:bk_sub], w0)
                            T.set_flag("MTE2", "MTE1", 2)
                        for g in T.serial(total_k):
                            step = g // k_steps_sub
                            k = g % k_steps_sub
                            blk = cid + step * 20
                            bm, bn = _swizzle_sub(blk)
                            valid_rows = T.min(sub_m, rows - bm * sub_m)
                            if g + 1 < total_k:
                                nstep = (g + 1) // k_steps_sub
                                nk = (g + 1) % k_steps_sub
                                nbm, nbn = _swizzle_sub(cid + nstep * 20)
                                nvr = T.min(sub_m, rows - nbm * sub_m)
                                if (g + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        activation[
                                            nbm * sub_m : nbm * sub_m + nvr,
                                            nk * bk_sub : (nk + 1) * bk_sub,
                                        ],
                                        a0,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * bk_sub : (nk + 1) * bk_sub,
                                        ],
                                        w0,
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if g >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        activation[
                                            nbm * sub_m : nbm * sub_m + nvr,
                                            nk * bk_sub : (nk + 1) * bk_sub,
                                        ],
                                        a1,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * bk_sub : (nk + 1) * bk_sub,
                                        ],
                                        w1,
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if k == 0 and step >= 2:
                                if step % 2 == 0:
                                    T.wait_flag("FIX", "M", 4)
                                else:
                                    T.wait_flag("FIX", "M", 5)
                            if g % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 2)
                                if step % 2 == 0:
                                    T.evaluate(_mma_bf16_sub(a0, w0, c0, k))
                                else:
                                    T.evaluate(_mma_bf16_sub(a0, w0, c1, k))
                                if g + 2 < total_k:
                                    T.set_flag("MTE1", "MTE2", 2)
                            else:
                                T.wait_flag("MTE2", "MTE1", 3)
                                if step % 2 == 0:
                                    T.evaluate(_mma_bf16_sub(a1, w1, c0, k))
                                else:
                                    T.evaluate(_mma_bf16_sub(a1, w1, c1, k))
                                if g + 2 < total_k:
                                    T.set_flag("MTE1", "MTE2", 3)
                            if k == k_steps_sub - 1:
                                if step % 2 == 0:
                                    T.set_flag("M", "FIX", 4)
                                    T.wait_flag("M", "FIX", 4)
                                    T.copy(
                                        c0,
                                        out[
                                            bm * sub_m : bm * sub_m + valid_rows,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                    )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 4)
                                else:
                                    T.set_flag("M", "FIX", 5)
                                    T.wait_flag("M", "FIX", 5)
                                    T.copy(
                                        c1,
                                        out[
                                            bm * sub_m : bm * sub_m + valid_rows,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                    )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 5)
                        T.pipe_barrier("ALL")

            return (
                main_mma_pipe_2x128_dual.with_attr("orinfer.explicit_sync", True)
                .with_attr("orinfer.linear_allocation", True)
                .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
            )

        if block_m * block_n * 4 * 2 <= 131072:

            @T.prim_func
            def main_mma_pipe_dual(
                activation: T.Tensor((rows, stride), input_dtype),
                weight: T.Tensor((output, reduction), input_dtype),
                token_scale: T.Tensor((rows,), "float32"),
                channel_scale: T.Tensor((output,), "float32"),
                out: T.Tensor((rows, output), "bfloat16"),
                workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
            ):
                with T.Kernel(20, is_npu=True) as (cid, vid):
                    iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
                    with T.Scope("C"):
                        a0 = T.alloc_L1((block_m, bk_l1), input_dtype)
                        w0 = T.alloc_L1((block_n, bk_l1), input_dtype)
                        a1 = T.alloc_L1((block_m, bk_l1), input_dtype)
                        w1 = T.alloc_L1((block_n, bk_l1), input_dtype)
                        c0 = T.alloc_L0C((block_m, block_n), accum_dtype)
                        c1 = T.alloc_L0C((block_m, block_n), accum_dtype)
                        total_k = iters * k_steps
                        if total_k > 0:
                            bm0, bn0 = _swizzle_bf16(cid)
                            vr0 = T.min(block_m, rows - bm0 * block_m)
                            T.copy(activation[bm0 * block_m : bm0 * block_m + vr0, 0:bk_l1], a0)
                            T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:bk_l1], w0)
                            T.set_flag("MTE2", "MTE1", 2)
                        for g in T.serial(total_k):
                            step = g // k_steps
                            k = g % k_steps
                            blk = cid + step * 20
                            bm, bn = _swizzle_bf16(blk)
                            valid_rows = T.min(block_m, rows - bm * block_m)
                            if g + 1 < total_k:
                                nstep = (g + 1) // k_steps
                                nk = (g + 1) % k_steps
                                nbm, nbn = _swizzle_bf16(cid + nstep * 20)
                                nvr = T.min(block_m, rows - nbm * block_m)
                                if (g + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        activation[
                                            nbm * block_m : nbm * block_m + nvr,
                                            nk * bk_l1 : (nk + 1) * bk_l1,
                                        ],
                                        a0,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * bk_l1 : (nk + 1) * bk_l1,
                                        ],
                                        w0,
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if g >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        activation[
                                            nbm * block_m : nbm * block_m + nvr,
                                            nk * bk_l1 : (nk + 1) * bk_l1,
                                        ],
                                        a1,
                                    )
                                    T.copy(
                                        weight[
                                            nbn * block_n : (nbn + 1) * block_n,
                                            nk * bk_l1 : (nk + 1) * bk_l1,
                                        ],
                                        w1,
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if k == 0 and step >= 2:
                                if step % 2 == 0:
                                    T.wait_flag("FIX", "M", 4)
                                else:
                                    T.wait_flag("FIX", "M", 5)
                            if g % 2 == 0:
                                T.wait_flag("MTE2", "MTE1", 2)
                                if step % 2 == 0:
                                    T.evaluate(_mma_bf16(a0, w0, c0, k))
                                else:
                                    T.evaluate(_mma_bf16(a0, w0, c1, k))
                                if g + 2 < total_k:
                                    T.set_flag("MTE1", "MTE2", 2)
                            else:
                                T.wait_flag("MTE2", "MTE1", 3)
                                if step % 2 == 0:
                                    T.evaluate(_mma_bf16(a1, w1, c0, k))
                                else:
                                    T.evaluate(_mma_bf16(a1, w1, c1, k))
                                if g + 2 < total_k:
                                    T.set_flag("MTE1", "MTE2", 3)
                            if k == k_steps - 1:
                                if step % 2 == 0:
                                    T.set_flag("M", "FIX", 4)
                                    T.wait_flag("M", "FIX", 4)
                                    T.copy(
                                        c0,
                                        out[
                                            bm * block_m : bm * block_m + valid_rows,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                    )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 4)
                                else:
                                    T.set_flag("M", "FIX", 5)
                                    T.wait_flag("M", "FIX", 5)
                                    T.copy(
                                        c1,
                                        out[
                                            bm * block_m : bm * block_m + valid_rows,
                                            bn * block_n : (bn + 1) * block_n,
                                        ],
                                    )
                                    if step + 2 < iters:
                                        T.set_flag("FIX", "M", 5)
                        T.pipe_barrier("ALL")

            return (
                main_mma_pipe_dual.with_attr("orinfer.explicit_sync", True)
                .with_attr("orinfer.linear_allocation", True)
                .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
            )

        @T.prim_func
        def main_mma_pipe(
            activation: T.Tensor((rows, stride), input_dtype),
            weight: T.Tensor((output, reduction), input_dtype),
            token_scale: T.Tensor((rows,), "float32"),
            channel_scale: T.Tensor((output,), "float32"),
            out: T.Tensor((rows, output), "bfloat16"),
            workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
        ):
            with T.Kernel(20, is_npu=True) as (cid, vid):
                iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
                with T.Scope("C"):
                    a0 = T.alloc_L1((block_m, bk_l1), input_dtype)
                    w0 = T.alloc_L1((block_n, bk_l1), input_dtype)
                    a1 = T.alloc_L1((block_m, bk_l1), input_dtype)
                    w1 = T.alloc_L1((block_n, bk_l1), input_dtype)
                    c = T.alloc_L0C((block_m, block_n), accum_dtype)
                    total_k = iters * k_steps
                    if total_k > 0:
                        bm0, bn0 = _swizzle_bf16(cid)
                        vr0 = T.min(block_m, rows - bm0 * block_m)
                        T.copy(activation[bm0 * block_m : bm0 * block_m + vr0, 0:bk_l1], a0)
                        T.copy(weight[bn0 * block_n : (bn0 + 1) * block_n, 0:bk_l1], w0)
                        T.set_flag("MTE2", "MTE1", 2)
                    for g in T.serial(total_k):
                        step = g // k_steps
                        k = g % k_steps
                        blk = cid + step * 20
                        bm, bn = _swizzle_bf16(blk)
                        valid_rows = T.min(block_m, rows - bm * block_m)
                        if g + 1 < total_k:
                            nstep = (g + 1) // k_steps
                            nk = (g + 1) % k_steps
                            nbm, nbn = _swizzle_bf16(cid + nstep * 20)
                            nvr = T.min(block_m, rows - nbm * block_m)
                            if (g + 1) % 2 == 0:
                                T.wait_flag("MTE1", "MTE2", 2)
                                T.copy(
                                    activation[
                                        nbm * block_m : nbm * block_m + nvr,
                                        nk * bk_l1 : (nk + 1) * bk_l1,
                                    ],
                                    a0,
                                )
                                T.copy(
                                    weight[
                                        nbn * block_n : (nbn + 1) * block_n,
                                        nk * bk_l1 : (nk + 1) * bk_l1,
                                    ],
                                    w0,
                                )
                                T.set_flag("MTE2", "MTE1", 2)
                            else:
                                if g >= 1:
                                    T.wait_flag("MTE1", "MTE2", 3)
                                T.copy(
                                    activation[
                                        nbm * block_m : nbm * block_m + nvr,
                                        nk * bk_l1 : (nk + 1) * bk_l1,
                                    ],
                                    a1,
                                )
                                T.copy(
                                    weight[
                                        nbn * block_n : (nbn + 1) * block_n,
                                        nk * bk_l1 : (nk + 1) * bk_l1,
                                    ],
                                    w1,
                                )
                                T.set_flag("MTE2", "MTE1", 3)
                        if k == 0 and step >= 1:
                            T.wait_flag("FIX", "M", 4)
                        if g % 2 == 0:
                            T.wait_flag("MTE2", "MTE1", 2)
                            T.evaluate(_mma_bf16(a0, w0, c, k))
                            if g + 2 < total_k:
                                T.set_flag("MTE1", "MTE2", 2)
                        else:
                            T.wait_flag("MTE2", "MTE1", 3)
                            T.evaluate(_mma_bf16(a1, w1, c, k))
                            if g + 2 < total_k:
                                T.set_flag("MTE1", "MTE2", 3)
                        if k == k_steps - 1:
                            T.set_flag("M", "FIX", 4)
                            T.wait_flag("M", "FIX", 4)
                            T.copy(
                                c,
                                out[
                                    bm * block_m : bm * block_m + valid_rows,
                                    bn * block_n : (bn + 1) * block_n,
                                ],
                            )
                            if step + 1 < iters:
                                T.set_flag("FIX", "M", 4)
                    T.pipe_barrier("ALL")

        return (
            main_mma_pipe.with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
        )

    @T.prim_func
    def main(
        activation: T.Tensor((rows, stride), input_dtype),
        weight: T.Tensor((output, reduction), input_dtype),
        token_scale: T.Tensor((rows,), "float32"),
        channel_scale: T.Tensor((output,), "float32"),
        out: T.Tensor((rows, output), "bfloat16"),
        workspace: T.Tensor((m_blocks * block_m, output), accum_dtype),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
            with T.Scope("C"):
                a = T.alloc_L1((block_m, block_k), input_dtype)
                w = T.alloc_L1((block_n, block_k), input_dtype)
                c = T.alloc_L0C((block_m, block_n), accum_dtype)
                for step in T.serial(iters):
                    blk = cid + step * 20
                    bm = (blk % m_blocks) if swizzle_m else (blk // n_blocks)
                    bn = (blk // m_blocks) if swizzle_m else (blk % n_blocks)
                    valid_rows = T.min(block_m, rows - bm * block_m)
                    for k in T.Pipelined(reduction // block_k, num_stages=pipeline_stages):
                        T.copy(
                            activation[
                                bm * block_m : bm * block_m + valid_rows,
                                k * block_k : (k + 1) * block_k,
                            ],
                            a,
                        )
                        T.copy(
                            weight[
                                bn * block_n : (bn + 1) * block_n,
                                k * block_k : (k + 1) * block_k,
                            ],
                            w,
                        )
                        T.gemm_v0(a, w, c, transpose_B=True, init=(k == 0))
                    if unit_scale:
                        T.copy(
                            c,
                            out[
                                bm * block_m : bm * block_m + valid_rows,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                        )
                        T.pipe_barrier("FIX")
                    else:
                        # 2-stage alternating cross-flags keep Cube one tile ahead of Vector.
                        if step >= 2:
                            if step % 2 == 0:
                                T.wait_cross_flag(1)
                            else:
                                T.wait_cross_flag(3)
                        T.copy(
                            c,
                            workspace[
                                bm * block_m : (bm + 1) * block_m,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                        )
                        if step % 2 == 0:
                            T.set_cross_flag("FIX", 0)
                        else:
                            T.set_cross_flag("FIX", 2)
                if not unit_scale:
                    if iters >= 2:
                        T.wait_cross_flag(1)
                        T.wait_cross_flag(3)
                    elif iters == 1:
                        T.wait_cross_flag(1)
            if not unit_scale:
                with T.Scope("V"):
                    raw = T.alloc_ub((vector_m, block_n), accum_dtype)
                    accumulator = T.alloc_ub((vector_m, block_n), "float32")
                    sa = T.alloc_ub((vector_m, 1), "float32")
                    sw = T.alloc_ub((1, block_n), "float32")
                    broadcast = T.alloc_ub((vector_m, block_n), "float32")
                    y = T.alloc_ub((vector_m, block_n), "bfloat16")
                    for step in T.serial(iters):
                        blk = cid + step * 20
                        bm = (blk % m_blocks) if swizzle_m else (blk // n_blocks)
                        bn = (blk // m_blocks) if swizzle_m else (blk % n_blocks)
                        start = bm * block_m + vid * vector_m
                        if step % 2 == 0:
                            T.wait_cross_flag(0)
                        else:
                            T.wait_cross_flag(2)
                        if start < rows:
                            valid = T.min(vector_m, rows - start)
                            T.copy(
                                workspace[
                                    start : start + vector_m, bn * block_n : (bn + 1) * block_n
                                ],
                                raw,
                            )
                            if integer:
                                T.tile.cast(accumulator, raw, "CAST_RINT", vector_m * block_n)
                            else:
                                T.copy(raw, accumulator)
                            T.tile.fill(sa, 0.0)
                            T.copy(token_scale[start : start + valid], sa[:valid, :])
                            T.copy(channel_scale[bn * block_n : (bn + 1) * block_n], sw)
                            T.tile.broadcast(broadcast, sa)
                            T.tile.mul(accumulator, accumulator, broadcast)
                            T.tile.broadcast(broadcast, sw)
                            T.tile.mul(accumulator, accumulator, broadcast)
                            T.tile.cast(y, accumulator, "CAST_RINT", vector_m * block_n)
                            T.copy(
                                y[:valid, :],
                                out[start : start + valid, bn * block_n : (bn + 1) * block_n],
                            )
                        if step % 2 == 0:
                            T.set_cross_flag("MTE3", 1)
                        else:
                            T.set_cross_flag("MTE3", 3)

    main = main.with_attr("orinfer.component_sources", ["kernels/ascend/include/cube_gemm.h"])
    if unit_scale:
        return main
    return main.with_attr("orinfer.coupled_resources", True).with_attr(
        "orinfer.explicit_cross_sync", True
    )


def fp32_partials(rows, output, reduction, splits=8, activation_dtype="bfloat16"):
    """FP32-sensitive compressor/router projections; persistent 4-row weight reuse."""
    if output % 32 or reduction % splits:
        raise ValueError("FP32 projection requires N%32=0 and K%splits=0")
    tiles = output // 32
    chunk = math.gcd(reduction // splits, 256)
    loops = reduction // splits // chunk
    row_tile = 4

    @T.prim_func
    def main(
        activation: T.Tensor((rows, reduction), activation_dtype),
        weight: T.Tensor((output, reduction), "float32"),
        out: T.Tensor((rows, tiles, splits, 32), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            xb = T.alloc_ub((row_tile, chunk), activation_dtype)
            x = T.alloc_ub((row_tile, chunk), "float32")
            w = T.alloc_ub((32, chunk), "float32")
            broadcast = T.alloc_ub((32, chunk), "float32")
            product = T.alloc_ub((32, chunk), "float32")
            partial = T.alloc_ub((32, 1), "float32")
            total = T.alloc_ub((row_tile, 32), "float32")
            aiv = cid * 2 + vid
            row_blocks = T.ceildiv(rows, row_tile)
            tasks = row_blocks * tiles * splits
            if aiv < tasks:
                for step in T.serial(T.ceildiv(tasks - aiv, 40)):
                    index = aiv + step * 40
                    split = index % splits
                    tile = index // splits % tiles
                    rb = index // (splits * tiles)
                    first = rb * row_tile
                    valid = T.min(row_tile, rows - first)
                    T.tile.fill(total, 0.0)
                    for k in T.serial(loops):
                        start = (split * loops + k) * chunk
                        T.copy(weight[tile * 32 : (tile + 1) * 32, start : start + chunk], w)
                        T.copy(
                            activation[first : first + valid, start : start + chunk], xb[:valid, :]
                        )
                        if activation_dtype == "float32":
                            T.copy(xb, x)
                        else:
                            T.tile.cast(x, xb, "CAST_NONE", row_tile * chunk)
                        for r in T.serial(valid):
                            T.tile.broadcast(broadcast, x[r : r + 1, :])
                            T.tile.mul(product, broadcast, w)
                            T.reduce_sum(product, partial, dim=1)
                            T.tile.add(total[r : r + 1, :], total[r : r + 1, :], partial[:, 0])
                    for r in T.serial(valid):
                        T.copy(total[r : r + 1, :], out[first + r, tile, split, :])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def fp32_reduce(rows, output, splits=8):
    tiles = output // 32

    @T.prim_func
    def main(
        partials: T.Tensor((rows, tiles, splits, 32), "float32"),
        out: T.Tensor((rows, output), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows * tiles, 2), is_npu=True) as (cid, vid):
            p = T.alloc_ub((splits, 32), "float32")
            total = T.alloc_ub((1, 32), "float32")
            index = cid * 2 + vid
            tile = index % tiles
            row = index // tiles
            if row < rows:
                T.copy(partials[row, tile, :, :], p)
                T.reduce_sum(p, total, dim=0)
                T.copy(total[0, :], out[row, tile * 32 : (tile + 1) * 32])
                T.pipe_barrier("ALL")

    return main
