"""A2 tiled SWA/compressed attention with normalized BF16 probabilities.

Each query block caches its live score tiles, then feeds normalized BF16
probabilities to a continuous FP32 PV accumulator. Cube and Vector use the same
paired-core computation for every query length; cache inputs retain the BF16
compute boundary after INT8 decoding.
"""

import tilelang.language as T


def score_tiles(capacity, ratio, compressed, tile_m, tile_k):
    # A window can straddle tile boundaries; include the complete query block.
    short = (127 + tile_m // 8 + 2 * tile_k - 2) // tile_k
    return short + (capacity // ratio // tile_k if compressed else 0)


def prefill(rows, capacity, ratio=2, compressed=True, tile_m=32, tile_k=128, reuse_kv=False):
    if (
        capacity % 256
        or ratio not in (1, 2)
        or tile_m not in (16, 32, 64)
        or tile_k not in (128, 256)
        or (compressed and (capacity // ratio) % tile_k)
    ):
        raise ValueError("Fused A2 attention requires aligned C, H8/D512 and M16/32/64, K128")
    heads, dimension = 8, 512
    half = tile_m // 2
    output_rows = half // 4
    blocks = T.ceildiv(rows * heads, tile_m)
    long_length = capacity // ratio
    tiles = score_tiles(capacity, ratio, compressed, tile_m, tile_k)

    @T.macro
    def masked_scores(
        scores,
        positions,
        selected,
        score,
        lanes,
        mask,
        indices,
        index_values,
        cid,
        vid,
        tile,
        start,
        index,
        short_tiles,
    ):
        T.copy(
            scores[cid, vid * half : (vid + 1) * half, tile * tile_k : (tile + 1) * tile_k], score
        )
        T.tile.mul(score, score, dimension**-0.5)
        T.tile.createvecindex(lanes, 0.0)
        T.tile.add(lanes, lanes, T.cast(index, "float32"))
        for token in T.serial(half // heads):
            row = T.min(rows - 1, start // heads + token)
            if tile < short_tiles:
                T.tile.compare(mask, lanes, T.cast(positions[row] + 1, "float32"), "LT")
                for head in T.unroll(heads):
                    h = token * heads + head
                    T.tile.select(
                        score[h, :],
                        mask,
                        score[h, :],
                        -T.infinity("float32"),
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                T.tile.compare(mask, lanes, T.cast(positions[row] - 128, "float32"), "GT")
            else:
                T.copy(selected[row, index : index + tile_k], indices)
                T.tile.cast(index_values, indices, "CAST_NONE", tile_k)
                T.tile.compare(mask, index_values, 0.0, "GT")
            for head in T.unroll(heads):
                h = token * heads + head
                T.tile.select(
                    score[h, :],
                    mask,
                    score[h, :],
                    -T.infinity("float32"),
                    "VSEL_TENSOR_SCALAR_MODE",
                )

    @T.prim_func
    def main(
        query: T.Tensor((rows * heads, dimension), "bfloat16"),
        swa: T.Tensor((capacity, dimension), "bfloat16"),
        long_kv: T.Tensor((long_length, dimension), "bfloat16"),
        positions: T.Tensor((rows,), "int32"),
        selected: T.Tensor((rows, long_length), "int32"),
        sink: T.Tensor((heads,), "float32"),
        output: T.Tensor((rows * heads, dimension), "bfloat16"),
        score_tile: T.Tensor((blocks, tile_m, tiles * tile_k), "float32"),
        probability_tile: T.Tensor((blocks, tile_m, tile_k), "bfloat16"),
        output_tile: T.Tensor((blocks, tile_m, dimension), "float32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (cid, vid):
            # The live regions are data-dependent. Declare their conservative
            # tensor bounds rather than inferring unions containing phase-local
            # query indices outside their defining LetStmt scope.
            T.reads(
                query[0 : rows * heads, 0:dimension],
                swa[0:capacity, 0:dimension],
                long_kv[0:long_length, 0:dimension],
                positions[0:rows],
                selected[0:rows, 0:long_length],
                sink[0:heads],
                score_tile[0:blocks, 0:tile_m, 0 : tiles * tile_k],
                probability_tile[0:blocks, 0:tile_m, 0:tile_k],
                output_tile[0:blocks, 0:tile_m, 0:dimension],
            )
            T.writes(
                output[0 : rows * heads, 0:dimension],
                score_tile[0:blocks, 0:tile_m, 0 : tiles * tile_k],
                probability_tile[0:blocks, 0:tile_m, 0:tile_k],
                output_tile[0:blocks, 0:tile_m, 0:dimension],
            )
            first = cid * tile_m
            valid = T.min(tile_m, rows * heads - first)
            begin = T.max(0, (positions[first // heads] - 127) // tile_k)
            end = positions[T.min(rows - 1, (first + tile_m - 1) // heads)] + 1
            short_tiles = T.ceildiv(end, tile_k) - begin
            long_tiles = T.ceildiv(end // ratio, tile_k) if compressed else 0
            with T.Scope("C"):
                q = T.alloc_L1((tile_m, dimension if reuse_kv else 128), "bfloat16")
                key = T.alloc_L1((tile_k, dimension if reuse_kv else 128), "bfloat16")
                value = T.alloc_L1((tile_k, 1 if reuse_kv else dimension), "bfloat16")
                prob = T.alloc_L1((tile_m, tile_k), "bfloat16")
                dots = T.alloc_L0C((tile_m, tile_k), "float32")
                product = T.alloc_L0C((tile_m, dimension), "float32")
                if reuse_kv:
                    T.copy(query[first : first + valid, :], q[:valid, :])
                for tile in T.serial(tiles):
                    if tile < short_tiles + long_tiles:
                        index = T.if_then_else(
                            tile < short_tiles,
                            (begin + tile) * tile_k,
                            (tile - short_tiles) * tile_k,
                        )
                        if reuse_kv:
                            if tile < short_tiles:
                                T.copy(swa[index : index + tile_k, :], key)
                            else:
                                T.copy(long_kv[index : index + tile_k, :], key)
                            T.gemm_v0(
                                q,
                                key,
                                dots,
                                transpose_B=True,
                                init=True,
                                kL0Size=64 if tile_k == 256 else 128,
                            )
                        else:
                            for k in T.serial(dimension // 128):
                                T.copy(
                                    query[first : first + valid, k * 128 : (k + 1) * 128],
                                    q[:valid, :],
                                )
                                if tile < short_tiles:
                                    T.copy(
                                        swa[index : index + tile_k, k * 128 : (k + 1) * 128], key
                                    )
                                else:
                                    T.copy(
                                        long_kv[index : index + tile_k, k * 128 : (k + 1) * 128],
                                        key,
                                    )
                                T.gemm_v0(
                                    q,
                                    key,
                                    dots,
                                    transpose_B=True,
                                    init=(k == 0),
                                    kL0Size=64 if tile_k == 256 else 128,
                                )
                        T.copy(dots, score_tile[cid, :, tile * tile_k : (tile + 1) * tile_k])
                        T.set_cross_flag("FIX", 0)
                        T.wait_cross_flag(1)
                # Consume the last statistics acknowledgement before Vector
                # reuses flag 1 for the first normalized probability tile.
                T.set_cross_flag("FIX", 0)
                T.wait_cross_flag(1)
                T.set_cross_flag("FIX", 0)
                for tile in T.serial(tiles):
                    if tile < short_tiles + long_tiles:
                        index = T.if_then_else(
                            tile < short_tiles,
                            (begin + tile) * tile_k,
                            (tile - short_tiles) * tile_k,
                        )
                        T.wait_cross_flag(1)
                        T.copy(probability_tile[cid, :, :], prob)
                        if reuse_kv:
                            if tile < short_tiles:
                                T.copy(swa[index : index + tile_k, :], key)
                            else:
                                T.copy(long_kv[index : index + tile_k, :], key)
                            T.gemm_v0(prob, key, product, init=(tile == 0))
                        else:
                            if tile < short_tiles:
                                T.copy(swa[index : index + tile_k, :], value)
                            else:
                                T.copy(long_kv[index : index + tile_k, :], value)
                            T.gemm_v0(prob, value, product, init=(tile == 0))
                        if tile + 1 == short_tiles + long_tiles:
                            T.copy(product, output_tile[cid, :, :])
                        T.set_cross_flag("FIX", 2)
                        T.wait_cross_flag(3)
            with T.Scope("V"):
                score = T.alloc_ub((half, tile_k), "float32")
                probability = T.alloc_ub((half, tile_k), "bfloat16")
                partial = T.alloc_ub((half, dimension), "float32")
                score_broadcast = T.alloc_ub((half, tile_k), "float32")
                maximum = T.alloc_ub((half, 1), "float32")
                short_sum = T.alloc_ub((half, 1), "float32")
                long_sum = T.alloc_ub((half, 1), "float32")
                scale = T.alloc_ub((half, 1), "float32")
                denominator = T.alloc_ub((half, 1), "float32")
                total = T.alloc_ub((half, 1), "float32")
                indices = T.alloc_ub((tile_k,), "int32")
                index_values = T.alloc_ub((tile_k,), "float32")
                lanes = T.alloc_ub((tile_k,), "float32")
                mask = T.alloc_ub((tile_k // 8,), "uint8")
                out = T.alloc_ub((output_rows, dimension), "bfloat16")
                start = first + vid * half
                T.tile.fill(short_sum, 0.0)
                T.tile.fill(long_sum, 0.0)
                for h in T.serial(half):
                    maximum[h, 0] = sink[(start + h) % heads]
                for tile in T.serial(tiles):
                    if tile < short_tiles + long_tiles:
                        index = T.if_then_else(
                            tile < short_tiles,
                            (begin + tile) * tile_k,
                            (tile - short_tiles) * tile_k,
                        )
                        T.wait_cross_flag(0)
                        masked_scores(
                            score_tile,
                            positions,
                            selected,
                            score,
                            lanes,
                            mask,
                            indices,
                            index_values,
                            cid,
                            vid,
                            tile,
                            start,
                            index,
                            short_tiles,
                        )
                        T.reduce_max(score, total, dim=1)
                        T.tile.max(maximum, maximum, total)
                        T.set_flag("V", "MTE3", 6)
                        T.wait_flag("V", "MTE3", 6)
                        T.set_cross_flag("MTE3", 1)
                T.wait_cross_flag(0)
                for tile in T.serial(tiles):
                    if tile < short_tiles + long_tiles:
                        index = T.if_then_else(
                            tile < short_tiles,
                            (begin + tile) * tile_k,
                            (tile - short_tiles) * tile_k,
                        )
                        masked_scores(
                            score_tile,
                            positions,
                            selected,
                            score,
                            lanes,
                            mask,
                            indices,
                            index_values,
                            cid,
                            vid,
                            tile,
                            start,
                            index,
                            short_tiles,
                        )
                        T.tile.broadcast(score_broadcast, maximum)
                        T.tile.sub(score, score, score_broadcast)
                        T.tile.exp(score, score)
                        T.reduce_sum(score, total, dim=1)
                        if tile < short_tiles:
                            T.tile.add(short_sum, short_sum, total)
                        else:
                            T.tile.add(long_sum, long_sum, total)
                        T.set_flag("V", "MTE3", 6)
                        T.wait_flag("V", "MTE3", 6)
                        T.copy(
                            score,
                            score_tile[
                                cid,
                                vid * half : (vid + 1) * half,
                                tile * tile_k : (tile + 1) * tile_k,
                            ],
                        )
                        T.set_flag("MTE3", "V", 7)
                        T.wait_flag("MTE3", "V", 7)
                T.tile.add(denominator, short_sum, long_sum)
                for h in T.serial(half):
                    scale[h, 0] = sink[(start + h) % heads] - maximum[h, 0]
                T.tile.exp(scale, scale)
                T.tile.add(denominator, denominator, scale)
                for h in T.serial(half):
                    scale[h, 0] = 1.0 / denominator[h, 0]
                T.set_flag("V", "MTE3", 6)
                T.wait_flag("V", "MTE3", 6)
                T.set_cross_flag("MTE3", 1)
                T.wait_cross_flag(0)
                for tile in T.serial(tiles):
                    if tile < short_tiles + long_tiles:
                        T.copy(
                            score_tile[
                                cid,
                                vid * half : (vid + 1) * half,
                                tile * tile_k : (tile + 1) * tile_k,
                            ],
                            score,
                        )
                        T.tile.broadcast(score_broadcast, scale)
                        T.tile.mul(score, score, score_broadcast)
                        T.tile.cast(probability, score, "CAST_RINT", half * tile_k)
                        T.copy(probability, probability_tile[cid, vid * half : (vid + 1) * half, :])
                        T.set_cross_flag("MTE3", 1)
                        T.wait_cross_flag(2)
                        if tile + 1 == short_tiles + long_tiles:
                            T.copy(output_tile[cid, vid * half : (vid + 1) * half, :], partial)
                            for group in T.serial(4):
                                offset = start + group * output_rows
                                if offset < rows * heads:
                                    T.tile.cast(
                                        out,
                                        partial[group * output_rows : (group + 1) * output_rows, :],
                                        "CAST_RINT",
                                        output_rows * dimension,
                                    )
                                    T.copy(out, output[offset : offset + output_rows, :])
                                    T.set_flag("MTE3", "V", 7)
                                    T.wait_flag("MTE3", "V", 7)
                        T.set_cross_flag("MTE2", 3)
                T.pipe_barrier("ALL")

    return main.with_attr("orinfer.coupled_resources", True)


def selected_int8(
    rows,
    capacity,
    compressed_capacity,
    compressed=True,
    swa_storage_rows=0,
    heads=64,
    tile_slots=16,
    reuse_long=False,
    staged_swa=False,
    softmax_heads=1,
    long_selected=512,
    tile_d=128,
    pv_l0_k=128,
    async_gather=False,
    dma_scales=False,
    direct_bf16=False,
    overlap_qk=False,
    rows_per_cta=1,
    cross_row_pipe=False,
    balanced_ctas=0,
):
    """One paired-core selected-KV gather/QK/softmax/PV invocation per query.

    The producer and consumer of each query run within one kernel. Workspace
    spills bridge AIV/AIC storage and retain the original FP32 scores, full-row
    normalization and normalized BF16 probability boundary. When ``rows_per_cta > 1``
    and ``cross_row_pipe=True`` (with ``direct_bf16=True``), each CTA loops over a
    contiguous block of queries and pipelines Cube QK(s)/PV(s-1) with Vector
    Gather(s)/Softmax(s-1) bit-identically across disjoint row workspaces.
    """
    from kernels.ascend.attention_cube import softmax_row, softmax_head_tile
    from kernels.ascend.kv_int8 import gather_tile, _contiguous_view

    selected = 128 + long_selected if compressed else 128
    storage = swa_storage_rows or capacity
    if heads not in (8, 16, 32, 64) or tile_slots not in (1, 4, 8, 16, 32):
        raise ValueError("Fused selected attention requires H8/16/32/64 and legal KV slot tiles")
    if not 128 <= storage <= capacity or (reuse_long and not compressed):
        raise ValueError("Invalid selected attention cache/reuse geometry")
    if long_selected not in (128, 512):
        raise ValueError("Selected long KV must contain128or512slots")
    balanced = balanced_ctas > 0
    if rows_per_cta < 1 or balanced_ctas < 0:
        raise ValueError("Selected attention rows_per_cta must be >= 1 and balanced_ctas >= 0")
    if cross_row_pipe and (not direct_bf16 or (not balanced and rows_per_cta < 2)):
        raise ValueError("Cross-row attention pipeline requires grouped rows and direct_bf16")
    padded_heads = (heads + 15) // 16 * 16
    dimension, tile_k = 512, 128
    if tile_d not in (128, 256) or pv_l0_k not in (64, 128):
        raise ValueError("Selected PV requires a supported dimension and L0 reduction tile")
    l1_elements = padded_heads * (dimension + selected) + tile_k * dimension + selected * tile_d
    if l1_elements * 2 > 524032 or tile_d * pv_l0_k * 4 > 65536:
        raise ValueError("Selected PV schedule exceeds the A2 L1 or double-buffered L0B allocation")
    if async_gather and tile_slots == 1:
        raise ValueError("Asynchronous gather requires independent multi-slot DMA tiles")
    if dma_scales and (tile_slots == 1 or staged_swa):
        raise ValueError("Scale DMA requires independent non-staged multi-slot tiles")
    half_heads, decode_groups = heads // 2, tile_slots * 8
    if softmax_heads not in (1, 4, 8) or half_heads % softmax_heads:
        raise ValueError("Softmax head tile must divide each Vector's head group")
    produced = 128 if reuse_long else selected
    chunk_overlap = (
        overlap_qk and (not reuse_long) and (tile_k % (2 * tile_slots) == 0) and (selected > tile_k)
    )
    reuse_overlap = overlap_qk and reuse_long and (selected > tile_k)
    grouped = balanced or rows_per_cta > 1
    grid_extent = (
        T.min(balanced_ctas, rows)
        if balanced
        else (T.ceildiv(rows, rows_per_cta) if grouped else rows)
    )
    use_explicit_cube_pipe_h64 = (
        balanced
        and cross_row_pipe
        and direct_bf16
        and not staged_swa
        and heads == 64
        and tile_slots == 32
        and softmax_heads == 8
        and dma_scales
        and tile_d == 128
        and pv_l0_k == 128
        and dimension == 512
        and tile_k == 128
        and (not compressed or long_selected == 512)
    )
    use_explicit_cube_pipe_h8 = (
        balanced
        and direct_bf16
        and not staged_swa
        and heads == 8
        and tile_slots == 32
        and softmax_heads == 4
        and dma_scales
        and tile_d == 256
        and pv_l0_k == 64
        and dimension == 512
        and tile_k == 128
        and compressed
        and not reuse_long
        and long_selected == 512
    )
    use_explicit_cube_pipe = use_explicit_cube_pipe_h64 or use_explicit_cube_pipe_h8
    use_row_cube_pipe = (
        not balanced
        and rows_per_cta == 1
        and direct_bf16
        and not staged_swa
        and heads == 8
        and tile_slots == 32
        and softmax_heads == 4
        and dma_scales
        and tile_d == 256
        and pv_l0_k == 64
        and dimension == 512
        and tile_k == 128
        and (not compressed or long_selected == 512)
    )
    if use_explicit_cube_pipe or use_row_cube_pipe:
        from tilelang import tvm

        n_slots = selected // tile_k
        pv_tile_d = 256
        qk_kl0 = 64 if heads == 8 else 128

        def _qk_mma(q_l1, k_l1, sc_acc):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mma_pipe<bfloat16_t, float, {padded_heads}, {tile_k}, {dimension}, {qk_kl0}, 1>",
                q_l1.access_ptr("r"),
                k_l1.access_ptr("r"),
                sc_acc.access_ptr("rw"),
                0,
                0,
            )

        def _qk_load_q(q_l1, k_l1, sc_acc):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_qk_load_q_l0a<{padded_heads}, {dimension}>",
                q_l1.access_ptr("r"),
                k_l1.access_ptr("r"),
                sc_acc.access_ptr("rw"),
                0,
                0,
            )

        def _qk_mma_res(q_l1, k_l1, sc_acc, sl_idx):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_qk_mma_l0a_res<{padded_heads}, {tile_k}, {dimension}, {n_slots}>",
                q_l1.access_ptr("r"),
                k_l1.access_ptr("r"),
                sc_acc.access_ptr("rw"),
                sl_idx,
                0,
            )

        def _pv_shared(p_l1, v_l1, out_acc, k_idx):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_pv128_dual_shared_l0a<{padded_heads}, {selected}, {n_slots}>",
                p_l1.access_ptr("r"),
                v_l1.access_ptr("r"),
                out_acc.access_ptr("rw"),
                k_idx,
                0,
            )

        def _pv_mma_dual(p_l1, v_l1, out_acc, k_idx, d_idx):
            return tvm.tir.call_intrin(
                "handle",
                tvm.ir.Op.get("tl.ascend_mma"),
                f"orinfer_mma_pv128_dual<{padded_heads}, {selected}, {n_slots}>",
                p_l1.access_ptr("r"),
                v_l1.access_ptr("r"),
                out_acc.access_ptr("rw"),
                k_idx,
                d_idx,
            )

        dec_tile_slots = 16
        dec_groups = dec_tile_slots * 8
        need_long_gather = compressed and (not reuse_long)
        overlap_reuse = compressed and reuse_long and n_slots > 1
        half_produced = produced // 2

        @T.macro
        def _decode_128_pp(q_pp, half_values, values, hs_pp, scale, broadcast, dec_grp_pp, db):
            T.tile.cast(half_values, q_pp[db, :, :], "CAST_NONE", 128 * 64)
            T.tile.cast(scale, hs_pp[db, :, :], "CAST_NONE", 128)
            T.pipe_barrier("V")
            T.tile.cast(values, half_values, "CAST_NONE", 128 * 64)
            T.tile.broadcast(broadcast, scale)
            T.pipe_barrier("V")
            T.tile.mul(values, values, broadcast)
            T.pipe_barrier("V")
            T.tile.cast(dec_grp_pp[db, :, :], values, "CAST_RINT", 128 * 64)
            T.pipe_barrier("V")

        @T.macro
        def _gather_swa_hoisted_pp(
            swa,
            flat_swa,
            flat_scales,
            my_idx,
            q_pp,
            zeros_pp,
            hs_pp,
            hs_flat_pp,
            contig_pp,
            spkt_pp,
            idx_off,
            buf,
        ):
            contig_pp[buf, 0] = 0
            fs = my_idx[idx_off]
            if (
                fs >= 0
                and fs + dec_tile_slots <= capacity
                and fs % storage + dec_tile_slots <= storage
            ):
                contig_pp[buf, 0] = 1
                for lane in T.serial(1, dec_tile_slots):
                    if my_idx[idx_off + lane] != fs + lane:
                        contig_pp[buf, 0] = 0
            if contig_pp[buf, 0] != 0:
                sb = fs % storage
                T.copy(flat_swa[sb * 8 : (sb + dec_tile_slots) * 8, :], q_pp[buf, :, :])
                T.copy(flat_scales[sb * 8 : (sb + dec_tile_slots) * 8], hs_flat_pp[buf, :])
            else:
                contig_pp[buf, 1] = 0
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i < 0 or src_i >= capacity:
                        contig_pp[buf, 1] = 1
                if contig_pp[buf, 1] != 0:
                    T.tile.fill(zeros_pp[buf, :, :], 0)
                    T.tile.fill(hs_pp[buf, :, :], 0.0)
                    T.tile.fill(spkt_pp[buf, :], 0.0)
                    T.set_flag("V", "MTE2", 5)
                    T.wait_flag("V", "MTE2", 5)
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i >= 0 and src_i < capacity:
                        T.copy(
                            swa[src_i % storage, :, :],
                            q_pp[buf, lane * 8 : (lane + 1) * 8, :],
                        )
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i >= 0 and src_i < capacity:
                        T.copy(
                            flat_scales[(src_i % storage) * 8 : (src_i % storage + 1) * 8],
                            spkt_pp[buf, lane * 16 : lane * 16 + 8],
                        )

        @T.macro
        def _gather_long_hoisted_pp(
            long_kv,
            flat_long,
            flat_long_scales,
            my_idx,
            q_pp,
            zeros_pp,
            hs_pp,
            hs_flat_pp,
            contig_pp,
            spkt_pp,
            idx_off,
            buf,
        ):
            contig_pp[buf, 0] = 0
            fs = my_idx[idx_off]
            if fs >= 0 and fs + dec_tile_slots <= compressed_capacity:
                contig_pp[buf, 0] = 1
                for lane in T.serial(1, dec_tile_slots):
                    if my_idx[idx_off + lane] != fs + lane:
                        contig_pp[buf, 0] = 0
            if contig_pp[buf, 0] != 0:
                T.copy(flat_long[fs * 8 : (fs + dec_tile_slots) * 8, :], q_pp[buf, :, :])
                T.copy(flat_long_scales[fs * 8 : (fs + dec_tile_slots) * 8], hs_flat_pp[buf, :])
            else:
                contig_pp[buf, 1] = 0
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i < 0 or src_i >= compressed_capacity:
                        contig_pp[buf, 1] = 1
                if contig_pp[buf, 1] != 0:
                    T.tile.fill(zeros_pp[buf, :, :], 0)
                    T.tile.fill(hs_pp[buf, :, :], 0.0)
                    T.tile.fill(spkt_pp[buf, :], 0.0)
                    T.set_flag("V", "MTE2", 5)
                    T.wait_flag("V", "MTE2", 5)
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i >= 0 and src_i < compressed_capacity:
                        T.copy(
                            long_kv[src_i, :, :],
                            q_pp[buf, lane * 8 : (lane + 1) * 8, :],
                        )
                for lane in T.serial(dec_tile_slots):
                    src_i = my_idx[idx_off + lane]
                    if src_i >= 0 and src_i < compressed_capacity:
                        T.copy(
                            flat_long_scales[src_i * 8 : (src_i + 1) * 8],
                            spkt_pp[buf, lane * 16 : lane * 16 + 8],
                        )

        if use_explicit_cube_pipe:
            # 4-stage decoupled Cube/Vector pipeline for heads=64 non-reuse / SWA-only variants
            # with single-expansion double-buffered gather and dual-L0C PV.
            @T.prim_func
            def main_decoupled_wave5(
                query: T.Tensor((rows, heads, dimension), "bfloat16"),
                swa: T.Tensor((storage, 8, 64), "int8"),
                swa_scales: T.Tensor((storage, 8), "float16"),
                long_kv: T.Tensor((compressed_capacity, 8, 64), "int8"),
                long_scales: T.Tensor((compressed_capacity, 8), "float16"),
                swa_indices: T.Tensor((rows, 128), "int32"),
                long_indices: T.Tensor((rows, long_selected), "int32"),
                sink: T.Tensor((heads,), "float32"),
                output: T.Tensor((rows, heads, dimension), "bfloat16"),
                kv_workspace: T.Tensor((rows, selected, dimension), "bfloat16"),
                mask_workspace: T.Tensor((rows, selected), "int32"),
                score_workspace: T.Tensor((rows, padded_heads, selected), "float32"),
                probability_workspace: T.Tensor((rows, padded_heads, selected), "bfloat16"),
                output_workspace: T.Tensor((rows, padded_heads, dimension), "float32"),
            ):
                with T.Kernel(grid_extent, is_npu=True) as (cid, vid):
                    T.reads(
                        query[0:rows, :, :],
                        swa[:, :, :],
                        swa_scales[:, :],
                        long_kv[:, :, :],
                        long_scales[:, :],
                        swa_indices[0:rows, :],
                        long_indices[0:rows, :],
                        sink[:],
                        kv_workspace[0:rows, :, :],
                        mask_workspace[0:rows, :],
                        score_workspace[0:rows, :, :],
                        probability_workspace[0:rows, :, :],
                        output_workspace[0:rows, :, :],
                    )
                    T.writes(
                        output[0:rows, :, :],
                        kv_workspace[0:rows, :, :],
                        mask_workspace[0:rows, :],
                        score_workspace[0:rows, :, :],
                        probability_workspace[0:rows, :, :],
                        output_workspace[0:rows, :, :],
                    )
                    base_row = cid * (rows // balanced_ctas) + T.min(cid, rows % balanced_ctas)
                    cnt = (rows // balanced_ctas) + T.if_then_else(
                        cid < (rows % balanced_ctas), 1, 0
                    )
                    if cnt > 0:
                        steps = cnt + 3
                        with T.Scope("C"):
                            query_l1 = T.alloc_L1((padded_heads, dimension), "bfloat16")
                            key_l1_0 = T.alloc_L1((tile_k, dimension), "bfloat16")
                            key_l1_1 = T.alloc_L1((tile_k, dimension), "bfloat16")
                            prob_l1 = T.alloc_L1((padded_heads, selected), "bfloat16")
                            if use_explicit_cube_pipe_h64:
                                out_acc = T.alloc_L0C((2, padded_heads, pv_tile_d), "float32")
                                sc_all = _contiguous_view(out_acc, (4, padded_heads, tile_k))
                                for s in T.serial(steps):
                                    if s >= 1:
                                        T.wait_cross_flag(1)
                                    if s >= 1 and s - 1 < cnt:
                                        r_qk = base_row + s - 1
                                        ws_qk = T.if_then_else(
                                            rows >= balanced_ctas * 2,
                                            cid * 2 + ((s - 1) % 2),
                                            r_qk,
                                        )
                                        T.copy(query[r_qk, :, :], query_l1)
                                        T.set_flag("MTE2", "MTE1", 1)
                                        T.copy(kv_workspace[r_qk, 0:tile_k, :], key_l1_0)
                                        T.set_flag("MTE2", "MTE1", 2)
                                        T.wait_flag("MTE2", "MTE1", 1)
                                        T.evaluate(_qk_load_q(query_l1, key_l1_0, out_acc))
                                        for sl in T.serial(n_slots):
                                            if sl + 1 < n_slots:
                                                if (sl + 1) % 2 == 0:
                                                    T.wait_flag("MTE1", "MTE2", 2)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_qk,
                                                            (sl + 1) * tile_k : (sl + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_0,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 2)
                                                else:
                                                    if sl >= 1:
                                                        T.wait_flag("MTE1", "MTE2", 3)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_qk,
                                                            (sl + 1) * tile_k : (sl + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_1,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 3)
                                            if sl % 2 == 0:
                                                if sl >= 2:
                                                    T.wait_flag("FIX", "M", 4)
                                                T.wait_flag("MTE2", "MTE1", 2)
                                                T.evaluate(
                                                    _qk_mma_res(query_l1, key_l1_0, out_acc, sl)
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 2)
                                                T.set_flag("M", "FIX", 4)
                                                T.wait_flag("M", "FIX", 4)
                                                T.copy(
                                                    sc_all[0, :, :],
                                                    score_workspace[
                                                        ws_qk, :, sl * tile_k : (sl + 1) * tile_k
                                                    ],
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("FIX", "M", 4)
                                            else:
                                                if sl >= 2:
                                                    T.wait_flag("FIX", "M", 5)
                                                T.wait_flag("MTE2", "MTE1", 3)
                                                T.evaluate(
                                                    _qk_mma_res(
                                                        query_l1, key_l1_1, out_acc, 65536 + sl
                                                    )
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 3)
                                                T.set_flag("M", "FIX", 5)
                                                T.wait_flag("M", "FIX", 5)
                                                T.copy(
                                                    sc_all[2, :, :],
                                                    score_workspace[
                                                        ws_qk, :, sl * tile_k : (sl + 1) * tile_k
                                                    ],
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("FIX", "M", 5)
                                        T.set_flag("FIX", "M", 6)
                                        T.wait_flag("FIX", "M", 6)
                                        T.set_flag("MTE1", "MTE2", 6)
                                        T.wait_flag("MTE1", "MTE2", 6)
                                    if s >= 3 and s - 3 < cnt:
                                        r_pv = base_row + s - 3
                                        ws_pv = T.if_then_else(
                                            rows >= balanced_ctas * 2,
                                            cid * 2 + ((s - 3) % 2),
                                            r_pv,
                                        )
                                        T.copy(probability_workspace[ws_pv, :heads, :], prob_l1)
                                        T.set_flag("MTE2", "MTE1", 1)
                                        T.copy(kv_workspace[r_pv, 0:tile_k, :], key_l1_0)
                                        T.set_flag("MTE2", "MTE1", 2)
                                        T.wait_flag("MTE2", "MTE1", 1)
                                        for k in T.serial(n_slots):
                                            if k + 1 < n_slots:
                                                if (k + 1) % 2 == 0:
                                                    T.wait_flag("MTE1", "MTE2", 2)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_pv,
                                                            (k + 1) * tile_k : (k + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_0,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 2)
                                                else:
                                                    if k >= 1:
                                                        T.wait_flag("MTE1", "MTE2", 3)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_pv,
                                                            (k + 1) * tile_k : (k + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_1,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 3)
                                            if k % 2 == 0:
                                                T.wait_flag("MTE2", "MTE1", 2)
                                                T.evaluate(
                                                    _pv_shared(prob_l1, key_l1_0, out_acc, k)
                                                )
                                                if k + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 2)
                                            else:
                                                T.wait_flag("MTE2", "MTE1", 3)
                                                T.evaluate(
                                                    _pv_shared(prob_l1, key_l1_1, out_acc, k)
                                                )
                                                if k + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 3)
                                        T.set_flag("MTE1", "MTE2", 6)
                                        T.wait_flag("MTE1", "MTE2", 6)
                                        T.set_flag("M", "FIX", 4)
                                        T.wait_flag("M", "FIX", 4)
                                        T.copy(out_acc[0, :, :], output[r_pv, :heads, 0:pv_tile_d])
                                        T.copy(
                                            out_acc[1, :, :],
                                            output[r_pv, :heads, pv_tile_d:dimension],
                                        )
                                        T.set_flag("FIX", "M", 4)
                                        T.wait_flag("FIX", "M", 4)
                                    if s + 1 < steps:
                                        T.set_cross_flag("FIX", 0)
                                T.pipe_barrier("ALL")
                            else:
                                out_acc_0 = T.alloc_L0C((padded_heads, pv_tile_d), "float32")
                                out_acc_1 = T.alloc_L0C((padded_heads, pv_tile_d), "float32")
                                sc0 = _contiguous_view(out_acc_0, (padded_heads, tile_k))
                                sc1 = _contiguous_view(out_acc_1, (padded_heads, tile_k))
                                for s in T.serial(steps):
                                    if s >= 1:
                                        T.wait_cross_flag(1)
                                    if s >= 1 and s - 1 < cnt:
                                        r_qk = base_row + s - 1
                                        ws_qk = T.if_then_else(
                                            rows >= balanced_ctas * 2,
                                            cid * 2 + ((s - 1) % 2),
                                            r_qk,
                                        )
                                        T.copy(query[r_qk, :, :], query_l1[:heads, :])
                                        T.set_flag("MTE2", "MTE1", 1)
                                        T.copy(kv_workspace[r_qk, 0:tile_k, :], key_l1_0)
                                        T.set_flag("MTE2", "MTE1", 2)
                                        T.wait_flag("MTE2", "MTE1", 1)
                                        for sl in T.serial(n_slots):
                                            if sl + 1 < n_slots:
                                                if (sl + 1) % 2 == 0:
                                                    T.wait_flag("MTE1", "MTE2", 2)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_qk,
                                                            (sl + 1) * tile_k : (sl + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_0,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 2)
                                                else:
                                                    if sl >= 1:
                                                        T.wait_flag("MTE1", "MTE2", 3)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_qk,
                                                            (sl + 1) * tile_k : (sl + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_1,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 3)
                                            if sl % 2 == 0:
                                                if sl >= 2:
                                                    T.wait_flag("FIX", "M", 4)
                                                T.wait_flag("MTE2", "MTE1", 2)
                                                T.evaluate(_qk_mma(query_l1, key_l1_0, sc0))
                                                if sl + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 2)
                                                T.set_flag("M", "FIX", 4)
                                                T.wait_flag("M", "FIX", 4)
                                                T.copy(
                                                    sc0,
                                                    score_workspace[
                                                        ws_qk, :, sl * tile_k : (sl + 1) * tile_k
                                                    ],
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("FIX", "M", 4)
                                            else:
                                                if sl >= 2:
                                                    T.wait_flag("FIX", "M", 5)
                                                T.wait_flag("MTE2", "MTE1", 3)
                                                T.evaluate(_qk_mma(query_l1, key_l1_1, sc1))
                                                if sl + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 3)
                                                T.set_flag("M", "FIX", 5)
                                                T.wait_flag("M", "FIX", 5)
                                                T.copy(
                                                    sc1,
                                                    score_workspace[
                                                        ws_qk, :, sl * tile_k : (sl + 1) * tile_k
                                                    ],
                                                )
                                                if sl + 2 < n_slots:
                                                    T.set_flag("FIX", "M", 5)
                                        T.set_flag("FIX", "M", 6)
                                        T.wait_flag("FIX", "M", 6)
                                        T.set_flag("MTE1", "MTE2", 6)
                                        T.wait_flag("MTE1", "MTE2", 6)
                                    if s >= 3 and s - 3 < cnt:
                                        r_pv = base_row + s - 3
                                        ws_pv = T.if_then_else(
                                            rows >= balanced_ctas * 2,
                                            cid * 2 + ((s - 3) % 2),
                                            r_pv,
                                        )
                                        T.copy(
                                            probability_workspace[ws_pv, :heads, :],
                                            prob_l1[:heads, :],
                                        )
                                        T.set_flag("MTE2", "MTE1", 1)
                                        T.copy(kv_workspace[r_pv, 0:tile_k, :], key_l1_0)
                                        T.set_flag("MTE2", "MTE1", 2)
                                        T.wait_flag("MTE2", "MTE1", 1)
                                        for k in T.serial(n_slots):
                                            if k + 1 < n_slots:
                                                if (k + 1) % 2 == 0:
                                                    T.wait_flag("MTE1", "MTE2", 2)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_pv,
                                                            (k + 1) * tile_k : (k + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_0,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 2)
                                                else:
                                                    if k >= 1:
                                                        T.wait_flag("MTE1", "MTE2", 3)
                                                    T.copy(
                                                        kv_workspace[
                                                            r_pv,
                                                            (k + 1) * tile_k : (k + 2) * tile_k,
                                                            :,
                                                        ],
                                                        key_l1_1,
                                                    )
                                                    T.set_flag("MTE2", "MTE1", 3)
                                            if k % 2 == 0:
                                                T.wait_flag("MTE2", "MTE1", 2)
                                                T.evaluate(
                                                    _pv_mma_dual(prob_l1, key_l1_0, out_acc_0, k, 0)
                                                )
                                                T.evaluate(
                                                    _pv_mma_dual(prob_l1, key_l1_0, out_acc_1, k, 1)
                                                )
                                                if k + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 2)
                                            else:
                                                T.wait_flag("MTE2", "MTE1", 3)
                                                T.evaluate(
                                                    _pv_mma_dual(prob_l1, key_l1_1, out_acc_0, k, 0)
                                                )
                                                T.evaluate(
                                                    _pv_mma_dual(prob_l1, key_l1_1, out_acc_1, k, 1)
                                                )
                                                if k + 2 < n_slots:
                                                    T.set_flag("MTE1", "MTE2", 3)
                                        T.set_flag("MTE1", "MTE2", 6)
                                        T.wait_flag("MTE1", "MTE2", 6)
                                        T.set_flag("M", "FIX", 4)
                                        T.wait_flag("M", "FIX", 4)
                                        T.copy(out_acc_0, output[r_pv, :heads, 0:pv_tile_d])
                                        T.copy(out_acc_1, output[r_pv, :heads, pv_tile_d:dimension])
                                        T.set_flag("FIX", "M", 4)
                                        T.wait_flag("FIX", "M", 4)
                                    if s + 1 < steps:
                                        T.set_cross_flag("FIX", 0)
                                T.pipe_barrier("ALL")
                        with T.Scope("V"):
                            q_pp = T.alloc_ub((2, dec_groups, 64), "int8")
                            zeros_pp = T.alloc_ub((2, dec_groups, 16), "int32")
                            decoded_pp = T.alloc_ub((2, dec_tile_slots, dimension), "bfloat16")
                            dec_grp_pp = _contiguous_view(decoded_pp, (2, dec_groups, 64))
                            half_values = T.alloc_ub((128, 64), "float16")
                            values = T.alloc_ub((128, 64), "float32")
                            broadcast = T.alloc_ub((128, 64), "float32")
                            hs_pp = T.alloc_ub((2, dec_groups, 1), "float16")
                            hs_flat_pp = _contiguous_view(hs_pp, (2, dec_groups))
                            scale = T.alloc_ub((128, 1), "float32")
                            contig_pp = T.alloc_ub((2, 8), "int32")
                            spkt_pp = T.alloc_ub((2, dec_tile_slots * 16), "float16")
                            my_idx = T.alloc_ub((half_produced,), "int32")
                            my_idx_f = T.alloc_ub((half_produced,), "float32")
                            my_flags = T.alloc_ub((half_produced,), "int32")
                            my_zeros = T.alloc_ub((half_produced,), "float32")
                            my_caps = T.alloc_ub((half_produced,), "float32")
                            my_mask0 = T.alloc_ub((half_produced // 8,), "uint8")
                            my_mask1 = T.alloc_ub((half_produced // 8,), "uint8")
                            scale_lanes = T.alloc_ub((dec_groups,), "float32")
                            scale_blocks = T.alloc_ub((dec_groups,), "float32")
                            scale_indices = T.alloc_ub((dec_groups,), "int32")
                            scale_addresses = T.alloc_ub((dec_groups,), "uint32")
                            sink_all = T.alloc_ub((heads,), "float32")
                            ids = T.alloc_ub((1, selected), "int32")
                            valid_f = T.alloc_ub((1, selected), "float32")
                            mask_sm = T.alloc_ub((softmax_heads * selected // 8,), "uint8")
                            maximum = T.alloc_ub((softmax_heads, 1), "float32")
                            denominator = T.alloc_ub((softmax_heads, 1), "float32")
                            sink_value = T.alloc_ub((softmax_heads, 1), "float32")
                            x_sm = _contiguous_view(values, (softmax_heads, selected))
                            expanded_sm = _contiguous_view(broadcast, (softmax_heads, selected))
                            prob_pp = _contiguous_view(decoded_pp, (2, softmax_heads, selected))

                            T.reinterpretcast(q_pp, zeros_pp, "int8_t")
                            T.copy(sink[:], sink_all[:])
                            T.tile.fill(my_zeros, 0.0)
                            if need_long_gather:
                                T.tile.fill(my_caps, T.float32(float(compressed_capacity)))
                                if vid == 0:
                                    T.tile.fill(my_caps[0:128], T.float32(float(capacity)))
                            else:
                                T.tile.fill(my_caps, T.float32(float(capacity)))
                            T.tile.createvecindex(scale_lanes, 0.0)
                            T.pipe_barrier("V")
                            T.tile.mul(scale_blocks, scale_lanes, 0.125)
                            T.pipe_barrier("V")
                            T.tile.cast(scale_indices, scale_blocks, "CAST_FLOOR", dec_groups)
                            T.pipe_barrier("V")
                            T.tile.cast(scale_blocks, scale_indices, "CAST_NONE", dec_groups)
                            T.pipe_barrier("V")
                            T.tile.mul(scale_blocks, scale_blocks, 8.0)
                            T.pipe_barrier("V")
                            T.tile.add(scale_lanes, scale_lanes, scale_blocks)
                            T.pipe_barrier("V")
                            T.tile.mul(scale_lanes, scale_lanes, 2.0)
                            T.pipe_barrier("V")
                            T.tile.cast(scale_indices, scale_lanes, "CAST_RINT", dec_groups)
                            T.pipe_barrier("V")
                            T.reinterpretcast(scale_addresses, scale_indices, "uint32_t")
                            T.set_flag("MTE2", "V", 0)
                            T.wait_flag("MTE2", "V", 0)
                            T.set_flag("MTE2", "S", 0)
                            T.wait_flag("MTE2", "S", 0)

                            flat_swa = _contiguous_view(swa, (storage * 8, 64))
                            flat_scales = _contiguous_view(swa_scales, (storage * 8,))
                            flat_long = _contiguous_view(long_kv, (compressed_capacity * 8, 64))
                            flat_long_scales = _contiguous_view(
                                long_scales, (compressed_capacity * 8,)
                            )
                            n_parts = half_produced // dec_tile_slots

                            for s in T.serial(steps):
                                if s >= 1:
                                    T.wait_cross_flag(0)
                                if s < cnt:
                                    r_g = base_row + s
                                    if need_long_gather:
                                        if vid == 0:
                                            T.copy(swa_indices[r_g, 0:128], my_idx[0:128])
                                            T.copy(long_indices[r_g, 0:192], my_idx[128:320])
                                        else:
                                            T.copy(long_indices[r_g, 192:512], my_idx[0:320])
                                    else:
                                        T.copy(
                                            swa_indices[r_g, vid * 64 : (vid + 1) * 64],
                                            my_idx[0:64],
                                        )
                                    T.set_flag("MTE2", "S", 5)
                                    T.set_flag("MTE2", "V", 5)
                                    T.wait_flag("MTE2", "V", 5)
                                    T.tile.cast(my_idx_f, my_idx, "CAST_NONE", half_produced)
                                    T.pipe_barrier("V")
                                    T.tile.compare(my_mask0, my_idx_f, 0.0, "GE")
                                    T.pipe_barrier("V")
                                    T.tile.compare(my_mask1, my_idx_f, my_caps, "LT")
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        my_idx_f,
                                        my_mask0,
                                        my_zeros,
                                        -1.0,
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.select(
                                        my_idx_f,
                                        my_mask1,
                                        my_idx_f,
                                        -1.0,
                                        "VSEL_TENSOR_SCALAR_MODE",
                                    )
                                    T.pipe_barrier("V")
                                    T.tile.cast(my_flags, my_idx_f, "CAST_RINT", half_produced)
                                    T.set_flag("V", "MTE3", 7)
                                    T.wait_flag("V", "MTE3", 7)
                                    T.copy(
                                        my_flags,
                                        mask_workspace[
                                            r_g, vid * half_produced : (vid + 1) * half_produced
                                        ],
                                    )
                                    T.wait_flag("MTE2", "S", 5)

                                    for p in T.serial(n_parts + 1):
                                        if p < n_parts:
                                            b = p % 2
                                            pf_first = vid * half_produced + p * dec_tile_slots
                                            idx_off = p * dec_tile_slots
                                            if p >= 2:
                                                if b == 0:
                                                    T.wait_flag("V", "MTE2", 0)
                                                else:
                                                    T.wait_flag("V", "MTE2", 1)
                                            if need_long_gather:
                                                if pf_first < 128:
                                                    _gather_swa_hoisted_pp(
                                                        swa,
                                                        flat_swa,
                                                        flat_scales,
                                                        my_idx,
                                                        q_pp,
                                                        zeros_pp,
                                                        hs_pp,
                                                        hs_flat_pp,
                                                        contig_pp,
                                                        spkt_pp,
                                                        idx_off,
                                                        b,
                                                    )
                                                else:
                                                    _gather_long_hoisted_pp(
                                                        long_kv,
                                                        flat_long,
                                                        flat_long_scales,
                                                        my_idx,
                                                        q_pp,
                                                        zeros_pp,
                                                        hs_pp,
                                                        hs_flat_pp,
                                                        contig_pp,
                                                        spkt_pp,
                                                        idx_off,
                                                        b,
                                                    )
                                            else:
                                                _gather_swa_hoisted_pp(
                                                    swa,
                                                    flat_swa,
                                                    flat_scales,
                                                    my_idx,
                                                    q_pp,
                                                    zeros_pp,
                                                    hs_pp,
                                                    hs_flat_pp,
                                                    contig_pp,
                                                    spkt_pp,
                                                    idx_off,
                                                    b,
                                                )
                                            if b == 0:
                                                T.set_flag("MTE2", "V", 0)
                                            else:
                                                T.set_flag("MTE2", "V", 1)
                                        if p >= 1:
                                            db = (p - 1) % 2
                                            dec_first = (
                                                vid * half_produced + (p - 1) * dec_tile_slots
                                            )
                                            if p >= 3:
                                                if db == 0:
                                                    T.wait_flag("MTE3", "V", 4)
                                                else:
                                                    T.wait_flag("MTE3", "V", 5)
                                            if db == 0:
                                                T.wait_flag("MTE2", "V", 0)
                                            else:
                                                T.wait_flag("MTE2", "V", 1)
                                            if contig_pp[db, 0] == 0:
                                                T.tile.gather(
                                                    hs_flat_pp[db, :],
                                                    spkt_pp[db, :],
                                                    scale_addresses,
                                                    0,
                                                )
                                                T.pipe_barrier("V")
                                            _decode_128_pp(
                                                q_pp,
                                                half_values,
                                                values,
                                                hs_pp,
                                                scale,
                                                broadcast,
                                                dec_grp_pp,
                                                db,
                                            )
                                            if p + 1 < n_parts:
                                                if db == 0:
                                                    T.set_flag("V", "MTE2", 0)
                                                else:
                                                    T.set_flag("V", "MTE2", 1)
                                            if db == 0:
                                                T.set_flag("V", "MTE3", 4)
                                                T.wait_flag("V", "MTE3", 4)
                                            else:
                                                T.set_flag("V", "MTE3", 5)
                                                T.wait_flag("V", "MTE3", 5)
                                            T.copy(
                                                decoded_pp[db, :, :],
                                                kv_workspace[
                                                    r_g, dec_first : dec_first + dec_tile_slots, :
                                                ],
                                            )
                                            if p + 1 < n_parts:
                                                if db == 0:
                                                    T.set_flag("MTE3", "V", 4)
                                                else:
                                                    T.set_flag("MTE3", "V", 5)
                                    T.set_flag("V", "MTE2", 7)
                                    T.wait_flag("V", "MTE2", 7)
                                    T.set_flag("MTE3", "V", 7)
                                    T.wait_flag("MTE3", "V", 7)
                                if s >= 2 and s - 2 < cnt:
                                    r_sm = base_row + s - 2
                                    ws_sm = T.if_then_else(
                                        rows >= balanced_ctas * 2,
                                        cid * 2 + ((s - 2) % 2),
                                        r_sm,
                                    )
                                    T.copy(mask_workspace[r_sm, :], ids)
                                    T.set_flag("MTE2", "V", 6)
                                    T.wait_flag("MTE2", "V", 6)
                                    T.tile.cast(valid_f, ids, "CAST_NONE", selected)
                                    T.pipe_barrier("V")
                                    T.tile.broadcast(expanded_sm, valid_f)
                                    T.pipe_barrier("V")
                                    T.tile.compare(mask_sm, expanded_sm, -1.0, "GT")
                                    T.pipe_barrier("V")
                                    for lane in T.serial(half_heads // softmax_heads):
                                        head = vid * half_heads + lane * softmax_heads
                                        pbuf = lane % 2
                                        T.copy(
                                            score_workspace[ws_sm, head : head + softmax_heads, :],
                                            x_sm,
                                        )
                                        T.set_flag("MTE2", "V", 6)
                                        for h_i in T.unroll(softmax_heads):
                                            sink_value[h_i, 0] = sink_all[head + h_i]
                                        T.set_flag("S", "V", 6)
                                        T.wait_flag("MTE2", "V", 6)
                                        T.tile.mul(x_sm, x_sm, dimension**-0.5)
                                        T.pipe_barrier("V")
                                        T.tile.select(
                                            x_sm,
                                            mask_sm,
                                            x_sm,
                                            -T.infinity("float32"),
                                            "VSEL_TENSOR_SCALAR_MODE",
                                        )
                                        T.pipe_barrier("V")
                                        T.reduce_max(x_sm, maximum, dim=1)
                                        T.wait_flag("S", "V", 6)
                                        T.pipe_barrier("V")
                                        T.tile.max(maximum, maximum, sink_value)
                                        T.pipe_barrier("V")
                                        T.tile.broadcast(expanded_sm, maximum)
                                        T.pipe_barrier("V")
                                        T.tile.sub(x_sm, x_sm, expanded_sm)
                                        T.pipe_barrier("V")
                                        T.tile.exp(x_sm, x_sm)
                                        T.pipe_barrier("V")
                                        T.reduce_sum(x_sm, denominator, dim=1)
                                        T.tile.sub(sink_value, sink_value, maximum)
                                        T.pipe_barrier("V")
                                        T.tile.exp(sink_value, sink_value)
                                        T.pipe_barrier("V")
                                        T.tile.add(denominator, denominator, sink_value)
                                        T.pipe_barrier("V")
                                        T.tile.broadcast(expanded_sm, denominator)
                                        T.pipe_barrier("V")
                                        T.tile.div(x_sm, x_sm, expanded_sm)
                                        T.pipe_barrier("V")
                                        if lane >= 2:
                                            if pbuf == 0:
                                                T.wait_flag("MTE3", "V", 2)
                                            else:
                                                T.wait_flag("MTE3", "V", 3)
                                        T.tile.cast(
                                            prob_pp[pbuf, :, :],
                                            x_sm,
                                            "CAST_RINT",
                                            softmax_heads * selected,
                                        )
                                        T.set_flag("V", "MTE2", 6)
                                        T.wait_flag("V", "MTE2", 6)
                                        if pbuf == 0:
                                            T.set_flag("V", "MTE3", 2)
                                            T.wait_flag("V", "MTE3", 2)
                                        else:
                                            T.set_flag("V", "MTE3", 3)
                                            T.wait_flag("V", "MTE3", 3)
                                        T.copy(
                                            prob_pp[pbuf, :, :],
                                            probability_workspace[
                                                ws_sm, head : head + softmax_heads, :
                                            ],
                                        )
                                        if lane + 2 < half_heads // softmax_heads:
                                            if pbuf == 0:
                                                T.set_flag("MTE3", "V", 2)
                                            else:
                                                T.set_flag("MTE3", "V", 3)
                                    T.set_flag("MTE3", "V", 7)
                                    T.wait_flag("MTE3", "V", 7)
                                if s + 1 < steps:
                                    T.set_cross_flag("MTE3", 1)
                            T.pipe_barrier("ALL")

            return (
                main_decoupled_wave5.with_attr("orinfer.coupled_resources", True)
                .with_attr("orinfer.explicit_cross_sync", True)
                .with_attr("orinfer.explicit_sync", True)
                .with_attr("orinfer.linear_allocation", True)
                .with_attr(
                    "orinfer.component_sources",
                    [
                        "kernels/ascend/kv_int8.py",
                        "kernels/ascend/attention_cube.py",
                        "kernels/ascend/include/cube_gemm.h",
                    ],
                )
            )

        # Row-level fused Cube/Vector kernel for heads=8 (grid=rows, matching owner_work={'op':'rows'})
        # with long-QK/SWA-gather overlap, 2-buf async gather, and single-pass dual-L0C PV.
        @T.prim_func
        def main_row_wave5(
            query: T.Tensor((rows, heads, dimension), "bfloat16"),
            swa: T.Tensor((storage, 8, 64), "int8"),
            swa_scales: T.Tensor((storage, 8), "float16"),
            long_kv: T.Tensor((compressed_capacity, 8, 64), "int8"),
            long_scales: T.Tensor((compressed_capacity, 8), "float16"),
            swa_indices: T.Tensor((rows, 128), "int32"),
            long_indices: T.Tensor((rows, long_selected), "int32"),
            sink: T.Tensor((heads,), "float32"),
            output: T.Tensor((rows, heads, dimension), "bfloat16"),
            kv_workspace: T.Tensor((rows, selected, dimension), "bfloat16"),
            mask_workspace: T.Tensor((rows, selected), "int32"),
            score_workspace: T.Tensor((rows, padded_heads, selected), "float32"),
            probability_workspace: T.Tensor((rows, padded_heads, selected), "bfloat16"),
            output_workspace: T.Tensor((rows, padded_heads, dimension), "float32"),
        ):
            with T.Kernel(rows, is_npu=True) as (cid, vid):
                T.reads(
                    query[0:rows, :, :],
                    swa[:, :, :],
                    swa_scales[:, :],
                    long_kv[:, :, :],
                    long_scales[:, :],
                    swa_indices[0:rows, :],
                    long_indices[0:rows, :],
                    sink[:],
                    kv_workspace[0:rows, :, :],
                    mask_workspace[0:rows, :],
                    score_workspace[0:rows, :, :],
                    probability_workspace[0:rows, :, :],
                    output_workspace[0:rows, :, :],
                )
                T.writes(
                    output[0:rows, :, :],
                    kv_workspace[0:rows, :, :],
                    mask_workspace[0:rows, :],
                    score_workspace[0:rows, :, :],
                    probability_workspace[0:rows, :, :],
                    output_workspace[0:rows, :, :],
                )
                with T.Scope("C"):
                    query_l1 = T.alloc_L1((padded_heads, dimension), "bfloat16")
                    key_l1_0 = T.alloc_L1((tile_k, dimension), "bfloat16")
                    key_l1_1 = T.alloc_L1((tile_k, dimension), "bfloat16")
                    prob_l1 = T.alloc_L1((padded_heads, selected), "bfloat16")
                    out_acc_0 = T.alloc_L0C((padded_heads, pv_tile_d), "float32")
                    out_acc_1 = T.alloc_L0C((padded_heads, pv_tile_d), "float32")
                    sc0 = _contiguous_view(out_acc_0, (padded_heads, tile_k))
                    sc1 = _contiguous_view(out_acc_1, (padded_heads, tile_k))

                    T.copy(query[cid, :, :], query_l1[:heads, :])
                    T.set_flag("MTE2", "MTE1", 1)
                    if overlap_reuse:
                        T.copy(kv_workspace[cid, tile_k : 2 * tile_k, :], key_l1_0)
                        T.set_flag("MTE2", "MTE1", 2)
                        T.wait_flag("MTE2", "MTE1", 1)
                        for idx in T.serial(n_slots - 1):
                            sl = idx + 1
                            if idx + 1 < n_slots - 1:
                                if (idx + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        kv_workspace[cid, (sl + 1) * tile_k : (sl + 2) * tile_k, :],
                                        key_l1_0,
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if idx >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        kv_workspace[cid, (sl + 1) * tile_k : (sl + 2) * tile_k, :],
                                        key_l1_1,
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if idx % 2 == 0:
                                if idx >= 2:
                                    T.wait_flag("FIX", "M", 4)
                                T.wait_flag("MTE2", "MTE1", 2)
                                T.evaluate(_qk_mma(query_l1, key_l1_0, sc0))
                                if idx + 2 < n_slots - 1:
                                    T.set_flag("MTE1", "MTE2", 2)
                                T.set_flag("M", "FIX", 4)
                                T.wait_flag("M", "FIX", 4)
                                T.copy(
                                    sc0,
                                    score_workspace[cid, :, sl * tile_k : (sl + 1) * tile_k],
                                )
                                if idx + 2 < n_slots - 1:
                                    T.set_flag("FIX", "M", 4)
                            else:
                                if idx >= 2:
                                    T.wait_flag("FIX", "M", 5)
                                T.wait_flag("MTE2", "MTE1", 3)
                                T.evaluate(_qk_mma(query_l1, key_l1_1, sc1))
                                if idx + 2 < n_slots - 1:
                                    T.set_flag("MTE1", "MTE2", 3)
                                T.set_flag("M", "FIX", 5)
                                T.wait_flag("M", "FIX", 5)
                                T.copy(
                                    sc1,
                                    score_workspace[cid, :, sl * tile_k : (sl + 1) * tile_k],
                                )
                                if idx + 2 < n_slots - 1:
                                    T.set_flag("FIX", "M", 5)
                        T.set_flag("MTE1", "MTE2", 6)
                        T.wait_flag("MTE1", "MTE2", 6)
                        T.set_flag("FIX", "M", 6)
                        T.wait_flag("FIX", "M", 6)
                        T.wait_cross_flag(0)
                        T.copy(kv_workspace[cid, 0:tile_k, :], key_l1_0)
                        T.set_flag("MTE2", "MTE1", 2)
                        T.wait_flag("MTE2", "MTE1", 2)
                        T.evaluate(_qk_mma(query_l1, key_l1_0, sc0))
                        T.set_flag("M", "FIX", 4)
                        T.wait_flag("M", "FIX", 4)
                        T.copy(sc0, score_workspace[cid, :, 0:tile_k])
                        T.set_flag("FIX", "M", 6)
                        T.wait_flag("FIX", "M", 6)
                        T.set_flag("MTE1", "MTE2", 6)
                        T.wait_flag("MTE1", "MTE2", 6)
                    else:
                        T.wait_cross_flag(0)
                        T.copy(kv_workspace[cid, 0:tile_k, :], key_l1_0)
                        T.set_flag("MTE2", "MTE1", 2)
                        T.wait_flag("MTE2", "MTE1", 1)
                        for sl in T.serial(n_slots):
                            if sl + 1 < n_slots:
                                if (sl + 1) % 2 == 0:
                                    T.wait_flag("MTE1", "MTE2", 2)
                                    T.copy(
                                        kv_workspace[cid, (sl + 1) * tile_k : (sl + 2) * tile_k, :],
                                        key_l1_0,
                                    )
                                    T.set_flag("MTE2", "MTE1", 2)
                                else:
                                    if sl >= 1:
                                        T.wait_flag("MTE1", "MTE2", 3)
                                    T.copy(
                                        kv_workspace[cid, (sl + 1) * tile_k : (sl + 2) * tile_k, :],
                                        key_l1_1,
                                    )
                                    T.set_flag("MTE2", "MTE1", 3)
                            if sl % 2 == 0:
                                if sl >= 2:
                                    T.wait_flag("FIX", "M", 4)
                                T.wait_flag("MTE2", "MTE1", 2)
                                T.evaluate(_qk_mma(query_l1, key_l1_0, sc0))
                                if sl + 2 < n_slots:
                                    T.set_flag("MTE1", "MTE2", 2)
                                T.set_flag("M", "FIX", 4)
                                T.wait_flag("M", "FIX", 4)
                                T.copy(
                                    sc0,
                                    score_workspace[cid, :, sl * tile_k : (sl + 1) * tile_k],
                                )
                                if sl + 2 < n_slots:
                                    T.set_flag("FIX", "M", 4)
                            else:
                                if sl >= 2:
                                    T.wait_flag("FIX", "M", 5)
                                T.wait_flag("MTE2", "MTE1", 3)
                                T.evaluate(_qk_mma(query_l1, key_l1_1, sc1))
                                if sl + 2 < n_slots:
                                    T.set_flag("MTE1", "MTE2", 3)
                                T.set_flag("M", "FIX", 5)
                                T.wait_flag("M", "FIX", 5)
                                T.copy(
                                    sc1,
                                    score_workspace[cid, :, sl * tile_k : (sl + 1) * tile_k],
                                )
                                if sl + 2 < n_slots:
                                    T.set_flag("FIX", "M", 5)
                        T.set_flag("FIX", "M", 6)
                        T.wait_flag("FIX", "M", 6)
                        T.set_flag("MTE1", "MTE2", 6)
                        T.wait_flag("MTE1", "MTE2", 6)
                    T.set_cross_flag("FIX", 1)
                    if not (overlap_reuse or n_slots == 1):
                        T.copy(kv_workspace[cid, 0:tile_k, :], key_l1_0)
                    T.set_flag("MTE2", "MTE1", 2)
                    T.wait_cross_flag(2)
                    T.copy(probability_workspace[cid, :heads, :], prob_l1[:heads, :])
                    T.set_flag("MTE2", "MTE1", 1)
                    T.wait_flag("MTE2", "MTE1", 1)
                    for k in T.serial(n_slots):
                        if k + 1 < n_slots:
                            if (k + 1) % 2 == 0:
                                T.wait_flag("MTE1", "MTE2", 2)
                                T.copy(
                                    kv_workspace[cid, (k + 1) * tile_k : (k + 2) * tile_k, :],
                                    key_l1_0,
                                )
                                T.set_flag("MTE2", "MTE1", 2)
                            else:
                                if k >= 1:
                                    T.wait_flag("MTE1", "MTE2", 3)
                                T.copy(
                                    kv_workspace[cid, (k + 1) * tile_k : (k + 2) * tile_k, :],
                                    key_l1_1,
                                )
                                T.set_flag("MTE2", "MTE1", 3)
                        if k % 2 == 0:
                            T.wait_flag("MTE2", "MTE1", 2)
                            T.evaluate(_pv_mma_dual(prob_l1, key_l1_0, out_acc_0, k, 0))
                            T.evaluate(_pv_mma_dual(prob_l1, key_l1_0, out_acc_1, k, 1))
                            if k + 2 < n_slots:
                                T.set_flag("MTE1", "MTE2", 2)
                        else:
                            T.wait_flag("MTE2", "MTE1", 3)
                            T.evaluate(_pv_mma_dual(prob_l1, key_l1_1, out_acc_0, k, 0))
                            T.evaluate(_pv_mma_dual(prob_l1, key_l1_1, out_acc_1, k, 1))
                            if k + 2 < n_slots:
                                T.set_flag("MTE1", "MTE2", 3)
                    T.set_flag("MTE1", "MTE2", 6)
                    T.wait_flag("MTE1", "MTE2", 6)
                    T.set_flag("M", "FIX", 4)
                    T.wait_flag("M", "FIX", 4)
                    T.copy(out_acc_0, output[cid, :heads, 0:pv_tile_d])
                    T.copy(out_acc_1, output[cid, :heads, pv_tile_d:dimension])
                    T.pipe_barrier("ALL")
                with T.Scope("V"):
                    q_pp = T.alloc_ub((2, dec_groups, 64), "int8")
                    zeros_pp = T.alloc_ub((2, dec_groups, 16), "int32")
                    decoded_pp = T.alloc_ub((2, dec_tile_slots, dimension), "bfloat16")
                    dec_grp_pp = _contiguous_view(decoded_pp, (2, dec_groups, 64))
                    half_values = T.alloc_ub((128, 64), "float16")
                    values = T.alloc_ub((128, 64), "float32")
                    broadcast = T.alloc_ub((128, 64), "float32")
                    hs_pp = T.alloc_ub((2, dec_groups, 1), "float16")
                    hs_flat_pp = _contiguous_view(hs_pp, (2, dec_groups))
                    scale = T.alloc_ub((128, 1), "float32")
                    contig_pp = T.alloc_ub((2, 8), "int32")
                    spkt_pp = T.alloc_ub((2, dec_tile_slots * 16), "float16")
                    my_idx = T.alloc_ub((half_produced,), "int32")
                    my_idx_f = T.alloc_ub((half_produced,), "float32")
                    my_flags = T.alloc_ub((half_produced,), "int32")
                    my_zeros = T.alloc_ub((half_produced,), "float32")
                    my_caps = T.alloc_ub((half_produced,), "float32")
                    my_mask0 = T.alloc_ub((half_produced // 8,), "uint8")
                    my_mask1 = T.alloc_ub((half_produced // 8,), "uint8")
                    scale_lanes = T.alloc_ub((dec_groups,), "float32")
                    scale_blocks = T.alloc_ub((dec_groups,), "float32")
                    scale_indices = T.alloc_ub((dec_groups,), "int32")
                    scale_addresses = T.alloc_ub((dec_groups,), "uint32")
                    sink_all = T.alloc_ub((heads,), "float32")
                    ids = T.alloc_ub((1, selected), "int32")
                    valid_f = T.alloc_ub((1, selected), "float32")
                    mask_sm = T.alloc_ub((softmax_heads * selected // 8,), "uint8")
                    maximum = T.alloc_ub((softmax_heads, 1), "float32")
                    denominator = T.alloc_ub((softmax_heads, 1), "float32")
                    sink_value = T.alloc_ub((softmax_heads, 1), "float32")
                    x_sm = _contiguous_view(values, (softmax_heads, selected))
                    expanded_sm = _contiguous_view(broadcast, (softmax_heads, selected))
                    prob_pp = _contiguous_view(decoded_pp, (2, softmax_heads, selected))

                    T.reinterpretcast(q_pp, zeros_pp, "int8_t")
                    T.copy(sink[:], sink_all[:])
                    if need_long_gather:
                        if vid == 0:
                            T.copy(swa_indices[cid, 0:128], my_idx[0:128])
                            T.copy(long_indices[cid, 0:192], my_idx[128:320])
                        else:
                            T.copy(long_indices[cid, 192:512], my_idx[0:320])
                    else:
                        T.copy(swa_indices[cid, vid * 64 : (vid + 1) * 64], my_idx[0:64])
                    T.set_flag("MTE2", "S", 5)
                    T.set_flag("MTE2", "V", 5)

                    T.tile.fill(my_zeros, 0.0)
                    if need_long_gather:
                        T.tile.fill(my_caps, T.float32(float(compressed_capacity)))
                        if vid == 0:
                            T.tile.fill(my_caps[0:128], T.float32(float(capacity)))
                    else:
                        T.tile.fill(my_caps, T.float32(float(capacity)))
                    T.tile.createvecindex(scale_lanes, 0.0)
                    T.pipe_barrier("V")
                    T.tile.mul(scale_blocks, scale_lanes, 0.125)
                    T.pipe_barrier("V")
                    T.tile.cast(scale_indices, scale_blocks, "CAST_FLOOR", dec_groups)
                    T.pipe_barrier("V")
                    T.tile.cast(scale_blocks, scale_indices, "CAST_NONE", dec_groups)
                    T.pipe_barrier("V")
                    T.tile.mul(scale_blocks, scale_blocks, 8.0)
                    T.pipe_barrier("V")
                    T.tile.add(scale_lanes, scale_lanes, scale_blocks)
                    T.pipe_barrier("V")
                    T.tile.mul(scale_lanes, scale_lanes, 2.0)
                    T.pipe_barrier("V")
                    T.tile.cast(scale_indices, scale_lanes, "CAST_RINT", dec_groups)
                    T.pipe_barrier("V")
                    T.reinterpretcast(scale_addresses, scale_indices, "uint32_t")

                    T.wait_flag("MTE2", "V", 5)
                    T.tile.cast(my_idx_f, my_idx, "CAST_NONE", half_produced)
                    T.pipe_barrier("V")
                    T.tile.compare(my_mask0, my_idx_f, 0.0, "GE")
                    T.pipe_barrier("V")
                    T.tile.compare(my_mask1, my_idx_f, my_caps, "LT")
                    T.pipe_barrier("V")
                    T.tile.select(
                        my_idx_f,
                        my_mask0,
                        my_zeros,
                        -1.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.pipe_barrier("V")
                    T.tile.select(
                        my_idx_f,
                        my_mask1,
                        my_idx_f,
                        -1.0,
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.pipe_barrier("V")
                    T.tile.cast(my_flags, my_idx_f, "CAST_RINT", half_produced)
                    T.set_flag("V", "MTE3", 7)
                    T.wait_flag("V", "MTE3", 7)
                    T.copy(
                        my_flags,
                        mask_workspace[cid, vid * half_produced : (vid + 1) * half_produced],
                    )
                    T.wait_flag("MTE2", "S", 5)

                    flat_swa = _contiguous_view(swa, (storage * 8, 64))
                    flat_scales = _contiguous_view(swa_scales, (storage * 8,))
                    flat_long = _contiguous_view(long_kv, (compressed_capacity * 8, 64))
                    flat_long_scales = _contiguous_view(long_scales, (compressed_capacity * 8,))
                    n_parts = half_produced // dec_tile_slots

                    for p in T.serial(n_parts + 1):
                        if p < n_parts:
                            b = p % 2
                            pf_first = vid * half_produced + p * dec_tile_slots
                            idx_off = p * dec_tile_slots
                            if p >= 2:
                                if b == 0:
                                    T.wait_flag("V", "MTE2", 0)
                                else:
                                    T.wait_flag("V", "MTE2", 1)
                            if need_long_gather:
                                if pf_first < 128:
                                    _gather_swa_hoisted_pp(
                                        swa,
                                        flat_swa,
                                        flat_scales,
                                        my_idx,
                                        q_pp,
                                        zeros_pp,
                                        hs_pp,
                                        hs_flat_pp,
                                        contig_pp,
                                        spkt_pp,
                                        idx_off,
                                        b,
                                    )
                                else:
                                    _gather_long_hoisted_pp(
                                        long_kv,
                                        flat_long,
                                        flat_long_scales,
                                        my_idx,
                                        q_pp,
                                        zeros_pp,
                                        hs_pp,
                                        hs_flat_pp,
                                        contig_pp,
                                        spkt_pp,
                                        idx_off,
                                        b,
                                    )
                            else:
                                _gather_swa_hoisted_pp(
                                    swa,
                                    flat_swa,
                                    flat_scales,
                                    my_idx,
                                    q_pp,
                                    zeros_pp,
                                    hs_pp,
                                    hs_flat_pp,
                                    contig_pp,
                                    spkt_pp,
                                    idx_off,
                                    b,
                                )
                            if b == 0:
                                T.set_flag("MTE2", "V", 0)
                            else:
                                T.set_flag("MTE2", "V", 1)
                        if p >= 1:
                            db = (p - 1) % 2
                            dec_first = vid * half_produced + (p - 1) * dec_tile_slots
                            if p >= 3:
                                if db == 0:
                                    T.wait_flag("MTE3", "V", 4)
                                else:
                                    T.wait_flag("MTE3", "V", 5)
                            if db == 0:
                                T.wait_flag("MTE2", "V", 0)
                            else:
                                T.wait_flag("MTE2", "V", 1)
                            if contig_pp[db, 0] == 0:
                                T.tile.gather(
                                    hs_flat_pp[db, :],
                                    spkt_pp[db, :],
                                    scale_addresses,
                                    0,
                                )
                                T.pipe_barrier("V")
                            _decode_128_pp(
                                q_pp,
                                half_values,
                                values,
                                hs_pp,
                                scale,
                                broadcast,
                                dec_grp_pp,
                                db,
                            )
                            if p + 1 < n_parts:
                                if db == 0:
                                    T.set_flag("V", "MTE2", 0)
                                else:
                                    T.set_flag("V", "MTE2", 1)
                            if db == 0:
                                T.set_flag("V", "MTE3", 4)
                                T.wait_flag("V", "MTE3", 4)
                            else:
                                T.set_flag("V", "MTE3", 5)
                                T.wait_flag("V", "MTE3", 5)
                            T.copy(
                                decoded_pp[db, :, :],
                                kv_workspace[cid, dec_first : dec_first + dec_tile_slots, :],
                            )
                            if p + 1 < n_parts:
                                if db == 0:
                                    T.set_flag("MTE3", "V", 4)
                                else:
                                    T.set_flag("MTE3", "V", 5)
                    T.set_cross_flag("MTE3", 0)
                    T.set_flag("V", "MTE2", 7)
                    T.wait_flag("V", "MTE2", 7)
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

                    head = vid * half_heads
                    for h_i in T.unroll(softmax_heads):
                        sink_value[h_i, 0] = sink_all[head + h_i]
                    T.set_flag("S", "V", 6)

                    # Wait for Cube QK (which also synchronizes both AIVs' mask_workspace writes).
                    T.wait_cross_flag(1)
                    T.copy(mask_workspace[cid, :], ids)
                    T.copy(score_workspace[cid, head : head + softmax_heads, :], x_sm)
                    T.set_flag("MTE2", "V", 6)
                    T.wait_flag("MTE2", "V", 6)
                    T.tile.cast(valid_f, ids, "CAST_NONE", selected)
                    T.tile.mul(x_sm, x_sm, dimension**-0.5)
                    T.pipe_barrier("V")
                    T.tile.broadcast(expanded_sm, valid_f)
                    T.pipe_barrier("V")
                    T.tile.compare(mask_sm, expanded_sm, -1.0, "GT")
                    T.pipe_barrier("V")
                    T.tile.select(
                        x_sm,
                        mask_sm,
                        x_sm,
                        -T.infinity("float32"),
                        "VSEL_TENSOR_SCALAR_MODE",
                    )
                    T.pipe_barrier("V")
                    T.reduce_max(x_sm, maximum, dim=1)
                    T.wait_flag("S", "V", 6)
                    T.pipe_barrier("V")
                    T.tile.max(maximum, maximum, sink_value)
                    T.pipe_barrier("V")
                    T.tile.broadcast(expanded_sm, maximum)
                    T.pipe_barrier("V")
                    T.tile.sub(x_sm, x_sm, expanded_sm)
                    T.pipe_barrier("V")
                    T.tile.exp(x_sm, x_sm)
                    T.pipe_barrier("V")
                    T.reduce_sum(x_sm, denominator, dim=1)
                    T.tile.sub(sink_value, sink_value, maximum)
                    T.pipe_barrier("V")
                    T.tile.exp(sink_value, sink_value)
                    T.pipe_barrier("V")
                    T.tile.add(denominator, denominator, sink_value)
                    T.pipe_barrier("V")
                    T.tile.broadcast(expanded_sm, denominator)
                    T.pipe_barrier("V")
                    T.tile.div(x_sm, x_sm, expanded_sm)
                    T.pipe_barrier("V")
                    T.tile.cast(prob_pp[0, :, :], x_sm, "CAST_RINT", softmax_heads * selected)
                    T.set_flag("V", "MTE3", 2)
                    T.wait_flag("V", "MTE3", 2)
                    T.copy(
                        prob_pp[0, :, :],
                        probability_workspace[cid, head : head + softmax_heads, :],
                    )
                    T.set_cross_flag("MTE3", 2)
                    T.pipe_barrier("ALL")

        return (
            main_row_wave5.with_attr("orinfer.coupled_resources", True)
            .with_attr("orinfer.explicit_cross_sync", True)
            .with_attr("orinfer.explicit_sync", True)
            .with_attr("orinfer.linear_allocation", True)
            .with_attr(
                "orinfer.component_sources",
                [
                    "kernels/ascend/kv_int8.py",
                    "kernels/ascend/attention_cube.py",
                    "kernels/ascend/include/cube_gemm.h",
                ],
            )
        )

    @T.macro
    def run(
        query,
        swa,
        swa_scales,
        long_kv,
        long_scales,
        swa_indices,
        long_indices,
        sink,
        output,
        kv_workspace,
        mask_workspace,
        score_workspace,
        probability_workspace,
        output_workspace,
        staged_swa_cache,
    ):
        with T.Kernel(grid_extent, is_npu=True) as (cid, vid):
            T.reads(
                query[0:rows, :, :],
                swa[:, :, :],
                swa_scales[:, :],
                long_kv[:, :, :],
                long_scales[:, :],
                swa_indices[0:rows, :],
                long_indices[0:rows, :],
                sink[:],
                staged_swa_cache[:, :, :],
                kv_workspace[0:rows, :, :],
                mask_workspace[0:rows, :],
                score_workspace[0:rows, :, :],
                probability_workspace[0:rows, :, :],
                output_workspace[0:rows, :, :],
            )
            T.writes(
                output[0:rows, :, :],
                kv_workspace[0:rows, :, :],
                mask_workspace[0:rows, :],
                score_workspace[0:rows, :, :],
                probability_workspace[0:rows, :, :],
                output_workspace[0:rows, :, :],
            )
            if grouped:
                base_row = (
                    cid * (rows // balanced_ctas) + T.min(cid, rows % balanced_ctas)
                    if balanced
                    else cid * rows_per_cta
                )
                cnt = (
                    (rows // balanced_ctas) + T.if_then_else(cid < (rows % balanced_ctas), 1, 0)
                    if balanced
                    else T.min(rows_per_cta, T.max(0, rows - base_row))
                )
                if cnt > 0:
                    steps = (cnt + 1) if cross_row_pipe else cnt
                    with T.Scope("C"):
                        query_l1 = T.alloc_L1((padded_heads, dimension), "bfloat16")
                        key_l1 = T.alloc_L1((tile_k, dimension), "bfloat16")
                        probability_l1 = T.alloc_L1((padded_heads, selected), "bfloat16")
                        value_l1 = T.alloc_L1((selected, tile_d), "bfloat16")
                        score_acc = T.alloc_L0C((padded_heads, tile_k), "float32")
                        output_acc = T.alloc_L0C((padded_heads, tile_d), "float32")
                        for s in T.serial(steps):
                            if (not cross_row_pipe) or s < cnt:
                                r_qk = base_row + s
                                T.copy(query[r_qk, :, :], query_l1[:heads, :])
                                if chunk_overlap:
                                    for slot in T.serial(selected // tile_k):
                                        T.wait_cross_flag(0)
                                        T.copy(
                                            kv_workspace[
                                                r_qk, slot * tile_k : (slot + 1) * tile_k, :
                                            ],
                                            key_l1,
                                        )
                                        T.gemm_v0(
                                            query_l1,
                                            key_l1,
                                            score_acc,
                                            transpose_B=True,
                                            init=True,
                                            kL0Size=128,
                                        )
                                        T.copy(
                                            score_acc,
                                            score_workspace[
                                                r_qk, :, slot * tile_k : (slot + 1) * tile_k
                                            ],
                                        )
                                elif reuse_overlap:
                                    for slot in T.serial(1, selected // tile_k):
                                        T.copy(
                                            kv_workspace[
                                                r_qk, slot * tile_k : (slot + 1) * tile_k, :
                                            ],
                                            key_l1,
                                        )
                                        T.gemm_v0(
                                            query_l1,
                                            key_l1,
                                            score_acc,
                                            transpose_B=True,
                                            init=True,
                                            kL0Size=128,
                                        )
                                        T.copy(
                                            score_acc,
                                            score_workspace[
                                                r_qk, :, slot * tile_k : (slot + 1) * tile_k
                                            ],
                                        )
                                    T.wait_cross_flag(0)
                                    T.copy(kv_workspace[r_qk, 0:tile_k, :], key_l1)
                                    T.gemm_v0(
                                        query_l1,
                                        key_l1,
                                        score_acc,
                                        transpose_B=True,
                                        init=True,
                                        kL0Size=128,
                                    )
                                    T.copy(score_acc, score_workspace[r_qk, :, 0:tile_k])
                                else:
                                    T.wait_cross_flag(0)
                                    for slot in T.serial(selected // tile_k):
                                        T.copy(
                                            kv_workspace[
                                                r_qk, slot * tile_k : (slot + 1) * tile_k, :
                                            ],
                                            key_l1,
                                        )
                                        T.gemm_v0(
                                            query_l1,
                                            key_l1,
                                            score_acc,
                                            transpose_B=True,
                                            init=True,
                                            kL0Size=128,
                                        )
                                        T.copy(
                                            score_acc,
                                            score_workspace[
                                                r_qk, :, slot * tile_k : (slot + 1) * tile_k
                                            ],
                                        )
                                T.set_cross_flag("FIX", 1)
                            if (not cross_row_pipe) or s > 0:
                                r_pv = base_row + (s - 1 if cross_row_pipe else s)
                                T.wait_cross_flag(2)
                                T.copy(
                                    probability_workspace[r_pv, :heads, :],
                                    probability_l1[:heads, :],
                                )
                                for d in T.serial(dimension // tile_d):
                                    T.copy(
                                        kv_workspace[r_pv, :, d * tile_d : (d + 1) * tile_d],
                                        value_l1,
                                    )
                                    T.gemm_v0(
                                        probability_l1,
                                        value_l1,
                                        output_acc,
                                        init=True,
                                        kL0Size=pv_l0_k,
                                    )
                                    T.copy(
                                        output_acc,
                                        output[r_pv, :heads, d * tile_d : (d + 1) * tile_d],
                                    )
                    with T.Scope("V"):
                        q = T.alloc_ub((decode_groups, 64), "int8")
                        zeros = T.alloc_ub((decode_groups, 16), "int32")
                        half_values = T.alloc_ub((min(decode_groups, 128), 64), "float16")
                        values = T.alloc_ub((min(decode_groups, 128), 64), "float32")
                        half_scales = T.alloc_ub((decode_groups, 1), "float16")
                        scale = T.alloc_ub((min(decode_groups, 128), 1), "float32")
                        broadcast = T.alloc_ub((min(decode_groups, 128), 64), "float32")
                        decoded = T.alloc_ub((tile_slots, dimension), "bfloat16")
                        staged_rows = _contiguous_view(decoded, (decode_groups, 64))
                        flag = T.alloc_ub((max(8, tile_slots),), "int32")
                        x = T.alloc_ub((softmax_heads, selected), "float32")
                        ids = T.alloc_ub((1, selected), "int32")
                        valid = T.alloc_ub((1, selected), "float32")
                        mask = T.alloc_ub((softmax_heads * selected // 8,), "uint8")
                        maximum = T.alloc_ub((softmax_heads, 1), "float32")
                        denominator = T.alloc_ub((softmax_heads, 1), "float32")
                        sink_value = T.alloc_ub((softmax_heads, 1), "float32")
                        probability = T.alloc_ub((softmax_heads, selected), "bfloat16")
                        expanded = T.alloc_ub((softmax_heads, selected), "float32")
                        for s in T.serial(steps):
                            if (not cross_row_pipe) or s < cnt:
                                r_g = base_row + s
                                if chunk_overlap:
                                    parts_per_slot = tile_k // (2 * tile_slots)
                                    for slot in T.serial(selected // tile_k):
                                        for part in T.serial(parts_per_slot):
                                            first = (
                                                slot * tile_k
                                                + vid * (tile_k // 2)
                                                + part * tile_slots
                                            )
                                            gather_tile(
                                                swa,
                                                swa_scales,
                                                long_kv,
                                                long_scales,
                                                swa_indices,
                                                long_indices,
                                                kv_workspace,
                                                mask_workspace,
                                                q,
                                                zeros,
                                                half_values,
                                                values,
                                                half_scales,
                                                scale,
                                                broadcast,
                                                decoded,
                                                flag,
                                                r_g,
                                                first,
                                                capacity,
                                                compressed_capacity,
                                                compressed,
                                                storage,
                                                tile_slots,
                                                True,
                                                decode_groups,
                                                staged_swa_cache,
                                                staged_swa,
                                                staged_rows,
                                                async_gather,
                                                dma_scales,
                                            )
                                        T.set_cross_flag("MTE3", 0)
                                else:
                                    for part in T.serial(produced // (2 * tile_slots)):
                                        first = vid * (produced // 2) + part * tile_slots
                                        gather_tile(
                                            swa,
                                            swa_scales,
                                            long_kv,
                                            long_scales,
                                            swa_indices,
                                            long_indices,
                                            kv_workspace,
                                            mask_workspace,
                                            q,
                                            zeros,
                                            half_values,
                                            values,
                                            half_scales,
                                            scale,
                                            broadcast,
                                            decoded,
                                            flag,
                                            r_g,
                                            first,
                                            capacity,
                                            compressed_capacity,
                                            compressed,
                                            storage,
                                            tile_slots,
                                            True,
                                            decode_groups,
                                            staged_swa_cache,
                                            staged_swa,
                                            staged_rows,
                                            async_gather,
                                            dma_scales,
                                        )
                                    T.set_cross_flag("MTE3", 0)
                            if (not cross_row_pipe) or s > 0:
                                r_sm = base_row + (s - 1 if cross_row_pipe else s)
                                T.wait_cross_flag(1)
                                if softmax_heads > 1:
                                    T.copy(mask_workspace[r_sm, :], ids)
                                    T.tile.cast(valid, ids, "CAST_NONE", selected)
                                    T.tile.broadcast(expanded, valid)
                                    T.tile.compare(mask, expanded, -1.0, "GT")
                                for lane in T.serial(half_heads // softmax_heads):
                                    head = vid * half_heads + lane * softmax_heads
                                    if softmax_heads > 1:
                                        softmax_head_tile(
                                            score_workspace,
                                            sink,
                                            probability_workspace,
                                            r_sm,
                                            head,
                                            x,
                                            mask,
                                            maximum,
                                            denominator,
                                            sink_value,
                                            probability,
                                            expanded,
                                            selected,
                                            dimension,
                                            softmax_heads,
                                        )
                                    else:
                                        softmax_row(
                                            score_workspace,
                                            mask_workspace,
                                            sink,
                                            probability_workspace,
                                            r_sm,
                                            head,
                                            x,
                                            ids,
                                            valid,
                                            mask,
                                            maximum,
                                            denominator,
                                            sink_value,
                                            probability,
                                            selected,
                                            dimension,
                                            lane == 0,
                                        )
                                T.set_cross_flag("MTE3", 2)
            else:
                row = cid
                if row < rows:
                    with T.Scope("C"):
                        query_l1 = T.alloc_L1((padded_heads, dimension), "bfloat16")
                        key_l1 = T.alloc_L1((tile_k, dimension), "bfloat16")
                        probability_l1 = T.alloc_L1((padded_heads, selected), "bfloat16")
                        value_l1 = T.alloc_L1((selected, tile_d), "bfloat16")
                        score_acc = T.alloc_L0C((padded_heads, tile_k), "float32")
                        output_acc = T.alloc_L0C((padded_heads, tile_d), "float32")
                        T.copy(query[row, :, :], query_l1[:heads, :])
                        if chunk_overlap:
                            for slot in T.serial(selected // tile_k):
                                T.wait_cross_flag(0)
                                T.copy(
                                    kv_workspace[row, slot * tile_k : (slot + 1) * tile_k, :],
                                    key_l1,
                                )
                                T.gemm_v0(
                                    query_l1,
                                    key_l1,
                                    score_acc,
                                    transpose_B=True,
                                    init=True,
                                    kL0Size=128,
                                )
                                T.copy(
                                    score_acc,
                                    score_workspace[row, :, slot * tile_k : (slot + 1) * tile_k],
                                )
                        elif reuse_overlap:
                            # Long KV slots [1..N) are already resident in kv_workspace; compute
                            # their QK tiles on Cube concurrently while Vector decodes SWA slot 0.
                            for slot in T.serial(1, selected // tile_k):
                                T.copy(
                                    kv_workspace[row, slot * tile_k : (slot + 1) * tile_k, :],
                                    key_l1,
                                )
                                T.gemm_v0(
                                    query_l1,
                                    key_l1,
                                    score_acc,
                                    transpose_B=True,
                                    init=True,
                                    kL0Size=128,
                                )
                                T.copy(
                                    score_acc,
                                    score_workspace[row, :, slot * tile_k : (slot + 1) * tile_k],
                                )
                            T.wait_cross_flag(0)
                            T.copy(kv_workspace[row, 0:tile_k, :], key_l1)
                            T.gemm_v0(
                                query_l1,
                                key_l1,
                                score_acc,
                                transpose_B=True,
                                init=True,
                                kL0Size=128,
                            )
                            T.copy(score_acc, score_workspace[row, :, 0:tile_k])
                        else:
                            T.wait_cross_flag(0)
                            for slot in T.serial(selected // tile_k):
                                T.copy(
                                    kv_workspace[row, slot * tile_k : (slot + 1) * tile_k, :],
                                    key_l1,
                                )
                                T.gemm_v0(
                                    query_l1,
                                    key_l1,
                                    score_acc,
                                    transpose_B=True,
                                    init=True,
                                    kL0Size=128,
                                )
                                T.copy(
                                    score_acc,
                                    score_workspace[row, :, slot * tile_k : (slot + 1) * tile_k],
                                )
                        T.set_cross_flag("FIX", 1)
                        T.wait_cross_flag(2)
                        T.copy(probability_workspace[row, :heads, :], probability_l1[:heads, :])
                        for d in T.serial(dimension // tile_d):
                            T.copy(kv_workspace[row, :, d * tile_d : (d + 1) * tile_d], value_l1)
                            T.gemm_v0(
                                probability_l1, value_l1, output_acc, init=True, kL0Size=pv_l0_k
                            )
                            if direct_bf16:
                                T.copy(
                                    output_acc,
                                    output[row, :heads, d * tile_d : (d + 1) * tile_d],
                                )
                            else:
                                T.copy(
                                    output_acc,
                                    output_workspace[row, :, d * tile_d : (d + 1) * tile_d],
                                )
                        T.set_cross_flag("FIX", 3)
                        T.wait_cross_flag(4)
                    with T.Scope("V"):
                        q = T.alloc_ub((decode_groups, 64), "int8")
                        zeros = T.alloc_ub((decode_groups, 16), "int32")
                        half_values = T.alloc_ub((min(decode_groups, 128), 64), "float16")
                        values = T.alloc_ub((min(decode_groups, 128), 64), "float32")
                        half_scales = T.alloc_ub((decode_groups, 1), "float16")
                        scale = T.alloc_ub((min(decode_groups, 128), 1), "float32")
                        broadcast = T.alloc_ub((min(decode_groups, 128), 64), "float32")
                        decoded = T.alloc_ub((tile_slots, dimension), "bfloat16")
                        staged_rows = _contiguous_view(decoded, (decode_groups, 64))
                        flag = T.alloc_ub((max(8, tile_slots),), "int32")
                        x = T.alloc_ub((softmax_heads, selected), "float32")
                        ids = T.alloc_ub((1, selected), "int32")
                        valid = T.alloc_ub((1, selected), "float32")
                        mask = T.alloc_ub((softmax_heads * selected // 8,), "uint8")
                        maximum = T.alloc_ub((softmax_heads, 1), "float32")
                        denominator = T.alloc_ub((softmax_heads, 1), "float32")
                        sink_value = T.alloc_ub((softmax_heads, 1), "float32")
                        probability = T.alloc_ub((softmax_heads, selected), "bfloat16")
                        expanded = T.alloc_ub((softmax_heads, selected), "float32")
                        if chunk_overlap:
                            parts_per_slot = tile_k // (2 * tile_slots)
                            for slot in T.serial(selected // tile_k):
                                for part in T.serial(parts_per_slot):
                                    first = slot * tile_k + vid * (tile_k // 2) + part * tile_slots
                                    gather_tile(
                                        swa,
                                        swa_scales,
                                        long_kv,
                                        long_scales,
                                        swa_indices,
                                        long_indices,
                                        kv_workspace,
                                        mask_workspace,
                                        q,
                                        zeros,
                                        half_values,
                                        values,
                                        half_scales,
                                        scale,
                                        broadcast,
                                        decoded,
                                        flag,
                                        row,
                                        first,
                                        capacity,
                                        compressed_capacity,
                                        compressed,
                                        storage,
                                        tile_slots,
                                        True,
                                        decode_groups,
                                        staged_swa_cache,
                                        staged_swa,
                                        staged_rows,
                                        async_gather,
                                        dma_scales,
                                    )
                                T.set_cross_flag("MTE3", 0)
                        else:
                            for part in T.serial(produced // (2 * tile_slots)):
                                first = vid * (produced // 2) + part * tile_slots
                                gather_tile(
                                    swa,
                                    swa_scales,
                                    long_kv,
                                    long_scales,
                                    swa_indices,
                                    long_indices,
                                    kv_workspace,
                                    mask_workspace,
                                    q,
                                    zeros,
                                    half_values,
                                    values,
                                    half_scales,
                                    scale,
                                    broadcast,
                                    decoded,
                                    flag,
                                    row,
                                    first,
                                    capacity,
                                    compressed_capacity,
                                    compressed,
                                    storage,
                                    tile_slots,
                                    True,
                                    decode_groups,
                                    staged_swa_cache,
                                    staged_swa,
                                    staged_rows,
                                    async_gather,
                                    dma_scales,
                                )
                            T.set_cross_flag("MTE3", 0)
                        T.wait_cross_flag(1)
                        if softmax_heads > 1:
                            T.copy(mask_workspace[row, :], ids)
                            T.tile.cast(valid, ids, "CAST_NONE", selected)
                            T.tile.broadcast(expanded, valid)
                            T.tile.compare(mask, expanded, -1.0, "GT")
                        for lane in T.serial(half_heads // softmax_heads):
                            head = vid * half_heads + lane * softmax_heads
                            if softmax_heads > 1:
                                softmax_head_tile(
                                    score_workspace,
                                    sink,
                                    probability_workspace,
                                    row,
                                    head,
                                    x,
                                    mask,
                                    maximum,
                                    denominator,
                                    sink_value,
                                    probability,
                                    expanded,
                                    selected,
                                    dimension,
                                    softmax_heads,
                                )
                            else:
                                softmax_row(
                                    score_workspace,
                                    mask_workspace,
                                    sink,
                                    probability_workspace,
                                    row,
                                    head,
                                    x,
                                    ids,
                                    valid,
                                    mask,
                                    maximum,
                                    denominator,
                                    sink_value,
                                    probability,
                                    selected,
                                    dimension,
                                    lane == 0,
                                )
                        T.set_cross_flag("MTE3", 2)
                        T.wait_cross_flag(3)
                        if not direct_bf16:
                            partial = T.alloc_ub((half_heads, tile_d), "float32")
                            result = T.alloc_ub((half_heads, tile_d), "bfloat16")
                            for d in T.serial(dimension // tile_d):
                                first_head = vid * half_heads
                                T.copy(
                                    output_workspace[
                                        row,
                                        first_head : first_head + half_heads,
                                        d * tile_d : (d + 1) * tile_d,
                                    ],
                                    partial,
                                )
                                T.tile.cast(result, partial, "CAST_RINT", half_heads * tile_d)
                                T.copy(
                                    result,
                                    output[
                                        row,
                                        first_head : first_head + half_heads,
                                        d * tile_d : (d + 1) * tile_d,
                                    ],
                                )
                        T.set_cross_flag("MTE3", 4)
                        T.pipe_barrier("ALL")

    if staged_swa:

        @T.prim_func
        def main(
            query: T.Tensor((rows, heads, dimension), "bfloat16"),
            swa: T.Tensor((storage, 8, 64), "int8"),
            swa_scales: T.Tensor((storage, 8), "float16"),
            long_kv: T.Tensor((compressed_capacity, 8, 64), "int8"),
            long_scales: T.Tensor((compressed_capacity, 8), "float16"),
            swa_indices: T.Tensor((rows, 128), "int32"),
            long_indices: T.Tensor((rows, long_selected), "int32"),
            sink: T.Tensor((heads,), "float32"),
            output: T.Tensor((rows, heads, dimension), "bfloat16"),
            kv_workspace: T.Tensor((rows, selected, dimension), "bfloat16"),
            mask_workspace: T.Tensor((rows, selected), "int32"),
            score_workspace: T.Tensor((rows, padded_heads, selected), "float32"),
            probability_workspace: T.Tensor((rows, padded_heads, selected), "bfloat16"),
            output_workspace: T.Tensor((rows, padded_heads, dimension), "float32"),
            staged_swa_cache: T.Tensor((storage, 8, 64), "bfloat16"),
        ):
            run(
                query,
                swa,
                swa_scales,
                long_kv,
                long_scales,
                swa_indices,
                long_indices,
                sink,
                output,
                kv_workspace,
                mask_workspace,
                score_workspace,
                probability_workspace,
                output_workspace,
                staged_swa_cache,
            )
    else:

        @T.prim_func
        def main(
            query: T.Tensor((rows, heads, dimension), "bfloat16"),
            swa: T.Tensor((storage, 8, 64), "int8"),
            swa_scales: T.Tensor((storage, 8), "float16"),
            long_kv: T.Tensor((compressed_capacity, 8, 64), "int8"),
            long_scales: T.Tensor((compressed_capacity, 8), "float16"),
            swa_indices: T.Tensor((rows, 128), "int32"),
            long_indices: T.Tensor((rows, long_selected), "int32"),
            sink: T.Tensor((heads,), "float32"),
            output: T.Tensor((rows, heads, dimension), "bfloat16"),
            kv_workspace: T.Tensor((rows, selected, dimension), "bfloat16"),
            mask_workspace: T.Tensor((rows, selected), "int32"),
            score_workspace: T.Tensor((rows, padded_heads, selected), "float32"),
            probability_workspace: T.Tensor((rows, padded_heads, selected), "bfloat16"),
            output_workspace: T.Tensor((rows, padded_heads, dimension), "float32"),
        ):
            run(
                query,
                swa,
                swa_scales,
                long_kv,
                long_scales,
                swa_indices,
                long_indices,
                sink,
                output,
                kv_workspace,
                mask_workspace,
                score_workspace,
                probability_workspace,
                output_workspace,
                swa,
            )

    return (
        main.with_attr("orinfer.coupled_resources", True)
        .with_attr("orinfer.gather_pipeline", async_gather)
        .with_attr("orinfer.explicit_cross_sync", True)
        .with_attr(
            "orinfer.component_sources",
            ["kernels/ascend/kv_int8.py", "kernels/ascend/attention_cube.py"],
        )
    )
