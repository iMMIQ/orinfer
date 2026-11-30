"""FP32 projection boundaries with native or decomposed BF16 operands on A2."""

import math
import tilelang.language as T


def split(rows, width, tile=256):
    if tile < 16 or tile > 8192 or tile % 16:
        raise ValueError("FP32 decomposition tile must be 16-aligned and at most 8192")
    max_cols = max(tile, 1024)
    block = math.gcd(width, max_cols)
    tiles = width // block

    @T.prim_func
    def main(
        source: T.Tensor((rows, width), "float32"),
        out: T.Tensor((3, rows, width), "bfloat16"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            x = T.alloc_ub((block,), "float32")
            restored = T.alloc_ub((block,), "float32")
            part0 = T.alloc_ub((block,), "bfloat16")
            part1 = T.alloc_ub((block,), "bfloat16")
            part2 = T.alloc_ub((block,), "bfloat16")
            aiv = cid * 2 + vid
            items = rows * tiles
            if aiv < items:
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    index = aiv + step * 40
                    row, column = index // tiles, (index % tiles) * block
                    T.copy(source[row, column : column + block], x)
                    T.tile.cast(part0, x, "CAST_RINT", block)
                    T.copy(part0, out[0, row, column : column + block])
                    T.tile.cast(restored, part0, "CAST_NONE", block)
                    T.tile.sub(x, x, restored)
                    T.tile.cast(part1, x, "CAST_RINT", block)
                    T.copy(part1, out[1, row, column : column + block])
                    T.tile.cast(restored, part1, "CAST_NONE", block)
                    T.tile.sub(x, x, restored)
                    T.tile.cast(part2, x, "CAST_RINT", block)
                    T.copy(part2, out[2, row, column : column + block])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def partials(
    rows,
    output,
    reduction,
    input_parts=1,
    weight_parts=3,
    splits=8,
    tile_m=16,
    block_k=128,
    variance=False,
    pipeline_stages=0,
    variance_rows=1,
    tile_n=32,
    variance_prefetch=False,
    reuse_operand=False,
):
    if output % 32 or reduction % splits or reduction // splits % block_k:
        raise ValueError("Floating Cube requires aligned output and split reduction tiles")
    parts = input_parts * weight_parts
    if (input_parts, weight_parts) not in ((1, 1), (1, 2), (1, 3), (3, 1)):
        raise ValueError("Use one BF16 operand and one operand with one, two or three BF16 parts")
    if variance and (input_parts != 1 or output != 32 or reduction % 256):
        raise ValueError("mHC variance requires one BF16 input and 32 output lanes")
    if tile_m not in (16, 32, 64, 128):
        raise ValueError("Floating Cube M tile must be 16, 32, 64 or 128")
    if tile_n not in (32, 64, 128, 256) or (variance and tile_n != 32):
        raise ValueError("Floating output tile must be 32/64/128/256 and retain HC lanes")
    if tile_m * tile_n * 4 > 131072:
        raise ValueError("Floating accumulator exceeds the A2 L0C allocation")
    blocks = (output + tile_n - 1) // tile_n
    loops = reduction // splits // block_k
    iterations = loops if reuse_operand else loops * input_parts * weight_parts
    if pipeline_stages not in (0, 2, 3) or (pipeline_stages and iterations < pipeline_stages):
        raise ValueError("Floating pipeline requires enough K/part iterations for its stages")
    if max(1, pipeline_stages) * block_k * (tile_m + tile_n) * 2 > 524032:
        raise ValueError("Floating pipeline exceeds the A2 L1 allocation")
    slice_k = reduction // splits
    variance_chunk = math.gcd(slice_k, 256)
    if variance_rows not in (1, 8, 16):
        raise ValueError("Variance row tile must be 1, 8 or 16")
    batch_rows = min(variance_rows, tile_m // 2)
    if not variance_prefetch:
        for candidate in (1024, 512):
            if slice_k % candidate == 0 and batch_rows * candidate * 6 <= 131072:
                variance_chunk = candidate
                break

    @T.prim_func
    def main(
        activation: T.Tensor((input_parts, rows, reduction), "bfloat16"),
        weight: T.Tensor((weight_parts, output, reduction), "bfloat16"),
        out: T.Tensor((rows, blocks * splits * tile_n), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, tile_m) * blocks * splits, is_npu=True) as (cid, vid):
            split_id = cid % splits
            tile = cid // splits % blocks
            first = cid // (splits * blocks) * tile_m
            valid_columns = T.min(tile_n, output - tile * tile_n)
            with T.Scope("C"):
                a = T.alloc_L1((tile_m, block_k), "bfloat16")
                b = T.alloc_L1((tile_n, block_k), "bfloat16")
                c = T.alloc_L0C((tile_m, tile_n), "float32")
                valid = T.min(tile_m, rows - first)
                if reuse_operand:
                    for k in T.Pipelined(loops, num_stages=pipeline_stages):
                        column = (split_id * loops + k) * block_k
                        if input_parts == 1:
                            T.copy(
                                activation[0, first : first + valid, column : column + block_k],
                                a[:valid, :],
                            )
                        else:
                            T.copy(
                                weight[
                                    0,
                                    tile * tile_n : tile * tile_n + valid_columns,
                                    column : column + block_k,
                                ],
                                b[:valid_columns, :],
                            )
                        for plane in T.serial(parts):
                            if input_parts == 1:
                                T.copy(
                                    weight[
                                        plane,
                                        tile * tile_n : tile * tile_n + valid_columns,
                                        column : column + block_k,
                                    ],
                                    b[:valid_columns, :],
                                )
                            else:
                                T.copy(
                                    activation[
                                        plane, first : first + valid, column : column + block_k
                                    ],
                                    a[:valid, :],
                                )
                            # One linear index retains the flattened loop's
                            # initialization condition in the pinned compiler.
                            T.gemm_v0(a, b, c, transpose_B=True, init=(k * parts + plane == 0))
                else:
                    for step in T.Pipelined(
                        loops * input_parts * weight_parts, num_stages=pipeline_stages
                    ):
                        k = step // (input_parts * weight_parts)
                        ap = step // weight_parts % input_parts
                        wp = step % weight_parts
                        column = (split_id * loops + k) * block_k
                        T.copy(
                            activation[ap, first : first + valid, column : column + block_k],
                            a[:valid, :],
                        )
                        T.copy(
                            weight[
                                wp,
                                tile * tile_n : tile * tile_n + valid_columns,
                                column : column + block_k,
                            ],
                            b[:valid_columns, :],
                        )
                        T.gemm_v0(a, b, c, transpose_B=True, init=(step == 0))
                T.copy(
                    c[:valid, :],
                    out[
                        first : first + valid,
                        (tile * splits + split_id) * tile_n : (tile * splits + split_id + 1)
                        * tile_n,
                    ],
                )
            if variance:
                with T.Scope("V"):
                    xb = T.alloc_ub((batch_rows, variance_chunk), "bfloat16")
                    bank = T.alloc_ub(
                        (batch_rows, slice_k if variance_prefetch else 16), "bfloat16"
                    )
                    x = T.alloc_ub((batch_rows, variance_chunk), "float32")
                    partial = T.alloc_ub((batch_rows, 1), "float32")
                    total = T.alloc_ub((batch_rows, 1), "float32")
                    padded = T.alloc_ub((batch_rows, 8), "float32")
                    lane = T.alloc_ub((batch_rows * 8,), "float32")
                    row_f = T.alloc_ub((batch_rows * 8,), "float32")
                    row_i = T.alloc_ub((batch_rows * 8,), "int32")
                    mask = T.alloc_ub((batch_rows,), "uint8")
                    if batch_rows > 1:
                        # Build the aligned eight-lane suffix mask once per core.
                        T.tile.createvecindex(lane, 0.0)
                        T.tile.mul(row_f, lane, 0.125)
                        T.tile.cast(row_i, row_f, "CAST_FLOOR", batch_rows * 8)
                        T.tile.cast(row_f, row_i, "CAST_NONE", batch_rows * 8)
                        T.tile.mul(row_f, row_f, 8.0)
                        T.tile.compare(mask, lane, row_f, "EQ")
                    for part in T.serial(tile_m // (2 * batch_rows)):
                        row = first + vid * (tile_m // 2) + part * batch_rows
                        if row < rows:
                            valid_rows = T.min(batch_rows, rows - row)
                            T.tile.fill(total, 0.0)
                            if variance_prefetch:
                                T.copy(
                                    activation[
                                        0,
                                        row : row + valid_rows,
                                        split_id * slice_k : (split_id + 1) * slice_k,
                                    ],
                                    bank[:valid_rows, :],
                                )
                            for k in T.serial(slice_k // variance_chunk):
                                column = split_id * slice_k + k * variance_chunk
                                if variance_prefetch:
                                    T.copy(
                                        bank[:, k * variance_chunk : (k + 1) * variance_chunk], xb
                                    )
                                else:
                                    T.copy(
                                        activation[
                                            0,
                                            row : row + valid_rows,
                                            column : column + variance_chunk,
                                        ],
                                        xb[:valid_rows, :],
                                    )
                                T.tile.cast(x, xb, "CAST_NONE", batch_rows * variance_chunk)
                                T.tile.mul(x, x, x)
                                T.reduce_sum(x, partial, dim=1)
                                T.tile.add(total, total, partial)
                            if batch_rows == 1:
                                T.copy(
                                    total[0, :1], out[row, split_id * 32 + 24 : split_id * 32 + 25]
                                )
                            else:
                                # Each row stores a complete aligned eight-lane
                                # suffix: variance followed by reserved zeros.
                                T.tile.broadcast(padded, total)
                                T.tile.select(padded, mask, padded, 0.0, "VSEL_TENSOR_SCALAR_MODE")
                                T.copy(
                                    padded[:valid_rows, :],
                                    out[
                                        row : row + valid_rows,
                                        split_id * 32 + 24 : split_id * 32 + 32,
                                    ],
                                )
                            T.set_flag("MTE3", "V", 7)
                            T.wait_flag("MTE3", "V", 7)

    return main


def reduce_partials(rows, output, tile_n=32, splits=8):
    """Restore the common 32-column reduction from wide Cube tiles."""
    if tile_n not in (32, 64, 128) or output % 32 or splits not in (5, 8, 10):
        raise ValueError("Invalid floating partial layout")
    blocks = (output + tile_n - 1) // tile_n

    @T.prim_func
    def main(
        partials: T.Tensor((rows, blocks, splits, tile_n), "float32"),
        out: T.Tensor((rows, output), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            p = T.alloc_ub((splits, tile_n), "float32")
            total = T.alloc_ub((1, tile_n), "float32")
            aiv = cid * 2 + vid
            items = rows * blocks
            if aiv < items:
                for step in T.serial(T.ceildiv(items - aiv, 40)):
                    index = aiv + step * 40
                    block, row = index % blocks, index // blocks
                    valid = T.min(tile_n, output - block * tile_n)
                    T.copy(partials[row, block, :, :], p)
                    T.reduce_sum(p, total, dim=0)
                    T.copy(total[0, :valid], out[row, block * tile_n : block * tile_n + valid])
                    T.set_flag("MTE3", "V", 7)
                    T.wait_flag("MTE3", "V", 7)

    return main


def direct_bf16(rows, output, reduction, tile_m=16, tile_n=128, block_k=256, pipeline_stages=0):
    """Single-kernel BF16xBF16 -> FP32 projection (no split-K partial reduction)."""
    if output % 32 or reduction % block_k:
        raise ValueError("Direct BF16 projection requires aligned output and K tile")
    if tile_m not in (16, 32, 64) or tile_n not in (64, 128, 256):
        raise ValueError("Unsupported direct BF16 tile geometry")
    if tile_m * tile_n * 4 > 131072:
        raise ValueError("Direct BF16 accumulator exceeds A2 L0C allocation")
    blocks = (output + tile_n - 1) // tile_n
    loops = reduction // block_k
    if pipeline_stages not in (0, 2, 3) or (pipeline_stages and loops < pipeline_stages):
        raise ValueError("Direct BF16 pipeline requires enough K iterations")

    @T.prim_func
    def main(
        activation: T.Tensor((rows, reduction), "bfloat16"),
        weight: T.Tensor((1, output, reduction), "bfloat16"),
        out: T.Tensor((rows, output), "float32"),
    ):
        with T.Kernel(20, is_npu=True) as (cid, vid):
            m_blocks = T.ceildiv(rows, tile_m)
            total_blocks = m_blocks * blocks
            iters = T.ceildiv(T.max(0, total_blocks - cid), 20)
            with T.Scope("C"):
                a = T.alloc_L1((tile_m, block_k), "bfloat16")
                b = T.alloc_L1((tile_n, block_k), "bfloat16")
                c = T.alloc_L0C((tile_m, tile_n), "float32")
                for step in T.serial(iters):
                    blk = cid + step * 20
                    bm = blk // blocks
                    bn = blk % blocks
                    first = bm * tile_m
                    valid = T.min(tile_m, rows - first)
                    valid_cols = T.min(tile_n, output - bn * tile_n)
                    for k in T.Pipelined(loops, num_stages=pipeline_stages):
                        T.copy(
                            activation[first : first + valid, k * block_k : (k + 1) * block_k],
                            a[:valid, :],
                        )
                        T.copy(
                            weight[
                                0,
                                bn * tile_n : bn * tile_n + valid_cols,
                                k * block_k : (k + 1) * block_k,
                            ],
                            b[:valid_cols, :],
                        )
                        T.gemm_v0(a, b, c, transpose_B=True, init=(k == 0))
                    T.copy(
                        c[:valid, :valid_cols],
                        out[first : first + valid, bn * tile_n : bn * tile_n + valid_cols],
                    )
                    T.pipe_barrier("FIX")

    return main
