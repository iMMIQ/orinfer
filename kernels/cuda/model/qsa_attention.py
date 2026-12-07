"""Sparse QSA with shared INT8 KV tiles for twelve GQA heads on SM87.

FP16 tensor-core QK/PV use FP32 accumulators and softmax. Native prefill can
stage FP16 KV in reusable layer workspace; all other launches unpack each tile.
"""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count
from kernels.cuda.model.qsa import geometry


PACKED_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ int qsa_warp_token(const int *src, bool live) {
    int token = -1;
    if ((threadIdx.x & 31) == 0 && live) {
        token = *src;
    }
    return __shfl_sync(0xffffffffu, token, 0);
}

union QsaHalf2Bits { unsigned int bits; __half2 value; };
__device__ __forceinline__ unsigned int qsa_dequant_pair(unsigned int code, unsigned short scale_bits) {
    QsaHalf2Bits values{0}, bias{0}, scale{0}, result{0};
    values.bits = (((code & 0xffu) | ((code & 0xff00u) << 8)) ^ 0x00800080u) | 0x64006400u;
    bias.bits = 0x64806480u;
    scale.bits = static_cast<unsigned int>(scale_bits) | (static_cast<unsigned int>(scale_bits) << 16);
    result.value = __hmul2(__hsub2(values.value, bias.value), scale.value);
    return result.bits;
}

__device__ __forceinline__ unsigned int qsa_scale_pair(
    unsigned int packed, __half2 scale) {
    QsaHalf2Bits values{packed}, bias{0x64806480u};
    values.value = __hmul2(__hsub2(values.value, bias.value), scale);
    return values.bits;
}

__device__ __forceinline__ void qsa_dequant_store_eight(
    void* dst, unsigned int a, unsigned int b, unsigned short scale_bits) {
    // Map signed bytes to [0, 255], then place each byte in a half mantissa.
    // The resulting lanes are 1024 + unsigned_byte. Subtracting 1152
    // recovers the exact signed value before the original rounded half multiply.
    constexpr unsigned int exponent = 0x64646464u;
    a ^= 0x80808080u;
    b ^= 0x80808080u;
    QsaHalf2Bits scale{static_cast<unsigned int>(scale_bits) * 0x00010001u};
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        qsa_scale_pair(__byte_perm(a, exponent, 0x5150), scale.value),
        qsa_scale_pair(__byte_perm(a, exponent, 0x5352), scale.value),
        qsa_scale_pair(__byte_perm(b, exponent, 0x5150), scale.value),
        qsa_scale_pair(__byte_perm(b, exponent, 0x5352), scale.value));
}
"""


@orin_jit
def sparse_attention(
    m: int,
    capacity: int,
    splits: int = 8,
    packed: bool = False,
    block_size: int = 32,
    threads: int = 128,
    single_buffer: bool = False,
    split_size: int | None = 256,
    dynamic_rows: bool = False,
    skip_empty: bool = False,
    async_scales: bool = False,
    vector_dequant: bool = False,
    explicit_barriers: bool = False,
    expanded_capacity: int = 0,
    partitions_per_cta: int = 1,
    min_position: int = 0,
    min_extent: int = 0,
    query_heads: int = 24,
):
    geometry(m, capacity)
    if type(query_heads) is not int or query_heads not in (16, 24):
        raise ValueError("Invalid QSA query head count")
    group_heads = query_heads // 2

    m = row_count(m, dynamic_rows)
    if splits not in (1, 2, 4, 8):
        raise ValueError("Invalid QSA splits")
    # Selected contains at most 512 four-token blocks plus three pending
    # tokens. Fixed boundaries make each query's FP16 probability rounding
    # independent of prefill extent and request batching. The final slot
    # includes the pending tail; no split boundary follows a launch heuristic.
    # None retains balanced partitioning only for offline numerical references;
    # zero is the single-split reference using the same output ABI.
    if split_size is not None and (
        type(split_size) is not int
        or split_size not in (0, 256, 512, 1024, 2048)
        or split_size > 0
        and splits * split_size < 2048
    ):
        raise ValueError("Fixed QSA partitions must cover all selected blocks")
    if (
        block_size not in (32, 64)
        or threads not in (128, 256)
        or block_size == 32
        and threads == 256
    ):
        raise ValueError("Invalid sparse attention tile/warp geometry")
    if type(single_buffer) is not bool or single_buffer and not packed:
        raise ValueError("Single KV buffer requires packed attention")
    if type(async_scales) is not bool or async_scales and not packed:
        raise ValueError("Async scales require packed attention")
    if type(vector_dequant) is not bool or vector_dequant and not packed:
        raise ValueError("Vector dequantization requires packed attention")
    if (
        type(explicit_barriers) is not bool
        or explicit_barriers
        and not (packed and single_buffer and async_scales and vector_dequant)
    ):
        raise ValueError("Explicit QSA barriers require the single-buffer packed prefill path")
    if expanded_capacity and not (0 < expanded_capacity <= capacity and explicit_barriers):
        raise ValueError("QSA expansion requires bounded KV and explicit barriers")
    if type(partitions_per_cta) is not int or partitions_per_cta not in (1, 2):
        raise ValueError("Invalid QSA partitions per CTA")
    if partitions_per_cta == 2 and not (
        explicit_barriers
        and skip_empty
        and split_size == 256
        and block_size == 32
        and threads == 128
    ):
        raise ValueError("Paired QSA partitions require the bounded native prefill schedule")
    if type(min_position) is not int or min_position < 0:
        raise ValueError("Invalid QSA min_position")
    block = block_size
    shared_softmax = bool(
        (expanded_capacity or partitions_per_cta == 2) and block == 32 and threads == 128
    )
    kv_width = 64 if packed else 256
    kv_dtype = T.uint32 if packed else T.int8

    @T.macro
    def reduce_tile(scores, pairs, scratch, partial, result, maximum):
        # Each lane owns two adjacent scores. Publish their reduction once,
        # then combine the four warps in the original XOR-butterfly order.
        tile = T.reshape(scores, (16, 16, 2))
        if maximum:
            T.reduce_max(tile, pairs, dim=2)
        else:
            T.reduce_sum(tile, pairs, dim=2)
        for i, pair in T.Parallel(16, 16):
            scratch[pair // 4, i, pair % 4] = pairs[i, pair]
        T.sync_threads()
        for i, slot in T.Parallel(16, 4):
            a = scratch[0, i, slot]
            b = scratch[1, i, slot]
            c = scratch[2, i, slot]
            d = scratch[3, i, slot]
            partial[i, slot] = T.max(T.max(a, c), T.max(b, d)) if maximum else (a + c) + (b + d)
        if maximum:
            T.reduce_max(partial, result, dim=1, clear=False)
        else:
            T.reduce_sum(partial, result, dim=1)

    @T.macro
    def dequantize(raw, scales, output):
        if vector_dequant:
            # The MMA shared layout keeps each eight-half group contiguous
            # and aligned. Store the four rounded half2 values in one vector.
            for j, word_pair in T.Parallel(block, 32, coalesced_width=T.int32(1)):
                T.call_extern(
                    "void",
                    "qsa_dequant_store_eight",
                    T.access_ptr(output[j, word_pair * 8], "w", 8),
                    raw[j, word_pair * 2],
                    raw[j, word_pair * 2 + 1],
                    T.reinterpret(T.uint16, scales[j, word_pair // 8]),
                )
        else:
            for j, pair in T.Parallel(block, 128, coalesced_width=T.int32(1)):
                values = T.call_pure_extern(
                    "uint32",
                    "qsa_dequant_pair",
                    raw[j, pair // 2] >> ((pair % 2) * 16),
                    T.reinterpret(T.uint16, scales[j, pair // 32]),
                )
                output[j, pair * 2] = T.reinterpret(T.float16, T.cast(values & 65535, T.uint16))
                output[j, pair * 2 + 1] = T.reinterpret(T.float16, T.cast(values >> 16, T.uint16))

    @T.macro
    def copy_expanded(Rows, Tokens, target, cursor, kh):
        for j, group in T.Parallel(block, 32, coalesced_width=T.int32(1)):
            token = Tokens[j]
            T.ptx_cp_async(
                T.access_ptr(target[j, group * 8], "w", 8),
                T.access_ptr(Rows[T.max(token, 0), kh, group * 8], "r", 8),
                8,
                predicate=token >= 0 and token <= cursor,
            )

    @T.macro
    def copy_register_tokens(Rows, Tokens, Target, cursor, kh):
        tid = T.get_thread_binding()
        lane = tid % 32
        warp = tid // 32
        for group in T.unroll(block // (threads // 32)):
            j = warp + group * (threads // 32)
            token = Tokens[group]
            T.ptx_cp_async(
                T.access_ptr(Target[j, lane * 8], "w", 8),
                T.access_ptr(Rows[T.max(token, 0), kh, lane * 8], "r", 8),
                8,
                predicate=token >= 0 and token <= cursor,
            )

    @T.macro
    def attend(Query, K, V, KS, VS, Selected, Position, Max, Den, Out, ExpandedK, ExpandedV):
        with T.Kernel(m, 2, splits // partitions_per_cta, threads=threads) as (
            row,
            kh,
            group_split,
        ):
            if packed:
                T.import_source(PACKED_SOURCE)
            selected_tile = T.alloc_shared((block,), T.int32)
            key_scales = T.alloc_shared((block, 4), T.float16)
            value_scales = T.alloc_shared((block, 4), T.float16)
            q = T.alloc_shared((16, 256), T.float16)
            k = T.alloc_shared((block, 256), T.float16)
            if packed:
                raw_k = T.alloc_shared((block, 64), T.uint32)
                raw_v = raw_k if single_buffer else T.alloc_shared((block, 64), T.uint32)
            else:
                v = T.alloc_shared((block, 256), T.float16)
            p = T.alloc_shared((16, block), T.float16)
            scores = T.alloc_fragment((16, block), T.float32)
            acc = T.alloc_fragment((16, 256), T.float32)
            maximum = T.alloc_fragment((16,), T.float32)
            denom = T.alloc_fragment((16,), T.float32)
            previous = T.alloc_fragment((16,), T.float32)
            correction = T.alloc_fragment((16,), T.float32)
            rowsum = T.alloc_fragment((16,), T.float32)
            if shared_softmax:
                pairs = T.alloc_fragment((16, 16), T.float32)
                # Separate buffers let sum publication overlap earlier max
                # readers. The leading tile barrier protects their reuse.
                maximum_scratch = T.alloc_shared((4, 16, 4), T.float32)
                sum_scratch = T.alloc_shared((4, 16, 4), T.float32)
                partial = T.alloc_fragment((16, 4), T.float32)
                T.annotate_layout(
                    {
                        partial: tilelang.Fragment(
                            (16, 4),
                            forward_thread_fn=lambda i, j, replica: (i % 8) * 4 + j + replica * 32,
                            forward_index_fn=lambda i, j: i // 8,
                            replicate=4,
                        )
                    }
                )
            for i, d in T.Parallel(16, 256):
                if explicit_barriers:
                    q[i, d] = T.if_then_else(
                        i < group_heads, Query[row, kh * group_heads + i, d], T.float16(0)
                    )
                else:
                    q[i, d] = 0
                    if i < group_heads:
                        q[i, d] = Query[row, kh * group_heads + i, d]
            length = T.min((Position[0] + row + 1) // 4, 512) * 4 + (Position[0] + row + 1) % 4
            count = (
                T.ceildiv(length, splits)
                if split_size is None
                else length
                if split_size == 0
                else split_size
            )
            expanded = Position[0] + m <= expanded_capacity if expanded_capacity else False
            # Q stays resident while the original fixed partitions are
            # computed, rounded and written to their own output slots.
            for partition in T.serial(partitions_per_cta):
                split = group_split * partitions_per_cta + partition
                if partitions_per_cta == 1 or split * count < length:
                    T.clear(acc)
                    T.clear(denom)
                    T.fill(maximum, -3.402823466e38)
                    start = split * count
                    end = (
                        T.if_then_else(split == splits - 1, length, T.min(start + count, length))
                        if split_size
                        else T.min(start + count, length)
                    )
                    for tile in T.serial(T.ceildiv(T.max(0, end - start), block)):
                        # Retire all readers before reusing metadata for another tile.
                        # Prefetch once instead of serializing each channel on the
                        # same global Selected/scale loads. The masked tail reads a
                        # valid allocated slot but stores -1, never an out-of-range ID.
                        T.sync_threads()
                        if partitions_per_cta == 2:
                            token_ids = T.alloc_local((block // (threads // 32),), T.int32)
                        if partitions_per_cta == 2 and expanded:
                            # Each warp loads a complete KV row and keeps its
                            # selected token for both K and V.
                            warp = T.get_thread_binding() // 32
                            for group in T.unroll(block // (threads // 32)):
                                slot = start + tile * block + warp + group * (threads // 32)
                                token_ids[group] = T.call_pure_extern(
                                    "int32",
                                    "qsa_warp_token",
                                    T.access_ptr(Selected[row, T.min(slot, 2050)], "r", 1),
                                    slot < end,
                                )
                        else:
                            for j in T.Parallel(block):
                                slot = start + tile * block + j
                                selected_tile[j] = T.if_then_else(
                                    slot < end, Selected[row, T.min(slot, 2050)], -1
                                )
                            T.sync_threads()
                        if expanded_capacity and expanded:
                            if partitions_per_cta == 2:
                                copy_register_tokens(ExpandedK, token_ids, k, Position[0] + row, kh)
                            else:
                                copy_expanded(ExpandedK, selected_tile, k, Position[0] + row, kh)
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                            T.sync_threads()
                        else:
                            if not async_scales:
                                for j, g in T.Parallel(block, 4):
                                    token = selected_tile[j]
                                    key_scales[j, g] = 0
                                    value_scales[j, g] = 0
                                    if token >= 0 and token <= Position[0] + row:
                                        key_scales[j, g] = KS[token, kh, g]
                                        value_scales[j, g] = VS[token, kh, g]
                                T.sync_threads()
                            # Gather packed INT8 KV in 16-byte asynchronous loads. Keep
                            # packed V until softmax finishes so K and V can share one
                            # FP16 tensor-core tile without increasing shared memory.
                            if packed:
                                for j, segment in T.Parallel(block, 16):
                                    token = selected_tile[j]
                                    valid = token >= 0 and token <= Position[0] + row
                                    safe = T.max(token, 0)
                                    T.ptx_cp_async(
                                        T.tvm_access_ptr(
                                            T.type_annotation(T.uint32),
                                            raw_k.data,
                                            j * 64 + segment * 4,
                                            4,
                                            2,
                                        ),
                                        T.tvm_access_ptr(
                                            T.type_annotation(T.uint32),
                                            K.data,
                                            (safe * 2 + kh) * 64 + segment * 4,
                                            4,
                                            1,
                                        ),
                                        4,
                                        predicate=valid,
                                    )
                                    if not single_buffer:
                                        T.ptx_cp_async(
                                            T.tvm_access_ptr(
                                                T.type_annotation(T.uint32),
                                                raw_v.data,
                                                j * 64 + segment * 4,
                                                4,
                                                2,
                                            ),
                                            T.tvm_access_ptr(
                                                T.type_annotation(T.uint32),
                                                V.data,
                                                (safe * 2 + kh) * 64 + segment * 4,
                                                4,
                                                1,
                                            ),
                                            4,
                                            predicate=valid,
                                        )
                                if async_scales:
                                    # Each group-64 scale row is one aligned 8-byte copy.
                                    # Retire it with the packed K tile before dequantizing.
                                    for j in T.Parallel(block):
                                        token = selected_tile[j]
                                        valid = token >= 0 and token <= Position[0] + row
                                        safe = T.max(token, 0)
                                        T.ptx_cp_async(
                                            T.access_ptr(key_scales[j, 0], "w", 4),
                                            T.access_ptr(KS[safe, kh, 0], "r", 4),
                                            4,
                                            predicate=valid,
                                        )
                                        T.ptx_cp_async(
                                            T.access_ptr(value_scales[j, 0], "w", 4),
                                            T.access_ptr(VS[safe, kh, 0], "r", 4),
                                            4,
                                            predicate=valid,
                                        )
                                T.ptx_commit_group()
                                T.ptx_wait_group(0)
                                T.sync_threads()
                                dequantize(raw_k, key_scales, k)
                            else:
                                for j, d in T.Parallel(block, 256, coalesced_width=T.int32(1)):
                                    slot = start + tile * block + j
                                    k[j, d] = 0
                                    v[j, d] = 0
                                    if slot < end:
                                        token = selected_tile[j]
                                        if token >= 0 and token <= Position[0] + row:
                                            k[j, d] = T.cast(K[token, kh, d], T.float32) * T.cast(
                                                key_scales[j, d // 64], T.float32
                                            )
                                            v[j, d] = T.cast(V[token, kh, d], T.float32) * T.cast(
                                                value_scales[j, d // 64], T.float32
                                            )
                            if single_buffer:
                                # All K words have been decoded into the separate FP16
                                # tile. Retire their readers, then overlap packed V loads
                                # into the same raw storage with QK and softmax.
                                T.sync_threads()
                                for j, segment in T.Parallel(block, 16):
                                    token = selected_tile[j]
                                    valid = token >= 0 and token <= Position[0] + row
                                    safe = T.max(token, 0)
                                    T.ptx_cp_async(
                                        T.tvm_access_ptr(
                                            T.type_annotation(T.uint32),
                                            raw_v.data,
                                            j * 64 + segment * 4,
                                            4,
                                            2,
                                        ),
                                        T.tvm_access_ptr(
                                            T.type_annotation(T.uint32),
                                            V.data,
                                            (safe * 2 + kh) * 64 + segment * 4,
                                            4,
                                            1,
                                        ),
                                        4,
                                        predicate=valid,
                                    )
                                T.ptx_commit_group()
                        T.gemm(q, k, scores, transpose_B=True, clear_accum=True)
                        for i in T.Parallel(16):
                            previous[i] = maximum[i]
                        if shared_softmax:
                            # Prefill uses the same softmax recurrence for complete and
                            # partial tiles. Only the final partial tile needs a mask.
                            # Padded query heads are independent and never written back.
                            if start + (tile + 1) * block <= end:
                                for i, j in T.Parallel(16, block):
                                    scores[i, j] *= 0.0625
                            else:
                                for i, j in T.Parallel(16, block):
                                    scores[i, j] = T.if_then_else(
                                        start + tile * block + j < end,
                                        scores[i, j] * 0.0625,
                                        -3.402823466e38,
                                    )
                            reduce_tile(scores, pairs, maximum_scratch, partial, maximum, True)
                            if start + (tile + 1) * block <= end:
                                for i, j in T.Parallel(16, block):
                                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                                    p[i, j] = scores[i, j]
                            else:
                                for i, j in T.Parallel(16, block):
                                    scores[i, j] = T.if_then_else(
                                        start + tile * block + j < end,
                                        T.exp(scores[i, j] - maximum[i]),
                                        0,
                                    )
                                    p[i, j] = scores[i, j]
                        else:
                            for i, j in T.Parallel(16, block):
                                if i < group_heads and start + tile * block + j < end:
                                    scores[i, j] *= 0.0625
                                else:
                                    scores[i, j] = -3.402823466e38
                            T.reduce_max(scores, maximum, dim=1, clear=False)
                            for i, j in T.Parallel(16, block):
                                if i < group_heads and start + tile * block + j < end:
                                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                                else:
                                    scores[i, j] = 0
                                p[i, j] = scores[i, j]
                        if shared_softmax:
                            reduce_tile(scores, pairs, sum_scratch, partial, rowsum, False)
                        else:
                            T.reduce_sum(scores, rowsum, dim=1)
                        for i in T.Parallel(16):
                            correction[i] = T.exp(previous[i] - maximum[i])
                            denom[i] = denom[i] * correction[i] + rowsum[i]
                        for i, d in T.Parallel(16, 256):
                            acc[i, d] *= correction[i]
                        if expanded_capacity and expanded:
                            T.sync_threads()
                            if partitions_per_cta == 2:
                                copy_register_tokens(ExpandedV, token_ids, k, Position[0] + row, kh)
                            else:
                                copy_expanded(ExpandedV, selected_tile, k, Position[0] + row, kh)
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                            T.sync_threads()
                            T.gemm(p, k, acc)
                        else:
                            if packed:
                                if single_buffer:
                                    T.ptx_wait_group(0)
                                T.sync_threads()
                                dequantize(raw_v, value_scales, k)
                                if explicit_barriers:
                                    # All probability and dequantized value writes must
                                    # finish before any warp starts the shared PV tile.
                                    T.sync_threads()
                                T.gemm(p, k, acc)
                            else:
                                T.gemm(p, v, acc)
                    for i, d in T.Parallel(16, 256):
                        if i < group_heads:
                            Out[row, kh * group_heads + i, split, d] = acc[i, d]
                    for i in T.Parallel(16):
                        if i < group_heads:
                            Max[row, kh * group_heads + i, split] = maximum[i]
                            Den[row, kh * group_heads + i, split] = denom[i]

    if expanded_capacity:

        @T.prim_func
        def main(
            Query: T.Tensor((m, query_heads, 256), T.float16),
            K: T.Tensor((capacity, 2, kv_width), kv_dtype),
            V: T.Tensor((capacity, 2, kv_width), kv_dtype),
            KS: T.Tensor((capacity, 2, 4), T.float16),
            VS: T.Tensor((capacity, 2, 4), T.float16),
            ExpandedK: T.Tensor((expanded_capacity, 2, 256), T.float16),
            ExpandedV: T.Tensor((expanded_capacity, 2, 256), T.float16),
            Selected: T.Tensor((m, 2051), T.int32),
            Position: T.Tensor((1,), T.int32),
            Max: T.Tensor((m, query_heads, splits), T.float32),
            Den: T.Tensor((m, query_heads, splits), T.float32),
            Out: T.Tensor((m, query_heads, splits, 256), T.float32),
        ):
            attend(Query, K, V, KS, VS, Selected, Position, Max, Den, Out, ExpandedK, ExpandedV)
    else:

        @T.prim_func
        def main(
            Query: T.Tensor((m, query_heads, 256), T.float16),
            K: T.Tensor((capacity, 2, kv_width), kv_dtype),
            V: T.Tensor((capacity, 2, kv_width), kv_dtype),
            KS: T.Tensor((capacity, 2, 4), T.float16),
            VS: T.Tensor((capacity, 2, 4), T.float16),
            Selected: T.Tensor((m, 2051), T.int32),
            Position: T.Tensor((1,), T.int32),
            Max: T.Tensor((m, query_heads, splits), T.float32),
            Den: T.Tensor((m, query_heads, splits), T.float32),
            Out: T.Tensor((m, query_heads, splits, 256), T.float32),
        ):
            attend(Query, K, V, KS, VS, Selected, Position, Max, Den, Out, K, V)

    if type(skip_empty) is not bool:
        raise ValueError("Invalid QSA empty partition policy")
    if skip_empty:
        if split_size is None or split_size <= 0:
            raise ValueError("Empty partition elision requires fixed QSA boundaries")
        from tvm import tirx as tir

        axes = {}

        def axis(node):
            if isinstance(node, tir.For) and node.thread_binding is not None:
                axes[node.thread_binding.thread_tag] = node.loop_var

        tir.stmt_functor.post_order_visit(main.body, axis)
        position = next(b for b in main.buffer_map.values() if b.name == "Position")
        cursor = tir.BufferLoad(position, [0]) + axes["blockIdx.x"] + 1
        length = tir.min(tir.floordiv(cursor, 4), 512) * 4 + tir.floormod(cursor, 4)

        def wrap(node):
            if isinstance(node, tir.SBlock) and node.name_hint == "tilelang_root":
                cond = axes["blockIdx.z"] * (split_size * partitions_per_cta) < length
                if min_position > 0:
                    cond = tir.And(
                        tir.BufferLoad(position, [0]) + axes["blockIdx.x"] >= min_position,
                        cond,
                    )
                if min_extent > 0:
                    cond = tir.And(
                        tir.BufferLoad(position, [0]) + m >= min_extent,
                        cond,
                    )
                return tir.SBlock(
                    node.iter_vars,
                    node.reads,
                    node.writes,
                    node.name_hint,
                    tir.IfThenElse(
                        cond,
                        node.body,
                        None,
                    ),
                    node.init,
                    node.alloc_buffers,
                    node.match_buffers,
                    node.annotations,
                )
            return None

        main = tir.PrimFunc(
            main.params,
            tir.stmt_functor.ir_transform(main.body, None, wrap),
            main.ret_type,
            main.buffer_map,
            main.attrs,
        )
    return main


def expand_prefill_kv(m, capacity, limit):
    """Dequantize the live prefill context prefix into two reusable FP16 workspaces."""
    if not 0 < limit <= capacity:
        raise ValueError("Invalid QSA expansion capacity")
    m = row_count(m, True)

    @T.prim_func
    def main(
        K: T.Tensor((capacity, 2, 64), T.uint32),
        V: T.Tensor((capacity, 2, 64), T.uint32),
        KS: T.Tensor((capacity, 2, 4), T.float16),
        VS: T.Tensor((capacity, 2, 4), T.float16),
        Position: T.Tensor((1,), T.int32),
        ExpandedK: T.Tensor((limit, 2, 256), T.float16),
        ExpandedV: T.Tensor((limit, 2, 256), T.float16),
    ):
        with T.Kernel(T.ceildiv(limit, 4), 2, threads=128) as (group, h):
            T.import_source(PACKED_SOURCE)
            pos = Position[0]
            end = T.min(pos + m, limit)
            if pos < limit and group * 4 < end:
                for row, lane in T.Parallel(4, 32, coalesced_width=T.int32(1)):
                    token = group * 4 + row
                    if token < end:
                        T.call_extern(
                            "void",
                            "qsa_dequant_store_eight",
                            T.access_ptr(ExpandedK[token, h, lane * 8], "w", 8),
                            K[token, h, lane * 2],
                            K[token, h, lane * 2 + 1],
                            T.reinterpret(T.uint16, KS[token, h, lane // 8]),
                        )
                        T.call_extern(
                            "void",
                            "qsa_dequant_store_eight",
                            T.access_ptr(ExpandedV[token, h, lane * 8], "w", 8),
                            V[token, h, lane * 2],
                            V[token, h, lane * 2 + 1],
                            T.reinterpret(T.uint16, VS[token, h, lane // 8]),
                        )

    return main


def dense_causal_qsa_attention(
    m: int,
    capacity: int,
    expanded_capacity: int = 8192,
    dense_limit: int = 2048,
    splits: int = 8,
    block_q: int = 4,
    block_k: int = 32,
    threads: int = 128,
    dynamic_rows: bool = True,
    fuse_gate: bool = False,
    qk_f16: bool = False,
    query_heads: int = 24,
):
    """GQA dense causal FlashAttention for QSA queries at Position + row < dense_limit.

    Each CTA processes block_q consecutive queries x (query_heads // 2) GQA query heads,
    using FullRow 64-row layout for (24 heads, block_q=5) or (16 heads, block_q=8), sharing
    each ExpandedK/ExpandedV tile across q_rows queries via cp.async with overlapped
    ExpandedV loading during QK + softmax.
    When fuse_gate is True, applies the sigmoid Gate and writes directly to Output for
    Position + m <= expanded_capacity (eliding sparse_merge).
    """
    geometry(m, capacity)
    if type(query_heads) is not int or query_heads not in (16, 24):
        raise ValueError("Invalid QSA query head count")
    group_heads = query_heads // 2
    use_fullrow = (query_heads == 24 and block_q == 5) or (query_heads == 16 and block_q == 8)
    if (
        not 0 < dense_limit <= expanded_capacity <= capacity
        or dense_limit > 2048
        or block_q not in (4, 5, 8)
        or (query_heads == 16 and block_q == 5)
        or block_k not in (32, 64)
        or threads not in (128, 256)
        or (use_fullrow and threads != 128)
    ):
        raise ValueError("Invalid dense causal QSA geometry")
    m = row_count(m, dynamic_rows)
    live_q_rows = block_q * group_heads
    q_rows = 64 if use_fullrow else live_q_rows
    policy = T.GemmWarpPolicy.FullRow if use_fullrow else T.GemmWarpPolicy.Square

    @T.macro
    def run_dense(Query, ExpandedK, ExpandedV, Position, Gate, Output, Max, Den, Out):
        with T.Kernel(T.ceildiv(m, block_q), 2, threads=threads) as (by, kh):
            pos0 = Position[0]
            q_start = by * block_q
            abs_start = pos0 + q_start
            live_extent = (pos0 + m <= expanded_capacity) if fuse_gate else True
            if abs_start < dense_limit and live_extent:
                q = T.alloc_shared((q_rows, 256), T.float16)
                k = T.alloc_shared((block_k, 256), T.float16)
                v = T.alloc_shared((block_k, 256), T.float16)
                p = (
                    T.alloc_fragment((q_rows, block_k), T.float16)
                    if use_fullrow
                    else T.alloc_shared((q_rows, block_k), T.float16)
                )
                scores_f16 = T.alloc_fragment((q_rows, block_k), T.float16) if qk_f16 else None
                scores = T.alloc_fragment((q_rows, block_k), T.float32)
                acc = T.alloc_fragment((q_rows, 256), T.float32)
                maximum = T.alloc_fragment((q_rows,), T.float32)
                denom = T.alloc_fragment((q_rows,), T.float32)
                previous = T.alloc_fragment((q_rows,), T.float32)
                correction = T.alloc_fragment((q_rows,), T.float32)
                rowsum = T.alloc_fragment((q_rows,), T.float32)
                scale_log2 = T.float32(0.0625 * 1.4426950408889634)
                for r, group in T.Parallel(q_rows, 32, coalesced_width=T.int32(1)):
                    qi = r // group_heads
                    hi = r % group_heads
                    live = r < live_q_rows and q_start + qi < m and abs_start + qi < dense_limit
                    T.ptx_cp_async(
                        T.access_ptr(q[r, group * 8], "w", 8),
                        T.access_ptr(
                            Query[
                                T.min(q_start + qi, m - 1),
                                kh * group_heads + T.min(hi, group_heads - 1),
                                group * 8,
                            ],
                            "r",
                            8,
                        ),
                        8,
                        predicate=live,
                    )
                T.ptx_commit_group()
                T.ptx_wait_group(0)
                T.sync_threads()
                if qk_f16:
                    for r, d in T.Parallel(q_rows, 256):
                        q[r, d] = T.cast(T.cast(q[r, d], T.float32) * scale_log2, T.float16)
                    T.sync_threads()
                T.clear(acc)
                T.clear(denom)
                T.fill(maximum, -3.402823466e38)
                max_k = T.min(T.min(pos0 + m, dense_limit), abs_start + block_q)
                for tile in T.serial(T.ceildiv(max_k, block_k)):
                    k_base = tile * block_k
                    T.sync_threads()
                    for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                        live_k = k_base + j < max_k
                        safe_k = T.min(k_base + j, expanded_capacity - 1)
                        T.ptx_cp_async(
                            T.access_ptr(k[j, group * 8], "w", 8),
                            T.access_ptr(ExpandedK[safe_k, kh, group * 8], "r", 8),
                            8,
                            predicate=live_k,
                        )
                    T.ptx_commit_group()
                    for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                        live_k = k_base + j < max_k
                        safe_k = T.min(k_base + j, expanded_capacity - 1)
                        T.ptx_cp_async(
                            T.access_ptr(v[j, group * 8], "w", 8),
                            T.access_ptr(ExpandedV[safe_k, kh, group * 8], "r", 8),
                            8,
                            predicate=live_k,
                        )
                    T.ptx_commit_group()
                    T.ptx_wait_group(1)
                    T.sync_threads()
                    if qk_f16:
                        T.gemm(q, k, scores_f16, transpose_B=True, clear_accum=True, policy=policy)
                    else:
                        T.gemm(q, k, scores, transpose_B=True, clear_accum=True, policy=policy)
                    for r in T.Parallel(q_rows):
                        previous[r] = maximum[r]
                    if k_base + block_k <= abs_start:
                        if qk_f16:
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.cast(scores_f16[r, j], T.float32)
                        else:
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] *= scale_log2
                        T.reduce_max(scores, maximum, dim=1, clear=False)
                        for r, j in T.Parallel(q_rows, block_k):
                            scores[r, j] = T.exp2(scores[r, j] - maximum[r])
                            p[r, j] = scores[r, j]
                    else:
                        for r, j in T.Parallel(q_rows, block_k):
                            raw_score = (
                                T.cast(scores_f16[r, j], T.float32)
                                if qk_f16
                                else scores[r, j] * scale_log2
                            )
                            scores[r, j] = T.if_then_else(
                                k_base + j <= abs_start + (r // group_heads) and k_base + j < max_k,
                                raw_score,
                                -3.402823466e38,
                            )
                        T.reduce_max(scores, maximum, dim=1, clear=False)
                        for r, j in T.Parallel(q_rows, block_k):
                            scores[r, j] = T.if_then_else(
                                k_base + j <= abs_start + (r // group_heads) and k_base + j < max_k,
                                T.exp2(scores[r, j] - maximum[r]),
                                T.float32(0),
                            )
                            p[r, j] = scores[r, j]
                    T.reduce_sum(scores, rowsum, dim=1)
                    for r in T.Parallel(q_rows):
                        correction[r] = T.exp2(previous[r] - maximum[r])
                        denom[r] = denom[r] * correction[r] + rowsum[r]
                    for r, d in T.Parallel(q_rows, 256):
                        acc[r, d] *= correction[r]
                    T.ptx_wait_group(0)
                    T.sync_threads()
                    T.gemm(p, v, acc, policy=policy)
                if fuse_gate:
                    for r, d in T.Parallel(q_rows, 256):
                        qi = r // group_heads
                        hi = r % group_heads
                        if r < live_q_rows and q_start + qi < m and abs_start + qi < dense_limit:
                            Output[q_start + qi, kh * group_heads + hi, d] = (
                                acc[r, d]
                                / T.max(denom[r], T.float32(1e-30))
                                / (
                                    T.float32(1.0)
                                    + T.exp(
                                        -T.cast(
                                            Gate[q_start + qi, kh * group_heads + hi, d], T.float32
                                        )
                                    )
                                )
                            )
                else:
                    for r, d in T.Parallel(q_rows, 256):
                        qi = r // group_heads
                        hi = r % group_heads
                        if r < live_q_rows and q_start + qi < m and abs_start + qi < dense_limit:
                            Out[q_start + qi, kh * group_heads + hi, 0, d] = acc[r, d]
                    for r in T.Parallel(q_rows):
                        qi = r // group_heads
                        hi = r % group_heads
                        if r < live_q_rows and q_start + qi < m and abs_start + qi < dense_limit:
                            Max[q_start + qi, kh * group_heads + hi, 0] = maximum[r]
                            Den[q_start + qi, kh * group_heads + hi, 0] = denom[r]

    if fuse_gate:

        @T.prim_func
        def dense_causal_qsa_fused(
            Query: T.Tensor((m, query_heads, 256), T.float16),
            ExpandedK: T.Tensor((expanded_capacity, 2, 256), T.float16),
            ExpandedV: T.Tensor((expanded_capacity, 2, 256), T.float16),
            Position: T.Tensor((1,), T.int32),
            Gate: T.Tensor((m, query_heads, 256), T.float16),
            Output: T.Tensor((m, query_heads, 256), T.float16),
        ):
            run_dense(
                Query, ExpandedK, ExpandedV, Position, Gate, Output, Position, Position, Position
            )

        return dense_causal_qsa_fused

    @T.prim_func
    def dense_causal_qsa(
        Query: T.Tensor((m, query_heads, 256), T.float16),
        ExpandedK: T.Tensor((expanded_capacity, 2, 256), T.float16),
        ExpandedV: T.Tensor((expanded_capacity, 2, 256), T.float16),
        Position: T.Tensor((1,), T.int32),
        Max: T.Tensor((m, query_heads, splits), T.float32),
        Den: T.Tensor((m, query_heads, splits), T.float32),
        Out: T.Tensor((m, query_heads, splits, 256), T.float32),
    ):
        run_dense(Query, ExpandedK, ExpandedV, Position, Query, Query, Max, Den, Out)

    return dense_causal_qsa


_BLOCKQ_UNION_SOURCE = r"""
template<int NWARPS>
__device__ __forceinline__ int qsa_compact_packed_n(
    const unsigned char* mask, int num_blks, unsigned short* union_out, int* warp_counts
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    constexpr int NTHREADS = NWARPS * 32;
    int total_written = 0;
    for (int base = 0; base < num_blks; base += NTHREADS) {
        int b = base + tid;
        unsigned char m = (b < num_blks) ? mask[b] : 0;
        bool active = (m != 0);
        unsigned ballot = __ballot_sync(0xffffffffu, active);
        int w_cnt = __popc(ballot);
        int w_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = w_cnt;
        __syncthreads();
        int w_off = 0;
        int chunk_tot = 0;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            int c = warp_counts[w];
            if (w < warp) w_off += c;
            chunk_tot += c;
        }
        if (active) {
            unsigned short packed = static_cast<unsigned short>((b & 0x7ff) | ((m & 0x1f) << 11));
            union_out[total_written + w_off + w_rank] = packed;
        }
        total_written += chunk_tot;
        __syncthreads();
    }
    return total_written;
}
__device__ __forceinline__ int qsa_compact_packed_4w(
    const unsigned char* mask, int num_blks, unsigned short* union_out, int* warp_counts
) {
    return qsa_compact_packed_n<4>(mask, num_blks, union_out, warp_counts);
}
__device__ __forceinline__ void qsa_load_tile_meta(
    const unsigned short* union_packed,
    int tile_base,
    int n_union,
    int blks_per_tile,
    int all_q_bits,
    int* tile_blks,
    unsigned char* tile_masks,
    int* tile_all_full
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        int active = (tid < blks_per_tile);
        int ub_idx = tile_base + tid;
        int b_id = -1;
        int m_bits = 0;
        if (active && ub_idx < n_union) {
            unsigned short p = union_packed[ub_idx];
            b_id = p & 0x7ff;
            m_bits = (p >> 11) & 0x1f;
        }
        if (active) {
            tile_blks[tid] = b_id;
            tile_masks[tid] = static_cast<unsigned char>(m_bits);
        }
        bool ok = (!active) || (b_id >= 0 && ((m_bits & all_q_bits) == all_q_bits));
        unsigned all_ok = __ballot_sync(0xffffffffu, ok);
        if (tid == 0) {
            tile_all_full[0] = (all_ok == 0xffffffffu) ? 1 : 0;
        }
    }
}
__device__ __forceinline__ int qsa_compact_split_4w(
    const unsigned char* mask, int num_blks, unsigned short* u_blks, unsigned char* u_masks, int* warp_counts
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int total_written = 0;
    for (int base = 0; base < num_blks; base += 128) {
        int b = base + tid;
        unsigned char m = (b < num_blks) ? mask[b] : 0;
        bool active = (m != 0);
        unsigned ballot = __ballot_sync(0xffffffffu, active);
        int w_cnt = __popc(ballot);
        int w_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = w_cnt;
        __syncthreads();
        int w_off = 0;
        int chunk_tot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int c = warp_counts[w];
            if (w < warp) w_off += c;
            chunk_tot += c;
        }
        if (active) {
            int idx = total_written + w_off + w_rank;
            u_blks[idx] = static_cast<unsigned short>(b);
            u_masks[idx] = m;
        }
        total_written += chunk_tot;
        __syncthreads();
    }
    return total_written;
}
__device__ __forceinline__ int qsa_compact_split_4w_tail(
    const unsigned char* mask, int num_blks, int tail_first_blk,
    unsigned short* u_blks, unsigned char* u_masks, int* warp_counts
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int total_written = 0;
    for (int base = 0; base < num_blks; base += 128) {
        int b = base + tid;
        unsigned char m = (b < num_blks) ? mask[b] : 0;
        bool active = (b < num_blks) && (m != 0 || b >= tail_first_blk);
        unsigned ballot = __ballot_sync(0xffffffffu, active);
        int w_cnt = __popc(ballot);
        int w_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = w_cnt;
        __syncthreads();
        int w_off = 0;
        int chunk_tot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int c = warp_counts[w];
            if (w < warp) w_off += c;
            chunk_tot += c;
        }
        if (active) {
            int idx = total_written + w_off + w_rank;
            u_blks[idx] = static_cast<unsigned short>(b);
            u_masks[idx] = m;
        }
        total_written += chunk_tot;
        __syncthreads();
    }
    return total_written;
}
__device__ __forceinline__ void qsa_load_tile_meta_split(
    const unsigned short* u_blks,
    const unsigned char* u_masks,
    int tile_base,
    int n_union,
    int blks_per_tile,
    int all_q_bits,
    int* tile_blks,
    unsigned char* tile_masks,
    int* tile_all_full
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        int active = (tid < blks_per_tile);
        int ub_idx = tile_base + tid;
        int b_id = -1;
        int m_bits = 0;
        if (active && ub_idx < n_union) {
            b_id = static_cast<int>(u_blks[ub_idx]);
            m_bits = static_cast<int>(u_masks[ub_idx]);
        }
        if (active) {
            tile_blks[tid] = b_id;
            tile_masks[tid] = static_cast<unsigned char>(m_bits);
        }
        bool ok = (!active) || (b_id >= 0 && ((m_bits & all_q_bits) == all_q_bits));
        unsigned all_ok = __ballot_sync(0xffffffffu, ok);
        if (tid == 0) {
            tile_all_full[0] = (all_ok == 0xffffffffu) ? 1 : 0;
        }
    }
}
"""


def sparse_attention_blockq_fused_gate(
    m: int,
    capacity: int,
    expanded_capacity: int = 8192,
    *,
    block_q: int = 5,
    block_k: int = 64,
    threads: int = 128,
    min_position: int = 2048,
    dynamic_rows: bool = True,
    qk_f16: bool = False,
    query_heads: int = 24,
    pipelined: bool = False,
):
    """Union-compacted FlashAttention-2 FullRow exact sparse QSA with fused Gate.

    Groups block_q consecutive queries (block_q=5 for 24 heads -> 60 live rows, or
    block_q=5/7 for 16 heads -> 40/56 live rows, padded to 64 rows, 4 warps x 16 rows
    FullRow with register P and warp-shuffle softmax) to share each ExpandedK/ExpandedV
    tile across block_q queries while applying each query's exact 4-token Selected block
    bitmask and pending tail mask. Supports expanded_capacity up to 16384 (12288 keeps
    <=76 KiB SMEM for 2 CTAs/SM on SM87).
    """
    geometry(m, capacity)
    if type(query_heads) is not int or query_heads not in (16, 24):
        raise ValueError("Invalid QSA query head count")
    group_heads = query_heads // 2
    valid_block_q = (5,) if query_heads == 24 else (5, 7, 8)
    if (
        not 0 < expanded_capacity <= min(capacity, 16384)
        or expanded_capacity % 4 != 0
        or block_q not in valid_block_q
        or block_k not in (32, 64)
        or threads != 128
        or min_position < 0
    ):
        raise ValueError("Invalid block-Q fused-gate sparse QSA geometry")
    m = row_count(m, dynamic_rows)
    live_q_rows = block_q * group_heads
    q_rows = 64
    max_blks = expanded_capacity // 4
    blks_per_tile = block_k // 4
    nwarps = threads // 32
    all_q_bits = (1 << block_q) - 1
    single_kv = block_k == 64
    split_union = expanded_capacity > 8192 or block_q > 5
    full_byte_mask = block_q == 8
    if pipelined and not (block_k == 32 and split_union and full_byte_mask and qk_f16):
        raise ValueError("Pipelined block-Q sparse QSA requires block_q=8, block_k=32, qk_f16=True")
    policy = T.GemmWarpPolicy.FullRow

    @T.prim_func
    def sparse_qsa_blockq_fused_gate(
        Query: T.Tensor((m, query_heads, 256), T.float16),
        ExpandedK: T.Tensor((expanded_capacity, 2, 256), T.float16),
        ExpandedV: T.Tensor((expanded_capacity, 2, 256), T.float16),
        Selected: T.Tensor((m, 2051), T.int32),
        Position: T.Tensor((1,), T.int32),
        Gate: T.Tensor((m, query_heads, 256), T.float16),
        Output: T.Tensor((m, query_heads, 256), T.float16),
    ):
        with T.Kernel(T.ceildiv(m, block_q), 2, threads=threads) as (by, kh):
            T.import_source(_BLOCKQ_UNION_SOURCE)
            pos0 = Position[0]
            q_start = by * block_q
            abs_start = pos0 + q_start
            if abs_start + block_q > min_position and pos0 + m <= expanded_capacity:
                q = T.alloc_shared((q_rows, 256), T.float16)
                k = T.alloc_shared((block_k, 256), T.float16)
                v = k if single_kv else T.alloc_shared((block_k, 256), T.float16)
                p = T.alloc_fragment((q_rows, block_k), T.float16)
                blk_mask = T.alloc_shared((max_blks,), T.uint8)
                union_packed = T.alloc_shared((max_blks,), T.uint16)
                if split_union:
                    union_masks = T.alloc_shared((max_blks,), T.uint8)
                if pipelined:
                    tile_blks_p = T.alloc_shared((2, blks_per_tile), T.int32)
                    tile_masks_p = T.alloc_shared((2, blks_per_tile), T.uint8)
                    tile_all_full_p = T.alloc_shared((2,), T.int32)
                else:
                    tile_blks = T.alloc_shared((blks_per_tile,), T.int32)
                    tile_masks = T.alloc_shared((blks_per_tile,), T.uint8)
                    tile_all_full = T.alloc_shared((1,), T.int32)
                warp_cnts = T.alloc_shared((nwarps,), T.int32)

                scores_f16 = T.alloc_fragment((q_rows, block_k), T.float16) if qk_f16 else None
                scores = T.alloc_fragment((q_rows, block_k), T.float32)
                acc = T.alloc_fragment((q_rows, 256), T.float32)
                maximum = T.alloc_fragment((q_rows,), T.float32)
                denom = T.alloc_fragment((q_rows,), T.float32)
                previous = T.alloc_fragment((q_rows,), T.float32)
                correction = T.alloc_fragment((q_rows,), T.float32)
                rowsum = T.alloc_fragment((q_rows,), T.float32)

                for r, group in T.Parallel(q_rows, 32, coalesced_width=T.int32(1)):
                    qi = r // group_heads
                    hi = r % group_heads
                    live = r < live_q_rows and q_start + qi < m and abs_start + qi >= min_position
                    T.ptx_cp_async(
                        T.access_ptr(q[r, group * 8], "w", 8),
                        T.access_ptr(
                            Query[
                                T.min(q_start + qi, m - 1),
                                kh * group_heads + T.min(hi, group_heads - 1),
                                group * 8,
                            ],
                            "r",
                            8,
                        ),
                        8,
                        predicate=live,
                    )
                T.ptx_commit_group()

                max_live_q = T.min(m - 1, q_start + block_q - 1)
                num_blks = (pos0 + max_live_q) // 4 + 1
                tid = T.get_thread_binding()
                for s in T.serial(T.ceildiv(max_blks, threads)):
                    idx = s * threads + tid
                    if idx < num_blks:
                        blk_mask[idx] = T.uint8(0)
                T.sync_threads()

                for qi in T.serial(block_q):
                    row = q_start + qi
                    cursor = pos0 + row
                    if row < m and cursor >= min_position:
                        n_full = T.min((cursor + 1) // 4, 512)
                        bit = T.uint8(1 << qi)
                        for s in T.unroll(512 // threads):
                            bi = s * threads + tid
                            if bi < n_full:
                                tok = Selected[row, bi * 4]
                                if tok >= 0:
                                    blk_mask[tok >> 2] = blk_mask[tok >> 2] | bit
                    T.sync_threads()

                if full_byte_mask:
                    tail_first_blk = (pos0 + q_start + 1) // 4
                    n_union = T.call_extern(
                        "int32",
                        "qsa_compact_split_4w_tail",
                        T.access_ptr(blk_mask[0], "r", max_blks),
                        num_blks,
                        tail_first_blk,
                        T.access_ptr(union_packed[0], "w", max_blks),
                        T.access_ptr(union_masks[0], "w", max_blks),
                        T.access_ptr(warp_cnts[0], "rw", nwarps),
                    )
                else:
                    if tid < block_q:
                        row = q_start + tid
                        cursor = pos0 + row
                        if row < m and cursor >= min_position and (cursor + 1) % 4 != 0:
                            tb = (cursor + 1) // 4
                            blk_mask[tb] = blk_mask[tb] | T.uint8(128)
                    T.sync_threads()

                    if split_union:
                        n_union = T.call_extern(
                            "int32",
                            "qsa_compact_split_4w",
                            T.access_ptr(blk_mask[0], "r", max_blks),
                            num_blks,
                            T.access_ptr(union_packed[0], "w", max_blks),
                            T.access_ptr(union_masks[0], "w", max_blks),
                            T.access_ptr(warp_cnts[0], "rw", nwarps),
                        )
                    else:
                        n_union = T.call_extern(
                            "int32",
                            "qsa_compact_packed_4w",
                            T.access_ptr(blk_mask[0], "r", max_blks),
                            num_blks,
                            T.access_ptr(union_packed[0], "w", max_blks),
                            T.access_ptr(warp_cnts[0], "rw", nwarps),
                        )

                T.ptx_wait_group(0)
                T.sync_threads()

                scale_log2 = T.float32(0.0625 * 1.4426950408889634)
                if qk_f16:
                    for r, d in T.Parallel(q_rows, 256):
                        q[r, d] = T.cast(T.cast(q[r, d], T.float32) * scale_log2, T.float16)
                    T.sync_threads()

                T.clear(acc)
                T.clear(denom)
                T.fill(maximum, -3.402823466e38)
                num_tiles = T.ceildiv(n_union, blks_per_tile)

                if pipelined:
                    if num_tiles > 0:
                        T.call_extern(
                            "void",
                            "qsa_load_tile_meta_split",
                            T.access_ptr(union_packed[0], "r", max_blks),
                            T.access_ptr(union_masks[0], "r", max_blks),
                            0,
                            n_union,
                            blks_per_tile,
                            all_q_bits,
                            T.access_ptr(tile_blks_p[0, 0], "w", blks_per_tile),
                            T.access_ptr(tile_masks_p[0, 0], "w", blks_per_tile),
                            T.access_ptr(tile_all_full_p[0], "w", 1),
                        )
                        T.sync_threads()
                        for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                            b_id = tile_blks_p[0, j // 4]
                            tok = b_id * 4 + (j % 4)
                            T.ptx_cp_async(
                                T.access_ptr(k[j, group * 8], "w", 8),
                                T.access_ptr(ExpandedK[T.max(tok, 0), kh, group * 8], "r", 8),
                                8,
                                predicate=b_id >= 0 and tok < expanded_capacity,
                            )
                        T.ptx_commit_group()

                    for tile in T.serial(num_tiles):
                        cur = tile & 1
                        nxt = cur ^ 1
                        has_next = tile + 1 < num_tiles
                        for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                            b_id = tile_blks_p[cur, j // 4]
                            tok = b_id * 4 + (j % 4)
                            T.ptx_cp_async(
                                T.access_ptr(v[j, group * 8], "w", 8),
                                T.access_ptr(ExpandedV[T.max(tok, 0), kh, group * 8], "r", 8),
                                8,
                                predicate=b_id >= 0 and tok < expanded_capacity,
                            )
                        T.ptx_commit_group()
                        if has_next:
                            T.call_extern(
                                "void",
                                "qsa_load_tile_meta_split",
                                T.access_ptr(union_packed[0], "r", max_blks),
                                T.access_ptr(union_masks[0], "r", max_blks),
                                (tile + 1) * blks_per_tile,
                                n_union,
                                blks_per_tile,
                                all_q_bits,
                                T.access_ptr(tile_blks_p[nxt, 0], "w", blks_per_tile),
                                T.access_ptr(tile_masks_p[nxt, 0], "w", blks_per_tile),
                                T.access_ptr(tile_all_full_p[nxt], "w", 1),
                            )
                        T.ptx_wait_group(1)
                        T.sync_threads()

                        T.gemm(q, k, scores_f16, transpose_B=True, clear_accum=True, policy=policy)
                        T.sync_threads()

                        if has_next:
                            for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                                b_id = tile_blks_p[nxt, j // 4]
                                tok = b_id * 4 + (j % 4)
                                T.ptx_cp_async(
                                    T.access_ptr(k[j, group * 8], "w", 8),
                                    T.access_ptr(ExpandedK[T.max(tok, 0), kh, group * 8], "r", 8),
                                    8,
                                    predicate=b_id >= 0 and tok < expanded_capacity,
                                )
                            T.ptx_commit_group()

                        for r in T.Parallel(q_rows):
                            previous[r] = maximum[r]
                        if tile_all_full_p[cur] == 1:
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.cast(scores_f16[r, j], T.float32)
                            T.reduce_max(scores, maximum, dim=1, clear=False)
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.exp2(scores[r, j] - maximum[r])
                                p[r, j] = scores[r, j]
                        else:
                            last_blk = tile_blks_p[cur, blks_per_tile - 1]
                            is_interior = last_blk >= 0 and last_blk < tail_first_blk
                            if is_interior:
                                for r, j in T.Parallel(q_rows, block_k):
                                    qi = r // group_heads
                                    valid = (
                                        (T.cast(tile_masks_p[cur, j // 4], T.int32) >> qi) & 1
                                    ) != 0
                                    scores[r, j] = T.if_then_else(
                                        valid,
                                        T.cast(scores_f16[r, j], T.float32),
                                        -3.402823466e38,
                                    )
                            else:
                                for r, j in T.Parallel(q_rows, block_k):
                                    qi = r // group_heads
                                    cursor = abs_start + qi
                                    full_end = ((cursor + 1) // 4) * 4
                                    b_id = tile_blks_p[cur, j // 4]
                                    tok = b_id * 4 + (j % 4)
                                    m_byte = tile_masks_p[cur, j // 4]
                                    valid = b_id >= 0 and (
                                        ((T.cast(m_byte, T.int32) >> qi) & 1) != 0
                                        or (tok >= full_end and tok <= cursor)
                                    )
                                    scores[r, j] = T.if_then_else(
                                        valid,
                                        T.cast(scores_f16[r, j], T.float32),
                                        -3.402823466e38,
                                    )
                            T.reduce_max(scores, maximum, dim=1, clear=False)
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.if_then_else(
                                    scores[r, j] > T.float32(-1e30),
                                    T.exp2(scores[r, j] - maximum[r]),
                                    T.float32(0),
                                )
                                p[r, j] = scores[r, j]
                        T.reduce_sum(scores, rowsum, dim=1)
                        for r in T.Parallel(q_rows):
                            correction[r] = T.exp2(previous[r] - maximum[r])
                            denom[r] = denom[r] * correction[r] + rowsum[r]
                        for r, d in T.Parallel(q_rows, 256):
                            acc[r, d] *= correction[r]
                        if has_next:
                            T.ptx_wait_group(1)
                        else:
                            T.ptx_wait_group(0)
                        T.sync_threads()
                        T.gemm(p, v, acc, policy=policy)
                        T.sync_threads()
                else:
                    for tile in T.serial(num_tiles):
                        T.sync_threads()
                        if split_union:
                            T.call_extern(
                                "void",
                                "qsa_load_tile_meta_split",
                                T.access_ptr(union_packed[0], "r", max_blks),
                                T.access_ptr(union_masks[0], "r", max_blks),
                                tile * blks_per_tile,
                                n_union,
                                blks_per_tile,
                                all_q_bits,
                                T.access_ptr(tile_blks[0], "w", blks_per_tile),
                                T.access_ptr(tile_masks[0], "w", blks_per_tile),
                                T.access_ptr(tile_all_full[0], "w", 1),
                            )
                        else:
                            T.call_extern(
                                "void",
                                "qsa_load_tile_meta",
                                T.access_ptr(union_packed[0], "r", max_blks),
                                tile * blks_per_tile,
                                n_union,
                                blks_per_tile,
                                all_q_bits,
                                T.access_ptr(tile_blks[0], "w", blks_per_tile),
                                T.access_ptr(tile_masks[0], "w", blks_per_tile),
                                T.access_ptr(tile_all_full[0], "w", 1),
                            )
                        T.sync_threads()

                        for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                            b_id = tile_blks[j // 4]
                            tok = b_id * 4 + (j % 4)
                            live_k = b_id >= 0 and tok < expanded_capacity
                            T.ptx_cp_async(
                                T.access_ptr(k[j, group * 8], "w", 8),
                                T.access_ptr(ExpandedK[T.max(tok, 0), kh, group * 8], "r", 8),
                                8,
                                predicate=live_k,
                            )
                        T.ptx_commit_group()
                        if not single_kv:
                            for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                                b_id = tile_blks[j // 4]
                                tok = b_id * 4 + (j % 4)
                                live_k = b_id >= 0 and tok < expanded_capacity
                                T.ptx_cp_async(
                                    T.access_ptr(v[j, group * 8], "w", 8),
                                    T.access_ptr(ExpandedV[T.max(tok, 0), kh, group * 8], "r", 8),
                                    8,
                                    predicate=live_k,
                                )
                            T.ptx_commit_group()
                            T.ptx_wait_group(1)
                        else:
                            T.ptx_wait_group(0)
                        T.sync_threads()

                        if qk_f16:
                            T.gemm(
                                q, k, scores_f16, transpose_B=True, clear_accum=True, policy=policy
                            )
                        else:
                            T.gemm(q, k, scores, transpose_B=True, clear_accum=True, policy=policy)
                        if single_kv:
                            T.sync_threads()
                            for j, group in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
                                b_id = tile_blks[j // 4]
                                tok = b_id * 4 + (j % 4)
                                live_k = b_id >= 0 and tok < expanded_capacity
                                T.ptx_cp_async(
                                    T.access_ptr(v[j, group * 8], "w", 8),
                                    T.access_ptr(ExpandedV[T.max(tok, 0), kh, group * 8], "r", 8),
                                    8,
                                    predicate=live_k,
                                )
                            T.ptx_commit_group()

                        for r in T.Parallel(q_rows):
                            previous[r] = maximum[r]
                        if tile_all_full[0] == 1:
                            if qk_f16:
                                for r, j in T.Parallel(q_rows, block_k):
                                    scores[r, j] = T.cast(scores_f16[r, j], T.float32)
                            else:
                                for r, j in T.Parallel(q_rows, block_k):
                                    scores[r, j] *= scale_log2
                            T.reduce_max(scores, maximum, dim=1, clear=False)
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.exp2(scores[r, j] - maximum[r])
                                p[r, j] = scores[r, j]
                        else:
                            for r, j in T.Parallel(q_rows, block_k):
                                qi = r // group_heads
                                cursor = abs_start + qi
                                full_end = ((cursor + 1) // 4) * 4
                                b_id = tile_blks[j // 4]
                                tok = b_id * 4 + (j % 4)
                                m_byte = tile_masks[j // 4]
                                valid = b_id >= 0 and (
                                    ((T.cast(m_byte, T.int32) >> qi) & 1) != 0
                                    or (tok >= full_end and tok <= cursor)
                                )
                                raw_score = (
                                    T.cast(scores_f16[r, j], T.float32)
                                    if qk_f16
                                    else scores[r, j] * scale_log2
                                )
                                scores[r, j] = T.if_then_else(valid, raw_score, -3.402823466e38)
                            T.reduce_max(scores, maximum, dim=1, clear=False)
                            for r, j in T.Parallel(q_rows, block_k):
                                scores[r, j] = T.if_then_else(
                                    scores[r, j] > T.float32(-1e30),
                                    T.exp2(scores[r, j] - maximum[r]),
                                    T.float32(0),
                                )
                                p[r, j] = scores[r, j]
                        T.reduce_sum(scores, rowsum, dim=1)
                        for r in T.Parallel(q_rows):
                            correction[r] = T.exp2(previous[r] - maximum[r])
                            denom[r] = denom[r] * correction[r] + rowsum[r]
                        for r, d in T.Parallel(q_rows, 256):
                            acc[r, d] *= correction[r]
                        T.ptx_wait_group(0)
                        T.sync_threads()
                        T.gemm(p, v, acc, policy=policy)

                for r, d in T.Parallel(q_rows, 256):
                    qi = r // group_heads
                    hi = r % group_heads
                    if r < live_q_rows and q_start + qi < m and abs_start + qi >= min_position:
                        Output[q_start + qi, kh * group_heads + hi, d] = (
                            acc[r, d]
                            / T.max(denom[r], T.float32(1e-30))
                            / (
                                T.float32(1.0)
                                + T.exp(
                                    -T.cast(Gate[q_start + qi, kh * group_heads + hi, d], T.float32)
                                )
                            )
                        )

    return sparse_qsa_blockq_fused_gate


_VERIFY_UNION_SOURCE = (
    PACKED_SOURCE
    + r"""
__device__ __forceinline__ int qsa_compact_slice_4w(
    const unsigned char* mask,
    int num_blks,
    int tail_first_blk,
    int split,
    int splits,
    unsigned short* u_blks,
    unsigned char* u_masks,
    int* warp_counts
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int local_tot = 0;
    for (int base = 0; base < num_blks; base += 128) {
        int b = base + tid;
        bool active = (b < num_blks) && (mask[b] != 0 || b >= tail_first_blk);
        local_tot += active ? 1 : 0;
    }
    local_tot += __shfl_xor_sync(0xffffffffu, local_tot, 16);
    local_tot += __shfl_xor_sync(0xffffffffu, local_tot, 8);
    local_tot += __shfl_xor_sync(0xffffffffu, local_tot, 4);
    local_tot += __shfl_xor_sync(0xffffffffu, local_tot, 2);
    local_tot += __shfl_xor_sync(0xffffffffu, local_tot, 1);
    if (lane == 0) warp_counts[warp] = local_tot;
    __syncthreads();
    int total_union = warp_counts[0] + warp_counts[1] + warp_counts[2] + warp_counts[3];
    __syncthreads();
    if (total_union == 0) return 0;
    int s_start = (total_union * split) / splits;
    int s_end = (total_union * (split + 1)) / splits;
    if (s_start >= s_end) return 0;

    int running = 0;
    for (int base = 0; base < num_blks; base += 128) {
        int b = base + tid;
        unsigned char m = (b < num_blks) ? mask[b] : 0;
        bool active = (b < num_blks) && (m != 0 || b >= tail_first_blk);
        unsigned ballot = __ballot_sync(0xffffffffu, active);
        int w_cnt = __popc(ballot);
        int w_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_counts[warp] = w_cnt;
        __syncthreads();
        int w_off = 0;
        int chunk_tot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int c = warp_counts[w];
            if (w < warp) w_off += c;
            chunk_tot += c;
        }
        if (active) {
            int gidx = running + w_off + w_rank;
            if (gidx >= s_start && gidx < s_end) {
                int lidx = gidx - s_start;
                u_blks[lidx] = static_cast<unsigned short>(b);
                u_masks[lidx] = m;
            }
        }
        running += chunk_tot;
        __syncthreads();
        if (running >= s_end) break;
    }
    return s_end - s_start;
}
__device__ __forceinline__ void qsa_load_tile_meta_v(
    const unsigned short* u_blks,
    const unsigned char* u_masks,
    int tile_base,
    int n_slice,
    int blks_per_tile,
    int all_q_bits,
    int* tile_blks,
    unsigned char* tile_masks,
    int* tile_all_full
) {
    int tid = threadIdx.x;
    if (tid < 32) {
        int active = (tid < blks_per_tile);
        int ub_idx = tile_base + tid;
        int b_id = -1;
        int m_bits = 0;
        if (active && ub_idx < n_slice) {
            b_id = static_cast<int>(u_blks[ub_idx]);
            m_bits = static_cast<int>(u_masks[ub_idx]);
        }
        if (active) {
            tile_blks[tid] = b_id;
            tile_masks[tid] = static_cast<unsigned char>(m_bits);
        }
        bool ok = (!active) || (b_id >= 0 && ((m_bits & all_q_bits) == all_q_bits));
        unsigned all_ok = __ballot_sync(0xffffffffu, ok);
        if (tid == 0) {
            tile_all_full[0] = (all_ok == 0xffffffffu) ? 1 : 0;
        }
    }
}
"""
)


@orin_jit
def verify_sparse_blockq_i8(
    m: int,
    capacity: int,
    *,
    splits: int = 8,
    block_k: int = 32,
    query_heads: int = 16,
    dynamic_rows: bool = True,
):
    """Union-compacted block_q=8 INT8-KV sparse QSA for multi-token verification.

    Shares each packed INT8 KV gather and dequantization across up to 8 consecutive
    verification queries while preserving per-query Selected block masks and causal
    pending tails. Outputs (Max, Den, Out) for sparse_merge(split_size=None).
    """
    geometry(m, capacity)
    if type(query_heads) is not int or query_heads != 16:
        raise ValueError("verify_sparse_blockq_i8 requires 16 query heads (8 per KV head)")
    if splits not in (1, 2, 4, 8) or block_k != 32:
        raise ValueError("Invalid verify_sparse_blockq_i8 split/tile geometry")
    group_heads = query_heads // 2
    block_q = 8
    q_rows = 64
    max_blks = capacity // 4
    max_slice = (min(max_blks, block_q * 512 + 8) + splits - 1) // splits + 1
    blks_per_tile = block_k // 4
    m_sym = row_count(m, dynamic_rows)
    policy = T.GemmWarpPolicy.FullRow

    @T.macro
    def dequant_tile(raw, scales, out_fp16):
        for j, wp in T.Parallel(block_k, 32, coalesced_width=T.int32(1)):
            T.call_extern(
                "void",
                "qsa_dequant_store_eight",
                T.access_ptr(out_fp16[j, wp * 8], "w", 8),
                raw[j, wp * 2],
                raw[j, wp * 2 + 1],
                T.reinterpret(T.uint16, scales[j, wp // 8]),
            )

    @T.prim_func
    def main(
        Query: T.Tensor((m_sym, query_heads, 256), T.float16),
        K: T.Tensor((capacity, 2, 64), T.uint32),
        V: T.Tensor((capacity, 2, 64), T.uint32),
        KS: T.Tensor((capacity, 2, 4), T.float16),
        VS: T.Tensor((capacity, 2, 4), T.float16),
        Selected: T.Tensor((m_sym, 2051), T.int32),
        Position: T.Tensor((1,), T.int32),
        Max: T.Tensor((m_sym, query_heads, splits), T.float32),
        Den: T.Tensor((m_sym, query_heads, splits), T.float32),
        Out: T.Tensor((m_sym, query_heads, splits, 256), T.float32),
    ):
        with T.Kernel(T.ceildiv(m_sym, block_q), 2, splits, threads=128) as (by, kh, split):
            T.import_source(_VERIFY_UNION_SOURCE)
            q = T.alloc_shared((q_rows, 256), T.float16)
            kv = T.alloc_shared((block_k, 256), T.float16)
            raw = T.alloc_shared((block_k, 64), T.uint32)
            key_scales = T.alloc_shared((block_k, 4), T.float16)
            val_scales = T.alloc_shared((block_k, 4), T.float16)
            blk_mask = T.alloc_shared((max_blks,), T.uint8)
            u_blks = T.alloc_shared((max_slice,), T.uint16)
            u_masks = T.alloc_shared((max_slice,), T.uint8)
            tile_blks = T.alloc_shared((blks_per_tile,), T.int32)
            tile_masks = T.alloc_shared((blks_per_tile,), T.uint8)
            tile_all_full = T.alloc_shared((1,), T.int32)
            warp_cnts = T.alloc_shared((4,), T.int32)

            q_start = by * block_q
            if q_start < m_sym:
                pos0 = Position[0]
                abs_start = pos0 + q_start
                live_q = T.min(block_q, m_sym - q_start)

                p = T.alloc_fragment((q_rows, block_k), T.float16)
                scores_f16 = T.alloc_fragment((q_rows, block_k), T.float16)
                scores = T.alloc_fragment((q_rows, block_k), T.float32)
                acc = T.alloc_fragment((q_rows, 256), T.float32)
                maximum = T.alloc_fragment((q_rows,), T.float32)
                denom = T.alloc_fragment((q_rows,), T.float32)
                previous = T.alloc_fragment((q_rows,), T.float32)
                correction = T.alloc_fragment((q_rows,), T.float32)
                rowsum = T.alloc_fragment((q_rows,), T.float32)

                for r, group in T.Parallel(q_rows, 32, coalesced_width=T.int32(1)):
                    qi = r // group_heads
                    hi = r % group_heads
                    live = qi < live_q
                    T.ptx_cp_async(
                        T.access_ptr(q[r, group * 8], "w", 8),
                        T.access_ptr(
                            Query[T.min(q_start + qi, m_sym - 1), kh * group_heads + hi, group * 8],
                            "r",
                            8,
                        ),
                        8,
                        predicate=live,
                    )
                T.ptx_commit_group()

                max_live_q = q_start + live_q - 1
                num_blks = (pos0 + max_live_q) // 4 + 1
                tid = T.get_thread_binding()
                for s in T.serial(T.ceildiv(max_blks, 128)):
                    idx = s * 128 + tid
                    if idx < num_blks:
                        blk_mask[idx] = T.uint8(0)
                T.sync_threads()

                for qi in T.serial(block_q):
                    row = q_start + qi
                    if row < m_sym:
                        cursor = pos0 + row
                        n_full = T.min((cursor + 1) // 4, 512)
                        bit = T.uint8(1 << qi)
                        for s in T.unroll(4):
                            bi = s * 128 + tid
                            if bi < n_full:
                                tok = Selected[row, bi * 4]
                                if tok >= 0:
                                    blk_mask[tok >> 2] = blk_mask[tok >> 2] | bit
                    T.sync_threads()

                tail_first_blk = (pos0 + q_start + 1) // 4
                n_slice = T.call_extern(
                    "int32",
                    "qsa_compact_slice_4w",
                    T.access_ptr(blk_mask[0], "r", max_blks),
                    num_blks,
                    tail_first_blk,
                    split,
                    splits,
                    T.access_ptr(u_blks[0], "w", max_slice),
                    T.access_ptr(u_masks[0], "w", max_slice),
                    T.access_ptr(warp_cnts[0], "rw", 4),
                )

                T.ptx_wait_group(0)
                T.sync_threads()

                scale_log2 = T.float32(0.0625 * 1.4426950408889634)
                for r, d in T.Parallel(q_rows, 256):
                    q[r, d] = T.cast(T.cast(q[r, d], T.float32) * scale_log2, T.float16)
                T.sync_threads()

                T.clear(acc)
                T.clear(denom)
                T.fill(maximum, -3.402823466e38)
                all_q_bits = (1 << live_q) - 1
                num_tiles = T.ceildiv(n_slice, blks_per_tile)

                for tile in T.serial(num_tiles):
                    T.sync_threads()
                    T.call_extern(
                        "void",
                        "qsa_load_tile_meta_v",
                        T.access_ptr(u_blks[0], "r", max_slice),
                        T.access_ptr(u_masks[0], "r", max_slice),
                        tile * blks_per_tile,
                        n_slice,
                        blks_per_tile,
                        all_q_bits,
                        T.access_ptr(tile_blks[0], "w", blks_per_tile),
                        T.access_ptr(tile_masks[0], "w", blks_per_tile),
                        T.access_ptr(tile_all_full[0], "w", 1),
                    )
                    T.sync_threads()
                    for j, seg in T.Parallel(block_k, 16):
                        b_id = tile_blks[j // 4]
                        tok = b_id * 4 + (j % 4)
                        valid = b_id >= 0 and tok < capacity
                        safe = T.max(tok, 0)
                        T.ptx_cp_async(
                            T.access_ptr(raw[j, seg * 4], "w", 4),
                            T.access_ptr(K[safe, kh, seg * 4], "r", 4),
                            4,
                            predicate=valid,
                        )
                    for j in T.Parallel(block_k):
                        b_id = tile_blks[j // 4]
                        tok = b_id * 4 + (j % 4)
                        valid = b_id >= 0 and tok < capacity
                        safe = T.max(tok, 0)
                        T.ptx_cp_async(
                            T.access_ptr(key_scales[j, 0], "w", 4),
                            T.access_ptr(KS[safe, kh, 0], "r", 4),
                            4,
                            predicate=valid,
                        )
                        T.ptx_cp_async(
                            T.access_ptr(val_scales[j, 0], "w", 4),
                            T.access_ptr(VS[safe, kh, 0], "r", 4),
                            4,
                            predicate=valid,
                        )
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                    T.sync_threads()
                    dequant_tile(raw, key_scales, kv)
                    T.sync_threads()
                    # Single raw buffer (<=74 KiB SMEM -> 2 CTAs/SM at 64K ctx): overlap V gather with QK+softmax.
                    for j, seg in T.Parallel(block_k, 16):
                        b_id = tile_blks[j // 4]
                        tok = b_id * 4 + (j % 4)
                        valid = b_id >= 0 and tok < capacity
                        safe = T.max(tok, 0)
                        T.ptx_cp_async(
                            T.access_ptr(raw[j, seg * 4], "w", 4),
                            T.access_ptr(V[safe, kh, seg * 4], "r", 4),
                            4,
                            predicate=valid,
                        )
                    T.ptx_commit_group()

                    T.gemm(q, kv, scores_f16, transpose_B=True, clear_accum=True, policy=policy)
                    T.sync_threads()

                    for r in T.Parallel(q_rows):
                        previous[r] = maximum[r]
                    last_blk = tile_blks[blks_per_tile - 1]
                    is_interior = last_blk >= 0 and last_blk < tail_first_blk
                    if tile_all_full[0] == 1 and is_interior:
                        for r, j in T.Parallel(q_rows, block_k):
                            scores[r, j] = T.cast(scores_f16[r, j], T.float32)
                        T.reduce_max(scores, maximum, dim=1, clear=False)
                        for r, j in T.Parallel(q_rows, block_k):
                            scores[r, j] = T.exp2(scores[r, j] - maximum[r])
                            p[r, j] = scores[r, j]
                    else:
                        for r, j in T.Parallel(q_rows, block_k):
                            qi = r // group_heads
                            cursor = abs_start + qi
                            full_end = ((cursor + 1) // 4) * 4
                            b_id = tile_blks[j // 4]
                            tok = b_id * 4 + (j % 4)
                            m_byte = tile_masks[j // 4]
                            valid = b_id >= 0 and (
                                ((T.cast(m_byte, T.int32) >> qi) & 1) != 0
                                or (tok >= full_end and tok <= cursor)
                            )
                            scores[r, j] = T.if_then_else(
                                valid, T.cast(scores_f16[r, j], T.float32), -3.402823466e38
                            )
                        T.reduce_max(scores, maximum, dim=1, clear=False)
                        for r, j in T.Parallel(q_rows, block_k):
                            scores[r, j] = T.if_then_else(
                                scores[r, j] > T.float32(-1e30),
                                T.exp2(scores[r, j] - maximum[r]),
                                T.float32(0),
                            )
                            p[r, j] = scores[r, j]
                    T.reduce_sum(scores, rowsum, dim=1)
                    for r in T.Parallel(q_rows):
                        correction[r] = T.exp2(previous[r] - maximum[r])
                        denom[r] = denom[r] * correction[r] + rowsum[r]
                    for r, d in T.Parallel(q_rows, 256):
                        acc[r, d] *= correction[r]

                    T.ptx_wait_group(0)
                    T.sync_threads()
                    dequant_tile(raw, val_scales, kv)
                    T.sync_threads()
                    T.gemm(p, kv, acc, policy=policy)

                ln2 = T.float32(0.6931471805599453)
                for r in T.Parallel(q_rows):
                    qi = r // group_heads
                    hi = r % group_heads
                    if qi < live_q:
                        Max[q_start + qi, kh * group_heads + hi, split] = T.if_then_else(
                            denom[r] > T.float32(0.0), maximum[r] * ln2, T.float32(-3.402823466e38)
                        )
                        Den[q_start + qi, kh * group_heads + hi, split] = denom[r]
                for r, d in T.Parallel(q_rows, 256):
                    qi = r // group_heads
                    hi = r % group_heads
                    if qi < live_q:
                        Out[q_start + qi, kh * group_heads + hi, split, d] = acc[r, d]

    return main
