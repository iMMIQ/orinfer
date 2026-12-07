"""Signed block128 rotation and row A8 with exact FP16 materialization boundaries."""

import tilelang
import tilelang.language as T
from orinfer_build.compiler.cuda.common import orin_jit
from kernels.shared.rows import row_count


REGISTER_ROTATION_SOURCE = """
__device__ __forceinline__ void orinfer_fht128(float* values, int size) {
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        #pragma unroll
        for (int i = 0; i < size; ++i) {
            values[i] = __shfl_xor_sync(0xffffffff, values[i], 1 << stage)
                      + values[i] * (1 - 2 * ((int(threadIdx.x) >> stage) & 1));
        }
    }
    #pragma unroll
    for (int i = 0; i < size; i += 4) {
        float x0 = values[i], x1 = values[i+1], x2 = values[i+2], x3 = values[i+3];
        float a = x1 + x0, b = x0 - x1, c = x3 + x2, d = x2 - x3;
        values[i] = c + a;
        values[i+1] = d + b;
        values[i+2] = a - c;
        values[i+3] = b - d;
    }
}
__device__ __forceinline__ float orinfer_rotation_max(const float* values, int size) {
    float result = 0;
    #pragma unroll
    for (int i = 0; i < size; ++i) result = fmaxf(result, fabsf(values[i]));
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        result = fmaxf(result, __shfl_xor_sync(0xffffffff, result, mask));
    return result;
}
"""


def _register_block_rotation(width, inputs, threads, swiglu, plane_rows=0):
    """Share the register butterflies and FP16 boundaries across row and tile CTAs."""
    local_width = width // threads

    @T.macro
    def transform(X, Signs, row, offset, values, maxima, maximum):
        T.import_source(REGISTER_ROTATION_SOURCE)
        lane = T.get_thread_binding()
        for i in T.unroll(local_width):
            k = offset + (i // 4) * (threads * 4) + (lane // 32) * 128 + (i % 4) * 32 + lane % 32
            values[i] = 0
            if k < inputs:
                if swiglu:
                    gate = T.cast(X[row, k], T.float32)
                    e = T.exp(-T.abs(gate))
                    sigmoid = T.if_then_else(gate >= 0, 1 / (1 + e), e / (1 + e))
                    value = T.cast(
                        T.cast(
                            (gate * sigmoid)
                            * T.cast(
                                X[row + plane_rows, k] if plane_rows else X[row, k + inputs],
                                T.float32,
                            ),
                            T.float16,
                        ),
                        T.float32,
                    )
                    values[i] = value * T.cast(Signs[k], T.float32)
                else:
                    values[i] = T.cast(X[row, k], T.float32) * T.cast(Signs[k], T.float32)
        T.evaluate(
            T.call_extern(
                "void",
                "orinfer_fht128",
                T.access_ptr(values[0], "rw", local_width),
                local_width,
            )
        )
        for i in T.unroll(local_width):
            values[i] = T.cast(T.cast(values[i] * 0.08838834764831845, T.float16), T.float32)
        maximum[0] = T.call_pure_extern(
            "float32",
            "orinfer_rotation_max",
            T.access_ptr(values[0], "r", local_width),
            local_width,
        )
        if lane % 32 == 0:
            maxima[lane // 32] = maximum[0]
        T.sync_threads()
        maximum[0] = maxima[0]
        for i in T.unroll(1, threads // 32):
            maximum[0] = T.max(maximum[0], maxima[i])

    return transform


def _register_rotation_a8(capacity, inputs, swiglu, reciprocal, dynamic_rows):
    """Keep complete block128 butterflies in each warp's registers.

    Coordinates 0/32/64/96 of each butterfly belong to one thread. The first
    five stages use shuffles; the last two use its four local values. Padding
    completes the last warp's block without changing the row-wide A8 scale.
    """
    m = row_count(capacity, dynamic_rows)
    threads = 128
    width = ((inputs + threads * 4 - 1) // (threads * 4)) * threads * 4
    local_width = width // threads
    transform = _register_block_rotation(width, inputs, threads, swiglu)

    @T.prim_func
    def main(
        X: T.Tensor((m, inputs * (2 if swiglu else 1)), T.float16),
        Signs: T.Tensor((inputs,), T.int8),
        Q: T.Tensor((m, inputs), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            values = T.alloc_local((local_width,), T.float32)
            maxima = T.alloc_shared((threads // 32,), T.float32)
            maximum = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            lane = T.get_thread_binding()
            transform(X, Signs, row, 0, values, maxima, maximum)
            scale[0] = _rotation_scale(maximum[0])
            if lane == 0:
                S[row, 0] = scale[0]
            if reciprocal:
                inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for i in T.unroll(local_width):
                k = (i // 4) * (threads * 4) + (lane // 32) * 128 + (i % 4) * 32 + lane % 32
                if k < inputs:
                    if reciprocal:
                        Q[row, k] = T.cast(_rotation_code(values[i], scale[0], inv[0]), T.int8)
                    else:
                        ratio = T.call_extern(
                            "float32", "__fdiv_rn", values[i], T.cast(scale[0], T.float32)
                        )
                        Q[row, k] = T.cast(T.max(-127.0, T.min(127.0, T.round(ratio))), T.int8)

    return main


def _rotation_scale(maximum):
    return T.if_then_else(
        maximum > 0,
        T.max(T.call_extern("float32", "__fdiv_rn", maximum, 127.0), 2**-24),
        1.0,
    )


@T.macro
def _rotation_code(value, scale, inv):
    # Materialize the ratio once in TIR. An ordinary Python expression helper
    # can duplicate the opaque rounded-division call when the guard is inlined.
    operand = T.cast(value, T.float32)
    divisor = T.cast(scale, T.float32)
    ratio = operand * inv
    adjusted = T.if_then_else(
        T.abs(ratio - T.round(ratio)) >= 0.5 - 2**-14,
        T.call_extern("float32", "__fdiv_rn", operand, divisor),
        ratio,
    )
    return T.max(-127.0, T.min(127.0, T.round(adjusted)))


def block_hadamard(width):
    """Unscaled block128 butterflies, also used by inverse weight gathers."""

    @T.macro
    def transform(values, current):
        for stage in T.unroll(5):
            for k in T.Parallel(width):
                other = T.call_pure_extern(
                    "float32", "__shfl_xor_sync", T.uint32(0xFFFFFFFF), values[k], 1 << stage, 32
                )
                values[k] = other + values[k] * (1 - 2 * ((k >> stage) & 1))
        for stage in T.unroll(5, 7):
            T.copy(values, current)
            T.sync_threads()
            for k in T.Parallel(width):
                values[k] = current[k ^ (1 << stage)] + values[k] * (1 - 2 * ((k >> stage) & 1))
            T.sync_threads()

    return transform


def _block_rotation(width, inputs, swiglu, plane_rows=0):
    """Shared block128 butterflies; each warp owns consecutive coordinates."""

    butterfly = block_hadamard(width)

    @T.macro
    def transform(X, Signs, row, offset, values, current):
        for k in T.Parallel(width, coalesced_width=T.int32(1)):
            values[k] = 0.0
            if offset + k < inputs:
                if swiglu:
                    gate = T.cast(X[row, offset + k], T.float32)
                    e = T.exp(-T.abs(gate))
                    sigmoid = T.if_then_else(gate >= 0, 1 / (1 + e), e / (1 + e))
                    value = T.cast(
                        T.cast(
                            (gate * sigmoid)
                            * T.cast(
                                X[row + plane_rows, offset + k]
                                if plane_rows
                                else X[row, offset + k + inputs],
                                T.float32,
                            ),
                            T.float16,
                        ),
                        T.float32,
                    )
                    values[k] = value * T.cast(Signs[offset + k], T.float32)
                else:
                    values[k] = T.cast(X[row, offset + k], T.float32) * T.cast(
                        Signs[offset + k], T.float32
                    )
        butterfly(values, current)
        for k in T.Parallel(width):
            values[k] = T.cast(T.cast(values[k] * 0.08838834764831845, T.float16), T.float32)

    return transform


def _register_rotation_tiles(M, K, block_k, swiglu, dynamic_rows, plane_rows, threads):
    if threads not in (64, 128, 256, 512) or block_k % (threads * 4):
        raise ValueError("Register tiles must contain complete warp butterflies")
    m = row_count(M, dynamic_rows)
    blocks = T.ceildiv(K, block_k)
    local_width = block_k // threads
    transform = _register_block_rotation(block_k, K, threads, swiglu, plane_rows)

    @T.prim_func
    def main(
        X: T.Tensor(
            (m + plane_rows, K) if plane_rows else (m, K * (2 if swiglu else 1)), T.float16
        ),
        Signs: T.Tensor((K,), T.int8),
        Rotated: T.Tensor((m, K), T.float16),
        Maxima: T.Tensor((m, blocks), T.float32),
    ):
        with T.Kernel(m, blocks, threads=threads) as (row, block):
            values = T.alloc_local((local_width,), T.float32)
            maxima = T.alloc_shared((threads // 32,), T.float32)
            maximum = T.alloc_local((1,), T.float32)
            transform(X, Signs, row, block * block_k, values, maxima, maximum)
            lane = T.get_thread_binding()
            if lane == 0:
                Maxima[row, block] = maximum[0]
            for i in T.unroll(local_width):
                k = (
                    block * block_k
                    + (i // 4) * (threads * 4)
                    + (lane // 32) * 128
                    + (i % 4) * 32
                    + lane % 32
                )
                if k < K:
                    Rotated[row, k] = values[i]

    return main


@orin_jit
def rotate_activation_tiles(
    M,
    K,
    block_k=512,
    swiglu=False,
    dynamic_rows=False,
    *,
    plane_rows=0,
    registers=False,
    threads=128,
):
    """Parallel transforms plus partial maxima; scale remains one per row."""
    if min(M, K) <= 0 or K % 128 or block_k not in (128, 256, 512, 1024, 2048):
        raise ValueError("Invalid tiled block128 rotation")
    if (
        type(plane_rows) is not int
        or plane_rows < 0
        or (plane_rows and (not swiglu or plane_rows < M))
    ):
        raise ValueError("Invalid SwiGLU plane capacity")
    if type(registers) is not bool or (not registers and threads != 128):
        raise ValueError("Invalid tiled rotation implementation")
    if registers:
        return _register_rotation_tiles(M, K, block_k, swiglu, dynamic_rows, plane_rows, threads)
    m = row_count(M, dynamic_rows)
    blocks = T.ceildiv(K, block_k)
    transform = _block_rotation(block_k, K, swiglu, plane_rows)

    @T.prim_func
    def main(
        X: T.Tensor(
            (m + plane_rows, K) if plane_rows else (m, K * (2 if swiglu else 1)), T.float16
        ),
        Signs: T.Tensor((K,), T.int8),
        Rotated: T.Tensor((m, K), T.float16),
        Maxima: T.Tensor((m, blocks), T.float32),
    ):
        with T.Kernel(m, blocks, threads=128) as (row, block):
            current = T.alloc_shared((block_k,), T.float32)
            values = T.alloc_fragment((block_k,), T.float32)
            absolute = T.alloc_fragment((block_k,), T.float32)
            maximum = T.alloc_fragment((1,), T.float32)
            T.annotate_layout(
                {
                    values: tilelang.Fragment(
                        (block_k,),
                        forward_thread_fn=lambda k: k % 128,
                        forward_index_fn=lambda k: k // 128,
                    )
                }
            )
            transform(X, Signs, row, block * block_k, values, current)
            for k in T.Parallel(block_k):
                absolute[k] = T.abs(values[k])
                if block * block_k + k < K:
                    Rotated[row, block * block_k + k] = values[k]
            T.reduce_max(absolute, maximum, dim=0)
            Maxima[row, block] = maximum[0]

    return main


@orin_jit
def quantize_rotation_tiles(M, K, block_k=512, dynamic_rows=False):
    """Every CTA derives the same global row scale from the small max table."""
    if min(M, K) <= 0 or K % 128 or block_k not in (128, 256, 512, 1024, 2048):
        raise ValueError("Invalid tiled rotation quantization")
    m = row_count(M, dynamic_rows)
    blocks = T.ceildiv(K, block_k)
    reduction_width = 1 << (((K + block_k - 1) // block_k) - 1).bit_length()

    @T.prim_func
    def main(
        Rotated: T.Tensor((m, K), T.float16),
        Maxima: T.Tensor((m, blocks), T.float32),
        Q: T.Tensor((m, K), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, blocks, threads=128) as (row, block):
            maxima = T.alloc_fragment((reduction_width,), T.float32)
            maximum = T.alloc_fragment((1,), T.float32)
            scale = T.alloc_fragment((1,), T.float16)
            inv = T.alloc_fragment((1,), T.float32)
            for j in T.Parallel(reduction_width):
                maxima[j] = 0.0
                if j < blocks:
                    maxima[j] = Maxima[row, j]
            T.reduce_max(maxima, maximum, dim=0)
            scale[0] = _rotation_scale(maximum[0])
            if block == 0:
                S[row, 0] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for k in T.Parallel(block_k):
                if block * block_k + k < K:
                    Q[row, block * block_k + k] = T.cast(
                        _rotation_code(Rotated[row, block * block_k + k], scale[0], inv[0]), T.int8
                    )

    return main


@orin_jit
def rotate_activation_a8(
    M: int,
    K: int,
    swiglu=False,
    reciprocal=True,
    dynamic_rows: bool = False,
    registers: bool = False,
):
    """Signed block128 rotation followed by one row-level A8 quantization."""
    _validate_rotation(M, K)
    if type(registers) is not bool:
        raise ValueError("Invalid register rotation selection")
    if registers:
        return _register_rotation_a8(M, K, swiglu, reciprocal, dynamic_rows)
    return _rotation_a8(M, K, swiglu, reciprocal, dynamic_rows)


@orin_jit
def rotate_expert_a8(
    M: int,
    K: int,
    swiglu=False,
    reciprocal=True,
    dynamic_rows: bool = False,
    *,
    routing=None,
    top_k=1,
    experts=1,
    group_major=False,
):
    """Fuse exact A8 planes and optional routing, with explicit expert geometry.

    No routing writes one plane row per input. Scatter writes routed assignment
    rows; shared keeps input planes and emits each assignment's scale and slot.
    """
    _validate_rotation(M, K)
    if routing not in (None, "shared", "scatter"):
        raise ValueError("Invalid expert activation routing")
    if type(top_k) is not int or type(experts) is not int or not 1 <= top_k <= experts:
        raise ValueError("Invalid expert activation geometry")
    if group_major and routing is not None:
        raise ValueError("K64-major planes require contiguous expert rows")
    return _rotation_a8(
        M,
        K,
        swiglu,
        reciprocal,
        dynamic_rows,
        exact=True,
        group_major=group_major,
        routing=routing,
        top_k=top_k,
        experts=experts,
    )


def _validate_rotation(M, K):
    if type(M) is not int or M <= 0 or type(K) is not int or K <= 0 or K % 128:
        raise ValueError("Invalid rotation dimensions")


def _rotation_a8(
    M,
    K,
    swiglu,
    reciprocal,
    dynamic_rows,
    *,
    exact=False,
    routing=None,
    top_k=1,
    experts=1,
    group_major=False,
):
    scatter = routing == "scatter"
    dispatch = routing is not None
    width = 2 * K if swiglu else K
    M = row_count(M, dynamic_rows)
    slots = M * top_k if dispatch else M
    transform = _block_rotation(K, K, swiglu)
    planes = (K // 64, slots, 8) if group_major else (slots, K // 8)

    @T.macro
    def body(X, Signs, Q, S, Low, High, Sum, IDs, RelativeSlot, RowOffsets, DS, SlotMap, row):
        current = T.alloc_shared((K,), T.float32)
        values = T.alloc_fragment((K,), T.float32)
        quant = T.alloc_fragment((K,), T.int32)
        low = T.alloc_fragment((K,), T.uint32)
        high = T.alloc_fragment((K,), T.uint32)
        total = T.alloc_fragment((1,), T.int32)
        absolute = T.alloc_fragment((K,), T.float32)
        maximum = T.alloc_fragment((1,), T.float32)
        scale = T.alloc_fragment((1,), T.float16)
        inv = T.alloc_fragment((1,), T.float32)
        T.annotate_layout(
            {
                v: tilelang.Fragment(
                    (K,),
                    forward_thread_fn=lambda k: k % 128,
                    forward_index_fn=lambda k: k // 128,
                )
                for v in (values, quant, low, high)
            }
        )
        transform(X, Signs, row, 0, values, current)
        for k in T.Parallel(K):
            absolute[k] = T.abs(values[k])
        T.reduce_max(absolute, maximum, dim=0)
        scale[0] = _rotation_scale(maximum[0])
        S[row, 0] = scale[0]
        if reciprocal:
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
        for k in T.Parallel(K):
            if reciprocal:
                quant[k] = T.cast(_rotation_code(values[k], scale[0], inv[0]), T.int32)
            else:
                ratio = T.call_extern(
                    "float32", "__fdiv_rn", values[k], T.cast(scale[0], T.float32)
                )
                quant[k] = T.cast(T.max(-127.0, T.min(127.0, T.round(ratio))), T.int32)
            if not group_major:
                Q[row, k] = quant[k]
            if exact:
                position = ((k & 1) << 1) | ((k & 2) >> 1) | (k & 4)
                low[k] = (T.cast(quant[k], T.uint32) & 15) << (position * 4)
                high[k] = ((T.cast(quant[k], T.uint32) >> 4) & 15) << (position * 4)
        if exact:
            for stage in T.unroll(3):
                for k in T.Parallel(K):
                    low[k] |= T.call_pure_extern(
                        "uint32", "__shfl_xor_sync", T.uint32(0xFFFFFFFF), low[k], 1 << stage, 32
                    )
                    high[k] |= T.call_pure_extern(
                        "uint32", "__shfl_xor_sync", T.uint32(0xFFFFFFFF), high[k], 1 << stage, 32
                    )
            T.reduce_sum(quant, total, dim=0)
            if scatter:
                T.sync_threads()
                for choice in T.serial(top_k):
                    slot = RowOffsets[IDs[row, choice]] + RelativeSlot[row, choice]
                    for k in T.Parallel(K):
                        if k % 8 == 0:
                            Low[slot, k // 8] = low[k]
                            High[slot, k // 8] = high[k]
                    if T.get_thread_binding() == 0:
                        Sum[slot] = total[0]
                        SlotMap[row, choice] = slot
                        DS[slot, 0] = S[row, 0]
            else:
                for k in T.Parallel(K):
                    if k % 8 == 0:
                        if group_major:
                            Low[k // 64, row, k % 64 // 8] = low[k]
                            High[k // 64, row, k % 64 // 8] = high[k]
                        else:
                            Low[row, k // 8] = low[k]
                            High[row, k // 8] = high[k]
                Sum[row] = total[0]

    if not exact:

        @T.prim_func
        def main(
            X: T.Tensor((M, width), T.float16),
            Signs: T.Tensor((K,), T.int8),
            Q: T.Tensor((M, K), T.int8),
            S: T.Tensor((M, 1), T.float16),
        ):
            with T.Kernel(M, threads=128) as row:
                body(X, Signs, Q, S, Q, Q, S, Q, Q, Q, S, Q, row)

        return main

    if group_major:

        @T.prim_func
        def rotate_pack_a8(
            X: T.Tensor((M, width), T.float16),
            Signs: T.Tensor((K,), T.int8),
            S: T.Tensor((M, 1), T.float16),
            Low: T.Tensor(planes, T.uint32),
            High: T.Tensor(planes, T.uint32),
            Sum: T.Tensor((slots,), T.int32),
        ):
            with T.Kernel(M, threads=128) as row:
                body(X, Signs, S, S, Low, High, Sum, S, S, S, S, S, row)

        return rotate_pack_a8

    if not dispatch:

        @T.prim_func
        def rotate_split_a8(
            X: T.Tensor((M, width), T.float16),
            Signs: T.Tensor((K,), T.int8),
            Q: T.Tensor((M, K), T.int8),
            S: T.Tensor((M, 1), T.float16),
            Low: T.Tensor((slots, K // 8), T.uint32),
            High: T.Tensor((slots, K // 8), T.uint32),
            Sum: T.Tensor((slots,), T.int32),
        ):
            with T.Kernel(M, threads=128) as row:
                body(X, Signs, Q, S, Low, High, Sum, Q, Q, Q, S, Q, row)

        return (
            rotate_split_a8.with_attr("global_symbol", "rows_rotate_split")
            if dynamic_rows
            else rotate_split_a8
        )

    @T.prim_func
    def rotate_dispatch_a8(
        X: T.Tensor((M, width), T.float16),
        Signs: T.Tensor((K,), T.int8),
        Q: T.Tensor((M, K), T.int8),
        S: T.Tensor((M, 1), T.float16),
        Low: T.Tensor((slots, K // 8), T.uint32),
        High: T.Tensor((slots, K // 8), T.uint32),
        Sum: T.Tensor((slots,), T.int32),
        IDs: T.Tensor((M, top_k), T.int32),
        RelativeSlot: T.Tensor((M, top_k), T.int32),
        RowOffsets: T.Tensor((experts,), T.int32),
        DS: T.Tensor((slots, 1), T.float16),
        SlotMap: T.Tensor((M, top_k), T.int32),
    ):
        with T.Kernel(M, threads=128) as row:
            body(X, Signs, Q, S, Low, High, Sum, IDs, RelativeSlot, RowOffsets, DS, SlotMap, row)
            if not scatter:
                for rank in T.Parallel(top_k):
                    slot = RowOffsets[IDs[row, rank]] + RelativeSlot[row, rank]
                    SlotMap[row, rank] = slot
                    DS[slot, 0] = S[row, 0]

    if scatter:
        return rotate_dispatch_a8.with_attr("global_symbol", "rows_rotate_scatter")
    return rotate_dispatch_a8


@orin_jit
def residual_norm_rotate_a8(M, K=5120, *, dynamic_rows=False, zero_centered=True):
    """Residual RMSNorm, signed rotation and A8 with both FP16 boundaries intact."""
    from kernels.cuda.operators.op02_residual_norm import residual_norm_body

    if type(K) is not int or K <= 0 or K % 256:
        raise ValueError("Fused residual rotation requires complete 256-column tiles")
    m = row_count(M, dynamic_rows)
    threads = 256
    normalize = residual_norm_body(K, 1e-6, threads, staged=True, zero_centered=zero_centered)
    transform = _block_rotation(K, K, False)

    @T.prim_func
    def main(
        X: T.Tensor((m, K), T.float16),
        R: T.Tensor((m, K), T.float32),
        W: T.Tensor((K,), T.float16),
        Y: T.Tensor((m, K), T.float16),
        RO: T.Tensor((m, K), T.float32),
        Signs: T.Tensor((K,), T.int8),
        Q: T.Tensor((m, K), T.int8),
        S: T.Tensor((m,), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            normalized = T.alloc_shared((1, K), T.float16)
            current = T.alloc_shared((K,), T.float32)
            values = T.alloc_fragment((K,), T.float32)
            absolute = T.alloc_fragment((K,), T.float32)
            maximum = T.alloc_fragment((1,), T.float32)
            scale = T.alloc_fragment((1,), T.float16)
            inv = T.alloc_fragment((1,), T.float32)
            T.annotate_layout(
                {
                    values: tilelang.Fragment(
                        (K,),
                        forward_thread_fn=lambda k: k % threads,
                        forward_index_fn=lambda k: k // threads,
                    )
                }
            )
            normalize(X, R, W, Y, RO, normalized, row)
            T.sync_threads()
            transform(normalized, Signs, 0, 0, values, current)
            for k in T.Parallel(K):
                absolute[k] = T.abs(values[k])
            T.reduce_max(absolute, maximum, dim=0)
            scale[0] = _rotation_scale(maximum[0])
            S[row] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for k in T.Parallel(K):
                Q[row, k] = T.cast(_rotation_code(values[k], scale[0], inv[0]), T.int8)

    return main


_SSM_NORM_ROTATE_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + """
__device__ __forceinline__ float orinfer_warp_ssq4(float v0, float v1, float v2, float v3) {
    float s = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, mask);
    return s;
}
"""
)


@orin_jit
def ssm_norm_rotate_a8(
    M: int,
    heads: int = 48,
    head_dim: int = 128,
    *,
    dynamic_rows: bool = False,
    threads: int = 256,
):
    """Fused GDN gated head-RMSNorm + signed block128 Walsh-Hadamard rotation + row A8.

    Preserves the exact FP16 materialization boundary between gated RMSNorm and
    block128 rotation without writing the intermediate [M, heads * head_dim] tensor.
    """
    if (
        any(type(v) is not int or v <= 0 for v in (M, heads, head_dim, threads))
        or head_dim != 128
        or threads % 32
        or heads % (threads // 32)
    ):
        raise ValueError("Invalid fused ssm_norm + rotation geometry")
    inputs = heads * head_dim
    m = row_count(M, dynamic_rows)
    warps = threads // 32
    heads_per_warp = heads // warps
    local_width = heads_per_warp * 4

    @T.prim_func
    def ssm_norm_rotate(
        X: T.Tensor((m, inputs), T.float16),
        Z: T.Tensor((m, inputs), T.float16),
        Weight: T.Tensor((head_dim,), T.float32),
        Signs: T.Tensor((inputs,), T.int8),
        Q: T.Tensor((m, inputs), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(_SSM_NORM_ROTATE_SOURCE)
            values = T.alloc_local((local_width,), T.float32)
            maxima = T.alloc_shared((warps,), T.float32)
            maximum = T.alloc_local((1,), T.float32)
            scale = T.alloc_local((1,), T.float16)
            inv = T.alloc_local((1,), T.float32)
            lane = T.get_thread_binding()
            warp_id = lane // 32
            tid = lane % 32
            w0 = Weight[tid]
            w1 = Weight[tid + 32]
            w2 = Weight[tid + 64]
            w3 = Weight[tid + 96]

            for h_local in T.unroll(heads_per_warp):
                head = h_local * warps + warp_id
                base = head * 128 + tid
                x0 = T.cast(X[row, base], T.float32)
                x1 = T.cast(X[row, base + 32], T.float32)
                x2 = T.cast(X[row, base + 64], T.float32)
                x3 = T.cast(X[row, base + 96], T.float32)
                ssq = T.call_pure_extern("float32", "orinfer_warp_ssq4", x0, x1, x2, x3)
                inv_rms = T.rsqrt(ssq / 128.0 + 1e-6)
                z0 = T.cast(Z[row, base], T.float32)
                z1 = T.cast(Z[row, base + 32], T.float32)
                z2 = T.cast(Z[row, base + 64], T.float32)
                z3 = T.cast(Z[row, base + 96], T.float32)
                y0 = T.cast(T.cast((x0 * inv_rms * w0) / (1.0 + T.exp(-z0)), T.float16), T.float32)
                y1 = T.cast(T.cast((x1 * inv_rms * w1) / (1.0 + T.exp(-z1)), T.float16), T.float32)
                y2 = T.cast(T.cast((x2 * inv_rms * w2) / (1.0 + T.exp(-z2)), T.float16), T.float32)
                y3 = T.cast(T.cast((x3 * inv_rms * w3) / (1.0 + T.exp(-z3)), T.float16), T.float32)
                values[h_local * 4 + 0] = y0 * T.cast(Signs[base], T.float32)
                values[h_local * 4 + 1] = y1 * T.cast(Signs[base + 32], T.float32)
                values[h_local * 4 + 2] = y2 * T.cast(Signs[base + 64], T.float32)
                values[h_local * 4 + 3] = y3 * T.cast(Signs[base + 96], T.float32)

            T.evaluate(
                T.call_extern(
                    "void",
                    "orinfer_fht128",
                    T.access_ptr(values[0], "rw", local_width),
                    local_width,
                )
            )
            for i in T.unroll(local_width):
                values[i] = T.cast(T.cast(values[i] * 0.08838834764831845, T.float16), T.float32)
            maximum[0] = T.call_pure_extern(
                "float32",
                "orinfer_rotation_max",
                T.access_ptr(values[0], "r", local_width),
                local_width,
            )
            if tid == 0:
                maxima[warp_id] = maximum[0]
            T.sync_threads()
            maximum[0] = maxima[0]
            for i in T.unroll(1, warps):
                maximum[0] = T.max(maximum[0], maxima[i])
            scale[0] = _rotation_scale(maximum[0])
            if lane == 0:
                S[row, 0] = scale[0]
            inv[0] = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(scale[0], T.float32))
            for i in T.unroll(local_width):
                k = (i // 4) * (threads * 4) + warp_id * 128 + (i % 4) * 32 + tid
                Q[row, k] = T.cast(_rotation_code(values[i], scale[0], inv[0]), T.int8)

    return ssm_norm_rotate


_ROTATE_PACK_640_WARP_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_rotate_pack_640_warp_exact(
    const void* __restrict__ X_v,
    const void* __restrict__ Signs_v,
    int M,
    int row,
    void* __restrict__ S_v,
    void* __restrict__ Low_v,
    void* __restrict__ High_v,
    void* __restrict__ Sum_v,
    float* __restrict__ s_buf
) {
    if (row >= M) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const __half* xg = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 1280;
    const __half* xu = xg + 640;
    const signed char* Signs = static_cast<const signed char*>(Signs_v);
    float* wb = s_buf + warp * 128;

    float vals[20];
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        int c0 = b * 128 + lane * 4;
        uint2 gv = *reinterpret_cast<const uint2*>(xg + c0);
        uint2 uv = *reinterpret_cast<const uint2*>(xu + c0);
        int sv = *reinterpret_cast<const int*>(Signs + c0);
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        const __half* uh = reinterpret_cast<const __half*>(&uv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float4 sw;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gate = __half2float(gh[j]);
            float up = __half2float(uh[j]);
            float e = expf(-fabsf(gate));
            float sig = (gate >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            float prod = __half2float(__float2half_rn((gate * sig) * up));
            (&sw.x)[j] = prod * static_cast<float>(sp[j]);
        }
        *reinterpret_cast<float4*>(wb + lane * 4) = sw;
        __syncwarp();
        vals[b * 4 + 0] = wb[lane];
        vals[b * 4 + 1] = wb[lane + 32];
        vals[b * 4 + 2] = wb[lane + 64];
        vals[b * 4 + 3] = wb[lane + 96];
        __syncwarp();
    }
    orinfer_fht128(vals, 20);
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        vals[i] = __half2float(__float2half_rn(vals[i] * 0.08838834764831845f));
    }
    float mx = orinfer_rotation_max(vals, 20);
    float scale_f = (mx > 0.0f) ? fmaxf(__fdiv_rn(mx, 127.0f), 5.960464477539063e-8f) : 1.0f;
    __half scale_h = __float2half_rn(scale_f);
    if (lane == 0) static_cast<__half*>(S_v)[row] = scale_h;
    float div = __half2float(scale_h);
    float inv = __fdiv_rn(1.0f, div);

    int q[20];
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        float ratio = vals[i] * inv;
        float r = rintf(ratio);
        if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) {
            ratio = __fdiv_rn(vals[i], div);
            r = rintf(ratio);
        }
        int qi = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r)));
        q[i] = qi;
        qsum += qi;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, mask);
    }
    if (lane == 0) static_cast<int*>(Sum_v)[row] = qsum;

    int pos = ((lane & 1) << 1) | ((lane & 2) >> 1) | (lane & 4);
    int shift = pos * 4;
    int src_lane = (lane & 3) * 8;
    unsigned int* Low_out = static_cast<unsigned int*>(Low_v);
    unsigned int* High_out = static_cast<unsigned int*>(High_v);
    #pragma unroll
    for (int g = 0; g < 10; ++g) {
        int q0 = q[g * 2];
        int q1 = q[g * 2 + 1];
        unsigned int lo0 = (static_cast<unsigned int>(q0) & 15u) << shift;
        unsigned int hi0 = ((static_cast<unsigned int>(q0) >> 4) & 15u) << shift;
        unsigned int lo1 = (static_cast<unsigned int>(q1) & 15u) << shift;
        unsigned int hi1 = ((static_cast<unsigned int>(q1) >> 4) & 15u) << shift;
        #pragma unroll
        for (int mask = 1; mask <= 4; mask <<= 1) {
            lo0 |= __shfl_xor_sync(0xffffffffu, lo0, mask);
            hi0 |= __shfl_xor_sync(0xffffffffu, hi0, mask);
            lo1 |= __shfl_xor_sync(0xffffffffu, lo1, mask);
            hi1 |= __shfl_xor_sync(0xffffffffu, hi1, mask);
        }
        unsigned int p_lo0 = __shfl_sync(0xffffffffu, lo0, src_lane);
        unsigned int p_lo1 = __shfl_sync(0xffffffffu, lo1, src_lane);
        unsigned int p_hi0 = __shfl_sync(0xffffffffu, hi0, src_lane);
        unsigned int p_hi1 = __shfl_sync(0xffffffffu, hi1, src_lane);
        size_t base = (static_cast<size_t>(g) * M + row) * 8;
        if (lane < 8) {
            Low_out[base + lane] = (lane < 4) ? p_lo0 : p_lo1;
        } else if (lane < 16) {
            int c = lane - 8;
            High_out[base + c] = (c < 4) ? p_hi0 : p_hi1;
        }
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def rotate_pack_swiglu_k640_warp(
    M: int,
    K: int = 640,
    *,
    dynamic_rows: bool = True,
    rows_per_cta: int = 4,
):
    """Bit-exact warp-per-row SwiGLU + block128 FHT + K64-major A8 nibble pack (K=640).

    Uses coalesced uint2 loads + 2 KiB SMEM warp transpose + register FHT128,
    matching rotate_expert_a8(swiglu=True, group_major=True) bit-for-bit.
    """
    if type(M) is not int or M <= 0 or K != 640 or rows_per_cta not in (2, 4, 8):
        raise ValueError("Invalid warp-register SwiGLU K640 rotation geometry")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def rotate_pack_a8(
        X: T.Tensor((m, 2 * K), T.float16),
        Signs: T.Tensor((K,), T.int8),
        S: T.Tensor((m, 1), T.float16),
        Low: T.Tensor((K // 64, m, 8), T.uint32),
        High: T.Tensor((K // 64, m, 8), T.uint32),
        Sum: T.Tensor((m,), T.int32),
    ):
        with T.Kernel(T.ceildiv(m, rows_per_cta), threads=rows_per_cta * 32) as by:
            T.import_source(_ROTATE_PACK_640_WARP_SOURCE)
            s_buf = T.alloc_shared((rows_per_cta, 128), T.float32)
            tid = T.get_thread_binding()
            row = by * rows_per_cta + (tid // 32)
            T.call_extern(
                "void",
                "orinfer_rotate_pack_640_warp_exact",
                T.access_ptr(X[0, 0], "r", m * 2 * K),
                T.access_ptr(Signs[0], "r", K),
                m,
                row,
                T.access_ptr(S[0, 0], "w", m),
                T.access_ptr(Low[0, 0, 0], "w", (K // 64) * m * 8),
                T.access_ptr(High[0, 0, 0], "w", (K // 64) * m * 8),
                T.access_ptr(Sum[0], "w", m),
                T.access_ptr(s_buf[0, 0], "rw", rows_per_cta * 128),
            )

    return rotate_pack_a8


_ROTATE_PACK_512_WARP_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_rotate_pack_512_warp_exact(
    const void* __restrict__ X_v,
    const void* __restrict__ Signs_v,
    int M,
    int row,
    void* __restrict__ S_v,
    void* __restrict__ Low_v,
    void* __restrict__ High_v,
    void* __restrict__ Sum_v,
    float* __restrict__ s_buf
) {
    if (row >= M) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const __half* xg = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 1024;
    const __half* xu = xg + 512;
    const signed char* Signs = static_cast<const signed char*>(Signs_v);
    float* wb = s_buf + warp * 128;

    float vals[16];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int c0 = b * 128 + lane * 4;
        uint2 gv = *reinterpret_cast<const uint2*>(xg + c0);
        uint2 uv = *reinterpret_cast<const uint2*>(xu + c0);
        int sv = *reinterpret_cast<const int*>(Signs + c0);
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        const __half* uh = reinterpret_cast<const __half*>(&uv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float4 sw;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gate = __half2float(gh[j]);
            float up = __half2float(uh[j]);
            float e = expf(-fabsf(gate));
            float sig = (gate >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            float prod = __half2float(__float2half_rn((gate * sig) * up));
            (&sw.x)[j] = prod * static_cast<float>(sp[j]);
        }
        *reinterpret_cast<float4*>(wb + lane * 4) = sw;
        __syncwarp();
        vals[b * 4 + 0] = wb[lane];
        vals[b * 4 + 1] = wb[lane + 32];
        vals[b * 4 + 2] = wb[lane + 64];
        vals[b * 4 + 3] = wb[lane + 96];
        __syncwarp();
    }
    orinfer_fht128(vals, 16);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __half2float(__float2half_rn(vals[i] * 0.08838834764831845f));
    }
    float mx = orinfer_rotation_max(vals, 16);
    float scale_f = (mx > 0.0f) ? fmaxf(__fdiv_rn(mx, 127.0f), 5.960464477539063e-8f) : 1.0f;
    __half scale_h = __float2half_rn(scale_f);
    if (lane == 0) static_cast<__half*>(S_v)[row] = scale_h;
    float div = __half2float(scale_h);
    float inv = __fdiv_rn(1.0f, div);

    int q[16];
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float ratio = vals[i] * inv;
        float r = rintf(ratio);
        if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) {
            ratio = __fdiv_rn(vals[i], div);
            r = rintf(ratio);
        }
        int qi = static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r)));
        q[i] = qi;
        qsum += qi;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, mask);
    }
    if (lane == 0) static_cast<int*>(Sum_v)[row] = qsum;

    int pos = ((lane & 1) << 1) | ((lane & 2) >> 1) | (lane & 4);
    int shift = pos * 4;
    int src_lane = (lane & 3) * 8;
    unsigned int* Low_out = static_cast<unsigned int*>(Low_v);
    unsigned int* High_out = static_cast<unsigned int*>(High_v);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int q0 = q[g * 2];
        int q1 = q[g * 2 + 1];
        unsigned int lo0 = (static_cast<unsigned int>(q0) & 15u) << shift;
        unsigned int hi0 = ((static_cast<unsigned int>(q0) >> 4) & 15u) << shift;
        unsigned int lo1 = (static_cast<unsigned int>(q1) & 15u) << shift;
        unsigned int hi1 = ((static_cast<unsigned int>(q1) >> 4) & 15u) << shift;
        #pragma unroll
        for (int mask = 1; mask <= 4; mask <<= 1) {
            lo0 |= __shfl_xor_sync(0xffffffffu, lo0, mask);
            hi0 |= __shfl_xor_sync(0xffffffffu, hi0, mask);
            lo1 |= __shfl_xor_sync(0xffffffffu, lo1, mask);
            hi1 |= __shfl_xor_sync(0xffffffffu, hi1, mask);
        }
        unsigned int p_lo0 = __shfl_sync(0xffffffffu, lo0, src_lane);
        unsigned int p_lo1 = __shfl_sync(0xffffffffu, lo1, src_lane);
        unsigned int p_hi0 = __shfl_sync(0xffffffffu, hi0, src_lane);
        unsigned int p_hi1 = __shfl_sync(0xffffffffu, hi1, src_lane);
        size_t base = (static_cast<size_t>(g) * M + row) * 8;
        if (lane < 8) {
            Low_out[base + lane] = (lane < 4) ? p_lo0 : p_lo1;
        } else if (lane < 16) {
            int c = lane - 8;
            High_out[base + c] = (c < 4) ? p_hi0 : p_hi1;
        }
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def rotate_pack_swiglu_k512_warp(
    M: int,
    K: int = 512,
    *,
    dynamic_rows: bool = True,
    rows_per_cta: int = 4,
):
    """Bit-exact warp-per-row SwiGLU + block128 FHT + K64-major A8 nibble pack (K=512)."""
    if type(M) is not int or M <= 0 or K != 512 or rows_per_cta not in (2, 4, 8):
        raise ValueError("Invalid warp-register SwiGLU K512 rotation geometry")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def rotate_pack_a8(
        X: T.Tensor((m, 2 * K), T.float16),
        Signs: T.Tensor((K,), T.int8),
        S: T.Tensor((m, 1), T.float16),
        Low: T.Tensor((K // 64, m, 8), T.uint32),
        High: T.Tensor((K // 64, m, 8), T.uint32),
        Sum: T.Tensor((m,), T.int32),
    ):
        with T.Kernel(T.ceildiv(m, rows_per_cta), threads=rows_per_cta * 32) as by:
            T.import_source(_ROTATE_PACK_512_WARP_SOURCE)
            s_buf = T.alloc_shared((rows_per_cta, 128), T.float32)
            tid = T.get_thread_binding()
            row = by * rows_per_cta + (tid // 32)
            T.call_extern(
                "void",
                "orinfer_rotate_pack_512_warp_exact",
                T.access_ptr(X[0, 0], "r", m * 2 * K),
                T.access_ptr(Signs[0], "r", K),
                m,
                row,
                T.access_ptr(S[0, 0], "w", m),
                T.access_ptr(Low[0, 0, 0], "w", (K // 64) * m * 8),
                T.access_ptr(High[0, 0, 0], "w", (K // 64) * m * 8),
                T.access_ptr(Sum[0], "w", m),
                T.access_ptr(s_buf[0, 0], "rw", rows_per_cta * 128),
            )

    return rotate_pack_a8


_ROTATE_SWIGLU_512_WARP_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_rotate_swiglu_512_warp_exact(
    const void* __restrict__ X_v,
    const void* __restrict__ Signs_v,
    int M,
    int row,
    void* __restrict__ Q_v,
    void* __restrict__ S_v,
    float* __restrict__ s_buf
) {
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* xg = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 1024;
    const __half* xu = xg + 512;
    const signed char* Signs = static_cast<const signed char*>(Signs_v);
    float* wb = s_buf + warp * 128;

    float vals[16];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int c0 = b * 128 + lane * 4;
        uint2 gv = *reinterpret_cast<const uint2*>(xg + c0);
        uint2 uv = *reinterpret_cast<const uint2*>(xu + c0);
        int sv = *reinterpret_cast<const int*>(Signs + c0);
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        const __half* uh = reinterpret_cast<const __half*>(&uv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float4 sw;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gate = __half2float(gh[j]);
            float up = __half2float(uh[j]);
            float e = expf(-fabsf(gate));
            float sig = (gate >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
            float prod = __half2float(__float2half_rn((gate * sig) * up));
            (&sw.x)[j] = prod * static_cast<float>(sp[j]);
        }
        *reinterpret_cast<float4*>(wb + lane * 4) = sw;
        __syncwarp();
        vals[b * 4 + 0] = wb[lane];
        vals[b * 4 + 1] = wb[lane + 32];
        vals[b * 4 + 2] = wb[lane + 64];
        vals[b * 4 + 3] = wb[lane + 96];
        __syncwarp();
    }
    orinfer_fht128(vals, 16);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __half2float(__float2half_rn(vals[i] * 0.08838834764831845f));
    }
    float mx = orinfer_rotation_max(vals, 16);
    float scale_f = (mx > 0.0f) ? fmaxf(__fdiv_rn(mx, 127.0f), 5.960464477539063e-8f) : 1.0f;
    __half scale_h = __float2half_rn(scale_f);
    if (lane == 0) static_cast<__half*>(S_v)[row] = scale_h;
    float div = __half2float(scale_h);
    float inv = __fdiv_rn(1.0f, div);

    signed char* qp = static_cast<signed char*>(Q_v) + static_cast<size_t>(row) * 512;
    signed char* qb = reinterpret_cast<signed char*>(wb);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = vals[b * 4 + j];
            float ratio = v * inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) {
                r = rintf(__fdiv_rn(v, div));
            }
            qb[lane + j * 32] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        __syncwarp();
        *reinterpret_cast<int*>(qp + b * 128 + lane * 4) = *reinterpret_cast<const int*>(qb + lane * 4);
        __syncwarp();
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def rotate_swiglu_k512_warp(
    M: int,
    K: int = 512,
    *,
    dynamic_rows: bool = True,
    rows_per_cta: int = 4,
):
    """Bit-exact warp-per-row SwiGLU + block128 FHT + A8 output (K=512)."""
    if type(M) is not int or M <= 0 or K != 512 or rows_per_cta not in (2, 4, 8):
        raise ValueError("Invalid warp-register SwiGLU K512 rotation geometry")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def rotate_swiglu_a8(
        X: T.Tensor((m, 2 * K), T.float16),
        Signs: T.Tensor((K,), T.int8),
        Q: T.Tensor((m, K), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(T.ceildiv(m, rows_per_cta), threads=rows_per_cta * 32) as by:
            T.import_source(_ROTATE_SWIGLU_512_WARP_SOURCE)
            s_buf = T.alloc_shared((rows_per_cta, 128), T.float32)
            tid = T.get_thread_binding()
            row = by * rows_per_cta + (tid // 32)
            T.call_extern(
                "void",
                "orinfer_rotate_swiglu_512_warp_exact",
                T.access_ptr(X[0, 0], "r", m * 2 * K),
                T.access_ptr(Signs[0], "r", K),
                m,
                row,
                T.access_ptr(Q[0, 0], "w", m * K),
                T.access_ptr(S[0, 0], "w", m),
                T.access_ptr(s_buf[0, 0], "rw", rows_per_cta * 128),
            )

    return rotate_swiglu_a8


_FUSED_QUANT_ROT2560_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_fused_quant_rot2560(
    const void* __restrict__ X_v,
    const void* __restrict__ Signs_v,
    void* __restrict__ Q_plain_v,
    void* __restrict__ S_plain_v,
    void* __restrict__ Q_rot_v,
    void* __restrict__ S_rot_v,
    int row,
    float* __restrict__ s_buf,
    float* __restrict__ s_max
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* xp = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 2560;
    const signed char* sp_all = static_cast<const signed char*>(Signs_v);
    float* wb = s_buf + warp * 128;

    float plain_v[20];
    float rot_v[20];
    float p_mx = 0.0f;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        int blk = b * 4 + warp;
        int c0 = blk * 128 + lane * 4;
        uint2 xv = *reinterpret_cast<const uint2*>(xp + c0);
        int sv = *reinterpret_cast<const int*>(sp_all + c0);
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float4 sv4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f = __half2float(xh[j]);
            plain_v[b * 4 + j] = f;
            p_mx = fmaxf(p_mx, fabsf(f));
            (&sv4.x)[j] = f * static_cast<float>(sp[j]);
        }
        *reinterpret_cast<float4*>(wb + lane * 4) = sv4;
        __syncwarp();
        rot_v[b * 4 + 0] = wb[lane];
        rot_v[b * 4 + 1] = wb[lane + 32];
        rot_v[b * 4 + 2] = wb[lane + 64];
        rot_v[b * 4 + 3] = wb[lane + 96];
        __syncwarp();
    }
    orinfer_fht128(rot_v, 20);
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        rot_v[i] = __half2float(__float2half_rn(rot_v[i] * 0.08838834764831845f));
    }
    float r_mx = orinfer_rotation_max(rot_v, 20);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        p_mx = fmaxf(p_mx, __shfl_xor_sync(0xffffffffu, p_mx, mask));
    }
    if (lane == 0) {
        s_max[warp] = p_mx;
        s_max[4 + warp] = r_mx;
    }
    __syncthreads();
    float tot_p = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float tot_r = fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]));
    __half sp_h = __float2half_rn(
        (tot_p > 0.0f) ? fmaxf(__fdiv_rn(tot_p, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    __half sr_h = __float2half_rn(
        (tot_r > 0.0f) ? fmaxf(__fdiv_rn(tot_r, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    if (tid == 0) {
        static_cast<__half*>(S_plain_v)[row] = sp_h;
        static_cast<__half*>(S_rot_v)[row] = sr_h;
    }
    float p_div = __half2float(sp_h), p_inv = __fdiv_rn(1.0f, p_div);
    float r_div = __half2float(sr_h), r_inv = __fdiv_rn(1.0f, r_div);

    signed char* qp = static_cast<signed char*>(Q_plain_v) + static_cast<size_t>(row) * 2560;
    signed char* qr = static_cast<signed char*>(Q_rot_v) + static_cast<size_t>(row) * 2560;
    signed char* qb = reinterpret_cast<signed char*>(wb);
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        int blk = b * 4 + warp;
        int c0 = blk * 128 + lane * 4;
        signed char pq[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = plain_v[b * 4 + j];
            float ratio = v * p_inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, p_div));
            pq[j] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        *reinterpret_cast<int*>(qp + c0) = *reinterpret_cast<const int*>(pq);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = rot_v[b * 4 + j];
            float ratio = v * r_inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, r_div));
            qb[lane + j * 32] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        __syncwarp();
        *reinterpret_cast<int*>(qr + c0) = *reinterpret_cast<const int*>(qb + lane * 4);
        __syncwarp();
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def fused_quant_rot2560_a8(M: int, dynamic_rows: bool = True):
    """Fuse plain per-row A8 quantize + signed block128 WHT A8 quantize on K=2560."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused quant+rotation rows")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def fused_quant_rot_a8(
        X: T.Tensor((m, 2560), T.float16),
        Signs: T.Tensor((2560,), T.int8),
        QPlain: T.Tensor((m, 2560), T.int8),
        SPlain: T.Tensor((m, 1), T.float16),
        QRot: T.Tensor((m, 2560), T.int8),
        SRot: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=128) as row:
            T.import_source(_FUSED_QUANT_ROT2560_SOURCE)
            s_buf = T.alloc_shared((4, 128), T.float32)
            s_max = T.alloc_shared((8,), T.float32)
            T.call_extern(
                "void",
                "orinfer_fused_quant_rot2560",
                T.access_ptr(X[0, 0], "r", m * 2560),
                T.access_ptr(Signs[0], "r", 2560),
                T.access_ptr(QPlain[0, 0], "w", m * 2560),
                T.access_ptr(SPlain[0, 0], "w", m),
                T.access_ptr(QRot[0, 0], "w", m * 2560),
                T.access_ptr(SRot[0, 0], "w", m),
                row,
                T.access_ptr(s_buf[0, 0], "rw", 512),
                T.access_ptr(s_max[0], "rw", 8),
            )

    return fused_quant_rot_a8


_FUSED_QUANT_ROT2048_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_fused_quant_rot2048(
    const void* __restrict__ X_v,
    const void* __restrict__ Signs_v,
    void* __restrict__ Q_plain_v,
    void* __restrict__ S_plain_v,
    void* __restrict__ Q_rot_v,
    void* __restrict__ S_rot_v,
    int row,
    float* __restrict__ s_buf,
    float* __restrict__ s_max
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* xp = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 2048;
    const signed char* sp_all = static_cast<const signed char*>(Signs_v);
    float* wb = s_buf + warp * 128;

    float plain_v[16];
    float rot_v[16];
    float p_mx = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int blk = b * 4 + warp;
        int c0 = blk * 128 + lane * 4;
        uint2 xv = *reinterpret_cast<const uint2*>(xp + c0);
        int sv = *reinterpret_cast<const int*>(sp_all + c0);
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float4 sv4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float f = __half2float(xh[j]);
            plain_v[b * 4 + j] = f;
            p_mx = fmaxf(p_mx, fabsf(f));
            (&sv4.x)[j] = f * static_cast<float>(sp[j]);
        }
        *reinterpret_cast<float4*>(wb + lane * 4) = sv4;
        __syncwarp();
        rot_v[b * 4 + 0] = wb[lane];
        rot_v[b * 4 + 1] = wb[lane + 32];
        rot_v[b * 4 + 2] = wb[lane + 64];
        rot_v[b * 4 + 3] = wb[lane + 96];
        __syncwarp();
    }
    orinfer_fht128(rot_v, 16);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        rot_v[i] = __half2float(__float2half_rn(rot_v[i] * 0.08838834764831845f));
    }
    float r_mx = orinfer_rotation_max(rot_v, 16);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        p_mx = fmaxf(p_mx, __shfl_xor_sync(0xffffffffu, p_mx, mask));
    }
    if (lane == 0) {
        s_max[warp] = p_mx;
        s_max[4 + warp] = r_mx;
    }
    __syncthreads();
    float tot_p = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float tot_r = fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7]));
    __half sp_h = __float2half_rn(
        (tot_p > 0.0f) ? fmaxf(__fdiv_rn(tot_p, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    __half sr_h = __float2half_rn(
        (tot_r > 0.0f) ? fmaxf(__fdiv_rn(tot_r, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    if (tid == 0) {
        static_cast<__half*>(S_plain_v)[row] = sp_h;
        static_cast<__half*>(S_rot_v)[row] = sr_h;
    }
    float p_div = __half2float(sp_h), p_inv = __fdiv_rn(1.0f, p_div);
    float r_div = __half2float(sr_h), r_inv = __fdiv_rn(1.0f, r_div);

    signed char* qp = static_cast<signed char*>(Q_plain_v) + static_cast<size_t>(row) * 2048;
    signed char* qr = static_cast<signed char*>(Q_rot_v) + static_cast<size_t>(row) * 2048;
    signed char* qb = reinterpret_cast<signed char*>(wb);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int blk = b * 4 + warp;
        int c0 = blk * 128 + lane * 4;
        signed char pq[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = plain_v[b * 4 + j];
            float ratio = v * p_inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, p_div));
            pq[j] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        *reinterpret_cast<int*>(qp + c0) = *reinterpret_cast<const int*>(pq);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = rot_v[b * 4 + j];
            float ratio = v * r_inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, r_div));
            qb[lane + j * 32] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        __syncwarp();
        *reinterpret_cast<int*>(qr + c0) = *reinterpret_cast<const int*>(qb + lane * 4);
        __syncwarp();
    }
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def fused_quant_rot2048_a8(M: int, dynamic_rows: bool = True):
    """Fuse plain per-row A8 quantize + signed block128 WHT A8 quantize on K=2048."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused quant+rotation rows")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def fused_quant_rot_a8(
        X: T.Tensor((m, 2048), T.float16),
        Signs: T.Tensor((2048,), T.int8),
        QPlain: T.Tensor((m, 2048), T.int8),
        SPlain: T.Tensor((m, 1), T.float16),
        QRot: T.Tensor((m, 2048), T.int8),
        SRot: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=128) as row:
            T.import_source(_FUSED_QUANT_ROT2048_SOURCE)
            s_buf = T.alloc_shared((4, 128), T.float32)
            s_max = T.alloc_shared((8,), T.float32)
            T.call_extern(
                "void",
                "orinfer_fused_quant_rot2048",
                T.access_ptr(X[0, 0], "r", m * 2048),
                T.access_ptr(Signs[0], "r", 2048),
                T.access_ptr(QPlain[0, 0], "w", m * 2048),
                T.access_ptr(SPlain[0, 0], "w", m),
                T.access_ptr(QRot[0, 0], "w", m * 2048),
                T.access_ptr(SRot[0, 0], "w", m),
                row,
                T.access_ptr(s_buf[0, 0], "rw", 512),
                T.access_ptr(s_max[0], "rw", 8),
            )

    return fused_quant_rot_a8


_ROT_SCATTER_FAST_SOURCE = (
    REGISTER_ROTATION_SOURCE
    + r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float rsf_wmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ int rsf_wsum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ unsigned rsf_pack_i8x4(int a, int b, int c, int d) {
    return (static_cast<unsigned>(a) & 0xffu)
         | ((static_cast<unsigned>(b) & 0xffu) << 8)
         | ((static_cast<unsigned>(c) & 0xffu) << 16)
         | ((static_cast<unsigned>(d) & 0xffu) << 24);
}
__device__ __forceinline__ unsigned rsf_low_plane(unsigned x, unsigned y) {
    return (x & 0x00000F0Fu) | ((x >> 12) & 0x0000F0F0u)
         | ((y << 16) & 0x0F0F0000u) | ((y << 4) & 0xF0F00000u);
}
__device__ __forceinline__ unsigned rsf_high_plane(unsigned x, unsigned y) {
    return ((x >> 4) & 0x00000F0Fu) | ((x >> 16) & 0x0000F0F0u)
         | ((y << 12) & 0x0F0F0000u) | (y & 0xF0F00000u);
}
__device__ __forceinline__ int rsf_nib_sum(unsigned x, unsigned y) {
    return __dp4a(static_cast<int>(x), 0x01010101, __dp4a(static_cast<int>(y), 0x01010101, 0));
}
"""
)


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def rows_rotate_scatter_fast(
    M: int,
    K: int = 2560,
    experts: int = 512,
    top_k: int = 10,
    *,
    dynamic_rows: bool = True,
):
    """Fast 320-thread register-FHT128 expert activation rotation + plane scatter (K=2560)."""
    if K != 2560 or experts != 512 or top_k != 10:
        raise ValueError("Invalid fast rotate-scatter geometry")
    m = row_count(M, dynamic_rows)
    slots = m * top_k

    @T.prim_func
    def rows_rot_scat_fast(
        X: T.Tensor((m, K), T.float16),
        Signs: T.Tensor((K,), T.int8),
        Q: T.Tensor((m, K), T.int8),
        S: T.Tensor((m, 1), T.float16),
        Low: T.Tensor((slots, K // 8), T.uint32),
        High: T.Tensor((slots, K // 8), T.uint32),
        Sum: T.Tensor((slots,), T.int32),
        IDs: T.Tensor((m, top_k), T.int32),
        RelativeSlot: T.Tensor((m, top_k), T.int32),
        RowOffsets: T.Tensor((experts,), T.int32),
        DS: T.Tensor((slots, 1), T.float16),
        SlotMap: T.Tensor((m, top_k), T.int32),
    ):
        with T.Kernel(m, threads=320) as row:
            T.import_source(_ROT_SCATTER_FAST_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            rot_v = T.alloc_local((8,), T.float32)
            w_max = T.alloc_shared((10,), T.float32)
            w_sum = T.alloc_shared((10,), T.int32)
            slot_s = T.alloc_shared((top_k,), T.int32)
            q_rot_s = T.alloc_shared((K,), T.int8)

            if tid < top_k:
                sl = RowOffsets[IDs[row, tid]] + RelativeSlot[row, tid]
                slot_s[tid] = sl
                SlotMap[row, tid] = sl

            for b in T.unroll(2):
                blk = warp * 2 + b
                base = blk * 128 + lane
                for sub in T.unroll(4):
                    col = base + sub * 32
                    rot_v[b * 4 + sub] = T.cast(X[row, col], T.float32) * T.cast(
                        Signs[col], T.float32
                    )

            T.evaluate(T.call_extern("void", "orinfer_fht128", T.access_ptr(rot_v[0], "rw", 8), 8))
            r_max = T.alloc_var(T.float32, 0.0)
            for i in T.unroll(8):
                rv = T.cast(T.cast(rot_v[i] * 0.08838834764831845, T.float16), T.float32)
                rot_v[i] = rv
                r_max = T.max(r_max, T.abs(rv))

            wr = T.call_extern("float32", "rsf_wmax", r_max)
            if lane == 0:
                w_max[warp] = wr
            T.sync_threads()

            mr = T.alloc_var(T.float32, w_max[0])
            for i in T.unroll(1, 10):
                mr = T.max(mr, w_max[i])
            sr_h = _rotation_scale(mr)
            if tid == 0:
                S[row, 0] = sr_h
            if tid < top_k:
                DS[slot_s[tid], 0] = sr_h
            inv_r = T.call_extern("float32", "__fdiv_rn", 1.0, T.cast(sr_h, T.float32))

            for b in T.unroll(2):
                blk = warp * 2 + b
                base = blk * 128 + lane
                for sub in T.unroll(4):
                    col = base + sub * 32
                    qr = _rotation_code(rot_v[b * 4 + sub], sr_h, inv_r)
                    Q[row, col] = T.cast(qr, T.int8)
                    q_rot_s[col] = T.cast(qr, T.int8)
            T.sync_threads()

            c0 = tid * 8
            x_u32 = T.call_pure_extern(
                "uint32",
                "rsf_pack_i8x4",
                T.cast(q_rot_s[c0 + 0], T.int32),
                T.cast(q_rot_s[c0 + 1], T.int32),
                T.cast(q_rot_s[c0 + 2], T.int32),
                T.cast(q_rot_s[c0 + 3], T.int32),
            )
            y_u32 = T.call_pure_extern(
                "uint32",
                "rsf_pack_i8x4",
                T.cast(q_rot_s[c0 + 4], T.int32),
                T.cast(q_rot_s[c0 + 5], T.int32),
                T.cast(q_rot_s[c0 + 6], T.int32),
                T.cast(q_rot_s[c0 + 7], T.int32),
            )
            lp = T.call_pure_extern("uint32", "rsf_low_plane", x_u32, y_u32)
            hp = T.call_pure_extern("uint32", "rsf_high_plane", x_u32, y_u32)
            lsum = T.call_pure_extern("int32", "rsf_nib_sum", x_u32, y_u32)
            wsum = T.call_extern("int32", "rsf_wsum_i32", lsum)
            if lane == 0:
                w_sum[warp] = wsum
            for rank in T.unroll(top_k):
                sl = slot_s[rank]
                Low[sl, tid] = lp
                High[sl, tid] = hp
            T.sync_threads()
            if tid < top_k:
                Sum[slot_s[tid]] = (
                    w_sum[0]
                    + w_sum[1]
                    + w_sum[2]
                    + w_sum[3]
                    + w_sum[4]
                    + w_sum[5]
                    + w_sum[6]
                    + w_sum[7]
                    + w_sum[8]
                    + w_sum[9]
                )

    return rows_rot_scat_fast


_SSM_VEC4_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ void orinfer_ssm_norm_rot_vec4_row(
    const void* __restrict__ X_v,
    const void* __restrict__ Z_v,
    const float* __restrict__ W,
    const signed char* __restrict__ Signs,
    signed char* __restrict__ Q,
    void* __restrict__ S_v,
    int row,
    float* __restrict__ s_max
) {
    // 256 threads = 8 warps, each warp handles 6 heads (48 heads / 8 warps).
    // Lane t owns 4 contiguous elements [4*t .. 4*t+3] of each 128-dim head.
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* xr = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * 6144;
    const __half* zr = static_cast<const __half*>(Z_v) + static_cast<size_t>(row) * 6144;
    float4 w4 = *reinterpret_cast<const float4*>(W + lane * 4);
    float vals[24];
    float local_max = 0.0f;
    #pragma unroll
    for (int hl = 0; hl < 6; ++hl) {
        int head = hl * 8 + warp;
        int col = head * 128 + lane * 4;
        uint2 xv = *reinterpret_cast<const uint2*>(xr + col);
        uint2 zv = *reinterpret_cast<const uint2*>(zr + col);
        int sv = *reinterpret_cast<const int*>(Signs + col);
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        const __half* zh = reinterpret_cast<const __half*>(&zv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float x0 = __half2float(xh[0]), x1 = __half2float(xh[1]), x2 = __half2float(xh[2]), x3 = __half2float(xh[3]);
        float ssq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 16);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 8);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 4);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
        float inv_rms = rsqrtf(ssq / 128.0f + 1e-6f);
        float z0 = __half2float(zh[0]), z1 = __half2float(zh[1]), z2 = __half2float(zh[2]), z3 = __half2float(zh[3]);
        float v0 = __half2float(__float2half_rn((x0 * inv_rms * w4.x) / (1.0f + expf(-z0)))) * static_cast<float>(sp[0]);
        float v1 = __half2float(__float2half_rn((x1 * inv_rms * w4.y) / (1.0f + expf(-z1)))) * static_cast<float>(sp[1]);
        float v2 = __half2float(__float2half_rn((x2 * inv_rms * w4.z) / (1.0f + expf(-z2)))) * static_cast<float>(sp[2]);
        float v3 = __half2float(__float2half_rn((x3 * inv_rms * w4.w) / (1.0f + expf(-z3)))) * static_cast<float>(sp[3]);
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            bool hi = (lane & mask) != 0;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        v0 = __half2float(__float2half_rn(v0 * 0.08838834764831845f));
        v1 = __half2float(__float2half_rn(v1 * 0.08838834764831845f));
        v2 = __half2float(__float2half_rn(v2 * 0.08838834764831845f));
        v3 = __half2float(__float2half_rn(v3 * 0.08838834764831845f));
        vals[hl * 4 + 0] = v0; vals[hl * 4 + 1] = v1; vals[hl * 4 + 2] = v2; vals[hl * 4 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 16));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 8));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    float mx = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
                     fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
    __half sh = __float2half_rn((mx > 0.0f) ? fmaxf(__fdiv_rn(mx, 127.0f), 5.960464477539063e-8f) : 1.0f);
    if (tid == 0) static_cast<__half*>(S_v)[row] = sh;
    float div = __half2float(sh);
    float inv = __fdiv_rn(1.0f, div);
    signed char* qr = Q + static_cast<size_t>(row) * 6144;
    #pragma unroll
    for (int hl = 0; hl < 6; ++hl) {
        int head = hl * 8 + warp;
        int col = head * 128 + lane * 4;
        signed char q4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = vals[hl * 4 + j];
            float ratio = v * inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, div));
            q4[j] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        *reinterpret_cast<int*>(qr + col) = *reinterpret_cast<const int*>(q4);
    }
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def ssm_norm_rotate_a8_vec4(
    M: int, heads: int = 48, head_dim: int = 128, *, dynamic_rows: bool = True
):
    """Zero-SMEM uint2 vectorized GDN ssm_norm + register-FHT128 A8 quantization (K=6144)."""
    if type(M) is not int or M <= 0 or heads != 48 or head_dim != 128:
        raise ValueError("Invalid vectorized ssm_norm_rotate geometry")
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def ssm_norm_rotate_v4(
        X: T.Tensor((m, 6144), T.float16),
        Z: T.Tensor((m, 6144), T.float16),
        Weight: T.Tensor((128,), T.float32),
        Signs: T.Tensor((6144,), T.int8),
        Q: T.Tensor((m, 6144), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=256) as row:
            T.import_source(_SSM_VEC4_SOURCE)
            s_max = T.alloc_shared((8,), T.float32)
            T.call_extern(
                "void",
                "orinfer_ssm_norm_rot_vec4_row",
                T.access_ptr(X[0, 0], "r", m * 6144),
                T.access_ptr(Z[0, 0], "r", m * 6144),
                T.access_ptr(Weight[0], "r", 128),
                T.access_ptr(Signs[0], "r", 6144),
                T.access_ptr(Q[0, 0], "w", m * 6144),
                T.access_ptr(S[0, 0], "w", m),
                row,
                T.access_ptr(s_max[0], "rw", 8),
            )

    return ssm_norm_rotate_v4


_ROT2560_SHEXP_GATE_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float orinfer_rot2560_fht4_and_gate(
    const void* x_ptr, const signed char* s_ptr, const void* gw_ptr,
    float* v0, float* v1, float* v2, float* v3
) {
    const __half* xh = reinterpret_cast<const __half*>(x_ptr);
    const unsigned short* wh = reinterpret_cast<const unsigned short*>(gw_ptr);
    float sum = 0.0f;
    float vals[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = i * 32;
        float fx = __half2float(xh[off]);
        unsigned short xb;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(xb) : "f"(fx));
        float xf = __uint_as_float(static_cast<unsigned>(xb) << 16);
        float wf = __uint_as_float(static_cast<unsigned>(wh[off]) << 16);
        sum = fmaf(xf, wf, sum);
        vals[i] = fx * static_cast<float>(s_ptr[off]);
    }
    float a0 = vals[0] + vals[1], a1 = vals[0] - vals[1];
    float a2 = vals[2] + vals[3], a3 = vals[2] - vals[3];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        int flip = (threadIdx.x & step) ? -1 : 1;
        float n0 = __shfl_xor_sync(0xffffffffu, b0, step);
        float n1 = __shfl_xor_sync(0xffffffffu, b1, step);
        float n2 = __shfl_xor_sync(0xffffffffu, b2, step);
        float n3 = __shfl_xor_sync(0xffffffffu, b3, step);
        b0 = (flip > 0) ? (b0 + n0) : (n0 - b0);
        b1 = (flip > 0) ? (b1 + n1) : (n1 - b1);
        b2 = (flip > 0) ? (b2 + n2) : (n2 - b2);
        b3 = (flip > 0) ? (b3 + n3) : (n3 - b3);
    }
    const float inv_s = 0.08838834764831845f;
    *v0 = __half2float(__float2half_rn(b0 * inv_s));
    *v1 = __half2float(__float2half_rn(b1 * inv_s));
    *v2 = __half2float(__float2half_rn(b2 * inv_s));
    *v3 = __half2float(__float2half_rn(b3 * inv_s));
    return sum;
}
__device__ __forceinline__ float orinfer_rg_wsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float orinfer_rg_wmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ signed char orinfer_rg_quant(float v, float div, float inv) {
    float ratio = v * inv;
    float r = rintf(ratio);
    if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, div));
    return static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
}
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def fused_rot2560_shexp_gate(M: int, dynamic_rows: bool = True):
    """Bit-exact fused block128 rotation A8 quantize (K=2560) + BF16 shared-expert gate dot."""
    if type(M) is not int or M <= 0:
        raise ValueError("Invalid fused rot2560+shexp_gate rows")
    m_sym = row_count(M, dynamic_rows)

    @T.prim_func
    def fused_rot_shexp_gate(
        X: T.Tensor((m_sym, 2560), T.float16),
        Signs: T.Tensor((2560,), T.int8),
        GateWeight: T.Tensor((1, 2560), T.bfloat16),
        Q: T.Tensor((m_sym, 2560), T.int8),
        S: T.Tensor((m_sym, 1), T.float16),
        GateOut: T.Tensor((m_sym, 1), T.float16),
    ):
        with T.Kernel(m_sym, threads=128) as row:
            T.import_source(_ROT2560_SHEXP_GATE_SOURCE)
            tid = T.get_thread_binding()
            warp = tid // 32
            lane = tid % 32
            vals = T.alloc_local((20,), T.float32)
            wmax = T.alloc_shared((4,), T.float32)
            wsum = T.alloc_shared((4,), T.float32)
            rmax = T.alloc_local((1,), T.float32)
            gsum = T.alloc_local((1,), T.float32)
            rmax[0] = 0.0
            gsum[0] = 0.0
            for blk in T.unroll(5):
                col = (blk * 4 + warp) * 128 + lane
                v = T.alloc_local((4,), T.float32)
                gsum[0] += T.call_extern(
                    "float32",
                    "orinfer_rot2560_fht4_and_gate",
                    T.access_ptr(X[row, col], "r", 128),
                    T.access_ptr(Signs[col], "r", 128),
                    T.access_ptr(GateWeight[0, col], "r", 128),
                    T.access_ptr(v[0], "w", 1),
                    T.access_ptr(v[1], "w", 1),
                    T.access_ptr(v[2], "w", 1),
                    T.access_ptr(v[3], "w", 1),
                )
                for i in T.unroll(4):
                    vals[blk * 4 + i] = v[i]
                    rmax[0] = T.max(rmax[0], T.abs(v[i]))
            m_w = T.call_extern("float32", "orinfer_rg_wmax", rmax[0])
            s_w = T.call_extern("float32", "orinfer_rg_wsum", gsum[0])
            if lane == 0:
                wmax[warp] = m_w
                wsum[warp] = s_w
            T.sync_threads()
            gmax = T.max(T.max(wmax[0], wmax[1]), T.max(wmax[2], wmax[3]))
            scale_h = _rotation_scale(gmax)
            scale_f = T.cast(scale_h, T.float32)
            inv = T.call_extern("float32", "__fdiv_rn", 1.0, scale_f)
            if tid == 0:
                S[row, 0] = scale_h
                GateOut[row, 0] = T.cast(wsum[0] + wsum[1] + wsum[2] + wsum[3], T.float16)
            for blk in T.unroll(5):
                base = (blk * 4 + warp) * 128 + lane
                for i in T.unroll(4):
                    Q[row, base + i * 32] = T.call_extern(
                        "int8", "orinfer_rg_quant", vals[blk * 4 + i], scale_f, inv
                    )

    return fused_rot_shexp_gate


_ROT_VEC4_SOURCE = r"""
#include <cuda_fp16.h>
template <int K, int WARPS>
__device__ __forceinline__ void orinfer_rot_vec4_row(
    const void* __restrict__ X_v,
    const signed char* __restrict__ Signs,
    signed char* __restrict__ Q,
    void* __restrict__ S_v,
    int row,
    float* __restrict__ s_max
) {
    constexpr int BLOCKS_PER_WARP = (K / 128) / WARPS;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* xr = static_cast<const __half*>(X_v) + static_cast<size_t>(row) * K;
    float vals[BLOCKS_PER_WARP * 4];
    float local_max = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < BLOCKS_PER_WARP; ++bi) {
        int blk = bi * WARPS + warp;
        int col = blk * 128 + lane * 4;
        uint2 xv = *reinterpret_cast<const uint2*>(xr + col);
        int sv = *reinterpret_cast<const int*>(Signs + col);
        const __half* xh = reinterpret_cast<const __half*>(&xv);
        const signed char* sp = reinterpret_cast<const signed char*>(&sv);
        float v0 = __half2float(xh[0]) * static_cast<float>(sp[0]);
        float v1 = __half2float(xh[1]) * static_cast<float>(sp[1]);
        float v2 = __half2float(xh[2]) * static_cast<float>(sp[2]);
        float v3 = __half2float(xh[3]) * static_cast<float>(sp[3]);
        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            bool hi = (lane & mask) != 0;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
        v0 = __half2float(__float2half_rn(v0 * 0.08838834764831845f));
        v1 = __half2float(__float2half_rn(v1 * 0.08838834764831845f));
        v2 = __half2float(__float2half_rn(v2 * 0.08838834764831845f));
        v3 = __half2float(__float2half_rn(v3 * 0.08838834764831845f));
        vals[bi * 4 + 0] = v0;
        vals[bi * 4 + 1] = v1;
        vals[bi * 4 + 2] = v2;
        vals[bi * 4 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 16));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 8));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) mx = fmaxf(mx, s_max[w]);
    __half sh = __float2half_rn(
        (mx > 0.0f) ? fmaxf(__fdiv_rn(mx, 127.0f), 5.960464477539063e-8f) : 1.0f
    );
    if (tid == 0) static_cast<__half*>(S_v)[row] = sh;
    float div = __half2float(sh);
    float inv = __fdiv_rn(1.0f, div);
    signed char* qr = Q + static_cast<size_t>(row) * K;
    #pragma unroll
    for (int bi = 0; bi < BLOCKS_PER_WARP; ++bi) {
        int blk = bi * WARPS + warp;
        int col = blk * 128 + lane * 4;
        signed char q4[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = vals[bi * 4 + j];
            float ratio = v * inv;
            float r = rintf(ratio);
            if (fabsf(ratio - r) >= 0.5f - 6.103515625e-5f) r = rintf(__fdiv_rn(v, div));
            q4[j] = static_cast<signed char>(static_cast<int>(fmaxf(-127.0f, fminf(127.0f, r))));
        }
        *reinterpret_cast<int*>(qr + col) = *reinterpret_cast<const int*>(q4);
    }
}
__device__ __forceinline__ void orinfer_rot_vec4_512(
    const void* X_v, const signed char* Signs, signed char* Q, void* S_v, int row, float* s_max
) { orinfer_rot_vec4_row<512, 4>(X_v, Signs, Q, S_v, row, s_max); }
__device__ __forceinline__ void orinfer_rot_vec4_2048(
    const void* X_v, const signed char* Signs, signed char* Q, void* S_v, int row, float* s_max
) { orinfer_rot_vec4_row<2048, 4>(X_v, Signs, Q, S_v, row, s_max); }
__device__ __forceinline__ void orinfer_rot_vec4_4096(
    const void* X_v, const signed char* Signs, signed char* Q, void* S_v, int row, float* s_max
) { orinfer_rot_vec4_row<4096, 8>(X_v, Signs, Q, S_v, row, s_max); }
"""


@orin_jit(pass_configs={"tl.disable_thread_storage_sync": True})
def rotate_activation_a8_vec4(M: int, K: int, *, dynamic_rows: bool = True):
    """Zero-SMEM contiguous uint2/int register-FHT128 rotation + per-row A8 quantize."""
    if type(M) is not int or M <= 0 or K not in (512, 2048, 4096):
        raise ValueError("Invalid vec4 rotation A8 geometry")
    warps = 8 if K == 4096 else 4
    threads = warps * 32
    fn_name = f"orinfer_rot_vec4_{K}"
    m = row_count(M, dynamic_rows)

    @T.prim_func
    def rot_a8_v4(
        X: T.Tensor((m, K), T.float16),
        Signs: T.Tensor((K,), T.int8),
        Q: T.Tensor((m, K), T.int8),
        S: T.Tensor((m, 1), T.float16),
    ):
        with T.Kernel(m, threads=threads) as row:
            T.import_source(_ROT_VEC4_SOURCE)
            s_max = T.alloc_shared((warps,), T.float32)
            T.call_extern(
                "void",
                fn_name,
                T.access_ptr(X[0, 0], "r", m * K),
                T.access_ptr(Signs[0], "r", K),
                T.access_ptr(Q[0, 0], "w", m * K),
                T.access_ptr(S[0, 0], "w", m),
                row,
                T.access_ptr(s_max[0], "rw", warps),
            )

    return rot_a8_v4
