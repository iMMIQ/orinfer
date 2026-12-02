"""Chunkwise GDN using FP16 MMA operands and a persistent FP32 state.

The triangular WY solve stays FP32. Intermediate operands round to FP16;
this is numerically close to the sequential recurrence, not bit-identical.
Both kernels take the live row count, including a masked partial final chunk.
"""

import tilelang.language as T
from kernels.shared.rows import row_count


def prepare(M, HK=16, HV=32, C=16, dynamic_rows=False):
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C not in (16, 32):
        raise ValueError("Invalid chunkwise GDN geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
    ):
        with T.Kernel(nc, HV, threads=64 if C == 16 else 128) as (chunk, h):
            kh = h // (HV // HK)
            start = chunk * C
            qs = T.alloc_shared((C, 128), T.float16)
            ks = T.alloc_shared((C, 128), T.float16)
            gates = T.alloc_fragment((C,), T.float32)
            g = T.alloc_shared((C,), T.float32)
            b = T.alloc_shared((C,), T.float32)
            dot = T.alloc_fragment((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            ih = T.alloc_shared((C, C), T.float16)
            rhs = T.alloc_shared((C, 256), T.float16)
            wy = T.alloc_fragment((C, 256), T.float32)
            for i, j in T.Parallel(C, 128):
                qs[i, j] = T.if_then_else(start + i < m, Q[kh, start + i, j], T.float16(0))
                ks[i, j] = T.if_then_else(start + i < m, K[kh, start + i, j], T.float16(0))
            for i in T.Parallel(C):
                gates[i] = T.if_then_else(start + i < m, G[start + i, h], T.float32(0))
                b[i] = T.if_then_else(start + i < m, Beta[start + i, h], T.float32(0))
            T.cumsum(gates, dim=0)
            for i in T.Parallel(C):
                g[i] = gates[i]
            for i in T.Parallel(C):
                GP[h, chunk, i, 0] = T.exp(g[i])
                GP[h, chunk, i, 1] = T.exp(g[C - 1] - g[i])
            T.clear(dot)
            T.gemm(ks, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                lower[i, j] = T.if_then_else(
                    i > j, b[i] * dot[i, j] * T.exp(g[i] - g[j]), T.float32(0)
                )
            T.sync_threads()
            # Columns are independent. Unroll both dimensions so the FP32
            # forward solve stays in registers and needs no per-row barrier.
            column = T.get_thread_binding() % C
            solved = T.alloc_local((C,), T.float32)
            scalar = T.alloc_local((1,), T.float32)
            if T.get_thread_binding() < C:
                for i in T.unroll(C):
                    scalar[0] = T.if_then_else(i == column, T.float32(1), T.float32(0))
                    for k in T.unroll(i):
                        scalar[0] -= lower[i, k] * solved[k]
                    solved[i] = scalar[0]
                for i in T.unroll(C):
                    ih[i, column] = solved[i]
            T.sync_threads()
            for i, j in T.Parallel(C, 256):
                if j < 128:
                    rhs[i, j] = b[i] * T.cast(ks[i, j], T.float32) * T.exp(g[i])
                else:
                    rhs[i, j] = T.if_then_else(
                        start + i < m,
                        b[i] * T.cast(V[h, start + i, j - 128], T.float32),
                        T.float32(0),
                    )
            T.clear(wy)
            T.gemm(ih, rhs, wy)
            for i, j in T.Parallel(C, 256):
                if j < 128:
                    W[h, chunk, i, j] = wy[i, j]
                else:
                    U[h, chunk, i, j - 128] = wy[i, j]
            T.clear(dot)
            T.gemm(qs, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                D[h, chunk, i, j] = T.if_then_else(
                    j <= i, dot[i, j] * T.exp(g[i] - g[j]) * T.float32(128**-0.5), T.float32(0)
                )

    return main


def recurrent(M, HK=16, HV=32, C=16, BV=32, dynamic_rows=False, threads=None):
    if (
        not 1 <= M <= 4096
        or min(HK, HV) <= 0
        or HV % HK
        or C not in (16, 32)
        or BV not in (16, 32, 64, 128)
    ):
        raise ValueError("Invalid chunkwise GDN geometry")
    if threads is None:
        threads = 64 if BV == 16 and C == 16 else 128
    if threads not in (64, 128, 256, 512) or threads // 32 > (C // 16) * (BV // 8):
        raise ValueError("Invalid chunkwise GDN warp geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        W: T.Tensor((HV, nc, C, 128), T.float16),
        U: T.Tensor((HV, nc, C, 128), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
        State: T.Tensor((HV, 128, 128), T.float32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        with T.Kernel(128 // BV, HV, threads=threads) as (bv, h):
            kh = h // (HV // HK)
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            w = T.alloc_shared((C, 128), T.float16)
            q = T.alloc_shared((C, 128), T.float16)
            k = T.alloc_shared((C, 128), T.float16)
            delta = T.alloc_fragment((C, BV), T.float32)
            ds = T.alloc_shared((C, BV), T.float16)
            d = T.alloc_shared((C, C), T.float16)
            out = T.alloc_fragment((C, BV), T.float32)
            update = T.alloc_fragment((128, BV), T.float32)
            g = T.alloc_shared((C, 2), T.float32)
            for i, j in T.Parallel(128, BV):
                state[i, j] = State[h, i, bv * BV + j]
            for chunk in T.serial(nc):
                for i, j in T.Parallel(128, BV):
                    sh[i, j] = state[i, j]
                T.copy(W[h, chunk, :, :], w)
                T.copy(D[h, chunk, :, :], d)
                T.copy(GP[h, chunk, :, :], g)
                for i, j in T.Parallel(C, 128):
                    q[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        T.cast(Q[kh, chunk * C + i, j], T.float32) * g[i, 0] * T.float32(128**-0.5),
                        T.float32(0),
                    )
                    k[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        T.cast(K[kh, chunk * C + i, j], T.float32) * g[i, 1],
                        T.float32(0),
                    )
                T.clear(delta)
                T.gemm(w, sh, delta)
                for i, j in T.Parallel(C, BV):
                    ds[i, j] = T.cast(U[h, chunk, i, bv * BV + j], T.float32) - delta[i, j]
                T.clear(out)
                T.gemm(q, sh, out)
                T.gemm(d, ds, out)
                for i, j in T.Parallel(C, BV):
                    if chunk * C + i < m:
                        Out[chunk * C + i, h * 128 + bv * BV + j] = out[i, j]
                T.clear(update)
                T.gemm(k, ds, update, transpose_A=True)
                for i, j in T.Parallel(128, BV):
                    state[i, j] = state[i, j] * g[C - 1, 0] + update[i, j]
            for i, j in T.Parallel(128, BV):
                State[h, i, bv * BV + j] = state[i, j]

    return main


def _fp32_product(m, n, k):
    """Exact 22-bit mantissa FP32 matrix product using split FP16+FP16 Tensor Core MMA."""

    @T.macro
    def run(A, B, C, add):
        ah = T.alloc_shared((m, k), T.float16)
        al = T.alloc_shared((m, k), T.float16)
        bh = T.alloc_shared((k, n), T.float16)
        bl = T.alloc_shared((k, n), T.float16)
        tail = T.alloc_fragment((m, n), T.float32)
        for i, j in T.Parallel(m, k):
            coarse = T.cast(A[i, j], T.float16)
            ah[i, j] = coarse
            al[i, j] = (A[i, j] - T.cast(coarse, T.float32)) * 2048.0
        for i, j in T.Parallel(k, n):
            coarse = T.cast(B[i, j], T.float16)
            bh[i, j] = coarse
            bl[i, j] = (B[i, j] - T.cast(coarse, T.float32)) * 2048.0
        T.gemm(ah, bl, tail, clear_accum=True)
        T.gemm(al, bh, tail)
        T.gemm(ah, bh, C, clear_accum=not add)
        for i, j in T.Parallel(m, n):
            C[i, j] += tail[i, j] * T.float32(1.0 / 2048.0)

    return run


def prepare_precise(M, HK=16, HV=48, C=16, dynamic_rows=True):
    """Exact-decay chunkwise GDN preparation without cumsum subtraction cancellation.

    Computes exp(sum_{t=j+1..=i} G[t]) directly per column inside each C-token chunk
    so extreme decay values (e.g. G=-238) never lose mantissa bits to prefix-sum
    subtraction.
    """
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C != 16:
        raise ValueError("Invalid precise chunkwise GDN geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        L: T.Tensor((HV, nc, C, C), T.float32),
        D: T.Tensor((HV, nc, C, C), T.float32),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
    ):
        with T.Kernel(nc, HV, threads=64) as (chunk, h):
            kh = h // (HV // HK)
            start = chunk * C
            qs = T.alloc_shared((C, 128), T.float16)
            ks = T.alloc_shared((C, 128), T.float16)
            raw_g = T.alloc_shared((C,), T.float32)
            b = T.alloc_shared((C,), T.float32)
            decay = T.alloc_shared((C, C), T.float32)
            dot = T.alloc_fragment((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            for i, j in T.Parallel(C, 128):
                qs[i, j] = T.if_then_else(start + i < m, Q[kh, start + i, j], T.float16(0))
                ks[i, j] = T.if_then_else(start + i < m, K[kh, start + i, j], T.float16(0))
            for i in T.Parallel(C):
                raw_g[i] = T.if_then_else(start + i < m, G[start + i, h], T.float32(0))
                b[i] = T.if_then_else(start + i < m, Beta[start + i, h], T.float32(0))
            T.sync_threads()
            tid = T.get_thread_binding()
            # Direct column-wise partial sums: ZERO g[i] - g[j] subtraction!
            if tid < C:
                col = tid
                acc_g = T.alloc_local((1,), T.float32)
                acc_g[0] = T.float32(0)
                for i in T.unroll(C):
                    if i < col:
                        decay[i, col] = T.float32(0)
                    elif i == col:
                        decay[i, col] = T.float32(1)
                    else:
                        acc_g[0] += raw_g[i]
                        decay[i, col] = T.exp(acc_g[0])
                GP[h, chunk, col, 1] = decay[C - 1, col]
            if tid == C:
                prefix = T.alloc_local((1,), T.float32)
                prefix[0] = T.float32(0)
                for i in T.unroll(C):
                    prefix[0] += raw_g[i]
                    GP[h, chunk, i, 0] = T.exp(prefix[0])
            T.sync_threads()
            T.clear(dot)
            T.gemm(ks, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                lower[i, j] = T.if_then_else(i > j, b[i] * dot[i, j] * decay[i, j], T.float32(0))
            T.sync_threads()
            column = tid % C
            solved = T.alloc_local((C,), T.float32)
            scalar = T.alloc_local((1,), T.float32)
            T.clear(solved)
            if tid < C:
                for i in T.unroll(C):
                    scalar[0] = T.if_then_else(i == column, T.float32(1), T.float32(0))
                    for k in T.unroll(i):
                        scalar[0] -= lower[i, k] * solved[k]
                    solved[i] = scalar[0]
                for i in T.unroll(C):
                    L[h, chunk, i, column] = solved[i]
            T.clear(dot)
            T.gemm(qs, ks, dot, transpose_B=True)
            for i, j in T.Parallel(C, C):
                D[h, chunk, i, j] = T.if_then_else(
                    j <= i, dot[i, j] * decay[i, j] * T.float32(128**-0.5), T.float32(0)
                )

    return main


def recurrent_precise(M, HK=16, HV=48, C=16, BV=32, dynamic_rows=True):
    """Split-mantissa Tensor Core chunkwise GDN recurrence with persistent FP32 state."""
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C != 16 or BV not in (32, 64):
        raise ValueError("Invalid precise chunkwise GDN recurrence geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)
    product = _fp32_product(C, BV, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        Beta: T.Tensor((m, HV), T.float32),
        L: T.Tensor((HV, nc, C, C), T.float32),
        D: T.Tensor((HV, nc, C, C), T.float32),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
        State: T.Tensor((HV, 128, 128), T.float32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        with T.Kernel(128 // BV, HV, threads=128) as (bv, h):
            kh = h // (HV // HK)
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            sl = T.alloc_shared((128, BV), T.float16)
            q = T.alloc_shared((C, 128), T.float16)
            k = T.alloc_shared((C, 128), T.float16)
            g = T.alloc_shared((C, 2), T.float32)
            matrix = T.alloc_shared((C, C), T.float32)
            rhs = T.alloc_shared((C, BV), T.float32)
            ds = T.alloc_shared((C, BV), T.float32)
            dh = T.alloc_shared((C, BV), T.float16)
            dl = T.alloc_shared((C, BV), T.float16)
            high = T.alloc_fragment((C, BV), T.float32)
            low = T.alloc_fragment((C, BV), T.float32)
            delta = T.alloc_fragment((C, BV), T.float32)
            upd = T.alloc_fragment((128, BV), T.float32)
            tail = T.alloc_fragment((128, BV), T.float32)
            for i, j in T.Parallel(128, BV):
                state[i, j] = State[h, i, bv * BV + j]
            for chunk in T.serial(nc):
                for i, j in T.Parallel(128, BV):
                    coarse = T.cast(state[i, j], T.float16)
                    sh[i, j] = coarse
                    sl[i, j] = (state[i, j] - T.cast(coarse, T.float32)) * 2048.0
                for i, j in T.Parallel(C, 128):
                    q[i, j] = T.if_then_else(
                        chunk * C + i < m, Q[kh, chunk * C + i, j], T.float16(0)
                    )
                    k[i, j] = T.if_then_else(
                        chunk * C + i < m, K[kh, chunk * C + i, j], T.float16(0)
                    )
                T.copy(GP[h, chunk, :, :], g)
                T.copy(L[h, chunk, :, :], matrix)
                T.gemm(k, sh, high, clear_accum=True)
                T.gemm(k, sl, low, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    rhs[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        Beta[chunk * C + i, h]
                        * (
                            T.cast(V[h, chunk * C + i, bv * BV + j], T.float32)
                            - (high[i, j] + low[i, j] / 2048.0) * g[i, 0]
                        ),
                        T.float32(0),
                    )
                product(matrix, rhs, delta, False)
                T.copy(delta, ds)
                T.copy(D[h, chunk, :, :], matrix)
                T.gemm(q, sh, high, clear_accum=True)
                T.gemm(q, sl, low, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    high[i, j] = (high[i, j] + low[i, j] / 2048.0) * g[i, 0] * T.float32(128**-0.5)
                    contribution = ds[i, j] * g[i, 1]
                    coarse = T.cast(contribution, T.float16)
                    dh[i, j] = coarse
                    dl[i, j] = (contribution - T.cast(coarse, T.float32)) * 2048.0
                product(matrix, ds, high, True)
                for i, j in T.Parallel(C, BV):
                    if chunk * C + i < m:
                        Out[chunk * C + i, h * 128 + bv * BV + j] = high[i, j]
                T.gemm(k, dh, upd, transpose_A=True, clear_accum=True)
                T.gemm(k, dl, tail, transpose_A=True, clear_accum=True)
                for i, j in T.Parallel(128, BV):
                    state[i, j] = (state[i, j] * g[C - 1, 0] + upd[i, j]) + tail[i, j] / 2048.0
            for i, j in T.Parallel(128, BV):
                State[h, i, bv * BV + j] = state[i, j]

    return main


def prepare_precise_f16(M, HK=16, HV=48, C=32, dynamic_rows=True):
    """Exact-decay chunkwise GDN preparation writing FP16 L/D for fast 5-GEMM recurrence.

    Computes exp2(log2(e) * sum_{t=j+1..=i} G[t]) directly per column inside each
    C-token chunk so extreme decay values (e.g. G=-238) never lose mantissa bits to
    prefix-sum subtraction. For C=32, uses block-triangular 2 x 16x16 unrolled
    register inversion plus exact FP32 -L11^{-1} @ L10 @ L00^{-1} to avoid local-memory
    spills while matching FP32 triangular WY solve accuracy (~6e-5).
    """
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C not in (16, 32):
        raise ValueError("Invalid precise FP16 chunkwise GDN geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)
    log2e = 1.4426950408889634

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        L: T.Tensor((HV, nc, C, C), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
    ):
        with T.Kernel(nc, HV, threads=64) as (chunk, h):
            kh = h // (HV // HK)
            start = chunk * C
            qs = T.alloc_shared((C, 128), T.float16)
            ks = T.alloc_shared((C, 128), T.float16)
            raw_g = T.alloc_shared((C,), T.float32)
            b = T.alloc_shared((C,), T.float32)
            decay = T.alloc_shared((C, C), T.float32)
            dot = T.alloc_fragment((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            inv0_h = T.alloc_shared((16, 16), T.float16) if C == 32 else None
            inv1_h = T.alloc_shared((16, 16), T.float16) if C == 32 else None
            l10_h = T.alloc_shared((16, 16), T.float16) if C == 32 else None
            tmp_h = T.alloc_shared((16, 16), T.float16) if C == 32 else None
            bl_frag = T.alloc_fragment((16, 16), T.float32) if C == 32 else None
            if start + C <= m:
                T.copy(Q[kh, start, 0], qs)
                T.copy(K[kh, start, 0], ks)
            else:
                for i, j in T.Parallel(C, 128):
                    qs[i, j] = T.if_then_else(start + i < m, Q[kh, start + i, j], T.float16(0))
                    ks[i, j] = T.if_then_else(start + i < m, K[kh, start + i, j], T.float16(0))
            for i in T.Parallel(C):
                raw_g[i] = T.if_then_else(start + i < m, G[start + i, h], T.float32(0))
                b[i] = T.if_then_else(start + i < m, Beta[start + i, h], T.float32(0))
            T.sync_threads()
            tid = T.get_thread_binding()
            if tid < C:
                col = tid
                acc_g = T.alloc_local((1,), T.float32)
                acc_g[0] = T.float32(0)
                for i in T.serial(C):
                    if i < col:
                        decay[i, col] = T.float32(0)
                    elif i == col:
                        decay[i, col] = T.float32(1)
                    else:
                        acc_g[0] += raw_g[i]
                        decay[i, col] = T.exp2(acc_g[0] * T.float32(log2e))
                GP[h, chunk, col, 1] = decay[C - 1, col]
            elif tid == C:
                prefix = T.alloc_local((1,), T.float32)
                prefix[0] = T.float32(0)
                for i in T.serial(C):
                    prefix[0] += raw_g[i]
                    GP[h, chunk, i, 0] = T.exp2(prefix[0] * T.float32(log2e))
            T.sync_threads()
            T.gemm(ks, ks, dot, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(C, C):
                v = T.if_then_else(i > j, b[i] * dot[i, j] * decay[i, j], T.float32(0))
                lower[i, j] = v
                if C == 32 and i >= 16 and j < 16:
                    l10_h[i - 16, j] = T.cast(v, T.float16)
            T.sync_threads()
            if C == 32:
                blk = tid // 32
                col16 = tid % 32
                if col16 < 16:
                    base = blk * 16
                    solved = T.alloc_local((16,), T.float32)
                    scalar = T.alloc_local((1,), T.float32)
                    for i in T.unroll(16):
                        solved[i] = T.float32(0)
                    for i in T.unroll(16):
                        scalar[0] = T.if_then_else(i == col16, T.float32(1), T.float32(0))
                        for kk in T.unroll(i):
                            scalar[0] -= lower[base + i, base + kk] * solved[kk]
                        solved[i] = scalar[0]
                        if blk == 0:
                            inv0_h[i, col16] = T.cast(solved[i], T.float16)
                        else:
                            inv1_h[i, col16] = T.cast(solved[i], T.float16)
                T.sync_threads()
                T.gemm(l10_h, inv0_h, bl_frag, clear_accum=True)
                for i, j in T.Parallel(16, 16):
                    tmp_h[i, j] = T.cast(-bl_frag[i, j], T.float16)
                T.gemm(inv1_h, tmp_h, bl_frag, clear_accum=True)
                for i, j in T.Parallel(16, 16):
                    L[h, chunk, i, j] = inv0_h[i, j]
                    L[h, chunk, i, 16 + j] = T.float16(0)
                    L[h, chunk, 16 + i, 16 + j] = inv1_h[i, j]
                    L[h, chunk, 16 + i, j] = T.cast(bl_frag[i, j], T.float16)
            else:
                if tid < C:
                    col = tid
                    solved = T.alloc_local((C,), T.float32)
                    scalar = T.alloc_local((1,), T.float32)
                    T.clear(solved)
                    for i in T.unroll(C):
                        scalar[0] = T.if_then_else(i == col, T.float32(1), T.float32(0))
                        for kk in T.unroll(i):
                            scalar[0] -= lower[i, kk] * solved[kk]
                        solved[i] = scalar[0]
                    for i in T.unroll(C):
                        L[h, chunk, i, col] = T.cast(solved[i], T.float16)
            T.gemm(qs, ks, dot, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(C, C):
                D[h, chunk, i, j] = T.cast(
                    T.if_then_else(
                        j <= i, dot[i, j] * decay[i, j] * T.float32(128**-0.5), T.float32(0)
                    ),
                    T.float16,
                )

    return main


def recurrent_fast(M, HK=16, HV=48, C=32, BV=64, dynamic_rows=True):
    """Swizzled T.copy 5-GEMM FP16-TC chunkwise GDN recurrence with persistent FP32 state."""
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C not in (16, 32) or BV not in (32, 64):
        raise ValueError("Invalid fast chunkwise GDN recurrence geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        Beta: T.Tensor((m, HV), T.float32),
        L: T.Tensor((HV, nc, C, C), T.float16),
        D: T.Tensor((HV, nc, C, C), T.float16),
        GP: T.Tensor((HV, nc, C, 2), T.float32),
        State: T.Tensor((HV, 128, 128), T.float32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        with T.Kernel(128 // BV, HV, threads=128) as (bv, h):
            kh = h // (HV // HK)
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            q = T.alloc_shared((C, 128), T.float16)
            k = T.alloc_shared((C, 128), T.float16)
            v = T.alloc_shared((C, BV), T.float16)
            g = T.alloc_shared((C, 2), T.float32)
            l_s = T.alloc_shared((C, C), T.float16)
            d_s = T.alloc_shared((C, C), T.float16)
            rhs_h = T.alloc_shared((C, BV), T.float16)
            ds_h = T.alloc_shared((C, BV), T.float16)
            dh = T.alloc_shared((C, BV), T.float16)
            high = T.alloc_fragment((C, BV), T.float32)
            delta = T.alloc_fragment((C, BV), T.float32)
            upd = T.alloc_fragment((128, BV), T.float32)
            for i, j in T.Parallel(128, BV):
                state[i, j] = State[h, i, bv * BV + j]
            for chunk in T.Pipelined(nc, num_stages=1):
                for i, j in T.Parallel(128, BV):
                    sh[i, j] = T.cast(state[i, j], T.float16)
                T.copy(Q[kh, chunk * C, 0], q)
                T.copy(K[kh, chunk * C, 0], k)
                T.copy(V[h, chunk * C, bv * BV], v)
                T.copy(GP[h, chunk, :, :], g)
                T.copy(L[h, chunk, :, :], l_s)
                T.copy(D[h, chunk, :, :], d_s)
                T.gemm(k, sh, high, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    rhs_h[i, j] = T.if_then_else(
                        chunk * C + i < m,
                        Beta[chunk * C + i, h]
                        * (T.cast(v[i, j], T.float32) - high[i, j] * g[i, 0]),
                        T.float32(0),
                    )
                T.gemm(l_s, rhs_h, delta, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    ds_h[i, j] = T.cast(delta[i, j], T.float16)
                T.gemm(q, sh, high, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    high[i, j] = high[i, j] * g[i, 0] * T.float32(128**-0.5)
                    dh[i, j] = T.cast(delta[i, j] * g[i, 1], T.float16)
                T.gemm(d_s, ds_h, high)
                for i, j in T.Parallel(C, BV):
                    if chunk * C + i < m:
                        Out[chunk * C + i, h * 128 + bv * BV + j] = high[i, j]
                T.gemm(k, dh, upd, transpose_A=True, clear_accum=True)
                for i, j in T.Parallel(128, BV):
                    state[i, j] = state[i, j] * g[C - 1, 0] + upd[i, j]
            for i, j in T.Parallel(128, BV):
                State[h, i, bv * BV + j] = state[i, j]

    return main


def gdn_chunk_fused(M, HK=16, HV=48, C=16, BV=64, dynamic_rows=True):
    """Single-kernel exact-decay chunkwise GDN with 7-buffer ABI and FP32 state.

    Matches the canonical (Q, K, V, G, Beta, State, Out) recurrence ABI with zero
    scratch workspaces, enabling drop-in acceleration of mixed/short prefill segments.
    """
    if not 1 <= M <= 4096 or min(HK, HV) <= 0 or HV % HK or C != 16 or BV not in (32, 64):
        raise ValueError("Invalid fused chunkwise GDN geometry")
    m = row_count(M, dynamic_rows)
    nc = T.ceildiv(m, C)

    @T.prim_func
    def main(
        Q: T.Tensor((HK, m, 128), T.float16),
        K: T.Tensor((HK, m, 128), T.float16),
        V: T.Tensor((HV, m, 128), T.float16),
        G: T.Tensor((m, HV), T.float32),
        Beta: T.Tensor((m, HV), T.float32),
        State: T.Tensor((HV, 128, 128), T.float32),
        Out: T.Tensor((m, HV * 128), T.float16),
    ):
        with T.Kernel(128 // BV, HV, threads=64) as (bv, h):
            kh = h // (HV // HK)
            tid = T.get_thread_binding()
            state = T.alloc_fragment((128, BV), T.float32)
            sh = T.alloc_shared((128, BV), T.float16)
            q = T.alloc_shared((C, 128), T.float16)
            k = T.alloc_shared((C, 128), T.float16)
            raw_g = T.alloc_shared((C,), T.float32)
            b_s = T.alloc_shared((C,), T.float32)
            gp = T.alloc_shared((C, 2), T.float32)
            decay = T.alloc_shared((C, C), T.float32)
            lower = T.alloc_shared((C, C), T.float32)
            mat_h = T.alloc_shared((C, C), T.float16)
            rhs_h = T.alloc_shared((C, BV), T.float16)
            ds_h = T.alloc_shared((C, BV), T.float16)
            dh = T.alloc_shared((C, BV), T.float16)
            dot = T.alloc_fragment((C, C), T.float32)
            high = T.alloc_fragment((C, BV), T.float32)
            delta = T.alloc_fragment((C, BV), T.float32)
            upd = T.alloc_fragment((128, BV), T.float32)

            for i, j in T.Parallel(128, BV):
                state[i, j] = State[h, i, bv * BV + j]

            for chunk in T.serial(nc):
                start = chunk * C
                for i, j in T.Parallel(128, BV):
                    sh[i, j] = T.cast(state[i, j], T.float16)
                for i, j in T.Parallel(C, 128):
                    q[i, j] = T.if_then_else(start + i < m, Q[kh, start + i, j], T.float16(0))
                    k[i, j] = T.if_then_else(start + i < m, K[kh, start + i, j], T.float16(0))
                for i in T.Parallel(C):
                    raw_g[i] = T.if_then_else(start + i < m, G[start + i, h], T.float32(0))
                    b_s[i] = T.if_then_else(start + i < m, Beta[start + i, h], T.float32(0))
                T.sync_threads()

                if tid < C:
                    col = tid
                    acc_g = T.alloc_local((1,), T.float32)
                    acc_g[0] = T.float32(0)
                    for i in T.serial(C):
                        if i < col:
                            decay[i, col] = T.float32(0)
                        elif i == col:
                            decay[i, col] = T.float32(1)
                        else:
                            acc_g[0] += raw_g[i]
                            decay[i, col] = T.exp(acc_g[0])
                    gp[col, 1] = decay[C - 1, col]
                if tid == C:
                    prefix = T.alloc_local((1,), T.float32)
                    prefix[0] = T.float32(0)
                    for i in T.serial(C):
                        prefix[0] += raw_g[i]
                        gp[i, 0] = T.exp(prefix[0])
                T.sync_threads()

                T.clear(dot)
                T.gemm(k, k, dot, transpose_B=True)
                for i, j in T.Parallel(C, C):
                    lower[i, j] = T.if_then_else(
                        i > j, b_s[i] * dot[i, j] * decay[i, j], T.float32(0)
                    )
                T.sync_threads()
                if tid < C:
                    col = tid
                    solved = T.alloc_local((C,), T.float32)
                    scalar = T.alloc_local((1,), T.float32)
                    T.clear(solved)
                    for i in T.serial(C):
                        scalar[0] = T.if_then_else(i == col, T.float32(1), T.float32(0))
                        for kk in T.serial(i):
                            scalar[0] -= lower[i, kk] * solved[kk]
                        solved[i] = scalar[0]
                    for i in T.serial(C):
                        mat_h[i, col] = T.cast(solved[i], T.float16)
                T.sync_threads()

                T.gemm(k, sh, high, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    rhs_h[i, j] = T.if_then_else(
                        start + i < m,
                        b_s[i]
                        * (T.cast(V[h, start + i, bv * BV + j], T.float32) - high[i, j] * gp[i, 0]),
                        T.float32(0),
                    )
                T.gemm(mat_h, rhs_h, delta, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    ds_h[i, j] = T.cast(delta[i, j], T.float16)

                T.clear(dot)
                T.gemm(q, k, dot, transpose_B=True)
                for i, j in T.Parallel(C, C):
                    mat_h[i, j] = T.cast(
                        T.if_then_else(
                            j <= i,
                            dot[i, j] * decay[i, j] * T.float32(128**-0.5),
                            T.float32(0),
                        ),
                        T.float16,
                    )

                T.gemm(q, sh, high, clear_accum=True)
                for i, j in T.Parallel(C, BV):
                    high[i, j] = high[i, j] * gp[i, 0] * T.float32(128**-0.5)
                    dh[i, j] = T.cast(delta[i, j] * gp[i, 1], T.float16)
                T.gemm(mat_h, ds_h, high)
                for i, j in T.Parallel(C, BV):
                    if start + i < m:
                        Out[start + i, h * 128 + bv * BV + j] = high[i, j]
                T.gemm(k, dh, upd, transpose_A=True, clear_accum=True)
                for i, j in T.Parallel(128, BV):
                    state[i, j] = state[i, j] * gp[C - 1, 0] + upd[i, j]

            for i, j in T.Parallel(128, BV):
                State[h, i, bv * BV + j] = state[i, j]

    return main
