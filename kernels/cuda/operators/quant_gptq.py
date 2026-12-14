"""TileLang CUDA kernels accelerating offline DSv4.1 GPTQ/SSZ/Engram quantization and MXFP4 decoding.

Provides six cached TileLang CUDA kernels matching the exact numerical contracts of
`gptq_w4.c`, `ssz_w4.c`, `official_decode.c`, and `engram_quant.c`:
  1. `hdiag_ssz_scale`: 1-CTA-per-row register-resident Hessian-diagonal SSZ scale search
     (11 coarse + 7 fine + 1-step LS refinement in FP64 reductions, single HBM pass).
  2. `ssz_w4`: 1-CTA-per-row register-resident SSZ INT4 [-8, 7] quantizer matching `ssz_w4.c`.
  3. `gptq_diag_block`: shared-memory-resident 128-column triangular GPTQ block elimination
     matching `orinfer_gptq_diag_block` with zero inter-column HBM traffic.
  4. `gptq_cd_pass`: 1-CTA-per-row GPU-resident sparse Gauss-Seidel Coordinate Descent pass
     matching `orinfer_gptq_cd_pass` with zero PCIe host-device round-trips.
  5. `decode_mxfp4`: direct GPU MXFP4 + UE8M0 decoder matching `orinfer_official_fp4`.
  6. `engram_fp8_to_i8`: direct GPU Host Engram F8_E4M3+UE8M0 -> `i8-f32-g32-v1` converter
     matching `orinfer_engram_fp8_to_i8_records`.
"""

from functools import lru_cache

import tilelang
import tilelang.language as T


@T.macro
def _clamp_i4(x):
    return T.max(T.float32(-8.0), T.min(T.float32(7.0), T.round(x)))


@T.macro
def _clamp_i8(x):
    return T.max(T.float32(-127.0), T.min(T.float32(127.0), T.round(x)))


@T.macro
def _fp4_nibble_to_f32(code):
    """Exact MXFP4 E2M1 nibble decode: [0, 0.5, 1, 1.5, 2, 3, 4, 6] with sign bit 3."""
    mag = code & 7
    sign = T.if_then_else((code & 8) != 0, T.float32(-1.0), T.float32(1.0))
    val = T.if_then_else(
        mag == 0,
        T.float32(0.0),
        T.if_then_else(
            mag == 1,
            T.float32(0.5),
            T.if_then_else(
                mag == 2,
                T.float32(1.0),
                T.if_then_else(
                    mag == 3,
                    T.float32(1.5),
                    T.if_then_else(
                        mag == 4,
                        T.float32(2.0),
                        T.if_then_else(
                            mag == 5,
                            T.float32(3.0),
                            T.if_then_else(mag == 6, T.float32(4.0), T.float32(6.0)),
                        ),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@T.macro
def _reduce_max_256(buf, tx):
    T.sync_threads()
    if tx < 128:
        buf[tx] = T.max(buf[tx], buf[tx + 128])
    T.sync_threads()
    if tx < 64:
        buf[tx] = T.max(buf[tx], buf[tx + 64])
    T.sync_threads()
    if tx < 32:
        buf[tx] = T.max(buf[tx], buf[tx + 32])
    T.sync_threads()
    if tx < 16:
        buf[tx] = T.max(buf[tx], buf[tx + 16])
    T.sync_threads()
    if tx < 8:
        buf[tx] = T.max(buf[tx], buf[tx + 8])
    T.sync_threads()
    if tx < 4:
        buf[tx] = T.max(buf[tx], buf[tx + 4])
    T.sync_threads()
    if tx < 2:
        buf[tx] = T.max(buf[tx], buf[tx + 2])
    T.sync_threads()
    if tx == 0:
        buf[0] = T.max(buf[0], buf[1])
    T.sync_threads()


@T.macro
def _reduce_pair_256(buf_a, buf_b, tx):
    T.sync_threads()
    if tx < 128:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 128]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 128]
    T.sync_threads()
    if tx < 64:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 64]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 64]
    T.sync_threads()
    if tx < 32:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 32]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 32]
    T.sync_threads()
    if tx < 16:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 16]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 16]
    T.sync_threads()
    if tx < 8:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 8]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 8]
    T.sync_threads()
    if tx < 4:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 4]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 4]
    T.sync_threads()
    if tx < 2:
        buf_a[tx] = buf_a[tx] + buf_a[tx + 2]
        buf_b[tx] = buf_b[tx] + buf_b[tx + 2]
    T.sync_threads()
    if tx == 0:
        buf_a[0] = buf_a[0] + buf_a[1]
        buf_b[0] = buf_b[0] + buf_b[1]
    T.sync_threads()


@lru_cache(maxsize=32)
def build_hdiag_ssz_scale_kernel(K: int, *, emit_q: bool = False):
    """Build 1-CTA-per-row (256 threads) register-resident Hessian-diagonal SSZ kernel."""
    if K <= 0:
        raise ValueError(f"Expected positive K, got {K}")
    threads = 256
    N = T.dynamic("N")
    elems = (K + threads - 1) // threads

    @tilelang.jit(out_idx=[], target="cuda")
    def _compile():
        @T.prim_func
        def kernel(
            W: T.Tensor((N, K), T.float32),
            H_diag: T.Tensor((K,), T.float32),
            S_out: T.Tensor((N,), T.float32),
            Q_out: T.Tensor((N, K), T.int8),
        ):
            with T.Kernel(N, threads=threads) as row:
                tx = T.get_thread_binding()
                w_reg = T.alloc_local((elems,), T.float32)
                hd_reg = T.alloc_local((elems,), T.float32)
                whd_reg = T.alloc_local((elems,), T.float32)
                acc_max = T.alloc_local((1,), T.float32)
                acc_num = T.alloc_local((1,), T.float64)
                acc_den = T.alloc_local((1,), T.float64)

                red_f32 = T.alloc_shared((threads,), T.float32)
                red_num = T.alloc_shared((threads,), T.float64)
                red_den = T.alloc_shared((threads,), T.float64)
                bcast_f32 = T.alloc_shared((4,), T.float32)
                bcast_f64 = T.alloc_shared((4,), T.float64)

                # Single coalesced HBM read into thread-private registers.
                acc_max[0] = T.float32(0.0)
                for e in T.unroll(elems):
                    col = e * threads + tx
                    if col < K:
                        wv = W[row, col]
                        hv = H_diag[col]
                        w_reg[e] = wv
                        hd_reg[e] = hv
                        whd_reg[e] = wv * hv
                        acc_max[0] = T.max(acc_max[0], T.abs(wv))
                    else:
                        w_reg[e] = T.float32(0.0)
                        hd_reg[e] = T.float32(0.0)
                        whd_reg[e] = T.float32(0.0)

                red_f32[tx] = acc_max[0]
                _reduce_max_256(red_f32, tx)

                amax = red_f32[0]
                if amax <= T.float32(1e-30):
                    if tx == 0:
                        S_out[row] = T.float32(1e-30)
                    if emit_q:
                        for e in T.unroll(elems):
                            col = e * threads + tx
                            if col < K:
                                Q_out[row, col] = T.int8(0)
                else:
                    if tx == 0:
                        bcast_f64[0] = T.float64(-1.0)  # best_score
                        bcast_f32[0] = T.float32(0.80)  # best_alpha
                        bcast_f64[1] = T.cast(amax, T.float64) / T.float64(7.5)  # best_s
                    T.sync_threads()

                    # Coarse grid: 11 clipping ratios 0.50 .. 1.00.
                    for ai in T.Serial(11):
                        alpha = T.float32(0.50) + T.float32(0.05) * T.cast(ai, T.float32)
                        inv_s = T.float32(7.5) / (amax * alpha)
                        acc_num[0] = T.float64(0.0)
                        acc_den[0] = T.float64(0.0)
                        for e in T.unroll(elems):
                            col = e * threads + tx
                            if col < K:
                                qd = T.cast(_clamp_i4(w_reg[e] * inv_s), T.float64)
                                acc_num[0] = acc_num[0] + T.cast(whd_reg[e], T.float64) * qd
                                acc_den[0] = acc_den[0] + T.cast(hd_reg[e], T.float64) * qd * qd
                        red_num[tx] = acc_num[0]
                        red_den[tx] = acc_den[0]
                        _reduce_pair_256(red_num, red_den, tx)
                        if tx == 0:
                            num = red_num[0]
                            den = red_den[0]
                            if den >= T.float64(1e-30):
                                sc = (num * num) / den
                                if sc > bcast_f64[0]:
                                    bcast_f64[0] = sc
                                    bcast_f32[0] = alpha
                                    bcast_f64[1] = num / den
                        T.sync_threads()

                    best_alpha = bcast_f32[0]
                    # Fine grid (+/- 0.03, step 0.01) + 1-step LS refinement.
                    for di_idx in T.Serial(7):
                        alpha = best_alpha + T.float32(0.01) * T.cast(di_idx - 3, T.float32)
                        if alpha >= T.float32(0.45) and alpha <= T.float32(1.02):
                            inv_s = T.float32(7.5) / (amax * alpha)
                            acc_num[0] = T.float64(0.0)
                            acc_den[0] = T.float64(0.0)
                            for e in T.unroll(elems):
                                col = e * threads + tx
                                if col < K:
                                    qd = T.cast(_clamp_i4(w_reg[e] * inv_s), T.float64)
                                    acc_num[0] = acc_num[0] + T.cast(whd_reg[e], T.float64) * qd
                                    acc_den[0] = acc_den[0] + T.cast(hd_reg[e], T.float64) * qd * qd
                            red_num[tx] = acc_num[0]
                            red_den[tx] = acc_den[0]
                            _reduce_pair_256(red_num, red_den, tx)
                            if tx == 0:
                                den1 = red_den[0]
                                if den1 >= T.float64(1e-30):
                                    s1 = T.max(red_num[0] / den1, T.float64(1e-30))
                                    bcast_f32[1] = T.cast(T.float64(1.0) / s1, T.float32)
                                else:
                                    bcast_f32[1] = T.float32(0.0)
                            T.sync_threads()

                            inv_s1 = bcast_f32[1]
                            if inv_s1 > T.float32(0.0):
                                acc_num[0] = T.float64(0.0)
                                acc_den[0] = T.float64(0.0)
                                for e in T.unroll(elems):
                                    col = e * threads + tx
                                    if col < K:
                                        qd = T.cast(_clamp_i4(w_reg[e] * inv_s1), T.float64)
                                        acc_num[0] = acc_num[0] + T.cast(whd_reg[e], T.float64) * qd
                                        acc_den[0] = (
                                            acc_den[0] + T.cast(hd_reg[e], T.float64) * qd * qd
                                        )
                                red_num[tx] = acc_num[0]
                                red_den[tx] = acc_den[0]
                                _reduce_pair_256(red_num, red_den, tx)
                                if tx == 0:
                                    num2 = red_num[0]
                                    den2 = red_den[0]
                                    if den2 >= T.float64(1e-30):
                                        sc2 = (num2 * num2) / den2
                                        if sc2 > bcast_f64[0]:
                                            bcast_f64[0] = sc2
                                            bcast_f64[1] = num2 / den2
                            T.sync_threads()

                    if emit_q:
                        # Extra LS refinement passes matching ssz_w4.c lines 97-119.
                        if tx == 0:
                            bs = T.max(bcast_f64[1], T.float64(1e-30))
                            bcast_f32[2] = T.cast(T.float64(1.0) / bs, T.float32)
                        T.sync_threads()
                        inv_sf0 = bcast_f32[2]
                        acc_num[0] = T.float64(0.0)
                        acc_den[0] = T.float64(0.0)
                        for e in T.unroll(elems):
                            col = e * threads + tx
                            if col < K:
                                qd = T.cast(_clamp_i4(w_reg[e] * inv_sf0), T.float64)
                                acc_num[0] = acc_num[0] + T.cast(whd_reg[e], T.float64) * qd
                                acc_den[0] = acc_den[0] + T.cast(hd_reg[e], T.float64) * qd * qd
                        red_num[tx] = acc_num[0]
                        red_den[tx] = acc_den[0]
                        _reduce_pair_256(red_num, red_den, tx)
                        if tx == 0:
                            if red_den[0] >= T.float64(1e-30):
                                sc3 = (red_num[0] * red_num[0]) / red_den[0]
                                if sc3 >= bcast_f64[0]:
                                    bcast_f64[1] = red_num[0] / red_den[0]
                            sf = T.max(T.cast(bcast_f64[1], T.float32), T.float32(1e-30))
                            bcast_f32[2] = T.float32(1.0) / sf
                            bcast_f32[3] = sf
                        T.sync_threads()

                        inv_sf = bcast_f32[2]
                        acc_num[0] = T.float64(0.0)
                        acc_den[0] = T.float64(0.0)
                        for e in T.unroll(elems):
                            col = e * threads + tx
                            if col < K:
                                qf = _clamp_i4(w_reg[e] * inv_sf)
                                Q_out[row, col] = T.cast(qf, T.int8)
                                qd = T.cast(qf, T.float64)
                                acc_num[0] = acc_num[0] + T.cast(whd_reg[e], T.float64) * qd
                                acc_den[0] = acc_den[0] + T.cast(hd_reg[e], T.float64) * qd * qd
                        red_num[tx] = acc_num[0]
                        red_den[tx] = acc_den[0]
                        _reduce_pair_256(red_num, red_den, tx)
                        if tx == 0:
                            sf_final = T.if_then_else(
                                red_den[0] >= T.float64(1e-30),
                                T.max(T.cast(red_num[0] / red_den[0], T.float32), T.float32(1e-30)),
                                bcast_f32[3],
                            )
                            S_out[row] = sf_final
                    else:
                        if tx == 0:
                            S_out[row] = T.max(T.cast(bcast_f64[1], T.float32), T.float32(1e-30))

        return kernel

    return _compile()


@lru_cache(maxsize=16)
def build_gptq_diag_block_kernel(B: int = 128, BM: int = 64):
    """Build shared-memory-resident B-column GPTQ diagonal block elimination kernel."""
    if B <= 0 or BM <= 0:
        raise ValueError("B and BM must be positive")
    N = T.dynamic("N")

    @tilelang.jit(out_idx=[], target="cuda")
    def _compile():
        @T.prim_func
        def kernel(
            W_blk: T.Tensor((N, B), T.float32),
            Hinv_b: T.Tensor((B, B), T.float32),
            Scales: T.Tensor((N,), T.float32),
            Q_blk: T.Tensor((N, B), T.int8),
            E_blk: T.Tensor((N, B), T.float32),
        ):
            with T.Kernel(T.ceildiv(N, BM), threads=BM) as bx:
                tx = T.get_thread_binding()
                # Pad W_s columns by +1 to eliminate shared-memory bank conflicts across threads.
                H_s = T.alloc_shared((B, B), T.float32)
                W_s = T.alloc_shared((BM, B + 1), T.float32)

                total_h = B * B
                for idx in T.Serial(T.ceildiv(total_h, BM)):
                    flat = idx * BM + tx
                    if flat < total_h:
                        H_s[flat // B, flat % B] = Hinv_b[flat // B, flat % B]

                r_base = bx * BM
                total_w = BM * B
                for idx in T.Serial(T.ceildiv(total_w, BM)):
                    flat = idx * BM + tx
                    if flat < total_w:
                        lr = flat // B
                        lc = flat % B
                        gr = r_base + lr
                        W_s[lr, lc] = T.if_then_else(gr < N, W_blk[gr, lc], T.float32(0.0))

                T.sync_threads()

                row = r_base + tx
                if row < N:
                    s = T.max(Scales[row], T.float32(1e-30))
                    inv_s = T.float32(1.0) / s

                    for j in T.Serial(B):
                        wv = W_s[tx, j]
                        qf = _clamp_i4(wv * inv_s)
                        Q_blk[row, j] = T.cast(qf, T.int8)
                        diag = H_s[j, j]
                        e = T.if_then_else(
                            T.abs(diag) > T.float32(1e-30),
                            (wv - qf * s) / diag,
                            T.float32(0.0),
                        )
                        E_blk[row, j] = e
                        for c in T.Serial(j + 1, B):
                            W_s[tx, c] = W_s[tx, c] - e * H_s[j, c]

        return kernel

    return _compile()


@lru_cache(maxsize=16)
def build_gptq_cd_pass_kernel(K: int, threads: int = 256):
    """Build 1-CTA-per-row GPU-resident sparse Gauss-Seidel Coordinate Descent kernel."""
    if K <= 0:
        raise ValueError(f"Expected positive K, got {K}")
    N = T.dynamic("N")
    steps = (K + threads - 1) // threads

    @tilelang.jit(out_idx=[], target="cuda")
    def _compile():
        @T.prim_func
        def kernel(
            H: T.Tensor((K, K), T.float32),
            H_diag: T.Tensor((K,), T.float32),
            Perm: T.Tensor((K,), T.int32),
            Scales: T.Tensor((N,), T.float32),
            Q_io: T.Tensor((N, K), T.int8),
            R_in: T.Tensor((N, K), T.float32),
        ):
            with T.Kernel(N, threads=threads) as row:
                tx = T.get_thread_binding()
                R_s = T.alloc_shared((K,), T.float32)

                s = Scales[row]
                if s >= T.float32(1e-30):
                    inv_s = T.float32(1.0) / s
                    for st in T.Serial(steps):
                        c = st * threads + tx
                        if c < K:
                            R_s[c] = R_in[row, c]
                    T.sync_threads()

                    for pi in T.Serial(K):
                        j = Perm[pi]
                        if j >= 0 and j < K:
                            hd = H_diag[j]
                            if hd > T.float32(1e-30):
                                q_old = T.cast(Q_io[row, j], T.float32)
                                q_new = _clamp_i4(q_old + (R_s[j] * inv_s) / hd)
                                dq = q_new - q_old
                                if dq != T.float32(0.0):
                                    if tx == 0:
                                        Q_io[row, j] = T.cast(q_new, T.int8)
                                    scale_dq = s * dq
                                    for st in T.Serial(steps):
                                        c = st * threads + tx
                                        if c < K:
                                            R_s[c] = R_s[c] - scale_dq * H[j, c]
                                    T.sync_threads()

        return kernel

    return _compile()


@lru_cache(maxsize=16)
def build_decode_mxfp4_kernel(K_packed: int, threads: int = 256):
    """Build GPU MXFP4 + UE8M0 decoder matching orinfer_official_fp4."""
    if K_packed <= 0 or K_packed % 16:
        raise ValueError(f"Expected K_packed divisible by 16, got {K_packed}")
    N = T.dynamic("N")
    K = K_packed * 2
    S_cols = K_packed // 16

    @tilelang.jit(out_idx=[], target="cuda")
    def _compile():
        @T.prim_func
        def kernel(
            Packed: T.Tensor((N, K_packed), T.uint8),
            ScaleBits: T.Tensor((N, S_cols), T.uint8),
            Out: T.Tensor((N, K), T.float32),
        ):
            with T.Kernel(T.ceildiv(N * K_packed, threads), threads=threads) as bx:
                tx = T.get_thread_binding()
                flat = bx * threads + tx
                total = N * K_packed
                if flat < total:
                    r = flat // K_packed
                    bcol = flat % K_packed
                    byte_val = T.cast(Packed[r, bcol], T.int32)
                    ebits = T.cast(ScaleBits[r, bcol // 16], T.int32)
                    f_bits = T.if_then_else(ebits == 0, T.int32(0x00400000), ebits << 23)
                    sc = T.reinterpret(T.float32, f_bits)
                    Out[r, bcol * 2] = _fp4_nibble_to_f32(byte_val & 15) * sc
                    Out[r, bcol * 2 + 1] = _fp4_nibble_to_f32((byte_val >> 4) & 15) * sc

        return kernel

    return _compile()


def hdiag_ssz_scale_tilelang(wp, hd_p):
    """Run TileLang CUDA Hessian-diagonal SSZ scale search."""
    import torch

    n, k = wp.shape
    wp_c = wp.contiguous()
    hd_c = hd_p.contiguous()
    s_out = torch.empty((n,), dtype=torch.float32, device=wp.device)
    q_dummy = torch.empty((n, k), dtype=torch.int8, device=wp.device)
    kernel = build_hdiag_ssz_scale_kernel(k, emit_q=False)
    kernel(wp_c, hd_c, s_out, q_dummy)
    return s_out


def ssz_w4_tilelang(w_t):
    """Run TileLang CUDA SSZ INT4 [-8, 7] quantizer matching ssz_w4.c."""
    import torch

    w = w_t.to(dtype=torch.float32).contiguous()
    n, k = w.shape
    ones = torch.ones((k,), dtype=torch.float32, device=w.device)
    s_out = torch.empty((n,), dtype=torch.float32, device=w.device)
    q_out = torch.empty((n, k), dtype=torch.int8, device=w.device)
    kernel = build_hdiag_ssz_scale_kernel(k, emit_q=True)
    kernel(w, ones, s_out, q_out)
    err = float((w - q_out.float() * s_out[:, None]).square().sum(dtype=torch.float64).item())
    en = max(float(w.square().sum(dtype=torch.float64).item()), 1e-30)
    return q_out, s_out, max(err, 0.0) / en


def blocked_gptq_tilelang(w_t, hinv_ch, perm, invperm, hd_p, *, block_size: int = 128):
    """Run TileLang CUDA blocked Act-Order GPTQ elimination (TileLang diag + cuBLAS update)."""
    import torch

    n, k = w_t.shape
    dev = w_t.device
    wp = w_t.index_select(1, perm).contiguous().clone()
    s = hdiag_ssz_scale_tilelang(wp, hd_p)

    qp = torch.empty((n, k), dtype=torch.int8, device=dev)
    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        cnt = i2 - i1
        wb = wp[:, i1:i2].contiguous()
        hb = hinv_ch[i1:i2, i1:i2].contiguous()
        qb = torch.empty((n, cnt), dtype=torch.int8, device=dev)
        eb = torch.empty((n, cnt), dtype=torch.float32, device=dev)
        diag_kernel = build_gptq_diag_block_kernel(B=cnt, BM=64)
        diag_kernel(wb, hb, s, qb, eb)
        qp[:, i1:i2] = qb
        if i2 < k:
            wp[:, i2:].addmm_(eb, hinv_ch[i1:i2, i2:], alpha=-1.0)

    return qp.index_select(1, invperm).contiguous(), s


def gptq_cd_pass_tilelang(h_damped, perm, scales, q_io, r_in) -> None:
    """Run TileLang CUDA sparse Gauss-Seidel Coordinate Descent pass in-place on q_io."""
    import torch

    k = h_damped.shape[0]
    h_c = h_damped.contiguous()
    hd_c = torch.diagonal(h_c).contiguous()
    perm_i32 = perm.to(dtype=torch.int32).contiguous()
    s_c = scales.contiguous()
    r_c = r_in.contiguous()
    kernel = build_gptq_cd_pass_kernel(k)
    kernel(h_c, hd_c, perm_i32, s_c, q_io, r_c)


def decode_mxfp4_tilelang(packed_u8, scale_u8):
    """Decode MXFP4 + UE8M0 directly on CUDA via TileLang."""
    import torch

    p_c = packed_u8.contiguous()
    s_c = scale_u8.contiguous()
    n, k_packed = p_c.shape
    out = torch.empty((n, k_packed * 2), dtype=torch.float32, device=p_c.device)
    kernel = build_decode_mxfp4_kernel(k_packed)
    kernel(p_c, s_c, out)
    return out


@lru_cache(maxsize=8)
def build_engram_fp8_to_i8_kernel(width: int, threads: int = 256):
    """Build GPU Host Engram FP8+E8M0 -> i8-f32-g32-v1 converter matching engram_quant.c."""
    if width <= 0 or width % 32:
        raise ValueError(f"Expected positive width divisible by 32, got {width}")
    groups = width // 32
    row_bytes = width + groups * 4
    R = T.dynamic("R")

    @tilelang.jit(out_idx=[], target="cuda")
    def _compile():
        @T.prim_func
        def kernel(
            W_fp8: T.Tensor((R, width), T.uint8),
            S_e8m0: T.Tensor((R, groups), T.uint8),
            Fp8Lut: T.Tensor((256,), T.float32),
            OutRec: T.Tensor((R, row_bytes), T.uint8),
            ErrGrp: T.Tensor((R, groups), T.float64),
            EnergyGrp: T.Tensor((R, groups), T.float64),
        ):
            with T.Kernel(T.ceildiv(R * groups, threads), threads=threads) as bx:
                tx = T.get_thread_binding()
                flat = bx * threads + tx
                total = R * groups
                if flat < total:
                    r = flat // groups
                    g = flat % groups
                    vals = T.alloc_local((32,), T.float32)
                    q0 = T.alloc_local((32,), T.int8)
                    q1 = T.alloc_local((32,), T.int8)
                    amax = T.alloc_local((1,), T.float32)
                    energy = T.alloc_local((1,), T.float64)
                    num0 = T.alloc_local((1,), T.float64)
                    den0 = T.alloc_local((1,), T.float64)
                    err0 = T.alloc_local((1,), T.float64)
                    num1 = T.alloc_local((1,), T.float64)
                    den1 = T.alloc_local((1,), T.float64)
                    err1 = T.alloc_local((1,), T.float64)
                    best_scale = T.alloc_local((1,), T.float32)
                    best_err = T.alloc_local((1,), T.float64)
                    use_q1 = T.alloc_local((1,), T.int32)

                    ebits = T.cast(S_e8m0[r, g], T.int32)
                    f_bits = T.if_then_else(
                        ebits == 255,
                        T.int32(0),
                        T.if_then_else(ebits == 0, T.int32(0x00400000), ebits << 23),
                    )
                    block_scale = T.reinterpret(T.float32, f_bits)

                    amax[0] = T.float32(0.0)
                    energy[0] = T.float64(0.0)
                    for j in T.unroll(32):
                        w_code = T.cast(W_fp8[r, g * 32 + j], T.int32)
                        v = Fp8Lut[w_code] * block_scale
                        v_clean = T.if_then_else(
                            (v == v) and (T.abs(v) <= T.float32(3.4028234e38)),
                            v,
                            T.float32(0.0),
                        )
                        vals[j] = v_clean
                        amax[0] = T.max(amax[0], T.abs(v_clean))
                        vd = T.cast(v_clean, T.float64)
                        energy[0] = energy[0] + vd * vd
                    EnergyGrp[r, g] = energy[0]

                    if amax[0] <= T.float32(1e-30):
                        for j in T.unroll(32):
                            OutRec[r, g * 32 + j] = T.uint8(0)
                        zero_s_bits = T.reinterpret(T.uint32, T.float32(1e-30))
                        OutRec[r, width + g * 4 + 0] = T.cast(zero_s_bits & T.uint32(0xFF), T.uint8)
                        OutRec[r, width + g * 4 + 1] = T.cast(
                            (zero_s_bits >> T.uint32(8)) & T.uint32(0xFF), T.uint8
                        )
                        OutRec[r, width + g * 4 + 2] = T.cast(
                            (zero_s_bits >> T.uint32(16)) & T.uint32(0xFF), T.uint8
                        )
                        OutRec[r, width + g * 4 + 3] = T.cast(
                            (zero_s_bits >> T.uint32(24)) & T.uint32(0xFF), T.uint8
                        )
                        ErrGrp[r, g] = T.float64(0.0)
                    else:
                        s0 = T.max(amax[0] / T.float32(127.0), T.float32(1e-30))
                        inv_s0 = T.float32(1.0) / s0
                        s0_d = T.cast(s0, T.float64)
                        num0[0] = T.float64(0.0)
                        den0[0] = T.float64(0.0)
                        err0[0] = T.float64(0.0)
                        for j in T.unroll(32):
                            qf0 = _clamp_i8(vals[j] * inv_s0)
                            q0[j] = T.cast(qf0, T.int8)
                            qd0 = T.cast(qf0, T.float64)
                            vd0 = T.cast(vals[j], T.float64)
                            num0[0] = num0[0] + vd0 * qd0
                            den0[0] = den0[0] + qd0 * qd0
                            d0 = vd0 - s0_d * qd0
                            err0[0] = err0[0] + d0 * d0

                        best_scale[0] = s0
                        best_err[0] = err0[0]
                        use_q1[0] = T.int32(0)

                        if den0[0] >= T.float64(1e-30) and num0[0] > T.float64(0.0):
                            s1 = T.cast(num0[0] / den0[0], T.float32)
                            if (
                                (s1 == s1)
                                and (s1 >= T.float32(1e-30))
                                and (s1 <= T.float32(3.4028234e38))
                            ):
                                inv_s1 = T.float32(1.0) / s1
                                num1[0] = T.float64(0.0)
                                den1[0] = T.float64(0.0)
                                for j in T.unroll(32):
                                    qf1 = _clamp_i8(vals[j] * inv_s1)
                                    q1[j] = T.cast(qf1, T.int8)
                                    qd1 = T.cast(qf1, T.float64)
                                    num1[0] = num1[0] + T.cast(vals[j], T.float64) * qd1
                                    den1[0] = den1[0] + qd1 * qd1
                                if den1[0] >= T.float64(1e-30) and num1[0] > T.float64(0.0):
                                    s1_ls = T.cast(num1[0] / den1[0], T.float32)
                                    if (
                                        (s1_ls == s1_ls)
                                        and (s1_ls >= T.float32(1e-30))
                                        and (s1_ls <= T.float32(3.4028234e38))
                                    ):
                                        err1[0] = T.float64(0.0)
                                        s1_d = T.cast(s1_ls, T.float64)
                                        for j in T.unroll(32):
                                            d1 = T.cast(vals[j], T.float64) - s1_d * T.cast(
                                                q1[j], T.float64
                                            )
                                            err1[0] = err1[0] + d1 * d1
                                        if err1[0] < best_err[0]:
                                            best_err[0] = err1[0]
                                            best_scale[0] = s1_ls
                                            use_q1[0] = T.int32(1)

                        for j in T.unroll(32):
                            qv = T.if_then_else(use_q1[0] != 0, q1[j], q0[j])
                            OutRec[r, g * 32 + j] = T.cast(
                                T.cast(qv, T.int32) & T.int32(0xFF), T.uint8
                            )
                        s_bits = T.reinterpret(T.uint32, best_scale[0])
                        OutRec[r, width + g * 4 + 0] = T.cast(s_bits & T.uint32(0xFF), T.uint8)
                        OutRec[r, width + g * 4 + 1] = T.cast(
                            (s_bits >> T.uint32(8)) & T.uint32(0xFF), T.uint8
                        )
                        OutRec[r, width + g * 4 + 2] = T.cast(
                            (s_bits >> T.uint32(16)) & T.uint32(0xFF), T.uint8
                        )
                        OutRec[r, width + g * 4 + 3] = T.cast(
                            (s_bits >> T.uint32(24)) & T.uint32(0xFF), T.uint8
                        )
                        ErrGrp[r, g] = best_err[0]

        return kernel

    return _compile()


_FP8_LUT_CACHE = {}


def engram_fp8_to_i8_tilelang(fp8_bytes, scale_bytes, fp8_lut, *, device="cuda:0"):
    """Convert Host Engram FP8+E8M0 rows into i8-f32-g32-v1 records on CUDA via TileLang."""
    import numpy as np
    import torch

    w = np.ascontiguousarray(fp8_bytes, dtype=np.uint8)
    s = np.ascontiguousarray(scale_bytes, dtype=np.uint8)
    if w.ndim != 2 or s.ndim != 2 or w.shape[0] != s.shape[0] or w.shape[1] % 32:
        raise ValueError("Invalid Engram FP8/E8M0 chunk geometry")
    rows, width = w.shape
    groups = width // 32
    if s.shape[1] != groups:
        raise ValueError(f"Expected {groups} E8M0 scale groups, got {s.shape[1]}")

    dev_key = str(device)
    lut_dev = _FP8_LUT_CACHE.get(dev_key)
    if lut_dev is None:
        clean_lut = np.nan_to_num(
            np.asarray(fp8_lut, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        lut_dev = torch.from_numpy(np.ascontiguousarray(clean_lut)).to(device=device)
        _FP8_LUT_CACHE[dev_key] = lut_dev

    w_dev = torch.from_numpy(w).to(device=device, non_blocking=False)
    s_dev = torch.from_numpy(s).to(device=device, non_blocking=False)
    out_dev = torch.empty((rows, width + groups * 4), dtype=torch.uint8, device=device)
    err_dev = torch.empty((rows, groups), dtype=torch.float64, device=device)
    energy_dev = torch.empty((rows, groups), dtype=torch.float64, device=device)

    kernel = build_engram_fp8_to_i8_kernel(width)
    kernel(w_dev, s_dev, lut_dev, out_dev, err_dev, energy_dev)

    total_err = float(err_dev.sum(dtype=torch.float64).item())
    total_energy = float(energy_dev.sum(dtype=torch.float64).item())
    return out_dev.cpu().numpy(), total_err, total_energy
