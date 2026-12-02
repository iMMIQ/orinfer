#ifndef ORINFER_CUBE_GEMM_H
#define ORINFER_CUBE_GEMM_H

namespace tl::ascend {

template <typename T, AscendC::TPosition Pos>
CATLASS_DEVICE AscendC::LocalTensor<T> orinfer_make_l0(uint32_t byte_len) {
  AscendC::TBuffAddr addr;
  addr.logicPos = static_cast<uint8_t>(Pos);
  addr.bufferHandle = nullptr;
  addr.bufferAddr = 0;
  addr.dataLen = byte_len;
  AscendC::LocalTensor<T> t;
  t.SetAddr(addr);
  return t;
}

template <typename T, typename AccT, uint32_t M, uint32_t N, uint32_t K,
          uint32_t KL0, uint32_t KSteps>
CATLASS_DEVICE void orinfer_mma_pipe(AscendC::LocalTensor<T> const &A,
                                     AscendC::LocalTensor<T> const &B,
                                     AscendC::LocalTensor<AccT> const &C,
                                     uint32_t k_idx, uint32_t) {
  static_assert(K % KL0 == 0);
  constexpr uint32_t kL0Splits = K / KL0;
  auto l0a = orinfer_make_l0<T, AscendC::TPosition::A2>(65536);
  auto l0b = orinfer_make_l0<T, AscendC::TPosition::B2>(65536);

  if (k_idx == 0) {
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
  }

  for (uint32_t ks = 0; ks < kL0Splits; ++ks) {
    uint32_t pp = (k_idx * kL0Splits + ks) & 1u;
    uint32_t l0a_base = pp * (M * KL0);
    uint32_t l0b_base = pp * (N * KL0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pp);
    tl::ascend::copy_l1_to_l0a<T, M, K>(l0a[l0a_base], A[ks * M * KL0], M, KL0);
    tl::ascend::copy_l1_to_l0b<T, N, K, true>(l0b[l0b_base], B[ks * N * KL0],
                                              KL0, N);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pp);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pp);
    tl::ascend::mma<T, AccT, M, N>(l0a[l0a_base], l0b[l0b_base], C,
                                   (k_idx == 0 && ks == 0), KL0, N);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pp);
  }

  if (k_idx + 1 == KSteps) {
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
  }
}

template <typename T, typename AccT, uint32_t M, uint32_t N, uint32_t KTotal,
          uint32_t KL0, uint32_t KSteps>
CATLASS_DEVICE void orinfer_mma_pv(AscendC::LocalTensor<T> const &A,
                                   AscendC::LocalTensor<T> const &B,
                                   AscendC::LocalTensor<AccT> const &C,
                                   uint32_t k_idx, uint32_t) {
  auto l0a = orinfer_make_l0<T, AscendC::TPosition::A2>(65536);
  auto l0b = orinfer_make_l0<T, AscendC::TPosition::B2>(65536);

  if (k_idx == 0) {
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
  }

  uint32_t pp = k_idx & 1u;
  uint32_t l0a_base = pp * (M * KL0);
  uint32_t l0b_base = pp * (KL0 * N);
  AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pp);
  tl::ascend::copy_l1_to_l0a<T, M, KTotal>(l0a[l0a_base], A[k_idx * M * KL0], M,
                                           KL0);
  tl::ascend::copy_l1_to_l0b<T, KL0, N, false>(l0b[l0b_base], B[0], KL0, N);
  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pp);
  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pp);
  tl::ascend::mma<T, AccT, M, N>(l0a[l0a_base], l0b[l0b_base], C, (k_idx == 0),
                                 KL0, N);
  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pp);

  if (k_idx + 1 == KSteps) {
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
  }
}

// Single-pass PV consuming a (128, 512) FRACTAL_NZ V tile in L1 (same layout as QK key_l1).
// d_idx=0 computes cols 0..255 (offset 0); d_idx=1 computes cols 256..511 (offset 128*256).
// Processes two KL0=64 sub-steps per k128_idx.
template <uint32_t M, uint32_t KTotal, uint32_t K128Steps>
CATLASS_DEVICE void orinfer_mma_pv128_dual(
    AscendC::LocalTensor<bfloat16_t> const &A,
    AscendC::LocalTensor<bfloat16_t> const &B,
    AscendC::LocalTensor<float> const &C,
    uint32_t k128_idx, uint32_t d_idx) {
  constexpr uint32_t KL0 = 64;
  constexpr uint32_t KTile = 128;
  auto l0a = orinfer_make_l0<bfloat16_t, AscendC::TPosition::A2>(65536);
  auto l0b = orinfer_make_l0<bfloat16_t, AscendC::TPosition::B2>(65536);
  if (k128_idx == 0 && d_idx == 0) {
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
  }
  for (uint32_t ks = 0; ks < 2; ++ks) {
    uint32_t k64 = k128_idx * 2 + ks;
    uint32_t pp = ks & 1u;
    uint32_t l0a_base = pp * (M * KL0);
    uint32_t l0b_base = pp * (KL0 * 256);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pp);
    tl::ascend::copy_l1_to_l0a<bfloat16_t, M, KTotal>(l0a[l0a_base], A[k64 * M * KL0], M, KL0);
    tl::ascend::copy_l1_to_l0b<bfloat16_t, KTile, 256, false>(
        l0b[l0b_base], B[d_idx * (KTile * 256) + ks * (KL0 * 16)], KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pp);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pp);
    tl::ascend::mma<bfloat16_t, float, M, 256>(
        l0a[l0a_base], l0b[l0b_base], C, (k64 == 0), KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pp);
  }
  if (k128_idx + 1 == K128Steps && d_idx == 1) {
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
  }
}

// Load Q (M=64, K=512) bfloat16 from L1 into L0A (64 KiB) ONCE per row so all
// QK slots reuse L0A-resident Q without repeating L1->L0A transfers.
template <uint32_t M, uint32_t K>
CATLASS_DEVICE void orinfer_qk_load_q_l0a(
    AscendC::LocalTensor<bfloat16_t> const &Q,
    AscendC::LocalTensor<bfloat16_t> const &,
    AscendC::LocalTensor<float> const &,
    uint32_t,
    uint32_t) {
  static_assert(K % 128 == 0);
  constexpr uint32_t KL0 = 128;
  constexpr uint32_t kSplits = K / KL0;
  auto l0a = orinfer_make_l0<bfloat16_t, AscendC::TPosition::A2>(65536);
  for (uint32_t ks = 0; ks < kSplits; ++ks) {
    tl::ascend::copy_l1_to_l0a<bfloat16_t, M, K>(
        l0a[ks * M * KL0], Q[ks * M * KL0], M, KL0);
  }
  AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
  AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
  AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
}

// QK MMA using L0A-resident Q (M=64, K=512) and L1 key tile B (N=128, K=512)
// with 2-buffer L0B ping-pong; upper 16 bits of slot_and_c select L0C half.
template <uint32_t M, uint32_t N, uint32_t K, uint32_t NSlots>
CATLASS_DEVICE void orinfer_qk_mma_l0a_res(
    AscendC::LocalTensor<bfloat16_t> const &,
    AscendC::LocalTensor<bfloat16_t> const &B,
    AscendC::LocalTensor<float> const &C_both,
    uint32_t slot_and_c,
    uint32_t) {
  uint32_t c_half = slot_and_c >> 16;
  uint32_t slot_idx = slot_and_c & 0xFFFFu;
  auto C = C_both[c_half * (M * 256)];
  constexpr uint32_t KL0 = 128;
  constexpr uint32_t kSplits = K / KL0;
  auto l0a = orinfer_make_l0<bfloat16_t, AscendC::TPosition::A2>(65536);
  auto l0b = orinfer_make_l0<bfloat16_t, AscendC::TPosition::B2>(65536);
  for (uint32_t ks = 0; ks < kSplits; ++ks) {
    uint32_t pp = ks & 1u;
    uint32_t l0b_base = pp * (N * KL0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pp);
    tl::ascend::copy_l1_to_l0b<bfloat16_t, N, K, true>(
        l0b[l0b_base], B[ks * N * KL0], KL0, N);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pp);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pp);
    tl::ascend::mma<bfloat16_t, float, M, N>(
        l0a[ks * M * KL0], l0b[l0b_base], C, (ks == 0), KL0, N);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pp);
  }
  if (slot_idx + 1 == NSlots) {
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
  }
}

// Single-call dual-D PV sharing L0A prob tile across d=0 (cols 0..255) and
// d=1 (cols 256..511); C_both is (2, M, 256) FP32 in L0C.
template <uint32_t M, uint32_t KTotal, uint32_t K128Steps>
CATLASS_DEVICE void orinfer_pv128_dual_shared_l0a(
    AscendC::LocalTensor<bfloat16_t> const &A,
    AscendC::LocalTensor<bfloat16_t> const &B,
    AscendC::LocalTensor<float> const &C_both,
    uint32_t k128_idx,
    uint32_t) {
  constexpr uint32_t KL0 = 64;
  constexpr uint32_t KTile = 128;
  auto l0a = orinfer_make_l0<bfloat16_t, AscendC::TPosition::A2>(65536);
  auto l0b = orinfer_make_l0<bfloat16_t, AscendC::TPosition::B2>(65536);
  if (k128_idx == 0) {
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
  }
  for (uint32_t ks = 0; ks < 2; ++ks) {
    uint32_t k64 = k128_idx * 2 + ks;
    uint32_t l0a_base = ks * (M * KL0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    tl::ascend::copy_l1_to_l0a<bfloat16_t, M, KTotal>(
        l0a[l0a_base], A[k64 * M * KL0], M, KL0);
    tl::ascend::copy_l1_to_l0b<bfloat16_t, KTile, 256, false>(
        l0b[0], B[ks * (KL0 * 16)], KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    tl::ascend::mma<bfloat16_t, float, M, 256>(
        l0a[l0a_base], l0b[0], C_both[0], (k64 == 0), KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
    tl::ascend::copy_l1_to_l0b<bfloat16_t, KTile, 256, false>(
        l0b[KL0 * 256], B[KTile * 256 + ks * (KL0 * 16)], KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);
    tl::ascend::mma<bfloat16_t, float, M, 256>(
        l0a[l0a_base], l0b[KL0 * 256], C_both[M * 256], (k64 == 0), KL0, 256);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
  }
  if (k128_idx + 1 == K128Steps) {
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
  }
}

template <uint32_t VecM, uint32_t BN>
CATLASS_DEVICE void orinfer_i8_scale_rows(
    AscendC::LocalTensor<float> const &sa,
    AscendC::LocalTensor<float> const &sw,
    AscendC::LocalTensor<float> const &acc, bool, uint32_t) {
  static_assert((BN % 32) == 0);
  // Multiply each row by sa[r] using scalar Muls (zero Broadcast<2,1>!).
  for (uint32_t r = 0; r < VecM; ++r) {
    float s = sa.GetValue(r);
    AscendC::Muls(acc[r * BN], acc[r * BN], s, BN);
  }
  AscendC::PipeBarrier<PIPE_V>();
  // Multiply all rows by sw[0..BN) using src1RepStride=0 (zero Broadcast<2,0>!).
  constexpr uint32_t row_blks = BN / 8;
  constexpr uint32_t mask = ((BN % 64) == 0) ? 64 : 32;
  AscendC::BinaryRepeatParams rep(1, 1, 1, row_blks, row_blks, 0);
  for (uint32_t c = 0; c < BN; c += mask) {
    AscendC::Mul(acc[c], acc[c], sw[c], mask, VecM, rep);
  }
  AscendC::PipeBarrier<PIPE_V>();
}

// Compute the 4-path mHC post-mix into bf[0..4*W) with zero PIPE_ALL stalls.
// Layout: bf = [xb(4,W), y(1,W)], work = [x(4,W), l(1,W), a(1,W), tmp(1,W)],
//         params = [p(8), weights(8), c(16)].
template <uint32_t W>
CATLASS_DEVICE void orinfer_mhc_post_4path(
    AscendC::LocalTensor<bfloat16_t> const &bf,
    AscendC::LocalTensor<float> const &work,
    AscendC::LocalTensor<float> const &params, bool, uint32_t) {
  float pv[4];
  float cv[16];
  for (uint32_t i = 0; i < 4; ++i) pv[i] = params.GetValue(i);
  for (uint32_t i = 0; i < 16; ++i) cv[i] = params.GetValue(16 + i);
  auto l = work[4 * W];
  auto a = work[5 * W];
  auto tmp = work[6 * W];
  for (uint32_t path = 0; path < 4; ++path) {
    AscendC::Muls(a, work[0], cv[path], W);
    AscendC::Muls(tmp, work[W], cv[4 + path], W);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(a, a, tmp, W);
    AscendC::Muls(tmp, work[2 * W], cv[8 + path], W);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(a, a, tmp, W);
    AscendC::Muls(tmp, work[3 * W], cv[12 + path], W);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(a, a, tmp, W);
    AscendC::Muls(tmp, l, pv[path], W);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(a, tmp, a, W);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(bf[path * W], a, AscendC::RoundMode::CAST_RINT, W);
    AscendC::PipeBarrier<PIPE_V>();
  }
}

// Compute the 4-path mHC pre-collapse from work[0..4*W) -> bf[4*W..5*W) with zero PIPE_ALL stalls.
template <uint32_t W>
CATLASS_DEVICE void orinfer_mhc_pre_4path(
    AscendC::LocalTensor<bfloat16_t> const &bf,
    AscendC::LocalTensor<float> const &work,
    AscendC::LocalTensor<float> const &params, bool, uint32_t) {
  float w0 = params.GetValue(8);
  float w1 = params.GetValue(9);
  float w2 = params.GetValue(10);
  float w3 = params.GetValue(11);
  auto a = work[5 * W];
  AscendC::Muls(work[0], work[0], w0, W);
  AscendC::Muls(work[W], work[W], w1, W);
  AscendC::Muls(work[2 * W], work[2 * W], w2, W);
  AscendC::Muls(work[3 * W], work[3 * W], w3, W);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(a, work[0], work[W], W);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(a, a, work[2 * W], W);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(a, a, work[3 * W], W);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(bf[4 * W], a, AscendC::RoundMode::CAST_RINT, W);
}

// Hardware FIXPIPE L0C(int32) -> GM(float16) with exact power-of-two DEQF16 scalar,
// halving workspace GM write + Vector MTE2 read bandwidth with 10-bit FP16 mantissa (> BF16 7-bit).
template <uint32_t M, uint32_t N, uint32_t DeqBits, bool ReluEn = false>
CATLASS_DEVICE void orinfer_fixpipe_i32_to_f16(
    AscendC::GlobalTensor<int32_t> const &ws_i32,
    AscendC::LocalTensor<int32_t> const &src_l0c,
    AscendC::LocalTensor<int32_t> const &,
    uint32_t slot_idx, uint32_t m_valid) {
  AscendC::GlobalTensor<half> fix_dst_gm;
  fix_dst_gm.SetGlobalBuffer(
      reinterpret_cast<__gm__ half *>(const_cast<__gm__ int32_t *>(ws_i32.GetPhyAddr())) +
      static_cast<uint64_t>(slot_idx) * (M * N));
  AscendC::FixpipeParamsV220 params;
  params.nSize = N;
  params.mSize = m_valid;
  params.srcStride = M;
  params.dstStride = N;
  params.quantPre = QuantMode_t::DEQF16;
  params.deqScalar = static_cast<uint64_t>(DeqBits);
  params.reluEn = ReluEn;
  params.unitFlag = 0;
  AscendC::Fixpipe<half, int32_t, AscendC::CFG_ROW_MAJOR>(fix_dst_gm, src_l0c, params);
}

// Contiguous GM(float16 workspace slot) -> UB(float16) burst load paired with orinfer_fixpipe_i32_to_f16.
// Encodes ub_row_off in upper 16 bits of row_off (0 for ordinary callers) so callers can target ping-pong UB halves.
template <uint32_t TileM, uint32_t Rows, uint32_t N>
CATLASS_DEVICE void orinfer_load_ws_f16(
    AscendC::GlobalTensor<int32_t> const &ws_i32,
    AscendC::LocalTensor<half> const &dst_ub,
    AscendC::LocalTensor<half> const &,
    uint32_t slot_idx, uint32_t row_off) {
  uint32_t gm_row = row_off & 0xFFFFu;
  uint32_t ub_row = row_off >> 16;
  AscendC::GlobalTensor<half> ws_src_gm;
  ws_src_gm.SetGlobalBuffer(
      reinterpret_cast<__gm__ half *>(const_cast<__gm__ int32_t *>(ws_i32.GetPhyAddr())) +
      static_cast<uint64_t>(slot_idx) * (TileM * N) + static_cast<uint64_t>(gm_row) * N);
  AscendC::DataCopy(dst_ub[static_cast<uint64_t>(ub_row) * N], ws_src_gm, Rows * N);
}

} // namespace tl::ascend

#endif // ORINFER_CUBE_GEMM_H
