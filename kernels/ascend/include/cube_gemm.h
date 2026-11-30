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

} // namespace tl::ascend

#endif // ORINFER_CUBE_GEMM_H
