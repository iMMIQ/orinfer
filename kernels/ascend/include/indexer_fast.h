#ifndef ORINFER_INDEXER_FAST_H
#define ORINFER_INDEXER_FAST_H

namespace tl::ascend {

CATLASS_DEVICE void orinfer_mul_qs_64x128_vec(
    AscendC::LocalTensor<float> const &data,
    AscendC::LocalTensor<float> const &qs_exp,
    AscendC::LocalTensor<float> const &,
    uint32_t qs_offset, uint32_t) {
  // data: (64, 128) row stride = 16 blocks; qs_exp[qs_offset]: (64, 64) row stride = 8 blocks.
  // Multiply cols 0..63 and cols 64..127 of all 64 rows in TWO vector instructions (zero S-pipe loop!).
  AscendC::BinaryRepeatParams rep(1, 1, 1, 16, 16, 8);
  AscendC::Mul(data[0], data[0], qs_exp[qs_offset], 64, 64, rep);
  AscendC::Mul(data[64], data[64], qs_exp[qs_offset], 64, 64, rep);
  AscendC::PipeBarrier<PIPE_V>();
}

CATLASS_DEVICE void orinfer_topk512_from_i32tmp(
    AscendC::LocalTensor<float> const &pairs_pp,
    AscendC::LocalTensor<float> const &x_pp,
    AscendC::LocalTensor<int32_t> const &tmp_i32,
    uint32_t pbuf_valid,
    int32_t start) {
  uint32_t pbuf = pbuf_valid >> 16;
  uint32_t valid = pbuf_valid & 0xFFFFu;
  float start_f = static_cast<float>(start);
  auto dst = pairs_pp[pbuf * 1024];
  auto src = x_pp[pbuf * 4096];
  auto tmp = tmp_i32.ReinterpretCast<float>();
  auto bufA = tmp[0];
  auto bufB = tmp[8192];
  auto idx_u32 = bufB.ReinterpretCast<uint32_t>();

  if (valid <= 512) {
    AscendC::ArithProgression<float>(bufB, start_f, 1.0f, 512);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sort32(bufA, src, idx_u32, 16);
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {32, 32, 32, 32};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 4);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[64], bufA[128], bufA[192]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {128, 128, 128, 128};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 1);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[256], bufB[512], bufB[768]);
      AscendC::MrgSort<float>(dst, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    if (valid < 512) {
      AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
      AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
      for (uint32_t k = 0; k < 512; ++k) {
        if (!(dst.GetValue(2 * k) > -CUDART_INF_F)) {
          dst.SetValue(2 * k + 1, -1.0f);
        }
      }
      AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
      AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
    }
  } else if (valid <= 1024) {
    AscendC::ArithProgression<float>(bufB, start_f, 1.0f, 1024);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sort32(bufA, src, idx_u32, 32);
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {32, 32, 32, 32};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 8);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[64], bufA[128], bufA[192]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {128, 128, 128, 128};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 2);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[256], bufB[512], bufB[768]);
      AscendC::MrgSort<float>(bufA, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {512, 512, 0, 0};
      AscendC::MrgSort4Info info(lens, true, 0b0011, 1);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[1024], bufA[0], bufA[0]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(dst, bufB, 1024);
    AscendC::PipeBarrier<PIPE_V>();
  } else if (valid <= 2048) {
    AscendC::ArithProgression<float>(bufB, start_f, 1.0f, 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sort32(bufA, src, idx_u32, 64);
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {32, 32, 32, 32};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 16);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[64], bufA[128], bufA[192]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {128, 128, 128, 128};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 4);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[256], bufB[512], bufB[768]);
      AscendC::MrgSort<float>(bufA, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {512, 512, 512, 512};
      AscendC::MrgSort4Info info(lens, true, 0b1111, 1);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[1024], bufA[2048], bufA[3072]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(dst, bufB, 1024);
    AscendC::PipeBarrier<PIPE_V>();
  } else {
    AscendC::ArithProgression<float>(bufB, start_f, 1.0f, 4096);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sort32(bufA, src, idx_u32, 128);
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {32, 32, 32, 32};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 32);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[64], bufA[128], bufA[192]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {128, 128, 128, 128};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 8);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[256], bufB[512], bufB[768]);
      AscendC::MrgSort<float>(bufA, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {512, 512, 512, 512};
      AscendC::MrgSort4Info info(lens, true, 0b1111, 1);
      AscendC::MrgSortSrcList<float> list0(bufA[0], bufA[1024], bufA[2048], bufA[3072]);
      AscendC::MrgSort<float>(bufB[0], list0, info);
      AscendC::MrgSortSrcList<float> list1(bufA[4096], bufA[5120], bufA[6144], bufA[7168]);
      AscendC::MrgSort<float>(bufB[4096], list1, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {512, 512, 0, 0};
      AscendC::MrgSort4Info info(lens, true, 0b0011, 1);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[4096], bufB[0], bufB[0]);
      AscendC::MrgSort<float>(bufA, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(dst, bufA, 1024);
    AscendC::PipeBarrier<PIPE_V>();
  }
}

CATLASS_DEVICE void orinfer_topk512_from_i32tmp(
    AscendC::LocalTensor<float> const &pairs_pp,
    AscendC::LocalTensor<float> const &x_pp,
    AscendC::LocalTensor<half> const &tmp_f16,
    uint32_t pbuf_valid,
    int32_t start) {
  auto tmp_i32 = tmp_f16.ReinterpretCast<int32_t>();
  orinfer_topk512_from_i32tmp(pairs_pp, x_pp, tmp_i32, pbuf_valid, start);
}

// Strided half-N GM(float16 workspace slot) -> contiguous UB(float16) load for split-N AIVs.
template <uint32_t TileM, uint32_t Rows, uint32_t N>
CATLASS_DEVICE void orinfer_load_ws_f16_half(
    AscendC::GlobalTensor<int32_t> const &ws_i32,
    AscendC::LocalTensor<half> const &dst_ub,
    AscendC::LocalTensor<half> const &,
    uint32_t slot_idx,
    uint32_t col_half) {
  constexpr uint32_t half_n = N / 2;
  AscendC::GlobalTensor<half> ws_src_gm;
  ws_src_gm.SetGlobalBuffer(
      reinterpret_cast<__gm__ half *>(const_cast<__gm__ int32_t *>(ws_i32.GetPhyAddr())) +
      static_cast<uint64_t>(slot_idx) * (TileM * N) + static_cast<uint64_t>(col_half) * half_n);
  AscendC::DataCopyParams params(Rows, (half_n * 2) / 32, (half_n * 2) / 32, 0);
  AscendC::DataCopy(dst_ub, ws_src_gm, params);
}

// Fast UB-resident causal/invalid block masking for 64 candidate lanes (8 blocks of 8 keys).
// blk_base_and_tbuf: lower 16 bits = blk_base, upper 16 bits = tbuf (0 or 1, stride 64 floats).
CATLASS_DEVICE void orinfer_mask_cand64(
    AscendC::LocalTensor<float> const &row_total,
    AscendC::LocalTensor<int32_t> const &blk_ids,
    AscendC::LocalTensor<float> const &,
    uint32_t blk_base_and_tbuf,
    int32_t live) {
  uint32_t blk_base = blk_base_and_tbuf & 0xFFFFu;
  uint32_t dst_off = (blk_base_and_tbuf >> 16) * 64u;
  bool need = false;
  for (uint32_t p = 0; p < 8; ++p) {
    int32_t ks = blk_ids.GetValue(blk_base + p) * 8;
    if (ks < 0 || ks + 8 > live) {
      need = true;
      break;
    }
  }
  if (need) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
    for (uint32_t p = 0; p < 8; ++p) {
      int32_t ks = blk_ids.GetValue(blk_base + p) * 8;
      if (ks < 0 || ks + 8 > live) {
        for (uint32_t l = 0; l < 8; ++l) {
          if (ks < 0 || ks + static_cast<int32_t>(l) >= live) {
            row_total.SetValue(dst_off + p * 8 + l, -CUDART_INF_F);
          }
        }
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
  }
}

// Top-512 out of <=1024 candidate scores, normalizing any -inf entries' index to -1.0f.
// Masks any copy_gm_to_ub zero-padded tail elements in [valid, target) back to -inf.
template <typename TmpT>
CATLASS_DEVICE void orinfer_topk512_cand1024(
    AscendC::LocalTensor<float> const &pairs_dst,
    AscendC::LocalTensor<float> const &x_src,
    AscendC::LocalTensor<TmpT> const &tmp_any,
    uint32_t valid,
    int32_t start) {
  uint32_t target = (valid <= 512u) ? 512u : 1024u;
  if (valid < target) {
    uint32_t aligned = (valid + 7u) & ~7u;
    if (aligned > valid) {
      AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
      AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
      for (uint32_t k = valid; k < aligned && k < target; ++k) {
        x_src.SetValue(k, -CUDART_INF_F);
      }
      AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
      AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
    }
    if (aligned < target) {
      AscendC::Duplicate<float>(x_src[aligned], -CUDART_INF_F, target - aligned);
      AscendC::PipeBarrier<PIPE_V>();
    }
  }
  orinfer_topk512_from_i32tmp(pairs_dst, x_src, tmp_any, valid & 0xFFFFu, start);
  if (valid >= 512) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
    if (!(pairs_dst.GetValue(1022) > -CUDART_INF_F)) {
      for (uint32_t k = 0; k < 512; ++k) {
        if (!(pairs_dst.GetValue(2 * k) > -CUDART_INF_F)) {
          pairs_dst.SetValue(2 * k + 1, -1.0f);
        }
      }
      AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
      AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
    }
  }
}

// Weighted ReLU-dot sum over 32 heads x 64 lanes using scalar Muls + 5-step binary tree reduction.
// Assumes qs[0..31] is already visible to Scalar pipe (V_S synced when row changes).
CATLASS_DEVICE void orinfer_weighted_sum_32x64(
    AscendC::LocalTensor<float> const &dots,
    AscendC::LocalTensor<float> const &qs,
    AscendC::LocalTensor<float> const &total,
    uint32_t tbuf,
    uint32_t) {
  for (uint32_t r = 0; r < 32; ++r) {
    float s = qs.GetValue(r);
    AscendC::Muls(dots[r * 64], dots[r * 64], s, 64);
  }
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[16 * 64], 16 * 64);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[8 * 64], 8 * 64);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[4 * 64], 4 * 64);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[2 * 64], 2 * 64);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(total[tbuf * 64], dots[0], dots[64], 64);
  AscendC::PipeBarrier<PIPE_V>();
}

// Multiply 4 rows x 128 cols FP32 in src by 1x128 ks_tile and write into x_all[r*4096 + tile*128].
CATLASS_DEVICE void orinfer_mul_ks_4x128_to_xall(
    AscendC::LocalTensor<float> const &x_all,
    AscendC::LocalTensor<float> const &total,
    AscendC::LocalTensor<float> const &ks_tile,
    uint32_t tile_off,
    uint32_t) {
  for (uint32_t r = 0; r < 4; ++r) {
    AscendC::Mul(x_all[r * 4096 + tile_off], total[r * 128], ks_tile[0], 128);
  }
  AscendC::PipeBarrier<PIPE_V>();
}

// Single-row (32 heads x 128 cols) FP16 -> FP32 head-sum using compact qs_compact (128x16 half)
// for partial groups (my_rows < 4, row-major query layout).
CATLASS_DEVICE void orinfer_score_f16_reduce1_compact(
    AscendC::LocalTensor<half> const &raw_pp,
    AscendC::LocalTensor<half> const &qs_compact,
    AscendC::LocalTensor<float> const &acc_f32,
    uint32_t r_i,
    uint32_t) {
  AscendC::BinaryRepeatParams rep(1, 1, 0, 8, 8, 1);
  AscendC::Mul(raw_pp[0], raw_pp[0], qs_compact[r_i * 512], 128, 32, rep);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw_pp[0], raw_pp[0], raw_pp[2048], 2048);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw_pp[0], raw_pp[0], raw_pp[1024], 1024);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw_pp[0], raw_pp[0], raw_pp[512], 512);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(acc_f32[0], raw_pp[0], AscendC::RoundMode::CAST_NONE, 512);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(acc_f32[0], acc_f32[0], acc_f32[256], 256);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(acc_f32[0], acc_f32[0], acc_f32[128], 128);
  AscendC::PipeBarrier<PIPE_V>();
}

// TopK-512 reading directly from x_all[r_i * 4096] and writing pairs_pp[(r_i & 1) * 1024].
CATLASS_DEVICE void orinfer_topk512_from_xall(
    AscendC::LocalTensor<float> const &pairs_pp,
    AscendC::LocalTensor<float> const &x_all,
    AscendC::LocalTensor<half> const &tmp_f16,
    uint32_t ri_valid,
    int32_t start) {
  uint32_t r_i = ri_valid >> 16;
  uint32_t valid = ri_valid & 0xFFFFu;
  auto dst_slice = pairs_pp[(r_i & 1u) * 1024];
  auto src_slice = x_all[r_i * 4096];
  orinfer_topk512_from_i32tmp(dst_slice, src_slice, tmp_f16, valid, start);
}

// Exact threshold-pruned TopK-512 out of 4096 floats in x_all[r_i * 4096].
// tmp_f16 must have >= 32768 halfs (64 KiB = 16384 floats).
// Uses mean + 1.35 * MAD to GatherMask [512..1024] candidates in 1-2 tries (exact fallback to 4096 sort).
CATLASS_DEVICE void orinfer_topk512_pruned_xall(
    AscendC::LocalTensor<float> const &pairs_pp,
    AscendC::LocalTensor<float> const &x_all,
    AscendC::LocalTensor<half> const &tmp_f16,
    uint32_t ri_valid,
    int32_t start) {
  uint32_t r_i = ri_valid >> 16;
  uint32_t valid = ri_valid & 0xFFFFu;
  auto dst = pairs_pp[(r_i & 1u) * 1024];
  auto src = x_all[r_i * 4096];
  if (valid != 4096u) {
    orinfer_topk512_from_i32tmp(dst, src, tmp_f16, valid, start);
    return;
  }
  auto tmp = tmp_f16.ReinterpretCast<float>();
  // Layout during pruning (total 16384 floats = 64 KiB):
  //   tmp[0..4096)     : work / abs_diff / full_idx (4096 floats)
  //   tmp[4096..8192)  : vals_kept (up to 4096 floats)
  //   tmp[8192..12288) : idxs_kept (up to 4096 floats)
  //   tmp[12288..12416): mask_u8 (512 bytes = 128 floats)
  //   tmp[12416..16384): reduce scratch
  auto work = tmp[0];
  auto vals_kept = tmp[4096];
  auto idxs_kept = tmp[8192];
  auto mask_u8 = tmp[12288].ReinterpretCast<uint8_t>();
  auto mask_u32 = tmp[12288].ReinterpretCast<uint32_t>();
  auto red_buf = tmp[12416];

  // Compute mean and MAD = mean(|src - mean|)
  AscendC::ReduceSum<float>(red_buf[0], src, red_buf[64], 4096);
  AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
  float mean_v = red_buf.GetValue(0) * (1.0f / 4096.0f);
  AscendC::Adds(work, src, -mean_v, 4096);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Abs(work, work, 4096);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::ReduceSum<float>(red_buf[0], work, red_buf[64], 4096);
  AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
  float mad = red_buf.GetValue(0) * (1.0f / 4096.0f);

  uint64_t kept = 0;
  if (mad > 0.0f) {
    float thr = mean_v + 1.35f * mad;
    for (int attempt = 0; attempt < 2; ++attempt) {
      AscendC::CompareScalar(mask_u8, src, thr, AscendC::CMPMODE::GE, 4096);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::GatherMask(vals_kept, src, mask_u32, true, 4096, {1, 1, 8, 0}, kept);
      AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
      AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
      if (kept >= 512u && kept <= 1024u) {
        break;
      }
      if (attempt == 0) {
        if (kept < 512u) {
          thr = thr - 0.55f * mad;
        } else {
          thr = thr + 0.55f * mad;
        }
      }
    }
  }
  if (kept >= 512u && kept <= 1024u) {
    // Exact fast path: gather matching global float indices and run 1024-element TopK-512!
    uint64_t kept_idx = 0;
    AscendC::ArithProgression<float>(work, static_cast<float>(start), 1.0f, 4096);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::GatherMask(idxs_kept, work, mask_u32, true, 4096, {1, 1, 8, 0}, kept_idx);
    AscendC::PipeBarrier<PIPE_V>();
    uint32_t k_u32 = static_cast<uint32_t>(kept);
    if (k_u32 < 1024u) {
      uint32_t aligned = (k_u32 + 7u) & ~7u;
      if (aligned > k_u32) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
        for (uint32_t k = k_u32; k < aligned && k < 1024u; ++k) {
          vals_kept.SetValue(k, -CUDART_INF_F);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
      }
      if (aligned < 1024u) {
        AscendC::Duplicate<float>(vals_kept[aligned], -CUDART_INF_F, 1024u - aligned);
        AscendC::PipeBarrier<PIPE_V>();
      }
    }
    // Sort 1024 elements -> top 512 into dst!
    // Use tmp[0..2048) as bufA, tmp[10240..12288) as bufB (non-overlapping with vals_kept[4096..5120) & idxs_kept[8192..9216))!
    auto bufA = tmp[0];
    auto bufB = tmp[10240];
    auto idx_u32 = idxs_kept.ReinterpretCast<uint32_t>();
    AscendC::Sort32(bufA, vals_kept, idx_u32, 32);
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {32, 32, 32, 32};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 8);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[64], bufA[128], bufA[192]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {128, 128, 128, 128};
      AscendC::MrgSort4Info info(lens, false, 0b1111, 2);
      AscendC::MrgSortSrcList<float> list(bufB[0], bufB[256], bufB[512], bufB[768]);
      AscendC::MrgSort<float>(bufA, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
      uint16_t lens[4] = {512, 512, 0, 0};
      AscendC::MrgSort4Info info(lens, true, 0b0011, 1);
      AscendC::MrgSortSrcList<float> list(bufA[0], bufA[1024], bufA[0], bufA[0]);
      AscendC::MrgSort<float>(bufB, list, info);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::DataCopy(dst, bufB, 1024);
    AscendC::PipeBarrier<PIPE_V>();
    return;
  }
  orinfer_topk512_from_i32tmp(dst, src, tmp_f16, valid, start);
}

// Compact FP16 broadcast: 128 scalars -> (128, 16) half = ONLY 4 KiB (instead of 32 KiB!),
// enabling TWO full 32 KiB ping-pong raw buffers (raw0/raw1) for 100% MTE2/V overlap!
CATLASS_DEVICE void orinfer_bcast_qs_128x16_f16(
    AscendC::LocalTensor<half> const &qs_compact,
    AscendC::LocalTensor<half> const &qs_1d,
    AscendC::LocalTensor<half> const &,
    uint32_t,
    uint32_t) {
  AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
  for (uint32_t i = 0; i < 128; ++i) {
    half v = qs_1d.GetValue(i);
    AscendC::Duplicate(qs_compact[i * 16], v, 16);
  }
  AscendC::PipeBarrier<PIPE_V>();
}

// FP16 head-sum on raw_pp[buf * 16384] (128x128 half) using compact qs_compact (128x16 half)
// via BinaryRepeatParams(1, 1, 0, 8, 8, 1) — zero extra 32 KiB UB!
CATLASS_DEVICE void orinfer_score_f16_reduce4_pp(
    AscendC::LocalTensor<half> const &raw_pp,
    AscendC::LocalTensor<half> const &qs_compact,
    AscendC::LocalTensor<float> const &acc_f32,
    uint32_t pbuf,
    uint32_t) {
  auto raw = raw_pp[pbuf * 16384];
  // Each row of raw is 128 halfs = 8 blocks of 16 halfs; each row of qs_compact is 16 halfs = 1 block.
  // With mask=128 (8 blocks), blkStride=(1,1,0), repStride=(8,8,1):
  //   dst[r, 0..127] = raw[r, 0..127] * qs_compact[r, 0..15] (broadcast across all 8 blocks)!
  // 128 repeats in ONE single vector Mul instruction!
  AscendC::BinaryRepeatParams rep(1, 1, 0, 8, 8, 1);
  AscendC::Mul(raw[0], raw[0], qs_compact[0], 128, 128, rep);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw[0], raw[0], raw[8192], 8192);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw[0], raw[0], raw[4096], 4096);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(raw[0], raw[0], raw[2048], 2048);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(acc_f32[0], raw[0], AscendC::RoundMode::CAST_NONE, 2048);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(acc_f32[0], acc_f32[0], acc_f32[1024], 1024);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(acc_f32[0], acc_f32[0], acc_f32[512], 512);
  AscendC::PipeBarrier<PIPE_V>();
}

// Weighted ReLU-dot sum over 32 heads x 128 cols directly into x_dst[tile * 128], 100% bit-exact with 32x64!
CATLASS_DEVICE void orinfer_weighted_sum_32x128_to_x(
    AscendC::LocalTensor<float> const &dots,
    AscendC::LocalTensor<float> const &qs,
    AscendC::LocalTensor<float> const &x_dst,
    uint32_t tile_off,
    uint32_t) {
  for (uint32_t r = 0; r < 32; ++r) {
    float s = qs.GetValue(r);
    AscendC::Muls(dots[r * 128], dots[r * 128], s, 128);
  }
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[16 * 128], 16 * 128);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[8 * 128], 8 * 128);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[4 * 128], 4 * 128);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(dots[0], dots[0], dots[2 * 128], 2 * 128);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(x_dst[tile_off], dots[0], dots[128], 128);
  AscendC::PipeBarrier<PIPE_V>();
}

// Fast UB-resident causal/invalid block masking for 128 candidate lanes (16 blocks of 8 keys) in x_dst[tile * 128].
CATLASS_DEVICE void orinfer_mask_cand128(
    AscendC::LocalTensor<float> const &x_dst,
    AscendC::LocalTensor<int32_t> const &blk_ids,
    AscendC::LocalTensor<float> const &,
    uint32_t blk_base_and_tile,
    int32_t live) {
  uint32_t blk_base = blk_base_and_tile & 0xFFFFu;
  uint32_t dst_off = (blk_base_and_tile >> 16) * 128u;
  bool need = false;
  for (uint32_t p = 0; p < 16; ++p) {
    int32_t ks = blk_ids.GetValue(blk_base + p) * 8;
    if (ks < 0 || ks + 8 > live) {
      need = true;
      break;
    }
  }
  if (need) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
    for (uint32_t p = 0; p < 16; ++p) {
      int32_t ks = blk_ids.GetValue(blk_base + p) * 8;
      if (ks < 0 || ks + 8 > live) {
        for (uint32_t l = 0; l < 8; ++l) {
          if (ks < 0 || ks + static_cast<int32_t>(l) >= live) {
            x_dst.SetValue(dst_off + p * 8 + l, -CUDART_INF_F);
          }
        }
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
  }
}

} // namespace tl::ascend

#endif // ORINFER_INDEXER_FAST_H
