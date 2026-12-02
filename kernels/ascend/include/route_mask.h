namespace tl::ascend {
template <uint32_t Width, uint32_t Selected>
__aicore__ inline void orinfer_compact_routes(
    AscendC::LocalTensor<int32_t> destination,
    AscendC::LocalTensor<int32_t> positions,
    AscendC::LocalTensor<uint8_t> masks, bool, uint32_t live) {
  static_assert(Width == 256 && Selected >= 1 && Selected <= 8);
  constexpr uint16_t lane_mask = (1u << Selected) - 1;
  auto selected = masks[Width / 8].ReinterpretCast<uint16_t>();
  auto experts = masks.ReinterpretCast<uint16_t>();
  AscendC::Duplicate(selected, static_cast<uint16_t>(lane_mask * 257), Width / 16);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(experts, experts, selected, Width / 16);
  AscendC::PipeBarrier<PIPE_V>();
  uint64_t count = 0;
  AscendC::GatherMask(destination, positions, masks.ReinterpretCast<uint32_t>(),
                      true, live, {1, 1, 8, 0}, count);
  AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
  destination.SetValue(Width, static_cast<int32_t>(count));
}

template <uint32_t Width>
__aicore__ inline void orinfer_compact_routes_fast(
    AscendC::LocalTensor<int32_t> destination,
    AscendC::LocalTensor<int32_t> positions,
    AscendC::LocalTensor<uint8_t> masks, bool, uint32_t live) {
  static_assert(Width == 256);
  auto selected = masks[Width / 8].ReinterpretCast<uint16_t>();
  auto experts = masks.ReinterpretCast<uint16_t>();
  AscendC::And(experts, experts, selected, Width / 16);
  AscendC::PipeBarrier<PIPE_V>();
  uint64_t count = 0;
  AscendC::GatherMask(destination, positions, masks.ReinterpretCast<uint32_t>(),
                      true, live, {1, 1, 8, 0}, count);
  AscendC::SetFlag<AscendC::HardEvent::V_S>(5);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(5);
  destination.SetValue(Width, static_cast<int32_t>(count));
}

template <uint32_t Experts, uint32_t Selected, uint32_t Chunk>
__aicore__ inline void orinfer_restore_chunk(
    AscendC::LocalTensor<int32_t> ids,
    AscendC::LocalTensor<int32_t> starts,
    AscendC::LocalTensor<int32_t> res_cur,
    bool, uint32_t) {
  constexpr int32_t CUR_OFF = static_cast<int32_t>(Chunk * 8);
  int32_t chunks = res_cur.GetValue(CUR_OFF + Experts + 0);
  int32_t part = res_cur.GetValue(CUR_OFF + Experts + 1);
  int32_t available = res_cur.GetValue(CUR_OFF + Experts + 2);
  int32_t base = res_cur.GetValue(CUR_OFF + Experts + 3);
  for (int32_t e = 0; e < static_cast<int32_t>(Experts); ++e) {
    res_cur.SetValue(CUR_OFF + e, starts.GetValue(e * chunks + part));
  }
  for (int32_t r = 0; r < available; ++r) {
    int32_t rbase = r * 8;
    for (int32_t l = 0; l < static_cast<int32_t>(Selected); ++l) {
      int32_t e = ids.GetValue(rbase + l) - base;
      if (e >= 0 && e < static_cast<int32_t>(Experts)) {
        int32_t pos = res_cur.GetValue(CUR_OFF + e);
        res_cur.SetValue(rbase + l, pos);
        res_cur.SetValue(CUR_OFF + e, pos + 1);
      }
    }
  }
}

template <uint32_t Experts, uint32_t Selected, uint32_t Chunk>
__aicore__ inline void orinfer_local_chunk_scalar(
    AscendC::LocalTensor<int32_t> ids,
    AscendC::LocalTensor<int32_t> out_pos,
    AscendC::LocalTensor<int32_t> out_meta,
    uint32_t part, uint32_t avail_and_base) {
  int32_t available = static_cast<int32_t>(avail_and_base & 0xFFFFu);
  int32_t base = static_cast<int32_t>(avail_and_base >> 16);
  int32_t cnt[Experts];
  int32_t cur[Experts];
  for (uint32_t e = 0; e < Experts; ++e) {
    cnt[e] = 0;
  }
  for (int32_t r = 0; r < available; ++r) {
    int32_t rbase = r * 8;
    for (int32_t l = 0; l < static_cast<int32_t>(Selected); ++l) {
      int32_t e = ids.GetValue(rbase + l) - base;
      if (e >= 0 && e < static_cast<int32_t>(Experts)) {
        cnt[e] += 1;
      }
    }
  }
  int32_t off = 0;
  for (uint32_t e = 0; e < Experts; ++e) {
    out_meta.SetValue(static_cast<int32_t>(e), cnt[e]);
    out_meta.SetValue(static_cast<int32_t>(Experts + e), off);
    cur[e] = off;
    if (cnt[e] > 0) {
      off += (cnt[e] + 7) & ~7;
    }
  }
  int32_t pbase = static_cast<int32_t>(part) * static_cast<int32_t>(Chunk * 8);
  for (int32_t r = 0; r < available; ++r) {
    int32_t rbase = r * 8;
    for (int32_t l = 0; l < static_cast<int32_t>(Selected); ++l) {
      int32_t e = ids.GetValue(rbase + l) - base;
      if (e >= 0 && e < static_cast<int32_t>(Experts)) {
        int32_t pos = cur[e];
        cur[e] = pos + 1;
        out_pos.SetValue(pos, pbase + rbase + l);
      }
    }
  }
}

template <uint32_t Experts, uint32_t PerAivE>
__aicore__ inline void orinfer_prefix_par16(
    AscendC::LocalTensor<int32_t> all_counts,
    AscendC::LocalTensor<int32_t> out_offsets,
    AscendC::LocalTensor<int64_t> out_groups,
    uint32_t aiv_and_chunks, uint32_t pad_total) {
  int32_t aiv = static_cast<int32_t>(aiv_and_chunks >> 16);
  int32_t chunks = static_cast<int32_t>(aiv_and_chunks & 0xFFFFu);
  int32_t e0 = aiv * static_cast<int32_t>(PerAivE);
  int32_t base = 0;
  if (aiv == 0) {
    int32_t tot = 0;
    for (int32_t e = 0; e < static_cast<int32_t>(Experts); ++e) {
      int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      int32_t eb = e * chunks;
      int32_t c = 0;
      for (; c + 4 <= chunks; c += 4) {
        s0 += all_counts.GetValue(eb + c);
        s1 += all_counts.GetValue(eb + c + 1);
        s2 += all_counts.GetValue(eb + c + 2);
        s3 += all_counts.GetValue(eb + c + 3);
      }
      int32_t es = (s0 + s1) + (s2 + s3);
      for (; c < chunks; ++c) {
        es += all_counts.GetValue(eb + c);
      }
      out_groups.SetValue(e, static_cast<int64_t>(es));
      tot += es;
    }
    if (pad_total > 0) {
      int64_t last = out_groups.GetValue(static_cast<int32_t>(Experts - 1));
      out_groups.SetValue(static_cast<int32_t>(Experts - 1), last + static_cast<int64_t>(pad_total) - static_cast<int64_t>(tot));
    }
    out_groups.SetValue(static_cast<int32_t>(Experts), static_cast<int64_t>(tot));
  } else {
    int32_t n_pre = e0 * chunks;
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int32_t i = 0;
    for (; i + 4 <= n_pre; i += 4) {
      s0 += all_counts.GetValue(i);
      s1 += all_counts.GetValue(i + 1);
      s2 += all_counts.GetValue(i + 2);
      s3 += all_counts.GetValue(i + 3);
    }
    base = (s0 + s1) + (s2 + s3);
    for (; i < n_pre; ++i) {
      base += all_counts.GetValue(i);
    }
  }
  int32_t loc_n = static_cast<int32_t>(PerAivE) * chunks;
  int32_t src_base = e0 * chunks;
  int32_t acc = base;
  for (int32_t i = 0; i < loc_n; ++i) {
    out_offsets.SetValue(i, acc);
    acc += all_counts.GetValue(src_base + i);
  }
}
}
