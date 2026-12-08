// Copyright 2026 The xLLM Authors. All Rights Reserved.
#pragma once
#include "mega_moe_a3_prefill_tiling_data.h"

namespace MegaMoeA3PrefillLayout {
constexpr uint32_t kHidden = 4096;
constexpr uint32_t kFfn = 2048;
constexpr uint32_t kEp = 16;
constexpr uint32_t kExperts = 18;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kSlot = 1024;
constexpr uint32_t kMaxSlots = 4;
constexpr uint32_t kMaxRows = kSlot * kMaxSlots;
constexpr uint32_t kGroupRows = 2048;
constexpr uint32_t kBanks = 4;
constexpr uint32_t kBankRows = kBanks * kGroupRows;
constexpr uint32_t kCountStride = 384;  // Align up EP * EPR + 1 to 128.
constexpr uint32_t kPeerRowTrailer = 32;
constexpr uint64_t kWindowPrefix = 10ULL * 1024 * 1024;
constexpr uint64_t kSyncTail = 512 * 1024;
// Reserve the same tail as CANN MegaMoe (128 experts/rank, plus alignment).
constexpr uint64_t kCountTail = kEp * 2176 * sizeof(int32_t);
constexpr uint64_t kSlotA = kSlot * kTopK * (kHidden + 512);
constexpr uint64_t kSlotD = kSlot * kTopK * kHidden * 2;

constexpr uint64_t SlotCount(uint32_t rows) {
  return (rows + kSlot - 1) / kSlot;
}

constexpr uint64_t MinWindowBytes(uint32_t rows) {
  return kWindowPrefix + SlotCount(rows) * (kSlotA + kSlotD) + kCountTail +
         kSyncTail;
}

constexpr uint64_t InitWorkspace(MegaMoeA3PrefillTilingData& data,
                                 uint32_t rows,
                                 float clamp) {
  // Keep U8's offsets: prologue counts, route indices, prefixes and compact
  // metadata, followed by four independent banks of each working tensor.
  const auto slots = SlotCount(rows);
  data.rows = rows;
  data.clamp = clamp;
  data.minimumWinIn = MinWindowBytes(rows);
  data.expandedRowIdx = 128 * kEp * kExperts * sizeof(int32_t);
  data.cumsum = data.expandedRowIdx + slots * kSlot * kTopK * sizeof(int32_t);
  data.fusedMeta =
      data.cumsum + (slots + 1) * kEp * kEp * kExperts * sizeof(int32_t);
  data.scale1 = data.fusedMeta + slots * 2 * kEp * kExperts * sizeof(int32_t);
  data.scale2 = data.scale1 + kBankRows * sizeof(float);
  data.c1 = data.scale2 + kBankRows * sizeof(float);
  data.c2 = data.c1 + kBankRows * kHidden * 2;
  data.a1 = data.c2 + kBankRows * kHidden * 2;
  data.a2 = data.a1 + kBankRows * kHidden;
  return data.a2 + kBankRows * kFfn;
}
}  // namespace MegaMoeA3PrefillLayout
