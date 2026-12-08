// Copyright 2026 The xLLM Authors. All Rights Reserved.
#include "../op_kernel/prefill_layout.h"

#include <initializer_list>

using namespace MegaMoeA3PrefillLayout;

static_assert(SlotCount(1) == 1 && SlotCount(1024) == 1 &&
              SlotCount(1025) == 2);
static_assert(SlotCount(3072) == 3 && SlotCount(3073) == 4 &&
              SlotCount(4096) == 4);
static_assert(MinWindowBytes(4096) == 430579712);
static_assert(MinWindowBytes(4096) <= (512ULL << 20));

constexpr bool CheckWorkspace() {
  for (uint32_t rows : {1u, 1024u, 1025u, 3073u, 4096u}) {
    MegaMoeA3PrefillTilingData data{};
    const auto end = InitWorkspace(data, rows, 10.0f);
    if (data.minimumWinIn != MinWindowBytes(rows) || data.rows != rows ||
        data.clamp != 10.0f) {
      return false;
    }
    const auto slots = SlotCount(rows);
    if (data.expandedRowIdx != 128 * 288 * 4 ||
        data.cumsum - data.expandedRowIdx != slots * 8192 * 4 ||
        data.fusedMeta - data.cumsum != (slots + 1) * 16 * 288 * 4 ||
        data.scale1 - data.fusedMeta != slots * 2 * 288 * 4) {
      return false;
    }
    if (data.scale2 - data.scale1 != 8192 * 4 ||
        data.c1 - data.scale2 != 8192 * 4 ||
        data.c2 - data.c1 != 8192 * 4096 * 2 ||
        data.a1 - data.c2 != 8192 * 4096 * 2 ||
        data.a2 - data.a1 != 8192 * 4096 || end - data.a2 != 8192 * 2048) {
      return false;
    }
  }
  return true;
}
static_assert(CheckWorkspace());

int main() {}
