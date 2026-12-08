// Copyright 2026 The xLLM Authors. All Rights Reserved.
#pragma once
#include <cstdint>

struct MegaMoeA3PrefillTilingData {
  uint32_t rows;
  float clamp;
  uint64_t minimumWinIn;
  uint64_t expandedRowIdx;
  uint64_t cumsum;
  uint64_t fusedMeta;
  uint64_t scale1;
  uint64_t scale2;
  uint64_t c1;
  uint64_t c2;
  uint64_t a1;
  uint64_t a2;
};
