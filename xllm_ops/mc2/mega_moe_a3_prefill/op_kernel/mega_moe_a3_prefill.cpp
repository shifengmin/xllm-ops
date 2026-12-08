// Copyright 2026 The xLLM Authors. All Rights Reserved.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "mega_moe_a3_prefill_kernel.hpp"
#include "mega_moe_a3_prefill_tiling_data.h"

extern "C" __global__ __aicore__ void mega_moe_a3_prefill(
    GM_ADDR context,
    GM_ADDR x,
    GM_ADDR topkIds,
    GM_ADDR topkWeights,
    GM_ADDR weight1,
    GM_ADDR weight2,
    GM_ADDR weightScales1,
    GM_ADDR weightScales2,
    GM_ADDR xActiveMask,
    GM_ADDR y,
    GM_ADDR expertTokenNums,
    GM_ADDR workspace,
    GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(MegaMoeA3PrefillTilingData);
  GET_TILING_DATA_WITH_STRUCT(MegaMoeA3PrefillTilingData, data, tiling);
  MegaMoeA3PrefillDevice::Kernel kernel;
  kernel.Run(data,
             context,
             x,
             topkIds,
             topkWeights,
             weight1,
             weight2,
             weightScales1,
             weightScales2,
             xActiveMask,
             y,
             expertTokenNums,
             workspace);
}
