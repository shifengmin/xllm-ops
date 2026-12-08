// Copyright 2026 The xLLM Authors. All Rights Reserved.
#pragma once
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_elemwise_muls.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "moe_permute_prologue/moe_permute_prologue.hpp"
#include "prefill_layout.h"
#include "unpermute/mc2_mega_moe_moe_token_unpermute.h"
#include "utils/block_epilogue_pertoken_row.hpp"
#include "utils/block_epilogue_pertoken_swiglu.hpp"
#include "utils/block_mmad_preload_async_fixpipe_quant.hpp"
#include "utils/const_args.hpp"
#include "utils/copy_gm_to_l1_custom.hpp"
#include "utils/dispatch_policy_custom.hpp"
#include "utils/get_tensor_addr.hpp"
#include "utils/hccl_shmem.hpp"
#include "utils/select_helper.hpp"

namespace MegaMoeA3PrefillDevice {
using namespace AscendC;
using namespace Catlass;
using namespace MegaMoeA3PrefillLayout;

class Kernel {
  using ArchTag = Arch::AtlasA2;
  using ElementABefore = int8_t;
  using ElementB = int8_t;
  using ElementC = float16_t;
  using ElementD2 = bfloat16_t;
  using ElementScale = uint64_t;
  using LayoutA = layout::RowMajor;
  using LayoutB = layout::zN;
  using LayoutC = layout::RowMajor;
  using L1TileShape = GemmShape<128, 256, 512>;
  using L0TileShape = GemmShape<128, 256, 128>;
  using BlockScheduler = Gemm::Block::GemmIdentityBlockSwizzle<9, 1>;
  using Policy =
      Gemm::MmadAtlasA3PreloadAsyncFixpipeQuant<1, 2, 2, 2, 1, false, true>;
  using A = Gemm::GemmType<int8_t, LayoutA>;
  using B = Gemm::GemmType<int8_t, LayoutB>;
  using C = Gemm::GemmType<float16_t, LayoutC>;
  using D = Gemm::GemmType<bfloat16_t, LayoutC>;
  using S = Gemm::GemmType<uint64_t, layout::VectorLayout>;
  using T = Gemm::GemmType<float, layout::VectorLayout>;
  using Mul = Epilogue::Tile::
      TileElemWiseMuls<ArchTag, Gemm::GemmType<float, LayoutC>, 0>;
  using BlockMmad =
      Gemm::Block::BlockMmad<Policy, L1TileShape, L0TileShape, A, B, C>;
  using BlockEpilogue1 = Epilogue::Block::BlockEpilogue<
      Epilogue::EpilogueAtlasA2PerTokenDequantSwigluQuant<2>,
      C,
      T,
      A,
      Mul,
      Epilogue::Tile::TileCopy<ArchTag, C, S, T, A>>;
  using BlockEpilogue2 = Epilogue::Block::BlockEpilogue<
      Epilogue::EpilogueAtlasA2PerTokenDequant<2>,
      C,
      T,
      D,
      Epilogue::Tile::TileCopy<ArchTag, C, S, T, D>>;
  static constexpr int64_t MAX_FUSED_CHUNKS = kMaxSlots;
  static constexpr int32_t UB_MOVE_NUM = 16 * 1024;
  static constexpr uint32_t Hidden = kHidden;
  static constexpr uint32_t Ffn = kFfn;

  struct Params {
    GemmCoord problemShape;
    GM_ADDR ptrA;
    GM_ADDR expertIdx;
    GM_ADDR probs;
    GM_ADDR ptrB1;
    GM_ADDR ptrB2;
    GM_ADDR ptrScale1;
    GM_ADDR ptrScale2;
    GM_ADDR ptrXActiveMask;
    __gm__ bfloat16_t* ptrOutput;
    GM_ADDR ptrExpertTokenNums;
    LayoutA layoutA, layoutA2;
    LayoutB layoutB1, layoutB2;
    LayoutA layoutD1;
    layout::VectorLayout layoutScale1{Hidden}, layoutScale2{Hidden};
    float swigluLimit;
    static constexpr uint32_t EP = kEp, expertPerRank = kExperts, topK = kTopK;
    static constexpr uint32_t activationCode = 0, gmmOutPreRowStride = Hidden;
    static constexpr float activationParams1 = 1.702f, activationParams2 = 1.0f;
  };

  struct WorkspaceInfo {
    GM_ADDR ptrPermuteCounts;
    GM_ADDR expandedRowIdx;
    GM_ADDR ptrcumsumMM;
    GM_ADDR ptrFusedMeta;
  } workspaceInfo;
  struct PeermemInfo {
    int64_t offsetA = kWindowPrefix;
    int64_t offsetPeerTokenPerExpert;
  } peermemInfo;

  Arch::Resource<ArchTag> resource;
  HcclShmem shmem;
  uint32_t coreIdx, coreNum;
  int32_t paddedExpertNumAligned = kCountStride;
  uint32_t routeCacheNum, expertPerRankAligned;
  LocalTensor<int32_t> ubTokenPerExpertCache, ubPreSumBeforeRankCache;
  GlobalTensor<int8_t> gmA, gmPermutedToken;
  GlobalTensor<float16_t> gmC, gmC2;
  GlobalTensor<float> gmPerTokenScale1, gmPerTokenScale2;
  GlobalTensor<int32_t> tokenPerExpert, cumsumMM;

  CATLASS_DEVICE int32_t RuntimeRank(Params const&) const {
    return shmem.Rank();
  }

#include "u8_schedule.inc"

 public:
  CATLASS_DEVICE void Run(const MegaMoeA3PrefillTilingData& d,
                          GM_ADDR context,
                          GM_ADDR x,
                          GM_ADDR ids,
                          GM_ADDR probs,
                          GM_ADDR w1,
                          GM_ADDR w2,
                          GM_ADDR s1,
                          GM_ADDR s2,
                          GM_ADDR mask,
                          GM_ADDR y,
                          GM_ADDR counts,
                          GM_ADDR workspace) {
    shmem.Init(reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(context));
    ASSERT(shmem.SegmentSize() >= d.minimumWinIn);
    peermemInfo.offsetPeerTokenPerExpert =
        shmem.SegmentSize() - kSyncTail - kCountTail;
    workspaceInfo = {workspace,
                     workspace + d.expandedRowIdx,
                     workspace + d.cumsum,
                     workspace + d.fusedMeta};
    Params params{GemmCoord{d.rows, Hidden, Hidden},
                  x,
                  ids,
                  probs,
                  w1,
                  w2,
                  s1,
                  s2,
                  mask,
                  reinterpret_cast<__gm__ bfloat16_t*>(y),
                  counts,
                  {d.rows, Hidden, Hidden},
                  {d.rows, Ffn},
                  LayoutBInitializer<LayoutB, int8_t>::create(Hidden, Hidden),
                  LayoutBInitializer<LayoutB, int8_t>::create(Ffn, Hidden),
                  {kBankRows, Ffn},
                  {Hidden},
                  {Hidden},
                  d.clamp};
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(workspace + d.a1));
    gmPermutedToken.SetGlobalBuffer(
        reinterpret_cast<__gm__ int8_t*>(workspace + d.a2));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(workspace + d.c1));
    gmC2.SetGlobalBuffer(reinterpret_cast<__gm__ float16_t*>(workspace + d.c2));
    gmPerTokenScale1.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + d.scale1));
    gmPerTokenScale2.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + d.scale2));
    tokenPerExpert.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
        shmem() + peermemInfo.offsetPeerTokenPerExpert));
    if ASCEND_IS_AIC {
      coreIdx = GetBlockIdx();
      coreNum = GetBlockNum();
      UnifiedAic(params);
    }
    if ASCEND_IS_AIV {
      coreIdx = get_block_idx() + get_subblockid() * get_block_num();
      coreNum = get_block_num() * get_subblockdim();
      InitRouteCache(params);
      UnifiedAiv(params);
    }
  }
};
}  // namespace MegaMoeA3PrefillDevice
