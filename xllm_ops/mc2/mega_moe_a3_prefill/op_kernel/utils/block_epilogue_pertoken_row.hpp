/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_pertoken_row.hpp
 * \brief
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_ROW_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_ROW_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"

namespace Catlass::Epilogue::Block {

template <uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileCopy_>
class BlockEpilogue<EpilogueAtlasA2PerTokenDequant<UB_STAGES_>, CType_, Gemm::GemmType<float, LayoutPerTokenScale_>,
                    DType_, TileCopy_> {
public:
    using DispatchPolicy = EpilogueAtlasA2PerTokenDequant<UB_STAGES_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;

    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    // 批量加载 per-token scale 到 UB，避免逐个标量读 GM（读旧值 + 性能差）
    static constexpr uint32_t SCALE_INPUT_COUNT = 256;
    static constexpr uint32_t SCALE_INPUT_BYTES = SCALE_INPUT_COUNT * sizeof(float);
    static constexpr uint32_t BATCH_ROWS = 2;

    static_assert((std::is_same_v<ElementC, half> || std::is_same_v<ElementC, bfloat16_t>) &&
                      (std::is_same_v<ElementD, half> || std::is_same_v<ElementD, bfloat16_t>),
                  "The element type template parameters of BlockEpilogue are wrong");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor> &&
                      std::is_same_v<LayoutPerTokenScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutD, layout::RowMajor>,
                  "The layout template parameters of BlockEpilogue are wrong");

    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;

    struct Params {
        __gm__ int32_t* ptrTokenPerExpert{nullptr};
        int32_t EP;
        int32_t expertPerRank;
        int32_t n2;

        CATLASS_DEVICE
        Params() {};

        CATLASS_DEVICE
        Params(int32_t EP_, int32_t expertPerRank_, __gm__ int32_t* ptrTokenPerExpert_, int32_t n2_)
            : ptrTokenPerExpert(ptrTokenPerExpert_),
              EP(EP_),
              expertPerRank(expertPerRank_),
              n2(n2_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const& resource, Params const& params = Params{})
        : params(params)
    {
        size_t ubOffset = 0;
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventMTE3V = 0;
        int32_t eventVMTE3 = 0;
        int32_t blockN = params.n2;
        const uint32_t maxRowsPerStage = RowsPerStage(blockN);
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += maxRowsPerStage * blockN * sizeof(ElementC);
            ubDList[i] = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
            ubOffset += maxRowsPerStage * blockN * sizeof(ElementD);

            eventUbCVMTE2List[i] = eventVMTE2++;
            eventUbCMTE2VList[i] = eventMTE2V++;
            eventUbDMTE3VList[i] = eventMTE3V++;
            eventUbDVMTE3List[i] = eventVMTE3++;
            ubCFp32List[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += maxRowsPerStage * blockN * sizeof(float);
        }
        ubPerTokenScaleInput = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += SCALE_INPUT_BYTES;
        // UB 容量说明：本缓冲自 UB 低地址向上分配，其顶部与 kernel 侧路由缓存（自顶向下分配）共享剩余空间，
        // 具体可用容量由 kernel 侧分配点保证，两段方向相反、不会重叠。
    }
    CATLASS_DEVICE
    void SetFlag()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }

    CATLASS_DEVICE
    void Finalize()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[i]);
        }
    }
    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void UpdateParams(Params const& params_)
    {
        params = params_;
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const& gmC, MatrixCoord const& shapeC,
                    AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale,
                    AscendC::GlobalTensor<ElementD> const& gmD)
    {
        uint32_t blockM = shapeC.row();
        uint32_t blockN = shapeC.column();
        const uint32_t batchCap = RowsPerStage(blockN);
        const uint32_t scaleBatchCount = SCALE_INPUT_COUNT;
        uint32_t loadedScaleBase = 0xFFFFFFFFU;

        for (uint32_t rowBase = 0; rowBase < blockM; rowBase += batchCap) {
            const uint32_t curRows = (rowBase + batchCap <= blockM) ? batchCap : (blockM - rowBase);
            const uint32_t totalElems = curRows * blockN;

            const uint32_t scaleBatchBase = (rowBase / scaleBatchCount) * scaleBatchCount;
            if (scaleBatchBase != loadedScaleBase) {
                loadedScaleBase = scaleBatchBase;
                uint32_t remain = blockM - scaleBatchBase;
                constexpr uint32_t ELE_PER_BLK = BYTE_PER_BLK / sizeof(ElementPerTokenScale);
                uint32_t copyCount = remain >= scaleBatchCount ? scaleBatchCount :
                                                                 (remain + ELE_PER_BLK - 1) / ELE_PER_BLK * ELE_PER_BLK;
                AscendC::DataCopy(ubPerTokenScaleInput, gmPerTokenScale[scaleBatchBase], copyCount);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            }

            float rowScales[BATCH_ROWS];
            for (uint32_t r = 0; r < curRows; ++r) {
                rowScales[r] = ubPerTokenScaleInput.GetValue((rowBase - scaleBatchBase) + r);
            }

            auto gmTileC = gmC[rowBase * blockN];
            auto gmTileD = gmD[rowBase * blockN];
            auto& ubC = ubCList[ubListId];
            auto& ubCFp32 = ubCFp32List[ubListId];
            auto& ubD = ubDList[ubListId];
            LayoutC layoutUbC{curRows, blockN};
            LayoutD layoutUbD{curRows, blockN};

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);
            copyGmToUbC(ubC, gmTileC, layoutUbC, layoutUbC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[ubListId]);
            AscendC::Cast(ubCFp32, ubC, AscendC::RoundMode::CAST_NONE, totalElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[ubListId]);

            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < curRows; ++r) {
                AscendC::Muls(ubCFp32[r * blockN], ubCFp32[r * blockN], rowScales[r], blockN);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);
            AscendC::Cast(ubD, ubCFp32, AscendC::RoundMode::CAST_RINT, totalElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
            copyUbToGmD(gmTileD, ubD, layoutUbD, layoutUbD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventUbDMTE3VList[ubListId]);

            ubListId = (ubListId + 1 < UB_STAGES) ? (ubListId + 1) : 0;
        }
    }

private:
    CATLASS_DEVICE uint32_t RowsPerStage(uint32_t hidden) const
    {
        return hidden <= 4096U ? BATCH_ROWS : 1U;
    }

    Params params;

    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<ElementD> ubDList[UB_STAGES];

    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbDMTE3VList[UB_STAGES];
    int32_t eventUbDVMTE3List[UB_STAGES];

    uint32_t ubListId{0};

    AscendC::LocalTensor<float> ubCFp32List[UB_STAGES];
    AscendC::LocalTensor<float> ubMulList[UB_STAGES];
    AscendC::LocalTensor<float> ubPerTokenScaleInput;

    CopyGmToUbC copyGmToUbC;
    CopyUbToGmD copyUbToGmD;
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_EPILOGUE_PER_TOKEN_ROW_HPP
