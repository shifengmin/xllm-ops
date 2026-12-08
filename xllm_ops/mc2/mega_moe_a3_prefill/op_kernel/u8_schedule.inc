/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

    CATLASS_DEVICE void InitRouteCache(Params const& params)
    {
        // UB 顶部保留 rankMask、preSumBeforeRank 和 tokenPerExpert 缓存。
        routeCacheNum = params.EP * params.expertPerRank;
        expertPerRankAligned = AlignUp(params.expertPerRank, 8);
        uint32_t tpeCacheBytes = AlignUp(params.EP * expertPerRankAligned * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t routeCacheBytes = AlignUp(routeCacheNum * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t rankMaskReserved = AlignUp(params.EP * sizeof(int32_t), BYTE_PER_BLK);
        uint32_t routeCacheUbOffset = ArchTag::UB_SIZE - rankMaskReserved - tpeCacheBytes - routeCacheBytes;
        ubTokenPerExpertCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset);
        ubPreSumBeforeRankCache = resource.ubBuf.template GetBufferByByte<int32_t>(routeCacheUbOffset + tpeCacheBytes);
    }
    template <typename T>
    CATLASS_DEVICE void CopyGMToGMPerToken(AscendC::GlobalTensor<T> dst, AscendC::GlobalTensor<float> dstScale,
                                           AscendC::GlobalTensor<T> src, int32_t rows, int32_t hiddenSize,
                                           int32_t ubMoveNum, int32_t& pingpongId, uint32_t scaleTrailer = ALIGN_512)
    {
        constexpr int32_t BufferNum = 2;
        AscendC::LocalTensor<T> tmpBuffer1 = resource.ubBuf.template GetBufferByByte<T>(0);
        constexpr int tmpBufferOffset = 96 * 1024;
        AscendC::LocalTensor<T> tmpBuffer2 = resource.ubBuf.template GetBufferByByte<T>(tmpBufferOffset);
        // Peer rows end with the per-token float scale and aligned padding.
        const uint32_t copyInNum = hiddenSize + scaleTrailer;
        auto processCount = CeilDiv(rows, ubMoveNum);
        for (uint32_t processIndex = 0; processIndex < processCount; ++processIndex) {
            pingpongId = (pingpongId + 1) % BufferNum;
            AscendC::TEventID EVENT_ID = pingpongId == 0 ? EVENT_ID0 : EVENT_ID1;
            AscendC::LocalTensor<T> buf = pingpongId == 0 ? tmpBuffer1 : tmpBuffer2;
            AscendC::LocalTensor<float> bufScale = buf[hiddenSize].template ReinterpretCast<float>();
            auto inputOffset = processIndex * ubMoveNum * copyInNum;

            int32_t rowNum = ubMoveNum;
            if (processIndex == processCount - 1) {
                rowNum = rows - processIndex * ubMoveNum;
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
            int64_t dataLen = rowNum * copyInNum;
            AscendC::DataCopy(buf, src[inputOffset], dataLen);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID);
            auto outputOffset = processIndex * ubMoveNum * hiddenSize;
            // DataCopyExtParams UB 侧 block 间距 = srcStride*32 + blockLen（向上 32B 对齐），
            // 必须等于 UB 内实际行距 copyInNum（hiddenSize + ALIGN_512），否则 blockCount>=2 时
            // 第二行会读到上一行行尾 padding。
            // payload: blockLen=hiddenSize, srcStride = scaleTrailer / 32.
            // scale: blockLen=4, srcStride = copyInNum / 32 - 1.
#define U16(x) static_cast<uint16_t>(x)
            AscendC::DataCopyPad(dst[outputOffset], buf, {U16(rowNum), U16(hiddenSize), U16(scaleTrailer / 32), 0, 0});
            AscendC::DataCopyPad(dstScale[processIndex * ubMoveNum], bufScale,
                                 {U16(rowNum), U16(sizeof(float)), U16(copyInNum / 32 - 1), 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID);
        }
    }
    CATLASS_DEVICE static int64_t NumChunks(int64_t bs)
    {
        return (bs + PERMUTE_CHUNK - 1) / PERMUTE_CHUNK;
    }
    CATLASS_DEVICE GM_ADDR ChunkExpandedRowIdxPtr(Params const& params, int64_t chunkIdx) const
    {
        return workspaceInfo.expandedRowIdx +
               chunkIdx * static_cast<int64_t>(AlignUp(PERMUTE_CHUNK, 256)) * params.topK * sizeof(int32_t);
    }

    // 每 chunk 融合元数据缓冲：[0..EP*epr) 存紧凑 tokenPerExpert，[EP*epr..2*EP*epr) 存 preSumBeforeRank
    CATLASS_DEVICE GM_ADDR ChunkSavedTpePtr(Params const& params, int64_t chunkIdx) const
    {
        const int64_t seg = static_cast<int64_t>(params.EP) * params.expertPerRank * sizeof(int32_t);
        return workspaceInfo.ptrFusedMeta + chunkIdx * 2 * seg;
    }

    CATLASS_DEVICE GM_ADDR ChunkSavedPreSumPtr(Params const& params, int64_t chunkIdx) const
    {
        const int64_t seg = static_cast<int64_t>(params.EP) * params.expertPerRank * sizeof(int32_t);
        return workspaceInfo.ptrFusedMeta + (chunkIdx * 2 + 1) * seg;
    }

    // 每 chunk 的 cumsum 独立缓冲基址（按 chunk 数分配多份，规避跨 chunk cache 陈旧读）
    CATLASS_DEVICE GM_ADDR ChunkCumsumPtr(Params const& params, int64_t chunkIdx) const
    {
        return workspaceInfo.ptrcumsumMM +
               chunkIdx * static_cast<int64_t>(params.EP) * params.EP * params.expertPerRank * sizeof(int32_t);
    }
    CATLASS_DEVICE
    void ResetTokenPerExpert(int32_t num)
    {
        if (num <= 0) {
            return;
        }
        // Parallelize tokenPerExpert zeroing across all 48 AIVs (aligned to 8 int32 = 32B)
        const int32_t totalBlocks = (num + 7) / 8;
        const int32_t baseBlocks = totalBlocks / static_cast<int32_t>(coreNum);
        const int32_t remBlocks = totalBlocks % static_cast<int32_t>(coreNum);
        const int32_t myBlocks = baseBlocks + (static_cast<int32_t>(coreIdx) < remBlocks ? 1 : 0);
        if (myBlocks <= 0) {
            return;
        }
        const int32_t startBlock =
            baseBlocks * static_cast<int32_t>(coreIdx) +
            (static_cast<int32_t>(coreIdx) < remBlocks ? static_cast<int32_t>(coreIdx) : remBlocks);
        const int32_t startElem = startBlock * 8;
        int32_t myElems = myBlocks * 8;
        if (startElem + myElems > num) {
            myElems = num - startElem;
        }
        if (myElems <= 0) {
            return;
        }
        int32_t resetNumPerLoop = myElems < UB_MOVE_NUM ? myElems : UB_MOVE_NUM;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::LocalTensor<int32_t> tmp = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        AscendC::Duplicate(tmp, 0, resetNumPerLoop);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int32_t offset = 0; offset < myElems; offset += resetNumPerLoop) {
            int32_t remainingNum = myElems - offset;
            int32_t currentNum = remainingNum < resetNumPerLoop ? remainingNum : resetNumPerLoop;
            AscendC::DataCopy(tokenPerExpert[startElem + offset], tmp, currentNum);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
    // The rank barrier follows a local SyncAll: every AIV must have finished
    // accessing the current window before any peer can reuse it.
    CATLASS_DEVICE void FusedWindowBarrier()
    {
        // Drain local DMA before the scalar HCCS barrier advertises this window.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        shmem.CrossRankSync();
    }

    CATLASS_DEVICE void FusedPrologue(Params const& params, int64_t chunkIdx, GM_ADDR localTokenPerExpert,
                                      int64_t expandXOffset, uint32_t rowStride)
    {
        using Prologue = MoePermute::MoePermutePrologue<PROLOGUE_UB_STAGES, MoePermute::MoePermuteProloguePolicy,
                                                        bfloat16_t, int8_t, static_cast<uint32_t>(PERMUTE_CHUNK)>;
        const int64_t tokenBase = chunkIdx * PERMUTE_CHUNK;
        const int64_t remaining = params.problemShape.m() - tokenBase;
        const int64_t chunkTokens = remaining < PERMUTE_CHUNK ? remaining : PERMUTE_CHUNK;
        const int64_t hidden = params.problemShape.k();
        typename Prologue::Params prologueParams(chunkTokens, hidden, params.topK, params.expertPerRank * params.EP,
                                                 rowStride);
        Prologue prologue(resource, prologueParams);
        AscendC::GlobalTensor<int32_t> gmTopkIds;
        gmTopkIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdx) + tokenBase * params.topK);
        AscendC::GlobalTensor<int32_t> gmLocalCounts;
        gmLocalCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(localTokenPerExpert));
        GM_ADDR activeMask = params.ptrXActiveMask != nullptr ? params.ptrXActiveMask + tokenBase : nullptr;
        AscendC::GlobalTensor<bfloat16_t> gmX;
        gmX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrA) + tokenBase * hidden);
        AscendC::GlobalTensor<int8_t> gmExpandX;
        const int64_t dstOffset = expandXOffset;
        gmExpandX.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(shmem() + dstOffset));
        AscendC::GlobalTensor<int32_t> gmRowIdx;
        gmRowIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkExpandedRowIdxPtr(params, chunkIdx)));
        prologue(gmX, gmTopkIds, gmExpandX, gmRowIdx, gmLocalCounts, workspaceInfo.ptrPermuteCounts, activeMask,
                 true);
    }

    CATLASS_DEVICE void PublishFusedExpertCounts(Params const& params, int64_t numChunks)
    {
        if (coreIdx != 0) {
            return;
        }
        const uint32_t epr = params.expertPerRank;
        const uint32_t lastRankOffset = (params.EP - 1) * epr;
        const uint16_t countBytes = static_cast<uint16_t>(epr * sizeof(int32_t));
        auto sum = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        auto tmp = resource.ubBuf.template GetBufferByByte<int32_t>(AlignUp(countBytes, 32));
        // Use scalar accumulation after the DMA completion event. Using a second
        // independent implementation here isolates the fused sum from vector hazards.
        for (uint32_t g = 0; g < epr; ++g) {
            sum.SetValue(g, 0);
        }
        for (int64_t c = 0; c < numChunks; ++c) {
            AscendC::GlobalTensor<int32_t> counts;
            counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkCumsumPtr(params, c)));
            AscendC::DataCopyPad(tmp, counts[lastRankOffset], {1, countBytes, 0, 0}, {});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (uint32_t g = 0; g < epr; ++g) {
                sum.SetValue(g, sum.GetValue(g) + tmp.GetValue(g));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
        AscendC::GlobalTensor<int32_t> expertTokenNums;
        expertTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.ptrExpertTokenNums));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        // GMM1 and GMM2 read only the last rank row (total per expert).
        AscendC::DataCopyPad(cumsumMM[lastRankOffset], sum, {1, countBytes, 0, 0});
        AscendC::DataCopyPad(expertTokenNums, sum, {1, countBytes, 0, 0});
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    CATLASS_DEVICE void ComputeFusedSwiGlu(Params const& params, uint32_t start, uint32_t rows, uint32_t lanes)
    {
        if (rows > 0) {
            BlockEpilogue1 epilogue(resource, params.problemShape.n());
#if defined(MEGAMOE_SWIGLU_ROW_PREFETCH)
            if constexpr (std::is_same_v<ElementB, int8_t>) {
                if (params.problemShape.m() == MAX_FUSED_CHUNKS * PERMUTE_CHUNK) {
                    epilogue.EnableRowPrefetch();
                }
            }
#endif
            MatrixCoord offset{start, 0};
            MatrixCoord shape{rows, params.problemShape.n()};
            LayoutC layoutC{rows, params.gmmOutPreRowStride};
            epilogue(gmC[layoutC.GetOffset(offset)], shape, gmPerTokenScale1[start],
                     gmPermutedToken[params.layoutD1.GetOffset(offset)], gmPerTokenScale2[start], resource, lanes,
                     params.swigluLimit, params.activationCode, params.activationParams1, params.activationParams2,
                     params.gmmOutPreRowStride);
            epilogue.Finalize();
        }
    }

    CATLASS_DEVICE void FusedSwiGluWave(Params const& params, uint32_t start, uint32_t rows)
    {
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGC2V);
        AscendC::SyncAll<true>();
        ComputeFusedSwiGlu(params, start, rows, coreNum);
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(SYNCFLAGV2C);
    }
    CATLASS_DEVICE void PullFusedCountsParallel(Params const& params, int64_t numChunks, int64_t publishBase,
                                                int64_t countSlotBytes)
    {
        // All 48 AIVs can pull up to 3 chunks x 16 peers in parallel (max 48 tasks),
        // or 4 chunks x 16 peers = 64 tasks in <= 2 waves!
        const uint32_t epr = params.expertPerRank;
        const uint32_t runtimeRank = static_cast<uint32_t>(RuntimeRank(params));
        const uint32_t totalTasks = static_cast<uint32_t>(numChunks) * static_cast<uint32_t>(params.EP);
        auto counts = resource.ubBuf.template GetBufferByByte<int32_t>(0);
        auto prefix = counts[paddedExpertNumAligned];
        auto tpeSlice = prefix[AlignUp(epr, 8)];
        for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
            const int64_t c = task / params.EP;
            const uint32_t peer = ((task % params.EP) + runtimeRank) % params.EP;
            const int64_t countsOffset = publishBase + c * countSlotBytes;
            AscendC::GlobalTensor<int32_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(shmem(countsOffset, peer)));
            AscendC::DataCopy(counts, source, paddedExpertNumAligned);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t sum = 0;
            const uint32_t start = runtimeRank * epr;
            for (uint32_t i = 0; i < start; ++i) {
                sum += counts.GetValue(i);
            }
            for (uint32_t g = 0; g < epr; ++g) {
                const int32_t cVal = counts.GetValue(start + g);
                tpeSlice.SetValue(g, cVal);
                prefix.SetValue(g, sum);
                sum += cVal;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::GlobalTensor<int32_t> gmSavedTpe;
            gmSavedTpe.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkSavedTpePtr(params, c)));
            AscendC::GlobalTensor<int32_t> gmSavedPreSum;
            gmSavedPreSum.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkSavedPreSumPtr(params, c)));
            AscendC::DataCopyPad(gmSavedTpe[peer * epr], tpeSlice,
                                 {1, static_cast<uint16_t>(epr * sizeof(int32_t)), 0, 0});
            AscendC::DataCopyPad(gmSavedPreSum[peer * epr], prefix,
                                 {1, static_cast<uint16_t>(epr * sizeof(int32_t)), 0, 0});
            // Store peer-major full counts for the per-chunk prefix pass.
            AscendC::GlobalTensor<int32_t> gmChunkCum;
            gmChunkCum.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkCumsumPtr(params, c)));
            AscendC::DataCopyPad(gmChunkCum[peer * params.EP * epr], counts,
                                 {1, static_cast<uint16_t>(params.EP * epr * sizeof(int32_t)), 0, 0});
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::SyncAll<true>();
        // Now compute cumsum for each chunk c in parallel on cores 0..numChunks-1!
        // Note: ChunkCumsumPtr(c) is read via [rank * epr + g] only (only local rank's epr columns),
        // one prefix vector of width epr per source rank.
        if (coreIdx < static_cast<uint32_t>(numChunks)) {
            const int64_t c = coreIdx;
            AscendC::GlobalTensor<int32_t> gmChunkCum;
            gmChunkCum.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkCumsumPtr(params, c)));
            const uint32_t fullRow = params.EP * epr;
            const uint32_t eprAligned = AlignUp(epr, 8);
            AscendC::DataCopyPad(counts, gmChunkCum[runtimeRank * epr],
                                 {static_cast<uint16_t>(params.EP), static_cast<uint16_t>(epr * sizeof(int32_t)),
                                  static_cast<uint16_t>((fullRow - epr) * sizeof(int32_t)), 0},
                                 {});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t i = 1; i < static_cast<uint32_t>(params.EP); ++i) {
                AscendC::Add(counts[i * eprAligned], counts[i * eprAligned], counts[(i - 1) * eprAligned], epr);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(
                gmChunkCum, counts,
                {static_cast<uint16_t>(params.EP), static_cast<uint16_t>(epr * sizeof(int32_t)), 0, 0});
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
        AscendC::SyncAll<true>();
    }
    struct FusedPeerMeta {
        static constexpr uint32_t MAX_EPR = 32;
        uint32_t rows[MAX_FUSED_CHUNKS][MAX_EPR];
        uint32_t peerRow[MAX_FUSED_CHUNKS][MAX_EPR];
        uint32_t inExpert[MAX_FUSED_CHUNKS][MAX_EPR];
        uint32_t expertBase[MAX_EPR];
    };

    CATLASS_DEVICE void LoadFusedPeerMeta(Params const& params, int64_t numChunks, uint32_t peer, FusedPeerMeta& meta)
    {
        const uint32_t epr = params.expertPerRank;
        const uint32_t totals = (params.EP - 1) * epr;
        uint32_t base = 0;
        for (uint32_t g = 0; g < epr; ++g) {
            meta.expertBase[g] = base;
            base += cumsumMM.GetValue(totals + g);
        }
        uint32_t chunkOff[FusedPeerMeta::MAX_EPR];
        for (uint32_t g = 0; g < epr; ++g) {
            chunkOff[g] = 0;
        }
        for (int64_t c = 0; c < numChunks; ++c) {
            AscendC::GlobalTensor<int32_t> gmTpe;
            gmTpe.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkSavedTpePtr(params, c)));
            AscendC::GlobalTensor<int32_t> gmPre;
            gmPre.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkSavedPreSumPtr(params, c)));
            AscendC::GlobalTensor<int32_t> gmCum;
            gmCum.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ChunkCumsumPtr(params, c)));
            for (uint32_t g = 0; g < epr; ++g) {
                const uint32_t r = gmTpe.GetValue(peer * epr + g);
                meta.rows[c][g] = r;
                if (r > 0) {
                    const uint32_t rankOffset = peer == 0 ? 0 : gmCum.GetValue((peer - 1) * epr + g);
                    meta.inExpert[c][g] = chunkOff[g] + rankOffset;
                    meta.peerRow[c][g] = gmPre.GetValue(peer * epr + g);
                }
                chunkOff[g] += gmCum.GetValue(totals + g);
            }
        }
    }
    CATLASS_DEVICE void UnpermuteFusedSlot(Params const& params, GM_ADDR slot, int64_t chunk, int32_t vectorCoreBase,
                                           bool groupRouteCast = false)
    {
        const int64_t hidden = params.problemShape.k();
        const int64_t tokenBase = chunk * PERMUTE_CHUNK;
        const int64_t remaining = params.problemShape.m() - tokenBase;
        const int64_t chunkTokens = remaining < PERMUTE_CHUNK ? remaining : PERMUTE_CHUNK;
        MoeTokenUnpermuteTilingData tiling;
        MoeTokenUnpermuteTiling(chunkTokens * params.topK, hidden, params.topK, tiling, coreNum - vectorCoreBase);
        KernelMoeTokenUnpermute<ElementD2, int32_t, float, true, true> unpermute;
        unpermute.Init(
            slot, ChunkExpandedRowIdxPtr(params, chunk),
            reinterpret_cast<GM_ADDR>(reinterpret_cast<__gm__ float*>(params.probs) + tokenBase * params.topK),
            reinterpret_cast<GM_ADDR>(params.ptrOutput + tokenBase * hidden), &tiling, true, vectorCoreBase,
            groupRouteCast);
        unpermute.Process();
    }

    // Four-bank U8 prefill protocol.
    static constexpr uint32_t UNIFIED_GROUP_ROWS = kGroupRows;
    static constexpr uint32_t UNIFIED_BANKS = kBanks;
    static constexpr uint16_t UNIFIED_PULL = 0;
    static constexpr uint16_t UNIFIED_GMM2 = 1;

    struct UnifiedGroup {
      uint32_t expert;
      uint32_t begin;
      uint32_t rows;
      uint32_t row;
    };

    struct UnifiedCursor {
      uint32_t expert{0};
      uint32_t begin{0};
      uint32_t seq{0};

      CATLASS_DEVICE bool Next(AscendC::GlobalTensor<int32_t>& counts,
                               uint32_t ep,
                               uint32_t epr,
                               UnifiedGroup& out) {
        while (expert < epr) {
          const uint32_t total = counts.GetValue((ep - 1) * epr + expert);
          if (begin == total) {
            ++expert;
            begin = 0;
            continue;
          }
          const uint32_t remaining = total - begin;
          const uint32_t rows =
              remaining < UNIFIED_GROUP_ROWS ? remaining : UNIFIED_GROUP_ROWS;
          out = {
              expert, begin, rows, (seq % UNIFIED_BANKS) * UNIFIED_GROUP_ROWS};
          begin += rows;
          ++seq;
          return true;
        }
        return false;
      }
    };

    CATLASS_DEVICE void UnifiedBindCounts(Params const& params,
                                          int64_t chunks) {
      cumsumMM.SetGlobalBuffer(
          reinterpret_cast<__gm__ int32_t*>(ChunkCumsumPtr(params, chunks)));
    }

    template <bool Second>
    CATLASS_DEVICE void UnifiedGemm(Params const& params,
                                    UnifiedGroup const& group,
                                    uint32_t& startCore) {
      const uint32_t k =
          Second ? params.problemShape.n() / 2 : params.problemShape.k();
      const uint32_t n =
          Second ? params.problemShape.k() : params.problemShape.n();
      const uint32_t list = group.expert;
      AscendC::GlobalTensor<ElementB> weights;
      weights.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(
          GetTensorAddr<ElementB>(list,
                                  reinterpret_cast<GM_ADDR>(
                                      Second ? params.ptrB2 : params.ptrB1))));
      if (group.rows <= L1TileShape::M) {
        weights.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
      }
      AscendC::GlobalTensor<ElementScale> scales;
      scales.SetGlobalBuffer(
          reinterpret_cast<__gm__ ElementScale*>(GetTensorAddr<int64_t>(
              list,
              reinterpret_cast<GM_ADDR>(Second ? params.ptrScale2
                                               : params.ptrScale1))));
      const auto& layoutB = Second ? params.layoutB2 : params.layoutB1;
      const auto& layoutScale =
          Second ? params.layoutScale2 : params.layoutScale1;
      const GemmCoord shape{group.rows, n, k};
      const LayoutA layoutA = (Second ? params.layoutA2 : params.layoutA)
                                  .GetTileLayout(shape.GetCoordMK());
      const LayoutC layoutC{group.rows, n};
      BlockScheduler scheduler;
      scheduler.Update(shape, MakeCoord(L1TileShape::M, L1TileShape::N));
      const uint32_t coreLoops = scheduler.GetCoreLoops();
      const uint32_t rotated = (coreIdx + coreNum - startCore) % coreNum;
      const uint32_t base = coreLoops / coreNum;
      const uint32_t extra = coreLoops % coreNum;
      const uint32_t first =
          rotated * base + (rotated < extra ? rotated : extra);
      const uint32_t end = first + base + (rotated < extra ? 1U : 0U);
      auto gmIn = Second ? gmPermutedToken : gmA;
      auto gmOut = Second ? gmC2 : gmC;
      const int64_t aBase = static_cast<int64_t>(group.row) * k;
      const int64_t cBase = static_cast<int64_t>(group.row) * n;
      BlockMmad blockMmad(resource);
      uint32_t previousN = UINT32_MAX;
      for (uint32_t i = first; i < end; ++i) {
        const uint32_t mTiles = (group.rows + L1TileShape::M - 1) / L1TileShape::M;
        const GemmCoord coord{i % mTiles, i / mTiles, 0};
        const auto actual = scheduler.GetActualBlockShape(coord);
        int64_t a, b, c;
        a = layoutA.GetOffset(MatrixCoord{coord.m() * L1TileShape::M, 0});
        b = layoutB.GetOffset(MatrixCoord{0, coord.n() * L1TileShape::N});
        c = layoutC.GetOffset(MatrixCoord{coord.m() * L1TileShape::M, coord.n() * L1TileShape::N});
        blockMmad(gmIn[aBase + a],
                  layoutA,
                  weights[b],
                  layoutB,
                  gmOut[cBase + c],
                  layoutC,
                  scales[coord.n() * L1TileShape::N],
                  layoutScale,
                  actual,
                  -1,
                  0,
                  coord.n() == previousN);
        previousN = coord.n();
      }
      startCore = (startCore + coreLoops) % coreNum;
      blockMmad.SynchronizeBlock();
      AscendC::PipeBarrier<PIPE_FIX>();
      if constexpr (Second) {
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(UNIFIED_GMM2);
      } else {
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(SYNCFLAGC2V);
      }
    }

    CATLASS_DEVICE void UnifiedAic(Params const& params) {
      UnifiedBindCounts(params, NumChunks(params.problemShape.m()));
      AscendC::CrossCoreWaitFlag<0x2>(UNIFIED_PULL);  // immutable local counts
      UnifiedCursor cursor;
      UnifiedGroup current{}, prev{};
      bool havePrev = false;
      uint32_t rotate1 = 0, rotate2 = 0;
      while (cursor.Next(cumsumMM, params.EP, params.expertPerRank, current)) {
        AscendC::CrossCoreWaitFlag<0x2>(UNIFIED_PULL);
        UnifiedGemm<false>(params, current, rotate1);
        if (havePrev) {
          AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
          UnifiedGemm<true>(params, prev, rotate2);
        }
        prev = current;
        havePrev = true;
      }
      if (havePrev) {
        AscendC::CrossCoreWaitFlag<0x2>(SYNCFLAGV2C);
        UnifiedGemm<true>(params, prev, rotate2);
      }
    }

    // Intersect a source's contiguous contribution with one group's range.
    // Both directions use the same intersection, preserving the route slot.
    CATLASS_DEVICE static uint32_t UnifiedPeerRows(FusedPeerMeta const& meta,
                                                   UnifiedGroup const& group,
                                                   int64_t chunk,
                                                   uint32_t& localRow,
                                                   uint32_t& remoteRow) {
      const uint32_t n = meta.rows[chunk][group.expert];
      if (n == 0) {
        return 0;
      }
      const uint32_t mb = meta.inExpert[chunk][group.expert];
      const uint32_t me = mb + n;
      const uint32_t ge = group.begin + group.rows;
      const uint32_t lo = mb > group.begin ? mb : group.begin;
      const uint32_t hi = me < ge ? me : ge;
      if (lo >= hi) {
        return 0;
      }
      localRow = group.row + lo - group.begin;
      remoteRow = meta.peerRow[chunk][group.expert] + lo - mb;
      return hi - lo;
    }

    CATLASS_DEVICE void UnifiedPull(Params const& params,
                                    UnifiedGroup const& group,
                                    FusedPeerMeta const& meta,
                                    int64_t chunks,
                                    int64_t slotA,
                                    uint32_t peer,
                                    bool mover) {
      constexpr uint32_t TRAILER = kPeerRowTrailer;
      // The unified tiler admits only H=4096, EP16 and EPR18. Match the
      // 96 KiB ping/pong spacing and leave both route caches and mask room.
      constexpr uint32_t batchRows = 23;
      constexpr uint32_t routeReserve =
          (16 * 24 + 16 * 18 + 16) * sizeof(int32_t);
      static_assert(batchRows * (4096 + TRAILER) <= 96 * 1024);
      static_assert(96 * 1024 + batchRows * (4096 + TRAILER) + routeReserve <=
                    ArchTag::UB_SIZE);
      const int64_t h = params.problemShape.k();
      if (mover) {
        int32_t ping = 0;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        for (int64_t c = 0; c < chunks; ++c) {
          uint32_t local, remote;
          const uint32_t rows = UnifiedPeerRows(meta, group, c, local, remote);
          if (rows != 0) {
            AscendC::GlobalTensor<ElementABefore> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ ElementABefore*>(
                shmem(peermemInfo.offsetA + c * slotA, peer)));
            CopyGMToGMPerToken(
                gmA[static_cast<int64_t>(local) * h],
                gmPerTokenScale1[local],
                src[static_cast<int64_t>(remote) * (h + TRAILER)],
                rows,
                h,
                batchRows,
                ping,
                TRAILER);
          }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
      }
      AscendC::SyncAll<true>();
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(UNIFIED_PULL);
    }

    CATLASS_DEVICE void UnifiedPush(Params const& params,
                                    UnifiedGroup const& group,
                                    FusedPeerMeta const& meta,
                                    int64_t chunks,
                                    int64_t dBase,
                                    int64_t slotD,
                                    uint32_t peer,
                                    bool mover) {
      AscendC::CrossCoreWaitFlag<0x2>(UNIFIED_GMM2);
      AscendC::SyncAll<true>();
      const uint32_t h = params.problemShape.k();
      if (mover) {
        typename BlockEpilogue2::Params epiParams{
            static_cast<int32_t>(params.EP),
            static_cast<int32_t>(params.expertPerRank),
            reinterpret_cast<__gm__ int32_t*>(
                shmem() + peermemInfo.offsetPeerTokenPerExpert),
            static_cast<int32_t>(h)};
        BlockEpilogue2 epilogue(resource, epiParams);
        epilogue.SetFlag();
        for (int64_t c = 0; c < chunks; ++c) {
          uint32_t local, remote;
          const uint32_t rows = UnifiedPeerRows(meta, group, c, local, remote);
          if (rows != 0) {
            AscendC::GlobalTensor<ElementD2> dst;
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD2*>(
                shmem(dBase + c * slotD, peer)));
            epilogue(gmC2[static_cast<int64_t>(local) * h],
                     MatrixCoord{rows, h},
                     gmPerTokenScale2[local],
                     dst[static_cast<int64_t>(remote) * h]);
          }
        }
        epilogue.Finalize();
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      // Push g reads only C2/scale2. The preceding GMM2 rendezvous already
      // retired all A1 readers for g, so a fast mover may write A1[g+4].
      // Pull[g+4]'s local barrier joins all g readers before it signals Cube;
      // no later C1/A2/C2 write to this bank is possible before that signal.
      // Keep the last D publication and cross-rank retire fences unchanged.
    }

    CATLASS_DEVICE void UnifiedAiv(Params const& params) {
      const int64_t chunks = NumChunks(params.problemShape.m());
      const int64_t h = params.problemShape.k();
      const int64_t slotA = kSlotA;
      const int64_t slotD = kSlotD;
      const int64_t dBase = peermemInfo.offsetA + chunks * slotA;
      const int64_t countBytes = paddedExpertNumAligned * sizeof(int32_t);
      const int64_t publish =
          peermemInfo.offsetA - MAX_FUSED_CHUNKS * countBytes;
      // No data-path fallback. Launch must provision a common actual window.
      ASSERT(dBase + chunks * slotD <= peermemInfo.offsetPeerTokenPerExpert);
      for (int64_t c = 0; c < chunks; ++c) {
        FusedPrologue(params,
                      c,
                      shmem() + publish + c * countBytes,
                      peermemInfo.offsetA + c * slotA,
                      h + kPeerRowTrailer);
      }
      FusedWindowBarrier();
      PullFusedCountsParallel(params, chunks, publish, countBytes);
      UnifiedBindCounts(params, chunks);
      PublishFusedExpertCounts(params, chunks);
      AscendC::SyncAll<true>();
      AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(UNIFIED_PULL);

      const uint32_t peer =
          (coreIdx + static_cast<uint32_t>(RuntimeRank(params))) % params.EP;
      const bool mover = coreIdx < params.EP;
      FusedPeerMeta meta;
      if (mover) {
        LoadFusedPeerMeta(params, chunks, peer, meta);
      }
      UnifiedCursor cursor;
      UnifiedGroup current{}, next{}, prev{}, older{};
      bool haveCurrent =
          cursor.Next(cumsumMM, params.EP, params.expertPerRank, current);
      bool havePrev = false, haveOlder = false;
      if (haveCurrent) {
        UnifiedPull(params, current, meta, chunks, slotA, peer, mover);
      }
      while (haveCurrent || havePrev || haveOlder) {
        // Pull[i+1] can overlap GMM1[i]. The previously retired group
        // i-3 owns the same bank as i+1; i-2 remains live until below.
        const bool haveNext =
            haveCurrent &&
            cursor.Next(cumsumMM, params.EP, params.expertPerRank, next);
        if (haveNext) {
          UnifiedPull(params, next, meta, chunks, slotA, peer, mover);
        }
        if (havePrev) {
          FusedSwiGluWave(params, prev.row, prev.rows);
        }
        if (haveOlder) {
          UnifiedPush(params, older, meta, chunks, dBase, slotD, peer, mover);
        }
        older = prev;
        haveOlder = havePrev;
        prev = current;
        havePrev = haveCurrent;
        current = next;
        haveCurrent = haveNext;
      }
      FusedWindowBarrier();
      for (int64_t c = 0; c < chunks; ++c) {
        UnpermuteFusedSlot(params, shmem() + dBase + c * slotD, c, 0, true);
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      ResetTokenPerExpert(params.EP * paddedExpertNumAligned);
      // D base depends on the common physical M. No rank can begin a new
      // call (possibly with a different slot count) until D readers retire.
      FusedWindowBarrier();
    }
