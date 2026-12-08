/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"
#include "mc2_moe_context.h"
#include "moe_distribute_base.h"

namespace MegaMoeA3PrefillDevice {
#define FORCE_INLINE_AICORE inline __attribute__((always_inline)) __aicore__
template <typename T>
FORCE_INLINE_AICORE void gm_store(__gm__ T* addr, T val)
{
    *((__gm__ T*)addr) = val;
}

template <typename T>
FORCE_INLINE_AICORE T gm_load(__gm__ T* cache)
{
    return *((__gm__ T*)cache);
}

template <typename T>
FORCE_INLINE_AICORE void gm_dcci(__gm__ T* addr)
{
    using namespace AscendC;
    GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(addr));

    // Important: add hint to avoid dcci being optimized by compiler
    __asm__ __volatile__("");
    DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(global);
    __asm__ __volatile__("");
}

FORCE_INLINE_AICORE int64_t gm_signal_wait_until_eq_for_barrier(__gm__ int64_t* sig_addr, int64_t cmp_val)
{
    do {
        gm_dcci((__gm__ uint8_t*)sig_addr);
        int64_t cur = *sig_addr;
        if (cur == cmp_val || cur == cmp_val + 1) {
            return cur;
        }
    } while (true);
    return -1;
}
class HcclShmem {
public:
    FORCE_INLINE_AICORE void Init(__gm__ Mc2Aclnn::Mc2MoeContext* context)
    {
        WinContext_ = reinterpret_cast<__gm__ HcclOpResParam*>(context->kfcContextAddr);
        ASSERT(WinContext_ != nullptr);
        m_rank = WinContext_->localUsrRankId;
        m_rankSize = WinContext_->rankSize;
        m_segmentSize = WinContext_->winSize;
        ASSERT(m_rankSize == 16 && m_rank >= 0 && m_rank < m_rankSize);
    }

    FORCE_INLINE_AICORE GM_ADDR operator()() const { return (GM_ADDR)(WinContext_->localWindowsIn); }
    FORCE_INLINE_AICORE GM_ADDR operator()(int32_t rank) const
    {
        return rank == m_rank ? (*this)() :
            (GM_ADDR)((HcclRankRelationResV2*)(WinContext_->remoteRes[rank].nextDevicePtr))->windowsIn;
    }
    FORCE_INLINE_AICORE GM_ADDR operator()(int64_t offset, int32_t rank) const
    {
        return (*this)(rank) + offset;
    }
    FORCE_INLINE_AICORE size_t SegmentSize() const { return m_segmentSize; }
    FORCE_INLINE_AICORE int32_t Rank() const { return m_rank; }
    FORCE_INLINE_AICORE
    void CrossRankSync()
    {
        uint64_t flag_offset = ((m_segmentSize - m_tailReservedSize)) / sizeof(int64_t);
        __gm__ int64_t* sync_counter = (__gm__ int64_t*)(*this)() + flag_offset;
        __gm__ int64_t* sync_base = (__gm__ int64_t*)(*this)() + flag_offset + m_rankSize * 8;
        int64_t count = gm_load(sync_base) + 1;
        int vec_id = AscendC::GetBlockIdx();
        int vec_size = AscendC::GetBlockNum() * AscendC::GetTaskRation();
        // Two-phase + ring-staggered HCCS CrossRankSync:
        // 1) Post all outbound writes first (rotated by m_rank to avoid HCCS incast on peer 0),
        //    never blocking subsequent outbound writes behind a slow peer wait!
        // 2) Wait for inbound signals in a separate loop with throttled DCCI polling.
        for (int raw = vec_id; raw < m_rankSize; raw += vec_size) {
            int i = (raw + m_rank) % m_rankSize;
            __gm__ int64_t* sync_remote = (__gm__ int64_t*)((*this)(i)) + flag_offset + m_rank * 8;
            gm_store(sync_remote, count);
            gm_dcci((__gm__ uint8_t*)sync_remote);
        }
        for (int raw = vec_id; raw < m_rankSize; raw += vec_size) {
            int i = (raw + m_rank) % m_rankSize;
            auto sync_check = sync_counter + i * 8;
            gm_signal_wait_until_eq_for_barrier(sync_check, count);
        }

        AscendC::SyncAll<true>();
        gm_store(sync_base, count);
    }
private:
    __gm__ HcclOpResParam* WinContext_{nullptr};
    int32_t m_rank;
    int32_t m_rankSize;
    uint64_t m_segmentSize;
    static constexpr uint64_t m_tailReservedSize = 512 * 1024;
};
#undef FORCE_INLINE_AICORE
} // namespace MegaMoeA3PrefillDevice
