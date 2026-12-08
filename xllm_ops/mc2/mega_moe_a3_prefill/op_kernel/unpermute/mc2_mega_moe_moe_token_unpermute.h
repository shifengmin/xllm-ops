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
 * \file mc2_mega_moe_moe_token_unpermute.h
 * \brief
 */

#ifndef MOE_TOKEN_UNPERMUTE_MC2
#define MOE_TOKEN_UNPERMUTE_MC2

#include "kernel_operator.h"
#include "mc2_mega_moe_moe_token_unpermute_tiling.h"
using namespace AscendC;

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY = false>
class KernelMoeTokenUnpermute {
public:
    __aicore__ inline KernelMoeTokenUnpermute() {}

    __aicore__ inline void Init(GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs,
                                GM_ADDR unpermuted_tokens, const MoeTokenUnpermuteTilingData* __restrict tiling_data,
                                bool useAllVectorCore = false, int32_t vectorCoreBase = 0, bool groupRouteCast = false);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void LoadTilingData(const MoeTokenUnpermuteTilingData* __restrict tiling_data);
    __aicore__ inline void InitLocalBuffers(const MoeTokenUnpermuteTilingData* __restrict tiling_data, GM_ADDR probs,
                                            int64_t blockOffset, int64_t blockLength);
    __aicore__ inline int64_t CoreElementOffset(int64_t elementsPerToken) const;
    __aicore__ inline void CalMultiOutToken(const int64_t out_offset, const int64_t out_tokens_number);
    __aicore__ inline void CalSingleOutToken(const int64_t start_token, const int64_t out_token_idx);
    __aicore__ inline void CalPartOutToken(const int64_t start_token, const int64_t h_index, const int64_t h_length,
                                           const int64_t out_token_index);
    template <bool FIRST>
    __aicore__ inline void AccumulateValidToken(T2 tokenIndex, int64_t probIndex, int64_t hIndex, int64_t hLength);
    __aicore__ inline void CopyTokenIn(const T2 in_token_index, const int64_t h_index, const int64_t h_length);
    __aicore__ inline void AccumulateRouteGroups(const T2* indices, const float* weights, int32_t count,
                                                 int64_t hLength);
    __aicore__ inline void CalFirstToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CalToken(const float prob_value, const int64_t h_length);
    __aicore__ inline void CopyOut(const int64_t out_token_index, const int64_t h_index, const int64_t h_length);

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> tokens_inque;
    TQue<QuePosition::VECIN, 1> indices_inque, probs_inque;
    TBuf<TPosition::VECCALC> temp_buffer0, temp_buffer1, temp_buffer2;
    TQue<QuePosition::VECOUT, 2> outque;
    GlobalTensor<T1> tokensGM, outGM;
    GlobalTensor<T2> indicesGM;
    GlobalTensor<T3> probsGM;
    LocalTensor<T2> indicesLocal;
    LocalTensor<float> token_tensor0, token_tensor1, probs_tensor;
    DataCopyPadExtParams<T1> extParams1{false, 0, 0, 0};
    DataCopyPadExtParams<T2> extParams2{false, 0, 0, 0};
    DataCopyPadExtParams<T3> extParams3{false, 0, 0, 0};
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};

    constexpr static uint32_t BLOCK_SIZE = 32;
    constexpr static uint32_t ALIGN_512 = 512;

    int64_t hidden_size;
    int64_t top_k;
    int64_t num_out_tokens;
    int64_t hidden_splited_length;
    int64_t hidden_splited_num;
    int64_t hidden_splited_remain;
    int64_t tokens_core_length;
    int64_t tokens_core_remain;
    int64_t tokens_splited_length;
    int64_t tokens_splited_num;
    int64_t tokens_splited_remain;
    int32_t blockIdx;
    int32_t blockNum;
    bool groupRouteCast = false;
    static constexpr int32_t ROUTE_GROUP_SIZE = 4;
};

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::Init(
    GM_ADDR permuted_tokens, GM_ADDR sorted_indices, GM_ADDR probs, GM_ADDR unpermuted_tokens,
    const MoeTokenUnpermuteTilingData* __restrict tiling_data, bool useAllVectorCore, int32_t vectorCoreBase,
    bool groupRouteCast)
{
    if (useAllVectorCore) {
        this->blockIdx = static_cast<int32_t>(get_block_idx() + get_subblockid() * get_block_num()) - vectorCoreBase;
        this->blockNum = get_block_num() * get_subblockdim() - vectorCoreBase;
    } else {
        this->blockIdx = get_block_idx();
        this->blockNum = get_block_num();
    }

    if (blockIdx < 0 || blockIdx >= blockNum) {
        return;
    }
    ASSERT(blockNum != 0 && "block dim can not be zero!");
    LoadTilingData(tiling_data);
    if constexpr (PROBS && USE_AXPY && IsSameType<T1, bfloat16_t>::value) {
        this->groupRouteCast = groupRouteCast && hidden_size == 4096 && top_k == 8 && hidden_splited_num == 1 &&
                               hidden_splited_remain == 0;
    }

    int64_t block_length = this->tokens_core_length * this->top_k;

    int64_t block_offset = CoreElementOffset(this->top_k);

    this->tokensGM.SetGlobalBuffer((__gm__ T1*)permuted_tokens);
    this->indicesGM.SetGlobalBuffer((__gm__ T2*)sorted_indices + block_offset, block_length);

    int64_t out_block_offset = CoreElementOffset(this->hidden_size);

    this->outGM.SetGlobalBuffer((__gm__ T1*)unpermuted_tokens + out_block_offset,
                                this->tokens_core_length * this->hidden_size);

    InitLocalBuffers(tiling_data, probs, block_offset, block_length);
};

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::LoadTilingData(
    const MoeTokenUnpermuteTilingData* __restrict tiling_data)
{
    this->hidden_size = tiling_data->hidden_size;
    this->top_k = tiling_data->top_k;
    this->num_out_tokens = tiling_data->num_out_tokens;
    this->hidden_splited_length = tiling_data->hidden_splited_length;
    this->hidden_splited_num = tiling_data->hidden_splited_num;
    this->hidden_splited_remain = tiling_data->hidden_splited_remain;
    this->tokens_core_length = tiling_data->tokens_core_length;
    this->tokens_core_remain = tiling_data->tokens_core_remain;
    this->tokens_splited_length = tiling_data->tokens_splited_length;
    this->tokens_splited_num = tiling_data->tokens_splited_num;
    this->tokens_splited_remain = tiling_data->tokens_splited_remain;

    if (this->tokens_core_remain > 0 && blockIdx < this->tokens_core_remain) {
        this->tokens_core_length += 1;
        this->tokens_splited_remain += 1;
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::InitLocalBuffers(
    const MoeTokenUnpermuteTilingData* __restrict tiling_data, GM_ADDR probs, int64_t blockOffset, int64_t blockLength)
{
    int64_t hidden_splited_length_align512 = (this->hidden_splited_length + ALIGN_512 - 1) & ~(ALIGN_512 - 1);
    int64_t block_splited_length = this->tokens_splited_length * this->top_k;
    const int64_t routeRows = groupRouteCast ? ROUTE_GROUP_SIZE : 1;
    const int64_t stages = groupRouteCast ? 1 : tiling_data->buffer_num;
    this->pipe.InitBuffer(tokens_inque, stages, routeRows * hidden_splited_length_align512 * sizeof(T1));
    this->pipe.InitBuffer(indices_inque, 1, block_splited_length * (sizeof(T2)));
    this->pipe.InitBuffer(outque, 2, hidden_splited_length_align512 * sizeof(T1));

    if constexpr (!IsSameType<T1, float>::value) {
        this->pipe.InitBuffer(temp_buffer0, hidden_splited_length_align512 * sizeof(float) + 256);
        this->pipe.InitBuffer(temp_buffer1, routeRows * hidden_splited_length_align512 * sizeof(float));
        this->token_tensor0 = this->temp_buffer0.template Get<float>();
        this->token_tensor1 = this->temp_buffer1.template Get<float>();
    }

    if constexpr (PROBS) {
        this->probsGM.SetGlobalBuffer((__gm__ T3*)probs + blockOffset, blockLength);
        this->pipe.InitBuffer(probs_inque, 1, block_splited_length * (sizeof(T3)));
        if constexpr (!IsSameType<T3, float>::value) {
            this->pipe.InitBuffer(temp_buffer2, block_splited_length * sizeof(float));
            this->probs_tensor = this->temp_buffer2.template Get<float>();
        }
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline int64_t KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CoreElementOffset(
    int64_t elementsPerToken) const
{
    const int64_t blockLength = tokens_core_length * elementsPerToken;
    if (tokens_core_remain > 0 && blockIdx >= tokens_core_remain) {
        return (blockLength + elementsPerToken) * tokens_core_remain + blockLength * (blockIdx - tokens_core_remain);
    }
    return blockLength * blockIdx;
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::Process()
{
    if (blockIdx < 0 || blockIdx >= blockNum) {
        return;
    }
    for (int64_t i = 0; i < this->tokens_splited_num; ++i) {
        CalMultiOutToken(i * this->tokens_splited_length, this->tokens_splited_length);
    }
    // Handle the tail block when tokens_num is not evenly divisible by core count
    if (this->tokens_splited_remain > 0) {
        CalMultiOutToken(this->tokens_splited_num * this->tokens_splited_length, this->tokens_splited_remain);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CalMultiOutToken(
    const int64_t out_offset, const int64_t out_tokens_number)
{
    this->indicesLocal = this->indices_inque.template AllocTensor<T2>();
    int64_t in_offset = out_offset * this->top_k;
    this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T2);
    DataCopyPad(this->indicesLocal, this->indicesGM[in_offset], this->copyParams, this->extParams2);
    this->indices_inque.template EnQue(this->indicesLocal);

    if constexpr (PROBS) {
        LocalTensor<T3> temp_probs_tensor = this->probs_inque.template AllocTensor<T3>();
        this->copyParams.blockLen = out_tokens_number * this->top_k * sizeof(T3);
        DataCopyPad(temp_probs_tensor, this->probsGM[in_offset], this->copyParams, this->extParams3);
        this->probs_inque.template EnQue(temp_probs_tensor);
        temp_probs_tensor = this->probs_inque.template DeQue<T3>();
        if constexpr (!IsSameType<T3, float>::value) {
            Cast(this->probs_tensor, temp_probs_tensor, RoundMode::CAST_NONE, out_tokens_number * this->top_k);
            this->probs_inque.FreeTensor(temp_probs_tensor);
            PipeBarrier<PIPE_V>();
        } else {
            this->probs_tensor = temp_probs_tensor;
        }
    }
    this->indicesLocal = this->indices_inque.template DeQue<T2>();

    for (int64_t out_token_idx = 0; out_token_idx < out_tokens_number; ++out_token_idx) {
        CalSingleOutToken(out_token_idx * this->top_k, out_offset + out_token_idx);
    }
    // Free Tensor
    this->indices_inque.FreeTensor(this->indicesLocal);
    if constexpr (PROBS && IsSameType<T3, float>::value) {
        this->probs_inque.FreeTensor(this->probs_tensor);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CalSingleOutToken(
    const int64_t start_token, const int64_t out_token_idx)
{
    for (int64_t h_index = 0; h_index < this->hidden_splited_num; ++h_index) {
        CalPartOutToken(start_token, h_index, this->hidden_splited_length, out_token_idx);
    }
    // Handle the tail block when a full hidden_size does not fit in one pass
    if (this->hidden_splited_remain > 0) {
        CalPartOutToken(start_token, this->hidden_splited_num, this->hidden_splited_remain, out_token_idx);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CalPartOutToken(
    const int64_t start_token, const int64_t h_index, const int64_t h_length, const int64_t out_token_index)
{
    if constexpr (IsSameType<T1, float>::value) {
        this->token_tensor0 = this->outque.template AllocTensor<T1>();
    }
    int64_t end_token = start_token + this->top_k;
    T2 valid_indices[32];
    float valid_probs[32];
    int32_t valid_cnt = 0;

    // Prefetch up to buffer_num (2) expert outputs asynchronously into tokens_inque
    // so MTE2 GM->UB hides completely behind Vector Cast+Muls+Add without exceeding 192KB UB!
    const int32_t max_prefetch = 2;
    for (int64_t token_index = start_token; token_index < end_token; ++token_index) {
        T2 idx = this->indicesLocal.GetValue(token_index);
        if (idx >= 0 && idx < this->num_out_tokens && valid_cnt < 32) {
            valid_indices[valid_cnt] = idx;
            if constexpr (PROBS) {
                valid_probs[valid_cnt] = this->probs_tensor.GetValue(token_index);
            } else {
                valid_probs[valid_cnt] = 1.0f;
            }
            if (!groupRouteCast && valid_cnt < max_prefetch) {
                CopyTokenIn(idx, h_index, h_length);
            }
            valid_cnt++;
        }
    }

    if (valid_cnt == 0) {
        PipeBarrier<PIPE_V>();
        Duplicate(this->token_tensor0, static_cast<float>(0), h_length);
    } else if (groupRouteCast) {
        AccumulateRouteGroups(valid_indices, valid_probs, valid_cnt, h_length);
    } else {
        CalFirstToken(valid_probs[0], h_length);
        if (max_prefetch < valid_cnt) {
            CopyTokenIn(valid_indices[max_prefetch], h_index, h_length);
        }
        for (int32_t i = 1; i < valid_cnt; ++i) {
            CalToken(valid_probs[i], h_length);
            if (i + max_prefetch < valid_cnt) {
                CopyTokenIn(valid_indices[i + max_prefetch], h_index, h_length);
            }
        }
    }

    // Write out the computed result
    CopyOut(out_token_index, h_index, h_length);
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::AccumulateRouteGroups(const T2* indices,
                                                                                                   const float* weights,
                                                                                                   int32_t count,
                                                                                                   int64_t hLength)
{
    if constexpr (PROBS && USE_AXPY && IsSameType<T1, bfloat16_t>::value) {
        for (int32_t start = 0; start < count; start += ROUTE_GROUP_SIZE) {
            const int32_t rows = min(ROUTE_GROUP_SIZE, count - start);
            LocalTensor<T1> pack = this->tokens_inque.template AllocTensor<T1>();
            for (int32_t row = 0; row < rows; ++row) {
                DataCopy(pack[row * hLength], this->tokensGM[indices[start + row] * hLength], hLength);
            }
            this->tokens_inque.template EnQue(pack);
            pack = this->tokens_inque.template DeQue<T1>();
            // One conversion for up to four BF16 rows, preserving token order.
            PipeBarrier<PIPE_V>();
            Cast(this->token_tensor1, pack, RoundMode::CAST_NONE, rows * hLength);
            this->tokens_inque.FreeTensor(pack);
            for (int32_t row = 0; row < rows; ++row) {
                PipeBarrier<PIPE_V>();
                const LocalTensor<float> src = this->token_tensor1[row * hLength];
                if (start + row == 0) {
                    Muls(this->token_tensor0, src, weights[0], hLength);
                } else {
                    Axpy(this->token_tensor0, src, weights[start + row], hLength);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
template <bool FIRST>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::AccumulateValidToken(T2 tokenIndex,
                                                                                                  int64_t probIndex,
                                                                                                  int64_t hIndex,
                                                                                                  int64_t hLength)
{
    float probsValue = 0;
    if constexpr (PROBS) {
        probsValue = this->probs_tensor.GetValue(probIndex);
    }

    CopyTokenIn(tokenIndex, hIndex, hLength);
    PipeBarrier<PIPE_V>();
    if constexpr (FIRST) {
        CalFirstToken(probsValue, hLength);
    } else {
        CalToken(probsValue, hLength);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CopyTokenIn(const T2 in_token_index,
                                                                                         const int64_t h_index,
                                                                                         const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template AllocTensor<T1>();
    int64_t offset = in_token_index * this->hidden_size + h_index * this->hidden_splited_length;

    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(tokensLocal, this->tokensGM[offset], h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(tokensLocal, this->tokensGM[offset], this->copyParams, this->extParams1);
    }

    this->tokens_inque.template EnQue(tokensLocal);
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CalFirstToken(const float prob_value,
                                                                                           const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor0, tokensLocal, RoundMode::CAST_NONE, h_length);
    } else {
        uint64_t byteAlign32 = (h_length * sizeof(float) + BLOCK_SIZE - 1) & ~(BLOCK_SIZE - 1);
        DataCopy(this->token_tensor0, tokensLocal, byteAlign32 / sizeof(float));
    }

    this->tokens_inque.FreeTensor(tokensLocal);

    if constexpr (PROBS) {
        PipeBarrier<PIPE_V>();
        Muls(this->token_tensor0, this->token_tensor0, prob_value, h_length);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CalToken(const float prob_value,
                                                                                      const int64_t h_length)
{
    LocalTensor<T1> tokensLocal = this->tokens_inque.template DeQue<T1>();

    if constexpr (!IsSameType<T1, float>::value) {
        Cast(this->token_tensor1, tokensLocal, RoundMode::CAST_NONE, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
        if constexpr (PROBS && USE_AXPY) {
            PipeBarrier<PIPE_V>();
            Axpy(this->token_tensor0, this->token_tensor1, prob_value, h_length);
        } else {
            if constexpr (PROBS) {
                PipeBarrier<PIPE_V>();
                Muls(this->token_tensor1, this->token_tensor1, prob_value, h_length);
            }
            PipeBarrier<PIPE_V>();
            Add(this->token_tensor0, this->token_tensor0, this->token_tensor1, h_length);
        }
    } else {
        if constexpr (PROBS) {
            Muls(tokensLocal, tokensLocal, prob_value, h_length);
            PipeBarrier<PIPE_V>();
        }
        Add(this->token_tensor0, this->token_tensor0, tokensLocal, h_length);
        this->tokens_inque.FreeTensor(tokensLocal);
    }
}

template <typename T1, typename T2, typename T3, bool PROBS, bool USE_AXPY>
__aicore__ inline void KernelMoeTokenUnpermute<T1, T2, T3, PROBS, USE_AXPY>::CopyOut(const int64_t out_token_index,
                                                                                     const int64_t h_index,
                                                                                     const int64_t h_length)
{
    LocalTensor<T1> temp_out_tensors;
    if constexpr (!IsSameType<T1, float>::value) {
        temp_out_tensors = this->outque.template AllocTensor<T1>();
        PipeBarrier<PIPE_V>();
        Cast(temp_out_tensors, this->token_tensor0, RoundMode::CAST_RINT, h_length);
    } else {
        temp_out_tensors = this->token_tensor0;
    }

    this->outque.template EnQue<T1>(temp_out_tensors);
    temp_out_tensors = this->outque.template DeQue<T1>();

    int64_t offset = out_token_index * this->hidden_size + h_index * this->hidden_splited_length;
    if (likely((h_length * sizeof(T1)) % BLOCK_SIZE == 0)) {
        DataCopy(this->outGM[offset], temp_out_tensors, h_length);
    } else {
        this->copyParams.blockLen = h_length * sizeof(T1);
        DataCopyPad(this->outGM[offset], temp_out_tensors, this->copyParams);
    }

    this->outque.FreeTensor(temp_out_tensors);
}
#endif // MOE_TOKEN_UNPERMUTE_MC2
