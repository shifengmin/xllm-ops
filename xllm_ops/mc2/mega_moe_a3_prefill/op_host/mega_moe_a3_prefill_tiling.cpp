// Copyright 2026 The xLLM Authors. All Rights Reserved.
#include <cmath>
#include <initializer_list>

#include "../op_kernel/prefill_layout.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
using namespace MegaMoeA3PrefillLayout;

bool HasShape(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
  if (shape.GetDimNum() != dims.size()) return false;
  size_t i = 0;
  for (const auto dim : dims) {
    if (shape.GetDim(i++) != dim) return false;
  }
  return true;
}

bool Describes(const gert::CompileTimeTensorDesc* desc,
               ge::DataType type,
               ge::Format format) {
  return desc != nullptr && desc->GetDataType() == type &&
         ge::GetPrimaryFormat(desc->GetStorageFormat()) == format;
}

bool ValidateExpertLists(gert::TilingContext* context) {
  for (uint32_t input = 4; input < 8; ++input) {
    const bool weight = input < 6;
    for (uint32_t expert = 0; expert < kExperts; ++expert) {
      const auto* tensor = context->GetDynamicInputTensor(input, expert);
      if (tensor == nullptr ||
          !Describes(context->GetDynamicInputDesc(input, expert),
                     weight ? ge::DT_INT8 : ge::DT_UINT64,
                     weight ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND))
        return false;
      const uint32_t k = input == 4 ? kHidden : kFfn;
      if (weight) {
        const auto& shape = tensor->GetOriginShape();
        const auto& nz = tensor->GetStorageShape();
        if (!HasShape(shape, {k, kHidden}) ||
            !(HasShape(nz, {static_cast<int64_t>(k) * kHidden}) ||
              HasShape(nz, {k, kHidden}) ||
              HasShape(nz, {kHidden / 32, k / 16, 16, 32}))) {
          return false;
        }
      } else if (!HasShape(tensor->GetStorageShape(), {kHidden})) {
        return false;
      }
    }
    if (context->GetDynamicInputTensor(input, kExperts) != nullptr)
      return false;
  }
  return true;
}

ge::graphStatus TileMegaMoeA3Prefill(gert::TilingContext* context) {
  const auto* comm = context->GetInputShape(0);
  const auto* x = context->GetInputShape(1);
  const auto* ids = context->GetInputShape(2);
  const auto* probs = context->GetInputShape(3);
  if (comm == nullptr || x == nullptr || ids == nullptr || probs == nullptr ||
      comm->GetStorageShape().GetDimNum() != 1 ||
      comm->GetStorageShape().GetDim(0) < 4 ||
      x->GetStorageShape().GetDimNum() != 2)
    return ge::GRAPH_FAILED;
  const auto rows = x->GetStorageShape().GetDim(0);
  if (rows < 1 || rows > kMaxRows ||
      !HasShape(x->GetStorageShape(), {rows, kHidden}) ||
      !HasShape(ids->GetStorageShape(), {rows, kTopK}) ||
      !HasShape(probs->GetStorageShape(), {rows, kTopK}) ||
      !Describes(context->GetInputDesc(0), ge::DT_INT32, ge::FORMAT_ND) ||
      !Describes(context->GetInputDesc(1), ge::DT_BF16, ge::FORMAT_ND) ||
      !Describes(context->GetInputDesc(2), ge::DT_INT32, ge::FORMAT_ND) ||
      !Describes(context->GetInputDesc(3), ge::DT_FLOAT, ge::FORMAT_ND) ||
      !ValidateExpertLists(context))
    return ge::GRAPH_FAILED;
  const auto* y = context->GetOutputShape(0);
  const auto* counts = context->GetOutputShape(1);
  if (y == nullptr || counts == nullptr ||
      !HasShape(y->GetStorageShape(), {rows, kHidden}) ||
      !HasShape(counts->GetStorageShape(), {kExperts}) ||
      !Describes(context->GetOutputDesc(0), ge::DT_BF16, ge::FORMAT_ND) ||
      !Describes(context->GetOutputDesc(1), ge::DT_INT32, ge::FORMAT_ND)) {
    return ge::GRAPH_FAILED;
  }
  const auto* mask = context->GetOptionalInputShape(8);
  if (mask != nullptr &&
      (!HasShape(mask->GetStorageShape(), {rows}) ||
       !Describes(
           context->GetOptionalInputDesc(8), ge::DT_INT8, ge::FORMAT_ND))) {
    return ge::GRAPH_FAILED;
  }
  const auto* attrs = context->GetAttrs();
  const auto* cclBytes =
      attrs != nullptr ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
  const auto* clamp =
      attrs != nullptr ? attrs->GetAttrPointer<float>(1) : nullptr;
  if (cclBytes == nullptr ||
      *cclBytes < static_cast<int64_t>(2 * MinWindowBytes(rows)) ||
      clamp == nullptr || !std::isfinite(*clamp) || *clamp <= 0 ||
      context->GetPlatformInfo() == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const auto aic = platform.GetCoreNumAic();
  const auto aiv = platform.GetCoreNumAiv();
  if (aic != 24 || aiv != 48) return ge::GRAPH_FAILED;
  auto* data = context->GetTilingData<MegaMoeA3PrefillTilingData>();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (data == nullptr || workspace == nullptr ||
      context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  constexpr uint64_t kRuntimeReserve = 16ULL * 1024 * 1024;
  workspace[0] = kRuntimeReserve +
                 InitWorkspace(*data, static_cast<uint32_t>(rows), *clamp);
  context->SetBlockDim(platform.CalcTschBlockDim(aiv, aic, aiv));
  context->SetTilingKey(0);
  return ge::GRAPH_SUCCESS;
}

struct PrefillCompileInfo {};
ge::graphStatus ParsePrefill(gert::TilingParseContext*) {
  return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(MegaMoeA3Prefill)
    .Tiling(TileMegaMoeA3Prefill)
    .TilingParse<PrefillCompileInfo>(ParsePrefill);
}  // namespace optiling
