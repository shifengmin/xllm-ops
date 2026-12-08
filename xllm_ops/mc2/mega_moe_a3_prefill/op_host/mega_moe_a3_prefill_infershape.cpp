// Copyright 2026 The xLLM Authors. All Rights Reserved.
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeMegaMoeA3Prefill(
    gert::InferShapeContext* context) {
  const auto* x = context->GetInputShape(1);
  auto* y = context->GetOutputShape(0);
  auto* counts = context->GetOutputShape(1);
  if (x == nullptr || y == nullptr || counts == nullptr ||
      x->GetDimNum() != 2) {
    return ge::GRAPH_FAILED;
  }
  *y = *x;
  counts->SetDimNum(1);
  counts->SetDim(0, 18);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtypeMegaMoeA3Prefill(
    gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  context->SetOutputDataType(1, ge::DT_INT32);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaMoeA3Prefill)
    .InferShape(InferShapeMegaMoeA3Prefill)
    .InferDataType(InferDtypeMegaMoeA3Prefill);
}  // namespace ops
