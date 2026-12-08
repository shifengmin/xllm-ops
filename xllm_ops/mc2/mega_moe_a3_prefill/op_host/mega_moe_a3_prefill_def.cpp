// Copyright 2026 The xLLM Authors. All Rights Reserved.
#include "register/op_def_registry.h"

namespace ops {
class MegaMoeA3Prefill : public OpDef {
 public:
  explicit MegaMoeA3Prefill(const char* name) : OpDef(name) {
    this->Input("context")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("topkIds")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Input("topkWeights")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND});
    this->Input("weight1")
        .ParamType(DYNAMIC)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_FRACTAL_NZ});
    this->Input("weight2")
        .ParamType(DYNAMIC)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_FRACTAL_NZ});
    this->Input("weightScales1")
        .ParamType(DYNAMIC)
        .DataType({ge::DT_UINT64})
        .Format({ge::FORMAT_ND});
    this->Input("weightScales2")
        .ParamType(DYNAMIC)
        .DataType({ge::DT_UINT64})
        .Format({ge::FORMAT_ND});
    this->Input("xActiveMask")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT8})
        .Format({ge::FORMAT_ND});
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Output("expertTokenNums")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Attr("cclBufferSize").AttrType(REQUIRED).Int();
    this->Attr("swigluClamp").AttrType(REQUIRED).Float();
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
        .ExtendCfgInfo("prebuildPattern.value", "Opaque")
        .ExtendCfgInfo("jitCompile.flag", "static_false")
        .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");
    this->AICore().AddConfig("ascend910_93", config);
  }
};
OP_ADD(MegaMoeA3Prefill);
}  // namespace ops
