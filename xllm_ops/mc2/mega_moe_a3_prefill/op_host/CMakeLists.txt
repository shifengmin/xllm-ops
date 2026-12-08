# Copyright 2026 The xLLM Authors. All Rights Reserved.
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE mega_moe_a3_prefill_def.cpp)
endif()
add_ops_compile_options(
    OP_NAME MegaMoeA3Prefill
    COMPUTE_UNIT ascend910_9391
    OPTIONS --cce-auto-sync=on -DCATLASS_ARCH=2201 -DMEGAMOE_REUSE_L1_B=1
            -DMEGAMOE_SWIGLU_ROW_PREFETCH=1
            -I${CMAKE_SOURCE_DIR}/../third_party/catlass/include
)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE mega_moe_a3_prefill ACLNNTYPE aclnn)
    set(PREFILL_IMPL_DIR ${IMPL_INSTALL_DIR}/ascendc/mega_moe_a3_prefill)
    install(FILES ../LICENSE DESTINATION ${PREFILL_IMPL_DIR})
    install(DIRECTORY ../op_kernel/ DESTINATION ${PREFILL_IMPL_DIR}
            FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h" PATTERN "*.inc")
endif()
