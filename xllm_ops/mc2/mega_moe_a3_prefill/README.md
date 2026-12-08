# MegaMoeA3Prefill

`MegaMoeA3Prefill` is a native xllm-ops operator for single-node Ascend A3 W8A8 prefill. The native `custom_xllm_math` vendor exports `aclnnMegaMoeA3PrefillGetWorkspaceSize` and `aclnnMegaMoeA3Prefill`. It does not wrap or replace CANN `MegaMoe` and has no general-purpose fallback.

## Launch contract

All 16 ranks must submit the same sequence of calls, with the **same physical `M` on every rank for a call** (`1 <= M <= 4096`). Use one HCCS-connected A3 node (24 AIC and 48 AIV per rank). An empty rank still participates with an all-zero active mask. Do not use the same communication window concurrently from different streams/operators. Keep the HCCL resources, tensors and workspace alive until the launch completes.

| Argument | Contract |
| --- | --- |
| `context` | Contiguous INT32 ND tensor containing the CANN `Mc2MoeContext` KFC prefix. It must reference a live EP16 AIV all-to-all context with valid peer `winIn` mappings on this node. This is not a group name or an arbitrary tensor. |
| `x`, `y` | BF16 ND `[M, 4096]`. |
| `topkIds`, `topkWeights` | INT32 and FP32 ND `[M, 8]`. Global expert IDs for active rows are in `[0, 288)`; local experts are contiguous in EP rank order. Original route order is preserved. |
| `weight1`, `weight2` | Exactly 18 INT8 FRACTAL_NZ tensors each, logical `[4096, 4096]` and `[2048, 4096]`, respectively. The operator does not transpose or repack weights. |
| `weightScales1`, `weightScales2` | Exactly 18 UINT64 ND `[4096]` tensors each containing the per-channel scale encoding for Ascend Fixpipe. |
| `xActiveMask` | Optional INT8 ND `[M]`, 0 for inactive and 1 for active. Inactive output rows are zero. |
| `expertTokenNums` | INT32 ND `[18]`, number of active routes received for each local expert. |
| `cclBufferSize` | Total symmetric HCCL buffer size (`winIn + winOut`) in bytes. At `M=4096` the minimum `winIn` is 430,579,712 bytes; provision a 512 MiB `winIn` (1 GiB total) for the full range. This memory is separate from ACLNN workspace. |
| `swigluClamp` | Finite positive SwiGLU clamp (the U8 fixture uses `10.0`). |

The source uses the U8 four-bank schedule: 2,048 route rows per bank, 1,024 source tokens per peer slot, and 23 compact rows per Pull batch. Cube pipelines GMM1/GMM2 while Vector runs Pull, SwiGLU, and Push. The rank barriers publish the source and result data and prevent reuse until the previous call retires. Fused unpermute accumulates FP32 route contributions in original order and casts back to BF16.

## Build and test

From `xllm_ops/`, with the repository's Catlass submodule initialized and CANN sourced:

```sh
bash build.sh --pkg --soc=ascend910_93 --ops=mega_moe_a3_prefill -O3
c++ -std=c++17 -Wall -Wextra -Werror mc2/mega_moe_a3_prefill/tests/prefill_layout_test.cpp -o /tmp/prefill_layout_test
/tmp/prefill_layout_test
```

Install into an isolated directory, source the vendor's `bin/set_env.bash`, and set `MEGAMOE_PREFILL_OPAPI` to its `op_api/lib/libcust_opapi.so`. On a node with all 16 dies idle, run the hardware smoke test with the matching CANN/torch_npu environment:

```sh
torchrun --nnodes=1 --nproc_per_node=16 --master_addr=127.0.0.1 \
  --master_port=29746 mc2/mega_moe_a3_prefill/tests/test_mega_moe_a3_prefill.py
```

The smoke test uses sparse deterministic weights, an independent count oracle, an empty rank, an insufficient-capacity rejection and a change in physical `M` across calls. It is not the randomized same-input bit-exact qualification or a performance benchmark.

## Provenance

The device implementation was adapted from the sealed U8 experiment (`unified-prefill-u8-pull-batch23`, implementation SHA-256 `cad894bd12e2135b496615b3a03ce9d40791bcaeb7a957a371430baedc4c1b6f`) on CANN ops-transformer `814116886e54f04053f8870a400dfd31c46bf53c`. The device-side CANN notices and license are retained. The native operator uses the xllm-ops Catlass pin; timings for the old installer do not characterize the new binary.
