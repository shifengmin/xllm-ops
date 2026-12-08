# A3 MegaMoE prefill — U8 experimental checkpoint

This is the exact source delta for the U8 checkpoint (`unified-prefill-u8-pull-batch23`) on the pinned `ops-transformer` revision `814116886e54f04053f8870a400dfd31c46bf53c`. The patch contains both host tiling and device changes. It is opt-in and is **not** applied by the default xllm-ops build. The upstream submodule reference does not change. Do not apply to a different revision or mix the resulting device kernel with a stock host tiler.

## Scope and evidence

- Ascend910_93 (A3), EP16 / 18 experts per rank, TopK8, H4096 / FFN2048, W8A8 → BF16 with FP32 route weights. W1 and W2 are INT8 FRACTAL_NZ. The unified schedule covers its supported shapes without a load- or route-distribution gate. Preserve the 1024-token PeerMem slots, original FP32 route order, DMA completion and cross-rank retirement. Empty source ranks still participate and can receive expert work.
- U8 uses four disjoint local workspace banks with Pull lookahead and interleaved GMM1/GMM2; it raises the Pull batch to 23 compact rows. The four-slot case was measured with a 512 MiB HCCL buffer per segment (declared 1 GiB total); do not bypass the declared or actual window checks. The complete receive budget and matching host/device vendor must be used on every rank.
- In one isolated, uninstrumented 16-rank DP4–TP4–EP16 + TP-SP A/B (physical M=4096 at full load; 41 calls per mode), full-load worst-rank p50 was 6.12300 → **4.787360191345215 ms**, and U8 critical p95 was 4.87644 ms. All 13 cases passed bit-exact output, count, padding and repeatability checks and improved over their paired baselines. This is not a service TTFT result. Independent same-bundle repeat and broader shape/PMU validation remain open; **4.5 ms is not met**. No production deployment.
- Historical uninstrumented installer SHA-256: `4f7a511ddf9721555a3db55c48027e8acd2b6bf45fde3d1e8831875f33eedefb`. This commit contains source, build flags and hashes only; no installers, model data, internal paths or raw measurements. A rebuild is not assumed to produce the same binary hash. U9, U10 and tracing builds are not included.

## Reproduce the build inputs

From the xllm-ops repository root, with an existing clean pinned `ops-transformer` submodule checkout (or an independent checkout at the same commit):

```bash
root=$(pwd -P)
u8="$root/third_party/patches/ops-transformer/megamoe-a3-prefill-u8"
ops="$root/third_party/ops-transformer"
bash "$u8/apply.sh" "$ops"
```

The wrapper checks the revision and clean status before applying, and verifies all 11 resulting source files against [SHA256SUMS](SHA256SUMS). Apply in a disposable test checkout; it deliberately leaves the source changes unstaged. To build in a CANN 9.0 environment that already has the normal toolchain and build prerequisites installed:

```bash
(
    set -a
    source "$u8/build.env"
    set +a
    export MEGAMOE_GM_TRACE=0 MEGAMOE_STAGE_TRACE=0 MEGAMOE_CUBE_HANDOFF_TRACE=0
    cd "$ops"
    bash build.sh --pkg --soc=ascend910_93 --vendor_name=custom --ops=mega_moe -j64 -O3
)
```

This command builds but does not install the vendor package. Test in an isolated environment, using the same package across the EP group.

## Third-party license

The ops-transformer patch retains the source's existing notices and is distributed under the [CANN Open Software License Agreement Version 2.0](LICENSE), not relicensed under the xllm-ops root license.
