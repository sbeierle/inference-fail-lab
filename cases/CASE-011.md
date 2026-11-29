# 🔍 CASE-011: vLLM `#70568` — `fused_a_gemm_kernel` Warp-Uniform `mbarrier.init` PTX Undefined Behavior

- **Target:** NVIDIA Hopper / Blackwell (`SM90+`, DeepSeek-V3 low-latency QKV-A projection `1–16` tokens)
- **Subsystem:** `csrc/dsv3_fused_a_gemm.cu` (`fused_a_gemm_kernel`), `tests/kernels/test_bf16_skinny_gemm.py`
- **Upstream Links:** Issue `vllm-project/vllm#70568` | Fix PR `vllm-project/vllm#70651` (Sibling: `NVIDIA/TensorRT-LLM#22997`)
- **Status:** 🟡 Upstream Fix PR `#70651` Open (Static PTX Audit; awaiting GPU CI)

## 1. Cross-Layer Root Cause
1. **SIMT Execution Contract (Layer 7):** In `csrc/dsv3_fused_a_gemm.cu:628-630`, `warp_idx` is warp-uniform (`__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`). Guarding `initialize_barrier(...)` solely with `if (warp_idx == 4)` caused all 32 lanes (`t128..t159`) to execute `mbarrier.init.shared::cta.b64` concurrently on the same shared-memory barrier addresses.
2. **PTX ISA & Shared Memory Contract (Layer 4/8):** Per PTX ISA §9.7.13.15.9, executing `mbarrier.init` on an already-initialized live `mbarrier` object without prior `mbarrier.inval` is undefined behavior and triggers write-write conflict reports in shared-memory race checkers prior to `__syncthreads()`.

## 2. Fix & Verification Boundaries (`vllm#70651`)
- **Minimal Fix:** Restricted barrier initialization to lane 0 (`if (warp_idx == 4 && threadIdx.x % 32 == 0)`), preserving CTA-scope `__syncthreads()` ordering.
- **Evidence Boundary:** Static source and PTX ISA audit against `upstream/main`; runtime `SM90+` execution delegated to upstream GPU CI.
