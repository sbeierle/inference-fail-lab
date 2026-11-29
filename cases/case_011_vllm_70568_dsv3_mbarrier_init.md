# CASE-011: vLLM `#70568` — `fused_a_gemm_kernel` Warp-Uniform `mbarrier.init` PTX Undefined Behavior

- **Target:** NVIDIA Hopper / Blackwell (`SM90+`, DeepSeek-V3 low-latency QKV-A projection `1–16` tokens)
- **Subsystem:** `csrc/dsv3_fused_a_gemm.cu` (`fused_a_gemm_kernel`), `tests/kernels/test_bf16_skinny_gemm.py`
- **Upstream Links:** Issue `vllm-project/vllm#70568` | Fix PR `vllm-project/vllm#70651` (Sibling: `NVIDIA/TensorRT-LLM#22997`)
- **Status:** Upstream Fix PR `#70651` Open (Awaiting Maintainer Review / CI)

## 1. Cross-Layer Root Cause
1. **SIMT Execution Contract (Layer 7):** In `csrc/dsv3_fused_a_gemm.cu:628-630`, `warp_idx` is warp-uniform (`__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`). Guarding `initialize_barrier(...)` solely with `if (warp_idx == 4)` caused all 32 lanes (`t128..t159`) to execute `mbarrier.init.shared::cta.b64` concurrently on the same shared-memory barrier addresses.
2. **PTX ISA & Shared Memory Contract (Layer 4/8):** Per PTX ISA §9.7.13.15.9, executing `mbarrier.init` on an already-initialized live `mbarrier` object without prior `mbarrier.inval` is undefined behavior and triggers write-write conflict reports in PTX/shared-memory race checkers (Volta) prior to `__syncthreads()` at line 638.

## 2. Fix & Verification Boundaries (`vllm#70651`)
- **Minimal Fix:** Restricted barrier initialization to lane 0 (`if (warp_idx == 4 && threadIdx.x % 32 == 0)`), matching single-elected-thread `mbarrier` initialization semantics while preserving CTA-scope `__syncthreads()` ordering (`line 638`).
- **Evidence Boundary:** Static source and PTX-rule audit against `upstream/main` (confirmed lines 632 and 634 are the sole `initialize_barrier` call sites in `csrc/dsv3_fused_a_gemm.cu`); runtime SM90+ execution (`test_dsv3_selected_shapes`, `test_selected_kernels_cuda_graph_capture`) delegated to upstream GPU CI.
