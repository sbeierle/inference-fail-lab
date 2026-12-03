# CASE-017: vLLM `#53748` — Triton Decode Attention `num_stages=2` Shared-Memory Overflow (`102,400 > 101,376 B`) on `< 128 KiB` GPUs (`SM120` / `SM89`)

- **Upstream Issue:** [`vllm-project/vllm#53748`](https://github.com/vllm-project/vllm/issues/53748) (Analytics & CPU/Mock Harness; no upstream PR submitted per lab analytics-first policy)
- **Layer / Subsystem:** Attention Kernels & AOT Triton Warmup (`vllm/v1/attention/ops/triton_decode_attention.py`, `vllm/model_executor/warmup/jit_warmup_triton_helper.py`)

## Symptom & Root Cause

On consumer/workstation NVIDIA GPUs whose opt-in per-block shared memory is capped at **`101,376` bytes (`99 KiB`)** (such as Blackwell `GB10` / `RTX 5090` `sm_120` and Ada `RTX 4090` `sm_89`, unlike datacenter `H100`/`B200` parts with `~227 KiB`), MLA decode with `Lk=576` (`BLOCK_DMODEL=512, BLOCK_DPE=64`) and `fp8` KV cache fails on the first token with:
`triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376`.

Cross-path audit of `triton_decode_attention.py` and `jit_warmup_triton_helper.py` uncovered three systemic gaps beyond the single `BLOCK_DMODEL >= 1024` check reported in `#53748`:
1. **Unprotected Launch Paths:** While `_decode_grouped_att_m_fwd` had a narrow `BLOCK_DMODEL >= 1024` guard (missing MLA's `512 + 64` tile), both `_decode_att_m_fwd` (MHA / `kv_group_num == 1`) and `decode_attention_fwd_normal` (non-split decode) unconditionally passed `num_stages=2` on non-HIP devices.
2. **AOT Warmup Bypass (`jit_warmup_triton_helper.py`):** During ahead-of-time kernel warmup, `JITFunction.warmup()` compiles PTX/CUBIN and populates `CompiledKernel.metadata.shared` *without* launching the kernel (deferring `cuFuncSetAttribute(..., MAX_DYNAMIC_SHARED_SIZE_BYTES)` until `_init_handles()` at first launch). Thus, `OutOfResources` is not raised during warmup unless `ck.metadata.shared > max_shared_mem` is explicitly checked (including draining `AsyncCompileMode` futures).
3. **Cache Key Coupling:** A shared-memory fallback cache keyed only on `(kernel, device_index)` would poison smaller tiles on the same GPU; keys must include non-tensor tile `kwargs`, tensor `dtypes`, and device opt-in shared-memory limits.

## Verification & Measurement Boundary

- **Deterministic CPU/Mock Verification (`3/3` passed):** Verified runtime `OutOfResources` fallback (`num_stages=2 -> 1`) and tile-specific caching across all three decode kernels (`_fwd_kernel_stage1`, `_fwd_grouped_kernel_stage1`, `_fwd_kernel_stage2`) plus AOT `ck.metadata.shared` overflow detection in `jit_warmup_triton_helper.py`.
- **Unmeasured:** Bare-metal `sm_120` / `sm_89` CUDA Graph capture and end-to-end `smem_probe.py` byte measurements across MHA/MLA `fp8`/`bf16` configurations have not yet been executed on physical GPU hardware.
- Standalone CPU/Mock harness: [`harness/repro_53748_triton_decode_smem.py`](../harness/repro_53748_triton_decode_smem.py).
