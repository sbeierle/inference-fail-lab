# CASE-017: vLLM `#53748` — Triton MLA decode with fp8 KV cache overflows per-block shared memory (`102,400 > 101,376 B`) on `sm_89` / `sm_120` / `sm_121`

* **Upstream issues:** `vllm-project/vllm#53748`, `#60172` (related: PR `#54013`; upstream strict xfail in `test_decode_attention_mla_tensor_descriptor` referencing both)
* **Layer / subsystem:** Attention kernels — `vllm/v1/attention/ops/triton_decode_attention.py`, `vllm/model_executor/warmup/jit_warmup_triton_helper.py`
* **Status:** GPU-verified at kernel and upstream-test-suite level on RTX 4090 (`sm_89`). No upstream PR submitted (lab analytics-first policy).
* **Lab patch:** `harness/case017_triton_smem_universal.patch` — local branch `fix/triton-decode-universal-smem-fallback`, commit `a4da6a8` on base `49f0609`. GPU measurements were taken with the kernel code of the first commit (`2ece65e`); `a4da6a8` differs from it only in the test file (xfail removal, lint).

## Symptom

On GPUs with an opt-in per-block shared-memory limit of `101,376 B` (99 KiB), MLA decode with `Lk=576` (`BLOCK_DMODEL=512`, `BLOCK_DPE=64`) and an **fp8 KV cache** fails on the first decode step:

```
triton.runtime.errors.OutOfResources: out of resource: shared memory,
Required: 102400, Hardware limit: 101376
```

Affected device classes (opt-in limit `101,376 B`):

| Device | Arch | Source |
|---|---|---|
| NVIDIA GB10 (DGX Spark) | `sm_121` | upstream report (bojiang3) |
| RTX PRO 6000 Blackwell / RTX 5090 class | `sm_120` | upstream report (jahnclawdmonet) |
| RTX 4090 | `sm_89` | **this lab, measured** |
| L4, L40S | `sm_89` | upstream test comment (not measured here) |

Datacenter parts (H100/B200, ~227 KiB) are not affected by this limit.

## Root cause (narrowed by measurement)

The only failing launch is `_fwd_grouped_kernel_stage1` (grouped / MLA path) with `num_stages=2` and fp8 KV. The existing guard in `_decode_grouped_att_m_fwd` only lowers `num_stages` for `BLOCK_DMODEL >= 1024`, which the MLA tile (`512 + 64`) never reaches.

## Measurements — RTX 4090 (`sm_89`), compiled-kernel `metadata.shared`

Environment: vLLM `49f0609` (`0.35.0rc1.dev68`, precompiled), torch `2.14.0+cu130`, Triton `3.8.0`, `shared_memory_per_block_optin = 101,376 B`.

| Case | Kernel | A: unpatched (`49f0609`) | B: patched (`2ece65e` kernel code) |
|---|---|---|---|
| MLA `Lk=576/Lv=512`, fp8 KV | `_fwd_grouped_kernel_stage1` | **OutOfResources** (`required=102,400`) | OK, `num_stages=1`, `83,968 B` |
| MLA `Lk=576/Lv=512`, bf16 KV (control) | `_fwd_grouped_kernel_stage1` | OK, `num_stages=2`, `56,320 B` | OK, `num_stages=2`, `56,320 B` (unchanged) |
| MHA `D=512`, fp8 KV, `H_Q=H_KV=8` | `_fwd_kernel_stage1` | OK, `num_stages=2`, `2,048 B` | unchanged |
| MHA `D=128`, bf16 KV (sanity) | `_fwd_kernel_stage1` | OK, `num_stages=2`, `1,024 B` | unchanged |

CUDA graph capture + replay after eager warmup: `max|diff| = 0` for all passing cases.

Cross-architecture comparison:

* fp8 values (`102,400` at 2 stages, `83,968` at 1 stage) are identical on `sm_89` (Triton 3.8.0) and on `sm_121` / `sm_120` (Triton 3.7.x, upstream reports).
* bf16 at 2 stages differs: `56,320 B` on `sm_89` vs. `63,488 B` on `sm_121`. Both fit comfortably.
* Why an fp8 pipeline stage costs ~18 KB vs. a few KB for bf16 has **not** been measured (hypothesis only: dequantisation staging).

## Correctness — upstream test suite on RTX 4090

`tests/kernels/attention/test_triton_decode_attention.py`, patched kernel code (`2ece65e`), upstream xfail marker still present:

* Default run: `140 passed, 147 skipped, 5 failed`. All 5 failures are `XPASS(strict)` on the upstream xfail marker for `#53748` in `test_decode_attention_mla_tensor_descriptor` (fp8 MLA 576 variants), i.e. the cases upstream expects to fail now pass against the test's reference.
* With `--runxfail` (marker ignored): **`145 passed, 147 skipped, 0 failed`**.
* State after marker removal (`a4da6a8`): **not run on GPU.** Expected to equal the `--runxfail` result, since only the marker, an unused import and an unused fixture were removed (inference, not measurement).
* 147 skips: variants not applicable to this device (not individually audited).

## Revision of earlier claims

| Earlier claim | Status |
|---|---|
| 1. `_decode_att_m_fwd` and `decode_attention_fwd_normal` are unprotected with `num_stages=2` | **Refuted for tested configs.** The non-grouped stage-1 kernel uses ~1–2 KB shared memory; `num_stages=2` is harmless there. |
| 2. AOT warmup (`JITFunction.warmup`) does not raise `OutOfResources`; needs an explicit `metadata.shared` check | **Unmeasured on GPU.** The verified fallback fired on the runtime launch path. CPU/mock coverage only. |
| 3. Fallback cache must be keyed on tile, dtype and device limit | **Unmeasured on GPU.** The probe cleared the cache per case; passing bf16 tests don't prove `num_stages=2` was kept. |

## Delta to upstream PR `#54013`


## Open items

* ~~Remove the upstream `#53748` xfail marks~~ — done in `a4da6a8` (marker block, unused `triton` import and `request` fixture removed; behaviour verified beforehand via `--runxfail`).
* Re-run the test file on GPU at `a4da6a8` (no `--runxfail`) to close the inference above.
* Datacenter GPU (`sm_90` H100, `sm_100` B200, `sm_103` B300): confirm the fallback never fires and `num_stages=2` is kept.
* End-to-end: `vllm serve deepseek-ai/DeepSeek-V2-Lite-Chat --kv-cache-dtype fp8` on `sm_89`.
* Decode latency cost of `num_stages=1` vs. `2`: not measured.
* GPU verification of claims 2 and 3.

## Artefacts (lab-internal, `harness/` is not published)

* GPU log: `harness/case017_gpu_rtx4090.log`
* Probe: `/tmp/smem_probe.py` (hooks `JITFunction.run`, reads `CompiledKernel.metadata.shared`)
* CPU/mock harness: `harness/repro_53748_triton_decode_smem.py`

## Status & Upstream Resolution

- **Status:** `CLOSED — Upstream Consolidated`
- **Upstream Issue:** `vllm-project/vllm#53748` (revived from `stale` via `sm_89` cross-architecture telemetry)
- **Active Upstream Fix PR:** `vllm-project/vllm#54013` (`bojiang3` — dtype/smem-aware `num_stages` guard)
- **Superseded Duplicate PR:** `vllm-project/vllm#61068` (`hikaru0706` — runtime `OutOfResources` fallback on `sm_120` RTX 5070; closed as duplicate of `#54013` after consolidating test runs)
- **CI Reference:** `91346e7` (`afierka-intel` — 5 `xfail` cases in `test_decode_attention_mla_tensor_descriptor` verified as `XPASS` under `num_stages=1`)

### Cross-Architecture Root-Cause Summary

| Architecture / GPU | `shared_memory_per_block_optin` | `fp8` (`num_stages=2`) | `fp8` (`num_stages=1`) | `bf16` (`num_stages=2`) |
| :--- | :--- | :--- | :--- | :--- |
| **Ada (`sm_89`, RTX 4090)** | `101,376 B` | `102,400 B` (Fail) | `83,968 B` (`max\|diff\|=0`) | `56,320 B` (Pass) |
| **Blackwell (`sm_120`, RTX PRO 6000 / 5070)** | `101,376 B` | `102,400 B` (Fail) | `83,968 B` (Pass) | `63,488 B` (Pass) |
| **Blackwell (`sm_121`, DGX Spark GB10)** | `101,376 B` | `102,400 B` (Fail) | `83,968 B` (Pass) | `63,488 B` (Pass) |

- **Takeaway:** The `1,024 B` shared-memory overflow in `_decode_grouped_att_m_fwd` is strictly triggered by `TRITON_MLA` (`Lk=576`, `BLOCK_DMODEL=512`, `BLOCK_DPE=64`) combined with `--kv-cache-dtype fp8` on `101,376 B` opt-in smem GPUs. A blanket `or is_mla` guard would unnecessarily degrade `bf16` MLA decode (`num_stages=2` fits with over `37 KB` margin).
- **Operator Mitigation (until `#54013` lands in a release):** Either keep `--kv-cache-dtype auto` (`bf16`) on `sm_89`/`sm_120`/`sm_121`, or restrict `num_stages = 1` in `vllm/v1/attention/ops/triton_decode_attention.py` specifically to the `is_mla` + `fp8` KV cache path.
