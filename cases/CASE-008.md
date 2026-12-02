# CASE-008: NVIDIA Blackwell (`GB10` / `SM121`) FlashInfer `[b12x]` Unplanned Kernel Eviction & `cuGraphLaunch` Segfault

? [Full Case Registry](../README.md)  
**Verified by:** `@thomaspons` (DGX Spark `SM121` ? `repro_9670.py` run) & `@yibol9768-alt` (cited in Reviewer Notes of `flashinfer-ai/flashinfer#10034`)

- **Upstream Issue:** [`flashinfer-ai/flashinfer#9670`](https://github.com/flashinfer-ai/flashinfer/issues/9670)
- **Upstream Fix PR:** [`flashinfer-ai/flashinfer#10034`](https://github.com/flashinfer-ai/flashinfer/pull/10034) (*"fix(b12x): isolate program eviction to session-owned and job-introduced programs"* — cites `@thomaspons` and `@sbeierle` in **Reviewer Notes**)
- **Related Caller Workarounds:** `vllm-project/vllm#64766`, `vllm-project/vllm#66277` (and related SM120 stack report `vllm-project/vllm#54331`)
- **Target Hardware:** NVIDIA DGX Spark (`GB10`, `SM121`, 48 SMs, 119.7 GiB) & Blackwell `SM120`
- **Pinned Audit State:** `flashinfer` `0.7.4` (`77039051b0be921788dc2784ec41423b558878ec`), `vllm` `0.34.0rc1.dev776+g7c3a9302f`, `torch 2.14.0+cu130`, CUDA `13.2` / Driver `610.43.02`
- **Status:** **CONFIRMED ON BARE METAL (`SM121`) / UPSTREAM FIX PR `#10034` OPEN**

---

## 1. Incident Summary

On NVIDIA DGX Spark (`GB10`, `SM121`), serving `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` via vLLM (`--linear-backend b12x --moe-backend b12x` + DFlash speculative decoding) warms `b12x` kernels at startup (`12` MoE kernel signatures; GEMM row capacities `1, 2, 4, 8, 16, 2048`) and captures CUDA graphs.

When the first chat request arrives (~40-token prompt -> unseen bucket `num_tokens=64`), `b12x` triggers lazy first-use plan preparation (`prepare_default()`), immediately recompiles previously warmed `W4A16FusedMoeKernel`, `W4A16TopKSumKernel`, and `_pack_topk_routes_sort_kernel`, and crashes with **`SIGSEGV` inside `cuGraphLaunch` (`at::cuda::CUDAGraph::replay()`)**.

---

## 2. Static Cross-Layer Root-Cause Audit (Zero-Hardware Prediction)

Inspection of `flashinfer/experimental/b12x/preparation/session.py`, `_lib/program_cache.py`, and `_lib/compile_plan.py` at commit `77039051` identified three structural boundary properties:

1. **Session-Local `keep` vs. Process-Global Eviction:**
   At job completion (`session.py:2220-2225`), `keep` is assembled solely from `self.session._plans`, whereas `evict_unretained(keep)` (`program_cache.py:166-181`) sweeps **all** registered process-wide CuTe caches (`_CACHES`, `_MAPPING_CACHES`) and native Triton caches (`_NATIVE_JITS`). Gating eviction on `autotune=False` alone would patch `prepare_default()` while leaving cross-session eviction open whenever a second explicit `PreparationSession` runs.

2. **Singleton Reuse in `_LAZY_SESSIONS` (Per-Job vs. Per-Session Scope):**
   `_LAZY_SESSIONS[detected.ordinal]` (`session.py:2303-2309`) reuses the same `PreparationSession` instance across subsequent `prepare_default()` calls. Any residency snapshot taken once at session initialization goes stale if external kernels compile between two lazy calls; reclamation must be scoped strictly to programs introduced within the active job/step.

3. **Exact Victim Class — Plan-Bound Retention vs. Unplanned Cache-Only Kernels:**
   The initial bug report suspected both unplanned kernels and plans belonging to other sessions could be unloaded. Static inspection predicted that **plan-bound execution states retain strong references** to their executables (so cross-session `keep` omission alone would not unload them), and that `cuModuleUnload` -> `cuGraphLaunch` `SIGSEGV` specifically requires **unplanned kernels** whose sole live owner is a process cache entry (such as vLLM's `W4A16` fused-MoE CuTe and `_pack_topk_routes_*` Triton kernels).

---

## 3. Standalone Diagnostic Harness & Bare-Metal `SM121` Validation

To test Hypothesis #3 without vLLM, we built a subprocess-isolated diagnostic script (`repro_9670.py`) that prepares `bf16_gemv` in an explicit session (`plan_a`), captures a CUDA graph, triggers either `prepare_default()` (`--mode lazy`) or a second independent session (`--mode second-session`) on a new shape, forces `gc.collect()`, and replays the graph.

`@thomaspons` executed `repro_9670.py` on the unpatched DGX Spark (`GB10`, `SM121`):

```text
===== scenario: lazy =====            (second-session gives the same numbers)
  plan_a: programs ["cute:gemm.bf16_projection.selected"], resident 1, cache_entries 2
  evictions: caller "_run", keep_size 1, plan_a_in_keep false,
             plan_a_entries_before 2, plan_a_entries_after 2, removed_total 0
  plan_a_programs_collected: []
  replay_done: output_matches true, max_abs_diff 0.0
  VERDICT: no eviction of plan A observed
  ```
**Hardware Verdict:**
- Confirmed Point #1 (`plan_a_in_keep = false` in the foreign session's local `keep`).
- Confirmed Hypothesis #3 and narrowed the upstream issue: `_Prepared.retained` (`preparation/types.py`) feeds `retained_program_keys()` into `evict_unretained()`, keeping plan-owned kernels resident across sessions. The actual victims unloaded under captured CUDA graphs are exclusively **kernels compiled outside any preparation plan** (`W4A16FusedMoeKernel`, `W4A16TopKSumKernel`, `_pack_topk_routes_sort_kernel`).
- With job-level pre-existing program preservation patched onto `session.py` on the DGX Spark, vLLM survived **37 first-use preparations** (including `num_tokens=64`) across text and image requests with zero segfaults.

---

## 4. Upstream Fix Resolution (`flashinfer-ai/flashinfer#10034`)

Upstream PR [`flashinfer-ai/flashinfer#10034`](https://github.com/flashinfer-ai/flashinfer/pull/10034) by `@yibol9768-alt` (*Reviewer Notes: "Builds directly on the root-cause analysis and SM121 validation notes shared by @thomaspons and @sbeierle in #9670"*) implements comprehensive ownership isolation (+1,242 / -41 lines across 4 files):

- **Candidate-Scoped Cache & Pre-Hook Triton Discovery (`compile_plan.py`, `program_cache.py`):** Adds `cached_program_keys()`, `triton_cached_program_keys()`, and `_native_triton_jits()` (enumerating live `JITFunction` subclasses and installing the Triton hook before `advance()` takes its first snapshot so pre-hook Triton specializations are never misclassified as job-introduced).
- **Step-Scoped Job Tracking & Isolated Nested Retention (`preparation/session.py`):** Tracks programs loaded strictly within `PreparationJob.advance()` steps alongside session-level `_external_programs` / `_released_programs`, and adds `retain_compiled_programs(isolated=True)` in `PreparationJob._instantiate()` so releasing a plan or rolling back a failed trial never clears an outer caller-owned retention scope.
- **Test Coverage & Measurement Boundaries:** Validated locally on CPU (`13 / 13` eviction-isolation regression tests in `tests/experimental/b12x/preparation/test_program_eviction_isolation.py` and `175` core `b12x` unit tests passing). Includes 1 `SM12x` CUDA-graph end-to-end replay test awaiting maintainer GPU CI execution before merge.

## Update (2026-12-02): Upstream Fix PRs
- Alongside `flashinfer-ai/flashinfer#10034`, reporter `@thomaspons` opened linked PR `flashinfer-ai/flashinfer#10159` (`fix(b12x): a preparation evicts only the programs it loaded itself`), scoping job-end eviction strictly to programs introduced during that preparation job.
