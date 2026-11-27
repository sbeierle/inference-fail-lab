# CASE-008: NVIDIA Blackwell (`GB10` / `SM121`) FlashInfer `[b12x]` Unplanned Kernel Eviction & `cuGraphLaunch` Segfault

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
