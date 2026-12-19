# 🔬 Inference Fail-Lab

![Cases](https://img.shields.io/badge/Cases-17_Documented-2ea44f?style=flat-square)
![Harnesses](https://img.shields.io/badge/Repro_Harnesses-9_Runnable-2ea44f?style=flat-square)
![Verified](https://img.shields.io/badge/Root_Causes_Verified-15%2F17-2ea44f?style=flat-square)
![Focus](https://img.shields.io/badge/Focus-Runtime_Analytics_%26_Harnesses-2ea44f?style=flat-square)
![Stacks](https://img.shields.io/badge/Stacks-CUDA_Blackwell%2FHopper_%7C_ROCm_CDNA%2FRDNA-2ea44f?style=flat-square)

Edge-case verification, failure telemetry, and kernel-level checks across the LLM inference stack — from API gateways (LiteLLM) down to serving engines and GPU kernels (vLLM, SGLang, TensorRT-LLM, FlashInfer). Including the cases that turned out to be our own mistakes.

## ⚡ What is the Inference Fail-Lab?

Modern LLM serving engines sit between dynamic scheduling (Paged Attention, Chunked Prefill, GQA) and accelerator hardware (NVIDIA CUDA, AMD ROCm). When these layers collide, they rarely fail with a clear error. Typical outcomes:
1. **Silent wrong output:** attention results are off, nothing crashes.
2. **Compiler aborts:** JIT kernels refuse to compile for unusual shapes.
3. **Memory faults and deadlocks.**

The lab reproduces such cases on bare-metal hardware and compares against an FP32 PyTorch reference. Every entry states what was measured, what was not, and under which versions.

## 📏 Ground rules (learned the hard way, see CASE-003)

1. **Record the exact state:** engine/kernel commit and git status (local patches), ROCm / CUDA / PyTorch / Triton versions.
2. **Mirror the real caller.** Call the launcher, or copy every launcher parameter (tile sizes, padded dims, grid, cache layout). A kernel called with different arguments is a different experiment.
3. **Every harness needs a positive control:** a case that is known to fail must fail, and a deliberately corrupted input must be flagged.
4. **Compare against FP32 with an explicit tolerance.** Say `"within tolerance"`, never `"bit-identical"` unless it is.
5. **Unmeasured claims are labelled as such.**

---

## 📋 Cases Registry

| Case | Target | Subsystem | What was observed | Status |
|---|---|---|---|---|
| [**CASE-019**](cases/CASE-019.md) | NVIDIA Blackwell (`SM100` / `SM103`, `mega_mhc.py`) | FlashInfer `[CAKE]` `MegaMHCPlan` (`split_barriers` / `launch_epochs`), issue `#10436` -> PR `#10498` | **Shared `split_barriers` with Separate `launch_epochs` (PR `#10498`):** Traced `315/320` silent wrong rows on alternating B300 plans to unguarded `split_barriers` sharing across independent `launch_epochs` counters (both starting at epoch `0`, colliding on barrier stamp `(0 + 1) * 128`); added `_claim_split_barriers` weakref storage/epoch-pairing guard + whole-storage check and updated docstrings (`3/3` Linux CPU tests + `ruff` verified; `SM100`/`SM103` CI pending). | 🟡 PR `#10498` Open (awaiting maintainer review) |
| [**CASE-018**](cases/CASE-018.md) | NVIDIA CUDA (`flashinfer/cascade.py`, `csrc/cascade.cu`) | FlashInfer `merge_state_in_place`, issue `#10455` -> PR `#10489` | **Silent `mutates_args` Drop & Strided `mask` Read (PR `#10489`):** Traced lost in-place `s` updates for `float16`/`bfloat16` to unconditional `s = s.to(torch.float32)` allocating a discarded copy despite `mutates_args=("v", "s")`, plus unchecked `uint8_t*` byte-stride reads on strided/wider `mask` tensors in `csrc/cascade.cu`; enforced `float32` `s` and contiguous 1-byte `bool`/`uint8` `mask` guards in Python and C++, verified `8/8` on CPU (`ruff` + CodeRabbit `0` issues). | 🟡 PR `#10489` Open (awaiting maintainer review) |
| [**CASE-017**](cases/CASE-017.md) | NVIDIA Ada / Blackwell (`sm_89` RTX 4090 measured; `sm_120`, `sm_121`) | vLLM `TRITON_MLA` FP8 KV Cache (`triton_decode_attention.py`), issue `#53748` | **Shared-Memory Overflow (`102,400 B` > `101,376 B`, GPU A/B Verified on RTX 4090):** Reproduced `OutOfResources` on `_fwd_grouped_kernel_stage1` and verified `num_stages=1` fallback (`83,968 B`, CUDA-Graph `max|diff|=0`, measured with lab patch `2ece65e`); tracked upstream via `#54013` (`#61068` closed 2026-12-08). | 🟢 GPU A/B Verified (`sm_89`) · Upstream `#54013` Open (`#61068` closed) |
| [**CASE-016**](cases/CASE-016.md) | Disaggregated P/D (RTX 4090 / Hybrid GDN) | vLLM `MooncakeConnector` + `mamba_utils.py`, issue `#71281` | **One-Sided MTP Hybrid GDN Conv-State Byte Mismatch (`528` vs. `544`):** Proved `Qwen/Qwen3.5-4B` derives `528 * 4096` (`2,162,688 B`, `num_spec=0`) vs. `544 * 4096` (`2,228,224 B`, `num_spec=4`) from GDN conv-state `(8192, 3+n)`; confirmed downstream and adopted in upstream PRs `#71336` & `#71467`. | 🟢 Root Cause Confirmed -> Upstream `#71336` / `#71467` |
| [**CASE-015**](cases/CASE-015.md) | OpenTelemetry gRPC Collector (CPU / Network) | vLLM `vllm/tracing/otel.py` (`get_span_exporter`), issue `#71292` | **OTLP gRPC Hardcoded `insecure=True` Override (PR `#71294` @ `be3c23a`):** Delegated TLS/insecure selection to the OpenTelemetry SDK while preserving plaintext defaults for `host:port`, `grpc://`, and `dns:///` (`15/15` unit tests passed; `5/15` failed against `origin/main`). | 🟢 PR `#71294` Open (15/15 A/B Verified, `be3c23a` addressed review) |
| [**CASE-014**](cases/CASE-014.md) | Benchmarking / Trace Replay (CPU) | NVIDIA TensorRT-LLM `trace_replay/metrics.py`, issue `#23077` | **Steady-State Window End in Completion Order (PR `#23140`):** Fixed `compute_steady_state_window` to select `end_s` from `sorted(session_end_offset_s)[n_sessions - excl_count]` instead of admission rank (`10.0s -> 4.0s` on out-of-order jobs); approved by NVIDIA collaborator (`3/3` passed). | 🟢 Approved by Maintainer (PR `#23140` Open; Ruff fix pushed) |
| [**CASE-013**](cases/CASE-013.md) | OpenRouter API Gateway (CPU / HTTP) | LiteLLM `openrouter/image_generation` & `image_edit`, issue `#55498` | **Dedicated Image-Only Routing & `input_references` Contract (PR `#55509`):** Inverted routing so all 57 OpenRouter image-only models target `POST /api/v1/images` by default; proved `/images/edits` returns `404` vs. `401` on `/images`, implemented `input_references` edit schema per `openapi.json`, verified `107/107` unit tests + `respx` E2E dry run. | 🟢 Issue `#55498` Closed (PR `#55509` closed unmerged) |
| [**CASE-012**](cases/CASE-012.md) | NVIDIA Multi-GPU (`SM90` / `SM100`) | FlashInfer `MixedCommHandler.init_nvshmem()` (`mnnvl.py`), issue `#10120` | **Pure-NCCL CPU Tensor Broadcast Failure (PR `#10126`):** Isolated `dist.broadcast(uid)` failure when `ProcessGroup` uses pure `backend="nccl"` (masked in CI by `cpu:gloo,cuda:nccl` hybrid groups); staged `uid` on CUDA for broadcast and copied back to CPU for NVSHMEM init. | 🟡 PR `#10126` Open (2 ok, Static + Mock Audit) |
| [**CASE-011**](cases/CASE-011.md) | NVIDIA Hopper / Blackwell (`SM90+`) | vLLM `dsv3_fused_a_gemm.cu` (`fused_a_gemm_kernel`), issue `#70568` | **Warp-Uniform `mbarrier.init` PTX UB (PR `#70651`):** Traced concurrent 32-lane barrier initialization under `if (warp_idx == 4)` violating PTX ISA §9.7.13.15.9; restricted init to lane 0 (`threadIdx.x % 32 == 0`). | 🟡 PR `#70651` Open (Static PTX Audit; sibling `TRT-LLM#22997` closed) |
| [**CASE-010**](cases/CASE-010.md) | NVIDIA Blackwell (`B200` / `SM100` / `SM120`) | SGLang QSA (`qsa_kv_pool.py`, `metadata.py`, `graph_metadata.py`, `qsa_indexer.py`), issue `#51009` | **Pending Index-Key Ring Overwrite & 81.5% Silent Cache Corruption:** Verified ring-sizing fix on CPU (`3/3`, `PR #53947`), then closed in favor of pre-existing `#46125` (power-of-two sizing for asymmetric PD, B200/SM120/H200 verified: `81.5% -> 0%` bad QSA keys despite flat `-0.4 pt` AIME). | 🟢 Closed `#53947` -> Consolidated in `#46125` |
| [**CASE-009**](cases/CASE-009.md) | AMD CDNA3 (`gfx942` / MI300X) | SGLang ROCm FP8 (`fp8_kernel.py`), issue `#53652` | **Native FP8 Quant Padding Mismatch (`17` vs `M`, PR `#53942`):** Isolated `SGLANG_USE_AITER=0` crash at `2 <= M <= 16` to unguarded `.copy_()` into `num_token_padding=17` buffers; sliced `:M` writes, zeroed `[M:]` tail, verified `60/60` on CPU (`harness/repro_53652_fp8_padding.py`). | 🟡 PR `#53942` Open (10 ok / 2 fail: PR title gate only) |
| [**CASE-008**](cases/CASE-008.md) | NVIDIA Blackwell (`GB10` / SM121) | FlashInfer `[b12x]` (`preparation/session.py`, `program_cache.py`, `preparation/types.py`), issue `#9670` | **Planless Kernel Eviction & `cuGraphLaunch` Segfault (SM121 Harness Verified):** Reporter ran our child-process harness `repro_9670.py` on unpatched GB10 (`removed_total=0`, `plan_a_in_keep=false`), proving `_Prepared.retained` (`retained_program_keys()`) protects plan-bound kernels across sessions and confirming our Hypothesis #3: the `cuModuleUnload` segfault exclusively hits planless, cache-only kernels (`W4A16FusedMoeKernel`, `W4A16TopKSumKernel`, `_pack_topk_routes_sort_kernel`) captured in CUDA graphs. Reporter's per-job `PreparationJob.__init__` snapshot patch passed on GB10 (5 requests, 37 first-use preps, zero crashes); upstream contract decision pending. | 🟢 SM121 Harness Verified -> Upstream `#10159` Open (`#10034` closed) |
| [**CASE-007**](cases/CASE-007.md) | AMD CDNA3.5 (`gfx950` / MI355X) | SGLang + ROCm AITER (`aiter_backend.py`, `forward_mla_rocm.py`, `aiter/mla.py`), issue `#51278` | **FP8 MLA Decode Split-Cap Bypass under CUDA Graph (MI355X Confirmed):** Predicted `cuda_graph_kv_indices` bypassing fp8 split cap so Stage 2 (`mgc=64`) merges unwritten `128`-tile splits (`L=65..1920`). `@peymanr` confirmed on MI355X: `442/444` stale-split failures vs. `0/444` with `mgc=128` (`ROCm/aiter#7613`), plus `16/16` NaN on KV row 0. | 🟢 H1 Confirmed on MI355X (`442/444` -> `0/444`) |
| [**CASE-006**](cases/CASE-006.md) | AMD CDNA2 (`gfx90a` / MI250X) & CDNA3/3.5 (`gfx942`/`gfx950`) | vLLM `wvSplitK` (`skinny_gemms_wvsplitk.cu`, `WVSPLIT_TILE_GENERIC`), issue `#67110` | **BF16 Register-Spill Regression at `N∈{3,5}`:** Isolated a 14% end-to-end decode slowdown at 5 concurrent requests on MI250X to unpadded LM-head dispatch (`124160x5120`, 8.17x slower than hipBLASLt) and traced it to missing VGPR budget guards in `WVSPLIT_TILE_GENERIC`. Upstream PR `#66444` (`3e469e9`, merged into `main`) pinned wave64 `bf16 N=5` to `YTILE=2, UNRL=2` (0 B/lane spill, 1.7–3.3x on MI300X, 1.7–5.7x on MI355X, bit-identical); `N=3` and untimed `gfx90a` residual spills remain open. | 🟢 Merged (`#66444` for `N=5`; `#67110` `N=3` & `gfx90a` tracked) |
| [**CASE-005**](cases/CASE-005.md) | NVIDIA Blackwell (`GB300 NVL` / SM 10.3) | FlashInfer `allreduce_fusion` / `cake_gemm_allreduce_binding.cu`, issue `#6558` | **Eager CUPTI Skew Artifact vs. Graphed Parity:** C++ binding inspection isolated missing one-shot registrations for `n32–n128`. Requested per-call launch traces; upstream rerun under CUDA Graphs + PDL disproved alleged 1.3–3.1x regression as eager host launch skew spun away in collective waits. Crossover restated to 3–4 MB (±1 µs parity). Spin-off: MNNVL multi-node hang isolated (`#7883`). | 🟢 Closed / Benchmark Artifact Refined |
| [**CASE-004**](cases/CASE-004.md) | AMD RDNA3 (`gfx1100`) vs. RDNA4 (`gfx1201`) | vLLM `kernel_paged_attention_2d`, issue `#62697` | **Confirmed Upstream Resolution:** 80/80 runs on `gfx1100` established the clean baseline. Upstream maintainers confirmed Pattern A is isolated to `gfx1201` Triton/LLVM buffer-ops (`< 2 GiB`) and mitigated via PR `#63735` (`num_stages=1`). | 🟢 Closed / Verified by Upstream |
| [**CASE-003**](cases/CASE-003.md) | AMD RDNA3 (`gfx1100`) | Triton decode kernel, direct call | Compile aborts, traced to our harness, not to the vLLM launcher | ⚪ Withdrawn as a vLLM bug |
| **CASE-002** | NVIDIA Blackwell (`GB300` / SM 10.3) | vLLM `TRITON_MLA` | Batch invariance violation via chunked LSE rescaling | 🟡 Triage (no standalone report file yet) |
| [**CASE-001**](cases/CASE-001.md) | NVIDIA Grace-Blackwell (`GB10`) | Chunked prefill scheduler | Deadlock on `FULL_AND_PIECEWISE` attention | 🟡 Benchmarking, not re-reviewed in this revision |

---

## 🔍 CASE-019: FlashInfer `#10436` — Silent Synchronization Corruption When Sharing `split_barriers` Across Plans with Separate `launch_epochs` (PR `#10498`)

**Background.** `flashinfer-ai/flashinfer#10436` reported that when `MegaMHCPlan` B shares Plan A's `split_barriers` buffer while keeping its own `launch_epochs` tensor, alternating calls on a single CUDA stream silently return corrupted rows (`315/320` at `320` tokens on B300) without raising an error.

**Root Cause & Upstream Fix (`flashinfer-ai/flashinfer#10498`).** Mega-mHC kernels stamp barrier lines with `(launch_epochs[bid] + 1) * 128` and double-buffer arrival counts via `launch_epochs[bid] % 2`. With separate `launch_epochs` counters both starting at `0`, B's first launch expects tag `128` and accepts the stale completed stamp left by A's first launch before B's splits finish. PR `#10498` adds `_claim_split_barriers` (modeled on `#7113`'s `_claim_launch_epochs`) to refuse sharing `split_barriers` across live plans with different `launch_epochs` or sliced/offset storage views, documents zeroing reused barriers once owners are collected, and adds CPU unit tests (`3/3` passed on Linux `x86_64`) plus `SM100`/`SM103` GPU regression tests. See full case report: [`cases/CASE-019.md`](cases/CASE-019.md).

---

## 🔍 CASE-018: FlashInfer `#10455` — Lost In-Place `s` Updates & Strided `mask` Reads in `merge_state_in_place` (PR `#10489`)

**Background.** `flashinfer-ai/flashinfer#10455` reported that `flashinfer.merge_state_in_place(v, s, v_other, s_other, mask=...)` silently leaves `s` unmodified when `s.dtype != torch.float32` (while mutating `v`) and skips active sequences when passed a strided `mask` view such as `mask_table[:, 0]`.

**Root Cause & Upstream Fix (`flashinfer-ai/flashinfer#10489`).** Despite registering `mutates_args=("v", "s")` for `torch.compile`, `flashinfer/cascade.py` executed `s = s.to(torch.float32)`, creating a temporary copy that received the kernel updates and was discarded on return; meanwhile `csrc/cascade.cu` cast `mask.value().data_ptr()` straight to `uint8_t*` without checking contiguity or 1-byte element width (`dl_bool` / `dl_uint8`). PR `#10489` rejects non-`float32` `s` and non-contiguous/non-byte `mask` tensors in both Python and C++, updates the docstrings, and adds CPU validation tests plus CUDA regression tests (`8/8` CPU tests, `ruff`, `API compatibility`, and CodeRabbit review with `0` issues passed; C++/CUDA compilation and GPU execution delegated to upstream CI). See full case report: [`cases/CASE-018.md`](cases/CASE-018.md).

---

## 🔍 CASE-017: vLLM `#53748` — Triton MLA Decode fp8 KV Shared-Memory Overflow (`102,400 > 101,376 B`) on GPUs with `101,376 B` Opt-in SMEM

- **Symptom:** MLA decode (`Lk=576`, `BLOCK_DMODEL=512 + BLOCK_DPE=64`) with `--kv-cache-dtype fp8` fails on the first decode step with `OutOfResources: Required 102400, Hardware limit 101376` on GB10 (`sm_121`), RTX PRO 6000 / 5090 class (`sm_120`) and Ada (`sm_89`: RTX 4090 measured here; L4 / L40S per upstream test comment).
- **Root Cause (narrowed by measurement):** Only `_fwd_grouped_kernel_stage1` overflows: with fp8 KV a second pipeline stage costs ~18 KiB (`83,968 → 102,400 B`); the existing guard only fires for `BLOCK_DMODEL >= 1024`. The lab patch detects the overflow and falls back to `num_stages=1` with a warning, without hardcoded dtype/arch conditions (upstream PR `#54013` takes the static route).
- **GPU A/B (RTX 4090, vLLM `49f0609`, PyTorch `2.14.0+cu130`, Triton `3.8.0`):** fp8 MLA `OutOfResources` → `num_stages=1`, `83,968 B`; bf16 MLA control unchanged at `num_stages=2`, `56,320 B`; CUDA graph replay `max|diff| = 0`. fp8 byte values match the upstream `sm_120` / `sm_121` reports exactly.
- **Correctness:** Upstream `test_triton_decode_attention.py`: `140 passed, 5 XPASS(strict)` with the upstream marker, `145 passed, 147 skipped` with `--runxfail`; marker removed in `a4da6a8` (post-removal state not re-run on GPU).
- **Self-Correction:** The earlier claim that `_decode_att_m_fwd` / `decode_attention_fwd_normal` are at risk is refuted (non-grouped stage-1 uses `1–2 KiB` SMEM).
- **Verification Boundary:** Unmeasured: AOT-warmup `metadata.shared` guard and fallback-cache isolation on GPU, datacenter no-regression (`sm_90` / `sm_100`), end-to-end `vllm serve` with an MLA model, decode-latency cost of `num_stages=1`. See full case report: [`cases/CASE-017.md`](cases/CASE-017.md).

## 🔍 CASE-016: vLLM `#71281` — Mooncake PD with One-Sided MTP Hybrid GDN Conv-State Mismatch (`528` vs. `544`)

**Background.** `vllm-project/vllm#71281` reported that serving `Qwen/Qwen3.5-4B` (hybrid Gated DeltaNet + Full Attention, `TP=PP=1`) over `MooncakeConnector` with Decode-only MTP (`num_speculative_tokens=4` on D, `0` on P) passes startup on both roles, then fails on the first request with `Mooncake KV region length mismatch for homogeneous TP at region 0: local=2162688, remote=2228224` (`528 * 4096` vs. `544 * 4096`).

**Root Cause & Byte Derivation (`main` @ `429733c`).** Traced the mismatch to the GDN convolution state shape `(conv_dim, conv_kernel - 1 + num_spec)` in `mamba_utils.py` (`qwen3_5.py` passes `speculative_config.num_speculative_tokens`):
- **Prefill (`num_spec=0`):** conv state `8192 × 3 × 2 B = 49,152 B` + SSM state `2,097,152 B` = `2,146,304 B` / `4096 B/token` = `524` -> rounded to multiple of 16 = **`528`** (`2,162,688 B`).
- **Decode (`num_spec=4`):** conv state `8192 × 7 × 2 B = 114,688 B` + SSM state `2,097,152 B` = `2,211,840 B` / `4096 B/token` = `540` -> rounded to multiple of 16 = **`544`** (`2,228,224 B`).
- **Confirmed Downstream Impact:** Issue author `@Luo-root` confirmed the exact derivation, rejected `--block-size` forcing workarounds (since internal `(8192, 3)` vs. `(8192, 7)` conv shapes remain incompatible), and added a hybrid-model admission guard downstream. See full case report: [`cases/CASE-016.md`](cases/CASE-016.md).

---

## 🔍 CASE-015: vLLM `#71292` — OTLP gRPC Exporter Hardcoded `insecure=True` Override (PR `#71294`)

**Background.** `vllm-project/vllm#71292` reported that `get_span_exporter()` in `vllm/tracing/otel.py` forced plaintext gRPC by unconditionally passing `insecure=True` to `OTLPGrpcExporter`.

**Root Cause & Upstream Fix (`vllm-project/vllm#71294`).** Passing `insecure=True` unconditionally overrode explicit `OTEL_EXPORTER_OTLP_TRACES_INSECURE=false` and `OTEL_EXPORTER_OTLP_INSECURE=false` settings for `http://` and scheme-less (`host:port`) collectors, while simply dropping the argument would silently switch existing scheme-less `localhost:4317` setups (with no env var set) to TLS. PR `#71294` delegates TLS resolution to the OpenTelemetry SDK whenever a scheme is present or an `INSECURE` env var is set, while keeping `urlparse(endpoint).scheme not in ("http", "https", "grpcs")` endpoints (`host:port`, `grpc://`, `dns:///`) without env vars plaintext by default (`be3c23a`, `15/15` unit tests passed; `5/15` failed against `origin/main`). See full case report: [`cases/CASE-015.md`](cases/CASE-015.md).

---

## 🔍 CASE-014: TensorRT-LLM `#23077` — Trace-Replay Steady-State Window End in Completion Order (PR `#23140`)

**Background.** `NVIDIA/TensorRT-LLM#23077` reported that `compute_steady_state_window` in `examples/scaffolding/trace_replay/metrics.py` selected `end_s` by indexing `session_end_offset_s` in admission order (`admission_order[n_sessions - excl_count]`), pulling the drain phase into the steady-state window whenever earlier-admitted jobs finished after later-admitted jobs.

**Root Cause & Upstream Fix (`NVIDIA/TensorRT-LLM#23140`).** Updated `compute_steady_state_window` to select `end_s = sorted(session_end_offset_s)[n_sessions - excl_count]` (completion order, turning `10.0s` into `4.0s` on the out-of-order reproducer) and added unit tests in `tests/unittest/scaffolding/test_trace_replay_metrics.py`. Verified locally (`3/3` passed) and approved by NVIDIA collaborator `@brnguyen2`. See full case report: [`cases/CASE-014.md`](cases/CASE-014.md).

---

## 🔍 CASE-012: FlashInfer `#10120` — `MixedCommHandler.init_nvshmem()` CPU Tensor Broadcast under Pure-NCCL ProcessGroup (PR `#10126`)

**Background.** `flashinfer-ai/flashinfer#10120` reported that initializing `MixedCommHandler` over a pure `backend="nccl"` `ProcessGroup` fails inside `init_nvshmem()` with `RuntimeError: No backend type associated with device type cpu`.

**Root Cause & Upstream Fix (`flashinfer-ai/flashinfer#10126`).** `init_nvshmem()` allocates the 128-byte NVSHMEM `unique_id` on host CPU memory (`torch.uint8`) and calls `dist.broadcast(uid, src=0, group=...)`. Hybrid `cpu:gloo,cuda:nccl` process groups mask this bug by routing CPU tensors over Gloo, whereas pure NCCL groups require device tensors. PR `#10126` moves `uid` to the active CUDA device for `dist.broadcast` and copies the broadcasted ID back to CPU (`.cpu()`) before calling `nvshmem.init(...)` (verified via static source audit and CPU dispatch mock; multi-GPU NCCL CI pending). See full case report: [`cases/CASE-012.md`](cases/CASE-012.md).

---

## 🔍 CASE-011: vLLM `#70568` — `fused_a_gemm_kernel` Warp-Uniform `mbarrier.init` PTX Undefined Behavior (PR `#70651`)

**Background.** `vllm-project/vllm#70568` flagged a shared-memory race / undefined behavior hazard in DeepSeek-V3 skinny GEMM (`csrc/dsv3_fused_a_gemm.cu`) on Hopper/Blackwell (`SM90+`).

**Root Cause & Upstream Fix (`vllm-project/vllm#70651`).** Because `warp_idx` is warp-uniform (`__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`), guarding `initialize_barrier(...)` only with `if (warp_idx == 4)` caused all 32 threads in warp 4 (`t128..t159`) to execute `mbarrier.init.shared::cta.b64` concurrently on the same shared-memory barriers, violating PTX ISA §9.7.13.15.9. PR `#70651` restricts barrier initialization to lane 0 (`if (warp_idx == 4 && threadIdx.x % 32 == 0)`) ahead of `__syncthreads()` (static PTX audit; GPU CI pending). See full case report: [`cases/CASE-011.md`](cases/CASE-011.md).

---

## 🔍 CASE-010: SGLang `#51009` — Qwen3.8-Flash-Next QSA Pending Index-Key Ring Overwrite under MTP (PR `#53947`)

**Background.** `sgl-project/sglang#51009` reported that on NVIDIA B200 (`SM100`), `Qwen3.8-Flash-Next` with Qwen Sparse Attention (QSA) and EAGLE/MTP speculative decoding corrupts compressed index keys whenever a verify or draft-extend window crosses a 4-token compression boundary.

**Root Cause & Upstream Fix (`sgl-project/sglang#53947`).** `QSATokenToKVPool` allocated only `compress_ratio` (`4`) pending ring slots per request (`req_pool_idx * ratio + position % ratio`), so `project_qk` overwrote earlier group members before `update_key_state_and_compress` read them back. PR `#53947` introduces `qsa_pending_ring_size(compress_ratio) = max(16, 4 * int(compress_ratio))` (`R = 16` at `ratio = 4`), threads `ring_size` / `RING_SIZE` through eager metadata, Triton graph-metadata kernels, and Mooncake PD transfers, and raises `_require_chain_speculation` to `R - ratio + 1` (`13`). Verified `3/3` on CPU (`harness/run_qsa_ring_test.py`); B200 GPU run unmeasured. See full case report: [`cases/CASE-010.md`](cases/CASE-010.md).

---

## 🔍 CASE-009: SGLang `#53652` — ROCm `SGLANG_USE_AITER=0` Native FP8 Quant Fallbacks with Token Padding (PR `#53942`)

**Background.** `sgl-project/sglang#53652` reported that serving `Qwen3.5` MoE FP8 on AMD MI300X (`gfx942`) with `SGLANG_USE_AITER=0` crashes during CUDA/HIP graph capture at `batch_size > 1` (`17` vs `6` tensor size mismatch) and fails under concurrent eager decode, while working at `batch_size = 1`.

**Root Cause & Upstream Fix (`sgl-project/sglang#53942`).** Without cutlass FP8 on ROCm, `apply_fp8_linear` passes `num_token_padding=17` to `scaled_fp8_quant`, allocating `max(17, M)` rows. With `SGLANG_USE_AITER=0`, `_native_dynamic_per_token_quant_fp8` (plus `_native_dynamic_per_tensor_quant_fp8` and `_native_static_quant_fp8`) copied `M`-row results directly into `17`-row buffers (`M=1` broadcast silently; `2 <= M <= 16` crashed). PR `#53942` slices writes to `:M` and zeroes `[M:]` for deterministic graph replay. Verified `60/60` on CPU (`harness/repro_53652_fp8_padding.py`), and reproduced/verified on bare-metal AMD MI308X (`gfx942`) by `@yuttian1` (`At1a8/inferpilot#120`, GSM8K `0.9704` parity, `1319/1319` answered). See full case report: [`cases/CASE-009.md`](cases/CASE-009.md).

---

## 🔍 CASE-008: FlashInfer `#9670` — `[b12x]` Planless Kernel Eviction & `cuGraphLaunch` Segfault on SM121 (Static Audit + Reporter SM121 Run)

**Background.** `flashinfer-ai/flashinfer#9670` reported that on NVIDIA GB10 (DGX Spark, SM121), serving `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` (NVFP4 MoE, DFlash speculative decoding) via vLLM nightly + FlashInfer `0.7.4` (`77039051`) warms b12x kernels at startup (`row counts 1, 2, 4, 8, 16, 2048`) and captures CUDA graphs, but segfaults inside `at::cuda::CUDAGraph::replay()` $\rightarrow$ `cuGraphLaunch` on the first request hitting an unwarmed capacity (`num_tokens=64`).

**Independent Source-Level Audit & Ownership Isolation (`flashinfer@77039051`).**
- **Session-Local `keep` vs. Global Sweep:** At the end of a preparation job (`session.py:2220–2225`), `keep` is collected solely from `self.session._plans`, whereas `evict_unretained(keep)` (`program_cache.py:166–181`) sweeps all process-global caches and `_NATIVE_JITS`.
- **Ownership Boundary Hypothesis (#3):** Because plan-bound states retain strong references to their executables, we hypothesized that cross-session eviction cannot unload plan-owned modules and that the `cuModuleUnload` $\rightarrow$ `cuGraphLaunch` segfault must target cache-only, planless kernels.
- **Diagnostic Harness (`harness/repro_9670.py`):** Built a child-process reproducer (`bf16_gemv` plan + CUDA graph capture, followed by `prepare_default()` or a second `PreparationSession`) to isolate native `SIGSEGV` failures and log `_RESIDENT_PROGRAMS` retention across `gc.collect()`.

**Bare-Metal SM121 Verification (Executed by Reporter `@thomaspons` on DGX Spark).**
- **Plan-Bound Kernels Confirmed Safe:** Running `repro_9670.py` on the unpatched GB10 image in both `lazy` and `second-session` modes yielded `plan_a_in_keep=false`, `removed_total=0`, `plan_a_programs_collected=[]`, and `output_matches=true` (`max_abs_diff=0.0`). `_Prepared.retained` (`preparation/types.py`) feeds `retained_program_keys()` into `evict_unretained()`, keeping plan-owned programs resident across sessions.
- **Scope Narrowed to Planless Kernels:** This ruled out "plans of other owners" from the original bug report and narrowed the crash exclusively to planless, cache-only kernels captured in CUDA graphs (`W4A16FusedMoeKernel`, `W4A16TopKSumKernel`, `_pack_topk_routes_sort_kernel`).
- **Patch & Contract Status:** The reporter's per-job snapshot in `PreparationJob.__init__` (`self._preexisting_programs = frozenset(_RESIDENT_PROGRAMS)`) passed on GB10 (4 text + 1 image request, 37 first-use preparations including `num_tokens=64`, zero crashes; memory overhead and load-test behavior unmeasured). Upstream vLLM PRs `#66277` and `#64766` also pass the same check. Upstream fix PRs `flashinfer-ai/flashinfer#10034` and `flashinfer-ai/flashinfer#10159` (`fix(b12x): a preparation evicts only the programs it loaded itself`) are now open, scoping eviction strictly to session-owned and job-introduced programs while preserving preexisting unplanned graph kernels.

**Forensic Conclusion.** Pure static ownership auditing plus a targeted child-process harness disproved an overly broad assumption on hardware we do not own, narrowing the upstream issue to a clean binary contract decision for maintainers. See full case report: [`cases/CASE-008.md`](cases/CASE-008.md).

---

## 🔍 CASE-007: SGLang `#51278` — AITER MLA Decode FP8 Split-Cap Bypass under CUDA Graph on MI355X (`gfx950`, H1 Verified on MI355X)

**Background.** `sgl-project/sglang#51278` reported that on AMD MI355X (`gfx950`), `DeepSeek-V2-Lite-Chat` (`num_head=16`, `gqa_ratio=16`) with `--attention-backend aiter`, `--kv-cache-dtype fp8_e4m3`, CUDA Graph enabled, and `SGLANG_AITER_MLA_PERSIST=0` answers Request 1 cleanly but degrades into repetitive garbage from Request 2 onward (`0/50` on sequential GSM8K), whereas `PERSIST=1` or `bf16` KV cache works normally.

**Independent Cross-Repo Root-Cause Audit & Bare-Metal MI355X Confirmation (`sglang@21dae9b1` / `aiter@285579b6`).**
- **Exact Kernel Resolution:** `get_heuristic_kernel_mla` (`asm_mla.cu:164–219`) aborts hard on lookup failure, while `forward_mla_rocm.py:1116, 472–480` quantizes `q` to `fp8` for `num_head != 12`. Non-persistent decode (`ps=0`) therefore hits `mla_a8w8_qh16_qseqlen1_gqaratio16.co` (`hsa/gfx950/mla/mla_asm.csv` row 14).
- **Candidate 1 (CUDA Graph Capacity Buffer Bypasses FP8 Split Cap):** With `PERSIST=0` (`num_kv_splits=None`, `aiter_backend.py:2979`), `get_meta_param` (`aiter/mla.py:1212`) derives split counts from `total_kv = kv_indices.shape[0]`. Under CUDA Graph replay, `kv_indices` points to `cuda_graph_kv_indices` (`aiter_backend.py:3995`, sized `max_bs * max_context_len` at `3802`), rendering the fp8 split cap (`mla.py:367–378`) a no-op and fixing splits at capture. Stage 2 (`mla.py:224–226`) reduces `min(splits, cdiv(seq_len, 64))` splits; if the `qh16` fp8 ASM kernel leaves trailing splits unwritten, Stage 2 reduces uninitialized `logits` / `attn_lse` buffers from the graph pool (`mla.py:1280, 1287`). Notably, `mla_decode_fwd_v4_nm` (`mla.py:2372–2381, 2643–2647`) already documents this exact capacity-sized index / `mgc` tiling hazard for V4.
- **Candidate 2 (Unzeroed KV Row 0):** `k_buffer_flat[0].zero_()` (`aiter_backend.py:2296–2306`) is gated behind `_use_mla_ps_kernel`; whether the non-persistent `a8w8` decode kernel reads row `0` for masked lanes remains unverified from code alone.
- **Op-Level Reproducer (`harness/mla_qh16_fp8_split_repro.py`):** Added an unexecuted `v2` reproducer using `TorchFunctionMode` (`PoisonEmpty`) to poison every float `torch.empty()` inside `mla_decode_fwd` with `NaN` (avoiding PyTorch small-pool vs. large-pool allocator separation) across exact vs. padded indices, forced splits, `bf16` control, and row-0 `NaN` injection.

**Bare-Metal MI355X Verification & Upstream Status.** Maintainer `@peymanr` traced the failure on MI355X (`gfx950`) and confirmed our **Candidate 1 (H1)**: under CUDA Graph replay, padded `cuda_graph_kv_indices` locks `16` splits at capture while Stage 1 writes `128`-token tiles and Stage 2 (`mgc = 64`) merges stale split buffers (`442/444` failing checks on `aiter@285579b6` and `581579ab`). Applying `ROCm/aiter#7613` (`mgc = 128`) eliminated all failures (`0/444`); SGLang `docker/rocm.Dockerfile` still pins older AITER commits, so `#51278` remains open awaiting an AITER pin bump (while `#52433` separately guarded `gfx942` startup). See full case report: [`cases/CASE-007.md`](cases/CASE-007.md).

---

## 🔍 CASE-006: vLLM `#67110` — ROCm wvSplitK VGPR Register Spills at Odd Skinny Batches (`N∈3,5`)

**Background.** On ROCm, `rocm_unquantized_gemm_impl` routes unquantized linear projections with `1≤N≤5` activation rows to the custom `wvSplitK` kernel. During multi-stream serving benchmarks on AMD Instinct MI250X (`gfx90a`, 110 CUs per GCD, LUMI-G), decode step latency degraded by 14% at exactly `N=5` concurrent requests (79.56 ms vs. 69.33 ms with `VLLM_ROCM_USE_SKINNY_GEMM=0`), whereas `N∈1,2,4,6,8` showed no comparable regression.

**Independent Isolation & Source-Level Root-Cause Audit.**
- **End-to-End vs. Layer Isolation:** Under default CUDA/HIP graph capture buckets (`1, 2, 4, 8, ...`), a 5-request decode batch pads transformer layers to `N=8` (bypassing `wvSplitK`), while the uncaptured LM head (`124160 x 5120`, bf16) executes at true `N=5` (11.37 ms vs. 1.39 ms in hipBLASLt / `F.linear` — an 8.17x slowdown matching the observed ~10 ms step penalty).
- **Standalone Kernel Matrix (`repro_wvsplitk.py`):** Across 200 calls (median of 7 rotated runs, relative error `1.65×10−3` vs. FP32 reference), `wvSplitK` beat hipBLASLt at `N∈1,4` (`0.81x–0.84x`), but regressed sharply at `N=3` (`3.27x–3.34x`) and `N=5` (`3.14x–8.22x`).
- **Dispatch Macro Forensics (`csrc/rocm/skinny_gemms_wvsplitk.cu`):** Inspection of `WVSPLIT_TILE_GENERIC` revealed an asymmetric guard: `__N == 4` explicitly drops unrolling (`UNRL = 1`) on `YTILE = 4` tiles (`sYT > 12`) to fit within the `gfx90a` VGPR budget, whereas `__N == 3` and `__N == 5` fell through to `YTILE = 4, UNRL = 2` (and `YTILE = 3, UNRL = 2` at `M = 5120`). Because bf16 dot products on CDNA widen operands to fp32 accumulators (`4 * N` accumulators plus double-buffered loads), register pressure overflows into HBM scratch memory.

**Upstream Adoption & Scope Boundary.**
- **Upstream PR `#66444` (`gfx942` / `gfx950`):** AMD engineers verified the identical bf16 `N=5` register spill on MI355X (`gfx950` — triggered at single-request speculative decoding with 4 draft tokens), confirming 248–272 B/lane scratch spills via `-Rpass-analysis=kernel-resource-usage` vs. 0 B/lane when pinned to `YTILE=2, UNRL=2` (achieving 1.9x–5.7x bit-identical speedups).
- **Remaining Open Surface (`gfx90a`):** PR `#66444` restricts its scope to `N=5` on `gfx942`/`gfx950`, leaving `gfx90a` (`N=3` and `N=5`) and a secondary 1.5x discrepancy at `5120 x 3072` (`6≤N≤32`) open for follow-up.

**Forensic Conclusion.** Pairing black-box serving step telemetry with targeted kernel-dispatch source inspection exposed a latent register-allocation cliff masked by CUDA-graph bucket padding. Publishing minimal, reproducible isolation harnesses lets hardware vendors own the C++ kernel maintenance while preserving an auditable trail of cross-layer root-cause attribution. See full case report: [`cases/CASE-006.md`](cases/CASE-006.md).

---

## 🔍 CASE-005: FlashInfer `#6558` Eager CUPTI Spin-Wait Skew vs. CUDA Graph Replay on GB300 NVL

**Background.** `flashinfer-ai/flashinfer#6558` reported that on NVIDIA GB300 NVL (TP4, SM103), FlashInfer's `allreduce_fusion` AUTO heuristic picked two-shot all-reduce ~16x below the apparent crossover point (~1 MiB vs. 12–21 MB), allegedly leaving 1.3x–3.1x throughput uncollected across major serving recipes (DeepSeek-V4.1, GLM-5.3, Nemotron-3-Ultra).

**Independent Dispatch & Binding Audit.** Inspection of the underlying C++ registration table in `cake_gemm_allreduce_binding.cu` revealed an architectural routing disparity:
- Tile `n16` was registered for one-shot (`ws4`), while `n32`, `n64`, and `n128` were registered exclusively as two-shot.
- Highlighting the 42-token anomaly (AUTO running at 192.4 µs vs. 100.7 µs forced two-shot and 44.4 µs forced one-shot), we called for a per-call kernel launch trace to separate CPU launch latency from true device execution, while explicitly cautioning against a blanket `force_oneshot_support=True` override due to two-shot dominance in the prefill tail (218.4 µs vs. 307.2 µs at 46.4 MB).

**Upstream Root-Cause Resolution & Trace Parity.** Subsequent re-benchmarking by FlashInfer maintainers using production serving harness semantics (`bench_gpu_time`, cold L2, `launch_with_pdl=True`, CUDA Graph capture) revealed the original 3x gap was an eager-execution measurement artifact:
1. **Eager Launch Skew:** Under back-to-back eager CUPTI timing, host-side launch skew across 4 ranks was spun away inside the collective's spin-wait synchronization loops, artificially penalizing two-shot due to its two synchronization barriers.
2. **CUDA Graph Parity:** Under CUDA Graph replay with Programmatic Dependent Launch (PDL), the decode-size gap collapsed to `<= 1.2x` on 15–25 µs kernels, with AUTO matching the optimal fixed form within `±1 µs`.
3. **Crossover Restatement:** The true physical crossover restated from 12–21 MB down to ~3–4 MB aggregate (48–64 tokens). End-to-end serving recipes showed threshold tuning remained neutral within `±5–7%` system noise bands.
4. **Isolated Upstream Bug (`#7883`):** Validating the one-shot boundary across topologies isolated a deterministic CUDA Graph hang at multi-MB payloads on 2-node MNNVL, tracked independently as issue `#7883`.

**Forensic Conclusion.** Static binding analysis combined with execution-trace scrutiny prevented an ungrounded heuristic retune in upstream FlashInfer. Issue closed cleanly as not planned to preserve tracker integrity. See full case report: [`cases/CASE-005.md`](cases/CASE-005.md).

---

## 🔍 CASE-004: vLLM `#62697` "Pattern A" & "Pattern B" on RDNA (`gfx1100` vs. `gfx1201`)

**Background.** `vllm-project/vllm#62697` reported that on RDNA4 (`gfx1201`), ROCM_ATTN's Triton decode kernel `kernel_paged_attention_2d` produced numerical mismatches and GPU memory faults for block sizes `>= 32` with head size `>= 128` (Pattern A), alongside a separate cache-writer corruption at block 16 / MHA / head 192/256 (Pattern B).

**Independent Baseline Audit (measured 2026-10-24 on `gfx1100`).** On AMD Radeon RX 7900 XTX (`gfx1100`), Pattern A did NOT reproduce under clean Triton execution:
- 80 of 80 runs passed within numerical tolerance (`|y - ref| <= 0.001` vs FP32, bitwise deterministic across calls, zero GPU faults).
- Test matrix: Head sizes 64–256, block sizes 16–528, GQA 1/2/4/8, context up to 32k tokens, including ragged multi-sequence inputs.
- Positive control: Deliberate block-table corruption was flagged in 80/80 runs.

**Upstream Root-Cause Confirmation & Resolution (2026-10-26).** Subsequent verification by AMD engineers confirmed the partition between the two patterns:
1. **Pattern B (Cache Writer):**
  - Confirmed on datacenter hardware (MI355X / `gfx950`) by `@giuseppegrossi`.
  - Root cause: Hardcoded 512-thread cap in `csrc/cache_kernels.cu` (`reshape_and_cache_kernel`) without grid-stride loop. Chunks past thread 511 are never scheduled, leaving trailing KV heads (16–31) unwritten. Escaped CI because `test_cache.py` only evaluated `NUM_HEADS = [8]`.
2. **Pattern A (Decoder Memory Faults & Mismatches):**
  - Confirmed by `@lijipeng787` to be specific to RDNA4 (`gfx1201`) with ROCm 10 / Triton 3.8.0, and absent on `gfx1100` (consistent with our 80/80 run matrix).
  - Trigger: Triton AMD buffer-ops codegen failure when KV-cache allocation is `< 2 GiB` under multi-stage pipelining (`num_stages > 1`).
  - Upstream Fix: PR `#63735` forces `num_stages=1` and a tile-based warp config for RDNA architectures.

**Forensic Conclusion.** The `gfx1100` baseline in this lab accurately demonstrated that Pattern A was not an inherent RDNA paged-attention algorithmic failure, but a hardware/compiler-codegen edge case on RDNA4. Case closed with upstream fix PR `#63735` (Pattern A) and pending writer PR (Pattern B). See full case documentation: [`cases/CASE-004.md`](cases/CASE-004.md).

---

## 🧯 CASE-003: Withdrawn as a vLLM bug

An earlier version described Triton compile aborts for head sizes 96 / 192 and block size 528 as an upstream bug on RDNA3. All three symptoms traced back to harness invocation arguments (missing tile power-of-2 clamping and disabled constexpr guards). Kept in repository history for forensic discipline: [`cases/CASE-003.md`](cases/CASE-003.md).

---

## 🛠️ Repository layout

```text
├── cases/             # Per-case reports (CASE-001, CASE-003 through CASE-019)
├── docs/assets/       # Terminal logs and before/after forensics
├── harness/           # Reproducible test harnesses (repro_a_v2.py, mla_qh16_fp8_split_repro.py, repro_9670.py, repro_53652_fp8_padding.py, run_qsa_ring_test.py, repro_23077_steady_state_window.py, repro_71292_otel_grpc_tls.py, repro_71281_mooncake_hybrid_mtp.py, repro_53748_triton_decode_smem.py)
├── results/           # Raw logs of 80/80 runs on gfx1100
├── telemetry/         # Run logs and GPU fault monitors
└── setup_env.sh       # Environment configuration
```

👤 Author
Stefan Beierle, independent AI systems researcher and failure analyst

Focus: mechanistic LLM activation steering, air-gapped serving infrastructure, accelerator telemetry

---

## 🤝 Independent Runtime Audits & Failure Triage

Available for independent cross-layer runtime audits, failure triage, and pre-deployment kernel-path verification across **NVIDIA CUDA** (`Blackwell`, `Hopper`, `MNNVL`, `FlashInfer`) and **AMD ROCm** (`CDNA`, `RDNA`, `AITER`) serving stacks (`vLLM`, `SGLang`, `TensorRT-LLM`).

- **Direct Contact:** `stefan.beierle@pm.me`
- **LinkedIn:** [linkedin.com/in/stefan-beierle](https://www.linkedin.com/in/stefan-beierle/)
- **ORCID:** [0009-0005-8512-3839](https://orcid.org/0009-0005-8512-3839)

### Confirmed Upstream Triages
- **🟢 `flashinfer-ai/flashinfer#10821` (Closed & PR `#10882` Merged, 2026-12-17):** Pointed maintainers to `#6630` (`comm.data_bufs[params.rank]` poll in `moefinalize_allreduce_fusion_kernel_oneshot_lamport`). Confirmed on 4x B100 (7/7 hangs on `v0.7.8rc3` -> all 32 finalize cases pass in ~15 s warm with `#6630`).
