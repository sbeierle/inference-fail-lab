# CASE-007: AMD MI355X (`gfx950`) FP8 MLA Decode Split-Cap Bypass under CUDA Graph

? [Full Case Registry](../README.md)  
**Verified by:** `@peymanr` (AMD/SGLang ? H1 confirmed on bare-metal MI355X `gfx950`, `442/444` failing vs `0/444` with `ROCm/aiter#7613`)

- **Upstream Issue:** [`sgl-project/sglang#51278`](https://github.com/sgl-project/sglang/issues/51278)
- **Related Upstream Fixes:** [`ROCm/aiter#7613`](https://github.com/ROCm/aiter/pull/7613) (`mgc = 128` alignment), [`ROCm/aiter#7617`](https://github.com/ROCm/aiter/pull/7617) (kernel race fix), [`sgl-project/sglang#52433`](https://github.com/sgl-project/sglang/pull/52433) (`gfx942` spin-off fix citing our reproducer v2)
- **Target Hardware:** AMD Instinct MI355X (`gfx950`, CDNA3.5) & MI300X/MI308X (`gfx942`, CDNA3)
- **Pinned Audit State:** `sglang` `21dae9b17ef1f505b68066e63a40ac5df686e9fe`, `ROCm/aiter` `285579b6211b0da30f35b91a890c29c823597cd1` (`amd-aiter 0.1.26.dev144`), `torch 2.11.0+rocm7.2`
- **Status:** **CONFIRMED ON BARE METAL** (`gfx950` op-level & replay verification by `@peymanr`; `gfx942` server + 1319-question GSM8K verification in `#52433` by `@yuttian1`; awaiting SGLang Docker/submodule pin bump for `#7613`)

---

## 1. Incident Summary

On MI355X (`gfx950`), serving `deepseek-ai/DeepSeek-V2-Lite-Chat` (`16` query heads at TP1, `kv_lora_rank = 512`, `qk_rope_head_dim = 64` -> `QK_DIM = 576`, `V_DIM = 512`) with `--attention-backend aiter --kv-cache-dtype fp8_e4m3` and `SGLANG_AITER_MLA_PERSIST=0` produces a coherent response on the **first** request and then degrades across subsequent sequential requests into repeated-token garbage (`0 / 50` on greedy GSM8K).

Both control configurations (`SGLANG_AITER_MLA_PERSIST=1` with FP8 KV, and `SGLANG_AITER_MLA_PERSIST=0` with BF16 KV) answer normally, isolating the fault to the **non-persistent FP8 MLA decode path under CUDA Graph**.

---

## 2. Static Cross-Layer Root-Cause Audit (Zero-Hardware Prediction)

Code inspection across `sgl-project/sglang` (`21dae9b1`) and `ROCm/aiter` (`285579b6`) traced the failure across the scheduler-to-kernel boundary:

1. **Kernel Dispatch Resolution (`gfx950` vs. `gfx942`):**
   On `gfx950`, DeepSeek-V2-Lite routes through `_fused_rope_cat_and_cache` (`python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:1116`, gate at `1342-1346`), where `q_out_dtype` matches the KV cache dtype unless `num_head == 12` (`472-480`). Decode `q` therefore arrives as `fp8`, resolving `fp8,fp8,gqa16,ps=0,qlen=1` to `mla_a8w8_qh16_qseqlen1_gqaratio16.co` (`hsa/gfx950/mla/mla_asm.csv`, row 14).

2. **Primary Mechanism — Split-Cap Bypass & Stage-2 Over-Read (`Candidate 1`):**
   - With `SGLANG_AITER_MLA_PERSIST=0`, SGLang passes `num_kv_splits=None` (`aiter_backend.py:2979`), so `get_meta_param` (`aiter/mla.py:1212`) derives the split count from `total_kv = kv_indices.shape[0]` (`mla.py:1168`).
   - Its FP8-only cap (`mla.py:367-378`: `splits <= ceil(avg_kv / 128)` for `nhead * qlen = 16`) works in eager mode where `kv_indices` has length `seq_lens_sum`.
   - Under **CUDA Graph**, SGLang passes `cuda_graph_kv_indices` (`aiter_backend.py:3995`), pre-allocated to `max_bs * max_context_len` (`3802`). The FP8 cap becomes a no-op and fixes `num_kv_splits = 16` at capture time.
   - While Stage 1 writes partial outputs in **128-token tiles** (`cdiv(L, 128)` splits), Stage 2 reduces `min(splits, cdiv(L, mgc=64))` splits (`mla.py:224-226`; `valid_split_count` is not written by the `gfx950` non-persistent kernel). For sequence lengths **`65 <= L <= 1920`**, Stage 2 merges more splits than Stage 1 populated, folding stale `logits` / `attn_lse` data from the reused CUDA Graph memory pool into the output. (By contrast, the `qh64` FP8 path already aligns `mgc` to the kernel tile at `mla.py:1234-1242`.)

3. **Secondary Hazard — Masked KV Row-0 Read (`Candidate 2`):**
   `k_buffer_flat[0].zero_()` (`aiter_backend.py:2296-2306`) is gated behind `_use_mla_ps_kernel`, leaving KV row 0 unzeroed when `PERSIST=0`.

---

## 3. Standalone Diagnostic Harness (`mla_qh16_fp8_split_repro.py` v2)

Posted in `sglang#51278` to separate the two candidates directly at the `mla_decode_fwd` op boundary against an FP32 reference (`NHEAD=16, QK_DIM=576, V_DIM=512`), using a `PoisonEmpty(TorchFunctionMode)` context to fill internal `torch.empty` float allocations with `NaN`:

- **Arm A:** FP8 `q`/KV with exact vs. padded `kv_indices` (`160 * 4096`), testing whether `cuda_graph_kv_indices` padding triggers the Stage-2 over-read across `65 <= L <= 1920`.
- **Arm B:** FP8 `q`/KV with exact indices and forced `(num_kv_splits, num_kv_splits_indptr)`, isolating the Stage-2 `mgc=64` vs. `TILE=128` mismatch without index padding.
- **Arm C:** BF16 `q`/KV positive/negative control.
- **Arm D:** Explicit FP8 `NaN` byte injected into unused KV row 0 (`poison=False`), testing whether the non-persistent kernel reads row 0 on masked lanes. *(Documented caveat: in v2, only `exact` rows in Arm D are isolated from prior NaN workspace reuse across the allocator pool.)*

---

## 4. Bare-Metal Confirmation & Spin-Off Impact

### 4.1 MI355X (`gfx950`) Hardware Verification (`@peymanr`, `sglang#51278`)
Independent measurements on an MI355X (`gfx950`) across `aiter@285579b6` and `aiter@581579ab` (relative error threshold `> 0.15` vs. FP32 reference or `NaN`/`Inf`) confirmed every part of the static prediction:

| Experiment on MI355X (`gfx950`) | Stock `aiter` (`285579b6` & `581579ab`) | With `mgc = 128` (`ROCm/aiter#7613`) |
| :--- | :--- | :--- |
| **CUDA Graph replay — Request 1 (fresh pool)** | **0 / 64** wrong | **0 / 64** wrong |
| **CUDA Graph replay — Later requests without stale split** | **0 / 132** wrong | **0 / 132** wrong |
| **CUDA Graph replay — Later requests (`65 <= L <= 1920`) hitting stale splits** | **442 / 444** wrong | **0 / 444** wrong (same speed) |
| **Two-call buffer reuse (Call A = 2048 tok -> Call B = 65..1920 tok, padded)** | **208 / 208** wrong | **0 / 208** wrong |
| **Stale-merge analytical model agreement** | **288 / 288** match | N/A |
| **Arm D — `NaN` placed in unused KV row 0 (`exact`)** | **16 / 16** `NaN` outputs | Row-0 read confirmed (orthogonal to `#51278`) |

**Why Request 1 stayed coherent:** On the first request after server startup, the CUDA Graph split buffers contain clean/zeroed memory; once a longer request populates higher split slots, any subsequent shorter request in `65 <= L <= 1920` merges those leftover partial logits and `attn_lse` values into its own attention output.

### 4.2 `gfx942` Startup Crash & Citation in Fix PR `sglang#52433` (`@yuttian1`)
While retesting `#51278` on MI308X (`gfx942`), `@yuttian1` hit an immediate startup crash (`get_heuristic_kernel_mla: cannot get heuristic kernel! q_type:bf16 kv_type:fp8 gqa:16 ps:0 ... qseqlen:1`): because `_fused_rope_cat_and_cache` is gated on `_use_aiter_gfx95`, `gfx942` keeps decode `q` in `bf16`, for which `hsa/gfx942/mla/mla_asm.csv` only provides a persistent kernel (`mla_a16w8_qh16_m16x4_n16x1_coex0_mask1_ps`).

PR [`sgl-project/sglang#52433`](https://github.com/sgl-project/sglang/pull/52433) adds `_keep_mla_ps_without_nps_kernel()` to keep the persistent kernel active with a warning on `gfx942` (validated on 1,319 GSM8K questions: `69.60%` mean accuracy vs. `69.90%` `PERSIST=1` control, `0` repeated-token collapses) and **explicitly cites our op-level reproducer v2 from `#51278`** (masked row-0 read + unscaled `float8_e4m3fnuz` saturation risk above `240`) as the engineering rationale for not casting `q` to `fp8` on `gfx942`.

---

## 5. Measurement Boundaries & Open Items

- **Measured on bare metal:** Op-level CUDA-Graph replay and two-call buffer reuse on MI355X (`gfx950`) by `@peymanr`; full end-to-end server GSM8K (`1319` concurrent + `50` sequential greedy) on MI308X (`gfx942`) by `@yuttian1`.
- **Not yet measured:** End-to-end SGLang server GSM8K run on MI355X (`gfx950`) with a full ROCm container image pinning both `ROCm/aiter#7613` (`mgc = 128`) and `ROCm/aiter#7617` (separate kernel race fix: `225 / 512` wrong stock -> `0 / 512` fixed). `docker/rocm.Dockerfile` still pins `285579b6` / `581579ab` on `main`.

## Update (2026-12-02): Bare-Metal MI355X Confirmation (`@peymanr`)
- Independent op-level runs on MI355X (`gfx950`) confirmed **Candidate 1 (`H1`)** quantitatively:
  - Graphed sequence replay with padded `cuda_graph_kv_indices`: first request `0/64` wrong; subsequent requests hitting stale splits failed **`442/444`** checks on both `aiter@285579b6` and `aiter@581579ab` (specifically when a `65..1920`-token request followed a longer request).
  - Two-call non-graphed reproducer (`2048` tokens followed by `65..1920` tokens reusing split buffers with padded indices): **`208/208` wrong**, dropping to **`0/208`** when `mgc = 128` (`ROCm/aiter#7613`), exact indices, zeroed buffers, or `bf16` was used.
  - Secondary finding from Arm D also confirmed: non-persistent `qh16` fp8 kernel does read KV row 0 (`16/16` NaN when poisoned), though stale split merging alone accounts for the GSM8K degradation.
- Remaining SGLang action: bump `docker/rocm.Dockerfile` `gfx950` AITER pins to include `ROCm/aiter#7613` (and race fix `ROCm/aiter#7617`).
