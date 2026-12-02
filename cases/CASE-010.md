# 🔍 CASE-010: SGLang `#51009` — Qwen3.8-Flash-Next QSA Pending Index-Key Ring Overwrite under MTP / Speculative Decoding

- **Target:** NVIDIA Blackwell (`B200` / `SM100`, `Qwen3.8-Flash-Next` QSA + EAGLE/MTP speculative decoding)
- **Subsystem:** `qsa_kv_pool.py`, `qsa/metadata.py`, `qsa/graph_metadata.py`, `qsa/qsa_indexer.py`, `qwen_sparse_attn_backend.py`, `test/registered/unit/layers/attention/test_qsa_pending_ring.py`
- **Upstream Links:** Issue `sgl-project/sglang#51009` | Fix PR `sgl-project/sglang#53947`
- **Status:** 🟡 Upstream Fix PR `#53947` Open (CPU unit tests verified; awaiting maintainer review / GPU CI)

## 1. Cross-Layer Root Cause
1. **Ring Capacity vs. Group Compression Order (Layer 3/7):** `QSATokenToKVPool` sized the per-request pre-compression index-key ring to `compress_ratio` (`ratio = 4`) slots, addressed via `req_pool_idx * ratio + position % ratio`.
2. **Boundary Overwrite Before Compression:** During forward passes, `project_qk` writes all incoming tokens into the ring before `update_key_state_and_compress` reads completed groups of `ratio` consecutive tokens back. A speculative verify or draft-extend window of `W >= 2` tokens straddling a 4-token group boundary wraps around `position % 4` and overwrites earlier members of the completing group before compression reads them.

## 2. Fix & Verification Boundaries (`sglang#53947`)
- **Minimal Fix:** Defined `qsa_pending_ring_size(compress_ratio) = max(16, 4 * int(compress_ratio))` (`R = 16` at `ratio = 4`), propagated `ring_size` / `RING_SIZE` across eager metadata, Triton graph-metadata kernels, and Mooncake PD page size, and raised `_require_chain_speculation` cap to `R - ratio + 1` (`13`).
- **Measured on CPU (`torch-2.15.0+cpu`):** `harness/run_qsa_ring_test.py` (`3/3 OK`) confirms corruption at `R = 4` for windows `2..4`, zero overwrites at `R = 16` for windows `1..13`, and preserved slot-0 dump mapping in extend mode.
- **Unmeasured:** GPU execution on B200 (`NVFP4`, `EAGLE topk=1`) and external NVIDIA megakernel plugin (`QSAPoolView`).

## Update (2026-12-02): Superseded by Pre-Existing `#46125` & Benchmark-Masking Telemetry
- **PR Disposition:** Closed `#53947` cleanly in favor of pre-existing unlinked PR `sgl-project/sglang#46125` (opened Oct 23 prior to issue `#51009`), which computes `qsa_pending_ring_size` dynamically as `next_power_of_2(compress_ratio + rows - 1)` so Prefill/Decode workers with asymmetric draft counts (`2` vs. `4`) resolve identical `8`-slot PD state layouts, guards `DRAFT_EXTEND_V2`, and includes multi-GPU bit-equality tests.
- **Forensic Highlight (81.5% Silent Cache Corruption vs. Benchmark Flatness):**
  - Across 8x B200 (`#46125`), RTX PRO 6000 Blackwell SM120, and GB200 (`@esarafian`), `NEXTN 3/1/4` on `main` corrupted **81.5%?82%** (of 1.78M groups) of decode-formed compressed QSA index keys (`cos < 0.98` vs. clean prefill), dropping to **`0%` / `0.09%`** with the widened ring.
  - Yet 32K-context **AIME 2024+2025** moved by only **`-0.4 pt` (`91.8%` broken vs. `91.4%` fixed, paired 95% CI `[-1.3, +0.6]`)**, and contexts `< 2048` tokens show `0%` output delta because top-k selects all blocks. End-to-end accuracy benchmarks alone completely miss severe sparse-attention cache corruption; direct state/prefill-equivalence assertions are mandatory.
  - Single-stream 2x H200 benchmarks (`@KaroUniform`) showed unlocking wider verify windows (`NEXTN 5/1/6`..`6/1/7`, `12`-slot ring) yields **+11% greedy / +8% sampled** decode throughput at `bs=1`.
- **Scouting Lesson:** Always query `is:pr is:open <subsystem>` before coding ? `0 linked PRs` on a newer issue misses older unlinked PRs.
