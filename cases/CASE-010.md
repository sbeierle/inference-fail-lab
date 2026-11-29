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
