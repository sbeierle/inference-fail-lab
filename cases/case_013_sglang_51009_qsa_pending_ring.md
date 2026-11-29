# Case 013: sglang#51009 – Qwen3.8-Flash-Next QSA Pending Index-Key Ring Overwrite under MTP

- **Ticket:** https://github.com/sgl-project/sglang/issues/51009
- **Fix PR:** https://github.com/sgl-project/sglang/pull/53947 (`OPEN`)
- **Hardware / Modell:** NVIDIA Blackwell (`B200` / `SM100`), Qwen3.8-Flash-Next QSA + EAGLE/MTP
- **Ebenen:** Ebene 3 (`QSATokenToKVPool` ring sizing) -> Ebene 6/7 (`metadata.py`, `graph_metadata.py` Triton kernels, `qsa_indexer.py`, `qwen_sparse_attn_backend.py`)

## Root Cause
`QSATokenToKVPool` allocated only `compress_ratio` (`4`) pending ring slots per request (`req_pool_idx * ratio + position % ratio`). Because `project_qk` writes all tokens of a forward pass before `update_key_state_and_compress` reads completed groups back, any verify or draft-extend window straddling a 4-token boundary wraps around `position % 4` and overwrites earlier members of the completing group before compression.

## Fix & Verification
- Defined `qsa_pending_ring_size(compress_ratio) = max(16, 4 * int(compress_ratio))` (`R=16` at `ratio=4`), wired `ring_size` / `RING_SIZE` through eager metadata, Triton graph-metadata kernels, and Mooncake PD page size, and updated `_require_chain_speculation` cap to `R - ratio + 1` (`13`).
- **Measured (CPU `torch-2.15.0+cpu`):** `run_qsa_ring_test.py` (`3/3 OK`) reproduces corruption at `R=4` for windows `2..4` and confirms zero overwrites at `R=16` for windows `1..13`. GPU run on B200 unmeasured (delegated to upstream CI / reporter).
