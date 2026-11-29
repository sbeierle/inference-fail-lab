# 🔍 CASE-012: FlashInfer `#10120` — `MixedCommHandler.init_nvshmem()` CPU Tensor Broadcast under Pure-NCCL ProcessGroup

- **Target:** NVIDIA Multi-GPU / Multi-Node (`SM90/SM100`, `torch.distributed` pure `backend="nccl"`)
- **Subsystem:** `flashinfer/comm/mnnvl.py` (`MixedCommHandler.init_nvshmem`)
- **Upstream Links:** Issue `flashinfer-ai/flashinfer#10120` | Fix PR `flashinfer-ai/flashinfer#10126`
- **Status:** 🟡 Upstream Fix PR `#10126` Open (Static + CPU Mock Audit; awaiting multi-GPU NCCL CI)

## 1. Cross-Layer Root Cause
1. **Collective Backend Device Contract (Layer 6/9):** `MixedCommHandler.init_nvshmem()` obtains the 128-byte NVSHMEM `unique_id` as a CPU tensor (`torch.uint8`) and broadcasts it across ranks via `dist.broadcast(uid, src=0, group=...)`.
2. **CI Test-Masking vs. Production NCCL (Layer 4/6):** Hybrid `cpu:gloo,cuda:nccl` process groups transparently route CPU tensors over Gloo, masking the bug in single-node tests. Under pure `backend="nccl"` process groups, `dist.broadcast` rejects CPU tensors with `RuntimeError: No backend type associated with device type cpu`, while NVSHMEM initialization itself expects the unpacked `unique_id` on host CPU memory.

## 2. Fix & Verification Boundaries (`flashinfer#10126`)
- **Minimal Fix:** Move `uid` to the active CUDA device (`uid.to(device=...)`) for `dist.broadcast(...)` and copy the broadcasted ID back to CPU (`.cpu()`) before passing it to `nvshmem.init(...)`.
- **Evidence Boundary:** Static audit of `flashinfer/comm/mnnvl.py` plus CPU stub verification confirming device-transfer ordering around `dist.broadcast`; multi-rank pure-NCCL hardware run delegated to upstream CI.
