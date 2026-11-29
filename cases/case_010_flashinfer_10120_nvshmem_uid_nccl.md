# CASE-010: FlashInfer `#10120` — `MixedCommHandler.init_nvshmem()` CPU Tensor Broadcast Crash & Hybrid CI Masking

- **Target:** Multi-GPU NVIDIA (`backend="nccl"` + NVSHMEM inter-node initialization)
- **Subsystem:** `flashinfer/comm/mixed_comm.py` (`init_nvshmem`), `tests/comm/test_mixed_comm.py`
- **Upstream Links:** Issue `flashinfer-ai/flashinfer#10120` | Fix PR `flashinfer-ai/flashinfer#10126`
- **Status:** Upstream Fix PR `#10126` Open

## 1. Cross-Layer Root Cause
1. **Host C++ Contract (Layer 7/8):** `nvshmem_get_unique_id(uid)` and `nvshmem_init(uid, ...)` require a CPU `uint8` buffer (`device="cpu"`).
2. **Collective Transport Contract (Layer 6/9):** `mixed_comm.py:980` passed that CPU tensor directly to `torch.distributed.broadcast(uid, src=0)`. Production serving engines initialize `WORLD` as a pure-NCCL process group (`backend="nccl"`), which rejects CPU tensors with `RuntimeError: No backend type associated with device type cpu`.
3. **Silent CI Masking (Layer 4/6):** `tests/comm/test_mixed_comm.py:127` initializes `backend="cpu:gloo,cuda:nccl"`, causing PyTorch to silently route CPU collectives over Gloo instead of NCCL.

## 2. Fix & Verification Boundaries (`flashinfer#10126`)
- **Minimal Fix:** Staged `uid` onto the existing `self.device` (`mixed_comm.py:498`) via `uid_dev = uid.to(self.device)` before `torch.distributed.broadcast(uid_dev, src=0)` and copied received bytes back to the host `uid` buffer.
- **Regression Test:** Added `tests/comm/test_mixed_comm_nvshmem_init.py` (single-GPU pytest without NVSHMEM or live process group, raising `_StopAfterInit` inside `nvshmem_init` to decouple from post-init calls).
- **Evidence Boundary:** Verified data-flow locally via CPU stub (`uid.to("cpu")` aliases on CPU and cannot discriminate device staging on its own); true H2D/D2H + CUDA-device assertion is enforced by the `@pytest.mark.skipif(not torch.cuda.is_available())` test in upstream GPU CI.
- **Sibling Defect Noted:** Documented the identical pattern in `flashinfer/comm/nvshmem_allreduce.py:133-135` (`group=None` / WORLD) for follow-up (`Refs #10120` used instead of `Fixes #10120` to leave rank-0 error propagation open).
