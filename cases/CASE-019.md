# CASE-019: flashinfer#10436 – Silent Synchronization Corruption When Sharing `split_barriers` Across Plans with Separate `launch_epochs`

[← Full Case Registry (README)](../README.md)

- **Ticket:** https://github.com/flashinfer-ai/flashinfer/issues/10436
- **Fix PR:** https://github.com/flashinfer-ai/flashinfer/pull/10498 (`OPEN`, branch `fix/mega-mhc-split-barriers-require-shared-epochs`, commit `68cccc06c` on `upstream/main` `8b48bee9f`)
- **Environment / Hardware:** Local CPU-only Windows workstation (`AMD` CPU, `Python 3.12.8`, `ruff` lint/format verified) + Linux `x86_64` CPU test run (`3/3` in `tests/cpu/experimental/test_mega_mhc_split_barriers.py` with CPU-only PyTorch, `apache-tvm-ffi`, and `nvidia-cutlass-dsl`); upstream target `NVIDIA Blackwell` (`SM100` / `SM103` B300)
- **Layers:** Layer 3/6 (`prepare_mega_mhc` / `MegaMHCPlan` plan-creation contract in `flashinfer/experimental/deepgemm_mega_mhc/mega_mhc.py`) -> Layer 7/8 (`split_barriers` global VRAM synchronization lines stamped with `(launch_epochs[bid] + 1) * 128` and double-buffered by `launch_epochs[bid] % 2`) -> Layer 11 (Abstraction Boundary Analysis)

## Root Cause
1. **Unvalidated `split_barriers` / `launch_epochs` pairing:** Generated Mega-mHC kernels stamp barrier lines with `(launch_epochs[bid] + 1) * 128` and alternate arrival-counter parities via `launch_epochs[bid] % 2` to avoid host resets between launches. While PR `#7113` added `_claim_launch_epochs` to enforce grid agreement across plans sharing `launch_epochs`, `MegaMHCPlan.__init__` checked `split_barriers` only for dtype, shape, device, and contiguity.
2. **Stale barrier tag acceptance across independent epoch counters:** When Plan B shared Plan A's `split_barriers` while retaining its own `launch_epochs` (starting at `0`), B's first launch expected tag `128`—matching the completed stamp left by A's first launch—allowing B's readers to bypass synchronization and read stale intermediate data (`315/320` corrupted rows at `320` tokens on B300 without raising an error).

## Fix & Verification
- **Ownership & storage guard (`flashinfer/experimental/deepgemm_mega_mhc/mega_mhc.py`, `flashinfer/mega_mhc.py`):** Added `_claim_split_barriers(plan, split_barriers, launch_epochs)` alongside `_claim_launch_epochs`. Every plan registers its `split_barriers` storage (caller-owned or internal) together with its `launch_epochs` storage key via weak references; sharing `split_barriers` across live plans with different `launch_epochs` raises `ValueError`, sliced/offset views (`storage_offset() != 0` or partial storage) are refused, and docstrings specify zeroing `split_barriers` before re-pairing it with fresh `launch_epochs` once live owners are collected. Checked via `git grep` that no in-tree caller passes `split_barriers` explicitly.
- **Measured (CPU & static checks):** `3/3` unit tests in `tests/cpu/experimental/test_mega_mhc_split_barriers.py` passed on Linux `x86_64` (CPU-only PyTorch with `apache-tvm-ffi` and `nvidia-cutlass-dsl`); `ruff check` and `ruff format --check` passed on all 4 modified/added files.
- **Unmeasured (Delegated to Upstream CI):** Execution of the two CUDA regression tests in `tests/experimental/test_mega_mhc_generated.py` (`test_h4096_shared_split_barriers_require_shared_launch_epochs`, `test_h4096_split_barriers_must_own_its_whole_storage`) on `SM100` / `SM103` hardware.
