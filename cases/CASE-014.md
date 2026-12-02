# CASE-014: TensorRT-LLM `#23077` — Trace-Replay Steady-State Window End in Completion Order (PR `#23140`)

- **Upstream Issue:** [`NVIDIA/TensorRT-LLM#23077`](https://github.com/NVIDIA/TensorRT-LLM/issues/23077)
- **Upstream Fix PR:** [`NVIDIA/TensorRT-LLM#23140`](https://github.com/NVIDIA/TensorRT-LLM/pull/23140) (Approved by NVIDIA collaborator `@brnguyen2`)
- **Layer / Subsystem:** Benchmarking & Telemetry (`examples/scaffolding/trace_replay/metrics.py`)

## Symptom & Root Cause

`compute_steady_state_window` computed the steady-state window end timestamp `end_s` by indexing `session_end_offset_s` in admission order (`admission_order[n_sessions - excl_count]`) rather than completion order. Whenever an earlier-admitted session ran longer than later-admitted sessions (out-of-order completion), selecting `end_s` by admission rank picked the long-tail session's completion instead of the `(N - excl + 1)`-th completion where active concurrency drops below `excl_count`, leaking the drain phase into steady-state throughput metrics.

- **Example (`starts=[0,0,1,2,3]`, `ends=[1,2,3,10,4]`, `excl_count=2`):**
  - Admission-order index `5 - 2 = 3` returned `end_s = 10.0` (including the drain tail).
  - Completion-order `sorted(session_end_offset_s)[3]` returns `end_s = 4.0`.

## Fix & Verification

- Updated `examples/scaffolding/trace_replay/metrics.py` (`compute_steady_state_window`) to select `end_s = sorted(session_end_offset_s)[n_sessions - excl_count]` and updated docstrings/README comments.
- Added unit tests in `tests/unittest/scaffolding/test_trace_replay_metrics.py` covering out-of-order completion, FIFO completion, and insufficient session counts; verified locally by NVIDIA collaborator (`3/3` passed) and approved.
- Standalone CPU harness: [`harness/repro_23077_steady_state_window.py`](../harness/repro_23077_steady_state_window.py).
