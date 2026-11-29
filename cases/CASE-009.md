# 🔍 CASE-009: SGLang `#53652` — ROCm `SGLANG_USE_AITER=0` Native FP8 Quant Fallbacks with Token Padding (`17`)

- **Target:** AMD CDNA3 (`gfx942` / MI300X, ROCm with `SGLANG_USE_AITER=0`, Qwen3.5 MoE FP8)
- **Subsystem:** `python/sglang/kernels/ops/quantization/fp8_kernel.py`, `test/registered/unit/layers/quantization/test_fp8_native_fallback_padding.py`
- **Upstream Links:** Issue `sgl-project/sglang#53652` | Fix PR `sgl-project/sglang#53942`
- **Status:** 🟡 Upstream Fix PR `#53942` Open (CPU-verified; awaiting AMD CI / MI300X confirmation)

## 1. Cross-Layer Root Cause
1. **Dispatch & Padding Contract (Layer 2/6):** On ROCm where `cutlass_fp8_supported` is `False`, `apply_fp8_linear` sets `pad_output=True` (`num_token_padding=17`). `scaled_fp8_quant` allocates `output` and per-token `scale` buffers with `max(17, M)` rows.
2. **Unbounded Buffer Copy (Layer 6/7):** With `SGLANG_USE_AITER=0`, `_native_dynamic_per_token_quant_fp8` (and sister fallbacks `_native_dynamic_per_tensor_quant_fp8`, `_native_static_quant_fp8`) executed `scale.copy_(scale_val)` and `output.copy_(output_data)` with `M`-row sources into `17`-row buffers:
   - `M = 1` silently broadcast `(1, 1)` across all 17 rows (masking the bug at `--cuda-graph-max-bs-decode 1`).
   - `2 <= M <= 16` raised a row-dimension mismatch (`17` vs `6` in the issue report) during both CUDA/HIP graph capture and eager concurrent decode.
   - `M >= 17` remained unpadded and succeeded (prefill).

## 2. Fix & Verification Boundaries (`sglang#53942`)
- **Minimal Fix:** Copy only the valid `M` rows (`scale[:M].copy_(...)`, `output[:M].copy_(...)`) and deterministically zero the padded tail (`scale[M:].zero_()`, `output[M:].zero_()`) for graph replay safety; move the three fallbacks to module scope for CPU unit testing.
- **Measured on CPU (`torch-2.15.0+cpu`):** `harness/repro_53652_fp8_padding.py` reproduced `45/60` shape failures (`M = 2..16` across all 3 modes) plus `3/60` non-zero padded tails (`M = 1`) on `main`; patched fallbacks pass `60/60` against unpadded references.
- **Unmeasured:** Hardware execution on MI300X (`TestScaledFp8QuantPaddingHip`, gated via `@unittest.skipUnless(is_hip(), ...)`).
