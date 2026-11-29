# Case 012: sglang#53652 – ROCm Native FP8 Quant Fallbacks with Token Padding (`17`)

- **Ticket:** https://github.com/sgl-project/sglang/issues/53652
- **Fix PR:** https://github.com/sgl-project/sglang/pull/53942 (`OPEN`)
- **Hardware / Modell:** AMD CDNA3 (`gfx942` / MI300X, `SGLANG_USE_AITER=0`), Qwen3.5 MoE FP8
- **Ebenen:** Ebene 2/6 (`apply_fp8_linear` `num_token_padding=17`) -> Ebene 6/7 (`fp8_kernel.py` native PyTorch fallbacks)

## Root Cause
When `cutlass_fp8_supported` is `False` on ROCm, `apply_fp8_linear` sets `pad_output=True` (`num_token_padding=17`), causing `scaled_fp8_quant` to allocate `output` and per-token `scale` with `max(17, M)` rows. With `SGLANG_USE_AITER=0`, `_native_dynamic_per_token_quant_fp8`, `_native_dynamic_per_tensor_quant_fp8`, and `_native_static_quant_fp8` copied `M`-row sources blindly into `17`-row buffers (`M=1` broadcast silently; `2 <= M <= 16` failed with row-dimension mismatch).

## Fix & Verification
- Sliced destination writes to `:M` (`scale[:M].copy_(...)`, `output[:M].copy_(...)`), deterministically zeroed `[M:]` for CUDA/HIP graph replay safety, and moved the fallbacks to module scope for CPU unit testing.
- **Measured (CPU `torch-2.15.0+cpu`):** `repro_53652_fp8_padding.py` confirms `45/60` shape failures (`M=2..16`) + `3/60` non-zero tails (`M=1`) on `main`, and `60/60` passes with the fix. Hardware run on MI300X unmeasured (delegated to AMD CI / reporter).
