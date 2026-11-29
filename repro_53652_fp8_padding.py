"""CPU-Repro fuer sgl-project/sglang#53652 (ROCm, SGLANG_USE_AITER=0).

Bildet den Pfad apply_fp8_linear -> scaled_fp8_quant (HIP-Zweig) ->
_native_dynamic_per_token_quant_fp8 nach. Die drei native Fallbacks sind
1:1 aus python/sglang/kernels/ops/quantization/fp8_kernel.py (main) kopiert.

Kein GPU noetig. Laeuft mit jeder torch-Version, die float8 kennt (>= 2.1).
Aufruf:  python repro_53652_fp8_padding.py
"""
from typing import Optional

import torch

# MI300 (gfx942) nutzt e4m3fnuz; Abschnitt 106 in fp8_kernel.py
fp8_dtype = torch.float8_e4m3fnuz
fp8_max = torch.finfo(fp8_dtype).max
fp8_min = -fp8_max

# apply_fp8_linear: ROCm hat kein cutlass_fp8 -> pad_output=True -> 17
OUTPUT_PADDING = 17


# ---------------------------------------------------------------- ORIGINAL (main)
def _native_dynamic_per_token_quant_fp8(output, input, scale):
    M, N = input.shape
    eps = 1e-12
    absmax = input.abs().max(dim=1, keepdim=True).values
    absmax = torch.clamp(absmax, min=eps)
    scale_val = absmax / fp8_max
    scale.copy_(scale_val)
    output_data = torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype)
    output.copy_(output_data)


def _native_dynamic_per_tensor_quant_fp8(output, input, scale):
    eps = 1e-12
    absmax = input.abs().max()
    absmax = torch.clamp(absmax, min=eps)
    scale_val = absmax / fp8_max
    scale.view(-1).copy_(scale_val.view(-1))
    output_data = torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype)
    output.copy_(output_data)


def _native_static_quant_fp8(output, input, scale):
    output_data = torch.clamp(input / scale, fp8_min, fp8_max).to(fp8_dtype)
    output.copy_(output_data)


# ---------------------------------------------------------------- FIX-VORSCHLAG
def _fixed_dynamic_per_token_quant_fp8(output, input, scale):
    M = input.shape[0]
    eps = 1e-12
    absmax = input.abs().max(dim=1, keepdim=True).values
    absmax = torch.clamp(absmax, min=eps)
    scale_val = absmax / fp8_max
    scale[:M].copy_(scale_val)
    output[:M].copy_(torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype))
    if output.shape[0] > M:  # Padding-Zeilen deterministisch nullen (graph-sicher)
        scale[M:].zero_()
        output[M:].zero_()


def _fixed_dynamic_per_tensor_quant_fp8(output, input, scale):
    M = input.shape[0]
    eps = 1e-12
    absmax = torch.clamp(input.abs().max(), min=eps)
    scale_val = absmax / fp8_max
    scale.view(-1).copy_(scale_val.view(-1))
    output[:M].copy_(torch.clamp(input / scale_val, fp8_min, fp8_max).to(fp8_dtype))
    if output.shape[0] > M:
        output[M:].zero_()


def _fixed_static_quant_fp8(output, input, scale):
    M = input.shape[0]
    output[:M].copy_(torch.clamp(input / scale, fp8_min, fp8_max).to(fp8_dtype))
    if output.shape[0] > M:
        output[M:].zero_()


# ---------------------------------------------------------------- scaled_fp8_quant (HIP, aiter aus)
def scaled_fp8_quant(input, scale=None, num_token_padding=None,
                     use_per_token_if_dynamic=False, fixed=False):
    assert input.ndim == 2
    shape = input.shape
    if num_token_padding:
        shape = (max(num_token_padding, input.shape[0]), shape[1])
    output = torch.empty(shape, device=input.device, dtype=fp8_dtype)
    if scale is None:
        if use_per_token_if_dynamic:
            scale = torch.empty((shape[0], 1), device=input.device, dtype=torch.float32)
            (_fixed_dynamic_per_token_quant_fp8 if fixed else _native_dynamic_per_token_quant_fp8)(output, input, scale)
        else:
            scale = torch.empty(1, device=input.device, dtype=torch.float32)
            (_fixed_dynamic_per_tensor_quant_fp8 if fixed else _native_dynamic_per_tensor_quant_fp8)(output, input, scale)
    else:
        (_fixed_static_quant_fp8 if fixed else _native_static_quant_fp8)(output, input, scale)
    return output, scale


def run(mode, fixed, Ms=range(1, 21), N=64):
    torch.manual_seed(0)
    fails = []
    for M in Ms:
        x = torch.randn(M, N, dtype=torch.float32) * 3
        kw = dict(num_token_padding=OUTPUT_PADDING, fixed=fixed)
        if mode == "per_token":
            kw["use_per_token_if_dynamic"] = True
        elif mode == "static":
            kw["scale"] = torch.tensor([0.05])
        try:
            q, s = scaled_fp8_quant(x, **kw)
            # Gueltige Zeilen gegen ungepaddete Referenz pruefen
            kw_ref = dict(kw, num_token_padding=None, fixed=False)
            q_ref, s_ref = scaled_fp8_quant(x, **kw_ref)
            assert torch.equal(q[:M].float(), q_ref.float()), "Werte weichen ab"
            if mode == "per_token":
                assert torch.equal(s[:M], s_ref), "Scales weichen ab"
        except Exception as e:
            fails.append((M, f"{type(e).__name__}: {e}"))
    return fails


if __name__ == "__main__":
    print("torch", torch.__version__, "| padding =", OUTPUT_PADDING)
    for fixed in (False, True):
        print("\n=== ", "FIX" if fixed else "ORIGINAL (main)", " ===")
        for mode in ("per_token", "per_tensor", "static"):
            fails = run(mode, fixed)
            bad = [m for m, _ in fails]
            print(f"{mode:11s}: {20 - len(fails):2d}/20 ok | Fehler bei M = {bad or '-'}")
            if fails:
                print(f"             Beispiel M={fails[0][0]}: {fails[0][1]}")
    # Exakte Fehlermeldung aus dem Issue: Ziel 17 Zeilen, Quelle 6 Zeilen
    try:
        scaled_fp8_quant(torch.randn(6, 64), num_token_padding=17, use_per_token_if_dynamic=True)
    except RuntimeError as e:
        print("\nM=6, padding=17 ->", e)
