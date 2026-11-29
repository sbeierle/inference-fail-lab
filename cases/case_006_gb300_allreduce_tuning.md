# Forensik-Dossier Case 006: GB300 NVL AllReduce Fusion AUTO Crossover Defect

**Target:** `flashinfer-ai/flashinfer #6558`
**Datum:** 2026-10-27
**Hardware:** NVIDIA GB300 NVL (SM103), TP4 (1 Node), NVLink 5 (1.8 TB/s pro GPU)
**Komponenten:** `cake_gemm_allreduce.py`, `cake_gemm_allreduce_binding.cu`, `allreduce.py`
**Status:** Ungeloest / Offen (Needs-Triage seit 2 Wochen, 0 Kommentare, 0 Assignees)

---

## 1. Phaenomen & Messwerte (CUPTI, SM-Clock 2070 MHz)

Auf GB300 NVL (TP4) schlaegt `AUTO` bereits ab **1 MiB** (bzw. M > 16 Tokens bei H=8192 BF16) auf Two-Shot um:

| Tokens | Message Size | One-Shot (gemessen) | Two-Shot (gemessen) | AUTO (Ist) | Performance-Verlust |
|---|---|---|---|---|---|
| 16 | 256 KiB | **46.0 us** | 137.1 us | 58.6 us | 1.27x langsamer |
| 42 | 672 KiB | **44.4 us** | 100.7 us | **192.4 us** | **4.33x langsamer** (AUTO > Two-Shot!) |
| 90 | 1.4 MB | **47.4 us** | 119.9 us | **179.3 us** | **3.78x langsamer** |
| 168 | 2.6 MB | **41.7 us** | 102.0 us | **161.2 us** | **3.86x langsamer** |
| 186 | 2.9 MB | **44.0 us** | 90.1 us | **134.6 us** | **3.05x langsamer** |
| 2973 | 46.4 MB | 307.2 us | **218.4 us** | 219.0 us | Two-Shot gewinnt erst ab >21 MB |

**Impact:** Live-Serving-Verluste bei Standard-Modellen:
- DeepSeek-V4.1: 1.28x GPU-Time-Penalty
- GLM-5.3: 1.31x GPU-Time-Penalty
- MiniMax-M3: 1.99x GPU-Time-Penalty
- Nemotron-3-Ultra: 3.10x GPU-Time-Penalty

---

## 2. Root Cause Analyse

### A. Harte 16-Token-Sperre in Cake-JIT
In `cake_gemm_allreduce.py` (Zeile 21 und 68):
- Docstring: `(token_tile, twoshot) the fused kernel runs for num_tokens rows (one-shot to 16, two-shot above)`
- `cake_gemm_allreduce_binding.cu` (Zeile 51-62): Es existiert nur fuer `n16` ein One-Shot-Kernel:
  - `{4, 16, 0, &kernel_cake_blackwell_gemm_allreduce_oneshot_n16_bf16_ws4}`
  - `{4, 32, 1, &kernel_cake_blackwell_gemm_allreduce_twoshot_n32_bf16_ws4}` (erzwingt twoshot=1)

### B. Veraltetes Crossover-Modell (Hopper vs. Blackwell)
- Auf Hopper (NVLink 4, 900 GB/s) lag der Crossover bei ~1 MiB.
- Auf Blackwell (NVLink 5, 1.8 TB/s bidirektional) bleibt Multicast One-Shot durch die enorme Bandbreite bis **12-21 MB (M=768 bis 1344 bei H=8192)** ueberlegen.

### C. Host-Dispatch-Latenz im AUTO-Pfad
- Bei 672 KiB liegt AUTO bei 192 us, obwohl One-Shot 44 us und Two-Shot 100 us dauert.
- Die dynamische Routenwahl fuehrt zusaetzliche CPU-Overheads / Validierungen im JIT-Pfad aus.

---

## 3. Workaround & Fix

### Immediate Operator Workaround (vLLM / SGLang Engine Config)
Beim Erzeugen des FlashInfer-Workspace muss `force_oneshot_support=True` erzwungen werden:
```python
workspace = create_allreduce_fusion_workspace(
    backend="mnnvl",
    world_size=world_size,
    rank=rank,
    max_token_num=max_token_num,
    hidden_dim=hidden_dim,
    dtype=dtype,
    force_oneshot_support=True  # Verhindert 1-MiB-Fallback
)
```

### Upstream Code Fix
1. Generierung von One-Shot-Kernels fuer `n32`, `n64` und `n128` in Cake JIT (`cake_gemm_allreduce_kernels.cu`).
2. Verschiebung des Schwellenwerts in `select_route` fuer Blackwell SM100/SM103 auf M <= 1024.
