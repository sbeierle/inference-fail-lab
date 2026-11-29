# Case 008: `vllm#68412` ? Out-of-Bounds Write bei `pad_slot_id=-1` in `causal_conv1d_fn`

- **Ticket:** https://github.com/vllm-project/vllm/issues/68412
- **Stack / Modell:** vLLM (`c9780337c791`), Hybrid-/Mamba-Architekturen (`causal_conv1d`)
- **Ebenen:** Ebene 2 (vLLM Scheduler / Padding-Slot-Vertrag) $\rightarrow$ Ebene 7 (Triton-Kernel `causal_conv1d_fn`)

## Symptom
- Speicherkorruption / Out-of-Bounds Write bei gepaddeten Decode-Batches (`pad_slot_id = -1`).

## Root Cause (Schnittstellen-Vertragsbruch)
1. **Caller-Seite (Ebene 2):** vLLM markiert Padding-Slots in `cache_indices` mit dem Sentinel-Wert `-1` (`pad_slot_id = -1`).
2. **Kernel-Seite (Ebene 7):** Der Triton-Kernel `causal_conv1d_fn` pr?ft im Speicherzugriff nicht auf `slot_idx >= 0` (bzw. `slot_idx != pad_slot_id`), sondern multipliziert `-1` direkt mit dem State-Stride und schreibt vor den Anfang des State-Tensors im GPU-Speicher.
