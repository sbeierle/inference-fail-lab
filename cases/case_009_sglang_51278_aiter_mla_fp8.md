# Case 009 (Rev. 3): `sglang#51278` ? AITER MLA Decode FP8 (`SGLANG_AITER_MLA_PERSIST=0`) auf MI355X (`gfx950`)

- **Ticket:** https://github.com/sgl-project/sglang/issues/51278
- **Hardware / Modell:** AMD MI355X (`gfx950`), DeepSeek-V2-Lite-Chat (`num_head = 16`, `gqa_ratio = 16`, `page_size = 1`), `kv_cache_dtype = fp8_e4m3`, `SGLANG_AITER_MLA_PERSIST=0`, CUDA-Graph aktiv
- **Commits:** `sglang 21dae9b17ef1` / `ROCm/aiter 285579b6211b`
- **Ebenen:** Ebene 2 (SGLang Env-Flags, CUDA-Graph-Metadaten) $\rightarrow$ Ebene 6 (AITER Python-Wrapper `aiter/mla.py`) $\rightarrow$ Ebene 7 (ASM-Dispatcher `asm_mla.cu`, Katalog `hsa/gfx950/mla/mla_asm.csv`, Bin?rkernel `mla_a8w8_qh16_qseqlen1_gqaratio16.co`)
- **Reproducer:** [`repros/mla_qh16_fp8_split_repro.py`](../repros/mla_qh16_fp8_split_repro.py)

## Symptom
- Anfrage 1 liefert normale Ausgabe; ab Anfrage 2 degradiert der Output zunehmend zu Wiederholungs-M?ll (`0/50` auf GSM8K).
- Mit `SGLANG_AITER_MLA_PERSIST=1` (Standard) oder `bf16` KV-Cache tritt der Fehler nicht auf.

## Verifizierter Code-Pfad
1. `get_heuristic_kernel_mla` (`asm_mla.cu:164?219`) bricht ohne exakten Match hart mit `AITER_CHECK(false, ? "cannot get heuristic kernel!")` ab.
2. Auf `gfx95` mit `--attention-backend aiter` l?uft DeepSeek-V2-Lite ?ber `_fused_rope_cat_and_cache` (`python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:1116`, Gate `1342?1346`), wo `q_out_dtype` dem KV-Cache-Datentyp (`fp8`) entspricht (Ausnahme nur `num_head == 12`, Z. `472?480`).
3. Der Non-Persistent-Dispatch (`ps=0`) trifft damit exakt `fp8,fp8,gqa16,ps=0,qlen=1` $\rightarrow$ `mla_a8w8_qh16_qseqlen1_gqaratio16.co` (`hsa/gfx950/mla/mla_asm.csv` Zeile 14).

## Hypothesen
- **H1 (Hauptkandidat ? Split-Deckel unter CUDA-Graph ausgehebelt):**
  - Bei `PERSIST=0` leitet `get_meta_param` (`aiter/mla.py:1212`) die Splits aus `total_kv = kv_indices.shape[0]` ab. Unter CUDA-Graph ist `kv_indices` aber `cuda_graph_kv_indices` (`aiter_backend.py:3995`, Gr??e `max_bs * max_context_len` in Z. `3802`), wodurch der FP8-Deckel (`mla.py:367?378`) wirkungslos wird und die Split-Zahl beim Capture fixiert bleibt.
  - Stage 2 reduziert `min(splits, cdiv(seq_len, 64))` Splits (`mla.py:224?226`; `valid_split_count` wird auf `gfx950` nicht beschrieben). L?sst der `qh16`-FP8-Kernel hintere Splits unbeschrieben, liest Stage 2 uninitialisierte `logits`/`attn_lse`-Puffer aus dem Graph-Pool (`mla.py:1280, 1287`).
  - **Pr?zedenzfall in AITER (`v4_nm`):** `mla_decode_fwd_v4_nm` dokumentiert in `mla.py:2372?2381` ausdr?cklich, dass CUDA-Graph-Aufrufer mit capacity-sized Indizes die Split-Zahl selbst w?hlen m?ssen, und behebt in `mla.py:2643?2647` einen fr?heren `mgc`/Kernel-Tile-Mismatch. Im V3-`qh16`-FP8-Pfad fehlt beides.
- **H2 (Nebenkandidat ? KV-Zeile 0 nicht genullt):**
  - `k_buffer_flat[0].zero_()` (`aiter_backend.py:2296?2306`) ist durch `_use_mla_ps_kernel` gesch?tzt. Der Prefill-Pfad umgeht Index `0` mit dem Kommentar *"the 0 location will be made nan in cuda graph capture mode"* (`aiter_backend.py:6124?6152`, dort f?r `mha_batch_prefill`).
