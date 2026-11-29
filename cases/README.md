# Inference Fail Lab ? Case Index

Systematische Root-Cause- und Grenzfl?chen-Analysen entlang der 11 Ebenen des KI-Inferenz-Stacks (NVIDIA CUDA/FlashInfer & AMD ROCm/AITER).

| Case | Upstream Ticket | Hardware / Stack | Bruchstelle (11-Ebenen-Landkarte) | Kernbefund | Artefakte |
|---|---|---|---|---|---|
| **008** | [`vllm-project/vllm#68412`](https://github.com/vllm-project/vllm/issues/68412) | NVIDIA / vLLM (`causal_conv1d`) | **Ebene 2 $\rightarrow$ 7** (Contract Violation) | `pad_slot_id=-1` wird im Triton-Kernel ungepr?ft als Speicher-Offset verwendet $\rightarrow$ Out-of-Bounds Write vor den State-Tensor. | [Case 008](case_008_vllm_68412_causal_conv1d_oob.md) |
| **009** | [`sgl-project/sglang#51278`](https://github.com/sgl-project/sglang/issues/51278) | AMD MI355X (`gfx950`) / SGLang + AITER | **Ebene 2 $\rightarrow$ 6 $\rightarrow$ 7** (CUDA-Graph Split-Cap Bypass) | `cuda_graph_kv_indices` (`max_bs * max_context_len`) hebelt den FP8-Split-Deckel in `get_meta_param` aus; Stage 2 reduziert unbeschriebene Graph-Pool-Puffer. | [Case 009](case_009_sglang_51278_aiter_mla_fp8.md), [`repro`](../repros/mla_qh16_fp8_split_repro.py) |
