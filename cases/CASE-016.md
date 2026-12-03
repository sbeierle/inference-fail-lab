# CASE-016: vLLM `#71281` — Mooncake PD with One-Sided MTP Derives Incompatible Hybrid GDN/Attention KV Layouts

- **Upstream Issue:** [`vllm-project/vllm#71281`](https://github.com/vllm-project/vllm/issues/71281) (Root cause & exact byte formula confirmed by issue author `@Luo-root`; triggered upstream PRs `#71336` and `#71467`)
- **Layer / Subsystem:** Disaggregated P/D KV Transfer & Hybrid KV Allocator (`vllm/model_executor/layers/mamba/mamba_utils.py`, `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`)

## Symptom & Root Cause

Running `Qwen/Qwen3.5-4B` (hybrid Gated DeltaNet + Full Attention, BF16, `TP=PP=1`) with `MooncakeConnector` and one-sided MTP (`num_speculative_tokens=0` on Prefill, `4` on Decode) passes startup on both roles, then fails on the first request with HTTP `200` + SSE `InternalServerError`:
`Mooncake KV region length mismatch for homogeneous TP at region 0: local=2162688, remote=2228224` (`528 * 4096` vs. `544 * 4096`).

Static analysis (`main` @ `429733c`) proved that the `528` vs. `544` block sizes come from the **GDN conv-state shape depending on `num_speculative_tokens`** (`mamba_utils.py`: `(conv_dim, conv_kernel - 1 + num_spec)`), not from the MTP layer's own KV spec:

| Component (`Qwen/Qwen3.5-4B`) | Prefill (`num_spec=0`) | Decode (`num_spec=4`) |
| :--- | ---: | ---: |
| **GDN Conv-State** `8192 × (3 + n) × 2 B` | `49,152 B` (`(8192, 3)`) | `114,688 B` (`(8192, 7)`) |
| **GDN SSM-State** `32 × 128 × 128 × 4 B` | `2,097,152 B` | `2,097,152 B` |
| **Total / `4096 B` per full-attn token** | `524` | `540` |
| **Derived block size (rounded to multiple of 16)** | **`528`** (`2,162,688 B`) | **`544`** (`2,228,224 B`) |

## Implications & Upstream Impact

1. **Decode-only MTP:** Forcing `--block-size 544` aligns outer attention page sizes, but GDN conv states still differ in tensor shape (`(8192, 3)` vs. `(8192, 7)`).
2. **Prefill-only MTP:** `_prepare_transfer_regions` calls `_align_transfer_regions` with `allow_partial_layers=(meta.remote_pp_size != self.pp_size)` (`False` at `PP=1`), failing on the producer's unmatched MTP draft layer.
3. **Handshake Blindness:** `layout_id` is a random `secrets.randbits` token rather than a config fingerprint, so incompatible P/D workers report healthy until the first request.
4. **Confirmed Downstream & Upstream Impact:** Issue author `@Luo-root` confirmed the exact derivation, dropped block-size forcing workarounds, added a downstream admission guard, and opened [`vllm-project/vllm#71336`](https://github.com/vllm-project/vllm/pull/71336) (speculative-depth handshake check), while `@WhiteJonas` opened [`vllm-project/vllm#71467`](https://github.com/vllm-project/vllm/pull/71467) (per-layer Mamba shape/dtype/alignment check) referencing our `528/544` derivation.
- Standalone CPU harness: [`harness/repro_71281_mooncake_hybrid_mtp.py`](../harness/repro_71281_mooncake_hybrid_mtp.py).
