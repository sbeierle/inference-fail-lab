# CASE-015: vLLM `#71292` — OTLP gRPC Exporter Hardcoded `insecure=True` Overriding TLS & Env Vars (PR `#71294`)

- **Upstream Issue:** [`vllm-project/vllm#71292`](https://github.com/vllm-project/vllm/issues/71292)
- **Upstream Fix PR:** [`vllm-project/vllm#71294`](https://github.com/vllm-project/vllm/pull/71294) (Open, `MERGEABLE`)
- **Layer / Subsystem:** Observability & Tracing (`vllm/tracing/otel.py` -> `get_span_exporter`)

## Symptom & Root Cause

`get_span_exporter()` instantiated the OpenTelemetry gRPC exporter with a hardcoded `insecure=True` (`OTLPGrpcExporter(endpoint=endpoint, insecure=True)`). While modern `opentelemetry-exporter-otlp-proto-grpc` (`1.45.3`) forces TLS for `https://` URLs regardless, the hardcoded flag overrode explicit `OTEL_EXPORTER_OTLP_TRACES_INSECURE=false` and `OTEL_EXPORTER_OTLP_INSECURE=false` settings for `http://` and scheme-less (`host:port`) endpoints. Conversely, simply dropping the `insecure` argument would flip scheme-less endpoints like `localhost:4317` (with no insecure env var set) from plaintext to TLS and drop traces against plaintext local collectors.

## Behavior Matrix

| Endpoint | `OTEL_EXPORTER_OTLP_*_INSECURE` | Before (`origin/main`) | After (`PR #71294`) |
| :--- | :--- | :--- | :--- |
| `https://...` | any | TLS | TLS |
| `http://...` / `host:port` | `false` | plaintext | **TLS** |
| `http://...` / `host:port` | `true` | plaintext | plaintext |
| `host:port` | unset | plaintext | plaintext (backward-compatible) |

## Fix & Verification

- Updated `vllm/tracing/otel.py` (`get_span_exporter`) to delegate TLS/insecure selection to the OpenTelemetry SDK while preserving the plaintext default when a scheme-less endpoint is used without any `INSECURE` environment variable.
- Added `tests/tracing/test_span_exporter.py` (`9/9` passed on CPU without GPU/network; verified `2` `INSECURE=false` failures against `origin/main` and `2` scheme-less regression failures against an unguarded removal).
- Standalone CPU harness: [`harness/repro_71292_otel_grpc_tls.py`](../harness/repro_71292_otel_grpc_tls.py).
