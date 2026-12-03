# CASE-015: vLLM `#71292` — OTLP gRPC Exporter Hardcoded `insecure=True` Overriding TLS & Env Vars (PR `#71294`)

- **Upstream Issue:** [`vllm-project/vllm#71292`](https://github.com/vllm-project/vllm/issues/71292)
- **Upstream Fix PR:** [`vllm-project/vllm#71294`](https://github.com/vllm-project/vllm/pull/71294) (Open, `MERGEABLE`, review feedback from `@paolo-perrone` addressed in `be3c23a`)
- **Layer / Subsystem:** Observability & Tracing (`vllm/tracing/otel.py` -> `get_span_exporter`)

## Symptom & Root Cause

`get_span_exporter()` instantiated the OpenTelemetry gRPC exporter with a hardcoded `insecure=True` (`OTLPGrpcExporter(endpoint=endpoint, insecure=True)`). While `opentelemetry-exporter-otlp-proto-grpc` (`1.45.3`) forces TLS for `https://` URLs regardless, the hardcoded flag overrode explicit `OTEL_EXPORTER_OTLP_TRACES_INSECURE=false` and `OTEL_EXPORTER_OTLP_INSECURE=false` settings for `http://`, `grpc://`, `dns:///`, and scheme-less (`host:port`) endpoints. Conversely, simply dropping the `insecure` argument would cause the SDK's `parsed_url.scheme == "http"` fallback to switch scheme-less (`localhost:4317`) and non-HTTP gRPC endpoints (`grpc://`, `dns:///`) without env vars from plaintext to TLS, dropping traces against plaintext collectors.

## Behavior Matrix

| Endpoint | `OTEL_EXPORTER_OTLP_*_INSECURE` | Before (`origin/main`) | After (`PR #71294` @ `be3c23a`) |
| :--- | :--- | :--- | :--- |
| `https://...` | any | TLS | TLS |
| `http://...` / `host:port` / `grpc://...` / `dns:///...` | `false` | plaintext | **TLS** |
| `http://...` / `host:port` / `grpc://...` / `dns:///...` | `true` | plaintext | plaintext |
| `host:port` / `grpc://...` / `dns:///...` | unset | plaintext | plaintext (backward-compatible) |
| `grpcs://...` | unset | plaintext | **TLS** (intentional: scheme requests TLS) |

## Fix & Verification

- Updated `vllm/tracing/otel.py` (`get_span_exporter`) to delegate TLS/insecure selection to the OpenTelemetry SDK while preserving the plaintext default when `urlparse(endpoint).scheme not in ("http", "https", "grpcs")` and no `INSECURE` environment variable is set (`be3c23a`).
- Added parameterized constructor-level tests in `tests/tracing/test_span_exporter.py` (**`15/15` passed** on CPU without GPU/network; isolated worktree verification against `origin/main` confirmed **`5/15` failed, `10/15` passed** across all four explicit `INSECURE=false` cases and `grpcs://`).
- Standalone CPU harness: [`harness/repro_71292_otel_grpc_tls.py`](../harness/repro_71292_otel_grpc_tls.py).
