# CASE-013: LiteLLM `#55509` ? OpenRouter Image-Only Model Routing & `input_references` Contract

- **Upstream Issue / PR:** `BerriAI/litellm#55498` -> PR `BerriAI/litellm#55509` (commit `bff9233`)
- **Layer:** API Gateway / Provider Protocol Translation (CPU, HTTP/OpenAPI)
- **Target Provider:** OpenRouter (`POST https://openrouter.ai/api/v1/images` vs. `/api/v1/chat/completions`)
- **Status:** PR `#55509` Open (`107/107` unit tests, Ruff baseline clean, OpenAPI + `respx` E2E verified)

## 1. Failure Mode & Why Mock Tests Alone Misled
LiteLLM routed all `openrouter/*` image requests to `/api/v1/chat/completions` (`modalities: ["image", "text"]`), which works for multimodal chat+image models (`google/gemini-*-image*`, `openai/gpt-5*-image*`) but fails on OpenRouter's 57 dedicated image-only models (`openai/gpt-image-*`, `black-forest-labs/flux*`, `bytedance-seed/seedream*`, `recraft/*`, `qwen/qwen-image*`, `krea/*`, `google/imagen-*`).

Two classic traps surfaced during implementation:
1. **Static prefix allowlists undercount real provider catalogs:** Matching only a handful of known families (`flux`, `imagen`, `seedream`, `gpt-image`) left 35 of 57 image-only models on `/chat/completions`.
2. **Assumed OpenAI endpoint parity (`404` trap):** Modeling `image_edit` after OpenAI's `/v1/images/edits` passes self-written unit mocks while failing 100% in production because OpenRouter exposes no `/api/v1/images/edits` route.

## 2. Zero-Cost Empirical Contract Verification (`401` vs. `404` + `openapi.json`)
Without spending API credits:
- Unauthenticated `POST https://openrouter.ai/api/v1/images/edits` -> **`404 Not Found`** (route does not exist).
- Unauthenticated `POST https://openrouter.ai/api/v1/images` -> **`401 Unauthorized`** (real route behind auth gate).
- Inspecting `https://openrouter.ai/openapi.json` confirmed that image-to-image / edits go through `POST /api/v1/images` with source images passed in `input_references` (`[{"type": "image_url", "image_url": {"url": "<data-or-https-url>"}}]`).

## 3. Fix Implemented (`bff9233`)
- Inverted `is_openrouter_dedicated_image_model()` to route to `POST /api/v1/images` by default unless the model matches OpenRouter's multimodal chat+image families or `mode == "chat"` in `model_cost`.
- Added `OpenRouterImagesAPIGenerationConfig` and `OpenRouterImagesAPIImageEditConfig` (wired into `ProviderConfigManager`), mapping single and multiple edit images to `input_references` and preserving `llm_provider-x-litellm-response-cost`.

## 4. Measured vs. Unmeasured
- **Measured:** `107/107` unit tests across `image_generation` and `image_edit`; 0 new Ruff findings vs. `main`; HTTP endpoint existence (`401` vs. `404`); `respx`-intercepted end-to-end `litellm.image_generation` and `litellm.image_edit` dry runs against local repo checkout.
- **Unmeasured:** Authenticated paid generation/edit roundtrip on OpenRouter (no funded API key on our side; noted transparently in the PR body).
