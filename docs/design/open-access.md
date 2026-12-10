# Design note: open access mode

> Why the feature is shaped the way it is, and what it deliberately does not
> do. For usage instructions see the
> [operations manual, section 10](../06-operations-manual.md#10-open-access).

## Goal

Chat, vision, embedding and reranker models should be usable inside a
firewall-protected network without a valid API key. Clients set
`base_url=https://host/open/<model>/v1` and use the OpenAI API unchanged.
Access control rests **entirely** on the firewall in front.

## Functional requirements

**FR-1 Opt-in per model:** the field `open_access: bool = False` in
`ModelConfig`.

**FR-2 Type restriction:** available only for the model types `chat`,
`vision`, `embedding` and `reranker`. For STT/TTS/TTI the checkbox is disabled -
those types already use direct routes.

**FR-3 Client interface:**

```python
client = OpenAI(base_url="https://host/open/qwen-35-27b/v1", api_key="dummy")
client.chat.completions.create(model="qwen-35-27b", messages=[...])
```

Supported endpoints: `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/v1/rerank`, `/v1/models`.

**FR-4 Routing through Caddy, depending on the type:**

- for `chat` and `vision`: Caddy checks for a non-empty bearer token, replaces
  the Authorization header with the real master key and forwards to LiteLLM.
  LiteLLM sees a valid master key and routes normally, so spend tracking
  remains possible.
- for `embedding` and `reranker`: Caddy forwards straight to
  `vllm-<model>:8000`, bypassing LiteLLM. Rationale: LiteLLM does not support
  `/v1/rerank` as a first-class endpoint, and the direct route is leaner and
  more reliable for pooling models.

**FR-4a Path allowlist:** behind the prefix only the inference endpoints are
reachable (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages`, `/v1/embeddings`, `/v1/models`; for direct-routed types
`/v1/*`, `/rerank`, `/v2/rerank`, `/score`, `/pooling`). Everything else
answers 404. This matters because Caddy injects the master key on this route:
without the allowlist the LiteLLM management API (`/key/generate` and others)
would be reachable with admin rights by anyone inside the firewall.

**FR-5 No hard model isolation:** a client on `/open/qwen-35-27b/v1` can
technically send `model: "kimi-k25"` in the body and would reach that model.
Accepted in a firewall-protected context.

**FR-6 UI:** a checkbox in the add and manage tabs, disabled for STT/TTS/TTI
with an explanatory tooltip. Changing it triggers a Caddy reload.

**FR-7 Visibility:** the status table shows the open-access URL for
open-access models, marked as such. The standard URL stays visible too.

**FR-8 Kill switch:** a button in the LiteLLM & HTTPS tab sets every
`open_access` flag to `False`, regenerates the Caddyfile and reloads Caddy. Use
case: if the firewall fails or abuse is detected, every open route closes with
one click.

**FR-9 Persistence:** stored in `config.json`, defaulting to `False` for older
configs without the field.

## Non-goals

- no per-request rate limiting
- no spend tracking
- no hard isolation between open-access models (see FR-5)
- no support for STT/TTS/TTI, which already use direct routes
- no distinction between different open-access users in the log

## Security assessment

**Threat model.** In scope: access from clients inside the firewall without key
management. Out of scope: external access, which the firewall governs.

| Risk | Assessment | Mitigation |
|------|------------|------------|
| A firewall failure exposes the open-access routes | High | The kill switch (FR-8) closes them quickly |
| The master key appears in the Caddyfile | Low | The Caddyfile is already root-only |
| Access to non-released models through body manipulation | Medium | Documented in FR-5; accepted in a protected context |
| Abuse by internal clients without rate limiting | Medium | Caddy logs carry the remote IP for after-the-fact analysis |
| Empty bearer token | Excluded | The `^Bearer .+` regex requires at least one character |

**Effect on existing features.** The feature is purely additive. The existing
routes (`/v1/*` through LiteLLM, `/models/<n>/*` with direct keys), LiteLLM
auth, virtual keys, PostgreSQL and direct keys are entirely unchanged.
