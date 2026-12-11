# Functional overview and usage

## Bilingual interface

The web UI is available in structurally identical German (`/de`) and English
(`/en`) versions. A switch in the header changes language and `/` redirects
based on the browser's Accept-Language header, with German as the default.
Switching loads the other app instance, so unsaved form input is lost. Log
lines written to the journal stay German regardless of the UI language, so they
match the console output.

## Overview

The LLM Manager is a web-based administration tool for large language models
and multimodal AI models on NVIDIA GPU servers. It handles deployment,
configuration and monitoring of vLLM containers through a Gradio web UI, with
no Kubernetes, no cloud dependencies and no complex orchestration.

The tool is a single file: **manager.py** (~11,000 lines), containing the web
UI, Docker control, MIG management, API key handling and multimodal routing,
plus one translation file (`i18n/en.json`).

## Core features

### 1. GPU discovery

On startup the manager detects automatically:

- number, type and VRAM of every NVIDIA GPU (via `nvidia-smi`)
- NVLink/NVSwitch topology between GPUs
- MIG partitions and their status
- system RAM and the recommended Docker shared memory size
- heterogeneous GPU configurations (e.g. 1x A100 80 GB + 2x H100 94 GB)

### 2. MIG (Multi-Instance GPU)

Partitions individual GPUs into isolated instances:

- **Supported profiles:** 1g.45gb, 2g.90gb, 3g.135gb, 4g.180gb (B200-specific)
- **Enable/disable:** through the MIG tab, with an automatic GPU reset
- **Create/delete instances:** up to 7 instances per GPU (1g profiles)
- **Model-to-MIG assignment:** small models (STT, TTS, 1.7B-4B) run on a MIG
  instance instead of a whole GPU
- **Persistence:** the MIG configuration is restored automatically after a
  reboot
- **Safety:** every running container on a GPU has to be stopped before MIG
  changes

### 3. Multimodal model types

Each model type gets its own routing, Docker image and API endpoints:

| Type | Examples | Image | Routing | API endpoint |
|------|----------|-------|---------|--------------|
| Chat (LLM) | Qwen3.5, Llama 3.3 | vllm-openai | LiteLLM `/v1/*` | `/v1/chat/completions` |
| Vision-language | Kimi-K2.5, Qwen3-VL | vllm-openai | LiteLLM `/v1/*` | `/v1/chat/completions` (with image) |
| Embedding | BGE, E5, Qwen3-Embedding | vllm-openai | LiteLLM `/v1/*` | `/v1/embeddings` |
| Reranker / scoring | Qwen3-Reranker, bge-reranker | vllm-openai | LiteLLM `/v1/*` | `/v1/rerank` |
| Speech-to-text | Qwen3-ASR | vllm-openai + whisper recipe | Direct `/models/<n>/v1/*` | `/v1/audio/transcriptions` |
| Realtime STT | Voxtral-STT | vllm-openai + audio recipe | Direct `/models/<n>/v1/*` | `/v1/audio/transcriptions` |
| Text-to-speech | Voxtral-TTS, Fish S2 Pro, Qwen3-TTS | vllm-omni | Direct `/models/<n>/v1/*` | `/v1/audio/speech` |
| Image generation | Flux2, GLM-Image | vllm-omni | Direct `/models/<n>/v1/*` | `/v1/images/generations` |

Chat, vision, embedding and reranker models all go through LiteLLM, so they
share one set of keys, limits and spend tracking. The default `extra_args` for
embedding and reranker models is `--runner pooling`.

### 4. Model management

- **Add a model:** HuggingFace model ID, GPU/MIG assignment, model type,
  quantisation (auto/fp8/awq/gptq/bitsandbytes), maximum context length, extra
  args, extra environment variables
- **Start/stop:** every model runs in its own Docker container
- **GPU assignment:** free GPUs and MIG instances are colour-coded; NVLink
  hints appear when TP > 1
- **Extra environment variables:** per-model env vars as KEY=VALUE per line
  (e.g. `VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8=1`)
- **Live logs:** container logs are viewable in the browser
- **Chat templates:** custom Jinja2 templates for models without a default one
- **Image override:** a custom Docker image per model, overriding the automatic
  selection
- **`--served-model-name`:** every model accepts both the short name and the
  HuggingFace ID

### 5. Routing architecture

Two routing paths, depending on the model type:

| Route | Auth | Target | Model types |
|-------|------|--------|-------------|
| `/v1/*` | LiteLLM (virtual keys + master) | LiteLLM -> vLLM | Chat, vision, embedding, reranker |
| `/models/<n>/v1/*` | Caddy (master + direct keys) | vLLM directly | STT, TTS, TTI |

Clients set:

- chat/vision/embedding/reranker: `base_url=https://host/v1`, `model=name`
- STT/TTS/TTI: `base_url=https://host/models/<n>/v1`

Direct routes expose the inference API under `/v1` only. Metrics, health and
the engine control endpoints of vLLM-Omni are not reachable from outside.

### 6. API key management

Three key types with different scopes:

| Type | Count | Stored in | Authenticated by | Scope |
|------|-------|-----------|------------------|-------|
| Master key | 1 | config.json | LiteLLM + Caddy | Everything |
| Direct-route keys | unlimited | config.json | Caddy expression matcher | `/models/<n>/v1/*` only |
| Virtual keys | unlimited | PostgreSQL | LiteLLM | `/v1/*` only (with spend tracking, RPM) |

- **Direct-route keys** are for internal applications and give no access to
  LiteLLM-routed models
- **Virtual keys** are for end users, with RPM limits, model restrictions and
  spend tracking
- **PostgreSQL** is set up automatically when the first virtual key is created
  (postgres:16-alpine, no port exposure, Docker network only)
- **Auto-setup:** the first click on "create user key" starts PostgreSQL,
  switches LiteLLM to the `-database` image and creates the key

### 7. LiteLLM proxy

Bundles chat, vision and embedding models behind one OpenAI-compatible API:

- a single `/v1/chat/completions` endpoint for every LiteLLM-routed model
- API key authentication (master key + virtual keys)
- virtual keys with RPM limits and spend tracking (requires PostgreSQL)
- the configuration is generated automatically from the active models
- automatic image selection: the standard image, or the `-database` variant
  when virtual keys are in use

### 8. HTTPS and Caddy

- automatic TLS certificates via Let's Encrypt or a custom ACME server
- IP-based access control for the admin UI
- multi-key authentication for direct routes (a Caddy expression matcher
  accepts the master key plus every direct key)
- reverse proxy: `/v1/*` -> LiteLLM, `/models/<n>/*` -> vLLM directly
- the endpoint column in the model table shows the full client URL per model

### 9. vLLM-Omni integration

For TTS and image generation models:

- automatic use of the `vllm/vllm-omni` image
- multi-stage pipelines through `--deploy-config` (a YAML file inside the
  image)
- deploy configs offered in the UI include qwen3_tts, voxtral_tts,
  fish_qwen3_omni, cosyvoice3, voxcpm2, glm_tts, indextts2, higgs_audio_v2,
  mimo_audio, bagel, glm_image and qwen3_omni_moe; any other file under
  `vllm_omni/deploy/` can be named in the extra args
- the whole inference API of the container is reachable under
  `/models/<n>/v1/`, including the endpoints of current Omni releases:
  `/v1/audio/speech`, `/v1/audio/speech/stream`, `/v1/audio/voices`,
  `/v1/images/generations`, `/v1/images/edits`, `/v1/videos` and `/v1/realtime`
- entrypoint override (`entrypoint=[]`) for consistent container starts
- the `--omni` flag is set automatically
- the default TTS stage config is `qwen3_tts.yaml`, overridable through extra
  args

### 10. Recipe images

For model types that need additional Python packages:

| Recipe | Additional packages | Used for |
|--------|--------------------|----------|
| whisper | openai-whisper, librosa, soundfile, pydub, soxr | Qwen3-ASR (speech_to_text) |
| audio | mistral_common, librosa, soundfile, pydub, soxr | Voxtral STT (realtime_stt) |

Recipes are built as a Docker layer on top of the base image, producing tags
like `vllm/vllm-openai:v0.35.0-whisper`.

### 11. GPU calculator (scenario explorer)

A scenario explorer rather than a plain memory calculator:

- Input: HuggingFace model ID (the real parameter count is read from the
  safetensors index, not estimated), GPU type (A100/H100/B200), GPU count,
  context length, batch size (concurrent sequences), optionally KV cache fp8
- GPU type and count are prefilled from the detected hardware
- Output: the possible splits across TP / EP / DP / replicas for the chosen
  hardware
- KV cache demand depends on the architecture and is shown as a band. The exact
  figure comes from vLLM's own profiling at startup.

### 12. HuggingFace cache management

- overview of downloaded models with their cache size
- download status in real time
- selective cache cleanup of individual models
- **Pre-download:** pull models into the cache via `huggingface-cli download`
  without using a GPU. Useful for large models (a 1 TB MoE, say) that will be
  deployed later. The download runs in a temporary background container.

### 13. Energy monitoring

- real-time GPU power draw (watts) per GPU
- session-based tracking with token throughput and efficiency (Wh per 1000
  tokens)
- historical power charts (up to a 2 h buffer) and CSV export

### 14. Recovery after a reboot

**Automatically at manager startup:** the manager checks which models have
status "running" and starts them, along with all infrastructure (PostgreSQL,
LiteLLM, Caddy, monitoring), without manual intervention. Output goes to the
console (`journalctl -u gpu-llm-manager`).

**Manually:** the status tab has a restore button for cases where containers
were stopped by hand or a second restore is needed.

The restore runs in six steps:

1. restore the MIG partitions
2. start PostgreSQL (for virtual keys)
3. start every model with status "running" (replicas included)
4. start or refresh LiteLLM
5. refresh the Caddy/HTTPS config (including open-access and Grafana routes)
6. restore monitoring (Prometheus + Grafana + DCGM, if enabled)

### 15. Infrastructure safety

Measures against system hangs caused by container operations:

- `stop_postgres()` never removes the container or the volume, so data survives
- `safe_restart_litellm()` waits 3 s between stop and start and never touches
  PostgreSQL or Caddy
- PostgreSQL exposes no port and is reachable only inside the Docker network
- `DATABASE_URL` exists only as an environment variable, never in a YAML config
- health check with a 60 s timeout for database migrations

### 16. Open access mode

For chat, vision, embedding and reranker models on firewall-protected networks:

- a per-model "open access" checkbox in the add and manage tabs
- an additional route `/open/<model>/v1/*` that accepts any non-empty bearer
  token and exposes the inference endpoints only
- Caddy replaces the client token with the real master key and forwards to
  LiteLLM, so spend tracking still works
- clients use the standard OpenAI API unchanged
- a kill switch ("disable all open access") in the LiteLLM & HTTPS tab turns
  every open-access route off immediately
- no rate limiting and no spend tracking on open-access routes. Security rests
  entirely on the firewall in front of the server.
- the existing authenticated paths (`/v1/*` with virtual keys,
  `/models/<n>/v1/*` with direct keys) are unaffected

### 17. Benchmark

An integrated performance test for running chat models:

- measures directly against the vLLM container, without proxy overhead (with
  replicas it goes through LiteLLM, so load balancing is exercised)
- configurable: request count, concurrency, max tokens, prompt
- results: TTFT (P50/P95/P99), overall latency, tokens/second, requests/second
- warmup requests run before the actual measurement, followed by a progressive
  ramp-up and a sustained phase

### 18. Replicas and load balancing

For high throughput on machines with several GPUs:

- configurable per model: a replica slider (1-8) in the add and manage tabs
- with replicas > 1 the manager creates N identical containers across the
  assigned GPUs (one GPU per replica)
- LiteLLM routes to the least busy replica automatically
- clients see a single model name; load balancing is transparent
- validation: the GPU count has to divide evenly by the replica count
- the status table shows a replica counter (4/4, or 3/4 on partial failure)
- if one replica fails the others keep serving; LiteLLM detects the failure
- works on heterogeneous machines too (e.g. 4 replicas on 4x H100 while the
  A100s serve other models)

### 19. Grafana monitoring

Integrated monitoring with Prometheus, Grafana and the NVIDIA DCGM exporter:

- start, stop and config update through the monitoring tab
- Prometheus scrapes every running vLLM container and LiteLLM automatically
- the NVIDIA DCGM exporter collects GPU metrics (power, temperature, VRAM,
  utilisation)
- Grafana is reachable at `https://host/grafana/` (admin-IP protected) or at
  `localhost:3000` through an SSH tunnel
- `model_name` and `model_type` labels on every metric, so aggregation survives
  model changes
- configurable retention (30-365 days)
- the Prometheus config is refreshed automatically when models start or stop
- restored after a reboot (step 6 of the restore flow)

Four dashboards are provisioned:

- **LLM Overview:** total token usage (input/output), tokens over time per
  model, throughput, TTFT P95, GPU power, KV cache, requests/s
- **LLM Per-Model Detail:** cumulative input/output tokens, tokens over time
  (input and output separately), TTFT/latency P50/P95/P99, throughput, queue
  wait time, prefix cache hit rate
- **LLM Model Comparison:** multi-select comparison of TTFT, latency,
  throughput and token usage
- **LLM Energy & GPU:** GPU power, temperature, utilisation and VRAM per GPU,
  total power, efficiency (Wh per 1k tokens)

### 20. Alias hostnames (server migration)

For migrating models from another server while keeping the original URL:

- a DNS alias (CNAME) points the old hostname at the GPU server
- Caddy creates its own server block per alias, with an automatic TLS
  certificate
- a restricted LiteLLM virtual key is created per alias that can serve only
  that one model. Spend tracking and RPM limits work for every model type.
- other models on the server are not reachable through the alias
- clients keep using the same base URL and model name, so nothing changes on
  their side

Workflow: add the alias in the LiteLLM & HTTPS tab, set the DNS CNAME, and
clients continue to use the old URL.

### 21. Consistency check

Compares the target state in `config.json` with the actual state of the running
containers. The check itself is read-only.

- **Six divergence types:** **A** a configured model is not running · **B** a
  container with no config entry (unmanaged) · **C** args/env differ · **D**
  image differs · **E** GPU/MIG assignment differs · **F** replica count
  differs
- **Adopt actual into config:** for types C/D/E/F the running state of one
  aspect can be written into `config.json`, with an automatic backup. Running
  containers are left alone, so the change takes effect on the next start and
  costs no downtime.
- **Ignore unmanaged containers:** type B containers can be added to an ignore
  list so they stop being reported
- secrets are masked in the output by default, with an optional clear-text
  toggle
- **Per-replica target state:** for models with replicas the target is computed
  per replica, using that replica's GPU slice and the `--max-num-seqs` derived
  from it, so replica containers are compared against what the start path
  actually built for them.
- if the GPU count does not divide evenly by the replica count, a config error
  entry appears with the same message the start path emits

### 22. Per-model vLLM version (mixed operation)

Each model can carry its own **vLLM version** - a Docker tag such as `v0.34.0`.
Empty means: use the global default from the Updates tab.

- resolution happens centrally: `image_override` -> per-model version -> global
  version -> fallback constant
- for Omni models (TTS, image) the value names the `vllm/vllm-omni` tag
- for recipe models (STT) the recipe base tag follows the per-model version,
  producing e.g. `vllm/vllm-openai:v0.34.0-whisper`
- the status table shows the target version in the **vLLM** column (pinned
  models are marked) and, where they differ, the actual version of the running
  container
- "pull images" and the image overview cover every image referenced by a model,
  not just the four global ones
- "apply updates" restarts only models whose target image actually changes. A
  pinned model keeps running uninterrupted when the global version changes.

Saving shows an informational hint (not an error) when the per-model and global
versions sit on different minor lines. Mixed operation is intentional; the hint
exists for transparency.

### 23. LiteLLM aliases

One model can be reachable under several LiteLLM names with **fixed parameter
bundles**. Applications then pick a name instead of setting parameters, which
prevents sampling values and thinking configuration from drifting apart.

Aliases are maintained in the **LiteLLM aliases (YAML)** field as a list:

```yaml
- name: llm3-med                 # full alias name (required)
  params:                        # optional: top-level litellm_params
    temperature: 1.0
    top_p: 0.95
    presence_penalty: 0.0
  extra_body:                    # optional: complete extra_body dict
    top_k: 20
    min_p: 0.0
    repetition_penalty: 1.0
    chat_template_kwargs:
      enable_thinking: true
      reasoning_effort: medium
      preserve_thinking: false
```

Generator behaviour:

- **every alias and every replica** gets its own entry in
  `litellm_config.yaml`, so load balancing across replicas applies per alias
  automatically
- the replica's base parameters (`model`, `api_base`, `timeout`, including the
  `litellm_extra` merge) are copied, `params` is merged on top, and
  `extra_body` is set as a **complete dict** rather than deep-merged
- `model_info` is inherited from the base model
- aliases follow the model status: they appear only for a running model, and
  only when the model type is routed through LiteLLM
- an alias with the same name as **its own base model** replaces that base
  entry. The default name then carries the bundle too, instead of the router
  switching between deployments with and without parameters.

Alias names have to be unique among themselves, against all model names and
against other models' aliases; a violation is rejected on save. The names
appear in the status table next to the base model.

Design background and test plan: [design/litellm-aliases.md](design/litellm-aliases.md).

### 24. Model security analysis

Checks downloaded model repositories for security risks before deployment:

- detects: execution of system commands, data exfiltration, external API calls,
  unsafe deserialisation, suspicious URLs
- input by HuggingFace model ID, or picked from the configured models
- prerequisite: the model has to be in the cache already (pre-download)
- result is a Markdown report with a copy button

### 25. Marking of AI-generated content

Text and audio that models generate can be marked in a machine-readable way:

- **text:** vLLM embeds a statistical watermark while sampling. Each model has
  one mode: off (the default), strict (every output is marked, enforced by
  vLLM) or managed (marked without restricting operation: temperature 0 and
  explicitly approved aliases stay unmarked)
- **audio:** vLLM-Omni marks generated audio with AudioSeal
- a table in the Marking tab shows per model and alias what happens to the
  output and who can use it, together with live counters
- a detector container checks text against every model and key profile that
  ever marked output; it can be published over HTTPS with per-requester
  detection keys
- a self-test and an exportable evidence report

Overview with diagrams: [08-marking.md](08-marking.md). Design background
and limits: [design/watermarking.md](design/watermarking.md).

## Usage

### Access

The manager binds exclusively to `127.0.0.1:7860`.

On the server itself: `http://localhost:7860` (redirects to `/de/` or `/en/`
based on browser language).

Remotely, through an SSH tunnel:

```bash
ssh -L 7860:localhost:7860 user@gpu-server
# then open http://localhost:7860 in your local browser
```

### Tabs

| Tab | Purpose |
|-----|---------|
| Status | Model overview, start/stop, endpoint URLs |
| Energy monitor | GPU power, sessions, CSV export |
| Add model | Configure new models (type, GPUs, MIG, extra args, env vars) |
| Manage | Change parameters, view logs, delete |
| MIG | Manage GPU partitioning |
| Model cache | HF cache, download status, pre-download |
| LiteLLM & HTTPS | Proxy configuration, HTTPS setup, open-access kill switch, alias hostnames |
| API keys | Master key, direct-route keys, virtual keys (PostgreSQL) |
| Settings | HF token, paths |
| GPU calculator | Scenario explorer: TP/EP/DP/replica splits from the real parameter count |
| Consistency | Target/actual comparison between config.json and running containers (read-only, with selective adoption) |
| Updates | Image versions (vLLM, vLLM-Omni, LiteLLM, Caddy), recipe builds |
| Monitoring | Prometheus + Grafana (start/stop/config/retention/dashboards) |
| Benchmark | Performance tests (TTFT, latency, throughput) |
| Security | Scan a model repository for malicious code before deployment |
| Marking | Watermark mode per model, detector, self-test, evidence report |
| Chat | Built-in chat test |

### Typical workflow

1. **Set the HuggingFace token** (Settings)
2. **Configure the Docker images** (Updates) - vLLM v0.35.0, vLLM-Omni v0.34.0,
   LiteLLM v1.113.1
3. **Optional: set up MIG** - partition a GPU for small models (STT, TTS)
4. **Add a model** - model ID, GPUs/MIG, type, extra args, env vars
5. **Start the model** (Status) - the container is created and started
6. **Enable LiteLLM** - the proxy for chat/vision/embedding
7. **Set up HTTPS** - Caddy with a TLS certificate
8. **Create API keys** - direct keys for applications, virtual keys for users
9. **Test** - call the API endpoints

### Using the API

Chat model (through LiteLLM):

```bash
curl https://host/v1/chat/completions \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen-35-27b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Embedding model (through LiteLLM):

```bash
curl https://host/v1/embeddings \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-embed", "input": "Hello world"}'
```

Reranker model (through LiteLLM):

```bash
curl https://host/v1/rerank \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-reranker",
    "query": "What is the capital of Germany?",
    "documents": ["Berlin is the capital.", "Paris is the capital of France."]
  }'
```

Speech-to-text (direct route):

```bash
curl -X POST https://host/models/qwen3-asr/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-..." \
  -F "file=@audio.wav" -F "model=qwen3-asr"
```

Text-to-speech (direct route):

```bash
curl -X POST https://host/models/voxtral-tts/v1/audio/speech \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world!", "voice": "casual_male"}' \
  --output output.wav
```

Python SDK:

```python
from openai import OpenAI

# Chat/vision/embedding through LiteLLM:
client = OpenAI(base_url="https://host/v1", api_key="sk-...")
response = client.chat.completions.create(
    model="kimi-k25",
    messages=[{"role": "user", "content": "Hello!"}]
)

# STT through the direct route:
client_asr = OpenAI(base_url="https://host/models/qwen3-asr/v1", api_key="sk-...")
transcript = client_asr.audio.transcriptions.create(
    model="qwen3-asr", file=open("audio.wav", "rb")
)

# Open access (any key, firewall-protected network):
client_open = OpenAI(base_url="https://host/open/qwen-35-27b/v1", api_key="anything")
response = client_open.chat.completions.create(
    model="qwen-35-27b",
    messages=[{"role": "user", "content": "Hello"}]
)
```

## Supported models

Everything vLLM v0.35.0 and vLLM-Omni v0.34.0 support, including:

**Chat/reasoning:** Meta Llama 3.1/3.2/3.3, Qwen 2.5/3/3.5, Mistral/Mixtral,
DeepSeek V2/V3, GLM-4, Gemma 2, Phi-3/4, Kimi-K2.5

**Vision-language:** Qwen3-VL, Kimi-K2.5-NVFP4, LLaVA, InternVL, MiniCPM-V

**Speech-to-text:** Qwen3-ASR (via the whisper recipe), Whisper

**Text-to-speech (vLLM-Omni):** Voxtral-4B-TTS, Fish Speech S2 Pro, Qwen3-TTS
(CustomVoice, Base, VoiceDesign), CosyVoice3, MiMo-Audio

**Image generation (vLLM-Omni):** Flux2-dev, GLM-Image, HunyuanImage3, Bagel,
LongCat-Image

## Known limitations

- NVIDIA GPUs only (no AMD ROCm, no Intel)
- Docker images are officially x86_64 only
- no multi-node operation - only GPUs inside a single server
- the web UI binds to localhost only; access through an SSH tunnel or
  HTTPS/Caddy
- vLLM-Omni requires its own image line, versioned independently of standard
  vLLM
- marking: images are not marked; audio marking can be switched off by the
  client of a direct route; short or heavily edited text may not be detectable
- vision models: vLLM cannot fetch external image URLs, so clients have to send
  base64 data URIs
