# Changelog

All notable changes to this project are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0]

### Changed

- **Rerankers are served through LiteLLM** (`/v1/rerank`), like chat, vision
  and embedding models, with the same keys, limits and spend tracking.
  Open-access routes and alias hostnames for embedding and reranker models go
  through LiteLLM as well; an alias hostname gets a restricted virtual key.
- **Managed marking mode leaves sampling to the client.** Requests with
  temperature 0 are served and not marked. The temperature floor applies in
  strict mode only.
- Marking is set up on first use: without a marked model there is no policy,
  no file and no mount.
- The UI is built for Gradio 6 (copy buttons through `buttons=["copy"]`,
  chatbot in message format by default).
- Direct routes forward the inference API under `/v1`. Metrics, health and
  the engine control endpoints of vLLM-Omni stay on the Docker network.
- `config.json` and the Caddyfile are written with mode 0600.
- LiteLLM reads the master key from its container environment; the config
  file refers to it by name.
- LiteLLM is pinned to v1.113.1 (both images), Prometheus to v3.16.0 and
  Grafana to 13.4.0.
- The installer reads the image names it prints from `manager.py` and leaves
  image versions in `config.json` empty, so the manager defaults apply.
- The Updates tab shows the built-in default version of each component.
- The RPM limit of an alias hostname is passed to LiteLLM as `rpm_limit`.
- The Grafana panels for Omni models read the `vllm_omni:` metric family of
  vLLM-Omni 0.34.
- The quantisation choices are auto, fp8, awq and gptq, the methods vLLM 0.35
  accepts from that list.
- The check of the extra arguments knows the tool-call parsers of vLLM 0.35
  and names `--task` and `--stage-configs-path` as no longer accepted.

- Caddy forwards canonical paths only. A path with dot segments or empty
  segments (`/v1/../x`, `//v1/x`) is answered with 403 on the main hostname
  and 404 on an alias hostname.
- `/v2/rerank` is served next to `/v1/rerank` on the main hostname and on
  alias hostnames.
- One function names the vLLM containers for the container start, the Caddy
  upstreams and the LiteLLM config. Model names are stored without repeated
  or leading and trailing hyphens.
- An alias hostname must be a plain DNS name, differ from the main hostname
  and point to a model that is served through LiteLLM.

### Added

- `docs/08-marking.md`: a reference chapter on marking with three diagrams
  (producing marked text, checking a text, audio).
- `tests/`: requests are followed through the generated Caddyfile, the
  generated LiteLLM config and the container start arguments. The tests cover
  which key opens which route, unusual paths and headers, and the agreement of
  names and ports across the three layers. CI runs them.

### Removed

- The direct route `/models/<name>/v1/rerank`.

## [1.2.0]

### Added

- **Marking of AI-generated content.** A text watermark per model with one
  setting: off, strict (enforced by vLLM, no exceptions) or managed (marked,
  exceptions through aliases with `watermark: false` for keys that list the
  alias). The Marking tab shows per model and alias what happens to the output
  and who can use it, with live counters.
- A LiteLLM policy callback that removes client opt-outs, keeps sampling in a
  range that can carry a watermark, guards exempt aliases and adds `x-ai-*`
  response headers. It fails closed.
- A detector container without GPU, an optional public endpoint
  `/watermark/detect` with detection keys and per-key rate limits, and
  `/watermark/info`.
- Audio watermark (AudioSeal) for TTS models in strict mode.
- Self-test and an exportable evidence report.
- On open-access routes a request is bound to the model of the route while the
  policy callback is active.

### Changed

- Starting LiteLLM recreates the container, so its mounts match the
  configuration. PostgreSQL is not touched.
- CI compiles the two programs that are embedded as string constants.

## [1.1.0]

### Changed

- **Built for the current upstream lines:** vLLM 0.35, vLLM-Omni 0.34 and
  Caddy 2.11.9. A model can still pin its own version.
- `--gpu-memory-utilization` is left to vLLM for standard models. vLLM sizes
  the extensible KV cache from the memory that is free after warmup. Set the
  flag in the extra args when a GPU is shared.
- Recipe builds install into the uv-managed virtualenv of current images and
  fall back to `pip --break-system-packages`.
- The version dropdowns list plain release tags only.
- The Omni deploy directory falls back to the fixed source path in the image.

### Added

- Deploy configs GLM TTS, VoxCPM 2, Qwen3 TTS (high concurrency), IndexTTS 2
  and Higgs Audio v2.

### Removed

- The `TRANSFORMERS_CACHE` environment variable (replaced by `HF_HOME`).

## [1.0.1]

### Changed

- **Open-access routes forward the inference endpoints only** and require a
  non-empty bearer token (401 without one, 404 for any other path). After
  upgrading, use "reload Caddy".
- `trust_remote_code` is off by default for new models.
- Repository links in `CITATION.cff` and the issue templates point to the
  published repository.
- Comments in the generated Caddyfile are English.

## [1.0.0]

Initial release.

### Added

- **Model management.** Deploy models as Docker containers from a HuggingFace
  ID: GPU or MIG assignment, model type, quantisation, context length, extra
  vLLM arguments and per-model environment variables. Live container logs,
  custom Jinja2 chat templates and a per-model image override.
- **Eight model types**, each with its own image and routing: chat,
  vision-language, embedding, reranker, speech-to-text, realtime STT,
  text-to-speech and image generation.
- **Two-path routing.** Chat, vision and embedding go through a LiteLLM
  gateway under `/v1/*`; rerankers, STT, TTS and image generation are routed
  straight to their vLLM container under `/models/<name>/v1/*`, because
  LiteLLM cannot serve `/v1/rerank` as a first-class endpoint.
- **API key management** with three scopes: a master key, direct-route keys
  for internal applications, and LiteLLM virtual keys with RPM limits, model
  restrictions and spend tracking. PostgreSQL is provisioned automatically when
  the first virtual key is created.
- **HTTPS through Caddy** with automatic certificates via Let's Encrypt or a
  custom ACME server, an IP allowlist for the admin area, and multi-key
  authentication for the direct routes.
- **MIG lifecycle management**: enable, partition and disable, with GPU-type
  specific presets, safety checks against running containers, an overall time
  budget on the restore path, and persistence across reboots.
- **Replicas and load balancing.** N identical containers per model across the
  assigned GPUs, with LiteLLM routing least-busy. Clients see a single model
  name.
- **Per-model vLLM version.** Each model can pin its own Docker tag, resolved
  as `image_override` -> per-model version -> global version -> fallback
  constant. Applying updates restarts only what actually gets a different
  image, so a pinned model keeps running when the global version changes.
- **LiteLLM aliases.** One model reachable under several names, each with a
  fixed bundle of sampling parameters and `chat_template_kwargs`, generated per
  alias and per replica.
- **Open access mode** for firewall-protected networks: an opt-in per-model
  route accepting any non-empty bearer token, with a kill switch that closes
  every open route at once.
- **Alias hostnames** for server migration, with a virtual key restricted to
  the single target model.
- **Consistency check.** A read-only comparison between `config.json` and the
  running containers across six divergence types, with selective adoption of
  the actual state into the config. The target state is computed per replica.
- **Model security analysis.** A static scan of downloaded model repositories
  for pickle files, `auto_map`, system commands, data exfiltration and
  suspicious URLs, before deployment.
- **Benchmarks** with warmup, progressive ramp-up and a sustained phase,
  reporting TTFT and latency percentiles, token and request throughput.
- **Energy monitoring.** Live GPU power draw, session-based tracking with token
  throughput and efficiency in Wh per 1000 tokens, historical charts and CSV
  export.
- **Grafana monitoring.** Prometheus, Grafana and the NVIDIA DCGM exporter,
  with four provisioned dashboards and a scrape config that refreshes on every
  model start and stop.
- **GPU calculator.** A scenario explorer that reads the real parameter count
  from the safetensors index and shows viable TP/EP/DP/replica splits for the
  available hardware.
- **HuggingFace cache management** including pre-download of models without
  occupying a GPU.
- **Recovery after reboot.** MIG, PostgreSQL, models, LiteLLM, Caddy and
  monitoring are restored automatically at manager startup, and on demand from
  the status tab.
- **Bilingual user interface**, German under `/de` and English under `/en`,
  with language selection from `Accept-Language` and a switch in the header.
  Translations live in `i18n/en.json` and are verified by
  `tools/check-i18n.py`, which derives its test cases from the source via AST.
- **`install.sh`** for Ubuntu, Debian, RHEL, Rocky, AlmaLinux, Fedora,
  openSUSE and WSL2: checks driver, Docker, container toolkit and Python,
  creates the virtualenv and the systemd unit, and verifies that port 7860 is
  not reachable from outside.
