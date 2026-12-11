# Architecture and internals

## Bilingual UI layer

`create_app(lang)` builds one Gradio instance per language. A transparent
facade translates component text during construction, using the external
translation file `i18n/en.json` (German is both the source language and the
dictionary key; entries containing placeholders are compiled into line patterns
on load). Display text produced by the manager classes passes through a
line-by-line translator at the display boundary. If the file is missing the
application starts normally and shows German text under `/en`.

`main()` mounts both instances through FastAPI under `/de` and `/en`. The
auto-restore runs exactly once per process, guarded at module level, and
registry lookups are cached with a short TTL so that building two instances
does not double the network traffic. Set `LLM_MANAGER_I18N_DEBUG=1` to log
strings that reach the display layer without a translation.

## System architecture

```
+--------------------------------------------------------------------------+
|  Client (browser / API)                                                  |
|  http://localhost:7860  <-- SSH tunnel -->  GPU server                   |
|  https://hostname/v1/*                                                   |
|  https://hostname/models/<name>/v1/*                                     |
+----------------------------------+---------------------------------------+
                                   |
+----------------------------------v---------------------------------------+
|  GPU server                                                              |
|                                                                          |
|  +------------------------------------------+                            |
|  |  manager.py (Gradio web UI)              |  Port 7860                 |
|  |  - GPU discovery + MIG management        |  (127.0.0.1 only)          |
|  |  - Docker orchestration                  |                            |
|  |  - API key management (3 key types)      |                            |
|  |  - Multimodal routing                    |                            |
|  |  - Energy monitoring                     |                            |
|  +------------------+-----------------------+                            |
|                     | Docker API (Unix socket)                           |
|  +------------------v------------------------------------------------+   |
|  |  Docker network: llm-network (bridge)                             |   |
|  |                                                                   |   |
|  |  +-------------+ +-------------+ +--------------+ +-----------+   |   |
|  |  | vllm-qwen35 | | vllm-kimi   | | vllm-qwen3   | | vllm-flux |   |   |
|  |  | GPU 1       | | GPU 4-7 TP4 | | -asr         | | GPU 2     |   |   |
|  |  | Chat        | | Vision-lang | | MIG 0:0      | | ImgGen    |   |   |
|  |  | vllm-openai | | vllm-openai | | vllm+whisper | | vllm-omni |   |   |
|  |  +------+------+ +------+------+ +------+-------+ +-----+-----+   |   |
|  |         +-------+-------+               |               |         |   |
|  |                 | LiteLLM route         | direct route  |         |   |
|  |  +--------------v--------------+        |               |         |   |
|  |  |  litellm-proxy              |        |               |         |   |
|  |  |  /v1/* -> chat/vision/embed |        |               |         |   |
|  |  |  litellm-database:v1.113.1   |       |               |         |   |
|  |  |  :4000 (Docker-internal)     |       |               |         |   |
|  |  +--------------+--------------+        |               |         |   |
|  |                 |                       |               |         |   |
|  |  +--------------v-----------------------v---------------v------+  |   |
|  |  |  caddy-proxy                                                |  |   |
|  |  |  :443 (HTTPS)                                               |  |   |
|  |  |  /v1/*         -> litellm-proxy:4000  (LiteLLM auth)        |  |   |
|  |  |  /models/<n>/* -> vllm-<n>:8000       (Caddy multi-key auth)|  |   |
|  |  +-------------------------------------------------------------+  |   |
|  |                                                                   |   |
|  |  +--------------+                                                 |   |
|  |  |  litellm-db  |  PostgreSQL 16 (for virtual keys)               |   |
|  |  |  :5432       |  No port exposure, Docker network only          |   |
|  |  |  Volume:     |  litellm-db-data (persistent)                   |   |
|  |  +--------------+                                                 |   |
|  +-------------------------------------------------------------------+   |
|                                                                          |
|  +------------------------------------------+                            |
|  |  /raid/hf-cache (or /var/lib/llm-cache)  |                            |
|  |  Shared HuggingFace cache                |                            |
|  |  (volume-mounted into every vLLM container)                           |
|  +------------------------------------------+                            |
+--------------------------------------------------------------------------+
```

## Component overview

### manager.py internal structure

| Layer | Classes / functions | Responsibility |
|-------|--------------------|----------------|
| GPU discovery | `GPUDiscovery`, `GPUInfo`, `NVLinkPair` | Hardware detection, NVLink topology, MIG detection |
| MIG manager | `MIGManager` | Enable/disable MIG, create/delete instances, persistence |
| Data model | `ModelConfig`, `AppConfig` | Configuration as Python dataclasses, including extra_env, direct_route_keys, db_password |
| Docker control | `DockerManager` | Container lifecycle, image selection (standard/Omni/recipe/database), networking |
| Configuration | `ConfigManager` | JSON persistence, model CRUD, GPU assignment |
| Cache | `CacheManager` | HuggingFace hub cache: inventory, download status, cleanup |
| Energy | `EnergyMonitor`, `PowerSample`, `EnergySession` | GPU power via nvidia-smi, token counting |
| Routing | `generate_caddyfile()` | Caddy config with multi-key auth, direct routes, expression matchers |
| LiteLLM | `update_litellm_config()` | YAML generation from the active models, PostgreSQL setup |
| API keys | `_litellm_api()`, `_get_litellm_url()` | LiteLLM management API (container IP resolution) |
| Marking | `watermark_mode()`, `generate_watermark_policy()`, `WATERMARK_LITELLM_CALLBACK`, `WATERMARK_DETECTOR_SERVER` | Watermark flag and key file, LiteLLM policy, detector; see [design/watermarking.md](design/watermarking.md) |
| Web UI | `create_app()` | Gradio interface: tabs, event handlers, live updates |

## Routing architecture

### Two-path routing

```
Client request
    |
    v
  Caddy (:443)
    |
    +-- /v1/*  --------------------->  litellm-proxy:4000
    |   Auth: LiteLLM (virtual keys + master)
    |   -> /v1/chat/completions, /v1/embeddings, /v1/models
    |   LiteLLM routes internally to: vllm-<model>:8000
    |
    +-- /models/<name>/*  ---------->  vllm-<name>:8000
        Auth: Caddy (master + direct-route keys)
        Caddy strips the prefix:
        /models/<name>/v1/audio/speech -> /v1/audio/speech
        -> STT, TTS, image generation
```

### Caddy multi-key auth

For direct routes Caddy accepts several keys through an expression matcher:

```caddy
@auth_voxtral_tts expression `{http.request.header.Authorization} == "Bearer sk-master..." || {http.request.header.Authorization} == "Bearer sk-dir-app1..."`
```

With only one key (no direct keys configured) a simple header match is used
instead.

A direct route forwards the inference API only. Two matchers in front of the
key check answer everything else with 404:

```caddy
@notapi_voxtral_tts not path /v1/*
respond @notapi_voxtral_tts "Not found" 404
@ctl_voxtral_tts path /v1/omni/*
respond @ctl_voxtral_tts "Not found" 404
```

Metrics, health and the engine control endpoints of vLLM-Omni stay on the
Docker network.

### Canonical paths only

Caddy matches a path in its normalised form but forwards it as it was sent.
Every site block therefore starts with a guard that takes paths with dot
segments or empty segments (`/v1/../x`, `/x/%2e%2e/v1/y`, `//v1/x`) out of
routing; they end in the catch-all (403 on the main hostname, 404 on an alias
hostname). An upstream only ever sees the path that the matching route names.

### One name per container

`vllm_container_name()` derives the Docker name of a model or replica
(`vllm-<name>`, `vllm-<name>-<i>`). The container start, the Caddy upstreams
and the `api_base` entries of the LiteLLM config all call it.

### Request-path tests

`tests/test_request_path.py` generates the Caddyfile and the LiteLLM config
for one scenario and follows requests through them: Caddy is interpreted by
`tests/caddy_sim.py` (the subset of Caddy the generator uses, taken from the
Caddy source), LiteLLM is reduced to its key check and route classes, and the
container layer is the arguments the manager passes to Docker. The tests hold
a table of which key reaches which route, send unusual paths and headers
through every route, and compare names and ports across the layers. They do
not replace `caddy validate` on a host.

### Open access routing

For models with `open_access: true` the manager generates an additional Caddy
route:

```
/open/<model>/v1/* -> Caddy requires a non-empty bearer token (401 otherwise)
                   -> only the inference endpoints pass (404 otherwise)
                   -> Caddy replaces the header: Authorization: Bearer <MASTER_KEY>
                   -> LiteLLM -> vLLM container
```

The client token is never passed to LiteLLM; Caddy injects the real master key
through `header_up Authorization`. The path allowlist is what keeps that key
away from the LiteLLM management API. Spend tracking remains possible, because
LiteLLM sees a valid key and logs the calls.

Limitations: available only for chat, vision, embedding and reranker. No spend
tracking, no rate limiting. Security has to come from a firewall in front.

### Alias hostnames

For migrated servers the manager generates separate Caddy server blocks:

```
llm3.example.org {
    /v1/*, /v2/rerank
          -> Caddy replaces the header: Authorization: Bearer <VIRTUAL_KEY>
          -> LiteLLM validates the virtual key (only model "llm3" allowed)
    /*    -> 404 (no access to other endpoints)
}
```

The virtual key is restricted to exactly one model, so other models on the
same server are unreachable through the alias hostname. The key is generated
when the alias is created and deleted when it is removed. This works the same
way for chat, vision, embedding and reranker models. Models on a direct route
(STT, TTS, image generation) cannot get an alias hostname. The hostname has to
be a plain DNS name other than the main hostname.

## MIG management

### Supported profiles (B200)

| Profile | VRAM | Compute slices | Max instances per GPU |
|---------|------|----------------|-----------------------|
| 1g.45gb | ~45 GB | 1/7 | 7 |
| 2g.90gb | ~90 GB | 2/7 | 3 |
| 3g.135gb | ~135 GB | 3/7 | 2 |
| 4g.180gb | ~180 GB | 4/7 | 1 |

### MIG workflow

```
1. Select a GPU (it has to be free of containers)
2. Enable MIG:      nvidia-smi -i <gpu> --mig 1
3. GPU reset:       nvidia-smi -i <gpu> -r
4. Create instances: nvidia-smi mig -i <gpu> -cgi <profile> -C
5. Persist the MIG config to /opt/gpu-llm-manager/mig_config.json
6. Start a model on a MIG instance: mig_device="0:0"
```

### Container GPU passthrough with MIG

```python
# The MIG device is passed as NVIDIA_VISIBLE_DEVICES
environment = {"NVIDIA_VISIBLE_DEVICES": "MIG-<uuid>"}
# No device_requests (replaced by the MIG UUID)
```

## Docker container management

### Network

Every managed container runs in the `llm-network` bridge network. Docker's
internal DNS lets containers talk to each other by name.

### Container naming and labels

```
vllm-<model>         # e.g. vllm-kimi-k25, vllm-qwen3-asr
litellm-proxy        # LiteLLM proxy
litellm-db           # PostgreSQL for virtual keys
caddy-proxy          # Caddy reverse proxy

Labels:
  managed-by: gpu-llm-manager
  model-name: <model>
  model-type: <type>
```

The `managed-by` label is how the manager finds its own containers for cleanup
and decommissioning. Changing its value orphans every already-running
container.

### Central image resolution

Image selection lives in **one** helper:
`DockerManager.resolve_model_image(model) -> ResolvedImage`. It is used by the
start path, the target-state computation, the pull flow, the image overview,
`apply_updates` and the pre-download.

Resolution order (the first matching rule wins):

| # | Source | Example | `source` |
|---|--------|---------|----------|
| 1 | the model's `image_override` | `my-registry/vllm:dev` | `override` |
| 2 | the model's `vllm_version` | `v0.27.0` -> `vllm/vllm-openai:v0.27.0` | `model` |
| 3 | the global version in `config.json` | `vllm_version` / `vllm_omni_version` | `global` |
| 4 | the `DEFAULT_*_IMAGE` constant | fallback in code | `default` |

For Omni models (`uses_omni_runtime`) `vllm_version` names the
`vllm/vllm-omni` tag rather than `vllm/vllm-openai`.

`ResolvedImage` distinguishes `image` (what to actually use, recipe suffix
included) from `base_image` (the pull target, without the suffix). For recipe
models the base tag follows the **resolved per-model version** rather than the
global default: an STT model with `vllm_version = v0.27.0` expects and builds
`vllm/vllm-openai:v0.27.0-whisper`. Recipe images are always built, never
pulled.

**Mixed operation.** This is what lets a single model move to a different vLLM
version without touching the global default - the case the feature was built
for (one model needing Transformers >= 5.8 and therefore a newer image, while
a MoE model stays on the 0.20 line).

### Shared helpers for replicas

`get_replica_names()`, `split_gpus_for_replicas()`,
`validate_replica_layout()` and `build_replica_model()` live at module level
and are shared by the start path, `apply_updates` and the consistency report.
They sit at module level rather than inside `create_app` because
`DockerManager` cannot reach a closure there. For models with `replicas > 1`
the report computes the target per replica through
`build_replica_model(model, i)` - exactly the shape `start_model` hands to
`start_vllm_container`. Deriving the layout twice would make the report flag
correctly running containers as divergent.

### vLLM container configuration

**One single function** - `DockerManager.build_vllm_command()` - builds the
command for both model classes. Both the start path (`start_vllm_container`)
and the consistency tab's target computation (`compute_expected_spec`) call it.
The start logic is no longer mirrored by hand, so drift between the two is
structurally impossible.

Standard models (chat/vision/embedding/reranker):

```
entrypoint=[]  # overrides the Docker ENTRYPOINT for ALL containers
vllm serve <hf_id>
--served-model-name <name> <hf_id>
--tensor-parallel-size <num_gpus>
--host 0.0.0.0 --port 8000
--max-num-seqs <num_gpus x 64>
--max-num-batched-tokens <max(8192, max_model_len/2)>
--max-model-len <configured>
```

The `--model <hf_id>` flag is deliberately not used: vLLM 0.27 marks it as
deprecated and announces its removal. The positional style works on every vLLM
image from v0.14.1 onward, all of which carry
`ENTRYPOINT ["vllm","serve"]`, so it is both forward- and
backward-compatible. The choice is invisible to the consistency comparison -
`--model` is listed in `_ARG_IGNORE`, so a container started in `--model` style
and one started in positional style both report "in sync" against the same
target.

`--enable-chunked-prefill` and `--enable-prefix-caching` are **not injected**:
they are engine defaults as of the V1 engine. Models that carry them explicitly
in `extra_args` keep working - the flags are still passed through, they are
simply not set by default and not compared (both are in `_ARG_IGNORE`).

Omni models (TTS / image generation):

```
entrypoint=[]  # official Omni images define no entrypoint
vllm serve <hf_id> --omni
--served-model-name <name> <hf_id>
--tensor-parallel-size <num_gpus>
--deploy-config <deploy-dir>/<config>.yaml
--gpu-memory-utilization 0.90   # only without a deploy config
```

`<deploy-dir>` is not hard-coded. `resolve_omni_deploy_dir()` determines the
directory once per image tag with a short probe container
(`python3 -c "import vllm_omni ..."`, 60 s timeout) and caches the result in
memory. If the lookup fails, or the image is not present locally,
`OMNI_DEPLOY_DIR_DEFAULT`
(`/usr/local/lib/python3.12/dist-packages/vllm_omni/deploy`) applies with a
warning in the log. The path is therefore independent of the image's Python
version and package layout.

### Image defaults

| Component | Default image | Configurable |
|-----------|---------------|--------------|
| vLLM | `vllm/vllm-openai:v0.35.0` | yes, in the Updates tab |
| vLLM-Omni | `vllm/vllm-omni:v0.34.0` | yes, in the UI |
| LiteLLM | `ghcr.io/berriai/litellm-database:v1.113.1` | yes, in the UI |
| LiteLLM (no DB) | `ghcr.io/berriai/litellm:v1.113.1` | automatic when no db_password is set |
| Caddy | `caddy:2.11.9` | yes, in the UI |
| PostgreSQL | `postgres:16-alpine` | fixed |

The `DEFAULT_*_IMAGE` constants in the code are only a fallback. What actually
runs is the version set in the Updates tab and stored in `config.json`.

## Replicas and load balancing

With `replicas > 1` the manager creates N identical vLLM containers for the
same model:

- GPUs are split evenly: 4 GPUs / 4 replicas = 1 GPU per replica
- container naming: `vllm-<model>-0`, `vllm-<model>-1`, and so on
- LiteLLM config: N entries with the same `model_name` but different
  `api_base` URLs
- routing: least-busy - LiteLLM sends to the replica with the fewest active
  requests
- no direct routes when replicas > 1 (LiteLLM path only)
- Prometheus scrapes each replica with its own `replica` label

## Monitoring architecture

Three containers plus one host service:

```
+------------------+    scrape    +-------------------+
| Prometheus       |------------->| vLLM containers   |
| llm-network      |     15s      | :8000/metrics     |
| :9090 (internal) |              +-------------------+
|                  |    scrape
|  prometheus.yml  |------------->+-------------------+
|  (generated)     |     15s      | DCGM exporter     |
+--------+---------+   (via the   | host network      |
         |            gateway IP) | :9400/metrics     |
         | datasource             | -r localhost:5555 |
+--------v---------+              +--------+----------+
| Grafana          |                       | connects to
| llm-network      |              +--------v----------+
| :3000 (localhost)|              | nvidia-dcgm       |
| 4 dashboards     |              | host service      |
+------------------+              | localhost:5555    |
                                  +-------------------+
```

- the DCGM exporter runs in the host network, because DCGM cannot initialise
  inside a container while the host service is active
- it connects to the host DCGM service through `-r localhost:5555`
- Prometheus reaches the exporter through the llm-network gateway IP, which is
  determined dynamically
- the iptables rule `DOCKER-USER -p tcp --dport 9400 -j ACCEPT` permits that
  access
- `prometheus.yml` is regenerated on every model start and stop and reloaded
  through the `/-/reload` API
- Grafana provisioning: the datasource and four dashboard JSON files are
  generated from Python code at startup
- metric labels: `model_name`, `model_type`, and optionally `replica`, so
  aggregation survives model changes
- DCGM metrics: `DCGM_FI_DEV_POWER_USAGE`, `DCGM_FI_DEV_GPU_TEMP`,
  `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED/FREE`

## API key system

### Three-tier architecture

```
+---------------------------------------------------------+
| Master key                                              |
| Stored in:  config.json                                 |
| Validated by: LiteLLM (as LITELLM_MASTER_KEY)           |
|               + Caddy (in the expression matcher)       |
| Scope: EVERYTHING                                       |
+---------------------------------------------------------+
| Direct-route keys (sk-dir-...)                          |
| Stored in:  config.json -> direct_route_keys[]          |
| Validated by: the Caddy expression matcher              |
| Scope: /models/<n>/v1/* (STT, TTS, TTI)                 |
| No spend tracking, no RPM limits                        |
+---------------------------------------------------------+
| Virtual keys (sk-...)                                   |
| Stored in:  PostgreSQL (litellm-db)                     |
| Validated by: the LiteLLM API                           |
| Scope: /v1/* (chat, vision, embedding)                  |
| With spend tracking, RPM limits, model restrictions     |
+---------------------------------------------------------+
```

### LiteLLM management API

The manager talks to LiteLLM through its management API rather than Docker DNS,
because the manager runs on the host:

```python
# Determine the container IP from the Docker network
container = docker_client.containers.get("litellm-proxy")
ip = container.attrs["NetworkSettings"]["Networks"]["llm-network"]["IPAddress"]
url = f"http://{ip}:4000/key/generate"
```

Endpoints used: `/key/generate`, `/key/list?return_full_object=true`,
`/key/delete`, `/health`.

## Security model

### Network isolation

```
Internet --X--> :7860 (web UI)        127.0.0.1 ONLY
Internet --X--> :4000 (LiteLLM)       Docker-internal (no port mapping)
Internet --X--> :5432 (PostgreSQL)    Docker-internal (no port mapping)
Internet --X--> :9090 (Prometheus)    Docker-internal (no port mapping)
Internet --X--> :9400 (DCGM exporter) host network, Docker-internal via iptables
Internet --X--> :3000 (Grafana)       127.0.0.1 ONLY (SSH tunnel)
Internet --?--> :443  (Caddy)         optional, HTTPS + API key + IP filter
```

### Infrastructure safety

- PostgreSQL exposes no port and is reachable only inside the Docker network
- `DATABASE_URL` exists only as a container environment variable, never in a
  config file
- `stop_postgres()` stops the container, does NOT remove it and NEVER deletes
  the volume
- `safe_restart_litellm()` waits 3 s and never touches PostgreSQL or Caddy
- `config.json` is readable by the service user only (0600)

### API security

- LiteLLM: API key authentication (master + virtual keys)
- Caddy: multi-key expression matcher for direct routes
- Virtual keys: RPM limits, model restrictions, spend tracking
- HTTPS: automatic TLS certificates, IP allowlist for the admin area
- Open access: the Caddy path `/open/<n>/v1/*` with master-key injection - the
  client token is never forwarded to LiteLLM
- Grafana: reachable only behind the admin IP filter (`/grafana/*`) or through
  an SSH tunnel, login required (`GF_AUTH_ANONYMOUS=false`), password generated
  automatically (32 hex)
- Grafana without admin IPs: no Caddy block is generated, SSH tunnel only

## Technology stack

| Component | Technology | Version |
|-----------|------------|---------|
| Web UI framework | Gradio | >= 6.19.0 |
| LLM inference | vLLM | 0.35 |
| Multimodal inference | vLLM-Omni | 0.22.0 |
| API proxy | LiteLLM | v1.113.1 (database image) |
| HTTPS reverse proxy | Caddy | 2.11.9 |
| Database | PostgreSQL | 16 (Alpine) |
| Container runtime | Docker | 24.0+ |
| GPU passthrough | NVIDIA Container Toolkit | 1.14+ |
| Language | Python | 3.10+ |
| Docker SDK | docker (Python) | current |
| Configuration | PyYAML, JSON | - |
| Data | pandas | current |
| NVIDIA driver | as required by CUDA 13 | - |

## File system layout

```
/opt/gpu-llm-manager/
|-- manager.py                # main application (~11,000 lines)
|-- i18n/en.json              # English UI strings
|-- requirements.txt          # Python dependencies
|-- venv/                     # Python virtual environment
|-- config.json               # persistent configuration (models, keys, versions)
|-- litellm-config.yaml       # LiteLLM routing (generated)
|-- Caddyfile                 # HTTPS config (generated)
|-- mig_config.json           # MIG partitioning (generated)
|-- prometheus.yml            # Prometheus scrape config (generated)
|-- grafana/                  # Grafana provisioning (generated)
|   `-- provisioning/
|       |-- datasources/prometheus.yml
|       `-- dashboards/
|           |-- provider.yml
|           `-- json/         # 4 dashboard JSON files
|-- templates/                # optional chat templates
`-- exports/                  # CSV exports (energy sessions)

/raid/hf-cache/  (or /var/lib/llm-cache/)
`-- hub/
    |-- models--nvidia--Kimi-K2.5-NVFP4/
    |-- models--Qwen--Qwen3.5-27B-A3B-Instruct/
    `-- ...

Docker volumes:
|-- litellm-db-data           # PostgreSQL data (virtual keys, spend)
|-- caddy_data                # Caddy TLS certificates
|-- caddy_config              # Caddy configuration
|-- prometheus-data           # Prometheus time series
`-- grafana-data              # Grafana database (dashboards, users)
```
