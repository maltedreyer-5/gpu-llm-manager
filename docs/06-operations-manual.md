# Operations manual

Step-by-step instructions for the most common operational tasks. This
complements the [functional overview](01-functional-overview.md) and the
[architecture documentation](03-architecture.md) with concrete procedures.

**Audience:** administrators running the manager day to day.

**Convention:** commands on the command line are meant for the GPU host the
manager runs on. Paths assume the default installation directory
`/opt/gpu-llm-manager`; adjust them if you installed elsewhere.

> **Unfamiliar terms?** TP, KV cache, reranker, deploy config, MIG and virtual
> key are explained in the [glossary](07-glossary.md). If you are new to the
> topic, read section A of the glossary first - five points that explain how
> the manager, vLLM and the models fit together.

---

## Language switching and i18n diagnostics

The UI is available under `/de/` and `/en/`, with a switch in the header.
Switching language means switching app instance, so open, unsaved forms are
lost. Setting `LLM_MANAGER_I18N_DEBUG=1` in the unit environment logs every
string that reaches the English UI without a translation - the working list for
filling gaps in `i18n/en.json`.

---

## Before you start: five concepts that explain almost everything

If you are comfortable with servers and Docker but new to running LLMs, these
five points answer most "why is it like this?" questions up front.

**1. The manager controls the models, it is not the models.**
The manager is a control plane. The models themselves run in their own Docker
containers, independent of the manager. Restarting the manager service stops
**no** model - it simply reconnects to the running containers on startup.
(Glossary A.1)

**2. There are two separate vLLM worlds.**
*Standard vLLM* (`vllm/vllm-openai`) runs text models: chat, vision, embedding,
reranker, speech-to-text. *vLLM-Omni* (`vllm/vllm-omni`) runs audio and image
generation: text-to-speech and image generation. They have **separate version
numbers** and are updated independently. "vLLM 0.22" almost always means the
Omni line - do not confuse the two. (Glossary A.2)

**3. Requests reach models by two paths.**
Chat, vision, embedding and rerankers go through the *LiteLLM* proxy (URL
`/v1/*`). Speech-to-text, TTS and image generation go *directly* to the
container (URL `/models/<name>/v1/*`). The path determines which URL and which key type works.
(Glossary A.3)

**4. Image, container and deploy config are three different things.**
The *image* is the template, downloaded once. The *container* is a running
instance of it, one per model, created at start. The *deploy config* (Omni
only) is a ready-made configuration file inside the image, selected by name.
(Glossary A.4)

**5. The first start of a model takes a while - that is normal.**
Gigabytes of model weights are loaded into GPU memory and the execution plan is
optimised. For large models this takes several minutes. The container only
reports `healthy` afterwards. Not an error. (Glossary A.5)

---

## Contents

1. [Basics: access and service control](#1-basics)
2. [Deploy a new chat/vision/embedding model (standard vLLM)](#2-standard-model)
3. [Deploy a new TTS or image model (vLLM-Omni)](#3-omni-model)
4. [Deploy a new reranker model](#4-reranker)
5. [Check a model for security risks before deployment](#5-security-check)
6. [Update image versions (vLLM / vLLM-Omni)](#6-image-update)
7. [Update the manager code](#7-manager-update)
8. [Restart LiteLLM and Caddy](#8-restart)
9. [Create and manage API keys](#9-api-keys)
10. [Set up open access and alias hostnames](#10-open-access)
11. [Set up and remove MIG (A100 / H100 / B200)](#11-mig)
12. [Reveal secrets](#12-reveal)
13. [Recovery after a reboot](#13-restore)
14. [Troubleshooting quick reference](#14-troubleshooting)
15. [Move a single model to a different vLLM version](#15-per-model-version)
16. [Set up LiteLLM aliases](#16-aliases)
17. [Mark AI-generated content](#17-marking)

---

<a name="1-basics"></a>
## 1. Basics: access and service control

### Opening the UI

The web UI listens on `127.0.0.1:7860` only. Access through an SSH tunnel:

```bash
ssh -L 7860:localhost:7860 user@gpu-host
# then open http://localhost:7860 locally - it redirects to /de/ or /en/
```

### Controlling the service

```bash
sudo systemctl status gpu-llm-manager     # status
sudo systemctl restart gpu-llm-manager    # restart (models keep running)
sudo systemctl stop gpu-llm-manager       # stop
journalctl -u gpu-llm-manager -f          # live logs
```

Restarting the manager service does **not** stop the running model containers.
The vLLM containers run independently of the manager process; the manager
reconnects to them on startup.

### Golden rule before any code change

Always take a backup and run a syntax check before swapping `manager.py`:

```bash
sudo cp /opt/gpu-llm-manager/manager.py /opt/gpu-llm-manager/manager.py.bak-$(date +%Y%m%d-%H%M%S)
sudo cp ~/manager.py /opt/gpu-llm-manager/manager.py
sudo cp ~/i18n/en.json /opt/gpu-llm-manager/i18n/en.json   # if translations changed
python3 -m py_compile /opt/gpu-llm-manager/manager.py && echo "Syntax OK"
sudo systemctl restart gpu-llm-manager
sleep 6 && systemctl is-active gpu-llm-manager
```

If `systemctl is-active` does not report `active`, roll back immediately:

```bash
sudo cp /opt/gpu-llm-manager/manager.py.bak-* /opt/gpu-llm-manager/manager.py
sudo systemctl restart gpu-llm-manager
```

---

<a name="2-standard-model"></a>
## 2. Deploy a new chat/vision/embedding model (standard vLLM)

For models that use the standard `vllm/vllm-openai` image.

### Step 1: pre-download the model (optional, recommended for large models)

In the model cache tab, under "pre-download model":

- enter the HuggingFace ID (e.g. `Qwen/Qwen3.5-32B-FP8`)
- the download starts in the background without occupying a GPU

This stops the first model start from blocking for minutes on the download.

### Step 2: check it for security risks

Before the first start of an unknown model, see
[section 5](#5-security-check). This matters especially for models that require
`trust_remote_code`, a setting that executes third-party Python code when the
model loads.

### Step 3: add the model

In the "add model" tab:

| Field | Example | Note |
|-------|---------|------|
| Name | `qwen35-32b` | Short name; becomes the API model name. Avoid `open`, `models`, `v1` |
| HuggingFace ID | `Qwen/Qwen3.5-32B-FP8` | Full ID |
| Model type | Chat (standard LLM) | Determines the image and the routing |
| GPUs | e.g. `4, 5` | Multiple selection means tensor parallelism across GPUs |
| Max model len | `32768` | Context length |
| Quantisation | `auto` | Or explicitly `fp8`, `awq` and so on |
| Extra args | see below | Model-specific vLLM flags |
| Extra env | see below | Container environment variables |

Common extra args:

```
--kv-cache-dtype fp8 --gpu-memory-utilization 0.90 --max-num-seqs 32
```

Extra env for MoE models:

```
VLLM_USE_FLASHINFER_MOE_FP8=1
```

### Step 4: start it and check

- click "add" - the model appears in the manage tab
- click "start" there
- watch it from the command line in parallel:

```bash
watch -n 2 'docker ps --filter "name=vllm-qwen35-32b" --format "table {{.Names}}\t{{.Status}}"'
```

When the status shows `Up X (healthy)` the model is ready. Large models need
several minutes for the first start (loading weights plus CUDA graph capture).

### Step 5: refresh the LiteLLM routing

Chat, vision and embedding go through LiteLLM. The manager refreshes the
LiteLLM config automatically after a model starts. If needed, restart LiteLLM
manually in the LiteLLM & HTTPS tab.

### Step 6: test

```bash
curl -sS https://<host>/v1/chat/completions \
  -H "Authorization: Bearer <virtual-or-master-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen35-32b","messages":[{"role":"user","content":"Hello"}],"max_tokens":20}'
```

---

<a name="3-omni-model"></a>
## 3. Deploy a new TTS or image model (vLLM-Omni)

For text-to-speech and image generation. These models use the
`vllm/vllm-omni` image and run over direct routes
(`/models/<name>/v1/*`), not through LiteLLM.

### Special case: deploy configs

Omni models use ready-made stage configs (YAML) that live inside the Omni image
under `vllm_omni/deploy/`. The manager knows the common ones through the
"deploy config" field in the add tab.

### Step 1: check that the image is available

```bash
docker images | grep "vllm-omni"
# should show the desired version, e.g. vllm/vllm-omni:v0.34.0
```

If it is missing, see [section 6](#6-image-update).

### Step 2: add the model

| Field | Example (Qwen3-TTS) | Note |
|-------|---------------------|------|
| Name | `qwen3-tts` | |
| HuggingFace ID | `Qwen/Qwen3-TTS-12Hz-1.7B` | |
| Model type | Text-to-speech (TTS) | Selects the Omni image automatically |
| GPUs | e.g. `3` | |
| Deploy config | `qwen3_tts` | From the dropdown |
| Extra args | `--gpu-memory-utilization 0.90 --enforce-eager` | |

Available deploy configs in image v0.34.0 (a selection):

- `qwen3_tts`, `qwen3_tts_high_concurrency`
- `voxcpm2`
- `voxtral_tts`
- `fish_qwen3_omni`, `fish_qwen3_omni_high_concurrency_single_gpu`
- `glm_image`, `glm_tts`

The high-concurrency variants are tuned for parallel throughput.

### Step 3: start it and check

```bash
docker logs -f vllm-qwen3-tts 2>&1 | grep -vE "GET /metrics" | tail -30
```

Wait for `Application startup complete`. Omni models often take longer on the
first start (audio codec initialisation, CUDA graph capture).

### Step 4: test

```bash
curl -X POST https://<host>/models/qwen3-tts/v1/audio/speech \
  -H "Authorization: Bearer <direct-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","input":"Hello world","voice":"default"}' \
  --output test.wav
```

---

<a name="4-reranker"></a>
## 4. Deploy a new reranker model

Rerankers (scoring models for RAG) are their own model type. They use the
standard vLLM image and are reached through LiteLLM at `/v1/rerank` (or
`/v2/rerank` for Cohere-style clients), with the
same keys, limits and spend tracking as chat models.

### Step 1: pick the right model variant

vLLM can only load rerankers that ship as `SequenceClassification` - an
architecture that maps an input directly to a score instead of generating text.
For Qwen3-Reranker that means the `-seq-cls` variant:

- works: `tomaarsen/Qwen3-Reranker-8B-seq-cls`
- does not work out of the box: `Qwen/Qwen3-Reranker-8B` (CausalLM variant)

Both produce identical relevance scores; only the inference architecture
differs.

### Step 2: add the model

| Field | Example | Note |
|-------|---------|------|
| Name | `reranker8b` | |
| HuggingFace ID | `tomaarsen/Qwen3-Reranker-8B-seq-cls` | |
| Model type | Reranker / scoring | |
| GPUs / MIG | e.g. MIG `3:1` | Rerankers are often small, a MIG slice is enough |
| Extra args | `--runner pooling --dtype bfloat16` | `--runner pooling` is the default |
| Chat template | see below | Qwen3-Reranker needs a scoring template |

**Chat template for Qwen3-Reranker:** paste the Jinja template into the chat
template field (for Qwen3-Reranker, the official `qwen3_reranker.jinja` from
the vLLM repository). Without the correct template the scores come out in the
right order but shifted in absolute value.

### Step 3: test

```bash
curl -sS https://<host>/v1/rerank \
  -H "Authorization: Bearer <key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model":"reranker8b",
    "query":"What is the capital of Germany?",
    "documents":["Berlin is the capital.","Paris is in France."]
  }'
```

The more relevant document has to get the higher score. For RAG what matters is
the **order** of the scores, not their absolute value.

---

<a name="5-security-check"></a>
## 5. Check a model for security risks before deployment

The security tab analyses a model repository before it goes into production.
This matters most for models that require `trust_remote_code=True`, because
those execute their own Python code.

### Prerequisite

The model has to be in the local cache. Download it first (model cache tab ->
pre-download), then scan.

### Procedure

In the security tab: enter the HuggingFace ID, start the scan, read the report.

### What the scan checks

| Check | Meaning |
|-------|---------|
| **Repository inventory** | Counts `.py`, `.safetensors`, `.pkl/.bin` and config files |
| **Pickle files** | Critical - pickle can execute arbitrary code on load. SafeTensors is the safe format |
| **auto_map in config.json** | Shows whether the model needs `trust_remote_code` and which custom classes it defines |
| **Static code analysis** | Searches every `.py` file for suspicious patterns (network access, subprocess calls, file operations) |
| **Network findings** | Lists URLs and hosts found in the code |

### Interpretation

- **SafeTensors only, no `auto_map`, no findings** - harmless,
  `trust_remote_code` can stay off
- **`auto_map` present** - the model needs `trust_remote_code=True`. Read the
  code analysis section carefully before enabling it
- **Pickle files present** - handle with care. Check whether a SafeTensors
  variant of the model exists
- **Critical or high findings in the code analysis** - do not deploy until the
  relevant code has been reviewed by hand

### Principle

`trust_remote_code=True` means third-party Python code runs inside the
container when the model starts. For models from an untrusted source that is a
real risk. The scan is not a substitute for a full code review, but it surfaces
the most important risk indicators.

---

<a name="6-image-update"></a>
## 6. Update image versions (vLLM / vLLM-Omni)

Two separate image lines with their own versions:

- **`vllm/vllm-openai`** for chat/vision/embedding/reranker/STT
- **`vllm/vllm-omni`** for TTS and image generation

They are updated independently.

### Pull versus build

- **standard vLLM** is available prebuilt on Docker Hub - `docker pull`
- **vLLM-Omni** is available prebuilt on Docker Hub - `docker pull`
- **recipe images** (`-whisper`, `-audio` for STT) have to be rebuilt after
  every base update

### Procedure in the UI (recommended)

In the Updates tab:

1. **Enter the version** - e.g. set vLLM-Omni to `v0.34.0`
2. **Save the versions** - writes them into config.json
3. **Pull images** - fetches the new image from Docker Hub
4. **Apply updates** - there are two buttons:

| Button | Effect | When to use it |
|--------|--------|----------------|
| **Apply Omni updates** | Restarts **only** running Omni models (TTS/image) on the new image. LiteLLM, Caddy and every other model are untouched. | For vLLM-Omni updates - recommended |
| **Apply all updates** | Checks per component whether the target image actually changes and restarts **only those**. Anything already on the target image is skipped. | After changing a global version |

"Apply all updates" no longer restarts anything wholesale. For each running
model the target image is resolved and compared with the image of the running
container; only a difference triggers a restart. The same applies to LiteLLM
and Caddy. The result message lists restarted **and** skipped components with
`actual -> target`. Clicking it without a prior version change does nothing.

### First move to a new major version: test one model

When moving to a new major version for the first time (say Omni 0.20 -> 0.22),
test with **one** model before switching everything:

1. set the version and pull the image
2. in the manage tab, stop and restart **one** non-critical Omni model
3. check that it starts cleanly on the new image:
   ```bash
   docker inspect vllm-<model> --format '{{.Config.Image}}'   # shows the new version
   docker logs --tail 30 vllm-<model> 2>&1 | grep -vE "GET /metrics"
   ```
4. run a functional test (e.g. a TTS request)
5. only then use "apply Omni updates" for the rest

### Check the deploy config paths (on Omni major updates)

An Omni major update can move or rename the deploy YAMLs. Before rolling out,
check that the configs you use exist in the new image:

```bash
docker run --rm --entrypoint ls vllm/vllm-omni:v0.34.0 \
  /usr/local/lib/python3.12/dist-packages/vllm_omni/deploy/ | grep -E "qwen3_tts|voxcpm2|voxtral"
```

### A note on vLLM major updates

A new vLLM line can change the required host driver (CUDA 13 from 0.33),
the Transformers version and default behaviour such as memory sizing. Before
moving a host:

- check driver compatibility
  (`nvidia-smi --query-gpu=driver_version --format=csv,noheader`)
- move **one** non-critical model first, using the per-model vLLM version
  (section 15)
- read the upstream release notes for removed flags you carry in extra args

---

<a name="7-manager-update"></a>
## 7. Update the manager code

```bash
# 1. Backup (always!)
sudo cp /opt/gpu-llm-manager/manager.py /opt/gpu-llm-manager/manager.py.bak-$(date +%Y%m%d-%H%M%S)

# 2. Put the new file in place
sudo cp ~/manager.py /opt/gpu-llm-manager/manager.py

# 3. Syntax check BEFORE the restart
python3 -m py_compile /opt/gpu-llm-manager/manager.py && echo "Syntax OK"

# 4. Restart the service
sudo systemctl restart gpu-llm-manager

# 5. Confirm it is running
sleep 6 && systemctl is-active gpu-llm-manager
```

### What `py_compile` does NOT catch

`py_compile` only checks syntax, not whether every variable and function exists
at runtime. Syntactically valid code can still crash on startup with a
`NameError`. That is why step 5 matters.

### Rollback

If step 5 does not report `active`:

```bash
# Read the logs - the traceback shows the cause
sudo journalctl -u gpu-llm-manager --since "2 minutes ago" --no-pager | tail -30

# Go back to the previous version
sudo cp /opt/gpu-llm-manager/manager.py.bak-* /opt/gpu-llm-manager/manager.py
sudo systemctl restart gpu-llm-manager
```

### config.json survives

A manager update does **not** overwrite `config.json`. Model configurations,
API keys and settings are preserved.

---

<a name="8-restart"></a>
## 8. Restart LiteLLM and Caddy

### Restarting LiteLLM

LiteLLM routes every chat, vision, embedding and reranker request, so a
restart interrupts them briefly. The manager removes the container and
creates it again, so its mounts and environment always match the
configuration.

In the UI: LiteLLM & HTTPS tab -> restart LiteLLM.

LiteLLM needs a few seconds on startup for database migrations and loading the
model config. During that window `/v1/*` requests return `502`. That is normal
and passes. PostgreSQL and Caddy are **not** touched.

### Restarting or reloading Caddy

Caddy is the HTTPS reverse proxy. There are two levels:

**Reload Caddy** (LiteLLM & HTTPS tab): reloads the Caddyfile configuration
without stopping the container. Useful after routing changes or to refresh the
DNS cache.

**Restart the Caddy container** (command line):

```bash
docker restart caddy-proxy
```

Needed in rare cases, for example when the Caddyfile bind mount is not picked
up.

### Known Caddyfile bind-mount issue

The Caddyfile is a single-file bind mount. If you edit it with an editor that
replaces the file rather than modifying it in place, the container keeps seeing
the old version because the inode changed. Fix: overwrite in place with
`cat newfile > /opt/gpu-llm-manager/Caddyfile`, or `docker restart caddy-proxy`.

In practice the manager generates the Caddyfile, so manual editing is rarely
necessary.

---

<a name="9-api-keys"></a>
## 9. Create and manage API keys

### The three key types

| Type | Purpose | Scope | Tracking |
|------|---------|-------|----------|
| **Master key** | Admin access | Everything | - |
| **Direct-route keys** | Internal applications (TTS UI and similar) | `/models/<n>/v1/*` only | - |
| **Virtual keys** | Users and teams | `/v1/*` through LiteLLM, restrictable per model | RPM limit + spend |

### Master key

The master key is generated automatically and shown in the API keys tab. It has
all rights. Use the copy button next to the field. **Never** share it in public
channels.

### Creating a direct-route key

For internal applications that only need STT/TTS/reranker:

1. API keys tab -> direct-route keys -> enter a name -> create
2. The new key is shown in clear text once - copy it immediately and store it
   safely
3. It works only on `/models/<name>/v1/*` routes

### Creating a virtual key (with model restriction)

For users who may only use certain chat models:

1. API keys tab -> virtual keys
2. Choose a name and the permitted models, optionally an RPM limit
3. Create
4. **Prerequisite:** PostgreSQL and the LiteLLM database image have to be
   running. The manager sets both up automatically for the first virtual key.

LiteLLM returns the clear-text token of a virtual key **only once**, at
creation. After that only a hash is stored. Save the key immediately.

### Viewing keys

The tables show keys masked (`sk-1234...abcd`). To see the full value, enable
the global reveal toggle at the top (see [section 12](#12-reveal)). Note that
virtual key tokens are stored only as a hash in LiteLLM - revealing shows the
hash, not the original clear-text token.

### Deleting a key

Select the key in its table and remove it. For virtual keys the LiteLLM entry
is deleted as well.

---

<a name="10-open-access"></a>
## 10. Set up open access and alias hostnames

### Open access (access without a valid key, firewall-protected)

Allows access to a model with any non-empty bearer token. Use this **only** on
networks protected by a firewall in front.

To enable it, tick the "open access" checkbox in the add or manage tab. It is
available for chat, vision, embedding and reranker.

Every open-access request goes through LiteLLM with a master-key rewrite. Only
the inference endpoints are reachable behind the prefix.

Endpoint: `https://<host>/open/<model>/v1/*`

Verify all three cases after enabling it:

```bash
# Open-access route with any non-empty key - has to work:
curl -sS https://<host>/open/<model>/v1/chat/completions \
  -H "Authorization: Bearer test123" \
  -H "Content-Type: application/json" \
  -d '{"model":"<model>","messages":[{"role":"user","content":"Hello"}],"max_tokens":10}'

# The regular route with a real key - has to keep working:
curl -sS https://<host>/v1/models -H "Authorization: Bearer <real-key>"

# No key at all - has to return 401:
curl -s -o /dev/null -w "%{http_code}\n" https://<host>/open/<model>/v1/models
```

```bash
# Management API through the open route - has to return 404:
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer x" \
  https://<host>/open/<model>/key/list
```

The third command must print `401` and the fourth `404`. If it prints `200`, stop and inspect the
generated Caddyfile before going any further.

Emergency stop: the LiteLLM & HTTPS tab has "disable all open access", which
switches every open route off immediately - useful if the firewall fails.

### Alias hostnames (server migration)

For moving a model from an old server onto the GPU server while clients keep
their existing URL.

Prerequisite: a DNS CNAME for the old hostname pointing at the GPU server.

1. LiteLLM & HTTPS tab -> alias hostnames
2. Enter the hostname (e.g. `llm-alt.example.de`), the target model and
   optionally an RPM limit
3. Add the alias

The alias gets a restricted virtual key (that one model only, with spend
tracking and an optional RPM limit). This works for chat, vision, embedding
and reranker models alike.

Caddy fetches a TLS certificate for the alias hostname automatically, which can
take 15-90 seconds.

Test:

```bash
curl -sS https://llm-alt.example.de/v1/models -H "Authorization: Bearer <key>"
```

---

<a name="11-mig"></a>
## 11. Set up and remove MIG (A100 / H100 / B200)

MIG splits one physical GPU into several isolated instances. Useful for small
models (STT, TTS, reranker, embedding) that do not need a whole GPU.

### First: the GPU generation matters a great deal

The reliability of MIG operations depends heavily on the GPU generation:

| GPU | MIG experience | Notes |
|-----|----------------|-------|
| **A100** | Most brittle | The GPU reset on enable/disable is delicate. It hangs more often when processes are still on the GPU. Sometimes only a host reboot helps. Proceed very carefully and stop all containers reliably beforehand. |
| **H100** | Better | The reset usually completes cleanly, with occasional stalls. Less fragile than A100. |
| **B200** | Very straightforward | MIG operations run largely without trouble. Enabling, partitioning and deleting work reliably. |

These differences come from hardware and driver maturity, not from the manager.
On A100, only make MIG changes in a maintenance window and be prepared for a
host reboot.

### Enabling MIG

In the MIG tab:

1. select the GPU
2. **stop every container on that GPU first** (the manager stops running models
   automatically, but verify it)
3. choose "enable MIG" and apply
4. the GPU is reset briefly and unavailable during that time

On A100: if the reset hangs, often only a host reboot through BMC/IPMI helps.

### Creating partitions

After enabling:

1. select the GPU
2. choose a preset (the list is filtered by GPU type)
3. choose "create partitions" and apply

Available presets by GPU type (a selection):

| GPU | Example presets |
|-----|-----------------|
| A100 (80 GB) | `7x 1g.10gb`, `4x 1g.20gb`, `3x 2g.20gb`, `2x 3g.40gb`, `1x 7g.80gb` |
| H100 (80 GB) | `7x 1g.10gb`, `4x 1g.20gb`, `2x 3g.40gb`, `1x 7g.80gb` |
| H100 NVL (94 GB) | `4x 1g.24gb`, `2x 3g.47gb`, `1x 7g.94gb` |
| B200 (180 GB) | `7x 1g.23gb`, `4x 1g.45gb`, `2x 3g.90gb` |

### Save the configuration

After every MIG change, click save. That writes the MIG configuration into
`mig_config.json` so it can be restored after a reboot.

The manager saves automatically after MIG operations, but the manual button
remains as a safeguard.

### Deploying a model on a MIG instance

When adding the model, select a MIG instance instead of a GPU. The format is
`GPU:instance` (e.g. `3:0` for the first instance on GPU 3). The manager
resolves that to the correct MIG addressing internally.

### Deleting MIG instances / disabling MIG

1. MIG tab -> select the GPU
2. **stop every MIG model on that GPU first** (the manager does this
   automatically)
3. "delete partitions" removes the instances
4. "disable MIG" turns MIG off entirely (another GPU reset)
5. save

The A100 caveat applies here too: the GPU reset can hang. Do it in a
maintenance window.

---

<a name="12-reveal"></a>
## 12. Reveal secrets

In the status and key displays, secrets are masked by default
(`sk-1234...abcd`) so the UI can be shown or screenshotted safely.

To show the full values, tick "show secrets in clear text" at the top of the
UI, above all tabs. This switches the API key, the Grafana password, the key
tables and the HF token from masked to clear text.

- **Temporary:** the toggle resets on every page reload (masked by default).
  There is no persistent clear-text state.
- **Copy buttons:** the master key and HF token have a copy button that copies
  the real value regardless of masking.
- **Virtual keys:** shown as a hash even in reveal mode - LiteLLM does not
  store the clear-text token.

Rule: switch the toggle off before screenshots or screen sharing.

---

<a name="13-restore"></a>
## 13. Recovery after a reboot

The manager restores everything automatically after a reboot, provided the
service is enabled with `systemctl enable`.

### Automatic

With `sudo systemctl enable gpu-llm-manager` in place, the boot sequence runs:
MIG restore -> PostgreSQL -> models -> LiteLLM -> Caddy -> monitoring.

Follow it in the logs:

```bash
journalctl -u gpu-llm-manager -f
```

### Triggering it manually

If needed - after an unclean state, say - use "restore everything" in the
status tab.

### After an A100 MIG problem

If the MIG configuration did not come back cleanly after a reboot, check the
state in the MIG tab and repartition if necessary. On A100 this is occasionally
needed after reboots.

---

<a name="14-troubleshooting"></a>
## 14. Troubleshooting quick reference

| Symptom | Likely cause | Quick check / fix |
|---------|--------------|-------------------|
| Manager does not start (`activating (auto-restart)`) | Error in manager.py or config.json | `journalctl -u gpu-llm-manager --since "2 min ago"` - read the traceback, roll back to the backup |
| `502` on `/v1/*` | LiteLLM just restarted or is down | Wait a few seconds. Check `docker ps --filter name=litellm` |
| `502` on an alias hostname | The target model container is down | Check `docker ps`, start the model in the manage tab |
| Model container does not start | OOM, wrong args, missing image | Read `docker logs vllm-<name>` |
| Reranker scores too low (all similar) | Chat template missing | Enter the reranker template in the manage tab, restart the model |
| Omni model does not start after an update | Deploy config path changed | Check the path in the new image (section 6) |
| MIG reset hangs (A100) | Processes still on the GPU, hardware brittleness | Stop all containers. If in doubt, host reboot via BMC/IPMI |
| Caddy shows stale routes | Bind-mount inode problem | `docker restart caddy-proxy` |
| A toggle or UI element throws an error | Client-side Gradio error | Check the manager log - if it is clean the server survived; reload the page |
| Model uses an old image | `image_override` is set | Manage tab -> clear the image override |
| Virtual keys return 500 | LiteLLM without DATABASE_URL | `docker inspect litellm-proxy` - check Env |

### Important paths

| What | Path |
|------|------|
| Manager code | `/opt/gpu-llm-manager/manager.py` |
| Configuration | `/opt/gpu-llm-manager/config.json` |
| Caddyfile | `/opt/gpu-llm-manager/Caddyfile` |
| MIG config | `/opt/gpu-llm-manager/mig_config.json` |
| Model cache | `/raid/hf-cache/` (or the configured directory) |

### Golden rules

1. **Before any code change:** backup, `py_compile`, then `systemctl is-active`
   after the restart.
2. **For Omni updates:** use "apply Omni updates" rather than "apply all" - it
   spares LiteLLM and the chat models.
3. **For MIG on A100:** maintenance window only, and plan for a host reboot.
4. **Before screenshots:** switch the reveal toggle off.
5. **New models:** scan them in the security tab first, then deploy.

---

<a name="15-per-model-version"></a>
## 15. Move a single model to a different vLLM version

**When:** a model needs a newer (or older) vLLM version than the rest of the
host - because it requires a newer Transformers version, say, while another
model has to stay on the old line.

**Principle:** the global version in the Updates tab stays untouched. Only that
one model gets its own tag.

### Procedure

1. **Set the version.** In the add tab, or under manage -> edit parameters, set
   the **vLLM version (optional)** field, e.g. `v0.34.0`. The field accepts
   free text; the suggestion list comes from Docker Hub.
2. **Save.** The result message names the resolved target image and points out
   when the per-model and global versions sit on different minor lines. That is
   a hint, not an error.
3. **Pull the image.** Updates tab -> pull images. The pull flow covers every
   image referenced by a model, so the new one comes along automatically.
   Without this step the start fails with "Docker image ... not found".
4. **Restart the model.** Manage -> stop, then start.
5. **Verify.** The vLLM column of the status table shows the target version,
   marked as pinned. The consistency tab has to report "in sync".

### What happens automatically

- **Recipe models (STT).** The recipe base tag follows the per-model version,
  so `v0.34.0` becomes `vllm/vllm-openai:v0.34.0-whisper`. If the image is
  missing the manager builds it on start.
- **Omni models.** The value names the `vllm/vllm-omni` tag.
- **Later global updates.** "Apply all updates" leaves the pinned model alone
  as long as its target image stays the same.

### Reverting

Clear the field and save - the model follows the global default again.

---

<a name="16-aliases"></a>
## 16. Set up LiteLLM aliases

**When:** a model should be reachable under several names with fixed sampling
and thinking parameters, so applications pick a name instead of setting
parameters.

### Procedure

1. Select the model under manage -> edit parameters.
2. Fill in the **LiteLLM aliases (YAML)** field (format below).
3. Save. Invalid YAML or a duplicate name is rejected with the reason. On
   success the message lists the generated aliases.
4. If the model is running, the LiteLLM config is rewritten immediately;
   otherwise on the next start.
5. Verify: `curl -sH "Authorization: Bearer $KEY" https://<host>/v1/models` has
   to list every alias name.

### Format

```yaml
- name: llm3-med
  params:
    temperature: 1.0
    top_p: 0.95
    presence_penalty: 0.0
  extra_body:
    top_k: 20
    min_p: 0.0
    repetition_penalty: 1.0
    chat_template_kwargs:
      enable_thinking: true
      reasoning_effort: medium
      preserve_thinking: false
```

- `name` is required, `params` and `extra_body` are optional
- `params` goes straight into `litellm_params` (sampling parameters)
- `extra_body` is **replaced entirely**, not deep-merged. Every alias therefore
  has to spell out its full `extra_body`, including values it shares with other
  aliases.
- an alias named after the base model replaces the base entry. Use this when
  the default name should carry a bundle too.

### Ready-made template

A complete alias definition for the `llm3` model is available in
[examples/llm3-aliases.yaml](../examples/llm3-aliases.yaml) - copy the contents
into the field. It contains the five aliases `llm3`, `llm3-low`, `llm3-med`,
`llm3-xhigh` and `llm3-xhigh-keep`.

> **Only three effort levels exist:** `low`, `medium`, `xhigh`. Other values
> (`minimal`, `high`, `max`) make the chat template fail at runtime - the
> server starts normally and then throws an exception on every request, which
> is hard to attribute the first time it happens.

### Important for application teams

Passing `temperature`, `top_p` or `presence_penalty` on the call overrides the
bundle and leaves the tested configuration. The point of aliases is that
applications choose **only the model name**.

### Limits

Background and design decisions: [design/litellm-aliases.md](design/litellm-aliases.md).

The generator writes the structure exactly as configured. Whether LiteLLM
passes `extra_body.chat_template_kwargs` through to vLLM unchanged is a
property of the LiteLLM version in use and has to be **verified
operationally** - check the request that actually arrives at the backend once
after rolling out.

---

<a name="17-marking"></a>
## 17. Mark AI-generated content

**When:** text or audio that leaves the server has to be recognisable as
AI-generated. Overview with diagrams: [08-marking.md](08-marking.md).
Background and limits: [design/watermarking.md](design/watermarking.md).

Everything happens in the **Marking** tab. Its table is the reference: one row
per name under which a model can be reached, with what happens to the output
and who can use it.

### Mark a model

1. Section 1: select the model and choose the mode.
   - **Strict:** every output is marked. vLLM enforces it, clients cannot opt
     out, and requests with temperature 0 are raised to the temperature floor.
     Choose this when marking has to be complete.
   - **Managed:** output is marked without restricting operation. Requests
     with temperature 0 stay possible and are then not marked, and approved
     aliases can be exempt (below).
2. Apply. A running model is restarted; the first marked model also creates
   the key profile.
3. Check the table: the row has to read "marked" and, once requests have come
   in, show counters.

Marking is optional. A model that should not be marked stays on **Off**, the
default, and nothing else has to be configured for it. Switching a model back
to Off is the same one step.

The model needs vLLM 0.34 or later. On an older version the mode is refused
with a pointer to the per-model vLLM version (section 15).

### Read the counters

`marked 120 · skipped 0 · unmarked 4`

- **marked:** requests that carry the watermark.
- **skipped:** requests that were decoded greedily (temperature 0) and
  therefore carry no watermark. In Managed mode this is expected. In Strict
  mode LiteLLM raises such requests to the floor, so a growing number points
  at traffic that reaches the container directly, or at a model whose own
  default temperature is 0.
- **unmarked:** requests through an exempt alias. Expected in Managed mode.

"Running WITHOUT watermark" means the container predates the setting or runs
an image that ignored it. Restart the model.

### Set up an exception for agents or code

Managed mode only.

1. Manage tab, LiteLLM aliases:

   ```yaml
   - name: llm3-agent
     watermark: false
     params:
       temperature: 0.0
   ```

2. API keys tab: create a virtual key that names `llm3-agent` under allowed
   models.
3. Back in the Marking tab the alias appears as "Exception: NOT marked".

A key without a model list gets 403 on the alias, and so does every
open-access route. The master key works, because it is the proxy admin.

### Run the detector

1. Start a marked model at least once, so its tokenizer is in the model cache.
2. Section 2: start the detector. It runs without GPU.
3. Paste a text and check it. The answer is one of: watermark detected, no
   watermark detected, text too short.

"Not detected" does not mean a human wrote the text. Short, edited or very
predictable text carries too little signal.

Start the detector again after adding a marked model or rotating the key; the
button refreshes its configuration.

Two values in section 5 decide the verdict: the significance level (default
0.001, applied after correction across all keys and tokenizers) and the
minimum number of scored tokens (default 50; shorter text gets "text too
short"). A lower significance level means fewer false hits and more missed
watermarks.

### Self-test and evidence

Section 3. The self-test has the model write eight texts, checks that the
detector finds the watermark, and checks six human-written reference texts for
false hits. Run it after every vLLM update of a marked model. "Export
evidence" writes a Markdown report with modes, images, counters and test
results. It contains no keys.

### Open detection to third parties

Section 4. Requires HTTPS.

1. Enter operator name and contact in section 5 and save.
2. Create a detection key per requester. The limit is requests per minute;
   0 lifts it.
3. Tick "publish detection over HTTPS".

A request body may be up to 1 MB and the text up to 200,000 characters.

```bash
curl -sS https://<host>/watermark/info
curl -sS https://<host>/watermark/detect \
  -H "Authorization: Bearer sk-det-..." -H "Content-Type: application/json" \
  -d '{"text": "..."}'
```

### Mark audio

Set a TTS model to Strict. Two things to know:

- The Omni image has to contain the `audioseal` package. If the model fails to
  start, build an image on top of the stock one and enter it as image
  override:

  ```bash
  sudo docker build -t vllm/vllm-omni:v0.34.0-watermark - << 'EOF'
  FROM vllm/vllm-omni:v0.34.0
  RUN uv pip install --python "$(command -v python3)" "audioseal>=0.2,<1.0"
  EOF
  ```

  AudioSeal loads its model weights on first use; on a host without internet
  access they have to be in the cache beforehand.
- A client of the direct route can switch marking off for its own request.
  Nothing between client and container can prevent that.

### Rotate the key

Section 5. Only when a key may have become known: every additional profile
makes detection slightly less sensitive. The old profile stays for detection.
Afterwards restart the marked models - until then the consistency tab shows
them as divergent - and refresh the detector.

**Back up `config.json`.** It holds the watermark keys. Without the key, text
that was marked with it can no longer be recognised.

### Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Mode refused: "needs vLLM v0.34.0 or later" | Model pinned to an older version | Raise the per-model vLLM version, pull the image |
| 403 on an exempt alias | Key does not list the alias | Add the alias to the key's allowed models |
| 503 "watermark policy unavailable" | LiteLLM cannot read the policy file | LiteLLM & HTTPS tab: restart LiteLLM |
| `skipped` grows on a Strict model | Greedy requests reach the container | See "Read the counters" |
| Detector: target unavailable | Tokenizer not copied yet, or it needs custom code | Start the model once, then refresh the detector |
| All LiteLLM requests fail after enabling marking | LiteLLM image too old for the callback | Use the current LiteLLM image (Updates tab) |
