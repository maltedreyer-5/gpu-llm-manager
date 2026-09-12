# Glossary

This glossary explains the terms used throughout the documentation. It is aimed
at administrators who are comfortable with Docker and servers but not
necessarily with LLM- and vLLM-specific vocabulary.

**Assumed knowledge:** basic Docker concepts (containers, images, volumes,
networks) are taken for granted and not explained here.

**Structure:** the most important concepts first, in detail (section A), then an
alphabetical reference (section B).

---

## A. The concepts that matter most

Understand these five and most of the documentation follows.

### A.1 LLM, vLLM and the manager - who does what?

- **LLM (large language model):** a model such as Llama, Qwen or Kimi. The
  actual "AI". It exists as multi-gigabyte files (the "weights") and needs a
  GPU to run.
- **vLLM:** the software that runs an LLM on the GPU and exposes an API. You
  hand vLLM a model and it answers requests against it. vLLM runs inside a
  Docker container.
- **The manager (this tool):** an administration interface that starts, stops
  and configures vLLM containers. **Important: the manager *is not* the model.**
  It is only the control plane. Restarting the manager service leaves the model
  containers running untouched - the manager simply reconnects to them on
  startup.

An analogy: the LLM is the engine, vLLM is the car around it, and the manager
is the remote control you use to operate several cars in the garage. Restarting
the remote control stops no engine.

### A.2 Two vLLM worlds: standard and Omni

There are **two separate vLLM images** with their own version numbers:

- **Standard vLLM** (`vllm/vllm-openai`): for text-based models - chat, vision
  (image understanding), embedding, reranker, speech-to-text.
- **vLLM-Omni** (`vllm/vllm-omni`): for generative audio and image models -
  text-to-speech (TTS) and image generation.

The two are updated **independently**. Updating the Omni version changes
nothing about the standard version. This matters because version numbers are
easy to confuse: "vLLM 0.22" almost always refers to the Omni line, not
standard vLLM.

### A.3 Two ways a request reaches a model (routing)

A client request reaches a model by one of two paths, depending on the model
type:

- **Through LiteLLM** (`/v1/*`): for chat, vision and embedding. LiteLLM is an
  intermediate proxy that bundles several models behind a single API, checks
  API keys and can record usage.
- **Straight to the container** (`/models/<name>/v1/*`): for TTS, image
  generation and rerankers. The request goes directly to the vLLM container
  without the LiteLLM detour, because these model types do not fit the LiteLLM
  scheme - LiteLLM does not support the reranker endpoint, for instance.

Why it matters: the routing path determines which URL and which API key type
works.

### A.4 Image vs. container vs. deploy config

- **Image:** the immutable template (e.g. `vllm/vllm-omni:v0.22.0`).
  Downloaded once.
- **Container:** a running instance of an image. One container per model,
  created on "start" and removed on "stop".
- **Deploy config (Omni models only):** a YAML file *inside* the Omni image
  that defines how a particular TTS or image model is assembled internally,
  meaning which processing stages it goes through. You select it by name when
  adding an Omni model (e.g. `qwen3_tts`). You do not have to write one - the
  common ones ship in the image.

### A.5 Why the first start takes so long

When a model starts for the first time, several time-consuming things happen:
gigabytes of weights are loaded from disk into GPU memory, and vLLM optimises
the execution plan for the specific GPU (the "CUDA graph capture"). For large
models this takes several minutes. The container only reports `healthy` once
that is finished. This is normal, not an error.

---

## B. Alphabetical reference

### ACME
The protocol for automatic TLS certificate issuance (what sits behind "Let's
Encrypt"). Caddy uses it to obtain HTTPS certificates for hostnames
automatically. A custom ACME server can be configured in the manager.

### Alias (LiteLLM alias)
An additional model name in the LiteLLM proxy with a fixed parameter bundle
(sampling plus `chat_template_kwargs`) bound to it. Applications choose an
alias instead of setting parameters themselves. An alias points at the same
vLLM replicas as the base model and needs no GPU allocation of its own. See the
operations manual, section 16.

### auto_map
An entry in a model's `config.json` (the HuggingFace model files, not the
manager config) indicating that the model ships its own Python code, executed
on load. A model with `auto_map` requires `trust_remote_code`. The manager's
security scan reports whether a model has one.

### AWQ / GPTQ
Two methods of **quantisation**. Precomputed, compressed model formats that
need less GPU memory. You specify them as the quantisation type when the model
is available in that format.

### Bind mount
A Docker mechanism that maps a single file or directory from the host directly
into a container. The Caddyfile is mounted this way. **Pitfall:** if you edit
the file with an editor that replaces it rather than modifying it in place, the
container never sees the change, because the internal file identifier (inode)
changed. Fix: overwrite the file in place (`cat new > file`) or restart the
Caddy container.

### CausalLM
The "normal" architecture of a language model, generating text token by token.
Contrasts with **SequenceClassification**. Relevant for rerankers: vLLM cannot
use the CausalLM variant of a reranker directly, only the
SequenceClassification variant.

### Chat template
A template (in Jinja format) defining how a user request is formatted for a
particular model before it enters the model - which markers delimit the system,
user and answer parts, for instance. Most models ship their own template. Some,
such as Qwen3-Reranker, need one to be supplied manually, otherwise their
results are worse.

### CNAME
A DNS record pointing one hostname at another (an "alias"). During a server
migration you point the old model hostname at the GPU server with a CNAME so
existing clients can keep their familiar URL.

### Concurrency
The number of requests handled at the same time. In benchmarks you set it to
measure how the model behaves under parallel load. Higher concurrency means
more simultaneous users.

### CUDA graph capture
An optimisation step vLLM performs at model start, precomputing the execution
plan for the GPU. One reason the first start takes longer (see A.5).

### DCGM (exporter)
NVIDIA's "Data Center GPU Manager". The DCGM exporter is a container that reads
GPU measurements (power draw, temperature, utilisation, memory) and exposes
them for monitoring (Prometheus/Grafana).

### Deploy config
See A.4. A YAML file in the Omni image describing the internal structure of a
TTS or image model. Selected by name (e.g. `qwen3_tts`).

### Direct routes / direct-route keys
The routing path `/models/<name>/v1/*`, going straight to the vLLM container
(see A.3). **Direct-route keys** are API keys that work only on these routes -
intended for internal applications that address only specific models, such as a
TTS model.

### Drift (consistency)
A divergence between the target state in `config.json` and the actual state of
a running container. The start path and the target computation build their
command with the same function, so drift can only come from real changes to the
container, not from code paths diverging.

### Embedding
A model type that turns text into a list of numbers (a "vector") representing
its meaning. The basis for semantic search and RAG (see reranker). Embedding
models run through LiteLLM, or directly in the open-access case.

### FP8 / NVFP4
Reduced-precision number formats (8-bit and 4-bit floating point) used to store
models in **quantised** form. They need considerably less GPU memory than the
full 16-bit format, usually at small quality cost. NVFP4 is an NVIDIA-specific
4-bit format for modern GPUs (Blackwell/B200).

### GPU reset
Resetting the GPU, required when enabling or disabling MIG. The GPU is briefly
unavailable. On A100 GPUs this reset can hang when processes are still on the
GPU - sometimes only a reboot of the whole server helps.

### Health check
An automatic check of whether a container is ready. Docker reports `healthy`
once the vLLM container answers on its port. Before that
(`health: starting`) the model is still loading.

### Inode
The internal file identifier in a Linux file system. Relevant only in the
context of the bind-mount problem (see bind mount).

### Jinja
A template language from the Python world. Chat templates are written in Jinja.
You generally do not need to know Jinja - ready-made templates are simply
pasted in.

### KV cache
A buffer in GPU memory where vLLM stores intermediate results already computed
during text generation, so it does not have to recompute them. The larger the
KV cache, the more concurrent or longer requests are possible. It appears as a
metric in monitoring.

### least-busy
A LiteLLM load-balancing strategy for multiple replicas: a new request goes to
the replica with the fewest active requests at that moment.

### LiteLLM
The proxy that bundles text-based models (chat/vision/embedding) behind a
single OpenAI-compatible API, checks API keys and logs usage. See A.3. It runs
as its own container. Restarting LiteLLM briefly interrupts every `/v1/*`
request (a few seconds of `502` errors, then normal again).

### LLM
See A.1.

### Master key
The top-level API key with all rights. Generated automatically. Every route and
every model works with it, so it needs protecting accordingly.

### MIG (Multi-Instance GPU)
An NVIDIA feature that splits one physical GPU into several smaller, isolated
"partial GPUs". Useful for fitting small models (reranker, TTS, embedding) onto
a large GPU efficiently instead of blocking a whole GPU for them. Enabling and
partitioning requires a GPU reset and is reliable to varying degrees depending
on the GPU generation (straightforward on B200, delicate on A100).

### MoE (Mixture of Experts)
A model architecture where not the whole model computes for every request, only
selected "expert" parts. It allows very large models at moderate compute cost.
Kimi and Qwen3-Coder are MoE models. Relevant because MoE models are especially
sensitive to some vLLM version changes.

### Open access
A mode in which a model is usable with *any* API key, as long as it is not
empty. Intended for firewall-protected networks where real key management would
be disproportionate. Enabled per model. An emergency switch disables all
open-access routes at once.

### Pickle
A Python file format for storing objects. **Security-relevant:** loading a
pickle file can execute arbitrary code. Models should be in the safer
**SafeTensors** format. The security scan warns about pickle files.

### Pooling (`--runner pooling`)
A vLLM mode for models that produce scores or vectors rather than text, that
is, embedding and reranker models. Set as the default argument for those types.

### Prefix cache
A vLLM optimisation that computes identical leading parts of several requests
(the same system prompt, say) only once. Increases throughput. Appears as a
"hit rate" metric in monitoring.

### Prometheus
A time-series database that periodically collects measurements from the model
containers and the GPU. It provides the data behind the Grafana dashboards.

### Quantisation
Shrinking a model by storing its numbers at lower precision (see FP8/NVFP4,
AWQ/GPTQ). Saves GPU memory and allows larger models on the same hardware,
usually at small quality cost.

### RAG (retrieval-augmented generation)
A technique where an LLM answers based on documents retrieved beforehand.
Embedding (search) and reranker (ordering the hits) are the typical building
blocks. It appears in this documentation mostly in the reranker context.

### Reranker
A model type that orders a list of documents by how well they match a query,
producing a relevance score per document. Central to RAG. For RAG what matters
is the *order* of the scores, not their absolute value.

### Replica
An identical copy of a model running in parallel on another GPU, to serve more
requests at once. LiteLLM distributes the load automatically (see least-busy).
Invisible to clients, who still see a single model name.

### RPM (requests per minute) / RPM limit
An upper bound on the number of requests per minute a given virtual key may
make. Used to limit abuse. Possible only for LiteLLM-routed models, not for
direct routes.

### SafeTensors
The safe, modern file format for model weights. Unlike **pickle**, no code can
execute on load. Models in SafeTensors format are safe to load from a security
point of view.

### seq-cls / SequenceClassification
A model architecture that maps an input directly to a score instead of
generating text. Rerankers have to be in this form for vLLM to use them.
Recognisable in model names by the `-seq-cls` suffix (e.g.
`Qwen3-Reranker-8B-seq-cls`). The counterpart is CausalLM.

### Spend tracking
LiteLLM recording usage per API key (number of requests and tokens). Requires
the PostgreSQL database. Available only for LiteLLM-routed models.

### Stage config
An older term, largely synonymous with deploy config (see A.4). It refers to
the multi-stage processing pipeline of an Omni model.

### Token
The smallest processing unit of an LLM - a word fragment. A short word is one
token; longer words consist of several. Request length, answer length and
billing are measured in tokens.

### TP (tensor parallelism)
Splitting *one* model across *several* GPUs when it is too large for a single
one. "TP=2" means one model runs across two GPUs together. Different from
replicas, where *several copies* each run on *one* GPU.

### trust_remote_code
A setting that permits a model's bundled Python code to execute when the model
loads. Some models require it (recognisable by `auto_map`).
**Security-relevant:** third-party code runs inside the container. Check the
model in the security tab before enabling it.

### TTFT (time to first token)
The time from request to the first generated word fragment. An important
responsiveness measure: how quickly the model "starts answering". Measured in
the benchmark and in monitoring.

### TTS (text-to-speech)
A model type that produces spoken audio from text. Runs on the vLLM-Omni image
and over direct routes.

### Vision / vision-language
A model type that understands images as well as text. A request can contain an
image, which the model describes or analyses. Note that vLLM cannot fetch
external image URLs - images have to be sent as base64 data.

### Virtual key
An API key managed through LiteLLM that can be restricted to specific models
and supports an RPM limit and spend tracking. Intended for individual users or
teams. **Note:** the clear-text token is shown only once, at creation; after
that LiteLLM stores only a hash. Save it immediately.

### vLLM / vLLM-Omni
See A.1 and A.2.

### Whisper recipe / recipe image
An extended standard vLLM image with additional audio libraries built in (for
speech-to-text). "Recipe" refers to the build instructions. It has to be
rebuilt on every standard vLLM update.

---

## See also

The practical step-by-step instructions where these terms appear are in the
[operations manual](06-operations-manual.md). The background is in the
[functional overview](01-functional-overview.md) and the
[architecture documentation](03-architecture.md).
