# Docker image builds for vLLM and vLLM-Omni

## Overview

The manager uses different Docker images depending on the model type. Some
still have to be built locally because they are not available on Docker Hub.

| Image | Source | Used for |
|-------|--------|----------|
| `vllm/vllm-openai:v0.35.0` | Docker Hub (pull) | Chat, vision, embedding |
| `vllm/vllm-omni:v0.34.0` | Docker Hub (pull) | TTS, image generation |
| `vllm/vllm-openai:v0.35.0-whisper` | Built locally (recipe) | Speech-to-text (Qwen3-ASR) |
| `vllm/vllm-openai:v0.35.0-audio` | Built locally (recipe) | Realtime STT (Voxtral-STT) |

> Images from vLLM 0.33 onward are built for CUDA 13 and need a matching host
> driver. Check NVIDIA's compatibility table before upgrading a host. The images
> ship a uv-managed virtualenv under `/opt/venv`.

## 1. vLLM base image (Docker Hub)

Just pull it - no local build needed:

```bash
sudo docker pull vllm/vllm-openai:v0.35.0
```

## 2. vLLM-Omni

The official Omni image is published on Docker Hub:

```bash
sudo docker pull vllm/vllm-omni:v0.34.0
```

The image defines an empty entrypoint, so the manager passes
`vllm serve ... --omni` as the command. Stage configs (YAML files for
multi-stage pipelines) live under `vllm_omni/deploy/` inside the image.

## 3. Recipe images (for STT models)

The vLLM base image contains **no** audio libraries (whisper, librosa,
soundfile). STT models therefore need recipe images.

### Whisper recipe (for Qwen3-ASR)

```bash
sudo docker build -t vllm/vllm-openai:v0.35.0-whisper - << 'EOF'
FROM vllm/vllm-openai:v0.35.0
RUN pip install --no-cache-dir --break-system-packages \
    openai-whisper librosa>=0.10.2 soundfile>=0.12.1 pydub>=0.25.1 soxr
EOF
```

### Audio recipe (for Voxtral-STT / realtime)

```bash
sudo docker build -t vllm/vllm-openai:v0.35.0-audio - << 'EOF'
FROM vllm/vllm-openai:v0.35.0
RUN pip install --no-cache-dir --break-system-packages \
    mistral_common>=1.9.0 librosa>=0.10.2 soundfile>=0.12.1 pydub>=0.25.1 soxr
EOF
```

Size: ~23 GB each (about 2 GB more than the base). Duration: 2-3 minutes.

### How the recipe build installs packages

Current vLLM images ship a uv-managed virtualenv. The manager's recipe build
uses `uv pip install` when `uv` is present and falls back to
`pip install --break-system-packages` for images with a system Python. The
manual commands above use the pip form, which works in both layouts.

The recipe packages are lightweight and do not conflict with vLLM, so
`--no-deps` is not used.

## 4. Special cases

### Fish Speech S2 Pro (experimental, currently unstable)

Fish Speech needs the `fish-speech` Python package, which is in no standard
image. The build is more involved because `fish-speech` depends on PyTorch and
can break the vLLM installation:

```bash
sudo docker build -t vllm/vllm-omni:v0.34.0-fish - << 'EOF'
FROM vllm/vllm-omni:v0.34.0
RUN apt-get update && \
    apt-get install -y portaudio19-dev && \
    apt-get clean && rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --break-system-packages --no-deps \
      git+https://github.com/fishaudio/fish-speech.git && \
    pip install --no-cache-dir --break-system-packages \
      pyaudio descript-audio-codec argbind randomname julius
EOF
```

Notes:

- `--no-deps` is needed **only here**. Without it `fish-speech` overwrites
  PyTorch/torchaudio and destroys the vLLM C extensions
  (`ImportError: undefined symbol`).
- The individual dependencies (pyaudio, descript-audio-codec and so on) are
  installed separately, without `--no-deps`.
- `portaudio19-dev` is a system dependency of pyaudio.
- **Known bug:** the installed fish-speech `DAC.decode()` signature does not
  match vLLM-Omni (`TypeError: DAC.decode() takes 2 positional arguments but 3
  were given`). This is an upstream bug in the vLLM-Omni Fish Speech support.

## Summary: which model needs which image?

| Model | Type | Image | Build method |
|-------|------|-------|--------------|
| Qwen3.x, Kimi-K2.x | Chat/vision | `vllm-openai:v0.35.0` | `docker pull` |
| Qwen3-ASR | Speech-to-text | `vllm-openai:v0.35.0-whisper` | Recipe build |
| Voxtral-STT | Realtime STT | `vllm-openai:v0.35.0-audio` | Recipe build |
| Voxtral-4B-TTS | Text-to-speech | `vllm-omni:v0.34.0` | `docker pull` |
| Qwen3-TTS | Text-to-speech | `vllm-omni:v0.34.0` | `docker pull` |
| Flux2-dev | Image generation | `vllm-omni:v0.34.0` | `docker pull` |
| Fish S2 Pro | Text-to-speech | `vllm-omni:v0.34.0-fish` | Special build (unstable) |

## Building everything at once

```bash
# 1. Pull the base images:
sudo docker pull vllm/vllm-openai:v0.35.0
sudo docker pull vllm/vllm-omni:v0.34.0

# 2. Build the recipes:
sudo docker build -t vllm/vllm-openai:v0.35.0-whisper - << 'EOF'
FROM vllm/vllm-openai:v0.35.0
RUN pip install --no-cache-dir --break-system-packages \
    openai-whisper librosa>=0.10.2 soundfile>=0.12.1 pydub>=0.25.1 soxr
EOF

sudo docker build -t vllm/vllm-openai:v0.35.0-audio - << 'EOF'
FROM vllm/vllm-openai:v0.35.0
RUN pip install --no-cache-dir --break-system-packages \
    mistral_common>=1.9.0 librosa>=0.10.2 soundfile>=0.12.1 pydub>=0.25.1 soxr
EOF

# 3. Verify:
sudo docker images | grep -E "v0.20|v0.22"
```

The manager can do the recipe builds for you: the Updates tab has a
"build recipe image" action, and starting a model whose recipe image is missing
triggers the build automatically.

## Cleaning up old images

Old images stay behind after a version change:

```bash
# Show the old versions:
sudo docker images | grep -E "vllm|litellm|caddy" | sort

# Delete specific ones (example for v0.34.x):
sudo docker rmi vllm/vllm-openai:v0.34.0-whisper 2>/dev/null
sudo docker rmi vllm/vllm-openai:v0.34.0-audio 2>/dev/null

# Or every unused image:
sudo docker image prune -a
# CAUTION: this deletes ALL images not used by a container.
```

The Updates tab has a safer equivalent: "clean up unused recipe images" removes
only recipe images that no configured model references any more.
