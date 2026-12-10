# System impact

This document describes every change the manager makes to the server. It is
the basis for security reviews, change management and decommissioning.

## Overview

| Category | Component | Change | Reversible |
|----------|-----------|--------|:----------:|
| File system | `/opt/gpu-llm-manager/` | Configuration directory | yes |
| File system | `/raid/hf-cache/` | HuggingFace model cache (potentially TB) | yes |
| systemd | `gpu-llm-manager.service` | Service unit | yes |
| Docker | Containers (vllm-*, litellm-*, caddy-*, litellm-db) | Created at runtime | yes |
| Docker | Containers (prometheus, grafana, nvidia-gpu-exporter) | Created when monitoring starts (optional) | yes |
| Docker | Network `llm-network` | Bridge network | yes |
| Docker | Volume `litellm-db-data` | PostgreSQL data (virtual keys) | yes |
| Docker | Volumes `caddy_data`, `caddy_config` | TLS certificates | yes |
| Docker | Images (~60-80 GB total) | Pulled or built | yes |
| GPU | MIG partitions | GPU configuration changed | yes (can be disabled) |
| Network | Port 7860 (localhost) | Gradio web UI | yes |
| Network | Port 443 (external) | Caddy HTTPS (optional) | yes |

## Bilingual UI (process resources)

The manager builds two Gradio instances in the same process (German under
`/de`, English under `/en`, 377 components each), costing roughly 100 MB extra
RAM. No additional ports are opened (both instances live behind 7860), registry
lookups are not duplicated (TTL cache), and the energy monitor runs as a single
thread. The translations live in `i18n/en.json` next to `manager.py`; if the
file is missing the application runs unchanged and shows German text under
`/en`.

## Docker resources at runtime

### Containers

| Container | Image | Created when | Port | Persistent |
|-----------|-------|--------------|------|:----------:|
| `vllm-<model>` | vllm-openai / vllm-omni | Starting a model | Docker-internal :8000 | No |
| `litellm-proxy` | litellm-database | Starting LiteLLM | Docker-internal :4000 | No |
| `litellm-db` | postgres:16-alpine | First virtual key | Docker-internal :5432 | Volume |
| `caddy-proxy` | caddy:2.11.9 | Enabling HTTPS | External :80, :443 | Volume |
| `prometheus` | prom/prometheus:v3.4.0 | Starting monitoring | Docker-internal :9090 | Volume |
| `grafana` | grafana/grafana:11.6.0 | Starting monitoring | 127.0.0.1:3000 | Volume |
| `nvidia-gpu-exporter` | dcgm-exporter:4.5.2-4.8.1-distroless | Starting monitoring | Host network :9400 | No |
| `watermark-detector` | the vLLM image of a marked model | Starting the detector | Docker-internal :9000 | No |

### Docker volumes

| Volume | Contents | Created when | Importance |
|--------|----------|--------------|------------|
| `litellm-db-data` | PostgreSQL data (virtual keys, spend tracking) | First virtual key | **Critical - never delete** |
| `caddy_data` | TLS certificates (Let's Encrypt / ACME) | Enabling HTTPS | Important |
| `caddy_config` | Caddy runtime config | Enabling HTTPS | Regenerable |
| `prometheus-data` | Prometheus time series (metrics of all models) | Starting monitoring | Important (historical data) |
| `grafana-data` | Grafana database (dashboards, user settings) | Starting monitoring | Regenerable |

### Docker images (disk usage)

| Image | Size (extracted) | Source |
|-------|------------------|--------|
| `vllm/vllm-openai:v0.35.0` | ~21 GB | Docker Hub |
| `vllm/vllm-omni:v0.34.0` | ~24 GB | Docker Hub |
| `vllm/vllm-openai:v0.35.0-whisper` | ~23 GB | Built locally (recipe) |
| `vllm/vllm-openai:v0.35.0-audio` | ~23 GB | Built locally (recipe) |
| `ghcr.io/berriai/litellm-database:main-stable` | ~1.8 GB | GitHub Container Registry |
| `postgres:16-alpine` | ~0.1 GB | Docker Hub |
| `caddy:2.11.9` | ~0.06 GB | Docker Hub |
| `prom/prometheus:v3.4.0` | ~0.3 GB | Docker Hub (optional) |
| `grafana/grafana:11.6.0` | ~0.5 GB | Docker Hub (optional) |
| `nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless` | ~0.4 GB | Docker Hub (optional) |

**Total for Docker images: ~60-80 GB**, depending on how many older versions
are kept.

## GPU changes

### MIG (Multi-Instance GPU)

When MIG is enabled, the manager changes the GPU configuration:

```bash
nvidia-smi -i <gpu> --mig 1               # enable MIG mode
nvidia-smi -i <gpu> -r                    # GPU reset required
nvidia-smi mig -i <gpu> -cgi <profile> -C # create MIG instances
```

Consequences:

- The GPU is briefly unavailable during the reset
- Every running container on that GPU has to be stopped first
- The MIG configuration only survives a reboot through the restore mechanism

Undo:

```bash
nvidia-smi mig -i <gpu> -dci    # delete the instances
nvidia-smi -i <gpu> --mig 0     # disable MIG
nvidia-smi -i <gpu> -r          # GPU reset
```

### GPU resource usage

- Containers get exclusive access to their assigned GPUs via `device_requests`
- vLLM sizes its KV cache from the memory free after warmup and uses the
  whole assigned GPU; set `--gpu-memory-utilization` in the extra args to
  share a GPU
- MIG instances: a container gets an isolated GPU partition
- Power monitoring: read-only access via `nvidia-smi`, every 2 seconds

## Files created automatically

| File | Created when | Contents |
|------|--------------|----------|
| `config.json` | First start | Models, API keys, image versions, HTTPS config, db_password |
| `litellm-config.yaml` | Enabling LiteLLM | LiteLLM proxy routing (generated) |
| `Caddyfile` | Enabling HTTPS | HTTPS reverse proxy with multi-key auth |
| `mig_config.json` | Changing MIG | MIG profiles and instances per GPU |
| `prometheus.yml` | Starting monitoring | Prometheus scrape targets (generated) |
| `grafana/provisioning/` | Starting monitoring | Grafana datasource + dashboard JSON |
| `exports/*.csv` | Energy export | Session data |
| `watermark/keys/<profile>.key` | Marking a model | Watermark key, mode 0600, mounted read-only into vLLM |
| `watermark/litellm/` | Marking a model | Policy callback and policy file for LiteLLM (no keys) |
| `watermark/detector/` | Marking a model | Detector program, configuration with keys (0600), tokenizer copies |
| `exports/watermark-report-*.md` | Evidence export | Report without keys |

## Network ports

| Port | Protocol | Bind address | Purpose | Enabled |
|------|----------|--------------|---------|---------|
| 7860 | HTTP | 127.0.0.1 | Gradio web UI | Always |
| 8000 | HTTP | Docker-internal | vLLM API (per container) | Per model |
| 4000 | HTTP | Docker-internal | LiteLLM proxy | Optional |
| 5432 | TCP | Docker-internal | PostgreSQL | Optional |
| 80 | HTTP | 0.0.0.0 | Caddy HTTP -> HTTPS redirect | Optional |
| 443 | HTTPS | 0.0.0.0 | Caddy reverse proxy | Optional |
| 3000 | HTTP | 127.0.0.1 | Grafana (SSH tunnel) | Optional |
| 9090 | HTTP | Docker-internal | Prometheus | Optional |
| 9400 | HTTP | Host network (iptables) | nvidia-gpu-exporter (DCGM) | Optional |

Ports 4000 and 5432 are NOT reachable on the host; they exist only inside the
`llm-network` Docker network. Port 7860 is reachable on localhost only. Port
443 is the only externally reachable port and is opened only when HTTPS is
configured explicitly.

## Security-relevant aspects

### Passwords and secrets

| Secret | Stored in | Generation |
|--------|-----------|------------|
| Master API key | config.json | Automatic (48 hex) |
| Direct-route keys | config.json | Automatic (40 hex) |
| Virtual keys | PostgreSQL | LiteLLM API |
| DB password | config.json (as `db_password`) | Automatic (32 hex) |
| Grafana password | config.json (as `grafana_password`) | Automatic (32 hex) |
| Alias virtual keys | config.json (in `alias_hostnames[].virtual_key`) | Automatic, via the LiteLLM API |
| DATABASE_URL | Environment variable in the LiteLLM container only | Never written to a file |
| Watermark keys | config.json (in `watermark_profiles`), `watermark/keys/`, `watermark/detector/detector.json` | Automatic (63 bit) |
| Detection keys | config.json (in `detection_keys`), Caddyfile | Automatic (40 hex) |

### What is NOT changed

- **Kernel:** no kernel modules, no DKMS, no kernel parameters
- **NVIDIA driver:** never installed or modified
- **Bootloader / GRUB:** untouched
- **SSH configuration:** untouched
- **cron / systemd timers:** no scheduled tasks
- **System Python:** no packages installed into the system Python (everything
  lives in the venv)
- **User accounts:** no new users

### Host services and firewall (monitoring)

GPU monitoring requires these host-level changes:

- **nvidia-dcgm** has to run on the host (`systemctl enable nvidia-dcgm`). It
  is installed by default on DGX systems. The DCGM exporter container talks to
  it in remote mode.
- **iptables:** one rule in the `DOCKER-USER` chain lets Docker containers
  reach port 9400 (DCGM exporter):
  `iptables -I DOCKER-USER -p tcp --dport 9400 -j ACCEPT`. It has to be made
  persistent (`iptables-save`).

## Full decommissioning

```bash
# 1. Stop and remove the service
sudo systemctl stop gpu-llm-manager
sudo systemctl disable gpu-llm-manager
sudo rm /etc/systemd/system/gpu-llm-manager.service
sudo systemctl daemon-reload

# 2. Remove every managed Docker container
docker ps -a --filter "label=managed-by=gpu-llm-manager" -q | xargs -r docker rm -f
docker rm -f litellm-db 2>/dev/null
docker network rm llm-network 2>/dev/null

# 3. Remove the Docker volumes
docker volume rm litellm-db-data caddy_data caddy_config 2>/dev/null
docker volume rm prometheus-data grafana-data 2>/dev/null

# 4. Remove the Docker images (optional, frees ~60 GB)
docker rmi vllm/vllm-openai:v0.35.0 vllm/vllm-omni:v0.34.0 2>/dev/null
docker rmi vllm/vllm-openai:v0.35.0-whisper vllm/vllm-openai:v0.35.0-audio 2>/dev/null
docker rmi ghcr.io/berriai/litellm-database:main-stable 2>/dev/null
docker rmi postgres:16-alpine caddy:2.11.9 2>/dev/null
docker rmi prom/prometheus:v3.4.0 grafana/grafana:11.6.0 2>/dev/null
docker rmi nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless 2>/dev/null

# 5. Remove the iptables rule (monitoring)
sudo iptables -D DOCKER-USER -p tcp --dport 9400 -j ACCEPT 2>/dev/null
sudo sh -c 'iptables-save > /etc/iptables/rules.v4' 2>/dev/null

# 6. Disable MIG (if it was enabled)
for gpu in 0 1 2 3 4 5 6 7; do
    nvidia-smi mig -i $gpu -dci 2>/dev/null
    nvidia-smi -i $gpu --mig 0 2>/dev/null
done

# 7. Remove the application directory
sudo rm -rf /opt/gpu-llm-manager

# 8. Remove the model cache (CAUTION: this can be hundreds of GB or several TB)
# sudo rm -rf /raid/hf-cache
```

> The `managed-by` label is set by `MANAGER_LABEL` in `manager.py`. If you
> change it, containers started under the old value are no longer found by the
> command above.
