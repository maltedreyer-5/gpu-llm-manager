# Installation and setup

## System requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Operating system | Ubuntu 22.04+ | Ubuntu 24.04 |
| CPU architecture | x86_64 | x86_64 |
| NVIDIA driver | as required by CUDA 13 (see NVIDIA's compatibility table) | current production branch |
| CUDA | 13.0 (shipped in the vLLM image) | 13.0+ |
| Docker | 24.0+ | 29.0+ |
| NVIDIA Container Toolkit | 1.14+ | latest |
| Python | 3.10+ | 3.12 |
| GPU VRAM | 16 GB (7B INT4) | 80 GB+ (70B+ FP16) |
| System RAM | 64 GB | 256 GB+ |
| Disk space | 100 GB (OS + tools + images) | 2 TB+ (model cache + Docker images) |

### GPU compatibility

| GPU | VRAM | Typical models | MIG support |
|-----|------|----------------|:-----------:|
| RTX 4090 | 24 GB | 7B FP16, 13B INT4 | no |
| A100 | 40/80 GB | 70B FP8 (2x), 405B (8x) | yes |
| H100 | 80/94 GB | 70B FP16, 405B (4-8x) | yes |
| H200 | 141 GB | 70B FP16, 405B (4x) | yes |
| B200 | 192 GB | 70B FP16 (1x), 405B (2-4x) | yes |

## Installation

### Scripted installation

```bash
sudo bash install.sh          # full installation
sudo bash install.sh --check  # check prerequisites only, change nothing
```

The script checks the driver, Docker, the NVIDIA Container Toolkit and Python,
creates the virtualenv and the systemd unit, and runs a firewall check on port
7860. The image names it prints for `docker pull` are read from `manager.py`,
and it writes no image versions into `config.json`, so the manager's built-in
defaults are the single place where versions are maintained. It installs into `/opt/gpu-llm-manager` and registers the service as
`gpu-llm-manager`.

> **Installing over an existing deployment.** If `/opt/gpu-llm-manager` does
> not exist but another `/opt/<name>/` already contains `manager.py` and
> `config.json`, the script installs into that directory instead of creating a
> second service alongside it, and says which one it picked. Set `SERVICE_NAME`
> explicitly to override this in either direction.

### Manual installation

```bash
# 1. Directories
sudo mkdir -p /opt/gpu-llm-manager
sudo mkdir -p /raid/hf-cache        # or /var/lib/llm-cache

# 2. Copy the files
sudo cp manager.py /opt/gpu-llm-manager/
sudo mkdir -p /opt/gpu-llm-manager/i18n
sudo cp i18n/en.json /opt/gpu-llm-manager/i18n/   # English UI strings
sudo cp requirements.txt /opt/gpu-llm-manager/

# 3. Virtual environment
sudo python3 -m venv /opt/gpu-llm-manager/venv
sudo /opt/gpu-llm-manager/venv/bin/pip install -r /opt/gpu-llm-manager/requirements.txt

# 4. Create the systemd service
sudo tee /etc/systemd/system/gpu-llm-manager.service << 'EOF'
[Unit]
Description=LLM Manager
After=network.target docker.service
Requires=docker.service
# StartLimit* belongs in [Unit] - systemd ignores it in [Service].
StartLimitIntervalSec=60
StartLimitBurst=3

[Service]
Type=simple
User=root
WorkingDirectory=/opt/gpu-llm-manager
Environment="LLM_MANAGER_CONFIG_DIR=/opt/gpu-llm-manager"
Environment="HF_CACHE_DIR=/raid/hf-cache"
# Secrets (HF_TOKEN and friends) do not belong in the unit file. The leading
# "-" makes the file optional.
EnvironmentFile=-/etc/gpu-llm-manager.env
ExecStart=/opt/gpu-llm-manager/venv/bin/python /opt/gpu-llm-manager/manager.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# 5. Start the service
sudo systemctl daemon-reload
sudo systemctl enable gpu-llm-manager    # autostart on reboot
sudo systemctl start gpu-llm-manager
```

> **Service user:** this manual unit runs the manager as `root`. `install.sh`
> writes the unit with the installing user (or `--user`) instead, who must be
> in the `docker` group. Container management works either way; the MIG
> operations call `nvidia-smi` to change GPU modes and need root.

> **If you add security hardening:** `ProtectSystem=strict` makes the whole
> file system read-only. Every writable path then has to be listed in
> `ReadWritePaths` - **including the Docker socket**, because `connect()` on a
> Unix socket requires write permission on its inode. Without it the manager
> fails to start with "Docker not available":
>
> ```
> ProtectSystem=strict
> ReadWritePaths=/opt/gpu-llm-manager /raid/hf-cache /var/run/docker.sock
> ```
>
> With rootless Docker or Docker Desktop the socket path differs - check
> `echo $DOCKER_HOST`. The template in `install.sh` determines it automatically.

`systemctl enable` turns on autostart. After a reboot the manager comes back up
and restores every model that was running, plus LiteLLM, Caddy and monitoring,
with no manual intervention. Follow it with
`journalctl -u gpu-llm-manager -f`.

## Preparing the Docker images

```bash
# Base images:
sudo docker pull vllm/vllm-openai:v0.35.0
sudo docker pull vllm/vllm-omni:v0.34.0
sudo docker pull ghcr.io/berriai/litellm:v1.113.1
sudo docker pull ghcr.io/berriai/litellm-database:v1.113.1   # used once virtual keys exist
sudo docker pull postgres:16-alpine
sudo docker pull caddy:2.11.9

# Monitoring images (optional, only if you want the Grafana stack):
sudo docker pull prom/prometheus:v3.16.0
sudo docker pull grafana/grafana:13.4.0
sudo docker pull nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-distroless

# DCGM exporter prerequisite: the nvidia-dcgm service has to run on the host
# (installed and enabled by default on DGX systems):
sudo systemctl enable nvidia-dcgm
sudo systemctl start nvidia-dcgm

# iptables rule so Prometheus (Docker network) can reach the DCGM exporter
# (host network):
sudo iptables -I DOCKER-USER -p tcp --dport 9400 -j ACCEPT
sudo mkdir -p /etc/iptables && sudo sh -c 'iptables-save > /etc/iptables/rules.v4'

# Recipe images for speech-to-text:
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
```

See [05-docker-images.md](05-docker-images.md) for the recipe mechanism.

## Bringing it up

### Controlling the service

```bash
sudo systemctl start gpu-llm-manager      # start
sudo systemctl stop gpu-llm-manager       # stop
sudo systemctl restart gpu-llm-manager    # restart
sudo systemctl status gpu-llm-manager     # status
journalctl -u gpu-llm-manager -f          # logs
```

### Access

```bash
# SSH tunnel (recommended):
ssh -L 7860:localhost:7860 user@gpu-server
```

Then open `http://localhost:7860` in your local browser. The root path
redirects to `/de/` or `/en/` based on the browser's Accept-Language header;
the English strings come from `i18n/en.json` next to `manager.py`.

### First-run checklist

1. **Set the HuggingFace token** (Settings) - required for gated models
2. **Check the image versions** (Updates). The defaults are built into the
   manager and apply as long as a field is left unchanged:
   - vLLM: `v0.35.0`
   - vLLM-Omni: `v0.34.0`
   - LiteLLM: `v1.113.1`
   - Caddy: `2.11.9`
3. **Set up HTTPS** (LiteLLM & HTTPS) - hostname, e-mail, ACME server
4. **Add the first model** (Add model)
5. **Start LiteLLM** - the proxy for chat, vision, embedding and rerankers
6. **Create API keys** (API keys)
7. **Optional: start monitoring** - Prometheus and Grafana for token usage,
   latency and GPU metrics

### Setting up MIG (optional)

For small models (STT, TTS) on MIG instances:

1. Open the MIG tab
2. Select a GPU (stop every container on that GPU first)
3. Enable MIG - the GPU is reset briefly
4. Create instances (e.g. 7x 1g.45gb on a B200)
5. When adding a model, pick a MIG instance instead of a whole GPU

## Generated configuration files

| File | Path | Contents |
|------|------|----------|
| `config.json` | `/opt/gpu-llm-manager/config.json` | models, API keys, db_password, image versions, HTTPS |
| `litellm-config.yaml` | `/opt/gpu-llm-manager/litellm-config.yaml` | LiteLLM proxy routing |
| `Caddyfile` | `/opt/gpu-llm-manager/Caddyfile` | HTTPS reverse proxy with multi-key auth |
| `mig_config.json` | `/opt/gpu-llm-manager/mig_config.json` | MIG partitioning per GPU |

None of these belong in version control - they are host-specific and contain
secrets. The repository's `.gitignore` excludes them.

### Backup and restore

```bash
# Backup (everything that matters):
sudo tar czf ~/llm-manager-backup-$(date +%Y%m%d).tar.gz \
  /opt/gpu-llm-manager/config.json \
  /opt/gpu-llm-manager/mig_config.json

# Restore:
sudo tar xzf ~/llm-manager-backup-YYYYMMDD.tar.gz -C /
sudo systemctl restart gpu-llm-manager
# Then in the manager: "Restore everything"
```

## Updating

```bash
# 1. Put the new manager.py in place
sudo cp ~/manager.py /opt/gpu-llm-manager/manager.py
sudo cp ~/i18n/en.json /opt/gpu-llm-manager/i18n/en.json   # if translations changed

# 2. Restart the service
sudo systemctl restart gpu-llm-manager
```

`config.json` is **not** overwritten by an update - every model configuration
survives.

### Image update (new vLLM version)

```bash
# 1. Pull the new base image:
sudo docker pull vllm/vllm-openai:v0.35.0   # example

# 2. Rebuild the recipes:
sudo docker build -t vllm/vllm-openai:v0.35.0-whisper - << 'EOF'
FROM vllm/vllm-openai:v0.35.0
RUN pip install --no-cache-dir --break-system-packages \
    openai-whisper librosa>=0.10.2 soundfile>=0.12.1 pydub>=0.25.1 soxr
EOF

# 3. In the manager: Updates -> refresh the versions
# 4. Apply updates - only containers whose target image changed are restarted
```

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Manager does not start | Syntax error in config.json | `python3 -c "import json; json.load(open('/opt/gpu-llm-manager/config.json'))"` |
| Caddy restart loop | Doubled `{{` in the Caddyfile | `sudo sed -i 's/{{/{/g; s/}}/}/g' /opt/gpu-llm-manager/Caddyfile && sudo docker restart caddy-proxy` |
| LiteLLM auth errors | PostgreSQL password mismatch | Delete the PostgreSQL container and volume, clear `db_password`, restart the manager |
| Virtual keys return 500 | LiteLLM without DATABASE_URL | Check `docker inspect litellm-proxy` - `DATABASE_URL` has to be set in Env |
| Image "not found" | Wrong tag in `litellm_version` | `litellm_version` takes only the tag (e.g. `v1.113.1`), not the full image name |
| `litellm-proxy:4000` unreachable | Manager runs on the host, not inside the Docker network | The manager uses the container IP (`_get_litellm_url()`) |
| Model uses an old image | `image_override` set in config.json | In the manager: Manage -> clear the image override |
| System hang after deleting a container | Docker network operations block in the kernel | BMC/IPMI reboot, then "Restore everything" |
| MIG errors | Containers are running on that GPU | Stop every container on the GPU, then change MIG |
| Out-of-memory errors | Not enough VRAM | Use the GPU calculator, adjust quantisation or max_model_len |
