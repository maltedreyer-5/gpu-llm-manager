# GPU LLM Manager

A single-file, web-based control panel for running LLM inference on your own
NVIDIA GPU servers. It manages the full stack: **vLLM** (and vLLM-Omni)
containers, **MIG partitioning**, a **LiteLLM** OpenAI-compatible gateway with
API keys and spend tracking, **Caddy** HTTPS routing, a model download cache,
**benchmarks**, **energy monitoring**, a static **model security scan**, and a
consistency check between configuration and running containers — all from one
Gradio UI, available in **German and English** (`/de` and `/en`).

## Highlights

- One Python file (`manager.py`) plus one translation file — no framework, no
  database required to start
- Deploys models as Docker containers with pinned vLLM versions per model,
  replicas and load balancing
- MIG lifecycle (enable, partition, restore after reboot) with time budgets and
  safety checks
- OpenAI-compatible endpoint via LiteLLM: virtual keys, rate limits, per-model
  aliases, cost tracking
- Benchmark reports (TTFT/TPOT/percentiles), energy sessions (Wh per 1,000
  tokens), scenario explorer for VRAM planning
- Marking of AI-generated output: text watermark with strict or managed mode per
  model, audio watermark, detector with per-requester keys, evidence report
- Static security scan of downloaded model repositories (pickle, network calls,
  `trust_remote_code`)
- Bilingual UI; translations live in `i18n/en.json`, verified by
  `tools/check-i18n.py`

## Quick start

```bash
sudo bash install.sh          # installs venv, systemd service, dependencies
sudo bash install.sh --check  # check prerequisites only, change nothing
```

Then open `http://localhost:7860` through an SSH tunnel — the UI redirects to
`/de` or `/en` based on your browser language.

Requirements: Linux, NVIDIA driver + container toolkit, Docker, Python 3.10+.

Details, manual installation and the operations guide: see the
[documentation index](docs/README.md).

## ⚠️ Security note

This tool controls Docker and GPUs with far-reaching privileges. Run it only
behind an SSH tunnel or firewall, never exposed to the public internet. The
LiteLLM admin interface stays on localhost by design. See
[SECURITY.md](SECURITY.md) for the threat model and how to report a
vulnerability.

## Documentation

- [Functional overview](docs/01-functional-overview.md) — what it does and how to use it
- [Installation and setup](docs/02-installation.md)
- [Architecture and internals](docs/03-architecture.md)
- [System impact](docs/04-system-impact.md) — what it changes, and how to undo it
- [Operations manual](docs/06-operations-manual.md) — step-by-step procedures
- [Glossary](docs/07-glossary.md)
- [Marking of AI-generated content](docs/08-marking.md) — modes, request path, detection
- [Changelog](CHANGELOG.md)

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for how the project is organised, including a note on the bilingual UI: German
is the source language of the UI strings and the key into `i18n/en.json`, while
the repository itself — code comments, documentation, issues, commits — is
English.

## Third-party components

The manager orchestrates software it does not bundle. These are pulled as
Docker images or installed as Python packages at runtime:

| Component | License |
|-----------|---------|
| [vLLM](https://github.com/vllm-project/vllm) / vLLM-Omni | Apache-2.0 |
| [LiteLLM](https://github.com/BerriAI/litellm) | MIT |
| [Caddy](https://github.com/caddyserver/caddy) | Apache-2.0 |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 |
| [PostgreSQL](https://www.postgresql.org/) | PostgreSQL License |
| [Prometheus](https://github.com/prometheus/prometheus), [Grafana](https://github.com/grafana/grafana) | Apache-2.0, AGPL-3.0 |
| [NVIDIA DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter) | Apache-2.0 |

Model weights carry their own licenses. Verifying that a model's license
permits your intended use is the operator's responsibility.

## License

[MIT](LICENSE) © 2026 Malte Dreyer
