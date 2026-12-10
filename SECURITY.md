# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository, rather than opening a public issue.

Please include the affected version, a description of the impact, and steps to
reproduce it. This is a side project without a paid support contract, so there
is no guaranteed response time, but reports are taken seriously and you will
get an acknowledgement.

## Threat model

Be explicit about what this tool is: **a privileged control plane for Docker
and GPUs.** It is designed to be operated by an administrator on a trusted
network, not to be exposed to untrusted users.

### Assumed deployment

- the manager binds to `127.0.0.1:7860` and is reached through an SSH tunnel
- only administrators have access to the host and to the UI
- the only optionally internet-facing surface is Caddy on port 443, protected
  by API keys and an IP allowlist for the admin area

### In scope

- privilege escalation from an API client (through the `/v1/*` or
  `/models/<n>/v1/*` routes) to the manager or the host
- leakage of API keys, the master key, the database password or the
  HuggingFace token through the UI, generated configuration files or logs
- Caddyfile or LiteLLM config injection through crafted model names, hostnames
  or extra arguments
- bypassing the per-model restriction of a virtual key or an alias hostname
- the model security scan failing to flag a repository pattern it claims to
  detect
- obtaining unmarked text from a model in Strict mode, or from a model in
  Managed mode without a key that lists an exempt alias, through Caddy or
  LiteLLM
- leakage of a watermark key through the UI, logs, the policy file, a
  container command or the evidence report

### Out of scope

- **Anyone with access to the web UI is an administrator.** The UI has no user
  accounts, roles or permissions. It can start containers, allocate GPUs and
  read every secret. Exposing it to a non-administrator is a deployment error,
  not a vulnerability.
- **Open access mode** deliberately accepts any non-empty bearer token on the
  inference endpoints. Its
  security rests entirely on the firewall in front of the server. This is
  documented in
  [docs/design/open-access.md](docs/design/open-access.md), including the fact
  that a client can address another model by putting its name in the request
  body.
- **`trust_remote_code`** executes third-party Python code from a model
  repository inside the container. That is the documented purpose of the flag.
  The security scan surfaces risk indicators; it is not a sandbox.
- Vulnerabilities in vLLM, LiteLLM, Caddy, Gradio, PostgreSQL or the NVIDIA
  stack. Report those to their respective projects. If a manager default makes
  such a vulnerability materially worse, that is in scope.
- **Removing a watermark from text.** Statistical text watermarks do not
  survive paraphrasing or translation. That is a property of the technique.
- **Opting out of audio marking** on a direct route, which vLLM-Omni permits
  per request and the manager documents.
- Model output: correctness, bias, and anything the model itself says or does.

## Security-relevant defaults

These are deliberate and documented in
[docs/04-system-impact.md](docs/04-system-impact.md):

- the web UI binds to localhost only
- PostgreSQL and LiteLLM expose no host port; they are reachable only inside
  the `llm-network` Docker network
- `DATABASE_URL` exists only as a container environment variable, never in a
  configuration file
- `config.json` is readable by the service user only (0600) and contains the master key, the
  database password and the Grafana password
- secrets are masked in the UI by default; the reveal toggle is per-session and
  never persisted
- Grafana requires a login (`GF_AUTH_ANONYMOUS=false`) with a generated
  32-hex password, and is reachable only behind the admin IP filter or an SSH
  tunnel
- no analytics, no telemetry, no external fonts

## Supported versions

Only the latest release receives fixes. There are no maintained release
branches.
