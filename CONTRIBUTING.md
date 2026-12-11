# Contributing

Thanks for taking a look. This is a single-maintainer project, so please open
an issue before starting on anything substantial — it saves you work if the
change does not fit.

## Language

**The repository is English.** Code comments, docstrings, documentation, issue
titles, commit messages and pull request descriptions are all in English.

**The user interface is bilingual, with German as the source language.** This
is the one exception and it needs explaining, because it looks like an
inconsistency otherwise.

The UI ships in German (`/de`) and English (`/en`). Internally the German
strings in `manager.py` *are* the dictionary keys; `i18n/en.json` maps them to
English. Inverting this would mean rewriting every UI string in the code plus
all 866 dictionary keys, at real risk of silent breakage, for no user-visible
benefit — both languages are served either way.

What this means in practice:

- **Adding or changing a UI string:** write the German text in the code, then
  add the matching entry to `i18n/en.json`.
- **Everything else:** English.
- **Never translate a string literal in `manager.py`** unless you also update
  `i18n/en.json`. String literals are dictionary keys; changing one silently
  drops its translation, and the English UI falls back to showing German.

Run the checker before submitting:

```bash
python3 tools/check-i18n.py
```

It derives test cases from the source via AST and fails on any German backend
line without a dictionary entry. Language-neutral lines that need no
translation go on the reviewed ignore list `tools/i18n-neutral-ok.txt`; extend
it with `--accept-neutral` and then review what was added.

## Before opening a pull request

"Verified" means these five commands pass:

```bash
python3 -m py_compile manager.py tools/check-i18n.py
bash -n install.sh
python3 -c "import json; json.load(open('i18n/en.json'))"
python3 tools/check-i18n.py
python3 -m unittest discover -s tests
```

CI runs the same five. The tests in `tests/` follow requests through the
generated Caddyfile and LiteLLM config (which key opens which route, unusual
paths, names and ports across the layers); they need the packages from
`requirements.txt` and no Docker. When you change routing, extend the key
table in `tests/test_request_path.py`. If the generator starts to use a Caddy
directive that `tests/caddy_sim.py` does not model, the tests fail on purpose:
add the directive there, following the Caddy source.

Note what these checks do **not** catch: nothing is started. Code that
compiles can still crash on startup with a `NameError`, and a Caddyfile that
passes the tests can still be rejected by Caddy. If you can, run
`caddy validate` on the generated Caddyfile and run the manager against real
hardware and confirm `systemctl is-active` before and after.

## Architecture constraints worth knowing

A few invariants exist because breaking them caused real bugs. Please keep
them:

- **One source for the command and the image.** `build_vllm_command()` and
  `resolve_model_image()` are called by both the start path and the consistency
  tab's target computation. Do not mirror that logic anywhere else — drift
  between the two is exactly what these helpers exist to prevent.
- **Replica helpers stay at module level.** `get_replica_names()`,
  `split_gpus_for_replicas()`, `validate_replica_layout()` and
  `build_replica_model()` are shared by the start path, `apply_updates` and the
  consistency report. Keep them there: `DockerManager` cannot reach a closure
  inside `create_app`, and a second derivation of the replica layout makes the
  report flag correctly running containers as divergent.
- **`compute_expected_spec()` is side-effect free.** It writes no files and
  starts no builds. The consistency tab is read-only by design.
- **Infrastructure safety.** `stop_postgres()` must never remove the container
  or the volume. `safe_restart_litellm()` must never touch PostgreSQL or Caddy.
  The `litellm-db-data` volume holds every virtual key.
- **`watermark_mode` is the only marking setting of a model.** The vLLM flag,
  the policy file and the detector targets are derived from it. Do not add a
  second switch: the Marking tab promises that its table shows what actually
  happens.
- **The watermark key never enters a container command or the policy file.**
  vLLM reads it from a mounted file; only `config.json`, `watermark/keys/` and
  `watermark/detector/detector.json` contain it.
- **The two programs that run inside containers are string constants** in
  `manager.py` (`WATERMARK_LITELLM_CALLBACK`, `WATERMARK_DETECTOR_SERVER`).
  `py_compile` does not look inside strings, so CI compiles them separately.
- **`MANAGER_LABEL` is how the manager finds its own containers.** Changing
  its value orphans every already-running container from the cleanup and
  decommissioning paths.

## Style

- Follow the surrounding code. It is deliberately plain Python with no
  framework and few abstractions.
- Comments explain *why*, not *what*. Several existing comments record the
  reasoning behind a non-obvious choice — that is the standard to match.
- Keep `manager.py` self-contained. Adding a dependency needs a reason; adding
  a second source file needs a better one.

## Reporting bugs

Use the issue templates. For anything involving a running deployment, include:

- the manager version (`__version__` in `manager.py`)
- the relevant part of `journalctl -u gpu-llm-manager`
- the GPU model and driver version
- the vLLM image tag actually in use (`docker inspect vllm-<model> --format '{{.Config.Image}}'`)

**Do not paste `config.json`.** It contains the master key, the database
password and the Grafana password. Redact any log lines containing `sk-`
tokens.

For security issues, see [SECURITY.md](SECURITY.md) — please do not open a
public issue.

## License

By contributing you agree that your contributions are licensed under the
[MIT License](LICENSE).
