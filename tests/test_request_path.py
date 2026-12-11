"""Follows requests through Caddy, LiteLLM and the vLLM containers.

The tests generate the real Caddyfile and the real LiteLLM config from
manager.py for one scenario and then send requests through a model of the
stack:

    client -> Caddy (tests/caddy_sim.py) -> LiteLLM (LiteLLMModel below)
           -> vLLM container (name and port only)

They check three things:

1. Keys: every key type opens exactly the routes it is meant for.
2. Safety: nothing reaches an upstream that should not, also for unusual
   paths, spoofed headers and unusual names.
3. Consistency: Caddy, the LiteLLM config and the container start agree on
   names, ports and model lists.

What is modelled and what is real:

- Caddyfile, LiteLLM config, policy callback and container arguments are the
  real output of manager.py.
- Caddy's routing is interpreted by tests/caddy_sim.py.
- LiteLLM is reduced to its key check and its route classes (LiteLLMModel).
  The assumptions are written down there.

Run:  python -m unittest discover -s tests -v
"""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from caddy_sim import Caddy, Request, Unsupported, clean_path  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="llm-manager-test-")
os.environ["LLM_MANAGER_CONFIG_DIR"] = _TMP
os.environ["HF_CACHE_DIR"] = os.path.join(_TMP, "hf")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

_spec = importlib.util.spec_from_file_location("manager", HERE.parent / "manager.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["manager"] = m
_spec.loader.exec_module(m)


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------

HOST = "llm.example.org"
ALIAS_HOST = "old-llm.example.org"
ADMIN_IP = "10.0.0.5"
CLIENT_IP = "192.0.2.10"

MASTER = "sk-master-0000"
DIRECT_KEY = "sk-dir-1111"
USER_KEY = "sk-user-2222"          # LiteLLM virtual key, models: llm3
AGENT_KEY = "sk-agent-3333"        # LiteLLM virtual key, models: llm3, llm3-agent
ALIAS_KEY = "sk-alias-4444"        # LiteLLM virtual key of the alias hostname, models: emb
DETECT_KEY = "sk-det-5555"
UNKNOWN_KEY = "sk-unknown-9999"

ALIASES = "- name: llm3-agent\n  watermark: false\n  params: {temperature: 0.0}\n"


def bearer(key):
    return {"Authorization": f"Bearer {key}"} if key else {}


def build_scenario():
    M = m.ModelConfig
    models = [
        M(name="llm3", hf_model_id="org/chat", gpu_ids=[0], model_type="chat", status="running",
          open_access=True, litellm_aliases=ALIASES, watermark_mode="managed"),
        M(name="kimi", hf_model_id="org/kimi", gpu_ids=[1], model_type="chat", status="running",
          watermark_mode="strict"),
        M(name="big", hf_model_id="org/big", gpu_ids=[2, 3], model_type="chat", status="running", replicas=2),
        M(name="vl", hf_model_id="org/vl", gpu_ids=[4], model_type="vision", status="running"),
        M(name="emb", hf_model_id="org/emb", gpu_ids=[5], model_type="embedding", status="running",
          open_access=True),
        M(name="rr", hf_model_id="org/rr", gpu_ids=[5], model_type="reranker", status="running"),
        M(name="tts1", hf_model_id="org/tts", gpu_ids=[6], model_type="tts", status="running"),
        M(name="stt1", hf_model_id="org/stt", gpu_ids=[6], model_type="speech_to_text", status="running"),
        M(name="rt1", hf_model_id="org/rt", gpu_ids=[6], model_type="realtime_stt", status="running"),
        M(name="img1", hf_model_id="org/img", gpu_ids=[7], model_type="image_generation", status="running"),
        M(name="idle", hf_model_id="org/idle", gpu_ids=[7], model_type="chat", status="stopped",
          open_access=True),
        M(name="idle-tts", hf_model_id="org/idle-tts", gpu_ids=[7], model_type="tts", status="stopped"),
    ]
    config = m.AppConfig()
    config.models = models
    config.litellm_api_key = MASTER
    config.https_hostname = HOST
    m.create_watermark_profile(config)
    return models, config


def build_caddyfile(models, **overrides):
    args = dict(
        hostname=HOST, email="ops@example.org", admin_ips=[ADMIN_IP], acme_ca="", models=models,
        api_key=MASTER, direct_route_keys=[{"name": "app", "key": DIRECT_KEY}],
        monitoring_enabled=True,
        alias_hostnames=[{"hostname": ALIAS_HOST, "model": "emb", "virtual_key": ALIAS_KEY, "rpm_limit": 60}],
        watermark={"keys": [DETECT_KEY]},
    )
    args.update(overrides)
    return m.generate_caddyfile(**args)


# ---------------------------------------------------------------------------
# LiteLLM, reduced to what matters for routing
# ---------------------------------------------------------------------------

class LiteLLMModel:
    """Key check and route classes of the LiteLLM proxy.

    Assumptions (LiteLLM v1.113, proxy with a database):
    - The master key is proxy admin and may call every route.
    - A virtual key may call inference routes for the models it lists.
    - Any other key is rejected with 401.
    - /health/liveliness and /health/readiness answer without a key.
    - Provider pass-through routes are catch-alls such as /vllm/{path}.
      They bypass the policy callback, so the tests treat reaching one from
      outside as a failure.
    - Every other route is a management route and needs the master key.
    """

    INFERENCE = {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages",
                 "/v1/embeddings", "/v1/rerank", "/v2/rerank"}
    PUBLIC = {"/health/liveliness", "/health/readiness"}
    PASS_THROUGH = ("/vllm/", "/openai/", "/anthropic/", "/gemini/", "/cohere/", "/mistral/",
                    "/bedrock/", "/vertex_ai/", "/azure/", "/assemblyai/", "/langfuse/")

    def __init__(self, config_yaml, master_key, virtual_keys):
        self.config = yaml.safe_load(config_yaml)
        self.master = master_key
        self.virtual_keys = virtual_keys
        self.deployments = {}
        for entry in self.config["model_list"]:
            self.deployments.setdefault(entry["model_name"], []).append(entry["litellm_params"]["api_base"])

    def route_class(self, path):
        if path in self.INFERENCE:
            return "inference"
        if path == "/v1/models":
            return "models"
        if path in self.PUBLIC:
            return "public"
        if path.startswith(self.PASS_THROUGH):
            return "pass_through"
        return "management"

    def handle(self, path, headers, model=None):
        """Returns a dict: status, route class, role and the vLLM targets reached."""
        route = self.route_class(path)
        out = {"status": 200, "route": route, "role": None, "targets": []}
        if route == "public":
            return out
        auth = {k.lower(): v for k, v in headers.items()}.get("authorization", "")
        key = auth[7:] if auth.startswith("Bearer ") else ""
        if key == self.master:
            out["role"] = "admin"
        elif key in self.virtual_keys:
            out["role"] = "user"
        else:
            out["status"] = 401
            return out
        if route in ("management", "pass_through"):
            if out["role"] != "admin":
                out["status"] = 403
            return out
        if route == "models":
            return out
        if model not in self.deployments:
            out["status"] = 400
            return out
        if out["role"] == "user" and model not in self.virtual_keys[key]:
            out["status"] = 403
            return out
        out["targets"] = self.deployments[model]
        return out


class Stack:
    """Caddy in front of LiteLLM in front of the containers."""

    def __init__(self, models, config, **caddy_overrides):
        self.models = models
        self.caddy_text = build_caddyfile(models, **caddy_overrides)
        self.caddy = Caddy(self.caddy_text)
        self.litellm_text = m.generate_litellm_config(models, MASTER, 600, config)
        self.litellm = LiteLLMModel(self.litellm_text, MASTER, {
            USER_KEY: ["llm3"], AGENT_KEY: ["llm3", "llm3-agent"], ALIAS_KEY: ["emb"]})

    def send(self, path, key=None, host=HOST, ip=CLIENT_IP, model=None, headers=None):
        """Returns (caddy_result, litellm_result_or_None)."""
        all_headers = dict(bearer(key))
        all_headers.update(headers or {})
        result = self.caddy.send(Request(host=host, path=path, headers=all_headers, remote_ip=ip))
        if result.proxied and result.upstream == "litellm-proxy:4000":
            return result, self.litellm.handle(result.path, result.headers, model)
        return result, None

    def reaches(self, path, key=None, **kw):
        """The vLLM targets a request ends up at (empty list: none)."""
        result, llm = self.send(path, key, **kw)
        if not result.proxied:
            return []
        if llm is None:
            return [result.upstream]
        return llm["targets"] if llm["status"] == 200 else []


MODELS, CONFIG = build_scenario()
STACK = Stack(MODELS, CONFIG)

# Paths that try to get past a path check.
TRICKY_PATHS = [
    "/key/generate", "/key/info", "/user/new", "/spend/logs", "/config/yaml", "/model/new",
    "/ui", "/ui/", "/sso/key/generate", "/metrics", "/health", "/health/services",
    "/vllm/v1/chat/completions", "/openai/v1/models", "/anthropic/v1/messages",
    "/v1/../key/generate", "/v1/%2e%2e/key/generate", "/v1/%2E%2E/key/generate",
    "/v1/chat/completions/../../key/generate", "/v1/chat/completions/%2e%2e/%2e%2e/key/generate",
    "/key/generate/../../v1/chat/completions", "/key/generate/%2e%2e/%2e%2e/v1/chat/completions",
    "/vllm/x/../../v1/chat/completions", "/vllm/x/%2e%2e/%2e%2e/v1/chat/completions",
    "/vllm/x/%2e%2e/%2e%2e/v1/models", "/vllm/metrics/%2e%2e/%2e%2e/v1/models",
    "/openai/x/..%2f..%2fv1/chat/completions", "/vllm/x/.%2e/.%2e/v1/chat/completions",
    "//v1/chat/completions", "/v1//chat/completions", "/v1/chat/completions/", "/V1/CHAT/COMPLETIONS",
    "/v1/./chat/completions", "/v1/chat/completions/.", "/v1/chat/completions/..",
    "/v1/omni/sleep", "/v1/omni/wakeup", "/V1/OMNI/sleep", "/v1/audio/../omni/sleep",
    "/v1/audio/%2e%2e/omni/sleep", "/v1/x/..%2fomni/sleep", "/v1//omni/sleep", "/v1/omni%2fsleep",
    "/v1/../metrics", "/v1/%2e%2e/metrics", "/metrics/../v1/audio/speech",
    "/metrics/%2e%2e/v1/audio/speech", "/v1/..", "/v1/%2e%2e", "/..", "/%2e%2e/%2e%2e/etc/passwd",
]
PREFIXES = ["", "/open/llm3", "/open/emb", "/open/idle", "/open/kimi", "/models/tts1", "/models/stt1",
            "/models/img1", "/models/llm3", "/models/idle-tts", "/watermark", "/grafana"]
ALL_KEYS = [None, MASTER, DIRECT_KEY, USER_KEY, ALIAS_KEY, DETECT_KEY, UNKNOWN_KEY]


def has_dot_segment(path):
    return any(part in (".", "..") for part in path.split("/"))


# ---------------------------------------------------------------------------
# 1. The generated files themselves
# ---------------------------------------------------------------------------

class GeneratedFiles(unittest.TestCase):

    def test_caddyfile_uses_only_modelled_constructs(self):
        for prefix in PREFIXES:
            for path in TRICKY_PATHS:
                for host in (HOST, ALIAS_HOST):
                    try:
                        STACK.caddy.send(Request(host, prefix + path, bearer(MASTER), ADMIN_IP))
                    except Unsupported as exc:
                        self.fail(f"Caddyfile leaves the tested subset: {exc}")

    def test_sites(self):
        self.assertEqual(sorted(site.hosts[0] for site in STACK.caddy.sites), sorted([HOST, ALIAS_HOST]))

    def test_path_handles_do_not_overlap(self):
        # With disjoint prefixes the order of the handle blocks cannot matter.
        for host in (HOST, ALIAS_HOST):
            prefixes = [p.rstrip("*") for p in STACK.caddy.path_handles(host)]
            for a in prefixes:
                for b in prefixes:
                    if a is not b:
                        self.assertFalse(b.startswith(a), f"{host}: {a!r} is a prefix of {b!r}")

    def test_upstreams_are_known_containers(self):
        known = {"litellm-proxy:4000", "grafana:3000", "watermark-detector:9000"}
        for model in MODELS:
            if model.status == "running":
                known.add(f"{m.vllm_container_name(model.name)}:8000")
        seen = set()
        for prefix in PREFIXES:
            for path in TRICKY_PATHS + ["/v1/chat/completions", "/v1/audio/speech", "/detect", "/info", "/d/x"]:
                for key in (MASTER, None):
                    for ip in (ADMIN_IP, CLIENT_IP):
                        result = STACK.caddy.send(Request(HOST, prefix + path, bearer(key), ip))
                        if result.proxied:
                            seen.add(result.upstream)
        self.assertLessEqual(seen, known)
        self.assertIn("vllm-tts1:8000", seen)

    def test_master_key_only_where_it_is_needed(self):
        lines = [line.strip() for line in STACK.caddy_text.splitlines() if MASTER in line]
        for line in lines:
            self.assertTrue(
                line.startswith(("@auth_", "@wm_auth", 'header_up Authorization "Bearer ')), line)
        injected = [line for line in lines if line.startswith("header_up")]
        self.assertEqual(len(injected), 2)   # the two open-access routes: llm3 and emb

    def test_litellm_config_holds_no_key(self):
        for secret in (MASTER, DIRECT_KEY, USER_KEY, ALIAS_KEY, DETECT_KEY):
            self.assertNotIn(secret, STACK.litellm_text)
        self.assertEqual(STACK.litellm.config["general_settings"]["master_key"],
                         "os.environ/LITELLM_MASTER_KEY")

    def test_other_keys_stay_in_their_block(self):
        text = STACK.caddy_text
        alias_block = text[text.index(f"\n{ALIAS_HOST} {{"):]
        self.assertNotIn(ALIAS_KEY, text[:text.index(f"\n{ALIAS_HOST} {{")])
        for secret in (MASTER, DIRECT_KEY, DETECT_KEY):
            self.assertNotIn(secret, alias_block)
        for line in text.splitlines():
            if DETECT_KEY in line:
                self.assertTrue(line.strip().startswith("@wm_auth"), line)
            if DIRECT_KEY in line:
                self.assertTrue(line.strip().startswith("@auth_"), line)


# ---------------------------------------------------------------------------
# 2. Which key opens which route
# ---------------------------------------------------------------------------

class KeyScopes(unittest.TestCase):
    """One table: route x key -> does the request reach a model?"""

    #  route (path, model)                     master direct user  alias detect unknown none
    TABLE = [
        (("/v1/chat/completions", "llm3"),      True,  False, True,  False, False, False, False),
        (("/v1/chat/completions", "kimi"),      True,  False, False, False, False, False, False),
        (("/v1/chat/completions", "llm3-agent"), True, False, False, False, False, False, False),
        (("/v1/embeddings", "emb"),             True,  False, False, True,  False, False, False),
        (("/v1/rerank", "rr"),                  True,  False, False, False, False, False, False),
        (("/v2/rerank", "rr"),                  True,  False, False, False, False, False, False),
        (("/models/tts1/v1/audio/speech", None), True, True,  False, False, False, False, False),
        (("/models/stt1/v1/audio/transcriptions", None), True, True, False, False, False, False, False),
        (("/models/rt1/v1/realtime", None),     True,  True,  False, False, False, False, False),
        (("/models/img1/v1/images/generations", None), True, True, False, False, False, False, False),
        (("/watermark/detect", None),           True,  False, False, False, True,  False, False),
        # open access: any bearer token, by design
        (("/open/llm3/v1/chat/completions", "llm3"), True, True, True, True, True, True, False),
        (("/open/emb/v1/embeddings", "emb"),    True,  True,  True,  True,  True,  True,  False),
    ]
    KEYS = [MASTER, DIRECT_KEY, USER_KEY, ALIAS_KEY, DETECT_KEY, UNKNOWN_KEY, None]

    def test_table(self):
        for (path, model), *expected in self.TABLE:
            for key, want in zip(self.KEYS, expected):
                got = bool(STACK.reaches(path, key, model=model))
                self.assertEqual(got, want, f"{path} model={model} key={key}")

    def test_agent_key_reaches_exempt_alias(self):
        self.assertTrue(STACK.reaches("/v1/chat/completions", AGENT_KEY, model="llm3-agent"))

    def test_statuses_without_valid_key(self):
        for path in ("/models/tts1/v1/audio/speech", "/watermark/detect", "/open/llm3/v1/chat/completions"):
            result, _ = STACK.send(path, None)
            self.assertEqual((result.kind, result.status), ("respond", 401), path)
        result, llm = STACK.send("/v1/chat/completions", UNKNOWN_KEY, model="llm3")
        self.assertEqual(llm["status"], 401)

    def test_management_api_only_for_admin_ip_with_master_key(self):
        for path in ("/key/generate", "/user/new", "/spend/logs", "/model/new", "/ui/"):
            for key in ALL_KEYS:
                result, _ = STACK.send(path, key, ip=CLIENT_IP)
                self.assertEqual((result.kind, result.status), ("respond", 403), f"{path} {key}")
            result, llm = STACK.send(path, MASTER, ip=ADMIN_IP)
            self.assertEqual((llm["route"], llm["role"], llm["status"]), ("management", "admin", 200))
            for key in (USER_KEY, DIRECT_KEY, DETECT_KEY, None):
                _, llm = STACK.send(path, key, ip=ADMIN_IP)
                self.assertNotEqual(llm["status"], 200, f"{path} {key}")

    def test_public_endpoints(self):
        # Reachable without a key: LiteLLM liveness/readiness and the detector info page.
        for path in ("/health/liveliness", "/health/readiness"):
            result, llm = STACK.send(path, None)
            self.assertEqual(llm["route"], "public")
        result, _ = STACK.send("/watermark/info", None)
        self.assertEqual((result.upstream, result.path), ("watermark-detector:9000", "/info"))
        _, llm = STACK.send("/health/services", None)
        self.assertEqual(llm["status"], 401)

    def test_grafana_only_for_admin_ips(self):
        self.assertEqual(STACK.send("/grafana/d/x", MASTER, ip=CLIENT_IP)[0].status, 403)
        self.assertEqual(STACK.send("/grafana/d/x", None, ip=ADMIN_IP)[0].upstream, "grafana:3000")


# ---------------------------------------------------------------------------
# 3. Open access
# ---------------------------------------------------------------------------

class OpenAccess(unittest.TestCase):

    def test_allowlist(self):
        allowed = m.OPEN_ACCESS_PATHS.split()
        for path in allowed:
            result, _ = STACK.send("/open/llm3" + path, "anything")
            self.assertEqual((result.upstream, result.path), ("litellm-proxy:4000", path))
        for path in ("/key/generate", "/v1/key/generate", "/v1/audio/speech", "/v1/files", "/metrics", "/"):
            result, _ = STACK.send("/open/llm3" + path, "anything")
            self.assertEqual((result.kind, result.status), ("respond", 404), path)

    def test_master_key_is_injected_and_client_key_dropped(self):
        result, llm = STACK.send("/open/llm3/v1/chat/completions", UNKNOWN_KEY, model="llm3")
        self.assertEqual(result.header("Authorization"), f"Bearer {MASTER}")
        self.assertEqual(llm["role"], "admin")

    def test_route_header_cannot_be_spoofed(self):
        spoof = {"X-LLM-Manager-Route": "open:kimi"}
        result, _ = STACK.send("/open/llm3/v1/chat/completions", "x", headers=spoof)
        self.assertEqual(result.header("X-LLM-Manager-Route"), "open:llm3")
        for host, path in ((HOST, "/v1/chat/completions"), (HOST, "/v2/rerank"),
                           (ALIAS_HOST, "/v1/embeddings"), (ALIAS_HOST, "/v2/rerank")):
            result, _ = STACK.send(path, USER_KEY, host=host, headers=spoof)
            self.assertIsNone(result.header("X-LLM-Manager-Route"), f"{host}{path}")

    def test_only_running_models_with_the_flag(self):
        for name, want in (("llm3", True), ("emb", True), ("idle", False), ("kimi", False), ("tts1", False)):
            result, _ = STACK.send(f"/open/{name}/v1/chat/completions", "x", model=name)
            self.assertEqual(result.proxied, want, name)

    def test_switching_all_flags_off_closes_every_route(self):
        models, config = build_scenario()
        for model in models:
            model.open_access = False
        stack = Stack(models, config)
        self.assertNotIn("/open/", stack.caddy_text)
        self.assertNotIn(f'header_up Authorization "Bearer {MASTER}"', stack.caddy_text)

    def test_every_open_path_also_exists_on_the_keyed_route(self):
        for path in m.OPEN_ACCESS_PATHS.split():
            result, _ = STACK.send(path, USER_KEY)
            self.assertEqual(result.upstream, "litellm-proxy:4000", path)


# ---------------------------------------------------------------------------
# 4. Direct routes
# ---------------------------------------------------------------------------

class DirectRoutes(unittest.TestCase):

    def test_only_the_inference_api(self):
        ok = ["/v1/audio/speech", "/v1/audio/speech/stream", "/v1/audio/voices", "/v1/models"]
        for path in ok:
            result, _ = STACK.send("/models/tts1" + path, DIRECT_KEY)
            self.assertEqual((result.upstream, result.path), ("vllm-tts1:8000", path))
        blocked = ["/metrics", "/health", "/ping", "/version", "/tokenize", "/load", "/docs", "/openapi.json",
                   "/v1/omni/sleep", "/v1/omni/wakeup", "/V1/OMNI/SLEEP", "/v1/audio/../omni/sleep",
                   "/v1/audio/%2e%2e/omni/sleep", "/v1//omni/sleep", "/v1/x/..%2fomni/sleep",
                   "/v1/../metrics", "/v1/%2e%2e/metrics", "/", ""]
        for path in blocked:
            for key in (MASTER, DIRECT_KEY):
                result, _ = STACK.send("/models/tts1" + path, key)
                self.assertFalse(result.proxied, f"{path} reached {result.upstream}{result.path}")

    def test_no_direct_route_for_gateway_models_or_stopped_models(self):
        for name in ("llm3", "emb", "rr", "vl", "big", "idle-tts"):
            result, _ = STACK.send(f"/models/{name}/v1/chat/completions", MASTER)
            self.assertFalse(result.proxied, name)

    def test_no_direct_route_with_replicas(self):
        models, config = build_scenario()
        next(x for x in models if x.name == "tts1").replicas = 2
        self.assertFalse(Stack(models, config).send("/models/tts1/v1/audio/speech", MASTER)[0].proxied)

    def test_single_key_variant(self):
        stack = Stack(MODELS, CONFIG, direct_route_keys=[])
        self.assertTrue(stack.send("/models/tts1/v1/audio/speech", MASTER)[0].proxied)
        for key in (DIRECT_KEY, USER_KEY, None, MASTER + "x", "*"):
            self.assertEqual(stack.send("/models/tts1/v1/audio/speech", key)[0].status, 401, key)

    def test_key_must_match_exactly(self):
        for value in (f"bearer {MASTER}", f"Bearer  {MASTER}", f"Bearer {MASTER} ", MASTER,
                      f"Basic {MASTER}", f"Bearer {MASTER[:-1]}", f"Bearer {MASTER}0"):
            result = STACK.caddy.send(Request(HOST, "/models/tts1/v1/audio/speech", {"Authorization": value}))
            self.assertEqual(result.status, 401, value)


# ---------------------------------------------------------------------------
# 5. Unusual paths, on every route and with every key
# ---------------------------------------------------------------------------

class PathHandling(unittest.TestCase):

    def test_nothing_unexpected_is_forwarded(self):
        """From a client IP, an upstream only ever sees the paths meant for it."""
        open_paths = set(m.OPEN_ACCESS_PATHS.split())
        for host in (HOST, ALIAS_HOST):
            for prefix in PREFIXES:
                for path in TRICKY_PATHS:
                    for key in ALL_KEYS:
                        result = STACK.caddy.send(Request(host, prefix + path, bearer(key), CLIENT_IP))
                        if not result.proxied:
                            continue
                        where = f"{host}{prefix}{path} key={key} -> {result.upstream}{result.raw_path}"
                        self.assertFalse(has_dot_segment(result.path), where)
                        self.assertNotIn("//", result.path, where)
                        if result.upstream == "litellm-proxy:4000":
                            if prefix.startswith("/open/"):
                                # Caddy compares paths without regard to case
                                self.assertIn(result.path.lower(), open_paths, where)
                            else:
                                self.assertTrue(
                                    result.path.lower().startswith(("/v1/", "/health/")) or result.path == "/v2/rerank",
                                    where)
                            self.assertNotEqual(STACK.litellm.route_class(result.path), "pass_through", where)
                        elif result.upstream.startswith("vllm-"):
                            cleaned = clean_path(result.path.lower())
                            self.assertTrue(cleaned.startswith("/v1/"), where)
                            self.assertFalse(cleaned.startswith("/v1/omni/"), where)
                        elif result.upstream == "watermark-detector:9000":
                            self.assertIn(result.path, ("/watermark/detect", "/info"), where)
                        else:
                            self.fail(where)

    def test_no_unusual_path_gives_a_client_more_than_the_plain_path(self):
        """A model is reached through a tricky path only if the key reaches it anyway."""
        for prefix in PREFIXES:
            for path in TRICKY_PATHS:
                for key in ALL_KEYS:
                    for model in ("llm3", "kimi", "emb"):
                        result, llm = STACK.send(prefix + path, key, model=model)
                        if llm is None or llm["status"] != 200 or not llm["targets"]:
                            continue
                        if prefix.startswith("/open/"):
                            continue    # open access: covered by the allowlist test
                        plain = STACK.reaches("/v1/chat/completions", key, model=model) or \
                            STACK.reaches("/v1/embeddings", key, model=model)
                        self.assertTrue(plain, f"{prefix}{path} key={key} model={model}")

    def test_non_canonical_paths_are_rejected_before_routing(self):
        for path in ("/vllm/x/%2e%2e/%2e%2e/v1/models", "/v1/../v1/models", "/v1/./models", "/v1/models/..",
                     "//v1/models", "/v1//models", "//v1/key/generate"):
            result, _ = STACK.send(path, USER_KEY)
            self.assertEqual((result.kind, result.status), ("respond", 403), path)
            result, _ = STACK.send(path, ALIAS_KEY, host=ALIAS_HOST)
            self.assertEqual((result.kind, result.status), ("respond", 404), path)

    def test_unknown_host_has_no_site(self):
        self.assertIsNone(STACK.caddy.site("other.example.org"))


# ---------------------------------------------------------------------------
# 6. Alias hostnames
# ---------------------------------------------------------------------------

class AliasHostnames(unittest.TestCase):

    def test_keyless_access_to_exactly_one_model(self):
        self.assertEqual(STACK.reaches("/v1/embeddings", None, host=ALIAS_HOST, model="emb"),
                         ["http://vllm-emb:8000/v1"])
        for model in ("llm3", "kimi", "rr", "llm3-agent"):
            self.assertEqual(STACK.reaches("/v1/chat/completions", None, host=ALIAS_HOST, model=model), [], model)

    def test_client_key_is_replaced(self):
        result, llm = STACK.send("/v1/embeddings", MASTER, host=ALIAS_HOST, model="emb")
        self.assertEqual(result.header("Authorization"), f"Bearer {ALIAS_KEY}")
        self.assertEqual(llm["role"], "user")

    def test_nothing_but_the_inference_api(self):
        for path in ("/key/generate", "/ui/", "/health/readiness", "/models/tts1/v1/audio/speech",
                     "/open/llm3/v1/chat/completions", "/watermark/detect", "/grafana/", "/"):
            result, _ = STACK.send(path, MASTER, host=ALIAS_HOST, ip=ADMIN_IP)
            self.assertEqual((result.kind, result.status), ("respond", 404), path)

    def test_unsafe_hostnames_never_reach_the_caddyfile(self):
        bad = ["evil.example.org {\n    respond \"x\" 200\n}\n#", "a b.example.org", "*.example.org",
               "exa_mple.org", "localhost", "", HOST, "x.example.org/path", "x.example.org:8443"]
        aliases = [{"hostname": h, "model": "emb", "virtual_key": "sk-bad"} for h in bad]
        stack = Stack(MODELS, CONFIG, alias_hostnames=aliases)
        self.assertEqual([site.hosts[0] for site in stack.caddy.sites], [HOST])
        self.assertNotIn("sk-bad", stack.caddy_text)
        for name in ("a.example.org", "old-llm.example.org", "x1.y2.example.org"):
            self.assertTrue(m.is_valid_hostname(name))

    def test_alias_without_key_is_skipped(self):
        stack = Stack(MODELS, CONFIG, alias_hostnames=[{"hostname": ALIAS_HOST, "model": "emb", "virtual_key": ""}])
        self.assertIsNone(stack.caddy.site(ALIAS_HOST))


# ---------------------------------------------------------------------------
# 7. Detection endpoint
# ---------------------------------------------------------------------------

class Detection(unittest.TestCase):

    def test_internal_header_is_removed(self):
        result, _ = STACK.send("/watermark/detect", DETECT_KEY, headers={"X-WM-Debug-Secret": "guess"})
        self.assertEqual(result.upstream, "watermark-detector:9000")
        self.assertIsNone(result.header("X-WM-Debug-Secret"))

    def test_exact_paths_only(self):
        for path in ("/watermark/detect/", "/watermark/detect/x", "/watermark/", "/watermark/config",
                     "/watermark/info/x"):
            result, _ = STACK.send(path, DETECT_KEY)
            self.assertEqual((result.kind, result.status), ("respond", 403), path)

    def test_not_published_means_no_route(self):
        stack = Stack(MODELS, CONFIG, watermark=None)
        self.assertNotIn("watermark-detector", stack.caddy_text)
        for path in ("/watermark/detect", "/watermark/info"):
            self.assertEqual(stack.send(path, MASTER)[0].status, 403)

    def test_settings_follow_the_switch(self):
        config = m.AppConfig()
        config.detection_keys = [{"name": "x", "key": DETECT_KEY}]
        self.assertIsNone(m.caddy_watermark_settings(config))
        config.watermark_detection_public = True
        self.assertEqual(m.caddy_watermark_settings(config), {"keys": [DETECT_KEY]})


# ---------------------------------------------------------------------------
# 8. Caddy, LiteLLM and the containers agree
# ---------------------------------------------------------------------------

class Consistency(unittest.TestCase):

    def gateway(self, model):
        return m.MODEL_TYPE_DEFAULTS[model.model_type].get("litellm_routing", True)

    def test_every_running_model_has_exactly_one_way_in(self):
        for model in MODELS:
            in_litellm = model.name in STACK.litellm.deployments
            direct = STACK.send(f"/models/{model.name}/v1/models", MASTER)[0].proxied
            if model.status != "running":
                self.assertFalse(in_litellm or direct, model.name)
            elif self.gateway(model):
                self.assertTrue(in_litellm and not direct, model.name)
            else:
                self.assertTrue(direct and not in_litellm, model.name)

    def test_litellm_targets_are_the_containers_the_manager_starts(self):
        for model in MODELS:
            if model.status != "running" or not self.gateway(model):
                continue
            replicas = getattr(model, "replicas", 1)
            names = [model.name] if replicas <= 1 else [f"{model.name}-{i}" for i in range(replicas)]
            want = sorted(f"http://{m.vllm_container_name(n)}:8000/v1" for n in names)
            self.assertEqual(sorted(STACK.litellm.deployments[model.name]), want, model.name)

    def test_direct_route_targets_are_the_containers_the_manager_starts(self):
        for model in MODELS:
            if model.status == "running" and not self.gateway(model):
                result, _ = STACK.send(f"/models/{model.name}/v1/models", MASTER)
                self.assertEqual(result.upstream, f"{m.vllm_container_name(model.name)}:8000", model.name)

    def test_aliases_point_to_the_container_of_their_model(self):
        self.assertEqual(STACK.litellm.deployments["llm3-agent"], STACK.litellm.deployments["llm3"])

    def test_litellm_modes(self):
        modes = {e["model_name"]: (e.get("model_info") or {}).get("mode") for e in STACK.litellm.config["model_list"]}
        self.assertEqual(modes["rr"], "rerank")
        self.assertEqual(modes["emb"], "embedding")
        self.assertIsNone(modes["llm3"])

    def test_names_agree_for_unusual_model_names(self):
        for name in ("a--b", "x-", "-x", "a_b", "UPPER", "a.b", "a b", "x" * 80):
            for model_type in ("chat", "tts"):
                model = m.ModelConfig(name=name, hf_model_id="o/x", gpu_ids=[0], model_type=model_type,
                                      status="running")
                container = m.vllm_container_name(name)
                self.assertRegex(container, r"^vllm-[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?$")
                self.assertLessEqual(len(container), 68)
                if model_type == "chat":
                    config = yaml.safe_load(m.generate_litellm_config([model], MASTER, 600, m.AppConfig()))
                    self.assertEqual(config["model_list"][0]["litellm_params"]["api_base"],
                                     f"http://{container}:8000/v1")
                else:
                    self.assertIn(f"reverse_proxy @auth_", build_caddyfile([model]))
                    self.assertIn(f" {container}:8000 {{", build_caddyfile([model]))

    def test_manager_and_docs_name_the_same_open_paths(self):
        doc = (HERE.parent / "docs" / "design" / "open-access.md").read_text(encoding="utf-8")
        for path in m.OPEN_ACCESS_PATHS.split():
            self.assertIn(f"`{path}`", doc, path)


# ---------------------------------------------------------------------------
# 9. Marking policy on the way through LiteLLM
# ---------------------------------------------------------------------------

def load_policy_callback(models, config):
    """Runs the real callback program with minimal stand-ins for its imports."""
    if "litellm.integrations.custom_logger" not in sys.modules:
        litellm = types.ModuleType("litellm")
        integrations = types.ModuleType("litellm.integrations")
        custom_logger = types.ModuleType("litellm.integrations.custom_logger")
        custom_logger.CustomLogger = type("CustomLogger", (), {"__init__": lambda self: None})
        sys.modules.update({"litellm": litellm, "litellm.integrations": integrations,
                            "litellm.integrations.custom_logger": custom_logger})
    if "fastapi" not in sys.modules:
        try:
            import fastapi  # noqa: F401
        except ImportError:
            fastapi = types.ModuleType("fastapi")

            class HTTPException(Exception):
                def __init__(self, status_code=500, detail=""):
                    self.status_code, self.detail = status_code, detail
            fastapi.HTTPException = HTTPException
            sys.modules["fastapi"] = fastapi
    m.write_watermark_runtime_files(models, config)
    os.environ["WM_POLICY_FILE"] = str(m.WATERMARK_DIR / "litellm" / "policy.json")
    module = types.ModuleType("watermark_policy")
    exec(compile(m.WATERMARK_LITELLM_CALLBACK, "watermark_policy", "exec"), module.__dict__)
    return module.proxy_handler_instance


class Key:
    def __init__(self, models=(), role=None):
        self.models, self.user_role = list(models), role


class MarkingOnTheWay(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.handler = load_policy_callback(MODELS, CONFIG)

    def call(self, caddy_result, model, key, **body):
        from fastapi import HTTPException
        data = {"model": model, "metadata": {}, "proxy_server_request": {"headers": dict(caddy_result.headers)}}
        data.update(body)
        try:
            return asyncio.run(self.handler.async_pre_call_hook(key, None, data, "completion"))
        except HTTPException as exc:
            return exc.status_code

    def test_config_wires_the_callback(self):
        self.assertEqual(STACK.litellm.config["litellm_settings"]["callbacks"],
                         ["watermark_policy.proxy_handler_instance"])

    def test_open_route_is_bound_to_its_model(self):
        result, _ = STACK.send("/open/llm3/v1/chat/completions", "x", model="kimi")
        admin = Key(role="proxy_admin")
        self.assertEqual(self.call(result, "kimi", admin), 403)
        self.assertEqual(self.call(result, "llm3-agent", admin), 403)
        self.assertIsInstance(self.call(result, "llm3", admin), dict)

    def test_keyed_route_is_not_bound(self):
        result, _ = STACK.send("/v1/chat/completions", USER_KEY, model="llm3",
                               headers={"X-LLM-Manager-Route": "open:kimi"})
        self.assertIsInstance(self.call(result, "llm3", Key(models=["llm3"])), dict)

    def test_opt_out_is_removed_on_every_route(self):
        for path, key in (("/v1/chat/completions", USER_KEY), ("/open/llm3/v1/chat/completions", "x")):
            result, _ = STACK.send(path, key, model="llm3")
            data = self.call(result, "llm3", Key(role="proxy_admin"), watermarking=False,
                             extra_body={"watermarking": False})
            self.assertNotIn("watermarking", data)
            self.assertNotIn("watermarking", data.get("extra_body", {}))

    def test_exempt_alias_needs_a_key_that_lists_it(self):
        result, _ = STACK.send("/v1/chat/completions", USER_KEY, model="llm3-agent")
        self.assertEqual(self.call(result, "llm3-agent", Key(models=["llm3"])), 403)
        self.assertIsInstance(self.call(result, "llm3-agent", Key(models=["llm3", "llm3-agent"])), dict)

    def test_exempt_alias_is_configured_in_litellm(self):
        entry = next(e for e in STACK.litellm.config["model_list"] if e["model_name"] == "llm3-agent")
        self.assertIs(entry["litellm_params"]["extra_body"]["watermarking"], False)
        entry = next(e for e in STACK.litellm.config["model_list"] if e["model_name"] == "llm3")
        self.assertNotIn("extra_body", entry["litellm_params"])

    def test_unmarked_setup_has_no_callback(self):
        models, config = build_scenario()
        for model in models:
            model.watermark_mode = "off"
        text = m.generate_litellm_config(models, MASTER, 600, config)
        self.assertNotIn("watermark_policy", text)


# ---------------------------------------------------------------------------
# 10. What the containers are started with
# ---------------------------------------------------------------------------

class FakeContainers:
    def __init__(self, not_found):
        self.runs, self._not_found = [], not_found

    def get(self, name):
        raise self._not_found(name)

    def list(self, *args, **kwargs):
        return []

    def run(self, image, *args, **kwargs):
        kwargs["image"] = image
        self.runs.append(kwargs)
        container = mock.MagicMock()
        container.status = "running"
        container.name = kwargs.get("name", "")
        return container


def fake_docker_manager(config):
    import docker
    manager = m.DockerManager.__new__(m.DockerManager)
    manager.client = mock.MagicMock()
    manager.client.containers = FakeContainers(docker.errors.NotFound)
    manager._config = config
    manager._omni_deploy_dir_cache = {}
    return manager


def host_bindings(run):
    """[(container port, host address)] of everything a container publishes."""
    out = []
    for port, binding in (run.get("ports") or {}).items():
        if isinstance(binding, tuple):
            out.append((port, binding[0]))
        else:
            out.append((port, "0.0.0.0"))
    return out


class ContainerStart(unittest.TestCase):

    def start(self, action):
        models, config = build_scenario()
        manager = fake_docker_manager(config)
        gpus = [types.SimpleNamespace(index=i) for i in range(8)]
        with mock.patch.object(m.time, "sleep", lambda *_: None), \
                mock.patch.object(type(m.gpu_discovery), "gpus", new_callable=mock.PropertyMock,
                                  return_value=gpus):
            action(manager, models, config)
        return manager.client.containers.runs

    def test_vllm_containers_publish_nothing_and_get_no_secret(self):
        def action(manager, models, config):
            for model in models:
                if model.name in ("llm3", "kimi", "tts1", "emb"):
                    manager.start_vllm_container(model)
        # unnamed runs are short-lived helper containers (image inspection)
        runs = [run for run in self.start(action) if run.get("name")]
        self.assertEqual(sorted(run["name"] for run in runs), ["vllm-emb", "vllm-kimi", "vllm-llm3", "vllm-tts1"])
        for run in runs:
            self.assertEqual(host_bindings(run), [], run.get("name"))
            flat = json.dumps([run.get("command"), run.get("environment")], default=str)
            self.assertNotIn(MASTER, flat)
            self.assertNotIn("--api-key", flat)
            self.assertTrue(run["name"].startswith("vllm-"))
            self.assertEqual(run.get("network"), m.DOCKER_NETWORK)

    def test_marked_model_reads_its_key_from_a_file(self):
        def action(manager, models, config):
            manager.start_vllm_container(next(x for x in models if x.name == "kimi"))
        run = self.start(action)[0]
        command = " ".join(map(str, run["command"]))
        self.assertIn("--watermark-config", command)
        self.assertIn("key_file", command)
        models, config = build_scenario()
        for profile in config.watermark_profiles:
            self.assertNotIn(str(profile["key"]), command)

    def test_litellm_gets_the_master_key_through_its_environment(self):
        def action(manager, models, config):
            path = Path(_TMP) / "litellm-config.yaml"
            path.write_text(m.generate_litellm_config(models, MASTER, 600, config), encoding="utf-8")
            m.write_watermark_runtime_files(models, config)
            manager.start_litellm(path, MASTER, http_direct=False, db_password="")
        run = self.start(action)[-1]
        self.assertEqual(run["environment"]["LITELLM_MASTER_KEY"], MASTER)
        self.assertEqual(host_bindings(run), [])
        self.assertNotIn(MASTER, json.dumps(run.get("command"), default=str))

    def test_litellm_http_port_is_local_only(self):
        def action(manager, models, config):
            path = Path(_TMP) / "litellm-config.yaml"
            path.write_text(m.generate_litellm_config(models, MASTER, 600, config), encoding="utf-8")
            manager.start_litellm(path, MASTER, http_direct=True, db_password="")
        run = self.start(action)[-1]
        self.assertEqual(host_bindings(run), [("4000/tcp", "127.0.0.1")])

    def test_only_caddy_listens_publicly(self):
        def action(manager, models, config):
            path = Path(_TMP) / "Caddyfile"
            path.write_text(build_caddyfile(models), encoding="utf-8")
            manager.start_caddy(path)
            manager.start_postgres("pw")
            manager.start_watermark_detector(models)
        runs = self.start(action)
        public = {run["name"]: host_bindings(run) for run in runs}
        for name, bindings in public.items():
            for port, address in bindings:
                if address != "127.0.0.1":
                    self.assertIn("caddy", name, f"{name} publishes {port} on {address}")
        caddy = next(b for n, b in public.items() if "caddy" in n)
        self.assertEqual(sorted(p for p, _ in caddy), ["443/tcp", "80/tcp"])


class FilesAtRest(unittest.TestCase):

    def test_generated_secrets_are_safe_inside_the_caddyfile(self):
        # Keys are placed inside quotes and backticks; their alphabet must not allow leaving them.
        config = m.AppConfig()
        self.assertRegex(config.litellm_api_key, r"^sk-[0-9a-f]+$")
        self.assertRegex(config.watermark_debug_secret, r"^[0-9a-f]+$")

    def test_config_is_private(self):
        manager = m.ConfigManager(Path(_TMP))
        manager.save()
        self.assertEqual(os.stat(Path(_TMP) / "config.json").st_mode & 0o777, 0o600)

    def test_policy_file_has_no_key(self):
        m.write_watermark_runtime_files(MODELS, CONFIG)
        text = (m.WATERMARK_DIR / "litellm" / "policy.json").read_text(encoding="utf-8")
        for profile in CONFIG.watermark_profiles:
            self.assertNotIn(str(profile["key"]), text)
        self.assertNotIn(MASTER, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
