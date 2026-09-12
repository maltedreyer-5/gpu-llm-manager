#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: 2026 Malte Dreyer
# SPDX-License-Identifier: MIT
"""Check that backend display strings are covered by the line translator.

The test cases are DERIVED from the source: every string constant and f-string
inside the backend classes (extracted via AST, f-strings rendered with sample
values) is passed line by line through _i18n_trl(). German lines that come back
unchanged and are not on the ignore list are gaps.

Limits: (1) the class/function scope is maintained inside this tool
(SCOPE_CLASSES/SCOPE_FUNCS) - add new backend classes there. (2) German
detection is a heuristic; German lines without an umlaut or a signal word can
slip through. (3) The gatekeeper is COVERAGE, not the language heuristic: every
line without a dictionary entry is a finding unless it appears on the reviewed
ignore list tools/i18n-neutral-ok.txt (populate or extend it with
--accept-neutral, then review). (4) Runtime rendering is approximated with
sample values (module constants are resolved); the CSV export is deliberately
excluded as a machine-readable format; the wordings are taken verbatim from the
source. A fixed regression list of earlier findings runs alongside.

German remains the source language of the user interface, so the strings under
test are German by design - this is the one place in the repository where that
is intentional.

Usage: python3 tools/check-i18n.py   (from the repository root)
"""
import ast
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = (REPO / "manager.py").read_text(encoding="utf-8")

SCOPE_CLASSES = {"GPUDiscovery", "MIGManager", "DockerManager",
                 "CacheManager", "EnergyMonitor"}
SCOPE_FUNC_PREFIXES = ("_rule_",)
SCOPE_FUNCS = {"validate_replica_layout", "split_gpus_for_replicas",
               "get_replica_names", "build_replica_model",
               "evaluate_version_rules", "parse_litellm_aliases",
               "validate_litellm_aliases", "fetch_model_spec",
               "_fetch_st_header"}
SCOPE_METHOD_MARKERS = {"get_recipe_images_info", "cleanup_unused_images",
                        "build_recipe_image"}

# German detection heuristic. The keyword list is German on purpose: it
# recognises the source language of the user interface.
GERMAN = re.compile(
    r"[äöüÄÖÜß]|(?<![A-Za-z])(nicht|kein|keine|Fehler|erstellt|gestartet|"
    r"gestoppt|verf\u00fcgbar|erreichbar|angegeben|veraltet|gefunden|geladen|"
    r"bereit|stoppen|Datei|Quelle|Wert|Metrik|Dauer|Ziel|Soll|Ist|"
    r"abgebrochen|Verwendung|konfigurieren|korrigieren|Aufteilung|vorhanden|"
    r"verwenden|Wiederholungsversuch|fehlgeschlagen|freigegeben|aktuell|"
    r"gezogen|gebaut|erkannt|erforderlich|wird|werden|und|oder|beim|Bitte|auf|steht|mit|dem|den|Aktiv|frei|Eintrag|unlesbar|kollidiert|Namen|vergeben|mehrfach|definiert|fehlt|leer|erlaubt|markiert|unsicher|gelesen|Daten|lesbar|erwartet|klassifiziert|berücksichtigt)"
    r"(?![A-Za-z])", re.IGNORECASE)


def load_i18n():
    block = SRC[SRC.index("def _i18n_load_dictionary"):SRC.index("class _I18nCallable")]
    ns = {"os": os, "json": json, "re": re, "Path": Path,
          "__file__": str(REPO / "manager.py")}
    exec(block, ns)
    ns["_I18N_EN"] = ns["_i18n_load_dictionary"]()
    ns["_I18N_TEMPLATES"] = ns["_i18n_compile_templates"](ns["_I18N_EN"])
    ident = ns.get("_I18N_IDENTICAL", set())
    ident = set(ident) | {x.strip() for x in ident}
    return (lambda t: ns["_i18n_trl"]("en", t)), ident, ns["_I18N_EN"]


MODULE_CONSTS = {}


def sample_for(fv: ast.FormattedValue) -> str:
    expr = fv.value
    if isinstance(expr, ast.Name) and expr.id in MODULE_CONSTS:
        return MODULE_CONSTS[expr.id]
    spec = ""
    if fv.format_spec is not None:
        spec = "".join(x.value for x in fv.format_spec.values
                       if isinstance(x, ast.Constant))
    if "f" in spec:
        return "12.3"
    if "d" in spec or "," in spec:
        return "2"
    return "x"


def render(js: ast.JoinedStr) -> str:
    out = []
    for v in js.values:
        out.append(str(v.value) if isinstance(v, ast.Constant) else sample_for(v))
    return "".join(out)


def collect_messages():
    tree = ast.parse(SRC)
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) \
                and isinstance(n.value.value, str):
            for tg in n.targets:
                if isinstance(tg, ast.Name):
                    MODULE_CONSTS[tg.id] = n.value.value
    parents = {}
    for n in ast.walk(tree):
        for c in ast.iter_child_nodes(n):
            parents[c] = n
    docstrings = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                docstrings.add(id(n.body[0].value))

    def skip_by_context(node):
        cur = node
        for _ in range(12):
            p = parents.get(cur)
            if p is None:
                return False
            if isinstance(p, ast.Call):
                f = p.func
                name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if name in ("print", "compile", "match", "search", "sub", "run",
                            "check_output", "Popen", "get", "environ"):
                    return True
            if isinstance(p, ast.Compare):
                return True
            if isinstance(p, ast.Subscript) and p.slice is cur:
                return True
            cur = p
        return False

    scopes = []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            if n.name in SCOPE_CLASSES or any(
                    isinstance(m, ast.FunctionDef) and m.name in SCOPE_METHOD_MARKERS
                    for m in n.body):
                scopes.append(n)
        elif isinstance(n, ast.FunctionDef):
            if n.name in SCOPE_FUNCS or n.name.startswith(SCOPE_FUNC_PREFIXES):
                scopes.append(n)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in ("TIMEOUT_MSG", "IMAGE_RECIPES"):
                    scopes.append(n)

    csv_funcs = set()
    for scope in scopes:
        for m in ast.walk(scope):
            if isinstance(m, ast.FunctionDef) and m.name == "export_session_csv":
                csv_funcs.update(id(x) for x in ast.walk(m))
    msgs = []
    for scope in scopes:
        for node in ast.walk(scope):
            if id(node) in csv_funcs:
                continue  # CSV file content: documented limit (machine-readable)
            if isinstance(node, ast.JoinedStr):
                if isinstance(parents.get(node), ast.FormattedValue):
                    continue
                if skip_by_context(node):
                    continue
                msgs.append((node.lineno, render(node)))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings or isinstance(parents.get(node), (ast.JoinedStr, ast.FormattedValue)):
                    continue
                if len(node.value) < 3 or not any(ch.isalpha() for ch in node.value):
                    continue
                if skip_by_context(node):
                    continue
                msgs.append((node.lineno, node.value))
    return msgs


# Regression cases: German by design - these are UI source strings.
REGRESSION = [
    "MIG auf GPU 0 aktiviert (GPU-Reset durchgeführt)",
    "2 MIG-Instanzen auf GPU 0 erstellt: 3g.45gb, 3g.45gb",
    "Replica-Anzahl: Soll 2, läuft 1",
    "Modell 'Qwen/Qwen3-27B' gelöscht (12.3 GB freigegeben)",
    "   Nicht installiert — 'Images ziehen' ausführen",
    "📅 Retention: 90 Tage",
    "2 GPUs reichen nicht für 4 Replicas",
    "❌ Session 'bench_1' läuft bereits",
    "Keine NVIDIA-GPUs erkannt",
]


NEUTRAL_FILE = Path(__file__).resolve().parent / "i18n-neutral-ok.txt"


def main() -> int:
    accept_neutral = "--accept-neutral" in sys.argv
    neutral_ok = set()
    if NEUTRAL_FILE.is_file():
        neutral_ok = {l.rstrip("\n") for l in NEUTRAL_FILE.read_text(encoding="utf-8").splitlines() if l.strip()}
    new_neutral = []
    trl, ident, en = load_i18n()
    if not en:
        print("en.json not found or empty - this check is not meaningful.")
        return 2
    findings, checked = [], 0
    seen = set()
    for lineno, msg in collect_messages():
        for line in msg.split("\n"):
            stripped = line.strip()
            if not stripped or stripped in seen:
                continue
            seen.add(stripped)
            checked += 1
            if trl(line) != line or stripped in ident or stripped in neutral_ok:
                continue
            # Coverage is the gatekeeper; the heuristic only classifies.
            if GERMAN.search(stripped):
                findings.append((lineno, stripped))
            elif accept_neutral:
                new_neutral.append(stripped)
            else:
                findings.append((lineno, stripped))
    reg_fail = [m for m in REGRESSION if trl(m) == m]
    print(f"Derived test cases: {checked} source lines"
          f" | regression cases: {len(REGRESSION)}")
    if new_neutral:
        with NEUTRAL_FILE.open("a", encoding="utf-8") as fh:
            for l in new_neutral:
                fh.write(l + "\n")
        print(f"{len(new_neutral)} language-neutral lines appended to"
              f" {NEUTRAL_FILE.name} - please review them once.")
    if neutral_ok:
        print(f"Ignore list: {len(neutral_ok)} reviewed neutral lines ({NEUTRAL_FILE.name})")
    if findings or reg_fail:
        print(f"FAILED - {len(findings)} German lines without a translation,"
              f" {len(reg_fail)} regression cases:")
        for ln, m in findings:
            print(f"  line {ln}: {m!r}")
        for m in reg_fail:
            print(f"  REGRESSION: {m!r}")
        return 1
    print("PASSED - every derived German backend line is translated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
