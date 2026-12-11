"""A small interpreter for the Caddyfiles that manager.py generates.

It answers one question without a running Caddy: what happens to a request?
Either Caddy answers itself (status code), or it forwards the request to an
upstream with a certain path and certain headers.

The semantics follow the Caddy 2.11 source for the constructs the generator
uses: mutually exclusive ``handle`` blocks and their sort order, literal order
inside ``route``, case-insensitive path matching on the cleaned path, prefix
stripping with canonicalisation in ``handle_path``, and the ``header``,
``header_regexp``, ``remote_ip`` and ``expression`` matchers.

The interpreter is strict: a directive or matcher it does not know raises
``Unsupported``. A change to the generator that leaves the covered subset
therefore fails the tests instead of being silently ignored.

It does not replace ``caddy validate`` on a real host. It checks routing
decisions, not Caddyfile grammar in general.
"""

from __future__ import annotations

import functools
import ipaddress
import posixpath
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import quote, unquote


class Unsupported(Exception):
    """The Caddyfile uses something this interpreter does not model."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@dataclass
class Token:
    text: str
    quoted: bool = False


@dataclass
class Node:
    name: str
    args: List[Token] = field(default_factory=list)
    block: Optional[List["Node"]] = None

    def arg(self, i: int) -> str:
        return self.args[i].text


def _tokenize_line(line: str) -> List[Token]:
    tokens, i, n = [], 0, len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            i += 1
        elif ch == "#":
            break
        elif ch in "\"`":
            j, buf = i + 1, []
            while j < n and line[j] != ch:
                if ch == '"' and line[j] == "\\" and j + 1 < n:
                    j += 1
                buf.append(line[j])
                j += 1
            if j >= n:
                raise Unsupported(f"unterminated quote: {line!r}")
            tokens.append(Token("".join(buf), True))
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(Token(line[i:j]))
            i = j
    return tokens


def parse(text: str) -> List[Node]:
    """Parses a Caddyfile into a tree. Top level: global options and sites."""
    lines = [_tokenize_line(line) for line in text.splitlines()]
    lines = [tokens for tokens in lines if tokens]
    pos = 0

    def block() -> List[Node]:
        nonlocal pos
        nodes = []
        while pos < len(lines):
            tokens = lines[pos]
            pos += 1
            if len(tokens) == 1 and tokens[0].text == "}" and not tokens[0].quoted:
                return nodes
            opens = tokens[-1].text == "{" and not tokens[-1].quoted
            if opens:
                tokens = tokens[:-1]
            if not tokens:
                nodes.append(Node("", [], block()))
                continue
            node = Node(tokens[0].text, tokens[1:])
            if opens:
                node.block = block()
            nodes.append(node)
        return nodes

    tree = block()
    if pos != len(lines):
        raise Unsupported("unbalanced braces")
    return tree


# ---------------------------------------------------------------------------
# Requests and results
# ---------------------------------------------------------------------------

@dataclass
class Request:
    host: str
    path: str                      # raw (escaped) path as sent by the client
    headers: Dict[str, str] = field(default_factory=dict)
    remote_ip: str = "192.0.2.10"
    method: str = "POST"

    def header(self, name: str) -> Optional[str]:
        for key, value in self.headers.items():
            if key.lower() == name.lower():
                return value
        return None


@dataclass
class Result:
    kind: str                      # "respond" or "proxy"
    status: int = 0
    body: str = ""
    upstream: str = ""
    path: str = ""                 # decoded path the upstream sees
    raw_path: str = ""             # escaped path sent to the upstream
    headers: Dict[str, str] = field(default_factory=dict)

    @property
    def proxied(self) -> bool:
        return self.kind == "proxy"

    def header(self, name: str) -> Optional[str]:
        for key, value in self.headers.items():
            if key.lower() == name.lower():
                return value
        return None


# ---------------------------------------------------------------------------
# Path handling (modules/caddyhttp: CleanPath, MatchPath, rewrite)
# ---------------------------------------------------------------------------

def clean_path(path: str, collapse_slashes: bool = True) -> str:
    """Go's path.Clean, with the trailing slash preserved."""
    if path == "":
        return path
    if not collapse_slashes:
        marked = re.sub(r"(?<=/)/", "\xff/", path)
        return clean_path(marked, True).replace("\xff", "")
    if not path.startswith("/"):
        path = "/" + path
    cleaned = posixpath.normpath("/" + path.lstrip("/"))
    if path.endswith("/") and cleaned != "/":
        cleaned += "/"
    return cleaned


def match_path(patterns: List[str], decoded_path: str) -> bool:
    request_path = decoded_path.lower()
    for pattern in patterns:
        pattern = pattern.lower()
        if "%" in pattern or "{" in pattern:
            raise Unsupported(f"path pattern {pattern!r}")
        if pattern == "*":
            return True
        candidate = clean_path(request_path, "//" not in pattern)
        stars = pattern.count("*")
        if stars == 0:
            if candidate == pattern:
                return True
        elif stars == 1 and pattern.endswith("*"):
            if candidate.startswith(pattern[:-1]):
                return True
        elif stars == 1 and pattern.startswith("*"):
            if candidate.endswith(pattern[1:]):
                return True
        elif stars == 2 and pattern.startswith("*") and pattern.endswith("*"):
            if pattern[1:-1] in candidate:
                return True
        else:
            raise Unsupported(f"glob pattern {pattern!r}")
    return False


def _trim_path_prefix(escaped: str, prefix: str) -> str:
    i = j = 0
    while i < len(escaped) and j < len(prefix):
        ch = escaped[i]
        if ch == "%" and len(escaped) >= i + 3:
            ch = unquote(escaped[i:i + 3])
            i += 2
        if ch.lower() != prefix[j].lower():
            return escaped
        i += 1
        j += 1
    return escaped[i:] if j >= len(prefix) else escaped


def strip_prefix(raw_path: str, prefix: str):
    """handle_path: returns (raw, decoded) after stripping and canonicalising."""
    escaped = clean_path(raw_path, "//" not in prefix)
    trimmed = _trim_path_prefix(escaped, prefix)
    if trimmed == escaped:
        return raw_path, unquote(raw_path)
    decoded = unquote(trimmed)
    if not decoded.startswith("/"):
        decoded = "/" + decoded
    decoded = unquote(clean_path(quote(decoded, safe="/"), False))
    if unquote(trimmed) == decoded:
        return (trimmed if trimmed.startswith("/") else "/" + trimmed), decoded
    return quote(decoded, safe="/"), decoded


# ---------------------------------------------------------------------------
# Matchers
# ---------------------------------------------------------------------------

_EXPR_EQ = re.compile(r'\{http\.request\.header\.([A-Za-z0-9-]+)\}\s*==\s*"((?:[^"\\]|\\.)*)"')
_EXPR_PATH = re.compile(r'\{http\.request\.uri\.path\}\.(contains|endsWith|startsWith)\("((?:[^"\\]|\\.)*)"\)')


def _eval_expression(expr: str, req: Request, decoded_path: str) -> bool:
    for term in (part.strip() for part in expr.split("||")):
        m = _EXPR_EQ.fullmatch(term)
        if m:
            if (req.header(m.group(1)) or "") == m.group(2):
                return True
            continue
        m = _EXPR_PATH.fullmatch(term)
        if m:
            op, literal = m.group(1), m.group(2)
            hit = {"contains": literal in decoded_path,
                   "endsWith": decoded_path.endswith(literal),
                   "startsWith": decoded_path.startswith(literal)}[op]
            if hit:
                return True
            continue
        raise Unsupported(f"expression term {term!r}")
    return False


def _eval_matcher(tokens: List[Token], req: Request, decoded_path: str) -> bool:
    kind, args = tokens[0].text, [t.text for t in tokens[1:]]
    if kind == "not":
        return not _eval_matcher(tokens[1:], req, decoded_path)
    if kind == "path":
        return match_path(args, decoded_path)
    if kind == "header":
        if len(args) != 2 or "*" in args[1]:
            raise Unsupported(f"header matcher {args!r}")
        return req.header(args[0]) == args[1]
    if kind == "header_regexp":
        name, pattern = args[-2], args[-1]
        return re.search(pattern, req.header(name) or "") is not None
    if kind == "remote_ip":
        address = ipaddress.ip_address(req.remote_ip)
        return any(address in ipaddress.ip_network(net, strict=False) for net in args)
    if kind == "expression":
        return _eval_expression(" ".join(args), req, decoded_path)
    raise Unsupported(f"matcher {kind!r}")


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

# Relative position of the directives in Caddy's default order.
_ORDER = ["rewrite", "handle", "route", "respond", "reverse_proxy"]
_PASSIVE = {"header", "log", "tls", "request_body", "encode"}


class Site:
    def __init__(self, node: Node):
        self.hosts = [node.name] + [a.text for a in node.args]
        self.block = node.block or []

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _matcher_defs(nodes: List[Node], inherited: dict) -> dict:
        defs = dict(inherited)
        for node in nodes:
            if node.name.startswith("@"):
                if node.block is not None or not node.args:
                    raise Unsupported(f"matcher definition {node.name}")
                defs[node.name] = node.args
        return defs

    @staticmethod
    def _split_matcher(node: Node):
        """Returns (matcher_token_or_None, remaining args)."""
        if node.args and not node.args[0].quoted:
            first = node.args[0].text
            if first == "*" or first.startswith("/") or first.startswith("@"):
                return node.args[0], node.args[1:]
        return None, node.args

    def _matches(self, token: Optional[Token], defs: dict, req: Request, decoded: str) -> bool:
        if token is None or token.text == "*":
            return True
        if token.text.startswith("@"):
            if token.text not in defs:
                raise Unsupported(f"undefined matcher {token.text}")
            return _eval_matcher(defs[token.text], req, decoded)
        return match_path([token.text], decoded)

    def _single_path(self, node: Node, defs: dict) -> str:
        token, _ = self._split_matcher(node)
        if token is None:
            return ""
        if token.text.startswith("/"):
            return token.text
        definition = defs.get(token.text)
        if definition and definition[0].text == "path" and len(definition) == 2:
            return definition[1].text
        return ""

    def _sorted(self, nodes: List[Node], defs: dict) -> List[Node]:
        def directive(node):
            return "handle" if node.name == "handle_path" else node.name

        def less(a: Node, b: Node) -> bool:
            da, db = directive(a), directive(b)
            if da != db:
                return _ORDER.index(da) < _ORDER.index(db)
            pa, pb = self._single_path(a, defs), self._single_path(b, defs)
            if pa and pb:
                ta, tb = pa.rstrip("*"), pb.rstrip("*")
                if ta == tb:
                    return len(pa) < len(pb)
                if len(ta) == len(tb):
                    return ta < tb
                return len(ta) > len(tb)
            has_a = self._split_matcher(a)[0] is not None
            has_b = self._split_matcher(b)[0] is not None
            return has_a and not has_b

        def compare(a, b):
            return -1 if less(a, b) else (1 if less(b, a) else 0)

        for node in nodes:
            if directive(node) not in _ORDER:
                raise Unsupported(f"directive {node.name!r}")
        return sorted(nodes, key=functools.cmp_to_key(compare))

    # -- interpreter -------------------------------------------------------

    def handle(self, req: Request) -> Result:
        state = {"raw": req.path.split("?", 1)[0]}
        state["decoded"] = unquote(state["raw"])
        result = self._run(self.block, req, state, {}, ordered=False)
        return result or Result("respond", 200, "")

    def _run(self, nodes, req, state, inherited, ordered) -> Optional[Result]:
        defs = self._matcher_defs(nodes, inherited)
        active = [n for n in nodes if not n.name.startswith("@") and n.name not in _PASSIVE]
        if not ordered:
            active = self._sorted(active, defs)
        handled = False
        for node in active:
            token, rest = self._split_matcher(node)
            name = node.name
            if name in ("handle", "handle_path"):
                if handled or not self._matches(token, defs, req, state["decoded"]):
                    continue
                handled = True
                inner = dict(state)
                if name == "handle_path":
                    pattern = token.text
                    prefix = pattern[:-2] if pattern.endswith("/*") else pattern.rstrip("*")
                    inner["raw"], inner["decoded"] = strip_prefix(state["raw"], prefix)
                result = self._run(node.block or [], req, inner, defs, ordered=False)
                if result:
                    return result
                continue
            if not self._matches(token, defs, req, state["decoded"]):
                continue
            if name == "rewrite":
                target = rest[0].text
                state["raw"], state["decoded"] = target, unquote(target)
            elif name == "route":
                result = self._run(node.block or [], req, state, defs, ordered=True)
                if result:
                    return result
            elif name == "respond":
                body, status = "", 200
                for item in rest:
                    if item.quoted or not item.text.isdigit():
                        body = item.text
                    else:
                        status = int(item.text)
                return Result("respond", status, body)
            elif name == "reverse_proxy":
                headers = dict(req.headers)
                for sub in node.block or []:
                    if sub.name == "header_up":
                        field_name = sub.arg(0)
                        if field_name.startswith("-"):
                            headers = {k: v for k, v in headers.items()
                                       if k.lower() != field_name[1:].lower()}
                        else:
                            headers = {k: v for k, v in headers.items()
                                       if k.lower() != field_name.lower()}
                            headers[field_name] = sub.arg(1)
                    elif sub.name != "transport":
                        raise Unsupported(f"reverse_proxy option {sub.name!r}")
                return Result("proxy", upstream=rest[0].text, path=state["decoded"],
                              raw_path=state["raw"], headers=headers)
            else:
                raise Unsupported(f"directive {name!r}")
        return None


class Caddy:
    """All sites of one Caddyfile."""

    def __init__(self, text: str):
        self.text = text
        tree = parse(text)
        self.sites = [Site(node) for node in tree if node.name]

    def site(self, host: str) -> Optional[Site]:
        for site in self.sites:
            if host.lower() in (h.lower() for h in site.hosts):
                return site
        return None

    def send(self, req: Request) -> Result:
        site = self.site(req.host)
        if site is None:
            return Result("respond", 0, "no such site")   # TLS handshake fails
        return site.handle(req)

    def path_handles(self, host: str) -> List[str]:
        """The path patterns of all handle/handle_path blocks of a site."""
        patterns = []
        for node in self.site(host).block:
            if node.name in ("handle", "handle_path") and node.args and node.args[0].text.startswith("/"):
                patterns.append(node.args[0].text)
        return patterns
