#!/usr/bin/env python3
"""tetnic engine launcher: start tetnic-vllm from $TETNIC_MODEL_ROOT/active.yaml.

ONE file, two ways to start (Claude, 2026-11-19, under Daniel's delegation of the engine launch config):

  hand start   python3 tools/tetnic/engine_launch.py            # foreground; Ctrl-C stops the engine
  boot         systemd user unit rendered by  --print-unit       # ExecStart runs exactly the hand-start command

Both read the same active.yaml and render the same argv, so a box behaves the same whether it was started by hand
or at boot.  No flags or env live in systemd drop-ins any more: the unit carries only TETNIC_MODEL_ROOT.

Contract: ADM-R2 active.yaml schema v1 + Amendments 1-3 (~/memory topics/requirements/model-directory-...md).
Standard library only, so it runs under /usr/bin/python3 before the engine's venv is known.

Modes
  (default)    validate, then exec the engine (replaces this process; systemd sees the engine pid)
  --dry-run    validate and print the argv + env (secret-looking values as ***), exit 0/2
  --check      validate only; exit 0 = active.yaml usable, 1 = fell back to .prev, 2 = nothing usable
  --print-unit print a systemd user unit for this launcher and root

Rules (schema v1):
  * reads only $TETNIC_MODEL_ROOT/active.yaml (default $HOME/models); invalid -> active.yaml.prev, one LOUD line
  * content_hash mismatch -> start anyway, log CONFIG-DRIFT (a hand edit; the member offers an import)
  * argv = <runtime.python> -m <runtime.entrypoint> --model <root>/<model.path>
           --served-model-name <served_name> <engine_model_name> <aliases...>   (dups dropped, Am3 r4)
           then serve: true -> --flag, false/null -> omitted, list -> --flag v1 v2 (Am3 r2), scalar -> --flag v
  * in serve string values, ${root}, ${model} and ${draft} are replaced by absolute paths (so a
    speculative-config JSON can name the draft without an absolute path in the file)

What the launcher itself sets in the engine environment (nothing else, ever):
  * the variables in `env`, verbatim
  * PYTHONPATH = runtime.pythonpath joined with ':' (prepended to any inherited PYTHONPATH)
  * VLLM_PLUGINS = runtime.plugins joined with ',' (refused if env also sets VLLM_PLUGINS)
  * TETNIC_ACTIVE_CONFIG_ID / TETNIC_ACTIVE_CONTENT_HASH = meta.config_id / the recomputed hash,
    so the engine and the member can attribute what is running (ADM-R3 activation id)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = "tetnic-engine-config/1"
HASHED = ("model", "serve", "env", "apply", "runtime")
SERVE_KEY = re.compile(r"^[a-z0-9][a-z0-9-]*$")
INT64_MIN, INT64_MAX = -(2 ** 63), 2 ** 63 - 1
RESERVED = {"hf", "local", "configs", ".staging", ".tetnic"}


class ConfigError(Exception):
    pass


# ── YAML v1 subset (Amendment 2 rule 4): block maps, block lists, plain/quoted scalars, comments ──────────────
# Anything else (flow maps, anchors, tags, multi-docs, block scalars) is a loud error, never a silent misparse.

_UNSUPPORTED = re.compile(r"^(---|\.\.\.|%)|^[&*!]|^[|>][-+]?\s*$|^\{")


def _scalar(text: str, where: str):
    t = text.strip()
    if t == "" or t in ("~", "null", "Null", "NULL"):
        return None
    if t[0] == '"':
        if len(t) < 2 or not t.endswith('"'):
            raise ConfigError(f"{where}: unterminated double-quoted string")
        return json.loads(t)
    if t[0] == "'":
        if len(t) < 2 or not t.endswith("'"):
            raise ConfigError(f"{where}: unterminated single-quoted string")
        return t[1:-1].replace("''", "'")
    if _UNSUPPORTED.search(t):
        raise ConfigError(f"{where}: unsupported hand edit (YAML construct outside the v1 subset): {t!r}")
    if t[0] == "[":
        if not t.endswith("]"):
            raise ConfigError(f"{where}: unterminated flow list")
        inner = t[1:-1].strip()
        return [] if not inner else [_scalar(p, where) for p in inner.split(",")]
    if t in ("true", "True", "TRUE"):
        return True
    if t in ("false", "False", "FALSE"):
        return False
    if re.fullmatch(r"[-+]?[0-9]+", t):
        v = int(t)
        if not INT64_MIN <= v <= INT64_MAX:
            raise ConfigError(f"{where}: integer out of signed 64-bit range (Amendment 3 rule 5)")
        return v
    if re.fullmatch(r"[-+]?([0-9]*\.[0-9]+|[0-9]+\.[0-9]*)([eE][-+]?[0-9]+)?|[-+]?[0-9]+[eE][-+]?[0-9]+", t):
        raise ConfigError(f"{where}: floats are not allowed (Amendment 2) - write it as a quoted string")
    return t


def _strip_comment(line: str) -> str:
    out, q = [], None
    for i, c in enumerate(line):
        if q:
            if c == q:
                q = None
        elif c in ("'", '"'):
            q = c
        elif c == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(c)
    return "".join(out).rstrip()


def parse_yaml(text: str) -> dict:
    lines = []
    for n, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ConfigError(f"line {n}: tab indentation is not allowed")
        s = _strip_comment(raw)
        if s.strip():
            lines.append((n, len(s) - len(s.lstrip(" ")), s.strip()))

    pos = 0

    def block(indent: int):
        nonlocal pos
        if pos >= len(lines):
            return None
        n, ind, s = lines[pos]
        if s.startswith("- ") or s == "-":
            out = []
            while pos < len(lines) and lines[pos][1] == indent and (lines[pos][2].startswith("- ") or lines[pos][2] == "-"):
                n, ind, s = lines[pos]
                item = s[1:].strip()
                if ":" in item and not item.startswith(("'", '"')) and re.match(r"^[^:]+:(\s|$)", item):
                    raise ConfigError(f"line {n}: maps inside lists are outside the v1 subset")
                out.append(_scalar(item, f"line {n}"))
                pos += 1
            return out
        out = {}
        while pos < len(lines) and lines[pos][1] == indent:
            n, ind, s = lines[pos]
            m = re.match(r'^("(?:[^"\\]|\\.)*"|\'[^\']*\'|[^:]+?):(\s+(.*))?$', s)
            if not m:
                raise ConfigError(f"line {n}: expected 'key: value': {s!r}")
            key = _scalar(m.group(1), f"line {n}") if m.group(1)[0] in "'\"" else m.group(1).strip()
            if key in out:
                raise ConfigError(f"line {n}: duplicate key {key!r}")
            rest = (m.group(3) or "").strip()
            pos += 1
            if rest:
                out[key] = _scalar(rest, f"line {n}")
            elif pos < len(lines) and lines[pos][1] > indent:
                out[key] = block(lines[pos][1])
            elif pos < len(lines) and lines[pos][1] == indent and lines[pos][2].startswith("- "):
                out[key] = block(indent)          # "key:\n- a" (list at the same indent), as PyYAML accepts
            else:
                out[key] = None
        if pos < len(lines) and lines[pos][1] > indent:
            raise ConfigError(f"line {lines[pos][0]}: unexpected indentation")
        return out

    if not lines:
        raise ConfigError("empty file")
    if lines[0][1] != 0:
        raise ConfigError(f"line {lines[0][0]}: top level must not be indented")
    doc = block(0)
    if pos != len(lines):
        raise ConfigError(f"line {lines[pos][0]}: could not parse")
    if not isinstance(doc, dict):
        raise ConfigError("top level must be a map")
    return doc


# ── hash (Amendment 2 rule 2) ────────────────────────────────────────────────────────────────────────────────

def canonical_json(doc: dict) -> str:
    hashed = {k: doc[k] for k in HASHED if k in doc}
    return json.dumps(hashed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(doc: dict) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(doc).encode("utf-8")).hexdigest()


# ── validation + rendering ───────────────────────────────────────────────────────────────────────────────────

def looks_secret(key: str) -> bool:
    k = key.upper()
    return any(w in k for w in ("TOKEN", "KEY", "SECRET", "PASSWORD"))


def _inside(root: Path, rel, what: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ConfigError(f"{what} is required")
    if rel.startswith("/") or ".." in Path(rel).parts:
        raise ConfigError(f"{what} must be relative to the model root, without '..': {rel!r}")
    p = (root / rel).resolve()
    if root.resolve() not in (p, *p.parents):
        raise ConfigError(f"{what} resolves outside the model root: {rel!r}")
    if not p.exists():
        raise ConfigError(f"{what} does not exist: {p}")
    return p


def _no_floats(node, where: str):
    if isinstance(node, float):
        raise ConfigError(f"{where}: floats are not allowed (Amendment 2)")
    if isinstance(node, dict):
        for k, v in node.items():
            _no_floats(v, f"{where}.{k}")
    elif isinstance(node, list):
        for v in node:
            _no_floats(v, where)


def render(doc: dict, root: Path) -> tuple[list[str], dict[str, str], dict]:
    """Validate a parsed active.yaml and return (argv, env_additions, facts). Raises ConfigError."""
    meta = doc.get("meta") or {}
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        raise ConfigError(f"meta.schema must be {SCHEMA!r}, got {meta.get('schema') if isinstance(meta, dict) else meta!r}")
    if not meta.get("config_id"):
        raise ConfigError("meta.config_id is required")
    for sec in HASHED:
        if sec in doc and doc[sec] is not None and not isinstance(doc[sec], dict):
            raise ConfigError(f"{sec} must be a map")
        _no_floats(doc.get(sec), sec)

    runtime = doc.get("runtime") or {}
    model = doc.get("model") or {}
    serve = doc.get("serve") or {}
    env = doc.get("env") or {}
    if not runtime:
        raise ConfigError("runtime section is required (Amendment 1)")
    python = runtime.get("python")
    if not isinstance(python, str) or not python.startswith("/"):
        raise ConfigError("runtime.python must be an absolute path")
    if not os.access(python, os.X_OK):
        raise ConfigError(f"runtime.python is not executable: {python}")
    entry = runtime.get("entrypoint") or "vllm.entrypoints.openai.api_server"
    if not re.fullmatch(r"[A-Za-z_][\w.]*", str(entry)):
        raise ConfigError(f"runtime.entrypoint is not a module name: {entry!r}")

    model_path = _inside(root, model.get("path"), "model.path")
    draft_path = _inside(root, model["draft"], "model.draft") if model.get("draft") else None
    engine_name = model.get("engine_model_name")
    if not engine_name:
        raise ConfigError("model.engine_model_name is required (Amendment 1)")
    aliases = model.get("aliases") or []
    if not isinstance(aliases, list):
        raise ConfigError("model.aliases must be a list")
    names = []
    for n in [model.get("served_name"), engine_name, *aliases]:
        if n and str(n) not in names:
            names.append(str(n))

    subst = {"${root}": str(root.resolve()), "${model}": str(model_path), "${draft}": str(draft_path or "")}

    def sub(v):
        if isinstance(v, str):
            for k, val in subst.items():
                if k == "${draft}" and k in v and draft_path is None:
                    raise ConfigError("serve uses ${draft} but model.draft is not set")
                v = v.replace(k, val)
        return v

    argv = [python, "-m", str(entry), "--model", str(model_path), "--served-model-name", *names]
    for key, v in serve.items():
        if not SERVE_KEY.fullmatch(str(key)):
            raise ConfigError(f"serve key {key!r} is not a long option name (Amendment 3 rule 1)")
        if key in ("served-model-name", "model"):
            raise ConfigError(f"serve must not contain {key!r}; it comes from the model section (Amendment 3 rule 4)")
        if isinstance(v, dict):
            raise ConfigError(f"serve.{key}: maps are not allowed; write JSON as a quoted string (Amendment 3 rule 3)")
        if v is None or v is False:
            continue
        if v is True:
            argv.append(f"--{key}")
        elif isinstance(v, list):
            argv += [f"--{key}", *[str(sub(x)) for x in v]]
        else:
            argv += [f"--{key}", str(sub(v))]

    add: dict[str, str] = {}
    for k, v in env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            raise ConfigError(f"env key {k!r} is not a variable name")
        if isinstance(v, (dict, list)):
            raise ConfigError(f"env.{k} must be a scalar")
        add[str(k)] = "" if v is None else (str(v).lower() if isinstance(v, bool) else str(v))
    pp = runtime.get("pythonpath") or []
    if pp:
        add["PYTHONPATH"] = ":".join(map(str, pp)) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    plugins = runtime.get("plugins") or []
    if plugins:
        if "VLLM_PLUGINS" in env:
            raise ConfigError("runtime.plugins and env.VLLM_PLUGINS both set; keep one")
        add["VLLM_PLUGINS"] = ",".join(map(str, plugins))
    actual = content_hash(doc)
    add["TETNIC_ACTIVE_CONFIG_ID"] = str(meta["config_id"])
    add["TETNIC_ACTIVE_CONTENT_HASH"] = actual
    facts = {"config_id": meta["config_id"], "revision": meta.get("revision"), "content_hash": actual,
             "drift": bool(meta.get("content_hash")) and meta.get("content_hash") != actual}
    return argv, add, facts


def model_root() -> Path:
    r = os.environ.get("TETNIC_MODEL_ROOT", "").strip()
    return Path(r).expanduser().absolute() if r else Path.home() / "models"


def load(root: Path):
    """Returns (source_file, argv, env_additions, facts, fell_back). Raises ConfigError if nothing is usable."""
    reasons = []
    for i, name in enumerate(("active.yaml", "active.yaml.prev")):
        f = root / name
        try:
            if not f.exists():
                raise ConfigError("missing")
            argv, add, facts = render(parse_yaml(f.read_text(encoding="utf-8")), root)
            if i == 1:
                log(f"LOUD: active.yaml unusable ({reasons[0]}); STARTING FROM active.yaml.prev")
            return f, argv, add, facts, i == 1
        except ConfigError as e:
            reasons.append(f"{name}: {e}")
    raise ConfigError("; ".join(reasons))


def log(msg: str):
    print(f"tetnic-engine-launch: {msg}", file=sys.stderr, flush=True)


def redacted_env(add: dict[str, str]) -> dict[str, str]:
    return {k: ("***" if looks_secret(k) else v) for k, v in add.items()}


UNIT = """# tetnic engine - rendered by {launcher} --print-unit (Claude 2026-11-19).
# Everything about HOW the engine starts lives in {root}/active.yaml; this unit only says WHERE that file is.
# Install: save as ~/.config/systemd/user/tetnic-engine.service; systemctl --user daemon-reload;
#          systemctl --user enable --now tetnic-engine   (loginctl enable-linger $USER for start at boot)
[Unit]
Description=tetnic engine (from {root}/active.yaml)
After=network-online.target

[Service]
Type=exec
Environment=TETNIC_MODEL_ROOT={root}
ExecStartPre=/usr/bin/python3 {launcher} --check
ExecStart=/usr/bin/python3 {launcher}
Restart=on-failure
RestartSec=15
TimeoutStopSec=120
KillMode=mixed

[Install]
WantedBy=default.target
"""


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else ""
    if mode in ("-h", "--help"):
        print(__doc__)
        return 0
    root = model_root()
    if mode == "--print-unit":
        print(UNIT.format(launcher=Path(__file__).resolve(), root=root), end="")
        return 0
    if mode not in ("", "--dry-run", "--check"):
        log(f"unknown option {mode!r}; see --help")
        return 64
    try:
        src, cmd, add, facts, fell_back = load(root)
    except ConfigError as e:
        log(f"LOUD: no usable configuration under {root}: {e}")
        return 2
    if facts["drift"]:
        log(f"CONFIG-DRIFT: {src.name} was edited by hand (content_hash differs); starting anyway, "
            f"actual {facts['content_hash']}")
    log(f"config={facts['config_id']} revision={facts['revision']} hash={facts['content_hash']} from {src}")
    if mode == "--check":
        return 1 if fell_back else 0
    if mode == "--dry-run":
        print(json.dumps({"argv": cmd, "env": redacted_env(add), **facts, "source": str(src)}, indent=2))
        return 0
    env = dict(os.environ)
    env.update(add)
    os.execve(cmd[0], cmd, env)
    return 0  # not reached


if __name__ == "__main__":
    sys.exit(main(sys.argv))
