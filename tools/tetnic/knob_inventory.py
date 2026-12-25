# SPDX-License-Identifier: Apache-2.0
"""Generate vllm/entrypoints/tetnic_knobs_inventory.json: every VLLM_*/KV_*/TETNIC_* environment knob read directly
with os.environ / os.getenv outside vllm/envs.py, with where it is read.

    python tools/tetnic/knob_inventory.py            # write the inventory
    python tools/tetnic/knob_inventory.py --check    # exit 1 if the committed inventory is stale (CI)

Design: progress-reports/DOOR-ADMIN-API-DESIGN.md, vogon-tetnic external-interfaces §8.7.5.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "vllm/entrypoints/tetnic_knobs_inventory.json"
NAME_RE = re.compile(r"^(VLLM_|KV_|TETNIC_)[A-Z0-9_]+$")


def owner_of(rel: str) -> str:
    if rel.startswith("vllm/entrypoints/"):
        return "api"
    if rel.startswith(("vllm/v1/core/", "vllm/v1/engine/core", "vllm/v1/structured_output/")):
        return "core"
    if rel.startswith(("vllm/v1/worker/", "vllm/model_executor/", "vllm/v1/attention/", "vllm/attention/",
                       "vllm/v1/sample/", "vllm/v1/spec_decode/", "vllm/distributed/", "vllm/v1/simple_kv_offload/")):
        return "worker"
    return "any"


def declared_in_envs() -> set[str]:
    src = (ROOT / "vllm/envs.py").read_text()
    return set(re.findall(r'^\s+"((?:VLLM_|KV_|TETNIC_)[A-Z0-9_]+)"\s*:', src, re.M))


class Finder(ast.NodeVisitor):
    def __init__(self, rel: str, lines: list[str]):
        self.rel, self.lines, self.stack, self.hits = rel, lines, ["<module>"], []

    def _func(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_Call(self, node: ast.Call):
        f = node.func
        is_get = (isinstance(f, ast.Attribute) and f.attr in ("get", "getenv")
                  and ((isinstance(f.value, ast.Name) and f.value.id == "os")
                       or (isinstance(f.value, ast.Attribute) and f.value.attr == "environ")))
        if is_get and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            name = node.args[0].value
            if NAME_RE.match(name):
                default = None
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                    default = node.args[1].value
                self._hit(name, node.lineno, default)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript):
        v = node.value
        if (isinstance(v, ast.Attribute) and v.attr == "environ" and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str) and NAME_RE.match(node.slice.value)
                and isinstance(node.ctx, ast.Load)):
            self._hit(node.slice.value, node.lineno, None)
        self.generic_visit(node)

    def _hit(self, name, line, default):
        comment, j = [], line - 2
        while j >= 0 and self.lines[j].lstrip().startswith("#"):
            comment.insert(0, self.lines[j].lstrip().lstrip("#").strip())
            j -= 1
        self.hits.append({"name": name, "file": self.rel, "line": line, "function": self.stack[-1],
                          "default": default, "comment": " ".join(comment)})


def build() -> list[dict]:
    declared = declared_in_envs()
    by_name: dict[str, dict] = {}
    for path in sorted((ROOT / "vllm").rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if rel == "vllm/envs.py":
            continue
        src = path.read_text(errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        fnd = Finder(rel, src.splitlines())
        fnd.visit(tree)
        for h in fnd.hits:
            if h["name"] in declared:
                continue
            row = by_name.setdefault(h["name"], {"name": h["name"], "reads": [], "default": h["default"],
                                                 "comment": h["comment"], "owner": owner_of(rel)})
            row["reads"].append({k: h[k] for k in ("file", "line", "function")})
            if row["default"] is None and h["default"] is not None:
                row["default"] = h["default"]
            if not row["comment"] and h["comment"]:
                row["comment"] = h["comment"]
            if owner_of(rel) != row["owner"]:
                row["owner"] = "any"
    for row in by_name.values():
        d = row["default"]
        row["type"] = ("bool" if d in ("0", "1") else "int" if isinstance(d, str) and re.fullmatch(r"-?\d+", d)
                       else "float" if isinstance(d, str) and re.fullmatch(r"-?\d*\.\d+", d) else "string")
    return sorted(by_name.values(), key=lambda r: r["name"])


def main() -> int:
    rows = build()
    text = json.dumps(rows, indent=1) + "\n"
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT} is stale: run python tools/tetnic/knob_inventory.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {len(rows)} knobs to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
