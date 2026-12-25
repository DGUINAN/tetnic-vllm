#!/usr/bin/env python3
"""Which knobs come from upstream vLLM, and which are tetnic's own (Daniel 2026-11-19: "We probably also need to
distinguish tetnic-vllm optimizations from VLLM optimizations").

Reads the upstream vLLM tree at a git ref (default: the second parent of the most recent "Merge vLLM main" commit in
HEAD's history, i.e. the upstream commit we last merged) and records every environment variable name (VLLM_*) and
every long command-line flag ("--...") that appears anywhere under vllm/ there. A knob whose name is in that set is
origin "vllm"; anything else the registry harvests is origin "tetnic".

Deterministic and reproducible: the output depends only on the ref. Re-run after every upstream merge:

    python3 tools/tetnic/knob_origins.py            # writes vllm/entrypoints/tetnic_knobs_upstream.json
    python3 tools/tetnic/knob_origins.py --ref 4e3463c874 --check   # exit 1 if the file is stale
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "vllm/entrypoints/tetnic_knobs_upstream.json"
ENV_RE = re.compile(r"\b(VLLM_[A-Z0-9_]+)\b")
FLAG_RE = re.compile(r"""["'](--[a-z0-9][a-z0-9-]*)["']""")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def last_upstream_ref() -> str:
    for line in git("log", "--merges", "--format=%H %s", "-n", "200").splitlines():
        sha, _, subject = line.partition(" ")
        if re.search(r"Merge (vLLM|vllm)[ /]main", subject):
            return git("rev-parse", "--short=10", sha + "^2").strip()
    raise SystemExit("no 'Merge vLLM main' commit found; pass --ref")


def harvest(ref: str) -> dict:
    files = [f for f in git("ls-tree", "-r", "--name-only", ref, "--", "vllm/").splitlines() if f.endswith(".py")]
    envs, flags = set(), set()
    # one `git show` per file is slow on ~3k files; cat-file --batch streams them all
    blobs = "\n".join(f"{ref}:{f}" for f in files) + "\n"
    out = subprocess.run(["git", "-C", str(REPO), "cat-file", "--batch"], input=blobs.encode(),
                         capture_output=True, check=True).stdout.decode("utf-8", "replace")
    envs.update(ENV_RE.findall(out))
    flags.update(FLAG_RE.findall(out))
    return {"ref": ref, "files": len(files), "envs": sorted(envs), "flags": sorted(flags)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", help="upstream vLLM commit (default: last merged)")
    ap.add_argument("--check", action="store_true", help="exit 1 if the stored file differs")
    a = ap.parse_args()
    data = harvest(a.ref or last_upstream_ref())
    text = json.dumps(data, indent=0, sort_keys=True) + "\n"
    if a.check:
        same = OUT.exists() and OUT.read_text() == text
        print(("up to date" if same else "STALE") + f": {OUT.relative_to(REPO)} vs {data['ref']}")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"{OUT.relative_to(REPO)}: ref {data['ref']}, {len(data['envs'])} env names, {len(data['flags'])} flags "
          f"from {data['files']} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
