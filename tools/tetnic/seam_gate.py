#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""Merge-seam gate.

Enforces the s2-kv-restore card-back rule: ZERO new static-import seams
relative to the frozen merge-base baseline, with a fixed, auditable set of
documented exceptions.

A "seam" is any `from vllm.X import Y` (or submodule import) that static_imports.py
cannot resolve in-tree: the name does not exist in module X. The merge-base tree
already carries a set of these (external cmake builds, optional extras, xpu
kernels). The gate fails ONLY if the branch introduces seams beyond the base set
minus the documented exceptions.

Usage:
    python seam_gate.py REPO_ROOT [--baseline PATH]

Exit 0 = PASS (no new non-exception seams), 1 = FAIL, 2 = usage/env error.
"""
from __future__ import annotations
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static_imports.py")
DEFAULT_BASELINE = os.path.join(HERE, "seam-baseline.txt")

# Fixed, auditable exception families. Each is a (predicate-label, prefix-or-substring test).
# These are "recorded" — surfaced and counted, but they do NOT fail the gate, because they
# are known external/optional builds that no in-tree edit can resolve.
XPU_PREFIX = "vllm_xpu_kernels"          # xpu kernel bindings (no in-tree python)
EXTERNAL_PREFIXES = (                     # cmake-built / optional third-party
    "vllm.third_party.",
    "vllm.vllm_flash_attn.",
    "vllm_omni.",
)
INKLING2_PREFIX = "vllm.models.inkling2"  # plane absent from both base trees (keep+flag)
GHOST_SUBSTR = "is_mamba_align_group"     # never invent: FLAG, Claude decides


def classify(key: str) -> str:
    if key.startswith(XPU_PREFIX):
        return "xpu"
    if any(key.startswith(p) for p in EXTERNAL_PREFIXES):
        return "external-cmake"
    if key.startswith(INKLING2_PREFIX):
        return "inkling2"
    if GHOST_SUBSTR in key:
        return "ghost"
    return "violation"


def parse_listing(text: str) -> dict[str, int]:
    """Parse `KEY  <- N: files...` lines into {key: N}."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^(.+?)  <- (\d+):", line)
        if m:
            out[m.group(1).strip()] = int(m.group(2))
    return out


def load_baseline(path: str) -> dict[str, int]:
    if not os.path.exists(path):
        sys.stderr.write(f"baseline not found: {path}\n")
        sys.exit(2)
    return parse_listing(open(path, encoding="utf-8").read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo_root")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    args = ap.parse_args()

    repo = os.path.abspath(args.repo_root)
    if not os.path.isdir(os.path.join(repo, "vllm")):
        sys.stderr.write(f"not a vllm checkout: {repo}\n")
        sys.exit(2)

    proc = subprocess.run(
        [sys.executable, STATIC, repo],
        capture_output=True, text=True,
    )
    # static_imports.py prints seams on stdout, TOTAL on stderr; we only need stdout.
    current = parse_listing(proc.stdout)
    baseline = load_baseline(args.baseline)

    new_keys = {k: current[k] for k in current if k not in baseline}
    gone_keys = {k: baseline[k] for k in baseline if k not in current}

    buckets: dict[str, list[str]] = {
        "xpu": [], "external-cmake": [], "inkling2": [], "ghost": [], "violation": [],
    }
    for k in sorted(new_keys):
        buckets[classify(k)].append(f"{k}  <- {new_keys[k]}")

    print(f"seam_gate: baseline={os.path.basename(args.baseline)} "
          f"({len(baseline)} keys)  current={len(current)} keys")
    print(f"  new={len(new_keys)}  gone={len(gone_keys)} "
          f"(gone are baseline artifacts, informational only)")

    for label, files in buckets.items():
        print(f"\n[{label}] {len(files)}")
        for f in files:
            print(f"    {f}")

    if gone_keys:
        print("\n[gone (informational)]", ", ".join(sorted(gone_keys)))

    n_viol = len(buckets["violation"])
    print("\n" + "=" * 60)
    if n_viol == 0:
        print("GATE: PASS — zero new non-exception seams")
        return 0
    print(f"GATE: FAIL — {n_viol} new seam(s) outside the documented exceptions")
    return 1


if __name__ == "__main__":
    sys.exit(main())
