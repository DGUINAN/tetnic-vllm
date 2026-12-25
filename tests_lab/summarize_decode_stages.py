#!/usr/bin/env python3
"""Summarize decode-stage JSONL from 1Cat vs graft."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def mean_gpu(rows: list[dict], *, full_only: bool = True) -> dict[str, float]:
    acc: dict[str, list[float]] = defaultdict(list)
    kept = 0
    for row in rows:
        extra = row.get("extra") or {}
        ntok = int(extra.get("num_tokens") or 0)
        cg = extra.get("cg")
        # Inductor first-compile is cg=NONE at 3s. Do not average it in.
        if full_only and cg != "FULL":
            continue
        if ntok and ntok != 8:
            continue
        kept += 1
        for k, v in (row.get("gpu_ms") or {}).items():
            acc[k].append(float(v))
        acc["wall"].append(float(row.get("wall_ms") or 0.0))
    out = {k: (sum(v) / len(v) if v else 0.0) for k, v in acc.items()}
    out["_n"] = float(kept)
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: summarize_decode_stages.py 1cat.jsonl graft.jsonl")
        return 2
    a = load(Path(sys.argv[1]))
    b = load(Path(sys.argv[2]))
    ma, mb = mean_gpu(a), mean_gpu(b)
    n1, n2 = int(ma.pop("_n", 0)), int(mb.pop("_n", 0))
    keys = sorted(set(ma) | set(mb))
    print(
        f"{'stage':<18} {'1cat_ms':>10} {'graft_ms':>10} {'graft/1cat':>10} "
        f"FULL_T8 n1={n1}/{len(a)} n2={n2}/{len(b)}"
    )
    for k in keys:
        x, y = ma.get(k, 0.0), mb.get(k, 0.0)
        ratio = (y / x) if x > 1e-6 else float("inf")
        print(f"{k:<18} {x:10.3f} {y:10.3f} {ratio:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
