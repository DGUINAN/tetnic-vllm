#!/usr/bin/env python3
"""Parity: C++ KV core hit walks vs the Python oracles.

csrc/kv_core/hit_walk.h (longest_fa / longest_mamba / longest_swa over the
core's PrefixIndex) against longest_*_python in
vllm/v1/core/prefix_cache_map.py, on random cache states: cached prefixes
with holes, per-group misses, duplicate blocks per key, and page / alignment
/ stride / window / eagle shapes seen in hybrid models. Design:
progress-reports/2026-09-25-kv-core-cpp-design.md, stage S1b.

CPU only. Does not touch production.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from vllm._kv_core_C import BlockPoolCore  # noqa: E402

from vllm.v1.core.prefix_cache_map import (  # noqa: E402
    PrefixHashMapPython,
    longest_fa_python,
    longest_mamba_python,
    longest_swa_python,
)

N_BLOCKS = 4096


def make_state(rng: random.Random, n: int, groups: list[int]):
    hashes = [hashlib.sha256(f"{rng.random()}".encode()).digest() for _ in range(n)]
    py = PrefixHashMapPython(0)
    cc = BlockPoolCore(N_BLOCKS, True)
    next_id = 1
    # A cached prefix of random length, then random holes / extras.
    prefix = rng.randint(0, n)
    p_hole = rng.choice([0.0, 0.1, 0.4])
    for i, h in enumerate(hashes):
        for g in groups:
            cached = (i < prefix and rng.random() >= p_hole) or rng.random() < 0.15
            if not cached:
                continue
            for _ in range(rng.choice([1, 1, 1, 2])):  # duplicate blocks per key
                py.insert(h, g, next_id)
                cc.insert_key(h, g, next_id, 16)
                next_id += 1
    return hashes, py, cc


def same(what, got, want) -> None:
    if (got[0], got[1]) != (want[0], want[1]):
        raise AssertionError(f"{what}\n core  {got}\n oracle {want}")


def run(seed: int) -> None:
    rng = random.Random(seed)
    groups = rng.choice([[0], [0, 1], [2, 0, 1]])
    n = rng.randint(0, 48)
    hashes, py, cc = make_state(rng, n, groups)
    joined = b"".join(hashes)
    hlen = 32
    eagle = rng.random() < 0.5

    # FA: hashes at the alignment unit; page = alignment * scale.
    alignment = rng.choice([4, 8, 16])
    page = alignment * rng.choice([1, 2, 4])
    max_tokens = rng.randint(0, n * alignment + 2 * page)
    same(
        f"seed {seed} fa page={page} align={alignment} max={max_tokens} eagle={eagle}",
        cc.longest_fa(joined, hlen, groups, page, alignment, max_tokens, eagle),
        longest_fa_python(py, hashes, groups, page, alignment, max_tokens, eagle),
    )

    # Mamba: hashes every `stride` tokens, stride divides page; alignment a
    # multiple of the stride (hybrid step) or of the page.
    stride = rng.choice([4, 8, 16])
    page = stride * rng.choice([1, 2, 4, 8])
    alignment = rng.choice([stride, page, stride * rng.choice([1, 2, 3])])
    max_tokens = rng.randint(0, n * stride + page)
    same(
        f"seed {seed} mamba page={page} align={alignment} stride={stride} max={max_tokens}",
        cc.longest_mamba(joined, hlen, groups, page, alignment, max_tokens, stride),
        longest_mamba_python(py, hashes, groups, page, alignment, max_tokens, stride),
    )

    # SWA: hashes per page; alignment page or a multiple of it.
    page = rng.choice([4, 8, 16])
    alignment = page * rng.choice([1, 1, 2, 4])
    window = rng.randint(1, 6 * page)
    # Tokens retained below the window (multi-module spec decode). The
    # oracle only feeds window into need = need_pages(window-1+extra,
    # page), so window+extra is the folded window.
    extra_retained = rng.randint(0, page)
    max_tokens = rng.randint(0, n * page + page)
    same(
        f"seed {seed} swa page={page} align={alignment} window={window} "
        f"extra={extra_retained} max={max_tokens} eagle={eagle}",
        cc.longest_swa(
            joined,
            hlen,
            groups,
            page,
            alignment,
            max_tokens,
            window,
            eagle,
            extra_retained,
        ),
        longest_swa_python(
            py, hashes, groups, page, alignment, max_tokens, window + extra_retained, eagle
        ),
    )


def main() -> int:
    seeds = int(os.environ.get("KV_CORE_SEEDS", "20000"))
    for s in range(seeds):
        run(s)
    print(f"PASS kv_core hit walks (fa, mamba, swa) vs oracle: {seeds} seeds")
    cc = BlockPoolCore(8, True)
    for name, fn, exc in (
        (
            "ragged hashes",
            lambda: cc.longest_fa(b"x" * 33, 32, [0], 16, 16, 64),
            ValueError,
        ),
        ("no groups", lambda: cc.longest_fa(b"", 32, [], 16, 16, 64), ValueError),
        (
            "fa page % align",
            lambda: cc.longest_fa(b"", 32, [0], 16, 12, 64),
            ValueError,
        ),
        (
            "mamba page % stride",
            lambda: cc.longest_mamba(b"", 32, [0], 16, 16, 64, 12),
            ValueError,
        ),
        (
            "swa window 0",
            lambda: cc.longest_swa(b"", 32, [0], 16, 16, 64, 0),
            ValueError,
        ),
    ):
        try:
            fn()
        except exc:
            continue
        print("FAIL guard:", name)
        return 1
    print("PASS guards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
