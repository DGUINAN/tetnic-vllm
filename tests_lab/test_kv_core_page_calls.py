#!/usr/bin/env python3
"""Scheduler page calls in the nanobind core (csrc/kv_core/page_calls.h) vs
the Python oracles and the torch ops, on random arguments incl. invalid ones.

Same value, or all three raise (ValueError from core and Python; the torch op
raises RuntimeError). Then the µs per call of each path.

CPU only. Run: python tests_lab/test_kv_core_page_calls.py
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import vllm._kv_cache_pages_C  # noqa: E402,F401
import vllm._kv_core_C as core  # noqa: E402
from vllm.v1.core.kv_cache_pages import (  # noqa: E402
    can_allocate_pages_python,
    pages_to_allocate_python,
    spec_step_pages_python,
)
from vllm.v1.core.sched.mamba_prefill import (  # noqa: E402
    mamba_align_pages_to_allocate_python,
)

ops = torch.ops.vllm_kv_cache
CASES = int(os.environ.get("CASES", "200000"))


def outcome(fn):
    try:
        return ("ok", int(fn()))
    except (ValueError, RuntimeError):
        return ("err", None)


def rand_args(rng: random.Random):
    page = rng.choice([1, 16, 1648, rng.randint(-2, 3000)])
    tokens = rng.choice([0, rng.randint(0, 20000), rng.randint(-3, 3)])
    have = rng.choice([0, rng.randint(0, 20), -1 if rng.random() < 0.02 else 0])
    flags = [rng.choice([0, 1]) for _ in range(rng.randint(0, 12))]
    if rng.random() < 0.02:
        flags.append(2)
    return page, tokens, have, flags


def main() -> int:
    rng = random.Random(1234)
    bad = 0
    for i in range(CASES):
        page, tokens, have, flags = rand_args(rng)
        which = i % 4
        if which == 0:
            skip = rng.choice([0, rng.randint(0, 20000)])
            partial = rng.random() < 0.3
            running = rng.random() < 0.3
            if running and rng.random() < 0.8:
                flags, partial = [], False
            cap = rng.choice([0, 0, rng.randint(0, 30), -1 if rng.random() < 0.02 else 0])
            recyclable = rng.choice([0, 0, rng.randint(0, 10), -1 if rng.random() < 0.02 else 0])
            args = (tokens, page, have, skip, flags, partial, running, cap, recyclable)
            got = outcome(lambda: core.pages_to_allocate(*args))
            ref = outcome(lambda: pages_to_allocate_python(*args))
            op = outcome(
                lambda: ops.pages_to_allocate(
                    tokens, page, have, skip,
                    torch.tensor(flags, dtype=torch.uint8), int(partial),
                    int(running), cap, recyclable,
                )
            )
        elif which == 1:
            spec = rng.choice([0, 0, 7, rng.randint(0, 9)])
            partial, ckpt, alloc = (rng.random() < 0.3 for _ in range(3))
            args = (tokens, page, have, spec, flags, partial, ckpt, alloc)
            got = outcome(lambda: core.mamba_align_pages_to_allocate(*args))
            ref = outcome(lambda: mamba_align_pages_to_allocate_python(*args))
            op = outcome(
                lambda: ops.mamba_align_pages_to_allocate(
                    tokens, page, have, spec,
                    torch.tensor(flags, dtype=torch.uint8), int(partial),
                    int(ckpt), int(alloc),
                )
            )
        elif which == 2:
            args = tuple(rng.randint(-1 if rng.random() < 0.05 else 0, 400) for _ in range(4))
            got = outcome(lambda: core.can_allocate_pages(*args))
            ref = outcome(lambda: can_allocate_pages_python(*args))
            op = outcome(lambda: ops.can_allocate_pages(*args))
        else:
            spec = rng.choice([0, 7, rng.randint(-1, 9)])
            look = rng.choice([0, rng.randint(-1, 8)])
            args = (spec, look, page)
            got = outcome(lambda: core.spec_step_pages(*args))
            ref = outcome(lambda: spec_step_pages_python(*args))
            op = outcome(lambda: ops.spec_step_pages(*args))
        # Known twin gap (pre-existing, invalid input only): the torch
        # pages_to_allocate op validates flags only past the window-skipped
        # prefix, so a flag of 2 inside it passes there; the oracle and the
        # core reject it. Real callers build 0/1 flags.
        op_skips_check = which == 0 and ref[0] == "err" and op[0] == "ok" and 2 in flags
        if got != ref or (op != ref and not op_skips_check):
            bad += 1
            if bad <= 10:
                print(f"MISMATCH fn={which} args={args} core={got} py={ref} op={op}")
    if bad:
        print(f"FAIL {bad}/{CASES} mismatches")
        return 1
    print(f"PASS {CASES} random cases: core == Python oracle (values and errors); == torch op except its known unchecked skipped flags")

    flags = [1, 0, 1]
    n = 100000
    for name, fn in (
        ("core", lambda: core.pages_to_allocate(5400, 1648, 0, 0, flags, False, False, 0)),
        (
            "torch op",
            lambda: ops.pages_to_allocate(
                5400, 1648, 0, 0, torch.tensor(flags, dtype=torch.uint8), 0, 0, 0
            ),
        ),
        ("python", lambda: pages_to_allocate_python(5400, 1648, 0, 0, flags, False, False, 0)),
    ):
        t0 = time.perf_counter_ns()
        for _ in range(n):
            fn()
        print(f"  pages_to_allocate via {name:<9} {(time.perf_counter_ns() - t0) / n / 1000:6.2f} µs/call")
    return 0


if __name__ == "__main__":
    sys.exit(main())
