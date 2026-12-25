#!/usr/bin/env python3
"""S6 quiet decode steps: check-mode sweep + planted mutations.

Drives the prod-shaped hybrid bench (tests_lab/bench_kv_core_hybrid.py) with
VLLM_KV_CORE_QUIET_CHECK=1, which runs the full path after every quiet
verdict and raises if any KV state moved. Sweeps prompt lengths (page
aligned, prompt-tail on a page multiple, alloc/cache in one step or in two),
retention 1648 / 0, and with / without GDN groups. Then plants mutations
(every step / every skip claimed quiet) that the check must catch.
C++ condition mutations (one rebuild each) are recorded in
progress-reports/2026-10-17-s6-quiet-decode.md.

CPU only. Does not touch production. Run: python tests_lab/test_kv_core_quiet.py
"""

from __future__ import annotations

import importlib
import itertools
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["VLLM_KV_CORE_TABLES"] = "1"
os.environ["VLLM_KV_CORE_QUIET_CHECK"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402
from vllm.v1.core.kv_core_quiet import QuietStepError  # noqa: E402

PROMPTS = (5400, 5404, 4944, 4945, 4960, 4961, 3297)
STEPS = int(os.environ.get("STEPS", "600"))


def load_bench(prompt: int, retention: int, gdn: int):
    os.environ.update(
        PROMPT=str(prompt), RETENTION=str(retention), GDN=str(gdn), SEQS="4"
    )
    import bench_kv_core_hybrid

    return importlib.reload(bench_kv_core_hybrid)


def run(bench, mutate=None) -> tuple[int, int]:
    manager = bench.build(True, True)
    assert manager._quiet is not None, "quiet path not attached"
    if mutate is not None:
        mutate(manager._quiet)
    reqs = bench.make_reqs()
    bench.admit(manager, reqs)
    bench.decode(manager, reqs, STEPS)
    for req in reqs:
        manager.free(req)
    return manager._quiet.num_quiet, len(reqs) * STEPS


def always_quiet_step(q) -> None:
    q.t = _Forced(q.t, quiet=True)


def always_quiet_skip(q) -> None:
    q.t = _Forced(q.t, skip_quiet=True)


class _Forced:
    def __init__(self, t, **forced) -> None:
        self._t, self._forced = t, forced

    def __getattr__(self, name):
        if name in self._forced:
            return lambda *a, **k: self._forced[name]
        return getattr(self._t, name)


def main() -> int:
    init_none_hash(sha256)
    failures = 0
    for prompt, retention, gdn in itertools.product(PROMPTS, (1648, 0), (3, 0)):
        bench = load_bench(prompt, retention, gdn)
        try:
            quiet, total = run(bench)
            print(
                f"ok   prompt {prompt} retention {retention} gdn {gdn}: "
                f"quiet {quiet}/{total} ({100 * quiet / total:.1f}%)"
            )
        except QuietStepError as e:
            failures += 1
            print(f"FAIL prompt {prompt} retention {retention} gdn {gdn}: {e}")
    bench = load_bench(5404, 1648, 3)
    for name, mutate in (
        ("every step quiet", always_quiet_step),
        ("every skip quiet", always_quiet_skip),
    ):
        try:
            run(bench, mutate)
            failures += 1
            print(f"FAIL mutation not caught: {name}")
        except QuietStepError:
            print(f"ok   mutation caught: {name}")
    print("PASS" if failures == 0 else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
