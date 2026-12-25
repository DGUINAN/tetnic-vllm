#!/usr/bin/env python3
"""STORE admission: null / U / in-flight / already-on-CPU never copy.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.simple_kv_offload.store_admit import (
    ALREADY_CACHED,
    IN_FLIGHT,
    NOT_HASHED,
    NULL_BLOCK,
    READY,
    admit_store,
    admit_store_python,
    cpp_store_admit_available,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    os.environ.setdefault("VLLM_STORE_ADMIT_CHECK", "1")
    take, why = admit_store_python(
        [1, 0, 2, 3, 4, 5],
        [0, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 1, 1],
        [0, 0, 0, 0, 1, 0],
        [5],
        null_id=0,
        max_take=8,
        target_cover=0,
    )
    if take != [1]:
        return _fail(f"take {take} want [1] (2 null, 0 sealed, 3 U, 4 cached, 5 inflight)")
    if why != [READY, NULL_BLOCK, NULL_BLOCK, NOT_HASHED, ALREADY_CACHED, IN_FLIGHT]:
        return _fail(f"why {why}")
    print("PASS python admit: ready / sealed-null / is_null / U / cached / in-flight")

    take, why = admit_store_python(
        [1, 2, 3],
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
        [],
        null_id=0,
        max_take=8,
        target_cover=2,
    )
    if take != [1, 2] or why[2] != -1:
        return _fail(f"cover cap {take} {why}")
    print("PASS python lazy cover cap (third candidate not visited)")

    take, _ = admit_store_python(
        [7, 8, 9],
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
        [],
        null_id=0,
        max_take=1,
        target_cover=0,
    )
    if take != [7]:
        return _fail(f"max_take {take}")
    print("PASS python max_take")

    if not cpp_store_admit_available():
        return _fail("C++ store_admit sidecar not loaded")
    print("PASS C++ sidecar loaded")

    take, why = admit_store(
        [1, 0, 2, 3, 4, 5],
        [0, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 1, 1],
        [0, 0, 0, 0, 1, 0],
        [5],
        null_id=0,
        max_take=8,
        target_cover=0,
    )
    if take != [1] or why[1] != NULL_BLOCK or why[5] != IN_FLIGHT:
        return _fail(f"cpp admit {take} {why}")
    print("PASS C++ vs oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
