# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""STORE admission: which GPU pages may be copied to CPU.

Intent: never store the sealed null, an unhashed U page, a copy already
in flight, or a hash already on CPU. Lazy Python skipped in-flight.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

_CPP = None
_CPP_TRIED = False

READY = 0
NULL_BLOCK = 1
NOT_HASHED = 2
IN_FLIGHT = 3
ALREADY_CACHED = 4


def _ops():
    global _CPP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    if os.environ.get("VLLM_STORE_ADMIT_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._store_admit_C  # noqa: F401

        _CPP = torch.ops.vllm_store_admit
    except Exception:
        _CPP = None
    return _CPP


def cpp_store_admit_available() -> bool:
    return _ops() is not None


def admit_store_python(
    ids: Sequence[int],
    is_null: Sequence[int],
    hashed: Sequence[int],
    already_cpu: Sequence[int],
    in_flight: Sequence[int],
    null_id: int,
    max_take: int,
    target_cover: int = 0,
) -> tuple[list[int], list[int]]:
    if max_take < 0 or target_cover < 0:
        raise ValueError("max_take/target_cover must be >= 0")
    n = len(ids)
    if not (n == len(is_null) == len(hashed) == len(already_cpu)):
        raise ValueError("ids/is_null/hashed/already_cpu length mismatch")
    flying = set(int(x) for x in in_flight)
    take: list[int] = []
    reasons: list[int] = [-1] * n
    for i, raw_id in enumerate(ids):
        if target_cover > 0 and i >= target_cover:
            break
        bid = int(raw_id)
        if bid == int(null_id) or int(is_null[i]) != 0:
            why = NULL_BLOCK
        elif int(hashed[i]) == 0:
            why = NOT_HASHED
        elif bid in flying:
            why = IN_FLIGHT
        elif int(already_cpu[i]) != 0:
            why = ALREADY_CACHED
        else:
            why = READY
        reasons[i] = why
        if why == READY and len(take) < max_take:
            if bid == int(null_id):
                raise RuntimeError(f"STORE of null block id {bid}")
            take.append(bid)
    return take, reasons


def admit_store(
    ids: Sequence[int],
    is_null: Sequence[int],
    hashed: Sequence[int],
    already_cpu: Sequence[int],
    in_flight: Sequence[int],
    null_id: int,
    max_take: int,
    target_cover: int = 0,
) -> tuple[list[int], list[int]]:
    py_fn = lambda: admit_store_python(
        ids, is_null, hashed, already_cpu, in_flight, null_id, max_take, target_cover
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    t_ids = torch.tensor([int(x) for x in ids], dtype=torch.int64)
    t_null = torch.tensor([1 if int(x) else 0 for x in is_null], dtype=torch.uint8)
    t_hash = torch.tensor([1 if int(x) else 0 for x in hashed], dtype=torch.uint8)
    t_cpu = torch.tensor([1 if int(x) else 0 for x in already_cpu], dtype=torch.uint8)
    t_fly = torch.tensor([int(x) for x in in_flight], dtype=torch.int64)
    take_t, why_t = ops.admit_store(
        t_ids, t_null, t_hash, t_cpu, t_fly, int(null_id), int(max_take), int(target_cover)
    )
    take = [int(x) for x in take_t.tolist()]
    reasons = [int(x) for x in why_t.tolist()]
    if os.environ.get("VLLM_STORE_ADMIT_CHECK", "0") == "1":
        py_take, py_why = py_fn()
        if take != py_take or reasons != py_why:
            raise RuntimeError(
                f"admit_store desync cpp=({take},{reasons}) py=({py_take},{py_why})"
            )
    return take, reasons
