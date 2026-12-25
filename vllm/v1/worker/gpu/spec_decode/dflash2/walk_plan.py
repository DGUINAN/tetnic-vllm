# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 selector-walk split on SM70.

From: ``vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py``
  ``_requires_sm70_tail`` / ``_sample_path`` (1Cat).

The n=7 walk is a dependent tree: step k uses the index chosen at k-1.
On SM70, Triton can drop the seventh store of a fully unrolled walk
during CUDA-graph replay. Walk ``n-1`` fused, then a one-slot tail.

This is not padding draft head_dim 128 into the target 256 kernel.
"""

from __future__ import annotations

import os

import torch

_CPP = None
_CPP_TRIED = False


def _ops():
    global _CPP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    if os.environ.get("VLLM_KV_CACHE_PAGES_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._kv_cache_pages_C  # noqa: F401

        _CPP = torch.ops.vllm_kv_cache
    except Exception:
        _CPP = None
    return _CPP


def dflash2_selector_walk_plan_python(num_steps: int, sm70: bool) -> tuple[int, int]:
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if sm70 and num_steps > 1:
        return num_steps - 1, 1
    return num_steps, 0


def dflash2_selector_walk_plan(num_steps: int, sm70: bool) -> tuple[int, int]:
    py_fn = lambda: dflash2_selector_walk_plan_python(int(num_steps), bool(sm70))
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        walk, tail = ops.dflash2_selector_walk_plan(int(num_steps), 1 if sm70 else 0)
        cpp = int(walk), int(tail)
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"dflash2_selector_walk_plan cpp={cpp} py={py}")
    return cpp


def dflash2_query_plan_python(num_spec: int) -> tuple[int, int]:
    if num_spec < 1:
        raise ValueError(f"num_spec must be >= 1, got {num_spec}")
    return 1 + num_spec, 1


def dflash2_query_plan(num_spec: int) -> tuple[int, int]:
    py_fn = lambda: dflash2_query_plan_python(int(num_spec))
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        nq, start = ops.dflash2_query_plan(int(num_spec))
        cpp = int(nq), int(start)
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"dflash2_query_plan cpp={cpp} py={py}")
    return cpp


def dflash_sm70_scales_python() -> tuple[int, int]:
    return 32, 256


def dflash_sm70_scales() -> tuple[int, int]:
    py_fn = dflash_sm70_scales_python
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        g, w = ops.dflash_sm70_scales()
        cpp = int(g), int(w)
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"dflash_sm70_scales cpp={cpp} py={py}")
    if cpp[0] <= 1 or cpp[1] <= 1:
        raise RuntimeError(f"SM70 scales must be > 1, got {cpp}")
    return cpp
