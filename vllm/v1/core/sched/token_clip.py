# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-count clips for the scheduler.

- ``clip_prefill_lookahead``: never leave a prefill chunk so close to the
  prompt end that a multi-module MTP drafter falls back to sampled drafts
  and pollutes trailing KV. Either finish the prefill or leave
  ``lookahead`` tokens. No-op when lookahead is 0/1 (eagle-family).
- ``clip_scheduled_tokens``: never take more tokens this step than the
  token/input budget or the room left in ``max_model_len`` after computed
  and the sampled-token reserve. Python ``min()`` can go negative; that
  crashes the runner.
"""

from __future__ import annotations

import os

import torch

_CPP = None
_CPP_TRIED = False
# VLLM_TOKEN_CLIP_CHECK=1: compare every C++ result with the Python
# reference. Read once, with the C++ ops (these run per request per step).
_CHECK = False


def _ops():
    global _CPP, _CPP_TRIED, _CHECK
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    _CHECK = os.environ.get("VLLM_TOKEN_CLIP_CHECK", "0") == "1"
    if os.environ.get("VLLM_TOKEN_CLIP_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._kv_cache_pages_C  # noqa: F401

        _CPP = torch.ops.vllm_kv_cache
    except Exception:
        _CPP = None
    return _CPP


def clip_prefill_lookahead_python(
    num_tokens: int, computed: int, num_new: int, lookahead: int
) -> int:
    if min(num_tokens, computed, num_new, lookahead) < 0:
        raise ValueError("token counts must be >= 0")
    remaining = num_tokens - computed - num_new
    if 0 < remaining < lookahead:
        num_new -= lookahead - remaining
    return max(num_new, 0)


def clip_scheduled_tokens_python(
    remaining: int,
    token_budget: int,
    input_budget: int,
    draft_slots: int,
    computed: int,
    max_model_len: int,
    sampled_reserve: int,
    long_prefill_threshold: int = 0,
) -> int:
    """How many new tokens this request may take this step.

    Original intent: cap remaining by the step token budget, the input
    budget minus draft slots, the optional long-prefill threshold, and
    max_model_len minus computed minus the spec sampled-token reserve
    so the input position does not exceed the model length.

    New constraint: that last ``min()`` can go negative (computed already
    at max_model_len); a negative count crashes the runner. Return 0.
    ``long_prefill_threshold`` 0 means no cap.
    """
    if (
        min(
            remaining,
            token_budget,
            input_budget,
            draft_slots,
            computed,
            max_model_len,
            sampled_reserve,
            long_prefill_threshold,
        )
        < 0
    ):
        raise ValueError("token counts must be >= 0")
    n = remaining
    if 0 < long_prefill_threshold < n:
        n = long_prefill_threshold
    budget = token_budget
    input_room = input_budget - draft_slots
    if input_room < budget:
        budget = input_room
    if n > budget:
        n = budget
    table_room = max_model_len - computed - sampled_reserve
    if n > table_room:
        n = table_room
    return n if n > 0 else 0


def clip_scheduled_tokens(
    remaining: int,
    token_budget: int,
    input_budget: int,
    draft_slots: int,
    computed: int,
    max_model_len: int,
    sampled_reserve: int,
    long_prefill_threshold: int = 0,
) -> int:
    py_fn = lambda: clip_scheduled_tokens_python(
        remaining,
        token_budget,
        input_budget,
        draft_slots,
        computed,
        max_model_len,
        sampled_reserve,
        long_prefill_threshold,
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.clip_scheduled_tokens(
                int(remaining),
                int(token_budget),
                int(input_budget),
                int(draft_slots),
                int(computed),
                int(max_model_len),
                int(sampled_reserve),
                int(long_prefill_threshold),
            )
        )
    except AttributeError:
        return py_fn()
    if _CHECK:
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"clip_scheduled_tokens cpp={cpp} py={py}")
    return cpp


def draft_pad_python() -> int:
    """Unused/stale spec draft slots. Vocab 0 is live. Pad is -1."""
    pad = -1
    if pad == 0:
        raise RuntimeError("draft pad must not be vocab 0 (live token)")
    return pad


def draft_pad() -> int:
    py_fn = draft_pad_python
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(ops.draft_pad())
    except AttributeError:
        return py_fn()
    if _CHECK:
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"draft_pad cpp={cpp} py={py}")
    return cpp


def clip_prefill_lookahead(
    num_tokens: int, computed: int, num_new: int, lookahead: int
) -> int:
    py_fn = lambda: clip_prefill_lookahead_python(
        num_tokens, computed, num_new, lookahead
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.clip_prefill_lookahead(
                int(num_tokens), int(computed), int(num_new), int(lookahead)
            )
        )
    except AttributeError:
        return py_fn()
    if _CHECK:
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"clip_prefill_lookahead cpp={cpp} py={py}")
    return cpp
