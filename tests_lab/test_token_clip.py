#!/usr/bin/env python3
"""Prefill lookahead clip: don't leave a stub that pollutes MTP KV.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.core.sched.token_clip import (
    clip_prefill_lookahead,
    clip_prefill_lookahead_python,
    clip_scheduled_tokens,
    clip_scheduled_tokens_python,
    draft_pad,
    draft_pad_python,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    os.environ.setdefault("VLLM_TOKEN_CLIP_CHECK", "1")
    try:
        if clip_prefill_lookahead_python(100, 80, 20, 7) != 20:
            return _fail("exact finish is fine")
        if clip_prefill_lookahead_python(100, 80, 15, 7) != 13:
            return _fail("remaining 5 < lookahead 7 → shrink by 2")
        if clip_prefill_lookahead_python(100, 93, 4, 7) != 0:
            return _fail("cannot leave lookahead; drop the stub")
        if clip_prefill_lookahead_python(100, 80, 20, 1) != 20:
            return _fail("eagle lookahead 1 is a no-op on a finish")
        if clip_prefill_lookahead_python(100, 0, 50, 0) != 50:
            return _fail("lookahead 0 is a no-op")
        print("PASS python clip_prefill_lookahead")
        if clip_prefill_lookahead(100, 80, 15, 7) != 13:
            return _fail("cpp shrink")
        if clip_prefill_lookahead(100, 93, 4, 7) != 0:
            return _fail("cpp drop stub")
        print("PASS C++ clip_prefill_lookahead")

        # Token budget + table room. Negative Python min() was runner-crash.
        if clip_scheduled_tokens_python(50, 8192, 8192, 0, 0, 262144, 0, 0) != 50:
            return _fail("fits remaining")
        if clip_scheduled_tokens_python(50, 16, 8192, 0, 0, 262144, 0, 0) != 16:
            return _fail("token_budget 16")
        if clip_scheduled_tokens_python(50, 8192, 20, 4, 0, 262144, 0, 0) != 16:
            return _fail("input_budget 20 - draft 4")
        if clip_scheduled_tokens_python(50, 8192, 4, 4, 0, 262144, 0, 0) != 0:
            return _fail("input_budget == draft_slots → 0 (Python min went 0/neg)")
        if clip_scheduled_tokens_python(50, 8192, 3, 4, 0, 262144, 0, 0) != 0:
            return _fail("draft_slots > input_budget must not go negative")
        if clip_scheduled_tokens_python(50, 8192, 8192, 0, 0, 262144, 0, 16) != 16:
            return _fail("long_prefill threshold")
        if clip_scheduled_tokens_python(50, 8192, 8192, 0, 0, 262144, 0, 0) != 50:
            return _fail("threshold 0 is no cap")
        # computed=30, max=32, sampled=1 → table room 1
        if clip_scheduled_tokens_python(8, 8192, 8192, 0, 30, 32, 1, 0) != 1:
            return _fail("table room 32-30-1 = 1")
        # computed already at max_model_len: Python min() is negative
        if clip_scheduled_tokens_python(8, 8192, 8192, 0, 32, 32, 1, 0) != 0:
            return _fail("past max_model_len must be 0 not negative")
        try:
            clip_scheduled_tokens_python(-1, 8, 8, 0, 0, 8, 0, 0)
            return _fail("negative remaining should raise")
        except ValueError:
            pass
        print("PASS python clip_scheduled_tokens")
        if clip_scheduled_tokens(50, 16, 8192, 0, 0, 262144, 0, 0) != 16:
            return _fail("cpp token_budget")
        if clip_scheduled_tokens(8, 8192, 8192, 0, 32, 32, 1, 0) != 0:
            return _fail("cpp past max_model_len")
        if clip_scheduled_tokens(8, 8192, 8192, 0, 30, 32, 1, 0) != 1:
            return _fail("cpp table room")
        print("PASS C++ clip_scheduled_tokens")

        if draft_pad_python() != -1:
            return _fail("python draft pad is -1")
        if draft_pad() != -1:
            return _fail("cpp draft pad is -1")
        print("PASS draft_pad (vocab 0 is live)")
    except AssertionError as e:
        return _fail(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
