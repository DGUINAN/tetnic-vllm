#!/usr/bin/env python3
"""Mamba align prefill clip: chunk ends on a cacheable boundary.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.core.sched.mamba_prefill import (
    cpp_mamba_prefill_available,
    mamba_align_pages_to_allocate,
    mamba_align_pages_to_allocate_python,
    mamba_align_warmup_pages,
    mamba_prefill_clip,
    mamba_prefill_clip_python,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _clip(**kwargs) -> int:
    return mamba_prefill_clip_python(**kwargs)


def main() -> int:
    os.environ.setdefault("VLLM_MAMBA_PREFILL_CHECK", "1")
    base = dict(
        start=0,
        num_new=2048,
        prefill_end=8192,
        num_tokens=8192,
        prompt_tokens=8192,
        block_size=1568,
        hash_block_size=16,
        eagle_drop=False,
        use_internal_checkpoint=False,
        max_prefill_tokens=2048,
        partial_tail_hit=False,
        fine_grained=False,
        junction=0,
    )
    try:
        if _clip(**{**base, "start": 8192, "num_new": 8}) != 8:
            return _fail("past prefill returns num_new")
        got = _clip(**base)
        if got != 1568:
            return _fail(f"first chunk 2048 of page 1568 should clip to 1568, got {got}")
        got = _clip(**{**base, "start": 1568})
        if got != 1568:
            return _fail(f"second page clip {got}")
        # Page wider than the token budget: mid-block start does not floor to 0.
        got = _clip(**{**base, "start": 100, "num_new": 500, "max_prefill_tokens": 1024})
        if got != 500:
            return _fail(f"wide-block mid start {got} want 500")
        # Last partial page is exempt from the alignment floor.
        got = _clip(
            **{
                **base,
                "start": 7840,
                "num_new": 352,
                "prefill_end": 8192,
                "num_tokens": 8192,
            }
        )
        if got != 352:
            return _fail(f"last partial page exempt {got}")
        # Mid-block before the last page still stops at the next boundary.
        got = _clip(
            **{
                **base,
                "start": 7000,
                "num_new": 1192,
                "prefill_end": 8192,
                "num_tokens": 8192,
            }
        )
        if got != 840:
            return _fail(f"mid-block last region {got} want 840")
        # Block wider than the token budget: sub-block advance, do not floor to 0.
        got = _clip(
            **{
                **base,
                "num_new": 1024,
                "max_prefill_tokens": 1024,
                "num_tokens": 5000,
                "prompt_tokens": 5000,
                "prefill_end": 5000,
            }
        )
        if got != 1024:
            return _fail(f"wide block sub-chunk {got} want 1024")
        # Sub-block junction is not a stop (state not separately cacheable).
        got = _clip(**{**base, "num_new": 4000, "max_prefill_tokens": 8192, "junction": 20})
        if got != 1568 * 2:
            return _fail(f"sub-block junction must not stop {got}")
        # Aligned junction inside the aligned chunk stops there.
        got = _clip(
            **{**base, "num_new": 4000, "max_prefill_tokens": 8192, "junction": 1568}
        )
        if got != 1568:
            return _fail(f"aligned junction {got}")
        # Chunk shorter than one page while the page still fits the
        # 8192 budget: must make progress (1Cat 777b7dfa). Old OR
        # `block_size <= max_prefill_tokens` returned 0.
        got = _clip(
            **{
                **base,
                "start": 0,
                "num_new": 400,
                "block_size": 1648,
                "max_prefill_tokens": 8192,
                "prefill_end": 8192,
                "num_tokens": 8192,
                "prompt_tokens": 8192,
            }
        )
        if got != 400:
            return _fail(f"short chunk under page must progress, got {got}")
        # Eagle drop: last cache backs off one block.
        got = _clip(
            **{
                **base,
                "block_size": 16,
                "num_new": 3200,
                "num_tokens": 3200,
                "prompt_tokens": 4000,
                "prefill_end": 4000,
                "max_prefill_tokens": 4096,
                "eagle_drop": True,
            }
        )
        if got != 3184:
            return _fail(f"eagle drop last_cache {got} want 3184")
        print("PASS python mamba_prefill_clip (1568 page, mid-block, last chunk, junction, eagle)")
    except AssertionError as e:
        return _fail(str(e))

    if not cpp_mamba_prefill_available():
        return _fail("C++ mamba_prefill_clip op not loaded")
    print("PASS C++ sidecar op loaded")

    try:
        if mamba_prefill_clip(**base) != 1568:
            return _fail("cpp first chunk")
        if mamba_prefill_clip(
            **{**base, "start": 7000, "num_new": 1192}
        ) != 840:
            return _fail("cpp mid-block last region")
        if mamba_prefill_clip(
            **{
                **base,
                "num_new": 1024,
                "max_prefill_tokens": 1024,
                "num_tokens": 5000,
                "prompt_tokens": 5000,
                "prefill_end": 5000,
            }
        ) != 1024:
            return _fail("cpp wide block")
        if mamba_prefill_clip(
            **{**base, "num_new": 4000, "max_prefill_tokens": 8192, "junction": 1568}
        ) != 1568:
            return _fail("cpp junction")
        if mamba_prefill_clip(
            **{
                **base,
                "start": 0,
                "num_new": 400,
                "block_size": 1648,
                "max_prefill_tokens": 8192,
                "prefill_end": 8192,
                "num_tokens": 8192,
                "prompt_tokens": 8192,
            }
        ) != 400:
            return _fail("cpp short chunk under page must progress")
        print("PASS C++ vs oracle mamba_prefill_clip")

        # Physical cap: 27B page 1568 must not admit cover(T) pages.
        if mamba_align_pages_to_allocate_python(
            1852, 1568, 0, 0, [], False, False, False
        ) != 1:
            return _fail("first alloc T=1852 cap 1 not cover 2")
        if mamba_align_pages_to_allocate_python(
            1852, 1568, 0, 0, [1], False, False, False
        ) != 2:
            return _fail("first alloc + one free prefix hit")
        if mamba_align_pages_to_allocate_python(
            3136, 1568, 1, 0, [], False, False, True
        ) != 1:
            return _fail("running next page cap 1")
        if mamba_align_pages_to_allocate_python(
            1852, 1568, 0, 7, [], False, False, False
        ) != 8:
            return _fail("first alloc + spec 7 → cap 1+7")
        if mamba_align_pages_to_allocate_python(
            1852, 1568, 1, 7, [], False, False, True
        ) != 1:
            return _fail("already allocated spec does not add")
        if mamba_align_pages_to_allocate_python(
            32, 1568, 0, 0, [], True, False, False
        ) != 2:
            return _fail("CoW + live state")
        print("PASS python mamba_align_pages_to_allocate")
        if mamba_align_pages_to_allocate(
            1852, 1568, 0, 0, [], False, False, False
        ) != 1:
            return _fail("cpp first alloc cap")
        if mamba_align_pages_to_allocate(
            1852, 1568, 0, 7, [], False, False, False
        ) != 8:
            return _fail("cpp spec cap")
        print("PASS C++ mamba_align_pages_to_allocate")

        # Warmup must match live physical cap, not cover(T)+spec.
        # T=32 page=16 spec=3: original cover+spec=5, cap=1+3=4.
        if mamba_align_warmup_pages(32, 16, 3) != 4:
            return _fail("warmup align T=32 spec=3 want 4 not cover 5")
        if mamba_align_warmup_pages(1852, 1568, 0) != 1:
            return _fail("warmup align 27B T=1852 want 1 not cover 2")
        if mamba_align_warmup_pages(1852, 1568, 7) != 8:
            return _fail("warmup align 27B spec 7 want 1+7")
        if mamba_align_warmup_pages(16, 16, 3) != 4:
            return _fail("one full page still 1+spec (test trajectory)")
        print("PASS mamba_align_warmup_pages (physical cap, not cover)")
    except AssertionError as e:
        return _fail(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
