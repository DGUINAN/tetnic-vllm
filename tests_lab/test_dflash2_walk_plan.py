#!/usr/bin/env python3
"""DFlash2 SM70 selector-walk split: n=7 fused walk drops the 7th store.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.worker.gpu.spec_decode.dflash2.walk_plan import (
    dflash2_query_plan,
    dflash2_query_plan_python,
    dflash2_selector_walk_plan,
    dflash2_selector_walk_plan_python,
    dflash_sm70_scales,
    dflash_sm70_scales_python,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    os.environ.setdefault("VLLM_KV_CACHE_PAGES_CHECK", "1")
    try:
        if dflash2_selector_walk_plan_python(7, True) != (6, 1):
            return _fail("SM70 n=7 must walk 6 then tail 1")
        if dflash2_selector_walk_plan_python(7, False) != (7, 0):
            return _fail("non-SM70 n=7 is one fused walk")
        if dflash2_selector_walk_plan_python(1, True) != (1, 0):
            return _fail("n=1 has no tail")
        try:
            dflash2_selector_walk_plan_python(0, True)
            return _fail("num_steps 0 should raise")
        except ValueError:
            pass
        print("PASS python dflash2_selector_walk_plan")
        if dflash2_selector_walk_plan(7, True) != (6, 1):
            return _fail("cpp SM70 n=7")
        if dflash2_selector_walk_plan(7, False) != (7, 0):
            return _fail("cpp non-SM70 n=7")
        if dflash2_selector_walk_plan(1, True) != (1, 0):
            return _fail("cpp n=1")
        print("PASS C++ dflash2_selector_walk_plan")
        if dflash2_query_plan_python(7) != (8, 1):
            return _fail("query is 1+7, sample_start 1")
        try:
            dflash2_query_plan_python(0)
            return _fail("num_spec 0 should raise")
        except ValueError:
            pass
        if dflash2_query_plan(7) != (8, 1):
            return _fail("cpp query plan n=7")
        print("PASS dflash2_query_plan")
        if dflash_sm70_scales_python() != (32, 256):
            return _fail("python SM70 scales")
        if dflash_sm70_scales() != (32, 256):
            return _fail("cpp SM70 scales")
        print("PASS dflash_sm70_scales")
    except Exception as e:
        return _fail(f"exception {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
