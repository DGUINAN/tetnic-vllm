#!/usr/bin/env python3
"""Prefix-cache hash map + FA/mamba hit walk.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.core.prefix_cache_map import (
    MISS,
    PrefixHashMap,
    PrefixHashMapPython,
    cpp_prefix_cache_available,
    longest_fa_python,
    longest_mamba_python,
    longest_swa_python,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _h(i: int) -> bytes:
    return bytes([i & 0xFF, (i >> 8) & 0xFF, 0xAB, 0xCD])


def main() -> int:
    os.environ.setdefault("VLLM_PREFIX_CACHE_CHECK", "1")
    py = PrefixHashMapPython(null_id=0)
    try:
        py.insert(_h(1), 0, 0)
        return _fail("python insert null 0 should raise")
    except RuntimeError as e:
        if "null block" not in str(e):
            return _fail(str(e))
    print("PASS python null 0 is not a prefix-cache hit")

    py.insert(_h(1), 0, 7)
    py.insert(_h(1), 0, 8)
    if py.get(_h(1), 0) != 7:
        return _fail("first id wins")
    if py.get(_h(1), 1) != MISS:
        return _fail("other group must miss")
    if not py.contain(_h(1), 0, 8) or py.contain(_h(1), 0, 9):
        return _fail("contain")
    if not py.pop(_h(1), 0, 7) or py.get(_h(1), 0) != 8:
        return _fail("pop first leaves second")
    print("PASS python map first-id / group / pop")

    # FA chain: hashes 0,1,2 → ids 2,3,4. Miss at 1 stops.
    chain = PrefixHashMapPython(null_id=0)
    chain.insert(_h(0), 0, 2)
    chain.insert(_h(1), 0, 3)
    chain.insert(_h(2), 0, 4)
    hs = [_h(0), _h(1), _h(2)]
    ids, hit = longest_fa_python(chain, hs, [0], 16, 16, 48, False)
    if ids != [[2], [3], [4]] or hit != 48:
        return _fail(f"FA full chain {ids} {hit}")
    broken = PrefixHashMapPython(null_id=0)
    broken.insert(_h(0), 0, 2)
    broken.insert(_h(2), 0, 4)
    ids, hit = longest_fa_python(broken, hs, [0], 16, 16, 48, False)
    if ids != [[2]] or hit != 16:
        return _fail(f"FA miss stops chain {ids} {hit}")
    print("PASS python FA chained miss stops")

    # Cover leftover: page=16, alignment=16, T=20 → 1 full page (prefix).
    ids, hit = longest_fa_python(chain, hs, [0], 16, 16, 20, False)
    if ids != [[2]] or hit != 16:
        return _fail(f"FA leftover T=20 {ids} {hit}")
    print("PASS python FA leftover tokens are not a full page")

    # Fine-grained: page=32, align=16, hashes at 16. T=20 → one partial page.
    fine = PrefixHashMapPython(null_id=0)
    fine.insert(_h(0), 0, 11)
    ids, hit = longest_fa_python(fine, [_h(0), _h(1)], [0], 32, 16, 20, False)
    if ids != [[11]] or hit != 16:
        return _fail(f"FA fine T=20 {ids} {hit}")
    print("PASS python FA fine-grained partial page")

    # Mamba: leftover T=32 page=1568 is not a checkpoint.
    mb = PrefixHashMapPython(null_id=0)
    mb.insert(_h(0), 1, 9)
    ids, hit = longest_mamba_python(mb, [_h(0)], [1], 1568, 1568, 32)
    if ids != [] or hit != 0:
        return _fail(f"mamba T=32 {ids} {hit}")
    ids, hit = longest_mamba_python(mb, [_h(0)], [1], 1568, 1568, 1568)
    if ids != [[9]] or hit != 1568:
        return _fail(f"mamba T=1568 {ids} {hit}")
    mb.insert(_h(1), 1, 10)
    ids, hit = longest_mamba_python(mb, [_h(0), _h(1)], [1], 1568, 1568, 3136)
    if ids != [[0], [10]] or hit != 3136:
        return _fail(f"mamba rightmost + pad {ids} {hit}")
    print("PASS python mamba leftover / checkpoint / null pad")

    # Fine-grained mamba: hash-unit stride, checkpoint at page fine_idx//scale.
    fm = PrefixHashMapPython(null_id=0)
    fm.insert(_h(0), 0, 5)
    fm.insert(_h(2), 0, 6)
    ids, hit = longest_mamba_python(
        fm, [_h(0), _h(1), _h(2)], [0], 32, 16, 48, hash_stride=16
    )
    if ids != [[0], [6]] or hit != 48:
        return _fail(f"fine mamba {ids} {hit}")
    ids, hit = longest_mamba_python(
        fm, [_h(0), _h(1), _h(2)], [0], 32, 16, 16, hash_stride=16
    )
    if ids != [[5]] or hit != 16:
        return _fail(f"fine mamba T=16 {ids} {hit}")
    print("PASS python fine-grained mamba")

    # SWA: need = cdiv(window-1, page). window=33 page=16 → 2.
    sw = PrefixHashMapPython(null_id=0)
    for i, bid in enumerate((2, 3, 4, 5)):
        sw.insert(_h(i), 0, bid)
    hs4 = [_h(0), _h(1), _h(2), _h(3)]
    ids, hit = longest_swa_python(sw, hs4, [0], 16, 16, 64, 33, False)
    # Window is pages 2-3; pages left of it are never attended: null, not
    # pinned (2026-09-24: the old left fill pinned out-of-window blocks).
    if ids != [[0], [0], [4], [5]] or hit != 64:
        return _fail(f"SWA all-hit {ids} {hit}")
    hole = PrefixHashMapPython(null_id=0)
    hole.insert(_h(0), 0, 2)
    hole.insert(_h(2), 0, 4)
    hole.insert(_h(3), 0, 5)
    ids, hit = longest_swa_python(hole, hs4, [0], 16, 16, 64, 33, False)
    if ids != [[0], [0], [4], [5]] or hit != 64:
        return _fail(f"SWA left of window stays null {ids} {hit}")
    gap = PrefixHashMapPython(null_id=0)
    gap.insert(_h(0), 0, 2)
    gap.insert(_h(1), 0, 3)
    gap.insert(_h(3), 0, 5)
    ids, hit = longest_swa_python(gap, hs4, [0], 16, 16, 64, 33, False)
    # HIT HIT MISS HIT, need=2: match at i=0, keep [h0,h1]
    if ids != [[2], [3]] or hit != 32:
        return _fail(f"SWA prefix run {ids} {hit}")
    ids, hit = longest_swa_python(sw, hs4, [0], 16, 16, 20, 33, False)
    if ids != [[2]] or hit != 16:
        return _fail(f"SWA leftover T=20 {ids} {hit}")
    print("PASS python SWA window / prefix-run / leftover")

    if not cpp_prefix_cache_available():
        return _fail("C++ prefix cache sidecar not loaded")
    print("PASS C++ sidecar loaded")

    both = PrefixHashMap(null_id=0)
    try:
        both.insert(_h(1), 0, 0)
        return _fail("cpp insert null 0 should raise")
    except RuntimeError as e:
        if "null block" not in str(e):
            return _fail(str(e))
    both.insert(_h(0), 0, 2)
    both.insert(_h(1), 0, 3)
    both.insert(_h(2), 0, 4)
    ids, hit = both.longest_fa(hs, [0], 16, 16, 48, False)
    if ids != [[2], [3], [4]] or hit != 48:
        return _fail(f"cpp FA chain {ids} {hit}")
    ids, hit = both.longest_fa(hs, [0], 16, 16, 20, False)
    if ids != [[2]] or hit != 16:
        return _fail(f"cpp FA T=20 {ids} {hit}")
    mb2 = PrefixHashMap(null_id=0)
    mb2.insert(_h(0), 1, 9)
    mb2.insert(_h(1), 1, 10)
    ids, hit = mb2.longest_mamba([_h(0), _h(1)], [1], 1568, 1568, 32)
    if ids != [] or hit != 0:
        return _fail(f"cpp mamba T=32 {ids} {hit}")
    ids, hit = mb2.longest_mamba([_h(0), _h(1)], [1], 1568, 1568, 3136)
    if ids != [[0], [10]] or hit != 3136:
        return _fail(f"cpp mamba pad {ids} {hit}")
    print("PASS C++ vs oracle FA + mamba")
    ids, hit = mb2.longest_mamba(
        [_h(0), _h(1), _h(2)], [1], 32, 16, 48, hash_stride=16
    )
    if ids != [[10]] or hit != 32:
        return _fail(f"cpp fine mamba {ids} {hit}")
    swc = PrefixHashMap(null_id=0)
    for i, bid in enumerate((2, 3, 4, 5)):
        swc.insert(_h(i), 0, bid)
    ids, hit = swc.longest_swa(hs4, [0], 16, 16, 64, 33, False)
    if ids != [[0], [0], [4], [5]] or hit != 64:
        return _fail(f"cpp SWA {ids} {hit}")
    print("PASS C++ fine mamba + SWA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
