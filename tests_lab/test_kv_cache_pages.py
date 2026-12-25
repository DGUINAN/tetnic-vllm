#!/usr/bin/env python3
"""Per-group page counts: hybrid FA vs mamba, null 0 is not a hit.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

import torch

from vllm.v1.core.kv_cache_pages import (
    clip_cover_hit_counts,
    clip_cover_hit_counts_python,
    clip_prefix_hit_counts,
    clip_prefix_hit_counts_python,
    cpp_kv_cache_pages_available,
    full_pages,
    full_pages_by_group,
    can_allocate_pages,
    can_allocate_pages_python,
    grouped_verify_tile_plan,
    grouped_verify_tile_plan_python,
    hybrid_group_pattern,
    hybrid_group_pattern_python,
    hybrid_unify_max_page,
    hybrid_unify_max_page_python,
    plan_page_class_pools,
    plan_page_class_pools_python,
    eagle_group_flags,
    eagle_group_flags_python,
    eagle_group_ids_fallback,
    eagle_group_ids_fallback_python,
    eagle_drop_mamba_checkpoint,
    eagle_drop_mamba_checkpoint_python,
    dflash2_gdn_chain_parent_ids,
    dflash2_gdn_chain_parent_ids_python,
    gdn_common_spec_plan,
    gdn_common_spec_plan_from_tensors,
    gdn_common_spec_plan_python,
    need_pages,
    need_pages_by_group,
    pages_to_allocate,
    pages_to_allocate_python,
    rswa_gap_blocks,
    rswa_gap_blocks_python,
    spec_step_pages,
    spec_step_pages_python,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    os.environ.setdefault("VLLM_KV_CACHE_PAGES_CHECK", "1")
    try:
        if full_pages(1568, 16) != 98 or full_pages(1568, 1568) != 1:
            return _fail("full_pages hybrid 1568")
        if full_pages(32, 16) != 2 or full_pages(32, 1568) != 0:
            return _fail("full_pages T=32 mamba 0 (Python used to assert T%1568==0)")
        if full_pages(20, 16) != 1:
            return _fail("full_pages leftover is not a hit")
        if need_pages(20, 16) != 2:
            return _fail("need_pages partial last page")
        if need_pages(0, 16) != 0 or full_pages(0, 16) != 0:
            return _fail("zero tokens")
        print("PASS full_pages / need_pages (hybrid 16 vs 1568, leftover, zero)")

        # FA must cover; mamba may be short.
        fa = [7, 2, 5, 9]
        mamba = [11]
        counts = clip_prefix_hit_counts_python(
            32, [16, 1568], [fa, mamba], [False, True]
        )
        if counts != [2, 0]:
            return _fail(f"T=32 clip {counts} want [2, 0]")
        counts = clip_prefix_hit_counts_python(
            1568, [16, 1568], [list(range(100, 198)), [11]], [False, True]
        )
        if counts != [98, 1]:
            return _fail(f"T=1568 clip {counts} want [98, 1]")
        print("PASS python clip hybrid T=32 and T=1568")

        try:
            clip_prefix_hit_counts_python(32, [16], [[7]], [False])
            return _fail("FA short should raise")
        except IndexError as e:
            if "prefix shorter" not in str(e):
                return _fail(str(e))
        print("PASS FA prefix shorter than tokens raises")

        try:
            clip_prefix_hit_counts_python(16, [16], [[0]], [False])
            return _fail("null id 0 should raise")
        except RuntimeError as e:
            if "null block" not in str(e):
                return _fail(str(e))
        print("PASS null block 0 is not a prefix-cache hit")

        # Mamba/SWA null pads are structure. T=4 page=4 keeps the pad.
        counts = clip_prefix_hit_counts_python(4, [4], [[0]], [True])
        if counts != [1]:
            return _fail(f"mamba null pad clip {counts} want [1]")
        print("PASS mamba null pad is kept (not a FA illegal hit)")

        # Cover vs prefix: leftover tokens occupy a dest slot only for cover.
        if clip_prefix_hit_counts_python(20, [16], [[7, 2]], [False]) != [1]:
            return _fail("prefix T=20 page=16 should keep 1")
        if clip_cover_hit_counts_python(20, [16], [[7, 2]], [False]) != [2]:
            return _fail("cover T=20 page=16 should keep 2")
        if clip_cover_hit_counts_python(
            32, [16, 1568], [[7, 2, 5], [11]], [False, True]
        ) != [2, 1]:
            return _fail("cover hybrid T=32 want [2, 1] (prefix is [2, 0])")
        print("PASS cover vs prefix (T=20 leftover, hybrid T=32)")

        try:
            clip_cover_hit_counts_python(20, [16], [[7]], [False])
            return _fail("FA cover short should raise")
        except IndexError as e:
            if "cover shorter" not in str(e):
                return _fail(str(e))
        print("PASS FA cover short raises (silent [:cdiv] was dest[0] class)")

        try:
            full_pages(1, 0)
            return _fail("page 0 should raise")
        except ValueError:
            pass
        print("PASS page length > 0")

        # Admission: cover T minus held, plus free prefix hits, plus CoW.
        if pages_to_allocate_python(32, 16, 0, 0, [], False, True) != 2:
            return _fail("running T=32 page=16 have=0 → 2")
        if pages_to_allocate_python(32, 16, 2, 0, [], False, True) != 0:
            return _fail("running already covered")
        if pages_to_allocate_python(20, 16, 0, 0, [1, 0], True, False) != 2:
            return _fail("waiting T=20: need 2, have 0, computed 2, CoW +1, evict 1 after skip0")
        # T=20 need=2, computed=2, have=0 → neu=max(2-max(0,2),0)=0, partial +1, evictable[0:]=1+0 → 2
        if pages_to_allocate_python(1852, 1568, 0, 0, [1], False, False) != 2:
            return _fail("hybrid page 1568 T=1852: need 2, computed 1 free, neu=1 + evict 1")
        if pages_to_allocate_python(32, 16, 0, 16, [1, 1], False, False) != 1:
            return _fail("SWA skip one page: skip_blocks=1, skipped_new=1, evict only tail")
        try:
            pages_to_allocate_python(16, 16, 0, 0, [1], False, True)
            return _fail("running + prefix hit should raise")
        except ValueError:
            pass
        if pages_to_allocate_python(64, 16, 0, 0, [], False, True, admission_cap=3) != 3:
            return _fail("admission cap 3 on need=4")
        if pages_to_allocate_python(32, 16, 0, 0, [], False, True, admission_cap=0) != 2:
            return _fail("cap 0 means no cap")
        # Issue #1699: the admission cap must bind only the *additional*
        # free-pool demand, after hits/skips/evictable pages are accounted
        # for. Capping `need` first erases the reservation after a long
        # prefix hit (below: 60 shared hits, cap smaller than the hit
        # length still leaves 4 fresh blocks to take).
        if pages_to_allocate_python(1024, 16, 0, 0, [0] * 60, False, False, admission_cap=8) != 4:
            return _fail("long shared hit + cap 8: 64 - 60 hits = 4 fresh blocks")
        if pages_to_allocate_python(1024, 16, 60, 0, [], False, True, admission_cap=5) != 4:
            return _fail("running: 64 - 60 held, then cap 5 binds the extra only")
        # Recyclable tail: cap first shrinks by blocks held exclusively
        # (ref_cnt == 1), because sliding past them refills the free pool.
        if pages_to_allocate_python(
            1024, 16, 0, 0, [0] * 60, False, False, admission_cap=3, recyclable=2
        ) != 1:
            return _fail("cap 3, recyclable 2 → effective cap 1 over additional 4")
        if pages_to_allocate_python(
            1024, 16, 0, 0, [0] * 60, False, False, admission_cap=3
        ) != 3:
            return _fail("cap 3, no recyclable → additional 4 capped to 3")
        if pages_to_allocate_python(
            1024, 16, 0, 0, [0] * 60, False, False, admission_cap=1, recyclable=5
        ) != 0:
            return _fail("recyclable >= cap floors the cap at 0")
        try:
            pages_to_allocate_python(1024, 16, 0, 0, [], False, True, recyclable=-1)
            return _fail("negative recyclable should raise")
        except ValueError:
            pass
        print("PASS pages_to_allocate oracle (running, leftover CoW, 1568, SWA skip, cap)")
    except AssertionError as e:
        return _fail(str(e))

    if not cpp_kv_cache_pages_available():
        return _fail("C++ kv_cache_pages sidecar not loaded")
    print("PASS C++ sidecar loaded")

    try:
        c = clip_prefix_hit_counts(32, [16, 1568], [[7, 2, 5], [11]], [False, True])
        if c != [2, 0]:
            return _fail(f"cpp T=32 {c}")
        c = clip_prefix_hit_counts(
            1568, [16, 1568], [list(range(200, 298)), [3]], [False, True]
        )
        if c != [98, 1]:
            return _fail(f"cpp T=1568 {c}")
        print("PASS C++ vs oracle hybrid clip")
        n = need_pages_by_group(20, [16, 1568])
        if n != [2, 1]:
            return _fail(f"need_pages_by_group {n}")
        f = full_pages_by_group(20, [16, 1568])
        if f != [1, 0]:
            return _fail(f"full_pages_by_group {f}")
        print("PASS C++ need vs full by group (20 tokens → cover 2,1 prefix 1,0)")
        c = clip_cover_hit_counts(20, [16], [[7, 2]], [False])
        if c != [2]:
            return _fail(f"cpp cover T=20 {c}")
        c = clip_cover_hit_counts(32, [16, 1568], [[7, 2, 5], [11]], [False, True])
        if c != [2, 1]:
            return _fail(f"cpp cover T=32 {c}")
        c = clip_prefix_hit_counts(4, [4], [[0]], [True])
        if c != [1]:
            return _fail(f"cpp mamba null pad {c}")
        print("PASS C++ cover + mamba null pad")
        try:
            clip_cover_hit_counts(20, [16], [[7]], [False])
            return _fail("cpp FA cover short should raise")
        except IndexError as e:
            if "cover shorter" not in str(e):
                return _fail(str(e))
        print("PASS C++ FA cover short CHECK")
        try:
            clip_prefix_hit_counts(16, [16], [[0]], [False])
            return _fail("cpp null 0 should raise")
        except Exception as e:
            if "null block" not in str(e):
                return _fail(str(e))
        print("PASS C++ null block 0 CHECK")
        if pages_to_allocate(32, 16, 0, 0, [], False, True) != 2:
            return _fail("cpp running T=32")
        if pages_to_allocate(20, 16, 0, 0, [1, 0], True, False) != 2:
            return _fail("cpp leftover CoW+evict")
        if pages_to_allocate(1852, 1568, 0, 0, [1], False, False) != 2:
            return _fail("cpp T=1852 page=1568")
        if pages_to_allocate(32, 16, 0, 16, [1, 1], False, False) != 1:
            return _fail("cpp SWA skip")
        if pages_to_allocate(64, 16, 0, 0, [], False, True, admission_cap=3) != 3:
            return _fail("cpp admission cap")
        # #1699: same cases through the dispatcher (kv_core / torch-op parity,
        # enforced by VLLM_KV_CACHE_PAGES_CHECK above).
        if pages_to_allocate(1024, 16, 0, 0, [0] * 60, False, False, admission_cap=8) != 4:
            return _fail("cpp long shared hit + cap 8 → 4")
        if pages_to_allocate(1024, 16, 60, 0, [], False, True, admission_cap=5) != 4:
            return _fail("cpp running cap after held subtraction")
        if pages_to_allocate(
            1024, 16, 0, 0, [0] * 60, False, False, admission_cap=3, recyclable=2
        ) != 1:
            return _fail("cpp recyclable cap")
        print("PASS C++ pages_to_allocate (incl. #1699 cap-after-subtraction)")
        if not can_allocate_pages_python(10, 4, 0, 0):
            return _fail("running: free 10 need 4")
        if can_allocate_pages_python(10, 8, 3, 0):
            return _fail("waiting: 8+3 watermark must refuse")
        if not can_allocate_pages_python(11, 8, 3, 0):
            return _fail("waiting: 8+3 with free 11")
        if can_allocate_pages_python(12, 8, 3, 2):
            return _fail("reserved 2: 12-2 < 8+3")
        if not can_allocate_pages(11, 8, 3, 0):
            return _fail("cpp waiting admit")
        if can_allocate_pages(12, 8, 3, 2):
            return _fail("cpp reserved refuse")
        print("PASS can_allocate_pages (watermark + reserved)")

        # Remaining cover cdiv: SWA window, R-SWA gap mix, HiSparse host pads.
        if need_pages(4 - 1, 4) != 1:
            return _fail("SWA window 4 page 4 covers 3 tokens → 1 page")
        if need_pages(8 - 1, 4) != 2:
            return _fail("SWA window 8 page 4 covers 7 tokens → 2 pages")
        # HiSparse host of leftover T=20 is cover 2, not prefix 1.
        if need_pages(20, 16) != 2 or full_pages(20, 16) != 1:
            return _fail("HiSparse host leftover must be cover")
        # Aligned import: prefix == cover.
        if full_pages(32, 16) != 2 or need_pages(32, 16) != 2:
            return _fail("HiSparse aligned import")
        first, last = rswa_gap_blocks_python(16, 28, 8, 4)
        if (first, last) != (4, 5):
            return _fail(f"rswa gap prompt=16 processed=28 want [4,5) got {[first, last]}")
        first, last = rswa_gap_blocks_python(16, 36, 8, 4)
        if (first, last) != (4, 7):
            return _fail(f"rswa gap processed=36 want [4,7) got {[first, last]}")
        # Partial prompt page: first is cover 2, not prefix 1.
        first, last = rswa_gap_blocks_python(17, 17, 4, 16)
        if first != 2:
            return _fail(f"rswa leftover prompt first={first} want 2 (cover)")
        if last != 1:
            return _fail(f"rswa leftover prompt last={last} want 1 (empty gap)")
        try:
            rswa_gap_blocks_python(16, 28, 0, 4)
            return _fail("rswa window 0 should raise")
        except ValueError:
            pass
        print("PASS remaining cover (SWA window, HiSparse leftover, R-SWA gap)")
        first, last = rswa_gap_blocks(16, 28, 8, 4)
        if (first, last) != (4, 5):
            return _fail(f"cpp rswa gap {first, last}")
        first, last = rswa_gap_blocks(17, 17, 4, 16)
        if (first, last) != (2, 1):
            return _fail(f"cpp rswa leftover prompt {first, last}")
        print("PASS C++ rswa_gap_blocks")

        # Spec step extra pages after async load. +1 is the sampled token.
        if spec_step_pages_python(0, 7, 16) != 0:
            return _fail("no spec → 0 even with lookahead")
        if spec_step_pages_python(7, 0, 16) != 1:
            return _fail("7 spec + sampled 1 = 8 tokens → 1 page of 16")
        if spec_step_pages_python(7, 0, 4) != 2:
            return _fail("8 tokens page 4 is cover 2, not prefix 2")
        if spec_step_pages_python(7, 1, 4) != 3:
            return _fail("1+7+1=9 page 4 → 3")
        try:
            spec_step_pages_python(-1, 0, 16)
            return _fail("negative spec should raise")
        except ValueError:
            pass
        print("PASS python spec_step_pages")
        if spec_step_pages(0, 7, 16) != 0:
            return _fail("cpp no spec")
        if spec_step_pages(7, 1, 4) != 3:
            return _fail("cpp 1+7+1 page 4")
        print("PASS C++ spec_step_pages")

        # Draft buckets must not set hybrid group_size (Cycle 8 LCM 3296).
        gs, ng = hybrid_group_pattern_python([16, 48, 5], [False, False, True])
        if gs != 16 or ng != [1, 3, 1]:
            return _fail(f"python hybrid 16/48+5draft {gs} {ng} want 16 [1,3,1]")
        gs, ng = hybrid_group_pattern_python([16, 16, 5], [False, False, True])
        if gs != 16 or ng != [1, 1, 1]:
            return _fail(f"python hybrid 16/16+5draft {gs} {ng}")
        gs, ng = hybrid_group_pattern_python([12, 13], [False, False])
        if gs != 13 or ng != [1, 1]:
            return _fail(f"python gpt-oss 12/13 {gs} {ng} want 13 [1,1]")
        print("PASS python hybrid_group_pattern")
        gs, ng = hybrid_group_pattern([16, 48, 5], [False, False, True])
        if gs != 16 or ng != [1, 3, 1]:
            return _fail(f"cpp hybrid 16/48+5draft {gs} {ng}")
        gs, ng = hybrid_group_pattern([12, 13], [False, False])
        if gs != 13 or ng != [1, 1]:
            return _fail(f"cpp gpt-oss 12/13 {gs} {ng}")
        print("PASS C++ hybrid_group_pattern")

        if hybrid_unify_max_page_python([100, 200, 400], [False, False, True]) != 200:
            return _fail("python unify max ignores draft 400")
        if hybrid_unify_max_page_python([1648, 1648, 3296], [False, False, True]) != 1648:
            return _fail("python unify max 1648 not 3296")
        if hybrid_unify_max_page([100, 200, 400], [False, False, True]) != 200:
            return _fail("cpp unify max ignores draft 400")
        if hybrid_unify_max_page([1648, 1648, 3296], [False, False, True]) != 1648:
            return _fail("cpp unify max 1648 not 3296")
        print("PASS hybrid_unify_max_page")

        # KV seat 2026-09-24: FA + 3 GDN share one pool; fp16 draft its own.
        # Per GPU, TP=2 Qwen3.8-27B-FP8 + DFlash2 n=7, block 1648.
        shared, draft = 16 * 1687552, 5 * 3375104
        prod = (
            [1687552, 1687552, 1687552, 1687552, 3375104],
            [shared, shared, shared, shared, draft],
            [9, 9, 9, 160, 13],
            [9, 9, 9, -1, 5],
        )
        gib = 1 << 30
        for fn in (plan_page_class_pools_python, plan_page_class_pools):
            bk, nb, bb, nd, over = fn(*prod, 4, int(7.5 * gib))
            if bk != [0, 0, 0, 0, 1] or bb != [shared, draft] or nd != [187, 13]:
                return _fail(f"{fn.__name__} classes {bk} {bb} {nd}")
            if nb != [285, 20] or over != 0:
                return _fail(f"{fn.__name__} 7.5 GiB pools {nb} over {over}")
            if (nb[0] - 160) // 27 < 3:
                return _fail("262k + 3 short chats must fit at 7.5 GiB")
            # Old 4.31 GiB budget: one max-len request still fits, but the
            # overshoot is reported, not hidden.
            bk, nb, bb, nd, over = fn(*prod, 4, int(4.31 * gib))
            if nb != [187, 20] or over <= 0:
                return _fail(f"{fn.__name__} 4.31 GiB {nb} over {over}")
            # Seats scale only the bounded draft pool.
            _, nb8, _, _, _ = fn(*prod, 8, int(7.5 * gib))
            if nb8[1] != 40 or nb8[0] >= 285:
                return _fail(f"{fn.__name__} seats 8 {nb8}")
        print("PASS plan_page_class_pools prod shape")
        import random

        rng = random.Random(1648)
        for _ in range(500):
            g = rng.randint(1, 6)
            keys = [rng.choice([1, 2, 3, -1, -2]) for _ in range(g)]
            gbytes = [rng.choice([0, rng.randint(1, 1 << 26)]) for _ in range(g)]
            need = [rng.randint(0, 300) for _ in range(g)]
            seat = [rng.choice([-1, rng.randint(0, 20)]) for _ in range(g)]
            args = (keys, gbytes, need, seat, rng.randint(1, 12),
                    rng.randint(0, 40 * gib))
            if plan_page_class_pools(*args) != plan_page_class_pools_python(*args):
                return _fail(f"plan_page_class_pools parity {args}")
        print("PASS plan_page_class_pools C++ parity x500")

        # Drafter groups: marker, never mamba. Cycle 7b prefix 0.
        flags = eagle_group_flags_python(
            [False, False, True], [False, True, False], [False, False, False],
            enabled=True, ds_v4_fallback=False,
        )
        if flags != [0, 0, 1]:
            return _fail(f"python eagle marker {flags} want [0,0,1]")
        flags = eagle_group_flags_python(
            [False, False, True], [False, True, False], [False, False, False],
            enabled=False, ds_v4_fallback=False,
        )
        if flags != [0, 0, 0]:
            return _fail(f"python eagle disabled {flags}")
        flags = eagle_group_flags_python(
            [False, False, False], [False, True, False], [False, False, True],
            enabled=True, ds_v4_fallback=True,
        )
        if flags != [0, 0, 1]:
            return _fail(f"python ds_v4 last layer {flags} want [0,0,1]")
        try:
            eagle_group_flags_python(
                [False, True], [False, True], [False, False],
                enabled=True, ds_v4_fallback=False,
            )
            return _fail("mamba+marker should raise")
        except ValueError:
            pass
        print("PASS python eagle_group_flags")
        flags = eagle_group_flags(
            [False, False, True], [False, True, False], [False, False, False],
            enabled=True, ds_v4_fallback=False,
        )
        if flags != [0, 0, 1]:
            return _fail(f"cpp eagle marker {flags}")
        flags = eagle_group_flags(
            [False, False, False], [False, True, False], [False, False, True],
            enabled=True, ds_v4_fallback=True,
        )
        if flags != [0, 0, 1]:
            return _fail(f"cpp ds_v4 last layer {flags}")
        try:
            eagle_group_flags(
                [False, True], [False, True], [False, False],
                enabled=True, ds_v4_fallback=False,
            )
            return _fail("cpp mamba+marker should raise")
        except (ValueError, RuntimeError):
            pass
        print("PASS C++ eagle_group_flags")

        fb = eagle_group_ids_fallback_python(
            [False, False, True], [False, True, False], use_eagle=True
        )
        if fb != [0, 0, 1]:
            return _fail(f"python fallback annotated {fb}")
        fb = eagle_group_ids_fallback_python(
            [False, False, False], [False, True, False], use_eagle=True
        )
        if fb != [1, 0, 1]:
            return _fail(f"python fallback unannotated {fb} want [1,0,1]")
        fb = eagle_group_ids_fallback_python(
            [False, False, False], [False, True, False], use_eagle=False
        )
        if fb != [0, 0, 0]:
            return _fail(f"python fallback disabled {fb}")
        try:
            eagle_group_ids_fallback_python(
                [False, True], [False, True], use_eagle=True
            )
            return _fail("fallback mamba eagle should raise")
        except ValueError:
            pass
        print("PASS python eagle_group_ids_fallback")
        fb = eagle_group_ids_fallback(
            [False, False, False], [False, True, False], use_eagle=True
        )
        if fb != [1, 0, 1]:
            return _fail(f"cpp fallback unannotated {fb}")
        print("PASS C++ eagle_group_ids_fallback")

        if eagle_drop_mamba_checkpoint_python(
            [False, False, True], [True, False, False]
        ):
            return _fail("draft SWA eagle must not drop mamba checkpoints")
        if not eagle_drop_mamba_checkpoint_python(
            [True, False], [True, False]
        ):
            return _fail("FA eagle should drop mamba checkpoints")
        if eagle_drop_mamba_checkpoint(
            [False, False, True], [True, False, False]
        ):
            return _fail("cpp draft SWA eagle must not drop mamba")
        if not eagle_drop_mamba_checkpoint([True, False], [True, False]):
            return _fail("cpp FA eagle should drop mamba")
        print("PASS eagle_drop_mamba_checkpoint")

        chain = dflash2_gdn_chain_parent_ids_python(2, 8)
        if chain != [[0, 0, 1, 2, 3, 4, 5, 6], [0, 0, 1, 2, 3, 4, 5, 6]]:
            return _fail(f"python chain parent {chain}")
        chain = dflash2_gdn_chain_parent_ids(1, 4)
        if chain != [[0, 0, 1, 2]]:
            return _fail(f"cpp chain parent {chain}")
        from vllm.v1.core.kv_cache_pages import dflash2_gdn_chain_parent_ids_tensor

        t = dflash2_gdn_chain_parent_ids_tensor(3, 4)
        if tuple(t.shape) != (3, 4) or t[0].tolist() != [0, 0, 1, 2]:
            return _fail(f"tensor chain {tuple(t.shape)} {t[0].tolist()}")
        if t[1].tolist() != t[0].tolist() or t[2].tolist() != t[0].tolist():
            return _fail("tensor chain rows must share one parent row")
        print("PASS dflash2_gdn_chain_parent_ids")

        # One GDN batch descriptor: spec vs non-spec once, 48 layers borrow it.
        mask, counts = gdn_common_spec_plan_python([7], [8], reclassify_mixed=True)
        if mask != [1] or counts[0] != 1 or counts[1] != 8:
            return _fail(f"python spec-only {mask} {counts}")
        mask, counts = gdn_common_spec_plan_python(
            [7, -1], [8, 1], reclassify_mixed=True
        )
        # mixed 1-token non-spec folds into prefill
        if mask != [1, 0] or counts != [1, 8, 1, 1, 0, 0]:
            return _fail(f"python mixed reclassify {mask} {counts}")
        mask, counts = gdn_common_spec_plan_python(
            [7, -1], [8, 1], reclassify_mixed=False
        )
        if counts != [1, 8, 0, 0, 1, 1]:
            return _fail(f"python mixed keep-decode {counts}")
        mask, counts = gdn_common_spec_plan([7], [8], reclassify_mixed=True)
        if mask != [1] or counts[0] != 1:
            return _fail(f"cpp spec-only {mask} {counts}")
        mask_t, counts_t = gdn_common_spec_plan_from_tensors(
            torch.tensor([7, -1], dtype=torch.int32),
            torch.tensor([8, 1], dtype=torch.int32),
            reclassify_mixed=True,
        )
        if mask_t.tolist() != [1, 0] or counts_t.tolist() != [1, 8, 1, 1, 0, 0]:
            return _fail(f"tensor mixed {mask_t.tolist()} {counts_t.tolist()}")
        print("PASS gdn_common_spec_plan")

        # TP=2 12/2 is two GQA tiles, not a reject. T=8 n=7+1.
        if grouped_verify_tile_plan_python([8], 12, 2) != 2:
            return _fail("python TP2 12/2 T=8 → 2 tiles")
        if grouped_verify_tile_plan_python([8, 8], 12, 2) != 4:
            return _fail("python two reqs TP2 → 4 tiles")
        try:
            grouped_verify_tile_plan_python([8], 12, 1)
            return _fail("12 Q / 1 KV is not 6:1")
        except ValueError:
            pass
        try:
            grouped_verify_tile_plan_python([32], 12, 2)
            return _fail("T=32 per req should raise")
        except ValueError:
            pass
        print("PASS python grouped_verify_tile_plan")
        if grouped_verify_tile_plan([8], 12, 2) != 2:
            return _fail("cpp TP2 12/2 T=8")
        if grouped_verify_tile_plan([8, 8], 6, 1) != 2:
            return _fail("cpp two reqs 6/1")
        print("PASS C++ grouped_verify_tile_plan")
    except AssertionError as e:
        return _fail(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
