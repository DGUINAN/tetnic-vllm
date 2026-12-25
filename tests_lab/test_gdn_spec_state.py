#!/usr/bin/env python3
"""GDN spec-state / selector integers.

CPU only. Do not bounce production. From 1Cat
``build_gdn_spec_decode_state_contract`` / gather / select — the env-gated
asserts, not the 2508-line builder.
"""
from __future__ import annotations

import os

import torch

from vllm.v1.attention.backends.gdn_spec_state import (
    PAD_SLOT_ID,
    gdn_check_spec_state,
    gdn_check_spec_state_python,
    gdn_gather_state_block_ids,
    gdn_gather_state_block_ids_python,
    gdn_select_state_block_ids,
    gdn_select_state_block_ids_python,
    gdn_selected_state_ids,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _i32(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(list(rows), dtype=torch.int32)


def _i32_1d(vals: list[int]) -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.int32)


def main() -> int:
    os.environ.setdefault("VLLM_KV_CACHE_PAGES_CHECK", "1")
    try:
        table = _i32([1, 2, 3, 4, 5, 6, 7, 8])
        seq = _i32_1d([33])
        # (33-1)//16 = 2 → columns 2,3,4 → 3,4,5
        got = gdn_gather_state_block_ids_python(table, seq, 16, 3)
        if got.tolist() != [[3, 4, 5]]:
            return _fail(f"gather seq=33 page=16 width=3 got {got.tolist()}")
        got = gdn_gather_state_block_ids(table, seq, 16, 3)
        if got.tolist() != [[3, 4, 5]]:
            return _fail(f"cpp gather {got.tolist()}")
        print("PASS gather current page (seq=33, page=16, width=3)")

        try:
            gdn_gather_state_block_ids_python(table[:, :4], seq, 16, 3)
            return _fail("short table should raise (1Cat clamped)")
        except ValueError as e:
            if "columns" not in str(e):
                return _fail(str(e))
        try:
            gdn_gather_state_block_ids(table[:, :4], seq, 16, 3)
            return _fail("cpp short table should raise")
        except RuntimeError as e:
            if "columns" not in str(e):
                return _fail(str(e))
        print("PASS gather short table raises (no last-col clamp)")

        spec = _i32([10, 11, 12, 13, 14])
        got = gdn_select_state_block_ids_python(spec, _i32_1d([3]), 4)
        if got.tolist() != [12]:
            return _fail(f"select accepted=3 got {got.tolist()} want [12]")
        got = gdn_select_state_block_ids(spec, _i32_1d([3]), 4)
        if got.tolist() != [12]:
            return _fail(f"cpp select {got.tolist()}")
        print("PASS select accepted-1 column")

        try:
            gdn_select_state_block_ids_python(spec, _i32_1d([0]), 4)
            return _fail("accepted=0 should raise")
        except ValueError:
            pass
        try:
            gdn_select_state_block_ids(spec, _i32_1d([0]), 4)
            return _fail("cpp accepted=0 should raise")
        except RuntimeError:
            pass
        print("PASS accepted=0 raises")

        # Default selector = accepted. Selected slot 12.
        sel = gdn_check_spec_state_python(spec, _i32_1d([3]), None, 4)
        if sel.tolist() != [3]:
            return _fail(f"default selectors {sel.tolist()}")
        sel = gdn_check_spec_state(spec, _i32_1d([3]), None, 4)
        if sel.tolist() != [3]:
            return _fail(f"cpp default selectors {sel.tolist()}")
        print("PASS check default selectors = accepted")

        # DDTree: selector can differ from accepted (1Cat test).
        sel = gdn_check_spec_state(
            spec, _i32_1d([2]), _i32_1d([4]), 4
        )
        if sel.tolist() != [4]:
            return _fail(f"differing selector {sel.tolist()}")
        picked = gdn_selected_state_ids(spec, sel, 4)
        if picked.tolist() != [13]:
            return _fail(f"selected ids {picked.tolist()} want [13]")
        print("PASS selector can differ from accepted (slot 4 → 13)")

        bad = spec.clone()
        bad[0, 2] = PAD_SLOT_ID
        try:
            gdn_check_spec_state_python(bad, _i32_1d([3]), None, 4)
            return _fail("PAD selected slot should raise")
        except ValueError:
            pass
        try:
            gdn_check_spec_state(bad, _i32_1d([3]), None, 4)
            return _fail("cpp PAD selected slot should raise")
        except RuntimeError:
            pass
        print("PASS selected PAD raises")

        bad = spec.clone()
        bad[0, 2] = 0
        try:
            gdn_check_spec_state_python(bad, _i32_1d([3]), None, 4)
            return _fail("null id 0 should raise (SSM skips <= 0)")
        except ValueError:
            pass
        try:
            gdn_check_spec_state(bad, _i32_1d([3]), None, 4)
            return _fail("cpp null id 0 should raise")
        except RuntimeError:
            pass
        print("PASS selected sealed-null 0 raises")

        empty_table = torch.empty((0, 5), dtype=torch.int32)
        empty_seq = torch.empty((0,), dtype=torch.int32)
        got = gdn_gather_state_block_ids(empty_table, empty_seq, 16, 5)
        if list(got.shape) != [0, 5]:
            return _fail(f"empty gather shape {list(got.shape)}")
        got = gdn_select_state_block_ids(
            empty_table, torch.empty((0,), dtype=torch.int32), 4
        )
        if list(got.shape) != [0]:
            return _fail(f"empty select shape {list(got.shape)}")
        print("PASS empty batch")
    except Exception as e:
        return _fail(f"exception {type(e).__name__}: {e}")
    print("PASS gdn spec-state integers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
