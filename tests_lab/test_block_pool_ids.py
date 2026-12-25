#!/usr/bin/env python3
"""BlockPool integer free-list: null id 0 never re-enters.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os

from vllm.v1.core.block_pool_ids import (
    BlockIdPool,
    BlockIdPoolPython,
    cpp_block_pool_available,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _case_python_double_insert_and_null() -> None:
    p = BlockIdPoolPython(4)
    p.take_null()
    try:
        p.append_n([0])
        raise AssertionError("append null should raise")
    except RuntimeError as e:
        if "null block" not in str(e):
            raise AssertionError(f"wrong error: {e}") from e
    p2 = BlockIdPoolPython(4)
    p2.take_null()
    a = p2.popleft_n(1)
    try:
        p2.append_n(a)
        p2.append_n(a)
        raise AssertionError("double append should raise")
    except RuntimeError as e:
        if "already on the free list" not in str(e):
            raise AssertionError(f"wrong error: {e}") from e
    p3 = BlockIdPoolPython(3)
    p3.take_null()
    try:
        p3.remove(0)
        raise AssertionError("remove null should raise")
    except RuntimeError as e:
        if "null block" not in str(e):
            raise AssertionError(f"wrong error: {e}") from e
    try:
        p3.remove(1)
        p3.remove(1)
        raise AssertionError("remove twice should raise")
    except RuntimeError as e:
        if "not on the free list" not in str(e):
            raise AssertionError(f"wrong error: {e}") from e


def _case_cpp_matches() -> None:
    os.environ["VLLM_BLOCK_POOL_CHECK"] = "1"
    p = BlockIdPool(8)
    _assert(p.take_null() == 0, "cpp take_null")
    _assert(p.get_all() == list(range(1, 8)), f"cpp after null {p.get_all()}")
    got = p.popleft_n(3)
    _assert(got == [1, 2, 3], f"cpp pop {got}")
    _assert(0 not in got, "popped null")
    p.prepend_n([3, 2])  # LIFO front
    p.append_n([1])  # LRU tail
    _assert(p.get_all() == [3, 2, 4, 5, 6, 7, 1], f"cpp mix {p.get_all()}")
    p.remove(5)
    _assert(p.get_all() == [3, 2, 4, 6, 7, 1], f"cpp remove {p.get_all()}")
    empty = p.popleft_n(0)
    _assert(empty == [], "pop 0")
    # scramble remaining
    rest = p.popleft_n(p.num_free)
    _assert(0 not in rest, f"null in rest {rest}")
    _assert(p.num_free == 0, "empty")
    try:
        p.popleft_n(1)
        raise AssertionError("pop empty should raise")
    except Exception as e:
        if "Cannot get" not in str(e) and "free blocks" not in str(e):
            raise AssertionError(f"wrong empty error: {e}") from e
    try:
        p.append_n([0])
        raise AssertionError("cpp append null should raise")
    except Exception as e:
        if "null block" not in str(e):
            raise AssertionError(f"wrong null error: {e}") from e


def _case_pin_release_and_ids_after() -> None:
    os.environ["VLLM_BLOCK_POOL_CHECK"] = "1"
    p = BlockIdPool(8)
    _assert(p.take_null() == 0, "take_null")
    got = p.popleft_n(3)
    _assert(got == [1, 2, 3], f"pop {got}")
    p.pin(got)
    _assert(p._py.ref[1] == 1 and p._py.ref[0] == 0, f"ref after pin {p._py.ref}")
    _assert(1 not in p.get_all(), "pinned id still free")
    zeros = p.release([1])
    _assert(zeros == [1], f"release zeros {zeros}")
    p.append_n([1])
    after = p.ids_after(-1, 3)
    _assert(after == p.get_all()[:3], f"ids_after head {after} vs {p.get_all()}")
    after2 = p.ids_after(after[0], 2)
    _assert(after2 == p.get_all()[1:3], f"ids_after cursor {after2}")
    try:
        p.pin([0])
        raise AssertionError("pin null should raise")
    except Exception as e:
        if "null block" not in str(e):
            raise AssertionError(f"wrong pin-null error: {e}") from e
    try:
        p.release([2])
        p.release([2])
        raise AssertionError("double release should raise")
    except Exception as e:
        if "ref" not in str(e) and "null" not in str(e):
            raise AssertionError(f"wrong double-release error: {e}") from e


def _case_block_pool_never_hands_out_null() -> None:
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    _assert(pool.null_block.block_id == 0, "null id")
    _assert(pool.null_block.is_null, "is_null")
    got = pool.get_new_blocks(3)
    ids = [b.block_id for b in got]
    _assert(0 not in ids, f"alloc handed out null: {ids}")
    _assert(ids == [1, 2, 3], f"alloc order {ids}")
    for b in got:
        _assert(b.ref_cnt == 1, f"ref {b.block_id}={b.ref_cnt}")
    pool.free_blocks(list(reversed(got)))
    free_ids = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    _assert(0 not in free_ids, f"null back on free list {free_ids}")
    _assert(pool.get_num_free_blocks() == 7, f"free {pool.get_num_free_blocks()}")
    # prefix-hit touch: take one, free to ref 0, it is on the list, touch removes it
    b = pool.get_new_blocks(1)[0]
    _assert(b.block_id != 0, "touch alloc null")
    pool.free_blocks([b])
    pool.touch([b])
    _assert(b.ref_cnt == 1, "touch ref")
    free_ids = [x.block_id for x in pool.free_block_queue.get_all_free_blocks()]
    _assert(b.block_id not in free_ids, "touch left block on free list")
    _assert(0 not in free_ids, "null after touch")


def _case_duplicate_in_one_insert(p) -> None:
    """The same id twice in one append/prepend must raise and leave the list
    as it was (B3: it passed the membership check and linked to itself)."""
    p.take_null()
    got = p.popleft_n(3)
    before = p.get_all()
    for insert in (p.append_n, p.prepend_n):
        try:
            insert([got[0], got[1], got[0]])
            raise AssertionError("duplicate insert did not raise")
        except RuntimeError as e:
            _assert("twice in one call" in str(e), f"wrong duplicate error: {e}")
        _assert(p.get_all() == before, f"list changed: {p.get_all()}")
    p.append_n(got)
    _assert(p.get_all() == before + got, f"append after reject {p.get_all()}")


def main() -> int:
    os.environ.setdefault("VLLM_BLOCK_POOL_CHECK", "1")
    try:
        p = BlockIdPoolPython(5)
        p.take_null()
        got = p.popleft_n(2)
        if got != [1, 2]:
            return _fail(f"oracle pop {got}")
        print("PASS python oracle pop after null")
        _case_python_double_insert_and_null()
        print("PASS python oracle null/double-insert/double-remove")
    except AssertionError as e:
        return _fail(str(e))
    except RuntimeError as e:
        # _case_python_oracle ends by expecting double-insert; run it isolated
        if "already on the free list" not in str(e):
            return _fail(str(e))

    try:
        p = BlockIdPoolPython(5)
        p.take_null()
        p.popleft_n(2)
        p.append_n([2, 1])
        try:
            p.prepend_n([1])
            return _fail("double-insert did not raise")
        except RuntimeError as e:
            if "already on the free list" not in str(e):
                return _fail(str(e))
        print("PASS python oracle double-insert")
        _case_duplicate_in_one_insert(BlockIdPoolPython(8))
        print("PASS python oracle duplicate in one insert")
    except AssertionError as e:
        return _fail(str(e))

    if not cpp_block_pool_available():
        return _fail("C++ block_pool sidecar not loaded (vllm._block_pool_C)")
    print("PASS C++ sidecar loaded")

    try:
        _case_cpp_matches()
        print("PASS C++ vs oracle (null seal, LIFO/LRU, remove, empty, append-null)")
        _case_pin_release_and_ids_after()
        print("PASS pin/release/ids_after (null skip, underflow, cursor)")
        _case_block_pool_never_hands_out_null()
        print("PASS BlockPool live: never alloc/free id 0")
        _case_duplicate_in_one_insert(BlockIdPool(8))
        print("PASS C++ duplicate in one insert")
    except AssertionError as e:
        return _fail(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
