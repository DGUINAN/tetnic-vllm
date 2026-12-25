#!/usr/bin/env python3
"""CPU-only: SimpleCPUOffload dest placement (first-fresh, no dest[0] prefix DMA).

Does not need a GPU or a production bounce. Lab venv.
"""
from __future__ import annotations

from dataclasses import dataclass

from vllm.v1.simple_kv_offload.dest_map import (
    cpp_dest_map_available,
    map_external_hits_to_dest,
    map_external_hits_to_dest_python,
)


@dataclass
class _Blk:
    block_id: int
    is_null: bool = False


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _run_both(computed, pages, tables, hits):
    py = map_external_hits_to_dest_python(computed, pages, tables, hits)
    cpp = map_external_hits_to_dest(computed, pages, tables, hits)
    if py[0] != cpp[0] or py[1] != cpp[1]:
        raise AssertionError(f"python {py[:2]} != cpp {cpp[:2]}")
    return cpp


def main() -> int:
    if not cpp_dest_map_available():
        return _fail("C++ dest map sidecar not loaded (vllm._kv_offload_dest_C)")
    print("PASS C++ sidecar loaded")

    # computed=0: dest starts at 0.
    gpu, cpu, touch = _run_both(
        0,
        [16],
        [[10, 11, 12]],
        [[_Blk(100), _Blk(101)]],
    )
    if gpu != [10, 11] or cpu != [100, 101] or [b.block_id for b in touch] != [100, 101]:
        return _fail(f"computed=0 dest {gpu} cpu {cpu}")
    print("PASS computed=0 dest starts at table[0]")

    # Local prefix of one 1568-token page: dest[0] must not be loaded.
    gpu, cpu, _ = _run_both(
        1568,
        [1568],
        [[7, 8, 9]],
        [[_Blk(200), _Blk(201)]],
    )
    if gpu != [8, 9] or cpu != [200, 201]:
        return _fail(f"page=1568 computed=1568 dest {gpu} (dest[0]=7 must not load)")
    if 7 in gpu:
        return _fail("dest[0] prefix was in the load list")
    print("PASS page=1568 computed=1568 skips dest[0]")

    # Hybrid groups: FA page=16, mamba page=1568, scheduler LCM=1568.
    # computed=1568 → FA first-fresh=98, mamba first-fresh=1.
    fa_table = list(range(200, 200 + 120))
    mamba_table = [1, 2, 3]
    gpu, cpu, _ = _run_both(
        1568,
        [16, 1568],
        [fa_table, mamba_table],
        [
            [_Blk(1000), _Blk(1001)],
            [_Blk(2000)],
        ],
    )
    if gpu[0] != fa_table[98] or gpu[1] != fa_table[99]:
        return _fail(f"FA dest not at first_fresh=98: {gpu[:2]}")
    if gpu[2] != 2:
        return _fail(f"mamba dest not at first_fresh=1: {gpu}")
    if fa_table[0] in gpu or mamba_table[0] in gpu:
        return _fail(f"hybrid dest[0] prefix leaked into load {gpu}")
    print("PASS hybrid FA=16/mamba=1568 computed=1568 first-fresh 98 and 1")

    # Null pad is skipped (mamba/SWA).
    gpu, cpu, touch = _run_both(
        0,
        [16],
        [[10, 11, 12]],
        [[_Blk(100), _Blk(-1, is_null=True), _Blk(102)]],
    )
    if gpu != [10, 12] or cpu != [100, 102]:
        return _fail(f"null skip dest {gpu} cpu {cpu}")
    print("PASS null (mamba/SWA pad) skipped")

    oob = dict(
        computed=32,
        pages=[16],
        tables=[[10]],
        hits=[[_Blk(1), _Blk(2)]],
    )
    for name, fn in (
        ("python", map_external_hits_to_dest_python),
        ("cpp", map_external_hits_to_dest),
    ):
        try:
            fn(oob["computed"], oob["pages"], oob["tables"], oob["hits"])
        except IndexError as e:
            if "dest=3" not in str(e) and "dest=2" not in str(e):
                return _fail(f"{name} OOB message missing dest index: {e}")
        else:
            return _fail(f"expected IndexError from {name} dest past GPU table")
    print("PASS dest past GPU table raises")

    # Empty group in the middle does not shift later dests.
    gpu, cpu, _ = _run_both(
        0,
        [16, 16, 16],
        [[10, 11], [], [20, 21]],
        [[_Blk(1)], [], [_Blk(2), _Blk(3)]],
    )
    if gpu != [10, 20, 21] or cpu != [1, 2, 3]:
        return _fail(f"empty group dest {gpu} cpu {cpu}")
    print("PASS empty middle group")

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
