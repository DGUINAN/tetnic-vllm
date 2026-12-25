#!/usr/bin/env python3
"""Parity: C++ KV core BlockPoolCore vs vLLM's Python BlockPool (the oracle).

Randomized operation sequences (allocate, free, touch, retain, unpin, cache
keys with duplicates and multiple keys per block, evict, move keys) run on
both; after every operation the free-list order, refcounts, key lookups and
per-block key state must match. Design: progress-reports/
2026-09-25-kv-core-cpp-design.md, stage S1.

Soft-pin mode (S4b, second pass): the oracle runs ``SoftPinFreeQueue``; ops
add pin marks on held blocks, clock advances (expiry) and prefix-cache
resets; pinned counts and per-block pin deadlines must match too. Planted
mutations of the oracle must be caught.

CPU only. Do not bounce production.
"""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from vllm._kv_core_C import BlockPoolCore  # noqa: E402
from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402

N_BLOCKS = 48
N_DIGESTS = 24  # small key universe: duplicates and re-use are common
GROUPS = (0, 1)
NO_PIN = -(2**63)


def digest(i: int) -> bytes:
    return i.to_bytes(4, "little") * 8  # 32 bytes, distinct first 8 bytes


def py_has_key(pool: BlockPool, b: int) -> bool:
    blk = pool.blocks[b]
    return blk.block_hash is not None or bool(pool.cached_block_hashes_by_block.get(b))


def check(py: BlockPool, cc: BlockPoolCore, step: int, op: str) -> None:
    py_free = [b.block_id for b in py.free_block_queue.get_all_free_blocks()]
    if py_free != cc.free_ids():
        raise AssertionError(f"step {step} {op}: free list\n py {py_free}\n cc {cc.free_ids()}")
    if py.get_num_free_blocks() != cc.num_free:
        raise AssertionError(f"step {step} {op}: num_free {py.get_num_free_blocks()} vs {cc.num_free}")
    for b in range(1, N_BLOCKS):
        if py.blocks[b].ref_cnt != cc.ref(b):
            raise AssertionError(f"step {step} {op}: ref[{b}] {py.blocks[b].ref_cnt} vs {cc.ref(b)}")
        if py_has_key(py, b) != cc.has_key(b):
            raise AssertionError(f"step {step} {op}: has_key[{b}]")
    if py.soft_pin:
        q = py.free_block_queue
        if q.num_pinned != cc.num_soft_pinned:
            raise AssertionError(f"step {step} {op}: pinned {q.num_pinned} vs {cc.num_soft_pinned}")
        for b in range(1, N_BLOCKS):
            want = q.pin_until.get(b, NO_PIN)
            if want != cc.pin_until(b):
                raise AssertionError(f"step {step} {op}: pin_until[{b}] {want} vs {cc.pin_until(b)}")
    for d in range(N_DIGESTS):
        for g in GROUPS:
            key = make_block_hash_with_group_id(digest(d), g)
            blk = py.cached_block_hash_to_block.get_one_block(key)
            want = -1 if blk is None else blk.block_id
            got = cc.get_one(digest(d), g)
            if want != got:
                raise AssertionError(f"step {step} {op}: get_one(d{d},g{g}) {want} vs {got}")


def run(seed: int, steps: int, soft_pin: bool = False, stats: dict | None = None) -> None:
    rng = random.Random(seed)
    os.environ["VLLM_PREEMPT_SOFT_PIN_STEPS"] = "16" if soft_pin else "0"
    py = BlockPool(N_BLOCKS, enable_caching=True, hash_block_size=16)
    cc = BlockPoolCore(N_BLOCKS, True)
    assert py.soft_pin == soft_pin
    held: list[int] = []  # one entry per ref we hold (multiset)
    clock = 0
    stats = {} if stats is None else stats
    check(py, cc, 0, "init")
    for step in range(1, steps + 1):
        r = rng.random()
        if soft_pin and r < 0.12:
            r2 = rng.random()
            if r2 < 0.5 and held:
                k = rng.randint(1, min(6, len(held)))
                pick = list(dict.fromkeys(rng.choice(held) for _ in range(k)))
                until = clock + rng.randint(1, 24)
                py.set_soft_pins([py.blocks[b] for b in pick], until)
                cc.set_soft_pins(pick, until)
                op = f"set_soft_pins({pick},{until})"
            elif r2 < 0.95:
                clock += rng.randint(0, 4)
                moved = py.expire_soft_pins(clock)
                moved_cc = cc.expire_soft_pins(clock)
                assert moved == moved_cc, (step, moved, moved_cc)
                stats["expired"] = stats.get("expired", 0) + moved
                op = f"expire({clock})"
            else:
                ok = py.reset_prefix_cache()
                assert ok == cc.reset_prefix_cache(), (step, "reset")
                stats["resets"] = stats.get("resets", 0) + int(ok)
                op = "reset_prefix_cache"
            stats[op.split("(")[0]] = stats.get(op.split("(")[0], 0) + 1
            check(py, cc, step, op)
            continue
        if r < 0.25 and py.get_num_free_blocks() > 0:
            n = rng.randint(1, min(6, py.get_num_free_blocks()))
            if soft_pin and n > py.get_num_free_blocks() - py.get_num_soft_pinned():
                stats["evict_pinned"] = stats.get("evict_pinned", 0) + 1
            n = rng.randint(1, min(6, py.get_num_free_blocks()))
            ids_py = [b.block_id for b in py.get_new_blocks(n)]
            ids_cc, _ = cc.get_new_blocks(n)
            assert ids_py == list(ids_cc), (step, ids_py, ids_cc)
            held += ids_py
            op = f"get_new_blocks({n})"
        elif r < 0.45 and held:
            k = rng.randint(1, min(5, len(held)))
            pick = [held.pop(rng.randrange(len(held))) for _ in range(k)]
            py.free_blocks([py.blocks[b] for b in pick])
            before = cc.num_soft_pinned
            cc.free_blocks(pick)
            if cc.num_soft_pinned > before:
                stats["freed_pinned"] = stats.get("freed_pinned", 0) + 1
            op = f"free_blocks({pick})"
        elif r < 0.60:
            # prefix hit on a cached key: touch its block (free or held)
            d, g = rng.randrange(N_DIGESTS), rng.choice(GROUPS)
            b = cc.get_one(digest(d), g)
            if b < 0:
                continue
            py.touch([py.blocks[b]])
            cc.touch([b])
            held.append(b)
            op = f"touch({b})"
        elif r < 0.65 and held:
            b = rng.choice(held)
            py.retain([py.blocks[b]])
            cc.retain([b])
            held.append(b)
            op = f"retain({b})"
        elif r < 0.70 and held:
            b = held.pop(rng.randrange(len(held)))
            py.unpin_blocks([py.blocks[b]], on_reuse=lambda _b: None)
            cc.unpin_blocks([b])
            op = f"unpin({b})"
        elif r < 0.88 and held:
            b = rng.choice(held)
            d, g = rng.randrange(N_DIGESTS), rng.choice(GROUPS)
            ntok = rng.randint(1, 8) * 16
            key = make_block_hash_with_group_id(digest(d), g)
            py._insert_block_hash(key, py.blocks[b], num_tokens=ntok)
            cc.insert_key(digest(d), g, b, ntok)
            op = f"insert_key(d{d},g{g},{b})"
        elif r < 0.93:
            b = rng.randrange(1, N_BLOCKS)
            py.evict_blocks({b})
            cc.remove_keys(b)
            op = f"evict({b})"
        elif r < 0.965 and not soft_pin:
            # upstream #71032: deprioritize free blocks (held ones are ignored)
            pick = [rng.randrange(1, N_BLOCKS) for _ in range(rng.randint(1, 4))]
            py.deprioritize_blocks([py.blocks[b] for b in pick])
            cc.deprioritize(pick)
            stats["deprioritize"] = stats.get("deprioritize", 0) + 1
            op = f"deprioritize({pick})"
        else:
            srcs = [b for b in set(held) if py_has_key(py, b)]
            dsts = [b for b in set(held) if not py_has_key(py, b)]
            if not srcs or not dsts:
                continue
            s, t = rng.choice(srcs), rng.choice(dsts)
            keys = cc.keys_of(s)
            ntok = cc.primary_tokens(s)
            py.move_block_hashes(py.blocks[s], py.blocks[t])
            cc.remove_keys(s)
            for i, (h, g) in enumerate(keys):
                cc.insert_key(h, g, t, ntok if i == 0 else -1)
            op = f"move({s}->{t})"
        check(py, cc, step, op)


def mutations_caught(seeds: range, steps: int) -> bool:
    """Planted oracle bugs the soft-pin parity must catch."""
    from vllm.v1.core.soft_pin import SoftPinFreeQueue

    def expire_no_stop(self, now):  # passes live pins too
        self.now = now
        moved = 0
        for b in list(self.iter_blocks_after(self.mark)):
            self.pin_until.pop(b.block_id, None)
            moved += 1
        if moved:
            last = b
            self._link(self.mark.prev_free_block, self.mark.next_free_block)
            after = last.next_free_block
            self._link(last, self.mark)
            self._link(self.mark, after)
            self.num_pinned -= moved
        return moved

    plants = {
        "pin ignored at free": ("is_pinned", lambda self, block: False),
        "expiry passes live pins": ("expire", expire_no_stop),
    }
    ok = True
    for name, (attr, fn) in plants.items():
        orig = getattr(SoftPinFreeQueue, attr)
        setattr(SoftPinFreeQueue, attr, fn)
        try:
            caught = False
            for s in seeds:
                try:
                    run(s, steps, soft_pin=True)
                except AssertionError:
                    caught = True
                    break
        finally:
            setattr(SoftPinFreeQueue, attr, orig)
        print(("caught" if caught else "MISSED"), "mutation:", name)
        ok &= caught
    return ok


def main() -> int:
    seeds = range(int(os.environ.get("KV_CORE_SEEDS", "40")))
    steps = int(os.environ.get("KV_CORE_STEPS", "600"))
    plain: dict = {}
    for s in seeds:
        run(s, steps, stats=plain)
    if not plain.get("deprioritize"):
        print("FAIL: no deprioritize op ran")
        return 1
    print(f"PASS kv_core BlockPoolCore parity: {len(seeds)} seeds x {steps} ops; "
          f"deprioritize ops {plain['deprioritize']}")
    stats: dict = {}
    for s in seeds:
        run(s, steps, soft_pin=True, stats=stats)
    print(f"PASS soft-pin parity: {len(seeds)} seeds x {steps} ops; coverage {stats}")
    if not mutations_caught(seeds, steps):
        print("FAIL: a planted soft-pin mutation was not caught")
        return 1
    # Guards: null seal, duplicate id in one call (B3), release of ref 0.
    cc = BlockPoolCore(8, True)
    for bad, fn in (("null touch skipped", lambda: cc.touch([0])),):
        fn()
    ids, _ = cc.get_new_blocks(2)
    for name, fn, exc in (
        ("duplicate id in one free", lambda: cc.free_blocks([ids[0], ids[0]]), RuntimeError),
        ("out of range id", lambda: cc.touch([99]), IndexError),
        ("too many blocks", lambda: cc.get_new_blocks(99), ValueError),
    ):
        try:
            fn()
        except exc:
            continue
        print("FAIL guard:", name)
        return 1
    print("PASS guards (null seal, duplicate id, range, capacity)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
