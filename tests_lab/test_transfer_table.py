#!/usr/bin/env python3
"""Parity: C++ host-tier TransferTable vs PyTransferTable (the oracle).

Two identical worlds (a GPU tier and a host tier, two backings each, core
pools) run the same random scheduler-shaped operation stream: requests take
GPU blocks, pin host hits, load, stage/dispatch/report/release stores with
partial per-rank reports, finish (T15 holds), sync preemption snapshots
(S5d: host-only holds, the GPU blocks freed at once), reset. After every
operation
the returns, and every pool's refcounts, free-list order and keys, must
match. Design: progress-reports/2026-09-25-kv-core-cpp-design.md, "S5c".

CPU only. Do not bounce production.
    python tests_lab/test_transfer_table.py [steps] [seeds]
"""
from __future__ import annotations

import os
import random
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402
from vllm.v1.core.kv_core_pool import CoreBlockPool  # noqa: E402
from vllm.v1.simple_kv_offload.tier_pools import TierPools  # noqa: E402
from vllm.v1.simple_kv_offload.transfer_table import (  # noqa: E402
    NO_EVENT,
    CoreTransferTable,
    PyTransferTable,
)

GPU_SIZES = {0: 30, 1: 12}
HOST_SIZES = {0: 40, 1: 16}
GROUP_BACKINGS = [0, 0, 1]
WORLD = 2
N_DIGESTS = 40


def digest(i: int) -> bytes:
    return i.to_bytes(4, "little") * 8


def tier(sizes: dict[int, int]) -> TierPools:
    pools = {b: CoreBlockPool(n, True, hash_block_size=16) for b, n in sizes.items()}
    return TierPools(pools, GROUP_BACKINGS)


class World:
    def __init__(self, table_cls) -> None:
        self.gpu = tier(GPU_SIZES)
        self.host = tier(HOST_SIZES)
        self.t = table_cls(self.gpu, self.host, WORLD)

    def state(self) -> list:
        out = []
        for t in (self.gpu, self.host):
            for b in t.backings:
                core = t.pools[b]._core
                n = len(t.pools[b].blocks)
                out.append(
                    (
                        core.free_ids(),
                        [core.ref(i) for i in range(n)],
                        [core.has_key(i) for i in range(1, n)],
                    )
                )
        return out

    def key(self, gid: int, d: int) -> None:
        """Give a GPU block a prefix key (as the scheduler caches a page)."""
        b, local = self.gpu.locate(gid)
        group = GROUP_BACKINGS.index(b)
        pool = self.gpu.pools[b]
        pool._insert_block_hash(
            make_block_hash_with_group_id(digest(d), group), pool.blocks[local], 16
        )

    def register(self, gpu: list[int], host: list[int]) -> None:
        """Completion: the host copy takes the GPU block's primary key."""
        for g, h in zip(gpu, host):
            gb, gl = self.gpu.locate(g)
            hb, hl = self.host.locate(h)
            key = self.gpu.pools[gb].blocks[gl].block_hash
            if key is not None:
                hp = self.host.pools[hb]
                hp._insert_block_hash(key, hp.blocks[hl], 16)


def call(w: World, name: str, *args):
    try:
        return ("ok", norm(getattr(w.t, name)(*args)))
    except Exception as e:  # noqa: BLE001
        return ("raise", type(e).__name__)


def norm(v):
    if isinstance(v, tuple):
        return tuple(norm(x) for x in v)
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def run(seed: int, steps: int) -> dict[str, int]:
    rng = random.Random(seed)
    a, c = World(PyTransferTable), World(CoreTransferTable)
    worlds = (a, c)
    reqs: dict[str, list[int]] = {}  # live requests -> held GPU gids
    held: set[str] = set()  # finished, waiting for stores (T15)
    events: list[int] = []
    counts = dict.fromkeys(
        "hit load dispatch_l done_l stage dispatch_s report release finish hold "
        "ready snapshot dispatch_snap reset raise".split(),
        0,
    )
    n_req = 0

    def both(name, *args, raised=False):
        """Run on both tables; returns the result, or with raised=True
        whether the call raised."""
        ra, rc = call(a, name, *args), call(c, name, *args)
        if ra != rc:
            raise AssertionError(f"seed {seed} step {step} {name}{args}: py {ra} vs cc {rc}")
        if ra[0] == "raise":
            counts["raise"] += 1
        if raised:
            return ra[0] == "raise"
        return ra[1] if ra[0] == "ok" else None

    def free_req(r: str) -> None:
        gids = reqs.pop(r)
        for w in worlds:
            w.gpu.free(reversed(gids))  # tail first, as the scheduler frees

    for step in range(steps):
        op = rng.random()
        live = [r for r in reqs if r not in held]
        if op < 0.12 or not live:
            # A request takes GPU blocks on one or both backings.
            r = f"r{n_req}"
            n_req += 1
            gids: list[int] = []
            for b in rng.sample(sorted(GPU_SIZES), rng.randint(1, 2)):
                k = min(rng.randint(1, 4), a.gpu.num_free(b))
                if k:
                    got = [w.gpu.new_blocks(b, k) for w in worlds]
                    assert got[0] == got[1]
                    gids += got[0]
            for g in gids:
                if rng.random() < 0.6:
                    d = rng.randrange(N_DIGESTS)
                    for w in worlds:
                        w.key(g, d)
            reqs[r] = gids
        elif op < 0.20:
            r = rng.choice(live)
            groups = [
                [a.host.gid(GROUP_BACKINGS[g], rng.randrange(1, HOST_SIZES[GROUP_BACKINGS[g]]))
                 for _ in range(rng.randint(0, 3))]
                for g in range(len(GROUP_BACKINGS))
            ]
            both("pin_hit", r, groups)
            counts["hit"] += 1
        elif op < 0.24:
            both("release_hit", rng.choice(live))
        elif op < 0.32:
            r = rng.choice(live)
            gpu = rng.sample(reqs[r], rng.randint(0, len(reqs[r])))
            host = [
                a.host.gid(a.gpu.backing_of(g), rng.randrange(1, HOST_SIZES[a.gpu.backing_of(g)]))
                for g in gpu
            ]
            both("open_load", r, gpu, host)
            counts["load"] += 1
        elif op < 0.37:
            both("dispatch_loads")
            both("load_events")
            counts["dispatch_l"] += 1
        elif op < 0.43:
            r = rng.choice(list(reqs) + ["nobody"])
            both("load_done", r)
            counts["done_l"] += 1
        elif op < 0.55:
            r = rng.choice(live)
            cand = [g for g in reqs[r] if not a.t.in_flight(g)]
            gpu = rng.sample(cand, rng.randint(0, len(cand)))
            if rng.random() < 0.05 and reqs[r]:
                gpu.append(rng.choice(reqs[r]))  # maybe in flight: X5 guard
            by_b = {}
            for g in gpu:
                by_b.setdefault(a.gpu.backing_of(g), 0)
                by_b[a.gpu.backing_of(g)] += 1
            if any(n > a.host.num_free(b) for b, n in by_b.items()) or len(set(gpu)) != len(gpu):
                continue
            host_by_b = {}
            for b, n in by_b.items():
                got = [w.host.new_blocks(b, n) for w in worlds]
                assert got[0] == got[1]
                host_by_b[b] = iter(got[0])
            host = [next(host_by_b[a.gpu.backing_of(g)]) for g in gpu]
            fin = rng.random() < 0.3
            if both("stage_store", gpu, host, fin, raised=True):
                # X5 refused: return the fresh host blocks.
                for w in worlds:
                    w.host.free(host)
            counts["stage"] += 1
        elif op < 0.62:
            ev = both("dispatch_stores")
            if ev and ev[0] != NO_EVENT:
                events.append(ev[0])
            counts["dispatch_s"] += 1
            if rng.random() < 0.5:
                ev = both("dispatch_snapshots")
                if ev and ev[0] != NO_EVENT:
                    events.append(ev[0])
                counts["dispatch_snap"] += 1
        elif op < 0.74 and events:
            rep = [(rng.choice(events), rng.randint(1, 2)) for _ in range(rng.randint(1, 3))]
            if rng.random() < 0.1:
                rep.append((10_000, 2))  # stale event
            done = both("report_stores", rep)
            counts["report"] += 1
            for ev in done or []:
                pairs = both("store_pairs", ev)
                for w in worlds:
                    w.register(*pairs)
                both("release_store", ev)
                events.remove(ev)
                counts["release"] += 1
            for r in both("take_ready") or []:
                held.discard(r)
                free_req(r)
                counts["ready"] += 1
        elif op < 0.80 and rng.random() < 0.3:
            # Sync preemption snapshot: some of the victim's blocks are
            # staged (host side held), then the victim's blocks go back to
            # the pool at once, as the scheduler frees a preempted request.
            r = rng.choice(live)
            if a.t.has_load(r):
                continue
            gpu = rng.sample(reqs[r], rng.randint(0, len(reqs[r])))
            if any(
                sum(1 for x in gpu if a.gpu.backing_of(x) == b) > a.host.num_free(b)
                for b in GPU_SIZES
            ):
                continue
            host = []
            for g in gpu:
                got = [w.host.new_blocks(a.gpu.backing_of(g), 1) for w in worlds]
                assert got[0] == got[1]
                host += got[0]
            both("stage_snapshot", gpu, host)
            if both("finish", r, list(reqs[r])):
                held.add(r)
            else:
                free_req(r)
            counts["snapshot"] += 1
        elif op < 0.90:
            r = rng.choice(live)
            if rng.random() < 0.5:
                # Finished request's flush (as _queue_finished_eager_store).
                cand = [g for g in reqs[r] if not a.t.in_flight(g)]
                gpu = cand[: rng.randint(0, len(cand))]
                if all(
                    sum(1 for x in gpu if a.gpu.backing_of(x) == b) <= a.host.num_free(b)
                    for b in GPU_SIZES
                ) and gpu:
                    host = []
                    for g in gpu:
                        got = [w.host.new_blocks(a.gpu.backing_of(g), 1) for w in worlds]
                        assert got[0] == got[1]
                        host += got[0]
                    both("stage_store", gpu, host, True)
            is_held = both("finish", r, list(reqs[r]))
            counts["finish"] += 1
            if a.t.has_load(r):
                held.add(r)  # dispatched load: freed on load_done below
                both("load_done", r)
                held.discard(r)
            if is_held:
                held.add(r)
                counts["hold"] += 1
            else:
                free_req(r)
        elif op < 0.99:
            both("has_pending_stores")
            both("pending_store_blocks")
            ia, ic = sorted(a.t.in_flight_ids()), sorted(c.t.in_flight_ids())
            assert ia == ic, f"seed {seed} step {step}: in_flight {ia} vs {ic}"
        else:
            both("reset")
            counts["reset"] += 1
        sa, sc = a.state(), c.state()
        if sa != sc:
            for i, (x, y) in enumerate(zip(sa, sc)):
                if x != y:
                    raise AssertionError(
                        f"seed {seed} step {step}: pool {i} differs\n py {x}\n cc {y}"
                    )
    return counts


def _mutations():
    """Planted oracle bugs the parity run must catch (S5d snapshots)."""
    orig_stage = PyTransferTable.stage_snapshot
    orig_dispatch = PyTransferTable.dispatch_snapshots

    def stage_pins_gpu(self, gpu, host):
        orig_stage(self, gpu, host)
        self._gpu.touch(gpu)  # a snapshot must not pin its GPU source

    def dispatch_as_pinned(self):
        ev, gpu, host = orig_dispatch(self)
        if ev != NO_EVENT:
            self._stores[ev].gpu_pinned = True  # release would free GPU blocks
        return ev, gpu, host

    yield "stage_snapshot pins GPU", "stage_snapshot", stage_pins_gpu
    yield "snapshot released as pinned", "dispatch_snapshots", dispatch_as_pinned


def main() -> int:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    total: dict[str, int] = {}
    for s in seeds:
        for k, v in run(s, steps).items():
            total[k] = total.get(k, 0) + v
    print(f"PASS transfer table parity: {len(seeds)} seeds x {steps} ops; {total}")
    for name, attr, fn in _mutations():
        orig = getattr(PyTransferTable, attr)
        setattr(PyTransferTable, attr, fn)
        try:
            for s in seeds:
                run(s, steps)
        except AssertionError:
            print(f"mutation caught: {name}")
        else:
            print(f"FAIL mutation NOT caught: {name}")
            return 1
        finally:
            setattr(PyTransferTable, attr, orig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
