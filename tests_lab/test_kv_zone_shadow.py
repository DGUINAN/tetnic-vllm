# SPDX-License-Identifier: Apache-2.0
"""Randomized check of the KV-zone shadow-page policy (kv_zone_shadow.ShadowPool).

A fake KV cache records which write each slot holds; the shadow pages record the
same for their INT8 copies (written by the "kernel" whenever the slot's page has
a shadow at write time). Invariants checked after every step:

  I1 every token the reader serves as INT8 holds the same write as the INT4 page
     (no stale shadow: page reuse, prefix sharing, rollback, eviction);
  I2 with a pool large enough, a request that never resumed a cached prefix gets
     INT8 for 100% of its sink + recent window.

Planted mutations must each break one of them.
Run: python tests_lab/test_kv_zone_shadow.py
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

_P = Path(__file__).resolve().parents[1] / "vllm/v1/attention/ops/kv_zone_shadow.py"
_spec = importlib.util.spec_from_file_location("kv_zone_shadow", _P)
kzs = importlib.util.module_from_spec(_spec)
sys.modules["kv_zone_shadow"] = kzs
_spec.loader.exec_module(kzs)


class Req:
    def __init__(self, rid, blocks, computed, cached_prefix):
        self.rid, self.blocks, self.computed = rid, blocks, computed
        self.cached_prefix = cached_prefix
        self.target = 0


def run(seed: int, pool_cls, num_shadows: int, steps: int = 400, bs: int = 16,
        sink: int = 4, recent: int = 40, num_blocks: int = 256) -> dict:
    rng = random.Random(seed)
    pool = pool_cls(num_blocks, num_shadows, bs, sink, recent)
    content = {}  # (blk, slot) -> write id
    shadow = {}  # (shadow, slot) -> write id
    free_blocks = list(range(num_blocks))
    rng.shuffle(free_blocks)
    cache = []  # (blocks, tokens) of finished requests, full pages only, newest last
    reqs: list[Req] = []
    wid = 0
    rid = 0
    stats = {"checked": 0, "int8": 0, "window": 0, "window_int8": 0, "fresh_reqs": 0}

    def alloc():
        while not free_blocks and cache:
            for b in cache.pop(0)[0]:
                free_blocks.append(b)
        return free_blocks.pop() if free_blocks else None

    for _ in range(steps):
        while len(reqs) < 3 and free_blocks:
            rid += 1
            blocks, computed, cp = [], 0, False
            if cache and rng.random() < 0.4:  # resume a cached conversation
                cb, ct = cache.pop(rng.randrange(len(cache)))
                blocks, computed, cp = list(cb), ct, True
            r = Req(rid, blocks, computed, cp)
            r.target = computed + rng.randint(bs, 8 * bs)
            reqs.append(r)
        if cache and rng.random() < 0.2:  # copy-on-write / host restore into a cached page
            cb, _ = rng.choice(cache)
            if cb:
                blk = rng.choice(cb)
                for sl in range(bs):
                    wid += 1
                    content[(blk, sl)] = wid
                pool.invalidate([blk])
        writes = []
        for r in reqs:
            if rng.random() < 0.1 and r.computed > 2:  # spec rollback: rewrite k tokens
                r.computed -= rng.randint(1, min(4, r.computed))
            if r.computed < r.target - 8:
                n = rng.randint(1, 3 * bs)  # prefill chunk
            else:
                n = rng.randint(1, 4)  # decode / verify
            n = min(n, r.target - r.computed) or 1
            need = -(-(r.computed + n) // bs)
            ok = True
            while len(r.blocks) < need:
                b = alloc()
                if b is None:
                    ok = False
                    break
                r.blocks.append(b)
            if not ok:
                n = len(r.blocks) * bs - r.computed
                if n <= 0:
                    continue
            writes.append((r, r.computed, n))
        changes = pool.step([kzs.ZoneWrite(r.blocks, s, n) for r, s, n in writes])
        assert all(pool.shadow_of[b] == v for b, v in changes.items())
        for r, s, n in writes:  # the write kernel
            for t in range(s, s + n):
                wid += 1
                blk, slot = r.blocks[t // bs], t % bs
                content[(blk, slot)] = wid
                sh = int(pool.shadow_of[blk])
                if sh >= 0:
                    shadow[(sh, slot)] = wid
            r.computed = s + n
        for r in reqs:  # the reader
            L = r.computed
            for t in range(L):
                blk, slot = r.blocks[t // bs], t % bs
                in_win = t < sink or t >= L - recent
                if pool.reads_int8(r.blocks, t, L):
                    stats["int8"] += 1
                    got = shadow.get((int(pool.shadow_of[blk]), slot))
                    assert got == content[(blk, slot)], (
                        f"I1 seed {seed}: req {r.rid} t {t} blk {blk} shadow {got} "
                        f"!= page {content[(blk, slot)]}")
                stats["checked"] += 1
                if in_win and not r.cached_prefix:
                    stats["window"] += 1
                    stats["window_int8"] += pool.reads_int8(r.blocks, t, L)
        done = [r for r in reqs if r.computed >= r.target]
        for r in done:
            reqs.remove(r)
            full = r.computed // bs
            cache.append((r.blocks[:full], full * bs))
            free_blocks.extend(r.blocks[full:])
    stats.update(pool.stats)
    return stats


class _M1(kzs.ShadowPool):  # "fresh" = request start, not page slot 0: later pages never attach
    def step(self, writes):
        fixed = [kzs.ZoneWrite(w.block_ids, w.start, w.n) for w in writes]
        changes = {}
        self.t += 1
        for w in fixed:
            end = w.start + w.n
            if w.start != 0:  # MUTATION
                continue
            for bi in range(-(-end // self.bs)):
                blk = w.block_ids[bi]
                if self._wanted(bi, end) and self.shadow_of[blk] < 0:
                    s = self._take(changes)
                    if s >= 0:
                        self.shadow_of[blk], self.owner[s], self.last_wanted[s] = s, blk, self.t
                        changes[blk] = s
        return changes


class _M2(kzs.ShadowPool):  # attaches on a non-fresh write (earlier slots lack INT8)
    def step(self, writes):
        changes = super().step(writes)
        for w in writes:
            end = w.start + w.n
            for bi in range(w.start // self.bs, -(-end // self.bs)):
                blk = w.block_ids[bi]
                if self._wanted(bi, end) and self.shadow_of[blk] < 0:
                    s = self._take(changes)
                    if s < 0:
                        continue
                    self.shadow_of[blk], self.owner[s], self.last_wanted[s] = s, blk, self.t
                    changes[blk] = s
        return changes


class _M3(kzs.ShadowPool):  # eviction forgets to unmap the old page
    def _take(self, changes):
        if self.free:
            return self.free.pop()
        import numpy as np
        cand = np.where((self.owner >= 0) & (self.last_wanted < self.t))[0]
        if len(cand) == 0:
            return -1
        s = int(cand[np.argmin(self.last_wanted[cand])])
        self.owner[s] = -1  # MUTATION: shadow_of[old block] still points at s
        return s


class _M4(kzs.ShadowPool):  # forgets external writes
    def invalidate(self, blocks):
        return {}


def main() -> int:
    seeds = range(60)
    tot = {}
    for seed in seeds:  # small pool: eviction pressure, I1 only
        st = run(seed, kzs.ShadowPool, num_shadows=6)
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
    print(f"small pool  : {len(seeds)} seeds OK | {tot}")
    tot = {}
    for seed in seeds:  # big pool: I1 + I2
        st = run(seed, kzs.ShadowPool, num_shadows=256)
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
        assert st["window"] == st["window_int8"], f"I2 seed {seed}: {st}"
    print(f"big pool    : {len(seeds)} seeds OK, window INT8 coverage "
          f"{tot['window_int8']}/{tot['window']} | {tot}")
    caught = 0
    for name, cls, ns in (("M1 attach only at request start", _M1, 256),
                          ("M2 attach non-fresh", _M2, 6),
                          ("M3 evict without unmap", _M3, 6),
                          ("M4 no invalidate on external write", _M4, 256)):
        try:
            for seed in seeds:
                st = run(seed, cls, num_shadows=ns)
                if ns >= 256:  # I2 holds only with room for every window
                    assert st["window"] == st["window_int8"], (
                        f"I2 seed {seed}: coverage {st['window_int8']}/{st['window']}")
            print(f"mutation {name}: NOT caught")
        except AssertionError as e:
            caught += 1
            print(f"mutation {name}: caught ({str(e)[:70]})")
    print(f"mutations caught {caught}/4")
    return 0 if caught == 4 else 1


if __name__ == "__main__":
    sys.exit(main())
