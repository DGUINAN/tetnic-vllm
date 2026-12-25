# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host tier's transfer table: every GPU <-> host copy in flight and the
pins that keep both ends alive until the copy is done (tetnic KV core S5c).

Two implementations of one interface. ``PyTransferTable`` is the oracle and
works on any ``BlockPool``; ``CoreTransferTable`` wraps the C++
``TransferTable`` (``csrc/kv_core/transfers.h``), which pins through the
``BlockPoolCore``s directly. ``VLLM_KV_HOST_CORE=1`` selects C++ when both
tiers are core pools without a metrics collector. Intent X1-X5 and the
design: progress-reports/2026-09-25-kv-core-cpp-design.md, "S5c".

Ids are global ids of their tier (``tier_pools``). Block selection and key
registration stay with the manager.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from vllm.logger import init_logger
from vllm.v1.simple_kv_offload.tier_pools import TierPools

logger = init_logger(__name__)

NO_EVENT = -1


def host_core_requested() -> bool:
    value = os.environ.get("VLLM_KV_HOST_CORE", "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"VLLM_KV_HOST_CORE={value!r}: expected 0 or 1")
    return value == "1"


@dataclass
class _Load:
    gpu: list[int]
    host: list[int]
    event: int = NO_EVENT


@dataclass
class _Store:
    gpu: list[int]
    host: list[int]
    reported: int = 0
    abandoned: bool = False
    complete: bool = False
    # False for a sync preemption snapshot (S5d): the copy is ordered before
    # the GPU block's reuse, so only the host side is held.
    gpu_pinned: bool = True


@dataclass
class _Staged:
    gpu: list[int] = field(default_factory=list)
    host: list[int] = field(default_factory=list)


class PyTransferTable:
    """Oracle implementation (the manager's former inline bookkeeping)."""

    def __init__(
        self,
        gpu: TierPools,
        host: TierPools,
        world_size: int,
        stores_evict_first: bool = False,
    ) -> None:
        # Lazy offload: a completed store's GPU blocks return at the eviction
        # end, since the host tier now holds them (upstream #59383 / #65237).
        self._stores_evict_first = stores_evict_first
        assert world_size >= 1
        self._gpu = gpu
        self._host = host
        self._world_size = world_size
        self._hits: dict[str, list[list[int]]] = {}
        self._loads: dict[str, _Load] = {}
        self._load_events: dict[int, list[str]] = {}
        self._next_load_event = 0
        self._staged = _Staged()
        self._staged_finished = _Staged()
        self._staged_snapshots = _Staged()
        self._stores: dict[int, _Store] = {}
        self._in_flight: set[int] = set()
        self._next_store_event = 0
        self._held: dict[str, set[int]] = {}
        self._ready: list[str] = []

    # ---- prefix hits waiting for allocation --------------------------------

    def pin_hit(self, req: str, host_by_group: Sequence[Sequence[int]]) -> None:
        self.release_hit(req)
        groups = [list(g) for g in host_by_group]
        for g in groups:
            self._host.touch(g)
        self._hits[req] = groups

    def release_hit(self, req: str) -> bool:
        groups = self._hits.pop(req, None)
        if groups is None:
            return False
        for g in groups:
            self._host.free(g)
        return True

    # ---- loads -------------------------------------------------------------

    def open_load(self, req: str, gpu: Sequence[int], host: Sequence[int]) -> None:
        if req in self._loads:
            raise RuntimeError("request already has a load")
        self._host.touch(host)
        self.release_hit(req)
        self._gpu.touch(gpu)
        self._loads[req] = _Load(list(gpu), list(host))

    def dispatch_loads(self) -> tuple[int, list[int], list[int], list[str]]:
        reqs = [r for r, l in self._loads.items() if l.event == NO_EVENT]
        if not reqs:
            return NO_EVENT, [], [], []
        ev = self._next_load_event
        self._next_load_event += 1
        gpu: list[int] = []
        host: list[int] = []
        for r in reqs:
            load = self._loads[r]
            load.event = ev
            gpu.extend(load.gpu)
            host.extend(load.host)
        self._load_events[ev] = list(reqs)
        return ev, gpu, host, reqs

    def load_events(self) -> list[tuple[int, list[str]]]:
        return [(ev, list(reqs)) for ev, reqs in self._load_events.items()]

    def has_load(self, req: str) -> bool:
        return req in self._loads

    def load_done(self, req: str) -> int:
        """Returns the GPU blocks the load moved if it was dispatched, else 0."""
        load = self._loads.pop(req, None)
        if load is None:
            return 0
        if load.event != NO_EVENT:
            reqs = self._load_events.get(load.event)
            if reqs is not None and req in reqs:
                reqs.remove(req)
                if not reqs:
                    del self._load_events[load.event]
        self._host.free(load.host)
        self._gpu.free(g for g in load.gpu if self._gpu.valid(g))
        return len(load.gpu) if load.event != NO_EVENT else 0

    # ---- stores ------------------------------------------------------------

    def in_flight(self, gpu_gid: int) -> bool:
        return gpu_gid in self._in_flight

    def in_flight_ids(self) -> list[int]:
        return list(self._in_flight)

    @property
    def num_in_flight(self) -> int:
        return len(self._in_flight)

    def stage_store(
        self, gpu: Sequence[int], host: Sequence[int], finished: bool
    ) -> None:
        if len(gpu) != len(host):
            raise ValueError("store pair lengths differ")
        if any(g in self._in_flight for g in gpu):
            raise RuntimeError("GPU block already being stored (X5)")
        self._gpu.touch(gpu)
        self._in_flight.update(gpu)
        dst = self._staged_finished if finished else self._staged
        dst.gpu.extend(gpu)
        dst.host.extend(host)

    def dispatch_stores(self) -> tuple[int, list[int], list[int]]:
        gpu = self._staged.gpu + self._staged_finished.gpu
        host = self._staged.host + self._staged_finished.host
        self._staged = _Staged()
        self._staged_finished = _Staged()
        if not gpu:
            return NO_EVENT, [], []
        ev = self._next_store_event
        self._next_store_event += 1
        self._stores[ev] = _Store(list(gpu), list(host))
        return ev, gpu, host

    def stage_snapshot(self, gpu: Sequence[int], host: Sequence[int]) -> None:
        """Sync preemption snapshot (S5d): the worker copies these before the
        step touches any block, so the GPU sources are not pinned and may be
        reallocated at once; the host destinations stay held until release."""
        if len(gpu) != len(host):
            raise ValueError("store pair lengths differ")
        self._staged_snapshots.gpu.extend(gpu)
        self._staged_snapshots.host.extend(host)

    def dispatch_snapshots(self) -> tuple[int, list[int], list[int]]:
        snap, self._staged_snapshots = self._staged_snapshots, _Staged()
        if not snap.gpu:
            return NO_EVENT, [], []
        ev = self._next_store_event
        self._next_store_event += 1
        self._stores[ev] = _Store(list(snap.gpu), list(snap.host), gpu_pinned=False)
        return ev, snap.gpu, snap.host

    def report_stores(self, counts: Iterable[tuple[int, int]]) -> list[int]:
        done: list[int] = []
        for ev, n in counts:
            store = self._stores.get(ev)
            if store is None or store.complete:
                continue  # stale (before a reset) or already handed back
            store.reported += n
            if store.reported < self._world_size:
                continue
            if store.abandoned:
                del self._stores[ev]
                self._release_store_pairs(store)
            else:
                store.complete = True
                done.append(ev)
        return done

    def store_pairs(self, event: int) -> tuple[list[int], list[int]]:
        store = self._complete_store(event)
        return list(store.gpu), list(store.host)

    def release_store(self, event: int) -> None:
        store = self._complete_store(event)
        del self._stores[event]
        if store.gpu_pinned:
            self._in_flight.difference_update(store.gpu)
        self._release_store_pairs(store)

    # ---- requests ----------------------------------------------------------

    def finish(self, req: str, blocks: Sequence[int]) -> bool:
        self.release_hit(req)
        load = self._loads.get(req)
        if load is not None and load.event == NO_EVENT:
            self.load_done(req)
        if not self._in_flight:
            return False
        held = {g for g in blocks if g in self._in_flight}
        if not held:
            return False
        self._held[req] = held
        return True

    def take_ready(self) -> list[str]:
        ready, self._ready = self._ready, []
        return ready

    def pending_store_blocks(self) -> int:
        """Host blocks of stores not yet complete (staged-finished + in flight)."""
        return (
            len(self._staged_finished.host)
            + len(self._staged_snapshots.host)
            + sum(len(st.host) for st in self._stores.values() if not st.complete)
        )

    def has_pending_stores(self) -> bool:
        return bool(
            self._staged_finished.gpu
            or self._staged_snapshots.gpu
            or self._stores
            or self._ready
        )

    def reset(self) -> bool:
        for store in self._stores.values():
            store.abandoned = True
        fin, self._staged_finished = self._staged_finished, _Staged()
        self._release_pairs(fin.gpu, fin.host)
        snap, self._staged_snapshots = self._staged_snapshots, _Staged()
        self._host.free(snap.host)
        self._in_flight.clear()
        for req in [r for r, l in self._loads.items() if l.event == NO_EVENT]:
            self.load_done(req)
        return not (
            any(s.abandoned for s in self._stores.values())
            or any(l.event != NO_EVENT for l in self._loads.values())
        )

    # ---- internals ---------------------------------------------------------

    def _complete_store(self, event: int) -> _Store:
        store = self._stores.get(event)
        if store is None or not store.complete:
            raise RuntimeError("store event is not complete")
        return store

    def _release_store_pairs(self, store: _Store) -> None:
        if store.gpu_pinned:
            self._release_pairs(store.gpu, store.host, self._stores_evict_first)
        else:
            self._host.free(store.host)

    def _release_pairs(
        self, gpu: list[int], host: list[int], evict_first: bool = False
    ) -> None:
        self._host.free(host)
        self._gpu.free(gpu, evict_first=evict_first)
        if not self._held:
            return
        done = set(gpu)
        for req in list(self._held):
            held = self._held[req]
            held -= done
            if not held:
                del self._held[req]
                self._ready.append(req)


class CoreTransferTable:
    """``TransferTable`` in the C++ KV core, pinning through the pools'
    ``BlockPoolCore``s (they must be ``CoreBlockPool``s)."""

    def __init__(self, gpu: TierPools, host: TierPools, world_size: int) -> None:
        from vllm._kv_core_C import TransferTable

        # Keep the pools (and their cores) alive as long as the table.
        self._gpu = gpu
        self._host = host
        self._t = TransferTable(
            [gpu.pools[b]._core for b in gpu.backings],
            [host.pools[b]._core for b in host.backings],
            world_size,
        )
        t = self._t
        for name in (
            "pin_hit release_hit open_load dispatch_loads load_events has_load "
            "load_done in_flight in_flight_ids stage_store dispatch_stores "
            "stage_snapshot dispatch_snapshots "
            "report_stores store_pairs release_store finish take_ready "
            "has_pending_stores pending_store_blocks reset"
        ).split():
            setattr(self, name, getattr(t, name))

    @property
    def num_in_flight(self) -> int:
        return self._t.num_in_flight


def core_table_unsupported(gpu: TierPools, host: TierPools) -> str | None:
    """Why the C++ table cannot serve these pools, or None."""
    from vllm.v1.core.kv_core_pool import CoreBlockPool

    for tier_name, tier in (("GPU", gpu), ("host", host)):
        for b in tier.backings:
            pool = tier.pools[b]
            if not isinstance(pool, CoreBlockPool):
                return f"{tier_name} pool {b} is not a CoreBlockPool"
            if pool.metrics_collector is not None:
                return f"{tier_name} pool {b} has a KV cache metrics collector"
    return None


def make_transfer_table(
    gpu: TierPools, host: TierPools, world_size: int, lazy: bool = False
) -> PyTransferTable | CoreTransferTable:
    if host_core_requested() and lazy:
        # The C++ table frees stores at the LRU end; lazy offload wants the
        # eviction end (#59383). Parity gap: Python table until ported.
        logger.warning_once("VLLM_KV_HOST_CORE=1 ignored: lazy offload")
    elif host_core_requested():
        why = core_table_unsupported(gpu, host)
        if why is None:
            logger.info_once("kv_core: host-tier transfers owned by the C++ core")
            return CoreTransferTable(gpu, host, world_size)
        logger.warning_once("VLLM_KV_HOST_CORE=1 ignored: %s", why)
    return PyTransferTable(gpu, host, world_size, stores_evict_first=lazy)
