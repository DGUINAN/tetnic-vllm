# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Conversation parking policy.

Parking retains a finished conversation's KV blocks in a host-RAM store
separate from the prefix-cache CPU pool, so the next turn can restore
them instead of re-prefilling. This module is the *decision* layer only:
whether a request may park, what the park key is, LRU eviction of whole
conversations under a single budget. It knows nothing about GPU blocks
or the CPU offload tier; per-block work (chain marking, admission,
eviction of individual blocks, dest map) lives in the C++ core, which
consumes the decisions made here.

Identity: ``cache_salt`` is client-supplied only and never derived from
an access key, so a park key must carry the access-key id explicitly.
Requests without both ``session_id`` and ``access_key_id`` never park.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import NamedTuple


class ParkKey(NamedTuple):
    """What a parked conversation is identified by.

    The key is conversation identity only: ``end_block_hash`` deliberately
    is NOT part of it. Each new turn ends at a new prompt-end block, so
    keying on it would pile one stale entry per turn. The current end
    hash lives in the stored value instead, and re-admitting the same
    conversation replaces it. ``layout_fingerprint`` covers the KV-group
    layout (group kinds and page sizes) so a layout change never restores
    a stale chain.
    """

    access_key_id: str
    session_id: str
    model_id: str
    layout_fingerprint: str


@dataclass(frozen=True)
class ParkStats:
    enabled: bool
    budget_bytes: int
    used_bytes: int
    conversations: int
    admissions: int
    evictions: int
    refusals: int


class ParkingPolicy:
    """Per-request parking decisions and LRU bookkeeping.

    ``budget_bytes`` is ``--kv-park-size`` in bytes; 0 disables parking
    entirely (the default). The budget is a single-owner store: parked
    entries never count against, or borrow from, the prefix-cache CPU
    pool (``--kv-offloading-size``). Eviction is whole-conversation:
    a chain is never partially evicted, because a partial chain cannot
    be restored.
    """

    def __init__(self, budget_bytes: int = 0) -> None:
        if budget_bytes < 0:
            raise ValueError("parking budget_bytes must be >= 0")
        self.budget_bytes = int(budget_bytes)
        # key -> (end_block_hash, byte_cost, last_used monotonic seconds),
        # LRU-first order. end_block_hash is the prompt-end block of the
        # chain this entry currently holds.
        self._entries: OrderedDict[ParkKey, tuple[str, int, float]] = OrderedDict()
        self._used_bytes = 0
        self._admissions = 0
        self._evictions = 0
        self._refusals = 0

    @property
    def enabled(self) -> bool:
        return self.budget_bytes > 0

    @staticmethod
    def eligible(
        *,
        session_id: str | None,
        access_key_id: str | None,
        end_block_hash: str | None,
    ) -> bool:
        """Park only fully identified conversations ending at a real block."""
        return bool(
            session_id
            and access_key_id
            and end_block_hash
            and end_block_hash.strip()
        )

    @staticmethod
    def key(
        *,
        access_key_id: str,
        session_id: str,
        model_id: str,
        layout_fingerprint: str,
    ) -> ParkKey:
        return ParkKey(
            access_key_id=access_key_id,
            session_id=session_id,
            model_id=model_id,
            layout_fingerprint=layout_fingerprint,
        )

    def lookup(self, key: ParkKey) -> str | None:
        """Return the end_block_hash of the parked chain of this
        conversation, or ``None`` if none is parked. Refreshes LRU
        position on a hit.
        """
        if key not in self._entries:
            return None
        self._entries.move_to_end(key)
        return self._entries[key][0]

    def admit(
        self,
        key: ParkKey,
        end_block_hash: str,
        byte_cost: int,
        now: float | None = None,
    ) -> list[ParkKey]:
        """Record a parked conversation, evicting whole older conversations
        until it fits. Returns the keys evicted for this admission.

        A single conversation larger than the budget is refused: no
        partial parking. Re-admitting an existing key replaces its
        entry outright (same conversation, new prompt end) and refreshes
        LRU position: three turns of one chat are one entry, holding
        the latest turn's end hash and cost.
        """
        # Identity is enforced here, not only by `eligible` at the call site:
        # an absent access key (or session) means "no parking" and must never
        # become a shared empty-key entry. The tetnic front strips
        # client-supplied access_key_id and sets the true one; until it does,
        # no request parks.
        if not key.access_key_id or not key.session_id:
            self._refusals += 1
            return []
        if not self.enabled or byte_cost <= 0:
            self._refusals += 1
            return []
        if byte_cost > self.budget_bytes:
            self._refusals += 1
            return []
        ts = time.monotonic() if now is None else now
        if key in self._entries:
            self._used_bytes -= self._entries.pop(key)[1]
        evicted: list[ParkKey] = []
        while self._used_bytes + byte_cost > self.budget_bytes and self._entries:
            oldest_key, (_, oldest_cost, _) = self._entries.popitem(last=False)
            self._used_bytes -= oldest_cost
            self._evictions += 1
            evicted.append(oldest_key)
        self._entries[key] = (end_block_hash, byte_cost, ts)
        self._used_bytes += byte_cost
        self._admissions += 1
        return evicted

    def evict(self, key: ParkKey) -> bool:
        """Drop a parked conversation (e.g. its request was restored)."""
        if key not in self._entries:
            return False
        self._used_bytes -= self._entries.pop(key)[1]
        self._evictions += 1
        return True

    def stats(self) -> ParkStats:
        return ParkStats(
            enabled=self.enabled,
            budget_bytes=self.budget_bytes,
            used_bytes=self._used_bytes,
            conversations=len(self._entries),
            admissions=self._admissions,
            evictions=self._evictions,
            refusals=self._refusals,
        )
