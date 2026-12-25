# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One tier's block pools, one per backing, under one global block id space.

Page-class KV pools give each backing (FA + GDN, the draft slab) its own block
ids. The host tier mirrors every transferable backing with a host pool of its
own, and its transfers carry **global** ids: ``base[backing] + pool id``, where
the bases stack the backings in id order. Scheduler and worker derive the same
bases from the KV cache config (``backing_bases``). With one backing a global
id is the pool id, so single-pool configs are unchanged.

tetnic S5 D2 (draft window transferable), design:
progress-reports/2026-09-25-kv-core-cpp-design.md.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig


def host_draft_transfer_enabled() -> bool:
    """``VLLM_KV_HOST_DRAFT=1``: page-class pools keep every backing
    transferable (the draft slab too), so a host hit re-prefills nothing."""
    from vllm.v1.simple_kv_offload.host_settings import host_tier_settings

    return host_tier_settings().draft


def transfer_backings(config: KVCacheConfig) -> list[int]:
    """Backings that hold a transferable group's layers, in id order."""
    layers = {n for g in config.transfer_groups for n in g.layer_names}
    return sorted(
        {
            t.backing_id
            for t in config.kv_cache_tensors
            if not t.host_resident and (not layers or any(n in layers for n in t.layers))
        }
    )


def backing_num_blocks(config: KVCacheConfig, backing: int) -> int:
    for t in config.kv_cache_tensors:
        if t.backing_id == backing and not t.host_resident:
            return config.num_blocks_of(t)
    raise KeyError(f"no KV cache tensor with backing_id={backing}")


def backing_bases(config: KVCacheConfig, backings: Sequence[int]) -> dict[int, int]:
    """Global id of each backing's block 0."""
    bases: dict[int, int] = {}
    offset = 0
    for b in sorted(backings):
        bases[b] = offset
        offset += backing_num_blocks(config, b)
    return bases


def host_blocks_per_backing(
    gpu_config: KVCacheConfig,
    capacity_bytes: int,
    backings: Sequence[int],
    draft_fraction: float | None = None,
) -> dict[int, int]:
    """Host blocks per transferable backing.

    Default: every backing gets the same fraction of its GPU pool, so host
    bytes split as the GPU pools do (one backing: the old
    ``num_gpu_blocks * capacity // gpu_bytes``). ``draft_fraction``
    (``VLLM_KV_HOST_DRAFT_FRACTION``) instead gives the backings other than
    the largest one that share of the host bytes, split among them by GPU
    bytes. Scheduler and worker must pass the same value.
    """
    size = {
        b: next(t for t in gpu_config.kv_cache_tensors if t.backing_id == b).size
        for b in backings
    }
    n_gpu = {b: backing_num_blocks(gpu_config, b) for b in backings}
    if draft_fraction is None or len(backings) == 1:
        total = sum(size.values())
        return {b: max(1, n_gpu[b] * capacity_bytes // total) for b in backings}
    primary = max(backings, key=lambda b: size[b])
    others = [b for b in backings if b != primary]
    other_bytes = sum(size[b] for b in others)
    share = {primary: capacity_bytes * (1.0 - draft_fraction)}
    for b in others:
        share[b] = capacity_bytes * draft_fraction * size[b] / other_bytes
    # bytes per host block = GPU bytes per block of that backing
    return {b: max(1, int(share[b] * n_gpu[b] // size[b])) for b in backings}


class TierPools:
    """The block pools of one tier (GPU or host), one per backing, addressed
    by global ids. ``group_backings[g]`` is KV cache group g's backing."""

    def __init__(
        self, pools: Mapping[int, BlockPool], group_backings: Sequence[int]
    ) -> None:
        self.backings = sorted(pools)
        self.pools = dict(pools)
        self.group_backings = list(group_backings)
        self.base: dict[int, int] = {}
        self._starts: list[int] = []
        offset = 0
        for b in self.backings:
            self.base[b] = offset
            self._starts.append(offset)
            offset += len(self.pools[b].blocks)
        self.num_blocks = offset

    @property
    def single(self) -> bool:
        return len(self.backings) == 1

    def pool_of_group(self, group_id: int) -> BlockPool:
        return self.pools[self.group_backings[group_id]]

    def backing_of_group(self, group_id: int) -> int:
        return self.group_backings[group_id]

    def gid(self, backing: int, block_id: int) -> int:
        return self.base[backing] + block_id

    def gid_of_group(self, group_id: int, block_id: int) -> int:
        return self.base[self.group_backings[group_id]] + block_id

    def locate(self, gid: int) -> tuple[int, int]:
        """(backing, pool block id) of a global id."""
        i = bisect_right(self._starts, gid) - 1
        if i < 0 or gid >= self.num_blocks:
            raise IndexError(f"global block id {gid} outside 0..{self.num_blocks}")
        b = self.backings[i]
        return b, gid - self._starts[i]

    def backing_of(self, gid: int) -> int:
        return self.locate(gid)[0]

    def block(self, gid: int) -> KVCacheBlock:
        b, local = self.locate(gid)
        return self.pools[b].blocks[local]

    def valid(self, gid: int | None) -> bool:
        return gid is not None and 0 <= int(gid) < self.num_blocks

    def _by_pool(self, gids: Iterable[int]) -> dict[int, list[KVCacheBlock]]:
        out: dict[int, list[KVCacheBlock]] = {}
        for gid in gids:
            b, local = self.locate(gid)
            out.setdefault(b, []).append(self.pools[b].blocks[local])
        return out

    def touch(self, gids: Iterable[int]) -> None:
        for b, blocks in self._by_pool(gids).items():
            self.pools[b].touch(blocks)

    def free(self, gids: Iterable[int], evict_first: bool = False) -> None:
        """Release one ref per id; order within each pool is kept (LRU).
        evict_first: freed cached blocks go to the eviction end (their
        contents are held by another tier, upstream #59383)."""
        for b, blocks in self._by_pool(gids).items():
            self.pools[b].free_blocks(blocks)
            if evict_first:
                # Upstream #74537: keep uncached blocks ahead of evicted
                # offloaded blocks, then place cached blocks before normal LRU.
                self.pools[b].deprioritize_blocks(
                    block for block in blocks if block.block_hash is not None
                )

    def new_blocks(self, backing: int, n: int) -> list[int]:
        """Allocate n blocks from one backing's pool; global ids."""
        if n <= 0:
            return []
        base = self.base[backing]
        return [base + blk.block_id for blk in self.pools[backing].get_new_blocks(n)]

    def num_free(self, backing: int) -> int:
        return self.pools[backing].get_num_free_blocks()
