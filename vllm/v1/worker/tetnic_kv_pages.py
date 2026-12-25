# SPDX-License-Identifier: Apache-2.0
"""tetnic token-block API, worker side: read / write KV *pages* of any KV cache group (attention, mamba, ...).

``kv_cache_config.kv_cache_tensors`` places each layer's page for block ``b`` at
``offset + l * layer_stride + b * block_stride`` bytes into a backing allocation (see ``KVCacheTensor``), so a page can be
copied as raw bytes with no knowledge of the layer's view shape. That makes the same code serve full-attention layers
(K/V of a block) and recurrent layers (the state saved in a block) on either model runner.

Payload order: for each KVCacheTensor (config order), for each layer in it, for each block id of its group (as given):
one page. A negative block id is skipped on write (the payload still holds its slot), so a caller can leave out
blocks the engine already caches.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from vllm.v1.kv_cache_interface import KVCacheConfig


def _tensors(cfg: KVCacheConfig):
    """[(group id, KVCacheTensor, page bytes)] in config order."""
    out = []
    for kt in cfg.kv_cache_tensors:
        name = kt.layers[0]
        gid, group = next((i, g) for i, g in enumerate(cfg.kv_cache_groups) if name in g.layer_names)
        # 12-09 merge: a group holds one spec per layer (kv_cache_specs).
        spec = group.kv_cache_specs[name]
        out.append((gid, kt, int(spec.page_size_bytes)))
    return out


def _raw(kv_by_name: dict[str, Any], kt) -> torch.Tensor:
    """The backing allocation of ``kt`` as a flat int8 tensor (every layer view shares its storage)."""
    v = kv_by_name[kt.layers[0]]
    t = v if isinstance(v, torch.Tensor) else next(x for x in v if isinstance(x, torch.Tensor))
    return torch.empty(0, dtype=torch.int8, device=t.device).set_(t.untyped_storage())


def layout(cfg: KVCacheConfig) -> dict:
    """What a payload is made of; two engines can exchange pages only when ``signature`` is equal."""
    # One spec type keeps its pre-merge name; a mixed group names every type.
    groups = ["+".join(sorted({type(s).__name__ for s in g.distinct_specs}))
              for g in cfg.kv_cache_groups]
    tens = [[gid, len(kt.layers), page, list(kt.layers)] for gid, kt, page in _tensors(cfg)]
    sig = hashlib.sha1(json.dumps([groups, tens]).encode()).hexdigest()
    return {"format": 2, "signature": sig, "groups": groups,
            "tensors": [[gid, n, page] for gid, n, page, _ in tens]}


def payload_size(cfg: KVCacheConfig, group_blocks: list[list[int]]) -> int:
    return sum(len(kt.layers) * len(group_blocks[gid]) * page
               for gid, kt, page in _tensors(cfg) if gid < len(group_blocks))


def read_pages(cfg: KVCacheConfig, kv_by_name: dict[str, Any], group_blocks: list[list[int]]) -> dict:
    chunks = []
    for gid, kt, page in _tensors(cfg):
        ids = group_blocks[gid] if gid < len(group_blocks) else []
        if not ids:
            continue
        raw = _raw(kv_by_name, kt)
        for layer in range(len(kt.layers)):
            base = kt.offset + layer * kt.layer_stride
            for b in ids:
                o = base + b * kt.block_stride
                chunks.append(raw[o:o + page].numpy().tobytes())
    return {**layout(cfg), "payload": b"".join(chunks)}


def write_pages(cfg: KVCacheConfig, kv_by_name: dict[str, Any], group_blocks: list[list[int]],
                signature: str, payload: bytes) -> int:
    """Write ``payload`` (as read_pages produced it for the same group layout) into ``group_blocks``' pages.
    Returns the bytes written. Nothing is written when the signature or the payload size does not match."""
    lay = layout(cfg)
    if signature != lay["signature"]:
        raise ValueError(f"tetnic pages: payload layout {signature} != this engine's {lay['signature']}")
    need = payload_size(cfg, group_blocks)
    if len(payload) != need:
        raise ValueError(f"tetnic pages: payload is {len(payload)} bytes, the block lists need {need}")
    off = written = 0
    src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    for gid, kt, page in _tensors(cfg):
        ids = group_blocks[gid] if gid < len(group_blocks) else []
        if not ids:
            continue
        raw = _raw(kv_by_name, kt)
        for layer in range(len(kt.layers)):
            base = kt.offset + layer * kt.layer_stride
            for b in ids:
                if b >= 0:
                    o = base + b * kt.block_stride
                    raw[o:o + page].copy_(src[off:off + page].view(torch.int8))
                    written += page
                off += page
    _drop_mirrors({b for ids in group_blocks for b in ids if b >= 0})
    return written


def _drop_mirrors(block_ids: set[int]) -> int:
    """Forget device-side KV mirrors (vllm_vulkan) keyed by a block we just rewrote. A mirror is keyed by the first
    block of a request and is only ever fed the K/V rows the CPU path computes, never read back from this cache, so
    one left under a reused block id would hand an old prompt's K/V to the prefix hit that now owns the block."""
    import gc  # noqa: PLC0415

    dropped = 0
    for o in gc.get_objects():
        if getattr(type(o), "__module__", "").startswith("vllm_vulkan"):
            m = getattr(o, "__dict__", {}).get("mirrors")
            if isinstance(m, dict):
                for b in block_ids:
                    dropped += m.pop(b, None) is not None
    return dropped
