# SPDX-License-Identifier: Apache-2.0
"""KV zones: a copy-on-write page keeps its INT8 shadow (tetnic end-of-turn resume).

A prefix hit ending inside a page copies that page; before this, the copy's
shadow was dropped and the resumed turn read its newest page as INT4.
"""

from vllm.v1.attention.ops.kv_zone_shadow import ShadowPool, ZoneWrite

BS = 4


def _pool(shadows=4):
    return ShadowPool(num_blocks=16, num_shadows=shadows, block_size=BS, sink=1, recent=8)


def test_copy_gives_destination_its_own_shadow():
    p = _pool()
    p.step([ZoneWrite(block_ids=[0, 1], start=0, n=8)])  # pages 0 (sink) and 1 (recent)
    src_shadow = int(p.shadow_of[1])
    assert src_shadow >= 0
    changes, rows = p.copy([(1, 5)])
    dst_shadow = int(p.shadow_of[5])
    assert dst_shadow >= 0 and dst_shadow != src_shadow
    assert rows == [(src_shadow, dst_shadow)]
    assert changes == {5: dst_shadow}
    assert int(p.shadow_of[1]) == src_shadow  # the source keeps its shadow
    assert p.reads_int8([0, 5], t=6, seq_len=8)


def test_source_without_shadow_copies_nothing_and_clears_destination():
    p = _pool()
    p.step([ZoneWrite(block_ids=[3], start=0, n=4)])  # page 3 gets a shadow
    assert int(p.shadow_of[3]) >= 0
    changes, rows = p.copy([(7, 3)])  # 7 has none: 3's old shadow is stale
    assert rows == [] and int(p.shadow_of[3]) == -1 and changes == {3: -1}


def test_full_pool_never_evicts_the_source_it_copies_from():
    p = _pool(shadows=2)
    p.step([ZoneWrite(block_ids=[0, 1], start=0, n=8)])
    p.step([ZoneWrite(block_ids=[2], start=0, n=1)])  # pool may evict; t advances
    src = 1 if int(p.shadow_of[1]) >= 0 else 0
    s_src = int(p.shadow_of[src])
    _, rows = p.copy([(src, 9)])
    assert int(p.shadow_of[src]) == s_src
    assert all(a == s_src for a, _ in rows)


def test_make_zone_driver_reads_the_group_block_size(monkeypatch):
    """KVCacheGroup has no kv_cache_spec since the upstream merge (it carries
    kv_cache_specs + block_size): Marvin's trunk start died in make_zone_driver
    with AttributeError (2026-12-15). The driver gets the group's block size."""
    import torch

    from vllm.v1.attention.ops import kv_zone_shadow
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVQuantMode,
    )

    seen = {}

    class FakeDriver:
        def __init__(self, impls, caches, block_size, seats, device, *rest):
            seen.update(block_size=block_size, seats=seats, layers=len(impls))

    monkeypatch.setattr(kv_zone_shadow, "ZoneDriver", FakeDriver)
    monkeypatch.setenv("VLLM_KV_ZONES", "1")
    layer = type("L", (), {})()
    layer.impl = type("I", (), {"_kv_quant_mode": KVQuantMode.INT4_PER_TOKEN_HEAD})()
    layer.kv_cache = torch.zeros(4)
    spec = AttentionSpec(
        block_size=3200, num_kv_heads=2, head_size=256, dtype=torch.float16
    )
    group = KVCacheGroup(
        kv_cache_specs={"layers.3.attn": spec},
        manager_config=FullAttentionManager.layer_config(spec).manager_config,
        block_size=3200,
    )
    config = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group])

    drv = kv_zone_shadow.make_zone_driver({"layers.3.attn": layer}, config, 4, "cpu")

    assert drv is not None and drv.group == 0
    assert seen == {"block_size": 3200, "seats": 4, "layers": 1}
