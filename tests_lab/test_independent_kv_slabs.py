#!/usr/bin/env python3
"""Independent LBNHC slabs: draft must not raise FA tokens.

CPU only. Do not bounce production.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.v1.core.kv_cache_planning import (
    _groups_use_independent_slabs,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
    unify_kv_cache_spec_page_size,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
from vllm.v1.worker.utils import allocate_kv_cache


def _target():
    return FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )


def _draft():
    return replace(
        SlidingWindowSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float16,
            sliding_window=1024,
        ),
        non_causal_multi_token_decode=True,
    )


def main() -> int:
    target = _target()
    draft = _draft()
    assert draft.page_size_bytes == 2 * target.page_size_bytes
    unified = unify_kv_cache_spec_page_size(
        {"target_attn": target, "draft_attn": draft}
    )
    assert unified["target_attn"].block_size == 16, unified["target_attn"]
    assert unified["draft_attn"].block_size == 16
    assert unified["target_attn"].page_size_bytes == target.page_size_bytes
    assert unified["draft_attn"].page_size_bytes == draft.page_size_bytes

    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=256))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = get_kv_cache_groups(vllm_config, unified)
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    assert _groups_use_independent_slabs(groups, layout), layout
    cfg = get_kv_cache_config_from_groups(vllm_config, groups, 8 * 1024 * 1024)
    backing = {t.backing_id for t in cfg.kv_cache_tensors}
    assert backing == {0, 1}, backing
    n_by_layer = {
        t.layers[0]: cfg.num_blocks_of(t) for t in cfg.kv_cache_tensors if t.layers
    }
    assert n_by_layer["target_attn"] >= 256 // 16, n_by_layer
    caches = allocate_kv_cache(cfg, torch.device("cpu"), layout, None)
    assert caches["target_attn"].untyped_storage().data_ptr() != caches[
        "draft_attn"
    ].untyped_storage().data_ptr()
    print("PASS independent KV slabs (draft does not raise FA tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
