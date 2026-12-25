# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import CacheConfig
from vllm.platforms.interface import round_prefix_cache_retention


@pytest.mark.parametrize(
    ("retention", "block_size", "expected"),
    [
        (0, 1616, 0),  # disabled stays disabled
        (1616, 1616, 1616),  # already a multiple
        (1648, 1616, 3232),  # TP=2 GGUF INT8 prod shape
        (1648, 1648, 1648),  # TP=1 shape: unchanged
        (1648, 3184, 3184),  # int4 KV doubles the block
    ],
)
def test_round_prefix_cache_retention(retention, block_size, expected):
    cache_config = CacheConfig(prefix_cache_retention_interval=retention)
    round_prefix_cache_retention(cache_config, block_size)
    assert cache_config.prefix_cache_retention_interval == expected


def test_round_prefix_cache_retention_is_idempotent():
    # EngineCore rounds again after the workers did (multiproc executor);
    # a second pass with the same block must not move the value.
    cache_config = CacheConfig(prefix_cache_retention_interval=1648)
    round_prefix_cache_retention(cache_config, 1616)
    round_prefix_cache_retention(cache_config, 1616)
    assert cache_config.prefix_cache_retention_interval == 3232
