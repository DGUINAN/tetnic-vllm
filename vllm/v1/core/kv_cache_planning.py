# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning: grouping, sizing, and memory-fit logic."""

import math
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from functools import partial, reduce
from typing import TYPE_CHECKING, Any

from vllm.config import SpeculativeConfig, VllmConfig
from vllm.logger import init_logger
from vllm.utils.collection_utils import chunk_list
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import format_gib
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_config_builder import (
    KVCacheConfigBuilder,
    get_kv_cache_config_builder,
)
from vllm.v1.core.kv_cache_utils import (
    _kv_cache_device_name,
    update_kv_cache_capacity,
)
from vllm.v1.core.kv_pool_mode import _pools_forced_upstream
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import (
    create_hisparse_layout,
    get_hisparse_host_pool_bytes,
    get_hisparse_kv_cache_config,
    get_hisparse_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheStage,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    compute_layout_strides,
)

if TYPE_CHECKING:
    from vllm.v1.worker.worker_base import CompilationTimes


logger = init_logger(__name__)


def _host_offload_bytes(vllm_config: VllmConfig) -> int:
    """Native `--kv-offloading-size` in bytes, or 0."""
    offload_gib = getattr(
        getattr(vllm_config, "cache_config", None), "kv_offloading_size", None
    )
    return int(float(offload_gib) * (1 << 30)) if offload_gib else 0
# Auto-fit warns when it reduces max_model_len below this many tokens, since
# common requests may not fit.
AUTO_FIT_SHORT_MAX_MODEL_LEN = 8192


def _more_kv_cache_memory_hint(
    vllm_config: VllmConfig, after_warmup: bool = False
) -> str:
    """How the user can make room for the KV cache, for error messages.
    after_warmup: the KV cache was sized after CUDA graph capture and warmup."""
    cache_config = vllm_config.cache_config
    if cache_config.enable_extensible_kv_cache:
        used_by = "the model and its activations"
        graphs_hint = ""
        if after_warmup:
            used_by = "the model, its activations, CUDA graphs and warmup"
            graphs_hint = (
                " CUDA graphs take less with fewer or smaller capture sizes in "
                "the compilation config."
            )
        utilization = cache_config.resolved_gpu_memory_utilization
        if utilization < 1.0:
            return (
                f"The KV cache gets what is left after {used_by} within "
                f"`gpu_memory_utilization`={utilization}; increase it (with the "
                "extensible KV cache it defaults to 1.0) or decrease "
                f"`max_model_len` or `max_num_seqs`.{graphs_hint}"
            )
        return (
            "The extensible KV cache already takes all device memory left after "
            f"{used_by}; decrease `max_model_len` or `max_num_seqs`, or the "
            f"model needs a device with more memory.{graphs_hint}"
        )
    return (
        "Try increasing `gpu_memory_utilization` when initializing the engine "
        "(this flag also controls CPU memory reservation on the CPU backend, "
        "despite its name)."
    )


def _check_enough_kv_cache_memory(
    available_memory: int,
    get_needed_memory: Callable[[], int],
    max_model_len: int,
    estimate_max_model_len: Callable[[int], int],
    hint: str = "",
    host_offload_bytes: int = 0,
):
    if available_memory <= 0:
        raise ValueError(
            f"No available memory for the cache blocks. {hint} "
            "See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            "for more details."
        )

    needed_memory = get_needed_memory()

    if needed_memory > available_memory:
        # From: 1Cat production 262k = GPU working set + native host offload.
        # v0.21 assumes every max_model_len page stays on GPU. Kill:
        # VLLM_KV_OFFLOAD_COVER_MAX_LEN=0.
        cover = (
            host_offload_bytes > 0
            and needed_memory <= available_memory + host_offload_bytes
            and os.environ.get("VLLM_KV_OFFLOAD_COVER_MAX_LEN", "1") != "0"
        )
        if cover:
            logger.warning(
                "GPU KV %s GiB < %s GiB needed for max_model_len %s; "
                "native host offload %s GiB covers the rest (working set "
                "stays on GPU). Set VLLM_KV_OFFLOAD_COVER_MAX_LEN=0 to "
                "keep the old start wall.",
                format_gib(available_memory),
                format_gib(needed_memory),
                max_model_len,
                format_gib(host_offload_bytes),
            )
            return
        estimated_max_len = estimate_max_model_len(available_memory)
        estimated_msg = ""
        if estimated_max_len > 0:
            estimated_msg = (
                "Based on the available memory, "
                f"the estimated maximum model length is {estimated_max_len}. "
            )

        raise ValueError(
            f"To serve at least one request with the model's max seq len "
            f"({max_model_len}), ({format_gib(needed_memory)} GiB KV "
            f"cache is needed, which is larger than the available KV cache "
            f"memory ({format_gib(available_memory)} GiB). {estimated_msg}"
            f"{hint} Decreasing `max_model_len` also reduces what is needed. "
            f"See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            f"for more details."
        )


def max_memory_usage_bytes(
    vllm_config: VllmConfig, layer_configs: Iterable[KVCacheLayerConfig]
) -> int:
    """Get the maximum memory usage in bytes for the given KV cache specs."""
    return sum(layer.max_memory_usage_bytes(vllm_config) for layer in layer_configs)


def estimate_max_model_len(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    available_memory: int,
) -> int:
    """Estimates the maximum model length that can fit in the available memory
    using binary search.

    This function temporarily modifies max_model_len during estimation but
    restores the original value before returning, ensuring no side effects.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: The KV cache config of each attention layer in the model
        available_memory: Memory available for KV cache in bytes.

    Returns:
        The estimated maximum model length that can fit in the available memory.

    """
    # Save the original max_model_len to restore after estimation
    original_max_model_len = vllm_config.model_config.max_model_len

    # Define a function to check if a given model length fits in memory
    def fits_in_memory(model_len: int) -> bool:
        # Temporarily modify the max_model_len for this calculation
        vllm_config.model_config.max_model_len = model_len
        # Calculate memory needed for the given model length
        memory_needed = max_memory_usage_bytes(vllm_config, layer_configs.values())
        return memory_needed <= available_memory

    try:
        # Binary search for the maximum model length
        left, right = 1, original_max_model_len

        # If even the smallest model length doesn't fit, return 0
        if not fits_in_memory(left):
            return 0

        # Binary search for the maximum model length that fits
        result = 1
        while left <= right:
            mid = (left + right) // 2
            if fits_in_memory(mid):
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return result
    finally:
        # Always restore the original max_model_len to avoid side effects
        vllm_config.model_config.max_model_len = original_max_model_len


def check_enough_kv_cache_memory(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    available_memory: int,
):
    """Checks whether `available_memory` is enough for the KV cache to hold at
    least one request with the model's max_model_len.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: The KV cache config of each attention layer in the model
        available_memory: Memory available for KV cache in bytes.

    Raises:
        ValueError: If there is not enough memory available for the KV cache.

    """
    # No need to check for available memory if there are no KV cache layers
    if layer_configs:
        # Reserve the null block BlockPool permanently holds back, so the check
        # plans against usable blocks, as in get_kv_cache_configs. Group a copy
        # of the specs since grouping may unify them in-place.
        groups = get_kv_cache_groups(vllm_config, dict(layer_configs))
        check_memory = (
            available_memory - _pool_bytes_per_block(vllm_config, groups)
            if groups
            else available_memory
        )
        _check_enough_kv_cache_memory(
            check_memory,
            lambda: max_memory_usage_bytes(vllm_config, layer_configs.values()),
            vllm_config.model_config.max_model_len,
            lambda am: estimate_max_model_len(vllm_config, layer_configs, am),
            _more_kv_cache_memory_hint(vllm_config),
            host_offload_bytes=_host_offload_bytes(vllm_config),
        )


def can_share_block_table(layer_configs: dict[str, KVCacheLayerConfig]) -> bool:
    """Whether the layers can form one KV cache group: one manager policy, block
    size and DCP sharding, with layouts the manager accepts side by side."""
    first = next(iter(layer_configs.values()))
    specs = [lc.spec for lc in layer_configs.values()]
    return (
        all(lc.manager_config == first.manager_config for lc in layer_configs.values())
        and len({(spec.block_size, spec.dcp_sharded) for spec in specs}) == 1
        and first.manager_cls.can_share_block_table(specs)
    )


def _bucket_layers(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[dict[str, KVCacheLayerConfig]]:
    """Greedily bucket layers that can share a block table, in layer order."""
    buckets: list[dict[str, KVCacheLayerConfig]] = []
    for name, layer_config in layer_configs.items():
        for bucket in buckets:
            if can_share_block_table({**bucket, name: layer_config}):
                bucket[name] = layer_config
                break
        else:
            buckets.append({name: layer_config})
    return buckets


def may_override_num_blocks(vllm_config: VllmConfig, num_blocks: int) -> int:
    """Override the number of kv cache blocks if `num_gpu_blocks_override` is set.
    The override is logged once, at the call site in `get_kv_cache_configs`.
    """
    # getattr: upstream HiSparse tests pass a cache_config stub without the knob.
    override = getattr(vllm_config.cache_config, "num_gpu_blocks_override", None)
    if override is not None:
        num_blocks = override
    return num_blocks


def _pool_bytes_per_block(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int:
    """Bytes consumed by one block in the worker's KV cache pool, mirroring
    the divisor used by `get_kv_cache_config_from_groups` to convert
    `available_memory` into `num_blocks`. Used to compute the effective KV cache
    capacity once `num_gpu_blocks_override` is applied.

    Overlay (uniform page bytes, or BLHNC packed mixed pages): max group.
    Page-class pools (mixed native pages): sum over classes of the class max —
    each id exists once per pool.
    """
    # Host-resident groups (HiSparse) live in host memory: never device bytes.
    kv_cache_groups = [group for group in kv_cache_groups if not group.host_resident]
    if _groups_use_independent_slabs(
        kv_cache_groups, _layout_if_resolved(vllm_config)
    ) and not _pools_forced_upstream():
        class_bytes: dict[int, int] = {}
        for group, b in zip(kv_cache_groups, _page_class_backings(kv_cache_groups)):
            class_bytes[b] = max(class_bytes.get(b, 0), _group_native_bytes(group))
        return sum(class_bytes.values())
    return _get_kv_cache_bytes_per_block(
        kv_cache_groups, _layout_if_resolved(vllm_config)
    )


def _pool_bytes_per_block_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Bytes consumed by one block in the worker's device KV cache pool.

    Core places one block with the builder and reads the size of its single
    device backing. A placement with several device allocations declares the
    value through `KVCacheConfigBuilder._get_pool_bytes_per_block`. HiSparse
    keeps the pure computation, since probing its placement would check the host
    pool against `max_model_len` before auto-fit shortens it.
    `num_gpu_blocks_override` is suppressed so it cannot inflate the probe.
    """
    if not kv_cache_groups:
        return 0
    if vllm_config.attention_config.hisparse_config is not None:
        return _pool_bytes_per_block(vllm_config, kv_cache_groups)
    pool_bytes = builder._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
    if pool_bytes is not None:
        return pool_bytes
    saved_override = vllm_config.cache_config.num_gpu_blocks_override
    vllm_config.cache_config.num_gpu_blocks_override = None
    try:
        probe = builder.get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks=1
        )
    finally:
        vllm_config.cache_config.num_gpu_blocks_override = saved_override
    backing_sizes = {
        tensor.size for tensor in probe.kv_cache_tensors if not tensor.host_resident
    }
    if len(backing_sizes) != 1:
        raise ValueError(
            "KV cache tensors must share one device backing allocation, but got "
            f"sizes {sorted(backing_sizes)}. Override "
            "KVCacheConfigBuilder._get_pool_bytes_per_block() for placements "
            "with several device allocations."
        )
    return backing_sizes.pop()


def get_uniform_page_size(kv_cache_specs: Iterable[KVCacheSpec]) -> int:
    """Get the page size of the KV cache."""
    page_sizes = {layer.page_size_bytes for layer in kv_cache_specs}
    assert len(page_sizes) == 1
    return page_sizes.pop()


def _is_draft_kv_spec(spec: KVCacheSpec) -> bool:
    """DFlash/DSpark draft attention. Must not set the hybrid unify max."""
    return bool(getattr(spec, "non_causal_multi_token_decode", False))
def unify_kv_cache_spec_page_size(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Unify the page size of the given KVCacheSpec. If the page size of all layers
    are the same, return the original KVCacheSpec. If not same, unify the page
    size by increasing the block size of layers with smaller page size. Two
    cases cannot be unified by block size alone and pad their physical page to
    the maximum instead: Mamba layers, whose page size comes from state shapes
    and is independent of block size; and non-MLA attention layers whose page
    does not evenly divide the maximum (the padded page is read through a
    strided view). MLA is excluded because sparse MLA indexes the cache in
    whole token rows (see `flat_kv_row_view`), so its block stride can only
    be padded by its own row-aligned `alignment`, not to an arbitrary page
    size. Raise NotImplementedError if failed to unify the page size;
    `get_kv_cache_groups` catches it to try the full-allocation fallback
    (e.g. MLA next to an incompatible sliding-window draft).

    Draft layers (``non_causal_multi_token_decode``) must not raise the target
    page. Decision: ``vllm/v1/core/INDEPENDENT_KV_SLABS.md``. From:
    ``hybrid_unify_max_page``. Cycle 8/22 doubled FA tokens so a 2×-byte fp16
    draft page could overlay on LBNHC; prefix then waited on LCM 3296. A larger
    draft page stays native; mixed bytes become independent
    slabs, not a token doubling.

    Args:
        layer_configs: The KV cache config of each attention layer in the model

    Returns:
        The updated KVCacheSpec with the same page_size_bytes among target
        layers. Draft may keep a larger native page.

    """
    page_sizes = {layer.spec.page_size_bytes for layer in layer_configs.values()}
    if len(page_sizes) <= 1:
        # All layers have the same page size, no need to unify.
        return layer_configs

    from vllm.v1.core.kv_cache_pages import hybrid_unify_max_page

    pages = [layer_config.spec.page_size_bytes for layer_config in layer_configs.values()]
    is_draft = [_is_draft_kv_spec(layer_config.spec) for layer_config in layer_configs.values()]
    # Target max. Draft must not raise it.
    max_page_size = hybrid_unify_max_page(pages, is_draft)
    new_layer_configs = {}
    for layer_name, layer_config in layer_configs.items():
        layer_spec = layer_config.spec
        if _is_draft_kv_spec(layer_spec) and layer_spec.page_size_bytes > max_page_size:
            # Native draft page. Independent LBNHC slab, not token doubling.
            new_layer_configs[layer_name] = layer_config
            continue
        if layer_spec.page_size_bytes == max_page_size:
            new_layer_configs[layer_name] = layer_config
            continue
        if isinstance(layer_spec, MambaSpec):
            # MambaSpec's page size is determined by its state shapes and does
            # not scale with block_size, so pad the page instead. This is the
            # same padding mechanism the platform uses to align Mamba pages
            # with the main model's attention page size; it is needed here
            # when another layer (e.g. from a draft model) has a larger page
            # than the already-aligned Mamba page.
            new_spec: KVCacheSpec = replace(layer_spec, page_size_padded=max_page_size)
        elif isinstance(layer_spec, AttentionSpec) and not isinstance(
            layer_spec, MLAAttentionSpec
        ):
            # Re-evaluate from the unpadded page first so prior page_size_padded
            # alignment neither blocks integer scaling nor amplifies waste.
            unpadded_page_size = layer_spec.unpadded_page_size_bytes
            if max_page_size % unpadded_page_size == 0:
                ratio = max_page_size // unpadded_page_size
                new_spec = replace(
                    layer_spec,
                    block_size=layer_spec.block_size * ratio,
                    page_size_padded=None,
                )
            elif max_page_size % layer_spec.page_size_bytes == 0:
                ratio = max_page_size // layer_spec.page_size_bytes
                new_spec = replace(
                    layer_spec,
                    block_size=layer_spec.block_size * ratio,
                    page_size_padded=max_page_size,
                )
            else:
                new_spec = replace(layer_spec, page_size_padded=max_page_size)
        else:
            layer_page_size = layer_spec.page_size_bytes
            if max_page_size % layer_page_size == 0:
                ratio = max_page_size // layer_page_size
                new_spec = replace(layer_spec, block_size=layer_spec.block_size * ratio)
            else:
                raise NotImplementedError(
                    f"Layer {layer_name}: page size is not divisible by the "
                    "maximum page size and cannot be padded. Padding is only "
                    "supported for non-MLA attention layers."
                )
        assert new_spec.page_size_bytes == max_page_size
        new_layer_configs[layer_name] = replace(layer_config, spec=new_spec)
    return new_layer_configs


def is_kv_cache_type_attention_free(configs: dict[str, KVCacheLayerConfig]) -> bool:
    # configs is an empty dict for attention free models
    return not configs


def _get_kv_cache_groups_uniform_page_size(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Generates the KV cache groups for hybrid models with multiple
    attention types but still with a uniform page size (physical memory per
    block per layer) for all layers.

    Detailed explanation about kv cache management of hybrid models:
    The layers in the models are repeated with some patterns, e.g., a model
    with 10 full attention layers and 20 sliding window attention layers can be
    regarded as repeating the pattern (1 * full, 2 * sw) 10 times.
    The KVCacheManager allocates different block tables for each of the 3 layers
    in the pattern, and repeats each of them 10 times to generate the
    block_table for the 30 layers in the model.
    Therefore, we can group the layers in the model into 3 kv_cache_groups, each
    of which contains 10 layers in the model.
    The KVCacheManager allocates the block_table for each group based on its
    kv_cache spec, and the model runner applies the block table to each layer
    in the group.
    For example:
    1. A model only uses full attention. The pattern is
    (num_hidden_layers * full), so there is only one group and the block table
    is shared by all layers.
    2. A model with 10 full attention layers and 20 sliding window
    attention layers. There are 3 layers in the pattern (1 * full, 2 * sw), so
    there are 3 kv_cache_groups, each of which represents 10 layers.

    To simplify the implementation, we make the following assumptions:
    1. Physical memory per block: Must be the same across all KV cache groups.
    Breaking this assumption is non-trivial due to memory fragmentation concerns
    when allocating blocks of different sizes.
    2. Tokens per block (block_size): Currently, we directly use
    `CacheConfig.block_size` for all layers. It can be extended to vary by KV
    cache group, but within each KV cache group, all layers must share the same
    block size.
    3. Physical memory per token per layer: This property is decided by model
    config. Currently we only support models that have the same physical memory
    per token per layer for all layers. Can be relaxed with a simple extension,
    but still need to keep physical memory per block the same for all groups.
    4. Number of layers per group: Currently assumed the same for all layers.
    Can be relaxed with a simple extension, but still need to keep physical
    memory per block the same for all groups.
    5. Attention type within groups: All layers in a group must share the same
    attention type. One exception is that, when
    `--disable-hybrid-kv-cache-manager` is true, the single group for full
    attention layers may also include attention layers using sliding window or
    LLaMA 4 local attention. See `unify_hybrid_kv_cache_specs` for more details.
    6. Support for multiple attention types: The design for most components is
    general to an arbitrary number of attention types. But
    `find_longest_cache_hit` only supports one attention type or two
    types of full-attention plus exactly one another type. The general
    implementation of this function is feasible but we don't know how to
    implement it cleanly yet.

    As we assume tokens per block, physical memory per token per layer, and
    number of layers per group are the same now, we can ensure that physical
    memory per block is the same for all groups.

    Args:
        layer_configs: The KV cache config of each attention layer in the model
    Returns:
        The generated KVCacheGroups

    """
    # Group all layers that can share a block table.
    # E.g., 2 full attention layers and 3 sliding window attention layers,
    # -> (full.0, full.1), (sw.0, sw.1, sw.2).
    layer_buckets = [list(bucket) for bucket in _bucket_layers(layer_configs)]
    spec_buckets = [
        [layer_configs[n].spec for n in layers] for layers in layer_buckets
    ]

    # Split each group into smaller groups, to make the number of layers in each
    # group identical. Add padding to the last group of each type if necessary.
    # E.g., (full.0, full.1), (sw.0, sw.1, sw.2)
    # split to 3 groups with 2 layers each:
    # (full.0, full.1), (sw.0, sw.2), (sw.1, padding).
    # FIXME(Chen): At the moment of writing this code (2025-06-02), all
    # open-source hybrid model follows a n:1 pattern between different attention
    # types (e.g., Gemma3 5:1 between sw and full, LLaMA4 3:1 between local and
    # full), so we can use the "1" in the n:1 pattern as the group size, which
    # is the minimum number of layers among all attention types. Need a better
    # strategy if we want to support more complex patterns (e.g., 20 full + 30
    # sw, where the group size should be 10).
    def _bucket_is_draft(layers: list[str], specs: list[KVCacheSpec]) -> bool:
        # DFlash/DSpark draft layers are extra, not a repeat of the target
        # n:1 hybrid pattern. Cycle 8: 5 draft SWA layers made group_size=5,
        # padded FA/mamba, and unified the hybrid LCM to 3296 so an 1852-token
        # prefix could not hit (Cycle 6 LCM was 1568).
        if any(
            getattr(spec, "non_causal_multi_token_decode", False) for spec in specs
        ):
            return True
        # Upstream #68533: a draft-only sliding-window bucket (tail-only
        # drafter) is bounded by its window, so it must not size the groups.
        # Unbounded draft-only buckets (MQA drafters) still count.
        return all(layer_configs[n].is_draft for n in layers) and issubclass(
            layer_configs[layers[0]].manager_cls, SlidingWindowManager
        )

    from vllm.v1.core.kv_cache_pages import hybrid_group_pattern

    counts = [len(layers) for layers in layer_buckets]
    draft_flags = [
        _bucket_is_draft(layers, specs)
        for layers, specs in zip(layer_buckets, spec_buckets)
    ]
    group_size, groups_per_bucket = hybrid_group_pattern(counts, draft_flags)
    grouped_layers = []
    for layers, is_draft, num_groups in zip(
        layer_buckets, draft_flags, groups_per_bucket
    ):
        # Draft buckets stay one group of their own layer count. Do not pad
        # them to the target pattern or split the target to the draft count.
        size = len(layers) if is_draft else group_size
        num_padding_layers = size - len(layers) % size
        if num_padding_layers != size:
            logger.warning(
                "Add %d padding layers, may waste at most %.2f%% KV cache memory",  # noqa
                num_padding_layers,
                num_padding_layers / len(layers) * 100,
            )
        # In PP case, say if we have
        # - stage 0: full.0, sw.0, sw.1
        # - stage 1: full.1, sw.2, sw.3
        # We should have 3 groups: (full.0, full.1), (sw.0, sw.2), (sw.1, sw.3)
        # It can't be (full.0, full.1), (sw.0, sw.1), (sw.2, sw.3) because
        # the 3 groups in stage 0 will be (full.0), (sw.0, sw.1), (empty group)
        # and it will be padded to (full.0, padding), (sw.0, sw.1),
        # (padding, padding) to ensure the number of layers in each group is
        # the same and will cause memory waste.
        # To avoid this, we assign layers[i::num_groups] to the i-th group
        # instead of layers[i * group_size: (i + 1) * group_size]
        for i in range(num_groups):
            grouped_layers.append(layers[i::num_groups])
    return [
        KVCacheGroup.from_layers({name: layer_configs[name] for name in names})
        for names in grouped_layers
    ]


def _get_layer_block_stride(spec: KVCacheSpec) -> int:
    """A layer-outer block stride: the page padded to its alignment."""
    return round_up(spec.page_size_bytes, spec.get_block_stride_alignment())


def _group_native_bytes(group: KVCacheGroup) -> int:
    """Bytes one block id takes in this group's layer-outer slab."""
    return sum(
        _get_layer_block_stride(group.kv_cache_specs[layer_name])
        for layer_name in group.layer_names
    )


def _group_needed_pages(vllm_config: VllmConfig, group: KVCacheGroup) -> int:
    """Pages one max-len request holds in this group (FA=full context, SWA=window)."""
    return math.ceil(group.max_memory_usage_bytes(vllm_config) / group.page_size_bytes)


def _group_page_bytes(group: KVCacheGroup) -> int | None:
    """The one native page size of this group's layers, or None if mixed."""
    pages = {spec.page_size_bytes for spec in group.kv_cache_specs.values()}
    return pages.pop() if len(pages) == 1 else None


def _page_class_keys(kv_cache_groups: list[KVCacheGroup]) -> list[int]:
    """Pool key per group: its native page bytes (mixed pages: a solo key).

    Target FA and GDN share 1,687,552 B pages on this pack, so they draw block
    ids from one pool (a short chat does not reserve a full-context FA slab).
    The fp16 draft page is 2x and keeps its own slab (Cycle 22: never overlay
    FA+draft).
    """
    keys: list[int | None] = []
    for i, group in enumerate(kv_cache_groups):
        if not group.layer_names:
            # No layers on this rank (PP): joins a class, adds no bytes.
            keys.append(None)
            continue
        page = _group_page_bytes(group)
        keys.append(page if page is not None else -(i + 1))
    home = next((k for k in keys if k is not None), 0)
    return [home if k is None else k for k in keys]


def _page_class_backings(kv_cache_groups: list[KVCacheGroup]) -> list[int]:
    ids: dict[int, int] = {}
    return [ids.setdefault(k, len(ids)) for k in _page_class_keys(kv_cache_groups)]


def _group_seat_pages(vllm_config: VllmConfig, group: KVCacheGroup) -> int | None:
    """Pages one running request holds in this group; None if it grows with len."""
    specs = list(group.kv_cache_specs.values())
    if all(isinstance(s, MambaSpec) for s in specs):
        return _group_needed_pages(vllm_config, group)
    if not issubclass(group.manager_cls, (SlidingWindowManager, ChunkedLocalAttentionManager)):
        return None
    sched = vllm_config.scheduler_config
    chunk = sched.max_num_batched_tokens
    if sched.long_prefill_token_threshold > 0:
        chunk = min(
            chunk,
            max(
                sched.long_prefill_token_threshold,
                1 + vllm_config.num_speculative_tokens,
            ),
        )
    in_flight = vllm_config.max_in_flight_tokens
    max_len = vllm_config.model_config.max_model_len
    bounded: list[KVCacheGroup] = [group]
    per_seat = max(
        g.manager_cls.max_admission_blocks(g.manager_config, g.block_size, in_flight, max_len)
        for g in bounded
    )
    if os.environ.get("VLLM_KV_SWA_SHARED_CHUNK", "0") == "1":
        per_seat = min(per_seat, _shared_chunk_seat_pages(vllm_config, bounded, chunk))
    return _scale_swa_seat_pages(per_seat)


def _scale_swa_seat_pages(per_seat: int) -> int:
    """VLLM_KV_SWA_POOL_SCALE (default 1.0): window-bounded pools (the DFlash2
    draft's SWA slab) are sized for the running seats only, so a finished
    request's window pages are evicted as soon as a seat needs a page. A hybrid
    prefix hit needs every group, so the next turn's hit collapses (window D
    2026-11-01: 4 conversations x 6 turns, 9.7% of prompt tokens cached, many
    turns 0). A scale > 1 leaves room to keep cached windows."""
    raw = os.environ.get("VLLM_KV_SWA_POOL_SCALE", "1").strip()
    try:
        scale = float(raw)
    except ValueError as e:
        raise ValueError(f"VLLM_KV_SWA_POOL_SCALE={raw!r}: expected a number") from e
    if scale < 1.0:
        raise ValueError("VLLM_KV_SWA_POOL_SCALE must be >= 1")
    return per_seat if scale == 1.0 else math.ceil(per_seat * scale)


def _shared_chunk_seat_pages(
    vllm_config: VllmConfig,
    specs: list[KVCacheGroup],
    chunk: int,
) -> int:
    """Seat pages for a window-bounded group when the prefill chunk is shared.

    The per-seat bound reserves window + one full chunk for every seat, but
    the scheduler schedules at most one batch across all requests per step.
    Out-of-window pages are freed at a request's next allocation (processed-
    token basis), so a request holds window + the tokens of its last
    scheduled step until it is scheduled again. Pool = every seat's window
    (plus a decode step) + two steps of the whole batch (this step and the
    previous one, per concurrent batch) + one partial page per seat. Never
    below one request's runtime admission cap (vLLM #39734: a request the
    pool cannot hold would never be admitted), never above the per-seat bound.
    """
    seats = max(1, vllm_config.scheduler_config.max_num_seqs)
    batches = vllm_config.max_concurrent_batches
    max_len = vllm_config.model_config.max_model_len
    step_tokens = min(
        vllm_config.scheduler_config.max_num_batched_tokens, seats * chunk
    )
    decode = batches * (1 + vllm_config.num_speculative_tokens)
    pages = 0
    for s in specs:
        window = s.manager_cls.max_admission_blocks(s.manager_config, s.block_size, decode, max_len)
        shared = cdiv(2 * batches * step_tokens, s.block_size) + seats
        cap = s.manager_cls.max_admission_blocks(
            s.manager_config, s.block_size, vllm_config.max_in_flight_tokens, max_len
        )
        pages = max(pages, window + cdiv(shared, seats), cdiv(cap, seats))
    return pages


@dataclass
class _PageClassPlan:
    backings: list[int]  # backing id per group
    num_blocks: list[int]  # per backing
    bytes_per_block: list[int]  # per backing (overlay = max group bytes)
    needed: list[int]  # per backing, one max-len request
    overshoot_bytes: int


def _kv_zones_reserve_bytes(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int:
    """Bytes the KV zones driver allocates at bind for INT8 window pages, so the
    pools are sized inside the budget instead of next to it (11-07 window w1:
    838 MiB on top of the budget, OOM under 4 concurrent long prefills).

    Mirrors ``kv_zone_shadow.make_zone_driver``: pages = VLLM_KV_ZONES_PAGES or
    seats x (ceil(recent / block) + 2); an INT8 page holds the same tokens as an
    INT4 page in about twice the bytes. Uses the manager block size, an upper
    bound when the kernel block is smaller (pages x block ~ recent + 2 blocks).
    """
    import os

    if os.environ.get("VLLM_KV_ZONES", "0") != "1":
        return 0
    if vllm_config.cache_config.cache_dtype != "int4_per_token_head":
        return 0
    fa = [
        g
        for g in kv_cache_groups
        if issubclass(g.manager_cls, FullAttentionManager)
        and not any(_is_draft_kv_spec(s) for s in g.kv_cache_specs.values())
    ]
    if not fa:
        return 0
    group = max(fa, key=lambda g: len(g.layer_names))
    block = int(next(iter(group.kv_cache_specs.values())).block_size)
    seats = int(os.environ.get("VLLM_KV_ZONES_SEATS", "0")) or max(
        1, vllm_config.scheduler_config.max_num_seqs
    )
    recent = int(os.environ.get("VLLM_KV_ZONES_RECENT", "16384"))
    pages = int(os.environ.get("VLLM_KV_ZONES_PAGES", "0")) or seats * (
        cdiv(recent, block) + 2
    )
    return 2 * pages * _group_native_bytes(group)


def _plan_page_class_pools(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
) -> _PageClassPlan:
    """Split the KV budget into one pool per page class.

    Bounded classes (draft SWA window) are sized for every seat at once;
    classes that grow with context (FA, and GDN overlaid with it) share the
    rest. Integers: ``kv_cache_pages.plan_page_class_pools`` (C++ in
    ``vllm_kv_cache``). Replaces ``N_g = C * needed_g``, which clamped every
    slab to one request (2026-09-22: ``[9, 9, 9, 160, 13]``).
    """
    from vllm.v1.core.kv_cache_pages import plan_page_class_pools

    reserve = _kv_zones_reserve_bytes(vllm_config, kv_cache_groups)
    if reserve:
        logger.info(
            "KV zones: %s GiB of the %s GiB KV budget reserved for INT8 window pages",
            format_gib(reserve),
            format_gib(available_memory),
        )
        available_memory = max(0, available_memory - reserve)
    seats = [_group_seat_pages(vllm_config, g) for g in kv_cache_groups]
    backings, num_blocks, bytes_per_block, needed, overshoot = plan_page_class_pools(
        _page_class_keys(kv_cache_groups),
        [_group_native_bytes(g) for g in kv_cache_groups],
        [_group_needed_pages(vllm_config, g) for g in kv_cache_groups],
        [-1 if s is None else s for s in seats],
        max(1, vllm_config.scheduler_config.max_num_seqs),
        available_memory,
    )
    return _PageClassPlan(
        backings=backings,
        num_blocks=num_blocks,
        bytes_per_block=bytes_per_block,
        needed=needed,
        overshoot_bytes=overshoot,
    )


def _layout_if_resolved(vllm_config: VllmConfig) -> KVCacheLayout | None:
    """Resolved layout, or None before the engine core resolves it.

    Capacity math (concurrency, null-block reserve, max-len estimate) must not
    require a resolved layout; unresolved falls back to overlay math like
    vLLM main. Only building tensors needs it.
    """
    # Ask through the public getter (it raises while unresolved) instead of
    # reading the field, so config stand-ins that only expose the getter work.
    try:
        return vllm_config.cache_config.get_resolved_kv_cache_layout()
    except ValueError:
        return None


def _groups_use_independent_slabs(
    kv_cache_groups: list[KVCacheGroup],
    layout: KVCacheLayout | None,
) -> bool:
    """More than one page class cannot overlay on a layer-compact layout.

    Cycle 22: unify-skip on LBNHC EngineDead. BLHNC packed mixed pages stay
    overlay. A class is a group's native page; one group whose layers differ is
    one class and packs densely, not a slab.
    """
    if not kv_cache_groups or layout is None or layout.is_block_outermost:
        return False
    return len(set(_page_class_keys(kv_cache_groups))) > 1


def _get_kv_cache_bytes_per_block(
    kv_cache_groups: list[KVCacheGroup], layout: KVCacheLayout | None
) -> int:
    """Return the largest cache group's bytes per block.

    ``layout=None`` (not resolved yet): the overlay math every layout had
    before layouts existed, so capacity math never needs a resolved layout.
    """
    if layout is not None and not layout.is_block_outermost:
        # Each layer's block stride is its own padded page.
        return max(
            sum(_get_layer_block_stride(spec) for spec in group.kv_cache_specs.values())
            for group in kv_cache_groups
        )
    bytes_per_block = max(group.page_size_bytes for group in kv_cache_groups)
    assert bytes_per_block > 0
    alignments = [
        spec.get_block_stride_alignment()
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    ]
    return round_up(bytes_per_block, math.lcm(*alignments))


def _group_layers_by_spec(group: KVCacheGroup) -> dict[KVCacheSpec, list[str]]:
    """The group's layers by spec, in the order its spec regions are placed.

    Layers with the same spec are placed together, in order of first appearance.
    `get_kv_cache_config_from_groups` and HiSparse's
    `_build_hisparse_kv_cache_tensors` place the regions in this order.
    """
    layers_by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
    for layer_name, spec in group.kv_cache_specs.items():
        layers_by_spec[spec].append(layer_name)
    return layers_by_spec


def validate_kv_cache_layout(
    layout: KVCacheLayout,
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Validate that the resolved layout can express this model's packing.

    The layout was chosen once in the engine core from the backends' supported
    sets; a backend whose model packs pages side by side (e.g. the DeepSeek-V4
    indexer) declares block-outermost layouts there, so an inexpressible
    layout reaching this point is an error.
    """
    page_sizes = {
        spec.page_size_bytes
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    }
    if len(page_sizes) == 1:
        # A rectangular layer dim exists; every layout can express it.
        return

    # Mixed page sizes pack pages side by side within a block, which needs each page
    # to be one contiguous chunk inside its block (a block-compact layout) and, with
    # multiple KV cache groups, the layer dim inside the block dim.
    if not layout.is_block_compact or (
        len(kv_cache_groups) > 1 and layout.is_layer_compact
    ):
        raise ValueError(
            f"KV cache layout {layout.name} cannot express this model's "
            f"mixed page sizes ({sorted(page_sizes)}); a backend should "
            "declare block-outermost supported layouts (e.g. BLHNC), or "
            "set VLLM_KV_CACHE_LAYOUT=BLHNC."
        )


def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Materialize KV cache tensors for `kv_cache_groups` and exactly
    `num_blocks` blocks (upstream signature, vLLM #69814).

    tetnic sizes from a byte budget in `get_kv_cache_config_from_memory`;
    this is that planner fed `num_blocks` blocks' worth of bytes.
    """
    if len(kv_cache_groups) == 0:
        return get_kv_cache_config_from_memory(vllm_config, kv_cache_groups, 0)
    if vllm_config.attention_config.hisparse_config is not None:
        # HiSparse sizes its device pool by block count (upstream #69814).
        return get_hisparse_kv_cache_config(
            vllm_config,
            kv_cache_groups,
            may_override_num_blocks(vllm_config, num_blocks),
            get_hisparse_host_pool_bytes(vllm_config),
        )
    bytes_per_block = _pool_bytes_per_block(vllm_config, kv_cache_groups)
    return get_kv_cache_config_from_memory(
        vllm_config, kv_cache_groups, num_blocks * bytes_per_block
    )


def get_kv_cache_config_from_memory(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
) -> KVCacheConfig:
    """Generate the KV cache configuration from the KV cache groups and spec
    of each layer.

    Args:
        vllm_config: The global VllmConfig
        kv_cache_groups: The KV cache groups
        available_memory: Memory available for KV cache in bytes
    Returns:
        The generated KVCacheConfig

    """
    if len(kv_cache_groups) == 0:
        # Attention free models do not have KV cache.
        # Return num_blocks=1 as BlockPool always needs a null_block.
        return KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[],
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    if vllm_config.attention_config.hisparse_config is not None:
        # The HiSparse builder takes a block count since upstream #69814: convert
        # the byte budget with the device groups' block bytes, as it did before.
        host_budget = get_hisparse_host_pool_bytes(vllm_config)
        device_groups = create_hisparse_layout(
            vllm_config, kv_cache_groups, host_budget
        ).device_groups
        device_bytes_per_block = _get_kv_cache_bytes_per_block(
            device_groups, vllm_config.cache_config.get_resolved_kv_cache_layout()
        )
        num_blocks = may_override_num_blocks(
            vllm_config, available_memory // device_bytes_per_block
        )
        return get_hisparse_kv_cache_config(
            vllm_config, kv_cache_groups, num_blocks, host_budget
        )

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    independent = _groups_use_independent_slabs(
        kv_cache_groups, layout
    ) and not _pools_forced_upstream()
    if not independent:
        validate_kv_cache_layout(layout, kv_cache_groups)
    bytes_per_block = _pool_bytes_per_block(vllm_config, kv_cache_groups)
    interleaved_block_stride = (
        None
        if independent
        else (bytes_per_block if layout.is_block_outermost else None)
    )

    plan: _PageClassPlan | None = None
    if independent:
        plan = _plan_page_class_pools(vllm_config, kv_cache_groups, available_memory)
        num_blocks = may_override_num_blocks(vllm_config, max(plan.num_blocks))
    else:
        num_blocks = available_memory // bytes_per_block
        num_blocks = may_override_num_blocks(vllm_config, num_blocks)
    overlay_size = bytes_per_block * num_blocks

    # Overlay: groups alias from byte 0 (uniform page bytes, or BLHNC pack).
    # Independent: one rectangular LBNHC slab per page class; groups of the
    # same native page overlay inside it. Decision: INDEPENDENT_KV_SLABS.md.
    if plan is not None:
        logger.info(
            "Page-class KV pools: group backings %s, blocks per pool %s, "
            "MiB per block %s, one max-len request needs %s",
            plan.backings,
            plan.num_blocks,
            [round(b / (1 << 20), 2) for b in plan.bytes_per_block],
            plan.needed,
        )
        if plan.overshoot_bytes:
            logger.warning(
                "KV pools exceed the %s GiB budget by %s GiB to fit one "
                "max_model_len request; raise the KV budget or lower "
                "max_model_len.",
                format_gib(available_memory),
                format_gib(plan.overshoot_bytes),
            )

    # Groups alias from byte 0. Spec regions are laid out differently:
    #
    # block-outer (the same packing repeats for every block):
    # group 0: | blk 0 [ A | B  | pad ] | blk 1 [ A | B  | pad ] | ...
    # group 1: | blk 0 [  C  |    D   ] | blk 1 [  C  |    D   ] | ...
    #          |<--- bytes_per_block -->|
    #
    # layer-outer (only supported for uniform page sizes or single-group models):
    # group 0: | A [ blk 0 | blk 1 | ... ] | B [ blk 0 | blk 1 | ... ] |
    # group 1: | C [ blk 0 | blk 1 | ... ] | D [ blk 0 | blk 1 | ... ] |
    #
    # independent layer-outer: each page class is its own allocation of
    # class_bytes * num_blocks; groups inside a class alias from byte 0.

    kv_cache_tensors = []
    for group_id, group in enumerate(kv_cache_groups):
        if plan is not None:
            tensor_backing = plan.backings[group_id]
            group_n = plan.num_blocks[tensor_backing]
            group_size = plan.bytes_per_block[tensor_backing] * group_n
        else:
            tensor_backing = 0
            group_n = num_blocks
            group_size = overlay_size
        byte_offset = 0
        for spec, layer_names in _group_layers_by_spec(group).items():
            block_stride = interleaved_block_stride
            padded_page = _get_layer_block_stride(spec)
            if block_stride is None and padded_page != spec.page_size_bytes:
                assert layout.is_block_compact, f"{layout.name} cannot pad pages"
                block_stride = padded_page
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                group_n,
                len(layer_names),
                layout,
                fixed_strides=(None, block_stride, None, None, None),
            )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=group_size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=byte_offset,
                    backing_id=tensor_backing,
                )
            )
            # Block-outer layers share each block; layer-outer ones own regions.
            byte_offset += len(layer_names) * (
                spec.page_size_bytes if layout.is_block_outermost else layer_stride
            )

    from vllm.v1.simple_kv_offload.tier_pools import host_draft_transfer_enabled

    if plan is not None and not host_draft_transfer_enabled():
        # External transfer (host tier, connectors) addresses one id space:
        # the fattest class's pool (FA + GDN). Other pools (the draft slab)
        # are rebuilt on the accelerator by re-prefilling a tail after a load.
        # VLLM_KV_HOST_DRAFT=1 keeps every pool transferable instead; only
        # SimpleCPU (global ids over backings, ``tier_pools``) supports that.
        transfer_b = max(
            range(len(plan.num_blocks)),
            key=lambda b: plan.needed[b] * plan.bytes_per_block[b],
        )
        kv_cache_groups = [
            replace(group, enable_kv_transfer=False)
            if plan.backings[i] != transfer_b and group.enable_kv_transfer
            else group
            for i, group in enumerate(kv_cache_groups)
        ]

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        backing_num_blocks=(
            {b: plan.num_blocks[b] for b in set(plan.backings)}
            if plan is not None
            else {}
        ),
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )


def _is_local_attention(layer_config: KVCacheLayerConfig) -> bool:
    if not issubclass(
        layer_config.manager_cls, (SlidingWindowManager, ChunkedLocalAttentionManager)
    ):
        return False
    params = layer_config.manager_config.params
    return not (
        isinstance(params, SlidingWindowManager.Params) and not params.same_step_hits
    )


def _promote_local_kv_cache_specs(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Use full-attention allocation for local-attention cache specs.

    The returned specs affect KV cache management only. Attention modules keep
    their original sliding-window or chunked-local compute behavior.

    Promoted layers also take the full-attention block size when there is
    exactly one, so they can share its block table, and their page padding is
    raised to cover the resized page (#48776).
    """
    promoted_specs = layer_configs.copy()

    if can_share_block_table(promoted_specs):
        return promoted_specs

    full_block_sizes = {
        lc.spec.block_size
        for lc in promoted_specs.values()
        if issubclass(lc.manager_cls, FullAttentionManager)
    }
    has_local_attention = any(_is_local_attention(lc) for lc in promoted_specs.values())
    full_attention_block_size = (
        next(iter(full_block_sizes)) if len(full_block_sizes) == 1 else None
    )

    if full_block_sizes and has_local_attention:
        for layer_name, layer_config in layer_configs.items():
            if not _is_local_attention(layer_config):
                continue
            spec = layer_config.spec
            assert isinstance(spec, AttentionSpec)
            promoted_spec = replace(
                spec, block_size=full_attention_block_size or spec.block_size
            )
            if spec.page_size_padded is not None:
                promoted_spec = replace(
                    promoted_spec,
                    page_size_padded=max(
                        spec.page_size_padded, promoted_spec.unpadded_page_size_bytes
                    ),
                )
            # Full allocation holds blocks for all tokens and never frees below
            # the window, so the window, trailing-edge extension and replay
            # bound are dropped.
            promoted_specs[layer_name] = replace(
                layer_config,
                manager_config=FullAttentionManager.config(),
                spec=promoted_spec,
            )

    if not can_share_block_table(promoted_specs):
        raise ValueError("Failed to promote local KV cache specs to one unified type.")

    return promoted_specs


def _try_get_full_allocation_fallback_groups(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Try a supported full-allocation fallback for local-attention layers.

    Full attention is never worse here: without a common page size, a separate
    sliding-window group still pays for every layer's page on each block ID, so
    freeing out-of-window blocks saves no memory.
    """
    if any(isinstance(lc.spec, HiddenStateCacheSpec) for lc in layer_configs.values()):
        return None
    if any(
        issubclass(lc.manager_cls, ChunkedLocalAttentionManager)
        for lc in layer_configs.values()
    ):
        return None

    has_mla = any(
        isinstance(lc.spec, MLAAttentionSpec) for lc in layer_configs.values()
    )
    has_swa = any(
        issubclass(lc.manager_cls, SlidingWindowManager)
        for lc in layer_configs.values()
    )
    if not (has_mla and has_swa):
        return None

    try:
        promoted_specs = _promote_local_kv_cache_specs(layer_configs)
    except ValueError:
        return None
    if not can_share_block_table(promoted_specs):
        return None
    logger.warning(
        "KV cache page sizes cannot be unified; treating sliding-window "
        "layers as full attention for cache allocation. Sliding-window "
        "attention compute is unchanged."
    )
    return [KVCacheGroup.from_layers(promoted_specs)]


def unify_hybrid_kv_cache_specs(layer_configs: dict[str, KVCacheLayerConfig]):
    """This function tries to convert the KV cache specs to one type if the model
    is a hybrid model with multiple type of KV cache. It will convert all
    local-attention layers to full attention if both types are present.

    Args:
        layer_configs: The KV cache config of each attention layer in the model

    """
    groups: defaultdict[bool, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer_config in layer_configs.items():
        spec = layer_config.spec
        replicated = isinstance(spec, AttentionSpec) and not spec.dcp_sharded
        groups[replicated][name] = layer_config
    for specs in groups.values():
        promoted_specs = _promote_local_kv_cache_specs(specs)
        if promoted_specs == specs:
            continue
        logger.warning(
            "Hybrid KV cache manager is disabled for this hybrid model, "
            "This means we do not enable any optimizations for saving KV cache "
            "memory (e.g., dropping the KV cache outside the sliding window). "
            "The compute of layers like sliding window is still saved."
        )
        layer_configs.update(promoted_specs)


def _approximate_gcd(values: Sequence[int], *, lower_bound: int | None = None) -> int:
    """Pick a chunk size that minimizes total upward padding.

    Each x is rounded up to a multiple of d:

      x -> ceil(x / d) * d

    Total padding is:

      pad(d) = sum_i (ceil(x_i / d) * d - x_i)

    We brute-force d in [lower_bound, max(values)] (fine for small lists / small
    maxima) and return the d with minimum padding. Ties prefer larger d.
    """
    if not values:
        raise ValueError("values must be non-empty")
    if any(x <= 0 for x in values):
        raise ValueError(f"values must be positive, got: {list(values)!r}")

    min_d = max(1, lower_bound if lower_bound is not None else 1)
    max_d = max(values)
    if min_d > max_d:
        return min_d

    best_d = min_d
    best_pad: int | None = None
    for d in range(min_d, max_d + 1):
        pad = sum((d - (x % d)) % d for x in values)
        if best_pad is None or pad < best_pad or (pad == best_pad and d > best_d):
            best_pad = pad
            best_d = d

    return best_d


def _get_packed_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup] | None:
    """Group mixed-page-size layers for contiguous block-outermost packing.

    Greedily buckets layers that can share a block table. Buckets with equal layer
    counts per page size are treated as a repeating layer pattern (one layer
    per page size) and split into groups covering the same number of pattern
    repeats (picked by `_approximate_gcd` to minimize padding), so all
    groups pack into the same per-block layout. Mamba buckets are additionally
    split to fit the block the attention buckets already need.
    Returns None when the layout is not block-outermost or all layers already
    share one page size.
    """
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    page_sizes = {lc.spec.page_size_bytes for lc in layer_configs.values()}
    if not layout.is_block_outermost or len(page_sizes) <= 1:
        return None

    bucketed = []
    for bucket in _bucket_layers(layer_configs):
        bucket_group = KVCacheGroup.from_layers(bucket)
        page_size_layers: dict[int, list[str]] = defaultdict(list)
        for layer_name, layer_config in bucket.items():
            page_size_layers[layer_config.spec.page_size_bytes].append(layer_name)
        # Only 1:1 patterns (one layer of each page size per repeat) are
        # supported; counts sharing a gcd > 1 (e.g. 2:1) could in principle
        # repeat too, but such buckets are emitted whole instead.
        balanced = len(set(map(len, page_size_layers.values()))) == 1
        is_draft = any(
            _is_draft_kv_spec(layer_config.spec) for layer_config in bucket.values()
        )
        bucketed.append((bucket_group, page_size_layers, balanced, is_draft))

    def max_layers_per_page_size(group: KVCacheGroup) -> int:
        """Repeats of the layer pattern, for a balanced bucket."""
        pages = Counter(spec.page_size_bytes for spec in group.kv_cache_specs.values())
        return pages.most_common(1)[0][1]

    # Balanced buckets that mix page sizes must stay whole, so the largest one
    # sets a floor on the repeats per group; larger single-size buckets are
    # split down toward it. No such bucket means nothing needs packing.
    min_repeats_per_group = max(
        (
            max_layers_per_page_size(spec)
            for spec, page_size_layers, balanced, is_draft in bucketed
            if balanced and len(page_size_layers) > 1 and not is_draft
        ),
        default=0,
    )
    repeats_per_group = (
        _approximate_gcd(
            [
                max_layers_per_page_size(spec)
                for spec, _, balanced, is_draft in bucketed
                if balanced and not is_draft
            ],
            lower_bound=min_repeats_per_group,
        )
        if min_repeats_per_group
        else None
    )

    def num_groups_for(spec: KVCacheGroup, balanced: bool) -> int:
        if balanced and repeats_per_group is not None:
            return cdiv(max_layers_per_page_size(spec), repeats_per_group)
        return 1

    def widest_group_bytes(page_size_layers: dict[int, list[str]], n: int) -> int:
        """Page bytes of the largest of the n groups a bucket splits into."""
        return sum(
            cdiv(len(names), n) * page for page, names in page_size_layers.items()
        )

    # Bytes a block must hold however the state buckets end up split: mamba,
    # circular-buffer and unsplit sliding-window buckets can go down to one
    # state per group, every other bucket's split is fixed by the repeat pattern.
    def is_state_bucket(spec: KVCacheGroup) -> bool:
        if issubclass(spec.manager_cls, (MambaManager, CircularBufferManager)):
            return True
        return repeats_per_group is None and issubclass(
            spec.manager_cls, SlidingWindowManager
        )

    anchor_bytes = max(
        (
            widest_group_bytes(
                page_size_layers,
                len(spec.kv_cache_specs)
                if is_state_bucket(spec)
                else num_groups_for(spec, balanced),
            )
            for spec, page_size_layers, balanced, is_draft in bucketed
            if not is_draft
        ),
        default=0,
    )

    groups = []
    for spec, page_size_layers, balanced, is_draft in bucketed:
        # Draft SWA/FA is not a repeat of the target hybrid pattern. Keep it
        # one group so it cannot set packed repeats or widen the block.
        num_groups = 1 if is_draft else num_groups_for(spec, balanced)
        # Cap a state group at the states a block already fits rather than let
        # it widen the block. Draft SWA is not a mamba-style state bucket for
        # this purpose — splitting it to fill the target block is how 5 draft
        # layers used to set the hybrid pattern.
        if anchor_bytes and is_state_bucket(spec) and not is_draft:
            # TODO(WP1)(b): first-spec equivalence — next(iter(...)) takes the
            # first layer's page; mixed state groups may need all-layers max.
            state_page = next(iter(spec.kv_cache_specs.values())).page_size_bytes
            states_per_block = max(anchor_bytes // state_page, 1)
            num_groups = max(
                num_groups, cdiv(len(spec.kv_cache_specs), states_per_block)
            )
        if num_groups == 1:
            groups.append(spec)
            continue

        pattern_repeats = list(zip(*page_size_layers.values()))
        for i in range(num_groups):
            group_layer_names = [
                name for repeat in pattern_repeats[i::num_groups] for name in repeat
            ]
            groups.append(
                KVCacheGroup.from_layers(
                    {name: layer_configs[name] for name in group_layer_names}
                )
            )

    return groups


def _warn_if_unannotated_eagle_mamba(
    spec_config: SpeculativeConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Warn when no KV cache group could be identified as the draft model's.

    Args:
        spec_config: Config supplying the speculative method.
        kv_cache_groups: Groups as they will be handed to consumers.

    """
    if any(group.is_eagle_group for group in kv_cache_groups):
        return
    mamba_groups = [
        idx
        for idx, group in enumerate(kv_cache_groups)
        if issubclass(group.manager_cls, MambaManager)
    ]
    if not mamba_groups:
        return
    logger.warning(
        "Speculative decoding (method=%s) is enabled but no KV cache group "
        "could be identified as the draft model's.",
        spec_config.method,
    )


def _largest_divisor_at_most(value: int, limit: int) -> int:
    for candidate in range(min(value, limit), 0, -1):
        if value % candidate == 0:
            return candidate
    return 1


def _ensure_min_page_size(
    groups: list[KVCacheGroup],
    common_page: int,
    hidden_specs: dict[str, HiddenStateCacheSpec],
) -> tuple[list[KVCacheGroup], int]:
    """Scale up group block sizes so the common page is at least as large as
    the biggest hidden-state per-token cost.

    This protects the hidden state extraction feature, where we store hidden states in
    the KV cache, and return them to clients using a custom hidden state connector.

    Returns the (possibly scaled) groups and updated common page size.
    """
    max_per_token = max(
        spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
        for spec in hidden_specs.values()
    )
    if max_per_token <= common_page:
        return groups, common_page

    scale = cdiv(max_per_token, common_page)
    common_page *= scale
    scaled: list[KVCacheGroup] = []
    for g in groups:
        specs: dict[str, KVCacheSpec] = {}
        for name, s in g.kv_cache_specs.items():
            kw: dict[str, Any] = {"block_size": s.block_size * scale}
            if (
                isinstance(s, (AttentionSpec, MambaSpec))
                and s.page_size_padded is not None
            ):
                kw["page_size_padded"] = s.page_size_padded * scale
            specs[name] = replace(s, **kw)
        scaled.append(replace(g, kv_cache_specs=specs, block_size=g.block_size * scale))
    return scaled, common_page


def get_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Split the layers in the model into groups that share a block table.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: The KV cache config of each attention layer in the model

    Returns:
        The generated KVCacheGroups

    """
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        unify_hybrid_kv_cache_specs(layer_configs)

    if is_kv_cache_type_attention_free(layer_configs):
        # This returns an empty list to allow for the KVCacheManager to handle
        # attention free models.
        return []

    if hisparse_groups := get_hisparse_kv_cache_groups(vllm_config, layer_configs):
        return hisparse_groups

    if can_share_block_table(layer_configs):
        # All layers need the same number of token slots (e.g., all layers are
        # full attention, or all layers are sliding window attention with the
        # same window size). Put all layers into one group.
        return [KVCacheGroup.from_layers(layer_configs)]
    # Hidden-state layers use their own block table and must not be absorbed
    # into a compatible attention bucket.
    hidden_specs = {
        k: v.spec
        for k, v in layer_configs.items()
        if isinstance(v.spec, HiddenStateCacheSpec)
    }
    filtered_spec = {
        k: v
        for k, v in layer_configs.items()
        if not isinstance(v.spec, HiddenStateCacheSpec)
    }

    if packed_groups := _get_packed_kv_cache_groups(vllm_config, filtered_spec):
        # Block-outermost blocks are strided by the widest group, so hidden
        # groups need no page alignment.
        packed_groups += [
            KVCacheGroup.from_layers({name: layer_configs[name]})
            for name in hidden_specs
        ]
        return packed_groups

    # Prefer preserving each layer's cache semantics. If physical pages cannot
    # be unified, try a supported allocation-only fallback before failing.
    try:
        filtered_spec = unify_kv_cache_spec_page_size(filtered_spec)
    except NotImplementedError:
        fallback_groups = _try_get_full_allocation_fallback_groups(layer_configs)
        if fallback_groups is None:
            raise
        return fallback_groups
    groups = _get_kv_cache_groups_uniform_page_size(filtered_spec)

    # Add hidden-state layers back with page aligned to the common page.
    if hidden_specs:
        try:
            common_page = get_uniform_page_size(
                [spec for g in groups for spec in g.kv_cache_specs.values()]
            )
        except AssertionError:
            # Mixed native pages (independent slabs): align hidden to the
            # largest target group page, not a draft page.
            target_pages = [
                g.page_size_bytes
                for g in groups
                if not any(_is_draft_kv_spec(s) for s in g.kv_cache_specs.values())
            ]
            common_page = max(target_pages or [g.page_size_bytes for g in groups])
        # TP may shrink the common page below hidden-state per-token cost.
        groups, common_page = _ensure_min_page_size(groups, common_page, hidden_specs)
        group_block_size = math.gcd(*(g.block_size for g in groups))
        for name, spec in hidden_specs.items():
            per_token = spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
            max_block_size = max(common_page // per_token, 1)
            new_bs = _largest_divisor_at_most(group_block_size, max_block_size)
            wasted_bytes = common_page - new_bs * per_token
            logger.info(
                "Using block size %d for hidden-state cache layer %s; "
                "page alignment wastes %d bytes (%.2f%%) per block",
                new_bs,
                name,
                wasted_bytes,
                wasted_bytes / common_page * 100,
            )
            aligned = replace(spec, block_size=new_bs, page_size_padded=common_page)
            hidden = replace(layer_configs[name], spec=aligned)
            groups.append(KVCacheGroup.from_layers({name: hidden}))

    return groups


def get_kv_cache_groups_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Group the layers with the builder and check the result.

    Core checks every grouping, whether it comes from the default grouping, a
    model's `SupportsKVCacheGrouping` or a platform builder.
    """
    groups = builder.get_kv_cache_groups(vllm_config, layer_configs)
    _check_exact_partition(groups, layer_configs)
    return groups


def _check_exact_partition(
    groups: list[KVCacheGroup],
    layer_configs: dict[str, KVCacheLayerConfig],
) -> None:
    """Ensure the groups partition every input layer exactly once."""
    grouped_layers: set[str] = set()
    for group in groups:
        assert not set(group.layer_names) & grouped_layers, (
            f"KV cache group overlaps: {set(group.layer_names) & grouped_layers}."
        )
        grouped_layers |= set(group.layer_names)
    missing = set(layer_configs) - grouped_layers
    assert not missing, f"KV cache groups miss layers: {sorted(missing)}."


def layer_tp_replicas(spec: KVCacheSpec, tp_size: int, dcp_size: int) -> int:
    if not isinstance(spec, AttentionSpec) or spec.max_tp_shards is None:
        return 1
    if spec.dcp_sharded and dcp_size > 1:
        return 1
    return max(1, tp_size // spec.max_tp_shards)


def kv_cache_groups_tp_replicas(
    groups: list[KVCacheGroup], tp_size: int, dcp_size: int = 1
) -> int:
    """Consecutive TP ranks holding identical KV for every layer."""
    specs = [spec for g in groups for spec in g.kv_cache_specs.values()]
    if not specs:
        return 1
    return reduce(
        math.gcd, (layer_tp_replicas(s, tp_size, dcp_size) for s in specs), tp_size
    )


def _max_memory_usage_bytes_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Calculate maximum memory usage in bytes from KV cache groups.

    This correctly accounts for padding in hybrid models. For example, if a
    model has 8 full attention layers and 9 sliding window layers, they will
    be padded to 9 full + 9 sliding window for uniform group sizes.

    Each group independently claims blocks from the shared pool, so a request consumes
    the sum of the per-group block counts, i.e. `bytes_per_block * total_blocks`.
    """
    kv_cache_groups = [group for group in kv_cache_groups if not group.host_resident]
    if not kv_cache_groups:
        return 0

    if _groups_use_independent_slabs(
        kv_cache_groups, _layout_if_resolved(vllm_config)
    ) and not _pools_forced_upstream():
        # Each group pays its native page bytes, not the overlay max.
        return sum(
            _group_needed_pages(vllm_config, group) * _group_native_bytes(group)
            for group in kv_cache_groups
        )

    bytes_per_block = _pool_bytes_per_block_from_builder(
        builder, vllm_config, kv_cache_groups
    )
    total_blocks = sum(
        group.max_allocated_blocks_per_request(vllm_config) for group in kv_cache_groups
    )

    return bytes_per_block * total_blocks


def _estimate_max_model_len_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
) -> int:
    """Binary search for the maximum model length that fits in available memory.
    Returns 0 if even 1 token doesn't fit.
    """
    original_max = vllm_config.model_config.max_model_len
    hisparse_enabled = (
        vllm_config.attention_config.hisparse_config is not None
        and bool(kv_cache_groups)
    )

    def fits(model_len: int) -> bool:
        vllm_config.model_config.max_model_len = model_len
        if hisparse_enabled:
            try:
                num_blocks = available_memory // _pool_bytes_per_block_from_builder(
                    builder, vllm_config, kv_cache_groups
                )
                builder.get_kv_cache_config_from_groups(
                    vllm_config, kv_cache_groups, num_blocks
                )
            except ValueError:
                return False
        return (
            _max_memory_usage_bytes_from_groups(builder, vllm_config, kv_cache_groups)
            <= available_memory
        )

    try:
        left, right = 1, original_max
        if not fits(left):
            return 0
        result = 1
        while left <= right:
            mid = (left + right) // 2
            if fits(mid):
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return result
    finally:
        vllm_config.model_config.max_model_len = original_max


def _auto_fit_max_model_len(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    projected_groups_per_worker: list[list[KVCacheGroup]],
    available_memory: list[int],
    after_warmup: bool = False,
) -> None:
    """When max_model_len is set to -1, this function estimates the largest
    context length that can be supported with the available GPU memory.
    It uses binary search to find the maximum length that fits across all
    workers.

    Args:
        builder: The builder whose hooks drive block accounting.
        vllm_config: The global VllmConfig (will be modified in-place)
        projected_groups_per_worker: KV cache groups projected to each worker.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        after_warmup: Whether this re-fits a length fitted before CUDA graph
            capture and warmup to the memory measured after them.

    """
    original_max = vllm_config.model_config.max_model_len

    if all(not groups for groups in projected_groups_per_worker):
        # All workers have empty specs (attention-free model)
        logger.info_once(
            "Auto-fit max_model_len: attention-free model, "
            "using derived max_model_len=%d",
            original_max,
        )
        return

    # Find the max_model_len that fits across all workers.
    auto_fit_max = original_max
    limiting_worker_mem = available_memory[0]
    for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
        if not groups:
            continue
        worker_max = _estimate_max_model_len_from_groups(
            builder, vllm_config, groups, avail_mem
        )
        if worker_max < auto_fit_max:
            auto_fit_max = worker_max
            limiting_worker_mem = avail_mem

    if auto_fit_max <= 0:
        hint = (
            "CUDA graph capture and warmup left no memory for the KV cache. "
            "Increase `gpu_memory_utilization`, reduce the memory CUDA graphs "
            "take (fewer or smaller capture sizes in the compilation config), "
            "or use more GPUs."
            if after_warmup
            else _more_kv_cache_memory_hint(vllm_config)
        )
        raise ValueError(
            "Cannot auto-fit max_model_len: not enough GPU memory available "
            f"to serve even a single token. {hint}"
        )

    kv_cache_memory = (
        f"{format_gib(limiting_worker_mem)} GiB {_kv_cache_device_name(vllm_config)}"
    )
    if vllm_config.attention_config.hisparse_config is not None:
        host_pool_gib = format_gib(get_hisparse_host_pool_bytes(vllm_config))
        kv_cache_memory += f" + {host_pool_gib} GiB host"

    # Under the extensible KV cache the length is fitted again once CUDA graphs
    # and warmup have taken their memory; say so, and log the final length then.
    tentative = vllm_config.cache_config.enable_extensible_kv_cache and not after_warmup
    tentative_note = (
        "; the final length is set after CUDA graph capture and warmup"
        if tentative
        else ""
    )
    if auto_fit_max >= original_max:
        if after_warmup:
            logger.info(
                "Auto-fit max_model_len: using max_model_len=%d, which fits in "
                "the KV cache memory left after CUDA graph capture and warmup (%s).",
                original_max,
                kv_cache_memory,
            )
            return
        # The model's full context length fits in memory
        logger.info_once(
            "Auto-fit max_model_len: full model context length %d fits in "
            "available KV cache memory (%s)%s",
            original_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    # Need to reduce max_model_len to fit in memory
    vllm_config.model_config.max_model_len = auto_fit_max
    if tentative:
        logger.info_once(
            "Auto-fit max_model_len: reduced from %d to %d to fit in "
            "available KV cache memory (%s)%s",
            original_max,
            auto_fit_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    left = (
        f"{kv_cache_memory} left for the KV cache after CUDA graph capture and warmup"
        if after_warmup
        else f"{kv_cache_memory} available for the KV cache"
    )
    if auto_fit_max >= AUTO_FIT_SHORT_MAX_MODEL_LEN:
        logger.info(
            "--max-model-len auto reduced max_model_len from %d to %d (%s).",
            original_max,
            auto_fit_max,
            left,
        )
        return
    hint = (
        "Increase `gpu_memory_utilization` or set --max-model-len explicitly."
        if vllm_config.cache_config.resolved_gpu_memory_utilization < 1.0
        else "Use more GPUs or set --max-model-len explicitly."
    )
    logger.warning(
        "--max-model-len auto reduced max_model_len from %d to %d (%s). "
        "Requests longer than %d tokens will be rejected. %s",
        original_max,
        auto_fit_max,
        left,
        auto_fit_max,
        hint,
    )


def _project_kv_cache_groups_to_worker(
    global_kv_cache_groups: list[KVCacheGroup],
    worker_spec: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Projects global KV cache groups onto a single worker's assigned layers.

    In pipeline parallelism, each worker only owns a subset of layers. This
    function filters the global groups to include only layers present on the
    given worker.

    Args:
        global_kv_cache_groups: The global KV cache groups for the whole model.
        worker_spec: The KV cache spec of each layer on this worker.

    Returns:
        The projected KV cache groups containing only this worker's layers.

    """
    projected_groups: list[KVCacheGroup] = []
    for group in global_kv_cache_groups:
        worker_layer_names = [
            layer_name for layer_name in group.layer_names if layer_name in worker_spec
        ]
        if len(worker_layer_names) == len(group.layer_names):
            projected_groups.append(group)
            continue
        projected_groups.append(
            replace(
                group,
                kv_cache_specs={
                    name: group.kv_cache_specs[name] for name in worker_layer_names
                },
                unprojected_specs=group.distinct_specs,
            )
        )
    return projected_groups


def _annotate_draft_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Flag the groups holding draft layers (``is_eagle_group``) in place.

    Called by ``get_global_kv_cache_groups`` on the global groups; tests call it
    after ``get_kv_cache_groups`` to check the same rules.
    """
    spec_config = vllm_config.speculative_config
    # Stub configs without the tetnic method (upstream tests) mean no drop, as upstream.
    if spec_config is not None and getattr(spec_config, "use_eagle_block_drop", bool)():
        from vllm.v1.core.kv_cache_pages import eagle_group_flags

        # A draft layer is tagged by its proposer (``is_draft``) or declares
        # a non-causal multi-token decode (DFlash/DSpark). eagle_group_flags
        # raises on a draft-tagged Mamba group (Cycle 7b: Mamba is never
        # eagle).
        draft_layer_names = {
            name
            for name, lc in layer_configs.items()
            if lc.is_draft or _is_draft_kv_spec(lc.spec)
        }
        flags = eagle_group_flags(
            [
                not draft_layer_names.isdisjoint(group.layer_names)
                for group in kv_cache_groups
            ],
            [
                any(
                    isinstance(s, MambaSpec)
                    for s in group.kv_cache_specs.values()
                )
                for group in kv_cache_groups
            ],
            [False] * len(kv_cache_groups),
            enabled=True,
            ds_v4_fallback=False,
        )
        for group, flag in zip(kv_cache_groups, flags):
            group.is_eagle_group = bool(flag)
        _warn_if_unannotated_eagle_mamba(spec_config, kv_cache_groups)


def get_pipeline_stages(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
) -> tuple[KVCacheStage, ...]:
    """The KV cache of every pipeline stage, described by the first worker of
    each stage (workers are ordered by PP rank, then by PCP and TP rank)."""
    pipeline_parallel_size = vllm_config.parallel_config.pipeline_parallel_size
    workers_per_stage = len(kv_cache_configs) // pipeline_parallel_size
    builder = get_kv_cache_config_builder(vllm_config)
    return tuple(
        KVCacheStage(
            bytes_per_block=_pool_bytes_per_block_from_builder(
                builder, vllm_config, config.kv_cache_groups
            ),
            layers=frozenset(
                layer
                for group in config.kv_cache_groups
                for layer in group.layer_names
            ),
        )
        for config in kv_cache_configs[::workers_per_stage]
    )


def _fit_and_check_kv_cache_memory(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    groups_per_stage: list[list[KVCacheGroup]],
    available_memory: list[int],
    after_warmup: bool = False,
) -> None:
    """Fit max_model_len to `available_memory` of each pipeline stage when it
    was set to -1, then check that every stage holds a request of that length.
    """
    if vllm_config.model_config.original_max_model_len == -1:
        _auto_fit_max_model_len(
            builder, vllm_config, groups_per_stage, available_memory, after_warmup
        )
    for groups, memory in zip(groups_per_stage, available_memory):
        if groups:
            _check_enough_kv_cache_memory(
                memory,
                partial(
                    _max_memory_usage_bytes_from_groups, builder, vllm_config, groups
                ),
                vllm_config.model_config.max_model_len,
                partial(
                    _estimate_max_model_len_from_groups, builder, vllm_config, groups
                ),
                _more_kv_cache_memory_hint(vllm_config, after_warmup=after_warmup),
            )


def plan_kv_cache(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
    global_kv_cache_groups: list[KVCacheGroup],
) -> tuple[KVCacheConfig, list[KVCacheConfig]]:
    """Generates the KV cache configuration of a model.
    Since we use a shared centralized controller for all workers, we need the
    `kv_cache_config` to be consistent across all workers to make sure
    the KV cache allocation can be applied to all workers. However, different
    workers may have different memory available, and different type of layers
    (when pipeline parallel is enabled). To handle the difference between
    workers, the current implementation is:
    1. Merge the KV cache specs of all workers to get the KVCacheSpecs for
       the whole model.
    2. Generate the KV cache groups based on the layer ratio of the whole model.
       This also handles spec unification for hybrid models.
       (Steps 1-2 are done by `get_global_kv_cache_groups`.)
    3. Project the groups onto each pipeline stage. The workers of a stage
       hold the same layers, so a stage plans with the least memory any of its
       workers has.
    4. Handle auto-fit max_model_len and memory checks for each stage.
    5. Use the smallest num_blocks among the stages for every worker.
    6. Describe the whole model in the scheduler's configuration. Use the
       builder's configuration for each stage's workers so they keep the
       projected groups and the tensors placed for those groups.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: List of dict[layer_name, KVCacheLayerConfig] for each
            worker, ordered by PP rank, then by PCP and TP rank.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        global_kv_cache_groups: From `get_global_kv_cache_groups`.

    Returns:
        The scheduler's KVCacheConfig and one KVCacheConfig per worker,
        in the same order as `layer_configs`.

    """
    builder = get_kv_cache_config_builder(vllm_config)
    parallel_config = vllm_config.parallel_config
    workers_per_stage = len(layer_configs) // parallel_config.pipeline_parallel_size
    stage_layers = [frozenset(layers) for layers in layer_configs[::workers_per_stage]]
    groups_per_stage = [
        [group.for_layers(layers) for group in global_kv_cache_groups]
        for layers in stage_layers
    ]
    bytes_per_block = [
        _pool_bytes_per_block_from_builder(builder, vllm_config, groups)
        for groups in groups_per_stage
    ]
    stage_memory = [
        min(chunk) for chunk in chunk_list(available_memory, workers_per_stage)
    ]

    # If `num_gpu_blocks_override` is set, the cache size that will actually
    # be allocated is decoupled from the profiled `available_memory`. Reflect
    # that in `stage_memory` here so auto-fit, the admission check, and the
    # block count all plan against the same effective capacity.
    override = vllm_config.cache_config.num_gpu_blocks_override
    if override is not None and global_kv_cache_groups:
        for block_bytes, memory in zip(bytes_per_block, stage_memory):
            logger.info(
                "Overriding num_gpu_blocks=%d with num_gpu_blocks_override=%d",
                memory // block_bytes,
                override,
            )
        stage_memory = [override * block_bytes for block_bytes in bytes_per_block]

    # Reserve the null block BlockPool permanently holds back, so auto-fit and
    # the capacity check both plan against usable blocks. Allocation below
    # still uses the full memory.
    check_memory = [
        memory - block_bytes
        for block_bytes, memory in zip(bytes_per_block, stage_memory)
    ]

    _fit_and_check_kv_cache_memory(builder, vllm_config, groups_per_stage, check_memory)

    num_blocks = (
        min(
            memory // block_bytes
            for block_bytes, memory in zip(bytes_per_block, stage_memory)
        )
        if global_kv_cache_groups
        else 1
    )
    stage_configs: list[KVCacheConfig] = []
    for layers, groups in zip(stage_layers, groups_per_stage):
        assert sum(len(group.layer_names) for group in groups) == len(layers), (
            "Some layers are not assigned to any group."
        )
        stage_configs.append(
            builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)
        )

    cache_config = vllm_config.cache_config
    # HiSparse sizes its host pool when it places it, and rejects PP.
    host_pool = stage_configs[0]
    scheduler_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=list(global_kv_cache_groups),
        hisparse_host_num_blocks=host_pool.hisparse_host_num_blocks,
        hisparse_host_block_stride=host_pool.hisparse_host_block_stride,
        hisparse_shared_host_pool=host_pool.hisparse_shared_host_pool,
    )
    kv_tp_replicas = kv_cache_groups_tp_replicas(
        global_kv_cache_groups,
        parallel_config.tensor_parallel_size,
        parallel_config.decode_context_parallel_size,
    )
    global_groups = tuple(global_kv_cache_groups)
    pipeline_stages = tuple(
        KVCacheStage(bytes_per_block=block_bytes, layers=layers)
        for block_bytes, layers in zip(bytes_per_block, stage_layers)
    )
    # Every worker receives the scheduler's new_block_ids_to_zero.
    needs_zeroing = any(
        stage.has_mamba_layers or stage.has_mixed_precision_kv_cache
        for stage in stage_configs
    )
    for config in (scheduler_config, *stage_configs):
        config.prefix_cache_retention_interval = (
            cache_config.prefix_cache_retention_interval
        )
        config.kv_cache_layout = cache_config.kv_cache_layout
        config.kv_tp_replicas = kv_tp_replicas
        config.global_kv_cache_groups = global_groups
        config.pipeline_stages = pipeline_stages
        config.needs_kv_cache_zeroing = needs_zeroing

    worker_configs = [
        copy(stage) for stage in stage_configs for _ in range(workers_per_stage)
    ]
    return scheduler_config, worker_configs


def resolve_mamba_block_size(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> int | None:
    """Mamba block size for every worker's prefix-caching Mamba specs, or None if
    the workers already agree.

    Each worker sizes its Mamba blocks from the attention layers it holds, which
    a pipeline stage may lack, but the scheduler aligns every Mamba group to one
    size. The result is the largest size that every attention block size of the
    model is a multiple of.
    """
    if not vllm_config.cache_config.enable_prefix_caching:
        return None
    configs = [lc for worker in layer_configs for lc in worker.values()]
    mamba_sizes = {
        lc.spec.block_size for lc in configs if isinstance(lc.spec, MambaSpec)
    }
    if len(mamba_sizes) <= 1:
        return None
    return math.gcd(
        *(
            lc.spec.block_size
            for lc in configs
            if not isinstance(lc.spec, MambaSpec)
            and lc.manager_cls.prefix_cacheable(lc.manager_config)
        )
    )


def get_global_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> list[KVCacheGroup]:
    """Group the layers of the whole model (all workers' specs merged)."""
    builder = get_kv_cache_config_builder(vllm_config)

    # Merge the KV cache specs of all workers. Different PP stages may have
    # different layer names, and different TP ranks of the same PP stage should
    # have the same KV cache spec.
    merged_layer_configs: dict[str, KVCacheLayerConfig] = {}
    for layer_configs_one_worker in layer_configs:
        for layer_name, layer_config in layer_configs_one_worker.items():
            if layer_name not in merged_layer_configs:
                merged_layer_configs[layer_name] = layer_config
            else:
                assert merged_layer_configs[layer_name] == layer_config, (
                    "The KV cache configs for the same layer are different "
                    "across workers. This is not supported yet."
                )

    # When speculating with more than 1 speculative module (e.g. multi-layered MTP)
    # tag every sliding window with how many extra tokens to retain in the window.
    extra_retained_tokens = max(0, vllm_config.num_prefill_lookahead_tokens - 1)
    for layer_name, layer_config in merged_layer_configs.items():
        config = layer_config.manager_config
        if isinstance(config.params, SlidingWindowManager.Params):
            merged_layer_configs[layer_name] = replace(
                layer_config,
                manager_config=config.replace_params(
                    extra_retained_tokens=extra_retained_tokens
                ),
            )

    # Get global KV cache groups. This also handles spec unification for
    # hybrid models when disable_hybrid_kv_cache_manager is enabled.
    # After this call, merged_layer_configs may be modified in-place.
    global_kv_cache_groups = get_kv_cache_groups_from_builder(
        builder, vllm_config, merged_layer_configs
    )
    _annotate_draft_groups(vllm_config, merged_layer_configs, global_kv_cache_groups)
    return global_kv_cache_groups


class DefaultKVCacheConfigBuilder(KVCacheConfigBuilder):
    """Default grouping and placement, backed by the module-level functions here.

    !!! note
        This class is part of the experimental `KVCacheConfigBuilder`
        interface and is subject to change.

    Subclasses override only the hooks they need. The planning flow and its
    invariants (`num_gpu_blocks_override`, null-block reservation, auto-fit,
    admission checks, cross-rank convergence) stay in the Core-owned
    `plan_kv_cache`.
    """

    def filter_kv_cache_layouts(
        self,
        vllm_config: VllmConfig,
        candidates: Sequence[KVCacheLayout],
        layer_configs: Sequence[KVCacheLayerConfig],
    ) -> list[KVCacheLayout]:
        """See `KVCacheConfigBuilder.filter_kv_cache_layouts`.

        Enforces the default HMA and block-packing layout requirements.
        """
        supported_names = [layout.name for layout in candidates]
        filtered = list(candidates)
        # A block-compact layout means the block is densely packed in memory, so any
        # mix of specs can re-interpret HNC with different sizes as long as the total
        # number of bytes is the same. If not block-compact, each spec must agree on
        # HNC to alias the same page (this aliasing is done by the Hybrid Memory
        # Allocator, HMA). Specs without per-layer views lay out their own raw
        # backing tensor.
        view_configs = tuple(lc for lc in layer_configs if lc.spec.has_layer_views)
        kv_cache_specs = [lc.spec for lc in view_configs]
        hnc_shapes = {
            (spec.num_heads, spec.num_states, spec.page_size_bytes)
            for spec in kv_cache_specs
        }
        if len(hnc_shapes) > 1:
            filtered = [m for m in filtered if m.is_block_compact]
            if not filtered:
                raise ValueError(
                    "Specs with mixed HNC shapes need a block-compact layout, but "
                    f"none is in the candidate layouts: {supported_names}."
                )

        # Self-addressed per-request rings (e.g. the kpool tail) are replicated
        # state like Mamba and don't need a separate draft group.
        dcp_sharding = {
            lc.spec.dcp_sharded
            for lc in view_configs
            if isinstance(lc.spec, AttentionSpec)
            and lc.manager_cls.uses_slot_mapping
            and lc.spec.uses_slot_mapping
        }
        page_sizes = {spec.page_size_bytes for spec in kv_cache_specs}
        is_hybrid = any(isinstance(spec, MambaSpec) for spec in kv_cache_specs)
        if len(dcp_sharding) > 1 and len(page_sizes) > 1 and not is_hybrid:
            # Sharded target and replicated draft caches need independent groups.
            # Block-outer layouts can pack those groups without equalizing pages.
            # Targets with linear-attention layers (MambaSpec: Mamba, KDA, GDN) are
            # not narrowed to block-outer layouts: they keep a layer-compact layout,
            # and page unification pads the draft's smaller pages up to the target's.
            # Their state pages force large blocks (1536 tokens for Kimi-K3 at TP8)
            # that packed attention caches cannot split into kernel blocks, and NIXL
            # cannot transfer packed rows that hold the state.
            filtered = [layout for layout in filtered if layout.is_block_outermost]
            if not filtered:
                raise ValueError(
                    "DCP with a replicated draft and mixed KV page sizes requires "
                    f"a block-outer KV cache layout; candidates: {supported_names}."
                )

        return filtered

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        """See `KVCacheConfigBuilder.get_kv_cache_groups`.

        A model implementing `SupportsKVCacheGrouping` owns the grouping
        decision; otherwise the default grouping is used.
        """
        if not vllm_config.model_config.supports_kv_cache_grouping:
            return get_kv_cache_groups(vllm_config, layer_configs)
        if vllm_config.attention_config.hisparse_config is not None:
            raise ValueError(
                "A model-declared get_kv_cache_groups cannot be combined "
                "with HiSparse, which owns its own KV cache grouping. "
                "Remove one of them."
            )
        model_cls, _ = vllm_config.model_config.registry.resolve_model_cls(
            vllm_config.model_config.architectures,
            vllm_config.model_config,
        )
        return model_cls.get_kv_cache_groups(vllm_config, layer_configs)

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        """See `KVCacheConfigBuilder.get_kv_cache_config_from_groups`."""
        if len(kv_cache_groups) == 0:
            # Attention free models do not have KV cache.
            # Return num_blocks=1 as BlockPool always needs a null_block.
            return KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=(
                    vllm_config.cache_config.prefix_cache_retention_interval
                ),
            )
        return get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )

    def _get_pool_bytes_per_block(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
    ) -> int | None:
        """Page-class pools are several device allocations: one id costs the
        sum of the class pages. Overlay keeps Core's one-backing probe."""
        device_groups = [g for g in kv_cache_groups if not g.host_resident]
        if _groups_use_independent_slabs(
            device_groups, _layout_if_resolved(vllm_config)
        ) and not _pools_forced_upstream():
            return _pool_bytes_per_block(vllm_config, device_groups)
        return None


def shrink_kv_cache_configs(
    vllm_config: VllmConfig, kv_cache_configs: list[KVCacheConfig], num_blocks: int
) -> None:
    """Lower num_blocks of every config in place after measured sizing. The
    tensors' size follows (their strides and offsets keep describing the
    reservation). Raises if max_model_len no longer fits.
    """
    builder = get_kv_cache_config_builder(vllm_config)
    for kv_cache_config in kv_cache_configs:
        assert num_blocks <= kv_cache_config.num_blocks
        kv_cache_config.kv_cache_tensors = [
            tensor
            if tensor.host_resident
            else replace(
                tensor, size=num_blocks * tensor.size // kv_cache_config.num_blocks
            )
            for tensor in kv_cache_config.kv_cache_tensors
        ]
        groups = kv_cache_config.kv_cache_groups
        if groups:
            # The null block is held back by the BlockPool, as in the capacity
            # check of `get_kv_cache_configs`.
            _check_enough_kv_cache_memory(
                (num_blocks - 1)
                * _pool_bytes_per_block_from_builder(builder, vllm_config, groups),
                partial(
                    _max_memory_usage_bytes_from_groups, builder, vllm_config, groups
                ),
                vllm_config.model_config.max_model_len,
                partial(
                    _estimate_max_model_len_from_groups, builder, vllm_config, groups
                ),
                _more_kv_cache_memory_hint(vllm_config, after_warmup=True),
            )
        kv_cache_config.num_blocks = num_blocks


def finalize_extensible_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    compilation_times: list["CompilationTimes"],
) -> int:
    """Settle the KV cache size from the memory workers measured after warmup.

    Every rank must agree on one block count, so the minimum becomes the
    scheduler's num_blocks; the caller commits it on the workers. Raises if
    max_model_len no longer fits.
    """
    # No measurements: the elastic-EP scale-up path skips warmup. Elastic EP
    # leaves the extensible KV cache off, so this branch is not reached; it
    # keeps the capacity.
    block_counts = (
        times.num_kv_blocks
        for times in compilation_times
        if times.num_kv_blocks is not None
    )
    num_blocks = min(block_counts, default=kv_cache_config.num_blocks)
    num_blocks = min(num_blocks, kv_cache_config.num_blocks)
    builder = get_kv_cache_config_builder(vllm_config)
    stages = kv_cache_config.pipeline_stages
    groups_per_stage = [kv_cache_config.stage_groups(stage.layers) for stage in stages]
    # The null block is held back by the BlockPool, as in the capacity check of
    # `plan_kv_cache`.
    available_memory = [(num_blocks - 1) * stage.bytes_per_block for stage in stages]
    # A context length auto-fitted to the reserved capacity, before CUDA graphs
    # and warmup took their share, is fitted again to the measured one.
    _fit_and_check_kv_cache_memory(
        builder, vllm_config, groups_per_stage, available_memory, after_warmup=True
    )
    kv_cache_config.num_blocks = num_blocks
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    if kv_cache_config.kv_cache_groups:
        update_kv_cache_capacity(vllm_config, kv_cache_config)
    return num_blocks
