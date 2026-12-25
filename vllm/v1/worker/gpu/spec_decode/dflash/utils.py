# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)

logger = init_logger(__name__)


def _draft_cache_config(vllm_config: VllmConfig, speculative_config):
    """Draft KV dtype. ``None`` inherits the target. ``auto`` is model dtype.

    Cycle 29 e5m2 inherit: LCM 1648 but spec accept ~0% (2471 drafted / 2
    accepted) → ~2 tok/s. Cycle 22b fp16 draft was ~54% accept. Keep auto
    as fp16 for quality/HE. e5m2 draft KV is later (numeric), not HE.
    """
    draft_kv = speculative_config.kv_cache_dtype
    if draft_kv is None:
        return vllm_config.cache_config
    target_kv = vllm_config.cache_config.cache_dtype
    if draft_kv == "auto" and str(target_kv).startswith("fp8"):
        logger.info_once(
            "DFlash kv_cache_dtype=auto is model fp16, not target %s. "
            "Page bytes 2x → LCM 2*page. e5m2 inherit killed accept (Cycle 29).",
            target_kv,
        )
    return replace(vllm_config.cache_config, cache_dtype=draft_kv)


def with_draft_dtype(vllm_config: VllmConfig, dtype: torch.dtype) -> VllmConfig:
    """A shallow copy of `vllm_config` whose model_config reports `dtype`.

    The draft also reads target facts (layer count, vocab size) from this
    model_config, so only its dtype is swapped."""
    if vllm_config.model_config.dtype == dtype:
        return vllm_config
    model_config = copy.copy(vllm_config.model_config)
    model_config.dtype = dtype
    vllm_config = copy.copy(vllm_config)
    vllm_config.model_config = model_config
    return vllm_config


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            # Cycle 32: FA-V100 DFlash still 0% with causal=False. HE uses
            # Triton (Cycle 22b/31 ~54%). Target stays FLASH_ATTN_V100.
            backend=speculative_config.attention_backend,
        ),
        cache_config=_draft_cache_config(vllm_config, speculative_config),
        load_config=get_draft_load_config(vllm_config),
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(draft_vllm_config)
    # Build the draft's weights and KV cache in its own dtype (see
    # DFlashSpeculatorConfig.resolve_draft_dtype); a no-op when it matches the
    # target's.
    draft_vllm_config = with_draft_dtype(draft_vllm_config, draft_model_config.dtype)
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm.platforms import current_platform

    # SM70's DFlash2 top-k needs an unquantized head, so a quantized target
    # head isn't shared there. Other GPUs share as in vLLM main.
    sm70 = current_platform.is_cuda() and current_platform.is_device_capability(70)
    target_unquant = target_lm_head is not None and (
        not sm70
        or isinstance(
            target_lm_head.quant_method,
            (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
        )
    )
    if (
        target_lm_head is not None
        and target_unquant
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head
        # The shared head keeps the target's head dtype when the draft runs in
        # its own dtype; DFlashSpeculator.to_head_dtype casts its input.
        for module in dflash_model.modules():
            if isinstance(module, LogitsProcessor):
                module.head_dtype = vllm_config.model_config.head_dtype

    late_head = getattr(dflash_model, "lm_head", None)
    if (
        getattr(dflash_model, "_late_head", False)
        and late_head is not None
        and late_head is not target_lm_head
        and getattr(late_head, "weight", None) is not None
        and late_head.weight.is_meta
    ):
        _materialize_late_head(late_head, target_lm_head)

    return dflash_model


def _materialize_late_head(draft_head: nn.Module, target_head) -> None:
    """Allocate the draft's dense LM head and fill it from the target's.

    Used when the target head cannot be shared (quantized on SM70, where the
    DFlash2 candidate top-k needs a dense head). The target's quant method
    exposes dequantize_rows(layer, r0, r1, dtype) (the GGUF plugin does).
    """
    import torch

    fill = getattr(getattr(target_head, "quant_method", None), "dequantize_rows", None)
    if fill is None:
        raise RuntimeError(
            "DFlash late LM head needs a target head that exposes "
            "quant_method.dequantize_rows(layer, r0, r1, dtype); set "
            "VLLM_DFLASH_LATE_HEAD=0 for targets that do not."
        )
    torch.cuda.empty_cache()
    old = draft_head.weight
    rows, cols = old.shape
    new = torch.zeros((rows, cols), dtype=old.dtype, device=torch.device("cuda"))
    target_rows = int(target_head.qweight.shape[0]) if hasattr(target_head, "qweight") else rows
    step = 8192
    for r0 in range(0, min(rows, target_rows), step):
        r1 = min(rows, target_rows, r0 + step)
        new[r0:r1] = fill(target_head, r0, r1, old.dtype)
    release = getattr(getattr(target_head, "quant_method", None), "release_dense_source", None)
    if release is not None:
        release(target_head)
    param = nn.Parameter(new, requires_grad=False)
    for key, value in old.__dict__.items():
        if key not in param.__dict__:
            setattr(param, key, value)
    draft_head.weight = param
    draft_head._dense_head_is_scratch = True
    logger.info(
        "DFlash late LM head materialized from the target (%d x %d, %.2f GiB).",
        rows,
        cols,
        new.numel() * new.element_size() / 2**30,
    )
