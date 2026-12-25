# SPDX-License-Identifier: Apache-2.0
"""Shims so 1Cat flash_attn_v100.py imports on vLLM main. Not CUDA."""
from __future__ import annotations

from typing import Any

try:
    from vllm.forward_context import CUDAGRAPH_VARIANT_LONG_CONTEXT as _CV
    CUDAGRAPH_VARIANT_LONG_CONTEXT = _CV
except ImportError:
    CUDAGRAPH_VARIANT_LONG_CONTEXT = "LONG_CONTEXT"


def get_dflash_model_draft_tokens(spec_config: Any) -> int:
    try:
        from vllm.config.speculative import (
            get_dflash_model_draft_tokens as _fn,
        )
        return int(_fn(spec_config))
    except Exception:
        pass
    if spec_config is None:
        return 0
    return int(getattr(spec_config, "num_speculative_tokens", 0) or 0)


class PrefixAnchoredSWASpec:
    """Sentinel only. Main has no this spec; isinstance checks stay false."""
    decode_sliding_window = None


def uses_dflash_selector_engine(vllm_config: Any) -> bool:
    """Whether the configured DFlash algorithm exposes selector inputs.

    1Cat keeps this on ``vllm.v1.worker.gpu.spec_decode``. Main has no such
    helper; the previous import from ``spec_decode.utils`` always failed and
    the except returned False, so FA-V100 never marked DFlash2 selector
    target attention (Cycle 7b grouped-verify ``marker=False``).
    Dispatch is the inference-algorithm contract (selector_top_k), not a
    checkpoint identity.
    """
    from collections.abc import Mapping

    speculative_config = getattr(vllm_config, "speculative_config", None)
    if (
        speculative_config is None
        or getattr(speculative_config, "method", None) != "dflash"
    ):
        return False
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    hf_config = getattr(draft_model_config, "hf_config", None)
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    if not isinstance(dflash_config, Mapping):
        return False
    try:
        return int(dflash_config.get("selector_top_k", 0) or 0) > 0
    except (TypeError, ValueError):
        return False
