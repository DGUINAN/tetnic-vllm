# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
__version__ = "1.2.0"

# Registers torch.ops._vllm_fa2_C.sm70_grouped_long_fwd (1Cat long-context),
# unless vLLM's FA2 extension already provides it: 1Cat builds after
# 949728e89 compile a newer copy into _vllm_fa2_C, and registering the same
# op twice aborts the process (tetnic, 2026-09-28).
from contextlib import suppress


def _fa2_has_grouped_long() -> bool:
    try:
        import torch
        from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401
    except ImportError:
        return False
    namespace = getattr(torch.ops, "_vllm_fa2_C", None)
    return namespace is not None and hasattr(namespace, "sm70_grouped_long_fwd")


if not _fa2_has_grouped_long():
    with suppress(ImportError):
        from flash_attn_v100 import sm70_grouped_long as _sm70_grouped_long  # noqa: F401

from flash_attn_v100.flash_attn_interface import (
    flash_attn_bhmd_func,
    flash_attn_decode_paged,
    flash_attn_decode_paged_wmma,
    flash_attn_decode_paged_xqa,
    flash_attn_decode_paged_xqa_available,
    flash_attn_decode_qk_scores,
    flash_attn_func,
    flash_attn_grouped_e4m3_fp32_available,
    flash_attn_grouped_e4m3_fp32_paged,
    flash_attn_grouped_verify_max_query_tokens,
    flash_attn_grouped_verify_paged,
    flash_attn_grouped_verify_tiled,
    flash_attn_grouped_verify_request_major_abi_version,
    flash_attn_lse,
    flash_attn_prefill_paged,
    flash_attn_prefill_paged_bfla,
    flash_attn_prefill_paged_bhmd,
    flash_attn_prefill_paged_d256_bm32_allp_pair_scratch,
    flash_attn_prefill_paged_d256_bm32_allp_pair_scratch_splitkv3,
    flash_attn_prefill_paged_splitkv,
    flash_attn_qk_scores,
    flash_attn_turboquant_decode_paged,
    flash_attn_turboquant_decode_paged_available,
    fp8_e4m3_paged_kv_to_fp16,
    fp8_e5m2_paged_kv_to_fp16,
    flash_v100_forward,
    cpp_clipboard_hits,
)

__all__ = [
    "fp8_e4m3_paged_kv_to_fp16",
    "fp8_e5m2_paged_kv_to_fp16",
    "flash_attn_decode_qk_scores",
    "flash_attn_decode_paged",
    "flash_attn_decode_paged_xqa",
    "flash_attn_decode_paged_xqa_available",
    "flash_attn_decode_paged_wmma",
    "flash_attn_grouped_verify_max_query_tokens",
    "flash_attn_grouped_verify_paged",
    "flash_attn_grouped_verify_tiled",
    "flash_attn_grouped_verify_request_major_abi_version",
    "flash_attn_grouped_e4m3_fp32_paged",
    "flash_attn_grouped_e4m3_fp32_available",
    "flash_attn_turboquant_decode_paged",
    "flash_attn_turboquant_decode_paged_available",
    "flash_attn_bhmd_func",
    "flash_attn_func",
    "flash_attn_lse",
    "flash_attn_prefill_paged",
    "flash_attn_prefill_paged_d256_bm32_allp_pair_scratch",
    "flash_attn_prefill_paged_d256_bm32_allp_pair_scratch_splitkv3",
    "flash_attn_prefill_paged_bfla",
    "flash_attn_prefill_paged_bhmd",
    "flash_attn_prefill_paged_splitkv",
    "flash_attn_qk_scores",
    "flash_v100_forward",
    "cpp_clipboard_hits",
]
