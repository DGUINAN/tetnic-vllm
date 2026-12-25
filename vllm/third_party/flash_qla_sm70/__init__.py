# SPDX-License-Identifier: MIT
# Gift: 1Cat FlashQLA SM70 decode sidecar. Not a port of qwen_gdn_linear_attn.py.

from vllm.third_party.flash_qla_sm70.fused_fwd import (
    gdn_decode_mixed_qkv_ddtree_state_sm70,
    gdn_decode_mixed_qkv_global_state_sm70,
)

__all__ = [
    "gdn_decode_mixed_qkv_global_state_sm70",
    "gdn_decode_mixed_qkv_ddtree_state_sm70",
]
