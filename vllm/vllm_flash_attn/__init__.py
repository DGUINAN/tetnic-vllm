# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.machinery
import os
import sys
import types

# In symlink mode (VLLM_FLASH_ATTN_SRC_DIR), cute/ is a symlink to the real
# source tree and its files use `flash_attn.cute.*` imports (not rewritten).
# Register a virtual `flash_attn` package so those imports resolve.
_cute_dir = os.path.join(os.path.dirname(__file__), "cute")
if os.path.islink(_cute_dir) and "flash_attn" not in sys.modules:
    _fa_mod = types.ModuleType("flash_attn")
    _fa_mod.__path__ = [os.path.dirname(os.path.realpath(_cute_dir))]
    _fa_mod.__package__ = "flash_attn"
    _fa_mod.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn", None, is_package=True
    )
    _fa_mod.__spec__.submodule_search_locations = _fa_mod.__path__
    sys.modules["flash_attn"] = _fa_mod

from vllm.vllm_flash_attn.flash_attn_interface import (  # noqa: E402
    FA2_AVAILABLE,
    FA3_AVAILABLE,
    compile_flash_attn_varlen_func_from_specs,
    fa_version_unsupported_reason,
    flash_attn_varlen_func,
    get_scheduler_metadata,
    is_fa_version_supported,
)

# SM70 addition (FLASH_ATTN_V100): FA2/FA3 .so may be absent there, so V100
# only warns and keeps the package importable. Every other device raises as
# in vLLM main. Later (not in stone): FA2/FA3 on V100.
def _sm70_device() -> bool:
    try:
        from vllm.platforms import current_platform

        return bool(
            current_platform.is_cuda() and current_platform.is_device_capability(70)
        )
    except Exception:
        return False


if not (FA2_AVAILABLE or FA3_AVAILABLE) and not _sm70_device():
    raise ImportError(
        "vllm.vllm_flash_attn requires the CUDA flash attention extensions "
        "(_vllm_fa2_C or _vllm_fa3_C). On ROCm, use upstream flash_attn."
    )
if not (FA2_AVAILABLE or FA3_AVAILABLE):
    import warnings

    warnings.warn(
        "vllm.vllm_flash_attn: neither _vllm_fa2_C nor _vllm_fa3_C loaded. "
        "FLASH_ATTN_V100 / 1Cat sidecar still works. Callers of "
        "flash_attn_varlen_func need FA2/FA3.",
        stacklevel=1,
    )

__all__ = [
    "compile_flash_attn_varlen_func_from_specs",
    "fa_version_unsupported_reason",
    "flash_attn_varlen_func",
    "get_scheduler_metadata",
    "is_fa_version_supported",
]
