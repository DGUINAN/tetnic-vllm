# SPDX-License-Identifier: MIT
# From: 1cat-1.5.0/src/flash_qla/ops/gated_delta_rule/chunk/sm70/fused_fwd.py
# Decode wrappers only. Prefill TileLang stays in 1Cat.

"""SM70 FlashQLA GDN decode sidecar for the lab graft."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_EXT = None
_EXT_LOAD_ERROR: Exception | None = None
_PREBUILT_EXTENSION = "flash_qla_sm70_gdn_strided"
_PREBUILT_EXTENSION_PATH_ENV = "FLASH_QLA_SM70_PREBUILT_EXTENSION_PATH"
_SM70_GENCODE_FLAGS = [
    "-gencode=arch=compute_70,code=sm_70",
]


def _source_cu() -> Path:
    graft = Path(__file__).resolve().parents[3]
    return graft / "flash-qla-sm70" / "csrc" / "gdn_forward.cu"


def _load_ext():
    global _EXT, _EXT_LOAD_ERROR
    if _EXT is not None:
        return _EXT
    if _EXT_LOAD_ERROR is not None:
        raise RuntimeError(
            "SM70 FlashQLA extension initialization previously failed."
        ) from _EXT_LOAD_ERROR
    if not torch.cuda.is_available():
        raise RuntimeError("SM70 FlashQLA backend requires CUDA.")

    prebuilt_path = os.environ.get(_PREBUILT_EXTENSION_PATH_ENV)
    if prebuilt_path:
        path = Path(prebuilt_path).expanduser()
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            spec = importlib.util.spec_from_file_location(_PREBUILT_EXTENSION, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load extension spec from {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _EXT = module
            return _EXT
        except Exception as exc:
            _EXT_LOAD_ERROR = exc
            raise RuntimeError(
                f"Failed to load {_PREBUILT_EXTENSION_PATH_ENV}={path}."
            ) from exc

    try:
        _EXT = importlib.import_module(_PREBUILT_EXTENSION)
        return _EXT
    except ModuleNotFoundError as exc:
        if exc.name != _PREBUILT_EXTENSION:
            _EXT_LOAD_ERROR = exc
            raise
    except Exception as exc:
        _EXT_LOAD_ERROR = exc
        raise RuntimeError(
            "Bundled SM70 FlashQLA extension failed to load."
        ) from exc

    src = _source_cu()
    try:
        _EXT = load(
            name="flash_qla_sm70_gdn_strided",
            sources=[str(src)],
            extra_cuda_cflags=["-O3", *_SM70_GENCODE_FLAGS],
            extra_cflags=["-O3"],
            verbose=bool(int(os.environ.get("FLASH_QLA_SM70_VERBOSE_BUILD", "0"))),
        )
    except Exception as exc:
        _EXT_LOAD_ERROR = exc
        raise
    return _EXT


def gdn_decode_mixed_qkv_global_state_sm70(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    output: torch.Tensor,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    """Fused SM70 mixed-QKV decode against vLLM global state slots."""
    tensors = [mixed_qkv, a, b, A_log, dt_bias, state, state_indices, output]
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("SM70 GDN decode tensors must be CUDA tensors.")
    if any(tensor.device != mixed_qkv.device for tensor in tensors):
        raise ValueError("SM70 GDN decode tensors must be on the same CUDA device.")
    for name, tensor in (
        ("a", a),
        ("b", b),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("state_indices", state_indices),
        ("output", output),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if mixed_qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("mixed_qkv must be fp16, bf16, or fp32.")
    if a.dtype != mixed_qkv.dtype or b.dtype != mixed_qkv.dtype:
        raise ValueError("a and b must match mixed_qkv dtype.")
    if output.dtype != mixed_qkv.dtype:
        raise ValueError("output must match mixed_qkv dtype.")
    if A_log.dtype != torch.float32:
        raise ValueError("A_log must be float32.")
    if state_indices.dtype != torch.int32:
        raise ValueError("state_indices must be int32.")
    if mixed_qkv.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("mixed_qkv, a, and b must be rank-2 tensors.")
    if mixed_qkv.stride(1) != 1 or mixed_qkv.stride(0) < mixed_qkv.shape[1]:
        raise ValueError(
            "mixed_qkv must have dense columns and row stride >= logical width; "
            f"shape={tuple(mixed_qkv.shape)} stride={tuple(mixed_qkv.stride())}"
        )
    if state.ndim != 4 or output.ndim != 3:
        raise ValueError("state must be [slots,Hv,V,K], output [T,Hv,V].")
    tokens = mixed_qkv.shape[0]
    _, v_heads, v_dim, k_dim = state.shape
    if k_dim != 128 or v_dim != 128:
        raise ValueError("SM70 FlashQLA decode currently supports K=V=128.")
    if state.stride()[1:] != (v_dim * k_dim, k_dim, 1):
        raise ValueError(
            "state inner layout must be [slots,Hv,V,K] with contiguous [Hv,V,K] "
            f"pages; got stride={tuple(state.stride())}"
        )
    if a.shape != (tokens, v_heads) or b.shape != (tokens, v_heads):
        raise ValueError("a/b must have shape [T,Hv].")
    if A_log.shape != (v_heads,) or dt_bias.shape != (v_heads,):
        raise ValueError("A_log/dt_bias must have shape [Hv].")
    if state_indices.shape != (tokens,):
        raise ValueError("state_indices must have shape [T].")
    if output.shape != (tokens, v_heads, v_dim):
        raise ValueError("output must have shape [T,Hv,V].")
    if scale is None:
        scale = k_dim**-0.5
    ext = _load_ext()
    ext.gdn_decode_mixed_qkv_global_state(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        state_indices,
        output,
        float(scale),
        bool(use_qk_l2norm_in_kernel),
    )
    return output


def gdn_decode_mixed_qkv_ddtree_state_sm70(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    parent_ids: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    """Parent-aware sequential spec decode against vLLM global state."""
    tensors = [
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        state_indices,
        parent_ids,
        num_accepted_tokens,
        cu_seqlens,
        output,
    ]
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("SM70 DDTree GDN tensors must be CUDA tensors.")
    if any(tensor.device != mixed_qkv.device for tensor in tensors):
        raise ValueError("SM70 DDTree GDN tensors must be on the same CUDA device.")
    for name, tensor in (
        ("a", a),
        ("b", b),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("state_indices", state_indices),
        ("parent_ids", parent_ids),
        ("num_accepted_tokens", num_accepted_tokens),
        ("cu_seqlens", cu_seqlens),
        ("output", output),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if mixed_qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("mixed_qkv must be fp16, bf16, or fp32.")
    if a.dtype != mixed_qkv.dtype or b.dtype != mixed_qkv.dtype:
        raise ValueError("a and b must match mixed_qkv dtype.")
    if output.dtype != mixed_qkv.dtype:
        raise ValueError("output must match mixed_qkv dtype.")
    if A_log.dtype != torch.float32:
        raise ValueError("A_log must be float32.")
    if state_indices.dtype != torch.int32:
        raise ValueError("state_indices must be int32.")
    if parent_ids.dtype != torch.int32:
        raise ValueError("parent_ids must be int32.")
    if num_accepted_tokens.dtype != torch.int32:
        raise ValueError("num_accepted_tokens must be int32.")
    if cu_seqlens.dtype != torch.int32:
        raise ValueError("cu_seqlens must be int32.")
    if mixed_qkv.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError("mixed_qkv, a, and b must be rank-2 tensors.")
    if mixed_qkv.stride(1) != 1 or mixed_qkv.stride(0) < mixed_qkv.shape[1]:
        raise ValueError(
            "mixed_qkv must have dense columns and row stride >= logical width"
        )
    if state.ndim != 4 or output.ndim != 3:
        raise ValueError("state must be [slots,Hv,V,K], output [T,Hv,V].")
    if state_indices.ndim != 2 or parent_ids.ndim != 2:
        raise ValueError("state_indices and parent_ids must be rank-2 tensors.")
    if parent_ids.shape != state_indices.shape:
        raise ValueError("parent_ids must match state_indices shape.")
    tokens = mixed_qkv.shape[0]
    num_sequences = state_indices.shape[0]
    _, v_heads, v_dim, k_dim = state.shape
    if k_dim != 128 or v_dim != 128:
        raise ValueError("SM70 FlashQLA DDTree decode currently supports K=V=128.")
    if state.stride()[1:] != (v_dim * k_dim, k_dim, 1):
        raise ValueError(
            "state inner layout must be [slots,Hv,V,K] with contiguous [Hv,V,K] pages"
        )
    if a.shape != (tokens, v_heads) or b.shape != (tokens, v_heads):
        raise ValueError("a/b must have shape [T,Hv].")
    if A_log.shape != (v_heads,) or dt_bias.shape != (v_heads,):
        raise ValueError("A_log/dt_bias must have shape [Hv].")
    if num_accepted_tokens.shape != (num_sequences,):
        raise ValueError("num_accepted_tokens must have shape [N].")
    if cu_seqlens.shape != (num_sequences + 1,):
        raise ValueError("cu_seqlens must have shape [N + 1].")
    if output.shape != (tokens, v_heads, v_dim):
        raise ValueError("output must have shape [T,Hv,V].")
    if scale is None:
        scale = k_dim**-0.5
    ext = _load_ext()
    ext.gdn_decode_mixed_qkv_ddtree_state(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        state_indices,
        parent_ids,
        num_accepted_tokens,
        cu_seqlens,
        output,
        float(scale),
        bool(use_qk_l2norm_in_kernel),
    )
    return output
