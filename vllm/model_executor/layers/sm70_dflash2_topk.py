# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 DFlash2 candidate top-k.

From: 1Cat ``vocab_parallel_embedding.py``
  ``maybe_get_sm70_dflash2_top20`` / ``_maybe_sm70_dflash2_qpn8_rerank`` /
  ``maybe_prepare_sm70_lm_head_top1``
and ``qwen3_dflash2.py`` ``compute_candidates``.

QPN8+rerank is TP=4 and shape (62080, 5120). This box is TP=2, so that
path returns None. Production 1Cat TP=2 uses unquantized apply + torch.topk.
Ops live in ``torch.ops._C``, registered by the vendored ``vllm._sm70_prod_C``.
Generic ``get_top_k_tokens`` on Cycle 16 ranked vocab ids 0-7.
"""

from __future__ import annotations

import os

import torch

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

logger = init_logger(__name__)

_SM70_DFLASH2_QPN8_LM_HEAD_SHAPE = (62080, 5120)
_SM70_DFLASH2_QPN8_MAX_ROWS = 8
_SM70_DFLASH2_QPN8_CANDIDATES = 64
_SM70_DFLASH2_QPN8_SPLIT_K = 8
_SM70_DFLASH2_QPN8_ACCUMULATOR_CHAINS = 1
_SM70_DFLASH2_RERANK_CTA_N = 128
_SM70_DFLASH2_RERANK_SPLIT_K = 10

_C = None


def _ops():
    global _C
    if _C is None:
        # the TurboMind SM70 ops register into torch.ops._C from the vendored
        # extension; vllm._C is not built for CUDA
        from vllm.model_executor.layers.quantization.sm70_fp8_tm import (
            ops_available,
        )

        ops_available()
        _C = torch.ops._C
    return _C


def _env_on(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# tetnic L1: the draft's candidate LM head in block FP8 (TurboMind W8A16)
# instead of a second FP16 copy of the whole head. Decode is bandwidth-bound
# and this copy is read every step (124,160 x 5,120 per GPU at TP=2: 1.27 GB
# FP16 -> 0.64 GB FP8, also 0.64 GB less VRAM). Only the draft's candidates
# use it; the target still verifies with the FP16 head, so outputs cannot
# change, only acceptance. VLLM_SM70_DFLASH2_LM_HEAD_FP8=1 enables it.
_LM_HEAD_FP8: bool | None = None


def _draft_lm_head_fp8() -> bool:
    global _LM_HEAD_FP8
    if _LM_HEAD_FP8 is None:
        value = os.environ.get("VLLM_SM70_DFLASH2_LM_HEAD_FP8", "0").strip()
        if value not in ("0", "1"):
            raise ValueError(
                f"VLLM_SM70_DFLASH2_LM_HEAD_FP8={value!r}: expected 0 or 1"
            )
        _LM_HEAD_FP8 = value == "1"
    return _LM_HEAD_FP8


def _quantize_block_fp8_rows(
    weight: torch.Tensor, rows_per_chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] fp16 -> (fp8 [N, K], fp32 scales [N/128, K/128]), a chunk of
    rows at a time so no full fp32 copy of the head is ever made. Zero rows
    fill N up to a multiple of 128; the caller cuts their logits off."""
    rows, k = weight.shape
    n = -(-rows // 128) * 128
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scales = torch.empty((n // 128, k // 128), dtype=torch.float32, device=weight.device)
    for r0 in range(0, n, rows_per_chunk):
        r1 = min(n, r0 + rows_per_chunk)
        wf = torch.nn.functional.pad(
            weight[r0:r1].float(), (0, 0, 0, max(0, r1 - rows))
        ).reshape((r1 - r0) // 128, 128, k // 128, 128)
        s = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
        q[r0:r1] = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(r1 - r0, k).to(
            torch.float8_e4m3fn
        )
        scales[r0 // 128 : r1 // 128] = s
    return q, scales


def _prepare_fp8_lm_head(layer: torch.nn.Module, weight: torch.Tensor) -> bool:
    n, k = weight.shape
    if k % 128 or not hasattr(_ops(), "fp8_sm70_prepare"):
        return False
    from vllm.model_executor.layers.quantization.sm70_fp8_tm import prepare

    q, scales = _quantize_block_fp8_rows(weight)
    if getattr(layer, "_dense_head_is_scratch", False):
        # The draft's dense head was filled from a quantized target head only to
        # feed this FP8 copy (late head, e.g. GGUF target on a single GPU).
        # Release its storage before packing: packing needs several GiB of
        # temporaries and the FP16 copy is never read again.
        weight.untyped_storage().resize_(0)
        torch.cuda.empty_cache()
    tw, ts, meta = prepare(q, scales, 128, False, dense_prefill=False)
    del q
    layer._sm70_fp8_lm_head = (tw, ts, int(meta[0].item()), int(meta[1].item()), n)
    logger.info_once(
        "SM70 DFlash2 draft lm_head in block FP8 shape=%s (%.2f GB instead of "
        "a %.2f GB FP16 copy)", (n, k), tw.numel() * tw.element_size() / 1e9,
        n * k * 2 / 1e9,
    )
    return True


def maybe_prepare_sm70_lm_head(layer: torch.nn.Module) -> bool:
    """Pack TurboMind fp16 layout. From: maybe_prepare_sm70_lm_head_top1."""
    if getattr(layer, "_sm70_f16_prepared", False):
        return True
    if getattr(layer, "_sm70_fp8_lm_head", None) is not None:
        layer._sm70_f16_prepared = True  # shared FP8 head (tetnic L2b)
        return True
    if layer.__class__.__name__ != "ParallelLMHead":
        return False
    weight = getattr(layer, "weight", None)
    if (
        weight is None
        or weight.dtype != torch.float16
        or not weight.is_cuda
        or weight.ndim != 2
    ):
        return False
    # SM70 only; check before loading the SM70 ops (other builds lack them).
    if torch.cuda.get_device_capability(weight.device) != (7, 0):
        return False
    ops = _ops()
    if _draft_lm_head_fp8() and _prepare_fp8_lm_head(layer, weight):
        layer._sm70_f16_prepared = True  # candidates path is ready
        return True
    if not hasattr(ops, "sm70_f16_prepare"):
        return False
    prepared = ops.sm70_f16_prepare(weight)
    layer._sm70_f16_tm_weight = prepared[0]
    layer._sm70_f16_k_ld = int(prepared[1][0].item())
    layer._sm70_f16_prepared = True
    _prepare_qpn8_rerank(layer)
    logger.info_once(
        "SM70 DFlash2 lm_head f16 layout prepared shape=%s tp=%s qpn8=%s",
        tuple(weight.shape),
        getattr(layer, "tp_size", 1),
        bool(getattr(layer, "_sm70_dflash2_qpn8_rerank_prepared", False)),
    )
    return True


def _prepare_qpn8_rerank(layer: torch.nn.Module) -> bool:
    """From: _prepare_sm70_dflash2_qpn8_rerank. TP=4 only."""
    if getattr(layer, "_sm70_dflash2_qpn8_rerank_prepared", False):
        return True
    if not _env_on("VLLM_SM70_DFLASH2_QPN8_RERANK", False):
        return False
    ops = _ops()
    required = (
        "fp8_qpn8_prepare_sm70",
        "fp8_qpn8_gemm_sm70_out",
        "sm70_f16_indexed_rerank_packed_out",
    )
    if any(not hasattr(ops, n) for n in required):
        return False
    if tuple(layer.weight.shape) != _SM70_DFLASH2_QPN8_LM_HEAD_SHAPE:
        logger.warning_once(
            "SM70 DFlash2 QPN8 rerank needs LM-head %s; got %s.",
            _SM70_DFLASH2_QPN8_LM_HEAD_SHAPE,
            tuple(layer.weight.shape),
        )
        return False
    if getattr(layer, "tp_size", 1) != 4:
        logger.warning_once(
            "SM70 DFlash2 QPN8 rerank needs TP4 (this box is TP=%s); "
            "using SM70 f16 GEMM + torch.topk.",
            getattr(layer, "tp_size", 1),
        )
        return False
    weight = layer.weight
    rows, hidden = weight.shape
    qweight = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    channel_scales = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
    chunk_rows = 4096
    for begin in range(0, rows, chunk_rows):
        end = min(begin + chunk_rows, rows)
        weight_f32 = weight[begin:end].float()
        scales = weight_f32.abs().amax(dim=1, keepdim=True).div_(448.0)
        scales.clamp_(min=torch.finfo(torch.float32).tiny)
        channel_scales[begin:end].copy_(scales)
        qweight[begin:end].copy_(
            weight_f32.div_(scales).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
    codes, packed_scales = ops.fp8_qpn8_prepare_sm70(qweight, channel_scales)
    del qweight, channel_scales, weight_f32, scales
    device = weight.device
    max_rows = _SM70_DFLASH2_QPN8_MAX_ROWS
    candidates = _SM70_DFLASH2_QPN8_CANDIDATES
    layer.register_buffer("_sm70_dflash2_qpn8_codes", codes, persistent=False)
    layer.register_buffer("_sm70_dflash2_qpn8_scales", packed_scales, persistent=False)
    layer.register_buffer(
        "_sm70_dflash2_qpn8_logits",
        torch.empty((max_rows, rows), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_qpn8_values",
        torch.empty((max_rows, candidates), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_qpn8_ids",
        torch.empty((max_rows, candidates), dtype=torch.int64, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_logits",
        torch.empty((max_rows, candidates), dtype=torch.float16, device=device),
        persistent=False,
    )
    selected_rows = max_rows * candidates
    layer.register_buffer(
        "_sm70_dflash2_rerank_selected_packed",
        torch.empty((selected_rows, hidden), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_expanded",
        torch.empty((max_rows, selected_rows), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_partials",
        torch.empty((max_rows, selected_rows), dtype=torch.float32, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_barriers",
        torch.zeros(64, dtype=torch.int32, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_dense_logits",
        torch.empty((max_rows, rows), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_values_16",
        torch.empty((max_rows, 16), dtype=torch.float16, device=device),
        persistent=False,
    )
    layer.register_buffer(
        "_sm70_dflash2_rerank_ids_16",
        torch.empty((max_rows, 16), dtype=torch.int64, device=device),
        persistent=False,
    )
    layer._sm70_dflash2_qpn8_rerank_prepared = True
    logger.info_once("SM70 DFlash2 QPN8 top-64 + FP16 rerank prepared.")
    return True


def maybe_get_sm70_dflash2_top20(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    selector_k: int,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """From: _maybe_sm70_dflash2_qpn8_rerank. None on TP=2."""
    if not getattr(layer, "_sm70_dflash2_qpn8_rerank_prepared", False):
        return None
    if selector_k not in (16, 20) or bias is not None:
        return None
    if hidden_states.dtype != torch.float16 or not hidden_states.is_cuda:
        return None
    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    num_rows = x_2d.size(0)
    if not 1 <= num_rows <= _SM70_DFLASH2_QPN8_MAX_ROWS:
        return None
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    ops = _ops()
    qpn8_logits = layer._sm70_dflash2_qpn8_logits[:num_rows]
    qpn8_values = layer._sm70_dflash2_qpn8_values[:num_rows]
    qpn8_ids = layer._sm70_dflash2_qpn8_ids[:num_rows]
    ops.fp8_qpn8_gemm_sm70_out(
        qpn8_logits,
        x_2d,
        layer._sm70_dflash2_qpn8_codes,
        layer._sm70_dflash2_qpn8_scales,
        _SM70_DFLASH2_QPN8_SPLIT_K,
        _SM70_DFLASH2_QPN8_ACCUMULATOR_CHAINS,
        False,
        False,
    )
    torch.topk(
        qpn8_logits,
        _SM70_DFLASH2_QPN8_CANDIDATES,
        dim=-1,
        sorted=False,
        out=(qpn8_values, qpn8_ids),
    )
    ops.sm70_f16_indexed_rerank_packed_out(
        layer._sm70_dflash2_rerank_logits[:num_rows],
        x_2d,
        layer._sm70_f16_tm_weight,
        qpn8_ids,
        layer._sm70_dflash2_rerank_selected_packed,
        layer._sm70_dflash2_rerank_expanded,
        layer._sm70_dflash2_rerank_partials,
        layer._sm70_dflash2_rerank_barriers,
        _SM70_DFLASH2_RERANK_CTA_N,
        _SM70_DFLASH2_RERANK_SPLIT_K,
    )
    rerank_logits = layer._sm70_dflash2_rerank_logits[:num_rows]
    values = layer._sm70_dflash2_rerank_values_16[:num_rows]
    ids = layer._sm70_dflash2_rerank_ids_16[:num_rows]
    sparse = layer._sm70_dflash2_rerank_dense_logits[:num_rows]
    sparse.fill_(-float("inf"))
    sparse.scatter_(1, qpn8_ids, rerank_logits)
    torch.topk(sparse, selector_k, dim=-1, sorted=True, out=(values, ids))
    ids = ids + layer.shard_indices.org_vocab_start_index
    logger.info_once("SM70 DFlash2 QPN8+rerank path enabled.")
    out_shape = (*hidden_states.shape[:-1], selector_k)
    return values.reshape(out_shape), ids.reshape(out_shape)


def _sm70_lm_head_logits(
    lm_head: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    fp8 = getattr(lm_head, "_sm70_fp8_lm_head", None)
    if fp8 is not None:
        tw, ts, k_ld, q_ld, n = fp8
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        padded = -(-n // 128) * 128
        out = torch.empty(
            (x_2d.size(0), padded), dtype=x_2d.dtype, device=x_2d.device
        )
        _ops().fp8_gemm_sm70_out(out, x_2d, tw, ts, 128, k_ld, q_ld, False)
        return out[:, :n].reshape(*hidden_states.shape[:-1], n)
    if getattr(lm_head, "_sm70_f16_prepared", False) and hasattr(
        _ops(), "sm70_f16_gemm_out"
    ):
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out = torch.empty(
            (x_2d.size(0), lm_head._sm70_f16_tm_weight.shape[0]),
            dtype=x_2d.dtype,
            device=x_2d.device,
        )
        _ops().sm70_f16_gemm_out(
            out, x_2d, lm_head._sm70_f16_tm_weight, lm_head._sm70_f16_k_ld, False
        )
        return out.reshape(*hidden_states.shape[:-1], out.shape[-1])
    return lm_head.quant_method.apply(lm_head, hidden_states, bias=None)


def compute_dflash2_candidates(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k: int,
    output_multiplier: float = 1.0,
    soft_cap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """From: 1Cat qwen3_dflash2.DFlash2Qwen3ForCausalLM.compute_candidates."""
    if not isinstance(
        lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    ):
        raise ValueError(
            "DFlash2 requires an unquantized LM head for candidate TopK; "
            f"got {type(lm_head.quant_method).__name__}."
        )
    maybe_prepare_sm70_lm_head(lm_head)
    local = maybe_get_sm70_dflash2_top20(lm_head, hidden_states, top_k)
    if local is None:
        logits = _sm70_lm_head_logits(lm_head, hidden_states)
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = float("-inf")
        values, ids = torch.topk(logits, top_k, dim=-1)
        ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index
    else:
        values, ids = local
    if get_tensor_model_parallel_world_size() > 1:
        values = tensor_model_parallel_all_gather(values, dim=-1)
        ids = tensor_model_parallel_all_gather(ids, dim=-1)
        if values.shape[-1] > top_k:
            values, selected = torch.topk(values, top_k, dim=-1)
            ids = ids.gather(-1, selected)
    values = values.float() * float(output_multiplier)
    if soft_cap is not None:
        values = torch.tanh(values / soft_cap) * soft_cap
    logger.info_once(
        "DFlash2 candidates: quant=%s weight=%s tp=%s prepared=%s qpn8=%s",
        type(lm_head.quant_method).__name__,
        tuple(lm_head.weight.shape),
        getattr(lm_head, "tp_size", 1),
        bool(getattr(lm_head, "_sm70_f16_prepared", False)),
        bool(getattr(lm_head, "_sm70_dflash2_qpn8_rerank_prepared", False)),
    )
    return ids, values


# tetnic L2b: the target's LM head in block FP8 too, sharing the FP8 copy
# with the draft's candidate path (the draft's lm_head is the target's
# module), and the FP16 original is freed: per GPU at TP=2 one 616 MiB copy
# instead of 2 x 1,212 MiB, and verify logits 0.81 vs 2.0 ms at M=8. The
# logits change slightly (2.6% relative on random weights); the maintainer
# chose FP8 for this deployment (DECISIONS B6). VLLM_SM70_LM_HEAD_FP8=1.
_TARGET_FP8: bool | None = None


def target_lm_head_fp8() -> bool:
    global _TARGET_FP8
    if _TARGET_FP8 is None:
        value = os.environ.get("VLLM_SM70_LM_HEAD_FP8", "0").strip()
        if value not in ("0", "1"):
            raise ValueError(f"VLLM_SM70_LM_HEAD_FP8={value!r}: expected 0 or 1")
        _TARGET_FP8 = value == "1"
    return _TARGET_FP8


def sm70_fp8_lm_head_logits(
    lm_head: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor | None:
    """Target logits through the shared FP8 head, or None to use the normal
    FP16 path (knob off, not a V100, not a plain FP16 ParallelLMHead)."""
    if not target_lm_head_fp8():
        return None
    if getattr(lm_head, "_sm70_fp8_lm_head", None) is None:
        weight = getattr(lm_head, "weight", None)
        if (
            lm_head.__class__.__name__ != "ParallelLMHead"
            or not isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            or weight is None
            or weight.dtype != torch.float16
            or not weight.is_cuda
            or weight.ndim != 2
            or torch.cuda.get_device_capability(weight.device) != (7, 0)
        ):
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SM70 FP8 LM head must be prepared before CUDA graph capture"
            )
        if not _prepare_fp8_lm_head(lm_head, weight):
            return None
    if not getattr(lm_head, "_sm70_fp16_freed", False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SM70 FP8 LM head: cannot free FP16 head during capture")
        # Keep the parameter object (shard metadata, repr) but drop its bytes.
        lm_head.weight.data = torch.empty(
            0, dtype=lm_head.weight.dtype, device=lm_head.weight.device
        )
        lm_head._sm70_fp16_freed = True
        torch.cuda.empty_cache()
        logger.info_once(
            "SM70 LM head: target and draft share one block-FP8 copy; FP16 head freed"
        )
    return _sm70_lm_head_logits(lm_head, hidden_states)
