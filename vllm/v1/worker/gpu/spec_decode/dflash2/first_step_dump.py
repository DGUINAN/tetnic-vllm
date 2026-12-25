# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot DFlash first-step camera. Not a kernel.

Logs draft token ids vs the target greedy token, and whether context-KV
slots were written. Skip CUDA-graph capture (Cycle 9 D2H death).
Default off (B25). Opt in: VLLM_DFLASH_FIRST_STEP_DUMP=1.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_PROPOSE_DUMPED = False
_VERIFY_DUMPED = False
PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0


def _enabled() -> bool:
    return os.environ.get("VLLM_DFLASH_FIRST_STEP_DUMP", "0") == "1"


def _capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _i32_list(t: torch.Tensor, n: int) -> list[int]:
    n = min(n, int(t.numel()))
    if n <= 0:
        return []
    return [int(x) for x in t.reshape(-1)[:n].detach().cpu().tolist()]


def dump_dflash_propose(
    *,
    dummy_run: bool,
    num_reqs: int,
    num_target_tokens: int,
    draft_tokens: torch.Tensor,
    last_sampled: torch.Tensor,
    context_slots: torch.Tensor | list[torch.Tensor | None] | None,
    hidden_states: torch.Tensor,
    mask_token_id: int,
    sample_indices: torch.Tensor | None = None,
    sample_idx_mapping: torch.Tensor | None = None,
    query_input_ids: torch.Tensor | None = None,
    candidate_head: torch.Tensor | None = None,
) -> None:
    """After context-KV write + draft forward. First real request only.

    CUDA-graph warmup is n_req=2 / n_ctx=18 (Cycle 13). Pong is n_req=1 /
    n_ctx~59. Do not set the once-flag on warmup.
    """
    global _PROPOSE_DUMPED
    if not _enabled() or dummy_run or _PROPOSE_DUMPED or _capturing():
        return
    if num_reqs != 1 or num_target_tokens < 40:
        return
    _PROPOSE_DUMPED = True
    slots = context_slots
    if isinstance(slots, list):
        slots = next((s for s in slots if s is not None), None)
    slot_head: list[int] = []
    n_live = n_pad = n_null = -1
    if slots is not None and slots.numel() > 0:
        slot_head = _i32_list(slots, 16)
        s = slots.reshape(-1)
        n_pad = int((s == PAD_SLOT_ID).sum().item())
        n_null = int((s == NULL_BLOCK_ID).sum().item())
        n_live = int(s.numel()) - n_pad - n_null
    hid_max = float(hidden_states[:num_target_tokens].float().abs().max().item())
    drafts = _i32_list(draft_tokens[:num_reqs], 16)
    last = _i32_list(last_sampled[:num_reqs], 4)
    n_mask = sum(1 for t in drafts if t == mask_token_id)
    n_spec = max(int(draft_tokens.shape[-1]) if draft_tokens.ndim else 7, 7)
    sample_idx = _i32_list(sample_indices, n_spec) if sample_indices is not None else []
    sample_map = (
        _i32_list(sample_idx_mapping, n_spec) if sample_idx_mapping is not None else []
    )
    query_ids = _i32_list(query_input_ids, 8) if query_input_ids is not None else []
    cands = _i32_list(candidate_head, 8) if candidate_head is not None else []
    logger.info(
        "DFlash first-propose dump: n_req=%d n_ctx=%d last_sampled=%s "
        "draft_tokens=%s n_mask_id=%d mask_id=%d sample_indices=%s "
        "sample_idx_mapping=%s query_input_ids=%s candidate_head=%s "
        "context_slots_head=%s n_live_slots=%d n_pad=%d n_null=%d "
        "hidden_absmax=%.4g",
        num_reqs,
        num_target_tokens,
        last,
        drafts,
        n_mask,
        mask_token_id,
        sample_idx,
        sample_map,
        query_ids,
        cands,
        slot_head,
        n_live,
        n_pad,
        n_null,
        hid_max,
    )


def dump_dflash_verify(
    *,
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor | None,
) -> None:
    """After rejection. First real one-request verify only."""
    global _VERIFY_DUMPED
    if not _enabled() or _VERIFY_DUMPED or _capturing():
        return
    if draft_sampled.numel() == 0 or logits.numel() == 0:
        return
    n_req = int(sampled.shape[0]) if sampled.ndim >= 1 else 1
    if n_req != 1 or int(logits.shape[0]) < 2:
        return
    _VERIFY_DUMPED = True
    n_draft = min(8, int(draft_sampled.numel()))
    drafts = _i32_list(draft_sampled, n_draft)
    n_s = int(num_sampled[0].item()) if num_sampled.numel() else 0
    sampled0 = _i32_list(sampled[0] if sampled.ndim > 1 else sampled, 8)
    greedy0 = int(logits[0].argmax().item())
    greedy1 = int(logits[1].argmax().item()) if int(logits.shape[0]) > 1 else -1
    n_rej = (
        int(num_rejected[0].item())
        if num_rejected is not None and num_rejected.numel()
        else -1
    )
    # Row 0 is the bonus/last-sampled position; first draft is row 1.
    match_bonus = bool(drafts and drafts[0] == greedy0)
    match_d0 = bool(len(drafts) > 1 and drafts[1] == greedy1)
    logger.info(
        "DFlash first-verify dump: draft_sampled=%s sampled_row0=%s "
        "n_sampled=%d n_rejected=%d target_argmax0=%d target_argmax1=%d "
        "match_bonus=%s match_d0=%s",
        drafts,
        sampled0,
        n_s,
        n_rej,
        greedy0,
        greedy1,
        match_bonus,
        match_d0,
    )
