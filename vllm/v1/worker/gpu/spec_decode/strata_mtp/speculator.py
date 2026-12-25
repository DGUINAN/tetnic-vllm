# SPDX-License-Identifier: Apache-2.0
"""tetnic: drafts from Flash-Next's MTP layer on the vendored Strata kernels (vllm/models/qwen4_exp/strata).

The target model (Qwen4ExpStrataForCausalLM, VLLM_STRATA_MTP=1) owns the drafter and each request's verify window;
this speculator only hands it the step's sampling outcome (tokens sampled per row = accepted drafts + 1, the last
sampled token) and returns its drafts. Selected by VLLM_STRATA_MTP=1 with speculative method ngram_gpu (the n-gram
settings are unused)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

if TYPE_CHECKING:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState


class StrataMTPSpeculator(BaseSpeculator):
    supports_mm_inputs = False
    draft_logits = None
    draft_token_confidence_probs = None

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        spec = vllm_config.speculative_config
        assert spec is not None
        self.device = device
        self.k: int = spec.num_speculative_tokens
        self.drafts = torch.full((vllm_config.scheduler_config.max_num_seqs, self.k), -1, dtype=torch.int64,
                                 device=device)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        from vllm.models.qwen4_exp.strata.vllm_model import ACTIVE  # noqa: PLC0415

        n = input_batch.num_reqs
        if dummy_run or is_profile or not ACTIVE or ACTIVE[0].mtp is None:
            return self.drafts[:n].fill_(-1)
        ns = num_sampled[:n].tolist()
        last = last_sampled.view(-1)[input_batch.idx_mapping[:n]].tolist()
        rows = ACTIVE[0].strata_propose(ns, last, self.k)
        self.drafts[:n].copy_(torch.tensor(rows, dtype=torch.int64), non_blocking=False)
        return self.drafts[:n]
