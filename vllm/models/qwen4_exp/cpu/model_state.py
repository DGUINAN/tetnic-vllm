# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state for Qwen4Exp PLE inputs.

Two variants live here because the CPU platform has two model runners:

- ``Qwen4ExpCPUModelState``: state for the standalone (no-Triton) CPU
  model runner, built on its MambaHybridModelState and its dense
  host-resident request buffers; adds the rollback-safe ``ngram_context``
  of the ngram_size-1 tokens before each request's first scheduled token.

- ``Qwen4ExpModelState``: state for the generic (GPU-worker based)
  model runner, as used by the regular CPU platform path.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.v1.worker.cpu.encoder_cache import EncoderCache as CPUEncoderCache
from vllm.v1.worker.cpu.input_batch import InputBatch as CPUIputBatch
from vllm.v1.worker.cpu.model_states.mamba_hybrid import (
    MambaHybridModelState as CPUMambaHybridModelState,
)
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState


class Qwen4ExpCPUModelState(CPUMambaHybridModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: CPUEncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            return
        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        eos = config.eos_token_id
        self.ngram_eos_token_id = int(eos[0] if isinstance(eos, (list, tuple)) else eos)
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len, 0, dtype=torch.int64
        )
        self.ple_query_start_loc = torch.zeros(self.max_num_reqs + 1, dtype=torch.int32)

    def _prepare_ngram_context(
        self, input_batch: CPUIputBatch, req_states: CPURequestState
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context
        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid = token_indices >= 0
        token_indices.clamp_min_(0)
        tokens = req_states.all_token_ids[request_indices.unsqueeze(1), token_indices]
        context[:num_reqs].copy_(
            torch.where(valid, tokens, tokens.new_full((), self.ngram_eos_token_id))
        )
        return context

    def prepare_inputs(
        self, input_batch: CPUIputBatch, req_states: CPURequestState
    ) -> dict[str, Any]:
        model_inputs = dict(super().prepare_inputs(input_batch, req_states))
        if not self.uses_ngram_embedding:
            return model_inputs
        n = input_batch.num_reqs_after_padding
        qsl = self.ple_query_start_loc
        qsl[: n + 1].copy_(input_batch.query_start_loc[: n + 1])
        qsl[n + 1 :].fill_(int(input_batch.query_start_loc[n]))
        model_inputs.update(
            query_start_loc=qsl,
            ngram_context=self._prepare_ngram_context(input_batch, req_states),
        )
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = dict(super().prepare_dummy_inputs(num_reqs, num_tokens))
        if not self.uses_ngram_embedding:
            return model_inputs
        qsl = self.ple_query_start_loc
        qsl.zero_()
        per, extra = divmod(num_tokens, num_reqs)
        lens = torch.full((num_reqs,), per, dtype=qsl.dtype)
        if extra:
            lens[-extra:] += 1
        torch.cumsum(lens, dim=0, out=qsl[1 : num_reqs + 1])
        qsl[num_reqs + 1 :].fill_(num_tokens)
        self.ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(query_start_loc=qsl, ngram_context=self.ngram_context)
        return model_inputs



class Qwen4ExpModelState(MambaHybridModelState):
    """Add rollback-safe PLE n-gram context to the model inputs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            self.ngram_eos_token_id = 0
            return

        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        self.ngram_eos_token_id = int(config.eos_token_id)
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )

    def _prepare_ngram_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        num_reqs_padded = input_batch.num_reqs_after_padding
        context = self.ngram_context[:num_reqs_padded]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        context_tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices
        ]
        context[:num_reqs].copy_(
            torch.where(
                valid_tokens,
                context_tokens,
                context_tokens.new_full((), self.ngram_eos_token_id),
            )
        )
        return context

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.uses_ngram_embedding:
            return model_inputs

        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc[: num_reqs_padded + 1]
        query_start_loc.copy_(input_batch.query_start_loc[: num_reqs_padded + 1])
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=self._prepare_ngram_context(input_batch, req_states),
        )
        return model_inputs

    def prepare_dummy_inputs(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if not self.uses_ngram_embedding:
            return model_inputs

        query_start_loc = self.ple_query_start_loc[: num_reqs + 1]
        query_start_loc[0] = 0
        if num_reqs == 0:
            if num_tokens > 0:
                raise ValueError(
                    "Dummy PLE inputs with tokens require at least one request."
                )
        else:
            tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
            query_lens = torch.full(
                (num_reqs,),
                tokens_per_req,
                dtype=query_start_loc.dtype,
                device=query_start_loc.device,
            )
            if num_extra_tokens > 0:
                query_lens[-num_extra_tokens:] += 1
            torch.cumsum(query_lens, dim=0, out=query_start_loc[1:])

        ngram_context = self.ngram_context[:num_reqs]
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs



__all__ = [
    "Qwen4ExpCPUModelState",
    "Qwen4ExpModelState",
]
