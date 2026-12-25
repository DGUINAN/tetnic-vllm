# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T20: prompt logprobs run in slices sized like the decode sampler's rows."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.sample.prompt_logprob import (
    compute_prompt_logprobs_with_chunking,
    prompt_logprobs_slice_rows,
)

DEVICE = current_platform.device_type


def _run(chunk_size: int, num_logprobs: int, seen: list[int]):
    g = torch.Generator().manual_seed(0)
    vocab, n = 97, 203
    # Row i of the "hidden states" carries its own index, so logits_fn returns
    # the same logits for a row whatever slice it lands in (a real matmul may
    # round differently per row count).
    # compute_token_logprobs is a Triton kernel: the tensors live on the GPU.
    table = torch.randn(n, vocab, generator=g).to(DEVICE)
    hidden_states = torch.arange(n, dtype=torch.float32, device=DEVICE).unsqueeze(1)
    token_ids = torch.randint(0, vocab, (n,), generator=g, dtype=torch.int32).to(
        DEVICE
    )

    def logits_fn(h: torch.Tensor) -> torch.Tensor:
        seen.append(h.shape[0])
        return table[h[:, 0].long()]

    return compute_prompt_logprobs_with_chunking(
        token_ids, hidden_states, logits_fn, num_logprobs, chunk_size=chunk_size
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton sampler kernels need a GPU"
)
@pytest.mark.parametrize("num_logprobs", [0, 5, -1])
@pytest.mark.parametrize("chunk_size", [1, 7, 64])
def test_slices_match_one_pass_and_stay_bounded(chunk_size, num_logprobs):
    seen: list[int] = []
    ref = _run(10_000, num_logprobs, [])
    out = _run(chunk_size, num_logprobs, seen)
    assert max(seen) <= chunk_size
    assert sum(seen) == 203
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_slice_rows_default_and_override(monkeypatch):
    monkeypatch.delenv("VLLM_PROMPT_LOGPROBS_SLICE_ROWS", raising=False)
    assert prompt_logprobs_slice_rows(8 * 8) == 64
    assert prompt_logprobs_slice_rows(0) == 1
    monkeypatch.setenv("VLLM_PROMPT_LOGPROBS_SLICE_ROWS", "256")
    assert prompt_logprobs_slice_rows(64) == 256
