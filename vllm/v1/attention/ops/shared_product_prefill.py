# SPDX-License-Identifier: Apache-2.0
"""Chunked-prefill attention as plain matrix products over gathered K/V (tetnic).

For GQA groups the SM70 FlashAttention kernels have no tensor-core shape for (head size
128, group 16): every query head reads K/V again. Here all heads and tokens of a block
share one half-precision GEMM, which runs on the tensor cores.
"""

from __future__ import annotations

import torch

# Scores held at once (fp16 scores + fp16 probabilities: 4 bytes each).
MAX_SCORES = 200_000_000


def shared_product_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    pages: torch.Tensor,
    seq_len: int,
    scale: float,
    out: torch.Tensor,
    left: int = -1,
) -> None:
    """Causal attention of one sequence's newest tokens, written to ``out``.

    query/out [T, Hq, D]; key/value_cache [blocks, page, Hkv, D]; ``pages`` is the
    sequence's block-table row. A token sees itself and ``left`` tokens before it
    (-1: all).
    """
    num_tokens, heads, dim = query.shape
    page, kv_heads = key_cache.shape[1:3]
    group = heads // kv_heads
    past = seq_len - num_tokens
    first = 0 if left < 0 else max(0, past - left) // page * page
    index = pages[first // page : -(-seq_len // page)].long()
    keys, values = (
        cache.index_select(0, index).flatten(0, 1)[: seq_len - first].transpose(0, 1)
        for cache in (key_cache, value_cache)
    )
    keys = keys.transpose(1, 2).contiguous()  # [Hkv, D, n]
    values = values.contiguous()  # [Hkv, n, D]

    reach = seq_len if left < 0 else min(seq_len, left + 256)
    step = max(16, min(256, MAX_SCORES // (heads * reach)) // 16 * 16)
    hidden = torch.ones(step, step, dtype=torch.bool, device=query.device).triu_(1)
    for start in range(0, num_tokens, step):
        n = min(step, num_tokens - start)
        oldest = past + start - left if left >= 0 else 0
        lo, hi = max(0, oldest) - first, past + start + n - first
        block = (query[start : start + n] * scale).view(n, kv_heads, group, dim)
        scores = torch.bmm(
            block.transpose(0, 1).reshape(kv_heads, n * group, dim), keys[:, :, lo:hi]
        )
        by_token = scores.view(kv_heads, n, group, hi - lo)
        by_token[..., hi - lo - n :].masked_fill_(
            hidden[None, :n, None, :n], float("-inf")
        )
        if left >= 0 and oldest + n > 1:
            # Token i of the block no longer sees the keys before ``oldest + i``.
            position = torch.arange(lo + first, lo + first + n, device=query.device)
            oldest_seen = torch.arange(oldest, oldest + n, device=query.device)
            by_token[..., :n].masked_fill_(
                (position[None] < oldest_seen[:, None])[None, :, None], float("-inf")
            )
        result = torch.bmm(scores.softmax(-1), values[:, lo:hi])
        out[start : start + n] = (
            result.view(kv_heads, n, group, dim).transpose(0, 1).flatten(1, 2)
        )
