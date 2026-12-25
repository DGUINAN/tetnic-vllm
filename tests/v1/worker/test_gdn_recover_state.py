# SPDX-License-Identifier: Apache-2.0
"""--gdn-recover-state commit bookkeeping (CPU)."""

import torch

from vllm.model_executor.layers.mamba.gdn.recover_state import (
    RecoverWindow,
    commit_write_table,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

BS = 16
WIDTH = 8  # 1 + 7 drafts
PREV_BLOCK = 77


def _meta(running: list[int], align: bool = True) -> GDNAttentionMetadata:
    n = len(running)
    return GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=n,
        num_spec_decode_tokens=n * WIDTH,
        num_actual_tokens=n * WIDTH,
        spec_query_start_loc=torch.arange(0, n * WIDTH + 1, WIDTH, dtype=torch.int32),
        recover_prev_state_indices=(
            torch.full((n,), PREV_BLOCK, dtype=torch.int32) if align else None
        ),
        recover_running_tokens=torch.tensor(running, dtype=torch.int32),
        recover_batch_rows=torch.arange(n, dtype=torch.int32),
        recover_block_size=BS,
    )


def _table(running, accepted, align=True):
    acc = torch.tensor(accepted, dtype=torch.int32)
    return commit_write_table(_meta(running, align), acc, WIDTH).tolist()


def test_boundary_before_running_block_goes_to_previous_block():
    # State covers 31 tokens before the step; token 1 of the window reaches
    # the 32 boundary, whose block is the one before the running block.
    assert _table([31], [2]) == [[0, PREV_BLOCK, 0, 0, 0, 0, 0, 0]]
    assert _table([31], [8]) == [[0, PREV_BLOCK, 0, 0, 0, 0, 0, 0]]


def test_no_boundary_no_write():
    assert _table([31], [1]) == [[0] * WIDTH]
    assert _table([33], [8]) == [[0] * WIDTH]


def test_boundary_at_last_token_in_running_block_is_the_final_write():
    # 41 + 8 - 1 = 48 ends exactly on a boundary inside the running block
    # (src == dest): the final-state write already puts it there.
    assert _table([41], [8]) == [[0] * WIDTH]


def test_mixed_requests_and_no_align_mode():
    assert _table([31, 41, 20], [2, 8, 3]) == [
        [0, PREV_BLOCK, 0, 0, 0, 0, 0, 0],
        [0] * WIDTH,
        [0] * WIDTH,
    ]
    assert _table([31], [2], align=False) == [[0] * WIDTH]


def test_window_stash_keeps_rows_in_order():
    w = RecoverWindow.allocate(
        rows=16, k_heads=2, v_heads=6, head_k_dim=4, head_v_dim=4, dtype=torch.float16
    )
    k = torch.randn(1, 8, 2, 4, dtype=torch.float16)
    v = torch.randn(1, 8, 6, 4, dtype=torch.float16)
    a = torch.randn(8, 6, dtype=torch.float16)
    b = torch.randn(8, 6, dtype=torch.float16)
    w.stash(k, v, a, b)
    assert torch.equal(w.k[:, :8], k) and torch.equal(w.v[:, :8], v)
    assert torch.equal(w.a[:8], a) and torch.equal(w.b[:8], b)
