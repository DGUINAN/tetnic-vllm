# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.utils.torch_utils import set_random_seed

DEVICE = current_platform.device_type


@pytest.mark.parametrize("tp_size", [1])
@pytest.mark.parametrize("num_reqs", [1, 2, 4])
@pytest.mark.parametrize("num_k_heads", [16])
@pytest.mark.parametrize("num_v_heads", [32])
@pytest.mark.parametrize(
    "head_k_dim,head_v_dim,beta_scale", [(128, 128, 1.0), (96, 192, 2.0)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_sigmoid_gating_delta_rule_update_non_spec(
    tp_size: int,
    num_reqs: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    beta_scale: float,
    dtype: torch.dtype,
) -> None:
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    mixed_qkv_dim = (key_dim * 2 + value_dim) // tp_size
    seq_len = 1  # seq_len is 1 for decode
    num_tokens = num_reqs * seq_len
    total_entries = num_tokens * 2

    mixed_qkv = torch.rand(num_tokens, mixed_qkv_dim, dtype=dtype)
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim // tp_size,
            key_dim // tp_size,
            value_dim // tp_size,
        ],
        dim=-1,
    )
    query = query.view(1, num_tokens, num_k_heads, head_k_dim)
    key = key.view(1, num_tokens, num_k_heads, head_k_dim)
    value = value.view(1, num_tokens, num_v_heads, head_v_dim)

    A_log = torch.rand(num_v_heads // tp_size, dtype=dtype)
    dt_bias = torch.rand(num_v_heads // tp_size, dtype=dtype)
    a = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    b = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    # Entry 0 is reserved as NULL_BLOCK_ID (CUDA graph padding), so valid
    # state indices start at 1.
    ssm_state = torch.rand(
        total_entries + 1, num_v_heads, head_v_dim, head_k_dim, dtype=dtype
    )
    state_indices = (torch.randperm(total_entries, dtype=torch.int32) + 1)[:num_tokens]
    cu_seqlens = torch.arange(0, num_tokens + 1, dtype=torch.int32)

    beta = b.float().sigmoid() * beta_scale
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    core_attn_out_ref, last_recurrent_state_ref = fused_recurrent_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=ssm_state.clone(),
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out, last_recurrent_state = fused_sigmoid_gating_delta_rule_update(
        beta_scale=beta_scale,
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=query,
        k=key,
        v=value,
        initial_state=ssm_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(core_attn_out, core_attn_out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        last_recurrent_state, last_recurrent_state_ref, atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize("tp_size", [1])
@pytest.mark.parametrize("num_reqs", [1, 2, 4])
@pytest.mark.parametrize("num_k_heads", [16])
@pytest.mark.parametrize("num_v_heads", [32])
@pytest.mark.parametrize(
    "head_k_dim,head_v_dim,beta_scale", [(128, 128, 1.0), (96, 192, 2.0)]
)
@pytest.mark.parametrize("num_speculative_tokens", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_sigmoid_gating_delta_rule_update_spec(
    tp_size: int,
    num_reqs: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    beta_scale: float,
    num_speculative_tokens: int,
    dtype: torch.dtype,
) -> None:
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    mixed_qkv_dim = (key_dim * 2 + value_dim) // tp_size
    num_tokens = num_reqs * (num_speculative_tokens + 1)
    total_entries = num_tokens * 2

    mixed_qkv = torch.rand(num_tokens, mixed_qkv_dim, dtype=dtype)
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim // tp_size,
            key_dim // tp_size,
            value_dim // tp_size,
        ],
        dim=-1,
    )
    query = query.view(1, num_tokens, num_k_heads, head_k_dim)
    key = key.view(1, num_tokens, num_k_heads, head_k_dim)
    value = value.view(1, num_tokens, num_v_heads, head_v_dim)

    A_log = torch.rand(num_v_heads // tp_size, dtype=dtype)
    dt_bias = torch.rand(num_v_heads // tp_size, dtype=dtype)
    a = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    b = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    # Entry 0 is reserved as NULL_BLOCK_ID (CUDA graph padding), so valid
    # state indices start at 1.
    ssm_state = torch.rand(
        total_entries + 1, num_v_heads, head_v_dim, head_k_dim, dtype=dtype
    )
    state_indices = (torch.randperm(total_entries, dtype=torch.int32) + 1)[
        :num_tokens
    ].view(num_reqs, num_speculative_tokens + 1)
    num_accepted_tokens = torch.randint(
        1, num_speculative_tokens + 1, (num_reqs,), dtype=torch.int32
    )
    cu_seqlens = torch.arange(
        0, num_tokens + 1, num_speculative_tokens + 1, dtype=torch.int32
    )

    beta = b.float().sigmoid() * beta_scale
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    core_attn_out_ref, last_recurrent_state_ref = fused_recurrent_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=ssm_state.clone(),
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out, last_recurrent_state = fused_sigmoid_gating_delta_rule_update(
        beta_scale=beta_scale,
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=query,
        k=key,
        v=value,
        initial_state=ssm_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(core_attn_out, core_attn_out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        last_recurrent_state, last_recurrent_state_ref, atol=1e-2, rtol=1e-2
    )


# fp32 state; measured on V100: <= 2.4e-7 abs, ~1e-7 rel.
_STATE_TOL = dict(rtol=1e-5, atol=1e-6)


def _recover_state_inputs(num_reqs, window, dtype):
    num_k_heads, num_v_heads, head_dim = 2, 6, 32
    num_tokens = num_reqs * window
    q = torch.randn(1, num_tokens, num_k_heads, head_dim, dtype=dtype)
    k = torch.randn(1, num_tokens, num_k_heads, head_dim, dtype=dtype)
    v = torch.randn(1, num_tokens, num_v_heads, head_dim, dtype=dtype)
    a = torch.randn(num_tokens, num_v_heads, dtype=dtype)
    b = torch.randn(num_tokens, num_v_heads, dtype=dtype)
    A_log = torch.randn(num_v_heads, dtype=dtype)
    dt_bias = torch.randn(num_v_heads, dtype=dtype)
    # Block 0 is NULL_BLOCK_ID; each request owns `window` slot blocks plus one
    # checkpoint block.
    num_blocks = 1 + num_reqs * (window + 1)
    state = torch.randn(num_blocks, num_v_heads, head_dim, head_dim)
    slots = torch.arange(1, 1 + num_reqs * window, dtype=torch.int32).view(
        num_reqs, window
    )
    ckpt = torch.arange(1 + num_reqs * window, num_blocks, dtype=torch.int32)
    cu_seqlens = torch.arange(0, num_tokens + 1, window, dtype=torch.int32)
    return q, k, v, a, b, A_log, dt_bias, state, slots, ckpt, cu_seqlens


@pytest.mark.parametrize("num_reqs", [1, 3])
@pytest.mark.parametrize("num_speculative_tokens", [1, 7])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_recover_state_matches_per_draft_slots(num_reqs, num_speculative_tokens, dtype):
    """--gdn-recover-state verifies without writing states, then replays the
    accepted prefix. Verify outputs match the baseline exactly; the committed
    and checkpoint states match its per-draft slots to fp32 rounding (the
    replay is a separate compile, so FMA contraction may differ by an ulp)."""
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    window = 1 + num_speculative_tokens
    q, k, v, a, b, A_log, dt_bias, state, slots, ckpt, cu_seqlens = (
        _recover_state_inputs(num_reqs, window, dtype)
    )
    running = slots[:, 0].contiguous()
    common = dict(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, k=k, v=v,
        cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True,
    )  # fmt: skip

    # Baseline: every token's state lands in its slot; read from column 0.
    base_state = state.clone()
    base_out, _ = fused_sigmoid_gating_delta_rule_update(
        q=q,
        initial_state=base_state,
        ssm_state_indices=slots,
        num_accepted_tokens=torch.ones(num_reqs, dtype=torch.int32),
        **common,
    )

    # Verify: same outputs, no state written.
    new_state = state.clone()
    out, _ = fused_sigmoid_gating_delta_rule_update(
        q=q,
        initial_state=new_state,
        h0_state_indices=running,
        store_states=False,
        **common,
    )
    assert torch.equal(out, base_out)
    assert torch.equal(new_state, state)

    # Commit: replay the accepted prefix onto the running block, and write the
    # checkpoint at a boundary token for every other request.
    num_accepted = torch.randint(1, window + 1, (num_reqs,), dtype=torch.int32)
    boundary = [int(torch.randint(0, int(n), ())) for n in num_accepted]
    writes = torch.zeros_like(slots)
    for i in range(0, num_reqs, 2):
        writes[i, boundary[i]] = ckpt[i]
    fused_sigmoid_gating_delta_rule_update(
        q=k,
        initial_state=new_state,
        ssm_state_indices=writes,
        h0_state_indices=running,
        seq_lens=num_accepted,
        final_state_to_h0=True,
        **common,
    )

    expected = state.clone()
    for i in range(num_reqs):
        expected[running[i]] = base_state[slots[i, num_accepted[i] - 1]]
        if i % 2 == 0:
            expected[ckpt[i]] = base_state[slots[i, boundary[i]]]
    torch.testing.assert_close(new_state, expected, **_STATE_TOL)


def test_recover_state_checkpoint_on_last_accepted_token():
    """A block boundary at the last accepted token needs the same state in
    both the running block and the checkpoint block."""
    torch.set_default_device(DEVICE)
    set_random_seed(1)
    window = 8
    q, k, v, a, b, A_log, dt_bias, state, slots, ckpt, cu_seqlens = (
        _recover_state_inputs(1, window, torch.float16)
    )
    common = dict(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, k=k, v=v,
        cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True,
    )  # fmt: skip
    base_state = state.clone()
    fused_sigmoid_gating_delta_rule_update(
        q=q,
        initial_state=base_state,
        ssm_state_indices=slots,
        num_accepted_tokens=torch.ones(1, dtype=torch.int32),
        **common,
    )
    new_state = state.clone()
    writes = torch.zeros_like(slots)
    writes[0, 4] = ckpt[0]
    fused_sigmoid_gating_delta_rule_update(
        q=k,
        initial_state=new_state,
        ssm_state_indices=writes,
        h0_state_indices=slots[:, 0].contiguous(),
        seq_lens=torch.tensor([5], dtype=torch.int32),
        final_state_to_h0=True,
        **common,
    )
    torch.testing.assert_close(
        new_state[slots[0, 0]], base_state[slots[0, 4]], **_STATE_TOL
    )
    torch.testing.assert_close(
        new_state[ckpt[0]], new_state[slots[0, 0]], rtol=0, atol=0
    )
