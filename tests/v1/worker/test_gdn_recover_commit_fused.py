# SPDX-License-Identifier: Apache-2.0
"""Fused multi-layer recover-state commit == the per-layer commit (bitwise
under the Triton interpreter, a few ulps on GPU).

The per-layer path (``fused_sigmoid_gating_delta_rule_update`` with the
recover options, one call per layer) is the oracle. Runs on CUDA, or on CPU
under ``TRITON_INTERPRET=1``.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn.recover_commit_fused import (
    commit_group_fused,
)
from vllm.model_executor.layers.mamba.gdn.recover_state import RecoverWindow
from vllm.third_party.flash_linear_attention.ops import (
    fused_sigmoid_gating_delta_rule_update,
)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
else:
    pytest.skip("needs CUDA or TRITON_INTERPRET=1", allow_module_level=True)


def _layers(n_layers, blocks, rows, H, HV, K, V, dtype, state_dtype, gen):
    layers = []
    for _ in range(n_layers):
        w = RecoverWindow.allocate(rows, H, HV, K, V, dtype)
        for t in (w.k, w.v, w.a, w.b):
            t.copy_(torch.randn(t.shape, generator=gen) * 0.5)
        layer = SimpleNamespace(
            A_log=(torch.randn(HV, generator=gen) * 0.1).to(DEVICE),
            dt_bias=(torch.randn(HV, generator=gen) * 0.1).to(DEVICE),
            _recover_window=RecoverWindow(
                k=w.k.to(DEVICE), v=w.v.to(DEVICE), a=w.a.to(DEVICE), b=w.b.to(DEVICE)
            ),
            kv_cache=[
                None,
                (torch.randn(blocks, HV, V, K, generator=gen) * 0.1)
                .to(state_dtype)
                .to(DEVICE),
            ],
        )
        layers.append(layer)
    return tuple(layers)


def _per_layer(layers, acc, table, h0, cu):
    for layer in layers:
        w = layer._recover_window
        fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            a=w.a,
            b=w.b,
            dt_bias=layer.dt_bias,
            q=w.k,
            k=w.k,
            v=w.v,
            initial_state=layer.kv_cache[1],
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=table,
            h0_state_indices=h0,
            seq_lens=acc,
            final_state_to_h0=True,
            use_qk_l2norm_in_kernel=True,
        )


def _assert_same_states(layers, ref):
    """Bitwise under the interpreter; on GPU the separately compiled kernel
    may round differently in the last bits (measured max abs 2e-6)."""
    for i, layer in enumerate(layers):
        if DEVICE == "cpu":
            assert torch.equal(layer.kv_cache[1], ref[i]), f"layer {i} differs"
        else:
            torch.testing.assert_close(
                ref[i].float(), layer.kv_cache[1].float(), rtol=1e-3, atol=1e-5
            )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fused_commit_matches_per_layer(state_dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    n_layers, n_req, width = 4, 5, 8
    H, HV, K, V, blocks = 2, 4, 32, 32, 24
    rows = n_req * width
    layers = _layers(
        n_layers, blocks, rows, H, HV, K, V, torch.float16, state_dtype, gen
    )
    # Every request has `width` spec rows; accepted prefixes vary, incl. 0.
    cu = torch.arange(0, rows + 1, width, dtype=torch.int32, device=DEVICE)
    acc = torch.tensor([1, 8, 3, 0, 5], dtype=torch.int32, device=DEVICE)
    # Running blocks (one with the null block 0: skipped).
    h0 = torch.tensor([3, 7, 0, 11, 15], dtype=torch.int32, device=DEVICE)
    # Some tokens also write a boundary state into another block.
    table = torch.zeros(n_req, width, dtype=torch.int32, device=DEVICE)
    table[0, 0] = 4
    table[1, 5] = 8
    table[4, 2] = 16

    ref = [layer.kv_cache[1].clone() for layer in layers]
    fused_layers = tuple(
        SimpleNamespace(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            _recover_window=layer._recover_window,
            kv_cache=[None, s],
        )
        for layer, s in zip(layers, ref)
    )
    _per_layer(layers, acc, table, h0, cu)
    meta = SimpleNamespace(num_spec_decodes=n_req)
    commit_group_fused(meta, fused_layers, acc, table, h0, cu)
    _assert_same_states(layers, ref)
    # The commit changed something (running blocks and table targets).
    assert not torch.equal(layers[0].kv_cache[1][3], ref[0][2])


@pytest.mark.parametrize("seed", [0, 1])
def test_commit_group_fused_switch(monkeypatch, seed):
    """``commit_group`` gives the same states with the fused switch on and
    off, with the write table built from align metadata."""
    from vllm.model_executor.layers.mamba.gdn import recover_state

    gen = torch.Generator().manual_seed(seed)
    n_layers, n_req, width = 3, 4, 8
    H, HV, K, V, blocks, bs = 2, 4, 32, 32, 32, 16
    rows = n_req * width
    layers = _layers(
        n_layers, blocks, rows, H, HV, K, V, torch.float16, torch.float32, gen
    )
    for layer in layers:
        layer.num_spec = width - 1

    def dev(x):
        return torch.tensor(x, dtype=torch.int32, device=DEVICE)

    meta = SimpleNamespace(
        num_spec_decodes=n_req,
        spec_state_indices_tensor=dev([[3], [7], [11], [15]]),
        spec_query_start_loc=torch.arange(
            0, rows + 1, width, dtype=torch.int32, device=DEVICE
        ),
        recover_batch_rows=torch.arange(n_req, device=DEVICE),
        # Align: running tokens just before a block boundary for two rows.
        recover_prev_state_indices=dev([2, 6, 10, 14]),
        recover_running_tokens=dev([14, 30, 3, 47]),
        recover_block_size=bs,
    )
    num_accepted = dev([4, 8, 1, 2])

    ref = [layer.kv_cache[1].clone() for layer in layers]
    fused_layers = tuple(
        SimpleNamespace(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            _recover_window=layer._recover_window,
            kv_cache=[None, s],
            num_spec=layer.num_spec,
        )
        for layer, s in zip(layers, ref)
    )
    monkeypatch.setattr(recover_state, "_FUSED_COMMIT", False)
    recover_state.commit_group(meta, layers, num_accepted)
    monkeypatch.setattr(recover_state, "_FUSED_COMMIT", True)
    recover_state.commit_group(meta, fused_layers, num_accepted)
    _assert_same_states(layers, ref)
    # A boundary state landed in a previous block for at least one request.
    table = recover_state.commit_write_table(meta, num_accepted, width)
    assert int((table > 0).sum()) > 0
