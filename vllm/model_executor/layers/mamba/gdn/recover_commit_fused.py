# SPDX-License-Identifier: Apache-2.0
"""Fused multi-layer recover-state commit (``--gdn-recover-state`` phase 3).

``commit_group`` replays each request's accepted prefix onto its running GDN
state once per layer: 16 Python calls and 16 Triton launches per KV group,
48 per decode step, outside the CUDA graph. This does the same replay for all
layers of a group in one launch.

Intent (the per-layer path is the oracle):
  * Same recurrence, same operation order and block shapes as
    ``fused_sigmoid_gating_delta_rule_update_kernel`` with
    ``h0_state_indices`` + ``seq_lens`` + ``final_state_to_h0`` + in-place
    ``store_states`` through the write table.
  * No output: the commit only needs the state, so ``q`` is not loaded and
    ``o`` is not written (the per-layer call computed an output from ``q=k``
    that nobody read).
  * Per-layer tensors are reached through int64 element offsets from the
    first layer's tensors (typed pointers stay typed; all layers must share
    shapes, dtypes and strides). The offset table is built once per layer
    tuple and cached.

Equality: bitwise under the Triton interpreter; on the V100 a few fp32 ulps
(max abs 2e-6 on states of order 0.1-1 after 8 tokens), because the kernel
is compiled separately from the per-layer one. Keeping the per-layer q path
and output (behind a never-taken store) did not restore bitwise equality
(2026-09-27), so the lean kernel is used. This is the same class of
difference the per-layer commit already has against the slot path.
Details, risks and what to try if we revisit: RECOVER_COMMIT_NUMERICS.md
(next to this file).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


@triton.jit(do_not_specialize=["N"])
def _gdn_recover_commit_fused_kernel(
    A_log,
    dt_bias,
    a,
    b,
    k,
    v,
    state,
    off_A_log,
    off_dt_bias,
    off_a,
    off_b,
    off_k,
    off_v,
    off_state,
    cu_seqlens,
    seq_lens,
    h0_state_indices,
    write_table,
    beta,
    threshold,
    N: tl.int64,
    stride_state_block: tl.constexpr,
    stride_table_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_nh, i_l = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = tl.minimum(eos - bos, tl.load(seq_lens + i_n).to(tl.int64))
    if T <= 0:
        return
    h0_idx = tl.load(h0_state_indices + i_n).to(tl.int64)
    if h0_idx <= 0:
        return

    # This layer's tensors.
    A_log = A_log + tl.load(off_A_log + i_l)
    dt_bias = dt_bias + tl.load(off_dt_bias + i_l)
    a = a + tl.load(off_a + i_l)
    b = b + tl.load(off_b + i_l)
    k = k + tl.load(off_k + i_l)
    v = v + tl.load(off_v + i_l)
    state = state + tl.load(off_state + i_l)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_A_log = A_log + i_hv
    p_a = a + bos * HV + i_hv
    p_dt_bias = dt_bias + i_hv
    p_b = b + bos * HV + i_hv

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    o_h = i_hv * V * K + o_v[:, None] * K + o_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    p_h0 = state + h0_idx * stride_state_block + o_h
    b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(
            beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
        )
        b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x
        b_beta = tl.sigmoid(b_b.to(tl.float32))

        b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]

        dest = tl.load(write_table + i_n * stride_table_seq + i_t).to(tl.int64)
        if dest > 0:
            p_ht = state + dest * stride_state_block + o_h
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_k += H * K
        p_v += HV * V
        p_b += HV
        p_a += HV

    p_hf = state + h0_idx * stride_state_block + o_h
    tl.store(p_hf, b_h.to(p_hf.dtype.element_ty), mask=mask_h)


@dataclass
class _LayerTable:
    """Element offsets of every layer's tensors from layer 0's, per role."""

    keys: tuple[int, ...]
    offsets: tuple[torch.Tensor, ...]  # 7 int64 [L] device tensors
    bases: tuple[torch.Tensor, ...]  # layer 0's tensors, same roles


def _roles(layer: Any) -> tuple[torch.Tensor, ...]:
    w = layer._recover_window
    return (layer.A_log, layer.dt_bias, w.a, w.b, w.k, w.v, layer.kv_cache[1])


def _check_same_layout(tensors: list[torch.Tensor]) -> None:
    t0 = tensors[0]
    for t in tensors[1:]:
        assert t.dtype == t0.dtype and t.shape == t0.shape, (
            "fused commit needs identical per-layer shapes and dtypes"
        )
        assert t.stride() == t0.stride(), "fused commit needs identical strides"


def build_layer_table(layers: tuple[Any, ...]) -> _LayerTable:
    per_role = list(zip(*(_roles(layer) for layer in layers)))
    offsets = []
    for tensors in per_role:
        tensors = list(tensors)
        _check_same_layout(tensors)
        base = tensors[0]
        size = base.element_size()
        offs = []
        for t in tensors:
            delta = t.data_ptr() - base.data_ptr()
            assert delta % size == 0, "tensor not aligned to its element size"
            offs.append(delta // size)
        offsets.append(torch.tensor(offs, dtype=torch.int64, device=base.device))
    keys = tuple(t.data_ptr() for t in _roles(layers[0]))
    return _LayerTable(keys, tuple(offsets), tuple(ts[0] for ts in per_role))


_tables: dict[int, _LayerTable] = {}



def layer_table(layers: tuple[Any, ...]) -> _LayerTable:
    table = _tables.get(id(layers))
    # Rebuild if layer 0's buffers moved (the tuple is cached per builder).
    if table is None or table.keys != tuple(t.data_ptr() for t in _roles(layers[0])):
        table = build_layer_table(layers)
        _tables[id(layers)] = table
    return table


def commit_group_fused(
    meta: "GDNAttentionMetadata",
    layers: tuple[Any, ...],
    acc: torch.Tensor,
    write_table: torch.Tensor,
    h0: torch.Tensor,
    cu: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> None:
    """Replay ``acc`` accepted tokens per request onto the running state for
    every layer in ``layers`` (one KV group), in one launch."""
    t = layer_table(layers)
    A_log, dt_bias, a, b, k, v, state = t.bases
    _, _, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    assert triton.cdiv(K, BK) == 1
    n = meta.num_spec_decodes
    grid = (triton.cdiv(V, BV), n * HV, len(layers))
    _gdn_recover_commit_fused_kernel[grid](
        A_log,
        dt_bias,
        a,
        b,
        k,
        v,
        state,
        *t.offsets,
        cu,
        acc,
        h0,
        write_table,
        beta,
        threshold,
        n,
        stride_state_block=state.stride(0),
        stride_table_seq=write_table.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=3,
    )
