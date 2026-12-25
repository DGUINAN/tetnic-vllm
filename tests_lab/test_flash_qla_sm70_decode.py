#!/usr/bin/env python3
"""Leftover-VRAM numeric: SM70 FlashQLA global-state decode vs Triton packed.

Does not bounce production. Uses a few hundred MiB. Kill with
VLLM_SM70_FLASHQLA_GDN=0 is not required here — this imports the sidecar
directly.
"""
from __future__ import annotations

import os
import sys

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP no CUDA")
        return 0
    # Production may own most of the card; keep this tiny.
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu0 free={free/2**30:.2f} GiB total={total/2**30:.2f} GiB")
    if free < 256 * 1024 * 1024:
        print("SKIP leftover VRAM < 256 MiB")
        return 0

    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_qla_sm70.fused_fwd import (
        gdn_decode_mixed_qkv_global_state_sm70,
    )

    device = torch.device("cuda:0")
    dtype = torch.float16
    t, hv, k, v = 2, 24, 128, 128
    hq = 8
    slots = 4
    qkv_w = hq * k + hq * k + hv * v
    mixed = torch.randn(t, qkv_w, device=device, dtype=dtype)
    a = torch.randn(t, hv, device=device, dtype=dtype)
    b = torch.rand(t, hv, device=device, dtype=dtype)
    A_log = torch.randn(hv, device=device, dtype=torch.float32)
    dt_bias = torch.randn(hv, device=device, dtype=dtype)
    state = torch.randn(slots, hv, v, k, device=device, dtype=dtype)
    idx = torch.tensor([1, 2], device=device, dtype=torch.int32)
    scale = k**-0.5

    out_qla = torch.empty(t, hv, v, device=device, dtype=dtype)
    state_qla = state.clone()
    gdn_decode_mixed_qkv_global_state_sm70(
        mixed_qkv=mixed,
        a=a.contiguous(),
        b=b.contiguous(),
        A_log=A_log.contiguous(),
        dt_bias=dt_bias.contiguous(),
        state=state_qla,
        state_indices=idx,
        output=out_qla,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
    )

    out_triton = torch.empty(t, 1, hv, v, device=device, dtype=dtype)
    state_triton = state.clone()
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed,
        a=a.contiguous(),
        b=b.contiguous(),
        A_log=A_log.contiguous(),
        dt_bias=dt_bias.contiguous(),
        scale=scale,
        initial_state=state_triton,
        out=out_triton,
        ssm_state_indices=idx,
        use_qk_l2norm_in_kernel=True,
    )
    ref = out_triton.squeeze(1)
    max_abs = (out_qla.float() - ref.float()).abs().max().item()
    state_abs = (state_qla.float() - state_triton.float()).abs().max().item()
    print(f"max_abs_out={max_abs:.6g} max_abs_state={state_abs:.6g}")
    # SM70 kernels need not bit-match Triton; catch "wrong program" only.
    if max_abs > 0.15 or state_abs > 0.15:
        print("FAIL numeric vs Triton packed decode")
        return 1
    print("PASS leftover FlashQLA vs Triton packed decode")

    from vllm.third_party.flash_linear_attention.ops import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from vllm.third_party.flash_qla_sm70.fused_fwd import (
        gdn_decode_mixed_qkv_ddtree_state_sm70,
    )
    from vllm.v1.core.kv_cache_pages import dflash2_gdn_chain_parent_ids

    n, width = 1, 8
    t = width
    mixed_s = torch.randn(t, qkv_w, device=device, dtype=dtype)
    a_s = torch.randn(t, hv, device=device, dtype=dtype)
    b_s = torch.rand(t, hv, device=device, dtype=dtype)
    idx2 = torch.ones(n, width, device=device, dtype=torch.int32)
    parent = torch.tensor(
        dflash2_gdn_chain_parent_ids(n, width), device=device, dtype=torch.int32
    )
    acc = torch.ones(n, device=device, dtype=torch.int32)
    cu = torch.tensor([0, t], device=device, dtype=torch.int32)
    out_dd = torch.empty(t, hv, v, device=device, dtype=dtype)
    st_dd = state.clone()
    gdn_decode_mixed_qkv_ddtree_state_sm70(
        mixed_s,
        a_s.contiguous(),
        b_s.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous(),
        st_dd,
        idx2.contiguous(),
        parent.contiguous(),
        acc.contiguous(),
        cu.contiguous(),
        out_dd,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
    )
    q, key, val = mixed_s.split([hq * k, hq * k, hv * v], dim=-1)
    ratio = hv // hq
    q = (
        q.view(t, hq, k)
        .unsqueeze(2)
        .expand(-1, -1, ratio, -1)
        .reshape(1, t, hv, k)
        .contiguous()
    )
    key = (
        key.view(t, hq, k)
        .unsqueeze(2)
        .expand(-1, -1, ratio, -1)
        .reshape(1, t, hv, k)
        .contiguous()
    )
    val = val.view(1, t, hv, v).contiguous()
    st_sig = state.clone()
    out_sig, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a_s,
        b=b_s,
        dt_bias=dt_bias,
        q=q,
        k=key,
        v=val,
        initial_state=st_sig,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=idx2,
        num_accepted_tokens=acc,
        use_qk_l2norm_in_kernel=True,
    )
    ref_s = out_sig.squeeze(0)
    max_abs_s = (out_dd.float() - ref_s.float()).abs().max().item()
    st_abs_s = (st_dd.float() - st_sig.float()).abs().max().item()
    print(f"ddtree max_abs_out={max_abs_s:.6g} max_abs_state={st_abs_s:.6g}")
    if max_abs_s > 0.15 or st_abs_s > 0.15:
        print("FAIL numeric vs Triton spec GDN")
        return 1
    print("PASS leftover FlashQLA DDTree vs Triton spec GDN")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    raise SystemExit(main())
