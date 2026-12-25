# SPDX-License-Identifier: Apache-2.0
"""GDN prefill adapter: FlashQLA SM70 TileLang path vs the FLA path, through
the layer's entry point (varlen, zeroed initial-state rows, core_attn_out).
GPU only (sm_70), needs tilelang."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)
pytest.importorskip("tilelang")

from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m  # noqa: E402

DEV = "cuda"


@pytest.mark.parametrize("seqlens", [[2048], [37, 700, 64, 3000], [1, 5]])
def test_tilelang_prefill_matches_fla(monkeypatch, seqlens):
    torch.manual_seed(0)
    H, HG, K = 24, 8, 128
    T = sum(seqlens)
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()],
                      dtype=torch.int32, device=DEV)
    q = torch.randn(1, T, HG, K, device=DEV, dtype=torch.float16)
    k = torch.randn(1, T, HG, K, device=DEV, dtype=torch.float16)
    v = torch.randn(1, T, H, K, device=DEV, dtype=torch.float16) * 0.5
    beta = torch.rand(1, T, H, device=DEV, dtype=torch.float16).sigmoid()
    g = -torch.nn.functional.softplus(
        torch.randn(1, T, H, device=DEV, dtype=torch.float32) - 3.0)
    h0 = torch.randn(len(seqlens), H, K, K, device=DEV, dtype=torch.float32) * 0.1
    h0[0] = 0  # a request without initial state

    def run(tilelang):
        monkeypatch.setattr(m, "_SM70_TILELANG_PREFILL", tilelang)
        out = torch.zeros(T * H * K, device=DEV, dtype=torch.float16)
        o, ht = m.ChunkGatedDeltaRule.forward_native(
            None, q, k, v, g, beta, h0.clone(), True, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, core_attn_out=out)
        return o, ht, out

    o_ref, h_ref, out_ref = run(False)
    o, ht, out = run(True)
    do = (o.float() - o_ref.float()).abs().max().item()
    dh = (ht.float() - h_ref.float()).abs().max().item()
    dc = (out.float() - out_ref.float()).abs().max().item()
    print(f"\nseqlens={seqlens}: max|do|={do:.2e} max|dh|={dh:.2e} "
          f"max|d core_attn_out|={dc:.2e} (|o| max {o_ref.abs().max().item():.2e}, "
          f"|h| max {h_ref.abs().max().item():.2e})")
    assert do < 2e-3 and dc < 2e-3 and dh < 5e-3
