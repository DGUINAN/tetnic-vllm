# SPDX-License-Identifier: Apache-2.0
"""1Cat's Q8000/Q8192 prefill attention kernels behind VLLM_SM70_PREFILL_79T
(tetnic item 10): one call per local KV head, so every TP degree works."""

import pytest
import torch

from vllm.v1.attention.backends import flash_attn_v100 as fav

SCALE = 0.0625


def _reference_rows(q, k, v, rows):
    q_len, kv_len, hkv = q.shape[1], k.shape[1], k.shape[2]
    out = []
    for r in rows:
        lim = kv_len - q_len + r + 1
        qs = q[0, r].float().view(hkv, 6, 256)
        s = torch.einsum("hgd,khd->hgk", qs, k[0, :lim].float()) * SCALE
        o = torch.einsum("hgk,khd->hgd", s.softmax(-1), v[0, :lim].float())
        out.append(o.reshape(-1, 256))
    return torch.stack(out)


@pytest.mark.parametrize(
    "q_len,kv_len",
    [(2048, 16384), (8100, 8128), (8000, 16001), (7999, 16000)],
)
def test_gate_rejects(monkeypatch, q_len, kv_len):
    monkeypatch.setenv("VLLM_SM70_PREFILL_79T", "1")
    q = torch.zeros(1, q_len, 12, 256, dtype=torch.float16)
    k = torch.zeros(1, kv_len, 2, 256, dtype=torch.float16)
    assert fav._try_sm70_79t_prefill(q, k, k, SCALE, torch.empty_like(q)) is None


def test_knob_off(monkeypatch):
    monkeypatch.delenv("VLLM_SM70_PREFILL_79T", raising=False)
    q = torch.zeros(1, 8000, 12, 256, dtype=torch.float16)
    k = torch.zeros(1, 16000, 2, 256, dtype=torch.float16)
    assert fav._try_sm70_79t_prefill(q, k, k, SCALE, torch.empty_like(q)) is None


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 kernels",
)
@pytest.mark.parametrize("hkv", [4, 2, 1])  # TP=1, 2, 4
@pytest.mark.parametrize(
    "q_len,kv_len", [(8000, 16000), (8192, 16384), (8128, 8192), (8064, 24576)]
)
def test_matches_fp32_reference(monkeypatch, hkv, q_len, kv_len):
    from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401

    monkeypatch.setenv("VLLM_SM70_PREFILL_79T", "1")
    torch.manual_seed(0)
    q = torch.randn(1, q_len, 6 * hkv, 256, device="cuda", dtype=torch.float16)
    k = torch.randn(1, kv_len, hkv, 256, device="cuda", dtype=torch.float16)
    v = torch.randn(1, kv_len, hkv, 256, device="cuda", dtype=torch.float16)
    out = torch.empty_like(q)
    assert fav._try_sm70_79t_prefill(q, k, v, SCALE, out) is out
    rows = sorted({0, 1, 63, 64, q_len // 2, q_len - 2, q_len - 1})
    ref = _reference_rows(q, k, v, rows)
    got = out[0, rows].float()
    assert torch.isfinite(out).all()
    assert ((got - ref).norm() / ref.norm()).item() < 2e-3
    assert (got - ref).abs().max().item() < 2e-3
