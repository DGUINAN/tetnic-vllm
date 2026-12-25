# SPDX-License-Identifier: Apache-2.0
"""SM70 FP8 dense prefill (1Cat exact-dense op via sm70_fp8_tm.apply) vs the
TurboMind W8A16 kernel, on per-rank shapes for TP=1, 2 and 4 (Qwen3.8-27B:
hidden 5120, intermediate 17408). GPU only (sm_70)."""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)

from vllm.model_executor.layers.quantization import sm70_fp8_tm as tm  # noqa: E402

if not hasattr(torch.ops._C, "fp8_gemm_sm70_prefill_dispatch_out"):
    pytest.skip("dense prefill op missing", allow_module_level=True)


def _block_fp8(w):
    n, k = w.shape
    wf = w.float().reshape(n // 128, 128, k // 128, 128)
    s = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(n, k)
    return q.to(torch.float8_e4m3fn), s.float()


def _layer(n, k):
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    q, s = _block_fp8(w)
    tw, ts, meta = tm.prepare(q, s, 128, False)
    return SimpleNamespace(
        weight=tw, weight_scale_inv=ts, output_size_per_partition=n,
        sm70_fp8_k_ld=int(meta[0].item()), sm70_fp8_q_ld=int(meta[1].item()),
    )


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("which", ["gate_up", "down"])
def test_dense_prefill_matches_turbomind(monkeypatch, tp, which):
    torch.manual_seed(tp)
    n, k = (2 * 17408 // tp, 5120) if which == "gate_up" else (5120, 17408 // tp)
    layer = _layer(n, k)
    for m in (2048, 64):
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        monkeypatch.setattr(tm, "_DENSE_MIN_M", 0)
        ref = tm.apply(layer, x)
        monkeypatch.setattr(tm, "_DENSE_MIN_M", 1024)
        got = tm.apply(layer, x)
        rel = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
        mx = (got.float() - ref.float()).abs().max().item()
        print(f"\ntp={tp} {which} n={n} k={k} m={m}: rel {rel:.2e} max {mx:.2e}")
        if m < 1024:
            assert torch.equal(got, ref), "small M must stay on TurboMind"
        else:
            assert rel < 2e-3
