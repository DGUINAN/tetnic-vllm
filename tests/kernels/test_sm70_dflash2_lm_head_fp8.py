# SPDX-License-Identifier: Apache-2.0
"""Draft LM head in block FP8 (tetnic L1) vs FP16: logits error and top-20
candidate overlap at the per-rank shape (vocab 248,320 / TP, hidden 5120).
GPU only (sm_70)."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)

from vllm.model_executor.layers import sm70_dflash2_topk as m  # noqa: E402

if not hasattr(torch.ops._C, "fp8_sm70_prepare"):
    pytest.skip("TurboMind ops missing", allow_module_level=True)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_fp8_draft_head_topk(tp):
    torch.manual_seed(tp)
    n, k = 248320 // tp, 5120
    # LM-head-like weights: small, with a few strong rows per hidden direction.
    w = (torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02)
    x = torch.randn(32, k, device="cuda", dtype=torch.float16)
    ref = torch.nn.functional.linear(x, w).float()

    class L:  # minimal ParallelLMHead stand-in for the logits helper
        pass

    layer = L()
    assert m._prepare_fp8_lm_head(layer, w)
    got = m._sm70_lm_head_logits(layer, x).float()
    rel = ((got - ref).norm() / ref.norm()).item()
    top_ref = ref.topk(20, dim=-1).indices
    top_got = got.topk(20, dim=-1).indices
    overlap = sum(
        len(set(a.tolist()) & set(b.tolist())) for a, b in zip(top_ref, top_got)
    ) / (20 * x.shape[0])
    print(f"\ntp={tp} n={n}: logits rel err {rel:.3e}, top-20 overlap {overlap:.3f}")
    assert rel < 5e-2 and overlap > 0.85


def test_shared_fp8_target_head(monkeypatch):
    """L2b: target logits through the shared FP8 head, FP16 original freed,
    draft candidate path reuses the same copy."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    class ParallelLMHead(torch.nn.Module):  # name is what the gate checks
        def __init__(self, w):
            super().__init__()
            self.weight = torch.nn.Parameter(w, requires_grad=False)
            self.quant_method = UnquantizedEmbeddingMethod()

    monkeypatch.setattr(m, "_TARGET_FP8", True)
    torch.manual_seed(0)
    w = torch.randn(124160, 5120, device="cuda", dtype=torch.float16) * 0.02
    x = torch.randn(8, 5120, device="cuda", dtype=torch.float16)
    ref = torch.nn.functional.linear(x, w).float()
    head = ParallelLMHead(w.clone())
    before = torch.cuda.memory_allocated()
    got = m.sm70_fp8_lm_head_logits(head, x).float()
    after = torch.cuda.memory_allocated()
    rel = ((got - ref).norm() / ref.norm()).item()
    print(f"\nL2b logits rel {rel:.3e}; weight numel now {head.weight.numel()}; "
          f"memory delta {(after - before) / 2**20:.0f} MiB")
    assert rel < 5e-2 and head.weight.numel() == 0 and head._sm70_fp16_freed
    assert after - before < -500 * 2**20  # the FP16 head (1,212 MiB) is gone
    again = m.sm70_fp8_lm_head_logits(head, x).float()
    assert torch.equal(again, got)
    assert m.maybe_prepare_sm70_lm_head(head)  # draft path reuses the copy
    assert not hasattr(head, "_sm70_f16_tm_weight")
    draft = m._sm70_lm_head_logits(head, x).float()
    assert torch.equal(draft, got)


def test_lm_head_does_not_size_dense_prefill_workspace():
    """The FP8 LM head never goes through the dense prefill op, so it must
    not grow that workspace (it did: 250 MiB -> 1.2 GiB per GPU at TP=2)."""
    from vllm.model_executor.layers.quantization import sm70_fp8_tm as tm

    dev = torch.device("cuda", torch.cuda.current_device())
    before = tm._max_packed_numel.get(dev, 0)

    class L:
        pass

    w = torch.randn(248320 // 2, 5120, device="cuda", dtype=torch.float16) * 0.02
    assert m._prepare_fp8_lm_head(L(), w)
    assert tm._max_packed_numel.get(dev, 0) == before
