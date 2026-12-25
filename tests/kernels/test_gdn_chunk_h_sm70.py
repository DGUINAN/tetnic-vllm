# SPDX-License-Identifier: Apache-2.0
"""sm_70 tensor-core GDN chunk state passing (vllm._gdn_chunk_sm70_C) vs the
FLA Triton kernel (the oracle), on inputs made by FLA's own front half of
the chunked pipeline. GPU only (sm_70).

Tensor-core tiles accumulate in a different order, so results match to fp32
rounding carried through fp16 storage, not bitwise; the test prints the max
differences and a timing comparison at the prod shape.
"""

import time

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)

from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (  # noqa: E402
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (  # noqa: E402
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import (  # noqa: E402
    chunk_local_cumsum,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.wy_fast import (  # noqa: E402
    recompute_w_u_fwd,
)

ext = pytest.importorskip("vllm._gdn_chunk_sm70_C")
DEV = "cuda"


def _inputs(seqlens, H=12, Hg=4, K=128, V=128, seed=0):
    torch.manual_seed(seed)
    T = sum(seqlens)
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()],
                      dtype=torch.int32, device=DEV)
    k = l2norm_fwd(torch.randn(1, T, Hg, K, device=DEV, dtype=torch.float16))
    v = torch.randn(1, T, H, V, device=DEV, dtype=torch.float16) * 0.5
    beta = torch.rand(1, T, H, device=DEV, dtype=torch.float16).sigmoid()
    g_raw = -torch.nn.functional.softplus(
        torch.randn(1, T, H, device=DEV, dtype=torch.float32) - 3.0
    )
    ci = prepare_chunk_indices(cu, 64)
    g = chunk_local_cumsum(g_raw, chunk_size=64, cu_seqlens=cu, chunk_indices=ci)
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g, cu_seqlens=cu,
                                 chunk_indices=ci, output_dtype=torch.float32)
    A = solve_tril(A=A, cu_seqlens=cu, chunk_indices=ci, output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=g,
                             cu_seqlens=cu, chunk_indices=ci)
    co = prepare_chunk_offsets(cu, 64)
    return k, w, u, g, cu, ci, co


def _cuda(k, w, u, g, h0, cu, ci, co):
    empty = torch.empty(0, device=DEV)
    return ext.chunk_h_fwd(
        k.contiguous(), w.contiguous(), u.contiguous(), g.contiguous(),
        h0 if h0 is not None else empty, cu, co.to(torch.int32), len(ci), True, True,
    )


def _report(name, ref, got):
    diff = (ref.float() - got.float()).abs()
    scale = ref.float().abs().max().item()
    print(f"  {name}: max abs {diff.max().item():.3e} (ref max {scale:.3e}), "
          f"mean abs {diff.mean().item():.3e}")
    return diff.max().item(), scale


@pytest.mark.parametrize(
    "seqlens,h0",
    [([2048], None), ([2048], "f32"), ([37, 64, 1000, 130], "f32"),
     ([5000], "f16"), ([1], None)],
)
def test_chunk_h_matches_triton(seqlens, h0):
    k, w, u, g, cu, ci, co = _inputs(seqlens)
    N, H, V, K = len(seqlens), u.shape[2], u.shape[3], k.shape[3]
    init = None
    if h0 is not None:
        init = torch.randn(N, H, V, K, device=DEV) * 0.1
        if h0 == "f16":
            init = init.half()
    h_ref, vn_ref, ht_ref = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=init, output_final_state=True,
        cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
    )
    h, vn, ht = _cuda(k, w, u, g, init, cu, ci, co)
    print(f"\nseqlens={seqlens} h0={h0}")
    for name, ref, got in (("h", h_ref, h), ("v_new", vn_ref, vn), ("ht", ht_ref, ht)):
        err, scale = _report(name, ref, got)
        assert err <= 2e-2 * max(scale, 1e-3) + 2e-3, f"{name} differs"


def test_chunk_h_speed_prod_shape():
    """One prefill chunk step of the prod shape per GPU: 2048 tokens,
    12 value heads, 4 key heads (the long-prefill threshold)."""
    k, w, u, g, cu, ci, co = _inputs([2048])
    init = torch.zeros(1, 12, 128, 128, device=DEV)

    def triton_call():
        chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, initial_state=init,
                                     output_final_state=True, cu_seqlens=cu,
                                     chunk_indices=ci, chunk_offsets=co)

    def cuda_call():
        _cuda(k, w, u, g, init, cu, ci, co)

    times = {}
    for name, fn in (("triton", triton_call), ("cuda_wmma", cuda_call)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        times[name] = (time.perf_counter() - t0) / 20 * 1e3
    print(f"\nchunk_h 2048 tok x 12 heads: triton {times['triton']:.3f} ms, "
          f"cuda_wmma {times['cuda_wmma']:.3f} ms, "
          f"speedup {times['triton'] / times['cuda_wmma']:.1f}x")


def test_wrapper_dispatches_to_cuda(monkeypatch):
    """chunk_gated_delta_rule_fwd_h routes to the CUDA kernel with
    VLLM_SM70_GDN_CHUNK_H=1 and gives the same results as the Triton path."""
    from vllm.third_party.flash_linear_attention.ops import chunk_delta_h as m

    k, w, u, g, cu, ci, co = _inputs([300, 2000])
    init = torch.randn(2, 12, 128, 128, device=DEV) * 0.1
    kw = dict(k=k, w=w, u=u, g=g, initial_state=init, output_final_state=True,
              cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co)
    monkeypatch.setattr(m, "_SM70_CHUNK_H", False)
    ref = m.chunk_gated_delta_rule_fwd_h(**kw)
    monkeypatch.setattr(m, "_SM70_CHUNK_H", ext)
    calls = []
    orig = ext.chunk_h_fwd
    monkeypatch.setattr(m, "_sm70_chunk_h_ext", lambda: SimpleExt(orig, calls))
    got = m.chunk_gated_delta_rule_fwd_h(**kw)
    assert calls, "CUDA kernel not used"
    for name, a, b in zip(("h", "v_new", "ht"), ref, got):
        err, scale = _report(name, a, b)
        assert err <= 2e-2 * max(scale, 1e-3) + 2e-3, f"{name} differs"


class SimpleExt:
    def __init__(self, fn, calls):
        self._fn, self._calls = fn, calls

    def chunk_h_fwd(self, *args):
        self._calls.append(1)
        return self._fn(*args)


@pytest.mark.parametrize("seqlens", [[2048], [37, 64, 1000, 130], [1]])
def test_chunk_o_matches_triton(monkeypatch, seqlens):
    """Output step: CUDA WMMA chunk_o vs the Triton chunk_fwd_kernel_o."""
    from vllm.third_party.flash_linear_attention.ops import chunk_o as mo

    k, w, u, g, cu, ci, co = _inputs(seqlens)
    q = l2norm_fwd(torch.randn_like(k))
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False,
        cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
    )
    kw = dict(q=q, k=k, v=v_new, h=h, g=g, scale=128 ** -0.5,
              cu_seqlens=cu, chunk_indices=ci)
    monkeypatch.setattr(mo, "_SM70_CHUNK_O", False)
    ref = mo.chunk_fwd_o(**kw)
    monkeypatch.setattr(mo, "_SM70_CHUNK_O", ext)
    got = mo.chunk_fwd_o(**kw)
    print(f"\nchunk_o seqlens={seqlens}")
    err, scale = _report("o", ref, got)
    assert err <= 2e-2 * max(scale, 1e-3) + 2e-3, "o differs"


def test_chunk_o_speed_prod_shape(monkeypatch):
    from vllm.third_party.flash_linear_attention.ops import chunk_o as mo

    k, w, u, g, cu, ci, co = _inputs([2048])
    q = l2norm_fwd(torch.randn_like(k))
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False,
        cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
    )
    kw = dict(q=q, k=k, v=v_new, h=h, g=g, scale=128 ** -0.5,
              cu_seqlens=cu, chunk_indices=ci)
    times = {}
    for name, val in (("triton", False), ("cuda_wmma", ext)):
        monkeypatch.setattr(mo, "_SM70_CHUNK_O", val)
        for _ in range(3):
            mo.chunk_fwd_o(**kw)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            mo.chunk_fwd_o(**kw)
        torch.cuda.synchronize()
        times[name] = (time.perf_counter() - t0) / 20 * 1e3
    print(f"\nchunk_o 2048 tok x 12 heads: triton {times['triton']:.3f} ms, "
          f"cuda_wmma {times['cuda_wmma']:.3f} ms, "
          f"speedup {times['triton'] / times['cuda_wmma']:.1f}x")


def test_chunk_o_short_batch_and_batch_invariance(monkeypatch):
    """Eight chat-sized sequences in one varlen batch (the concurrent-serving
    shape): CUDA vs Triton, and each sequence alone vs in the batch through
    the CUDA kernels (blocks never mix sequences, so bitwise equal)."""
    from vllm.third_party.flash_linear_attention.ops import chunk_o as mo
    from vllm.third_party.flash_linear_attention.ops import chunk_delta_h as mh

    seqlens = [45, 52, 38, 61, 49, 57, 44, 70]
    k, w, u, g, cu, ci, co = _inputs(seqlens, seed=7)
    q = l2norm_fwd(torch.randn_like(k))

    monkeypatch.setattr(mh, "_SM70_CHUNK_H", ext)
    h, v_new, _ = mh.chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, initial_state=None, output_final_state=False,
        cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
    )
    kw = dict(q=q, k=k, v=v_new, h=h, g=g, scale=128 ** -0.5,
              cu_seqlens=cu, chunk_indices=ci)
    monkeypatch.setattr(mo, "_SM70_CHUNK_O", False)
    ref = mo.chunk_fwd_o(**kw)
    monkeypatch.setattr(mo, "_SM70_CHUNK_O", ext)
    got = mo.chunk_fwd_o(**kw)
    err, scale = _report("o short batch", ref, got)
    assert err <= 2e-2 * max(scale, 1e-3) + 2e-3

    # Batch invariance: sequence 5 alone through chunk_h + chunk_o (CUDA).
    s0, s1 = int(cu[5].item()), int(cu[6].item())
    cu1 = torch.tensor([0, s1 - s0], dtype=torch.int32, device=DEV)
    ci1 = prepare_chunk_indices(cu1, 64)
    co1 = prepare_chunk_offsets(cu1, 64)
    sl = slice(s0, s1)
    h1, vn1, _ = mh.chunk_gated_delta_rule_fwd_h(
        k=k[:, sl].contiguous(), w=w[:, sl].contiguous(), u=u[:, sl].contiguous(),
        g=g[:, sl].contiguous(), initial_state=None, output_final_state=False,
        cu_seqlens=cu1, chunk_indices=ci1, chunk_offsets=co1,
    )
    o1 = mo.chunk_fwd_o(q=q[:, sl].contiguous(), k=k[:, sl].contiguous(), v=vn1,
                        h=h1, g=g[:, sl].contiguous(), scale=128 ** -0.5,
                        cu_seqlens=cu1, chunk_indices=ci1)
    assert torch.equal(vn1, v_new[:, sl]), "chunk_h not batch invariant"
    assert torch.equal(o1, got[:, sl]), "chunk_o not batch invariant"
    print("\nbatch invariance: bitwise equal (chunk_h v_new, chunk_o o)")
