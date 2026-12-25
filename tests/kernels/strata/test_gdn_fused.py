# SPDX-License-Identifier: Apache-2.0
"""Batch D: the fused GDN ops (Strata's --native path) and their verify-window halves.

  * fused_gdn_conv_l2 / fused_gdn_ab / fused_gdn_step_norm against the unfused native ops (gdn_conv_silu +
    gdn_l2_norm_, bf16_gemv + gdn_gate + gdn_beta_gate_, gdn_step + gdn_out_norm): close, not bitwise;
  * gdn_conv_l2_multi / gdn_ab_multi / gdn_step_norm_multi (verify) against the fused single-token ops run token
    by token: bitwise, and the verify half leaves history and state untouched;
  * gdn_conv_commit + gdn_step_norm_multi(n_keep) against n_keep sequential single-token steps: bitwise state.
Flash-Next's shapes: h_k 16, h_v 48, 128-wide heads, n_embd 2560. Small tensors; runs next to a serving process.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HK, HV, S, NE = 16, 48, 128, 2560
C = (2 * HK + HV) * S
EPS = 1e-6


@pytest.fixture(scope="module")
def ops():
    import vllm._strata_C  # noqa: F401

    return torch.ops._strata_C


def _inputs(T, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, device="cuda") * sc  # noqa: E731
    return {
        "history": r(C, 3), "qkv": r(T, C), "conv_w": r(C, 4, sc=0.5), "x": r(T, NE, sc=0.1),
        "w_alpha": r(HV, NE, sc=0.02).bfloat16(), "w_beta": r(HV, NE, sc=0.02).bfloat16(),
        "dt": r(HV, sc=0.5), "ssm_a": -r(HV).abs(), "z": r(T, HV * S), "gamma": 1 + r(S, sc=0.1),
        "state": r(S, HV, S, sc=0.1),
    }


def test_fused_single_matches_unfused(ops):
    d = _inputs(1)
    # conv + SiLU + L2 of the q/k heads
    hist_a, hist_b = d["history"].clone(), d["history"].clone()
    h_f = torch.empty(C, device="cuda")
    ops.fused_gdn_conv_l2(hist_a, d["qkv"][0], d["conv_w"], h_f, C, 2 * HK, EPS)
    raw, h_u = torch.empty(C, device="cuda"), torch.empty(C, device="cuda")
    ops.gdn_conv_silu(hist_b, d["qkv"][0], d["conv_w"], raw, h_u, C, 4)
    ops.gdn_l2_norm_(h_u[:HK * S], HK, S, EPS)
    ops.gdn_l2_norm_(h_u[HK * S:2 * HK * S], HK, S, EPS)
    torch.testing.assert_close(h_f, h_u, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(hist_a, hist_b)
    # alpha/beta with their epilogues
    gate_f, beta_f = torch.empty(HV, device="cuda"), torch.empty(HV, device="cuda")
    ops.fused_gdn_ab(d["x"][0], d["w_alpha"], d["w_beta"], d["dt"], d["ssm_a"], gate_f, beta_f, NE, HV)
    alpha, beta_u, gate_u = (torch.empty(HV, device="cuda") for _ in range(3))
    ops.bf16_gemv(d["x"][0], d["w_alpha"], alpha, NE, HV, 1)
    ops.bf16_gemv(d["x"][0], d["w_beta"], beta_u, NE, HV, 1)
    ops.gdn_beta_gate_(beta_u, HV)
    ops.gdn_gate(alpha, d["dt"], d["ssm_a"], gate_u, HV)
    torch.testing.assert_close(gate_f, gate_u, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(beta_f, beta_u, rtol=1e-4, atol=1e-5)
    # recurrence + output norm
    q, k, v = h_f[:HK * S], h_f[HK * S:2 * HK * S], h_f[2 * HK * S:]
    st_f, st_u = d["state"].clone(), d["state"].clone()
    y_f = torch.empty(HV * S, device="cuda")
    ops.fused_gdn_step_norm(st_f, q, k, v, gate_f, beta_f, d["z"][0], d["gamma"], EPS, y_f, HK, HV)
    o, y_u = torch.empty(HV * S, device="cuda"), torch.empty(HV * S, device="cuda")
    ops.gdn_step(st_u, q.contiguous(), k.contiguous(), v.contiguous(), gate_f, beta_f, o, S, HK, HV)
    ops.gdn_out_norm(o, d["z"][0], d["gamma"], y_u, HV, S, EPS)
    torch.testing.assert_close(st_f, st_u, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(y_f, y_u, rtol=1e-3, atol=1e-4)


def _sequential(ops, d, n):
    """n single-token fused steps: (h rows, gate, beta, y rows, history after, state after)."""
    hist, st = d["history"].clone(), d["state"].clone()
    hs, gs, bs, ys = [], [], [], []
    for t in range(n):
        h = torch.empty(C, device="cuda")
        ops.fused_gdn_conv_l2(hist, d["qkv"][t], d["conv_w"], h, C, 2 * HK, EPS)
        g, b = torch.empty(HV, device="cuda"), torch.empty(HV, device="cuda")
        ops.fused_gdn_ab(d["x"][t], d["w_alpha"], d["w_beta"], d["dt"], d["ssm_a"], g, b, NE, HV)
        y = torch.empty(HV * S, device="cuda")
        ops.fused_gdn_step_norm(st, h[:HK * S], h[HK * S:2 * HK * S], h[2 * HK * S:], g, b, d["z"][t], d["gamma"],
                                EPS, y, HK, HV)
        hs.append(h), gs.append(g), bs.append(b), ys.append(y)
    return torch.stack(hs), torch.stack(gs), torch.stack(bs), torch.stack(ys), hist, st


@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_verify_window_bitwise_and_stateless(ops, T):
    d = _inputs(T, seed=T)
    h_ref, g_ref, b_ref, y_ref, _, _ = _sequential(ops, d, T)
    hist0, st0 = d["history"].clone(), d["state"].clone()
    h = torch.empty(T, C, device="cuda")
    ops.gdn_conv_l2_multi(d["history"], d["qkv"], d["conv_w"], h, C, 2 * HK, EPS, T)
    g, b = torch.empty(T, HV, device="cuda"), torch.empty(T, HV, device="cuda")
    ops.gdn_ab_multi(d["x"], d["w_alpha"], d["w_beta"], d["dt"], d["ssm_a"], g, b, NE, HV, T)
    y = torch.empty(T, HV * S, device="cuda")
    ops.gdn_step_norm_multi(d["state"], h, C, g, b, d["z"], d["gamma"], EPS, y, HK, HV, T, None)
    assert torch.equal(h, h_ref)
    assert torch.equal(g, g_ref) and torch.equal(b, b_ref)
    assert torch.equal(y, y_ref)
    assert torch.equal(d["history"], hist0) and torch.equal(d["state"], st0)  # verify never writes


@pytest.mark.parametrize("T,keep", [(4, 1), (4, 3), (4, 4), (8, 5)])
def test_commit_equals_sequential(ops, T, keep):
    d = _inputs(T, seed=10 + T + keep)
    _, _, _, _, hist_ref, st_ref = _sequential(ops, d, keep)
    h = torch.empty(T, C, device="cuda")
    ops.gdn_conv_l2_multi(d["history"], d["qkv"], d["conv_w"], h, C, 2 * HK, EPS, T)
    g, b = torch.empty(T, HV, device="cuda"), torch.empty(T, HV, device="cuda")
    ops.gdn_ab_multi(d["x"], d["w_alpha"], d["w_beta"], d["dt"], d["ssm_a"], g, b, NE, HV, T)
    n_keep = torch.tensor([keep], dtype=torch.int32, device="cuda")
    ops.gdn_conv_commit(d["history"], d["qkv"], C, n_keep)
    y = torch.empty(T, HV * S, device="cuda")
    ops.gdn_step_norm_multi(d["state"], h, C, g, b, d["z"], d["gamma"], EPS, y, HK, HV, T, n_keep)
    assert torch.equal(d["history"], hist_ref)
    assert torch.equal(d["state"], st_ref)
