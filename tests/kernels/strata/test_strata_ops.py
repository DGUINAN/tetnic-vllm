# SPDX-License-Identifier: Apache-2.0
"""torch.ops._strata_C (csrc/strata/torch/strata_ops.cpp) against independent torch references.

The kernels themselves are parity-tested in C++ (csrc/strata/*/tests). These tests hold the BINDINGS: argument
order, shapes, layouts and streams. Each reference is written from the kernel's header contract, not from the
kernel. The quant GEMVs use real GGUF tensors (set STRATA_TEST_GGUF to a .gguf; skipped without one), dequantized
by the gguf package.
"""

import math
import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

try:
    import vllm._strata_C  # noqa: F401

    ops = torch.ops._strata_C
except ImportError:
    pytest.skip("vllm._strata_C not built (sm86 builds only)", allow_module_level=True)

DEV = "cuda"


def rnd(*shape, scale=1.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(DEV)


def close(got, want, rtol=1e-5, atol=1e-6):
    torch.testing.assert_close(got, want, rtol=rtol, atol=atol)


# ---- elementwise glue ---------------------------------------------------------------------------------------


def test_f32_to_f16_and_bf16_round_to_nearest_even():
    x = rnd(4096, scale=3.0)
    y = torch.empty(4096, dtype=torch.float16, device=DEV)
    ops.f32_to_f16(x, y)
    assert torch.equal(y, x.half())
    yb = torch.empty(4096, dtype=torch.bfloat16, device=DEV)
    ops.f32_to_bf16(x, yb)
    assert torch.equal(yb, x.bfloat16())


def test_silu_scale_add():
    x = rnd(1000, scale=4.0)
    y = x.clone()
    ops.silu_(y)
    close(y, x * torch.sigmoid(x), rtol=1e-5, atol=1e-6)
    y = x.clone()
    ops.scale_(y, 0.125)
    assert torch.equal(y, x * 0.125)
    a, b = rnd(777, seed=1), rnd(777, seed=2)
    c = a.clone()
    ops.add_(c, b)
    assert torch.equal(c, a + b)


@pytest.mark.parametrize("with_w", [True, False])
def test_rms_norm_weighted(with_w):
    rows, cols, eps = 24, 256, 1e-6
    x, w = rnd(rows, cols, seed=3), rnd(cols, seed=4)
    y = x.clone()
    ops.rms_norm_weighted_(y, w if with_w else None, rows, cols, eps)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if with_w:
        want = want * w
    close(y, want, rtol=2e-5, atol=2e-6)


# ---- native GDN -------------------------------------------------------------------------------------------------


def test_gdn_conv_silu():
    C, dc = 1024, 4
    hist, x, w = rnd(C, dc - 1, seed=5), rnd(C, seed=6), rnd(C, dc, seed=7)
    h = hist.clone()
    raw, act = torch.empty(C, device=DEV), torch.empty(C, device=DEV)
    ops.gdn_conv_silu(h, x, w, raw, act, C, dc)
    window = torch.cat([hist, x[:, None]], dim=1)  # oldest first, the new column last
    want = (window * w).sum(-1)
    close(raw, want, rtol=1e-5, atol=1e-5)
    close(act, want * torch.sigmoid(want), rtol=1e-5, atol=1e-5)
    assert torch.equal(h, window[:, 1:])


def test_gdn_l2_norm_beta_gate_out_norm():
    rows, S, eps = 16, 128, 1e-6
    x = rnd(rows, S, seed=8)
    y = x.clone()
    ops.gdn_l2_norm_(y, rows, S, eps)
    close(y, x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps), rtol=2e-5, atol=2e-6)

    heads = 48
    b = rnd(heads, seed=9)
    bb = b.clone()
    ops.gdn_beta_gate_(bb, heads)
    close(bb, torch.sigmoid(b))

    alpha, dt = rnd(heads, scale=5.0, seed=10), rnd(heads, seed=11)
    ssm_a = -torch.exp(rnd(heads, seed=12))
    gate = torch.empty(heads, device=DEV)
    ops.gdn_gate(alpha, dt, ssm_a, gate, heads)
    s = alpha + dt
    sp = torch.where(s > 20, s, torch.log1p(torch.exp(s)))
    close(gate, sp * ssm_a, rtol=1e-5, atol=1e-6)

    o, z, gamma = rnd(heads, S, seed=13), rnd(heads, S, seed=14), rnd(S, seed=15)
    dst = torch.empty(heads, S, device=DEV)
    ops.gdn_out_norm(o, z, gamma, dst, heads, S, eps)
    want = o / torch.sqrt(o.pow(2).mean(-1, keepdim=True) + eps) * gamma * torch.sigmoid(z)
    close(dst, want, rtol=2e-5, atol=2e-6)


def ref_gdn_step(state, q, k, v, gate, beta, S, h_k, h_v):
    """gdn_parity.cpp ref_step (modulo heads, decay first), in Strata's kernel layout state[i, h, j], plus the
    native contract: q is not pre-scaled, the readout is scaled by 1/sqrt(S)."""
    st = state.double().view(S, h_v, S).clone()
    out = torch.empty(h_v, S, dtype=torch.float64, device=state.device)
    for h in range(h_v):
        src = h % h_k
        kk, qq = k[src].double(), q[src].double()
        M = st[:, h, :] * math.exp(gate[h].item())  # [i, j]
        sk = kk @ M  # [j]
        d = (v[h].double() - sk) * beta[h].item()
        M = M + kk[:, None] * d[None, :]
        st[:, h, :] = M
        out[h] = (qq @ M) / math.sqrt(S)
    return st.view(-1), out


def test_gdn_step():
    S, h_k, h_v = 128, 4, 12  # the artifact is 16/48; the pairing (h % h_k) is what matters
    state = rnd(S * h_v * S, scale=0.1, seed=16)
    q = torch.nn.functional.normalize(rnd(h_k, S, seed=17), dim=-1)
    k = torch.nn.functional.normalize(rnd(h_k, S, seed=18), dim=-1)
    v = rnd(h_v, S, seed=19)
    gate = -(2.0 + 4.0 * torch.rand(h_v, generator=torch.Generator().manual_seed(20))).to(DEV)
    beta = torch.rand(h_v, generator=torch.Generator().manual_seed(21)).to(DEV)
    want_state, want_o = ref_gdn_step(state, q, k, v, gate, beta, S, h_k, h_v)
    st = state.clone()
    out = torch.empty(h_v, S, device=DEV)
    ops.gdn_step(st, q, k, v, gate, beta, out, S, h_k, h_v)
    close(st.double(), want_state, rtol=1e-4, atol=1e-5)
    close(out.double(), want_o, rtol=1e-4, atol=1e-5)


# ---- native QSA norms / gate, rope ------------------------------------------------------------------------------


def test_qsa_norms_and_gate():
    n_cols, n_rows, eps = 256, 24, 1e-6
    x, gamma = rnd(n_rows, n_cols, seed=22), rnd(n_cols, seed=23)
    out = torch.empty_like(x)
    ops.qsa_rms_norm_weighted(x, gamma, out, n_cols, n_rows, eps)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma
    close(out, want, rtol=2e-5, atol=2e-6)

    groups = 4
    g2 = rnd(groups, n_cols, seed=24)
    out2 = torch.empty_like(x)
    ops.qsa_rms_norm_grouped(x, g2, out2, n_cols, groups, n_rows, eps)
    want2 = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g2[torch.arange(n_rows) % groups]
    close(out2, want2, rtol=2e-5, atol=2e-6)

    n_head, hd = 24, 256
    attn, qf = rnd(n_head, hd, seed=25), rnd(n_head, 2 * hd, seed=26)
    o = torch.empty_like(attn)
    ops.qsa_gate_apply(attn, qf, o, n_head, hd)
    close(o, attn * torch.sigmoid(qf[:, hd:]), rtol=1e-5, atol=1e-6)


def ref_rope_neox(x, pos, n_rot, base):
    """NEOX partial rope, pairs (i, i + n_rot/2) over the first n_rot channels; pos is one position per row."""
    half = n_rot // 2
    inv = base ** (-2.0 * torch.arange(half, dtype=torch.float64) / n_rot)
    ang = (pos.double().cpu()[:, None] * inv[None, :]).to(x.device)
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    y = x.clone()
    a, b = x[:, :half], x[:, half:n_rot]
    y[:, :half] = a * c - b * s
    y[:, half:n_rot] = b * c + a * s
    return y


def close_rope(got, want, pos):
    """The kernel's contract is float32 fast-math angles and trig (as llama.cpp's CUDA rope), so the angle error
    grows like pos * ulp: the tolerance per row is 1e-4 + 1e-6 * pos (2.8e-2 at 28k). A wrong pairing or a wrong
    position is O(1) at every position, far outside it."""
    tol = 1e-4 + 1e-6 * pos.to(got.device, torch.float32)[:, None]
    err = (got - want).abs()
    assert bool((err <= tol).all()), f"rope off by {(err - tol).max().item():.3g} beyond the position-scaled tolerance"


@pytest.mark.parametrize("head_dim", [128, 256])
def test_rope_apply_and_norm_rope(head_dim):
    ops.rope_scaling_set(0, 1.0e7, 1.0, 0.0, 262144.0, 0.0, 1.0, 32.0, 1.0)
    rows, n_rot = 24, 64
    pos = torch.arange(rows, dtype=torch.int32) * 1237 + 5  # one position per row, up to ~28k
    positions = pos.to(DEV)
    x = rnd(rows, head_dim, seed=27)
    out = torch.empty_like(x)
    ops.rope_apply(x, out, rows, head_dim, n_rot, positions)
    close_rope(out, ref_rope_neox(x, pos, n_rot, 1.0e7), pos)

    if ops.norm_rope_usable(head_dim, n_rot):
        eps = 1e-6
        qf = rnd(rows, 2 * head_dim, seed=28)  # q | gate rows: in_stride = 2 * head_dim
        gamma = rnd(head_dim, seed=29)
        o2 = torch.empty(rows, head_dim, device=DEV)
        ops.qsa_rms_norm_rope(qf, 2 * head_dim, gamma, o2, rows, head_dim, n_rot, eps, positions)
        q = qf[:, :head_dim]
        normed = q / torch.sqrt(q.pow(2).mean(-1, keepdim=True) + eps) * gamma
        close_rope(o2, ref_rope_neox(normed, pos, n_rot, 1.0e7), pos)


# ---- native MoE combine, router ---------------------------------------------------------------------------------


@pytest.mark.parametrize("n_tok", [1, 3])
@pytest.mark.parametrize("with_shared", [True, False])
def test_moe_combine(n_tok, with_shared):
    n_embd, k = 4096, 10
    parts, w = rnd(n_tok, k, n_embd, seed=30), rnd(n_tok, k, seed=31).abs()
    shared = rnd(n_tok, n_embd, seed=32) if with_shared else None
    out = torch.empty(n_tok, n_embd, device=DEV)
    ops.moe_combine(parts, w, shared, out, n_embd, k, n_tok)
    want = (parts * w[..., None]).sum(1)
    if with_shared:
        want = want + shared
    close(out, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n_tok", [1, 4])
def test_router_top10(n_tok):
    logits = rnd(n_tok, 512, scale=2.0, seed=33)
    ids = torch.empty(n_tok, 10, dtype=torch.int32, device=DEV)
    w = torch.empty(n_tok, 10, device=DEV)
    ops.router_top10(logits, ids, w, n_tok)
    p = torch.softmax(logits, -1)
    top = torch.topk(p, 10, dim=-1)
    assert torch.equal(ids.long().sort(-1).values, top.indices.sort(-1).values)
    sel = p.gather(-1, ids.long())
    want = sel / sel.sum(-1, keepdim=True).clamp_min(2.0**-14)
    close(w, want, rtol=1e-5, atol=1e-6)


# ---- native MMVQ against gguf dequantization -------------------------------------------------------------------

GGUF = os.environ.get("STRATA_TEST_GGUF", "")


def gguf_tensors_by_type():
    gguf = pytest.importorskip("gguf")
    if not GGUF or not os.path.exists(GGUF):
        pytest.skip("set STRATA_TEST_GGUF to a .gguf file with quantized 2-D tensors")
    r = gguf.GGUFReader(GGUF)
    seen = {}
    for t in r.tensors:
        if len(t.shape) in (2, 3) and int(t.tensor_type) not in seen and ops.mmvq_supported(int(t.tensor_type)):
            seen[int(t.tensor_type)] = t
    return gguf, seen


def first_matrix(t):
    """(n_in, n_out, raw row-major blocks) of a 2-D tensor, or of expert 0 of a 3-D expert stack."""
    n_in, n_out = int(t.shape[0]), int(t.shape[1])  # GGUF order: ne0 = reduction
    rows = t.data.reshape(-1, n_out, t.data.shape[-1]) if len(t.shape) == 3 else t.data.reshape(1, n_out, -1)
    return n_in, n_out, rows[0]


@pytest.mark.parametrize("ncols", [1, 3])
def test_mmvq_matches_dequantized_matmul(ncols):
    gguf, by_type = gguf_tensors_by_type()
    assert by_type, "no MMVQ-supported tensor types in the file"
    for ty, t in by_type.items():
        n_in, n_out, rows = first_matrix(t)
        n_out = min(n_out, 2048)  # a row slice keeps the test small; rows are independent blocks
        raw = torch.from_numpy(rows[:n_out].copy()).view(torch.uint8)
        assert raw.numel() == ops.mmvq_weight_bytes(ty, n_in, n_out)
        w = torch.from_numpy(gguf.quants.dequantize(raw.numpy(), t.tensor_type)).float().reshape(n_out, n_in)
        x = rnd(ncols, n_in, seed=34)
        xq = torch.empty(ops.q8_1_bytes(n_in, ncols), dtype=torch.uint8, device=DEV)
        ops.quantize_q8_1(x, xq, n_in, ncols)
        y = torch.empty(ncols, n_out, device=DEV)
        ops.mmvq(ty, raw.to(DEV), xq, y, n_in, n_out, ncols)
        want = x @ w.to(DEV).T
        # the activation is int8-quantized (Q8_1): judge the error against the output's scale, per type
        err = (y - want).norm() / want.norm()
        assert err < 2e-2, f"ggml type {ty} ({t.name}): relative error {err:.4f}"


# ---- batch B1: QSA decode path over the int8 KV -------------------------------------------------------------------

# QsaShapes [n_head, n_head_kv, head_dim, n_rot, idx_n_head, idx_dim, idx_block, idx_top_k, page_size]: the real
# geometry except idx_top_k = 16, so the selection (width = top_k + idx_block - 1 = 19) is smaller than the context.
QS = [24, 2, 256, 64, 4, 128, 4, 16, 4]
N_HEAD, N_KV, HD, N_ROT, IDX_H, IDX_D, R, TOPK, PAGE = QS


def test_bf16_gemv():
    n_in, n_out = 2560, 512
    w = rnd(n_out, n_in, seed=40).bfloat16()
    for ncols in (1, 3):
        x = rnd(ncols, n_in, seed=41)
        y = torch.empty(ncols, n_out, device=DEV)
        ops.bf16_gemv(x, w, y, n_in, n_out, ncols)
        close(y, x @ w.float().T, rtol=1e-4, atol=1e-3)


def hadamard256():
    h = torch.ones(1, 1)
    while h.shape[0] < 256:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / 16.0).to(DEV)


def test_fwht256():
    x = rnd(6, 256, seed=42)
    y = x.clone()
    ops.fwht256_(y, 6)
    close(y, x @ hadamard256(), rtol=1e-5, atol=1e-5)
    ops.fwht256_(y, 6)  # orthonormal and self-inverse
    close(y, x, rtol=1e-5, atol=1e-5)


def step_for(pos):
    st = torch.empty(4, dtype=torch.int32)
    ops.qsa_step_fill(st, pos, QS)
    return st


def test_qsa_step_fill():
    for pos in (0, 3, 4, 40):
        st = step_for(pos).tolist()
        n_kv = pos + 1
        assert st == [pos, n_kv, n_kv // R, min(n_kv, TOPK + R - 1)]


def q8_ref(x):
    """kv_q8.hpp: per 64 values, fp16 scale = amax / 127, codes = round-half-even(x / stored scale) in [-127, 127]."""
    g = x.view(-1, 64)
    sf = (g.abs().amax(-1, keepdim=True) / 127.0).half().float()
    q = torch.where(sf > 0, torch.round(g / sf.clamp_min(1e-30)), torch.zeros_like(g)).clamp(-127, 127)
    return (q * sf).view_as(x), q.view_as(x).to(torch.int8), sf.view(-1).half()


class Int8Kv:
    """A small int8 pool set, a shuffled page table, and N cells appended through the op."""

    def __init__(self, n_cells, n_pages=16, seed=50):
        self.k_q = torch.zeros(n_pages * N_KV * PAGE * HD, dtype=torch.int8, device=DEV)
        self.v_q = torch.zeros_like(self.k_q)
        self.k_s = torch.zeros(self.k_q.numel() // 64, dtype=torch.float16, device=DEV)
        self.v_s = torch.zeros_like(self.k_s)
        self.table = torch.randperm(n_pages, generator=torch.Generator().manual_seed(seed)).int().to(DEV)
        self.K = rnd(n_cells, N_KV, HD, seed=seed + 1)
        self.V = rnd(n_cells, N_KV, HD, seed=seed + 2)
        for pos in range(n_cells):
            ops.kv_append_q8_step(self.k_q, self.v_q, self.k_s, self.v_s, self.table, step_for(pos).to(DEV),
                                  self.K[pos].contiguous(), self.V[pos].contiguous(), QS)
        self.Kd = q8_ref(self.K)[0]
        self.Vd = q8_ref(self.V)[0]


def test_kv_q8_append_gather():
    n = 40
    kv = Int8Kv(n)
    # the codes sit at [page_table[cell / page]][head][cell % page][dim]
    pools = kv.k_q.view(-1, N_KV, PAGE, HD)
    _, codes, _ = q8_ref(kv.K)
    for cell in (0, 5, 39):
        page = kv.table[cell // PAGE].item()
        assert torch.equal(pools[page, :, cell % PAGE], codes[cell])
    ids = torch.arange(n - 19, n, dtype=torch.int32, device=DEV)  # width 19 at pos 39
    ks = torch.empty(19, N_KV, HD, dtype=torch.float16, device=DEV)
    vs = torch.empty_like(ks)
    ops.kv_gather_q8_step(kv.k_q, kv.v_q, kv.k_s, kv.v_s, kv.table, ids, step_for(n - 1).to(DEV), 19, QS, ks, vs)
    assert torch.equal(ks, kv.Kd[n - 19:].half())
    assert torch.equal(vs, kv.Vd[n - 19:].half())


def test_qsa_decode_attn_step():
    n = 40
    kv = Int8Kv(n, seed=60)
    width = min(n, TOPK + R - 1)
    sel = torch.randperm(n, generator=torch.Generator().manual_seed(61))[:width].sort().values
    ids = sel.int().to(DEV)
    q = rnd(N_HEAD, HD, seed=62)
    cap = width
    scratch = torch.empty(ops.qsa_decode_attn_scratch_floats(cap, QS), device=DEV)
    attn = torch.empty(N_HEAD, HD, device=DEV)
    ops.qsa_decode_attn_step(q, kv.k_q, kv.v_q, kv.k_s, kv.v_s, kv.table, ids, step_for(n - 1).to(DEV), cap, QS,
                             scratch, attn)
    kvh = torch.arange(N_HEAD, device=DEV) // (N_HEAD // N_KV)  # q -> kv head is q / (n_head / n_head_kv)
    K = kv.Kd[sel.to(DEV)][:, kvh].transpose(0, 1)  # [n_head, width, hd]
    V = kv.Vd[sel.to(DEV)][:, kvh].transpose(0, 1)
    w = torch.softmax((K @ q[:, :, None]).squeeze(-1) / math.sqrt(HD), -1)
    want = (w[:, None, :] @ V).squeeze(1)
    close(attn, want, rtol=1e-4, atol=1e-4)


def rms(x, gamma, eps=1e-6):
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


def indexer_state(n_cells, seed=70):
    ops.rope_scaling_set(0, 1.0e7, 1.0, 0.0, 262144.0, 0.0, 1.0, 32.0, 1.0)
    max_cells = 64
    raw = rnd(n_cells, IDX_D, seed=seed)
    gamma = rnd(IDX_D, seed=seed + 1)
    tail = torch.zeros(R - 1, IDX_D, device=DEV)
    dead = torch.zeros(IDX_D, device=DEV)
    pooled = torch.zeros(max_cells // R + 1, IDX_D, device=DEV)
    block_pos = torch.zeros(1, dtype=torch.int32, device=DEV)
    for pos in range(n_cells):
        ops.qsa_indexer_append(raw[pos].contiguous(), step_for(pos).to(DEV), 0, gamma, 1e-6, tail, dead, pooled,
                               block_pos, max_cells, QS)
    return raw, gamma, dead, pooled, max_cells


def test_qsa_indexer_append_pools_blocks():
    n = 22  # 5 complete blocks and a 2-cell tail
    raw, gamma, dead, pooled, _ = indexer_state(n)
    n_bid = n // R
    raw = raw.half().float()  # the native indexer keeps its keys as F16 (llama.cpp SET_ROWS F16, then GET_ROWS)
    for b in range(n_bid):
        mean = raw[b * R:(b + 1) * R].mean(0, keepdim=True)
        want = ref_rope_neox(rms(mean, gamma), torch.tensor([b * R]), N_ROT, 1.0e7)[0]
        close(pooled[b], want, rtol=1e-4, atol=1e-4)
    close(dead, rms(raw[:1], gamma)[0], rtol=1e-4, atol=1e-5)  # the spare slot's key: cell 0, normed


def test_qsa_block_scores_and_topk():
    n = 22
    raw, gamma, dead, pooled, max_cells = indexer_state(n, seed=80)
    n_bid, max_blocks = n // R, max_cells // R + 1
    q_idx = rnd(1, IDX_H, IDX_D, seed=81)
    steps = step_for(n - 1).to(DEV)
    scores = torch.full((1, max_blocks), float("nan"), device=DEV)
    ops.qsa_block_scores(pooled, dead, q_idx, steps, 1, max_blocks, QS, scores)
    want = torch.relu(pooled[:n_bid] @ q_idx[0].T).sum(-1)
    close(scores[0, :n_bid], want, rtol=1e-5, atol=1e-4)
    tail_key = ref_rope_neox(dead[None], torch.tensor([0]), N_ROT, 1.0e7)[0]  # the spare slot, rotated at 0
    tail_want = torch.relu(q_idx[0] @ tail_key).sum() + (1e9 if n % R else 0.0)
    close(scores[0, n_bid], tail_want, rtol=1e-6, atol=1e-3)

    width = min(n, TOPK + R - 1)
    ids = torch.full((1, width), -1, dtype=torch.int32, device=DEV)
    ops.qsa_block_topk(scores, steps, 1, max_blocks, width, QS, ids)
    cell_scores = scores[0, torch.clamp(torch.arange(n, device=DEV) // R, max=n_bid)].double().cpu()
    order = sorted(range(n), key=lambda j: (-cell_scores[j].item(), j))[:width]  # ties to the lowest index
    assert ids[0].tolist() == sorted(order)


# ---- batch B2: hyper-connection, PLE, shared expert, embeddings, grouped native experts ---------------------------
#
# Real Flash-Next tensors (STRATA_TEST_FLASHNEXT = shard 1 of the IQ2_XS GGUF). gguf-py cannot open that file (it has
# no ggml type 42 = Q2_0), so the header comes from the vendored reader and the bytes from a memmap; types gguf-py
# knows are dequantized by it, Q2_0 by the bound iq_dequant_f32 (itself checked against gguf-py on IQ2_S first).

FLASHNEXT = os.environ.get(
    "STRATA_TEST_FLASHNEXT",
    os.path.expanduser("~/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"))
N_EMBD, HC, HC_LR, N_FF = 2560, 4, 320, 640


@pytest.fixture(scope="module")
def fnx():
    import pathlib
    import sys

    import numpy as np

    if not os.path.exists(FLASHNEXT):
        pytest.skip("set STRATA_TEST_FLASHNEXT to shard 1 of the Flash-Next IQ2_XS GGUF")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "csrc/strata/tools"))
    from gguf_reader import GGUFFile

    f = GGUFFile(pathlib.Path(FLASHNEXT))
    by_name = {t.name: t for t in f.tensors}
    mm = np.memmap(FLASHNEXT, dtype=np.uint8, mode="r")

    class T:
        def info(self, name):
            return by_name[name]

        def raw(self, name, start=0, nbytes=None):
            t = by_name[name]
            n = t.expected_bytes() if nbytes is None else nbytes
            off = f.data_start + t.offset + start
            return torch.from_numpy(np.array(mm[off:off + n]))

        def bf16(self, name):
            return self.raw(name).view(torch.bfloat16).to(DEV)

        def f32(self, name):
            return self.raw(name).view(torch.float32).to(DEV)

    return T()


@pytest.fixture
def native_precision():
    # --native's switches (gr_native_mmvf, PLE value + post-ops, shared scalar gate); restored after the test
    ops.set_native_precision(True, False, True, True, True)
    yield
    ops.set_native_precision(False, False, False, False, False)


def gguf_deq(raw, type_id, rows, cols):
    gguf = pytest.importorskip("gguf")
    w = gguf.quants.dequantize(raw.numpy(), gguf.GGMLQuantizationType(type_id))
    return torch.from_numpy(w).float().reshape(rows, cols).to(DEV)


def hc_weights(fnx, half):
    p = f"blk.0.hc_{half}_"
    return (fnx.f32(p + "norm.weight"), fnx.bf16(p + "down.weight"), fnx.bf16(p + "up.weight"),
            fnx.bf16(p + "inject.weight"))


def ref_gr_read(R, w_norm, w_down, w_up, w_inject, eps=1e-6, bf16_act=False):
    """build_hc_mix from gr.hpp: per-stream RMSNorm, lo = silu((xn @ down.T) / hc), mixed = mean over streams of
    xn * sigmoid(lo @ up.T), inject = xn @ inject.T. bf16_act rounds xn and lo (the default activation contract)."""
    rd = (lambda v: v.bfloat16().float()) if bf16_act else (lambda v: v)
    Rs = R.reshape(HC, -1)
    xn = (Rs * torch.rsqrt(Rs.pow(2).mean(-1, keepdim=True) + eps)).reshape(-1) * w_norm
    lo = torch.nn.functional.silu((rd(xn) @ w_down.float().reshape(-1, xn.numel()).T) / HC)
    up = rd(lo) @ w_up.float().reshape(xn.numel(), -1).T
    mixed = (xn * torch.sigmoid(up)).reshape(HC, -1).mean(0)
    inject = rd(xn) @ w_inject.float().reshape(HC, -1).T if w_inject is not None else None
    return mixed, inject


def ref_gr_write(R, block_out, inject):
    w = 2 * torch.sigmoid(inject / HC)
    return (R.reshape(HC, -1) + block_out[None, :] * w[:, None]).reshape(-1)


@pytest.mark.parametrize("native", [False, True])
def test_gr_read_and_write(fnx, native):
    ops.set_native_precision(native, False, False, False, False)
    try:
        w_norm, w_down, w_up, w_inject = hc_weights(fnx, "attn")
        R = rnd(HC * N_EMBD, seed=80)
        ws = torch.empty(ops.gr_workspace_bytes(N_EMBD, HC, HC_LR), dtype=torch.uint8, device=DEV)
        mixed = torch.empty(N_EMBD, device=DEV)
        inject = torch.empty(HC, device=DEV)
        ops.gr_read(R, w_norm, w_down, w_up, w_inject, 1e-6, N_EMBD, HC, HC_LR, ws, mixed, inject)
        want_m, want_i = ref_gr_read(R, w_norm, w_down, w_up, w_inject, bf16_act=not native)
        close(mixed, want_m, rtol=2e-3, atol=2e-4)
        close(inject, want_i, rtol=2e-3, atol=2e-3)
        # the final mixer: no inject weight, inject left alone
        ops.gr_read(R, w_norm, w_down, w_up, None, 1e-6, N_EMBD, HC, HC_LR, ws, mixed, None)
        close(mixed, want_m, rtol=2e-3, atol=2e-4)
        bo = rnd(3, N_EMBD, seed=81)
        inj = rnd(3, HC, seed=82)
        R3 = rnd(3, HC * N_EMBD, seed=83)
        out = torch.empty_like(R3)
        ops.gr_write(R3, bo, inj, out, N_EMBD, HC, HC_LR, 3)
        for t in range(3):
            close(out[t], ref_gr_write(R3[t], bo[t], inj[t]))
        ops.gr_write(R3[0], bo[0], inj[0], R3[0], N_EMBD, HC, HC_LR, 1)  # in place
        close(R3[0], out[0])
    finally:
        ops.set_native_precision(False, False, False, False, False)


@pytest.mark.parametrize("n_tok", [1, 3])
@pytest.mark.parametrize("apply", [False, True])
def test_fused_gr_read(fnx, native_precision, n_tok, apply):
    assert ops.fused_gr_supported(N_EMBD, HC, HC_LR)
    assert ops.fused_gr_check() >= 0
    w_norm, w_down, w_up, w_inject = hc_weights(fnx, "ffn")
    R0 = rnd(n_tok, HC * N_EMBD, seed=84)
    bo, inj = rnd(n_tok, N_EMBD, seed=85), rnd(n_tok, HC, seed=86)
    R = R0.clone()
    lo, rs = torch.empty(n_tok, HC_LR, device=DEV), torch.empty(n_tok, HC, device=DEV)
    inject, mixed = torch.empty(n_tok, HC, device=DEV), torch.empty(n_tok, N_EMBD, device=DEV)
    xn = torch.empty(n_tok, HC * N_EMBD, device=DEV) if n_tok > 1 else None
    ops.fused_gr_read(R, w_norm, w_down, w_up, w_inject, 1e-6, apply, bo if apply else None,
                      inj if apply else None, lo, rs, inject, mixed, N_EMBD, HC, HC_LR, n_tok, xn)
    for t in range(n_tok):
        Rt = ref_gr_write(R0[t], bo[t], inj[t]) if apply else R0[t]
        close(R[t], Rt, rtol=1e-6, atol=1e-6)  # the pending write lands in R
        want_m, want_i = ref_gr_read(Rt, w_norm, w_down, w_up, w_inject)
        close(mixed[t], want_m, rtol=2e-3, atol=2e-4)
        close(inject[t], want_i, rtol=2e-3, atol=2e-3)
    with pytest.raises(RuntimeError, match="overlap"):  # inj_prev and inject_out must differ
        ops.fused_gr_read(R, w_norm, w_down, w_up, w_inject, 1e-6, True, bo, inject, lo, rs, inject, mixed, N_EMBD,
                          HC, HC_LR, n_tok, xn)


@pytest.mark.parametrize("n_embd,hc_lr", [(2560, 320), (2048, 256)])  # Flash-Next, Qwen4-35B-A3B
@pytest.mark.parametrize("n_tok", [1, 4])
def test_fused_gr_read_from_q8_0(n_embd, hc_lr, n_tok):
    """The read from the GGUF's Q8_0 bytes (down+inject as one blob, as Unsloth packs them) computes the hyper-connection
    mix of the values those bytes hold; the BF16 arguments are a deliberately wrong copy it must not read."""
    if not ops.fused_gr_supported(n_embd, HC, hc_lr):
        pytest.skip(f"no fused read built for n_embd {n_embd}")
    g = np.random.default_rng(7)
    d = HC * n_embd
    di_q8, di = _q8_0(g.standard_normal((hc_lr + HC, d)).astype(np.float32) * 0.02)
    up_q8, up = _q8_0(g.standard_normal((d, hc_lr)).astype(np.float32) * 0.1)
    w_norm = (1 + 0.1 * rnd(d, seed=87)).contiguous()
    w_down, w_inject = (torch.from_numpy(w).to(DEV) for w in (di[:hc_lr], di[hc_lr:]))
    w_up = torch.from_numpy(up).to(DEV)
    zeros = [torch.zeros(w.numel(), dtype=torch.bfloat16, device=DEV) for w in (w_down, w_up, w_inject)]
    R0 = rnd(n_tok, d, seed=88)
    bo, inj = rnd(n_tok, n_embd, seed=89), rnd(n_tok, HC, seed=90)
    R = R0.clone()
    lo, rs = torch.empty(n_tok, hc_lr, device=DEV), torch.empty(n_tok, HC, device=DEV)
    inject, mixed = torch.empty(n_tok, HC, device=DEV), torch.empty(n_tok, n_embd, device=DEV)
    xn = torch.empty(n_tok, d, device=DEV)
    ops.fused_gr_read(R, w_norm, *zeros, 1e-6, True, bo, inj, lo, rs, inject, mixed, n_embd, HC, hc_lr, n_tok, xn,
                      torch.from_numpy(di_q8).reshape(-1).to(DEV), torch.from_numpy(up_q8).reshape(-1).to(DEV))
    for t in range(n_tok):
        Rt = ref_gr_write(R0[t], bo[t], inj[t])
        close(R[t], Rt, rtol=1e-6, atol=1e-6)
        want_m, want_i = ref_gr_read(Rt, w_norm, w_down, w_up, w_inject)
        close(mixed[t], want_m, rtol=2e-3, atol=2e-4)
        close(inject[t], want_i, rtol=2e-3, atol=2e-3)


def grouped_norm(x, gamma, eps=1e-6):
    xs = x.reshape(HC, N_EMBD)
    return (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)).reshape(-1) * gamma


def test_ple_block_and_history(fnx, native_precision):
    HD, HIST, KERN = HC * N_EMBD, 9, 4
    p = "blk.1.ple_"
    key_w, value_w = fnx.bf16(p + "key.weight"), fnx.bf16(p + "value.weight")
    nk, nq, nc = fnx.f32(p + "norm_key.weight"), fnx.f32(p + "norm_query.weight"), fnx.f32(p + "norm_conv.weight")
    # this model trained norm_key ~= norm_query (0.08% apart): distinct gains so a swapped pointer shows
    nq = nq * (1.0 + rnd(nq.numel(), scale=0.5, seed=93).abs())
    nc = nc * (1.0 + rnd(nc.numel(), scale=0.5, seed=94).abs())
    conv_w = fnx.raw(p.replace("ple_", "ple_") + "conv1d.weight").view(torch.float16).to(DEV)
    emb, hidden = rnd(N_EMBD, scale=0.05, seed=90), rnd(HD, seed=91)
    hist = rnd(HIST * HD, seed=92)  # hist[row + HIST * channel]
    scratch = torch.empty(ops.ple_block_scratch_bytes(), dtype=torch.uint8, device=DEV)
    outs = {k: torch.empty(n, device=DEV) for k, n in
            (("normalized", HD), ("key", HD), ("value", N_EMBD), ("gate", HC), ("gated", HD), ("conv", HD))}
    result = torch.empty(HD, device=DEV)
    ops.ple_block(emb, hidden, hist, value_w, nk, nq, nc, conv_w, key_w, None, -1, None, scratch, result,
                  outs["normalized"], outs["key"], outs["value"], outs["gate"], outs["gated"], outs["conv"])
    # ple.hpp's formulas, stage by stage
    key = grouped_norm(emb @ key_w.float().reshape(HD, N_EMBD).T, nk)
    query = grouped_norm(hidden, nq)
    value = emb @ value_w.float().reshape(N_EMBD, N_EMBD).T
    s = (key * query).reshape(HC, N_EMBD).sum(-1) / math.sqrt(N_EMBD)
    gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6)))
    gated = (value[None, :] * gate[:, None]).reshape(-1)
    normalized = grouped_norm(gated, nc)
    padded = torch.cat([hist.reshape(HD, HIST).T, normalized[None, :]], 0)  # [HIST + 1, HD], oldest first
    kw = conv_w.float().reshape(HD, KERN)  # GGML-native kW[k + 4 * c]
    # tap k reads row HIST - (KERN-1-k) * dil of [history | new], dil = ngram size 3; the exported stage is post-SiLU
    conv = torch.nn.functional.silu(sum(kw[:, k] * padded[HIST - (KERN - 1 - k) * 3] for k in range(KERN)))
    want = hidden + gated + conv
    for name, ref in (("key", key), ("value", value), ("gate", gate), ("gated", gated), ("normalized", normalized),
                      ("conv", conv)):
        err = (outs[name] - ref).norm() / ref.norm()
        assert err < 1e-2, f"PLE stage {name}: relative error {err:.2e}"
    assert (result - want).norm() / want.norm() < 1e-2
    # history: drop the oldest row, append normalized as the newest
    h2 = hist.clone()
    ops.ple_history_advance(h2, outs["normalized"])
    hv, h2v = hist.reshape(HD, HIST), h2.reshape(HD, HIST)
    assert torch.equal(h2v[:, :-1], hv[:, 1:]) and torch.equal(h2v[:, -1], outs["normalized"])


def test_ngram_rows_structure():
    eos = 248044
    tok = torch.tensor([5, 5, 5, 11], dtype=torch.int32)
    prev = torch.tensor([[-1, -1], [3, 4], [9, 4], [eos, 4]], dtype=torch.int32)
    out = torch.empty(4, 16, dtype=torch.int32)
    ops.ngram_rows(tok, prev, out, 4)
    o = out.long()
    # head h's rows live in [offset_h, offset_h + vocab_h): vocab sizes are ~20,000,0xx each
    for h in range(16):
        assert (o[:, h] >= h * 20_000_000).all() and (o[:, h] < (h + 1) * 20_000_100).all(), h
    # bigram heads (0..7) see (prev[1], token); trigram heads (8..15) also prev[0]
    assert torch.equal(o[1, :8], o[2, :8]) and not torch.equal(o[1, 8:], o[2, 8:])
    # an EOS predecessor cuts the context like a missing one
    cut = torch.empty(1, 16, dtype=torch.int32)
    ops.ngram_rows(torch.tensor([11], dtype=torch.int32), torch.tensor([[-1, 4]], dtype=torch.int32), cut, 1)
    assert torch.equal(out[3], cut[0])
    again = torch.empty_like(out)
    ops.ngram_rows(tok, prev, again, 4)
    assert torch.equal(out, again)


@pytest.mark.parametrize("n_tok", [1, 3])
def test_shared_expert(fnx, native_precision, n_tok):
    names = [f"blk.0.ffn_{p}_shexp.weight" for p in ("gate", "up", "down")]
    infos = [fnx.info(n) for n in names]
    types = [i.type_id for i in infos]
    raws = [fnx.raw(n).to(DEV) for n in names]
    ws = [gguf_deq(fnx.raw(names[0]), types[0], N_FF, N_EMBD), gguf_deq(fnx.raw(names[1]), types[1], N_FF, N_EMBD),
          gguf_deq(fnx.raw(names[2]), types[2], N_EMBD, N_FF)]
    ginp = fnx.bf16("blk.0.ffn_gate_inp_shexp.weight")
    x = rnd(n_tok, N_EMBD, seed=95)
    q8 = torch.empty(max(ops.q8_1_bytes(N_EMBD, n_tok), ops.q8_1_bytes(N_FF, n_tok)), dtype=torch.uint8, device=DEV)
    gate, up = torch.empty(n_tok, N_FF, device=DEV), torch.empty(n_tok, N_FF, device=DEV)
    g, out = torch.empty(n_tok, device=DEV), torch.empty(n_tok, N_EMBD, device=DEV)
    ops.shared_expert(n_tok, x, None, types[0], raws[0], types[1], raws[1], types[2], raws[2], q8, ginp, gate, up, g,
                      out, N_EMBD, N_FF, None)
    h = torch.nn.functional.silu(x @ ws[0].T) * (x @ ws[1].T)
    want_g = torch.sigmoid(x @ ginp.float())
    want = (h @ ws[2].T) * want_g[:, None]
    close(g, x @ ginp.float(), rtol=1e-4, atol=1e-4)  # g is the raw gate logit; out carries the sigmoid
    err = (out - want).norm() / want.norm()
    assert err < 3e-2, f"shared expert ({[i.type_name for i in infos]}): relative error {err:.4f}"


def test_iq_embed_rows_and_dequant(fnx):
    t = fnx.info("token_embd.weight")
    row = ops.iq_row_bytes(t.type_id, N_EMBD)
    assert ops.embed_type_supported(t.type_id) and row * t.shape[1] == t.expected_bytes()
    n_rows = 64  # a slice of whole rows keeps the table small
    raw = fnx.raw("token_embd.weight", 0, n_rows * row)
    tokens = torch.tensor([0, 63, 5, 5, 17], dtype=torch.int32, device=DEV)
    out = torch.empty(5, N_EMBD, device=DEV)
    ops.iq_embed_rows(t.type_id, raw.to(DEV), tokens, 5, N_EMBD, out)
    table = gguf_deq(raw, t.type_id, n_rows, N_EMBD)
    close(out, table[tokens.long()], rtol=1e-6, atol=1e-6)
    deq = torch.empty(n_rows * N_EMBD, device=DEV)
    ops.iq_dequant_f32(t.type_id, raw.to(DEV), n_rows * N_EMBD, deq)
    close(deq.reshape(n_rows, N_EMBD), table, rtol=1e-6, atol=1e-6)


def expert_blob(fnx, layer, e, L):
    """One routed expert as the native blob [gate rows | up rows | down rows] cut from the GGUF's three stacks."""
    gu_row, d_row, up_off, down_off, total = L
    parts = []
    for proj, rows, row_b in (("gate", N_FF, gu_row), ("up", N_FF, gu_row), ("down", N_EMBD, d_row)):
        nb = rows * row_b
        parts.append(fnx.raw(f"blk.{layer}.ffn_{proj}_exps.weight", e * nb, nb))
    blob = torch.cat(parts)
    assert blob.numel() == total and parts[0].numel() == up_off and parts[0].numel() * 2 == down_off
    return blob


@pytest.mark.parametrize("layer", [0, 1])
def test_native_expert_grouped(fnx, layer):
    gu, d = fnx.info(f"blk.{layer}.ffn_gate_exps.weight").type_id, fnx.info(f"blk.{layer}.ffn_down_exps.weight").type_id
    assert ops.native_expert_supported(gu, d, N_EMBD, N_FF)
    L = ops.native_expert_layout(gu, d, N_EMBD, N_FF)
    experts = [40, 7, 300, 511, 128, 2]  # global ids; arena index = position here
    arena = torch.cat([expert_blob(fnx, layer, e, L) for e in experts]).to(DEV)
    n_tok, k = 3, 4
    ids = torch.tensor([0, 3, 1, 5, 3, 3, 2, 0, 4, 1, 5, 2], dtype=torch.int32, device=DEV)  # repeats share a group
    n = n_tok * k
    grp_ptr = torch.zeros(n, dtype=torch.int64, device=DEV)
    grp_start = torch.zeros(n + 1, dtype=torch.int32, device=DEV)
    counts = torch.zeros(2, dtype=torch.int32, device=DEV)
    ent_dst, ent_tok = torch.zeros(n, dtype=torch.int32, device=DEV), torch.zeros(n, dtype=torch.int32, device=DEV)
    ops.moe_group_resident(ids, n, k, arena, L[4], grp_ptr, grp_start, counts, ent_dst, ent_tok)
    assert counts.tolist() == [len(set(ids.tolist())), n]
    x = rnd(n_tok, N_EMBD, scale=0.5, seed=96)
    xq = torch.empty(ops.q8_1_bytes(N_EMBD, n_tok), dtype=torch.uint8, device=DEV)
    ops.quantize_q8_1(x, xq, N_EMBD, n_tok)
    scratch = torch.empty(ops.native_expert_scratch_bytes(n, N_FF), dtype=torch.uint8, device=DEV)
    out = torch.full((n, N_EMBD), float("nan"), device=DEV)
    ops.native_expert_grouped(gu, d, N_EMBD, N_FF, grp_ptr, grp_start, counts[:1], ent_dst, ent_tok, n, n, xq, n_tok,
                              scratch, out, n, 0)
    # reference: gate/up dequantized by gguf-py, the Q2_0 down by iq_dequant_f32 (checked against gguf-py on gate)
    for pos, e in enumerate(experts):
        blob = expert_blob(fnx, layer, e, L)
        wg = gguf_deq(blob[:L[2]], gu, N_FF, N_EMBD)
        wu = gguf_deq(blob[L[2]:L[3]], gu, N_FF, N_EMBD)
        chk = torch.empty(N_FF * N_EMBD, device=DEV)
        ops.iq_dequant_f32(gu, blob[:L[2]].to(DEV), N_FF * N_EMBD, chk)
        close(chk.reshape(N_FF, N_EMBD), wg, rtol=1e-6, atol=1e-6)
        wd = torch.empty(N_EMBD * N_FF, device=DEV)
        ops.iq_dequant_f32(d, blob[L[3]:].to(DEV), N_EMBD * N_FF, wd)
        wd = wd.reshape(N_EMBD, N_FF)
        for i in (ids == pos).nonzero().flatten().tolist():
            xt = x[i // k]
            want = wd @ (torch.nn.functional.silu(wg @ xt) * (wu @ xt))
            err = (out[i] - want).norm() / want.norm()
            assert err < 3e-2, f"layer {layer} expert {e} entry {i}: relative error {err:.4f}"




# ---- tetnic: the device-built expert plan (all-GPU decode window) ---------------------------------------------------


def _devplan_bufs(n):
    z = lambda dt: torch.zeros(n, dtype=dt, device=DEV)  # noqa: E731
    return dict(grp_ptr=z(torch.int64), grp_start=torch.zeros(n + 1, dtype=torch.int32, device=DEV),
                counts=torch.zeros(4, dtype=torch.int32, device=DEV), ent_dst=z(torch.int32), ent_tok=z(torch.int32),
                gather_src=z(torch.int64), gather_dst=z(torch.int64))


def _devplan(ids, k, slot_addr, host, blob, stage, skip_rank, b):
    n = ids.numel()
    ops.tetnic_moe_devplan(ids, n, k, slot_addr, host, blob, stage, n, skip_rank, b["grp_ptr"], b["grp_start"],
                           b["counts"], b["ent_dst"], b["ent_tok"], b["gather_src"], b["gather_dst"])
    ops.tetnic_expert_gather(b["gather_src"], b["gather_dst"], b["counts"], blob, n)


@pytest.mark.parametrize("skip_rank", [0, 2])
def test_tetnic_moe_devplan_plan_and_gather(skip_rank):
    """Groups in first-appearance order; resident experts point at their VRAM slot, the others at a staging slot
    filled from the pinned host arena; with skip_rank, a non-resident expert whose every entry ranks >= skip_rank is
    dropped (no group, no gather)."""
    n_expert, blob, k = 16, 4096, 4
    host = torch.randint(0, 256, (n_expert, blob), dtype=torch.uint8).pin_memory()
    resident = [1, 4, 9]
    vram = host[resident].to(DEV)
    slot_addr = torch.full((n_expert,), -1, dtype=torch.int64)
    for i, e in enumerate(resident):
        slot_addr[e] = vram[i].data_ptr()
    ids_l = [1, 3, 7, 4, 3, 9, 12, 7, 5, 1, 3, 12]  # 3 tokens x k = 4
    ids = torch.tensor(ids_l, dtype=torch.int32, device=DEV)
    n = len(ids_l)
    stage = torch.zeros(n, blob, dtype=torch.uint8, device=DEV)
    b = _devplan_bufs(n)
    _devplan(ids, k, slot_addr.to(DEV), host, blob, stage, skip_rank, b)
    torch.cuda.synchronize()
    order = list(dict.fromkeys(ids_l))
    min_rank = {e: min(i % k for i, x in enumerate(ids_l) if x == e) for e in order}
    kept = [e for e in order if e in resident or skip_rank <= 0 or min_rank[e] < skip_rank]
    staged = [e for e in kept if e not in resident]
    groups, entries, n_gather, dropped = b["counts"].tolist()
    assert (groups, n_gather, dropped) == (len(kept), len(staged), len(order) - len(kept))
    assert entries == sum(ids_l.count(e) for e in kept)
    starts = b["grp_start"][:groups + 1].tolist()
    dst, tok = b["ent_dst"].tolist(), b["ent_tok"].tolist()
    for g, e in enumerate(kept):
        rows = dst[starts[g]:starts[g + 1]]
        assert rows == [i for i, x in enumerate(ids_l) if x == e]
        assert tok[starts[g]:starts[g + 1]] == [i // k for i in rows]
        ptr = b["grp_ptr"][g].item()
        if e in resident:
            assert ptr == slot_addr[e].item()
        else:
            s = staged.index(e)
            assert ptr == stage[s].data_ptr() and b["gather_dst"][s].item() == ptr
            assert b["gather_src"][s].item() == host[e].data_ptr()
            assert torch.equal(stage[s].cpu(), host[e])


@pytest.mark.parametrize("layer", [0, 1])
def test_tetnic_moe_devplan_matches_resident_grouped(fnx, layer):
    """Half the experts staged from pinned host memory: native_expert_grouped's output is bitwise the all-resident
    plan's; with tail-skip the dropped experts' rows stay zero and the rest are unchanged."""
    gu, d = fnx.info(f"blk.{layer}.ffn_gate_exps.weight").type_id, fnx.info(f"blk.{layer}.ffn_down_exps.weight").type_id
    L = ops.native_expert_layout(gu, d, N_EMBD, N_FF)
    blob = L[4]
    experts = [40, 7, 300, 511, 128, 2]
    host = torch.cat([expert_blob(fnx, layer, e, L) for e in experts]).view(len(experts), blob).pin_memory()
    arena = host.to(DEV).view(-1)
    n_tok, k = 3, 4
    ids_l = [0, 3, 1, 5, 3, 3, 2, 0, 4, 1, 5, 2]
    ids = torch.tensor(ids_l, dtype=torch.int32, device=DEV)
    n = n_tok * k
    x = rnd(n_tok, N_EMBD, scale=0.5, seed=97)
    xq = torch.empty(ops.q8_1_bytes(N_EMBD, n_tok), dtype=torch.uint8, device=DEV)
    ops.quantize_q8_1(x, xq, N_EMBD, n_tok)
    scratch = torch.empty(ops.native_expert_scratch_bytes(n, N_FF), dtype=torch.uint8, device=DEV)

    def grouped(b):
        out = torch.zeros(n, N_EMBD, device=DEV)
        ops.native_expert_grouped(gu, d, N_EMBD, N_FF, b["grp_ptr"], b["grp_start"], b["counts"][:1], b["ent_dst"],
                                  b["ent_tok"], n, n, xq, n_tok, scratch, out, n, n)
        return out

    ref = _devplan_bufs(n)
    ops.moe_group_resident(ids, n, k, arena, blob, ref["grp_ptr"], ref["grp_start"], ref["counts"][:2],
                           ref["ent_dst"], ref["ent_tok"])
    want = grouped(ref)
    slot_addr = torch.full((len(experts),), -1, dtype=torch.int64)
    for i in (0, 2, 4):
        slot_addr[i] = arena.data_ptr() + i * blob
    stage = torch.empty(n, blob, dtype=torch.uint8, device=DEV)
    for skip_rank in (0, 2):
        b = _devplan_bufs(n)
        _devplan(ids, k, slot_addr.to(DEV), host, blob, stage, skip_rank, b)
        got = grouped(b)
        min_rank = {e: min(i % k for i, x in enumerate(ids_l) if x == e) for e in set(ids_l)}
        drop = {e for e in min_rank if slot_addr[e] < 0 and skip_rank > 0 and min_rank[e] >= skip_rank}
        assert b["counts"][3].item() == len(drop)
        for i, e in enumerate(ids_l):
            if e in drop:
                assert torch.count_nonzero(got[i]) == 0, f"skip {skip_rank}: dropped entry {i} written"
            else:
                assert torch.equal(got[i], want[i]), f"skip {skip_rank}: entry {i} differs"


# ---- batch C1: CPU experts (ggml-cpu native), the worker pool, the PLE table rows ----------------------------------


@pytest.fixture(scope="module")
def cpu_experts():
    if not ops.cpu_experts_available():
        pytest.skip("_strata_C built without the CPU experts (VLLM_STRATA_GGML_DIR)")


def cpu_expert_ref(fnx, layer, e, L, x):
    """down(silu(gate x) * up x) from dequantized weights (gate/up by gguf-py, the Q2_0 down by iq_dequant_f32)."""
    gu, d = fnx.info(f"blk.{layer}.ffn_gate_exps.weight").type_id, fnx.info(f"blk.{layer}.ffn_down_exps.weight").type_id
    blob = expert_blob(fnx, layer, e, L)
    wg = gguf_deq(blob[:L[2]], gu, N_FF, N_EMBD).cpu()
    wu = gguf_deq(blob[L[2]:L[3]], gu, N_FF, N_EMBD).cpu()
    wd = torch.empty(N_EMBD * N_FF, device=DEV)
    ops.iq_dequant_f32(d, blob[L[3]:].to(DEV), N_EMBD * N_FF, wd)
    wd = wd.reshape(N_EMBD, N_FF).cpu()
    return (torch.nn.functional.silu(x @ wg.T) * (x @ wu.T)) @ wd.T


@pytest.mark.parametrize("layer", [0, 1])
def test_native_expert_cpu(fnx, cpu_experts, layer):
    gu, d = fnx.info(f"blk.{layer}.ffn_gate_exps.weight").type_id, fnx.info(f"blk.{layer}.ffn_down_exps.weight").type_id
    L = ops.native_expert_layout(gu, d, N_EMBD, N_FF)
    fmt = ops.native_cpu_fmt(gu, d, N_EMBD, N_FF)
    assert fmt[4:] == [L[4], L[2], L[3]]  # the CPU and GPU agree on the blob layout
    x = rnd(3, N_EMBD, scale=0.5, seed=97).cpu()
    out = torch.empty(3, N_EMBD)
    blob = expert_blob(fnx, layer, 77, L)
    ops.native_expert_cpu(gu, d, N_EMBD, N_FF, blob, x, out, 3)
    want = cpu_expert_ref(fnx, layer, 77, L, x)
    err = (out - want).norm() / want.norm()
    assert err < 3e-2, f"layer {layer}: relative error {err:.4f}"
    one = torch.empty(1, N_EMBD)
    ops.native_expert_cpu(gu, d, N_EMBD, N_FF, blob, x[1:2].contiguous(), one, 1)
    # alone vs in a window of 3: ggml-cpu switches these i-quants to a multi-token kernel above native_gu_mt_min
    # tokens (another summation order), so equal to the last bits only, as in Strata
    close(one[0], out[1], rtol=1e-3, atol=1e-5)


def test_cpu_pool_matches_single_thread_bitwise(fnx, cpu_experts):
    layer = 0
    gu, d = fnx.info(f"blk.{layer}.ffn_gate_exps.weight").type_id, fnx.info(f"blk.{layer}.ffn_down_exps.weight").type_id
    L = ops.native_expert_layout(gu, d, N_EMBD, N_FF)
    experts = [3, 99, 256, 400, 511]
    arena = torch.cat([expert_blob(fnx, layer, e, L) for e in experts])
    n_tok = 4
    x = rnd(n_tok, N_EMBD, scale=0.5, seed=98).cpu()
    # job j: arena expert j for some tokens; outputs scattered to a permutation of rows
    toks = [[0, 1, 2, 3], [2], [1, 3], [0], [3, 0, 2]]
    rows = torch.randperm(sum(map(len, toks)), generator=torch.Generator().manual_seed(5)).tolist()
    job_tok = torch.full((5, 8), -1, dtype=torch.int32)
    job_dst = torch.full((5, 8), -1, dtype=torch.int32)
    k = 0
    for j, ts in enumerate(toks):
        for s, t in enumerate(ts):
            job_tok[j, s], job_dst[j, s] = t, rows[k]
            k += 1
    blob_off = torch.arange(5, dtype=torch.int64) * L[4]
    out = torch.full((k, N_EMBD), float("nan"))
    pool = ops.cpu_pool_create(2, False, True)  # 2 unpinned workers: stays off the cores a live Strata pins
    try:
        assert ops.cpu_pool_workers(pool) == 2
        ops.cpu_pool_run_native(pool, gu, d, N_EMBD, N_FF, arena, blob_off, job_tok, job_dst, x, out, 5, n_tok, k)
        k = 0
        for j, ts in enumerate(toks):
            ref = torch.empty(len(ts), N_EMBD)
            ops.native_expert_cpu(gu, d, N_EMBD, N_FF, arena[j * L[4]:(j + 1) * L[4]], x[ts].contiguous(), ref, len(ts))
            for s in range(len(ts)):
                assert torch.equal(out[rows[k]], ref[s]), f"job {j} token {ts[s]}"
                k += 1
        bad = job_dst.clone()
        bad[1, 0] = bad[0, 0]
        with pytest.raises(RuntimeError, match="written twice"):
            ops.cpu_pool_run_native(pool, gu, d, N_EMBD, N_FF, arena, blob_off, job_tok, bad, x, out, 5, n_tok, k)
        with pytest.raises(RuntimeError, match="outside the arena"):
            ops.cpu_pool_run_native(pool, gu, d, N_EMBD, N_FF, arena, blob_off + 1, job_tok, job_dst, x, out, 5,
                                    n_tok, k)
    finally:
        ops.cpu_pool_destroy(pool)
    with pytest.raises(RuntimeError, match="no CPU expert pool"):
        ops.cpu_pool_workers(pool)


def test_ple_table_rows(cpu_experts):
    import pathlib
    import sys

    import numpy as np

    shard2 = FLASHNEXT.replace("00001-of-00002", "00002-of-00002")
    if not os.path.exists(shard2):
        pytest.skip("needs shard 2 of the Flash-Next GGUF (the PLE table)")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "csrc/strata/tools"))
    from gguf_reader import GGUFFile

    f = GGUFFile(pathlib.Path(shard2))
    t = next(x for x in f.tensors if x.name == "per_layer_token_embd.weight")
    names = ["IQ4_NL", "Q5_0", "I8", "Q5_1", "Q8_0", "Q4_0", "BF16"]  # PleFormat order; F8_E4M3 is stored as I8
    fmt = names.index(t.type_name)
    rb = ops.ple_format_row_bytes(fmt)
    assert t.shape[0] == 160 and t.expected_bytes() == rb * t.shape[1]
    table = np.memmap(shard2, dtype=np.uint8, mode="r", offset=f.data_start + t.offset, shape=(t.shape[1], rb))
    idx = torch.empty(2, 16, dtype=torch.int32)
    ops.ngram_rows(torch.tensor([1234, 98765], dtype=torch.int32),
                   torch.tensor([[11, 22], [33, 44]], dtype=torch.int32), idx, 2)
    rows = torch.from_numpy(np.ascontiguousarray(table[idx.reshape(-1).long().numpy()]))
    out = torch.empty(32, 160)
    ops.ple_rows_dequant(fmt, 1.0, rows, out, 32)
    gguf = pytest.importorskip("gguf")
    want = torch.from_numpy(gguf.quants.dequantize(rows.numpy(), gguf.GGMLQuantizationType[t.type_name])).float()
    close(out, want.reshape(32, 160), rtol=1e-6, atol=1e-6)
    # sixteen rows of 160 are one token's 2560-wide n-gram embedding, head-slowest
    assert out.reshape(2, 16 * 160).shape[1] == N_EMBD


# ---- CPU expert pool ------------------------------------------------------------------------------------------

Q8_0 = 8  # ggml type id


def _q8_0(w):
    """rows [r, c] -> (bytes [r, c / 32 * 34], the dequantized rows)."""
    r, c = w.shape
    b = w.reshape(r, c // 32, 32)
    d = (np.abs(b).max(axis=2, keepdims=True) / 127.0).astype(np.float16)
    q = np.where(d.astype(np.float32) > 0, np.rint(b / np.maximum(d.astype(np.float32), 1e-30)), 0)
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.empty((r, c // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(r, c // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(r, -1), (q.astype(np.float32) * d.astype(np.float32)).reshape(r, c)


@pytest.mark.parametrize("workers", [1, 4])
def test_cpu_pool_layer_narrower_than_compile_time_maxima(workers):
    """CPU expert pool on a layer narrower than skc::H / skc::FF (Qwen4: n_embd 2048, n_ff 512 under 2560 / 640): every
    routed row matches a float64 reference and nothing is written past the window (the down phase used to spill
    H - n_embd floats into the next row: ~1e8 / NaN rows)."""
    if not hasattr(ops, "moe_dispatch"):
        pytest.skip("built without the CPU experts")

    n_embd, n_ff, n_exp, k, T = 2048, 512, 16, 8, 1
    R, cap = T * k, 64
    rng = np.random.default_rng(1222)
    blobs, deq = [], []
    for _ in range(n_exp):
        parts = [_q8_0(rng.standard_normal((n_ff, n_embd), dtype=np.float32) * 0.05),
                 _q8_0(rng.standard_normal((n_ff, n_embd), dtype=np.float32) * 0.05),
                 _q8_0(rng.standard_normal((n_embd, n_ff), dtype=np.float32) * 0.05)]
        blobs.append(np.concatenate([p[0].reshape(-1) for p in parts]))
        deq.append([p[1] for p in parts])
    blob = blobs[0].size
    arena = torch.from_numpy(np.concatenate(blobs)).contiguous()
    pin = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, pin_memory=True)  # noqa: E731
    ids = [9, 2, 14, 5, 11, 0, 7, 3]                     # unsorted: the pool sorts by expert, rows stay in place
    ids_host = pin(cap, dt=torch.int32)
    ids_host[:R] = torch.tensor(ids, dtype=torch.int32)
    x = rng.standard_normal(n_embd).astype(np.float32)
    x_host = pin(T, n_embd)
    x_host[0] = torch.from_numpy(x)
    parts_host = pin(cap, n_embd)
    parts_host.fill_(12345.0)                            # sentinel: rows past the window must keep it
    slot = torch.full((n_exp,), -1, dtype=torch.int64)   # nothing resident: every row is a CPU miss
    pool = ops.cpu_pool_create(workers, False, True)
    try:
        hits = ops.moe_dispatch(pool, Q8_0, Q8_0, n_embd, n_ff, ids_host, slot, arena, blob, x_host, parts_host, T,
                                k, pin(cap, dt=torch.int64), pin(3 * cap + 2, dt=torch.int32),
                                torch.zeros(cap, dtype=torch.int64, device=DEV),
                                torch.zeros(3 * cap + 2, dtype=torch.int32, device=DEV),
                                torch.empty(ops.q8_1_bytes(n_embd, T), dtype=torch.uint8, device=DEV),
                                torch.empty(ops.native_expert_scratch_bytes(cap, n_ff), dtype=torch.uint8, device=DEV),
                                torch.zeros(cap, n_embd, device=DEV), cap)
    finally:
        ops.cpu_pool_destroy(pool)
    assert hits == 0
    got = parts_host.numpy()
    for j, e in enumerate(ids):
        g, u, d = (m.astype(np.float64) for m in deq[e])
        gx, ux = g @ x, u @ x
        ref = d @ (gx / (1 + np.exp(-gx)) * ux)
        cos = float(got[j] @ ref / (np.linalg.norm(got[j]) * np.linalg.norm(ref)))
        assert np.isfinite(got[j]).all() and cos > 0.999, f"row {j} (expert {e}): cos {cos:.4f}"
        assert np.abs(got[j]).max() < 10 * np.abs(ref).max()
    assert (got[R:] == 12345.0).all(), "the pool wrote past the window's rows"
