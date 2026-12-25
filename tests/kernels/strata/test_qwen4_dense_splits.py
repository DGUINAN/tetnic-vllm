# SPDX-License-Identifier: Apache-2.0
"""CPU verification of FlashNextRunner._load_dense's packed-tensor splits, against the real UD-Q4_K_XL GGUF.

This is a hermetic, GPU-free test: it loads only the dense part of the model through the real loader + runner
code paths (no ops, no experts, no graph capture) and asserts, per Dense-Split item, that the packed GGUF
Q8_0 / Q5_K blobs are split into the kernel's flat/row keys exactly as llama.cpp's qwen4exp.cpp create_merged
orientations demand. Every reference is re-derived here from the memmap byte source of truth (fn.g.raw),
independent of the loader's own reshape bookkeeping, so a wrong half, a swapped boundary, or a flatened
transposition all fail loudly.

Ground truth (shard 00001, probed):
  blk.0.hc_attn_down_inject.weight  Q8_0  [8192,260]  -> 260 rows x 8192 elems = 256 down + 4 inject
  blk.40.hc_attn_down_inject.weight Q5_K  [8192,260]  -> same shape, K-quants only for blk 40
  blk.L.ssm_beta_alpha.weight       Q8_0  [2048,64]   -> first 32 cols beta, next 32 alpha (SSM_BETA_ALPHA_CAT)
  blk.L.attn_qkv_gate.weight        Q8_0  [2048,12288]-> 384 blocks/row: 256 qkv + 128 gate (raw, no dequant)
  blk.L.ssm_conv1d.weight           F32   [4,8192]    -> L=4, C=8192 = 2*ssm_inner
  qwen4exp.attention.recurrent_layers bool[41] (True=GDN recurrent, False=QSA full attention)
"""

import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_CUDA", "0")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
sys.path.insert(0, "/opt/tetnic-vllm")

import pytest
import torch

from vllm.models.qwen4_exp.strata.loader import FlashNextGGUF
from vllm.models.qwen4_exp.strata import runner as R

SHARD = "/opt/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


@pytest.fixture(scope="module")
def fn():
    return FlashNextGGUF(SHARD)


@pytest.fixture(scope="module")
def w(fn):
    """Run the REAL FlashNextRunner._load_dense on this machine (CPU) with no ops/experts/graphs, and return
    its weight map. Touches only fn/dev/w + module helpers + compiled regexes."""
    r = R.FlashNextRunner.__new__(R.FlashNextRunner)
    r.fn = fn
    r.dev = "cpu"
    r.w = {}
    r._load_dense()
    return r.w


# -- case (a): packing arithmetic pinned by the GGUF scalars detected -------------------------------

def test_a_conv_channels_and_gate_match_ssm_inner(fn):
    c = fn.config
    assert c.n_embd == 2048
    assert c.ssm_inner == 4096
    # conv kernel: [L, C] with C the channel dim
    conv = fn.g.info("blk.0.ssm_conv1d.weight")
    L, C = conv.shape
    assert L == c.ssm_conv_kernel == 4
    assert C == 2 * c.ssm_inner == 8192  # C `convolved`; `C == 2 * ssm_inner
    # qkv_gate packed width: qkv (8192) + gate (4096) == 12288 cols == 384 Q8_0 blocks * 32 elems
    qkv_gate = fn.g.info("blk.0.attn_qkv_gate.weight")
    assert int(qkv_gate.shape[-1]) == 12288
    assert int(qkv_gate.shape[-1]) // 32 == 384 == 256 + 128
    # the gate half is exactly ssm_inner wide
    assert 128 * 32 == c.ssm_inner == 4096
    # hc block geometry the split relies on (256 down rows + 4 inject rows = 260 blob rows)
    assert c.hc == 4
    assert c.hc_lr == 256


# -- case (b): attn_qkv_gate raw-byte split (no dequant) ---------------------------------------------

def test_b_attn_qkv_gate_byte_split(w, fn):
    name = "blk.0.attn_qkv_gate.weight"
    raw = fn.g.raw(name)
    b = raw.view(2048, 384, 34)
    # reference halves, re-derived from the byte source of truth (independent of loader bookkeeping)
    ref_qkv = b[:, :256, :].reshape(-1)
    ref_gate = b[:, 256:, :].reshape(-1)
    # the loader stores the halves under (type_id=8 Q8_0, raw uint8) tuples
    got_qkv = w["blk.0.attn_qkv.weight"][1]
    got_gate = w["blk.0.attn_gate.weight"][1]
    assert w["blk.0.attn_qkv.weight"][0] == 8 and w["blk.0.attn_gate.weight"][0] == 8
    assert got_qkv.dtype == torch.uint8 and got_gate.dtype == torch.uint8
    assert got_qkv.shape == ref_qkv.shape == (2048 * 256 * 34,)
    assert got_gate.shape == ref_gate.shape == (2048 * 128 * 34,)
    assert torch.equal(got_qkv, ref_qkv), "qkv half must be the first 256 Q8_0 blocks of the packed row"
    assert torch.equal(got_gate, ref_gate), "gate half must be the last 128 Q8_0 blocks of the packed row"
    # halves dequantize to finite bf16 (catches a misaligned block boundary)
    q = R._q8_0_to_bf16(got_qkv)
    assert torch.isfinite(q).all()
    g = R._q8_0_to_bf16(got_gate)
    assert torch.isfinite(g).all()


# -- case (c): ssm_beta_alpha column split -----------------------------------------------------------

def test_c_ssm_beta_alpha_column_split(w, fn):
    name = "blk.0.ssm_beta_alpha.weight"
    raw = fn.g.raw(name)
    # independent reference dequant: generic block dequantizer, viewed to [n_embd, 2*hv]
    m = R._q8_0_to_bf16(raw).view(2048, 64)
    ref_beta = m[:, :32].reshape(-1)
    ref_alpha = m[:, 32:].reshape(-1)
    beta = w["blk.0.ssm_beta.weight"]
    alpha = w["blk.0.ssm_alpha.weight"]
    assert beta.dtype == torch.bfloat16 and alpha.dtype == torch.bfloat16
    assert beta.shape == ref_beta.shape == (2048 * 32,)
    assert alpha.shape == ref_alpha.shape == (2048 * 32,)
    assert torch.equal(beta, ref_beta), "beta must be cols 0-31 (first hv) of the packed [n_embd, 2*hv]"
    assert torch.equal(alpha, ref_alpha), "alpha must be cols 32-63 (last hv) of the packed [n_embd, 2*hv]"


# -- case (d): hyper-connection down+inject row split (Q8_0 blk 0 + Q5_K blk 40) ----------------------

@pytest.mark.parametrize("L,quant", [(0, "Q8_0"), (40, "Q5_K")])
def test_d_hc_down_inject_row_split(w, fn, L, quant):
    name = f"blk.{L}.hc_attn_down_inject.weight"
    raw = fn.g.raw(name)
    blob = raw.reshape(-1)
    # packed bytes per 8192-elem row (GGUF: Q8_0 34 B/32 elems -> 8704 B; Q5_K 176 B/256-elem k-block -> 5632 B)
    bytes_per_row = 8704 if quant == "Q8_0" else 5632
    assert blob.numel() == 260 * bytes_per_row, \
        f"{name}: expect a (256 down + 4 inject) blob of {bytes_per_row}-byte rows, got {blob.numel()} bytes"
    # reference dequant via the generic row helpers (independent of the loader's split order)
    if quant == "Q8_0":
        ref = R._q8_0_rows_to_bf16(raw)
    else:
        ref = R._q5_k_rows_to_bf16(raw)
    assert ref.shape == (260, 8192) and ref.dtype == torch.bfloat16
    ref = ref if ref.dim() == 2 else ref.view(260, 8192)
    base = f"blk.{L}.hc_attn_"
    down = w[base + "down.weight"]
    inject = w[base + "inject.weight"]
    assert down.dtype == torch.bfloat16 and inject.dtype == torch.bfloat16
    assert torch.equal(down, ref[:256].reshape(-1).contiguous()), \
        "down must be the first 256 rows of the dequantized blob"
    assert torch.equal(inject, ref[256:].reshape(-1).contiguous()), \
        "inject must be the last 4 rows of the dequantized blob"
    assert down.numel() == 256 * 8192 and inject.numel() == 4 * 8192


# -- case (e): config.is_attention matches the model's own recurring-layer mask -----------------------

def test_e_is_attention_matches_gguf_recurrent_mask(w, fn):
    c = fn.config
    mask = [bool(x) for x in fn.g.metadata["qwen4exp.attention.recurrent_layers"]]
    assert c.n_layer == 41
    assert len(mask) == 41
    # mask semantics: True = GDN (recurrent), False = QSA (full attention); is_attention inverts it
    gdn = [i for i in range(41) if mask[i]]
    qsa = [i for i in range(41) if not mask[i]]
    assert len(gdn) == 30 and len(qsa) == 11
    assert set(qsa) == {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40}
    for layer in range(41):
        assert c.is_attention(layer) == (not mask[layer]), \
            f"layer {layer}: is_attention={c.is_attention(layer)} but recurring-mask says " \
            f"{'QSA' if not mask[layer] else 'GDN'}"
    # the packed qkv_gate / ssm_beta_alpha tensors exist exactly on the GDN (recurrent) layers
    gdn_set = set(gdn)
    for layer in range(41):
        has_qkv_gate = f"blk.{layer}.attn_qkv_gate.weight" in fn.g.tensors
        has_beta = f"blk.{layer}.ssm_beta_alpha.weight" in fn.g.tensors
        assert has_qkv_gate == has_beta == (layer in gdn_set), \
            f"layer {layer}: packed GDN tensors present={has_qkv_gate}/{has_beta} but recurring-layer={layer in gdn_set}"
