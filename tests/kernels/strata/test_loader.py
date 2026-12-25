# SPDX-License-Identifier: Apache-2.0
"""The Flash-Next GGUF loader (vllm/models/qwen4_exp/strata) against Strata's own artifacts: its native pack
(index.txt + dense.bin: every dense tensor must be byte-identical), its native_experts.txt (per-layer expert types
and blob sizes), and the bound kernels' layout functions. Needs the IQ2_XS GGUF (STRATA_TEST_FLASHNEXT) and,
for the pack checks, the pack directory (STRATA_TEST_PACK).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

FLASHNEXT = os.environ.get(
    "STRATA_TEST_FLASHNEXT",
    os.path.expanduser("~/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"))
PACK = Path(os.environ.get("STRATA_TEST_PACK", os.path.expanduser("~/Strata-data/packs/iq2_xs")))

pytestmark = pytest.mark.skipif(not os.path.exists(FLASHNEXT), reason="needs the Flash-Next IQ2_XS GGUF")


@pytest.fixture(scope="module")
def fn():
    from vllm.models.qwen4_exp.strata import FlashNextGGUF

    return FlashNextGGUF(FLASHNEXT)


def test_config_and_index(fn):
    c = fn.config
    assert (c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.head_dim) == (48, 2560, 24, 2, 256)
    assert (c.n_expert, c.n_expert_used, c.n_ff, c.hc, c.hc_lr, c.ple_dim) == (512, 10, 640, 4, 320, 160)
    assert c.vocab == 248320 and len(c.compress_ratios) == c.n_layer
    # GDN layers carry ssm_* tensors, attention layers do not; the compress ratios mark the same layers
    for layer in range(c.n_layer):
        has_ssm = f"blk.{layer}.ssm_a" in fn.g.tensors
        assert has_ssm != c.is_attention(layer), layer
        assert (c.compress_ratios[layer] != 0) == c.is_attention(layer), layer
    # tensors are disjoint and inside their shards
    for shard, path in enumerate(fn.g.paths):
        spans = sorted((t.offset, t.offset + t.nbytes, t.name) for t in fn.g.tensors.values() if t.shard == shard)
        assert spans[-1][1] <= path.stat().st_size
        for (a0, a1, an), (b0, _, bn) in zip(spans, spans[1:]):
            assert a1 <= b0, f"{an} overlaps {bn}"


def _pack_index():
    rows = {}
    for line in (PACK / "index.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        rows[f[0]] = (int(f[3]), int(f[4]))  # (offset, bytes) in dense.bin; 0 bytes = read from the GGUF
    return rows


@pytest.mark.skipif(not (PACK / "index.txt").exists(), reason="needs the Strata pack (STRATA_TEST_PACK)")
def test_dense_tensors_match_the_strata_pack_bytes(fn):
    rows = _pack_index()
    dense = set(fn.dense_names())
    assert set(rows) <= dense, f"pack tensors the loader does not keep: {sorted(set(rows) - dense)[:5]}"
    pack = np.memmap(PACK / "dense.bin", dtype=np.uint8, mode="r")
    compared = 0
    for name, (off, n) in rows.items():
        if n == 0:
            continue
        ours = fn.g.raw(name).numpy()
        assert ours.size == n and np.array_equal(ours, pack[off:off + n]), name
        compared += 1
    assert compared > 500, compared
    # the rest of the dense set is what the pack also leaves in the GGUF (quantized projections, head, embeddings)
    assert fn.dense_bytes() > 0


@pytest.mark.skipif(not (PACK / "native_experts.txt").exists(), reason="needs the Strata pack (STRATA_TEST_PACK)")
def test_expert_layout_matches_native_experts_txt(fn):
    for line in (PACK / "native_experts.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        layer, gu, d, blob = int(f[0]), int(f[1]), int(f[2]), int(f[4])
        assert fn.expert_layout(layer)[:3] == (gu, d, blob), layer


def test_expert_arena_is_the_native_blob_layout(fn):
    try:
        import vllm._strata_C  # noqa: F401
    except ImportError:
        pytest.skip("vllm._strata_C not built")
    ops = torch.ops._strata_C
    layer, experts = 0, [5, 300, 511]
    a = fn.expert_arena(layer, experts, pin=False)
    gu_row, d_row, up_off, down_off, blob = ops.native_expert_layout(a.gu_type, a.d_type, 2560, 640)
    assert (a.blob, a.up_off, a.down_off) == (blob, up_off, down_off)
    p = f"blk.{layer}.ffn_"
    for i, e in enumerate(experts):
        for role, off, n in (("gate", 0, up_off), ("up", up_off, up_off), ("down", down_off, blob - down_off)):
            want = fn.g.raw(p + role + "_exps.weight", e * n, n)
            assert torch.equal(a.data[i, off:off + n], want), (e, role)


def test_ple_table_view(fn):
    fmt, rows = fn.ple_table()
    assert rows.shape == (320001536, 90) and fmt == 0  # IQ4_NL, 160 values a row
    t = fn.g.info("per_layer_token_embd.weight")
    assert rows.base is not None and rows.nbytes == t.nbytes
