# SPDX-License-Identifier: Apache-2.0
"""TieredExpertStore (vllm/models/strata_moe) on one real Flash-Next layer: the GPU + CPU split must give the same
routed parts as all-on-the-CPU (the grouped GPU kernel and the CPU pool agree to rounding), for windows of 1..8 tokens,
and the heat policy must admit hot misses and publish them only once copied. Small VRAM use (a few dozen slots)."""

import os

import numpy as np
import pytest
import torch

FLASHNEXT = os.environ.get(
    "STRATA_TEST_FLASHNEXT",
    os.path.expanduser("~/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"))
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.path.exists(FLASHNEXT)),
                                reason="needs CUDA and the Flash-Next IQ2_XS GGUF")
LAYER = 3


@pytest.fixture(scope="module")
def setup():
    import vllm._strata_C  # noqa: F401
    from vllm.models.qwen4_exp.strata.loader import FlashNextGGUF

    ops = torch.ops._strata_C
    if not ops.cpu_experts_available():
        pytest.skip("_strata_C built without the CPU experts")
    fn = FlashNextGGUF(FLASHNEXT)
    c = fn.config
    arena = fn.expert_arena(LAYER)
    return ops, c, arena


def _store(ops, c, arena, slots, policy=None):
    from vllm.models.strata_moe import HeatPolicy, TieredExpertStore

    ranking = [(0, e) for e in range(0, c.n_expert, 3)]  # every third expert resident (as layer 0 of a 1-layer store)
    return TieredExpertStore(ops, [arena], c.n_embd, c.n_ff, c.n_expert, c.n_expert_used, 8, "cuda",
                             vram_slots=slots, start_ranking=ranking, policy=policy or HeatPolicy(swaps=0))


@pytest.mark.parametrize("T", [1, 3, 8])
def test_split_matches_cpu(setup, T):
    ops, c, arena = setup
    k = c.n_expert_used
    g = torch.Generator(device="cuda").manual_seed(T)
    x = torch.randn(T, c.n_embd, generator=g, device="cuda") * 0.5
    res = torch.arange(0, c.n_expert, 3, device="cuda")[:60]  # the 60 resident experts
    non = torch.tensor([e for e in range(c.n_expert) if e % 3], device="cuda")
    rows = []
    for _ in range(T):  # half resident, half not, in random order
        r = torch.cat([res[torch.randperm(60, generator=g, device="cuda")[:k // 2]],
                       non[torch.randperm(non.numel(), generator=g, device="cuda")[:k - k // 2]]])
        rows.append(r[torch.randperm(k, generator=g, device="cuda")])
    ids = torch.stack(rows).int().view(-1)
    out = {}
    for slots in (0, 60):
        st = _store(ops, c, arena, slots)
        st.prepare(x, T)
        hits = st.dispatch(0, ids, x, T)
        out[slots] = st.parts(T)[:T * k].clone()
        torch.cuda.synchronize()
        if slots:
            resident = np.isin(ids.cpu().numpy(), np.arange(0, c.n_expert, 3)[:60])
            assert hits == int(resident.sum()) > 0
        st.close()
    torch.testing.assert_close(out[60], out[0], rtol=2e-2, atol=2e-3)


def test_heat_admits_and_publishes(setup):
    from vllm.models.strata_moe import HeatPolicy

    ops, c, arena = setup
    k = c.n_expert_used
    st = _store(ops, c, arena, 30, HeatPolicy(swaps=4, decay=0.7, decay_every=4))
    hot = torch.tensor([1, 2, 4, 5, 7, 8, 10, 11, 13, 14], dtype=torch.int32, device="cuda")  # none of them resident
    x = torch.randn(1, c.n_embd, device="cuda")
    assert (st.slot[0, hot.cpu().numpy()] < 0).all()
    for _ in range(6):
        st.prepare(x, 1)
        st.dispatch(0, hot, x, 1)
        st.parts(1)
        st.end_window()
        torch.cuda.synchronize()
    st.end_window()  # publishes the last finished copies
    now = st.slot[0, hot.cpu().numpy()] >= 0
    assert st.swaps_done >= 4 and now.sum() >= 4
    # a published slot holds the expert's bytes
    e = int(hot.cpu().numpy()[np.flatnonzero(now)[0]])
    i = int(np.flatnonzero(st.slot_owner == e)[0])
    assert torch.equal(st.row(i)[:arena.blob].cpu(), arena.data[e])
    assert k == 10
    st.close()


def test_lend_restore(setup):
    """Lent segments leave the cache (their experts unpublished); restore() refills them with the hottest
    non-residents and publishes them with their bytes."""
    import vllm.models.strata_moe.expert_store as es

    ops, c, arena = setup
    old = es.SEGMENT
    es.SEGMENT = 16
    try:
        st = _store(ops, c, arena, 48)
        assert len(st.segs) == 3
        lent_owner = [int(o) for o in st.slot_owner[32:48]]
        freed = st.lend(1)
        assert freed == 16 * st.max_blob and st.segs[2] is None
        assert all(st.slot[0, o] < 0 for o in lent_owner)
        st.heat[200] = 5.0  # a hot non-resident: restore must take it
        st.restore()
        assert st.segs[2] is not None and st.lent == 0
        assert st.slot[0, 200] >= 0
        i = int(st.slot_index[0, 200])
        assert torch.equal(st.row(i)[:arena.blob].cpu(), arena.data[200])
        st.close()
    finally:
        es.SEGMENT = old
