# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA indexer ops on x86 CPUs without AMX: group compression, block scoring,
top-k selection.

tetnic 2026-12-23: `qsa_compress_groups_cpu`, `paged_mqa_logits_cpu` and
`topk_transform_512_cpu` must exist on every x86 tier that has AVX2 + FMA
(Haswell Xeons, Zen), not only on AVX-512 BF16 / AMX hosts. These tests call
the ops through the same Python entry points the Qwen4Exp CPU indexer uses
(`vllm.models.qwen4_exp.cpu.ops.qsa`) and compare against pure-PyTorch
references. They do not skip when an op is missing: an AVX2 host without the
ops is the regression they guard.

Tolerances are those of the AMX parity tests in
tests/kernels/test_qwen4_exp_cpu_kernels.py:
  - pooled keys: `torch.testing.assert_close` defaults for BF16, and here
    additionally bit-equal to the sequential FP32 reference;
  - indexer logits: rtol = atol = 1e-3;
  - selected blocks: exact.
"""

import math

import pytest
import torch

from vllm import _cpu_ops as cpu_ops
from vllm.models.qwen4_exp.cpu.ops.qsa import (
    qsa_compress_groups_with_ratio,
    qsa_select_paged_blocks,
    qsa_store_cache_rows,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cpu()
        and current_platform.get_cpu_architecture() == CpuArchEnum.X86
        and torch.cpu._is_avx2_supported()
    ),
    reason="QSA CPU kernels need an x86 CPU platform with AVX2",
)

LOGITS_RTOL = LOGITS_ATOL = 1e-3


def test_qsa_indexer_ops_registered_on_avx2_host() -> None:
    assert hasattr(torch.ops._C, "qsa_compress_groups_cpu")
    assert hasattr(torch.ops._C, "paged_mqa_logits_cpu")
    assert hasattr(torch.ops._C, "topk_transform_512_cpu")


# --------------------------------------------------------------------------
# qsa_compress_groups_cpu
# --------------------------------------------------------------------------


def _pool_sequential(rows: list[torch.Tensor], ratio: int) -> torch.Tensor:
    """FP32 sum in the given order, times FP32(1/ratio), rounded to BF16."""
    acc = torch.zeros_like(rows[0], dtype=torch.float32)
    for row in rows:
        acc = acc + row.float()
    inv = torch.tensor(1.0 / ratio, dtype=torch.float32)
    return (acc * inv).bfloat16()


def _compress_reference(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor | None,
    state_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    ratio: int,
    rope_cache: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_rows = raw_keys.shape[0]
    num_reqs = query_start_loc.shape[0] - 1
    ring = state_cache.shape[1]
    head_dim = raw_keys.shape[2]
    pooled, first, slots = [], [], []
    for r in range(num_rows):
        slot = int(compressed_slots[r])
        req = int(token_to_req[r])
        if slot < 0 or req < 0 or req >= num_reqs:
            continue
        q_start, q_end = int(query_start_loc[req]), int(query_start_loc[req + 1])
        end_pos = int(logical_positions[r])
        if not (q_start <= r < q_end) or end_pos < ratio - 1:
            continue
        chunk_start = end_pos - (r - q_start)
        blk = int(block_table[req, 0])
        has_state = 0 <= blk < state_cache.shape[0]
        rows = []
        for pos in range(end_pos - ratio + 1, end_pos + 1):
            if pos >= chunk_start:
                rows.append(raw_keys[q_start + pos - chunk_start, 0])
            elif has_state:
                rows.append(state_cache[blk, pos % ring, 0])
        if rows:
            pooled.append(_pool_sequential(rows, ratio))
        else:
            pooled.append(torch.zeros(head_dim, dtype=torch.bfloat16))
        first_pos = end_pos - ratio + 1
        if rope_cache is None:
            first.append(torch.tensor([first_pos] * 3, dtype=torch.int64))
        elif first_pos >= chunk_start:
            assert raw_positions is not None
            first.append(raw_positions[q_start + first_pos - chunk_start, 0])
        elif has_state:
            first.append(rope_cache[blk, first_pos % ring, 0])
        else:
            first.append(torch.zeros(3, dtype=torch.int64))
        slots.append(slot)
    if not slots:
        return (
            torch.empty(0, 1, head_dim, dtype=torch.bfloat16),
            torch.empty(0, 3, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
        )
    return (
        torch.stack(pooled).unsqueeze(1),
        torch.stack(first),
        torch.tensor(slots, dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("use_rope_cache", "head_dim"),
    [(False, 4), (True, 128)],
    ids=["1d-d4", "mrope-d128-packed"],
)
def test_qsa_cpu_streaming_compression_and_cache_store(
    use_rope_cache: bool,
    head_dim: int,
) -> None:
    """The AMX-gated test of the same name, run on the AVX2 kernels."""
    torch.manual_seed(3 + head_dim)
    ring_capacity = 8 if use_rope_cache else 4
    raw_keys = torch.randn(6, 1, head_dim, dtype=torch.bfloat16)
    if use_rope_cache:
        # Mirror QSARawKeyCache packed layout (non-contiguous stride(1)).
        packed = torch.zeros(1, ring_capacity, 1, head_dim * 2 + 24, dtype=torch.uint8)
        state_cache = packed[..., : head_dim * 2].view(torch.bfloat16)
        rope_cache = packed[..., head_dim * 2 :].view(torch.int64)
        assert state_cache.stride(1) == head_dim + 12
        assert rope_cache.stride(1) == head_dim // 4 + 3
        rope_cache[0, 0, 0] = torch.tensor([10, 20, 30], dtype=torch.int64)
        rope_cache[0, 1, 0] = torch.tensor([11, 21, 31], dtype=torch.int64)
        raw_positions: torch.Tensor | None = (
            torch.stack(
                [torch.arange(12, 18), torch.arange(22, 28), torch.arange(32, 38)],
                dim=1,
            )
            .to(torch.int64)
            .unsqueeze(1)
            .contiguous()
        )
    else:
        state_cache = torch.zeros(1, ring_capacity, 1, head_dim, dtype=torch.bfloat16)
        rope_cache = None
        raw_positions = None
    state_cache[0, 0, 0] = -2
    state_cache[0, 1, 0] = -1

    block_table = torch.tensor([[0]], dtype=torch.int32)
    token_to_req = torch.zeros(6, dtype=torch.int32)
    query_start_loc = torch.tensor([0, 6], dtype=torch.int32)
    logical_positions = torch.arange(2, 8, dtype=torch.int64)

    # Empty completion case (all -1 compressed slots).
    empty_pooled, empty_pos, empty_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        torch.full((6,), -1, dtype=torch.int64),
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert empty_pooled.shape == (0, 1, head_dim)
    assert empty_pos.shape == (0, 3)
    assert empty_slots.shape == (0,)

    compressed_slots = torch.full((6,), -1, dtype=torch.int64)
    compressed_slots[[1, 5]] = torch.tensor([0, 1])
    pooled, first_positions, out_slots = qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    assert out_slots.tolist() == [0, 1]
    assert pooled.shape == (2, 1, head_dim)
    assert pooled.dtype == torch.bfloat16
    assert first_positions.shape == (2, 3)

    expected_first = (
        torch.stack(
            (state_cache[0, 0, 0], state_cache[0, 1, 0], raw_keys[0, 0], raw_keys[1, 0])
        )
        .float()
        .mean(0)
    )
    torch.testing.assert_close(pooled[0, 0], expected_first.bfloat16())
    torch.testing.assert_close(
        pooled[1, 0], raw_keys[2:6, 0].float().mean(0).bfloat16()
    )

    if use_rope_cache:
        assert rope_cache is not None and raw_positions is not None
        assert first_positions[0].tolist() == [10, 20, 30]
        assert first_positions[1].tolist() == [14, 24, 34]
        slots = torch.arange(2, 8, dtype=torch.int64)
        qsa_store_cache_rows(state_cache, slots, raw_keys)
        qsa_store_cache_rows(rope_cache, slots, raw_positions)
        torch.testing.assert_close(state_cache[0, 2, 0], raw_keys[0, 0])
        torch.testing.assert_close(state_cache[0, 7, 0], raw_keys[5, 0])
        assert rope_cache[0, 2, 0].tolist() == [12, 22, 32]
        assert rope_cache[0, 7, 0].tolist() == [17, 27, 37]

        # Parallel paths (num_valid > 64).
        n_par = 320
        rk_par = torch.randn(n_par, 1, head_dim, dtype=torch.bfloat16)
        c_slots = torch.full((n_par,), -1, dtype=torch.int64)
        c_slots[3::4] = torch.arange(n_par // 4, dtype=torch.int64)
        p_par, fp_par, s_par = qsa_compress_groups_with_ratio(
            rk_par,
            None,
            torch.zeros(1, 4, 1, head_dim, dtype=torch.bfloat16),
            block_table,
            torch.zeros(n_par, dtype=torch.int32),
            torch.tensor([0, n_par], dtype=torch.int32),
            torch.arange(n_par, dtype=torch.int64),
            c_slots,
            compress_ratio=4,
            rope_cache=None,
        )
        assert s_par.tolist() == list(range(n_par // 4))
        assert fp_par[:, 0].tolist() == list(range(0, n_par, 4))
        expected_par = rk_par.view(n_par // 4, 4, head_dim).float().mean(1).bfloat16()
        torch.testing.assert_close(p_par[:, 0], expected_par)
    else:
        assert first_positions[:, 0].tolist() == [0, 4]


@pytest.mark.parametrize("ratio", [4, 2, 8], ids=lambda r: f"ratio{r}")
@pytest.mark.parametrize("head_dim", [128, 20], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
def test_qsa_compress_groups_cpu_matches_reference(
    ratio: int, head_dim: int, idx_dtype: torch.dtype
) -> None:
    """Three requests in one batch: one continuing from the ring (state cache),
    one starting at position 0, one whose state block is missing; a row of an
    invalid request; with RoPE position rows. head_dim 20 runs the scalar tail.
    Bit-equal to the sequential FP32 reference."""
    torch.manual_seed(100 * ratio + head_dim)
    ring = 2 * ratio
    lens = [3 * ratio + 1, 2 * ratio, ratio + 3]
    starts = [5 * ratio + 2, 0, 7]  # logical position of each request's first row
    num_rows = sum(lens) + 1  # one trailing row of an invalid request
    raw_keys = torch.randn(num_rows, 1, head_dim, dtype=torch.bfloat16)
    state_cache = torch.randn(3, ring, 1, head_dim, dtype=torch.bfloat16)
    rope_cache = torch.randint(0, 1000, (3, ring, 1, 3), dtype=torch.int64)
    raw_positions = torch.randint(0, 1000, (num_rows, 1, 3), dtype=torch.int64)
    # request 0 -> state block 2, request 1 -> block 0, request 2 -> no block
    block_table = torch.tensor([[2], [0], [-1]], dtype=idx_dtype)
    token_to_req = torch.tensor(
        [0] * lens[0] + [1] * lens[1] + [2] * lens[2] + [-1], dtype=idx_dtype
    )
    bounds = [0, lens[0], lens[0] + lens[1], sum(lens)]
    query_start_loc = torch.tensor(bounds, dtype=idx_dtype)
    logical_positions = torch.cat(
        [torch.arange(s, s + n) for s, n in zip(starts, lens)] + [torch.tensor([3])]
    ).to(idx_dtype)
    # A compressed slot on every row that ends a group.
    ends_group = (logical_positions.long() + 1) % ratio == 0
    compressed_slots = torch.where(
        ends_group, logical_positions.long() // ratio + 1000, -1
    ).to(idx_dtype)
    assert int(ends_group.sum()) >= 5

    args = (
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        ratio,
        rope_cache,
    )
    pooled, first_positions, out_slots = qsa_compress_groups_with_ratio(*args)
    ref_pooled, ref_first, ref_slots = _compress_reference(*args)
    assert out_slots.dtype == torch.int64 and first_positions.dtype == torch.int64
    assert out_slots.tolist() == ref_slots.tolist()
    assert first_positions.tolist() == ref_first.tolist()
    assert pooled.shape == ref_pooled.shape
    torch.testing.assert_close(pooled, ref_pooled)
    assert torch.equal(pooled.view(torch.int16), ref_pooled.view(torch.int16))


# --------------------------------------------------------------------------
# topk_transform_512_cpu
# --------------------------------------------------------------------------


def test_topk_raw_mode_keeps_lowest_indices_among_cutoff_ties() -> None:
    """Rows longer than the top-k width go through the heap; tied scores at the
    cutoff keep the lowest block indices, even after a later larger score
    evicts one of them."""
    scores = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]])
    seq_lens = torch.tensor([scores.shape[1]], dtype=torch.int32)
    out_raw = torch.empty((1, 4), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, seq_lens, None, None, 0, out_raw)
    assert out_raw[0].tolist() == [1, 2, 3, 6]


@pytest.mark.parametrize("seq_len", [6, 10], ids=["too-few-finite", "heap"])
def test_topk_raw_mode_skips_non_finite_scores(seq_len: int) -> None:
    """Blocks without a finite indexer score are never selected; unused slots
    are padded with -1 after the selected indices."""
    scores = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    scores[0, 1] = float("-inf")
    scores[0, 3] = float("nan")
    scores[0, 5] = float("inf")
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    out_raw = torch.empty((1, 4), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, seq_lens, None, None, 0, out_raw)
    finite = [i for i in range(seq_len) if i not in (1, 3, 5)]
    expected = finite[-4:] + [-1] * (4 - len(finite[-4:]))
    assert out_raw[0].tolist() == expected


@pytest.mark.parametrize("seq_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
@pytest.mark.parametrize("width", [512, 700], ids=lambda w: f"k{w}")
def test_topk_raw_mode_matches_torch_topk(seq_dtype: torch.dtype, width: int) -> None:
    """Many rows (threaded), distinct scores: the selected set is torch.topk's,
    sorted ascending; short rows select everything and pad with -1."""
    torch.manual_seed(5)
    rows, cols = 37, 3000
    scores = torch.randn(rows, cols)
    seq_lens = torch.randint(1, cols + 1, (rows,), dtype=seq_dtype)
    seq_lens[0] = cols
    seq_lens[1] = width - 3
    seq_lens[2] = 0
    out_raw = torch.empty((rows, width), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(scores, seq_lens, None, None, 0, out_raw)
    for r in range(rows):
        n = int(seq_lens[r])
        k = min(width, n)
        if n <= width:
            expected = list(range(n))
        else:
            expected = sorted(torch.topk(scores[r, :n], k).indices.tolist())
        assert out_raw[r, :k].tolist() == expected
        assert all(x == -1 for x in out_raw[r, k:].tolist())


@pytest.mark.parametrize("pt_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
def test_topk_page_mode_maps_through_page_table(pt_dtype: torch.dtype) -> None:
    """Page mode (the DeepSeek-V4 contract of the same op): top-512 positions
    translated to physical slots; short rows select every position."""
    torch.manual_seed(9)
    page_size, pages = 64, 20
    rows, cols = 3, page_size * pages
    scores = torch.randn(rows, cols)
    seq_lens = torch.tensor([cols, 100, 600], dtype=torch.int32)
    page_tables = torch.stack([torch.randperm(pages) + 3 for _ in range(rows)]).to(
        pt_dtype
    )
    out_page = torch.empty((rows, 512), dtype=torch.int32)
    out_raw = torch.empty((rows, 512), dtype=torch.int32)
    cpu_ops.topk_transform_512_cpu(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    for r in range(rows):
        n = int(seq_lens[r])
        k = min(512, n)
        raw = out_raw[r, :k].long()
        if n <= 512:
            assert raw.tolist() == list(range(n))
        else:
            assert sorted(raw.tolist()) == sorted(
                torch.topk(scores[r, :n], k).indices.tolist()
            )
        expected_phys = page_tables[r, raw // page_size].long() * page_size + (
            raw % page_size
        )
        assert out_page[r, :k].tolist() == expected_phys.tolist()
        assert all(x == -1 for x in out_page[r, k:].tolist())
        assert all(x == -1 for x in out_raw[r, k:].tolist())


# --------------------------------------------------------------------------
# paged_mqa_logits_cpu + qsa_select_paged_blocks
# --------------------------------------------------------------------------


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    compress_ratio: int,
    max_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_size = k_cache.shape[1]
    scale = q.shape[2] ** -0.5
    rows = q.shape[0]
    logits = torch.full((rows, max_blocks), float("-inf"), dtype=torch.float32)
    vis_out = torch.zeros(rows, dtype=torch.int32)
    qf = q.float()
    kf = k_cache[:, :, 0, :].float()
    for r in range(rows):
        req = int(token_to_req[r].item())
        if req < 0 or req >= seq_lens.shape[0]:
            continue
        vis = min(
            max_blocks,
            (int(query_positions[r].item()) + 1) // compress_ratio,
            int(seq_lens[req].item()) // compress_ratio,
        )
        vis = max(vis, 0)
        vis_out[r] = vis
        for c in range(vis):
            phys_page = int(page_table[req, c // page_size].item())
            if phys_page < 0:
                continue
            k_vec = kf[phys_page, c % page_size]
            logits[r, c] = torch.relu(qf[r] @ k_vec).sum() * scale
    return logits, vis_out


@pytest.mark.parametrize(
    "indexer_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
    ids=["bf16", "fp8"],
)
@pytest.mark.parametrize("pt_dtype", [torch.int32, torch.int64], ids=["pt32", "pt64"])
def test_qsa_select_paged_blocks_cpu_parity(
    indexer_dtype: torch.dtype, pt_dtype: torch.dtype
) -> None:
    """The AMX-gated test of the same name, run on the AVX2 kernels."""
    torch.manual_seed(11)
    page_size = 288  # non-power-of-2 Mamba-aligned compressed page size (1152 // 4)
    compress_ratio = 4
    num_heads, head_dim = 4, 128
    seq_lens = torch.tensor([1024, 2048, 3600], dtype=torch.int32)
    max_blocks = int(seq_lens.max().item()) // compress_ratio
    pages_per_req = math.ceil(max_blocks / page_size)
    num_pages = pages_per_req * len(seq_lens) + 2

    k_cache = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )
    page_table = torch.tensor(
        [
            [2, -1, -1, -1],
            [0, 3, -1, -1],
            [1, 4, 5, 6],
        ],
        dtype=pt_dtype,
    )
    token_to_req = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    query_positions = torch.tensor([1023, 2047, 500, 2048, 3599], dtype=torch.int64)
    q = torch.randn(len(token_to_req), num_heads, head_dim, dtype=torch.bfloat16).to(
        indexer_dtype
    )

    ref_logits, ref_vis = _qsa_mqa_paged_reference(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        compress_ratio,
        max_blocks,
    )
    cpp_logits = cpu_ops.paged_mqa_logits_cpu(
        q,
        k_cache.view(num_pages, -1),
        None,
        ref_vis,
        page_table,
        page_size,
        max_blocks,
        has_k_scale=False,
        score_scale=1.0 / math.sqrt(head_dim),
        token_to_req=token_to_req,
    )
    # Exercise end-to-end qsa_select_paged_blocks dispatch (<=512 & >512 blocks).
    selected = qsa_select_paged_blocks(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        seq_lens,
        token_topk=2048,
        compress_ratio=compress_ratio,
    )
    for r in range(len(token_to_req)):
        vis = int(ref_vis[r].item())
        ref_row = ref_logits[r, :vis]
        row_scores = cpp_logits[r, :vis]
        finite = torch.isfinite(ref_row)
        assert torch.equal(torch.isfinite(row_scores), finite)
        torch.testing.assert_close(
            row_scores[finite], ref_row[finite], rtol=LOGITS_RTOL, atol=LOGITS_ATOL
        )
        finite_idx = torch.nonzero(torch.isfinite(row_scores), as_tuple=False).flatten()
        k = min(512, finite_idx.numel())
        if k == finite_idx.numel():
            expected_set = sorted(finite_idx.tolist())
        else:
            vals, idx = torch.topk(row_scores, k, largest=True, sorted=True)
            expected_set = sorted(idx[torch.isfinite(vals)].tolist())
        assert selected[r, :k].tolist() == expected_set
        assert all(x == -1 for x in selected[r, k:].tolist())

    with pytest.raises(ValueError, match="divisible by ratio"):
        qsa_select_paged_blocks(
            q[:1],
            k_cache,
            page_table,
            token_to_req[:1],
            query_positions[:1],
            seq_lens,
            token_topk=4,
            compress_ratio=0,
        )


@pytest.mark.parametrize("num_heads", [4, 3, 16], ids=lambda h: f"h{h}")
def test_paged_mqa_logits_cpu_bf16_heads_and_invalid_rows(num_heads: int) -> None:
    """Head counts other than 4, a row of an invalid request (all -inf), a row
    with seq_len 0, and columns past seq_len left untouched by the next op."""
    torch.manual_seed(20 + num_heads)
    page_size, head_dim = 16, 128
    num_pages, max_cols = 9, 100
    k_cache = torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16)
    page_table = torch.tensor(
        [[3, 1, 8, 0, 2, 5, 7], [4, 6, -1, -1, -1, -1, -1]], dtype=torch.int32
    )
    token_to_req = torch.tensor([0, 1, 7, 0, 1], dtype=torch.int32)
    vis = torch.tensor([100, 30, 50, 0, 40], dtype=torch.int32)
    q = torch.randn(5, num_heads, head_dim, dtype=torch.bfloat16)
    logits = cpu_ops.paged_mqa_logits_cpu(
        q,
        k_cache.view(num_pages, -1),
        None,
        vis,
        page_table,
        page_size,
        max_cols,
        has_k_scale=False,
        score_scale=0.25,
        token_to_req=token_to_req,
    )
    assert logits.shape == (5, max_cols) and logits.dtype == torch.float32
    kf = k_cache[:, :, 0].float()
    for r in range(5):
        req = int(token_to_req[r])
        n = int(vis[r])
        if req >= page_table.shape[0]:
            assert torch.isneginf(logits[r, :n]).all()
            continue
        for c in range(n):
            page = int(page_table[req, c // page_size])
            if page < 0:
                assert math.isinf(logits[r, c].item()) and logits[r, c] < 0
                continue
            expected = torch.relu(q[r].float() @ kf[page, c % page_size]).sum() * 0.25
            torch.testing.assert_close(
                logits[r, c], expected, rtol=LOGITS_RTOL, atol=LOGITS_ATOL
            )


def test_paged_mqa_logits_cpu_fp8_weight_and_k_scale() -> None:
    """The DeepSeek-V4 contract of the same op: FP8 K with a trailing FP32 scale
    per token (132 bytes a token), per-head FP32 weights, int64 seq_lens, no
    token_to_req (row b uses page-table row b)."""
    torch.manual_seed(31)
    page_size, head_dim, num_heads = 8, 128, 4
    num_pages, rows = 5, 3
    k_fp8 = (
        torch.randn(num_pages, page_size, head_dim).clamp(-3, 3).to(torch.float8_e4m3fn)
    )
    k_scale = torch.rand(num_pages, page_size, dtype=torch.float32) + 0.5
    kvcache = torch.zeros(num_pages, page_size * 132, dtype=torch.uint8)
    kvcache[:, : page_size * head_dim] = k_fp8.view(torch.uint8).reshape(num_pages, -1)
    kvcache[:, page_size * head_dim :] = k_scale.view(torch.uint8).reshape(
        num_pages, -1
    )
    page_table = torch.tensor([[4, 0, 2], [1, 3, -1], [2, 2, 2]], dtype=torch.int64)
    seq_lens = torch.tensor([24, 12, 20], dtype=torch.int64)
    q = torch.randn(rows, num_heads, head_dim).clamp(-3, 3).to(torch.float8_e4m3fn)
    weight = torch.randn(rows, num_heads, dtype=torch.float32)
    logits = cpu_ops.paged_mqa_logits_cpu(
        q, kvcache, weight, seq_lens, page_table, page_size, 24
    )
    kf = k_fp8.float()
    for r in range(rows):
        for c in range(int(seq_lens[r])):
            page = int(page_table[r, c // page_size])
            if page < 0:
                assert torch.isneginf(logits[r, c])
                continue
            dots = torch.relu(q[r].float() @ kf[page, c % page_size])
            expected = (dots * weight[r]).sum() * k_scale[page, c % page_size]
            torch.testing.assert_close(
                logits[r, c], expected, rtol=LOGITS_RTOL, atol=LOGITS_ATOL
            )


def test_fp8_decode_is_exact_for_every_code() -> None:
    """Every FP8 E4M3 code (but the two NaN codes) decodes to torch's value:
    one-hot queries read single K elements back through the dot product."""
    codes = torch.arange(256, dtype=torch.uint8)
    values = codes.view(torch.float8_e4m3fn).float()
    k = torch.zeros(2, 128, dtype=torch.uint8)
    k.view(-1)[:] = codes
    # The NaN codes would turn every dot product of their row into NaN.
    k.view(-1)[0x7F] = 0
    k.view(-1)[0xFF] = 0
    values[0x7F] = 0.0
    values[0xFF] = 0.0
    one = torch.tensor([1.0]).to(torch.float8_e4m3fn).view(torch.uint8).item()
    # 128 rows a pass, row i has q[i] = 1: logit = relu(k[i]); again with q = -1.
    for sign in (1.0, -1.0):
        code = one if sign > 0 else one | 0x80
        q = torch.zeros(128, 1, 128, dtype=torch.uint8)
        q[torch.arange(128), 0, torch.arange(128)] = code
        for page in range(2):
            logits = cpu_ops.paged_mqa_logits_cpu(
                q.view(torch.float8_e4m3fn),
                k.view(torch.float8_e4m3fn),
                None,
                torch.ones(128, dtype=torch.int32),
                torch.full((128, 1), page, dtype=torch.int32),
                1,
                1,
                has_k_scale=False,
                score_scale=1.0,
            )
            vals = values[page * 128 : (page + 1) * 128]
            assert torch.equal(logits[:, 0], torch.relu(sign * vals))
