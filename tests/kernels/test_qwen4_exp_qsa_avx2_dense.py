# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA dense attention + packed cache writer on x86 CPUs without AMX.

tetnic 2026-12-23: the Qwen4Exp CPU QSA impl writes its cache with the AMX
`CPU_ATTN` reshape writer and runs the dense path through
`cpu_attention_with_kv_cache`, both of which read the AMX packed layout.
The AVX2 QSA kernel (merged e160f7c66f) reads the same packed layout, so
the dense path and the writer must exist in the AVX2 tier as well, or a
CPU without AMX cannot serve Qwen4Exp at all. These tests call the raw
ops and compare against a pure-PyTorch reference; they do not skip when
an op is missing: an AVX2 host without the op is the regression they guard.

Packing is exactly the one in tests/kernels/test_qwen4_exp_qsa_avx2.py
(`_pack_amx_kv_cache`): key [block/16 groups][head_dim/2 pairs][16 tokens][2],
value [head_dim/16 strips][block_size/2 pairs][16 dims][2].
"""

import math

import pytest
import torch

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

# Same tolerance as the AMX-parity and AVX2 QSA tests.
RTOL = ATOL = 2e-2


def _pack_amx_kv_pages(
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [seq, kv_heads, head_dim] K/V into logical pages of the AMX layout.

    Returns (k_packed, v_packed) each [pages, kv_heads, block_size, head_dim].
    """
    seq_len, num_kv_heads, head_dim = k_all.shape
    pages = math.ceil(seq_len / block_size)
    pad = pages * block_size - seq_len
    k = torch.cat([k_all, k_all.new_zeros(pad, num_kv_heads, head_dim)])
    v = torch.cat([v_all, v_all.new_zeros(pad, num_kv_heads, head_dim)])
    k = k.view(pages, block_size, num_kv_heads, head_dim).permute(0, 2, 1, 3)
    v = v.view(pages, block_size, num_kv_heads, head_dim).permute(0, 2, 1, 3)
    k_packed = (
        k.reshape(pages, num_kv_heads, block_size // 16, 16, head_dim // 2, 2)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(pages, num_kv_heads, block_size, head_dim)
    )
    v_packed = (
        v.reshape(pages, num_kv_heads, block_size // 2, 2, head_dim // 16, 16)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(pages, num_kv_heads, block_size, head_dim)
    )
    return k_packed, v_packed


def _pack_amx_kv_cache(
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    block_size: int,
    num_blocks: int,
    block_of_page: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [seq, kv_heads, head_dim] K/V into the AMX cache layout."""
    _, num_kv_heads, head_dim = k_all.shape
    pages = math.ceil(k_all.shape[0] / block_size)
    if block_of_page is None:
        block_of_page = list(range(pages))
    k_packed, v_packed = _pack_amx_kv_pages(k_all, v_all, block_size)
    key_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.zeros_like(key_cache)
    for page, blk in enumerate(block_of_page):
        key_cache[blk] = k_packed[page]
        value_cache[blk] = v_packed[page]
    return key_cache, value_cache


def _run_writer_case(
    *,
    seq_len: int,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    block_size: int = 128,
    shuffle_pages: bool = True,
    slot_dtype: torch.dtype = torch.int32,
) -> None:
    pages = math.ceil(seq_len / block_size)
    num_blocks = pages + 2
    block_of_page = list(range(pages))
    if shuffle_pages:
        block_of_page = (torch.randperm(num_blocks)[:pages]).tolist()

    key = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    value = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    # Writer inputs are a pages*block_size row buffer (rows >= seq_len are
    # zero padding, matching how the AMX writer treats a partial block);
    # physical_slots names every slot that has a source row.
    key_w = torch.zeros(pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16)
    value_w = torch.zeros_like(key_w)
    key_w[: seq_len] = key
    value_w[: seq_len] = value
    # Map logical page -> physical block: slot = block_of_page[page] * block_size + off.
    physical_slots = torch.tensor(
        [block_of_page[page] * block_size + off
         for page in range(pages) for off in range(block_size)
         if page * block_size + off < seq_len],
        dtype=slot_dtype,
    )

    key_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.zeros_like(key_cache)

    torch.ops._C.qsa_reshape_and_cache_cpu(
        key_w, value_w, key_cache, value_cache, physical_slots
    )

    ref_key_cache, ref_value_cache = _pack_amx_kv_cache(
        key, value, block_size, num_blocks, block_of_page
    )
    assert torch.equal(key_cache, ref_key_cache)
    assert torch.equal(value_cache, ref_value_cache)


@pytest.mark.parametrize("seq_len", [1, 16, 31, 32, 127, 128, 129, 255, 500])
@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_qsa_reshape_and_cache_cpu_matches_amx_layout(seq_len, block_size):
    if seq_len > block_size * 4:
        pytest.skip("keep the writer cases small for speed")
    _run_writer_case(seq_len=seq_len, block_size=block_size)


def test_qsa_reshape_and_cache_cpu_no_shuffle():
    _run_writer_case(seq_len=300, block_size=64, shuffle_pages=False)


def test_qsa_reshape_and_cache_cpu_int64_slots():
    _run_writer_case(seq_len=200, block_size=64, slot_dtype=torch.int64)


def _run_dense_case(
    *,
    reqs: list[tuple[int, int, int]],
    num_kv_heads: int = 2,
    group_size: int = 4,
    head_dim: int = 256,
    block_size: int = 128,
    shuffle_pages: bool = True,
    index_dtype: torch.dtype = torch.int32,
) -> None:
    """reqs: list of (seq_len, qlen, private offset used only to differ data)."""
    num_heads = num_kv_heads * group_size
    num_tokens = sum(q for _, q, _ in reqs)
    query = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)

    # One physical cache holding every request; logical pages are laid out
    # back-to-back in request order.
    segments: list[tuple[int, int]] = []  # (page start, seq_len)
    all_k, all_v = [], []
    logical_page = 0
    for idx, (seq_len, _qlen, salt) in enumerate(reqs):
        gen = torch.Generator().manual_seed(1000 + idx)
        k = torch.randn(seq_len, num_kv_heads, head_dim,
                        dtype=torch.bfloat16, generator=gen)
        v = torch.randn(seq_len, num_kv_heads, head_dim,
                        dtype=torch.bfloat16, generator=gen)
        all_k.append(k)
        all_v.append(v)
        pages = math.ceil(seq_len / block_size)
        segments.append((logical_page, seq_len))
        logical_page += pages
    total_pages = logical_page
    num_blocks = total_pages + 2
    block_of_page = list(range(total_pages))
    if shuffle_pages:
        block_of_page = (torch.randperm(num_blocks)[:total_pages]).tolist()

    # Pack each request on its own into the shared physical cache: each
    # request's logical pages occupy distinct physical blocks, which the
    # per-request block_table then names. (A single concatenated packing is
    # wrong when request boundaries do not fall on page boundaries.)
    key_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.zeros_like(key_cache)
    for idx, (seq_len, _qlen, _salt) in enumerate(reqs):
        req_pages = math.ceil(seq_len / block_size)
        physical = block_of_page[
            segments[idx][0] : segments[idx][0] + req_pages
        ]
        packed_k, packed_v = _pack_amx_kv_pages(
            all_k[idx], all_v[idx], block_size
        )
        for p, blk in enumerate(physical):
            key_cache[blk] = packed_k[p]
            value_cache[blk] = packed_v[p]

    query_start_loc = torch.tensor(
        [0] + [sum(q for _, q, _ in reqs[: i + 1]) for i in range(len(reqs))],
        dtype=index_dtype,
    )
    seq_lens = torch.tensor([s for s, _, _ in reqs], dtype=index_dtype)
    max_pages = max(math.ceil(s / block_size) for s, _, _ in reqs)
    block_table = torch.full((len(reqs), max_pages), -1, dtype=index_dtype)
    for r, (start_page, seq_len) in enumerate(segments):
        pages = math.ceil(seq_len / block_size)
        for p in range(pages):
            block_table[r, p] = block_of_page[start_page + p]

    scale = head_dim**-0.5
    actual = torch.full_like(query, float("nan"))
    torch.ops._C.qsa_dense_attention_cpu(
        query,
        key_cache,
        value_cache,
        query_start_loc,
        seq_lens,
        block_table,
        scale,
        actual,
    )

    # Reference per request using its own K/V slice.
    expected = torch.empty_like(query)
    offset = 0
    for idx, (seq_len, qlen, _salt) in enumerate(reqs):
        k_req = all_k[idx]
        v_req = all_v[idx]
        outs = []
        for j in range(qlen):
            pos = seq_len - qlen + j
            k_rep = k_req[: pos + 1].float().repeat_interleave(group_size, dim=1)
            v_rep = v_req[: pos + 1].float().repeat_interleave(group_size, dim=1)
            q = query[offset + j].float()
            scores = torch.einsum("hd,khd->hk", q, k_rep) * scale
            probs = torch.softmax(scores, dim=-1)
            outs.append(torch.einsum("hk,khd->hd", probs, v_rep))
        expected[offset : offset + qlen] = torch.stack(outs).to(torch.bfloat16)
        offset += qlen

    assert torch.allclose(actual, expected, rtol=RTOL, atol=ATOL)


def test_qsa_dense_attention_cpu_single_request():
    _run_dense_case(reqs=[(257, 257, 0)])


def test_qsa_dense_attention_cpu_decode():
    _run_dense_case(reqs=[(129, 1, 0), (300, 1, 1)])


def test_qsa_dense_attention_cpu_mixed_requests():
    _run_dense_case(reqs=[(32, 32, 0), (129, 4, 1), (300, 17, 2)])


def test_qsa_dense_attention_cpu_int64_indices():
    _run_dense_case(reqs=[(64, 8, 0), (100, 1, 1)], index_dtype=torch.int64)


def test_qsa_dense_attention_cpu_small_head():
    _run_dense_case(reqs=[(70, 70, 0)], head_dim=32, block_size=32)
