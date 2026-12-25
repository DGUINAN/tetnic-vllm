# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse attention + cache row store on x86 CPUs without AMX.

tetnic 2026-12-23: the QSA CPU ops must exist on every x86 tier that has
AVX2 + FMA (Haswell Xeons, Zen), not only on AVX-512 + AMX hosts. These tests
call the raw ops (same names and tensor contract as the AMX kernels) and
compare against a pure-PyTorch reference. They do not skip when the op is
missing: an AVX2 host without the op is the regression they guard.

The K/V cache is packed here in pure PyTorch, in the layout the AMX
`CPU_ATTN` writer produces (csrc/cpu/cpu_attn_amx.hpp `reshape_and_cache`):
  key   [block, kv_head]: [block_size/16 groups][head_dim/2 pairs][16 tokens][2]
  value [block, kv_head]: [head_dim/16 strips][block_size/2 pairs][16 dims][2]
so the kernel under test reads exactly what the AMX kernel reads.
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

# Same tolerance as tests/kernels/test_qwen4_exp_cpu_kernels.py
# (test_qsa_sparse_attention_cpu_amx_parity).
RTOL = ATOL = 2e-2


def _pack_amx_kv_cache(
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    block_size: int,
    num_blocks: int,
    block_of_page: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [seq, kv_heads, head_dim] K/V into the AMX cache layout."""
    seq_len, num_kv_heads, head_dim = k_all.shape
    pages = math.ceil(seq_len / block_size)
    if block_of_page is None:
        block_of_page = list(range(pages))
    pad = pages * block_size - seq_len
    k = torch.cat([k_all, k_all.new_zeros(pad, num_kv_heads, head_dim)])
    v = torch.cat([v_all, v_all.new_zeros(pad, num_kv_heads, head_dim)])
    # [pages, kv_heads, block_size, head_dim]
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
    key_cache = torch.zeros(
        num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.bfloat16
    )
    value_cache = torch.zeros_like(key_cache)
    for page, blk in enumerate(block_of_page):
        key_cache[blk] = k_packed[page]
        value_cache[blk] = v_packed[page]
    return key_cache, value_cache


def _sparse_attn_reference(
    query_row: torch.Tensor,
    k_rep: torch.Tensor,
    v_rep: torch.Tensor,
    token_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    if token_indices.numel() == 0:
        return torch.zeros_like(query_row)
    scores = torch.einsum("hd,khd->hk", query_row.float(), k_rep[token_indices]) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hk,khd->hd", probs, v_rep[token_indices]).bfloat16()


def _expand_sparse_tokens(
    block_indices_row: torch.Tensor, query_pos: int, seq_len: int, compress_ratio: int
) -> torch.Tensor:
    toks: list[int] = []
    complete = min((query_pos + 1) // compress_ratio, seq_len // compress_ratio)
    for blk in block_indices_row[:complete].tolist():
        if blk >= 0:
            toks.extend(range(blk * compress_ratio, (blk + 1) * compress_ratio))
    tail_start = ((query_pos + 1) // compress_ratio) * compress_ratio
    toks.extend(range(tail_start, query_pos + 1))
    return torch.tensor([t for t in toks if t < seq_len], dtype=torch.long)


def _run_case(
    *,
    group_size: int,
    seq_len: int,
    compress_ratio: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    block_size: int = 128,
    block_topk: int = 512,
    index_dtype: torch.dtype = torch.int32,
    shuffle_pages: bool = False,
    q_positions: list[int] | None = None,
    drop_some_blocks: bool = False,
) -> None:
    num_heads = num_kv_heads * group_size
    pages = math.ceil(seq_len / block_size)
    num_blocks = pages + 2
    block_of_page = list(range(pages))
    if shuffle_pages:
        block_of_page = (torch.randperm(num_blocks)[:pages]).tolist()

    k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    key_cache, value_cache = _pack_amx_kv_cache(
        k_all, v_all, block_size, num_blocks, block_of_page
    )

    if q_positions is None:
        q_positions = sorted({0, min(5, seq_len - 1), seq_len // 2, seq_len - 1})
    q_pos = torch.tensor(q_positions, dtype=torch.int64)
    num_q = q_pos.numel()
    query = torch.randn(num_q, num_heads, head_dim, dtype=torch.bfloat16)
    token_to_req = torch.zeros(num_q, dtype=index_dtype)
    seq_lens = torch.tensor([seq_len], dtype=index_dtype)
    block_table = torch.tensor(block_of_page, dtype=index_dtype).view(1, -1)

    block_indices = torch.full((num_q, block_topk), -1, dtype=torch.int32)
    for r, qp in enumerate(q_positions):
        vis = (qp + 1) // compress_ratio
        if vis <= block_topk:
            block_indices[r, :vis] = torch.arange(vis, dtype=torch.int32)
        else:
            perm = torch.randperm(vis, dtype=torch.int32)[:block_topk]
            block_indices[r] = perm.sort().values
        if drop_some_blocks and vis > 2:
            block_indices[r, 1 : min(vis, block_topk) : 3] = -1

    actual = torch.full_like(query, float("nan"))
    torch.ops._C.qsa_sparse_attention_cpu(
        query,
        key_cache,
        value_cache,
        block_indices,
        block_table,
        token_to_req,
        q_pos,
        seq_lens,
        compress_ratio,
        head_dim**-0.5,
        actual,
    )

    scale = head_dim**-0.5
    k_rep = k_all.repeat_interleave(group_size, dim=1).float()
    v_rep = v_all.repeat_interleave(group_size, dim=1).float()
    for r, qp in enumerate(q_positions):
        expected = _sparse_attn_reference(
            query[r],
            k_rep,
            v_rep,
            _expand_sparse_tokens(block_indices[r], qp, seq_len, compress_ratio),
            scale,
        )
        torch.testing.assert_close(actual[r], expected, rtol=RTOL, atol=ATOL)


def test_qsa_ops_registered_on_avx2_host() -> None:
    assert hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
    assert hasattr(torch.ops._C, "qsa_store_cache_rows_cpu")


@pytest.mark.parametrize("group_size", [8, 12], ids=["qwen4_g8", "qwen38_g12"])
@pytest.mark.parametrize("seq_len", [64, 2049], ids=lambda n: f"seq{n}")
def test_qsa_sparse_attention_cpu_matches_reference(
    group_size: int, seq_len: int
) -> None:
    torch.manual_seed(17 + group_size + seq_len)
    _run_case(group_size=group_size, seq_len=seq_len)


@pytest.mark.parametrize("threads", [1, 6])
def test_qsa_sparse_attention_cpu_single_query_splits(threads: int) -> None:
    """One decode token: with >1 thread the kernel splits the block list and
    merges partial softmaxes; with 1 thread it runs unsplit. Both must match."""
    torch.manual_seed(101 + threads)
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        _run_case(
            group_size=8,
            seq_len=4099,
            num_kv_heads=2,
            q_positions=[4098],
            shuffle_pages=True,
            index_dtype=torch.int64,
        )
    finally:
        torch.set_num_threads(prev)


def test_qsa_sparse_attention_cpu_skips_invalid_blocks() -> None:
    torch.manual_seed(7)
    _run_case(group_size=8, seq_len=777, drop_some_blocks=True, shuffle_pages=True)


@pytest.mark.parametrize("compress_ratio", [1, 3, 8])
def test_qsa_sparse_attention_cpu_other_ratios(compress_ratio: int) -> None:
    torch.manual_seed(23 + compress_ratio)
    _run_case(
        group_size=4,
        seq_len=301,
        compress_ratio=compress_ratio,
        head_dim=64,
        block_size=32,
        block_topk=64,
    )


@pytest.mark.parametrize("head_dim", [32, 96, 512])
def test_qsa_sparse_attention_cpu_head_dims(head_dim: int) -> None:
    torch.manual_seed(31 + head_dim)
    _run_case(group_size=3, seq_len=200, head_dim=head_dim, block_size=64)


def test_qsa_sparse_attention_cpu_large_group() -> None:
    """More than 16 query heads per KV head (the kernel chunks at 16)."""
    torch.manual_seed(43)
    _run_case(group_size=19, seq_len=150, num_kv_heads=1, head_dim=64, block_size=32)


def test_qsa_sparse_attention_cpu_invalid_request_rows_are_zero() -> None:
    torch.manual_seed(5)
    num_kv_heads, group_size, head_dim, block_size, seq_len = 2, 8, 64, 32, 40
    k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16)
    key_cache, value_cache = _pack_amx_kv_cache(k_all, v_all, block_size, 2)
    query = torch.randn(3, num_kv_heads * group_size, head_dim, dtype=torch.bfloat16)
    block_indices = torch.arange(8, dtype=torch.int32).repeat(3, 1)
    out = torch.full_like(query, float("nan"))
    torch.ops._C.qsa_sparse_attention_cpu(
        query,
        key_cache,
        value_cache,
        block_indices,
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([-1, 0, 7], dtype=torch.int32),
        torch.tensor([38, 38, 38], dtype=torch.int64),
        torch.tensor([seq_len], dtype=torch.int32),
        4,
        head_dim**-0.5,
        out,
    )
    assert torch.count_nonzero(out[0]) == 0
    assert torch.count_nonzero(out[2]) == 0
    k_rep = k_all.repeat_interleave(group_size, dim=1).float()
    v_rep = v_all.repeat_interleave(group_size, dim=1).float()
    expected = _sparse_attn_reference(
        query[1],
        k_rep,
        v_rep,
        _expand_sparse_tokens(block_indices[1], 38, seq_len, 4),
        head_dim**-0.5,
    )
    torch.testing.assert_close(out[1], expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
@pytest.mark.parametrize("num_rows", [6, 700])
def test_qsa_store_cache_rows_cpu(dtype: torch.dtype, num_rows: int) -> None:
    torch.manual_seed(3)
    num_blocks, page_size, width = 8, 128, 48
    if dtype == torch.int64:
        rows = torch.randint(-1000, 1000, (num_rows, 1, width), dtype=dtype)
    else:
        rows = torch.randn(num_rows, width, dtype=dtype)
    cache = torch.zeros(num_blocks, page_size, 1, width, dtype=dtype)
    slots = torch.randperm(num_blocks * page_size)[:num_rows].to(torch.int64)
    slots[0] = -1
    slots[-1] = num_blocks * page_size + 5  # past the cache: skipped
    expected = cache.clone().view(-1, width)
    for r in range(1, num_rows - 1):
        expected[slots[r]] = rows[r].view(width)
    torch.ops._C.qsa_store_cache_rows_cpu(cache, slots, rows)
    assert torch.equal(cache.view(-1, width), expected)

    cache32 = torch.zeros_like(cache)
    torch.ops._C.qsa_store_cache_rows_cpu(cache32, slots.to(torch.int32), rows)
    assert torch.equal(cache32, cache)


def test_verify_qsa_kernel_isa_accepts_this_host() -> None:
    from vllm.models.qwen4_exp.cpu import runtime

    isa = runtime.verify_qsa_kernel_isa()
    if torch.cpu._is_amx_tile_supported():
        assert isa == "amx"
    else:
        assert isa == "avx2"
        assert torch.ops._C.qsa_cpu_kernel_isa() == "avx2"


def test_verify_qsa_kernel_isa_rejects_unusable_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.qwen4_exp.cpu import runtime

    monkeypatch.setattr(runtime, "qsa_cpu_kernel_isa", lambda: None)
    with pytest.raises(NotImplementedError, match="does not include"):
        runtime.verify_qsa_kernel_isa()

    # AMX kernels loaded on a CPU without AMX stay rejected.
    monkeypatch.setattr(runtime, "qsa_cpu_kernel_isa", lambda: "amx")
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: False)
    with pytest.raises(NotImplementedError, match="no AMX"):
        runtime.verify_qsa_kernel_isa()

    monkeypatch.setattr(runtime, "qsa_cpu_kernel_isa", lambda: "avx2")
    monkeypatch.setattr(torch.cpu, "_is_avx2_supported", lambda: False)
    with pytest.raises(NotImplementedError, match="AVX2 and FMA"):
        runtime.verify_qsa_kernel_isa()
