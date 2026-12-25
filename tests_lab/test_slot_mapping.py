#!/usr/bin/env python3
"""slot_mapping: slot = phys * page + off; pad/OOB/non-local = -1.

CPU always. Leftover GPU0 if ≥64 MiB free. Do not bounce production.
"""
from __future__ import annotations

import os

import torch

from vllm.v1.worker.slot_mapping import (
    PAD_SLOT_ID,
    compute_slot_mapping,
    compute_slot_mapping_python,
    cpp_slot_mapping_available,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _qsl(lens: list[int]) -> torch.Tensor:
    out = [0]
    for n in lens:
        out.append(out[-1] + n)
    return torch.tensor(out, dtype=torch.int32)


def _run(device: torch.device, qsl, pos, table, max_tokens, **kw):
    qsl = qsl.to(device)
    pos = pos.to(device)
    table = table.to(device)
    idx = kw.get("idx_mapping")
    if idx is not None:
        kw = dict(kw)
        kw["idx_mapping"] = idx.to(device)
    slots = torch.full((max_tokens,), 123456, dtype=torch.int64, device=device)
    py = torch.full((max_tokens,), 123456, dtype=torch.int64)
    py_kw = dict(kw)
    if py_kw.get("idx_mapping") is not None:
        py_kw["idx_mapping"] = py_kw["idx_mapping"].cpu()
    compute_slot_mapping_python(
        qsl.cpu(), pos.cpu(), table.cpu(), py, **py_kw
    )
    compute_slot_mapping(qsl, pos, table, slots, **kw)
    got = slots.detach().cpu()
    if not torch.equal(got, py):
        raise AssertionError(f"cpp {got.tolist()} != py {py.tolist()} kw={kw}")
    return got


def _case_identity_page16(device: torch.device) -> None:
    # 20 tokens, 2 pages, scrambled phys [7, 2]
    table = torch.tensor([[7, 2, 0, 0]], dtype=torch.int32)
    pos = torch.arange(20, dtype=torch.int64)
    got = _run(
        device,
        _qsl([20]),
        pos,
        table,
        max_tokens=24,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
    )
    exp = [7 * 16 + i for i in range(16)] + [2 * 16 + i for i in range(4)]
    exp += [PAD_SLOT_ID] * 4
    if got.tolist() != exp:
        raise AssertionError(f"identity/scramble {got.tolist()} != {exp}")


def _case_page1568(device: torch.device) -> None:
    table = torch.tensor([[3, 9]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 1568, 1569], dtype=torch.int64)
    got = _run(
        device,
        _qsl([4]),
        pos,
        table,
        max_tokens=4,
        block_size=1568,
        kv_cache_block_size=1568,
        blocks_per_kv_block=1,
    )
    exp = [3 * 1568 + 0, 3 * 1568 + 1, 9 * 1568 + 0, 9 * 1568 + 1]
    if got.tolist() != exp:
        raise AssertionError(f"page1568 {got.tolist()} != {exp}")


def _case_hybrid_32_16(device: torch.device) -> None:
    # KV blocks [5, 9] expand to kernel ids [10, 11, 18, 19]
    table = torch.tensor([[10, 11, 18, 19]], dtype=torch.int32)
    pos = torch.tensor([0, 15, 16, 31, 32], dtype=torch.int64)
    got = _run(
        device,
        _qsl([5]),
        pos,
        table,
        max_tokens=5,
        block_size=16,
        kv_cache_block_size=32,
        blocks_per_kv_block=2,
    )
    exp = [
        10 * 16 + 0,
        10 * 16 + 15,
        11 * 16 + 0,
        11 * 16 + 15,
        18 * 16 + 0,
    ]
    if got.tolist() != exp:
        raise AssertionError(f"hybrid {got.tolist()} != {exp}")


def _case_two_reqs_pad(device: torch.device) -> None:
    table = torch.tensor([[1, 2], [8, 9]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 16, 0], dtype=torch.int64)
    got = _run(
        device,
        _qsl([3, 1]),
        pos,
        table,
        max_tokens=8,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
    )
    exp = [1 * 16 + 0, 1 * 16 + 1, 2 * 16 + 0, 8 * 16 + 0] + [PAD_SLOT_ID] * 4
    if got.tolist() != exp:
        raise AssertionError(f"two reqs {got.tolist()} != {exp}")
    if any(x != PAD_SLOT_ID for x in got[4:].tolist()):
        raise AssertionError("graph pad tail was not -1")


def _case_oob_not_phys0(device: torch.device) -> None:
    # 1-column table. pos=16 needs column 1 → PAD, not table[0] or phys 0.
    table = torch.tensor([[5, ]], dtype=torch.int32)
    pos = torch.tensor([0, 16], dtype=torch.int64)
    got = _run(
        device,
        _qsl([2]),
        pos,
        table,
        max_tokens=2,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
    )
    exp = [5 * 16 + 0, PAD_SLOT_ID]
    if got.tolist() != exp:
        raise AssertionError(f"OOB must be -1 not phys0: {got.tolist()}")


def _case_dcp(device: torch.device, cp_rank: int) -> None:
    # Same numbers as tests/v1/worker/test_gpu_block_table.py DCP+hybrid.
    table = torch.tensor([[10, 11, 18, 19]], dtype=torch.int32)
    pos = torch.arange(1024, dtype=torch.int64)
    got = _run(
        device,
        _qsl([1024]),
        pos,
        table,
        max_tokens=1024,
        block_size=64,
        kv_cache_block_size=128,
        blocks_per_kv_block=2,
        cp_world_size=4,
        cp_rank=cp_rank,
        cp_interleave=128,
    )
    exp = [PAD_SLOT_ID] * 1024
    first = cp_rank * 128
    second = 512 + first
    for i in range(128):
        exp[first + i] = 5 * 128 + i
        exp[second + i] = 9 * 128 + i
    if got.tolist() != exp:
        # compact mismatch
        bad = [(i, int(got[i]), exp[i]) for i in range(1024) if int(got[i]) != exp[i]]
        raise AssertionError(f"dcp rank={cp_rank} mismatches {bad[:8]} n={len(bad)}")


def _case_idx_mapping_permute(device: torch.device) -> None:
    # Two reqs, one token each. idx swaps rows so req0 reads phys 8, not 1.
    table = torch.tensor([[1, 2], [8, 9]], dtype=torch.int32)
    pos = torch.tensor([0, 0], dtype=torch.int64)
    idx = torch.tensor([1, 0], dtype=torch.int32)
    got = _run(
        device,
        _qsl([1, 1]),
        pos,
        table,
        max_tokens=4,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
        idx_mapping=idx,
    )
    exp = [8 * 16 + 0, 1 * 16 + 0, PAD_SLOT_ID, PAD_SLOT_ID]
    if got.tolist() != exp:
        raise AssertionError(f"idx permute {got.tolist()} != {exp}")
    # int64 idx_mapping (gpu InputBatch dummy uses int64)
    idx64 = torch.tensor([1, 0], dtype=torch.int64)
    got64 = _run(
        device,
        _qsl([1, 1]),
        pos,
        table,
        max_tokens=2,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
        idx_mapping=idx64,
    )
    if got64.tolist() != [8 * 16, 1 * 16]:
        raise AssertionError(f"idx64 permute {got64.tolist()}")


def _case_idx_mapping_dummy_pad(device: torch.device) -> None:
    # idx_mapping == -1 is a dummy / graph-pad request. Must not read
    # table row 0 (stale physical ids).
    table = torch.tensor([[7, 8]], dtype=torch.int32)
    pos = torch.tensor([1, 2, 3], dtype=torch.int64)
    idx = torch.tensor([-1], dtype=torch.int32)
    got = _run(
        device,
        _qsl([3]),
        pos,
        table,
        max_tokens=3,
        block_size=4,
        kv_cache_block_size=4,
        blocks_per_kv_block=1,
        idx_mapping=idx,
    )
    if got.tolist() != [PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID]:
        raise AssertionError(f"dummy idx -1 must PAD, got {got.tolist()}")


def _case_idx_mapping_oob_row(device: torch.device) -> None:
    table = torch.tensor([[5]], dtype=torch.int32)
    pos = torch.tensor([0, 1], dtype=torch.int64)
    idx = torch.tensor([99], dtype=torch.int32)
    got = _run(
        device,
        _qsl([2]),
        pos,
        table,
        max_tokens=2,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
        idx_mapping=idx,
    )
    if got.tolist() != [PAD_SLOT_ID, PAD_SLOT_ID]:
        raise AssertionError(f"idx OOB must be -1: {got.tolist()}")


def _case_graph_pad_positions(device: torch.device) -> None:
    # qsl actual=4, positions padded to 8 with values that WOULD map.
    # Those leftover positions must not keep stale slots.
    table = torch.tensor([[7, 2]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 3, 16, 17, 18, 19], dtype=torch.int64)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    got = _run(
        device,
        qsl,
        pos,
        table,
        max_tokens=12,
        block_size=16,
        kv_cache_block_size=16,
        blocks_per_kv_block=1,
    )
    exp = [7 * 16 + i for i in range(4)] + [PAD_SLOT_ID] * 8
    if got.tolist() != exp:
        raise AssertionError(f"graph pad {got.tolist()} != {exp}")
    if any(x != PAD_SLOT_ID for x in got[4:].tolist()):
        raise AssertionError("leftover positions were mapped (stale-slot bug)")


def _gpu_block_tables_wired() -> None:
    from vllm.v1.worker.gpu.block_table import BlockTables

    device = torch.device("cuda:0")
    # Hybrid DCP numbers from tests/v1/worker/test_gpu_block_table.py
    for cp_rank in (0, 1):
        bt = BlockTables(
            block_sizes=[128],
            max_num_reqs=1,
            max_num_batched_tokens=1024,
            max_num_blocks_per_group=[2],
            device=device,
            kernel_block_sizes=[64],
            cp_size=4,
            cp_rank=cp_rank,
            cp_interleave=128,
        )
        bt.append_block_ids(req_index=0, new_block_ids=([5, 9],), overwrite=True)
        bt.apply_staged_writes()
        idx = torch.zeros(1, dtype=torch.int32, device=device)
        qsl = torch.tensor([0, 1024], dtype=torch.int32, device=device)
        pos = torch.arange(1024, dtype=torch.int64, device=device)
        actual = bt.compute_slot_mappings(idx, qsl, pos, num_tokens_padded=1024)[0]
        torch.cuda.synchronize()
        expected = torch.full((1024,), PAD_SLOT_ID, dtype=torch.int64, device=device)
        first = cp_rank * 128
        second = 512 + first
        expected[first : first + 128] = torch.arange(
            5 * 128, 6 * 128, dtype=torch.int64, device=device
        )
        expected[second : second + 128] = torch.arange(
            9 * 128, 10 * 128, dtype=torch.int64, device=device
        )
        if not torch.equal(actual, expected):
            bad = (actual != expected).nonzero().flatten()[:8].tolist()
            raise AssertionError(f"BlockTables DCP rank={cp_rank} bad idx {bad}")

    # Disabled group + huge mamba page (skip-custom-slot-mapping)
    bt2 = BlockTables(
        block_sizes=[8, 262144],
        max_num_reqs=1,
        max_num_batched_tokens=4,
        max_num_blocks_per_group=[1, 1],
        device=device,
        kernel_block_sizes=[8, 262144],
        slot_mapping_enabled=[False, True],
    )
    bt2.append_block_ids(req_index=0, new_block_ids=([7], [12]), overwrite=True)
    bt2.apply_staged_writes()
    idx = torch.tensor([0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 2], dtype=torch.int32, device=device)
    pos = torch.tensor([153797, 165757], dtype=torch.int64, device=device)
    slots = bt2.compute_slot_mappings(idx, qsl, pos, num_tokens_padded=2)
    torch.cuda.synchronize()
    if slots[0].tolist() != [-1, -1]:
        raise AssertionError(f"disabled group {slots[0].tolist()}")
    if slots[1].tolist() != [12 * 262144 + 153797, 12 * 262144 + 165757]:
        raise AssertionError(f"mamba group {slots[1].tolist()}")

    # idx permute on BlockTables (two reqs, one token)
    bt3 = BlockTables(
        block_sizes=[16],
        max_num_reqs=2,
        max_num_batched_tokens=8,
        max_num_blocks_per_group=[1],
        device=device,
        kernel_block_sizes=[16],
    )
    bt3.append_block_ids(req_index=0, new_block_ids=([1],), overwrite=True)
    bt3.append_block_ids(req_index=1, new_block_ids=([8],), overwrite=True)
    bt3.apply_staged_writes()
    idx = torch.tensor([1, 0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    pos = torch.tensor([0, 0], dtype=torch.int64, device=device)
    slots = bt3.compute_slot_mappings(idx, qsl, pos, num_tokens_padded=2)
    torch.cuda.synchronize()
    if slots[0].tolist() != [8 * 16, 1 * 16]:
        raise AssertionError(f"BlockTables idx permute {slots[0].tolist()}")

    # OOB column on BlockTables: 1-col table, pos=16 must be -1 not phys 0
    bt4 = BlockTables(
        block_sizes=[16],
        max_num_reqs=1,
        max_num_batched_tokens=4,
        max_num_blocks_per_group=[1],
        device=device,
        kernel_block_sizes=[16],
    )
    bt4.append_block_ids(req_index=0, new_block_ids=([5],), overwrite=True)
    bt4.apply_staged_writes()
    idx = torch.zeros(1, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 2], dtype=torch.int32, device=device)
    pos = torch.tensor([0, 16], dtype=torch.int64, device=device)
    slots = bt4.compute_slot_mappings(idx, qsl, pos, num_tokens_padded=2)
    torch.cuda.synchronize()
    if slots[0].tolist() != [5 * 16, PAD_SLOT_ID]:
        raise AssertionError(f"BlockTables OOB {slots[0].tolist()}")


# Removed with vLLM main #63373 (V1 runner deleted): _case_none_skip (V1 SlotMappingMode)
# and _gpu_vs_triton (C++ vs the V1 Triton kernel). V2 BlockTables use the same C++ sidecar
# (_gpu_block_tables_wired). TODO: C++ vs V2 _compute_slot_mappings_kernel parity case.


def _gpu_reshape_roundtrip() -> None:
    from vllm import _custom_ops as ops

    device = torch.device("cuda:0")
    h_kv, dim, page, n_pages = 2, 32, 16, 8
    n_tok = 20
    table = torch.tensor([[7, 2, 0, 0]], dtype=torch.int32, device=device)
    pos = torch.arange(n_tok, dtype=torch.int64, device=device)
    qsl = _qsl([n_tok]).to(device)
    slots = torch.empty(n_tok, dtype=torch.int64, device=device)
    compute_slot_mapping(
        qsl,
        pos,
        table,
        slots,
        block_size=page,
        kv_cache_block_size=page,
        blocks_per_kv_block=1,
    )
    key = torch.arange(n_tok * h_kv * dim, device=device, dtype=torch.float16)
    key = key.view(n_tok, h_kv, dim).contiguous()
    value = (key + 1).contiguous()
    k_cache = torch.zeros(n_pages, page, h_kv, dim, device=device, dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    scale = torch.ones(1, device=device, dtype=torch.float32)
    ops.reshape_and_cache_flash(
        key, value, k_cache, v_cache, slots, "auto", scale, scale
    )
    torch.cuda.synchronize()
    if not torch.equal(k_cache[7], key[:page]):
        raise AssertionError("reshape did not land page 0 tokens on phys 7")
    if not torch.equal(k_cache[2, : n_tok - page], key[page:]):
        raise AssertionError("reshape did not land page 1 tokens on phys 2")
    if k_cache[0].abs().max().item() != 0:
        raise AssertionError("phys 0 was written (OOB/zero-column bug)")


def main() -> int:
    os.environ.setdefault("VLLM_SLOT_MAPPING_CHECK", "1")
    if not cpp_slot_mapping_available():
        return _fail("C++ slot_mapping sidecar not loaded (vllm._slot_mapping_C)")
    print("PASS C++ sidecar loaded")

    cpu = torch.device("cpu")
    try:
        _case_identity_page16(cpu)
        print("PASS CPU identity/scramble page=16 + graph pad -1")
        _case_page1568(cpu)
        print("PASS CPU page=1568")
        _case_hybrid_32_16(cpu)
        print("PASS CPU hybrid kv=32 kernel=16")
        _case_two_reqs_pad(cpu)
        print("PASS CPU two reqs + pad tail")
        _case_oob_not_phys0(cpu)
        print("PASS CPU OOB column is -1 (not phys 0)")
        for rank in range(4):
            _case_dcp(cpu, rank)
        print("PASS CPU DCP world=4 hybrid 128/64")
        _case_idx_mapping_permute(cpu)
        print("PASS CPU idx_mapping permute (int32 and int64)")
        _case_idx_mapping_dummy_pad(cpu)
        print("PASS CPU idx_mapping dummy -1 is PAD")
        _case_idx_mapping_oob_row(cpu)
        print("PASS CPU idx_mapping OOB row is -1")
        _case_graph_pad_positions(cpu)
        print("PASS CPU graph-pad leftover positions stay -1")
    except AssertionError as e:
        return _fail(str(e))

    if not torch.cuda.is_available():
        print("SKIP GPU (no CUDA)")
        return 0
    free, _ = torch.cuda.mem_get_info(0)
    print(f"gpu0 free={free/1024/1024:.0f} MiB")
    if free < 64 * 1024 * 1024:
        print("SKIP GPU leftover VRAM < 64 MiB")
        return 0
    torch.cuda.set_device(0)
    gpu = torch.device("cuda:0")
    try:
        _case_identity_page16(gpu)
        print("PASS GPU identity/scramble")
        _case_page1568(gpu)
        print("PASS GPU page=1568")
        _case_hybrid_32_16(gpu)
        print("PASS GPU hybrid")
        _case_oob_not_phys0(gpu)
        print("PASS GPU OOB column is -1")
        _case_dcp(gpu, 1)
        print("PASS GPU DCP rank=1")
        _case_idx_mapping_permute(gpu)
        print("PASS GPU idx_mapping permute")
        _case_idx_mapping_dummy_pad(gpu)
        print("PASS GPU idx_mapping dummy -1 is PAD")
        _case_idx_mapping_oob_row(gpu)
        print("PASS GPU idx_mapping OOB row is -1")
        _case_graph_pad_positions(gpu)
        print("PASS GPU graph-pad leftover positions stay -1")
        _gpu_block_tables_wired()
        print("PASS GPU BlockTables wired (DCP, disabled group, idx permute, OOB)")
        _gpu_reshape_roundtrip()
        print("PASS GPU slot_mapping → reshape_and_cache_flash scrambled pages")
    except AssertionError as e:
        return _fail(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
