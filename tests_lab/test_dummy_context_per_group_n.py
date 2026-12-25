#!/usr/bin/env python3
"""Dummy context block ids wrap in each slab's N, not global max N."""
from __future__ import annotations

import torch

from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers, set_dummy_context


def main() -> int:
    device = torch.device("cpu")
    bufs = InputBuffers(max_num_reqs=2, max_num_tokens=32, device=device)
    batch = InputBatch.make_dummy(2, 8, bufs)
    bt = BlockTables(
        block_sizes=[16, 16],
        max_num_reqs=2,
        max_num_batched_tokens=32,
        max_num_blocks_per_group=[20, 4],
        device=device,
        kernel_block_sizes=[16, 16],
    )
    tables = bt.get_dummy_block_tables(2)
    set_dummy_context(
        batch,
        bt,
        context_len=64,
        num_kv_blocks=[20, 4],
        max_model_len=256,
        input_block_tables=tables,
    )
    fa, gdn = tables
    assert int(fa.max()) < 20, fa.max()
    assert int(gdn.max()) < 4, gdn.max()
    print("PASS dummy context wraps per-group N")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
