# SPDX-License-Identifier: Apache-2.0
"""Tetnic: VLLM_MM_TOWER_STAGED per-block tower staging (uva.stage_tower_module_lists)."""

import copy

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.offloader.uva import stage_tower_module_lists

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embed = nn.Embedding(16, 64)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64)) for _ in range(4)
        )
        self.merger = nn.Linear(64, 32)

    def forward(self, x):
        x = x + self.pos_embed.weight[: x.shape[0]]  # direct weight read, like Qwen3-VL
        for blk in self.blocks:
            x = x + blk(x)
        return self.merger(x)


def test_staged_tower_matches_and_lives_on_host():
    torch.manual_seed(0)
    ref = _Tower().cuda().half()
    tower = copy.deepcopy(ref)
    staged = stage_tower_module_lists(tower, prefix="visual")
    assert staged == sum(p.numel() * 2 for p in ref.blocks.parameters())
    for p in tower.blocks.parameters():
        assert p.device.type == "cpu" and p.is_pinned()
    assert tower.pos_embed.weight.is_cuda and tower.merger.weight.is_cuda
    x = torch.randn(16, 64, device="cuda", dtype=torch.half)
    with torch.no_grad():
        assert torch.equal(tower(x), ref(x))
        assert torch.equal(tower(x), ref(x))  # wrapper re-arms after each call
    for p in tower.blocks.parameters():
        assert p.device.type == "cpu"
