#!/usr/bin/env python3
"""DFlash2 selector walk stores draft scores pre-temperature.

vLLM main's rejection sampler divides draft_logits by temp itself
("draft_logits is stored pre-temperature"). 1Cat's sampler expects them
post-temperature, and the SM70 walk port carried 1Cat's pre-scaling over,
so sampled requests were verified against softmax(s / T^2) while drafted
from softmax(s / T). Greedy (T=0) never showed it.

CPU only (TRITON_INTERPRET=1). Do not bounce production.
"""
from __future__ import annotations

import os

os.environ["TRITON_INTERPRET"] = "1"

import torch  # noqa: E402

from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (  # noqa: E402
    _selector_walk_kernel,
    _selector_walk_tail_kernel,
)

NUM_STEPS = 7
TOP_K = 4
ROWS = 3
# Row 0 sampled below 1, row 1 greedy, row 2 sampled above 1.
TEMPS = [0.5, 0.0, 1.7]


def _run(walk_steps: int, scores, cands, sample_pos, idx_map, temp, seeds):
    tokens = torch.zeros(ROWS * NUM_STEPS, dtype=torch.int64)
    realized = torch.full((ROWS * NUM_STEPS * TOP_K,), float("nan"))
    path = torch.zeros(ROWS, dtype=torch.int32)
    common = dict(
        num_steps=NUM_STEPS,
        top_k=TOP_K,
        BLOCK_K=TOP_K,
        SAMPLE_PROBABILISTIC=True,
        USE_FP64=False,
    )
    args = (scores, cands, sample_pos, idx_map, temp, seeds, tokens, realized, path)
    _selector_walk_kernel[(ROWS,)](*args, walk_steps=walk_steps, **common)
    if walk_steps < NUM_STEPS:
        _selector_walk_tail_kernel[(ROWS,)](*args, **common)
    return tokens, realized


def main() -> int:
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(ROWS * NUM_STEPS, TOP_K, TOP_K, generator=g) * 3
    cands = torch.randint(0, 50_000, (ROWS * NUM_STEPS, TOP_K), generator=g)
    sample_pos = torch.arange(ROWS * NUM_STEPS, dtype=torch.int64) + 100
    idx_map = torch.arange(ROWS, dtype=torch.int32).repeat_interleave(NUM_STEPS)
    temp = torch.tensor(TEMPS, dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33], dtype=torch.int64)

    fused_tok, fused_real = _run(NUM_STEPS, scores, cands, sample_pos, idx_map, temp, seeds)
    split_tok, split_real = _run(NUM_STEPS - 1, scores, cands, sample_pos, idx_map, temp, seeds)

    fails = 0
    if not torch.equal(fused_tok, split_tok):
        print("FAIL SM70 6+tail walk draws differ from the fused 7-step walk")
        fails += 1
    if not torch.equal(fused_real, split_real):
        print("FAIL SM70 6+tail realized scores differ from the fused walk")
        fails += 1

    # Replay the chosen path and check every stored row is the raw
    # (pre-temperature) score row the walk read.
    real = split_real.view(ROWS * NUM_STEPS, TOP_K)
    for row in range(ROWS):
        prev = 0
        for step in range(NUM_STEPS):
            flat = row * NUM_STEPS + step
            want = scores[flat, prev]
            if not torch.allclose(real[flat], want):
                print(f"FAIL row {row} (T={TEMPS[row]}) step {step}: stored "
                      f"{real[flat].tolist()} != raw {want.tolist()}")
                fails += 1
                break
            hits = (cands[flat] == split_tok[flat]).nonzero()
            prev = int(hits[0])
            if TEMPS[row] == 0.0 and prev != int(want.argmax()):
                print(f"FAIL greedy row step {step} did not take the argmax")
                fails += 1
                break
    if fails:
        return 1
    print("PASS walk stores pre-temperature scores; 6+tail == fused; greedy = argmax")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
