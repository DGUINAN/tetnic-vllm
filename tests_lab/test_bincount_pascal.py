"""Parity: torch bincount (pre-Volta path) vs the Triton `_bincount_kernel`.

Run on CPU with the Triton interpreter:
  TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python tests_lab/test_bincount_pascal.py
Planted mutations must be caught (the test fails if a broken copy passes).
"""
import torch

from vllm.v1.worker.gpu.sample.penalties import _bincount_kernel, _bincount_torch


def run_triton(idx, toks, plen, pfl, words, vocab, maxp):
    pbm = torch.zeros((toks.shape[0], words), dtype=torch.int32)
    obc = torch.zeros((toks.shape[0], vocab), dtype=torch.int32)
    B = 1024
    import triton
    _bincount_kernel[(idx.numel(), triton.cdiv(maxp, B))](
        idx, toks, toks.stride(0), plen, pfl, pbm, pbm.stride(0), obc, obc.stride(0), BLOCK_SIZE=B)
    return pbm, obc


def run_torch(idx, toks, plen, pfl, words, vocab, maxp, fn=None):
    pbm = torch.zeros((toks.shape[0], words), dtype=torch.int32)
    obc = torch.zeros((toks.shape[0], vocab), dtype=torch.int32)
    (fn or _bincount_torch)(idx.long(), toks, plen, pfl, pbm, obc, maxp)
    return pbm, obc


def case(seed, reqs=6, vocab=1000, L=1500):
    g = torch.Generator().manual_seed(seed)
    toks = torch.randint(0, vocab, (reqs, L), generator=g, dtype=torch.int32)
    plen = torch.randint(0, L, (reqs,), generator=g, dtype=torch.int32)
    pfl = (plen + torch.randint(0, 300, (reqs,), generator=g, dtype=torch.int32)).clamp(max=L)
    n = int(torch.randint(1, reqs + 1, (1,), generator=g))
    idx = torch.randperm(reqs, generator=g)[:n].to(torch.int32)
    maxp = int(pfl[idx.long()].max())
    words = (vocab + 31) // 32
    return idx, toks, plen, pfl, words, vocab, maxp


def main():
    ops = 0
    for seed in range(40):
        a = case(seed)
        t = run_triton(*a)
        r = run_torch(*a)
        assert torch.equal(t[0], r[0]), f"prompt mask differs seed={seed}"
        assert torch.equal(t[1], r[1]), f"output counts differ seed={seed}"
        ops += int(t[1].sum()) + int((t[0] != 0).sum())
    # planted mutations: each must be caught on at least one seed
    def mut_off_by_one(idx, toks, plen, pfl, pbm, obc, maxp):
        _bincount_torch(idx, toks, plen + 1, pfl, pbm, obc, maxp)
    def mut_no_output(idx, toks, plen, pfl, pbm, obc, maxp):
        _bincount_torch(idx, toks, plen, plen, pbm, obc, maxp)
    caught = 0
    for m in (mut_off_by_one, mut_no_output):
        for seed in range(40):
            a = case(seed)
            t = run_triton(*a); r = run_torch(*a, fn=m)
            if not (torch.equal(t[0], r[0]) and torch.equal(t[1], r[1])):
                caught += 1
                break
    assert caught == 2, f"mutations caught {caught}/2"
    print(f"PASS bincount parity: 40 seeds, {ops} counted bins/bits, mutations caught {caught}/2")


if __name__ == "__main__":
    main()
