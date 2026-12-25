"""Time tetnic SM70 dense prefill attention for a chunk of q tokens at the END of an L-token context (one layer)."""
import sys, time, torch
from vllm.v1.attention.backends.flash_attn_v100 import _try_tetnic_prefill_attn

HQ, HKV, D = 24, 4, 256
dev = "cuda"
L = int(sys.argv[1]) if len(sys.argv) > 1 else 32000
k = torch.randn(1, L, HKV, D, dtype=torch.float16, device=dev)
v = torch.randn_like(k)
for ql in (8, 64, 128, 256, 512, 1648):
    q = torch.randn(1, ql, HQ, D, dtype=torch.float16, device=dev)
    out = torch.empty_like(q)
    r = _try_tetnic_prefill_attn(q, k, v, ql, L, D ** -0.5, out)
    if r is None:
        print(f"q {ql}: kernel declined"); continue
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10):
        _try_tetnic_prefill_attn(q, k, v, ql, L, D ** -0.5, out)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 10 * 1e3
    tf = 4 * ql * L * D * HQ / (ms / 1e3) / 1e12
    print(f"ctx {L} q {ql:5d}: {ms:7.2f} ms/layer  {ms / ql * 1e3:7.1f} us/token  {tf:5.1f} TF/s  x16 = {ms * 16:6.0f} ms",
          flush=True)
