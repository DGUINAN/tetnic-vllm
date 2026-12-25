import os, sys, time, torch
import vllm.v1.attention.backends.flash_attn_v100 as fa
HQ, HKV, D = 24, 4, 256; dev = "cuda"
L = int(sys.argv[1])
k = torch.randn(1, L, HKV, D, dtype=torch.float16, device=dev); v = torch.randn_like(k)
def timed(fn, n=20):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3
for ql in (64, 128, 256):
    q = torch.randn(1, ql, HQ, D, dtype=torch.float16, device=dev); out = torch.empty_like(q)
    row = f"ctx {L} q {ql:4d}:"
    for rnd in range(2):
        for flag in ("0", "1"):
            os.environ["VLLM_SM70_PREFILL_SPLITKV"] = flag
            row += f" {'on ' if flag == '1' else 'off'} {timed(lambda: fa._try_tetnic_prefill_attn(q, k, v, ql, L, D ** -0.5, out)):5.2f}"
    print(row, flush=True)
