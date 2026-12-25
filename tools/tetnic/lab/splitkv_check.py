"""Engine-level check of split-KV prefill (VLLM_SM70_PREFILL_SPLITKV) on both routes vs the knob off."""
import os, time, torch
import vllm.v1.attention.backends.flash_attn_v100 as fa
from vllm.v1.attention.backends.flash_attn_v100_int4 import make_int4_bridge_convert

HQ, HKV, D, BS = 24, 4, 256, 3200
dev = "cuda"
torch.manual_seed(0)


def timed(fn, n=10):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


def both(fn):
    res = {}
    for flag in ("0", "1"):
        os.environ["VLLM_SM70_PREFILL_SPLITKV"] = flag
        out = fn()
        torch.cuda.synchronize()
        res[flag] = (out.float().clone(), timed(fn))
    d = (res["1"][0] - res["0"][0]).abs().max().item()
    return res["0"][1], res["1"][1], d


# 1) unsegmented dense route
L = 24000
k = torch.randn(1, L, HKV, D, dtype=torch.float16, device=dev); v = torch.randn_like(k)
for ql in (8, 128, 512, 1024):
    q = torch.randn(1, ql, HQ, D, dtype=torch.float16, device=dev); out = torch.empty_like(q)
    off, on, d = both(lambda: fa._try_tetnic_prefill_attn(q, k, v, ql, L, D ** -0.5, out))
    print(f"dense ctx {L} q {ql:5d}: off {off:6.2f} ms  on {on:6.2f} ms  max diff {d:.2e}", flush=True)
    assert d < 2e-3, d
del k, v
torch.cuda.empty_cache()

# 2) segmented INT4 bridge route (segment 6400 keys, 20k context)
L, SEG = 20000, 6400
nb = -(-L // BS)
kc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
vc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
ks = torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3
vs = torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3
conv = make_int4_bridge_convert(ks, vs)
bt = torch.arange(nb, dtype=torch.int32, device=dev)[None]
for ql in (128, 512):
    q = torch.randn(1, ql, HQ, D, dtype=torch.float16, device=dev); out = torch.empty_like(q)
    def run():
        r = fa.run_fp8_bridge_segmented(conv, kc, vc, bt, L, q, out, D ** -0.5, 1.0, 1.0, SEG, workspace_dims=(HKV, D))
        assert r is not None
        return r
    off, on, d = both(run)
    print(f"segmented ctx {L} seg {SEG} q {ql:4d}: off {off:6.2f} ms  on {on:6.2f} ms  max diff {d:.2e}", flush=True)
    assert d < 2e-3, d
print("SPLITKV CHECK OK")
