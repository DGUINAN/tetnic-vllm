"""Time the INT4 -> FP16 prefill bridge convert (whole context, one attention layer) at long context."""
import time, torch
from vllm.v1.attention.backends.flash_attn_v100_int4 import make_int4_bridge_convert

HKV, D, BS = 4, 256, 3200
dev = "cuda"
for L in (8000, 32000, 82000):
    nb = -(-L // BS)
    kc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    ks = torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3
    vs = torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3
    ko = torch.empty(nb, BS, HKV, D, dtype=torch.float16, device=dev)
    vo = torch.empty_like(ko)
    bt = torch.arange(nb, dtype=torch.int32, device=dev)[None]
    sl = torch.tensor([L], dtype=torch.int32, device=dev)
    conv = make_int4_bridge_convert(ks, vs)
    conv(kc, vc, bt, sl, ko, vo); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        conv(kc, vc, bt, sl, ko, vo)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / 10 * 1e3
    gb = (kc.numel() * 2 + ko.numel() * 2 * 2) / 1e9
    print(f"seq {L:6d}: convert {ms:7.2f} ms/layer  ({gb / ms * 1e3:.0f} GB/s)  x16 layers = {ms * 16:.0f} ms/step",
          flush=True)
    del kc, vc, ko, vo, ks, vs
    torch.cuda.empty_cache()
