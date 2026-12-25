"""2026-11-07: verify attention time per layer call, one-V100 shapes (24 q / 4 kv heads,
D 256, q=8, batch 1): SM70 INT8 kernel (prod) vs SM70 INT4+zones kernel vs Triton INT4+zones."""
import os, torch
from vllm.v1.attention.ops.sm70_int8_decode import int8_decode, int4z_decode
from vllm.v1.attention.ops.int4_per_token_head import unified_attention_int4
from vllm.v1.attention.ops.kv_zone_shadow import ZoneShadow
dev = "cuda"; HQ, HKV, D = 24, 4, 256; QL = 8
SIZES = [int(x) for x in os.environ.get("SIZES", "32768,131072,262144").split(",")]
def bench(fn, iters=20):
    fn(); torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(iters):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]
for ctx in SIZES:
    q = torch.randn(QL, HQ, D, dtype=torch.float16, device=dev)
    qsl = torch.tensor([0, QL], dtype=torch.int32, device=dev); sl = torch.tensor([ctx], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    # INT8 (prod layout: row = 256 codes + fp32 scale), page 1616
    BS8 = 1616; nb8 = -(-ctx // BS8)
    raw8 = torch.randint(-127, 127, (nb8, BS8, HKV, D + 4), dtype=torch.int8, device=dev)
    raw8.view(torch.uint8)[..., D:D + 4] = torch.tensor([0, 0, 0x80, 0x3b], dtype=torch.uint8, device=dev)  # ~0.0039
    bt8 = torch.arange(nb8, dtype=torch.int32, device=dev)[None]
    t8 = bench(lambda: int8_decode(q, raw8, raw8, bt8, sl, qsl, out, D ** -0.5))
    del raw8
    # INT4 + zones, kernel page 808
    BS4 = 808; nb4 = -(-ctx // BS4)
    kc = torch.randint(0, 255, (nb4, BS4, HKV, D // 2), dtype=torch.uint8, device=dev); vc = kc.clone()
    ks = torch.full((nb4, BS4, HKV), 0.01, dtype=torch.float32, device=dev); vs = ks.clone()
    sh = torch.full((nb4,), -1, dtype=torch.int32, device=dev)
    recent = 16384; win = list(range(0, 1)) + list(range((ctx - recent) // BS4, nb4))
    zs = ZoneShadow(sh, len(win), BS4, HKV, D, 64, recent, dev)
    for i, b in enumerate(win): sh[b] = i
    bt4 = torch.arange(nb4, dtype=torch.int32, device=dev)[None]
    t4 = bench(lambda: int4z_decode(q, kc, vc, ks, vs, zs, bt4, sl, qsl, out, D ** -0.5))
    t4n = bench(lambda: int4z_decode(q, kc, vc, ks, vs, None, bt4, sl, qsl, out, D ** -0.5))
    tt = bench(lambda: unified_attention_int4(q, kc, vc, out, cu_seqlens_q=qsl, max_seqlen_q=QL, seqused_k=sl,
        max_seqlen_k=ctx, softmax_scale=D ** -0.5, window_size=(-1, -1), block_table=bt4, softcap=0.0, sinks=None,
        alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None, output_scale=None, mm_prefix_range=None,
        k_scale_cache=ks, v_scale_cache=vs, zones=zs), iters=5)
    print(f"ctx {ctx:>6}: sm70 INT8 {t8:7.3f} ms | sm70 INT4+zones {t4:7.3f} ms (no zones {t4n:7.3f}) | triton INT4+zones {tt:8.2f} ms", flush=True)
    del kc, vc, zs; torch.cuda.empty_cache()
