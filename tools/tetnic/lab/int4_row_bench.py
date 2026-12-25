"""Microbench: one INT4 per-token-head verify row (q_len 8) at long context, 2D vs split-K (3D).
Runs next to prod on spare VRAM (~200 MB). Values are random: timing does not depend on them.
usage: python int4_row_bench.py [seq_len ...]"""
import sys, time, torch
from vllm.v1.attention.ops.int4_per_token_head import unified_attention_int4

HQ, HKV, D, BS = 24, 4, 256, 3200
dev = "cuda"


def bench(seq_len, q_len=8, splitk=True, segs=16, iters=20):
    nb = -(-seq_len // BS)
    kc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    ks = (torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3)
    vs = (torch.rand(nb, BS, HKV, device=dev) * 0.01 + 1e-3)
    q = torch.randn(q_len, HQ, D, dtype=torch.float16, device=dev)
    out = torch.empty_like(q)
    bt = torch.arange(nb, dtype=torch.int32, device=dev)[None, :]
    kw = {}
    if splitk:
        kw = dict(seq_threshold_3D=128 // HKV, num_par_softmax_segments=segs,
                  softmax_segm_output=torch.empty(32, HQ, segs, D, dtype=torch.float32, device=dev),
                  softmax_segm_max=torch.empty(32, HQ, segs, dtype=torch.float32, device=dev),
                  softmax_segm_expsum=torch.empty(32, HQ, segs, dtype=torch.float32, device=dev))

    def run():
        unified_attention_int4(
            q, kc, vc, out, cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=dev),
            max_seqlen_q=q_len, seqused_k=torch.tensor([seq_len], dtype=torch.int32, device=dev),
            max_seqlen_k=seq_len, softmax_scale=D ** -0.5, window_size=(-1, -1), block_table=bt, softcap=0.0,
            sinks=None, alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None, output_scale=None,
            mm_prefix_range=None, k_scale_cache=ks, v_scale_cache=vs, **kw)

    run(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


for L in [int(x) for x in sys.argv[1:]] or [8000, 32000, 82000]:
    print(f"seq {L:6d}: 2D {bench(L, splitk=False):8.2f} ms   splitK16 {bench(L):8.2f} ms   "
          f"q1 splitK16 {bench(L, q_len=1):7.2f} ms  (per attention layer, q_len 8)", flush=True)
