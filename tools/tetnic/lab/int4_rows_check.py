"""Check int8_decode_rows(int4=...) (SM70 int4z kernel on mixed-batch short rows) against the Triton
INT4 per-token-head kernel, same random packed cache. Also time both at long context."""
import time, torch
from vllm.v1.attention.ops.int4_per_token_head import unified_attention_int4
from vllm.v1.attention.backends.flash_attn_v100 import int8_decode_rows
from vllm.v1.attention.ops import sm70_int8_decode as k8

HQ, HKV, D, BS = 24, 4, 256, 3200
dev = "cuda"
torch.manual_seed(0)
k8.reserve(torch.device(dev), 8 * 8 * k8.default_max_parts(torch.device(dev), HKV, 8), HQ, 1)


def make(nb):
    kc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 255, (nb, BS, HKV, D // 2), dtype=torch.uint8, device=dev)
    # scales as the writer stores them: fp32 with the zero point in the low 4 mantissa bits
    s = (torch.rand(nb, BS, HKV, device=dev) * 0.02 + 5e-3)
    zp = torch.randint(0, 16, s.shape, device=dev, dtype=torch.int32)
    ks = ((s.view(torch.int32) & -16) | zp).view(torch.float32)
    s2 = (torch.rand(nb, BS, HKV, device=dev) * 0.02 + 5e-3)
    vs = ((s2.view(torch.int32) & -16) | zp.flip(0)).view(torch.float32)
    return kc, vc, ks, vs


def triton_row(q, kc, vc, ks, vs, bt, L):
    out = torch.empty_like(q)
    n = q.shape[0]
    unified_attention_int4(
        q, kc, vc, out, cu_seqlens_q=torch.tensor([0, n], dtype=torch.int32, device=dev),
        max_seqlen_q=n, seqused_k=torch.tensor([L], dtype=torch.int32, device=dev), max_seqlen_k=L,
        softmax_scale=D ** -0.5, window_size=(-1, -1), block_table=bt, softcap=0.0, sinks=None,
        alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None, output_scale=None, mm_prefix_range=None,
        k_scale_cache=ks, v_scale_cache=vs)
    return out


# batch: three requests (q_len 8 @ 20k, 3 @ 5k, 20 @ 12k) laid out back to back, disjoint pages
lens, qls = [20000, 5000, 12000], [8, 3, 20]
nbs = [-(-L // BS) for L in lens]
kc, vc, ks, vs = make(sum(nbs))
bt = torch.zeros(3, max(nbs), dtype=torch.int32, device=dev)
o = 0
for i, nb in enumerate(nbs):
    bt[i, :nb] = torch.arange(o, o + nb, dtype=torch.int32); o += nb
qsl = [0]
for n in qls:
    qsl.append(qsl[-1] + n)
q = torch.randn(qsl[-1], HQ, D, dtype=torch.float16, device=dev)
out = torch.zeros_like(q)
int8_decode_rows(q, kc, vc, bt, torch.tensor(lens, dtype=torch.int32, device=dev), qsl, [0, 1, 2], out,
                 D ** -0.5, int4=dict(k_scale_cache=ks, v_scale_cache=vs, zones=None))
torch.cuda.synchronize()
for i in range(3):
    ref = triton_row(q[qsl[i]:qsl[i + 1]], kc, vc, ks, vs, bt[i:i + 1], lens[i]).float()
    got = out[qsl[i]:qsl[i + 1]].float()
    err = (got - ref).abs().max().item(); rel = ((got - ref).norm() / ref.norm()).item()
    print(f"req {i} q_len {qls[i]:2d} seq {lens[i]:6d}: max |diff| {err:.3e} rel {rel:.3e}")
    assert rel < 2e-2, rel

# timing at 82k, one q_len 8 row
L = 82000; nb = -(-L // BS)
kc, vc, ks, vs = make(nb)
bt1 = torch.arange(nb, dtype=torch.int32, device=dev)[None]
q8 = torch.randn(8, HQ, D, dtype=torch.float16, device=dev); o8 = torch.empty_like(q8)
sl = torch.tensor([L], dtype=torch.int32, device=dev)
for name, fn in (("triton 2D", lambda: triton_row(q8, kc, vc, ks, vs, bt1, L)),
                 ("int4z rows", lambda: int8_decode_rows(q8, kc, vc, bt1, sl, [0, 8], [0], o8, D ** -0.5,
                                                         int4=dict(k_scale_cache=ks, v_scale_cache=vs, zones=None)))):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    print(f"seq {L} q_len 8 {name}: {(time.perf_counter() - t) / 20 * 1e3:.2f} ms per layer")
