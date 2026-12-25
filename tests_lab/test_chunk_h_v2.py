import os, sys, time, torch
from vllm.third_party.flash_linear_attention.ops import chunk_delta_h as mh
ext = mh._sm70_chunk_h_ext(); assert ext
tag, out = sys.argv[1], sys.argv[2]
res = {}
torch.manual_seed(0)
cases = [(3200, 48, 16, "f32"), (3190, 48, 16, "f16"), (100, 8, 8, "none"), (2144, 48, 16, "f32")]
for T, H, Hg, h0k in cases:
    k = torch.randn(1, T, Hg, 128, device="cuda").half() * 0.1; w = torch.randn(1, T, H, 128, device="cuda").half() * 0.1
    u = torch.randn(1, T, H, 128, device="cuda").half(); g = -torch.rand(1, T, H, device="cuda").cumsum(1) * 0.01
    h0 = {"f32": torch.randn(1, H, 128, 128, device="cuda") * 0.3, "f16": (torch.randn(1, H, 128, 128, device="cuda") * 0.3).half(), "none": torch.empty(0, device="cuda")}[h0k]
    e = torch.empty(0, dtype=torch.int32, device="cuda"); nt = (T + 63) // 64
    h, vn, ht = ext.chunk_h_fwd(k, w, u, g, h0, e, e, nt, True, True)
    res[f"{T}_{H}_{h0k}"] = (h.cpu(), vn.cpu(), ht.cpu())
# varlen: 3 sequences
cu = torch.tensor([0, 1000, 1037, 2900], dtype=torch.int32, device="cuda")
T, H, Hg = 2900, 48, 16
k = torch.randn(1, T, Hg, 128, device="cuda").half() * 0.1; w = torch.randn(1, T, H, 128, device="cuda").half() * 0.1
u = torch.randn(1, T, H, 128, device="cuda").half(); g = -torch.rand(1, T, H, device="cuda").cumsum(1) * 0.01
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices, prepare_chunk_offsets
ci = prepare_chunk_indices(cu.long(), 64); co = prepare_chunk_offsets(cu.long(), 64).to(torch.int32)
h, vn, ht = ext.chunk_h_fwd(k, w, u, g, torch.randn(3, H, 128, 128, device="cuda"), cu, co, len(ci), True, True)
res["varlen"] = (h.cpu(), vn.cpu(), ht.cpu())
torch.save(res, out)
T, H, Hg = 3200, 48, 16
k = torch.randn(1, T, Hg, 128, device="cuda").half() * 0.1; w = torch.randn(1, T, H, 128, device="cuda").half() * 0.1
u = torch.randn(1, T, H, 128, device="cuda").half(); g = -torch.rand(1, T, H, device="cuda").cumsum(1) * 0.01
e = torch.empty(0, dtype=torch.int32, device="cuda")
f = lambda: ext.chunk_h_fwd(k, w, u, g, torch.empty(0, device="cuda"), e, e, 50, True, True)
for _ in range(3): f()
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(20): f()
torch.cuda.synchronize(); print(f"{tag}: {(time.perf_counter()-t)/20*1e3:.3f} ms per call (T=3200, H=48)")
