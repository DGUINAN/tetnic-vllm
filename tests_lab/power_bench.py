"""v2 / v3 / 79T prefill attention, sustained blocks (~4 s each), prod shape TP=1 (24 q / 4 kv heads), Q4096.
Run under a power/clock setting chosen by power_bench.sh (tetnic attn v3, 2026-11-09)."""
import os, sys, time, torch
sys.path.insert(0, "/opt/tetnic-vllm/tests_lab")
from bench_sm70_79t_q4096 import run_79t
import importlib.util
spec = importlib.util.spec_from_file_location("vllm._prefill_attn_sm70_C",
    "/opt/tetnic-vllm/vllm/_prefill_attn_sm70_C.cpython-312-x86_64-linux-gnu.so")
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
torch.ops.load_library(os.path.expanduser("~/src/wt-79t/build/sm70_79t/tetnic_sm70_79t.so"))
ops79 = torch.ops._tetnic_79t
Q, HQ, HKV, D, SC = 4096, 24, 4, 256, 0.0625
BLOCK = float(os.environ.get("TF_BLOCK", "1.6e14"))
torch.manual_seed(0)
for kv in (32768, 131072):
    q = torch.randn(1, Q, HQ, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, kv, HKV, D, device="cuda", dtype=torch.float16)
    v = torch.randn(1, kv, HKV, D, device="cuda", dtype=torch.float16)
    o = torch.empty_like(q)
    flops = 4 * HQ * D * (Q * (kv - Q) + Q * (Q + 1) / 2)
    it = max(1, int(BLOCK // flops) + 1)
    fns = {"v2": lambda: ext.prefill_attn_v2_fwd(q, k, v, o, SC, True),
           "v3": lambda: ext.prefill_attn_v3_fwd(q, k, v, o, SC, True),
           "79t": lambda: run_79t(ops79, q, k, v, o)}
    best = {n: 1e9 for n in fns}
    for _ in range(2):
        for n, fn in fns.items():
            fn(); torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(it): fn()
            torch.cuda.synchronize(); best[n] = min(best[n], (time.perf_counter() - t0) / it)
    print(f"  KV {kv:6d}: " + "  ".join(f"{n} {flops / best[n] / 1e12:5.1f} TF" for n in fns), flush=True)
    del q, k, v, o; torch.cuda.empty_cache()
