#!/usr/bin/env python3
"""Where does prefill GPU time go, by layer type? (tetnic, 2026-10-02)

usage: nsys_prefill_breakdown.py REPORT.(nsys-rep|sqlite) PHASES.results [PHASE ...]

Sums GPU kernel time per category inside each workload phase (lines
"PHASE <name> <t0_epoch_ns> <t1_epoch_ns> ..." in the results file), over
all GPUs. Categories come from kernel names:

  attention   full-attention prefill/verify (Split-D, FA-V100, tetnic attention_sm70)
  gdn         GDN / linear attention (chunk_h/chunk_o, FLA Triton kernels, conv1d, recover)
  gemm        dense projections (TurboMind, CUTLASS, cuBLAS gemm/gemv, FP8 dequant)
  allreduce   NCCL and the custom all-reduce
  norm/act    RMSNorm, SiLU/activations, rotary, elementwise (Inductor, torch)
  other       the rest (sampling, copies, KV writes, ...)

Purpose: decide whether faster attention (79T-class) or faster GDN prefill
is the bigger lever at long context (design doc 2026-10-02).
"""
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict

RULES = [
    ("attention", r"splitd|flash_fwd|flash::|fmha|flash_attn|prefill_attn|attention_sm70|"
                  r"fwd_kernel|_attn_|paged_attention|sm70_d256|bm32|tetnic_attn"),
    ("gdn", r"chunk_h|chunk_o|chunk_gated|gated_delta|fused_recurrent|chunk_scaled_dot|"
            r"solve_tril|recompute_w_u|chunk_local_cumsum|l2norm|causal_conv1d|conv1d|"
            r"chunk_fwd|kkt|gdn|mamba|ssm|recover"),
    ("allreduce", r"nccl|all_reduce|allreduce|cross_device_reduce|sm70_tile_runtime"),
    ("gemm", r"gemm|gemv|turbomind|cutlass|sm70_fp8|dequant|cublas|sgemm|hgemm|volta_h|"
             r"_tc_|Kernel2|splitKreduce|fp8_sm70"),
    ("norm/act", r"rms|norm|silu|act_and_mul|gelu|rotary|triton_poi|triton_red|triton_per|"
                 r"elementwise|vectorized|reduce_kernel"),
]


def category(name):
    low = name.lower()
    for cat, pat in RULES:
        if re.search(pat, low):
            return cat
    return "other"


def main():
    report, phases_file = sys.argv[1], sys.argv[2]
    wanted = set(sys.argv[3:])
    db = report if report.endswith(".sqlite") else report.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true",
                        "-o", db, report], check=True)
    con = sqlite3.connect(db)
    strings = dict(con.execute("select id, value from StringIds"))
    t_session = con.execute(
        "select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    phases = []
    for line in open(phases_file, errors="replace"):
        m = re.search(r"PHASE (\S+) (\d+) (\d+)", line)
        if m and (not wanted or m.group(1) in wanted):
            phases.append((m.group(1), int(m.group(2)) - t_session,
                           int(m.group(3)) - t_session))
    if not phases:
        sys.exit("no matching PHASE lines")
    for name, t0, t1 in phases:
        per_cat = defaultdict(int)
        per_kernel = defaultdict(int)
        rows = con.execute(
            "select start, end, coalesce(demangledName, shortName), shortName "
            "from CUPTI_ACTIVITY_KIND_KERNEL where start >= ? and end <= ?", (t0, t1))
        for start, end, dem, short in rows:
            kname = strings.get(dem, "") or strings.get(short, "")
            cat = category(kname)
            per_cat[cat] += end - start
            per_kernel[(cat, kname[:90])] += end - start
        total = sum(per_cat.values()) or 1
        print(f"== phase {name}: wall {(t1 - t0) / 1e9:.1f} s, GPU kernel time "
              f"{total / 1e9:.1f} s (all GPUs)")
        for cat, t in sorted(per_cat.items(), key=lambda x: -x[1]):
            print(f"   {cat:10s} {t / 1e9:8.2f} s  {100 * t / total:5.1f}%")
        print("   top kernels:")
        for (cat, k), t in sorted(per_kernel.items(), key=lambda x: -x[1])[:12]:
            print(f"     {100 * t / total:5.1f}%  {cat:10s} {k}")


if __name__ == "__main__":
    main()
