#!/usr/bin/env python3
"""Which GPU kernels does a served config actually run, and where is their source?

usage: nsys_kernel_inventory.py REPORT.nsys-rep [PHASES.results] [--tsv OUT.tsv]

Input: an nsys report captured with --cuda-graph-trace=node (kernels inside
CUDA-graph replays are listed one by one). Optional: the workload's results
file with lines "PHASE <name> <t0_epoch_ns> <t1_epoch_ns> ..." to attribute
each kernel to the workload phases that ran it.

Every kernel is classified by the tree that defines it:
  tetnic      csrc/{kv_core,kv_offload,gdn_chunk_sm70} or tetnic Triton/Python
  vllm        vLLM upstream csrc/ (built from 1Cat's copy of it)
  1cat        only in 1Cat-vLLM's csrc/ (the vendoring candidates)
  fa-v100     the patched flash-attention-v100 fork 1Cat's CMake fetches
  triton-py   a @triton.jit kernel in vllm/ (upstream or tetnic, see file)
  inductor    torch.compile generated (triton_poi_/triton_red_/triton_per_)
  torch, cublas, nccl   the libraries
This replaces a static scan of op names (tetnic 1CAT-INVENTORY.md): an op
referenced in Python is not proof prod runs it. Wrapping torch.ops in Python
to count calls would miss graph replays and break torch.compile graphs.
"""
import argparse
import os
import re
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]  # tetnic tree
ONECAT = Path(os.environ.get("ONECAT_SRC", Path.home() / "build/onecat-C"))
TETNIC_OWN = ("csrc/kv_core", "csrc/kv_offload", "csrc/gdn_chunk_sm70")

ap = argparse.ArgumentParser()
ap.add_argument("report")
ap.add_argument("phases", nargs="?")
ap.add_argument("--tsv")
ap.add_argument(
    "--libs",
    nargs="*",
    default=None,
    help="shared libraries to search for kernel symbols (default: the "
    "vllm package's *.so plus flash_attn_v100 / flash_qla in the same venv)",
)
args = ap.parse_args()

db = args.report.replace(".nsys-rep", ".sqlite")
if not os.path.exists(db):
    subprocess.run(
        ["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, args.report],
        check=True,
    )
con = sqlite3.connect(db)
strings = dict(con.execute("select id, value from StringIds"))
t_session = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]

phases = []  # (name, t0, t1) in session-relative ns
if args.phases:
    for line in open(args.phases, errors="replace"):
        m = re.search(r"PHASE (\S+) (\d+) (\d+)", line)
        if m:
            phases.append((m[1], int(m[2]) - t_session, int(m[3]) - t_session))


def phase_of(t):
    for name, t0, t1 in phases:
        if t0 <= t <= t1:
            return name
    return "-"


def default_libs():
    import sysconfig

    site = Path(sysconfig.get_paths()["purelib"])
    libs = list((HERE / "vllm").rglob("*.so"))
    libs += list(site.glob("flash_attn_v100/*.so")) + list(site.glob("flash_qla*.so"))
    return [str(x) for x in libs]


# Which binary holds each kernel: exact mangled-name match against the
# entry symbols in each library's fatbin (anonymous-namespace kernels carry a
# per-translation-unit hash, so two builds of the same source differ).
sym_lib = defaultdict(list)
for lib in args.libs if args.libs is not None else default_libs():
    out = subprocess.run(["cuobjdump", "-symbols", lib], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "STO_ENTRY" in line:
            sym_lib[line.split()[-1]].append(os.path.basename(lib))

# Aggregate by demangled name.
agg = defaultdict(
    lambda: {"n": 0, "ms": 0.0, "graph": 0, "phases": set(), "short": "", "libs": set()}
)
for s, e, dem, short, node, mangled in con.execute(
    "select start, end, demangledName, shortName, graphNodeId, mangledName"
    " from CUPTI_ACTIVITY_KIND_KERNEL"
):
    a = agg[strings.get(dem, str(dem))]
    a["libs"].update(sym_lib.get(strings.get(mangled, ""), ()))
    a["n"] += 1
    a["ms"] += (e - s) / 1e6
    a["graph"] += node is not None
    a["short"] = strings.get(short, str(short))
    if phases:
        a["phases"].add(phase_of(s))


def base_name(demangled, short):
    """Identifier that source code would contain."""
    m = re.search(r"turbomind::gemm::gemm_kernel", demangled)
    if m:
        return "gemm_kernel"
    m = re.search(r"cutlass::Kernel2?<(\w+)", demangled)
    if m:
        return m[1]
    name = short.split("<")[0].split("(")[0].strip()
    return name.split("::")[-1].split()[-1]


def library(dem):
    if dem.startswith("nccl"):
        return "nccl"
    if re.match(r"(void )?(cublas|cutlass::Kernel2<cutlass_70|sm70_xmma|volta_)", dem) or "cublasLt" in dem:
        return "cublas"
    if re.match(r"triton_(poi|red|per)_", dem):
        return "inductor"
    if re.search(r"\bat::native::|\bc10::|\bat::cuda::", dem):
        return "torch"
    return None


# Index source trees once: identifier -> files.
SRC_EXT = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".py"}
trees = [
    ("tetnic-csrc", HERE / "csrc"),
    ("tetnic-py", HERE / "vllm"),
    ("1cat-csrc", ONECAT / "csrc"),
    ("fa-v100", ONECAT / ".deps/vllm-flash-attn-src/csrc"),
    ("tetnic-fa", HERE / "flash-attention-v100"),  # in-tree FA-V100 sidecar
]
wanted = {}
for dem, a in agg.items():
    if not library(dem):
        wanted[dem] = base_name(dem, a["short"])
names = set(wanted.values())
hits = defaultdict(lambda: defaultdict(list))  # name -> tree -> [files]
namespaces = defaultdict(set)  # tree -> namespace names declared there
pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b") if names else None
for tag, root in trees:
    if not pat or not root.exists():
        continue
    for p in root.rglob("*"):
        if p.suffix not in SRC_EXT or not p.is_file():
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        for decl in re.findall(r"\bnamespace\s+([\w:]+)", text):
            namespaces[tag].update(x for x in decl.split("::") if x)
        for n in set(pat.findall(text)):
            # a definition, not just a mention: kernel/def/function signature
            if re.search(rf"(__global__[^;{{]*\b{re.escape(n)}\b|\bdef {re.escape(n)}\b|\b{re.escape(n)}\s*\()", text):
                hits[n][tag].append(str(p))


def classify(dem, a):
    lib = library(dem)
    if lib:
        return lib, ""
    n = wanted[dem]
    h = hits.get(n, {})
    # Triton JIT kernels have bare names (no "void", no signature); a CUDA
    # file may only mention the name in a comment ("rewrite of ...").
    if "(" not in dem and "<" not in dem and h.get("tetnic-py"):
        return "triton-py", h["tetnic-py"][0]
    if n == "gemm_kernel" and "turbomind" in dem:
        f = [x for x in h.get("1cat-csrc", []) if "turbomind" in x]
        return "1cat", "csrc/sm70_turbomind/lmdeploy/ (TurboMind SM70 GEMM)" if not f else f[0]
    # Same kernel name in several trees (e.g. vLLM's custom all-reduce, which
    # 1Cat rewrote): a namespace only 1Cat declares decides it.
    own_ns = namespaces["tetnic-csrc"] | namespaces["tetnic-fa"]
    ns_1cat = [x for x in re.findall(r"(\w+)::", dem) if x in namespaces["1cat-csrc"] and x not in own_ns]
    if ns_1cat and h.get("1cat-csrc"):
        return "1cat", h["1cat-csrc"][0] + f"  (namespace {ns_1cat[0]})"
    tc = h.get("tetnic-csrc", [])
    if any(t in f for f in tc for t in TETNIC_OWN):
        return "tetnic", next(f for f in tc if any(t in f for t in TETNIC_OWN))
    if h.get("fa-v100"):
        return "fa-v100", h["fa-v100"][0]
    if h.get("tetnic-fa"):
        return "fa-v100", h["tetnic-fa"][0]
    if tc:
        return "vllm", tc[0]
    if h.get("1cat-csrc"):
        return "1cat", h["1cat-csrc"][0]
    if h.get("tetnic-py"):
        return "triton-py", h["tetnic-py"][0]
    return "unknown", ""


def rel(path):
    for root in (HERE, ONECAT):
        try:
            return str(Path(path).relative_to(root))
        except ValueError:
            pass
    return path


rows = []
for dem, a in agg.items():
    origin, src = classify(dem, a)
    also = sorted(t for t in hits.get(wanted.get(dem, ""), {}) if t not in ("tetnic-py",))
    src = rel(src) + (f"  [defined in: {' '.join(also)}]" if len(also) > 1 else "")
    lib = ",".join(sorted(x.split(".")[0] for x in a["libs"])) or "-"
    rows.append((origin, a["ms"], a["n"], a["graph"], ",".join(sorted(a["phases"])), lib, src, dem))
rows.sort(key=lambda r: (r[0], -r[1]))

total = sum(r[1] for r in rows)
by_origin = defaultdict(lambda: [0, 0.0])
for r in rows:
    by_origin[r[0]][0] += 1
    by_origin[r[0]][1] += r[1]
print(f"{len(rows)} distinct kernels, {total / 1e3:.1f} s GPU time (both ranks)")
if phases:
    print("phases:", ", ".join(f"{n} {(t1 - t0) / 1e9:.1f}s" for n, t0, t1 in phases))
print("\norigin      kernels   GPU s   share")
for o, (k, ms) in sorted(by_origin.items(), key=lambda x: -x[1][1]):
    print(f"{o:10s} {k:8d} {ms / 1e3:7.1f} {100 * ms / total:6.1f}%")
print()
for origin, ms, n, g, ph, lib, src, dem in rows:
    if origin in ("torch", "inductor", "cublas", "nccl"):
        continue
    print(f"[{origin}] {ms:9.1f} ms {n:7d} (graph {g:6d}) {ph}\n    bin {lib}  src {src}\n    {dem[:160]}")
if args.tsv:
    with open(args.tsv, "w") as f:
        f.write("origin\tgpu_ms\tlaunches\tgraph_launches\tphases\tbinary\tsource\tkernel\n")
        for r in rows:
            f.write("\t".join(str(x) if not isinstance(x, float) else f"{x:.2f}" for x in r) + "\n")
    print(f"\nwrote {args.tsv}")
