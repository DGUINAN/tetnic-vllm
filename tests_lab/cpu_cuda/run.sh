#!/bin/bash
# The kernel header as it is, except that the two mma instructions call the emulated one.
set -e
here=$(cd "$(dirname "$0")" && pwd); src=${1:-$here/../../csrc/attention_sm70}; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
python3 - "$src" "$t" <<'P'
import re, sys
src, out = sys.argv[1:]
for name in ("prefill_attn_v2.cuh", "prefill_attn_v3.cuh"):
    s = open(f"{src}/{name}").read().replace("#include <cuda_fp16.h>", "")
    if name == "prefill_attn_v2.cuh":  # only its SegArgs is needed
        s = "#pragma once\nnamespace tetnic_attn_v2 {\n" + re.search(r"struct SegArgs \{.*?\n\};", s, re.S)[0] + "\n}\n"
    else:
        s, n = re.subn(r'asm\(\s*"mma\.sync\.aligned\.m8n8k4\.row\.(col|row).*?\);\n',
                       lambda m: f'cpu_cuda::mma884(d, a, b, {"true" if m[1] == "col" else "false"});\n', s, flags=re.S)
        assert n == 2, n
    open(f"{out}/{name}", "w").write(s)
P
g++ -std=c++17 -O2 -Wno-unknown-pragmas -I"$t" -I"$here" "$here/prefill_attn_v3_cpu.cpp" -o "$t/run" && time "$t/run"
