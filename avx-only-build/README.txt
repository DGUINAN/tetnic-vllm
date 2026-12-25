tetnic-vllm CPU build for AVX-only x86 (Sandy Bridge: no AVX2/FMA/F16C). Claude, 2026-11-11.
Source: ff1696d8d0 (claude/188-progress, the commit forge runs). Change: avx-only.patch (2 files):
  - cmake/cpu_extension.cmake: base _C gets -mf16c only if the host has F16C; AVX2/AVX512 variants unchanged.
  - csrc/cpu/cpu_types.hpp: x86 without __AVX2__ uses the portable scalar vec_op (correct, slower).
Build (on the AVX-only host itself, so -march=native matches): see build.sh. Apply with: patch -p1 < avx-only.patch
Status: 22:3x stopped for the night. Build OK, but import vllm._C still SIGILLs inside _C load-time init (dnnl_ext fix applied, not sufficient; no AVX2 ops directly in _GLOBAL__sub_I_*; next: crash address via core or gdb elsewhere). Nothing running.
