#!/usr/bin/env graalpy
# GraalPy ctypes throughput + JIT tier-up curve for the C ABI call.
import ctypes, time, sys
SO = "/opt/tetnic-vllm/csrc/output_contract/liboutput_contract.so"
lib = ctypes.CDLL(SO)
lib.oc_canonicalize_decision.restype = ctypes.c_int32
lib.oc_canonicalize_decision.argtypes = [ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t)]
lib.oc_free.restype = ctypes.c_int32
lib.oc_free.argtypes = [ctypes.c_void_p]

tokens = [101, 202, 303, 404, -7, 0, 2147483647, -2147483648]
meta = [109, 101, 116, 97, 0, 255]

def canon_call():
    tk = (ctypes.c_int32 * 8)(*tokens)
    mt = (ctypes.c_uint8 * 6)(*meta)
    out = ctypes.POINTER(ctypes.c_uint8)()
    ol = ctypes.c_size_t(0)
    lib.oc_canonicalize_decision(None, tk, 8, mt, 6, ctypes.byref(out), ctypes.byref(ol))
    b = ctypes.string_at(out, ol.value)
    lib.oc_free(out)
    return b

print(f"GraalPy {sys.version.split()[0]} — ctypes -> C ABI tier-up curve")
chunk = 20000
prev = None
for c in range(12):
    t0 = time.perf_counter()
    for _ in range(chunk):
        canon_call()
    t1 = time.perf_counter()
    ns = (t1 - t0) * 1e9 / chunk
    drop = "" if prev is None else f"  ({(prev-ns)/prev*100:+.0f}% vs prev)"
    print(f"  chunk {c:2d} (calls {chunk*(c+1):>8}): {ns:8.1f} ns/call{drop}")
    prev = ns

# steady-state throughput
N = 500000
t0 = time.perf_counter()
for _ in range(N):
    canon_call()
t1 = time.perf_counter()
ns = (t1 - t0) * 1e9 / N
print(f"GraalPy steady-state: {N} calls, {ns:.1f} ns/call  ({1000.0/ns:.2f} M calls/s)")
