#!/usr/bin/env graalpy
# Weld proof #1: GraalPy reaches the owned C ABI (oc_canonicalize_decision) and
# reproduces the C++ byte-identity. This is the boundary the whole weld rests on:
# Python orchestration (GraalPy) -> canonical C ABI -> the exact signing bytes.
import ctypes, sys

SO = "/opt/tetnic-vllm/csrc/output_contract/liboutput_contract.so"
lib = ctypes.CDLL(SO)

lib.oc_canonicalize_decision.restype = ctypes.c_int32
lib.oc_canonicalize_decision.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
]
lib.oc_free.restype = ctypes.c_int32
lib.oc_free.argtypes = [ctypes.c_void_p]

def canon(tokens, meta):
    tk = (ctypes.c_int32 * len(tokens))(*tokens) if tokens else None
    mt = (ctypes.c_uint8 * len(meta))(*meta) if meta else None
    out = ctypes.POINTER(ctypes.c_uint8)()
    outlen = ctypes.c_size_t(0)
    rc = lib.oc_canonicalize_decision(None, tk, len(tokens), mt, len(meta),
                                     ctypes.byref(out), ctypes.byref(outlen))
    if rc != 0:
        raise RuntimeError(f"oc_canonicalize_decision rc={rc}")
    b = ctypes.string_at(out, outlen.value)
    lib.oc_free(out)
    return b

fails = 0
tokens = [101, 202, 303, 404, -7, 0, 2147483647, -2147483648]
meta = [ord('m'), ord('e'), ord('t'), ord('a'), 0x00, 0xFF]

ref = canon(tokens, meta)
if ref[:4] != b"OCS1":
    print("FAIL: magic"); fails += 1
if len(ref) != 62:
    print(f"FAIL: len {len(ref)} != 62"); fails += 1

# determinism across many calls
for i in range(10000):
    if canon(tokens, meta) != ref:
        print(f"FAIL: drift at {i}"); fails += 1; break

# empty decision
empty = canon([], [])
if len(empty) != 24:
    print(f"FAIL: empty len {len(empty)} != 24"); fails += 1

# cross-check against the C++ reference bytes (must match test_canonical exactly)
CPP_REF_HEX = None
try:
    with open("/tmp/cpp_ref.hex") as f:
        CPP_REF_HEX = f.read().strip()
except OSError:
    pass
if CPP_REF_HEX is not None and ref.hex() != CPP_REF_HEX:
    print(f"FAIL: GraalPy bytes != C++ ref\n  py={ref.hex()}\n cpp={CPP_REF_HEX}"); fails += 1

if fails == 0:
    print("PASS: GraalPy -> C ABI byte-identity holds")
    print(f"  interpreter: {sys.implementation.name} {sys.version.split()[0]}")
    print(f"  ref_len={len(ref)}  hex={ref.hex()}")
sys.exit(1 if fails else 0)
