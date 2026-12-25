#!/usr/bin/env graalpy
# Full Output Contract flow driven from Python (GraalPy native C-API extension):
#   S1 capture -> S2 canonicalize -> S4 dispatch, with capture round-trip + byte-identity.
import sys, struct
sys.path.insert(0, "/opt/tetnic-vllm/csrc/output_contract")
import oc_native

REF = "4f43533101000200080000000000000065000000ca0000002f01000094010000f9ffffff00000000ffffff7f0000008006000000000000006d65746100ff"

ctx = oc_native.context_new()
tokens = [101, 202, 303, 404, -7, 0, 2147483647, -2147483648]
meta = b'meta\x00\xff'

# --- S1: capture the emerged output + KV handles ---
h = oc_native.capture(ctx, "req-1",
                      tokens,               # token_ids
                      [10, 20, 30],       # logprob_ids
                      b'think',           # reasoning
                      [1000, 1001],      # kv_gpu_gids
                      [5000],            # kv_host_gids
                      b'\xaa\xbb\xcc\xdd\xee\xff', 3,  # joined hashes, hlen=3
                      b'modelX')          # model_class
assert h >= 0, h
assert oc_native.record_count(ctx) == 1
print(f"S1 capture: handle={h}, records={oc_native.record_count(ctx)}")

# --- verify capture round-trip (tokens read back as LE i32) ---
tb = oc_native.record_tokens(ctx, h)
assert list(struct.unpack("<8i", tb)) == tokens, struct.unpack("<8i", tb)
print("S1 capture round-trip: tokens match")

# --- S2: canonicalize (byte-identity vs the shared oracle) ---
b = oc_native.canonicalize(tokens, meta)
assert b.hex() == REF, b.hex()
print("S2 canonicalize: byte-identical to oracle")

# --- S4: dispatch signed bytes + a KV envelope to a peer ---
assert oc_native.dispatch_signed(ctx, b) == 0
assert oc_native.dispatch_kv(ctx, b'OCTP\x01\x02\x03', "peer-A") == 0
print("S4 dispatch: signed + kv(peer-A) queued")

print("PASS: full S1->S2->S4 flow driven from Python (GraalPy native C-API ext)")
