"""Unit test of vllm/v1/worker/tetnic_laya.py without a server (any backend; on amd5900 the device layer is RAM)."""
import importlib
import os
import threading

os.environ["VLLM_TETNIC_LAYA_RUNNER"] = ""
os.environ["VLLM_TETNIC_LAYA_RESERVE_MIB"] = "0"  # borrow-per-round paths first; reserve mode tested below
from vllm.v1.worker import tetnic_laya as L  # noqa: E402

GOOD = {"context_state": "user wants a fast answer", "choices": ["a", "b", "c"]}
fails = []


def expect_code(req, code, model=None):
    try:
        L.run_round(model, req, None)
        fails.append(f"{code}: no error")
    except L.LayaError as e:
        if e.code != code:
            fails.append(f"expected {code}, got {e.code}: {e}")
        return e


# 1. no runner -> model_absent, capabilities model false
L._runner_loaded = False
expect_code(GOOD, "model_absent")
caps = L.capabilities()
assert caps["model"] is False and caps["max_choices"] == 20, caps

# 2. probe runner
os.environ["VLLM_TETNIC_LAYA_RUNNER"] = "probe"
L._runner_loaded = False
expect_code({"context_state": "x", "choices": ["only"]}, "bad_request")
expect_code({"context_state": "x", "choices": [str(i) for i in range(21)]}, "bad_request")
expect_code({"context_state": 3, "choices": ["a", "b"]}, "bad_request")
out = L.run_round(None, dict(GOOD, probe_vram_mib=64, probe_ms=10), None)
assert out["model"] is False and out["result"] is None and out["probe"]["probe"] is True, out
assert out["restored_exact"] is True and out["lent_mib"] == 0, out
print("probe round:", {k: out[k] for k in ("backend", "pause_ms", "phases_ms", "borrowed_mib", "slack_mib")})

# 3. too_slow: probe asks for longer than the ceiling
expect_code(dict(GOOD, probe_vram_mib=16, probe_ms=10_000), "too_slow")
expect_code(dict(GOOD, probe_vram_mib=16, probe_ms=50, max_pause_ms=20), "too_slow")  # caller may ask for less


# 4. no_vram / lend + exact restore with a fake model (slack forced small)
class FakeModel:
    def __init__(self, lendable):
        self.owner = list(range(10))
        self._lendable = lendable
        self.calls = []

    def tetnic_space_lendable(self):
        return self._lendable

    def tetnic_space_lend(self, nbytes):
        self.calls.append(("lend", nbytes))
        snap = list(self.owner)
        self.owner[-3:] = [-1, -1, -1]
        return nbytes, snap

    def tetnic_space_restore(self, snap):
        self.calls.append(("restore",))
        self.owner = list(snap)
        return {"restored_exact": self.owner == snap}


d = L.dev()
real_slack = d.slack
d.slack = lambda: 32 << 20  # pretend only 32 MiB is free
try:
    expect_code(dict(GOOD, probe_vram_mib=512, probe_ms=5), "no_vram", model=None)
    expect_code(dict(GOOD, probe_vram_mib=512, probe_ms=5), "no_vram", model=FakeModel(lendable=100 << 20))
    # one inference, nothing more: a 5 ms round may not pay a ~29 ms restore ...
    expect_code(dict(GOOD, probe_vram_mib=256, probe_ms=5), "too_slow", model=FakeModel(lendable=4 << 30))
    # ... a 150 ms round may (ceiling min(250, 225) >= 150 + 29)
    m = FakeModel(lendable=4 << 30)
    out = L.run_round(m, dict(GOOD, probe_vram_mib=256, probe_ms=150), None)
    assert m.calls[0][0] == "lend" and m.calls[-1] == ("restore",), m.calls
    assert out["lent_mib"] > 0 and out["restored_exact"] is True and m.owner == list(range(10)), out
    print("lend round:", {k: out[k] for k in ("pause_ms", "phases_ms", "lent_mib", "restored_exact")})
    # restore runs even when the runner fails
    m2 = FakeModel(lendable=4 << 30)
    orig = L.ProbeRunner.decide
    L.ProbeRunner.decide = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("runner crashed"))
    try:
        L.run_round(m2, dict(GOOD, probe_vram_mib=256, probe_ms=150), None)
        fails.append("runner crash not raised")
    except RuntimeError:
        assert m2.calls[-1] == ("restore",) and m2.owner == list(range(10)), m2.calls
    finally:
        L.ProbeRunner.decide = orig

    # reserve mode: lent once at warm-up, rounds do no memory work
    L.RESERVE_MIB = 128
    m3 = FakeModel(lendable=4 << 30)
    info = L.reserve(m3, None)
    assert info.get("reserved_mib") == 128 and m3.calls and m3.calls[0][0] == "lend", (info, m3.calls)
    for _ in range(3):
        out = L.run_round(m3, dict(GOOD, probe_vram_mib=100, probe_ms=5), None)
        assert out["reserved"] is True and out["lent_mib"] == 0, out
    assert [c[0] for c in m3.calls] == ["lend"], m3.calls  # one lend, never a restore
    print("reserve rounds:", {k: out[k] for k in ("pause_ms", "phases_ms", "reserved", "lent_mib")}, info)
    L.RESERVE_MIB, L._reserve, L._reserve_info = 0, None, {}
finally:
    d.slack = real_slack

# 5. busy: a second round while one runs
gate = threading.Event()
orig = L.ProbeRunner.decide


def slow(self, *a, **k):
    gate.wait(5)
    return {"probe": True}


L.ProbeRunner.decide = slow
t = threading.Thread(target=lambda: L.run_round(None, dict(GOOD, probe_vram_mib=1, probe_ms=1), None))
t.start()
import time  # noqa: E402
time.sleep(0.2)
expect_code(dict(GOOD, probe_vram_mib=1, probe_ms=1), "busy")
gate.set()
t.join()
L.ProbeRunner.decide = orig

# 6. a real runner that returns a bad index is not trusted
class BadRunner:
    real, vram_bytes, est_ms = True, 1 << 20, 1.0

    def decide(self, *a):
        return {"index": 7}


L._runner, L._runner_loaded = BadRunner(), True
expect_code(GOOD, "internal")

print("FAILS:", fails if fails else "none")
