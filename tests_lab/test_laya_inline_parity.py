# SPDX-License-Identifier: Apache-2.0
"""Intent: the in-tree Laya model (tetnic_laya_model, no `laya` package) answers exactly as laya.load did, from local
weights only. Run: VLLM_TETNIC_LAYA_WEIGHTS=<dir> python tests_lab/test_laya_inline_parity.py
Step 1 (inline) runs with HF offline + an empty HF_HOME and asserts the laya package was never imported;
step 2 (package) runs only if laya is installed, as the reference. Exit 0 = identical."""
import json, os, subprocess, sys, tempfile

CASES = [
    ("I was charged twice for my subscription this month, please refund one.", ["billing", "hardware", "other"]),
    ("The fan on my laptop makes a grinding noise and it overheats.", ["billing", "hardware", "other"]),
    ("Ich wurde doppelt belastet und möchte eine Rückerstattung.", ["billing", "hardware", "shipping", "account", "other", "legal"]),
    ("我的包裹还没有到，已经两周了。", ["billing", "shipping", "other"]),
    ("Can you reset my password? I am locked out.", ["billing", "hardware", "shipping", "account", "other", "legal"]),
    ("Order #1182: the screen arrived cracked and support never replied. " * 6, ["refund", "replace", "escalate", "ignore"]),
    ("pick a colour", ["red", "orange", "yellow", "green", "blue", "indigo", "violet", "black", "white", "grey", "brown", "pink"]),
]

CHILD = r"""
import json, os, sys
sys.path.insert(0, os.getcwd())
from vllm.v1.worker.tetnic_laya_runner import LayaRunner
r = LayaRunner(os.environ["VLLM_TETNIC_LAYA_WEIGHTS"])
out = {}
for ck in r.checkpoints:
    for i, (s, ch) in enumerate(json.loads(os.environ["CASES"])):
        d = r.decide(s, ch, "Which option best fits the state?", None, checkpoint=ck)
        out[f"{ck}/{i}"] = {k: d.get(k) for k in ("choice", "scores", "answer_confidence", "confidence", "temperature")}
leaked = sorted(m for m in sys.modules if m == "laya" or m.startswith(("laya.", "vegaml")))
print(json.dumps({"out": out, "leaked": leaked}))
"""

def run(backend):
    env = dict(os.environ, CASES=json.dumps(CASES), VLLM_TETNIC_LAYA_BACKEND=backend,
               VLLM_TETNIC_LAYA_CHECKPOINTS="typed-decisions,multilingual", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with tempfile.TemporaryDirectory() as hf:
        if backend == "inline":
            env["HF_HOME"] = hf
        p = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{backend} failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])

a = run("inline")
assert not a["leaked"], f"inline path imported {a['leaked']}"
try:
    import importlib.util
    have = importlib.util.find_spec("laya") is not None
except Exception:
    have = False
if not have:
    print("inline OK (laya not installed: no reference comparison)"); sys.exit(0)
b = run("package")
bad = 0
for k, va in a["out"].items():
    vb = b["out"][k]
    d = max(abs(x - y) for x, y in zip(va["scores"], vb["scores"]))
    same = va["choice"] == vb["choice"] and d < 1e-4 and abs(va["answer_confidence"] - vb["answer_confidence"]) < 1e-4 \
        and abs(va["confidence"] - vb["confidence"]) < 1e-4
    bad += not same
    print(f"{k:20s} {va['choice']:>9s} {vb['choice']:>9s} maxdiff {d:.4f} ac {va['answer_confidence']} {vb['answer_confidence']} temp {va['temperature']} {'OK' if same else 'DIFF'}")
print("PARITY", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
