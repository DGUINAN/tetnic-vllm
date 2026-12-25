"""Adaptive speculative draft length, replayed on real production SpecDecoding metric lines (tetnic-prod, 10 s intervals).
usage: spec_len_replay.py LOG [LOG...]

Per interval the log gives the per-position acceptance rate r_i (probability that draft position i is accepted, i = 1..n; mean
acceptance length = 1 + sum r_i). Expected tokens per verify step with draft length k: 1 + sum_{i<=k} r_i. Step time is modelled
as 1 + c*k (c = marginal cost of one more drafted token as a fraction of the base step; NOT measured here, so c is swept).
Policies: fixed n (current), best fixed k (chosen on the first half of the log, scored on the second), adaptive (EWMA of recent
per-position rates; sees only the positions it actually drafted; periodic full-length probe), oracle per interval (upper bound).
Time split: anything tuned uses the first half only; reported numbers are the second half."""
import re, sys
import numpy as np

pat = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d) .*SpecDecoding metrics: Mean acceptance length: ([\d.]+).*Accepted: (\d+) tokens, Drafted: (\d+) tokens, Per-position acceptance rate: ([\d., ]+),")
rows = []
for path in sys.argv[1:]:
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if not m: continue
        r = [float(x) for x in m.group(5).replace(" ", "").split(",") if x]
        if len(r) != 7 or int(m.group(4)) < 70: continue          # n=7 runs only; at least 10 drafts in the interval
        rows.append((m.group(1), float(m.group(2)), int(m.group(3)), int(m.group(4)), r))
print(f"{len(rows)} usable intervals (n=7, >=10 drafts)")
R = np.array([r[4] for r in rows]); D = np.array([r[3] / 7.0 for r in rows])          # drafts (= verify steps) per interval
mal = np.array([r[1] for r in rows])
print(f"mean acceptance length: mean {mal.mean():.2f}  p10 {np.percentile(mal,10):.2f}  p50 {np.percentile(mal,50):.2f}  p90 {np.percentile(mal,90):.2f}")
print("mean per-position acceptance (weighted by drafts):", " ".join(f"{x:.3f}" for x in (R * D[:, None]).sum(0) / D.sum()))
half = len(rows) // 2

def tokens(r, k): return 1.0 + r[:k].sum()
def thr(r, k, c): return tokens(r, k) / (1.0 + c * k)
def total(policy_k, idx, c):                         # total tokens / total time over intervals idx given k per interval
    tok = sum(D[i] * tokens(R[i], policy_k[i]) for i in idx); tm = sum(D[i] * (1 + c * policy_k[i]) for i in idx)
    return tok / tm

def adaptive(alpha, c, probe=20):
    est = R[:half].mean(0).copy() if False else np.full(7, 0.3)   # cold prior, no peeking at the data
    ks = np.zeros(len(R), int); k = 7
    for i in range(len(R)):
        if i % probe == 0: k = 7
        ks[i] = k
        for p in range(k): est[p] = (1 - alpha) * est[p] + alpha * R[i, p]            # only drafted positions are observed
        est = np.minimum.accumulate(est)                                              # acceptance cannot rise with position
        k = int(np.argmax([thr(est, kk, c) for kk in range(8)]))
    return ks

test = range(half, len(R)); dev = range(0, half)
print(f"\nthroughput relative to the current fixed n=7 on the held-out second half ({len(R)-half} intervals); c = marginal cost per drafted token")
print(f"{'c':>6s} {'best fixed k':>13s} {'adaptive a=.1':>14s} {'adaptive a=.3':>14s} {'oracle/interval':>16s} {'no spec':>9s}   (tokens/step at n=7: {np.average(R.sum(1)+1, weights=D):.2f})")
for c in (0.01, 0.02, 0.04, 0.08, 0.15):
    fixed7 = total(np.full(len(R), 7), test, c)
    kdev = max(range(8), key=lambda k: total(np.full(len(R), k), dev, c))                # chosen on the first half only
    bf = total(np.full(len(R), kdev), test, c)
    a1 = total(adaptive(0.1, c), test, c); a3 = total(adaptive(0.3, c), test, c)
    orc = total(np.array([max(range(8), key=lambda k: thr(R[i], k, c)) for i in range(len(R))]), test, c)
    nos = total(np.zeros(len(R), int), test, c)
    print(f"{c:6.2f} {bf/fixed7:9.3f} (k={kdev}) {a1/fixed7:14.3f} {a3/fixed7:14.3f} {orc/fixed7:16.3f} {nos/fixed7:9.3f}")
