#!/usr/bin/env python3
# Pure-Python COMPUTE benchmark: CPython interpreter vs GraalPy JIT (tier-up).
# This is the "50x faster in Graal" axis — NOT the membrane.
import time, sys

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def arith(n):
    s = 0
    for i in range(n):
        s += i * i - (i // 3) + (i % 7)
    return s

def mandel(p):
    # pure-python float compute
    c = complex(p, p * 0.5)
    z = 0j
    it = 0
    for _ in range(200):
        z = z * z + c
        if abs(z) > 2:
            break
        it += 1
    return it

def strproc(n):
    out = 0
    for i in range(n):
        s = "x" * (i % 50)
        out += len(s) + s.count("x")
    return out

def bench(fn, arg, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(arg)
    return (time.perf_counter() - t0) / reps

impl = sys.implementation.name
print(f"=== {impl} {sys.version.split()[0]} ({sys.executable.split('/')[-1]}) ===")
work = [("fib(28)", fib, 28, 2), ("arith(200k)", arith, 200000, 15),
        ("mandel(0.3)", mandel, 0.3, 40), ("strproc(100k)", strproc, 100000, 15)]
for label, fn, arg, reps in work:
    chunks = []
    for _ in range(7):
        chunks.append(bench(fn, arg, reps))
    cold = chunks[0]
    warm = min(chunks)
    curve = " ".join(f"{t*1000:.2f}" for t in chunks)
    print(f"{label:14s} cold={cold*1000:8.2f}ms  warm={warm*1000:8.3f}ms  | curve(ms): {curve}")
