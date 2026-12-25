# Recover-state commit: numerics of the fused kernel (2026-09-27)

Note for `recover_commit_fused.py` (the fused multi-layer GDN commit behind
`VLLM_GDN_FUSED_COMMIT`). Why it is not bit-identical to the per-layer
commit it replaced, what that risks, how the risk is covered, and what to
try if we revisit it. Decision record: `progress-reports/DECISIONS.md` B3a.

## Three versions of the same computation

| Version | What it runs | Status |
|---|---|---|
| **Per-layer** (`commit_group`, fused switch off) | For each of the 48 GDN layers, the general `fused_sigmoid_gating_delta_rule_update` kernel in replay mode. Built for the forward pass: besides the state update it normalizes `q` (= `k` here) and computes an output vector, which the commit discards. | Prod until `c5bae39990`; still the fallback (`GDN_FUSED_COMMIT=0`) and the test oracle |
| **Fused, lean** | One launch per KV group (16 layers), state update only: no `q`, no output. | **Shipped** (`3884a439a8`, prod `c5bae39990`) |
| **Fused, match** (experiment) | Same fusion, keeping the per-layer kernel's `q` path and output dot product, with the output store behind a runtime flag that is always 0, so the compiler cannot drop the math. Purpose: same instruction sequence → bit-identical states. | Tried and removed (`0c2252f761`): still not bitwise on the V100 |

## What differs

Both compute the same math. They round differently in the last bits: about
1e-7 relative per operation, **max abs 2e-6** on states of order 0.1–1 after
8 replayed tokens (V100, 2026-09-27 GPU test). Neither is more accurate.
Under the Triton interpreter (CPU) the lean kernel is **bitwise** equal.

Why the GPU differs: the compiler chain (Triton → LLVM → ptxas) decides per
kernel whether `a*b + c` becomes one fused multiply-add (one rounding) or a
multiply then an add (two roundings), and in what order reductions combine.
Those choices depend on the whole kernel (grid, pointer arithmetic, loop
structure, register pressure), not only on the arithmetic written in it,
which is why keeping the `q` path (match) did not reproduce the per-layer
bits. The only sure way to identical bits is to run the identical kernel,
which rules out fusing.

## The risks (not wrong answers)

1. **Behavior drift.** The GDN state carries forward for the whole request.
   A last-bit difference nudges logits slightly; at near-tied tokens greedy
   decoding can pick the other one, and the text differs from there. Equally
   valid text, but not what the previous build produced for the same prompt.
   The gated recurrence decays old state, so differences do not grow without
   bound; they surface only through near-ties.
2. **Measurement confound.** With speculative decoding, speed depends on
   draft acceptance, which depends on the exact text. One probe prompt went
   from acceptance 0.708 to 0.67 (−4% tok/s) purely from a text flip.
   Single-prompt A/Bs across builds with different bits are misleading.
3. **Weaker oracle.** "Same bits as before" proves a refactor changed
   nothing. With tolerances, a real bug that produces small errors could
   hide under the tolerance.

## How the risk is covered

- **Logic bugs**: under the interpreter the lean kernel must be bitwise
  equal to the per-layer path (`tests/v1/worker/test_gdn_recover_commit_fused.py`);
  two planted mutations (skipped boundary writes, perturbed decay) failed
  every case.
- **GPU**: tolerance `atol 1e-5` against a measured max of 2e-6. An indexing
  or state bug produces errors orders of magnitude larger.
- **End to end**: HumanEval set 49–51/52 (same near-miss items as before),
  0 host syncs (sync-check boot).
- **Speed comparisons** use many-prompt aggregates (HumanEval median decode),
  not one greedy prompt.

## Tradeoff as decided

- *Match* would have bought zero behavior change, clean A/Bs and exact
  tests, for extra work per token per layer (`q` loads, a normalization, a
  dot product). It did not deliver the bits, so it was pure cost.
- *Lean* does the least work and is the simplest code; its cost is the
  last-bit difference, the same class of difference prod already accepted
  on 2026-09-25 when recover-state replaced the slot path.

## If we revisit

- **One kernel for both paths.** Make the per-layer fallback call the fused
  kernel with one layer; then the fallback and the fused path share one
  compiled kernel and are bitwise equal by construction (the upstream kernel
  stays the reference only in CPU tests).
- **Pin the rounding.** Write the update with explicit `tl.fma` (or no
  contraction) in both kernels so the compiler cannot choose; compare SASS
  (`cuobjdump -sass` on the Triton cache) to confirm.
- **Recover vs slot path.** The same approach could make recover-state
  bitwise equal to the slot path (backlog item 2 in the investigate list),
  which would restore "identical output" as an oracle for this whole area.
- Measure the cost first: the fused commit is 1.07 ms/step on GPU; extra
  per-token math must stay small against that.
