# csrc/decide: advisory decision library (working name "decide")

A small, standalone C/C++ library for **advisory decisions**: cache eviction, paging, admission, speculation and similar
questions where a cheap model's calibrated probability can improve on a hand rule, without ever sitting on a latency-critical path.

Status: design only (2026-10-12). Lives in tetnic-vllm's C/C++ library for now (Daniel, 2026-10-12). Kept free of vLLM, torch, CUDA, Strata and model-runtime dependencies so it can be built as a shared library (libdecide.so, plus static) and used directly by other tetnic projects later; nothing here may include vLLM or torch headers.

* DESIGN.md: model of operation, C API sketch, fallback and staleness rules, experiment plan.
* Write-up with measurements: ../../progress-reports/DECISION-LIBRARY-WRITEUP.md; chart of decision points: ../../progress-reports/DECISION-POINTS.md; first replay client: tools/strata/policy_replay.py (STRATA-PLAN.md Phase 0b).
