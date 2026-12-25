# runtime (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: GPU runtime: device checks, pinned host memory, CUDA graph helper, weight/layout plumbing, direct file I/O.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE; graph capture will be RECREATED around vLLM/tetnic capture
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_runtime`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). 
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
