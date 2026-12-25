# reference (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: Strata's layer composition (layer.cpp), session, native dense/head: READ-ONLY reference for the order of operations in a layer; the tetnic orchestration is recreated in Python around the ops.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): RECREATE (reference only, not built)
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_reference`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). 
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
