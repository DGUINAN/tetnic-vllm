# spec (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: MTP head, verify windows, draft policy, suffix drafter.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): ADAPT into vLLM speculative decoding
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_spec`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). NOT BUILT YET.
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
Build (2026-10-12): own CMakeLists.txt builds `strata_spec` (suffix drafter, controller, draft policy, draft source) with its 3 unit tests, all passing. `mtp.cpp` and `verify.cpp` are engine-level (they need the session) and are not in the library yet.
