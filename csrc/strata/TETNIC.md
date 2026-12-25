# csrc/strata: Strata engine pieces vendored for tetnic Flash-Next (MIT)
Strata (commit fb58e0d) is an independent C++/CUDA engine; its kernels descend from ggml/llama.cpp (MIT). We vendor it in natural segments, each with its own library, tests and TETNIC.md (origin, commit, changes). Segments: formats, runtime, quant_kernels, model_ops (built); cpu_experts, expert_store, prefill, spec (moved, not built yet); reference (read-only).
Dropped (IGNORE): the 12k-line driver, conversation cache, HTTP server and tools beyond pack/profile helpers, HIP/SYCL/Windows paths. Their history is in git (commit 9ccadebaa6 has the unsplit tree) and in /opt/Strata.
Build: `cmake -S csrc/strata -B build/strata -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build/strata -j && (cd build/strata && ctest)`.
Torch ops: torch/ (torch.ops._strata_C, built by cmake/strata.cmake into vllm._strata_C; see torch/TETNIC.md).
Living inventory: progress-reports/FLASHNEXT-COMPONENTS.md. Licence: LICENSE (Strata, MIT); ggml licence beside formats/ggml.
