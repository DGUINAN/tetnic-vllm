#pragma once

// AR scope trampoline (Claude BLOCKER scope fix + ODR review, 2026-12-14):
// ONLY used by csrc/sm70_prod/allreduce/custom_all_reduce_stable_abi.cu,
// which the VLLM_1CAT_AR gate in CMakeLists.txt adds to
// VLLM_STABLE_EXT_SRC solely when the CUDA arch list is exactly 7.0.
// CMake puts this directory ahead of csrc/ on the include path for that
// build, so the port's `#include "custom_all_reduce.cuh"` lands here and
// forwards to the VENDORED 1Cat tile-runtime header — while the tree's
// general csrc/custom_all_reduce.cuh (upstream + our fixes) and its
// custom_collective_common.cuh layer stay untouched for every other
// build.
//
// ODR isolation: the vendored header declares everything in
// vllm::sm70ar (NOT vllm), so the port TU and the always-compiled
// csrc/custom_all_gather_reduce_scatter.cu (upstream vllm::CustomAllreduce)
// can never define the same class/symbol twice in one _C_stable_libtorch
// .so. Divergence recorded in csrc/sm70_prod/allreduce/TETNIC.md.
#include "../../csrc/sm70_prod/allreduce/custom_all_reduce.cuh"