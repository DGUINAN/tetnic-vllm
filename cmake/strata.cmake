#
# _strata_C: the vendored Strata kernels (csrc/strata, MIT) as torch ops, for Flash-Next (qwen4exp GGUF) on small cards.
# Built only where the target arch list meets the archs the kernels are parity-tested on, so other builds (V100 sm70,
# Hopper, ...) are unchanged. Knobs (env or -D):
#   VLLM_STRATA=0              skip it entirely
#   VLLM_STRATA_ARCHS          archs to build for (default 8.6: the RTX 3060 where the parity tests ran)
#   VLLM_STRATA_GGML_DIR       llama.cpp checkout for the ggml-linked segments (cpu_experts, prefill MMQ); unset = kernels only
#
if(DEFINED ENV{VLLM_STRATA})
  set(VLLM_STRATA $ENV{VLLM_STRATA})
endif()
if(DEFINED VLLM_STRATA AND NOT VLLM_STRATA)
  message(STATUS "Strata: disabled (VLLM_STRATA=0)")
  add_custom_target(_strata_C)   # setup.py lists the optional extension; an empty target keeps it a no-op
  return()
endif()
if(DEFINED ENV{VLLM_STRATA_ARCHS})
  set(VLLM_STRATA_ARCHS $ENV{VLLM_STRATA_ARCHS})
endif()
if(NOT VLLM_STRATA_ARCHS)
  set(VLLM_STRATA_ARCHS "8.6")
endif()
if(DEFINED ENV{VLLM_STRATA_GGML_DIR})
  set(VLLM_STRATA_GGML_DIR $ENV{VLLM_STRATA_GGML_DIR})
endif()

cuda_archs_loose_intersection(STRATA_ARCHS "${VLLM_STRATA_ARCHS}" "${CUDA_ARCHS}")
if(NOT STRATA_ARCHS)
  message(STATUS "Strata: not built (target archs ${CUDA_ARCHS} do not include ${VLLM_STRATA_ARCHS})")
  add_custom_target(_strata_C)
  return()
endif()
message(STATUS "Strata: building _strata_C for ${STRATA_ARCHS}")

find_package(CUDAToolkit REQUIRED)
# the vendored tree keeps its own CMake (standalone tests); here it builds its static segments without tests
string(REPLACE "." "" STRATA_CUDA_ARCHS "${STRATA_ARCHS}")
set(STRATA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
# Unsloth's UD-Q*_K_XL GGUFs (the V100 target): Q6_K expert kernels and the K-quant MMQ prompt experts
set(STRATA_Q6K_EXPERTS ON CACHE BOOL "" FORCE)
set(STRATA_MMQ_KQUANTS ON CACHE BOOL "" FORCE)
set(STRATA_GGML_DIR "${VLLM_STRATA_GGML_DIR}" CACHE PATH "" FORCE)
add_subdirectory(csrc/strata ${CMAKE_CURRENT_BINARY_DIR}/strata EXCLUDE_FROM_ALL)
# tetnic: Strata's dense MMQ prompt GEMMs (HIP-only upstream) on CUDA too, opt-in at run time (STRATA_DENSE_MMQ=1)
foreach(t strata_prefill_kernels strata_mmq)
  if(TARGET ${t})
    target_compile_definitions(${t} PRIVATE TETNIC_DENSE_MMQ=1)
  endif()
endforeach()

set(STRATA_EXT_SRC csrc/strata/torch/strata_ops.cpp)
define_extension_target(
  _strata_C
  DESTINATION vllm
  LANGUAGE ${VLLM_GPU_LANG}
  SOURCES ${STRATA_EXT_SRC}
  INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/csrc ${CMAKE_CURRENT_SOURCE_DIR}/csrc/strata/include
  LIBRARIES strata_kernels
  USE_SABI 3
  WITH_SOABI)
target_compile_definitions(_strata_C PRIVATE TORCH_TARGET_VERSION=0x020B000000000000ULL USE_CUDA)
# The CPU half of the routed experts needs ggml-cpu (VLLM_STRATA_GGML_DIR). ggml is built native for this CPU
# (GGML_NATIVE), so such a build is for the machine that compiled it.
if(VLLM_STRATA_GGML_DIR AND TARGET strata_cpu_experts)
  target_link_libraries(_strata_C PRIVATE strata_cpu_experts)
  target_compile_definitions(_strata_C PRIVATE STRATA_TORCH_CPU_EXPERTS=1)
  message(STATUS "Strata: _strata_C includes the CPU experts (ggml from ${VLLM_STRATA_GGML_DIR})")
endif()

if(TARGET strata_prefill_kernels)
  target_link_libraries(_strata_C PRIVATE strata_prefill_kernels)
  target_compile_definitions(_strata_C PRIVATE STRATA_TORCH_PREFILL=1)
  message(STATUS "Strata: _strata_C includes the prefill kernels (chunk ops, GEMM, fused IQ MoE)")
endif()
