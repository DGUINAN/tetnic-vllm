# Vendored Strata segments for tetnic (CUDA, sm86 first). See TETNIC.md and progress-reports/FLASHNEXT-COMPONENTS.md.
# Each segment is its own library; strata_kernels stitches the kernel segments together for tests and for the torch ops.
cmake_minimum_required(VERSION 3.24)
# the CUDA architecture must be chosen BEFORE project(): the CUDA compiler default (sm_52) is fixed there, and a
# build for the wrong arch still runs through PTX JIT, so tests fail or pass for the wrong reasons
# Inside vLLM (cmake/strata.cmake) the parent passes STRATA_CUDA_ARCHS; it only applies in this directory scope.
if(STRATA_CUDA_ARCHS)
  set(CMAKE_CUDA_ARCHITECTURES ${STRATA_CUDA_ARCHS})
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures (sm86 = RTX 30 series)")
endif()
project(strata_vendored LANGUAGES CXX CUDA)
# tetnic 2026-12-09: a build that targets a pre-Turing card (sm_60 .. sm_72: Pascal, Volta) gets Strata's experimental
# Pascal/Volta kernels: the Volta tensor-core prompt attention, the pre-sm75 decode attention (bit-equal, +7%), the
# BF16 prompt GEMMs on Volta tensor cores. Without them a V100 runs prompt attention one query at a time with the
# decode kernel (measured: ~10x slower prompt attention, Qwen4-35B prefill 1.1k -> 2.2k tok/s with it). Each path checks
# the device at run time, so newer cards in the same build keep their own kernels.
set(_strata_pre75 OFF)
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX MATCH "^[0-9]+" _n "${_a}")
  if(_n AND _n LESS 75)
    set(_strata_pre75 ON)
  endif()
endforeach()
if(_strata_pre75)
  add_compile_definitions(STRATA_EXPERIMENTAL_SM60=1)
  message(STATUS "strata: pre-sm75 target in ${CMAKE_CUDA_ARCHITECTURES}: STRATA_EXPERIMENTAL_SM60 on")
endif()
# segment CMake files use these instead of CMAKE_SOURCE_DIR / CMAKE_BINARY_DIR so this tree also builds as a subproject
set(STRATA_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
set(STRATA_BINARY_ROOT ${CMAKE_CURRENT_BINARY_DIR})
# the static segments are linked into vLLM's _strata_C shared module
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(CUDAToolkit REQUIRED)
option(STRATA_BUILD_TESTS "build the per-segment parity tests" ON)
add_compile_definitions(STRATA_VERSION="vendored-fb58e0d")
# tetnic: Strata's opt-in kernel sets for Unsloth's UD-Q*_K_XL GGUFs (off as upstream ships them; cmake/strata.cmake
# turns them on). Q6K_EXPERTS: Q6_K gate/up in the routed-expert kernels (UD-Q5_K_XL layer 2). MMQ_KQUANTS: the K-quant
# MMQ prompt experts (Q4_K / Q5_K / Q5_1, + Q6_K with Q6K_EXPERTS).
option(STRATA_Q6K_EXPERTS "Q6_K gate/up in the routed-expert kernels" OFF)
option(STRATA_MMQ_KQUANTS "K-quant MMQ prompt experts" OFF)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
if(STRATA_MMQ_KQUANTS)
  add_compile_definitions(STRATA_MMQ_KQUANTS=1)
endif()
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

# Build every <seg>/tests/*_parity.cpp (or *_test.cpp) against LIB. Failures to link are per test, not per segment.
function(strata_tests SEG LIB)
  if(NOT STRATA_BUILD_TESTS)
    return()
  endif()
  file(GLOB _t CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${SEG}/tests/*_parity.cpp ${CMAKE_CURRENT_SOURCE_DIR}/${SEG}/tests/*_test.cpp)
  foreach(_f IN LISTS _t)
    get_filename_component(_n ${_f} NAME_WE)
    file(READ ${_f} _body)
    if(_body MATCHES "#include \"ggml(-cpu)?\\.h\"" AND NOT STRATA_GGML_DIR)
      message(STATUS "strata: ${_n} needs ggml (set -DSTRATA_GGML_DIR=<llama.cpp checkout>) - deferred")
      continue()
    endif()
    add_executable(${_n} ${_f})
    target_include_directories(${_n} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/${SEG}/tests ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(${_n} PRIVATE ${LIB} CUDA::cudart)
    if(STRATA_GGML_DIR)
      target_link_libraries(${_n} PRIVATE strata_cpu_experts)
    endif()
    add_test(NAME ${_n} COMMAND ${_n})
  endforeach()
endfunction()
enable_testing()

set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (enables cpu_experts and the ggml-linked tests)")
add_subdirectory(formats)
add_subdirectory(runtime)
add_subdirectory(quant_kernels)
add_subdirectory(model_ops)
add_subdirectory(cpu_experts)
add_subdirectory(spec)
add_subdirectory(expert_store)
add_subdirectory(prefill)
add_library(strata_kernels INTERFACE)
target_link_libraries(strata_kernels INTERFACE "$<LINK_GROUP:RESCAN,strata_quant_kernels,strata_model_ops,strata_runtime>")
strata_tests(quant_kernels strata_kernels)
strata_tests(model_ops strata_kernels)
