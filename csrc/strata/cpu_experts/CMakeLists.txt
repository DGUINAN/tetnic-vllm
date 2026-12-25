# CPU experts: AVX2/AVX-512 expert kernels, worker pool, and ggml-cpu's i-quant dots.
# Adapted from Strata's CMakeLists.txt (MIT), "strata_kernels_cpu" block; see TETNIC.md.
# ggml comes from a llama.cpp checkout: -DSTRATA_GGML_DIR=<checkout> (the commit pinned in formats/ggml/VERSION.txt).
if(NOT STRATA_GGML_DIR)
  message(STATUS "strata: cpu_experts skipped (set -DSTRATA_GGML_DIR=<llama.cpp checkout> to build it)")
  return()
endif()
enable_language(C)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
add_subdirectory(${STRATA_GGML_DIR}/ggml ${STRATA_BINARY_ROOT}/ggml EXCLUDE_FROM_ALL)

# AVX-VNNI intrinsics are compiled only inside target("avxvnni") functions and chosen at run time.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
__attribute__((target("avxvnni")))
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
set(_vnni STRATA_AVXVNNI=0)
if(STRATA_HAVE_AVXVNNI_INTRINSICS)
  set(_vnni STRATA_AVXVNNI=1)
endif()

find_package(Threads REQUIRED)
set(_s ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_library(strata_cpu_experts STATIC ${_s}/expert.cpp ${_s}/pool.cpp ${_s}/expert_layout.cpp ${_s}/q2_avx2.cpp
            ${_s}/native_expert.cpp ${_s}/iq_avx512.cpp ${_s}/iq_avx2.cpp ${_s}/kq_avx2.cpp ${_s}/kq_avx1.cpp)
target_include_directories(strata_cpu_experts PUBLIC ${STRATA_ROOT}/include)
target_include_directories(strata_cpu_experts PRIVATE ${STRATA_ROOT}/formats/ggml ${_s})
target_link_libraries(strata_cpu_experts PUBLIC Threads::Threads ggml-cpu ggml-base strata_warnings)
target_compile_definitions(strata_cpu_experts PUBLIC STRATA_NATIVE_EXPERTS=1)
# only the kernel files get wide-ISA flags; the pool and CPU probe run on any x86-64
set_source_files_properties(${_s}/expert.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(${_s}/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
foreach(_f q2_avx2 iq_avx2 kq_avx2)
  set_source_files_properties(${_s}/${_f}.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endforeach()
set_source_files_properties(${_s}/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
set_property(SOURCE ${_s}/q2_avx2.cpp ${_s}/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_vnni})

if(STRATA_BUILD_TESTS)
  function(cpu_test NAME)
    add_executable(${NAME} ${_s}/${NAME}.cpp)
    target_link_libraries(${NAME} PRIVATE strata_cpu_experts)
    target_include_directories(${NAME} PRIVATE ${_s} ${STRATA_ROOT}/formats/ggml)
  endfunction()
  foreach(_t router_dot_parity pool_tasks_test iq_avx2_parity q8k_quant_parity expert_multi_test q2_bitplane_parity
             pool_test pool_stress expert_parity)
    cpu_test(${_t})
  endforeach()
  cpu_test(pool_affinity_linux_test)
  add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
  set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
  add_test(NAME router_dot_parity COMMAND router_dot_parity)
  add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
  add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
  add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env STRATA_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped
  add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
  set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "STRATA_Q2_BITPLANE=1")
  add_test(NAME pool_test COMMAND pool_test --selftest)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  add_test(NAME pool_affinity_test COMMAND pool_affinity_linux_test)
  # expert_parity --selftest compares against a real expert blob from a pack; built, not registered, until we ship one
endif()
