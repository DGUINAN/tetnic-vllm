# Dense / expert quantized GEMV and fused MoE kernels (IQ, Q2_0, K-quants, bf16).
file(GLOB _src CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)
add_library(strata_quant_kernels STATIC ${_src})
target_include_directories(strata_quant_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${STRATA_ROOT}/model_ops/src)
target_link_libraries(strata_quant_kernels PUBLIC strata_runtime strata_formats)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/native_mmvq.cu ${CMAKE_CURRENT_SOURCE_DIR}/src/native_bf16.cu ${CMAKE_CURRENT_SOURCE_DIR}/src/native_moe.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
