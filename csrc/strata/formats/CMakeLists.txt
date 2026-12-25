# Block layouts / codebooks (ggml, MIT) and the GGUF reader + scalar dequantizers (header-only, the validated reference).
add_library(strata_formats INTERFACE)
target_include_directories(strata_formats INTERFACE ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/ggml)
target_link_libraries(strata_formats INTERFACE strata_warnings)
