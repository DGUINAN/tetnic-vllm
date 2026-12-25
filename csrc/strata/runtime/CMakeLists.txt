# GPU runtime: device checks, pinned host memory, CUDA graph helper, weight/layout plumbing, direct file I/O.
add_library(strata_runtime STATIC src/device.cu src/pinned.cu src/memory.cpp src/graph.cpp src/weights.cpp src/layout.cpp src/direct_file.cpp)
target_link_libraries(strata_runtime PUBLIC strata_formats CUDA::cudart)
