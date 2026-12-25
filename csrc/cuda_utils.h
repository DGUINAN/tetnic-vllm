#pragma once

#include <cstdint>
#include <stdio.h>
#include <cstdint>

#if defined(__HIPCC__)
  // The __host__/__device__ qualifiers used below come from the HIP runtime
  // headers. nvcc provides them implicitly for the CUDA path, which is why this
  // file compiled before without them; clang in HIP mode does not, so the HIP
  // branch has to include them itself. <cstdint> is likewise needed for the
  // int64_t signatures further down.
  #include <hip/hip_runtime.h>
#endif

#define CUDA_CHECK(cmd)                                             \
  do {                                                              \
    cudaError_t e = cmd;                                            \
    if (e != cudaSuccess) {                                         \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, \
             cudaGetErrorString(e));                                \
      exit(EXIT_FAILURE);                                           \
    }                                                               \
  } while (0)

int64_t get_device_attribute(int64_t attribute, int64_t device_id);

int64_t get_max_shared_memory_per_block_device_attribute(int64_t device_id);
