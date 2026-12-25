// Python module init so CUDAExtension can load this .so.
// TORCH_LIBRARY_FRAGMENT(_vllm_fa2_C) lives in grouped-attention.cu /
// scalar-attention.cu and registers on import.
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "1Cat SM70 grouped-long / scalar-tail (e5m2 + e4m3)";
}
