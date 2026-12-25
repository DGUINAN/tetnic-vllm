// SPDX-License-Identifier: Apache-2.0
// Decode a TurboMind-packed GGUF IQ4 LUT4 weight [K, N/8] (int32 nibbles) with
// per-group FP16 scales [K/group, N] into a dense FP16 matrix [K, N].
// Same packing as the affine decoder: N tiles of 32, then K8 fragments, then
// N lanes. Multiplies in half precision, as the packed GEMM does, so the values
// are bitwise the ones that kernel uses.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>


__global__ void lut4_dequant_kernel(half* out, const uint32_t* w, const half* s,
                                    int k, int n, int group) {
  const short lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                         1,    13,   25,  38,  53,  69,  89,  113};
  const int64_t f = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (f >= static_cast<int64_t>(k) * n / 8) return;
  const int lane = f % 32;
  const int64_t tile = f / 32;
  const int base = (tile % (k / 8)) * 8;
  const int col = (tile / (k / 8)) * 32 + lane;
  const half scale = s[static_cast<int64_t>(base / group) * n + col];
  const uint32_t word = w[f];
  // The packer stores K offsets 0..7 in these nibble positions of the word.
  const int nibble[8] = {0, 4, 1, 5, 2, 6, 3, 7};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const half v = __float2half(static_cast<float>(lut[(word >> (4 * nibble[i])) & 15]));
    out[static_cast<int64_t>(base + i) * n + col] = __hmul(v, scale);
  }
}

void lut4_dequantize(at::Tensor out, at::Tensor weight, at::Tensor stats, int64_t group) {
  TORCH_CHECK(out.is_cuda() && weight.device() == out.device() && stats.device() == out.device());
  TORCH_CHECK(out.scalar_type() == at::kHalf && weight.scalar_type() == at::kInt &&
              stats.scalar_type() == at::kShort);
  TORCH_CHECK(out.dim() == 2 && weight.dim() == 2 && stats.dim() == 2 && out.is_contiguous() &&
              weight.is_contiguous() && stats.is_contiguous());
  const int64_t k = out.size(0), n = out.size(1);
  TORCH_CHECK(k > 0 && n > 0 && k % group == 0 && k % 8 == 0 && n % 32 == 0 && group % 8 == 0 &&
                  weight.size(0) == k && weight.size(1) == n / 8 && stats.size(0) == k / group &&
                  stats.size(1) == n,
              "lut4_dequantize: shape mismatch");
  const c10::cuda::CUDAGuard guard(out.device());
  const int64_t fragments = k * n / 8;
  lut4_dequant_kernel<<<(fragments + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(weight.data_ptr<int>()),
      reinterpret_cast<const half*>(stats.data_ptr<int16_t>()), k, n, group);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("lut4_dequantize", &lut4_dequantize); }
