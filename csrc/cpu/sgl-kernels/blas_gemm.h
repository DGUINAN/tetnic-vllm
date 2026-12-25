// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/native/CPUBlas.h>

#include <type_traits>
#include <vector>

// Unlike brgemm, PyTorch does not publicly expose at::native::cpublas::gemm
// If OpenBLS is available in the PyTorch wheel, we rely on it for fast
// bf16:bf16->fp32 GEMMs Otherwise, we fall back to PyTorch reference BLAS path.
#if defined(VLLM_HAS_OPENBLAS)
extern "C" void sbgemm_(char* transa, char* transb, int* m, int* n, int* k,
                        float* alpha, const at::BFloat16* a, int* lda,
                        const at::BFloat16* b, int* ldb, float* beta, float* c,
                        int* ldc);

extern "C" void sgemm_(char* transa, char* transb, int* m, int* n, int* k,
                       float* alpha, const float* a, int* lda, const float* b,
                       int* ldb, float* beta, float* c, int* ldc);

inline char blas_transpose(at::native::TransposeType trans) {
  switch (trans) {
    case at::native::TransposeType::NoTranspose:
      return 'n';
    case at::native::TransposeType::Transpose:
      return 't';
    case at::native::TransposeType::ConjTranspose:
      return 'c';
  }
  return 'n';
}

inline void blas_gemm(at::native::TransposeType transa,
                      at::native::TransposeType transb, int64_t m, int64_t n,
                      int64_t k, float alpha, const at::BFloat16* a,
                      int64_t lda, const at::BFloat16* b, int64_t ldb,
                      float beta, float* c, int64_t ldc) {
  char transa_ = blas_transpose(transa);
  char transb_ = blas_transpose(transb);
  int m_ = static_cast<int>(m);
  int n_ = static_cast<int>(n);
  int k_ = static_cast<int>(k);
  int lda_ = static_cast<int>(lda);
  int ldb_ = static_cast<int>(ldb);
  int ldc_ = static_cast<int>(ldc);
  sbgemm_(&transa_, &transb_, &m_, &n_, &k_, &alpha, a, &lda_, b, &ldb_, &beta,
          c, &ldc_);
}

inline void blas_gemm(at::native::TransposeType transa,
                      at::native::TransposeType transb, int64_t m, int64_t n,
                      int64_t k, float alpha, const float* a, int64_t lda,
                      const float* b, int64_t ldb, float beta, float* c,
                      int64_t ldc) {
  char transa_ = blas_transpose(transa);
  char transb_ = blas_transpose(transb);
  int m_ = static_cast<int>(m);
  int n_ = static_cast<int>(n);
  int k_ = static_cast<int>(k);
  int lda_ = static_cast<int>(lda);
  int ldb_ = static_cast<int>(ldb);
  int ldc_ = static_cast<int>(ldc);
  sgemm_(&transa_, &transb_, &m_, &n_, &k_, &alpha, a, &lda_, b, &ldb_, &beta,
         c, &ldc_);
}

inline void blas_gemm(at::native::TransposeType, at::native::TransposeType,
                      int64_t, int64_t, int64_t, float, const at::Half*,
                      int64_t, const at::Half*, int64_t, float, float*,
                      int64_t) {
  TORCH_CHECK(false, "CPU OpenBLAS hgemm is not available.");
}
#else
extern "C" void sgemm_(char* transa, char* transb, int* m, int* n, int* k,
                       float* alpha, const float* a, int* lda, const float* b,
                       int* ldb, float* beta, float* c, int* ldc);

// Column-major operand `x` of `rows` x `cols` (leading dimension ld) widened
// to f32 in `buf` with the same ld, so the f32 GEMM sees an identical layout.
template <typename scalar_t>
inline const float* blas_widen(const scalar_t* x, int64_t rows, int64_t cols,
                               int64_t ld, std::vector<float>& buf) {
  buf.resize(static_cast<size_t>(ld * (cols - 1) + rows));
  for (int64_t j = 0; j < cols; ++j) {
    const scalar_t* src = x + j * ld;
    float* dst = buf.data() + j * ld;
    for (int64_t i = 0; i < rows; ++i) dst[i] = static_cast<float>(src[i]);
  }
  return buf.data();
}

// No OpenBLAS (x86 PyTorch wheels ship MKL): reduced-precision operands are
// widened to f32 and multiplied with the Fortran `sgemm_` that libtorch_cpu
// exports (MKL; at::native::cpublas::gemm is not exported). The previous path,
// gemm_no_downcast_stub.DEFAULT, is PyTorch's reference loop GEMM: on Zen3
// (AVX2, no AVX512-BF16) the GDN chunk kernel ran at ~10 GFLOP/s, ~24% of a
// 776-token prefill on the 5900HX. Operand tiles here are small (chunk x head
// dim), so the widening copy is cheap next to the GEMM.
template <typename scalar_t>
inline void blas_gemm(at::native::TransposeType transa,
                      at::native::TransposeType transb, int64_t m, int64_t n,
                      int64_t k, float alpha, const scalar_t* a, int64_t lda,
                      const scalar_t* b, int64_t ldb, float beta, float* c,
                      int64_t ldc) {
  if (m == 0 || n == 0) return;
  const bool ta = transa != at::native::TransposeType::NoTranspose;
  const bool tb = transb != at::native::TransposeType::NoTranspose;
  const float* a32;
  const float* b32;
  thread_local std::vector<float> a_buf, b_buf;
  if constexpr (std::is_same_v<scalar_t, float>) {
    a32 = a;
    b32 = b;
  } else {
    a32 = blas_widen(a, ta ? k : m, ta ? m : k, lda, a_buf);
    b32 = blas_widen(b, tb ? n : k, tb ? k : n, ldb, b_buf);
  }
  char ta_ = ta ? 't' : 'n';
  char tb_ = tb ? 't' : 'n';
  int m_ = static_cast<int>(m), n_ = static_cast<int>(n), k_ = static_cast<int>(k);
  int lda_ = static_cast<int>(lda), ldb_ = static_cast<int>(ldb);
  int ldc_ = static_cast<int>(ldc);
  sgemm_(&ta_, &tb_, &m_, &n_, &k_, &alpha, a32, &lda_, b32, &ldb_, &beta, c,
         &ldc_);
}
#endif