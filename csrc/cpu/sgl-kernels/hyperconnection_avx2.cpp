// tetnic 2026-12-23: AVX2 + FMA version of the fused Qwen4Exp HyperConnection
// combine + mix (hc_gated_residual_mix_cpu) for x86 CPUs without AVX-512 BF16 /
// AMX (Haswell Xeons, Zen 1-3).
//
// Same op name, schema and result contract as hyperconnection.cpp, with one
// difference the Python caller must respect: the two projection weights are the
// PLAIN row-major BF16 matrices ([out, in]), not convert_weight_packed output.
// hc_cpu_kernel_isa() names this kernel, and with it that layout.
//
// Numerics: the projections are FP32 FMA dot products of the exactly decoded
// BF16 values where the AVX-512 build runs VDPBF16PS / TDPBF16PS, so the two
// agree to FP32 rounding, not bit for bit. Every rounding to BF16 between the
// stages is kept, as in the PyTorch reference
// (vllm/models/qwen4_exp/cpu/hyperconnection.py).
//
// The tier's own flags have AVX2 but not FMA, so every function that uses
// intrinsics carries target("avx2,fma"), and the op checks the CPU at run time.

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "common.h"

#if defined(__x86_64__) && defined(__AVX2__) && !defined(__AMX_BF16__)

  #include <immintrin.h>

  #define HC_AVX2_FN __attribute__((target("avx2,fma")))

namespace {

constexpr int64_t kRowTile = 48;    // batch rows per pass, a multiple of 3
constexpr int64_t kOutTile = 4;     // output columns per task
constexpr int64_t kDepthTile = 1024;  // inputs per block: 4 rows of FP32 = 16 KB

inline bool isa_ready() {
  static const bool ok =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
}

HC_AVX2_FN inline __m256 load_bf16(const at::BFloat16* src) {
  const __m256i x = _mm256_cvtepu16_epi32(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
  return _mm256_castsi256_ps(_mm256_slli_epi32(x, 16));
}

// Round to nearest even, NaN -> quiet NaN (as c10::BFloat16).
HC_AVX2_FN inline void store_bf16(at::BFloat16* dst, __m256 x) {
  const __m256i bits = _mm256_castps_si256(x);
  const __m256i lsb =
      _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  __m256i rounded =
      _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
  const __m256i is_nan = _mm256_castps_si256(_mm256_cmp_ps(x, x, _CMP_UNORD_Q));
  rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7FC00000), is_nan);
  const __m256i hi = _mm256_srli_epi32(rounded, 16);
  const __m256i packed = _mm256_packus_epi32(hi, hi);
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(dst),
      _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08)));
}

HC_AVX2_FN inline float hsum(__m256 v) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  x = _mm_add_ps(x, _mm_movehl_ps(x, x));
  return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

// The horizontal sums of four vectors, in order.
HC_AVX2_FN inline __m128 hsum4(__m256 a, __m256 b, __m256 c, __m256 d) {
  const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
  return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
}

// exp(x), Cephes polynomial, about 1 ulp over the clamped range. A NaN input
// stays NaN (the clamps return their second operand for unordered inputs).
HC_AVX2_FN inline __m256 exp_ps(__m256 x) {
  x = _mm256_min_ps(_mm256_set1_ps(88.0f), x);
  x = _mm256_max_ps(_mm256_set1_ps(-87.0f), x);
  const __m256 n = _mm256_round_ps(
      _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  const __m256 one = _mm256_set1_ps(1.0f);
  p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, one));
  const __m256i e = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

HC_AVX2_FN inline __m256 sigmoid_ps(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
  return _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(neg)));
}

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// ---------------------------------------------------------------------------
// projection: out[m, n] = bf16(sum_k x[m, k] * weight[n, k])
// ---------------------------------------------------------------------------

HC_AVX2_FN void decode_row(const at::BFloat16* src, float* dst, int64_t n) {
  for (int64_t i = 0; i < n; i += 8) {
    _mm256_storeu_ps(dst + i, load_bf16(src + i));
  }
}

// One input row by four BF16 weight rows, depth a multiple of 16.
HC_AVX2_FN void dot_1x4_bf16(const float* x, const at::BFloat16* w,
                             int64_t ldw, int64_t depth, float* acc) {
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  const at::BFloat16 *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw,
                     *w3 = w + 3 * ldw;
  for (int64_t k = 0; k < depth; k += 16) {
    const __m256 x0 = _mm256_loadu_ps(x + k);
    const __m256 x1 = _mm256_loadu_ps(x + k + 8);
    a0 = _mm256_fmadd_ps(x0, load_bf16(w0 + k), a0);
    b0 = _mm256_fmadd_ps(x1, load_bf16(w0 + k + 8), b0);
    a1 = _mm256_fmadd_ps(x0, load_bf16(w1 + k), a1);
    b1 = _mm256_fmadd_ps(x1, load_bf16(w1 + k + 8), b1);
    a2 = _mm256_fmadd_ps(x0, load_bf16(w2 + k), a2);
    b2 = _mm256_fmadd_ps(x1, load_bf16(w2 + k + 8), b2);
    a3 = _mm256_fmadd_ps(x0, load_bf16(w3 + k), a3);
    b3 = _mm256_fmadd_ps(x1, load_bf16(w3 + k + 8), b3);
  }
  const __m128 sum = hsum4(_mm256_add_ps(a0, b0), _mm256_add_ps(a1, b1),
                           _mm256_add_ps(a2, b2), _mm256_add_ps(a3, b3));
  _mm_storeu_ps(acc, _mm_add_ps(_mm_loadu_ps(acc), sum));
}

// Three input rows by four decoded weight rows, depth a multiple of 8.
HC_AVX2_FN void dot_3x4(const float* x, int64_t ldx, const float* w,
                        int64_t depth, float* acc) {
  const float *x0 = x, *x1 = x + ldx, *x2 = x + 2 * ldx;
  const float *w0 = w, *w1 = w + kDepthTile, *w2 = w + 2 * kDepthTile,
              *w3 = w + 3 * kDepthTile;
  __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
  __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  __m256 c0 = a0, c1 = a0, c2 = a0, c3 = a0;
  for (int64_t k = 0; k < depth; k += 8) {
    __m256 v = _mm256_loadu_ps(w0 + k);
    a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + k), a0);
    b0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + k), b0);
    c0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + k), c0);
    v = _mm256_loadu_ps(w1 + k);
    a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + k), a1);
    b1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + k), b1);
    c1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + k), c1);
    v = _mm256_loadu_ps(w2 + k);
    a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + k), a2);
    b2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + k), b2);
    c2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + k), c2);
    v = _mm256_loadu_ps(w3 + k);
    a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + k), a3);
    b3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + k), b3);
    c3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + k), c3);
  }
  _mm_storeu_ps(acc, _mm_add_ps(_mm_loadu_ps(acc), hsum4(a0, a1, a2, a3)));
  _mm_storeu_ps(acc + 4,
                _mm_add_ps(_mm_loadu_ps(acc + 4), hsum4(b0, b1, b2, b3)));
  _mm_storeu_ps(acc + 8,
                _mm_add_ps(_mm_loadu_ps(acc + 8), hsum4(c0, c1, c2, c3)));
}

// One task: output columns [0, 4) of `weight` for `rows` decoded input rows.
void project_tile(const float* x, const at::BFloat16* weight, int64_t rows,
                  int64_t depth, at::BFloat16* out, int64_t ldo) {
  float acc[kRowTile * kOutTile] = {};
  alignas(32) float w[kOutTile * kDepthTile];
  for (int64_t k = 0; k < depth; k += kDepthTile) {
    const int64_t kb = std::min(kDepthTile, depth - k);
    int64_t m = 0;
    if (rows >= 3) {
      for (int64_t n = 0; n < kOutTile; ++n) {
        decode_row(weight + n * depth + k, w + n * kDepthTile, kb);
      }
      for (; m + 3 <= rows; m += 3) {
        dot_3x4(x + m * depth + k, depth, w, kb, acc + m * kOutTile);
      }
    }
    for (; m < rows; ++m) {
      dot_1x4_bf16(x + m * depth + k, weight + k, depth, kb,
                   acc + m * kOutTile);
    }
  }
  for (int64_t m = 0; m < rows; ++m) {
    for (int64_t n = 0; n < kOutTile; ++n) {
      out[m * ldo + n] = at::BFloat16(acc[m * kOutTile + n]);
    }
  }
}

at::Tensor project(const at::Tensor& input, const at::Tensor& weight) {
  const int64_t rows = input.size(0);
  const int64_t depth = input.size(1);
  const int64_t outs = weight.size(0);
  at::Tensor output = at::empty({rows, outs}, input.options());
  const at::BFloat16* in_ptr = input.data_ptr<at::BFloat16>();
  const at::BFloat16* w_ptr = weight.data_ptr<at::BFloat16>();
  at::BFloat16* out_ptr = output.data_ptr<at::BFloat16>();
  const at::Tensor decoded =
      at::empty({std::min(rows, kRowTile), depth}, at::kFloat);
  float* x = decoded.data_ptr<float>();
  for (int64_t m0 = 0; m0 < rows; m0 += kRowTile) {
    const int64_t mb = std::min(kRowTile, rows - m0);
    at::parallel_for(0, mb, 4, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        decode_row(in_ptr + (m0 + m) * depth, x + m * depth, depth);
      }
    });
    at::parallel_for(0, outs / kOutTile, 1, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int64_t n = t * kOutTile;
        project_tile(x, w_ptr + n * depth, mb, depth, out_ptr + m0 * outs + n,
                     outs);
      }
    });
  }
  return output;
}

// ---------------------------------------------------------------------------
// element-wise stages
// ---------------------------------------------------------------------------

// One (row, stream): optional combine, then GemmaRMSNorm.
HC_AVX2_FN void combine_norm_stream(const at::BFloat16* src,
                                    const at::BFloat16* block_row, float scale,
                                    const at::BFloat16* weight,
                                    at::BFloat16* combined,
                                    at::BFloat16* normed, int64_t hidden_size,
                                    float eps) {
  if (block_row != nullptr) {
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int64_t c = 0; c < hidden_size; c += 8) {
      store_bf16(combined + c, _mm256_fmadd_ps(load_bf16(block_row + c), vscale,
                                               load_bf16(src + c)));
    }
    src = combined;
  }
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  for (int64_t c = 0; c < hidden_size; c += 16) {
    const __m256 v0 = load_bf16(src + c);
    const __m256 v1 = load_bf16(src + c + 8);
    s0 = _mm256_fmadd_ps(v0, v0, s0);
    s1 = _mm256_fmadd_ps(v1, v1, s1);
  }
  const __m256 rrms = _mm256_set1_ps(
      1.f / std::sqrt(hsum(_mm256_add_ps(s0, s1)) / hidden_size + eps));
  for (int64_t c = 0; c < hidden_size; c += 8) {
    const __m256 y = _mm256_mul_ps(load_bf16(src + c), rrms);
    store_bf16(normed + c, _mm256_fmadd_ps(y, load_bf16(weight + c), y));
  }
}

HC_AVX2_FN void scaled_silu_row(const at::BFloat16* src, at::BFloat16* dst,
                                int64_t n, float scale) {
  const __m256 vscale = _mm256_set1_ps(scale);
  for (int64_t r = 0; r < n; r += 8) {
    const __m256 x = _mm256_mul_ps(load_bf16(src + r), vscale);
    store_bf16(dst + r, _mm256_mul_ps(x, sigmoid_ps(x)));
  }
}

// Sigmoid-gated mean over the streams for columns [begin, end).
HC_AVX2_FN void gated_mean(const at::BFloat16* normed, const at::BFloat16* gate,
                           at::BFloat16* out, int64_t begin, int64_t end,
                           int64_t hidden_size, int64_t streams) {
  const __m256 inv = _mm256_set1_ps(1.f / streams);
  for (int64_t c = begin; c < end; c += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t s = 0; s < streams; ++s) {
      const int64_t offset = s * hidden_size + c;
      acc = _mm256_fmadd_ps(load_bf16(normed + offset),
                            sigmoid_ps(load_bf16(gate + offset)), acc);
    }
    store_bf16(out + c, _mm256_mul_ps(acc, inv));
  }
}

}  // namespace

// "avx2" when this CPU can run the kernel, "none" otherwise.
std::string hc_cpu_kernel_isa() { return isa_ready() ? "avx2" : "none"; }

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gated_residual_mix_cpu(
    const at::Tensor& hidden, const std::optional<at::Tensor>& block_output,
    const std::optional<at::Tensor>& injection, const at::Tensor& norm_weight,
    const at::Tensor& packed_down_weight, const at::Tensor& packed_up_weight,
    int64_t hc_count, int64_t lowrank, double eps, int64_t num_injection) {
  TORCH_CHECK(isa_ready(), "hc_gated_residual_mix_cpu: needs AVX2 and FMA");
  const auto check = [](const at::Tensor& t, int64_t dim, const char* name) {
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.is_contiguous() &&
                    t.dim() == dim,
                "hc_gated_residual_mix_cpu: ", name, " must be a contiguous ",
                dim, "-D bfloat16 tensor");
  };
  check(hidden, 2, "hidden");
  check(norm_weight, norm_weight.dim(), "norm_weight");
  check(packed_down_weight, 2, "down weight");
  check(packed_up_weight, 2, "up weight");
  const int64_t rows = hidden.size(0);
  const int64_t width = hidden.size(1);
  TORCH_CHECK(hc_count > 0 && width % hc_count == 0, "invalid hc_count");
  const int64_t hidden_size = width / hc_count;
  TORCH_CHECK(hidden_size % 16 == 0, "hidden size must be a multiple of 16");
  TORCH_CHECK(
      norm_weight.numel() == width || norm_weight.numel() == hidden_size,
      "norm_weight must cover one stream or all streams");
  TORCH_CHECK(lowrank > 0 && lowrank % 16 == 0,
              "lowrank must be a multiple of 16");
  const int64_t down_size = packed_down_weight.size(0);
  CHECK_EQ(packed_down_weight.size(1), width);
  CHECK_EQ(packed_up_weight.size(0), width);
  CHECK_EQ(packed_up_weight.size(1), lowrank);
  TORCH_CHECK(down_size % 16 == 0 && down_size >= lowrank + num_injection,
              "down projection must be 16-aligned and cover its outputs");

  const at::BFloat16* block_ptr = nullptr;
  if (block_output.has_value()) {
    check(*block_output, 2, "block_output");
    CHECK_EQ(block_output->size(0), rows);
    CHECK_EQ(block_output->size(1), hidden_size);
    block_ptr = block_output->data_ptr<at::BFloat16>();
  }
  const at::BFloat16* injection_ptr = nullptr;
  if (injection.has_value()) {
    TORCH_CHECK(block_output.has_value(), "injection requires block_output");
    check(*injection, 2, "injection");
    CHECK_EQ(injection->size(0), rows);
    CHECK_EQ(injection->size(1), hc_count);
    injection_ptr = injection->data_ptr<at::BFloat16>();
  }

  const auto options = hidden.options();
  at::Tensor combined = block_ptr != nullptr ? at::empty({rows, width}, options)
                                             : at::empty({0}, options);
  at::Tensor normed = at::empty({rows, width}, options);
  {
    const at::BFloat16* hidden_ptr = hidden.data_ptr<at::BFloat16>();
    const at::BFloat16* norm_ptr = norm_weight.data_ptr<at::BFloat16>();
    const bool per_stream = norm_weight.numel() == width;
    at::BFloat16* combined_ptr =
        block_ptr != nullptr ? combined.data_ptr<at::BFloat16>() : nullptr;
    at::BFloat16* normed_ptr = normed.data_ptr<at::BFloat16>();
    at::parallel_for(0, rows * hc_count, 1, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / hc_count;
        const int64_t s = task % hc_count;
        const int64_t offset = m * width + s * hidden_size;
        const float scale =
            injection_ptr == nullptr
                ? 1.f
                : 2.f * sigmoid(static_cast<float>(injection_ptr[task]) /
                                hc_count);
        combine_norm_stream(
            hidden_ptr + offset,
            block_ptr == nullptr ? nullptr : block_ptr + m * hidden_size, scale,
            norm_ptr + (per_stream ? s * hidden_size : 0),
            combined_ptr == nullptr ? nullptr : combined_ptr + offset,
            normed_ptr + offset, hidden_size, static_cast<float>(eps));
      }
    });
  }

  const at::Tensor down = project(normed, packed_down_weight);
  at::Tensor activated = at::empty({rows, lowrank}, options);
  {
    const at::BFloat16* down_ptr = down.data_ptr<at::BFloat16>();
    at::BFloat16* act_ptr = activated.data_ptr<at::BFloat16>();
    at::parallel_for(0, rows, 8, [&](int64_t begin, int64_t end) {
      for (int64_t m = begin; m < end; ++m) {
        scaled_silu_row(down_ptr + m * down_size, act_ptr + m * lowrank,
                        lowrank, 1.f / hc_count);
      }
    });
  }
  const at::Tensor gate = project(activated, packed_up_weight);

  at::Tensor block_input = at::empty({rows, hidden_size}, options);
  {
    constexpr int64_t kChunk = 256;
    const at::BFloat16* normed_ptr = normed.data_ptr<at::BFloat16>();
    const at::BFloat16* gate_ptr = gate.data_ptr<at::BFloat16>();
    at::BFloat16* out_ptr = block_input.data_ptr<at::BFloat16>();
    const int64_t chunks = (hidden_size + kChunk - 1) / kChunk;
    at::parallel_for(0, rows * chunks, 1, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / chunks;
        const int64_t c = (task % chunks) * kChunk;
        gated_mean(normed_ptr + m * width, gate_ptr + m * width,
                   out_ptr + m * hidden_size, c,
                   std::min(c + kChunk, hidden_size), hidden_size, hc_count);
      }
    });
  }
  at::Tensor new_injection =
      down.narrow(1, lowrank, num_injection).contiguous();
  return {combined, block_input, new_injection};
}

#endif
