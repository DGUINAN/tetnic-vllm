// tetnic 2026-12-23: AVX2 + FMA QSA kernels for Qwen4Exp on x86 CPUs without
// AVX-512 BF16 / AMX (Haswell Xeons, Zen 1-3): sparse GQA and cache row store.
//
// Same op names, tensor contract and K/V cache layout as the AMX kernels in
// qsa.cpp (the layout CPU_ATTN's AMX writer produces, cpu_attn_amx.hpp
// `reshape_and_cache`), so a cache written for one is readable by the other:
//   key   [block, kv_head]: int32 quadwords (two BF16: dims 2j, 2j+1) at
//         (tok >> 4) * 16 * (head_dim / 2) + j * 16 + (tok & 15)
//   value [block, kv_head]: BF16 at
//         strip * block_size * 16 + (tok >> 1) * 32 + c * 2 + (tok & 1),
//         dim = strip * 16 + c
//
// BF16 is the upper half of an FP32, so one 32-bit load of a cache quadword
// yields two FP32 values with a shift / a mask; no AVX512-BF16 or F16C needed.
// Where the AMX kernel runs TDPBF16PS tiles this file runs 8-wide FMA over
// FP32. Softmax weights stay FP32 here (the AMX kernel rounds them to BF16 to
// feed the tile), so results agree with it to BF16 rounding, not bit for bit.
//
// Built into the tiers that do not carry qsa.cpp. The tier's own flags have
// AVX2 but not FMA, so every function that uses intrinsics carries
// target("avx2,fma") and the op checks the CPU at run time. Those functions
// use no templates from headers, so no FMA code can leak into shared (COMDAT)
// symbols of the tier.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "common.h"

#if defined(__x86_64__) && defined(__AVX2__) && !defined(__AMX_BF16__)

  #include <immintrin.h>

  #define QSA_AVX2_FN __attribute__((target("avx2,fma")))

namespace {

constexpr int32_t kTileTokens =
    32;                           // tokens per softmax tile (as the AMX kernel)
constexpr int32_t kMaxRows = 16;  // query heads per pass (as the AMX kernel)

inline int64_t read_idx(const void* ptr, bool is_int64, int64_t i) {
  return is_int64
             ? reinterpret_cast<const int64_t*>(ptr)[i]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

inline bool check_idx_tensor(const at::Tensor& t, const char* op,
                             const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, op,
              ": ", name, " must be int32 or int64");
  return t.scalar_type() == at::kLong;
}

struct BlockLoc {
  int32_t phys_page;
  int32_t block_offset;
};

// Per-thread state of one (token, kv_head, split) task.
struct TileCtx {
  int32_t m;  // query heads in this pass (1..16)
  int64_t head_dim;
  int64_t block_size;
  int64_t kc_block_stride;
  int64_t kc_head_stride;
  int64_t vc_block_stride;
  int64_t vc_head_stride;
  int64_t kv_head;
  float scale;
  const at::BFloat16* kc;
  const at::BFloat16* vc;
  const float* q;      // [m][head_dim]
  float* kf;           // [head_dim][32]: keys of the tile, FP32, by dim
  float* logits;       // [16][32]: logits, then softmax weights
  float* vt;           // [32][8]: values of the tile for 8 dims, FP32
  float* running_max;  // [16]
  float* running_sum;  // [16]
  float* acc_out;      // [16][head_dim]
};

QSA_AVX2_FN inline float hsum256(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

QSA_AVX2_FN inline float hmax256(__m256 v) {
  __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_max_ps(s, _mm_movehl_ps(s, s));
  s = _mm_max_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// exp(x) for x in [-88, 0] (Cephes expf polynomial, ~1 ulp).
QSA_AVX2_FN inline __m256 exp_ps_avx2(__m256 x) {
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
  r = _mm256_fnmadd_ps(n, ln2_lo, r);
  __m256 y = _mm256_set1_ps(1.9875691500e-4f);
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
  y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
  y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r),
                      _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
  // 2^n: n >= -127 here; n == -127 gives a zero exponent field, i.e. 0.
  const __m256i e = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

// 8 FP32 -> 8 BF16, round to nearest even, NaN -> quiet NaN (as c10::BFloat16).
QSA_AVX2_FN inline __m128i f32_to_bf16(__m256 x) {
  const __m256i bits = _mm256_castps_si256(x);
  const __m256i lsb =
      _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  __m256i rounded =
      _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
  const __m256i is_nan = _mm256_castps_si256(_mm256_cmp_ps(x, x, _CMP_UNORD_Q));
  rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7FC00000), is_nan);
  const __m256i hi = _mm256_srli_epi32(rounded, 16);
  const __m256i packed = _mm256_packus_epi32(hi, hi);
  return _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08));
}

QSA_AVX2_FN void bf16_to_f32(const at::BFloat16* __restrict__ src,
                             float* __restrict__ dst, int64_t n) {
  for (int64_t d = 0; d < n; d += 8) {
    const __m256i x = _mm256_cvtepu16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + d)));
    _mm256_storeu_ps(dst + d, _mm256_castsi256_ps(_mm256_slli_epi32(x, 16)));
  }
}

QSA_AVX2_FN void store_bf16_row_normalized(at::BFloat16* __restrict__ dst,
                                           const float* __restrict__ src,
                                           int64_t head_dim, float inv_sum) {
  const __m256 v_inv = _mm256_set1_ps(inv_sum);
  for (int64_t d = 0; d < head_dim; d += 8) {
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst + d),
        f32_to_bf16(_mm256_mul_ps(_mm256_loadu_ps(src + d), v_inv)));
  }
}

QSA_AVX2_FN void store_fp32_row_normalized(float* __restrict__ dst,
                                           const float* __restrict__ src,
                                           int64_t head_dim, float inv_sum) {
  const __m256 v_inv = _mm256_set1_ps(inv_sum);
  for (int64_t d = 0; d < head_dim; d += 8) {
    _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(src + d), v_inv));
  }
}

// merged[0:head_dim] += w * src[0:head_dim]
QSA_AVX2_FN void axpy_row(float* __restrict__ merged,
                          const float* __restrict__ src, int64_t head_dim,
                          float w) {
  const __m256 vw = _mm256_set1_ps(w);
  for (int64_t d = 0; d < head_dim; d += 8) {
    _mm256_storeu_ps(merged + d, _mm256_fmadd_ps(_mm256_loadu_ps(src + d), vw,
                                                 _mm256_loadu_ps(merged + d)));
  }
}

// Keys of up to 8 aligned 4-token blocks -> kf[dim][32] FP32 (missing blocks
// 0).
QSA_AVX2_FN void gather_k_block4(const int32_t* const* k_ptrs, int32_t n_blocks,
                                 int64_t hd_pairs, float* __restrict__ kf) {
  alignas(16) static const int32_t zero4[4] = {0, 0, 0, 0};
  const int32_t* p[8];
  int64_t stride[8];
  for (int32_t bi = 0; bi < 8; ++bi) {
    p[bi] = bi < n_blocks ? k_ptrs[bi] : zero4;
    stride[bi] = bi < n_blocks ? 16 : 0;
  }
  const __m256i odd_mask = _mm256_set1_epi32(static_cast<int32_t>(0xFFFF0000u));
  for (int64_t j = 0; j < hd_pairs; ++j) {
    float* even = kf + (2 * j) * kTileTokens;
    float* odd = even + kTileTokens;
    for (int32_t v = 0; v < 4; ++v) {
      const __m128i lo = _mm_loadu_si128(
          reinterpret_cast<const __m128i*>(p[2 * v] + j * stride[2 * v]));
      const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
          p[2 * v + 1] + j * stride[2 * v + 1]));
      const __m256i x =
          _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
      _mm256_store_ps(even + v * 8,
                      _mm256_castsi256_ps(_mm256_slli_epi32(x, 16)));
      _mm256_store_ps(odd + v * 8,
                      _mm256_castsi256_ps(_mm256_and_si256(x, odd_mask)));
    }
  }
}

// Keys of up to 32 individual tokens -> kf[dim][32] FP32 (missing tokens 0).
QSA_AVX2_FN void gather_k_tokens(const int32_t* const* k_ptrs, int32_t n_tokens,
                                 int64_t hd_pairs, float* __restrict__ kf) {
  std::memset(kf, 0,
              static_cast<size_t>(hd_pairs * 2 * kTileTokens * sizeof(float)));
  for (int32_t t = 0; t < n_tokens; ++t) {
    const int32_t* src = k_ptrs[t];
    float* dst = kf + t;
    for (int64_t j = 0; j < hd_pairs; ++j) {
      const uint32_t x = static_cast<uint32_t>(src[j * 16]);
      const uint32_t even = x << 16;
      const uint32_t odd = x & 0xFFFF0000u;
      std::memcpy(dst + (2 * j) * kTileTokens, &even, sizeof(float));
      std::memcpy(dst + (2 * j + 1) * kTileTokens, &odd, sizeof(float));
    }
  }
}

// logits[r][0:32] = sum_d q[r][d] * kf[d][0:32], NR query heads at a time:
// NR x 4 independent FMA chains.
template <int NR>
QSA_AVX2_FN inline void qk_rows(const float* __restrict__ q, int64_t head_dim,
                                const float* __restrict__ kf,
                                float* __restrict__ logits) {
  __m256 a[NR][4];
  for (int i = 0; i < NR; ++i) {
    for (int v = 0; v < 4; ++v) {
      a[i][v] = _mm256_setzero_ps();
    }
  }
  for (int64_t d = 0; d < head_dim; ++d) {
    const float* k = kf + d * kTileTokens;
    const __m256 k0 = _mm256_load_ps(k);
    const __m256 k1 = _mm256_load_ps(k + 8);
    const __m256 k2 = _mm256_load_ps(k + 16);
    const __m256 k3 = _mm256_load_ps(k + 24);
    for (int i = 0; i < NR; ++i) {
      const __m256 b = _mm256_broadcast_ss(q + i * head_dim + d);
      a[i][0] = _mm256_fmadd_ps(b, k0, a[i][0]);
      a[i][1] = _mm256_fmadd_ps(b, k1, a[i][1]);
      a[i][2] = _mm256_fmadd_ps(b, k2, a[i][2]);
      a[i][3] = _mm256_fmadd_ps(b, k3, a[i][3]);
    }
  }
  for (int i = 0; i < NR; ++i) {
    for (int v = 0; v < 4; ++v) {
      _mm256_store_ps(logits + i * kTileTokens + v * 8, a[i][v]);
    }
  }
}

QSA_AVX2_FN void qk_logits(const TileCtx& c) {
  int32_t r = 0;
  for (; r + 2 <= c.m; r += 2) {
    qk_rows<2>(c.q + r * c.head_dim, c.head_dim, c.kf,
               c.logits + r * kTileTokens);
  }
  if (r < c.m) {
    qk_rows<1>(c.q + r * c.head_dim, c.head_dim, c.kf,
               c.logits + r * kTileTokens);
  }
}

// Online softmax over the tile: logits[m][32] (first `n_tokens` columns valid)
// become weights relative to the new running max; acc_out is rescaled.
QSA_AVX2_FN void online_softmax(const TileCtx& c, int32_t n_tokens) {
  const __m256 v_scale = _mm256_set1_ps(c.scale);
  const __m256 v_neg_inf =
      _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  const __m256 v_clamp_low = _mm256_set1_ps(-88.0f);
  const __m256i v_n = _mm256_set1_epi32(n_tokens);
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256 mask[4];
  for (int v = 0; v < 4; ++v) {
    mask[v] = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        v_n, _mm256_add_epi32(lane, _mm256_set1_epi32(v * 8))));
  }

  for (int32_t r = 0; r < c.m; ++r) {
    float* row = c.logits + r * kTileTokens;
    __m256 l[4];
    for (int v = 0; v < 4; ++v) {
      l[v] = _mm256_blendv_ps(
          v_neg_inf, _mm256_mul_ps(_mm256_load_ps(row + v * 8), v_scale),
          mask[v]);
    }
    const float tile_max = hmax256(
        _mm256_max_ps(_mm256_max_ps(l[0], l[1]), _mm256_max_ps(l[2], l[3])));
    const float prev_max = c.running_max[r];
    const float prev_sum = c.running_sum[r];
    const float new_max =
        prev_sum > 0.0f ? std::max(prev_max, tile_max) : tile_max;

    if (prev_sum > 0.0f && new_max != prev_max) {
      const float alpha = std::exp(prev_max - new_max);
      c.running_sum[r] = prev_sum * alpha;
      const __m256 v_alpha = _mm256_set1_ps(alpha);
      float* out_r = c.acc_out + r * c.head_dim;
      for (int64_t d = 0; d < c.head_dim; d += 8) {
        _mm256_store_ps(out_r + d,
                        _mm256_mul_ps(_mm256_load_ps(out_r + d), v_alpha));
      }
    }

    const __m256 v_new_max = _mm256_set1_ps(new_max);
    __m256 sum = _mm256_setzero_ps();
    for (int v = 0; v < 4; ++v) {
      const __m256 s =
          _mm256_max_ps(_mm256_sub_ps(l[v], v_new_max), v_clamp_low);
      const __m256 p = _mm256_and_ps(exp_ps_avx2(s), mask[v]);
      _mm256_store_ps(row + v * 8, p);
      sum = _mm256_add_ps(sum, p);
    }
    c.running_max[r] = new_max;
    c.running_sum[r] += hsum256(sum);
  }
}

// acc[r][0:8] += sum_t p[r][t] * vt[t][0:8] for NR query heads at a time:
// NR independent FMA chains.
template <int NR>
QSA_AVX2_FN inline void pv_rows(const float* __restrict__ p,
                                const float* __restrict__ vt, int32_t n_tokens,
                                float* __restrict__ acc, int64_t acc_stride) {
  __m256 a[NR];
  for (int i = 0; i < NR; ++i) {
    a[i] = _mm256_load_ps(acc + i * acc_stride);
  }
  for (int32_t t = 0; t < n_tokens; ++t) {
    const __m256 v = _mm256_load_ps(vt + t * 8);
    for (int i = 0; i < NR; ++i) {
      a[i] = _mm256_fmadd_ps(_mm256_broadcast_ss(p + i * kTileTokens + t), v,
                             a[i]);
    }
  }
  for (int i = 0; i < NR; ++i) {
    _mm256_store_ps(acc + i * acc_stride, a[i]);
  }
}

QSA_AVX2_FN inline void pv_accumulate(const TileCtx& c, int32_t n_tokens,
                                      int64_t dim0) {
  int32_t r = 0;
  for (; r + 8 <= c.m; r += 8) {
    pv_rows<8>(c.logits + r * kTileTokens, c.vt, n_tokens,
               c.acc_out + r * c.head_dim + dim0, c.head_dim);
  }
  for (; r + 4 <= c.m; r += 4) {
    pv_rows<4>(c.logits + r * kTileTokens, c.vt, n_tokens,
               c.acc_out + r * c.head_dim + dim0, c.head_dim);
  }
  for (; r < c.m; ++r) {
    pv_rows<1>(c.logits + r * kTileTokens, c.vt, n_tokens,
               c.acc_out + r * c.head_dim + dim0, c.head_dim);
  }
}

// One tile of `n_blocks` (1..8) aligned 4-token compressed blocks.
QSA_AVX2_FN void run_block4_tile(const TileCtx& c, int32_t n_blocks,
                                 const BlockLoc* __restrict__ locs) {
  const int64_t hd_pairs = c.head_dim / 2;
  const int64_t k_group_i32_stride = 16 * hd_pairs;

  const int32_t* k_ptrs[8];
  const at::BFloat16* v_ptrs[8];
  for (int32_t bi = 0; bi < n_blocks; ++bi) {
    const int64_t page = locs[bi].phys_page;
    const int64_t off = locs[bi].block_offset;
    k_ptrs[bi] =
        reinterpret_cast<const int32_t*>(c.kc + page * c.kc_block_stride +
                                         c.kv_head * c.kc_head_stride) +
        (off >> 4) * k_group_i32_stride + (off & 15);
    v_ptrs[bi] = c.vc + page * c.vc_block_stride +
                 c.kv_head * c.vc_head_stride + (off >> 1) * 32;
  }

  gather_k_block4(k_ptrs, n_blocks, hd_pairs, c.kf);
  qk_logits(c);
  const int32_t n_tokens = n_blocks * 4;
  online_softmax(c, n_tokens);

  // Values: per 16-dim strip, each block holds two token pairs of 32 BF16
  // ([16 dims][2 tokens]); one 256-bit load covers 8 dims of both tokens.
  const __m256i odd_mask = _mm256_set1_epi32(static_cast<int32_t>(0xFFFF0000u));
  const int64_t v_strip_stride = c.block_size * 16;
  for (int64_t dim0 = 0; dim0 < c.head_dim; dim0 += 8) {
    const int64_t src_off = (dim0 / 16) * v_strip_stride + (dim0 & 8) * 2;
    for (int32_t bi = 0; bi < n_blocks; ++bi) {
      const at::BFloat16* src = v_ptrs[bi] + src_off;
      const __m256i x0 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
      const __m256i x1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
      float* dst = c.vt + bi * 32;
      _mm256_store_ps(dst, _mm256_castsi256_ps(_mm256_slli_epi32(x0, 16)));
      _mm256_store_ps(dst + 8,
                      _mm256_castsi256_ps(_mm256_and_si256(x0, odd_mask)));
      _mm256_store_ps(dst + 16, _mm256_castsi256_ps(_mm256_slli_epi32(x1, 16)));
      _mm256_store_ps(dst + 24,
                      _mm256_castsi256_ps(_mm256_and_si256(x1, odd_mask)));
    }
    pv_accumulate(c, n_tokens, dim0);
  }
}

// One tile of `n_tokens` (1..32) individual tokens (causal open-group tail, or
// a compress_ratio other than 4).
QSA_AVX2_FN void run_token_tile(const TileCtx& c, int32_t n_tokens,
                                const BlockLoc* __restrict__ tok_locs) {
  const int64_t hd_pairs = c.head_dim / 2;
  const int64_t k_group_i32_stride = 16 * hd_pairs;

  const int32_t* k_ptrs[kTileTokens];
  const at::BFloat16* v_ptrs[kTileTokens];  // start of the token's pair
  bool v_odd[kTileTokens];
  for (int32_t t = 0; t < n_tokens; ++t) {
    const int64_t page = tok_locs[t].phys_page;
    const int64_t off = tok_locs[t].block_offset;
    k_ptrs[t] =
        reinterpret_cast<const int32_t*>(c.kc + page * c.kc_block_stride +
                                         c.kv_head * c.kc_head_stride) +
        (off >> 4) * k_group_i32_stride + (off & 15);
    v_ptrs[t] = c.vc + page * c.vc_block_stride + c.kv_head * c.vc_head_stride +
                (off >> 1) * 32;
    v_odd[t] = (off & 1) != 0;
  }

  gather_k_tokens(k_ptrs, n_tokens, hd_pairs, c.kf);
  qk_logits(c);
  online_softmax(c, n_tokens);

  const __m256i odd_mask = _mm256_set1_epi32(static_cast<int32_t>(0xFFFF0000u));
  const int64_t v_strip_stride = c.block_size * 16;
  for (int64_t dim0 = 0; dim0 < c.head_dim; dim0 += 8) {
    const int64_t src_off = (dim0 / 16) * v_strip_stride + (dim0 & 8) * 2;
    for (int32_t t = 0; t < n_tokens; ++t) {
      const __m256i x = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(v_ptrs[t] + src_off));
      const __m256i f =
          v_odd[t] ? _mm256_and_si256(x, odd_mask) : _mm256_slli_epi32(x, 16);
      _mm256_store_ps(c.vt + t * 8, _mm256_castsi256_ps(f));
    }
    pv_accumulate(c, n_tokens, dim0);
  }
}

template <typename T>
T* align32(T* p) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  return reinterpret_cast<T*>((addr + 31u) & ~static_cast<uintptr_t>(31u));
}

template <typename page_t>
void qsa_sparse_attention_avx2_impl(
    const at::BFloat16* __restrict__ q_ptr, int64_t q_row_stride,
    int64_t q_head_stride, const at::BFloat16* __restrict__ kc_ptr,
    int64_t kc_block_stride, int64_t kc_head_stride,
    const at::BFloat16* __restrict__ vc_ptr, int64_t vc_block_stride,
    int64_t vc_head_stride, const int32_t* __restrict__ block_indices_ptr,
    int64_t bi_row_stride, const page_t* __restrict__ bt_ptr,
    int64_t bt_req_stride, const int32_t* __restrict__ row_req_ptr,
    const int64_t* __restrict__ row_qpos_ptr,
    const int64_t* __restrict__ row_seqlen_ptr,
    at::BFloat16* __restrict__ out_ptr, int64_t out_row_stride,
    int64_t out_head_stride, int64_t num_tokens, int64_t num_heads,
    int64_t num_kv_heads, int64_t head_dim, int64_t num_cache_blocks,
    int64_t block_size, int64_t max_pages, int64_t block_topk,
    int64_t compress_ratio, float scale) {
  const int64_t group_size = num_heads / num_kv_heads;
  const int64_t base_work = num_tokens * num_kv_heads;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());

  // Few rows, many threads: split each row's block list across threads and
  // merge the partial softmaxes by their log-sum-exp (as the AMX kernel).
  int64_t num_splits = 1;
  if (base_work < num_threads && block_topk >= 16) {
    const int64_t desired = (num_threads + base_work - 1) / base_work;
    const int64_t max_useful = std::max<int64_t>(1, block_topk / 8);
    num_splits = std::min<int64_t>({16, max_useful, desired});
  }

  at::Tensor partial_out_tensor;
  at::Tensor partial_lse_tensor;
  float* partial_out_ptr = nullptr;
  float* partial_lse_ptr = nullptr;
  if (num_splits > 1) {
    partial_out_tensor =
        at::empty({num_tokens, num_kv_heads, num_splits, group_size, head_dim},
                  at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_lse_tensor =
        at::empty({num_tokens, num_kv_heads, num_splits, group_size},
                  at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
    partial_out_ptr = partial_out_tensor.data_ptr<float>();
    partial_lse_ptr = partial_lse_tensor.data_ptr<float>();
  }

  const int64_t total_tasks = num_tokens * num_kv_heads * num_splits;
  const bool fast_block4 = (compress_ratio == 4);

  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    // Thread-local 32-byte aligned scratch buffers.
    std::vector<float> q_vec(static_cast<size_t>(kMaxRows * head_dim) + 8);
    std::vector<float> kf_vec(static_cast<size_t>(head_dim * kTileTokens) + 8);
    std::vector<float> acc_vec(static_cast<size_t>(kMaxRows * head_dim) + 8);
    float* q_buf = align32(q_vec.data());

    alignas(32) float logits_buf[kMaxRows * kTileTokens];
    alignas(32) float vt_buf[kTileTokens * 8];
    alignas(32) float running_max[kMaxRows];
    alignas(32) float running_sum[kMaxRows];

    TileCtx c;
    c.head_dim = head_dim;
    c.block_size = block_size;
    c.kc_block_stride = kc_block_stride;
    c.kc_head_stride = kc_head_stride;
    c.vc_block_stride = vc_block_stride;
    c.vc_head_stride = vc_head_stride;
    c.scale = scale;
    c.kc = kc_ptr;
    c.vc = vc_ptr;
    c.q = q_buf;
    c.kf = align32(kf_vec.data());
    c.logits = logits_buf;
    c.vt = vt_buf;
    c.running_max = running_max;
    c.running_sum = running_sum;
    c.acc_out = align32(acc_vec.data());
    float* acc_out = c.acc_out;

    BlockLoc block_batch[8];
    BlockLoc tok_batch[kTileTokens];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t split_id = task % num_splits;
      const int64_t tmp = task / num_splits;
      const int64_t kv_head = tmp % num_kv_heads;
      const int64_t token = tmp / num_kv_heads;
      c.kv_head = kv_head;

      const int32_t req = row_req_ptr[token];
      const int64_t q_pos = row_qpos_ptr[token];
      const int64_t seq_len = row_seqlen_ptr[token];
      const int64_t complete_blocks =
          (req >= 0 && q_pos >= 0 && seq_len > 0)
              ? std::min<int64_t>({(q_pos + 1) / compress_ratio,
                                   seq_len / compress_ratio, block_topk})
              : 0;
      const int64_t blk_start = (split_id * complete_blocks) / num_splits;
      const int64_t blk_end = ((split_id + 1) * complete_blocks) / num_splits;
      const bool handle_tail = (split_id == num_splits - 1);

      const int32_t* bi_row = block_indices_ptr + token * bi_row_stride;
      const page_t* bt_row =
          req >= 0 ? (bt_ptr + static_cast<int64_t>(req) * bt_req_stride)
                   : nullptr;

      for (int64_t qh_start = 0; qh_start < group_size; qh_start += kMaxRows) {
        const int32_t m = static_cast<int32_t>(
            std::min<int64_t>(kMaxRows, group_size - qh_start));
        c.m = m;

        const int64_t first_q_head = kv_head * group_size + qh_start;
        for (int32_t r = 0; r < m; ++r) {
          bf16_to_f32(
              q_ptr + token * q_row_stride + (first_q_head + r) * q_head_stride,
              q_buf + r * head_dim, head_dim);
          running_max[r] = -std::numeric_limits<float>::infinity();
          running_sum[r] = 0.0f;
        }
        std::memset(acc_out, 0,
                    static_cast<size_t>(m * head_dim * sizeof(float)));

        if (req >= 0 && seq_len > 0) {
          if (fast_block4) {
            int32_t n_blk = 0;
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              const int64_t logical_tok0 = static_cast<int64_t>(blk) * 4;
              if (logical_tok0 + 3 >= seq_len) {
                continue;
              }
              const int64_t lpage = logical_tok0 / block_size;
              if (lpage >= max_pages) {
                continue;
              }
              const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
              if (ppage < 0 || ppage >= num_cache_blocks) {
                continue;
              }
              block_batch[n_blk++] = {
                  static_cast<int32_t>(ppage),
                  static_cast<int32_t>(logical_tok0 % block_size)};
              if (n_blk == 8) {
                run_block4_tile(c, 8, block_batch);
                n_blk = 0;
              }
            }
            if (n_blk > 0) {
              run_block4_tile(c, n_blk, block_batch);
            }
          } else {
            int32_t n_tok = 0;
            for (int64_t j = blk_start; j < blk_end; ++j) {
              const int32_t blk = bi_row[j];
              if (blk < 0) {
                continue;
              }
              for (int64_t o = 0; o < compress_ratio; ++o) {
                const int64_t lt =
                    static_cast<int64_t>(blk) * compress_ratio + o;
                if (lt < 0 || lt >= seq_len) {
                  continue;
                }
                const int64_t lpage = lt / block_size;
                if (lpage >= max_pages) {
                  continue;
                }
                const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
                if (ppage < 0 || ppage >= num_cache_blocks) {
                  continue;
                }
                tok_batch[n_tok++] = {static_cast<int32_t>(ppage),
                                      static_cast<int32_t>(lt % block_size)};
                if (n_tok == kTileTokens) {
                  run_token_tile(c, kTileTokens, tok_batch);
                  n_tok = 0;
                }
              }
            }
            if (n_tok > 0) {
              run_token_tile(c, n_tok, tok_batch);
            }
          }

          if (handle_tail && q_pos >= 0) {
            const int64_t tail_start =
                ((q_pos + 1) / compress_ratio) * compress_ratio;
            const int64_t tail_count =
                std::min<int64_t>((q_pos + 1) - tail_start, compress_ratio - 1);
            int32_t n_tail = 0;
            for (int64_t t = 0; t < tail_count; ++t) {
              const int64_t lt = tail_start + t;
              if (lt < 0 || lt >= seq_len) {
                continue;
              }
              const int64_t lpage = lt / block_size;
              if (lpage >= max_pages) {
                continue;
              }
              const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
              if (ppage < 0 || ppage >= num_cache_blocks) {
                continue;
              }
              tok_batch[n_tail++] = {static_cast<int32_t>(ppage),
                                     static_cast<int32_t>(lt % block_size)};
            }
            if (n_tail > 0) {
              run_token_tile(c, n_tail, tok_batch);
            }
          }
        }

        if (num_splits == 1) {
          for (int32_t r = 0; r < m; ++r) {
            at::BFloat16* out_r = out_ptr + token * out_row_stride +
                                  (first_q_head + r) * out_head_stride;
            if (running_sum[r] > 0.0f) {
              store_bf16_row_normalized(out_r, acc_out + r * head_dim, head_dim,
                                        1.0f / running_sum[r]);
            } else {
              std::memset(out_r, 0,
                          static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
            }
          }
        } else {
          const int64_t split_base =
              ((token * num_kv_heads + kv_head) * num_splits + split_id) *
                  group_size +
              qh_start;
          for (int32_t r = 0; r < m; ++r) {
            float* p_out_r = partial_out_ptr + (split_base + r) * head_dim;
            if (running_sum[r] > 0.0f) {
              partial_lse_ptr[split_base + r] =
                  running_max[r] + std::log(running_sum[r]);
              store_fp32_row_normalized(p_out_r, acc_out + r * head_dim,
                                        head_dim, 1.0f / running_sum[r]);
            } else {
              partial_lse_ptr[split_base + r] =
                  -std::numeric_limits<float>::infinity();
            }
          }
        }
      }
    }
  });

  if (num_splits > 1) {
    at::parallel_for(
        0, num_tokens * num_kv_heads, 1, [&](int64_t begin, int64_t end) {
          std::vector<float> merged_vec(static_cast<size_t>(head_dim));
          float* merged = merged_vec.data();
          for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t token = idx / num_kv_heads;
            const int64_t kv_head = idx % num_kv_heads;
            const int64_t kv_base = idx * num_splits * group_size;

            for (int64_t r = 0; r < group_size; ++r) {
              float max_lse = -std::numeric_limits<float>::infinity();
              for (int64_t s = 0; s < num_splits; ++s) {
                max_lse = std::max(
                    max_lse, partial_lse_ptr[kv_base + s * group_size + r]);
              }
              at::BFloat16* out_r =
                  out_ptr + token * out_row_stride +
                  (kv_head * group_size + r) * out_head_stride;
              if (!std::isfinite(max_lse)) {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
                continue;
              }
              std::memset(merged, 0,
                          static_cast<size_t>(head_dim * sizeof(float)));
              float weight_sum = 0.0f;
              for (int64_t s = 0; s < num_splits; ++s) {
                const float lse = partial_lse_ptr[kv_base + s * group_size + r];
                if (!std::isfinite(lse)) {
                  continue;
                }
                const float w = std::exp(lse - max_lse);
                weight_sum += w;
                axpy_row(
                    merged,
                    partial_out_ptr + (kv_base + s * group_size + r) * head_dim,
                    head_dim, w);
              }
              if (weight_sum > 0.0f) {
                store_bf16_row_normalized(out_r, merged, head_dim,
                                          1.0f / weight_sum);
              } else {
                std::memset(
                    out_r, 0,
                    static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
              }
            }
          }
        });
  }
}

// tetnic 2026-12-23: dense (full causal) attention over the packed QSA
// cache, AVX2 tier. Same layout as the QSA sparse kernel and the AMX
// reshape writer; replaces cpu_attention_with_kv_cache on CPUs without
// AMX (where the scheduler metadata would bake in isa="amx"). One split,
// no partial/LSE merge: the dense path is used while
// max_seq_len <= indexer_topk, so a single pass over every attended
// token is acceptable; run_token_tile handles the FP32 online softmax.
template <typename bt_t>
void qsa_dense_attention_avx2_impl(
    const at::BFloat16* __restrict__ q_ptr, int64_t q_row_stride,
    int64_t q_head_stride, const at::BFloat16* __restrict__ kc_ptr,
    int64_t kc_block_stride, int64_t kc_head_stride,
    const at::BFloat16* __restrict__ vc_ptr, int64_t vc_block_stride,
    int64_t vc_head_stride, const void* qsl_void, bool qsl_i64,
    const void* seq_void, bool seq_i64, const bt_t* __restrict__ bt_ptr,
    int64_t bt_req_stride, at::BFloat16* __restrict__ out_ptr,
    int64_t out_row_stride, int64_t out_head_stride, int64_t num_tokens,
    int64_t num_heads, int64_t num_kv_heads, int64_t head_dim,
    int64_t num_cache_blocks, int64_t block_size, int64_t max_pages,
    float scale) {
  const int64_t group_size = num_heads / num_kv_heads;

  // Resolve per-token request and query position from query_start_loc:
  // token t belongs to request r while query_start_loc[r] <= t <
  // query_start_loc[r + 1]; its position is seq_len[r] - qlen[r] + j.
  // The wrapper guarantees monotonic boundaries, so a single forward scan
  // tracks the request. Sequence lengths are resolved too, so the hot loop
  // reads only int64 vectors.
  std::vector<int32_t> row_req(num_tokens);
  std::vector<int64_t> row_qpos(num_tokens);
  std::vector<int64_t> row_seqlen(num_tokens);
  {
    int64_t r = 0;
    for (int64_t t = 0; t < num_tokens; ++t) {
      while (t >= read_idx(qsl_void, qsl_i64, r + 1)) ++r;
      row_req[t] = static_cast<int32_t>(r);
      const int64_t qlen =
          read_idx(qsl_void, qsl_i64, r + 1) - read_idx(qsl_void, qsl_i64, r);
      row_qpos[t] = read_idx(seq_void, seq_i64, r) - qlen +
                    (t - read_idx(qsl_void, qsl_i64, r));
      row_seqlen[t] = read_idx(seq_void, seq_i64, r);
    }
  }

  const int64_t total_tasks = num_tokens * num_kv_heads;
  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> q_vec(static_cast<size_t>(kMaxRows * head_dim) + 8);
    std::vector<float> kf_vec(static_cast<size_t>(head_dim * kTileTokens) + 8);
    std::vector<float> acc_vec(static_cast<size_t>(kMaxRows * head_dim) + 8);
    float* q_buf = align32(q_vec.data());

    alignas(32) float logits_buf[kMaxRows * kTileTokens];
    alignas(32) float vt_buf[kTileTokens * 8];
    alignas(32) float running_max[kMaxRows];
    alignas(32) float running_sum[kMaxRows];

    TileCtx c;
    c.head_dim = head_dim;
    c.block_size = block_size;
    c.kc_block_stride = kc_block_stride;
    c.kc_head_stride = kc_head_stride;
    c.vc_block_stride = vc_block_stride;
    c.vc_head_stride = vc_head_stride;
    c.scale = scale;
    c.kc = kc_ptr;
    c.vc = vc_ptr;
    c.q = q_buf;
    c.kf = align32(kf_vec.data());
    c.logits = logits_buf;
    c.vt = vt_buf;
    c.running_max = running_max;
    c.running_sum = running_sum;
    c.acc_out = align32(acc_vec.data());
    float* acc_out = c.acc_out;

    BlockLoc tok_batch[kTileTokens];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t kv_head = task % num_kv_heads;
      const int64_t token = task / num_kv_heads;
      c.kv_head = kv_head;
      const int32_t req = row_req[token];
      const int64_t q_pos = row_qpos[token];
      const int64_t seq_len = row_seqlen[token];
      const bt_t* bt_row =
          bt_ptr + static_cast<int64_t>(req) * bt_req_stride;

      for (int64_t qh_start = 0; qh_start < group_size; qh_start += kMaxRows) {
        const int32_t m = static_cast<int32_t>(
            std::min<int64_t>(kMaxRows, group_size - qh_start));
        c.m = m;
        const int64_t first_q_head = kv_head * group_size + qh_start;
        for (int32_t r = 0; r < m; ++r) {
          bf16_to_f32(
              q_ptr + token * q_row_stride + (first_q_head + r) * q_head_stride,
              q_buf + r * head_dim, head_dim);
          running_max[r] = -std::numeric_limits<float>::infinity();
          running_sum[r] = 0.0f;
        }
        std::memset(acc_out, 0,
                    static_cast<size_t>(m * head_dim * sizeof(float)));

        if (seq_len > 0) {
          int32_t n_tok = 0;
          for (int64_t lt = 0; lt <= q_pos; ++lt) {
            const int64_t lpage = lt / block_size;
            if (lpage >= max_pages) {
              break;
            }
            const int64_t ppage = static_cast<int64_t>(bt_row[lpage]);
            if (ppage < 0 || ppage >= num_cache_blocks) {
              continue;
            }
            tok_batch[n_tok++] = {static_cast<int32_t>(ppage),
                                  static_cast<int32_t>(lt % block_size)};
            if (n_tok == kTileTokens) {
              run_token_tile(c, kTileTokens, tok_batch);
              n_tok = 0;
            }
          }
          if (n_tok > 0) {
            run_token_tile(c, n_tok, tok_batch);
          }
        }

        for (int32_t r = 0; r < m; ++r) {
          at::BFloat16* out_r = out_ptr + token * out_row_stride +
                                (first_q_head + r) * out_head_stride;
          if (running_sum[r] > 0.0f) {
            store_bf16_row_normalized(out_r, acc_out + r * head_dim, head_dim,
                                      1.0f / running_sum[r]);
          } else {
            std::memset(out_r, 0,
                        static_cast<size_t>(head_dim * sizeof(at::BFloat16)));
          }
        }
      }
    }
  });
}

}  // namespace

void qsa_sparse_attention_cpu(
    const at::Tensor& query, const at::Tensor& key_cache,
    const at::Tensor& value_cache, const at::Tensor& block_indices,
    const at::Tensor& block_table, const at::Tensor& token_to_req,
    const at::Tensor& query_positions, const at::Tensor& seq_lens,
    int64_t compress_ratio, double scale, at::Tensor& output) {
  static const bool isa_ready =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  TORCH_CHECK(isa_ready,
              "qsa_sparse_attention_cpu (AVX2 build) requires AVX2 and FMA");

  TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.sizes() == key_cache.sizes() &&
                  output.sizes() == query.sizes() &&
                  query.scalar_type() == at::kBFloat16 &&
                  key_cache.scalar_type() == at::kBFloat16 &&
                  value_cache.scalar_type() == at::kBFloat16 &&
                  output.scalar_type() == at::kBFloat16 &&
                  block_indices.dim() == 2 &&
                  block_indices.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && token_to_req.dim() == 1 &&
                  query_positions.dim() == 1 && seq_lens.dim() == 1,
              "qsa_sparse_attention_cpu: invalid tensor ranks or dtypes");

  const int64_t num_tokens = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_cache_blocks = key_cache.size(0);
  const int64_t num_kv_heads = key_cache.size(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_reqs = block_table.size(0);
  const int64_t max_pages = block_table.size(1);

  TORCH_CHECK(key_cache.size(3) == head_dim && head_dim > 0 &&
                  head_dim % 32 == 0 && block_size > 0 &&
                  block_size % 32 == 0 && num_kv_heads > 0 &&
                  num_heads % num_kv_heads == 0 &&
                  block_indices.size(0) == num_tokens &&
                  token_to_req.size(0) == num_tokens &&
                  query_positions.size(0) == num_tokens &&
                  seq_lens.size(0) == num_reqs && compress_ratio > 0 &&
                  compress_ratio <= 32,
              "qsa_sparse_attention_cpu: invalid shapes or alignment");
  TORCH_CHECK(query.stride(2) == 1 && output.stride(2) == 1 &&
                  block_indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(2) == head_dim &&
                  value_cache.stride(2) == head_dim &&
                  token_to_req.is_contiguous() &&
                  query_positions.is_contiguous() && seq_lens.is_contiguous(),
              "qsa_sparse_attention_cpu: inputs must be contiguous");

  if (num_tokens == 0) {
    return;
  }

  const bool req_i64 = check_idx_tensor(
      token_to_req, "qsa_sparse_attention_cpu", "token_to_req");
  const bool pos_i64 = check_idx_tensor(
      query_positions, "qsa_sparse_attention_cpu", "query_positions");
  const bool seq_i64 =
      check_idx_tensor(seq_lens, "qsa_sparse_attention_cpu", "seq_lens");

  std::vector<int32_t> row_req(num_tokens);
  std::vector<int64_t> row_qpos(num_tokens);
  std::vector<int64_t> row_seqlen(num_tokens);
  const void* req_void = token_to_req.const_data_ptr();
  const void* pos_void = query_positions.const_data_ptr();
  const void* seq_void = seq_lens.const_data_ptr();

  for (int64_t t = 0; t < num_tokens; ++t) {
    const int64_t r = read_idx(req_void, req_i64, t);
    if (r < 0 || r >= num_reqs) {
      row_req[t] = -1;
      row_qpos[t] = -1;
      row_seqlen[t] = 0;
    } else {
      row_req[t] = static_cast<int32_t>(r);
      row_qpos[t] = read_idx(pos_void, pos_i64, t);
      row_seqlen[t] = read_idx(seq_void, seq_i64, r);
    }
  }

  const auto* q_ptr = query.const_data_ptr<at::BFloat16>();
  const auto* kc_ptr = key_cache.const_data_ptr<at::BFloat16>();
  const auto* vc_ptr = value_cache.const_data_ptr<at::BFloat16>();
  const auto* bi_ptr = block_indices.const_data_ptr<int32_t>();
  auto* out_ptr = output.data_ptr<at::BFloat16>();
  const float scale_f = static_cast<float>(scale);

  if (block_table.scalar_type() == at::kInt) {
    qsa_sparse_attention_avx2_impl<int32_t>(
        q_ptr, query.stride(0), query.stride(1), kc_ptr, key_cache.stride(0),
        key_cache.stride(1), vc_ptr, value_cache.stride(0),
        value_cache.stride(1), bi_ptr, block_indices.stride(0),
        block_table.const_data_ptr<int32_t>(), block_table.stride(0),
        row_req.data(), row_qpos.data(), row_seqlen.data(), out_ptr,
        output.stride(0), output.stride(1), num_tokens, num_heads, num_kv_heads,
        head_dim, num_cache_blocks, block_size, max_pages,
        block_indices.size(1), compress_ratio, scale_f);
  } else if (block_table.scalar_type() == at::kLong) {
    qsa_sparse_attention_avx2_impl<int64_t>(
        q_ptr, query.stride(0), query.stride(1), kc_ptr, key_cache.stride(0),
        key_cache.stride(1), vc_ptr, value_cache.stride(0),
        value_cache.stride(1), bi_ptr, block_indices.stride(0),
        block_table.const_data_ptr<int64_t>(), block_table.stride(0),
        row_req.data(), row_qpos.data(), row_seqlen.data(), out_ptr,
        output.stride(0), output.stride(1), num_tokens, num_heads, num_kv_heads,
        head_dim, num_cache_blocks, block_size, max_pages,
        block_indices.size(1), compress_ratio, scale_f);
  } else {
    TORCH_CHECK(false,
                "qsa_sparse_attention_cpu: block_table must be int32 or int64");
  }
}

// Write K/V rows into the packed QSA cache layout (quadword key groups
// of 16 tokens; value strips of 16 dims x block_size tokens) for CPUs
// without AMX. A pure permutation, so a scalar OMP loop is enough; the
// AMX writer (csrc/cpu/cpu_attn_amx.hpp::reshape_and_cache) produces the
// same layout and the QSA kernels read it unchanged.
void qsa_reshape_and_cache_cpu(const at::Tensor& key, const at::Tensor& value,
                               at::Tensor& key_cache, at::Tensor& value_cache,
                               const at::Tensor& slot_mapping) {
  static const bool isa_ready =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  TORCH_CHECK(isa_ready,
              "qsa_reshape_and_cache_cpu (AVX2 build) requires AVX2 and FMA");

  TORCH_CHECK(key.dim() == 3 && value.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.dim() == 4 &&
                  key_cache.sizes() == value_cache.sizes() &&
                  key.size(1) == key_cache.size(1) &&
                  key.size(2) == key_cache.size(3) &&
                  value.size(1) == value_cache.size(1) &&
                  value.size(2) == value_cache.size(3) &&
                  key.scalar_type() == at::kBFloat16 &&
                  value.scalar_type() == at::kBFloat16 &&
                  key_cache.scalar_type() == at::kBFloat16 &&
                  value_cache.scalar_type() == at::kBFloat16 &&
                  slot_mapping.dim() == 1 &&
                  slot_mapping.size(0) <= key.size(0) &&
                  slot_mapping.size(0) <= value.size(0),
              "qsa_reshape_and_cache_cpu: invalid tensor ranks or shapes");
  TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1,
              "qsa_reshape_and_cache_cpu: non-contiguous last dim");
  const int64_t block_size = key_cache.size(2);
  const int64_t head_dim = key_cache.size(3);
  TORCH_CHECK(block_size % 16 == 0 && head_dim % 16 == 0,
              "qsa_reshape_and_cache_cpu: block_size and head_dim must "
              "be multiples of 16 (packed QSA layout)");
  const bool slot_i64 = check_idx_tensor(slot_mapping,
                                         "qsa_reshape_and_cache_cpu",
                                         "slot_mapping");
  TORCH_CHECK(slot_mapping.is_contiguous(),
              "qsa_reshape_and_cache_cpu: slot_mapping must be contiguous");

  const int64_t num_blocks = key_cache.size(0);
  const int64_t num_heads = key.size(1);
  const int64_t hd_pairs = head_dim / 2;
  // One write per slot_mapping entry: entry j reads source row j.
  const int64_t num_slots = slot_mapping.size(0);
  const at::BFloat16* k_src = key.data_ptr<at::BFloat16>();
  const at::BFloat16* v_src = value.data_ptr<at::BFloat16>();
  at::BFloat16* k_dst = key_cache.data_ptr<at::BFloat16>();
  at::BFloat16* v_dst = value_cache.data_ptr<at::BFloat16>();
  const int64_t k_row_stride = key.stride(0);
  const int64_t k_head_stride = key.stride(1);
  const int64_t v_row_stride = value.stride(0);
  const int64_t v_head_stride = value.stride(1);
  const int64_t kc_block_stride = key_cache.stride(0);
  const int64_t kc_head_stride = key_cache.stride(1);
  const int64_t vc_block_stride = value_cache.stride(0);
  const int64_t vc_head_stride = value_cache.stride(1);
  const void* slot_ptr = slot_mapping.const_data_ptr();

  at::parallel_for(
      0, num_slots * num_heads, 1,
      [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
          const int64_t head = task % num_heads;
          const int64_t token = task / num_heads;
          const int64_t slot = read_idx(slot_ptr, slot_i64, token);
          if (slot < 0 || slot >= num_blocks * block_size) {
            continue;
          }
          const int64_t block = slot / block_size;
          const int64_t off = slot % block_size;
          const at::BFloat16* k_row =
              k_src + token * k_row_stride + head * k_head_stride;
          at::BFloat16* k_slab = k_dst + block * kc_block_stride +
                                 head * kc_head_stride;
          for (int64_t pair = 0; pair < hd_pairs; ++pair) {
            at::BFloat16* dst =
                k_slab + ((off >> 4) * hd_pairs + pair) * 32 + (off & 15) * 2;
            dst[0] = k_row[pair * 2];
            dst[1] = k_row[pair * 2 + 1];
          }
          const at::BFloat16* v_row =
              v_src + token * v_row_stride + head * v_head_stride;
          at::BFloat16* v_slab = v_dst + block * vc_block_stride +
                                 head * vc_head_stride;
          // Stored as [strip (16 dims)][pair (block_size/2)][dim_in_16][token_in_pair].
          const int64_t pair = off >> 1;
          const int64_t token_in_pair = off & 1;
          for (int64_t strip = 0; strip < head_dim / 16; ++strip) {
            const int64_t dst_base =
                ((strip * (block_size / 2) + pair) * 16) * 2 + token_in_pair;
            for (int64_t d16 = 0; d16 < 16; ++d16) {
              v_slab[dst_base + d16 * 2] = v_row[strip * 16 + d16];
            }
          }
        }
      });
}


// Dense (full causal) attention over the packed QSA cache, AVX2 tier.
// Per-request seq_lens / block_table (the metadata builder's shapes);
// query_start_loc delimits each request's query range in the batch.
void qsa_dense_attention_cpu(const at::Tensor& query,
                             const at::Tensor& key_cache,
                             const at::Tensor& value_cache,
                             const at::Tensor& query_start_loc,
                             const at::Tensor& seq_lens,
                             const at::Tensor& block_table, double scale,
                             at::Tensor& output) {
  static const bool isa_ready =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  TORCH_CHECK(isa_ready,
              "qsa_dense_attention_cpu (AVX2 build) requires AVX2 and FMA");
  TORCH_CHECK(query.dim() == 3 && key_cache.dim() == 4 &&
                  value_cache.sizes() == key_cache.sizes() &&
                  output.sizes() == query.sizes() &&
                  query.scalar_type() == at::kBFloat16 &&
                  key_cache.scalar_type() == at::kBFloat16 &&
                  value_cache.scalar_type() == at::kBFloat16 &&
                  output.scalar_type() == at::kBFloat16 &&
                  query_start_loc.dim() == 1 && seq_lens.dim() == 1 &&
                  block_table.dim() == 2,
              "qsa_dense_attention_cpu: invalid tensor ranks or dtypes");

  const int64_t num_tokens = query.size(0);
  const int64_t num_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_cache_blocks = key_cache.size(0);
  const int64_t num_kv_heads = key_cache.size(1);
  const int64_t block_size = key_cache.size(2);
  const int64_t num_reqs = seq_lens.size(0);
  TORCH_CHECK(head_dim % 32 == 0 && block_size % 32 == 0 &&
                  num_kv_heads > 0 && num_heads % num_kv_heads == 0 &&
                  block_table.size(0) == num_reqs &&
                  query_start_loc.size(0) == num_reqs + 1,
              "qsa_dense_attention_cpu: invalid shapes or alignment");
  const bool qsl_i64 =
      check_idx_tensor(query_start_loc, "qsa_dense_attention_cpu",
                       "query_start_loc");
  const bool seq_i64 = check_idx_tensor(seq_lens, "qsa_dense_attention_cpu",
                                        "seq_lens");
  const bool bt_i64 = check_idx_tensor(block_table, "qsa_dense_attention_cpu",
                                       "block_table");
  TORCH_CHECK(query.stride(2) == 1 && output.stride(2) == 1 &&
                  block_table.stride(0) > 0 && block_table.stride(1) == 1 &&
                  key_cache.stride(3) == 1 && value_cache.stride(3) == 1 &&
                  key_cache.stride(2) == head_dim &&
                  value_cache.stride(2) == head_dim &&
                  query_start_loc.is_contiguous() && seq_lens.is_contiguous(),
              "qsa_dense_attention_cpu: inputs must be contiguous");

  int64_t prev = 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    const int64_t start = read_idx(query_start_loc.const_data_ptr(), qsl_i64, r);
    const int64_t end = read_idx(query_start_loc.const_data_ptr(), qsl_i64, r + 1);
    const int64_t sl = read_idx(seq_lens.const_data_ptr(), seq_i64, r);
    TORCH_CHECK(start == prev && end >= start && end - start <= sl,
                "qsa_dense_attention_cpu: query_start_loc/seq_lens must be "
                "contiguous and cover no more tokens than seq_lens");
    prev = end;
  }
  TORCH_CHECK(prev == num_tokens,
              "qsa_dense_attention_cpu: query_start_loc must end at num_tokens");
  if (num_tokens == 0 || num_reqs == 0) {
    return;
  }

  const int64_t max_pages = block_table.size(1);

  auto call = [&](auto bt_ptr) -> void {
    using bt_t = std::decay_t<decltype(*bt_ptr)>;
    qsa_dense_attention_avx2_impl<bt_t>(
        query.const_data_ptr<at::BFloat16>(), query.stride(0),
        query.stride(1), key_cache.const_data_ptr<at::BFloat16>(),
        key_cache.stride(0), key_cache.stride(1),
        value_cache.const_data_ptr<at::BFloat16>(), value_cache.stride(0),
        value_cache.stride(1), query_start_loc.const_data_ptr(), qsl_i64,
        seq_lens.const_data_ptr(), seq_i64, bt_ptr, block_table.stride(0),
        output.data_ptr<at::BFloat16>(), output.stride(0),
        output.stride(1), num_tokens, num_heads, num_kv_heads, head_dim,
        num_cache_blocks, block_size, max_pages, static_cast<float>(scale));
  };
  if (bt_i64) {
    call(block_table.const_data_ptr<int64_t>());
  } else {
    call(block_table.const_data_ptr<int32_t>());
  }
}

// Lets Python tell this build from the AMX one (which has no such op).
std::string qsa_cpu_kernel_isa() { return "avx2"; }

// Row store into a [blocks, page, 1, width] cache: plain row copies, the same
// logic as the AMX-tier build (no ISA-specific code).
void qsa_store_cache_rows_cpu(at::Tensor& cache, const at::Tensor& slot_mapping,
                              const at::Tensor& rows) {
  TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.size(1) > 0 &&
                  slot_mapping.dim() == 1 &&
                  (rows.dim() == 2 || (rows.dim() == 3 && rows.size(1) == 1)) &&
                  rows.scalar_type() == cache.scalar_type() &&
                  rows.size(0) == slot_mapping.size(0) &&
                  rows.size(rows.dim() - 1) == cache.size(3),
              "qsa_store_cache_rows_cpu: invalid tensor shape or dtype");
  TORCH_CHECK(cache.stride(3) == 1 && rows.stride(rows.dim() - 1) == 1 &&
                  slot_mapping.is_contiguous(),
              "qsa_store_cache_rows_cpu: non-contiguous last dim or slots");
  const bool slot_i64 = check_idx_tensor(
      slot_mapping, "qsa_store_cache_rows_cpu", "slot_mapping");
  const int64_t num_rows = slot_mapping.size(0);
  if (num_rows == 0) {
    return;
  }

  const int64_t num_blocks = cache.size(0);
  const int64_t page_size = cache.size(1);
  const int64_t width = cache.size(3);

  const int64_t elem_size = cache.element_size();
  const size_t row_bytes = static_cast<size_t>(width * elem_size);
  const int64_t cache_block_bytes = cache.stride(0) * elem_size;
  const int64_t cache_tok_bytes = cache.stride(1) * elem_size;
  const int64_t rows_stride_bytes = rows.stride(0) * elem_size;
  auto* cache_ptr = reinterpret_cast<uint8_t*>(cache.data_ptr());
  const auto* rows_ptr =
      reinterpret_cast<const uint8_t*>(rows.const_data_ptr());
  const void* slots_ptr = slot_mapping.const_data_ptr();

  auto copy_range = [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t slot = read_idx(slots_ptr, slot_i64, r);
      if (slot < 0) {
        continue;
      }
      const int64_t blk = slot / page_size;
      if (blk >= num_blocks) {
        continue;
      }
      std::memcpy(cache_ptr + blk * cache_block_bytes +
                      (slot % page_size) * cache_tok_bytes,
                  rows_ptr + r * rows_stride_bytes, row_bytes);
    }
  };
  if (num_rows <= 256) {
    copy_range(0, num_rows);
  } else {
    at::parallel_for(0, num_rows, 64, copy_range);
  }
}

#endif  // x86-64 && AVX2 && !AMX-BF16
