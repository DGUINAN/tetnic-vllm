// 2026-11-13 Claude (tetnic): CPU GGUF matmul kernels (canonical copy; vllm-gguf-plugin keeps a JIT fallback copy).
// Weights stay packed (Q4_K/Q5_K/Q6_K/Q8_0). Prefill: N-tiles dequantised to fp32 + BLAS. Decode: activations
// quantised to int8 per 256-block, integer dots (scalar / SSSE3+SSE4.1 runtime-dispatched / AVX2 in that tier).
// Dequantisers are reimplemented from llama.cpp ggml/src/ggml-quants.c reference code
// (dequantize_row_q4_K / q5_K / q6_K / q8_0, get_scale_min_k4), MIT License, (c) the ggml authors.
// fp16 -> fp32 is done in software (no F16C on the floor CPU).
#include <torch/all.h>
#include <ATen/Parallel.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <string>
#if defined(__x86_64__)
#include <immintrin.h>
#define GGUF_CPU_X86 1
#endif

#define GGUF_AI inline __attribute__((always_inline))

namespace {

constexpr int QK_K = 256;
enum : int { T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };

GGUF_AI float fp16_to_fp32(uint16_t h) {
#if defined(GGUF_CPU_X86) && defined(__F16C__)
  return _cvtsh_ss(h);
#endif
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
  if (exp == 0) {
    if (man == 0) { bits = sign; }
    else {  // subnormal
      exp = 127 - 15 + 1;
      while (!(man & 0x400)) { man <<= 1; --exp; }
      man &= 0x3ff;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f; std::memcpy(&f, &bits, 4); return f;
}
GGUF_AI float rd16(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return fp16_to_fp32(h); }

GGUF_AI void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
  else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One super-block each -> 256 floats (Q8_0: 32 floats).
GGUF_AI void deq_q4_k(const uint8_t* b, float* y) {
  const float d = rd16(b), mn = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
  int is = 0; uint8_t s, m;
  for (int j = 0; j < QK_K; j += 64) {
    scale_min_k4(is, sc, &s, &m); const float d1 = d * s, m1 = mn * m;
    scale_min_k4(is + 1, sc, &s, &m); const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) y[l] = d1 * (q[l] & 0xF) - m1;
    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * (q[l] >> 4) - m2;
    y += 64; q += 32; is += 2;
  }
}
GGUF_AI void deq_q5_k(const uint8_t* b, float* y) {
  const float d = rd16(b), mn = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* ql = b + 48;
  int is = 0; uint8_t s, m, u1 = 1, u2 = 2;
  for (int j = 0; j < QK_K; j += 64) {
    scale_min_k4(is, sc, &s, &m); const float d1 = d * s, m1 = mn * m;
    scale_min_k4(is + 1, sc, &s, &m); const float d2 = d * s, m2 = mn * m;
    for (int l = 0; l < 32; ++l) y[l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
    for (int l = 0; l < 32; ++l) y[32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
    y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
  }
}
GGUF_AI void deq_q6_k(const uint8_t* b, float* y) {
  const uint8_t* ql = b; const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float d = rd16(b + 208);
  // Same element order as the reference loop, split into 16-wide runs with a constant scale
  // and one output stream per loop so the compiler vectorises it.
  for (int n = 0; n < QK_K; n += 128) {
    for (int h = 0; h < 2; ++h) {
      const int o = h * 16;
      const float s1 = d * sc[h], s2 = d * sc[h + 2], s3 = d * sc[h + 4], s4 = d * sc[h + 6];
      for (int l = o; l < o + 16; ++l) y[l]      = s1 * (float)((int)((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
      for (int l = o; l < o + 16; ++l) y[l + 32] = s2 * (float)((int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
      for (int l = o; l < o + 16; ++l) y[l + 64] = s3 * (float)((int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
      for (int l = o; l < o + 16; ++l) y[l + 96] = s4 * (float)((int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
    }
    y += 128; ql += 64; qh += 32; sc += 8;
  }
}
GGUF_AI void deq_q8_0(const uint8_t* b, float* y) {
  const float d = rd16(b); const int8_t* q = reinterpret_cast<const int8_t*>(b + 2);
  for (int l = 0; l < 32; ++l) y[l] = d * q[l];
}

struct TypeInfo { int vals, bytes; void (*fn)(const uint8_t*, float*); };
TypeInfo info(int t) {
  switch (t) {
    case T_Q4_K: return {256, 144, deq_q4_k};
    case T_Q5_K: return {256, 176, deq_q5_k};
    case T_Q6_K: return {256, 210, deq_q6_k};
    case T_Q8_0: return {32, 34, deq_q8_0};
  }
  TORCH_CHECK(false, "gguf_cpu: unsupported ggml type ", t);
}



// ---- int8 decode path (ggml-style Q8_K activations, reimplemented by intent) ----
// Activations of each 256-block are quantised to int8 with one fp32 scale and per-16 sums.
// Weights of one super-block are unpacked to uint8 values w[256] plus per-16 int16 scales and
// per-16 "correction" weights, so every type shares one integer dot:
//   block = dx * (dw * sum_i s16[i]*dot16(w_i, x_i) - dm * sum_i c16[i]*bsum_x[i])
struct Q8Blk { float d; int8_t q[256]; int16_t bsum[16]; };

GGUF_AI void quantize_q8k(const float* x, int64_t K, Q8Blk* out) {
  for (int64_t b = 0; b < K / 256; ++b) {
    const float* xb = x + b * 256; Q8Blk& o = out[b];
    float amax = 0.f;
    for (int l = 0; l < 256; ++l) amax = std::max(amax, std::fabs(xb[l]));
    if (amax == 0.f) { std::memset(&o, 0, sizeof(o)); continue; }
    const float is = 127.f / amax; o.d = amax / 127.f;
    for (int l = 0; l < 256; ++l) {
      int v = (int)std::nearbyint(xb[l] * is); v = std::min(127, std::max(-127, v)); o.q[l] = (int8_t)v;
    }
    for (int i = 0; i < 16; ++i) { int s = 0; for (int l = 0; l < 16; ++l) s += o.q[i * 16 + l]; o.bsum[i] = (int16_t)s; }
  }
}

struct WBlk { alignas(32) uint8_t w[256]; alignas(16) int16_t s16[16]; alignas(16) int16_t c16[16]; float dw, dm; };

GGUF_AI void unpack_q4_k(const uint8_t* b, WBlk& o) {
  o.dw = rd16(b); o.dm = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
  for (int g = 0; g < 4; ++g) {
    uint8_t s, m;
    scale_min_k4(2 * g, sc, &s, &m); o.s16[4 * g] = o.s16[4 * g + 1] = s; o.c16[4 * g] = o.c16[4 * g + 1] = m;
    scale_min_k4(2 * g + 1, sc, &s, &m); o.s16[4 * g + 2] = o.s16[4 * g + 3] = s; o.c16[4 * g + 2] = o.c16[4 * g + 3] = m;
    for (int l = 0; l < 32; ++l) { o.w[g * 64 + l] = q[g * 32 + l] & 0xF; o.w[g * 64 + 32 + l] = q[g * 32 + l] >> 4; }
  }
}
GGUF_AI void unpack_q5_k(const uint8_t* b, WBlk& o) {
  o.dw = rd16(b); o.dm = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* q = b + 48;
  for (int g = 0; g < 4; ++g) {
    uint8_t s, m;
    scale_min_k4(2 * g, sc, &s, &m); o.s16[4 * g] = o.s16[4 * g + 1] = s; o.c16[4 * g] = o.c16[4 * g + 1] = m;
    scale_min_k4(2 * g + 1, sc, &s, &m); o.s16[4 * g + 2] = o.s16[4 * g + 3] = s; o.c16[4 * g + 2] = o.c16[4 * g + 3] = m;
    for (int l = 0; l < 32; ++l) {
      o.w[g * 64 + l] = (q[g * 32 + l] & 0xF) | (((qh[l] >> (2 * g)) & 1) << 4);
      o.w[g * 64 + 32 + l] = (q[g * 32 + l] >> 4) | (((qh[l] >> (2 * g + 1)) & 1) << 4);
    }
  }
}
GGUF_AI void unpack_q6_k(const uint8_t* b, WBlk& o) {
  const uint8_t* ql = b; const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  o.dw = rd16(b + 208); o.dm = o.dw;  // value = q - 32  ->  correction 32*scale
  for (int i = 0; i < 16; ++i) { o.s16[i] = sc[i]; o.c16[i] = (int16_t)(32 * sc[i]); }
  for (int n = 0; n < 2; ++n) {
    const uint8_t* L = ql + 64 * n; const uint8_t* H = qh + 32 * n; uint8_t* w = o.w + 128 * n;
    for (int l = 0; l < 32; ++l) {
      w[l]      = (L[l] & 0xF)      | (((H[l] >> 0) & 3) << 4);
      w[l + 32] = (L[l + 32] & 0xF) | (((H[l] >> 2) & 3) << 4);
      w[l + 64] = (L[l] >> 4)       | (((H[l] >> 4) & 3) << 4);
      w[l + 96] = (L[l + 32] >> 4)  | (((H[l] >> 6) & 3) << 4);
    }
  }
}

GGUF_AI float block_dot_scalar(const WBlk& w, const Q8Blk& x) {
  int32_t dot = 0, corr = 0;
  for (int i = 0; i < 16; ++i) {
    int32_t s = 0;
    for (int l = 0; l < 16; ++l) s += (int32_t)w.w[16 * i + l] * x.q[16 * i + l];
    dot += s * w.s16[i]; corr += (int32_t)w.c16[i] * x.bsum[i];
  }
  return x.d * (w.dw * (float)dot - w.dm * (float)corr);
}

#ifdef GGUF_CPU_X86
__attribute__((target("ssse3,sse4.1"))) inline int32_t hsum128(__m128i v) {
  v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
  v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
  return _mm_cvtsi128_si32(v);
}
__attribute__((target("ssse3,sse4.1"))) inline int32_t corr_sse(const WBlk& w, const Q8Blk& x) {
  const __m128i c = _mm_add_epi32(
      _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w.c16)),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(x.bsum))),
      _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w.c16 + 8)),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(x.bsum + 8))));
  return hsum128(c);
}
__attribute__((target("ssse3,sse4.1"))) inline float block_dot_sse(const WBlk& w, const Q8Blk& x) {
  __m128i acc = _mm_setzero_si128();
  const __m128i ones = _mm_set1_epi16(1);
  for (int i = 0; i < 16; ++i) {
    const __m128i wv = _mm_load_si128(reinterpret_cast<const __m128i*>(w.w + 16 * i));
    const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x.q + 16 * i));
    const __m128i p = _mm_madd_epi16(_mm_maddubs_epi16(wv, xv), ones);
    acc = _mm_add_epi32(acc, _mm_mullo_epi32(p, _mm_set1_epi32(w.s16[i])));
  }
  return x.d * (w.dw * (float)hsum128(acc) - w.dm * (float)corr_sse(w, x));
}
#ifdef __AVX2__
GGUF_AI float block_dot_avx2(const WBlk& w, const Q8Blk& x) {
  __m256i acc = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  for (int j = 0; j < 8; ++j) {
    const __m256i wv = _mm256_load_si256(reinterpret_cast<const __m256i*>(w.w + 32 * j));
    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + 32 * j));
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones);
    const __m256i sc = _mm256_setr_epi32(w.s16[2 * j], w.s16[2 * j], w.s16[2 * j], w.s16[2 * j],
                                         w.s16[2 * j + 1], w.s16[2 * j + 1], w.s16[2 * j + 1], w.s16[2 * j + 1]);
    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p, sc));
  }
  const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  return x.d * (w.dw * (float)hsum128(a) - w.dm * (float)corr_sse(w, x));
}

// Fused AVX2 dots straight from the packed bytes (no unpack buffer): nibbles are split in
// registers, maddubs gives int16 pair sums, and one madd_epi16 against the broadcast scale both
// widens and scales. Same idea as ggml's AVX2 ggml_vec_dot_q{4,5,6}_K_q8_K (MIT), reimplemented
// against our Q8Blk. Bounds: maddubs |63*127*2| < 2^15, madd keeps int32.
GGUF_AI int32_t hsum256(__m256i v) {
  return hsum128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
GGUF_AI float fdot_q4_k(const uint8_t* b, const Q8Blk& x) {
  const float dw = rd16(b), dm = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  __m256i acc = _mm256_setzero_si256();
  int32_t corr = 0;
  for (int g = 0; g < 4; ++g) {
    uint8_t s1, m1, s2, m2;
    scale_min_k4(2 * g, sc, &s1, &m1); scale_min_k4(2 * g + 1, sc, &s2, &m2);
    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * g));
    const __m256i lo = _mm256_and_si256(qv, m4), hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m4);
    const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + 64 * g));
    const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + 64 * g + 32));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xl), _mm256_set1_epi16(s1)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xh), _mm256_set1_epi16(s2)));
    corr += m1 * (x.bsum[4 * g] + x.bsum[4 * g + 1]) + m2 * (x.bsum[4 * g + 2] + x.bsum[4 * g + 3]);
  }
  return x.d * (dw * (float)hsum256(acc) - dm * (float)corr);
}
GGUF_AI float fdot_q5_k(const uint8_t* b, const Q8Blk& x) {
  const float dw = rd16(b), dm = rd16(b + 2);
  const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* q = b + 48;
  const __m256i m4 = _mm256_set1_epi8(0x0F), b16 = _mm256_set1_epi8(0x10);
  const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
  __m256i acc = _mm256_setzero_si256();
  int32_t corr = 0;
  for (int g = 0; g < 4; ++g) {
    uint8_t s1, m1, s2, m2;
    scale_min_k4(2 * g, sc, &s1, &m1); scale_min_k4(2 * g + 1, sc, &s2, &m2);
    const __m256i ml = _mm256_set1_epi8((char)(1 << (2 * g))), mh = _mm256_set1_epi8((char)(1 << (2 * g + 1)));
    const __m256i hl = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hv, ml), ml), b16);
    const __m256i hh = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hv, mh), mh), b16);
    const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32 * g));
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(qv, m4), hl);
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), m4), hh);
    const __m256i xl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + 64 * g));
    const __m256i xh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + 64 * g + 32));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xl), _mm256_set1_epi16(s1)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xh), _mm256_set1_epi16(s2)));
    corr += m1 * (x.bsum[4 * g] + x.bsum[4 * g + 1]) + m2 * (x.bsum[4 * g + 2] + x.bsum[4 * g + 3]);
  }
  return x.d * (dw * (float)hsum256(acc) - dm * (float)corr);
}
GGUF_AI float fdot_q6_k(const uint8_t* b, const Q8Blk& x) {
  const uint8_t* ql = b; const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float dw = rd16(b + 208);
  const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(3);
  __m256i acc = _mm256_setzero_si256();
  for (int n = 0; n < 2; ++n) {
    const uint8_t* L = ql + 64 * n; const int8_t* xq = x.q + 128 * n; const int8_t* s = sc + 8 * n;
    const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L));
    const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L + 32));
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32 * n));
    __m256i w[4];
    w[0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m3), 4));
    w[1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m3), 4));
    w[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m3), 4));
    w[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                           _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m3), 4));
    for (int k = 0; k < 4; ++k) {
      const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32 * k));
      const __m256i sv = _mm256_set_m128i(_mm_set1_epi16(s[2 * k + 1]), _mm_set1_epi16(s[2 * k]));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w[k], xv), sv));
    }
  }
  int32_t corr = 0;
  for (int i = 0; i < 16; ++i) corr += (int32_t)sc[i] * x.bsum[i];
  return x.d * dw * (float)(hsum256(acc) - 32 * corr);
}
#endif
#endif

// ---- per-ISA hot loops ----
// Each loop body is a template over the weight type with every helper force-inlined, so it is
// compiled once per ISA variant below (the base tier has no -march: without this the loops ran
// as plain x86-64 SSE2 at -O2, 2.7x slower than the same code built -O3 -march=native).
template <int T> struct Ty;
template <> struct Ty<T_Q4_K> {
  static constexpr int vals = 256, bytes = 144;
  GGUF_AI static void deq(const uint8_t* b, float* y) { deq_q4_k(b, y); }
  GGUF_AI static void unpack(const uint8_t* b, WBlk& o) { unpack_q4_k(b, o); }
#if defined(GGUF_CPU_X86) && defined(__AVX2__)
  GGUF_AI static float fdot(const uint8_t* b, const Q8Blk& x) { return fdot_q4_k(b, x); }
#endif
};
template <> struct Ty<T_Q5_K> {
  static constexpr int vals = 256, bytes = 176;
  GGUF_AI static void deq(const uint8_t* b, float* y) { deq_q5_k(b, y); }
  GGUF_AI static void unpack(const uint8_t* b, WBlk& o) { unpack_q5_k(b, o); }
#if defined(GGUF_CPU_X86) && defined(__AVX2__)
  GGUF_AI static float fdot(const uint8_t* b, const Q8Blk& x) { return fdot_q5_k(b, x); }
#endif
};
template <> struct Ty<T_Q6_K> {
  static constexpr int vals = 256, bytes = 210;
  GGUF_AI static void deq(const uint8_t* b, float* y) { deq_q6_k(b, y); }
  GGUF_AI static void unpack(const uint8_t* b, WBlk& o) { unpack_q6_k(b, o); }
#if defined(GGUF_CPU_X86) && defined(__AVX2__)
  GGUF_AI static float fdot(const uint8_t* b, const Q8Blk& x) { return fdot_q6_k(b, x); }
#endif
};
template <> struct Ty<T_Q8_0> {
  static constexpr int vals = 32, bytes = 34;
  GGUF_AI static void deq(const uint8_t* b, float* y) { deq_q8_0(b, y); }
};

// ISA 0 = portable, 1 = SSSE3/SSE4.1 dots in an AVX-encoded build, 2 = AVX2.
template <int ISA> GGUF_AI float dot(const WBlk& w, const Q8Blk& x) {
#if defined(GGUF_CPU_X86) && defined(__AVX2__)
  if constexpr (ISA == 2) return block_dot_avx2(w, x);
#endif
#ifdef GGUF_CPU_X86
  if constexpr (ISA >= 1) return block_dot_sse(w, x);
#endif
  return block_dot_scalar(w, x);
}

struct Job { const uint8_t* p; const float* x; const Q8Blk* xq; float* y; int64_t M, N, K; };

// int8 decode: per output row, unpack each block once and dot it against every token's int8 block.
template <int T, int ISA> GGUF_AI void rows_int8(const Job& j, int64_t r0, int64_t r1) {
  using W = Ty<T>;
  const int64_t nb = j.K / 256, rb = nb * W::bytes;
  WBlk wb;
  for (int64_t r = r0; r < r1; ++r) {
    float acc[16] = {};
    const uint8_t* src = j.p + r * rb;
    if constexpr (ISA == 2) {
      for (int64_t blk = 0; blk < nb; ++blk)
        for (int64_t m = 0; m < j.M; ++m) acc[m] += W::fdot(src + blk * W::bytes, j.xq[m * nb + blk]);
    } else {
      for (int64_t blk = 0; blk < nb; ++blk) {
        W::unpack(src + blk * W::bytes, wb);
        for (int64_t m = 0; m < j.M; ++m) acc[m] += dot<ISA>(wb, j.xq[m * nb + blk]);
      }
    }
    for (int64_t m = 0; m < j.M; ++m) j.y[m * j.N + r] = acc[m];
  }
}

// fp32 decode: dequantise one block into L1 and dot it against every token (exact; also Q8_0).
template <int T> GGUF_AI void rows_f32(const Job& j, int64_t r0, int64_t r1) {
  using W = Ty<T>;
  const int64_t bpr = j.K / W::vals, rb = bpr * W::bytes;
  alignas(64) float buf[256];
  for (int64_t r = r0; r < r1; ++r) {
    float acc[16][8] = {};
    const uint8_t* src = j.p + r * rb;
    for (int64_t blk = 0; blk < bpr; ++blk) {
      W::deq(src + blk * W::bytes, buf);
      const int64_t k0 = blk * W::vals;
      for (int64_t m = 0; m < j.M; ++m) {
        const float* xr = j.x + m * j.K + k0;
        for (int l = 0; l < W::vals; l += 8)
          for (int v = 0; v < 8; ++v) acc[m][v] += buf[l + v] * xr[l + v];
      }
    }
    for (int64_t m = 0; m < j.M; ++m) {
      float s = 0; for (int v = 0; v < 8; ++v) s += acc[m][v];
      j.y[m * j.N + r] = s;
    }
  }
}

// Rows [r0, r1) of W dequantised to out (row stride K).
template <int T> GGUF_AI void rows_deq(const uint8_t* p, int64_t K, int64_t r0, int64_t r1, float* out) {
  using W = Ty<T>;
  const int64_t bpr = K / W::vals, rb = bpr * W::bytes;
  for (int64_t r = r0; r < r1; ++r)
    for (int64_t b = 0; b < bpr; ++b) W::deq(p + r * rb + b * W::bytes, out + (r - r0) * K + b * W::vals);
}

struct IsaFns {
  void (*int8)(int, const Job&, int64_t, int64_t);
  void (*f32)(int, const Job&, int64_t, int64_t);
  void (*deq)(int, const uint8_t*, int64_t, int64_t, int64_t, float*);
  void (*quant)(const float*, int64_t, Q8Blk*);
  const char* name;
};

#define GGUF_ISA_FUNCS(SFX, ATTR, ISA)                                                           \
  ATTR void int8_##SFX(int t, const Job& j, int64_t a, int64_t b) {                              \
    switch (t) {                                                                                 \
      case T_Q4_K: rows_int8<T_Q4_K, ISA>(j, a, b); break;                                       \
      case T_Q5_K: rows_int8<T_Q5_K, ISA>(j, a, b); break;                                       \
      case T_Q6_K: rows_int8<T_Q6_K, ISA>(j, a, b); break;                                       \
    }                                                                                            \
  }                                                                                              \
  ATTR void f32_##SFX(int t, const Job& j, int64_t a, int64_t b) {                               \
    switch (t) {                                                                                 \
      case T_Q4_K: rows_f32<T_Q4_K>(j, a, b); break;                                             \
      case T_Q5_K: rows_f32<T_Q5_K>(j, a, b); break;                                             \
      case T_Q6_K: rows_f32<T_Q6_K>(j, a, b); break;                                             \
      case T_Q8_0: rows_f32<T_Q8_0>(j, a, b); break;                                             \
    }                                                                                            \
  }                                                                                              \
  ATTR void deq_##SFX(int t, const uint8_t* p, int64_t K, int64_t a, int64_t b, float* o) {      \
    switch (t) {                                                                                 \
      case T_Q4_K: rows_deq<T_Q4_K>(p, K, a, b, o); break;                                       \
      case T_Q5_K: rows_deq<T_Q5_K>(p, K, a, b, o); break;                                       \
      case T_Q6_K: rows_deq<T_Q6_K>(p, K, a, b, o); break;                                       \
      case T_Q8_0: rows_deq<T_Q8_0>(p, K, a, b, o); break;                                       \
    }                                                                                            \
  }                                                                                              \
  ATTR void quant_##SFX(const float* x, int64_t K, Q8Blk* o) { quantize_q8k(x, K, o); }

#if defined(GGUF_CPU_X86) && defined(__AVX2__)
GGUF_ISA_FUNCS(avx2, , 2)
#else
GGUF_ISA_FUNCS(base, , 0)
#ifdef GGUF_CPU_X86
GGUF_ISA_FUNCS(avx, __attribute__((target("avx,ssse3,sse4.1"))), 1)
#endif
#endif

const IsaFns& isa() {
  static const IsaFns k = [] {
#if defined(GGUF_CPU_X86) && defined(__AVX2__)
    return IsaFns{int8_avx2, f32_avx2, deq_avx2, quant_avx2, "avx2"};
#else
#ifdef GGUF_CPU_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx")) return IsaFns{int8_avx, f32_avx, deq_avx, quant_avx, "avx"};
#endif
    return IsaFns{int8_base, f32_base, deq_base, quant_base, "base"};
#endif
  }();
  return k;
}

bool has_int8(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; }

// Rows per parallel task: at least 16, and enough that a task covers ~64K weights, so tiny
// matrices (GDN alpha/beta, 16 x 2048) run inline instead of paying an OpenMP fork per call.
int64_t row_grain(int64_t K) { return std::max<int64_t>(16, 65536 / std::max<int64_t>(K, 1)); }
}  // namespace

torch::Tensor gguf_cpu_dequant(torch::Tensor qw, int64_t type, int64_t N, int64_t K) {
  TORCH_CHECK(qw.dtype() == torch::kUInt8 && qw.is_contiguous());
  const TypeInfo ti = info((int)type);
  TORCH_CHECK(K % ti.vals == 0);
  auto out = torch::empty({N, K}, torch::kFloat32);
  const uint8_t* p = qw.data_ptr<uint8_t>(); float* o = out.data_ptr<float>();
  const auto deq = isa().deq;
  at::parallel_for(0, N, 16, [&](int64_t a, int64_t b) { deq((int)type, p, K, a, b, o + a * K); });
  return out;
}

// y = x @ W^T. mode 0: dequant whole W then one threaded sgemm.
// mode 1: N-tiles of `tile` rows, each thread dequantises its tile (cache-resident) and runs a
//         single-threaded sgemm on it (nested BLAS inside parallel_for stays single-threaded).
// mode 2: fp32 fused decode; mode 3: int8 decode (Q8_0 -> mode 2).
static torch::Tensor linear_f32(torch::Tensor x, torch::Tensor qw, int64_t type, int64_t N, int64_t K,
                                int64_t mode, int64_t tile) {
  TORCH_CHECK(x.dtype() == torch::kFloat32 && x.dim() == 2 && x.size(1) == K);
  x = x.contiguous();
  if (mode == 0) return torch::mm(x, gguf_cpu_dequant(qw, type, N, K).t());
  const TypeInfo ti = info((int)type);
  TORCH_CHECK(K % ti.vals == 0);
  const int64_t M = x.size(0);
  const IsaFns& f = isa();
  const uint8_t* p = qw.data_ptr<uint8_t>();
  auto y = torch::empty({M, N}, torch::kFloat32);
  float* yp = y.data_ptr<float>();
  if (mode == 3 && !has_int8((int)type)) mode = 2;
  if (mode == 3) {
    TORCH_CHECK(M <= 16, "mode 3 is for small M");
    const int64_t nb = K / 256;
    std::vector<Q8Blk> xq(M * nb);
    for (int64_t m = 0; m < M; ++m) f.quant(x.data_ptr<float>() + m * K, K, xq.data() + m * nb);
    const Job j{p, nullptr, xq.data(), yp, M, N, K};
    at::parallel_for(0, N, row_grain(K), [&](int64_t a, int64_t b) { f.int8((int)type, j, a, b); });
    return y;
  }
  if (mode == 2) {
    TORCH_CHECK(M <= 16, "mode 2 is for small M");
    const Job j{p, x.data_ptr<float>(), nullptr, yp, M, N, K};
    at::parallel_for(0, N, row_grain(K), [&](int64_t a, int64_t b) { f.f32((int)type, j, a, b); });
    return y;
  }
  const int64_t ntiles = (N + tile - 1) / tile;
  at::parallel_for(0, ntiles, 1, [&](int64_t a, int64_t b) {
    // Worker threads do not inherit the caller's InferenceMode.
    c10::InferenceMode guard;
    auto wbuf = torch::empty({tile, K}, torch::kFloat32);
    for (int64_t t = a; t < b; ++t) {
      const int64_t r0 = t * tile, r1 = std::min(N, r0 + tile), nt = r1 - r0;
      f.deq((int)type, p, K, r0, r1, wbuf.data_ptr<float>());
      auto part = torch::mm(x, wbuf.narrow(0, 0, nt).t()).contiguous();
      const float* pp = part.data_ptr<float>();
      for (int64_t m = 0; m < M; ++m)
        std::memcpy(yp + m * N + r0, pp + m * nt, nt * sizeof(float));
    }
  });
  return y;
}

// One call per (merged) linear: y[M, sum(ns)] = x @ [W_0; W_1; ...]^T, shards packed separately.
// Decode (M <= decode_m) quantises x once and runs one parallel pass over every shard's rows;
// prefill runs the tiled path per shard into its column slice. x fp32 or bf16; y has x's dtype.
static torch::Tensor linear_multi_impl(const torch::Tensor& x, const std::vector<torch::Tensor>& qws,
                                       const std::vector<int64_t>& types, const std::vector<int64_t>& ns,
                                       int64_t K, int64_t decode_m, int64_t decode_mode, int64_t tile) {
  const size_t S = qws.size();
  TORCH_CHECK(S > 0 && types.size() == S && ns.size() == S, "gguf_cpu_linear_multi: shard lists differ");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == K);
  const auto dt = x.scalar_type();
  const auto xf = (dt == torch::kFloat32 ? x : x.to(torch::kFloat32)).contiguous();
  const int64_t M = xf.size(0);
  std::vector<int64_t> off(S + 1, 0);
  for (size_t i = 0; i < S; ++i) {
    TORCH_CHECK(qws[i].dtype() == torch::kUInt8 && qws[i].is_contiguous());
    TORCH_CHECK(K % info((int)types[i]).vals == 0);
    off[i + 1] = off[i] + ns[i];
  }
  const int64_t Nt = off[S];
  auto y = torch::empty({M, Nt}, torch::kFloat32);
  float* yp = y.data_ptr<float>();
  const IsaFns& f = isa();
  if (M <= std::min<int64_t>(decode_m, 16)) {
    bool int8 = decode_mode == 3;
    for (size_t i = 0; i < S; ++i) int8 = int8 && has_int8((int)types[i]);
    std::vector<Q8Blk> xq;
    if (int8) {
      const int64_t nb = K / 256;
      xq.resize(M * nb);
      for (int64_t m = 0; m < M; ++m) f.quant(xf.data_ptr<float>() + m * K, K, xq.data() + m * nb);
    }
    at::parallel_for(0, Nt, row_grain(K), [&](int64_t a, int64_t b) {
      for (size_t i = 0; i < S; ++i) {
        const int64_t lo = std::max(a, off[i]), hi = std::min(b, off[i + 1]);
        if (lo >= hi) continue;
        // Job.N is the output row stride; rows are local to the shard.
        const Job j{qws[i].data_ptr<uint8_t>(), xf.data_ptr<float>(), int8 ? xq.data() : nullptr,
                    yp + off[i], M, Nt, K};
        if (int8) f.int8((int)types[i], j, lo - off[i], hi - off[i]);
        else f.f32((int)types[i], j, lo - off[i], hi - off[i]);
      }
    });
  } else {
    // Prefill: one task list over (shard, N-tile, M-chunk). Rows are split into M-chunks only when
    // there are too few N-tiles to keep every thread busy (a 2048-row weight in 128-row tiles is 16
    // tasks for 24 threads); a chunk re-dequantises its tile, ~1% of the tile's sgemm.
    TORCH_CHECK(tile > 0);
    std::vector<int64_t> toff(S + 1, 0);
    for (size_t i = 0; i < S; ++i) toff[i + 1] = toff[i] + (ns[i] + tile - 1) / tile;
    const int64_t ntiles = toff[S];
    const int64_t nthr = std::max(1, at::get_num_threads());
    int64_t mch = std::max<int64_t>(1, (2 * nthr + ntiles - 1) / ntiles);
    mch = std::min<int64_t>(mch, std::max<int64_t>(1, M / 64));
    const int64_t mrows = (M + mch - 1) / mch;
    const float* xp = xf.data_ptr<float>();
    at::parallel_for(0, ntiles * mch, 1, [&](int64_t a, int64_t b) {
      c10::InferenceMode guard;  // worker threads do not inherit it
      auto wbuf = torch::empty({tile, K}, torch::kFloat32);
      int64_t have = -1;
      for (int64_t t = a; t < b; ++t) {
        const int64_t gt = t / mch, mc = t % mch;
        size_t i = 0; while (toff[i + 1] <= gt) ++i;
        const int64_t r0 = (gt - toff[i]) * tile, nt = std::min(ns[i], r0 + tile) - r0;
        if (gt != have) {
          f.deq((int)types[i], qws[i].data_ptr<uint8_t>(), K, r0, r0 + nt, wbuf.data_ptr<float>());
          have = gt;
        }
        const int64_t m0 = mc * mrows, m1 = std::min(M, m0 + mrows);
        if (m0 >= m1) continue;
        auto xs = torch::from_blob(const_cast<float*>(xp + m0 * K), {m1 - m0, K}, torch::kFloat32);
        auto part = torch::mm(xs, wbuf.narrow(0, 0, nt).t()).contiguous();
        const float* pp = part.data_ptr<float>();
        for (int64_t m = m0; m < m1; ++m)
          std::memcpy(yp + m * Nt + off[i] + r0, pp + (m - m0) * nt, nt * sizeof(float));
      }
    });
  }
  return dt == torch::kFloat32 ? y : y.to(dt);
}

torch::Tensor gguf_cpu_linear_multi(torch::Tensor x, at::TensorList qws, c10::IntArrayRef types,
                                    c10::IntArrayRef ns, int64_t K, int64_t decode_m, int64_t decode_mode,
                                    int64_t tile) {
  return linear_multi_impl(x, qws.vec(), types.vec(), ns.vec(), K, decode_m, decode_mode, tile);
}

// Which ISA variant the kernels run (for logs and tests).
std::string gguf_cpu_isa() { return isa().name; }

// y[M, N] = x[M, K] @ W^T for a packed GGUF weight W (N, K). x may be fp32 or bf16; y has x's dtype.
// mode: 0 dequant all + mm, 1 tiled prefill, 2 fp32 fused decode, 3 int8 decode (falls back to 2 for Q8_0).
torch::Tensor gguf_cpu_linear(torch::Tensor x, torch::Tensor qw, int64_t type, int64_t N, int64_t K,
                              int64_t mode, int64_t tile) {
  const auto dt = x.scalar_type();
  auto xf = dt == torch::kFloat32 ? x : x.to(torch::kFloat32);
  auto y = linear_f32(xf.contiguous(), qw, type, N, K, mode, tile);
  return dt == torch::kFloat32 ? y : y.to(dt);
}

#ifdef GGUF_CPU_PYBIND
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant", &gguf_cpu_dequant);
  m.def("linear", &gguf_cpu_linear);
  m.def("isa", &gguf_cpu_isa);
  m.def("linear_multi", &linear_multi_impl);
}
#endif
