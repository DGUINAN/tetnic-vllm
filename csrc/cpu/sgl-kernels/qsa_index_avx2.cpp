// tetnic 2026-12-23: AVX2 + FMA QSA indexer kernels for Qwen4Exp on x86 CPUs
// without AVX-512 BF16 / AMX (Haswell Xeons, Zen 1-3):
//   qsa_compress_groups_cpu   pool completed groups of raw indexer keys
//   paged_mqa_logits_cpu      score compressed blocks through the page table
//   topk_transform_512_cpu    select the top-k block indices of each row
//
// Same op names, schemas and tensor contract as the AVX-512 kernels in
// qsa.cpp, paged_mqa_logits.cpp and topk.cpp, so the Python callers do not
// change. Numerics:
//   - compression is the same arithmetic (FP32 sum in group order, times
//     1/ratio, round to nearest even BF16): bit for bit the AVX-512 result;
//   - logits are FP32 FMA dot products of the exactly decoded BF16 / FP8
//     (E4M3) values where the AVX-512 kernel runs VDPBF16PS, so they agree to
//     FP32 rounding, not bit for bit. FP8 NaN encodings decode to NaN here;
//   - top-k is scalar code with the same selection and tie rules.
//
// Built into the tiers that do not carry those files (see qsa_avx2.cpp for
// the tiering). The tier's own flags have AVX2 but not FMA, so every function
// that uses intrinsics carries target("avx2,fma"), is not a template, and the
// ops check the CPU at run time.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "common.h"

#if defined(__x86_64__) && defined(__AVX2__) && !defined(__AMX_BF16__)

  #include <immintrin.h>

  #define QSA_AVX2_FN __attribute__((target("avx2,fma")))

namespace {

constexpr int64_t kIndexHeadDim = 128;
constexpr int64_t kIndexHeadDimWithScaleBytes = 132;
constexpr int64_t kColTile = 32;  // columns per task (as the AVX-512 kernel)
constexpr int64_t kC4Topk = 512;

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

inline bool isa_ready() {
  static const bool ok =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
}

// FP8 E4M3 (float8_e4m3fn) -> FP32, exact: 1 sign, 4 exponent (bias 7),
// 3 mantissa bits; subnormals; no infinities; 0x7F / 0xFF are NaN.
const float* e4m3_table() {
  static const std::array<float, 256> table = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int sign = i >> 7;
      const int exp = (i >> 3) & 0xF;
      const int man = i & 0x7;
      float v;
      if (exp == 0xF && man == 0x7) {
        v = std::numeric_limits<float>::quiet_NaN();
      } else if (exp == 0) {
        v = std::ldexp(static_cast<float>(man), -9);  // man/8 * 2^-6
      } else {
        v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
      }
      t[i] = sign ? -v : v;
    }
    return t;
  }();
  return table.data();
}

// 8 FP32 -> 8 BF16, round to nearest even, NaN -> quiet NaN (as c10::BFloat16
// and VCVTNEPS2BF16).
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

QSA_AVX2_FN inline __m256 load_bf16_as_f32(const at::BFloat16* src) {
  const __m256i x = _mm256_cvtepu16_epi32(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
  return _mm256_castsi256_ps(_mm256_slli_epi32(x, 16));
}

// ---------------------------------------------------------------------------
// qsa_compress_groups_cpu
// ---------------------------------------------------------------------------

// dst[d] = bf16( (sum over sources of f32(src[d])) * inv_ratio ), the sources
// added in the order given.
QSA_AVX2_FN void pool_rows_bf16(const at::BFloat16* const* srcs, int64_t n_src,
                                at::BFloat16* __restrict__ dst,
                                int64_t head_dim, float inv_ratio) {
  const __m256 v_inv = _mm256_set1_ps(inv_ratio);
  int64_t d = 0;
  for (; d + 8 <= head_dim; d += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t s = 0; s < n_src; ++s) {
      acc = _mm256_add_ps(acc, load_bf16_as_f32(srcs[s] + d));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d),
                     f32_to_bf16(_mm256_mul_ps(acc, v_inv)));
  }
  for (; d < head_dim; ++d) {
    float acc = 0.0f;
    for (int64_t s = 0; s < n_src; ++s) {
      acc += static_cast<float>(srcs[s][d]);
    }
    dst[d] = static_cast<at::BFloat16>(acc * inv_ratio);
  }
}

// ---------------------------------------------------------------------------
// paged_mqa_logits_cpu
// ---------------------------------------------------------------------------

QSA_AVX2_FN void bf16_row128_to_f32(const at::BFloat16* __restrict__ src,
                                    float* __restrict__ dst) {
  for (int64_t d = 0; d < kIndexHeadDim; d += 8) {
    _mm256_storeu_ps(dst + d, load_bf16_as_f32(src + d));
  }
}

QSA_AVX2_FN void fp8_row128_to_f32(const uint8_t* __restrict__ src,
                                   float* __restrict__ dst,
                                   const float* __restrict__ lut) {
  for (int64_t d = 0; d < kIndexHeadDim; d += 8) {
    const __m256i idx = _mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + d)));
    _mm256_storeu_ps(dst + d, _mm256_i32gather_ps(lut, idx, 4));
  }
}

QSA_AVX2_FN inline float dot128(const float* __restrict__ a,
                                const float* __restrict__ b) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  for (int64_t d = 0; d < kIndexHeadDim; d += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8),
                           _mm256_loadu_ps(b + d + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16),
                           _mm256_loadu_ps(b + d + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24),
                           _mm256_loadu_ps(b + d + 24), acc3);
  }
  const __m256 v =
      _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

struct ScoreArgs {
  const uint8_t* cache;       // [num_pages] blocks
  int64_t page_stride_bytes;  // bytes between blocks
  bool is_bf16;               // K (and Q) dtype: BF16, else FP8 E4M3
  bool has_scale;             // FP32 per-token scales after the K bytes
  int64_t num_heads;
  int64_t num_pages;
  int64_t pages_per_req;
  int64_t block_size;
  float score_scale;
  const float* lut;  // E4M3 table
};

// Columns [col_start, active_end) of one row: sum over heads of
// relu(q_h . k_col) (* weight_h) (* k scale) * score_scale; -inf where the
// page table has no page.
QSA_AVX2_FN void score_col_tile(const ScoreArgs& a,
                                const float* __restrict__ q_row,  // [H][128]
                                const float* __restrict__ w_row,  // [H] or null
                                const void* pt_row, bool pt_i64,
                                float* __restrict__ out_row, int64_t col_start,
                                int64_t active_end) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const int64_t tok_bytes = a.is_bf16 ? kIndexHeadDim * 2 : kIndexHeadDim;
  const int64_t scale_offset_bytes = a.block_size * kIndexHeadDim;
  alignas(32) float kf[kIndexHeadDim];

  auto page_block = [&](int64_t lp) -> const uint8_t* {
    if (lp >= a.pages_per_req) {
      return nullptr;
    }
    const int64_t phys_page = read_idx(pt_row, pt_i64, lp);
    return (phys_page >= 0 && phys_page < a.num_pages)
               ? (a.cache + phys_page * a.page_stride_bytes)
               : nullptr;
  };
  int64_t logical_page = col_start / a.block_size;
  int64_t page_offset = col_start % a.block_size;
  const uint8_t* block = page_block(logical_page);

  for (int64_t col = col_start; col < active_end; ++col) {
    if (block != nullptr) {
      const uint8_t* k = block + page_offset * tok_bytes;
      if (a.is_bf16) {
        bf16_row128_to_f32(reinterpret_cast<const at::BFloat16*>(k), kf);
      } else {
        fp8_row128_to_f32(k, kf, a.lut);
      }
      float s = 0.0f;
      for (int64_t h = 0; h < a.num_heads; ++h) {
        const float dot = std::max(dot128(kf, q_row + h * kIndexHeadDim), 0.0f);
        s += w_row != nullptr ? dot * w_row[h] : dot;
      }
      if (a.has_scale) {
        float k_scale;
        std::memcpy(&k_scale, block + scale_offset_bytes + page_offset * 4,
                    sizeof(float));
        out_row[col] = s * k_scale * a.score_scale;
      } else {
        out_row[col] = s * a.score_scale;
      }
    } else {
      out_row[col] = neg_inf;
    }
    if (++page_offset == a.block_size) {
      page_offset = 0;
      block = page_block(++logical_page);
    }
  }
}

// All query rows to FP32 once: [batch][H][128].
QSA_AVX2_FN void decode_queries(const uint8_t* q_ptr, int64_t q_row_stride_bytes,
                                int64_t q_head_stride_bytes, bool is_bf16,
                                int64_t begin, int64_t end, int64_t num_heads,
                                const float* lut, float* __restrict__ qf) {
  for (int64_t b = begin; b < end; ++b) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const uint8_t* src =
          q_ptr + b * q_row_stride_bytes + h * q_head_stride_bytes;
      float* dst = qf + (b * num_heads + h) * kIndexHeadDim;
      if (is_bf16) {
        bf16_row128_to_f32(reinterpret_cast<const at::BFloat16*>(src), dst);
      } else {
        fp8_row128_to_f32(src, dst, lut);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// topk_transform_512_cpu (scalar; same selection and tie rules as topk.cpp)
// ---------------------------------------------------------------------------

struct TopKElem {
  float score;
  int32_t index;
};

// Among equal scores the heap top is the entry evicted first. Raw-index mode
// keeps the lowest indices; page mode keeps the DeepSeek-V4 behavior.
struct TopKMinHeapCmp {
  bool keep_lower_index;
  bool operator()(const TopKElem& lhs, const TopKElem& rhs) const {
    if (lhs.score == rhs.score) {
      return keep_lower_index ? lhs.index < rhs.index : lhs.index > rhs.index;
    }
    return lhs.score > rhs.score;
  }
};

struct TopKArgs {
  const float* scores;
  int64_t scores_stride;
  const void* seq_lens;
  bool seq_i64;
  const void* page_tables;  // null in raw-index mode
  bool pt_i64;
  int64_t page_table_stride;
  int32_t* out_page_indices;  // null in raw-index mode
  int32_t* out_raw_indices;   // may be null in page mode
  int64_t out_stride;
  int64_t max_seq_len;
  int64_t topk;
  int64_t page_size;
};

void topk_rows(const TopKArgs& a, int64_t begin, int64_t end) {
  const bool write_page = a.out_page_indices != nullptr;
  // Raw-index mode (Qwen4Exp QSA) drops non-finite scores and prefers lower
  // indices on ties; page mode (DeepSeek-V4) selects every position of short
  // rows and breaks ties as before.
  const bool skip_non_finite = !write_page;
  const TopKMinHeapCmp heap_cmp{!write_page};
  int page_bits = 0;
  int64_t page_mask = 0;
  if (write_page) {
    page_bits = a.page_size > 1
                    ? static_cast<int>(
                          std::log2(static_cast<double>(a.page_size)))
                    : 0;
    page_mask = a.page_size - 1;
  }
  const int64_t topk = a.topk;

  std::vector<TopKElem> heap_storage(static_cast<size_t>(topk));
  TopKElem* heap = heap_storage.data();
  TopKElem* heap_end = heap + topk;

  for (int64_t b = begin; b < end; ++b) {
    const float* scores_row = a.scores + b * a.scores_stride;
    int32_t* out_page_row =
        write_page ? (a.out_page_indices + b * a.out_stride) : nullptr;
    int32_t* out_raw_row = a.out_raw_indices == nullptr
                               ? nullptr
                               : a.out_raw_indices + b * a.out_stride;

    int64_t seq_len = read_idx(a.seq_lens, a.seq_i64, b);
    seq_len = std::max<int64_t>(0, std::min<int64_t>(seq_len, a.max_seq_len));

    auto store_slot = [&](int64_t slot, int32_t raw_index) {
      if (raw_index < 0) {
        if (write_page) {
          out_page_row[slot] = -1;
        }
        if (out_raw_row != nullptr) {
          out_raw_row[slot] = -1;
        }
        return;
      }
      if (write_page) {
        const int64_t page_idx = static_cast<int64_t>(raw_index) >> page_bits;
        const int64_t offset_in_page =
            static_cast<int64_t>(raw_index) & page_mask;
        const int64_t physical_page = read_idx(
            a.page_tables, a.pt_i64, b * a.page_table_stride + page_idx);
        out_page_row[slot] =
            static_cast<int32_t>((physical_page << page_bits) | offset_in_page);
      }
      if (out_raw_row != nullptr) {
        out_raw_row[slot] = raw_index;
      }
    };

    if (seq_len <= topk) {
      int64_t cnt = 0;
      for (int64_t i = 0; i < seq_len; ++i) {
        if (!skip_non_finite || std::isfinite(scores_row[i])) {
          store_slot(cnt++, static_cast<int32_t>(i));
        }
      }
      for (int64_t i = cnt; i < topk; ++i) {
        store_slot(i, -1);
      }
      continue;
    }

    int64_t heap_size = 0;
    int64_t i = 0;
    for (; i < seq_len && heap_size < topk; ++i) {
      const float score = scores_row[i];
      if (!skip_non_finite || std::isfinite(score)) {
        heap[heap_size++] = {score, static_cast<int32_t>(i)};
      }
    }
    if (heap_size < topk) {
      for (int64_t j = 0; j < heap_size; ++j) {
        store_slot(j, heap[j].index);
      }
      for (int64_t j = heap_size; j < topk; ++j) {
        store_slot(j, -1);
      }
      continue;
    }

    std::make_heap(heap, heap_end, heap_cmp);
    for (; i < seq_len; ++i) {
      const float score = scores_row[i];
      if (skip_non_finite && !std::isfinite(score)) {
        continue;
      }
      const TopKElem& current_min = heap[0];
      if (score > current_min.score ||
          (score == current_min.score &&
           static_cast<int32_t>(i) < current_min.index)) {
        std::pop_heap(heap, heap_end, heap_cmp);
        heap[topk - 1] = {score, static_cast<int32_t>(i)};
        std::push_heap(heap, heap_end, heap_cmp);
      }
    }

    for (int64_t j = 0; j < topk; ++j) {
      store_slot(j, heap[j].index);
    }
    if (!write_page && out_raw_row != nullptr) {
      std::sort(out_raw_row, out_raw_row + topk);
    }
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_compress_groups_cpu(
    const at::Tensor& raw_keys, const std::optional<at::Tensor>& raw_positions,
    const at::Tensor& compressor_state_cache,
    const at::Tensor& compressor_state_block_table,
    const at::Tensor& token_to_req, const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions, const at::Tensor& compressed_slots,
    int64_t compress_ratio, const std::optional<at::Tensor>& rope_cache) {
  TORCH_CHECK(isa_ready(),
              "qsa_compress_groups_cpu (AVX2 build) requires AVX2 and FMA");
  TORCH_CHECK(compress_ratio > 0 && token_to_req.dim() == 1 &&
                  logical_positions.dim() == 1 && compressed_slots.dim() == 1 &&
                  query_start_loc.dim() == 1 && query_start_loc.size(0) >= 2 &&
                  raw_keys.dim() == 3 && compressor_state_cache.dim() == 4 &&
                  compressor_state_block_table.dim() == 2,
              "qsa_compress_groups_cpu: invalid tensor ranks or ratio");

  const int64_t num_rows = token_to_req.size(0);
  const int64_t num_reqs = query_start_loc.size(0) - 1;
  const int64_t head_dim = raw_keys.size(2);
  const int64_t num_state_blocks = compressor_state_cache.size(0);
  const int64_t ring_capacity = compressor_state_cache.size(1);

  TORCH_CHECK(logical_positions.size(0) == num_rows &&
                  compressed_slots.size(0) == num_rows &&
                  raw_keys.size(0) == num_rows && raw_keys.size(1) == 1 &&
                  raw_keys.scalar_type() == at::kBFloat16 &&
                  ring_capacity >= compress_ratio &&
                  compressor_state_cache.size(2) == 1 &&
                  compressor_state_cache.size(3) == head_dim &&
                  compressor_state_cache.scalar_type() == at::kBFloat16 &&
                  compressor_state_block_table.size(0) >= num_reqs &&
                  compressor_state_block_table.size(1) >= 1,
              "qsa_compress_groups_cpu: tensor shape or dtype mismatch");
  TORCH_CHECK(
      raw_keys.stride(2) == 1 && compressor_state_cache.stride(3) == 1 &&
          token_to_req.is_contiguous() && query_start_loc.is_contiguous() &&
          logical_positions.is_contiguous() && compressed_slots.is_contiguous(),
      "qsa_compress_groups_cpu: inputs must be contiguous");

  const bool req_i64 =
      check_idx_tensor(token_to_req, "qsa_compress_groups_cpu", "token_to_req");
  const bool qsl_i64 = check_idx_tensor(
      query_start_loc, "qsa_compress_groups_cpu", "query_start_loc");
  const bool pos_i64 = check_idx_tensor(
      logical_positions, "qsa_compress_groups_cpu", "logical_positions");
  const bool slot_i64 = check_idx_tensor(
      compressed_slots, "qsa_compress_groups_cpu", "compressed_slots");
  const bool bt_i64 =
      check_idx_tensor(compressor_state_block_table, "qsa_compress_groups_cpu",
                       "compressor_state_block_table");

  const bool use_rope_cache = rope_cache.has_value();
  const int64_t* rp_ptr = nullptr;
  int64_t rp_s0 = 0;
  const int64_t* rc_ptr = nullptr;
  int64_t rc_s0 = 0;
  int64_t rc_s1 = 0;
  if (use_rope_cache) {
    TORCH_CHECK(raw_positions.has_value(),
                "qsa_compress_groups_cpu: raw_positions required with "
                "rope_cache");
    const auto& rp = *raw_positions;
    const auto& rc = *rope_cache;
    TORCH_CHECK(rp.dim() == 3 && rp.size(0) == num_rows && rp.size(2) == 3 &&
                    rp.scalar_type() == at::kLong && rp.stride(2) == 1 &&
                    rc.dim() == 4 && rc.size(0) == num_state_blocks &&
                    rc.size(1) == ring_capacity && rc.size(3) == 3 &&
                    rc.scalar_type() == at::kLong && rc.stride(3) == 1,
                "qsa_compress_groups_cpu: rope_cache/raw_positions mismatch");
    rp_ptr = rp.const_data_ptr<int64_t>();
    rp_s0 = rp.stride(0);
    rc_ptr = rc.const_data_ptr<int64_t>();
    rc_s0 = rc.stride(0);
    rc_s1 = rc.stride(1);
  }

  // A row completes a group when it carries a compressed slot, belongs to a
  // live request and its group does not start before position 0.
  struct ValidRow {
    int64_t row;
    int64_t req;
    int64_t q_start;
    int64_t q_end;
    int64_t end_pos;
    int64_t slot;
  };
  std::vector<ValidRow> valid;
  valid.reserve(static_cast<size_t>(num_rows / compress_ratio + 1));

  const void* req_ptr = token_to_req.const_data_ptr();
  const void* qsl_ptr = query_start_loc.const_data_ptr();
  const void* pos_ptr = logical_positions.const_data_ptr();
  const void* slot_ptr = compressed_slots.const_data_ptr();
  for (int64_t r = 0; r < num_rows; ++r) {
    const int64_t slot = read_idx(slot_ptr, slot_i64, r);
    if (slot < 0) {
      continue;
    }
    const int64_t req = read_idx(req_ptr, req_i64, r);
    if (req < 0 || req >= num_reqs) {
      continue;
    }
    const int64_t q_start = read_idx(qsl_ptr, qsl_i64, req);
    const int64_t q_end = read_idx(qsl_ptr, qsl_i64, req + 1);
    if (r < q_start || r >= q_end) {
      continue;
    }
    const int64_t end_pos = read_idx(pos_ptr, pos_i64, r);
    if (end_pos < compress_ratio - 1) {
      continue;
    }
    valid.push_back({r, req, q_start, q_end, end_pos, slot});
  }

  const int64_t num_valid = static_cast<int64_t>(valid.size());
  const auto i64_opts = raw_keys.options().dtype(at::kLong);
  at::Tensor pooled = at::empty({num_valid, 1, head_dim}, raw_keys.options());
  at::Tensor first_positions = at::empty({num_valid, 3}, i64_opts);
  at::Tensor out_slots = at::empty({num_valid}, i64_opts);
  if (num_valid == 0) {
    return {pooled, first_positions, out_slots};
  }

  const auto* rk_ptr = raw_keys.const_data_ptr<at::BFloat16>();
  const int64_t rk_s0 = raw_keys.stride(0);
  const auto* sc_ptr = compressor_state_cache.const_data_ptr<at::BFloat16>();
  const int64_t sc_s0 = compressor_state_cache.stride(0);
  const int64_t sc_s1 = compressor_state_cache.stride(1);
  const void* bt_ptr = compressor_state_block_table.const_data_ptr();
  const int64_t bt_s0 = compressor_state_block_table.stride(0);

  auto* pooled_ptr = pooled.data_ptr<at::BFloat16>();
  auto* fp_ptr = first_positions.data_ptr<int64_t>();
  auto* out_slots_ptr = out_slots.data_ptr<int64_t>();
  const float inv_ratio = 1.0f / static_cast<float>(compress_ratio);

  auto compress_range = [&](int64_t begin, int64_t end) {
    std::vector<const at::BFloat16*> src_ptrs;
    src_ptrs.reserve(static_cast<size_t>(compress_ratio));
    for (int64_t idx = begin; idx < end; ++idx) {
      const ValidRow& v = valid[idx];
      out_slots_ptr[idx] = v.slot;
      // Position of the request's first row in this batch: rows before it
      // come from the per-request ring of raw keys (the state cache).
      const int64_t chunk_start_pos = v.end_pos - (v.row - v.q_start);
      const int64_t state_blk = read_idx(bt_ptr, bt_i64, v.req * bt_s0);
      const bool valid_state = state_blk >= 0 && state_blk < num_state_blocks;

      src_ptrs.clear();
      for (int64_t g = 0; g < compress_ratio; ++g) {
        const int64_t pos = v.end_pos - (compress_ratio - 1 - g);
        if (pos >= chunk_start_pos) {
          const int64_t raw_row = v.q_start + (pos - chunk_start_pos);
          if (raw_row >= v.q_start && raw_row < v.q_end && raw_row < num_rows) {
            src_ptrs.push_back(rk_ptr + raw_row * rk_s0);
          }
        } else if (valid_state) {
          src_ptrs.push_back(sc_ptr + state_blk * sc_s0 +
                             (pos % ring_capacity) * sc_s1);
        }
      }

      pool_rows_bf16(src_ptrs.data(), static_cast<int64_t>(src_ptrs.size()),
                     pooled_ptr + idx * head_dim, head_dim, inv_ratio);

      int64_t* pos_dst = fp_ptr + idx * 3;
      const int64_t first_pos = v.end_pos - compress_ratio + 1;
      if (!use_rope_cache) {
        pos_dst[0] = first_pos;
        pos_dst[1] = first_pos;
        pos_dst[2] = first_pos;
      } else if (first_pos >= chunk_start_pos) {
        const int64_t raw_first_row = v.q_start + (first_pos - chunk_start_pos);
        if (raw_first_row >= v.q_start && raw_first_row < v.q_end &&
            raw_first_row < num_rows) {
          const int64_t* rp_src = rp_ptr + raw_first_row * rp_s0;
          pos_dst[0] = rp_src[0];
          pos_dst[1] = rp_src[1];
          pos_dst[2] = rp_src[2];
        } else {
          pos_dst[0] = 0;
          pos_dst[1] = 0;
          pos_dst[2] = 0;
        }
      } else if (valid_state) {
        const int64_t* rc_src =
            rc_ptr + state_blk * rc_s0 + (first_pos % ring_capacity) * rc_s1;
        pos_dst[0] = rc_src[0];
        pos_dst[1] = rc_src[1];
        pos_dst[2] = rc_src[2];
      } else {
        pos_dst[0] = 0;
        pos_dst[1] = 0;
        pos_dst[2] = 0;
      }
    }
  };
  if (num_valid <= 64) {
    compress_range(0, num_valid);
  } else {
    at::parallel_for(0, num_valid, 16, compress_range);
  }

  return {pooled, first_positions, out_slots};
}

at::Tensor paged_mqa_logits_cpu(at::Tensor& q, at::Tensor& kvcache,
                                const std::optional<at::Tensor>& weight,
                                at::Tensor& seq_lens, at::Tensor& page_table,
                                int64_t block_size, int64_t max_seq_len,
                                bool has_k_scale, double score_scale,
                                const std::optional<at::Tensor>& token_to_req) {
  TORCH_CHECK(isa_ready(),
              "paged_mqa_logits_cpu (AVX2 build) requires AVX2 and FMA");
  const auto st = q.scalar_type();
  const bool is_bf16 = (st == at::kBFloat16);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kIndexHeadDim &&
                  (st == at::kFloat8_e4m3fn || is_bf16) && q.stride(2) == 1,
              "paged_mqa_logits_cpu: q must be a 3D float8_e4m3fn or bfloat16 "
              "tensor [batch, heads, 128] contiguous in head_dim");
  const bool valid_kv_dtype =
      is_bf16 ? (kvcache.scalar_type() == at::kBFloat16 && !has_k_scale)
              : (kvcache.scalar_type() == at::kByte ||
                 kvcache.scalar_type() == at::kFloat8_e4m3fn);
  const int64_t min_width = has_k_scale
                                ? block_size * kIndexHeadDimWithScaleBytes
                                : block_size * kIndexHeadDim;
  TORCH_CHECK(kvcache.dim() == 2 && valid_kv_dtype && kvcache.stride(1) == 1 &&
                  kvcache.stride(0) >= kvcache.size(1) && block_size > 0 &&
                  kvcache.size(1) >= min_width,
              "paged_mqa_logits_cpu: invalid kvcache layout, dtype, or "
              "block_size");

  const int64_t batch_size = q.size(0);
  const int64_t num_heads = q.size(1);
  const float* weight_ptr = nullptr;
  if (weight.has_value()) {
    const at::Tensor& w = weight.value();
    TORCH_CHECK(w.is_contiguous() && w.dim() == 2 &&
                    w.scalar_type() == at::kFloat && w.size(0) == batch_size &&
                    w.size(1) == num_heads,
                "paged_mqa_logits_cpu: weight must be a contiguous 2D fp32 "
                "tensor [batch, heads]");
    weight_ptr = w.const_data_ptr<float>();
  }
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.dim() == 1 &&
                  seq_lens.size(0) == batch_size && max_seq_len >= 0,
              "paged_mqa_logits_cpu: seq_lens must be a contiguous 1D tensor "
              "[batch] and max_seq_len must be non-negative");
  const bool seq_i64 =
      check_idx_tensor(seq_lens, "paged_mqa_logits_cpu", "seq_lens");
  TORCH_CHECK(page_table.dim() == 2 && page_table.stride(1) == 1,
              "paged_mqa_logits_cpu: page_table must be a 2D tensor [reqs, "
              "pages] contiguous in pages");
  const bool pt_i64 =
      check_idx_tensor(page_table, "paged_mqa_logits_cpu", "page_table");

  const int32_t* row_req_ptr = nullptr;
  if (token_to_req.has_value()) {
    const at::Tensor& t2r = token_to_req.value();
    TORCH_CHECK(t2r.is_contiguous() && t2r.dim() == 1 &&
                    t2r.size(0) == batch_size && t2r.scalar_type() == at::kInt,
                "paged_mqa_logits_cpu: token_to_req must be a contiguous 1D "
                "int32 tensor [batch]");
    row_req_ptr = t2r.const_data_ptr<int32_t>();
  } else {
    TORCH_CHECK(page_table.size(0) == batch_size,
                "paged_mqa_logits_cpu: page_table rows must match batch "
                "when token_to_req is not provided");
  }

  // Positions with token >= seq_len are never written by the kernel and
  // topk_transform_512_cpu never reads them.
  auto logits =
      at::empty({batch_size, max_seq_len}, q.options().dtype(at::kFloat));
  if (batch_size == 0 || max_seq_len == 0) {
    return logits;
  }

  const int64_t q_elem = q.element_size();
  const int64_t kv_elem = kvcache.element_size();
  ScoreArgs args;
  args.cache = reinterpret_cast<const uint8_t*>(kvcache.const_data_ptr());
  args.page_stride_bytes = kvcache.stride(0) * kv_elem;
  args.is_bf16 = is_bf16;
  args.has_scale = has_k_scale;
  args.num_heads = num_heads;
  args.num_pages = kvcache.size(0);
  args.pages_per_req = page_table.size(1);
  args.block_size = block_size;
  args.score_scale = static_cast<float>(score_scale);
  args.lut = e4m3_table();

  const int64_t num_reqs = page_table.size(0);
  const int64_t pt_req_stride = page_table.stride(0);
  const int64_t pt_elem = pt_i64 ? 8 : 4;
  const auto* pt_base =
      reinterpret_cast<const uint8_t*>(page_table.const_data_ptr());
  const void* seq_ptr = seq_lens.const_data_ptr();
  float* out_ptr = logits.data_ptr<float>();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  const auto* q_ptr = reinterpret_cast<const uint8_t*>(q.const_data_ptr());
  const int64_t q_row_stride_bytes = q.stride(0) * q_elem;
  const int64_t q_head_stride_bytes = q.stride(1) * q_elem;
  std::vector<float> qf(
      static_cast<size_t>(batch_size * num_heads * kIndexHeadDim));
  float* qf_ptr = qf.data();
  const float* lut = args.lut;
  at::parallel_for(0, batch_size, 64, [&](int64_t begin, int64_t end) {
    decode_queries(q_ptr, q_row_stride_bytes, q_head_stride_bytes, is_bf16,
                   begin, end, num_heads, lut, qf_ptr);
  });

  const int64_t num_col_tiles = (max_seq_len + kColTile - 1) / kColTile;
  at::parallel_for(
      0, batch_size * num_col_tiles, 1, [&](int64_t begin, int64_t end) {
        for (int64_t idx = begin; idx < end; ++idx) {
          const int64_t b = idx / num_col_tiles;
          const int64_t col_start = (idx % num_col_tiles) * kColTile;
          const int64_t seq_len = read_idx(seq_ptr, seq_i64, b);
          if (col_start >= seq_len) {
            continue;
          }
          const int64_t active_end =
              std::min(std::min(col_start + kColTile, max_seq_len), seq_len);
          const int64_t req =
              row_req_ptr != nullptr ? static_cast<int64_t>(row_req_ptr[b]) : b;
          float* out_row = out_ptr + b * max_seq_len;
          if (req < 0 || req >= num_reqs) {
            std::fill(out_row + col_start, out_row + active_end, neg_inf);
            continue;
          }
          score_col_tile(
              args, qf_ptr + b * num_heads * kIndexHeadDim,
              weight_ptr != nullptr ? (weight_ptr + b * num_heads) : nullptr,
              pt_base + req * pt_req_stride * pt_elem, pt_i64, out_row,
              col_start, active_end);
        }
      });

  return logits;
}

void topk_transform_512_cpu(at::Tensor& scores, at::Tensor& seq_lens,
                            const std::optional<at::Tensor>& page_tables,
                            const std::optional<at::Tensor>& out_page_indices,
                            int64_t page_size,
                            const std::optional<at::Tensor>& out_raw_indices) {
  TORCH_CHECK(scores.scalar_type() == at::kFloat && scores.dim() == 2,
              "scores must be a 2D float32 tensor");
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(scores);
  CHECK_INPUT(seq_lens);

  const int64_t batch_size = scores.size(0);
  const int64_t max_seq_len = scores.size(1);
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) == batch_size,
              "seq_lens must be a 1D tensor matching scores rows");

  const bool write_page = out_page_indices.has_value();
  TopKArgs args{};
  args.scores = scores.const_data_ptr<float>();
  args.scores_stride = scores.stride(0);
  args.seq_lens = seq_lens.const_data_ptr();
  args.seq_i64 =
      check_idx_tensor(seq_lens, "topk_transform_512_cpu", "seq_lens");
  args.max_seq_len = max_seq_len;
  args.page_size = page_size;
  args.topk = kC4Topk;

  if (write_page) {
    TORCH_CHECK(page_size > 0 && (page_size & (page_size - 1)) == 0,
                "page_size must be a positive power of 2");
    TORCH_CHECK(page_tables.has_value(),
                "page_tables is required when out_page_indices is provided");
    const at::Tensor& pt = page_tables.value();
    const at::Tensor& op = out_page_indices.value();
    CHECK_INPUT(pt);
    CHECK_INPUT(op);
    TORCH_CHECK(pt.dim() == 2 && pt.size(0) == batch_size,
                "page_tables must be a 2D tensor matching scores rows");
    TORCH_CHECK(op.scalar_type() == at::kInt && op.dim() == 2 &&
                    op.size(0) == batch_size && op.size(1) >= kC4Topk,
                "out_page_indices must be a 2D int32 tensor with >= 512 cols");
    args.page_tables = pt.const_data_ptr();
    args.pt_i64 = check_idx_tensor(pt, "topk_transform_512_cpu", "page_tables");
    args.page_table_stride = pt.stride(0);
    args.out_page_indices = op.data_ptr<int32_t>();
    args.out_stride = op.stride(0);
  }

  if (out_raw_indices.has_value()) {
    const at::Tensor& raw = out_raw_indices.value();
    CHECK_INPUT(raw);
    TORCH_CHECK(
        raw.scalar_type() == at::kInt && raw.dim() == 2 &&
            raw.size(0) == batch_size,
        "out_raw_indices must be a 2D int32 tensor matching scores rows");
    if (write_page) {
      TORCH_CHECK(raw.sizes() == out_page_indices->sizes(),
                  "out_raw_indices shape must match out_page_indices");
    } else {
      TORCH_CHECK(raw.size(1) > 0, "out_raw_indices must have positive width");
      args.out_stride = raw.stride(0);
      args.topk = raw.size(1);
    }
    args.out_raw_indices = raw.data_ptr<int32_t>();
  } else {
    TORCH_CHECK(
        write_page,
        "At least one of out_page_indices or out_raw_indices must be provided");
  }

  if (batch_size == 0) {
    return;
  }
  at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
    topk_rows(args, begin, end);
  });
}

#endif  // x86-64 && AVX2 && !AMX-BF16
