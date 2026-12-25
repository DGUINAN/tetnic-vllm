// SM70 decode / spec-verify attention over an fp16 or INT8 per-token-head
// paged KV cache, with an optional sliding window and optional non-causal
// masking (tetnic, 2026-10-31).
//
// Why: the DFlash2 draft model (head size 128, GQA group 4, sliding window
// 2048, non-causal block queries, KV in the target's cache dtype) runs its
// attention on vLLM's Triton unified_attention. Non-causal forces Triton's
// single-pass 2D grid: 12 CTAs per layer at TP=2, ~0.7 ms per call, ~3.7 ms
// per decode step for a 2048-key window. This kernel splits the visible key
// range into partitions and does QK and PV on tensor cores (WMMA m16n16k16,
// fp32 accumulate), the same structure as ../sm70_int8_decode/int8_decode.cu.
//
// Cache: vLLM's [blocks, block_size, Hkv, D] fp16 K and V views (TRITON_ATTN
// layout), identical strides; or INT8 per-token-head views whose rows are D
// int8 codes followed by an fp32 scale, dequantized as half(code * scale)
// like ../sm70_int8_decode (INT8 is built for D = 128 only; the D = 256 INT8
// backbone has its own kernel).
//
// One CTA = (key partition, G query heads of one kv head, sequence); rows = up to
// QMAX query tokens x G heads. A GQA group of 16 runs as two CTAs of 8 heads. The visible key range of a sequence is [lo, seq_len) with
// lo = seq_len - q_len - (W - 1) under a window W (else 0); partitions are
// sized on device (CUDA-graph safe), a second kernel merges them.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

using namespace nvcuda;

constexpr int QMAX = 8;
constexpr int TN = 64;  // keys per tile

template <int D, int G>
struct Cfg {
  static constexpr int M = QMAX * G;  // query rows
  static constexpr int MT = M / 16;   // WMMA row tiles
  static constexpr int NT = 256;
  static constexpr int NW = NT / 32;
  static constexpr int LDQ = D + 8;   // halfs
  static constexpr int LDKV = D + 8;  // halfs
  static constexpr int LDS = TN + 4;  // floats
  static constexpr int LDP = TN + 8;  // halfs
  static constexpr int O_NT = D / 16 / NW;  // 16-col output tiles per warp
  static constexpr int O_COLS_PER_WARP = O_NT * 16;
  static constexpr int ROWS_PER_WARP = TN / NW;
  static constexpr int VEC = D / 32;  // halfs per lane per row
  static constexpr size_t kSmemBytes = sizeof(half) * M * LDQ + sizeof(half) * TN * LDKV +
                                       sizeof(float) * M * LDS + sizeof(half) * M * LDP +
                                       sizeof(float) * 3 * M;
  static_assert(M % 16 == 0 && D % (16 * NW) == 0 && TN % NW == 0, "shape");
  static_assert(VEC == 4 || VEC == 8, "D must be 128 or 256");
};

// Volta m16n16k16 f32 accumulator: element i of lane -> (row, col).
__device__ __forceinline__ int acc_row(int lane, int i) {
  return (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4 + ((i >> 1) & 1) * 2;
}
__device__ __forceinline__ int acc_col(int lane, int i) {
  return ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8 + (i & 1) + ((i >> 2) & 1) * 4;
}

// Visible keys of a sequence: [lo, seq_len).
__device__ __forceinline__ int visible_lo(int seq_len, int q_len, int window) {
  return window > 0 ? max(0, seq_len - q_len - (window - 1)) : 0;
}

__device__ __forceinline__ void partition(int len, int max_parts, int min_part,
                                          int& num_parts, int& part_size) {
  int np = (len + min_part - 1) / min_part;
  np = np < 1 ? 1 : (np > max_parts ? max_parts : np);
  int ps = (len + np - 1) / np;
  ps = (ps + TN - 1) / TN * TN;
  part_size = ps;
  num_parts = (len + ps - 1) / ps;
}

template <int D, int G, bool I8>
struct RawTile {
  using C = Cfg<D, G>;
  // VEC elements of each row per lane: fp16 as uint2 (D=128) / uint4 (D=256);
  // INT8 as one int32 of codes plus the row scale (D=128).
  using V = typename std::conditional<
      I8, int32_t, typename std::conditional<C::VEC == 4, uint2, uint4>::type>::type;
  static_assert(!I8 || D == 128, "INT8 is built for D = 128");
  V k[C::ROWS_PER_WARP];
  V v[C::ROWS_PER_WARP];
  float ks[I8 ? C::ROWS_PER_WARP : 1];
  float vs[I8 ? C::ROWS_PER_WARP : 1];
};

template <int D, int G, bool I8>
__device__ __forceinline__ void load_raw(RawTile<D, G, I8>& rt,
                                         const unsigned char* __restrict__ kc,
                                         const unsigned char* __restrict__ vc,
                                         const int* __restrict__ bt, int k0, int nvalid,
                                         int block_size, int64_t stride_blk,
                                         int64_t stride_slot, int64_t head_off, int warp,
                                         int lane) {
  using C = Cfg<D, G>;
  using V = typename RawTile<D, G, I8>::V;
  constexpr int ELEM = I8 ? 1 : 2;  // bytes per cache element
#pragma unroll
  for (int i = 0; i < C::ROWS_PER_WARP; ++i) {
    const int j = warp * C::ROWS_PER_WARP + i;
    if (j < nvalid) {
      const int key = k0 + j;
      const int64_t row =
          (static_cast<int64_t>(__ldg(bt + key / block_size)) * stride_blk +
           static_cast<int64_t>(key % block_size) * stride_slot + head_off) * ELEM;
      rt.k[i] = __ldg(reinterpret_cast<const V*>(kc + row) + lane);
      rt.v[i] = __ldg(reinterpret_cast<const V*>(vc + row) + lane);
      if constexpr (I8) {
        rt.ks[i] = __ldg(reinterpret_cast<const float*>(kc + row + D));
        rt.vs[i] = __ldg(reinterpret_cast<const float*>(vc + row + D));
      }
    } else {
      // Zero rows: masked out of S; 0 * P keeps PV finite.
      rt.k[i] = V{};
      rt.v[i] = V{};
      if constexpr (I8) rt.ks[i] = rt.vs[i] = 0.f;
    }
  }
}

template <int D, int G, bool I8>
__device__ __forceinline__ void store_rows(
    half* sKV, const typename RawTile<D, G, I8>::V (&w)[Cfg<D, G>::ROWS_PER_WARP],
    const float* s, int warp, int lane) {
  using C = Cfg<D, G>;
  using V = typename RawTile<D, G, I8>::V;
#pragma unroll
  for (int i = 0; i < C::ROWS_PER_WARP; ++i) {
    const int j = warp * C::ROWS_PER_WARP + i;
    if constexpr (I8) {
      // half(code * scale), the INT8 bridge's arithmetic.
      const int32_t word = w[i];
      const float sc = s[i];
      half2* dst = reinterpret_cast<half2*>(sKV + j * C::LDKV + lane * 4);
      dst[0] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(word)) * sc,
                                 static_cast<float>(static_cast<int8_t>(word >> 8)) * sc);
      dst[1] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(word >> 16)) * sc,
                                 static_cast<float>(static_cast<int8_t>(word >> 24)) * sc);
    } else {
      *reinterpret_cast<V*>(sKV + j * C::LDKV + lane * C::VEC) = w[i];
    }
  }
}

template <int D, int G, bool I8>
__global__ void __launch_bounds__(Cfg<D, G>::NT) fp16_verify_kernel(
    const half* __restrict__ q, int64_t q_stride_tok, int64_t q_stride_head,
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    int64_t stride_blk,
    int64_t stride_slot, int64_t stride_head, const int* __restrict__ block_table,
    int64_t bt_stride, const int* __restrict__ seq_lens, const int* __restrict__ qsl,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int num_heads_q, int group, int block_size, float scale_log2, int max_parts,
    int min_part, int window, int causal) {
  using C = Cfg<D, G>;
  constexpr int M = C::M, NT = C::NT, NW = C::NW, LDQ = C::LDQ, LDKV = C::LDKV,
                LDS = C::LDS, LDP = C::LDP, O_NT = C::O_NT, MT = C::MT;
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int q0 = qsl[b];
  const int q_len = qsl[b + 1] - q0;
  const int seq_len = seq_lens[b];
  if (q_len <= 0 || q_len > QMAX || seq_len <= 0) return;
  const int lo = visible_lo(seq_len, q_len, window);
  int num_parts, part_size;
  partition(seq_len - lo, max_parts, min_part, num_parts, part_size);
  if (p >= num_parts) return;
  const int kbeg = lo + p * part_size;
  const int kend = min(seq_len, kbeg + part_size);

  extern __shared__ __align__(16) unsigned char smem[];
  half* sQ = reinterpret_cast<half*>(smem);
  half* sKV = sQ + M * LDQ;
  float* sS = reinterpret_cast<float*>(sKV + TN * LDKV);
  half* sP = reinterpret_cast<half*>(sS + M * LDS);
  float* sMax = reinterpret_cast<float*>(sP + M * LDP);
  float* sSum = sMax + M;
  float* sAlpha = sSum + M;

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;

  // Q rows: r = t * G + g  ->  token q0 + t, head h * G + g.
  for (int idx = tid; idx < M * (D / 8); idx += NT) {
    const int r = idx / (D / 8);
    const int c = idx % (D / 8);
    const int t = r / G;
    const int g = r % G;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (t < q_len) {
      v = *reinterpret_cast<const uint4*>(q + (q0 + t) * q_stride_tok +
                                          (h * G + g) * q_stride_head + c * 8);
    }
    *reinterpret_cast<uint4*>(sQ + r * LDQ + c * 8) = v;
  }
  if (tid < M) {
    sMax[tid] = -INFINITY;
    sSum[tid] = 0.f;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[MT][O_NT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < O_NT; ++n2) wmma::fill_fragment(o_acc[mt][n2], 0.f);

  const int* bt = block_table + static_cast<int64_t>(b) * bt_stride;
  const int ctx_base = seq_len - q_len;  // query token t sits at ctx_base + t

  const int64_t head_off = static_cast<int64_t>(h * G / group) * stride_head;
  RawTile<D, G, I8> raw;
  load_raw<D, G, I8>(raw, kc, vc, bt, kbeg, min(TN, kend - kbeg), block_size, stride_blk,
                 stride_slot, head_off, warp, lane);

  for (int k0 = kbeg; k0 < kend; k0 += TN) {
    const int nvalid = min(TN, kend - k0);
    store_rows<D, G, I8>(sKV, raw.k, raw.ks, warp, lane);
    typename RawTile<D, G, I8>::V v_rows[C::ROWS_PER_WARP];
    float v_scales[I8 ? C::ROWS_PER_WARP : 1];
#pragma unroll
    for (int i = 0; i < C::ROWS_PER_WARP; ++i) v_rows[i] = raw.v[i];
#pragma unroll
    for (int i = 0; i < (I8 ? C::ROWS_PER_WARP : 1); ++i) v_scales[i] = raw.vs[i];
    // Next tile streams in while this tile computes.
    if (k0 + TN < kend) {
      load_raw<D, G, I8>(raw, kc, vc, bt, k0 + TN, min(TN, kend - k0 - TN), block_size,
                     stride_blk, stride_slot, head_off, warp, lane);
    }
    __syncthreads();

    // S = Q K^T: MT x 4 tiles of 16x16 over NW warps.
    for (int tile = warp; tile < MT * 4; tile += NW) {
      const int mt = tile / 4;
      const int nt = tile % 4;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
        wmma::load_matrix_sync(a, sQ + mt * 16 * LDQ + kk * 16, LDQ);
        wmma::load_matrix_sync(bf, sKV + nt * 16 * LDKV + kk * 16, LDKV);
        wmma::mma_sync(acc, a, bf, acc);
      }
      wmma::store_matrix_sync(sS + mt * 16 * LDS + nt * 16, acc, LDS, wmma::mem_row_major);
    }
    __syncthreads();

    // K is consumed: V goes into the same buffer while the softmax runs.
    store_rows<D, G, I8>(sKV, v_rows, v_scales, warp, lane);

    // Online softmax (log2 domain), one warp per row.
    for (int r = warp; r < M; r += NW) {
      const int t = r / G;
      const int qpos = ctx_base + t;
      const int key_lo = window > 0 ? qpos - (window - 1) : 0;
      const int key_hi = causal ? qpos : (window > 0 ? qpos + (window - 1) : seq_len - 1);
      float s[TN / 32];
      float row_max = -INFINITY;
#pragma unroll
      for (int u = 0; u < TN / 32; ++u) {
        const int c = lane + u * 32;
        const int key = k0 + c;
        const bool valid = t < q_len && c < nvalid && key >= key_lo && key <= key_hi;
        s[u] = valid ? sS[r * LDS + c] * scale_log2 : -INFINITY;
        row_max = fmaxf(row_max, s[u]);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, off));
      const float m_old = sMax[r];
      const float m_new = fmaxf(m_old, row_max);
      float alpha = 1.f;
      float sum = 0.f;
      if (m_new != -INFINITY) {
        alpha = exp2f(m_old - m_new);  // m_old = -inf -> 0
#pragma unroll
        for (int u = 0; u < TN / 32; ++u) {
          const float pv = exp2f(s[u] - m_new);  // s = -inf -> 0
          s[u] = pv;
          sum += pv;
        }
      } else {
#pragma unroll
        for (int u = 0; u < TN / 32; ++u) s[u] = 0.f;
      }
#pragma unroll
      for (int u = 0; u < TN / 32; ++u) sP[r * LDP + lane + u * 32] = __float2half_rn(s[u]);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      if (lane == 0) {
        sSum[r] = sSum[r] * alpha + sum;
        sMax[r] = m_new;
        sAlpha[r] = alpha;
      }
    }
    __syncthreads();

    // O = O * alpha + P V; warp owns O_COLS_PER_WARP output columns.
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int n2 = 0; n2 < O_NT; ++n2) {
#pragma unroll
        for (int i = 0; i < o_acc[mt][n2].num_elements; ++i)
          o_acc[mt][n2].x[i] *= sAlpha[mt * 16 + acc_row(lane, i)];
      }
#pragma unroll
      for (int kk = 0; kk < TN / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
        wmma::load_matrix_sync(a, sP + mt * 16 * LDP + kk * 16, LDP);
#pragma unroll
        for (int n2 = 0; n2 < O_NT; ++n2) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
          wmma::load_matrix_sync(
              bf, sKV + kk * 16 * LDKV + warp * C::O_COLS_PER_WARP + n2 * 16, LDKV);
          wmma::mma_sync(o_acc[mt][n2], a, bf, o_acc[mt][n2]);
        }
      }
    }
    __syncthreads();
  }

  // Partials: unnormalized O, running max (log2) and sum per (token, head, p).
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int n2 = 0; n2 < O_NT; ++n2) {
#pragma unroll
      for (int i = 0; i < o_acc[mt][n2].num_elements; ++i) {
        const int r = mt * 16 + acc_row(lane, i);
        const int t = r / G;
        if (t >= q_len) continue;
        const int col = warp * C::O_COLS_PER_WARP + n2 * 16 + acc_col(lane, i);
        const int64_t slot =
            (static_cast<int64_t>(q0 + t) * num_heads_q + h * G + r % G) * max_parts + p;
        part_o[slot * D + col] = o_acc[mt][n2].x[i];
      }
    }
  }
  if (tid < M) {
    const int t = tid / G;
    if (t < q_len) {
      const int64_t slot =
          (static_cast<int64_t>(q0 + t) * num_heads_q + h * G + tid % G) * max_parts + p;
      part_m[slot] = sMax[tid];
      part_l[slot] = sSum[tid];
    }
  }
}

template <int D>
__global__ void __launch_bounds__(D) fp16_verify_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, half* __restrict__ out, int64_t out_stride_tok,
    int64_t out_stride_head, const int* __restrict__ seq_lens,
    const int* __restrict__ qsl, int num_seqs, int num_heads_q, int max_parts,
    int min_part, int window) {
  const int tok = blockIdx.x;
  const int hq = blockIdx.y;
  const int d = threadIdx.x;
  half* dst = out + tok * out_stride_tok + hq * out_stride_head + d;
  int b = -1;
  for (int i = 0; i < num_seqs; ++i) {
    if (tok >= qsl[i] && tok < qsl[i + 1]) {
      b = i;
      break;
    }
  }
  const int seq_len = b >= 0 ? seq_lens[b] : 0;
  const int q_len = b >= 0 ? qsl[b + 1] - qsl[b] : 0;
  if (b < 0 || seq_len <= 0 || q_len > QMAX) {
    *dst = __float2half(0.f);
    return;
  }
  int num_parts, part_size;
  partition(seq_len - visible_lo(seq_len, q_len, window), max_parts, min_part, num_parts,
            part_size);
  const int64_t base = (static_cast<int64_t>(tok) * num_heads_q + hq) * max_parts;
  float m = -INFINITY;
  for (int p = 0; p < num_parts; ++p) m = fmaxf(m, part_m[base + p]);
  float num = 0.f;
  float den = 0.f;
  if (m != -INFINITY) {
    for (int p = 0; p < num_parts; ++p) {
      const float mp = part_m[base + p];
      if (mp == -INFINITY) continue;
      const float w = exp2f(mp - m);
      num += part_o[(base + p) * D + d] * w;
      den += part_l[base + p] * w;
    }
  }
  *dst = __float2half(den > 0.f ? num / den : 0.f);
}

template <int D, int G, bool I8>
void launch(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
            const at::Tensor& block_table, const at::Tensor& seq_lens,
            const at::Tensor& query_start_loc, at::Tensor& out, at::Tensor& part_o,
            at::Tensor& part_m, at::Tensor& part_l, float scale_log2, int max_parts,
            int min_part, int window, int causal, cudaStream_t stream) {
  using C = Cfg<D, G>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(fp16_verify_kernel<D, G, I8>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(C::kSmemBytes));
    attr_set = true;
  }
  const int num_seqs = query_start_loc.size(0) - 1;
  const int num_heads_q = q.size(1);
  dim3 grid(max_parts, num_heads_q / G, num_seqs);
  fp16_verify_kernel<D, G, I8><<<grid, C::NT, C::kSmemBytes, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()), q.stride(0), q.stride(1),
      static_cast<const unsigned char*>(k_cache.data_ptr()),
      static_cast<const unsigned char*>(v_cache.data_ptr()), k_cache.stride(0),
      k_cache.stride(1), k_cache.stride(2), block_table.data_ptr<int>(),
      block_table.stride(0), seq_lens.data_ptr<int>(), query_start_loc.data_ptr<int>(),
      part_o.data_ptr<float>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(),
      num_heads_q, num_heads_q / k_cache.size(2), k_cache.size(1), scale_log2, max_parts, min_part, window, causal);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  fp16_verify_reduce_kernel<D><<<dim3(q.size(0), num_heads_q), D, 0, stream>>>(
      part_o.data_ptr<float>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), out.stride(0), out.stride(1),
      seq_lens.data_ptr<int>(), query_start_loc.data_ptr<int>(), num_seqs, num_heads_q,
      max_parts, min_part, window);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// q [T, Hq, D] fp16; k_cache / v_cache fp16 views [blocks, block_size, Hkv, D]
// or INT8 views [blocks, block_size, Hkv, >= D+4] (scale at byte D), same
// strides; block_table [B, n] int32; seq_lens [B] int32;
// query_start_loc [B+1] int32; out [T, Hq, D] fp16; part_o
// [>= T*Hq*max_parts*D] fp32; part_m / part_l [>= T*Hq*max_parts] fp32.
// window: sliding window in keys (|q - k| < window), <= 0 = none.
void fp16_verify(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                 const at::Tensor& block_table, const at::Tensor& seq_lens,
                 const at::Tensor& query_start_loc, at::Tensor& out, at::Tensor& part_o,
                 at::Tensor& part_m, at::Tensor& part_l, double softmax_scale,
                 int64_t max_parts, int64_t min_part, int64_t window, bool causal) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf);
  const bool i8 = k_cache.scalar_type() == at::kChar;
  TORCH_CHECK((i8 || k_cache.scalar_type() == at::kHalf) &&
              v_cache.scalar_type() == k_cache.scalar_type());
  TORCH_CHECK(q.dim() == 3 && q.stride(2) == 1);
  const int D = q.size(2);
  TORCH_CHECK(out.sizes() == q.sizes() && out.stride(2) == 1);
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.stride(3) == 1 &&
              (i8 ? k_cache.size(3) >= D + 4 : k_cache.size(3) == D));
  TORCH_CHECK(k_cache.strides() == v_cache.strides());
  const int num_heads_q = q.size(1);
  const int num_kv_heads = k_cache.size(2);
  TORCH_CHECK(num_heads_q % num_kv_heads == 0);
  const int group = num_heads_q / num_kv_heads;
  const int G = group == 16 ? 8 : group;
  // Rows are read as D/32 elements per lane (4, 8 or 16 bytes).
  const int elem = i8 ? 1 : 2;
  const int align = D * elem / 32;
  TORCH_CHECK(k_cache.stride(0) * elem % align == 0 &&
              k_cache.stride(1) * elem % align == 0 &&
              k_cache.stride(2) * elem % align == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % align == 0 &&
              reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % align == 0);
  TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(block_table.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt &&
              query_start_loc.scalar_type() == at::kInt);
  const int num_seqs = query_start_loc.size(0) - 1;
  const int num_tokens = q.size(0);
  TORCH_CHECK(part_m.numel() >= int64_t(num_tokens) * num_heads_q * max_parts);
  TORCH_CHECK(part_o.numel() >= int64_t(num_tokens) * num_heads_q * max_parts * D);
  if (num_seqs <= 0 || num_tokens <= 0) return;

  const at::cuda::OptionalCUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = static_cast<float>(softmax_scale) * 1.4426950408889634f;
  const int w = window > 0 ? static_cast<int>(window) : 0;
#define TETNIC_FP16_CASE(DD, GG, I8)                                                    \
  if (D == DD && G == GG && i8 == I8) {                                                 \
    launch<DD, GG, I8>(q, k_cache, v_cache, block_table, seq_lens, query_start_loc, out,    \
                   part_o, part_m, part_l, scale_log2, max_parts, min_part, w, causal, \
                   stream);                                                             \
    return;                                                                             \
  }
  TETNIC_FP16_CASE(128, 4, false)
  TETNIC_FP16_CASE(128, 8, false)
  TETNIC_FP16_CASE(256, 6, false)
  TETNIC_FP16_CASE(128, 4, true)
  TETNIC_FP16_CASE(128, 8, true)
#undef TETNIC_FP16_CASE
  TORCH_CHECK(false, "fp16_verify: unsupported head size ", D, " / GQA group ", group,
              i8 ? " (INT8)" : "");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp16_verify", &fp16_verify,
        "SM70 tensor-core decode/verify attention over an fp16 or INT8 paged KV cache");
}
