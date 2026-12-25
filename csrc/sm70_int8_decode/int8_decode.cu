// SM70 decode / spec-verify attention over the INT8 per-token-head KV cache
// (tetnic, 2026-10-31).
//
// Why: vLLM's Triton unified_attention has no tensor-core code on Volta and
// runs ~1% of the hardware at long context (verify q=8, 128k keys: 20 ms per
// layer call vs a 0.15 ms memory floor). This kernel reads the same cache and
// does QK and PV on tensor cores (WMMA m16n16k16, fp32 accumulate).
//
// Cache: each (block, slot, head) row is D int8 codes followed by one fp32
// scale (vLLM's packed int8_per_token_head layout); K and V rows are views of
// the same tensor at different base pointers with identical strides. The
// tensor cores see the raw codes (exact in fp16, converted with a PRMT/HSUB2
// trick instead of I2F/F2F); the K scale multiplies each score column in fp32
// and the V scale is folded into P relative to the tile's largest V scale,
// which the O accumulator carries like the softmax rescale.
//
// One CTA = (key partition, kv head, sequence). Its rows are the GQA group of
// up to QMAX query tokens x G heads (48 rows), so every K/V tile is read once
// per kv head. Partitions are sized on device from seq_len (CUDA-graph safe:
// the grid is fixed, surplus CTAs exit). A second kernel merges partitions.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <cfloat>
#include <cstdint>

namespace {

using namespace nvcuda;

constexpr int D = 256;
constexpr int G = 6;
constexpr int QMAX = 8;
constexpr int M = QMAX * G;  // 48 rows = 3 WMMA row tiles
constexpr int TN = 64;       // keys per tile
constexpr int NT = 512;
constexpr int NW = NT / 32;
// Strides chosen so every WMMA load is bank-conflict free on Volta (measured):
// Q and P are stored transposed (column = row of M, ld M) and loaded as
// col-major A; K/V rows are 272 halfs (row-major and col-major B both clean).
constexpr int LDKV = D + 16;  // halfs
constexpr int LDS = TN + 4;  // floats
constexpr int O_NT = D / 16 / NW;  // 16-col output tiles per warp
constexpr int O_COLS_PER_WARP = O_NT * 16;

constexpr int ROWS_PER_WARP = TN / NW;   // keys per warp per tile

constexpr size_t kSmemBytes = sizeof(half) * D * M + sizeof(half) * TN * LDKV +
                              sizeof(float) * M * LDS + sizeof(half) * TN * M +
                              sizeof(float) * 3 * M + sizeof(float) * 2 * TN;

// Volta m16n16k16 f32 accumulator: element i of lane -> (row, col).
__device__ __forceinline__ int acc_row(int lane, int i) {
  return (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4 + ((i >> 1) & 1) * 2;
}
__device__ __forceinline__ int acc_col(int lane, int i) {
  return ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8 + (i & 1) + ((i >> 2) & 1) * 4;
}

__device__ __forceinline__ void partition(int seq_len, int max_parts, int min_part,
                                          int& num_parts, int& part_size) {
  int np = (seq_len + min_part - 1) / min_part;
  np = np < 1 ? 1 : (np > max_parts ? max_parts : np);
  int ps = (seq_len + np - 1) / np;
  ps = (ps + TN - 1) / TN * TN;
  part_size = ps;
  num_parts = (seq_len + ps - 1) / ps;
}

// One tile's raw K/V codes and scales in registers. Warp w owns keys
// [w*ROWS_PER_WARP, (w+1)*ROWS_PER_WARP) of the tile; lane l holds words l and l+32 of each row, so a
// row is one coalesced 256-byte read and its scale (the word after the row)
// a broadcast.
struct RawTile {
  int32_t k[ROWS_PER_WARP][2];
  int32_t v[ROWS_PER_WARP][2];
  float ks[ROWS_PER_WARP];
  float vs[ROWS_PER_WARP];
  float kz[ROWS_PER_WARP];
  float vz[ROWS_PER_WARP];
  bool i4[ROWS_PER_WARP];
};

// KV zones (tetnic 2026-11-07): INT4 per-token-head pages (D/2 bytes, low nibble
// = even dim; fp32 scale with the 4-bit zero point in its low mantissa bits, in
// separate scale caches) plus INT8 shadow pages for the sink / recent window
// (symmetric, own fp32 scale). Both are rotated (RHT); the caller rotates Q and
// un-rotates O. A key reads its shadow iff shadow_of[blk] >= 0 and it is in the
// window, as in int4_per_token_head._attn_packed.
struct Z4Args {
  const uint8_t* kc4;
  const uint8_t* vc4;
  int64_t s4_blk, s4_slot, s4_head;
  const float* ks4;
  const float* vs4;
  int64_t sc_blk, sc_slot, sc_head;
  const int* shadow_of;  // null: no zones
  const int8_t* shk;
  const int8_t* shv;
  int64_t sh_blk, sh_slot, sh_head;
  const float* shks;
  const float* shvs;
  int64_t shs_blk, shs_slot;
  int sink, recent;
};

__device__ __forceinline__ void load_raw(RawTile& rt, const int8_t* __restrict__ kc,
                                         const int8_t* __restrict__ vc,
                                         const int* __restrict__ bt, int k0, int nvalid,
                                         int block_size, int64_t stride_blk,
                                         int64_t stride_slot, int64_t head_off,
                                         int warp, int lane) {
#pragma unroll
  for (int i = 0; i < ROWS_PER_WARP; ++i) {
    const int j = warp * ROWS_PER_WARP + i;
    if (j < nvalid) {
      const int key = k0 + j;
      const int64_t row = static_cast<int64_t>(__ldg(bt + key / block_size)) * stride_blk +
                          static_cast<int64_t>(key % block_size) * stride_slot + head_off;
      const int32_t* kr = reinterpret_cast<const int32_t*>(kc + row);
      const int32_t* vr = reinterpret_cast<const int32_t*>(vc + row);
      rt.k[i][0] = __ldg(kr + lane);
      rt.k[i][1] = __ldg(kr + lane + 32);
      rt.v[i][0] = __ldg(vr + lane);
      rt.v[i][1] = __ldg(vr + lane + 32);
      rt.ks[i] = __ldg(reinterpret_cast<const float*>(kr + D / 4));
      rt.vs[i] = __ldg(reinterpret_cast<const float*>(vr + D / 4));
    } else {
      rt.k[i][0] = rt.k[i][1] = rt.v[i][0] = rt.v[i][1] = 0;
      rt.ks[i] = rt.vs[i] = 0.f;
    }
  }
}

__device__ __forceinline__ void load_raw_z4(RawTile& rt, const Z4Args& za,
                                            const int* __restrict__ bt, int k0, int nvalid,
                                            int block_size, int h, int seq_len, int warp,
                                            int lane) {
#pragma unroll
  for (int i = 0; i < ROWS_PER_WARP; ++i) {
    const int j = warp * ROWS_PER_WARP + i;
    rt.k[i][0] = rt.k[i][1] = rt.v[i][0] = rt.v[i][1] = 0;
    rt.ks[i] = rt.vs[i] = rt.kz[i] = rt.vz[i] = 0.f;
    rt.i4[i] = true;
    if (j >= nvalid) continue;
    const int key = k0 + j;
    const int64_t blk = __ldg(bt + key / block_size);
    const int slot = key % block_size;
    int sh = -1;
    if (za.shadow_of != nullptr && (key < za.sink || key >= seq_len - za.recent))
      sh = __ldg(za.shadow_of + blk);
    if (sh >= 0) {
      const int64_t row = static_cast<int64_t>(sh) * za.sh_blk + slot * za.sh_slot +
                          static_cast<int64_t>(h) * za.sh_head;
      const int32_t* kr = reinterpret_cast<const int32_t*>(za.shk + row);
      const int32_t* vr = reinterpret_cast<const int32_t*>(za.shv + row);
      rt.k[i][0] = __ldg(kr + lane);
      rt.k[i][1] = __ldg(kr + lane + 32);
      rt.v[i][0] = __ldg(vr + lane);
      rt.v[i][1] = __ldg(vr + lane + 32);
      const int64_t si = static_cast<int64_t>(sh) * za.shs_blk + slot * za.shs_slot + h;
      rt.ks[i] = __ldg(za.shks + si);
      rt.vs[i] = __ldg(za.shvs + si);
      rt.i4[i] = false;
    } else {
      const int64_t row = blk * za.s4_blk + slot * za.s4_slot +
                          static_cast<int64_t>(h) * za.s4_head;
      rt.k[i][0] = __ldg(reinterpret_cast<const int32_t*>(za.kc4 + row) + lane);
      rt.v[i][0] = __ldg(reinterpret_cast<const int32_t*>(za.vc4 + row) + lane);
      const int64_t si = blk * za.sc_blk + slot * za.sc_slot +
                         static_cast<int64_t>(h) * za.sc_head;
      const int kb = __float_as_int(__ldg(za.ks4 + si));
      const int vb = __float_as_int(__ldg(za.vs4 + si));
      rt.ks[i] = __int_as_float(kb & -16);
      rt.vs[i] = __int_as_float(vb & -16);
      rt.kz[i] = static_cast<float>(kb & 0xF);
      rt.vz[i] = static_cast<float>(vb & 0xF);
    }
  }
}

// Eight INT4 codes (one word, low nibble first) -> eight exact halves code - zp
// (0x64XX is 1024 + XX; codes and zp are 0..15, so the difference is exact).
__device__ __forceinline__ uint4 nibbles_to_half8(int32_t word, float zp) {
  const uint32_t w = static_cast<uint32_t>(word);
  const uint32_t lo = w & 0x0F0F0F0Fu;
  const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
  const uint32_t t01 = __byte_perm(lo, hi, 0x5140);
  const uint32_t t23 = __byte_perm(lo, hi, 0x7362);
  uint32_t r[4] = {__byte_perm(t01, 0x64646464u, 0x4140), __byte_perm(t01, 0x64646464u, 0x4342),
                   __byte_perm(t23, 0x64646464u, 0x4140), __byte_perm(t23, 0x64646464u, 0x4342)};
  const half2 bias = __float2half2_rn(1024.f + zp);
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    half2 x = __hsub2(*reinterpret_cast<const half2*>(&r[u]), bias);
    r[u] = *reinterpret_cast<uint32_t*>(&x);
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}

// Four int8 codes -> four exact halves: 0x64XX is 1024 + XX, so biasing the
// code by 128 and subtracting 1152 recovers it.
__device__ __forceinline__ uint2 codes_to_half4(int32_t word) {
  const uint32_t x = static_cast<uint32_t>(word) ^ 0x80808080u;
  const uint32_t lo = __byte_perm(x, 0x64646464u, 0x4140);
  const uint32_t hi = __byte_perm(x, 0x64646464u, 0x4342);
  const half2 bias = __float2half2_rn(1152.f);
  half2 a = __hsub2(*reinterpret_cast<const half2*>(&lo), bias);
  half2 b = __hsub2(*reinterpret_cast<const half2*>(&hi), bias);
  return make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
}

// Codes into sKV (row = key) and, unless null, each row's scale into sScale.
template <bool Z4>
__device__ __forceinline__ void store_codes(half* sKV, float* sScale,
                                            const int32_t (&w)[ROWS_PER_WARP][2],
                                            const float (&s)[ROWS_PER_WARP],
                                            const float (&z)[ROWS_PER_WARP],
                                            const bool (&i4)[ROWS_PER_WARP], int warp,
                                            int lane) {
#pragma unroll
  for (int i = 0; i < ROWS_PER_WARP; ++i) {
    const int j = warp * ROWS_PER_WARP + i;
    if (Z4 && i4[i]) {
      *reinterpret_cast<uint4*>(sKV + j * LDKV + lane * 8) = nibbles_to_half8(w[i][0], z[i]);
    } else {
#pragma unroll
      for (int u = 0; u < 2; ++u)
        *reinterpret_cast<uint2*>(sKV + j * LDKV + (lane + 32 * u) * 4) =
            codes_to_half4(w[i][u]);
    }
    if (sScale != nullptr && lane == 0) sScale[j] = s[i];
  }
}

template <bool Z4>
__global__ void __launch_bounds__(NT) int8_verify_kernel(
    const half* __restrict__ q, int64_t q_stride_tok, int64_t q_stride_head,
    const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
    int64_t stride_blk, int64_t stride_slot, int64_t stride_head,
    const int* __restrict__ block_table, int64_t bt_stride,
    const int* __restrict__ seq_lens, const int* __restrict__ qsl,
    float* __restrict__ part_o, float* __restrict__ part_m,
    float* __restrict__ part_l, int num_heads_q, int block_size,
    float scale_log2, int max_parts, int min_part, Z4Args za) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int q0 = qsl[b];
  const int q_len = qsl[b + 1] - q0;
  const int seq_len = seq_lens[b];
  if (q_len <= 0 || q_len > QMAX || seq_len <= 0) return;
  int num_parts, part_size;
  partition(seq_len, max_parts, min_part, num_parts, part_size);
  const int kbeg = p * part_size;
  if (p >= num_parts) return;
  const int kend = min(seq_len, kbeg + part_size);

  extern __shared__ __align__(16) unsigned char smem[];
  half* sQ = reinterpret_cast<half*>(smem);  // [D][M]
  half* sKV = sQ + D * M;
  float* sS = reinterpret_cast<float*>(sKV + TN * LDKV);
  half* sP = reinterpret_cast<half*>(sS + M * LDS);  // [TN][M]
  float* sMax = reinterpret_cast<float*>(sP + TN * M);
  float* sSum = sMax + M;
  float* sAlpha = sSum + M;
  float* sKs = sAlpha + M;
  float* sVs = sKs + TN;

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
    const half* vh = reinterpret_cast<const half*>(&v);
#pragma unroll
    for (int e = 0; e < 8; ++e) sQ[(c * 8 + e) * M + r] = vh[e];
  }
  if (tid < M) {
    sMax[tid] = -INFINITY;
    sSum[tid] = 0.f;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[3][O_NT];
#pragma unroll
  for (int mt = 0; mt < 3; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < O_NT; ++n2) wmma::fill_fragment(o_acc[mt][n2], 0.f);

  const int* bt = block_table + static_cast<int64_t>(b) * bt_stride;
  const int ctx_base = seq_len - q_len;  // token t sees keys <= ctx_base + t

  const int64_t head_off = static_cast<int64_t>(h) * stride_head;
  RawTile raw;
  if constexpr (Z4)
    load_raw_z4(raw, za, bt, kbeg, min(TN, kend - kbeg), block_size, h, seq_len, warp, lane);
  else
    load_raw(raw, kc, vc, bt, kbeg, min(TN, kend - kbeg), block_size, stride_blk,
             stride_slot, head_off, warp, lane);
  // O is accumulated in units of the current tile's largest V scale.
  float v_unit = 1.f;

  for (int k0 = kbeg; k0 < kend; k0 += TN) {
    const int nvalid = min(TN, kend - k0);
    store_codes<Z4>(sKV, sKs, raw.k, raw.ks, raw.kz, raw.i4, warp, lane);
    int32_t v_words[ROWS_PER_WARP][2];
    float v_scales[ROWS_PER_WARP];
    float v_zps[ROWS_PER_WARP];
    bool v_i4[ROWS_PER_WARP];
#pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
      v_words[i][0] = raw.v[i][0];
      v_words[i][1] = raw.v[i][1];
      v_scales[i] = raw.vs[i];
      v_zps[i] = raw.vz[i];
      v_i4[i] = raw.i4[i];
      if (lane == 0) sVs[warp * ROWS_PER_WARP + i] = raw.vs[i];
    }
    // Next tile's codes stream in while this tile computes.
    if (k0 + TN < kend) {
      if constexpr (Z4)
        load_raw_z4(raw, za, bt, k0 + TN, min(TN, kend - k0 - TN), block_size, h, seq_len,
                    warp, lane);
      else
        load_raw(raw, kc, vc, bt, k0 + TN, min(TN, kend - k0 - TN), block_size,
                 stride_blk, stride_slot, head_off, warp, lane);
    }
    __syncthreads();

    // S = Q K^T: 3 x 4 tiles of 16x16 over NW warps.
    for (int tile = warp; tile < 12; tile += NW) {
      const int mt = tile / 4;
      const int nt = tile % 4;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
#pragma unroll 4
      for (int kk = 0; kk < D / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
        wmma::load_matrix_sync(a, sQ + kk * 16 * M + mt * 16, M);
        wmma::load_matrix_sync(bf, sKV + nt * 16 * LDKV + kk * 16, LDKV);
        wmma::mma_sync(acc, a, bf, acc);
      }
      wmma::store_matrix_sync(sS + mt * 16 * LDS + nt * 16, acc, LDS,
                              wmma::mem_row_major);
    }
    __syncthreads();

    // K is consumed: V goes into the same buffer while the softmax runs.
    float ks_l2[TN / 32];
    float vs_rel[TN / 32];
    float tile_vmax = 0.f;
#pragma unroll
    for (int u = 0; u < TN / 32; ++u) {
      ks_l2[u] = sKs[lane + u * 32] * scale_log2;
      vs_rel[u] = sVs[lane + u * 32];
      tile_vmax = fmaxf(tile_vmax, vs_rel[u]);
    }
    store_codes<Z4>(sKV, nullptr, v_words, v_scales, v_zps, v_i4, warp, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      tile_vmax = fmaxf(tile_vmax, __shfl_xor_sync(0xffffffff, tile_vmax, off));
    const float new_unit = tile_vmax > 0.f ? tile_vmax : 1.f;
#pragma unroll
    for (int u = 0; u < TN / 32; ++u) vs_rel[u] /= new_unit;
    const float unit_ratio = v_unit / new_unit;
    v_unit = new_unit;

    // Online softmax (log2 domain), one warp per row.
    for (int r = warp; r < M; r += NW) {
      const int t = r / G;
      const int limit = ctx_base + t;
      float s[TN / 32];
      float row_max = -INFINITY;
#pragma unroll
      for (int u = 0; u < TN / 32; ++u) {
        const int c = lane + u * 32;
        const int key = k0 + c;
        const bool valid = t < q_len && c < nvalid && key <= limit;
        s[u] = valid ? sS[r * LDS + c] * ks_l2[u] : -INFINITY;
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
      for (int u = 0; u < TN / 32; ++u)
        sP[(lane + u * 32) * M + r] = __float2half_rn(s[u] * vs_rel[u]);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);
      if (lane == 0) {
        sSum[r] = sSum[r] * alpha + sum;
        sMax[r] = m_new;
        sAlpha[r] = alpha * unit_ratio;
      }
    }
    __syncthreads();

    // O = O * alpha + P V; warp owns O_COLS_PER_WARP output columns. Each V
    // fragment is loaded once and used for all three row tiles.
#pragma unroll
    for (int mt = 0; mt < 3; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < O_NT; ++n2)
#pragma unroll
        for (int i = 0; i < o_acc[mt][n2].num_elements; ++i)
          o_acc[mt][n2].x[i] *= sAlpha[mt * 16 + acc_row(lane, i)];
#pragma unroll
    for (int kk = 0; kk < TN / 16; ++kk) {
#pragma unroll
      for (int n2 = 0; n2 < O_NT; ++n2) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::load_matrix_sync(
            bf, sKV + kk * 16 * LDKV + warp * O_COLS_PER_WARP + n2 * 16, LDKV);
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a;
          wmma::load_matrix_sync(a, sP + kk * 16 * M + mt * 16, M);
          wmma::mma_sync(o_acc[mt][n2], a, bf, o_acc[mt][n2]);
        }
      }
    }
    __syncthreads();
  }

  // Partials: unnormalized O, running max (log2) and sum per (token, head, p).
#pragma unroll
  for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
    for (int n2 = 0; n2 < O_NT; ++n2) {
#pragma unroll
      for (int i = 0; i < o_acc[mt][n2].num_elements; ++i) {
        const int r = mt * 16 + acc_row(lane, i);
        const int t = r / G;
        if (t >= q_len) continue;
        const int col = warp * O_COLS_PER_WARP + n2 * 16 + acc_col(lane, i);
        const int64_t slot =
            (static_cast<int64_t>(q0 + t) * num_heads_q + h * G + r % G) * max_parts + p;
        part_o[slot * D + col] = o_acc[mt][n2].x[i] * v_unit;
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

__global__ void __launch_bounds__(D) int8_verify_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, half* __restrict__ out,
    int64_t out_stride_tok, int64_t out_stride_head,
    const int* __restrict__ seq_lens, const int* __restrict__ qsl, int num_seqs,
    int num_heads_q, int max_parts, int min_part) {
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
  if (b < 0 || seq_len <= 0 || qsl[b + 1] - qsl[b] > QMAX) {
    *dst = __float2half(0.f);
    return;
  }
  int num_parts, part_size;
  partition(seq_len, max_parts, min_part, num_parts, part_size);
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

}  // namespace

template <bool Z4>
void launch(const at::Tensor& q, const int8_t* kc, const int8_t* vc, int64_t s_blk,
            int64_t s_slot, int64_t s_head, int num_kv_heads, int block_size,
            const at::Tensor& block_table, const at::Tensor& seq_lens,
            const at::Tensor& query_start_loc, at::Tensor& out, at::Tensor& part_o,
            at::Tensor& part_m, at::Tensor& part_l, double softmax_scale,
            int64_t max_parts, int64_t min_part, Z4Args za);

// q [T, Hq, D] fp16; k_cache / v_cache int8 views [blocks, block_size, Hkv, >=D+4]
// (same strides, scale at byte D of each row); block_table [B, n] int32;
// seq_lens [B] int32; query_start_loc [B+1] int32; out [T, Hq, D] fp16;
// part_o [>= T*Hq*max_parts*D] fp32; part_m / part_l [>= T*Hq*max_parts] fp32.
void int8_verify(const at::Tensor& q, const at::Tensor& k_cache,
                 const at::Tensor& v_cache, const at::Tensor& block_table,
                 const at::Tensor& seq_lens, const at::Tensor& query_start_loc,
                 at::Tensor& out, at::Tensor& part_o, at::Tensor& part_m,
                 at::Tensor& part_l, double softmax_scale, int64_t max_parts,
                 int64_t min_part) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf);
  TORCH_CHECK(k_cache.scalar_type() == at::kChar && v_cache.scalar_type() == at::kChar);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D && q.stride(2) == 1);
  TORCH_CHECK(out.sizes() == q.sizes() && out.stride(2) == 1);
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(3) >= D + 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(k_cache.strides() == v_cache.strides());
  const int num_heads_q = q.size(1);
  const int num_kv_heads = k_cache.size(2);
  TORCH_CHECK(num_heads_q == num_kv_heads * G, "kernel is built for GQA group ", G);
  TORCH_CHECK(k_cache.stride(0) % 4 == 0 && k_cache.stride(1) % 4 == 0 &&
              k_cache.stride(2) % 4 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 4 == 0);
  TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(block_table.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt &&
              query_start_loc.scalar_type() == at::kInt);
  const int num_seqs = query_start_loc.size(0) - 1;
  const int num_tokens = q.size(0);
  TORCH_CHECK(part_m.numel() >= int64_t(num_tokens) * num_heads_q * max_parts);
  TORCH_CHECK(part_o.numel() >= int64_t(num_tokens) * num_heads_q * max_parts * D);
  if (num_seqs <= 0 || num_tokens <= 0) return;

  launch<false>(q, k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), k_cache.stride(0),
                k_cache.stride(1), k_cache.stride(2), num_kv_heads, k_cache.size(1),
                block_table, seq_lens, query_start_loc, out, part_o, part_m, part_l,
                softmax_scale, max_parts, min_part, Z4Args{});
}

template <bool Z4>
void launch(const at::Tensor& q, const int8_t* kc, const int8_t* vc, int64_t s_blk,
            int64_t s_slot, int64_t s_head, int num_kv_heads, int block_size,
            const at::Tensor& block_table, const at::Tensor& seq_lens,
            const at::Tensor& query_start_loc, at::Tensor& out, at::Tensor& part_o,
            at::Tensor& part_m, at::Tensor& part_l, double softmax_scale,
            int64_t max_parts, int64_t min_part, Z4Args za) {
  const int num_heads_q = q.size(1);
  const int num_seqs = query_start_loc.size(0) - 1;
  const int num_tokens = q.size(0);
  const at::cuda::OptionalCUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(int8_verify_kernel<Z4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kSmemBytes));
    attr_set = true;
  }
  const float scale_log2 = static_cast<float>(softmax_scale) * 1.4426950408889634f;
  dim3 grid(max_parts, num_kv_heads, num_seqs);
  int8_verify_kernel<Z4><<<grid, NT, kSmemBytes, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()), q.stride(0), q.stride(1), kc, vc,
      s_blk, s_slot, s_head, block_table.data_ptr<int>(), block_table.stride(0),
      seq_lens.data_ptr<int>(), query_start_loc.data_ptr<int>(), part_o.data_ptr<float>(),
      part_m.data_ptr<float>(), part_l.data_ptr<float>(), num_heads_q, block_size,
      scale_log2, max_parts, min_part, za);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int8_verify_reduce_kernel<<<dim3(num_tokens, num_heads_q), D, 0, stream>>>(
      part_o.data_ptr<float>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), out.stride(0), out.stride(1),
      seq_lens.data_ptr<int>(), query_start_loc.data_ptr<int>(), num_seqs, num_heads_q,
      max_parts, min_part);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// KV zones: q rotated [T, Hq, D] fp16; k4/v4 uint8 [blocks, block_size, Hkv, >=D/2]
// (same strides); ks4/vs4 fp32 [blocks, block_size, Hkv] (zp in low 4 bits);
// shadow_of int32 [blocks] or empty (no zones); shk/shv int8 [S, block_size, Hkv, D];
// shks/shvs fp32 [S, block_size, Hkv]. Output in the rotated space.
void int4z_verify(const at::Tensor& q, const at::Tensor& k4, const at::Tensor& v4,
                  const at::Tensor& ks4, const at::Tensor& vs4, const at::Tensor& shadow_of,
                  const at::Tensor& shk, const at::Tensor& shv, const at::Tensor& shks,
                  const at::Tensor& shvs, int64_t sink, int64_t recent,
                  const at::Tensor& block_table, const at::Tensor& seq_lens,
                  const at::Tensor& query_start_loc, at::Tensor& out, at::Tensor& part_o,
                  at::Tensor& part_m, at::Tensor& part_l, double softmax_scale,
                  int64_t max_parts, int64_t min_part) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf);
  TORCH_CHECK(k4.scalar_type() == at::kByte && v4.scalar_type() == at::kByte);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == D && q.stride(2) == 1);
  TORCH_CHECK(out.sizes() == q.sizes() && out.stride(2) == 1);
  TORCH_CHECK(k4.dim() == 4 && k4.size(3) >= D / 2 && k4.stride(3) == 1);
  TORCH_CHECK(k4.strides() == v4.strides());
  TORCH_CHECK(k4.stride(0) % 4 == 0 && k4.stride(1) % 4 == 0 && k4.stride(2) % 4 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k4.data_ptr()) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(v4.data_ptr()) % 4 == 0);
  TORCH_CHECK(ks4.scalar_type() == at::kFloat && ks4.dim() == 3 &&
              ks4.strides() == vs4.strides());
  TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(block_table.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt &&
              query_start_loc.scalar_type() == at::kInt);
  const int num_heads_q = q.size(1);
  const int num_kv_heads = k4.size(2);
  TORCH_CHECK(num_heads_q == num_kv_heads * G, "kernel is built for GQA group ", G);
  const int num_seqs = query_start_loc.size(0) - 1;
  const int num_tokens = q.size(0);
  TORCH_CHECK(part_m.numel() >= int64_t(num_tokens) * num_heads_q * max_parts);
  TORCH_CHECK(part_o.numel() >= int64_t(num_tokens) * num_heads_q * max_parts * D);
  Z4Args za{};
  za.kc4 = k4.data_ptr<uint8_t>();
  za.vc4 = v4.data_ptr<uint8_t>();
  za.s4_blk = k4.stride(0);
  za.s4_slot = k4.stride(1);
  za.s4_head = k4.stride(2);
  za.ks4 = ks4.data_ptr<float>();
  za.vs4 = vs4.data_ptr<float>();
  za.sc_blk = ks4.stride(0);
  za.sc_slot = ks4.stride(1);
  za.sc_head = ks4.stride(2);
  if (shadow_of.numel() > 0) {
    TORCH_CHECK(shadow_of.scalar_type() == at::kInt && shk.scalar_type() == at::kChar &&
                shv.scalar_type() == at::kChar && shks.scalar_type() == at::kFloat);
    TORCH_CHECK(shk.is_contiguous() && shv.is_contiguous() && shks.is_contiguous() &&
                shvs.is_contiguous() && shk.size(3) >= D && shks.size(2) == num_kv_heads &&
                shk.stride(2) % 4 == 0);
    za.shadow_of = shadow_of.data_ptr<int>();
    za.shk = shk.data_ptr<int8_t>();
    za.shv = shv.data_ptr<int8_t>();
    za.sh_blk = shk.stride(0);
    za.sh_slot = shk.stride(1);
    za.sh_head = shk.stride(2);
    za.shks = shks.data_ptr<float>();
    za.shvs = shvs.data_ptr<float>();
    za.shs_blk = shks.stride(0);
    za.shs_slot = shks.stride(1);
    za.sink = static_cast<int>(sink);
    za.recent = static_cast<int>(recent);
  }
  if (num_seqs <= 0 || num_tokens <= 0) return;
  launch<true>(q, nullptr, nullptr, 0, 0, 0, num_kv_heads, k4.size(1), block_table, seq_lens,
               query_start_loc, out, part_o, part_m, part_l, softmax_scale, max_parts,
               min_part, za);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int4z_verify", &int4z_verify,
        "SM70 tensor-core decode/verify attention over INT4 per-token-head KV + INT8 zones");
  m.def("int8_verify", &int8_verify,
        "SM70 tensor-core decode/verify attention over INT8 per-token-head KV");
}
