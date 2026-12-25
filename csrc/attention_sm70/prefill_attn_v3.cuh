// Prefill attention v3 (tetnic, 2026-11-09): v2's kernel with the 8 pipeline phases of each KV tile unrolled
// (phase = compile-time constant) and every per-thread shared-memory base computed once, so the loop does no
// phase branching and little address arithmetic. Same contract, same arithmetic sequence: output is BITWISE equal
// to v2 (tests_lab/test_prefill_attn_v3.py). Measured (lab GPU0, 150 W cap, sustained, Q4096 x Hq24/Hkv4):
// KV 32k 36.6 -> 42.4 TFLOPS, KV 131k 35.9 -> 40.7 (ncu: -22% instructions; IMAD/LOP3 6.9G -> 1.6G, BRA 1.2G ->
// 0.19G, FSEL 1.6G -> 0.05G). Layout notes, MMA fragment maps and the stage design: see prefill_attn_v2.cuh.
// The head dimension D is a template parameter: 256 (4 K stages + 4 V stages of 32 keys per KV tile) or 128
// (2 + 2 of 64 keys: a stage is always 16 KB, and an even number of stages keeps the double buffer's parity).

#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#include "prefill_attn_v2.cuh"

namespace tetnic_attn_v3 {

constexpr int BR = 64;
constexpr int BKV = 128;
constexpr int NWARPS = 8;
constexpr int NTHREADS = NWARPS * 32;
constexpr int DK = 64;    // dims per K stage
constexpr int NWC = 4;  // warps across the key / dim direction

// Shared layout (halves unless noted). Strides chosen for conflict-free
// LDS.128 / LDS.64 patterns (see design doc v2 notes).
constexpr int LDK = DK + 8;       // 9 chunks of 16 B; chunk index swizzled
constexpr int LDP = BKV + 8;      // 68 words = 4 mod 32
constexpr int SP_BYTES = BR * LDP * 2;
constexpr int STAT_FLOATS = 2 * NWC * BR + 3 * BR;

template <int D>
struct Layout {
  static_assert(D == 256 || D == 128, "head dim");
  static constexpr int VK = 8192 / D;  // keys per V stage (16 KB)
  static constexpr int NK = D / DK;    // K stages per tile
  static constexpr int STAGES_PER_TILE = NK + BKV / VK;
  static constexpr int NJ = D / 64;    // 8-wide O column blocks per quad pair
  static constexpr int LDQ = D + 8;    // 132 or 68 words = 4 mod 32
  static constexpr int LDV = D + 16;   // 136 or 72 words = 8 mod 32
  static constexpr int SQ_BYTES = BR * LDQ * 2;
  static constexpr int SLOT_BYTES = (BKV * LDK * 2 > VK * LDV * 2) ? BKV * LDK * 2 : VK * LDV * 2;
  static constexpr int SMEM_BYTES = SQ_BYTES + 2 * SLOT_BYTES + SP_BYTES + STAT_FLOATS * 4;
  static_assert(STAGES_PER_TILE % 2 == 0, "stage parity picks the buffer half");
  static_assert(SMEM_BYTES <= 96 * 1024, "Volta: at most 96 KB per CTA");
};

__device__ __forceinline__ void mma_rc(float* d, const uint32_t* a,
                                       const uint32_t* b) {
  asm(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
        "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_rr(float* d, const uint32_t* a,
                                       const uint32_t* b) {
  asm(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
        "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

struct StageRegs {
  uint4 v[4];
};

// Segmented mode: same contract and state layout as v2 (tetnic_attn_v2::SegArgs).
using tetnic_attn_v2::SegArgs;

template <int D>
__global__ void __launch_bounds__(NTHREADS, 1)
    prefill_attn_v3_kernel(const __half* __restrict__ q,
                           const __half* __restrict__ k,
                           const __half* __restrict__ v,
                           __half* __restrict__ out, int Lq, int Lk, int Hq,
                           int Hkv, float scale_log2, bool causal,
                           SegArgs seg) {
  using L = Layout<D>;
  constexpr int VK = L::VK, NK = L::NK, STAGES_PER_TILE = L::STAGES_PER_TILE, NJ = L::NJ, LDQ = L::LDQ,
                LDV = L::LDV, SQ_BYTES = L::SQ_BYTES, SLOT_BYTES = L::SLOT_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  __half* sQ = reinterpret_cast<__half*>(smem);
  // Slot i of the double buffer; computed, not an indexed pointer array
  // (that array landed in local memory: 16-byte stack frame, v2c profile).
  __half* const slot0 = reinterpret_cast<__half*>(smem + SQ_BYTES);
  auto slot_of = [&](int i) { return slot0 + i * (SLOT_BYTES / 2); };
  __half* sP = reinterpret_cast<__half*>(smem + SQ_BYTES + 2 * SLOT_BYTES);
  float* sPartMax =
      reinterpret_cast<float*>(smem + SQ_BYTES + 2 * SLOT_BYTES + SP_BYTES);
  float* sPartSum = sPartMax + NWC * BR;
  float* sM = sPartSum + NWC * BR;
  float* sL = sM + BR;
  float* sAlpha = sL + BR;

  const int G = Hq / Hkv;
  const int kvh = blockIdx.y;
  const int64_t packed_rows = (int64_t)Lq * G;
  const int tile_r = gridDim.x - 1 - blockIdx.x;  // heaviest first
  const int64_t p0 = (int64_t)tile_r * BR;
  const int64_t diag = seg.lk_total - Lq;  // causal offset (global keys)

  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int wr = warp / NWC, wc = warp % NWC;
  const int hi = lane >= 16;
  const int qi = lane % 4 + 4 * hi;          // A row / B.col column in a QP
  const int qr = (lane >> 3) & 1, qc = (lane >> 2) & 1;
  const int crow = (lane & 1) + 4 * hi;      // C row base in an 8x8 block
  const int ccol = lane & 2;                 // C column base

  // Q tile.
  for (int idx = threadIdx.x; idx < BR * (D / 8); idx += NTHREADS) {
    const int r = idx / (D / 8), c = idx % (D / 8);
    const int64_t p = p0 + r;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (p < packed_rows) {
      const int64_t t = p / G;
      const int h = kvh * G + (int)(p % G);
      val = *reinterpret_cast<const uint4*>(q + (t * Hq + h) * D + c * 8);
    }
    *reinterpret_cast<uint4*>(sQ + r * LDQ + c * 8) = val;
  }
  if (threadIdx.x < BR) {
    const int64_t p = p0 + threadIdx.x;
    float m0 = -INFINITY, l0 = 0.f;
    if (!seg.first && p < packed_rows) {
      const int64_t sidx = (p / G) * Hq + kvh * G + (int)(p % G);
      m0 = seg.st_m[sidx];
      l0 = seg.st_l[sidx];
    }
    sM[threadIdx.x] = m0;
    sL[threadIdx.x] = l0;
  }

  // Limits are the last key a row may see, in this segment's local index.
  const int64_t p_last = min(p0 + BR, packed_rows) - 1;
  const int64_t first_limit =
      (causal ? diag + p0 / G : seg.lk_total - 1) - seg.kv_offset;
  const int64_t last_limit =
      (causal ? diag + p_last / G : seg.lk_total - 1) - seg.kv_offset;
  const int64_t kv_end = max((int64_t)0, min((int64_t)Lk, last_limit + 1));
  const int n_tiles = (int)((kv_end + BKV - 1) / BKV);

  // Row limits for this thread's 4 rows (S/O rows: a in {0,1}, m in {0,1}).
  int64_t row_limit[2][2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int64_t p = p0 + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
      row_limit[a][m] = p >= packed_rows
                            ? -1
                            : (causal ? diag + p / G : seg.lk_total - 1) -
                                  seg.kv_offset;
    }

  float S[2][2][8];
  float O[2][NJ][8];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) O[a][j][e] = 0.f;
  if (!seg.first) {  // resume the unnormalized O of the previous segment
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int64_t p = p0 + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
        if (p >= packed_rows) continue;
        const float* src =
            seg.st_o + ((p / G) * Hq + kvh * G + (int)(p % G)) * D;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            const int col = wc * (D / NWC) + (qc + 2 * j) * 8 + ccol + 4 * n;
            const float2 v2 = *reinterpret_cast<const float2*>(src + col);
            O[a][j][2 * (2 * n + m)] = v2.x;
            O[a][j][2 * (2 * n + m) + 1] = v2.y;
          }
      }
  }

  const int rs = Hkv * D;
  const __half* kbase = k + kvh * D + (threadIdx.x % (DK / 8)) * 8;
  const __half* vbase = v + kvh * D + (threadIdx.x % (D / 8)) * 8;

  // v3: per-thread shared-memory bases, computed once. Inside the unrolled tile every remaining offset is a
  // compile-time constant (immediate in LDS/STS), so the loop does no phase branching and little address math.
  // QK A operand (Q rows): row = wr*32 + (qr + 2a)*8 + qi
  const __half* qa0 = sQ + (wr * 32 + qr * 8 + qi) * LDQ;          // a = 0; a = 1 is +16 rows
  // QK B operand (K rows): key = wc*32 + (qc + 2b)*8 + qi; chunk swizzle bit = qc (k_off), so chunk kk lands at
  // 8*(kk ^ 4qc) = 8*kk + (kk < 4 ? +32qc : -32qc): two bases, the sign picked at compile time.
  const int kb_row = (wc * 32 + qc * 8 + qi) * LDK;                 // b = 0; b = 1 is +16 rows
  const int kb_plus = kb_row + 32 * qc, kb_minus = kb_row - 32 * qc;
  // PV A operand (P rows) and B operand (V): key = kk*8 + h*4 + lane%4, d = wc*64 + (qc + 2j)*8 + 4hi
  const __half* pa0 = sP + (wr * 32 + qr * 8 + qi) * LDP;
  const int vb = (lane % 4) * LDV + wc * (D / NWC) + qc * 8 + 4 * hi;
  // P store: row = wr*32 + (qr + 2a)*8 + crow + 2m, key = wc*32 + (qc + 2b)*8 + ccol + 4n
  __half* const ps0 = sP + (wr * 32 + qr * 8 + crow) * LDP + wc * 32 + qc * 8 + ccol;
  // stage stores: K row t/8 + 32u, chunk t%8 swizzled by ((row >> 3) & 1) = (t >> 6) & 1 (same for all u)
  const int st_k = (threadIdx.x / 8) * LDK + 8 * ((threadIdx.x % 8) ^ (((threadIdx.x >> 6) & 1) << 2));
  const int st_v = (threadIdx.x / (D / 8)) * LDV + (threadIdx.x % (D / 8)) * 8;

  auto load_ph = [&](StageRegs& Rr, int ph, int64_t jt) {  // ph is a constant at every call site
    const int64_t tile_off = jt * rs;
    if (ph < NK) {
      const int r0 = threadIdx.x / (DK / 8);
      const __half* src = kbase + tile_off + ph * DK;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = r0 + u * (NTHREADS / (DK / 8));
        Rr.v[u] = jt + r < Lk ? *reinterpret_cast<const uint4*>(src + r * rs) : make_uint4(0, 0, 0, 0);
      }
    } else {
      const int r0 = (ph - NK) * VK + threadIdx.x / (D / 8);
      const __half* src = vbase + tile_off;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = r0 + u * (NTHREADS / (D / 8));
        Rr.v[u] = jt + r < Lk ? *reinterpret_cast<const uint4*>(src + r * rs) : make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_ph = [&](const StageRegs& Rr, int ph, __half* slot) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (ph < NK)
        *reinterpret_cast<uint4*>(slot + st_k + u * (NTHREADS / (DK / 8)) * LDK) = Rr.v[u];
      else
        *reinterpret_cast<uint4*>(slot + st_v + u * (NTHREADS / (D / 8)) * LDV) = Rr.v[u];
    }
  };

  StageRegs R;
  if (n_tiles > 0) {
    load_ph(R, 0, 0);
    store_ph(R, 0, slot_of(0));
  }
  __syncthreads();

  for (int t = 0; t < n_tiles; ++t) {
    const int64_t j0 = (int64_t)t * BKV;
    const bool more = t + 1 < n_tiles;
#pragma unroll
    for (int ph = 0; ph < STAGES_PER_TILE; ++ph) {
      const __half* slot = slot_of(ph & 1);  // an even number of stages per tile: the parity is ph's
      const bool next = ph + 1 < STAGES_PER_TILE || more;
      if (next) load_ph(R, (ph + 1) % STAGES_PER_TILE, ph + 1 < STAGES_PER_TILE ? j0 : j0 + BKV);

      if (ph < NK) {
        // ---- S += Q[:, ph*64 : ph*64+64] K^T (this warp: 32 rows x 32 keys)
        if (ph == 0) {
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
              for (int e = 0; e < 8; ++e) S[a][b][e] = 0.f;
        }
#pragma unroll
        for (int kk = 0; kk < DK / 8; ++kk) {
          uint4 A[2], B[2];
#pragma unroll
          for (int a = 0; a < 2; ++a)
            A[a] = *reinterpret_cast<const uint4*>(qa0 + a * 16 * LDQ + ph * DK + kk * 8);
#pragma unroll
          for (int b = 0; b < 2; ++b)
            B[b] = *reinterpret_cast<const uint4*>(slot + (kk < 4 ? kb_plus : kb_minus) + b * 16 * LDK + 8 * kk);
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) mma_rc(S[a][b], &A[a].x, &B[b].x);
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) mma_rc(S[a][b], &A[a].z, &B[b].z);
        }

        if (ph == NK - 1) {
          // ---- online softmax over this tile's 128 keys (as v2)
          const bool need_mask = j0 + BKV - 1 > first_limit || p_last < p0 + BR - 1;
          int lim_rel[2][2];
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              const int64_t d = row_limit[a][m] - j0;
              lim_rel[a][m] = d < -1 ? -1 : (d > BKV ? BKV : (int)d);
            }
          float mx[2][2];
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              float x = -INFINITY;
#pragma unroll
              for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                  for (int e = 0; e < 2; ++e) {
                    float& sv = S[a][b][2 * (2 * n + m) + e];
                    sv *= scale_log2;
                    if (need_mask && wc * 32 + (qc + 2 * b) * 8 + ccol + 4 * n + e > lim_rel[a][m])
                      sv = -INFINITY;
                    x = fmaxf(x, sv);
                  }
              x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
              x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 4));
              mx[a][m] = x;
            }
          if ((lane & 6) == 0) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int m = 0; m < 2; ++m)
                sPartMax[wc * BR + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m] = mx[a][m];
          }
          __syncthreads();
          float m_use[2][2], m_newv[2][2], m_oldv[2][2];
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
              float tm = sPartMax[row];
#pragma unroll
              for (int w = 1; w < NWC; ++w) tm = fmaxf(tm, sPartMax[w * BR + row]);
              m_oldv[a][m] = sM[row];
              m_newv[a][m] = fmaxf(m_oldv[a][m], tm);
              m_use[a][m] = m_newv[a][m] == -INFINITY ? 0.f : m_newv[a][m];
            }
          float sum[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
              for (int p = 0; p < 4; ++p) {
                const int m = p % 2, n = p / 2;
                const float e0 = exp2f(S[a][b][2 * p] - m_use[a][m]);
                const float e1 = exp2f(S[a][b][2 * p + 1] - m_use[a][m]);
                sum[a][m] += e0 + e1;
                *reinterpret_cast<__half2*>(ps0 + (16 * a + 2 * m) * LDP + 16 * b + 4 * n) =
                    __floats2half2_rn(e0, e1);
              }
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              float tsum = sum[a][m];
              tsum += __shfl_xor_sync(0xffffffff, tsum, 2);
              tsum += __shfl_xor_sync(0xffffffff, tsum, 4);
              sum[a][m] = tsum;
            }
          if ((lane & 6) == 0) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int m = 0; m < 2; ++m)
                sPartSum[wc * BR + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m] = sum[a][m];
          }
          __syncthreads();
          if (wc == 0 && (lane & 6) == 0) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int m = 0; m < 2; ++m) {
                const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
                float tsum = 0.f;
#pragma unroll
                for (int w = 0; w < NWC; ++w) tsum += sPartSum[w * BR + row];
                const float alpha = exp2f(m_oldv[a][m] - m_use[a][m]);
                sAlpha[row] = alpha;
                sL[row] = sL[row] * alpha + tsum;
                sM[row] = m_newv[a][m];
              }
          }
        }
      } else {
        // ---- O = alpha O + P[:, chunk] V[chunk, :] (this warp: 32 rows x D / 4 dims)
        const int vc = ph - NK;
        if (vc == 0) {
          float al[2][2];
          bool all_one = true;
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              al[a][m] = sAlpha[wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m];
              all_one &= al[a][m] == 1.f;
            }
          if (!__all_sync(0xffffffff, all_one)) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                  for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int e = 0; e < 2; ++e) O[a][j][2 * (2 * n + m) + e] *= al[a][m];
          }
        }
#pragma unroll
        for (int kk = 0; kk < VK / 8; ++kk) {
          uint4 A[2];
#pragma unroll
          for (int a = 0; a < 2; ++a)
            A[a] = *reinterpret_cast<const uint4*>(pa0 + a * 16 * LDP + vc * VK + kk * 8);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              const uint2 B = *reinterpret_cast<const uint2*>(slot + vb + (kk * 8 + h * 4) * LDV + 16 * j);
#pragma unroll
              for (int a = 0; a < 2; ++a) mma_rr(O[a][j], h ? &A[a].z : &A[a].x, &B.x);
            }
          }
        }
      }

      if (next) store_ph(R, (ph + 1) % STAGES_PER_TILE, slot_of((ph + 1) & 1));
      __syncthreads();
    }
  }

  if (!seg.last) {
    // ---- save the state for the next segment (fp32, unnormalized O)
    if (threadIdx.x < BR) {
      const int64_t p = p0 + threadIdx.x;
      if (p < packed_rows) {
        const int64_t sidx = (p / G) * Hq + kvh * G + (int)(p % G);
        seg.st_m[sidx] = sM[threadIdx.x];
        seg.st_l[sidx] = sL[threadIdx.x];
      }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int64_t p = p0 + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
        if (p >= packed_rows) continue;
        float* dst = seg.st_o + ((p / G) * Hq + kvh * G + (int)(p % G)) * D;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            const int col = wc * (D / NWC) + (qc + 2 * j) * 8 + ccol + 4 * n;
            *reinterpret_cast<float2*>(dst + col) =
                make_float2(O[a][j][2 * (2 * n + m)], O[a][j][2 * (2 * n + m) + 1]);
          }
      }
    return;
  }

  // ---- epilogue: O / l -> fp16
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
      const int64_t p = p0 + row;
      if (p >= packed_rows) continue;
      const float l = sL[row];
      const float inv = l > 0.f ? 1.f / l : 0.f;
      const int64_t t = p / G;
      const int h = kvh * G + (int)(p % G);
      __half* dst = out + (t * Hq + h) * D;
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int col = wc * (D / NWC) + (qc + 2 * j) * 8 + ccol + 4 * n;
          const int base = 2 * (2 * n + m);
          *reinterpret_cast<__half2*>(dst + col) =
              __floats2half2_rn(O[a][j][base] * inv, O[a][j][base + 1] * inv);
        }
    }
}

}  // namespace tetnic_attn_v3
