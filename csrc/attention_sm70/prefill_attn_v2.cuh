// Prefill attention v2: Volta-native mma.sync.m8n8k4 with register blocking.
// Design: progress-reports/2026-10-02-prefill-attention-kernel-design.md (v2).
// Same contract and numerics as v1 (prefill_attn.cu): fp32 logits, exact
// fp32 row max/sum, fp32 output accumulator, P and output rounded once.
//
// Why v2: v1's WMMA 16x16 tiles moved ~0.5 B of shared memory per MAC and
// saturated shared memory at ~24% tensor use. Here each loaded operand feeds
// several MMAs (warp tiles 32x32 for Q K^T, 32x64 for P V): ~0.25 B/MAC.
//
// mma.m8n8k4 (layouts verified by tests_lab/sm70_probes/mma884_layout.cu):
// a warp instruction is four independent 8x8x4 products, one per quad pair
// QP q = (lane % 16) / 4. Within a QP, i = lane % 4 + 4 * (lane >= 16);
//   A .row: A[i][0..3];  B .col: B[0..3][i];
//   B .row: B[lane % 4][4 * (lane >= 16) + 0..3];
//   C: c[2p + e] = C[(lane&1) + 4(lane>=16) + 2m][(lane&2) + 4n + e],
//      p = 2n + m.
// QP placement inside a warp tile: qr = (lane >> 3) & 1 picks the row
// blocks {qr, qr + 2}, qc = (lane >> 2) & 1 the column blocks {qc + 2j}.
// The two QPs of a quarter warp share rows, so A loads broadcast.
//
// CTA: BR = 64 packed rows (token, head-in-group), 8 warps (2 x 4).
// Per KV tile of BKV = 128 keys, 8 pipeline stages of 16 KB each:
//   K chunks 0..3 (128 keys x 64 dims) -> S = Q K^T accumulated in registers
//   softmax (exact row max/sum across the 4 warps sharing a row, via smem)
//   V chunks 0..3 (32 keys x 256 dims) -> O = alpha O + P V
// The next stage is prefetched into registers while the current computes
// (Volta has no cp.async), and stored into the other half of a double buffer.

#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace tetnic_attn_v2 {

constexpr int D = 256;
constexpr int BR = 64;
constexpr int BKV = 128;
constexpr int NWARPS = 8;
constexpr int NTHREADS = NWARPS * 32;
constexpr int DK = 64;    // dims per K stage
constexpr int VK = 32;    // keys per V stage
constexpr int STAGES_PER_TILE = D / DK + BKV / VK;  // 4 + 4

// Shared layout (halves unless noted). Strides chosen for conflict-free
// LDS.128 / LDS.64 patterns (see design doc v2 notes).
constexpr int LDQ = D + 8;        // 132 words = 4 mod 32
constexpr int LDK = DK + 8;       // 9 chunks of 16 B; chunk index swizzled
constexpr int LDV = D + 16;       // 136 words = 8 mod 32
constexpr int LDP = BKV + 8;      // 68 words = 4 mod 32
constexpr int SQ_BYTES = BR * LDQ * 2;
constexpr int SLOT_BYTES = (BKV * LDK * 2 > VK * LDV * 2) ? BKV * LDK * 2
                                                           : VK * LDV * 2;
constexpr int SP_BYTES = BR * LDP * 2;
constexpr int NWC = 4;  // warps across the key / dim direction
constexpr int STAT_FLOATS = 2 * NWC * BR + 3 * BR;
constexpr int SMEM_BYTES = SQ_BYTES + 2 * SLOT_BYTES + SP_BYTES + STAT_FLOATS * 4;
static_assert(SMEM_BYTES <= 96 * 1024, "Volta: at most 96 KB per CTA");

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

// Physical offset (halves) of 16-byte chunk c of key row r in a K slot.
// Rows r and r + 8 are read by the same quarter warp; flipping bit 2 of the
// chunk index for odd groups of 8 rows puts them on disjoint banks.
__device__ __forceinline__ int k_off(int r, int c) {
  return r * LDK + 8 * (c ^ (((r >> 3) & 1) << 2));
}

struct StageRegs {
  uint4 v[4];
};

// Global -> registers for pipeline stage s (16 KB = 1024 uint4, 4/thread).
// Thread t loads K rows t/8 + 32u (16-byte chunk t%8) or V rows t/32 + 8u
// (chunk t%32). The tile base is a 64-bit pointer step (no context-length
// limit: 1M+ tokens at any head count); offsets inside a tile are 32-bit.
// kbase/vbase: k/v + kvh*D + this thread's chunk; row stride rs = Hkv*D.
__device__ __forceinline__ void load_stage(StageRegs& R, int s,
                                           const __half* __restrict__ kbase,
                                           const __half* __restrict__ vbase,
                                           int Lk, int rs) {
  const int ph = s % STAGES_PER_TILE;
  const int j0 = (s / STAGES_PER_TILE) * BKV;
  const int64_t tile_off = (int64_t)j0 * rs;
  if (ph < 4) {
    const int r0 = threadIdx.x / (DK / 8);
    const __half* src = kbase + tile_off + ph * DK;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = r0 + u * (NTHREADS / (DK / 8));
      R.v[u] = j0 + r < Lk ? *reinterpret_cast<const uint4*>(src + r * rs)
                           : make_uint4(0, 0, 0, 0);
    }
  } else {
    const int r0 = (ph - 4) * VK + threadIdx.x / (D / 8);
    const __half* src = vbase + tile_off;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = r0 + u * (NTHREADS / (D / 8));
      R.v[u] = j0 + r < Lk ? *reinterpret_cast<const uint4*>(src + r * rs)
                           : make_uint4(0, 0, 0, 0);
    }
  }
}

__device__ __forceinline__ void store_stage(const StageRegs& R, int s,
                                            __half* slot) {
  const int ph = s % STAGES_PER_TILE;
  if (ph < 4) {
    const int r0 = threadIdx.x / (DK / 8), c = threadIdx.x % (DK / 8);
#pragma unroll
    for (int u = 0; u < 4; ++u)
      *reinterpret_cast<uint4*>(slot + k_off(r0 + u * (NTHREADS / (DK / 8)), c)) =
          R.v[u];
  } else {
    const int r0 = threadIdx.x / (D / 8), c = threadIdx.x % (D / 8);
#pragma unroll
    for (int u = 0; u < 4; ++u)
      *reinterpret_cast<uint4*>(slot + (r0 + u * (NTHREADS / (D / 8))) * LDV +
                                c * 8) = R.v[u];
  }
}

// Segmented mode (bounded FP8 bridge, 2026-10-02): k/v hold only keys
// [kv_offset, kv_offset + Lk) of a context of lk_total keys. The fp32 state
// (row max m, row sum l, unnormalized O) is read from st_* unless `first`,
// and written back unless `last`; `last` writes the normalized fp16 output.
// One call with first = last = 1, kv_offset = 0, lk_total = Lk is the plain
// kernel. Segment boundaries on multiples of BKV keep the arithmetic
// sequence of the unsegmented call (bitwise-equal output).
struct SegArgs {
  int64_t kv_offset;
  int64_t lk_total;
  float* st_m;   // [Lq, Hq]
  float* st_l;   // [Lq, Hq]
  float* st_o;   // [Lq, Hq, D]
  int first;
  int last;
};

__global__ void __launch_bounds__(NTHREADS, 1)
    prefill_attn_v2_kernel(const __half* __restrict__ q,
                           const __half* __restrict__ k,
                           const __half* __restrict__ v,
                           __half* __restrict__ out, int Lq, int Lk, int Hq,
                           int Hkv, float scale_log2, bool causal,
                           SegArgs seg) {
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
  const int n_stages = n_tiles * STAGES_PER_TILE;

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
  float O[2][4][8];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int j = 0; j < 4; ++j)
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
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            const int col = wc * 64 + (qc + 2 * j) * 8 + ccol + 4 * n;
            const float2 v2 = *reinterpret_cast<const float2*>(src + col);
            O[a][j][2 * (2 * n + m)] = v2.x;
            O[a][j][2 * (2 * n + m) + 1] = v2.y;
          }
      }
  }

  const int rs = Hkv * D;
  const __half* kbase = k + kvh * D + (threadIdx.x % (DK / 8)) * 8;
  const __half* vbase = v + kvh * D + (threadIdx.x % (D / 8)) * 8;
  StageRegs R;
  if (n_stages > 0) {
    load_stage(R, 0, kbase, vbase, Lk, rs);
    store_stage(R, 0, slot_of(0));
  }
  __syncthreads();

  for (int s = 0; s < n_stages; ++s) {
    const int ph = s % STAGES_PER_TILE;
    const int64_t j0 = (int64_t)(s / STAGES_PER_TILE) * BKV;
    const __half* slot = slot_of(s & 1);
    if (s + 1 < n_stages) load_stage(R, s + 1, kbase, vbase, Lk, rs);

    if (ph < 4) {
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
        for (int a = 0; a < 2; ++a) {
          const int row = wr * 32 + (qr + 2 * a) * 8 + qi;
          A[a] = *reinterpret_cast<const uint4*>(sQ + row * LDQ + ph * DK + kk * 8);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int key = wc * 32 + (qc + 2 * b) * 8 + qi;
          B[b] = *reinterpret_cast<const uint4*>(slot + k_off(key, kk));
        }
        // 4 independent accumulators between dependent MMAs
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < 2; ++b) mma_rc(S[a][b], &A[a].x, &B[b].x);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < 2; ++b) mma_rc(S[a][b], &A[a].z, &B[b].z);
      }

      if (ph == 3) {
        // ---- online softmax over this tile's 128 keys
        const bool need_mask = j0 + BKV - 1 > first_limit || p_last < p0 + BR - 1;
        // Row limits relative to this tile, clamped to the int range used.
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
                  if (need_mask &&
                      wc * 32 + (qc + 2 * b) * 8 + ccol + 4 * n + e >
                          lim_rel[a][m])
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
              sPartMax[wc * BR + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m] =
                  mx[a][m];
        }
        __syncthreads();
        float m_use[2][2], m_newv[2][2], m_oldv[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
            float t = sPartMax[row];
#pragma unroll
            for (int w = 1; w < NWC; ++w) t = fmaxf(t, sPartMax[w * BR + row]);
            m_oldv[a][m] = sM[row];
            m_newv[a][m] = fmaxf(m_oldv[a][m], t);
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
              const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
              const int key = wc * 32 + (qc + 2 * b) * 8 + ccol + 4 * n;
              *reinterpret_cast<__half2*>(sP + row * LDP + key) =
                  __floats2half2_rn(e0, e1);
            }
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            float t = sum[a][m];
            t += __shfl_xor_sync(0xffffffff, t, 2);
            t += __shfl_xor_sync(0xffffffff, t, 4);
            sum[a][m] = t;
          }
        if ((lane & 6) == 0) {
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m)
              sPartSum[wc * BR + wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m] =
                  sum[a][m];
        }
        __syncthreads();
        if (wc == 0 && (lane & 6) == 0) {
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int m = 0; m < 2; ++m) {
              const int row = wr * 32 + (qr + 2 * a) * 8 + crow + 2 * m;
              float t = 0.f;
#pragma unroll
              for (int w = 0; w < NWC; ++w) t += sPartSum[w * BR + row];
              const float alpha = exp2f(m_oldv[a][m] - m_use[a][m]);
              sAlpha[row] = alpha;
              sL[row] = sL[row] * alpha + t;
              sM[row] = m_newv[a][m];
            }
        }
        // the end-of-stage barrier below publishes sP / sAlpha to all warps
      }
    } else {
      // ---- O = alpha O + P[:, chunk] V[chunk, :] (this warp: 32 rows x 64 dims)
      const int vc = ph - 4;
      if (vc == 0) {
        // Rescale O by alpha = exp2(m_old - m_new). Once a row's max has
        // settled (most prefix tiles at long KV) alpha is exactly 1: skip
        // the 64 multiplies when that holds for the whole warp.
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
              for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                  for (int e = 0; e < 2; ++e)
                    O[a][j][2 * (2 * n + m) + e] *= al[a][m];
        }
      }
#pragma unroll
      for (int kk = 0; kk < VK / 8; ++kk) {
        uint4 A[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const int row = wr * 32 + (qr + 2 * a) * 8 + qi;
          A[a] = *reinterpret_cast<const uint4*>(sP + row * LDP + vc * VK + kk * 8);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int key = kk * 8 + h * 4 + lane % 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int d = wc * 64 + (qc + 2 * j) * 8 + 4 * hi;
            const uint2 B = *reinterpret_cast<const uint2*>(slot + key * LDV + d);
#pragma unroll
            for (int a = 0; a < 2; ++a)
              mma_rr(O[a][j], h ? &A[a].z : &A[a].x, &B.x);
          }
        }
      }
    }

    if (s + 1 < n_stages) store_stage(R, s + 1, slot_of((s + 1) & 1));
    __syncthreads();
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
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            const int col = wc * 64 + (qc + 2 * j) * 8 + ccol + 4 * n;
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
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const int col = wc * 64 + (qc + 2 * j) * 8 + ccol + 4 * n;
          const int base = 2 * (2 * n + m);
          *reinterpret_cast<__half2*>(dst + col) =
              __floats2half2_rn(O[a][j][base] * inv, O[a][j][base + 1] * inv);
        }
    }
}

}  // namespace tetnic_attn_v2
