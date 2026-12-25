// Prefill attention on Volta tensor cores (WMMA), tetnic's own kernel.
// Design: progress-reports/2026-10-02-prefill-attention-kernel-design.md
//
// Intent: out = softmax(scale * Q K^T + causal mask) V for one request,
//   q [Lq, Hq, D], k/v [Lk, Hkv, D], out [Lq, Hq, D], fp16, D = 256,
//   G = Hq / Hkv query heads per KV head (any G: TP-generic),
//   causal bottom-right: query token t sees keys [0, Lk - Lq + t].
// Numerics (FA2 class): fp32 logits, fp32 running max/sum, fp32 output
// accumulator; P and the output are rounded to fp16 once.
//
// v0 layout (correctness first; speed is the next step):
// - GQA packing: the rows of a tile are (token, head-in-group) pairs,
//   p = t * G + g, so one K/V tile serves all G heads of its KV head.
// - One CTA owns BR = 64 packed rows and all D = 256 output columns, so
//   Q K^T is computed once (Split-D computes it twice, once per D half).
// - Per KV tile of BC keys: each warp computes one 16x16 block of
//   S = Q K^T into shared memory; the online softmax runs on whole rows
//   (4 lanes per row) and writes P (fp16) and the per-row rescale alpha;
//   then each warp updates its 32-column slice of O (all 64 rows) with
//   O = alpha O + P V. 8 warps: the v0 profile (4 warps) showed the
//   schedulers idle 74% of cycles with one warp each.
// - O lives in WMMA accumulator fragments. Their element-to-row mapping is
//   not documented, so it is learned once per kernel by loading a matrix of
//   row indices into an accumulator fragment ("row map").
// - Only KV tiles that cross a row's causal limit apply the mask.
// - No global workspace: everything is shared memory and registers.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>

#include "prefill_attn_v2.cuh"
#include "prefill_attn_v3.cuh"

namespace {

using namespace nvcuda;

constexpr int D = 256;
constexpr int BR = 64;            // packed rows per CTA
constexpr int BC = 32;            // keys per KV tile
constexpr int NWARPS = 8;
constexpr int NTHREADS = NWARPS * 32;
constexpr int DCOLS = D / NWARPS;  // O columns per warp in the PV step
// Row strides are padded so consecutive rows of a 16x16 WMMA tile start on
// different shared-memory banks (8 or 16 banks apart): the v1 profile showed
// 36% of shared loads replayed for bank conflicts with 4-bank offsets.
constexpr int LDH = D + 16;        // fp16 row stride for Q/K/V tiles (8 banks)
constexpr int LDS = BC + 16;       // fp32 row stride for S (16 banks)
constexpr int LDP = BC + 16;       // fp16 row stride for P (24 banks)
constexpr int LDO = D + 16;        // fp32 row stride for output staging

constexpr int SQ_BYTES = BR * LDH * 2;
constexpr int SK_BYTES = BC * LDH * 2;
constexpr int SV_BYTES = BC * LDH * 2;
constexpr int SS_BYTES = BR * LDS * 4;
constexpr int SP_BYTES = BR * LDP * 2;
constexpr int STAT_BYTES = 3 * BR * 4;  // m, l, alpha
constexpr int SMEM_BYTES =
    SQ_BYTES + SK_BYTES + SV_BYTES + SS_BYTES + SP_BYTES + STAT_BYTES;
static_assert(16 * LDO * 4 <= SK_BYTES + SV_BYTES,
              "output staging reuses the K/V tiles");
static_assert(16 * 16 * 4 <= SS_BYTES, "row map reuses S");

using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>;
using FragBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>;
using FragBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>;
using FragC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// Copy rows [row0, row0 + nrows) of a [*, H, D] fp16 tensor (head h) into a
// shared tile; rows outside [0, limit) become zero (keeps P V finite).
__device__ __forceinline__ void load_kv_tile(__half* dst, const __half* src,
                                             int64_t row0, int nrows,
                                             int64_t limit, int H, int h) {
  constexpr int VEC = 8;  // halves per uint4
  for (int i = threadIdx.x; i < nrows * (D / VEC); i += NTHREADS) {
    const int r = i / (D / VEC);
    const int c = (i % (D / VEC)) * VEC;
    const int64_t row = row0 + r;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (row < limit) {
      val = *reinterpret_cast<const uint4*>(src + (row * H + h) * D + c);
    }
    *reinterpret_cast<uint4*>(dst + r * LDH + c) = val;
  }
}

__global__ void __launch_bounds__(NTHREADS)
    prefill_attn_kernel(const __half* __restrict__ q,
                        const __half* __restrict__ k,
                        const __half* __restrict__ v, __half* __restrict__ out,
                        int Lq, int Lk, int Hq, int Hkv, float scale_log2,
                        bool causal) {
  extern __shared__ __align__(16) unsigned char smem[];
  __half* sQ = reinterpret_cast<__half*>(smem);
  __half* sK = reinterpret_cast<__half*>(smem + SQ_BYTES);
  __half* sV = reinterpret_cast<__half*>(smem + SQ_BYTES + SK_BYTES);
  float* sS = reinterpret_cast<float*>(smem + SQ_BYTES + SK_BYTES + SV_BYTES);
  __half* sP = reinterpret_cast<__half*>(smem + SQ_BYTES + SK_BYTES +
                                         SV_BYTES + SS_BYTES);
  float* sM = reinterpret_cast<float*>(smem + SQ_BYTES + SK_BYTES + SV_BYTES +
                                       SS_BYTES + SP_BYTES);
  float* sL = sM + BR;
  float* sAlpha = sL + BR;
  float* sOut = reinterpret_cast<float*>(sK);  // staging at the end

  const int G = Hq / Hkv;
  const int kvh = blockIdx.y;
  const int64_t packed_rows = (int64_t)Lq * G;
  // Heaviest tiles (latest tokens) first.
  const int tile = gridDim.x - 1 - blockIdx.x;
  const int64_t p0 = (int64_t)tile * BR;
  const int warp = threadIdx.x / 32;
  const int64_t diag = (int64_t)Lk - Lq;  // causal offset

  // Q tile: packed row p -> token p / G, head kvh * G + p % G.
  for (int i = threadIdx.x; i < BR * (D / 8); i += NTHREADS) {
    const int r = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    const int64_t p = p0 + r;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (p < packed_rows) {
      const int64_t t = p / G;
      const int h = kvh * G + (int)(p % G);
      val = *reinterpret_cast<const uint4*>(q + (t * Hq + h) * D + c);
    }
    *reinterpret_cast<uint4*>(sQ + r * LDH + c) = val;
  }
  if (threadIdx.x < BR) {
    sM[threadIdx.x] = -INFINITY;
    sL[threadIdx.x] = 0.f;
  }
  // Row map: which tile row each accumulator element belongs to.
  for (int i = threadIdx.x; i < 256; i += NTHREADS) sS[i] = (float)(i / 16);
  __syncthreads();
  FragC rowmap;
  wmma::load_matrix_sync(rowmap, sS, 16, wmma::mem_row_major);

  // Causal limits: the last key a row may see. Rows past the end see none.
  const int64_t p_last = min(p0 + BR, packed_rows) - 1;
  const int64_t first_row_limit = causal ? diag + p0 / G : (int64_t)Lk - 1;
  const int64_t last_row_limit = causal ? diag + p_last / G : (int64_t)Lk - 1;
  const int64_t kv_end = min((int64_t)Lk, last_row_limit + 1);

  FragC acc[BR / 16][DCOLS / 16];
#pragma unroll
  for (int rb = 0; rb < BR / 16; ++rb)
#pragma unroll
    for (int cb = 0; cb < DCOLS / 16; ++cb) wmma::fill_fragment(acc[rb][cb], 0.f);

  for (int64_t j0 = 0; j0 < kv_end; j0 += BC) {
    __syncthreads();  // previous tile's K/V/P fully consumed
    load_kv_tile(sK, k, j0, BC, Lk, Hkv, kvh);
    load_kv_tile(sV, v, j0, BC, Lk, Hkv, kvh);
    __syncthreads();

    // S block (rows 16 * (warp / NB), keys 16 * (warp % NB)) = Q K^T.
    static_assert((BR / 16) * (BC / 16) == NWARPS, "one S block per warp");
    {
      constexpr int NB = BC / 16;
      const int rs = warp / NB, nb = warp % NB;
      FragC s;
      wmma::fill_fragment(s, 0.f);
#pragma unroll 4
      for (int d0 = 0; d0 < D; d0 += 16) {
        FragA a;
        FragBc b;
        wmma::load_matrix_sync(a, sQ + rs * 16 * LDH + d0, LDH);
        wmma::load_matrix_sync(b, sK + nb * 16 * LDH + d0, LDH);
        wmma::mma_sync(s, a, b, s);
      }
      wmma::store_matrix_sync(sS + rs * 16 * LDS + nb * 16, s, LDS,
                              wmma::mem_row_major);
    }
    __syncthreads();  // rows span warps

    // Online softmax: LPR lanes per row, BC / LPR columns each.
    {
      constexpr int LPR = NTHREADS / BR;
      static_assert(LPR == 4, "shuffle reduction below assumes 4 lanes/row");
      const int r = threadIdx.x / LPR;
      const int c0 = (threadIdx.x % LPR) * (BC / LPR);
      const int64_t p = p0 + r;
      int64_t limit;
      if (p >= packed_rows) {
        limit = -1;
      } else {
        limit = causal ? diag + p / G : (int64_t)Lk - 1;
      }
      const bool need_mask = j0 + BC - 1 > first_row_limit || p >= packed_rows;
      float x[BC / LPR];
      float mx = -INFINITY;
#pragma unroll
      for (int c = 0; c < BC / LPR; ++c) {
        float s = sS[r * LDS + c0 + c] * scale_log2;
        if (need_mask && j0 + c0 + c > limit) s = -INFINITY;
        x[c] = s;
        mx = fmaxf(mx, s);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      const float m_old = sM[r];
      const float m_new = fmaxf(m_old, mx);
      const float m_use = m_new == -INFINITY ? 0.f : m_new;
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < BC / LPR; ++c) {
        const float e = exp2f(x[c] - m_use);
        sum += e;
        sP[r * LDP + c0 + c] = __float2half(e);
      }
      sum += __shfl_xor_sync(0xffffffff, sum, 1);
      sum += __shfl_xor_sync(0xffffffff, sum, 2);
      if (threadIdx.x % LPR == 0) {
        const float alpha = exp2f(m_old - m_use);  // m_old = -inf -> 0
        sAlpha[r] = alpha;
        sL[r] = sL[r] * alpha + sum;
        sM[r] = m_new;
      }
    }
    __syncthreads();  // all rows' P and alpha ready

    // O[:, DCOLS warp : DCOLS (warp + 1)] = alpha * O + P V.
#pragma unroll
    for (int rb = 0; rb < BR / 16; ++rb) {
      float al[FragC::num_elements];
#pragma unroll
      for (int e = 0; e < FragC::num_elements; ++e)
        al[e] = sAlpha[rb * 16 + (int)rowmap.x[e]];
#pragma unroll
      for (int cb = 0; cb < DCOLS / 16; ++cb) {
#pragma unroll
        for (int e = 0; e < FragC::num_elements; ++e) acc[rb][cb].x[e] *= al[e];
      }
    }
    // P fragments stay in registers across the V columns: each V fragment
    // is loaded from shared memory once per k step (not once per row block).
#pragma unroll
    for (int k0 = 0; k0 < BC; k0 += 16) {
      FragA a[BR / 16];
#pragma unroll
      for (int rb = 0; rb < BR / 16; ++rb)
        wmma::load_matrix_sync(a[rb], sP + rb * 16 * LDP + k0, LDP);
#pragma unroll
      for (int cb = 0; cb < DCOLS / 16; ++cb) {
        FragBr b;
        wmma::load_matrix_sync(b, sV + k0 * LDH + warp * DCOLS + cb * 16, LDH);
#pragma unroll
        for (int rb = 0; rb < BR / 16; ++rb)
          wmma::mma_sync(acc[rb][cb], a[rb], b, acc[rb][cb]);
      }
    }
  }

  // Epilogue: O / l, fp16, 16 rows at a time through shared memory.
#pragma unroll
  for (int rb = 0; rb < BR / 16; ++rb) {
    __syncthreads();
#pragma unroll
    for (int cb = 0; cb < DCOLS / 16; ++cb)
      wmma::store_matrix_sync(sOut + warp * DCOLS + cb * 16, acc[rb][cb], LDO,
                              wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * (D / 2); i += NTHREADS) {
      const int r = i / (D / 2);
      const int c = (i % (D / 2)) * 2;
      const int64_t p = p0 + rb * 16 + r;
      if (p >= packed_rows) continue;
      const float l = sL[rb * 16 + r];
      const float inv = l > 0.f ? 1.f / l : 0.f;
      const int64_t t = p / G;
      const int h = kvh * G + (int)(p % G);
      const __half2 val = __floats2half2_rn(sOut[r * LDO + c] * inv,
                                            sOut[r * LDO + c + 1] * inv);
      *reinterpret_cast<__half2*>(out + (t * Hq + h) * D + c) = val;
    }
  }
}

void prefill_attn_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                      torch::Tensor out, double scale, bool causal) {
  // Accept [Lq, H, D] or [1, Lq, H, D].
  auto squeeze = [](torch::Tensor t) {
    if (t.dim() == 4) {
      TORCH_CHECK(t.size(0) == 1, "batch must be 1");
      return t.select(0, 0);
    }
    return t;
  };
  q = squeeze(q);
  k = squeeze(k);
  v = squeeze(v);
  auto o = squeeze(out);
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && o.dim() == 3);
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf && o.scalar_type() == at::kHalf,
              "q, k, v, out must be fp16");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  o.is_contiguous(),
              "q, k, v, out must be contiguous");
  TORCH_CHECK(q.size(2) == D && k.size(2) == D && v.size(2) == D,
              "head dim must be 256");
  const int Lq = q.size(0), Hq = q.size(1);
  const int Lk = k.size(0), Hkv = k.size(1);
  TORCH_CHECK(v.size(0) == Lk && v.size(1) == Hkv && o.size(0) == Lq &&
              o.size(1) == Hq);
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(!causal || Lk >= Lq, "causal needs Lk >= Lq");
  if (Lq == 0) return;
  const at::cuda::CUDAGuard guard(q.device());
  static bool attr_set[64] = {};
  const int dev = q.get_device();
  if (!attr_set[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        prefill_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        SMEM_BYTES));
    attr_set[dev] = true;
  }
  const int64_t packed_rows = (int64_t)Lq * (Hq / Hkv);
  const dim3 grid((unsigned)((packed_rows + BR - 1) / BR), Hkv);
  prefill_attn_kernel<<<grid, NTHREADS, SMEM_BYTES,
                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      reinterpret_cast<__half*>(o.data_ptr()), Lq, Lk, Hq, Hkv,
      (float)(scale * 1.4426950408889634), causal);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// v2 entry. Plain call: kv_offset 0, lk_total = Lk (or -1), no state.
// Segmented call (bounded FP8 bridge): k/v = keys [kv_offset, kv_offset+Lk)
// of lk_total; state tensors fp32 m/l [Lq, Hq], o [Lq, Hq, D].
// v3 (2026-11-09) shares this entry: same arguments, same SegArgs, bitwise-equal output (prefill_attn_v3.cuh).
void prefill_attn_seg_impl(bool use_v3, torch::Tensor q, torch::Tensor k, torch::Tensor v,
                           torch::Tensor out, double scale, bool causal,
                           int64_t kv_offset, int64_t lk_total,
                           c10::optional<torch::Tensor> st_m,
                           c10::optional<torch::Tensor> st_l,
                           c10::optional<torch::Tensor> st_o, bool first,
                           bool last) {
  auto squeeze = [](torch::Tensor t) {
    if (t.dim() == 4) {
      TORCH_CHECK(t.size(0) == 1, "batch must be 1");
      return t.select(0, 0);
    }
    return t;
  };
  q = squeeze(q);
  k = squeeze(k);
  v = squeeze(v);
  auto o = squeeze(out);
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && o.dim() == 3);
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf && o.scalar_type() == at::kHalf,
              "q, k, v, out must be fp16");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  o.is_contiguous(),
              "q, k, v, out must be contiguous");
  const int64_t D = q.size(2);
  TORCH_CHECK(k.size(2) == D && v.size(2) == D && (D == 256 || (use_v3 && D == 128)),
              "head dim must be 256 (v3: or 128)");
  const int Lq = q.size(0), Hq = q.size(1);
  const int Lk = k.size(0), Hkv = k.size(1);
  if (lk_total < 0) lk_total = Lk;
  TORCH_CHECK(v.size(0) == Lk && v.size(1) == Hkv && o.size(0) == Lq &&
              o.size(1) == Hq);
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(kv_offset >= 0 && kv_offset + Lk <= lk_total,
              "segment outside the context");
  TORCH_CHECK(!causal || lk_total >= Lq, "causal needs Lk >= Lq");
  TORCH_CHECK((int64_t)Hkv * D * 128 < (1LL << 31), "row stride too large");
  const bool segmented = !(first && last);
  tetnic_attn_v2::SegArgs seg{kv_offset, lk_total, nullptr, nullptr, nullptr,
                              first ? 1 : 0, last ? 1 : 0};
  if (segmented) {
    TORCH_CHECK(st_m.has_value() && st_l.has_value() && st_o.has_value(),
                "segmented call needs state tensors");
    for (auto* t : {&*st_m, &*st_l, &*st_o}) {
      TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous() &&
                      t->device() == q.device(),
                  "state must be contiguous fp32 on the query device");
    }
    TORCH_CHECK(st_m->numel() == (int64_t)Lq * Hq &&
                    st_l->numel() == (int64_t)Lq * Hq &&
                    st_o->numel() == (int64_t)Lq * Hq * D,
                "state shapes: m/l [Lq, Hq], o [Lq, Hq, D]");
    seg.st_m = st_m->data_ptr<float>();
    seg.st_l = st_l->data_ptr<float>();
    seg.st_o = st_o->data_ptr<float>();
  }
  if (Lq == 0) return;
  const at::cuda::CUDAGuard guard(q.device());
  using L256 = tetnic_attn_v3::Layout<256>;
  using L128 = tetnic_attn_v3::Layout<128>;
  static_assert(L256::SMEM_BYTES == tetnic_attn_v2::SMEM_BYTES &&
                    tetnic_attn_v3::BR == tetnic_attn_v2::BR &&
                    tetnic_attn_v3::NTHREADS == tetnic_attn_v2::NTHREADS,
                "v3 keeps v2's launch shape");
  auto* kernel = !use_v3    ? tetnic_attn_v2::prefill_attn_v2_kernel
                 : D == 256 ? tetnic_attn_v3::prefill_attn_v3_kernel<256>
                            : tetnic_attn_v3::prefill_attn_v3_kernel<128>;
  const int smem = D == 256 ? L256::SMEM_BYTES : L128::SMEM_BYTES;
  static bool attr_set[3][64] = {};
  const int dev = q.get_device(), which = !use_v3 ? 0 : D == 256 ? 1 : 2;
  if (!attr_set[which][dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr_set[which][dev] = true;
  }
  const int64_t packed_rows = (int64_t)Lq * (Hq / Hkv);
  const dim3 grid(
      (unsigned)((packed_rows + tetnic_attn_v2::BR - 1) / tetnic_attn_v2::BR),
      Hkv);
  kernel<<<grid, tetnic_attn_v2::NTHREADS, smem,
           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      reinterpret_cast<__half*>(o.data_ptr()), Lq, Lk, Hq, Hkv,
      (float)(scale * 1.4426950408889634), causal, seg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_attn_v2_seg(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor out, double scale, bool causal,
                         int64_t kv_offset, int64_t lk_total,
                         c10::optional<torch::Tensor> st_m,
                         c10::optional<torch::Tensor> st_l,
                         c10::optional<torch::Tensor> st_o, bool first, bool last) {
  prefill_attn_seg_impl(false, q, k, v, out, scale, causal, kv_offset, lk_total, st_m, st_l, st_o,
                        first, last);
}

void prefill_attn_v3_seg(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor out, double scale, bool causal,
                         int64_t kv_offset, int64_t lk_total,
                         c10::optional<torch::Tensor> st_m,
                         c10::optional<torch::Tensor> st_l,
                         c10::optional<torch::Tensor> st_o, bool first, bool last) {
  prefill_attn_seg_impl(true, q, k, v, out, scale, causal, kv_offset, lk_total, st_m, st_l, st_o,
                        first, last);
}

void prefill_attn_v2_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor out, double scale, bool causal) {
  prefill_attn_v2_seg(q, k, v, out, scale, causal, 0, -1, c10::nullopt,
                      c10::nullopt, c10::nullopt, true, true);
}

void prefill_attn_v3_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor out, double scale, bool causal) {
  prefill_attn_v3_seg(q, k, v, out, scale, causal, 0, -1, c10::nullopt,
                      c10::nullopt, c10::nullopt, true, true);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill_attn_fwd", &prefill_attn_fwd,
        "tetnic prefill attention on sm_70 tensor cores (D=256, any GQA), v1 WMMA");
  m.def("prefill_attn_v2_fwd", &prefill_attn_v2_fwd,
        "tetnic prefill attention on sm_70, v2 (mma.m8n8k4, register blocking)");
  m.def("prefill_attn_v3_fwd", &prefill_attn_v3_fwd,
        "tetnic prefill attention on sm_70, v3 (v2 with unrolled tile phases; bitwise equal to v2)");
  m.attr("v3_head_dims") = py::make_tuple(128, 256);
  m.def("prefill_attn_v3_seg", &prefill_attn_v3_seg,
        "v3 over one KV segment with fp32 (m, l, O) state in/out (bounded bridge)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("scale"), py::arg("causal"), py::arg("kv_offset"),
        py::arg("lk_total"), py::arg("st_m"), py::arg("st_l"), py::arg("st_o"),
        py::arg("first"), py::arg("last"));
  m.def("prefill_attn_v2_seg", &prefill_attn_v2_seg,
        "v2 over one KV segment with fp32 (m, l, O) state in/out (bounded bridge)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("scale"), py::arg("causal"), py::arg("kv_offset"),
        py::arg("lk_total"), py::arg("st_m"), py::arg("st_l"), py::arg("st_o"),
        py::arg("first"), py::arg("last"));
}
