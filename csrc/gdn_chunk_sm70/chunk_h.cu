// GDN chunked prefill, state-passing step, on Volta tensor cores (WMMA).
// tetnic P1 (progress-reports/2026-09-27-profile-decode-prefill.md).
//
// From: vllm/third_party/flash_linear_attention/ops/chunk_delta_h.py
//       chunk_gated_delta_rule_fwd_kernel_h_blockdim64 (intent, not a
//       translation; the Triton kernel stays the oracle and the fallback).
//
// Why: Triton 3.x emits no tensor-core code on sm_70, so the Triton kernel's
// two matmuls per chunk run as scalar FMAs, and its grid gives a
// single-request prefill only 24-48 blocks on 80 SMs. In the 27.5k-token
// prefill profile this one kernel was 24.6% of prefill GPU time.
//
// Intent (per sequence n, value head h, 64-token chunk t, state S [V, K]):
//   h_out[t]  = S                                   (fp16, state entering t)
//   b_v       = u_t - w_t @ S^T                     (w, S in fp16, fp32 acc)
//   v_new_t   = b_v                                 (fp16, before gating)
//   b_v[i]   *= exp(g_last - g_i)  (rows past the sequence end: 0)
//   S         = S * exp(g_last) + (fp16(b_v)^T @ k_t)^T
//   ht        = S after the last chunk              (fp32)
// with g the per-token cumulative gate (fp32), g_last its value at the
// chunk's last valid token. K = 128 (Qwen3.x GDN), V a multiple of 16.
//
// Layout: one block per (16-column slice of V, sequence x head). 4 warps;
// each warp owns a 16-row stripe of the chunk for w @ S^T and two 16x16
// tiles of the state for the k update. S lives in shared memory in fp32.
// Accumulation order differs from the Triton kernel (tensor-core tiles), so
// results match it to fp32 rounding, not bitwise.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace {

using namespace nvcuda;

constexpr int BT = 64;   // chunk length (FLA chunk size)
constexpr int KD = 128;  // key head dim
constexpr int BV = 16;   // value columns per block
constexpr int NWARPS = 4;
constexpr int NTHREADS = NWARPS * 32;

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }

template <typename StateT>
__global__ void __launch_bounds__(NTHREADS)
    chunk_h_kernel(const __half* __restrict__ k, const __half* __restrict__ w,
                   const __half* __restrict__ u, const float* __restrict__ g,
                   __half* __restrict__ h_out, __half* __restrict__ v_new,
                   const StateT* __restrict__ h0, float* __restrict__ ht,
                   const int32_t* __restrict__ cu_seqlens,
                   const int32_t* __restrict__ chunk_offsets, int T_fixed,
                   int H, int Hg, int V) {
  __shared__ __align__(32) float sh_h[BV][KD];       // state slice, fp32
  __shared__ __align__(32) __half sh_hh[BV][KD];   // state slice, fp16
  __shared__ __align__(32) __half sh_tile[BT][KD]; // w_t, then k_t
  __shared__ __align__(32) float sh_acc[BT][BV];   // w_t @ S^T
  __shared__ __align__(32) __half sh_vh[BT][BV];   // gated b_v, fp16
  __shared__ float sh_g[BT];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh % H;
  const int v0 = i_v * BV;

  int64_t bos, T, boh;
  if (cu_seqlens != nullptr) {
    bos = cu_seqlens[i_n];
    T = cu_seqlens[i_n + 1] - bos;
    boh = chunk_offsets[i_n];
  } else {
    bos = (int64_t)i_n * T_fixed;
    T = T_fixed;
    boh = (int64_t)i_n * ((T_fixed + BT - 1) / BT);
  }
  const int64_t NT = (T + BT - 1) / BT;

  const int64_t stride_k = (int64_t)Hg * KD;
  const int64_t stride_w = (int64_t)H * KD;
  const int64_t stride_v = (int64_t)H * V;
  const int64_t stride_h = (int64_t)H * V * KD;
  const __half* k_base = k + (bos * Hg + i_h / (H / Hg)) * KD;
  const __half* w_base = w + (bos * H + i_h) * KD;
  const __half* u_base = u + (bos * H + i_h) * V + v0;
  __half* vn_base = v_new ? v_new + (bos * H + i_h) * V + v0 : nullptr;
  __half* h_base = h_out + (boh * H + i_h) * V * KD + (int64_t)v0 * KD;
  const float* g_base = g + bos * H + i_h;

  // Initial state.
  for (int e = tid; e < BV * KD; e += NTHREADS) {
    const int r = e / KD, c = e % KD;
    sh_h[r][c] = h0 ? to_f(h0[(int64_t)i_nh * V * KD + (int64_t)(v0 + r) * KD + c])
                    : 0.f;
  }
  __syncthreads();

  for (int64_t t = 0; t < NT; ++t) {
    const int64_t row0 = t * BT;
    const int valid_rows = (int)min((int64_t)BT, T - row0);

    // 1. Store the state entering this chunk; fp16 copy for the matmul.
    for (int e = tid; e < BV * KD; e += NTHREADS) {
      const int r = e / KD, c = e % KD;
      const __half hv = __float2half(sh_h[r][c]);
      sh_hh[r][c] = hv;
      h_base[t * stride_h + (int64_t)r * KD + c] = hv;
    }
    // 2. w_t -> shared (rows past the end are zero), gates.
    for (int e = tid; e < BT * (KD / 8); e += NTHREADS) {
      const int r = e / (KD / 8), c8 = e % (KD / 8);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (r < valid_rows)
        val = *reinterpret_cast<const uint4*>(w_base + (row0 + r) * stride_w + c8 * 8);
      *reinterpret_cast<uint4*>(&sh_tile[r][c8 * 8]) = val;
    }
    if (tid < BT) sh_g[tid] = tid < valid_rows ? g_base[(row0 + tid) * H] : 0.f;
    __syncthreads();

    // 3. acc = w_t @ S^T  (64x128 @ 128x16), one 16-row stripe per warp.
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
      wmma::fill_fragment(c, 0.f);
      for (int kk = 0; kk < KD / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, &sh_tile[warp * 16][kk * 16], KD);
        wmma::load_matrix_sync(b, &sh_hh[0][kk * 16], KD);
        wmma::mma_sync(c, a, b, c);
      }
      wmma::store_matrix_sync(&sh_acc[warp * 16][0], c, BV, wmma::mem_row_major);
    }
    __syncthreads();

    // 4. b_v = u - acc; store v_new; gate; decay the state; k_t -> shared.
    const float g_last = sh_g[valid_rows - 1];
    for (int e = tid; e < BT * BV; e += NTHREADS) {
      const int r = e / BV, j = e % BV;
      float bv = 0.f;
      if (r < valid_rows) {
        bv = __half2float(u_base[(row0 + r) * stride_v + j]) - sh_acc[r][j];
        if (vn_base) vn_base[(row0 + r) * stride_v + j] = __float2half(bv);
        bv *= __expf(g_last - sh_g[r]);
      }
      sh_vh[r][j] = __float2half(bv);
    }
    const float decay = __expf(g_last);
    for (int e = tid; e < BV * KD; e += NTHREADS) sh_h[e / KD][e % KD] *= decay;
    for (int e = tid; e < BT * (KD / 8); e += NTHREADS) {
      const int r = e / (KD / 8), c8 = e % (KD / 8);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (r < valid_rows)
        val = *reinterpret_cast<const uint4*>(k_base + (row0 + r) * stride_k + c8 * 8);
      *reinterpret_cast<uint4*>(&sh_tile[r][c8 * 8]) = val;
    }
    __syncthreads();

    // 5. S += (b_v^T @ k_t): 16x64 @ 64x128, two 16x16 state tiles per warp.
    for (int n = warp * 2; n < warp * 2 + 2; ++n) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
      wmma::load_matrix_sync(c, &sh_h[0][n * 16], KD, wmma::mem_row_major);
      for (int kk = 0; kk < BT / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(a, &sh_vh[kk * 16][0], BV);
        wmma::load_matrix_sync(b, &sh_tile[kk * 16][n * 16], KD);
        wmma::mma_sync(c, a, b, c);
      }
      wmma::store_matrix_sync(&sh_h[0][n * 16], c, KD, wmma::mem_row_major);
    }
    __syncthreads();
  }

  if (ht) {
    for (int e = tid; e < BV * KD; e += NTHREADS) {
      const int r = e / KD, c = e % KD;
      ht[(int64_t)i_nh * V * KD + (int64_t)(v0 + r) * KD + c] = sh_h[r][c];
    }
  }
}

// v2 (2026-11-08): same math and accumulation order as chunk_h_kernel
// (bitwise equal), ~18 KB shared instead of ~34 KB so five blocks fit per SM.
// v1 ran 2 blocks/SM: a one-request prefill at 48 heads x 8 slices = 384
// long-lived blocks took 3 waves (time steps at 160 and 320 blocks).
//   - the fp32 state slice stays in registers: warp w owns state tiles w and
//     w + 4 as WMMA accumulators (fp32 store/load was lossless, so the sums
//     are the same);
//   - w_t and k_t stream through a 64x64 tile in two column halves.
// VLLM_SM70_GDN_CHUNK_H_V2=1 selects it (default 0).
constexpr int HK = KD / 2;  // tile column half

template <typename StateT>
__global__ void __launch_bounds__(NTHREADS, 5)
    chunk_h_kernel_v2(const __half* __restrict__ k, const __half* __restrict__ w,
                      const __half* __restrict__ u, const float* __restrict__ g,
                      __half* __restrict__ h_out, __half* __restrict__ v_new,
                      const StateT* __restrict__ h0, float* __restrict__ ht,
                      const int32_t* __restrict__ cu_seqlens,
                      const int32_t* __restrict__ chunk_offsets, int T_fixed,
                      int H, int Hg, int V) {
  __shared__ __align__(32) __half sh_hh[BV][KD];   // state slice, fp16
  __shared__ __align__(32) __half sh_tile[BT][HK]; // half of w_t or k_t
  __shared__ __align__(32) float sh_acc[BT][BV];   // w_t @ S^T; per-warp scratch
  __shared__ __align__(32) __half sh_vh[BT][BV];   // gated b_v, fp16
  __shared__ float sh_g[BT];

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh % H;
  const int v0 = i_v * BV;

  int64_t bos, T, boh;
  if (cu_seqlens != nullptr) {
    bos = cu_seqlens[i_n];
    T = cu_seqlens[i_n + 1] - bos;
    boh = chunk_offsets[i_n];
  } else {
    bos = (int64_t)i_n * T_fixed;
    T = T_fixed;
    boh = (int64_t)i_n * ((T_fixed + BT - 1) / BT);
  }
  const int64_t NT = (T + BT - 1) / BT;

  const int64_t stride_k = (int64_t)Hg * KD;
  const int64_t stride_w = (int64_t)H * KD;
  const int64_t stride_v = (int64_t)H * V;
  const int64_t stride_h = (int64_t)H * V * KD;
  const __half* k_base = k + (bos * Hg + i_h / (H / Hg)) * KD;
  const __half* w_base = w + (bos * H + i_h) * KD;
  const __half* u_base = u + (bos * H + i_h) * V + v0;
  __half* vn_base = v_new ? v_new + (bos * H + i_h) * V + v0 : nullptr;
  __half* h_base = h_out + (boh * H + i_h) * V * KD + (int64_t)v0 * KD;
  const float* g_base = g + bos * H + i_h;

  float* scratch = &sh_acc[warp * 16][0];  // 16x16 fp32, ld 16
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> st[2];

  // Initial state: tile n = warp + 4 * i covers columns n * 16 .. + 15.
  for (int i = 0; i < 2; ++i) {
    const int n = warp + 4 * i;
    for (int e = lane; e < 256; e += 32) {
      const int r = e / 16, c = e % 16;
      scratch[e] = h0 ? to_f(h0[(int64_t)i_nh * V * KD + (int64_t)(v0 + r) * KD + n * 16 + c])
                      : 0.f;
    }
    __syncwarp();
    wmma::load_matrix_sync(st[i], scratch, 16, wmma::mem_row_major);
    __syncwarp();
  }

  auto load_half = [&](const __half* base, int64_t stride, int col0, int valid_rows,
                       int64_t row0) {
    for (int e = tid; e < BT * (HK / 8); e += NTHREADS) {
      const int r = e / (HK / 8), c8 = e % (HK / 8);
      uint4 val = make_uint4(0, 0, 0, 0);
      if (r < valid_rows)
        val = *reinterpret_cast<const uint4*>(base + (row0 + r) * stride + col0 + c8 * 8);
      *reinterpret_cast<uint4*>(&sh_tile[r][c8 * 8]) = val;
    }
  };

  for (int64_t t = 0; t < NT; ++t) {
    const int64_t row0 = t * BT;
    const int valid_rows = (int)min((int64_t)BT, T - row0);

    // 1. State entering this chunk -> fp16 copy (shared) and h_out (global).
    for (int i = 0; i < 2; ++i) {
      const int n = warp + 4 * i;
      wmma::store_matrix_sync(scratch, st[i], 16, wmma::mem_row_major);
      __syncwarp();
      for (int e = lane; e < 256; e += 32) {
        const int r = e / 16, c = e % 16;
        const __half hv = __float2half(scratch[e]);
        sh_hh[r][n * 16 + c] = hv;
        h_base[t * stride_h + (int64_t)r * KD + n * 16 + c] = hv;
      }
      __syncwarp();
    }
    if (tid < BT) sh_g[tid] = tid < valid_rows ? g_base[(row0 + tid) * H] : 0.f;

    // 2-3. acc = w_t @ S^T over two K halves (same kk order as v1).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    for (int half = 0; half < 2; ++half) {
      load_half(w_base, stride_w, half * HK, valid_rows, row0);
      __syncthreads();
      for (int kk = 0; kk < HK / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, &sh_tile[warp * 16][kk * 16], HK);
        wmma::load_matrix_sync(b, &sh_hh[0][half * HK + kk * 16], KD);
        wmma::mma_sync(c, a, b, c);
      }
      __syncthreads();
    }
    wmma::store_matrix_sync(&sh_acc[warp * 16][0], c, BV, wmma::mem_row_major);
    __syncthreads();

    // 4. b_v = u - acc; store v_new; gate; decay the state.
    const float g_last = sh_g[valid_rows - 1];
    for (int e = tid; e < BT * BV; e += NTHREADS) {
      const int r = e / BV, j = e % BV;
      float bv = 0.f;
      if (r < valid_rows) {
        bv = __half2float(u_base[(row0 + r) * stride_v + j]) - sh_acc[r][j];
        if (vn_base) vn_base[(row0 + r) * stride_v + j] = __float2half(bv);
        bv *= __expf(g_last - sh_g[r]);
      }
      sh_vh[r][j] = __float2half(bv);
    }
    const float decay = __expf(g_last);
    for (int i = 0; i < 2; ++i)
      for (int e = 0; e < st[i].num_elements; ++e) st[i].x[e] *= decay;

    // 5. S += b_v^T @ k_t: half 0 updates tile `warp`, half 1 tile `warp + 4`.
    for (int half = 0; half < 2; ++half) {
      load_half(k_base, stride_k, half * HK, valid_rows, row0);
      __syncthreads();
      for (int kk = 0; kk < BT / 16; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(a, &sh_vh[kk * 16][0], BV);
        wmma::load_matrix_sync(b, &sh_tile[kk * 16][warp * 16], HK);
        wmma::mma_sync(st[half], a, b, st[half]);
      }
      __syncthreads();
    }
  }

  if (ht) {
    for (int i = 0; i < 2; ++i) {
      const int n = warp + 4 * i;
      wmma::store_matrix_sync(ht + (int64_t)i_nh * V * KD + (int64_t)v0 * KD + n * 16, st[i],
                              KD, wmma::mem_row_major);
    }
  }
}

// Returns (h [B, NT, H, V, K] fp16, v_new like u or empty, ht [N, H, V, K]
// fp32 or empty). k [B, T, Hg, K], w [B, T, H, K], u [B, T, H, V] fp16;
// g [B, T, H] fp32 (cumulative gate); h0 [N, H, V, K] fp32/fp16 or empty;
// cu_seqlens / chunk_offsets int32 [N+1] / [N] or empty (fixed length).
std::vector<torch::Tensor> chunk_h_fwd(torch::Tensor k, torch::Tensor w,
                                       torch::Tensor u, torch::Tensor g,
                                       torch::Tensor h0, torch::Tensor cu_seqlens,
                                       torch::Tensor chunk_offsets, int64_t NT_total,
                                       bool save_new_value, bool output_final_state) {
  TORCH_CHECK(k.is_cuda() && w.is_cuda() && u.is_cuda() && g.is_cuda());
  TORCH_CHECK(k.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf &&
              u.scalar_type() == at::kHalf, "k, w, u must be fp16");
  TORCH_CHECK(g.scalar_type() == at::kFloat, "g must be fp32");
  TORCH_CHECK(k.is_contiguous() && w.is_contiguous() && u.is_contiguous() &&
              g.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(k.dim() == 4 && w.dim() == 4 && u.dim() == 4 && g.dim() == 3);
  const int B = k.size(0), T = k.size(1), Hg = k.size(2), K = k.size(3);
  const int H = u.size(2), V = u.size(3);
  TORCH_CHECK(K == KD, "K must be 128");
  TORCH_CHECK(V % BV == 0, "V must be a multiple of 16");
  TORCH_CHECK(H % Hg == 0, "H must be a multiple of Hg");
  const bool varlen = cu_seqlens.numel() > 0;
  TORCH_CHECK(!varlen || B == 1, "varlen needs batch size 1");
  const int N = varlen ? cu_seqlens.numel() - 1 : B;
  const at::cuda::CUDAGuard guard(k.device());
  auto h = torch::empty({B, NT_total, H, V, K}, k.options());
  auto v_new = save_new_value ? torch::empty_like(u) : torch::Tensor();
  auto ht = output_final_state
                ? torch::empty({N, H, V, K}, k.options().dtype(at::kFloat))
                : torch::Tensor();
  if (N == 0 || T == 0) return {h, v_new, ht};
  const dim3 grid(V / BV, N * H);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int32_t* cu = varlen ? cu_seqlens.data_ptr<int32_t>() : nullptr;
  const int32_t* co = varlen ? chunk_offsets.data_ptr<int32_t>() : nullptr;
  static const bool use_v2 = [] {
    const char* e = std::getenv("VLLM_SM70_GDN_CHUNK_H_V2");
    return e != nullptr && e[0] == '1';
  }();
  auto launch = [&](auto* h0p) {
    using StateT = std::remove_const_t<std::remove_pointer_t<decltype(h0p)>>;
    auto kern = use_v2 ? chunk_h_kernel_v2<StateT> : chunk_h_kernel<StateT>;
    if (use_v2) {
      static bool carve = [] {
        cudaFuncSetAttribute(chunk_h_kernel_v2<float>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(chunk_h_kernel_v2<__half>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
      }();
      (void)carve;
    }
    kern<<<grid, NTHREADS, 0, stream>>>(
        reinterpret_cast<const __half*>(k.data_ptr()),
        reinterpret_cast<const __half*>(w.data_ptr()),
        reinterpret_cast<const __half*>(u.data_ptr()), g.data_ptr<float>(),
        reinterpret_cast<__half*>(h.data_ptr()),
        save_new_value ? reinterpret_cast<__half*>(v_new.data_ptr()) : nullptr,
        h0p, output_final_state ? ht.data_ptr<float>() : nullptr, cu, co,
        varlen ? 0 : T, H, Hg, V);
  };
  if (h0.numel() == 0) {
    launch(static_cast<const float*>(nullptr));
  } else {
    TORCH_CHECK(h0.is_cuda() && h0.is_contiguous() && h0.dim() == 4 &&
                h0.size(0) == N && h0.size(1) == H && h0.size(2) == V && h0.size(3) == K,
                "h0 must be contiguous [N, H, V, K]");
    if (h0.scalar_type() == at::kFloat)
      launch(static_cast<const float*>(h0.data_ptr<float>()));
    else if (h0.scalar_type() == at::kHalf)
      launch(reinterpret_cast<const __half*>(h0.data_ptr()));
    else
      TORCH_CHECK(false, "h0 must be fp32 or fp16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {h, v_new, ht};
}


// ---------------------------------------------------------------------------
// Output step (FLA chunk_fwd_kernel_o), per chunk t, value slice, head:
//   o_t = scale * ( (q_t @ h_t^T) * exp(g)            (inter-chunk, h_t fp16)
//                 + (causal(q_t @ k_t^T * exp(g_i - g_j))) @ v_new_t )
// Chunks are independent (no recurrence). Three WMMA matmuls per block.
constexpr int OBV = 64;  // value columns per block
constexpr int O_SMEM = (BT * KD) * 2      // q tile (fp16)
                       + (BT * KD) * 2    // k tile, later A (fp16) + v tile
                       + (OBV * KD) * 2   // h slice (fp16)
                       + (BT * BT) * 4    // A (fp32)
                       + (BT * OBV) * 4   // inter-chunk o (fp32)
                       + BT * 4;          // g

// OW warps per block (template): 4 = original; 8 doubles the resident warps
// (one ~80 KB block per SM either way). Per-tile accumulation order is the
// same, so the output is bitwise equal. VLLM_SM70_GDN_CHUNK_O_WARPS=8.
template <int OW>
__global__ void __launch_bounds__(OW * 32)
    chunk_o_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                   const __half* __restrict__ v, const __half* __restrict__ h,
                   const float* __restrict__ g, __half* __restrict__ o,
                   const int32_t* __restrict__ cu_seqlens,
                   const int32_t* __restrict__ chunk_indices, float scale,
                   int T_fixed, int H, int Hg, int V) {
  extern __shared__ __align__(32) unsigned char smem[];
  __half* sQ = reinterpret_cast<__half*>(smem);
  __half* sK = sQ + BT * KD;
  __half* sH = sK + BT * KD;
  float* sA = reinterpret_cast<float*>(sH + OBV * KD);
  float* sO = sA + BT * BT;
  float* sG = sO + BT * OBV;
  __half* sAh = sK;             // reuses the k tile after A = q k^T
  __half* sV = sK + BT * BT;    // [BT][OBV], also inside the k tile

  const int tid = threadIdx.x, warp = tid / 32;
  const int i_v = blockIdx.x, i_tg = blockIdx.y, i_bh = blockIdx.z;
  const int i_b = i_bh / H, i_h = i_bh % H;
  const int v0 = i_v * OBV;
  int64_t bos, T, i_t;
  if (cu_seqlens != nullptr) {
    const int i_n = chunk_indices[2 * i_tg];
    i_t = chunk_indices[2 * i_tg + 1];
    bos = cu_seqlens[i_n];
    T = cu_seqlens[i_n + 1] - bos;
  } else {
    i_t = i_tg;
    bos = (int64_t)i_b * T_fixed;
    T = T_fixed;
  }
  const int64_t NTb = (T_fixed + BT - 1) / BT;
  const int64_t h_chunk = cu_seqlens != nullptr ? i_tg : (int64_t)i_b * NTb + i_t;
  const int64_t row0 = i_t * BT;
  const int valid = (int)min((int64_t)BT, T - row0);
  const int64_t sqk = (int64_t)Hg * KD, sv = (int64_t)H * V;
  const __half* qb = q + (bos * Hg + i_h / (H / Hg)) * KD;
  const __half* kb = k + (bos * Hg + i_h / (H / Hg)) * KD;
  const __half* vb = v + (bos * H + i_h) * V + v0;
  __half* ob = o + (bos * H + i_h) * V + v0;
  const __half* hb = h + (h_chunk * H + i_h) * (int64_t)V * KD + (int64_t)v0 * KD;
  const float* gb = g + bos * H + i_h;

  for (int e = tid; e < BT * (KD / 8); e += OW * 32) {
    const int r = e / (KD / 8), c8 = e % (KD / 8);
    uint4 qv = make_uint4(0, 0, 0, 0), kv = make_uint4(0, 0, 0, 0);
    if (r < valid) {
      qv = *reinterpret_cast<const uint4*>(qb + (row0 + r) * sqk + c8 * 8);
      kv = *reinterpret_cast<const uint4*>(kb + (row0 + r) * sqk + c8 * 8);
    }
    *reinterpret_cast<uint4*>(sQ + r * KD + c8 * 8) = qv;
    *reinterpret_cast<uint4*>(sK + r * KD + c8 * 8) = kv;
  }
  for (int e = tid; e < OBV * (KD / 8); e += OW * 32) {
    const int r = e / (KD / 8), c8 = e % (KD / 8);
    *reinterpret_cast<uint4*>(sH + r * KD + c8 * 8) =
        *reinterpret_cast<const uint4*>(hb + (int64_t)r * KD + c8 * 8);
  }
  if (tid < BT) sG[tid] = tid < valid ? gb[(row0 + tid) * H] : 0.f;
  __syncthreads();

  // A = q k^T (64x64) and O = q h^T (64x64): 16 tiles each, 4 per warp.
  for (int tile = warp; tile < 16; tile += OW) {
    const int ti = tile / 4, tj = tile % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> ca, co;
    wmma::fill_fragment(ca, 0.f);
    wmma::fill_fragment(co, 0.f);
    for (int kk = 0; kk < KD / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bk, bh;
      wmma::load_matrix_sync(a, sQ + ti * 16 * KD + kk * 16, KD);
      wmma::load_matrix_sync(bk, sK + tj * 16 * KD + kk * 16, KD);
      wmma::load_matrix_sync(bh, sH + tj * 16 * KD + kk * 16, KD);
      wmma::mma_sync(ca, a, bk, ca);
      wmma::mma_sync(co, a, bh, co);
    }
    wmma::store_matrix_sync(sA + ti * 16 * BT + tj * 16, ca, BT, wmma::mem_row_major);
    wmma::store_matrix_sync(sO + ti * 16 * OBV + tj * 16, co, OBV, wmma::mem_row_major);
  }
  __syncthreads();

  // Gate, causal mask, A -> fp16; O *= exp(g); v tile -> shared.
  for (int e = tid; e < BT * BT; e += OW * 32) {
    const int i = e / BT, j = e % BT;
    const float a = (i >= j && i < valid && j < valid)
                        ? sA[e] * __expf(sG[i] - sG[j]) : 0.f;
    sAh[e] = __float2half(a);
  }
  for (int e = tid; e < BT * OBV; e += OW * 32) sO[e] *= __expf(sG[e / OBV]);
  for (int e = tid; e < BT * (OBV / 8); e += OW * 32) {
    const int r = e / (OBV / 8), c8 = e % (OBV / 8);
    uint4 val = make_uint4(0, 0, 0, 0);
    if (r < valid) val = *reinterpret_cast<const uint4*>(vb + (row0 + r) * sv + c8 * 8);
    *reinterpret_cast<uint4*>(sV + r * OBV + c8 * 8) = val;
  }
  __syncthreads();

  // O += A @ v (64x64 @ 64x64), then scale and store.
  for (int tile = warp; tile < 16; tile += OW) {
    const int ti = tile / 4, tj = tile % 4;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::load_matrix_sync(c, sO + ti * 16 * OBV + tj * 16, OBV, wmma::mem_row_major);
    for (int kk = 0; kk < BT / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
      wmma::load_matrix_sync(a, sAh + ti * 16 * BT + kk * 16, BT);
      wmma::load_matrix_sync(b, sV + kk * 16 * OBV + tj * 16, OBV);
      wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(sO + ti * 16 * OBV + tj * 16, c, OBV, wmma::mem_row_major);
  }
  __syncthreads();
  for (int e = tid; e < BT * OBV; e += OW * 32) {
    const int r = e / OBV, j = e % OBV;
    if (r < valid) ob[(row0 + r) * sv + j] = __float2half(sO[e] * scale);
  }
}

// Writes o (like v, may be a view of a caller buffer). q, k [B, T, Hg, K],
// v [B, T, H, V], h [B, NT, H, V, K] fp16; g [B, T, H] fp32; chunk_indices
// int32 [NT, 2] (varlen) or empty.
void chunk_o_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor h,
                 torch::Tensor g, torch::Tensor o, torch::Tensor cu_seqlens,
                 torch::Tensor chunk_indices, double scale) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
              v.scalar_type() == at::kHalf && h.scalar_type() == at::kHalf &&
              o.scalar_type() == at::kHalf, "q, k, v, h, o must be fp16");
  TORCH_CHECK(g.scalar_type() == at::kFloat, "g must be fp32");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
              h.is_contiguous() && g.is_contiguous() && o.is_contiguous());
  const int B = q.size(0), T = q.size(1), Hg = q.size(2), K = q.size(3);
  const int H = v.size(2), V = v.size(3);
  TORCH_CHECK(K == KD && V % OBV == 0 && H % Hg == 0);
  const bool varlen = cu_seqlens.numel() > 0;
  const int NT = varlen ? chunk_indices.size(0) : (T + BT - 1) / BT;
  if (NT == 0 || B * H == 0) return;
  const at::cuda::CUDAGuard guard(q.device());
  static const int ow = [] {
    const char* e = std::getenv("VLLM_SM70_GDN_CHUNK_O_WARPS");
    return (e != nullptr && std::atoi(e) == 8) ? 8 : 4;
  }();
  static bool attr_set = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        chunk_o_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, O_SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        chunk_o_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, O_SMEM));
    return true;
  }();
  (void)attr_set;
  const dim3 grid(V / OBV, NT, varlen ? H : B * H);
  auto kern = ow == 8 ? chunk_o_kernel<8> : chunk_o_kernel<4>;
  kern<<<grid, ow * 32, O_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(v.data_ptr()),
      reinterpret_cast<const __half*>(h.data_ptr()), g.data_ptr<float>(),
      reinterpret_cast<__half*>(o.data_ptr()),
      varlen ? cu_seqlens.data_ptr<int32_t>() : nullptr,
      varlen ? chunk_indices.data_ptr<int32_t>() : nullptr, (float)scale,
      varlen ? 0 : T, H, Hg, V);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("chunk_h_fwd", &chunk_h_fwd,
        "GDN chunked prefill state passing on sm_70 tensor cores");
  m.def("chunk_o_fwd", &chunk_o_fwd,
        "GDN chunked prefill output on sm_70 tensor cores");
}
