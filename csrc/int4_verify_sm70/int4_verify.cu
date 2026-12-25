// tetnic: INT4 per-token-head KV attention for short causal query windows
// (decode and spec-decode verify, q <= 8 per request) on sm_70.
//
// Same math as _attn_packed (vllm/v1/attention/ops/int4_per_token_head.py):
// the caller rotates Q (RHT) and un-rotates the output; K/V are packed nibbles
// (low nibble = even dim) with a float32 scale whose low 4 mantissa bits hold
// the zero-point. score = (Q.n_k - zp_k * sum(Q)) * scale * s_k, out =
// sum_t p_t * s_v,t * (n_v,t - zp_v,t), online softmax in fp32.
//
// Unlike the Triton kernel, one CTA serves every query row of a (request, KV
// head): all heads of the GQA group times all verify tokens (<= 64 rows), so
// each packed KV tile is read from DRAM once per KV head. Split-K over the
// context with a fixed number of splits per request (CUDA-graph safe: chunk
// bounds come from the device seq_lens), then a combine kernel.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int kHead = 256;            // head size (Qwen3.x full attention)
constexpr int kPacked = kHead / 2;    // bytes per packed row
constexpr int kRows = 64;             // max query rows per CTA (q * group)
constexpr int kTile = 32;             // KV tokens per tile
constexpr int kThreads = 256;
constexpr int kStride = kHead + 2;    // halves per smem row (bank spread, half2 aligned)

struct Params {
  const __half* q;              // [num_tokens, num_q_heads, 256] (rotated)
  const uint8_t* k;             // packed K, element strides below (bytes)
  const uint8_t* v;
  const float* ks;              // K scales (float32 view), strides in floats
  const float* vs;
  const int32_t* cu_q;          // [num_seqs + 1]
  const int32_t* seq_lens;      // [num_seqs]
  const int32_t* block_table;   // [num_seqs, bt_stride]
  float* part_o;                // [num_seqs, kvh, splits, kRows, 256]
  float* part_m;                // [num_seqs, kvh, splits, kRows]
  float* part_l;
  int64_t k_s0, k_s1, k_s2;     // block, slot, head (bytes)
  int64_t v_s0, v_s1, v_s2;
  int64_t ks_s0, ks_s1, ks_s2;  // block, slot, head (floats)
  int64_t vs_s0, vs_s1, vs_s2;
  int64_t q_s0, q_s1;           // token, head (halves)
  int bt_stride;
  int page;
  int group;                    // query heads per KV head
  int num_kv_heads;
  int splits;
  float scale;
};

__device__ __forceinline__ float zp_of(float raw) {
  return static_cast<float>(__float_as_int(raw) & 0xF);
}
__device__ __forceinline__ float scale_of(float raw) {
  return __int_as_float(__float_as_int(raw) & -16);
}

__global__ void __launch_bounds__(kThreads)
int4_verify_split_kernel(Params p) {
  const int seq = blockIdx.x;
  const int kvh = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;

  const int q0 = p.cu_q[seq];
  const int qlen = p.cu_q[seq + 1] - q0;
  const int seq_len = p.seq_lens[seq];
  const int rows = qlen * p.group;
  const size_t part_row0 =
      ((static_cast<size_t>(seq) * p.num_kv_heads + kvh) * p.splits + split) * kRows;

  // Chunk of the context for this split (tile-aligned), from device lengths.
  const int tiles = (seq_len + kTile - 1) / kTile;
  const int tiles_per_split = (tiles + p.splits - 1) / p.splits;
  const int t_begin = split * tiles_per_split * kTile;
  const int t_end = min(seq_len, t_begin + tiles_per_split * kTile);
  const int context_len = seq_len - qlen;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* q_s = reinterpret_cast<__half*>(smem_raw);                  // [kRows][kStride]
  __half* k_s = q_s + kRows * kStride;                                 // [kTile][kStride]
  __half* v_s = k_s + kTile * kStride;                                 // [kTile][kStride]
  float* p_s = reinterpret_cast<float*>(v_s + kTile * kStride);        // [kTile][kRows] (P^T)
  float* qsum_s = p_s + kTile * kRows;                                 // [kRows]
  float* m_s = qsum_s + kRows;
  float* l_s = m_s + kRows;
  float* alpha_s = l_s + kRows;
  float* pzp_s = alpha_s + kRows;
  float* kzp_s = pzp_s + kRows;                                        // [kTile]
  float* ksc_s = kzp_s + kTile;
  float* vzp_s = ksc_s + kTile;
  float* vsc_s = vzp_s + kTile;

  // Load Q rows (row r = token i * group + g, head kvh * group + g).
  for (int idx = tid; idx < kRows * (kHead / 2); idx += kThreads) {
    const int r = idx / (kHead / 2);
    const int c = idx % (kHead / 2);
    __half2 val = __float2half2_rn(0.f);
    if (r < rows) {
      const int i = r / p.group, g = r % p.group;
      const __half* src = p.q + static_cast<int64_t>(q0 + i) * p.q_s0 +
                          static_cast<int64_t>(kvh * p.group + g) * p.q_s1;
      val = reinterpret_cast<const __half2*>(src)[c];
    }
    reinterpret_cast<__half2*>(q_s + r * kStride)[c] = val;
  }
  if (tid < kRows) {
    m_s[tid] = -INFINITY;
    l_s[tid] = 1.0f;  // as init_softmax_M / L = 1 (alpha = 0 on the first tile)
  }
  __syncthreads();
  if (tid < kRows) {
    float s = 0.f;
    for (int d = 0; d < kHead; ++d) s += __half2float(q_s[tid * kStride + d]);
    qsum_s[tid] = s;
  }

  // QK mapping: thread -> 2 rows x 4 tokens.
  const int rp = tid / 8;           // row pair 0..31
  const int tq = tid % 8;           // token quad 0..7
  const int r0 = rp * 2;
  const int t0 = tq * 4;
  // PV mapping: thread -> one head dim, all rows.
  const int d = tid;
  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.f;

  const int32_t* bt = p.block_table + static_cast<int64_t>(seq) * p.bt_stride;

  for (int tile0 = t_begin; tile0 < t_end; tile0 += kTile) {
    __syncthreads();
    // Load + unpack the tile: 32 tokens x 128 packed bytes for K and V.
    for (int idx = tid; idx < kTile * (kPacked / 4); idx += kThreads) {
      const int t = idx / (kPacked / 4);
      const int w = idx % (kPacked / 4);   // 4-byte word in the row
      const int pos = tile0 + t;
      uint32_t kw = 0, vw = 0;
      if (pos < t_end) {
        const int blk = bt[pos / p.page];
        const int slot = pos % p.page;
        kw = *reinterpret_cast<const uint32_t*>(p.k + blk * p.k_s0 + slot * p.k_s1 +
                                                kvh * p.k_s2 + w * 4);
        vw = *reinterpret_cast<const uint32_t*>(p.v + blk * p.v_s0 + slot * p.v_s1 +
                                                kvh * p.v_s2 + w * 4);
      }
      __half2* kd = reinterpret_cast<__half2*>(k_s + t * kStride + w * 8);
      __half2* vd = reinterpret_cast<__half2*>(v_s + t * kStride + w * 8);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint32_t kb = (kw >> (8 * b)) & 0xFF, vb = (vw >> (8 * b)) & 0xFF;
        kd[b] = __floats2half2_rn(static_cast<float>(kb & 0xF), static_cast<float>(kb >> 4));
        vd[b] = __floats2half2_rn(static_cast<float>(vb & 0xF), static_cast<float>(vb >> 4));
      }
    }
    if (tid < kTile) {
      const int pos = tile0 + tid;
      float kr = 0.f, vr = 0.f;
      if (pos < t_end) {
        const int blk = bt[pos / p.page];
        const int slot = pos % p.page;
        kr = p.ks[blk * p.ks_s0 + slot * p.ks_s1 + kvh * p.ks_s2];
        vr = p.vs[blk * p.vs_s0 + slot * p.vs_s1 + kvh * p.vs_s2];
      }
      kzp_s[tid] = zp_of(kr);
      ksc_s[tid] = scale_of(kr);
      vzp_s[tid] = zp_of(vr);
      vsc_s[tid] = scale_of(vr);
    }
    __syncthreads();

    // Scores for 2 rows x 4 tokens.
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __half2* qa = reinterpret_cast<const __half2*>(q_s + r0 * kStride);
    const __half2* qb = reinterpret_cast<const __half2*>(q_s + (r0 + 1) * kStride);
    const __half2* kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kk[j] = reinterpret_cast<const __half2*>(k_s + (t0 + j) * kStride);
#pragma unroll 4
    for (int c = 0; c < kHead / 2; ++c) {
      const float2 a = __half22float2(qa[c]);
      const float2 b = __half22float2(qb[c]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 kv = __half22float2(kk[j][c]);
        s[0][j] = fmaf(a.x, kv.x, fmaf(a.y, kv.y, s[0][j]));
        s[1][j] = fmaf(b.x, kv.x, fmaf(b.y, kv.y, s[1][j]));
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = r0 + u;
      const int i = r / p.group;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = t0 + j;
        const int pos = tile0 + t;
        float v = (s[u][j] - qsum_s[r] * kzp_s[t]) * (p.scale * ksc_s[t]);
        if (r >= rows || pos >= t_end || pos > context_len + i) v = -INFINITY;
        p_s[t * kRows + r] = v;
      }
    }
    __syncthreads();

    // Online softmax per row (one thread per row).
    if (tid < kRows) {
      const int r = tid;
      float tmax = -INFINITY;
      for (int t = 0; t < kTile; ++t) tmax = fmaxf(tmax, p_s[t * kRows + r]);
      const float m_old = m_s[r];
      const float m_new = fmaxf(m_old, tmax);
      const float safe = m_new > -INFINITY ? m_new : 0.f;
      const float alpha = __expf(m_old - safe);
      float lsum = 0.f, zsum = 0.f;
      for (int t = 0; t < kTile; ++t) {
        const float e = __expf(p_s[t * kRows + r] - safe);
        lsum += e;
        const float pv = e * vsc_s[t];
        zsum += pv * vzp_s[t];
        p_s[t * kRows + r] = pv;
      }
      m_s[r] = m_new;
      l_s[r] = l_s[r] * alpha + lsum;
      alpha_s[r] = alpha;
      pzp_s[r] = zsum;
    }
    __syncthreads();

    // acc[r] = acc[r] * alpha + sum_t p_v[t][r] * n_v[t][d] - pzp[r]
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] *= alpha_s[r];
    for (int t = 0; t < kTile; ++t) {
      const float vv = __half2float(v_s[t * kStride + d]);
      const float4* pr = reinterpret_cast<const float4*>(p_s + t * kRows);
#pragma unroll
      for (int r4 = 0; r4 < kRows / 4; ++r4) {
        const float4 pp = pr[r4];
        acc[r4 * 4 + 0] = fmaf(pp.x, vv, acc[r4 * 4 + 0]);
        acc[r4 * 4 + 1] = fmaf(pp.y, vv, acc[r4 * 4 + 1]);
        acc[r4 * 4 + 2] = fmaf(pp.z, vv, acc[r4 * 4 + 2]);
        acc[r4 * 4 + 3] = fmaf(pp.w, vv, acc[r4 * 4 + 3]);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] -= pzp_s[r];
  }
  __syncthreads();

  // Partials: unnormalised acc, running max and sum per row.
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    p.part_o[(part_row0 + r) * kHead + d] = acc[r];
  }
  if (tid < kRows) {
    p.part_m[part_row0 + tid] = m_s[tid];
    // An empty split (t_begin >= t_end) never ran a tile: l stays at its 1.0
    // init with m = -inf; the combine ignores it by m.
    p.part_l[part_row0 + tid] = l_s[tid];
  }
}

// out[token, head, :] = sum_s e^{m_s - M} o_s / sum_s e^{m_s - M} l_s
__global__ void int4_verify_combine_kernel(Params p, __half* out, int64_t out_s0,
                                           int64_t out_s1) {
  const int seq = blockIdx.x;
  const int kvh = blockIdx.y;
  const int r = blockIdx.z;
  const int d = threadIdx.x;
  const int q0 = p.cu_q[seq];
  const int qlen = p.cu_q[seq + 1] - q0;
  if (r >= qlen * p.group) return;
  const int i = r / p.group, g = r % p.group;
  const size_t base = (static_cast<size_t>(seq) * p.num_kv_heads + kvh) * p.splits;
  float mx = -INFINITY;
  for (int s = 0; s < p.splits; ++s) mx = fmaxf(mx, p.part_m[(base + s) * kRows + r]);
  float num = 0.f, den = 0.f;
  if (mx > -INFINITY) {
    for (int s = 0; s < p.splits; ++s) {
      const size_t row = (base + s) * kRows + r;
      const float m = p.part_m[row];
      if (m == -INFINITY) continue;  // empty or fully masked split
      const float w = __expf(m - mx);
      num += w * p.part_o[row * kHead + d];
      den += w * p.part_l[row];
    }
  }
  const float val = den > 0.f ? num / den : 0.f;
  out[static_cast<int64_t>(q0 + i) * out_s0 + static_cast<int64_t>(kvh * p.group + g) * out_s1 + d] =
      __float2half(val);
}

}  // namespace

// q [T, Hq, 256] fp16 (rotated); k_cache/v_cache uint8 views [blocks, page, Hkv, >=128];
// k_scale/v_scale float32 views [blocks, page, Hkv]; out [T, Hq, 256] fp16 (rotated domain).
void int4_verify_attention(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                           torch::Tensor k_scale, torch::Tensor v_scale,
                           torch::Tensor cu_seqlens_q, torch::Tensor seq_lens,
                           torch::Tensor block_table, torch::Tensor out,
                           torch::Tensor workspace, double scale, int64_t splits) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf, "fp16 q/out");
  TORCH_CHECK(q.size(2) == kHead && q.stride(2) == 1 && out.stride(2) == 1, "head 256, contiguous");
  TORCH_CHECK(k_cache.scalar_type() == at::kByte && v_cache.scalar_type() == at::kByte, "uint8 caches");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && v_scale.scalar_type() == at::kFloat, "f32 scales");
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1, "packed bytes contiguous");
  const int num_seqs = static_cast<int>(seq_lens.size(0));
  const int hkv = static_cast<int>(k_cache.size(2));
  const int group = static_cast<int>(q.size(1)) / hkv;
  TORCH_CHECK(group * hkv == q.size(1), "GQA group");
  TORCH_CHECK(splits >= 1 && splits <= 64, "splits");
  const int64_t need = static_cast<int64_t>(num_seqs) * hkv * splits * kRows * (kHead + 2);
  TORCH_CHECK(workspace.scalar_type() == at::kFloat && workspace.numel() >= need,
              "workspace too small: need ", need, " floats");
  const at::cuda::OptionalCUDAGuard guard(q.device());
  Params p{};
  p.q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  p.k = k_cache.data_ptr<uint8_t>();
  p.v = v_cache.data_ptr<uint8_t>();
  p.ks = k_scale.data_ptr<float>();
  p.vs = v_scale.data_ptr<float>();
  p.cu_q = cu_seqlens_q.data_ptr<int32_t>();
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.block_table = block_table.data_ptr<int32_t>();
  float* ws = workspace.data_ptr<float>();
  const int64_t n_rows = static_cast<int64_t>(num_seqs) * hkv * splits * kRows;
  p.part_o = ws;
  p.part_m = ws + n_rows * kHead;
  p.part_l = p.part_m + n_rows;
  p.k_s0 = k_cache.stride(0); p.k_s1 = k_cache.stride(1); p.k_s2 = k_cache.stride(2);
  p.v_s0 = v_cache.stride(0); p.v_s1 = v_cache.stride(1); p.v_s2 = v_cache.stride(2);
  p.ks_s0 = k_scale.stride(0); p.ks_s1 = k_scale.stride(1); p.ks_s2 = k_scale.stride(2);
  p.vs_s0 = v_scale.stride(0); p.vs_s1 = v_scale.stride(1); p.vs_s2 = v_scale.stride(2);
  p.q_s0 = q.stride(0); p.q_s1 = q.stride(1);
  p.bt_stride = static_cast<int>(block_table.stride(0));
  p.page = static_cast<int>(k_cache.size(1));
  p.group = group;
  p.num_kv_heads = hkv;
  p.splits = static_cast<int>(splits);
  p.scale = static_cast<float>(scale);

  const size_t smem = sizeof(__half) * (kRows + 2 * kTile) * kStride +
                      sizeof(float) * (kTile * kRows + 5 * kRows + 4 * kTile);
  static bool attr_set = false;
  if (!attr_set) {
    TORCH_CHECK(cudaFuncSetAttribute(int4_verify_split_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem)) == cudaSuccess,
                "smem attribute");
    attr_set = true;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  int4_verify_split_kernel<<<dim3(num_seqs, hkv, splits), kThreads, smem, stream>>>(p);
  int4_verify_combine_kernel<<<dim3(num_seqs, hkv, kRows), kHead, 0, stream>>>(
      p, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), out.stride(0), out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int4_verify_attention", &int4_verify_attention,
        "INT4 per-token-head KV attention for short causal query windows (sm_70)");
}
