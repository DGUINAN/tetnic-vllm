// FA-V100 C++ clipboard.
//
// This is the host-side accounting that used to live in Python
// (flash_attn_interface.py): decode partition plan, CUDA-graph-safe
// workspaces, FP8 e5m2 expand, and the decode-vs-prefill kernel pick.
// The .cu kernels are unchanged; we only call symbols already exported.
//
// Why C++: CUDA-graph replay must not rerun Python planning. Putting the
// plan in the .so makes the partition/workspace choice unskippable and
// is the V100 gift back to 1Cat. Not a kernel rewrite. Not the paging
// hunt (offload scheduler / dest[0] U) — that is a different family.
//
// Do not port the bugs. This is a rewrite of intent (page length, buffer
// bounds, partition vs padded table). If Python skipped an invariant,
// do not copy that skip.
//
// Packed varlen (query_start_loc) and anchored SWA are not in this
// skeleton; Python keeps those paths.
#include "fused_mha.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace {

constexpr int kDefaultPartition = 256;
constexpr int kLongSeqPartition = 1024;
constexpr int kLongSeqTokens = 32768;

bool capturing() {
  return c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
         c10::cuda::CaptureStatus::None;
}

int64_t stream_id() {
  // CUDA-graph capture: Python keys workspaces with stream id 0 so replay
  // hits the tensors recorded during capture, not a later eager stream.
  if (capturing()) {
    return 0;
  }
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(
      at::cuda::getCurrentCUDAStream().stream()));
}

// Same default as Python _select_default_decode_partition_size:
// 1024 once the *effective* seq (hint, not padded table capacity) is
// >= 32k, else 256. Env override matches Python.
int partition_size_for(int64_t max_seq_len) {
  const char* raw = std::getenv("VLLM_FLASH_V100_DECODE_PARTITION_SIZE");
  if (raw != nullptr && raw[0] != '\0') {
    int v = std::atoi(raw);
    TORCH_CHECK(v == 256 || v == 512 || v == 1024,
                "VLLM_FLASH_V100_DECODE_PARTITION_SIZE must be 256, 512, or 1024");
    return v;
  }
  if (max_seq_len >= kLongSeqTokens) {
    return kLongSeqPartition;
  }
  return kDefaultPartition;
}

int round_partition_capacity(int required) {
  if (required <= 1) {
    return 1;
  }
  int cap = 1;
  while (cap < required) {
    cap <<= 1;
  }
  return cap;
}

std::string normalize_dtype(std::string d) {
  if (d == "float16" || d.empty()) {
    return "auto";
  }
  return d;
}

bool is_fp8_e5m2(const std::string& d) {
  return d.find("e5m2") != std::string::npos || d == "fp8";
}

struct DecodePlan {
  int partition_size = kDefaultPartition;
  int runtime_parts = 1;
  int launch_parts = 1;
  int workspace_parts = 1;
};

struct DecodeWs {
  at::Tensor tmp_out;
  at::Tensor max_logits;
  at::Tensor exp_sums;
  at::Tensor active_num_partitions;
  int max_num_partitions = 0;
};

struct Fp8Ws {
  at::Tensor k;
  at::Tensor v;
};

using DecodeKey = std::tuple<int, int64_t, int64_t, int64_t, int64_t, int>;
using Fp8Key = std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t>;

struct DecodeKeyHash {
  size_t operator()(const DecodeKey& k) const {
    size_t h = 0;
    auto mix = [&](auto v) {
      h ^= std::hash<uint64_t>{}(static_cast<uint64_t>(v)) + 0x9e3779b9 +
           (h << 6) + (h >> 2);
    };
    mix(std::get<0>(k));
    mix(std::get<1>(k));
    mix(std::get<2>(k));
    mix(std::get<3>(k));
    mix(std::get<4>(k));
    mix(std::get<5>(k));
    return h;
  }
};

struct Fp8KeyHash {
  size_t operator()(const Fp8Key& k) const {
    size_t h = 0;
    auto mix = [&](auto v) {
      h ^= std::hash<uint64_t>{}(static_cast<uint64_t>(v)) + 0x9e3779b9 +
           (h << 6) + (h >> 2);
    };
    mix(std::get<0>(k));
    mix(std::get<1>(k));
    mix(std::get<2>(k));
    mix(std::get<3>(k));
    mix(std::get<4>(k));
    mix(std::get<5>(k));
    return h;
  }
};

std::mutex g_mu;
std::unordered_map<DecodeKey, DecodeWs, DecodeKeyHash> g_decode;
std::unordered_map<Fp8Key, Fp8Ws, Fp8KeyHash> g_fp8;

// Grow-only cache. First capture allocates; later captures/eager reuse.
// Key includes partition_size so 256 vs 1024 do not share a too-short tmp.
DecodeWs& decode_workspace(const at::Tensor& q, int64_t batch, int64_t heads,
                           int64_t dim, int partition_size,
                           int workspace_parts) {
  int dev = q.get_device();
  DecodeKey key{dev, stream_id(), batch, heads, dim, partition_size};
  std::lock_guard<std::mutex> lock(g_mu);
  DecodeWs& ws = g_decode[key];
  int cap = round_partition_capacity(workspace_parts);
  if (ws.max_num_partitions < cap) {
    auto opts16 = q.options().dtype(at::kHalf);
    auto opts32 = q.options().dtype(at::kFloat);
    auto optsi = q.options().dtype(at::kInt);
    ws.tmp_out = at::empty({batch, heads, cap, dim}, opts16);
    ws.max_logits = at::empty({batch, heads, cap}, opts32);
    ws.exp_sums = at::empty({batch, heads, cap}, opts32);
    ws.active_num_partitions = at::empty({1}, optsi);
    ws.max_num_partitions = cap;
  }
  return ws;
}

// Must match Python _get_decode_plan. Production decode always passes
// max_seq_len_hint = seq_lens.max() on a CUDA-graph-padded block_table.
// Using table capacity here would pick 1024 partitions on a 262k envelope
// even for a 128-token decode. 0 means "None" (use capacity / default).
DecodePlan make_decode_plan(int64_t table_cols, int64_t block_size,
                            int64_t max_seq_len_hint,
                            int64_t workspace_seq_capacity_hint,
                            int64_t partition_size_hint) {
  const int64_t max_seq_capacity = table_cols * block_size;
  int64_t effective_max =
      max_seq_len_hint > 0 ? max_seq_len_hint : max_seq_capacity;
  int64_t effective_ws = workspace_seq_capacity_hint > 0
                             ? workspace_seq_capacity_hint
                             : effective_max;
  effective_max = std::max<int64_t>(1, effective_max);
  effective_ws =
      std::max<int64_t>(1, std::max(effective_ws, effective_max));
  // Same envelope as Python _get_decode_plan when workspace hint is set
  // during CUDA-graph capture and the caller did not pass a live
  // active_num_partitions tensor (we own ours).
  if (workspace_seq_capacity_hint > 0 && capturing()) {
    effective_max = std::max(effective_max, effective_ws);
  }
  int ps;
  if (partition_size_hint > 0) {
    TORCH_CHECK(partition_size_hint == 256 || partition_size_hint == 512 ||
                    partition_size_hint == 1024,
                "partition_size_hint must be 256, 512, or 1024");
    ps = static_cast<int>(partition_size_hint);
  } else {
    ps = partition_size_for(effective_max);
  }
  const int runtime_parts = static_cast<int>(
      std::max<int64_t>(1, (effective_max + ps - 1) / ps));
  const int workspace_parts = static_cast<int>(
      std::max<int64_t>(1, (effective_ws + ps - 1) / ps));
  const int launch_parts =
      workspace_seq_capacity_hint > 0 ? workspace_parts : runtime_parts;
  return DecodePlan{ps, runtime_parts, launch_parts, workspace_parts};
}

// Kernel packs expanded pages as sequential per-seq slots
// output_block = batch * cols + token/block_size. Not physical ids.
// Decode/prefill after expand must use this identity table, not the
// original block_table (identity hid the bug in the first numeric).
at::Tensor identity_block_table(const at::Tensor& like, int64_t batch,
                                int64_t cols) {
  return at::arange(batch * cols, like.options().dtype(at::kInt))
      .reshape({batch, cols});
}

// Python _decode_fp8_xqa_allowed / VLLM_FLASH_V100_DECODE_USE_XQA.
// Capture dummy seq_len is often 1; expanding the padded 262k table to
// fp16 is the Cycle 72 516 MiB OOM. XQA reads e5m2 in place.
bool want_e5m2_xqa_decode(const at::Tensor& q, const at::Tensor& k_nhd,
                          int64_t effective_seq) {
  const char* raw = std::getenv("VLLM_FLASH_V100_DECODE_USE_XQA");
  if (raw != nullptr && raw[0] == '0') {
    return false;
  }
  if (q.dim() != 3 || q.size(2) != 256) {
    return false;
  }
  if (k_nhd.size(2) <= 0 || q.size(1) % k_nhd.size(2) != 0) {
    return false;
  }
  const int64_t q_per_kv = q.size(1) / k_nhd.size(2);
  if (q_per_kv != 6 && q_per_kv != 8) {
    return false;
  }
  if (capturing()) {
    return true;
  }
  return effective_seq >= 16384;
}

int64_t pages_for_seq(int64_t seq_tokens, int64_t page, int64_t table_cols) {
  TORCH_CHECK(page > 0 && table_cols > 0, "FP8 expand page geometry");
  const int64_t need =
      std::max<int64_t>(1, (seq_tokens + page - 1) / page);
  return std::min(table_cols, need);
}

std::pair<at::Tensor, at::Tensor> fp8_workspace(
    const at::Tensor& like, int64_t out_pages, int64_t block_size,
    int64_t heads, int64_t dim) {
  TORCH_CHECK(out_pages > 0 && block_size > 0, "FP8 workspace page length");
  Fp8Key key{like.get_device(), stream_id(), out_pages, block_size, heads, dim};
  std::lock_guard<std::mutex> lock(g_mu);
  Fp8Ws& ws = g_fp8[key];
  if (!ws.k.defined() || ws.k.size(0) != out_pages ||
      ws.k.size(1) != block_size || ws.k.size(2) != heads ||
      ws.k.size(3) != dim) {
    auto opts = like.options().dtype(at::kHalf);
    ws.k = at::empty({out_pages, block_size, heads, dim}, opts);
    ws.v = at::empty({out_pages, block_size, heads, dim}, opts);
  }
  return {ws.k, ws.v};
}

}  // namespace

at::Tensor flash_v100_forward(
    at::Tensor q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<at::Tensor> out_, const at::Tensor& block_table,
    const at::Tensor& seq_lens, std::optional<at::Tensor> query_start_loc,
    int64_t max_query_len, double softmax_scale, std::string kv_cache_dtype,
    double k_scale, double v_scale, int64_t max_seq_len_hint,
    int64_t workspace_seq_capacity_hint, int64_t partition_size_hint,
    int64_t window_size_left, int64_t window_size_right) {
  TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(),
              "flash_v100_forward expects CUDA tensors");
  at::Tensor k_nhd = k_cache;
  at::Tensor v_nhd = v_cache;
  if (k_nhd.dim() == 3 && v_nhd.dim() == 3) {
    // Hybrid TP packs H_kv*D in the last dim: (411, 1568, 512) = H_kv=2, D=256.
    const int64_t d = q.size(-1);
    TORCH_CHECK(d > 0 && k_nhd.size(2) % d == 0,
                "packed 3D KV last dim must be H_kv * D");
    const int64_t hkv = k_nhd.size(2) / d;
    k_nhd = k_nhd.view({k_nhd.size(0), k_nhd.size(1), hkv, d});
    v_nhd = v_nhd.view({v_nhd.size(0), v_nhd.size(1), hkv, d});
  }
  TORCH_CHECK(k_nhd.dim() == 4 && v_nhd.dim() == 4,
              "k/v cache must be NHD [num_blocks, block_size, H_kv, D]");
  TORCH_CHECK(block_table.dim() == 2, "block_table [batch, max_blocks]");
  TORCH_CHECK(seq_lens.dim() == 1, "seq_lens [batch]");
  TORCH_CHECK(window_size_left >= -1 && window_size_right >= -1,
              "window sizes must be >= -1");
  (void)query_start_loc;  // packed varlen prefill is a later slice

  kv_cache_dtype = normalize_dtype(std::move(kv_cache_dtype));
  if (softmax_scale <= 0) {
    softmax_scale = 1.0 / std::sqrt(static_cast<double>(q.size(-1)));
  }

  q = q.contiguous();
  at::Tensor block = block_table.contiguous();
  at::Tensor lens = seq_lens.contiguous();
  TORCH_CHECK(k_nhd.size(1) > 0, "KV page length (block_size) must be > 0");
  TORCH_CHECK(k_nhd.size(3) % 2 == 0,
              "head dim must be even (fp8 pair load / half2)");
  // Hybrid Qwen3.5 sets attention page == mamba page (lab-main: 1568).
  // Prefill WMMA groups 16 tokens (LOW_SMEM_PAGE_SIZE), not KV page size.
  // 1568 % 16 == 0 so that grouping still divides. Decode uses runtime
  // block_size. Do not assume page==16.
  if (max_seq_len_hint > 0) {
    const int64_t table_tokens =
        block.size(1) * static_cast<int64_t>(k_nhd.size(1));
    TORCH_CHECK(max_seq_len_hint <= table_tokens,
                "seq hint exceeds block_table page capacity");
  }

  int64_t effective_seq = max_seq_len_hint > 0 ? max_seq_len_hint : 0;
  if (workspace_seq_capacity_hint > 0) {
    effective_seq = std::max(effective_seq, workspace_seq_capacity_hint);
  }
  if (effective_seq <= 0) {
    effective_seq = block.size(1) * k_nhd.size(1);
  }

  // vLLM: max_query_len==1 is decode (one new token per seq). Anything
  // longer is paged prefill. Packed varlen (ragged batch in one 3-D q)
  // is not handled here.
  const bool prefill = max_query_len > 1;
  const bool e5m2 = is_fp8_e5m2(kv_cache_dtype);
  const bool xqa_decode =
      !prefill && e5m2 && want_e5m2_xqa_decode(q, k_nhd, effective_seq);

  at::Tensor k = k_nhd;
  at::Tensor v = v_nhd;
  std::string run_dtype = kv_cache_dtype;
  // Expand e5m2 into a per-seq packed fp16 workspace only when XQA is
  // not the decode route. Size pages from the seq envelope, not the
  // padded block_table (262k table * e5m2→fp16 ≈ 516 MiB / seq).
  if (e5m2 && !xqa_decode) {
    const int64_t batch = block.size(0);
    const int64_t cols = block.size(1);
    const int64_t page = k_nhd.size(1);
    const int64_t pages_per_seq = pages_for_seq(effective_seq, page, cols);
    auto [k_ws, v_ws] = fp8_workspace(k_nhd, batch * pages_per_seq, page,
                                      k_nhd.size(2), k_nhd.size(3));
    at::Tensor src_block = block;
    if (pages_per_seq < cols) {
      src_block = block.narrow(/*dim=*/1, /*start=*/0, pages_per_seq).contiguous();
    }
    flash_attention_fp8_e5m2_paged_kv_to_fp16(k_nhd, v_nhd, src_block, lens,
                                              k_ws, v_ws,
                                              static_cast<float>(k_scale),
                                              static_cast<float>(v_scale));
    k = k_ws;
    v = v_ws;
    block = identity_block_table(block, batch, pages_per_seq);
    run_dtype = "auto";
    k_scale = 1.0;
    v_scale = 1.0;
  }
  if (prefill) {
    TORCH_CHECK(q.dim() == 4,
                "prefill q must be [B, M, H, D] (vLLM token-major) or already "
                "[B, H, M, D]; packed varlen is not in this skeleton");
    // vLLM AttentionImpl is [B, M, H, D]; kernel wants [B, H, M, D].
    at::Tensor q_bhmd = q.permute({0, 2, 1, 3}).contiguous();
    std::optional<at::Tensor> out_bhmd;
    if (out_.has_value() && out_->defined()) {
      out_bhmd = out_->permute({0, 2, 1, 3}).contiguous();
    }
    at::Tensor o = flash_attention_prefill_paged(
        q_bhmd, k, v, out_bhmd, block, lens, static_cast<float>(softmax_scale),
        run_dtype, static_cast<float>(k_scale), static_cast<float>(v_scale),
        /*is_causal=*/true, static_cast<int>(window_size_left),
        static_cast<int>(window_size_right),
        /*anchor_lens=*/std::nullopt, /*anchored_window=*/0);
    at::Tensor o_bmhd = o.permute({0, 2, 1, 3}).contiguous();
    if (out_.has_value() && out_->defined()) {
      out_->copy_(o_bmhd);
      return *out_;
    }
    return o_bmhd;
  }

  TORCH_CHECK(q.dim() == 3, "decode q must be [B, H, D]");
  const int64_t batch = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t dim = q.size(2);
  const DecodePlan plan =
      make_decode_plan(block.size(1), k.size(1), max_seq_len_hint,
                       workspace_seq_capacity_hint, partition_size_hint);

  DecodeWs& ws = decode_workspace(q, batch, heads, dim, plan.partition_size,
                                  plan.workspace_parts);
  ws.active_num_partitions.fill_(plan.runtime_parts);

  std::optional<at::Tensor> out_dec = out_;
  if (xqa_decode) {
    const int batch_context_max_seq_len =
        capturing() ? static_cast<int>(effective_seq)
                    : static_cast<int>(
                          max_seq_len_hint > 0 ? max_seq_len_hint : effective_seq);
    return flash_attention_decode_paged_xqa(
        q, k, v, out_dec, block, lens, ws.tmp_out, ws.max_logits, ws.exp_sums,
        ws.active_num_partitions, static_cast<float>(softmax_scale),
        plan.partition_size, plan.launch_parts, run_dtype,
        static_cast<float>(k_scale), static_cast<float>(v_scale),
        static_cast<int>(window_size_left),
        static_cast<int>(window_size_right), batch_context_max_seq_len);
  }
  return flash_attention_decode_paged(
      q, k, v, out_dec, block, lens, ws.tmp_out, ws.max_logits, ws.exp_sums,
      ws.active_num_partitions, static_cast<float>(softmax_scale),
      plan.partition_size, plan.launch_parts, run_dtype,
      static_cast<float>(k_scale), static_cast<float>(v_scale),
      static_cast<int>(window_size_left), static_cast<int>(window_size_right),
      /*anchor_lens=*/std::nullopt, /*anchored_window=*/0);
}
