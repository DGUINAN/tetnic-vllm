// csrc/strata/torch/strata_ops.cpp - torch.ops._strata_C: the vendored Strata kernels as stable-ABI torch ops.
//
// Every op is a thin shim over one Strata entry point (include/strata/kernels/*.hpp): it checks device, dtype,
// contiguity and the element/byte counts the kernel will touch, then launches on torch's current CUDA stream.
// Outputs are caller-allocated (Tensor(a!)), nothing allocates or synchronizes, so the ops are CUDA-graph safe
// wherever the kernel itself is. The order of operations in a layer lives in Python (vllm/_strata_ops.py users);
// reference/layer.cpp is the read-only map of it. Scalars follow the kernel's own argument order.
//
// Batch A (2026-10-14): elementwise glue, native GDN, native QSA norms/gate, native rope, native MoE combine,
// native MMVQ (GGUF quant GEMV) and the native top-10 router - the --native path Strata runs in production.
// Batch B1: the QSA decode path over the int8 KV (step record, append/gather, indexer, block select, split-K
// attention), the Hadamard rotation and the bf16 projections.
// Batch B2: hyper-connection (plain and fused, 1..8 tokens), the PLE block + history + n-gram hash, the native
// shared expert, embeddings/dequant, grouped native experts and their resident groups, the --native switches.
// Batch C1: the CPU half of the routed experts (ggml-cpu native experts, the pinned worker pool behind a handle)
// and the PLE table's row formats; built with VLLM_STRATA_GGML_DIR.

#include "core/registration.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/headeronly/util/shim_utils.h>

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <future>
#include <map>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/tetnic_devplan.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#if STRATA_TORCH_PREFILL
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif
#include <memory>
#include <mutex>
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#if STRATA_TORCH_CPU_EXPERTS
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#endif
#include <algorithm>
#include <cstring>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace sk = strata::kernels;
using torch::stable::Tensor;
using ST = torch::headeronly::ScalarType;

namespace {

// Strata's launchers reject a null stream. torch's default stream IS the legacy null stream, so it is passed as
// cudaStreamLegacy: the explicit handle of that same stream, with the same ordering. Captures use real streams.
void* cur_stream(const Tensor& t) {
  void* s = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(t.get_device_index(), &s));
  return s != nullptr ? s : static_cast<void*>(cudaStreamLegacy);
}

// The kernels index flat spans: device, contiguity and the touched count are what a binding mistake would break.
void need(const Tensor& t, ST dt, int64_t min_numel, const char* what) {
  STD_TORCH_CHECK(t.is_cuda(), "strata: ", what, " must be a CUDA tensor");
  STD_TORCH_CHECK(t.is_contiguous(), "strata: ", what, " must be contiguous");
  STD_TORCH_CHECK(t.scalar_type() == dt, "strata: ", what, " has the wrong dtype");
  STD_TORCH_CHECK(t.numel() >= min_numel, "strata: ", what, " has ", t.numel(), " elements, the kernel reads/writes ",
                  min_numel);
}
// Byte buffers (GGUF blocks, Q8_1 scratch) are uint8 tensors.
void need_bytes(const Tensor& t, int64_t min_bytes, const char* what) { need(t, ST::Byte, min_bytes, what); }

const float* cf(const Tensor& t) { return static_cast<const float*>(t.data_ptr()); }
float* mf(const Tensor& t) { return static_cast<float*>(t.mutable_data_ptr()); }
const float* opt_cf(const std::optional<Tensor>& t) { return t.has_value() ? cf(*t) : nullptr; }

struct Guard {
  explicit Guard(const Tensor& t) : g(t.get_device_index()) {}
  torch::stable::accelerator::DeviceGuard g;
};

// ---- elementwise glue ---------------------------------------------------------------------------------------

void f32_to_f16(const Tensor& x, Tensor& y) {
  need(x, ST::Float, 1, "x");
  need(y, ST::Half, x.numel(), "y");
  Guard g(x);
  sk::f32_to_f16_bulk(cf(x), static_cast<uint16_t*>(y.mutable_data_ptr()), x.numel(), cur_stream(x));
}

void f32_to_bf16(const Tensor& x, Tensor& y) {
  need(x, ST::Float, 1, "x");
  need(y, ST::BFloat16, x.numel(), "y");
  Guard g(x);
  sk::f32_to_bf16_bulk(cf(x), static_cast<uint16_t*>(y.mutable_data_ptr()), x.numel(), cur_stream(x));
}

void silu_(Tensor& x) {
  need(x, ST::Float, 1, "x");
  Guard g(x);
  sk::silu_inplace(mf(x), x.numel(), cur_stream(x));
}

void scale_(Tensor& x, double s) {
  need(x, ST::Float, 1, "x");
  Guard g(x);
  sk::scale_inplace(mf(x), x.numel(), static_cast<float>(s), cur_stream(x));
}

void add_(Tensor& dst, const Tensor& src) {
  need(dst, ST::Float, 1, "dst");
  need(src, ST::Float, dst.numel(), "src");
  Guard g(dst);
  sk::add_inplace(mf(dst), cf(src), dst.numel(), cur_stream(dst));
}

// x [rows, cols] in place: x / sqrt(mean(x^2) + eps) * w (w may be absent).
void rms_norm_weighted_(Tensor& x, const std::optional<Tensor>& w, int64_t rows, int64_t cols, double eps) {
  need(x, ST::Float, rows * cols, "x");
  if (w.has_value()) need(*w, ST::Float, cols, "w");
  Guard g(x);
  sk::rms_norm_weighted(mf(x), opt_cf(w), rows, cols, static_cast<float>(eps), cur_stream(x));
}

// ---- native GDN (--native-gdn) ------------------------------------------------------------------------------

// history [channels, d_conv-1] oldest first (updated), weights [channels, d_conv] (GGML layout), input [channels].
void gdn_conv_silu(Tensor& history, const Tensor& input, const Tensor& weights, Tensor& raw_out, Tensor& silu_out,
                   int64_t channels, int64_t d_conv) {
  need(history, ST::Float, channels * (d_conv - 1), "history");
  need(input, ST::Float, channels, "input");
  need(weights, ST::Float, channels * d_conv, "weights");
  need(raw_out, ST::Float, channels, "raw_out");
  need(silu_out, ST::Float, channels, "silu_out");
  Guard g(input);
  sk::native_gdn_conv_silu(mf(history), cf(input), cf(weights), mf(raw_out), mf(silu_out), channels, d_conv,
                           cur_stream(input));
}

void gdn_l2_norm_(Tensor& x, int64_t rows, int64_t cols, double eps) {
  need(x, ST::Float, rows * cols, "x");
  Guard g(x);
  sk::native_gdn_l2_norm(mf(x), rows, cols, static_cast<float>(eps), cur_stream(x));
}

void gdn_beta_gate_(Tensor& beta, int64_t heads) {
  need(beta, ST::Float, heads, "beta");
  Guard g(beta);
  sk::native_gdn_beta_gate(mf(beta), heads, cur_stream(beta));
}

void gdn_gate(const Tensor& alpha, const Tensor& dt, const Tensor& ssm_a, Tensor& gate, int64_t heads) {
  need(alpha, ST::Float, heads, "alpha");
  need(dt, ST::Float, heads, "dt");
  need(ssm_a, ST::Float, heads, "ssm_a");
  need(gate, ST::Float, heads, "gate");
  Guard g(alpha);
  sk::native_gdn_gate(cf(alpha), cf(dt), cf(ssm_a), mf(gate), heads, cur_stream(alpha));
}

void gdn_out_norm(const Tensor& output, const Tensor& z, const Tensor& gamma, Tensor& dst, int64_t heads,
                  int64_t cols, double eps) {
  need(output, ST::Float, heads * cols, "output");
  need(z, ST::Float, heads * cols, "z");
  need(gamma, ST::Float, cols, "gamma");
  need(dst, ST::Float, heads * cols, "dst");
  Guard g(output);
  sk::native_gdn_out_norm(cf(output), cf(z), cf(gamma), mf(dst), heads, cols, static_cast<float>(eps),
                          cur_stream(output));
}

// state [S, h_v, S] (Strata layout, updated), q/k [h_k, S] normalized (q NOT pre-scaled), v/output [h_v, S].
void gdn_step(Tensor& state, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
              const Tensor& beta, Tensor& output, int64_t S, int64_t h_k, int64_t h_v) {
  need(state, ST::Float, S * h_v * S, "state");
  need(q, ST::Float, h_k * S, "q");
  need(k, ST::Float, h_k * S, "k");
  need(v, ST::Float, h_v * S, "v");
  need(gate, ST::Float, h_v, "gate");
  need(beta, ST::Float, h_v, "beta");
  need(output, ST::Float, h_v * S, "output");
  Guard g(state);
  sk::GdnShapes sh;
  sh.S = S;
  sh.h_k = h_k;
  sh.h_v = h_v;
  sk::native_gdn_step(mf(state), cf(q), cf(k), cf(v), cf(gate), cf(beta), mf(output), sh, cur_stream(state));
}

// ---- native QSA norms / gate (--native-qsa) -----------------------------------------------------------------

void qsa_rms_norm_weighted(const Tensor& x, const Tensor& gamma, Tensor& out, int64_t n_cols, int64_t n_rows,
                           double eps) {
  need(x, ST::Float, n_cols * n_rows, "x");
  need(gamma, ST::Float, n_cols, "gamma");
  need(out, ST::Float, n_cols * n_rows, "out");
  Guard g(x);
  sk::native_qsa_rms_norm_weighted(cf(x), cf(gamma), mf(out), static_cast<int>(n_cols), static_cast<int>(n_rows),
                                   static_cast<float>(eps), cur_stream(x));
}

void qsa_rms_norm_grouped(const Tensor& x, const Tensor& gamma, Tensor& out, int64_t n_cols, int64_t groups,
                          int64_t n_rows, double eps) {
  need(x, ST::Float, n_cols * n_rows, "x");
  need(gamma, ST::Float, n_cols * groups, "gamma");
  need(out, ST::Float, n_cols * n_rows, "out");
  Guard g(x);
  sk::native_qsa_rms_norm_grouped(cf(x), cf(gamma), mf(out), static_cast<int>(n_cols), static_cast<int>(groups),
                                  static_cast<int>(n_rows), static_cast<float>(eps), cur_stream(x));
}

// attn/out [n_head, head_dim]; q_full [n_head, 2*head_dim] = [query | gate] per head.
void qsa_gate_apply(const Tensor& attn, const Tensor& q_full, Tensor& out, int64_t n_head, int64_t head_dim) {
  need(attn, ST::Float, n_head * head_dim, "attn");
  need(q_full, ST::Float, 2 * n_head * head_dim, "q_full");
  need(out, ST::Float, n_head * head_dim, "out");
  Guard g(attn);
  sk::native_qsa_gate_apply(cf(attn), cf(q_full), mf(out), static_cast<int>(n_head), static_cast<int>(head_dim),
                            cur_stream(attn));
}

// ---- rope (--native-rope); scaling is process config, set once before graph capture ---------------------------

void rope_scaling_set(int64_t type, double freq_base, double factor, double freq_scale_in, double orig_ctx,
                      double ext_factor, double attn_factor, double beta_fast, double beta_slow) {
  STD_TORCH_CHECK(type >= 0 && type <= 2, "strata: rope scaling type is 0 none, 1 linear, 2 yarn");
  sk::RopeScaling r;
  r.type = static_cast<sk::RopeScalingType>(type);
  r.freq_base = freq_base;
  r.factor = factor;
  r.freq_scale_in = freq_scale_in;
  r.orig_ctx = orig_ctx;
  r.ext_factor = ext_factor;
  r.attn_factor = attn_factor;
  r.beta_fast = beta_fast;
  r.beta_slow = beta_slow;
  sk::rope_scaling_set(r);
}

// x/out [rows, head_dim] (x may be out); positions int32 [rows], one per row (device, live through graph replay).
void rope_apply(const Tensor& x, Tensor& out, int64_t rows, int64_t head_dim, int64_t n_rot,
                const Tensor& positions) {
  need(x, ST::Float, rows * head_dim, "x");
  need(out, ST::Float, rows * head_dim, "out");
  need(positions, ST::Int, rows, "positions");
  Guard g(x);
  sk::native_rope_apply(cf(x), mf(out), static_cast<int>(rows), static_cast<int>(head_dim), static_cast<int>(n_rot),
                        sk::rope_scaling(), static_cast<const int*>(positions.data_ptr()), cur_stream(x));
}

// norm + rope in one launch; x rows are in_stride apart, out rows head_dim apart.
void qsa_rms_norm_rope(const Tensor& x, int64_t in_stride, const Tensor& gamma, Tensor& out, int64_t rows,
                       int64_t head_dim, int64_t n_rot, double eps, const Tensor& positions) {
  need(x, ST::Float, (rows - 1) * in_stride + head_dim, "x");
  need(gamma, ST::Float, head_dim, "gamma");
  need(out, ST::Float, rows * head_dim, "out");
  need(positions, ST::Int, rows, "positions");
  Guard g(x);
  sk::native_qsa_rms_norm_rope(cf(x), static_cast<int>(in_stride), cf(gamma), mf(out), static_cast<int>(rows),
                               static_cast<int>(head_dim), static_cast<int>(n_rot), static_cast<float>(eps),
                               sk::rope_scaling(), static_cast<const int*>(positions.data_ptr()), cur_stream(x));
}

bool norm_rope_usable(int64_t head_dim, int64_t n_rot) {
  return sk::native_norm_rope_usable(static_cast<int>(head_dim), static_cast<int>(n_rot));
}

// ---- native MoE combine (--native-moe-combine) ----------------------------------------------------------------

// parts [n_tok, k, n_embd], weights [n_tok, k], shared/output [n_tok, n_embd]; n_tok 1 = the pinned single call.
void moe_combine(const Tensor& parts, const Tensor& weights, const std::optional<Tensor>& shared, Tensor& output,
                 int64_t n_embd, int64_t k, int64_t n_tok) {
  need(parts, ST::Float, n_tok * k * n_embd, "parts");
  need(weights, ST::Float, n_tok * k, "weights");
  if (shared.has_value()) need(*shared, ST::Float, n_tok * n_embd, "shared");
  need(output, ST::Float, n_tok * n_embd, "output");
  Guard g(parts);
  if (n_tok == 1)
    sk::native_moe_combine(cf(parts), cf(weights), opt_cf(shared), mf(output), n_embd, k, cur_stream(parts));
  else
    sk::native_moe_combine_multi(cf(parts), cf(weights), opt_cf(shared), mf(output), n_embd, k,
                                 static_cast<int>(n_tok), cur_stream(parts));
}

// ---- native MMVQ (GGUF quant GEMV, decode) --------------------------------------------------------------------

bool mmvq_supported(int64_t ggml_type) { return sk::native_mmvq_supported(static_cast<int>(ggml_type)); }

int64_t mmvq_weight_bytes(int64_t ggml_type, int64_t n_in, int64_t n_out) {
  return static_cast<int64_t>(
      sk::native_mmvq_weight_bytes(static_cast<int>(ggml_type), static_cast<int>(n_in), static_cast<int>(n_out)));
}

int64_t q8_1_bytes(int64_t n_in, int64_t ncols) {
  return static_cast<int64_t>(sk::native_q8_1_bytes(static_cast<int>(n_in), static_cast<int>(ncols)));
}

// x [ncols, n_in] -> Q8_1 blocks in x_q8_1 (uint8, q8_1_bytes).
void quantize_q8_1(const Tensor& x, Tensor& x_q8_1, int64_t n_in, int64_t ncols) {
  need(x, ST::Float, n_in * ncols, "x");
  need_bytes(x_q8_1, q8_1_bytes(n_in, ncols), "x_q8_1");
  Guard g(x);
  sk::native_quantize_q8_1(cf(x), x_q8_1.mutable_data_ptr(), static_cast<int>(n_in), static_cast<int>(ncols),
                           cur_stream(x));
}

void swiglu_quantize_q8_1(const Tensor& gate, const Tensor& up, Tensor& x_q8_1, int64_t n_in, int64_t ncols) {
  need(gate, ST::Float, n_in * ncols, "gate");
  need(up, ST::Float, n_in * ncols, "up");
  need_bytes(x_q8_1, q8_1_bytes(n_in, ncols), "x_q8_1");
  Guard g(gate);
  sk::native_swiglu_quantize_q8_1(cf(gate), cf(up), x_q8_1.mutable_data_ptr(), static_cast<int>(n_in),
                                  static_cast<int>(ncols), cur_stream(gate));
}

// The interleaved-activation path (Strata fork F4) for 2..4 columns: native_mmvq_il reads one 16-byte position of
// every column per load and is bitwise native_mmvq's output (native_mmvq.hpp). tetnic 10-16: the verify windows'
// IQ4_XS projections took 12.1 ms per 4-row window vs 4.45 ms for 1 row with the per-column layout. The interleaved
// copy goes to a fixed per-device scratch (allocated on first use, which is an eager call: the runner's segments run
// eagerly before any capture), so a captured graph keeps a stable address. Knob VLLM_STRATA_MMVQ_IL (1 = on).
namespace {
constexpr std::size_t kIlScratchBytes = 1 << 20;
bool mmvq_il_on() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_STRATA_MMVQ_IL");
    return v == nullptr || v[0] != '0';
  }();
  return on;
}
void* il_scratch(void* stream) {
  static void* buf[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  if (buf[dev] == nullptr) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    // never allocate inside a capture: the caller falls back to native_mmvq for that call
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) != cudaSuccess ||
        st != cudaStreamCaptureStatusNone)
      return nullptr;
    if (cudaMalloc(&buf[dev], kIlScratchBytes) != cudaSuccess) {
      buf[dev] = nullptr;
      return nullptr;
    }
  }
  return buf[dev];
}
}  // namespace

// weights: unmodified row-major GGUF blocks (n_out rows of n_in); y [ncols, n_out].
void mmvq(int64_t ggml_type, const Tensor& weights, const Tensor& x_q8_1, Tensor& y, int64_t n_in, int64_t n_out,
          int64_t ncols) {
  STD_TORCH_CHECK(sk::native_mmvq_supported(static_cast<int>(ggml_type)), "strata: mmvq has no kernel for ggml type ",
                  ggml_type);
  STD_TORCH_CHECK(ncols >= 1 && ncols <= 8, "strata: mmvq takes 1..8 columns");
  need_bytes(weights, mmvq_weight_bytes(ggml_type, n_in, n_out), "weights");
  need_bytes(x_q8_1, q8_1_bytes(n_in, ncols), "x_q8_1");
  need(y, ST::Float, n_out * ncols, "y");
  Guard g(y);
  const int ty = static_cast<int>(ggml_type), ni = static_cast<int>(n_in), no = static_cast<int>(n_out),
            nc = static_cast<int>(ncols);
  if (nc >= 2 && mmvq_il_on() && sk::native_mmvq_il_supported(ty, nc, no) &&
      sk::native_q8_1_il_bytes(ni, nc) <= kIlScratchBytes) {
    if (void* xil = il_scratch(cur_stream(y))) {
      sk::native_q8_1_interleave(x_q8_1.data_ptr(), xil, ni, nc, cur_stream(y));
      sk::native_mmvq_il(ty, weights.data_ptr(), x_q8_1.data_ptr(), xil, mf(y), ni, no, nc, cur_stream(y));
      return;
    }
  }
  sk::native_mmvq(ty, weights.data_ptr(), x_q8_1.data_ptr(), mf(y), ni, no, nc, cur_stream(y));
}

// ---- router: softmax over all experts, stable top-k, clamp-renormalize -------------------------------------------
// The shape comes from the model (GGUF expert_count / expert_used_count; Claude 12-09, Daniel: one code path for
// Flash-Next and Qwen4-35B-A3B, sizing open to other MoE models). Flash-Next's 512 x 10 keeps the native warp kernel
// (unchanged bits); any other shape runs the general router_top10 kernel, which takes both at runtime.

void router_top10(const Tensor& logits, Tensor& ids, Tensor& weights, int64_t n_tok, int64_t n_expert, int64_t k) {
  STD_TORCH_CHECK(n_expert >= 1 && k >= 1 && k <= n_expert, "strata: router shape n_expert=", n_expert, " k=", k);
  need(logits, ST::Float, n_expert * n_tok, "logits");
  need(ids, ST::Int, k * n_tok, "ids");
  need(weights, ST::Float, k * n_tok, "weights");
  Guard g(logits);
  int32_t* id = static_cast<int32_t*>(ids.mutable_data_ptr());
  if (n_expert == 512 && k == 10) {
    if (n_tok == 1)
      sk::native_router_top10(cf(logits), id, mf(weights), cur_stream(logits));
    else
      sk::native_router_top10_multi(cf(logits), id, mf(weights), static_cast<int>(n_tok), cur_stream(logits));
  } else {
    sk::router_top10(cf(logits), static_cast<int>(n_tok), static_cast<int>(n_expert), static_cast<int>(k), id,
                     mf(weights), cur_stream(logits));
  }
}


// ---- batch B1: QSA decode path over the int8 KV (--kv int8), Hadamard rotation, bf16 projections ---------------

// QsaShapes as one int list, in the struct's order:
// [n_head, n_head_kv, head_dim, n_rot, idx_n_head, idx_dim, idx_block, idx_top_k, page_size].
sk::QsaShapes qsa_shapes(const std::vector<int64_t>& v) {
  STD_TORCH_CHECK(v.size() == 9, "strata: QSA shapes are 9 ints (n_head, n_head_kv, head_dim, n_rot, idx_n_head, ",
                  "idx_dim, idx_block, idx_top_k, page_size)");
  sk::QsaShapes s;
  s.n_head = v[0];
  s.n_head_kv = v[1];
  s.head_dim = v[2];
  s.n_rot = v[3];
  s.idx_n_head = v[4];
  s.idx_dim = v[5];
  s.idx_block = v[6];
  s.idx_top_k = v[7];
  s.page_size = v[8];
  return s;
}

uint16_t* mh(const Tensor& t) { return static_cast<uint16_t*>(t.mutable_data_ptr()); }
const uint16_t* ch(const Tensor& t) { return static_cast<const uint16_t*>(t.data_ptr()); }
int32_t* mi(const Tensor& t) { return static_cast<int32_t*>(t.mutable_data_ptr()); }
const int32_t* ci(const Tensor& t) { return static_cast<const int32_t*>(t.data_ptr()); }

// x [ncols, n_in] f32, w [n_out, n_in] bf16 -> y [ncols, n_out] (the --native-bf16 projections: router, alpha/beta,
// indexer q/k, PLE value).
void bf16_gemv(const Tensor& x, const Tensor& w, Tensor& y, int64_t n_in, int64_t n_out, int64_t ncols) {
  need(x, ST::Float, n_in * ncols, "x");
  need(w, ST::BFloat16, n_in * n_out, "w");
  need(y, ST::Float, n_out * ncols, "y");
  Guard g(x);
  if (ncols == 1)
    sk::bf16_gemv_fp32_mmvf(cf(x), ch(w), mf(y), n_in, n_out, cur_stream(x));
  else
    sk::bf16_gemv_fp32_mmvf_cols(cf(x), ch(w), mf(y), n_in, n_out, static_cast<int>(ncols), cur_stream(x));
}

// Orthonormal Walsh-Hadamard over rows of 256 (scale 1/16), in place: the int8 KV's rotation of q, k, v and attn.
void fwht256_(Tensor& x, int64_t n_rows) {
  need(x, ST::Float, n_rows * 256, "x");
  Guard g(x);
  sk::fwht256_inplace_cuda(mf(x), n_rows, cur_stream(x));
}

// Host: the step record (pos, n_kv, n_bid, width) for position `pos`, into a CPU int32 tensor (pinned for graphs).
void qsa_step_fill(Tensor& step, int64_t pos, const std::vector<int64_t>& shapes) {
  STD_TORCH_CHECK(step.is_cpu() && step.is_contiguous() && step.scalar_type() == ST::Int &&
                      step.numel() >= sk::kStepCount,
                  "strata: step is a CPU int32 tensor of 4");
  sk::qsa_step_fill(mi(step), pos, qsa_shapes(shapes));
}

int64_t qsa_decode_attn_scratch_floats(int64_t cap, const std::vector<int64_t>& shapes) {
  return static_cast<int64_t>(sk::qsa_decode_attn_scratch_floats(cap, qsa_shapes(shapes)));
}

// Pools [page][kv_head][page_size][head_dim]: k_q/v_q int8 codes, k_scale/v_scale fp16 per 64 values.
void kv_pools_check(const Tensor& k_q, const Tensor& v_q, const Tensor& k_scale, const Tensor& v_scale,
                    const Tensor& page_table, const sk::QsaShapes& s) {
  const int64_t cell = s.n_head_kv * s.head_dim;
  need(k_q, ST::Char, cell * s.page_size, "k_q");
  need(v_q, ST::Char, k_q.numel(), "v_q");
  need(k_scale, ST::Half, k_q.numel() / sk::KV_Q8_GROUP, "k_scale");
  need(v_scale, ST::Half, k_q.numel() / sk::KV_Q8_GROUP, "v_scale");
  need(page_table, ST::Int, 1, "page_table");
  // every page the table can name must exist in the pools
  STD_TORCH_CHECK(k_q.numel() % (cell * s.page_size) == 0, "strata: k_q is not whole pages");
}

void kv_append_q8_step(Tensor& k_q, Tensor& v_q, Tensor& k_scale, Tensor& v_scale, const Tensor& page_table,
                       const Tensor& step, const Tensor& kcur, const Tensor& vcur, const std::vector<int64_t>& shapes) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  need(step, ST::Int, sk::kStepCount, "step");
  need(kcur, ST::Float, s.n_head_kv * s.head_dim, "kcur");
  need(vcur, ST::Float, s.n_head_kv * s.head_dim, "vcur");
  Guard g(k_q);
  sk::kv_append_q8_step(static_cast<int8_t*>(k_q.mutable_data_ptr()), static_cast<int8_t*>(v_q.mutable_data_ptr()),
                        mh(k_scale), mh(v_scale), ci(page_table), ci(step), cf(kcur), cf(vcur), s, cur_stream(k_q));
}

// The selected cells (ids, step[width] of them) dequantized to fp16 scratch [max_ids][kv_head][head_dim].
void kv_gather_q8_step(const Tensor& k_q, const Tensor& v_q, const Tensor& k_scale, const Tensor& v_scale,
                       const Tensor& page_table, const Tensor& ids, const Tensor& step, int64_t max_ids,
                       const std::vector<int64_t>& shapes, Tensor& k_scratch, Tensor& v_scratch) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  need(ids, ST::Int, max_ids, "ids");
  need(step, ST::Int, sk::kStepCount, "step");
  need(k_scratch, ST::Half, max_ids * s.n_head_kv * s.head_dim, "k_scratch");
  need(v_scratch, ST::Half, max_ids * s.n_head_kv * s.head_dim, "v_scratch");
  Guard g(k_q);
  sk::kv_gather_q8_step(static_cast<const int8_t*>(k_q.data_ptr()), static_cast<const int8_t*>(v_q.data_ptr()),
                        ch(k_scale), ch(v_scale), ci(page_table), ci(ids), ci(step), max_ids, s, mh(k_scratch),
                        mh(v_scratch), cur_stream(k_q));
}

// tetnic: KV streaming for the QSA layers (Strata's --kv-resident, kv_stream.hpp): the authoritative INT8 K/V in
// pinned host tensors (identity layout [block][kv_head][page_size][head_dim], device-mapped), the VRAM pools a set of
// n_slots pages, page_table a residency map (block -> slot or -1). The map's other arrays live in one int32 tensor:
// ctl (kKvCtlInts, first: its u64 counters need 8-byte alignment) | slot_block | slot_stamp | slot_ref | miss_block |
// miss_slot (n_slots each).
int64_t kv_stream_map_ints(int64_t n_slots) { return 5 * n_slots + sk::kKvCtlInts; }

namespace {
template <typename T>
T* host_dev(const Tensor& h, const char* what) {
  STD_TORCH_CHECK(h.is_cpu() && h.is_contiguous(), "strata: ", what, " must be a pinned contiguous CPU tensor");
  void* d = nullptr;
  const auto e = cudaHostGetDevicePointer(&d, h.mutable_data_ptr(), 0);
  STD_TORCH_CHECK(e == cudaSuccess, "strata: ", what, " is not device-mapped: ", cudaGetErrorString(e));
  return static_cast<T*>(d);
}

sk::KvHostPools host_q8(const Tensor& hk_q, const Tensor& hv_q, const Tensor& hk_s, const Tensor& hv_s) {
  sk::KvHostPools h;
  h.k_q = host_dev<int8_t>(hk_q, "host k_q");
  h.v_q = host_dev<int8_t>(hv_q, "host v_q");
  h.k_scale = host_dev<uint16_t>(hk_s, "host k_scale");
  h.v_scale = host_dev<uint16_t>(hv_s, "host v_scale");
  return h;
}

sk::KvStreamMap stream_map(const Tensor& page_table, const Tensor& map, int64_t n_slots) {
  need(page_table, ST::Int, 1, "page_table");
  need(map, ST::Int, kv_stream_map_ints(n_slots), "stream map");
  sk::KvStreamMap m;
  int32_t* b = mi(map) + sk::kKvCtlInts;
  m.page_table = mi(page_table);
  m.slot_block = b;
  m.slot_stamp = b + n_slots;
  m.slot_ref = b + 2 * n_slots;
  m.miss_block = b + 3 * n_slots;
  m.miss_slot = b + 4 * n_slots;
  m.ctl = mi(map);
  m.n_blocks = page_table.numel();
  m.n_slots = n_slots;
  return m;
}

sk::QsaAttnPools slot_pools(const Tensor& k_q, const Tensor& v_q, const Tensor& k_scale, const Tensor& v_scale,
                            const Tensor& page_table) {
  sk::QsaAttnPools p;
  p.k_q = static_cast<const int8_t*>(k_q.data_ptr());
  p.v_q = static_cast<const int8_t*>(v_q.data_ptr());
  p.k_scale = ch(k_scale);
  p.v_scale = ch(v_scale);
  p.page_table = ci(page_table);
  return p;
}
}  // namespace

// kv_append_q8_step with the host copy: the cell goes to the host copy always, to its slot only if resident.
void kv_append_q8_step_host(Tensor& k_q, Tensor& v_q, Tensor& k_scale, Tensor& v_scale, const Tensor& page_table,
                            const Tensor& step, const Tensor& kcur, const Tensor& vcur,
                            const std::vector<int64_t>& shapes, const Tensor& hk_q, const Tensor& hv_q,
                            const Tensor& hk_s, const Tensor& hv_s) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  need(step, ST::Int, sk::kStepCount, "step");
  need(kcur, ST::Float, s.n_head_kv * s.head_dim, "kcur");
  need(vcur, ST::Float, s.n_head_kv * s.head_dim, "vcur");
  Guard g(k_q);
  const auto h = host_q8(hk_q, hv_q, hk_s, hv_s);
  sk::kv_append_q8_step(static_cast<int8_t*>(k_q.mutable_data_ptr()), static_cast<int8_t*>(v_q.mutable_data_ptr()),
                        mh(k_scale), mh(v_scale), ci(page_table), ci(step), cf(kcur), cf(vcur), s, cur_stream(k_q),
                        &h);
}

// Make the blocks the n_q queries' selections name (ids [n_q][cap]) resident in the slot pools. Capturable.
void kv_stream_resolve_q8(Tensor& page_table, Tensor& map, int64_t n_slots, Tensor& k_q, Tensor& v_q,
                          Tensor& k_scale, Tensor& v_scale, const Tensor& hk_q, const Tensor& hv_q,
                          const Tensor& hk_s, const Tensor& hv_s, const Tensor& ids, const Tensor& steps,
                          int64_t n_q, int64_t cap, const std::vector<int64_t>& shapes) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  STD_TORCH_CHECK(k_q.numel() == n_slots * s.n_head_kv * s.page_size * s.head_dim,
                  "strata: kv_stream_resolve: the slot pools must hold n_slots pages");
  need(ids, ST::Int, n_q * cap, "ids");
  need(steps, ST::Int, n_q * sk::kStepCount, "steps");
  Guard g(k_q);
  sk::kv_stream_resolve(stream_map(page_table, map, n_slots), slot_pools(k_q, v_q, k_scale, v_scale, page_table),
                        host_q8(hk_q, hv_q, hk_s, hv_s), sk::kKvInt8, ci(ids), ci(steps), n_q, cap, s,
                        cur_stream(k_q));
}

void kv_stream_reset(Tensor& page_table, Tensor& map, int64_t n_slots) {
  Guard g(page_table);
  sk::kv_stream_reset(stream_map(page_table, map, n_slots), cur_stream(page_table));
}

// [misses, lookups, calls, overflow] (synchronous)
std::vector<int64_t> kv_stream_counters(Tensor& page_table, Tensor& map, int64_t n_slots) {
  Guard g(page_table);
  const auto c = sk::kv_stream_counters(stream_map(page_table, map, n_slots));
  return {static_cast<int64_t>(c.misses), static_cast<int64_t>(c.lookups), static_cast<int64_t>(c.calls),
          c.overflow ? 1 : 0};
}

// The first n_blocks blocks of the host copy into an identity-layout VRAM pool (the prompt path's staging).
void kv_stage_from_host_q8(Tensor& k_q, Tensor& v_q, Tensor& k_scale, Tensor& v_scale, const Tensor& page_table,
                           const Tensor& hk_q, const Tensor& hv_q, const Tensor& hk_s, const Tensor& hv_s,
                           int64_t n_blocks, const std::vector<int64_t>& shapes) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  STD_TORCH_CHECK(k_q.numel() >= n_blocks * s.n_head_kv * s.page_size * s.head_dim,
                  "strata: kv_stage_from_host: the staging pool is smaller than n_blocks pages");
  Guard g(k_q);
  sk::kv_stage_from_host(slot_pools(k_q, v_q, k_scale, v_scale, page_table), host_q8(hk_q, hv_q, hk_s, hv_s),
                         sk::kKvInt8, n_blocks, s, cur_stream(k_q));
}

// Split-K decode attention straight from the int8 pools over the selected cells; q/attn [n_head, head_dim].
void qsa_decode_attn_step(const Tensor& q, const Tensor& k_q, const Tensor& v_q, const Tensor& k_scale,
                          const Tensor& v_scale, const Tensor& page_table, const Tensor& ids, const Tensor& step,
                          int64_t cap, const std::vector<int64_t>& shapes, Tensor& scratch, Tensor& attn) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  need(q, ST::Float, s.n_head * s.head_dim, "q");
  need(ids, ST::Int, cap, "ids");
  need(step, ST::Int, sk::kStepCount, "step");
  need(scratch, ST::Float, static_cast<int64_t>(sk::qsa_decode_attn_scratch_floats(cap, s)), "scratch");
  need(attn, ST::Float, s.n_head * s.head_dim, "attn");
  Guard g(q);
  sk::QsaAttnPools p;
  p.k_q = static_cast<const int8_t*>(k_q.data_ptr());
  p.v_q = static_cast<const int8_t*>(v_q.data_ptr());
  p.k_scale = ch(k_scale);
  p.v_scale = ch(v_scale);
  p.page_table = ci(page_table);
  sk::qsa_decode_attn_step(cf(q), p, ci(ids), ci(step), cap, s, mf(scratch), mf(attn), cur_stream(q));
}

// Indexer: one raw key (idx_dim, never normed or rotated) appended at step[pos] (+ pos_base); pools a block on
// completion. tail [idx_block-1, idx_dim], dead [idx_dim], pooled [max_cells/idx_block + 1, idx_dim], block_pos [1].
void qsa_indexer_append(const Tensor& raw, const Tensor& step, int64_t pos_base, const Tensor& gamma, double eps,
                        Tensor& tail, Tensor& dead, Tensor& pooled, Tensor& block_pos, int64_t max_cells,
                        const std::vector<int64_t>& shapes) {
  const auto s = qsa_shapes(shapes);
  need(raw, ST::Float, s.idx_dim, "raw");
  need(step, ST::Int, sk::kStepCount, "step");
  need(gamma, ST::Float, s.idx_dim, "gamma");
  need(tail, ST::Float, (s.idx_block - 1) * s.idx_dim, "tail");
  need(dead, ST::Float, s.idx_dim, "dead");
  need(pooled, ST::Float, (max_cells / s.idx_block + 1) * s.idx_dim, "pooled");
  need(block_pos, ST::Int, 1, "block_pos");
  Guard g(raw);
  sk::QsaIndexerBuffers b;
  b.tail = mf(tail);
  b.dead = mf(dead);
  b.pooled = mf(pooled);
  b.block_pos = mi(block_pos);
  sk::native_qsa_indexer_append(cf(raw), ci(step) + sk::kStepPos, static_cast<int32_t>(pos_base), cf(gamma),
                                static_cast<float>(eps), b, s, max_cells, sk::rope_scaling(), cur_stream(raw));
}

// Block scores [nq, max_blocks] for nq queries (q_idx [nq, idx_n_head, idx_dim], steps [nq, 4]).
void qsa_block_scores(const Tensor& pooled, const Tensor& dead, const Tensor& q_idx, const Tensor& steps, int64_t nq,
                      int64_t max_blocks, const std::vector<int64_t>& shapes, Tensor& scores) {
  const auto s = qsa_shapes(shapes);
  need(pooled, ST::Float, max_blocks * s.idx_dim, "pooled");
  need(dead, ST::Float, s.idx_dim, "dead");
  need(q_idx, ST::Float, nq * s.idx_n_head * s.idx_dim, "q_idx");
  need(steps, ST::Int, nq * sk::kStepCount, "steps");
  need(scores, ST::Float, nq * max_blocks, "scores");
  Guard g(pooled);
  sk::qsa_block_scores(cf(pooled), cf(dead), cf(q_idx), ci(steps), nq, max_blocks, s, mf(scores), cur_stream(pooled));
}

// The selected cells, ascending, ids [nq, cap].
void qsa_block_topk(const Tensor& scores, const Tensor& steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const std::vector<int64_t>& shapes, Tensor& ids) {
  const auto s = qsa_shapes(shapes);
  need(scores, ST::Float, nq * max_blocks, "scores");
  need(steps, ST::Int, nq * sk::kStepCount, "steps");
  need(ids, ST::Int, nq * cap, "ids");
  Guard g(scores);
  sk::qsa_block_topk(cf(scores), ci(steps), nq, max_blocks, cap, s, mi(ids), cur_stream(scores));
}


// ---- batch B2: hyper-connection, PLE, shared expert, embeddings, grouped native experts --------------------------
//
// The single-token decode (reference/layer.cpp) and the verify window (Strata's core/verify.cpp, which serves every
// decode under --spec) use the same kernels; the window forms take 1..8 tokens and are bitwise the single-token ones.

bool on_cpu(const Tensor& t) { return t.get_device_index() < 0 || !t.is_cuda(); }

void need_cpu(const Tensor& t, ST dt, int64_t min_numel, const char* what) {
  STD_TORCH_CHECK(on_cpu(t), "strata: ", what, " must be a CPU tensor");
  STD_TORCH_CHECK(t.is_contiguous(), "strata: ", what, " must be contiguous");
  STD_TORCH_CHECK(t.scalar_type() == dt, "strata: ", what, " has the wrong dtype");
  STD_TORCH_CHECK(t.numel() >= min_numel, "strata: ", what, " has ", t.numel(), " elements, needs ", min_numel);
}

// Two device spans that must not overlap (the kernels document it; a binding can pass the same buffer twice).
void disjoint(const Tensor& a, const Tensor& b, const char* what) {
  const auto* pa = static_cast<const uint8_t*>(a.data_ptr());
  const auto* pb = static_cast<const uint8_t*>(b.data_ptr());
  const auto na = static_cast<size_t>(a.numel()) * a.element_size();
  const auto nb = static_cast<size_t>(b.numel()) * b.element_size();
  STD_TORCH_CHECK(pa + na <= pb || pb + nb <= pa, "strata: ", what, " must not overlap");
}

void need_window(int64_t n_tok, const char* what) {
  STD_TORCH_CHECK(n_tok >= 1 && n_tok <= sk::kFusedGrMaxT, "strata: ", what, " takes 1..", sk::kFusedGrMaxT, " tokens");
}

const uint16_t* opt_ch(const std::optional<Tensor>& t) { return t.has_value() ? ch(*t) : nullptr; }
float* opt_mf(const std::optional<Tensor>& t) { return t.has_value() ? mf(*t) : nullptr; }

// --native precision switches. Set before any graph capture; captured graphs keep the kernels they captured.
void set_native_precision(bool gr_native_mmvf, bool gr_fp32_activations, bool ple_native_bf16, bool ple_native_postops,
                          bool shared_native_bf16) {
  sk::gr_set_native_mmvf(gr_native_mmvf);
  sk::gr_set_fp32_activations(gr_fp32_activations);
  sk::ple_set_native_bf16(ple_native_bf16);
  sk::ple_set_native_postops(ple_native_postops);
  sk::shared_expert_set_native_bf16(shared_native_bf16);
}

// Hyper-connection: the residual is a stack of hc streams of n_embd (R [hc, n_embd] per token). Weights are bf16.
sk::GrShapes gr_shapes(int64_t n_embd, int64_t hc, int64_t hc_lr) {
  STD_TORCH_CHECK(n_embd > 0 && hc > 0 && hc_lr > 0, "strata: hyper-connection shapes must be positive");
  sk::GrShapes s;
  s.n_embd = n_embd;
  s.hc = hc;
  s.hc_lr = hc_lr;
  return s;
}

void gr_weights_check(const Tensor& w_norm, const Tensor& w_down, const Tensor& w_up,
                      const std::optional<Tensor>& w_inject, int64_t n_embd, int64_t hc, int64_t hc_lr) {
  need(w_norm, ST::Float, hc * n_embd, "w_norm");
  need(w_down, ST::BFloat16, hc_lr * hc * n_embd, "w_down");
  need(w_up, ST::BFloat16, hc * n_embd * hc_lr, "w_up");
  if (w_inject.has_value()) need(*w_inject, ST::BFloat16, hc * hc * n_embd, "w_inject");
}

int64_t gr_workspace_bytes(int64_t n_embd, int64_t hc, int64_t hc_lr) {
  return static_cast<int64_t>(sk::gr_workspace_bytes(gr_shapes(n_embd, hc, hc_lr)));
}

// One token: mixed [n_embd], inject [hc] (written only with w_inject; the final mixer has none).
void gr_read(const Tensor& R, const Tensor& w_norm, const Tensor& w_down, const Tensor& w_up,
             const std::optional<Tensor>& w_inject, double eps, int64_t n_embd, int64_t hc, int64_t hc_lr,
             Tensor& workspace, Tensor& mixed, const std::optional<Tensor>& inject) {
  const auto s = gr_shapes(n_embd, hc, hc_lr);
  need(R, ST::Float, hc * n_embd, "R");
  gr_weights_check(w_norm, w_down, w_up, w_inject, n_embd, hc, hc_lr);
  need_bytes(workspace, gr_workspace_bytes(n_embd, hc, hc_lr), "workspace");
  need(mixed, ST::Float, n_embd, "mixed");
  STD_TORCH_CHECK(w_inject.has_value() == inject.has_value(), "strata: gr_read: inject is written iff w_inject is given");
  if (inject.has_value()) need(*inject, ST::Float, hc, "inject");
  Guard g(R);
  sk::GrWorkspace ws;
  sk::gr_workspace_init(s, workspace.mutable_data_ptr(), ws);
  sk::gr_read(cf(R), cf(w_norm), ch(w_down), ch(w_up), opt_ch(w_inject), static_cast<float>(eps), s, ws, mf(mixed),
              opt_mf(inject), cur_stream(R));
}

// R_out[t] = R[t] + block_out[t] * 2 sigmoid(inject[t] / hc) per stream; R_out may be R (in place).
void gr_write(const Tensor& R, const Tensor& block_out, const Tensor& inject, Tensor& R_out, int64_t n_embd,
              int64_t hc, int64_t hc_lr, int64_t n_tok) {
  const auto s = gr_shapes(n_embd, hc, hc_lr);
  need_window(n_tok, "gr_write");
  need(R, ST::Float, n_tok * hc * n_embd, "R");
  need(block_out, ST::Float, n_tok * n_embd, "block_out");
  need(inject, ST::Float, n_tok * hc, "inject");
  need(R_out, ST::Float, n_tok * hc * n_embd, "R_out");
  Guard g(R);
  if (n_tok == 1)
    sk::gr_write(cf(R), cf(block_out), cf(inject), s, mf(R_out), cur_stream(R));
  else
    sk::gr_write_multi(cf(R), cf(block_out), cf(inject), s, mf(R_out), static_cast<int>(n_tok), cur_stream(R));
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) { return sk::fused_gr_supported(n_embd, hc, hc_lr); }

// Picks this card's fastest bitwise-equal read variant once (Strata's Verifier::init does the same); returns it.
int64_t fused_gr_check() {
  sk::fused_gr_check();
  return sk::fused_gr_variant();
}

// The read in two kernels with the previous half's write folded in (apply): per token t,
// R[t] += bo_prev[t] * 2 sigmoid(inj_prev[t] / hc), then mixed[t] / inject_out[t] as gr_read. R is updated in
// place. lo [n_tok, hc_lr] and rs [n_tok, hc] are scratch; a window (n_tok > 1) also needs xn_scratch.
// tetnic 2026-12-13: GPU timestamps for profiling where CUPTI does not work (V100 + our driver: nsys and
// torch.profiler fail). gpu_stamp(buf, i) writes %globaltimer (ns) into buf[i] at that point of the stream; it is an
// ordinary kernel, so it is graph-safe and can sit between any two ops. gr_stamp_into(buf, i0) makes fused_gr_read's
// multi-token read stamp buf[i0] after its norm and buf[i0 + 1] after its down projection (an empty buf: off).
static unsigned long long* g_gr_stamp = nullptr;
static int g_gr_stamp_i0 = 0;
void gpu_stamp_op(Tensor& buf, int64_t i) {
  STD_TORCH_CHECK(buf.scalar_type() == ST::Long && i >= 0 && i < buf.numel(),
                  "strata: gpu_stamp needs an int64 buffer and an index inside it");
  Guard g(buf);
  sk::gpu_stamp(static_cast<unsigned long long*>(buf.mutable_data_ptr()), static_cast<int>(i), cur_stream(buf));
}
void gr_stamp_into(Tensor& buf, int64_t i0) {
  if (buf.numel() == 0) {
    g_gr_stamp = nullptr;
    return;
  }
  STD_TORCH_CHECK(buf.scalar_type() == ST::Long && i0 >= 0 && i0 + 2 <= buf.numel(),
                  "strata: gr_stamp_into needs an int64 buffer with room for 2 stamps at i0");
  g_gr_stamp = static_cast<unsigned long long*>(buf.mutable_data_ptr());
  g_gr_stamp_i0 = static_cast<int>(i0);
}

void fused_gr_read(Tensor& R, const Tensor& w_norm, const Tensor& w_down, const Tensor& w_up,
                   const std::optional<Tensor>& w_inject, double eps, bool apply, const std::optional<Tensor>& bo_prev,
                   const std::optional<Tensor>& inj_prev, Tensor& lo, Tensor& rs,
                   const std::optional<Tensor>& inject_out, Tensor& mixed, int64_t n_embd, int64_t hc, int64_t hc_lr,
                   int64_t n_tok, const std::optional<Tensor>& xn_scratch,
                   const std::optional<Tensor>& q8_down_inject, const std::optional<Tensor>& q8_up) {
  STD_TORCH_CHECK(sk::fused_gr_supported(n_embd, hc, hc_lr), "strata: fused_gr_read has no kernel for n_embd ", n_embd,
                  ", hc ", hc, ", hc_lr ", hc_lr);
  need_window(n_tok, "fused_gr_read");
  need(R, ST::Float, n_tok * hc * n_embd, "R");
  gr_weights_check(w_norm, w_down, w_up, w_inject, n_embd, hc, hc_lr);
  need(lo, ST::Float, n_tok * hc_lr, "lo");
  need(rs, ST::Float, n_tok * hc, "rs");
  need(mixed, ST::Float, n_tok * n_embd, "mixed");
  STD_TORCH_CHECK(w_inject.has_value() == inject_out.has_value(),
                  "strata: fused_gr_read: inject_out is written iff w_inject is given");
  if (inject_out.has_value()) need(*inject_out, ST::Float, n_tok * hc, "inject_out");
  if (apply) {
    STD_TORCH_CHECK(bo_prev.has_value() && inj_prev.has_value(), "strata: fused_gr_read: apply needs bo_prev and inj_prev");
    need(*bo_prev, ST::Float, n_tok * n_embd, "bo_prev");
    need(*inj_prev, ST::Float, n_tok * hc, "inj_prev");
    if (inject_out.has_value()) disjoint(*inj_prev, *inject_out, "inj_prev and inject_out");
  }
  // the GGUF's Q8_0 projections, read as stored: down_inject is hc_lr down rows then hc inject rows of hc * n_embd
  const bool q8 = q8_down_inject.has_value();
  STD_TORCH_CHECK(q8 == q8_up.has_value(), "strata: fused_gr_read takes q8_down_inject and q8_up together");
  const int64_t q8_row = hc * n_embd / 32 * 34;
  if (q8) {
    need_bytes(*q8_down_inject, (hc_lr + (w_inject.has_value() ? hc : 0)) * q8_row, "q8_down_inject");
    need_bytes(*q8_up, hc * n_embd * (hc_lr / 32 * 34), "q8_up");
  }
  if (n_tok > 1 || q8) {
    STD_TORCH_CHECK(xn_scratch.has_value(), "strata: fused_gr_read over a window or from Q8_0 needs xn_scratch");
    need(*xn_scratch, ST::Float, n_tok * hc * n_embd, "xn_scratch");
  }
  Guard g(R);
  sk::FusedGrArgs a[sk::kFusedGrMaxT];
  for (int64_t t = 0; t < n_tok; ++t) {
    sk::FusedGrArgs& x = a[t];
    x.R = cf(R) + t * hc * n_embd;
    x.R_out = mf(R) + t * hc * n_embd;
    x.apply = apply;
    x.bo_prev = apply ? cf(*bo_prev) + t * n_embd : nullptr;
    x.inj_prev = apply ? cf(*inj_prev) + t * hc : nullptr;
    x.w_norm = cf(w_norm);
    x.w_down = ch(w_down);
    x.w_up = ch(w_up);
    x.w_inject = opt_ch(w_inject);
    x.eps = static_cast<float>(eps);
    x.lo = mf(lo) + t * hc_lr;
    x.rs = mf(rs) + t * hc;
    x.inject_out = inject_out.has_value() ? mf(*inject_out) + t * hc : nullptr;
    x.mixed = mf(mixed) + t * n_embd;
    x.n_embd = static_cast<int>(n_embd);
    if (q8) {
      const auto* di = static_cast<const uint8_t*>(q8_down_inject->data_ptr());
      x.q8_down = di;
      x.q8_inject = w_inject.has_value() ? di + hc_lr * q8_row : nullptr;
      x.q8_up = static_cast<const uint8_t*>(q8_up->data_ptr());
    }
  }
  // tetnic: one token takes the single-token read unless the caller passes xn_scratch, then the multi-token read (the
  // variant fused_gr_check chose on this card; its self-test checks it bit for bit against the single-token read)
  if (n_tok == 1 && !xn_scratch.has_value())
    sk::fused_gr_read(a[0], cur_stream(R));
  else
    sk::fused_gr_read_multi(a, static_cast<int>(n_tok), mf(*xn_scratch), cur_stream(R), g_gr_stamp, g_gr_stamp_i0);
}

// PLE (the one per-layer-embedding block, `blk.1`): fixed geometry, see ngram.hpp.
int64_t ple_block_scratch_bytes(int64_t n = 0) { return n > 0 ? static_cast<int64_t>(sk::ple_block_scratch_bytes(static_cast<int>(n))) : static_cast<int64_t>(sk::ple_block_scratch_bytes()); }

// One token. emb [n_embd] the gathered n-gram embedding, hidden [hc_dim] the residual stack, hist [NG_HIST, hc_dim]
// ROW-FASTEST (hist[row + NG_HIST * channel]) previous normalized rows. The key projection is either bf16
// (key_bf16 [hc_dim, n_embd]) or the GGUF's own blocks (key_native, ggml type key_native_type, with key_q8_1
// scratch); the canonical S2 key is not bound. result may be hidden (in place). Optional outputs export the
// block's stages (the parity test names the stage that diverged); none may overlap scratch.
void ple_block(const Tensor& emb, const Tensor& hidden, const Tensor& hist, const Tensor& value_bf16,
               const Tensor& norm_key, const Tensor& norm_query, const Tensor& norm_conv, const Tensor& conv1d_f16,
               const std::optional<Tensor>& key_bf16, const std::optional<Tensor>& key_native,
               int64_t key_native_type, const std::optional<Tensor>& key_q8_1, Tensor& scratch, Tensor& result,
               const std::optional<Tensor>& normalized, const std::optional<Tensor>& key,
               const std::optional<Tensor>& value, const std::optional<Tensor>& gate,
               const std::optional<Tensor>& gated, const std::optional<Tensor>& conv) {
  STD_TORCH_CHECK(sk::ple_block_available(), "strata: the PLE block's CUDA path is not built");
  const int64_t HD = hist.numel() / sk::NG_HIST, N = HD / sk::NG_HC;
  need(emb, ST::Float, N, "emb");
  need(hidden, ST::Float, HD, "hidden");
  need(hist, ST::Float, sk::NG_HIST * HD, "hist");
  need(value_bf16, ST::BFloat16, N * N, "value_bf16");
  need(norm_key, ST::Float, HD, "norm_key");
  need(norm_query, ST::Float, HD, "norm_query");
  need(norm_conv, ST::Float, HD, "norm_conv");
  need(conv1d_f16, ST::Half, sk::PLE_CONV_KERNEL * HD, "conv1d_f16");
  STD_TORCH_CHECK(key_bf16.has_value() != key_native.has_value(),
                  "strata: ple_block takes exactly one key projection (key_bf16 or key_native)");
  need_bytes(scratch, ple_block_scratch_bytes(N), "scratch");
  need(result, ST::Float, HD, "result");
  sk::PleWeights w;
  w.value_bf16 = ch(value_bf16);
  w.norm_key = cf(norm_key);
  w.norm_query = cf(norm_query);
  w.norm_conv = cf(norm_conv);
  w.conv1d_f16 = ch(conv1d_f16);
  if (key_bf16.has_value()) {
    need(*key_bf16, ST::BFloat16, HD * N, "key_bf16");
    w.key_bf16 = ch(*key_bf16);
  } else {
    STD_TORCH_CHECK(key_q8_1.has_value(), "strata: ple_block with key_native needs key_q8_1 scratch");
    need_bytes(*key_native, mmvq_weight_bytes(key_native_type, N, HD), "key_native");
    need_bytes(*key_q8_1, q8_1_bytes(N, 1), "key_q8_1");
    disjoint(*key_q8_1, scratch, "key_q8_1 and scratch");
    w.key_native_data = key_native->data_ptr();
    w.key_native_type = static_cast<int>(key_native_type);
    w.key_native_q8_1 = key_q8_1->mutable_data_ptr();
  }
  sk::PleOut o;
  o.result = mf(result);
  const struct {
    const std::optional<Tensor>& t;
    float** dst;
    int64_t n;
    const char* what;
  } outs[] = {{normalized, &o.normalized, HD, "normalized"}, {key, &o.key, HD, "key"}, {value, &o.value, N, "value"},
              {gate, &o.gate, sk::NG_HC, "gate"}, {gated, &o.gated, HD, "gated"}, {conv, &o.conv, HD, "conv"}};
  for (const auto& x : outs) {
    if (!x.t.has_value()) continue;
    need(*x.t, ST::Float, x.n, x.what);
    *x.dst = mf(*x.t);
  }
  Guard g(emb);
  sk::ple_block(cf(emb), cf(hidden), cf(hist), w, o, scratch.mutable_data_ptr(), cur_stream(emb), (int)N);
}

// Shift the history one row and append normalized (once per token, after ple_block).
// The prompt path's PLE for T tokens at once (tetnic 10-16; Strata prefill.cpp does the same): the caller projects
// key (T x 10240) and value (T x 2560) as GEMMs, this applies the per-token arithmetic of T ple_block calls with the
// history advanced after each. key is normalized in place, hidden (T x 10240, R's rows) becomes the result,
// query_norm / gated (T x 10240) and gate (T x 4) are scratch, hist is advanced past the T tokens.
void ple_postops_batch(Tensor& key, Tensor& hidden, const Tensor& value, Tensor& hist, const Tensor& norm_key,
                       const Tensor& norm_query, const Tensor& norm_conv, const Tensor& conv1d_f16,
                       Tensor& query_norm, Tensor& gated, Tensor& gate, int64_t T, std::optional<Tensor> snap) {
  const int64_t N = value.size(1), HD = key.size(1);
  STD_TORCH_CHECK(T > 0, "strata: ple_postops_batch needs T > 0");
  need(key, ST::Float, T * HD, "key");
  need(hidden, ST::Float, T * HD, "hidden");
  need(value, ST::Float, T * N, "value");
  need(hist, ST::Float, sk::NG_HIST * HD, "hist");
  need(norm_key, ST::Float, HD, "norm_key");
  need(norm_query, ST::Float, HD, "norm_query");
  need(norm_conv, ST::Float, HD, "norm_conv");
  need(conv1d_f16, ST::Half, sk::PLE_CONV_KERNEL * HD, "conv1d_f16");
  need(query_norm, ST::Float, T * HD, "query_norm");
  need(gated, ST::Float, T * HD, "gated");
  need(gate, ST::Float, T * 4, "gate");
  sk::PleWeights w;
  w.norm_key = cf(norm_key);
  w.norm_query = cf(norm_query);
  w.norm_conv = cf(norm_conv);
  w.conv1d_f16 = ch(conv1d_f16);
  Guard g(hidden);
  if (snap.has_value()) {   // the bitwise variant (norms divide by the column count at run time, as per token)
    need(*snap, ST::Float, T * sk::NG_HIST * HD, "snap");
    sk::native_ple_postops_batch_snap(mf(key), mf(hidden), cf(value), mf(hist), w, mf(query_norm), mf(gated),
                                      mf(gate), static_cast<int>(T), mf(*snap), cur_stream(hidden), (int)N, (int)HD);
  } else {
    sk::native_ple_postops_batch(mf(key), mf(hidden), cf(value), mf(hist), w, mf(query_norm), mf(gated), mf(gate),
                                 static_cast<int>(T), cur_stream(hidden), (int)N, (int)HD);
  }
}

void ple_history_advance(Tensor& hist, const Tensor& normalized) {
  const int64_t HD = hist.numel() / sk::NG_HIST;
  const int64_t N = HD / sk::NG_HC;
  need(hist, ST::Float, sk::NG_HIST * HD, "hist");
  need(normalized, ST::Float, HD, "normalized");
  disjoint(hist, normalized, "hist and normalized");
  Guard g(hist);
  sk::ple_history_advance(mf(hist), cf(normalized), cur_stream(hist), (int)N);
}

// HOST: the sixteen PLE table rows per token from the artifact's hash. tokens [n], prev [n, 2] oldest first
// (-1 = none), out [n, 16]. Row indices are < 2^31 (16 heads of ~20M), so int32 holds them.
void ngram_rows(const Tensor& tokens, const Tensor& prev, Tensor& out, int64_t n_tok,
                const std::vector<int64_t>& ple_consts) {
  need_cpu(tokens, ST::Int, n_tok, "tokens");
  need_cpu(prev, ST::Int, n_tok * (sk::NGRAM_SIZE - 1), "prev");
  need_cpu(out, ST::Int, n_tok * sk::PLE_N_HEADS, "out");
  sk::PleConsts consts;
  if (ple_consts.size() == 36) {
    for (int i = 0; i < sk::NGRAM_SIZE; ++i) consts.mult[i] = static_cast<uint64_t>(ple_consts[i]);
    for (int i = 0; i < sk::PLE_N_HEADS; ++i) consts.vocab[i] = static_cast<uint64_t>(ple_consts[3 + i]);
    for (int i = 0; i < sk::PLE_N_HEADS; ++i) consts.offset[i] = static_cast<uint64_t>(ple_consts[19 + i]);
    consts.eos = static_cast<int32_t>(ple_consts[35]);
  } else {
    consts = sk::ple_artifact_consts();
  }
  sk::ngram_rows(ci(tokens), ci(prev), static_cast<int>(n_tok), consts, reinterpret_cast<uint32_t*>(mi(out)));
}

// Shared expert, 1..8 tokens, all three projections native GGUF (mmvq types). gate_inp_bf16 [n_embd] is the scalar
// gate; x_bf16 [n_tok, n_embd] is read only while the native bf16 gate is off. q8_1 scratch holds n_tok columns of
// max(n_embd, n_ff); x_q8_1_ready (optional) is x already quantized by quantize_q8_1.
void shared_expert(int64_t n_tok, const Tensor& x, const std::optional<Tensor>& x_bf16, int64_t gate_type,
                   const Tensor& gate_w, int64_t up_type, const Tensor& up_w, int64_t down_type, const Tensor& down_w,
                   Tensor& q8_1, const Tensor& gate_inp_bf16, Tensor& gate, Tensor& up, Tensor& g_out, Tensor& out,
                   int64_t n_embd, int64_t n_ff, const std::optional<Tensor>& x_q8_1_ready) {
  need_window(n_tok, "shared_expert");
  for (int64_t t : {gate_type, up_type, down_type})
    STD_TORCH_CHECK(sk::native_mmvq_supported(static_cast<int>(t)), "strata: shared_expert has no kernel for ggml type ",
                    t);
  need(x, ST::Float, n_tok * n_embd, "x");
  if (!sk::shared_expert_native_bf16_enabled()) {
    STD_TORCH_CHECK(x_bf16.has_value(), "strata: shared_expert needs x_bf16 while the native bf16 gate is off");
    need(*x_bf16, ST::BFloat16, n_tok * n_embd, "x_bf16");
  }
  need_bytes(gate_w, mmvq_weight_bytes(gate_type, n_embd, n_ff), "gate_w");
  need_bytes(up_w, mmvq_weight_bytes(up_type, n_embd, n_ff), "up_w");
  need_bytes(down_w, mmvq_weight_bytes(down_type, n_ff, n_embd), "down_w");
  need_bytes(q8_1, std::max(q8_1_bytes(n_embd, n_tok), q8_1_bytes(n_ff, n_tok)), "q8_1");
  need(gate_inp_bf16, ST::BFloat16, n_embd, "gate_inp_bf16");
  need(gate, ST::Float, n_tok * n_ff, "gate");
  need(up, ST::Float, n_tok * n_ff, "up");
  need(g_out, ST::Float, n_tok, "g");
  need(out, ST::Float, n_tok * n_embd, "out");
  if (x_q8_1_ready.has_value()) need_bytes(*x_q8_1_ready, q8_1_bytes(n_embd, n_tok), "x_q8_1_ready");
  Guard g(x);
  sk::NativeSharedWeights nw;
  nw.gate_type = static_cast<int>(gate_type);
  nw.up_type = static_cast<int>(up_type);
  nw.down_type = static_cast<int>(down_type);
  nw.gate_data = gate_w.data_ptr();
  nw.up_data = up_w.data_ptr();
  nw.down_data = down_w.data_ptr();
  nw.q8_1 = q8_1.mutable_data_ptr();
  sk::shared_expert_multi(static_cast<int>(n_tok), cf(x), opt_ch(x_bf16), nw, ch(gate_inp_bf16), mf(gate), mf(up),
                          mf(g_out), mf(out), n_embd, n_ff, cur_stream(x),
                          x_q8_1_ready.has_value() ? x_q8_1_ready->data_ptr() : nullptr);
}

// Embeddings / dequant (i-quants, Q2_0 and the k-quants of iq_kernels.hpp; embeddings also BF16).
bool embed_type_supported(int64_t ggml_type) { return sk::embed_type_supported(static_cast<int>(ggml_type)); }
int64_t iq_row_bytes(int64_t ggml_type, int64_t n) {
  return static_cast<int64_t>(sk::iq_row_bytes(static_cast<int>(ggml_type), n));
}

// out [n_tok, n_embd] = table rows tokens[0..n_tok). The table is a CUDA byte tensor of whole rows; the token ids
// live on the device, so their range is the caller's contract (the tokenizer's vocab is the table's row count).
void iq_embed_rows(int64_t ggml_type, const Tensor& table, const Tensor& tokens, int64_t n_tok, int64_t n_embd,
                   Tensor& out) {
  STD_TORCH_CHECK(sk::embed_type_supported(static_cast<int>(ggml_type)), "strata: no embedding kernel for ggml type ",
                  ggml_type);
  const int64_t row = iq_row_bytes(ggml_type, n_embd);
  need_bytes(table, row, "table");
  STD_TORCH_CHECK(table.numel() % row == 0, "strata: table is not whole rows of ", row, " bytes");
  need(tokens, ST::Int, n_tok, "tokens");
  need(out, ST::Float, n_tok * n_embd, "out");
  Guard g(out);
  sk::iq_embed_rows(static_cast<int>(ggml_type), table.data_ptr(), static_cast<size_t>(row), ci(tokens), n_tok, n_embd,
                    mf(out), cur_stream(out));
}

void iq_dequant_f32(int64_t ggml_type, const Tensor& src, int64_t n, Tensor& out) {
  STD_TORCH_CHECK(sk::iq_supported(static_cast<int>(ggml_type)) || sk::embed_type_supported(static_cast<int>(ggml_type)),
                  "strata: no dequant kernel for ggml type ", ggml_type);
  STD_TORCH_CHECK(n % 256 == 0, "strata: iq_dequant_f32 takes a multiple of 256 values");
  need_bytes(src, iq_row_bytes(ggml_type, n), "src");
  need(out, ST::Float, n, "out");
  Guard g(out);
  sk::iq_dequant_f32(static_cast<int>(ggml_type), src.data_ptr(), n, mf(out), cur_stream(out));
}

// Routed experts in the native format: one blob per expert = [gate rows | up rows | down rows] of raw GGUF blocks.
bool native_expert_supported(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff) {
  return sk::native_expert_supported(static_cast<int>(gu_type), static_cast<int>(d_type), n_embd, n_ff);
}

// [gu_row, d_row, up_off, down_off, bytes]: bytes per gate/up row and down row, offsets inside the blob, blob size.
std::vector<int64_t> native_expert_layout(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff) {
  const auto L = sk::native_expert_layout(static_cast<int>(gu_type), static_cast<int>(d_type), n_embd, n_ff);
  return {static_cast<int64_t>(L.gu_row), static_cast<int64_t>(L.d_row), static_cast<int64_t>(L.up_off),
          static_cast<int64_t>(L.down_off), static_cast<int64_t>(L.bytes)};
}

int64_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) {
  return static_cast<int64_t>(sk::native_expert_scratch_bytes(cap_entries, n_ff));
}

// Group g = the expert blob at device address grp_ptr[g] (int64; a VRAM slot or mapped host memory the caller keeps
// alive) with entries [grp_start[g], grp_start[g+1]); entry e reads token ent_tok[e]'s q8_1 row of x_q8_1 and writes
// row ent_dst[e] of out [out_rows, n_embd]. The live counts are read on the device (n_groups [1]), so one captured
// call serves any routing; the caps size the grid and the checks.
void native_expert_grouped(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff, const Tensor& grp_ptr,
                           const Tensor& grp_start, const Tensor& n_groups, const Tensor& ent_dst,
                           const Tensor& ent_tok, int64_t cap_groups, int64_t cap_entries, const Tensor& x_q8_1,
                           int64_t n_tok, Tensor& scratch, Tensor& out, int64_t out_rows, int64_t grid_groups) {
  STD_TORCH_CHECK(native_expert_supported(gu_type, d_type, n_embd, n_ff),
                  "strata: native_expert_grouped has no kernels for gate/up type ", gu_type, ", down type ", d_type,
                  " at ", n_embd, "x", n_ff);
  STD_TORCH_CHECK(cap_groups >= 1 && cap_entries >= 1, "strata: native_expert_grouped caps must be positive");
  STD_TORCH_CHECK(grid_groups >= 0 && grid_groups <= cap_groups, "strata: grid_groups must be 0..cap_groups");
  need(grp_ptr, ST::Long, cap_groups, "grp_ptr");
  need(grp_start, ST::Int, cap_groups + 1, "grp_start");
  need(n_groups, ST::Int, 1, "n_groups");
  need(ent_dst, ST::Int, cap_entries, "ent_dst");
  need(ent_tok, ST::Int, cap_entries, "ent_tok");
  need_bytes(x_q8_1, q8_1_bytes(n_embd, n_tok), "x_q8_1");
  need_bytes(scratch, native_expert_scratch_bytes(cap_entries, n_ff), "scratch");
  need(out, ST::Float, out_rows * n_embd, "out");
  Guard g(out);
  const auto L = sk::native_expert_layout(static_cast<int>(gu_type), static_cast<int>(d_type), n_embd, n_ff);
  sk::native_expert_grouped(L, reinterpret_cast<const unsigned long long*>(grp_ptr.data_ptr()), ci(grp_start),
                            ci(n_groups), ci(ent_dst), ci(ent_tok), cap_groups, cap_entries, x_q8_1.data_ptr(),
                            scratch.mutable_data_ptr(), mf(out), cur_stream(out), grid_groups);
}

// Groups for native_expert_grouped when every expert id is resident at base + id * blob (all of a layer's experts
// in one arena, e.g. the MTP layer): ids [n] = n_tok x k_per_tok routing, entry dst = routing index, tok = index /
// k_per_tok. counts[0] = groups, counts[1] = entries; group/entry arrays sized for n.
void moe_group_resident(const Tensor& ids, int64_t n, int64_t k_per_tok, const Tensor& base, int64_t blob,
                        Tensor& grp_ptr, Tensor& grp_start, Tensor& counts, Tensor& ent_dst, Tensor& ent_tok) {
  STD_TORCH_CHECK(n >= 1 && k_per_tok >= 1 && n % k_per_tok == 0, "strata: moe_group_resident: n must be n_tok * k");
  STD_TORCH_CHECK(blob > 0 && base.numel() % blob == 0, "strata: base must be whole blobs of ", blob, " bytes");
  need(ids, ST::Int, n, "ids");
  need_bytes(base, blob, "base");
  need(grp_ptr, ST::Long, n, "grp_ptr");
  need(grp_start, ST::Int, n + 1, "grp_start");
  need(counts, ST::Int, 2, "counts");
  need(ent_dst, ST::Int, n, "ent_dst");
  need(ent_tok, ST::Int, n, "ent_tok");
  Guard g(ids);
  sk::moe_group_resident(ci(ids), static_cast<int>(n), static_cast<int>(k_per_tok),
                         static_cast<const uint8_t*>(base.data_ptr()), blob,
                         reinterpret_cast<unsigned long long*>(grp_ptr.mutable_data_ptr()), mi(grp_start), mi(counts),
                         mi(ent_dst), mi(ent_tok), cur_stream(ids));
}

// tetnic: the routed-expert plan built on the device (all-GPU decode window). slot_addr [n_expert] int64 (VRAM
// address or -1), host_arena = the layer's pinned [n_expert, blob] arena (read through UVA), stage [stage_cap, blob]
// VRAM. Outputs feed native_expert_grouped (n_groups = counts[0]) and tetnic_expert_gather.
void tetnic_moe_devplan(const Tensor& ids, int64_t n, int64_t k, const Tensor& slot_addr, const Tensor& host_arena,
                        int64_t blob, Tensor& stage, int64_t stage_cap, int64_t skip_rank, Tensor& grp_ptr,
                        Tensor& grp_start, Tensor& counts, Tensor& ent_dst, Tensor& ent_tok, Tensor& gather_src,
                        Tensor& gather_dst) {
  STD_TORCH_CHECK(n >= 1 && n <= 128 && k >= 1 && n % k == 0,
                  "strata: tetnic_moe_devplan: n must be n_tok * k <= 128");
  STD_TORCH_CHECK(blob > 0 && host_arena.numel() % blob == 0, "strata: host_arena must be whole blobs of ", blob,
                  " bytes");
  STD_TORCH_CHECK(stage_cap >= n, "strata: tetnic_moe_devplan: stage_cap must cover every routed entry");
  need(ids, ST::Int, n, "ids");
  need(slot_addr, ST::Long, host_arena.numel() / blob, "slot_addr");
  need_bytes(stage, stage_cap * blob, "stage");
  need(grp_ptr, ST::Long, n, "grp_ptr");
  need(grp_start, ST::Int, n + 1, "grp_start");
  need(counts, ST::Int, 4, "counts");
  need(ent_dst, ST::Int, n, "ent_dst");
  need(ent_tok, ST::Int, n, "ent_tok");
  need(gather_src, ST::Long, n, "gather_src");
  need(gather_dst, ST::Long, n, "gather_dst");
  Guard g(ids);
  sk::tetnic_moe_devplan(ci(ids), static_cast<int>(n), static_cast<int>(k),
                         static_cast<const long long*>(slot_addr.data_ptr()),
                         static_cast<const uint8_t*>(host_arena.data_ptr()), blob,
                         static_cast<uint8_t*>(stage.mutable_data_ptr()), static_cast<int>(stage_cap),
                         static_cast<int>(skip_rank),
                         reinterpret_cast<unsigned long long*>(grp_ptr.mutable_data_ptr()), mi(grp_start),
                         mi(counts), mi(ent_dst), mi(ent_tok),
                         reinterpret_cast<unsigned long long*>(gather_src.mutable_data_ptr()),
                         reinterpret_cast<unsigned long long*>(gather_dst.mutable_data_ptr()), cur_stream(ids));
}

void tetnic_expert_gather(const Tensor& gather_src, const Tensor& gather_dst, const Tensor& counts, int64_t blob,
                          int64_t cap) {
  need(gather_src, ST::Long, cap, "gather_src");
  need(gather_dst, ST::Long, cap, "gather_dst");
  need(counts, ST::Int, 4, "counts");
  Guard g(counts);
  sk::tetnic_expert_gather(reinterpret_cast<const unsigned long long*>(gather_src.data_ptr()),
                           reinterpret_cast<const unsigned long long*>(gather_dst.data_ptr()), ci(counts), blob,
                           static_cast<int>(cap), cur_stream(counts));
}

// ---- batch D: the fused GDN (what Strata runs with --native: conv+SiLU+L2 in one kernel, alpha/beta + epilogues in
// one, the recurrence + output norm in one) and its verify-window halves (verify_kernels.hpp). Value heads are 128
// wide; h = q | k | v per token (conv_channels = (2 h_k + h_v) 128); the state is [128, h_v, 128] as gdn_step's.

void fused_gdn_conv_l2(Tensor& history, const Tensor& qkv, const Tensor& conv_w, Tensor& h, int64_t channels,
                       int64_t qk_heads, double eps) {
  need(history, ST::Float, channels * 3, "history");
  need(qkv, ST::Float, channels, "qkv");
  need(conv_w, ST::Float, channels * 4, "conv_w");
  need(h, ST::Float, channels, "h");
  STD_TORCH_CHECK(qk_heads >= 0 && qk_heads * 128 <= channels, "strata: fused_gdn_conv_l2: qk_heads out of range");
  Guard g(h);
  sk::fused_gdn_conv_l2(mf(history), cf(qkv), cf(conv_w), mf(h), channels, qk_heads, static_cast<float>(eps),
                        cur_stream(h));
}

void fused_gdn_ab(const Tensor& x, const Tensor& w_alpha, const Tensor& w_beta, const Tensor& dt, const Tensor& ssm_a,
                  Tensor& gate, Tensor& beta, int64_t n_embd, int64_t h_v) {
  need(x, ST::Float, n_embd, "x");
  need(w_alpha, ST::BFloat16, h_v * n_embd, "w_alpha");
  need(w_beta, ST::BFloat16, h_v * n_embd, "w_beta");
  need(dt, ST::Float, h_v, "dt");
  need(ssm_a, ST::Float, h_v, "ssm_a");
  need(gate, ST::Float, h_v, "gate");
  need(beta, ST::Float, h_v, "beta");
  Guard g(gate);
  sk::fused_gdn_ab(cf(x), ch(w_alpha), ch(w_beta), cf(dt), cf(ssm_a), mf(gate), mf(beta), n_embd, h_v,
                   cur_stream(gate));
}

void fused_gdn_step_norm(Tensor& state, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                         const Tensor& beta, const Tensor& z, const Tensor& gamma, double eps, Tensor& y, int64_t h_k,
                         int64_t h_v) {
  need(state, ST::Float, 128 * h_v * 128, "state");
  need(q, ST::Float, h_k * 128, "q");
  need(k, ST::Float, h_k * 128, "k");
  need(v, ST::Float, h_v * 128, "v");
  need(gate, ST::Float, h_v, "gate");
  need(beta, ST::Float, h_v, "beta");
  need(z, ST::Float, h_v * 128, "z");
  need(gamma, ST::Float, 128, "gamma");
  need(y, ST::Float, h_v * 128, "y");
  Guard g(state);
  sk::fused_gdn_step_norm(mf(state), cf(q), cf(k), cf(v), cf(gate), cf(beta), cf(z), cf(gamma),
                          static_cast<float>(eps), mf(y), h_k, h_v, cur_stream(state));
}

void verify_window_check(int64_t n_tok, const char* what) {
  STD_TORCH_CHECK(n_tok >= 1 && n_tok <= sk::kVerifyMaxT, "strata: ", what, " takes 1..", sk::kVerifyMaxT, " tokens");
}

// For each of n_tok tokens: conv over [history | qkv_0 .. qkv_t] + SiLU + L2 of the q/k heads -> h [n_tok, channels];
// history is read, not written.
void gdn_conv_l2_multi(const Tensor& history, const Tensor& qkv, const Tensor& conv_w, Tensor& h, int64_t channels,
                       int64_t qk_heads, double eps, int64_t n_tok) {
  verify_window_check(n_tok, "gdn_conv_l2_multi");
  need(history, ST::Float, channels * 3, "history");
  need(qkv, ST::Float, n_tok * channels, "qkv");
  need(conv_w, ST::Float, channels * 4, "conv_w");
  need(h, ST::Float, n_tok * channels, "h");
  Guard g(h);
  sk::gdn_conv_l2_multi(cf(history), cf(qkv), cf(conv_w), mf(h), channels, qk_heads, static_cast<float>(eps), n_tok,
                        cur_stream(h));
}

// history <- the last 3 entries of [history | qkv_0 .. qkv_{n-1}], n = n_keep[0] (device memory).
void gdn_conv_commit(Tensor& history, const Tensor& qkv, int64_t channels, const Tensor& n_keep) {
  need(history, ST::Float, channels * 3, "history");
  need(qkv, ST::Float, channels, "qkv");
  need(n_keep, ST::Int, 1, "n_keep");
  Guard g(history);
  sk::gdn_conv_commit(mf(history), cf(qkv), channels, ci(n_keep), cur_stream(history));
}

void gdn_ab_multi(const Tensor& x, const Tensor& w_alpha, const Tensor& w_beta, const Tensor& dt, const Tensor& ssm_a,
                  Tensor& gate, Tensor& beta, int64_t n_embd, int64_t h_v, int64_t n_tok) {
  verify_window_check(n_tok, "gdn_ab_multi");
  need(x, ST::Float, n_tok * n_embd, "x");
  need(w_alpha, ST::BFloat16, h_v * n_embd, "w_alpha");
  need(w_beta, ST::BFloat16, h_v * n_embd, "w_beta");
  need(dt, ST::Float, h_v, "dt");
  need(ssm_a, ST::Float, h_v, "ssm_a");
  need(gate, ST::Float, n_tok * h_v, "gate");
  need(beta, ST::Float, n_tok * h_v, "beta");
  Guard g(gate);
  sk::gdn_ab_multi(cf(x), ch(w_alpha), ch(w_beta), cf(dt), cf(ssm_a), mf(gate), mf(beta), n_embd, h_v, n_tok,
                   cur_stream(gate));
}

// The recurrence + output norm for n_tok tokens of h [n_tok, conv_channels]. n_keep absent: verify (the state is
// read, not written); given: commit (the first n_keep[0] tokens run and the state is written; y may be scratch).
void gdn_step_norm_multi(Tensor& state, const Tensor& h, int64_t conv_channels, const Tensor& gate, const Tensor& beta,
                         const Tensor& z, const Tensor& gamma, double eps, Tensor& y, int64_t h_k, int64_t h_v,
                         int64_t n_tok, const std::optional<Tensor>& n_keep) {
  verify_window_check(n_tok, "gdn_step_norm_multi");
  STD_TORCH_CHECK(conv_channels == (2 * h_k + h_v) * 128, "strata: gdn_step_norm_multi: conv_channels must be "
                  "(2 h_k + h_v) 128");
  need(state, ST::Float, 128 * h_v * 128, "state");
  need(h, ST::Float, n_tok * conv_channels, "h");
  need(gate, ST::Float, n_tok * h_v, "gate");
  need(beta, ST::Float, n_tok * h_v, "beta");
  need(z, ST::Float, n_tok * h_v * 128, "z");
  need(gamma, ST::Float, 128, "gamma");
  need(y, ST::Float, n_tok * h_v * 128, "y");
  if (n_keep.has_value()) need(*n_keep, ST::Int, 1, "n_keep");
  Guard g(state);
  sk::gdn_step_norm_multi(mf(state), cf(h), conv_channels, cf(gate), cf(beta), cf(z), cf(gamma),
                          static_cast<float>(eps), mf(y), h_k, h_v, n_tok, n_keep.has_value() ? ci(*n_keep) : nullptr,
                          cur_stream(state));
}


// ---- batch E: the S2-format routed experts the MTP draft layer keeps resident (its 512 experts, BLOB bytes each)

int64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
  return static_cast<int64_t>(sk::moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff));
}

// x [n] -> Q8_0 blocks (n/32 x 34 bytes) + fp32 scales (n/32): the activation form moe_grouped_s2 reads.
void quantize_q8_0_scaled(const Tensor& x, Tensor& blocks, Tensor& scales, int64_t n) {
  STD_TORCH_CHECK(n % 32 == 0, "strata: quantize_q8_0_scaled: n must be a multiple of 32");
  need(x, ST::Float, n, "x");
  need_bytes(blocks, n / 32 * 34, "blocks");
  need(scales, ST::Float, n / 32, "scales");
  Guard g(x);
  sk::quantize_q8_0_scaled(cf(x), static_cast<uint8_t*>(blocks.mutable_data_ptr()), mf(scales), n, cur_stream(x));
}

// Groups (moe_group_resident's layout: grp_ptr / grp_start / counts / ent_dst / ent_tok) of S2 blobs over Q8_0
// activations x_q8_0 [n_tok rows] + x_scales -> out rows ent_dst.
void moe_grouped_s2(const Tensor& grp_ptr, const Tensor& grp_start, const Tensor& n_groups, const Tensor& ent_dst,
                    const Tensor& ent_tok, int64_t cap_groups, int64_t cap_entries, const Tensor& x_q8_0,
                    const Tensor& x_scales, Tensor& scratch, Tensor& out) {
  need(grp_ptr, ST::Long, cap_groups, "grp_ptr");
  need(grp_start, ST::Int, cap_groups + 1, "grp_start");
  need(n_groups, ST::Int, 1, "n_groups");
  need(ent_dst, ST::Int, cap_entries, "ent_dst");
  need(ent_tok, ST::Int, cap_entries, "ent_tok");
  need(scratch, ST::Byte, 1, "scratch");
  need(out, ST::Float, 1, "out");
  Guard g(out);
  sk::moe_grouped_s2(reinterpret_cast<const unsigned long long*>(grp_ptr.data_ptr()), ci(grp_start), ci(n_groups),
                     ci(ent_dst), ci(ent_tok), cap_groups, cap_entries,
                     static_cast<const uint8_t*>(x_q8_0.data_ptr()), cf(x_scales), scratch.mutable_data_ptr(), mf(out),
                     cur_stream(out));
}

// ---- batch F: the prompt path's chunk kernels (csrc/strata/prefill: kernels.cu, gemm.cu, the fused IQ MoE), for
// chunks of T tokens. Geometry is Flash-Next's where the kernels fix it (n_embd 2560, hc 4, h_v 48, 512 experts).
#if STRATA_TORCH_PREFILL
namespace sp = strata::prefill;
namespace spf = strata::prefill::fused;

std::mutex g_gemm_mu;
std::vector<std::unique_ptr<sp::Gemm>> g_gemms;

sp::Gemm& gemm_of(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_gemm_mu);
  STD_TORCH_CHECK(handle >= 1 && handle <= static_cast<int64_t>(g_gemms.size()) && g_gemms[handle - 1],
                  "strata: no GEMM context ", handle);
  return *g_gemms[handle - 1];
}
#endif

void need_prefill() {
#if !STRATA_TORCH_PREFILL
  STD_TORCH_CHECK(false, "strata: built without the prefill kernels (needs VLLM_STRATA_GGML_DIR)");
#endif
}

bool prefill_available() {
#if STRATA_TORCH_PREFILL
  return true;
#else
  return false;
#endif
}

// A cuBLAS GEMM context on the current stream with a dequantization scratch of `scratch_elems` 16-bit values (the
// largest native weight dequantized at once). Handles are 1-based; destroy frees the scratch.
int64_t gemm_create(int64_t scratch_elems) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  void* stream = nullptr;
  int32_t dev = 0;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(dev, &stream));
  auto g = std::make_unique<sp::Gemm>();
  std::string err;
  STD_TORCH_CHECK(g->init(stream, scratch_elems, err), "strata: gemm_create: ", err);
  std::lock_guard<std::mutex> lk(g_gemm_mu);
  g_gemms.push_back(std::move(g));
  return static_cast<int64_t>(g_gemms.size());
#else
  return 0;
#endif
}

void gemm_destroy(int64_t handle) {
#if STRATA_TORCH_PREFILL
  std::lock_guard<std::mutex> lk(g_gemm_mu);
  if (handle >= 1 && handle <= static_cast<int64_t>(g_gemms.size())) g_gemms[handle - 1].reset();
#endif
}

// Y[T, N] (row stride ldy, 0 = N) = X[T, K] (BF16) . W[N, K]^T (BF16)
void gemm_bf16(int64_t handle, const Tensor& X, const Tensor& W, Tensor& Y, int64_t T, int64_t N, int64_t K,
               int64_t ldy) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(X, ST::BFloat16, T * K, "X");
  need(W, ST::BFloat16, N * K, "W");
  need(Y, ST::Float, (T - 1) * (ldy ? ldy : N) + N, "Y");
  gemm_of(handle).bf16(ch(X), ch(W), mf(Y), T, N, K, ldy);
#endif
}

// Y[T, N] = X[T, K] (FP16) . W^T with W as native GGUF blocks of `ggml_type` (dequantized to FP16 in the scratch)
void gemm_native(int64_t handle, const Tensor& X, int64_t ggml_type, const Tensor& W, Tensor& Y, int64_t T, int64_t N,
                 int64_t K, int64_t ldy) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(X, ST::Half, T * K, "X");
  need(W, ST::Byte, 1, "W");
  need(Y, ST::Float, (T - 1) * (ldy ? ldy : N) + N, "Y");
  gemm_of(handle).native(ch(X), static_cast<int>(ggml_type), W.data_ptr(), mf(Y), T, N, K, ldy);
#endif
}

#if STRATA_TORCH_PREFILL
// tetnic 2026-12-09: the chunk kernels' sizes come from the selected shape (sp::select_shape, shapes.def)
static int64_t pfN() { return sp::shape().n_embd; }
static int64_t pfLR() { return sp::shape().hc_lr; }
static int64_t pfHV() { return sp::shape().ssm_hv; }
static int64_t pfC() { return 2 * 16 * 128 + pfHV() * 128; }   // GDN conv channels: q, k (16 heads x 128) and v
static int64_t pfNH() { return sp::shape().n_head; }
static int64_t pfFF() { return sp::shape().n_ff; }
static int64_t pfK() { return sp::shape().top_k; }
#endif

int64_t pf_select_shape(int64_t n_embd, int64_t hc_lr, int64_t ssm_hv, int64_t n_head, int64_t n_ff, int64_t top_k) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  return sp::select_shape((int) n_embd, (int) hc_lr, (int) ssm_hv, (int) n_head, (int) n_ff, (int) top_k);
#else
  return -1;
#endif
}

void pf_to_f16(const Tensor& x, Tensor& y, int64_t n) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, n, "x");
  need(y, ST::Half, n, "y");
  Guard g(x);
  sp::to_f16(cf(x), mh(y), n, cur_stream(x));
#endif
}

void pf_to_bf16(const Tensor& x, Tensor& y, int64_t n) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, n, "x");
  need(y, ST::BFloat16, n, "y");
  Guard g(x);
  sp::to_bf16(cf(x), mh(y), n, cur_stream(x));
#endif
}

// xn = the normalized streams of R [T, 4, 2560] (and their BF16 image xn16)
void pf_gr_norm(const Tensor& R, const Tensor& w_norm, double eps, Tensor& xn, Tensor& xn16, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(R, ST::Float, T * 4 * pfN(), "R");
  need(w_norm, ST::Float, 4 * pfN(), "w_norm");
  need(xn, ST::Float, T * 4 * pfN(), "xn");
  need(xn16, ST::BFloat16, T * 4 * pfN(), "xn16");
  Guard g(R);
  sp::gr_norm(cf(R), cf(w_norm), static_cast<float>(eps), mf(xn), mh(xn16), T, cur_stream(R));
#endif
}

// lo16 [T, 320] = bf16(silu(lo / hc))
void pf_gr_silu(const Tensor& lo, Tensor& lo16, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(lo, ST::Float, T * pfLR(), "lo");
  need(lo16, ST::BFloat16, T * pfLR(), "lo16");
  Guard g(lo);
  sp::gr_silu(cf(lo), mh(lo16), T, cur_stream(lo));
#endif
}

// mixed [T, 2560] = mean_c xn * sigmoid(gated), with its BF16 image and FP16 image (the native projections' input)
void pf_gr_mix(const Tensor& xn, const Tensor& gated, Tensor& mixed, Tensor& mixed16, Tensor& mixed_h, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(xn, ST::Float, T * 4 * pfN(), "xn");
  need(gated, ST::Float, T * 4 * pfN(), "gated");
  need(mixed, ST::Float, T * pfN(), "mixed");
  need(mixed16, ST::BFloat16, T * pfN(), "mixed16");
  need(mixed_h, ST::Half, T * pfN(), "mixed_h");
  Guard g(xn);
  sp::gr_mix(cf(xn), cf(gated), mf(mixed), mh(mixed16), T, cur_stream(xn), mh(mixed_h));
#endif
}

// R[t, c, :] += bo[t, :] * 2 sigmoid(inj[t, c] / hc)  (inj row stride inj_ld)
void pf_gr_write(Tensor& R, const Tensor& bo, const Tensor& inj, int64_t inj_ld, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(R, ST::Float, T * 4 * pfN(), "R");
  need(bo, ST::Float, T * pfN(), "bo");
  need(inj, ST::Float, (T - 1) * inj_ld + 4, "inj");
  Guard g(R);
  sp::gr_write(mf(R), cf(bo), cf(inj), inj_ld, T, cur_stream(R));
#endif
}

void pf_gr_broadcast(const Tensor& e, Tensor& R, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(e, ST::Float, T * pfN(), "e");
  need(R, ST::Float, T * 4 * pfN(), "R");
  Guard g(R);
  sp::gr_broadcast(cf(e), mf(R), T, cur_stream(R));
#endif
}

// gate = softplus(ab[:, :48] + dt) * ssm_a, beta = sigmoid(ab[:, 48:])   (ab [T, 96])
void pf_gdn_gates(const Tensor& ab, const Tensor& dt, const Tensor& ssm_a, Tensor& gate, Tensor& beta, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(ab, ST::Float, T * 2 * pfHV(), "ab");
  need(dt, ST::Float, pfHV(), "dt");
  need(ssm_a, ST::Float, pfHV(), "ssm_a");
  need(gate, ST::Float, T * pfHV(), "gate");
  need(beta, ST::Float, T * pfHV(), "beta");
  Guard g(ab);
  sp::gdn_gates(cf(ab), cf(dt), cf(ssm_a), mf(gate), mf(beta), T, cur_stream(ab));
#endif
}

// the chunk's conv + SiLU + L2 of q/k heads (history [C][3] updated), h [T, C]
void pf_gdn_conv(Tensor& history, const Tensor& qkv, const Tensor& conv_w, Tensor& h, int64_t T, double eps) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  const int64_t C = pfC();
  need(history, ST::Float, C * 3, "history");
  need(qkv, ST::Float, T * C, "qkv");
  need(conv_w, ST::Float, C * 4, "conv_w");
  need(h, ST::Float, T * C, "h");
  Guard g(h);
  sp::gdn_conv(mf(history), cf(qkv), cf(conv_w), mf(h), T, static_cast<float>(eps), cur_stream(h));
#endif
}

// the recurrence over the chunk (state [128, 48, 128] updated); y16 [T, 6144] FP16 = rmsnorm(o) gamma sigmoid(z)
void pf_gdn_recurrence(Tensor& state, const Tensor& h, const Tensor& gate, const Tensor& beta, const Tensor& z,
                       const Tensor& gamma, double eps, Tensor& y, Tensor& y16, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(state, ST::Float, 128 * pfHV() * 128, "state");
  need(h, ST::Float, T * pfC(), "h");
  need(gate, ST::Float, T * pfHV(), "gate");
  need(beta, ST::Float, T * pfHV(), "beta");
  need(z, ST::Float, T * pfHV() * 128, "z");
  need(gamma, ST::Float, 128, "gamma");
  need(y, ST::Float, T * pfHV() * 128, "y");
  need(y16, ST::Half, T * pfHV() * 128, "y16");
  Guard g(state);
  sp::gdn_recurrence(mf(state), cf(h), cf(gate), cf(beta), cf(z), cf(gamma), static_cast<float>(eps), mf(y), mh(y16),
                     T, cur_stream(state));
#endif
}

void pf_route(const Tensor& logits, Tensor& ids, Tensor& weights, int64_t T, int64_t n_expert) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(logits, ST::Float, T * n_expert, "logits");
  need(ids, ST::Int, T * pfK(), "ids");
  need(weights, ST::Float, T * pfK(), "weights");
  Guard g(logits);
  sp::route(cf(logits), mi(ids), mf(weights), T, n_expert, cur_stream(logits));
#endif
}

// h16 [n, 640] FP16 = silu(g) * u
void pf_swiglu_pair(const Tensor& g_, const Tensor& u, Tensor& h16, int64_t n) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(g_, ST::Float, n * pfFF(), "g");
  need(u, ST::Float, n * pfFF(), "u");
  need(h16, ST::Half, n * pfFF(), "h16");
  Guard g(u);
  sp::swiglu_pair(cf(g_), cf(u), mh(h16), n, cur_stream(u));
#endif
}

// bo[t] = shared[t] sigmoid(sg[t]) + sum_k w[t, k] D[slot[t, k]]
void pf_moe_combine(const Tensor& D, const Tensor& slot, const Tensor& w, const Tensor& shared, const Tensor& sg,
                    Tensor& bo, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(D, ST::Float, pfN(), "D");
  need(slot, ST::Int, T * pfK(), "slot");
  need(w, ST::Float, T * pfK(), "w");
  need(shared, ST::Float, T * pfN(), "shared");
  need(sg, ST::Float, T, "sg");
  need(bo, ST::Float, T * pfN(), "bo");
  Guard g(bo);
  sp::moe_combine(cf(D), ci(slot), cf(w), cf(shared), cf(sg), mf(bo), T, cur_stream(bo));
#endif
}

// in place: rows of `cols` (stride ld) RMS-normed and scaled by w
void pf_rms_rows(Tensor& x, const Tensor& w, int64_t rows, int64_t cols, int64_t ld, double eps) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, (rows - 1) * ld + cols, "x");
  need(w, ST::Float, cols, "w");
  Guard g(x);
  sp::rms_rows(mf(x), cf(w), rows, cols, ld, static_cast<float>(eps), cur_stream(x));
#endif
}

// NEOX rope on the first n_rot dims of each head of x [T, heads, dim] (token stride ld) at positions pos0 + t
void pf_rope(Tensor& x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, (T - 1) * ld + heads * dim, "x");
  Guard g(x);
  sp::rope(mf(x), T, heads, dim, ld, pos0, sk::rope_scaling(), cur_stream(x));
#endif
}

void pf_split_q(const Tensor& q_full, Tensor& q, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(q_full, ST::Float, T * pfNH() * 512, "q_full");
  need(q, ST::Float, T * pfNH() * 256, "q");
  Guard g(q);
  sp::split_q(cf(q_full), mf(q), T, cur_stream(q));
#endif
}

// out16 [T, 6144] FP16 = attn * sigmoid(gate half of q_full)
void pf_gate_attn(const Tensor& attn, const Tensor& q_full, Tensor& out16, int64_t T) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(attn, ST::Float, T * pfNH() * 256, "attn");
  need(q_full, ST::Float, T * pfNH() * 512, "q_full");
  need(out16, ST::Half, T * pfNH() * 256, "out16");
  Guard g(attn);
  sp::gate_attn(cf(attn), cf(q_full), mh(out16), T, cur_stream(attn));
#endif
}

// K, V [T, 2, 256] of cells pos0 .. pos0 + T - 1 into the INT8 pools (scales per 64)
void pf_kv_append(const Tensor& K, const Tensor& V, int64_t T, int64_t pos0, const Tensor& page_table,
                  int64_t page_size, Tensor& k_q, Tensor& v_q, Tensor& k_scale, Tensor& v_scale) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(K, ST::Float, T * 512, "K");
  need(V, ST::Float, T * 512, "V");
  need(page_table, ST::Int, (pos0 + T + page_size - 1) / page_size, "page_table");
  Guard g(K);
  sp::kv_append(cf(K), cf(V), T, pos0, ci(page_table), page_size, nullptr, nullptr,
                static_cast<int8_t*>(k_q.mutable_data_ptr()), static_cast<int8_t*>(v_q.mutable_data_ptr()),
                mh(k_scale), mh(v_scale), cur_stream(K));
#endif
}

// the indexer's appends for n consecutive cells from p0 (raw [n, idx_dim])
void qsa_indexer_append_batch(const Tensor& raw, int64_t n, int64_t p0, int64_t pos_base, const Tensor& gamma,
                              double eps, Tensor& tail, Tensor& dead, Tensor& pooled, Tensor& block_pos,
                              int64_t max_cells, const std::vector<int64_t>& shapes) {
  const auto s = qsa_shapes(shapes);
  need(raw, ST::Float, n * s.idx_dim, "raw");
  need(gamma, ST::Float, s.idx_dim, "gamma");
  need(block_pos, ST::Int, 1, "block_pos");
  Guard g(raw);
  sk::QsaIndexerBuffers b;
  b.tail = mf(tail);
  b.dead = mf(dead);
  b.pooled = mf(pooled);
  b.block_pos = mi(block_pos);
  sk::native_qsa_indexer_append_batch(cf(raw), n, p0, static_cast<int32_t>(pos_base), cf(gamma),
                                      static_cast<float>(eps), b, s, max_cells, sk::rope_scaling(), cur_stream(raw));
}

// block scores for nq queries (tensor cores where available, else the FP32 kernel); active = the blocks to launch
void qsa_block_scores_active(const Tensor& pooled, const Tensor& dead, const Tensor& q_idx, const Tensor& steps,
                             int64_t nq, int64_t max_blocks, const std::vector<int64_t>& shapes, Tensor& scores,
                             int64_t active) {
  const auto s = qsa_shapes(shapes);
  need(scores, ST::Float, nq * max_blocks, "scores");
  need(steps, ST::Int, nq * sk::kStepCount, "steps");
  Guard g(scores);
  if (!sk::qsa_block_scores_tc(cf(pooled), cf(dead), cf(q_idx), ci(steps), nq, max_blocks, s, mf(scores),
                               cur_stream(scores), active))
    sk::qsa_block_scores(cf(pooled), cf(dead), cf(q_idx), ci(steps), nq, max_blocks, s, mf(scores),
                         cur_stream(scores), active);
}

void qsa_block_topk_active(const Tensor& scores, const Tensor& steps, int64_t nq, int64_t max_blocks, int64_t cap,
                           const std::vector<int64_t>& shapes, Tensor& ids, int64_t active) {
  const auto s = qsa_shapes(shapes);
  need(ids, ST::Int, nq * cap, "ids");
  Guard g(ids);
  sk::qsa_block_topk(cf(scores), ci(steps), nq, max_blocks, cap, s, mi(ids), cur_stream(ids), active);
}

// attention of n_q prompt queries q [n_q, 24, 256] over their selected cells; false = not supported (nothing ran)
bool qsa_prompt_attn(const Tensor& q, const Tensor& k_q, const Tensor& v_q, const Tensor& k_scale,
                     const Tensor& v_scale, const Tensor& page_table, const Tensor& ids, const Tensor& steps,
                     int64_t cap, const std::vector<int64_t>& shapes, Tensor& attn, int64_t n_q) {
  const auto s = qsa_shapes(shapes);
  kv_pools_check(k_q, v_q, k_scale, v_scale, page_table, s);
  need(q, ST::Float, n_q * s.n_head * s.head_dim, "q");
  need(ids, ST::Int, n_q * cap, "ids");
  need(attn, ST::Float, n_q * s.n_head * s.head_dim, "attn");
  Guard g(q);
  sk::QsaAttnPools p;
  p.k_q = static_cast<const int8_t*>(k_q.data_ptr());
  p.v_q = static_cast<const int8_t*>(v_q.data_ptr());
  p.k_scale = ch(k_scale);
  p.v_scale = ch(v_scale);
  p.page_table = ci(page_table);
  return sk::qsa_prompt_attn_batch(cf(q), p, ci(ids), ci(steps), cap, s, mf(attn), n_q, cur_stream(q));
}

// ---- tetnic: llama.cpp's MMQ for the prompt experts (prefill/src/moe_mmq.cu) where the fused int8 kernels do not run
// (they need sm_80; a V100 is sm_70). Weights stay quantized, activations go to q8_1; a group of experts is gathered
// into one buffer and multiplied in one launch per product.

#if STRATA_TORCH_PREFILL
namespace spm = strata::prefill::mmq;
std::vector<std::unique_ptr<spm::Context>> g_mmqs;
std::mutex g_mmq_mu;

spm::Context& mmq_of(int64_t h) {
  std::lock_guard<std::mutex> lk(g_mmq_mu);
  STD_TORCH_CHECK(h >= 1 && h <= static_cast<int64_t>(g_mmqs.size()) && g_mmqs[h - 1], "strata: bad MMQ handle ", h);
  return *g_mmqs[h - 1];
}
#endif

bool pf_mmq_fits(int64_t type, int64_t w_rows) {
#if STRATA_TORCH_PREFILL
  return spm::built() && spm::fits(static_cast<int>(type), w_rows);
#else
  return false;
#endif
}

int64_t pf_mmq_matrix_bytes(int64_t type, int64_t rows, int64_t cols) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  return static_cast<int64_t>(spm::matrix_bytes(static_cast<int>(type), rows, cols));
#else
  return 0;
#endif
}

int64_t pf_mmq_q8_bytes(int64_t rows, int64_t cols) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  return static_cast<int64_t>(spm::q8_bytes(rows, cols));
#else
  return 0;
#endif
}

int64_t pf_mmq_create() {
  need_prefill();
#if STRATA_TORCH_PREFILL
  std::lock_guard<std::mutex> lk(g_mmq_mu);
  g_mmqs.push_back(std::make_unique<spm::Context>());
  return static_cast<int64_t>(g_mmqs.size());
#else
  return 0;
#endif
}

// Rows of x (float, ld floats apart) quantized for MMQ against `type`: row i <- x row ids[i] (ids [rows] int32).
void pf_mmq_quantize(const Tensor& x, const Tensor& ids, Tensor& xq, int64_t type, int64_t cols, int64_t ld,
                     int64_t rows) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, cols, "x");
  need(ids, ST::Int, rows, "ids");
  need_bytes(xq, pf_mmq_q8_bytes(rows, cols), "xq");
  Guard g(x);
  spm::quantize(cf(x), ci(ids), xq.mutable_data_ptr(), static_cast<int>(type), cols, ld, rows, cur_stream(x));
#endif
}

// One product over n experts packed expert_bytes apart in w: rows [bounds[e], bounds[e+1]) of xq times expert e's
// [w_rows, w_cols] matrix into dst rows dst_row0 + ids[row] (ld_dst floats apart).
void pf_mmq_run(int64_t h, const Tensor& w, int64_t type, int64_t w_rows, int64_t w_cols, int64_t expert_bytes,
                int64_t n, const Tensor& xq, const Tensor& bounds, const Tensor& ids, int64_t total_rows,
                int64_t max_rows, Tensor& dst, int64_t dst_row0, int64_t ld_dst) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need_bytes(w, n * expert_bytes, "w");
  need(bounds, ST::Int, n + 1, "bounds");
  need(ids, ST::Int, total_rows, "ids");
  need(dst, ST::Float, (dst_row0 + total_rows) * ld_dst, "dst");
  Guard g(dst);
  spm::Product p;
  p.w = w.data_ptr();
  p.type = static_cast<int>(type);
  p.w_rows = w_rows;
  p.w_cols = w_cols;
  p.expert_bytes = static_cast<size_t>(expert_bytes);
  p.n = static_cast<int>(n);
  p.xq = xq.data_ptr();
  p.bounds = ci(bounds);
  p.ids = ci(ids);
  p.total_rows = total_rows;
  p.max_rows = max_rows;
  p.dst = mf(dst) + dst_row0 * ld_dst;
  p.ld_dst = ld_dst;
  mmq_of(h).run(p, cur_stream(dst));
#endif
}

// A GGUF-native expert blob [gate | up | down] into slot q of the group buffers: gate+up at grp_gu + gu_off, down at
// grp_d + d_off.
void pf_mmq_gather_native(const Tensor& blob, int64_t up_off, int64_t down_off, int64_t gu_half_bytes,
                          int64_t d_bytes, Tensor& grp_gu, int64_t gu_off, Tensor& grp_d, int64_t d_off) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need_bytes(blob, down_off + d_bytes, "blob");
  need_bytes(grp_gu, gu_off + 2 * gu_half_bytes, "grp_gu");
  need_bytes(grp_d, d_off + d_bytes, "grp_d");
  Guard g(grp_gu);
  const auto* b = static_cast<const uint8_t*>(blob.data_ptr());
  spm::gather_native(b, b + up_off, static_cast<size_t>(gu_half_bytes), b + down_off, static_cast<size_t>(d_bytes),
                     static_cast<uint8_t*>(grp_gu.mutable_data_ptr()) + gu_off,
                     static_cast<uint8_t*>(grp_d.mutable_data_ptr()) + d_off, cur_stream(grp_gu));
#endif
}

// h [rows, n_ff] = silu(gate) * up from gu [rows, 2 * n_ff] (gate rows then up rows: interleaved = false)
void pf_mmq_swiglu(const Tensor& gu, Tensor& h, int64_t rows, int64_t n_ff) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(gu, ST::Float, rows * 2 * n_ff, "gu");
  need(h, ST::Float, rows * n_ff, "h");
  Guard g(h);
  spm::swiglu(cf(gu), mf(h), rows, n_ff, false, cur_stream(h));
#endif
}

void pf_mmq_iota(Tensor& dst, int64_t n) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(dst, ST::Int, n, "dst");
  Guard g(dst);
  spm::iota(mi(dst), n, cur_stream(dst));
#endif
}

// ---- the fused int8 prompt experts for native GGUF layers (STRATA_PF_FUSED=1, sm_80+)
bool pf_fused_native_supported(int64_t gu_type, int64_t d_type) {
#if STRATA_TORCH_PREFILL
  return spf::native_supported(static_cast<int>(gu_type), static_cast<int>(d_type));
#else
  return false;
#endif
}

int64_t pf_fused_act_bytes(int64_t rows, int64_t cols) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  return static_cast<int64_t>(spf::act_bytes(rows, cols));
#else
  return 0;
#endif
}

int64_t pf_fused_group_bytes(int64_t n, int64_t n_expert) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  return static_cast<int64_t>(spf::group_bytes(n, static_cast<int>(n_expert)));
#else
  return 0;
#endif
}

// the routing ids [n] grouped by expert on the GPU: slot[i] = the row of pair i, src[row] = its token
void pf_fused_group(const Tensor& ids, int64_t n, int64_t k, int64_t n_expert, Tensor& scratch, Tensor& slot,
                    Tensor& src) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(ids, ST::Int, n, "ids");
  need_bytes(scratch, static_cast<int64_t>(spf::group_bytes(n, static_cast<int>(n_expert))), "scratch");
  need(slot, ST::Int, n, "slot");
  need(src, ST::Int, n, "src");
  Guard g(ids);
  spf::group(ci(ids), n, static_cast<int>(k), static_cast<int>(n_expert), scratch.mutable_data_ptr(), mi(slot),
             mi(src), cur_stream(ids));
#endif
}

void pf_quantize_act_native(const Tensor& x, int64_t rows, int64_t cols, Tensor& xa) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  need(x, ST::Float, rows * cols, "x");
  need_bytes(xa, static_cast<int64_t>(spf::act_bytes(rows, cols)), "xa");
  Guard g(x);
  spf::quantize_act_native(cf(x), rows, cols, xa.mutable_data_ptr(), cur_stream(x));
#endif
}

// experts [e0, e1) (<= 128) of one native layer: blob_ptrs (CPU int64) = device-readable blob addresses (a VRAM slot,
// or pinned host memory read over PCIe); 0 for an expert the routing did not pick
void pf_experts_native(const Tensor& blob_ptrs, int64_t e0, int64_t e1, int64_t gu_type, int64_t d_type,
                       int64_t gu_row, int64_t d_row, int64_t up_off, int64_t down_off, int64_t n_expert, int64_t n,
                       const Tensor& scratch, const Tensor& xa, const Tensor& src, Tensor& ha, Tensor& dm) {
  need_prefill();
#if STRATA_TORCH_PREFILL
  STD_TORCH_CHECK(e1 > e0 && e1 - e0 <= spf::kMaxBatch, "strata: pf_experts_native takes 1..", spf::kMaxBatch,
                  " experts");
  need_cpu(blob_ptrs, ST::Long, e1 - e0, "blob_ptrs");
  need(dm, ST::Float, n * 2560, "dm");
  need_bytes(ha, static_cast<int64_t>(spf::act_bytes(n, 640)), "ha");
  spf::Batch b;
  b.e0 = static_cast<int>(e0);
  b.e1 = static_cast<int>(e1);
  const auto* bp = static_cast<const int64_t*>(blob_ptrs.data_ptr());
  for (int64_t i = 0; i < e1 - e0; ++i) b.blob[i] = reinterpret_cast<const uint8_t*>(bp[i]);
  spf::NativeGeom geo;
  geo.gu_type = static_cast<int>(gu_type);
  geo.d_type = static_cast<int>(d_type);
  geo.gu_row = static_cast<size_t>(gu_row);
  geo.d_row = static_cast<size_t>(d_row);
  geo.up_off = static_cast<size_t>(up_off);
  geo.down_off = static_cast<size_t>(down_off);
  Guard g(dm);
  spf::experts_native(b, geo, static_cast<int>(n_expert), n, scratch.data_ptr(), xa.data_ptr(), ci(src),
                      ha.mutable_data_ptr(), mf(dm), cur_stream(dm));
#endif
}

// ---- batch C1: the CPU half of the routed experts (ggml-cpu native experts, the pinned worker pool) and the PLE
// table's row formats. Host-side, never inside a CUDA graph: CPU tensors only. Built when VLLM_STRATA_GGML_DIR is
// set (STRATA_TORCH_CPU_EXPERTS); otherwise cpu_experts_available() is false and the rest refuse.
//
// The pool owns pinned worker threads, so it lives behind an opaque handle (cpu_pool_create / _destroy); the Python
// wrapper owns the lifetime. Jobs name their expert as an offset into a CPU byte arena, so every read is
// bounds-checked here.

#if STRATA_TORCH_CPU_EXPERTS
namespace skc = strata::kernels::cpu;  // the namespace exists only in CPU-expert builds
skc::NativeFmt native_fmt_checked(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff) {
  skc::NativeFmt f;
  std::string err;
  STD_TORCH_CHECK(skc::native_fmt(static_cast<int>(gu_type), static_cast<int>(d_type), n_embd, n_ff, f, err),
                  "strata: native CPU expert format: ", err);
  return f;
}
#endif

void need_cpu_experts() {
#if !STRATA_TORCH_CPU_EXPERTS
  STD_TORCH_CHECK(false, "strata: built without the CPU experts (set VLLM_STRATA_GGML_DIR to a llama.cpp checkout)");
#endif
}

bool cpu_experts_available() {
#if STRATA_TORCH_CPU_EXPERTS
  return skc::native_experts_available();
#else
  return false;
#endif
}

// [gu_act, d_act, act_bytes, h_bytes, blob_bytes, up_off, down_off]: the activation formats (vec_dot types) and sizes.
std::vector<int64_t> native_cpu_fmt(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
  return {f.gu_act, f.d_act, static_cast<int64_t>(f.act_bytes), static_cast<int64_t>(f.h_bytes),
          static_cast<int64_t>(f.bytes), static_cast<int64_t>(f.up_off), static_cast<int64_t>(f.down_off)};
#else
  return {};
#endif
}

// x [nt, n_embd] -> act [nt, act_bytes], the gate/up activation in the weight type's vec_dot format.
void native_quant_act(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff, const Tensor& x, Tensor& act,
                      int64_t nt) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
  need_cpu(x, ST::Float, nt * n_embd, "x");
  need_cpu(act, ST::Byte, nt * static_cast<int64_t>(f.act_bytes), "act");
  auto* dst = static_cast<uint8_t*>(act.mutable_data_ptr());
  for (int64_t t = 0; t < nt; ++t) skc::native_quant_act(f, cf(x) + t * n_embd, dst + t * f.act_bytes);
#endif
}

#if STRATA_TORCH_CPU_EXPERTS
// The activations of nt tokens in both forms the pool's row kernels read: ActQ (Strata's Q2_0 rows, on AVX2 CPUs) and
// the gate/up type's ggml vec_dot form. Only the form the layer uses is filled.
struct NativeActs {
  std::vector<skc::ActQ> q;
  std::vector<uint8_t> v;
  NativeActs(const skc::NativeFmt& f, const float* x, int64_t nt, int64_t n_embd) {
    if (skc::q2_native_kernels(f.gu_type)) {
      q.resize(nt);
      for (int64_t t = 0; t < nt; ++t) skc::act_quant_any(x + t * n_embd, static_cast<int>(n_embd), q[t]);
    } else {
      v.resize(nt * f.act_bytes);
      for (int64_t t = 0; t < nt; ++t) skc::native_quant_act(f, x + t * n_embd, v.data() + t * f.act_bytes);
    }
  }
  const skc::ActQ* actq(int64_t t) const { return q.empty() ? nullptr : &q[t]; }
  const void* nact(int64_t t, size_t act_bytes) const { return v.empty() ? nullptr : v.data() + t * act_bytes; }
};
#endif

// One expert on the calling thread, for nt <= 8 tokens: out[t] = down(silu(gate x_t) * up x_t) through the same row
// kernels and activation forms ExpertPool picks for this layer, so it is the pool's bitwise reference.
void native_expert_cpu(int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff, const Tensor& blob,
                       const Tensor& x, Tensor& out, int64_t nt) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
  STD_TORCH_CHECK(nt >= 1 && nt <= skc::MAXT, "strata: native_expert_cpu takes 1..", skc::MAXT, " tokens");
  STD_TORCH_CHECK(n_ff <= skc::FF, "strata: native_expert_cpu: n_ff ", n_ff, " exceeds the pool's ", skc::FF);
  need_cpu(blob, ST::Byte, static_cast<int64_t>(f.bytes), "blob");
  need_cpu(x, ST::Float, nt * n_embd, "x");
  need_cpu(out, ST::Float, nt * n_embd, "out");
  const auto* b = static_cast<const uint8_t*>(blob.data_ptr());
  const NativeActs acts(f, cf(x), nt, n_embd);
  std::vector<float> ff(nt * n_ff), g(nt * n_ff), u(nt * n_ff);
  float* ffp[skc::MAXT];
  float* op[skc::MAXT];
  for (int64_t t = 0; t < nt; ++t) {
    ffp[t] = ff.data() + t * n_ff;
    op[t] = mf(out) + t * n_embd;
  }
  if (skc::q2_native_kernels(f.gu_type)) {
    const skc::ActQ* a[skc::MAXT];
    float* gp[skc::MAXT];
    float* up[skc::MAXT];
    for (int64_t t = 0; t < nt; ++t) {
      a[t] = acts.actq(t);
      gp[t] = g.data() + t * n_ff;
      up[t] = u.data() + t * n_ff;
    }
    const int nbk = static_cast<int>(n_embd / 64);
    skc::q2_rows_any(b, f.gu_row, nbk, a, static_cast<int>(nt), gp, 0, static_cast<int>(n_ff));
    skc::q2_rows_any(b + f.up_off, f.gu_row, nbk, a, static_cast<int>(nt), up, 0, static_cast<int>(n_ff));
    for (int64_t i = 0; i < nt * n_ff; ++i) ff[i] = (g[i] / (1.f + std::exp(-g[i]))) * u[i];
  } else {
    const void* a[skc::MAXT];
    for (int64_t t = 0; t < nt; ++t) a[t] = acts.nact(t, f.act_bytes);
    skc::native_gu_rows(f, b, a, static_cast<int>(nt), ffp, 0, static_cast<int>(n_ff));
  }
  if (skc::q2_native_kernels(f.d_type)) {
    std::vector<skc::ActQ> a2(nt);
    const skc::ActQ* ap[skc::MAXT];
    for (int64_t t = 0; t < nt; ++t) {
      skc::act_quant_any(ffp[t], static_cast<int>(n_ff), a2[t]);
      ap[t] = &a2[t];
    }
    skc::q2_rows_any(b + f.down_off, f.d_row, static_cast<int>(n_ff / 64), ap, static_cast<int>(nt), op, 0,
                     static_cast<int>(n_embd));
  } else {
    std::vector<uint8_t> hq(nt * f.h_bytes);
    const void* h[skc::MAXT];
    for (int64_t t = 0; t < nt; ++t) {
      skc::native_quant_h(f, ffp[t], hq.data() + t * f.h_bytes);
      h[t] = hq.data() + t * f.h_bytes;
    }
    skc::native_down_rows(f, b, h, static_cast<int>(nt), op, 0, static_cast<int>(n_embd));
  }
#endif
}

#if STRATA_TORCH_CPU_EXPERTS
std::mutex g_pools_mu;
std::unordered_map<int64_t, std::unique_ptr<skc::ExpertPool>> g_pools;
int64_t g_next_pool = 1;

skc::ExpertPool& pool_of(int64_t handle) {
  std::lock_guard<std::mutex> lock(g_pools_mu);
  auto it = g_pools.find(handle);
  STD_TORCH_CHECK(it != g_pools.end(), "strata: no CPU expert pool with handle ", handle);
  return *it->second;
}
#endif

// n_workers <= 0: every physical core but the first (the host loop's). pin: one worker per physical core.
// host_works: the calling thread drains too.
int64_t cpu_pool_create(int64_t n_workers, bool pin, bool host_works) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  auto pool = std::make_unique<skc::ExpertPool>(static_cast<int>(n_workers), pin, host_works);
  std::lock_guard<std::mutex> lock(g_pools_mu);
  const int64_t h = g_next_pool++;
  g_pools.emplace(h, std::move(pool));
  return h;
#else
  return 0;
#endif
}

// tetnic: the pool's phase timers (ms, accumulated): [gate/up, intermediate quant, down, park-before, phase work,
// park-after, phases]; reset zeroes them.
std::vector<double> cpu_pool_stats(int64_t handle, bool reset) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  auto& p = pool_of(handle);
  std::vector<double> v{p.ms_multi_gu, p.ms_multi_q, p.ms_multi_down, p.ms_phase_park0, p.ms_phase_work,
                        p.ms_phase_park1, static_cast<double>(p.n_phases)};
  if (reset) {
    p.ms_multi_gu = p.ms_multi_q = p.ms_multi_down = 0;
    p.ms_phase_park0 = p.ms_phase_work = p.ms_phase_park1 = 0;
    p.n_phases = 0;
  }
  return v;
#else
  return {};
#endif
}

void cpu_pool_destroy(int64_t handle) {
#if STRATA_TORCH_CPU_EXPERTS
  std::unique_ptr<skc::ExpertPool> dead;
  {
    std::lock_guard<std::mutex> lock(g_pools_mu);
    auto it = g_pools.find(handle);
    STD_TORCH_CHECK(it != g_pools.end(), "strata: no CPU expert pool with handle ", handle);
    dead = std::move(it->second);
    g_pools.erase(it);
  }  // the workers join outside the registry lock
#endif
}

int64_t cpu_pool_workers(int64_t handle) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  return pool_of(handle).workers();
#else
  return 0;
#endif
}

// One layer's misses on the pool, every expert split by rows across all threads. Job j is the expert blob at
// arena[blob_off[j] .. + blob_bytes) applied to the tokens job_tok[j, 0..] (-1 ends the list, at most 8): token t's
// activation is x[t] (quantized here, in the forms the layer's row kernels read) and its result goes to
// out[job_dst[j, s]]. Destination rows must be distinct across the call (each is written by one thread). At most 96
// jobs.
void cpu_pool_run_native(int64_t handle, int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff,
                         const Tensor& arena, const Tensor& blob_off, const Tensor& job_tok, const Tensor& job_dst,
                         const Tensor& x, Tensor& out, int64_t n_jobs, int64_t n_tok, int64_t out_rows) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  auto& pool = pool_of(handle);
  const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
  STD_TORCH_CHECK(n_jobs >= 1 && n_jobs <= skc::ExpertPool::kMaxSplitMulti, "strata: cpu_pool_run_native takes 1..",
                  skc::ExpertPool::kMaxSplitMulti, " jobs");
  STD_TORCH_CHECK(n_ff <= skc::FF, "strata: cpu_pool_run_native: n_ff ", n_ff, " exceeds the pool's ", skc::FF);
  need_cpu(arena, ST::Byte, static_cast<int64_t>(f.bytes), "arena");
  need_cpu(blob_off, ST::Long, n_jobs, "blob_off");
  need_cpu(job_tok, ST::Int, n_jobs * skc::MAXT, "job_tok");
  need_cpu(job_dst, ST::Int, n_jobs * skc::MAXT, "job_dst");
  need_cpu(x, ST::Float, n_tok * n_embd, "x");
  need_cpu(out, ST::Float, out_rows * n_embd, "out");
  const auto* base = static_cast<const uint8_t*>(arena.data_ptr());
  const auto* offs = static_cast<const int64_t*>(blob_off.data_ptr());
  const int32_t* toks = ci(job_tok);
  const int32_t* dsts = ci(job_dst);
  const NativeActs acts(f, cf(x), n_tok, n_embd);
  std::vector<char> taken(out_rows, 0);
  std::vector<skc::ExpertJobMulti> jobs(n_jobs);
  for (int64_t j = 0; j < n_jobs; ++j) {
    STD_TORCH_CHECK(offs[j] >= 0 && offs[j] + static_cast<int64_t>(f.bytes) <= arena.numel(), "strata: job ", j,
                    "'s blob [", offs[j], ", +", f.bytes, ") is outside the arena");
    auto& job = jobs[j];
    job.blob = base + offs[j];
    for (int s = 0; s < skc::MAXT && toks[j * skc::MAXT + s] >= 0; ++s) {
      const int32_t t = toks[j * skc::MAXT + s], d = dsts[j * skc::MAXT + s];
      STD_TORCH_CHECK(t < n_tok, "strata: job ", j, " names token ", t, " of ", n_tok);
      STD_TORCH_CHECK(d >= 0 && d < out_rows && !taken[d], "strata: job ", j, " output row ", d,
                      " is out of range or written twice");
      taken[d] = 1;
      job.act[s] = acts.actq(t);
      job.nact[s] = acts.nact(t, f.act_bytes);
      job.out[s] = mf(out) + d * n_embd;
      job.nt = s + 1;
    }
    STD_TORCH_CHECK(job.nt >= 1, "strata: job ", j, " has no tokens");
  }
  pool.run_split_multi_native(f, jobs.data(), static_cast<int>(n_jobs));
#endif
}

// One layer's routed experts for a window of n_tok tokens in one call (the runner's dispatch): routing row r (token
// r / k) picked expert ids_host[r]; slot_row[e] is the device address of expert e's blob in the VRAM cache, or < 0.
// The resident ones become one GPU group per distinct expert (the plan staged in pinned ptr_stage / meta_stage,
// copied to ex_ptr / ex_meta and run by native_expert_grouped on the current stream, into parts_gpu rows r); the
// rest run on the CPU pool meanwhile, one job per distinct expert over its tokens, into parts_host rows r, whose
// resident rows are zeroed. meta layout (cap = capacity rows): grp_start [cap + 1] | n_groups | ent_dst [cap] |
// ent_tok [cap]. Returns the resident (GPU) row count. The stage buffers must not be in flight (sync first).
// handle2 / arena2 (tetnic, VLLM_STRATA_NUMA_POOLS): a second pool pinned to the other NUMA node and that node's copy
// of the arena; the missed experts are split between the pools (alternating), both run at once.
int64_t moe_dispatch_impl(int64_t handle, int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff,
                          const Tensor& ids_host, const Tensor& slot_row, const Tensor& arena, int64_t blob,
                          const Tensor& x_host, Tensor& parts_host, int64_t n_tok, int64_t k, Tensor& ptr_stage,
                          Tensor& meta_stage, Tensor& ex_ptr, Tensor& ex_meta, const Tensor& x_q8_1, Tensor& scratch,
                          Tensor& parts_gpu, int64_t cap, int64_t handle2, const Tensor* arena2) {
  need_cpu_experts();
  int64_t n_hit = 0;
#if STRATA_TORCH_CPU_EXPERTS
  const int64_t R = n_tok * k;
  STD_TORCH_CHECK(n_tok >= 1 && n_tok <= skc::MAXT && k >= 1 && R <= cap, "strata: moe_dispatch: bad window shape");
  need_cpu(ids_host, ST::Int, R, "ids_host");
  need_cpu(slot_row, ST::Long, 1, "slot_row");
  need_cpu(x_host, ST::Float, n_tok * n_embd, "x_host");
  need_cpu(parts_host, ST::Float, cap * n_embd, "parts_host");
  need_cpu(ptr_stage, ST::Long, cap, "ptr_stage");
  need_cpu(meta_stage, ST::Int, 3 * cap + 2, "meta_stage");
  need(ex_ptr, ST::Long, cap, "ex_ptr");
  need(ex_meta, ST::Int, 3 * cap + 2, "ex_meta");
  need(parts_gpu, ST::Float, cap * n_embd, "parts_gpu");
  const int64_t n_expert = slot_row.numel();
  const int32_t* ids = ci(ids_host);
  const int64_t* slot = static_cast<const int64_t*>(slot_row.data_ptr());
  std::vector<int> hit, miss;
  hit.reserve(R);
  miss.reserve(R);
  for (int64_t r = 0; r < R; ++r) {
    STD_TORCH_CHECK(ids[r] >= 0 && ids[r] < n_expert, "strata: moe_dispatch: expert id ", ids[r], " out of range");
    (slot[ids[r]] >= 0 ? hit : miss).push_back(static_cast<int>(r));
  }
  auto by_expert = [&](int a, int b) { return ids[a] < ids[b]; };
  float* ph = mf(parts_host);
  // tetnic: Strata's route tail skip on the host dispatch (VLLM_STRATA_TAIL_SKIP=R, read once; 0 = off, the device
  // plan reads the same knob): a missed expert that every row of the window routes at rank >= R (the smallest router
  // weights) is neither copied nor computed; its rows stay zero, without renormalising.
  static const int tail_skip = [] {
    const char* v = std::getenv("VLLM_STRATA_TAIL_SKIP");
    return v != nullptr ? std::atoi(v) : 0;
  }();
  if (tail_skip > 0 && !miss.empty()) {
    std::vector<int> min_rank(static_cast<size_t>(n_expert), static_cast<int>(k));
    for (int r : miss) min_rank[ids[r]] = std::min(min_rank[ids[r]], r % static_cast<int>(k));
    std::vector<int> keep;
    keep.reserve(miss.size());
    for (int r : miss) {
      if (min_rank[ids[r]] >= tail_skip)
        std::memset(ph + static_cast<int64_t>(r) * n_embd, 0, n_embd * sizeof(float));
      else
        keep.push_back(r);
    }
    miss.swap(keep);
  }
  void* stream = cur_stream(parts_gpu);
  if (!hit.empty()) {
    std::stable_sort(hit.begin(), hit.end(), by_expert);
    auto* ps = static_cast<int64_t*>(ptr_stage.mutable_data_ptr());
    int32_t* ms = mi(meta_stage);
    int ng = 0;
    for (size_t i = 0; i < hit.size(); ++i) {
      if (i == 0 || ids[hit[i]] != ids[hit[i - 1]]) {
        ms[ng] = static_cast<int32_t>(i);
        ps[ng] = slot[ids[hit[i]]];
        ++ng;
      }
      ms[cap + 2 + i] = hit[i];
      ms[2 * cap + 2 + i] = static_cast<int32_t>(hit[i] / k);
      std::memset(ph + static_cast<int64_t>(hit[i]) * n_embd, 0, n_embd * sizeof(float));
    }
    ms[ng] = static_cast<int32_t>(hit.size());
    ms[cap + 1] = ng;
    Guard g(parts_gpu);
    auto cs = static_cast<cudaStream_t>(stream);
    STD_TORCH_CHECK(cudaMemcpyAsync(ex_ptr.mutable_data_ptr(), ps, ng * sizeof(int64_t), cudaMemcpyHostToDevice,
                                    cs) == cudaSuccess, "strata: moe_dispatch: plan copy failed");
    STD_TORCH_CHECK(cudaMemcpyAsync(ex_meta.mutable_data_ptr(), ms, (3 * cap + 2) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, cs) == cudaSuccess, "strata: moe_dispatch: plan copy failed");
    need_bytes(x_q8_1, q8_1_bytes(n_embd, n_tok), "x_q8_1");
    need_bytes(scratch, native_expert_scratch_bytes(cap, n_ff), "scratch");
    const auto L = sk::native_expert_layout(static_cast<int>(gu_type), static_cast<int>(d_type), n_embd, n_ff);
    const int32_t* dm = static_cast<const int32_t*>(ex_meta.data_ptr());
    sk::native_expert_grouped(L, reinterpret_cast<const unsigned long long*>(ex_ptr.data_ptr()), dm, dm + cap + 1,
                              dm + cap + 2, dm + 2 * cap + 2, cap, cap, x_q8_1.data_ptr(), scratch.mutable_data_ptr(),
                              mf(parts_gpu), stream, ng);
    n_hit = static_cast<int64_t>(hit.size());
  }
  if (!miss.empty()) {
    std::stable_sort(miss.begin(), miss.end(), by_expert);
    auto& pool = pool_of(handle);
    const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
    STD_TORCH_CHECK(n_ff <= skc::FF, "strata: moe_dispatch: n_ff ", n_ff, " exceeds the pool's ", skc::FF);
    const NativeActs acts(f, cf(x_host), n_tok, n_embd);
    const auto* base = static_cast<const uint8_t*>(arena.data_ptr());
    std::vector<skc::ExpertJobMulti> jobs;
    jobs.reserve(miss.size());
    for (size_t i = 0; i < miss.size(); ++i) {
      if (i == 0 || ids[miss[i]] != ids[miss[i - 1]]) {
        const int64_t off = static_cast<int64_t>(ids[miss[i]]) * blob;
        STD_TORCH_CHECK(off + static_cast<int64_t>(f.bytes) <= arena.numel(), "strata: moe_dispatch: expert ",
                        ids[miss[i]], " is outside the arena");
        jobs.emplace_back();
        jobs.back().blob = base + off;
        jobs.back().nt = 0;
      }
      auto& job = jobs.back();
      const int t = miss[i] / static_cast<int>(k);
      job.act[job.nt] = acts.actq(t);
      job.nact[job.nt] = acts.nact(t, f.act_bytes);
      job.out[job.nt] = ph + static_cast<int64_t>(miss[i]) * n_embd;
      ++job.nt;
    }
    if (handle2 > 0 && arena2 != nullptr && jobs.size() > 1) {
      STD_TORCH_CHECK(arena2->numel() == arena.numel(), "strata: moe_dispatch: arena copies differ in size");
      const auto* base2 = static_cast<const uint8_t*>(arena2->data_ptr());
      std::vector<skc::ExpertJobMulti> jobs2;
      std::vector<skc::ExpertJobMulti> jobs1;
      jobs1.reserve(jobs.size());
      jobs2.reserve(jobs.size());
      for (size_t j = 0; j < jobs.size(); ++j) {
        if (j % 2 == 0) {
          jobs1.push_back(jobs[j]);
        } else {
          jobs2.push_back(jobs[j]);
          jobs2.back().blob = base2 + (static_cast<const uint8_t*>(jobs[j].blob) - base);
        }
      }
      auto& pool2 = pool_of(handle2);
      auto other = std::async(std::launch::async, [&] {
        pool2.run_split_multi_native(f, jobs2.data(), static_cast<int>(jobs2.size()));
      });
      pool.run_split_multi_native(f, jobs1.data(), static_cast<int>(jobs1.size()));
      other.get();
    } else {
      pool.run_split_multi_native(f, jobs.data(), static_cast<int>(jobs.size()));
    }
  }
#endif
  return n_hit;
}

int64_t moe_dispatch(int64_t handle, int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff,
                     const Tensor& ids_host, const Tensor& slot_row, const Tensor& arena, int64_t blob,
                     const Tensor& x_host, Tensor& parts_host, int64_t n_tok, int64_t k, Tensor& ptr_stage,
                     Tensor& meta_stage, Tensor& ex_ptr, Tensor& ex_meta, const Tensor& x_q8_1, Tensor& scratch,
                     Tensor& parts_gpu, int64_t cap) {
  return moe_dispatch_impl(handle, gu_type, d_type, n_embd, n_ff, ids_host, slot_row, arena, blob, x_host, parts_host,
                           n_tok, k, ptr_stage, meta_stage, ex_ptr, ex_meta, x_q8_1, scratch, parts_gpu, cap, 0,
                           nullptr);
}

// tetnic: the prompt path's CPU share (Strata's STRATA_PREFILL_CPU_SHARE, rewritten from its intent): the CPU pool,
// idle while a prompt is read, computes the non-resident experts few tokens route to instead of the GPU streaming them
// over PCIe. pairs [m, 2] int32 (expert, token), grouped by expert; out_host row i = pair i's expert output (before the
// routing weight). Runs on a background thread so the host can launch the GPU's share meanwhile; wait() joins it.
std::mutex g_cpu_jobs_mu;
std::map<int64_t, std::future<int64_t>> g_cpu_jobs;
int64_t g_cpu_job_next = 1;

int64_t tetnic_cpu_experts_start(int64_t handle, int64_t gu_type, int64_t d_type, int64_t n_embd, int64_t n_ff,
                                 const Tensor& arena, int64_t blob, const Tensor& x_host, const Tensor& pairs,
                                 Tensor& out_host) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  const int64_t m = pairs.numel() / 2;
  need_cpu(pairs, ST::Int, 2 * m, "pairs");
  need_cpu(out_host, ST::Float, m * n_embd, "out_host");
  STD_TORCH_CHECK(x_host.is_cpu() && x_host.is_contiguous() && x_host.scalar_type() == ST::Float &&
                      x_host.numel() % n_embd == 0, "strata: x_host is a contiguous CPU float [T, n_embd]");
  STD_TORCH_CHECK(n_ff <= skc::FF, "strata: tetnic_cpu_experts: n_ff ", n_ff, " exceeds the pool's ", skc::FF);
  const auto f = native_fmt_checked(gu_type, d_type, n_embd, n_ff);
  auto job = [=]() mutable -> int64_t {
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t* pr = ci(pairs);
    const float* x = cf(x_host);
    // only the tokens the pairs use are quantized, in a compact copy
    std::vector<int32_t> tok_of(static_cast<size_t>(x_host.numel() / n_embd), -1);
    std::vector<float> xc;
    for (int64_t i = 0; i < m; ++i) {
      const int32_t t = pr[2 * i + 1];
      if (tok_of[t] < 0) {
        tok_of[t] = static_cast<int32_t>(xc.size() / n_embd);
        xc.insert(xc.end(), x + t * n_embd, x + (t + 1) * n_embd);
      }
    }
    const NativeActs acts(f, xc.data(), static_cast<int64_t>(xc.size() / n_embd), n_embd);
    const auto* base = static_cast<const uint8_t*>(arena.data_ptr());
    float* out = mf(out_host);
    std::vector<skc::ExpertJobMulti> jobs;
    for (int64_t i = 0; i < m; ++i) {
      const int32_t e = pr[2 * i];
      if (jobs.empty() || i == 0 || pr[2 * (i - 1)] != e || jobs.back().nt == skc::MAXT) {
        const int64_t off = static_cast<int64_t>(e) * blob;
        STD_TORCH_CHECK(off + static_cast<int64_t>(f.bytes) <= arena.numel(), "strata: tetnic_cpu_experts: expert ",
                        e, " is outside the arena");
        jobs.emplace_back();
        jobs.back().blob = base + off;
        jobs.back().nt = 0;
      }
      auto& jb = jobs.back();
      const int32_t c = tok_of[pr[2 * i + 1]];
      jb.act[jb.nt] = acts.actq(c);
      jb.nact[jb.nt] = acts.nact(c, f.act_bytes);
      jb.out[jb.nt] = out + i * n_embd;
      ++jb.nt;
    }
    if (!jobs.empty()) pool_of(handle).run_split_multi_native(f, jobs.data(), static_cast<int>(jobs.size()));
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
  };
  std::lock_guard<std::mutex> lock(g_cpu_jobs_mu);
  const int64_t ticket = g_cpu_job_next++;
  g_cpu_jobs.emplace(ticket, std::async(std::launch::async, std::move(job)));
  return ticket;
#else
  return 0;
#endif
}

// Returns the job's own run time (ns, from its start on the worker thread): the CPU side of the share's balance.
int64_t tetnic_cpu_experts_wait(int64_t ticket) {
  std::future<int64_t> fut;
  {
    std::lock_guard<std::mutex> lock(g_cpu_jobs_mu);
    auto it = g_cpu_jobs.find(ticket);
    STD_TORCH_CHECK(it != g_cpu_jobs.end(), "strata: tetnic_cpu_experts_wait: no job ", ticket);
    fut = std::move(it->second);
    g_cpu_jobs.erase(it);
  }
  return fut.get();  // rethrows the job's error, if any
}

// tetnic: a CPU expert pool whose workers are pinned to exactly these logical processors (one pool per NUMA node).
int64_t cpu_pool_create_on(const std::vector<int64_t>& cores, bool host_works) {
  need_cpu_experts();
#if STRATA_TORCH_CPU_EXPERTS
  STD_TORCH_CHECK(!cores.empty(), "strata: cpu_pool_create_on needs at least one core");
  skc::ExpertPool::set_next_cores(std::vector<int>(cores.begin(), cores.end()));
  auto pool = std::make_unique<skc::ExpertPool>(static_cast<int>(cores.size()), true, host_works);
  std::lock_guard<std::mutex> lock(g_pools_mu);
  const int64_t h = g_next_pool++;
  g_pools.emplace(h, std::move(pool));
  return h;
#else
  return 0;
#endif
}

// tetnic: a window's MoE layers driven from C++ instead of FlashNextRunner's Python loop. Per layer: replay its segment
// graph (graph_execs[l] = torch.cuda.CUDAGraph.raw_cuda_graph_exec()), read the routing (into ids_rows[l], kept for the
// heat policy) and the FFN input back, moe_dispatch (GPU hits + CPU pool), queue the CPU parts for the next segment;
// graph_execs[L] is the head. Each parts copy is queued before the next sync, so it has landed before the next
// moe_dispatch rewrites parts_host. Returns the hits (resident routed rows) of the window.
// tetnic: a window's host inputs in one call (FlashNextRunner.window's per-row Python, rewritten from its intent):
// in_host = [tokens (MT) | QSA step fields (4 per row, MT rows) | positions per head group (MT * nh each)] and the PLE
// rows: each row's n-gram context (the two tokens before it, `prev` for the first rows), its 16 table rows gathered
// from the mapped table and dequantized into ple_out [MT, 16, PLE_HEAD_DIM]. Same values as the Python path.
int64_t ple_format_row_bytes(int64_t fmt, int64_t dim = 0);

void tetnic_window_inputs(const std::vector<int64_t>& tokens, int64_t pos0, const std::vector<int64_t>& prev,
                          const std::vector<int64_t>& qs, const std::vector<int64_t>& n_pos, int64_t mt,
                          Tensor& in_host, const Tensor& ple_table, int64_t ple_fmt, Tensor& ple_out,
                          const std::vector<int64_t>& ple_consts, int64_t dim = 0) {
  const int64_t T = static_cast<int64_t>(tokens.size());
  STD_TORCH_CHECK(T >= 1 && T <= mt && prev.size() == 2, "strata: tetnic_window_inputs: bad window");
  int64_t in_len = 5 * mt;
  for (int64_t nh : n_pos) in_len += mt * nh;
  need_cpu(in_host, ST::Int, in_len, "in_host");
  const int64_t D = dim > 0 ? dim : sk::PLE_HEAD_DIM;
  const int64_t rb = ple_format_row_bytes(ple_fmt, D);
  need_cpu(ple_out, ST::Float, mt * sk::PLE_N_HEADS * D, "ple_out");
  STD_TORCH_CHECK(ple_table.is_cpu() && ple_table.scalar_type() == ST::Byte && ple_table.numel() % rb == 0,
                  "strata: ple_table is the CPU uint8 [rows, row_bytes] table");
  int32_t* in = mi(in_host);
  const auto shapes = qsa_shapes(qs);
  std::vector<int32_t> tok(static_cast<size_t>(T)), pv(static_cast<size_t>(2 * T));
  int32_t a = static_cast<int32_t>(prev[0]), b = static_cast<int32_t>(prev[1]);
  for (int64_t j = 0; j < T; ++j) {
    tok[j] = static_cast<int32_t>(tokens[j]);
    in[j] = tok[j];
    sk::qsa_step_fill(in + mt + 4 * j, pos0 + j, shapes);
    pv[2 * j] = a;
    pv[2 * j + 1] = b;
    a = b;
    b = tok[j];
  }
  int64_t o = 5 * mt;
  for (int64_t nh : n_pos) {
    for (int64_t t = 0; t < T; ++t)
      for (int64_t h = 0; h < nh; ++h) in[o + t * nh + h] = static_cast<int32_t>(pos0 + t);
    o += mt * nh;
  }
  sk::PleConsts consts;
  if (ple_consts.size() == 36) {
    for (int i = 0; i < sk::NGRAM_SIZE; ++i) consts.mult[i] = static_cast<uint64_t>(ple_consts[i]);
    for (int i = 0; i < sk::PLE_N_HEADS; ++i) consts.vocab[i] = static_cast<uint64_t>(ple_consts[3 + i]);
    for (int i = 0; i < sk::PLE_N_HEADS; ++i) consts.offset[i] = static_cast<uint64_t>(ple_consts[19 + i]);
    consts.eos = static_cast<int32_t>(ple_consts[35]);
  } else {
    consts = sk::ple_artifact_consts();
  }
  std::vector<uint32_t> rows(static_cast<size_t>(T * sk::PLE_N_HEADS));
  sk::ngram_rows(tok.data(), pv.data(), static_cast<int>(T), consts, rows.data());
  const auto& info = sk::ple_format_info(static_cast<sk::PleFormat>(ple_fmt));
  const auto* table = static_cast<const uint8_t*>(ple_table.data_ptr());
  const int64_t n_rows = ple_table.numel() / rb;
  float* out = mf(ple_out);
  for (int64_t i = 0; i < T * sk::PLE_N_HEADS; ++i) {
    STD_TORCH_CHECK(static_cast<int64_t>(rows[i]) < n_rows, "strata: PLE row ", rows[i], " outside the table");
    info.dequant(table + static_cast<int64_t>(rows[i]) * rb, 1.0f, out + i * D, (int)D);
  }
}

// tetnic: the expert cache's swap-in copies, deferred into the next window loop. Issued all at once after a window they
// sat on the PCIe copy engine ahead of the loop's small per-layer transfers (RTX 3060: the loop's GPU wait 20 -> 25 ms
// a window with 64 swaps); the loop issues a slice per layer right after its routing sync, while the CPU computes the
// misses and the link is idle (at 1). On the V100 box that slot cost the verify window 2-6 ms (the DMA reads host RAM
// while the pool does), so at 2 issues the slice right after the layer's graph launch instead: the GPU computes, the
// CPU waits in the sync. tetnic_swap_queue sets the copies (flushing any left over), tetnic_swap_flush issues
// what is left (for paths without the loop). The copies keep the stream order of the copy stream they are queued on.
struct SwapQueue {
  cudaStream_t stream = nullptr;
  int64_t at = 1;
  std::vector<int64_t> dst, src, bytes;
  size_t next = 0;
  size_t issue(size_t n) {
    size_t done = 0;
    for (; next < dst.size() && done < n; ++next, ++done) {
      const auto e = cudaMemcpyAsync(reinterpret_cast<void*>(dst[next]), reinterpret_cast<const void*>(src[next]),
                                     static_cast<size_t>(bytes[next]), cudaMemcpyHostToDevice, stream);
      STD_TORCH_CHECK(e == cudaSuccess, "strata: swap copy: ", cudaGetErrorString(e));
    }
    return done;
  }
  size_t left() const { return dst.size() - next; }
};
SwapQueue g_swap;

int64_t tetnic_swap_flush() { return static_cast<int64_t>(g_swap.issue(g_swap.left())); }

void tetnic_swap_queue(int64_t stream, const std::vector<int64_t>& dst, const std::vector<int64_t>& src,
                       const std::vector<int64_t>& bytes, int64_t at) {
  STD_TORCH_CHECK(at == 1 || at == 2, "strata: tetnic_swap_queue: at must be 1 (CPU miss work) or 2 (GPU segment)");
  STD_TORCH_CHECK(dst.size() == src.size() && dst.size() == bytes.size(), "strata: tetnic_swap_queue: lengths differ");
  tetnic_swap_flush();
  g_swap.stream = reinterpret_cast<cudaStream_t>(stream);
  g_swap.dst = dst;
  g_swap.src = src;
  g_swap.bytes = bytes;
  g_swap.next = 0;
  g_swap.at = at;
}

// tetnic_window_loop's time split (tetnic_loop_prof reads and resets it): windows, total, blocked in the per-layer
// sync (the GPU's share: segment + hits), in moe_dispatch (plan + CPU pool for the misses), all in ns.
std::atomic<int64_t> g_loop_prof[4] = {0, 0, 0, 0};

std::vector<int64_t> tetnic_loop_prof(bool reset) {
  std::vector<int64_t> v(4);
  for (int i = 0; i < 4; ++i) v[i] = reset ? g_loop_prof[i].exchange(0) : g_loop_prof[i].load();
  return v;
}

int64_t tetnic_window_loop(const std::vector<int64_t>& graph_execs, const std::vector<Tensor>& ids_rows,
                           const std::vector<Tensor>& slot_rows, const std::vector<Tensor>& arenas,
                           const std::vector<int64_t>& gu_types, const std::vector<int64_t>& d_types,
                           const std::vector<int64_t>& blobs, int64_t handle, int64_t n_embd, int64_t n_ff,
                           const Tensor& ids_dev, const Tensor& x_dev, Tensor& x_host, Tensor& parts_host,
                           Tensor& parts_cpu, int64_t n_tok, int64_t k, Tensor& ptr_stage, Tensor& meta_stage,
                           Tensor& ex_ptr, Tensor& ex_meta, const Tensor& x_q8_1, Tensor& scratch, Tensor& parts_gpu,
                           int64_t cap, int64_t handle2, const std::vector<Tensor>& arenas2) {
  const size_t L = arenas.size();
  STD_TORCH_CHECK(arenas2.empty() || arenas2.size() == L, "strata: tetnic_window_loop: arenas2 must be per layer");
  STD_TORCH_CHECK(graph_execs.size() == L + 1 && ids_rows.size() == L && slot_rows.size() == L &&
                      gu_types.size() == L && d_types.size() == L && blobs.size() == L,
                  "strata: tetnic_window_loop: per-layer lists must have the same length (+1 graph for the head)");
  const int64_t R = n_tok * k;
  need(ids_dev, ST::Int, R, "ids_dev");
  need(x_dev, ST::Float, n_tok * n_embd, "x_dev");
  need(parts_cpu, ST::Float, R * n_embd, "parts_cpu");
  Guard g(parts_gpu);
  auto cs = static_cast<cudaStream_t>(cur_stream(parts_gpu));
  auto ok = [](cudaError_t e, const char* what) {
    STD_TORCH_CHECK(e == cudaSuccess, "strata: tetnic_window_loop: ", what, ": ", cudaGetErrorString(e));
  };
  int64_t hits = 0, t_wait = 0, t_disp = 0;
  using clk = std::chrono::steady_clock;
  const auto ns = [](clk::time_point a, clk::time_point b) {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  const auto t0 = clk::now();
  for (size_t l = 0; l <= L; ++l) {
    ok(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_execs[l]), cs), "graph launch");
    if (l == L) break;
    if (g_swap.at == 2 && g_swap.left()) g_swap.issue((g_swap.left() + (L - l) - 1) / (L - l));
    ok(cudaMemcpyAsync(ids_rows[l].mutable_data_ptr(), ids_dev.data_ptr(), R * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, cs), "routing copy");
    ok(cudaMemcpyAsync(x_host.mutable_data_ptr(), x_dev.data_ptr(), n_tok * n_embd * sizeof(float),
                       cudaMemcpyDeviceToHost, cs), "input copy");
    const auto a = clk::now();
    ok(cudaStreamSynchronize(cs), "sync");
    const auto b = clk::now();
    if (g_swap.at == 1 && g_swap.left()) g_swap.issue((g_swap.left() + (L - l) - 1) / (L - l));  // this layer's slice of the swap copies
    const int64_t h = moe_dispatch_impl(handle, gu_types[l], d_types[l], n_embd, n_ff, ids_rows[l], slot_rows[l],
                                        arenas[l], blobs[l], x_host, parts_host, n_tok, k, ptr_stage, meta_stage,
                                        ex_ptr, ex_meta, x_q8_1, scratch, parts_gpu, cap, handle2,
                                        arenas2.empty() ? nullptr : &arenas2[l]);
    t_wait += ns(a, b);
    t_disp += ns(b, clk::now());
    hits += h;
    if (h < R)
      ok(cudaMemcpyAsync(parts_cpu.mutable_data_ptr(), parts_host.data_ptr(), R * n_embd * sizeof(float),
                         cudaMemcpyHostToDevice, cs), "parts copy");
    else
      ok(cudaMemsetAsync(parts_cpu.mutable_data_ptr(), 0, R * n_embd * sizeof(float), cs), "parts clear");
  }
  tetnic_swap_flush();
  g_loop_prof[0] += 1;
  g_loop_prof[1] += ns(t0, clk::now());
  g_loop_prof[2] += t_wait;
  g_loop_prof[3] += t_disp;
  return hits;
}

// The PLE table's row formats (ngram.hpp's list, in PleFormat order: IQ4_NL, Q5_0, F8_E4M3, Q5_1, Q8_0, Q4_0, BF16).
int64_t ple_format_count() { return sk::ple_format_count(); }
int64_t ple_format_row_bytes(int64_t fmt, int64_t dim) {
  STD_TORCH_CHECK(fmt >= 0 && fmt < sk::ple_format_count(), "strata: PLE format ", fmt, " out of range");
  if (dim > 0) return sk::ple_row_bytes(static_cast<int>(dim), static_cast<sk::PleFormat>(fmt));
  return sk::ple_format_info(static_cast<sk::PleFormat>(fmt)).row_bytes;
}

// rows [n, row_bytes] from the table (by ngram_rows' indices) -> out [n, dim] floats. dim: head dim (default 160).
// metadata scale (F8_E4M3 only; ignored otherwise).
void ple_rows_dequant(int64_t fmt, double scale, const Tensor& rows, Tensor& out, int64_t n, int64_t dim = 0) {
  const int64_t D = dim > 0 ? dim : sk::PLE_HEAD_DIM;
  const int64_t rb = ple_format_row_bytes(fmt, D);
  need_cpu(rows, ST::Byte, n * rb, "rows");
  need_cpu(out, ST::Float, n * D, "out");
  const auto& info = sk::ple_format_info(static_cast<sk::PleFormat>(fmt));
  const auto* r = static_cast<const uint8_t*>(rows.data_ptr());
  for (int64_t i = 0; i < n; ++i) info.dequant(r + i * rb, static_cast<float>(scale), mf(out) + i * D, (int)D);
}

}  // namespace

STABLE_TORCH_LIBRARY(_strata_C, m) {
  m.def("f32_to_f16(Tensor x, Tensor(a!) y) -> ()");
  m.def("f32_to_bf16(Tensor x, Tensor(a!) y) -> ()");
  m.def("silu_(Tensor(a!) x) -> ()");
  m.def("scale_(Tensor(a!) x, float s) -> ()");
  m.def("add_(Tensor(a!) dst, Tensor src) -> ()");
  m.def("rms_norm_weighted_(Tensor(a!) x, Tensor? w, int rows, int cols, float eps) -> ()");
  m.def(
      "gdn_conv_silu(Tensor(a!) history, Tensor input, Tensor weights, Tensor(b!) raw_out, Tensor(c!) silu_out, "
      "int channels, int d_conv) -> ()");
  m.def("gdn_l2_norm_(Tensor(a!) x, int rows, int cols, float eps) -> ()");
  m.def("gdn_beta_gate_(Tensor(a!) beta, int heads) -> ()");
  m.def("gdn_gate(Tensor alpha, Tensor dt, Tensor ssm_a, Tensor(a!) gate, int heads) -> ()");
  m.def("gdn_out_norm(Tensor output, Tensor z, Tensor gamma, Tensor(a!) dst, int heads, int cols, float eps) -> ()");
  m.def(
      "gdn_step(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(b!) output, int S, "
      "int h_k, int h_v) -> ()");
  m.def("fused_gdn_conv_l2(Tensor(a!) history, Tensor qkv, Tensor conv_w, Tensor(b!) h, int channels, int qk_heads, "
        "float eps) -> ()");
  m.def("fused_gdn_ab(Tensor x, Tensor w_alpha, Tensor w_beta, Tensor dt, Tensor ssm_a, Tensor(a!) gate, "
        "Tensor(b!) beta, int n_embd, int h_v) -> ()");
  m.def("fused_gdn_step_norm(Tensor(a!) state, Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor z, "
        "Tensor gamma, float eps, Tensor(b!) y, int h_k, int h_v) -> ()");
  m.def("gdn_conv_l2_multi(Tensor history, Tensor qkv, Tensor conv_w, Tensor(a!) h, int channels, int qk_heads, "
        "float eps, int n_tok) -> ()");
  m.def("gdn_conv_commit(Tensor(a!) history, Tensor qkv, int channels, Tensor n_keep) -> ()");
  m.def("gdn_ab_multi(Tensor x, Tensor w_alpha, Tensor w_beta, Tensor dt, Tensor ssm_a, Tensor(a!) gate, "
        "Tensor(b!) beta, int n_embd, int h_v, int n_tok) -> ()");
  m.def("gdn_step_norm_multi(Tensor(a!) state, Tensor h, int conv_channels, Tensor gate, Tensor beta, Tensor z, "
        "Tensor gamma, float eps, Tensor(b!) y, int h_k, int h_v, int n_tok, Tensor? n_keep) -> ()");
  m.def("qsa_rms_norm_weighted(Tensor x, Tensor gamma, Tensor(a!) out, int n_cols, int n_rows, float eps) -> ()");
  m.def(
      "qsa_rms_norm_grouped(Tensor x, Tensor gamma, Tensor(a!) out, int n_cols, int groups, int n_rows, float eps) "
      "-> ()");
  m.def("qsa_gate_apply(Tensor attn, Tensor q_full, Tensor(a!) out, int n_head, int head_dim) -> ()");
  m.def(
      "rope_scaling_set(int type, float freq_base, float factor, float freq_scale_in, float orig_ctx, "
      "float ext_factor, float attn_factor, float beta_fast, float beta_slow) -> ()");
  m.def("rope_apply(Tensor x, Tensor(a!) out, int rows, int head_dim, int n_rot, Tensor positions) -> ()");
  m.def(
      "qsa_rms_norm_rope(Tensor x, int in_stride, Tensor gamma, Tensor(a!) out, int rows, int head_dim, int n_rot, "
      "float eps, Tensor positions) -> ()");
  m.def("norm_rope_usable(int head_dim, int n_rot) -> bool");
  m.def(
      "moe_combine(Tensor parts, Tensor weights, Tensor? shared, Tensor(a!) output, int n_embd, int k, int n_tok) "
      "-> ()");
  m.def("mmvq_supported(int ggml_type) -> bool");
  m.def("mmvq_weight_bytes(int ggml_type, int n_in, int n_out) -> int");
  m.def("q8_1_bytes(int n_in, int ncols) -> int");
  m.def("quantize_q8_1(Tensor x, Tensor(a!) x_q8_1, int n_in, int ncols) -> ()");
  m.def("swiglu_quantize_q8_1(Tensor gate, Tensor up, Tensor(a!) x_q8_1, int n_in, int ncols) -> ()");
  m.def("mmvq(int ggml_type, Tensor weights, Tensor x_q8_1, Tensor(a!) y, int n_in, int n_out, int ncols) -> ()");
  m.def("router_top10(Tensor logits, Tensor(a!) ids, Tensor(b!) weights, int n_tok, int n_expert=512, int k=10) -> ()");
  m.def("bf16_gemv(Tensor x, Tensor w, Tensor(a!) y, int n_in, int n_out, int ncols) -> ()");
  m.def("fwht256_(Tensor(a!) x, int n_rows) -> ()");
  m.def("qsa_step_fill(Tensor(a!) step, int pos, int[] shapes) -> ()");
  m.def("qsa_decode_attn_scratch_floats(int cap, int[] shapes) -> int");
  m.def(
      "kv_append_q8_step(Tensor(a!) k_q, Tensor(b!) v_q, Tensor(c!) k_scale, Tensor(d!) v_scale, Tensor page_table, "
      "Tensor step, Tensor kcur, Tensor vcur, int[] shapes) -> ()");
  m.def("kv_stream_map_ints(int n_slots) -> int");
  m.def("kv_append_q8_step_host(Tensor(a!) k_q, Tensor(b!) v_q, Tensor(c!) k_scale, Tensor(d!) v_scale, Tensor page_table, "
        "Tensor step, Tensor kcur, Tensor vcur, int[] shapes, Tensor hk_q, Tensor hv_q, Tensor hk_s, Tensor hv_s) -> ()");
  m.def("kv_stream_resolve_q8(Tensor(a!) page_table, Tensor(b!) map, int n_slots, Tensor(c!) k_q, Tensor(d!) v_q, "
        "Tensor(e!) k_scale, Tensor(f!) v_scale, Tensor hk_q, Tensor hv_q, Tensor hk_s, Tensor hv_s, Tensor ids, "
        "Tensor steps, int n_q, int cap, int[] shapes) -> ()");
  m.def("kv_stream_reset(Tensor(a!) page_table, Tensor(b!) map, int n_slots) -> ()");
  m.def("kv_stream_counters(Tensor(a!) page_table, Tensor(b!) map, int n_slots) -> int[]");
  m.def("kv_stage_from_host_q8(Tensor(a!) k_q, Tensor(b!) v_q, Tensor(c!) k_scale, Tensor(d!) v_scale, "
        "Tensor page_table, Tensor hk_q, Tensor hv_q, Tensor hk_s, Tensor hv_s, int n_blocks, int[] shapes) -> ()");
  m.def(
      "kv_gather_q8_step(Tensor k_q, Tensor v_q, Tensor k_scale, Tensor v_scale, Tensor page_table, Tensor ids, "
      "Tensor step, int max_ids, int[] shapes, Tensor(a!) k_scratch, Tensor(b!) v_scratch) -> ()");
  m.def(
      "qsa_decode_attn_step(Tensor q, Tensor k_q, Tensor v_q, Tensor k_scale, Tensor v_scale, Tensor page_table, "
      "Tensor ids, Tensor step, int cap, int[] shapes, Tensor(a!) scratch, Tensor(b!) attn) -> ()");
  m.def(
      "qsa_indexer_append(Tensor raw, Tensor step, int pos_base, Tensor gamma, float eps, Tensor(a!) tail, "
      "Tensor(b!) dead, Tensor(c!) pooled, Tensor(d!) block_pos, int max_cells, int[] shapes) -> ()");
  m.def(
      "qsa_block_scores(Tensor pooled, Tensor dead, Tensor q_idx, Tensor steps, int nq, int max_blocks, "
      "int[] shapes, Tensor(a!) scores) -> ()");
  m.def(
      "qsa_block_topk(Tensor scores, Tensor steps, int nq, int max_blocks, int cap, int[] shapes, Tensor(a!) ids) "
      "-> ()");

  m.def(
      "set_native_precision(bool gr_native_mmvf, bool gr_fp32_activations, bool ple_native_bf16, "
      "bool ple_native_postops, bool shared_native_bf16) -> ()");
  m.def("gr_workspace_bytes(int n_embd, int hc, int hc_lr) -> int");
  m.def(
      "gr_read(Tensor R, Tensor w_norm, Tensor w_down, Tensor w_up, Tensor? w_inject, float eps, int n_embd, int hc, "
      "int hc_lr, Tensor(a!) workspace, Tensor(b!) mixed, Tensor(c!)? inject) -> ()");
  m.def(
      "gr_write(Tensor R, Tensor block_out, Tensor inject, Tensor(a!) R_out, int n_embd, int hc, int hc_lr, "
      "int n_tok) -> ()");
  m.def("fused_gr_supported(int n_embd, int hc, int hc_lr) -> bool");
  m.def("fused_gr_check() -> int");
  m.def("gpu_stamp(Tensor(a!) buf, int i) -> ()");
  m.def("gr_stamp_into(Tensor(a!) buf, int i0) -> ()");
  m.def(
      "fused_gr_read(Tensor(a!) R, Tensor w_norm, Tensor w_down, Tensor w_up, Tensor? w_inject, float eps, bool apply, "
      "Tensor? bo_prev, Tensor? inj_prev, Tensor(b!) lo, Tensor(c!) rs, Tensor(d!)? inject_out, Tensor(e!) mixed, "
      "int n_embd, int hc, int hc_lr, int n_tok, Tensor(f!)? xn_scratch, Tensor? q8_down_inject=None, "
      "Tensor? q8_up=None) -> ()");
  m.def("ple_block_scratch_bytes(int n=0) -> int");
  m.def(
      "ple_block(Tensor emb, Tensor hidden, Tensor hist, Tensor value_bf16, Tensor norm_key, Tensor norm_query, "
      "Tensor norm_conv, Tensor conv1d_f16, Tensor? key_bf16, Tensor? key_native, int key_native_type, "
      "Tensor(a!)? key_q8_1, Tensor(b!) scratch, Tensor(c!) result, Tensor(d!)? normalized, Tensor(e!)? key, "
      "Tensor(f!)? value, Tensor(g!)? gate, Tensor(h!)? gated, Tensor(i!)? conv) -> ()");
  m.def("ple_history_advance(Tensor(a!) hist, Tensor normalized) -> ()");
  m.def(
      "ple_postops_batch(Tensor(a!) key, Tensor(a!) hidden, Tensor value, Tensor(a!) hist, Tensor norm_key, "
      "Tensor norm_query, Tensor norm_conv, Tensor conv1d_f16, Tensor(a!) query_norm, Tensor(a!) gated, "
      "Tensor(a!) gate, int T, Tensor(a!)? snap=None) -> ()");
  m.def("ngram_rows(Tensor tokens, Tensor prev, Tensor(a!) out, int n_tok, int[] ple_consts) -> ()");
  m.def(
      "shared_expert(int n_tok, Tensor x, Tensor? x_bf16, int gate_type, Tensor gate_w, int up_type, Tensor up_w, "
      "int down_type, Tensor down_w, Tensor(a!) q8_1, Tensor gate_inp_bf16, Tensor(b!) gate, Tensor(c!) up, "
      "Tensor(d!) g, Tensor(e!) out, int n_embd, int n_ff, Tensor? x_q8_1_ready) -> ()");
  m.def("embed_type_supported(int ggml_type) -> bool");
  m.def("iq_row_bytes(int ggml_type, int n) -> int");
  m.def("iq_embed_rows(int ggml_type, Tensor table, Tensor tokens, int n_tok, int n_embd, Tensor(a!) out) -> ()");
  m.def("iq_dequant_f32(int ggml_type, Tensor src, int n, Tensor(a!) out) -> ()");
  m.def("native_expert_supported(int gu_type, int d_type, int n_embd, int n_ff) -> bool");
  m.def("native_expert_layout(int gu_type, int d_type, int n_embd, int n_ff) -> int[]");
  m.def("native_expert_scratch_bytes(int cap_entries, int n_ff) -> int");
  m.def(
      "native_expert_grouped(int gu_type, int d_type, int n_embd, int n_ff, Tensor grp_ptr, Tensor grp_start, "
      "Tensor n_groups, Tensor ent_dst, Tensor ent_tok, int cap_groups, int cap_entries, Tensor x_q8_1, int n_tok, "
      "Tensor(a!) scratch, Tensor(b!) out, int out_rows, int grid_groups) -> ()");
  m.def(
      "moe_group_resident(Tensor ids, int n, int k_per_tok, Tensor base, int blob, Tensor(a!) grp_ptr, "
      "Tensor(b!) grp_start, Tensor(c!) counts, Tensor(d!) ent_dst, Tensor(e!) ent_tok) -> ()");
  m.def(
      "tetnic_moe_devplan(Tensor ids, int n, int k, Tensor slot_addr, Tensor host_arena, int blob, Tensor(a!) stage, "
      "int stage_cap, int skip_rank, Tensor(b!) grp_ptr, Tensor(c!) grp_start, Tensor(d!) counts, "
      "Tensor(e!) ent_dst, Tensor(f!) ent_tok, Tensor(g!) gather_src, Tensor(h!) gather_dst) -> ()");
  m.def("tetnic_expert_gather(Tensor gather_src, Tensor gather_dst, Tensor counts, int blob, int cap) -> ()");
  m.def("pf_mmq_fits(int type, int w_rows) -> bool");
  m.def("pf_mmq_matrix_bytes(int type, int rows, int cols) -> int");
  m.def("pf_mmq_q8_bytes(int rows, int cols) -> int");
  m.def("pf_mmq_create() -> int");
  m.def("pf_mmq_quantize(Tensor x, Tensor ids, Tensor(a!) xq, int type, int cols, int ld, int rows) -> ()");
  m.def(
      "pf_mmq_run(int h, Tensor w, int type, int w_rows, int w_cols, int expert_bytes, int n, Tensor xq, "
      "Tensor bounds, Tensor ids, int total_rows, int max_rows, Tensor(a!) dst, int dst_row0, int ld_dst) -> ()");
  m.def(
      "pf_mmq_gather_native(Tensor blob, int up_off, int down_off, int gu_half_bytes, int d_bytes, "
      "Tensor(a!) grp_gu, int gu_off, Tensor(b!) grp_d, int d_off) -> ()");
  m.def("pf_mmq_swiglu(Tensor gu, Tensor(a!) h, int rows, int n_ff) -> ()");
  m.def("pf_mmq_iota(Tensor(a!) dst, int n) -> ()");
  m.def(
      "tetnic_window_loop(int[] graph_execs, Tensor[] ids_rows, Tensor[] slot_rows, Tensor[] arenas, int[] gu_types, "
      "int[] d_types, int[] blobs, int handle, int n_embd, int n_ff, Tensor ids_dev, Tensor x_dev, Tensor(a!) x_host, "
      "Tensor(b!) parts_host, Tensor(c!) parts_cpu, int n_tok, int k, Tensor(d!) ptr_stage, Tensor(e!) meta_stage, "
      "Tensor(f!) ex_ptr, Tensor(g!) ex_meta, Tensor x_q8_1, Tensor(h!) scratch, Tensor(i!) parts_gpu, int cap, "
      "int handle2, Tensor[] arenas2) -> int");
  m.def("cpu_pool_create_on(int[] cores, bool host_works) -> int");
  m.def(
      "tetnic_cpu_experts_start(int handle, int gu_type, int d_type, int n_embd, int n_ff, Tensor arena, int blob, "
      "Tensor x_host, Tensor pairs, Tensor(a!) out_host) -> int");
  m.def("tetnic_cpu_experts_wait(int ticket) -> int");
  m.def("tetnic_swap_queue(int stream, int[] dst, int[] src, int[] bytes, int at) -> ()");
  m.def("tetnic_swap_flush() -> int");
  m.def("tetnic_loop_prof(bool reset) -> int[]");
  m.def(
      "tetnic_window_inputs(int[] tokens, int pos0, int[] prev, int[] qs, int[] n_pos, int mt, Tensor(a!) in_host, "
      "Tensor ple_table, int ple_fmt, Tensor(b!) ple_out, int[] ple_consts, int dim) -> ()");
  m.def("cpu_experts_available() -> bool");
  m.def("native_cpu_fmt(int gu_type, int d_type, int n_embd, int n_ff) -> int[]");
  m.def("native_quant_act(int gu_type, int d_type, int n_embd, int n_ff, Tensor x, Tensor(a!) act, int nt) -> ()");
  m.def(
      "native_expert_cpu(int gu_type, int d_type, int n_embd, int n_ff, Tensor blob, Tensor x, Tensor(a!) out, int nt) "
      "-> ()");
  m.def("cpu_pool_create(int n_workers, bool pin, bool host_works) -> int");
  m.def("cpu_pool_destroy(int handle) -> ()");
  m.def("cpu_pool_stats(int handle, bool reset) -> float[]");
  m.def("cpu_pool_workers(int handle) -> int");
  m.def(
      "cpu_pool_run_native(int handle, int gu_type, int d_type, int n_embd, int n_ff, Tensor arena, Tensor blob_off, "
      "Tensor job_tok, Tensor job_dst, Tensor x, Tensor(a!) out, int n_jobs, int n_tok, int out_rows) -> ()");
  m.def(
      "moe_dispatch(int handle, int gu_type, int d_type, int n_embd, int n_ff, Tensor ids_host, Tensor slot_row, "
      "Tensor arena, int blob, Tensor x_host, Tensor(a!) parts_host, int n_tok, int k, Tensor(b!) ptr_stage, "
      "Tensor(c!) meta_stage, Tensor(d!) ex_ptr, Tensor(e!) ex_meta, Tensor x_q8_1, Tensor(f!) scratch, "
      "Tensor(g!) parts_gpu, int cap) -> int");
  m.def("moe_hit_grouped_scratch_bytes(int n_hits, int n_embd, int n_ff) -> int");
  m.def("quantize_q8_0_scaled(Tensor x, Tensor(a!) blocks, Tensor(b!) scales, int n) -> ()");
  m.def(
      "moe_grouped_s2(Tensor grp_ptr, Tensor grp_start, Tensor n_groups, Tensor ent_dst, Tensor ent_tok, "
      "int cap_groups, int cap_entries, Tensor x_q8_0, Tensor x_scales, Tensor(a!) scratch, Tensor(b!) out) -> ()");
  m.def("prefill_available() -> bool");
  m.def("gemm_create(int scratch_elems) -> int");
  m.def("gemm_destroy(int handle) -> ()");
  m.def("gemm_bf16(int handle, Tensor X, Tensor W, Tensor(a!) Y, int T, int N, int K, int ldy) -> ()");
  m.def("gemm_native(int handle, Tensor X, int ggml_type, Tensor W, Tensor(a!) Y, int T, int N, int K, int ldy) -> ()");
  m.def("pf_to_f16(Tensor x, Tensor(a!) y, int n) -> ()");
  m.def("pf_to_bf16(Tensor x, Tensor(a!) y, int n) -> ()");
  m.def("pf_gr_norm(Tensor R, Tensor w_norm, float eps, Tensor(a!) xn, Tensor(b!) xn16, int T) -> ()");
  m.def("pf_gr_silu(Tensor lo, Tensor(a!) lo16, int T) -> ()");
  m.def("pf_gr_mix(Tensor xn, Tensor gated, Tensor(a!) mixed, Tensor(b!) mixed16, Tensor(c!) mixed_h, int T) -> ()");
  m.def("pf_gr_write(Tensor(a!) R, Tensor bo, Tensor inj, int inj_ld, int T) -> ()");
  m.def("pf_gr_broadcast(Tensor e, Tensor(a!) R, int T) -> ()");
  m.def("pf_gdn_gates(Tensor ab, Tensor dt, Tensor ssm_a, Tensor(a!) gate, Tensor(b!) beta, int T) -> ()");
  m.def("pf_gdn_conv(Tensor(a!) history, Tensor qkv, Tensor conv_w, Tensor(b!) h, int T, float eps) -> ()");
  m.def("pf_gdn_recurrence(Tensor(a!) state, Tensor h, Tensor gate, Tensor beta, Tensor z, Tensor gamma, float eps, "
        "Tensor(b!) y, Tensor(c!) y16, int T) -> ()");
  m.def("pf_select_shape(int n_embd, int hc_lr, int ssm_hv, int n_head, int n_ff, int top_k) -> int");
  m.def("pf_route(Tensor logits, Tensor(a!) ids, Tensor(b!) weights, int T, int n_expert) -> ()");
  m.def("pf_swiglu_pair(Tensor g, Tensor u, Tensor(a!) h16, int n) -> ()");
  m.def("pf_moe_combine(Tensor D, Tensor slot, Tensor w, Tensor shared, Tensor sg, Tensor(a!) bo, int T) -> ()");
  m.def("pf_rms_rows(Tensor(a!) x, Tensor w, int rows, int cols, int ld, float eps) -> ()");
  m.def("pf_rope(Tensor(a!) x, int T, int heads, int dim, int ld, int pos0) -> ()");
  m.def("pf_split_q(Tensor q_full, Tensor(a!) q, int T) -> ()");
  m.def("pf_gate_attn(Tensor attn, Tensor q_full, Tensor(a!) out16, int T) -> ()");
  m.def("pf_kv_append(Tensor K, Tensor V, int T, int pos0, Tensor page_table, int page_size, Tensor(a!) k_q, "
        "Tensor(b!) v_q, Tensor(c!) k_scale, Tensor(d!) v_scale) -> ()");
  m.def("qsa_indexer_append_batch(Tensor raw, int n, int p0, int pos_base, Tensor gamma, float eps, Tensor(a!) tail, "
        "Tensor(b!) dead, Tensor(c!) pooled, Tensor(d!) block_pos, int max_cells, int[] shapes) -> ()");
  m.def("qsa_block_scores_active(Tensor pooled, Tensor dead, Tensor q_idx, Tensor steps, int nq, int max_blocks, "
        "int[] shapes, Tensor(a!) scores, int active) -> ()");
  m.def("qsa_block_topk_active(Tensor scores, Tensor steps, int nq, int max_blocks, int cap, int[] shapes, "
        "Tensor(a!) ids, int active) -> ()");
  m.def("qsa_prompt_attn(Tensor q, Tensor k_q, Tensor v_q, Tensor k_scale, Tensor v_scale, Tensor page_table, "
        "Tensor ids, Tensor steps, int cap, int[] shapes, Tensor(a!) attn, int n_q) -> bool");
  m.def("pf_fused_native_supported(int gu_type, int d_type) -> bool");
  m.def("pf_fused_act_bytes(int rows, int cols) -> int");
  m.def("pf_fused_group_bytes(int n, int n_expert) -> int");
  m.def("pf_fused_group(Tensor ids, int n, int k, int n_expert, Tensor(a!) scratch, Tensor(b!) slot, Tensor(c!) src) "
        "-> ()");
  m.def("pf_quantize_act_native(Tensor x, int rows, int cols, Tensor(a!) xa) -> ()");
  m.def("pf_experts_native(Tensor blob_ptrs, int e0, int e1, int gu_type, int d_type, int gu_row, int d_row, "
        "int up_off, int down_off, int n_expert, int n, Tensor scratch, Tensor xa, Tensor src, Tensor(a!) ha, "
        "Tensor(b!) dm) -> ()");
  m.def("ple_format_count() -> int");
  m.def("ple_format_row_bytes(int fmt, int dim=0) -> int");
  m.def("ple_rows_dequant(int fmt, float scale, Tensor rows, Tensor(a!) out, int n, int dim=0) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_strata_C, CompositeExplicitAutograd, m) {
  m.impl("prefill_available", TORCH_BOX(&prefill_available));
  m.impl("pf_select_shape", TORCH_BOX(&pf_select_shape));
  m.impl("gemm_create", TORCH_BOX(&gemm_create));
  m.impl("gemm_destroy", TORCH_BOX(&gemm_destroy));
  m.impl("pf_fused_native_supported", TORCH_BOX(&pf_fused_native_supported));
  m.impl("pf_mmq_fits", TORCH_BOX(&pf_mmq_fits));
  m.impl("tetnic_loop_prof", TORCH_BOX(&tetnic_loop_prof));
  m.impl("cpu_pool_create_on", TORCH_BOX(&cpu_pool_create_on));
  m.impl("tetnic_cpu_experts_start", TORCH_BOX(&tetnic_cpu_experts_start));
  m.impl("tetnic_cpu_experts_wait", TORCH_BOX(&tetnic_cpu_experts_wait));
  m.impl("tetnic_swap_queue", TORCH_BOX(&tetnic_swap_queue));
  m.impl("tetnic_swap_flush", TORCH_BOX(&tetnic_swap_flush));
  m.impl("tetnic_window_inputs", TORCH_BOX(&tetnic_window_inputs));
  m.impl("pf_mmq_matrix_bytes", TORCH_BOX(&pf_mmq_matrix_bytes));
  m.impl("pf_mmq_q8_bytes", TORCH_BOX(&pf_mmq_q8_bytes));
  m.impl("pf_mmq_create", TORCH_BOX(&pf_mmq_create));
  m.impl("pf_fused_act_bytes", TORCH_BOX(&pf_fused_act_bytes));
  m.impl("pf_fused_group_bytes", TORCH_BOX(&pf_fused_group_bytes));
  m.impl("pf_experts_native", TORCH_BOX(&pf_experts_native));  // CPU pointer list + CUDA tensors
  m.impl("moe_hit_grouped_scratch_bytes", TORCH_BOX(&moe_hit_grouped_scratch_bytes));
  m.impl("moe_dispatch", TORCH_BOX(&moe_dispatch));  // CPU + CUDA arguments
  m.impl("tetnic_window_loop", TORCH_BOX(&tetnic_window_loop));  // CPU + CUDA arguments
  m.impl("rope_scaling_set", TORCH_BOX(&rope_scaling_set));
  m.impl("norm_rope_usable", TORCH_BOX(&norm_rope_usable));
  m.impl("mmvq_supported", TORCH_BOX(&mmvq_supported));
  m.impl("mmvq_weight_bytes", TORCH_BOX(&mmvq_weight_bytes));
  m.impl("q8_1_bytes", TORCH_BOX(&q8_1_bytes));
  m.impl("qsa_decode_attn_scratch_floats", TORCH_BOX(&qsa_decode_attn_scratch_floats));
  m.impl("kv_stream_map_ints", TORCH_BOX(&kv_stream_map_ints));
  m.impl("set_native_precision", TORCH_BOX(&set_native_precision));
  m.impl("gr_workspace_bytes", TORCH_BOX(&gr_workspace_bytes));
  m.impl("fused_gr_supported", TORCH_BOX(&fused_gr_supported));
  m.impl("fused_gr_check", TORCH_BOX(&fused_gr_check));
  m.impl("ple_block_scratch_bytes", TORCH_BOX(&ple_block_scratch_bytes));
  m.impl("embed_type_supported", TORCH_BOX(&embed_type_supported));
  m.impl("iq_row_bytes", TORCH_BOX(&iq_row_bytes));
  m.impl("native_expert_supported", TORCH_BOX(&native_expert_supported));
  m.impl("native_expert_layout", TORCH_BOX(&native_expert_layout));
  m.impl("native_expert_scratch_bytes", TORCH_BOX(&native_expert_scratch_bytes));
  m.impl("cpu_experts_available", TORCH_BOX(&cpu_experts_available));
  m.impl("native_cpu_fmt", TORCH_BOX(&native_cpu_fmt));
  m.impl("cpu_pool_create", TORCH_BOX(&cpu_pool_create));
  m.impl("cpu_pool_stats", TORCH_BOX(&cpu_pool_stats));
  m.impl("cpu_pool_destroy", TORCH_BOX(&cpu_pool_destroy));
  m.impl("cpu_pool_workers", TORCH_BOX(&cpu_pool_workers));
  m.impl("ple_format_count", TORCH_BOX(&ple_format_count));
  m.impl("ple_format_row_bytes", TORCH_BOX(&ple_format_row_bytes));
}

STABLE_TORCH_LIBRARY_IMPL(_strata_C, CPU, m) {
  m.impl("qsa_step_fill", TORCH_BOX(&qsa_step_fill));
  m.impl("ngram_rows", TORCH_BOX(&ngram_rows));
  m.impl("native_quant_act", TORCH_BOX(&native_quant_act));
  m.impl("native_expert_cpu", TORCH_BOX(&native_expert_cpu));
  m.impl("cpu_pool_run_native", TORCH_BOX(&cpu_pool_run_native));
  m.impl("ple_rows_dequant", TORCH_BOX(&ple_rows_dequant));
}

STABLE_TORCH_LIBRARY_IMPL(_strata_C, CUDA, m) {
  m.impl("gemm_bf16", TORCH_BOX(&gemm_bf16));
  m.impl("gemm_native", TORCH_BOX(&gemm_native));
  m.impl("pf_to_f16", TORCH_BOX(&pf_to_f16));
  m.impl("pf_to_bf16", TORCH_BOX(&pf_to_bf16));
  m.impl("pf_gr_norm", TORCH_BOX(&pf_gr_norm));
  m.impl("pf_gr_silu", TORCH_BOX(&pf_gr_silu));
  m.impl("pf_gr_mix", TORCH_BOX(&pf_gr_mix));
  m.impl("pf_gr_write", TORCH_BOX(&pf_gr_write));
  m.impl("pf_gr_broadcast", TORCH_BOX(&pf_gr_broadcast));
  m.impl("pf_gdn_gates", TORCH_BOX(&pf_gdn_gates));
  m.impl("pf_gdn_conv", TORCH_BOX(&pf_gdn_conv));
  m.impl("pf_gdn_recurrence", TORCH_BOX(&pf_gdn_recurrence));
  m.impl("pf_route", TORCH_BOX(&pf_route));
  m.impl("pf_swiglu_pair", TORCH_BOX(&pf_swiglu_pair));
  m.impl("pf_moe_combine", TORCH_BOX(&pf_moe_combine));
  m.impl("pf_rms_rows", TORCH_BOX(&pf_rms_rows));
  m.impl("pf_rope", TORCH_BOX(&pf_rope));
  m.impl("pf_split_q", TORCH_BOX(&pf_split_q));
  m.impl("pf_gate_attn", TORCH_BOX(&pf_gate_attn));
  m.impl("pf_kv_append", TORCH_BOX(&pf_kv_append));
  m.impl("qsa_indexer_append_batch", TORCH_BOX(&qsa_indexer_append_batch));
  m.impl("qsa_block_scores_active", TORCH_BOX(&qsa_block_scores_active));
  m.impl("qsa_block_topk_active", TORCH_BOX(&qsa_block_topk_active));
  m.impl("qsa_prompt_attn", TORCH_BOX(&qsa_prompt_attn));
  m.impl("pf_fused_group", TORCH_BOX(&pf_fused_group));
  m.impl("pf_quantize_act_native", TORCH_BOX(&pf_quantize_act_native));
  m.impl("quantize_q8_0_scaled", TORCH_BOX(&quantize_q8_0_scaled));
  m.impl("moe_grouped_s2", TORCH_BOX(&moe_grouped_s2));
  m.impl("f32_to_f16", TORCH_BOX(&f32_to_f16));
  m.impl("f32_to_bf16", TORCH_BOX(&f32_to_bf16));
  m.impl("silu_", TORCH_BOX(&silu_));
  m.impl("scale_", TORCH_BOX(&scale_));
  m.impl("add_", TORCH_BOX(&add_));
  m.impl("rms_norm_weighted_", TORCH_BOX(&rms_norm_weighted_));
  m.impl("gdn_conv_silu", TORCH_BOX(&gdn_conv_silu));
  m.impl("gdn_l2_norm_", TORCH_BOX(&gdn_l2_norm_));
  m.impl("gdn_beta_gate_", TORCH_BOX(&gdn_beta_gate_));
  m.impl("gdn_gate", TORCH_BOX(&gdn_gate));
  m.impl("gdn_out_norm", TORCH_BOX(&gdn_out_norm));
  m.impl("gdn_step", TORCH_BOX(&gdn_step));
  m.impl("fused_gdn_conv_l2", TORCH_BOX(&fused_gdn_conv_l2));
  m.impl("fused_gdn_ab", TORCH_BOX(&fused_gdn_ab));
  m.impl("fused_gdn_step_norm", TORCH_BOX(&fused_gdn_step_norm));
  m.impl("gdn_conv_l2_multi", TORCH_BOX(&gdn_conv_l2_multi));
  m.impl("gdn_conv_commit", TORCH_BOX(&gdn_conv_commit));
  m.impl("gdn_ab_multi", TORCH_BOX(&gdn_ab_multi));
  m.impl("gdn_step_norm_multi", TORCH_BOX(&gdn_step_norm_multi));
  m.impl("qsa_rms_norm_weighted", TORCH_BOX(&qsa_rms_norm_weighted));
  m.impl("qsa_rms_norm_grouped", TORCH_BOX(&qsa_rms_norm_grouped));
  m.impl("qsa_gate_apply", TORCH_BOX(&qsa_gate_apply));
  m.impl("rope_apply", TORCH_BOX(&rope_apply));
  m.impl("qsa_rms_norm_rope", TORCH_BOX(&qsa_rms_norm_rope));
  m.impl("moe_combine", TORCH_BOX(&moe_combine));
  m.impl("quantize_q8_1", TORCH_BOX(&quantize_q8_1));
  m.impl("swiglu_quantize_q8_1", TORCH_BOX(&swiglu_quantize_q8_1));
  m.impl("mmvq", TORCH_BOX(&mmvq));
  m.impl("router_top10", TORCH_BOX(&router_top10));
  m.impl("bf16_gemv", TORCH_BOX(&bf16_gemv));
  m.impl("fwht256_", TORCH_BOX(&fwht256_));
  m.impl("kv_append_q8_step", TORCH_BOX(&kv_append_q8_step));
  m.impl("kv_gather_q8_step", TORCH_BOX(&kv_gather_q8_step));
  m.impl("kv_append_q8_step_host", TORCH_BOX(&kv_append_q8_step_host));
  m.impl("kv_stream_resolve_q8", TORCH_BOX(&kv_stream_resolve_q8));
  m.impl("kv_stream_reset", TORCH_BOX(&kv_stream_reset));
  m.impl("kv_stream_counters", TORCH_BOX(&kv_stream_counters));
  m.impl("kv_stage_from_host_q8", TORCH_BOX(&kv_stage_from_host_q8));
  m.impl("qsa_decode_attn_step", TORCH_BOX(&qsa_decode_attn_step));
  m.impl("qsa_indexer_append", TORCH_BOX(&qsa_indexer_append));
  m.impl("qsa_block_scores", TORCH_BOX(&qsa_block_scores));
  m.impl("qsa_block_topk", TORCH_BOX(&qsa_block_topk));
  m.impl("gr_read", TORCH_BOX(&gr_read));
  m.impl("gr_write", TORCH_BOX(&gr_write));
  m.impl("fused_gr_read", TORCH_BOX(&fused_gr_read));
  m.impl("gpu_stamp", TORCH_BOX(&gpu_stamp_op));
  m.impl("gr_stamp_into", TORCH_BOX(&gr_stamp_into));
  m.impl("ple_block", TORCH_BOX(&ple_block));
  m.impl("ple_history_advance", TORCH_BOX(&ple_history_advance));
  m.impl("ple_postops_batch", TORCH_BOX(&ple_postops_batch));
  m.impl("shared_expert", TORCH_BOX(&shared_expert));
  m.impl("iq_embed_rows", TORCH_BOX(&iq_embed_rows));
  m.impl("iq_dequant_f32", TORCH_BOX(&iq_dequant_f32));
  m.impl("native_expert_grouped", TORCH_BOX(&native_expert_grouped));
  m.impl("moe_group_resident", TORCH_BOX(&moe_group_resident));
  m.impl("tetnic_moe_devplan", TORCH_BOX(&tetnic_moe_devplan));
  m.impl("pf_mmq_quantize", TORCH_BOX(&pf_mmq_quantize));
  m.impl("pf_mmq_run", TORCH_BOX(&pf_mmq_run));
  m.impl("pf_mmq_gather_native", TORCH_BOX(&pf_mmq_gather_native));
  m.impl("pf_mmq_swiglu", TORCH_BOX(&pf_mmq_swiglu));
  m.impl("pf_mmq_iota", TORCH_BOX(&pf_mmq_iota));
  m.impl("tetnic_expert_gather", TORCH_BOX(&tetnic_expert_gather));
}

REGISTER_EXTENSION(_strata_C)
