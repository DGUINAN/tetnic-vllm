// Assemble page DMA descriptors and copy.
//
// Intent: for each layer L and block i,
//   memcpy(dst_base[L] + dst_id[i] * bpb[L],
//          src_base[L] + src_id[i] * bpb[L],
//          bpb[L])
// on the current CUDA stream.
//
// Page bytes > 0. src/dst counts match. ids in range (never wrap a
// negative/huge id into a pointer). Empty is a no-op.
// Never batch on CUDA default stream handle 0 / cudaStreamLegacy;
// if batch fails, per-page cudaMemcpyAsync. Do not EngineDead.
//
// Gift to vLLM. Sidecar namespace vllm_kv_copy so we do not collide
// with Sep 6 TORCH_LIBRARY(_C_cache_ops). The live simple_kv_offload
// path was ctypes cuMemcpyBatchAsync (no stream-0 skip, no id range,
// no fallback). swap_blocks_batch already copies bytes; this op is
// the missing pointer-list assembly + a sidecar DMA that does not
// depend on rebuilding stable.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <tuple>

namespace {

constexpr int64_t kRocmDefaultMaxBatchDescriptors = 8192;

int64_t resolve_max_batch_descriptors() {
  static const int64_t cached = []() -> int64_t {
    const char* val = std::getenv("VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS");
    const int64_t override_val = val ? std::atoll(val) : 0;
    if (override_val > 0) {
      return override_val;
    }
#ifdef USE_ROCM
    return kRocmDefaultMaxBatchDescriptors;
#else
    return 0;
#endif
  }();
  return cached;
}

void check_vec_i64(const at::Tensor& t, const char* name, int64_t expect_len) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.size(0) == expect_len, name, " length ", t.size(0),
              " != ", expect_len);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> assemble_from_ptrs(
    const int64_t* src_bases, const int64_t* dst_bases, const int64_t* bpb,
    const int64_t* src_nblocks, const int64_t* dst_nblocks, int64_t n_layers,
    const int64_t* src_ids, const int64_t* dst_ids, int64_t n) {
  if (n == 0 || n_layers == 0) {
    auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
    return {at::empty({0}, opts), at::empty({0}, opts), at::empty({0}, opts)};
  }
  TORCH_CHECK(n_layers > 0, "num_layers must be > 0");
  TORCH_CHECK(n > 0, "num_blocks must be > 0");
  TORCH_CHECK(n <= std::numeric_limits<int64_t>::max() / n_layers,
              "layer*block descriptor count overflow");
  const int64_t total = n_layers * n;
  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor src_ptrs = at::empty({total}, opts);
  at::Tensor dst_ptrs = at::empty({total}, opts);
  at::Tensor sizes = at::empty({total}, opts);
  int64_t* sp = src_ptrs.data_ptr<int64_t>();
  int64_t* dp = dst_ptrs.data_ptr<int64_t>();
  int64_t* sz = sizes.data_ptr<int64_t>();

  for (int64_t l = 0; l < n_layers; ++l) {
    const int64_t page = bpb[l];
    TORCH_CHECK(page > 0, "layer ", l, " page length in bytes must be > 0");
    const int64_t nsrc = src_nblocks[l];
    const int64_t ndst = dst_nblocks[l];
    TORCH_CHECK(nsrc > 0, "layer ", l, " src num_blocks must be > 0");
    TORCH_CHECK(ndst > 0, "layer ", l, " dst num_blocks must be > 0");
    for (int64_t i = 0; i < n; ++i) {
      const int64_t sid = src_ids[i];
      const int64_t did = dst_ids[i];
      TORCH_CHECK(sid >= 0 && sid < nsrc, "src page id out of range: layer=", l,
                  " id=", sid, " nblocks=", nsrc);
      TORCH_CHECK(did >= 0 && did < ndst, "dst page id out of range: layer=", l,
                  " id=", did, " nblocks=", ndst);
      TORCH_CHECK(sid <= std::numeric_limits<int64_t>::max() / page,
                  "src id * page overflow");
      TORCH_CHECK(did <= std::numeric_limits<int64_t>::max() / page,
                  "dst id * page overflow");
      const int64_t idx = l * n + i;
      sp[idx] = src_bases[l] + sid * page;
      dp[idx] = dst_bases[l] + did * page;
      sz[idx] = page;
    }
  }
  return {src_ptrs, dst_ptrs, sizes};
}

void dma_ptrs(int64_t* src_data, int64_t* dst_data, int64_t* size_data,
              int64_t n, bool is_src_access_order_any) {
  if (n == 0) {
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(size_data[i] > 0, "descriptor ", i, " page bytes must be > 0");
  }

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#if !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12080
  using BatchFn =
      CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                   CUmemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
  static BatchFn batch_fn = []() -> BatchFn {
    CUdriverProcAddressQueryResult sym_status;
    void* fn_ptr = nullptr;
    CUresult res = cuGetProcAddress("cuMemcpyBatchAsync", &fn_ptr, 12080,
                                    CU_GET_PROC_ADDRESS_DEFAULT, &sym_status);
    if (res != CUDA_SUCCESS || fn_ptr == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<BatchFn>(fn_ptr);
  }();

  const bool usable_stream = stream != nullptr && stream != cudaStreamLegacy;
  if (batch_fn != nullptr && usable_stream) {
    CUmemcpyAttributes attr = {};
    attr.srcAccessOrder = is_src_access_order_any
                              ? CU_MEMCPY_SRC_ACCESS_ORDER_ANY
                              : CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    const int64_t max_desc = resolve_max_batch_descriptors();
    const int64_t step = max_desc <= 0 ? n : max_desc;
    bool batch_ok = true;
    for (int64_t off = 0; off < n; off += step) {
      const int64_t cnt = std::min(step, n - off);
      size_t attrs_idx = 0;
      size_t fail_idx = 0;
      CUresult result = batch_fn(reinterpret_cast<CUdeviceptr*>(dst_data + off),
                                 reinterpret_cast<CUdeviceptr*>(src_data + off),
                                 reinterpret_cast<size_t*>(size_data + off),
                                 static_cast<size_t>(cnt), &attr, &attrs_idx, 1,
                                 &fail_idx, static_cast<CUstream>(stream));
      if (result != CUDA_SUCCESS) {
        batch_ok = false;
        break;
      }
    }
    if (batch_ok) {
      return;
    }
  }
#endif
  for (int64_t i = 0; i < n; ++i) {
    cudaError_t err =
        cudaMemcpyAsync(reinterpret_cast<void*>(dst_data[i]),
                        reinterpret_cast<void*>(src_data[i]),
                        static_cast<size_t>(size_data[i]), cudaMemcpyDefault,
                        stream);
    TORCH_CHECK(err == cudaSuccess, "cudaMemcpyAsync failed: ",
                cudaGetErrorString(err));
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> assemble_copy_ops(
    const at::Tensor& src_bases, const at::Tensor& dst_bases,
    const at::Tensor& bpb, const at::Tensor& src_nblocks,
    const at::Tensor& dst_nblocks, const at::Tensor& src_ids,
    const at::Tensor& dst_ids) {
  TORCH_CHECK(src_bases.defined() && src_bases.dim() == 1);
  const int64_t n_layers = src_bases.size(0);
  check_vec_i64(src_bases, "src_bases", n_layers);
  check_vec_i64(dst_bases, "dst_bases", n_layers);
  check_vec_i64(bpb, "bpb", n_layers);
  check_vec_i64(src_nblocks, "src_nblocks", n_layers);
  check_vec_i64(dst_nblocks, "dst_nblocks", n_layers);
  TORCH_CHECK(src_ids.defined() && src_ids.device().is_cpu() &&
              src_ids.scalar_type() == at::kLong && src_ids.dim() == 1 &&
              src_ids.is_contiguous());
  TORCH_CHECK(dst_ids.defined() && dst_ids.device().is_cpu() &&
              dst_ids.scalar_type() == at::kLong && dst_ids.dim() == 1 &&
              dst_ids.is_contiguous());
  TORCH_CHECK(src_ids.size(0) == dst_ids.size(0),
              "src_ids and dst_ids length mismatch: ", src_ids.size(0), " vs ",
              dst_ids.size(0));
  return assemble_from_ptrs(
      src_bases.const_data_ptr<int64_t>(), dst_bases.const_data_ptr<int64_t>(),
      bpb.const_data_ptr<int64_t>(), src_nblocks.const_data_ptr<int64_t>(),
      dst_nblocks.const_data_ptr<int64_t>(), n_layers,
      src_ids.const_data_ptr<int64_t>(), dst_ids.const_data_ptr<int64_t>(),
      src_ids.size(0));
}

void copy_blocks(const at::Tensor& src_bases, const at::Tensor& dst_bases,
                 const at::Tensor& bpb, const at::Tensor& src_nblocks,
                 const at::Tensor& dst_nblocks, const at::Tensor& src_ids,
                 const at::Tensor& dst_ids, bool is_src_access_order_any) {
  auto packed = assemble_copy_ops(src_bases, dst_bases, bpb, src_nblocks,
                                  dst_nblocks, src_ids, dst_ids);
  at::Tensor src_ptrs = std::get<0>(packed);
  at::Tensor dst_ptrs = std::get<1>(packed);
  at::Tensor sizes = std::get<2>(packed);
  dma_ptrs(src_ptrs.data_ptr<int64_t>(), dst_ptrs.data_ptr<int64_t>(),
           sizes.data_ptr<int64_t>(), src_ptrs.size(0),
           is_src_access_order_any);
}

TORCH_LIBRARY(vllm_kv_copy, m) {
  m.def(
      "assemble_copy_ops(Tensor src_bases, Tensor dst_bases, Tensor bpb, "
      "Tensor src_nblocks, Tensor dst_nblocks, Tensor src_ids, "
      "Tensor dst_ids) -> (Tensor, Tensor, Tensor)");
  m.def(
      "copy_blocks(Tensor src_bases, Tensor dst_bases, Tensor bpb, "
      "Tensor src_nblocks, Tensor dst_nblocks, Tensor src_ids, "
      "Tensor dst_ids, bool is_src_access_order_any) -> ()");
}

TORCH_LIBRARY_IMPL(vllm_kv_copy, CPU, m) {
  m.impl("assemble_copy_ops", TORCH_FN(assemble_copy_ops));
  m.impl("copy_blocks", TORCH_FN(copy_blocks));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
