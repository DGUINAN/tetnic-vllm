// STORE admission. Host-only.
//
// Intent: a GPU page may be copied to CPU only if it is a real hashed
// prefix-cache page, not the sealed null, not already in flight, and
// not already on CPU. Lazy Python never tracked in-flight, so a second
// pass could DMA the same page again. Silent store of id 0 or an
// unhashed U page is dest[0] class.
//
// Gift to vLLM. Sidecar vllm_store_admit (not _C_cache_ops).

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {

constexpr int64_t kReady = 0;
constexpr int64_t kNull = 1;
constexpr int64_t kNotHashed = 2;
constexpr int64_t kInFlight = 3;
constexpr int64_t kAlreadyCached = 4;

void check_cpu_i64(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_cpu_u8(const at::Tensor& t, int64_t n, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kByte, name, " must be uint8");
  TORCH_CHECK(t.dim() == 1 && t.is_contiguous(), name, " must be 1D contiguous");
  TORCH_CHECK(t.size(0) == n, name, " length ", t.size(0), " != ", n);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> admit_store(
    const at::Tensor& ids, const at::Tensor& is_null, const at::Tensor& hashed,
    const at::Tensor& already_cpu, const at::Tensor& in_flight, int64_t null_id,
    int64_t max_take, int64_t target_cover) {
  check_cpu_i64(ids, "ids");
  const int64_t n = ids.size(0);
  check_cpu_u8(is_null, n, "is_null");
  check_cpu_u8(hashed, n, "hashed");
  check_cpu_u8(already_cpu, n, "already_cpu");
  check_cpu_i64(in_flight, "in_flight");
  TORCH_CHECK(max_take >= 0, "max_take must be >= 0");
  TORCH_CHECK(target_cover >= 0, "target_cover must be >= 0");

  std::unordered_set<int64_t> inflight;
  inflight.reserve(static_cast<size_t>(in_flight.size(0)));
  const int64_t* fp = in_flight.const_data_ptr<int64_t>();
  for (int64_t i = 0; i < in_flight.size(0); ++i) {
    inflight.insert(fp[i]);
  }

  const int64_t* idp = ids.const_data_ptr<int64_t>();
  const uint8_t* np = is_null.const_data_ptr<uint8_t>();
  const uint8_t* hp = hashed.const_data_ptr<uint8_t>();
  const uint8_t* ap = already_cpu.const_data_ptr<uint8_t>();

  at::Tensor reasons = at::full(
      {n}, static_cast<int64_t>(-1),
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  int64_t* rp = reasons.data_ptr<int64_t>();
  std::vector<int64_t> take;
  take.reserve(static_cast<size_t>(max_take < n ? max_take : n));

  for (int64_t i = 0; i < n; ++i) {
    if (target_cover > 0 && i >= target_cover) {
      break;
    }
    const int64_t id = idp[i];
    int64_t why;
    if (id == null_id || np[i] != 0) {
      why = kNull;
    } else if (hp[i] == 0) {
      why = kNotHashed;
    } else if (inflight.count(id) != 0) {
      why = kInFlight;
    } else if (ap[i] != 0) {
      why = kAlreadyCached;
    } else {
      why = kReady;
    }
    rp[i] = why;
    if (why == kReady && static_cast<int64_t>(take.size()) < max_take) {
      TORCH_CHECK(id != null_id, "STORE of null block id ", id);
      take.push_back(id);
    }
  }

  at::Tensor out = at::empty(
      {static_cast<int64_t>(take.size())},
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  if (!take.empty()) {
    std::memcpy(out.data_ptr<int64_t>(), take.data(),
                take.size() * sizeof(int64_t));
  }
  return {out, reasons};
}

TORCH_LIBRARY(vllm_store_admit, m) {
  m.def(
      "admit_store(Tensor ids, Tensor is_null, Tensor hashed, "
      "Tensor already_cpu, Tensor in_flight, int null_id, int max_take, "
      "int target_cover) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(vllm_store_admit, CPU, m) {
  m.impl("admit_store", TORCH_FN(admit_store));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
