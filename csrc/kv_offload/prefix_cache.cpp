// Prefix-cache hash map + hit walk. Host-only.
//
// Intent (not a translation of BlockHashToBlockMap):
//   A prefix-cache key is (hash bytes, group). It maps to one or more
//   physical block ids (append-only; content is not de-duplicated).
//   Lookup returns the first id. The sealed null id is never a hit.
//   FA: chained hashes from the left; a miss means every later hash
//   misses. Mamba: rightmost cached checkpoint at hash-unit or page
//   stride; earlier pages are null pads. Leftover tokens are not a
//   mamba checkpoint (search window = full_pages of the stride).
//   SWA: rightmost contiguous run of `need` pages (need = cdiv(window-1,
//   page), plus one if eagle). Earlier slots stay cached-or-null; an
//   unaligned hit cannot start a run (slot stays null). No full window
//   → keep the opening hit prefix from page 0. Then align; eagle pops
//   one page and re-aligns.
//
// Gift to vLLM. Sidecar vllm._prefix_cache_C (not _C_cache_ops).

#include "page_math.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kMiss = -1;

void check_cpu_u8_2d(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kByte, name, " must be uint8");
  TORCH_CHECK(t.dim() == 2, name, " must be [n, H]");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_cpu_i32_1d(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

std::string pack_key(const uint8_t* hash, int64_t hlen, int32_t group) {
  TORCH_CHECK(hlen > 0, "hash length must be > 0");
  TORCH_CHECK(group >= 0, "group id must be >= 0, got ", group);
  std::string key;
  key.resize(static_cast<size_t>(hlen) + 4);
  std::memcpy(key.data(), hash, static_cast<size_t>(hlen));
  const uint32_t g = static_cast<uint32_t>(group);
  key[static_cast<size_t>(hlen) + 0] = static_cast<char>((g >> 24) & 0xff);
  key[static_cast<size_t>(hlen) + 1] = static_cast<char>((g >> 16) & 0xff);
  key[static_cast<size_t>(hlen) + 2] = static_cast<char>((g >> 8) & 0xff);
  key[static_cast<size_t>(hlen) + 3] = static_cast<char>(g & 0xff);
  return key;
}

std::string pack_key_bytes(const std::string& hash, int32_t group) {
  return pack_key(reinterpret_cast<const uint8_t*>(hash.data()),
                  static_cast<int64_t>(hash.size()), group);
}

}  // namespace

struct PrefixHashMap {
  explicit PrefixHashMap(int64_t null_id) : null_id_(null_id) {}

  void insert(const std::string& hash, int32_t group, int64_t id) {
    check_id(id, "insert");
    const std::string key = pack_key_bytes(hash, group);
    auto& vec = forward_[key];
    for (int64_t x : vec) {
      if (x == id) {
        return;  // idempotent
      }
    }
    vec.push_back(id);
  }

  int64_t get(const std::string& hash, int32_t group) const {
    const std::string key = pack_key_bytes(hash, group);
    const auto it = forward_.find(key);
    if (it == forward_.end() || it->second.empty()) {
      return kMiss;
    }
    const int64_t id = it->second.front();
    check_not_null_hit(id);
    return id;
  }

  bool contain(const std::string& hash, int32_t group, int64_t id) const {
    const std::string key = pack_key_bytes(hash, group);
    const auto it = forward_.find(key);
    if (it == forward_.end()) {
      return false;
    }
    for (int64_t x : it->second) {
      if (x == id) {
        return true;
      }
    }
    return false;
  }

  bool pop(const std::string& hash, int32_t group, int64_t id) {
    const std::string key = pack_key_bytes(hash, group);
    const auto it = forward_.find(key);
    if (it == forward_.end()) {
      return false;
    }
    auto& vec = it->second;
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i] == id) {
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(i));
        if (vec.empty()) {
          forward_.erase(it);
        }
        return true;
      }
    }
    return false;
  }

  int64_t size() const { return static_cast<int64_t>(forward_.size()); }

  void clear() { forward_.clear(); }

  // FA chained prefix. hashes are hash-unit (or page if alignment==page).
  // scale = page / alignment. Phase 1 walks full pages; a miss stops.
  // Phase 2 (scale>1) probes the partial last page high-to-low.
  std::tuple<at::Tensor, int64_t> longest_fa(const at::Tensor& hashes,
                                             const at::Tensor& groups,
                                             int64_t page, int64_t alignment,
                                             int64_t max_tokens,
                                             bool eagle_drop) const {
    check_cpu_u8_2d(hashes, "hashes");
    check_cpu_i32_1d(groups, "groups");
    TORCH_CHECK(page > 0, "page must be > 0");
    TORCH_CHECK(alignment > 0, "alignment must be > 0");
    TORCH_CHECK(page % alignment == 0, "page ", page, " not a multiple of alignment ",
                alignment);
    TORCH_CHECK(max_tokens >= 0, "max_tokens must be >= 0");
    const int64_t n = hashes.size(0);
    const int64_t hlen = hashes.size(1);
    const int64_t n_groups = groups.size(0);
    TORCH_CHECK(n_groups > 0, "need at least one group");
    const uint8_t* hp = hashes.const_data_ptr<uint8_t>();
    const int32_t* gp = groups.const_data_ptr<int32_t>();
    const int64_t scale = page / alignment;

    std::vector<int64_t> kept;
    kept.reserve(static_cast<size_t>(pagemath::full_pages(max_tokens, page) *
                                     n_groups));
    int64_t n_full = 0;
    const int64_t max_full = pagemath::full_pages(max_tokens, page);
    for (int64_t p = 0; p < max_full; ++p) {
      const int64_t hash_idx = (p + 1) * scale - 1;
      if (hash_idx >= n) {
        break;
      }
      if (!lookup_row(hp, hlen, n, hash_idx, gp, n_groups, kept)) {
        break;
      }
      ++n_full;
    }
    int64_t hit_length = n_full * page;

    if (scale > 1) {
      const int64_t first_partial = n_full * scale;
      const int64_t max_align = pagemath::full_pages(max_tokens, alignment);
      int64_t max_partial = first_partial + scale - 1;
      if (max_partial > max_align - 1) {
        max_partial = max_align - 1;
      }
      if (max_partial > n - 1) {
        max_partial = n - 1;
      }
      for (int64_t idx = max_partial; idx >= first_partial; --idx) {
        if (lookup_row(hp, hlen, n, idx, gp, n_groups, kept)) {
          hit_length = (idx + 1) * alignment;
          break;
        }
      }
    }

    if (eagle_drop && hit_length > 0) {
      const int64_t drop =
          alignment < page ? alignment : page;
      hit_length -= drop < hit_length ? drop : hit_length;
    }
    hit_length -= hit_length % alignment;
    const int64_t n_keep = pagemath::need_pages(hit_length, page);
    if (n_keep * n_groups > static_cast<int64_t>(kept.size())) {
      TORCH_CHECK(false, "FA cover short: have=", kept.size() / n_groups,
                  " need_cover_pages=", n_keep, " hit_length=", hit_length,
                  " page=", page);
    }
    at::Tensor ids = at::empty(
        {n_keep, n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    int64_t* op = ids.data_ptr<int64_t>();
    for (int64_t i = 0; i < n_keep * n_groups; ++i) {
      op[i] = kept[static_cast<size_t>(i)];
    }
    return {ids, hit_length};
  }

  // Mamba: rightmost cached checkpoint. hashes are `hash_stride` tokens
  // each (page, or hash-unit when fine-grained). Leftover tokens are not
  // a hit. Earlier *pages* are null pads.
  std::tuple<at::Tensor, int64_t> longest_mamba(const at::Tensor& hashes,
                                                const at::Tensor& groups,
                                                int64_t page, int64_t alignment,
                                                int64_t max_tokens,
                                                int64_t hash_stride) const {
    check_cpu_u8_2d(hashes, "hashes");
    check_cpu_i32_1d(groups, "groups");
    TORCH_CHECK(page > 0 && alignment > 0, "page/alignment must be > 0");
    TORCH_CHECK(max_tokens >= 0, "max_tokens must be >= 0");
    if (hash_stride <= 0) {
      hash_stride = page;
    }
    TORCH_CHECK(page % hash_stride == 0, "page ", page, " not a multiple of hash_stride ",
                hash_stride);
    const int64_t n = hashes.size(0);
    const int64_t hlen = hashes.size(1);
    const int64_t n_groups = groups.size(0);
    TORCH_CHECK(n_groups > 0, "need at least one group");
    const uint8_t* hp = hashes.const_data_ptr<uint8_t>();
    const int32_t* gp = groups.const_data_ptr<int32_t>();
    const int64_t max_units = pagemath::full_pages(max_tokens, hash_stride);
    const int64_t n_units = n < max_units ? n : max_units;
    const int64_t pad = null_id_ >= 0 ? null_id_ : 0;

    for (int64_t i = n_units - 1; i >= 0; --i) {
      const int64_t tokens = (i + 1) * hash_stride;
      if (tokens % alignment != 0) {
        continue;
      }
      std::vector<int64_t> row;
      if (!try_lookup(hp, hlen, n, i, gp, n_groups, row)) {
        continue;
      }
      const int64_t block_idx = i * hash_stride / page;
      const int64_t n_keep = block_idx + 1;
      at::Tensor ids = at::empty(
          {n_keep, n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
      int64_t* op = ids.data_ptr<int64_t>();
      for (int64_t r = 0; r < block_idx; ++r) {
        for (int64_t g = 0; g < n_groups; ++g) {
          op[r * n_groups + g] = pad;
        }
      }
      for (int64_t g = 0; g < n_groups; ++g) {
        op[block_idx * n_groups + g] = row[static_cast<size_t>(g)];
      }
      return {ids, tokens};
    }
    at::Tensor empty = at::empty(
        {0, n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    return {empty, 0};
  }

  // SWA: rightmost contiguous run of `need` cached pages.
  // need = cdiv(window-1, page), plus one if eagle (that extra is popped).
  // Unaligned hit cannot start a run (slot stays null). No full window →
  // keep the opening hit prefix from page 0. Then align; eagle pops one.
  std::tuple<at::Tensor, int64_t> longest_swa(const at::Tensor& hashes,
                                              const at::Tensor& groups,
                                              int64_t page, int64_t alignment,
                                              int64_t max_tokens,
                                              int64_t window_size,
                                              bool eagle_drop) const {
    check_cpu_u8_2d(hashes, "hashes");
    check_cpu_i32_1d(groups, "groups");
    TORCH_CHECK(page > 0 && alignment > 0, "page/alignment must be > 0");
    TORCH_CHECK(max_tokens >= 0, "max_tokens must be >= 0");
    TORCH_CHECK(window_size >= 1, "sliding_window must be >= 1, got ", window_size);
    const int64_t n = hashes.size(0);
    const int64_t hlen = hashes.size(1);
    const int64_t n_groups = groups.size(0);
    TORCH_CHECK(n_groups > 0, "need at least one group");
    const uint8_t* hp = hashes.const_data_ptr<uint8_t>();
    const int32_t* gp = groups.const_data_ptr<int32_t>();
    const int64_t max_pages = pagemath::full_pages(max_tokens, page);
    const int64_t n_pages = n < max_pages ? n : max_pages;
    int64_t need = pagemath::need_pages(window_size - 1, page);
    if (eagle_drop) {
      need += 1;
    }
    if (need < 1) {
      need = 1;
    }
    const int64_t pad = null_id_ >= 0 ? null_id_ : 0;
    std::vector<int64_t> table(static_cast<size_t>(n_pages * n_groups), pad);

    int64_t contig = 0;
    int64_t keep = -1;
    int64_t run_start = -1;
    for (int64_t i = n_pages - 1; i >= 0; --i) {
      std::vector<int64_t> row;
      if (!try_lookup(hp, hlen, n, i, gp, n_groups, row)) {
        contig = 0;
        continue;
      }
      if (contig == 0 && page != alignment) {
        const int64_t post = eagle_drop ? i : i + 1;
        if ((post * page) % alignment != 0) {
          continue;  // cannot start a run; slot stays null
        }
      }
      for (int64_t g = 0; g < n_groups; ++g) {
        table[static_cast<size_t>(i * n_groups + g)] = row[static_cast<size_t>(g)];
      }
      ++contig;
      if (contig >= need) {
        run_start = i;
        keep = i + contig;
        break;
      }
    }
    if (keep < 0) {
      keep = contig;  // opening hit prefix from page 0
    }
    // Pages left of the window run stay null: never attended, so not pinned.
    // (2026-09-18 filled them from the map; that pinned out-of-window blocks
    // on every hit and could drain a seat-sized draft pool.)
    auto aligned = [&](int64_t k) {
      return k == 0 || (k * page) % alignment == 0;
    };
    // Align before the eagle pop only for the opening-prefix fallback. A found
    // window run already started on an aligned post-pop boundary; aligning it
    // first and popping after lost the hit (5 → 4 → 3 → 0 at page 8 / align 32).
    if (run_start < 0) {
      while (keep > 0 && !aligned(keep)) {
        --keep;
      }
    }
    if (eagle_drop && keep > 0) {
      --keep;
      while (keep > 0 && !aligned(keep)) {
        --keep;
      }
    }
    at::Tensor ids = at::empty(
        {keep, n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    int64_t* op = ids.data_ptr<int64_t>();
    for (int64_t i = 0; i < keep * n_groups; ++i) {
      op[i] = table[static_cast<size_t>(i)];
    }
    return {ids, keep * page};
  }

 private:
  void check_id(int64_t id, const char* op) const {
    TORCH_CHECK(id >= 0, op, " of negative block id ", id);
    if (null_id_ >= 0 && id == null_id_) {
      TORCH_CHECK(false, op, " of null block id ", id,
                  " is not a prefix-cache hit");
    }
  }

  void check_not_null_hit(int64_t id) const {
    if (null_id_ >= 0 && id == null_id_) {
      TORCH_CHECK(false, "null block ", id, " is not a prefix-cache hit");
    }
  }

  bool try_lookup(const uint8_t* hp, int64_t hlen, int64_t n, int64_t idx,
                  const int32_t* gp, int64_t n_groups,
                  std::vector<int64_t>& ids) const {
    TORCH_CHECK(idx >= 0 && idx < n, "hash index ", idx, " out of range ", n);
    const uint8_t* row = hp + idx * hlen;
    ids.clear();
    ids.reserve(static_cast<size_t>(n_groups));
    for (int64_t g = 0; g < n_groups; ++g) {
      const std::string key = pack_key(row, hlen, gp[g]);
      const auto it = forward_.find(key);
      if (it == forward_.end() || it->second.empty()) {
        return false;
      }
      const int64_t id = it->second.front();
      check_not_null_hit(id);
      ids.push_back(id);
    }
    return true;
  }

  bool lookup_row(const uint8_t* hp, int64_t hlen, int64_t n, int64_t idx,
                  const int32_t* gp, int64_t n_groups,
                  std::vector<int64_t>& out) const {
    std::vector<int64_t> ids;
    if (!try_lookup(hp, hlen, n, idx, gp, n_groups, ids)) {
      return false;
    }
    out.insert(out.end(), ids.begin(), ids.end());
    return true;
  }

  std::unordered_map<std::string, std::vector<int64_t>> forward_;
  int64_t null_id_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<PrefixHashMap>(m, "PrefixHashMap")
      .def(py::init<int64_t>(), py::arg("null_id") = -1)
      .def("insert", &PrefixHashMap::insert)
      .def("get", &PrefixHashMap::get)
      .def("contain", &PrefixHashMap::contain)
      .def("pop", &PrefixHashMap::pop)
      .def("size", &PrefixHashMap::size)
      .def("clear", &PrefixHashMap::clear)
      .def("longest_fa", &PrefixHashMap::longest_fa)
      .def("longest_mamba", &PrefixHashMap::longest_mamba,
           py::arg("hashes"), py::arg("groups"), py::arg("page"),
           py::arg("alignment"), py::arg("max_tokens"),
           py::arg("hash_stride") = -1)
      .def("longest_swa", &PrefixHashMap::longest_swa);
}
