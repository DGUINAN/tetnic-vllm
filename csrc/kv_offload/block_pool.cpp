// Integer BlockPool free-list. Host-only.
//
// Intent: the free list is ids in eviction order. After take_null(),
// block 0 is sealed and must never be popped, appended, prepended, or
// removed. Dummy-run mamba writes go through table column 0 / null
// block — handing id 0 out as a real page corrupts the next owner.
//
// Double-insert (id already in the list) and remove-of-not-in-list
// are bugs, not silent no-ops. Fake head/tail are never returned.
//
// ref_cnt is the other integer: a page is free (ref==0, on the list)
// or owned (ref>=1, off the list). Null is neither — never pin/release.
// Skipping pin during async LOAD/STORE is dest[0] class (page reused
// while DMA is in flight). Underflow is a bug, not a wrap.
//
// Gift to vLLM. Sidecar namespace vllm_block_pool (not _C_cache_ops).

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kNone = -1;
constexpr int32_t kInsertMark = -2;

struct List {
  int32_t* prev;
  int32_t* next;
  int64_t* num_free;
  int64_t* null_id;
  int64_t n;
  int32_t head;
  int32_t tail;
};

void check_i32_1d(const at::Tensor& t, int64_t len, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.size(0) == len, name, " length ", t.size(0), " != ", len);
}

void check_i64_scalar(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
  TORCH_CHECK(t.numel() == 1, name, " must be a single int64");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

List bind(at::Tensor& prev, at::Tensor& next, at::Tensor& num_free,
          at::Tensor& null_id) {
  TORCH_CHECK(prev.size(0) >= 2, "prev/next must be num_blocks+2");
  const int64_t n = prev.size(0) - 2;
  check_i32_1d(prev, n + 2, "prev");
  check_i32_1d(next, n + 2, "next");
  check_i64_scalar(num_free, "num_free");
  check_i64_scalar(null_id, "null_id");
  TORCH_CHECK(n > 0, "num_blocks must be > 0");
  List s;
  s.prev = prev.data_ptr<int32_t>();
  s.next = next.data_ptr<int32_t>();
  s.num_free = num_free.data_ptr<int64_t>();
  s.null_id = null_id.data_ptr<int64_t>();
  s.n = n;
  s.head = static_cast<int32_t>(n);
  s.tail = static_cast<int32_t>(n + 1);
  TORCH_CHECK(*s.num_free >= 0 && *s.num_free <= n,
              "num_free out of range: ", *s.num_free);
  return s;
}

bool in_list(const List& s, int32_t id) {
  return id >= 0 && static_cast<int64_t>(id) < s.n && s.prev[id] != kNone &&
         s.next[id] != kNone;
}

void check_not_null(const List& s, int32_t id, const char* op) {
  if (*s.null_id >= 0 && static_cast<int64_t>(id) == *s.null_id) {
    TORCH_CHECK(false, op, " of null block id ", id,
                " (dummy-run / mamba state slot; never a real page)");
  }
}

void check_real_id(const List& s, int64_t id, const char* op) {
  TORCH_CHECK(id >= 0 && id < s.n, op, " id ", id, " out of range [0, ", s.n,
              ")");
  TORCH_CHECK(id != s.head && id != s.tail, op, " cannot use fake head/tail");
}

void unlink_head_n(List& s, int64_t n_pop, int64_t* out) {
  TORCH_CHECK(n_pop >= 0, "n must be >= 0");
  TORCH_CHECK(n_pop <= *s.num_free, "Cannot get ", n_pop,
              " free blocks; have ", *s.num_free);
  int32_t cur = s.next[s.head];
  for (int64_t i = 0; i < n_pop; ++i) {
    TORCH_CHECK(cur != s.tail && cur != s.head && cur != kNone,
                "free list ended early (num_free out of sync)");
    check_real_id(s, cur, "popleft");
    check_not_null(s, cur, "popleft");
    out[i] = cur;
    const int32_t nxt = s.next[cur];
    s.prev[cur] = kNone;
    s.next[cur] = kNone;
    cur = nxt;
  }
  s.next[s.head] = cur;
  s.prev[cur] = s.head;
  *s.num_free -= n_pop;
}

void insert_chain(List& s, const int64_t* ids, int64_t n_ids, bool front) {
  if (n_ids == 0) {
    return;
  }
  for (int64_t i = 0; i < n_ids; ++i) {
    check_real_id(s, ids[i], "insert");
    const int32_t id = static_cast<int32_t>(ids[i]);
    check_not_null(s, id, "insert");
    TORCH_CHECK(!in_list(s, id), "insert of id ", id,
                " that is already on the free list");
  }
  // The same id twice in one call passes the check above (nothing is linked
  // yet) and would link it to itself. Mark each id via prev (off-list ids
  // have prev == kNone), then undo the marks before failing.
  for (int64_t i = 0; i < n_ids; ++i) {
    const int32_t id = static_cast<int32_t>(ids[i]);
    if (s.prev[id] == kInsertMark) {
      for (int64_t j = 0; j < i; ++j) {
        s.prev[static_cast<int32_t>(ids[j])] = kNone;
      }
      TORCH_CHECK(false, "insert of id ", id, " twice in one call");
    }
    s.prev[id] = kInsertMark;
  }
  // Link ids[0]..ids[n_ids-1] as a chain, then splice.
  for (int64_t i = 0; i < n_ids; ++i) {
    const int32_t id = static_cast<int32_t>(ids[i]);
    s.prev[id] = (i == 0) ? kNone : static_cast<int32_t>(ids[i - 1]);
    s.next[id] = (i + 1 == n_ids) ? kNone : static_cast<int32_t>(ids[i + 1]);
  }
  const int32_t first = static_cast<int32_t>(ids[0]);
  const int32_t last = static_cast<int32_t>(ids[n_ids - 1]);
  if (front) {
    const int32_t old = s.next[s.head];
    s.next[s.head] = first;
    s.prev[first] = s.head;
    s.next[last] = old;
    s.prev[old] = last;
  } else {
    const int32_t old = s.prev[s.tail];
    s.next[old] = first;
    s.prev[first] = old;
    s.next[last] = s.tail;
    s.prev[s.tail] = last;
  }
  *s.num_free += n_ids;
  TORCH_CHECK(*s.num_free <= s.n, "num_free overflow");
}

struct RefList {
  List s;
  int32_t* ref;
};

RefList bind_ref(at::Tensor& prev, at::Tensor& next, at::Tensor& num_free,
                 at::Tensor& null_id, at::Tensor& ref) {
  RefList r;
  r.s = bind(prev, next, num_free, null_id);
  check_i32_1d(ref, r.s.n, "ref");
  r.ref = ref.data_ptr<int32_t>();
  return r;
}

void check_ids_tensor(const at::Tensor& ids) {
  TORCH_CHECK(ids.defined() && ids.device().is_cpu() &&
                  ids.scalar_type() == at::kLong && ids.dim() == 1 &&
                  ids.is_contiguous(),
              "ids must be contiguous CPU int64 1D");
}

}  // namespace

int64_t block_pool_take_null(at::Tensor prev, at::Tensor next,
                             at::Tensor num_free, at::Tensor null_id) {
  List s = bind(prev, next, num_free, null_id);
  TORCH_CHECK(*s.null_id < 0, "null block already taken");
  int64_t id = -1;
  unlink_head_n(s, 1, &id);
  TORCH_CHECK(id == 0, "null block must be id 0 (initial order 0..n-1), got ",
              id);
  *s.null_id = 0;
  return 0;
}

at::Tensor block_pool_popleft_n(at::Tensor prev, at::Tensor next,
                                at::Tensor num_free, at::Tensor null_id,
                                int64_t n) {
  List s = bind(prev, next, num_free, null_id);
  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor out = at::empty({n}, opts);
  if (n == 0) {
    return out;
  }
  unlink_head_n(s, n, out.data_ptr<int64_t>());
  return out;
}

void block_pool_append_n(at::Tensor prev, at::Tensor next, at::Tensor num_free,
                         at::Tensor null_id, const at::Tensor& ids) {
  List s = bind(prev, next, num_free, null_id);
  TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == at::kLong &&
                  ids.dim() == 1 && ids.is_contiguous(),
              "ids must be contiguous CPU int64 1D");
  insert_chain(s, ids.const_data_ptr<int64_t>(), ids.size(0), /*front=*/false);
}

void block_pool_prepend_n(at::Tensor prev, at::Tensor next, at::Tensor num_free,
                          at::Tensor null_id, const at::Tensor& ids) {
  List s = bind(prev, next, num_free, null_id);
  TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == at::kLong &&
                  ids.dim() == 1 && ids.is_contiguous(),
              "ids must be contiguous CPU int64 1D");
  insert_chain(s, ids.const_data_ptr<int64_t>(), ids.size(0), /*front=*/true);
}

void block_pool_remove(at::Tensor prev, at::Tensor next, at::Tensor num_free,
                       at::Tensor null_id, int64_t id64) {
  List s = bind(prev, next, num_free, null_id);
  check_real_id(s, id64, "remove");
  const int32_t id = static_cast<int32_t>(id64);
  check_not_null(s, id, "remove");
  TORCH_CHECK(in_list(s, id), "remove of id ", id, " that is not on the free list");
  const int32_t p = s.prev[id];
  const int32_t nx = s.next[id];
  s.next[p] = nx;
  s.prev[nx] = p;
  s.prev[id] = kNone;
  s.next[id] = kNone;
  *s.num_free -= 1;
  TORCH_CHECK(*s.num_free >= 0, "num_free went negative");
}

void block_pool_pin(at::Tensor prev, at::Tensor next, at::Tensor num_free,
                    at::Tensor null_id, at::Tensor ref, const at::Tensor& ids) {
  RefList r = bind_ref(prev, next, num_free, null_id, ref);
  check_ids_tensor(ids);
  const int64_t* p = ids.const_data_ptr<int64_t>();
  const int64_t n_ids = ids.size(0);
  for (int64_t i = 0; i < n_ids; ++i) {
    check_real_id(r.s, p[i], "pin");
    const int32_t id = static_cast<int32_t>(p[i]);
    check_not_null(r.s, id, "pin");
    const int32_t rc = r.ref[id];
    TORCH_CHECK(rc >= 0, "pin of id ", id, " with negative ref ", rc);
    if (rc == 0) {
      if (in_list(r.s, id)) {
        const int32_t pr = r.s.prev[id];
        const int32_t nx = r.s.next[id];
        r.s.next[pr] = nx;
        r.s.prev[nx] = pr;
        r.s.prev[id] = kNone;
        r.s.next[id] = kNone;
        *r.s.num_free -= 1;
        TORCH_CHECK(*r.s.num_free >= 0, "num_free went negative");
      }
      // else: just popped, not yet owned — first pin is get_new_blocks.
    } else {
      TORCH_CHECK(!in_list(r.s, id), "pin of id ", id, " with ref=", rc,
                  " still on the free list");
    }
    r.ref[id] = rc + 1;
  }
}

at::Tensor block_pool_release(at::Tensor prev, at::Tensor next,
                              at::Tensor num_free, at::Tensor null_id,
                              at::Tensor ref, const at::Tensor& ids) {
  RefList r = bind_ref(prev, next, num_free, null_id, ref);
  check_ids_tensor(ids);
  const int64_t* p = ids.const_data_ptr<int64_t>();
  const int64_t n_ids = ids.size(0);
  std::vector<int64_t> zeros;
  zeros.reserve(static_cast<size_t>(n_ids));
  for (int64_t i = 0; i < n_ids; ++i) {
    check_real_id(r.s, p[i], "release");
    const int32_t id = static_cast<int32_t>(p[i]);
    check_not_null(r.s, id, "release");
    TORCH_CHECK(!in_list(r.s, id), "release of id ", id,
                " that is still on the free list");
    TORCH_CHECK(r.ref[id] > 0, "release of id ", id, " with ref ", r.ref[id]);
    r.ref[id] -= 1;
    if (r.ref[id] == 0) {
      zeros.push_back(id);
    }
  }
  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor out = at::empty({static_cast<int64_t>(zeros.size())}, opts);
  if (!zeros.empty()) {
    std::memcpy(out.data_ptr<int64_t>(), zeros.data(),
                zeros.size() * sizeof(int64_t));
  }
  return out;
}

at::Tensor block_pool_ids_after(const at::Tensor& prev, const at::Tensor& next,
                                const at::Tensor& num_free,
                                const at::Tensor& null_id, int64_t cursor,
                                int64_t limit) {
  at::Tensor prev_m = prev;
  at::Tensor next_m = next;
  at::Tensor nf = num_free;
  at::Tensor nid = null_id;
  List s = bind(prev_m, next_m, nf, nid);
  TORCH_CHECK(limit >= 0, "ids_after limit must be >= 0");
  int32_t cur;
  if (cursor < 0 || !in_list(s, static_cast<int32_t>(cursor))) {
    cur = s.next[s.head];
  } else {
    check_real_id(s, cursor, "ids_after");
    cur = s.next[static_cast<int32_t>(cursor)];
  }
  std::vector<int64_t> out_ids;
  out_ids.reserve(static_cast<size_t>(std::min(limit, *s.num_free)));
  while (cur != s.tail && static_cast<int64_t>(out_ids.size()) < limit) {
    TORCH_CHECK(cur != s.head && cur != kNone, "ids_after: broken list");
    check_real_id(s, cur, "ids_after");
    check_not_null(s, cur, "ids_after");
    out_ids.push_back(cur);
    cur = s.next[cur];
  }
  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor out = at::empty({static_cast<int64_t>(out_ids.size())}, opts);
  if (!out_ids.empty()) {
    std::memcpy(out.data_ptr<int64_t>(), out_ids.data(),
                out_ids.size() * sizeof(int64_t));
  }
  return out;
}

at::Tensor block_pool_get_all(const at::Tensor& prev, const at::Tensor& next,
                              const at::Tensor& num_free,
                              const at::Tensor& null_id) {
  at::Tensor prev_m = prev;
  at::Tensor next_m = next;
  at::Tensor nf = num_free;
  at::Tensor nid = null_id;
  List s = bind(prev_m, next_m, nf, nid);
  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor out = at::empty({*s.num_free}, opts);
  int64_t* o = out.data_ptr<int64_t>();
  int32_t cur = s.next[s.head];
  int64_t k = 0;
  while (cur != s.tail) {
    TORCH_CHECK(cur != s.head && cur != kNone, "get_all: broken list");
    check_real_id(s, cur, "get_all");
    check_not_null(s, cur, "get_all");
    TORCH_CHECK(k < *s.num_free, "get_all: more nodes than num_free");
    o[k++] = cur;
    cur = s.next[cur];
  }
  TORCH_CHECK(k == *s.num_free, "get_all: walked ", k, " nodes, num_free ",
              *s.num_free);
  return out;
}

TORCH_LIBRARY(vllm_block_pool, m) {
  m.def(
      "take_null(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id) -> int");
  m.def(
      "popleft_n(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, int n) -> Tensor");
  m.def(
      "append_n(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, Tensor ids) -> ()");
  m.def(
      "prepend_n(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, Tensor ids) -> ()");
  m.def(
      "remove(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, int id) -> ()");
  m.def(
      "get_all(Tensor prev, Tensor next, Tensor num_free, Tensor null_id) "
      "-> Tensor");
  m.def(
      "pin(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, Tensor(a!) ref, Tensor ids) -> ()");
  m.def(
      "release(Tensor(a!) prev, Tensor(a!) next, Tensor(a!) num_free, "
      "Tensor(a!) null_id, Tensor(a!) ref, Tensor ids) -> Tensor");
  m.def(
      "ids_after(Tensor prev, Tensor next, Tensor num_free, Tensor null_id, "
      "int cursor, int limit) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm_block_pool, CPU, m) {
  m.impl("take_null", TORCH_FN(block_pool_take_null));
  m.impl("popleft_n", TORCH_FN(block_pool_popleft_n));
  m.impl("append_n", TORCH_FN(block_pool_append_n));
  m.impl("prepend_n", TORCH_FN(block_pool_prepend_n));
  m.impl("remove", TORCH_FN(block_pool_remove));
  m.impl("get_all", TORCH_FN(block_pool_get_all));
  m.impl("pin", TORCH_FN(block_pool_pin));
  m.impl("release", TORCH_FN(block_pool_release));
  m.impl("ids_after", TORCH_FN(block_pool_ids_after));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
