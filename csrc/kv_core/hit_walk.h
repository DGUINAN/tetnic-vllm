// Prefix-cache hit walks over the KV core's PrefixIndex: how many prompt
// tokens can be served from cached pages, and which physical blocks back
// them, per attention type. Host-only. Part of the tetnic C++ KV core
// (design: progress-reports/2026-09-25-kv-core-cpp-design.md, S1b).
//
// From: csrc/kv_offload/prefix_cache.cpp longest_fa / longest_mamba /
//       longest_swa and their Python oracles in
//       vllm/v1/core/prefix_cache_map.py (intent, not a translation; the
//       oracles stay the parity reference). Ledger: T5a/b (SWA walk), T6/T7
//       (Mamba align) — one walk per type, no twins.
//
// Inputs (all walks)
//   hashes  n block hashes of `hlen` bytes each, packed back to back; hash i
//           covers tokens [0, (i + 1) * unit) where unit is the hash stride.
//   groups  KV cache groups that must *all* hit for a position to count.
//   page    the groups' block size in tokens; alignment: hit lengths are
//           multiples of it (hybrid models align every group to one step).
// Output: rows of block ids (one row per page, one column per group) and the
// hit length in tokens. Unused slots hold the null block (0), which is never
// a real hit and never pinned.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "page_math.h"
#include "prefix_index.h"

namespace kvcore {

// A view of block hashes. With step > 1 it is the page-level view of finer
// hash units: element i is unit (i + 1) * step - 1, whose chained hash covers
// the whole page (kv_cache_utils.BlockHashListWithBlockSize).
struct HashSpan {
  const uint8_t* data;
  int64_t n;         // number of elements in the view
  int64_t hlen;      // bytes per hash
  int64_t step = 1;  // units per element

  const uint8_t* at(int64_t i) const { return data + ((i + 1) * step - 1) * hlen; }
};

struct WalkResult {
  std::vector<int32_t> ids;  // row-major, rows × n_groups
  int64_t rows = 0;
  int64_t hit_tokens = 0;
};

class HitWalker {
 public:
  HitWalker(const PrefixIndex& index, HashSpan hashes,
            const std::vector<int32_t>& groups)
      : index_(index), hashes_(hashes), groups_(groups) {
    if (groups_.empty()) throw std::invalid_argument("need at least one group");
    if (hashes_.n > 0 && (hashes_.hlen <= 0 || hashes_.hlen > 32)) {
      throw std::invalid_argument("hash length must be 1..32 bytes");
    }
  }

  // Full attention. A prefix hit must be contiguous from token 0: walk whole
  // pages left to right and stop at the first miss. When pages are coarser
  // than the hash unit (scale = page / alignment > 1), the page after the
  // last full hit may still be served partially: probe its alignment units
  // from the right, the longest cached one wins. Eagle drops the last hit
  // unit (its draft KV must be recomputed). The rows returned cover the hit
  // (a partial last page occupies a row).
  WalkResult longest_fa(int64_t page, int64_t alignment, int64_t max_tokens,
                        bool eagle_drop) const {
    check_page(page, alignment, max_tokens);
    if (page % alignment != 0) {
      throw std::invalid_argument("page " + std::to_string(page) +
                                  " not a multiple of alignment " +
                                  std::to_string(alignment));
    }
    const int64_t scale = page / alignment;
    WalkResult r;
    std::vector<int32_t> row;
    int64_t full = 0;
    for (int64_t p = 0; p < pagemath::full_pages(max_tokens, page); ++p) {
      if (!lookup((p + 1) * scale - 1, row)) break;
      append(r, row);
      ++full;
    }
    r.hit_tokens = full * page;
    if (scale > 1) {
      const int64_t first = full * scale;
      const int64_t last = std::min({first + scale - 1,
                                     pagemath::full_pages(max_tokens, alignment) - 1,
                                     hashes_.n - 1});
      for (int64_t idx = last; idx >= first; --idx) {
        if (lookup(idx, row)) {
          append(r, row);
          r.hit_tokens = (idx + 1) * alignment;
          break;
        }
      }
    }
    if (eagle_drop && r.hit_tokens > 0) {
      r.hit_tokens -= std::min({alignment, page, r.hit_tokens});
    }
    r.hit_tokens -= r.hit_tokens % alignment;
    truncate(r, pagemath::need_pages(r.hit_tokens, page));
    return r;
  }

  // Mamba / linear attention. Only the state at a checkpoint is cached, so
  // the hit is the rightmost cached checkpoint whose length is aligned;
  // tokens after it are recomputed. Hashes are `stride` tokens each (page,
  // or the hash unit when states are checkpointed finer than a page). Rows
  // before the checkpoint's page are null pads.
  WalkResult longest_mamba(int64_t page, int64_t alignment, int64_t max_tokens,
                           int64_t stride) const {
    check_page(page, alignment, max_tokens);
    if (stride <= 0) stride = page;
    if (page % stride != 0) {
      throw std::invalid_argument("page " + std::to_string(page) +
                                  " not a multiple of hash stride " +
                                  std::to_string(stride));
    }
    const int64_t units = std::min(hashes_.n, pagemath::full_pages(max_tokens, stride));
    std::vector<int32_t> row;
    for (int64_t i = units - 1; i >= 0; --i) {
      const int64_t tokens = (i + 1) * stride;
      if (tokens % alignment != 0 || !lookup(i, row)) continue;
      WalkResult r;
      const int64_t page_idx = i * stride / page;
      r.ids.assign(static_cast<size_t>(page_idx * n_groups()), kNullBlock);
      r.rows = page_idx;
      append(r, row);
      r.hit_tokens = tokens;
      return r;
    }
    return WalkResult{};
  }

  // Sliding window. A request only attends the last window, so the hit is
  // the rightmost run of `need` consecutive cached pages (need =
  // cdiv(window - 1 + extra_retained, page), plus one under eagle, whose
  // extra page is then dropped). `extra_retained` is the multi-module
  // spec-decode margin below the window that the SWA manager retains (the
  // Python oracle's sliding_window_reach); a run that stops at the window
  // alone would claim a hit whose retained page is uncached, leaving the
  // GPU-allocated retained block empty. Pages left of the run stay null:
  // never attended, never pinned. A run may only start where the hit
  // length after the eagle pop would be aligned. With no full run
  // anywhere, the opening run from page 0 is kept. The result is
  // aligned; the eagle pop comes last.
  WalkResult longest_swa(int64_t page, int64_t alignment, int64_t max_tokens,
                         int64_t window, int64_t extra_retained,
                         bool eagle_drop) const {
    check_page(page, alignment, max_tokens);
    if (window < 1) {
      throw std::invalid_argument("sliding window must be >= 1, got " +
                                  std::to_string(window));
    }
    if (extra_retained < 0) {
      throw std::invalid_argument("extra retained tokens must be >= 0, got " +
                                  std::to_string(extra_retained));
    }
    const int64_t pages = std::min(hashes_.n, pagemath::full_pages(max_tokens, page));
    const int64_t need = std::max<int64_t>(
        1, pagemath::need_pages(window - 1 + extra_retained, page) +
               (eagle_drop ? 1 : 0));
    WalkResult r;
    r.ids.assign(static_cast<size_t>(pages * n_groups()), kNullBlock);
    std::vector<int32_t> row;
    int64_t run = 0;
    int64_t keep = -1;
    for (int64_t i = pages - 1; i >= 0; --i) {
      if (!lookup(i, row)) {
        run = 0;
        continue;
      }
      if (run == 0 && page != alignment) {
        const int64_t after_pop = eagle_drop ? i : i + 1;
        if ((after_pop * page) % alignment != 0) continue;
      }
      std::copy(row.begin(), row.end(), r.ids.begin() + i * n_groups());
      if (++run >= need) {
        keep = i + run;
        break;
      }
    }
    const bool found_run = keep >= 0;
    if (!found_run) keep = run;
    auto aligned = [&](int64_t k) { return (k * page) % alignment == 0; };
    // A found run already starts on an aligned post-pop boundary; aligning
    // it before the pop would lose the hit (5 -> 4 -> 3 -> 0 at page 8,
    // alignment 32).
    if (!found_run) {
      while (keep > 0 && !aligned(keep)) --keep;
    }
    if (eagle_drop && keep > 0) {
      --keep;
      while (keep > 0 && !aligned(keep)) --keep;
    }
    r.rows = keep;
    r.ids.resize(static_cast<size_t>(keep * n_groups()));
    r.hit_tokens = keep * page;
    return r;
  }

 private:
  int64_t n_groups() const { return static_cast<int64_t>(groups_.size()); }

  static void check_page(int64_t page, int64_t alignment, int64_t max_tokens) {
    if (page <= 0 || alignment <= 0) {
      throw std::invalid_argument("page and alignment must be > 0");
    }
    if (max_tokens < 0) throw std::invalid_argument("max_tokens must be >= 0");
  }

  // Blocks caching hash `idx` in every group, or false on any miss.
  bool lookup(int64_t idx, std::vector<int32_t>& row) const {
    if (idx < 0 || idx >= hashes_.n) return false;
    row.clear();
    const uint8_t* h = hashes_.at(idx);
    for (int32_t g : groups_) {
      const int32_t b = index_.get_one(PrefixKey::make(h, static_cast<size_t>(hashes_.hlen), g));
      if (b == kNone) return false;
      row.push_back(b);
    }
    return true;
  }

  static void append(WalkResult& r, const std::vector<int32_t>& row) {
    r.ids.insert(r.ids.end(), row.begin(), row.end());
    ++r.rows;
  }

  void truncate(WalkResult& r, int64_t rows) const {
    if (rows > r.rows) {
      throw std::logic_error("FA cover short: have " + std::to_string(r.rows) +
                             " rows, need " + std::to_string(rows));
    }
    r.rows = rows;
    r.ids.resize(static_cast<size_t>(rows * n_groups()));
  }

  const PrefixIndex& index_;
  HashSpan hashes_;
  const std::vector<int32_t>& groups_;
};

}  // namespace kvcore
