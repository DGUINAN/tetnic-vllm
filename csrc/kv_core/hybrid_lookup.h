// Hybrid prefix lookup: the longest prompt prefix every KV cache group can
// serve from cache, and the blocks per group. Host-only. Part of the tetnic
// C++ KV core (design: progress-reports/2026-09-25-kv-core-cpp-design.md,
// S5b.1 — one lookup for the GPU tier and the host tier).
//
// From: vllm/v1/core/kv_cache_coordinator.py
//       HybridKVCacheCoordinator.find_longest_cache_hit (+ _per_group) and the
//       single-type managers' find_longest_cache_hit (intent, not a
//       translation; the Python coordinator stays the oracle).
//
// Intent
//   * Each attention group (groups sharing one spec, pool and manager type)
//     accepts the current candidate length or cuts it down; any cut restarts
//     the round over all groups. Lengths only shrink, so this reaches a fixed
//     point. Full attention is downward-closed: looked up once, then trimmed.
//   * Eagle groups match one drop unit past the candidate and drop it (once
//     per candidate length; a cut by a non-eagle group re-arms them). Mamba
//     never drops (draft models have no Mamba layers).
//   * Full-attention rows are cut to the pages that cover the final length
//     (a partial last page occupies a row; a short FA row list is an error).
//   * "Uncached common prefix" = the longest single-group hit minus the final
//     hit: a shared prefix a sparse-retention group has not cached yet.
//
// Hash views (resolve_block_hashes): input is the request's hashes at the
// hash-unit size. FA and Mamba read the raw units when the alignment is finer
// than their page (fine-grained hits), otherwise the page view; SWA always
// reads the page view.
#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "block_pool_core.h"
#include "hit_walk.h"
#include "req_tables.h"

namespace kvcore {

struct LookupGroup {
  GroupKind kind = GroupKind::kFull;
  int64_t page = 0;
  int64_t window = 0;       // kSliding
  int64_t extra_retained = 0;  // kSliding: tokens retained below the window
  bool use_eagle = false;
  bool retains_longer_hit = false;
  std::vector<int32_t> group_ids;  // KV cache groups that must all hit
  const BlockPoolCore* pool = nullptr;
};

struct LookupResult {
  std::vector<std::vector<int32_t>> blocks;  // per KV cache group id
  std::vector<int64_t> hit_by_group;         // per KV cache group id
  int64_t hit_tokens = 0;
  int64_t uncached_prefix_tokens = 0;
};

class HybridLookup {
 public:
  // `groups` in lookup order (full attention first, as the coordinator sorts
  // them). `alignment` is the coordinator's cache-hit alignment (the hash
  // unit when fine-grained hits are on, else the scheduler block).
  HybridLookup(std::vector<LookupGroup> groups, int32_t num_kv_groups,
               int64_t hash_unit, int64_t alignment, bool partial_hash_hits)
      : groups_(std::move(groups)),
        num_kv_groups_(num_kv_groups),
        hash_unit_(hash_unit),
        alignment_(alignment),
        partial_hash_hits_(partial_hash_hits) {
    detail::require(hash_unit_ > 0 && alignment_ > 0, "hash unit / alignment > 0");
    for (const LookupGroup& g : groups_) {
      detail::require(g.pool != nullptr && !g.group_ids.empty(), "bad lookup group");
      detail::require(g.page > 0 && g.page % hash_unit_ == 0,
                      "page must be a multiple of the hash unit");
    }
  }

  LookupResult find(const uint8_t* units, int64_t n_units, int64_t hlen,
                    int64_t max_tokens) const {
    LookupResult r = empty();
    std::vector<bool> looked_up(groups_.size(), false);
    const bool simple = groups_.size() == 2 && groups_[0].kind == GroupKind::kFull;
    std::set<size_t> eagle_verified;
    int64_t hit = max_tokens;
    int64_t longest = 0;
    while (true) {
      int64_t cur = hit;
      for (size_t i = 0; i < groups_.size(); ++i) {
        const LookupGroup& g = groups_[i];
        const int32_t first = g.group_ids.front();
        if (g.kind == GroupKind::kFull && looked_up[i]) {
          cur = std::min(cur, r.hit_by_group[first]);
          continue;
        }
        const bool drop = g.use_eagle && eagle_verified.count(i) == 0;
        int64_t limit = cur;
        if (drop && g.kind != GroupKind::kMambaAlign) {
          const bool fine_unit = partial_hash_hits_ && g.kind == GroupKind::kFull &&
                                 g.page > hash_unit_;
          // Capped by the hashed prompt, not max_tokens: an identical resend
          // (max_tokens = P - 1) may still inspect its final block before the
          // drop (vLLM #54713; Python: len(block_hashes) * hash_block_size).
          limit = std::min(cur + (fine_unit ? hash_unit_ : g.page), n_units * hash_unit_);
        }
        const WalkResult w = walk(g, units, n_units, hlen, limit, drop);
        if (drop) {
          eagle_verified.insert(i);
        } else if (w.hit_tokens < cur) {
          eagle_verified.clear();
        }
        cur = w.hit_tokens;
        store(r, g, w);
        looked_up[i] = true;
        longest = std::max(longest, cur);
      }
      if (cur >= hit) break;
      hit = cur;
      if (simple) break;
    }
    for (const LookupGroup& g : groups_) {
      if (g.kind != GroupKind::kFull || g.retains_longer_hit) continue;
      const auto rows = static_cast<size_t>(pagemath::need_pages(hit, g.page));
      for (int32_t gid : g.group_ids) {
        std::vector<int32_t>& b = r.blocks[static_cast<size_t>(gid)];
        if (rows > b.size()) throw std::logic_error("full-attention hit rows short");
        b.resize(rows);
        if (std::find(b.begin(), b.end(), kNullBlock) != b.end()) {
          throw std::logic_error("null block inside a full-attention hit");
        }
        r.hit_by_group[gid] = hit;
      }
    }
    r.hit_tokens = hit;
    r.uncached_prefix_tokens = longest - hit;
    return r;
  }

  // Each attention group on its own (eagle drop always applied).
  LookupResult find_per_group(const uint8_t* units, int64_t n_units, int64_t hlen,
                              int64_t max_tokens) const {
    LookupResult r = empty();
    for (const LookupGroup& g : groups_) {
      store(r, g, walk(g, units, n_units, hlen, max_tokens, g.use_eagle));
    }
    return r;
  }

 private:
  LookupResult empty() const {
    LookupResult r;
    r.blocks.assign(static_cast<size_t>(num_kv_groups_), {});
    r.hit_by_group.assign(static_cast<size_t>(num_kv_groups_), 0);
    return r;
  }

  bool fine(const LookupGroup& g) const {
    return alignment_ < g.page && g.page % alignment_ == 0;
  }

  WalkResult walk(const LookupGroup& g, const uint8_t* units, int64_t n_units,
                  int64_t hlen, int64_t max_tokens, bool drop) const {
    const int64_t scale = g.page / hash_unit_;
    const bool raw = g.kind != GroupKind::kSliding && fine(g);
    const HashSpan span = raw ? HashSpan{units, n_units, hlen, 1}
                              : HashSpan{units, n_units / scale, hlen, scale};
    const HitWalker w(g.pool->index(), span, g.group_ids);
    switch (g.kind) {
      case GroupKind::kFull:
        return w.longest_fa(g.page, raw ? alignment_ : g.page, max_tokens, drop);
      case GroupKind::kMambaAlign:
        return w.longest_mamba(g.page, alignment_, max_tokens, raw ? alignment_ : g.page);
      case GroupKind::kSliding:
        return w.longest_swa(g.page, alignment_, max_tokens, g.window,
                             g.extra_retained, drop);
    }
    throw std::logic_error("unknown group kind");
  }

  static void store(LookupResult& r, const LookupGroup& g, const WalkResult& w) {
    const size_t n = g.group_ids.size();
    for (size_t c = 0; c < n; ++c) {
      std::vector<int32_t>& b = r.blocks[static_cast<size_t>(g.group_ids[c])];
      b.resize(static_cast<size_t>(w.rows));
      for (int64_t row = 0; row < w.rows; ++row) {
        b[static_cast<size_t>(row)] = w.ids[static_cast<size_t>(row) * n + c];
      }
      r.hit_by_group[g.group_ids[c]] = w.hit_tokens;
    }
  }

  std::vector<LookupGroup> groups_;
  int32_t num_kv_groups_;
  int64_t hash_unit_;
  int64_t alignment_;
  bool partial_hash_hits_;
};

}  // namespace kvcore
