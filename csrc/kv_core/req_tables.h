// Per-request block tables for the KV cache groups prod runs: full attention,
// sliding window, and Mamba "align". Host-only. Part of the tetnic C++ KV core
// (design: progress-reports/2026-09-25-kv-core-cpp-design.md, stage S2.1).
//
// From: vllm/v1/core/single_type_kv_cache_manager.py  SingleTypeKVCacheManager,
//       FullAttentionManager, SlidingWindowManager, MambaManager ("align"),
//       and KVCacheCoordinator.pop_blocks_for_free (intent, not a
//       translation; the Python managers stay the oracle, §9.4).
//
// Layout
//   groups_[g]        : GroupSpec (kind, page, pool) + live-request count
//   tables_[h * G + g]: GroupTable for request handle h, group g
//     ids             block table; 0 = null (skipped / not-yet-needed state)
//     num_cached      pages whose prefix keys are registered; -1 = the request
//                     is not "running" in this group yet (Python: not in
//                     num_cached_block)
//     present         the request has a table in this group (Python: key in
//                     req_to_blocks; several reads create it, see ops)
//     partial_*       a hit / producer tail that ends mid-page, CoW pending
//     Mamba align     allocated, last_state_idx, num_retired, retired states
//   Handles are recycled through a free stack; Python maps req_id -> handle.
//
// Invariants
//   R1  Every non-null id in a table holds one ref in its group's pool for
//       that entry; refs change only through the pool (T8).
//   R2  A table only grows at the tail, except that skipped pages / retired
//       states / relocated spec scratch become null in place.
//   R3  Freeing a request returns every group's blocks in token-position
//       order (end token of each page, ties by group) so the caller frees
//       tail-first across groups (T14); still-cached retired Mamba states
//       rejoin that order at their index.
//   R4  Page counts come from page_math.h only (T6/T7).
//
// Complexity: per op O(pages touched); tables are dense vectors by handle.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "block_pool_core.h"
#include "page_calls.h"
#include "page_math.h"

namespace kvcore {

enum class GroupKind : uint8_t { kFull = 0, kSliding = 1, kMambaAlign = 2 };

struct GroupSpec {
  GroupKind kind = GroupKind::kFull;
  int64_t page = 0;             // tokens per block
  int64_t window = 0;           // sliding window (kSliding)
  int64_t extra_retained = 0;   // tokens kept below the window (kSliding)
  int64_t spec_blocks = 0;      // speculative scratch (kMambaAlign)
  BlockPoolCore* pool = nullptr;
};

struct RetiredState {
  int32_t idx;
  int32_t block;
  PrefixKey key;
};

struct GroupTable {
  std::vector<int32_t> ids;
  int32_t num_cached = -1;
  bool present = false;
  int32_t partial_idx = -1;  // -1 = no partial tail pending
  int32_t partial_src = kNullBlock;
  // Mamba "align"
  bool allocated = false;
  int32_t last_state_idx = -1;  // -1 = none
  int32_t num_retired = 0;
  std::vector<RetiredState> retired;

  void reset() {
    ids.clear();
    num_cached = -1;
    present = false;
    partial_idx = -1;
    partial_src = kNullBlock;
    allocated = false;
    last_state_idx = -1;
    num_retired = 0;
    retired.clear();
  }
};

// What allocate() did, for the Python wrapper's bookkeeping (object views,
// hash mirrors, CoW copy list, zeroing list).
struct AllocResult {
  std::vector<int32_t> returned;  // ids the manager returns (incl. null pads)
  std::vector<int32_t> fresh;     // ids taken from the pool this call
  int32_t cow_src = kNullBlock;   // pending copy src -> dst, if any
  int32_t cow_dst = kNullBlock;
  bool move_keys = false;         // running Mamba CoW: move src's keys to dst
  std::vector<PrefixKey> evicted; // keys evicted from fresh blocks (events)
};

class RequestTables {
 public:
  explicit RequestTables(std::vector<GroupSpec> groups)
      : groups_(std::move(groups)), present_count_(groups_.size(), 0) {
    for (size_t g = 0; g < groups_.size(); ++g) {
      const GroupSpec& s = groups_[g];
      detail::require(s.pool != nullptr, "group without a pool");
      detail::require(s.page > 0, "page must be > 0");
      detail::require(s.kind != GroupKind::kSliding || s.window >= 1,
                      "sliding window must be >= 1");
      detail::require(s.spec_blocks >= 0 && s.extra_retained >= 0,
                      "spec_blocks / extra_retained must be >= 0");
    }
  }

  int32_t num_groups() const { return static_cast<int32_t>(groups_.size()); }

  // ---- handles ---------------------------------------------------------------

  int32_t open() {
    int32_t h;
    if (!free_handles_.empty()) {
      h = free_handles_.back();
      free_handles_.pop_back();
    } else {
      h = num_handles_++;
      tables_.resize(static_cast<size_t>(num_handles_) * groups_.size());
    }
    return h;
  }

  // The handle must have been popped (no ids held).
  void close(int32_t h) {
    for (int32_t g = 0; g < num_groups(); ++g) {
      if (!t(h, g).ids.empty()) {
        throw std::logic_error("close of a request that still holds blocks");
      }
      set_present(h, g, false);
      t(h, g).reset();
    }
    free_handles_.push_back(h);
  }

  // ---- reads -----------------------------------------------------------------

  const std::vector<int32_t>& ids(int32_t h, int32_t g) const { return t(h, g).ids; }
  bool present(int32_t h, int32_t g) const { return t(h, g).present; }
  int32_t num_cached(int32_t h, int32_t g) const { return t(h, g).num_cached; }
  int32_t num_present(int32_t g) const { return present_count_.at(g); }
  bool has_partial(int32_t h, int32_t g) const { return t(h, g).partial_idx >= 0; }
  bool allocated(int32_t h, int32_t g) const { return t(h, g).allocated; }
  int32_t last_state_idx(int32_t h, int32_t g) const { return t(h, g).last_state_idx; }
  int32_t num_retired(int32_t h, int32_t g) const { return t(h, g).num_retired; }

  // Tokens that no longer need KV for attention (Python get_num_skipped_tokens).
  int64_t skipped_tokens(int32_t g, int64_t computed) const {
    const GroupSpec& s = groups_.at(g);
    switch (s.kind) {
      case GroupKind::kFull:
        return 0;
      case GroupKind::kSliding:
        return std::max<int64_t>(0, computed - s.window + 1 - s.extra_retained);
      case GroupKind::kMambaAlign:
        return std::max<int64_t>(0, computed - 1);
    }
    return 0;
  }

  // Pending partial tail as (index, source id); index -1 = none.
  std::pair<int32_t, int32_t> partial(int32_t h, int32_t g) const {
    const GroupTable& gt = t(h, g);
    return {gt.partial_idx, gt.partial_src};
  }

  // A Python read that creates the table (defaultdict req_to_blocks[...]).
  void ensure(int32_t h, int32_t g) { touch_present(h, g); }

  // ---- writes the Python wrapper makes around key registration ---------------

  // cache_blocks registered keys for pages [num_cached, n). Does not create
  // a table (Python keeps num_cached_block apart from req_to_blocks).
  void set_num_cached(int32_t h, int32_t g, int32_t n) { t(h, g).num_cached = n; }

  // Mamba producer partial tail at `idx` (its key was just registered): the
  // next allocate moves the key to a private copy (running request).
  void set_partial(int32_t h, int32_t g, int32_t idx) {
    GroupTable& gt = t(h, g);
    detail::require(idx >= 0 && idx < static_cast<int32_t>(gt.ids.size()),
                    "partial index out of range");
    gt.partial_idx = idx;
    gt.partial_src = gt.ids[idx];
    gt.num_cached = idx;
  }

  // ---- need ------------------------------------------------------------------

  // Pages this step takes from g's pool (get_num_blocks_to_allocate).
  // `hits` are this step's prefix-hit ids (first allocation only), `cap` the
  // admission cap the caller resolved (0 = none).
  int64_t need(int32_t h, int32_t g, int64_t tokens, const std::vector<int32_t>& hits,
               int64_t total_computed, int64_t local_computed, int64_t main_tokens,
               int64_t cap) {
    const GroupSpec& s = groups_.at(g);
    const bool partial_local =
        !hits.empty() && local_computed % s.page != 0;
    const std::vector<uint8_t> flags = evictable_flags(s, hits);
    if (s.kind == GroupKind::kMambaAlign) {
      touch_present(h, g);  // Python indexes req_to_blocks[request_id]
      const GroupTable& gt = t(h, g);
      // A connector-loaded prefix lands in its own state page (add_external)
      // before the running state is allocated (ledger T19).
      const int64_t external_state_page = total_computed > local_computed ? 1 : 0;
      return external_state_page +
             mamba_align_pages_to_allocate(
                 main_tokens, s.page, static_cast<int64_t>(gt.ids.size()),
                 s.spec_blocks, flags, partial_local || gt.partial_idx >= 0,
                 /*checkpoint_block=*/false, gt.allocated);
    }
    const GroupTable& gt = t(h, g);
    const bool running = gt.num_cached >= 0;
    if (running && !hits.empty()) {
      throw std::logic_error("running request with new prefix hits");
    }
    // Trailing blocks held exclusively by this request (ref == 1): a slide
    // frees them and refills the free pool, so the admission cap drops by
    // them (#1699). Shared blocks and the null block stop the walk.
    int64_t recyclable = 0;
    if (cap > 0) {
      for (auto it = gt.ids.rbegin(); it != gt.ids.rend(); ++it) {
        if (*it == kNullBlock || s.pool->ref(*it) != 1) break;
        ++recyclable;
      }
    }
    return pages_to_allocate(tokens, s.page, static_cast<int64_t>(gt.ids.size()),
                             skipped_tokens(g, total_computed), flags, partial_local,
                             running, cap, recyclable);
  }

  // ---- first allocation: prefix hits -----------------------------------------

  // add_local_computed_blocks: skipped pages become null, the rest are
  // touched and appended; a hit ending mid-page records the partial tail.
  void add_hits(int32_t h, int32_t g, const std::vector<int32_t>& hits,
                int64_t local_computed, int64_t external_computed) {
    const GroupSpec& s = groups_.at(g);
    touch_present(h, g);
    GroupTable& gt = t(h, g);
    if (!gt.ids.empty()) throw std::logic_error("add_hits on a non-empty table");
    const int64_t skipped =
        skipped_tokens(g, local_computed + external_computed) / s.page;
    std::vector<int32_t> kept;
    if (skipped < static_cast<int64_t>(hits.size())) {
      kept.assign(hits.begin() + skipped, hits.end());
    }
    if (s.pool->enable_caching()) {
      s.pool->touch(kept);
    } else if (!kept.empty()) {
      throw std::logic_error("prefix hits with caching disabled");
    }
    gt.ids.assign(static_cast<size_t>(skipped), kNullBlock);
    gt.ids.insert(gt.ids.end(), kept.begin(), kept.end());
    gt.num_cached = static_cast<int32_t>(gt.ids.size());
    if (!kept.empty() && local_computed % s.page != 0) {
      gt.partial_idx = static_cast<int32_t>(local_computed / s.page);
      gt.partial_src = kept.back();
      gt.num_cached = gt.partial_idx;
    }
  }

  // ---- first allocation: externally loaded tokens -----------------------------

  // allocate_external_computed_blocks: after every group adopted its local
  // hits, cover the tokens a KV connector will load (minus what the window
  // skips) with fresh pages. Must run after all groups' add_hits so this
  // group's allocation cannot evict another group's hits (vLLM #33775).
  AllocResult add_external(int32_t h, int32_t g, int64_t local_computed,
                           int64_t external_computed, bool collect) {
    const GroupSpec& s = groups_.at(g);
    AllocResult r;
    const int64_t total = local_computed + external_computed;
    const int64_t skip = skipped_tokens(g, total);
    if (skip > 0) external_computed = std::min(total - skip, external_computed);
    if (external_computed <= 0) return r;
    touch_present(h, g);
    GroupTable& gt = t(h, g);
    const int64_t n =
        pagemath::need_pages(total, s.page) - static_cast<int64_t>(gt.ids.size());
    if (n > 0) {
      std::vector<int32_t> ids = take(s, n, r, collect);
      gt.ids.insert(gt.ids.end(), ids.begin(), ids.end());
      r.returned = ids;
    }
    return r;
  }

  // ---- allocate --------------------------------------------------------------

  AllocResult allocate(int32_t h, int32_t g, int64_t tokens, int64_t main_tokens,
                       bool collect_evicted) {
    const GroupSpec& s = groups_.at(g);
    return s.kind == GroupKind::kMambaAlign
               ? allocate_mamba(h, g, main_tokens, collect_evicted)
               : allocate_cover(h, g, tokens, collect_evicted);
  }

  // ---- remove skipped --------------------------------------------------------

  // Free pages no longer needed for attention at `processed` committed
  // tokens; they become null. Returns the freed ids (tail-first).
  std::vector<int32_t> remove_skipped(int32_t h, int32_t g, int64_t processed,
                                      int64_t resume_end = 0,
                                      int64_t prompt_end = 0) {
    const GroupSpec& s = groups_.at(g);
    std::vector<int32_t> freed;
    // Decode-resume clause (same boundary the Python oracle's
    // _decode_resume_blocks pin uses in MambaManager.remove_skipped_blocks):
    // while caching is on, the newest decode-crossed boundary state is held
    // in the table; the skipped states around it are retired. resume_end is
    // the processed token count aligned down to the scheduler block size.
    const int64_t resume_idx =
        (resume_end > 0 && prompt_end > 0 && s.pool->enable_caching())
            ? resume_end / s.page - 1
            : -1;
    const bool resume_hold =
        s.kind == GroupKind::kMambaAlign && resume_idx >= prompt_end / s.page;
    const int64_t skip = skipped_tokens(g, processed);
    if (skip > 0) {
      touch_present(h, g);  // Python indexes req_to_blocks[request_id]
      GroupTable& gt = t(h, g);
      const int64_t last =
          std::min<int64_t>(skip / s.page, static_cast<int64_t>(gt.ids.size()));
      if (s.kind == GroupKind::kMambaAlign) {
        if (resume_hold && resume_idx < last) {
          // Tail-first over the whole skipped range, skipping the held
          // boundary state — the Python oracle's _remove_blocks_in_range
          // order — and pin num_retired at the boundary so the held state
          // retires once superseded.
          const int64_t first = std::max<int64_t>(0, gt.num_retired);
          const size_t start = freed.size();
          for (int64_t i = last - 1; i >= first; --i) {
            if (i == resume_idx) continue;
            const int32_t b = gt.ids.at(static_cast<size_t>(i));
            if (b == kNullBlock) continue;
            note_retired(s, gt, static_cast<int32_t>(i), b);
            freed.push_back(b);
            gt.ids.at(static_cast<size_t>(i)) = kNullBlock;
          }
          free_tail(s, freed, start);
          gt.num_retired = static_cast<int32_t>(resume_idx);
        } else {
          retire_range(s, gt, 0, last, &freed);
        }
      } else {
        null_range(s, gt, 0, last, &freed);
      }
    }
    if (s.kind == GroupKind::kMambaAlign) {
      // The state the previous step copied from is no longer needed once
      // the running state has moved past it (never the held resume state —
      // the Python oracle's last_state_block_idx guard).
      GroupTable& gt = t(h, g);
      const int32_t lsi = gt.last_state_idx;
      if (lsi >= 0 && lsi < pagemath::need_pages(processed, s.page) - 1 &&
          !(resume_hold && lsi == resume_idx)) {
        touch_present(h, g);
        const int32_t b = gt.ids.at(static_cast<size_t>(lsi));
        if (b != kNullBlock) {
          note_retired(s, gt, lsi, b);
          s.pool->free_blocks({b});
          gt.ids[static_cast<size_t>(lsi)] = kNullBlock;
          freed.push_back(b);
        }
      }
    }
    return freed;
  }

  // ---- quiet decode steps (S6) -----------------------------------------------
  // Read-only: true only when the matching write would change nothing, so the
  // Python wrapper may skip the per-group calls (design:
  // progress-reports/2026-10-17-s6-quiet-decode.md).

  // remove_skipped(h, g, processed) would free, retire or create nothing in
  // any group.
  bool skip_quiet(int32_t h, int64_t processed) const {
    for (int32_t g = 0; g < num_groups(); ++g) {
      if (!skip_quiet_group(h, g, processed)) return false;
    }
    return true;
  }

  // A running request's step is a no-op in every group: remove_skipped at
  // `processed`, need at `computed` and allocate(tokens, main_tokens) change
  // nothing (tables present and running, no partial tail pending, Mamba
  // states allocated, no page to free or take), and caching `cache_tokens`
  // registers no page (cache_blocks returns at num_cached >= full pages).
  bool quiet(int32_t h, int64_t processed, int64_t computed, int64_t tokens,
             int64_t main_tokens, int64_t cache_tokens) const {
    for (int32_t g = 0; g < num_groups(); ++g) {
      const GroupSpec& s = groups_[g];
      const GroupTable& gt = t(h, g);
      if (!gt.present || gt.num_cached < 0 || gt.partial_idx >= 0) return false;
      if (!skip_quiet_group(h, g, processed)) return false;
      if (s.pool->enable_caching() && gt.num_cached < cache_tokens / s.page) {
        return false;
      }
      const auto have = static_cast<int64_t>(gt.ids.size());
      if (s.kind == GroupKind::kMambaAlign) {
        if (!gt.allocated ||
            pagemath::need_pages(main_tokens, s.page) + s.spec_blocks > have ||
            mamba_align_pages_to_allocate(main_tokens, s.page, have, s.spec_blocks,
                                          {}, false, false, true) != 0) {
          return false;
        }
      } else if (pagemath::need_pages(tokens, s.page) > have ||
                 pages_to_allocate(tokens, s.page, have, skipped_tokens(g, computed),
                                   {}, false, true, 0) != 0) {
        return false;
      }
    }
    return true;
  }

  // ---- free ------------------------------------------------------------------

  // Pop the request's table in every group and return all its blocks in
  // token-position order (R3) as (group, id) pairs; the caller frees them
  // reversed. Still-cached retired Mamba states are touched back in at their
  // index (T14). The handle stays open until close().
  //
  // Decode-resume clause (2026-12-20): `resume_end` = the request's
  // processed tokens at free, already aligned down to the scheduler block
  // size; `prompt_end` = its prompt length (the caller owns the request).
  // Both 0 = no clause (the legacy free). See pop().
  std::pair<std::vector<int32_t>, std::vector<int32_t>> pop_chain(
      int32_t h, int64_t resume_end = 0, int64_t prompt_end = 0,
      bool finished = true) {
    struct Keyed {
      int64_t end;
      int32_t g;
      int32_t block;
    };
    std::vector<Keyed> keyed;
    for (int32_t g = 0; g < num_groups(); ++g) {
      std::vector<int32_t> blocks =
          pop(h, g, resume_end, prompt_end, finished);
      const int64_t page = groups_[g].page;
      for (size_t i = 0; i < blocks.size(); ++i) {
        keyed.push_back({static_cast<int64_t>(i + 1) * page, g, blocks[i]});
      }
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const Keyed& a, const Keyed& b) {
      return a.end != b.end ? a.end < b.end : a.g < b.g;
    });
    std::pair<std::vector<int32_t>, std::vector<int32_t>> out;
    out.first.reserve(keyed.size());
    out.second.reserve(keyed.size());
    for (const Keyed& k : keyed) {
      out.first.push_back(k.g);
      out.second.push_back(k.block);
    }
    return out;
  }

  // One group's pop (pop_blocks_for_free).
  //
  // Decode-resume clause (2026-12-20) — the C-side of the python path's
  // free-time rule (keep_decode_resume_state / _decode_resume_block_idx /
  // cache_blocks_on_free: caching on, retention interval 0, the newest
  // decode-crossed boundary kept on free, superseded states released
  // first). `resume_end` is the processed tokens at free, aligned down to
  // the scheduler block size; `prompt_end` the prompt length (the caller
  // owns the request). Both 0 = no clause.
  //
  // Two halves:
  //   keep — the boundary state block sits in the popped table and travels
  //   in the chain like every other block; when it is keyed (the python
  //   path keys state pages as they are created, and
  //   cache_blocks_on_free re-keys one the request freed unhashed), the
  //   pool's free keeps it cached — the same mechanism the live line
  //   (origin/tetnic) uses to hold the 528-token decode-boundary hit with
  //   the core in use (measured 2026-12-20). An unkeyed boundary state has
  //   nothing to resume from and is released.
  //   release-first — the superseded retired keyed states BELOW the
  //   boundary are deprioritized in the pool: the pool's deprioritize
  //   moves only ref-0 free-list blocks, so it lands exactly on the
  //   already-released superseded states (the C-side of
  //   _deprioritize_superseded_state): they evict before the LRU-cached
  //   prefix.
  std::vector<int32_t> pop(int32_t h, int32_t g, int64_t resume_end = 0,
                           int64_t prompt_end = 0, bool finished = true) {
    const GroupSpec& s = groups_.at(g);
    GroupTable& gt = t(h, g);
    std::vector<int32_t> blocks = std::move(gt.ids);
    gt.ids.clear();
    std::vector<RetiredState> retired = std::move(gt.retired);
    set_present(h, g, false);
    gt.reset();
    if (s.kind == GroupKind::kMambaAlign && !retired.empty()) {
      std::vector<int32_t> reclaim;
      for (const RetiredState& r : retired) {
        if (s.pool->ref(r.block) == 0 && primary_is(s, r.block, r.key) &&
            r.idx < static_cast<int32_t>(blocks.size()) &&
            blocks[static_cast<size_t>(r.idx)] == kNullBlock) {
          blocks[static_cast<size_t>(r.idx)] = r.block;
          reclaim.push_back(r.block);
        }
      }
      if (!reclaim.empty()) s.pool->touch(reclaim);
    }
    // `finished` mirrors the oracle's _deprioritize_superseded_state,
    // which runs only for FINISHED_STOPPED / FINISHED_LENGTH_CAPPED /
    // FINISHED_REPETITION frees — a preempted request's blocks go back in
    // the legacy order (it resumes, so its superseded states stay live
    // LRU). Measured: ungated, the tight preemption prod case diverged
    // (free order) at end-of-run.
    if (finished && s.kind == GroupKind::kMambaAlign && resume_end > 0 &&
        s.pool->enable_caching()) {
      // State index of the newest decode-crossed boundary, and the number
      // of pages the prompt covers (python: idx = boundary // block_size -
      // 1, valid only past num_prompt_tokens // block_size).
      const int32_t boundary = static_cast<int32_t>(resume_end / s.page) - 1;
      const int32_t prompt_pages = static_cast<int32_t>(prompt_end / s.page);
      if (boundary >= prompt_pages) {
        std::vector<int32_t> superseded;
        for (const RetiredState& r : retired) {
          if (r.idx >= prompt_pages && r.idx < boundary &&
              s.pool->index().has_key(r.block)) {
            superseded.push_back(r.block);
          }
        }
        if (!superseded.empty()) s.pool->deprioritize(superseded);
      }
    }
    return blocks;
  }

  // Cascade attention: leading pages every live request in g shares (FA only).
  // Python indexes req_to_blocks here, so FA creates the table.
  int32_t common_prefix_blocks(int32_t h, int32_t g) {
    const GroupSpec& s = groups_.at(g);
    if (s.kind != GroupKind::kFull) return 0;
    touch_present(h, g);
    int32_t n = 0;
    for (int32_t b : t(h, g).ids) {
      if (b == kNullBlock || s.pool->ref(b) != present_count_[g]) break;
      ++n;
    }
    return n;
  }

 private:
  GroupTable& t(int32_t h, int32_t g) {
    check(h, g);
    return tables_[static_cast<size_t>(h) * groups_.size() + g];
  }
  const GroupTable& t(int32_t h, int32_t g) const {
    check(h, g);
    return tables_[static_cast<size_t>(h) * groups_.size() + g];
  }
  void check(int32_t h, int32_t g) const {
    if (h < 0 || h >= num_handles_ || g < 0 || g >= num_groups()) {
      throw std::out_of_range("request handle / group out of range");
    }
  }

  // Mirrors remove_skipped: SWA frees from the last skipped page down to the
  // first null, Mamba retires past num_retired and drops the previous step's
  // source state.
  bool skip_quiet_group(int32_t h, int32_t g, int64_t processed) const {
    const GroupSpec& s = groups_[g];
    const GroupTable& gt = t(h, g);
    const int64_t skip = skipped_tokens(g, processed);
    if (skip > 0) {
      if (!gt.present) return false;
      const int64_t last =
          std::min<int64_t>(skip / s.page, static_cast<int64_t>(gt.ids.size()));
      if (s.kind == GroupKind::kMambaAlign) {
        if (last > gt.num_retired) return false;
      } else if (last > 0 && gt.ids[static_cast<size_t>(last - 1)] != kNullBlock) {
        return false;
      }
    }
    if (s.kind == GroupKind::kMambaAlign) {
      const int32_t lsi = gt.last_state_idx;
      if (lsi >= 0 && lsi < pagemath::need_pages(processed, s.page) - 1 &&
          (!gt.present || gt.ids.at(static_cast<size_t>(lsi)) != kNullBlock)) {
        return false;
      }
    }
    return true;
  }

  void set_present(int32_t h, int32_t g, bool on) {
    GroupTable& gt = t(h, g);
    if (gt.present == on) return;
    gt.present = on;
    present_count_[g] += on ? 1 : -1;
  }
  void touch_present(int32_t h, int32_t g) { set_present(h, g, true); }

  static std::vector<uint8_t> evictable_flags(const GroupSpec& s,
                                              const std::vector<int32_t>& hits) {
    std::vector<uint8_t> flags(hits.size());
    for (size_t i = 0; i < hits.size(); ++i) {
      flags[i] = hits[i] != kNullBlock && s.pool->ref(hits[i]) == 0;
    }
    return flags;
  }

  bool primary_is(const GroupSpec& s, int32_t block, const PrefixKey& key) const {
    const std::vector<PrefixKey> keys = s.pool->index().keys_of(block);
    return !keys.empty() && keys.front() == key;
  }

  // A hashed state leaving the table while the request runs: remember it so
  // the request's final free can put it back in tail-first order (T14).
  void note_retired(const GroupSpec& s, GroupTable& gt, int32_t idx, int32_t block) {
    const std::vector<PrefixKey> keys = s.pool->index().keys_of(block);
    if (!keys.empty()) gt.retired.push_back({idx, block, keys.front()});
  }

  // FA / SWA: free [first, last) tail-first, stopping at the first null
  // (earlier pages were freed by a previous call).
  void null_range(const GroupSpec& s, GroupTable& gt, int64_t first, int64_t last,
                  std::vector<int32_t>* freed) {
    if (first >= last) return;
    const size_t start = freed->size();
    for (int64_t i = last - 1; i >= first; --i) {
      const int32_t b = gt.ids[static_cast<size_t>(i)];
      if (b == kNullBlock) break;
      freed->push_back(b);
      gt.ids[static_cast<size_t>(i)] = kNullBlock;
    }
    free_tail(s, *freed, start);
  }

  // Mamba align: retire states in [max(first, num_retired), last) tail-first;
  // prefill leaves null gaps between states, so nulls are skipped.
  void retire_range(const GroupSpec& s, GroupTable& gt, int64_t first, int64_t last,
                    std::vector<int32_t>* freed) {
    first = std::max<int64_t>(first, gt.num_retired);
    if (first >= last) return;
    const size_t start = freed->size();
    for (int64_t i = last - 1; i >= first; --i) {
      const int32_t b = gt.ids[static_cast<size_t>(i)];
      if (b == kNullBlock) continue;
      note_retired(s, gt, static_cast<int32_t>(i), b);
      freed->push_back(b);
      gt.ids[static_cast<size_t>(i)] = kNullBlock;
    }
    free_tail(s, *freed, start);
    gt.num_retired = static_cast<int32_t>(last);
  }

  static void free_tail(const GroupSpec& s, const std::vector<int32_t>& freed,
                        size_t start) {
    if (freed.size() > start) {
      s.pool->free_blocks(std::vector<int32_t>(freed.begin() + start, freed.end()));
    }
  }

  std::vector<int32_t> take(const GroupSpec& s, int64_t n, AllocResult& r,
                            bool collect) {
    std::vector<int32_t> ids = s.pool->get_new_blocks(
        static_cast<int32_t>(n), collect ? &r.evicted : nullptr);
    r.fresh.insert(r.fresh.end(), ids.begin(), ids.end());
    return ids;
  }

  // Redirect the pending partial tail at `idx` to a private copy `cow`; both
  // copy endpoints stay held until the copy ran (src keeps its hit ref, cow
  // takes one more).
  void apply_cow(const GroupSpec& s, GroupTable& gt, AllocResult& r, int32_t cow) {
    const auto idx = static_cast<size_t>(gt.partial_idx);
    const int32_t src = gt.partial_src;
    if (idx >= gt.ids.size() || gt.ids[idx] != src || src == kNullBlock ||
        s.pool->ref(src) <= 0) {
      throw std::logic_error("CoW source is not the held partial tail");
    }
    gt.ids[idx] = cow;
    s.pool->retain({cow});
    r.cow_src = src;
    r.cow_dst = cow;
  }

  // FA / SWA: cover `tokens`; a pending partial tail is copied first.
  AllocResult allocate_cover(int32_t h, int32_t g, int64_t tokens, bool collect) {
    const GroupSpec& s = groups_[g];
    AllocResult r;
    GroupTable& gt = t(h, g);
    if (gt.partial_idx >= 0) {
      const int32_t cow = take(s, 1, r, collect).front();
      apply_cow(s, gt, r, cow);
      gt.partial_idx = -1;
      gt.partial_src = kNullBlock;
      r.returned.push_back(cow);
    }
    touch_present(h, g);
    const int64_t n =
        pagemath::need_pages(tokens, s.page) - static_cast<int64_t>(gt.ids.size());
    if (n > 0) {
      std::vector<int32_t> ids = take(s, n, r, collect);
      gt.ids.insert(gt.ids.end(), ids.begin(), ids.end());
      r.returned.insert(r.returned.end(), ids.begin(), ids.end());
    }
    return r;
  }

  // Mamba "align" (no prefill checkpoint blocks): one running state plus spec
  // scratch at the tail, null pads for states the request skips, scratch
  // relocated in place when the running state moves past it, and a partial
  // tail either copied (new request) or re-keyed onto a private copy while the
  // running request keeps writing its own block (running request).
  AllocResult allocate_mamba(int32_t h, int32_t g, int64_t main_tokens, bool collect) {
    const GroupSpec& s = groups_[g];
    AllocResult r;
    touch_present(h, g);
    GroupTable& gt = t(h, g);
    const int64_t spec = s.spec_blocks;
    const int64_t required = pagemath::need_pages(main_tokens, s.page) + spec;
    const bool partial = gt.partial_idx >= 0;
    if (required <= static_cast<int64_t>(gt.ids.size()) && !partial) {
      gt.allocated = true;
      return r;
    }
    const auto prev_len = static_cast<int64_t>(gt.ids.size());
    const bool was_allocated = gt.allocated;
    if (was_allocated) {
      gt.last_state_idx = static_cast<int32_t>(prev_len - 1 - spec);
    } else if (prev_len > 0) {
      gt.last_state_idx = static_cast<int32_t>(prev_len - 1);
    }
    const int64_t skipped = required - spec - 1;
    if (prev_len < skipped) gt.ids.resize(static_cast<size_t>(skipped), kNullBlock);
    if (was_allocated) {
      for (int64_t i = prev_len - spec; i < prev_len && i < skipped; ++i) {
        relocate_scratch(s, gt, i);
      }
    }
    int64_t n = std::max<int64_t>(required - static_cast<int64_t>(gt.ids.size()), 0);
    if (partial) n += 1;
    const int64_t max_new = 1 + (partial ? 1 : 0) + (was_allocated ? 0 : spec);
    if (n > max_new) throw std::logic_error("Mamba align allocation over its cap");
    std::vector<int32_t> fresh = take(s, n, r, collect);
    r.returned.assign(gt.ids.begin() + prev_len, gt.ids.end());
    size_t first_new = 0;
    if (partial) {
      const int32_t cow = fresh.front();
      first_new = 1;
      if (was_allocated) {
        // The worker block table of a running request is append-only, so it
        // stays on its source block; the cache entry moves to the copy, and
        // the source is held until the copy ran.
        const int32_t src = gt.partial_src;
        if (gt.ids.at(static_cast<size_t>(gt.partial_idx)) != src) {
          throw std::logic_error("running partial tail moved");
        }
        s.pool->retain({src});
        r.cow_src = src;
        r.cow_dst = cow;
        r.move_keys = true;
      } else {
        apply_cow(s, gt, r, cow);
        r.returned.insert(r.returned.begin(), cow);
      }
    }
    gt.ids.insert(gt.ids.end(), fresh.begin() + first_new, fresh.end());
    r.returned.insert(r.returned.end(), fresh.begin() + first_new, fresh.end());
    gt.allocated = true;
    gt.partial_idx = -1;
    gt.partial_src = kNullBlock;
    return r;
  }

  // Move exclusively owned, unhashed spec scratch at `i` to the tail.
  void relocate_scratch(const GroupSpec& s, GroupTable& gt, int64_t i) {
    const int32_t b = gt.ids[static_cast<size_t>(i)];
    if (b == kNullBlock || s.pool->ref(b) != 1 || s.pool->index().has_key(b)) {
      throw std::logic_error(
          "speculative Mamba blocks must be exclusively owned and unhashed "
          "before relocation");
    }
    gt.ids.push_back(b);
    gt.ids[static_cast<size_t>(i)] = kNullBlock;
  }

  std::vector<GroupSpec> groups_;
  std::vector<int32_t> present_count_;
  std::vector<GroupTable> tables_;
  std::vector<int32_t> free_handles_;
  int32_t num_handles_ = 0;
};

}  // namespace kvcore
