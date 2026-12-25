// Block pool core: refcounts, the free/eviction list and the prefix index for
// one KV cache pool (one backing / page class). Host-only. Part of the
// tetnic C++ KV core (design: progress-reports/2026-09-25-kv-core-cpp-design.md,
// stage S1).
//
// From: vllm/v1/core/block_pool.py  BlockPool, and
//       vllm/v1/core/kv_cache_utils.py  FreeKVCacheBlockQueue
//       (intent, not a translation; supersedes csrc/kv_offload/block_pool.cpp
//       and the id map in csrc/kv_offload/prefix_cache.cpp once S1 lands).
//
// Intent / invariants
//   I1  Block 0 is the sealed null block: never on the free list, never
//       handed out, never cached, never refcounted.
//   I2  Every other block is in exactly one state:
//         held       ref > 0, not on the free list
//         free       ref == 0, on the free list (hashed or not)
//   I3  Free-list order is eviction order (front = reused first):
//         * freeing unhashed blocks prepends them, in the given order
//           (LIFO reuse: recently used pages stay warm on the GPU);
//         * freeing hashed blocks appends them (FIFO = LRU for the cache);
//         * unpinned blocks are appended (last resort).
//       With soft pins on (S4b) the list has two segments split by a mark
//       sentinel: [front .. main .. | mark | .. pinned .. tail]. Everything
//       above lands in main (before the mark); hashed blocks freed while
//       soft-pinned land in the pinned segment, so they are reused only after
//       every other free block. Expiry moves the mark forward (no reorder),
//       so the list order is the same as with one segment.
//   I4  Handing a block out evicts all of its prefix keys first (a block's
//       keys are dropped before its id is reused).
//   I5  A hit on a free cached block unlinks it and takes a ref (touch);
//       an extra hold on a held block is a ref (retain). There is no way to
//       change ref outside these calls (ledger T8).
//   I6  Soft pin (S4b, design doc "S4"): a free block has a pin iff it is in
//       the pinned segment. A block's pin_until is set while it is held (the scheduler marks a request's blocks as it preempts it).
//       A hashed block reaching ref 0 with pin_until > now joins the pinned
//       segment. A pin is cleared when the block is handed out, taken by a
//       hit while free, freed with an expired pin, or passed by expiry; it
//       survives retain/touch while held (a shared block keeps it until its
//       last holder frees it).
//
// Complexity: every list op is O(1); get_new_blocks/free are O(n) in the
// blocks passed; lookups are O(1) average (robin_map).
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "prefix_index.h"

namespace kvcore {

class BlockPoolCore {
 public:
  BlockPoolCore(int32_t num_blocks, bool enable_caching)
      : num_blocks_(num_blocks),
        enable_caching_(enable_caching),
        ref_(num_blocks, 0),
        prev_(num_blocks + 3, kNone),
        next_(num_blocks + 3, kNone),
        pin_until_(num_blocks, kNoPin),
        index_(num_blocks) {
    if (num_blocks < 1) {
      throw std::invalid_argument("pool needs at least the null block");
    }
    // Free list 1..n-1 in id order; block 0 is sealed as the null block (I1).
    // A pool of only the null block is legal and empty, as in the Python
    // BlockPool (a worker-aligned host tier can round down to it).
    if (num_blocks > 1) {
      link(head(), 1);
      for (int32_t b = 1; b + 1 < num_blocks; ++b) link(b, b + 1);
      link(num_blocks - 1, mark());
    } else {
      link(head(), mark());
    }
    link(mark(), tail());
    num_free_ = num_blocks - 1;
  }

  int32_t num_blocks() const { return num_blocks_; }
  int32_t num_free() const { return num_free_; }
  int32_t num_soft_pinned() const { return num_pinned_; }
  int64_t pin_until(int32_t b) const { return pin_until_.at(b); }
  int32_t ref(int32_t b) const { return ref_.at(b); }
  // A block mid-insert has prev_ set before next_, so both links are checked:
  // the same id twice in one prepend/append call is caught (ledger B3).
  bool on_free_list(int32_t b) const {
    return b != kNullBlock && (prev_[b] != kNone || next_[b] != kNone);
  }

  // Usage in [0, 1]; the null block is not counted.
  double usage() const {
    if (num_blocks_ <= 1) return 0.0;  // as BlockPool.get_usage
    return 1.0 - static_cast<double>(num_free_) / (num_blocks_ - 1);
  }

  // ---- allocation / refcount (I2, I4, I5) ---------------------------------

  // Pop `n` blocks from the front of the free list and hold them (ref = 1),
  // evicting their prefix keys (I4). Evicted keys go to `evicted` when
  // non-null. Throws if fewer than `n` blocks are free.
  std::vector<int32_t> get_new_blocks(int32_t n, std::vector<PrefixKey>* evicted) {
    if (n < 0 || n > num_free_) {
      throw std::invalid_argument("cannot get " + std::to_string(n) +
                                  " free blocks (free=" + std::to_string(num_free_) + ")");
    }
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
      int32_t b = next_[head()];
      if (b == mark()) b = next_[mark()];  // main is empty: evict pinned
      unlink(b);
      pin_until_[b] = kNoPin;
      if (enable_caching_) index_.remove_block(b, evicted);
      ref_[b] = 1;
      out.push_back(b);
    }
    return out;
  }

  // Prefix hit: take a ref on each block, unlinking free ones (I5).
  // The null block is skipped (hits may contain null pads).
  void touch(const std::vector<int32_t>& blocks) {
    for (int32_t b : blocks) {
      if (b == kNullBlock) continue;
      check_id(b);
      if (ref_[b] == 0) {
        unlink(b);
        pin_until_[b] = kNoPin;
      }
      ++ref_[b];
    }
  }

  // Extra hold on blocks that are already held (pending copies, CoW).
  void retain(const std::vector<int32_t>& blocks) {
    for (int32_t b : blocks) {
      if (b == kNullBlock) continue;
      check_id(b);
      if (ref_[b] <= 0) throw std::logic_error("retain needs a held block");
      ++ref_[b];
    }
  }

  // Drop one ref per block; blocks reaching 0 go back on the free list in
  // eviction order (I3). `blocks` is ordered by eviction priority (first =
  // evicted first). evict_first: hashed blocks too go to the front (their
  // contents live in another tier; upstream #59383 lazy CPU offload). Returns
  // the ids that reached ref 0.
  std::vector<int32_t> free_blocks(const std::vector<int32_t>& blocks,
                                   bool evict_first_all = false) {
    std::vector<int32_t> evict_first;  // unhashed: prepend (LIFO reuse)
    std::vector<int32_t> evict_last;   // hashed: append (LRU)
    std::vector<int32_t> pinned;       // hashed + soft-pinned: pinned segment
    for (int32_t b : blocks) {
      if (b == kNullBlock) continue;
      release_one(b);
      if (ref_[b] == 0) {
        if (!enable_caching_ || !index_.has_key(b) || evict_first_all) {
          pin_until_[b] = kNoPin;
          evict_first.push_back(b);
        } else if (pin_until_[b] > now_) {
          pinned.push_back(b);
        } else {
          pin_until_[b] = kNoPin;
          evict_last.push_back(b);
        }
      }
    }
    prepend_n(evict_first);
    append_n(evict_last);
    insert_before(tail(), pinned);
    num_pinned_ += static_cast<int32_t>(pinned.size());
    // Freed order: front-inserted, then main, then pinned (shadow parity).
    std::vector<int32_t> zeros(evict_first);
    zeros.insert(zeros.end(), evict_last.begin(), evict_last.end());
    zeros.insert(zeros.end(), pinned.begin(), pinned.end());
    return zeros;
  }

  // Release refs on blocks that stay readable until reused: blocks reaching
  // ref 0 join the end of the main segment regardless of hash or pin.
  // Returns them.
  std::vector<int32_t> unpin_blocks(const std::vector<int32_t>& blocks) {
    std::vector<int32_t> zeros;
    for (int32_t b : blocks) {
      if (b == kNullBlock) throw std::logic_error("unpin of the null block");
      release_one(b);
      if (ref_[b] == 0) {
        pin_until_[b] = kNoPin;
        zeros.push_back(b);
      }
    }
    append_n(zeros);
    return zeros;
  }

  // ---- soft pin (I6) -------------------------------------------------------

  // Mark held blocks: if freed before `until` (scheduler step) they join the
  // pinned segment. A later mark only extends a pin. The null block is
  // skipped.
  void set_soft_pins(const std::vector<int32_t>& blocks, int64_t until) {
    for (int32_t b : blocks) {
      if (b == kNullBlock) continue;
      check_id(b);
      if (ref_[b] <= 0) throw std::logic_error("soft pin needs a held block");
      if (until > pin_until_[b]) pin_until_[b] = until;
    }
  }

  // Advance the clock to `now` and move the mark past pinned blocks whose
  // pin has lapsed, front to back, stopping at the first live one (pins are
  // appended in near pin order; a lapsed one behind a live one goes later).
  // Returns how many blocks left the pinned segment.
  int32_t expire_soft_pins(int64_t now) {
    now_ = now;
    int32_t moved = 0;
    int32_t last = mark();
    for (int32_t b = next_[mark()]; b != tail() && pin_until_[b] <= now;
         b = next_[b]) {
      pin_until_[b] = kNoPin;
      last = b;
      ++moved;
    }
    if (moved > 0) {
      // Splice the mark out and back in after `last`.
      link(prev_[mark()], next_[mark()]);
      const int32_t after = next_[last];
      link(last, mark());
      link(mark(), after);
      num_pinned_ -= moved;
    }
    return moved;
  }

  // Up to `limit` free ids in eviction order after `cursor`; from the front
  // when `cursor` is -1 or no longer free (host-tier store cursor).
  std::vector<int32_t> ids_after(int32_t cursor, int32_t limit) const {
    if (limit < 0) throw std::invalid_argument("ids_after limit must be >= 0");
    int32_t b = (cursor >= 0 && cursor < num_blocks_ && on_free_list(cursor))
                    ? next_[cursor]
                    : next_[head()];
    std::vector<int32_t> out;
    while (b != tail() && static_cast<int32_t>(out.size()) < limit) {
      if (b != mark()) out.push_back(b);
      b = next_[b];
    }
    return out;
  }

  // Free-list ids front to back (parity checks, tests).
  std::vector<int32_t> free_ids() const {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(num_free_));
    for (int32_t b = next_[head()]; b != tail(); b = next_[b]) {
      if (b != mark()) out.push_back(b);
    }
    return out;
  }

  // ---- prefix cache ---------------------------------------------------------

  PrefixIndex& index() { return index_; }
  const PrefixIndex& index() const { return index_; }
  bool enable_caching() const { return enable_caching_; }

  // Evict the keys of a block (connector-reported invalidation); refs and the
  // free list are untouched. Removed keys go to `removed` when non-null.
  void evict_keys(int32_t b, std::vector<PrefixKey>* removed) {
    check_id(b);
    index_.remove_block(b, removed);
  }

  // Drop every key. Only valid when every block except null is free.
  // Upstream BlockPool.deprioritize_blocks (#71032): free blocks (ref 0) move,
  // in the given order, to just before the first block appended to the free
  // list (Python FreeKVCacheBlockQueue._cached_head), or to the end of the
  // main segment when there is none: evicted after the front-inserted
  // (unhashed) blocks, before the LRU-cached ones. Held blocks, blocks not on
  // the free list and soft-pinned free blocks are left unchanged.
  void deprioritize(const std::vector<int32_t>& blocks) {
    std::vector<int32_t> moved;
    for (int32_t b : blocks) {
      if (b == kNullBlock) continue;
      check_id(b);
      if (ref_[b] != 0 || !on_free_list(b) || pin_until_[b] != kNoPin) continue;
      unlink(b);
      moved.push_back(b);
    }
    if (moved.empty()) return;
    insert_before(cached_head_ != kNone ? cached_head_ : mark(), moved);
  }

  bool reset_prefix_cache() {
    if (num_free_ != num_blocks_ - 1) return false;
    index_.clear();
    // Every block is unhashed now: release all pins (mark back to the end).
    const int64_t now = now_;
    expire_soft_pins(std::numeric_limits<int64_t>::max());
    now_ = now;
    std::fill(pin_until_.begin(), pin_until_.end(), kNoPin);
    return true;
  }

 private:
  static constexpr int64_t kNoPin = std::numeric_limits<int64_t>::min();

  int32_t head() const { return num_blocks_; }
  int32_t tail() const { return num_blocks_ + 1; }
  int32_t mark() const { return num_blocks_ + 2; }

  void check_id(int32_t b) const {
    if (b <= kNullBlock || b >= num_blocks_) {
      throw std::out_of_range("block id " + std::to_string(b) +
                              " out of range (null block 0 is sealed)");
    }
  }

  void release_one(int32_t b) {
    check_id(b);
    if (ref_[b] <= 0) {
      throw std::logic_error("release of block " + std::to_string(b) +
                             " with ref 0");
    }
    --ref_[b];
  }

  void link(int32_t a, int32_t b) {
    next_[a] = b;
    prev_[b] = a;
  }

  void unlink(int32_t b) {
    if (!on_free_list(b)) {
      throw std::logic_error("block " + std::to_string(b) + " is not free");
    }
    // A free block carries a pin iff it is in the pinned segment (I6).
    if (pin_until_[b] != kNoPin) --num_pinned_;
    if (b == cached_head_) {
      const int32_t nb = next_[b];
      cached_head_ = (nb >= num_blocks_) ? kNone : nb;  // sentinel: no cached head
    }
    link(prev_[b], next_[b]);
    prev_[b] = next_[b] = kNone;
    --num_free_;
  }

  // Insert blocks at the front, keeping their order (blocks[0] ends first).
  void prepend_n(const std::vector<int32_t>& blocks) {
    int32_t after = head();
    const int32_t first = next_[head()];
    for (int32_t b : blocks) {
      if (on_free_list(b)) {
        throw std::logic_error("block " + std::to_string(b) + " already free");
      }
      link(after, b);
      after = b;
      ++num_free_;
    }
    link(after, first);
  }

  // Append to the main segment (just before the mark).
  void append_n(const std::vector<int32_t>& blocks) {
    if (!blocks.empty() && cached_head_ == kNone) cached_head_ = blocks[0];
    insert_before(mark(), blocks);
  }

  void insert_before(int32_t pos, const std::vector<int32_t>& blocks) {
    int32_t last = prev_[pos];
    for (int32_t b : blocks) {
      if (on_free_list(b)) {
        throw std::logic_error("block " + std::to_string(b) + " already free");
      }
      link(last, b);
      last = b;
      ++num_free_;
    }
    link(last, pos);
  }

  int32_t num_blocks_;
  bool enable_caching_;
  int32_t num_free_ = 0;
  std::vector<int32_t> ref_;
  // size n + 3: head sentinel = n, tail = n + 1, segment mark = n + 2
  std::vector<int32_t> prev_;
  std::vector<int32_t> next_;
  std::vector<int64_t> pin_until_;  // kNoPin = not pinned (I6)
  int64_t now_ = 0;
  int32_t num_pinned_ = 0;
  // First block appended to the main segment still on the free list (Python
  // FreeKVCacheBlockQueue._cached_head); kNone when there is none.
  int32_t cached_head_ = kNone;
  PrefixIndex index_;
};

}  // namespace kvcore
