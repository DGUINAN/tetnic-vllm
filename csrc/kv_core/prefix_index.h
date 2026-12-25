// Prefix index: (block hash, KV cache group) -> the physical blocks that hold
// that prefix. Host-only. Part of the tetnic C++ KV core (design:
// progress-reports/2026-09-25-kv-core-cpp-design.md, stage S1).
//
// From: vllm/v1/core/block_pool.py  BlockHashToBlockMap +
//       BlockPool.cached_block_hashes_by_block (intent, not a translation).
//
// Intent
//   * A key maps to one or more blocks. Content is not de-duplicated: two
//     requests that computed the same prefix keep their own blocks so block
//     tables stay append-only. Lookups return the block cached first.
//   * A block can be reachable under several keys: its primary (full-page)
//     hash plus partial / hash-unit entries (block_size > hash_block_size).
//     Evicting or re-hashing a block removes every key that points at it.
//   * The first key a block gets is its primary key; the primary key records
//     how many prefix tokens it covers (`primary_tokens`).
//
// Layout
//   map_     : robin_map<PrefixKey, head entry>   (open addressing, flat)
//   entries_ : one Entry per (key, block) pair; two intrusive singly-linked
//              chains run through it:
//                next_same_key  - blocks cached under the same key, in
//                                 insertion order (lookup returns the head)
//                next_of_block  - every key owned by one block
//   block_head_[b]    : first entry owned by block b (-1 = no key)
//   primary_tokens_[b]: tokens covered by b's primary key (-1 = none)
//   Entry slots are recycled through a free stack; nothing is allocated per
//   operation once the entry vector has grown to its working size.
//
// Hashing
//   Block hashes are cryptographic digests (sha256 by default), so their
//   first 8 bytes are already uniformly distributed: the table hash is those
//   bytes mixed with the group id. No re-hashing of the digest.
//
// Guards (ledger): B3-class list corruption (every link op checks
// membership), T8 (holds are refcounts in the pool, never in the index).
#pragma once

#include <tsl/robin_map.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace kvcore {

inline constexpr int32_t kNone = -1;
// Block 0 is the sealed null block: never cached, never handed out.
inline constexpr int32_t kNullBlock = 0;

// A prefix-cache key: digest bytes (up to 32) plus the KV cache group id.
struct PrefixKey {
  std::array<uint8_t, 32> bytes{};
  uint8_t len = 0;
  int32_t group = 0;

  static PrefixKey make(const void* data, size_t len, int32_t group) {
    if (len == 0 || len > 32) {
      throw std::invalid_argument("block hash must be 1..32 bytes, got " +
                                  std::to_string(len));
    }
    if (group < 0) {
      throw std::invalid_argument("group id must be >= 0");
    }
    PrefixKey k;
    std::memcpy(k.bytes.data(), data, len);
    k.len = static_cast<uint8_t>(len);
    k.group = group;
    return k;
  }

  bool operator==(const PrefixKey& o) const noexcept {
    return group == o.group && len == o.len &&
           std::memcmp(bytes.data(), o.bytes.data(), len) == 0;
  }
};

struct PrefixKeyHash {
  size_t operator()(const PrefixKey& k) const noexcept {
    uint64_t h = 0;
    std::memcpy(&h, k.bytes.data(), std::min<size_t>(8, k.len));
    return static_cast<size_t>(
        h ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.group)) *
             0x9E3779B97F4A7C15ull));
  }
};

class PrefixIndex {
 public:
  explicit PrefixIndex(int32_t num_blocks)
      : block_head_(num_blocks, kNone), primary_tokens_(num_blocks, kNone) {
    map_.reserve(static_cast<size_t>(num_blocks));
    entries_.reserve(static_cast<size_t>(num_blocks));
  }

  // First block cached under `key`, or kNone. O(1) average.
  int32_t get_one(const PrefixKey& key) const {
    auto it = map_.find(key);
    return it == map_.end() ? kNone : entries_[it->second].block;
  }

  // Whether `key` maps to `block`. O(1) + duplicates of `key`.
  bool contains(const PrefixKey& key, int32_t block) const {
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    for (int32_t e = it->second; e != kNone; e = entries_[e].next_same_key) {
      if (entries_[e].block == block) return true;
    }
    return false;
  }

  bool has_key(int32_t block) const { return block_head_[block] != kNone; }
  int64_t primary_tokens(int32_t block) const { return primary_tokens_[block]; }
  size_t num_keys() const { return map_.size(); }

  // Make `block` reachable under `key`. No-op if it already is. The first key
  // of a block is its primary key and records `num_tokens` (BlockPool
  // `_insert_block_hash`). Returns true if a new entry was added.
  bool insert(const PrefixKey& key, int32_t block, int64_t num_tokens) {
    if (contains(key, block)) return false;
    const int32_t e = new_entry(key, block);
    auto [it, fresh] = map_.try_emplace(key, e);
    if (!fresh) {  // append: lookups keep returning the earliest block
      int32_t tail = it->second;
      while (entries_[tail].next_same_key != kNone) {
        tail = entries_[tail].next_same_key;
      }
      entries_[tail].next_same_key = e;
    }
    if (block_head_[block] == kNone) {
      primary_tokens_[block] = num_tokens;
    }
    entries_[e].next_of_block = block_head_[block];
    block_head_[block] = e;
    return true;
  }

  // Remove every key that points at `block` (eviction, re-hash, promotion).
  // Removed keys are appended to `removed` when it is non-null (KV events).
  // O(keys of block × duplicates per key).
  void remove_block(int32_t block, std::vector<PrefixKey>* removed) {
    int32_t e = block_head_[block];
    while (e != kNone) {
      const int32_t next = entries_[e].next_of_block;
      unlink_from_key(e);
      if (removed != nullptr) removed->push_back(entries_[e].key);
      free_entries_.push_back(e);
      e = next;
    }
    block_head_[block] = kNone;
    primary_tokens_[block] = kNone;
  }

  // Remove the single (key, block) entry; the block keeps its other keys.
  // BlockHashToBlockMap.pop semantics. Returns false if absent.
  bool remove_entry(const PrefixKey& key, int32_t block) {
    int32_t prev = kNone;
    for (int32_t e = block_head_[block]; e != kNone;
         prev = e, e = entries_[e].next_of_block) {
      if (!(entries_[e].key == key)) continue;
      unlink_from_key(e);
      if (prev == kNone) {
        block_head_[block] = entries_[e].next_of_block;
      } else {
        entries_[prev].next_of_block = entries_[e].next_of_block;
      }
      if (block_head_[block] == kNone) primary_tokens_[block] = kNone;
      free_entries_.push_back(e);
      return true;
    }
    return false;
  }

  // Keys owned by `block`, primary first (for move_block_hashes).
  std::vector<PrefixKey> keys_of(int32_t block) const {
    std::vector<PrefixKey> keys;
    for (int32_t e = block_head_[block]; e != kNone;
         e = entries_[e].next_of_block) {
      keys.push_back(entries_[e].key);
    }
    std::reverse(keys.begin(), keys.end());  // chain is newest-first
    return keys;
  }

  void clear() {
    map_.clear();
    entries_.clear();
    free_entries_.clear();
    std::fill(block_head_.begin(), block_head_.end(), kNone);
    std::fill(primary_tokens_.begin(), primary_tokens_.end(), kNone);
  }

 private:
  struct Entry {
    PrefixKey key;
    int32_t block;
    int32_t next_same_key;
    int32_t next_of_block;
  };

  int32_t new_entry(const PrefixKey& key, int32_t block) {
    int32_t e;
    if (!free_entries_.empty()) {
      e = free_entries_.back();
      free_entries_.pop_back();
      entries_[e] = Entry{key, block, kNone, kNone};
    } else {
      e = static_cast<int32_t>(entries_.size());
      entries_.push_back(Entry{key, block, kNone, kNone});
    }
    return e;
  }

  // Drop entry `e` from its key chain; erase the key when the chain empties.
  void unlink_from_key(int32_t e) {
    auto it = map_.find(entries_[e].key);
    if (it == map_.end()) {
      throw std::logic_error("prefix index: entry key missing from map");
    }
    if (it.value() == e) {
      const int32_t next = entries_[e].next_same_key;
      if (next == kNone) {
        map_.erase(it);
      } else {
        it.value() = next;
      }
      return;
    }
    for (int32_t p = it.value(); p != kNone; p = entries_[p].next_same_key) {
      if (entries_[p].next_same_key == e) {
        entries_[p].next_same_key = entries_[e].next_same_key;
        return;
      }
    }
    throw std::logic_error("prefix index: entry missing from its key chain");
  }

  tsl::robin_map<PrefixKey, int32_t, PrefixKeyHash> map_;
  std::vector<Entry> entries_;
  std::vector<int32_t> free_entries_;
  std::vector<int32_t> block_head_;
  std::vector<int64_t> primary_tokens_;
};

}  // namespace kvcore
