// Host-tier transfer table (tetnic KV core S5c): every GPU <-> host copy in
// flight and the pins that keep both ends alive until the copy is done.
// Design: progress-reports/2026-09-25-kv-core-cpp-design.md, "S5c".
//
// Intent
//   X1  A transfer pins both ends. A load pins its host sources and GPU
//       destinations from open_load until load_done. A store pins its GPU
//       source from stage_store until release_store; its host destination
//       is a fresh block (ref 1) that the release drops the same way.
//   X2  A store event completes when `world_size` completions have arrived,
//       summed over steps. report_stores hands each completed live event back
//       once; the owner registers the copies' keys, then calls release_store
//       (host blocks first, then GPU; order within each pool is kept = LRU).
//   X3  reset() abandons in-flight store events (their pins drop when they
//       complete, nothing is registered) and releases undispatched loads.
//   X4  T15: a finished request whose blocks are still being stored is held
//       and becomes ready to free when the last of those blocks is released,
//       so the scheduler frees it once, after every store ref is gone.
//   X5  A GPU block is in at most one store in flight.
//   X6  S5d sync preemption snapshot (stage_snapshot / dispatch_snapshots):
//       a store whose GPU source is NOT pinned and not in flight (the worker
//       copies it before the step touches any block, so the block may be
//       reallocated at once); only its host destination is held, and its
//       release or abandonment drops the host side only.
//
// Global ids: each tier stacks its pools (one per backing) in id order;
// gid = start[pool] + pool block id, the same numbering as tier_pools.py.
#pragma once

#include <tsl/robin_map.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "block_pool_core.h"

namespace kvcore {

// Flat id set (nanobind ships robin_map only).
class IdSet {
 public:
  bool contains(int64_t id) const { return m_.count(id) != 0; }
  void insert(int64_t id) { m_.emplace(id, '\0'); }
  void erase(int64_t id) { m_.erase(id); }
  bool empty() const { return m_.empty(); }
  void clear() { m_.clear(); }
  std::vector<int64_t> ids() const {
    std::vector<int64_t> out;
    out.reserve(m_.size());
    for (const auto& kv : m_) out.push_back(kv.first);
    return out;
  }
  int64_t size() const { return static_cast<int64_t>(m_.size()); }

 private:
  tsl::robin_map<int64_t, char> m_;
};

// One tier's pools under one global id space.
class Tier {
 public:
  Tier() = default;
  explicit Tier(std::vector<BlockPoolCore*> pools) : pools_(std::move(pools)) {
    int64_t offset = 0;
    for (BlockPoolCore* p : pools_) {
      if (p == nullptr) throw std::invalid_argument("null pool");
      starts_.push_back(offset);
      offset += p->num_blocks();
    }
    num_blocks_ = offset;
  }

  int64_t num_blocks() const { return num_blocks_; }
  bool valid(int64_t gid) const { return gid >= 0 && gid < num_blocks_; }

  // Pins one ref per id (a hit on a free cached block unlinks it).
  void touch(const std::vector<int64_t>& gids) {
    for_each_pool(gids, /*skip_invalid=*/false,
                  [](BlockPoolCore* p, const std::vector<int32_t>& ids) { p->touch(ids); });
  }

  // Drops one ref per id; order within each pool is kept (LRU).
  void release(const std::vector<int64_t>& gids, bool skip_invalid = false) {
    for_each_pool(gids, skip_invalid, [](BlockPoolCore* p, const std::vector<int32_t>& ids) {
      p->free_blocks(ids);
    });
  }

 private:
  std::pair<size_t, int32_t> locate(int64_t gid) const {
    if (!valid(gid)) throw std::out_of_range("global block id outside the tier");
    size_t i = std::upper_bound(starts_.begin(), starts_.end(), gid) - starts_.begin() - 1;
    return {i, static_cast<int32_t>(gid - starts_[i])};
  }

  // Splits ids by pool, pools in order of first appearance (as tier_pools.py).
  template <typename F>
  void for_each_pool(const std::vector<int64_t>& gids, bool skip_invalid, F&& f) {
    if (pools_.size() == 1) {
      std::vector<int32_t> ids;
      ids.reserve(gids.size());
      for (int64_t g : gids) {
        if (skip_invalid && !valid(g)) continue;
        ids.push_back(locate(g).second);
      }
      if (!ids.empty()) f(pools_[0], ids);
      return;
    }
    std::vector<size_t> order;
    std::vector<std::vector<int32_t>> by_pool(pools_.size());
    for (int64_t g : gids) {
      if (skip_invalid && !valid(g)) continue;
      auto [i, local] = locate(g);
      if (by_pool[i].empty()) order.push_back(i);
      by_pool[i].push_back(local);
    }
    for (size_t i : order) f(pools_[i], by_pool[i]);
  }

  std::vector<BlockPoolCore*> pools_;
  std::vector<int64_t> starts_;
  int64_t num_blocks_ = 0;
};

class TransferTable {
 public:
  using Ids = std::vector<int64_t>;
  struct Pairs {
    Ids gpu, host;
  };

  TransferTable(Tier gpu, Tier host, int32_t world_size)
      : gpu_(std::move(gpu)), host_(std::move(host)), world_size_(world_size) {
    if (world_size_ < 1) throw std::invalid_argument("world_size must be >= 1");
  }

  // ---- prefix hits waiting for allocation ---------------------------------

  // Pins a request's host hit (per KV group, null pads already dropped) until
  // open_load or finish; a newer hit replaces the older one.
  void pin_hit(const std::string& req, std::vector<Ids> host_by_group) {
    release_hit(req);
    for (const Ids& g : host_by_group) host_.touch(g);
    hits_.emplace(req, std::move(host_by_group));
  }

  bool release_hit(const std::string& req) {
    auto it = hits_.find(req);
    if (it == hits_.end()) return false;
    for (const Ids& g : it->second) host_.release(g);
    hits_.erase(it);
    return true;
  }

  // ---- loads ----------------------------------------------------------------

  void open_load(const std::string& req, Ids gpu, Ids host) {
    if (loads_.count(req)) throw std::logic_error("request already has a load");
    host_.touch(host);
    release_hit(req);
    gpu_.touch(gpu);
    load_order_.push_back(req);
    loads_.emplace(req, Load{std::move(gpu), std::move(host), kNone});
  }

  // Assigns one event to every undispatched load: (event, gpu, host, reqs);
  // event -1 when there is none.
  std::tuple<int64_t, Ids, Ids, std::vector<std::string>> dispatch_loads() {
    Ids gpu, host;
    std::vector<std::string> reqs;
    for (const std::string& r : load_order_) {
      auto it = loads_.find(r);
      if (it == loads_.end() || it->second.event != kNone) continue;
      reqs.push_back(r);
    }
    if (reqs.empty()) return {kNone, {}, {}, {}};
    const int64_t ev = next_load_event_++;
    for (const std::string& r : reqs) {
      Load& l = loads_.find(r).value();
      l.event = ev;
      gpu.insert(gpu.end(), l.gpu.begin(), l.gpu.end());
      host.insert(host.end(), l.host.begin(), l.host.end());
    }
    load_events_.emplace_back(ev, reqs);
    return {ev, std::move(gpu), std::move(host), std::move(reqs)};
  }

  // Outstanding load events and their requests (the worker's report map).
  const std::vector<std::pair<int64_t, std::vector<std::string>>>& load_events() const {
    return load_events_;
  }

  bool has_load(const std::string& req) const { return loads_.count(req) != 0; }

  // A load finished on every rank (or the request left before dispatch).
  // Returns the GPU blocks it loaded if it had been dispatched, else 0 (a
  // never-issued load did not complete; host-tier metrics count these).
  int64_t load_done(const std::string& req) {
    auto it = loads_.find(req);
    if (it == loads_.end()) return 0;
    Load l = std::move(it.value());
    loads_.erase(it);
    erase_value(load_order_, req);
    if (l.event != kNone) {
      for (size_t i = 0; i < load_events_.size(); ++i) {
        if (load_events_[i].first != l.event) continue;
        erase_value(load_events_[i].second, req);
        if (load_events_[i].second.empty()) load_events_.erase(load_events_.begin() + i);
        break;
      }
    }
    host_.release(l.host);
    gpu_.release(l.gpu, /*skip_invalid=*/true);
    return l.event != kNone ? static_cast<int64_t>(l.gpu.size()) : 0;
  }

  // ---- stores ---------------------------------------------------------------

  bool in_flight(int64_t gpu_gid) const { return in_flight_.contains(gpu_gid); }
  Ids in_flight_ids() const { return in_flight_.ids(); }
  int64_t num_in_flight() const { return in_flight_.size(); }

  // Pins GPU sources for the next store event; `finished` pairs (a finished
  // request's flush) go after the step's own selection.
  void stage_store(const Ids& gpu, const Ids& host, bool finished) {
    if (gpu.size() != host.size()) throw std::invalid_argument("store pair lengths differ");
    for (int64_t g : gpu) {
      if (in_flight_.contains(g)) throw std::logic_error("GPU block already being stored (X5)");
    }
    gpu_.touch(gpu);
    for (int64_t g : gpu) in_flight_.insert(g);
    Pairs& dst = finished ? staged_finished_ : staged_;
    dst.gpu.insert(dst.gpu.end(), gpu.begin(), gpu.end());
    dst.host.insert(dst.host.end(), host.begin(), host.end());
  }

  // One event for everything staged: (event, gpu, host); -1 when empty.
  std::tuple<int64_t, Ids, Ids> dispatch_stores() {
    Pairs p = std::move(staged_);
    staged_ = {};
    p.gpu.insert(p.gpu.end(), staged_finished_.gpu.begin(), staged_finished_.gpu.end());
    p.host.insert(p.host.end(), staged_finished_.host.begin(), staged_finished_.host.end());
    staged_finished_ = {};
    if (p.gpu.empty()) return {kNone, {}, {}};
    const int64_t ev = next_store_event_++;
    Store& s = stores_[ev];
    s.pairs = p;
    return {ev, std::move(p.gpu), std::move(p.host)};
  }

  // Sync preemption snapshot (S5d): the worker copies these before the step
  // touches any block, so the GPU sources are not pinned (they may be
  // reallocated at once); the host destinations stay held until release.
  void stage_snapshot(const Ids& gpu, const Ids& host) {
    if (gpu.size() != host.size()) throw std::invalid_argument("store pair lengths differ");
    staged_snapshots_.gpu.insert(staged_snapshots_.gpu.end(), gpu.begin(), gpu.end());
    staged_snapshots_.host.insert(staged_snapshots_.host.end(), host.begin(), host.end());
  }

  // One event for the staged snapshots: (event, gpu, host); -1 when empty.
  std::tuple<int64_t, Ids, Ids> dispatch_snapshots() {
    Pairs p = std::exchange(staged_snapshots_, {});
    if (p.gpu.empty()) return {kNone, {}, {}};
    const int64_t ev = next_store_event_++;
    Store& s = stores_[ev];
    s.pairs = p;
    s.gpu_pinned = false;
    return {ev, std::move(p.gpu), std::move(p.host)};
  }

  // Adds per-event completion counts; returns the live events that just
  // completed, in report order. Abandoned events are released here (X3).
  Ids report_stores(const std::vector<std::pair<int64_t, int32_t>>& counts) {
    Ids done;
    for (const auto& [ev, n] : counts) {
      auto it = stores_.find(ev);
      if (it == stores_.end()) continue;  // stale: from before a reset
      Store& s = it.value();
      if (s.complete) continue;  // already handed back
      s.reported += n;
      if (s.reported < world_size_) continue;
      if (s.abandoned) {
        Pairs p = std::move(s.pairs);
        const bool pinned = s.gpu_pinned;
        stores_.erase(it);
        release_store_pairs(p, pinned);
      } else {
        s.complete = true;
        done.push_back(ev);
      }
    }
    return done;
  }

  const Pairs& store_pairs(int64_t ev) const { return complete_store(ev).pairs; }

  // Releases a completed store after its keys were registered (X2, X4).
  void release_store(int64_t ev) {
    Store& s = complete_store(ev);
    Pairs p = std::move(s.pairs);
    const bool pinned = s.gpu_pinned;
    stores_.erase(ev);
    if (pinned) {
      for (int64_t g : p.gpu) in_flight_.erase(g);
    }
    release_store_pairs(p, pinned);
  }

  // ---- requests ---------------------------------------------------------------

  // The request left the scheduler: drop its hit pin, release an undispatched
  // load, and hold it while any of `blocks` (its stored-group GPU gids) is
  // being stored (X4). Returns whether it is held.
  bool finish(const std::string& req, const Ids& blocks) {
    release_hit(req);
    auto it = loads_.find(req);
    if (it != loads_.end() && it->second.event == kNone) load_done(req);
    if (in_flight_.empty()) return false;
    IdSet held;
    for (int64_t g : blocks) {
      if (in_flight_.contains(g)) held.insert(g);
    }
    if (held.empty()) return false;
    held_order_.push_back(req);
    held_[req] = std::move(held);
    return true;
  }

  std::vector<std::string> take_ready() { return std::exchange(ready_, {}); }

  // Host blocks of stores not yet complete: finished-request stores waiting
  // for dispatch plus dispatched (incl. abandoned) stores in flight.
  int64_t pending_store_blocks() const {
    int64_t n = static_cast<int64_t>(staged_finished_.host.size() +
                                     staged_snapshots_.host.size());
    for (const auto& kv : stores_) {
      if (!kv.second.complete) n += static_cast<int64_t>(kv.second.pairs.host.size());
    }
    return n;
  }

  bool has_pending_stores() const {
    return !staged_finished_.gpu.empty() || !staged_snapshots_.gpu.empty() ||
           !stores_.empty() || !ready_.empty();
  }

  bool has_abandoned() const {
    for (const auto& kv : stores_) {
      if (kv.second.abandoned) return true;
    }
    for (const auto& kv : loads_) {
      if (kv.second.event != kNone) return true;
    }
    return false;
  }

  // X3. Returns whether nothing abandoned is still outstanding.
  bool reset() {
    for (auto it = stores_.begin(); it != stores_.end(); ++it) it.value().abandoned = true;
    Pairs fin = std::move(staged_finished_);
    staged_finished_ = {};
    release_pairs(fin);
    host_.release(std::exchange(staged_snapshots_, {}).host);
    in_flight_.clear();
    const std::vector<std::string> order = load_order_;
    for (const std::string& r : order) {
      auto it = loads_.find(r);
      if (it != loads_.end() && it->second.event == kNone) load_done(r);
    }
    return !has_abandoned();
  }


 private:
  static constexpr int64_t kNone = -1;

  struct Load {
    Ids gpu, host;
    int64_t event = kNone;
  };
  struct Store {
    Pairs pairs;
    int32_t reported = 0;
    bool abandoned = false;
    bool complete = false;
    bool gpu_pinned = true;  // false: sync snapshot, host side held only
  };

  Store& complete_store(int64_t ev) {
    auto it = stores_.find(ev);
    if (it == stores_.end() || !it->second.complete) {
      throw std::logic_error("store event is not complete");
    }
    return it.value();
  }
  const Store& complete_store(int64_t ev) const {
    return const_cast<TransferTable*>(this)->complete_store(ev);
  }

  void release_store_pairs(const Pairs& p, bool gpu_pinned) {
    if (gpu_pinned) {
      release_pairs(p);
    } else {
      host_.release(p.host);
    }
  }

  // Host first, then GPU; then requests held on these GPU blocks (X4).
  void release_pairs(const Pairs& p) {
    host_.release(p.host);
    gpu_.release(p.gpu);
    unhold(p.gpu);
  }

  void unhold(const Ids& gpu) {
    if (held_.empty()) return;
    std::vector<std::string> keep;
    for (const std::string& r : held_order_) {
      auto it = held_.find(r);
      if (it == held_.end()) continue;
      auto& s = it.value();
      for (int64_t g : gpu) s.erase(g);
      if (s.empty()) {
        held_.erase(it);
        ready_.push_back(r);
      } else {
        keep.push_back(r);
      }
    }
    held_order_ = std::move(keep);
  }

  template <typename V, typename T>
  static void erase_value(V& v, const T& x) {
    auto it = std::find(v.begin(), v.end(), x);
    if (it != v.end()) v.erase(it);
  }

  Tier gpu_, host_;
  int32_t world_size_;

  tsl::robin_map<std::string, std::vector<Ids>> hits_;
  tsl::robin_map<std::string, Load> loads_;
  std::vector<std::string> load_order_;  // open order (dispatch order)
  std::vector<std::pair<int64_t, std::vector<std::string>>> load_events_;
  int64_t next_load_event_ = 0;

  Pairs staged_, staged_finished_, staged_snapshots_;
  tsl::robin_map<int64_t, Store> stores_;
  IdSet in_flight_;
  int64_t next_store_event_ = 0;

  tsl::robin_map<std::string, IdSet> held_;
  std::vector<std::string> held_order_;
  std::vector<std::string> ready_;
};

}  // namespace kvcore
