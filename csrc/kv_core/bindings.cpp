// nanobind bindings for the tetnic C++ KV core: vllm._kv_core_C.
// Design: progress-reports/2026-09-25-kv-core-cpp-design.md (§9.1: nanobind
// measured at ~86 ns per call vs ~382 ns pybind11 and tens of µs torch ops).
//
// Conventions
//   * Block ids cross as Python ints / lists of ints.
//   * Prefix keys cross as (bytes digest, int group); removed/evicted keys come
//     back as a list of (bytes, group) tuples only when the caller asks
//     (collect=True), so the common path builds no Python objects.
//   * C++ exceptions map to Python ValueError / IndexError / RuntimeError.
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "block_pool_core.h"
#include "hit_walk.h"
#include "page_calls.h"
#include "req_tables.h"
#include "hybrid_lookup.h"
#include "transfers.h"

namespace nb = nanobind;
using kvcore::BlockPoolCore;
using kvcore::PrefixKey;

namespace {

PrefixKey to_key(const nb::bytes& digest, int32_t group) {
  return PrefixKey::make(digest.c_str(), digest.size(), group);
}

// Hit walks take the prompt's block hashes joined into one bytes object
// (b"".join(hashes)) plus the per-hash length: one buffer, no per-hash
// objects. Returns (rows of block ids, hit tokens).
kvcore::HitWalker walker(const BlockPoolCore& p, const nb::bytes& hashes,
                         int64_t hlen, const std::vector<int32_t>& groups) {
  if (hlen <= 0 || static_cast<int64_t>(hashes.size()) % hlen != 0) {
    throw std::invalid_argument("hashes length is not a multiple of hlen");
  }
  const kvcore::HashSpan span{reinterpret_cast<const uint8_t*>(hashes.c_str()),
                              static_cast<int64_t>(hashes.size()) / hlen, hlen};
  return kvcore::HitWalker(p.index(), span, groups);
}

nb::tuple to_py(const kvcore::WalkResult& r, size_t n_groups) {
  nb::list rows;
  for (int64_t i = 0; i < r.rows; ++i) {
    nb::list row;
    for (size_t g = 0; g < n_groups; ++g) row.append(r.ids[i * n_groups + g]);
    rows.append(row);
  }
  return nb::make_tuple(rows, r.hit_tokens);
}

nb::list to_py(const std::vector<PrefixKey>& keys) {
  nb::list out;
  for (const PrefixKey& k : keys) {
    out.append(nb::make_tuple(
        nb::bytes(reinterpret_cast<const char*>(k.bytes.data()), k.len), k.group));
  }
  return out;
}

}  // namespace

NB_MODULE(_kv_core_C, m) {
  m.doc() = "tetnic C++ KV core (block pool, free/LRU list, prefix index)";

  nb::class_<BlockPoolCore>(m, "BlockPoolCore")
      .def(nb::init<int32_t, bool>(), nb::arg("num_blocks"),
           nb::arg("enable_caching"))
      .def_prop_ro("num_blocks", &BlockPoolCore::num_blocks)
      .def_prop_ro("num_free", &BlockPoolCore::num_free)
      .def("usage", &BlockPoolCore::usage)
      .def("ref", &BlockPoolCore::ref, nb::arg("block"))
      .def("free_ids", &BlockPoolCore::free_ids)
      .def("ids_after", &BlockPoolCore::ids_after, nb::arg("cursor"), nb::arg("limit"))
      // allocation / refcount
      .def(
          "get_new_blocks",
          [](BlockPoolCore& p, int32_t n, bool collect) {
            std::vector<PrefixKey> evicted;
            auto ids = p.get_new_blocks(n, collect ? &evicted : nullptr);
            return nb::make_tuple(ids, collect ? to_py(evicted) : nb::list());
          },
          nb::arg("n"), nb::arg("collect") = false,
          "Pop n blocks (ref=1), evicting their keys. Returns (ids, evicted keys).")
      .def("touch", &BlockPoolCore::touch, nb::arg("blocks"))
      .def("retain", &BlockPoolCore::retain, nb::arg("blocks"))
      .def("free_blocks", &BlockPoolCore::free_blocks, nb::arg("blocks"),
           nb::arg("evict_first") = false,
           "Drop one ref each (eviction order); returns ids that reached 0.")
      .def("unpin_blocks", &BlockPoolCore::unpin_blocks, nb::arg("blocks"))
      .def("deprioritize", &BlockPoolCore::deprioritize, nb::arg("blocks"),
           "Move free blocks to just before the cached region (upstream #71032).")
      // soft pin (S4b)
      .def_prop_ro("num_soft_pinned", &BlockPoolCore::num_soft_pinned)
      .def("pin_until", &BlockPoolCore::pin_until, nb::arg("block"))
      .def("set_soft_pins", &BlockPoolCore::set_soft_pins, nb::arg("blocks"),
           nb::arg("until"))
      .def("expire_soft_pins", &BlockPoolCore::expire_soft_pins, nb::arg("now"))
      // prefix cache
      .def(
          "get_one",
          [](const BlockPoolCore& p, const nb::bytes& h, int32_t g) {
            return p.index().get_one(to_key(h, g));
          },
          nb::arg("digest"), nb::arg("group"))
      .def(
          "contains",
          [](const BlockPoolCore& p, const nb::bytes& h, int32_t g, int32_t b) {
            return p.index().contains(to_key(h, g), b);
          },
          nb::arg("digest"), nb::arg("group"), nb::arg("block"))
      .def(
          "insert_key",
          [](BlockPoolCore& p, const nb::bytes& h, int32_t g, int32_t b,
             int64_t num_tokens) {
            return p.index().insert(to_key(h, g), b, num_tokens);
          },
          nb::arg("digest"), nb::arg("group"), nb::arg("block"),
          nb::arg("num_tokens"))
      .def(
          "remove_keys",
          [](BlockPoolCore& p, int32_t b, bool collect) {
            std::vector<PrefixKey> removed;
            p.evict_keys(b, collect ? &removed : nullptr);
            return collect ? to_py(removed) : nb::list();
          },
          nb::arg("block"), nb::arg("collect") = false)
      .def(
          "remove_entry",
          [](BlockPoolCore& p, const nb::bytes& h, int32_t g, int32_t b) {
            return p.index().remove_entry(to_key(h, g), b);
          },
          nb::arg("digest"), nb::arg("group"), nb::arg("block"))
      .def(
          "keys_of",
          [](const BlockPoolCore& p, int32_t b) { return to_py(p.index().keys_of(b)); },
          nb::arg("block"))
      .def(
          "has_key",
          [](const BlockPoolCore& p, int32_t b) { return p.index().has_key(b); },
          nb::arg("block"))
      .def(
          "primary_tokens",
          [](const BlockPoolCore& p, int32_t b) { return p.index().primary_tokens(b); },
          nb::arg("block"))
      .def_prop_ro("num_keys",
                   [](const BlockPoolCore& p) { return p.index().num_keys(); })
      .def("reset_prefix_cache", &BlockPoolCore::reset_prefix_cache)
      // hit walks (hit_walk.h)
      .def(
          "longest_fa",
          [](const BlockPoolCore& p, const nb::bytes& hashes, int64_t hlen,
             const std::vector<int32_t>& groups, int64_t page, int64_t alignment,
             int64_t max_tokens, bool eagle_drop) {
            return to_py(walker(p, hashes, hlen, groups)
                             .longest_fa(page, alignment, max_tokens, eagle_drop),
                         groups.size());
          },
          nb::arg("hashes"), nb::arg("hlen"), nb::arg("groups"), nb::arg("page"),
          nb::arg("alignment"), nb::arg("max_tokens"), nb::arg("eagle_drop") = false)
      .def(
          "longest_mamba",
          [](const BlockPoolCore& p, const nb::bytes& hashes, int64_t hlen,
             const std::vector<int32_t>& groups, int64_t page, int64_t alignment,
             int64_t max_tokens, int64_t stride) {
            return to_py(walker(p, hashes, hlen, groups)
                             .longest_mamba(page, alignment, max_tokens, stride),
                         groups.size());
          },
          nb::arg("hashes"), nb::arg("hlen"), nb::arg("groups"), nb::arg("page"),
          nb::arg("alignment"), nb::arg("max_tokens"), nb::arg("stride") = 0)
      .def(
          "longest_swa",
          [](const BlockPoolCore& p, const nb::bytes& hashes, int64_t hlen,
             const std::vector<int32_t>& groups, int64_t page, int64_t alignment,
             int64_t max_tokens, int64_t window, bool eagle_drop,
             int64_t extra_retained) {
            return to_py(walker(p, hashes, hlen, groups)
                             .longest_swa(page, alignment, max_tokens, window,
                                          extra_retained, eagle_drop),
                         groups.size());
          },
          nb::arg("hashes"), nb::arg("hlen"), nb::arg("groups"), nb::arg("page"),
          nb::arg("alignment"), nb::arg("max_tokens"), nb::arg("window"),
          nb::arg("eagle_drop") = false, nb::arg("extra_retained") = 0);

  // Per-request block tables (req_tables.h). Pools are the BlockPoolCore
  // objects of each group; the Python owner keeps them alive.
  nb::class_<kvcore::RequestTables>(m, "RequestTables")
      .def(
          "__init__",
          [](kvcore::RequestTables* self, const std::vector<int>& kinds,
             const std::vector<int64_t>& pages, const std::vector<int64_t>& windows,
             const std::vector<int64_t>& extra_retained,
             const std::vector<int64_t>& spec_blocks,
             const std::vector<BlockPoolCore*>& pools) {
            const size_t n = kinds.size();
            if (pages.size() != n || windows.size() != n ||
                extra_retained.size() != n || spec_blocks.size() != n ||
                pools.size() != n) {
              throw std::invalid_argument("per-group argument lengths differ");
            }
            std::vector<kvcore::GroupSpec> groups(n);
            for (size_t g = 0; g < n; ++g) {
              if (kinds[g] < 0 || kinds[g] > 2) {
                throw std::invalid_argument("unknown group kind");
              }
              groups[g] = {static_cast<kvcore::GroupKind>(kinds[g]), pages[g],
                           windows[g], extra_retained[g], spec_blocks[g], pools[g]};
            }
            new (self) kvcore::RequestTables(std::move(groups));
          },
          nb::arg("kinds"), nb::arg("pages"), nb::arg("windows"),
          nb::arg("extra_retained"), nb::arg("spec_blocks"), nb::arg("pools"))
      .def_prop_ro("num_groups", &kvcore::RequestTables::num_groups)
      .def("open", &kvcore::RequestTables::open)
      .def("close", &kvcore::RequestTables::close, nb::arg("h"))
      .def("ids", &kvcore::RequestTables::ids, nb::arg("h"), nb::arg("g"))
      .def("present", &kvcore::RequestTables::present, nb::arg("h"), nb::arg("g"))
      .def("num_cached", &kvcore::RequestTables::num_cached, nb::arg("h"), nb::arg("g"))
      .def("num_present", &kvcore::RequestTables::num_present, nb::arg("g"))
      .def("has_partial", &kvcore::RequestTables::has_partial, nb::arg("h"), nb::arg("g"))
      .def("allocated", &kvcore::RequestTables::allocated, nb::arg("h"), nb::arg("g"))
      .def("last_state_idx", &kvcore::RequestTables::last_state_idx, nb::arg("h"),
           nb::arg("g"))
      .def("num_retired", &kvcore::RequestTables::num_retired, nb::arg("h"),
           nb::arg("g"))
      .def("skipped_tokens", &kvcore::RequestTables::skipped_tokens, nb::arg("g"),
           nb::arg("computed"))
      .def("partial", &kvcore::RequestTables::partial, nb::arg("h"), nb::arg("g"))
      .def("ensure", &kvcore::RequestTables::ensure, nb::arg("h"), nb::arg("g"))
      .def("set_num_cached", &kvcore::RequestTables::set_num_cached, nb::arg("h"),
           nb::arg("g"), nb::arg("n"))
      .def("set_partial", &kvcore::RequestTables::set_partial, nb::arg("h"),
           nb::arg("g"), nb::arg("idx"))
      .def("need", &kvcore::RequestTables::need, nb::arg("h"), nb::arg("g"),
           nb::arg("tokens"), nb::arg("hits"), nb::arg("total_computed"),
           nb::arg("local_computed"), nb::arg("main_tokens"), nb::arg("cap"))
      .def("add_hits", &kvcore::RequestTables::add_hits, nb::arg("h"), nb::arg("g"),
           nb::arg("hits"), nb::arg("local_computed"), nb::arg("external_computed"))
      .def(
          "allocate",
          [](kvcore::RequestTables& t, int32_t h, int32_t g, int64_t tokens,
             int64_t main_tokens, bool collect) {
            kvcore::AllocResult r = t.allocate(h, g, tokens, main_tokens, collect);
            return nb::make_tuple(r.returned, r.fresh, r.cow_src, r.cow_dst,
                                  r.move_keys, collect ? to_py(r.evicted) : nb::list());
          },
          nb::arg("h"), nb::arg("g"), nb::arg("tokens"), nb::arg("main_tokens"),
          nb::arg("collect") = false,
          "Returns (returned ids, fresh ids, cow src, cow dst, move keys, evicted).")
      .def(
          "add_external",
          [](kvcore::RequestTables& t, int32_t h, int32_t g, int64_t local,
             int64_t external, bool collect) {
            kvcore::AllocResult r = t.add_external(h, g, local, external, collect);
            return nb::make_tuple(r.fresh, collect ? to_py(r.evicted) : nb::list());
          },
          nb::arg("h"), nb::arg("g"), nb::arg("local_computed"),
          nb::arg("external_computed"), nb::arg("collect") = false,
          "Returns (fresh ids, evicted keys).")
      .def("remove_skipped", &kvcore::RequestTables::remove_skipped, nb::arg("h"),
           nb::arg("g"), nb::arg("processed"), nb::arg("resume_end") = 0,
           nb::arg("prompt_end") = 0)
      .def("skip_quiet", &kvcore::RequestTables::skip_quiet, nb::arg("h"),
           nb::arg("processed"))
      .def("quiet", &kvcore::RequestTables::quiet, nb::arg("h"), nb::arg("processed"),
           nb::arg("computed"), nb::arg("tokens"), nb::arg("main_tokens"),
           nb::arg("cache_tokens"))
      .def("pop", &kvcore::RequestTables::pop, nb::arg("h"), nb::arg("g"),
           nb::arg("resume_end") = 0, nb::arg("prompt_end") = 0,
           nb::arg("finished") = true)
      .def("pop_chain", &kvcore::RequestTables::pop_chain, nb::arg("h"),
           nb::arg("resume_end") = 0, nb::arg("prompt_end") = 0,
           nb::arg("finished") = true)
      .def("common_prefix_blocks", &kvcore::RequestTables::common_prefix_blocks,
           nb::arg("h"), nb::arg("g"));

  // Hybrid prefix lookup (hybrid_lookup.h): the coordinator's fixed point
  // over one pool per attention group. Hashes cross as one joined buffer of
  // hash units (b"".join(request.block_hashes)).
  nb::class_<kvcore::HybridLookup>(m, "HybridLookup")
      .def(
          "__init__",
          [](kvcore::HybridLookup* self, const std::vector<int>& kinds,
             const std::vector<int64_t>& pages, const std::vector<int64_t>& windows,
             const std::vector<int64_t>& extra_retained,
             const std::vector<bool>& use_eagle, const std::vector<bool>& retains,
             const std::vector<std::vector<int32_t>>& group_ids,
             const std::vector<BlockPoolCore*>& pools, int32_t num_kv_groups,
             int64_t hash_unit, int64_t alignment, bool partial_hash_hits) {
            const size_t n = kinds.size();
            if (pages.size() != n || windows.size() != n ||
                extra_retained.size() != n || use_eagle.size() != n ||
                retains.size() != n || group_ids.size() != n || pools.size() != n) {
              throw std::invalid_argument("per-group argument lengths differ");
            }
            std::vector<kvcore::LookupGroup> groups(n);
            for (size_t i = 0; i < n; ++i) {
              if (kinds[i] < 0 || kinds[i] > 2) {
                throw std::invalid_argument("unknown group kind");
              }
              groups[i] = {static_cast<kvcore::GroupKind>(kinds[i]), pages[i],
                           windows[i], extra_retained[i], use_eagle[i], retains[i],
                           group_ids[i], pools[i]};
            }
            new (self) kvcore::HybridLookup(std::move(groups), num_kv_groups,
                                            hash_unit, alignment, partial_hash_hits);
          },
          nb::arg("kinds"), nb::arg("pages"), nb::arg("windows"),
          nb::arg("extra_retained"),
          nb::arg("use_eagle"), nb::arg("retains_longer_hit"), nb::arg("group_ids"),
          nb::arg("pools"), nb::arg("num_kv_groups"), nb::arg("hash_unit"),
          nb::arg("alignment"), nb::arg("partial_hash_hits"))
      .def(
          "find",
          [](const kvcore::HybridLookup& l, const nb::bytes& units, int64_t hlen,
             int64_t max_tokens, bool per_group) {
            if (hlen <= 0 || static_cast<int64_t>(units.size()) % hlen != 0) {
              throw std::invalid_argument("hashes length is not a multiple of hlen");
            }
            const auto* data = reinterpret_cast<const uint8_t*>(units.c_str());
            const int64_t n = static_cast<int64_t>(units.size()) / hlen;
            kvcore::LookupResult r = per_group ? l.find_per_group(data, n, hlen, max_tokens)
                                               : l.find(data, n, hlen, max_tokens);
            return nb::make_tuple(r.blocks, r.hit_by_group, r.hit_tokens,
                                  r.uncached_prefix_tokens);
          },
          nb::arg("units"), nb::arg("hlen"), nb::arg("max_tokens"),
          nb::arg("per_group") = false,
          "Returns (blocks per KV group, hit per KV group, hit tokens, uncached "
          "common-prefix tokens).");

  // Scheduler page math (page_calls.h): same integers as the torch ops in
  // _kv_cache_pages_C, ~100x cheaper per call. Evictable flags cross as a
  // list of 0/1 ints.
  m.def("pages_to_allocate", &kvcore::pages_to_allocate, nb::arg("tokens"),
        nb::arg("page"), nb::arg("have"), nb::arg("skip_tokens"),
        nb::arg("evictable"), nb::arg("partial_hit"), nb::arg("running"),
        nb::arg("admission_cap") = 0, nb::arg("recyclable") = 0);
  m.def("mamba_align_pages_to_allocate", &kvcore::mamba_align_pages_to_allocate,
        nb::arg("tokens"), nb::arg("page"), nb::arg("have"),
        nb::arg("spec_blocks"), nb::arg("evictable"), nb::arg("partial_hit"),
        nb::arg("checkpoint_block"), nb::arg("blocks_allocated"));
  m.def("can_allocate_pages", &kvcore::can_allocate_pages, nb::arg("free"),
        nb::arg("need"), nb::arg("watermark") = 0, nb::arg("reserved") = 0);
  m.def("spec_step_pages", &kvcore::spec_step_pages, nb::arg("spec_tokens"),
        nb::arg("lookahead"), nb::arg("page"));

  // Host-tier transfer table (transfers.h). Pools are the BlockPoolCore of
  // each backing, in backing order; the Python owner keeps them alive.
  using kvcore::TransferTable;
  nb::class_<TransferTable>(m, "TransferTable")
      .def(
          "__init__",
          [](TransferTable* self, const std::vector<BlockPoolCore*>& gpu,
             const std::vector<BlockPoolCore*>& host, int32_t world_size) {
            new (self) TransferTable(kvcore::Tier(gpu), kvcore::Tier(host), world_size);
          },
          nb::arg("gpu_pools"), nb::arg("host_pools"), nb::arg("world_size"))
      .def("pin_hit", &TransferTable::pin_hit, nb::arg("req"), nb::arg("host_by_group"))
      .def("release_hit", &TransferTable::release_hit, nb::arg("req"))
      .def("open_load", &TransferTable::open_load, nb::arg("req"), nb::arg("gpu"),
           nb::arg("host"))
      .def("dispatch_loads", &TransferTable::dispatch_loads)
      .def("load_events", &TransferTable::load_events)
      .def("has_load", &TransferTable::has_load, nb::arg("req"))
      .def("load_done", &TransferTable::load_done, nb::arg("req"))
      .def("pending_store_blocks", &TransferTable::pending_store_blocks)
      .def("in_flight", &TransferTable::in_flight, nb::arg("gpu_gid"))
      .def("in_flight_ids", &TransferTable::in_flight_ids)
      .def_prop_ro("num_in_flight", &TransferTable::num_in_flight)
      .def("stage_store", &TransferTable::stage_store, nb::arg("gpu"), nb::arg("host"),
           nb::arg("finished"))
      .def("dispatch_stores", &TransferTable::dispatch_stores)
      .def("stage_snapshot", &TransferTable::stage_snapshot, nb::arg("gpu"),
           nb::arg("host"))
      .def("dispatch_snapshots", &TransferTable::dispatch_snapshots)
      .def("report_stores", &TransferTable::report_stores, nb::arg("counts"))
      .def(
          "store_pairs",
          [](const TransferTable& t, int64_t ev) {
            const auto& p = t.store_pairs(ev);
            return std::make_pair(p.gpu, p.host);
          },
          nb::arg("event"))
      .def("release_store", &TransferTable::release_store, nb::arg("event"))
      .def("finish", &TransferTable::finish, nb::arg("req"), nb::arg("blocks"))
      .def("take_ready", &TransferTable::take_ready)
      .def("has_pending_stores", &TransferTable::has_pending_stores)
      .def("reset", &TransferTable::reset);

  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const std::out_of_range& e) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } catch (const std::invalid_argument& e) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::logic_error& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
  });
}
