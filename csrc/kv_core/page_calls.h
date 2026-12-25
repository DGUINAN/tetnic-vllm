// Scheduler page math with argument checks, for the per-step calls the KV
// managers make (how many pages a request takes this step, may it join the
// batch). Host-only, no torch. Part of the tetnic C++ KV core (design:
// progress-reports/2026-09-25-kv-core-cpp-design.md, stage S2).
//
// From: csrc/kv_offload/kv_cache_pages.cpp  pages_to_allocate_op,
//       mamba_align_pages_to_allocate_op, can_allocate_pages_op,
//       spec_step_pages (the torch-op entry points), and their Python
//       oracles in vllm/v1/core/kv_cache_pages.py / sched/mamba_prefill.py.
//
// Intent: the integers are page_math.h's (one implementation, ledger T6/T7
// "page math in one place"); this file only validates arguments the way the
// oracles do and reads the prefix-hit evictable flags without building a
// tensor. The torch ops cost ~20 µs per call (dispatcher + one uint8 tensor
// per call); through nanobind these are ~0.2 µs, and the hybrid scheduler
// makes ~5 of them per request per step.
//
// Every function throws std::invalid_argument (→ Python ValueError) where the
// Python oracle raises ValueError.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "page_math.h"

namespace kvcore {

namespace detail {

inline void require(bool ok, const char* msg) {
  if (!ok) throw std::invalid_argument(msg);
}

// Sum of 0/1 flags from `from` on; rejects any other value.
inline int64_t count_flags(const std::vector<uint8_t>& flags, int64_t from) {
  int64_t n = 0;
  for (size_t i = 0; i < flags.size(); ++i) {
    require(flags[i] <= 1, "evictable flags must be 0 or 1");
    if (static_cast<int64_t>(i) >= from) n += flags[i];
  }
  return n;
}

}  // namespace detail

// Free-list pages this request consumes this step (pagemath::pages_to_allocate):
// cover(tokens) minus pages held or skipped by the window, plus one CoW for a
// mid-page local hit, plus prefix-hit pages still on the free list that are
// not skipped. Running requests have no new prefix hits.
inline int64_t pages_to_allocate(int64_t tokens, int64_t page, int64_t have,
                                 int64_t skip_tokens,
                                 const std::vector<uint8_t>& evictable,
                                 bool partial_hit, bool running,
                                 int64_t admission_cap, int64_t recyclable = 0) {
  detail::require(page > 0, "page length must be > 0");
  detail::require(tokens >= 0 && have >= 0 && skip_tokens >= 0,
                  "tokens/have/skip_tokens must be >= 0");
  detail::require(admission_cap >= 0, "admission_cap must be >= 0");
  detail::require(recyclable >= 0, "recyclable must be >= 0");
  detail::require(!running || (evictable.empty() && !partial_hit),
                  "running request cannot have prefix-hit blocks");
  int64_t skipped_new = pagemath::full_pages(skip_tokens, page) - have;
  if (skipped_new < 0) skipped_new = 0;
  const int64_t evictable_count = detail::count_flags(evictable, skipped_new);
  return pagemath::pages_to_allocate(
      tokens, page, have, skip_tokens, static_cast<int64_t>(evictable.size()),
      evictable_count, partial_hit, running, admission_cap, recyclable);
}

// Mamba "align" free-list drain this step (pagemath::mamba_align_pages_to_allocate):
// cover-style estimate capped at 1 running state + CoW + checkpoint (+ spec
// scratch on first allocation or with a checkpoint), plus every prefix-hit
// page still on the free list.
inline int64_t mamba_align_pages_to_allocate(
    int64_t tokens, int64_t page, int64_t have, int64_t spec_blocks,
    const std::vector<uint8_t>& evictable, bool partial_hit,
    bool checkpoint_block, bool blocks_allocated) {
  detail::require(page > 0, "page length must be > 0");
  detail::require(tokens >= 0 && have >= 0 && spec_blocks >= 0,
                  "tokens/have/spec_blocks must be >= 0");
  const int64_t evictable_count = detail::count_flags(evictable, 0);
  return pagemath::mamba_align_pages_to_allocate(
      tokens, page, have, static_cast<int64_t>(evictable.size()), spec_blocks,
      partial_hit, checkpoint_block, blocks_allocated, evictable_count);
}

// May `need` pages be taken with `free` free, keeping `watermark` spare and
// `reserved` held back for in-flight prefill (pagemath::can_allocate_pages).
inline bool can_allocate_pages(int64_t free, int64_t need, int64_t watermark,
                               int64_t reserved) {
  detail::require(free >= 0 && need >= 0 && watermark >= 0 && reserved >= 0,
                  "can_allocate_pages counts must be >= 0");
  return pagemath::can_allocate_pages(free, need, watermark, reserved) != 0;
}

// Pages one spec-decode step needs after an async load (sampled token +
// drafts + lookahead); 0 without spec decode, without looking at `page`.
inline int64_t spec_step_pages(int64_t spec_tokens, int64_t lookahead,
                               int64_t page) {
  detail::require(spec_tokens >= 0 && lookahead >= 0,
                  "spec_step_pages counts must be >= 0");
  if (spec_tokens == 0) return 0;
  detail::require(page > 0, "page length must be > 0");
  return pagemath::spec_step_pages(spec_tokens, lookahead, page);
}

}  // namespace kvcore
