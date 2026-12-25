// Token ↔ page counts. Same integer as dest_map first-fresh.
// From: vllm/v1/core/kv_cache_pages.py  full_pages / need_pages
//
// full_pages(T, page) = T / page
//   Prefix-cache hits, first-fresh, STORE ready. Only *full* pages are
//   a hit / a store. Leftover tokens in the last page are not.
// need_pages(T, page) = ceil(T / page)
//   Cover T: allocate, coordinator FA trim, LOAD take. A partial last
//   page still occupies a dest slot. Do not reuse anonymous cdiv for
//   both integers.
//
// Python often writes `len(blocks) * block_size` with one block_size for
// every KV-cache group. Hybrid FA vs mamba pages (16 vs 1568) make that
// a dest[0] / first-fresh lie. T=32 → prefix 2 and 0, cover 2 and 1.

#pragma once

#include <cstdint>

#ifndef __CUDACC__
#define PAGE_HD inline
#else
#define PAGE_HD inline __host__ __device__
#endif

namespace pagemath {

// Python `a // b` for b>0 (floor). C++ `/` truncates toward zero.
PAGE_HD int64_t floor_div(int64_t a, int64_t b) {
  const int64_t q = a / b;
  const int64_t r = a % b;
  return (r != 0 && a < 0) ? q - 1 : q;
}

PAGE_HD int64_t full_pages(int64_t tokens, int64_t page) {
  return tokens / page;
}

// Unused/stale spec draft slots. Vocab 0 is a live token. Pad is -1
// (same sentinel as slot leftover and scheduler invalid spec).
PAGE_HD int64_t draft_pad() { return -1; }

PAGE_HD int64_t need_pages(int64_t tokens, int64_t page) {
  // tokens>=0, page>0: no signed-mod surprises. Avoid tokens+page-1 overflow.
  return tokens / page + (tokens % page != 0);
}

// How many free-list pages this request will consume this step.
// need = cover(T). Running: max(need - have, 0).
// Waiting: max(need - max(skip_pages, have+computed), 0)
//   + CoW if the local hit ends mid-page
//   + prefix-hit pages still on the free list (touch will take them).
// skip_pages is full_pages(skip_tokens): leftover skip is not a skipped page.
// evictable_count is already the sliced prefix-hit free-list count.
PAGE_HD int64_t pages_to_allocate(int64_t tokens, int64_t page, int64_t have,
                                  int64_t skip_tokens, int64_t n_computed,
                                  int64_t evictable_count, int64_t partial_hit,
                                  int64_t running, int64_t admission_cap,
                                  int64_t recyclable = 0) {
  // The admission cap binds only the additional free-pool demand, *after*
  // held/hit/skip/evictable pages are accounted for: capping `need` first
  // would erase the reservation after a long prefix hit (#1699).
  // `recyclable` (trailing blocks held exclusively by this request,
  // ref == 1) refills the free pool as the window slides, so the
  // effective cap drops by them; shared blocks do not count.
  const int64_t need = need_pages(tokens, page);
  int64_t additional;
  if (running) {
    const int64_t n = need - have;
    additional = n > 0 ? n : 0;
  } else {
    const int64_t skip_blocks = full_pages(skip_tokens, page);
    const int64_t local = n_computed + have;
    const int64_t held = skip_blocks > local ? skip_blocks : local;
    int64_t neu = need - held;
    if (neu < 0) {
      neu = 0;
    }
    if (partial_hit) {
      neu += 1;
    }
    if (evictable_count < 0) {
      evictable_count = 0;
    }
    additional = neu + evictable_count;
  }
  if (admission_cap <= 0) {
    return additional;
  }
  int64_t eff_cap = admission_cap - recyclable;
  if (eff_cap < 0) {
    eff_cap = 0;
  }
  return additional < eff_cap ? additional : eff_cap;
}

// Mamba-align does not occupy cover(T) GPU pages. It occupies a handful
// of live state pages: 1 running + optional CoW + optional checkpoint
// + speculative scratch on first alloc (vLLM #59759: not again in checkpoint steps).
// Admission is min(cover-style overestimate, that cap) plus prefix-hit
// pages still on the free list. Do not fold into pages_to_allocate.
PAGE_HD int64_t mamba_align_pages_to_allocate(
    int64_t tokens, int64_t page, int64_t have, int64_t n_computed,
    int64_t spec_blocks, int64_t partial_hit, int64_t checkpoint_block,
    int64_t blocks_allocated, int64_t evictable_count) {
  int64_t neu = need_pages(tokens, page) + spec_blocks - n_computed - have;
  // Already holding enough (spec length shrank): 0 new pages, never a
  // negative that eats the evictable count or trips can_allocate_pages.
  if (neu < 0) {
    neu = 0;
  }
  if (partial_hit) {
    neu += 1;
  }
  if (neu > 0) {
    int64_t cap = 1 + partial_hit + checkpoint_block;
    if (!blocks_allocated) {
      cap += spec_blocks;
    }
    if (neu > cap) {
      neu = cap;
    }
  }
  if (evictable_count < 0) {
    evictable_count = 0;
  }
  return neu + evictable_count;
}

// Waiting/preempted may join a non-empty batch only with watermark
// headroom. Running skips watermark so they can finish. reserved is
// in-flight prefill holdback. Skipping watermark is #39734-class
// (admit until empty, then preempt forever).
PAGE_HD int64_t can_allocate_pages(int64_t free, int64_t need,
                                   int64_t watermark, int64_t reserved) {
  return (free - reserved) >= (need + watermark) ? 1 : 0;
}

// R-SWA gap is a cover/prefix mix. first is the first block fully after
// the prompt (need_pages). last exclusive is full_pages of the decode
// window start. Using prefix for first frees the partial prompt page.
// Using cover for last frees a page still in the window.
PAGE_HD void rswa_gap_blocks(int64_t prompt, int64_t processed, int64_t window,
                             int64_t page, int64_t* first, int64_t* last) {
  *first = need_pages(prompt, page);
  const int64_t decode_start = processed - window;
  const int64_t window_start = prompt > decode_start ? prompt : decode_start;
  *last = full_pages(window_start, page);
}

// Extra KV pages a spec decode step needs after an async load.
// Original: 0 if no spec, else cdiv(1 + spec + lookahead, page).
// The +1 is the sampled token. Skipping it means the request cannot
// run after the async load if we are out of kv blocks.
PAGE_HD int64_t spec_step_pages(int64_t spec_tokens, int64_t lookahead,
                                int64_t page) {
  if (spec_tokens == 0) {
    return 0;
  }
  return need_pages(1 + spec_tokens + lookahead, page);
}

}  // namespace pagemath
