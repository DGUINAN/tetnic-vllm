// Per-group page counts for prefix-hit clip / covering take / allocate.
// From: vllm/v1/core/kv_cache_pages.py  full_pages / need_pages
//       vllm/v1/core/sched/token_clip.py  clip_scheduled_tokens / draft_pad
//
// Two integers, not one cdiv:
//   full_pages(T, page) = T / page
//     Prefix-cache hit / first-fresh / STORE ready. Leftover tokens in
//     the last page are not a hit and not a store.
//   need_pages(T, page) = ceil(T / page)
//     Cover T (allocate, coordinator FA trim, LOAD take). A partial last
//     page still occupies a dest slot.
//
// Hybrid FA=16 / mamba=1568: T=32 → prefix 2 and 0, cover 2 and 1.
// Python used cdiv for both, or asserted T % page == 0 for every group.
//
// FA (allow_short=0): must have the pages; null id 0 is not a hit.
// Mamba/scratch (allow_short=1): may be short; null pads are structure
// (keep them; dest_map already skips DMA of null).
//
// Gift to vLLM. Sidecar vllm_kv_cache (not _C_cache_ops).

#include "page_math.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {

void check_cpu_i64(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_cpu_i32(const at::Tensor& t, const char* name, int64_t dim) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
  TORCH_CHECK(t.dim() == dim, name, " rank must be ", dim);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_cpu_u8(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kByte, name, " must be uint8");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// From: vllm/v1/core/kv_cache_utils.py  _plan_page_class_pools
//       (oracle: kv_cache_pages.plan_page_class_pools_python)
// KV seat 2026-09-24. Groups with the same native page overlay one pool
// (FA + GDN at 1,687,552 B); the 2x fp16 draft keeps its own. Bounded
// classes (seat >= 0) get max(needed, seats * seat); growing classes
// (seat == -1) split the rest by one max-len request's bytes, leftover
// whole blocks to the fattest. Every pool keeps one max-len request and the
// excess is returned, never hidden (old N_g = C * needed_g put 4.91 GiB on a
// 4.31 GiB budget and pinned every slab to one request).
int64_t mul_checked(int64_t a, int64_t b) {
  int64_t out = 0;
  TORCH_CHECK(!__builtin_mul_overflow(a, b, &out), "pool plan overflow ", a,
              " * ", b);
  return out;
}

int64_t add_checked(int64_t a, int64_t b) {
  int64_t out = 0;
  TORCH_CHECK(!__builtin_add_overflow(a, b, &out), "pool plan overflow ", a,
              " + ", b);
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t>
plan_page_class_pools_op(const at::Tensor& class_key,
                         const at::Tensor& group_bytes,
                         const at::Tensor& needed, const at::Tensor& seat,
                         int64_t seats, int64_t available) {
  check_cpu_i64(class_key, "class_key");
  check_cpu_i64(group_bytes, "group_bytes");
  check_cpu_i64(needed, "needed");
  check_cpu_i64(seat, "seat");
  const int64_t g = class_key.size(0);
  TORCH_CHECK(g >= 1, "need at least one group");
  TORCH_CHECK(group_bytes.size(0) == g && needed.size(0) == g &&
                  seat.size(0) == g,
              "group vectors must be the same length");
  TORCH_CHECK(seats >= 1, "seats must be >= 1, got ", seats);
  const int64_t* key = class_key.const_data_ptr<int64_t>();
  const int64_t* gb = group_bytes.const_data_ptr<int64_t>();
  const int64_t* nd = needed.const_data_ptr<int64_t>();
  const int64_t* st = seat.const_data_ptr<int64_t>();

  at::Tensor backings = at::empty({g}, class_key.options());
  int64_t* bk = backings.data_ptr<int64_t>();
  std::vector<int64_t> keys;
  for (int64_t i = 0; i < g; ++i) {
    TORCH_CHECK(gb[i] >= 0 && nd[i] >= 0 && st[i] >= -1,
                "group bytes >= 0, needed >= 0, seat >= -1 (group ", i, ")");
    auto it = std::find(keys.begin(), keys.end(), key[i]);
    bk[i] = it - keys.begin();
    if (it == keys.end()) {
      keys.push_back(key[i]);
    }
  }
  const int64_t n = static_cast<int64_t>(keys.size());
  std::vector<int64_t> bytes_b(n, 0), needed_b(n, 0), seat_b(n, 0);
  for (int64_t i = 0; i < g; ++i) {
    const int64_t b = bk[i];
    bytes_b[b] = std::max(bytes_b[b], gb[i]);
    needed_b[b] = add_checked(needed_b[b], nd[i]);
    seat_b[b] = (st[i] < 0 || seat_b[b] < 0) ? -1 : add_checked(seat_b[b], st[i]);
  }
  auto fattest = [&](const std::vector<int64_t>& cands) {
    int64_t best = cands[0];
    for (size_t j = 1; j < cands.size(); ++j) {
      const int64_t b = cands[j];
      if (mul_checked(needed_b[b], bytes_b[b]) >
          mul_checked(needed_b[best], bytes_b[best])) {
        best = b;
      }
    }
    return best;
  };

  std::vector<int64_t> num_b(n, 0);
  std::vector<int64_t> growing;
  for (int64_t b = 0; b < n; ++b) {
    if (seat_b[b] < 0) {
      growing.push_back(b);
    } else {
      num_b[b] = std::max(needed_b[b], mul_checked(seats, seat_b[b]));
    }
  }
  if (growing.empty()) {
    std::vector<int64_t> all(n);
    for (int64_t b = 0; b < n; ++b) all[b] = b;
    growing.push_back(fattest(all));
  }
  auto is_growing = [&](int64_t b) {
    return std::find(growing.begin(), growing.end(), b) != growing.end();
  };
  int64_t rest = available;
  int64_t cost = 0;
  for (int64_t b = 0; b < n; ++b) {
    if (is_growing(b)) {
      cost = add_checked(cost, mul_checked(needed_b[b], bytes_b[b]));
    } else {
      rest -= mul_checked(num_b[b], bytes_b[b]);
    }
  }
  int64_t leftover = rest;
  for (int64_t b : growing) {
    num_b[b] = cost > 0 ? mul_checked(std::max<int64_t>(0, rest), needed_b[b]) / cost
                        : 0;
    leftover -= mul_checked(num_b[b], bytes_b[b]);
  }
  const int64_t fat = fattest(growing);
  if (leftover > 0 && bytes_b[fat] > 0) {
    num_b[fat] += leftover / bytes_b[fat];
  }
  int64_t total = 0;
  for (int64_t b = 0; b < n; ++b) {
    num_b[b] = std::max({num_b[b], needed_b[b], int64_t{1}});
    total = add_checked(total, mul_checked(num_b[b], bytes_b[b]));
  }
  auto to_tensor = [&](const std::vector<int64_t>& v) {
    at::Tensor t = at::empty({n}, class_key.options());
    std::copy(v.begin(), v.end(), t.data_ptr<int64_t>());
    return t;
  };
  return {backings, to_tensor(num_b), to_tensor(bytes_b), to_tensor(needed_b),
          std::max<int64_t>(0, total - available)};
}

}  // namespace


at::Tensor clip_hit_counts(int64_t tokens, const at::Tensor& pages,
                           const at::Tensor& offsets, const at::Tensor& ids,
                           const at::Tensor& allow_short, int64_t null_id,
                           bool covering) {
  TORCH_CHECK(tokens >= 0, "tokens must be >= 0");
  check_cpu_i64(pages, "pages");
  check_cpu_i64(offsets, "offsets");
  check_cpu_i64(ids, "ids");
  TORCH_CHECK(allow_short.defined() && allow_short.device().is_cpu(),
              "allow_short must be CPU");
  TORCH_CHECK(allow_short.scalar_type() == at::kByte, "allow_short must be uint8");
  TORCH_CHECK(allow_short.dim() == 1 && allow_short.is_contiguous());

  const int64_t n_groups = pages.size(0);
  TORCH_CHECK(offsets.size(0) == n_groups + 1,
              "offsets length must be n_groups+1");
  TORCH_CHECK(allow_short.size(0) == n_groups,
              "allow_short length must be n_groups");
  const int64_t* off = offsets.const_data_ptr<int64_t>();
  TORCH_CHECK(off[0] == 0, "offsets[0] must be 0");
  TORCH_CHECK(off[n_groups] == ids.size(0),
              "offsets last must equal ids length");
  for (int64_t g = 1; g <= n_groups; ++g) {
    TORCH_CHECK(off[g] >= off[g - 1], "offsets must be non-decreasing");
  }

  const int64_t* page_p = pages.const_data_ptr<int64_t>();
  const int64_t* id_p = ids.const_data_ptr<int64_t>();
  const uint8_t* short_p = allow_short.const_data_ptr<uint8_t>();

  at::Tensor counts = at::empty(
      {n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  int64_t* c = counts.data_ptr<int64_t>();

  for (int64_t g = 0; g < n_groups; ++g) {
    const int64_t page = page_p[g];
    TORCH_CHECK(page > 0, "group ", g, " page length must be > 0, got ", page);
    const int64_t have = off[g + 1] - off[g];
    int64_t n = covering ? pagemath::need_pages(tokens, page)
                         : pagemath::full_pages(tokens, page);
    if (short_p[g] != 0) {
      // Mamba/scratch: short is OK (external hit can supply the tail).
      // Null pads are structure, not a FA-style illegal hit.
      if (n > have) {
        n = have;
      }
    } else {
      TORCH_CHECK(have >= n,
                  covering ? "cover shorter than tokens: group="
                           : "prefix shorter than tokens: group=",
                  g, " have=", have,
                  covering ? " need_cover_pages=" : " need_full_pages=", n,
                  " tokens=", tokens, " page=", page);
      for (int64_t i = 0; i < n; ++i) {
        const int64_t id = id_p[off[g] + i];
        TORCH_CHECK(id != null_id,
                    "null block ", null_id,
                    " is not a prefix-cache hit: group=", g, " col=", i,
                    " tokens=", tokens, " page=", page);
      }
    }
    c[g] = n;
  }
  return counts;
}

at::Tensor clip_prefix_hit_counts(int64_t tokens, const at::Tensor& pages,
                                  const at::Tensor& offsets,
                                  const at::Tensor& ids,
                                  const at::Tensor& allow_short,
                                  int64_t null_id) {
  return clip_hit_counts(tokens, pages, offsets, ids, allow_short, null_id,
                         /*covering=*/false);
}

at::Tensor clip_cover_hit_counts(int64_t tokens, const at::Tensor& pages,
                                 const at::Tensor& offsets,
                                 const at::Tensor& ids,
                                 const at::Tensor& allow_short,
                                 int64_t null_id) {
  return clip_hit_counts(tokens, pages, offsets, ids, allow_short, null_id,
                         /*covering=*/true);
}

at::Tensor pages_vec(int64_t tokens, const at::Tensor& pages, bool covering) {
  TORCH_CHECK(tokens >= 0, "tokens must be >= 0");
  check_cpu_i64(pages, "pages");
  const int64_t n_groups = pages.size(0);
  const int64_t* page_p = pages.const_data_ptr<int64_t>();
  at::Tensor out = at::empty(
      {n_groups}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  int64_t* o = out.data_ptr<int64_t>();
  for (int64_t g = 0; g < n_groups; ++g) {
    TORCH_CHECK(page_p[g] > 0, "group ", g, " page length must be > 0, got ",
                page_p[g]);
    o[g] = covering ? pagemath::need_pages(tokens, page_p[g])
                    : pagemath::full_pages(tokens, page_p[g]);
  }
  return out;
}

at::Tensor need_pages_vec(int64_t tokens, const at::Tensor& pages) {
  return pages_vec(tokens, pages, /*covering=*/true);
}

at::Tensor full_pages_vec(int64_t tokens, const at::Tensor& pages) {
  return pages_vec(tokens, pages, /*covering=*/false);
}

int64_t pages_to_allocate_op(int64_t tokens, int64_t page, int64_t have,
                             int64_t skip_tokens, const at::Tensor& evictable,
                             int64_t partial_hit, int64_t running,
                             int64_t admission_cap, int64_t recyclable = 0) {
  TORCH_CHECK(tokens >= 0, "tokens must be >= 0");
  TORCH_CHECK(page > 0, "page length must be > 0, got ", page);
  TORCH_CHECK(have >= 0, "have must be >= 0");
  TORCH_CHECK(skip_tokens >= 0, "skip_tokens must be >= 0");
  TORCH_CHECK(partial_hit == 0 || partial_hit == 1, "partial_hit must be 0 or 1");
  TORCH_CHECK(running == 0 || running == 1, "running must be 0 or 1");
  TORCH_CHECK(admission_cap >= 0, "admission_cap must be >= 0");
  TORCH_CHECK(recyclable >= 0, "recyclable must be >= 0");
  TORCH_CHECK(evictable.defined() && evictable.device().is_cpu(),
              "evictable must be CPU");
  TORCH_CHECK(evictable.scalar_type() == at::kByte, "evictable must be uint8");
  TORCH_CHECK(evictable.dim() == 1 && evictable.is_contiguous(),
              "evictable must be contiguous 1D");
  const int64_t n_computed = evictable.size(0);
  if (running) {
    TORCH_CHECK(n_computed == 0,
                "running request cannot have prefix-hit blocks");
    TORCH_CHECK(partial_hit == 0, "running request cannot be a partial hit");
  }
  const int64_t skip_blocks = pagemath::full_pages(skip_tokens, page);
  int64_t skipped_new = skip_blocks - have;
  if (skipped_new < 0) {
    skipped_new = 0;
  }
  int64_t evictable_count = 0;
  const uint8_t* e = evictable.const_data_ptr<uint8_t>();
  for (int64_t i = skipped_new; i < n_computed; ++i) {
    TORCH_CHECK(e[i] <= 1, "evictable flags must be 0 or 1");
    evictable_count += static_cast<int64_t>(e[i]);
  }
  return pagemath::pages_to_allocate(tokens, page, have, skip_tokens,
                                     n_computed, evictable_count, partial_hit,
                                     running, admission_cap, recyclable);
}

int64_t mamba_prefill_clip_op(
    int64_t start, int64_t num_new, int64_t prefill_end, int64_t num_tokens,
    int64_t prompt_tokens, int64_t block_size, int64_t hash_block_size,
    int64_t eagle_drop, int64_t use_internal_checkpoint,
    int64_t max_prefill_tokens, int64_t partial_tail_hit, int64_t fine_grained,
    int64_t junction, int64_t lookahead) {
  TORCH_CHECK(block_size > 0, "block_size must be > 0, got ", block_size);
  TORCH_CHECK(lookahead >= 0, "lookahead must be >= 0, got ", lookahead);
  TORCH_CHECK(hash_block_size > 0, "hash_block_size must be > 0, got ",
              hash_block_size);
  TORCH_CHECK(start >= 0 && num_new >= 0 && prefill_end >= 0 &&
                  num_tokens >= 0 && prompt_tokens >= 0 && junction >= 0,
              "token indices must be >= 0");
  TORCH_CHECK(eagle_drop == 0 || eagle_drop == 1, "eagle_drop 0/1");
  TORCH_CHECK(use_internal_checkpoint == 0 || use_internal_checkpoint == 1,
              "use_internal_checkpoint 0/1");
  TORCH_CHECK(partial_tail_hit == 0 || partial_tail_hit == 1,
              "partial_tail_hit 0/1");
  TORCH_CHECK(fine_grained == 0 || fine_grained == 1, "fine_grained 0/1");
  TORCH_CHECK(max_prefill_tokens >= 0, "max_prefill_tokens must be >= 0");
  if (start >= prefill_end) {
    return num_new;
  }

  // vLLM get_mamba_prefill_checkpoint_position (#60533, #61589): without EAGLE
  // leave the tokens recomputed on resend - one, or the lookahead hash window
  // when lookahead block hashes are on; EAGLE's block drop already does.
  const int64_t keep = lookahead > 1 ? lookahead : 1;
  auto ckpt_position = [&](int64_t n, int64_t grain) -> int64_t {
    int64_t limit = eagle_drop ? n : n - keep;
    if (limit < 0) {
      limit = 0;
    }
    int64_t pos = (limit / grain) * grain;
    if (eagle_drop) {
      pos -= grain;
    }
    return pos < 0 ? 0 : pos;
  };
  int64_t last_cache = ckpt_position(num_tokens, block_size);
  int64_t end = start + num_new;
  if (use_internal_checkpoint) {
    last_cache = 0;
  }
  if (end < prefill_end) {
    const int64_t aligned_end = (end / block_size) * block_size;
    // Snap only when alignment still advances. Else keep the short
    // unaligned chunk (cannot straddle two pages).
    if (aligned_end > start) {
      end = aligned_end;
    }
  }

  const int64_t next_block = (start / block_size + 1) * block_size;
  int64_t tail = 0;
  if (partial_tail_hit && !use_internal_checkpoint) {
    tail = ckpt_position(prompt_tokens, hash_block_size);
  }
  const int64_t block_floored =
      start + pagemath::floor_div(junction - start, block_size) * block_size;
  const int64_t junction_stop =
      (fine_grained && junction <= prompt_tokens) ? junction : block_floored;

  int64_t best = end;
  auto consider = [&](int64_t s) {
    if (start < s && s < end && s < best) {
      best = s;
    }
  };
  if (start % block_size != 0 && !use_internal_checkpoint) {
    consider(next_block);
  }
  consider(last_cache);
  if (last_cache < tail && tail < prompt_tokens) {
    consider(tail);
  }
  if (start < junction && junction < end) {
    consider(junction_stop);
  }
  const int64_t out = best - start;
  return out > 0 ? out : 0;
}

int64_t can_allocate_pages_op(int64_t free, int64_t need, int64_t watermark,
                              int64_t reserved) {
  TORCH_CHECK(free >= 0 && need >= 0 && watermark >= 0 && reserved >= 0,
              "can_allocate_pages counts must be >= 0");
  return pagemath::can_allocate_pages(free, need, watermark, reserved);
}

at::Tensor rswa_gap_blocks_op(int64_t prompt, int64_t processed, int64_t window,
                              int64_t page) {
  TORCH_CHECK(page > 0, "page length must be > 0, got ", page);
  TORCH_CHECK(prompt >= 0 && processed >= 0,
              "rswa_gap_blocks token counts must be >= 0");
  TORCH_CHECK(window >= 1, "rswa_window must be >= 1, got ", window);
  int64_t first = 0;
  int64_t last = 0;
  pagemath::rswa_gap_blocks(prompt, processed, window, page, &first, &last);
  at::Tensor out = at::empty(
      {2}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  int64_t* p = out.data_ptr<int64_t>();
  p[0] = first;
  p[1] = last;
  return out;
}

int64_t clip_prefill_lookahead_op(int64_t num_tokens, int64_t computed,
                                  int64_t num_new, int64_t lookahead) {
  TORCH_CHECK(num_tokens >= 0 && computed >= 0 && num_new >= 0 &&
                  lookahead >= 0,
              "token counts must be >= 0");
  const int64_t remaining = num_tokens - computed - num_new;
  if (remaining > 0 && remaining < lookahead) {
    num_new -= lookahead - remaining;
  }
  return num_new > 0 ? num_new : 0;
}

// How many new tokens this request may take this step.
// Original: cap remaining by token/input budget, optional long-prefill
// threshold, and max_model_len - computed - sampled_reserve so the
// input position does not exceed the model length (needed for spec
// decoding). Skipping table_room writes past the block table.
// New: Python min() of table room can go negative; that crashes the
// runner. Return 0. long_prefill_threshold 0 means no cap.
int64_t clip_scheduled_tokens_op(int64_t remaining, int64_t token_budget,
                                 int64_t input_budget, int64_t draft_slots,
                                 int64_t computed, int64_t max_model_len,
                                 int64_t sampled_reserve,
                                 int64_t long_prefill_threshold) {
  TORCH_CHECK(remaining >= 0 && token_budget >= 0 && input_budget >= 0 &&
                  draft_slots >= 0 && computed >= 0 && max_model_len >= 0 &&
                  sampled_reserve >= 0 && long_prefill_threshold >= 0,
              "token counts must be >= 0");
  int64_t n = remaining;
  if (long_prefill_threshold > 0 && n > long_prefill_threshold) {
    n = long_prefill_threshold;
  }
  int64_t budget = token_budget;
  const int64_t input_room = input_budget - draft_slots;
  if (input_room < budget) {
    budget = input_room;
  }
  if (n > budget) {
    n = budget;
  }
  const int64_t table_room = max_model_len - computed - sampled_reserve;
  if (n > table_room) {
    n = table_room;
  }
  return n > 0 ? n : 0;
}

int64_t draft_pad_op() {
  const int64_t pad = pagemath::draft_pad();
  TORCH_CHECK(pad != 0, "draft pad must not be vocab 0 (live token)");
  return pad;
}

// From: vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py
//   _requires_sm70_tail / _sample_path  (1Cat)
// DFlash2 n=7 selector walk is a dependent tree: step k uses the index
// chosen at k-1. On SM70, Triton can drop the seventh store of a fully
// unrolled walk during CUDA-graph replay. Walk the first n-1 fused, then
// a one-slot tail. Not an SM80 GDN adaptor; not padding draft D=128 to 256.
std::tuple<int64_t, int64_t> dflash2_selector_walk_plan_op(int64_t num_steps,
                                                           int64_t sm70) {
  TORCH_CHECK(num_steps >= 1, "num_steps must be >= 1, got ", num_steps);
  TORCH_CHECK(sm70 == 0 || sm70 == 1, "sm70 must be 0 or 1");
  if (sm70 != 0 && num_steps > 1) {
    return {num_steps - 1, 1};
  }
  return {num_steps, 0};
}

// From: vllm/v1/worker/gpu/spec_decode/dflash/speculator.py
//   num_query_per_req = 1 + num_speculative_steps
// Query is [bonus, mask × n]. Gather for candidates is sample_indices 1..n,
// not 0 (Cycle 15: zeros → hidden[0] seven times).
std::tuple<int64_t, int64_t> dflash2_query_plan_op(int64_t num_spec) {
  TORCH_CHECK(num_spec >= 1, "num_spec must be >= 1, got ", num_spec);
  const int64_t num_query = 1 + num_spec;
  const int64_t sample_start = 1;
  TORCH_CHECK(num_query == 1 + num_spec);
  TORCH_CHECK(sample_start != 0, "sample_start 0 is the bonus token");
  return {num_query, sample_start};
}

// From: vllm/model_executor/models/dflash_sm70.py
//   DFLASH_SM70_GATE_UP_INPUT_SCALE / DFLASH_SM70_WIDE_OUTPUT_SCALE
// Scale 1 would skip range-preserve and overflow FP16 (Cycle 10–17 0%).
std::tuple<int64_t, int64_t> dflash_sm70_scales_op() {
  const int64_t gate_up = 32;
  const int64_t wide_out = 256;
  TORCH_CHECK(gate_up > 1, "gate_up scale must be > 1, got ", gate_up);
  TORCH_CHECK(wide_out > 1, "wide_out scale must be > 1, got ", wide_out);
  return {gate_up, wide_out};
}

int64_t spec_step_pages_op(int64_t spec_tokens, int64_t lookahead,
                           int64_t page) {
  TORCH_CHECK(spec_tokens >= 0 && lookahead >= 0,
              "spec_step_pages counts must be >= 0");
  // Original: 0 if no spec, without looking at page.
  if (spec_tokens == 0) {
    return 0;
  }
  TORCH_CHECK(page > 0, "page length must be > 0, got ", page);
  return pagemath::spec_step_pages(spec_tokens, lookahead, page);
}

int64_t mamba_align_pages_to_allocate_op(
    int64_t tokens, int64_t page, int64_t have, int64_t spec_blocks,
    const at::Tensor& evictable, int64_t partial_hit, int64_t checkpoint_block,
    int64_t blocks_allocated) {
  TORCH_CHECK(tokens >= 0, "tokens must be >= 0");
  TORCH_CHECK(page > 0, "page length must be > 0, got ", page);
  TORCH_CHECK(have >= 0 && spec_blocks >= 0, "have/spec_blocks must be >= 0");
  TORCH_CHECK(partial_hit == 0 || partial_hit == 1, "partial_hit 0/1");
  TORCH_CHECK(checkpoint_block == 0 || checkpoint_block == 1,
              "checkpoint_block 0/1");
  TORCH_CHECK(blocks_allocated == 0 || blocks_allocated == 1,
              "blocks_allocated 0/1");
  TORCH_CHECK(evictable.defined() && evictable.device().is_cpu() &&
                  evictable.scalar_type() == at::kByte && evictable.dim() == 1 &&
                  evictable.is_contiguous(),
              "evictable must be contiguous CPU uint8 1D");
  const int64_t n_computed = evictable.size(0);
  int64_t evictable_count = 0;
  const uint8_t* e = evictable.const_data_ptr<uint8_t>();
  for (int64_t i = 0; i < n_computed; ++i) {
    TORCH_CHECK(e[i] <= 1, "evictable flags must be 0 or 1");
    evictable_count += static_cast<int64_t>(e[i]);
  }
  return pagemath::mamba_align_pages_to_allocate(
      tokens, page, have, n_computed, spec_blocks, partial_hit,
      checkpoint_block, blocks_allocated, evictable_count);
}

// From: vllm/v1/core/kv_cache_utils.py
//   _get_kv_cache_groups_uniform_page_size
// Draft-marked buckets (DFlash/DSpark) are extra layers, not a repeat of
// the target n:1 hybrid pattern. Cycle 8: 5 SWA drafts became
// min_num_layers, group_size=5, LCM 3296; an 1852-token prefix could not
// hit (Cycle 6 LCM was 1568). Target min/max set group_size; each draft
// bucket stays one group (size = its own layer count).
std::tuple<int64_t, at::Tensor> hybrid_group_pattern_op(
    const at::Tensor& counts, const at::Tensor& is_draft) {
  check_cpu_i64(counts, "counts");
  TORCH_CHECK(is_draft.defined() && is_draft.device().is_cpu(),
              "is_draft must be CPU");
  TORCH_CHECK(is_draft.scalar_type() == at::kByte, "is_draft must be uint8");
  TORCH_CHECK(is_draft.dim() == 1 && is_draft.is_contiguous(),
              "is_draft must be contiguous 1D");
  TORCH_CHECK(is_draft.size(0) == counts.size(0),
              "is_draft length must match counts");
  const int64_t n = counts.size(0);
  TORCH_CHECK(n >= 1, "need at least one layer bucket");
  const int64_t* c = counts.const_data_ptr<int64_t>();
  const uint8_t* d = is_draft.const_data_ptr<uint8_t>();
  int64_t tmin = 0;
  int64_t tmax = 0;
  bool any_target = false;
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(c[i] > 0, "bucket ", i, " layer count must be > 0");
    TORCH_CHECK(d[i] <= 1, "is_draft flags must be 0 or 1");
    if (d[i] != 0) {
      continue;
    }
    if (!any_target) {
      tmin = tmax = c[i];
      any_target = true;
    } else {
      tmin = std::min(tmin, c[i]);
      tmax = std::max(tmax, c[i]);
    }
  }
  if (!any_target) {
    tmin = tmax = c[0];
    for (int64_t i = 1; i < n; ++i) {
      tmin = std::min(tmin, c[i]);
      tmax = std::max(tmax, c[i]);
    }
  }
  // Python: group_size = min, unless max < min * 1.5 then max.
  // Integer: 2*max < 3*min.
  int64_t group_size = tmin;
  if (tmax * 2 < tmin * 3) {
    group_size = tmax;
  }
  TORCH_CHECK(group_size > 0, "group_size must be > 0");
  at::Tensor out = at::empty({n}, counts.options());
  int64_t* o = out.data_ptr<int64_t>();
  for (int64_t i = 0; i < n; ++i) {
    const int64_t size = d[i] != 0 ? c[i] : group_size;
    TORCH_CHECK(size > 0, "bucket ", i, " split size must be > 0");
    o[i] = (c[i] + size - 1) / size;
    if (d[i] != 0) {
      TORCH_CHECK(o[i] == 1, "draft bucket must stay one group, got ", o[i]);
    }
  }
  return {group_size, out};
}

// From: vllm/v1/core/kv_cache_utils.py  unify_kv_cache_spec_page_size
// Unify max page is the target (non-draft) max. Draft SWA must not raise
// that max and double FA/mamba block_size (Cycle 8/10 LCM 3296 = 2*1648).
// Pad the draft page instead. TORCH_CHECK pages > 0.
int64_t hybrid_unify_max_page_op(const at::Tensor& pages,
                                 const at::Tensor& is_draft) {
  check_cpu_i64(pages, "pages");
  TORCH_CHECK(is_draft.defined() && is_draft.device().is_cpu(),
              "is_draft must be CPU");
  TORCH_CHECK(is_draft.scalar_type() == at::kByte, "is_draft must be uint8");
  TORCH_CHECK(is_draft.dim() == 1 && is_draft.is_contiguous(),
              "is_draft must be contiguous 1D");
  TORCH_CHECK(is_draft.size(0) == pages.size(0),
              "is_draft length must match pages");
  const int64_t n = pages.size(0);
  TORCH_CHECK(n >= 1, "need at least one page size");
  const int64_t* p = pages.const_data_ptr<int64_t>();
  const uint8_t* d = is_draft.const_data_ptr<uint8_t>();
  int64_t mx = 0;
  bool any_target = false;
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(p[i] > 0, "page size must be > 0, row ", i);
    TORCH_CHECK(d[i] <= 1, "is_draft flags must be 0 or 1");
    if (d[i] != 0) {
      continue;
    }
    if (!any_target || p[i] > mx) {
      mx = p[i];
      any_target = true;
    }
  }
  if (!any_target) {
    mx = p[0];
    for (int64_t i = 1; i < n; ++i) {
      mx = std::max(mx, p[i]);
    }
  }
  TORCH_CHECK(mx > 0, "unify max page must be > 0");
  return mx;
}

// From: vllm/v1/core/kv_cache_utils.py  _annotate_eagle_groups
// Flag the KV group that holds drafter attention. Marker is
// non_causal_multi_token_decode (DFlash SWA/FA, DSpark MLA), not MLA-only
// (Cycle 7b: unmarked DFlash → consumers treated every group as eagle,
// including Mamba → prefix hits 0).
// Mamba is never eagle: that widens align-mode checkpoint lookup to two
// chunks the backend never produces.
// DeepseekV4 fallback: last registered layer's group, only when the caller
// gated model_type. TORCH_CHECK that group is not mamba.
at::Tensor eagle_group_flags_op(const at::Tensor& has_marker,
                                const at::Tensor& is_mamba,
                                const at::Tensor& has_last_layer,
                                int64_t enabled, int64_t ds_v4_fallback) {
  check_cpu_u8(has_marker, "has_marker");
  check_cpu_u8(is_mamba, "is_mamba");
  check_cpu_u8(has_last_layer, "has_last_layer");
  const int64_t n = has_marker.size(0);
  TORCH_CHECK(is_mamba.size(0) == n, "is_mamba length must match has_marker");
  TORCH_CHECK(has_last_layer.size(0) == n,
              "has_last_layer length must match has_marker");
  TORCH_CHECK(enabled == 0 || enabled == 1, "enabled must be 0 or 1");
  TORCH_CHECK(ds_v4_fallback == 0 || ds_v4_fallback == 1,
              "ds_v4_fallback must be 0 or 1");
  TORCH_CHECK(ds_v4_fallback == 0 || enabled == 1,
              "ds_v4 fallback requires eagle_block_drop");
  at::Tensor out = at::zeros({n}, has_marker.options());
  if (enabled == 0 || n == 0) {
    return out;
  }
  const uint8_t* m = has_marker.const_data_ptr<uint8_t>();
  const uint8_t* mb = is_mamba.const_data_ptr<uint8_t>();
  const uint8_t* last = has_last_layer.const_data_ptr<uint8_t>();
  uint8_t* o = out.data_ptr<uint8_t>();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(m[i] <= 1, "has_marker flags must be 0 or 1, row ", i);
    TORCH_CHECK(mb[i] <= 1, "is_mamba flags must be 0 or 1, row ", i);
    TORCH_CHECK(last[i] <= 1, "has_last_layer flags must be 0 or 1, row ", i);
    TORCH_CHECK(!(m[i] != 0 && mb[i] != 0),
                "mamba group must not carry the draft marker, row ", i);
    if (m[i] != 0) {
      o[i] = 1;
    }
  }
  if (ds_v4_fallback != 0) {
    for (int64_t i = 0; i < n; ++i) {
      if (last[i] != 0) {
        TORCH_CHECK(mb[i] == 0,
                    "ds_v4 last layer must not be a mamba group, row ", i);
        o[i] = 1;
        break;
      }
    }
  }
  return out;
}

// From: vllm/v1/core/kv_cache_coordinator.py  KVCacheCoordinator.__init__
// If use_eagle and no group is flagged, flag unannotated attention groups.
// Never include Mamba: that zeros align-mode prefix hits (Cycle 7b).
at::Tensor eagle_group_ids_fallback_op(const at::Tensor& annotated,
                                       const at::Tensor& is_mamba,
                                       int64_t use_eagle) {
  check_cpu_u8(annotated, "annotated");
  check_cpu_u8(is_mamba, "is_mamba");
  const int64_t n = annotated.size(0);
  TORCH_CHECK(is_mamba.size(0) == n, "is_mamba length must match annotated");
  TORCH_CHECK(use_eagle == 0 || use_eagle == 1, "use_eagle must be 0 or 1");
  at::Tensor out = annotated.clone();
  if (n == 0) {
    return out;
  }
  const uint8_t* a = annotated.const_data_ptr<uint8_t>();
  const uint8_t* mb = is_mamba.const_data_ptr<uint8_t>();
  uint8_t* o = out.data_ptr<uint8_t>();
  bool any = false;
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(a[i] <= 1, "annotated flags must be 0 or 1, row ", i);
    TORCH_CHECK(mb[i] <= 1, "is_mamba flags must be 0 or 1, row ", i);
    TORCH_CHECK(!(a[i] != 0 && mb[i] != 0),
                "mamba group must never be eagle, row ", i);
    if (a[i] != 0) {
      any = true;
    }
  }
  if (use_eagle == 0 || any) {
    return out;
  }
  for (int64_t i = 0; i < n; ++i) {
    o[i] = mb[i] != 0 ? 0 : 1;
  }
  return out;
}

// From: vllm/v1/core/kv_cache_coordinator.py  KVCacheCoordinator.__init__
// Drop mamba checkpoints only when a *full-attention* group is eagle.
// A draft-only SWA group (DFlash2) being eagle must not back the target's
// mamba checkpoint off by a page (that zeros align hits).
int64_t eagle_drop_mamba_checkpoint_op(const at::Tensor& is_eagle,
                                       const at::Tensor& is_full_attn) {
  check_cpu_u8(is_eagle, "is_eagle");
  check_cpu_u8(is_full_attn, "is_full_attn");
  const int64_t n = is_eagle.size(0);
  TORCH_CHECK(is_full_attn.size(0) == n,
              "is_full_attn length must match is_eagle");
  if (n == 0) {
    return 0;
  }
  const uint8_t* e = is_eagle.const_data_ptr<uint8_t>();
  const uint8_t* fa = is_full_attn.const_data_ptr<uint8_t>();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(e[i] <= 1, "is_eagle flags must be 0 or 1, row ", i);
    TORCH_CHECK(fa[i] <= 1, "is_full_attn flags must be 0 or 1, row ", i);
    if (e[i] != 0 && fa[i] != 0) {
      return 1;
    }
  }
  return 0;
}

// From: 1Cat ddtree_parent_ids for sequential DFlash2 (not a branch tree).
// Spec GDN tokens of one request are a chain: token t reads parent t-1.
// parent[0] = 0 (unused; the kernel skips parent on local_t==0).
at::Tensor dflash2_gdn_chain_parent_ids_op(int64_t num_reqs, int64_t width) {
  TORCH_CHECK(num_reqs >= 0, "num_reqs must be >= 0, got ", num_reqs);
  TORCH_CHECK(width >= 1, "width must be >= 1, got ", width);
  at::Tensor out = at::empty(
      {num_reqs, width}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  if (num_reqs == 0) {
    return out;
  }
  int32_t* o = out.data_ptr<int32_t>();
  // One chain row; every request borrows it. Do not rebuild N identical lists.
  o[0] = 0;
  for (int64_t t = 1; t < width; ++t) {
    o[t] = static_cast<int32_t>(t - 1);
  }
  for (int64_t n = 1; n < num_reqs; ++n) {
    std::copy(o, o + width, o + n * width);
  }
  return out;
}

// From: 1Cat vllm/v1/worker/gpu/attn_utils.py  compute_common_gdn_attn_metadata
// Classify spec vs non-spec once. 48 GDN layers borrow the mask + counts.
// State block ids stay per-group (not here).
// draft_tokens[i] >= 0 => spec row; -1 => non-spec.
// reclassify_mixed: if spec rows and 1-token non-spec coexist, fold those
// 1-token rows into prefill (graft GDNAttentionMetadataBuilder.build).
std::tuple<at::Tensor, at::Tensor> gdn_common_spec_plan_op(
    const at::Tensor& draft_tokens, const at::Tensor& query_lens,
    int64_t reclassify_mixed) {
  check_cpu_i32(draft_tokens, "draft_tokens", 1);
  check_cpu_i32(query_lens, "query_lens", 1);
  TORCH_CHECK(reclassify_mixed == 0 || reclassify_mixed == 1,
              "reclassify_mixed must be 0 or 1");
  const int64_t n = draft_tokens.size(0);
  TORCH_CHECK(query_lens.size(0) == n,
              "query_lens length must match draft_tokens");
  at::Tensor mask = at::zeros({n}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  at::Tensor counts = at::zeros({6}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  if (n == 0) {
    return {mask, counts};
  }
  const int32_t* d = draft_tokens.const_data_ptr<int32_t>();
  const int32_t* q = query_lens.const_data_ptr<int32_t>();
  uint8_t* m = mask.data_ptr<uint8_t>();
  int64_t spec_n = 0;
  int64_t spec_draft_sum = 0;
  int64_t total_tok = 0;
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(q[i] >= 0, "query_lens must be >= 0, row ", i, " got ", q[i]);
    total_tok += static_cast<int64_t>(q[i]);
    if (d[i] >= 0) {
      m[i] = 1;
      spec_n += 1;
      spec_draft_sum += static_cast<int64_t>(d[i]);
    }
  }
  int64_t* c = counts.data_ptr<int64_t>();
  if (spec_n == 0 || spec_draft_sum == 0) {
    return {mask, counts};
  }
  int64_t n_decode = 0;
  int64_t n_prefill = 0;
  int64_t n_zero = 0;
  int64_t non_spec_tok = 0;
  for (int64_t i = 0; i < n; ++i) {
    if (m[i] != 0) {
      continue;
    }
    non_spec_tok += static_cast<int64_t>(q[i]);
    if (q[i] == 0) {
      n_zero += 1;
    } else if (q[i] == 1) {
      n_decode += 1;
    } else {
      n_prefill += 1;
    }
  }
  (void)n_zero;
  int64_t decode_tok = n_decode;
  int64_t prefill_tok = non_spec_tok - decode_tok;
  if (reclassify_mixed != 0 && n_decode > 0) {
    n_prefill += n_decode;
    prefill_tok += decode_tok;
    n_decode = 0;
    decode_tok = 0;
  }
  const int64_t spec_tok = total_tok - prefill_tok - decode_tok;
  TORCH_CHECK(spec_tok >= 0, "spec_decode_tokens must be >= 0, got ", spec_tok);
  c[0] = spec_n;
  c[1] = spec_tok;
  c[2] = n_prefill;
  c[3] = prefill_tok;
  c[4] = n_decode;
  c[5] = decode_tok;
  return {mask, counts};
}

// From: vllm/v1/attention/backends/flash_attn_v100.py
//   _dflash2_grouped_verify_allowed / _call_dflash2_grouped_verify
// Kernel flash_attention_grouped_verify_paged is one GQA group:
//   q [1..16, 6, 256], KV [blocks, page, 1, 256], block_table [1, *].
// Python required that exact tensor, so TP=2 (12 Q / 2 KV) never launched.
// min_model_len=32768 and page whitelist 1648/1728/3296/3456 are Python
// skips, not kernel limits (generic PAGE_SIZE=0 path exists).
// Intent: GQA 6:1 tiles. n_tiles = n_req * n_kv. Each request T in 1..16.
// From: vllm/v1/attention/backends/gdn_attn.py
//   gather_gdn_state_block_ids / select_gdn_state_block_ids /
//   build_gdn_spec_decode_state_contract  (1Cat)
// Spec GDN slots are width = num_spec+1. Selectors in [1, width] pick
// column selector-1. Mode "all" starts at (seq_len-1)//page, not col 0.
// 1Cat clamped a short table and hid the contract behind an env assert.
// CPU CHECKs: no short-table clamp; selected id must be > 0 (PAD -1 and
// sealed null 0 are both illegal; SSM Triton skips state_idx <= 0).
at::Tensor gdn_gather_state_block_ids_op(const at::Tensor& block_table,
                                         const at::Tensor& seq_lens,
                                         int64_t block_size, int64_t width) {
  check_cpu_i32(block_table, "block_table", 2);
  check_cpu_i32(seq_lens, "seq_lens", 1);
  TORCH_CHECK(block_size > 0, "block_size must be > 0, got ", block_size);
  TORCH_CHECK(width >= 1, "width must be >= 1, got ", width);
  const int64_t n = block_table.size(0);
  TORCH_CHECK(seq_lens.size(0) == n, "seq_lens length must match rows");
  const int64_t cols = block_table.size(1);
  const int32_t* table = block_table.const_data_ptr<int32_t>();
  const int32_t* seq = seq_lens.const_data_ptr<int32_t>();
  at::Tensor out = at::empty(
      {n, width}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  int32_t* o = out.data_ptr<int32_t>();
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK(seq[i] >= 0, "seq_lens must be >= 0, row ", i, " got ", seq[i]);
    const int64_t current =
        seq[i] == 0 ? 0 : (static_cast<int64_t>(seq[i]) - 1) / block_size;
    TORCH_CHECK(current + width <= cols,
                "GDN gather needs ", width, " slots from page ", current,
                " but the table has ", cols, " columns");
    for (int64_t w = 0; w < width; ++w) {
      o[i * width + w] = table[i * cols + current + w];
    }
  }
  return out;
}

at::Tensor gdn_select_state_block_ids_op(const at::Tensor& block_table,
                                         const at::Tensor& accepted,
                                         int64_t num_spec) {
  check_cpu_i32(block_table, "block_table", 2);
  check_cpu_i32(accepted, "accepted", 1);
  TORCH_CHECK(num_spec >= 0, "num_spec must be >= 0, got ", num_spec);
  const int64_t n = block_table.size(0);
  TORCH_CHECK(accepted.size(0) == n, "accepted length must match rows");
  const int64_t cols = block_table.size(1);
  const int64_t width = num_spec + 1;
  const int32_t* table = block_table.const_data_ptr<int32_t>();
  const int32_t* acc = accepted.const_data_ptr<int32_t>();
  at::Tensor out = at::empty(
      {n}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
  int32_t* o = out.data_ptr<int32_t>();
  for (int64_t i = 0; i < n; ++i) {
    const int64_t a = static_cast<int64_t>(acc[i]);
    TORCH_CHECK(a >= 1 && a <= width, "accepted must be in [1, ", width,
                "], row ", i, " got ", a);
    const int64_t col = a - 1;
    TORCH_CHECK(col < cols, "accepted column exceeds table cols=", cols,
                " row ", i);
    o[i] = table[i * cols + col];
  }
  return out;
}

at::Tensor gdn_check_spec_state_op(const at::Tensor& spec_ids,
                                   const at::Tensor& accepted,
                                   const at::Tensor& selectors,
                                   int64_t num_spec, int64_t pad_id) {
  check_cpu_i32(spec_ids, "spec_ids", 2);
  check_cpu_i32(accepted, "accepted", 1);
  TORCH_CHECK(num_spec >= 0, "num_spec must be >= 0, got ", num_spec);
  const int64_t n = spec_ids.size(0);
  const int64_t width = num_spec + 1;
  TORCH_CHECK(accepted.size(0) == n, "accepted rows must match spec_ids");
  TORCH_CHECK(n == 0 || spec_ids.size(1) >= width, "spec_ids width ",
              spec_ids.size(1), " < num_spec+1=", width);
  const bool default_sel = !selectors.defined() || selectors.numel() == 0;
  if (!default_sel) {
    check_cpu_i32(selectors, "selectors", 1);
    TORCH_CHECK(selectors.size(0) == n, "selector rows must match spec_ids");
  }
  at::Tensor out;
  if (default_sel) {
    out = accepted.clone();
  } else {
    out = selectors.clone();
  }
  if (n == 0) {
    return out;
  }
  const int32_t* ids = spec_ids.const_data_ptr<int32_t>();
  const int32_t* acc = accepted.const_data_ptr<int32_t>();
  const int32_t* sel = out.const_data_ptr<int32_t>();
  const int64_t spec_cols = spec_ids.size(1);
  for (int64_t i = 0; i < n; ++i) {
    const int64_t a = static_cast<int64_t>(acc[i]);
    const int64_t s = static_cast<int64_t>(sel[i]);
    TORCH_CHECK(a >= 1 && a <= width,
                "num_accepted_tokens must be in [1, ", width, "], row ", i,
                " got ", a);
    TORCH_CHECK(s >= 1 && s <= width,
                "spec_state_slot_selectors must be in [1, ", width, "], row ",
                i, " got ", s);
    const int32_t picked = ids[i * spec_cols + (s - 1)];
    TORCH_CHECK(static_cast<int64_t>(picked) > 0,
                "GDN selected slot is PAD/null, pad_id=", pad_id, " row ", i,
                " got ", picked);
  }
  return out;
}

int64_t grouped_verify_tile_plan_op(const at::Tensor& query_lens,
                                    int64_t q_heads, int64_t kv_heads) {
  check_cpu_i64(query_lens, "query_lens");
  const int64_t n_req = query_lens.size(0);
  TORCH_CHECK(n_req >= 1, "grouped verify needs at least one request");
  TORCH_CHECK(kv_heads >= 1, "kv_heads must be >= 1, got ", kv_heads);
  TORCH_CHECK(q_heads == 6 * kv_heads,
              "grouped verify GQA must be 6 Q per KV head, got q_heads=",
              q_heads, " kv_heads=", kv_heads);
  const int64_t* t = query_lens.const_data_ptr<int64_t>();
  for (int64_t i = 0; i < n_req; ++i) {
    TORCH_CHECK(t[i] >= 1 && t[i] <= 16,
                "grouped verify query length per request must be in 1..16, "
                "req ",
                i, " got ", t[i]);
  }
  return n_req * kv_heads;
}

TORCH_LIBRARY(vllm_kv_cache, m) {
  m.def(
      "clip_prefix_hit_counts(int tokens, Tensor pages, Tensor offsets, "
      "Tensor ids, Tensor allow_short, int null_id) -> Tensor");
  m.def(
      "clip_cover_hit_counts(int tokens, Tensor pages, Tensor offsets, "
      "Tensor ids, Tensor allow_short, int null_id) -> Tensor");
  m.def("need_pages(int tokens, Tensor pages) -> Tensor");
  m.def("full_pages(int tokens, Tensor pages) -> Tensor");
  m.def(
      "pages_to_allocate(int tokens, int page, int have, int skip_tokens, "
      "Tensor evictable, int partial_hit, int running, int admission_cap, "
      "int recyclable=0) "
      "-> int");
  m.def(
      "mamba_prefill_clip(int start, int num_new, int prefill_end, "
      "int num_tokens, int prompt_tokens, int block_size, int hash_block_size, "
      "int eagle_drop, int use_internal_checkpoint, int max_prefill_tokens, "
      "int partial_tail_hit, int fine_grained, int junction, "
      "int lookahead=0) -> int");
  m.def(
      "mamba_align_pages_to_allocate(int tokens, int page, int have, "
      "int spec_blocks, Tensor evictable, int partial_hit, "
      "int checkpoint_block, int blocks_allocated) -> int");
  m.def(
      "clip_prefill_lookahead(int num_tokens, int computed, int num_new, "
      "int lookahead) -> int");
  m.def(
      "clip_scheduled_tokens(int remaining, int token_budget, "
      "int input_budget, int draft_slots, int computed, int max_model_len, "
      "int sampled_reserve, int long_prefill_threshold) -> int");
  m.def(
      "can_allocate_pages(int free, int need, int watermark, int reserved) "
      "-> int");
  m.def(
      "rswa_gap_blocks(int prompt, int processed, int window, int page) "
      "-> Tensor");
  m.def(
      "spec_step_pages(int spec_tokens, int lookahead, int page) -> int");
  m.def("draft_pad() -> int");
  m.def("dflash2_selector_walk_plan(int num_steps, int sm70) -> (int, int)");
  m.def("dflash2_query_plan(int num_spec) -> (int, int)");
  m.def("dflash_sm70_scales() -> (int, int)");
  m.def("hybrid_group_pattern(Tensor counts, Tensor is_draft) -> (int, Tensor)");
  m.def("hybrid_unify_max_page(Tensor pages, Tensor is_draft) -> int");
  m.def(
      "plan_page_class_pools(Tensor class_key, Tensor group_bytes, "
      "Tensor needed, Tensor seat, int seats, int available) -> "
      "(Tensor, Tensor, Tensor, Tensor, int)");
  m.def(
      "eagle_group_flags(Tensor has_marker, Tensor is_mamba, "
      "Tensor has_last_layer, int enabled, int ds_v4_fallback) -> Tensor");
  m.def(
      "eagle_group_ids_fallback(Tensor annotated, Tensor is_mamba, "
      "int use_eagle) -> Tensor");
  m.def(
      "eagle_drop_mamba_checkpoint(Tensor is_eagle, Tensor is_full_attn) "
      "-> int");
  m.def("dflash2_gdn_chain_parent_ids(int num_reqs, int width) -> Tensor");
  m.def(
      "grouped_verify_tile_plan(Tensor query_lens, int q_heads, int kv_heads) "
      "-> int");
  m.def(
      "gdn_gather_state_block_ids(Tensor block_table, Tensor seq_lens, "
      "int block_size, int width) -> Tensor");
  m.def(
      "gdn_select_state_block_ids(Tensor block_table, Tensor accepted, "
      "int num_spec) -> Tensor");
  m.def(
      "gdn_check_spec_state(Tensor spec_ids, Tensor accepted, "
      "Tensor selectors, int num_spec, int pad_id) -> Tensor");
  m.def(
      "gdn_common_spec_plan(Tensor draft_tokens, Tensor query_lens, "
      "int reclassify_mixed) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(vllm_kv_cache, CPU, m) {
  m.impl("clip_prefix_hit_counts", TORCH_FN(clip_prefix_hit_counts));
  m.impl("clip_cover_hit_counts", TORCH_FN(clip_cover_hit_counts));
  m.impl("need_pages", TORCH_FN(need_pages_vec));
  m.impl("full_pages", TORCH_FN(full_pages_vec));
  m.impl("pages_to_allocate", TORCH_FN(pages_to_allocate_op));
  m.impl("mamba_align_pages_to_allocate",
         TORCH_FN(mamba_align_pages_to_allocate_op));
  m.impl("hybrid_group_pattern", TORCH_FN(hybrid_group_pattern_op));
  m.impl("hybrid_unify_max_page", TORCH_FN(hybrid_unify_max_page_op));
  m.impl("plan_page_class_pools", TORCH_FN(plan_page_class_pools_op));
  m.impl("eagle_group_flags", TORCH_FN(eagle_group_flags_op));
  m.impl("eagle_group_ids_fallback", TORCH_FN(eagle_group_ids_fallback_op));
  m.impl("eagle_drop_mamba_checkpoint",
         TORCH_FN(eagle_drop_mamba_checkpoint_op));
  m.impl("grouped_verify_tile_plan", TORCH_FN(grouped_verify_tile_plan_op));
  m.impl("gdn_gather_state_block_ids",
         TORCH_FN(gdn_gather_state_block_ids_op));
  m.impl("gdn_select_state_block_ids",
         TORCH_FN(gdn_select_state_block_ids_op));
  m.impl("gdn_check_spec_state", TORCH_FN(gdn_check_spec_state_op));
  m.impl("gdn_common_spec_plan", TORCH_FN(gdn_common_spec_plan_op));
}

// No tensor arguments: CPU kernel does not dispatch. Composite does.
TORCH_LIBRARY_IMPL(vllm_kv_cache, CompositeExplicitAutograd, m) {
  m.impl("mamba_prefill_clip", TORCH_FN(mamba_prefill_clip_op));
  m.impl("clip_prefill_lookahead", TORCH_FN(clip_prefill_lookahead_op));
  m.impl("clip_scheduled_tokens", TORCH_FN(clip_scheduled_tokens_op));
  m.impl("can_allocate_pages", TORCH_FN(can_allocate_pages_op));
  m.impl("rswa_gap_blocks", TORCH_FN(rswa_gap_blocks_op));
  m.impl("spec_step_pages", TORCH_FN(spec_step_pages_op));
  m.impl("draft_pad", TORCH_FN(draft_pad_op));
  m.impl("dflash2_selector_walk_plan",
         TORCH_FN(dflash2_selector_walk_plan_op));
  m.impl("dflash2_query_plan", TORCH_FN(dflash2_query_plan_op));
  m.impl("dflash_sm70_scales", TORCH_FN(dflash_sm70_scales_op));
  m.impl("dflash2_gdn_chain_parent_ids",
         TORCH_FN(dflash2_gdn_chain_parent_ids_op));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
