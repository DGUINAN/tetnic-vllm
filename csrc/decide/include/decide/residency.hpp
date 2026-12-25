// Expert residency policy: which (layer, expert) pairs hold GPU slots. One DecisionContext per pair; per round:
//   begin_round(t, routed)  -- the fence: the predictor fills ReuseP for every pair, the victim queue is built
//   decide(missed)          -- the decide phase: for each missed pair, read its ReuseP and the next victim's, return swaps
//   end_round(t, routed)    -- outcome: the model learns, touch history updates
// The caller performs the copies (it owns the slots); `resident()` follows the swaps this class returned.
// Validated against tools/strata/policy_replay.py (tests/expert_residency_replay.cpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "decide/decide.hpp"
#include "decide/models.hpp"

namespace decide {

class ExpertResidencyPolicy {
 public:
  struct Swap { int evict; int admit; };   // pair ids = layer * experts + expert

  ExpertResidencyPolicy(int layers, int experts, const std::vector<int>& initial_resident, int horizon = 32, double tau = 0.05,
                        bool censor = false)
      : nl_(layers), ne_(experts), tau_(tau), model_(layers, experts, horizon, 0.05, censor), predictor_(model_),
        res_(static_cast<size_t>(layers) * experts, 0), key_(res_.size(), 0.0) {
    ctx_.reserve(res_.size());
    for (size_t i = 0; i < res_.size(); ++i) ctx_.emplace_back(i);
    for (int p : initial_resident) res_[p] = 1;
  }

  bool resident(int pair) const { return res_[pair] != 0; }

  void begin_round(int64_t t, const std::vector<int>& routed) {
    t_ = t;
    for (size_t i = 0; i < res_.size(); ++i) {
      predictor_.predict(ctx_[i], static_cast<uint64_t>(t), /*budget_us=*/1000000);
      key_[i] = ctx_[i].get(Field::ReuseP, static_cast<uint64_t>(t))->value;
    }
    std::vector<uint8_t> in_use(res_.size(), 0);
    for (int x : routed) in_use[x] = 1;
    queue_.clear();
    for (size_t i = 0; i < res_.size(); ++i)
      if (res_[i] && !in_use[i]) queue_.push_back(static_cast<int>(i));
    std::stable_sort(queue_.begin(), queue_.end(), [&](int a, int b) { return key_[a] < key_[b]; });
    qi_ = 0;
  }

  // missed: routed pairs that are not resident, in routing order. Returns the swaps to perform now (the rest stay CPU misses).
  std::vector<Swap> decide(const std::vector<int>& missed) {
    std::vector<Swap> out;
    for (int x : missed) {
      while (qi_ < queue_.size() && !res_[queue_[qi_]]) ++qi_;
      if (qi_ >= queue_.size()) break;
      int v = queue_[qi_];
      auto px = ctx_[x].get(Field::ReuseP, static_cast<uint64_t>(t_));
      auto pv = ctx_[v].get(Field::ReuseP, static_cast<uint64_t>(t_));
      if (px && pv && px->value - pv->value > tau_) {   // an absent answer is the hand rule: no change
        res_[v] = 0;
        res_[x] = 1;
        out.push_back({v, x});
      }
    }
    return out;
  }

  void end_round(int64_t t, const std::vector<int>& routed) { model_.end_round(routed, t); }

  const DecisionContext& context(int pair) const { return ctx_[pair]; }

 private:
  int nl_, ne_;
  double tau_;
  ExpertReuseModel model_;
  ExpertResidencyPredictor predictor_;
  std::vector<uint8_t> res_;
  std::vector<double> key_;
  std::vector<DecisionContext> ctx_;
  std::vector<int> queue_;
  size_t qi_ = 0;
  int64_t t_ = 0;
};

}  // namespace decide
