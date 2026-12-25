// Classic (cheap, online) models that write into a DecisionContext. Validated against tools/strata/policy_replay.py.
#pragma once
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "decide/decide.hpp"
#include "decide/seq.hpp"

namespace decide {

// P(a (layer, expert) pair is touched again within `horizon` rounds), from two decayed counters per pair, a per-layer reuse
// rate and an online 4-weight logistic fit. The model of Phase 0b in STRATA-PLAN.md (the "logit" policy).
class ExpertReuseModel {
 public:
  // censor: also learn a "no" for a pair that is not routed again within the horizon (without it the model only ever sees
  // pairs that did come back, and over-estimates reuse; the Python replay has no such variant).
  ExpertReuseModel(int layers, int experts, int horizon, double lr = 0.05, bool censor = false, double fast_decay = 0.90, bool seq = false)
      : nl_(layers), ne_(experts), horizon_(horizon), lr_(lr), censor_(censor),
        gf_(fast_decay), gs_(1.0 - 1.0 / (2.0 * horizon)),
        f_(static_cast<size_t>(layers) * experts, 0.0), s_(f_.size(), 0.0), t_(f_.size(), 0),
        last_(f_.size(), -1000000), lt_(layers, 1.0), ln_(layers, 4.0),
        snap_x_(f_.size() * D, 0.0), snap_t_(f_.size(), 0), snap_has_(f_.size(), 0) {
    if (seq) seq_ = std::make_unique<SeqTables>(layers, experts);
  }

  int pairs() const { return nl_ * ne_; }

  // P(reuse) for one pair as of round t, using state before this round's touches.
  double score(int pair, int64_t t) const {
    double x[D];
    features(pair, t, 0.0, x);
    seq_features(pair, x);
    return p(x);
  }

  // After the round's decisions: learn from pairs touched again, then record this round's touches.
  void end_round(const std::vector<int>& ids, int64_t t, const std::vector<float>* counts = nullptr) {
    std::vector<double> X;
    std::vector<double> y;
    for (int id : ids)
      if (snap_has_[id]) {
        X.insert(X.end(), &snap_x_[static_cast<size_t>(id) * D], &snap_x_[static_cast<size_t>(id) * D] + D);
        y.push_back((t - snap_t_[id] <= horizon_) ? 1.0 : 0.0);
      }
    if (censor_) {
      // snapshots taken `horizon` rounds ago that were not refreshed since: not routed again in (s, s+H] -> label 0
      if (static_cast<int64_t>(by_round_.size()) >= horizon_) {
        for (int id : by_round_[by_round_.size() - horizon_])
          if (snap_has_[id] && snap_t_[id] == t - horizon_) {
            bool touched_now = false;
            for (int j : ids) if (j == id) { touched_now = true; break; }
            if (touched_now) continue;
            X.insert(X.end(), &snap_x_[static_cast<size_t>(id) * D], &snap_x_[static_cast<size_t>(id) * D] + D);
            y.push_back(0.0);
            snap_has_[id] = 0;
          }
      }
    }
    if (!y.empty()) fit(X, y);
    if (censor_) by_round_.push_back(ids);
    for (size_t ii = 0; ii < ids.size(); ++ii) {  // features with +w on both counters, layer rate before this round's update
      const int id = ids[ii];
      features(id, t, counts ? static_cast<double>((*counts)[ii]) : 1.0, &snap_x_[static_cast<size_t>(id) * D]);
      snap_t_[id] = t;
      snap_has_[id] = 1;
    }
    for (int id : ids) {
      int l = id / ne_;
      lt_[l] += (t - last_[id] <= horizon_) ? 1.0 : 0.0;
      ln_[l] += 1.0;
    }
    for (size_t ii = 0; ii < ids.size(); ++ii) {
      const int id = ids[ii];
      const double w = counts ? static_cast<double>((*counts)[ii]) : 1.0;     // how often it was routed in this interval
      double dt = static_cast<double>(t - t_[id]);
      f_[id] = f_[id] * std::pow(gf_, dt) + w;
      s_[id] = s_[id] * std::pow(gs_, dt) + w;
      t_[id] = t;
      last_[id] = t;
    }
    if (seq_) {   // order-aware tables learn this round, then the snapshot gets the features the next prediction will see
      std::vector<std::vector<int>> round(nl_);
      for (int id : ids) round[id / ne_].push_back(id % ne_);
      seq_->observe(round);
      for (int id : ids) seq_features(id, &snap_x_[static_cast<size_t>(id) * D]);
    }
  }

  const double* weights() const { return w_; }

 private:
  static constexpr int D = 6;   // bias, fast, slow, layer rate, lag-1 successor, lag-2 successor
  void seq_features(int pair, double* x) const {
    x[4] = x[5] = 0.0;
    if (!seq_) return;
    x[4] = seq_->lag1(pair / ne_, pair % ne_);
    x[5] = seq_->lag2(pair / ne_, pair % ne_);
  }
  const SeqTables* seq_tables() const { return seq_.get(); }
  void features(int pair, int64_t t, double plus, double* x) const {
    double dt = static_cast<double>(t - t_[pair]);
    double fa = f_[pair] * std::pow(gf_, dt) + plus;
    double sa = s_[pair] * std::pow(gs_, dt) + plus;
    int l = pair / ne_;
    x[0] = 1.0;
    x[1] = std::log1p(fa);
    x[2] = std::log1p(sa);
    x[3] = lt_[l] / ln_[l];
    x[4] = x[5] = 0.0;
  }
  double p(const double* x) const {
    double z = 0;
    for (int k = 0; k < D; ++k) z += x[k] * w_[k];
    return 1.0 / (1.0 + std::exp(-z));
  }
  void fit(const std::vector<double>& X, const std::vector<double>& y) {
    size_t n = y.size();
    double g[D] = {};
    for (size_t i = 0; i < n; ++i) {
      double e = y[i] - p(&X[i * D]);
      for (int k = 0; k < D; ++k) g[k] += e * X[i * D + k];
    }
    for (int k = 0; k < D; ++k) w_[k] += lr_ * (g[k] / static_cast<double>(n)) * 4.0;
  }

  int nl_, ne_, horizon_;
  double lr_;
  bool censor_;
  double gf_, gs_;
  std::vector<std::vector<int>> by_round_;
  std::vector<double> f_, s_;
  std::vector<int64_t> t_, last_;
  std::vector<double> lt_, ln_;
  std::vector<double> snap_x_;
  std::vector<int64_t> snap_t_;
  std::vector<uint8_t> snap_has_;
  double w_[D] = {};
  std::unique_ptr<SeqTables> seq_;
};

// Writes Field::ReuseP into a pair's context (subject = pair index). Run once per round at the fence, before decisions.
class ExpertResidencyPredictor : public Predictor {
 public:
  explicit ExpertResidencyPredictor(ExpertReuseModel& m) : m_(m) {}
  bool predict(DecisionContext& ctx, uint64_t now, uint32_t /*budget_us*/) override {
    ctx.set(Field::ReuseP, m_.score(static_cast<int>(ctx.subject()), static_cast<int64_t>(now)), 1.0, Source::Classic, now);
    return true;
  }

 private:
  ExpertReuseModel& m_;
};

}  // namespace decide
