// Order-aware expert statistics, fully online (starts empty, bounded memory, exponential forgetting).
// Per layer: successor tables "expert a routed `lag` rounds ago -> expert b routed now" (lag 1, 2) and the in-round table
// "expert a routed at layer l-1 -> expert b routed at layer l" (the current expert). Entries are decayed counts; the score of b
// given a set A is the mean over a in A of P(b | a) = T[a][b] / N[a]. Memory: 3 tables of layers*experts*experts floats.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

namespace decide {

class SeqTables {
 public:
  SeqTables(int layers, int experts, double decay = 0.998)
      : nl_(layers), ne_(experts), inv_decay_(1.0 / decay),
        t1_(tsz(), 0.f), t2_(tsz(), 0.f), tc_(tsz(), 0.f), tc2_(tsz(), 0.f), tt_(tsz(), 0.f), n1_(nsz(), 0.f), n2_(nsz(), 0.f), nc_(nsz(), 0.f), nc2_(nsz(), 0.f), nt_(nsz(), 0.f),
        p1_(layers), p2_(layers), cur_(layers) {}

  // Call once per round with the routed experts per layer (local indices 0..experts-1), after the round's decisions.
  void observe(const std::vector<std::vector<int>>& round) {
    inc_ *= inv_decay_;
    if (inc_ > 1e15) rescale();
    const float w = static_cast<float>(inc_);
    for (int l = 0; l < nl_; ++l) {
      const auto& now = round[l];
      for (int a : p1_[l]) { n1_[ni(l, a)] += w; for (int b : now) t1_[ti(l, a, b)] += w; }
      for (int a : p2_[l]) { n2_[ni(l, a)] += w; for (int b : now) t2_[ti(l, a, b)] += w; }
      if (l > 0)
        for (int a : round[l - 1]) { nc_[ni(l, a)] += w; for (int b : now) tc_[ti(l, a, b)] += w; }
      if (l > 1)
        for (int a : round[l - 2]) { nc2_[ni(l, a)] += w; for (int b : now) tc2_[ti(l, a, b)] += w; }
      if (l > 0 && !round[l - 1].empty()) {   // the first-listed expert of the previous layer (highest router weight)
        int a = round[l - 1][0]; nt_[ni(l, a)] += w; for (int b : now) tt_[ti(l, a, b)] += w;
      }
    }
    for (int l = 0; l < nl_; ++l) { p2_[l] = p1_[l]; p1_[l] = round[l]; }
  }

  // P(b at layer l in the next round | experts of the last round / two rounds ago). 0 while nothing is known.
  double lag1(int l, int b) const { return mean(l, b, p1_[l], t1_, n1_); }
  double lag2(int l, int b) const { return mean(l, b, p2_[l], t2_, n2_); }
  // P(b at layer l | the experts already routed at layer l-1 in this round).
  double cur(int l, int b, const std::vector<int>& prev_layer_now) const { return l > 0 ? mean(l, b, prev_layer_now, tc_, nc_) : 0.0; }

 // P(b at layer l | the experts routed two layers back / the previous layer's first-listed expert), same token.
  double cur2(int l, int b, const std::vector<int>& two_back_now) const { return l > 1 ? mean(l, b, two_back_now, tc2_, nc2_) : 0.0; }
  double cur_top(int l, int b, int top_prev) const { return l > 0 ? mean(l, b, std::vector<int>{top_prev}, tt_, nt_) : 0.0; }

 private:
  size_t tsz() const { return static_cast<size_t>(nl_) * ne_ * ne_; }
  size_t nsz() const { return static_cast<size_t>(nl_) * ne_; }
  size_t ti(int l, int a, int b) const { return (static_cast<size_t>(l) * ne_ + a) * ne_ + b; }
  size_t ni(int l, int a) const { return static_cast<size_t>(l) * ne_ + a; }
  double mean(int l, int b, const std::vector<int>& A, const std::vector<float>& T, const std::vector<float>& N) const {
    if (A.empty()) return 0.0;
    double s = 0;
    for (int a : A) { float n = N[ni(l, a)]; if (n > 0.f) s += T[ti(l, a, b)] / n; }
    return s / static_cast<double>(A.size());
  }
  void rescale() {
    const float f = static_cast<float>(1.0 / inc_);
    for (auto* v : {&t1_, &t2_, &tc_, &tc2_, &tt_, &n1_, &n2_, &nc_, &nc2_, &nt_}) for (auto& x : *v) x *= f;
    inc_ = 1.0;
  }

  int nl_, ne_;
  double inv_decay_, inc_ = 1.0;
  std::vector<float> t1_, t2_, tc_, tc2_, tt_, n1_, n2_, nc_, nc2_, nt_;
  std::vector<std::vector<int>> p1_, p2_, cur_;
};

}  // namespace decide
