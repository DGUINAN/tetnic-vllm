// Strata's RouterLookahead (hidden-state router applied one layer early) vs the decide library's online expert-order models, on the
// same live decode: logs from the lab fork (STRATA_ROUTE_LOG): type 1 = lookahead top-k for layer l (made at layer l-1), type 0 = routed.
// Prequential: the blend scores layer l from what came before, then learns the truth. Recall = routed experts found among M predicted.
#include "replay_common.hpp"

struct Rec { int type, layer, step, nt, k; std::vector<int> ids; };
static std::vector<Rec> load_log(const std::string& path) {
  auto b = slurp(path);
  std::vector<Rec> out; size_t off = 0;
  while (off + 20 <= b.size()) {
    int h[5]; std::memcpy(h, &b[off], 20); off += 20;
    size_t n = static_cast<size_t>(h[3]) * h[4];
    if (off + 4 * n > b.size()) break;
    Rec r{h[0], h[1], h[2], h[3], h[4], std::vector<int>(n)};
    std::memcpy(r.ids.data(), &b[off], 4 * n); off += 4 * n;
    out.push_back(std::move(r));
  }
  return out;
}

static constexpr int F = 13;
struct Blend {
  double w[F] = {}; double lr = 0.02;
  double z(const double* x) const { double s = 0; for (int k = 0; k < F; ++k) s += w[k] * x[k]; return s; }
  void learn(const std::vector<double>& X, const std::vector<char>& y) {
    double g[F] = {};
    for (int b = 0; b < NE; ++b) { double e = (y[b] ? 1.0 : 0.0) - 1.0 / (1.0 + std::exp(-z(&X[b * F]))); for (int k = 0; k < F; ++k) g[k] += e * X[b * F + k]; }
    for (int k = 0; k < F; ++k) w[k] += lr * g[k] / K;
  }
};

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: route_lookahead_eval LOG_DIR\n"); return 2; }
  std::vector<std::string> names = {"agent", "code", "multi", "prose", "python"};
  const int Ms[3] = {10, 16, 24};
  std::printf("%-8s steps tokens | coverage | lookahead r@10 | blend(no lookahead) r@10 r@16 r@24 | blend+lookahead r@10 r@16 r@24 | union(look10 + blend10)\n", "workload");
  Blend carried;
  for (auto& n : names) {
    auto recs = load_log(std::string(argv[1]) + "/" + n + ".rl");
    // step -> layer -> list of per-token routed / predicted
    std::map<int, std::map<int, std::vector<std::vector<int>>>> A, P;
    std::map<int, int> ntok;
    for (auto& r : recs) {
      if (r.type == 0) { auto& v = A[r.step][r.layer]; for (int t = 0; t < r.nt; ++t) v.emplace_back(r.ids.begin() + t * r.k, r.ids.begin() + (t + 1) * r.k); ntok[r.step] = r.nt; }
      else P[r.step][r.layer].emplace_back(r.ids.begin(), r.ids.end());
    }
    SeqTables seq(NL, NE);
    Blend with = carried, without;   // 'with' starts from the weights carried over from earlier workloads; tables are always empty at start
    Blend withoutL; with = Blend{};
    std::vector<std::vector<double>> freq(NL, std::vector<double>(NE, 0.0));
    double look = 0, bw[3] = {}, bl[3] = {}, uni = 0; long cnt = 0, covered = 0, tokens = 0;
    std::vector<double> X(NE * F), X2(NE * F); std::vector<char> y(NE);
    for (auto& [step, layers] : A) {
      if (!layers.count(0)) continue;
      const int nt = static_cast<int>(layers[0].size());
      for (int t = 0; t < nt; ++t) {
        std::vector<std::vector<int>> round(NL);
        bool full = true;
        for (int l = 0; l < NL; ++l) { auto it = layers.find(l); if (it == layers.end() || (int)it->second.size() <= t) { full = false; break; } round[l] = it->second[t]; }
        if (!full) continue;
        ++tokens;
        for (int l = 2; l < NL; ++l) {
          const std::vector<int>* lk = nullptr;
          auto pit = P.find(step);
          if (pit != P.end()) { auto qit = pit->second.find(l); if (qit != pit->second.end() && (int)qit->second.size() == nt) lk = &qit->second[t]; }
          double fs = 0; for (double v : freq[l]) fs += v;
          std::vector<double> s_no(NE), s_lk(NE);
          std::vector<char> inlk(NE, 0);
          if (lk) for (int e : *lk) inlk[e] = 1;
          for (int b = 0; b < NE; ++b) {
            double fp = fs > 0 ? freq[l][b] / fs * K : 0.0;
            double s1 = seq.lag1(l, b), s2 = seq.lag2(l, b), c = seq.cur(l, b, round[l - 1]), c2 = seq.cur2(l, b, round[l - 2]), ct = seq.cur_top(l, b, round[l - 1][0]);
            double* x = &X[b * F];
            x[0] = 1; x[1] = fp; x[2] = std::sqrt(fp); x[3] = s1; x[4] = s2; x[5] = c; x[6] = c2; x[7] = ct; x[8] = std::sqrt(c); x[9] = std::sqrt(c2);
            x[10] = 0; x[11] = 0; x[12] = 0;
            std::memcpy(&X2[b * F], x, sizeof(double) * F);
            X2[b * F + 10] = inlk[b]; X2[b * F + 11] = lk ? 1.0 : 0.0;
            y[b] = 0;
            s_no[b] = without.z(x); s_lk[b] = with.z(&X2[b * F]);
          }
          for (int e : round[l]) y[e] = 1;
          if (tokens > 20) {
            auto recall = [&](const std::vector<double>& s, int M) {
              std::vector<int> idx(NE); std::iota(idx.begin(), idx.end(), 0);
              std::partial_sort(idx.begin(), idx.begin() + M, idx.end(), [&](int a, int b) { return s[a] > s[b]; });
              int h = 0; for (int i = 0; i < M; ++i) h += y[idx[i]]; return h;
            };
            for (int m = 0; m < 3; ++m) { bw[m] += recall(s_no, Ms[m]); bl[m] += recall(s_lk, Ms[m]); }
            if (lk) {
              int h = 0; for (int e : *lk) h += y[e]; look += h; ++covered;
              std::vector<int> idx(NE); std::iota(idx.begin(), idx.end(), 0);
              std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(), [&](int a, int b) { return s_no[a] > s_no[b]; });
              std::vector<char> u(inlk); for (int i = 0; i < 10; ++i) u[idx[i]] = 1;
              int hu = 0; for (int b = 0; b < NE; ++b) hu += (u[b] && y[b]); uni += hu;
            }
            ++cnt;
          }
          without.learn(X, y); with.learn(X2, y);
        }
        for (int l = 0; l < NL; ++l) { for (auto& v : freq[l]) v *= 0.98; for (int e : round[l]) freq[l][e] += 1.0; }
        seq.observe(round);
      }
    }
    const double d = static_cast<double>(cnt) * K, dc = std::max<double>(1, covered) * K;
    std::printf("%-8s %5zu %6ld | %.3f    | %.3f          | %.3f %.3f %.3f              | %.3f %.3f %.3f            | %.3f (on covered; lookahead alone %.3f)\n", n.c_str(), A.size(), tokens,
                static_cast<double>(covered) / std::max<long>(1, cnt), look / dc, bw[0] / d, bw[1] / d, bw[2] / d, bl[0] / d, bl[1] / d, bl[2] / d, uni / dc, look / dc);
  }
  return 0;
}
