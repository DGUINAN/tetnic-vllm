// Adaptive-model experiments on the five Flash-Next decode traces (no dumps needed beyond these, no Strata downtime):
//  E1 cold start: each workload alone, initial set = empty | shipped profile | top-N of the OTHER workloads.
//  E2 robustness: pick the configuration on 3 workloads, score it on the 2 held out, over all 10 splits.
#include "replay_common.hpp"

static std::vector<int> topn_of(const std::vector<std::vector<Round>*>& ws, int n) {
  std::vector<long> c(TOT, 0);
  for (auto* w : ws) for (auto& r : *w) for (int x : r) ++c[x];
  std::vector<int> idx(TOT); std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return c[a] > c[b]; });
  idx.resize(n); return idx;
}
static Result combine(const std::vector<Result>& rs) {
  Result o{}; for (auto& r : rs) { o.hits += r.hits; o.misses += r.misses; o.swaps += r.swaps; }
  double n = static_cast<double>(o.hits + o.misses);
  o.hit = o.hits / n; o.cost = (o.misses + o.swaps) / n; return o;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: expert_sweep TRACE_DIR\n"); return 2; }
  std::string dir = argv[1];
  std::vector<std::string> names = {"agent", "code", "multi", "prose", "python"};
  std::map<std::string, std::vector<Round>> W;
  for (auto& n : names) W[n] = load_rounds(dir + "/" + n + ".route");
  auto shipped = read_profile(dir + "/expert-profile.bin", 4126);

  std::printf("E1 cold start (each workload alone; hit over all rounds / over the first 50 rounds; cost = (misses+copies)/pair)\n");
  std::printf("%-8s %-22s | %-24s | %-24s\n", "workload", "initial set", "admit2 hit/early/cost", "logistic tau.05 hit/early/cost/swaps");
  for (auto& n : names) {
    std::vector<std::vector<Round>*> others;
    for (auto& m : names) if (m != n) others.push_back(&W[m]);
    std::vector<std::pair<std::string, std::vector<int>>> inits = {{"empty", {}}, {"shipped profile", shipped}, {"top-N of other 4", topn_of(others, 4126)}};
    for (auto& [iname, init] : inits) {
      Result a = run_admit2(W[n], init);
      Result m = run_model(W[n], init, 32, 0.05, nullptr, /*censor=*/true);
      std::printf("%-8s %-22s | %.3f %.3f %.3f          | %.3f %.3f %.3f %5.1f\n", n.c_str(), iname.c_str(), a.hit, a.early_hit, a.cost,
                  m.hit, m.early_hit, m.cost, m.swaps_per_round);
    }
  }

  struct Cfg { int horizon; double tau; bool censor; double gf; };
  std::vector<Cfg> grid;
  for (int h : {16, 32, 64}) for (double tau : {0.02, 0.05, 0.1, 0.2}) for (bool c : {false, true}) grid.push_back({h, tau, c, 0.90});
  std::map<std::string, std::vector<Result>> R;       // workload -> result per config (shipped init)
  std::map<std::string, Result> A;                    // workload -> admit2
  for (auto& n : names) {
    A[n] = run_admit2(W[n], shipped);
    for (auto& g : grid) R[n].push_back(run_model(W[n], shipped, g.horizon, g.tau, nullptr, g.censor, g.gf));
  }
  std::printf("\nE2 robustness: configuration chosen on 3 workloads (lowest combined cost), scored on the other 2; shipped-profile start\n");
  std::printf("%-22s %-28s | dev cost | test cost: chosen   fixed(h32,tau.05,cens)  admit2   | gain vs admit2\n", "held-out pair", "chosen config");
  int gi_fixed = 0; for (size_t i = 0; i < grid.size(); ++i) if (grid[i].horizon == 32 && grid[i].tau == 0.05 && grid[i].censor) gi_fixed = static_cast<int>(i);
  double sum_gain = 0, sum_gain_fixed = 0; int cnt = 0;
  for (size_t a = 0; a < names.size(); ++a) for (size_t b = a + 1; b < names.size(); ++b) {
    std::vector<std::string> dev, test = {names[a], names[b]};
    for (size_t k = 0; k < names.size(); ++k) if (k != a && k != b) dev.push_back(names[k]);
    int best = 0; double bc = 1e9;
    for (size_t gi = 0; gi < grid.size(); ++gi) {
      std::vector<Result> rs; for (auto& d : dev) rs.push_back(R[d][gi]);
      double c = combine(rs).cost; if (c < bc) { bc = c; best = static_cast<int>(gi); }
    }
    std::vector<Result> tc, tf, ta; for (auto& t : test) { tc.push_back(R[t][best]); tf.push_back(R[t][gi_fixed]); ta.push_back(A[t]); }
    double c1 = combine(tc).cost, c2 = combine(tf).cost, c3 = combine(ta).cost;
    sum_gain += c3 - c1; sum_gain_fixed += c3 - c2; ++cnt;
    char cfg[64]; std::snprintf(cfg, sizeof cfg, "h%d tau%.2f %s", grid[best].horizon, grid[best].tau, grid[best].censor ? "cens" : "plain");
    std::printf("%-10s+%-11s %-28s | %.3f    | %.3f              %.3f                    %.3f   | %+.3f / %+.3f\n", test[0].c_str(), test[1].c_str(), cfg,
                bc, c1, c2, c3, c3 - c1, c3 - c2);
  }
  std::printf("mean cost gain vs admit2 over the 10 held-out pairs: chosen %+.4f   fixed default %+.4f   (positive = adaptive model cheaper)\n",
              sum_gain / cnt, sum_gain_fixed / cnt);
  return 0;
}
