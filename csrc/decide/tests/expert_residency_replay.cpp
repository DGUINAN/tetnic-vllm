// Expert residency through DecisionContext, replayed on Strata `--dump-routing` traces (Flash-Next decode stream).
// Same trace parser, same policies and same model as tools/strata/policy_replay.py; the numbers must match it.
// predict phase = once per round at the fence (ExpertResidencyPredictor writes Field::ReuseP into each pair's context);
// decide phase = on each miss, read ReuseP of the candidate and the victim from their contexts.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "decide/decide.hpp"
#include "decide/models.hpp"
#include "decide/residency.hpp"

using namespace decide;
#include "replay_common.hpp"

// The packaged policy class must give the same answers as the hand-wired loop above.
static Result run_policy_class(const std::vector<Round>& stream, const std::vector<int>& init, int horizon, double tau) {
  ExpertResidencyPolicy pol(NL, NE, init, horizon, tau);
  long hits = 0, misses = 0, swaps = 0;
  for (size_t t = 0; t < stream.size(); ++t) {
    const Round& ids = stream[t];
    pol.begin_round(static_cast<int64_t>(t), ids);
    std::vector<int> missed;
    for (int x : ids) { if (pol.resident(x)) ++hits; else { ++misses; missed.push_back(x); } }
    swaps += static_cast<long>(pol.decide(missed).size());
    pol.end_round(static_cast<int64_t>(t), ids);
  }
  double n = static_cast<double>(hits + misses);
  return {hits / n, static_cast<double>(swaps) / stream.size(), (misses + swaps) / n};
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: expert_residency_replay TRACE_DIR\n"); return 2; }
  std::string dir = argv[1];
  std::map<std::string, std::vector<Round>> W;
  for (const char* n : {"agent", "code", "multi", "prose", "python"}) W[n] = load_rounds(dir + "/" + n + ".route");
  std::vector<Round> stream;
  for (const char* n : {"code", "python", "prose", "agent", "multi", "code", "agent"})
    stream.insert(stream.end(), W[n].begin(), W[n].end());
  auto init = read_profile(dir + "/expert-profile.bin", 4126);
  std::printf("rounds %zu, init %zu pairs\n", stream.size(), init.size());

  struct Want { const char* name; Result got; Result want; };
  std::vector<Want> rows = {
      {"admit2 win24 + LRU", run_admit2(stream, init), {0.738, 44.9, 0.356}},
      {"logistic tau=0.05 evict=model", run_model(stream, init, 32, 0.05), {0.710, 26.7, 0.346}},
      {"logistic tau=0.10 evict=model", run_model(stream, init, 32, 0.10), {0.697, 21.7, 0.348}},
      {"ExpertResidencyPolicy tau=0.05", run_policy_class(stream, init, 32, 0.05), {0.710, 26.7, 0.346}},
  };
  CalibReport rep;
  run_model(stream, init, 32, 0.05, &rep);
  std::printf("calibration of ReuseP (label: routed again within the 32 rounds after this one): "
              "all pairs (1 in 7 sampled) n=%llu ECE %.3f; pairs in a decision (candidate and victim) n=%llu ECE %.3f\n",
              static_cast<unsigned long long>(rep.all.count()), rep.all.ece(),
              static_cast<unsigned long long>(rep.near_decision.count()), rep.near_decision.ece());
  for (const auto* c : {&rep.all, &rep.near_decision}) {
    std::printf("  reliability (%s): bin  n  mean_p  observed\n", c == &rep.all ? "all pairs" : "decision pairs");
    for (int b = 0; b < Calibration::kBins; ++b) { auto x = c->bin(b); if (x.n) std::printf("    %d  %9llu  %.3f  %.3f\n", b, static_cast<unsigned long long>(x.n), x.mean_p, x.freq); }
  }
  {
    CalibReport rc;
    Result r = run_model(stream, init, 32, 0.05, &rc, /*censor=*/true);
    std::printf("censored-negatives variant (tau 0.05): hit %.3f swaps/rd %.1f cost %.3f | ECE all %.3f, decision pairs %.3f\n", r.hit,
                r.swaps_per_round, r.cost, rc.all.ece(), rc.near_decision.ece());
    for (int b = 0; b < Calibration::kBins; ++b) { auto x = rc.near_decision.bin(b); if (x.n) std::printf("    decision bin %d  n %llu  mean_p %.3f  observed %.3f\n", b, static_cast<unsigned long long>(x.n), x.mean_p, x.freq); }
  }
  int bad = 0;
  for (auto& r : rows) {
    bool ok = std::abs(r.got.hit - r.want.hit) < 0.0015 && std::abs(r.got.swaps_per_round - r.want.swaps_per_round) < 0.15 &&
              std::abs(r.got.cost - r.want.cost) < 0.0015;
    std::printf("%-32s hit %.3f swaps/rd %5.1f cost %.3f   (python: %.3f %5.1f %.3f)  %s\n", r.name, r.got.hit,
                r.got.swaps_per_round, r.got.cost, r.want.hit, r.want.swaps_per_round, r.want.cost, ok ? "MATCH" : "MISMATCH");
    bad += !ok;
  }
  std::printf(bad ? "expert_residency_replay: %d MISMATCH\n" : "expert_residency_replay: PASS\n", bad);
  return bad ? 1 : 0;
}
