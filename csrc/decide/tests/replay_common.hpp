// Shared by the expert-residency replay tests: trace/profile loading, the replay state, and the policies.
#pragma once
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
constexpr int NL = 48, NE = 512, K = 10, TOT = NL * NE;
using Round = std::vector<int>;  // NL*K pair ids (position 0 of each layer)

static std::vector<char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::vector<Round> load_rounds(const std::string& path) {
  auto b = slurp(path);
  struct Rec { int layer; std::vector<int> ids; };
  std::vector<Rec> rec;
  size_t off = 0;
  while (off + 8 <= b.size()) {
    int l, k;
    std::memcpy(&l, &b[off], 4); std::memcpy(&k, &b[off + 4], 4); off += 8;
    Rec r{l, std::vector<int>(k)};
    std::memcpy(r.ids.data(), &b[off], 4 * static_cast<size_t>(k)); off += 8 * static_cast<size_t>(k);
    rec.push_back(std::move(r));
  }
  std::vector<Round> out;
  size_t i = NL;  // first 48 records are the first position
  while (i < rec.size()) {
    size_t n = 1;
    while (i + n < rec.size() && rec[i + n].layer == 0) ++n;
    if (i + n * NL > rec.size()) break;
    Round R(NL * K);
    for (int l = 0; l < NL; ++l)
      for (int j = 0; j < K; ++j) R[l * K + j] = l * NE + rec[i + l * n].ids[j];
    out.push_back(std::move(R));
    i += n * NL;
  }
  return out;
}

static std::vector<int> read_profile(const std::string& path, int n) {
  auto b = slurp(path);
  uint32_t cnt; std::memcpy(&cnt, &b[4 + 16], 4);
  std::vector<int> out;
  for (uint32_t i = 0; i < std::min<uint32_t>(cnt, n); ++i) {
    uint16_t l, e; std::memcpy(&l, &b[24 + 4 * i], 2); std::memcpy(&e, &b[24 + 4 * i + 2], 2);
    out.push_back(l * NE + e);
  }
  return out;
}

struct Result {
  double hit, swaps_per_round, cost;
  double early_hit = 0;               // hit rate over the first 50 rounds
  long hits = 0, misses = 0, swaps = 0;   // raw counts, so results of several streams can be combined
};

struct Replay {
  std::vector<uint8_t> res = std::vector<uint8_t>(TOT, 0);
  std::vector<int64_t> last = std::vector<int64_t>(TOT, -1000000);
  std::vector<int> queue; size_t qi = 0;
  long hits = 0, misses = 0, swaps = 0;

  void begin_round(const Round& ids, const std::vector<double>& key) {
    std::vector<uint8_t> routed(TOT, 0);
    for (int x : ids) routed[x] = 1;
    queue.clear();
    for (int i = 0; i < TOT; ++i) if (res[i] && !routed[i]) queue.push_back(i);
    std::stable_sort(queue.begin(), queue.end(), [&](int a, int b) { return key[a] < key[b]; });
    qi = 0;
  }
  static constexpr long CAP = 4126;   // GPU slots (Strata's production budget)
  long nres = 0;
  void init_from(const std::vector<int>& init) { for (int p : init) { res[p] = 1; ++nres; } }
  bool has_free() const { return nres < CAP; }
  void admit_free(int x) { res[x] = 1; ++nres; ++swaps; }
  int victim() { while (qi < queue.size() && !res[queue[qi]]) ++qi; return qi < queue.size() ? queue[qi] : -1; }
  void swap_in(int v, int x) { res[v] = 0; res[x] = 1; ++swaps; }
  Result result(size_t rounds) const {
    double n = static_cast<double>(hits + misses);
    return {hits / n, static_cast<double>(swaps) / rounds, (misses + swaps) / n, 0.0, hits, misses, swaps};
  }
};

static Result run_admit2(const std::vector<Round>& stream, const std::vector<int>& init, int win = 24) {
  Replay rp; rp.init_from(init);
  std::unordered_map<int, int64_t> seen;
  long eh = 0, em = 0;
  for (size_t t = 0; t < stream.size(); ++t) {
    const long h0 = rp.hits, m0 = rp.misses;
    const Round& ids = stream[t];
    std::vector<double> key(TOT);
    for (int i = 0; i < TOT; ++i) key[i] = static_cast<double>(rp.last[i]);
    rp.begin_round(ids, key);
    std::vector<int> missed;
    for (int x : ids) { if (rp.res[x]) ++rp.hits; else { ++rp.misses; missed.push_back(x); } }
    for (int x : missed) {
      int64_t pt = seen.count(x) ? seen[x] : -1000000000LL; seen[x] = static_cast<int64_t>(t);
      if (static_cast<int64_t>(t) - pt <= win) {
        if (rp.has_free()) rp.admit_free(x);
        else if (int v = rp.victim(); v >= 0) rp.swap_in(v, x);
      }
    }
    for (int x : ids) rp.last[x] = static_cast<int64_t>(t);
    if (t < 50) { eh += rp.hits - h0; em += rp.misses - m0; }
  }
  Result r = rp.result(stream.size());
  r.early_hit = (eh + em) ? static_cast<double>(eh) / (eh + em) : 0.0;
  return r;
}

struct CalibReport { Calibration all, near_decision; };

static Result run_model(const std::vector<Round>& stream, const std::vector<int>& init, int horizon, double tau,
                        CalibReport* rep = nullptr, bool censor = false, double gf = 0.90, bool seq = false) {
  std::vector<std::vector<float>> Pround;                 // P(reuse) for every pair, per round (calibration only)
  std::vector<std::vector<int>> touches(rep ? TOT : 0);   // rounds in which each pair was routed
  std::vector<std::vector<int>> considered;               // pairs that took part in a decision, per round
  Replay rp; rp.init_from(init);
  ExpertReuseModel model(NL, NE, horizon, 0.05, censor, gf, seq);
  ExpertResidencyPredictor predictor(model);
  std::vector<DecisionContext> ctx;
  ctx.reserve(TOT);
  for (int i = 0; i < TOT; ++i) ctx.emplace_back(i);
  long eh = 0, em = 0;
  for (size_t ti = 0; ti < stream.size(); ++ti) {
    const long h0 = rp.hits, m0 = rp.misses;
    const uint64_t t = ti;
    const Round& ids = stream[ti];
    // ---- predict phase (the fence): fill every pair's ReuseP
    std::vector<double> key(TOT);
    for (int i = 0; i < TOT; ++i) { predictor.predict(ctx[i], t, /*budget_us=*/1000000); key[i] = ctx[i].get(Field::ReuseP, t)->value; }
    if (rep) {
      Pround.emplace_back(key.begin(), key.end());
      considered.emplace_back();
      for (int x : ids) touches[x].push_back(static_cast<int>(t));
    }
    // ---- decide phase: read the answers
    rp.begin_round(ids, key);
    std::vector<int> missed;
    for (int x : ids) { if (rp.res[x]) ++rp.hits; else { ++rp.misses; missed.push_back(x); } }
    for (int x : missed) {
      if (rp.has_free()) { rp.admit_free(x); continue; }
      int v = rp.victim();
      if (v < 0) break;
      if (rep) { considered.back().push_back(x); considered.back().push_back(v); }
      auto px = ctx[x].get(Field::ReuseP, t), pv = ctx[v].get(Field::ReuseP, t);
      if (px && pv && px->value - pv->value > tau) rp.swap_in(v, x);   // absent answer = hand rule = no change
    }
    model.end_round(std::vector<int>(ids.begin(), ids.end()), static_cast<int64_t>(t));
    for (int x : ids) rp.last[x] = static_cast<int64_t>(t);
    if (ti < 50) { eh += rp.hits - h0; em += rp.misses - m0; }
  }
  if (rep) {   // label = the pair is routed again in rounds [t, t+H); rounds near the end are censored
    auto touched = [&](int pair, int t) {   // routed again in rounds (t, t+H]
      auto& v = touches[pair];
      auto it = std::upper_bound(v.begin(), v.end(), t);
      return it != v.end() && *it <= t + horizon;
    };
    for (size_t t = 0; t + horizon < stream.size(); ++t) {
      for (int i = 0; i < TOT; i += 7) rep->all.add(Pround[t][i], touched(i, static_cast<int>(t)));
      for (int i : considered[t]) rep->near_decision.add(Pround[t][i], touched(i, static_cast<int>(t)));
    }
  }
  Result r = rp.result(stream.size());
  r.early_hit = (eh + em) ? static_cast<double>(eh) / (eh + em) : 0.0;
  return r;
}

