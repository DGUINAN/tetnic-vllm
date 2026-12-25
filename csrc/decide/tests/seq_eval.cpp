// Order-aware expert inputs (Daniel 10-12): do recent experts in order + the current expert help, fully online?
//  A: residency replay, baseline 4-feature logistic vs + lag-1/lag-2 successor features (same configs, empty and shipped starts).
//  B: next-token prediction per layer (prequential, starts empty): recall of the 10 routed experts in the top-10 of a score, for
//     decayed frequency | lag1 | lag2 | cur (previous layer, same token) | combinations.
#include "replay_common.hpp"

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: seq_eval TRACE_DIR\n"); return 2; }
  std::string dir = argv[1];
  std::vector<std::string> names = {"agent", "code", "multi", "prose", "python"};
  auto shipped = read_profile(dir + "/expert-profile.bin", 4126);
  std::map<std::string, std::vector<Round>> W;
  for (auto& n : names) W[n] = load_rounds(dir + "/" + n + ".route");

  std::printf("A residency: hit/early50/cost   (h32 tau.05 censor)\n%-8s %-8s | %-22s | %-22s\n", "workload", "start", "baseline", "+ sequence features");
  for (auto& n : names) for (int si = 0; si < 2; ++si) {
    const std::vector<int> init = si ? shipped : std::vector<int>{};
    Result a = run_model(W[n], init, 32, 0.05, nullptr, true, 0.90, false);
    Result b = run_model(W[n], init, 32, 0.05, nullptr, true, 0.90, true);
    std::printf("%-8s %-8s | %.3f %.3f %.3f        | %.3f %.3f %.3f\n", n.c_str(), si ? "shipped" : "empty", a.hit, a.early_hit, a.cost, b.hit, b.early_hit, b.cost);
  }

  std::printf("\nB next-round recall@10 per layer, prequential from empty (mean over layers 1..47; fully online)\n");
  std::printf("%-8s | freq    lag1    lag2    cur     lag1+lag2  freq+lag1  freq+lag1+cur  all\n", "workload");
  for (auto& n : names) {
    SeqTables seq(NL, NE);
    std::vector<std::vector<double>> freq(NL, std::vector<double>(NE, 0.0));
    double hit[8] = {}; long cnt = 0;
    const auto& R = W[n];
    for (size_t t = 0; t < R.size(); ++t) {
      std::vector<std::vector<int>> round(NL);
      for (int l = 0; l < NL; ++l) for (int j = 0; j < K; ++j) round[l].push_back(R[t][l * K + j] % NE);
      if (t >= 20) for (int l = 1; l < NL; ++l) {
        std::vector<double> sc[8];
        for (auto& v : sc) v.assign(NE, 0.0);
        for (int b = 0; b < NE; ++b) {
          double f = freq[l][b], s1 = seq.lag1(l, b), s2 = seq.lag2(l, b), c = seq.cur(l, b, round[l - 1]);
          sc[0][b] = f; sc[1][b] = s1; sc[2][b] = s2; sc[3][b] = c;
          sc[4][b] = s1 + s2; sc[5][b] = f * 0.0 + s1 + 0.0; sc[6][b] = 0; sc[7][b] = s1 + s2 + c;
        }
        // normalised blends: frequency as a probability, successor scores already are
        double fs = 0; for (double v : freq[l]) fs += v;
        for (int b = 0; b < NE; ++b) {
          double fp = fs > 0 ? freq[l][b] / fs * K : 0.0;
          sc[5][b] = fp + sc[1][b];
          sc[6][b] = fp + sc[1][b] + sc[3][b];
          sc[7][b] = fp + sc[1][b] + sc[2][b] + sc[3][b];
        }
        for (int m = 0; m < 8; ++m) {
          std::vector<int> idx(NE); std::iota(idx.begin(), idx.end(), 0);
          std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return sc[m][a] > sc[m][b]; });
          int h = 0; for (int i = 0; i < K; ++i) for (int e : round[l]) if (e == idx[i]) { ++h; break; }
          hit[m] += h;
        }
        ++cnt;
      }
      for (int l = 0; l < NL; ++l) { for (auto& v : freq[l]) v *= 0.98; for (int e : round[l]) freq[l][e] += 1.0; }
      seq.observe(round);
    }
    const double d = static_cast<double>(cnt) * K;
    std::printf("%-8s | %.3f   %.3f   %.3f   %.3f   %.3f      %.3f      %.3f          %.3f\n", n.c_str(), hit[0] / d, hit[1] / d, hit[2] / d, hit[3] / d,
                hit[4] / d, hit[5] / d, hit[6] / d, hit[7] / d);
  }
  return 0;
}
