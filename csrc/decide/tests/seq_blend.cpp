// Learned online blend for next-layer prefetch (Daniel 10-12): which experts will layer l route for THIS token, given what the
// previous layers of this token routed (current expert), the last rounds in order, and recent frequency. Prequential, from empty.
// Metric: recall of the 10 routed experts when the top-M scored experts are prefetched (M = 10, 16, 24), per layer, mean over layers 1..47.
#include "replay_common.hpp"

static constexpr int F = 10;   // features per candidate
struct Blend {
  double w[F] = {};
  double lr;
  explicit Blend(double lr_) : lr(lr_) {}
  double z(const double* x) const { double s = 0; for (int k = 0; k < F; ++k) s += w[k] * x[k]; return s; }
  void learn(const std::vector<double>& X, const std::vector<char>& y, int nb) {
    double g[F] = {};
    for (int b = 0; b < nb; ++b) {
      double p = 1.0 / (1.0 + std::exp(-z(&X[b * F])));
      double e = (y[b] ? 1.0 : 0.0) - p;
      for (int k = 0; k < F; ++k) g[k] += e * X[b * F + k];
    }
    for (int k = 0; k < F; ++k) w[k] += lr * g[k] / K;   // normalised by positives, so negatives (502/layer) do not swamp
  }
};

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: seq_blend TRACE_DIR\n"); return 2; }
  std::string dir = argv[1];
  std::vector<std::string> names = {"agent", "code", "multi", "prose", "python"};
  std::map<std::string, std::vector<Round>> W;
  for (auto& n : names) W[n] = load_rounds(dir + "/" + n + ".route");
  const int Ms[3] = {10, 16, 24};
  std::printf("recall@M (M experts prefetched per layer, 10 needed): %-8s | %-18s | %-18s | %-18s | %-18s | learned weights\n", "", "freq only", "cur only", "single best fixed", "learned blend");
  std::printf("%-58s M=10  16    24  | M=10  16    24  | M=10  16    24  | M=10  16    24\n", "workload (same trace; blend carried over from the previous workload = 'warm')");
  Blend carried(0.02);
  for (int pass = 0; pass < 2; ++pass)
  for (auto& n : names) {
    SeqTables seq(NL, NE);
    Blend bl = pass ? carried : Blend(0.02);          // pass 1: weights carried from earlier workloads, tables still empty
    std::vector<std::vector<double>> freq(NL, std::vector<double>(NE, 0.0));
    double hitF[3] = {}, hitC[3] = {}, hitS[3] = {}, hitB[3] = {}; long cnt = 0;
    const auto& R = W[n];
    std::vector<double> X(NE * F); std::vector<char> y(NE);
    for (size_t t = 0; t < R.size(); ++t) {
      std::vector<std::vector<int>> round(NL);
      for (int l = 0; l < NL; ++l) for (int j = 0; j < K; ++j) round[l].push_back(R[t][l * K + j] % NE);
      for (int l = 2; l < NL; ++l) {
        double fs = 0; for (double v : freq[l]) fs += v;
        std::vector<double> sf(NE), sc(NE), ss(NE), sb(NE);
        for (int b = 0; b < NE; ++b) {
          double fp = fs > 0 ? freq[l][b] / fs * K : 0.0;
          double s1 = seq.lag1(l, b), s2 = seq.lag2(l, b), c = seq.cur(l, b, round[l - 1]), c2 = seq.cur2(l, b, round[l - 2]);
          double ct = seq.cur_top(l, b, round[l - 1][0]);
          double* x = &X[b * F];
          x[0] = 1; x[1] = fp; x[2] = std::sqrt(fp); x[3] = s1; x[4] = s2; x[5] = c; x[6] = c2; x[7] = ct; x[8] = std::sqrt(c); x[9] = std::sqrt(c2);
          y[b] = 0;
          sf[b] = fp; sc[b] = c; ss[b] = c + 0.5 * c2; sb[b] = bl.z(x);
        }
        for (int e : round[l]) y[e] = 1;
        if (t >= 20) {
          auto recall = [&](const std::vector<double>& sc_, int M) {
            std::vector<int> idx(NE); std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + M, idx.end(), [&](int a, int b) { return sc_[a] > sc_[b]; });
            int h = 0; for (int i = 0; i < M; ++i) h += y[idx[i]]; return h;
          };
          for (int m = 0; m < 3; ++m) { hitF[m] += recall(sf, Ms[m]); hitC[m] += recall(sc, Ms[m]); hitS[m] += recall(ss, Ms[m]); hitB[m] += recall(sb, Ms[m]); }
          ++cnt;
        }
        bl.learn(X, y, NE);      // learn only after scoring (prequential)
      }
      for (int l = 0; l < NL; ++l) { for (auto& v : freq[l]) v *= 0.98; for (int e : round[l]) freq[l][e] += 1.0; }
      seq.observe(round);
    }
    const double d = static_cast<double>(cnt) * K;
    std::printf("%-5s %-52s %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f\n", pass ? "warm" : "cold", n.c_str(), hitF[0]/d, hitF[1]/d, hitF[2]/d,
                hitC[0]/d, hitC[1]/d, hitC[2]/d, hitS[0]/d, hitS[1]/d, hitS[2]/d, hitB[0]/d, hitB[1]/d, hitB[2]/d);
    if (!pass) carried = bl;
    if (pass == 0 && n == names.back()) { std::printf("final weights:"); for (int k = 0; k < F; ++k) std::printf(" %.2f", bl.w[k]); std::printf("\n"); }
  }
  return 0;
}
