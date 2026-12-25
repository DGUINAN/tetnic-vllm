// Prefetch budget (Daniel 10-12): with the shipped profile resident (4126 of 24576 slots), prefetch the top-B NON-resident experts the online
// blend predicts for layer l once layer l-1 has routed. Per layer: how many of the ~misses become covered, how many copies were wasted.
// Bandwidth: 3060 PCIe ~11.8 GB/s measured (prefill refill), expert blob ~1.41 MB (5.54 GiB / 4126 slots), decode ~25 ms/token over 48 layers.
#include "replay_common.hpp"

static constexpr int F = 10;
int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::string dir = argv[1];
  auto shipped = read_profile(dir + "/expert-profile.bin", 4126);
  std::vector<uint8_t> res(TOT, 0); for (int p : shipped) res[p] = 1;
  std::printf("%-8s B | misses/layer | covered/layer (share) | copies/layer | useful copies %% | MB per token (47 layers) | ms of PCIe per token @11.8GB/s\n", "workload");
  for (std::string n : {"agent", "code", "prose", "python"}) {
    auto R = load_rounds(dir + "/" + n + ".route");
    const int Bs[5] = {1, 2, 4, 6, 10};
    SeqTables seq(NL, NE);
    double w[F] = {};
    std::vector<std::vector<double>> freq(NL, std::vector<double>(NE, 0.0));
    double miss = 0, cov[5] = {}, copies[5] = {}; long cnt = 0;
    std::vector<double> X(NE * F); std::vector<char> y(NE);
    for (size_t t = 0; t < R.size(); ++t) {
      std::vector<std::vector<int>> round(NL);
      for (int l = 0; l < NL; ++l) for (int j = 0; j < K; ++j) round[l].push_back(R[t][l * K + j] % NE);
      for (int l = 2; l < NL; ++l) {
        double fs = 0; for (double v : freq[l]) fs += v;
        std::vector<double> sc(NE);
        for (int b = 0; b < NE; ++b) {
          double fp = fs > 0 ? freq[l][b] / fs * K : 0.0;
          double s1 = seq.lag1(l, b), s2 = seq.lag2(l, b), c = seq.cur(l, b, round[l - 1]), c2 = seq.cur2(l, b, round[l - 2]), ct = seq.cur_top(l, b, round[l - 1][0]);
          double* x = &X[b * F];
          x[0] = 1; x[1] = fp; x[2] = std::sqrt(fp); x[3] = s1; x[4] = s2; x[5] = c; x[6] = c2; x[7] = ct; x[8] = std::sqrt(c); x[9] = std::sqrt(c2);
          double z = 0; for (int k = 0; k < F; ++k) z += w[k] * x[k];
          sc[b] = z; y[b] = 0;
        }
        for (int e : round[l]) y[e] = 1;
        if (t >= 20) {
          std::vector<int> idx; for (int b = 0; b < NE; ++b) if (!res[l * NE + b]) idx.push_back(b);
          std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
          int m = 0; for (int e : round[l]) m += !res[l * NE + e];
          miss += m;
          for (int bi = 0; bi < 5; ++bi) { int h = 0; for (int i = 0; i < Bs[bi]; ++i) h += y[idx[i]]; cov[bi] += h; copies[bi] += Bs[bi]; }
          ++cnt;
        }
        for (int b = 0; b < NE; ++b) { double e = (y[b] ? 1.0 : 0.0) - 1.0 / (1.0 + std::exp(-sc[b])); for (int k = 0; k < F; ++k) w[k] += 0.02 * e * X[b * F + k] / K; }
      }
      for (int l = 0; l < NL; ++l) { for (auto& v : freq[l]) v *= 0.98; for (int e : round[l]) freq[l][e] += 1.0; }
      seq.observe(round);
    }
    for (int bi = 0; bi < 5; ++bi) {
      double c = static_cast<double>(cnt);
      double mbtok = copies[bi] / c * 47 * 1.41;
      std::printf("%-8s %2d | %.2f         | %.2f (%3.0f%%)           | %5.1f        | %5.1f           | %7.0f                   | %5.1f\n", n.c_str(), Bs[bi], miss / c, cov[bi] / c, 100 * cov[bi] / miss,
                  copies[bi] / c, 100 * cov[bi] / copies[bi], mbtok, mbtok / 11.8);
    }
  }
  return 0;
}
