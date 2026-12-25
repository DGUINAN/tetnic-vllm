// csrc/attention_sm70/prefill_attn_v3.cuh on the CPU against a plain fp32 reference, D = 256 and 128.
// g++ -std=c++17 -O2 -I<dir with the stubs made by run.sh> ...: see run.sh next to this file.
#include "cuda_on_cpu.h"
namespace tetnic_attn_v3 { CPU_CUDA_SHARED(96 << 10); }
#include "prefill_attn_v3.cuh"
#include <random>

static int fails = 0;
template <int D>
void check(int Lq, int Lk, int Hq, int Hkv, bool causal, float scale, std::vector<int> cuts = {}) {
  std::mt19937 gen(Lq * 31 + Lk);
  std::normal_distribution<float> nd;
  auto fill = [&](size_t n) { std::vector<__half> x(n); for (auto& y : x) y = (__half)nd(gen); return x; };
  auto q = fill((size_t)Lq * Hq * D), k = fill((size_t)Lk * Hkv * D), v = fill((size_t)Lk * Hkv * D);
  std::vector<__half> out(q.size(), (__half)NAN);
  std::vector<float> m(Lq * Hq), l(Lq * Hq), o((size_t)Lq * Hq * D);
  const int G = Hq / Hkv;
  if (cuts.empty()) cuts = {0, Lk}; 
  const dim3 grid((Lq * G + 63) / 64, Hkv);
  for (size_t i = 0; i + 1 < cuts.size(); ++i) {
    tetnic_attn_v2::SegArgs seg{cuts[i], Lk, m.data(), l.data(), o.data(), i == 0, i + 2 == cuts.size()};
    const size_t at = (size_t)cuts[i] * Hkv * D;
    cpu_cuda::run(grid, tetnic_attn_v3::NTHREADS, tetnic_attn_v3::smem, sizeof(tetnic_attn_v3::smem), [&] {
      tetnic_attn_v3::prefill_attn_v3_kernel<D>(q.data(), k.data() + at, v.data() + at, out.data(), Lq,
                                                cuts[i + 1] - cuts[i], Hq, Hkv, scale * 1.44269504f, causal, seg);
    });
  }
  float worst = 0;
  for (int t = 0; t < Lq; ++t)
    for (int h = 0; h < Hq; ++h) {
      const int n = causal ? Lk - Lq + t + 1 : Lk, kh = h / G;
      std::vector<double> s(n), r(D);
      double top = -1e30, sum = 0;
      for (int j = 0; j < n; ++j) {
        double x = 0;
        for (int d = 0; d < D; ++d) x += (double)q[((size_t)t * Hq + h) * D + d] * (double)k[((size_t)j * Hkv + kh) * D + d];
        top = std::max(top, s[j] = x * scale);
      }
      for (int j = 0; j < n; ++j) { const double p = std::exp(s[j] - top); sum += p; for (int d = 0; d < D; ++d) r[d] += p * (double)v[((size_t)j * Hkv + kh) * D + d]; }
      for (int d = 0; d < D; ++d) {
        const float e = std::fabs((float)out[((size_t)t * Hq + h) * D + d] - (float)(r[d] / sum));
        if (!(e <= worst)) worst = e;
        if (std::isnan(e)) { worst = NAN; goto done; }
      }
    }
done:
  const bool ok = worst < 4e-3f;
  fails += !ok;
  printf("D=%d Lq=%d Lk=%d Hq=%d Hkv=%d causal=%d scale=%g segments=%zu: worst %.2e %s\n", D, Lq, Lk, Hq, Hkv, causal, scale,
         cuts.size() - 1, worst, ok ? "ok" : "FAIL");
}

int main() {
  check<256>(7, 300, 12, 2, true, 0.0625f);
  check<128>(1, 1, 32, 2, true, 0.0625f);
  check<128>(5, 5, 32, 2, true, 0.0625f);
  check<128>(5, 5, 32, 2, true, 0.5f);
  check<128>(21, 200, 32, 2, true, 0.5f);
  check<128>(33, 130, 8, 2, true, 0.5f);
  check<128>(13, 500, 12, 4, false, 0.0625f);
  check<128>(9, 600, 32, 2, true, 0.5f, {0, 128, 384, 600});
  printf("%s\n", fails ? "CPU CHECK FAILED" : "CPU CHECK PASSED");
  return fails != 0;
}
