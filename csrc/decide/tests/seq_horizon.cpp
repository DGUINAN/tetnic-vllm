// Residency with order features at short horizons (the live adaptive tier swaps every 4 rounds): baseline vs + lag-1/lag-2, shipped start.
#include "replay_common.hpp"
int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::string dir = argv[1];
  auto shipped = read_profile(dir + "/expert-profile.bin", 4126);
  std::printf("%-8s h  tau | baseline hit/swaps/cost | +seq hit/swaps/cost\n", "workload");
  for (std::string n : {"agent", "code", "prose", "python"}) {
    auto R = load_rounds(dir + "/" + n + ".route");
    for (int h : {4, 8, 32}) for (double tau : {0.05, 0.1}) {
      Result a = run_model(R, shipped, h, tau, nullptr, true, 0.90, false), b = run_model(R, shipped, h, tau, nullptr, true, 0.90, true);
      std::printf("%-8s %2d %.2f | %.3f %5.1f %.3f        | %.3f %5.1f %.3f\n", n.c_str(), h, tau, a.hit, a.swaps_per_round, a.cost, b.hit, b.swaps_per_round, b.cost);
    }
  }
}
