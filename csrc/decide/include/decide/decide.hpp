// decide: advisory decision library. Per-request DecisionContext, filled by the host, populated with predictions at latency
// fences, read at decision time. See ../../DESIGN.md. No dependency on vLLM, torch, CUDA or any model runtime.
#pragma once
#include <array>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace decide {

enum class Field : uint8_t {
  ReuseP,             // P(subject is used again within the horizon)
  EvictPriority,      // higher = evict sooner
  PageoutOk,          // 1 = may be paged out / evicted now
  ExpectedOutTokens,
  PReturn,            // P(conversation continues)
  PResumeSoon,        // P(a preempted request resumes soon)
  SpecLen,
  SpecDrafter,
  KvPrecision,
  ChunkHint,
  WorkloadClass,      // argmax class id; probabilities live in the feature area of the predictor that wrote it
  Count
};

enum class Feature : uint8_t {
  PromptTokens, PrefixHitTokens, GeneratedTokens, Priority, AcceptRate, QueueDepth, Layer, Expert, Seat,
  Phase,              // 0 = decode, 1 = prefill (a prefill chunk routes many tokens at once; models keep per-phase state)
  Count
};

enum class Source : uint8_t { None, Host, Classic, Llm, HandRule };

struct Answer {
  double value = 0;
  double confidence = 0;
  uint64_t age = 0;       // now - time written
  Source source = Source::None;
  uint32_t generation = 0;
};

constexpr uint64_t kAnyAge = std::numeric_limits<uint64_t>::max();

// The prompt's most frequent tokens, most frequent first (ties: lower token id first), at most `k` of them. Built from the token
// ids the tokenizer already produced, so it costs one pass over the prompt. Classifiers weight it (for example TF-IDF with an
// idf table learned from previous prompts) and map it to predictions such as the likely expert set.
struct TokenProfile {
  std::vector<std::pair<uint32_t, uint32_t>> top;   // (token id, count)
  uint32_t total = 0;                               // prompt length in tokens

  static TokenProfile from_tokens(const int32_t* ids, size_t n, size_t k) {
    std::unordered_map<uint32_t, uint32_t> c;
    for (size_t i = 0; i < n; ++i) ++c[static_cast<uint32_t>(ids[i])];
    TokenProfile p;
    p.total = static_cast<uint32_t>(n);
    p.top.assign(c.begin(), c.end());
    auto cmp = [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; };
    if (p.top.size() > k) {
      std::partial_sort(p.top.begin(), p.top.begin() + static_cast<std::ptrdiff_t>(k), p.top.end(), cmp);
      p.top.resize(k);
    } else {
      std::sort(p.top.begin(), p.top.end(), cmp);
    }
    return p;
  }
};

// One per thing we decide about (request, conversation, KV block, expert pair). Single writer at a time (the host, or a
// Predictor during a fence); a reader copies out the Answer it needs. Plain data: no locks, no allocation after construction.
class DecisionContext {
 public:
  explicit DecisionContext(uint64_t subject = 0) : subject_(subject) {}

  uint64_t subject() const { return subject_; }

  // The prompt's token-frequency profile (requests only; per-pair contexts leave it empty).
  void set_tokens(const int32_t* ids, size_t n, size_t k = 64) { tokens_ = std::make_unique<TokenProfile>(TokenProfile::from_tokens(ids, n, k)); }
  const TokenProfile* tokens() const { return tokens_.get(); }

  void note(Feature f, double v) { feature_[static_cast<size_t>(f)] = v; has_feature_[static_cast<size_t>(f)] = true; }
  std::optional<double> feature(Feature f) const {
    return has_feature_[static_cast<size_t>(f)] ? std::optional<double>(feature_[static_cast<size_t>(f)]) : std::nullopt;
  }

  void set(Field f, double value, double confidence, Source src, uint64_t now) {
    Slot& s = slot_[static_cast<size_t>(f)];
    s = Slot{value, confidence, now, generation_, src, true, s.outcome, s.has_outcome};
  }

  // nullopt = no fresh answer: use the hand rule.
  std::optional<Answer> get(Field f, uint64_t now, uint64_t max_age = kAnyAge, double min_confidence = 0.0) const {
    const Slot& s = slot_[static_cast<size_t>(f)];
    if (!s.valid || s.generation != generation_) return std::nullopt;
    const uint64_t age = now >= s.stamp ? now - s.stamp : 0;
    if (age > max_age || s.confidence < min_confidence) return std::nullopt;
    return Answer{s.value, s.confidence, age, s.source, s.generation};
  }

  // Record what actually happened for the last prediction of f (feeds calibration / training).
  void outcome(Field f, double observed) {
    Slot& s = slot_[static_cast<size_t>(f)];
    s.outcome = observed;
    s.has_outcome = true;
  }
  std::optional<double> last_outcome(Field f) const {
    const Slot& s = slot_[static_cast<size_t>(f)];
    return s.has_outcome ? std::optional<double>(s.outcome) : std::nullopt;
  }

  // Regime change (new workload, preemption restart...): every earlier answer becomes stale.
  void bump_generation() { ++generation_; }
  uint32_t generation() const { return generation_; }

 private:
  struct Slot {
    double value = 0;
    double confidence = 0;
    uint64_t stamp = 0;
    uint32_t generation = 0;
    Source source = Source::None;
    bool valid = false;
    double outcome = 0;
    bool has_outcome = false;
  };
  uint64_t subject_;
  uint32_t generation_ = 0;
  std::unique_ptr<TokenProfile> tokens_;
  std::array<Slot, static_cast<size_t>(Field::Count)> slot_{};
  std::array<double, static_cast<size_t>(Feature::Count)> feature_{};
  std::array<bool, static_cast<size_t>(Feature::Count)> has_feature_{};
};

// Something that writes predictions into a context. Called at a latency fence with a time budget; it may do nothing or
// finish only part of its work (partial results are valid). Returns true if it completed.
class Predictor {
 public:
  virtual ~Predictor() = default;
  virtual bool predict(DecisionContext& ctx, uint64_t now, uint32_t budget_us) = 0;
};

// Reliability bins for a probability field: how often P~x really happened.
class Calibration {
 public:
  static constexpr int kBins = 10;
  void add(double p, bool happened) {
    int b = p <= 0 ? 0 : (p >= 1 ? kBins - 1 : static_cast<int>(p * kBins));
    n_[b]++;
    sum_p_[b] += p;
    hit_[b] += happened ? 1 : 0;
  }
  // expected calibration error: sum over bins of (n_b / N) * |mean p_b - freq_b|
  double ece() const {
    uint64_t total = 0;
    for (auto n : n_) total += n;
    if (!total) return 0;
    double e = 0;
    for (int b = 0; b < kBins; ++b)
      if (n_[b]) {
        double d = sum_p_[b] / n_[b] - static_cast<double>(hit_[b]) / n_[b];
        e += (static_cast<double>(n_[b]) / total) * (d < 0 ? -d : d);
      }
    return e;
  }
  // bin b: samples, mean predicted p, observed frequency
  struct Bin { uint64_t n; double mean_p, freq; };
  Bin bin(int b) const { return {n_[b], n_[b] ? sum_p_[b] / n_[b] : 0.0, n_[b] ? static_cast<double>(hit_[b]) / n_[b] : 0.0}; }
  uint64_t count() const { uint64_t t = 0; for (auto n : n_) t += n; return t; }

 private:
  std::array<uint64_t, kBins> n_{}, hit_{};
  std::array<double, kBins> sum_p_{};
};

}  // namespace decide
