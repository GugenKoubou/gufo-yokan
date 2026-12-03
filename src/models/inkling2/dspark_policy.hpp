// Adaptive DSpark verification width for Inkling 2 Mini (host only).
//
// A cycle drafts up to seven tokens (the drafter's block; cheap: about a tenth
// of a decode step for the block and a twentieth per chained token, stopping
// once a longer width cannot pay), then verifies the anchor plus the first W
// of them in one Engine::Verify step, whose cost grows with W.
// The width maximises the expected emitted tokens per cost: the drafter's own
// probability for each proposal, mapped through an acceptance calibration
// that keeps learning from the outcomes, gives the chance that a prefix
// survives. Requests whose drafts stop paying back fall back to plain decoding
// for a while and probe again. None of this changes any token: Verify is
// exact.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace gufo::models::inkling2 {

inline constexpr std::array<int, 5> kDsparkDraftCaps{0, 1, 2, 4, 7};

// 同じ生成段階の単独デコードと比べ、提案の開始前に作業量を削る。
class PhaseDraftControl {
 public:
  int Cap(int requested) {
    if (requested == 0)
      return 0;
    if (pause_left_ > 0) {
      --pause_left_;
      return 0;
    }
    if (short_left_ > 0) {
      --short_left_;
      return std::min(requested, kShortCap);
    }
    return requested;
  }

  void ObservePlain(double milliseconds) {
    if (!(milliseconds > 0))
      return;
    if (plain_samples_ == 0) {
      plain_ms_ = milliseconds;
    } else {
      const auto bounded = std::clamp(milliseconds, plain_ms_ * 0.5, plain_ms_ * 2);
      plain_ms_ += (bounded - plain_ms_) * 0.125;
    }
    plain_samples_ = std::min(plain_samples_ + 1, kPlainSamples);
  }

  void ObserveProposal(int requested, int verified, int accepted, double milliseconds) {
    // 評価しなかった接尾辞と、上限まで全部当たった提案は失敗に含めない。
    if (plain_samples_ < kPlainSamples || verified <= 0)
      return;
    const bool slow = accepted < verified && accepted <= 1 &&
                      milliseconds > (accepted + 1) * plain_ms_ * 1.10;
    if (requested <= kShortCap) {
      slow_long_ = 0;
      slow_short_ = slow ? slow_short_ + 1 : 0;
      if (slow_short_ == kShortProbes) {
        slow_short_ = 0;
        pause_left_ = kPause;
        short_left_ = 1;
      }
    } else {
      slow_short_ = 0;
      slow_long_ = slow ? slow_long_ + 1 : 0;
      if (slow_long_ == kLongProbes) {
        slow_long_ = 0;
        short_left_ = kShortProbes;
      }
    }
  }

 private:
  static constexpr int kPlainSamples = 3;
  static constexpr int kLongProbes = 3;
  static constexpr int kShortProbes = 2;
  static constexpr int kShortCap = 2;
  static constexpr int kPause = 3;
  int plain_samples_ = 0;
  int slow_long_ = 0;
  int slow_short_ = 0;
  int pause_left_ = 0;
  int short_left_ = 0;
  double plain_ms_ = 0.0;
};

// 提案費用を払って検証しなかった回だけを、次の短い試行に使う。
class DiscardedDraftBudget {
 public:
  int Cap(int requested) {
    if (requested <= 0 || short_left_ == 0)
      return requested;
    --short_left_;
    return std::min(requested, 2);
  }

  void Observe(int verified, double proposal_ms, double plain_ms) {
    if (verified > 0 || !(plain_ms > 0) || !(proposal_ms > 0)) {
      missed_ = 0;
      wasted_ms_ = 0;
      return;
    }
    ++missed_;
    wasted_ms_ += proposal_ms;
    if (missed_ >= 3 && wasted_ms_ >= plain_ms / 2) {
      missed_ = 0;
      wasted_ms_ = 0;
      short_left_ = 2;
    }
  }

 private:
  int missed_ = 0;
  int short_left_ = 0;
  double wasted_ms_ = 0;
};

[[nodiscard]] inline std::optional<int> ParseDsparkDraftCap(std::string_view option) {
  if (option == "off")
    return std::nullopt;
  if (option.size() == 1) {
    const auto cap = option.front() - '0';
    if (std::ranges::find(kDsparkDraftCaps, cap) != kDsparkDraftCaps.end())
      return cap;
  }
  throw std::invalid_argument("GUFO_INKLING2_DSPARK_DRAFT_CAP must be off, 0, 1, 2, 4 or 7");
}

/// P(accepted | the drafter's probability), in ten bins, as running counts
/// that start from a measured prior (wikitext, contexts 64 to 12K).
class DsparkCalibration {
public:
  DsparkCalibration() {
    constexpr std::array<double, 10> prior{0.03, 0.08, 0.1,  0.15, 0.25,
                                           0.3,  0.32, 0.38, 0.5,  0.88};
    for (std::size_t b = 0; b < 10; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 9.f));
  }
  std::array<double, 10> seen_{}, hit_{};
};

/// Cycle costs in milliseconds, as running averages of the measured times.
class DsparkCosts {
public:
  static constexpr int kMaxRows = 16;
  [[nodiscard]] double Verify(int rows) const { return verify_[rows]; }
  /// Starting costs of steps whose rows belong to several sessions (their
  /// rows route to more distinct experts than one session's).
  static DsparkCosts Batched() {
    DsparkCosts c;
    c.start_ = {0,    21.9, 29.3, 35.5, 42.8, 47.8, 53.0, 58.0, 63.0,
                67.5, 72.0, 76.5, 81.0, 85.5, 90.0, 94.5, 99.0};
    c.verify_ = c.start_;
    return c;
  }
  [[nodiscard]] double Draft(int tokens) const {
    return draft_base_ + draft_step_ * tokens;
  }
  /// One sample moves an estimate by at most 5%: a step that something else
  /// stalled (a cache spill, a long prefill beside it) can't by itself make
  /// a width look unaffordable. A width the policy doesn't choose is never
  /// timed again, so a pessimistic estimate would stay for the server's life:
  /// estimates not refreshed for kStale steps relax towards the starting
  /// table scaled by the one-row cost (which follows the context depth), until
  /// the width is chosen and measured again.
  void ObserveVerify(int rows, double ms) {
    Ema(verify_[rows], std::min(ms, 2 * verify_[rows]));
    age_[rows] = 0;
    const double scale = verify_[1] / start_[1];
    for (int r = 2; r <= kMaxRows; ++r) {
      if (r == rows || ++age_[r] < kStale)
        continue;
      if (verify_[r] > start_[r] * scale)
        Ema(verify_[r], start_[r] * scale);
    }
  }
  void ObserveDraft(int tokens, double ms) {
    // the per-token part from the known base, the base from the rest
    if (tokens > 0)
      Ema(draft_step_, std::max(0.0, (ms - draft_base_) / tokens));
    Ema(draft_base_, std::max(0.0, ms - draft_step_ * tokens));
  }

private:
  static constexpr int kStale = 256;
  static void Ema(double& v, double x) { v += 0.05 * (x - v); }
  // Strix Halo, short context (inkling2_bench --spec / --dspark)
  std::array<double, kMaxRows + 1> start_{0,    20.2, 26.2, 31.0, 35.5, 40.5,
                                          45.3, 50.0, 54.9, 58.0, 60.5, 63.0,
                                          65.5, 67.5, 69.5, 71.5, 73.5};
  std::array<double, kMaxRows + 1> verify_ = start_;
  std::array<int, kMaxRows + 1> age_{};
  double draft_base_ = 2.8, draft_step_ = 0.25;
};

/// 同一リクエスト・近傍の文脈深さで観測した貪欲検証のCPU側時間。
class DecodeVerifyFeedback {
public:
  static constexpr int kMaxRows = 64;

  bool Visit(std::size_t position) {
    if (position >= band_first_ && position < band_end_)
      return false;
    // 同じグラフバケット内で、有効な全注意分割4つ分を近傍とする。
    constexpr std::size_t kMinimumBucket = 2048;
    constexpr std::size_t kSplitsPerBand = 4;
    const auto bucket = std::bit_ceil(std::max(kMinimumBucket, position + 1));
    const auto chunk = std::max(
        std::clamp(bucket / 32, std::size_t{128}, std::size_t{2048}),
        (bucket / 256 + 63) / 64 * 64);
    const auto span = chunk * kSplitsPerBand;
    const auto first = (position / span) * span;
    band_first_ = std::max(first, bucket == kMinimumBucket ? std::size_t{0} : bucket / 2);
    band_end_ = std::min(bucket, first + span);
    samples_ = {};
    return true;
  }

  void Observe(int rows, double verify_ms, double commit_ms) {
    if (rows < 1 || rows > kMaxRows || !(verify_ms > 0) || !(commit_ms >= 0))
      return;
    auto& sample = samples_[rows];
    // 初回のグラフ捕捉時間を、定常の検証費用に混ぜない。
    if (!sample.warmed) {
      sample.warmed = true;
      return;
    }
    const double weight = sample.count == 0 ? 1.0 : 0.125;
    if (sample.count != 0)
      verify_ms = std::clamp(verify_ms, sample.verify * 0.5, sample.verify * 2);
    sample.verify += weight * (verify_ms - sample.verify);
    sample.commit += weight * (commit_ms - sample.commit);
    sample.count = std::min(sample.count + 1, kMinimumSamples);
  }

  [[nodiscard]] double VerifyOr(int rows, const DsparkCosts& fallback) const {
    if (!HasSample(1))
      return fallback.Verify(rows);
    const double measured = VerifyAndCommit(rows);
    if (measured > 0)
      return measured;
    return fallback.Verify(rows) * (VerifyAndCommit(1) / fallback.Verify(1));
  }

  [[nodiscard]] double VerifyAndCommit(int rows) const {
    return HasSample(rows) ? samples_[rows].verify + samples_[rows].commit : 0.0;
  }

private:
  static constexpr int kMinimumSamples = 3;
  struct Sample {
    double verify = 0;
    double commit = 0;
    int count = 0;
    bool warmed = false;
  };
  [[nodiscard]] bool HasSample(int rows) const {
    return rows >= 1 && rows <= kMaxRows && samples_[rows].count >= kMinimumSamples;
  }
  std::size_t band_first_ = 0, band_end_ = 0;
  std::array<Sample, kMaxRows + 1> samples_{};
};

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// draft's probability: argmax over W of E[emitted] / cost, with E = 1 + the
/// survival of each prefix and cost = the drafting already spent + Verify(W+1).
/// `draft_ms` is what the proposals cost (negative: the drafter's measured
/// cost of n tokens; copied proposals cost nothing).
[[nodiscard]] inline int ChooseDsparkWidth(const float* p, int n,
                                           const DsparkCalibration& cal,
                                           const DsparkCosts& cost,
                                           double draft_ms = -1,
                                           double first_acceptance = -1,
                                           const DecodeVerifyFeedback* feedback = nullptr) {
  if (draft_ms < 0)
    draft_ms = cost.Draft(n);
  double survive = 1, expect = 1;
  int best = 0;
  const auto verify = [&](int rows) {
    return feedback ? feedback->VerifyOr(rows, cost) : cost.Verify(rows);
  };
  double best_rate = 1 / (draft_ms + verify(1));
  for (int w = 1; w <= n && w + 1 <= DsparkCosts::kMaxRows; ++w) {
    survive *= w == 1 && first_acceptance >= 0
                   ? first_acceptance : cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (draft_ms + verify(w + 1));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    }
  }
  return best;
}

// 一致・不一致それぞれの採択実績で、先頭候補の通常の推定を補正する。
struct DsparkLoopAgreement {
  std::array<unsigned, 2> seen{}, kept{};
  unsigned changed_width = 0;
  unsigned removed_rows = 0;

  [[nodiscard]] double Estimate(bool agrees, double base) const {
    const auto i = static_cast<std::size_t>(agrees);
    constexpr unsigned kMinSamples = 4;
    constexpr double kPriorWeight = 8.0;
    if (seen[i] < kMinSamples)
      return base;
    return (kept[i] + kPriorWeight * base) / (seen[i] + kPriorWeight);
  }

  [[nodiscard]] double ShrinkEstimate(bool agrees, double base) const {
    constexpr double kLowAcceptance = 0.5;
    constexpr double kMinimumDrop = 0.10;
    if (agrees || base >= kLowAcceptance)
      return base;
    const double estimate = Estimate(false, base);
    return base - estimate >= kMinimumDrop ? estimate : base;
  }

  void Observe(bool agrees, bool accepted) {
    const auto i = static_cast<std::size_t>(agrees);
    constexpr unsigned kWindow = 32;
    if (seen[i] >= kWindow) {
      seen[i] /= 2;
      kept[i] /= 2;
    }
    ++seen[i];
    kept[i] += accepted;
  }
};

/// Widths of a batched cycle (several sessions in one verification step):
/// session i drafted n[i] tokens whose calibrated survivals are given by
/// `cal[i]` from the drafter's probabilities p[i][..]. Rows are added one at a
/// time to the session whose next draft is the most likely to survive (each
/// session's survival only falls along its drafts, so for every row count
/// that is the best allocation), and the count that maximises
/// E[emitted] / (drafting already spent + Verify(rows)) is kept. w[i]
/// receives each session's width (its rows minus the anchor).
inline void ChooseDsparkBatchWidths(int sessions, const float* const* p,
                                    const int* n,
                                    const DsparkCalibration* const* cal,
                                    const DsparkCosts& cost, double draft_ms,
                                    int* w) {
  double survive[DsparkCosts::kMaxRows] = {};
  int at[DsparkCosts::kMaxRows] = {};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = sessions;
  double expect = sessions;
  double best_rate = expect / (draft_ms + cost.Verify(rows));
  int best_rows = rows;
  int order[DsparkCosts::kMaxRows] = {};  // the session each added row took
  while (rows < DsparkCosts::kMaxRows) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i])
        continue;
      const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
      if (pick < 0 || g > gain) {
        pick = i;
        gain = g;
      }
    }
    if (pick < 0)
      break;
    survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
    ++at[pick];
    order[rows] = pick;
    ++rows;
    expect += gain;
    const double rate = expect / (draft_ms + cost.Verify(rows));
    if (rate > best_rate) {
      best_rate = rate;
      best_rows = rows;
    }
  }
  for (int r = sessions; r < best_rows; ++r)
    ++w[order[r]];
}

/// Copy drafts (prompt lookup): per-request back-off. A copy that kept fewer
/// than half of its tokens skips the next copy opportunities (4, doubling to
/// 64; the drafter proposes meanwhile); a copy that kept at least half
/// clears it.
struct CopyBackoff {
  int skip = 0, penalty = 0;
  [[nodiscard]] bool Copy() {
    if (skip > 0) {
      --skip;
      return false;
    }
    return true;
  }
  void Observe(int proposed, int accepted) {
    if (2 * accepted < proposed) {
      penalty = std::clamp(penalty ? 2 * penalty : 4, 4, 64);
      skip = penalty;
    } else {
      penalty = 0;
    }
  }
};

/// Per-request back-off: every eight drafted cycles, when they emitted fewer
/// tokens per millisecond than plain decoding steps of the request's kind
/// would (times `min_gain`), skip drafting for a while (8 steps, doubling to
/// 64), then probe again. A lone request tolerates 3%: its eight-cycle rate is
/// noisy and drafting gains much more on average. Batched steps tolerate
/// nothing: with few rows left to draft in, the gain is small either way.
struct DsparkBackoff {
  int skip = 0;     // plain steps left before the next drafted cycle
  int penalty = 0;  // the last back-off length
  double tokens = 0, ms = 0;
  int cycles = 0;

  [[nodiscard]] bool Draft() {
    if (skip > 0) {
      --skip;
      return false;
    }
    return true;
  }
  void Observe(int emitted, double cycle_ms, double plain_ms,
               double min_gain = 0.97) {
    tokens += emitted;
    ms += cycle_ms;
    if (++cycles < 8)
      return;
    const double gain = tokens * plain_ms / std::max(ms, 1e-3);
    tokens = ms = 0;
    cycles = 0;
    if (gain < min_gain) {
      penalty = std::clamp(penalty ? 2 * penalty : 8, 8, 64);
      skip = penalty;
    } else {
      penalty = 0;
    }
  }
};

// 検証した先頭列の結果で、次回の提案上限と短い休止を更新する。
struct DsparkPrefixControl {
  int limit = 0;
  int full = 0;
  int first_misses = 0;
  int skip = 0;
  bool probe = false;

  void Observe(int proposed, int accepted, int maximum, bool adapt_width,
               bool early_pause) {
    if (proposed <= 0)
      return;
    if (adapt_width) {
      if (accepted < proposed) {
        limit = std::max(1, accepted + 1);
        full = 0;
      } else if (limit > 0 && proposed >= limit && ++full >= 2) {
        limit = std::min(maximum, limit + 1);
        full = 0;
      } else if (proposed < limit) {
        full = 0;
      }
    }
    if (early_pause) {
      probe = false;
      first_misses = accepted == 0 ? first_misses + 1 : 0;
      if (first_misses >= 2) {
        skip = 4;
        first_misses = 0;
      }
    }
  }
};

// 128K・32K予算の本文で、低採択のDSparkと疎KVの実測単価を比較する。
struct AdaptiveSparseControl {
  static constexpr int kProbeDrafts = 2;
  static constexpr double kInitialSparseMs = 29.0;
  int pause_left = 0;
  bool probe = false;
  double sparse_ms = kInitialSparseMs;
  unsigned pauses = 0, probes = 0, copies = 0, sparse_steps = 0;

  void ObserveDraft(int confirmed, double elapsed_ms) {
    constexpr int kMissesToPause = 3;
    constexpr double kMargin = 1.05;
    const bool slow = elapsed_ms > sparse_ms * confirmed * kMargin;
    const bool probing = probe;
    if (probing) {
      ++probes;
      probe = false;
    }
    misses_ = slow && confirmed == 1 ? misses_ + 1 : 0;
    if ((probing && slow) || misses_ >= kMissesToPause) {
      pause_left = 4;
      misses_ = 0;
      ++pauses;
    }
  }

  void ObserveSparse(double elapsed_ms) {
    // 最初のグラフ作成などの外れ値で数回の比較結果を逆転させない。
    sparse_ms += 0.125 * (std::clamp(elapsed_ms, sparse_ms * 0.5,
                                    sparse_ms * 2) - sparse_ms);
    ++sparse_steps;
    probe = --pause_left == 0;
  }

  void Interrupt(bool copy) {
    if (copy && (pause_left != 0 || probe))
      ++copies;
    pause_left = 0;
    probe = false;
    misses_ = 0;
  }

private:
  int misses_ = 0;
};

// 幅で打ち切った検証は、観測できなかった後続候補の失敗に数えない。
struct DsparkJointControl {
  static constexpr int kMaxDrafts = 7;
  static constexpr unsigned kProbePeriod = 8;
  std::array<unsigned, kMaxDrafts> seen{}, kept{};
  std::array<double, kMaxDrafts> total_ms{};
  struct ProposalOutcome {
    double cycle_ms = 0;
    double confirmed = 0;
    unsigned seen = 0;
    unsigned skipped = 0;
  };
  using ProposalOutcomes = std::array<ProposalOutcome, kMaxDrafts>;
  std::unique_ptr<ProposalOutcomes> proposal_outcomes;
  unsigned decisions = 0;

  struct CostWidthInputs {
    int maximum;
    const DsparkCosts& costs;
    double plain_ms;
    const DecodeVerifyFeedback& feedback;
  };

  // 実測済みの上限は、その上限で確定したトークンあたりの時間で比べる。
  // 観測が少ない上限は接頭辞統計と幅別の検証費用から推定する。
  [[nodiscard]] int ChooseCostWidth(const CostWidthInputs& input) {
    constexpr unsigned kMinimumOutcomes = 4;
    constexpr unsigned kCostProbePeriod = 16;
    const auto maximum = std::clamp(input.maximum, 0, kMaxDrafts);
    if (maximum == 0)
      return 0;
    int best = 0;
    double best_ms = input.plain_ms;
    double survival = 1.0, expected = 1.0;
    const auto it = std::ranges::lower_bound(kDsparkDraftCaps, maximum);
    const auto count = static_cast<unsigned>(it - kDsparkDraftCaps.begin()) + 1;
    const auto probe = ++decisions / kCostProbePeriod % count;
    if (decisions % kCostProbePeriod == 0)
      return std::min(kDsparkDraftCaps[probe], maximum);
    for (int i = 0; i < maximum; ++i) {
      survival *= (kept[i] + 2.0) / (seen[i] + 3.0);
      expected += survival;
      const auto cap = i + 1;
      if (cap != maximum &&
          std::ranges::find(kDsparkDraftCaps, cap) == kDsparkDraftCaps.end())
        continue;
      const auto* sample = proposal_outcomes ? &(*proposal_outcomes)[i] : nullptr;
      double ms = 0.0;
      if (sample && sample->seen >= kMinimumOutcomes) {
        ms = sample->cycle_ms / sample->confirmed;
      } else {
        const double measured = input.feedback.VerifyAndCommit(cap + 1);
        const double verify = measured > 0.0
            ? measured : input.feedback.VerifyOr(cap + 1, input.costs);
        ms = (input.costs.Draft(cap) + verify) / expected;
      }
      if (ms < best_ms) {
        best = cap;
        best_ms = ms;
      }
    }
    return best;
  }

  void ResetCostMeasurements() {
    proposal_outcomes.reset();
  }

  [[nodiscard]] int Choose(int maximum, const DsparkCosts& costs,
                           double plain_ms, bool count_discarded = false,
                           const DecodeVerifyFeedback* feedback = nullptr) {
    maximum = std::clamp(maximum, 0, kMaxDrafts);
    if (maximum == 0)
      return 0;
    constexpr unsigned kMinimumOutcomes = 4;
    const auto* outcomes = count_discarded ? proposal_outcomes.get() : nullptr;
    const bool measured_discard = outcomes &&
        std::any_of(outcomes->begin(), outcomes->begin() + maximum,
                    [](const ProposalOutcome& sample) {
                      return sample.seen >= kMinimumOutcomes && sample.skipped > 0;
                    });
    if (!measured_discard && (seen.front() < 4 || kept.front() * 2 >= seen.front()))
      return maximum;
    int best = 0;
    double best_ms = plain_ms;
    double survival = 1.0, expected = 1.0;
    for (int i = 0; i < maximum; ++i) {
      survival *= (kept[i] + 2.0) / (seen[i] + 3.0);
      expected += survival;
      const auto* outcome = outcomes ? &(*outcomes)[i] : nullptr;
      const auto estimated_verify = feedback
          ? feedback->VerifyOr(i + 2, costs) : costs.Verify(i + 2);
      const double cost = total_ms[i] > 0.0
          ? total_ms[i] : costs.Draft(i + 1) + estimated_verify;
      const double ms = outcome && outcome->seen >= kMinimumOutcomes
          ? outcome->cycle_ms / outcome->confirmed : cost / expected;
      if (ms < best_ms) {
        best = i + 1;
        best_ms = ms;
      }
    }
    if (++decisions % kProbePeriod == 0)
      return std::min(maximum, best + 1);
    return best;
  }

  /// 大きさの決定後に捨てたドラフトも、実際に支払ったサイクルとして残す。
  void ObserveProposal(int cap, int verified, int confirmed, double cycle_ms) {
    if (cap < 1 || cap > kMaxDrafts || confirmed < 1 || !(cycle_ms > 0))
      return;
    if (!proposal_outcomes)
      proposal_outcomes = std::make_unique<ProposalOutcomes>();
    auto& sample = (*proposal_outcomes)[cap - 1];
    if (sample.seen >= 32) {
      sample.seen /= 2;
      sample.skipped /= 2;
    }
    const double weight = sample.seen == 0 ? 1.0 : 0.125;
    sample.cycle_ms += weight * (cycle_ms - sample.cycle_ms);
    sample.confirmed += weight * (confirmed - sample.confirmed);
    ++sample.seen;
    if (verified == 0)
      ++sample.skipped;
  }

  void ObserveUnverifiedFirst(bool matched) {
    ObservePrefix(0, matched);
  }

  void Observe(int verified, int accepted, double cycle_ms) {
    if (verified > 0 && verified <= kMaxDrafts && cycle_ms > 0.0) {
      double& estimate = total_ms[verified - 1];
      estimate += estimate > 0.0 ? 0.1 * (cycle_ms - estimate) : cycle_ms;
    }
    const int last = std::min({verified, accepted + 1, kMaxDrafts});
    for (int i = 0; i < last; ++i)
      ObservePrefix(i, i < accepted);
  }

private:
  void ObservePrefix(int index, bool matched) {
    if (seen[index] >= 32) {
      seen[index] /= 2;
      kept[index] /= 2;
    }
    ++seen[index];
    if (matched)
      ++kept[index];
  }
};

}  // namespace gufo::models::inkling2
