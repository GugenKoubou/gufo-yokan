// 複写元の連続性と棄却履歴から検証範囲を判断する。
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "src/models/inkling2/copy_ramp.hpp"
#include "src/models/inkling2/dspark_policy.hpp"

namespace gufo::models::inkling2 {

constexpr std::size_t kFirstCopyVerifyRows = 16;
constexpr std::size_t kMinAdaptiveCopyVerifyRows = 32;
constexpr std::size_t kWideAdaptiveCopyVerifyRows = 48;
constexpr std::size_t kLongContinuityMatch = 32;
constexpr std::size_t kShortHistoryMatchLimit = 32;

struct E4m3TextCopyContext {
  bool greedy;
  bool continuing;
  bool before_anchor_is_text;
  bool after_anchor_is_text;
  bool pure_copy;
  std::size_t minimum_rows;
};

inline constexpr std::size_t kBodyInt8QkMaxRows = 8;

// 変換32K位置ごとに、複写があと1サイクル続く見込みを要求する。
inline constexpr bool CanAmortizeE4m3Packing(std::size_t pending,
                                            std::size_t remaining,
                                            std::size_t width) {
  constexpr std::size_t kHistoryRowsPerCycle = 32768;
  return pending == 0 ||
         (width > 0 && remaining / width >= (pending - 1) / kHistoryRowsPerCycle + 1);
}

// 候補に制御トークンが混ざる場合は、その検証全体をFP16で処理する。
template <typename IsTextToken>
inline constexpr bool CanUseE4m3TextCopy(
    E4m3TextCopyContext context, std::span<const std::int32_t> candidates,
    IsTextToken stays_in_text) {
  return context.greedy && context.continuing && context.before_anchor_is_text &&
         context.after_anchor_is_text && context.pure_copy &&
         context.minimum_rows != 0 && candidates.size() + 1 >= context.minimum_rows &&
         std::ranges::all_of(candidates, stays_in_text);
}

// アンカーと候補がすべて通常トークンで、確定済みの状態が本文内のときだけ近似する。
template <typename IsTextToken>
inline constexpr bool CanUseApproximateBody(
    bool anchor_in_text, std::span<const std::int32_t> rows,
    IsTextToken stays_in_text) {
  return anchor_in_text && !rows.empty() && std::ranges::all_of(rows, stays_in_text);
}

template <typename IsTextToken>
inline constexpr bool CanUseBodyInt8Qk(
    bool anchor_in_text, std::span<const std::int32_t> rows,
    IsTextToken stays_in_text) {
  return rows.size() <= kBodyInt8QkMaxRows &&
         CanUseApproximateBody(anchor_in_text, rows, stays_in_text);
}

inline constexpr bool IsShortHistoryCopy(CopyKind kind, std::size_t match) {
  return kind == CopyKind::kHistory && match > 0 &&
         match < kShortHistoryMatchLimit;
}

struct CopyVerifyCursor {
  CopyKind kind;
  std::size_t source;
  std::size_t position;

  constexpr bool operator==(const CopyVerifyCursor&) const = default;
};

struct HistorySourceRamp {
  std::optional<CopyVerifyCursor> next;
  int rows = kSteppedCopyMinRows;

  constexpr int Rows(CopyVerifyCursor cursor) const {
    return next == cursor ? rows : kSteppedCopyMinRows;
  }

  constexpr void Observe(CopyVerifyCursor cursor, CopyRamp ramp,
                         int evaluated, int kept, bool stopped) {
    if (stopped || kept != evaluated) {
      next.reset();
      return;
    }
    rows = AdvanceCopyRamp(ramp, Rows(cursor), kept, evaluated);
    next = CopyVerifyCursor{cursor.kind, cursor.source + kept, cursor.position + kept};
  }
};

struct CopyVerifyWidth {
  std::size_t proposed;
  std::size_t match;
  std::size_t required;
};

// firstはアンカーを含まない候補の開始位置。境界より手前から始める回だけ区切る。
inline constexpr std::size_t LimitEditCopyAtSeam(
    std::size_t first, std::size_t seam, std::size_t available) {
  return first < seam ? std::min(available, seam - first) : available;
}

inline constexpr std::size_t LimitCopyVerifyWidth(
    CopyVerifyWidth width, bool contiguous) {
  const bool long_match = width.match >= kLongContinuityMatch;
  if (contiguous && long_match)
    return width.proposed;
  const auto cap = long_match
      ? kMinAdaptiveCopyVerifyRows : kFirstCopyVerifyRows;
  return std::min(width.proposed, std::max(width.required, cap));
}

struct CopyVerifyHistory {
  static constexpr unsigned kRecentMask = 0xF;  // 直近4回
  unsigned early{0};
  bool last_full{false};
};

using CopyVerifyHistories =
    std::array<std::array<CopyVerifyHistory, 2>,
               static_cast<std::size_t>(CopyKind::kCount)>;

struct CopyStageEvidence {
  static constexpr unsigned kWindowSize = 8;
  unsigned samples = 0;
  unsigned first_block_only = 0;

  constexpr void Observe(std::size_t kept) {
    samples = std::min(samples + 1, kWindowSize);
    constexpr unsigned mask = (1U << kWindowSize) - 1;
    first_block_only = ((first_block_only << 1) | (kept <= kFirstCopyVerifyRows)) & mask;
  }

  constexpr bool CanStage() const {
    // 全層の段階起動は末尾層だけより高くつくため、半数超を要求する。
    return samples == kWindowSize && std::popcount(first_block_only) > kWindowSize / 2;
  }
};

using CopyStageEvidenceBySource =
    std::array<std::array<std::array<CopyStageEvidence, 2>, 2>,
               static_cast<std::size_t>(CopyKind::kCount)>;

/// 複写元ごとに、検証した幅と実際に確定した接頭辞を保持する。
class CopyPrefixFeedback {
public:
  void Observe(std::size_t rows, std::size_t kept) {
    if (rows < 2 || kept < 1 || kept > rows)
      return;
    samples_[next_] = {rows, kept};
    next_ = (next_ + 1) % samples_.size();
  }

  struct Selection {
    std::size_t proposed;
    std::size_t required;
    double proposal_ms;
  };

  [[nodiscard]] std::size_t Choose(const Selection& selection,
                                   const DecodeVerifyFeedback& costs) const {
    if (selection.proposed <= kFirstCopyVerifyRows ||
        selection.required > kWideAdaptiveCopyVerifyRows)
      return selection.proposed;
    const auto baseline = CostPerToken(selection.proposed, selection.proposal_ms, costs);
    if (baseline <= 0)
      return selection.proposed;
    std::size_t best = selection.proposed;
    double best_cost = baseline;
    constexpr double kMinGain = 0.03;
    for (const auto rows : {kFirstCopyVerifyRows, kMinAdaptiveCopyVerifyRows,
                            kWideAdaptiveCopyVerifyRows}) {
      if (rows >= selection.proposed || rows < selection.required)
        continue;
      const auto cost = CostPerToken(rows, selection.proposal_ms, costs);
      if (cost > 0 && cost < best_cost && cost < baseline * (1 - kMinGain)) {
        best = rows;
        best_cost = cost;
      }
    }
    return best;
  }

private:
  struct Sample {
    std::size_t rows = 0;
    std::size_t kept = 0;
  };
  [[nodiscard]] double CostPerToken(std::size_t rows, double proposal_ms,
                                    const DecodeVerifyFeedback& costs) const {
    const double time = costs.VerifyAndCommit(static_cast<int>(rows));
    if (time <= 0)
      return 0;
    std::size_t known = 0, tokens = 0;
    for (const auto& sample : samples_) {
      // この幅まで観測した試行だけを用い、短い全採択を後続の成功・失敗にしない。
      if (sample.rows >= rows) {
        ++known;
        tokens += std::min(rows, sample.kept);
      }
    }
    constexpr std::size_t kMinObservations = 4;
    return known >= kMinObservations ? (proposal_ms + time) * known / tokens : 0;
  }

  std::array<Sample, 12> samples_{};
  std::size_t next_ = 0;
};

inline constexpr std::size_t GetCopyVerifyWidthBand(std::size_t rows) {
  return rows >= kWideAdaptiveCopyVerifyRows ? 1 : 0;
}

inline constexpr bool CanStageCopyVerification(CopyVerifyHistory history,
                                                std::size_t rows,
                                                bool continuing) {
  // 残りの幅が短い場合は二段目の固定費を回収しにくい。
  const int minimum_early = rows >= kWideAdaptiveCopyVerifyRows ? 1 : 2;
  return rows >= kMinAdaptiveCopyVerifyRows &&
         !(continuing && history.last_full) &&
         std::popcount(history.early) >= minimum_early;
}

inline constexpr CopyVerifyHistory ObserveCopyVerification(
    CopyVerifyHistory history, std::size_t rows, std::size_t kept) {
  const bool early = kept <= kFirstCopyVerifyRows && kept < rows;
  return {.early = ((history.early << 1) | static_cast<unsigned>(early)) &
                   CopyVerifyHistory::kRecentMask,
          .last_full = kept == rows};
}

}  // namespace gufo::models::inkling2
