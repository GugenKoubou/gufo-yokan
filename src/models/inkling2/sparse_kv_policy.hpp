// Bounds the mandatory blocks added to a single-row sparse KV selection.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace gufo::models::inkling2 {

// 幅1で本文中の通常トークンを確定する回だけ疎注意を許可する。
constexpr bool CanUseSparseTextAr(std::size_t candidates, bool anchor_in_text,
                                  bool ordinary_token) {
  return candidates == 0 && anchor_in_text && ordinary_token;
}

// 疎ARと全読みの検証は独立に計時し、提案前に比較できるようにする。
struct SparseTextArTiming {
  double milliseconds = 0.0;
  std::size_t steps = 0;
  bool warmed = false;

  constexpr void Observe(double elapsed_ms) {
    if (elapsed_ms <= 0.0)
      return;
    ++steps;
    // バンドごとの最初の疎ARにはグラフ構築が入ることがある。
    if (!warmed) {
      warmed = true;
    } else if (milliseconds == 0.0) {
      milliseconds = elapsed_ms;
    } else {
      milliseconds += (std::clamp(elapsed_ms, milliseconds * 0.5,
                                  milliseconds * 2.0) - milliseconds) / 8.0;
    }
  }

  constexpr void ResetBand() {
    milliseconds = 0.0;
    warmed = false;
  }
};

struct SparseKvMandatoryRange {
  std::size_t first = 0;
  std::size_t end = 0;
};

using SparseKvMandatoryRanges = std::array<SparseKvMandatoryRange, 2>;

struct SparseKvMandatorySelection {
  // Two half-open block ranges outside the already-required prefix and tail.
  std::array<int, 4> blocks{};
  int added_blocks = 0;
  int required_blocks = 0;
  bool has_mandatory_range = false;

  constexpr bool Fits(int budget_blocks) const {
    return has_mandatory_range && required_blocks <= budget_blocks;
  }
};

constexpr SparseKvMandatorySelection PlanSparseKvMandatory(
    const SparseKvMandatoryRanges& ranges, int position, int block_rows,
    int pinned_window_rows) {
  SparseKvMandatorySelection result;
  const int prefix = pinned_window_rows / block_rows;
  const int recent =
      std::max(prefix, std::max(0, position - (pinned_window_rows - 1)) / block_rows);
  const int live_blocks = position / block_rows + 1;
  result.required_blocks = std::min(prefix, live_blocks) +
                           std::max(0, live_blocks - recent);
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    const auto [first, end] = ranges[i];
    if (end <= first || first > static_cast<std::size_t>(position))
      continue;
    result.has_mandatory_range = true;
    // Round outwards before clipping, so even a partially covered block is retained.
    const auto first_block = first / block_rows;
    const auto end_block = end / block_rows + (end % block_rows != 0);
    const auto lo = static_cast<int>(std::clamp(
        first_block, static_cast<std::size_t>(prefix), static_cast<std::size_t>(recent)));
    const auto hi = static_cast<int>(std::clamp(
        end_block, static_cast<std::size_t>(prefix), static_cast<std::size_t>(recent)));
    result.blocks[2 * i] = lo;
    result.blocks[2 * i + 1] = hi;
    result.added_blocks += hi - lo;
  }
  result.added_blocks -= std::max(0, std::min(result.blocks[1], result.blocks[3]) -
                                      std::max(result.blocks[0], result.blocks[2]));
  result.required_blocks += result.added_blocks;
  return result;
}

}  // namespace gufo::models::inkling2
