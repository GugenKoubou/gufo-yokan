// 重なる複写の周期を、アンカーより前の確定済みトークンから取得する。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::models::inkling2 {

struct CopyOverlap {
  std::size_t start;
  std::size_t match_length;
  std::size_t indexed;
};

/// 索引末尾まで重なる一致に対し、繰り返せる確定済み区間を返す。
/// 索引が古い場合や、周期の両区間が一致しない場合は空を返す。
constexpr std::span<const std::int32_t> FindCopyPeriod(
    std::span<const std::int32_t> history, CopyOverlap overlap) {
  if (overlap.indexed != history.size() || overlap.start >= overlap.indexed)
    return {};
  const std::size_t period = overlap.indexed - overlap.start;
  if (period >= overlap.match_length || period > overlap.start) return {};
  const auto seed = history.subspan(overlap.start - period, period);
  if (!std::equal(seed.begin(), seed.end(), history.begin() + overlap.start))
    return {};
  return seed;
}

}  // namespace gufo::models::inkling2
