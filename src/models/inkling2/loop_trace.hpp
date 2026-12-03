// Bounded teacher-forced labels for Inkling 2 loop-state diagnostics.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::models::inkling2 {

inline constexpr std::size_t kMaxLoopTraceSamples = 4096;
inline constexpr int kInkling2VisitCount = 48;

struct LoopTraceLabel {
  std::size_t position = 0;
  std::int32_t next_token = 0;
};

/// Returns the zero-based visit index at the end of each repeated core pass.
inline std::vector<int> CorePassEndVisits(int core_start, int core_end,
                                          int pass_count) {
  if (core_start < 0 || core_end <= core_start ||
      core_end > kInkling2VisitCount || pass_count <= 0)
    throw std::invalid_argument(
        "loop pass range is invalid: core passes exceed Inkling visits; "
        "provide a valid core range and pass count");
  const std::int64_t core_length =
      static_cast<std::int64_t>(core_end) - core_start;
  const std::int64_t last_visit =
      static_cast<std::int64_t>(core_end) - 1 +
      (static_cast<std::int64_t>(pass_count) - 1) * core_length;
  if (last_visit >= kInkling2VisitCount ||
      last_visit > std::numeric_limits<int>::max())
    throw std::invalid_argument(
        "loop pass range is invalid: core passes exceed Inkling visits; "
        "provide a valid core range and pass count");
  std::vector<int> visits;
  visits.reserve(static_cast<std::size_t>(pass_count));
  const int core_width = core_end - core_start;
  for (int pass = 0; pass < pass_count; ++pass)
    visits.push_back(core_end - 1 + pass * core_width);
  return visits;
}

/// Empty selection keeps the existing all-visit tap behavior.
inline bool ShouldCaptureLoopVisit(std::span<const int> selected, int visit) {
  return selected.empty() ||
         std::binary_search(selected.begin(), selected.end(), visit);
}

/// Tap selections must be sorted and unique for binary search.
inline bool IsValidLoopTapVisits(std::span<const int> selected) {
  if (!std::is_sorted(selected.begin(), selected.end()))
    return false;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    if (selected[i] < 0 || selected[i] >= kInkling2VisitCount ||
        (i > 0 && selected[i] == selected[i - 1]))
      return false;
  }
  return true;
}

/// Validates sorted sample positions and pairs each with its teacher-forced
/// next-token label.
inline std::vector<LoopTraceLabel>
BuildLoopTraceLabels(std::span<const std::int32_t> tokens,
                     std::span<const std::size_t> positions) {
  if (positions.size() > kMaxLoopTraceSamples)
    throw std::invalid_argument(
        "loop trace sample limit exceeded: requested positions exceed the "
        "bounded trace capacity; select at most 4096 positions");
  if (!positions.empty() && tokens.size() < 2)
    throw std::invalid_argument(
        "loop trace labels need two tokens: no next-token target exists; "
        "provide a longer teacher-forced sequence");

  std::vector<LoopTraceLabel> labels;
  labels.reserve(positions.size());
  std::size_t previous = 0;
  bool has_previous = false;
  const std::size_t unlabeled_tail = tokens.empty() ? 0 : tokens.size() - 1;
  for (const std::size_t position : positions) {
    if ((has_previous && position <= previous) || position >= unlabeled_tail)
      throw std::invalid_argument(
          "loop trace positions are invalid: positions must be sorted, "
          "unique, and have a following token; provide valid positions");
    labels.push_back({.position = position,
                      .next_token = tokens[position + 1]});
    previous = position;
    has_previous = true;
  }
  return labels;
}

}  // namespace gufo::models::inkling2
