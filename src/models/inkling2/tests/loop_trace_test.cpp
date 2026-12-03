#include "src/models/inkling2/loop_trace.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using gufo::models::inkling2::BuildLoopTraceLabels;
using gufo::models::inkling2::CorePassEndVisits;
using gufo::models::inkling2::IsValidLoopTapVisits;
using gufo::models::inkling2::ShouldCaptureLoopVisit;
using gufo::models::inkling2::kMaxLoopTraceSamples;

int main() {
  try {
    (void)CorePassEndVisits(std::numeric_limits<int>::min(),
                            std::numeric_limits<int>::max(),
                            std::numeric_limits<int>::max());
    return 1;
  } catch (const std::invalid_argument&) {
  }
  const std::vector<int> visits = CorePassEndVisits(6, 18, 3);
  if (visits != std::vector<int>{17, 29, 41} ||
      !IsValidLoopTapVisits(visits) ||
      !IsValidLoopTapVisits({}) ||
      !ShouldCaptureLoopVisit(visits, 17) ||
      !ShouldCaptureLoopVisit(visits, 29) ||
      !ShouldCaptureLoopVisit(visits, 41) ||
      ShouldCaptureLoopVisit(visits, 28) ||
      !ShouldCaptureLoopVisit({}, 28))
    return 1;
  if (IsValidLoopTapVisits(std::vector<int>{29, 17}) ||
      IsValidLoopTapVisits(std::vector<int>{17, 17}) ||
      IsValidLoopTapVisits(std::vector<int>{48}))
    return 1;

  const std::vector<std::int32_t> tokens{10, 11, 12, 13, 14};
  const std::vector<std::size_t> selected{0, 2, 3};
  const auto labels = BuildLoopTraceLabels(tokens, selected);
  if (labels.size() != 3 || labels[0].position != 0 ||
      labels[0].next_token != 11 || labels[1].position != 2 ||
      labels[1].next_token != 13 || labels[2].position != 3 ||
      labels[2].next_token != 14)
    return 1;

  if (!BuildLoopTraceLabels(tokens, {}).empty())
    return 1;

  for (const std::vector<std::size_t> invalid : {
           std::vector<std::size_t>{1, 1},
           std::vector<std::size_t>{2, 1},
           std::vector<std::size_t>{4}}) {
    try {
      (void)BuildLoopTraceLabels(tokens, invalid);
      return 1;
    } catch (const std::invalid_argument&) {
    }
  }

  const std::vector<std::size_t> oversized(kMaxLoopTraceSamples + 1, 0);
  try {
    (void)BuildLoopTraceLabels(tokens, oversized);
    return 1;
  } catch (const std::invalid_argument&) {
  }
  return 0;
}
