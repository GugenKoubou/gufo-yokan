// 遠方Vの分子を省くときに許容される、累積注意質量を判定する。
#pragma once

#include <limits>

namespace gufo::models::inkling2::fast {

/// 質量と分母は、現在のsoftmax最大値を基準とする同じ尺度で渡す。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool CanOmitPrefillVContribution(float mass, float denominator,
                                          float tolerance) {
  return denominator > 0.f && denominator <= std::numeric_limits<float>::max() &&
         mass >= 0.f && tolerance > 0.f && tolerance < 1.f &&
         mass <= tolerance * denominator;
}

}  // namespace gufo::models::inkling2::fast
