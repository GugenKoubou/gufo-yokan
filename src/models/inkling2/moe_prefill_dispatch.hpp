// Prefillのexpertごとの仕事を、128行と32行のタイルに振り分ける。
#pragma once

namespace gufo::models::inkling2::fast {

inline constexpr int kMoePrefillWideRows = 128;
inline constexpr int kMoePrefillTailRows = 32;

struct PrefillMoeExpertTiles {
  int wide;
  int short_tail;
};

/// 33行以上の端数は一つのwideジョブで処理し、重みの再読を避ける。
/// sorted pairsの先頭からwideを並べ、最後の端数をshort側に渡す。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr PrefillMoeExpertTiles SplitPrefillMoeExpertRows(int rows) {
  const int remainder = rows % kMoePrefillWideRows;
  const bool use_short_tail = remainder > 0 && remainder <= kMoePrefillTailRows;
  return {rows / kMoePrefillWideRows + (remainder > kMoePrefillTailRows),
          use_short_tail ? 1 : 0};
}

}  // namespace gufo::models::inkling2::fast
