// 複写専用候補の昇幅と棄却後の復帰を、アンカー込みの行数で決める。
#pragma once

#include <array>
#include <cstddef>

namespace gufo::models::inkling2 {

enum class CopyRamp { kStandard, kFast, kStep32, kStep48 };
enum class CopyKind : std::size_t { kHistory, kPeriodic, kEdit, kCount };
inline constexpr int kSteppedCopyMinRows = 16;

/// 現在の上限を全採択した後の上限。例えば段階48の32行は48行になる。
constexpr int NextCopyRows(CopyRamp ramp, int rows) {
  if (rows == kSteppedCopyMinRows) return 32;
  if (rows == 32 && ramp == CopyRamp::kStep48) return 48;
  return 64;
}

/// 検証済み候補の確定行数から次の上限を決める。候補不足では昇幅しない。
constexpr int AdvanceCopyRamp(CopyRamp ramp, int rows, int kept, int proposed) {
  if (kept == proposed) return proposed == rows ? NextCopyRows(ramp, rows) : rows;
  int previous = kSteppedCopyMinRows;
  if (rows == 64) previous = ramp == CopyRamp::kStep48 ? 48 : 32;
  if (rows == 48) previous = 32;
  return kept >= previous ? previous : kSteppedCopyMinRows;
}

/// 各候補種別の幅は独立して初期化し、実際に検証した種別だけを更新する。
class CopyKindWidths {
 public:
  constexpr CopyKindWidths() { widths_.fill(kSteppedCopyMinRows); }
  constexpr int Rows(CopyKind kind) const {
    return widths_[static_cast<std::size_t>(kind)];
  }
  constexpr void Observe(CopyKind kind, CopyRamp ramp, int kept, int proposed) {
    auto& width = widths_[static_cast<std::size_t>(kind)];
    width = AdvanceCopyRamp(ramp, width, kept, proposed);
  }

 private:
  std::array<int, static_cast<std::size_t>(CopyKind::kCount)> widths_{};
};

}  // namespace gufo::models::inkling2
