// 複写候補の昇幅と棄却後の復帰を行数の境界で検証する。
#include <array>
#include <string>

#include "src/models/inkling2/copy_period.hpp"
#include "src/models/inkling2/copy_ramp.hpp"
#include "src/models/inkling2/copy_verify_policy.hpp"
#include "src/models/inkling2/edit_copy.hpp"

using gufo::models::inkling2::AdvanceCopyRamp;
using gufo::models::inkling2::CopyRamp;
using gufo::models::inkling2::NextCopyRows;
using gufo::models::inkling2::CopyKind;
using gufo::models::inkling2::IsShortHistoryCopy;

static_assert(IsShortHistoryCopy(CopyKind::kHistory, 24));
static_assert(IsShortHistoryCopy(CopyKind::kHistory, 31));
static_assert(!IsShortHistoryCopy(CopyKind::kHistory, 32));
static_assert(!IsShortHistoryCopy(CopyKind::kHistory, 0));
static_assert(!IsShortHistoryCopy(CopyKind::kEdit, 24));
static_assert(!IsShortHistoryCopy(CopyKind::kPeriodic, 24));

static_assert(NextCopyRows(CopyRamp::kStep32, 16) == 32);
static_assert(NextCopyRows(CopyRamp::kStep32, 32) == 64);
static_assert(NextCopyRows(CopyRamp::kStep48, 32) == 48);
static_assert(NextCopyRows(CopyRamp::kStep48, 48) == 64);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 64, 6, 64) == 16);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 64, 47, 64) == 16);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 64, 48, 64) == 48);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 64, 50, 64) == 48);
static_assert(AdvanceCopyRamp(CopyRamp::kStep32, 64, 32, 64) == 32);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 32, 20, 20) == 32);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 32, 32, 32) == 48);
static_assert(AdvanceCopyRamp(CopyRamp::kStep48, 64, 64, 64) == 64);
static_assert(gufo::models::inkling2::CanAmortizeE4m3Packing(0, 0, 0));
static_assert(!gufo::models::inkling2::CanAmortizeE4m3Packing(126976, 255, 64));
static_assert(gufo::models::inkling2::CanAmortizeE4m3Packing(126976, 256, 64));
static_assert([] {
  gufo::models::inkling2::CopyStageEvidence stage;
  for (int i = 0; i < 4; ++i) {
    stage.Observe(16);
    stage.Observe(64);
  }
  if (stage.CanStage()) return false;
  stage.Observe(16);
  stage.Observe(16);
  return stage.CanStage();
}());

static_assert([] {
  using gufo::models::inkling2::CopyVerifyCursor;
  using gufo::models::inkling2::HistorySourceRamp;
  constexpr CopyVerifyCursor first{CopyKind::kHistory, 100, 900};
  constexpr CopyVerifyCursor after_short{CopyKind::kHistory, 113, 913};
  constexpr CopyVerifyCursor after_full{CopyKind::kHistory, 129, 929};
  HistorySourceRamp ramp;
  if (ramp.Rows(first) != 16)
    return false;
  ramp.Observe(first, CopyRamp::kStep48, 13, 13, false);
  if (ramp.Rows(after_short) != 16)
    return false;
  ramp.Observe(after_short, CopyRamp::kStep48, 16, 16, false);
  if (ramp.Rows(after_full) != 32 ||
      ramp.Rows({CopyKind::kHistory, 130, 929}) != 16)
    return false;
  ramp.Observe(after_full, CopyRamp::kStep48, 32, 4, false);
  return ramp.Rows({CopyKind::kHistory, 133, 933}) == 16;
}());

using gufo::models::inkling2::FindCopyPeriod;

constexpr std::array kRepeated{1, 2, 1, 2, 1, 2, 1, 2};
constexpr std::array kWrongSeed{1, 2, 1, 2, 1, 3, 1, 2};
constexpr std::array kPeriodOne{4, 4, 4, 4};
static_assert(FindCopyPeriod(kRepeated, {6, 5, 8}).size() == 2);
static_assert(FindCopyPeriod(kRepeated, {6, 5, 8})[1] == 2);
static_assert(FindCopyPeriod(kRepeated, {6, 2, 8}).empty());
static_assert(FindCopyPeriod(kRepeated, {6, 5, 7}).empty());
static_assert(FindCopyPeriod(kRepeated, {8, 5, 8}).empty());
static_assert(FindCopyPeriod(kWrongSeed, {6, 5, 8}).empty());
static_assert(FindCopyPeriod(kPeriodOne, {3, 2, 4}).size() == 1);

using gufo::models::inkling2::EditResumeIndex;
using gufo::models::inkling2::EarlyEditIndex;
using gufo::models::inkling2::FindEditCopy;
using gufo::models::inkling2::FindEditCopySource;
using gufo::models::inkling2::ParseEditCopy;

constexpr std::array<std::int32_t, 16> kAvailable{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
constexpr std::array<std::int32_t, 16> kAmbiguous{};
static_assert(FindEditCopy(std::span(kAvailable).first(12), kAvailable, {14, 3}) == 12);
static_assert(!FindEditCopy(std::span(kAvailable).first(12), kAvailable, {14, 2}));
static_assert(!FindEditCopy(std::span(kAvailable).first(11), kAvailable, {14, 4}));
static_assert(!FindEditCopy(std::span(kAmbiguous).first(12), kAmbiguous, {14, 4}));

constexpr std::array<std::uint32_t, 5> kEditOriginal{1, 2, 3, 4, 5};
constexpr std::array<std::int32_t, 8> kEditPrompt{0, 2, 3, 4, 5, 6, 7, 0};
constexpr auto kEditSource = FindEditCopySource(kEditPrompt, kEditOriginal, {3, 2});
static_assert(kEditSource && kEditSource->first_prompt_token == 1 &&
              kEditSource->first_edit_offset == 1);
constexpr std::array<std::int32_t, 8> kRepeatedEditPrompt{2, 3, 4, 5, 2, 3, 4, 5};
static_assert(!FindEditCopySource(kRepeatedEditPrompt, kEditOriginal, {3, 2}));
static_assert(!FindEditCopySource(kEditPrompt, kEditOriginal, {0, 2}));
constexpr std::array<std::int32_t, 7> kFullEditPrompt{0, 1, 2, 3, 4, 5, 0};
constexpr auto kEarlyEditSource = FindEditCopySource(kFullEditPrompt, kEditOriginal, {3, 2}, true);
static_assert(kEarlyEditSource && kEarlyEditSource->first_prompt_token == 1 &&
              kEarlyEditSource->first_edit_offset == 0);
constexpr auto kPartialEditSource = FindEditCopySource(kEditPrompt, kEditOriginal, {3, 2}, true);
static_assert(kPartialEditSource && kPartialEditSource->first_prompt_token == 1 &&
              kPartialEditSource->first_edit_offset == 1);
static_assert(!FindEditCopySource(kRepeatedEditPrompt, kEditOriginal, {3, 2}, true));

constexpr bool CheckCopyKindWidths() {
  using gufo::models::inkling2::CopyKind;
  using gufo::models::inkling2::CopyKindWidths;
  CopyKindWidths widths;
  widths.Observe(CopyKind::kPeriodic, CopyRamp::kStep48, 16, 16);
  widths.Observe(CopyKind::kPeriodic, CopyRamp::kStep48, 32, 32);
  widths.Observe(CopyKind::kPeriodic, CopyRamp::kStep48, 48, 48);
  widths.Observe(CopyKind::kEdit, CopyRamp::kStep48, 16, 16);
  const bool isolated = widths.Rows(CopyKind::kHistory) == 16 &&
                        widths.Rows(CopyKind::kPeriodic) == 64;
  widths.Observe(CopyKind::kPeriodic, CopyRamp::kStep48, 6, 64);
  return isolated && widths.Rows(CopyKind::kPeriodic) == 16 &&
         widths.Rows(CopyKind::kEdit) == 32;
}
static_assert(CheckCopyKindWidths());

using gufo::models::inkling2::FindEditContinuation;
using gufo::models::inkling2::RejectedAtEditSeam;
static_assert(RejectedAtEditSeam(90, 100, 10, 15));
static_assert(!RejectedAtEditSeam(90, 100, 10, 10));
static_assert(!RejectedAtEditSeam(90, 100, 9, 15));
static_assert(!RejectedAtEditSeam(101, 100, 0, 15));
using gufo::models::inkling2::FindNearbyEdit;
static_assert(FindEditContinuation(kAvailable, {100, 12}, 13)->anchor_offset == 12);
static_assert(!FindEditContinuation(kAvailable, {100, 12}, 14));
static_assert(!FindEditContinuation(kAvailable, {100, 15}, 16));
static_assert(!FindEditContinuation(kAvailable, {100, 16}, 17));
static_assert(FindNearbyEdit(std::span(kAvailable).subspan(7, 4), kAvailable, {100, 5}) == 11);
static_assert(FindNearbyEdit(std::span(kAvailable).subspan(2, 4), kAvailable, {100, 9}) == 6);
static_assert(!FindNearbyEdit(std::span(kAvailable).subspan(11, 4), kAvailable, {100, 5}));
static_assert(!FindNearbyEdit(std::span(kAmbiguous).first(4), kAmbiguous, {100, 6}));
static_assert(!FindNearbyEdit(std::span(kAvailable).first(3), kAvailable, {100, 0}));

bool CheckEditResume() {
  std::array<std::int32_t, 96> source;
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<std::int32_t>(1000 + i);
  const std::array<std::int32_t, 9> first{10, 11, 12, 13, 70, 20, 21, 22, 23};
  const std::array<std::int32_t, 9> second{30, 31, 32, 33, 71, 20, 21, 22, 23};
  std::ranges::copy(first, source.begin());
  std::ranges::copy(second, source.begin() + 32);
  const EditResumeIndex index(source);
  const std::array<std::int32_t, 10> changed{10, 11, 12, 13, 99, 98, 20, 21, 22, 23};
  const auto two = index.Find(changed);
  const auto one = index.Find(std::span(source).subspan(16, 4));
  if (!two || two->offset != 9 || !two->two_keys ||
      !one || one->offset != 20 || one->two_keys ||
      index.Find(std::span(changed).last(4)) ||
      index.Find(std::span(source).last(4))) return false;
  // 2キーでも位置が二つ残る場合は、先頭の候補を採用しない。
  auto ambiguous = source;
  std::ranges::copy(first, ambiguous.begin() + 32);
  return !EditResumeIndex(ambiguous).Find(changed);
}

int main() {
  if (!CheckEditResume()) return 1;
  for (const auto source : {std::span<const std::int32_t>(kAvailable),
                            std::span<const std::int32_t>(kAmbiguous)}) {
    for (std::size_t seam = 0; seam < source.size(); ++seam) {
      const EarlyEditIndex index(source, {seam, 64});
      for (std::size_t width = 0; width <= 64; ++width)
        for (std::size_t end = 0; end <= source.size(); ++end)
          if (index.FindAtSeam(source.first(end), {seam, width}) !=
              FindEditCopy(source.first(end), source, {seam, width}))
            return 1;
    }
  }
  std::array<std::int32_t, 160> separated;
  separated.fill(-1);
  const auto suffix = std::span(kAvailable).first(12);
  std::ranges::copy(suffix, separated.begin() + 12);
  std::ranges::copy(suffix, separated.begin() + 70);
  std::ranges::copy(suffix, separated.begin() + 100);
  const EarlyEditIndex seam_index(separated, {118, 64});
  if (seam_index.FindAtSeam(suffix, {118, 8}) != 112 ||
      seam_index.FindAtSeam(suffix, {118, 7}) != 112 ||
      seam_index.FindAtSeam(suffix, {118, 6}) ||
      seam_index.FindAtSeam(suffix, {118, 64}))
    return 1;
  constexpr std::string_view request =
      "history\n\nTask:\nReplace 'original' with 'edited' once in the target file. "
      "Preserve all other bytes. Return the entire updated target file without explanation.\n\n"
      "Target file:\nalpha original omega";
  const auto edit = ParseEditCopy(request);
  if (!edit || edit->original != "alpha original omega" ||
      edit->edited != "alpha edited omega") return 1;
  if (ParseEditCopy(std::string(request) + " original")) return 1;
  if (ParseEditCopy("ordinary request")) return 1;
  const auto directive = request.substr(request.find("Task:"));
  using gufo::models::inkling2::HasLeadingEditCopyTask;
  if (!HasLeadingEditCopyTask(directive) ||
      !HasLeadingEditCopyTask(std::string(" \n\t") + std::string(directive)) ||
      HasLeadingEditCopyTask(request) ||
      HasLeadingEditCopyTask(std::string(request) +
                             "\n\nSummarize the supplied documentation in a new memo.") ||
      HasLeadingEditCopyTask("Task:\nReplace 'incomplete'"))
    return 1;
}
