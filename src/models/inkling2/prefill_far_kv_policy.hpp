// 長文prefillで全クエリに共通する遠方K/Vブロックの選択範囲を決める。
#pragma once

#include <cstdint>

namespace gufo::models::inkling2::fast {

inline constexpr int kSparseKvBlock = 256;
inline constexpr int kPrefillFarKvSubblock = 64;
inline constexpr int kPrefillFarKvSubblocksPerBlock = kSparseKvBlock / kPrefillFarKvSubblock;
inline constexpr int kPrefillFarKvMaxSubblockBoundary = 32;
inline constexpr int kSparseKvPinnedWindowRows = 1024;
inline constexpr int kPrefillFarKvQueryRows = 128;
inline constexpr int kPrefillFarKvMinSaving = 4096;
inline constexpr int kPrefillFarKvMinBudgetBlocks = 16384 / kSparseKvBlock;
inline constexpr int kPrefillFarKvMaxBudgetBlocks = 65536 / kSparseKvBlock;
inline constexpr int kPrefillFarKvBudgetChoices = 3;
inline constexpr int kPrefillFarKvRepresentatives = 3;
inline constexpr unsigned kPrefillFarKvBlockBits = 24;
inline constexpr unsigned kPrefillFarKvBlockMask = (1u << kPrefillFarKvBlockBits) - 1u;

struct PrefillFarKvQueryRange {
  int prefill_start;
  int first_query;
  int last_query;
};

struct PrefillFarKvSelection {
  int candidate_blocks;
  int selected_blocks;  // 先頭固定分を含む。0なら全読み。
};

/// 完全な遠方ブロックだけを選択対象にし、最新ブロックと相対位置バイアス範囲を残す。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr PrefillFarKvSelection PlanPrefillFarKvSelection(
    PrefillFarKvQueryRange range, int budget_blocks) {
  constexpr int prefix_blocks = kSparseKvPinnedWindowRows / kSparseKvBlock;
  const int far_end = range.first_query - (kSparseKvPinnedWindowRows - 1);
  const int committed = far_end < range.prefill_start ? far_end : range.prefill_start;
  const int complete = committed > 0 ? committed / kSparseKvBlock : 0;
  const int total = range.last_query / kSparseKvBlock + 1;
  const int retained = budget_blocks - (total - complete);
  const bool selects = retained >= prefix_blocks && retained < complete &&
      (total - budget_blocks) >= kPrefillFarKvMinSaving / kSparseKvBlock;
  return {complete, selects ? retained : 0};
}

/// 安価な順に半分、基準、二倍を試す。16K–64K と作業領域の上限を守る。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int PrefillFarKvBudgetForCandidate(int base, int capacity, int choice) {
  const int trial = choice == 0 ? base / 2 : choice == 1 ? base : base * 2;
  const int bounded = trial < kPrefillFarKvMinBudgetBlocks
                          ? kPrefillFarKvMinBudgetBlocks : trial;
  return bounded < capacity ? bounded : capacity;
}

/// 既読の正規化前注意質量の下限を L、棄却した質量の上限を U とする。
/// U/L を使い、棄却比 U/(U+L) が許容値以内であることを確認する。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool FitsPrefillOmittedMass(float upper_over_lower, float tolerance) {
  return upper_over_lower >= 0.f && tolerance > 0.f && tolerance < 1.f &&
         upper_over_lower <= tolerance / (1.f - tolerance);
}

/// 上位8ビットの各ビットは16クエリ小群を表す。0 は全小群で読める共通ブロック。
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int EncodePrefillFarKvBlock(int block, unsigned subgroup_mask) {
  return static_cast<int>(static_cast<std::uint32_t>(block) |
                          (subgroup_mask << kPrefillFarKvBlockBits));
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr int PrefillFarKvBlockId(int entry) {
  return static_cast<int>(static_cast<unsigned>(entry) & kPrefillFarKvBlockMask);
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr bool PrefillFarKvSubgroupUses(int entry, int subgroup) {
  const unsigned mask = static_cast<unsigned>(entry) >> kPrefillFarKvBlockBits;
  return mask == 0 || ((mask >> subgroup) & 1u) != 0;
}

}  // namespace gufo::models::inkling2::fast
