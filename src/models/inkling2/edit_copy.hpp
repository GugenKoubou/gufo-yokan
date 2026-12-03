// 明示的な一箇所置換を複写候補に反映し、変更をまたぐ位置だけを探す。
#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::inkling2 {

struct EditCopyText {
  std::string_view original;
  std::string edited;
};

inline constexpr std::string_view kEditCopyTaskPrefix = "\n\nTask:\nReplace '";

inline std::optional<EditCopyText> ParseEditCopyTaskBody(std::string_view request) {
  constexpr std::string_view separator = "' with '";
  constexpr std::string_view target =
      "' once in the target file. Preserve all other bytes. "
      "Return the entire updated target file without explanation.\n\nTarget file:\n";
  const auto split = request.find(separator);
  const auto end = request.find(target);
  if (split == request.npos || end == request.npos ||
      split + separator.size() > end) return std::nullopt;
  const auto old = request.substr(0, split);
  const auto replacement =
      request.substr(split + separator.size(), end - split - separator.size());
  const auto original = request.substr(end + target.size());
  if (old.empty() || old == replacement ||
      old.find_first_of("'\\\n\r") != old.npos ||
      replacement.find_first_of("'\\\n\r") != replacement.npos)
    return std::nullopt;
  const auto at = original.find(old);
  if (at == original.npos || original.find(old, at + 1) != original.npos)
    return std::nullopt;
  std::string edited(original);
  edited.replace(at, old.size(), replacement);
  return EditCopyText{original, std::move(edited)};
}

/// 固定形式の全文編集依頼から、一意な置換だけを取り出す。
inline std::optional<EditCopyText> ParseEditCopy(std::string_view request) {
  const auto begin = request.find(kEditCopyTaskPrefix);
  if (begin == request.npos) return std::nullopt;
  return ParseEditCopyTaskBody(request.substr(begin + kEditCopyTaskPrefix.size()));
}

/// 引用資料内の疑似依頼では履歴を疎化しない。
inline bool HasLeadingEditCopyTask(std::string_view request) {
  constexpr auto heading = kEditCopyTaskPrefix.substr(2);
  const auto start = request.find_first_not_of(" \t\r\n");
  if (start == request.npos || !request.substr(start).starts_with(heading))
    return false;
  return ParseEditCopyTaskBody(request.substr(start + heading.size())).has_value();
}

struct EditCopyWindow {
  std::size_t edit_token;
  std::size_t limit;
};

inline constexpr std::size_t kEditSuffixTokens = 12;

constexpr std::size_t FirstEditCopyOffset(EditCopyWindow window) {
  return window.edit_token >= window.limit
      ? std::max(kEditSuffixTokens, window.edit_token - window.limit + 1)
      : kEditSuffixTokens;
}

struct EditCopySource {
  std::size_t first_prompt_token;
  std::size_t first_edit_offset;
};

/// 変更境界付近の原本がプロンプト中で一意に対応する場合だけ位置を保存する。
constexpr std::optional<EditCopySource> FindEditCopySource(
    std::span<const std::int32_t> prompt, std::span<const std::uint32_t> original,
    EditCopyWindow window, bool extend_prefix = false) {
  constexpr std::size_t trailing_tokens = 12;
  if (window.edit_token == 0 || window.edit_token >= original.size())
    return std::nullopt;
  const auto first = window.edit_token - std::min(window.edit_token, window.limit);
  const auto end = window.edit_token +
                   std::min(trailing_tokens, original.size() - window.edit_token);
  const auto source = original.subspan(first, end - first);
  const auto to_prompt_id = [](std::uint32_t token) { return static_cast<std::int32_t>(token); };
  const auto found = std::ranges::search(prompt, source, {}, {}, to_prompt_id);
  if (found.empty() ||
      !std::ranges::search(std::ranges::subrange(found.begin() + 1, prompt.end()),
                           source, {}, {}, to_prompt_id).empty())
    return std::nullopt;
  auto prompt_begin = static_cast<std::size_t>(found.begin() - prompt.begin());
  auto original_begin = first;
  // 境界付近で一意に決まった出現箇所から、原本と一致する手前だけをたどる。
  if (extend_prefix) {
    while (prompt_begin > 0 && original_begin > 0 &&
           prompt[prompt_begin - 1] == to_prompt_id(original[original_begin - 1])) {
      --prompt_begin;
      --original_begin;
    }
  }
  return EditCopySource{prompt_begin, original_begin};
}

/// 直近の確定済み出力が一意に一致し、候補が変更位置に達する場合に提案する。
constexpr std::optional<std::size_t> FindEditCopy(
    std::span<const std::int32_t> generated,
    std::span<const std::int32_t> edited, EditCopyWindow window) {
  constexpr auto match_tokens = kEditSuffixTokens;
  if (generated.size() < match_tokens || window.limit == 0 ||
      window.edit_token >= edited.size()) return std::nullopt;
  const auto suffix = generated.last(match_tokens);
  std::optional<std::size_t> result;
  for (auto end = FirstEditCopyOffset(window); end <= window.edit_token; ++end) {
    if (std::equal(suffix.begin(), suffix.end(), edited.begin() + end - match_tokens)) {
      if (result) return std::nullopt;
      result = end;
    }
  }
  return result;
}

struct EditContinuation {
  std::size_t position;
  std::size_t anchor_offset;
};

struct EarlyEditContinuation {
  EditContinuation cursor;
  int rows;
  bool inherit_history_ramp = false;
};

/// リクエスト準備時に索引を作り、生成中は一意な12トークンだけで編集位置を特定する。
/// source は索引の生存中に変更しない。同じハッシュを持つ候補が複数なら探索を打ち切る。
class EarlyEditIndex {
 public:
  explicit EarlyEditIndex(std::span<const std::int32_t> source)
      : EarlyEditIndex(source, {source.size(), source.size()}) {}

  EarlyEditIndex(std::span<const std::int32_t> source, EditCopyWindow window)
      : source_(source) {
    const auto first = FirstEditCopyOffset(window);
    const auto last = std::min(window.edit_token, source.size());
    if (source.size() <= kSuffixTokens || first > last) return;
    entries_.reserve(last - first + 1);
    for (std::size_t end = first; end <= last; ++end)
      entries_.push_back({Hash(source.subspan(end - kSuffixTokens, kSuffixTokens)), end});
    std::ranges::sort(entries_, {}, &Entry::hash);
  }

  /// 生成末尾の位置が編集前に一意に決まる場合、次の候補の開始位置を返す。
  std::optional<std::size_t> Find(std::span<const std::int32_t> generated,
                                  std::size_t seam) const {
    if (generated.size() < kSuffixTokens) return std::nullopt;
    const auto suffix = generated.last(kSuffixTokens);
    const auto hash = Hash(suffix);
    const auto found = std::ranges::lower_bound(entries_, hash, {}, &Entry::hash);
    if (found == entries_.end() || found->hash != hash || found->end > seam ||
        found->end == source_.size())
      return std::nullopt;
    const auto next = found + 1;
    if (next != entries_.end() && next->hash == hash) return std::nullopt;
    if (!std::ranges::equal(suffix, source_.subspan(found->end - kSuffixTokens,
                                                    kSuffixTokens)))
      return std::nullopt;
    return found->end;
  }

  // 幅制限に入る実トークンだけを照合し、ハッシュ衝突は一致と数えない。
  std::optional<std::size_t> FindAtSeam(
      std::span<const std::int32_t> generated, EditCopyWindow window) const {
    if (generated.size() < kSuffixTokens || window.limit == 0 ||
        window.edit_token >= source_.size())
      return std::nullopt;
    const auto suffix = generated.last(kSuffixTokens);
    const auto hash = Hash(suffix);
    const auto first = FirstEditCopyOffset(window);
    auto it = std::ranges::lower_bound(entries_, hash, {}, &Entry::hash);
    std::optional<std::size_t> match;
    for (; it != entries_.end() && it->hash == hash; ++it) {
      if (it->end < first || it->end > window.edit_token ||
          !std::ranges::equal(suffix, source_.subspan(it->end - kSuffixTokens,
                                                     kSuffixTokens)))
        continue;
      if (match)
        return std::nullopt;
      match = it->end;
    }
    return match;
  }

 private:
  static constexpr std::size_t kSuffixTokens = kEditSuffixTokens;
  struct Entry {
    std::uint64_t hash;
    std::size_t end;
  };

  static std::uint64_t Hash(std::span<const std::int32_t> tokens) {
    constexpr std::uint64_t kOffsetBasis = 14695981039346656037ULL;
    constexpr std::uint64_t kPrime = 1099511628211ULL;
    std::uint64_t hash = kOffsetBasis;
    for (const auto token : tokens) {
      hash ^= static_cast<std::uint32_t>(token);
      hash *= kPrime;
    }
    return hash;
  }

  const std::span<const std::int32_t> source_;
  std::vector<Entry> entries_;
};

/// 全採択後に主モデルが選んだ次のアンカーまで、編集後の列と照合する。
constexpr std::optional<EditContinuation> FindEditContinuation(
    std::span<const std::int32_t> edited, EditContinuation next, std::int32_t anchor) {
  if (next.anchor_offset >= edited.size() ||
      edited[next.anchor_offset] != anchor ||
      next.anchor_offset + 1 == edited.size()) return std::nullopt;
  return next;
}

constexpr bool RejectedAtEditSeam(std::size_t first, std::size_t seam,
                                  std::size_t accepted, std::size_t proposed) {
  return first <= seam && accepted < proposed && accepted == seam - first;
}

inline constexpr std::size_t kEditNearRadius = 8;
inline constexpr std::size_t kEditNearKey = 4;

/// 確定済みの末尾と一致する、近傍内の一意な続きの位置を返す。
constexpr std::optional<std::size_t> FindNearbyEdit(
    std::span<const std::int32_t> generated, std::span<const std::int32_t> edited,
    EditContinuation expected) {
  if (generated.size() < kEditNearKey || expected.anchor_offset >= edited.size())
    return std::nullopt;
  const auto next = expected.anchor_offset + 1;
  const auto lo = std::max(kEditNearKey, next - std::min(next, kEditNearRadius));
  const auto hi = next + std::min(kEditNearRadius, edited.size() - next);
  std::optional<std::size_t> found;
  for (auto end = lo; end <= hi; ++end) {
    if (!std::ranges::equal(generated.last(kEditNearKey),
                            edited.subspan(end - kEditNearKey, kEditNearKey)))
      continue;
    if (found) return std::nullopt;
    found = end;
  }
  return found;
}

/// 編集後のトークン列に対する固定容量の復帰索引。
/// 元バッファは索引の生存中、同じアドレスで不変に保持する。
class EditResumeIndex {
 public:
  static constexpr std::size_t kKey = 4;
  static constexpr std::size_t kMaxGap = 12;
  static constexpr std::size_t kMinContinuation = 16;

  struct Match {
    std::size_t offset;
    bool two_keys;
  };

  explicit EditResumeIndex(std::span<const std::int32_t> source) : source_(source) {
    if (source.size() > std::numeric_limits<std::uint32_t>::max()) return;
    for (std::size_t end = kKey; end <= source.size(); ++end) {
      auto& bucket = buckets_[Slot(source.subspan(end - kKey, kKey))];
      if (bucket.count == bucket.ends.size()) {
        bucket.overflow = true;
      } else {
        bucket.ends[bucket.count++] = static_cast<std::uint32_t>(end);
      }
    }
  }

  /// 前側のキーは可変部分の長さの違いを許し、後側のキーで接続する。
  std::optional<Match> Find(std::span<const std::int32_t> generated) const {
    const auto source = source_;
    if (generated.size() < kKey) return std::nullopt;
    const auto tail = generated.last(kKey);
    const auto& bucket = buckets_[Slot(tail)];
    if (bucket.overflow) return std::nullopt;
    std::size_t one = 0, two = 0;
    bool unique_one = true;
    for (std::size_t i = 0; i < bucket.count; ++i) {
      const std::size_t end = bucket.ends[i];
      if (!std::ranges::equal(tail, source.subspan(end - kKey, kKey))) continue;
      unique_one = unique_one && one == 0;
      one = end;
      if (!HasEarlierKey(generated.first(generated.size() - kKey),
                         source.first(end - kKey))) continue;
      if (two != 0) return std::nullopt;
      two = end;
    }
    const auto end = two != 0 ? two : unique_one ? one : 0;
    if (end == 0 || source.size() - end < kMinContinuation) return std::nullopt;
    return Match{end, two != 0};
  }

 private:
  static constexpr std::size_t kSlots = 2048;
  struct Bucket {
    std::array<std::uint32_t, 4> ends{};
    std::uint8_t count = 0;
    bool overflow = false;
  };

  static std::size_t Slot(std::span<const std::int32_t> key) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto token : key) {
      hash ^= static_cast<std::uint32_t>(token);
      hash *= 1099511628211ULL;
    }
    return (hash ^ (hash >> 32)) % kSlots;
  }

  static bool HasEarlierKey(std::span<const std::int32_t> generated,
                            std::span<const std::int32_t> source) {
    for (std::size_t gap = 1; gap <= kMaxGap && gap + kKey <= generated.size(); ++gap) {
      const auto key = generated.subspan(generated.size() - gap - kKey, kKey);
      for (std::size_t prior_gap = 1;
           prior_gap <= kMaxGap && prior_gap + kKey <= source.size(); ++prior_gap) {
        if (std::ranges::equal(key, source.subspan(source.size() - prior_gap - kKey, kKey)))
          return true;
      }
    }
    return false;
  }

  const std::span<const std::int32_t> source_;
  std::array<Bucket, kSlots> buckets_{};
};

}  // namespace gufo::models::inkling2
