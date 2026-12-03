// prefillのチャンク境界を実行とチェックポイント判定で共有する。
#pragma once

#include <algorithm>
#include <cstddef>

namespace gufo::models::inkling2 {

struct PrefillPassLayout {
  static constexpr std::size_t kWideRows = 4096;
  static constexpr std::size_t kLongRows = 512;
  static constexpr std::size_t kLongDepth = 1024;
  static constexpr std::size_t kLongQueryTileRows = 128;

  std::size_t rows;
  std::size_t chunk;
  std::size_t tail_start;

  /// 末尾の前から512行を移す。総行数とチャンク数は同じ。
  [[nodiscard]] static constexpr PrefillPassLayout Plan(
      std::size_t offset, std::size_t rows, std::size_t chunk, bool rebalance) {
    const auto tail = rows % chunk;
    const auto full = rows - tail;
    if (rebalance && chunk == kWideRows && tail > 0 &&
        tail < kLongQueryTileRows && full >= chunk &&
        offset + full - chunk >= kLongDepth)
      return {rows, chunk, full - kLongRows};
    return {rows, chunk, rows};
  }

  [[nodiscard]] constexpr std::size_t ChunkEnd(std::size_t row) const {
    if (row >= tail_start)
      return rows;
    return std::min(tail_start, row - row % chunk + chunk);
  }

  [[nodiscard]] constexpr std::size_t ChunkCount() const {
    return rows / chunk + (rows % chunk != 0);
  }
};

}  // namespace gufo::models::inkling2
