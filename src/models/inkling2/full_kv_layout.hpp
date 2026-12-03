#pragma once

// Layout of one canonical E4M3 K or V row. Eight heads each store 128
// payload bytes and one binary16 power-of-two scale. Putting the scales
// after the payload keeps every row and every head vector-load aligned.
#include <cstddef>
#include <cstdint>

namespace gufo::models::inkling2 {

inline constexpr int kFullKvHeads = 8;
inline constexpr int kFullKvHeadChannels = 128;
inline constexpr int kFullKvPayloadBytes = kFullKvHeads * kFullKvHeadChannels;
inline constexpr std::size_t kFullKvE4m3RowBytes =
    kFullKvPayloadBytes + kFullKvHeads * sizeof(std::uint16_t);
inline constexpr std::uint32_t kFullKvE4m3LayoutVersion = 2;
static_assert(kFullKvE4m3RowBytes % 16 == 0);

}  // namespace gufo::models::inkling2
