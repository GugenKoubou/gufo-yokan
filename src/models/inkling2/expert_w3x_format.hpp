// Paiton W3X v1 の読み出し形式。64入力ごとに24バイトの符号と
// 1バイトのE4M3FNスケールを持ち、GPUでは行末だけを4バイトにそろえる。
#pragma once

#include <cstddef>
#include <cstdint>

namespace gufo::models::inkling2::w3x {

inline constexpr int kLayers = 24;
inline constexpr int kExperts = 128;
inline constexpr int kHidden = 2304;
inline constexpr int kFf = 1152;
inline constexpr int kGroup = 64;
inline constexpr int kGroupCodeBytes = 24;
inline constexpr int kNvfp4GroupBytes = 36;
inline constexpr int kRowAlignment = 4;
inline constexpr char kCacheTag[] = "paiton-w3x-0b824fcf-v2";

#if defined(__HIP__)
#define GUFO_W3X_HOST_DEVICE __host__ __device__
#else
#define GUFO_W3X_HOST_DEVICE
#endif

GUFO_W3X_HOST_DEVICE inline constexpr int CodeBytes(int input_channels) {
  return input_channels / kGroup * kGroupCodeBytes;
}

GUFO_W3X_HOST_DEVICE inline constexpr int RowBytes(int input_channels) {
  const int bytes = CodeBytes(input_channels) + input_channels / kGroup;
  return (bytes + kRowAlignment - 1) / kRowAlignment * kRowAlignment;
}

inline constexpr int Nvfp4RowBytes(int input_channels) {
  return input_channels / kGroup * kNvfp4GroupBytes;
}

inline constexpr int GateUpSourceRow(int row) {
  return 2 * (row % kFf) + row / kFf;
}

inline constexpr bool IsFiniteScale(std::uint8_t byte) {
  return (byte & 0x7f) != 0x7f;
}

// 4個の連続する3ビット値を、dot4の符号付き8ビット入力に並べる。
GUFO_W3X_HOST_DEVICE inline constexpr std::uint32_t
ExpandFourCodes(std::uint32_t bits) {
  const std::uint32_t bytes = (bits & 0x007u) | ((bits & 0x038u) << 5) |
                              ((bits & 0x1c0u) << 10) | ((bits & 0xe00u) << 15);
  // フィールドuは q+4。uの上位ビットが0なら各符号バイトを0xfcで満たす。
  return (bytes & 0x03030303u) | ((~bytes & 0x04040404u) * 63u);
}

GUFO_W3X_HOST_DEVICE inline constexpr std::uint64_t
ReadSixCodeBytes(const std::uint32_t* words, int chunk) {
  const int at = chunk * 3 / 2;
  return ((static_cast<std::uint64_t>(words[at + 1]) << 32) | words[at]) >>
         (16 * (chunk % 2));
}

// NaNコードはローダーで排除する。有限値はsigned zeroまで保持する。
GUFO_W3X_HOST_DEVICE inline constexpr float DecodeScale(std::uint8_t byte) {
  const int exp = (byte >> 3) & 15;
  const float mantissa = static_cast<float>(byte & 7);
  const float value = exp == 0
      ? mantissa * (1.f / 512.f)
      : (1.f + mantissa * (1.f / 8.f)) * static_cast<float>(1 << exp) * (1.f / 128.f);
  return byte & 0x80 ? -value : value;
}

#undef GUFO_W3X_HOST_DEVICE

}  // namespace gufo::models::inkling2::w3x
