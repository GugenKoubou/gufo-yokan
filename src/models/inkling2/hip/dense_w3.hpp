// 32入力の3ビット重みを128ビットロードで取得するdecode用の配置。
// 重みの再量子化は初期化時に行い、行列積は固定ビット位置から展開する。
#pragma once

#include <cstddef>
#include <cstdint>

#include "src/models/inkling2/expert_w3x_format.hpp"

#if defined(__HIP__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GUFO_DENSE_W3_HD __host__ __device__
#else
#define GUFO_DENSE_W3_HD
#endif

namespace gufo::models::inkling2::dense_w3 {

inline constexpr int kGroup = 32;
inline constexpr int kQ8Bytes = 34;

struct alignas(16) Block {
  float scale;
  std::uint32_t codes[3];
};
static_assert(sizeof(Block) == 16);

GUFO_DENSE_W3_HD inline constexpr std::size_t Bytes(int rows, int columns) {
  return static_cast<std::size_t>(rows) * (columns / kGroup) * sizeof(Block);
}

GUFO_DENSE_W3_HD inline constexpr Block PackQuartets(
    float scale, std::uint32_t a, std::uint32_t b, std::uint32_t c,
    std::uint32_t d, std::uint32_t e, std::uint32_t f,
    std::uint32_t g, std::uint32_t h) {
  return {scale, {a | (b << 12) | (c << 24),
                  (c >> 8) | (d << 4) | (e << 16) | (f << 28),
                  (f >> 4) | (g << 8) | (h << 20)}};
}

template<std::size_t Quad>
GUFO_DENSE_W3_HD inline constexpr std::uint32_t Expand(const Block& block) {
  static_assert(Quad < kGroup / 4);
  constexpr std::size_t word = Quad * 12 / 32;
  constexpr std::size_t shift = Quad * 12 % 32;
  auto bits = block.codes[word] >> shift;
  if constexpr (shift > 20)
    bits |= block.codes[word + 1] << (32 - shift);
  return w3x::ExpandFourCodes(bits);
}

#if defined(__HIP__)
__device__ __forceinline__ int Quantize(float value, float inverse_step) {
  return max(-4, min(3, __float2int_rn(value * inverse_step)));
}

// 各32レーンが同じグループに参加する。元のQ8の整数値を用いて
// 少数の候補スケールを比較し、外れ値を含む場合も再構成誤差を抑える。
__device__ __forceinline__ void PackQ8Wave(const std::uint8_t* source,
                                           Block* destination) {
  const int lane = threadIdx.x % kGroup;
  const auto code = static_cast<int>(
      reinterpret_cast<const std::int8_t*>(source + sizeof(__half))[lane]);
  int lo = code;
  int hi = code;
  for (int bit = kGroup / 2; bit; bit /= 2) {
    lo = min(lo, __shfl_xor(lo, bit, kGroup));
    hi = max(hi, __shfl_xor(hi, bit, kGroup));
  }
  const float span = fmaxf(hi / 3.0f, -lo / 4.0f);
  float step = span;
  if (span != 0) {
    constexpr float factors[] = {1.0f, 0.875f, 0.75f, 0.625f};
    float best = INFINITY;
#pragma unroll
    for (float factor : factors) {
      const float candidate = span * factor;
      const int q = Quantize(code, 1.0f / candidate);
      const float residual = code - candidate * q;
      float error = residual * residual;
      for (int bit = kGroup / 2; bit; bit /= 2)
        error += __shfl_xor(error, bit, kGroup);
      const float loss = __shfl(error, 0, kGroup);
      if (loss < best) {
        best = loss;
        step = candidate;
      }
    }
  }
  const auto q = static_cast<std::uint32_t>(Quantize(code, step == 0 ? 0 : 1.0f / step) + 4);
  const std::uint32_t quartet = q | (__shfl_down(q, 1, kGroup) << 3) |
      (__shfl_down(q, 2, kGroup) << 6) | (__shfl_down(q, 3, kGroup) << 9);
  const auto a = __shfl(quartet, 0, kGroup);
  const auto b = __shfl(quartet, 4, kGroup);
  const auto c = __shfl(quartet, 8, kGroup);
  const auto d = __shfl(quartet, 12, kGroup);
  const auto e = __shfl(quartet, 16, kGroup);
  const auto f = __shfl(quartet, 20, kGroup);
  const auto g = __shfl(quartet, 24, kGroup);
  const auto h = __shfl(quartet, 28, kGroup);
  if (lane == 0) {
    const float q8_scale = __half2float(*reinterpret_cast<const __half*>(source));
    *destination = PackQuartets(q8_scale * step, a, b, c, d, e, f, g, h);
  }
}

static __global__ void PackQ8Blocks(const std::uint8_t* source, Block* destination,
                                   std::size_t groups) {
  const std::size_t block = (static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x) / kGroup;
  if (block < groups)
    PackQ8Wave(source + block * kQ8Bytes, destination + block);
}

inline void PackQ8(hipStream_t stream, const void* source, void* destination,
                   int rows, int columns) {
  constexpr int kThreads = 256;
  constexpr int kGroups = kThreads / kGroup;
  const auto groups = Bytes(rows, columns) / sizeof(Block);
  PackQ8Blocks<<<(groups + kGroups - 1) / kGroups, kThreads, 0, stream>>>(
      static_cast<const std::uint8_t*>(source), static_cast<Block*>(destination), groups);
}
#endif

}  // namespace gufo::models::inkling2::dense_w3

#undef GUFO_DENSE_W3_HD
