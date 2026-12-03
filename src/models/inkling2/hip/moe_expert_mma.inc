// Decode MoE: GPUで選んだ同一expertの16候補を一つのWMMAに束ねる。
// 整数内積だけを置き換え、スケールと浮動小数点の加算木は既存dot4経路と同じ。

constexpr int kMoeMmaWaves = 8;
constexpr int kMoeMmaValuesPerLane = kMoeExpertMmaRows / 2;
using MoeMmaReduction = float[kMoeMmaWaves][kMoeMmaValuesPerLane][WS];
using MoeMmaInputs = const uint8_t*[kMoeExpertMmaRows];

__device__ __forceinline__ int MoeMmaPairCount(int count) {
  return count - count % kMoeExpertMmaRows;
}

template<int Fmt, int K, int LPR>
__device__ __forceinline__ F8 MoeMmaLeaf(int leaf, const uint8_t* row,
                                       const MoeMmaInputs& input,
                                       int lane, int residual) {
  constexpr int kUnits = K / Fm<Fmt>::UEL;
  constexpr int kScales = K / 16;
  constexpr int kBytes = Fm<Fmt>::BYTES;
  const v4u* activation = reinterpret_cast<const v4u*>(input[lane % kMoeExpertMmaRows]);
  const int half = lane / kMoeExpertMmaRows;
  F8 sum{};
#pragma unroll
  for (int k = 0; k < (kUnits + LPR - 1) / LPR; ++k) {
    const int unit = leaf + k * LPR;
    if (unit >= kUnits)
      continue;
    const auto* packed = row + unit * kBytes;
    NvDec decoded;
    if constexpr (Fmt == FMT_NVFP4) {
      nv_decode(*reinterpret_cast<const uint32_t*>(packed),
                *reinterpret_cast<const v4u_a4*>(packed + 4),
                *reinterpret_cast<const v4u_a4*>(packed + 20), decoded);
    } else {
      const auto* tail = reinterpret_cast<const uint32_t*>(packed + 16);
      W3xDecode<Fmt == FMT_W3X_REGISTER>(
          row[w3x::CodeBytes(K) + unit], *reinterpret_cast<const v4u_a4*>(packed),
          v4u{tail[0], tail[1], 0u, 0u}, decoded);
    }
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
      if (plane > residual)
        break;
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        const auto* w = decoded.w + 4 * chunk;
        const v4i weights{static_cast<int>(w[0]), static_cast<int>(w[1]),
                           static_cast<int>(w[2]), static_cast<int>(w[3])};
        const auto x = activation[(4 * plane + chunk) * kUnits + unit];
        const v8i zero{};
        const v8i dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, __builtin_bit_cast(v4i, x), true, weights, zero, false);
#pragma unroll
        for (int i = 0; i < kMoeMmaValuesPerLane; ++i) {
          const auto* scales =
              reinterpret_cast<const float*>(input[2 * i + half] + 2 * K);
          sum.v[i] += decoded.ds[chunk] *
                      scales[plane * kScales + 4 * unit + chunk] *
                      static_cast<float>(dot[i]);
        }
      }
    }
  }
  return sum;
}

template<int Fmt, int K, int LPR>
__device__ __forceinline__ float MoeMmaDot(const uint8_t* row,
                                          const MoeMmaInputs& input,
                                          MoeMmaReduction& partial,
                                          int lane, int wave, int residual) {
  static_assert(LPR == kMoeMmaWaves || LPR == 2 * kMoeMmaWaves);
  F8 sum = MoeMmaLeaf<Fmt, K, LPR>(wave, row, input, lane, residual);
  if constexpr (LPR == 2 * kMoeMmaWaves) {
    // 元の16レーンの最初の加算 (leaf j + leaf j+8) はレジスタ内で行う。
    const auto high =
        MoeMmaLeaf<Fmt, K, LPR>(wave + kMoeMmaWaves, row, input, lane, residual);
#pragma unroll
    for (int i = 0; i < kMoeMmaValuesPerLane; ++i)
      sum.v[i] += high.v[i];
  }
#pragma unroll
  for (int i = 0; i < kMoeMmaValuesPerLane; ++i)
    partial[wave][i][lane] = sum.v[i];
  __syncthreads();
  const float a0 = partial[0][wave][lane] + partial[4][wave][lane];
  const float a1 = partial[1][wave][lane] + partial[5][wave][lane];
  const float a2 = partial[2][wave][lane] + partial[6][wave][lane];
  const float a3 = partial[3][wave][lane] + partial[7][wave][lane];
  return (a0 + a2) + (a1 + a3);
}

template<int Fmt, bool GateUp, bool FuseQuant>
__global__ void __launch_bounds__(kMoeMmaWaves* WS)
    k_moe_expert_wmma(const uint8_t* __restrict__ weights,
                      const float* __restrict__ scales, MoeGroups groups,
                      const float* __restrict__ routes,
                      float* __restrict__ output, int channels, int residual) {
  constexpr int kInput = GateUp ? 2304 : 1152;
  constexpr int kLpr = GateUp ? 16 : 8;
  constexpr int kRows = kMoeExpertMmaRows;
  constexpr int kRowBytes = MoeRowBytes<Fmt, kInput>();
  static_assert(!FuseQuant || GateUp);
  __shared__ int pairs[kRows];
  __shared__ MoeMmaInputs input;
  __shared__ MoeMmaReduction partial;
  alignas(16) __shared__ float activation[FuseQuant ? kRows : 1][kRows];

  const int lane = threadIdx.x % WS;
  const int wave = threadIdx.x / WS;
  const int column = lane % kRows;
  const int candidate = 2 * wave + lane / kRows;
  const int row = blockIdx.y * kRows + column;
  const auto* qx = static_cast<const uint8_t*>(groups.qx);
  const int used = groups.mma_groups ? groups.mma_groups[0] : *groups.nd;
  for (int job = blockIdx.x; job < used; job += gridDim.x) {
    const int group = groups.mma_groups ? groups.mma_groups[1 + job] : job;
    const int count = MoeMmaPairCount(groups.un[group]);
    if (count == 0)
      continue;
    const int expert = groups.ue[group];
    const auto* bank = weights + (static_cast<size_t>(expert) * (GateUp ? 2 : 1) *
                                  channels + row) * kRowBytes;
    const float scale = scales ? scales[expert] : 1.f;
    for (int offset = 0; offset < count; offset += kRows) {
      if (threadIdx.x < kRows) {
        const int p = groups.sorted[groups.ub[group] + offset + threadIdx.x];
        pairs[threadIdx.x] = p;
        input[threadIdx.x] = qx + static_cast<size_t>(GateUp ? p >> 3 : p) * kQB<kInput>;
      }
      __syncthreads();
      const int p = pairs[candidate];
      const float dot =
          MoeMmaDot<Fmt, kInput, kLpr>(bank, input, partial, lane, wave, residual);
      if constexpr (GateUp) {
        // 上の加算木を全waveが読み終えてから、同じLDSでupを縮約する。
        __syncthreads();
        const float up = MoeMmaDot<Fmt, kInput, kLpr>(
            bank + static_cast<size_t>(channels) * kRowBytes, input, partial,
            lane, wave, residual);
        const float result = situ(dot * scale, up * scale);
        if constexpr (FuseQuant) {
          activation[candidate][column] = result;
          __syncthreads();
          if (threadIdx.x < kRows) {
            auto* quantized = reinterpret_cast<uint8_t*>(output);
            quant_group16<1152, 64>(
                reinterpret_cast<const float4*>(activation[threadIdx.x]),
                quantized + static_cast<size_t>(pairs[threadIdx.x]) * kQB<1152>,
                blockIdx.y);
          }
        } else {
          output[static_cast<size_t>(p) * channels + row] = result;
        }
      } else {
        output[static_cast<size_t>(p) * channels + row] = (routes[p] * scale) * dot;
      }
      // 次の16候補までに入力・部分和・活性化の読取りを終える。
      __syncthreads();
    }
  }
}
