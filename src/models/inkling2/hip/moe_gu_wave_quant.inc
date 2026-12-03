// Expertのgate/upをwave内の16チャネルに集約し、LDSを介さず量子化する。
// fast.hipのgrouped MoE用データ配置と内積プリミティブを使用する。

constexpr int kMoeWaveQuantChannels = 16;

/// 16レーンの活性化をdown用の2面とスケールへ変換する。
template<int K, int UEL>
__device__ __forceinline__ void StoreMoeWaveQuant(
    float a, uint8_t* output, int group, int lane) {
  constexpr int C = kMoeWaveQuantChannels, NG = K / C, NU = K / UEL;
  constexpr int CPU = UEL / C, Words = C / sizeof(uint32_t);
  float peak = fabsf(a);
#pragma unroll
  for (int step = C / 2; step > 0; step /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, step, C));
  peak = fmaxf(0.f, peak);
  const float sc = peak / 127.f, id = peak > 0.f ? 127.f / peak : 0.f;
  const float q = rintf(a * id);
  const float sc2 = sc * (1.0f / 254.0f);
  const float id2 = sc > 0.f ? 254.0f / sc : 0.f;
  const float r = (a - q * sc) * id2;
  const int first = (lane % C) & ~(Words - 1);
  const uint32_t word0 = pack4(__shfl(q, first, C), __shfl(q, first + 1, C),
                               __shfl(q, first + 2, C), __shfl(q, first + 3, C));
  const uint32_t word1 = pack4(__shfl(r, first, C), __shfl(r, first + 1, C),
                               __shfl(r, first + 2, C), __shfl(r, first + 3, C));
  if (lane < C && lane % Words == 0) {
    const int index = (group % CPU) * NU + group / CPU;
    const int word = index * Words + lane / Words;
    reinterpret_cast<uint32_t*>(output)[word] = word0;
    reinterpret_cast<uint32_t*>(output + K)[word] = word1;
    if (lane == 0) {
      auto* scales = reinterpret_cast<float*>(output + 2 * K);
      scales[group] = sc;
      scales[NG + group] = sc2;
    }
  }
}

/// 1 waveが1 expertの連続16チャネルを処理する。各行は従来の16レーン内積を使う。
/// チャネルを順に計算して、活性化を対応するレーンに保持する。
template<int FMT, int K, int BW, bool Compact, bool MaskTail, bool SpecializeTail>
__global__ void __launch_bounds__(BW * WS) k_moe_gu_wave_quant(
    const uint8_t* __restrict__ weights, const float* __restrict__ escale,
    const uint8_t* __restrict__ qx, const int* __restrict__ sorted,
    const int* __restrict__ ue, const int* __restrict__ ub,
    const int* __restrict__ un, const int* __restrict__ nd,
    float* __restrict__ quant_buffer, int ff, int res) {
  constexpr int C = kMoeWaveQuantChannels, DownK = 1152, UEL = Fm<FMT>::UEL;
  static_assert(WS == 2 * C);
  const int lane = threadIdx.x % WS, lir = lane % C;
  const int group = blockIdx.y * BW + threadIdx.x / WS;
  if (group >= ff / C)
    return;

  constexpr size_t row_bytes = (K / UEL) * Fm<FMT>::BYTES;
  for (int k = blockIdx.x; k < *nd; k += gridDim.x) {
    const int expert = ue[k] & 127, begin = ub[k], count = un[k];
    const auto* rows = weights + (size_t)expert * 2 * ff * row_bytes;
    const float scale = escale ? escale[expert] : 1.f;
    const auto compute_group = [&](auto width, int first, int valid) {
      constexpr int B = decltype(width)::value;
      const uint8_t* inputs[B];
#pragma unroll
      for (int b = 0; b < B; ++b)
        inputs[b] = qx + (size_t)(sorted[first + min(b, valid - 1)] >> 3) * kQB<K>;
      float activation[B]{};
      // 重みを16行分保持するとレジスタを圧迫するため、候補組ごとに再読する。
#pragma unroll 1
      for (int channel = 0; channel < C; ++channel) {
        const int row = group * C + channel + (lane >= C ? ff : 0);
        RowRegs<FMT, K, C> loaded;
        row_load<FMT, K, C, true>(rows + (size_t)row * row_bytes, lir, loaded);
        float acc[B];
        if constexpr (FMT == FMT_NVFP4) {
          RowDec<K, C> decoded;
          row_decode<K, C, true>(loaded, lir, decoded);
          row_dot_g<K, C, B>(decoded, inputs, res, lir, acc);
        } else {
          row_dot_q8g<K, C, B>(loaded, inputs, res, lir, acc);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
          const float gate = __shfl(acc[b], b, WS);
          const float up = __shfl(acc[b], C + b, WS);
          if (lane == channel && b < valid)
            activation[b] = situ(gate * scale, up * scale);
        }
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        if (b < valid) {
          const int pair = sorted[first + b];
          auto* output = reinterpret_cast<uint8_t*>(quant_buffer);
          StoreMoeWaveQuant<DownK, UEL>(
              activation[b], output + (size_t)pair * kQB<DownK>, group, lane);
        }
      }
    };
    for (int c = 0; c < count; c += kGrp) {
      const int valid = min(kGrp, count - c);
      if constexpr (SpecializeTail) {
        if (valid == 2) {
          compute_group(std::integral_constant<int, 2>{}, begin + c, 2);
          continue;
        }
        if (valid == 3) {
          compute_group(std::integral_constant<int, 3>{}, begin + c, 3);
          continue;
        }
      }
      if constexpr (MaskTail) {
        if (valid < kGrp) {
#pragma unroll 1
          for (int b = 0; b < valid; ++b)
            compute_group(std::integral_constant<int, 1>{}, begin + c + b, 1);
          continue;
        }
      }
      if constexpr (Compact) {
        compute_group(std::integral_constant<int, kGrp>{}, begin + c, valid);
      } else {
        with_rows<FMT, K, C, kGrp>(valid, [&](auto width) {
          compute_group(width, begin + c, decltype(width)::value);
        });
      }
    }
  }
}
