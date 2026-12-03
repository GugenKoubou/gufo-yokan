// Q8_0の首位を保つ幅1の出力ヘッド。3ビットの全語彙採点に誤差上限を
// 付け、上限から落とせない語彙だけ元のQ8_0で再採点する。
namespace {
constexpr int kW3HeadThreads = 256;
constexpr int kW3HeadWaves = kW3HeadThreads / WS;
constexpr int kW3HeadFallbackBlocks = 512;
constexpr int kW3HeadScaleCount = 2 * kHeadK / 16;
constexpr int kW3HeadPlaneCount = 4 * kHeadUnits;
constexpr int kW3HeadControlFields = kCertifiedW3HeadControlFields;
constexpr int kW3HeadMaskStart = kW3HeadControlFields + kCertifiedW3HeadShortlist;
constexpr int kW3HeadFallbackFull = 1;
constexpr int kW3HeadFallbackMasked = 2;
static_assert(kCertifiedW3HeadMaskBits == WS);
constexpr int kW3HeadBoundUnits = kHeadUnits / kCertifiedW3HeadBoundGroups;
constexpr int kW3HeadBoundLanes = WS / kCertifiedW3HeadBoundGroups;
constexpr int kW3HeadNormWaves = kW3HeadWaves / kCertifiedW3HeadBoundGroups;
static_assert(kHeadUnits % kCertifiedW3HeadBoundGroups == 0);
static_assert(WS % kCertifiedW3HeadBoundGroups == 0);
static_assert(kW3HeadWaves % kCertifiedW3HeadBoundGroups == 0);
constexpr float kW3HeadRelativePad = 0x1p-15f;
constexpr float kW3HeadAbsolutePad = 0x1p-50f;
constexpr float kW3HeadCapRange = 4.0f;
constexpr float kW3HeadCapMargin = 1.0f / 64.0f;

__device__ __forceinline__ bool IsFiniteW3Head(float value) {
  return (__float_as_uint(value) & 0x7fffffffu) < 0x7f800000u;
}

template <int Quad>
__device__ __forceinline__ void W3HeadBoundQuartet(
    const dense_w3::Block& block, const int8_t* q8, float scale,
    double& diff2, double& q82, double& w32) {
  const auto codes = dense_w3::Expand<Quad>(block);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const double a = static_cast<double>(scale) * q8[4 * Quad + j];
    const double b = static_cast<double>(block.scale) *
                     static_cast<int8_t>(codes >> (8 * j));
    const double error = a - b;
    diff2 += error * error;
    q82 += a * a;
    w32 += b * b;
  }
}

__global__ void k_w3_head_bounds(const uint8_t* q8, const dense_w3::Block* w3,
                                 float* bounds, int vocab) {
  const int row = blockIdx.x * kW3HeadWaves + threadIdx.x / WS;
  const int lane = threadIdx.x % WS;
  if (row >= vocab)
    return;
  const int group = lane / kW3HeadBoundLanes;
  const int local_lane = lane % kW3HeadBoundLanes;
  const int first = group * kW3HeadBoundUnits;
  const auto output = static_cast<std::size_t>(row) * kCertifiedW3HeadBoundGroups + group;
  double diff2 = 0.0, q82 = 0.0, w32 = 0.0;
  bool valid = true;
  for (int u = first + local_lane; u < first + kW3HeadBoundUnits; u += kW3HeadBoundLanes) {
    const auto index = static_cast<size_t>(row) * kHeadUnits + u;
    const auto* previous = q8 + index * kHeadQ8Bytes;
    const float scale = __half2float(*reinterpret_cast<const __half*>(previous));
    const auto block = w3[index];
    if (!IsFiniteW3Head(scale) || !IsFiniteW3Head(block.scale)) {
      valid = false;
      continue;
    }
    const auto* codes = reinterpret_cast<const int8_t*>(previous + 2);
    [&]<std::size_t... Quad>(std::index_sequence<Quad...>) {
      (W3HeadBoundQuartet<Quad>(block, codes, scale, diff2, q82, w32), ...);
    }(std::make_index_sequence<8>{});
  }
  if (__any(!valid)) {
    if (local_lane == 0)
      bounds[output] = INFINITY;
    return;
  }
#pragma unroll
  for (int o = kW3HeadBoundLanes / 2; o > 0; o >>= 1) {
    diff2 += __shfl_xor(diff2, o, WS);
    q82 += __shfl_xor(q82, o, WS);
    w32 += __shfl_xor(w32, o, WS);
  }
  // 区間ごとに Cauchy–Schwarz を適用し、活性化の大きい区間と
  // 重み誤差の大きい区間が異なる場合の上限を狭める。丸め分も各区間に加える。
  if (local_lane == 0)
    bounds[output] = static_cast<float>((sqrt(diff2) +
        kW3HeadRelativePad * (sqrt(q82) + sqrt(w32))) *
        (1.0 + kW3HeadRelativePad));
}

__global__ void k_w3_head_input(const float* x, v4u* qa, float* scales) {
  __shared__ v4u aq[kW3HeadPlaneCount];
  alignas(16) __shared__ float asc[kW3HeadScaleCount];
  __shared__ double norms[kW3HeadWaves];
  const int t = threadIdx.x;
  bool valid = true;
  for (int j = t; j < kHeadK; j += blockDim.x) {
    const float magnitude = fabsf(x[j]);
    // int8化時の逆スケールがあふれる値域では証明を使わない。
    valid &= IsFiniteW3Head(magnitude) && magnitude <= 65504.0f &&
             (magnitude == 0.0f || magnitude >= 0x1p-100f);
  }
  if (__syncthreads_or(!valid)) {
    if (t == 0)
      scales[kW3HeadScaleCount] = INFINITY;
    return;
  }
  quant_act<kHeadK, 1, 32>(x, aq, asc, 1);
  for (int j = t; j < kW3HeadPlaneCount; j += blockDim.x)
    qa[j] = aq[j];
  for (int j = t; j < kW3HeadScaleCount; j += blockDim.x)
    scales[j] = asc[j];
  constexpr int kNormThreads = kW3HeadNormWaves * WS;
  constexpr int kNormScaleCount = 2 * kW3HeadBoundUnits;
  const int first_scale_group = (t / kNormThreads) * kNormScaleCount;
  double sum = 0.0;
  for (int i = t % kNormThreads; i < kNormScaleCount; i += kNormThreads) {
    const int g = first_scale_group + i;
    // quant_act<K,1,32> の2つの16値区間は、連続スケールと異なり
    // それぞれ72個の量子化レコードに分けて格納されている。
    const int address = (g % 2) * kHeadUnits + g / 2;
    const auto first = aq[address];
    const auto second = aq[2 * kHeadUnits + address];
    const double first_scale = asc[g];
    const double second_scale = asc[kHeadK / 16 + g];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int a = static_cast<int8_t>(first[i] >> (8 * j));
        const int b = static_cast<int8_t>(second[i] >> (8 * j));
        const double absolute = abs(a) * first_scale + abs(b) * second_scale;
        sum += absolute * absolute;
      }
  }
#pragma unroll
  for (int o = WS / 2; o > 0; o >>= 1)
    sum += __shfl_xor(sum, o, WS);
  if (t % WS == 0)
    norms[t / WS] = sum;
  __syncthreads();
  if (t < kCertifiedW3HeadBoundGroups) {
    double total = 0.0;
#pragma unroll
    for (int wave = 0; wave < kW3HeadNormWaves; ++wave)
      total += norms[t * kW3HeadNormWaves + wave];
    scales[kW3HeadScaleCount + t] = static_cast<float>(
        sqrt(total) * (1.0 + kW3HeadRelativePad));
  }
}

__global__ void k_w3_head_score(const dense_w3::Block* w3, const v4u* aq,
                                const float* asc, float* scores, int vocab) {
  const int row = blockIdx.x * kW3HeadWaves + threadIdx.x / WS;
  const int lane = threadIdx.x % WS;
  if (row >= vocab)
    return;
  if (!IsFiniteW3Head(asc[kW3HeadScaleCount])) {
    if (lane == 0)
      scores[row] = 0.0f;
    return;
  }
  const auto* weights = w3 + static_cast<size_t>(row) * kHeadUnits;
  float score[1] = {};
#pragma unroll
  for (int base = 0; base < kHeadUnits; base += WS) {
    const int u = base + lane;
    if (u < kHeadUnits) {
      const auto block = weights[u];
      const v4u low{dense_w3::Expand<0>(block), dense_w3::Expand<1>(block),
                    dense_w3::Expand<2>(block), dense_w3::Expand<3>(block)};
      const v4u high{dense_w3::Expand<4>(block), dense_w3::Expand<5>(block),
                     dense_w3::Expand<6>(block), dense_w3::Expand<7>(block)};
      q8_unit_c<1, kHeadK>(low, high, block.scale, aq, asc, u, 0, score);
      q8_unit_c<1, kHeadK>(low, high, block.scale, aq + 2 * kHeadUnits,
                           asc + kHeadK / 16, u, 0, score);
    }
  }
  const float reduced = wsum(score[0]);
  if (lane == 0)
    scores[row] = reduced;
}

__device__ __forceinline__ float W3HeadScoreQ8(const uint8_t* q8, int row,
                                             const v4u* qa, const float* scales) {
  float score[1];
  row_dot<FMT_Q8, kHeadK, WS, 1>(
      q8 + static_cast<size_t>(row) * kHeadUnits * kHeadQ8Bytes, qa, scales,
      2 * kHeadUnits, kHeadK / 16, 1, 0, threadIdx.x % WS, score);
  return score[0];
}

__global__ void k_w3_head_seed(const uint8_t* q8, const v4u* qa,
                              const float* scales, int* control,
                              const int* winner, float* exact, float cap) {
  const int lane = threadIdx.x;
  const int seed = *winner;
  const bool valid = IsFiniteW3Head(scales[kW3HeadScaleCount]);
  const float raw = valid ? W3HeadScoreQ8(q8, seed, qa, scales) : 0.0f;
  if (lane == 0) {
    const bool fallback = !valid || !IsFiniteW3Head(raw) ||
        (cap > 0.0f && fabsf(raw) >= kW3HeadCapRange * cap);
    control[0] = 1;
    control[1] = fallback ? kW3HeadFallbackFull : 0;
    const float margin = cap > 0.0f ? cap * kW3HeadCapMargin : 0.0f;
    control[2] = __float_as_int(raw - margin);
    control[kW3HeadControlFields] = seed;
    exact[0] = cap > 0.0f ? cap * tanhf(raw / cap) : raw;
  }
}

__global__ void k_w3_head_challengers(const float* approximate,
                                     const float* bounds, const float* scales,
                                     int* control, int vocab, float cap) {
  if (control[1])
    return;
  const float cutoff = __int_as_float(control[2]);
  const int seed = control[kW3HeadControlFields];
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x % WS;
  bool check = false;
  if (row < vocab && row != seed) {
    const float score = approximate[row];
    const auto base = static_cast<std::size_t>(row) * kCertifiedW3HeadBoundGroups;
    float radius = 0.0f;
    bool valid = true;
#pragma unroll
    for (int group = 0; group < kCertifiedW3HeadBoundGroups; ++group) {
      const float bound = bounds[base + group];
      valid &= IsFiniteW3Head(bound);
      radius = fmaf(bound, scales[kW3HeadScaleCount + group], radius);
    }
    radius = radius * (1.0f + kW3HeadRelativePad) + kW3HeadAbsolutePad;
    // ROCmのtanhf公称2 ULPの範囲より内側だけを除外する。cap/64
    // の生スコア差は、|logit/cap|<=4でのtanhの最小勾配と丸めを
    // 含めても十分な差がある。境界外と同点は必ず再採点する。
    const float upper = nextafterf(score + radius, INFINITY);
    const float lower = nextafterf(score - radius, -INFINITY);
    check = !valid || !IsFiniteW3Head(score) || !IsFiniteW3Head(radius) ||
            upper >= cutoff ||
            (cap > 0.0f && lower <= -kW3HeadCapRange * cap);
  }
  const auto mask = static_cast<uint32_t>(__ballot(check));
  if (lane == 0 && row < vocab) {
    const uint32_t seed_mask = row / WS == seed / WS ? 1u << (seed % WS) : 0;
    reinterpret_cast<uint32_t*>(control + kW3HeadMaskStart)[row / WS] =
        mask | seed_mask;
  }
  if (mask == 0)
    return;
  const int boundary = lane == 0 ? atomicAdd(control, __popc(mask)) : 0;
  const int first = __shfl(boundary, 0, WS);
  if (check) {
    const int dest = first + __popc(mask & ((1u << lane) - 1u));
    if (dest < kCertifiedW3HeadShortlist)
      control[kW3HeadControlFields + dest] = row;
  }
}

__global__ void k_w3_head_rescore(const uint8_t* q8, const v4u* qa,
                                 const float* scales, const int* control,
                                 float* exact, float cap) {
  const int pick = 1 + blockIdx.x * kW3HeadWaves + threadIdx.x / WS;
  const int count = control[0];
  if (control[1] || pick >= count || count > kCertifiedW3HeadShortlist)
    return;
  const int row = control[kW3HeadControlFields + pick];
  const float raw = W3HeadScoreQ8(q8, row, qa, scales);
  if (threadIdx.x % WS == 0)
    exact[pick] = cap > 0.0f ? cap * tanhf(raw / cap) : raw;
}

__global__ void k_w3_head_resolve(const float* exact, int* control,
                                 int* winner, unsigned* counters) {
  __shared__ float values[kW3HeadWaves];
  __shared__ int ids[kW3HeadWaves];
  const int count = control[0];
  const int t = threadIdx.x;
  const int fallback = control[1];
  if (fallback || count > kCertifiedW3HeadShortlist) {
    if (t == 0) {
      control[1] = fallback ? fallback : kW3HeadFallbackMasked;
      ++counters[0];
      ++counters[1];
      if (!fallback) {
        ++counters[3];
        counters[2] += count;
      }
    }
    return;
  }
  float best = -INFINITY;
  int id = 0x7fffffff;
  for (int i = t; i < count; i += blockDim.x) {
    const float value = exact[i];
    const int candidate = control[kW3HeadControlFields + i];
    if (value > best || (value == best && candidate < id)) {
      best = value;
      id = candidate;
    }
  }
#pragma unroll
  for (int o = WS / 2; o > 0; o >>= 1) {
    const float next = __shfl_xor(best, o, WS);
    const int candidate = __shfl_xor(id, o, WS);
    if (next > best || (next == best && candidate < id)) {
      best = next;
      id = candidate;
    }
  }
  if (t % WS == 0) {
    values[t / WS] = best;
    ids[t / WS] = id;
  }
  __syncthreads();
  if (t == 0) {
    for (int w = 1; w < kW3HeadWaves; ++w)
      if (values[w] > best || (values[w] == best && ids[w] < id)) {
        best = values[w];
        id = ids[w];
      }
    ++counters[0];
    counters[2] += count;
    if (!IsFiniteW3Head(best)) {
      control[1] = kW3HeadFallbackFull;
      ++counters[1];
    } else {
      *winner = id;
    }
  }
}

// 証明範囲外は全語彙を処理する。候補リストの容量を超えた場合は、
// 残しておいた語彙ビットマスクから必要なQ8行に直接進む。
__global__ void __launch_bounds__(kW3HeadThreads)
    k_w3_head_fallback(const uint8_t* q8, const float* x, const v4u* qa,
                       const float* scales, const int* control, float* partial,
                       int vocab, float cap) {
  const int mode = control[1];
  if (!mode)
    return;
  __shared__ v4u aq[kW3HeadPlaneCount];
  alignas(16) __shared__ float asc[kW3HeadScaleCount];
  __shared__ float values[kW3HeadWaves];
  __shared__ int ids[kW3HeadWaves];
  if (IsFiniteW3Head(scales[kW3HeadScaleCount]))
    load_quantized_act<kHeadK, 1>(qa, scales, 1, aq, asc);
  else
    quant_act<kHeadK, 1, 32>(x, aq, asc, g_res);

  const int wave = threadIdx.x / WS;
  const bool first_lane = threadIdx.x % WS == 0;
  float best = -INFINITY;
  int id = 0x7fffffff;
  const auto score_row = [&](int row) {
    const float raw = W3HeadScoreQ8(q8, row, aq, asc);
    if (first_lane) {
      const float score = cap > 0.0f ? cap * tanhf(raw / cap) : raw;
      if (score > best) {
        best = score;
        id = row;
      }
    }
  };
  if (mode == kW3HeadFallbackMasked) {
    const auto* masks = reinterpret_cast<const uint32_t*>(control + kW3HeadMaskStart);
    const int words = (vocab + WS - 1) / WS;
    for (int word = blockIdx.x; word < words; word += gridDim.x) {
      uint32_t remaining = masks[word];
      for (int skip = 0; skip < wave && remaining; ++skip)
        remaining &= remaining - 1;
      while (remaining) {
        score_row(word * WS + __builtin_ctz(remaining));
#pragma unroll
        for (int slot = 0; slot < kW3HeadWaves; ++slot)
          remaining &= remaining - 1;
      }
    }
  } else {
    const int stride = gridDim.x * kW3HeadWaves;
    for (int row = blockIdx.x * kW3HeadWaves + wave; row < vocab; row += stride)
      score_row(row);
  }
  if (first_lane) {
    values[wave] = best;
    ids[wave] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < kW3HeadWaves; ++w)
      if (values[w] > best || (values[w] == best && ids[w] < id)) {
        best = values[w];
        id = ids[w];
      }
    partial[2 * blockIdx.x] = best;
    partial[2 * blockIdx.x + 1] = __int_as_float(id);
  }
}
}  // namespace

std::size_t CertifiedW3HeadBytes(int vocab) {
  return dense_w3::Bytes(vocab, kHeadK);
}

void BuildCertifiedW3Head(hipStream_t s, const void* q8, void* packed,
                          float* bounds, int vocab) {
  dense_w3::PackQ8(s, q8, packed, vocab, kHeadK);
  k_w3_head_bounds<<<(vocab + kW3HeadWaves - 1) / kW3HeadWaves,
                      kW3HeadThreads, 0, s>>>(
      static_cast<const uint8_t*>(q8),
      static_cast<const dense_w3::Block*>(packed), bounds, vocab);
  Chk("build certified W3 head");
}

void CertifiedW3HeadArgmax(hipStream_t s, const CertifiedW3HeadArgs& a) {
  const int score_blocks = (a.vocab + kW3HeadWaves - 1) / kW3HeadWaves;
  const auto* q8 = static_cast<const uint8_t*>(a.q8);
  const auto* packed = static_cast<const dense_w3::Block*>(a.packed);
  auto* qa = static_cast<v4u*>(a.quantized);
  auto* qs = a.quant_scales;
  int* fallback = a.control + 1;
  k_w3_head_input<<<1, kW3HeadThreads, 0, s>>>(a.x, qa, qs);
  k_w3_head_score<<<score_blocks, kW3HeadThreads, 0, s>>>(
      packed, qa, qs, a.scores, a.vocab);
  RowsArgmax(s, a.scores, 1, a.vocab, a.reduction, a.winner);
  k_w3_head_seed<<<1, WS, 0, s>>>(q8, qa, qs, a.control, a.winner, a.exact, a.softcap);
  k_w3_head_challengers<<<(a.vocab + kW3HeadThreads - 1) / kW3HeadThreads,
                          kW3HeadThreads, 0, s>>>(
      a.scores, a.bounds, qs, a.control, a.vocab, a.softcap);
  k_w3_head_rescore<<<(kCertifiedW3HeadShortlist - 1 + kW3HeadWaves - 1) /
                         kW3HeadWaves, kW3HeadThreads, 0, s>>>(
      q8, qa, qs, a.control, a.exact, a.softcap);
  k_w3_head_resolve<<<1, kW3HeadThreads, 0, s>>>(a.exact, a.control, a.winner, a.counters);
  const int fallback_blocks = std::min(kW3HeadFallbackBlocks, score_blocks);
  float* partial = a.vocab == 1 ? a.reduction : a.scores;
  k_w3_head_fallback<<<fallback_blocks, kW3HeadThreads, 0, s>>>(
      q8, a.x, qa, qs, a.control, partial, a.vocab, a.softcap);
  k_rows_argmax2<true><<<1, 1, 0, s>>>(
      partial, fallback_blocks, a.winner, fallback);
  Chk("certified W3 head");
}
