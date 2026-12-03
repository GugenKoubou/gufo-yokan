// Decodeの注意射影。対象行列は圧縮したまま読み、使用するwaveだけで展開する。
// Q8_0とW3を行列単位で分け、同じ入力量子化・内積・縮約を使う。
namespace {
constexpr int kW3ProjLanes = 16;
constexpr int kW3ProjGroup = dense_w3::kGroup;
constexpr int kW3ProjWaves = 8;
constexpr int kW3ProjNarrowRows = 32;
constexpr int kW3ProjInput = 2304;
constexpr int kW3OutInput = 3072;

struct W3ProjUnit {
  v4u lo;
  v4u hi;
  float scale;
};

template<bool W3>
__device__ __forceinline__ W3ProjUnit LoadW3ProjUnit(const uint8_t* row, int unit) {
  if constexpr (W3) {
    using dense_w3::Expand;
    const auto packed = reinterpret_cast<const dense_w3::Block*>(row)[unit];
    return {
        {Expand<0>(packed), Expand<1>(packed), Expand<2>(packed), Expand<3>(packed)},
        {Expand<4>(packed), Expand<5>(packed), Expand<6>(packed), Expand<7>(packed)},
        packed.scale
    };
  } else {
    const auto* p = row + static_cast<size_t>(unit) * dense_w3::kQ8Bytes;
    return {*(const v4u_a2*)(p + 2), *(const v4u_a2*)(p + 18),
            __half2float(*(const __half*)p)};
  }
}

struct W3ProjMatrix {
  const uint8_t* weights;
  int input;
  int first;
  bool w3;
};

__device__ __forceinline__ W3ProjMatrix FindW3ProjMatrix(
    const MultiP& p, int row, unsigned mask) {
  W3ProjMatrix matrix{p.W[0], p.in[0], p.cum[0], (mask & 1u) != 0};
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < p.n && row >= p.cum[i])
      matrix = {p.W[i], p.in[i], p.cum[i], (mask & (1u << i)) != 0};
  }
  return matrix;
}

template<int K, int B, bool W3>
__device__ __forceinline__ void W3ProjDot(
    const uint8_t* row, const v4u* aq, const float* scales, int lane, float (&acc)[B]) {
  constexpr int units = K / kW3ProjGroup;
  constexpr int kScaleCount = K / 16;
  const auto accumulate_unit = [&](int first) __attribute__((always_inline)) {
    const int unit = first + lane;
    if (unit < units) {
      const W3ProjUnit weight = LoadW3ProjUnit<W3>(row, unit);
      q8_unit_c<B, K>(weight.lo, weight.hi, weight.scale, aq, scales, unit, 0, acc);
      q8_unit_c<B, K>(weight.lo, weight.hi, weight.scale, aq + B * 2 * units,
                      scales + B * kScaleCount, unit, 0, acc);
    }
  };
  if constexpr (B == 1) {
#pragma unroll
    for (int first = 0; first < units; first += kW3ProjLanes)
      accumulate_unit(first);
  } else {
    // 次の32重みと複数位置の活性化を同時に保持するのを避ける。
#pragma unroll 1
    for (int first = 0; first < units; first += kW3ProjLanes)
      accumulate_unit(first);
  }
#pragma unroll
  for (int b = 0; b < B; ++b)
#pragma unroll
    for (int offset = kW3ProjLanes / 2; offset > 0; offset >>= 1)
      acc[b] += __shfl_xor(acc[b], offset, WS);
}

// 1位置は従来と同じ起動内の量子化。複数位置は行列間でも量子化結果を共有する。
template<int K, int B>
__global__ void __launch_bounds__(kW3ProjWaves * WS)
    k_w3_project_narrow(MultiP p, unsigned w3_mask, const float* x,
                        float* y, const v4u* planes, const float* scales, int ni) {
  if constexpr (K == kW3ProjInput) {
    if (blockIdx.x < p.ntb) {
      tiny_row<B>(p, x, blockIdx.x * kW3ProjWaves + threadIdx.x / WS,
                  threadIdx.x % WS);
      return;
    }
  }
  constexpr int vals = K / 16;
  const int first_row = (blockIdx.x - p.ntb) * kW3ProjNarrowRows;
  const auto matrix = K == kW3OutInput ? W3ProjMatrix{p.W[0], 0, 0, true}
                                     : FindW3ProjMatrix(p, first_row, w3_mask);
  __shared__ v4u aq[2 * B * vals];
  alignas(16) __shared__ float asc[2 * B * vals];
  if constexpr (B == 1) {
    quant_act<K, B, kW3ProjGroup, 1>(x + matrix.input * K, aq, asc, g_res, p.ldx);
  } else {
    const int offset = matrix.input * 2 * vals;
    load_quantized_act<K, B>(planes + offset, scales + offset, ni, aq, asc);
  }

  const int lane = threadIdx.x % kW3ProjLanes;
  constexpr int subgroup_count = kW3ProjWaves * WS / kW3ProjLanes;
  const int matrix_offset = first_row - matrix.first;
  const auto dot_rows = [&]<bool W3>() __attribute__((always_inline)) {
    constexpr size_t stride = K / kW3ProjGroup *
        (W3 ? sizeof(dense_w3::Block) : dense_w3::kQ8Bytes);
#pragma unroll 1
    for (int offset = threadIdx.x / kW3ProjLanes; offset < kW3ProjNarrowRows;
         offset += subgroup_count) {
      float acc[B]{};
      const auto* packed = matrix.weights + static_cast<size_t>(matrix_offset + offset) * stride;
      W3ProjDot<K, B, W3>(packed, aq, asc, lane, acc);
      if (lane == 0)
#pragma unroll
        for (int b = 0; b < B; ++b)
          y[static_cast<size_t>(b) * p.ldy + first_row + offset] = acc[b];
    }
  };
  if constexpr (K == kW3OutInput)
    dot_rows.template operator()<true>();
  else if (matrix.w3)
    dot_rows.template operator()<true>();
  else
    dot_rows.template operator()<false>();
}

template<int K, bool W3>
__device__ __forceinline__ MmaLeafWeights<K, kW3ProjLanes> LoadW3ProjLeaf(
    const uint8_t* row, int lane) {
  MmaLeafWeights<K, kW3ProjLanes> packed;
#pragma unroll
  for (int i = 0; i < packed.kUnits; ++i) {
    const int unit = i * kW3ProjLanes + lane;
    if (unit < K / kW3ProjGroup) {
      const auto w = LoadW3ProjUnit<W3>(row, unit);
      packed.lo[i] = w.lo;
      packed.hi[i] = w.hi;
      packed.scale[i] = w.scale;
    }
  }
  return packed;
}

template<int K, bool W3>
__device__ __forceinline__ F8 W3ProjMmaLeaf(
    int leaf, const uint8_t* row, const v4u* activation, const float* scales,
    int half) {
  if constexpr (K != kW3ProjInput) {
    const auto weights = LoadW3ProjLeaf<K, W3>(row, leaf);
    return mma_leaf_cached<K, kW3ProjLanes>(leaf, weights, activation, scales,
                                           half, g_res, 0);
  } else {
    // 2304入力の混合経路では、全ユニットの展開結果を同時に保持しない。
    constexpr int units = K / kW3ProjGroup;
    constexpr int kScaleCount = K / 16;
    F8 acc{};
#pragma unroll 1
    for (int unit = leaf; unit < units; unit += kW3ProjLanes) {
      const auto w = LoadW3ProjUnit<W3>(row, unit);
      const v8i zero{};
#pragma unroll
      for (int plane = 0; plane <= g_res; ++plane) {
        const auto* a = activation + plane * 2 * units + unit;
        const v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[0], true, (v4i)w.lo, zero, false);
        const v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[units], true, (v4i)w.hi, zero, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int token = 2 * i + half;
          const auto* sc = scales + (plane * 16 + token) * kScaleCount + 2 * unit;
          acc.v[i] += w.scale * (sc[0] * (float)c0[i] + sc[1] * (float)c1[i]);
        }
      }
    }
    return acc;
  }
}

// 16位置の行列積で重みの展開を共用し、従来と同じ順で16個の部分和を縮約する。
template<int K>
__global__ void __launch_bounds__(kW3ProjWaves * WS)
    k_w3_project_wide(MultiP p, unsigned w3_mask, const v4u* qa, const float* qs,
                      float* y, int ni, int count) {
  constexpr int kTile = 16;
  constexpr int kScaleCount = K / 16;
  const int first_row = blockIdx.y * kTile;
  const auto matrix = K == kW3OutInput ? W3ProjMatrix{p.W[0], 0, 0, true}
                                     : FindW3ProjMatrix(p, first_row, w3_mask);
  const int first_token = blockIdx.x * kTile;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS;
  const int row16 = lane % kTile, half = lane / kTile;
  const int token = min(first_token + row16, count - 1);
  const auto* a = qa + static_cast<size_t>(token * ni + matrix.input) * 2 * kScaleCount;
  __shared__ float shared_scales[2 * kTile * kScaleCount];
  __shared__ float partial[kW3ProjWaves][8][WS];
  for (int i = threadIdx.x; i < 2 * kTile * kScaleCount; i += blockDim.x) {
    const int source_token = min(first_token + i / kScaleCount % kTile, count - 1);
    const int plane = i / (kTile * kScaleCount);
    shared_scales[i] = qs[((source_token * ni + matrix.input) * 2 + plane) * kScaleCount
                           + i % kScaleCount];
  }
  __syncthreads();
  const auto dot = [&]<bool W3>() __attribute__((always_inline)) {
    constexpr size_t stride = K / kW3ProjGroup *
        (W3 ? sizeof(dense_w3::Block) : dense_w3::kQ8Bytes);
    const auto* weight = matrix.weights + (first_row - matrix.first + row16) * stride;
    const auto a0 = W3ProjMmaLeaf<K, W3>(wave, weight, a, shared_scales, half);
    const auto a1 = W3ProjMmaLeaf<K, W3>(wave + kW3ProjWaves, weight, a, shared_scales, half);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      partial[wave][i][lane] = a0.v[i] + a1.v[i];
  };
  if constexpr (K == kW3OutInput)
    dot.template operator()<true>();
  else if (matrix.w3)
    dot.template operator()<true>();
  else
    dot.template operator()<false>();
  __syncthreads();
  const int out_token = first_token + 2 * wave + half;
  if (out_token < count) {
    const float a0 = partial[0][wave][lane] + partial[4][wave][lane];
    const float a1 = partial[1][wave][lane] + partial[5][wave][lane];
    const float a2 = partial[2][wave][lane] + partial[6][wave][lane];
    const float a3 = partial[3][wave][lane] + partial[7][wave][lane];
    y[static_cast<size_t>(out_token) * p.ldy + first_row + row16] = (a0 + a2) + (a1 + a3);
  }
}

template<int K>
void LaunchW3Projection(hipStream_t s, MultiP mp, const float* x, float* y,
                        int ni, int count, bool use_wide, unsigned mask,
                        const ProjectionQuantScratch& scratch) {
  const int rows = mp.cum[mp.n];
  const auto* qa = static_cast<const v4u*>(scratch.planes);
  if (count > 1)
    QuantRows(s, K, x, ni, mp.ldx, count, scratch.planes, scratch.scales);
  if (use_wide) {
    if (mp.ntb != 0)
      k_tiny_wide<kW3ProjWaves, 8><<<mp.ntb, kW3ProjWaves * WS, 0, s>>>(mp, x, count);
    constexpr int tile = 16;
    const dim3 grid((count + tile - 1) / tile, rows / tile);
    k_w3_project_wide<K><<<grid, kW3ProjWaves * WS, 0, s>>>(
        mp, mask, qa, scratch.scales, y, ni, count);
    return;
  }
  const int blocks = rows / kW3ProjNarrowRows + mp.ntb;
  for (int first = 0; first < count;) {
    constexpr int kNarrowTile = 4;
    // 幅5を4+1にせず、端数も同じ量子化バッファを使う。
    const int batch = count - first == kNarrowTile + 1 ? 3
                    : std::min(kNarrowTile, count - first);
    MultiP group = mp;
    for (int i = 0; i < group.tn; ++i)
      group.ty[i] += static_cast<size_t>(first) * group.tys[i];
    const auto launch = [&](auto tag) {
      k_w3_project_narrow<K, decltype(tag)::value><<<blocks, kW3ProjWaves * WS, 0, s>>>(
          group, mask, x + static_cast<size_t>(first) * mp.ldx,
          y + static_cast<size_t>(first) * mp.ldy,
          count == 1 ? nullptr : qa + static_cast<size_t>(first * ni) * 2 * (K / 16),
          scratch.scales + static_cast<size_t>(first * ni) * 2 * (K / 16), ni);
    };
    switch (batch) {
      case 1: launch(I<1>{}); break;
      case 2: launch(I<2>{}); break;
      case 3: launch(I<3>{}); break;
      default: launch(I<4>{}); break;
    }
    first += batch;
  }
}
}  // namespace

void ProjDenseW3(hipStream_t s, const ProjSpec& spec, const float* x, int ni,
                 float* y, int nb, int ldx, int ldy, unsigned w3_mask,
                 const ProjectionQuantScratch& scratch) {
  MultiP mp{};
  mp.n = spec.n;
  mp.res = g_res;
  mp.ldx = ldx;
  mp.ldy = ldy;
  for (int i = 0; i < spec.n; ++i) {
    if (spec.m[i] <= 0 || spec.m[i] % kW3ProjNarrowRows != 0)
      throw std::invalid_argument("inkling2: W3 attention projection requires aligned output rows");
    mp.W[i] = static_cast<const uint8_t*>(spec.w[i]);
    mp.in[i] = spec.in[i];
    mp.yoff[i] = mp.cum[i];
    mp.M[i] = spec.m[i];
    mp.cum[i + 1] = mp.cum[i] + spec.m[i];
  }
  int tiny_rows = 0;
  mp.tn = spec.tn;
  for (int i = 0; i < spec.tn; ++i) {
    mp.tw[i] = spec.tw[i];
    mp.ttype[i] = spec.ttype[i] == 0 ? 0 : spec.ttype[i] == 1 ? 1 : 2;
    mp.trows[i] = spec.trows[i];
    mp.tin[i] = spec.tin[i];
    mp.ty[i] = spec.ty[i];
    mp.tys[i] = spec.tys[i];
    tiny_rows += spec.trows[i];
  }
  mp.ntb = (tiny_rows + kW3ProjWaves - 1) / kW3ProjWaves;
  LaunchW3Projection<kW3ProjInput>(s, mp, x, y, ni, nb, nb >= (ni == 1 ? 9 : 8),
                                  w3_mask, scratch);
  Chk("dense W3 attention projection");
}

void GemvDenseW3Output(hipStream_t s, const void* weight, const float* x, float* y,
                       int rows, int nb, const ProjectionQuantScratch& scratch) {
  if (rows <= 0 || rows % kW3ProjNarrowRows != 0)
    throw std::invalid_argument("inkling2: W3 attention output requires aligned rows");
  auto mp = OneMatrix(weight, rows, rows);
  mp.ldx = kW3OutInput;
  LaunchW3Projection<kW3OutInput>(s, mp, x, y, 1, nb, nb >= 9, 1, scratch);
  Chk("dense W3 attention output");
}
