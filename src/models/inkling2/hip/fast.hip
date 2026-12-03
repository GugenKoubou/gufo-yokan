// Fast kernels for Inkling 2 Mini. See fast.hpp.
// MIT. Ported from ext/lab (kern.h, kern2.h, attn/attn_kernels.h of this
// repository).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "src/models/inkling2/cache_option.hpp"
#include "src/models/inkling2/expert_w3x_format.hpp"
#include "src/models/inkling2/full_kv_layout.hpp"
#include "src/models/inkling2/hip/dense_w3.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/prefill_far_v_policy.hpp"

namespace gufo::models::inkling2::fast {
namespace {

constexpr int WS = 32;
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v4u_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t v4u_a4 __attribute__((ext_vector_type(4), aligned(4)));

constexpr int FMT_Q8 = kFmtQ8, FMT_NVFP4 = kFmtNvfp4, FMT_W3X = kFmtW3x;
constexpr int FMT_W3X_REGISTER = kFmtW3xRegister;
constexpr int FMT_NVFP4_REGISTER = kFmtNvfp4Register;
template<int F>
struct Fm;
template<>
struct Fm<FMT_Q8> {
  static constexpr int BYTES = 34, UEL = 32;
};
template<>
struct Fm<FMT_NVFP4> {
  static constexpr int BYTES = 36, UEL = 64;
};
template<>
struct Fm<FMT_NVFP4_REGISTER> : Fm<FMT_NVFP4> {};
template<>
struct Fm<FMT_W3X> {
  static constexpr int BYTES = w3x::kGroupCodeBytes, UEL = w3x::kGroup;
};
template<>
struct Fm<FMT_W3X_REGISTER> : Fm<FMT_W3X> {};

template<int FMT, int K>
__device__ __forceinline__ constexpr std::size_t MoeRowBytes() {
  if constexpr (IsW3xPackedFormat(FMT))
    return w3x::RowBytes(K);
  else
    return K / Fm<FMT>::UEL * Fm<FMT>::BYTES;
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
  return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
__device__ __forceinline__ uint32_t dec4(uint32_t n) {
  uint32_t sel = n & 0x07070707u;
  uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);
  uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);
  uint32_t m = ((n >> 3) & 0x01010101u) * 255u;
  return (neg & m) | (pos & ~m);
}
__device__ __forceinline__ float ue4m3(uint32_t x) {
  uint32_t e = (x >> 3) & 15u, m = x & 7u;
  float nrm = __uint_as_float(((e + 119u) << 23) | (m << 20));
  float sub = (float)m * (1.0f / 1024.0f);
  float r = e ? nrm : sub;
  return (x == 0x7Fu) ? 0.f : r;
}
__device__ __forceinline__ uint32_t pack4(float a, float b, float c, float d) {
  return ((uint32_t)(uint8_t)(int8_t)(int)rintf(a)) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(b) << 8) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(c) << 16) |
         ((uint32_t)(uint8_t)(int8_t)(int)rintf(d) << 24);
}

// Quantize activation vectors (contiguous, K floats each) to int8 with a per-16
// f32 scale in LDS, plus a second int8 plane holding the quantisation residual
// (about 14 bit of activation precision in total). Plane 1 lives at aq +
// NV*CPU*NU and asc + NV*K/16.
template<int K, int NV, int UEL, int NPER = NV>
__device__ __forceinline__ void quant_act(const float* __restrict__ x, v4u* aq,
                                          float* asc, int res, int ldt = 0) {
  constexpr int NG = K / 16, NU = K / UEL, CPU = UEL / 16, PLQ = NV * CPU * NU,
                PLS = NV * NG;
  for (int it = threadIdx.x; it < NV * NG; it += blockDim.x) {
    int v = it / NG, g = it % NG;
    const float4* xp = (const float4*)(x + (size_t)(v / NPER) * ldt +
                                       (size_t)(v % NPER) * K + g * 16);
    float f[16];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 t = xp[i];
      f[4 * i] = t.x;
      f[4 * i + 1] = t.y;
      f[4 * i + 2] = t.z;
      f[4 * i + 3] = t.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)),
                               fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    const float sc = amax / 127.f, id = amax > 0.f ? 127.f / amax : 0.f;
    float r[16];
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float q0 = rintf(f[4 * i] * id), q1 = rintf(f[4 * i + 1] * id),
            q2 = rintf(f[4 * i + 2] * id), q3 = rintf(f[4 * i + 3] * id);
      q[i] = pack4(q0, q1, q2, q3);
      r[4 * i] = f[4 * i] - q0 * sc;
      r[4 * i + 1] = f[4 * i + 1] - q1 * sc;
      r[4 * i + 2] = f[4 * i + 2] - q2 * sc;
      r[4 * i + 3] = f[4 * i + 3] - q3 * sc;
    }
    asc[v * NG + g] = sc;
    const int idx = (v * CPU + g % CPU) * NU + g / CPU;
    aq[idx] = v4u{q[0], q[1], q[2], q[3]};
    if (res) {
      // residual: |r| <= sc/2; scale sc/254 maps it onto +-127
      const float sc2 = sc * (1.0f / 254.0f),
                  id2 = sc > 0.f ? 254.0f / sc : 0.f;
      uint32_t q2p[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        q2p[i] = pack4(r[4 * i] * id2, r[4 * i + 1] * id2, r[4 * i + 2] * id2,
                       r[4 * i + 3] * id2);
      asc[PLS + v * NG + g] = sc2;
      aq[PLQ + idx] = v4u{q2p[0], q2p[1], q2p[2], q2p[3]};
    }
  }
  __syncthreads();
}

// QuantRows stores both planes of each vector together. Reuse those bytes in
// the exact plane-major LDS layout consumed by the original GEMV row dot.
template <int K, int NB>
__device__ __forceinline__ void load_quantized_act(
    const v4u* __restrict__ planes, const float* __restrict__ scales, int stride,
    v4u* aq, float* asc) {
  constexpr int kValues = K / 16;
  constexpr int kScaleQuads = kValues / 4;
  auto* dst_scales = reinterpret_cast<float4*>(asc);
  const auto* src_scales = reinterpret_cast<const float4*>(scales);
  for (int i = threadIdx.x; i < NB * kValues; i += blockDim.x) {
    const int source = (i / kValues) * stride * 2 * kValues + i % kValues;
    aq[i] = planes[source];
    aq[NB * kValues + i] = planes[source + kValues];
  }
  for (int i = threadIdx.x; i < NB * kScaleQuads; i += blockDim.x) {
    const int source =
        (i / kScaleQuads) * stride * 2 * kScaleQuads + i % kScaleQuads;
    dst_scales[i] = src_scales[source];
    dst_scales[NB * kScaleQuads + i] = src_scales[source + kScaleQuads];
  }
  __syncthreads();
}

template<int B, int K, int VS = 1>
__device__ __forceinline__ void q8_unit_c(v4u w0, v4u w1, float d,
                                          const v4u* aq, const float* asc,
                                          int u, int vb, float (&acc)[B]) {
  constexpr int NU = K / 32;
#pragma unroll
  for (int b = 0; b < B; b++) {
    v4u a0 = aq[((vb + b * VS) * 2 + 0) * NU + u],
        a1 = aq[((vb + b * VS) * 2 + 1) * NU + u];
    int s0 = dot4(w0.x, a0.x, 0);
    s0 = dot4(w0.y, a0.y, s0);
    s0 = dot4(w0.z, a0.z, s0);
    s0 = dot4(w0.w, a0.w, s0);
    int s1 = dot4(w1.x, a1.x, 0);
    s1 = dot4(w1.y, a1.y, s1);
    s1 = dot4(w1.z, a1.z, s1);
    s1 = dot4(w1.w, a1.w, s1);
    const float* sc = asc + (vb + b * VS) * (K / 16) + 2 * u;
    acc[b] += d * (sc[0] * (float)s0 + sc[1] * (float)s1);
  }
}
template<int B, int K, int VS = 1>
__device__ __forceinline__ void q8_unit(const uint8_t* p, const v4u* aq,
                                        const float* asc, int u, int vb,
                                        float (&acc)[B]) {
  v4u w0 = *(const v4u_a2*)(p + 2);
  v4u w1 = *(const v4u_a2*)(p + 18);
  float d = __half2float(*(const __half*)p);
  q8_unit_c<B, K, VS>(w0, w1, d, aq, asc, u, vb, acc);
}

// A unit's 64 weights decoded to int8 (l0, l1, h0, h1 per 16-element block)
// and its four block scales.
struct NvDec {
  uint32_t w[16];
  float ds[4];
};

template<std::size_t Word>
__device__ __forceinline__ uint32_t W3xWord(v4u low, v4u high) {
  if constexpr (Word < 4)
    return low[Word];
  else
    return high[Word - 4];
}

template<std::size_t Four>
__device__ __forceinline__ uint32_t W3xExpandRegisters(v4u low, v4u high) {
  constexpr std::size_t kBits = 12;
  constexpr std::size_t kWordBits = 32;
  constexpr std::size_t word = Four * kBits / kWordBits;
  constexpr std::size_t shift = Four * kBits % kWordBits;
  uint32_t bits = W3xWord<word>(low, high) >> shift;
  if constexpr (shift + kBits > kWordBits)
    bits |= W3xWord<word + 1>(low, high) << (kWordBits - shift);
  return w3x::ExpandFourCodes(bits);
}

template<std::size_t... Four>
__device__ __forceinline__ void W3xDecodeRegisters(v4u low, v4u high,
                                                   NvDec& decoded,
                                                   std::index_sequence<Four...>) {
  ((decoded.w[Four] = W3xExpandRegisters<Four>(low, high)), ...);
}

template<bool RegisterOnly = false>
__device__ __forceinline__ void W3xDecode(std::uint8_t scale_byte, v4u low,
                                         v4u high, NvDec& decoded) {
  const float scale = w3x::DecodeScale(scale_byte);
  if constexpr (RegisterOnly) {
    // 固定位置のレジスタだけを参照し、アドレスを取る作業配列を省く。
    W3xDecodeRegisters(low, high, decoded, std::make_index_sequence<16>{});
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk)
      decoded.ds[chunk] = scale;
    return;
  }
  const uint32_t packed[6]{low.x, low.y, low.z, low.w, high.x, high.y};
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const uint64_t bits = w3x::ReadSixCodeBytes(packed, chunk);
#pragma unroll
    for (int four = 0; four < 4; ++four)
      decoded.w[4 * chunk + four] =
          w3x::ExpandFourCodes(static_cast<uint32_t>(bits >> (12 * four)));
    decoded.ds[chunk] = scale;
  }
}
template<bool HalfScales = false>
__device__ __forceinline__ void nv_decode(uint32_t sw, v4u q0, v4u q1,
                                          NvDec& d, uint32_t sw_hi = 0) {
  uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    uint32_t w0 = w[2 * s], w1 = w[2 * s + 1];
    d.w[4 * s] = dec4(w0 & 0x0F0F0F0Fu);
    d.w[4 * s + 1] = dec4(w1 & 0x0F0F0F0Fu);
    d.w[4 * s + 2] = dec4((w0 >> 4) & 0x0F0F0F0Fu);
    d.w[4 * s + 3] = dec4((w1 >> 4) & 0x0F0F0F0Fu);
    if constexpr (HalfScales) {
      const auto pair = s < 2 ? sw : sw_hi;
      d.ds[s] = __half2float(__ushort_as_half(
          static_cast<unsigned short>(pair >> (16 * (s % 2)))));
    } else {
      d.ds[s] = ue4m3((sw >> (8 * s)) & 0xFFu);
    }
  }
}

template<std::size_t Scale>
__device__ __forceinline__ void nv_register_fragment(uint32_t scales,
                                                       uint32_t lo, uint32_t hi,
                                                       NvDec& decoded) {
  constexpr uint32_t kNibbles = 0x0f0f0f0fu;
  decoded.w[4 * Scale] = dec4(lo & kNibbles);
  decoded.w[4 * Scale + 1] = dec4(hi & kNibbles);
  decoded.w[4 * Scale + 2] = dec4((lo >> 4) & kNibbles);
  decoded.w[4 * Scale + 3] = dec4((hi >> 4) & kNibbles);
  decoded.ds[Scale] = ue4m3((scales >> (8 * Scale)) & 0xffu);
}

__device__ __forceinline__ NvDec nv_decode_registers(const uint8_t* p) {
  const auto scales = *reinterpret_cast<const uint32_t*>(p);
  const auto low = *reinterpret_cast<const v4u_a4*>(p + 4);
  const auto high = *reinterpret_cast<const v4u_a4*>(p + 20);
  NvDec decoded;
  nv_register_fragment<0>(scales, low.x, low.y, decoded);
  nv_register_fragment<1>(scales, low.z, low.w, decoded);
  nv_register_fragment<2>(scales, high.x, high.y, decoded);
  nv_register_fragment<3>(scales, high.z, high.w, decoded);
  return decoded;
}
template<int B, int K, int VS = 1>
__device__ __forceinline__ void nv_unit_d(const NvDec& d, const v4u* aq,
                                          const float* asc, int u, int vb,
                                          float (&acc)[B]) {
  constexpr int NU = K / 64, NB16 = K / 16;
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t l0 = d.w[4 * s], l1 = d.w[4 * s + 1], h0 = d.w[4 * s + 2],
                   h1 = d.w[4 * s + 3];
    const float ds = d.ds[s];
#pragma unroll
    for (int b = 0; b < B; b++) {
      v4u a = aq[((vb + b * VS) * 4 + s) * NU + u];
      int t = dot4(l0, a.x, 0);
      t = dot4(l1, a.y, t);
      t = dot4(h0, a.z, t);
      t = dot4(h1, a.w, t);
      acc[b] += ds * asc[(vb + b * VS) * NB16 + u * 4 + s] * (float)t;
    }
  }
}
template<int B, int K, int VS = 1>
__device__ __forceinline__ void nv_unit_c(uint32_t sw, v4u q0, v4u q1,
                                          const v4u* aq, const float* asc,
                                          int u, int vb, float (&acc)[B]) {
  NvDec d;
  nv_decode(sw, q0, q1, d);
  nv_unit_d<B, K, VS>(d, aq, asc, u, vb, acc);
}
template<int B, int K, int VS = 1>
__device__ __forceinline__ void nv_unit(const uint8_t* p, const v4u* aq,
                                        const float* asc, int u, int vb,
                                        float (&acc)[B]) {
  uint32_t sw = *(const uint32_t*)p;
  v4u q0 = *(const v4u_a4*)(p + 4);
  v4u q1 = *(const v4u_a4*)(p + 20);
  nv_unit_c<B, K, VS>(sw, q0, q1, aq, asc, u, vb, acc);
}

// A lane's units of one weight row, loaded ahead of the products (the same
// units, products and order as row_dot).
template<int FMT, int K, int LPR>
struct RowRegs {
  static constexpr int NU = K / Fm<FMT>::UEL, NI = (NU + LPR - 1) / LPR;
  uint32_t h[NI];  // NVFP4: scale word; Q8: the f16 scale's bits
  v4u q0[NI], q1[NI];
};
// TS (tail split, row_dot_g): every lane loads a last unit, lane lir the
// unit NFULL * LPR + lir % T of the T left over.
template<int FMT, int K, int LPR, bool TS = false>
__device__ __forceinline__ void row_load(const uint8_t* row, int lir,
                                         RowRegs<FMT, K, LPR>& r) {
  using R = RowRegs<FMT, K, LPR>;
  constexpr int BY = Fm<FMT>::BYTES, T = R::NU % LPR;
#pragma unroll
  for (int i = 0; i < R::NI; ++i) {
    const int u = (TS && T > 0 && i == R::NI - 1)
                      ? (R::NU / LPR) * LPR + lir % (T > 0 ? T : 1)
                      : i * LPR + lir;
    if (TS || (R::NU % LPR == 0) || u < R::NU) {
      const uint8_t* p = row + (size_t)u * BY;
      if constexpr (FMT == FMT_Q8) {
        r.h[i] = *(const uint16_t*)p;
        r.q0[i] = *(const v4u_a2*)(p + 2);
        r.q1[i] = *(const v4u_a2*)(p + 18);
      } else if constexpr (IsW3xPackedFormat(FMT)) {
        r.h[i] = row[w3x::CodeBytes(K) + u];
        r.q0[i] = *reinterpret_cast<const v4u_a4*>(p);
        const auto* tail = reinterpret_cast<const uint32_t*>(p + 16);
        r.q1[i] = v4u{tail[0], tail[1], 0u, 0u};
      } else {
        r.h[i] = *(const uint32_t*)p;
        r.q0[i] = *(const v4u_a4*)(p + 4);
        r.q1[i] = *(const v4u_a4*)(p + 20);
      }
    }
  }
}
// NVFP4 rows decoded once, for all the pairs that read them.
template<int K, int LPR>
struct RowDec {
  static constexpr int NU = K / 64, NI = (NU + LPR - 1) / LPR;
  NvDec d[NI];
};
template<int K, int LPR, bool TS = false, int FMT>
__device__ __forceinline__ void row_decode(const RowRegs<FMT, K, LPR>& r,
                                           int lir, RowDec<K, LPR>& d) {
  using R = RowDec<K, LPR>;
  static_assert(FMT == FMT_NVFP4 || IsW3xPackedFormat(FMT));
#pragma unroll
  for (int i = 0; i < R::NI; ++i) {
    if (!(TS || (R::NU % LPR == 0) || i * LPR + lir < R::NU))
      continue;
    if constexpr (IsW3xPackedFormat(FMT))
      W3xDecode<FMT == FMT_W3X_REGISTER>(static_cast<std::uint8_t>(r.h[i]),
                                        r.q0[i], r.q1[i], d.d[i]);
    else
      nv_decode(r.h[i], r.q0[i], r.q1[i], d.d[i]);
  }
}

template<int FMT, int K, int LPR, int B, int VS = 1>
__device__ __forceinline__ void row_dot(const uint8_t* row, const v4u* aq,
                                        const float* asc, int plq, int pls,
                                        int res, int vb, int lir,
                                        float (&acc)[B]) {
  constexpr int NU = K / Fm<FMT>::UEL, BY = Fm<FMT>::BYTES;
#pragma unroll
  for (int b = 0; b < B; b++)
    acc[b] = 0.f;
#pragma unroll
  for (int u0 = 0; u0 < NU; u0 += LPR) {
    int u = u0 + lir;
    if ((NU % LPR == 0) || u < NU) {
      if constexpr (FMT == FMT_Q8) {
        q8_unit<B, K, VS>(row + (size_t)u * BY, aq, asc, u, vb, acc);
        if (res)
          q8_unit<B, K, VS>(row + (size_t)u * BY, aq + plq, asc + pls, u, vb,
                            acc);
      } else if constexpr (IsW3xPackedFormat(FMT)) {
        const auto* packed = row + u * BY;
        const auto* tail = reinterpret_cast<const uint32_t*>(packed + 16);
        NvDec decoded;
        W3xDecode<FMT == FMT_W3X_REGISTER>(row[w3x::CodeBytes(K) + u],
                                          *reinterpret_cast<const v4u_a4*>(packed),
                                          v4u{tail[0], tail[1], 0u, 0u}, decoded);
        nv_unit_d<B, K, VS>(decoded, aq, asc, u, vb, acc);
        if (res)
          nv_unit_d<B, K, VS>(decoded, aq + plq, asc + pls, u, vb, acc);
      } else if constexpr (FMT == FMT_NVFP4_REGISTER) {
        const auto decoded = nv_decode_registers(row + u * BY);
        nv_unit_d<B, K, VS>(decoded, aq, asc, u, vb, acc);
        if (res)
          nv_unit_d<B, K, VS>(decoded, aq + plq, asc + pls, u, vb, acc);
      } else {
        nv_unit<B, K, VS>(row + (size_t)u * BY, aq, asc, u, vb, acc);
        if (res)
          nv_unit<B, K, VS>(row + (size_t)u * BY, aq + plq, asc + pls, u, vb,
                            acc);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; b++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1)
      acc[b] += __shfl_xor(acc[b], off, WS);
}

// ---------------- dense GEMV (B = 1) with optional softcap ----------------
template<int FMT, int K, int LPR, int NIT, int BW, int NB = 1,
         bool Conditional = false, bool Prequantized = false>
__global__ void __launch_bounds__(BW* WS)
    k_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x,
           float* __restrict__ y, int M, float softcap, int res,
           const int* fallback = nullptr, const v4u* quantized = nullptr,
           const float* scales = nullptr) {
  if constexpr (Conditional) {
    if (!*fallback)
      return;
  }
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  __shared__ v4u aq[2 * NB * CPU * NU];
  alignas(16) __shared__ float asc[2 * NB * (K / 16)];
  if constexpr (Prequantized) {
    static_assert(FMT == FMT_Q8);
    load_quantized_act<K, NB>(quantized, scales, 1, aq, asc);
  } else {
    quant_act<K, NB, Fm<FMT>::UEL>(x, aq, asc, res);
  }
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
      lir = lane % LPR;
  size_t rb = (size_t)NU * Fm<FMT>::BYTES;
  int base = (blockIdx.x * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < M ? row : M - 1;
    float acc[NB];
    row_dot<FMT, K, LPR, NB>(W + rb * rr, aq, asc, NB * CPU * NU, NB * (K / 16),
                             res, 0, lir, acc);
    if (row < M && lir == 0)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        y[(size_t)b * M + row] =
            softcap > 0.f ? softcap * tanhf(acc[b] / softcap) : acc[b];
  }
}

// ---------------- fused multi-matrix Q8_0 GEMV (K = 2304) ----------------
struct MultiP {
  const uint8_t* W[5];
  int M[5];
  int in[5];
  int yoff[5];
  int cum[6];
  int n;
  int res;
  int ldx;  // token stride of x (floats)
  int ldy;  // token stride of y
  // tiny F32 / F16 / BF16 matrices handled by the first `ntb` blocks
  int tn, ntb;
  const void* tw[3];
  int ttype[3], trows[3], tin[3], tys[3];
  float* ty[3];
};

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
// One wave = one row of a tiny matrix (K = 2304, F32 / F16 / BF16) against NB
// un-quantised input vectors.
template<int NB>
__device__ __forceinline__ void tiny_row(const MultiP& P,
                                         const float* __restrict__ x, int row,
                                         int lane, int b0 = 0,
                                         int nvalid = NB) {
  int m = 0;
  while (m < P.tn - 1 && row >= P.trows[m]) {
    row -= P.trows[m];
    ++m;
  }
  if (row >= P.trows[m])
    return;
  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b)
    acc[b] = 0.f;
  const int ty = P.ttype[m];
  const float* xv = x + (size_t)P.tin[m] * 2304;
  if (ty == 0) {
    const float4* wp =
        (const float4*)((const float*)P.tw[m] + (size_t)row * 2304);
    float4 wv[18];
#pragma unroll
    for (int i = 0; i < 18; ++i)
      wv[i] = wp[lane + 32 * i];
    // the token loop stays rolled (unrolled, all tokens' input loads are
    // hoisted and the kernel spills); each token's sum is the same
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      const float4* xp = (const float4*)(xv + (size_t)b * P.ldx);
#pragma unroll
      for (int i = 0; i < 18; ++i) {
        const float4 a = xp[lane + 32 * i];
        acc[b] += wv[i].x * a.x + wv[i].y * a.y + wv[i].z * a.z + wv[i].w * a.w;
      }
    }
  } else {
    // F16 / BF16: 2304 halves = 288 x 16 B; 9 chunks of 8 per lane
    const uint4* wp =
        (const uint4*)((const uint16_t*)P.tw[m] + (size_t)row * 2304);
    uint4 wv[9];
#pragma unroll
    for (int i = 0; i < 9; ++i)
      wv[i] = wp[lane + 32 * i];
#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
      const float4* xp = (const float4*)(xv + (size_t)b * P.ldx);
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const uint32_t u[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
        const float4 a0 = xp[2 * (lane + 32 * i)],
                     a1 = xp[2 * (lane + 32 * i) + 1];
        const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float lo, hi;
          if (ty == 1) {
            lo = __half2float(
                __ushort_as_half((unsigned short)(u[h] & 0xFFFFu)));
            hi = __half2float(__ushort_as_half((unsigned short)(u[h] >> 16)));
          } else {
            lo = __uint_as_float(u[h] << 16);
            hi = __uint_as_float(u[h] & 0xFFFF0000u);
          }
          acc[b] += lo * a[2 * h] + hi * a[2 * h + 1];
        }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float v = wsum(acc[b]);
    if (lane == 0 && b < nvalid)
      P.ty[m][(size_t)(b0 + b) * P.tys[m] + row] = v;
  }
}

template<int K, int LPR, int NIT, int BW, int NI, int NB = 1>
__global__ void __launch_bounds__(BW* WS)
    k_gemv_multi(MultiP P, const float* __restrict__ x, float* __restrict__ y,
                 int Mtot) {
  if (blockIdx.x < P.ntb) {  // the tiny matrices first, so they never queue
                             // behind the long GEMV
    tiny_row<NB>(P, x, blockIdx.x * BW + threadIdx.x / WS, threadIdx.x % WS);
    return;
  }
  const int bx = blockIdx.x - P.ntb;
  constexpr int NU = K / 32, RPW = WS / LPR;
  __shared__ v4u aq[2 * NB * NI * 2 * NU];
  __shared__ float asc[2 * NB * NI * (K / 16)];
  quant_act<K, NB * NI, 32, NI>(x, aq, asc, P.res, P.ldx);
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
      lir = lane % LPR;
  size_t rb = (size_t)NU * 34;
  int base = (bx * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < Mtot ? row : Mtot - 1;
    int m = 0;
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i < P.n && rr >= P.cum[i])
        m = i;
    const uint8_t* Wm = P.W[0];
    int inm = P.in[0], yo = P.yoff[0], c0 = P.cum[0];
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i == m) {
        Wm = P.W[i];
        inm = P.in[i];
        yo = P.yoff[i];
        c0 = P.cum[i];
      }
    int lr = rr - c0;
    float acc[NB];
    row_dot<FMT_Q8, K, LPR, NB, NI>(Wm + rb * lr, aq, asc, NB * NI * 2 * NU,
                                    NB * NI * (K / 16), P.res, inm, lir, acc);
    if (row < Mtot && lir == 0)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        y[(size_t)b * P.ldy + yo + lr] = acc[b];
  }
}

// k_gemv_multi for several inputs per token where every block's rows belong
// to matrices of one input (the matrix boundaries are multiples of a block's
// rows): a block quantizes only that input of its NB tokens, so up to 8 tokens
// fit in LDS and one launch reads the weights once. Each row's quantized input
// and dot product are k_gemv_multi's.
template<int K, int LPR, int NIT, int BW, int NB,
         bool BoundRegisterLifetime = false, bool Prequantized = false>
__global__ void __launch_bounds__(BW* WS)
    k_gemv_multi1(MultiP P, const float* __restrict__ x, float* __restrict__ y,
                  int Mtot, const v4u* quantized = nullptr,
                  const float* scales = nullptr, int ni = 0) {
  if (blockIdx.x < P.ntb) {
    tiny_row<NB>(P, x, blockIdx.x * BW + threadIdx.x / WS, threadIdx.x % WS);
    return;
  }
  const int bx = blockIdx.x - P.ntb;
  constexpr int NU = K / 32, RPW = WS / LPR;
  __shared__ v4u aq[2 * NB * 2 * NU];
  alignas(16) __shared__ float asc[2 * NB * (K / 16)];
  const int brow = min(bx * BW * RPW * NIT, Mtot - 1);
  int bin = P.in[0];
#pragma unroll
  for (int i = 1; i < 5; i++)
    if (i < P.n && brow >= P.cum[i])
      bin = P.in[i];
  if constexpr (Prequantized) {
    const int offset = bin * 2 * (K / 16);
    load_quantized_act<K, NB>(quantized + offset, scales + offset, ni, aq, asc);
  } else {
    quant_act<K, NB, 32, 1>(x + (size_t)bin * K, aq, asc, P.res, P.ldx);
  }
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
      lir = lane % LPR;
  size_t rb = (size_t)NU * 34;
  int base = (bx * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < Mtot ? row : Mtot - 1;
    int m = 0;
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i < P.n && rr >= P.cum[i])
        m = i;
    const uint8_t* Wm = P.W[0];
    int yo = P.yoff[0], c0 = P.cum[0];
#pragma unroll
    for (int i = 1; i < 5; i++)
      if (i == m) {
        Wm = P.W[i];
        yo = P.yoff[i];
        c0 = P.cum[i];
      }
    int lr = rr - c0;
    float acc[NB];
    row_dot<FMT_Q8, K, LPR, NB>(Wm + rb * lr, aq, asc, NB * 2 * NU,
                                NB * (K / 16), P.res, 0, lir, acc);
    if (row < Mtot && lir == 0)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        y[(size_t)b * P.ldy + yo + lr] = acc[b];
    // 次の出力行のロードを先行させず、5トークン分の一時値の重複を抑える。
    if constexpr (BoundRegisterLifetime)
      asm volatile("" ::: "memory");
  }
}

// The tiny matrices of a wide step (k_gemv_multi's first blocks), CB tokens
// at a time: their own launch, so they do not raise k_gemv_wide's registers.
template<int BW, int CB>
__global__ void __launch_bounds__(BW* WS)
    k_tiny_wide(MultiP P, const float* __restrict__ x, int nb) {
  for (int c0 = 0; c0 < nb; c0 += CB)
    tiny_row<CB>(P, x + (size_t)c0 * P.ldx, blockIdx.x * BW + threadIdx.x / WS,
                 threadIdx.x % WS, c0, min(CB, nb - c0));
}
// ---------------- exact int8 WMMA GEMV (wide steps) ----------------
// Each 16-element integer dot product of q8_unit / nv_unit is one entry of a
// 16 x 16 x 16 int8 WMMA (integer sums are exact in any order). The float
// work around them is replayed per output in the GEMV's own order: lane
// `lir` of a row group accumulates units lir, lir + LPR, ... (plane 0, then
// plane 1, per unit) and the lanes are combined by the xor butterfly whose
// lane-0 value the GEMV writes. So every output is bit for bit the GEMV's.
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
struct F8 {
  float v[8];
};
// Quantized activations in global memory for the WMMA kernels: vector v
// (input v % per of token v / per, at x + (v / per) * ldt + (v % per) * K) as
// quant_act writes it for one vector: qa[v][2 planes][CPU * NU], qs[v][2][K /
// 16].
template<int K, int UEL>
__global__ void __launch_bounds__(256)
    k_quant_rows(const float* __restrict__ x, int per, int ldt, v4u* qa,
                 float* qs, int res) {
  constexpr int NG = K / 16, NU = K / UEL, CPU = UEL / 16;
  const int v = blockIdx.x;
  quant_act<K, 1, UEL>(x + (size_t)(v / per) * ldt + (size_t)(v % per) * K,
                       qa + (size_t)v * 2 * CPU * NU, qs + (size_t)v * 2 * NG,
                       res);
}

// The leaf of one output tile: Q8_0 units l, l + lpr, ... of the lane's
// weight row `wrow` against the A rows `av` (quantized vectors), scales in
// `ssc` ([2][16][K / 16]); q8_unit's arithmetic per entry.
template<int K, int LPR>
__device__ __forceinline__ F8 mma_leaf(int l, const uint8_t* wrow,
                                       const v4u* av, const float* ssc,
                                       int half, int res) {
  constexpr int NU = K / 32, NG = K / 16, NI = (NU + LPR - 1) / LPR;
  F8 acc;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc.v[i] = 0.f;
  // every unit's weights and inputs are loaded before the first product
  v4u w0[NI], w1[NI], a[NI][2][2];
  float d[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int u = l + k * LPR;
    if (NU % LPR == 0 || u < NU) {
      const uint8_t* pu = wrow + (size_t)u * 34;
      w0[k] = *(const v4u_a2*)(pu + 2);
      w1[k] = *(const v4u_a2*)(pu + 18);
      d[k] = __half2float(*(const __half*)pu);
#pragma unroll
      for (int pl = 0; pl < 2; ++pl)
        if (pl <= res) {
          a[k][pl][0] = av[pl * 2 * NU + u];
          a[k][pl][1] = av[pl * 2 * NU + NU + u];
        }
    }
  }
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int u = l + k * LPR;
    if (NU % LPR == 0 || u < NU) {
      const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int pl = 0; pl < 2; ++pl) {
        if (pl > res)
          break;
        const v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[k][pl][0], true, (v4i)w0[k], z, false);
        const v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[k][pl][1], true, (v4i)w1[k], z, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float* sc = ssc + (pl * 16 + 2 * i + half) * NG + 2 * u;
          acc.v[i] += d[k] * (sc[0] * (float)c0[i] + sc[1] * (float)c1[i]);
        }
      }
    }
  }
  return acc;
}

// Each lane retains its two Q8 units across both token tiles.
template<int K, int LPR>
struct MmaLeafWeights {
  static constexpr int kUnits = (K / 32 + LPR - 1) / LPR;
  v4u lo[kUnits], hi[kUnits];
  float scale[kUnits];
};

template<int K, int LPR, bool Shared = false>
__device__ __forceinline__ MmaLeafWeights<K, LPR> load_mma_weights(
    int leaf, const uint8_t* row) {
  MmaLeafWeights<K, LPR> weights;
#pragma unroll
  for (int k = 0; k < weights.kUnits; ++k) {
    const int unit = leaf + k * LPR;
    if (unit < K / 32) {
      const uint8_t* p = row + (size_t)unit * 34;
      if constexpr (Shared) {
        const auto* const aligned =
            static_cast<const uint8_t*>(__builtin_assume_aligned(p, 2));
        __half scale;
        __builtin_memcpy(&scale, aligned, sizeof(scale));
        __builtin_memcpy(&weights.lo[k], aligned + 2, sizeof(weights.lo[k]));
        __builtin_memcpy(&weights.hi[k], aligned + 18, sizeof(weights.hi[k]));
        weights.scale[k] = __half2float(scale);
      } else {
        weights.lo[k] = *(const v4u_a2*)(p + 2);
        weights.hi[k] = *(const v4u_a2*)(p + 18);
        weights.scale[k] = __half2float(*(const __half*)p);
      }
    }
  }
  return weights;
}

template<int K, int LPR, bool GlobalScales = false>
__device__ __forceinline__ F8 mma_leaf_cached(
    int leaf, const MmaLeafWeights<K, LPR>& weights, const v4u* av,
    const float* scales, int half, int res, int stride) {
  constexpr int NU = K / 32, NG = K / 16;
  F8 acc{};
#pragma unroll
  for (int k = 0; k < weights.kUnits; ++k) {
    const int unit = leaf + k * LPR;
    if (unit < NU) {
      const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int pl = 0; pl < 2; ++pl) {
        if (pl > res)
          break;
        const v4u* a = av + pl * 2 * NU + unit;
        const v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[0], true, (v4i)weights.lo[k], z, false);
        const v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, (v4i)a[NU], true, (v4i)weights.hi[k], z, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int token = 2 * i + half;
          const float* sc = scales + (GlobalScales
              ? token * stride + pl * NG
              : (pl * 16 + token) * NG) + 2 * unit;
          acc.v[i] += weights.scale[k] *
                      (sc[0] * (float)c0[i] + sc[1] * (float)c1[i]);
        }
      }
    }
  }
  return acc;
}

// Q8_0 rows (P's matrices, one input per block) x 16-token tiles. Block
// (tile, rbk) takes weight rows rbk * 16 + 0..15 (lane c16's B column) for the
// tile's tokens (A rows; C entry i of a lane is token 2 i + half). Its NW
// waves compute the LPR leaves (wave w: leaves w, w + NW, ...) into LDS, and
// the block combines them in the butterfly's order.
template<int K, int LPR, int NW, bool Pair = false, bool Parallel = false,
         bool RegisterReduce = false, bool TileMax = false>
__global__ void __launch_bounds__((Parallel ? 2 : 1) * NW * 32)
    k_gemv_mma(MultiP P, const v4u* __restrict__ qa,
               const float* __restrict__ qs, int per, float* __restrict__ y,
               int Mtot, int nb, float softcap, float* tile_max) {
  constexpr int NU = K / 32, NG = K / 16, QV = 2 * 2 * NU;
  static_assert(!Parallel || Pair);
  constexpr int kRowWords = NU * 17;
  constexpr int kGroupThreads = NW * 32;
  static_assert(!RegisterReduce || NW == 8);
  __shared__ float ssc[Parallel ? 1 : 2 * 16 * NG];
  __shared__ uint16_t shared_weights[Parallel ? 16 * kRowWords : 1];
  static_assert(LPR % NW == 0, "leaves per wave");
  constexpr int NLW = LPR / NW;  // leaves of a wave: w, w + NW, ...
  __shared__ float block_leaves[Parallel ? 2 : 1][NW][8][32];
  const int group = Parallel ? threadIdx.x / kGroupThreads : 0;
  const int in_group = threadIdx.x % kGroupThreads;
  auto& lv = block_leaves[group];
  const int first_token = blockIdx.x * (Pair ? 32 : 16);
  const int brow = blockIdx.y * 16;
  int bin = P.in[0];
#pragma unroll
  for (int i = 1; i < 5; i++)
    if (i < P.n && brow >= P.cum[i])
      bin = P.in[i];
  const int w = in_group / 32, lane = in_group % 32, c16 = lane & 15,
            half = lane >> 4;
  const int row = brow + c16;
  const int rr = row < Mtot ? row : Mtot - 1;
  int m = 0;
#pragma unroll
  for (int i = 1; i < 5; i++)
    if (i < P.n && rr >= P.cum[i])
      m = i;
  const uint8_t* Wm = P.W[0];
  int yo = P.yoff[0], cm = P.cum[0];
#pragma unroll
  for (int i = 1; i < 5; i++)
    if (i == m) {
      Wm = P.W[i];
      yo = P.yoff[i];
      cm = P.cum[i];
    }
  const int lr = rr - cm;
  const uint8_t* wrow = Wm + (size_t)lr * NU * 34;
  if constexpr (Parallel) {
    // A workgroup reads the weights once. The two wave groups use separate
    // reduction scratch. Read scales directly to keep LDS below 64 KiB.
    for (int i = threadIdx.x; i < 16 * kRowWords; i += 2 * kGroupThreads) {
      const int src_lane = i / kRowWords;
      const int src_row = min(brow + src_lane, Mtot - 1);
      const uint8_t* src_weights = P.W[0];
      int src_first_row = P.cum[0];
#pragma unroll
      for (int j = 1; j < 5; ++j) {
        if (j < P.n && src_row >= P.cum[j]) {
          src_weights = P.W[j];
          src_first_row = P.cum[j];
        }
      }
      const auto* src = reinterpret_cast<const uint16_t*>(src_weights);
      shared_weights[i] = src[(src_row - src_first_row) * kRowWords +
                              i % kRowWords];
    }
    __syncthreads();
  }
  MmaLeafWeights<K, LPR> weights[Pair && !Parallel ? NLW : 1];
  if constexpr (Pair && !Parallel) {
#pragma unroll
    for (int j = 0; j < NLW; ++j)
      weights[j] = load_mma_weights<K, LPR>(w + j * NW, wrow);
  }
#pragma unroll 1
  for (int tile = 0; tile < (Pair && !Parallel ? 2 : 1); ++tile) {
    const int t0 = first_token + (tile + group) * 16;
    if constexpr (Pair && !Parallel) {
      if (t0 >= nb)
        break;
    }
    if constexpr (!Parallel) {
      for (int i = in_group; i < 2 * 16 * NG; i += kGroupThreads) {
        const int pl = i / (16 * NG), r = (i / NG) % 16, g = i % NG;
        const int tok = min(t0 + r, nb - 1);
        ssc[i] = qs[(size_t)(tok * per + bin) * 2 * NG + pl * NG + g];
      }
      __syncthreads();
    }
    const int tokA = min(t0 + c16, nb - 1);
    const v4u* av = qa + (size_t)(tokA * per + bin) * QV;
    F8 lf[NLW];
#pragma unroll
    for (int j = 0; j < NLW; ++j) {
      const int leaf = w + j * NW;
      if constexpr (Parallel) {
        const auto* row_weights = reinterpret_cast<const uint8_t*>(
            shared_weights + c16 * kRowWords);
        const auto cached = load_mma_weights<K, LPR, true>(leaf, row_weights);
        const int scale_stride = per * 2 * NG;
        const float* scales = qs + (size_t)t0 * scale_stride + bin * 2 * NG;
        lf[j] = mma_leaf_cached<K, LPR, true>(leaf, cached, av, scales,
                                            half, P.res, scale_stride);
      } else if constexpr (Pair) {
        lf[j] = mma_leaf_cached<K, LPR>(leaf, weights[j], av, ssc,
                                       half, P.res, 0);
      } else {
        lf[j] = mma_leaf<K, LPR>(leaf, wrow, av, ssc, half, P.res);
      }
    }
    // the butterfly's steps for lane 0 (offsets LPR / 2 .. 1): leaf l += leaf
    // l + off for l < off. Offsets of NW and more pair leaves of one wave (in
    // registers), the others go through LDS, every entry by the block's
    // threads in turn.
#pragma unroll
    for (int off = LPR / 2; off >= NW; off >>= 1)
#pragma unroll
      for (int j = 0; j * NW < off; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          lf[j].v[i] += lf[j + off / NW].v[i];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      lv[w][i][lane] = lf[0].v[i];
    __syncthreads();
    const auto store = [&](int tok, float sum) __attribute__((always_inline)) {
      const bool valid = tok < nb && row < Mtot;
      float score = -INFINITY;
      if (valid) {
        score = softcap > 0.f ? softcap * tanhf(sum / softcap) : sum;
        y[(size_t)tok * P.ldy + yo + lr] = score;
      }
      if constexpr (TileMax) {
        // 半waveの16レーンが同じトークンの異なる語彙位置を担当する。
        constexpr int kNoId = 0x7fffffff;
        int index = score > -INFINITY ? row : kNoId;
        if (index == kNoId)
          score = -INFINITY;
#pragma unroll
        for (int delta = 8; delta > 0; delta >>= 1) {
          const float other = __shfl_xor(score, delta, 16);
          const int other_index = __shfl_xor(index, delta, 16);
          if (other > score || (other == score && other_index < index)) {
            score = other;
            index = other_index;
          }
        }
        if (c16 == 0 && tok < nb) {
          float* result = tile_max + ((size_t)tok * gridDim.y + blockIdx.y) * 2;
          result[0] = score;
          result[1] = __int_as_float(index);
        }
      }
    };
    if constexpr (RegisterReduce) {
      // 8 waveの部分和を各スレッドの1出力に集め、同じ加算木を使う。
      const float a = lv[0][w][lane] + lv[4][w][lane];
      const float b = lv[1][w][lane] + lv[5][w][lane];
      const float c = lv[2][w][lane] + lv[6][w][lane];
      const float d = lv[3][w][lane] + lv[7][w][lane];
      const float sum = (a + c) + (b + d);
      store(t0 + 2 * w + half, sum);
    } else {
      for (int off = NW / 2; off >= 1; off >>= 1) {
        for (int idx = in_group; idx < off * 8 * 32; idx += kGroupThreads) {
          const int l = idx / 256, i = (idx / 32) % 8, ln = idx % 32;
          lv[l][i][ln] += lv[l + off][i][ln];
        }
        __syncthreads();
      }
      if (w == 0) {
        F8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          r.v[i] = lv[0][i][lane];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          store(t0 + 2 * i + half, r.v[i]);
      }
    }
    // 次タイルがLDSの部分和を書き始める前にスケール読込後の同期を通る。
  }
}

// ---------------- router: F32 [128][2304] GEMV + sigmoid + biased top-8
// ----------------
constexpr unsigned kRouterThreads = 256;
constexpr unsigned kRouterCtas = 128 / (kRouterThreads / WS);
template<int K, int UEL, int Stride = 1>
__device__ __forceinline__ void quant_group16(const float4* xp, uint8_t* o, int g);

template<int K, bool H, bool QuantizeGate>
__global__ void __launch_bounds__(kRouterThreads)
    k_router(const void* __restrict__ Wv, const float* __restrict__ bias,
             const float* __restrict__ x0, float* __restrict__ logit0,
             unsigned* __restrict__ counter0, int* __restrict__ ids0,
             float* __restrict__ wts0, float rscale,
             uint8_t* __restrict__ quantized_gate) {
  if constexpr (QuantizeGate) {
    if (blockIdx.x == kRouterCtas) {
      // このCTAはexpert選択と独立。ルーターの完了カウンターに触れない。
      constexpr int kQuantGroups = K / 16;
      const int group = threadIdx.x;
      if (group < kQuantGroups)
        quant_group16<K, 64>(reinterpret_cast<const float4*>(x0 + group * 16),
                            quantized_gate, group);
      return;
    }
  }
  const int tk = blockIdx.y;  // token of the batch
  const float* x = x0 + (size_t)tk * K;
  float* logit = logit0 + tk * 128;
  unsigned* counter = counter0 + tk;
  int* ids = ids0 + tk * 8;
  float* wts = wts0 + tk * 8;
  int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = blockIdx.x * 8 + wave;
  const float4* xp = (const float4*)x;
  float s = 0.f;
  if (H) {
    const uint2* wp = (const uint2*)((const uint16_t*)Wv + (size_t)row * K);
    uint2 wv[K / 128];
#pragma unroll
    for (int i = 0; i < K / 128; i++)
      wv[i] = wp[lane + 32 * i];
#pragma unroll
    for (int i = 0; i < K / 128; i++) {
      const float4 b = xp[lane + 32 * i];
      s += __uint_as_float(wv[i].x << 16) * b.x +
           __uint_as_float(wv[i].x & 0xFFFF0000u) * b.y +
           __uint_as_float(wv[i].y << 16) * b.z +
           __uint_as_float(wv[i].y & 0xFFFF0000u) * b.w;
    }
  } else {
    const float4* wp = (const float4*)((const float*)Wv + (size_t)row * K);
#pragma unroll
    for (int i = 0; i < K / 128; i++) {
      float4 a = wp[lane + 32 * i], b = xp[lane + 32 * i];
      s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    s += __shfl_xor(s, o, 32);
  if (lane == 0)
    logit[row] = s;
  __threadfence();
  __syncthreads();
  __shared__ unsigned last;
  if (threadIdx.x == 0) {
    unsigned t = atomicAdd(&counter[0], 1u);
    last = (t == kRouterCtas - 1);
  }
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  if (wave != 0)
    return;
  float sc[4], sel[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int i = lane + 32 * k;
    float l = __builtin_nontemporal_load(&logit[i]);
    sc[k] = 1.f / (1.f + expf(-l));
    sel[k] = sc[k] + bias[i];
  }
  float ssum = 0.f;
  float myw[8];
  int myi[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    float bv = -1e30f;
    int bi = 0;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (sel[k] > bv) {
        bv = sel[k];
        bi = lane + 32 * k;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(bv, o, 32);
      int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    float scv = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (lane + 32 * k == bi) {
        scv = sc[k];
        sel[k] = -1e30f;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      scv += __shfl_xor(scv, o, 32);
    myw[r] = scv;
    myi[r] = bi;
    ssum += scv;
  }
  if (lane < 8) {
    float w = 0.f;
    int id = 0;
#pragma unroll
    for (int r = 0; r < 8; r++)
      if (r == lane) {
        w = myw[r];
        id = myi[r];
      }
    ids[lane] = id;
    wts[lane] = w / (ssum + 1e-20f) * rscale;
  }
  if (lane == 0)
    counter[0] = 0;
}

// 選択順にはバイアスが加わるため、枝刈りは実際の合成重みで決める。
__global__ void __launch_bounds__(128) k_prune_moe_experts(MoePruneArgs args) {
  constexpr int kSlots = 8, kChannels = 2304;
  constexpr float kMaxDroppedMass = 0.05f;
  const int row = blockIdx.x;
  int* ids = args.ids + row * kSlots;
  float* weights = args.weights + row * kSlots;
  __shared__ int dropped[2];
  if (threadIdx.x == 0) {
    int first = 0, second = 1;
    if (weights[second] < weights[first]) {
      first = 1;
      second = 0;
    }
    float total = weights[0] + weights[1];
    for (int slot = 2; slot < kSlots; ++slot) {
      const float weight = weights[slot];
      total += weight;
      if (weight < weights[first]) {
        second = first;
        first = slot;
      } else if (weight < weights[second]) {
        second = slot;
      }
    }
    const float mass = weights[first] + weights[second];
    const float retained = total - mass;
    const bool prune = isfinite(total) && retained > 0.f && mass >= 0.f &&
                       mass <= total * kMaxDroppedMass;
    dropped[0] = prune ? first : -1;
    dropped[1] = prune ? second : -1;
    if (prune) {
      const float scale = total / retained;
      for (int slot = 0; slot < kSlots; ++slot)
        weights[slot] = slot == first || slot == second ? 0.f
                                                       : weights[slot] * scale;
      ids[first] = ids[second] = -1;
    }
  }
  __syncthreads();
  if (dropped[0] >= 0) {
    // 残差合成は8枠の順序を変えず、除いた枠の古い内容を読まない。
    float* output = args.partial + static_cast<size_t>(row) * kSlots * kChannels;
    for (int c = threadIdx.x; c < kChannels; c += blockDim.x) {
      output[dropped[0] * kChannels + c] = 0.f;
      output[dropped[1] * kChannels + c] = 0.f;
    }
  }
}

// ---------------- MoE gate/up + SITU ----------------
// The SITU constants of Inkling 2 Mini (ParseConfig refuses other values; the
// host launchers check them). As constants, g / 4 compiles to the multiply by
// 0.25 that equals it, which makes the MoE gate/up epilogues cheaper.
constexpr float kSituBeta = 4.f, kSituLinearBeta = 25.f;
__device__ __forceinline__ float situ(float g, float u) {
  constexpr float beta = kSituBeta, lb = kSituLinearBeta;
  return beta * tanhf(g / beta) * (1.f / (1.f + expf(-g))) *
         (lb * tanhf(u / lb));
}

// 各入力のint8の2面とスケールの2面を、quant_actと同じ順番で保持する。
template<int K>
constexpr int kQB = 2 * K + 2 * (K / 16) * 4;

struct MoeActivation {
  const v4u* values;
  const float* scales;
};

template<int K>
__device__ __forceinline__ MoeActivation moe_quantized_activation(
    const uint8_t* qx, int row) {
  const auto* packed = qx + static_cast<size_t>(row) * kQB<K>;
  return {reinterpret_cast<const v4u*>(packed),
          reinterpret_cast<const float*>(packed + 2 * K)};
}

template<int FMT, int K, int LPR, int NIT, int BW, bool Pruned, bool Prequantized>
__global__ void __launch_bounds__(BW* WS)
    k_moe_gu(const uint8_t* __restrict__ W, const float* __restrict__ escale,
             const float* __restrict__ x, const int* __restrict__ ids,
             float* __restrict__ a, int FF, int res,
             const uint8_t* __restrict__ qx) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16,
                RPP = WS / LPR / 2;
  // Grid x is the (token, expert) assignment and y the row block, so the blocks
  // of different tokens that chose the same expert read its rows at about the
  // same time (cache hits instead of a second DRAM read).
  // One session: row blocks of one expert run next to each other (grid x is the
  // row block).
  const bool rows_first = gridDim.y == 8;
  const int p = rows_first ? blockIdx.y : blockIdx.x,
            rbk = rows_first ? blockIdx.x : blockIdx.y;
  if constexpr (Pruned)
    if (ids[p] < 0)
      return;
  MoeActivation activation;
  const int token = p >> 3;
  if constexpr (Prequantized) {
    activation = moe_quantized_activation<K>(qx, token);
  } else {
    __shared__ v4u local_values[2 * CPU * NU];
    __shared__ float local_scales[2 * (K / 16)];
    quant_act<K, 1, Fm<FMT>::UEL>(x + static_cast<size_t>(token) * K,
                                 local_values, local_scales, res);
    activation = {local_values, local_scales};
  }
  const int e = ids[p];
  float sc = escale ? escale[e] : 1.f;
  const size_t rb = MoeRowBytes<FMT, K>();
  const uint8_t* We = W + (size_t)e * 2 * FF * rb;
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
      lir = lane % LPR, isup = g & 1, pg = g >> 1;
  int base = (rbk * BW + wave) * RPP * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int j = base + it * RPP + pg;
    int jj = j < FF ? j : FF - 1;
    float acc[1];
    row_dot<FMT, K, LPR, 1>(We + rb * (isup ? FF + jj : jj), activation.values,
                            activation.scales, CPU * NU, K / 16, res, 0, lir, acc);
    float other = __shfl_xor(acc[0], LPR, WS);
    if (!isup && lir == 0 && j < FF)
      a[(size_t)p * FF + j] = situ(acc[0] * sc, other * sc);
  }
}

// ---------------- MoE down, one expert per block row (weighted partial
// outputs) ----------------
// 4出力行を1 waveに対応させ、8量子化単位ずつの区画でロードをそろえる。
// 各区画にはニブルの16バイトベクトル2面と元の4バイトスケールを置く。
constexpr int kDownNvUnits = 1152 / 64;
constexpr int kDownNvUnitBytes = 36;
constexpr int kDownNvHalfUnitBytes = 40;
constexpr int kDownNvLaneUnits = 8;
constexpr int kDownNvWaveRows = 4;

template<bool HalfScales>
__global__ void k_moe_down_prepare_nvfp4(const uint8_t* source, uint8_t* prepared,
                                        std::size_t units) {
  constexpr int kUnitBytes = HalfScales ? kDownNvHalfUnitBytes : kDownNvUnitBytes;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= units)
    return;
  const std::size_t row = index / kDownNvUnits;
  const int unit = index % kDownNvUnits;
  const int first = unit / kDownNvLaneUnits * kDownNvLaneUnits;
  const int count = min(kDownNvLaneUnits, kDownNvUnits - first);
  const int records = count * kDownNvWaveRows;
  const int record = (row % kDownNvWaveRows) * count + unit - first;
  auto* tile = prepared + (row / kDownNvWaveRows * kDownNvUnits + first) *
                              kDownNvWaveRows * kUnitBytes;
  const auto* raw = source + index * kDownNvUnitBytes;
  auto* q = reinterpret_cast<v4u*>(tile);
  q[record] = *reinterpret_cast<const v4u_a4*>(raw + 4);
  q[records + record] = *reinterpret_cast<const v4u_a4*>(raw + 20);
  if constexpr (HalfScales) {
    auto* scales = reinterpret_cast<__half*>(q + 2 * records) + 4 * record;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      scales[s] = __float2half(ue4m3(raw[s]));
  } else {
    reinterpret_cast<uint32_t*>(q + 2 * records)[record] =
        *reinterpret_cast<const uint32_t*>(raw);
  }
}

template<bool HalfScales>
__device__ __forceinline__ float moe_down_dot_nvfp4_prepared(
    const uint8_t* weights, std::size_t row, const v4u* aq, const float* asc,
    int res, int lir) {
  constexpr int kInput = kDownNvUnits * 64;
  constexpr int kUnitBytes = HalfScales ? kDownNvHalfUnitBytes : kDownNvUnitBytes;
  const auto* row_group = weights + row / kDownNvWaveRows * kDownNvWaveRows *
                                        kDownNvUnits * kUnitBytes;
  float acc[1] = {};
#pragma unroll
  for (int first = 0; first < kDownNvUnits; first += kDownNvLaneUnits) {
    const int count = min(kDownNvLaneUnits, kDownNvUnits - first);
    if (lir >= count)
      continue;
    const int records = count * kDownNvWaveRows;
    const int record = (row % kDownNvWaveRows) * count + lir;
    const auto* tile = row_group + first * kDownNvWaveRows * kUnitBytes;
    const auto* q = reinterpret_cast<const v4u*>(tile);
    const auto* scales = reinterpret_cast<const uint32_t*>(q + 2 * records);
    NvDec decoded;
    if constexpr (HalfScales) {
      const auto pair = reinterpret_cast<const uint2*>(scales)[record];
      nv_decode<true>(pair.x, q[record], q[records + record], decoded, pair.y);
    } else {
      nv_decode(scales[record], q[record], q[records + record], decoded);
    }
    nv_unit_d<1, kInput>(decoded, aq, asc, first + lir, 0, acc);
    if (res)
      nv_unit_d<1, kInput>(decoded, aq + 4 * kDownNvUnits, asc + kInput / 16,
                          first + lir, 0, acc);
  }
  for (int d = kDownNvLaneUnits / 2; d > 0; d >>= 1)
    acc[0] += __shfl_xor(acc[0], d, WS);
  return acc[0];
}

template<int FMT, int K, int LPR, int NIT, int BW, bool Pruned,
         bool Prepared = false, bool HalfScales = false, bool Prequantized = false>
__global__ void __launch_bounds__(BW* WS)
    k_moe_down_e(const uint8_t* __restrict__ W,
                 const float* __restrict__ escale, const float* __restrict__ a,
                 const int* __restrict__ ids, const float* __restrict__ wts,
                 float* __restrict__ yp, int D, int res,
                 const uint8_t* __restrict__ qx) {
  constexpr int NU = K / Fm<FMT>::UEL, CPU = Fm<FMT>::UEL / 16, RPW = WS / LPR;
  // assignment (token * 8 + slot) first, as in k_moe_gu; one session: row
  // blocks first
  const bool rows_first = gridDim.y == 8;
  const int p = rows_first ? blockIdx.y : blockIdx.x,
            rbk = rows_first ? blockIdx.x : blockIdx.y;
  if constexpr (Pruned)
    if (ids[p] < 0)
      return;
  MoeActivation activation;
  if constexpr (Prequantized) {
    activation = moe_quantized_activation<K>(qx, p);
  } else {
    __shared__ v4u local_values[2 * CPU * NU];
    __shared__ float local_scales[2 * (K / 16)];
    quant_act<K, 1, Fm<FMT>::UEL>(a + static_cast<size_t>(p) * K,
                                 local_values, local_scales, res);
    activation = {local_values, local_scales};
  }
  const int e = ids[p];
  const float ew = wts[p] * (escale ? escale[e] : 1.f);
  const size_t rb = MoeRowBytes<FMT, K>();
  int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
      lir = lane % LPR;
  int base = (rbk * BW + wave) * RPW * NIT;
#pragma unroll
  for (int it = 0; it < NIT; it++) {
    int row = base + it * RPW + g;
    int rr = row < D ? row : D - 1;
    float acc[1];
    if constexpr (Prepared) {
      static_assert(FMT == FMT_NVFP4 && K == kDownNvUnits * 64 &&
                    LPR == kDownNvLaneUnits && WS / LPR == kDownNvWaveRows);
      acc[0] = moe_down_dot_nvfp4_prepared<HalfScales>(
          W, (size_t)e * D + rr, activation.values, activation.scales, res, lir);
    } else {
      row_dot<FMT, K, LPR, 1>(W + ((size_t)e * D + rr) * rb, activation.values,
                              activation.scales, CPU * NU, K / 16, res, 0, lir, acc);
    }
    if (row < D && lir == 0)
      yp[(size_t)p * D + row] = ew * acc[0];
  }
}

// ---------------- MoE of many rows, grouped by expert ----------------
// Verification steps of 8 (one session) to 64 rows: the (row, slot) pairs
// that chose the same expert are processed by one block row, whose lanes keep
// their weight units in registers for all those pairs, kGrp at a time. Every
// pair's dot products are k_moe_gu's / k_moe_down_e's (row_dot over the same
// units, lanes and shuffles), so each output is the one the per-pair kernels
// write.
constexpr int kGrp = 4;
constexpr int kDenseMoeBatch = 2 * kGrp;
// 同じ expert の完全な二組だけを融合し、同期1回で8候補を量子化する。
__device__ __forceinline__ constexpr int DenseMoeFusedPairs(int count) {
  return count - count % kDenseMoeBatch;
}
constexpr int kGgBw = 16;  // waves per grouped-kernel block
// Blocks per row block of the grouped kernels: they loop over the distinct
// experts (20 to 64 per step), so a grid sized for every possible slot (8 per
// row) does not launch hundreds of empty blocks (8-row MoE 5% faster, 16-row
// 10%).
constexpr int kGgSlotBlocks = 24;
// Pairs sorted by expert: ue[k] / ub[k] / un[k] = the k-th used expert, the
// start of its pairs in `sorted` and their count; *nd = used experts.
template<bool Pruned, bool Adaptive, bool ParallelPrefix, bool DenseGroups>
__global__ void __launch_bounds__(256)
    k_route_group(const int* __restrict__ ids, int P, int* __restrict__ sorted,
                  int* __restrict__ ue, int* __restrict__ ub,
                  int* __restrict__ un, int* __restrict__ nd,
                  int* fuse_gate, int min_saved_pct, bool scalar_tail,
                  uint8_t* dense_fused_pair, int* mma_groups) {
  constexpr int kExperts = 128, kExpertWaves = kExperts / WS;
  __shared__ int cnt[kExperts], cur[kExperts];
  __shared__ int first[DenseGroups ? kExperts : 1];
  __shared__ int wave_pairs[ParallelPrefix ? kExpertWaves : 1];
  __shared__ int wave_used[ParallelPrefix ? kExpertWaves : 1];
  __shared__ int wave_single[ParallelPrefix && Adaptive ? kExpertWaves : 1];
  __shared__ int wave_batched[ParallelPrefix && Adaptive ? kExpertWaves : 1];
  __shared__ int wave_mma[ParallelPrefix ? kExpertWaves : 1];
  const int t = threadIdx.x;
  if (t < 128)
    cnt[t] = 0;
  __syncthreads();
  for (int p = t; p < P; p += blockDim.x) {
    const int expert = ids[p];
    if (!Pruned || expert >= 0)
      atomicAdd(&cnt[expert], 1);
  }
  __syncthreads();
  if constexpr (ParallelPrefix) {
    const int lane = t % WS, wave = t / WS;
    int count = 0, offset = 0, rank = 0;
    int mma_rank = 0;
    if (t < kExperts) {
      count = cnt[t];
      const int active = count > 0;
      int pairs = count, used = active;
      int single = 0, batched = 0;
      if constexpr (Adaptive) {
        const int tail = count % kGrp;
        single = count / kGrp + (scalar_tail ? tail : (tail != 0));
        batched = (count + 2 * kGrp - 1) / (2 * kGrp);
      }
      // wave内でexpert順の累積を求め、wave間は末尾の合計だけ共有する。
#pragma unroll
      for (int step = 1; step < WS; step <<= 1) {
        const int previous_pairs = __shfl_up(pairs, step, WS);
        const int previous_used = __shfl_up(used, step, WS);
        if (lane >= step) {
          pairs += previous_pairs;
          used += previous_used;
        }
        if constexpr (Adaptive) {
          const int previous_single = __shfl_up(single, step, WS);
          const int previous_batched = __shfl_up(batched, step, WS);
          if (lane >= step) {
            single += previous_single;
            batched += previous_batched;
          }
        }
      }
      // 他waveの合計が揃った後も、各expert自身のprefixはレジスタに残す。
      if (lane == WS - 1) {
        wave_pairs[wave] = pairs;
        wave_used[wave] = used;
        if constexpr (Adaptive) {
          wave_single[wave] = single;
          wave_batched[wave] = batched;
        }
      }
      if (mma_groups) {
        const auto mask = static_cast<uint32_t>(__ballot(count >= kMoeExpertMmaRows));
        mma_rank = __popc(mask & ((1u << lane) - 1));
        if (lane == WS - 1)
          wave_mma[wave] = __popc(mask);
      }
      offset = pairs - count;
      rank = used - active;
    }
    __syncthreads();
    if (t < kExperts) {
#pragma unroll
      for (int w = 0; w < kExpertWaves; ++w)
        if (w < wave) {
          offset += wave_pairs[w];
          rank += wave_used[w];
        }
      cur[t] = offset;
      if constexpr (DenseGroups)
        first[t] = offset;
      if (count > 0) {
        ue[rank] = t;
        ub[rank] = offset;
        un[rank] = count;
      }
      if (mma_groups && count >= kMoeExpertMmaRows) {
#pragma unroll
        for (int w = 0; w < kExpertWaves; ++w)
          if (w < wave)
            mma_rank += wave_mma[w];
        mma_groups[1 + mma_rank] = rank;
      }
    }
    if (t == 0) {
      int used = 0;
      int mma_count = 0;
      [[maybe_unused]] int single = 0, batched = 0;
#pragma unroll
      for (int w = 0; w < kExpertWaves; ++w) {
        used += wave_used[w];
        if (mma_groups)
          mma_count += wave_mma[w];
        if constexpr (Adaptive) {
          single += wave_single[w];
          batched += wave_batched[w];
        }
      }
      *nd = used;
      if (mma_groups)
        mma_groups[0] = mma_count;
      if constexpr (Adaptive) {
        fuse_gate[0] = single > batched && 100 * (single - batched) >= min_saved_pct * single;
        fuse_gate[1] = single;
        fuse_gate[2] = batched;
      }
    }
  } else if (t == 0) {
    int run = 0, k = 0, mma_count = 0;
    [[maybe_unused]] int single = 0, batched = 0;
    for (int e = 0; e < kExperts; ++e) {
      cur[e] = run;
      if constexpr (DenseGroups)
        first[e] = run;
      if (cnt[e] > 0) {
        ue[k] = e;
        ub[k] = run;
        un[k] = cnt[e];
        if (mma_groups && cnt[e] >= kMoeExpertMmaRows)
          mma_groups[1 + mma_count++] = k;
        ++k;
        if constexpr (Adaptive) {
          const int tail = cnt[e] % kGrp;
          single += cnt[e] / kGrp + (scalar_tail ? tail : (tail != 0));
          batched += (cnt[e] + 2 * kGrp - 1) / (2 * kGrp);
        }
      }
      run += cnt[e];
    }
    *nd = k;
    if (mma_groups)
      mma_groups[0] = mma_count;
    if constexpr (Adaptive) {
      fuse_gate[0] = single > batched && 100 * (single - batched) >= min_saved_pct * single;
      fuse_gate[1] = single;
      fuse_gate[2] = batched;
    }
  }
  __syncthreads();
  for (int p = t; p < P; p += blockDim.x) {
    const int expert = ids[p];
    if (!Pruned || expert >= 0) {
      const int at = atomicAdd(&cur[expert], 1);
      sorted[at] = p;
      if constexpr (DenseGroups)
        dense_fused_pair[p] = at - first[expert] < DenseMoeFusedPairs(cnt[expert]);
    } else if constexpr (DenseGroups) {
      dense_fused_pair[p] = 0;
    }
  }
}

// f(B) for the first n (1..MAXB) pairs, B fixed at compile time.
template<int FMT, int K, int LPR, int MAXB, class F>
__device__ __forceinline__ void with_rows(int n, F&& f) {
  if constexpr (MAXB >= 8) {
    if (n >= 8) {
      f(std::integral_constant<int, 8>{});
      return;
    }
  }
  if constexpr (MAXB >= 7) {
    if (n == 7) {
      f(std::integral_constant<int, 7>{});
      return;
    }
  }
  if constexpr (MAXB >= 6) {
    if (n == 6) {
      f(std::integral_constant<int, 6>{});
      return;
    }
  }
  if constexpr (MAXB >= 5) {
    if (n == 5) {
      f(std::integral_constant<int, 5>{});
      return;
    }
  }
  if constexpr (MAXB >= 4) {
    if (n == 4) {
      f(std::integral_constant<int, 4>{});
      return;
    }
  }
  if constexpr (MAXB >= 3) {
    if (n == 3) {
      f(std::integral_constant<int, 3>{});
      return;
    }
  }
  if constexpr (MAXB >= 2) {
    if (n == 2) {
      f(std::integral_constant<int, 2>{});
      return;
    }
  }
  f(std::integral_constant<int, 1>{});
}

// Four candidate rows interleave aligned 64-byte chunks without padding.
// Keep neighboring input lanes contiguous within each chunk.
constexpr int kMoeDownTileBytes = 64;
template<int Stride, class Element>
__device__ __forceinline__ int quant_tile_index(int index) {
  if constexpr (Stride == 1)
    return index;
  constexpr int elements = kMoeDownTileBytes / sizeof(Element);
  return (index / elements) * (elements * Stride) + index % elements;
}

template<int K, int UEL, int Stride>
__device__ __forceinline__ void quant_group16(const float4* xp, uint8_t* o, int g) {
  constexpr int NG = K / 16, NU = K / UEL, CPU = UEL / 16;
  float f[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float4 t = xp[i];
    f[4 * i] = t.x;
    f[4 * i + 1] = t.y;
    f[4 * i + 2] = t.z;
    f[4 * i + 3] = t.w;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)),
                             fmaxf(fabsf(t.z), fabsf(t.w))));
  }
  const float sc = amax / 127.f, id = amax > 0.f ? 127.f / amax : 0.f;
  float r[16];
  uint32_t q[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float q0 = rintf(f[4 * i] * id), q1 = rintf(f[4 * i + 1] * id),
          q2 = rintf(f[4 * i + 2] * id), q3 = rintf(f[4 * i + 3] * id);
    q[i] = pack4(q0, q1, q2, q3);
    r[4 * i] = f[4 * i] - q0 * sc;
    r[4 * i + 1] = f[4 * i + 1] - q1 * sc;
    r[4 * i + 2] = f[4 * i + 2] - q2 * sc;
    r[4 * i + 3] = f[4 * i + 3] - q3 * sc;
  }
  v4u* q0p = (v4u*)o;
  v4u* q1p = (v4u*)(o + K * Stride);
  float* s0 = (float*)(o + 2 * K * Stride);
  const int idx = (g % CPU) * NU + g / CPU;
  s0[quant_tile_index<Stride, float>(g)] = sc;
  q0p[quant_tile_index<Stride, v4u>(idx)] = v4u{q[0], q[1], q[2], q[3]};
  const float sc2 = sc * (1.0f / 254.0f), id2 = sc > 0.f ? 254.0f / sc : 0.f;
  uint32_t q2p[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    q2p[i] = pack4(r[4 * i] * id2, r[4 * i + 1] * id2, r[4 * i + 2] * id2,
                   r[4 * i + 3] * id2);
  s0[quant_tile_index<Stride, float>(NG + g)] = sc2;
  q1p[quant_tile_index<Stride, v4u>(idx)] = v4u{q2p[0], q2p[1], q2p[2], q2p[3]};
}

template<int K, int UEL, bool Pruned = false, bool Adaptive = false,
         bool DenseGroups = false>
__global__ void __launch_bounds__(256)
    k_quant_vec(const float* __restrict__ x, int nv, uint8_t* __restrict__ qx,
                const int* __restrict__ ids, const int* fuse_gate = nullptr,
                const uint8_t* dense_fused_pair = nullptr) {
  if constexpr (Adaptive)
    if (*fuse_gate) return;
  constexpr int NG = K / 16;
  const int it = blockIdx.x * blockDim.x + threadIdx.x;
  if (it >= nv * NG)
    return;
  const int v = it / NG, g = it % NG;
  if constexpr (Pruned)
    if (ids[v] < 0)
      return;
  if constexpr (DenseGroups)
    if (dense_fused_pair[v])
      return;
  const float4* xp = (const float4*)(x + (size_t)v * K + g * 16);
  quant_group16<K, UEL>(xp, qx + (size_t)v * kQB<K>, g);
}

// Products of the grouped kernels. Every pair's quantized input is read from
// qx (through the vector caches): no LDS staging or barriers, and a wave runs
// all its expert's pairs, B at a time, with its row's weights decoded once.
// Each product and sum is nv_unit's / q8_unit's in row_dot's order.
struct MoeDownTileInput {
  const uint8_t* base;

  __device__ __forceinline__ const uint8_t* operator[](int candidate) const {
    return base + candidate * kMoeDownTileBytes;
  }
};

template<int B, int K, int Stride = 1, class Input>
__device__ __forceinline__ void nv_unit_g(const NvDec& d,
                                          const Input& qv,
                                          int plane, int u, float (&acc)[B]) {
  constexpr int NU = K / 64, NG = K / 16;
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t l0 = d.w[4 * s], l1 = d.w[4 * s + 1], h0 = d.w[4 * s + 2],
                   h1 = d.w[4 * s + 3];
    const float ds = d.ds[s];
#pragma unroll
    for (int b = 0; b < B; b++) {
      const v4u a = ((const v4u*)(qv[b] + plane * K * Stride))[
          quant_tile_index<Stride, v4u>(s * NU + u)];
      const float sc = ((const float*)(qv[b] + 2 * K * Stride))[
          quant_tile_index<Stride, float>(plane * NG + u * 4 + s)];
      int t = dot4(l0, a.x, 0);
      t = dot4(l1, a.y, t);
      t = dot4(h0, a.z, t);
      t = dot4(h1, a.w, t);
      acc[b] += ds * sc * (float)t;
    }
  }
}
// row_dot for B pairs. The T units left after the full passes (only T of
// the LPR lanes have one) are split over the lanes: lane lir continues pairs
// lir / T + q * (LPR / T) of lane lir % T, its partial sums moved there and
// back by shuffles, so every lane's sum takes the same terms in the same
// order and the butterfly is row_dot's.
template<int K, int LPR, int B, int Stride = 1, class Input>
__device__ __forceinline__ void row_dot_g(const RowDec<K, LPR>& r,
                                          const Input& qv,
                                          int res, int lir, float (&acc)[B]) {
  using R = RowDec<K, LPR>;
  constexpr int NF = R::NU / LPR, T = R::NU % LPR, PL = LPR / T,
                TPL = (B + PL - 1) / PL;  // tail tasks per lane
  static_assert(T > 0 && LPR % T == 0, "tail split");
#pragma unroll
  for (int b = 0; b < B; b++)
    acc[b] = 0.f;
#pragma unroll
  for (int i = 0; i < NF; ++i) {
    const int u = i * LPR + lir;
    nv_unit_g<B, K, Stride>(r.d[i], qv, 0, u, acc);
    if (res)
      nv_unit_g<B, K, Stride>(r.d[i], qv, 1, u, acc);
  }
  // lane lir continues pairs lir / T + q * PL of lane lir % T
  const int base = (threadIdx.x % WS) - lir, tl = lir % T, tb = lir / T;
  float t1[TPL][1];
  const uint8_t* q1[TPL][1];
#pragma unroll
  for (int q = 0; q < TPL; ++q) {
    t1[q][0] = 0.f;
    if constexpr (Stride == 1)
      q1[q][0] = qv[0];
  }
#pragma unroll
  for (int b = 0; b < B; b++) {
    const float x = __shfl(acc[b], base + tl, WS);
    if (tb == b % PL) {
      t1[b / PL][0] = x;
      if constexpr (Stride == 1)
        q1[b / PL][0] = qv[b];
    }
  }
  const int u = NF * LPR + tl;
#pragma unroll
  for (int q = 0; q < TPL; ++q)
    if (tb + q * PL < B) {
      const uint8_t* tail_input[1];
      if constexpr (Stride == 1)
        tail_input[0] = q1[q][0];
      else
        tail_input[0] = qv[tb + q * PL];
      nv_unit_g<1, K, Stride>(r.d[R::NI - 1], tail_input, 0, u, t1[q]);
      if (res)
        nv_unit_g<1, K, Stride>(r.d[R::NI - 1], tail_input, 1, u, t1[q]);
    }
#pragma unroll
  for (int b = 0; b < B; b++) {
    const float x = __shfl(t1[b / PL][0], base + (b % PL) * T + tl, WS);
    if (lir < T)
      acc[b] = x;
  }
#pragma unroll
  for (int b = 0; b < B; b++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1)
      acc[b] += __shfl_xor(acc[b], off, WS);
}

// Q8_0 counterpart of nv_unit_g / row_dot_g (q8_unit_c's products).
template<int B, int K, int Stride = 1, class Input>
__device__ __forceinline__ void q8_unit_g(v4u w0, v4u w1, float d,
                                          const Input& qv,
                                          int plane, int u, float (&acc)[B]) {
  constexpr int NU = K / 32, NG = K / 16;
#pragma unroll
  for (int b = 0; b < B; b++) {
    const v4u* aq = (const v4u*)(qv[b] + plane * K * Stride);
    const v4u a0 = aq[quant_tile_index<Stride, v4u>(u)];
    const v4u a1 = aq[quant_tile_index<Stride, v4u>(NU + u)];
    const float* sc = (const float*)(qv[b] + 2 * K * Stride) +
                      quant_tile_index<Stride, float>(plane * NG + 2 * u);
    int s0 = dot4(w0.x, a0.x, 0);
    s0 = dot4(w0.y, a0.y, s0);
    s0 = dot4(w0.z, a0.z, s0);
    s0 = dot4(w0.w, a0.w, s0);
    int s1 = dot4(w1.x, a1.x, 0);
    s1 = dot4(w1.y, a1.y, s1);
    s1 = dot4(w1.z, a1.z, s1);
    s1 = dot4(w1.w, a1.w, s1);
    acc[b] += d * (sc[0] * (float)s0 + sc[1] * (float)s1);
  }
}
template<int K, int LPR, int B, int Stride = 1, class Input>
__device__ __forceinline__ void row_dot_q8g(const RowRegs<FMT_Q8, K, LPR>& r,
                                            const Input& qv,
                                            int res, int lir, float (&acc)[B]) {
  using R = RowRegs<FMT_Q8, K, LPR>;
  constexpr int NF = R::NU / LPR, T = R::NU % LPR, PL = LPR / T,
                TPL = (B + PL - 1) / PL;
  static_assert(T > 0 && LPR % T == 0, "tail split");
  auto dq = [&](int i) {
    return __half2float(__ushort_as_half((unsigned short)(r.h[i] & 0xFFFFu)));
  };
#pragma unroll
  for (int b = 0; b < B; b++)
    acc[b] = 0.f;
#pragma unroll
  for (int i = 0; i < NF; ++i) {
    const int u = i * LPR + lir;
    const float d = dq(i);
    q8_unit_g<B, K, Stride>(r.q0[i], r.q1[i], d, qv, 0, u, acc);
    if (res)
      q8_unit_g<B, K, Stride>(r.q0[i], r.q1[i], d, qv, 1, u, acc);
  }
  const int base = (threadIdx.x % WS) - lir, tl = lir % T, tb = lir / T;
  float t1[TPL][1];
  const uint8_t* q1[TPL][1];
#pragma unroll
  for (int q = 0; q < TPL; ++q) {
    t1[q][0] = 0.f;
    if constexpr (Stride == 1)
      q1[q][0] = qv[0];
  }
#pragma unroll
  for (int b = 0; b < B; b++) {
    const float x = __shfl(acc[b], base + tl, WS);
    if (tb == b % PL) {
      t1[b / PL][0] = x;
      if constexpr (Stride == 1)
        q1[b / PL][0] = qv[b];
    }
  }
  const int u = NF * LPR + tl;
  const float d = dq(R::NI - 1);
#pragma unroll
  for (int q = 0; q < TPL; ++q)
    if (tb + q * PL < B) {
      const uint8_t* tail_input[1];
      if constexpr (Stride == 1)
        tail_input[0] = q1[q][0];
      else
        tail_input[0] = qv[tb + q * PL];
      q8_unit_g<1, K, Stride>(r.q0[R::NI - 1], r.q1[R::NI - 1], d, tail_input, 0, u,
                             t1[q]);
      if (res)
        q8_unit_g<1, K, Stride>(r.q0[R::NI - 1], r.q1[R::NI - 1], d, tail_input, 1, u,
                               t1[q]);
    }
#pragma unroll
  for (int b = 0; b < B; b++) {
    const float x = __shfl(t1[b / PL][0], base + (b % PL) * T + tl, WS);
    if (lir < T)
      acc[b] = x;
  }
#pragma unroll
  for (int b = 0; b < B; b++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1)
      acc[b] += __shfl_xor(acc[b], off, WS);
}

#include "moe_gu_wave_quant.inc"
#include "moe_expert_mma.inc"

template<int FMT, int K, int LPR, int BW, bool Compact, bool MaskTail,
         bool SpecializeTail, int QuantGroups, bool Adaptive = false,
         bool TileDown = false, bool DenseGroups = false,
         bool SplitExpertMma = false>
__global__ void __launch_bounds__(BW* WS)
    k_moe_gu_gg(const uint8_t* __restrict__ W, const float* __restrict__ escale,
                const uint8_t* __restrict__ qx, const int* __restrict__ sorted,
                const int* __restrict__ ue, const int* __restrict__ ub,
                const int* __restrict__ un, const int* __restrict__ nd,
                float* __restrict__ a, int FF, int res,
                const int* fuse_gate, void* adaptive_qx) {
  constexpr int RPP = WS / LPR / 2;
  // A launch has kGgSlotBlocks blocks per row block, each looping over the
  // step's distinct experts: most slots of a wide grid would be empty.
  constexpr int RPB = BW * RPP;
  static_assert(QuantGroups >= 0 && QuantGroups <= 2);
  static_assert(QuantGroups == 0 || RPB == 16);
  static_assert(!TileDown || (QuantGroups == 2 && !Adaptive && kGrp == 4));
  static_assert(!DenseGroups ||
                (FMT == FMT_NVFP4 && QuantGroups == 2 && !TileDown && !Adaptive));
  constexpr int QuantCandidates = kGrp * QuantGroups;
  alignas(16) __shared__ float activation[QuantGroups ? 2 : 1]
                                         [QuantGroups ? QuantCandidates : 1]
                                         [QuantGroups ? RPB : 1];
  [[maybe_unused]] unsigned buffer = 0;
  const bool fuse = QuantGroups > 0 && (!Adaptive || *fuse_gate != 0);
  const int rbk = blockIdx.y, ndv = *nd;
  for (int k = blockIdx.x; k < ndv; k += gridDim.x) {
    const int e = ue[k] & 127, b0 = ub[k], n = un[k];
    const int first_pair = SplitExpertMma ? MoeMmaPairCount(n) : 0;
    if constexpr (SplitExpertMma)
      if (first_pair == n)
        continue;
    const int fused_end = b0 + (DenseGroups ? DenseMoeFusedPairs(n) : n);
    const size_t rb = MoeRowBytes<FMT, K>();
    const uint8_t* We = W + (size_t)e * 2 * FF * rb;
    const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
              lir = lane % LPR, isup = g & 1, pg = g >> 1;
    const int j = (rbk * BW + wave) * RPP + pg;
    const int jj = j < FF ? j : FF - 1;
    RowRegs<FMT, K, LPR> wr;
    row_load<FMT, K, LPR, true>(We + rb * (isup ? FF + jj : jj), lir, wr);
    [[maybe_unused]] RowDec<K, LPR> wd;
    if constexpr (FMT != FMT_Q8)
      row_decode<K, LPR, true>(wr, lir, wd);
    const float sc = escale ? escale[e] : 1.f;
    [[maybe_unused]] int pending = 0;
    for (int c0 = first_pair; c0 < n; c0 += kGrp) {
      const int cn = min(kGrp, n - c0);
      const auto compute_group = [&](auto nb_, int first, int valid) {
        constexpr int B = decltype(nb_)::value;
        int ps[B];
        const uint8_t* qb[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
          ps[b] = sorted[first + min(b, valid - 1)];
          qb[b] = qx + (size_t)(ps[b] >> 3) * kQB<K>;
        }
        float acc[B];
        if constexpr (FMT != FMT_Q8)
          row_dot_g<K, LPR, B>(wd, qb, res, lir, acc);
        else
          row_dot_q8g<K, LPR, B>(wr, qb, res, lir, acc);
        // after the butterfly every lane of a row holds its sums: gate lane b
        // takes pair b (one SITU per pair instead of one per pair and lane)
        float gv = acc[0], uv = __shfl_xor(acc[0], LPR, WS);
        int pb = ps[0];
#pragma unroll
        for (int b = 1; b < B; ++b) {
          const float o = __shfl_xor(acc[b], LPR, WS);
          if (lir == b) {
            gv = acc[b];
            uv = o;
            pb = ps[b];
          }
        }
        if (fuse && (!DenseGroups || first < fused_end)) {
          // 同じexpertの候補を連続して蓄積し、16チャネルが揃ってから量子化する。
          if (!isup && lir < valid)
            activation[buffer][pending + lir][wave * RPP + pg] = situ(gv * sc, uv * sc);
          const int batch_first = first - pending;
          pending += valid;
          if (pending == QuantCandidates ||
              (!DenseGroups && (QuantGroups == 1 || first + valid == fused_end))) {
            __syncthreads();
            if (threadIdx.x < static_cast<unsigned>(pending)) {
              constexpr int UEL = Fm<FMT>::UEL;
              const int at = batch_first + threadIdx.x;
              auto* quantized = static_cast<uint8_t*>(
                  Adaptive || DenseGroups ? adaptive_qx : a);
              const auto* values =
                  reinterpret_cast<const float4*>(activation[buffer][threadIdx.x]);
              if constexpr (TileDown) {
                // Align tiles within the expert, including a packed final
                // batch whose first four positions may still be a full tile.
                const int lane = (at - b0) % kGrp;
                const int tile = at - lane;
                if (tile + kGrp <= b0 + n)
                  quant_group16<1152, UEL, kGrp>(
                      values, quantized + (size_t)tile * kQB<1152> +
                                  lane * kMoeDownTileBytes, rbk);
                else
                  quant_group16<1152, UEL>(
                      values, quantized + (size_t)at * kQB<1152>, rbk);
              } else {
                quant_group16<1152, UEL>(
                    values, quantized + (size_t)sorted[at] * kQB<1152>, rbk);
              }
            }
            // 同じ領域に戻る前に全waveが次の同期を通る。
            buffer ^= 1;
            pending = 0;
          }
        } else if (!isup && lir < min(B, valid) && j < FF) {
          a[(size_t)pb * FF + j] = situ(gv * sc, uv * sc);
        }
      };
      // 2・3候補の専用経路は、内積に入る前に選ぶ。
      if constexpr (SpecializeTail) {
        if (cn == 2) {
          compute_group(std::integral_constant<int, 2>{}, b0 + c0, 2);
          continue;
        }
        if (cn == 3) {
          compute_group(std::integral_constant<int, 3>{}, b0 + c0, 3);
          continue;
        }
      }
      if constexpr (MaskTail) {
        // 専用経路がなければ、重みを保持したまま1候補ずつ処理する。
        if (cn < kGrp) {
#pragma unroll 1
          for (int b = 0; b < cn; ++b)
            compute_group(std::integral_constant<int, 1>{}, b0 + c0 + b, 1);
          continue;
        }
      }
      if constexpr (Compact)
        compute_group(std::integral_constant<int, kGrp>{}, b0 + c0,
                      MaskTail ? kGrp : cn);
      else
        with_rows<FMT, K, LPR, kGrp>(cn, [&](auto nb_) {
          compute_group(nb_, b0 + c0, decltype(nb_)::value);
        });
    }
  }
}

template<int FMT, int K, int LPR, int BW, bool Compact, bool MaskTail,
         bool SpecializeTail, bool TileDown = false, bool SplitExpertMma = false>
__global__ void __launch_bounds__(BW* WS)
    k_moe_down_gg(const uint8_t* __restrict__ W,
                  const float* __restrict__ escale,
                  const uint8_t* __restrict__ qx,
                  const int* __restrict__ sorted, const int* __restrict__ ue,
                  const int* __restrict__ ub, const int* __restrict__ un,
                  const int* __restrict__ nd, const float* __restrict__ wts,
                  float* __restrict__ yp, int D, int res) {
  constexpr int RPW = WS / LPR;
  // A launch has kGgSlotBlocks blocks per row block, each looping over the
  // step's distinct experts: most slots of a wide grid would be empty.
  const int rbk = blockIdx.y, ndv = *nd;
  for (int k = blockIdx.x; k < ndv; k += gridDim.x) {
    const int e = ue[k] & 127, b0 = ub[k], n = un[k];
    const int first_pair = SplitExpertMma ? MoeMmaPairCount(n) : 0;
    if constexpr (SplitExpertMma)
      if (first_pair == n)
        continue;
    const size_t rb = MoeRowBytes<FMT, K>();
    const int wave = threadIdx.x / WS, lane = threadIdx.x % WS, g = lane / LPR,
              lir = lane % LPR;
    const int row = (rbk * BW + wave) * RPW + g;
    const int rr = row < D ? row : D - 1;
    RowRegs<FMT, K, LPR> wr;
    row_load<FMT, K, LPR, true>(W + ((size_t)e * D + rr) * rb, lir, wr);
    [[maybe_unused]] RowDec<K, LPR> wd;
    if constexpr (FMT != FMT_Q8)
      row_decode<K, LPR, true>(wr, lir, wd);
    const float es = escale ? escale[e] : 1.f;
    for (int c0 = first_pair; c0 < n; c0 += kGrp) {
      const int cn = min(kGrp, n - c0);
      const auto compute_group = [&]<int B, int Stride = 1>(
                                     std::integral_constant<int, B>, int first, int valid) {
        int ps[B];
        const uint8_t* qb[B];
        if constexpr (Stride == 1) {
#pragma unroll
          for (int b = 0; b < B; ++b) {
            const int slot = min(b, valid - 1);
            ps[b] = sorted[first + slot];
            qb[b] = qx + (size_t)(TileDown ? first + slot : ps[b]) * kQB<K>;
          }
        }
        float acc[B];
        const auto dot = [&](const auto& input) {
          if constexpr (FMT != FMT_Q8)
            row_dot_g<K, LPR, B, Stride>(wd, input, res, lir, acc);
          else
            row_dot_q8g<K, LPR, B, Stride>(wr, input, res, lir, acc);
        };
        if constexpr (Stride > 1) {
          // タイル先頭だけを保持し、候補のアドレスは使用直前に求める。
          dot(MoeDownTileInput{qx + (size_t)first * kQB<K>});
        } else {
          dot(qb);
        }
        if (row < D && lir == 0)
#pragma unroll
          for (int b = 0; b < B; ++b) {
            if (b >= valid)
              break;
            const int p = Stride > 1 ? sorted[first + b] : ps[b];
            yp[(size_t)p * D + row] = (wts[p] * es) * acc[b];
          }
      };
      if constexpr (TileDown) {
        if (cn == kGrp) {
          compute_group.template operator()<kGrp, kGrp>(
              std::integral_constant<int, kGrp>{}, b0 + c0, kGrp);
          continue;
        }
      }
      if constexpr (SpecializeTail) {
        if (cn == 2) {
          compute_group(std::integral_constant<int, 2>{}, b0 + c0, 2);
          continue;
        }
        if (cn == 3) {
          compute_group(std::integral_constant<int, 3>{}, b0 + c0, 3);
          continue;
        }
      }
      if constexpr (MaskTail) {
        if (cn < kGrp) {
#pragma unroll 1
          for (int b = 0; b < cn; ++b)
            compute_group(std::integral_constant<int, 1>{}, b0 + c0 + b, 1);
          continue;
        }
      }
      if constexpr (Compact)
        compute_group(std::integral_constant<int, kGrp>{}, b0 + c0,
                      MaskTail ? kGrp : cn);
      else
        with_rows<FMT, K, LPR, kGrp>(cn, [&](auto nb_) {
          compute_group(nb_, b0 + c0, decltype(nb_)::value);
        });
    }
  }
}

// ---------------- small ops ----------------
__device__ __forceinline__ float block_sum(float v, float* red /*[32]*/) {
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32,
            nw = blockDim.x / 32;
  v = wsum(v);
  __syncthreads();
  if (lane == 0)
    red[wid] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i)
    t += red[i];
  return t;
}

// post-conv + residual: out = (x + w . history) * scale; block: blk = cur, cur
// = out; else cur += out.
__device__ __forceinline__ void conv_resid_elem(const ConvResidArgs& a, int c,
                                                int tok = 0) {
  const size_t to = (size_t)tok * 2304;
  float* st = a.slot[tok * a.slot_stride].conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
  auto input = [&](int r) {
    float xc;
    if (a.nsum == 8) {
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e)
        v[e] = a.x[((size_t)r * 8 + e) * 2304 + c];
      xc = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        xc += v[e];
    } else if (a.nsum > 1) {
      xc = 0.f;
      for (int e = 0; e < a.nsum; ++e)
        xc += a.x[((size_t)r * a.nsum + e) * 2304 + c];
    } else {
      xc = a.x[(size_t)r * 2304 + c];
    }
    return xc;
  };
  const float xc = input(tok);
  float xin[4] = {st[0], st[1], st[2], xc};
  if (a.cap) {
    const int j = a.ri ? a.ri[tok] : tok;  // rows of this session before tok
    for (int l = 1; l <= 3 && l <= j; ++l)
      xin[3 - l] = input(tok - l);
    if (j < 3)
      for (int l = j + 1; l <= 3; ++l)
        xin[3 - l] = st[3 - l + j];
    a.cap[((size_t)a.conv_off + c) * kVerifyRows + tok] = xc;
  }
  float y = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    y += a.w[(size_t)c * 4 + i] * xin[i];
  if (!a.cap) {
    st[0] = xin[1];
    st[1] = xin[2];
    st[2] = xin[3];
  }
  const float o = (xin[3] + y) * a.scale;
  const float cv = (a.residual ? a.residual : a.cur)[to + c];
  if (a.blk) {
    a.blk[to + c] = cv;
    a.cur[to + c] = o;
  } else {
    a.cur[to + c] = cv + o;
  }
}
// The same for a whole 512-thread block (k_mix prologue): every load of the 5
// elements per thread is issued before the first one is consumed, instead of
// one dependent chain per element.
__device__ __forceinline__ void conv_resid_block(const ConvResidArgs& a,
                                                 int tok) {
  constexpr int R = 5;  // ceil(2304 / 512)
  const size_t to = (size_t)tok * 2304;
  const SlotEntry* sl = a.slot + tok * a.slot_stride;
  float xin[R][4], wv[R][4], cv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 512;
    if (c < 2304) {
      const float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
      xin[r][0] = st[0];
      xin[r][1] = st[1];
      xin[r][2] = st[2];
      auto input = [&](int row) {
        float xc;
        if (a.nsum == 8) {
          float v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e)
            v[e] = a.x[((size_t)row * 8 + e) * 2304 + c];
          xc = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e)
            xc += v[e];
        } else {
          xc = a.x[(size_t)row * 2304 + c];
        }
        return xc;
      };
      const float xc = input(tok);
      xin[r][3] = xc;
      if (a.cap) {
        const int j = a.ri ? a.ri[tok] : tok;
        for (int l = 1; l <= 3 && l <= j; ++l)
          xin[r][3 - l] = input(tok - l);
        if (j < 3)
          for (int l = j + 1; l <= 3; ++l)
            xin[r][3 - l] = st[3 - l + j];
        a.cap[((size_t)a.conv_off + c) * kVerifyRows + tok] = xc;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        wv[r][i] = a.w[(size_t)c * 4 + i];
      cv[r] = (a.residual ? a.residual : a.cur)[to + c];
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 512;
    if (c < 2304) {
      float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
      float y = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        y += wv[r][i] * xin[r][i];
      if (!a.cap) {
        st[0] = xin[r][1];
        st[1] = xin[r][2];
        st[2] = xin[r][3];
      }
      const float o = (xin[r][3] + y) * a.scale;
      if (a.blk) {
        a.blk[to + c] = cv[r];
        a.cur[to + c] = o;
      } else {
        a.cur[to + c] = cv[r] + o;
      }
    }
  }
}
__global__ void __launch_bounds__(256) k_conv_resid(ConvResidArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c < 2304)
    conv_resid_elem(a, c, blockIdx.z);
}

// Attention-residual mix, one block (16 waves) per query row. Optional
// prologue: the previous op's post-conv + residual (single-row jobs); optional
// epilogue: RMS norm with weights.
__global__ void __launch_bounds__(512) k_mix(MixJob j, float eps) {
  __shared__ float sc[8], coef[8], red[16];
  const int q = blockIdx.x, tok = blockIdx.y, wave = threadIdx.x / 32,
            lane = threadIdx.x % 32;
  const size_t toff = (size_t)tok * 2304;
  if (j.has_cr) {
    conv_resid_block(j.cr, tok);
    __syncthreads();
  }
  const float* qv = j.query + (size_t)q * 2304;
  if (wave < j.n) {
    const float4* xp = (const float4*)(j.st[wave] + toff);
    const float4* qp = (const float4*)qv;
    float ss = 0.f, d = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      const float4 x = xp[lane + 32 * i], y = qp[lane + 32 * i];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
      d += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    ss = wsum(ss);
    d = wsum(d);
    if (lane == 0) {
      const float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
      sc[wave] = d * inv * 0.020833333f;  // 1/sqrt(2304) = 1/48
      coef[wave] = inv;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int i = 0; i < j.n; ++i)
      m = fmaxf(m, sc[i]);
    float z = 0.f;
    for (int i = 0; i < j.n; ++i) {
      sc[i] = expf(sc[i] - m);
      z += sc[i];
    }
    for (int i = 0; i < j.n; ++i)
      sc[i] = sc[i] / z * coef[i];
  }
  __syncthreads();
  float4 a[2];
  float ssq = 0.f;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = threadIdx.x + r * 512;
    a[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < 576) {
      for (int k = 0; k < j.n; ++k) {
        const float4 x = ((const float4*)(j.st[k] + toff))[i];
        a[r].x += sc[k] * x.x;
        a[r].y += sc[k] * x.y;
        a[r].z += sc[k] * x.z;
        a[r].w += sc[k] * x.w;
      }
      ssq +=
          a[r].x * a[r].x + a[r].y * a[r].y + a[r].z * a[r].z + a[r].w * a[r].w;
    }
  }
  float scale = 1.0f;
  const float* nw = q < 4 ? j.nw[q] : nullptr;  // up to 4 normed queries
  if (nw) {
    ssq = wsum(ssq);
    if (lane == 0)
      red[wave] = ssq;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 16; ++k)
      t += red[k];
    scale = rsqrtf(t * (1.0f / 2304.0f) + eps);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = threadIdx.x + r * 512;
    if (i < 576) {
      float4 o = a[r];
      if (nw) {
        const float4 w = ((const float4*)nw)[i];
        o.x *= scale * w.x;
        o.y *= scale * w.y;
        o.z *= scale * w.z;
        o.w *= scale * w.w;
      }
      float* ob = q < 4 && j.outq[q]
                      ? j.outq[q] + toff
                      : j.out +
                            (j.ostride ? (size_t)tok * j.ostride
                                       : (size_t)tok * j.nq * 2304) +
                            (size_t)q * 2304;
      ((float4*)ob)[i] = o;
      if (q < 4 && j.outh[q]) {
        _Float16* hb = static_cast<_Float16*>(j.outh[q]) + toff + 4 * i;
        hb[0] = (_Float16)o.x;
        hb[1] = (_Float16)o.y;
        hb[2] = (_Float16)o.z;
        hb[3] = (_Float16)o.w;
      }
    }
  }
}

// 1トークンのQ/K/Vに限り、ShortConv履歴を1回更新して3クエリを同じブロックで処理する。
// 各クエリの積和とRMSのレーン配置はk_mixと揃える。
template <bool PairWaves, bool NormPossible>
__global__ void __launch_bounds__(512) k_mix_qkv_conv(MixJob j, float eps) {
  constexpr int kQueries = 3;
  constexpr int kChannels = 2304;
  constexpr int kThreads = 512;
  constexpr int kWave = 32;
  constexpr int kWaves = kThreads / kWave;
  constexpr int kVectors = kChannels / 4;
  __shared__ float sc[kQueries][8], red[kQueries][kWaves];
  const int thread = threadIdx.x, wave = thread / kWave, lane = thread % kWave;
  for (int c = thread; c < kChannels; c += kThreads)
    conv_resid_elem(j.cr, c);
  __syncthreads();

  __shared__ float inv_state[8];
  if constexpr (PairWaves) {
    // 少ない状態では、3クエリのスコアを別waveで並行して計算する。
    for (int pair = wave; pair < kQueries * j.n; pair += kWaves) {
      const int state = pair / kQueries, query = pair % kQueries;
      const auto* x = reinterpret_cast<const float4*>(j.st[state]);
      const auto* q = reinterpret_cast<const float4*>(j.query) + query * kVectors;
      float ss = 0.0f, dot = 0.0f;
#pragma unroll
      for (int i = 0; i < kVectors / kWave; ++i) {
        const int index = lane + i * kWave;
        const float4 v = x[index], y = q[index];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        dot += v.x * y.x + v.y * y.y + v.z * y.z + v.w * y.w;
      }
      ss = wsum(ss);
      dot = wsum(dot);
      if (lane == 0) {
        const float inv = rsqrtf(ss * (1.0f / kChannels) + eps);
        if (query == 0) inv_state[state] = inv;
        sc[query][state] = dot * inv * 0.020833333f;
      }
    }
  } else if (wave < j.n) {
    const auto* x = reinterpret_cast<const float4*>(j.st[wave]);
    const auto* q = reinterpret_cast<const float4*>(j.query);
    float ss = 0.0f, dot[kQueries] = {};
#pragma unroll
    for (int i = 0; i < kVectors / kWave; ++i) {
      const int index = lane + i * kWave;
      const float4 v = x[index];
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int k = 0; k < kQueries; ++k) {
        const float4 y = q[k * kVectors + index];
        dot[k] += v.x * y.x + v.y * y.y + v.z * y.z + v.w * y.w;
      }
    }
    ss = wsum(ss);
#pragma unroll
    for (int k = 0; k < kQueries; ++k)
      dot[k] = wsum(dot[k]);
    if (lane == 0) {
      const float inv = rsqrtf(ss * (1.0f / kChannels) + eps);
      inv_state[wave] = inv;
#pragma unroll
      for (int k = 0; k < kQueries; ++k)
        sc[k][wave] = dot[k] * inv * 0.020833333f;
    }
  }
  __syncthreads();
  if (thread < kQueries) {
    float* score = sc[thread];
    float max_score = -INFINITY;
    for (int i = 0; i < j.n; ++i)
      max_score = fmaxf(max_score, score[i]);
    float sum = 0.0f;
    for (int i = 0; i < j.n; ++i) {
      score[i] = expf(score[i] - max_score);
      sum += score[i];
    }
    for (int i = 0; i < j.n; ++i)
      score[i] = score[i] / sum * inv_state[i];
  }
  __syncthreads();

  const auto store = [&](int q, int i, const float4& o) {
    auto* out = reinterpret_cast<float4*>(j.outq[q] ? j.outq[q] : j.out + q * kChannels);
    out[i] = o;
    if (auto* half_out = static_cast<_Float16*>(j.outh[q])) {
      half_out[4 * i] = static_cast<_Float16>(o.x);
      half_out[4 * i + 1] = static_cast<_Float16>(o.y);
      half_out[4 * i + 2] = static_cast<_Float16>(o.z);
      half_out[4 * i + 3] = static_cast<_Float16>(o.w);
    }
  };

  constexpr int kRows = (kVectors + kThreads - 1) / kThreads;
  float4 a[kRows][kQueries] = {};
  float ssq[kQueries] = {};
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int i = thread + r * kThreads;
    if (i >= kVectors) continue;
    for (int k = 0; k < j.n; ++k) {
      const float4 v = reinterpret_cast<const float4*>(j.st[k])[i];
#pragma unroll
      for (int q = 0; q < kQueries; ++q) {
        a[r][q].x += sc[q][k] * v.x;
        a[r][q].y += sc[q][k] * v.y;
        a[r][q].z += sc[q][k] * v.z;
        a[r][q].w += sc[q][k] * v.w;
      }
    }
#pragma unroll
    for (int q = 0; q < kQueries; ++q) {
      const float4 o = a[r][q];
      if constexpr (NormPossible)
        ssq[q] += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      else
        store(q, i, o);
    }
  }
  if constexpr (!NormPossible) return;
  const bool norm = j.nw[0] || j.nw[1] || j.nw[2];
  if (norm) {
#pragma unroll
    for (int q = 0; q < kQueries; ++q) {
      const float sum = wsum(ssq[q]);
      if (lane == 0) red[q][wave] = sum;
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < kQueries; ++q) {
    const float* nw = j.nw[q];
    float scale = 1.0f;
    if (nw) {
      float sum = 0.0f;
      for (int w = 0; w < kWaves; ++w)
        sum += red[q][w];
      scale = rsqrtf(sum * (1.0f / kChannels) + eps);
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int i = thread + r * kThreads;
      if (i >= kVectors) continue;
      float4 o = a[r][q];
      if (nw) {
        const float4 w = reinterpret_cast<const float4*>(nw)[i];
        o.x *= scale * w.x;
        o.y *= scale * w.y;
        o.z *= scale * w.z;
        o.w *= scale * w.w;
      }
      store(q, i, o);
    }
  }
}

struct NormP {
  NormJobs j;
};
__device__ __forceinline__ void rms_job(const NormJobs& j, int r, int tk,
                                        float eps, float* red /*[32]*/) {
  const float* x = j.x[r] + (size_t)tk * j.xs[r];
  const float* w = j.w[r];
  float* o = j.out[r] + (size_t)tk * j.os[r];
  // 256 threads (both launches): element i = threadIdx.x + 256 t, the
  // loads issued together, each thread's sum in t order
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t)
    v[t] = x[threadIdx.x + 256 * t];
#pragma unroll
  for (int t = 0; t < 9; ++t)
    ss = __fmaf_rn(v[t], v[t], ss);
  const float tot = block_sum(ss, red);
  const float inv = rsqrtf(tot * (1.0f / 2304.0f) + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int i = threadIdx.x + 256 * t;
    o[i] = v[t] * inv * (w ? w[i] : 1.0f);
  }
}
__global__ void __launch_bounds__(256) k_rms(NormJobs j, float eps) {
  __shared__ float red[32];
  rms_job(j, blockIdx.x, blockIdx.y, eps, red);
}

// Loop controller gate: g64[row] = down[row] . [x/rms(x); msg/rms(msg)]. One
// block per (row, stream).
__device__ __forceinline__ float4
ld4w(const void* base, size_t i4,
     bool h) {  // 4 weights starting at element 4*i4
  if (!h)
    return ((const float4*)base)[i4];
  // BF16 copies of BF16-exact F32 weights: widening is a shift, so the values
  // are the file's.
  const uint2 u = ((const uint2*)base)[i4];
  return make_float4(
      __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
template<bool H>
__global__ void __launch_bounds__(256) k_ctl_gate(CtlJobs j, float eps) {
  __shared__ float red[4][8];
  const int row = blockIdx.x, s = blockIdx.y, tk = blockIdx.z;
  const float4* x = (const float4*)(j.x[s] + (size_t)tk * j.xs[s]);
  const float4* m = (const float4*)(j.msg[s] + (size_t)tk * j.ms[s]);
  const size_t drow =
      (size_t)row * 1152;  // 4608 / 4 groups of four weights per row
  float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
  for (int i = threadIdx.x; i < 576; i += blockDim.x) {
    const float4 xv = x[i], mv = m[i], d0 = ld4w(j.down[s], drow + i, H),
                 d1 = ld4w(j.down[s], drow + 576 + i, H);
    sx += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    sm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
    dx += d0.x * xv.x + d0.y * xv.y + d0.z * xv.z + d0.w * xv.w;
    dm += d1.x * mv.x + d1.y * mv.y + d1.z * mv.z + d1.w * mv.w;
  }
  sx = wsum(sx);
  sm = wsum(sm);
  dx = wsum(dx);
  dm = wsum(dm);
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) {
    red[0][wid] = sx;
    red[1][wid] = sm;
    red[2][wid] = dx;
    red[3][wid] = dm;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < 8; ++w)
      for (int k = 0; k < 4; ++k)
        t[k] += red[k][w];
    j.g64[s][(size_t)tk * j.gs[s] + row] =
        t[2] * rsqrtf(t[0] * (1.0f / 2304.0f) + eps) +
        t[3] * rsqrtf(t[1] * (1.0f / 2304.0f) + eps);
  }
}
template<bool H>
__device__ __forceinline__ void ctl_apply_elem(const CtlJobs& j, int i, int s,
                                               int tk) {
  const float4* g = (const float4*)(j.g64[s] + (size_t)tk * j.gs[s]);
  float ga = 0.f, fo = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float4 gv = g[k], a = ld4w(j.gain[s], (size_t)i * 16 + k, H),
                 b = ld4w(j.forget[s], (size_t)i * 16 + k, H);
    ga += a.x * gv.x + a.y * gv.y + a.z * gv.z + a.w * gv.w;
    fo += b.x * gv.x + b.y * gv.y + b.z * gv.z + b.w * gv.w;
  }
  const float cv = j.x[s][(size_t)tk * j.xs[s] + i];
  j.out[s][(size_t)tk * j.os[s] + i] =
      cv - tanhf(fo) * cv + tanhf(ga) * j.msg[s][(size_t)tk * j.ms[s] + i];
}
template<bool H>
__global__ void __launch_bounds__(256) k_ctl_apply(CtlJobs j) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < 2304)
    ctl_apply_elem<H>(j, i, blockIdx.y, blockIdx.z);
}
// k_ctl_apply, then (last block of a stream and token) k_rms of norm job s.
template<bool H>
__global__ void __launch_bounds__(256)
    k_ctl_apply_rms(CtlJobs j, NormJobs nj, unsigned* cnt, float eps) {
  __shared__ float red[32];
  __shared__ unsigned last;
  const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, tk = blockIdx.z;
  if (i < 2304)
    ctl_apply_elem<H>(j, i, s, tk);
  __threadfence();
  __syncthreads();
  unsigned* c = cnt + (size_t)tk * 4 + s;
  if (threadIdx.x == 0)
    last = atomicAdd(c, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  if (threadIdx.x == 0)
    *c = 0;
  rms_job(nj, s, tk, eps, red);
}

// y[r] = W[r] . x for a few small matrices (K = 2304). One wave per row.
__device__ __forceinline__ float ld_w(const void* w, int type, size_t i) {
  if (type == 0)
    return ((const float*)w)[i];
  if (type == 1)
    return __half2float(((const __half*)w)[i]);
  return __uint_as_float((uint32_t)((const uint16_t*)w)[i] << 16);
}
__global__ void __launch_bounds__(256) k_tiny(TinyJobs j) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = blockIdx.x * 8 + wave;
  int m = 0;
  while (m < j.n && row >= j.rows[m]) {
    row -= j.rows[m];
    ++m;
  }
  if (m >= j.n)
    return;
  const void* W = j.w[m];
  const int ty = j.type[m];
  const float* x = j.x[m] + (size_t)blockIdx.y * j.xs[m];
  float s = 0.f;
  for (int i = lane; i < 2304; i += 32)
    s += ld_w(W, ty, (size_t)row * 2304 + i) * x[i];
  s = wsum(s);
  if (lane == 0)
    j.y[m][(size_t)blockIdx.y * j.ys[m] + row] = s;
}

namespace ia {
template<int Scale>
__device__ __forceinline__ unsigned EncodeDenseE4m3(std::uint16_t raw);
__device__ __forceinline__ unsigned DenseE4m3StorageByte(unsigned code);
}  // namespace ia

__device__ __forceinline__ unsigned char* FullKvRow(void* base, int pos) {
  return static_cast<unsigned char*>(base) + static_cast<std::size_t>(pos) * kFullKvE4m3RowBytes;
}

__device__ __forceinline__ std::uint16_t FullKvScaleBits(float maximum) {
  constexpr float kE4m3Max = 448.f;
  constexpr unsigned kFloatMantissaMask = (1u << 23) - 1;
  // ceil(log2(maximum / 448)) as a biased F32 exponent. Limit the
  // multiplier to the normal binary16 range before storing its bits.
  const unsigned exponent = (__float_as_uint(maximum / kE4m3Max) +
                             kFloatMantissaMask) >> 23;
  return static_cast<std::uint16_t>((max(113u, min(exponent, 142u)) - 112u) << 10);
}

__device__ __forceinline__ unsigned FullKvCode(float value, float inverse) {
  const auto bits = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(value * inverse));
  return ia::DenseE4m3StorageByte(ia::EncodeDenseE4m3<0>(bits));
}

__device__ __forceinline__ float FullKvWaveMax(float v) {
#pragma unroll
  for (int step = WS / 2; step > 0; step /= 2)
    v = fmaxf(v, __shfl_xor(v, step, WS));
  return v;
}

// K/V conv (+ conv-state update), K clip / V rms, KV write of kv head
// `kvh`, token `tk`, by a block of 128 threads.
template<bool PairReduce = false, bool Canonical = false>
__device__ __forceinline__ void kvprep_block(const KvPrepArgs& a, int kvh,
                                             int tk, float* red /*[32]*/) {
  const int d = threadIdx.x, c = kvh * 128 + d;
  const int pos = a.pos[tk];
  const SlotEntry* slot = a.slot + tk * a.slot_stride;
  const float* ak = a.k + (size_t)tk * a.ld;
  const float* av = a.v + (size_t)tk * a.ld;
  float* sk = slot->conv + (size_t)a.conv_off_k * 3 + (size_t)c * 3;
  float* sv = slot->conv + (size_t)a.conv_off_v * 3 + (size_t)c * 3;
  float kx[4] = {sk[0], sk[1], sk[2], ak[c]};
  float vx[4] = {sv[0], sv[1], sv[2], av[c]};
  if (a.cap) {
    const int j = a.ri ? a.ri[tk] : tk;
    for (int l = 1; l <= 3 && l <= j; ++l) {
      kx[3 - l] = a.k[(size_t)(tk - l) * a.ld + c];
      vx[3 - l] = a.v[(size_t)(tk - l) * a.ld + c];
    }
    if (j < 3)
      for (int l = j + 1; l <= 3; ++l) {
        kx[3 - l] = sk[3 - l + j];
        vx[3 - l] = sv[3 - l + j];
      }
    a.cap[((size_t)a.conv_off_k + c) * kVerifyRows + tk] = kx[3];
    a.cap[((size_t)a.conv_off_v + c) * kVerifyRows + tk] = vx[3];
  }
  float ky = 0.f, vy = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ky += a.wk[(size_t)c * 4 + i] * kx[i];
    vy += a.wv[(size_t)c * 4 + i] * vx[i];
  }
  if (a.dk) {
    const float* dk = a.dk + (size_t)tk * a.ldd;
    const float* dv = a.dv + (size_t)tk * a.ldd;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      ky += dk[kvh * 4 + lag] * kx[3 - lag];
      vy += dv[kvh * 4 + lag] * vx[3 - lag];
    }
  }
  if (!a.cap) {
    sk[0] = kx[1];
    sk[1] = kx[2];
    sk[2] = kx[3];
    sv[0] = vx[1];
    sv[1] = vx[2];
    sv[2] = vx[3];
  }
  const float kc = (kx[3] + ky) * a.scale, vc = (vx[3] + vy) * a.scale;
  float kss, vss;
  if constexpr (PairReduce) {
    constexpr int kKvPrepWaves = 128 / WS;
    const int wave = threadIdx.x / WS;
    const float kw = wsum(kc * kc), vw = wsum(vc * vc);
    if (threadIdx.x % WS == 0) {
      red[wave] = kw;
      red[kKvPrepWaves + wave] = vw;
    }
    // KとVは独立した領域へ書き、waveの加算順を維持して同期だけを共有する。
    __syncthreads();
    kss = 0.f;
    vss = 0.f;
#pragma unroll
    for (int w = 0; w < kKvPrepWaves; ++w) {
      kss += red[w];
      vss += red[kKvPrepWaves + w];
    }
  } else {
    kss = block_sum(kc * kc, red);
    vss = block_sum(vc * vc, red);
  }
  const float kf = fminf(1.0f, a.qk_thr / (sqrtf(kss) + 1e-6f));
  const float vf = rsqrtf(vss * (1.0f / 128.0f) + a.eps);
  const int cell = pos % slot->cap;
  if constexpr (Canonical) {
    constexpr int kWaves = kFullKvHeadChannels / WS;
    const float k = __half2float(__float2half(kc * kf));
    const float v = __half2float(__float2half(vc * vf));
    const float max_k = FullKvWaveMax(fabsf(k));
    const float max_v = FullKvWaveMax(fabsf(v));
    const int wave = d / WS;
    // RMS uses red[0..7]. Use disjoint storage while the wave sums are live.
    float* head_max = red + 2 * kWaves;
    if (d % WS == 0) {
      head_max[wave] = max_k;
      head_max[kWaves + wave] = max_v;
    }
    __syncthreads();
    float ak_max = 0.f, av_max = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      ak_max = fmaxf(ak_max, head_max[w]);
      av_max = fmaxf(av_max, head_max[kWaves + w]);
    }
    const auto ks = FullKvScaleBits(ak_max), vs = FullKvScaleBits(av_max);
    auto* kr = FullKvRow(slot->k, cell);
    auto* vr = FullKvRow(slot->v, cell);
    if (d == 0) {
      reinterpret_cast<std::uint16_t*>(kr + kFullKvPayloadBytes)[kvh] = ks;
      reinterpret_cast<std::uint16_t*>(vr + kFullKvPayloadBytes)[kvh] = vs;
    }
    kr[c] = FullKvCode(k, 1.f / static_cast<float>(__builtin_bit_cast(_Float16, ks)));
    vr[c] = FullKvCode(v, 1.f / static_cast<float>(__builtin_bit_cast(_Float16, vs)));
  } else {
    ((__half*)slot->k)[(size_t)cell * 1024 + c] = __float2half(kc * kf);
    ((__half*)slot->v)[(size_t)cell * 1024 + c] = __float2half(vc * vf);
  }
}
// One block per kv head.
template<bool PairReduce, bool Canonical = false>
__global__ void __launch_bounds__(128) k_kvprep(KvPrepArgs a) {
  __shared__ float red[32];
  kvprep_block<PairReduce, Canonical>(a, blockIdx.x, blockIdx.z, red);
}

// single-block counting sort of (token, slot) pairs by expert
__global__ void __launch_bounds__(1024)
    k_route_build(const int* ids, int P, int E, int* off, int* sorted) {
  __shared__ int cnt[256], cur[256];
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    cnt[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x)
    atomicAdd(&cnt[ids[p]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int run = 0;
    for (int e = 0; e < E; ++e) {
      off[e] = run;
      cur[e] = run;
      run += cnt[e];
    }
    off[E] = run;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x)
    sorted[atomicAdd(&cur[ids[p]], 1)] = p;
}

// ---------------- prefill: tiled SIMT kernels for the skinny F32/BF16 matrices
// ---------------- out[t][r] = sum_k W[r][k] * in[t][k] with the input read
// from up to two segments (x, msg), each RMS-normalised per token when `rms`.
struct GateP {
  const float* x;
  int ldx;
  const float* msg;
  int ldm;
  const void* W;
  int ldw;
  int k1, k2, rms;
  float* out;
  int ldo;
  int rows;  // valid output rows of the tile range (<= 64 per tile; 0 = all)
  const float* inv2 = nullptr;  // precomputed per-token msg inverse RMS
  const float* inv1 = nullptr;  // precomputed per-token x inverse RMS
  int half = 0;                 // 1: BF16 weights (exact F32 high 16 bits)
};
struct GateJobs {
  GateP j[3];
};

__device__ __forceinline__ float4 load_w4(const void* W, size_t off, int half) {
  if (!half)
    return *(const float4*)(static_cast<const float*>(W) + off);
  const uint2 u = *(const uint2*)(static_cast<const uint16_t*>(W) + off);
  return make_float4(__uint_as_float(u.x << 16),
                     __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16),
                     __uint_as_float(u.y & 0xFFFF0000u));
}

// Register-tiled: a block computes 64 tokens x 64 rows, each thread 4 x 4 of
// them (rows tr + 16i, tokens tt + 16j), accumulating k in ascending order.
__global__ void __launch_bounds__(256)
    k_gate_p64(GateJobs jobs, int T, float eps) {
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Wt[64][33];
  __shared__ float xs[64][33];
  __shared__ float inv[2][64];
  const int tid = threadIdx.x, t0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
  const int wave = tid / 32, lane = tid % 32;
  for (int q = 0; q < 8; ++q) {
    const int tk = wave * 8 + q;
    const int t = min(t0 + tk, T - 1);
    float s1 = 1.f, s2 = 1.f;
    if (p.rms) {
      float a = 0.f, b = 0.f;
      if (!p.inv1)
        for (int i = lane; i < p.k1; i += 32) {
          float v = p.x[(size_t)t * p.ldx + i];
          a += v * v;
        }
      if (!p.inv2)
        for (int i = lane; i < p.k2; i += 32) {
          float v = p.msg[(size_t)t * p.ldm + i];
          b += v * v;
        }
      a = wsum(a);
      b = wsum(b);
      s1 = p.inv1 ? p.inv1[t] : rsqrtf(a / p.k1 + eps);
      s2 = p.inv2 ? p.inv2[t] : p.k2 ? rsqrtf(b / p.k2 + eps) : 1.f;
    }
    if (lane == 0) {
      inv[0][tk] = s1;
      inv[1][tk] = s2;
    }
  }
  const int tr = tid & 15, tt = tid >> 4;
  float acc[4][4] = {};
  const int ktot = p.k1 + p.k2;
  for (int kc = 0; kc < ktot; kc += 32) {
    __syncthreads();
    for (int i = tid; i < 64 * 8; i += 256) {
      const int row = i >> 3, c4 = i & 7;
      const float4 v =
          load_w4(p.W, (size_t)(r0 + row) * p.ldw + kc + c4 * 4, p.half);
      Wt[row][c4 * 4] = v.x;
      Wt[row][c4 * 4 + 1] = v.y;
      Wt[row][c4 * 4 + 2] = v.z;
      Wt[row][c4 * 4 + 3] = v.w;
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    for (int i = tid; i < 64 * 8; i += 256) {
      const int tk = i >> 3, c4 = i & 7;
      const int t = min(t0 + tk, T - 1);
      const float4 v = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
      const float sc = inv[seg2 ? 1 : 0][tk];
      xs[tk][c4 * 4] = v.x * sc;
      xs[tk][c4 * 4 + 1] = v.y * sc;
      xs[tk][c4 * 4 + 2] = v.z * sc;
      xs[tk][c4 * 4 + 3] = v.w * sc;
    }
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float w[4], x[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w[i] = Wt[tr + 16 * i][k];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x[j] = xs[tt + 16 * j][k];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] += w[i] * x[j];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + tr + 16 * i;
    if (p.rows && r >= p.rows)
      continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = t0 + tt + 16 * j;
      if (t < T)
        p.out[(size_t)t * p.ldo + r] = acc[i][j];
    }
  }
}

// Same products as k_gate_p64 (every output accumulates k in ascending order
// with the same fused multiply-adds, inputs scaled by the same inverse RMS), so
// the results are identical. Faster: a thread keeps TT/16 tokens x RB/16 rows
// and reads each operand as a float4 along k from LDS (one read per four
// k-steps instead of four), the next 32-k chunk is fetched into registers
// while the current one is consumed from the other LDS buffer (one barrier per
// chunk).
template<int TT, int RB>
__global__ void __launch_bounds__(256)
    k_gate_v2(GateJobs jobs, int T, float eps) {
  constexpr int KC = 32, LS = KC + 4, NT = TT / 16, NR = RB / 16;
  // float4 loads per thread and chunk (XL = 1 with TT = 16: half the threads)
  constexpr int WL = RB * KC / 4 / 256,
                XL = TT * KC / 4 >= 256 ? TT * KC / 4 / 256 : 1;
  static_assert(WL >= 1, "tile too small");
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Ws[2][RB * LS];
  __shared__ float Xs[2][TT * LS];
  __shared__ float inv[2][TT];
  const int tid = threadIdx.x, t0 = blockIdx.x * TT, r0 = blockIdx.y * RB;
  const int wave = tid / 32, lane = tid % 32;
  {
    constexpr int TW = TT / 8;
    for (int q = 0; q < TW; ++q) {
      const int tk = wave * TW + q;
      const int t = min(t0 + tk, T - 1);
      float s1 = 1.f, s2 = 1.f;
      if (p.rms) {
        float a = 0.f, b = 0.f;
        if (!p.inv1) {
          const float* xr = p.x + (size_t)t * p.ldx;
          for (int i = lane; i < p.k1; i += 32) {
            const float v = xr[i];
            a += v * v;
          }
        }
        if (!p.inv2) {
          const float* mr = p.msg + (size_t)t * p.ldm;
          for (int i = lane; i < p.k2; i += 32) {
            const float v = mr[i];
            b += v * v;
          }
        }
        const float sa = wsum(a), sb = wsum(b);
        s1 = p.inv1 ? p.inv1[t] : rsqrtf(sa / p.k1 + eps);
        s2 = p.inv2 ? p.inv2[t] : p.k2 ? rsqrtf(sb / p.k2 + eps) : 1.f;
      }
      if (lane == 0) {
        inv[0][tk] = s1;
        inv[1][tk] = s2;
      }
    }
  }
  __syncthreads();
  const int ktot = p.k1 + p.k2, nc = ktot / KC;
  float4 wr[WL], xv[XL];
  auto gload = [&](int c) {
    const int kc = c * KC;
#pragma unroll
    for (int m = 0; m < WL; ++m) {
      const int i = tid + 256 * m, row = i >> 3, c4 = i & 7;
      wr[m] = load_w4(p.W, (size_t)(r0 + row) * p.ldw + kc + c4 * 4, p.half);
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
#pragma unroll
    for (int m = 0; m < XL; ++m) {
      const int i = tid + 256 * m, tk = i >> 3, c4 = i & 7;
      const int t = min(t0 + min(tk, TT - 1), T - 1);
      xv[m] = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
    }
  };
  auto sstore = [&](int c, int buf) {
    const bool seg2 = c * KC >= p.k1;
#pragma unroll
    for (int m = 0; m < WL; ++m) {
      const int i = tid + 256 * m, row = i >> 3, c4 = i & 7;
      *(float4*)&Ws[buf][row * LS + c4 * 4] = wr[m];
    }
#pragma unroll
    for (int m = 0; m < XL; ++m) {
      const int i = tid + 256 * m, tk = i >> 3, c4 = i & 7;
      if (tk >= TT)
        break;
      const float sc = inv[seg2 ? 1 : 0][tk];
      float4 v = xv[m];
      v.x = v.x * sc;
      v.y = v.y * sc;
      v.z = v.z * sc;
      v.w = v.w * sc;
      *(float4*)&Xs[buf][tk * LS + c4 * 4] = v;
    }
  };
  const int tr = tid & 15, tt = tid >> 4;
  float acc[NR][NT];
#pragma unroll
  for (int i = 0; i < NR; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      acc[i][j] = 0.f;
  gload(0);
  sstore(0, 0);
  __syncthreads();
  for (int c = 0; c < nc; ++c) {
    const int buf = c & 1;
    if (c + 1 < nc)
      gload(c + 1);
    const float* wb = Ws[buf];
    const float* xb = Xs[buf];
#pragma unroll 2
    for (int k4 = 0; k4 < KC; k4 += 4) {
      float4 w4[NR], x4[NT];
#pragma unroll
      for (int i = 0; i < NR; ++i)
        w4[i] = *(const float4*)&wb[(tr + 16 * i) * LS + k4];
#pragma unroll
      for (int j = 0; j < NT; ++j)
        x4[j] = *(const float4*)&xb[(tt + 16 * j) * LS + k4];
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].x * x4[j].x;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].y * x4[j].y;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].z * x4[j].z;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].w * x4[j].w;
    }
    if (c + 1 < nc)
      sstore(c + 1, buf ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int r = r0 + tr + 16 * i;
    if (p.rows && r >= p.rows)
      continue;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int t = t0 + tt + 16 * j;
      if (t < T)
        p.out[(size_t)t * p.ldo + r] = acc[i][j];
    }
  }
}

// Register-tiled over 64 tokens x 64 channels (each thread 4 x 4) in ascending
// k order (2 chunks of 32 k so LDS stays <= 28 KiB -> >= 2 blocks/CU; BF16
// weights stored as uint16 in LDS -> 18 KiB).
template<bool H>
struct CtlWType {
  using T = float;
};
template<>
struct CtlWType<true> {
  using T = uint16_t;
};

template<bool H>
__global__ void __launch_bounds__(256) k_ctl_apply_v4(CtlPJobs jobs, int T) {
  constexpr int LS = 36;
  const CtlPJob& p = jobs.j[blockIdx.z];
  using WT = typename CtlWType<H>::T;
  __shared__ __attribute__((aligned(16))) WT wg[64 * LS], wf[64 * LS];
  __shared__ __attribute__((aligned(16))) float gs[64 * LS];
  const int tid = threadIdx.x, t0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
  const int tr = tid & 15, tt = tid >> 4;
  float ga[4][4] = {}, fo[4][4] = {};
  for (int k0 = 0; k0 < 64; k0 += 32) {
    if (k0 > 0)
      __syncthreads();
    for (int i = tid; i < 64 * 8; i += 256) {
      const int row = i >> 3, c4 = i & 7;
      const size_t woff = (size_t)(c0 + row) * 64 + k0 + c4 * 4;
      if constexpr (H) {
        *(uint2*)&wg[row * LS + c4 * 4] =
            *(const uint2*)(static_cast<const uint16_t*>(p.gain) + woff);
        *(uint2*)&wf[row * LS + c4 * 4] =
            *(const uint2*)(static_cast<const uint16_t*>(p.forget) + woff);
      } else {
        *(float4*)&wg[row * LS + c4 * 4] =
            *(const float4*)(static_cast<const float*>(p.gain) + woff);
        *(float4*)&wf[row * LS + c4 * 4] =
            *(const float4*)(static_cast<const float*>(p.forget) + woff);
      }
      const int t = min(t0 + row, T - 1);
      *(float4*)&gs[row * LS + c4 * 4] =
          *(const float4*)(p.g64 + (size_t)t * 64 + k0 + c4 * 4);
    }
    __syncthreads();
#pragma unroll 2
    for (int k4 = 0; k4 < 32; k4 += 4) {
      float4 a[4], b[4], g[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (H) {
          const uint2 ug = *(const uint2*)&wg[(tr + 16 * i) * LS + k4];
          const uint2 uf = *(const uint2*)&wf[(tr + 16 * i) * LS + k4];
          a[i] = make_float4(__uint_as_float(ug.x << 16),
                             __uint_as_float(ug.x & 0xFFFF0000u),
                             __uint_as_float(ug.y << 16),
                             __uint_as_float(ug.y & 0xFFFF0000u));
          b[i] = make_float4(__uint_as_float(uf.x << 16),
                             __uint_as_float(uf.x & 0xFFFF0000u),
                             __uint_as_float(uf.y << 16),
                             __uint_as_float(uf.y & 0xFFFF0000u));
        } else {
          a[i] = *(const float4*)&wg[(tr + 16 * i) * LS + k4];
          b[i] = *(const float4*)&wf[(tr + 16 * i) * LS + k4];
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
        g[j] = *(const float4*)&gs[(tt + 16 * j) * LS + k4];
#define CTL_STEP(F)                                   \
  _Pragma("unroll") for (int i = 0; i < 4; ++i)       \
      _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
    ga[i][j] += a[i].F * g[j].F;                      \
    fo[i][j] += b[i].F * g[j].F;                      \
  }
      CTL_STEP(x)
      CTL_STEP(y)
      CTL_STEP(z)
      CTL_STEP(w)
#undef CTL_STEP
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t = t0 + tt + 16 * j;
    if (t >= T)
      continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + tr + 16 * i;
      const float cv = p.x[(size_t)t * p.ldx + c];
      const float mv = p.msg[(size_t)t * p.ldm + c];
      p.out[(size_t)t * 2304 + c] =
          cv - tanhf(fo[i][j]) * cv + tanhf(ga[i][j]) * mv;
    }
  }
}

// 行の位置を固定してレジスタ上で回し、可変添字によるscratchを避ける。
template<int R>
__device__ __forceinline__ void rotate_ctl_rows(float (&rows)[R][9]) {
#pragma unroll
  for (int m = 0; m < 9; ++m) {
    const float first = rows[0][m];
#pragma unroll
    for (int r = 1; r < R; ++r)
      rows[r - 1][m] = rows[r][m];
    rows[R - 1][m] = first;
  }
}

// k_ctl_apply_v4<true> followed by hip::RmsNorm of each controlled row, in
// one pass: a block takes R tokens of one job and all 2304 channels, thread
// tid the channels tid + 256 m (m = 0..8) as rmsnorm_k does. Each output
// accumulates k = 0..63 in ascending order with the same products, the row's
// squares are summed per thread in m order, then per wave and over the eight
// waves as rmsnorm_k sums them, so the values are identical. The un-normalised
// rows are not written.
template<int R, bool Compact = false>
__global__ void __launch_bounds__(256)
    k_ctl_apply_norm(CtlPJobs jobs, int T, float eps) {
  // The jobs of a token block are consecutive blocks (they share x rows).
  const CtlPJob& p = jobs.j[blockIdx.x % jobs.n];
  const int tid = threadIdx.x, t0 = (blockIdx.x / jobs.n) * R;
  const uint16_t* gw = static_cast<const uint16_t*>(p.gain4);
  const uint16_t* fw = static_cast<const uint16_t*>(p.forget4);
  __shared__ float red[R][8];
  float ga[R][9], fo[R][9];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < 9; ++m)
      ga[r][m] = fo[r][m] = 0.f;
  int tr[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    tr[r] = min(t0 + r, T - 1);
  for (int k4 = 0; k4 < 64; k4 += 4) {
    float4 g[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      g[r] = *(const float4*)(p.g64 + (size_t)tr[r] * 64 + k4);
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const size_t woff = ((size_t)(k4 >> 2) * 2304 + tid + 256 * m) * 4;
      const uint2 ug = *(const uint2*)(gw + woff);
      const uint2 uf = *(const uint2*)(fw + woff);
      const float4 a = make_float4(
          __uint_as_float(ug.x << 16), __uint_as_float(ug.x & 0xFFFF0000u),
          __uint_as_float(ug.y << 16), __uint_as_float(ug.y & 0xFFFF0000u));
      const float4 b = make_float4(
          __uint_as_float(uf.x << 16), __uint_as_float(uf.x & 0xFFFF0000u),
          __uint_as_float(uf.y << 16), __uint_as_float(uf.y & 0xFFFF0000u));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ga[r][m] = __fmaf_rn(a.x, g[r].x, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.x, g[r].x, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.y, g[r].y, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.y, g[r].y, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.z, g[r].z, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.z, g[r].z, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.w, g[r].w, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.w, g[r].w, fo[r][m]);
      }
    }
  }
  const int wave = tid >> 5, lane = tid & 31;
  const auto apply_row = [&](int r, int token, float (&gain)[9],
                             const float (&forget)[9]) {
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const int c = tid + 256 * m;
      const float cv = p.x[(size_t)token * p.ldx + c];
      const float mv = p.msg[(size_t)token * p.ldm + c];
      const float o = cv - tanhf(forget[m]) * cv + tanhf(gain[m]) * mv;
      gain[m] = o;
      ss = __fmaf_rn(o, o, ss);
    }
    ss = wsum(ss);
    if (lane == 0)
      red[r][wave] = ss;
  };
  if constexpr (Compact) {
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
      apply_row(r, min(t0 + r, T - 1), ga[0], fo[0]);
      rotate_ctl_rows(ga);
      rotate_ctl_rows(fo);
    }
  } else {
#pragma unroll
    for (int r = 0; r < R; ++r)
      apply_row(r, tr[r], ga[r], fo[r]);
  }
  __syncthreads();
  const auto store_row = [&](int r, const float (&gain)[9]) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      tot += red[r][i];
    const float inv = rsqrtf(tot / 2304.f + eps);
    float* orow = p.nout ? p.nout + (size_t)(t0 + r) * 2304 : nullptr;
    _Float16* hrow = static_cast<_Float16*>(p.nout16) + (size_t)(t0 + r) * 2304;
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const int c = tid + 256 * m;
      const float o = gain[m] * inv * p.nw[c];
      if (orow)
        orow[c] = o;
      hrow[c] = (_Float16)o;
    }
  };
  if constexpr (Compact) {
#pragma unroll 1
    for (int r = 0; r < R && t0 + r < T; ++r) {
      store_row(r, ga[0]);
      rotate_ctl_rows(ga);
    }
  } else {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (t0 + r >= T)
        break;
      store_row(r, ga[r]);
    }
  }
}

// sigmoid + biased top-8 + renormalise, one wave per token (router logits
// [T][128])
__global__ void __launch_bounds__(256)
    k_topk_p(const float* __restrict__ logit, const float* __restrict__ bias,
             int* __restrict__ ids, float* __restrict__ wts, int T,
             float rscale) {
  const int lane = threadIdx.x % 32, tok = blockIdx.x * 8 + threadIdx.x / 32;
  if (tok >= T)
    return;
  float sc[4], sel[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int i = lane + 32 * k;
    float l = logit[(size_t)tok * 128 + i];
    sc[k] = 1.f / (1.f + expf(-l));
    sel[k] = sc[k] + bias[i];
  }
  float ssum = 0.f;
  float myw[8];
  int myi[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    float bv = -1e30f;
    int bi = 0;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (sel[k] > bv) {
        bv = sel[k];
        bi = lane + 32 * k;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor(bv, o, 32);
      int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    float scv = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
      if (lane + 32 * k == bi) {
        scv = sc[k];
        sel[k] = -1e30f;
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      scv += __shfl_xor(scv, o, 32);
    myw[r] = scv;
    myi[r] = bi;
    ssum += scv;
  }
  if (lane < 8) {
    float w = 0.f;
    int id = 0;
#pragma unroll
    for (int r = 0; r < 8; r++)
      if (r == lane) {
        w = myw[r];
        id = myi[r];
      }
    ids[(size_t)tok * 8 + lane] = id;
    wts[(size_t)tok * 8 + lane] = w / (ssum + 1e-20f) * rscale;
  }
}

// ---------------- attention decode (lab/attn/attn_kernels.h, device-side
// position) ----------------
namespace ia {
constexpr int HD = 128, NH = 24, NKV = 8, RD = 16, WIN = 1024, CELL = NKV * HD;
typedef _Float16 h16;
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float tau_of(int pos, float floor_, float alpha) {
  float x = (float)(pos + 1) / floor_;
  return 1.0f + alpha * logf(fmaxf(1.0f, x));
}
__device__ __forceinline__ v16h cat16(uint4 a, uint4 b) {
  union {
    uint4 u[2];
    v16h v;
  } x;
  x.u[0] = a;
  x.u[1] = b;
  return x.v;
}
__device__ __forceinline__ v2h as_v2h(uint32_t u) {
  return __builtin_bit_cast(v2h, u);
}
__device__ __forceinline__ void cbar() {
  asm volatile("" ::: "memory");
}
__device__ __forceinline__ float2 h2_to_f2(uint32_t u) {
  v2h v = as_v2h(u);
  return make_float2((float)v[0], (float)v[1]);
}
__device__ __forceinline__ float bias_dot(const v2h* rp, const __half* bt,
                                          int d) {
  const uint4* bp = (const uint4*)(bt + (size_t)d * RD);
  uint4 b0 = bp[0], b1 = bp[1];
  float s = 0.f;
  s = __builtin_amdgcn_fdot2(rp[0], as_v2h(b0.x), s, false);
  s = __builtin_amdgcn_fdot2(rp[1], as_v2h(b0.y), s, false);
  s = __builtin_amdgcn_fdot2(rp[2], as_v2h(b0.z), s, false);
  s = __builtin_amdgcn_fdot2(rp[3], as_v2h(b0.w), s, false);
  s = __builtin_amdgcn_fdot2(rp[4], as_v2h(b1.x), s, false);
  s = __builtin_amdgcn_fdot2(rp[5], as_v2h(b1.y), s, false);
  s = __builtin_amdgcn_fdot2(rp[6], as_v2h(b1.z), s, false);
  s = __builtin_amdgcn_fdot2(rp[7], as_v2h(b1.w), s, false);
  return s;
}

// Split length of a global-attention decode row at position p: the engine's
// bucket for p alone (Impl::BucketCtx; chunk as DLayer sets it), so a row's
// arithmetic never depends on the other rows of its step. Window layers use
// the fixed chunk of the arguments.
__device__ __forceinline__ int row_chunk(int chunk, int swa, int p) {
  if (swa)
    return chunk;
  int b = 2048;
  while (b < p + 1)
    b *= 2;
  int c = min(max(b / 32, 128), 2048);
  return max(c, (b / 256 + 63) / 64 * 64);
}

// 同じバケット内の全候補で空になる末尾だけを省く。
// 生成側と縮約側の位置配列は同じ起動の先頭を指す。
__device__ __forceinline__ int live_verify_splits(const AttnArgs& a) {
  if (!a.skip_empty_splits)
    return a.nsplit;
  if (a.verify_live_splits)
    return a.verify_live_splits[a.nrows - 1];
  return min(a.nsplit, a.pos[a.nrows - 1] / a.chunk + 1);
}

constexpr int kSparseShareRows = 64;
constexpr int kSparseSharePairRows = 2;
constexpr int kSparseShareRankBits = 9;
constexpr int kSparseShareRankMask = (1 << kSparseShareRankBits) - 1;
constexpr int kSparseShareJobWords = 2;
constexpr int kSparseSharePairHeads = kSparseShareRows / kSparseSharePairRows * NKV;

// KのL2上限とVのRMS上限に合わせ、格納時にそれぞれ2^4・2^5を掛ける。
constexpr int kDenseE4m3KeyScale = 4, kDenseE4m3ValueScale = 5;
using v4h = _Float16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ std::size_t verify_v_tiled_offset(int row,
                                                            int channel) {
  return static_cast<std::size_t>(row / kVerifyVTileRows) *
             CELL * kVerifyVTileRows +
         channel * kVerifyVTileRows + row % kVerifyVTileRows;
}

template<int Scale>
__device__ __forceinline__ unsigned EncodeDenseE4m3(std::uint16_t raw) {
  constexpr int kBiasDelta = 15 - 7 - Scale;
  constexpr unsigned kMinNormal = (kBiasDelta + 1) << 10;
  constexpr unsigned kMaxFinite = 0x7e;
  const unsigned bits = raw & 0x7fff;
  const unsigned sign = (raw >> 8) & 0x80;
  if (bits < kMinNormal) {
    const float mag = static_cast<float>(
        __builtin_bit_cast(h16, static_cast<std::uint16_t>(bits)));
    // E4M3の非正規化数は 2^-9 刻み。8への丸めは最小正規化数である。
    return sign | static_cast<unsigned>(rintf(mag * (1 << (9 + Scale))));
  }
  const unsigned rounded = ((bits + 0x3f + ((bits >> 7) & 1)) >> 7) -
                           (kBiasDelta << 3);
  return sign | min(rounded, kMaxFinite);
}

template<int Scale>
__device__ __forceinline__ h16 DecodeDenseE4m3Reference(unsigned code) {
  constexpr int kBiasDelta = 15 - 7 - Scale;
  const unsigned magnitude = code & 0x7f;
  if (magnitude >= 8 || magnitude == 0) {
    const auto rebased = magnitude == 0 ? 0 : (magnitude << 7) + (kBiasDelta << 10);
    return __builtin_bit_cast(h16, static_cast<std::uint16_t>(rebased | ((code & 0x80) << 8)));
  }
  const float value = static_cast<float>(magnitude) * (1.f / (1 << (9 + Scale)));
  return static_cast<h16>((code & 0x80) ? -value : value);
}

__device__ __forceinline__ unsigned DenseE4m3StorageByte(unsigned code) {
  // FP16上位バイトの空きbit 6へ、仮数の最下位bitだけを移す。
  return (code & 0x80) | ((code & 0x7e) >> 1) | ((code & 1) << 6);
}

template<int Scale>
__device__ __forceinline__ uint2 DecodeDenseE4m3x4(unsigned packed) {
  // 4値が共有するシフトで仮数の最下位bitをFP16下位バイトへ移し、
  // 残りを上位バイトに置く。各half2の積で共通の指数差を戻す。
  const unsigned shifted = packed << 1;
  constexpr unsigned kHalfBits = 0xbf80bf80u;
  const unsigned lo =
      __builtin_amdgcn_perm(packed, shifted, 0x05010400u) & kHalfBits;
  const unsigned hi =
      __builtin_amdgcn_perm(packed, shifted, 0x07030602u) & kHalfBits;
  constexpr h16 kRebase = 1 << (15 - 7 - Scale);
  constexpr v2h rebase{kRebase, kRebase};
  return make_uint2(
      __builtin_bit_cast(unsigned, as_v2h(lo) * rebase),
      __builtin_bit_cast(unsigned, as_v2h(hi) * rebase));
}

template<int Scale, DenseKvFormat Mode>
__device__ __forceinline__ v16h DenseE4m3Load16(const void* base, std::size_t offset) {
  static_assert(Mode != DenseKvFormat::kOff);
  if constexpr (Mode == DenseKvFormat::kE4m3Reference) {
    const auto* p = reinterpret_cast<const uint4*>(static_cast<const h16*>(base) + offset);
    return cat16(p[0], p[1]);
  } else {
    const auto p = *reinterpret_cast<const uint4*>(
        static_cast<const unsigned char*>(base) + offset);
    const auto a = DecodeDenseE4m3x4<Scale>(p.x), b = DecodeDenseE4m3x4<Scale>(p.y);
    const auto c = DecodeDenseE4m3x4<Scale>(p.z), d = DecodeDenseE4m3x4<Scale>(p.w);
    return cat16(make_uint4(a.x, a.y, b.x, b.y), make_uint4(c.x, c.y, d.x, d.y));
  }
}

template<DenseKvFormat Mode>
__device__ __forceinline__ v4h DenseE4m3LoadValue4(const void* base,
                                                  std::size_t offset) {
  if constexpr (Mode == DenseKvFormat::kE4m3Reference) {
    return *reinterpret_cast<const v4h*>(static_cast<const h16*>(base) + offset);
  } else {
    const auto packed = *reinterpret_cast<const unsigned*>(
        static_cast<const unsigned char*>(base) + offset);
    return __builtin_bit_cast(v4h, DecodeDenseE4m3x4<kDenseE4m3ValueScale>(packed));
  }
}

__device__ __forceinline__ const unsigned char* ReadFullKvRow(const void* base, int pos) {
  return static_cast<const unsigned char*>(base) +
         static_cast<std::size_t>(pos) * kFullKvE4m3RowBytes;
}

__device__ __forceinline__ h16 ReadFullKvScale(const unsigned char* row, int kvh) {
  return __builtin_bit_cast(h16,
      reinterpret_cast<const std::uint16_t*>(row + kFullKvPayloadBytes)[kvh]);
}

__device__ __forceinline__ uint2 ReadFullKv4(unsigned word, h16 scale) {
  const auto v = DecodeDenseE4m3x4<0>(word);
  const v2h s{scale, scale};
  return make_uint2(__builtin_bit_cast(unsigned, as_v2h(v.x) * s),
                    __builtin_bit_cast(unsigned, as_v2h(v.y) * s));
}

__device__ __forceinline__ uint4 ReadFullKv8(const unsigned char* row, int kvh, int channel) {
  const auto words = *reinterpret_cast<const uint2*>(row + kvh * HD + channel);
  const h16 scale = ReadFullKvScale(row, kvh);
  const auto a = ReadFullKv4(words.x, scale), b = ReadFullKv4(words.y, scale);
  return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ v16h ReadFullKv16(const unsigned char* row,
                                            int kvh, int channel) {
  const auto words = *reinterpret_cast<const uint4*>(row + kvh * HD + channel);
  const h16 scale = ReadFullKvScale(row, kvh);
  const auto a = ReadFullKv4(words.x, scale), b = ReadFullKv4(words.y, scale);
  const auto c = ReadFullKv4(words.z, scale), d = ReadFullKv4(words.w, scale);
  return cat16(make_uint4(a.x, a.y, b.x, b.y), make_uint4(c.x, c.y, d.x, d.y));
}

__device__ __forceinline__ h16 ReadFullKv1(const unsigned char* row, int kvh, int channel) {
  const unsigned packed = row[kvh * HD + channel];
  const unsigned bits = ((packed & 0xbfu) << 8) | ((packed & 0x40u) << 1);
  const h16 value = __builtin_bit_cast(h16, static_cast<std::uint16_t>(bits));
  return (value * static_cast<h16>(256.f)) * ReadFullKvScale(row, kvh);
}

// 32チャネル分のE4M3をGPU向けに並べ、OCPのE8M0指数を行末にまとめる。
__device__ __forceinline__ const unsigned char* MxFp8Row(const void* base, int pos) {
  return static_cast<const unsigned char*>(base) +
         static_cast<std::size_t>(pos) * kDenseMxFp8RowBytes;
}

__device__ __forceinline__ h16 MxFp8Rebase(const unsigned char* row, int channel) {
  const unsigned exponent =
      row[kDenseMxFp8PayloadBytes + channel / kDenseMxFp8GroupChannels];
  // 4値を並べ替えた半精度ビット列には指数差 2^-8 が残る。
  // E8M0の倍率をこの指数差と合わせて1回の乗算で戻す。
  return static_cast<h16>(__uint_as_float((exponent + 8) << 23));
}

__device__ __forceinline__ uint2 ReadMxFp8x4(unsigned packed, h16 scale) {
  const unsigned shifted = packed << 1;
  constexpr unsigned kHalfBits = 0xbf80bf80u;
  const auto lo = __builtin_amdgcn_perm(packed, shifted, 0x05010400u) & kHalfBits;
  const auto hi = __builtin_amdgcn_perm(packed, shifted, 0x07030602u) & kHalfBits;
  const v2h factors{scale, scale};
  return make_uint2(__builtin_bit_cast(unsigned, as_v2h(lo) * factors),
                    __builtin_bit_cast(unsigned, as_v2h(hi) * factors));
}

__device__ __forceinline__ v16h ReadMxFp8x16(
    const void* base, int pos, int channel) {
  const auto* row = MxFp8Row(base, pos);
  const auto words = *reinterpret_cast<const uint4*>(row + channel);
  const h16 scale = MxFp8Rebase(row, channel);
  const auto a = ReadMxFp8x4(words.x, scale), b = ReadMxFp8x4(words.y, scale);
  const auto c = ReadMxFp8x4(words.z, scale), d = ReadMxFp8x4(words.w, scale);
  return cat16(make_uint4(a.x, a.y, b.x, b.y), make_uint4(c.x, c.y, d.x, d.y));
}

// P×Vは同じチャネルで異なるトークンを読む。VとE8M0はこの順で
// タイル化し、4位置のFP8を一度に展開する。
__device__ __forceinline__ std::size_t MxFp8ValueTile(int pos) {
  return static_cast<std::size_t>(pos / kVerifyVTileRows) *
         kDenseMxFp8RowBytes * kVerifyVTileRows + pos % kVerifyVTileRows;
}

__device__ __forceinline__ h16 MxFp8Exponent(unsigned exponent) {
  return static_cast<h16>(__uint_as_float((exponent + 8) << 23));
}

__device__ __forceinline__ v4h ReadMxFp8Value4(const void* base, int pos,
                                               int channel) {
  const auto* tile = static_cast<const unsigned char*>(base) + MxFp8ValueTile(pos);
  const auto data = *reinterpret_cast<const unsigned*>(tile + channel * kVerifyVTileRows);
  const auto scales = *reinterpret_cast<const unsigned*>(tile +
      (CELL + channel / kDenseMxFp8GroupChannels) * kVerifyVTileRows);
  const unsigned shifted = data << 1;
  constexpr unsigned kHalfBits = 0xbf80bf80u;
  const auto lo = __builtin_amdgcn_perm(data, shifted, 0x05010400u) & kHalfBits;
  const auto hi = __builtin_amdgcn_perm(data, shifted, 0x07030602u) & kHalfBits;
  const v2h slo{MxFp8Exponent(scales & 0xffu), MxFp8Exponent((scales >> 8) & 0xffu)};
  const v2h shi{MxFp8Exponent((scales >> 16) & 0xffu), MxFp8Exponent(scales >> 24)};
  return __builtin_bit_cast(v4h, make_uint2(
      __builtin_bit_cast(unsigned, as_v2h(lo) * slo),
      __builtin_bit_cast(unsigned, as_v2h(hi) * shi)));
}

__device__ __forceinline__ v16h ReadMxFp8Value16(
    const void* base, int pos, int channel) {
  const auto a = __builtin_bit_cast(uint2, ReadMxFp8Value4(base, pos, channel));
  const auto b = __builtin_bit_cast(uint2, ReadMxFp8Value4(base, pos + 4, channel));
  const auto c = __builtin_bit_cast(uint2, ReadMxFp8Value4(base, pos + 8, channel));
  const auto d = __builtin_bit_cast(uint2, ReadMxFp8Value4(base, pos + 12, channel));
  return cat16(make_uint4(a.x, a.y, b.x, b.y), make_uint4(c.x, c.y, d.x, d.y));
}

// 通常の末尾起動は、FP16で残す0番分割と量子化区間以降を同時に処理する。
__device__ __forceinline__ int DenseKvSplit(int block, int first_split) {
  return first_split >= 0 ? block + first_split
                          : block == 0 ? 0 : block - first_split - 1;
}

// FP16に丸めたqueryと履歴Kを対称量子化し、PVとsoftmaxにはFP32の
// スコアを渡す。Kは64チャネルずつ処理して次の入力を生かしたままにしない。
constexpr int kInt8QkKeyChannels = kDenseInt8KeyGroupChannels;
constexpr int kInt8QkFragment = 16;
constexpr int kInt8QkKeyGroups = HD / kInt8QkKeyChannels;
constexpr int kInt8QkKeyFragments = kInt8QkKeyChannels / kInt8QkFragment;
static_assert(CELL == kDenseInt8KvChannels);

__device__ __forceinline__ void StoreInt8QkQuery(
    uint32_t* dst, float* scale, int lane, __half2 lo, __half2 hi) {
  const float2 x = __half22float2(lo), y = __half22float2(hi);
  float absmax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)),
                      fmaxf(fabsf(y.x), fabsf(y.y)));
#pragma unroll
  for (int off = 16; off > 0; off /= 2)
    absmax = fmaxf(absmax, __shfl_xor(absmax, off, 32));
  const float inverse = absmax > 0.f ? 127.f / absmax : 0.f;
  dst[lane] = pack4(x.x * inverse, x.y * inverse,
                    y.x * inverse, y.y * inverse);
  if (lane == 0)
    *scale = absmax * (1.f / 127.f);
}

__device__ __forceinline__ v4i QuantizeInt8QkFragment(uint4 lo, uint4 hi,
                                                     float inverse) {
  const auto pack = [inverse](uint32_t a, uint32_t b) {
    const float2 x = h2_to_f2(a), y = h2_to_f2(b);
    return static_cast<int>(pack4(x.x * inverse, x.y * inverse,
                                  y.x * inverse, y.y * inverse));
  };
  return v4i{pack(lo.x, lo.y), pack(lo.z, lo.w),
             pack(hi.x, hi.y), pack(hi.z, hi.w)};
}

__device__ __forceinline__ v8f DenseInt8QkTile(const uint4* key,
                                             const v4i* query,
                                             float query_scale, int half) {
  constexpr int kKeyWords = kInt8QkKeyChannels / 8;
  v8f result{};
#pragma unroll
  for (int group = 0; group < kInt8QkKeyGroups; ++group) {
    uint4 raw[kKeyWords];
    v4u max_lo{}, max_hi{};
#pragma unroll
    for (int i = 0; i < kKeyWords; ++i) {
      raw[i] = key[group * kKeyWords + i];
      const v4u words = __builtin_bit_cast(v4u, raw[i]);
      max_lo = __builtin_elementwise_max(max_lo, words & 0x7fffu);
      max_hi = __builtin_elementwise_max(max_hi, (words >> 16) & 0x7fffu);
    }
    const v4u max_both = __builtin_elementwise_max(max_lo, max_hi);
    const auto bits = static_cast<uint16_t>(
        max(max(max_both[0], max_both[1]), max(max_both[2], max_both[3])));
    const float absmax = static_cast<float>(__builtin_bit_cast(h16, bits));
    const float inverse = absmax > 0.f ? 127.f / absmax : 0.f;
    const float key_scale = absmax * (1.f / 127.f);
    v8i acc{};
#pragma unroll
    for (int i = 0; i < kInt8QkKeyFragments; ++i) {
      const auto k = QuantizeInt8QkFragment(raw[2 * i], raw[2 * i + 1], inverse);
      acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, k, true, query[group * kInt8QkKeyFragments + i], acc, false);
    }
    // WMMAの出力行は偶数／奇数で分かれる。変換係数も同じKの行から取る。
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float scale = query_scale * __shfl(key_scale, 2 * i + half, 32);
      result[i] = fmaf(static_cast<float>(acc[i]), scale, result[i]);
    }
  }
  return result;
}

__device__ __forceinline__ v8f PackedInt8QkTile(const void* keys, int pos,
                                               int kvh, const v4i* query,
                                               float query_scale, int half) {
  const auto* row = static_cast<const unsigned char*>(keys) +
                    static_cast<std::size_t>(pos) * kDenseInt8KeyRowBytes;
  const auto* key = reinterpret_cast<const v4i*>(row + kvh * HD);
  const auto* scale = reinterpret_cast<const float*>(row + CELL) +
                      kvh * kInt8QkKeyGroups;
  v8f result{};
#pragma unroll
  for (int group = 0; group < kInt8QkKeyGroups; ++group) {
    const float ks = scale[group];
    v8i acc{};
#pragma unroll
    for (int i = 0; i < kInt8QkKeyFragments; ++i) {
      const int fragment = group * kInt8QkKeyFragments + i;
      acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
          true, key[fragment], true, query[fragment], acc, false);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float d = query_scale * __shfl(ks, 2 * i + half, 32);
      result[i] = fmaf(static_cast<float>(acc[i]), d, result[i]);
    }
  }
  return result;
}

// NQ = 1 (3 rows: the 3 q heads of one kv head)
template<int NW, bool Sparse = false, bool RowFast = false, bool LinearKv = false,
         bool Int8Qk = false, DenseKvFormat KvFormat = DenseKvFormat::kOff,
         bool DenseRemainder = false, bool Canonical = false>
__device__ __forceinline__ void attn_decode_body(const AttnArgs& a,
                                                 int block = -1, int first_split = 0) {
  static_assert(!Sparse || !LinearKv);
  static_assert(!Int8Qk || !Sparse);
  constexpr bool packed_int8 = KvFormat == DenseKvFormat::kInt8Key;
  constexpr bool use_mx = KvFormat == DenseKvFormat::kMxFp8;
  constexpr bool e4 = KvFormat != DenseKvFormat::kOff && !packed_int8 && !use_mx;
  constexpr bool e4_value = e4 && KvFormat != DenseKvFormat::kE4m3Key;
  constexpr bool far = e4 || packed_int8 || (use_mx && !Sparse);
  static_assert(!far || (LinearKv && !Sparse && Int8Qk == packed_int8));
  static_assert(!Sparse || (!e4 && !packed_int8));
  static_assert(!Canonical || (!far && !Sparse && !Int8Qk));
  constexpr int NR = 3;
  __shared__ __attribute__((aligned(16))) __half sQ[16][HD + 8];
  __shared__ __attribute__((aligned(16))) uint32_t sQi[16][HD / 4];
  __shared__ float sQiScale[16];
  __shared__ float sR[16][16];
  __shared__ __attribute__((aligned(16))) float sP[NW][16][16];
  __shared__ float sA[NW][16];
  __shared__ __attribute__((aligned(16))) float sO[NW][NR][HD];
  __shared__ float sM[NW][16], sL[NW][16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int kvh = RowFast ? blockIdx.z : blockIdx.x;
  const int tk = RowFast ? blockIdx.x : blockIdx.z;
  const int split = (far || DenseRemainder) ? DenseKvSplit(blockIdx.y, first_split)
                                        : blockIdx.y;
  const int p0 = a.pos[tk];
  const SlotEntry* slot = a.slot + tk * a.slot_stride;
  const float* aq_ = a.q + (size_t)tk * a.ldp;
  const float* ar_ = a.r + (size_t)tk * a.ldp;
  float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
  float* ws_m = a.ws_m + (size_t)tk * a.ws_tok;
  float* ws_l = a.ws_l + (size_t)tk * a.ws_tok;
  const __half* kc = (const __half*)slot->k;
  const __half* vc = (const __half*)slot->v;
  const auto packed_kv = (far || use_mx) ? *a.packed_kv : PackedVerifyKv{};
  const int cap = slot->cap;
  const int kb = a.swa ? max(0, p0 - (WIN - 1)) : 0;
  const int chunk = LinearKv ? a.chunk : row_chunk(a.chunk, a.swa, p0);
  const int lo = Sparse ? max(0, block) * kSparseKvBlock : kb + split * chunk;
  const int hi = far ? lo + chunk
      : Sparse ? (block < 0 ? 0 : min(lo + kSparseKvBlock, p0 + 1))
               : min(lo + chunk, p0 + 1);
  const __half* bt = (const __half*)a.bt;

  for (int r = w; r < 16; r += NW) {
    if (r < NR) {
      const int h = kvh * 3 + r;
      const float tau = a.swa ? 1.0f : tau_of(p0, a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x;
      x.y *= s.y;
      x.z *= s.z;
      x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau *
                 0.08838834764831845f;
      if constexpr (Int8Qk) {
        StoreInt8QkQuery(sQi[r], &sQiScale[r], lane,
                        __floats2half2_rn(x.x * sc, x.y * sc),
                        __floats2half2_rn(x.z * sc, x.w * sc));
      } else {
        __half2* qp = (__half2*)&sQ[r][lane * 4];
        qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
        qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      }
      float rv = 0.f;
      if (lane < RD)
        rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
      float rs = wsum(rv * rv);
      float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
      if (lane < RD)
        sR[r][lane] = rv * rf;
    } else {
      if constexpr (Int8Qk) {
        sQi[r][lane] = 0;
        if (lane == 0)
          sQiScale[r] = 0.f;
      } else {
        __half2* qp = (__half2*)&sQ[r][lane * 4];
        qp[0] = __floats2half2_rn(0.f, 0.f);
        qp[1] = __floats2half2_rn(0.f, 0.f);
      }
      if (lane < RD)
        sR[r][lane] = 0.f;
    }
  }
  __syncthreads();
  const int q16 = lane & 15, half = lane >> 4;
  v16h bq[8];
  v4i bqi[HD / kInt8QkFragment];
  float query_scale;
  if constexpr (Int8Qk) {
    query_scale = sQiScale[q16];
#pragma unroll
    for (int s = 0; s < HD / kInt8QkFragment; ++s)
      bqi[s] = reinterpret_cast<const v4i*>(sQi[q16])[s];
  } else {
#pragma unroll
    for (int s = 0; s < 8; s++)
      bq[s] = cat16(*(const uint4*)&sQ[q16][s * 16],
                    *(const uint4*)&sQ[q16][s * 16 + 8]);
  }
  v2h rp[8];
#pragma unroll
  for (int c = 0; c < 8; c++) {
    rp[c][0] = (h16)sR[q16][2 * c];
    rp[c][1] = (h16)sR[q16][2 * c + 1];
  }
  const int posq = (q16 < NR) ? p0 : -1;

  float m = -INFINITY, l = 0.f;
  float acc[NR][4];
#pragma unroll
  for (int r = 0; r < NR; r++)
    acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

  for (int jt = lo + w * 16; jt < hi; jt += NW * 16) {
    const int pk = far ? jt + q16 : min(jt + q16, hi - 1);
    const uint4* kp = Canonical ? nullptr :
        (const uint4*)(kc + (size_t)(LinearKv ? pk : pk % cap) * CELL + kvh * HD);
    uint4 kr[16];
    if constexpr (!Int8Qk && !e4 && !Canonical && !use_mx) {
#pragma unroll
      for (int u = 0; u < 16; u++)
        kr[u] = kp[u];
    }
    uint2 vr[16];
    if constexpr (!Int8Qk && !e4 && !Canonical && !use_mx) {
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const int pv = min(jt + k, hi - 1);
        vr[k] =
            *(const uint2*)(vc + (size_t)(LinearKv ? pv : pv % cap) * CELL +
                            kvh * HD + lane * 4);
      }
    }
    v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (packed_int8) {
      c = PackedInt8QkTile(packed_kv.key, pk, kvh, bqi, query_scale, half);
    } else if constexpr (Int8Qk) {
      c = DenseInt8QkTile(kp, bqi, query_scale, half);
    } else if constexpr (Canonical) {
      const auto* row = ReadFullKvRow(slot->k, pk);
#pragma unroll
      for (int s = 0; s < 8; ++s)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            ReadFullKv16(row, kvh, s * 16), bq[s], c);
    } else if constexpr (use_mx) {
#pragma unroll
      for (int s = 0; s < 8; ++s)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            ReadMxFp8x16(packed_kv.key, pk, kvh * HD + s * 16), bq[s], c);
    } else if constexpr (e4) {
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const auto off = static_cast<std::size_t>(pk) * CELL + kvh * HD + s * 16;
        const auto key = DenseE4m3Load16<kDenseE4m3KeyScale, KvFormat>(packed_kv.key, off);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(key, bq[s], c);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 8; s++)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(kr[2 * s], kr[2 * s + 1]), bq[s], c);
    }

    float sv[8], mx = -INFINITY;
    const bool needb = (posq >= 0) && (posq - (jt + 15) < WIN);
    const bool anyb = __any(needb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int pos = jt + 2 * i + half, d = posq - pos;
      const bool ok = far ? q16 < NR : (d >= 0) && (pos < hi) && (!a.swa || d < WIN);
      float s = c[i];
      if constexpr (!far)
        if (anyb && ok && d < WIN)
          s += bias_dot(rp, bt, d);
      sv[i] = ok ? s : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    float alpha = 1.f, ps = 0.f;
    if (mn != -INFINITY) {
      alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float p = __expf(sv[i] - mn);
        ps += p;
        sP[w][2 * i + half][q16] = p;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++)
        sP[w][2 * i + half][q16] = 0.f;
    }
    l = l * alpha + ps;
    m = mn;
    sA[w][q16] = alpha;
    cbar();
    float al[NR];
#pragma unroll
    for (int r = 0; r < NR; r++)
      al[r] = sA[w][r];
#pragma unroll
    for (int r = 0; r < NR; r++) {
      acc[r][0] *= al[r];
      acc[r][1] *= al[r];
      acc[r][2] *= al[r];
      acc[r][3] *= al[r];
    }
    const auto add_value = [&](int k, uint2 value) __attribute__((always_inline)) {
      float2 v01 = h2_to_f2(value.x), v23 = h2_to_f2(value.y);
      float p[NR];
      {
        float4 t4 = *(const float4*)&sP[w][k][0];
        p[0] = t4.x;
        p[1] = t4.y;
        p[2] = t4.z;
      }
#pragma unroll
      for (int r = 0; r < NR; r++) {
        acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
        acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
        acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
        acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
      }
    };
    if constexpr (e4_value || use_mx) {
      const int channel = kvh * HD + lane * 4;
#pragma unroll
      for (int k = 0; k < 16; k += 4) {
        const auto load_value = [&](int column) {
          if constexpr (use_mx)
            return ReadMxFp8Value4(packed_kv.tiled_value, jt + k, column);
          else
            return DenseE4m3LoadValue4<KvFormat>(
                packed_kv.tiled_value, verify_v_tiled_offset(jt + k, column));
        };
        const auto v0 = load_value(channel), v1 = load_value(channel + 1);
        const auto v2 = load_value(channel + 2), v3 = load_value(channel + 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const auto lo = __builtin_bit_cast(unsigned, v2h{v0[j], v1[j]});
          const auto hi_value = __builtin_bit_cast(unsigned, v2h{v2[j], v3[j]});
          add_value(k + j, make_uint2(lo, hi_value));
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 16; k++) {
        if constexpr (Canonical) {
          const int pv = min(jt + k, hi - 1);
          const auto* row = ReadFullKvRow(slot->v, pv);
          add_value(k, ReadFullKv4(
              reinterpret_cast<const unsigned*>(row + kvh * HD)[lane],
              ReadFullKvScale(row, kvh)));
        } else if constexpr (Int8Qk || e4) {
          const int pv = KvFormat == DenseKvFormat::kE4m3Key
              ? jt + k : min(jt + k, hi - 1);
          add_value(k, *(const uint2*)(vc + (size_t)(LinearKv ? pv : pv % cap) * CELL +
                                      kvh * HD + lane * 4));
        } else {
          add_value(k, vr[k]);
        }
      }
    }
    cbar();
  }
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
#pragma unroll
  for (int r = 0; r < NR; r++)
    *(float4*)&sO[w][r][lane * 4] =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  const size_t base = ((size_t)split * NKV + kvh) * 12;
  for (int idx = tid; idx < NR * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    ws_o[(base + r) * HD + dim] = o;
  }
  if (tid < NR) {
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    ws_m[base + tid] = M;
    ws_l[base + tid] = L;
  }
}

template<int NW, bool LinearKv = false, bool Int8Qk = false,
         DenseKvFormat KvFormat = DenseKvFormat::kOff, bool DenseRemainder = false,
         bool Canonical = false>
__global__ __launch_bounds__(NW * 32) void attn_decode(AttnArgs a, int first_split = 0) {
  attn_decode_body<NW, false, false, LinearKv, Int8Qk, KvFormat, DenseRemainder, Canonical>(
      a, -1, first_split);
}

// FP16と同じ指数形式のため、E5M2の復号は8ビット左シフトで済む。
__device__ __forceinline__ unsigned pack_verify_e5m2(unsigned fp16) {
  constexpr unsigned kSign = 0x80;
  constexpr unsigned kFp16Inf = 0x7c00;
  constexpr unsigned kE5m2Max = 0x7b;
  const unsigned bits = fp16 & 0x7fff;
  const unsigned sign = (fp16 >> 8) & kSign;
  if (bits >= kFp16Inf)
    return sign | (bits == kFp16Inf ? 0x7c : 0x7d);
  const unsigned rounded = (bits + 0x7f + ((bits >> 8) & 1)) >> 8;
  return sign | min(rounded, kE5m2Max);
}

__device__ __forceinline__ unsigned pack_verify_e5m2x4(uint2 raw) {
  return pack_verify_e5m2(raw.x & 0xffff) |
         (pack_verify_e5m2(raw.x >> 16) << 8) |
         (pack_verify_e5m2(raw.y & 0xffff) << 16) |
         (pack_verify_e5m2(raw.y >> 16) << 24);
}

// 1スレッドごとに4値を8バイトから4バイトへ変換する。
__global__ void pack_verify_kv(const SlotEntry* source,
                               const PackedVerifyKv* packed, int first,
                               int end) {
  constexpr int kValuesPerWord = 4;
  const std::size_t words_per_row = CELL / kValuesPerWord;
  const std::size_t offset = blockIdx.x * blockDim.x + threadIdx.x;
  if (offset >= static_cast<std::size_t>(end - first) * words_per_row)
    return;
  const auto i = static_cast<std::size_t>(first) * words_per_row + offset;
  const auto src = source[blockIdx.y];
  const auto dst = packed[blockIdx.y];
  if (dst.key)
    static_cast<unsigned*>(dst.key)[i] =
        pack_verify_e5m2x4(static_cast<const uint2*>(src.k)[i]);
  if (dst.value)
    static_cast<unsigned*>(dst.value)[i] =
        pack_verify_e5m2x4(static_cast<const uint2*>(src.v)[i]);
  if (dst.tiled_value) {
    const int row = static_cast<int>(i / words_per_row);
    const int channel = static_cast<int>(i % words_per_row) * kValuesPerWord;
    const auto raw = static_cast<const uint2*>(src.v)[i];
    auto* v = static_cast<std::uint16_t*>(dst.tiled_value);
    v[verify_v_tiled_offset(row, channel)] = raw.x & 0xffff;
    v[verify_v_tiled_offset(row, channel + 1)] = raw.x >> 16;
    v[verify_v_tiled_offset(row, channel + 2)] = raw.y & 0xffff;
    v[verify_v_tiled_offset(row, channel + 3)] = raw.y >> 16;
  }
}

template<DenseKvFormat Mode>
__global__ __launch_bounds__(HD) void pack_dense_kv_e4m3(
    const SlotEntry* source, const PackedVerifyKv* packed,
    DenseKvVisits visits, int first) {
  const int visit = visits.slot[blockIdx.z];
  const auto src = source[visit];
  const auto dst = packed[visit];
  const int channel = blockIdx.x * HD + threadIdx.x;
  const int start = first + blockIdx.y * kVerifyVTileRows;
  const auto* keys = static_cast<const std::uint16_t*>(src.k);
  const auto* values = static_cast<const std::uint16_t*>(src.v);
#pragma unroll
  for (int j0 = 0; j0 < kVerifyVTileRows; j0 += 4) {
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = start + j0 + j;
      const auto index = static_cast<std::size_t>(row) * CELL + channel;
      const auto key = EncodeDenseE4m3<kDenseE4m3KeyScale>(keys[index]);
      if constexpr (Mode == DenseKvFormat::kE4m3Reference) {
        const auto value = EncodeDenseE4m3<kDenseE4m3ValueScale>(values[index]);
        static_cast<h16*>(dst.key)[index] = DecodeDenseE4m3Reference<kDenseE4m3KeyScale>(key);
        static_cast<h16*>(dst.tiled_value)[verify_v_tiled_offset(row, channel)] =
            DecodeDenseE4m3Reference<kDenseE4m3ValueScale>(value);
      } else {
        static_cast<unsigned char*>(dst.key)[index] = DenseE4m3StorageByte(key);
        if constexpr (Mode == DenseKvFormat::kE4m3Packed) {
          const auto value = EncodeDenseE4m3<kDenseE4m3ValueScale>(values[index]);
          word |= DenseE4m3StorageByte(value) << (8 * j);
        }
      }
    }
    if constexpr (Mode == DenseKvFormat::kE4m3Packed) {
      const auto offset = verify_v_tiled_offset(start + j0, channel);
      *reinterpret_cast<unsigned*>(static_cast<unsigned char*>(dst.tiled_value) + offset) = word;
    }
  }
}

// 1 wave = 32チャネル。K/Vを同じスレッドで処理し、尺度だけ別にする。
template<bool AdjustExponent>
__global__ __launch_bounds__(NKV * WS) void pack_dense_mxfp8(
    const SlotEntry* source, const PackedVerifyKv* packed, DenseKvVisits visits,
    int first) {
  const int token = first + blockIdx.x, visit = visits.slot[blockIdx.y];
  const int lane = threadIdx.x % WS, head = threadIdx.x / WS;
  const auto pack = [&]<bool Tiled>(const void* src, void* dst) {
    const auto offset = static_cast<std::size_t>(token) * CELL + head * HD;
    const auto* values = reinterpret_cast<const h16*>(src) + offset;
    auto* row = static_cast<unsigned char*>(dst) + (Tiled ? MxFp8ValueTile(token)
        : static_cast<std::size_t>(token) * kDenseMxFp8RowBytes);
    constexpr int stride = Tiled ? kVerifyVTileRows : 1;
#pragma unroll
    for (int group = 0; group < HD / WS; ++group) {
      const int channel = group * WS + lane;
      const float value = static_cast<float>(values[channel]);
      const float maximum = FullKvWaveMax(fabsf(value));
      constexpr unsigned kMinFloatExponentForHalf = 103u;
      constexpr unsigned kMaxFloatExponentForHalf = 142u;
      constexpr unsigned kFloatMantissaMask = (1u << 23) - 1;
      constexpr unsigned kMantissaAt448 = 3u << 21;
      constexpr unsigned kElementMaxExponent = 8u;
      const unsigned bits = __float_as_uint(maximum);
      unsigned input_exponent = bits >> 23;
      if constexpr (AdjustExponent) {
        // E4M3の上限448を超える場合は尺度を倍にする。FP16での復号係数は有限に保つ。
        input_exponent += (bits & kFloatMantissaMask) > kMantissaAt448 &&
                          input_exponent < kMaxFloatExponentForHalf;
      }
      const unsigned exponent = max(kMinFloatExponentForHalf, input_exponent) -
                                kElementMaxExponent;
      const float inverse = __uint_as_float((254u - exponent) << 23);
      row[(head * HD + channel) * stride] = FullKvCode(value, inverse);
      if (lane == 0)
        row[(kDenseMxFp8PayloadBytes + head * (HD / WS) + group) * stride] = exponent;
    }
  };
  static_assert(WS == kDenseMxFp8GroupChannels && CELL == kDenseMxFp8PayloadBytes);
  pack.template operator()<false>(source[visit].k, packed[visit].key);
  pack.template operator()<true>(source[visit].v, packed[visit].tiled_value);
}

// 各waveが1ヘッドのKを読む。1スケールあたり2値/レーンを処理し、
// 直近用のFP16読出し経路と同じ128値を変換する。
__global__ __launch_bounds__(NKV * WS) void pack_dense_int8_key(
    const SlotEntry* source, const PackedVerifyKv* packed,
    DenseKvVisits visits, int first) {
  const int token = first + blockIdx.x;
  const int lane = threadIdx.x % WS, kvh = threadIdx.x / WS;
  const int visit = visits.slot[blockIdx.y];
  const auto* key = reinterpret_cast<const uint32_t*>(source[visit].k) +
                    (static_cast<std::size_t>(token) * CELL + kvh * HD) / 2;
  auto* row = static_cast<unsigned char*>(packed[visit].key) +
              static_cast<std::size_t>(token) * kDenseInt8KeyRowBytes;
  auto* dst = reinterpret_cast<uint16_t*>(row + kvh * HD);
  auto* scales = reinterpret_cast<float*>(row + CELL) + kvh * kInt8QkKeyGroups;
  static_assert(kInt8QkKeyChannels == 2 * WS);
#pragma unroll
  for (int group = 0; group < kInt8QkKeyGroups; ++group) {
    const int i = group * WS + lane;
    const float2 value = h2_to_f2(key[i]);
    float absmax = fmaxf(fabsf(value.x), fabsf(value.y));
#pragma unroll
    for (int off = WS / 2; off > 0; off /= 2)
      absmax = fmaxf(absmax, __shfl_xor(absmax, off, WS));
    const float inverse = absmax > 0.f ? 127.f / absmax : 0.f;
    dst[i] = static_cast<uint16_t>(pack4(value.x * inverse, value.y * inverse, 0.f, 0.f));
    if (lane == 0)
      scales[group] = absmax * (1.f / 127.f);
  }
}

__device__ __forceinline__ uint2 unpack_verify_e5m2x4(unsigned packed) {
  return make_uint2(((packed & 0xff) << 8) | ((packed & 0xff00) << 16),
                    ((packed & 0xff0000) >> 8) | (packed & 0xff000000));
}

__device__ __forceinline__ uint4 unpack_verify_e5m2x8(uint2 packed) {
  const auto lo = unpack_verify_e5m2x4(packed.x);
  const auto hi = unpack_verify_e5m2x4(packed.y);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

enum class VerifyHistoryRange { kWhole, kComplete, kRemainder };

template<int NW, int NB, bool LazyKv = false, bool PVWmma = false,
         bool ExperimentalLayout = false, bool HistoryPvFused = false,
         bool PackedKv = false, bool TiledV = false, bool WavePackP = false,
         int L2StripeSplits = 0, bool SparseShare = false, bool LinearKv = false,
         VerifyHistoryRange HistoryRange = VerifyHistoryRange::kWhole,
         bool Int8Qk = false, DenseKvFormat KvFormat = DenseKvFormat::kOff,
         bool DenseRemainder = false, bool GuardSparseShare = false,
         bool Canonical = false>
__global__ __launch_bounds__(NW * 32) void attn_decode_rows(
    AttnArgs a, const int* sparse_jobs = nullptr, int first_split = 0,
    const int* share_mask = nullptr) {
  constexpr int NR = 3 * NB;
  constexpr int kTileKeys = 16;
  constexpr bool packed_int8 = KvFormat == DenseKvFormat::kInt8Key;
  constexpr bool use_mx = KvFormat == DenseKvFormat::kMxFp8;
  constexpr bool e4 = KvFormat != DenseKvFormat::kOff && !packed_int8 && !use_mx;
  constexpr bool e4_value = e4 && KvFormat != DenseKvFormat::kE4m3Key;
  constexpr bool far = e4 || packed_int8 || use_mx;
  constexpr bool complete_history = HistoryRange == VerifyHistoryRange::kComplete || far;
  static_assert(!far || (LinearKv && HistoryPvFused && Int8Qk == packed_int8));
  static_assert(!WavePackP || PVWmma);
  static_assert(!TiledV || kTileKeys == kVerifyVTileRows);
  static_assert(!HistoryPvFused || (LazyKv && PVWmma && ExperimentalLayout));
  static_assert(!(PackedKv && TiledV));
  static_assert(!(PackedKv || TiledV) || (LazyKv && ExperimentalLayout));
  static_assert(!SparseShare || (NB == kSparseSharePairRows && LazyKv &&
                                 !PVWmma && !ExperimentalLayout));
  static_assert(!GuardSparseShare || SparseShare);
  static_assert(!LinearKv || (HistoryPvFused && !SparseShare && !PackedKv && !TiledV));
  static_assert(!Int8Qk || (HistoryPvFused && !SparseShare && !PackedKv && !TiledV));
  static_assert(HistoryRange == VerifyHistoryRange::kWhole ||
                (NB == 5 && HistoryPvFused && !SparseShare && !PackedKv && !TiledV &&
                 !WavePackP && L2StripeSplits == 0));
  static_assert(!complete_history || LinearKv);
  static_assert(!Canonical || (LazyKv && !SparseShare && !PackedKv && !TiledV &&
                                !Int8Qk && !far));
  int split = 0, kvh, g0;
  int physical_block = 0, ranks = 0;
  if constexpr (SparseShare) {
    const auto pair_head = static_cast<size_t>(blockIdx.z) * NKV + blockIdx.y;
    if constexpr (GuardSparseShare)
      if (share_mask[pair_head] == 0)
        return;
    const auto job = (pair_head * gridDim.x + blockIdx.x) * kSparseShareJobWords;
    ranks = sparse_jobs[job + 1];
    if (ranks == 0)
      return;
    physical_block = sparse_jobs[job];
    kvh = blockIdx.y;
    g0 = NB * blockIdx.z;
  } else if constexpr (L2StripeSplits > 0) {
    static_assert(NB == 5 && HistoryPvFused && !PackedKv && !TiledV);
    constexpr int kGroups = (64 + NB - 1) / NB;
    const unsigned head_split = blockIdx.x / kGroups;
    g0 = (blockIdx.x % kGroups) * NB;
    kvh = head_split / L2StripeSplits;
    // 分割番号は従来と同じ。候補組、帯内の分割、ヘッドの順で隣接起動する。
    split = blockIdx.y * L2StripeSplits + head_split % L2StripeSplits;
  } else {
    const int groups = (a.nrows + NB - 1) / NB;
    // 既存の2順とも、同じK/Vを読む候補組はx軸上で連続する。
    const bool split_major = ExperimentalLayout && a.kv_l2_order;
    g0 = (blockIdx.x % groups) * NB;
    kvh = split_major ? blockIdx.y : blockIdx.x / groups;
    split = split_major ? blockIdx.x / groups : blockIdx.y;
    if constexpr (far || DenseRemainder)
      split = DenseKvSplit(split, first_split);
    else if constexpr (HistoryRange == VerifyHistoryRange::kRemainder)
      split += first_split;
  }
  if (!SparseShare && !complete_history && a.skip_empty_splits &&
      split * a.chunk > a.pos[a.nrows - 1])
    return;
  const int nrow = SparseShare ? NB : min(NB, a.nrows - g0);
  const auto read_rank = [=](int row) {
    return SparseShare ? ((ranks >> (row * kSparseShareRankBits)) &
                          kSparseShareRankMask) - 1 : split;
  };
  a.q += (size_t)g0 * a.ldp;
  a.r += (size_t)g0 * a.ldp;
  a.pos += g0;
  a.ws_o += (size_t)g0 * a.ws_tok * 128;
  a.ws_m += (size_t)g0 * a.ws_tok;
  a.ws_l += (size_t)g0 * a.ws_tok;
  const int nr = 3 * nrow;
  __shared__ __attribute__((aligned(16))) __half sQ[16][HD + 8];
  __shared__ __attribute__((aligned(16))) uint32_t sQi[16][HD / 4];
  __shared__ float sQiScale[16];
  __shared__ float sR[16][16];
  __shared__ __attribute__((aligned(16))) float sP[WavePackP ? 1 : NW][WavePackP ? 1 : 16][WavePackP ? 1 : 16];
  __shared__ float sA[NW][16];
  __shared__ __attribute__((aligned(16))) float sO[NW][NR][HD];
  __shared__ float sM[NW][16], sL[NW][16];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int last_row = SparseShare && read_rank(NB - 1) < 0 ? 0 : nrow - 1;
  const int plast = a.pos[last_row];
  const SlotEntry* slot = a.slot;  // every row is the same session
  const __half* kc = (const __half*)slot->k;
  const __half* vc = (const __half*)slot->v;
  const auto packed = (PackedKv || TiledV || far) ? *a.packed_kv : PackedVerifyKv{};
  const int packed_end = (PackedKv || TiledV) ? *a.packed_kv_end : 0;
  const int cap = slot->cap;
  const int chunk = SparseShare ? kSparseKvBlock
      : LinearKv ? a.chunk : row_chunk(a.chunk, 0, a.pos[0]);
  const int lo = (SparseShare ? max(0, physical_block) : split) * chunk;
  const int hi = complete_history ? lo + chunk
      : SparseShare && physical_block < 0 ? 0 : min(lo + chunk, plast + 1);
  const __half* bt = (const __half*)a.bt;

  for (int r = w; r < 16; r += NW) {
    if (r < nr) {
      const int tk = r / 3, h = kvh * 3 + r % 3;
      const float* aq_ = a.q + (size_t)tk * a.ldp;
      const float* ar_ = a.r + (size_t)tk * a.ldp;
      const float tau = tau_of(a.pos[tk], a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x;
      x.y *= s.y;
      x.z *= s.z;
      x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau *
                 0.08838834764831845f;
      if constexpr (Int8Qk) {
        StoreInt8QkQuery(sQi[r], &sQiScale[r], lane,
                        __floats2half2_rn(x.x * sc, x.y * sc),
                        __floats2half2_rn(x.z * sc, x.w * sc));
      } else {
        __half2* qp = (__half2*)&sQ[r][lane * 4];
        qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
        qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      }
      if constexpr (!complete_history) {
        float rv = 0.f;
        if (lane < RD)
          rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
        float rs = wsum(rv * rv);
        float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
        if (lane < RD)
          sR[r][lane] = rv * rf;
      }
    } else {
      if constexpr (Int8Qk) {
        sQi[r][lane] = 0;
        if (lane == 0)
          sQiScale[r] = 0.f;
      } else {
        __half2* qp = (__half2*)&sQ[r][lane * 4];
        qp[0] = __floats2half2_rn(0.f, 0.f);
        qp[1] = __floats2half2_rn(0.f, 0.f);
      }
      if constexpr (!complete_history) {
        if (lane < RD)
          sR[r][lane] = 0.f;
      }
    }
  }
  __syncthreads();
  const int q16 = lane & 15, half = lane >> 4;
  v16h bq[8];
  v4i bqi[HD / kInt8QkFragment];
  float query_scale;
  if constexpr (Int8Qk) {
    query_scale = sQiScale[q16];
#pragma unroll
    for (int s = 0; s < HD / kInt8QkFragment; ++s)
      bqi[s] = reinterpret_cast<const v4i*>(sQi[q16])[s];
  } else {
#pragma unroll
    for (int s = 0; s < 8; s++)
      bq[s] = cat16(*(const uint4*)&sQ[q16][s * 16],
                    *(const uint4*)&sQ[q16][s * 16 + 8]);
  }
  v2h rp[8];
  if constexpr (!complete_history) {
#pragma unroll
    for (int c = 0; c < 8; c++) {
      rp[c][0] = (h16)sR[q16][2 * c];
      rp[c][1] = (h16)sR[q16][2 * c + 1];
    }
  }
  const int posq = (q16 < nr && (!SparseShare || read_rank(q16 / 3) >= 0))
                       ? a.pos[q16 / 3] : -1;

  float m = -INFINITY, l = 0.f;
  float acc[NR][4];
  v8f pv_acc[HD / 16];
  if constexpr (PVWmma) {
#pragma unroll
    for (int dt = 0; dt < HD / 16; dt++)
      pv_acc[dt] = v8f{};
  } else {
#pragma unroll
    for (int r = 0; r < NR; r++)
      acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  }

  const auto process_tile = [&](int jt, bool history_only) __attribute__((always_inline)) {
    const int pk = complete_history ? jt + q16 : min(jt + q16, hi - 1);
    const auto key_offset = static_cast<std::size_t>(LinearKv ? pk : pk % cap) *
                            CELL + kvh * HD;
    const uint4* kp = Canonical ? nullptr : (const uint4*)(kc + key_offset);
    const bool read_packed_key = PackedKv && packed.key &&
                                 pk >= kPackedVerifyKvKeep && pk < packed_end;
    uint4 kr[16];
    uint2 vr[16];
    if constexpr (!LazyKv) {
#pragma unroll
      for (int u = 0; u < 16; u++)
        kr[u] = kp[u];
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const int pv = min(jt + k, hi - 1);
        vr[k] =
            *(const uint2*)(vc + (size_t)(pv % cap) * CELL + kvh * HD + lane * 4);
      }
    }
    v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (packed_int8) {
      c = PackedInt8QkTile(packed.key, pk, kvh, bqi, query_scale, half);
    } else if constexpr (Int8Qk) {
      c = DenseInt8QkTile(kp, bqi, query_scale, half);
    } else {
#pragma unroll
      for (int s = 0; s < 8; s++) {
        // Kは行列積の直前、Vはsoftmax後に読み、同時に保持する量を抑える。
        const uint4* key = LazyKv ? kp : kr;
        v16h key_fragment;
        if constexpr (Canonical) {
          key_fragment = ReadFullKv16(ReadFullKvRow(slot->k, pk), kvh, s * 16);
        } else if constexpr (use_mx) {
          key_fragment = ReadMxFp8x16(packed.key, pk, kvh * HD + s * 16);
        } else if constexpr (e4) {
          key_fragment = DenseE4m3Load16<kDenseE4m3KeyScale, KvFormat>(
              packed.key, key_offset + s * 16);
        } else if (read_packed_key) {
          const auto* qk = reinterpret_cast<const uint2*>(
              static_cast<const unsigned char*>(packed.key) + key_offset);
          key_fragment = cat16(unpack_verify_e5m2x8(qk[2 * s]),
                               unpack_verify_e5m2x8(qk[2 * s + 1]));
        } else {
          key_fragment = cat16(key[2 * s], key[2 * s + 1]);
        }
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(key_fragment, bq[s], c);
      }
    }

    float sv[8], mx = -INFINITY;
    if (complete_history || history_only) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        sv[i] = q16 < nr ? c[i] : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
    } else {
      const bool needb = (posq >= 0) && (posq - (jt + 15) < WIN);
      const bool anyb = __any(needb);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pos = jt + 2 * i + half, d = posq - pos;
        const bool ok = (d >= 0) && (pos < hi);
        float s = c[i];
        if (anyb && ok && d < WIN)
          s += bias_dot(rp, bt, d);
        sv[i] = ok ? s : -INFINITY;
        mx = fmaxf(mx, sv[i]);
      }
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    const float mn = fmaxf(m, mx);
    float alpha = 1.f, ps = 0.f;
    v16h p;
    if constexpr (WavePackP) {
      const bool valid = mn != -INFINITY;
      if (valid)
        alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float p0 = valid ? __expf(sv[i] - mn) : 0.f;
        const float p1 = valid ? __expf(sv[i + 1] - mn) : 0.f;
        ps += p0;
        ps += p1;
        // 上下16レーンの同じqueryが偶数・奇数のキーを持つ。
        // 2つのFP16値を交換し、両側で元の時系列に並べる。
        const auto own = __builtin_bit_cast(
            uint32_t, v2h{static_cast<h16>(p0), static_cast<h16>(p1)});
        const auto other = __shfl_xor(own, 16, 32);
        const v2h even = as_v2h(half == 0 ? own : other);
        const v2h odd = as_v2h(half == 0 ? other : own);
        p[2 * i] = even[0];
        p[2 * i + 1] = odd[0];
        p[2 * i + 2] = even[1];
        p[2 * i + 3] = odd[1];
      }
    } else if (mn != -INFINITY) {
      alpha = __expf(m - mn);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float probability = __expf(sv[i] - mn);
        ps += probability;
        sP[w][2 * i + half][q16] = probability;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++)
        sP[w][2 * i + half][q16] = 0.f;
    }
    l = l * alpha + ps;
    m = mn;
    if constexpr (PVWmma) {
      // 分母はFP32のまま保ち、Vとの積に渡す確率だけFP16に丸める。
      if constexpr (!WavePackP) {
        // このbarrierは同一wave内のLDSアクセスの命令順を維持する。
        cbar();
#pragma unroll
        for (int k = 0; k < 16; k++)
          p[k] = static_cast<h16>(sP[w][k][q16]);
      }
#pragma unroll
      for (int dt = 0; dt < HD / 16; dt++) {
        v16h value;
        // 全注意の履歴分割始点とwaveの刻みはともに16位置に揃う。
        const bool use_tiled = TiledV && packed.tiled_value &&
                               jt + kVerifyVTileRows <= min(packed_end, hi);
        if constexpr (use_mx) {
          value = ReadMxFp8Value16(packed.tiled_value, jt, kvh * HD + dt * 16 + q16);
        } else if constexpr (e4_value) {
          value = DenseE4m3Load16<kDenseE4m3ValueScale, KvFormat>(
              packed.tiled_value, verify_v_tiled_offset(jt, kvh * HD + dt * 16 + q16));
        } else if (use_tiled) {
          const auto* tiled = static_cast<const std::uint16_t*>(packed.tiled_value);
          const auto* v = reinterpret_cast<const uint4*>(
              tiled + verify_v_tiled_offset(jt, kvh * HD + dt * 16 + q16));
          value = cat16(v[0], v[1]);
        } else {
#pragma unroll
          for (int k = 0; k < 16; k++) {
            const int pv = complete_history ? jt + k : min(jt + k, hi - 1);
            const auto index = static_cast<size_t>(LinearKv ? pv : pv % cap) *
                               CELL + kvh * HD + dt * 16 + q16;
            if constexpr (Canonical) {
              value[k] = ReadFullKv1(ReadFullKvRow(slot->v, pv), kvh, dt * 16 + q16);
            } else if (PackedKv && packed.value && pv >= kPackedVerifyKvKeep &&
                pv < packed_end) {
              const auto* v = static_cast<const unsigned char*>(packed.value);
              value[k] = __builtin_bit_cast(
                  h16, static_cast<std::uint16_t>(static_cast<unsigned>(v[index]) << 8));
            } else {
              value[k] = reinterpret_cast<const h16*>(vc)[index];
            }
          }
        }
        pv_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            value, p, pv_acc[dt] * alpha);
      }
    } else {
      sA[w][q16] = alpha;
      cbar();
      float al[NR];
#pragma unroll
      for (int r = 0; r < NR; r++)
        al[r] = sA[w][r];
#pragma unroll
      for (int r = 0; r < NR; r++) {
        acc[r][0] *= al[r];
        acc[r][1] *= al[r];
        acc[r][2] *= al[r];
        acc[r][3] *= al[r];
      }
#pragma unroll
      for (int k = 0; k < 16; k++) {
        uint2 value;
        if constexpr (LazyKv) {
          const int pv = min(jt + k, hi - 1);
          const auto offset = static_cast<std::size_t>(pv % cap) * CELL +
                              kvh * HD + lane * 4;
          if constexpr (Canonical) {
            const auto* row = ReadFullKvRow(slot->v, pv);
            value = ReadFullKv4(reinterpret_cast<const unsigned*>(row + kvh * HD)[lane],
                                ReadFullKvScale(row, kvh));
          } else if (TiledV && packed.tiled_value && pv < packed_end) {
            const auto* v = static_cast<const std::uint16_t*>(packed.tiled_value);
            const int channel = kvh * HD + lane * 4;
            const auto pair = [&](int col) {
              const auto lo = v[verify_v_tiled_offset(pv, col)];
              const auto hi = v[verify_v_tiled_offset(pv, col + 1)];
              return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
            };
            value = make_uint2(pair(channel), pair(channel + 2));
          } else if (PackedKv && packed.value && pv >= kPackedVerifyKvKeep &&
              pv < packed_end) {
            const auto* qv = reinterpret_cast<const unsigned*>(
                static_cast<const unsigned char*>(packed.value) + offset);
            value = unpack_verify_e5m2x4(*qv);
          } else {
            value = *(const uint2*)(vc + offset);
          }
        } else {
          value = vr[k];
        }
        float2 v01 = h2_to_f2(value.x), v23 = h2_to_f2(value.y);
        float p[(NR + 3) / 4 * 4];
#pragma unroll
        for (int r4 = 0; r4 < (NR + 3) / 4; r4++) {
          const float4 t4 = *(const float4*)&sP[w][k][4 * r4];
          p[4 * r4] = t4.x;
          p[4 * r4 + 1] = t4.y;
          p[4 * r4 + 2] = t4.z;
          p[4 * r4 + 3] = t4.w;
        }
#pragma unroll
        for (int r = 0; r < NR; r++) {
          acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
          acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
          acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
          acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
        }
      }
    }
    cbar();
  };
  // 判定に使う境界は先に求め、QK と PV の命令列を同じループで共有する。
  const int history_end = HistoryPvFused ? min(hi, a.pos[0] - WIN + 1) : 0;
  for (int jt = lo + w * kTileKeys; jt < hi; jt += NW * kTileKeys) {
    const bool history_only =
        HistoryPvFused ? jt + kTileKeys <= history_end
                       : ExperimentalLayout && a.attn_history_fast &&
                             jt + kTileKeys <= hi &&
                             a.pos[0] - (jt + kTileKeys - 1) >= WIN;
    process_tile(jt, history_only);
  }
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
  if constexpr (PVWmma) {
    if (q16 < nr) {
#pragma unroll
      for (int dt = 0; dt < HD / 16; dt++)
#pragma unroll
        for (int i = 0; i < 8; i++)
          sO[w][q16][dt * 16 + 2 * i + half] = pv_acc[dt][i];
    }
  } else {
#pragma unroll
    for (int r = 0; r < NR; r++)
      *(float4*)&sO[w][r][lane * 4] =
          make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  }
  __syncthreads();
  for (int idx = tid; idx < nr * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    const int row_split = read_rank(r / 3);
    if (SparseShare && row_split < 0)
      continue;
    const size_t base = ((size_t)row_split * NKV + kvh) * 12;
    float* ws_o = a.ws_o + (size_t)(r / 3) * a.ws_tok * 128;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    ws_o[(base + r % 3) * HD + dim] = o;
  }
  if (tid < nr && (!SparseShare || read_rank(tid / 3) >= 0)) {
    const size_t base = ((size_t)read_rank(tid / 3) * NKV + kvh) * 12;
    float* ws_m = a.ws_m + (size_t)(tid / 3) * a.ws_tok;
    float* ws_l = a.ws_l + (size_t)(tid / 3) * a.ws_tok;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    ws_m[base + tid % 3] = M;
    ws_l[base + tid % 3] = L;
  }
}

// 検証中の候補ごとに、従来と同じ WMMA スロットと累積順を保つ。
template<int NR>
struct DecodeRowGroup {
  v16h bq[8];
  v2h rp[8];
  int posq;
  float m, l;
  float acc[NR][4];
};

__device__ __forceinline__ AttnArgs DecodeGroupArgs(AttnArgs a, int g0) {
  a.q += (size_t)g0 * a.ldp;
  a.r += (size_t)g0 * a.ldp;
  a.pos += g0;
  a.ws_o += (size_t)g0 * a.ws_tok * 128;
  a.ws_m += (size_t)g0 * a.ws_tok;
  a.ws_l += (size_t)g0 * a.ws_tok;
  return a;
}

struct DecodeGroupQueryScratch {
  __attribute__((aligned(16))) __half sQ[16][HD + 8];
  float sR[16][16];
};

template<int NW>
struct DecodeGroupTileScratch {
  __attribute__((aligned(16))) float sP[NW][16][16];
  float sA[NW][16];
};

template<int NW, int NR>
struct DecodeGroupResultScratch {
  __attribute__((aligned(16))) float sO[NW][NR][HD];
  float sM[NW][16], sL[NW][16];
};

template<bool PadK, bool KOnly>
struct DecodeSharedKvTile {
  uint4 k[16][HD / 8 + PadK];
  uint4 v[KOnly ? 1 : 16][KOnly ? 1 : HD / 8];
};

template<int NW, int NR, bool PadK, bool KOnly>
union DecodePairedScratch {
  struct {
    DecodeGroupQueryScratch query[2];
    DecodeGroupTileScratch<NW> update[2];
    DecodeSharedKvTile<PadK, KOnly> tile[NW];
  } work;
  DecodeGroupResultScratch<NW, NR> result[2];
};

template<int NW, int NR, int StagedWaves, bool PadK, bool KOnly>
union DecodePairedDoubleScratch {
  DecodeGroupQueryScratch query[2];
  struct {
    DecodeGroupTileScratch<NW> update[2];
    DecodeSharedKvTile<PadK, KOnly> tile[2][StagedWaves];
  } work;
  DecodeGroupResultScratch<NW, NR> result[2];
};

template<int NW, bool KeepRelative = true, int NR>
__device__ __forceinline__ void PrepareDecodeGroup(
    const AttnArgs& a, int nr, int kvh, DecodeGroupQueryScratch& scratch,
    DecodeRowGroup<NR>& state) {
  auto& sQ = scratch.sQ;
  auto& sR = scratch.sR;
  const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) % NW;
  for (int r = w; r < 16; r += NW) {
    if (r < nr) {
      const int tk = r / 3, h = kvh * 3 + r % 3;
      const float* aq_ = a.q + (size_t)tk * a.ldp;
      const float* ar_ = a.r + (size_t)tk * a.ldp;
      const float tau = tau_of(a.pos[tk], a.tau_floor, a.tau_alpha);
      float4 x = ((const float4*)(aq_ + (size_t)h * HD))[lane];
      float4 s = ((const float4*)(a.qscale + h * HD))[lane];
      x.x *= s.x;
      x.y *= s.y;
      x.z *= s.z;
      x.w *= s.w;
      float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      float sc = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) * tau *
                 0.08838834764831845f;
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
      qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
      float rv = 0.f;
      if (lane < RD)
        rv = ar_[(size_t)h * RD + lane] * a.rclip[h * RD + lane];
      float rs = wsum(rv * rv);
      float rf = fminf(1.0f, a.r_thr / (sqrtf(rs) + 1e-6f)) * tau;
      if (lane < RD)
        sR[r][lane] = rv * rf;
    } else {
      __half2* qp = (__half2*)&sQ[r][lane * 4];
      qp[0] = __floats2half2_rn(0.f, 0.f);
      qp[1] = __floats2half2_rn(0.f, 0.f);
      if (lane < RD)
        sR[r][lane] = 0.f;
    }
  }
  __syncthreads();
  const int q16 = lane & 15;
  auto& bq = state.bq;
#pragma unroll
  for (int s = 0; s < 8; s++)
    bq[s] = cat16(*(const uint4*)&sQ[q16][s * 16],
                  *(const uint4*)&sQ[q16][s * 16 + 8]);
  if constexpr (KeepRelative) {
    auto& rp = state.rp;
#pragma unroll
    for (int c = 0; c < 8; c++) {
      rp[c][0] = (h16)sR[q16][2 * c];
      rp[c][1] = (h16)sR[q16][2 * c + 1];
    }
  }
  state.posq = (q16 < nr) ? a.pos[q16 / 3] : -1;

  state.m = -INFINITY;
  state.l = 0.f;
  auto& acc = state.acc;
#pragma unroll
  for (int r = 0; r < NR; r++)
    acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
}

// 先頭側の wave が全レーンでロードを分担し、KV の半精度ビット列をそのまま渡す。
template<bool PadK, bool KOnly>
__device__ __forceinline__ void StageDecodeKvTile(
    const SlotEntry& slot, int kvh, int jt, int hi,
    DecodeSharedKvTile<PadK, KOnly>& tile) {
  constexpr int kColumns = HD / 8;
  const int lane = threadIdx.x & 31;
  const auto* kc = (const __half*)slot.k;
  const auto* vc = (const __half*)slot.v;
#pragma unroll
  for (int i = lane; i < 16 * kColumns; i += 32) {
    const int row = i / kColumns, col = i % kColumns;
    const int pos = min(jt + row, hi - 1);
    const auto offset = (size_t)(pos % slot.cap) * CELL + kvh * HD;
    tile.k[row][col] = ((const uint4*)(kc + offset))[col];
    if constexpr (!KOnly)
      tile.v[row][col] = ((const uint4*)(vc + offset))[col];
  }
}

template<bool ExperimentalLayout, bool KeepRelative, int NW, int NR,
         bool PadK, bool KOnly>
__device__ __forceinline__ void UpdateDecodeGroup(
    DecodeRowGroup<NR>& state, const DecodeSharedKvTile<PadK, KOnly>& tile,
    const __half* bt, const SlotEntry& slot, int kvh, int jt, int hi,
    bool history, const DecodeGroupQueryScratch* query,
    DecodeGroupTileScratch<NW>& scratch) {
  const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) % NW;
  const int q16 = lane & 15, half = lane >> 4;
  const auto& bq = state.bq;
  const int posq = state.posq;
  auto& m = state.m;
  auto& l = state.l;
  auto& acc = state.acc;
  // 共有タイルの末尾は長い候補組の位置で切る。短い組は各ロードを
  // 自身の境界に丸め、従来のカーネルと同じパディングを読む。
  const int last = min(15, hi - jt - 1);
  const auto* kr = tile.k[min(q16, last)];
  auto& sP = scratch.sP;
  auto& sA = scratch.sA;
  v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const auto k = cat16(kr[2 * s], kr[2 * s + 1]);
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k, bq[s], c);
  }

  float sv[8], mx = -INFINITY;
  const bool needb = (!ExperimentalLayout || !history) &&
                     posq >= 0 && posq - (jt + 15) < WIN;
  const bool anyb = __any(needb);
  v2h relative[8];
  if constexpr (!KeepRelative) {
    // バイアス範囲でだけ読み、長いタイルループに相対位置Qを保持しない。
    if (anyb) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        relative[i][0] = (h16)query->sR[q16][2 * i];
        relative[i][1] = (h16)query->sR[q16][2 * i + 1];
      }
    }
  }
  const auto& rp = KeepRelative ? state.rp : relative;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int pos = jt + 2 * i + half, d = posq - pos;
    const bool ok = ExperimentalLayout && history ? posq >= 0
                                                   : (d >= 0 && pos < hi);
    float s = c[i];
    if (anyb && ok && d < WIN)
      s += bias_dot(rp, bt, d);
    sv[i] = ok ? s : -INFINITY;
    mx = fmaxf(mx, sv[i]);
  }
  mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
  const float mn = fmaxf(m, mx);
  float alpha = 1.f, ps = 0.f;
  if (mn != -INFINITY) {
    alpha = __expf(m - mn);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float p = __expf(sv[i] - mn);
      ps += p;
      sP[w][2 * i + half][q16] = p;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++)
      sP[w][2 * i + half][q16] = 0.f;
  }
  l = l * alpha + ps;
  m = mn;
  sA[w][q16] = alpha;
  cbar();
  float al[NR];
#pragma unroll
  for (int r = 0; r < NR; r++)
    al[r] = sA[w][r];
#pragma unroll
  for (int r = 0; r < NR; r++) {
    acc[r][0] *= al[r];
    acc[r][1] *= al[r];
    acc[r][2] *= al[r];
    acc[r][3] *= al[r];
  }
#pragma unroll
  for (int k = 0; k < 16; k++) {
    uint2 v;
    if constexpr (KOnly) {
      const auto* vc = (const __half*)slot.v;
      const int pos = jt + min(k, last);
      const auto offset = (size_t)(pos % slot.cap) * CELL + kvh * HD;
      v = ((const uint2*)(vc + offset))[lane];
    } else {
      v = ((const uint2*)tile.v[min(k, last)])[lane];
    }
    const float2 v01 = h2_to_f2(v.x), v23 = h2_to_f2(v.y);
    float p[(NR + 3) / 4 * 4];
#pragma unroll
    for (int r4 = 0; r4 < (NR + 3) / 4; r4++) {
      const float4 t4 = *(const float4*)&sP[w][k][4 * r4];
      p[4 * r4] = t4.x;
      p[4 * r4 + 1] = t4.y;
      p[4 * r4 + 2] = t4.z;
      p[4 * r4 + 3] = t4.w;
    }
#pragma unroll
    for (int r = 0; r < NR; r++) {
      acc[r][0] = fmaf(p[r], v01.x, acc[r][0]);
      acc[r][1] = fmaf(p[r], v01.y, acc[r][1]);
      acc[r][2] = fmaf(p[r], v23.x, acc[r][2]);
      acc[r][3] = fmaf(p[r], v23.y, acc[r][3]);
    }
  }
  cbar();
}

template<int NW, int NR>
__device__ __forceinline__ void StoreDecodeGroup(
    const AttnArgs& a, int nr, size_t base, const DecodeRowGroup<NR>& state,
    DecodeGroupResultScratch<NW, NR>& scratch) {
  const int tid = threadIdx.x % (NW * 32), lane = tid & 31, w = tid >> 5;
  const auto& acc = state.acc;
  const float m = state.m, l = state.l;
  auto& sO = scratch.sO;
  auto& sM = scratch.sM;
  auto& sL = scratch.sL;
  const float ltot = l + __shfl_xor(l, 16, 32);
  if (lane < 16) {
    sM[w][lane] = m;
    sL[w][lane] = ltot;
  }
#pragma unroll
  for (int r = 0; r < NR; r++)
    *(float4*)&sO[w][r][lane * 4] =
        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
  __syncthreads();
  for (int idx = tid; idx < nr * HD; idx += NW * 32) {
    const int r = idx / HD, dim = idx % HD;
    float* ws_o = a.ws_o + (size_t)(r / 3) * a.ws_tok * 128;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][r]);
    float o = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        o += __expf(sM[w2][r] - M) * sO[w2][r][dim];
    }
    ws_o[(base + r % 3) * HD + dim] = o;
  }
  if (tid < nr) {
    float* ws_m = a.ws_m + (size_t)(tid / 3) * a.ws_tok;
    float* ws_l = a.ws_l + (size_t)(tid / 3) * a.ws_tok;
    float M = -INFINITY;
#pragma unroll
    for (int w2 = 0; w2 < NW; w2++)
      M = fmaxf(M, sM[w2][tid]);
    float L = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w2 = 0; w2 < NW; w2++)
        L += __expf(sM[w2][tid] - M) * sL[w2][tid];
    }
    ws_m[base + tid % 3] = M;
    ws_l[base + tid % 3] = L;
  }
}

// 候補組ごとに4 waveで累積し、同じ範囲を読む隣接の組にKVだけをLDSで渡す。
template<int NW, int NB, bool PadK = false, bool KOnly = false,
         bool DoubleBuffer = false, bool ExperimentalLayout = false>
__global__ __launch_bounds__(2 * NW * 32) void attn_decode_rows_shared_kv(AttnArgs a) {
  constexpr int NR = 3 * NB;
  // K/V両方を扱う場合は、64KiBのLDSに収まる3タイル単位で交互に置く。
  constexpr int kStagedWaves = KOnly ? NW : NW - 1;
  using Scratch = std::conditional_t<
      DoubleBuffer, DecodePairedDoubleScratch<NW, NR, kStagedWaves, PadK, KOnly>,
      DecodePairedScratch<NW, NR, PadK, KOnly>>;
  static_assert(sizeof(Scratch) <= 65536);
  __shared__ Scratch scratch;
  const int groups = (a.nrows + NB - 1) / NB;
  const int blocks = (groups + 1) / 2;
  const int g0 = (blockIdx.x % blocks) * 2 * NB;
  const bool split_major = ExperimentalLayout && a.kv_l2_order;
  const int kvh = split_major ? blockIdx.y : blockIdx.x / blocks;
  const int split = split_major ? blockIdx.x / blocks : blockIdx.y;
  const int wave = threadIdx.x >> 5, group = wave / NW, w = wave % NW;
  const int start = g0 + group * NB;
  const int rows = max(0, min(NB, a.nrows - start));
  const size_t base = ((size_t)split * NKV + kvh) * 12;
  const SlotEntry& slot = *a.slot;
  const auto* bt = (const __half*)a.bt;
  const AttnArgs local = DecodeGroupArgs(a, rows > 0 ? start : g0);
  // VerifyN は文脈バケットの境界をまたがないため、組の split 開始位置は同じ。
  const int chunk = row_chunk(a.chunk, 0, a.pos[g0]);
  const int lo = split * chunk;
  const int end = lo + chunk;
  const int hi = rows > 0 ? min(end, a.pos[start + rows - 1] + 1) : lo;
  const int pair_last = min(a.nrows, g0 + 2 * NB) - 1;
  const int pair_hi = min(end, a.pos[pair_last] + 1);
  const int span = max(0, pair_hi - lo);
  const int rounds = (span + NW * 16 - 1) / (NW * 16);
  DecodeRowGroup<NR> state;
  if constexpr (DoubleBuffer) {
    PrepareDecodeGroup<NW>(local, 3 * rows, kvh, scratch.query[group], state);
    // Q/Rの読み込みが終わってから、同じLDSをタイル領域として使う。
    __syncthreads();
    const int tiles = (span + 15) / 16;
    if (group == 0 && w < min(kStagedWaves, tiles))
      StageDecodeKvTile(slot, kvh, lo + w * 16, pair_hi,
                        scratch.work.tile[0][w]);
    __syncthreads();
    for (int first = 0, current = 0; first < tiles;
         first += kStagedWaves, current ^= 1) {
      const int next = first + kStagedWaves;
      const int next_index = (w + NW - next % NW) % NW;
      if (group == 0 && next_index < kStagedWaves && next + next_index < tiles)
        StageDecodeKvTile(slot, kvh, lo + (next + next_index) * 16, pair_hi,
                          scratch.work.tile[current ^ 1][next_index]);
      const int index = (w + NW - first % NW) % NW;
      const int jt = lo + (first + index) * 16;
      if (index < kStagedWaves && jt < hi) {
        const bool history = ExperimentalLayout && a.attn_history_fast &&
                             jt + 16 <= hi && local.pos[0] - (jt + 15) >= WIN;
        UpdateDecodeGroup<ExperimentalLayout, true>(
            state, scratch.work.tile[current][index], bt, slot, kvh, jt, hi,
            history, nullptr, scratch.work.update[group]);
      }
      __syncthreads();
    }
  } else {
    constexpr bool kKeepRelative = !ExperimentalLayout;
    auto& query = scratch.work.query[group];
    PrepareDecodeGroup<NW, kKeepRelative>(local, 3 * rows, kvh, query, state);
    for (int round = 0; round < rounds; round++) {
      const int jt = lo + (round * NW + w) * 16;
      if (group == 0 && jt < pair_hi)
        StageDecodeKvTile(slot, kvh, jt, pair_hi, scratch.work.tile[w]);
      __syncthreads();
      if (jt < hi) {
        const bool history = ExperimentalLayout && a.attn_history_fast &&
                             jt + 16 <= hi && local.pos[0] - (jt + 15) >= WIN;
        UpdateDecodeGroup<ExperimentalLayout, kKeepRelative>(
            state, scratch.work.tile[w], bt, slot, kvh, jt, hi, history, &query,
            scratch.work.update[group]);
      }
      __syncthreads();
    }
    // 空のsplitでも、query の読出しと result の書込みを分離する。
    if (rounds == 0)
      __syncthreads();
  }
  StoreDecodeGroup(local, 3 * rows, base, state, scratch.result[group]);
}

// Combines the splits of head h, token tk (128 threads): the sink, the gate.
template<bool Grouped>
__device__ __forceinline__ void reduce_head(const AttnArgs& a, int h, int tk,
                                            float* sc /*[1024]*/,
                                            float* sred /*[4]*/) {
  const int kvh = h / 3, r = h % 3, dim = threadIdx.x;
  const int live_splits = Grouped ? live_verify_splits(a) : a.nsplit;
  const float* ws_o = a.ws_o + (size_t)tk * a.ws_tok * 128;
  const float* ws_m = a.ws_m + (size_t)tk * a.ws_tok;
  const float* ws_l = a.ws_l + (size_t)tk * a.ws_tok;
  const float sk = a.sink[tk * 24 + h];
  float mmax = sk;
  for (int s = dim; s < live_splits; s += 128) {
    sc[s] = ws_m[((size_t)s * NKV + kvh) * 12 + r];
    mmax = fmaxf(mmax, sc[s]);
  }
  mmax = fmaxf(mmax, __shfl_xor(mmax, 16, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 8, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 4, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 2, 32));
  mmax = fmaxf(mmax, __shfl_xor(mmax, 1, 32));
  if ((dim & 31) == 0)
    sred[dim >> 5] = mmax;
  __syncthreads();
  const float M = fmaxf(fmaxf(sred[0], sred[1]), fmaxf(sred[2], sred[3]));
  float zp = 0.f;
  for (int s = dim; s < live_splits; s += 128) {
    const float ms = sc[s];
    const float e = (ms == -INFINITY) ? 0.f : __expf(ms - M);
    sc[s] = e;
    zp +=
        e * ((ms == -INFINITY) ? 0.f : ws_l[((size_t)s * NKV + kvh) * 12 + r]);
  }
  zp = wsum(zp);
  __syncthreads();
  if ((dim & 31) == 0)
    sred[dim >> 5] = zp;
  __syncthreads();
  const float Z = __expf(sk - M) + sred[0] + sred[1] + sred[2] + sred[3];
  float o = 0.f;
#pragma unroll 8
  for (int s = 0; s < live_splits; s++)
    o += sc[s] * ws_o[(((size_t)s * NKV + kvh) * 12 + r) * HD + dim];
  // 省いた分割の +0 を最後に加え、分子の符号付きゼロも従来どおりにする。
  if constexpr (Grouped) {
    if (live_splits < a.nsplit)
      o += 0.f;
  }
  o /= Z;
  if (a.gate)
    o *= 1.0f /
         (1.0f + __expf(-a.gate[(size_t)tk * a.ldp + (size_t)h * HD + dim]));
  a.out[(size_t)tk * 3072 + (size_t)h * HD + dim] = o;
}
template<bool Grouped>
__global__ __launch_bounds__(128) void decode_reduce(AttnArgs a) {
  __shared__ float sc[1024];
  __shared__ float sred[4];
  reduce_head<Grouped>(a, blockIdx.x, blockIdx.z, sc, sred);
}

struct DecodePartitionResult {
  float max_score;
  float denominator;
  float numerator;
};

// 既存の履歴分割を再利用し、区間ごとに独立したsoftmax統計を求める。
template<bool ReuseWaveScratch>
__device__ __forceinline__ DecodePartitionResult reduce_decode_partition(
    const AttnArgs& a, int h, int tk, int dim, int begin, int end, float* scales,
    float* wave_max, float* wave_denominator) {
  const int lane = dim & 31, wave = dim >> 5;
  const int head = (h / 3) * 12 + h % 3;
  const size_t row_offset = static_cast<size_t>(tk) * a.ws_tok;
  float max_score = -INFINITY;
  for (int split = begin + dim; split < end; split += HD) {
    const float score = a.ws_m[row_offset + split * NKV * 12 + head];
    scales[split] = score;
    max_score = fmaxf(max_score, score);
  }
  for (int delta = 16; delta > 0; delta >>= 1)
    max_score = fmaxf(max_score, __shfl_xor(max_score, delta, 32));
  if (lane == 0)
    wave_max[wave] = max_score;
  __syncthreads();
  max_score = fmaxf(fmaxf(wave_max[0], wave_max[1]),
                    fmaxf(wave_max[2], wave_max[3]));
  float denominator = 0.f;
  for (int split = begin + dim; split < end; split += HD) {
    const float score = scales[split];
    const float weight = score == -INFINITY ? 0.f : __expf(score - max_score);
    scales[split] = weight;
    if (score != -INFINITY)
      denominator += weight * a.ws_l[row_offset + split * NKV * 12 + head];
  }
  denominator = wsum(denominator);
  if constexpr (ReuseWaveScratch)
    __syncthreads();
  if (lane == 0)
    wave_denominator[wave] = denominator;
  __syncthreads();
  denominator = wave_denominator[0] + wave_denominator[1] +
                wave_denominator[2] + wave_denominator[3];
  float numerator = 0.f;
  for (int split = begin; split < end; split++) {
    const size_t index = row_offset + split * NKV * 12 + head;
    numerator += scales[split] * a.ws_o[index * HD + dim];
  }
  // 次の区間へ進む前に全waveの共有領域読み出しを完了させる。
  if constexpr (ReuseWaveScratch)
    __syncthreads();
  return {max_score, denominator, numerator};
}

// 両区間の統計を統合し、sinkを一度だけ加えて出力する。
__device__ __forceinline__ void store_decode_partitions(
    const AttnArgs& a, int h, int tk, int dim,
    DecodePartitionResult history, DecodePartitionResult recent) {
  const float sink = a.sink[tk * NH + h];
  const float max_score = fmaxf(sink, fmaxf(history.max_score, recent.max_score));
  const float old_scale =
      history.max_score == -INFINITY ? 0.f : __expf(history.max_score - max_score);
  const float recent_scale =
      recent.max_score == -INFINITY ? 0.f : __expf(recent.max_score - max_score);
  const float denominator = __expf(sink - max_score) +
                            old_scale * history.denominator +
                            recent_scale * recent.denominator;
  float output = (old_scale * history.numerator + recent_scale * recent.numerator) /
                 denominator;
  if (a.gate)
    output *= 1.f / (1.f + __expf(-a.gate[static_cast<size_t>(tk) * a.ldp +
                                         h * HD + dim]));
  a.out[(static_cast<size_t>(tk) * NH + h) * HD + dim] = output;
}

// バイアス境界に交差する分割は直近側に含める。
template<bool InlinePartitions>
__global__ __launch_bounds__(InlinePartitions ? HD : 2 * HD)
void decode_reduce_history_split(AttnArgs a) {
  __shared__ float scales[1024];
  const int h = blockIdx.x, tk = blockIdx.z;
  const int pos = a.pos[tk];
  const int live_splits = live_verify_splits(a);
  const int history_end =
      min(live_splits, max(0, pos - WIN + 1) / row_chunk(a.chunk, a.swa, pos));
  if constexpr (InlinePartitions) {
    __shared__ float wave_sum[4];
    const int dim = threadIdx.x;
    const auto history = reduce_decode_partition<true>(
        a, h, tk, dim, 0, history_end, scales, wave_sum, wave_sum);
    auto recent = reduce_decode_partition<true>(
        a, h, tk, dim, history_end, live_splits, scales, wave_sum, wave_sum);
    if (live_splits < a.nsplit)
      recent.numerator += 0.f;
    store_decode_partitions(a, h, tk, dim, history, recent);
  } else {
    __shared__ float wave_max[2][4], wave_denominator[2][4];
    __shared__ float history_numerator[HD];
    __shared__ float history_max, history_denominator;
    const int partition = threadIdx.x / HD;
    const int dim = threadIdx.x % HD;
    const int begin = partition == 0 ? 0 : history_end;
    const int end = partition == 0 ? history_end : live_splits;
    // 128スレッドずつが独立した区間を担当し、各区間の加算順を保つ。
    auto part = reduce_decode_partition<false>(
        a, h, tk, dim, begin, end, scales, wave_max[partition],
        wave_denominator[partition]);
    if (partition == 1 && live_splits < a.nsplit)
      part.numerator += 0.f;
    if (partition == 0) {
      history_numerator[dim] = part.numerator;
      if (dim == 0) {
        history_max = part.max_score;
        history_denominator = part.denominator;
      }
    }
    __syncthreads();
    if (partition == 1)
      store_decode_partitions(
          a, h, tk, dim,
          {history_max, history_denominator, history_numerator[dim]}, part);
  }
}

// attn_decode of distinct sessions' rows with k_kvprep folded in: the block of
// the split holding the row's position first writes the kv head's K/V row.
// decode_reduce combines the splits in its own launch (24 heads x rows blocks
// in parallel; folded into the last split block it serialises the three heads
// of a kv head, 0.5% slower per token). Same arithmetic as the three launches.
template<int NW, bool LinearKv = false, bool Int8Qk = false,
         bool DenseRemainder = false, bool Canonical = false>
__global__ __launch_bounds__(NW * 32) void attn_decode_fused(AttnArgs a,
                                                             KvPrepArgs kv,
                                                             int first_split = 0) {
  __shared__ float red[32];
  const int kvh = blockIdx.x, tk = blockIdx.z;
  const int split = DenseRemainder ? DenseKvSplit(blockIdx.y, first_split)
                                : blockIdx.y;
  {
    const int p0 = a.pos[tk];
    const int kb = a.swa ? max(0, p0 - (WIN - 1)) : 0;
    const int chunk = LinearKv ? a.chunk : row_chunk(a.chunk, a.swa, p0);
    if ((p0 - kb) / chunk == split) {
      kvprep_block<false, Canonical>(kv, kvh, tk, red);
      __syncthreads();
    }
  }
  attn_decode_body<NW, false, false, LinearKv, Int8Qk, DenseKvFormat::kOff,
                   DenseRemainder, Canonical>(a, -1, first_split);
}

constexpr int kSparseKvPrefixBlocks = WIN / kSparseKvBlock;
static_assert(WIN == kSparseKvPinnedWindowRows);

// [block][kv head][min/max][channel]。元のFP16 Kをそのまま要約する。
template<bool Direct, int Rows = kSparseKvBlock>
__global__ void summarize_sparse_k(const SlotEntry* slot, const __half* direct,
                                   __half* summaries, int first_block) {
  const int block = first_block + blockIdx.y;
  const int dim = threadIdx.x, head = blockIdx.x;
  const auto* keys = Direct ? direct : static_cast<const __half*>(slot->k);
  float low = INFINITY;
  float high = -INFINITY;
  const int first = block * Rows;
  for (int i = 0; i < Rows; ++i) {
    const float value = __half2float(keys[static_cast<size_t>(first + i) * CELL +
                                         head * HD + dim]);
    low = fminf(low, value);
    high = fmaxf(high, value);
  }
  const size_t offset = (static_cast<size_t>(block) * NKV + head) * 2 * HD;
  summaries[offset + dim] = __float2half_rn(low);
  summaries[offset + HD + dim] = __float2half_rn(high);
}

// 直近WIN位置に触れるブロックは常に残す。相対位置バイアスを選択に使わずに済む。
__device__ __forceinline__ int sparse_recent_begin(int pos) {
  return max(kSparseKvPrefixBlocks, max(0, pos - (WIN - 1)) / kSparseKvBlock);
}

__device__ __forceinline__ bool SparseMandatoryBlock(const int* ranges, int block) {
  return (block >= ranges[0] && block < ranges[1]) ||
         (block >= ranges[2] && block < ranges[3]);
}

constexpr int kSparseQueryHeads = 3;
constexpr int kSparseSelectionMaxBlocks = 256;
constexpr int kSparseScoreWaves = 4;
using SparseQueries = float4[kSparseQueryHeads][WS];

struct SparseKvPreparedQuery {
  SparseQueries query;
  bool reuse;
};

struct SparseKvSelectionState {
  SparseQueries query;
  int map[kSparseSelectionMaxBlocks];
  int recent;
  int blocks;
  int4 mandatory;
  int position;
  float max_key;
  float gap;
  unsigned hits;
  unsigned searches;
  unsigned comparable;
  unsigned unchanged;
};

__device__ __forceinline__ float4 PrepareSparseQ(AttnArgs a, int row, int query,
                                                 int lane, int p0) {
  const auto query_row = static_cast<size_t>(query) * HD;
  const auto* query_data = a.q + static_cast<size_t>(row) * a.ldp + query_row;
  float4 q = reinterpret_cast<const float4*>(query_data)[lane];
  const float4 scale = reinterpret_cast<const float4*>(a.qscale + query_row)[lane];
  q.x *= scale.x;
  q.y *= scale.y;
  q.z *= scale.z;
  q.w *= scale.w;
  const float ss = wsum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  const float factor = fminf(1.0f, a.qk_thr / (sqrtf(ss) + 1e-6f)) *
                       tau_of(p0, a.tau_floor, a.tau_alpha) *
                       0.08838834764831845f;
  return {__half2float(__float2half_rn(q.x * factor)),
          __half2float(__float2half_rn(q.y * factor)),
          __half2float(__float2half_rn(q.z * factor)),
          __half2float(__float2half_rn(q.w * factor))};
}

__device__ __forceinline__ float SparseL1(float4 q) {
  return fabsf(q.x) + fabsf(q.y) + fabsf(q.z) + fabsf(q.w);
}

__device__ __forceinline__ int4 SparsePins(const int* pins) {
  return pins == nullptr ? int4{0, 0, 0, 0} : int4{pins[0], pins[1], pins[2], pins[3]};
}

__device__ __forceinline__ bool SameSparseCandidates(const SparseKvSelectionState& last,
                                                     int p0, int blocks, int recent,
                                                     int4 pins) {
  return last.position < p0 && last.blocks == blocks && last.recent == recent &&
         last.mandatory.x == pins.x && last.mandatory.y == pins.y &&
         last.mandatory.z == pins.z && last.mandatory.w == pins.w;
}

__global__ void prepare_sparse_selection(AttnArgs a, SparseKvPreparedQuery* prepared,
                                         SparseKvSelectionState* state,
                                         int budget, const int* mandatory) {
  const int head = blockIdx.x;
  const int p0 = a.pos[0], blocks = p0 / kSparseKvBlock + 1;
  if (blocks <= budget)
    return;
  const int lane = threadIdx.x % WS, query = threadIdx.x / WS;
  const float4 q = PrepareSparseQ(a, 0, head * kSparseQueryHeads + query, lane, p0);
  prepared[head].query[query][lane] = q;
  if (state == nullptr) {
    if (threadIdx.x == 0)
      prepared[head].reuse = false;
    return;
  }
  auto& last = state[head];
  const int recent = sparse_recent_begin(p0);
  const int4 pins = SparsePins(mandatory);
  const bool same_candidates =
      last.gap > 0.f && SameSparseCandidates(last, p0, blocks, recent, pins);
  float delta = INFINITY;
  if (same_candidates) {
    const float4 old = last.query[query][lane];
    const float drift = wsum(SparseL1({q.x - old.x, q.y - old.y, q.z - old.z, q.w - old.w}));
    const float l1 = wsum(SparseL1(q) + SparseL1(old));
    // FP16 Q/Kの積はFP32で表現できる。4段FMAと5段のwave加算の
    // 丸めを旧・新スコア双方に見込み、境界の同点は再採点する。
    constexpr float kScoreRoundingAllowance = 0x1p-17f;
    constexpr float kBoundRoundingAllowance = 1.f + 0x1p-15f;
    delta = (drift + l1 * kScoreRoundingAllowance) * last.max_key *
            kBoundRoundingAllowance;
  }
  __shared__ bool certified[kSparseQueryHeads];
  __shared__ bool hit;
  if (lane == 0)
    certified[query] = same_candidates && __float_as_uint(delta) < 0x7f800000u &&
                       2.f * delta < last.gap;
  __syncthreads();
  if (threadIdx.x == 0) {
    hit = certified[0] && certified[1] && certified[2];
    prepared[head].reuse = hit;
    if (hit)
      ++last.hits;
    else
      ++last.searches;
  }
  __syncthreads();
  if (!hit)
    last.query[query][lane] = q;
}

__device__ __forceinline__ float WaveSparseBoundMax(float value) {
#pragma unroll
  for (int shift = WS / 2; shift > 0; shift /= 2)
    value = fmaxf(value, __shfl_xor(value, shift, WS));
  return value;
}

__device__ __forceinline__ float DecodeSparseDot(float4 q, const __half* bound, int lane) {
  const float components[] = {q.x, q.y, q.z, q.w};
  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float rounded = components[i];
    const int dim = lane * 4 + i;
    dot = fmaf(rounded, __half2float(bound[dim + (rounded >= 0.0f ? HD : 0)]), dot);
  }
  return wsum(dot);
}

template<bool Mandatory, bool Reuse = false>
__global__ void score_sparse_k(AttnArgs a, const __half* summaries,
                               int* scores, int stride, int budget_blocks,
                               const int* mandatory_ranges,
                               const SparseKvPreparedQuery* prepared = nullptr,
                               float* key_bounds = nullptr) {
  const int head = blockIdx.x, block = blockIdx.y, row = blockIdx.z;
  const int p0 = a.pos[row];
  if (p0 / kSparseKvBlock + 1 <= budget_blocks ||
      block < kSparseKvPrefixBlocks || block >= sparse_recent_begin(p0))
    return;
  if constexpr (Mandatory) {
    if (SparseMandatoryBlock(mandatory_ranges, block))
      return;
  }
  if constexpr (Reuse)
    if (prepared[head].reuse)
      return;
  const int lane = threadIdx.x % WS, query = threadIdx.x / WS;
  const float4 q = Reuse ? prepared[head].query[query][lane]
                         : PrepareSparseQ(a, row, head * kSparseQueryHeads + query, lane, p0);
  const auto* bound = summaries + (static_cast<size_t>(block) * NKV + head) * 2 * HD;
  const float dot = DecodeSparseDot(q, bound, lane);
  if constexpr (Reuse) {
    if (query == 0) {
      float maximum = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        maximum = fmaxf(maximum, fabsf(__half2float(bound[4 * lane + i])));
        maximum = fmaxf(maximum, fabsf(__half2float(bound[HD + 4 * lane + i])));
      }
      maximum = WaveSparseBoundMax(maximum);
      if (lane == 0)
        key_bounds[head * stride + block] = maximum;
    }
  }
  __shared__ float bounds[3];
  if (lane == 0)
    bounds[threadIdx.x / 32] = dot;
  __syncthreads();
  if (threadIdx.x == 0)
    scores[(static_cast<size_t>(row) * NKV + head) * stride + block] =
        __float_as_int(fmaxf(bounds[0], fmaxf(bounds[1], bounds[2])));
}

template<bool Mandatory, bool Reuse>
__global__ void score_sparse_k_grouped(AttnArgs a, const __half* summaries, int* scores,
                                       int stride, int budget, const int* mandatory,
                                       const SparseKvPreparedQuery* prepared,
                                       float* key_bounds) {
  const int head = blockIdx.x, lane = threadIdx.x % WS;
  const int block = blockIdx.y * kSparseScoreWaves + threadIdx.x / WS;
  const int p0 = a.pos[0];
  if (p0 / kSparseKvBlock + 1 <= budget || block >= stride ||
      block < kSparseKvPrefixBlocks || block >= sparse_recent_begin(p0))
    return;
  if constexpr (Mandatory)
    if (SparseMandatoryBlock(mandatory, block))
      return;
  if constexpr (Reuse)
    if (prepared[head].reuse)
      return;
  const auto* bound = summaries + (static_cast<size_t>(block) * NKV + head) * 2 * HD;
  const auto load4 = [](const __half* source) {
    const auto* src = reinterpret_cast<const __half2*>(source);
    const float2 lo = __half22float2(src[0]), hi = __half22float2(src[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
  };
  const float4 lower = load4(bound + 4 * lane), upper = load4(bound + HD + 4 * lane);
  float dots[kSparseQueryHeads];
#pragma unroll
  for (int query = 0; query < kSparseQueryHeads; ++query) {
    const float4 q = prepared[head].query[query][lane];
    float dot = fmaf(q.x, q.x >= 0.f ? upper.x : lower.x, 0.f);
    dot = fmaf(q.y, q.y >= 0.f ? upper.y : lower.y, dot);
    dot = fmaf(q.z, q.z >= 0.f ? upper.z : lower.z, dot);
    dots[query] = wsum(fmaf(q.w, q.w >= 0.f ? upper.w : lower.w, dot));
  }
  if constexpr (Reuse) {
    const float maximum = WaveSparseBoundMax(
        fmaxf(fmaxf(fmaxf(fabsf(lower.x), fabsf(lower.y)),
                    fmaxf(fabsf(lower.z), fabsf(lower.w))),
              fmaxf(fmaxf(fabsf(upper.x), fabsf(upper.y)),
                    fmaxf(fabsf(upper.z), fabsf(upper.w)))));
    if (lane == 0)
      key_bounds[head * stride + block] = maximum;
  }
  if (lane == 0)
    scores[head * stride + block] =
        __float_as_int(fmaxf(dots[0], fmaxf(dots[1], dots[2])));
}

// 降順のスコアと、同点時に小さい位置を優先する整数キーに変換する。
__device__ __forceinline__ uint64_t sparse_sort_key(int encoded, int block) {
  const uint32_t bits = static_cast<uint32_t>(encoded);
  const uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | (0xffffffffu - block);
}

// Keep the original score and tie ordering while reserving bit 63 for pins.
constexpr uint32_t kSparseBlockRankMask = 0x7fffffffu;
__device__ __forceinline__ uint64_t SparseMandatorySortKey(int encoded, int block) {
  const uint32_t bits = static_cast<uint32_t>(encoded);
  const uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 31) | (kSparseBlockRankMask - block);
}

template<typename T, bool Ascending>
__device__ __forceinline__ void sort_sparse(T* values, int size) {
  const int tid = threadIdx.x;
  for (int span = 2; span <= size; span *= 2) {
    for (int step = span / 2; step > 0; step /= 2) {
      for (int i = tid; i < size / 2; i += blockDim.x) {
        const int left = (i / step) * (step * 2) + i % step;
        const int right = left + step;
        const T x = values[left], y = values[right];
        const bool ascending = Ascending != ((left & span) != 0);
        values[left] = (ascending == (x < y)) ? x : y;
        values[right] = (ascending == (x < y)) ? y : x;
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ float SparseScoreFromKey(uint64_t key, bool mandatory) {
  const uint32_t ordered = static_cast<uint32_t>(key >> (mandatory ? 31 : 32));
  return __uint_as_float(ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu));
}

__device__ void SaveSparseSelection(SparseKvSelectionState& state, int p0, int blocks,
                                   int recent, int4 mandatory, float max_key,
                                   float lowest_kept, float highest_omitted) {
  state.position = p0;
  state.blocks = blocks;
  state.recent = recent;
  state.mandatory = mandatory;
  state.max_key = max_key;
  const float gap = lowest_kept - highest_omitted;
  // 正の有限な点差だけを記録し、比較で下向きに余裕を取る。
  state.gap = gap > 0.f && __float_as_uint(gap) < 0x7f800000u ?
                  gap * (1.f - 0x1p-20f) : 0.f;
}

template<int MaxSelected, bool Mandatory, bool Reuse = false>
__global__ void select_sparse_k(AttnArgs a, int* scratch, int stride,
                                int budget_blocks, int sort_size,
                                const int* mandatory_ranges,
                                const SparseKvPreparedQuery* prepared = nullptr,
                                SparseKvSelectionState* state = nullptr,
                                const float* key_bounds = nullptr,
                                bool diagnostics = false) {
  extern __shared__ uint64_t ranking[];
  __shared__ int selected[MaxSelected];
  const int tid = threadIdx.x;
  const int row = blockIdx.z;
  auto* map = scratch + (static_cast<size_t>(row) * NKV + blockIdx.x) * stride;
  const int p0 = a.pos[row], blocks = p0 / kSparseKvBlock + 1;
  if (blocks <= budget_blocks) {
    if (tid < budget_blocks)
      map[tid] = tid < blocks ? tid : -1;
    return;
  }
  if constexpr (Reuse) {
    if (prepared[blockIdx.x].reuse) {
      if (tid < budget_blocks)
        map[tid] = state[blockIdx.x].map[tid];
      return;
    }
  }

  const int recent = sparse_recent_begin(p0);
  float maximum = 0.f;
  for (int i = tid; i < sort_size; i += blockDim.x) {
    uint64_t key = 0;
    if (i >= kSparseKvPrefixBlocks && i < recent) {
      if constexpr (Mandatory) {
        key = SparseMandatoryBlock(mandatory_ranges, i)
                  ? (uint64_t{1} << 63) | (kSparseBlockRankMask - i)
                  : SparseMandatorySortKey(map[i], i);
      } else {
        key = sparse_sort_key(map[i], i);
      }
      if constexpr (Reuse)
        if (!Mandatory || !SparseMandatoryBlock(mandatory_ranges, i))
          maximum = fmaxf(maximum, key_bounds[blockIdx.x * stride + i]);
    }
    ranking[i] = key;
  }
  __syncthreads();
  sort_sparse<uint64_t, false>(ranking, sort_size);
  const int tail = blocks - recent;
  if (tid < budget_blocks) {
    if (tid < kSparseKvPrefixBlocks)
      selected[tid] = tid;
    else if (tid >= budget_blocks - tail)
      selected[tid] = blocks - budget_blocks + tid;
    else {
      constexpr uint32_t rank_mask = Mandatory ? kSparseBlockRankMask : 0xffffffffu;
      const auto rank = static_cast<uint32_t>(ranking[tid - kSparseKvPrefixBlocks]);
      selected[tid] = static_cast<int>(rank_mask - (rank & rank_mask));
    }
  }
  __syncthreads();
  // 位置順でK/Vを読み、同点の場合も同じ分割順で縮約する。
  sort_sparse<int, true>(selected, budget_blocks);
  bool changed = false;
  if (tid < budget_blocks) {
    map[tid] = selected[tid];
    if constexpr (Reuse) {
      if (diagnostics)
        changed = state[blockIdx.x].map[tid] != selected[tid];
      state[blockIdx.x].map[tid] = selected[tid];
    }
  }
  if constexpr (Reuse) {
    __shared__ float waves[MaxSelected / WS];
    __shared__ bool wave_changes[MaxSelected / WS];
    maximum = WaveSparseBoundMax(maximum);
    if (tid % WS == 0)
      waves[tid / WS] = maximum;
    if (diagnostics) {
      const bool changed_in_wave = __ballot(changed) != 0;
      if (tid % WS == 0)
        wave_changes[tid / WS] = changed_in_wave;
    }
    __syncthreads();
    if (tid == 0) {
      const auto pins = SparsePins(mandatory_ranges);
      auto& previous = state[blockIdx.x];
      if (diagnostics && SameSparseCandidates(previous, p0, blocks, recent, pins)) {
        bool changed_in_head = false;
        for (int wave = 0; wave < MaxSelected / WS; ++wave)
          changed_in_head |= wave_changes[wave];
        ++previous.comparable;
        previous.unchanged += !changed_in_head;
      }
      for (int wave = 1; wave < MaxSelected / WS; ++wave)
        maximum = fmaxf(maximum, waves[wave]);
      const int rank = budget_blocks - (blocks - recent) - kSparseKvPrefixBlocks - 1;
      float kept = -INFINITY, omitted = INFINITY;
      if (rank >= 0 && rank + 1 < recent - kSparseKvPrefixBlocks &&
          (!Mandatory || (ranking[rank] >> 63) == 0)) {
        kept = SparseScoreFromKey(ranking[rank], Mandatory);
        omitted = SparseScoreFromKey(ranking[rank + 1], Mandatory);
      }
      SaveSparseSelection(previous, p0, blocks, recent, pins, maximum, kept, omitted);
    }
  }
}

constexpr int kSparseRadixBits = 4;
constexpr int kSparseRadixBins = 1 << kSparseRadixBits;
constexpr int kSparseRadixMask = kSparseRadixBins - 1;
constexpr int kSparseCompactThreads = WS * kSparseScoreWaves;

struct SparseCutoff {
  uint64_t prefix;
  uint64_t mask;
  int wanted;
};

__device__ __forceinline__ uint64_t SparseXorKey(uint64_t key, int offset) {
  const auto low = __shfl_xor(static_cast<uint32_t>(key), offset, WS);
  const auto high = __shfl_xor(static_cast<uint32_t>(key >> 32), offset, WS);
  return (static_cast<uint64_t>(high) << 32) | low;
}

template<bool Mandatory, bool Reuse>
__global__ __launch_bounds__(kSparseCompactThreads)
void compact_sparse_k(AttnArgs a, int* scratch, int stride, int budget,
                      int sort_size, const int* mandatory_ranges,
                      const SparseKvPreparedQuery* prepared,
                      SparseKvSelectionState* state, const float* key_bounds) {
  extern __shared__ uint64_t scores[];
  __shared__ unsigned histogram[kSparseScoreWaves * kSparseRadixBins];
  __shared__ int counts[kSparseScoreWaves];
  __shared__ uint64_t minima[kSparseScoreWaves], maxima[kSparseScoreWaves];
  __shared__ SparseCutoff cutoff;
  __shared__ int first_shift;
  const int head = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % WS, wave = tid / WS;
  auto* map = scratch + head * stride;
  const int p0 = a.pos[0], blocks = p0 / kSparseKvBlock + 1;
  if (blocks <= budget) {
    for (int i = tid; i < budget; i += blockDim.x)
      map[i] = i < blocks ? i : -1;
    return;
  }
  if constexpr (Reuse) {
    if (prepared[head].reuse) {
      for (int i = tid; i < budget; i += blockDim.x)
        map[i] = state[head].map[i];
      return;
    }
  }

  const int recent = sparse_recent_begin(p0);
  uint64_t low = ~uint64_t{0}, high = 0;
  float max_key = 0.f;
  for (int i = tid; i < sort_size; i += blockDim.x) {
    uint64_t key = 0;
    if (i >= kSparseKvPrefixBlocks && i < recent) {
      if constexpr (Mandatory) {
        key = SparseMandatoryBlock(mandatory_ranges, i)
                  ? (uint64_t{1} << 63) | (kSparseBlockRankMask - i)
                  : SparseMandatorySortKey(map[i], i);
      } else {
        key = sparse_sort_key(map[i], i);
      }
      low = key < low ? key : low;
      high = key > high ? key : high;
      if constexpr (Reuse)
        if (!Mandatory || !SparseMandatoryBlock(mandatory_ranges, i))
          max_key = fmaxf(max_key, key_bounds[head * stride + i]);
    }
    scores[i] = key;
  }
  // 2つのキーの差が初めて現れる桁から始め、上位境界だけを求める。
  // スコアと物理位置を連結したキーは、同点でも一意になる。
#pragma unroll
  for (int offset = WS / 2; offset > 0; offset /= 2) {
    const uint64_t min_peer = SparseXorKey(low, offset);
    const uint64_t max_peer = SparseXorKey(high, offset);
    low = min_peer < low ? min_peer : low;
    high = max_peer > high ? max_peer : high;
  }
  if (lane == 0) {
    minima[wave] = low;
    maxima[wave] = high;
  }
  __syncthreads();
  if (tid == 0) {
    for (int i = 1; i < kSparseScoreWaves; ++i) {
      low = minima[i] < low ? minima[i] : low;
      high = maxima[i] > high ? maxima[i] : high;
    }
    const int wanted = budget - (blocks - recent) - kSparseKvPrefixBlocks;
    cutoff = {0, 0, wanted};
    first_shift = low == high || wanted <= 0 ? -1 :
        ((63 - __clzll(low ^ high)) / kSparseRadixBits) * kSparseRadixBits;
  }
  __syncthreads();
  for (int shift = first_shift; shift >= 0; shift -= kSparseRadixBits) {
    if (tid < kSparseScoreWaves * kSparseRadixBins)
      histogram[tid] = 0;
    __syncthreads();
    const uint64_t prefix = cutoff.prefix;
    const uint64_t mask = cutoff.mask;
    for (int i = tid + kSparseKvPrefixBlocks; i < recent; i += blockDim.x) {
      const uint64_t key = scores[i];
      if ((key & mask) == prefix)
        atomicAdd(&histogram[wave * kSparseRadixBins + ((key >> shift) & kSparseRadixMask)], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int wanted = cutoff.wanted;
      for (int digit = kSparseRadixBins - 1; digit >= 0; --digit) {
        unsigned count = 0;
        for (int i = 0; i < kSparseScoreWaves; ++i)
          count += histogram[i * kSparseRadixBins + digit];
        if (wanted <= static_cast<int>(count)) {
          cutoff = {prefix | (static_cast<uint64_t>(digit) << shift),
                    mask | (static_cast<uint64_t>(kSparseRadixMask) << shift),
                    wanted == static_cast<int>(count) ? 0 : wanted};
          break;
        }
        wanted -= static_cast<int>(count);
      }
    }
    __syncthreads();
    if (cutoff.wanted == 0)
      break;
  }

  float lowest_kept = INFINITY, highest_omitted = -INFINITY;
  int position = 0;
  for (int base = 0; base < blocks; base += blockDim.x) {
    const int i = base + tid;
    const bool rankable = i >= kSparseKvPrefixBlocks && i < recent;
    const uint64_t key = rankable ? scores[i] : 0;
    const bool keep = i < blocks && (!rankable ||
        (budget > kSparseKvPrefixBlocks + (blocks - recent) &&
         (key & cutoff.mask) >= cutoff.prefix));
    const uint32_t ballot = static_cast<uint32_t>(__ballot(keep));
    if (lane == 0)
      counts[wave] = __popc(ballot);
    __syncthreads();
    int index = position + __popc(ballot & ((1u << lane) - 1u));
    for (int w = 0; w < kSparseScoreWaves; ++w) {
      if (w < wave)
        index += counts[w];
      position += counts[w];
    }
    if (keep) {
      map[index] = i;
      if constexpr (Reuse)
        state[head].map[index] = i;
    }
    if constexpr (Reuse) {
      if (rankable && (!Mandatory || (key >> 63) == 0)) {
        const float score = SparseScoreFromKey(key, Mandatory);
        if (keep)
          lowest_kept = fminf(lowest_kept, score);
        else
          highest_omitted = fmaxf(highest_omitted, score);
      }
    }
    __syncthreads();
  }
  if constexpr (Reuse) {
    __shared__ float kept[kSparseScoreWaves], omitted[kSparseScoreWaves],
                     bounds[kSparseScoreWaves];
    lowest_kept = -WaveSparseBoundMax(-lowest_kept);
    highest_omitted = WaveSparseBoundMax(highest_omitted);
    max_key = WaveSparseBoundMax(max_key);
    if (lane == 0) {
      kept[wave] = lowest_kept;
      omitted[wave] = highest_omitted;
      bounds[wave] = max_key;
    }
    __syncthreads();
    if (tid == 0) {
      for (int i = 1; i < kSparseScoreWaves; ++i) {
        lowest_kept = fminf(lowest_kept, kept[i]);
        highest_omitted = fmaxf(highest_omitted, omitted[i]);
        max_key = fmaxf(max_key, bounds[i]);
      }
      SaveSparseSelection(state[head], p0, blocks, recent, SparsePins(mandatory_ranges),
                          max_key, lowest_kept, highest_omitted);
    }
  }
}

template<bool PrepareKv, bool GuardSparseShare = false, bool MxFp8 = false>
__global__ __launch_bounds__(128) void attn_decode_sparse(
    AttnArgs a, KvPrepArgs kv, const int* map, int stride,
    const int* share_mask = nullptr) {
  const int head = PrepareKv ? blockIdx.x : blockIdx.z;
  const int row = PrepareKv ? blockIdx.z : blockIdx.x;
  if constexpr (GuardSparseShare)
    if (share_mask[(row / kSparseSharePairRows) * NKV + head] != 0)
      return;
  const int block = map[(static_cast<size_t>(row) * NKV + head) * stride + blockIdx.y];
  if constexpr (PrepareKv) {
    __shared__ float red[32];
    if (block == a.pos[row] / kSparseKvBlock) {
      kvprep_block(kv, head, row, red);
      __syncthreads();
    }
  }
  if constexpr (MxFp8) {
    const int start = block * kSparseKvBlock;
    if (start >= a.chunk && start <= a.dense_kv_end_split * a.chunk - kSparseKvBlock) {
      attn_decode_body<4, true, !PrepareKv, false, false, DenseKvFormat::kMxFp8>(a, block);
      return;
    }
  }
  attn_decode_body<4, true, !PrepareKv>(a, block);
}

// 各組とヘッドで昇順の物理IDを合流させ、元の選択順位を両方残す。
template<bool Adaptive = false>
__global__ void build_sparse_share_jobs(const int* map, int stride, int budget,
                                        int* jobs, int* share_mask = nullptr) {
  const int pair_head = threadIdx.x + blockDim.x * blockIdx.x;
  const int pair = pair_head / NKV;
  const int head = pair_head % NKV;
  const auto* first = map + (static_cast<size_t>(pair * kSparseSharePairRows) * NKV +
                             head) * stride;
  const auto* second = first + NKV * stride;
  const int pair_capacity = kSparseSharePairRows * budget;
  auto* out = jobs + static_cast<size_t>(pair_head) * pair_capacity * kSparseShareJobWords;
  int a = 0, b = 0, overlap = 0;
  for (int item = 0; item < pair_capacity; ++item) {
    const int block_a = a < budget ? first[a] : stride;
    const int block_b = b < budget ? second[b] : stride;
    const int block = min(block_a, block_b);
    int ranks = 0;
    if (block != stride) {
      if constexpr (Adaptive)
        overlap += block_a == block && block_b == block;
      if (block_a == block)
        ranks = ++a;
      if (block_b == block)
        ranks |= ++b << kSparseShareRankBits;
    }
    out[item * kSparseShareJobWords] = block;
    out[item * kSparseShareJobWords + 1] = ranks;
  }
  if constexpr (Adaptive) {
    // 半分以上が一致する組だけ、固定サイズのジョブ表と追加起動の費用を許す。
    const int selected = a + b;
    const int unique = selected - overlap;
    share_mask[pair_head] = selected == pair_capacity &&
                            unique <= pair_capacity - (budget + 1) / 2;
  }
}

__global__ void trace_sparse_share_gate(const int* pos, const int* share_mask) {
  int shared = 0;
  for (int pair_head = 0; pair_head < kSparseSharePairHeads; ++pair_head)
    shared += share_mask[pair_head] != 0;
  printf("inkling2: sparse-share-adaptive device pos=%d shared_pair_heads=%d "
         "fallback_pair_heads=%d\n", pos[0], shared, kSparseSharePairHeads - shared);
}

constexpr int kSparseOverlapRows = 64;
constexpr int kSparseOverlapGroupRows = 5;
constexpr int kSparseOverlapGroups =
    (kSparseOverlapRows + kSparseOverlapGroupRows - 1) / kSparseOverlapGroupRows;
constexpr int kSparseOverlapThreads = 128;
constexpr int kSparseOverlapSamplePeriod = 1024;
static_assert(kSparseOverlapGroups * NKV <= kSparseOverlapThreads);

// 25+25+14行のdense経路と同じ、最大5行ごとに物理ブロックの重複を数える。
// 選択リストは昇順。マージで選択順位が異なる同一ブロックも数える。
__global__ void trace_sparse_overlap(const int* pos, const int* map, int stride,
                                     int budget) {
  const int position = pos[0];
  if (position % kSparseOverlapSamplePeriod >= kSparseOverlapRows)
    return;
  struct Counts {
    int refs, unique, shared, all_rows, same_rank, adjacent;
  };
  __shared__ Counts totals[kSparseOverlapThreads];
  const int tid = threadIdx.x;
  Counts count{};
  if (tid < kSparseOverlapGroups * NKV) {
    const int head = tid % NKV;
    const int first = (tid / NKV) * kSparseOverlapGroupRows;
    const int rows = min(kSparseOverlapGroupRows, kSparseOverlapRows - first);
    const int* lists[kSparseOverlapGroupRows];
    int cursor[kSparseOverlapGroupRows] = {};
    for (int r = 0; r < rows; ++r)
      lists[r] = map + (static_cast<size_t>(first + r) * NKV + head) * stride;
    for (int r = 1; r < rows; ++r)
      for (int i = 0; i < budget && lists[r - 1][i] >= 0 && lists[r][i] >= 0; ++i) {
        ++count.adjacent;
        count.same_rank += lists[r - 1][i] == lists[r][i];
      }
    while (true) {
      int block = stride;
      for (int r = 0; r < rows; ++r) {
        if (cursor[r] < budget && lists[r][cursor[r]] >= 0)
          block = min(block, lists[r][cursor[r]]);
      }
      if (block == stride)
        break;
      int copies = 0;
      for (int r = 0; r < rows; ++r) {
        if (cursor[r] < budget && lists[r][cursor[r]] == block) {
          ++cursor[r];
          ++copies;
        }
      }
      count.refs += copies;
      ++count.unique;
      count.shared += copies > 1;
      count.all_rows += copies == rows;
    }
  }
  totals[tid] = count;
  __syncthreads();
  if (tid == 0) {
    Counts sum{};
    for (int i = 0; i < kSparseOverlapGroups * NKV; ++i) {
      sum.refs += totals[i].refs;
      sum.unique += totals[i].unique;
      sum.shared += totals[i].shared;
      sum.all_rows += totals[i].all_rows;
      sum.same_rank += totals[i].same_rank;
      sum.adjacent += totals[i].adjacent;
    }
    printf("inkling2: sparse-kv-overlap pos=%d rows=64 budget=%d groups=%d "
           "refs=%d union=%d shared=%d all_rows=%d same_rank=%d adjacent=%d\n",
           position, budget * kSparseKvBlock, kSparseOverlapGroups, sum.refs,
           sum.unique, sum.shared, sum.all_rows, sum.same_rank, sum.adjacent);
  }
}
}  // namespace ia

// ================================================================================================
// Prefill (T > 1): LDS-tiled f16-WMMA grouped GEMM (lab kern3.h / kern4.h
// `k_gemm4`), GPU-side expert grouping, and the WMMA flash attention
// (lab/attn/attn_kernels.h `attn_prefill`).
// ================================================================================================
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v16h_a16 __attribute__((ext_vector_type(16), aligned(16)));
typedef uint32_t v4u_a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

struct GP3 {
  const uint8_t* W;
  size_t wexp;
  const float* escale;
  const _Float16* ah;
  const int* actrow;
  const int* nitems;
  const int* item_e;
  const int* item_start;
  const int* item_n;
  float* out;
  _Float16* outh;
  int ldo;
  const int* postok;
  const int* pair;  // EPI 2: (token * 8 + slot) of each sorted position:
                    // deterministic, non-atomic write
  const float* posw;
};

struct CommitGemmGroup {
  GP3 shared;
  CommitKvProjections projections;
};

__device__ __forceinline__ GP3 PickGemmJob(const GP3& job) {
  return job;
}

__device__ __forceinline__ GP3 PickGemmJob(const CommitGemmGroup& group) {
  GP3 job = group.shared;
  const auto& projection = group.projections.jobs[blockIdx.y];
  job.W = static_cast<const uint8_t*>(projection.weights);
  job.ah = projection.activation;
  job.out = projection.output;
  return job;
}

__device__ __forceinline__ void nib4_to_half(uint32_t n, uint32_t& a,
                                             uint32_t& b) {
  uint32_t m = n & 0x07070707u, t = (n << 4) & 0x80808080u;
  uint32_t sA = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x05000400u),
           sB = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x07000600u);
  a = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sA) |
      __builtin_amdgcn_perm(t, 0u, 0x050C040Cu);
  b = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sB) |
      __builtin_amdgcn_perm(t, 0u, 0x070C060Cu);
}
__device__ __forceinline__ v16h dq_nv16(uint32_t w0, uint32_t w1, float ds) {
  v8u r;
  uint32_t a, b;
  nib4_to_half(w0 & 0x0F0F0F0Fu, a, b);
  r[0] = a;
  r[1] = b;
  nib4_to_half(w1 & 0x0F0F0F0Fu, a, b);
  r[2] = a;
  r[3] = b;
  nib4_to_half((w0 >> 4) & 0x0F0F0F0Fu, a, b);
  r[4] = a;
  r[5] = b;
  nib4_to_half((w1 >> 4) & 0x0F0F0F0Fu, a, b);
  r[6] = a;
  r[7] = b;
  return __builtin_bit_cast(v16h, r) * (_Float16)ds;
}
__device__ __forceinline__ v16h dq_q8_16(v4u w, float d) {
  v8u r;
  uint32_t x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t u = x[i] ^ 0x80808080u;
    r[2 * i] = __builtin_amdgcn_perm(u, 0x64646464u, 0x00050004u);
    r[2 * i + 1] = __builtin_amdgcn_perm(u, 0x64646464u, 0x00070006u);
  }
  return (__builtin_bit_cast(v16h, r) - (_Float16)1152.0f) * (_Float16)d;
}

// EPI 0: f32 out[pos*ldo+row]; EPI 1: gate/up + SITU -> outh[pos*FF+j]; EPI 2:
// down, atomicAdd into out[postok[pos]*ldo+row] weighted by posw*expert scale.
template<int FMT, int EPI, int BN, int K, int RG, class Job>
__global__ void __launch_bounds__(64 * RG) k_gemm4(Job input, int rgn) {
  const GP3 p = PickGemmJob(input);
  constexpr int FF = 1152, STR = 72, NT = 64 * RG, BM = 32 * RG, TTW = BN / 32,
                NK = K / 64, NCH = (BN * 8 + NT - 1) / NT;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ _Float16 Ws[2][BM * STR];
  // GA: activations go straight from global memory into the WMMA A operand (one
  // token row of 16 consecutive k values per lane) when at most two waves share
  // a token row; otherwise they are staged in LDS like the weights. Same values
  // and WMMAs either way.
  constexpr bool GA = RG <= 2;
  __shared__ _Float16 As[GA ? 1 : 2][GA ? 8 : BN * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, rg = wave % RG, th = wave / RG;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    int wr = tid >> 1, wh = tid & 1, srow;
    if (EPI == 1) {
      int h2 = wr >> 5, sub = (wr >> 4) & 1, r = wr & 15;
      srow = (sub ? FF : 0) + rgi * (16 * RG) + h2 * 16 + r;
    } else {
      srow = rgi * BM + wr;
    }
    const uint8_t* wp = We + (size_t)srow * RB;
    uint32_t raw[9];
    v4u areg[NCH];
    const _Float16* ap[NCH];
    int arow_l[NCH];
    bool aok[NCH];
#pragma unroll
    for (int i = 0; i < NCH; i++) {
      int idx = tid + NT * i, row = idx >> 3, ch = idx & 7;
      aok[i] = !GA && idx < BN * 8;
      arow_l[i] = row * STR + ch * 8;
      int pos = row < n ? start + row : start;
      int ar = p.actrow ? p.actrow[pos] : pos;
      ap[i] = p.ah + (size_t)ar * K + ch * 8;
    }
    const _Float16* garow[GA ? TTW : 1];
    if constexpr (GA) {
#pragma unroll
      for (int t = 0; t < TTW; t++) {
        const int row = th * (BN / 2) + 16 * t + ln;
        const int pos = row < n ? start + row : start;
        garow[t] = p.ah + (size_t)(p.actrow ? p.actrow[pos] : pos) * K;
      }
    }
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i])
          areg[i] = *(const v4u*)(ap[i] + kb * 64);
    };
    auto sstore = [&](int buf) {
      _Float16* dst = &Ws[buf][wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
#pragma unroll
      for (int i = 0; i < NCH; i++)
        if (aok[i])
          *(v4u_a16*)&As[buf][arow_l[i]] = areg[i];
    };
    v8f facc[TTW][2];
#pragma unroll
    for (int t = 0; t < TTW; t++) {
      facc[t][0] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      facc[t][1] = facc[t][0];
    }
    gload(0);
    sstore(0);
    __syncthreads();
    for (int kb = 0; kb < NK; kb++) {
      int cur = kb & 1;
      v16h av[GA ? TTW : 1][4];
      if constexpr (GA) {
#pragma unroll
        for (int t = 0; t < TTW; t++)
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            av[t][ks] = *(const v16h_a16*)(garow[t] + kb * 64 + ks * 16);
      }
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2];
#pragma unroll
        for (int r = 0; r < 2; r++)
          bf[r] = *(
              const v16h_a16*)&Ws[cur][(rg * 32 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < TTW; t++) {
          v16h a;
          if constexpr (GA)
            a = av[t][ks];
          else
            a = *(const v16h_a16*)&As[cur][(th * (BN / 2) + 16 * t + ln) * STR +
                                           ks * 16];
#pragma unroll
          for (int r = 0; r < 2; r++)
            facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bf[r],
                                                                    facc[t][r]);
        }
      }
      if (kb + 1 < NK)
        sstore(cur ^ 1);
      __syncthreads();
    }
    float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < TTW; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int pl = th * (BN / 2) + 16 * t + 2 * i + hi;
        if (pl >= n)
          continue;
        int pd = start + pl;
        if (EPI == 0) {
          int row = rgi * BM + rg * 32 + ln;
          p.out[(size_t)pd * p.ldo + row] = facc[t][0][i];
          p.out[(size_t)pd * p.ldo + row + 16] = facc[t][1][i];
        } else if (EPI == 1) {
          int j = rgi * (16 * RG) + rg * 16 + ln;
          p.outh[(size_t)pd * FF + j] =
              (_Float16)situ(facc[t][0][i] * esc, facc[t][1][i] * esc);
        } else {
          float w = p.posw[pd] * esc;
          // One row per (token, slot) pair; MoeTail adds the 8 slots in a fixed
          // order. (An f32 atomicAdd here made two identical prefills differ in
          // the last bits.)
          size_t o = (size_t)p.pair[pd] * p.ldo;
          int row = rgi * BM + rg * 32 + ln;
          p.out[o + row] = w * facc[t][0][i];
          p.out[o + row + 16] = w * facc[t][1][i];
        }
      }
    __syncthreads();
  }
}

// WMMA用の重みをexpert、出力タイル、Kタイル、Kフラグメント、出力行の順に置く。
constexpr int kGuInput = 2304, kGuOutput = 1152, kGuOutputTile = 64,
              kGuWeightRows = 2 * kGuOutputTile, kGuKTile = 64,
              kGuFragment = 16, kGuFragments = kGuKTile / kGuFragment,
              kGuKTiles = kGuInput / kGuKTile,
              kGuJobs = kGuOutput / kGuOutputTile,
              kGuWeightRecords = kGuJobs * kGuKTiles * kGuFragments * kGuWeightRows;
constexpr std::size_t kGuQuantBytes =
    kGuWeightRecords * (sizeof(uint2) + sizeof(_Float16));
constexpr std::size_t kGuFp16Bytes = kGuWeightRecords * sizeof(v16h_a16);

template<bool Quantized, bool PairLoad = false>
__global__ void k_prepare_gu_weight(const uint8_t* source, uint8_t* packed,
                                     int records) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= records)
    return;
  const int expert = index / kGuWeightRecords;
  const int record = index % kGuWeightRecords;
  const int row = record % kGuWeightRows;
  const int fragment = record / kGuWeightRows % kGuFragments;
  const int kb = record / (kGuWeightRows * kGuFragments) % kGuKTiles;
  const int job = record / (kGuWeightRows * kGuFragments * kGuKTiles);
  const int srow = job * kGuOutputTile + (row / 32) * 16 + row % 16 +
                   ((row / 16) % 2) * kGuOutput;
  const uint8_t* block =
      source + (((size_t)expert * (2 * kGuOutput) + srow) * kGuKTiles + kb) * 36;
  const auto* nibble = reinterpret_cast<const uint32_t*>(block + 4 + fragment * 8);
  const float scale = ue4m3(block[fragment]);
  if constexpr (Quantized) {
    uint8_t* out = packed + (size_t)expert * kGuQuantBytes;
    // 同じスレッドが展開する2フラグメントを、値・スケールそれぞれで隣接させる。
    const int dst = PairLoad ? ((record / (2 * kGuWeightRows)) * kGuWeightRows +
                                row) * 2 + fragment % 2
                             : record;
    reinterpret_cast<uint2*>(out)[dst] = uint2{nibble[0], nibble[1]};
    reinterpret_cast<_Float16*>(out + kGuWeightRecords * sizeof(uint2))[dst] =
        (_Float16)scale;
  } else {
    reinterpret_cast<v16h_a16*>(packed)[index] = dq_nv16(nibble[0], nibble[1], scale);
  }
}

using P4Operands = int __attribute__((ext_vector_type(2)));
constexpr int kP4Fragments = kGuInput / kGuFragment;
constexpr std::size_t kP4FragmentBytes = sizeof(uint2) + sizeof(_Float16);
constexpr int kP4DownInput = kGuOutput;
constexpr int kP4DownOutput = kGuInput;
constexpr int kP4DownKtiles = kP4DownInput / 64;
constexpr int kP4DownActivationFragments = kP4DownInput / kGuFragment;
constexpr int kP4DownWeightRecords =
    kP4DownOutput * kP4DownActivationFragments;

__device__ __forceinline__ void StorePrefillInt4(v16h values, uint8_t* packed,
                                                std::size_t index,
                                                std::size_t records) {
  constexpr float kSignedMax = 7.f;
  float magnitude = 0.f;
#pragma unroll
  for (int i = 0; i < kGuFragment; ++i)
    magnitude = fmaxf(magnitude, fabsf(float(values[i])));
  const _Float16 scale = (_Float16)(magnitude / kSignedMax);
  const float inverse = float(scale) > 0.f ? 1.f / float(scale) : 0.f;
  uint32_t words[2]{};
#pragma unroll
  for (int i = 0; i < kGuFragment; ++i) {
    const int q = static_cast<int>(rintf(float(values[i]) * inverse));
    const unsigned clipping = static_cast<unsigned>(max(-7, min(7, q))) & 15u;
    words[i / 8] |= clipping << (4 * (i % 8));
  }
  reinterpret_cast<uint2*>(packed)[index] = uint2{words[0], words[1]};
  reinterpret_cast<_Float16*>(packed + records * sizeof(uint2))[index] = scale;
}

template<bool Weight, bool Down = false>
__global__ void k_prepare_gu_int4(const void* source, uint8_t* packed,
                                  std::size_t records) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (index >= records)
    return;
  v16h values;
  if constexpr (Weight) {
    constexpr int kRecords = Down ? kP4DownWeightRecords : kGuWeightRecords;
    constexpr int kTiles = Down ? kP4DownKtiles : kGuKTiles;
    constexpr int kRows = Down ? kP4DownOutput : 2 * kGuOutput;
    const int expert = index / kRecords;
    const int record = index % kRecords;
    const int row = record % kGuWeightRows;
    const int fragment = record / kGuWeightRows % kGuFragments;
    const int kb = record / (kGuWeightRows * kGuFragments) % kTiles;
    const int job = record / (kGuWeightRows * kGuFragments * kTiles);
    const int srow = Down ? job * kGuWeightRows + row
        : job * kGuOutputTile + (row / 32) * 16 + row % 16 +
              ((row / 16) % 2) * kGuOutput;
    const auto* source_block = static_cast<const uint8_t*>(source) +
        ((static_cast<std::size_t>(expert) * kRows + srow) * kTiles + kb) *
            Fm<FMT_NVFP4>::BYTES;
    const auto* nibble = reinterpret_cast<const uint32_t*>(source_block + 4 + fragment * 8);
    values = dq_nv16(nibble[0], nibble[1], ue4m3(source_block[fragment]));
  } else {
    values = reinterpret_cast<const v16h_a16*>(source)[index];
  }
  StorePrefillInt4(values, packed, index, records);
}

template<bool TileAct>
__global__ void k_prepare_down_int4(GP3 p, uint8_t* packed, std::size_t records) {
  const int item = blockIdx.y;
  if (item >= *p.nitems)
    return;
  const int local = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = local / kP4DownActivationFragments;
  const int part = local % kP4DownActivationFragments;
  const int start = p.item_start[item];
  const int n = p.item_n[item];
  if (row >= n)
    return;
  const auto global_row = static_cast<std::size_t>(start + row);
  const std::size_t offset = TileAct
      ? static_cast<std::size_t>(start) * kP4DownInput +
            (static_cast<std::size_t>(part / kGuFragments) * n + row) * 64 +
            (part % kGuFragments) * kGuFragment
      : global_row * kP4DownInput + part * kGuFragment;
  const auto values = *reinterpret_cast<const v16h_a16*>(p.ah + offset);
  StorePrefillInt4(values, packed, global_row * kP4DownActivationFragments + part,
                  records);
}

// 16要素ごとのINT4内積をFP32で縮約して、既存downの活性形式へ戻す。
template<bool TileAct, bool Down = false>
__global__ void __launch_bounds__(256)
k_gu128_int4(GP3 p, const uint8_t* packed_activation, int input_rows) {
  constexpr int kRecords = Down ? kP4DownWeightRecords : kGuWeightRecords;
  constexpr int kTiles = Down ? kP4DownKtiles : kGuKTiles;
  constexpr int kActivationFragments = Down ? kP4DownActivationFragments : kP4Fragments;
  __shared__ uint2 weight[kGuFragments][kGuWeightRows];
  __shared__ _Float16 scales[kGuFragments][kGuWeightRows];
  const auto* w_codes = reinterpret_cast<const uint2*>(p.W);
  const auto* w_scales = reinterpret_cast<const _Float16*>(
      p.W + kMoePrefillExperts * kRecords * sizeof(uint2));
  const auto* a_codes = reinterpret_cast<const uint2*>(packed_activation);
  const auto* a_scales = reinterpret_cast<const _Float16*>(
      packed_activation + static_cast<std::size_t>(input_rows) * kActivationFragments * sizeof(uint2));
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int ln = lane & 15, hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  const int item = blockIdx.x / kGuJobs, job = blockIdx.x % kGuJobs;
  if (item >= *p.nitems)
    return;
  const int expert = p.item_e[item], start = p.item_start[item], n = p.item_n[item];
  const int weight_start = expert * kRecords +
      job * kTiles * kGuFragments * kGuWeightRows;
  const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
  std::size_t act_start[2];
  v8f sums[2][2][2]{};
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int row = tg * 32 + 16 * t + ln;
    const int position = row < n ? start + row : start;
    const int input = Down ? position : p.actrow[position];
    act_start[t] = static_cast<std::size_t>(input) * kActivationFragments;
  }
  for (int kb = 0; kb < kTiles; ++kb) {
    const int weight_tile = weight_start + kb * kGuFragments * kGuWeightRows;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int record = tid + half * 256;
      weight[record / kGuWeightRows][record % kGuWeightRows] = w_codes[weight_tile + record];
      scales[record / kGuWeightRows][record % kGuWeightRows] = w_scales[weight_tile + record];
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kGuFragments; ++ks) {
      P4Operands b[2][2];
      float b_scale[2][2];
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          const int row = (2 * cg + c) * 32 + 16 * g + ln;
          const uint2 codes = weight[ks][row];
          b[c][g] = P4Operands{int(codes.x), int(codes.y)};
          b_scale[c][g] = float(scales[ks][row]);
        }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (!live[t])
          continue;
        const auto offset = act_start[t] + kb * kGuFragments + ks;
        const uint2 codes = a_codes[offset];
        const P4Operands a{int(codes.x), int(codes.y)};
        const float a_scale = float(a_scales[offset]);
        v8f row_scales;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          row_scales[i] = __shfl(a_scale, 2 * i + hi, 16);
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            const v8i accum = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                true, a, true, b[c][g], v8i{}, false);
            sums[t][c][g] += __builtin_convertvector(accum, v8f) *
                             (row_scales * b_scale[c][g]);
          }
      }
    }
    if (kb + 1 < kTiles)
      __syncthreads();
  }
  const float esc = p.escale ? p.escale[expert] : 1.f;
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = tg * 32 + 16 * t + 2 * i + hi;
        if (row >= n)
          continue;
        if constexpr (Down) {
          const int sorted = start + row;
          const float factor = p.posw[sorted] * esc;
          const std::size_t output =
              static_cast<std::size_t>(p.pair[sorted]) * kP4DownOutput +
              job * kGuWeightRows + (2 * cg + c) * 32 + ln;
          p.out[output] = factor * sums[t][c][0][i];
          p.out[output + 16] = factor * sums[t][c][1][i];
          continue;
        }
        const int channel = (2 * cg + c) * 16 + ln;
        const std::size_t output = TileAct
            ? static_cast<std::size_t>(start) * kGuOutput +
                  (static_cast<std::size_t>(job) * n + row) * kGuOutputTile + channel
            : static_cast<std::size_t>(start + row) * kGuOutput +
                  job * kGuOutputTile + channel;
        p.outh[output] =
            (_Float16)situ(sums[t][c][0][i] * esc, sums[t][c][1][i] * esc);
      }
}

// MoE gate/up + SITU for 128-token items: 8 waves, each 32 tokens x (32 gate +
// 32 up) channels, so six LDS loads feed eight WMMAs (k_gemm4: four feed four).
// Same dequantisation, WMMA operand order and ascending-k accumulation per
// output as k_gemm4<FMT, 1, ...>, so the results are identical.
template<int FMT, bool Batched = false, bool TileAct = false,
         MoeGuWeightMode Mode = MoeGuWeightMode::kOff, unsigned Tuning = 0>
__global__ void __launch_bounds__(256)
k_gu128(GP3 p, int rgn, const int* item_range = nullptr) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  constexpr bool direct = Mode == MoeGuWeightMode::kFp16Direct ||
                          Mode == MoeGuWeightMode::kQuantDirect;
  static_assert(Mode == MoeGuWeightMode::kOff || FMT == FMT_NVFP4);
  static_assert(Tuning == 0 || (Mode == MoeGuWeightMode::kQuantLds && TileAct));
  // Only the dequantised weights go through LDS. A WMMA A operand is one token
  // row of 16 consecutive k values per lane, so each wave loads its activations
  // from global memory.
  __shared__ _Float16 Ws[direct ? 1 : BM * STR];
  const int first = Batched ? item_range[0] * rgn : 0;
  const int total = (Batched ? item_range[1] : *p.nitems) * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = first + blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    // LDS row wr: 16-channel group h2, gate (sub 0) or up (sub 1), channel r.
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    const int tile_base = rgi * kGuKTiles * kGuFragments * kGuWeightRows;
    const auto packed_record = [&](int kb, int frag, int row) {
      return tile_base + (kb * kGuFragments + frag) * kGuWeightRows + row;
    };
    const auto packed_scale = [&](int record) {
      return reinterpret_cast<const _Float16*>(
          We + kGuWeightRecords * sizeof(uint2))[record];
    };
    const auto lds_weight = [&](int row, int fragment) {
      if constexpr (Tuning & kMoeGuLdsSwizzle)
        fragment ^= (row >> 2) & (kGuFragments - 1);
      return Ws + row * STR + fragment * kGuFragment;
    };
    const auto packed_frag = [&](int kb, int frag, int row) {
      const int record = packed_record(kb, frag, row);
      if constexpr (Mode == MoeGuWeightMode::kQuantDirect) {
        const uint2 nibble = reinterpret_cast<const uint2*>(We)[record];
        return dq_nv16(nibble.x, nibble.y, (float)packed_scale(record));
      } else {
        return (v16h)reinterpret_cast<const v16h_a16*>(We)[record];
      }
    };
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)p.actrow[pos] * K;
    }
    uint32_t raw[9];
    v16h packed_next[2];
    _Float16 scale_next[2];
    auto gload = [&](int kb) {
      if constexpr (Mode == MoeGuWeightMode::kFp16Lds) {
        packed_next[0] = packed_frag(kb, 2 * wh, wr);
        packed_next[1] = packed_frag(kb, 2 * wh + 1, wr);
      } else if constexpr (Mode == MoeGuWeightMode::kQuantLds) {
        // 圧縮値だけ先読みし、LDSへ書く段階まで展開値を保持しない。
        if constexpr (Tuning & kMoeGuPairLoad) {
          const int pair = packed_record(kb, 2 * wh, 0) / 2 + wr;
          const v4u nibbles = reinterpret_cast<const v4u*>(We)[pair];
          raw[0] = nibbles[0];
          raw[1] = nibbles[1];
          raw[2] = nibbles[2];
          raw[3] = nibbles[3];
          const uint32_t scales = reinterpret_cast<const uint32_t*>(
              We + kGuWeightRecords * sizeof(uint2))[pair];
          const auto halves = ia::as_v2h(scales);
          scale_next[0] = halves[0];
          scale_next[1] = halves[1];
        } else {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int record = packed_record(kb, 2 * wh + i, wr);
            const uint2 nibble = reinterpret_cast<const uint2*>(We)[record];
            raw[2 * i] = nibble.x;
            raw[2 * i + 1] = nibble.y;
            scale_next[i] = packed_scale(record);
          }
        }
      } else if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if constexpr (Mode == MoeGuWeightMode::kFp16Lds) {
        *(v16h_a16*)dst = packed_next[0];
        *(v16h_a16*)(dst + 16) = packed_next[1];
      } else if constexpr (Mode == MoeGuWeightMode::kQuantLds) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
          *reinterpret_cast<v16h_a16*>(lds_weight(wr, 2 * wh + i)) =
              dq_nv16(raw[2 * i], raw[2 * i + 1], (float)scale_next[i]);
      } else if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][2][2];  // [token tile][channel tile][gate, up]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (!direct) {
      gload(0);
      sstore();
      __syncthreads();
    }
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    for (int kb = 0; kb < NK; kb++) {
      if constexpr (Tuning & kMoeGuSchedule) {
        // 次の重みのロードを活性化ロードより先に発行する。
        if (kb + 1 < NK)
          gload(kb + 1);
        __builtin_amdgcn_sched_barrier(0);
      }
      v16h a[2][4];
#pragma unroll
      for (int t = 0; t < 2; t++)
        if (live[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if constexpr (!direct && !(Tuning & kMoeGuSchedule)) {
        if (kb + 1 < NK)
          gload(kb + 1);
      }
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++) {
            const int row = (2 * cg + c) * 32 + 16 * g + ln;
            if constexpr (direct)
              bf[c][g] = packed_frag(kb, ks, row);
            else
              bf[c][g] = *reinterpret_cast<const v16h_a16*>(lds_weight(row, ks));
          }
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], facc[t][c][g]);
      }
      if constexpr (!direct) {
        if constexpr (Tuning & kMoeGuTrimBarrier) {
          if (kb + 1 < NK || unit + gridDim.x < total)
            __syncthreads();
        } else {
          __syncthreads();
        }
        if (kb + 1 < NK) {
          sstore();
          __syncthreads();
        }
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
      {
        const auto store = [&](int i) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            return;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          // 各ジョブの領域は維持し、down が読む64チャネル単位に並べる。
          const size_t out = TileAct
              ? (size_t)start * FF + ((size_t)rgi * n + pl) * 64 + j % 64
              : (size_t)(start + pl) * FF + j;
          p.outh[out] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        };
        if constexpr (Tuning & kMoeGuCompactSitu) {
#pragma unroll 2
          for (int i = 0; i < 8; ++i)
            store(i);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            store(i);
        }
      }
  }
}

// Dense (EPI 0) and MoE down (EPI 2) products for 128-token items: 8 waves over
// 128 tokens x 128 rows, each wave 32 tokens x 64 rows (six LDS/global loads
// feed eight WMMAs). Weights go through LDS, activations straight from global
// memory. Same dequantisation, WMMA operand order, ascending-k accumulation and
// epilogue arithmetic per output as k_gemm4<FMT, EPI, ...>.
template<int FMT, int EPI, int K, bool TileAct>
__device__ __forceinline__ void g128_unit(const GP3& p, int unit, int rgn,
                                          _Float16* Ws, int* Ps, float* Pw) {
  static_assert(!TileAct || (EPI == 2 && K == 1152));
  constexpr int STR = 72, BM = 128, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    const int wr = tid >> 1, wh = tid & 1;
    const uint8_t* wp = We + (size_t)(rgi * BM + wr) * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      if constexpr (TileAct)
        arow[t] = p.ah + (size_t)start * K + (pos - start) * 64;
      else
        arow[t] = p.ah + (size_t)(p.actrow ? p.actrow[pos] : pos) * K;
    }
    const int act_k_stride = TileAct ? n * 64 : 64;
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][4];  // [token tile][16-row tile]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int r = 0; r < 4; r++)
        facc[t][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    // MoE down: the item's (token, slot) rows and weights for the epilogue,
    // loaded now instead of beside the stores.
    if (EPI == 2 && tid < 128) {
      const int pd = start + (tid < n ? tid : 0);
      Ps[tid] = p.pair[pd];
      Pw[tid] = p.posw[pd];
    }
    gload(0);
    sstore();
    __syncthreads();
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    // The live tiles are wave-uniform: one straight-line body per count, so the
    // LDS loads of the next k-step overlap the WMMAs of this one.
    // NTC 1 or 2: that many live tiles, no checks; 0: check each tile.
    auto step = [&](int kb, auto ntc, const bool* lv) {
      constexpr int NTC = decltype(ntc)::value, NTL = NTC ? NTC : 2;
      v16h a[NTL][4];
#pragma unroll
      for (int t = 0; t < NTL; t++)
        if (NTC || lv[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * act_k_stride + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[4];
#pragma unroll
        for (int r = 0; r < 4; r++)
          bf[r] =
              *(const v16h_a16*)&Ws[(cg * 64 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < NTL; t++)
          if (NTC || lv[t])
#pragma unroll
            for (int r = 0; r < 4; r++)
              facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a[t][ks], bf[r], facc[t][r]);
      }
    };
    // K = 3072 measured faster with the per-tile checks inside one body.
    constexpr bool kSplit = K != 3072;
    for (int kb = 0; kb < NK; kb++) {
      if (!kSplit)
        step(kb, std::integral_constant<int, 0>{}, live);
      else if (live[1])
        step(kb, std::integral_constant<int, 2>{}, live);
      else if (live[0])
        step(kb, std::integral_constant<int, 1>{}, live);
      else if (kb + 1 < NK)
        gload(kb + 1);
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pl = tg * 32 + 16 * t + 2 * i + hi;
        if (pl >= n)
          continue;
        const int pd = start + pl;
        const size_t prow = EPI == 2 ? (size_t)Ps[pl] * p.ldo : 0;
        const float pw = EPI == 2 ? Pw[pl] : 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = rgi * BM + cg * 64 + 16 * r + ln;
          if (EPI == 0) {
            p.out[(size_t)pd * p.ldo + row] = facc[t][r][i];
          } else {
            const float w = pw * esc;
            p.out[prow + row] = w * facc[t][r][i];
          }
        }
      }
  }
}

template<int FMT, int EPI, int K, bool Batched = false, bool TileAct = false>
__global__ void __launch_bounds__(256)
k_g128(GP3 p, int rgn, const int* item_range = nullptr) {
  __shared__ _Float16 Ws[128 * 72];
  __shared__ int Ps[EPI == 2 ? 128 : 1];
  __shared__ float Pw[EPI == 2 ? 128 : 1];
  const int first = Batched ? item_range[0] * rgn : 0;
  const int total = (Batched ? item_range[1] : *p.nitems) * rgn;
  for (int unit = first + blockIdx.x; unit < total; unit += gridDim.x) {
    g128_unit<FMT, EPI, K, TileAct>(p, unit, rgn, Ws, Ps, Pw);
    __syncthreads();
  }
}

// MoE tail of a prefill ubatch in one pass: x[t] = sum of the 8 slot rows of
// token t (slot order, as the old per-token sum), y = post conv of x with the
// history `state` (as hip::conv_k), cur[t] += y (as hip::add_k). A block takes
// 16 tokens of 256 channels and keeps the 4-token window in registers.
// SL = 1: the same with the input rows themselves (hip::conv_k + hip::add_k of
// the attention output).
template<int SL>
__global__ void __launch_bounds__(256)
    k_moe_tail(const float* __restrict__ pairs, const float* __restrict__ state,
               const float* __restrict__ w, float* __restrict__ cur, int T,
               int C, float scale) {
  const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * 16;
  if (c >= C)
    return;
  auto slot_sum = [&](int t) {
    float a = pairs[((size_t)t * SL) * C + c];
#pragma unroll
    for (int k = 1; k < SL; k++)
      a += pairs[((size_t)t * SL + k) * C + c];
    return a;
  };
  float xin[4];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int idx = t0 - 3 + i;
    xin[i + 1] = idx >= 0 ? slot_sum(idx) : state[(size_t)c * 3 + idx + 3];
  }
  const float w0 = w[(size_t)c * 4], w1 = w[(size_t)c * 4 + 1],
              w2 = w[(size_t)c * 4 + 2], w3 = w[(size_t)c * 4 + 3];
  const int t1 = min(t0 + 16, T);
  for (int t = t0; t < t1; ++t) {
    xin[0] = xin[1];
    xin[1] = xin[2];
    xin[2] = xin[3];
    xin[3] = slot_sum(t);
    float y = 0.f;
    y += w0 * xin[0];
    y += w1 * xin[1];
    y += w2 * xin[2];
    y += w3 * xin[3];
    const size_t o = (size_t)t * C + c;
    {
      // Rounded product, then rounded sum: the two kernels this replaces could
      // not contract them.
#pragma clang fp contract(off)
      const float out = (xin[3] + y) * scale;
      cur[o] = cur[o] + out;
    }
  }
}

// The convolution history after the ubatch: its last 3 inputs (as
// hip::conv_state_k), the inputs being the slot sums of k_moe_tail.
template<int SL>
__global__ void k_moe_tail_state(const float* __restrict__ pairs,
                                 float* __restrict__ state, int T, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C)
    return;
  float old[3] = {state[(size_t)c * 3], state[(size_t)c * 3 + 1],
                  state[(size_t)c * 3 + 2]};
  float nw[3];
  for (int j = 0; j < 3; ++j) {
    const int idx = T + j;
    if (idx < 3) {
      nw[j] = old[idx];
    } else {
      const size_t t = idx - 3;
      float a = pairs[(t * SL) * C + c];
#pragma unroll
      for (int k = 1; k < SL; k++)
        a += pairs[(t * SL + k) * C + c];
      nw[j] = a;
    }
  }
  for (int j = 0; j < 3; ++j)
    state[(size_t)c * 3 + j] = nw[j];
}

template<int SL>
__global__ void k_moe_tail_state_capture(const float* __restrict__ pairs,
                                         const float* __restrict__ old_state,
                                         float* __restrict__ dst_state, int T,
                                         int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C)
    return;
  for (int j = 0; j < 3; ++j) {
    const int idx = T + j;
    if (idx < 3) {
      dst_state[(size_t)c * 3 + j] = old_state[(size_t)c * 3 + idx];
    } else {
      const size_t t = idx - 3;
      float a = pairs[(t * SL) * C + c];
#pragma unroll
      for (int k = 1; k < SL; k++)
        a += pairs[(t * SL + k) * C + c];
      dst_state[(size_t)c * 3 + j] = a;
    }
  }
}

__global__ void k_cvt_f16(const float* __restrict__ x, _Float16* __restrict__ h,
                          size_t n) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    float4 v = *(const float4*)(x + i);
    h[i] = (_Float16)v.x;
    h[i + 1] = (_Float16)v.y;
    h[i + 2] = (_Float16)v.z;
    h[i + 3] = (_Float16)v.w;
  } else {
    for (; i < n; ++i)
      h[i] = (_Float16)x[i];
  }
}

// GPU-side expert grouping (E = 128)
__global__ void k_hist(const int* __restrict__ ids, int P, int* cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < P)
    atomicAdd(&cnt[ids[i]], 1);
}
template<bool SplitTail, bool Batched = false, bool ShortTailsOnly = false>
__global__ void k_scan_items(const int* cnt, int tile, int* goff, int* fill,
                             int* nitems, int* ie, int* is, int* in,
                             int* tail_count, int* tail_e, int* tail_start,
                             int* tail_n, int* batch_offsets) {
  __shared__ int sc[kMoePrefillExperts], st[kMoePrefillExperts];
  __shared__ int sr[SplitTail ? kMoePrefillExperts : 1];
  const int e = threadIdx.x;
  const int c = cnt[e];
  const int rows_per_item = SplitTail ? kMoePrefillWideRows : tile;
  int tiles = SplitTail ? c / rows_per_item
                        : (c + rows_per_item - 1) / rows_per_item;
  const int remainder = c % rows_per_item;
  int tail_tiles = (remainder + kMoePrefillTailRows - 1) / kMoePrefillTailRows;
  if constexpr (ShortTailsOnly) {
    const auto jobs = SplitPrefillMoeExpertRows(c);
    tiles = jobs.wide;
    tail_tiles = jobs.short_tail;
  }
  sc[e] = c;
  st[e] = tiles;
  if constexpr (SplitTail)
    sr[e] = tail_tiles;
  __syncthreads();
  for (int o = 1; o < kMoePrefillExperts; o <<= 1) {
    int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
    int r = 0;
    if constexpr (SplitTail)
      r = e >= o ? sr[e - o] : 0;
    __syncthreads();
    sc[e] += a;
    st[e] += b;
    if constexpr (SplitTail)
      sr[e] += r;
    __syncthreads();
  }
  int ec = sc[e] - c, et = st[e] - tiles;
  if constexpr (Batched) {
    constexpr int experts_per_batch = kMoePrefillExperts / kMoePrefillExpertBatches;
    if (e % experts_per_batch == 0)
      batch_offsets[e / experts_per_batch] = et;
    if (e == kMoePrefillExperts - 1)
      batch_offsets[kMoePrefillExpertBatches] = st[e];
  }
  goff[e] = ec;
  fill[e] = 0;
  for (int t = 0; t < tiles; t++) {
    int idx = et + t;
    ie[idx] = e;
    is[idx] = ec + t * rows_per_item;
    in[idx] = min(rows_per_item, c - t * rows_per_item);
  }
  if constexpr (SplitTail) {
    const int tail_base = sr[e] - tail_tiles;
    for (int t = 0; t < tail_tiles; ++t) {
      const int idx = tail_base + t;
      const int row = t * kMoePrefillTailRows;
      tail_e[idx] = e;
      tail_start[idx] = ec + tiles * rows_per_item + row;
      tail_n[idx] = min(kMoePrefillTailRows, remainder - row);
    }
  }
  if (e == kMoePrefillExperts - 1) {
    *nitems = st[e];
    goff[kMoePrefillExperts] = sc[e];
    if constexpr (SplitTail)
      *tail_count = sr[e];
  }
}
__global__ void k_scatter(const int* __restrict__ ids,
                          const float* __restrict__ w, int P, const int* goff,
                          int* fill, int* postok, int* pair, float* posw) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P)
    return;
  int e = ids[i];
  int pos = goff[e] + atomicAdd(&fill[e], 1);
  postok[pos] = i / 8;
  pair[pos] = i;
  posw[pos] = w[i];
}

// ---------------- prefill attention prologue / KV write / flash attention
// ----------------
constexpr int kFusedFarVRows = 8;

// 8位置分のFP16を元のKVと同じ丸めで転置し、16バイト単位で保存する。
__device__ __forceinline__ void StoreFusedFarV(uint4* packed, int row, int kvh,
                                              int lane, __half2 v0, __half2 v1) {
  using namespace ia;
  constexpr int pairs_per_row = HD / 2 + 1;
  __shared__ uint32_t v_bits[kFusedFarVRows][pairs_per_row];
  const int key = row % kFusedFarVRows;
  static_assert(sizeof(v0) == sizeof(uint32_t));
  __builtin_memcpy(&v_bits[key][2 * lane], &v0, sizeof(v0));
  __builtin_memcpy(&v_bits[key][2 * lane + 1], &v1, sizeof(v1));
  __syncthreads();
  const int channel = threadIdx.x;
  if (channel < HD) {
    uint32_t values[kFusedFarVRows / 2];
    const int shift = (channel % 2) * 16;
#pragma unroll
    for (int pair = 0; pair < kFusedFarVRows / 2; ++pair) {
      const uint32_t lo = (v_bits[2 * pair][channel / 2] >> shift) & 0xffffu;
      const uint32_t hi = v_bits[2 * pair + 1][channel / 2] >> shift;
      values[pair] = lo | (hi << 16);
    }
    constexpr int vectors_per_channel = kPrefillFarVTileRows / kFusedFarVRows;
    const auto vector = (static_cast<size_t>(row / kPrefillFarVTileRows) * CELL +
                         kvh * HD + channel) * vectors_per_channel;
    const int offset = (row % kPrefillFarVTileRows) / kFusedFarVRows;
    packed[vector + offset] = uint4{values[0], values[1], values[2], values[3]};
  }
}

__device__ __forceinline__ void FullKvWaveStore(void* base, int cell, int kvh, int lane,
                                                float4 values, float gain) {
  values.x = __half2float(__float2half(values.x * gain));
  values.y = __half2float(__float2half(values.y * gain));
  values.z = __half2float(__float2half(values.z * gain));
  values.w = __half2float(__float2half(values.w * gain));
  const float maximum = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                              fmaxf(fabsf(values.z), fabsf(values.w)));
  const auto scale = FullKvScaleBits(FullKvWaveMax(maximum));
  const float inverse = 1.f / static_cast<float>(__builtin_bit_cast(_Float16, scale));
  const auto word = FullKvCode(values.x, inverse) |
                    (FullKvCode(values.y, inverse) << 8) |
                    (FullKvCode(values.z, inverse) << 16) |
                    (FullKvCode(values.w, inverse) << 24);
  auto* row = FullKvRow(base, cell);
  reinterpret_cast<unsigned*>(row + kvh * kFullKvHeadChannels)[lane] = word;
  if (lane == 0)
    reinterpret_cast<std::uint16_t*>(row + kFullKvPayloadBytes)[kvh] = scale;
}

// 元のFP16 Kをストアする波面から8位置分の部分要約を得る。
__device__ __forceinline__ void StoreKSummaryTile(
    __half* tiles, int t, int kvh, int lane, __half2 a, __half2 b) {
  static_assert(kFusedFarVRows == kPrefillKSummaryTileRows);
  __shared__ uint2 keys[kFusedFarVRows][32];
  const int wave = threadIdx.x / 32;
  keys[wave][lane] = {__builtin_bit_cast(unsigned, a), __builtin_bit_cast(unsigned, b)};
  __syncthreads();
  if (threadIdx.x < ia::HD) {
    const int channel = threadIdx.x;
    float lo = INFINITY, hi = -INFINITY;
    for (int row = 0; row < kFusedFarVRows; ++row) {
      const uint2 cell = keys[row][channel / 4];
      const unsigned packed = (channel & 2) ? cell.y : cell.x;
      const auto bits = static_cast<std::uint16_t>(packed >> ((channel & 1) * 16));
      const float key = static_cast<float>(__builtin_bit_cast(_Float16, bits));
      lo = fminf(lo, key);
      hi = fmaxf(hi, key);
    }
    const auto offset = (static_cast<std::size_t>(t / kFusedFarVRows) * ia::NKV + kvh) *
                        2 * ia::HD + channel;
    tiles[offset] = __float2half_rn(lo);
    tiles[offset + ia::HD] = __float2half_rn(hi);
  }
}

template<bool Subblocks = false>
__global__ void MergeKSummaryTiles(const __half* partial, __half* summary, int first,
                                   __half* subblocks = nullptr) {
  constexpr int tiles_per_block = kSparseKvBlock / kFusedFarVRows;
  const auto offset = (static_cast<std::size_t>(blockIdx.y) * tiles_per_block *
                       ia::NKV + blockIdx.x) * 2 * ia::HD + threadIdx.x;
  float lo = INFINITY, hi = -INFINITY;
  const auto out = ((static_cast<std::size_t>(first) + blockIdx.y) * ia::NKV +
                    blockIdx.x) * 2 * ia::HD + threadIdx.x;
  constexpr int parts = Subblocks ? kPrefillFarKvSubblocksPerBlock : 1;
  constexpr int tiles_per_part = tiles_per_block / parts;
  for (int part = 0; part < parts; ++part) {
    float part_lo = INFINITY, part_hi = -INFINITY;
    for (int tile = 0; tile < tiles_per_part; ++tile) {
      const auto row = offset + (part * tiles_per_part + tile) * ia::NKV * 2 * ia::HD;
      part_lo = fminf(part_lo, __half2float(partial[row]));
      part_hi = fmaxf(part_hi, __half2float(partial[row + ia::HD]));
    }
    if constexpr (Subblocks) {
      const auto sub = ((static_cast<std::size_t>(first) + blockIdx.y) * parts + part) *
                           ia::NKV * 2 * ia::HD +
                       blockIdx.x * 2 * ia::HD + threadIdx.x;
      subblocks[sub] = __float2half_rn(part_lo);
      subblocks[sub + ia::HD] = __float2half_rn(part_hi);
    }
    lo = fminf(lo, part_lo);
    hi = fmaxf(hi, part_hi);
  }
  summary[out] = __float2half_rn(lo);
  summary[out + ia::HD] = __float2half_rn(hi);
}

template<bool FuseVPack, bool Canonical = false, bool FuseSummary = false>
__global__ __launch_bounds__((FuseVPack || FuseSummary) ? 32 * kFusedFarVRows : 128)
void k_kv_write(const float* __restrict__ k, const float* __restrict__ v,
                int n, int pos0, int cap, __half* kc, __half* vc,
                float qk_thr, float eps, uint4* packed, int packed_end,
                __half* summary_tiles) {
  using namespace ia;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int gw = blockIdx.x * 4 + wave;
  constexpr bool tiled = FuseVPack || FuseSummary;
  const int t = tiled ? (blockIdx.x / NKV) * kFusedFarVRows + wave : gw / NKV;
  const int kvh = tiled ? blockIdx.x % NKV : gw % NKV;
  if (t >= n)
    return;
  const size_t off = (size_t)t * CELL + kvh * HD;
  float4 kx = ((const float4*)(k + off))[lane];
  float4 vx = ((const float4*)(v + off))[lane];
  float ks = wsum(kx.x * kx.x + kx.y * kx.y + kx.z * kx.z + kx.w * kx.w);
  float vs = wsum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
  float kf = fminf(1.0f, qk_thr / (sqrtf(ks) + 1e-6f));
  float vf = rsqrtf(vs * (1.0f / HD) + eps);
  int cell = (pos0 + t) % cap;
  if constexpr (Canonical) {
    static_assert(!FuseVPack && !FuseSummary);
    FullKvWaveStore(kc, cell, kvh, lane, kx, kf);
    FullKvWaveStore(vc, cell, kvh, lane, vx, vf);
    return;
  }
  __half2* kp = (__half2*)(kc + (size_t)cell * CELL + kvh * HD + lane * 4);
  __half2* vp = (__half2*)(vc + (size_t)cell * CELL + kvh * HD + lane * 4);
  const __half2 k0 = __floats2half2_rn(kx.x * kf, kx.y * kf);
  const __half2 k1 = __floats2half2_rn(kx.z * kf, kx.w * kf);
  kp[0] = k0;
  kp[1] = k1;
  const __half2 v0 = __floats2half2_rn(vx.x * vf, vx.y * vf);
  const __half2 v1 = __floats2half2_rn(vx.z * vf, vx.w * vf);
  vp[0] = v0;
  vp[1] = v1;
  if constexpr (FuseVPack) {
    // 上限は完全な32位置のタイル境界なので、バリアに入るブロックは全waveが有効。
    if (pos0 + t - wave < packed_end)
      StoreFusedFarV(packed, pos0 + t, kvh, lane, v0, v1);
  }
  if constexpr (FuseSummary)
    StoreKSummaryTile(summary_tiles, t, kvh, lane, k0, k1);
}

// k_kv_write of the short-convolved K and V: the convolution (hip::conv_k with
// the same products and order) is evaluated here from the raw projections, so
// the convolved rows never go through memory.
struct KvConv {
  const float *k, *v;        // raw [n][1024]
  const float *kst, *vst;    // histories [1024][3]
  const float *kw, *vw;      // static taps [1024][4]
  const float *kdyn, *vdyn;  // dynamic taps [n][8][4] or null
  float scale;
};
__device__ __forceinline__ float conv_elem(const float* x, const float* st,
                                           const float* w, const float* dyn,
                                           int t, int c, float scale) {
  float xin[4];
  for (int i = 0; i < 4; ++i) {
    const int idx = t - 3 + i;
    xin[i] = idx >= 0 ? x[(size_t)idx * 1024 + c] : st[(size_t)c * 3 + idx + 3];
  }
  float y = 0.f;
  for (int i = 0; i < 4; ++i)
    y += w[(size_t)c * 4 + i] * xin[i];
  if (dyn) {
    const float* d = dyn + (size_t)t * 8 * 4 + (c / 128) * 4;
    for (int lag = 0; lag < 4; ++lag)
      y += d[lag] * xin[3 - lag];
  }
  return (xin[3] + y) * scale;
}
template<bool FuseVPack, bool Canonical = false, bool FuseSummary = false>
__global__ __launch_bounds__((FuseVPack || FuseSummary) ? 32 * kFusedFarVRows : 128)
void k_kv_conv_write(KvConv cv, int n, int pos0, int cap, __half* kc,
                     __half* vc, float qk_thr, float eps, uint4* packed,
                     int packed_end, __half* summary_tiles) {
  using namespace ia;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int gw = blockIdx.x * 4 + wave;
  constexpr bool tiled = FuseVPack || FuseSummary;
  const int t = tiled ? (blockIdx.x / NKV) * kFusedFarVRows + wave : gw / NKV;
  const int kvh = tiled ? blockIdx.x % NKV : gw % NKV;
  if (t >= n)
    return;
  const int c0 = kvh * HD + lane * 4;
  float4 kx, vx;
  kx.x = conv_elem(cv.k, cv.kst, cv.kw, cv.kdyn, t, c0, cv.scale);
  kx.y = conv_elem(cv.k, cv.kst, cv.kw, cv.kdyn, t, c0 + 1, cv.scale);
  kx.z = conv_elem(cv.k, cv.kst, cv.kw, cv.kdyn, t, c0 + 2, cv.scale);
  kx.w = conv_elem(cv.k, cv.kst, cv.kw, cv.kdyn, t, c0 + 3, cv.scale);
  vx.x = conv_elem(cv.v, cv.vst, cv.vw, cv.vdyn, t, c0, cv.scale);
  vx.y = conv_elem(cv.v, cv.vst, cv.vw, cv.vdyn, t, c0 + 1, cv.scale);
  vx.z = conv_elem(cv.v, cv.vst, cv.vw, cv.vdyn, t, c0 + 2, cv.scale);
  vx.w = conv_elem(cv.v, cv.vst, cv.vw, cv.vdyn, t, c0 + 3, cv.scale);
  float ks = wsum(kx.x * kx.x + kx.y * kx.y + kx.z * kx.z + kx.w * kx.w);
  float vs = wsum(vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w);
  float kf = fminf(1.0f, qk_thr / (sqrtf(ks) + 1e-6f));
  float vf = rsqrtf(vs * (1.0f / HD) + eps);
  int cell = (pos0 + t) % cap;
  if constexpr (Canonical) {
    static_assert(!FuseVPack && !FuseSummary);
    FullKvWaveStore(kc, cell, kvh, lane, kx, kf);
    FullKvWaveStore(vc, cell, kvh, lane, vx, vf);
    return;
  }
  __half2* kp = (__half2*)(kc + (size_t)cell * CELL + kvh * HD + lane * 4);
  __half2* vp = (__half2*)(vc + (size_t)cell * CELL + kvh * HD + lane * 4);
  const __half2 k0 = __floats2half2_rn(kx.x * kf, kx.y * kf);
  const __half2 k1 = __floats2half2_rn(kx.z * kf, kx.w * kf);
  kp[0] = k0;
  kp[1] = k1;
  const __half2 v0 = __floats2half2_rn(vx.x * vf, vx.y * vf);
  const __half2 v1 = __floats2half2_rn(vx.z * vf, vx.w * vf);
  vp[0] = v0;
  vp[1] = v1;
  if constexpr (FuseVPack) {
    // 上限は完全な32位置のタイル境界なので、バリアに入るブロックは全waveが有効。
    if (pos0 + t - wave < packed_end)
      StoreFusedFarV(packed, pos0 + t, kvh, lane, v0, v1);
  }
  if constexpr (FuseSummary)
    StoreKSummaryTile(summary_tiles, t, kvh, lane, k0, k1);
}

__global__ __launch_bounds__(128) void k_qr_prep(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ qscale, const float* __restrict__ rclip, int n,
    int pos0, int swa, float qk_thr, float r_thr, float tau_floor,
    float tau_alpha, __half* qn, float* rn) {
  using namespace ia;
  const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= n * NH)
    return;
  const int t = gw / NH, h = gw % NH;
  const float tau = swa ? 1.0f : tau_of(pos0 + t, tau_floor, tau_alpha);
  float4 x = ((const float4*)(q + (size_t)gw * HD))[lane];
  float4 s = ((const float4*)(qscale + h * HD))[lane];
  x.x *= s.x;
  x.y *= s.y;
  x.z *= s.z;
  x.w *= s.w;
  float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
  float sc =
      fminf(1.0f, qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
  __half2* qp = (__half2*)(qn + (size_t)gw * HD + lane * 4);
  qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
  qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
  float rv = 0.f;
  if (lane < RD)
    rv = r[(size_t)gw * RD + lane] * rclip[h * RD + lane];
  float rs = wsum(rv * rv);
  float rf = fminf(1.0f, r_thr / (sqrtf(rs) + 1e-6f)) * tau;
  if (lane < RD)
    rn[(size_t)gw * RD + lane] = rv * rf;
}

struct PfArgs {
  const __half* kc;
  const __half* vc;
  const __half* far_v;
  int far_v_end;
  int cap, swa, U, p0;
  const __half* qn;
  const float* rn;
  const float* sink;
  const float* gate;
  const __half* bt;
  float* out;
  _Float16* out16;
  float* far_partial;
  int kv_query_group;
  int query_block_base = 0;
  const int* far_kv_map = nullptr;
  int far_kv_map_stride = 0;
  const unsigned char* far_v8 = nullptr;
  int far_v8_end = 0;
  float far_v_drop = 0.f;
  bool far_v_drop_tile32 = false;
  unsigned* far_v_tuning_counts = nullptr;
};
namespace ia {
constexpr int PF_KS = HD + 8;  // K tile row stride (halves)
constexpr int kPrefillKvHeads = 8;
constexpr int kFarVLoadRows = 8;
constexpr int kFarVVectorsPerTile = CELL * kPrefillFarVTileRows / kFarVLoadRows;

// 従来と同じスコア・物理位置キーで採択境界を求め、物理順に圧縮する。
__device__ void compact_prefill_far_k(const uint64_t* ranking, int complete,
                                     int retained, int* map) {
  constexpr int lanes = 32;
  constexpr int waves = 256 / lanes;
  __shared__ unsigned histogram[waves * kSparseRadixBins];
  __shared__ uint64_t minima[waves], maxima[waves];
  __shared__ SparseCutoff cutoff;
  __shared__ int first_shift;
  __shared__ int counts[waves], run_counts[waves];
  const int tid = threadIdx.x, lane = tid % lanes, wave = tid / lanes;
  const int pinned = kSparseKvPrefixBlocks;
  uint64_t low = ~uint64_t{0}, high = 0;
  for (int i = pinned + tid; i < complete; i += blockDim.x) {
    const uint64_t key = ranking[i];
    low = key < low ? key : low;
    high = key > high ? key : high;
  }
#pragma unroll
  for (int offset = lanes / 2; offset > 0; offset /= 2) {
    const uint64_t a = SparseXorKey(low, offset), b = SparseXorKey(high, offset);
    low = a < low ? a : low;
    high = b > high ? b : high;
  }
  if (lane == 0) {
    minima[wave] = low;
    maxima[wave] = high;
  }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < waves; ++w) {
      low = minima[w] < low ? minima[w] : low;
      high = maxima[w] > high ? maxima[w] : high;
    }
    cutoff = {0, 0, retained - pinned};
    first_shift = low == high || retained == pinned ? -1 :
        ((63 - __clzll(low ^ high)) / kSparseRadixBits) * kSparseRadixBits;
  }
  __syncthreads();
  for (int shift = first_shift; shift >= 0; shift -= kSparseRadixBits) {
    if (tid < waves * kSparseRadixBins)
      histogram[tid] = 0;
    __syncthreads();
    const uint64_t prefix = cutoff.prefix, mask = cutoff.mask;
    for (int i = pinned + tid; i < complete; i += blockDim.x) {
      const uint64_t key = ranking[i];
      if ((key & mask) == prefix)
        atomicAdd(histogram + wave * kSparseRadixBins +
                  ((key >> shift) & kSparseRadixMask), 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int wanted = cutoff.wanted;
      for (int digit = kSparseRadixBins - 1; digit >= 0; --digit) {
        int count = 0;
        for (int w = 0; w < waves; ++w)
          count += histogram[w * kSparseRadixBins + digit];
        if (wanted <= count) {
          cutoff = {prefix | (static_cast<uint64_t>(digit) << shift),
                    mask | (static_cast<uint64_t>(kSparseRadixMask) << shift),
                    wanted == count ? 0 : wanted};
          break;
        }
        wanted -= count;
      }
    }
    __syncthreads();
    if (cutoff.wanted == 0)
      break;
  }

  const auto keep = [&](int block) {
    return block < complete && (block < pinned ||
        (retained > pinned && (ranking[block] & cutoff.mask) >= cutoff.prefix));
  };
  int position = 0, runs = 0;
  for (int base = 0; base < complete; base += blockDim.x) {
    const int block = base + tid;
    const bool selected = keep(block);
    const auto bitmap = static_cast<uint32_t>(__ballot(selected));
    if (lane == 0) {
      const uint32_t incoming = block != 0 && keep(block - 1);
      counts[wave] = __popc(bitmap);
      run_counts[wave] = __popc(bitmap & ~((bitmap << 1) | incoming));
    }
    __syncthreads();
    int index = position + __popc(bitmap & ((1u << lane) - 1u));
    for (int w = 0; w < waves; ++w) {
      if (w < wave)
        index += counts[w];
      position += counts[w];
      runs += run_counts[w];
    }
    if (selected)
      map[index + 1] = block;
    __syncthreads();
  }
  if (tid == 0)
    map[0] = runs > complete - retained ? 0 : retained;
}

// タイル先頭のクエリで古いブロックのK要約を採点する。確定済みの
// 完全ブロックだけを候補にし、先頭と直近は必ず残す。
template<bool Fine = false, bool Radix = false>
__global__ void select_prefill_far_k(PfArgs a, const __half* summary,
                                    int* maps, int sort_size, int budget,
                                    const __half* fine_summary = nullptr,
                                    int boundary = 0) {
  constexpr int max_budget_blocks = 256;
  constexpr int units = Fine ? kPrefillFarKvSubblocksPerBlock : 1;
  constexpr int max_refine_units = 2 * kPrefillFarKvMaxSubblockBoundary * units;
  extern __shared__ uint64_t ranking[];
  __shared__ int selected[max_budget_blocks];
  const int tile = blockIdx.x;
  const int head = blockIdx.y;
  const int first = (a.query_block_base + tile) * kPrefillFarKvQueryRows;
  const int pfirst = a.p0 + first;
  const int plast = a.p0 + min(a.U, first + kPrefillFarKvQueryRows) - 1;
  const auto [complete, retained] = PlanPrefillFarKvSelection({a.p0, pfirst, plast}, budget);
  const int tid = threadIdx.x;
  auto* map = maps + (tile * NKV + head) * (budget * units + 1);
  if (retained == 0) {
    if (tid == 0)
      map[0] = 0;
    return;
  }
  const int lane = tid & 31;
  const int dim = lane * 4;
  const int waves = blockDim.x / 32;
  float queries[3][4];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const auto* row = a.qn + (static_cast<size_t>(first) * NH + head * 3 + q) * HD;
#pragma unroll
    for (int d = 0; d < 4; ++d)
      queries[q][d] = __half2float(row[dim + d]);
  }
  const auto score_key = [&](const __half* bounds, int block) {
    const auto* bound = bounds + (static_cast<size_t>(block) * NKV + head) * 2 * HD;
    float low[4], high[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      low[d] = __half2float(bound[dim + d]);
      high[d] = __half2float(bound[HD + dim + d]);
    }
    float score = -INFINITY;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      float dot = 0.f;
#pragma unroll
      for (int d = 0; d < 4; ++d)
        dot = fmaf(queries[q][d], queries[q][d] >= 0.f ? high[d] : low[d], dot);
      score = fmaxf(score, wsum(dot));
    }
    return sparse_sort_key(__float_as_int(score), block);
  };
  const auto block_id = [](uint64_t key) {
    return static_cast<int>(0xffffffffu - static_cast<uint32_t>(key));
  };
  for (int block = tid / 32; block < sort_size; block += waves) {
    const auto key = block >= kSparseKvPrefixBlocks && block < complete
                         ? score_key(summary, block) : uint64_t{0};
    if (lane == 0)
      ranking[block] = key;
  }
  __syncthreads();
  if constexpr (Radix) {
    compact_prefill_far_k(ranking, complete, retained, map);
    return;
  }
  sort_sparse<uint64_t, false>(ranking, sort_size);
  if (tid < budget) {
    selected[tid] = tid < kSparseKvPrefixBlocks ? tid
                  : tid < retained
                      ? block_id(ranking[tid - kSparseKvPrefixBlocks])
                      : 0x7fffffff;
  }
  __syncthreads();
  if constexpr (Fine) {
    __shared__ uint64_t refined[max_refine_units];
    constexpr int word_bits = 32;
    constexpr int selector_waves = 256 / word_bits;
    __shared__ int2 wave_runs[selector_waves];
    __shared__ int wave_offsets[selector_waves];
    __shared__ int selected_count;
    // 採択境界の両側だけを同じクエリで細分化する。先頭の必読と上位は固定する。
    const int fixed = max(kSparseKvPrefixBlocks, retained - boundary);
    const int candidate_units = (min(complete, retained + boundary) - fixed) * units;
    const int refine_sort_size = candidate_units > 1 ? 1 << (32 - __clz(candidate_units - 1)) : 1;
    for (int i = tid / 32; i < refine_sort_size; i += waves) {
      uint64_t key = 0;
      if (i < candidate_units) {
        const int coarse = block_id(ranking[fixed - kSparseKvPrefixBlocks + i / units]);
        key = score_key(fine_summary, coarse * units + i % units);
      }
      if (lane == 0)
        refined[i] = key;
    }
    __syncthreads();
    sort_sparse<uint64_t, false>(refined, refine_sort_size);
    // 順位のLDS領域を採択ビットマップに再利用し、位置順のソートを省く。
    auto* coarse = reinterpret_cast<unsigned*>(ranking);
    const int coarse_words = (complete + word_bits - 1) / word_bits;
    const int fine_words = (complete * units + word_bits - 1) / word_bits;
    auto* fine = coarse + coarse_words;
    for (int i = tid; i < coarse_words + fine_words; i += blockDim.x)
      coarse[i] = 0;
    __syncthreads();
    if (tid < retained) {
      const int id = selected[tid];
      atomicOr(coarse + id / word_bits, 1u << (id % word_bits));
      const int first = id * units;
      if (tid < fixed)
        atomicOr(fine + first / word_bits, ((1u << units) - 1u) << (first % word_bits));
    }
    if (tid < (retained - fixed) * units) {
      const int id = block_id(refined[tid]);
      atomicOr(fine + id / word_bits, 1u << (id % word_bits));
    }
    __syncthreads();
    const auto count_runs = [&](const unsigned* bits, int words) {
      int runs = 0;
      for (int w = tid; w < words; w += blockDim.x) {
        const unsigned incoming = w == 0 ? 0 : bits[w - 1] >> (word_bits - 1);
        runs += __popc(bits[w] & ~((bits[w] << 1) | incoming));
      }
      return runs;
    };
    int coarse_runs = count_runs(coarse, coarse_words);
    int fine_runs = count_runs(fine, fine_words);
#pragma unroll
    for (int offset = word_bits / 2; offset > 0; offset /= 2) {
      coarse_runs += __shfl_down(coarse_runs, offset, word_bits);
      fine_runs += __shfl_down(fine_runs, offset, word_bits);
    }
    const int wave = tid / word_bits;
    if (lane == 0)
      wave_runs[wave] = {coarse_runs, fine_runs};
    __syncthreads();
    if (tid == 0) {
      for (int w = 1; w < selector_waves; ++w) {
        coarse_runs += wave_runs[w].x;
        fine_runs += wave_runs[w].y;
      }
      // 従来の全読み判定を維持し、細分化だけで区間切替が増えすぎる場合は256位置の採択に戻す。
      selected_count = coarse_runs > complete - retained ? 0
                     : fine_runs > complete - retained ? -retained * units
                                                       : retained * units;
      map[0] = abs(selected_count);
    }
    __syncthreads();
    if (selected_count == 0)
      return;
    const bool use_coarse = selected_count < 0;
    const unsigned* bitmap = use_coarse ? coarse : fine;
    const int words = use_coarse ? coarse_words : fine_words;
    const int per_thread = (words + blockDim.x - 1) / blockDim.x;
    const int from = tid * per_thread, to = min(words, from + per_thread);
    int count = 0;
    for (int w = from; w < to; ++w)
      count += __popc(bitmap[w]);
    int through = count;
#pragma unroll
    for (int offset = 1; offset < word_bits; offset *= 2) {
      const int earlier = __shfl_up(through, offset, word_bits);
      if (lane >= offset)
        through += earlier;
    }
    if (lane == word_bits - 1)
      wave_offsets[wave] = through;
    __syncthreads();
    int previous = through - count;
    for (int w = 0; w < wave; ++w)
      previous += wave_offsets[w];
    int at = 1 + previous * (use_coarse ? units : 1);
    for (int w = from; w < to; ++w) {
      for (unsigned bits = bitmap[w]; bits; bits &= bits - 1) {
        const int id = w * word_bits + __ffs(bits) - 1;
        if (use_coarse) {
#pragma unroll
          for (int part = 0; part < units; ++part)
            map[at++] = id * units + part;
        } else {
          map[at++] = id;
        }
      }
    }
    return;
  }
  // 位置順の隣接ブロックを、既存のLDSパイプラインで連続走査する。
  sort_sparse<int, true>(selected, budget);
  if (tid < retained)
    map[tid + 1] = selected[tid];
  if (tid == 0) {
    int runs = 1;
    for (int i = 1; i < retained; ++i)
      runs += selected[i] != selected[i - 1] + 1;
    // 細切れで読み出しを切り替える区間数が省略ブロック数を上回れば全読み。
    map[0] = runs > complete - retained ? 0 : retained;
  }
}

constexpr int kPrefillSelectorThreads = 256;
constexpr int kPrefillSelectorWaves = kPrefillSelectorThreads / 32;
constexpr int kPrefillMassAnchorStride = 32;
// FP32の内積・波面縮約と指数関数の丸めを保守側へ寄せる。
constexpr float kPrefillMassDotMargin = 0x1p-15f;
constexpr float kPrefillMassSumMargin = 1.0005f;

template<class Query>
__device__ float prefill_kept_mass_floor(const PfArgs& a, Query q,
                                        int head, int pos, int lane) {
  float m = a.sink[static_cast<size_t>(pos) * NH + head];
  float l = 1.f;
  for (int key = 0; key < kSparseKvPinnedWindowRows; key += kPrefillMassAnchorStride) {
    const auto* k = a.kc + static_cast<size_t>(key) * CELL + (head / 3) * HD + lane * 4;
    float dot = 0.f, magnitude = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float v = __half2float(k[d]);
      dot = fmaf(q[d], v, dot);
      magnitude = fmaf(fabsf(q[d]), fabsf(v), magnitude);
    }
    const float lo = wsum(dot) - kPrefillMassDotMargin * (1.f + wsum(magnitude));
    const float next = fmaxf(m, lo);
    l = l * __expf(m - next) + __expf(lo - next);
    m = next;
  }
  return m + logf(l) - (kPrefillMassSumMargin - 1.f);
}

__device__ __forceinline__ int prefill_far_rank_block(uint64_t key) {
  return static_cast<int>(0xffffffffu - static_cast<uint32_t>(key));
}

__device__ __forceinline__ float prefill_far_rank_score(uint64_t key) {
  const auto bits = static_cast<uint32_t>(key >> 32);
  return __uint_as_float(bits ^ ((bits >> 31) ? 0x80000000u : 0xffffffffu));
}

template<bool Adaptive, bool Multi, bool Exceptions = Multi>
__global__ __launch_bounds__(kPrefillSelectorThreads) void select_prefill_far_k_tuned(
    PfArgs a, const __half* summary, int* maps, int sort_size, int base_budget,
    int capacity, float omit_mass, bool protect_only) {
  static_assert(!Exceptions || Multi);
  constexpr int reps = Multi ? kPrefillFarKvRepresentatives : 1;
  constexpr int choices = kPrefillFarKvBudgetChoices;
  extern __shared__ uint64_t ranking[];
  auto* representative = reinterpret_cast<float*>(ranking + sort_size);
  __shared__ int selected[kPrefillFarKvMaxBudgetBlocks];
  __shared__ int retained, common;
  __shared__ float anchor[reps][3];
  __shared__ float mass_sum[choices][kPrefillSelectorWaves];
  __shared__ uint64_t exception[reps][kPrefillSelectorWaves];
  __shared__ int exception_block[reps];
  const int tile = blockIdx.x, head = blockIdx.y;
  const int first = (a.query_block_base + tile) * kPrefillFarKvQueryRows;
  const int last = min(a.U, first + kPrefillFarKvQueryRows) - 1;
  const PrefillFarKvQueryRange range{a.p0, a.p0 + first, a.p0 + last};
  const auto plan = PlanPrefillFarKvSelection(
      range, Adaptive ? PrefillFarKvBudgetForCandidate(base_budget, capacity, 0) : base_budget);
  auto* map = maps + (tile * NKV + head) * (capacity + 1);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
  if (plan.selected_blocks == 0) {
    if (tid == 0)
      map[0] = 0;
    return;
  }
  if constexpr (Multi && (Adaptive || !Exceptions)) {
    using AnchorQuery = float __attribute__((ext_vector_type(4)));
    // 波面が担当するQだけをレジスタへ直接読み、順位付け用の配列には
    // 動的な添字やアドレス参照を持ち込まない。
    for (int i = wave; i < reps * 3; i += kPrefillSelectorWaves) {
      const int r = i / 3, q = i % 3;
      const int pos = r == 0 ? first : r == 1 ? first + (last - first) / 2 : last;
      const auto* row = a.qn + (static_cast<size_t>(pos) * NH + head * 3 + q) * HD + lane * 4;
      const AnchorQuery query{__half2float(row[0]), __half2float(row[1]),
                              __half2float(row[2]), __half2float(row[3])};
      const float lower = prefill_kept_mass_floor(a, query, head * 3 + q, pos, lane);
      if (lane == 0)
        anchor[r][q] = lower;
    }
    __syncthreads();
  }
  const int offsets[] = {first, first + (last - first) / 2, last};
  float queries[reps][3][4];
#pragma unroll
  for (int r = 0; r < reps; ++r) {
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      const auto* row = a.qn + (static_cast<size_t>(offsets[r]) * NH + head * 3 + q) * HD;
#pragma unroll
      for (int d = 0; d < 4; ++d)
        queries[r][q][d] = __half2float(row[lane * 4 + d]);
    }
  }
  if constexpr (Adaptive && !Multi) {
    // 実スコアで評価した必読の先頭キーとsinkの質量を、分母の下限にする。
    for (int i = wave; i < reps * 3; i += kPrefillSelectorWaves) {
      const int r = i / 3, q = i % 3;
      const float lower = prefill_kept_mass_floor(
          a, static_cast<const float*>(queries[r][q]), head * 3 + q, offsets[r], lane);
      if (lane == 0)
        anchor[r][q] = lower;
    }
    __syncthreads();
  }
  for (int block = wave; block < sort_size; block += kPrefillSelectorWaves) {
    uint64_t key = 0;
    if (block >= kSparseKvPrefixBlocks && block < plan.candidate_blocks) {
      const auto* bound = summary + (static_cast<size_t>(block) * NKV + head) * 2 * HD;
      float low[4], high[4], abs_bound[4];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        low[d] = __half2float(bound[lane * 4 + d]);
        high[d] = __half2float(bound[HD + lane * 4 + d]);
        if constexpr (Adaptive)
          abs_bound[d] = fmaxf(fabsf(low[d]), fabsf(high[d]));
      }
      float score = -INFINITY;
#pragma unroll
      for (int r = 0; r < reps; ++r) {
        float rep_score = -INFINITY;
#pragma unroll
        for (int q = 0; q < 3; ++q) {
          float dot = 0.f, magnitude = 0.f;
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const float x = queries[r][q][d];
            dot = fmaf(x, x >= 0.f ? high[d] : low[d], dot);
            if constexpr (Adaptive)
              magnitude = fmaf(fabsf(x), abs_bound[d], magnitude);
          }
          float upper = wsum(dot);
          if constexpr (Adaptive)
            upper += kPrefillMassDotMargin * (1.f + wsum(magnitude)) - anchor[r][q];
          else if constexpr (Multi && !Exceptions)
            upper -= anchor[r][q];
          rep_score = fmaxf(rep_score, upper);
        }
        score = fmaxf(score, rep_score);
        if constexpr (Exceptions)
          if (lane == 0)
            representative[r * sort_size + block] = rep_score;
      }
      key = sparse_sort_key(__float_as_int(score), block);
    }
    if (lane == 0)
      ranking[block] = key;
  }
  __syncthreads();
  sort_sparse<uint64_t, false>(ranking, sort_size);
  constexpr int reserve = Exceptions ? reps : 0;
  if constexpr (Adaptive) {
    int counts[choices];
#pragma unroll
    for (int c = 0; c < choices; ++c)
      counts[c] = PlanPrefillFarKvSelection(
          range, PrefillFarKvBudgetForCandidate(base_budget, capacity, c)).selected_blocks;
    float partial[choices] = {};
    for (int i = tid; i < plan.candidate_blocks - kSparseKvPrefixBlocks;
         i += kPrefillSelectorThreads) {
      const float score = prefill_far_rank_score(ranking[i]);
      // ハイ側の飽和は採用不能な値（256）であり、expのオーバーフローを避ける。
      const float term = kSparseKvBlock * __expf(fminf(score, 0.f));
#pragma unroll
      for (int c = 0; c < choices; ++c)
        if (i + kSparseKvPrefixBlocks >= max(kSparseKvPrefixBlocks, counts[c] - reserve))
          partial[c] += term;
    }
#pragma unroll
    for (int c = 0; c < choices; ++c) {
      const float total = wsum(partial[c]);
      if (lane == 0)
        mass_sum[c][wave] = total;
    }
    __syncthreads();
    if (tid == 0) {
      retained = 0;
      for (int c = 0; c < choices; ++c) {
        float sum = 0.f;
        for (int w = 0; w < kPrefillSelectorWaves; ++w)
          sum += mass_sum[c][w];
        if (counts[c] != 0 && FitsPrefillOmittedMass(sum * kPrefillMassSumMargin, omit_mass)) {
          retained = counts[c];
          break;
        }
      }
      common = max(kSparseKvPrefixBlocks, retained - reserve);
    }
  } else if (tid == 0) {
    retained = plan.selected_blocks;
    common = max(kSparseKvPrefixBlocks, retained - reserve);
  }
  __syncthreads();
  if (retained == 0) {
    if (tid == 0)
      map[0] = 0;
    return;
  }
  if (tid < common) {
    int id = tid;
    if (tid >= kSparseKvPrefixBlocks) {
      id = prefill_far_rank_block(ranking[tid - kSparseKvPrefixBlocks]);
      if constexpr (Exceptions)
#pragma unroll
        for (int r = 0; r < reps; ++r)
          representative[r * sort_size + id] = -INFINITY;
    }
    selected[tid] = id;
  }
  if constexpr (Exceptions) {
    __syncthreads();
    // 代表位置ごとに共通集合から漏れた最大1件を選ぶ。
#pragma unroll
    for (int r = 0; r < reps; ++r) {
      uint64_t best = 0;
      for (int block = tid + kSparseKvPrefixBlocks; block < plan.candidate_blocks;
           block += kPrefillSelectorThreads) {
        const float score = representative[r * sort_size + block];
        if (score != -INFINITY)
          best = max(best, sparse_sort_key(__float_as_int(score), block));
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        const auto lo = __shfl_xor(static_cast<uint32_t>(best), offset, 32);
        const auto hi = __shfl_xor(static_cast<uint32_t>(best >> 32), offset, 32);
        best = max(best, (static_cast<uint64_t>(hi) << 32) | lo);
      }
      if (lane == 0)
        exception[r][wave] = best;
    }
    __syncthreads();
    if (tid == 0) {
      int count = common;
      for (int r = 0; r < reps; ++r) {
        uint64_t best = 0;
        for (int w = 0; w < kPrefillSelectorWaves; ++w)
          best = max(best, exception[r][w]);
        const int chosen = best ? prefill_far_rank_block(best) : -1;
        exception_block[r] = chosen;
        bool duplicate = false;
        for (int p = 0; p < r; ++p)
          duplicate |= exception_block[p] == chosen;
        if (chosen >= 0 && count < retained && !duplicate)
          selected[count++] = chosen;
        else if (!duplicate)
          exception_block[r] = -1;
      }
      // 複数の代表が同じ例外を選んだ分は、次位の共通ブロックで埋める。
      for (int rank = common - kSparseKvPrefixBlocks; count < retained; ++rank) {
        const int block = prefill_far_rank_block(ranking[rank]);
        bool chosen = false;
        for (int r = 0; r < reps; ++r)
          chosen |= exception_block[r] == block;
        if (!chosen)
          selected[count++] = block;
      }
    }
    __syncthreads();
  }
  // 採用集合の位置順はビットマップから直接生成し、2回目の全ソートを避ける。
  auto* bitmap = reinterpret_cast<unsigned*>(ranking);
  constexpr int bitmap_bits = 32;
  const int words = (plan.candidate_blocks + bitmap_bits - 1) / bitmap_bits;
  __syncthreads();
  for (int i = tid; i < words; i += kPrefillSelectorThreads)
    bitmap[i] = 0;
  __syncthreads();
  if (tid < retained) {
    const unsigned id = selected[tid];
    atomicOr(bitmap + id / bitmap_bits, 1u << (id % bitmap_bits));
  }
  __syncthreads();
  for (int word = tid; word < words; word += kPrefillSelectorThreads) {
    int at = 1;
    for (int p = 0; p < word; ++p)
      at += __popc(bitmap[p]);
    for (unsigned bits = bitmap[word]; bits; bits &= bits - 1) {
      const int id = word * bitmap_bits + __ffs(bits) - 1;
      unsigned mask = 0;
      if constexpr (Exceptions) {
        // 128行のCTA内で、0–47、48–79、80–127 のクエリ波面だけが例外を読む。
        constexpr unsigned groups[] = {0x07, 0x18, 0xe0};
#pragma unroll
        for (int r = 0; r < reps; ++r)
          if (exception_block[r] == id)
            mask |= groups[r];
      }
      map[at++] = EncodePrefillFarKvBlock(id, mask);
    }
  }
  if (tid == 0) {
    int runs = 0;
    unsigned incoming = 0;
    for (int i = 0; i < words; ++i) {
      const unsigned bits = bitmap[i];
      runs += __popc(bits & ~((bits << 1) | incoming));
      incoming = bits >> (bitmap_bits - 1);
    }
    map[0] = !protect_only && runs > plan.candidate_blocks - retained ? 0 : retained;
  }
}

__global__ void trace_prefill_far_k(PfArgs a, int count, bool protect_only) {
  int selected = 0, runs = 0, omitted = 0, exceptions = 0;
  int budget_hist[3] = {};
  for (int i = 0; i < count; ++i) {
    const int* map = a.far_kv_map + i * a.far_kv_map_stride;
    if (map[0] == 0)
      continue;
    ++selected;
    const int first = (a.query_block_base + i / NKV) * kPrefillFarKvQueryRows;
    const int last = min(a.U, first + kPrefillFarKvQueryRows) - 1;
    const int complete =
        PlanPrefillFarKvSelection({a.p0, a.p0 + first, a.p0 + last},
                                  a.far_kv_map_stride - 1).candidate_blocks;
    omitted += complete - map[0];
    const int budget = (map[0] + (a.p0 + last) / kSparseKvBlock + 1 - complete) *
                       kSparseKvBlock;
    if (budget == 16384)
      ++budget_hist[0];
    else if (budget == 32768)
      ++budget_hist[1];
    else if (budget == 65536)
      ++budget_hist[2];
    ++runs;
    for (int b = 1; b <= map[0]; ++b) {
      const int id = PrefillFarKvBlockId(map[b]);
      exceptions += id != map[b];
      if (b > 1)
        runs += id != PrefillFarKvBlockId(map[b - 1]) + 1;
    }
  }
  printf("inkling2: prefill-far-kv pos=%d rows=%d budget=%d selected=%d "
         "groups=%d skipped_blocks=%d runs=%d dense_groups=%d "
         "budget16k_groups=%d budget32k_groups=%d budget64k_groups=%d "
         "exception_blocks=%d unprotected_blocks=%d\n",
         a.p0, a.U, (a.far_kv_map_stride - 1) * kSparseKvBlock, selected,
         count, protect_only ? 0 : omitted, runs, count - selected, budget_hist[0],
         budget_hist[1], budget_hist[2], exceptions, protect_only ? omitted : 0);
}

__global__ void trace_prefill_far_subblocks(PfArgs a, int count) {
  constexpr int parts = kPrefillFarKvSubblocksPerBlock;
  int selected = 0, partial = 0, runs = 0, skipped = 0;
  for (int i = 0; i < count; ++i) {
    const int* map = a.far_kv_map + i * a.far_kv_map_stride;
    if (map[0] == 0)
      continue;
    ++selected;
    const int first = (a.query_block_base + i / NKV) * kPrefillFarKvQueryRows;
    const int last = min(a.U, first + kPrefillFarKvQueryRows) - 1;
    const int complete = PlanPrefillFarKvSelection(
        {a.p0, a.p0 + first, a.p0 + last}, (a.far_kv_map_stride - 1) / parts).candidate_blocks;
    skipped += complete * parts - map[0];
    int previous = -2, in_block = 0;
    for (int b = 1; b <= map[0]; ++b) {
      const int id = map[b];
      runs += id != previous + 1;
      if (b != 1 && id / parts != previous / parts) {
        partial += in_block < parts;
        in_block = 0;
      }
      ++in_block;
      previous = id;
    }
    partial += in_block < parts;
  }
  printf("inkling2: prefill-far-subblocks pos=%d rows=%d selected=%d groups=%d "
         "partial_blocks=%d skipped_subblocks=%d runs=%d dense_groups=%d\n",
         a.p0, a.U, selected, count, partial, skipped, runs, count - selected);
}

template <bool ToPacked>
__global__ void k_transpose_prefill_far_v(uint16_t* value, int first) {
  constexpr int rows = kPrefillFarVTileRows;
  constexpr int elements = rows * CELL;
  // Writes may overlap any input row. One workgroup first captures the entire tile.
  __shared__ uint16_t tile[elements];
  uint16_t* const base = value + (static_cast<size_t>(first) + blockIdx.x * rows) * CELL;
  for (int index = threadIdx.x; index < elements; index += blockDim.x)
    tile[index] = base[index];
  __syncthreads();
  for (int index = threadIdx.x; index < elements; index += blockDim.x) {
    const int source = ToPacked ? index % rows * CELL + index / rows
                                : index % CELL * rows + index / CELL;
    base[index] = tile[source];
  }
}

// 確定済み V を [tile][head][channel][key] に並べ、変換時の半精度ビットを保つ。
__global__ void k_pack_prefill_far_v(const uint16_t* value, uint4* packed,
                                      int first, int vectors) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= vectors)
    return;
  constexpr int row_vectors = CELL;
  const int channel = index % row_vectors;
  const int block = index / row_vectors;
  const int tile = block / (kPrefillFarVTileRows / kFarVLoadRows);
  const int offset = block % (kPrefillFarVTileRows / kFarVLoadRows);
  const int key = first + tile * kPrefillFarVTileRows + offset * kFarVLoadRows;
  uint32_t u[kFarVLoadRows / 2];
#pragma unroll
  for (int pair = 0; pair < kFarVLoadRows / 2; ++pair) {
    const auto at = static_cast<size_t>(key + pair * 2) * CELL + channel;
    u[pair] = static_cast<uint32_t>(value[at]) |
              (static_cast<uint32_t>(value[at + CELL]) << 16);
  }
  packed[(static_cast<size_t>(key / kPrefillFarVTileRows) * CELL + channel) *
             (kPrefillFarVTileRows / kFarVLoadRows) + offset] =
      uint4{u[0], u[1], u[2], u[3]};
}

// 元のVはFP16で保持し、遠方で参照する8行ぶんを連続する8バイトへ置く。
template<bool SourceTransposed>
__global__ void k_pack_prefill_far_v8(const uint16_t* value, uint2* packed,
                                     int first, int vectors) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= vectors)
    return;
  constexpr int groups = kPrefillFarVTileRows / kFarVLoadRows;
  const int channel = index % CELL;
  const int group = index / CELL;
  const int key = first + group * kFarVLoadRows;
  const size_t dst = (static_cast<size_t>(key / kPrefillFarVTileRows) * CELL + channel) *
                     groups + group % groups;
  uint32_t transposed[4];
  if constexpr (SourceTransposed) {
    const uint4 v = reinterpret_cast<const uint4*>(value)[dst];
    transposed[0] = v.x;
    transposed[1] = v.y;
    transposed[2] = v.z;
    transposed[3] = v.w;
  }
  uint32_t words[2] = {};
#pragma unroll
  for (int j = 0; j < kFarVLoadRows; ++j) {
    uint16_t value_bits;
    if constexpr (SourceTransposed)
      value_bits = static_cast<uint16_t>(transposed[j / 2] >> (16 * (j % 2)));
    else
      value_bits = value[static_cast<size_t>(key + j) * CELL + channel];
    words[j / 4] |= DenseE4m3StorageByte(
        EncodeDenseE4m3<kDenseE4m3ValueScale>(value_bits)) << (8 * (j % 4));
  }
  packed[dst] = make_uint2(words[0], words[1]);
}
__device__ __forceinline__ uint32_t as_u32(v2h v) {
  return __builtin_bit_cast(uint32_t, v);
}
}  // namespace ia

namespace ia {
// shfl_xor(v, 16) across the half-waves without LDS.
__device__ __forceinline__ uint32_t xor16u(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false,
                                      false);
}
__device__ __forceinline__ float xor16f(float v) {
  return __builtin_bit_cast(float, xor16u(__builtin_bit_cast(uint32_t, v)));
}
}  // namespace ia

// Prefill flash attention: a block of NTT query tiles x 3 heads (one KV head)
// shares each K/V tile, the next tile's rows are loaded while this one
// computes (double-buffered LDS, one barrier per KT keys), and the
// probability exchange between half-waves uses permlanex16 / v_perm. The
// online softmax steps over 16 keys from the block's first key (0 on global
// layers, the window's start on window layers).
enum class PrefillRange { Full, Far, Near };
template<int NTT, int KT, bool BoundEdgeRegisters = false,
         bool PackProbabilities = false, PrefillRange Range = PrefillRange::Full,
         bool SkipFarClamp = false, bool SkipFarModulo = false,
         bool CarrySoftmax = false, int FarQueryOffset = -1, bool SplitCarryLoop = false,
         bool GroupKvQueries = false, bool PackedFarV = false,
         bool SegmentFarV = false, int FarQkMode = 0, int FarPvMode = 0,
         bool Canonical = false, bool SparsePrefill = false,
         bool LateV = false, bool FarV8 = false, bool SubgroupFarKv = false,
         bool LateVTile32 = false, bool FineSparsePrefill = false>
__global__ __launch_bounds__(NTT * 96) void attn_prefill_db(PfArgs a) {
  using namespace ia;
  constexpr bool far = Range == PrefillRange::Far;
  constexpr bool near = Range == PrefillRange::Near;
  static_assert(far || (!SkipFarClamp && !SkipFarModulo));
  static_assert(!CarrySoftmax || Range == PrefillRange::Full);
  static_assert(!SplitCarryLoop || CarrySoftmax);
  static_assert(!GroupKvQueries || (CarrySoftmax && NTT == 8));
  static_assert(!Canonical || !PackedFarV);
  static_assert(!SegmentFarV || PackedFarV);
  static_assert(!SparsePrefill || (NTT * 16 == kPrefillFarKvQueryRows &&
                 kSparseKvBlock % KT == 0 && SplitCarryLoop && !SegmentFarV &&
                 !Canonical));
  static_assert(!SubgroupFarKv || (SparsePrefill && !LateV));
  static_assert(!FineSparsePrefill || (SparsePrefill && !SubgroupFarKv && !LateV && !FarV8));
  static_assert(!LateVTile32 || (LateV && KT == 32));
  static_assert(FarQkMode == 0 || (SplitCarryLoop && BoundEdgeRegisters && KT == 32));
  static_assert(FarPvMode == 0 ||
                (FarQkMode == 0 && SplitCarryLoop && BoundEdgeRegisters && KT == 32));
  static_assert(!(LateV || FarV8) ||
                (SplitCarryLoop && BoundEdgeRegisters &&
                 KT == kPrefillFarVTileRows && !Canonical && FarQkMode == 0 &&
                 FarPvMode == 0));
  bool preserve_fp32_denormals = false;
  if constexpr (FarPvMode == 1) {
    // MODE.FP_DENORM[1:0] (bits 4–5) の 3 は FP32 の入出力を保持する。
    constexpr unsigned kReadFp32DenormMode = 1 | (4 << 6) | (1 << 11);
    preserve_fp32_denormals =
        __builtin_amdgcn_s_getreg(kReadFp32DenormMode) == 3;
  }
  constexpr int kPartitionQueries = 128;
  constexpr int kQueriesPerBlock = 16 * NTT;
  constexpr bool subpartition_far = far && kQueriesPerBlock < kPartitionQueries;
  constexpr bool fixed_far_offset = FarQueryOffset >= 0;
  static_assert(!fixed_far_offset ||
                (subpartition_far && FarQueryOffset + kQueriesPerBlock <= kPartitionQueries));
  constexpr int PF_KT = KT, PF_VS = KT + 8;
  constexpr int NT = NTT * 96;
  __shared__ __attribute__((aligned(16))) __half sK2[2][PF_KT][PF_KS];
  __shared__ __attribute__((aligned(16))) __half sVt2[2][HD][PF_VS];
  // Rows d0 .. d0 + BTR - 1 of the relative-bias table: every distance a key
  // tile meets (the same values bias_dot reads from global memory).
  constexpr int BTR = 16 * NTT + PF_KT;
  __shared__ __attribute__((aligned(16))) __half sB2[2][far ? 1 : BTR][RD];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int kvh = blockIdx.y;
  int query_block = blockIdx.x;
  if constexpr (GroupKvQueries) {
    const int blocks = gridDim.x / kPrefillKvHeads;
    const int width = a.kv_query_group;
    const int span = width * kPrefillKvHeads;
    const int group = blockIdx.x / span;
    const int first = group * width;
    const int count = min(width, blocks - first);
    const int within = blockIdx.x % span;
    // 末尾の束も実在するクエリ区間だけ起動し、各KVヘッドの担当を重複させない。
    kvh = within / count;
    query_block = first + within % count;
  }
  query_block += a.query_block_base;
  const int hh = w % 3, tt = w / 3, h = kvh * 3 + hh;
  const int q16 = lane & 15, half = lane >> 4;
  // 遠方側のブロックを細分しても、直近側と同じ128クエリ単位の分割位置を使う。
  const int partition_base = fixed_far_offset ? query_block * kPartitionQueries
      : subpartition_far ? (query_block / 2) * kPartitionQueries
                         : query_block * kQueriesPerBlock;
  const int tbase = fixed_far_offset ? partition_base + FarQueryOffset
      : subpartition_far ? partition_base + (query_block % 2) * kQueriesPerBlock
                         : partition_base;
  const int tb = tbase + tt * 16;
  const int t = tb + q16;
  const int query_end = subpartition_far ? min(a.U, partition_base + kPartitionQueries)
                                         : a.U;
  if constexpr (subpartition_far) {
    if (tbase >= query_end)
      return;
  }
  const bool rowvalid = t < query_end;
  const int tcl = min(t, query_end - 1);
  const int posq = rowvalid ? a.p0 + t : -1;
  const int pfirst = a.p0 + tbase;
  const int plast = min(a.p0 + query_end - 1, a.p0 + tbase + kQueriesPerBlock - 1);
  // 遠方側の最後のキーと、このブロックの先頭クエリの距離が WIN 以上。
  const int far_end = max(0, a.p0 + partition_base - (WIN - 1));
  const int* block_map = nullptr;
  int selected_tiles = 0;
  int skipped_tiles = 0;
  constexpr int tiles_per_sparse_unit =
      (FineSparsePrefill ? kPrefillFarKvSubblock : kSparseKvBlock) / PF_KT;
  if constexpr (SparsePrefill) {
    block_map = a.far_kv_map +
        ((query_block - a.query_block_base) * NKV + kvh) * a.far_kv_map_stride;
    const int selected = block_map[0];
    if (selected != 0) {
      constexpr int units_per_block = FineSparsePrefill ? kPrefillFarKvSubblocksPerBlock : 1;
      const int complete =
          PlanPrefillFarKvSelection({a.p0, pfirst, plast},
                                    (a.far_kv_map_stride - 1) / units_per_block).candidate_blocks;
      selected_tiles = selected * tiles_per_sparse_unit;
      skipped_tiles = complete * (kSparseKvBlock / PF_KT) - selected_tiles;
    }
  }
  // 選択済み遠方と未変更の末尾を、一つのLDSパイプラインで位置順に流す。
  const auto physical_tile = [&](int tile) {
    if constexpr (SparsePrefill) {
      if (tile < selected_tiles) {
        const int entry = block_map[1 + tile / tiles_per_sparse_unit];
        const int id = SubgroupFarKv ? PrefillFarKvBlockId(entry) : entry;
        return id * tiles_per_sparse_unit + tile % tiles_per_sparse_unit;
      }
      return tile + skipped_tiles;
    }
    return tile;
  };
  const int far_tiles = far_end / PF_KT - skipped_tiles;
  if constexpr (far) {
    if (far_tiles == 0)
      return;
  }

  v16h bq[8];
  {
    const uint4* qp = (const uint4*)(a.qn + ((size_t)tcl * NH + h) * HD);
#pragma unroll
    for (int s = 0; s < 8; s++)
      bq[s] = cat16(qp[2 * s], qp[2 * s + 1]);
  }
  v2h rp[8];
  {
    const float2* rq = (const float2*)(a.rn + ((size_t)tcl * NH + h) * RD);
#pragma unroll
  for (int c = 0; c < (far ? 0 : 8); c++) {
      float2 f = rq[c];
      rp[c][0] = (h16)f.x;
      rp[c][1] = (h16)f.y;
    }
  }
  float m = far ? -INFINITY : rowvalid ? a.sink[(size_t)t * NH + h] : 0.f;
  float l = !far && (half == 0) ? 1.f : 0.f;
  v8f acc[8];
#pragma unroll
  for (int d = 0; d < 8; d++)
    acc[d] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

  const uint32_t sel_lo = half ? 0x01000504u : 0x05040100u;
  const uint32_t sel_hi = half ? 0x03020706u : 0x07060302u;
  // The 16-key steps start at multiples of 16 (absolute positions), so a
  // row's softmax steps do not depend on where its prompt chunk starts.
  const bool swa = Range == PrefillRange::Full && !BoundEdgeRegisters && a.swa;
  const int kfirst = swa ? max(0, pfirst - (WIN - 1)) & ~15 : 0;
  const int first_tile = near ? far_tiles : 0;
  const int end_tile =
      far ? far_tiles : (plast - kfirst + PF_KT) / PF_KT - skipped_tiles;
  const int wmin = a.p0 + tb, wmax = a.p0 + tb + 15;

  // Tile t + 1's K / V / bias rows are loaded into registers while tile t
  // computes, and written to the other LDS buffer after it: one barrier per
  // tile.
  constexpr int NK = (PF_KT * 16 + NT - 1) / NT, NV = (PF_KT * 8 + NT - 1) / NT;
  // 境界で先にLDSへ書く経路では、KをVのロード中までレジスタに保持しない。
  constexpr bool stage_k_directly = BoundEdgeRegisters && (subpartition_far || CarrySoftmax);
  static_assert(!PackedFarV ||
                (stage_k_directly && SplitCarryLoop && PF_KT == kPrefillFarVTileRows));
  enum class VStage { Runtime, Raw, Packed };
  using RuntimeV = std::integral_constant<VStage, VStage::Runtime>;
  using RawV = std::integral_constant<VStage, VStage::Raw>;
  using PackedV = std::integral_constant<VStage, VStage::Packed>;
  const int packed_end = min(far_tiles, a.far_v_end / PF_KT);
  const auto packed_far = [&](int tile) {
    return PackedFarV && tile < far_tiles && physical_tile(tile) < a.far_v_end / PF_KT;
  };
  const auto delayed_far = [&](int tile) {
    if constexpr (LateV)
      return tile < far_tiles && physical_tile(tile) * PF_KT >= WIN;
    return false;
  };
  constexpr int kGuardWordBits = 32, kGuardWords = 32;
  __shared__ uint32_t v8_guard_bits[FarV8 ? kGuardWords : 1];
  const int* v8_guard = nullptr;
  int v8_guard_count = 0;
  const auto lower_guard_index = [&](int block) {
    int lo = 0, hi = v8_guard_count;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (PrefillFarKvBlockId(v8_guard[1 + mid]) < block)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  };
  if constexpr (FarV8) {
    if (a.far_v8 != nullptr && a.far_kv_map != nullptr) {
      v8_guard = a.far_kv_map +
          ((query_block - a.query_block_base) * NKV + kvh) * a.far_kv_map_stride;
      v8_guard_count = v8_guard[0];
    }
    // 各32キーの反復で重要ブロック表を検索せず、最初に1語ずつ作る。
    if (tid < kGuardWords) {
      const int first = tid * kGuardWordBits;
      uint32_t bits = 0;
      for (int i = lower_guard_index(first); i < v8_guard_count; ++i) {
        const int offset = PrefillFarKvBlockId(v8_guard[1 + i]) - first;
        if (offset >= kGuardWordBits)
          break;
        bits |= uint32_t{1} << offset;
      }
      v8_guard_bits[tid] = bits;
    }
    __syncthreads();
  }
  const auto compressed_far = [&](int tile) {
    if constexpr (FarV8) {
      if (tile >= far_tiles || v8_guard_count <= 0)
        return false;
      const int position = physical_tile(tile) * PF_KT;
      if (position < WIN || position + PF_KT > a.far_v8_end)
        return false;
      const int block = position / kSparseKvBlock;
      const int word = block / kGuardWordBits;
      if (word < kGuardWords)
        return ((v8_guard_bits[word] >> (block % kGuardWordBits)) & 1u) == 0;
      const int rank = lower_guard_index(block);
      return rank == v8_guard_count || PrefillFarKvBlockId(v8_guard[1 + rank]) != block;
    }
    return false;
  };
  unsigned v_drop_trials = 0, v_dropped = 0, v_loads = 0, v8_loads = 0;
  float omitted_v_mass = 0.f;
  const auto direct_v = [&]<int Rows>(int physical, int b, int first, bool fp8) {
    constexpr int vectors = HD * Rows / kFarVLoadRows;
    constexpr int vectors_per_channel = PF_KT / kFarVLoadRows;
#pragma unroll
    for (int p = 0; p < (vectors + NT - 1) / NT; ++p) {
      const int index = p * NT + tid;
      if (index < vectors) {
        const int channel = index / (Rows / kFarVLoadRows);
        const int offset = first / kFarVLoadRows + index % (Rows / kFarVLoadRows);
        const auto src = (static_cast<size_t>(physical) * CELL + kvh * HD + channel) *
                         vectors_per_channel + offset;
        auto* dst = reinterpret_cast<uint4*>(&sVt2[b][channel][offset * kFarVLoadRows]);
        if constexpr (FarV8) {
          if (fp8) {
            const uint2 word = reinterpret_cast<const uint2*>(a.far_v8)[src];
            const uint2 lo = DecodeDenseE4m3x4<kDenseE4m3ValueScale>(word.x);
            const uint2 hi = DecodeDenseE4m3x4<kDenseE4m3ValueScale>(word.y);
            *dst = make_uint4(lo.x, lo.y, hi.x, hi.y);
            continue;
          }
        }
        if constexpr (PackedFarV)
          *dst = reinterpret_cast<const uint4*>(a.far_v)[src];
      }
    }
  };
  const auto write_v_pair = [&](int b, int c, int kp, uint4 v0, uint4 v1) {
    auto* dst = reinterpret_cast<uint32_t*>(&sVt2[b][c * 8][2 * kp]);
    constexpr int RS = PF_VS / 2;
    const uint32_t x0[4] = {v0.x, v0.y, v0.z, v0.w},
                   x1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      dst[(2 * e) * RS] = (x0[e] & 0xffffu) | (x1[e] << 16);
      dst[(2 * e + 1) * RS] = (x0[e] >> 16) | (x1[e] & 0xffff0000u);
    }
  };
  const auto load_late_v = [&]<int Rows>(int tile, int b, int first) {
    const int physical = physical_tile(tile);
    const bool fp8 = compressed_far(tile);
    if constexpr (FarV8) {
      if (a.far_v_tuning_counts != nullptr && tid == 0) {
        ++v_loads;
        v8_loads += fp8;
      }
    }
    if (fp8 || packed_far(tile)) {
      direct_v.template operator()<Rows>(physical, b, first, fp8);
    } else if (tid < Rows * 8) {
      const int kp = tid >> 4, c = tid & 15;
      const auto at =
          static_cast<size_t>(kfirst + physical * PF_KT + first + 2 * kp) * CELL +
          kvh * HD + c * 8;
      const uint4 v0 = *reinterpret_cast<const uint4*>(a.vc + at);
      const uint4 v1 = *reinterpret_cast<const uint4*>(a.vc + at + CELL);
      write_v_pair(b, c, first / 2 + kp, v0, v1);
    }
  };
  uint4 rk[NK], rv[NV][2], rb;
  const auto k_channel = [](int key, int channel) {
    if constexpr (FarQkMode == 3)
      return channel ^ (((key >> 1) & 3) * 16);
    else
      return channel;
  };
  auto gload = [&](int tile, int b, auto stage) {
    constexpr VStage vstage = decltype(stage)::value;
    const int physical = physical_tile(tile);
    const int kbase = kfirst + physical * PF_KT;
    const int d0 = pfirst - (kbase + PF_KT - 1);
    // 遠方の全タイルは有効な絶対位置に収まる。
    const auto kv_pos = [&](int pos) {
      if constexpr (!SkipFarClamp)
        pos = min(pos, plast);
      if constexpr (SkipFarModulo)
        return pos;
      else
        return pos % a.cap;
    };
    const auto load = [&](const __half* base, int pos, int channel) {
      if constexpr (Canonical)
        return ReadFullKv8(ReadFullKvRow(base, pos), kvh, channel);
      else
        return *reinterpret_cast<const uint4*>(base + static_cast<size_t>(pos) * CELL +
                                               kvh * HD + channel);
    };
#pragma unroll
    for (int j = 0; j < NK; j++) {
      const int idx = tid + j * NT;
      if (idx < PF_KT * 16) {
        const int key = idx >> 4, c = idx & 15;
        const int pos = kv_pos(kbase + key);
        const uint4 k = load(a.kc, pos, c * 8);
        if constexpr (stage_k_directly)
          *(uint4*)&sK2[b][key][k_channel(key, c * 8)] = k;
        else
          rk[j] = k;
      }
    }
    if constexpr (LateV)
      if (delayed_far(tile))
        return true;
    if constexpr (FarV8) {
      const bool fp8 = compressed_far(tile);
      if (a.far_v_tuning_counts != nullptr && tid == 0 && tile < far_tiles) {
        ++v_loads;
        v8_loads += fp8;
      }
      if (fp8) {
        direct_v.template operator()<PF_KT>(physical, b, 0, true);
        return true;
      }
    }
    if constexpr (PackedFarV && vstage != VStage::Raw) {
      if (vstage == VStage::Packed ||
          (tile < far_tiles && physical < a.far_v_end / PF_KT)) {
        constexpr int vectors_per_channel = PF_KT / kFarVLoadRows;
        constexpr int vectors = HD * vectors_per_channel;
#pragma unroll
        for (int p = 0; p < (vectors + NT - 1) / NT; ++p) {
          const int index = p * NT + tid;
          if (index < vectors) {
            const int channel = index / vectors_per_channel;
            const int offset = index % vectors_per_channel;
            const auto src = (static_cast<size_t>(physical) * CELL + kvh * HD + channel) *
                                 vectors_per_channel + offset;
            *(uint4*)&sVt2[b][channel][offset * kFarVLoadRows] =
                reinterpret_cast<const uint4*>(a.far_v)[src];
          }
        }
        return true;
      }
    }
#pragma unroll
    for (int j = 0; j < NV; j++) {
      const int idx = tid + j * NT;
      if (idx < (PF_KT / 2) * 16) {
        const int kp = idx >> 4, c = idx & 15;
        const int p0_ = kv_pos(kbase + 2 * kp),
                  p1_ = kv_pos(kbase + 2 * kp + 1);
        rv[j][0] = load(a.vc, p0_, c * 8);
        rv[j][1] = load(a.vc, p1_, c * 8);
      }
    }
    if (!far && (!CarrySoftmax || tile >= far_tiles) && tid < BTR * 2) {
      const int row = tid >> 1, hf = tid & 1, d = d0 + row;
      if (d >= 0 && d < WIN)
        rb = *(const uint4*)(a.bt + (size_t)d * RD + hf * 8);
    }
    return false;
  };
  auto store = [&](int tile, int b) {
    const int kbase = kfirst + physical_tile(tile) * PF_KT;
    const int d0 = pfirst - (kbase + PF_KT - 1);
    if (!far && (!CarrySoftmax || tile >= far_tiles) && tid < BTR * 2) {
      const int row = tid >> 1, hf = tid & 1, d = d0 + row;
      if (d >= 0 && d < WIN)
        *(uint4*)&sB2[b][row][hf * 8] = rb;
    }
    if constexpr (!stage_k_directly) {
#pragma unroll
      for (int j = 0; j < NK; j++) {
        const int idx = tid + j * NT;
        if (idx < PF_KT * 16) {
          const int key = idx >> 4, c = idx & 15;
          *(uint4*)&sK2[b][key][k_channel(key, c * 8)] = rk[j];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NV; j++) {
      const int idx = tid + j * NT;
      if (idx < (PF_KT / 2) * 16) {
        const int kp = idx >> 4, c = idx & 15;
        write_v_pair(b, c, kp, rv[j][0], rv[j][1]);
      }
    }
  };
  if constexpr (SegmentFarV) {
    if (first_tile < packed_end)
      gload(first_tile, 0, PackedV{});
    else if (!gload(first_tile, 0, RawV{}))
      store(first_tile, 0);
  } else {
    if (!gload(first_tile, 0, RuntimeV{}))
      store(first_tile, 0);
  }
  __syncthreads();
  if constexpr (!BoundEdgeRegisters) {
    if (first_tile + 1 < end_tile)
      gload(first_tile + 1, 1, RuntimeV{});
  }
  enum class CarryTile { Runtime, Far, Near };
  auto run_tile = [&](int tile, auto range, auto next_v_stage) __attribute__((always_inline)) {
    constexpr CarryTile carry_tile = decltype(range)::value;
    const bool carry_far = carry_tile == CarryTile::Far ||
        (carry_tile == CarryTile::Runtime && CarrySoftmax && tile < far_tiles);
    const int b = (tile - first_tile) & 1;
    const int kbase = kfirst + physical_tile(tile) * PF_KT;
    const int d0 = pfirst - (kbase + PF_KT - 1);
    __half(*sK)[PF_KS] = sK2[b];
    __half(*sVt)[PF_VS] = sVt2[b];
    __half(*sB)[RD] = sB2[b];
    // 次のタイルを先に別の LDS バッファへ書き、読出し値を
    // 現タイルの計算が終わるまでレジスタに抱えない。
    if constexpr (BoundEdgeRegisters) {
      if (tile + 1 < end_tile) {
        if (!gload(tile + 1, b ^ 1, next_v_stage))
          store(tile + 1, b ^ 1);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    const auto load_k = [&](int kt, int fragment) {
      const int key = kt * 16 + q16;
      const int channel = k_channel(key, fragment * 16);
      return cat16(*(const uint4*)&sK[key][channel],
                   *(const uint4*)&sK[key][channel + 8]);
    };
    if constexpr (LateVTile32 && carry_tile != CarryTile::Near) {
      if (delayed_far(tile)) {
        constexpr int step_rows = 16, steps = PF_KT / step_rows;
        uint32_t probability[steps][4];
        float alpha[steps];
        float prior_mass = omitted_v_mass, drop_mass = omitted_v_mass;
        bool needs_value = false;
#pragma unroll
        for (int step = 0; step < steps; ++step) {
          // 16キーごとの最大値更新・分母・FP16確率丸めは従来順のまま保つ。
          v8f score = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
          for (int d = 0; d < 8; ++d)
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                load_k(step, d), bq[d], score);
          float maximum = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            score[i] = rowvalid ? score[i] : -INFINITY;
            maximum = fmaxf(maximum, score[i]);
          }
          maximum = fmaxf(maximum, xor16f(maximum));
          const float next_max = fmaxf(m, maximum);
          alpha[step] = __expf(m - next_max);
          float ps = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float p0 = __expf(score[2 * i] - next_max);
            ps += p0;
            const float p1 = __expf(score[2 * i + 1] - next_max);
            ps += p1;
            probability[step][i] = as_u32(v2h{(h16)p0, (h16)p1});
          }
          l = l * alpha[step] + ps;
          m = next_max;
          prior_mass *= alpha[step];
          drop_mass *= alpha[step];
          drop_mass += ps + xor16f(ps);
          needs_value |= rowvalid &&
              !CanOmitPrefillVContribution(drop_mass, l + xor16f(l), a.far_v_drop);
        }
        // 全クエリで2段とも予算内なら、Vは全32キーぶん省ける。
        const bool keep_v = __syncthreads_or(needs_value) != 0;
        if (a.far_v_tuning_counts != nullptr && tid == 0) {
          v_drop_trials += steps;
          v_dropped += keep_v ? 0 : steps;
        }
        omitted_v_mass = keep_v ? prior_mass : drop_mass;
        if (keep_v) {
          load_late_v.template operator()<PF_KT>(tile, b, 0);
          __syncthreads();
#pragma unroll
          for (int step = 0; step < steps; ++step) {
            v16h p;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t mine = probability[step][i], theirs = xor16u(mine);
              const v2h lo = as_v2h(__builtin_amdgcn_perm(theirs, mine, sel_lo));
              const v2h hi = as_v2h(__builtin_amdgcn_perm(theirs, mine, sel_hi));
              p[4 * i + 0] = lo[0];
              p[4 * i + 1] = lo[1];
              p[4 * i + 2] = hi[0];
              p[4 * i + 3] = hi[1];
            }
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const __half* value = &sVt[d * 16 + q16][step * step_rows];
              const auto* v = reinterpret_cast<const uint4*>(value);
              acc[d] *= alpha[step];
              acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  cat16(v[0], v[1]), p, acc[d]);
            }
          }
        } else {
#pragma unroll
          for (int step = 0; step < steps; ++step)
#pragma unroll
            for (int d = 0; d < 8; ++d)
              acc[d] *= alpha[step];
        }
        __syncthreads();
        return;
      }
    }
    constexpr bool pipeline_qk = FarQkMode == 4 && carry_tile == CarryTile::Far;
    constexpr bool far_pv = carry_tile == CarryTile::Far && FarPvMode != 0;
    v8f next_qk = {0, 0, 0, 0, 0, 0, 0, 0};
    int key_steps = PF_KT / 16;
    if constexpr (SubgroupFarKv && carry_tile == CarryTile::Far) {
      constexpr int tiles_per_block = kSparseKvBlock / PF_KT;
      // 例外の判定は波面で一度だけ行う。直近ループにはマスクを持ち込まない。
      const int entry = tile < selected_tiles ? block_map[1 + tile / tiles_per_block] : 0;
      const int subgroup = __builtin_amdgcn_readfirstlane(tt);
      if (!PrefillFarKvSubgroupUses(entry, subgroup))
        key_steps = 0;
    }
#pragma unroll
    for (int kt = 0; kt < key_steps; kt++) {
      const int pos0 = kbase + kt * 16;
      if (!far && carry_tile != CarryTile::Far && pos0 > wmax)
        continue;
      if (swa && (wmin - (pos0 + 15)) >= WIN)
        continue;
      v8f c = {0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (FarQkMode >= 1 && FarQkMode <= 2 &&
                    carry_tile == CarryTile::Far) {
        // 次の依存が来る前に K を発行し、FP32 の加算順を固定する。
        constexpr int kLookahead = FarQkMode == 2 ? 2 : 1;
        v16h pending[kLookahead];
#pragma unroll
        for (int s = 0; s < kLookahead; ++s)
          pending[s] = load_k(kt, s);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const v16h key = pending[s % kLookahead];
          if (s + kLookahead < 8)
            pending[s % kLookahead] = load_k(kt, s + kLookahead);
          __builtin_amdgcn_sched_barrier(0);
          c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(key, bq[s], c);
        }
      } else if constexpr (pipeline_qk) {
        if (kt != 0)
          c = next_qk;
        else {
#pragma unroll
          for (int s = 0; s < 8; ++s)
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_k(kt, s), bq[s], c);
        }
      } else {
#pragma unroll
        for (int s = 0; s < 8; ++s)
          c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_k(kt, s), bq[s], c);
      }
      float sv[8], mx = -INFINITY;
      // 遠方でも同じ16キー順で最大値・分母・部分和を更新する。
      if (carry_far) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          sv[i] = rowvalid ? c[i] : -INFINITY;
          mx = fmaxf(mx, sv[i]);
        }
      } else {
        const bool needb = !far && rowvalid && (posq - (pos0 + 15) < WIN);
        const bool anyb = __any(needb);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pos = pos0 + 2 * i + half, d = posq - pos;
          const bool ok = far || ((d >= 0) && (pos <= plast) && (!swa || d < WIN));
          float s = c[i];
          if (anyb && ok && d < WIN)
            s += bias_dot(rp, &sB[0][0], d - d0);
          sv[i] = ok ? s : -INFINITY;
          mx = fmaxf(mx, sv[i]);
        }
      }
      mx = fmaxf(mx, xor16f(mx));
      const float mn = fmaxf(m, mx);
      const float alpha = __expf(m - mn);
      // A step holding keys this row masks (its own step's later keys, the
      // keys before a window) is summed on the VALU with those keys' V
      // zeroed: the WMMA's sum depends on the A entries a zero probability
      // meets, and those rows differ with the prompt's chunking (later
      // tokens, ring rows). Its WMMA column is zero, which leaves acc exact.
      const bool edge =
          !far && !carry_far && rowvalid &&
          ((posq >= pos0 && posq < pos0 + 15) ||
           (swa && posq - (WIN - 1) > pos0 && posq - (WIN - 1) <= pos0 + 15));
      v16h pf;
      uint32_t pe[8] = {};  // edge: keys 2j, 2j + 1 of the step
      float ps = 0.f;
      if constexpr (far_pv && FarPvMode == 3) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float p0 = __expf(sv[2 * i] - mn);
          ps += p0;
          const float p1 = __expf(sv[2 * i + 1] - mn);
          ps += p1;
          const v2h pr = {(h16)p0, (h16)p1};
          const uint32_t mine = as_u32(pr), theirs = xor16u(mine);
          const v2h lo = as_v2h(__builtin_amdgcn_perm(theirs, mine, sel_lo));
          const v2h hi = as_v2h(__builtin_amdgcn_perm(theirs, mine, sel_hi));
          pf[4 * i + 0] = lo[0];
          pf[4 * i + 1] = lo[1];
          pf[4 * i + 2] = hi[0];
          pf[4 * i + 3] = hi[1];
        }
        l = l * alpha + ps;
        m = mn;
      } else {
        uint32_t packed[4];
        float p[8];
        if constexpr (PackProbabilities) {
          // 精度を変えず、変換済みの確率だけを次の処理まで保持する。
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float p0 = __expf(sv[2 * i] - mn);
            ps += p0;
            const float p1 = __expf(sv[2 * i + 1] - mn);
            ps += p1;
            const v2h pr = {(h16)p0, (h16)p1};
            packed[i] = as_u32(pr);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            p[i] = __expf(sv[i] - mn);
            ps += p[i];
          }
        }
        l = l * alpha + ps;
        m = mn;
        uint32_t mine[4], theirs[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          if constexpr (PackProbabilities) {
            mine[i] = packed[i];
          } else {
            v2h pr;
            pr[0] = (h16)p[2 * i];
            pr[1] = (h16)p[2 * i + 1];
            mine[i] = as_u32(pr);
          }
          theirs[i] = xor16u(mine[i]);
        }
        if (edge) {
#pragma unroll
          for (int jj = 0; jj < 8; jj++) {
            // key 2jj + e sits in the half e: its p is p[jj] of that half, in
            // pair jj >> 1 (element jj & 1) of mine / theirs
            const uint32_t a0 = half == 0 ? mine[jj >> 1] : theirs[jj >> 1];
            const uint32_t a1 = half == 1 ? mine[jj >> 1] : theirs[jj >> 1];
            const uint32_t lo = (jj & 1) ? (a0 >> 16) : (a0 & 0xffffu);
            const uint32_t hi = (jj & 1) ? (a1 >> 16) : (a1 & 0xffffu);
            pe[jj] = lo | (hi << 16);
          }
          // the other half holds the same row: its column is zero too
#pragma unroll
          for (int i = 0; i < 4; i++)
            mine[i] = theirs[i] = 0;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const v2h lo =
              as_v2h(__builtin_amdgcn_perm(theirs[i], mine[i], sel_lo));
          const v2h hi =
              as_v2h(__builtin_amdgcn_perm(theirs[i], mine[i], sel_hi));
          pf[4 * i + 0] = lo[0];
          pf[4 * i + 1] = lo[1];
          pf[4 * i + 2] = hi[0];
          pf[4 * i + 3] = hi[1];
        }
      }
      bool keep_v = true;
      if constexpr (LateV && !LateVTile32 && carry_tile != CarryTile::Near) {
        if (delayed_far(tile)) {
          // この16キーのQKは既に計算済み。分母は上で更新したまま、Vの
          // 分子から落とした質量だけを追跡し、全クエリが予算内なら省く。
          const float mass = ps + xor16f(ps);
          const float denominator = l + xor16f(l);
          omitted_v_mass *= alpha;
          const float new_mass = omitted_v_mass + mass;
          const bool needs_value = rowvalid &&
              !CanOmitPrefillVContribution(new_mass, denominator, a.far_v_drop);
          keep_v = __syncthreads_or(needs_value) != 0;
          if (a.far_v_tuning_counts != nullptr && tid == 0) {
            ++v_drop_trials;
            v_dropped += !keep_v;
          }
          if (keep_v) {
            constexpr int keys = 16;
            load_late_v.template operator()<keys>(tile, b, kt * keys);
            __syncthreads();
          } else {
            omitted_v_mass = new_mass;
          }
        }
      }
      auto load_v = [&](int dt) {
        const __half* vp = &sVt[dt * 16 + q16][kt * 16];
        return cat16(*(const uint4*)vp, *(const uint4*)(vp + 8));
      };
      v16h next_v;
      if constexpr (far_pv && FarPvMode == 2) {
        next_v = load_v(0);
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (far_pv && FarPvMode == 1) {
        // Wave 内がすべて alpha=1 の場合だけ再スケールを省く。
        if (!preserve_fp32_denormals || __any(alpha != 1.f)) {
#pragma unroll
          for (int dt = 0; dt < 8; ++dt)
            acc[dt] *= alpha;
        }
      }
#pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        if constexpr (pipeline_qk) {
          // 現区間の PV と次区間の独立な QK を交互に発行する。
          if (kt == 0)
            next_qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                load_k(1, dt), bq[dt], next_qk);
        }
        if constexpr (far_pv && FarPvMode == 2) {
          const v16h value = next_v;
          if (dt + 1 < 8)
            next_v = load_v(dt + 1);
          __builtin_amdgcn_sched_barrier(0);
          acc[dt] *= alpha;
          acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(value, pf, acc[dt]);
        } else {
          if constexpr (!(far_pv && FarPvMode == 1))
            acc[dt] *= alpha;
          if (keep_v)
            acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_v(dt), pf, acc[dt]);
        }
        if constexpr (pipeline_qk) {
          if (kt == 0 && dt == 3)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
      if (edge) {
        uint32_t vm[8];  // halves of the keys this row sees
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          uint32_t mk = 0;
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int d = posq - (pos0 + 2 * jj + e);
            if (d >= 0 && (!swa || d < WIN))
              mk |= 0xffffu << (16 * e);
          }
          vm[jj] = mk;
        }
#pragma unroll
        for (int dt = 0; dt < 8; dt++)
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const uint4* vr =
                (const uint4*)&sVt[dt * 16 + 2 * i + half][kt * 16];
            const uint4 v0 = vr[0], v1 = vr[1];
            const uint32_t vv[8] = {v0.x, v0.y, v0.z, v0.w,
                                    v1.x, v1.y, v1.z, v1.w};
            float e = 0.f;
#pragma unroll
            for (int jj = 0; jj < 8; jj++)
              e = __builtin_amdgcn_fdot2(as_v2h(pe[jj]),
                                         as_v2h(vv[jj] & vm[jj]), e, false);
            acc[dt][i] += e;
            // 境界の V フラグメントを複数出力ぶん同時に保持しない。
            if constexpr (BoundEdgeRegisters)
              __builtin_amdgcn_sched_barrier(0);
          }
      }
    }
    if constexpr (!BoundEdgeRegisters) {
      if (tile + 1 < end_tile)
        store(tile + 1, b ^ 1);
    }
    __syncthreads();
    if constexpr (!BoundEdgeRegisters) {
      if (tile + 2 < end_tile)
        gload(tile + 2, b, RuntimeV{});
    }
  };
  if constexpr (SegmentFarV) {
    // 転置済み区間では、次のタイルも転置済みと分かる反復だけを続ける。
    // 境界の反復から従来のロードへ移り、同じLDSバッファの偶奇と縮約順を保つ。
    const int transition = max(first_tile, packed_end - 1);
    for (int tile = first_tile; tile < transition; ++tile)
      run_tile(tile, std::integral_constant<CarryTile, CarryTile::Far>{}, PackedV{});
    // 未転置の遠方末尾と直近で本体を共用し、WMMAの展開が3重になるのを防ぐ。
    for (int tile = transition; tile < end_tile; ++tile)
      run_tile(tile, std::integral_constant<CarryTile, CarryTile::Runtime>{}, RawV{});
  } else if constexpr (SplitCarryLoop) {
    // 遠方と直近で共通の softmax 状態と LDS パイプラインを使う。
    // タイル処理を特殊化し、遠方では因果マスクと境界補正を省く。
    for (int tile = first_tile; tile < far_tiles; tile++)
      run_tile(tile, std::integral_constant<CarryTile, CarryTile::Far>{}, RuntimeV{});
    for (int tile = far_tiles; tile < end_tile; tile++)
      run_tile(tile, std::integral_constant<CarryTile, CarryTile::Near>{}, RuntimeV{});
  } else {
    for (int tile = first_tile; tile < end_tile; tile++)
      run_tile(tile, std::integral_constant<CarryTile, CarryTile::Runtime>{}, RuntimeV{});
  }
  if constexpr (LateV || FarV8) {
    if (tid == 0 && a.far_v_tuning_counts != nullptr) {
      if constexpr (LateV) {
        atomicAdd(a.far_v_tuning_counts, v_drop_trials);
        atomicAdd(a.far_v_tuning_counts + 1, v_dropped);
      }
      if constexpr (FarV8) {
        atomicAdd(a.far_v_tuning_counts + 2, v_loads);
        atomicAdd(a.far_v_tuning_counts + 3, v8_loads);
      }
    }
  }
  if (!rowvalid)
    return;
  float den = l + xor16f(l);
  const size_t row = (size_t)t * NH + h;
  const size_t ob = row * HD;
  if constexpr (far) {
    float* partial = a.far_partial + row * (HD + 2);
    if (half == 0) {
      partial[HD] = m;
      partial[HD + 1] = den;
    }
#pragma unroll
    for (int dt = 0; dt < 8; dt++)
#pragma unroll
      for (int i = 0; i < 8; i++)
        partial[dt * 16 + 2 * i + half] = acc[dt][i];
    return;
  }
  float far_scale = 0.0f, near_scale = 1.0f;
  const float* partial = nullptr;
  if constexpr (near) {
    if (far_tiles > 0) {
      partial = a.far_partial + row * (HD + 2);
      const float combined_max = fmaxf(m, partial[HD]);
      near_scale = __expf(m - combined_max);
      far_scale = __expf(partial[HD] - combined_max);
      den = den * near_scale + partial[HD + 1] * far_scale;
    }
  }
  const float inv = 1.0f / den;
  const float* gp = a.gate ? a.gate + (size_t)t * (NH * HD) + h * HD : nullptr;
#pragma unroll
  for (int dt = 0; dt < 8; dt++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int dim = dt * 16 + 2 * i + half;
      float numerator = acc[dt][i];
      if constexpr (near) {
        if (partial)
          numerator = numerator * near_scale + partial[dim] * far_scale;
      }
      float o = numerator * inv;
      if (gp)
        o *= 1.0f / (1.0f + __expf(-gp[dim]));
      if (a.out16)
        a.out16[ob + dim] = (_Float16)o;
      else
        a.out[ob + dim] = o;
    }
}

template<int N>
using I = std::integral_constant<int, N>;
void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 fast ") + what + ": " +
                             hipGetErrorString(e));
}

}  // namespace

// The fast GEMVs quantise their activations to int8 with a second plane holding
// the residual.
constexpr int g_res = 1;

// ---------------------------------------------------------------------------------------------
bool ProjMulti(hipStream_t s, const ProjSpec& p, const float* x, int ni,
               float* y, int nb, int ldx, int ldy, bool avoid_register_spills,
               const ProjectionQuantScratch* quant_scratch) {
  MultiP mp{};
  mp.ldx = ldx;
  mp.ldy = ldy;
  int cum = 0;
  for (int i = 0; i < p.n; ++i) {
    mp.W[i] = static_cast<const uint8_t*>(p.w[i]);
    mp.M[i] = p.m[i];
    mp.in[i] = p.in[i];
    mp.yoff[i] = cum;
    mp.cum[i] = cum;
    cum += p.m[i];
  }
  mp.cum[p.n] = cum;
  mp.n = p.n;
  mp.res = g_res;
  bool used_quant_scratch = false;
  int trows_total = 0;
  mp.tn = p.tn;
  for (int i = 0; i < p.tn; ++i) {
    mp.tw[i] = p.tw[i];
    mp.ttype[i] = p.ttype[i] == 0 ? 0 : (p.ttype[i] == 1 ? 1 : 2);
    mp.trows[i] = p.trows[i];
    mp.tin[i] = p.tin[i];
    mp.ty[i] = p.ty[i];
    mp.tys[i] = p.tys[i];
    trows_total += p.trows[i];
  }
  auto run = [&](auto lpr, auto nit, auto bw) {
    constexpr int LPR = decltype(lpr)::value, NIT = decltype(nit)::value,
                  BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    mp.ntb = (trows_total + BW - 1) / BW;
    const dim3 grid((cum + RPB - 1) / RPB + mp.ntb);
    // several inputs: blocks of one input each when every change of input
    // falls on a block boundary
    bool one_input_blocks = ni > 1;
    for (int i = 1; i < mp.n; ++i)
      if (mp.in[i] != mp.in[i - 1] && mp.cum[i] % RPB != 0)
        one_input_blocks = false;
    if (quant_scratch && (ni == 1 || one_input_blocks) &&
        (nb == 3 || nb == 5)) {
      static_assert(g_res == 1);
      QuantRows(s, 2304, x, ni, ldx, nb, quant_scratch->planes,
                quant_scratch->scales);
      const auto* aq = static_cast<const v4u*>(quant_scratch->planes);
      const auto* asc = quant_scratch->scales;
      if (nb == 3)
        k_gemv_multi1<2304, LPR, NIT, BW, 3, false, true>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum, aq, asc, ni);
      else if (avoid_register_spills)
        k_gemv_multi1<2304, LPR, NIT, BW, 5, true, true>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum, aq, asc, ni);
      else
        k_gemv_multi1<2304, LPR, NIT, BW, 5, false, true>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum, aq, asc, ni);
      used_quant_scratch = true;
      return;
    }
    if (nb == 1) {
      if (ni == 1)
        k_gemv_multi<2304, LPR, NIT, BW, 1>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else if (one_input_blocks)
        k_gemv_multi1<2304, LPR, NIT, BW, 1>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else
        k_gemv_multi<2304, LPR, NIT, BW, 3>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
    } else if (ni == 1) {
      switch (nb) {
        case 2:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 2>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        case 3:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 3>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        case 4:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 4>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        case 5:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 5>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        case 6:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 6>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        case 7:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 7>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
        default:
          k_gemv_multi<2304, LPR, NIT, BW, 1, 8>
              <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
          break;
      }
    } else if (one_input_blocks) {
      // up to 5 tokens in one launch; 6 to 8 as two halves (more tokens fill
      // the LDS and leave one block per CU)
      const bool prequantize_halves = quant_scratch && (nb == 6 || nb == 7);
      if (prequantize_halves) {
        static_assert(g_res == 1);
        QuantRows(s, 2304, x, ni, ldx, nb, quant_scratch->planes,
                  quant_scratch->scales);
        used_quant_scratch = true;
      }
      auto launch = [&](int n, int first, const float* xx, float* yy, const MultiP& m) {
        if (prequantize_halves) {
          // QuantRows は候補行、入力、量子化プレーンの順に格納する。
          constexpr std::size_t kValuesPerVector = 2 * (2304 / 16);
          const auto offset = static_cast<std::size_t>(first) * ni * kValuesPerVector;
          const auto* aq = static_cast<const v4u*>(quant_scratch->planes) + offset;
          const auto* asc = quant_scratch->scales + offset;
          if (n == 3)
            k_gemv_multi1<2304, LPR, NIT, BW, 3, false, true>
                <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum, aq, asc, ni);
          else
            k_gemv_multi1<2304, LPR, NIT, BW, 4, false, true>
                <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum, aq, asc, ni);
          return;
        }
        switch (n) {
          case 2:
            k_gemv_multi1<2304, LPR, NIT, BW, 2>
                <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum);
            break;
          case 3:
            k_gemv_multi1<2304, LPR, NIT, BW, 3>
                <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum);
            break;
          case 4:
            k_gemv_multi1<2304, LPR, NIT, BW, 4>
                <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum);
            break;
          default:
            if (avoid_register_spills)
              k_gemv_multi1<2304, LPR, NIT, BW, 5, true>
                  <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum);
            else
              k_gemv_multi1<2304, LPR, NIT, BW, 5>
                  <<<grid, BW * WS, 0, s>>>(m, xx, yy, cum);
            break;
        }
      };
      if (nb <= 5) {
        launch(nb, 0, x, y, mp);
      } else {
        const int h = (nb + 1) / 2;
        MultiP mp2 = mp;
        for (int i = 0; i < mp2.tn; ++i)
          mp2.ty[i] += h * (size_t)mp2.tys[i];
        launch(h, 0, x, y, mp);
        launch(nb - h, h, x + h * (size_t)ldx, y + h * (size_t)ldy, mp2);
      }
    } else if (nb > 4) {
      // three inputs per token: groups of three rows (and a last group of one
      // or two), every row with its own arithmetic
      for (int r0 = 0; r0 < nb;) {
        const int g = nb - r0 >= 3 ? (nb - r0 == 4 ? 2 : 3) : nb - r0;
        MultiP mg = mp;
        for (int i = 0; i < mg.tn; ++i)
          mg.ty[i] += r0 * (size_t)mg.tys[i];
        const float* xg = x + r0 * (size_t)ldx;
        float* yg = y + r0 * (size_t)ldy;
        if (g == 3)
          k_gemv_multi<2304, LPR, NIT, BW, 3, 3>
              <<<grid, BW * WS, 0, s>>>(mg, xg, yg, cum);
        else if (g == 2)
          k_gemv_multi<2304, LPR, NIT, BW, 3, 2>
              <<<grid, BW * WS, 0, s>>>(mg, xg, yg, cum);
        else
          k_gemv_multi<2304, LPR, NIT, BW, 3>
              <<<grid, BW * WS, 0, s>>>(mg, xg, yg, cum);
        r0 += g;
      }
    } else {
      // three inputs per token: 4 tokens would need more than 64 KiB of LDS, so
      // they run as two pairs
      if (nb == 2)
        k_gemv_multi<2304, LPR, NIT, BW, 3, 2>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else if (nb == 3)
        k_gemv_multi<2304, LPR, NIT, BW, 3, 3>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
      else {
        MultiP mp2 = mp;
        for (int i = 0; i < mp2.tn; ++i)
          mp2.ty[i] += 2 * (size_t)mp2.tys[i];
        k_gemv_multi<2304, LPR, NIT, BW, 3, 2>
            <<<grid, BW * WS, 0, s>>>(mp, x, y, cum);
        k_gemv_multi<2304, LPR, NIT, BW, 3, 2><<<grid, BW * WS, 0, s>>>(
            mp2, x + 2 * (size_t)ldx, y + 2 * (size_t)ldy, cum);
      }
    }
  };
  // 4+ tokens: each block's quantized inputs take most of a CU's LDS, so
  // blocks of 16 waves keep twice the loads in flight (rows' sums unchanged);
  // one input and 6+ tokens: two rows per wave (more blocks, 0.4 to 0.7% per
  // verification step)
  if (nb >= 6 && ni == 1)
    run(I<16>{}, I<2>{}, I<16>{});
  else if (nb >= 4)
    run(I<16>{}, I<4>{}, I<16>{});
  else
    run(I<16>{}, I<4>{}, I<8>{});
  Chk("proj_multi");
  return used_quant_scratch;
}

void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y,
            int m, float softcap, int nb) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  if (k == 2304) {
    // several tokens: two rows per wave (more loads in flight at the lower
    // occupancy); each row's dot product is the same
    auto run = [&](auto nit, auto bw) {
      constexpr int LPR = 32, NIT = decltype(nit)::value,
                    BW = decltype(bw)::value, RPB = BW * (WS / LPR) * NIT;
      const dim3 grid((m + RPB - 1) / RPB);
      switch (nb) {
        case 1:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 1>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 2:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 2>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 3:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 3>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 4:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 4>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 5:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 5>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 6:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 6>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        case 7:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 7>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
        default:
          k_gemv<FMT_Q8, 2304, LPR, NIT, BW, 8>
              <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
          break;
      }
    };
    if (nb == 1)
      run(I<1>{}, I<8>{});
    else if (nb < 4)
      run(I<2>{}, I<8>{});
    else
      run(I<2>{}, I<16>{});
  } else if (k == 3072) {
    auto run = [&](auto bw) {
      constexpr int LPR = 16, NIT = 1, BW = decltype(bw)::value,
                    RPB = BW * (WS / LPR) * NIT;
      const dim3 grid((m + RPB - 1) / RPB);
      auto go = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        k_gemv<FMT_Q8, 3072, LPR, NIT, BW, NB>
            <<<grid, BW * WS, 0, s>>>(W, x, y, m, softcap, g_res);
      };
      switch (nb) {
        case 1:
          go(I<1>{});
          break;
        case 2:
          go(I<2>{});
          break;
        case 3:
          go(I<3>{});
          break;
        case 4:
          go(I<4>{});
          break;
        case 5:
          go(I<5>{});
          break;
        case 6:
          go(I<6>{});
          break;
        case 7:
          go(I<7>{});
          break;
        default:
          go(I<8>{});
          break;
      }
    };
    if (nb < 4)
      run(I<8>{});
    else
      run(I<16>{});
  } else {
    throw std::runtime_error("inkling2 fast: unsupported gemv K");
  }
  Chk("gemv");
}

void GemvNvfp4Output(hipStream_t stream, const void* packed, const float* input,
                     float* output, int rows, int count) {
  constexpr int kInput = 3072;
  constexpr int kLanesPerRow = 16;
  constexpr int kWaves = 8;
  constexpr int kRowsPerBlock = kWaves * (WS / kLanesPerRow);
  const dim3 grid((rows + kRowsPerBlock - 1) / kRowsPerBlock);
  const auto* weight = static_cast<const uint8_t*>(packed);
  const auto launch = [&](auto tokens) {
    k_gemv<FMT_NVFP4, kInput, kLanesPerRow, 1, kWaves, decltype(tokens)::value>
        <<<grid, kWaves * WS, 0, stream>>>(weight, input, output, rows, 0.f, g_res);
  };
  switch (count) {
    case 1: launch(I<1>{}); break;
    case 2: launch(I<2>{}); break;
    case 3: launch(I<3>{}); break;
    case 4: launch(I<4>{}); break;
    case 5: launch(I<5>{}); break;
    case 6: launch(I<6>{}); break;
    case 7: launch(I<7>{}); break;
    case 8: launch(I<8>{}); break;
    default:
      throw std::invalid_argument("inkling2: NVFP4 attention output needs 1–8 rows");
  }
  Chk("gemv_nvfp4_output");
}

void GemvQ8Narrow(hipStream_t s, const void* w, const float* x, float* y,
                  int m, int nb, const ProjectionQuantScratch& quant_scratch) {
  constexpr int kInput = 3072;
  constexpr int kLanesPerRow = 16;
  const auto* weights = static_cast<const uint8_t*>(w);
  const auto* aq = static_cast<const v4u*>(quant_scratch.planes);
  const auto launch = [&](auto width, auto waves) {
    constexpr int NB = decltype(width)::value, BW = decltype(waves)::value;
    constexpr int kRowsPerBlock = BW * WS / kLanesPerRow;
    const dim3 grid((m + kRowsPerBlock - 1) / kRowsPerBlock);
    QuantRows(s, kInput, x, 1, kInput, NB, quant_scratch.planes,
              quant_scratch.scales);
    k_gemv<FMT_Q8, kInput, kLanesPerRow, 1, BW, NB, false, true>
        <<<grid, BW * WS, 0, s>>>(weights, x, y, m, 0.f, g_res, nullptr, aq,
                                  quant_scratch.scales);
  };
  if (nb == 3)
    launch(I<3>{}, I<8>{});
  else if (nb == 5)
    launch(I<5>{}, I<16>{});
  else
    throw std::invalid_argument("inkling2 fast: narrow output projection needs 3 or 5 rows");
  Chk("gemv_narrow");
}

void Router(hipStream_t s, const void* w, const float* bias, const float* x,
            float* logit_ws, unsigned* counter, int* ids, float* wts,
            float rscale, int nb, bool half, void* quantized_gate) {
  auto* qx = static_cast<uint8_t*>(quantized_gate);
  if (qx && nb != 1)
    throw std::invalid_argument("inkling2: router gate/up quantization requires one input row");
  const auto launch = [&](auto half_weights, auto quantize_gate) {
    constexpr bool kQuantizeGate = decltype(quantize_gate)::value;
    constexpr unsigned kBlocks = kRouterCtas + (kQuantizeGate ? 1 : 0);
    k_router<2304, decltype(half_weights)::value, kQuantizeGate>
        <<<dim3(kBlocks, nb), kRouterThreads, 0, s>>>(
            w, bias, x, logit_ws, counter, ids, wts, rscale, qx);
  };
  if (half) {
    if (qx)
      launch(std::true_type{}, std::true_type{});
    else
      launch(std::true_type{}, std::false_type{});
  } else {
    if (qx)
      launch(std::false_type{}, std::true_type{});
    else
      launch(std::false_type{}, std::false_type{});
  }
  Chk("router");
}

void PruneMoeExperts(hipStream_t s, const MoePruneArgs& args) {
  k_prune_moe_experts<<<args.rows, 128, 0, s>>>(args);
  Chk("prune MoE experts");
}

// The kernels evaluate SITU with Inkling 2 Mini's constants.
static void CheckSitu(float beta, float lb) {
  if (beta != kSituBeta || lb != kSituLinearBeta)
    throw std::runtime_error("inkling2 fast: unsupported SITU constants");
}

void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale,
           const float* x, const int* ids, float* a, int ff, float beta,
           float lb, int nb, bool pruned, const void* quantized_input) {
  CheckSitu(beta, lb);
  if (quantized_input && fmt == kFmtQ8)
    throw std::invalid_argument("inkling2: shared gate/up quantization requires group64 weights");
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const auto* qx = static_cast<const uint8_t*>(quantized_input);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw, auto skip) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value,
                  NIT = decltype(nit)::value, BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR / 2) * NIT;
    const dim3 grid = nb == 1 ? dim3((ff + RPB - 1) / RPB, 8)
                              : dim3(8 * nb, (ff + RPB - 1) / RPB);
    const auto launch_kernel = [&](auto prequantized) {
      k_moe_gu<FM, 2304, LPR, NIT, BW, decltype(skip)::value,
               decltype(prequantized)::value>
          <<<grid, BW * WS, 0, s>>>(W, escale, x, ids, a, ff, g_res, qx);
    };
    if constexpr (FM != FMT_Q8) {
      if (qx) {
        launch_kernel(std::true_type{});
        return;
      }
    }
    launch_kernel(std::false_type{});
  };
  const auto launch = [&](auto skip) {
    if (fmt == kFmtNvfp4)
      run(I<FMT_NVFP4>{}, I<16>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtNvfp4Register)
      run(I<FMT_NVFP4_REGISTER>{}, I<16>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtW3xRegister)
      run(I<FMT_W3X_REGISTER>{}, I<16>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtW3x)
      run(I<FMT_W3X>{}, I<16>{}, I<1>{}, I<8>{}, skip);
    else
      run(I<FMT_Q8>{}, I<16>{}, I<1>{}, I<4>{}, skip);
  };
  if (pruned)
    launch(std::true_type{});
  else
    launch(std::false_type{});
  Chk("moe_gu");
}

void QuantRows(hipStream_t s, int k, const float* x, int per, int ldt, int nb,
               void* qa, float* qs) {
  if (k == 2304)
    k_quant_rows<2304, 32><<<nb * per, 256, 0, s>>>(
        x, per, ldt, static_cast<v4u*>(qa), qs, g_res);
  else
    k_quant_rows<3072, 32><<<nb * per, 256, 0, s>>>(
        x, per, ldt, static_cast<v4u*>(qa), qs, g_res);
  Chk("quant_rows");
}
namespace {
constexpr int kMmaWaves = 8;
MultiP OneMatrix(const void* w, int m, int ldy) {
  MultiP mp{};
  mp.W[0] = static_cast<const uint8_t*>(w);
  mp.M[0] = m;
  mp.n = 1;
  mp.cum[1] = m;
  mp.res = g_res;
  mp.ldy = ldy;
  return mp;
}
}  // namespace
bool ProjMma(hipStream_t s, const ProjSpec& p, const void* qa, const float* qs,
             int per, float* y, int nb, int ldx, int ldy, const float* x,
             bool pair_tiles, bool parallel_tiles) {
  constexpr int RPB = 16;
  MultiP mp{};
  mp.ldx = ldx;
  mp.ldy = ldy;
  int cum = 0;
  for (int i = 0; i < p.n; ++i) {
    mp.W[i] = static_cast<const uint8_t*>(p.w[i]);
    mp.M[i] = p.m[i];
    mp.in[i] = p.in[i];
    mp.yoff[i] = cum;
    mp.cum[i] = cum;
    cum += p.m[i];
  }
  mp.cum[p.n] = cum;
  mp.n = p.n;
  mp.res = g_res;
  for (int i = 1; i < mp.n; ++i)
    if (mp.in[i] != mp.in[i - 1] && mp.cum[i] % RPB != 0)
      return false;
  int trows_total = 0;
  mp.tn = p.tn;
  for (int i = 0; i < p.tn; ++i) {
    mp.tw[i] = p.tw[i];
    mp.ttype[i] = p.ttype[i] == 0 ? 0 : (p.ttype[i] == 1 ? 1 : 2);
    mp.trows[i] = p.trows[i];
    mp.tin[i] = p.tin[i];
    mp.ty[i] = p.ty[i];
    mp.tys[i] = p.tys[i];
    trows_total += p.trows[i];
  }
  if (mp.tn > 0) {
    constexpr int BW = 16;
    mp.ntb = (trows_total + BW - 1) / BW;
    k_tiny_wide<BW, 8><<<dim3(mp.ntb), BW * WS, 0, s>>>(mp, x, nb);
  }
  const auto launch = [&](auto reduction) {
    constexpr bool RegisterReduce = decltype(reduction)::value;
    if (parallel_tiles && nb == 64)
      k_gemv_mma<2304, 16, kMmaWaves, true, true, RegisterReduce>
          <<<dim3(2, (cum + RPB - 1) / RPB), 2 * kMmaWaves * 32, 0, s>>>(
              mp, static_cast<const v4u*>(qa), qs, per, y, cum, nb, 0.f, nullptr);
    else if (pair_tiles)
      k_gemv_mma<2304, 16, kMmaWaves, true, false, RegisterReduce>
          <<<dim3((nb + 31) / 32, (cum + RPB - 1) / RPB), kMmaWaves * 32, 0, s>>>(
              mp, static_cast<const v4u*>(qa), qs, per, y, cum, nb, 0.f, nullptr);
    else
      k_gemv_mma<2304, 16, kMmaWaves, false, false, RegisterReduce>
          <<<dim3((nb + 15) / 16, (cum + RPB - 1) / RPB), kMmaWaves * 32, 0, s>>>(
              mp, static_cast<const v4u*>(qa), qs, per, y, cum, nb, 0.f, nullptr);
  };
  if (p.register_reduce) launch(std::true_type{});
  else launch(std::false_type{});
  Chk("proj_mma");
  return true;
}
void GemvMma(hipStream_t s, int k, const void* w, const void* qa,
             const float* qs, float* y, int m, float softcap, int nb,
             bool register_reduce, float* tile_max) {
  constexpr int RPB = 16;
  const MultiP mp = OneMatrix(w, m, m);
  const dim3 grid((nb + 15) / 16, (m + RPB - 1) / RPB);
  const auto launch = [&](auto reduction, auto tiles) {
    constexpr bool RegisterReduce = decltype(reduction)::value;
    constexpr bool TileMax = decltype(tiles)::value;
    if (k == 2304)
      k_gemv_mma<2304, 32, kMmaWaves, false, false, RegisterReduce, TileMax>
          <<<grid, kMmaWaves * 32, 0, s>>>(
              mp, static_cast<const v4u*>(qa), qs, 1, y, m, nb, softcap, tile_max);
    else
      k_gemv_mma<3072, 16, kMmaWaves, false, false, RegisterReduce, TileMax>
          <<<grid, kMmaWaves * 32, 0, s>>>(
              mp, static_cast<const v4u*>(qa), qs, 1, y, m, nb, softcap, tile_max);
  };
  const auto dispatch = [&](auto tiles) {
    if (register_reduce) launch(std::true_type{}, tiles);
    else launch(std::false_type{}, tiles);
  };
  if (tile_max) dispatch(std::true_type{});
  else dispatch(std::false_type{});
  Chk("gemv_mma");
}

std::size_t DenseW3Bytes(int rows, int cols) {
  if (rows <= 0 || cols <= 0 || cols % dense_w3::kGroup != 0)
    throw std::invalid_argument("inkling2: dense W3 requires positive dimensions and columns divisible by 32");
  return dense_w3::Bytes(rows, cols);
}

void PackDenseW3Q8(hipStream_t stream, const void* source, void* destination,
                   int rows, int cols) {
  (void)DenseW3Bytes(rows, cols);
  dense_w3::PackQ8(stream, source, destination, rows, cols);
  Chk("pack dense W3 weights");
}

#include "src/models/inkling2/hip/dense_w3_project.inc"

void MoeRouteGroup(hipStream_t s, const int* ids, int pairs, MoeGroups g,
                   bool pruned, int min_saved_pct, bool scalar_tail,
                   bool parallel_prefix) {
  if (g.mma_groups && g.mma_slots < std::min(128, pairs / kMoeExpertMmaRows))
    throw std::invalid_argument("inkling2: MoE WMMA routing scratch is too small");
  const auto run = [&](auto pruned_mode, auto adaptive, auto parallel, auto dense) {
    k_route_group<decltype(pruned_mode)::value, decltype(adaptive)::value,
                  decltype(parallel)::value, decltype(dense)::value>
        <<<1, 256, 0, s>>>(ids, pairs, g.sorted, g.ue, g.ub, g.un, g.nd,
                           g.fuse_gate, min_saved_pct, scalar_tail,
                           g.dense_fused_pair, g.mma_groups);
  };
  const auto dispatch = [&](auto adaptive, auto parallel) {
    const auto select_pruned = [&](auto dense) {
      if (pruned) run(std::true_type{}, adaptive, parallel, dense);
      else run(std::false_type{}, adaptive, parallel, dense);
    };
    if constexpr (!decltype(adaptive)::value) {
      if (g.dense_fused_pair) {
        select_pruned(std::true_type{});
        return;
      }
    }
    select_pruned(std::false_type{});
  };
  const auto select = [&](auto parallel) {
    if (min_saved_pct > 0) dispatch(std::true_type{}, parallel);
    else dispatch(std::false_type{}, parallel);
  };
  if (parallel_prefix) select(std::true_type{});
  else select(std::false_type{});
  Chk("route_group");
}
__global__ void k_moe_touch_first(const uint8_t* weights, size_t expert_bytes,
                                  size_t prefix_bytes, MoeGroups groups) {
  if (*groups.nd <= 0)
    return;
  const auto* first = reinterpret_cast<const volatile uint32_t*>(
      weights + static_cast<size_t>(groups.ue[0]) * expert_bytes);
  constexpr size_t kLineWords = 64 / sizeof(uint32_t);
  for (size_t i = (blockIdx.x * blockDim.x + threadIdx.x) * kLineWords;
       i < prefix_bytes / sizeof(uint32_t);
       i += gridDim.x * blockDim.x * kLineWords)
    (void)first[i];
}

void MoeTouchFirst(hipStream_t s, const void* weights, size_t expert_bytes,
                   size_t prefix_bytes, MoeGroups groups) {
  if (expert_bytes % alignof(uint32_t) != 0)
    throw std::invalid_argument("inkling2: unaligned expert prefetch stride");
  k_moe_touch_first<<<4, 128, 0, s>>>(
      static_cast<const uint8_t*>(weights), expert_bytes,
      std::min(expert_bytes, prefix_bytes), groups);
  Chk("moe first expert prefetch");
}
void MoeGuGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                  MoeGroups g, int slots, float* a, int ff, float beta,
                  float lb, bool compact, bool mask_tail, bool specialize_tail,
                  int fuse_quant_mode, bool tile_down, bool expert_dispatch) {
  CheckSitu(beta, lb);
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const uint8_t* qx = static_cast<const uint8_t*>(g.qx);
  if (expert_dispatch) {
    if ((fmt != kFmtNvfp4 && !IsW3xPackedFormat(fmt)) || ff != w3x::kFf ||
        !compact || !mask_tail || specialize_tail || tile_down ||
        g.dense_fused_pair || g.fuse_gate || fuse_quant_mode < 0 || fuse_quant_mode > 2)
      throw std::invalid_argument("inkling2: unsupported MoE WMMA gate/up shape");
    const int channel_blocks = ff / kMoeExpertMmaRows;
    const dim3 vector_grid(std::min(slots, kGgSlotBlocks), channel_blocks);
    const dim3 mma_grid(std::min(g.mma_groups ? g.mma_slots : slots, kGgSlotBlocks),
                        channel_blocks);
    const auto launch = [&](auto fm, auto quant_groups) {
      constexpr int format = decltype(fm)::value;
      constexpr int quant = decltype(quant_groups)::value;
      k_moe_gu_gg<format, 2304, 16, kGgBw,
                  true, true, false, quant, false, false, false, true>
          <<<vector_grid, kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue,
              g.ub, g.un, g.nd, a, ff, g_res, nullptr, nullptr);
      if (mma_grid.x > 0)
        k_moe_expert_wmma<format, true, quant != 0>
            <<<mma_grid, kMoeMmaWaves * WS, 0, s>>>(W, escale, g, nullptr, a, ff, g_res);
    };
    const auto launch_format = [&](auto fm) {
      if (fuse_quant_mode == 2)
        launch(fm, I<2>{});
      else if (fuse_quant_mode == 1)
        launch(fm, I<1>{});
      else
        launch(fm, I<0>{});
    };
    if (fmt == kFmtW3xRegister)
      launch_format(I<FMT_W3X_REGISTER>{});
    else if (fmt == kFmtW3x)
      launch_format(I<FMT_W3X>{});
    else
      launch_format(I<FMT_NVFP4>{});
    Chk("moe_gu_expert_dispatch");
    return;
  }
  if (IsW3xPackedFormat(fmt)) {
    if (ff != w3x::kFf || !compact || !mask_tail || specialize_tail ||
        tile_down || g.dense_fused_pair || g.fuse_gate ||
        fuse_quant_mode < 0 || fuse_quant_mode > 2)
      throw std::invalid_argument("inkling2: unsupported W3X grouped gate/up shape");
    constexpr int kBlockChannels = 16;
    const dim3 grid(std::min(slots, kGgSlotBlocks), ff / kBlockChannels);
    const auto launch = [&](auto format) {
      const auto run = [&](auto quant) {
        k_moe_gu_gg<decltype(format)::value, 2304, 16, kGgBw, true, true, false,
                    decltype(quant)::value>
            <<<grid, kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un,
                                        g.nd, a, ff, g_res, nullptr, nullptr);
      };
      if (fuse_quant_mode == 2)
        run(I<2>{});
      else if (fuse_quant_mode == 1)
        run(I<1>{});
      else
        run(I<0>{});
    };
    if (fmt == kFmtW3xRegister)
      launch(I<FMT_W3X_REGISTER>{});
    else
      launch(I<FMT_W3X>{});
    Chk("moe_gu_grouped_w3x");
    return;
  }
  if (g.dense_fused_pair) {
    constexpr int kBlockChannels = 16;
    if (fmt != kFmtNvfp4 || ff != 1152 || !compact || !mask_tail ||
        specialize_tail || tile_down)
      throw std::invalid_argument("inkling2: invalid dense-group MoE fusion shape");
    k_moe_gu_gg<FMT_NVFP4, 2304, 16, kGgBw,
                true, true, false, 2, false, false, true>
        <<<dim3(std::min(slots, kGgSlotBlocks), ff / kBlockChannels),
           kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                               a, ff, g_res, nullptr, g.adaptive_qx);
    Chk("moe_gu_grouped_dense");
    return;
  }
  if (tile_down) {
    constexpr int kBlockChannels = 16;
    const auto launch = [&](auto fm) {
      k_moe_gu_gg<decltype(fm)::value, 2304, 16, kGgBw,
                  true, true, false, 2, false, true>
          <<<dim3(std::min(slots, kGgSlotBlocks), ff / kBlockChannels),
             kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                                 a, ff, g_res, nullptr, nullptr);
    };
    if (fmt == kFmtNvfp4)
      launch(I<FMT_NVFP4>{});
    else
      launch(I<FMT_Q8>{});
    Chk("moe_gu_grouped_tile_down");
    return;
  }
  auto run = [&](auto fm, auto compact_mode, auto mask_mode, auto specialize, auto fused) {
    constexpr int FM = decltype(fm)::value, RPB = kGgBw * (WS / 16 / 2);
    if constexpr (decltype(fused)::value == 3) {
      constexpr int waves = 4, rows = waves * 16;
      k_moe_gu_wave_quant<FM, 2304, waves, decltype(compact_mode)::value,
                          decltype(mask_mode)::value, decltype(specialize)::value>
          <<<dim3(std::min(slots, kGgSlotBlocks), (ff + rows - 1) / rows),
             waves * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                                 a, ff, g_res);
    } else {
      k_moe_gu_gg<FM, 2304, 16, kGgBw, decltype(compact_mode)::value,
                  decltype(mask_mode)::value, decltype(specialize)::value,
                  decltype(fused)::value == 4 ? 2 : decltype(fused)::value,
                  decltype(fused)::value == 4>
          <<<dim3(std::min(slots, kGgSlotBlocks), (ff + RPB - 1) / RPB),
             kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                                 a, ff, g_res, g.fuse_gate, g.adaptive_qx);
    }
  };
  const auto launch = [&](auto fm, auto fused) {
    if (!compact) {
      run(fm, std::false_type{}, std::false_type{}, std::false_type{}, fused);
    } else if (mask_tail) {
      if (specialize_tail)
        run(fm, std::true_type{}, std::true_type{}, std::true_type{}, fused);
      else
        run(fm, std::true_type{}, std::true_type{}, std::false_type{}, fused);
    } else if (specialize_tail) {
      run(fm, std::true_type{}, std::false_type{}, std::true_type{}, fused);
    } else {
      run(fm, std::true_type{}, std::false_type{}, std::false_type{}, fused);
    }
  };
  if (fuse_quant_mode != 0 && ff != 1152)
    throw std::invalid_argument("inkling2: fused grouped MoE requires 1152 expert channels");
  const auto dispatch = [&](auto fused) {
    if (fmt == kFmtNvfp4)
      launch(I<FMT_NVFP4>{}, fused);
    else
      launch(I<FMT_Q8>{}, fused);
  };
  switch (fuse_quant_mode) {
    case 0: dispatch(I<0>{}); break;
    case 1: dispatch(I<1>{}); break;
    case 2: dispatch(I<2>{}); break;
    case 3: dispatch(I<3>{}); break;
    case 4: dispatch(I<4>{}); break;
    default: throw std::invalid_argument("inkling2: invalid grouped MoE fusion mode");
  }
  Chk("moe_gu_grouped");
}
void MoeQuantGrouped(hipStream_t s, int fmt, const float* x, int nv, int k,
                     MoeGroups g, const int* pruned_ids) {
  uint8_t* qx = static_cast<uint8_t*>(g.qx);
  const bool group64 = fmt == kFmtNvfp4 || fmt == kFmtNvfp4Register ||
                       IsW3xPackedFormat(fmt);
  const dim3 grid((nv * (k / 16) + 255) / 256);
  if (k == 1152 && g.dense_fused_pair) {
    if (pruned_ids)
      k_quant_vec<1152, 64, true, false, true>
          <<<grid, 256, 0, s>>>(x, nv, qx, pruned_ids, nullptr, g.dense_fused_pair);
    else
      k_quant_vec<1152, 64, false, false, true>
          <<<grid, 256, 0, s>>>(x, nv, qx, nullptr, nullptr, g.dense_fused_pair);
  } else if (k == 1152 && g.fuse_gate != nullptr) {
    const auto launch = [&](auto uel, auto pruned) {
      k_quant_vec<1152, decltype(uel)::value, decltype(pruned)::value, true>
          <<<grid, 256, 0, s>>>(x, nv, qx, pruned_ids, g.fuse_gate);
    };
    const auto dispatch = [&](auto uel) {
      if (pruned_ids) launch(uel, std::true_type{});
      else launch(uel, std::false_type{});
    };
    if (group64) dispatch(I<64>{});
    else dispatch(I<32>{});
  } else if (k == 2304) {
    if (group64)
      k_quant_vec<2304, 64><<<grid, 256, 0, s>>>(x, nv, qx, nullptr);
    else
      k_quant_vec<2304, 32><<<grid, 256, 0, s>>>(x, nv, qx, nullptr);
  } else {
    if (group64) {
      if (pruned_ids)
        k_quant_vec<1152, 64, true><<<grid, 256, 0, s>>>(x, nv, qx, pruned_ids);
      else
        k_quant_vec<1152, 64><<<grid, 256, 0, s>>>(x, nv, qx, nullptr);
    } else {
      if (pruned_ids)
        k_quant_vec<1152, 32, true><<<grid, 256, 0, s>>>(x, nv, qx, pruned_ids);
      else
        k_quant_vec<1152, 32><<<grid, 256, 0, s>>>(x, nv, qx, nullptr);
    }
  }
  Chk("moe_quant_grouped");
}
void MoeDownGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                    MoeGroups g, int slots, const float* wts, float* yp,
                    int d, bool compact, bool mask_tail, bool specialize_tail,
                    bool tile_down, bool expert_dispatch) {
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const uint8_t* qx = static_cast<const uint8_t*>(g.qx);
  if (expert_dispatch) {
    if ((fmt != kFmtNvfp4 && !IsW3xPackedFormat(fmt)) || d != w3x::kHidden ||
        !compact || !mask_tail || specialize_tail || tile_down ||
        g.dense_fused_pair || g.fuse_gate)
      throw std::invalid_argument("inkling2: unsupported MoE WMMA down shape");
    const int vector_experts = std::min(slots, kGgSlotBlocks);
    const int mma_experts = std::min(g.mma_groups ? g.mma_slots : slots, kGgSlotBlocks);
    constexpr int kVectorRows = kGgBw * (WS / 8);
    const auto launch = [&](auto fm) {
      constexpr int format = decltype(fm)::value;
      k_moe_down_gg<format, 1152, 8, kGgBw, true, true, false, false, true>
          <<<dim3(vector_experts, d / kVectorRows), kGgBw * WS, 0, s>>>(
              W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd, wts, yp, d, g_res);
      if (mma_experts > 0)
        k_moe_expert_wmma<format, false, false>
            <<<dim3(mma_experts, d / kMoeExpertMmaRows), kMoeMmaWaves * WS, 0, s>>>(
                W, escale, g, wts, yp, d, g_res);
    };
    if (fmt == kFmtW3xRegister)
      launch(I<FMT_W3X_REGISTER>{});
    else if (fmt == kFmtW3x)
      launch(I<FMT_W3X>{});
    else
      launch(I<FMT_NVFP4>{});
    Chk("moe_down_expert_dispatch");
    return;
  }
  if (IsW3xPackedFormat(fmt)) {
    if (d != w3x::kHidden || !compact || !mask_tail || specialize_tail ||
        tile_down || g.dense_fused_pair || g.fuse_gate)
      throw std::invalid_argument("inkling2: unsupported W3X grouped down shape");
    constexpr int kRows = kGgBw * (WS / 8);
    const auto launch = [&](auto format) {
      k_moe_down_gg<decltype(format)::value, 1152, 8, kGgBw, true, true, false>
          <<<dim3(std::min(slots, kGgSlotBlocks), d / kRows), kGgBw * WS, 0, s>>>(
              W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd, wts, yp, d, g_res);
    };
    if (fmt == kFmtW3xRegister)
      launch(I<FMT_W3X_REGISTER>{});
    else
      launch(I<FMT_W3X>{});
    Chk("moe_down_grouped_w3x");
    return;
  }
  if (tile_down) {
    constexpr int RPB = kGgBw * (WS / 8);
    const auto launch = [&](auto fm) {
      k_moe_down_gg<decltype(fm)::value, 1152, 8, kGgBw, true, true, false, true>
          <<<dim3(std::min(slots, kGgSlotBlocks), (d + RPB - 1) / RPB),
             kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                                 wts, yp, d, g_res);
    };
    if (fmt == kFmtNvfp4)
      launch(I<FMT_NVFP4>{});
    else
      launch(I<FMT_Q8>{});
    Chk("moe_down_grouped_tiled");
    return;
  }
  auto run = [&](auto fm, auto compact_mode, auto mask_mode, auto specialize) {
    constexpr int FM = decltype(fm)::value, RPB = kGgBw * (WS / 8);
    k_moe_down_gg<FM, 1152, 8, kGgBw, decltype(compact_mode)::value,
                  decltype(mask_mode)::value, decltype(specialize)::value>
        <<<dim3(std::min(slots, kGgSlotBlocks), (d + RPB - 1) / RPB),
           kGgBw * WS, 0, s>>>(W, escale, qx, g.sorted, g.ue, g.ub, g.un, g.nd,
                               wts, yp, d, g_res);
  };
  const auto launch = [&](auto fm) {
    if (!compact) {
      run(fm, std::false_type{}, std::false_type{}, std::false_type{});
    } else if (mask_tail) {
      if (specialize_tail)
        run(fm, std::true_type{}, std::true_type{}, std::true_type{});
      else
        run(fm, std::true_type{}, std::true_type{}, std::false_type{});
    } else if (specialize_tail) {
      run(fm, std::true_type{}, std::false_type{}, std::true_type{});
    } else {
      run(fm, std::true_type{}, std::false_type{}, std::false_type{});
    }
  };
  if (fmt == kFmtNvfp4)
    launch(I<FMT_NVFP4>{});
  else
    launch(I<FMT_Q8>{});
  Chk("moe_down_grouped");
}

void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale,
              const float* a, const int* ids, const float* wts, float* yp,
              int d, int nb, bool pruned, const void* prepared, bool half_scales,
              const void* quantized_input) {
  if (quantized_input && (fmt == kFmtQ8 || prepared))
    throw std::invalid_argument("inkling2: shared down quantization requires ordinary group64 weights");
  if (prepared) {
    constexpr int kWaves = 8;
    constexpr int kRows = kWaves * kDownNvWaveRows;
    const auto* weight = static_cast<const uint8_t*>(prepared);
    const dim3 grid((d + kRows - 1) / kRows, 8);
    const auto run = [&](auto skip, auto half) {
      k_moe_down_e<FMT_NVFP4, 1152, kDownNvLaneUnits, 1, kWaves,
                   decltype(skip)::value, true, decltype(half)::value>
          <<<grid, kWaves * WS, 0, s>>>(
          weight, escale, a, ids, wts, yp, d, g_res, nullptr);
    };
    const auto launch = [&](auto half) {
      if (pruned)
        run(std::true_type{}, half);
      else
        run(std::false_type{}, half);
    };
    if (half_scales)
      launch(std::true_type{});
    else
      launch(std::false_type{});
    Chk("moe_down_nvfp4_prepared");
    return;
  }
  const uint8_t* W = static_cast<const uint8_t*>(w);
  const auto* qx = static_cast<const uint8_t*>(quantized_input);
  auto run = [&](auto fm, auto lpr, auto nit, auto bw, auto skip) {
    constexpr int FM = decltype(fm)::value, LPR = decltype(lpr)::value,
                  NIT = decltype(nit)::value, BW = decltype(bw)::value;
    constexpr int RPB = BW * (WS / LPR) * NIT;
    const dim3 grid = nb == 1 ? dim3((d + RPB - 1) / RPB, 8)
                              : dim3(8 * nb, (d + RPB - 1) / RPB);
    const auto launch_kernel = [&](auto prequantized) {
      k_moe_down_e<FM, 1152, LPR, NIT, BW, decltype(skip)::value, false, false,
                   decltype(prequantized)::value>
          <<<grid, BW * WS, 0, s>>>(W, escale, a, ids, wts, yp, d, g_res, qx);
    };
    if constexpr (FM != FMT_Q8) {
      if (qx) {
        launch_kernel(std::true_type{});
        return;
      }
    }
    launch_kernel(std::false_type{});
  };
  const auto launch = [&](auto skip) {
    if (fmt == kFmtNvfp4)
      run(I<FMT_NVFP4>{}, I<8>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtNvfp4Register)
      run(I<FMT_NVFP4_REGISTER>{}, I<8>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtW3xRegister)
      run(I<FMT_W3X_REGISTER>{}, I<8>{}, I<1>{}, I<8>{}, skip);
    else if (fmt == kFmtW3x)
      run(I<FMT_W3X>{}, I<8>{}, I<1>{}, I<8>{}, skip);
    else
      run(I<FMT_Q8>{}, I<8>{}, I<4>{}, I<4>{}, skip);
  };
  if (pruned)
    launch(std::true_type{});
  else
    launch(std::false_type{});
  Chk("moe_down_e");
}

std::size_t MoeDownPreparedNvfp4Bytes(std::size_t bytes, bool half_scales) {
  constexpr std::size_t kRowGroupBytes =
      kDownNvUnits * kDownNvUnitBytes * kDownNvWaveRows;
  if (bytes == 0 || bytes % kRowGroupBytes != 0)
    throw std::invalid_argument("inkling2: incomplete NVFP4 down weight row group");
  return bytes / kDownNvUnitBytes *
         (half_scales ? kDownNvHalfUnitBytes : kDownNvUnitBytes);
}

void MoeDownPrepareNvfp4(hipStream_t s, const void* w, void* prepared,
                         std::size_t bytes, bool half_scales) {
  constexpr int kBlock = 256;
  const auto units = bytes / kDownNvUnitBytes;
  const auto launch = [&](auto half) {
    k_moe_down_prepare_nvfp4<decltype(half)::value>
        <<<(units + kBlock - 1) / kBlock, kBlock, 0, s>>>(
            static_cast<const uint8_t*>(w), static_cast<uint8_t*>(prepared), units);
  };
  if (half_scales)
    launch(std::true_type{});
  else
    launch(std::false_type{});
  Chk("moe_down_prepare_nvfp4");
}

__global__ void k_quantize_q8_experts_nvfp4(const uint8_t* input, uint8_t* output,
                                           std::size_t groups) {
  constexpr int kQ8Bytes = Fm<FMT_Q8>::BYTES;
  constexpr int kNvBytes = Fm<FMT_NVFP4>::BYTES;
  constexpr int kValues = 16;
  constexpr int kNibbles = 8;
  constexpr int kScaleCount = 4;
  constexpr int kMaxScale = 126;
  constexpr float levels[] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f};
  const std::size_t group = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (group >= groups)
    return;
  const int fragment = group % kScaleCount;
  const auto* q8 = input + group / 2 * kQ8Bytes;
  const float source_scale = __half2float(__ushort_as_half(
      static_cast<unsigned short>(q8[0] | (q8[1] << 8))));
  const auto* raw = reinterpret_cast<const int8_t*>(q8 + 2 + (group % 2) * kValues);
  float values[kValues];
  float max_abs = 0.f;
  for (int i = 0; i < kValues; ++i) {
    values[i] = source_scale * raw[i];
    max_abs = fmaxf(max_abs, fabsf(values[i]));
  }
  // 最大値を収める尺度と、その近傍を二乗誤差で比較する。
  const float target = max_abs / levels[kNibbles - 1];
  int low = 0, high = kMaxScale;
  while (low < high) {
    const int code = (low + high) / 2;
    if (ue4m3(code) < target)
      low = code + 1;
    else
      high = code;
  }
  int best_scale = 0;
  float best_error = INFINITY;
  uint64_t best_bits = 0;
  for (int code = max(0, low - 2); code <= min(kMaxScale, low + 2); ++code) {
    const float scale = ue4m3(code);
    const float inverse = scale > 0.f ? 1.f / scale : 0.f;
    float error = 0.f;
    uint64_t bits = 0;
    for (int i = 0; i < kValues; ++i) {
      const float absolute = fabsf(values[i]);
      const float normalized = absolute * inverse;
      int index = 0;
      for (int j = 1; j < kNibbles; ++j)
        index += normalized > (levels[j - 1] + levels[j]) * .5f;
      const float delta = absolute - levels[index] * scale;
      error = fmaf(delta, delta, error);
      const int nibble = index | (index != 0 && values[i] < 0.f ? kNibbles : 0);
      const int shift = 8 * (i % kNibbles) + 4 * (i / kNibbles);
      bits |= static_cast<uint64_t>(nibble) << shift;
    }
    if (error < best_error) {
      best_error = error;
      best_scale = code;
      best_bits = bits;
    }
  }
  auto* nv = output + group / kScaleCount * kNvBytes;
  nv[fragment] = static_cast<uint8_t>(best_scale);
  auto* nibbles = nv + kScaleCount + fragment * kNibbles;
  for (int i = 0; i < kNibbles; ++i)
    nibbles[i] = static_cast<uint8_t>(best_bits >> (8 * i));
}

void QuantizeQ8Nvfp4(hipStream_t stream, const void* input, void* output,
                     std::size_t groups) {
  constexpr int kBlock = 256;
  k_quantize_q8_experts_nvfp4<<<(groups + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      static_cast<const uint8_t*>(input), static_cast<uint8_t*>(output), groups);
  Chk("quantize_q8_experts_nvfp4");
}

// Reads [p, p + n16 * 16) so that a later kernel finds it in the last-level
// cache; the loaded values only feed a store that never happens.
__global__ void __launch_bounds__(256)
    k_touch(const uint4* __restrict__ p, size_t n16,
            const uint4* __restrict__ p2, size_t n2, unsigned* sink) {
  uint32_t acc = 0;
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n16 + n2;
       i += (size_t)gridDim.x * 256) {
    const uint4 v = i < n16 ? p[i] : p2[i - n16];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u && sink)
    *sink = acc;
}
void Touch(hipStream_t s, const void* p, size_t bytes, int blocks,
           const void* p2, size_t bytes2) {
  k_touch<<<blocks, 256, 0, s>>>(static_cast<const uint4*>(p), bytes / 16,
                                 static_cast<const uint4*>(p2), bytes2 / 16,
                                 nullptr);
  Chk("touch");
}

void Mix(hipStream_t s, const MixJob& j, float eps) {
  if (j.has_cr && j.nq == 3 && j.ntok == 1) {
    if (!j.qkv_pair_waves)
      k_mix_qkv_conv<false, true><<<1, 512, 0, s>>>(j, eps);
    else if (j.nw[0] || j.nw[1] || j.nw[2])
      k_mix_qkv_conv<true, true><<<1, 512, 0, s>>>(j, eps);
    else
      k_mix_qkv_conv<true, false><<<1, 512, 0, s>>>(j, eps);
  } else {
    k_mix<<<dim3(j.nq, j.ntok), 512, 0, s>>>(j, eps);
  }
  Chk("mix");
}
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb) {
  k_rms<<<dim3(j.n, nb), 256, 0, s>>>(j, eps);
  Chk("rms");
}
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb) {
  if (j.half)
    k_ctl_gate<true><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  else
    k_ctl_gate<false><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  Chk("ctl_gate");
}
void CtlApplyRms(hipStream_t s, const CtlJobs& j, const NormJobs& nj,
                 unsigned* cnt, float eps, int nb) {
  if (j.half)
    k_ctl_apply_rms<true><<<dim3(9, j.n, nb), 256, 0, s>>>(j, nj, cnt, eps);
  else
    k_ctl_apply_rms<false><<<dim3(9, j.n, nb), 256, 0, s>>>(j, nj, cnt, eps);
  Chk("ctl apply rms");
}
void CtlApply(hipStream_t s, const CtlJobs& j, int nb) {
  if (j.half)
    k_ctl_apply<true><<<dim3(9, j.n, nb), 256, 0, s>>>(j);
  else
    k_ctl_apply<false><<<dim3(9, j.n, nb), 256, 0, s>>>(j);
  Chk("ctl_apply");
}
void Tiny(hipStream_t s, const TinyJobs& j, int nb) {
  int rows = 0;
  for (int i = 0; i < j.n; ++i)
    rows += j.rows[i];
  k_tiny<<<dim3((rows + 7) / 8, nb), 256, 0, s>>>(j);
  Chk("tiny");
}
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb, bool pair_reduce) {
  const dim3 grid(8, 1, nb);
  if (a.canonical_e4m3) {
    if (pair_reduce)
      k_kvprep<true, true><<<grid, 128, 0, s>>>(a);
    else
      k_kvprep<false, true><<<grid, 128, 0, s>>>(a);
  } else if (pair_reduce)
    k_kvprep<true><<<grid, 128, 0, s>>>(a);
  else
    k_kvprep<false><<<grid, 128, 0, s>>>(a);
  Chk("kvprep");
}
static void LaunchScalarDenseKv(hipStream_t s, const AttnArgs& a, int rows) {
  const dim3 grid(8, a.dense_kv_end_split - 1, rows);
  if (a.dense_kv_format == DenseKvFormat::kInt8Key)
    ia::attn_decode<4, true, true, DenseKvFormat::kInt8Key><<<grid, 128, 0, s>>>(a, 1);
  else if (a.dense_kv_format == DenseKvFormat::kMxFp8)
    ia::attn_decode<4, true, false, DenseKvFormat::kMxFp8><<<grid, 128, 0, s>>>(a, 1);
  else if (a.dense_kv_format == DenseKvFormat::kE4m3Packed)
    ia::attn_decode<4, true, false, DenseKvFormat::kE4m3Packed><<<grid, 128, 0, s>>>(a, 1);
  else if (a.dense_kv_format == DenseKvFormat::kE4m3Key)
    ia::attn_decode<4, true, false, DenseKvFormat::kE4m3Key><<<grid, 128, 0, s>>>(a, 1);
  else
    ia::attn_decode<4, true, false, DenseKvFormat::kE4m3Reference><<<grid, 128, 0, s>>>(a, 1);
}

void AttnDecode(hipStream_t s, const AttnArgs& a, int nb) {
  const dim3 grid(8, a.nsplit, nb);
  if (a.canonical_e4m3) {
    ia::attn_decode<4, false, false, DenseKvFormat::kOff, false, true>
        <<<grid, 128, 0, s>>>(a);
  } else if (a.dense_kv_end_split > 0) {
    const int end = a.dense_kv_end_split;
    const dim3 tail_grid(8, a.nsplit - end + 1, nb);
    LaunchScalarDenseKv(s, a, nb);
    if (a.qk_int8)
      ia::attn_decode<4, true, true, DenseKvFormat::kOff, true>
          <<<tail_grid, 128, 0, s>>>(a, -end);
    else
      ia::attn_decode<4, true, false, DenseKvFormat::kOff, true>
          <<<tail_grid, 128, 0, s>>>(a, -end);
  } else if (a.qk_int8) {
    if (a.linear_full_kv)
      ia::attn_decode<4, true, true><<<grid, 128, 0, s>>>(a);
    else
      ia::attn_decode<4, false, true><<<grid, 128, 0, s>>>(a);
  } else if (a.linear_full_kv)
    ia::attn_decode<4, true><<<grid, 128, 0, s>>>(a);
  else
    ia::attn_decode<4><<<grid, 128, 0, s>>>(a);
  ia::decode_reduce<false><<<dim3(24, 1, nb), 128, 0, s>>>(a);
  Chk("attn_decode");
}
void KvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                  int nb) {
  const dim3 grid(8, a.nsplit, nb);
  if (a.canonical_e4m3) {
    ia::attn_decode_fused<4, false, false, false, true><<<grid, 128, 0, s>>>(a, kv);
  } else if (a.dense_kv_end_split > 0) {
    const int end = a.dense_kv_end_split;
    const dim3 tail_grid(8, a.nsplit - end + 1, nb);
    LaunchScalarDenseKv(s, a, nb);
    if (a.qk_int8)
      ia::attn_decode_fused<4, true, true, true><<<tail_grid, 128, 0, s>>>(a, kv, -end);
    else
      ia::attn_decode_fused<4, true, false, true><<<tail_grid, 128, 0, s>>>(a, kv, -end);
  } else if (a.qk_int8) {
    if (a.linear_full_kv)
      ia::attn_decode_fused<4, true, true><<<grid, 128, 0, s>>>(a, kv);
    else
      ia::attn_decode_fused<4, false, true><<<grid, 128, 0, s>>>(a, kv);
  } else if (a.linear_full_kv)
    ia::attn_decode_fused<4, true><<<grid, 128, 0, s>>>(a, kv);
  else
    ia::attn_decode_fused<4><<<grid, 128, 0, s>>>(a, kv);
  ia::decode_reduce<false><<<dim3(24, 1, nb), 128, 0, s>>>(a);
  Chk("attn_decode_fused");
}
void BuildSparseKvSummaries(hipStream_t s, const AttnArgs& a, void* summary,
                            int first_block, int block_count) {
  ia::summarize_sparse_k<false><<<dim3(ia::NKV, block_count), ia::HD, 0, s>>>(
      a.slot, nullptr, static_cast<__half*>(summary), first_block);
  Chk("summarize_sparse_k");
}
template<bool PrepareKv>
static void LaunchSparseKvAttention(hipStream_t s, const KvPrepArgs& kv,
                                    const AttnArgs& a, int nb,
                                    const void* summary, int budget_tokens,
                                    int* scratch, int max_blocks, int* share_jobs,
                                    bool adaptive_share = false,
                                    const int* mandatory_ranges = nullptr,
                                    SparseKvSelectOptions selection = {}) {
  const int blocks = std::min(max_blocks,
      (a.chunk * a.nsplit + kSparseKvBlock - 1) / kSparseKvBlock);
  const int budget = budget_tokens / kSparseKvBlock;
  int sort_size = 1;
  while (sort_size < blocks)
    sort_size *= 2;
  const dim3 score_grid(ia::NKV, blocks, nb);
  const dim3 select_grid(ia::NKV, 1, nb);
  const auto select = [&]<bool Mandatory, bool Reuse>() {
    auto* prepared = static_cast<ia::SparseKvPreparedQuery*>(selection.prepared);
    auto* state = static_cast<ia::SparseKvSelectionState*>(selection.reuse);
    auto* key_bounds = Reuse ? reinterpret_cast<float*>(state + ia::NKV) : nullptr;
    if constexpr (PrepareKv) {
      if (selection.compact || Reuse)
        ia::prepare_sparse_selection<<<ia::NKV, ia::kSparseQueryHeads * WS, 0, s>>>(
            a, prepared, state, budget, mandatory_ranges);
      if (selection.compact) {
        const dim3 grouped(ia::NKV,
            (blocks + ia::kSparseScoreWaves - 1) / ia::kSparseScoreWaves);
        ia::score_sparse_k_grouped<Mandatory, Reuse>
            <<<grouped, ia::kSparseCompactThreads, 0, s>>>(
                a, static_cast<const __half*>(summary), scratch, max_blocks, budget,
                mandatory_ranges, prepared, key_bounds);
        ia::compact_sparse_k<Mandatory, Reuse>
            <<<select_grid, ia::kSparseCompactThreads, sort_size * sizeof(uint64_t), s>>>(
                a, scratch, max_blocks, budget, sort_size, mandatory_ranges,
                prepared, state, key_bounds);
        return;
      }
    }
    ia::score_sparse_k<Mandatory, Reuse><<<score_grid, ia::kSparseQueryHeads * WS, 0, s>>>(
        a, static_cast<const __half*>(summary), scratch, max_blocks, budget,
        mandatory_ranges, prepared, key_bounds);
    if (budget <= 128)
      ia::select_sparse_k<128, Mandatory, Reuse>
          <<<select_grid, 128, sort_size * sizeof(uint64_t), s>>>(
              a, scratch, max_blocks, budget, sort_size, mandatory_ranges,
              prepared, state, key_bounds, selection.diagnostics);
    else
      ia::select_sparse_k<256, Mandatory, Reuse>
          <<<select_grid, 256, sort_size * sizeof(uint64_t), s>>>(
              a, scratch, max_blocks, budget, sort_size, mandatory_ranges,
              prepared, state, key_bounds, selection.diagnostics);
  };
  if constexpr (PrepareKv) {
    if (selection.reuse != nullptr) {
      if (mandatory_ranges != nullptr)
        select.template operator()<true, true>();
      else
        select.template operator()<false, true>();
    } else if (mandatory_ranges != nullptr) {
      select.template operator()<true, false>();
    } else {
      select.template operator()<false, false>();
    }
  } else {
    select.template operator()<false, false>();
  }
  const bool trace_overlap = [] {
    if constexpr (PrepareKv)
      return false;
    static const bool enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_SPARSE_KV_OVERLAP_TRACE", false);
    return enabled;
  }();
  if (trace_overlap && nb == ia::kSparseOverlapRows)
    ia::trace_sparse_overlap<<<1, ia::kSparseOverlapThreads, 0, s>>>(
        a.pos, scratch, max_blocks, budget);
  AttnArgs compact = a;
  compact.nsplit = budget;
  if (share_jobs != nullptr && nb == ia::kSparseShareRows) {
    constexpr int pairs = ia::kSparseShareRows / ia::kSparseSharePairRows;
    constexpr int job_threads = 64;
    static_assert(pairs * ia::NKV % job_threads == 0);
    static_assert((1 << ia::kSparseShareRankBits) > 256);
    const dim3 jobs_grid(ia::kSparseSharePairRows * budget, ia::NKV, pairs);
    // 2候補の6 queryを同じWMMAに詰め、K/Vをレジスタから再利用する。
    // PVは従来と同じFP32確率とFMAで、出力は候補固有の選択順位へ置く。
    if (adaptive_share) {
      auto* share_mask = share_jobs + SparseKvVerifyShareScratchWords(budget_tokens);
      ia::build_sparse_share_jobs<true>
          <<<pairs * ia::NKV / job_threads, job_threads, 0, s>>>(
              scratch, max_blocks, budget, share_jobs, share_mask);
      if (trace_overlap)
        ia::trace_sparse_share_gate<<<1, 1, 0, s>>>(a.pos, share_mask);
      ia::attn_decode_rows<4, 2, true, false, false, false,
                           false, false, false, 0, true, false,
                           ia::VerifyHistoryRange::kWhole, false,
                           DenseKvFormat::kOff, false, true>
          <<<jobs_grid, 128, 0, s>>>(compact, share_jobs, 0, share_mask);
      // 集約しない組だけが、元の候補ごとの選択リストと分割順位を使う。
      ia::attn_decode_sparse<false, true><<<dim3(nb, budget, ia::NKV), 128, 0, s>>>(
          compact, kv, scratch, max_blocks, share_mask);
    } else {
      static const bool logged = [] {
        std::fprintf(stderr, "inkling2: sparse physical K/V sharing active rows=64 pair=2\n");
        return true;
      }();
      (void)logged;
      ia::build_sparse_share_jobs<>
          <<<pairs * ia::NKV / job_threads, job_threads, 0, s>>>(
              scratch, max_blocks, budget, share_jobs);
      ia::attn_decode_rows<4, 2, true, false, false, false,
                           false, false, false, 0, true>
          <<<jobs_grid, 128, 0, s>>>(compact, share_jobs);
    }
  } else {
    // 検証では、同じヘッドと選択順位の候補行を隣接させてK/Vを再利用しやすくする。
    const dim3 attention_grid = PrepareKv ? dim3(ia::NKV, budget, nb)
                                          : dim3(nb, budget, ia::NKV);
    if (a.dense_kv_format == DenseKvFormat::kMxFp8)
      ia::attn_decode_sparse<PrepareKv, false, true><<<attention_grid, 128, 0, s>>>(
          compact, kv, scratch, max_blocks);
    else
      ia::attn_decode_sparse<PrepareKv><<<attention_grid, 128, 0, s>>>(
          compact, kv, scratch, max_blocks);
  }
  ia::decode_reduce<false><<<dim3(ia::NH, 1, nb), 128, 0, s>>>(compact);
  Chk("attn_decode_sparse");
}

void SparseKvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                        const void* summary, int budget_tokens, int* scratch,
                        int max_blocks, const int* mandatory_ranges,
                        SparseKvSelectOptions selection) {
  if (a.chunk * a.nsplit <= budget_tokens) {
    KvAttnDecode(s, kv, a);
    return;
  }
  if ((selection.compact || selection.reuse != nullptr) && selection.prepared == nullptr)
    throw std::invalid_argument("inkling2: sparse K/V selection scratch is missing");
  LaunchSparseKvAttention<true>(s, kv, a, 1, summary, budget_tokens, scratch,
                                 max_blocks, nullptr, false, mandatory_ranges, selection);
}

std::size_t SparseKvPreparedQueryBytes() {
  return ia::NKV * sizeof(ia::SparseKvPreparedQuery);
}

std::size_t SparseKvSelectionStateBytes(int max_blocks) {
  return ia::NKV * (sizeof(ia::SparseKvSelectionState) +
                    static_cast<std::size_t>(max_blocks) * sizeof(float));
}

bool ReadSparseKvSelectionCounts(const void* state, SparseKvSelectionCounts& totals) {
  ia::SparseKvSelectionState heads[ia::NKV];
  if (hipMemcpy(heads, state, sizeof(heads), hipMemcpyDeviceToHost) != hipSuccess)
    return false;
  for (const auto& head : heads) {
    totals.reused += head.hits;
    totals.rescored += head.searches;
    totals.comparable += head.comparable;
    totals.unchanged += head.unchanged;
  }
  return true;
}

std::size_t SparseKvVerifyShareScratchWords(int budget_tokens, bool adaptive_share) {
  return static_cast<std::size_t>(ia::kSparseShareRows) * ia::NKV *
         (budget_tokens / kSparseKvBlock) * ia::kSparseShareJobWords +
         (adaptive_share ? ia::kSparseSharePairHeads : 0);
}

void SparseKvVerify(hipStream_t s, const AttnArgs& a, int nb,
                    const void* summary, int budget_tokens, int* scratch,
                    int max_blocks, int* share_jobs, bool adaptive_share) {
  if (a.chunk * a.nsplit <= budget_tokens) {
    AttnDecode(s, a, nb);
    return;
  }
  LaunchSparseKvAttention<false>(s, {}, a, nb, summary, budget_tokens, scratch,
                                  max_blocks, share_jobs, adaptive_share);
}
static void LaunchVerifyDecodeReduce(hipStream_t s, const AttnArgs& a, int nb) {
  const dim3 grid(24, 1, nb);
  if (a.attn_history_split) {
    if (a.reduce_history_inline)
      ia::decode_reduce_history_split<true><<<grid, 128, 0, s>>>(a);
    else
      ia::decode_reduce_history_split<false><<<grid, 256, 0, s>>>(a);
  } else
    ia::decode_reduce<true><<<grid, 128, 0, s>>>(a);
}

void PackVerifyKv(hipStream_t s, const SlotEntry* source,
                  const PackedVerifyKv* packed, int first, int end) {
  constexpr int kThreads = 256, kWordsPerRow = ia::CELL / 4, kVisits = 48;
  const auto words = static_cast<std::size_t>(end - first) * kWordsPerRow;
  ia::pack_verify_kv<<<dim3((words + kThreads - 1) / kThreads, kVisits),
                       kThreads, 0, s>>>(source, packed, first, end);
  Chk("pack_verify_kv");
}

void PackDenseKv(hipStream_t s, const SlotEntry* source,
                     const PackedVerifyKv* packed, int first, int end,
                     const DenseKvVisits& visits, int count, DenseKvFormat mode,
                     bool adjust_mxfp8_exponent) {
  if (first < 0 || end <= first || first % kVerifyVTileRows ||
      end % kVerifyVTileRows || count <= 0 || count > kDecodeSlotVisits ||
      mode == DenseKvFormat::kOff)
    throw std::invalid_argument("inkling2: invalid dense KV packing range, format or visit count");
  if (mode == DenseKvFormat::kInt8Key) {
    ia::pack_dense_int8_key<<<dim3(end - first, count), ia::NKV * WS, 0, s>>>(
        source, packed, visits, first);
    Chk("pack_dense_int8_key");
    return;
  }
  if (mode == DenseKvFormat::kMxFp8) {
    const dim3 grid(end - first, count);
    if (adjust_mxfp8_exponent)
      ia::pack_dense_mxfp8<true><<<grid, ia::NKV * WS, 0, s>>>(source, packed, visits, first);
    else
      ia::pack_dense_mxfp8<false><<<grid, ia::NKV * WS, 0, s>>>(source, packed, visits, first);
    Chk("pack_dense_mxfp8");
    return;
  }
  const dim3 grid(ia::NKV, (end - first) / kVerifyVTileRows, count);
  if (mode == DenseKvFormat::kE4m3Packed)
    ia::pack_dense_kv_e4m3<DenseKvFormat::kE4m3Packed><<<grid, ia::HD, 0, s>>>(source, packed, visits, first);
  else if (mode == DenseKvFormat::kE4m3Key)
    ia::pack_dense_kv_e4m3<DenseKvFormat::kE4m3Key><<<grid, ia::HD, 0, s>>>(source, packed, visits, first);
  else
    ia::pack_dense_kv_e4m3<DenseKvFormat::kE4m3Reference><<<grid, ia::HD, 0, s>>>(source, packed, visits, first);
  Chk("pack_dense_kv_e4m3");
}

template<int Rows>
static void LaunchGroupedDenseKv(hipStream_t s, const AttnArgs& a, int groups,
                                     int launch_splits) {
  constexpr auto kWhole = ia::VerifyHistoryRange::kWhole;
  const int end = a.dense_kv_end_split;
  const auto grid_for = [&](int splits) {
    return a.kv_l2_order ? dim3(splits * groups, ia::NKV)
                         : dim3(ia::NKV * groups, splits);
  };
  const auto grid = grid_for(end - 1);
  const auto tail_grid = grid_for(launch_splits - end + 1);
  if (a.dense_kv_format == DenseKvFormat::kInt8Key) {
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, true, DenseKvFormat::kInt8Key>
        <<<grid, 128, 0, s>>>(a, nullptr, 1);
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, true, DenseKvFormat::kOff, true>
        <<<tail_grid, 128, 0, s>>>(a, nullptr, -end);
    return;
  }
  if (a.dense_kv_format == DenseKvFormat::kMxFp8)
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, false, DenseKvFormat::kMxFp8>
        <<<grid, 128, 0, s>>>(a, nullptr, 1);
  else if (a.dense_kv_format == DenseKvFormat::kE4m3Packed)
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, false, DenseKvFormat::kE4m3Packed>
        <<<grid, 128, 0, s>>>(a, nullptr, 1);
  else if (a.dense_kv_format == DenseKvFormat::kE4m3Key)
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, false, DenseKvFormat::kE4m3Key>
        <<<grid, 128, 0, s>>>(a, nullptr, 1);
  else
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, kWhole, false, DenseKvFormat::kE4m3Reference>
        <<<grid, 128, 0, s>>>(a, nullptr, 1);
  ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                       0, false, true, kWhole, false, DenseKvFormat::kOff, true>
      <<<tail_grid, 128, 0, s>>>(a, nullptr, -end);
}

template<int NB, bool LazyKv = false>
static void LaunchVerifyDecodeRows(hipStream_t s, const AttnArgs& a,
                                   const dim3& grid) {
  constexpr int kThreads = 128;
  if (a.packed_kv) {
    if (a.verify_v_tiled) {
      if (a.attn_history_pv_fused)
        ia::attn_decode_rows<4, NB, true, true, true, true, false, true>
            <<<grid, kThreads, 0, s>>>(a);
      else if (a.attn_pv_wmma)
        ia::attn_decode_rows<4, NB, true, true, true, false, false, true>
            <<<grid, kThreads, 0, s>>>(a);
      else
        ia::attn_decode_rows<4, NB, true, false, true, false, false, true>
            <<<grid, kThreads, 0, s>>>(a);
    } else if (a.attn_history_pv_fused)
      ia::attn_decode_rows<4, NB, true, true, true, true, true>
          <<<grid, kThreads, 0, s>>>(a);
    else if (a.attn_pv_wmma)
      ia::attn_decode_rows<4, NB, true, true, true, false, true>
          <<<grid, kThreads, 0, s>>>(a);
    else
      ia::attn_decode_rows<4, NB, true, false, true, false, true>
          <<<grid, kThreads, 0, s>>>(a);
  } else if (a.attn_history_pv_fused) {
    if (a.qk_int8) {
      if (a.linear_full_kv)
        ia::attn_decode_rows<4, NB, true, true, true, true, false, false, false,
                             0, false, true, ia::VerifyHistoryRange::kWhole, true>
            <<<grid, kThreads, 0, s>>>(a);
      else
        ia::attn_decode_rows<4, NB, true, true, true, true, false, false, false,
                             0, false, false, ia::VerifyHistoryRange::kWhole, true>
            <<<grid, kThreads, 0, s>>>(a);
    } else if (a.attn_pv_wave_pack)
      ia::attn_decode_rows<4, NB, true, true, true, true, false, false, true>
          <<<grid, kThreads, 0, s>>>(a);
    else if (a.linear_full_kv)
      ia::attn_decode_rows<4, NB, true, true, true, true, false, false, false,
                           0, false, true>
          <<<grid, kThreads, 0, s>>>(a);
    else
      ia::attn_decode_rows<4, NB, true, true, true, true>
          <<<grid, kThreads, 0, s>>>(a);
  } else if (a.attn_pv_wmma) {
    if (a.kv_l2_order || a.attn_history_fast)
      ia::attn_decode_rows<4, NB, true, true, true><<<grid, kThreads, 0, s>>>(a);
    else
      ia::attn_decode_rows<4, NB, true, true><<<grid, kThreads, 0, s>>>(a);
  } else if (a.kv_l2_order || a.attn_history_fast) {
    // 新経路ではKとVを使う直前に読み、同時に保持するレジスタを減らす。
    ia::attn_decode_rows<4, NB, true, false, true><<<grid, kThreads, 0, s>>>(a);
  } else {
    ia::attn_decode_rows<4, NB, LazyKv><<<grid, kThreads, 0, s>>>(a);
  }
}

template<int Rows>
static void LaunchFullKvVerifyRows(hipStream_t s, const AttnArgs& a, const dim3& grid) {
  if (a.attn_history_pv_fused && !a.attn_pv_wave_pack)
    ia::attn_decode_rows<4, Rows, true, true, true, true, false, false, false,
                         0, false, true, ia::VerifyHistoryRange::kWhole,
                         false, DenseKvFormat::kOff, false, false, true>
        <<<grid, 128, 0, s>>>(a);
  else
    ia::attn_decode_rows<4, Rows, true, false, true, false, false, false, false,
                         0, false, false, ia::VerifyHistoryRange::kWhole,
                         false, DenseKvFormat::kOff, false, false, true>
        <<<grid, 128, 0, s>>>(a);
}

void AttnDecodeRows(hipStream_t s, const AttnArgs& a0, int nb,
                    int max_rows_per_group, bool avoid_register_spills,
                    int verify_split_grid, int l2_stripe_splits,
                    int wide_history_min_pos) {
  // 幅64の25+25+14位置はどのチャンクも実効グループ幅5。全幅で
  // 同じ境界を使用し、位置20・25から始まる2組に同じKVタイルを渡す。
  constexpr int kWideVerifyRows = 64;
  constexpr int kWideVerifyChunk = 25;
  constexpr int kWideVerifyGroup = 5;
  if (a0.kv_history_wide && nb == kWideVerifyRows &&
      a0.verify_chunk_rows == kWideVerifyChunk &&
      max_rows_per_group == kWideVerifyGroup) {
    AttnDecodeRowsSharedKv(s, a0, nb);
    return;
  }
  AttnArgs a = a0;
  a.nrows = nb;
  int launch_splits = a.nsplit;
  if (a.verify_live_splits)
    a.skip_empty_splits = true;
  if (verify_split_grid > 0) {
    // 作業領域の配置と縮約順を保ち、起動する末尾だけを切る。
    launch_splits = std::min(a.nsplit, verify_split_grid);
    a.skip_empty_splits = true;
  }
  // Each group shares KV across at most five rows (15 of 16 query slots).
  const int planned_groups = (nb + max_rows_per_group - 1) / max_rows_per_group;
  const int per = (nb + planned_groups - 1) / planned_groups;
  const int groups = (nb + per - 1) / per;  // same partition as the kernel
  constexpr int kKvHeads = 8;
  if (a.canonical_e4m3) {
    const auto grid_for = [&](int splits) {
      return a.kv_l2_order ? dim3(splits * groups, kKvHeads)
                           : dim3(kKvHeads * groups, splits);
    };
    const int complete = nb == kWideVerifyRows && per == kWideVerifyGroup &&
        wide_history_min_pos >= ia::WIN && a.attn_history_pv_fused &&
        !a.attn_pv_wave_pack
        ? std::min(launch_splits, (wide_history_min_pos - ia::WIN + 1) / a.chunk)
        : 0;
    if (complete > 0) {
      ia::attn_decode_rows<4, kWideVerifyGroup, true, true, true, true,
                           false, false, false, 0, false, true,
                           ia::VerifyHistoryRange::kComplete, false,
                           DenseKvFormat::kOff, false, false, true>
          <<<grid_for(complete), 128, 0, s>>>(a);
      if (complete < launch_splits)
        ia::attn_decode_rows<4, kWideVerifyGroup, true, true, true, true,
                             false, false, false, 0, false, false,
                             ia::VerifyHistoryRange::kRemainder, false,
                             DenseKvFormat::kOff, false, false, true>
            <<<grid_for(launch_splits - complete), 128, 0, s>>>(a, nullptr, complete);
    } else {
      const auto grid = grid_for(launch_splits);
      switch (per) {
        case 1: AttnDecode(s, a, nb); return;
        case 2: LaunchFullKvVerifyRows<2>(s, a, grid); break;
        case 3: LaunchFullKvVerifyRows<3>(s, a, grid); break;
        case 4: LaunchFullKvVerifyRows<4>(s, a, grid); break;
        default: LaunchFullKvVerifyRows<5>(s, a, grid); break;
      }
    }
    LaunchVerifyDecodeReduce(s, a, nb);
    Chk("canonical_e4m3_verify");
    return;
  }
  if (a.dense_kv_end_split > 0) {
    switch (per) {
      case 2: LaunchGroupedDenseKv<2>(s, a, groups, launch_splits); break;
      case 3: LaunchGroupedDenseKv<3>(s, a, groups, launch_splits); break;
      case 4: LaunchGroupedDenseKv<4>(s, a, groups, launch_splits); break;
      default: LaunchGroupedDenseKv<5>(s, a, groups, launch_splits); break;
    }
    LaunchVerifyDecodeReduce(s, a, nb);
    Chk("attn_decode_rows_dense_kv");
    return;
  }
  if (nb == kWideVerifyRows && per == kWideVerifyGroup && l2_stripe_splits == 0 &&
      wide_history_min_pos >= ia::WIN && a.attn_history_pv_fused &&
      !a.attn_pv_wave_pack && !a.packed_kv) {
    // split の番号と出力領域は共通。相対位置バイアスに届かない完全
    // 分割だけを直接読み込み、端数や直近の判定は従来の経路に残す。
    const int complete = std::min(
        launch_splits, (wide_history_min_pos - ia::WIN + 1) / a.chunk);
    if (complete > 0) {
      const auto grid_for = [&](int splits) {
        return a.kv_l2_order ? dim3(splits * groups, kKvHeads)
                             : dim3(kKvHeads * groups, splits);
      };
      ia::attn_decode_rows<4, kWideVerifyGroup, true, true, true, true,
                           false, false, false, 0, false, true,
                           ia::VerifyHistoryRange::kComplete>
          <<<grid_for(complete), 128, 0, s>>>(a);
      if (complete < launch_splits)
        ia::attn_decode_rows<4, kWideVerifyGroup, true, true, true, true,
                             false, false, false, 0, false, false,
                             ia::VerifyHistoryRange::kRemainder>
            <<<grid_for(launch_splits - complete), 128, 0, s>>>(a, nullptr, complete);
      LaunchVerifyDecodeReduce(s, a, nb);
      Chk("attn_decode_rows_history_range");
      return;
    }
  }
  if (nb == kWideVerifyRows && l2_stripe_splits > 0 &&
      launch_splits % l2_stripe_splits == 0) {
    const dim3 grid(groups * l2_stripe_splits * kKvHeads,
                   launch_splits / l2_stripe_splits);
    const auto launch = [&]<int Stripe>() {
      ia::attn_decode_rows<4, kWideVerifyGroup, true, true, true, true,
                           false, false, false, Stripe>
          <<<grid, 128, 0, s>>>(a);
    };
    switch (l2_stripe_splits) {
      case 2: launch.template operator()<2>(); break;
      case 4: launch.template operator()<4>(); break;
      case 8: launch.template operator()<8>(); break;
      default: throw std::invalid_argument("invalid verification attention L2 stripe");
    }
    LaunchVerifyDecodeReduce(s, a, nb);
    Chk("attn_decode_rows_l2_stripe");
    return;
  }
  const dim3 grid = a.kv_l2_order ? dim3(launch_splits * groups, kKvHeads)
                                 : dim3(kKvHeads * groups, launch_splits);
  switch (per) {
    case 2:
      LaunchVerifyDecodeRows<2>(s, a, grid);
      break;
    case 3:
      LaunchVerifyDecodeRows<3>(s, a, grid);
      break;
    case 4:
      if (avoid_register_spills)
        LaunchVerifyDecodeRows<4, true>(s, a, grid);
      else
        LaunchVerifyDecodeRows<4>(s, a, grid);
      break;
    default:
      LaunchVerifyDecodeRows<5>(s, a, grid);
      break;
  }
  LaunchVerifyDecodeReduce(s, a, nb);
  Chk("attn_decode_rows");
}
template<int Rows, bool PadK, bool KOnly>
static void LaunchPairedDecodeTiles(hipStream_t s, const AttnArgs& a,
                                    const dim3& grid) {
  constexpr int kWavesPerGroup = 4;
  constexpr int kPairedThreads = 2 * kWavesPerGroup * 32;
  const auto launch = [&]<bool DoubleBuffer, bool ExperimentalLayout>() {
    ia::attn_decode_rows_shared_kv<kWavesPerGroup, Rows, PadK, KOnly,
                                   DoubleBuffer, ExperimentalLayout>
        <<<grid, kPairedThreads, 0, s>>>(a);
  };
  if (a.kv_l2_order || a.attn_history_fast) {
    if (a.kv_lds_double_buffer)
      launch.template operator()<true, true>();
    else
      launch.template operator()<false, true>();
  } else if (a.kv_lds_double_buffer) {
    launch.template operator()<true, false>();
  } else {
    launch.template operator()<false, false>();
  }
}

template<int Rows>
static void LaunchPairedDecodeTiles(hipStream_t s, const AttnArgs& a,
                                    const dim3& grid) {
  if (a.kv_lds_pad_k) {
    if (a.kv_lds_k_only)
      LaunchPairedDecodeTiles<Rows, true, true>(s, a, grid);
    else
      LaunchPairedDecodeTiles<Rows, true, false>(s, a, grid);
  } else if (a.kv_lds_k_only) {
    LaunchPairedDecodeTiles<Rows, false, true>(s, a, grid);
  } else {
    LaunchPairedDecodeTiles<Rows, false, false>(s, a, grid);
  }
}

void AttnDecodeRowsSharedKv(hipStream_t s, const AttnArgs& a0, int nb) {
  constexpr int kMaxRowsPerGroup = 5;
  constexpr int kKvHeads = 8;
  const int planned_groups = (nb + kMaxRowsPerGroup - 1) / kMaxRowsPerGroup;
  const int per = (nb + planned_groups - 1) / planned_groups;
  const int groups = (nb + per - 1) / per;
  const bool separate_tail = a0.kv_lds_tail_direct && groups % 2 != 0;
  const int paired_rows = separate_tail ? (groups - 1) * per : nb;
  const int blocks = (groups + (separate_tail ? 0 : 1)) / 2;
  AttnArgs a = a0;
  a.nrows = paired_rows;
  a.skip_empty_splits = false;
  const dim3 grid = a.kv_l2_order ? dim3(blocks * a.nsplit, kKvHeads, 1)
                                 : dim3(kKvHeads * blocks, a.nsplit, 1);
  if (blocks > 0) {
    switch (per) {
      case 3: LaunchPairedDecodeTiles<3>(s, a, grid); break;
      case 4: LaunchPairedDecodeTiles<4>(s, a, grid); break;
      default: LaunchPairedDecodeTiles<5>(s, a, grid); break;
    }
    LaunchVerifyDecodeReduce(s, a, paired_rows);
    Chk("attn_decode_rows_shared_kv");
  }
  if (separate_tail) {
    // 同じ行ストライドで末尾だけを従来経路に渡す。
    AttnArgs tail = a0;
    tail.kv_history_wide = false;
    const auto offset = static_cast<size_t>(paired_rows);
    tail.pos += offset;
    if (tail.verify_live_splits)
      tail.verify_live_splits += offset;
    tail.q += offset * tail.ldp;
    tail.r += offset * tail.ldp;
    if (tail.gate != nullptr)
      tail.gate += offset * tail.ldp;
    tail.sink += offset * 24;
    tail.out += offset * 3072;
    tail.ws_o += offset * tail.ws_tok * 128;
    tail.ws_m += offset * tail.ws_tok;
    tail.ws_l += offset * tail.ws_tok;
    AttnDecodeRows(s, tail, nb - paired_rows, per,
                   a0.kv_lds_tail_avoid_spills);
  }
}
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb) {
  k_conv_resid<<<dim3(9, 1, nb), 256, 0, s>>>(a);
  Chk("conv_resid");
}
__device__ __forceinline__ void CommitConvHistory(
    const SlotEntry* tbl, const float* cap, int keep, int row0, int ch, int slot) {
  if (ch >= 6656)
    return;
  float* st = tbl[slot].conv + (size_t)ch * 3;
  const float* cp = cap + ((size_t)slot * 6656 + ch) * kVerifyRows + row0;
  // the last three of [st[0..3), cp[0..keep)]
  float v[3];
  for (int i = 0; i < 3; ++i) {
    const int j = keep + i;
    v[i] = j < 3 ? st[j] : cp[j - 3];
  }
  for (int i = 0; i < 3; ++i)
    st[i] = v[i];
}
template<bool Conditional = false, bool Tiles = false>
__global__ void __launch_bounds__(256)
    k_rows_argmax1(const float* x, int n, float* ws,
                  const int* fallback = nullptr) {
  if constexpr (Conditional) {
    if (!*fallback)
      return;
  }
  const int r = blockIdx.y;
  const float* xr = x + (size_t)r * n * (Tiles ? 2 : 1);
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float y = xr[i * (Tiles ? 2 : 1)];
    const int id = Tiles ? __float_as_int(xr[2 * i + 1]) : i;
    if (y > v || (Tiles && y == v && id < ix)) {
      v = y;
      ix = id;
    }
  }
  __shared__ float bv[8];
  __shared__ int bi[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(ix, o, 32);
    if (ov > v || (ov == v && oi < ix)) {
      v = ov;
      ix = oi;
    }
  }
  if (threadIdx.x % 32 == 0) {
    bv[threadIdx.x / 32] = v;
    bi[threadIdx.x / 32] = ix;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      if (bv[w] > v || (bv[w] == v && bi[w] < ix)) {
        v = bv[w];
        ix = bi[w];
      }
    float* o = ws + ((size_t)r * gridDim.x + blockIdx.x) * 2;
    o[0] = v;
    o[1] = __int_as_float(ix);
  }
}

__global__ void __launch_bounds__(256)
    k_conv_commit(const SlotEntry* tbl, const float* cap, int keep, int row0) {
  CommitConvHistory(tbl, cap, keep, row0,
                    blockIdx.x * 256 + threadIdx.x, blockIdx.y);
}

constexpr int kCommitChannelsPerGridRow = 26 * 256;
constexpr int kCommitLogitsPerThread = 8;

__global__ void k_find_verified_prefix(const int* tokens, const int* winners,
                                       int rows, int* decision) {
  int keep = rows;
  for (int i = static_cast<int>(threadIdx.x) + 1; i < rows; i += 32)
    if (winners[i - 1] != tokens[i])
      keep = min(keep, i);
  for (int delta = 16; delta > 0; delta /= 2)
    keep = min(keep, __shfl_xor(keep, delta, 32));
  if (threadIdx.x == 0) {
    decision[0] = keep;
    decision[1] = winners[keep - 1];
  }
}

template <bool DeviceKeep = false>
__global__ void __launch_bounds__(256)
    k_conv_commit_and_logits(const float* capture, CommitConvSlice conv,
                             CommitLogitRow logits, const int* decision) {
  const int channel = blockIdx.x * 256 + threadIdx.x;
  const int slot = blockIdx.y;
  if constexpr (DeviceKeep)
    conv.keep = decision[0];
  if (slot < kDecodeSlotVisits) {
    CommitConvHistory(conv.table, capture, conv.keep, conv.first, channel, slot);
    return;
  }
  if constexpr (DeviceKeep)
    logits.source += static_cast<std::size_t>(conv.keep - 1) * logits.count;
  // 各waveは連続要素をコピーする。語彙行が16バイト境界に揃う前提を置かない。
  const int first = (slot - kDecodeSlotVisits) *
                    kCommitChannelsPerGridRow * kCommitLogitsPerThread + channel;
#pragma unroll
  for (int i = 0; i < kCommitLogitsPerThread; ++i) {
    const int index = first + i * kCommitChannelsPerGridRow;
    if (index < logits.count)
      logits.destination[index] = logits.source[index];
  }
}

__global__ void __launch_bounds__(256)
    k_conv_commit_batch(const float* capture, CommitConvBatch batch) {
  const auto& session = batch.sessions[blockIdx.z];
  CommitConvHistory(session.table, capture, session.keep, session.first,
                    blockIdx.x * 256 + threadIdx.x, blockIdx.y);
}

template<bool Conditional = false>
__global__ void k_rows_argmax2(const float* ws, int nb, int* out,
                               const int* fallback = nullptr) {
  if constexpr (Conditional) {
    if (!*fallback)
      return;
  }
  const int r = threadIdx.x;
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int b = 0; b < nb; ++b) {
    const float y = ws[((size_t)r * nb + b) * 2];
    const int i = __float_as_int(ws[((size_t)r * nb + b) * 2 + 1]);
    if (y > v || (y == v && i < ix)) {
      v = y;
      ix = i;
    }
  }
  out[r] = ix == 0x7fffffff ? 0 : ix;
}
void RowsArgmax(hipStream_t s, const float* x, int rows, int n, float* ws,
                int* out) {
  constexpr int nb = 64;
  k_rows_argmax1<><<<dim3(nb, rows), 256, 0, s>>>(x, n, ws);
  k_rows_argmax2<><<<1, rows, 0, s>>>(ws, nb, out);
  Chk("rows_argmax");
}

namespace {
int HeadTileCount(int vocab) { return (vocab + 15) / 16; }
}  // namespace

std::size_t HeadTileMaxFloats(int rows, int vocab) {
  return static_cast<std::size_t>(rows) * HeadTileCount(vocab) * 2;
}

void HeadTileArgmax(hipStream_t s, const float* tiles, int rows, int vocab,
                    float* ws, int* winners) {
  constexpr int kBlocks = 8;
  k_rows_argmax1<false, true><<<dim3(kBlocks, rows), 256, 0, s>>>(
      tiles, HeadTileCount(vocab), ws);
  k_rows_argmax2<><<<1, rows, 0, s>>>(ws, kBlocks, winners);
  Chk("head_tile_argmax");
}

namespace {
constexpr int kHeadK = 2304, kHeadUnits = kHeadK / 32;
constexpr int kHeadPackedBytes = 18, kHeadQ8Bytes = 34;
constexpr float kShortlistMargin = 0.75f;

__global__ void PackApproxHead(const uint8_t* q8, uint8_t* packed, int units) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= units)
    return;
  const uint8_t* src = q8 + size_t(i) * kHeadQ8Bytes;
  uint8_t* dst = packed + size_t(i) * kHeadPackedBytes;
  dst[0] = src[0];
  dst[1] = src[1];
  for (int j = 0; j < 16; ++j) {
    const int lo = min(7, max(-8, (static_cast<int8_t>(src[j + 2]) + 136) / 16 - 8));
    const int hi = min(7, max(-8, (static_cast<int8_t>(src[j + 18]) + 136) / 16 - 8));
    dst[j + 2] = (lo & 15) | ((hi & 15) << 4);
  }
}

template <int Rows, bool Quantized>
__global__ void ScoreApproxHead(const uint8_t* packed, const float* x,
                                const v4u* qa, const float* qs, float* scores,
                                int vocab, float softcap, int res) {
  __shared__ v4u aq[Rows * 4 * kHeadUnits];
  __shared__ float asc[Rows * 2 * kHeadK / 16];
  if constexpr (Quantized) {
    const std::size_t first = static_cast<std::size_t>(blockIdx.y) * Rows;
    load_quantized_act<kHeadK, Rows>(qa + first * 4 * kHeadUnits,
        qs + first * 2 * (kHeadK / 16), 1, aq, asc);
    scores += first * vocab;
  } else {
    static_assert(Rows == 1);
    quant_act<kHeadK, 1, 32>(x, aq, asc, res);
  }
  const int word = threadIdx.x % 32;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const uint8_t* weights = packed + size_t(min(row, vocab - 1)) *
                                     kHeadUnits * kHeadPackedBytes;
  float score[Rows] = {};
#pragma unroll
  for (int base = 0; base < kHeadUnits; base += 32) {
    const int unit = base + word;
    if (unit < kHeadUnits) {
      const uint8_t* p = weights + unit * kHeadPackedBytes;
      v4u lo, hi;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t u;
        __builtin_memcpy(&u, p + 2 + 4 * j, sizeof(u));
        lo[j] = (u & 0x0f0f0f0fu) << 4;
        hi[j] = u & 0xf0f0f0f0u;
      }
      __half scale;
      __builtin_memcpy(&scale, p, sizeof(scale));
      const float d = __half2float(scale);
      q8_unit_c<Rows, kHeadK>(lo, hi, d, aq, asc, unit, 0, score);
      if (res)
        q8_unit_c<Rows, kHeadK>(lo, hi, d, aq + Rows * 2 * kHeadUnits,
                               asc + Rows * (kHeadK / 16), unit, 0, score);
    }
  }
#pragma unroll
  for (int j = 0; j < Rows; ++j) {
    float v = score[j];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor(v, off, 32);
    if (row < vocab && word == 0)
      scores[static_cast<std::size_t>(j) * vocab + row] =
          softcap > 0.f ? softcap * tanhf(v / softcap) : v;
  }
}

__global__ void SelectApproxHead(const float* scores, int vocab, const int* winner,
                                int* count, int* ids, int* fallback) {
  const float best = scores[*winner];
  if (!isfinite(best)) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
      *fallback = 1;
    return;
  }
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < vocab && scores[i] >= best - kShortlistMargin) {
    const int j = atomicAdd(count, 1);
    if (j < kApproxHeadShortlist)
      ids[j] = i;
  }
}

__global__ void RescoreApproxHead(const uint8_t* q8, const float* x,
                                 const int* count, const int* ids,
                                 float* exact, float softcap, int res) {
  if (*count > kApproxHeadShortlist || blockIdx.x >= *count)
    return;
  __shared__ v4u aq[4 * kHeadUnits];
  __shared__ float asc[2 * kHeadK / 16];
  quant_act<kHeadK, 1, 32>(x, aq, asc, res);
  const size_t row = ids[blockIdx.x];
  float score[1];
  row_dot<FMT_Q8, kHeadK, 32, 1>(
      q8 + row * kHeadUnits * kHeadQ8Bytes, aq, asc, 2 * kHeadUnits,
      kHeadK / 16, res, 0, threadIdx.x, score);
  if (threadIdx.x == 0)
    exact[blockIdx.x] = softcap > 0.f ? softcap * tanhf(score[0] / softcap) : score[0];
}

__global__ void ResolveApproxHead(const float* approx, const float* exact,
                                 const int* count, const int* ids, int* winner,
                                 int* fallback) {
  if (*count <= 0 || *count > kApproxHeadShortlist) {
    *fallback = 1;
    return;
  }
  const float approx_best = approx[*winner];
  float exact_best = -INFINITY;
  float max_error = 0.f;
  int best_id = 0x7fffffff;
  for (int j = 0; j < *count; ++j) {
    const float v = exact[j];
    if (!isfinite(v)) {
      *fallback = 1;
      return;
    }
    const int id = ids[j];
    max_error = fmaxf(max_error, fabsf(v - approx[id]));
    if (v > exact_best || (v == exact_best && id < best_id)) {
      exact_best = v;
      best_id = id;
    }
  }
  // Observed shortlist error is a heuristic, not a bound on unscored rows.
  if (exact_best <= approx_best - kShortlistMargin + max_error) {
    *fallback = 1;
    return;
  }
  *winner = best_id;
}
}  // namespace

std::size_t ApproxHeadBytes(int vocab) {
  return static_cast<std::size_t>(vocab) * kHeadUnits * kHeadPackedBytes;
}

void BuildApproxHead(hipStream_t s, const void* q8, void* packed, int vocab) {
  constexpr int threads = 256;
  const int units = vocab * kHeadUnits;
  PackApproxHead<<<(units + threads - 1) / threads, threads, 0, s>>>(
      static_cast<const uint8_t*>(q8), static_cast<uint8_t*>(packed), units);
  Chk("build approximate head");
}

void ScoreInt4Head(hipStream_t s, const void* packed, const void* qa, const float* qs,
                   float* scores, int vocab, int rows, float softcap) {
  constexpr int threads = 256, rows_per_block = threads / 32;
  constexpr int tile = 4;
  const int vocab_tiles = (vocab + rows_per_block - 1) / rows_per_block;
  const int full = rows / tile * tile;
  const auto* planes = static_cast<const v4u*>(qa);
  const auto* weights = static_cast<const uint8_t*>(packed);
  if (full > 0)
    ScoreApproxHead<tile, true><<<dim3(vocab_tiles, full / tile), threads, 0, s>>>(
        weights, nullptr, planes, qs, scores, vocab, softcap, g_res);
  if (full < rows)
    ScoreApproxHead<1, true><<<dim3(vocab_tiles, rows - full), threads, 0, s>>>(
        weights, nullptr, planes + full * 4 * kHeadUnits,
        qs + full * 2 * (kHeadK / 16), scores + static_cast<std::size_t>(full) * vocab,
        vocab, softcap, g_res);
  Chk("int4 vocabulary scores");
}

void ApproxHeadArgmax(hipStream_t s, const ApproxHeadArgs& a) {
  constexpr int threads = 256, blocks = 64, rows_per_block = threads / 32;
  auto* count = a.control;
  auto* fallback = count + 1;
  auto* ids = count + 2;
  const auto* q8 = static_cast<const uint8_t*>(a.q8);
  Chk("before approximate head");
  const auto reset = hipMemsetAsync(count, 0, 2 * sizeof(int), s);
  if (reset != hipSuccess)
    throw std::runtime_error("inkling2: reset approximate head control failed");
  ScoreApproxHead<1, false>
      <<<(a.vocab + rows_per_block - 1) / rows_per_block, threads, 0, s>>>(
          static_cast<const uint8_t*>(a.packed), a.x, nullptr, nullptr,
          a.scores, a.vocab, a.softcap, g_res);
  RowsArgmax(s, a.scores, 1, a.vocab, a.reduction, a.winner);
  SelectApproxHead<<<(a.vocab + threads - 1) / threads, threads, 0, s>>>(
      a.scores, a.vocab, a.winner, count, ids, fallback);
  RescoreApproxHead<<<kApproxHeadShortlist, 32, 0, s>>>(
      q8, a.x, count, ids, a.exact, a.softcap, g_res);
  ResolveApproxHead<<<1, 1, 0, s>>>(
      a.scores, a.exact, count, ids, a.winner, fallback);
  k_gemv<FMT_Q8, kHeadK, 32, 1, rows_per_block, 1, true>
      <<<(a.vocab + rows_per_block - 1) / rows_per_block, threads, 0, s>>>(
          q8, a.x, a.scores, a.vocab, a.softcap, g_res, fallback);
  k_rows_argmax1<true><<<blocks, threads, 0, s>>>(
      a.scores, a.vocab, a.reduction, fallback);
  k_rows_argmax2<true><<<1, 1, 0, s>>>(a.reduction, blocks, a.winner, fallback);
  Chk("approximate head");
}

#include "src/models/inkling2/hip/dense_w3_head.inc"

namespace {
constexpr int kLsBlocks = 64;
constexpr int kLsStride = 2 * kLsBlocks + 1;

__device__ __forceinline__ double wsum_d(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}

__global__ void __launch_bounds__(256) k_ls_max(LinearSampleArgs a) {
  const int r = blockIdx.y;
  if (!(a.temp[r] > 0.f))
    return;
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = blockIdx.x * per, hi = min(a.vocab, lo + per);
  const float* x = a.logits + (size_t)r * a.vocab;
  float v = -INFINITY;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float y = x[i];
    if (isfinite(y) && y > v)
      v = y;
  }
  __shared__ float red[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      v = fmaxf(v, red[w]);
    a.ws[(size_t)r * kLsStride + blockIdx.x] = static_cast<double>(v);
  }
}

__global__ void __launch_bounds__(256) k_ls_sum(LinearSampleArgs a) {
  const int r = blockIdx.y;
  const float t_f = a.temp[r];
  if (!(t_f > 0.f))
    return;
  __shared__ double red[8];
  __shared__ double mx_s;
  double* ws = a.ws + (size_t)r * kLsStride;
  if (threadIdx.x == 0) {
    double m = -INFINITY;
    for (int b = 0; b < kLsBlocks; ++b)
      if (ws[b] > m)
        m = ws[b];
    mx_s = m;
  }
  __syncthreads();
  const double m = mx_s;
  const double inv_t = 1.0 / static_cast<double>(t_f);
  const float mp = a.min_p[r];
  const double thr =
      mp > 0.f ? m + static_cast<double>(t_f) * log(static_cast<double>(mp))
               : -INFINITY;
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = blockIdx.x * per, hi = min(a.vocab, lo + per);
  const float* x = a.logits + (size_t)r * a.vocab;
  double z = 0.0;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float y = x[i];
    if (isfinite(y) && static_cast<double>(y) >= thr)
      z += exp((static_cast<double>(y) - m) * inv_t);
  }
  z = wsum_d(z);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w)
      s += red[w];
    ws[kLsBlocks + blockIdx.x] = s;
    if (blockIdx.x == 0)
      ws[2 * kLsBlocks] = m;
  }
}

__global__ void __launch_bounds__(256) k_ls_pick(LinearSampleArgs a) {
  const int r = blockIdx.x;
  const float t_f = a.temp[r];
  if (!(t_f > 0.f))
    return;
  __shared__ int chunk;
  __shared__ double before, total;
  __shared__ double part[256];
  const double* ws = a.ws + (size_t)r * kLsStride;
  const double m = ws[2 * kLsBlocks];
  const double inv_t = 1.0 / static_cast<double>(t_f);
  const float mp = a.min_p[r];
  const double thr =
      mp > 0.f ? m + static_cast<double>(t_f) * log(static_cast<double>(mp))
               : -INFINITY;
  if (threadIdx.x == 0) {
    double z = 0.0;
    for (int b = 0; b < kLsBlocks; ++b)
      z += ws[kLsBlocks + b];
    const double target = a.u[r] * z;
    // Rounding can leave the target at or past the last running sum: pick
    // the last chunk holding any allowed token then, never an empty one.
    double run = 0.0, run_last = 0.0;
    int c = -1, last = kLsBlocks - 1;
    for (int b = 0; b < kLsBlocks; ++b) {
      const double w = ws[kLsBlocks + b];
      const double nxt = run + w;
      if (w > 0.0) {
        last = b;
        run_last = run;
      }
      if (target < nxt) {
        c = b;
        break;
      }
      run = nxt;
    }
    chunk = c >= 0 ? c : last;
    before = c >= 0 ? run : run_last;
    total = z;
  }
  __syncthreads();
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = chunk * per, hi = min(a.vocab, lo + per);
  const int len = hi - lo, sl = (len + 255) / 256;
  const int a0 = lo + threadIdx.x * sl, a1 = min(hi, a0 + sl);
  const float* x = a.logits + (size_t)r * a.vocab;
  double s = 0.0;
  for (int i = a0; i < a1; ++i) {
    const float y = x[i];
    if (isfinite(y) && static_cast<double>(y) >= thr)
      s += exp((static_cast<double>(y) - m) * inv_t);
  }
  part[threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    const double target = a.u[r] * total;
    double run = before;
    // The selected slice is the one whose sum crosses the target, else (when
    // rounding leaves the target past every sum) the last non-empty slice;
    // within it the crossing token, else its last allowed token. Every
    // fallback is an allowed token.
    int sel = -1, last = -1;
    for (int th = 0; th < 256; ++th) {
      if (part[th] > 0.0)
        last = th;
      if (target < run + part[th]) {
        sel = th;
        break;
      }
      run += part[th];
    }
    if (sel < 0)
      sel = last;
    int tok = hi - 1;  // only when the row allows no token at all
    if (sel >= 0) {
      const int b0 = lo + sel * sl, b1 = min(hi, b0 + sl);
      for (int i = b0; i < b1; ++i) {
        const float y = x[i];
        if (isfinite(y) && static_cast<double>(y) >= thr) {
          tok = i;
          run += exp((static_cast<double>(y) - m) * inv_t);
          if (target < run)
            break;
        }
      }
    }
    a.out[r] = tok;
  }
}
}  // namespace

void RowsLinearSample(hipStream_t s, const LinearSampleArgs& a) {
  if (a.rows <= 0)
    return;
  k_ls_max<<<dim3(kLsBlocks, a.rows), 256, 0, s>>>(a);
  k_ls_sum<<<dim3(kLsBlocks, a.rows), 256, 0, s>>>(a);
  k_ls_pick<<<a.rows, 256, 0, s>>>(a);
  Chk("rows_linear_sample");
}

namespace {

__global__ void k_gather_slot_tables(SlotEntry* __restrict__ destination,
                                    SlotTableGather gather) {
  const int visit = static_cast<int>(threadIdx.x);
  if (visit >= kDecodeSlotVisits)
    return;
  const auto& session = gather.sessions[blockIdx.x];
  const SlotEntry entry = session.source[visit];
  for (int row = 0; row < session.rows; ++row)
    destination[(session.first_row + row) * kDecodeSlotVisits + visit] = entry;
}

}  // namespace

void GatherSlotTables(hipStream_t stream, SlotEntry* destination,
                      const SlotTableGather& gather, int session_count) {
  if (destination == nullptr || session_count < 1 ||
      session_count > kMaxSlotGatherSessions)
    throw std::invalid_argument("inkling2: invalid slot table gather launch");
  k_gather_slot_tables<<<session_count, 64, 0, stream>>>(destination, gather);
  Chk("gather_slot_tables");
}

void CommitVerifyConv(hipStream_t s, const SlotEntry* tbl, const float* cap,
                      int keep, int row0) {
  k_conv_commit<<<dim3(26, 48), 256, 0, s>>>(tbl, cap, keep, row0);
  Chk("conv_commit");
}

void CommitVerifyConvAndLogits(hipStream_t stream, const float* capture,
                               const CommitConvSlice& conv,
                               const CommitLogitRow& logits) {
  constexpr int kLogitsPerGridRow =
      kCommitChannelsPerGridRow * kCommitLogitsPerThread;
  const int grid_rows =
      kDecodeSlotVisits + (logits.count + kLogitsPerGridRow - 1) / kLogitsPerGridRow;
  k_conv_commit_and_logits<><<<dim3(26, grid_rows), 256, 0, stream>>>(
      capture, conv, logits, nullptr);
  Chk("conv_commit_and_logits");
}

void CommitVerifiedGreedyPrefix(hipStream_t stream, const int* tokens,
                               const int* winners, int rows, int* decision,
                               const SlotEntry* table, const float* capture,
                               const CommitLogitRow& logits) {
  constexpr int kLogitsPerGridRow =
      kCommitChannelsPerGridRow * kCommitLogitsPerThread;
  const int grid_rows =
      kDecodeSlotVisits + (logits.count + kLogitsPerGridRow - 1) / kLogitsPerGridRow;
  k_find_verified_prefix<<<1, 32, 0, stream>>>(tokens, winners, rows, decision);
  k_conv_commit_and_logits<true><<<dim3(26, grid_rows), 256, 0, stream>>>(
      capture, {table, 0, 0}, logits, decision);
  Chk("commit_verified_greedy_prefix");
}

void CommitVerifyConvBatch(hipStream_t stream, const float* capture,
                           const CommitConvBatch& batch, int session_count) {
  if (capture == nullptr || session_count < 2 ||
      session_count > kMaxCommitConvSessions)
    throw std::invalid_argument("inkling2: invalid batched conv commit launch");
  k_conv_commit_batch<<<dim3(26, 48, session_count), 256, 0, stream>>>(capture, batch);
  Chk("conv_commit_batch");
}

void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off,
                int* sorted) {
  k_route_build<<<1, 1024, 0, s>>>(ids, p, e, off, sorted);
  Chk("route_build");
}

// ---------------------------------------------------------------------------------------------
// prefill host API
void CvtF16(hipStream_t s, const float* x, void* h, size_t n) {
  k_cvt_f16<<<(unsigned)((n / 4 + 255) / 256), 256, 0, s>>>(
      x, static_cast<_Float16*>(h), n);
  Chk("cvt_f16");
}

namespace {
__global__ void __launch_bounds__(256)
    k_check_bf16_exact(const uint32_t* __restrict__ x, size_t n,
                       unsigned* non_exact) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t n4 = n / 4;
  if (i < n4) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[i];
    if (((v.x | v.y | v.z | v.w) & 0xFFFFu) != 0u)
      *non_exact = 1u;
  } else if (i == n4) {
    for (size_t k = n4 * 4; k < n; ++k)
      if ((x[k] & 0xFFFFu) != 0u)
        *non_exact = 1u;
  }
}

__global__ void __launch_bounds__(256)
    k_f32_to_bf16(const uint32_t* __restrict__ x, uint16_t* __restrict__ dst,
                  size_t n) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t n4 = n / 4;
  if (i < n4) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[i];
    const uint2 out = make_uint2((v.x >> 16) | (v.y & 0xFFFF0000u),
                                 (v.z >> 16) | (v.w & 0xFFFF0000u));
    reinterpret_cast<uint2*>(dst)[i] = out;
  } else if (i == n4) {
    for (size_t k = n4 * 4; k < n; ++k)
      dst[k] = static_cast<uint16_t>(x[k] >> 16);
  }
}

__global__ void __launch_bounds__(256)
    k_pad_rows_to_f32(const void* __restrict__ src, int type, int rows,
                      int padded_rows, int cols, float* __restrict__ dst) {
  const size_t total = (size_t)padded_rows * cols;
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= total)
    return;
  const size_t valid = (size_t)rows * cols;
  if (idx >= valid) {
    dst[idx] = 0.f;
    return;
  }
  if (type == 0)
    dst[idx] = static_cast<const float*>(src)[idx];
  else if (type == 1)
    dst[idx] = __half2float(static_cast<const __half*>(src)[idx]);
  else
    dst[idx] = __uint_as_float(
        static_cast<uint32_t>(static_cast<const uint16_t*>(src)[idx]) << 16);
}
}  // namespace

void CheckBf16Exact(hipStream_t s, const float* x, size_t n,
                    unsigned* non_exact) {
  const size_t threads = n / 4 + 1;
  k_check_bf16_exact<<<(unsigned)((threads + 255) / 256), 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), n, non_exact);
  Chk("check_bf16_exact");
}

void F32ToBf16(hipStream_t s, const float* x, void* dst, size_t n) {
  const size_t threads = n / 4 + 1;
  k_f32_to_bf16<<<(unsigned)((threads + 255) / 256), 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst), n);
  Chk("f32_to_bf16");
}

__global__ void k_ctl_weights_k4(const uint32_t* __restrict__ x,
                                 uint16_t* __restrict__ d, int rows) {
  const int i = blockIdx.x * 256 + threadIdx.x;  // source index c * 64 + k
  if (i >= rows * 64)
    return;
  const int c = i >> 6, k = i & 63;
  d[((size_t)(k >> 2) * rows + c) * 4 + (k & 3)] = (uint16_t)(x[i] >> 16);
}
void CtlWeightsK4(hipStream_t s, const float* x, void* dst, int rows) {
  k_ctl_weights_k4<<<(rows * 64 + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst), rows);
  Chk("ctl_weights_k4");
}

void PadRowsToF32(hipStream_t s, const void* src, int type, int rows,
                  int padded_rows, int cols, float* dst) {
  const size_t total = (size_t)padded_rows * cols;
  k_pad_rows_to_f32<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
      src, type, rows, padded_rows, cols, dst);
  Chk("pad_rows_to_f32");
}

void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah,
               float* out, const GemmItems& it) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = 0;
  p.ah = static_cast<const _Float16*>(ah);
  p.nitems = it.nitems;
  p.item_e = it.item_e;
  p.item_start = it.item_start;
  p.item_n = it.item_n;
  p.out = out;
  p.ldo = m;
  constexpr int RG = 2, BM = 32 * RG;
  if (m % BM)
    throw std::runtime_error(
        "inkling2 fast: dense gemm rows not a multiple of 64");
  const int rgn = m / BM;
  const dim3 grid(it.max_items * rgn);
  if (it.tile == 128) {
    if (m % 128)
      throw std::runtime_error(
          "inkling2 fast: dense gemm rows not a multiple of 128");
    const int rgn128 = m / 128;
    const dim3 grid128(it.max_items * rgn128);
    if (k == 2304)
      k_g128<FMT_Q8, 0, 2304><<<grid128, 256, 0, s>>>(p, rgn128);
    else if (k == 3072)
      k_g128<FMT_Q8, 0, 3072><<<grid128, 256, 0, s>>>(p, rgn128);
    else
      throw std::runtime_error("inkling2 fast: unsupported dense gemm K");
  } else if (it.tile == 32 && k == 2304)
    k_gemm4<FMT_Q8, 0, 32, 2304, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else if (k == 2304)
    k_gemm4<FMT_Q8, 0, 64, 2304, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else if (k == 3072)
    k_gemm4<FMT_Q8, 0, 64, 3072, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else if (k == 9216)  // the DSpark drafter's FFN down projection
    k_gemm4<FMT_Q8, 0, 64, 9216, RG><<<grid, 64 * RG, 0, s>>>(p, rgn);
  else
    throw std::runtime_error("inkling2 fast: unsupported dense gemm K");
  Chk("gemm_dense");
}

void GemmCommitKv(hipStream_t stream, const CommitKvProjections& projections,
                  const GemmItems& items) {
  if (items.max_items != 1 || (items.tile != 32 && items.tile != 64))
    throw std::invalid_argument(
        "inkling2: DSpark commit GEMM needs one 32- or 64-position tile");
  constexpr int rg = 2, rgn = kCommitKvWidth / (32 * rg);
  CommitGemmGroup group{};
  group.shared.nitems = items.nitems;
  group.shared.item_e = items.item_e;
  group.shared.item_start = items.item_start;
  group.shared.item_n = items.item_n;
  group.shared.ldo = kCommitKvWidth;
  group.projections = projections;
  const dim3 grid(rgn, 2 * kCommitKvLayers);
  if (items.tile == 32)
    k_gemm4<FMT_Q8, 0, 32, 2304, rg><<<grid, 64 * rg, 0, stream>>>(group, rgn);
  else
    k_gemm4<FMT_Q8, 0, 64, 2304, rg><<<grid, 64 * rg, 0, stream>>>(group, rgn);
  Chk("gemm_commit_kv");
}

void MoeRoute(hipStream_t s, const int* ids, const float* wts, int p, int tile,
              const MoeWs& ws, const MoeWs* tail, bool short_tails_only) {
  hipMemsetAsync(ws.cnt, 0, 128 * 4, s);
  k_hist<<<(p + 255) / 256, 256, 0, s>>>(ids, p, ws.cnt);
  if (tail != nullptr && short_tails_only) {
    k_scan_items<true, false, true><<<1, kMoePrefillExperts, 0, s>>>(
        ws.cnt, kMoePrefillWideRows, ws.goff, ws.fill, ws.nitems, ws.item_e,
        ws.item_start, ws.item_n, tail->nitems, tail->item_e, tail->item_start,
        tail->item_n, nullptr);
  } else if (tail != nullptr) {
    k_scan_items<true><<<1, kMoePrefillExperts, 0, s>>>(
        ws.cnt, kMoePrefillWideRows, ws.goff, ws.fill, ws.nitems, ws.item_e,
        ws.item_start, ws.item_n, tail->nitems, tail->item_e, tail->item_start,
        tail->item_n, nullptr);
  } else if (ws.batch_offsets != nullptr && tile == kMoePrefillWideRows) {
    k_scan_items<false, true><<<1, kMoePrefillExperts, 0, s>>>(
        ws.cnt, tile, ws.goff, ws.fill, ws.nitems, ws.item_e, ws.item_start,
        ws.item_n, nullptr, nullptr, nullptr, nullptr, ws.batch_offsets);
  } else {
    k_scan_items<false><<<1, kMoePrefillExperts, 0, s>>>(
        ws.cnt, tile, ws.goff, ws.fill, ws.nitems, ws.item_e, ws.item_start,
        ws.item_n, nullptr, nullptr, nullptr, nullptr, nullptr);
  }
  k_scatter<<<(p + 255) / 256, 256, 0, s>>>(ids, wts, p, ws.goff, ws.fill,
                                            ws.postok, ws.pair, ws.posw);
  Chk("moe_route");
}

template<int FMT, int BN, int RG>
static void gu_launch(hipStream_t s, GP3& p, int max_items) {
  constexpr int rgn = 1152 / (16 * RG);
  k_gemm4<FMT, 1, BN, 2304, RG>
      <<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
}
template<int FMT, int BN, int RG>
static void dn_launch(hipStream_t s, GP3& p, int max_items) {
  constexpr int rgn = 2304 / (32 * RG);
  k_gemm4<FMT, 2, BN, 1152, RG>
      <<<dim3(max_items * rgn), 64 * RG, 0, s>>>(p, rgn);
}

std::size_t MoeGuPreparedWeightBytes(MoeGuWeightMode mode, int experts) {
  if (experts <= 0 || experts > kMoePrefillExperts)
    throw std::invalid_argument("inkling2: invalid prefetched gate/up expert count");
  switch (mode) {
    case MoeGuWeightMode::kOff:
      return 0;
    case MoeGuWeightMode::kFp16Lds:
    case MoeGuWeightMode::kFp16Direct:
      return static_cast<std::size_t>(experts) * kGuFp16Bytes;
    case MoeGuWeightMode::kQuantDirect:
    case MoeGuWeightMode::kQuantLds:
      return static_cast<std::size_t>(experts) * kGuQuantBytes;
  }
  throw std::invalid_argument("inkling2: unknown gate/up weight mode");
}

void MoeGuPrepareWeight(hipStream_t s, MoeGuWeightMode mode, const void* nvfp4,
                        void* packed_weight, int experts, unsigned tuning) {
  if (MoeGuPreparedWeightBytes(mode, experts) == 0 || !nvfp4 || !packed_weight)
    throw std::invalid_argument("inkling2: prepared gate/up needs a mode and buffers");
  if ((tuning & ~kMoeGuTuningMask) != 0 ||
      (tuning != 0 && mode != MoeGuWeightMode::kQuantLds))
    throw std::invalid_argument("inkling2: gate/up tuning requires quant-lds and a valid mask");
  constexpr int threads = 256;
  const int records = experts * kGuWeightRecords;
  const int blocks = (records + threads - 1) / threads;
  const auto* src = static_cast<const uint8_t*>(nvfp4);
  auto* dst = static_cast<uint8_t*>(packed_weight);
  if (tuning & kMoeGuPairLoad)
    k_prepare_gu_weight<true, true><<<blocks, threads, 0, s>>>(src, dst, records);
  else if (mode == MoeGuWeightMode::kQuantDirect || mode == MoeGuWeightMode::kQuantLds)
    k_prepare_gu_weight<true><<<blocks, threads, 0, s>>>(src, dst, records);
  else
    k_prepare_gu_weight<false><<<blocks, threads, 0, s>>>(src, dst, records);
  Chk("moe_gu_prepare_weight");
}

template<std::size_t... I>
static void LaunchTunedMoeGu(hipStream_t s, GP3 p, dim3 grid, unsigned tuning,
                            std::index_sequence<I...>) {
  const auto launch = [&](auto mask) {
    k_gu128<FMT_NVFP4, false, true, MoeGuWeightMode::kQuantLds, decltype(mask)::value>
        <<<grid, 256, 0, s>>>(p, kGuJobs);
    return true;
  };
  (void)((tuning == I + 1 && launch(std::integral_constant<unsigned, I + 1>{})) || ...);
}

std::size_t MoeGuInt4WeightBytes(int experts) {
  return static_cast<std::size_t>(experts) * kGuWeightRecords * kP4FragmentBytes;
}

std::size_t MoeGuInt4ActBytes(int rows) {
  return static_cast<std::size_t>(rows) * kP4Fragments * kP4FragmentBytes;
}

std::size_t MoeDownInt4WeightBytes(int experts) {
  return static_cast<std::size_t>(experts) * kP4DownWeightRecords * kP4FragmentBytes;
}

std::size_t MoeDownInt4ActBytes(int routed_rows) {
  return static_cast<std::size_t>(routed_rows) * kP4DownActivationFragments *
         kP4FragmentBytes;
}

void MoeDownPrepareInt4Weight(hipStream_t stream, const void* nvfp4, void* packed,
                             int experts) {
  constexpr int kThreads = 256;
  const auto records = static_cast<std::size_t>(experts) * kP4DownWeightRecords;
  k_prepare_gu_int4<true, true>
      <<<(records + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          nvfp4, static_cast<uint8_t*>(packed), records);
  Chk("moe_down_prepare_int4_weight");
}

void MoeDownPrefillInt4(hipStream_t stream, const void* packed_weight,
                       const float* expert_scales, const void* activation,
                       void* packed_activation, float* output, const MoeWs& ws,
                       int routed_rows, int max_items, bool tile_act) {
  constexpr int kThreads = 256;
  constexpr int kJobs = kP4DownOutput / kGuWeightRows;
  static_assert(kJobs == kGuJobs);
  const auto records = static_cast<std::size_t>(routed_rows) * kP4DownActivationFragments;
  const auto pack_grid = dim3(
      (kMoePrefillWideRows * kP4DownActivationFragments + kThreads - 1) / kThreads,
      max_items);
  auto* packed = static_cast<uint8_t*>(packed_activation);
  GP3 p{};
  p.W = static_cast<const uint8_t*>(packed_weight);
  p.escale = expert_scales;
  p.ah = static_cast<const _Float16*>(activation);
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.out = output;
  p.pair = ws.pair;
  p.posw = ws.posw;
  if (tile_act)
    k_prepare_down_int4<true><<<pack_grid, kThreads, 0, stream>>>(p, packed, records);
  else
    k_prepare_down_int4<false><<<pack_grid, kThreads, 0, stream>>>(p, packed, records);
  Chk("moe_down_prepare_int4_activation");
  k_gu128_int4<false, true><<<max_items * kJobs, kThreads, 0, stream>>>(
      p, packed, routed_rows);
  Chk("moe_down_prefill_int4");
}

void MoeGuPrepareInt4Weight(hipStream_t stream, const void* nvfp4, void* packed,
                           int experts) {
  constexpr int kThreads = 256;
  const auto records = static_cast<std::size_t>(experts) * kGuWeightRecords;
  k_prepare_gu_int4<true><<<(records + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      nvfp4, static_cast<uint8_t*>(packed), records);
  Chk("moe_gu_prepare_int4_weight");
}

void MoeGuPrefillInt4(hipStream_t stream, const void* packed_weight,
                     const float* expert_scales, const void* activation,
                     void* packed_activation, void* output, const MoeWs& ws,
                     int input_rows, int max_items, bool tile_act,
                     float beta, float linear_beta) {
  CheckSitu(beta, linear_beta);
  constexpr int kThreads = 256;
  const auto records = static_cast<std::size_t>(input_rows) * kP4Fragments;
  auto* packed = static_cast<uint8_t*>(packed_activation);
  k_prepare_gu_int4<false><<<(records + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      activation, packed, records);
  Chk("moe_gu_prepare_int4_activation");
  GP3 p{};
  p.W = static_cast<const uint8_t*>(packed_weight);
  p.escale = expert_scales;
  p.actrow = ws.postok;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.outh = static_cast<_Float16*>(output);
  const dim3 grid(max_items * kGuJobs);
  if (tile_act)
    k_gu128_int4<true><<<grid, kThreads, 0, stream>>>(p, packed, input_rows);
  else
    k_gu128_int4<false><<<grid, kThreads, 0, stream>>>(p, packed, input_rows);
  Chk("moe_gu_prefill_int4");
}

void MoeGuPrefill(hipStream_t s, int fmt, int tile, const void* w,
                  const float* escale, const void* ah, void* act16,
                  const MoeWs& ws, int max_items, float beta, float lb,
                  int ff, const int* item_range, bool tile_act,
                  MoeGuWeightMode weight_mode, const void* packed_weight,
                  unsigned tuning) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp =
      (size_t)(fmt == kFmtNvfp4 ? 2304 / 64 * 36 : 2304 / 32 * 34) * 2 * ff;
  p.escale = escale;
  p.ah = static_cast<const _Float16*>(ah);
  p.actrow = ws.postok;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.outh = static_cast<_Float16*>(act16);
  CheckSitu(beta, lb);
  if (tile_act && (tile != kMoePrefillWideRows || item_range != nullptr))
    throw std::invalid_argument("inkling2: tiled MoE activations require the 128-row unbatched path");
  if ((tuning & ~kMoeGuTuningMask) != 0 ||
      (tuning != 0 && (weight_mode != MoeGuWeightMode::kQuantLds || !tile_act)))
    throw std::invalid_argument("inkling2: gate/up tuning requires quant-lds, tiled activations and a valid mask");
  if (weight_mode != MoeGuWeightMode::kOff) {
    if (fmt != kFmtNvfp4 || tile != kMoePrefillWideRows ||
        item_range != nullptr || !packed_weight || ff != kGuOutput)
      throw std::invalid_argument("inkling2: prepared gate/up needs unbatched NVFP4 128-row tiles");
    p.W = static_cast<const uint8_t*>(packed_weight);
    p.wexp = MoeGuPreparedWeightBytes(weight_mode, 1);
    const dim3 grid(max_items * kGuJobs);
    const auto launch = [&](auto tiled, auto method) {
      k_gu128<FMT_NVFP4, false, decltype(tiled)::value, decltype(method)::value>
          <<<grid, 256, 0, s>>>(p, kGuJobs);
    };
    const auto dispatch = [&](auto method) {
      if (tile_act)
        launch(std::true_type{}, method);
      else
        launch(std::false_type{}, method);
    };
    switch (weight_mode) {
      case MoeGuWeightMode::kFp16Lds:
        dispatch(std::integral_constant<MoeGuWeightMode, MoeGuWeightMode::kFp16Lds>{});
        break;
      case MoeGuWeightMode::kFp16Direct:
        dispatch(std::integral_constant<MoeGuWeightMode, MoeGuWeightMode::kFp16Direct>{});
        break;
      case MoeGuWeightMode::kQuantDirect:
        dispatch(std::integral_constant<MoeGuWeightMode, MoeGuWeightMode::kQuantDirect>{});
        break;
      case MoeGuWeightMode::kQuantLds:
        if (tuning != 0)
          LaunchTunedMoeGu(s, p, grid, tuning,
                            std::make_index_sequence<kMoeGuTuningMask>{});
        else
          dispatch(std::integral_constant<MoeGuWeightMode, MoeGuWeightMode::kQuantLds>{});
        break;
      case MoeGuWeightMode::kOff:
        break;
    }
  } else if (tile_act) {
    const dim3 grid(max_items * 18);
    if (fmt == kFmtNvfp4)
      k_gu128<FMT_NVFP4, false, true><<<grid, 256, 0, s>>>(p, 18);
    else
      k_gu128<FMT_Q8, false, true><<<grid, 256, 0, s>>>(p, 18);
  } else if (item_range != nullptr) {
    const dim3 grid(max_items * 18);
    if (fmt == kFmtNvfp4)
      k_gu128<FMT_NVFP4, true><<<grid, 256, 0, s>>>(p, 18, item_range);
    else
      k_gu128<FMT_Q8, true><<<grid, 256, 0, s>>>(p, 18, item_range);
  } else if (fmt == kFmtNvfp4) {
    if (tile == 32)
      gu_launch<FMT_NVFP4, 32, 2>(s, p, max_items);
    else if (tile == 128)
      k_gu128<FMT_NVFP4><<<dim3(max_items * 18), 256, 0, s>>>(p, 18);
    else
      gu_launch<FMT_NVFP4, 64, 4>(s, p, max_items);
  } else {
    if (tile == 32)
      gu_launch<FMT_Q8, 32, 2>(s, p, max_items);
    else if (tile == 128)
      k_gu128<FMT_Q8><<<dim3(max_items * 18), 256, 0, s>>>(p, 18);
    else
      gu_launch<FMT_Q8, 64, 4>(s, p, max_items);
  }
  Chk("moe_gu_prefill");
}

void MoeDownPrefill(hipStream_t s, int fmt, int tile, const void* w,
                    const float* escale, const void* act16, float* pairs,
                    const MoeWs& ws, int max_items, int d,
                    const int* item_range, bool tile_act) {
  GP3 p{};
  p.W = static_cast<const uint8_t*>(w);
  p.wexp = (size_t)(fmt == kFmtNvfp4 ? 1152 / 64 * 36 : 1152 / 32 * 34) * d;
  p.escale = escale;
  p.ah = static_cast<const _Float16*>(act16);
  p.actrow = nullptr;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  p.out = pairs;
  p.ldo = d;
  p.postok = ws.postok;
  p.pair = ws.pair;
  p.posw = ws.posw;
  if (tile_act && (tile != kMoePrefillWideRows || item_range != nullptr))
    throw std::invalid_argument("inkling2: tiled MoE activations require the 128-row unbatched path");
  if (tile_act) {
    const dim3 grid(max_items * 18);
    if (fmt == kFmtNvfp4)
      k_g128<FMT_NVFP4, 2, 1152, false, true><<<grid, 256, 0, s>>>(p, 18);
    else
      k_g128<FMT_Q8, 2, 1152, false, true><<<grid, 256, 0, s>>>(p, 18);
  } else if (item_range != nullptr) {
    const dim3 grid(max_items * 18);
    if (fmt == kFmtNvfp4)
      k_g128<FMT_NVFP4, 2, 1152, true><<<grid, 256, 0, s>>>(p, 18, item_range);
    else
      k_g128<FMT_Q8, 2, 1152, true><<<grid, 256, 0, s>>>(p, 18, item_range);
  } else if (tile == 128) {
    if (fmt == kFmtNvfp4)
      k_g128<FMT_NVFP4, 2, 1152><<<dim3(max_items * 18), 256, 0, s>>>(p, 18);
    else
      k_g128<FMT_Q8, 2, 1152><<<dim3(max_items * 18), 256, 0, s>>>(p, 18);
  } else if (fmt == kFmtNvfp4) {
    if (tile == 32)
      dn_launch<FMT_NVFP4, 32, 2>(s, p, max_items);
    else
      dn_launch<FMT_NVFP4, 64, 4>(s, p, max_items);
  } else {
    if (tile == 32)
      dn_launch<FMT_Q8, 32, 2>(s, p, max_items);
    else
      dn_launch<FMT_Q8, 64, 4>(s, p, max_items);
  }
  Chk("moe_down_prefill");
}

void MoeTail(hipStream_t s, const float* pairs, float* state, const float* w,
             float* cur, int t, int c, float scale) {
  k_moe_tail<8><<<dim3((c + 255) / 256, (t + 15) / 16), 256, 0, s>>>(
      pairs, state, w, cur, t, c, scale);
  k_moe_tail_state<8><<<(c + 127) / 128, 128, 0, s>>>(pairs, state, t, c);
  Chk("moe_tail");
}
void MoeTailStateCapture(hipStream_t s, const float* pairs,
                         const float* old_state, float* dst_state, int t,
                         int c) {
  k_moe_tail_state_capture<8>
      <<<(c + 127) / 128, 128, 0, s>>>(pairs, old_state, dst_state, t, c);
  Chk("moe_tail_state_capture");
}

void ConvAdd(hipStream_t s, const float* x, float* state, const float* w,
             float* cur, int t, int c, float scale) {
  k_moe_tail<1><<<dim3((c + 255) / 256, (t + 15) / 16), 256, 0, s>>>(
      x, state, w, cur, t, c, scale);
  k_moe_tail_state<1><<<(c + 127) / 128, 128, 0, s>>>(x, state, t, c);
  Chk("conv_add");
}

void PackPrefillFarV(hipStream_t s, const void* source, void* packed,
                     int first, int end) {
  constexpr int threads = 256;
  const int vectors = (end - first) / kPrefillFarVTileRows * ia::kFarVVectorsPerTile;
  if (vectors <= 0)
    return;
  ia::k_pack_prefill_far_v<<<(vectors + threads - 1) / threads, threads, 0, s>>>(
      static_cast<const uint16_t*>(source), static_cast<uint4*>(packed), first, vectors);
  Chk("pack_prefill_far_v");
}

void PackPrefillFarV8(hipStream_t s, const void* source, void* packed,
                     int first, int end, int source_packed_end) {
  constexpr int threads = 256;
  constexpr int rows = kPrefillFarVTileRows;
  if (first < 0 || end < first || first % rows || end % rows ||
      source_packed_end < 0 || source_packed_end % rows ||
      (first != end && (source == nullptr || packed == nullptr)))
    throw std::invalid_argument("inkling2: E4M3 V packing requires aligned complete tiles");
  if (first == end)
    return;
  const auto launch = [&]<bool Transposed>(int begin, int limit) {
    if (begin == limit)
      return;
    const int vectors = (limit - begin) / rows * ia::kFarVVectorsPerTile;
    ia::k_pack_prefill_far_v8<Transposed>
        <<<(vectors + threads - 1) / threads, threads, 0, s>>>(
            static_cast<const uint16_t*>(source), static_cast<uint2*>(packed),
            begin, vectors);
  };
  const int split = max(first, min(end, source_packed_end));
  launch.template operator()<true>(first, split);
  launch.template operator()<false>(split, end);
  Chk("pack_prefill_far_v8");
}

void TransposePrefillFarV(hipStream_t s, void* value, int first, int end,
                          bool to_packed) {
  constexpr int tile_rows = kPrefillFarVTileRows;
  if (first < 0 || end < first || first % tile_rows || end % tile_rows)
    throw std::invalid_argument("inkling2: far V transpose requires ordered whole tiles");
  if (first == end)
    return;
  const int tiles = (end - first) / tile_rows;
  if (to_packed)
    ia::k_transpose_prefill_far_v<true><<<tiles, 256, 0, s>>>(
        static_cast<uint16_t*>(value), first);
  else
    ia::k_transpose_prefill_far_v<false><<<tiles, 256, 0, s>>>(
        static_cast<uint16_t*>(value), first);
  Chk("transpose_prefill_far_v");
}

void AttnPrefill(hipStream_t s, const PrefillAttn& a,
                 bool reduce_long_prefill_spills, bool pack_pv_db,
                 float* far_partial, bool skip_far_clamp, bool skip_far_modulo,
                 int far_query_rows, bool carry_softmax, bool carry_far_loop,
                 int kv_query_group) {
  if (far_query_rows != 64 && far_query_rows != 96 && far_query_rows != 128)
    throw std::invalid_argument("inkling2: far query block must be 64, 96 or 128");
  if (kv_query_group != 0 && (kv_query_group < 2 || kv_query_group > 8 || !carry_softmax))
    throw std::invalid_argument(
        "inkling2: prefill KV query grouping requires width 2..8 and softmax carry");
  if (a.far_qk_mode < 0 || a.far_qk_mode > 4 || a.far_pv_mode < 0 ||
      a.far_pv_mode > 3 || (a.far_qk_mode != 0 && a.far_pv_mode != 0) ||
      ((a.far_qk_mode != 0 || a.far_pv_mode != 0) &&
       (!carry_softmax || !carry_far_loop || !reduce_long_prefill_spills ||
        pack_pv_db || kv_query_group != 0 || (a.far_v && !a.far_v_segment))))
    throw std::invalid_argument(
        "inkling2: select one far QK or PV mode with carry far-loop, bounded registers, "
        "ungrouped queries, standard probabilities and segmented packed V");
  constexpr int kLongQueries = 128, kShortQueries = 64;
  const bool long_attention = !a.swa && a.pos0 >= 1024 && a.n >= 512;
  const int query_rows = long_attention ? kLongQueries : kShortQueries;
  const int first_query = a.first_query_row;
  if (first_query < 0 || (first_query != 0 &&
      (a.swa || first_query >= a.n || first_query % query_rows != 0 ||
       (long_attention && !a.canonical_e4m3 && far_partial && !carry_softmax &&
        far_query_rows != kLongQueries))))
    throw std::invalid_argument("inkling2: invalid full-attention query suffix");
  const int query_count = a.n - first_query;
  const std::size_t q_offset = static_cast<std::size_t>(first_query) * ia::NH * ia::HD;
  const std::size_t r_offset = static_cast<std::size_t>(first_query) * ia::NH * ia::RD;
  const int summary_start = a.pos0 / kSparseKvBlock;
  const bool fuse_summary = a.far_kv_summary_tiles != nullptr &&
      a.pos0 % kSparseKvBlock == 0 && a.n % kSparseKvBlock == 0 &&
      a.far_kv_summary_end == (a.pos0 + a.n) / kSparseKvBlock;
  const auto launch_kv = [&]<bool fused, bool e4m3, bool summary>() {
    constexpr bool tiled = fused || summary;
    constexpr int threads = tiled ? 32 * kFusedFarVRows : 128;
    const int blocks =
        tiled ? ((a.n + kFusedFarVRows - 1) / kFusedFarVRows) * ia::NKV
              : (a.n * ia::NKV + 3) / 4;
    auto* packed = static_cast<uint4*>(a.far_v_write);
    auto* k = static_cast<__half*>(a.kc);
    auto* v = static_cast<__half*>(a.vc);
    if (a.kraw) {
      const KvConv cv{a.kraw, a.vraw, a.kst,  a.vst,       a.kw,
                      a.vw,   a.kdyn, a.vdyn, a.conv_scale};
      k_kv_conv_write<fused, e4m3, summary><<<blocks, threads, 0, s>>>(
          cv, a.n, a.pos0, a.cap, k, v, a.qk_thr, a.eps, packed, a.far_v_write_end,
          static_cast<__half*>(a.far_kv_summary_tiles));
    } else {
      k_kv_write<fused, e4m3, summary><<<blocks, threads, 0, s>>>(
          a.k, a.v, a.n, a.pos0, a.cap, k, v, a.qk_thr, a.eps, packed, a.far_v_write_end,
          static_cast<__half*>(a.far_kv_summary_tiles));
    }
  };
  if (a.canonical_e4m3) {
    launch_kv.template operator()<false, true, false>();
  } else if (a.far_v_write != nullptr) {
    if (a.swa || a.pos0 % kPrefillFarVTileRows || a.far_v_write_end % kPrefillFarVTileRows ||
        a.far_v_write_end <= a.pos0 || a.far_v_write_end - a.pos0 > a.n ||
        a.far_v_write_end > a.cap)
      throw std::invalid_argument("inkling2: fused prefill V packing requires full global tiles");
    if (fuse_summary)
      launch_kv.template operator()<true, false, true>();
    else
      launch_kv.template operator()<true, false, false>();
  } else {
    if (fuse_summary)
      launch_kv.template operator()<false, false, true>();
    else
      launch_kv.template operator()<false, false, false>();
  }
  if (a.far_kv_summary != nullptr) {
    auto* summary = static_cast<__half*>(a.far_kv_summary);
    auto* subblocks = static_cast<__half*>(a.far_kv_subblock_summary);
    const int old_end = fuse_summary ? summary_start : a.far_kv_summary_end;
    if (old_end > a.far_kv_summary_first) {
      ia::summarize_sparse_k<true><<<
          dim3(ia::NKV, old_end - a.far_kv_summary_first), ia::HD, 0, s>>>(
          nullptr, static_cast<const __half*>(a.kc), summary, a.far_kv_summary_first);
      if (subblocks != nullptr) {
        constexpr int parts = kPrefillFarKvSubblocksPerBlock;
        ia::summarize_sparse_k<true, kPrefillFarKvSubblock><<<
            dim3(ia::NKV, (old_end - a.far_kv_summary_first) * parts), ia::HD, 0, s>>>(
            nullptr, static_cast<const __half*>(a.kc), subblocks, a.far_kv_summary_first * parts);
      }
    }
    if (fuse_summary) {
      const dim3 blocks(ia::NKV, a.n / kSparseKvBlock);
      const auto* tiles = static_cast<const __half*>(a.far_kv_summary_tiles);
      if (subblocks != nullptr)
        MergeKSummaryTiles<true><<<blocks, ia::HD, 0, s>>>(tiles, summary, summary_start, subblocks);
      else
        MergeKSummaryTiles<><<<blocks, ia::HD, 0, s>>>(tiles, summary, summary_start);
    }
  }
  k_qr_prep<<<(query_count * 24 + 3) / 4, 128, 0, s>>>(
      a.q + q_offset, a.r + r_offset, a.qscale, a.rclip, query_count,
      a.pos0 + first_query, a.swa, a.qk_thr, a.r_thr, a.tau_floor, a.tau_alpha,
      static_cast<__half*>(a.qn) + q_offset, a.rn + r_offset);
  PfArgs pa{};
  pa.kc = static_cast<const __half*>(a.kc);
  pa.vc = static_cast<const __half*>(a.vc);
  pa.far_v = static_cast<const __half*>(a.far_v);
  pa.far_v_end = a.far_v_end;
  pa.far_v8 = static_cast<const unsigned char*>(a.far_v8);
  pa.far_v8_end = a.far_v8_end;
  pa.far_v_drop = a.far_v_drop;
  pa.far_v_drop_tile32 = a.far_v_drop_tile32;
  pa.far_v_tuning_counts = a.far_v_tuning_counts;
  pa.cap = a.cap;
  pa.swa = a.swa;
  pa.U = a.n;
  pa.p0 = a.pos0;
  pa.qn = static_cast<const __half*>(a.qn);
  pa.rn = a.rn;
  pa.sink = a.sink;
  pa.gate = a.gate;
  pa.bt = static_cast<const __half*>(a.bt);
  pa.out = a.out;
  pa.out16 = static_cast<_Float16*>(a.out16);
  pa.far_partial = far_partial;
  pa.kv_query_group = kv_query_group;
  pa.query_block_base = first_query / query_rows;
  if (a.canonical_e4m3) {
    if (long_attention) {
      const int blocks = (query_count + 127) / 128;
      const auto dispatch = [&]<bool Carry, bool FarLoop, bool Grouped>() {
        const dim3 grid = Grouped ? dim3(blocks * ia::kPrefillKvHeads)
                                  : dim3(blocks, ia::kPrefillKvHeads);
        attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                        Carry, -1, FarLoop, Grouped, false, false, 0, 0, true>
            <<<grid, 768, 0, s>>>(pa);
      };
      if (carry_softmax && carry_far_loop && kv_query_group != 0)
        dispatch.template operator()<true, true, true>();
      else if (carry_softmax && kv_query_group != 0)
        dispatch.template operator()<true, false, true>();
      else if (carry_softmax && carry_far_loop)
        dispatch.template operator()<true, true, false>();
      else if (carry_softmax)
        dispatch.template operator()<true, false, false>();
      else
        dispatch.template operator()<false, false, false>();
    } else {
      const dim3 grid((query_count + 63) / 64, ia::kPrefillKvHeads);
      attn_prefill_db<4, 32, false, false, PrefillRange::Full, false, false,
                      false, -1, false, false, false, false, 0, 0, true>
          <<<grid, 384, 0, s>>>(pa);
    }
    Chk("canonical_e4m3_prefill");
    return;
  }
  // Global visits past 1K keys with enough queries to fill the GPU take
  // 128-query blocks (pp32K attention 33.6 -> 27.4 ms per visit). Window
  // visits keep 64-query blocks: their first key follows the block's first
  // query, so a larger block would regroup their softmax steps.
  if (long_attention) {
    const int query_blocks = (query_count + 127) / 128;
    const dim3 grid(query_blocks, ia::kPrefillKvHeads);
    const bool late_v = a.far_v_drop > 0.f;
    const bool far_v8 = a.far_kv_protect_only && pa.far_v8 != nullptr;
    const bool subgroup = a.far_kv_multi_query && a.far_kv_multi_exceptions;
    const bool fine = a.far_kv_subblock_boundary != 0;
    if (a.far_kv_budget != 0) {
      const int blocks = a.pos0 / kSparseKvBlock;
      const int budget = a.far_kv_budget / kSparseKvBlock;
      const int capacity = a.far_kv_omit_mass > 0.f ? a.far_kv_map_capacity : budget;
      int sort_size = 1;
      while (sort_size < blocks)
        sort_size *= 2;
      const auto* summary = static_cast<const __half*>(a.far_kv_summary);
      const auto select = [&]<bool Adaptive, bool Multi, bool Exceptions = Multi>() {
        constexpr int extra = Exceptions ? kPrefillFarKvRepresentatives * sizeof(float) : 0;
        const size_t bytes = sort_size * (sizeof(uint64_t) + extra);
        ia::select_prefill_far_k_tuned<Adaptive, Multi, Exceptions>
            <<<grid, ia::kPrefillSelectorThreads, bytes, s>>>(
                pa, summary, a.far_kv_map, sort_size, budget, capacity,
                a.far_kv_omit_mass, a.far_kv_protect_only);
      };
      if (a.far_kv_omit_mass > 0.f) {
        if (subgroup)
          select.template operator()<true, true>();
        else if (a.far_kv_multi_query)
          select.template operator()<true, true, false>();
        else
          select.template operator()<true, false>();
      } else if (subgroup) {
        select.template operator()<false, true>();
      } else if (a.far_kv_multi_query) {
        select.template operator()<false, true, false>();
      } else if (a.far_kv_protect_only) {
        select.template operator()<false, false>();
      } else if (fine) {
        ia::select_prefill_far_k<true><<<grid, 256, sort_size * sizeof(uint64_t), s>>>(
            pa, summary, a.far_kv_map, sort_size, budget,
            static_cast<const __half*>(a.far_kv_subblock_summary), a.far_kv_subblock_boundary);
      } else if (a.far_kv_radix) {
        ia::select_prefill_far_k<false, true><<<grid, 256, sort_size * sizeof(uint64_t), s>>>(
            pa, summary, a.far_kv_map, sort_size, budget, nullptr, 0);
      } else {
        ia::select_prefill_far_k<false><<<grid, 256, sort_size * sizeof(uint64_t), s>>>(
            pa, summary, a.far_kv_map, sort_size, budget, nullptr, 0);
      }
      pa.far_kv_map = a.far_kv_map;
      pa.far_kv_map_stride = capacity * (fine ? kPrefillFarKvSubblocksPerBlock : 1) + 1;
      if (a.far_kv_trace) {
        if (fine)
          ia::trace_prefill_far_subblocks<<<1, 1, 0, s>>>(pa, query_blocks * ia::NKV);
        else
          ia::trace_prefill_far_k<<<1, 1, 0, s>>>(
              pa, query_blocks * ia::NKV, a.far_kv_protect_only);
      }
    }
    if (a.far_kv_budget != 0 || late_v) {
      if (late_v && subgroup)
        throw std::invalid_argument(
            "inkling2: prefill delayed V requires subgroup exceptions to be off");
      const auto launch = [&]<bool PackedV, bool Grouped>() {
        const dim3 launch_grid = Grouped
            ? dim3(query_blocks * ia::kPrefillKvHeads) : grid;
        const auto attention = [&]<bool Sparse, bool Late, bool V8, bool Subgroup,
                                   bool LateTile32 = false, bool Fine = false>() {
          attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                          true, -1, true, Grouped, PackedV, false, 0, 0, false,
                          Sparse, Late, V8, Subgroup, LateTile32, Fine>
              <<<launch_grid, 768, 0, s>>>(pa);
        };
        const auto late_attention = [&]<bool Sparse, bool V8>() {
          if (pa.far_v_drop_tile32)
            attention.template operator()<Sparse, true, V8, false, true>();
          else
            attention.template operator()<Sparse, true, V8, false>();
        };
        if (late_v) {
          if (far_v8)
            late_attention.template operator()<false, true>();
          else if (a.far_kv_budget != 0 && !a.far_kv_protect_only)
            late_attention.template operator()<true, false>();
          else
            late_attention.template operator()<false, false>();
        } else if (far_v8) {
          attention.template operator()<false, false, true, false>();
        } else if (a.far_kv_protect_only) {
          attention.template operator()<false, false, false, false>();
        } else if (subgroup) {
          attention.template operator()<true, false, false, true>();
        } else if (fine) {
          attention.template operator()<true, false, false, false, false, true>();
        } else {
          attention.template operator()<true, false, false, false>();
        }
      };
      if (kv_query_group != 0) {
        if (pa.far_v)
          launch.template operator()<true, true>();
        else
          launch.template operator()<false, true>();
      } else if (pa.far_v) {
        launch.template operator()<true, false>();
      } else {
        launch.template operator()<false, false>();
      }
      Chk("attn_prefill_far_kv_tuned");
      return;
    }
    if (a.far_qk_mode != 0) {
      const auto launch_qk = [&](auto selected) {
        constexpr int mode = decltype(selected)::value;
        if (pa.far_v)
          attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                          true, -1, true, false, true, true, mode>
              <<<grid, 768, 0, s>>>(pa);
        else
          attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                          true, -1, true, false, false, false, mode>
              <<<grid, 768, 0, s>>>(pa);
      };
      switch (a.far_qk_mode) {
        case 1: launch_qk(std::integral_constant<int, 1>{}); break;
        case 2: launch_qk(std::integral_constant<int, 2>{}); break;
        case 3: launch_qk(std::integral_constant<int, 3>{}); break;
        case 4: launch_qk(std::integral_constant<int, 4>{}); break;
      }
      Chk("attn_prefill_far_qk");
      return;
    }
    if (a.far_pv_mode != 0) {
      const auto launch_pv = [&](auto selected) {
        constexpr int mode = decltype(selected)::value;
        if (pa.far_v)
          attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                          true, -1, true, false, true, true, 0, mode>
              <<<grid, 768, 0, s>>>(pa);
        else
          attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                          true, -1, true, false, false, false, 0, mode>
              <<<grid, 768, 0, s>>>(pa);
      };
      switch (a.far_pv_mode) {
        case 1: launch_pv(std::integral_constant<int, 1>{}); break;
        case 2: launch_pv(std::integral_constant<int, 2>{}); break;
        case 3: launch_pv(std::integral_constant<int, 3>{}); break;
      }
      Chk("attn_prefill_far_pv");
      return;
    }
    const bool linear_range = a.pos0 <= a.cap && a.n <= a.cap - a.pos0;
    const bool skip_clamp = skip_far_clamp && linear_range;
    const bool skip_modulo = skip_far_modulo && linear_range;
    const auto launch = [&](auto edge, auto pack) {
      constexpr bool bound = decltype(edge)::value, packed = decltype(pack)::value;
      if constexpr (bound && !packed) {
        constexpr int kWideRows = 128;
        constexpr int kMinDepth = 32768;
        const int tail = a.n % kWideRows;
        // 満杯部分の起動形状を維持し、深い履歴に対する端数の空波だけを省く。
        if (a.narrow_query_tail && a.first_query_row == 0 &&
            a.pos0 >= kMinDepth && tail > 0 && tail <= kWideRows / 2 &&
            carry_softmax && carry_far_loop && kv_query_group == 0 &&
            (!pa.far_v || a.far_v_segment)) {
          const auto dispatch = [&]<bool HasPackedV>() {
            constexpr int kRowsPerWave = 16;
            constexpr int kThreadsPerTile = 96;
            const int full_blocks = a.n / kWideRows;
            const dim3 full_grid(full_blocks, ia::kPrefillKvHeads);
            attn_prefill_db<8, 32, true, false, PrefillRange::Full, false, false,
                            true, -1, true, false, HasPackedV, HasPackedV>
                <<<full_grid, kThreadsPerTile * 8, 0, s>>>(pa);
            Chk("attn_prefill_full_query_tiles");
            const auto launch_tail = [&]<int Tiles>() {
              PfArgs tail_args = pa;
              // 同じ絶対行から始め、遠近境界と有効行の縮約順を保つ。
              tail_args.query_block_base = full_blocks * kWideRows / (Tiles * kRowsPerWave);
              const dim3 tail_grid(1, ia::kPrefillKvHeads);
              attn_prefill_db<Tiles, 32, true, false, PrefillRange::Full, false, false,
                              true, -1, true, false, HasPackedV, HasPackedV>
                  <<<tail_grid, kThreadsPerTile * Tiles, 0, s>>>(tail_args);
            };
            if (tail <= kRowsPerWave)
              launch_tail.template operator()<1>();
            else if (tail <= 2 * kRowsPerWave)
              launch_tail.template operator()<2>();
            else
              launch_tail.template operator()<4>();
          };
          if (pa.far_v)
            dispatch.template operator()<true>();
          else
            dispatch.template operator()<false>();
          return;
        }
      }
      if constexpr (bound) {
        if (pa.far_v && carry_softmax && carry_far_loop) {
          if (a.far_v_segment && kv_query_group != 0) {
            const dim3 grouped_grid(query_blocks * ia::kPrefillKvHeads);
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false,
                            true, -1, true, true, true, true><<<grouped_grid, 768, 0, s>>>(pa);
          } else if (a.far_v_segment) {
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false,
                            true, -1, true, false, true, true><<<grid, 768, 0, s>>>(pa);
          } else if (kv_query_group != 0) {
            const dim3 grouped_grid(query_blocks * ia::kPrefillKvHeads);
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false,
                            true, -1, true, true, true><<<grouped_grid, 768, 0, s>>>(pa);
          } else {
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false,
                            true, -1, true, false, true><<<grid, 768, 0, s>>>(pa);
          }
          return;
        }
      }
      if (carry_softmax) {
        if (kv_query_group != 0) {
          const dim3 grouped_grid(query_blocks * ia::kPrefillKvHeads);
          if (carry_far_loop)
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false, true,
                            -1, true, true><<<grouped_grid, 768, 0, s>>>(pa);
          else
            attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false, true,
                            -1, false, true><<<grouped_grid, 768, 0, s>>>(pa);
        } else if (carry_far_loop) {
          attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false, true,
                          -1, true><<<grid, 768, 0, s>>>(pa);
        } else {
          attn_prefill_db<8, 32, bound, packed, PrefillRange::Full, false, false, true>
              <<<grid, 768, 0, s>>>(pa);
        }
      } else if (far_partial != nullptr) {
        const auto launch_far = [&](auto query_rows, auto query_offset) {
          constexpr int rows = decltype(query_rows)::value;
          constexpr int offset = decltype(query_offset)::value;
          constexpr int tiles = rows / 16;
          const int blocks = offset >= 0 ? (query_count + 127 - offset) / 128
                           : rows == 128 ? (query_count + 127) / 128
                                         : (query_count + rows - 1) / rows;
          const dim3 far_grid(blocks, 8);
          constexpr int threads = tiles * 96;
          if (skip_clamp && skip_modulo)
            attn_prefill_db<tiles, 32, bound, packed, PrefillRange::Far, true, true,
                            false, offset>
                <<<far_grid, threads, 0, s>>>(pa);
          else if (skip_clamp)
            attn_prefill_db<tiles, 32, bound, packed, PrefillRange::Far, true, false,
                            false, offset>
                <<<far_grid, threads, 0, s>>>(pa);
          else if (skip_modulo)
            attn_prefill_db<tiles, 32, bound, packed, PrefillRange::Far, false, true,
                            false, offset>
                <<<far_grid, threads, 0, s>>>(pa);
          else
            attn_prefill_db<tiles, 32, bound, packed, PrefillRange::Far, false, false,
                            false, offset>
                <<<far_grid, threads, 0, s>>>(pa);
        };
        if (far_query_rows == 64) {
          launch_far(std::integral_constant<int, 64>{}, std::integral_constant<int, -1>{});
        } else if (far_query_rows == 96) {
          // 96+32位置は同じ遠近境界を使い、それぞれに必要な波数で起動する。
          launch_far(std::integral_constant<int, 96>{}, std::integral_constant<int, 0>{});
          Chk("attn_prefill_far_96");
          launch_far(std::integral_constant<int, 32>{}, std::integral_constant<int, 96>{});
        } else {
          launch_far(std::integral_constant<int, 128>{}, std::integral_constant<int, -1>{});
        }
        Chk("attn_prefill_far");
        attn_prefill_db<8, 32, bound, packed, PrefillRange::Near>
            <<<grid, 768, 0, s>>>(pa);
      } else {
        attn_prefill_db<8, 32, bound, packed><<<grid, 768, 0, s>>>(pa);
      }
    };
    if (reduce_long_prefill_spills) {
      if (pack_pv_db)
        launch(std::true_type{}, std::true_type{});
      else
        launch(std::true_type{}, std::false_type{});
    } else if (pack_pv_db) {
      launch(std::false_type{}, std::true_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
  } else {
    const dim3 grid((query_count + 63) / 64, 8);
    if (pack_pv_db)
      attn_prefill_db<4, 32, false, true><<<grid, 384, 0, s>>>(pa);
    else
      attn_prefill_db<4, 32><<<grid, 384, 0, s>>>(pa);
  }
  Chk("attn_prefill");
}

void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps,
                bool compact) {
  GateJobs g{};
  for (int i = 0; i < jobs.n; ++i) {
    const CtlPJob& c = jobs.j[i];
    g.j[i] = {c.x,    c.ldx, c.msg,  c.ldm,  c.down, 4608, 2304, 2304,
              1,      c.g64, 64,     0,      c.minv, c.xinv, c.half};
  }
  // One job has too few token blocks for k_gate_p64's serial chunks; three
  // jobs keep the GPU busy and k_gate_p64 moves fewer bytes.
  if (jobs.n == 1)
    k_gate_v2<64, 64><<<dim3((t + 63) / 64, 1, 1), 256, 0, s>>>(g, t, eps);
  else
    k_gate_p64<<<dim3((t + 63) / 64, 1, jobs.n), 256, 0, s>>>(g, t, eps);
  if (jobs.n > 0 && jobs.j[0].nw) {
    // 4 tokens per block (2 and 8 measured slower)
    constexpr int R = 4;
    const dim3 grid((t + R - 1) / R * jobs.n);
    if (compact)
      k_ctl_apply_norm<R, true><<<grid, 256, 0, s>>>(jobs, t, eps);
    else
      k_ctl_apply_norm<R><<<grid, 256, 0, s>>>(jobs, t, eps);
  } else if (jobs.n > 0 && jobs.j[0].half)
    k_ctl_apply_v4<true>
        <<<dim3(36, (t + 63) / 64, jobs.n), 256, 0, s>>>(jobs, t);
  else
    k_ctl_apply_v4<false><<<dim3(36, (t + 63) / 64, jobs.n), 256, 0, s>>>(jobs,
                                                                          t);
  Chk("ctl_prefill");
}

void RouterPrefill(hipStream_t s, const void* w, const float* x, float* logits,
                   int t, bool half) {
  GateJobs g{};
  g.j[0] = {x, 2304, nullptr, 0,       w,       2304,        2304, 0,
            0, logits, 128,   0, nullptr, nullptr, half ? 1 : 0};
  k_gate_p64<<<dim3((t + 63) / 64, 2, 1), 256, 0, s>>>(g, t, 0.f);
  Chk("router_prefill");
}

void TopkPrefill(hipStream_t s, const float* logits, const float* bias,
                 int* ids, float* wts, int t, float rscale) {
  k_topk_p<<<(t + 7) / 8, 256, 0, s>>>(logits, bias, ids, wts, t, rscale);
  Chk("topk_prefill");
}

void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w,
                   int rows, float* out, int ldo, int t) {
  GateJobs g{};
  g.j[0] = {x, ldx, nullptr, 0, w, 2304, 2304, 0, 0, out, ldo, rows};
  k_gate_v2<64, 32><<<dim3((t + 63) / 64, 1, 1), 256, 0, s>>>(g, t, 0.f);
  Chk("skinny_prefill");
}

}  // namespace gufo::models::inkling2::fast
