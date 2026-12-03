// Kernels of the Inkling 2 Mini DSpark drafter. The drafter only proposes
// tokens: the target verifies every one of them exactly, so these kernels are
// written for speed and plain F32 arithmetic, not for a fixed rounding order.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/models/inkling2/expert_w3x_format.hpp"
#include "src/models/inkling2/hip/dense_w3.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/loop_head.hpp"

namespace gufo::models::inkling2::dsp {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
// Sum over a 256-thread block (red: 8 floats of LDS).
__device__ __forceinline__ float bsum256(float v, float* red) {
  v = wsum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  __syncthreads();
  if (l == 0)
    red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    t += red[i];
  return t;
}
__device__ __forceinline__ float bsum128(float v, float* red) {
  v = wsum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  __syncthreads();
  if (l == 0)
    red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    t += red[i];
  return t;
}
__device__ __forceinline__ float bf16f(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}

// ---- feature mixes: block per (row, j) -------------------------------------
template<bool LivePrefill, bool DeferredWindow = false>
__global__ void __launch_bounds__(256)
k_mix(MixArgs a, int first_window_0, int first_window_2,
      _Float16* window_0, _Float16* window_2) {
  __shared__ float red[8];
  int r = blockIdx.x, j = blockIdx.y;
  if constexpr (LivePrefill) {
    const int window_0 = a.n - first_window_0;
    const int window_2 = a.n - first_window_2;
    const int global_end = window_0 + a.n;
    if (r < window_0) {
      r += first_window_0;
    } else if (r < global_end) {
      j = 1;
      r -= window_0;
    } else if (r < global_end + window_2) {
      j = 2;
      r += first_window_2 - global_end;
    } else {
      j = 3;
      r = a.n - 1;
    }
  }
  const float* f = a.feat + (size_t)r * 4 * kEmbd;
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    float x = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      x += a.alpha[j][i] * f[(size_t)i * kEmbd + c];
    v[t] = x;
    ss += x * x;
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + a.eps);
  float* o = a.out + ((size_t)r * 4 + j) * kEmbd;
  if (j == 3 && r == a.n - 1 && a.last_markov != nullptr)
    o = a.last_markov;
  _Float16* half_out = nullptr;
  if constexpr (DeferredWindow) {
    if (j < 3) {
      half_out = a.out16 + ((size_t)j * (a.ld16 ? a.ld16 : a.n) + r) * kEmbd;
      if (j == 0)
        half_out = window_0 + (size_t)r * kEmbd;
      if (j == 2)
        half_out = window_2 + (size_t)r * kEmbd;
    }
  }
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const float y = v[t] * inv * a.w[j][c];
    o[c] = y;
    if constexpr (DeferredWindow) {
      if (j < 3)
        half_out[c] = (_Float16)y;
    } else if (j < 3) {
      a.out16[((size_t)j * (a.ld16 ? a.ld16 : a.n) + r) * kEmbd + c] =
          (_Float16)y;
    }
  }
}

// NeoX rotation of one 128-dim head held as lane values d and d + 64
// (lanes 0..63 of a 64-thread group), position p.
__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p,
                                          float theta) {
  const float inv = powf(theta, -(2.f * d) / kHead);
  float sn, cs;
  sincosf(p * inv, &sn, &cs);
  const float a = x0, b = x1;
  x0 = a * cs - b * sn;
  x1 = b * cs + a * sn;
}

// ---- context K/V store: block per (row, kv head), 64 threads ---------------
__global__ void __launch_bounds__(64) k_kv_store(KvStoreArgs a) {
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float* kr = a.k + (size_t)r * a.ldk + h * kHead;
  float x0 = kr[d], x1 = kr[d + 64];
  float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + a.eps);
  x0 = x0 * inv * a.knorm[d];
  x1 = x1 * inv * a.knorm[d + 64];
  const int p = a.pos0 + r;
  rope_pair(x0, x1, d, p, a.theta);
  const size_t row = (size_t)(p % a.cap) * kKV + h * kHead;
  a.kc[row + d] = (_Float16)x0;
  a.kc[row + d + 64] = (_Float16)x1;
  const float* vr = a.v + (size_t)r * a.ldv + h * kHead;
  a.vc[row + d] = (_Float16)vr[d];
  a.vc[row + d + 64] = (_Float16)vr[d + 64];
}

// ---- block embedding + first norm: block per row ---------------------------
__global__ void __launch_bounds__(256)
    k_embed(const uint8_t* __restrict__ emb, const float* __restrict__ tnorm,
            const int* __restrict__ anchor, const float* __restrict__ mask,
            const float* __restrict__ w, float* x, float* h, _Float16* h16,
            float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[9], ss = 0.f;
  if (r == 0) {
    const uint8_t* row = emb + (size_t)(*anchor) * (kEmbd / 32) * 34;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      const int c = threadIdx.x + 256 * t, b = c / 32, i = c % 32;
      const uint8_t* blk = row + (size_t)b * 34;
      const float d = __half2float(*(const __half*)blk);
      v[t] = d * (float)(int8_t)blk[2 + i];
      ss += v[t] * v[t];
    }
    const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
    ss = 0.f;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      const int c = threadIdx.x + 256 * t;
      v[t] = v[t] * inv * tnorm[c];
      ss += v[t] * v[t];
    }
  } else {
#pragma unroll
    for (int t = 0; t < 9; ++t) {
      v[t] = mask[threadIdx.x + 256 * t];
      ss += v[t] * v[t];
    }
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const size_t o = (size_t)r * kEmbd + c;
    x[o] = v[t];
    const float y = v[t] * inv * w[c];
    h[o] = y;
    h16[o] = (_Float16)y;
  }
}

// ---- per-head q/k norm + rope: block per (row, head of q or k) -------------
template <int Heads>
__global__ void __launch_bounds__(64)
    k_qk(float* q, float* k, const float* qn, const float* kn, const int* pos,
         float theta, float eps) {
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const bool isq = h < Heads;
  float* x = isq ? q + (size_t)r * Heads * kHead + h * kHead
                 : k + (size_t)r * kKV + (h - Heads) * kHead;
  const float* w = isq ? qn : kn;
  float x0 = x[d], x1 = x[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + eps);
  x0 = x0 * inv * w[d];
  x1 = x1 * inv * w[d + 64];
  rope_pair(x0, x1, d, *pos + r, theta);
  x[d] = x0;
  x[d + 64] = x1;
}

// ---- block attention
// --------------------------------------------------------- grid (query head,
// split): a 256-thread block holds the 8 block rows of one query head; wave w
// (8 waves) takes keys w, w + 8, ... of its split, lane l holds dims 4l..4l+3.
// Online softmax per row in registers, merged across the waves in LDS, then
// across the splits.
template<int NQ, int Heads = kHeads>
__global__ void __launch_bounds__(256) k_attn(AttnArgs a) {
  constexpr int kRowsPerMerge = NQ < 4 ? NQ : 4;
  constexpr bool kDFlash2 = Heads == kDFlash2Heads;
  constexpr int kQueryWidth = Heads * kHead;
  const int h = blockIdx.x, kvh = h / (Heads / kKvHeads), split = blockIdx.y,
            w = threadIdx.x / 32, l = threadIdx.x % 32;
  const int pos = *a.pos;
  const int lo = max(a.first, a.window ? max(0, pos - a.window + kDFlash2) : 0);
  const int nctx = pos - lo, nkeys = nctx + kBlock;
  const int nsplits = a.nsplits;
  const int per = (nkeys + nsplits - 1) / nsplits;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  float4 qv[NQ];
#pragma unroll
  for (int r = 0; r < NQ; ++r)
    qv[r] = ((const float4*)(a.q + (size_t)r * kQueryWidth + h * kHead))[l];
  constexpr float scale = 0.08838834764831845f;
  float m[NQ], s[NQ];
  float4 o[NQ];
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
    m[r] = -INFINITY;
    s[r] = 0.f;
    o[r] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (int j = k0 + w; j < k1; j += 8) {
    float4 kk, vv;
    if (j < nctx) {
      const size_t row = (size_t)((lo + j) % a.cap) * kKV + kvh * kHead + 4 * l;
      const __half2* kp = (const __half2*)(a.kc + row);
      const __half2* vp = (const __half2*)(a.vc + row);
      const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
      const float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
      kk = make_float4(k01.x, k01.y, k23.x, k23.y);
      vv = make_float4(v01.x, v01.y, v23.x, v23.y);
    } else {
      const int b = j - nctx;
      kk = ((const float4*)(a.k + (size_t)b * kKV + kvh * kHead))[l];
      vv = ((const float4*)(a.v + (size_t)b * kKV + kvh * kHead))[l];
    }
#pragma unroll
    for (int r = 0; r < NQ; ++r) {
      // DFlash2ではキャッシュ窓の左端がブロック内の照会位置ごとに進む。
      if constexpr (kDFlash2)
        if (j < nctx && nctx - j + r >= a.window)
          continue;
      const float sc = wsum(qv[r].x * kk.x + qv[r].y * kk.y + qv[r].z * kk.z +
                            qv[r].w * kk.w) *
                       scale;
      const float mn = fmaxf(m[r], sc), al = __expf(m[r] - mn),
                  p = __expf(sc - mn);
      s[r] = s[r] * al + p;
      o[r].x = o[r].x * al + p * vv.x;
      o[r].y = o[r].y * al + p * vv.y;
      o[r].z = o[r].z * al + p * vv.z;
      o[r].w = o[r].w * al + p * vv.w;
      m[r] = mn;
    }
  }
  __shared__ float sm[8][NQ][2];
  __shared__ float so[8][kRowsPerMerge][kHead];
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
    if (l == 0) {
      sm[w][r][0] = m[r];
      sm[w][r][1] = s[r];
    }
  }
  // 縮約とワーク領域は従来どおり8位置のストライドを使う。
  float* ws = a.ws + ((size_t)h * nsplits + split) * kBlock * (kHead + 2);
  for (int half = 0; half * kRowsPerMerge < NQ; ++half) {
    if (half > 0)
      __syncthreads();
    int half_rows = kRowsPerMerge;
    if constexpr (NQ % kRowsPerMerge != 0) {
      if (half == NQ / kRowsPerMerge)
        half_rows = NQ % kRowsPerMerge;
    }
#pragma unroll
    for (int ri = 0; ri < half_rows; ++ri) {
      const int r = half * kRowsPerMerge + ri;
      so[w][ri][4 * l] = o[r].x;
      so[w][ri][4 * l + 1] = o[r].y;
      so[w][ri][4 * l + 2] = o[r].z;
      so[w][ri][4 * l + 3] = o[r].w;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < half_rows * kHead; e += 256) {
      const int ri = e / kHead, r = half * kRowsPerMerge + ri, d = e % kHead;
      float mm = -INFINITY;
      for (int x = 0; x < 8; ++x)
        mm = fmaxf(mm, sm[x][r][0]);
      float ss = 0.f, oo = 0.f;
      if (mm > -INFINITY)
        for (int x = 0; x < 8; ++x) {
          const float f = __expf(sm[x][r][0] - mm);
          ss += sm[x][r][1] * f;
          oo += so[x][ri][d] * f;
        }
      ws[(size_t)r * (kHead + 2) + 2 + d] = oo;
      if (d == 0) {
        ws[(size_t)r * (kHead + 2)] = mm;
        ws[(size_t)r * (kHead + 2) + 1] = ss;
      }
    }
  }
}
template<int Heads = kHeads>
__global__ void __launch_bounds__(128) k_attn_combine(AttnArgs a) {
  constexpr int NQ = kBlock;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int nsplits = a.nsplits;
  const float* ws = a.ws + (size_t)h * nsplits * NQ * (kHead + 2);
  float mm = -INFINITY;
  for (int x = 0; x < nsplits; ++x)
    mm = fmaxf(mm, ws[((size_t)x * NQ + r) * (kHead + 2)]);
  float ss = 0.f, oo = 0.f;
  for (int x = 0; x < nsplits; ++x) {
    const float* e = ws + ((size_t)x * NQ + r) * (kHead + 2);
    if (e[0] == -INFINITY)
      continue;
    const float f = __expf(e[0] - mm);
    ss += e[1] * f;
    oo += e[2 + d] * f;
  }
  const auto index = (size_t)r * Heads * kHead + h * kHead + d;
  if constexpr (Heads == kDFlash2Heads)
    a.dflash2_out[index] = oo / ss;
  else
    a.out16[index] = (_Float16)(oo / ss);
}

// ---- residual + norm
// ----------------------------------------------------------
__global__ void __launch_bounds__(256)
    k_add_norm(float* x, const float* y, const float* w, float* h,
               _Float16* h16, float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x;
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const size_t o = (size_t)r * kEmbd + threadIdx.x + 256 * t;
    v[t] = x[o] + y[o];
    x[o] = v[t];
    ss += v[t] * v[t];
  }
  const float inv = rsqrtf(bsum256(ss, red) / kEmbd + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int c = threadIdx.x + 256 * t;
    const size_t o = (size_t)r * kEmbd + c;
    const float hv = v[t] * inv * w[c];
    h[o] = hv;
    if (h16)
      h16[o] = (_Float16)hv;
  }
}

__global__ void __launch_bounds__(256)
    k_swiglu(const float* g, const float* u, _Float16* o, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  const float gv = g[i];
  o[i] = (_Float16)(gv * sigm(gv) * u[i]);
}

// ---- Markov RNN
// ---------------------------------------------------------------- joint (768
// rows of BF16 [5120]) = W_j [state, w1[prev], h_i, f] + b: the 5120 inputs
// gathered into LDS once per block, then one wave per row reading two BF16 per
// lane and step.
__global__ void __launch_bounds__(256) k_joint(MarkovArgs a) {
  __shared__ float in[kJoint];
  {
    const uint16_t* w1 = a.w1 + (size_t)(*a.prev) * kRank;
    const float* hi = a.h + (size_t)a.row * kEmbd;
    for (int c = threadIdx.x; c < kJoint; c += 256)
      in[c] = c < kRank               ? a.state[c]
              : c < 2 * kRank         ? bf16f(w1[c - kRank])
              : c < 2 * kRank + kEmbd ? hi[c - 2 * kRank]
                                      : a.f[c - 2 * kRank - kEmbd];
  }
  __syncthreads();
  const int row = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (row >= 3 * kRank)
    return;
  const uint32_t* wr =
      reinterpret_cast<const uint32_t*>(a.wj + (size_t)row * kJoint);
  float acc = 0.f;
  for (int c = l; c < kJoint / 2; c += 32) {
    const uint32_t w = wr[c];
    acc += __uint_as_float(w << 16) * in[2 * c] +
           __uint_as_float(w & 0xFFFF0000u) * in[2 * c + 1];
  }
  acc = wsum(acc);
  if (l == 0)
    a.joint[row] = acc + a.bj[row];
}

constexpr int kJointGroups = kJoint / dense_w3::kGroup;
constexpr int kJointPitch = kJointGroups + 1;
static_assert(kJoint % dense_w3::kGroup == 0);

__global__ void __launch_bounds__(256)
    k_pack_markov_joint_w3(const std::uint16_t* __restrict__ source,
                           dense_w3::Block* __restrict__ dest) {
  constexpr int kWave = 32;
  constexpr int kGroups = kJointGroups * 3 * kRank;
  const int lane = threadIdx.x % kWave;
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) / kWave;
  if (group >= kGroups)
    return;
  const float value = bf16f(source[group * kWave + lane]);
  float low = value, high = value;
  for (int shift = kWave / 2; shift; shift /= 2) {
    low = fminf(low, __shfl_xor(low, shift, kWave));
    high = fmaxf(high, __shfl_xor(high, shift, kWave));
  }
  const float span = fmaxf(high / 3.f, -low / 4.f);
  float step = span;
  if (span > 0.f) {
    constexpr float factors[] = {1.f, 0.875f, 0.75f, 0.625f};
    float best = INFINITY;
#pragma unroll
    for (float factor : factors) {
      const float candidate = span * factor;
      const int q = dense_w3::Quantize(value, 1.f / candidate);
      const float error = value - candidate * q;
      const float loss = __shfl(wsum(error * error), 0, kWave);
      if (loss < best) {
        best = loss;
        step = candidate;
      }
    }
  }
  const auto q = static_cast<std::uint32_t>(
      dense_w3::Quantize(value, step > 0.f ? 1.f / step : 0.f) + 4);
  const std::uint32_t quartet = q | (__shfl_down(q, 1, kWave) << 3) |
      (__shfl_down(q, 2, kWave) << 6) | (__shfl_down(q, 3, kWave) << 9);
  const auto a = __shfl(quartet, 0, kWave);
  const auto b = __shfl(quartet, 4, kWave);
  const auto c = __shfl(quartet, 8, kWave);
  const auto d = __shfl(quartet, 12, kWave);
  const auto e = __shfl(quartet, 16, kWave);
  const auto f = __shfl(quartet, 20, kWave);
  const auto g = __shfl(quartet, 24, kWave);
  const auto h = __shfl(quartet, 28, kWave);
  if (lane == 0)
    dest[group] = dense_w3::PackQuartets(step, a, b, c, d, e, f, g, h);
}

template<std::size_t Quad>
__device__ __forceinline__ void JointW3Accumulate(const dense_w3::Block& w,
                                                   const float* input,
                                                   float4& sum) {
  const char4 values = __builtin_bit_cast(char4, dense_w3::Expand<Quad>(w));
  const float* offset = input + (Quad * 4) * kJointPitch;
  sum.x = fmaf(values.x, offset[0], sum.x);
  sum.y = fmaf(values.y, offset[kJointPitch], sum.y);
  sum.z = fmaf(values.z, offset[2 * kJointPitch], sum.z);
  sum.w = fmaf(values.w, offset[3 * kJointPitch], sum.w);
}

template<std::size_t... Quads>
__device__ __forceinline__ float JointW3Dot(const dense_w3::Block& w,
                                            const float* input,
                                            std::index_sequence<Quads...>) {
  float4 sum{0.f, 0.f, 0.f, 0.f};
  (JointW3Accumulate<Quads>(w, input, sum), ...);
  return (sum.x + sum.y) + (sum.z + sum.w);
}

__global__ void __launch_bounds__(256)
    k_joint_w3(MarkovArgs a, const dense_w3::Block* __restrict__ packed) {
  // 1列のパディングで、入力を格納するときとグループを読むときの両方で
  // wave内の隣接レーンが異なるLDSバンクを使う。
  __shared__ float input[dense_w3::kGroup * kJointPitch];
  const auto* w1 = a.w1 + static_cast<size_t>(*a.prev) * kRank;
  const auto* hi = a.h + static_cast<size_t>(a.row) * kEmbd;
  for (int col = threadIdx.x; col < kJoint; col += blockDim.x) {
    const float value = col < kRank ? a.state[col]
        : col < 2 * kRank ? bf16f(w1[col - kRank])
        : col < 2 * kRank + kEmbd ? hi[col - 2 * kRank]
                                  : a.f[col - 2 * kRank - kEmbd];
    input[col % dense_w3::kGroup * kJointPitch + col / dense_w3::kGroup] = value;
  }
  __syncthreads();
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const auto* weights = packed + static_cast<size_t>(row) * kJointGroups;
  float result = 0.f;
#pragma unroll 1
  for (int group = lane; group < kJointGroups; group += 32) {
    const dense_w3::Block weight = weights[group];
    const float dot = JointW3Dot(
        weight, input + group,
        std::make_index_sequence<dense_w3::kGroup / 4>{});
    result = fmaf(weight.scale, dot, result);
  }
  result = wsum(result);
  if (lane == 0)
    a.joint[row] = result + a.bj[row];
}

// state update (one block of 256): gate | cand | latent chunks
__global__ void __launch_bounds__(256) k_state(MarkovArgs a, float* lat) {
  const int i = threadIdx.x;
  const float g = sigm(a.joint[i]), c = tanhf(a.joint[kRank + i]);
  a.state[i] = c + g * (a.state[i] - c);
  lat[i] = tanhf(a.joint[2 * kRank + i]);
}
// ---- 8-row Q8_0 GEMV
// Block: 8 waves x 4 rows; the inputs [8][2304] of one K chunk in LDS as F16.
// A lane takes Q8 blocks lane, lane + 32, lane + 64 of the chunk, holds the 4
// rows' 32 codes as F16 pairs and accumulates every input with fdot2.
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
// logits[r] = base[r] + sum_j pt[j][r] lat[j] + cb[r]: two rows per thread
// (the [256][n] F16 table read once, coalesced across the rows)
__global__ void __launch_bounds__(256)
    k_lr_logits(const _Float16* __restrict__ pt, const float* __restrict__ cb,
                const float* __restrict__ base, const float* __restrict__ lat,
                float* __restrict__ out, int n) {
  __shared__ float sl[kRank];
  sl[threadIdx.x] = lat[threadIdx.x];
  __syncthreads();
  const int r = (blockIdx.x * 256 + threadIdx.x) * 2;
  if (r >= n)
    return;
  float a0 = 0.f, a1 = 0.f;
#pragma unroll 16
  for (int j = 0; j < kRank; ++j) {
    const h2 p = *(const h2*)(pt + (size_t)j * n + r);
    a0 += (float)p[0] * sl[j];
    a1 += (float)p[1] * sl[j];
  }
  out[r] = base[r] + a0 + cb[r];
  out[r + 1] = base[r + 1] + a1 + cb[r + 1];
}
struct Gemv8Set {  // up to three matrices of the same input, one launch
  const uint8_t* w[3];
  float* y[3];
  int m[3];
  int blocks[3];  // row blocks of 16 of each
  int n;
};
// Row-wise squared L2 norms of BF16 [rows][256], 8 rows per 256-thread block.
__global__ void __launch_bounds__(256)
    k_row_norm_sq_bf16(const uint16_t* __restrict__ src, int rows,
                       float* __restrict__ out) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows)
    return;
  const uint16_t* p = src + (size_t)row * kRank;
  float s = 0.f;
#pragma unroll
  for (int c = l; c < kRank; c += 32) {
    const float v = bf16f(p[c]);
    s += v * v;
  }
  s = wsum(s);
  if (l == 0)
    out[row] = s;
}
// Quantize + transpose row-major BF16 [n][256] into int8 [256][n] + [n] scales.
__global__ void __launch_bounds__(256)
    k_quant_pt_bf16(const uint16_t* __restrict__ src, int n,
                    int8_t* __restrict__ q, float* __restrict__ scale) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= n)
    return;
  const uint16_t* row = src + (size_t)r * kRank;
  float mx = 0.f;
  for (int j = 0; j < kRank; ++j)
    mx = fmaxf(mx, fabsf(bf16f(row[j])));
  const float sc = mx > 0.f ? mx / 127.f : 1.f;
  const float inv = 1.f / sc;
  for (int j = 0; j < kRank; ++j)
    q[(size_t)j * n + r] = (int8_t)__float2int_rn(bf16f(row[j]) * inv);
  scale[r] = sc;
}
// 隣接4語彙の3 bit重みを1ワードに格納し、推論時の語彙方向を連続化する。
__global__ void __launch_bounds__(256)
    k_quant_pt_w3_bf16(const std::uint16_t* __restrict__ src, int n,
                       std::uint16_t* __restrict__ q,
                       float* __restrict__ scales) {
  constexpr int kRows = 4;
  constexpr int kBits = 3;
  constexpr int kCodeZero = 4;
  constexpr int kCodeMax = 3;
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const int groups = n / kRows;
  if (group >= groups)
    return;
  float inv[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int r = group * kRows + i;
    const auto* row = src + static_cast<size_t>(r) * kRank;
    float positive = 0.f, negative = 0.f;
    for (int j = 0; j < kRank; ++j) {
      const float value = bf16f(row[j]);
      positive = fmaxf(positive, value);
      negative = fmaxf(negative, -value);
    }
    const float scale = fmaxf(positive / kCodeMax, negative / kCodeZero);
    scales[r] = scale;
    inv[i] = scale > 0.f ? 1.f / scale : 0.f;
  }
  const auto* rows = src + static_cast<size_t>(group * kRows) * kRank;
  for (int j = 0; j < kRank; ++j) {
    unsigned packed = 0;
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int rounded = __float2int_rn(bf16f(rows[i * kRank + j]) * inv[i]);
      const int code = max(-kCodeZero, min(kCodeMax, rounded)) + kCodeZero;
      packed |= static_cast<unsigned>(code) << (i * kBits);
    }
    q[static_cast<size_t>(j) * groups + group] = static_cast<std::uint16_t>(packed);
  }
}
// int8 table with one scale per row r (over the 256 ranks)
__global__ void __launch_bounds__(256)
    k_quant_pt(const float* __restrict__ src, int n, int8_t* __restrict__ q,
               float* __restrict__ scale) {
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= n)
    return;
  float mx = 0.f;
  for (int j = 0; j < kRank; ++j)
    mx = fmaxf(mx, fabsf(src[(size_t)j * n + r]));
  const float sc = mx > 0.f ? mx / 127.f : 1.f;
  for (int j = 0; j < kRank; ++j)
    q[(size_t)j * n + r] = (int8_t)__float2int_rn(src[(size_t)j * n + r] / sc);
  scale[r] = sc;
}
// k_lr_logits from the int8 table: four rows per thread, shared across NS
// sessions so `pt` (16 MB) is read once per Markov step.
template<bool Packed>
__device__ __forceinline__ char4 LoadMarkovWeights(const void* pt, int j, int n,
                                                   int r) {
  if constexpr (Packed) {
    const auto* words = static_cast<const std::uint16_t*>(pt);
    const auto codes = words[static_cast<size_t>(j) * (n / 4) + r / 4];
    return __builtin_bit_cast(char4, w3x::ExpandFourCodes(codes));
  } else {
    const auto* bytes = static_cast<const std::int8_t*>(pt);
    return *reinterpret_cast<const char4*>(bytes + static_cast<size_t>(j) * n + r);
  }
}

template<int NS, bool Packed>
__global__ void __launch_bounds__(256)
    k_lr_logits8_batch(const void* __restrict__ pt,
                       const float* __restrict__ ps,
                       const float* __restrict__ cb, LrBatch batch, int n) {
  __shared__ float sl[NS][kRank];
#pragma unroll
  for (int s = 0; s < NS; ++s)
    if (s < batch.count)
      sl[s][threadIdx.x] = batch.lat[s][threadIdx.x];
  __syncthreads();
  const int r = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (r >= n)
    return;
  if constexpr (NS == 1) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 16
    for (int j = 0; j < kRank; ++j) {
      const char4 p = LoadMarkovWeights<Packed>(pt, j, n, r);
      const float l = sl[0][j];
      a[0] += (float)p.x * l;
      a[1] += (float)p.y * l;
      a[2] += (float)p.z * l;
      a[3] += (float)p.w * l;
    }
    const float* b = batch.base[0];
    float* o = batch.out[0];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      o[r + i] = b[r + i] + ps[r + i] * a[i] + cb[r + i];
    return;
  }
  float a[NS][4];
#pragma unroll
  for (int s = 0; s < NS; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      a[s][i] = 0.f;
#pragma unroll 8
  for (int j = 0; j < kRank; ++j) {
    const char4 p = LoadMarkovWeights<Packed>(pt, j, n, r);
    const float p0 = (float)p.x, p1 = (float)p.y, p2 = (float)p.z,
                p3 = (float)p.w;
#pragma unroll
    for (int s = 0; s < NS; ++s)
      if (s < batch.count) {
        const float l = sl[s][j];
        a[s][0] += p0 * l;
        a[s][1] += p1 * l;
        a[s][2] += p2 * l;
        a[s][3] += p3 * l;
      }
  }
  const float4 psv = *(const float4*)(ps + r);
  const float4 cbv = *(const float4*)(cb + r);
#pragma unroll
  for (int s = 0; s < NS; ++s)
    if (s < batch.count) {
      const float* b = batch.base[s] + r;
      float* o = batch.out[s] + r;
      o[0] = b[0] + psv.x * a[s][0] + cbv.x;
      o[1] = b[1] + psv.y * a[s][1] + cbv.y;
      o[2] = b[2] + psv.z * a[s][2] + cbv.z;
      o[3] = b[3] + psv.w * a[s][3] + cbv.w;
    }
}
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i_a2 __attribute__((ext_vector_type(4), aligned(2)));

// Per-32-element Q8_0 quantization of F16 activations [nrows][K] into
// WMMA-coalesced tiles [ntiles][K/32][2][16] (v4i) and [ntiles][K/32][16] (f32).
__global__ void __launch_bounds__(256)
    k_quant_q8(const _Float16* __restrict__ x, int nrows, int K,
               v4i* __restrict__ qa, float* __restrict__ qs) {
  __shared__ __attribute__((aligned(16))) int8_t sb[8][32];
  const int nb = K / 32;
  const int ntiles = (nrows + 15) / 16;
  const int total_warps = ntiles * 16 * nb;
  const int wid = blockIdx.x * 8 + threadIdx.x / 32;
  const int w = threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (wid >= total_warps)
    return;
  const int b = wid % nb;
  const int row = wid / nb;
  const int tile = row / 16;
  const int r = row % 16;
  const size_t qbase = ((size_t)tile * nb + b) * 32 + r;
  const size_t sidx = ((size_t)tile * nb + b) * 16 + r;
  if (row >= nrows) {
    if (l == 0) {
      const v4i z = {0, 0, 0, 0};
      qa[qbase] = z;
      qa[qbase + 16] = z;
      qs[sidx] = 0.f;
    }
    return;
  }
  const float v = (float)x[(size_t)row * K + b * 32 + l];
  float mx = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  const float sc = mx > 0.f ? mx / 127.f : 0.f;
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  sb[w][l] = (int8_t)__float2int_rn(v * inv);
  __builtin_amdgcn_wave_barrier();
  if (l == 0) {
    qa[qbase] = *(const v4i*)&sb[w][0];
    qa[qbase + 16] = *(const v4i*)&sb[w][16];
    qs[sidx] = sc;
  }
}

// Int8 WMMA Q8_0 GEMM: 16 output rows per block, NW waves split K/32 in
// lockstep, reading each weight block once across all NTILES x 16 token rows.
template<int NW, int NTILES, int MAX_I, bool Packed>
__global__ void __launch_bounds__(NW * 32)
    k_gemv_wmma(Gemv8Set set, int K, const v4i* __restrict__ qa,
                const float* __restrict__ qs, int nrows) {
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int c16 = lane & 15;
  const int half = lane >> 4;
  int by = blockIdx.x, mi = 0;
  while (mi + 1 < set.n && by >= set.blocks[mi])
    by -= set.blocks[mi++];
  const uint8_t* __restrict__ W = set.w[mi];
  const int M = set.m[mi];
  float* __restrict__ y = set.y[mi];
  const int r0 = by * 16;
  const int nb = K / 32;

  float acc[NTILES][MAX_I];
#pragma unroll
  for (int t = 0; t < NTILES; ++t)
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      acc[t][i] = 0.f;

  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int b = wave; b < nb; b += NW) {
    float dw;
    v4i w0, w1;
    if constexpr (Packed) {
      // 連続する16出力の圧縮データを1回読み、このwaveの候補行で使う。
      const auto* tile = reinterpret_cast<const dense_w3::Block*>(W) +
                         static_cast<size_t>(r0) * nb;
      const dense_w3::Block block = tile[b * 16 + c16];
      dw = block.scale;
      w0 = {static_cast<int>(dense_w3::Expand<0>(block)),
            static_cast<int>(dense_w3::Expand<1>(block)),
            static_cast<int>(dense_w3::Expand<2>(block)),
            static_cast<int>(dense_w3::Expand<3>(block))};
      w1 = {static_cast<int>(dense_w3::Expand<4>(block)),
            static_cast<int>(dense_w3::Expand<5>(block)),
            static_cast<int>(dense_w3::Expand<6>(block)),
            static_cast<int>(dense_w3::Expand<7>(block))};
    } else {
      const size_t rb = static_cast<size_t>(nb) * 34;
      const uint8_t* Wrow = W + static_cast<size_t>(r0 + c16) * rb;
      const uint8_t* pu = Wrow + (size_t)b * 34;
      dw = __half2float(*(const __half*)pu);
      w0 = *(const v4i_a2*)(pu + 2);
      w1 = *(const v4i_a2*)(pu + 18);
    }
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const size_t qbase = ((size_t)t * nb + b) * 32 + c16;
      const v4i a0 = qa[qbase];
      const v4i a1 = qa[qbase + 16];
      const float sa = qs[((size_t)t * nb + b) * 16 + c16];
      v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, z,
                                                         false);
      c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1, c,
                                                     false);
#pragma unroll
      for (int i = 0; i < MAX_I; ++i) {
        const float s_row = __shfl(sa, 2 * i + half, 16);
        acc[t][i] += (dw * s_row) * (float)c[i];
      }
    }
  }

  constexpr int RPT = MAX_I * 2;
  __shared__ float red[NW][RPT][16];
  for (int t = 0; t < NTILES; ++t) {
    if (t > 0)
      __syncthreads();
#pragma unroll
    for (int i = 0; i < MAX_I; ++i)
      red[wave][2 * i + half][c16] = acc[t][i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < MAX_I; ++i) {
        const int tr = 2 * i + half;
        const int gr = t * 16 + tr;
        if (gr < nrows && r0 + c16 < M) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w)
            sum += red[w][tr][c16];
          y[(size_t)gr * M + r0 + c16] = sum;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256)
    k_pack_w3_tiles(const std::uint8_t* __restrict__ q8, const int* ids,
                    dense_w3::Block* __restrict__ packed, int rows, int blocks) {
  constexpr int kRows = 16;
  constexpr int kWave = 32;
  constexpr int kQ8Bytes = 34;
  const size_t item = (static_cast<size_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x) / kWave;
  if (item >= static_cast<size_t>(rows) * blocks)
    return;
  const int row = (item / (blocks * kRows)) * kRows + item % kRows;
  const int block = (item / kRows) % blocks;
  const int source = ids ? ids[row] : row;
  dense_w3::PackQ8Wave(q8 + (static_cast<size_t>(source) * blocks + block) * kQ8Bytes,
                      packed + item);
}

// ---- coupled sampling over contiguous chunks
// --------------------------------------
constexpr int kCsBlocks = 128;
__device__ __forceinline__ float softcapf(float x, float c) {
  return c > 0.f ? c * tanhf(x / c) : x;
}
// pass 1: block maxima of the capped logits (contiguous chunks)
__global__ void __launch_bounds__(256)
    k_cs_max(const float* x, int n, float cap, float* ws) {
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float v = -INFINITY;
  for (int i = lo + threadIdx.x; i < hi; i += 256)
    v = fmaxf(v, softcapf(x[i], cap));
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
    ws[blockIdx.x] = v;
  }
}
// pass 2: block sums of the weights
__device__ __forceinline__ float cs_weight(float l, float cap, float m, float t,
                                           float floor_) {
  const float c = softcapf(l, cap);
  return c >= floor_ ? __expf((c - m) / t) : 0.f;
}
__global__ void __launch_bounds__(256)
    k_cs_sum(const float* x, int n, float cap, float t, float min_p,
             float* ws) {
  __shared__ float red[8];
  __shared__ float mx;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int b = 0; b < kCsBlocks; ++b)
      m = fmaxf(m, ws[b]);
    mx = m;
  }
  __syncthreads();
  const float m = mx;
  const float floor_ = min_p > 0.f ? m + t * __logf(min_p) : -INFINITY;
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float z = 0.f;
  for (int i = lo + threadIdx.x; i < hi; i += 256)
    z += cs_weight(x[i], cap, m, t, floor_);
  z = wsum(z);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int w = 0; w < 8; ++w)
      s += red[w];
    ws[kCsBlocks + blockIdx.x] = s;
    if (blockIdx.x == 0)
      ws[3 * kCsBlocks] = m;
  }
}
// pass 3 (one block): the chunk where the running sum passes u * Z, then the
// token inside it
__global__ void __launch_bounds__(256)
    k_cs_pick(const float* x, int n, const int* map, float cap, float t,
              float min_p, float u, const float* ws, int* tokens, int row,
              int* prev, float* conf) {
  __shared__ int chunk;
  __shared__ float before, total;
  __shared__ float part[256];
  const float m = ws[3 * kCsBlocks];
  const float floor_ = min_p > 0.f ? m + t * __logf(min_p) : -INFINITY;
  if (threadIdx.x == 0) {
    float z = 0.f;
    for (int b = 0; b < kCsBlocks; ++b)
      z += ws[kCsBlocks + b];
    const float target = u * z;
    float run = 0.f;
    int c = kCsBlocks - 1;
    for (int b = 0; b < kCsBlocks; ++b) {
      const float nxt = run + ws[kCsBlocks + b];
      if (target < nxt) {
        c = b;
        break;
      }
      run = nxt;
    }
    chunk = c;
    before = run;
    total = z;
  }
  __syncthreads();
  const int per = (n + kCsBlocks - 1) / kCsBlocks;
  const int lo = chunk * per, hi = min(n, lo + per);
  // each thread sums its slice of the chunk, then thread 0 walks the slices
  const int len = hi - lo, sl = (len + 255) / 256;
  const int a0 = lo + threadIdx.x * sl, a1 = min(hi, a0 + sl);
  float s = 0.f;
  for (int i = a0; i < a1; ++i)
    s += cs_weight(x[i], cap, m, t, floor_);
  part[threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float target = u * total;
    float run = before;
    int tok = hi - 1;
    for (int th = 0; th < 256; ++th) {
      if (target < run + part[th]) {
        const int b0 = lo + th * sl, b1 = min(hi, b0 + sl);
        for (int i = b0; i < b1; ++i) {
          const float w = cs_weight(x[i], cap, m, t, floor_);
          run += w;
          if (target < run) {
            tok = i;
            break;
          }
        }
        break;
      }
      run += part[th];
    }
    const int id = map ? map[tok] : tok;
    tokens[row] = id;
    *prev = id;
    conf[row] = cs_weight(x[tok], cap, m, t, floor_) / total;
  }
}

// ---- argmax (first maximum) and its softmax probability
// ----------------------
__global__ void __launch_bounds__(256)
    k_argmax1(const float* x, int n, float* ws) {
  __shared__ float bv[8], bz[8];
  __shared__ int bi[8];
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float y = x[i];
    if (y > v) {
      v = y;
      ix = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(ix, o, 32);
    if (ov > v || (ov == v && oi < ix)) {
      v = ov;
      ix = oi;
    }
  }
  const int w = threadIdx.x / 32;
  if (threadIdx.x % 32 == 0) {
    bv[w] = v;
    bi[w] = ix;
  }
  __syncthreads();
  float bm = bv[0];
  int bx = bi[0];
  for (int i = 1; i < 8; ++i)
    if (bv[i] > bm || (bv[i] == bm && bi[i] < bx)) {
      bm = bv[i];
      bx = bi[i];
    }
  // sum of exp(x - bm) over this block's elements
  float z = 0.f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
    z += __expf(x[i] - bm);
  z = wsum(z);
  if (threadIdx.x % 32 == 0)
    bz[w] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int i = 0; i < 8; ++i)
      t += bz[i];
    ws[3 * blockIdx.x] = bm;
    ws[3 * blockIdx.x + 1] = __int_as_float(bx);
    ws[3 * blockIdx.x + 2] = t;
  }
}
__global__ void k_argmax2(const float* ws, int nb, const int* map, int* tokens,
                          int row, int* prev, float* conf) {
  if (threadIdx.x != 0)
    return;
  float v = -INFINITY;
  int ix = 0;
  for (int b = 0; b < nb; ++b) {
    const float y = ws[3 * b];
    const int i = __float_as_int(ws[3 * b + 1]);
    if (y > v || (y == v && i < ix)) {
      v = y;
      ix = i;
    }
  }
  float z = 0.f;
  for (int b = 0; b < nb; ++b)
    z += ws[3 * b + 2] * __expf(ws[3 * b] - v);
  const int tok = map ? map[ix] : ix;
  tokens[row] = tok;
  *prev = tok;
  conf[row] = 1.f / z;
}

__global__ void __launch_bounds__(256)
    k_gather_q8(const uint8_t* src, const int* ids, int n, uint8_t* dst) {
  constexpr int RB = (kEmbd / 32) * 34;  // 2448 bytes per row
  const int r = blockIdx.x;
  if (r >= n)
    return;
  const uint8_t* s = src + (size_t)ids[r] * RB;
  uint8_t* d = dst + (size_t)r * RB;
  for (int i = threadIdx.x; i < RB; i += 256)
    d[i] = s[i];
}

// Shared low-rank projection of the last Inkling loop-state row.
__global__ void __launch_bounds__(256)
    k_loop_head_input(const float* features, const float* anchor_embedding,
                      const _Float16* weights, const _Float16* bias,
                      const float* projected_features, float* hidden) {
  __shared__ float red[8];
  const int out = blockIdx.x;
  float sum = 0.f;
  const _Float16* w = weights + static_cast<size_t>(out) * 9216;
  const int start = projected_features != nullptr ? kLoopHeadFeatureWidth : 0;
  for (int i = start + threadIdx.x; i < kLoopHeadInputWidth; i += blockDim.x) {
    const LoopHeadInputAddress address = LoopHeadInputAt(i);
    const float value = address.part == LoopHeadInputPart::kFeature
                            ? features[address.offset]
                            : anchor_embedding[address.offset];
    sum += __half2float(w[i]) * value;
  }
  const float total = bsum256(sum, red);
  if (threadIdx.x == 0)
    hidden[out] = fmaxf(total + (projected_features ? projected_features[out] : 0.f) +
                           __half2float(bias[out]), 0.f);
}

__global__ void __launch_bounds__(256)
    k_loop_head_project_features(const float* features, const _Float16* weights,
                                 float* projected) {
  __shared__ float red[8];
  const float* input = features + static_cast<size_t>(blockIdx.y) * kLoopHeadFeatureWidth;
  const _Float16* w = weights + static_cast<size_t>(blockIdx.x) * kLoopHeadInputWidth;
  float sum = 0.f;
  for (int i = threadIdx.x; i < kLoopHeadFeatureWidth; i += blockDim.x)
    sum += __half2float(w[i]) * input[i];
  const float total = bsum256(sum, red);
  if (threadIdx.x == 0)
    projected[blockIdx.y * kLoopHeadRank + blockIdx.x] = total;
}

__global__ void __launch_bounds__(128)
    k_loop_head_horizon(const float* hidden, const _Float16* weights,
                        const _Float16* bias, float* horizons) {
  __shared__ float red[4];
  const int out = blockIdx.x;
  const int horizon = blockIdx.y;
  const _Float16* w = weights + (static_cast<size_t>(horizon) * 128 + out) * 128;
  float sum = 0.f;
  for (int i = threadIdx.x; i < 128; i += blockDim.x)
    sum += __half2float(w[i]) * hidden[i];
  const float total = bsum128(sum, red);
  if (threadIdx.x == 0)
    horizons[static_cast<size_t>(horizon) * 128 + out] =
        fmaxf(total + __half2float(bias[horizon * 128 + out]), 0.f);
}

__device__ __forceinline__ void loop_classify(
    const uint8_t* weights, const _Float16* bias, const float* horizons,
    int token, int lane, int active_horizons, float (&scores)[7]) {
  const uint8_t* row = weights + static_cast<size_t>(token) * 136;
  float sums[7]{};
#pragma unroll
  for (int block = 0; block < 4; ++block) {
    const uint8_t* qblock = row + block * 34;
    const float scale = __half2float(*reinterpret_cast<const __half*>(qblock));
    const float weight = scale * static_cast<float>(
                                     static_cast<int8_t>(qblock[2 + lane]));
#pragma unroll
    for (int h = 0; h < active_horizons; ++h)
      sums[h] += weight * horizons[static_cast<size_t>(h) * 128 + block * 32 + lane];
  }
#pragma unroll
  for (int h = 0; h < active_horizons; ++h)
    scores[h] = wsum(sums[h]) + __half2float(bias[token]);
}

__global__ void __launch_bounds__(128)
    k_loop_head_vocab(const uint8_t* weights, const _Float16* bias,
                      const float* horizons, int classes, int active_horizons,
                      float* logits) {
  const int lane = threadIdx.x % 32;
  const int token = blockIdx.x * 4 + threadIdx.x / 32;
  if (token >= classes)
    return;
  float scores[7];
  loop_classify(weights, bias, horizons, token, lane, active_horizons, scores);
#pragma unroll
  for (int h = 0; h < active_horizons; ++h) {
    if (lane == 0)
      logits[static_cast<size_t>(h) * classes + token] = scores[h];
  }
}

// 分類スコアをLDSに留め、候補32件ごとの要約だけを出力する。
__global__ void __launch_bounds__(128)
    k_loop_head_vocab_partial(const uint8_t* weights, const _Float16* bias,
                              const float* horizons, int classes, int active_horizons,
                              LoopHeadPartial* partials) {
  __shared__ float tile[7][kLoopHeadTile];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int first = blockIdx.x * kLoopHeadTile;
  for (int i = warp; i < kLoopHeadTile; i += 4) {
    float scores[7];
    if (first + i < classes)
      loop_classify(weights, bias, horizons, first + i, lane, active_horizons, scores);
    if (lane == 0)
      for (int h = 0; h < active_horizons; ++h)
        tile[h][i] = first + i < classes ? scores[h] : -INFINITY;
  }
  __syncthreads();
  for (int h = warp; h < active_horizons; h += 4) {
    const float value = tile[h][lane];
    float maximum = value;
    for (int delta = 16; delta > 0; delta >>= 1)
      maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 32));
    int index = first + lane < classes && value == maximum
                    ? first + lane : classes;
    for (int delta = 16; delta > 0; delta >>= 1)
      index = min(index, __shfl_xor(index, delta, 32));
    // NaNと+Infは全体の信頼度を無効にする。-Infの寄与はゼロ。
    float term = 0.f;
    if (isnan(value) || value == INFINITY)
      term = value;
    else if (isfinite(value))
      term = __expf(value - maximum);
    const float sum = wsum(term);
    if (lane == 0)
      partials[h * gridDim.x + blockIdx.x] = {maximum, sum, index};
  }
}

template <bool Partial>
__global__ void __launch_bounds__(256)
    k_loop_head_select(const float* logits, const LoopHeadPartial* partials,
                       int classes, int width, const int* class_map,
                       int* tokens, float* confidence) {
  __shared__ float warp_max[8];
  __shared__ float warp_sum[8];
  __shared__ int warp_index[8];
  const int horizon = blockIdx.x;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const size_t start = static_cast<size_t>(horizon) * width;
  float best = -INFINITY;
  int index = classes;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const float value = Partial ? partials[start + i].maximum : logits[start + i];
    const int candidate = Partial ? partials[start + i].index : i;
    if (value > best || (value == best && candidate < index)) {
      best = value;
      index = candidate;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_value = __shfl_xor(best, offset, 32);
    const int other_index = __shfl_xor(index, offset, 32);
    if (other_value > best ||
        (other_value == best && other_index < index)) {
      best = other_value;
      index = other_index;
    }
  }
  if (lane == 0) {
    warp_max[warp] = best;
    warp_index[warp] = index;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float block_best = -INFINITY;
    int block_index = classes;
    for (int w = 0; w < 8; ++w)
      if (warp_max[w] > block_best ||
          (warp_max[w] == block_best && warp_index[w] < block_index)) {
        block_best = warp_max[w];
        block_index = warp_index[w];
      }
    warp_max[0] = block_best;
    warp_index[0] = block_index;
  }
  __syncthreads();
  const float maximum = warp_max[0];
  float sum = 0.f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    if constexpr (Partial) {
      const auto p = partials[start + i];
      if (p.sum != 0.f)
        sum += p.sum * __expf(p.maximum - maximum);
    } else {
      sum += __expf(logits[start + i] - maximum);
    }
  }
  sum = wsum(sum);
  if (lane == 0)
    warp_sum[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
    for (int w = 0; w < 8; ++w)
      total += warp_sum[w];
    const bool valid = warp_index[0] < classes && total > 0.f &&
                       isfinite(total);
    tokens[horizon] = class_map[valid ? warp_index[0] : classes - 1];
    confidence[horizon] = valid ? 1.f / total : 0.f;
  }
}

}  // namespace

void Mix(hipStream_t s, const MixArgs& a) {
  k_mix<false><<<dim3(a.n, 4), 256, 0, s>>>(a, 0, 0, nullptr, nullptr);
  Chk("mix");
}
void MixLivePrefillRows(hipStream_t s, const MixArgs& a,
                        int first_window_0, int first_window_2) {
  const int blocks = 3 * a.n - first_window_0 - first_window_2 + 1;
  k_mix<true><<<blocks, 256, 0, s>>>(
      a, first_window_0, first_window_2, nullptr, nullptr);
  Chk("mix_live_prefill");
}
void MixDeferredPrefillWindowRows(hipStream_t s, const MixArgs& a,
                                  _Float16* window_0, _Float16* window_2) {
  k_mix<true, true><<<3 * a.n + 1, 256, 0, s>>>(a, 0, 0, window_0, window_2);
  Chk("mix_deferred_prefill_window");
}
void KvStore(hipStream_t s, const KvStoreArgs& a) {
  k_kv_store<<<dim3(a.n, kKvHeads), 64, 0, s>>>(a);
  Chk("kv_store");
}
void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, float eps) {
  k_embed<<<kBlock, 256, 0, s>>>(static_cast<const uint8_t*>(token_embd),
                                 tok_norm, anchor, mask, w, x, h, h16, eps);
  Chk("embed");
}
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps) {
  k_qk<kHeads><<<dim3(kBlock, kHeads + kKvHeads), 64, 0, s>>>(q, k, qnorm, knorm, pos,
                                                             theta, eps);
  Chk("qk");
}
void DFlash2QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                       const float* knorm, const int* pos, float theta, float eps) {
  k_qk<kDFlash2Heads><<<dim3(kBlock, kDFlash2Heads + kKvHeads), 64, 0, s>>>(
      q, k, qnorm, knorm, pos, theta, eps);
  Chk("DFlash2 qk");
}
void Attn(hipStream_t s, const AttnArgs& a) {
  if (a.query_rows < 1 || a.query_rows > kBlock)
    throw std::runtime_error("inkling2 dspark: attention query rows out of range");
  const dim3 grid(kHeads, a.nsplits);
  if (a.query_rows <= 2)
    k_attn<2><<<grid, 256, 0, s>>>(a);
  else if (a.query_rows <= 4)
    k_attn<4><<<grid, 256, 0, s>>>(a);
  else if (a.query_rows <= 6)
    k_attn<6><<<grid, 256, 0, s>>>(a);
  else
    k_attn<kBlock><<<grid, 256, 0, s>>>(a);
  k_attn_combine<kHeads><<<dim3(kHeads, a.query_rows), 128, 0, s>>>(a);
  Chk("attn");
}
void DFlash2Attn(hipStream_t s, const AttnArgs& a) {
  const dim3 grid(kDFlash2Heads, kDFlash2AttnSplits);
  k_attn<kBlock, kDFlash2Heads><<<grid, 256, 0, s>>>(a);
  k_attn_combine<kDFlash2Heads><<<dim3(kDFlash2Heads, kBlock), 128, 0, s>>>(a);
  Chk("DFlash2 attn");
}
void AddNorm(hipStream_t s, float* x, const float* y, const float* w, float* h,
             _Float16* h16, int n, float eps) {
  k_add_norm<<<n, 256, 0, s>>>(x, y, w, h, h16, eps);
  Chk("add_norm");
}
void Swiglu(hipStream_t s, const float* g, const float* u, _Float16* out16,
            int n) {
  k_swiglu<<<(n + 255) / 256, 256, 0, s>>>(g, u, out16, n);
  Chk("swiglu");
}
void MarkovStep(hipStream_t s, const MarkovArgs& a) {
  // lat lives right after the joint rows
  float* lat = a.joint + 3 * kRank;
  k_joint<<<3 * kRank / 8, 256, 0, s>>>(a);
  k_state<<<1, 256, 0, s>>>(a, lat);
  Chk("markov");
}
void PackMarkovJointW3(hipStream_t s, const std::uint16_t* bf16, void* packed) {
  constexpr int kThreads = 256;
  constexpr int kGroups = kJointGroups * 3 * kRank;
  constexpr int kWaves = kThreads / dense_w3::kGroup;
  k_pack_markov_joint_w3<<<(kGroups + kWaves - 1) / kWaves, kThreads, 0, s>>>(
      bf16, static_cast<dense_w3::Block*>(packed));
  Chk("pack Markov joint W3");
}
void MarkovStepW3(hipStream_t s, const MarkovArgs& a, const void* packed) {
  k_joint_w3<<<3 * kRank / 8, 256, 0, s>>>(
      a, static_cast<const dense_w3::Block*>(packed));
  k_state<<<1, 256, 0, s>>>(a, a.joint + 3 * kRank);
  Chk("markov w3");
}
void LrLogits(hipStream_t s, const _Float16* pt, const float* cb,
              const float* base, const float* lat, float* logits, int n) {
  k_lr_logits<<<(n / 2 + 255) / 256, 256, 0, s>>>(pt, cb, base, lat, logits, n);
  Chk("lr logits");
}
void QuantPt(hipStream_t s, const float* src, int n, int8_t* q, float* scale) {
  k_quant_pt<<<(n + 255) / 256, 256, 0, s>>>(src, n, q, scale);
  Chk("quant pt");
}
void RowNormSqBf16(hipStream_t s, const uint16_t* src, int rows, float* out) {
  k_row_norm_sq_bf16<<<(rows + 7) / 8, 256, 0, s>>>(src, rows, out);
  Chk("row norm");
}
void QuantPtBf16(hipStream_t s, const uint16_t* src, int n, int8_t* q,
                 float* scale) {
  k_quant_pt_bf16<<<(n + 255) / 256, 256, 0, s>>>(src, n, q, scale);
  Chk("quant pt bf16");
}
void QuantPtW3Bf16(hipStream_t s, const std::uint16_t* src, int n,
                   std::uint16_t* q, float* scale) {
  if (n <= 0 || n % 4 != 0)
    throw std::invalid_argument("inkling2 dspark: W3 Markov requires a positive multiple of four rows");
  constexpr int kThreads = 256;
  k_quant_pt_w3_bf16<<<(n / 4 + kThreads - 1) / kThreads, kThreads, 0, s>>>(
      src, n, q, scale);
  Chk("quant pt w3 bf16");
}
template<bool Packed>
static void LrLogitsBatch(hipStream_t s, const void* pt, const float* ps,
                          const float* cb, const LrBatch& batch, int n) {
  constexpr int kThreads = 256;
  const int grid = (n / 4 + kThreads - 1) / kThreads;
  if (batch.count <= 1)
    k_lr_logits8_batch<1, Packed><<<grid, kThreads, 0, s>>>(pt, ps, cb, batch, n);
  else if (batch.count <= 2)
    k_lr_logits8_batch<2, Packed><<<grid, kThreads, 0, s>>>(pt, ps, cb, batch, n);
  else if (batch.count <= 4)
    k_lr_logits8_batch<4, Packed><<<grid, kThreads, 0, s>>>(pt, ps, cb, batch, n);
  else
    k_lr_logits8_batch<8, Packed><<<grid, kThreads, 0, s>>>(pt, ps, cb, batch, n);
  Chk("lr logits");
}
void LrLogits8Batch(hipStream_t s, const int8_t* pt, const float* ps,
                    const float* cb, const LrBatch& batch, int n) {
  LrLogitsBatch<false>(s, pt, ps, cb, batch, n);
}
void LrLogitsW3Batch(hipStream_t s, const std::uint16_t* pt, const float* ps,
                     const float* cb, const LrBatch& batch, int n) {
  LrLogitsBatch<true>(s, pt, ps, cb, batch, n);
}
void LrLogits8(hipStream_t s, const int8_t* pt, const float* ps,
               const float* cb, const float* base, const float* lat,
               float* logits, int n) {
  LrBatch b{};
  b.base[0] = base;
  b.lat[0] = lat;
  b.out[0] = logits;
  b.count = 1;
  LrLogits8Batch(s, pt, ps, cb, b, n);
}
void Argmax(hipStream_t s, const float* logits, int n, const int* map,
            float* ws, int* tokens, int row, int* prev, float* conf) {
  constexpr int nb = 128;
  k_argmax1<<<nb, 256, 0, s>>>(logits, n, ws);
  k_argmax2<<<1, 32, 0, s>>>(ws, nb, map, tokens, row, prev, conf);
  Chk("argmax");
}
template<bool Packed>
static void GemvN(hipStream_t s, int n, const void* const* w, const int* m,
                  int k, const _Float16* x, float* const* y, int nrows,
                  void* qa, float* qs, bool short_accumulators) {
  if (nrows < 1 || nrows > 64 || k % 32 != 0)
    throw std::runtime_error("inkling2 dspark: gemv8 shape");
  Gemv8Set set{};
  set.n = n;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    if (m[i] % 16)
      throw std::runtime_error("inkling2 dspark: gemv8 shape");
    set.w[i] = static_cast<const uint8_t*>(w[i]);
    set.y[i] = y[i];
    set.m[i] = m[i];
    set.blocks[i] = m[i] / 16;
    blocks += m[i] / 16;
  }
  const int ntiles = (nrows + 15) / 16;
  const int qwarps = ntiles * 16 * (k / 32);
  v4i* qap = static_cast<v4i*>(qa);
  k_quant_q8<<<(qwarps + 7) / 8, 256, 0, s>>>(x, nrows, k, qap, qs);
  constexpr int NW = 4;
  // 同じ整数WMMAの出力から、有効な位置に必要な蓄積と縮約だけを行う。
  if (short_accumulators && nrows <= 2)
    k_gemv_wmma<NW, 1, 1, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (short_accumulators && nrows <= 4)
    k_gemv_wmma<NW, 1, 2, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (short_accumulators && nrows <= 6)
    k_gemv_wmma<NW, 1, 3, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 8)
    k_gemv_wmma<NW, 1, 4, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 16)
    k_gemv_wmma<NW, 1, 8, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 32)
    k_gemv_wmma<NW, 2, 8, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else if (nrows <= 48)
    k_gemv_wmma<NW, 3, 8, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  else
    k_gemv_wmma<NW, 4, 8, Packed><<<blocks, NW * 32, 0, s>>>(set, k, qap, qs, nrows);
  Chk("gemv8");
}
void Gemv8N(hipStream_t s, int n, const void* const* w, const int* m, int k,
            const _Float16* x, float* const* y, int nrows, void* qa,
            float* qs, bool short_accumulators) {
  GemvN<false>(s, n, w, m, k, x, y, nrows, qa, qs, short_accumulators);
}
void Gemv8(hipStream_t s, const void* w, int m, int k, const _Float16* x,
           float* y, int nrows, void* qa, float* qs, bool short_accumulators) {
  Gemv8N(s, 1, &w, &m, k, x, &y, nrows, qa, qs, short_accumulators);
}
void GemvW3N(hipStream_t s, int n, const void* const* w, const int* m, int k,
              const _Float16* x, float* const* y, int nrows, void* qa,
              float* qs, bool short_accumulators) {
  GemvN<true>(s, n, w, m, k, x, y, nrows, qa, qs, short_accumulators);
}
void GemvW3(hipStream_t s, const void* w, int m, int k, const _Float16* x,
             float* y, int nrows, void* qa, float* qs,
             bool short_accumulators) {
  GemvW3N(s, 1, &w, &m, k, x, &y, nrows, qa, qs, short_accumulators);
}
void PackW3Tiles(hipStream_t s, const void* q8, const int* ids, void* packed,
                  int rows, int cols) {
  if (rows <= 0 || rows % 16 || cols <= 0 || cols % 32)
    throw std::invalid_argument("inkling2 dspark: W3 weights require 16-row, 32-column tiles");
  constexpr int kThreads = 256;
  constexpr int kWaves = kThreads / 32;
  const int blocks = cols / 32;
  k_pack_w3_tiles<<<(static_cast<size_t>(rows) * blocks + kWaves - 1) / kWaves,
                     kThreads, 0, s>>>(
      static_cast<const std::uint8_t*>(q8), ids,
      static_cast<dense_w3::Block*>(packed), rows, blocks);
  Chk("pack w3 tiles");
}
void CoupledSample(hipStream_t s, const float* logits, int n, const int* map,
                   float softcap, float temperature, float min_p, float u,
                   float* ws, int* tokens, int row, int* prev, float* conf) {
  k_cs_max<<<kCsBlocks, 256, 0, s>>>(logits, n, softcap, ws);
  k_cs_sum<<<kCsBlocks, 256, 0, s>>>(logits, n, softcap, temperature, min_p,
                                     ws);
  k_cs_pick<<<1, 256, 0, s>>>(logits, n, map, softcap, temperature, min_p, u,
                              ws, tokens, row, prev, conf);
  Chk("coupled sample");
}
__global__ void __launch_bounds__(256)
    k_to_half(const float* __restrict__ x, std::size_t n, _Float16* y) {
  const std::size_t i = (std::size_t)blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    y[i] = (_Float16)x[i];
}
void ToHalf(hipStream_t s, const float* src, std::size_t n, _Float16* dst) {
  k_to_half<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, n, dst);
  Chk("to half");
}
void GatherQ8Rows(hipStream_t s, const void* src, const int* ids, int n,
                  void* dst) {
  k_gather_q8<<<n, 256, 0, s>>>(static_cast<const uint8_t*>(src), ids, n,
                                static_cast<uint8_t*>(dst));
  Chk("gather");
}
void LoopHead(hipStream_t s, const LoopHeadArgs& a) {
  if (a.features == nullptr || a.anchor_embedding == nullptr ||
      a.input_weights == nullptr ||
      a.input_bias == nullptr || a.horizon_weights == nullptr ||
      a.horizon_bias == nullptr || a.output_weights == nullptr ||
      a.output_bias == nullptr || a.hidden == nullptr || a.horizons == nullptr ||
      (a.logits == nullptr) == (a.partials == nullptr) || a.classes < 2 ||
      a.active_horizons < 1 || a.active_horizons > kLoopHeadHorizons)
    throw std::runtime_error("inkling2 loop head: invalid arguments");
  k_loop_head_input<<<128, 256, 0, s>>>(a.features, a.anchor_embedding,
                                        a.input_weights, a.input_bias,
                                        a.projected_features, a.hidden);
  k_loop_head_horizon<<<dim3(128, a.active_horizons), 128, 0, s>>>(
      a.hidden, a.horizon_weights, a.horizon_bias, a.horizons);
  if (a.partials != nullptr)
    k_loop_head_vocab_partial<<<(a.classes + kLoopHeadTile - 1) /
                                    kLoopHeadTile, 128, 0, s>>>(
        a.output_weights, a.output_bias, a.horizons, a.classes,
        a.active_horizons, a.partials);
  else
    k_loop_head_vocab<<<(a.classes + 3) / 4, 128, 0, s>>>(
        a.output_weights, a.output_bias, a.horizons, a.classes,
        a.active_horizons, a.logits);
  Chk("loop head");
}
void LoopHeadProjectFeatures(hipStream_t s, const float* features,
                             const _Float16* weights, int rows, float* out) {
  k_loop_head_project_features<<<dim3(kLoopHeadRank, rows), 256, 0, s>>>(
      features, weights, out);
  Chk("loop head feature projection");
}
void LoopHeadSelect(hipStream_t s, const LoopHeadArgs& a,
                    const int* class_map, int* tokens, float* confidence) {
  if (a.logits == nullptr || class_map == nullptr || tokens == nullptr ||
      confidence == nullptr || a.classes < 2)
    throw std::runtime_error("inkling2 loop head: invalid selection arguments");
  k_loop_head_select<false><<<a.active_horizons, 256, 0, s>>>(
      a.logits, nullptr, a.classes, a.classes, class_map, tokens, confidence);
  Chk("loop head select");
}

void LoopHeadSelectPartial(hipStream_t s, const LoopHeadArgs& a,
                           const int* class_map, int* tokens, float* confidence) {
  const int width = (a.classes + kLoopHeadTile - 1) / kLoopHeadTile;
  k_loop_head_select<true><<<a.active_horizons, 256, 0, s>>>(
      nullptr, a.partials, a.classes, width, class_map, tokens, confidence);
  Chk("loop head partial select");
}

}  // namespace gufo::models::inkling2::dsp
