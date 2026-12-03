#include "src/models/inkling2/engine.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/models/inkling2/loop_head.hpp"
#include "src/models/inkling2/cache_option.hpp"
#include "src/models/inkling2/full_kv_layout.hpp"
#include "src/models/inkling2/dflash2.hpp"
#include "src/models/inkling2/expert_w3x.hpp"
#include "src/models/inkling2/prefill_pass_layout.hpp"
#include <charconv>
#include <atomic>
#include <bit>
#include "src/models/inkling2/loop_trace.hpp"

namespace gufo::models::inkling2 {
namespace {

namespace kk = hip;
namespace fs = fast;

constexpr int kEmbd = 2304;
constexpr int kQ = 3072;   // 24 heads x 128
constexpr int kKV = 1024;  // 8 heads x 128
constexpr int kRel = 384;  // 24 heads x 16
constexpr int kConvChannels = 1024 + 1024 + 2304 + 2304;
constexpr int kConvOffK = 0, kConvOffV = 1024, kConvOffAttn = 2048,
              kConvOffFfn = 2048 + 2304;
constexpr int kLogitChunk = 64;
constexpr unsigned kW3ProjectionQuery = 1u << 0;
constexpr unsigned kW3ProjectionKeyValue = (1u << 3) | (1u << 4);
constexpr int kW3ProjectionMaxRows = static_cast<int>(Engine::kMaxVerifyRows);
constexpr int kW3ProjectionMaxLayers = w3x::kLayers;

enum class NarrowAttentionMode { kOff, kAll, kVerify3And8 };
enum class NarrowProjectionMode { kOff, kQkv, kOutput, kBoth };
enum class W3xNibbleMode { kOff, kAll, kQ8Layers };

constexpr char kDecodeNarrowAttention[] = "GUFO_INKLING2_IFCACHE_DECODE_NARROW_ATTN";
constexpr int kNarrowVerifySmallRows = 3;
constexpr int kNarrowAttentionMaxRows = 8;

NarrowAttentionMode ParseNarrowAttentionMode(const char* raw) {
  if (raw == nullptr)
    return NarrowAttentionMode::kVerify3And8;
  const std::string_view option(raw);
  if (option == "1")
    return NarrowAttentionMode::kAll;
  if (option == "3,8")
    return NarrowAttentionMode::kVerify3And8;
  if (option == "0" || option == "off")
    return NarrowAttentionMode::kOff;
  throw std::invalid_argument(std::string(kDecodeNarrowAttention) +
                              " must be 1, \"3,8\", 0 or off");
}

constexpr bool IsNarrowAttentionWidth(NarrowAttentionMode mode, int rows,
                                      bool verify) {
  switch (mode) {
    case NarrowAttentionMode::kAll:
      return verify ? rows <= kNarrowAttentionMaxRows : rows == 1;
    case NarrowAttentionMode::kVerify3And8:
      return verify && (rows == kNarrowVerifySmallRows || rows == kNarrowAttentionMaxRows);
    default:
      return false;
  }
}

}  // namespace

std::shared_mutex& CaptureGate() {
  static std::shared_mutex m;
  return m;
}

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2: ") + what + ": " +
                             hipGetErrorString(e));
}

/// Device memory only: weights and scratch are read by every step, and a
/// managed fallback would put them in host RAM on Windows (separate from the
/// GPU's carve-out) without saying so.
void* AllocDevice(std::size_t bytes, const char* what) {
  void* p = nullptr;
  const hipError_t e = hipMalloc(&p, std::max<std::size_t>(bytes, 1));
  if (e != hipSuccess || p == nullptr) {
    (void)hipGetLastError();
    throw std::runtime_error(
        std::string("inkling2: cannot allocate ") + what + " (" +
        std::to_string(bytes) +
        " bytes of device memory): " + hipGetErrorString(e));
  }
  return p;
}

/// Device copies of every tensor of the GGUF, found again from the host pointer
/// of a bound TensorRef.
class DeviceWeights {
public:
  ~DeviceWeights() {
    for (auto& r : regions_)
      (void)hipFree(r.dev);
  }
  /// Reads the file through hip::WeightUpload, which streams it to the device
  /// without faulting the mapping: a copy through the mapping keeps the whole
  /// file resident in the process (on Windows in its working set), which the
  /// RAM prompt cache, sized from free host memory, then lacks.
  void Upload(const core::GgufReader& reader, const Inkling2Weights& weights,
              std::size_t* total) {
    std::size_t sum = 0;
    for (const auto& v : weights.widened) {  // F32 copies of BF16 small tensors
                                             // (not in the file mapping)
      const std::size_t bytes = v->size() * sizeof(float);
      void* dev = AllocDevice(bytes, "widened weights");
      regions_.push_back(
          {reinterpret_cast<std::uintptr_t>(v->data()), bytes, dev});
      Check(hipMemcpy(dev, v->data(), bytes, hipMemcpyHostToDevice),
            "weight upload");
      sum += bytes;
    }
    std::string error;
    auto upload =
        ::gufo::hip::WeightUpload::Create(reader.GetMappedRegions(), &error);
    if (!upload)
      throw std::runtime_error("inkling2: weight upload: " + error);
    bool ok = true;
    for (const auto& t : reader.GetTensors()) {
      if (t.size_bytes == 0)
        continue;
      void* dev = nullptr;
      try {
        dev = AllocDevice(t.size_bytes, std::string(t.name).c_str());
      } catch (...) {
        (void)upload->Finish(&error);  // queued copies still target regions_
        throw;
      }
      regions_.push_back(
          {reinterpret_cast<std::uintptr_t>(t.data), t.size_bytes, dev});
      sum += t.size_bytes;
      if (!upload->CopyMapped(t.data, t.size_bytes, dev, &error)) {
        ok = false;
        break;
      }
    }
    // Finish waits for every queued copy, also after a failed one.
    if (!upload->Finish(&error) || !ok)
      throw std::runtime_error("inkling2: weight upload: " + error);
    std::sort(regions_.begin(), regions_.end(),
              [](const Region& a, const Region& b) { return a.base < b.base; });
    *total = sum;
  }
  [[nodiscard]] const void* Ptr(const TensorRef& t) const {
    const auto a = reinterpret_cast<std::uintptr_t>(t.data);
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), a,
        [](std::uintptr_t v, const Region& r) { return v < r.base; });
    if (it == regions_.begin())
      throw std::runtime_error("inkling2: tensor not uploaded");
    --it;
    if (a + t.size_bytes > it->base + it->size)
      throw std::runtime_error("inkling2: tensor not uploaded");
    return static_cast<const char*>(it->dev) + (a - it->base);
  }

private:
  struct Region {
    std::uintptr_t base;
    std::size_t size;
    void* dev;
  };
  std::vector<Region> regions_;
};

struct In {
  const float* p;
  int ld;
};

}  // namespace

struct Engine::Impl {
  Engine* eng = nullptr;
  const Inkling2Config* cfg = nullptr;
  const Inkling2Weights* w = nullptr;
  hipStream_t s = nullptr;
  // Prefill side stream for projections that run beside larger ones.
  hipStream_t ps = nullptr;
  hipEvent_t ev_fork = nullptr, ev_join = nullptr, ev_bank = nullptr;
  // Cancellable passes: the last two visits' ends (see MaybeYield).
  hipEvent_t ev_visit[2] = {};
  // Decode steps: a visit's q and output-projection weights are read on a
  // side stream while the latency-bound mixes and attention run (the DRAM is
  // mostly idle then), so their GEMVs find them in the last-level cache.
  // Twenty blocks leave execution units available to the main stream.
  static constexpr int kPrefetchBlocks = 20;
  bool decode_prefetch = false;
  int ifcache_prefetch_kib = 256;
  bool ifcache_prefetch_qk_batch = false;
  int ifcache_moe_prefetch_kib = 256;
  int ifcache_message_layers = 3;
  bool ifcache_decode_message_overlap = false;
  bool ifcache_ready_message_overlap = false;
  std::size_t ready_message_overlap_steps = 0;
  hipStream_t dps = nullptr;
  hipEvent_t ev_pf = nullptr, ev_pfj = nullptr;
  bool pf_open = false;
  void Prefetch(const void* p, std::size_t bytes, const void* p2 = nullptr,
                std::size_t bytes2 = 0) {
    if (ifcache_prefetch_kib > 0) {
      const auto limit = static_cast<std::size_t>(ifcache_prefetch_kib) * 1024;
      bytes = std::min(bytes, limit);
      bytes2 = std::min(bytes2, limit);
    }
    if (!decode_prefetch || bytes + bytes2 == 0)
      return;
    Check(hipEventRecord(ev_pf, ds), "prefetch fork");
    Check(hipStreamWaitEvent(dps, ev_pf, 0), "prefetch fork");
    fs::Touch(dps, p, bytes, kPrefetchBlocks, p2, bytes2);
    pf_open = true;
  }
  void PrefetchJoin() {
    if (!pf_open)
      return;
    Check(hipEventRecord(ev_pfj, dps), "prefetch join");
    Check(hipStreamWaitEvent(ds, ev_pfj, 0), "prefetch join");
    pf_open = false;
  }
  hipEvent_t ev_msg[2] = {};
  // DSpark's target rows and optional pass-end loop-head rows are separate:
  // [row][4][2304] for DSpark and [row][3][2304] for visits 17, 29, 41.
  std::unique_ptr<Drafter> dsp;
  float* d_feat = nullptr;
  float* p_feat = nullptr;
  float* d_loop_feat = nullptr;
  float* d_loop_projection = nullptr;
  hipEvent_t ev_loop_ready = nullptr, ev_loop_projected = nullptr;
  hipEvent_t ev_decode_msg_fork = nullptr, ev_decode_msg_join = nullptr;
  float* direct_loop_owner = nullptr;
  float* direct_loop_output = nullptr;
  std::array<int, 3> loop_head_visits{};
  static int FeatureIndex(int slot_idx) {
    return slot_idx == 5 ? 0 : slot_idx == 29 ? 1 : slot_idx == 47 ? 2 : -1;
  }
  struct UbatchCheckpoint {
    std::size_t index = 0;
    std::size_t position = 0;
    int local_t = 0;  // tokens from ubatch start (1..T)
    float* conv = nullptr;
    float* draft_f = nullptr;
    std::vector<float> logits;
  };
  std::vector<UbatchCheckpoint>* ubatch_cps = nullptr;
  // Interior checkpoint state for Engine::kMaxPassCheckpoints boundaries,
  // allocated once (convolution histories at Init, drafter features at
  // AttachDrafter). A prefill run inside another's yield finds it busy and
  // allocates its own.
  static constexpr std::size_t kCpConvFloats =
      static_cast<std::size_t>(48) * kConvChannels * 3;
  float* cp_conv = nullptr;
  float* cp_draft_f = nullptr;
  bool cp_busy = false;

  void CaptureFeature(hipStream_t st, const float* src, int rows, int f,
                      float* dst) {
    Check(hipMemcpy2DAsync(dst + static_cast<std::size_t>(f) * kEmbd,
                           Drafter::kFeatureFloats * 4, src, kEmbd * 4,
                           kEmbd * 4, static_cast<std::size_t>(rows),
                           hipMemcpyDeviceToDevice, st),
          "feature copy");
  }
  const float* msg_inv = nullptr;  // [4][T] inverse RMS of the visit's msgs
  DeviceWeights dw;
  std::vector<void*> scratch_allocs;
  std::array<float*, 24> msgq{};
  float* msgq_all = nullptr;

  int U = 512;
  int T = 0;     // tokens of the running ubatch
  int pos0 = 0;  // position of the first token of the running ubatch

  // activations (all [U][dim] F32 unless noted)
  float *cur, *prelude, *bankout;
  float* blocks[6];
  float* bank[4];
  float *mixed, *ctl[3], *in[3], *msgs, *msgs_next, *minv[2], *xinv, *gbuf,
      *gate64, *gainb, *forgetb;
  float *Qb, *Kb, *Vb, *Rb, *Gb, *Sb, *Ob, *AOp, *AO, *h, *hn, *mixf, *rlog,
      *wts;
  float *dynK, *dynV, *gu, *act, *ye, *moe;
  int* ids_d;
  int* tok_d;
  int* off_d;
  int* sorted_d;
  float* logits_d;
  int nblocks = 0;

  // ---- decode (T = 1) state: separate small buffers, a device slot table and
  // HIP graphs ----
  struct W3Weights {
    const void* rows = nullptr;
    const float* factors = nullptr;
  };
  struct LayerFast {
    bool proj = false;   // q, gate, rel, k, v are Q8_0 with K = 2304
    bool oproj = false;  // attn_output Q8_0, K = 3072
    bool tiny = false;   // sink / conv projections are F32 / F16 / BF16
    int moe =
        -1;  // fast MoE format (fs::kFmtQ8 / kFmtNvfp4) or -1 (generic kernels)
    void* bt = nullptr;     // f16 [1024][16] relative bias table
    std::array<const void*, 5> decode_projection{};
    std::array<const void*, 5> decode_w3_projection{};
    unsigned decode_w3_projection_mask = 0;
    const void* decode_w3_output = nullptr;
    std::size_t decode_w3_output_bytes = 0;
    void* prefill_moe_gu_weight = nullptr;
    const void* prefill_moe_gu_p4_weight = nullptr;
    const void* prefill_moe_down_p4_weight = nullptr;
    const void* decode_nvfp4_down_pack = nullptr;
    W3Weights decode_w3_gate;
    W3Weights decode_w3_down;
    int decode_w3_format = fs::kFmtW3x;
    std::size_t decode_w3_gate_expert_bytes = 0;
    const void* decode_q2_gate = nullptr;
    const void* decode_q2_down = nullptr;
    std::size_t decode_q2_gate_expert_bytes = 0;
    const void* decode_q2_output = nullptr;
    std::size_t decode_q2_output_bytes = 0;
    bool tiny_pad = false;  // F32 copies (padded to 64 rows) of sink / conv
                            // projections exist
    float *sink_f = nullptr, *kconv_f = nullptr, *vconv_f = nullptr;
  };
  std::array<LayerFast, 24> lf{};
  bool decode_d_projection_layout = false;
  std::filesystem::path decode_w3_directory;
  unsigned decode_w3_projection_mask = 0;
  bool decode_w3_output = false;
  int decode_w3_attention_max_rows = kW3ProjectionMaxRows;
  int decode_w3_attention_tail_layers = kW3ProjectionMaxLayers;
  std::string decode_w3_attention_cache_tag;
  bool decode_q2_q8_experts = false;
  bool decode_q2_narrow_output = false;
  bool decode_q2_output_logged = false;
  bool w3x_register_unpack = false;
  bool w3x_shared_quant = false;
  bool w3x_expert_wmma = false;
  W3xNibbleMode w3x_nibble_mode = W3xNibbleMode::kOff;
  fs::MoeGuWeightMode prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kQuantLds;
  unsigned prefill_moe_gu_tuning = 0;
  int prefill_moe_gu_weight_layer = 6;
  std::vector<int> prefill_moe_packed_layers;
  bool approx_prefill_moe_p4_gate_up = false;
  bool approx_prefill_moe_p4_down = false;
  int prefill_moe_p4_layer = -1;
  void* prefill_moe_p4_activation = nullptr;
  void* prefill_moe_p4_down_activation = nullptr;
  bool prefill_moe_p4_logged = false;
  bool prefill_moe_p4_down_logged = false;
  bool ifcache_decode_nvfp4_down_pack = false;
  bool ifcache_decode_nvfp4_register_unpack = false;
  enum class Nvfp4SharedQuant { kOff, kGateUp, kDown, kBoth, kGateUpRouter };
  Nvfp4SharedQuant decode_nvfp4_shared_quant = Nvfp4SharedQuant::kOff;
  bool ifcache_decode_nvfp4_down_pack_fp16 = false;
  int decode_nvfp4_down_pack_layer = -1;
  bool profile_decode_nvfp4 = false;
  bool head_fast = false;
  bool approx_head_two_stage = false;
  bool approx_head_int4 = false;
  bool ifcache_head_w3_certified = false;
  void* certified_w3_head = nullptr;
  float* certified_w3_head_bounds = nullptr;
  float* certified_w3_head_exact = nullptr;
  int* certified_w3_head_control = nullptr;
  unsigned* certified_w3_head_counters = nullptr;
  std::string int4_head_file;
  std::string int4_head_tag;
  std::ofstream head_calibration_capture;
  void* approx_head_weights = nullptr;
  float* approx_head_exact = nullptr;
  int* approx_head_control = nullptr;
  hipStream_t ds = nullptr;
  // prefill scratch (f16 activations, expert grouping, dense work items)
  void *p_iq16, *p_ik16, *p_iv16, *p_ob16, *p_h16, *p_act16, *p_qn16;
  float* p_rn;
  fs::MoeWs mws{};
  fs::MoeWs mws_tail{};
  int *dn_nitems, *dn_ie, *dn_is, *dn_in;
  std::vector<int> dn_host;  // kept alive for the async copy
  bool final_prefill_activation_logged = false;
  int* final_prefill_dense_item = nullptr;
  static constexpr int kFinalPrefillRows = 128;
  int moe_max_items = 0;
  // F16 copies of the F32 loop-controller and router weights for the decode
  // GEMVs (half the bytes; INKLING2_CTL_F32=1 keeps F32). Prefill keeps using
  // the F32 originals.
  bool ctl_half = true;
  float* d_moe_part = nullptr;
  std::map<const void*, void*> half_of;
  const void* HW(const TensorRef& t) const {
    if (!ctl_half)
      return dw.Ptr(t);
    return half_of.at(t.data);
  }
  /// k-interleaved BF16 copy of a controller gain/forget matrix [2304][64]
  /// (prefill apply + norm).
  std::map<const void*, void*> k4_of;
  const void* HW4(const TensorRef& t) const { return k4_of.at(t.data); }
  void MakeK4(const TensorRef& t) {
    if (t.size_bytes == 0 || k4_of.count(t.data))
      return;
    void* d = AllocDevice(t.size_bytes / 2, "ctl k4 weights");
    scratch_allocs.push_back(d);
    fs::CtlWeightsK4(s, DF(t), d, static_cast<int>(t.ne[1]));
    k4_of[t.data] = d;
  }
  /// BF16 copy of a BF16-exact F32 tensor on the device: the same values in
  /// half the bytes, without reading back from the host mapping.
  void MakeHalf(const TensorRef& t) {
    if (t.size_bytes == 0 || half_of.count(t.data))
      return;
    const std::size_t n = t.size_bytes / 4;
    void* d = AllocDevice(n * 2, "f16 weights");
    scratch_allocs.push_back(d);
    fs::F32ToBf16(s, DF(t), d, n);
    half_of[t.data] = d;
  }
  std::map<std::int64_t, hipGraphExec_t> graphs;
  // Verification steps (one session, consecutive positions): keyed like
  // `graphs`; the conv kernels read in-step history and capture their inputs.
  std::map<std::int64_t, hipGraphExec_t> vgraphs;
  bool verify_mode = false;
  // all rows of the verification are one session's (else several sessions'
  // rows, each run through the per-row attention kernel)
  bool verify_one_session = true;
  float* d_vcap = nullptr;  // [48][6656][kVerifyRows] conv inputs of a step
  // device argmax and GPU linear sampler workspaces
  float* d_amax_ws = nullptr;
  float* d_head_tile_max = nullptr;
  bool ifcache_head_tile_argmax = false;
  int* d_amax = nullptr;
  int* h_amax = nullptr;    // pinned
  std::size_t gpu_greedy_commit_steps = 0;
  float* h_rows = nullptr;  // pinned [kMaxB][vocab]: a verification's logits
  float* d_ls_temp = nullptr;
  float* d_ls_minp = nullptr;
  double* d_ls_u = nullptr;
  double* d_ls_ws = nullptr;
  int* d_ls_out = nullptr;
  float* h_ls_temp = nullptr;  // pinned
  float* h_ls_minp = nullptr;  // pinned
  double* h_ls_u = nullptr;    // pinned
  int* h_ls_out = nullptr;     // pinned
  /// The verification capture of slot `slot_idx` (null outside verification).
  float* VCap(int slot_idx) const {
    return verify_mode ? d_vcap + static_cast<std::size_t>(slot_idx) *
                                      kConvChannels * fs::kVerifyRows
                       : nullptr;
  }
  /// Each verification row's index within its session's rows (d_step's third
  /// plane; null outside verification).
  const int* VRows() const {
    return verify_mode ? d_step + 2 * kMaxB : nullptr;
  }
  std::set<std::int64_t> failed_graphs;  // keys whose capture failed: those steps run
                                // eagerly, no retry
  float *d_cur, *d_prelude, *d_bankout, *d_msgs, *d_mixed, *d_ctl, *d_in,
      *d_g64, *d_proj, *d_sink, *d_dyn, *d_ob, *d_ao, *d_h, *d_mixf, *d_hn,
      *d_moe, *d_rlog, *d_wts8, *d_act8, *d_ws_o, *d_ws_m, *d_ws_l;
  // rows per decode step: sessions of a batch (up to kMaxDecodeBatch) or one
  // session's verification rows (up to kMaxVerifyRows)
  static constexpr int kMaxB = Engine::kMaxVerifyRows;
  static_assert(kMaxB == fs::kVerifyRows);
  bool ifcache_verify_width96 = false;
  int VerifyRowLimit() const {
    return ifcache_verify_width96 ? kMaxB : Engine::kStandardVerifyRows;
  }
  // rows a weight GEMV or attention launch takes; wider steps run as
  // consecutive launches of at most this many rows (same per-row arithmetic)
  static constexpr int kChunk = 8;
  // 全注意の単独検証だけ、各5行を扱う2グループに拡張できる。
  // 診断時だけ、検証ストリームの処理区間をイベントで囲む。
  enum class VerifyPhase : std::size_t {
    kFullAttention, kWindowAttention, kMoe, kHead, kProjection, kFinalLayerTail,
    kDecodeNvfp4GateUp, kDecodeNvfp4Down, kMoeNvfp4, kMoeQ8,
    kOutputProjection, kCount
  };
  struct VerifyPhases {
    struct Projection {
      int physical_layer, slot, inputs, tiles;
      int paired;
      std::size_t weight_bytes;
    };
    struct Interval {
      VerifyPhase phase;
      hipEvent_t begin = nullptr;
      hipEvent_t end = nullptr;
      Projection projection{};
    };
    std::vector<Interval> ranges;
    bool profile_final_layer = false;
    std::optional<std::size_t> final_layer_tail;
    ~VerifyPhases() {
      for (auto& range : ranges) {
        if (range.begin) (void)hipEventDestroy(range.begin);
        if (range.end) (void)hipEventDestroy(range.end);
      }
    }
    void Begin(hipStream_t stream, VerifyPhase phase) {
      auto& range = ranges.emplace_back(Interval{phase});
      Check(hipEventCreate(&range.begin), "verify phase begin timer");
      Check(hipEventCreate(&range.end), "verify phase end timer");
      Check(hipEventRecord(range.begin, stream), "verify phase begin");
    }
    void End(hipStream_t stream) {
      Check(hipEventRecord(ranges.back().end, stream), "verify phase end");
    }
    void BeginProjection(hipStream_t stream, Projection projection) {
      Begin(stream, VerifyPhase::kProjection);
      ranges.back().projection = projection;
    }
    void ReportProjections(std::size_t pos, int rows) const {
      for (const auto& range : ranges) {
        if (range.phase != VerifyPhase::kProjection)
          continue;
        float elapsed = 0;
        Check(hipEventElapsedTime(&elapsed, range.begin, range.end),
              "verify projection elapsed");
        const auto& p = range.projection;
        std::fprintf(stderr,
                     "verify-projection pos=%zu rows=%d phys=%d slot=%d "
                     "inputs=%d tiles=%d weight_bytes=%zu gpu_ms=%.3f paired=%d\n",
                     pos, rows, p.physical_layer, p.slot, p.inputs, p.tiles,
                     p.weight_bytes, elapsed, p.paired);
      }
    }
    auto Milliseconds() const {
      std::array<double, static_cast<std::size_t>(VerifyPhase::kCount)> totals{};
      for (const auto& range : ranges) {
        float elapsed = 0;
        Check(hipEventElapsedTime(&elapsed, range.begin, range.end), "verify phase elapsed");
        totals[static_cast<std::size_t>(range.phase)] += elapsed;
      }
      return totals;
    }
  };
  VerifyPhases* verify_phases = nullptr;
  VerifyPhases* decode_nvfp4_phases = nullptr;
  bool cross_pass_projection_probe = false;
  bool ifcache_verify_cross_pass_projection = false;
  std::size_t cross_pass_projection_steps = 0;
  bool ifcache_projection_tile_pair = false;
  bool ifcache_projection_register_reduce = true;
  NarrowProjectionMode ifcache_narrow_projection = NarrowProjectionMode::kOff;
  bool ifcache_verify_q8_split_quant = false;
  std::size_t q8_split_quant_builds = 0;
  std::size_t narrow_qkv_projection_launches = 0;
  std::size_t narrow_output_projection_launches = 0;
  bool ifcache_projection_tile_pair_parallel = false;

  static constexpr int kWideVerifyAttentionChunk = 10;
  static constexpr int kThreeGroupVerifyAttentionChunk = 15;
  static constexpr int kFourGroupVerifyAttentionChunk = 20;
  static constexpr int kFiveGroupVerifyAttentionChunk = 25;
  static constexpr int kSixGroupVerifyAttentionChunk = 30;
  int verify_attention_chunk = kFiveGroupVerifyAttentionChunk;
  bool adaptive_verify_attention_chunk = false;
  bool ifcache_verify_attn_chunk_batch = true;
  int ifcache_verify_attn_l2_stripe = 0;
  bool ifcache_verify_attn_tight_split_grid = false;
  bool ifcache_verify_attn_grid_budget = false;
  std::size_t verify_grid_budget_steps = 0;
  std::size_t verify_grid_budget_saved_splits = 0;
  bool ifcache_verify_attn_host_live_splits = false;
  NarrowAttentionMode ifcache_decode_narrow_attn = NarrowAttentionMode::kOff;
  std::size_t narrow_attention_width3_steps = 0;
  std::size_t narrow_attention_width8_steps = 0;
  bool approx_decode_dense_qk_int8 = false;
  std::size_t dense_int8_qk_decode_steps = 0;
  std::size_t dense_int8_qk_verify_steps = 0;
  bool ifcache_verify_narrow_moe = false;
  bool ifcache_verify_wide_attn_tile_order = true;
  bool ifcache_verify_history_depth_bands = false;
  int verify_history_band = 0;
  std::array<std::size_t, 4> verify_history_band_steps{};
  bool ifcache_verify_narrow_commit = false;
  bool narrow_commit_overlap = false;
  std::size_t narrow_commit_steps = 0;
  std::size_t narrow_commit_overlap_steps = 0;

  static constexpr int kVerifyHistoryBandRows = 4096;
  static constexpr int kLastVerifyHistoryBand = 3;

  // アンカーより先を完全履歴に含めず、バケット当たりのグラフ増加も抑える。
  static constexpr int VerifyHistoryBand(int first, int bucket) {
    return std::clamp((first - bucket / 2) / kVerifyHistoryBandRows, 0,
                      kLastVerifyHistoryBand);
  }

  int VerifyAttentionChunk(int rows, bool one_session) const {
    // 128Kの診断で20行が25行を上回った総検証幅だけ切り替える。
    constexpr int kProfiledWidth = 32;
    if (!one_session)
      return kChunk;
    if (adaptive_verify_attention_chunk && rows == kProfiledWidth &&
        verify_attention_chunk == kFiveGroupVerifyAttentionChunk)
      return kFourGroupVerifyAttentionChunk;
    return verify_attention_chunk;
  }
  // steps of at least this many rows run the dense Q8 GEMVs through int8
  // WMMA (same outputs; slower for fewer rows, whose tiles are half empty)
  static constexpr int kMmaRows = kChunk + 1;
  // The LM head and the three-input (global-layer) projections take the int8
  // WMMA path from a full chunk: at 8 rows the head's per-row GEMV runs 4 to 7
  // waves per SIMD and streams about 150 GB/s, WMMA about 195 GB/s (the
  // one-input projections and the output matrix stay faster per row)
  static constexpr int kMmaHeadRows = kChunk;
  // verification steps from this many rows group the MoE pairs by expert
  // (consecutive rows of a session share most of their experts)
  static constexpr int kGroupedVerifyRows = 6;
  static constexpr int kMsgInvTokens = 1024;
  // From this ubatch size the loop controllers' apply also normalises the rows
  // (fewer bytes moved); below it the separate kernels have more blocks
  // (measured: pp64 -1%, pp256 equal, pp512 +0.7%).
  static constexpr int kFusedCtlNormTokens = 512;
  int ifcache_kv_group_rows = 5;
  bool ifcache_verify_kv_share_64 = false;
  bool ifcache_spill_attention = true;
  bool ifcache_kv_prep_pair_reduce = false;
  bool ifcache_spill_prefill = true;
  bool ifcache_prefill_pv_pack_db = false;
  int ifcache_prefill_kv_query_group = 0;
  bool ifcache_prefill_far_v_pack = true;
  bool retain_prefill_v_tiles = false;
  bool ifcache_prefill_far_v_compact = true;
  std::array<int, 48>* compact_v_prefix = nullptr;
  bool ifcache_prefill_far_v_segment = true;
  int ifcache_prefill_far_qk_mode = 0;
  int ifcache_prefill_far_pv_mode = 0;
  bool ifcache_prefill_far_v_fused_write = false;
  bool ifcache_prefill_far_kv_direct = false;
  bool ifcache_prefill_far_kv_skip_clamp = false;
  bool ifcache_prefill_far_kv_skip_modulo = false;
  float* prefill_far_partial = nullptr;
  bool ifcache_spill_projection = true;
  bool ifcache_moe_group_compact = true;
  bool ifcache_moe_group_mask_tail = true;
  bool ifcache_moe_group_tail_specialize = false;
  bool ifcache_moe_expert_dispatch = false;
  bool verify_moe_tail_profile = false;
  bool approx_moe_expert_prune = false;
  bool approx_moe_expert_prune_profile = false;
  bool ifcache_ctl_compact = true;
  bool ifcache_decode_qkv_mix_fused = false;
  bool ifcache_decode_qkv_mix_pair_waves = false;
  fs::AttnArgs verify_attention_options{.attn_history_split = true, .skip_empty_splits = true};
  fs::DenseKvFormat dense_kv_format = fs::DenseKvFormat::kOff;
  bool full_kv_e4m3 = false;
  int e4m3_text_copy_min_rows = 0;
  bool combined_dense_kv = false;
  bool active_dense_int8_qk = false;
  fs::DenseKvFormat active_dense_kv_format = fs::DenseKvFormat::kOff;
  int active_dense_kv_end_split = 0;
  fs::DenseKvVisits dense_kv_visits{};
  int dense_kv_visit_count = 0;
  std::array<bool, fs::kDecodeSlotVisits> dense_kv_packed_visits{};
  std::uint64_t dense_mxfp8_visit_mask = 0;
  bool dense_mxfp8_adjust_exponent = false;
  bool dense_mxfp8_text_body = false;
  int dense_mxfp8_max_rows = kMaxB;
  std::string dense_mxfp8_cache_tag;

  [[nodiscard]] fs::DenseKvFormat DenseKvFormatForVisit(int visit) const {
    return dense_kv_packed_visits[visit] ? dense_kv_format : fs::DenseKvFormat::kOff;
  }
  bool dense_kv_decode_logged = false;
  bool dense_kv_verify_logged = false;
  bool dense_int8_verify_logged = false;
  std::size_t text_copy_fp16_decode_steps = 0;
  std::size_t text_copy_fp16_verify_steps = 0;
  std::size_t text_copy_e4m3_verify_steps = 0;
  bool approx_verify_k_e5m2 = false;
  bool approx_verify_v_e5m2 = false;
  bool ifcache_verify_v_tiled = false;

  bool IsPackedVerifyKvEnabled() const {
    return approx_verify_k_e5m2 || approx_verify_v_e5m2 ||
           ifcache_verify_v_tiled;
  }

  bool IsNarrowVerifyAttentionActive(int rows, bool one_session) const {
    if (!one_session || verify_sparse ||
        !IsNarrowAttentionWidth(ifcache_decode_narrow_attn, rows, true))
      return false;
    // グループ化された起動は非パック・非wave packの履歴PV融合でのみ
    // 直接参照を使う。グループ化しない起動はフラグを直接参照する。
    return rows == 1 || ifcache_kv_group_rows == 0 ||
           (verify_attention_options.attn_history_pv_fused &&
            !verify_attention_options.attn_pv_wave_pack && !IsPackedVerifyKvEnabled());
  }

  bool IsLdsVerifyAttentionEnabled() const {
    const auto& options = verify_attention_options;
    return options.kv_lds_pad_k || options.kv_lds_tail_direct ||
           options.kv_lds_k_only || options.kv_lds_double_buffer;
  }

  bool CanUseDenseInt8Qk(int rows, bool verify, bool one_session,
                        bool allow_approx_body) const {
    return approx_decode_dense_qk_int8 && (!combined_dense_kv || allow_approx_body) &&
           (verify ? one_session && rows <= kNarrowAttentionMaxRows : rows == 1);
  }

  bool IsVerifyKvShare64(int rows, bool one_session) const {
    constexpr int kTargetVerifyRows = 64;
    constexpr int kSharedKvGroupRows = 5;
    return (ifcache_verify_kv_share_64 || IsLdsVerifyAttentionEnabled()) &&
           one_session &&
           rows == kTargetVerifyRows &&
           ifcache_kv_group_rows == kSharedKvGroupRows;
  }

  int ifcache_moe_group_rows = kGroupedVerifyRows;
  bool ifcache_moe_route_parallel_prefix = false;
  bool ifcache_prefill_moe_expert_tail = false;
  bool ifcache_prefill_moe_live_dispatch = true;
  bool prefill_moe_live_dispatch_logged = false;
  bool prefill_moe_live_dispatch_suffix_logged = false;
  bool ifcache_prefill_moe_expert_batch = false;
  bool ifcache_prefill_moe_act_tile = true;
  int ifcache_moe_gu_quant_min_rows = 64;
  bool ifcache_moe_gu_dense_groups = false;
  bool ifcache_moe_down_act_tile = false;
  int ifcache_moe_gu_quant_mode = 2;
  int ifcache_moe_gu_quant_min_saved_pct = 30;
  int ifcache_head_mma_rows = kMmaHeadRows;

  bool CanUseHeadTileArgmax(int rows) const {
    return d_head_tile_max != nullptr && rows >= ifcache_head_mma_rows;
  }
  int ifcache_ctl_fuse_rows = kFusedCtlNormTokens;
  static constexpr int kWideTileTokens =
      256;  // ubatches at least this long use 128-token GEMM tiles
  // token strides (floats) of the decode buffers
  static constexpr int kSIn = 3 * kEmbd;   // d_in, d_mixed
  static constexpr int kSCtl = 4 * kEmbd;  // d_ctl, d_msgs
  static constexpr int kSProj = 8576;      // d_proj
  static constexpr std::size_t kMaxSplit = 256;
  int nb = 1;  // tokens of the decode step being built
  float* d_blk[16];
  int nblk_alloc = 0;
  int* d_ids8;
  fs::MoeGroups d_groups{};  // wide steps: pairs grouped by expert
  void* d_qa = nullptr;      // wide steps: quantized GEMV inputs
  float* d_qs = nullptr;
  int* d_step;  // {token, position, row within its session, live attention splits}
  unsigned* d_counter;
  unsigned* d_ccnt;  // fused controller apply + norm: [kMaxB][4]
  fs::SlotEntry* d_tbl;
  fs::PackedVerifyKv* d_packed_verify_kv = nullptr;
  const fs::SlotEntry* direct_slots = nullptr;
  // 幅64のレジスタ共有で改善を観測した4K予算とアンカーブロック。
  static constexpr int kAdaptiveSparseShareBudget = 4096;
  static constexpr int kAdaptiveSparseShareDepth = 8192;
  static constexpr bool IsAdaptiveSparseShareShape(int position, int budget) {
    return budget == kAdaptiveSparseShareBudget && position >= kAdaptiveSparseShareDepth &&
           position < kAdaptiveSparseShareDepth + fs::kSparseKvBlock;
  }
  int sparse_kv_budget = 0;
  std::array<void*, fs::kDecodeSlotVisits> prefill_far_kv_summaries{};
  std::array<void*, fs::kDecodeSlotVisits> prefill_far_kv_subblock_summaries{};
  std::array<int, fs::kDecodeSlotVisits> prefill_far_kv_summary_built{};
  std::array<int, fs::kDecodeSlotVisits> prefill_sparse_visit_budget{};
  bool has_prefill_sparse_visit_budget = false;
  bool prefill_far_kv_multi_query = false;
  bool prefill_far_kv_multi_exceptions = true;
  float prefill_far_kv_omit_mass = 0.f;
  int prefill_far_kv_map_capacity = 0;
  int prefill_far_kv_subblock_boundary = 0;
  bool prefill_far_kv_radix = false;
  float prefill_far_v_drop = 0.f;
  bool prefill_far_v_drop_tile32 = false;
  int prefill_far_v8_protected = 0;
  unsigned* prefill_far_v_counts = nullptr;
  std::size_t shared_kv_decode_scanned = 0;
  std::size_t shared_kv_decode_reused = 0;
  std::size_t prefill_k_summary_fused_blocks = 0;
  bool shared_kv_summary = false;
  bool prefill_k_summary_write = false;
  void* prefill_k_summary_tiles = nullptr;
  std::uint64_t prefill_far_kv_generation = 0;
  int* prefill_far_kv_map = nullptr;
  bool prefill_far_kv_trace = false;
  bool sparse_verify = false;
  bool sparse_verify_share = false;
  bool sparse_verify_share_adaptive = false;
  bool verify_sparse_share_this_step = false;
  bool sparse_share_adaptive_skip_logged = false;
  std::size_t sparse_share_adaptive_attempts = 0;
  std::size_t sparse_share_adaptive_bypasses = 0;
  bool sparse_decode_only_with_verify = false;
  bool sparse_decode_mandatory = false;
  std::size_t sparse_mandatory_steps = 0;
  std::size_t sparse_mandatory_blocks = 0;
  std::size_t sparse_mandatory_fallbacks = 0;
  bool verify_sparse = false;
  bool sparse_verify_logged = false;
  bool sparse_decode_logged = false;
  int sparse_kv_blocks = 0;
  std::array<void*, fs::kDecodeSlotVisits> sparse_kv_summary{};
  std::array<void*, fs::kDecodeSlotVisits> active_key_summary{};
  std::array<void*, fs::kDecodeSlotVisits> sparse_kv_select_history{};
  bool sparse_kv_select_reuse = false;
  bool sparse_kv_select_compact = false;
  void* sparse_kv_prepared_query = nullptr;
  std::uint64_t sparse_kv_summary_owner = 0;
  std::atomic<std::uint64_t> next_key_summary_owner{0};
  int* sparse_kv_mask = nullptr;
  int* sparse_kv_share_jobs = nullptr;
  bool sparse_decode = false;
  std::uint64_t sparse_kv_generation = 0;
  int sparse_kv_built = 0;
  const float* d_states[16];
  int d_ns = 0;
  // ---- layered prefill (spill/restore of the transient activations
  // around a yield) ----
  std::span<const InputRows>
      input_rows;  // set by Forward (under the engine mutex)
  struct YieldRun {
    const PrefillYield* spec = nullptr;
    std::unique_lock<std::mutex>* lock = nullptr;
    std::size_t total =
        0;  // visit units of the whole Forward call (48 per ubatch)
    std::size_t done = 0;
    std::size_t k = 1;  // next group boundary index
  };
  // Live between two visits of a ubatch: cur, prelude, bankout, blocks[6],
  // bank[4].
  float* spill_buf[13] = {};
  float** LiveBufs(float** out) {
    int n = 0;
    out[n++] = cur;
    out[n++] = prelude;
    out[n++] = bankout;
    for (auto* b : blocks)
      out[n++] = b;
    for (auto* b : bank)
      out[n++] = b;
    return out;
  }
  void Spill() {
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(spill_buf[i], live[i], rows, hipMemcpyDeviceToDevice,
                           s),
            "spill");
  }
  void Unspill() {
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(live[i], spill_buf[i], rows, hipMemcpyDeviceToDevice,
                           s),
            "unspill");
  }
  /// Called after every visit unit; yields at the group boundaries. `mid`:
  /// transient activations are live (inside a ubatch), so they are spilled
  /// around the yield.
  /// Returns true when it yielded (other sessions may then have used every
  /// scratch buffer that is not spilled).
  bool MaybeYield(YieldRun* y, bool mid) {
    if (y == nullptr || y->spec == nullptr)
      return false;
    ++y->done;
    if (y->spec->cancelled) {
      // Kernels run far behind their launches (a pass is queued in a few
      // milliseconds): keep one visit queued ahead of the device, so a
      // cancellation stops the pass within about two visits. The device
      // stays busy; the arithmetic is unchanged.
      Check(hipEventRecord(ev_visit[y->done & 1], s), "visit event");
      if (y->done >= 2)
        Check(hipEventSynchronize(ev_visit[(y->done - 1) & 1]), "visit wait");
      bool stop = true;
      try {
        stop = y->spec->cancelled();
      } catch (...) {
      }
      if (stop) {
        // No queued work of this pass may outlive it: the next Forward reuses
        // the scratch (both streams).
        Check(hipStreamSynchronize(s), "cancel sync");
        Check(hipStreamSynchronize(ps), "cancel sync");
        throw PrefillCancelled();
      }
    }
    const std::size_t g = y->spec->groups;
    if (!y->spec->yield || g < 2 || y->done >= y->total || y->k >= g)
      return false;
    if (y->done < (y->k * y->total + g - 1) / g)
      return false;
    while (y->k < g && (y->k * y->total + g - 1) / g <= y->done)
      ++y->k;
    const int saved_T = T, saved_pos0 = pos0, saved_nblocks = nblocks;
    auto* const saved_cps = ubatch_cps;
    ubatch_cps = nullptr;
    if (mid)
      Spill();
    // The decode graphs run on another (non-blocking) stream and share scratch
    // (expert routing, logits) with this stream: drain it before the lock is
    // released.
    Check(hipStreamSynchronize(s), "yield sync");
    Check(hipStreamSynchronize(ps), "yield sync");
    y->lock->unlock();  // the decode round of other sessions takes the engine
                        // mutex
    try {
      y->spec->yield();
    } catch (...) {
      y->lock->lock();
      ubatch_cps = saved_cps;
      throw;
    }
    y->lock->lock();
    T = saved_T;
    pos0 = saved_pos0;
    nblocks = saved_nblocks;
    ubatch_cps = saved_cps;
    if (mid) {
      Unspill();
      // The dense-GEMM work items are per ubatch and shared: another session's
      // Forward replaced them.
      UploadDenseItems();
    }
    return true;
  }
  // ---- end layered prefill ----

  float* NewBuf(std::size_t floats) {
    auto* p = static_cast<float*>(AllocDevice(floats * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }
  void* NewRaw(std::size_t bytes) {
    void* p = AllocDevice(bytes, "scratch");
    scratch_allocs.push_back(p);
    return p;
  }
  int* NewInts(std::size_t n) {
    auto* p = static_cast<int*>(AllocDevice(n * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }

  /// Destroys every captured decode and verification graph; later steps
  /// capture them again.
  void DropGraphs() {
    for (auto& g : graphs)
      (void)hipGraphExecDestroy(g.second);
    graphs.clear();
    for (auto& g : vgraphs)
      (void)hipGraphExecDestroy(g.second);
    vgraphs.clear();
    failed_graphs.clear();
  }

  void SelectDecodeSlots(Session* session) {
    static const bool enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_SLOT_TABLE_DIRECT", true);
    const auto* next = enabled && session != nullptr
                           ? static_cast<const fs::SlotEntry*>(session->tbl_)
                           : nullptr;
    float* banks = session ? session->loop_banks_ : nullptr;
    const auto summary_owner = shared_kv_summary && session ? session->key_summary_owner_ : 0;
    if (next != direct_slots || banks != direct_loop_owner ||
        summary_owner != sparse_kv_summary_owner) {
      // グラフはスロット表のアドレスを保持する。
      DropGraphs();
      direct_slots = next;
      direct_loop_owner = banks;
      sparse_kv_summary_owner = summary_owner;
      if (summary_owner != 0)
        for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit)
          active_key_summary[visit] = session->slots_[visit].key_summary;
      ResetSparseSelection();
    }
    direct_loop_output = nullptr;
    if (banks != nullptr) {
      const auto stride = kMaxB * Drafter::kLoopFeatureFloats;
      direct_loop_output =
          session->draft_.loop_features < banks + stride ? banks + stride : banks;
    }
  }

  struct SlotCopyBatch {
    Session* const* sessions;
    const int* row_counts;  // 通常デコードでは各セッションに1行。
    int session_count;
  };
  bool slot_gather_by_copy_count = false;
  std::size_t adaptive_slot_gathers = 0;
  std::size_t adaptive_slot_copies_saved = 0;

  /// グラフ起動前に、直接参照できないスロット表を共通領域へ展開する。
  int PrepareDecodeSlotTables(const SlotCopyBatch& batch) {
    if (direct_slots != nullptr)
      return 0;
    const auto row_count = [&](int session) {
      return batch.row_counts == nullptr ? 1 : batch.row_counts[session];
    };
    static const bool gather_enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_SLOT_TABLE_GATHER", true);
    int copies = 0;
    if (slot_gather_by_copy_count && batch.session_count > 1)
      for (int g = 0; g < batch.session_count; ++g)
        copies += row_count(g);
    // 2リクエストの単独生成には追加カーネルを発行しない。
    constexpr int kGatherMinCopies = 4;
    const bool use_gather = slot_gather_by_copy_count ? copies >= kGatherMinCopies
                                                      : gather_enabled;
    if (use_gather && batch.session_count > 1) {
      static_assert(Engine::kMaxDecodeBatch <= fs::kMaxSlotGatherSessions);
      static_assert(Engine::kMaxBatchVerifyRows <= fs::kMaxSlotGatherSessions);
      fs::SlotTableGather gather{};
      for (int g = 0, first = 0; g < batch.session_count; ++g) {
        const int rows = row_count(g);
        gather.sessions[g] = {
            static_cast<const fs::SlotEntry*>(batch.sessions[g]->tbl_), first, rows};
        first += rows;
      }
      // ポインタはこの起動だけに渡す。グラフは従来どおり固定のd_tblを読む。
      fs::GatherSlotTables(ds, d_tbl, gather, batch.session_count);
      if (slot_gather_by_copy_count) {
        ++adaptive_slot_gathers;
        adaptive_slot_copies_saved += static_cast<std::size_t>(copies - 1);
      }
      return 1;
    }
    int row = 0;
    for (int g = 0; g < batch.session_count; ++g)
      for (int j = 0; j < row_count(g); ++j, ++row)
        Check(hipMemcpyAsync(d_tbl + row * fs::kDecodeSlotVisits,
                             batch.sessions[g]->tbl_,
                             fs::kDecodeSlotVisits * sizeof(fs::SlotEntry),
                             hipMemcpyDeviceToDevice, ds),
              "slot table");
    return row;
  }

  static bool DirectLoopFeatures() {
    static const bool enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_LOOP_FEATURE_DIRECT", true);
    return enabled;
  }

  float* DecodeLoopFeatures() const {
    return direct_loop_output ? direct_loop_output : d_loop_feat;
  }

  int LoopGraphKey() const {
    return direct_loop_output != nullptr && direct_loop_output != direct_loop_owner
               ? (1 << 27) : 0;
  }

  ~Impl() {
    if (shared_kv_summary)
      std::fprintf(stderr, "inkling2: shared K summaries decode_reused=%zu decode_built=%zu\n",
                   shared_kv_decode_reused, shared_kv_decode_scanned);
    if (prefill_k_summary_write)
      std::fprintf(stderr, "inkling2: fused K summaries blocks=%zu\n",
                   prefill_k_summary_fused_blocks);
    if (prefill_far_kv_trace && sparse_kv_select_reuse) {
      fs::SparseKvSelectionCounts counts{};
      bool valid = true;
      for (const auto* state : sparse_kv_select_history)
        if (state != nullptr)
          valid &= fs::ReadSparseKvSelectionCounts(state, counts);
      if (valid)
        std::fprintf(stderr, "inkling2: sparse K selection reused=%llu rescored=%llu "
                             "comparable=%llu unchanged=%llu\n",
                     static_cast<unsigned long long>(counts.reused),
                     static_cast<unsigned long long>(counts.rescored),
                     static_cast<unsigned long long>(counts.comparable),
                     static_cast<unsigned long long>(counts.unchanged));
    }
    if (prefill_far_v_counts != nullptr) {
      std::array<unsigned, 4> counts{};
      if (hipMemcpy(counts.data(), prefill_far_v_counts, sizeof(counts),
                    hipMemcpyDeviceToHost) == hipSuccess)
        std::fprintf(stderr, "inkling2: far V trials=%u dropped=%u tile_loads=%u v8_loads=%u\n",
                     counts[0], counts[1], counts[2], counts[3]);
    }
    if (ifcache_ready_message_overlap)
      std::fprintf(stderr, "inkling2: ready-message-overlap steps=%zu\n",
                   ready_message_overlap_steps);
    if (slot_gather_by_copy_count)
      std::fprintf(stderr, "inkling2: adaptive-slot-gather launches=%zu copies_saved=%zu\n",
                   adaptive_slot_gathers, adaptive_slot_copies_saved);
    if (sparse_verify_share_adaptive)
      std::fprintf(stderr,
                   "inkling2: sparse-share-adaptive width64_attempts=%zu width64_bypasses=%zu\n",
                   sparse_share_adaptive_attempts, sparse_share_adaptive_bypasses);
    if (sparse_decode_mandatory)
      std::fprintf(stderr,
                   "inkling2: sparse-mandatory steps=%zu pinned_extra_blocks=%zu dense_fallbacks=%zu\n",
                   sparse_mandatory_steps, sparse_mandatory_blocks,
                   sparse_mandatory_fallbacks);
    if (ifcache_verify_attn_grid_budget)
      std::fprintf(stderr, "inkling2: verify-grid-budget steps=%zu saved_splits=%zu\n",
                   verify_grid_budget_steps, verify_grid_budget_saved_splits);
    if (ifcache_verify_history_depth_bands) {
      std::fprintf(stderr,
                   "inkling2: verify-history-depth-bands steps=%zu,%zu,%zu,%zu\n",
                   verify_history_band_steps[0], verify_history_band_steps[1],
                   verify_history_band_steps[2], verify_history_band_steps[3]);
    }
    if (e4m3_text_copy_min_rows != 0)
      std::fprintf(stderr,
                   "inkling2: e4m3-text-copy fp16_decode_steps=%zu "
                   "fp16_verify_steps=%zu e4m3_verify_steps=%zu\n",
                   text_copy_fp16_decode_steps, text_copy_fp16_verify_steps,
                   text_copy_e4m3_verify_steps);
    if (approx_decode_dense_qk_int8)
      std::fprintf(stderr, "inkling2: dense-int8-qk decode_steps=%zu verify_steps=%zu\n",
                   dense_int8_qk_decode_steps, dense_int8_qk_verify_steps);
    if (ifcache_narrow_projection != NarrowProjectionMode::kOff)
      std::fprintf(stderr, "inkling2: narrow-projection qkv_launches=%zu output_launches=%zu\n",
                   narrow_qkv_projection_launches, narrow_output_projection_launches);
    if (ifcache_verify_q8_split_quant)
      std::fprintf(stderr, "inkling2: verify-q8-split-quant built_projections=%zu\n",
                   q8_split_quant_builds);
    if (ifcache_verify_cross_pass_projection)
      std::fprintf(stderr, "inkling2: cross-pass-projection earlier_prefetch_steps=%zu\n",
                   cross_pass_projection_steps);
    if (ifcache_verify_narrow_commit)
      std::fprintf(stderr, "inkling2: narrow-commit fused_steps=%zu overlap_steps=%zu\n",
                   narrow_commit_steps, narrow_commit_overlap_steps);
    if (ifcache_decode_narrow_attn == NarrowAttentionMode::kVerify3And8)
      std::fprintf(stderr, "inkling2: narrow-attn-scope width3_steps=%zu width8_steps=%zu\n",
                   narrow_attention_width3_steps, narrow_attention_width8_steps);
    if (certified_w3_head_counters != nullptr) {
      std::array<unsigned, fs::kCertifiedW3HeadCounterCount> counts{};
      if (hipMemcpy(counts.data(), certified_w3_head_counters, sizeof(counts),
                    hipMemcpyDeviceToHost) == hipSuccess)
        std::fprintf(stderr, "inkling2: certified-w3-head attempts=%u fallbacks=%u "
                             "rescored_rows=%u masked_fallbacks=%u\n",
                     counts[0], counts[1], counts[2], counts[3]);
    }
    for (auto& g : graphs)
      (void)hipGraphExecDestroy(g.second);
    for (auto& g : vgraphs)
      (void)hipGraphExecDestroy(g.second);
    if (ds)
      (void)hipStreamDestroy(ds);
    if (ps)
      (void)hipStreamDestroy(ps);
    if (dps)
      (void)hipStreamDestroy(dps);
    for (hipEvent_t e : {ev_pf, ev_pfj})
      if (e)
        (void)hipEventDestroy(e);
    if (h_amax)
      (void)hipHostFree(h_amax);
    if (h_rows)
      (void)hipHostFree(h_rows);
    if (h_ls_temp)
      (void)hipHostFree(h_ls_temp);
    if (h_ls_minp)
      (void)hipHostFree(h_ls_minp);
    if (h_ls_u)
      (void)hipHostFree(h_ls_u);
    if (h_ls_out)
      (void)hipHostFree(h_ls_out);
    if (ev_fork)
      (void)hipEventDestroy(ev_fork);
    if (ev_join)
      (void)hipEventDestroy(ev_join);
    for (hipEvent_t e :
         {ev_bank, ev_msg[0], ev_msg[1], ev_visit[0], ev_visit[1],
          ev_loop_ready, ev_loop_projected, ev_decode_msg_fork, ev_decode_msg_join})
      if (e)
        (void)hipEventDestroy(e);
    for (void* p : scratch_allocs)
      (void)hipFree(p);
  }

  [[nodiscard]] std::size_t FirstW3AttentionLayer() const {
    const auto count = static_cast<std::size_t>(cfg->n_phys);
    return count - std::min(count, static_cast<std::size_t>(decode_w3_attention_tail_layers));
  }

  void InitDecodeW3Attention() {
    if (decode_w3_projection_mask == 0 && !decode_w3_output)
      return;
    std::size_t bytes = 0;
    int matrices = 0;
    const auto pack = [&](const TensorRef& weight, int columns) {
      const int rows = static_cast<int>(weight.ne[1]);
      constexpr int kProjectionRowsPerBlock = 32;
      if (!IsType(weight, kk::kTQ8_0) || weight.ne[0] != columns ||
          rows <= 0 || rows % kProjectionRowsPerBlock != 0)
        throw std::invalid_argument("inkling2: W3 attention requires aligned Q8_0 projections");
      const auto packed_bytes = fs::DenseW3Bytes(rows, columns);
      auto* packed = NewRaw(packed_bytes);
      fs::PackDenseW3Q8(s, D(weight), packed, rows, columns);
      bytes += packed_bytes;
      ++matrices;
      return std::pair{packed, packed_bytes};
    };
    const auto first = FirstW3AttentionLayer();
    for (std::size_t i = first; i < cfg->n_phys; ++i) {
      const auto& weights = w->layers[i];
      auto& fast = lf[i];
      if (decode_w3_projection_mask != 0 && !fast.proj)
        throw std::invalid_argument("inkling2: W3 Q/K/V requires a Q8_0 attention layer");
      const std::array projections{&weights.attn_q, &weights.attn_gate, &weights.attn_rel,
                                   &weights.attn_k, &weights.attn_v};
      for (std::size_t j = 0; j < projections.size(); ++j)
        if (decode_w3_projection_mask & (1u << j))
          fast.decode_w3_projection[j] = pack(*projections[j], kEmbd).first;
      fast.decode_w3_projection_mask = decode_w3_projection_mask;
      if (decode_w3_output) {
        const auto [packed, packed_bytes] = pack(weights.attn_output, kQ);
        fast.decode_w3_output = packed;
        fast.decode_w3_output_bytes = packed_bytes;
      }
    }
    eng->weight_bytes_ += bytes;
    std::fprintf(stderr, "inkling2: decode W3 attention matrices=%d mask=%u output=%d "
                         "packed_bytes=%zu first_layer=%zu max_rows=%d\n",
                 matrices, decode_w3_projection_mask, decode_w3_output, bytes,
                 first, decode_w3_attention_max_rows);
  }

  void InitDecodeQ2() {
    if (!decode_q2_q8_experts && !decode_q2_narrow_output)
      return;
    constexpr std::size_t kQ8PairBytes = 68;
    constexpr std::size_t kNvfp4BlockBytes = 36;
    constexpr std::size_t kNvfp4Fragments = 4;
    struct Bytes {
      std::size_t q8 = 0;
      std::size_t packed = 0;
      int layers = 0;
    };
    Bytes experts, output;
    const auto pack = [&](const TensorRef& weights, Bytes& total) {
      if (weights.size_bytes == 0 || weights.ne[0] % 64 != 0 ||
          weights.size_bytes % kQ8PairBytes != 0)
        throw std::invalid_argument("inkling2: Q2 requires whole Q8_0 rows");
      const std::size_t blocks = weights.size_bytes / kQ8PairBytes;
      const auto bytes = blocks * kNvfp4BlockBytes;
      auto* packed = NewRaw(bytes);
      fs::QuantizeQ8Nvfp4(s, D(weights), packed, blocks * kNvfp4Fragments);
      total.q8 += weights.size_bytes;
      total.packed += bytes;
      return std::pair{packed, bytes};
    };
    for (std::size_t i = 0; i < cfg->n_phys; ++i) {
      auto& fast = lf[i];
      const auto& layer = w->layers[i];
      if (decode_q2_q8_experts && fast.moe == fs::kFmtQ8) {
        const auto [gate, bytes] = pack(layer.ffn_gate_up_exps, experts);
        fast.decode_q2_gate = gate;
        fast.decode_q2_down = pack(layer.ffn_down_exps, experts).first;
        fast.decode_q2_gate_expert_bytes = bytes / cfg->n_expert;
        ++experts.layers;
      }
      if (decode_q2_narrow_output && fast.oproj) {
        const auto [attention, bytes] = pack(layer.attn_output, output);
        fast.decode_q2_output = attention;
        fast.decode_q2_output_bytes = bytes;
        ++output.layers;
      }
    }
    if (decode_q2_q8_experts && experts.layers == 0)
      throw std::invalid_argument("inkling2: Q2 requires at least one Q8_0 expert layer");
    if (decode_q2_narrow_output && output.layers == 0)
      throw std::invalid_argument("inkling2: Q2 requires a Q8_0 attention output layer");
    Check(hipStreamSynchronize(s), "prepare Q2 decode weights");
    eng->weight_bytes_ += experts.packed + output.packed;
    if (experts.layers != 0)
      std::fprintf(stderr, "inkling2: decode Q2 Q8 expert layers=%d source_bytes=%zu packed_bytes=%zu\n",
                   experts.layers, experts.q8, experts.packed);
    if (output.layers != 0)
      std::fprintf(stderr, "inkling2: decode Q2 narrow output layers=%d source_bytes=%zu packed_bytes=%zu\n",
                   output.layers, output.q8, output.packed);
  }

  void InitDecodeW3() {
    if (decode_w3_directory.empty())
      return;
    if (cfg->n_phys != w3x::kLayers || cfg->n_expert != w3x::kExperts ||
        cfg->n_ff_expert != w3x::kFf || cfg->n_expert_used != 8)
      throw std::invalid_argument(
          "inkling2: W3X expert architecture mismatch; use Inkling-2-Mini");
    static_assert(kEmbd == w3x::kHidden);
    const auto entries = w3x::ReadManifest(decode_w3_directory);
    std::size_t w3_bytes = 0;
    int nibble_layers = 0;
    const auto upload = [&](const w3x::Matrix& matrix) {
      const auto factor_bytes = matrix.factors.size() * sizeof(float);
      auto* rows = NewRaw(matrix.rows.size());
      auto* factors = static_cast<float*>(NewRaw(factor_bytes));
      Check(hipMemcpy(rows, matrix.rows.data(), matrix.rows.size(), hipMemcpyHostToDevice),
            "upload W3X codes and scales");
      Check(hipMemcpy(factors, matrix.factors.data(), factor_bytes, hipMemcpyHostToDevice),
            "upload W3X factors");
      w3_bytes += matrix.rows.size() + factor_bytes;
      return W3Weights{rows, factors};
    };
    for (int i = 0; i < w3x::kLayers; ++i) {
      auto& fast = lf[i];
      const bool nibble = w3x_nibble_mode == W3xNibbleMode::kAll ||
                          (w3x_nibble_mode == W3xNibbleMode::kQ8Layers &&
                           fast.moe == fs::kFmtQ8);
      const auto layout = nibble ? w3x::RowLayout::kNvfp4 : w3x::RowLayout::kPacked3;
      const auto layer = w3x::ReadLayer({decode_w3_directory, i, entries[i]}, layout);
      fast.decode_w3_gate = upload(layer.gate_up);
      fast.decode_w3_down = upload(layer.down);
      fast.decode_w3_gate_expert_bytes = layer.gate_up.rows.size() / w3x::kExperts;
      fast.decode_w3_format = nibble ? fs::kFmtNvfp4
                            : w3x_register_unpack ? fs::kFmtW3xRegister : fs::kFmtW3x;
      nibble_layers += nibble;
    }
    eng->weight_bytes_ += w3_bytes;
    std::fprintf(stderr, "inkling2: decode W3X loaded layers=%d bytes=%zu nibble_layers=%d\n",
                 w3x::kLayers, w3_bytes, nibble_layers);
  }

  void Init(Engine* e) {
    eng = e;
    cfg = &e->weights_.config;
    w = &e->weights_;
    if (sparse_kv_budget != 0) {
      sparse_kv_blocks = static_cast<int>(
          (e->max_context_ + fs::kSparseKvBlock - 1) / fs::kSparseKvBlock);
      for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit) {
        const int phys = visit < 24 ? visit : 6 + (visit - 24) % 12;
        if (cfg->global_layer[phys]) {
          if (!shared_kv_summary)
            sparse_kv_summary[visit] = NewRaw(
                static_cast<std::size_t>(sparse_kv_blocks) * fs::kSparseKvSummaryBytesPerBlock);
          if (sparse_kv_select_reuse)
            sparse_kv_select_history[visit] =
                NewRaw(fs::SparseKvSelectionStateBytes(sparse_kv_blocks));
        }
      }
      if (sparse_kv_select_reuse || sparse_kv_select_compact)
        sparse_kv_prepared_query = NewRaw(fs::SparseKvPreparedQueryBytes());
      const auto rows =
          sparse_verify && !sparse_decode_only_with_verify ? VerifyRowLimit() : 1;
      sparse_kv_mask = NewInts(static_cast<std::size_t>(rows) * 8 * sparse_kv_blocks);
      if (sparse_verify_share &&
          (!sparse_verify_share_adaptive || sparse_kv_budget == kAdaptiveSparseShareBudget))
        sparse_kv_share_jobs = NewInts(
            fs::SparseKvVerifyShareScratchWords(sparse_kv_budget, sparse_verify_share_adaptive));
    }
    U = static_cast<int>(e->ubatch_);
    const std::size_t u = static_cast<std::size_t>(U);
    if (prefill_far_kv_map_capacity != 0) {
      const auto blocks = e->max_context_ / fs::kSparseKvBlock;
      for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit) {
        const int phys = visit < 24 ? visit : 6 + (visit - 24) % 12;
        if (cfg->global_layer[phys] && !shared_kv_summary && blocks != 0) {
          const auto bytes = blocks * fs::kSparseKvSummaryBytesPerBlock;
          prefill_far_kv_summaries[visit] = NewRaw(bytes);
          if (prefill_far_kv_subblock_boundary != 0)
            prefill_far_kv_subblock_summaries[visit] =
                NewRaw(bytes * fs::kPrefillFarKvSubblocksPerBlock);
        }
      }
      const auto tiles = (u + fs::kPrefillFarKvQueryRows - 1) / fs::kPrefillFarKvQueryRows;
      const int units = prefill_far_kv_subblock_boundary != 0 ? fs::kPrefillFarKvSubblocksPerBlock : 1;
      prefill_far_kv_map = NewInts(tiles * 8 * (1 + units * prefill_far_kv_map_capacity));
    }
    if (prefill_k_summary_write)
      prefill_k_summary_tiles = NewRaw((u / fs::kPrefillKSummaryTileRows) *
                                        fs::kSparseKvSummaryBytesPerBlock);
    if (prefill_far_kv_trace && (prefill_far_v_drop != 0.f || prefill_far_v8_protected != 0)) {
      prefill_far_v_counts = static_cast<unsigned*>(NewRaw(4 * sizeof(unsigned)));
      Check(hipMemset(prefill_far_v_counts, 0, 4 * sizeof(unsigned)), "far V trace init");
    }
    if (e->approx_prefill_far_near()) {
      constexpr std::size_t kPrefillHeads = 24;
      // 各クエリ・ヘッドの遠方部分出力、最大スコア、分母。
      prefill_far_partial = NewBuf(u * (kQ + 2 * kPrefillHeads));
    }
    cur = NewBuf(u * kEmbd);
    cp_conv = NewBuf(Engine::kMaxPassCheckpoints * kCpConvFloats);
    prelude = NewBuf(u * kEmbd);
    bankout = NewBuf(u * kEmbd);
    for (auto& b : spill_buf)
      b = NewBuf(u * kEmbd);  // layered prefill spill area
    for (auto& b : blocks)
      b = NewBuf(u * kEmbd);
    for (auto& b : bank)
      b = NewBuf(u * kEmbd);
    mixed = NewBuf(u * 3 * kEmbd);
    for (auto& b : ctl)
      b = NewBuf(u * kEmbd);
    for (auto& b : in)
      b = NewBuf(u * kEmbd);
    msgs = NewBuf(u * 4 * kEmbd);
    msgs_next = NewBuf(u * 4 * kEmbd);
    minv[0] = NewBuf(u * 4);
    minv[1] = NewBuf(u * 4);
    xinv = NewBuf(u * 3);
    gbuf = NewBuf(u * 2 * kEmbd);
    gate64 = NewBuf(u * 64 * 3);
    gainb = NewBuf(u * kEmbd);
    forgetb = NewBuf(u * kEmbd);
    Qb = NewBuf(u * kQ);
    Kb = NewBuf(u * kKV);
    Vb = NewBuf(u * kKV);
    Rb = NewBuf(u * kRel);
    Gb = NewBuf(u * kQ);
    Sb = NewBuf(u * 24);
    Ob = NewBuf(u * kQ);
    AOp = NewBuf(u * kEmbd);
    AO = NewBuf(u * kEmbd);
    h = NewBuf(u * kEmbd);
    hn = NewBuf(u * kEmbd);
    mixf = NewBuf(u * kEmbd);
    rlog = NewBuf(u * 128);
    wts = NewBuf(u * 8);
    dynK = NewBuf(u * 32);
    dynV = NewBuf(u * 32);
    gu = NewBuf(u * 8 * 2 * 1152);
    act = NewBuf(u * 8 * 1152);
    ye = NewBuf(u * 8 * kEmbd);
    moe = NewBuf(u * kEmbd);
    ids_d = NewInts(u * 8);
    tok_d = NewInts(u);
    off_d = NewInts(129);
    sorted_d = NewInts(u * 8);
    // Same buffer serves the 64-row prefill chunks and one verification.
    logits_d = NewBuf(static_cast<std::size_t>(
                          std::max(kLogitChunk, VerifyRowLimit())) *
                      cfg->n_vocab_text);
    // message queries of the core layers, [4][2304] each, one core layer after
    // the other (a decode pass mixes all of them in one launch)
    msgq_all = NewBuf(static_cast<std::size_t>(cfg->CoreLen()) * 4 * kEmbd);
    for (std::uint32_t il = cfg->core_start; il < cfg->core_end; ++il) {
      float* q =
          msgq_all + static_cast<std::size_t>(il - cfg->core_start) * 4 * kEmbd;
      msgq[il] = q;
      for (int st = 0; st < kStreams; ++st)
        Check(hipMemcpy(q + st * kEmbd, dw.Ptr(w->layers[il].msg_query[st]),
                        kEmbd * 4, hipMemcpyDeviceToDevice),
              "msg query copy");
    }
    InitDecode();
  }

  static bool IsType(const TensorRef& t, int ty) {
    return static_cast<int>(t.type) == ty;
  }
  static bool SmallType(const TensorRef& t) {
    const int ty = static_cast<int>(t.type);
    return ty == kk::kTF32 || ty == kk::kTF16 || ty == kk::kTBF16;
  }

  void InitPrefillMoeP4() {
    if (cfg->n_expert != fs::kMoePrefillExperts || cfg->n_expert_used != 8)
      throw std::invalid_argument("inkling2: P4 requires 128 experts and top 8");
    int layer = prefill_moe_gu_weight_layer;
    if (layer < 0) {
      for (std::uint32_t i = cfg->core_start; i < cfg->core_end; ++i) {
        if (lf[i].moe == fs::kFmtNvfp4) {
          layer = static_cast<int>(i);
          break;
        }
      }
    }
    if (layer < 0 || lf.at(static_cast<std::size_t>(layer)).moe != fs::kFmtNvfp4)
      throw std::invalid_argument("inkling2: P4 requires an NVFP4 physical layer");
    const auto index = static_cast<std::size_t>(layer);
    prefill_moe_p4_layer = layer;
    if (approx_prefill_moe_p4_gate_up) {
      const auto bytes = fs::MoeGuInt4WeightBytes(cfg->n_expert);
      auto* packed = NewRaw(bytes);
      fs::MoeGuPrepareInt4Weight(s, D(w->layers[index].ffn_gate_up_exps), packed,
                               cfg->n_expert);
      lf[index].prefill_moe_gu_p4_weight = packed;
      std::fprintf(stderr, "inkling2: prefill-moe-int4 gate/up prepared layer=%d bytes=%zu\n",
                   layer, bytes);
    }
    if (approx_prefill_moe_p4_down) {
      const auto bytes = fs::MoeDownInt4WeightBytes(cfg->n_expert);
      auto* packed = NewRaw(bytes);
      fs::MoeDownPrepareInt4Weight(s, D(w->layers[index].ffn_down_exps), packed,
                                  cfg->n_expert);
      lf[index].prefill_moe_down_p4_weight = packed;
      std::fprintf(stderr, "inkling2: prefill-moe-int4 down prepared layer=%d bytes=%zu\n",
                   layer, bytes);
    }
    Check(hipStreamSynchronize(s), "prepare P4 expert projection");
  }

  void InitDecode() {
    {
      const std::size_t u = static_cast<std::size_t>(U);
      p_iq16 = NewRaw(u * kEmbd * 2);
      p_ik16 = NewRaw(u * kEmbd * 2);
      p_iv16 = NewRaw(u * kEmbd * 2);
      p_ob16 = NewRaw(u * kQ * 2);
      p_h16 = NewRaw(u * kEmbd * 2);
      p_act16 = NewRaw(u * 8 * 1152 * 2);
      if (approx_prefill_moe_p4_gate_up)
        prefill_moe_p4_activation = NewRaw(fs::MoeGuInt4ActBytes(U));
      if (approx_prefill_moe_p4_down)
        prefill_moe_p4_down_activation = NewRaw(
            fs::MoeDownInt4ActBytes(U * static_cast<int>(cfg->n_expert_used)));
      p_qn16 = NewRaw(u * kQ * 2);
      p_rn = NewBuf(u * kRel);
      moe_max_items = static_cast<int>(u * 8 / 32 + 128 + 8);
      mws.cnt = NewInts(128);
      mws.goff = NewInts(129);
      mws.fill = NewInts(128);
      mws.nitems = NewInts(1);
      mws.item_e = NewInts(moe_max_items);
      mws.item_start = NewInts(moe_max_items);
      mws.item_n = NewInts(moe_max_items);
      mws.postok = NewInts(u * 8);
      mws.pair = NewInts(u * 8);
      mws.posw = NewBuf(u * 8);
      if (ifcache_prefill_moe_expert_batch)
        mws.batch_offsets = NewInts(fs::kMoePrefillExpertBatches + 1);
      if (ifcache_prefill_moe_expert_tail ||
          ifcache_prefill_moe_live_dispatch) {
        mws_tail = mws;
        mws_tail.nitems = NewInts(1);
        const int capacity = ifcache_prefill_moe_live_dispatch
                                 ? fs::kMoePrefillExperts
                                 : fs::kMoePrefillMaxTailItems;
        mws_tail.item_e = NewInts(capacity);
        mws_tail.item_start = NewInts(capacity);
        mws_tail.item_n = NewInts(capacity);
      }
      dn_nitems = NewInts(1);
      dn_ie = NewInts(u / 64 + 2);
      dn_is = NewInts(u / 64 + 2);
      dn_in = NewInts(u / 64 + 2);
      if (eng->prefill_final_live_rows()) {
        constexpr std::array final_item{1, 0, 0, kFinalPrefillRows};
        final_prefill_dense_item = NewInts(final_item.size());
        Check(hipMemcpy(final_prefill_dense_item, final_item.data(), sizeof(final_item),
                        hipMemcpyHostToDevice),
              "upload final prefill dense item");
      }
    }
    // Decode reads the router and loop-controller weights as BF16 when that
    // loses nothing (checkpoints store them in BF16; the GGUF widens them to
    // F32), otherwise as F32. Checked on the device so the host mapping is not
    // faulted back in.
    {
      unsigned* d_non_exact = reinterpret_cast<unsigned*>(NewInts(1));
      Check(hipMemsetAsync(d_non_exact, 0, sizeof(unsigned), s), "bf16 flag");
      auto check_t = [&](const TensorRef& t) {
        if (t.size_bytes == 0)
          return;
        if (static_cast<int>(t.type) != kk::kTF32) {
          ctl_half = false;
          return;
        }
        fs::CheckBf16Exact(s, DF(t), t.size_bytes / 4, d_non_exact);
      };
      for (std::uint32_t il = 0; il < 24 && ctl_half; ++il) {
        const LayerWeights& L = w->layers[il];
        check_t(L.ffn_gate_inp);
        for (const auto& c : L.loop) {
          check_t(c.down);
          check_t(c.gain);
          check_t(c.forget);
        }
      }
      if (ctl_half) {
        unsigned non_exact = 0;
        Check(hipMemcpyAsync(&non_exact, d_non_exact, sizeof(unsigned),
                             hipMemcpyDeviceToHost, s),
              "bf16 flag");
        Check(hipStreamSynchronize(s), "bf16 flag");
        if (non_exact != 0)
          ctl_half = false;
      }
    }
    if (ctl_half) {
      for (std::uint32_t il = 0; il < 24; ++il) {
        const LayerWeights& L = w->layers[il];
        MakeHalf(L.ffn_gate_inp);
        for (const auto& c : L.loop) {
          MakeHalf(c.down);
          MakeHalf(c.gain);
          MakeHalf(c.forget);
          MakeK4(c.gain);
          MakeK4(c.forget);
        }
      }
    }
    Check(hipStreamCreateWithFlags(&ds, hipStreamNonBlocking), "decode stream");
    Check(hipStreamCreateWithFlags(&ps, hipStreamNonBlocking), "side stream");
    Check(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "event");
    Check(hipStreamCreateWithFlags(&dps, hipStreamNonBlocking), "prefetch");
    Check(hipEventCreateWithFlags(&ev_pf, hipEventDisableTiming), "event");
    Check(hipEventCreateWithFlags(&ev_pfj, hipEventDisableTiming), "event");
    Check(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "event");
    for (hipEvent_t* e :
         {&ev_bank, &ev_msg[0], &ev_msg[1], &ev_visit[0], &ev_visit[1],
          &ev_loop_ready, &ev_loop_projected})
      Check(hipEventCreateWithFlags(e, hipEventDisableTiming), "event");
    if (ifcache_decode_message_overlap || ifcache_ready_message_overlap)
      for (hipEvent_t* e : {&ev_decode_msg_fork, &ev_decode_msg_join})
        Check(hipEventCreateWithFlags(e, hipEventDisableTiming), "decode message event");
    // Decode buffers are kMaxB tokens wide ([token][...]); a step of nb tokens
    // uses the first nb rows.
    const std::size_t B = VerifyRowLimit();
    d_cur = NewBuf(B * kEmbd);
    d_prelude = NewBuf(B * kEmbd);
    d_bankout = NewBuf(B * kEmbd);
    d_msgs = NewBuf(B * kSCtl * cfg->CoreLen());
    d_mixed = NewBuf(B * kSIn);
    d_ctl = NewBuf(B * kSCtl);
    d_in = NewBuf(B * kSIn);
    d_g64 = NewBuf(B * 4 * 64);
    d_proj = NewBuf(B * kSProj);
    d_sink = NewBuf(B * 24);
    d_dyn = NewBuf(B * 64);
    d_ob = NewBuf(B * kQ);
    d_ao = NewBuf(B * kEmbd);
    d_h = NewBuf(B * kEmbd);
    d_mixf = NewBuf(B * kEmbd);
    d_hn = NewBuf(B * kEmbd);
    d_moe = NewBuf(B * kEmbd);
    d_rlog = NewBuf(B * 128);
    d_wts8 = NewBuf(B * 8);
    d_act8 = NewBuf(B * 8 * 1152);
    // 広幅経路は複数の検証チャンクの部分結果を同時に保持する。
    const bool wide_attention_workspace =
        verify_attention_options.kv_history_wide ||
        (ifcache_verify_attn_chunk_batch &&
         verify_attention_chunk == kFiveGroupVerifyAttentionChunk &&
         ifcache_kv_group_rows == 5);
    const std::size_t attention_rows =
        (wide_attention_workspace || (sparse_verify && !sparse_decode_only_with_verify))
            ? B : verify_attention_chunk;
    d_ws_o = NewBuf(attention_rows * kMaxSplit * 8 * 12 * 128);
    d_ws_m = NewBuf(attention_rows * kMaxSplit * 8 * 12);
    d_ws_l = NewBuf(attention_rows * kMaxSplit * 8 * 12);
    for (auto& b : d_blk)
      b = NewBuf(B * kEmbd);
    d_moe_part = NewBuf(B * 8 * kEmbd);
    d_ids8 = NewInts(B * 8);
    d_qa = NewRaw(B * 3 * fs::kQaBytesPerVector);
    d_qs = NewBuf(B * 3 * fs::kQsFloatsPerVector);
    d_groups.sorted = NewInts(B * 8);
    d_groups.ue = NewInts(128);
    d_groups.ub = NewInts(128);
    d_groups.un = NewInts(128);
    d_groups.nd = NewInts(1);
    d_groups.qx = NewRaw(B * 8 * fs::kMoeQuantBytes);
    if (w3x_expert_wmma)
      d_groups.mma_groups = NewInts(1 + w3x::kExperts);
    if (ifcache_moe_gu_quant_min_rows > 0 &&
        (ifcache_moe_gu_quant_mode == 4 || ifcache_moe_gu_dense_groups)) {
      if (ifcache_moe_gu_quant_mode == 4)
        d_groups.fuse_gate = NewInts(3);
      d_groups.adaptive_qx = NewRaw(B * 8 * fs::kMoeQuantBytes);
      if (ifcache_moe_gu_dense_groups)
        d_groups.dense_fused_pair = static_cast<std::uint8_t*>(NewRaw(B * 8));
    }
    d_step = NewInts(4 * kMaxB + 2);  // trailing device prefix decision
    d_vcap =
        NewBuf(static_cast<std::size_t>(48) * kConvChannels * fs::kVerifyRows);
    d_feat = NewBuf(B * Drafter::kFeatureFloats);
    d_amax_ws = NewBuf(B * 64 * 2);
    d_amax = NewInts(B);
    Check(hipHostMalloc(reinterpret_cast<void**>(&h_amax), B * sizeof(int)),
          "pinned");
    Check(hipHostMalloc(reinterpret_cast<void**>(&h_rows),
                        B * cfg->n_vocab_text * sizeof(float)),
          "pinned");
    d_ls_temp = NewBuf(B);
    d_ls_minp = NewBuf(B);
    d_ls_u = static_cast<double*>(AllocDevice(B * sizeof(double), "ls u"));
    scratch_allocs.push_back(d_ls_u);
    d_ls_ws =
        static_cast<double*>(AllocDevice(B * 129 * sizeof(double), "ls ws"));
    scratch_allocs.push_back(d_ls_ws);
    d_ls_out = NewInts(B);
    Check(
        hipHostMalloc(reinterpret_cast<void**>(&h_ls_temp), B * sizeof(float)),
        "pinned");
    Check(
        hipHostMalloc(reinterpret_cast<void**>(&h_ls_minp), B * sizeof(float)),
        "pinned");
    Check(hipHostMalloc(reinterpret_cast<void**>(&h_ls_u), B * sizeof(double)),
          "pinned");
    Check(hipHostMalloc(reinterpret_cast<void**>(&h_ls_out), B * sizeof(int)),
          "pinned");
    d_counter = reinterpret_cast<unsigned*>(NewInts(B));
    Check(hipMemset(d_counter, 0, B * 4), "counter");
    d_ccnt = reinterpret_cast<unsigned*>(NewInts(B * 4));
    Check(hipMemset(d_ccnt, 0, B * 4 * 4), "controller counters");
    d_tbl = static_cast<fs::SlotEntry*>(
        AllocDevice(B * fs::kDecodeSlotVisits * sizeof(fs::SlotEntry),
                    "slot table"));
    scratch_allocs.push_back(d_tbl);
    if (IsPackedVerifyKvEnabled() || dense_kv_format != fs::DenseKvFormat::kOff)
      d_packed_verify_kv = static_cast<fs::PackedVerifyKv*>(
          NewRaw(48 * sizeof(fs::PackedVerifyKv)));
    if (dense_kv_format != fs::DenseKvFormat::kOff) {
      // 保存スロット順の全注意訪問をビット番号に対応させる。
      static_assert(fs::kDecodeSlotVisits < 64);
      int full_visit_count = 0;
      for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit) {
        const int physical = visit < 24 ? visit : 6 + (visit - 24) % 12;
        if (!cfg->global_layer[physical])
          continue;
        const auto visit_bit = std::uint64_t{1} << full_visit_count++;
        if (dense_mxfp8_visit_mask == 0 || (dense_mxfp8_visit_mask & visit_bit)) {
          dense_kv_visits.slot[dense_kv_visit_count++] = visit;
          dense_kv_packed_visits[visit] = true;
        }
      }
      if (dense_mxfp8_visit_mask >> full_visit_count) {
        throw std::invalid_argument(
            "inkling2: GUFO_INKLING2_APPROX_DECODE_MXFP8_VISITS selects a missing "
            "full-attention visit. Use a mask for the model's " +
            std::to_string(full_visit_count) + " visits.");
      }
    }
    const int ff = static_cast<int>(cfg->n_ff_expert);
    std::size_t decode_projection_bytes = 0;
    int decode_projection_layers = 0;
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      f.proj = IsType(L.attn_q, kk::kTQ8_0) && IsType(L.attn_k, kk::kTQ8_0) &&
               IsType(L.attn_v, kk::kTQ8_0) &&
               IsType(L.attn_gate, kk::kTQ8_0) &&
               IsType(L.attn_rel, kk::kTQ8_0);
      if (f.proj && decode_d_projection_layout) {
        // 同じ起動でたどる量子化行列を、128バイト境界で連続配置する。
        constexpr std::size_t alignment = 128;
        const std::array tensors{&L.attn_q, &L.attn_gate, &L.attn_rel,
                                 &L.attn_k, &L.attn_v};
        std::array<std::size_t, tensors.size()> offsets{};
        std::size_t bytes = 0;
        // 幅制限がある層は、対象外の幅で元のQ8配置を使う。
        const unsigned skip_q8_copy =
            il >= FirstW3AttentionLayer() && decode_w3_attention_max_rows >= VerifyRowLimit()
                ? decode_w3_projection_mask : 0u;
        for (std::size_t i = 0; i < tensors.size(); ++i) {
          if (skip_q8_copy & (1u << i))
            continue;
          offsets[i] = bytes;
          bytes += (tensors[i]->size_bytes + alignment - 1) & ~(alignment - 1);
        }
        auto* packed = static_cast<std::byte*>(NewRaw(bytes));
        for (std::size_t i = 0; i < tensors.size(); ++i) {
          if (skip_q8_copy & (1u << i))
            continue;
          Check(hipMemcpyAsync(packed + offsets[i], D(*tensors[i]),
                               tensors[i]->size_bytes, hipMemcpyDeviceToDevice, s),
                "prepare decode projection layout");
          f.decode_projection[i] = packed + offsets[i];
        }
        eng->weight_bytes_ += bytes;
        decode_projection_bytes += bytes;
        ++decode_projection_layers;
      }
      f.oproj = IsType(L.attn_output, kk::kTQ8_0);
      f.tiny = SmallType(L.attn_sink_proj) &&
               (!L.is_global || (SmallType(L.attn_k_conv_proj) &&
                                 SmallType(L.attn_v_conv_proj)));
      const int tg = static_cast<int>(L.ffn_gate_up_exps.type),
                td = static_cast<int>(L.ffn_down_exps.type);
      if (tg == td && kEmbd == 2304 && ff == 1152) {
        if (tg == kk::kTQ8_0)
          f.moe = fs::kFmtQ8;
        if (tg == kk::kTNVFP4)
          f.moe = fs::kFmtNvfp4;
      }
      // relative bias table: F32 [1024][16] -> f16 on device
      f.bt = AllocDevice(1024 * 16 * 2, "bias table");
      scratch_allocs.push_back(f.bt);
      fs::CvtF16(s, DF(L.attn_rel_bias), f.bt, 1024 * 16);
    }
    if (decode_d_projection_layout) {
      if (decode_projection_layers == 0)
        throw std::invalid_argument("inkling2: D projection layout requires Q8_0 attention projections");
      std::fprintf(stderr, "inkling2: D projection layout layers=%d bytes=%zu\n",
                   decode_projection_layers, decode_projection_bytes);
    }
    InitDecodeW3();
    InitDecodeQ2();
    InitDecodeW3Attention();
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      if (!f.tiny)
        continue;
      auto make = [&](const TensorRef& t, int rows) {
        auto* d = static_cast<float*>(
            AllocDevice(64 * 2304 * sizeof(float), "padded weights"));
        scratch_allocs.push_back(d);
        fs::PadRowsToF32(s, D(t), static_cast<int>(t.type), rows, 64, 2304, d);
        return d;
      };
      f.sink_f = make(L.attn_sink_proj, 24);
      if (L.is_global) {
        f.kconv_f = make(L.attn_k_conv_proj, 32);
        f.vconv_f = make(L.attn_v_conv_proj, 32);
      }
      f.tiny_pad = true;
    }
    Check(hipStreamSynchronize(s), "init decode weights");
    if (approx_prefill_moe_p4_gate_up || approx_prefill_moe_p4_down)
      InitPrefillMoeP4();
    if (prefill_moe_gu_weight_mode != fs::MoeGuWeightMode::kOff) {
      if (cfg->n_expert != fs::kMoePrefillExperts || cfg->n_expert_used != 8)
        throw std::invalid_argument("inkling2: prepared prefill gate/up requires 128 experts and top 8");
      auto layers = prefill_moe_packed_layers;
      if (layers.empty()) {
        int layer = prefill_moe_gu_weight_layer;
        if (layer < 0) {
          for (std::uint32_t i = cfg->core_start; i < cfg->core_end; ++i) {
            if (lf[i].moe == fs::kFmtNvfp4) {
              layer = static_cast<int>(i);
              break;
            }
          }
        }
        if (layer >= 0)
          layers.push_back(layer);
      }
      if (layers.empty() || std::any_of(layers.begin(), layers.end(), [&](int layer) {
            return lf.at(static_cast<std::size_t>(layer)).moe != fs::kFmtNvfp4;
          }))
        throw std::invalid_argument("inkling2: choose a supported NVFP4 MoE layer for prepared gate/up");
      if (approx_prefill_moe_p4_gate_up)
        std::erase(layers, prefill_moe_p4_layer);
      const auto bytes = fs::MoeGuPreparedWeightBytes(prefill_moe_gu_weight_mode,
                                                      cfg->n_expert);
      const auto start = std::chrono::steady_clock::now();
      for (int layer : layers)
        lf[static_cast<std::size_t>(layer)].prefill_moe_gu_weight = NewRaw(bytes);
      for (int layer : layers) {
        const auto index = static_cast<std::size_t>(layer);
        fs::MoeGuPrepareWeight(s, prefill_moe_gu_weight_mode,
                              D(w->layers[index].ffn_gate_up_exps),
                              lf[index].prefill_moe_gu_weight, cfg->n_expert,
                              prefill_moe_gu_tuning);
        std::fprintf(stderr, "inkling2: prefill-moe-gu-prepare layer=%d bytes=%zu\n",
                     layer, bytes);
      }
      Check(hipStreamSynchronize(s), "prepare prefill gate/up weight");
      const double elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      std::fprintf(stderr, "inkling2: prefill-moe-gu-prepare layers=%zu ms=%.3f\n",
                   layers.size(), elapsed_ms);
    }
    if (decode_w3_directory.empty() &&
        (ifcache_decode_nvfp4_down_pack || profile_decode_nvfp4)) {
      int layer = decode_nvfp4_down_pack_layer;
      if (layer < 0) {
        for (std::uint32_t i = cfg->core_start; i < cfg->core_end; ++i) {
          if (lf[i].moe == fs::kFmtNvfp4) {
            layer = static_cast<int>(i);
            break;
          }
        }
      }
      if (layer < 0 || lf.at(static_cast<std::size_t>(layer)).moe != fs::kFmtNvfp4)
        throw std::invalid_argument("inkling2: choose an NVFP4 MoE layer for prepared decode down");
      decode_nvfp4_down_pack_layer = layer;
    }
    if (decode_w3_directory.empty() && ifcache_decode_nvfp4_down_pack) {
      const int layer = decode_nvfp4_down_pack_layer;
      const auto& weight = w->layers[static_cast<std::size_t>(layer)].ffn_down_exps;
      const auto start = std::chrono::steady_clock::now();
      const bool half_scales = ifcache_decode_nvfp4_down_pack_fp16;
      const auto bytes = fs::MoeDownPreparedNvfp4Bytes(weight.size_bytes, half_scales);
      auto* prepared = NewRaw(bytes);
      fs::MoeDownPrepareNvfp4(s, D(weight), prepared, weight.size_bytes, half_scales);
      Check(hipStreamSynchronize(s), "prepare decode NVFP4 down weight");
      lf[static_cast<std::size_t>(layer)].decode_nvfp4_down_pack = prepared;
      const double elapsed = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      std::fprintf(stderr,
                   "inkling2: decode-nvfp4-down-prepare layer=%d bytes=%zu scales=%s ms=%.3f\n",
                   layer, bytes, half_scales ? "fp16" : "ue4m3", elapsed);
    }
    head_fast = IsType(w->output, kk::kTQ8_0);
    if (ifcache_head_tile_argmax && head_fast && ifcache_head_mma_rows > 0)
      d_head_tile_max = NewBuf(
          fs::HeadTileMaxFloats(VerifyRowLimit(), static_cast<int>(cfg->n_vocab_text)));
    if (approx_head_int4 && !head_fast)
      throw std::runtime_error(
          "inkling2: INT4 output head requires Q8_0 output weights; "
          "disable GUFO_INKLING2_APPROX_HEAD_INT4 for this model");
    if ((approx_head_two_stage || approx_head_int4) && head_fast) {
      const int vocab = static_cast<int>(cfg->n_vocab_text);
      approx_head_weights = NewRaw(fs::ApproxHeadBytes(vocab));
      if (approx_head_two_stage) {
        approx_head_exact = NewBuf(fs::kApproxHeadShortlist);
        approx_head_control = NewInts(2 + fs::kApproxHeadShortlist);
      }
      if (int4_head_file.empty()) {
        fs::BuildApproxHead(s, D(w->output), approx_head_weights, vocab);
      } else {
        constexpr std::string_view magic = "IH4CAL01";
        const auto identity = core::GgufIdentityHex(*eng->reader_);
        const auto size = fs::ApproxHeadBytes(vocab);
        const auto header = magic.size() + identity.size();
        std::string error;
        const auto file = platform::ReadOnlyMappedFile::Open(int4_head_file, &error);
        if (!file.valid() || file.size() != header + size ||
            std::memcmp(file.data(), magic.data(), magic.size()) != 0 ||
            std::memcmp(file.data() + magic.size(), identity.data(), identity.size()) != 0)
          throw std::invalid_argument(
              "inkling2: invalid calibrated INT4 head; supply an IH4CAL01 file for this GGUF");
        const auto* payload = file.data() + header;
        constexpr std::size_t block_bytes = 18;
        constexpr unsigned invalid_scale = 0x8000u;
        constexpr unsigned exponent_mask = 0x7c00u;
        for (std::size_t i = 0; i < size; i += block_bytes) {
          const unsigned scale = payload[i] | (unsigned(payload[i + 1]) << 8);
          if ((scale & invalid_scale) || (scale & exponent_mask) == exponent_mask)
            throw std::invalid_argument("inkling2: invalid calibrated INT4 head scale");
        }
        int4_head_tag = "int4-cal-v1:" + crypto::Sha256Hex({payload, size});
        Check(hipMemcpy(approx_head_weights, payload, size, hipMemcpyHostToDevice),
              "upload calibrated INT4 head");
      }
      Check(hipStreamSynchronize(s), "init approximate head weights");
      if (approx_head_int4)
        std::fprintf(stderr, "inkling2: INT4 output head enabled for decode and verify\n");
    }
    if (ifcache_head_w3_certified) {
      if (!head_fast)
        throw std::invalid_argument(
            "inkling2: certified W3 head requires a Q8_0 reference head");
      const int vocab = static_cast<int>(cfg->n_vocab_text);
      const std::size_t bytes = fs::CertifiedW3HeadBytes(vocab);
      const auto bound_count = static_cast<std::size_t>(vocab) *
                               fs::kCertifiedW3HeadBoundGroups;
      certified_w3_head = NewRaw(bytes);
      certified_w3_head_bounds = NewBuf(bound_count);
      certified_w3_head_exact = NewBuf(fs::kCertifiedW3HeadShortlist);
      const auto mask_count = (vocab + fs::kCertifiedW3HeadMaskBits - 1) /
                              fs::kCertifiedW3HeadMaskBits;
      certified_w3_head_control = NewInts(fs::kCertifiedW3HeadControlFields +
                                         fs::kCertifiedW3HeadShortlist + mask_count);
      certified_w3_head_counters = reinterpret_cast<unsigned*>(
          NewInts(fs::kCertifiedW3HeadCounterCount));
      Check(hipMemsetAsync(certified_w3_head_counters, 0,
                            fs::kCertifiedW3HeadCounterCount * sizeof(unsigned), s),
            "init certified W3 head counters");
      fs::BuildCertifiedW3Head(s, D(w->output), certified_w3_head,
                               certified_w3_head_bounds, vocab);
      Check(hipStreamSynchronize(s), "init certified W3 head weights");
      eng->weight_bytes_ += bytes + bound_count * sizeof(float);
      std::fprintf(stderr, "inkling2: certified-w3-head prepared vocab=%d bytes=%zu\n",
                   vocab, bytes);
    }
  }

  // ---- helpers ----
  const void* D(const TensorRef& t) const { return dw.Ptr(t); }
  const float* DF(const TensorRef& t) const {
    return static_cast<const float*>(dw.Ptr(t));
  }

  void G(const TensorRef& wt, const float* x, int ldx, float* out, int ldo,
         int n_tokens, int rows = 0) {
    kk::Gemm(s, static_cast<int>(wt.type), D(wt),
             rows ? rows : static_cast<int>(wt.ne[1]),
             static_cast<int>(wt.ne[0]), x, ldx, out, ldo, n_tokens);
  }

  /// Attention-residual mix of the ubatch's states with `nq` queries into out
  /// [T][nq][2304].
  void FMix(const kk::MixStates& st, const float* query, int nq, float* out,
            float* inv_out = nullptr) {
    kk::Mix(s, st, query, nq, kEmbd, T, out, cfg->rms_eps, inv_out);
  }

  kk::MixStates States(const float* last, int extra_blocks_from = 0) {
    kk::MixStates st{};
    for (int i = extra_blocks_from; i < nblocks; ++i)
      st.ptr[st.n++] = blocks[i];
    st.ptr[st.n++] = last;
    return st;
  }

  /// Sink and (global layers) dynamic conv-tap projections from the padded
  /// F32 copies.
  void SkinnyProj(hipStream_t st, const LayerWeights& L, const LayerFast& F,
                  bool is_swa, const float* iq, const float* ik,
                  const float* iv, int first_query = 0) {
    (void)L;
    fs::SkinnyPrefill(st, iq + static_cast<std::size_t>(first_query) * kEmbd,
                      kEmbd, F.sink_f, 24, Sb + first_query * 24, 24,
                      T - first_query);
    if (!is_swa) {
      fs::SkinnyPrefill(st, ik, kEmbd, F.kconv_f, 32, dynK, 32, T);
      fs::SkinnyPrefill(st, iv, kEmbd, F.vconv_f, 32, dynV, 32, T);
    }
  }

  // ---- one layer visit ----
  /// `side`: work for the side stream, enqueued beside the MoE gate/up GEMM.
  void Layer(Session& ss, int ip, int slot_idx,
             const float* msg /*[T][4][2304] or null*/,
             const std::function<void()>& side = {}, int first_query = 0) {
    const LayerWeights& L = w->layers[ip];
    const LayerFast& F = lf[ip];
    const bool is_swa = !L.is_global;
    Session::Slot& slot = ss.slots_[slot_idx];
    if (dsp && FeatureIndex(slot_idx) >= 0)
      CaptureFeature(s, cur, T, FeatureIndex(slot_idx), p_feat);
    // The producers of the projection inputs also write their F16 copies.
    void* const in16[3] = {p_iq16, p_ik16, p_iv16};
    bool have16 = false;

    // A. attention inputs
    In inp[3] = {{cur, kEmbd}, {cur, kEmbd}, {cur, kEmbd}};
    bool normed =
        false;  // the fused mix already wrote the normalised inputs into in[]
    if (L.attn_res_query) {
      const int nq = is_swa ? 1 : 3;
      if (!msg) {
        fs::MixJob mj{};
        kk::MixStates st = States(cur);
        for (int i = 0; i < st.n; ++i)
          mj.st[mj.n++] = st.ptr[i];
        mj.query = DF(L.attn_res_query);
        mj.nq = nq;
        mj.ntok = T;
        for (int j = 0; j < nq; ++j) {
          mj.outq[j] = in[j];
          mj.outh[j] = F.proj ? in16[j] : nullptr;
          mj.nw[j] = is_swa ? DF(L.attn_norm)
                            : DF(j == 0   ? L.attn_q_inp_norm
                                 : j == 1 ? L.attn_k_inp_norm
                                          : L.attn_v_inp_norm);
        }
        fs::Mix(s, mj, cfg->rms_eps);
        normed = true;
        have16 = F.proj;
      } else {
        // The controllers that follow read the mixes' inverse RMS (summed as
        // their gate prologue would) instead of re-reading the rows.
        FMix(States(cur), DF(L.attn_res_query), nq, mixed,
             msg ? xinv : nullptr);
        for (int j = 0; j < 3; ++j)
          inp[j] = {mixed + (is_swa ? 0 : j) * kEmbd, nq * kEmbd};
      }
    }
    if (msg) {
      fs::CtlPJobs cj{};
      cj.n = 3;
      for (int j = 0; j < 3; ++j) {
        const LoopController& c = L.loop[kStreamQ + j];
        cj.j[j] = {
            inp[j].p,
            inp[j].ld,
            msg + j * kEmbd,
            4 * kEmbd,
            HW(c.down),
            HW(c.gain),
            HW(c.forget),
            gate64 + static_cast<std::size_t>(j) * U * 64,
            ctl[j],
            msg_inv ? msg_inv + static_cast<std::size_t>(j) * T : nullptr,
            xinv + static_cast<std::size_t>(is_swa ? 0 : j) * T,
            ctl_half ? 1 : 0};
      }
      // The input norms run inside the controllers' apply (same values).
      if (ctl_half && F.proj && ifcache_ctl_fuse_rows > 0 &&
          T >= ifcache_ctl_fuse_rows) {
        for (int j = 0; j < 3; ++j) {
          cj.j[j].nw = DF(is_swa   ? L.attn_norm
                          : j == 0 ? L.attn_q_inp_norm
                          : j == 1 ? L.attn_k_inp_norm
                                   : L.attn_v_inp_norm);
          // Only the sink projection reads an F32 window-layer input (q's).
          cj.j[j].nout = is_swa && j ? nullptr : in[j];
          cj.j[j].nout16 = in16[j];
          const LoopController& c = L.loop[kStreamQ + j];
          cj.j[j].gain4 = HW4(c.gain);
          cj.j[j].forget4 = HW4(c.forget);
        }
        normed = true;
        have16 = true;
      }
      fs::CtlPrefill(s, cj, T, cfg->rms_eps, ifcache_ctl_compact);
      for (int j = 0; j < 3; ++j)
        inp[j] = {ctl[j], kEmbd};
    }
    const float* iq;
    const float* ik;
    const float* iv;
    if (normed && msg) {
      iq = in[0];
      ik = in[1];
      iv = in[2];
    } else if (normed) {
      iq = in[0];
      ik = is_swa ? in[0] : in[1];
      iv = is_swa ? in[0] : in[2];
    } else if (is_swa) {
      const float* nw = DF(L.attn_norm);
      if (msg) {
        // Only the sink projection reads an F32 window-layer input (q's).
        for (int j = 0; j < 3; ++j)
          kk::RmsNorm(s, inp[j].p, inp[j].ld, nw, F.proj && j ? nullptr : in[j],
                      kEmbd, kEmbd, T, cfg->rms_eps,
                      F.proj ? in16[j] : nullptr);
        have16 = F.proj;
        iq = in[0];
        ik = in[1];
        iv = in[2];
      } else {
        kk::RmsNorm(s, inp[0].p, inp[0].ld, nw, in[0], kEmbd, kEmbd, T,
                    cfg->rms_eps, F.proj ? in16[0] : nullptr);
        have16 = F.proj;
        iq = ik = iv = in[0];
      }
    } else {
      kk::RmsNorm(s, inp[0].p, inp[0].ld, DF(L.attn_q_inp_norm), in[0], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[0] : nullptr);
      kk::RmsNorm(s, inp[1].p, inp[1].ld, DF(L.attn_k_inp_norm), in[1], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[1] : nullptr);
      kk::RmsNorm(s, inp[2].p, inp[2].ld, DF(L.attn_v_inp_norm), in[2], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[2] : nullptr);
      have16 = F.proj;
      iq = in[0];
      ik = in[1];
      iv = in[2];
    }

    // B. projections
    const int query_count = T - first_query;
    const std::size_t first_input = static_cast<std::size_t>(first_query) * kEmbd;
    const bool fp = F.proj;
    if (fp) {
      const std::size_t n = static_cast<std::size_t>(T) * kEmbd;
      if (!have16) {
        fs::CvtF16(s, iq, p_iq16, n);
        if (ik != iq)
          fs::CvtF16(s, ik, p_ik16, n);
        if (iv != iq && iv != ik)
          fs::CvtF16(s, iv, p_iv16, n);
      }
      const void* a_q = p_iq16;
      const void* a_k = ik != iq ? p_ik16 : p_iq16;
      const void* a_v = iv == iq ? p_iq16 : (iv == ik ? a_k : p_iv16);
      auto mm = [&](hipStream_t st, const TensorRef& wt, const void* a,
                    float* out, int first = 0) {
        const int m = static_cast<int>(wt.ne[1]);
        const int k = static_cast<int>(wt.ne[0]);
        fs::GemmDense(st, D(wt), m, k,
                      static_cast<const _Float16*>(a) + static_cast<std::size_t>(first) * k,
                      out + static_cast<std::size_t>(first) * m,
                      first ? FinalPrefillDenseItem() : DenseItems());
      };
      // q and gate fill the GPU; k, v, rel and the skinny projections have
      // few blocks each and run beside them on the side stream.
      Check(hipEventRecord(ev_fork, s), "fork");
      Check(hipStreamWaitEvent(ps, ev_fork, 0), "fork");
      mm(ps, L.attn_k, a_k, Kb);
      mm(ps, L.attn_v, a_v, Vb);
      mm(ps, L.attn_rel, a_q, Rb, first_query);
      if (F.tiny_pad)
        SkinnyProj(ps, L, F, is_swa, iq, ik, iv, first_query);
      Check(hipEventRecord(ev_join, ps), "join");
      mm(s, L.attn_q, a_q, Qb, first_query);
      mm(s, L.attn_gate, a_q, Gb, first_query);
      Check(hipStreamWaitEvent(s, ev_join, 0), "join");
    } else {
      G(L.attn_q, iq + first_input, kEmbd, Qb + first_query * kQ, kQ, query_count);
      G(L.attn_k, ik, kEmbd, Kb, kKV, T);
      G(L.attn_v, iv, kEmbd, Vb, kKV, T);
      G(L.attn_rel, iq + first_input, kEmbd, Rb + first_query * kRel, kRel, query_count);
      G(L.attn_gate, iq + first_input, kEmbd, Gb + first_query * kQ, kQ, query_count);
    }
    const float* dk = is_swa ? nullptr : dynK;
    const float* dv = is_swa ? nullptr : dynV;
    if (F.tiny_pad) {
      if (!fp)
        SkinnyProj(s, L, F, is_swa, iq, ik, iv, first_query);
    } else {
      G(L.attn_sink_proj, iq + first_input, kEmbd, Sb + first_query * 24, 24,
        query_count);
      if (!is_swa) {
        G(L.attn_k_conv_proj, ik, kEmbd, dynK, 32, T);
        G(L.attn_v_conv_proj, iv, kEmbd, dynV, 32, T);
        dk = dynK;
        dv = dynV;
      }
    }
    const float conv_scale =
        1.0f / std::sqrt(static_cast<float>((is_swa ? 1 : 2) * 4 + 1));
    float* cs = slot.conv;

    // C/D. clips, KV write, attention
    {
      fs::PrefillAttn pa{};
      pa.n = T;
      pa.first_query_row = first_query;
      pa.pos0 = pos0;
      pa.cap = static_cast<int>(slot.rows);
      pa.swa = is_swa ? 1 : 0;
      // The K/V short convolutions run inside the cache write; the histories
      // advance after it.
      pa.kraw = Kb;
      pa.vraw = Vb;
      pa.kst = cs + kConvOffK * 3;
      pa.vst = cs + kConvOffV * 3;
      pa.kw = DF(L.attn_k_conv);
      pa.vw = DF(L.attn_v_conv);
      pa.kdyn = dk;
      pa.vdyn = dv;
      pa.conv_scale = conv_scale;
      pa.q = Qb;
      pa.r = Rb;
      pa.qscale = DF(L.attn_q_clip);
      pa.rclip = DF(L.attn_rel_clip);
      pa.kc = slot.k;
      pa.vc = slot.v;
      pa.canonical_e4m3 = !is_swa && full_kv_e4m3;
      pa.far_v_segment = ifcache_prefill_far_v_segment;
      pa.narrow_query_tail = eng->prefill_tail_query_tile();
      pa.far_qk_mode = ifcache_prefill_far_qk_mode;
      pa.far_pv_mode = ifcache_prefill_far_pv_mode;
      if (!pa.canonical_e4m3 && compact_v_prefix && slot.global && pos0 >= 1024 && T >= 512) {
        constexpr int window = 1024;
        constexpr int tile = fs::kPrefillFarVTileRows;
        // 全ワークグループの遠方に属する完全タイルだけを置換する。
        const int end = (pos0 - (window - 1)) / tile * tile;
        int& converted = compact_v_prefix->at(slot_idx);
        if (converted < end) {
          fs::TransposePrefillFarV(s, slot.v, converted, end, true);
          converted = end;
        }
        pa.far_v = slot.v;
        pa.far_v_end = converted;
      } else if (slot.prefill_far_v && pos0 >= 1024 && T >= 512) {
        constexpr int rows_per_tile = fs::kPrefillFarVTileRows;
        const auto end = static_cast<std::size_t>(pos0 / rows_per_tile * rows_per_tile);
        // 確定済みの完全タイルだけを作り、中断時にも変換済みの接頭辞を再利用する。
        ss.InvalidatePrefillVFrom(slot, end);
        if (slot.prefill_far_v_end < end) {
          std::string error;
          if (!slot.prefill_far_v_region->Ensure(end, &error))
            throw std::runtime_error("inkling2: cannot back packed prefill V rows: " + error);
          fs::PackPrefillFarV(s, slot.v, slot.prefill_far_v,
                             static_cast<int>(slot.prefill_far_v_end), static_cast<int>(end));
          slot.prefill_far_v_end = end;
        }
        pa.far_v = slot.prefill_far_v;
        pa.far_v_end = static_cast<int>(end);
      }
      if (ifcache_prefill_far_v_fused_write && slot.prefill_far_v &&
          T >= 512 && pos0 % fs::kPrefillFarVTileRows == 0 &&
          slot.prefill_far_v_end == static_cast<std::size_t>(pos0)) {
        constexpr int tile_rows = fs::kPrefillFarVTileRows;
        const int write_end = (pos0 + T) / tile_rows * tile_rows;
        std::string error;
        if (!slot.prefill_far_v_region->Ensure(static_cast<std::size_t>(write_end), &error))
          throw std::runtime_error("inkling2: cannot back packed prefill V rows: " + error);
        pa.far_v_write = slot.prefill_far_v;
        pa.far_v_write_end = write_end;
      }
      pa.qn = p_qn16;
      pa.rn = p_rn;
      pa.bt = F.bt;
      pa.sink = Sb;
      pa.gate = Gb;
      pa.out = Ob;
      pa.out16 = F.oproj ? p_ob16 : nullptr;
      pa.qk_thr = cfg->qk_clip;
      pa.r_thr = cfg->rel_clip;
      pa.eps = cfg->rms_eps;
      pa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      pa.tau_alpha = cfg->log_scale_alpha;
      const int budget = has_prefill_sparse_visit_budget
                             ? prefill_sparse_visit_budget[slot_idx]
                             : eng->prefill_far_kv_budget();
      const int selection_budget = prefill_far_v8_protected != 0 ? prefill_far_v8_protected : budget;
      const int min_selection_budget = prefill_far_kv_omit_mass == 0.f
          ? selection_budget : std::max(16384, selection_budget / 2);
      const bool select_far = !is_swa && selection_budget != 0 && T >= 512 &&
          pos0 + T >= min_selection_budget + fs::kPrefillFarKvMinSaving;
      if (!is_swa && (select_far || shared_kv_summary || prefill_k_summary_write)) {
        if (ss.prefill_far_kv_generation_ != prefill_far_kv_generation ||
            ss.prefill_far_kv_generation_ == 0) {
          ss.prefill_far_kv_generation_ = ++prefill_far_kv_generation;
          prefill_far_kv_summary_built.fill(0);
        }
        int& built = shared_kv_summary ? slot.key_summary_blocks
                                      : prefill_far_kv_summary_built[slot_idx];
        const int complete = (pos0 + (shared_kv_summary || prefill_k_summary_write ? T : 0)) /
                             fs::kSparseKvBlock;
        pa.far_kv_summary = shared_kv_summary ? slot.key_summary
                                             : prefill_far_kv_summaries[slot_idx];
        pa.far_kv_subblock_summary = prefill_far_kv_subblock_summaries[slot_idx];
        pa.far_kv_summary_first = std::min(built, pos0 / fs::kSparseKvBlock);
        pa.far_kv_summary_end = complete;
        pa.far_kv_summary_tiles = prefill_k_summary_tiles;
        if (prefill_k_summary_tiles != nullptr &&
            pos0 % fs::kSparseKvBlock == 0 && T % fs::kSparseKvBlock == 0)
          prefill_k_summary_fused_blocks += T / fs::kSparseKvBlock;
        built = complete;
        if (select_far) {
          pa.far_kv_budget = selection_budget;
          pa.far_kv_map_capacity = prefill_far_kv_map_capacity;
          pa.far_kv_subblock_boundary = prefill_far_kv_subblock_boundary;
          pa.far_kv_radix = prefill_far_kv_radix;
          pa.far_kv_multi_query = prefill_far_kv_multi_query;
          pa.far_kv_multi_exceptions = prefill_far_kv_multi_exceptions;
          pa.far_kv_omit_mass = prefill_far_kv_omit_mass;
          pa.far_kv_protect_only = prefill_far_v8_protected != 0;
          pa.far_kv_map = prefill_far_kv_map;
          pa.far_kv_trace = prefill_far_kv_trace;
        }
      }
      if (!is_swa) {
        pa.far_v_drop = prefill_far_v_drop;
        pa.far_v_drop_tile32 = prefill_far_v_drop_tile32;
        pa.far_v_tuning_counts = prefill_far_v_counts;
        if (select_far && prefill_far_v8_protected != 0) {
          const auto wanted = static_cast<std::size_t>(pos0 / fs::kPrefillFarVTileRows *
                                                       fs::kPrefillFarVTileRows);
          if (wanted > slot.far_v8_end) {
            std::string error;
            if (!slot.far_v8_region->Ensure(wanted, &error))
              throw std::runtime_error("inkling2: cannot back prefill E4M3 V: " + error);
            fs::PackPrefillFarV8(s, slot.v, slot.far_v8,
                                static_cast<int>(slot.far_v8_end), static_cast<int>(wanted),
                                compact_v_prefix ? (*compact_v_prefix)[slot_idx] : 0);
            slot.far_v8_end = wanted;
          }
          pa.far_v8 = slot.far_v8;
          pa.far_v8_end = static_cast<int>(slot.far_v8_end);
        }
      }
      fs::AttnPrefill(s, pa, ifcache_spill_prefill, ifcache_prefill_pv_pack_db,
                      prefill_far_partial,
                      ifcache_prefill_far_kv_direct || ifcache_prefill_far_kv_skip_clamp,
                      ifcache_prefill_far_kv_direct || ifcache_prefill_far_kv_skip_modulo,
                      eng->prefill_far_query_rows(), eng->prefill_carry_softmax(),
                      eng->prefill_carry_far_loop(), ifcache_prefill_kv_query_group);
      if (pa.far_v_write_end != 0)
        slot.prefill_far_v_end = static_cast<std::size_t>(pa.far_v_write_end);
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          kk::ConvStateCapture(s, Kb, cs + kConvOffK * 3, dst + kConvOffK * 3,
                               cp.local_t, kKV);
          kk::ConvStateCapture(s, Vb, cs + kConvOffV * 3, dst + kConvOffV * 3,
                               cp.local_t, kKV);
        }
      }
      kk::ConvStateUpdate(s, Kb, cs + kConvOffK * 3, T, kKV);
      kk::ConvStateUpdate(s, Vb, cs + kConvOffV * 3, T, kKV);
    }
    if (first_query != 0) {
      FinishFinalPrefillRows(L, F, cs, first_query);
      return;
    }
    if (F.oproj) {
      fs::GemmDense(s, D(L.attn_output), kEmbd, kQ, p_ob16, AOp, DenseItems());
    } else {
      G(L.attn_output, Ob, kQ, AOp, kEmbd, T);
    }
    // E. residual / block bookkeeping
    if (ubatch_cps != nullptr) {
      for (const auto& cp : *ubatch_cps) {
        if (cp.conv == nullptr)
          continue;
        float* dst =
            cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
        kk::ConvStateCapture(s, AOp, cs + kConvOffAttn * 3,
                             dst + kConvOffAttn * 3, cp.local_t, kEmbd);
      }
    }
    if (ip % cfg->attn_res_block != 0) {
      fs::ConvAdd(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), cur, T,
                  kEmbd, 1.0f / std::sqrt(5.0f));
    } else {
      kk::Conv(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), nullptr, AO,
               T, kEmbd, 128, 1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, AOp, cs + kConvOffAttn * 3, T, kEmbd);
      // The partial sum so far becomes a finished block; the next one starts at
      // the attention output. Nothing before this point writes `cur`, so
      // swapping buffers replaces two copies.
      std::swap(cur, blocks[nblocks++]);
      std::swap(cur, AO);
    }
    // ffn_inp = cur

    // F. MoE input
    const float* hin = mixf;
    bool h_done = false;
    if (!msg) {
      fs::MixJob mj{};
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i)
        mj.st[mj.n++] = st.ptr[i];
      mj.query = DF(L.ffn_res_query);
      mj.nq = 1;
      mj.ntok = T;
      mj.outq[0] = h;
      mj.outh[0] = F.moe >= 0 ? p_h16 : nullptr;
      mj.nw[0] = DF(L.ffn_norm);
      fs::Mix(s, mj, cfg->rms_eps);
      h_done = true;
    } else {
      FMix(States(cur), DF(L.ffn_res_query), 1, mixf, msg ? xinv : nullptr);
    }
    if (msg) {
      const LoopController& c = L.loop[kStreamFfn];
      fs::CtlPJobs cj{};
      cj.n = 1;
      cj.j[0] = {mixf,
                 kEmbd,
                 msg + 3 * kEmbd,
                 4 * kEmbd,
                 HW(c.down),
                 HW(c.gain),
                 HW(c.forget),
                 gate64,
                 ctl[0],
                 msg_inv ? msg_inv + 3 * static_cast<std::size_t>(T) : nullptr,
                 xinv,
                 ctl_half ? 1 : 0};
      if (ctl_half && F.moe >= 0 && ifcache_ctl_fuse_rows > 0 &&
          T >= ifcache_ctl_fuse_rows) {
        cj.j[0].nw = DF(L.ffn_norm);
        cj.j[0].nout = h;
        cj.j[0].nout16 = p_h16;
        cj.j[0].gain4 = HW4(c.gain);
        cj.j[0].forget4 = HW4(c.forget);
        h_done = true;
      }
      fs::CtlPrefill(s, cj, T, cfg->rms_eps, ifcache_ctl_compact);
      hin = ctl[0];
    }
    if (!h_done)
      kk::RmsNorm(s, hin, kEmbd, DF(L.ffn_norm), h, kEmbd, kEmbd, T,
                  cfg->rms_eps, F.moe >= 0 ? p_h16 : nullptr);

    // G. MoE
    if (Moe(L, lf[ip], side)) {
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          fs::MoeTailStateCapture(s, ye, cs + kConvOffFfn * 3,
                                  dst + kConvOffFfn * 3, cp.local_t, kEmbd);
        }
      }
      fs::MoeTail(s, ye, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), cur, T,
                  kEmbd, 1.0f / std::sqrt(5.0f));
    } else {
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          kk::ConvStateCapture(s, moe, cs + kConvOffFfn * 3,
                               dst + kConvOffFfn * 3, cp.local_t, kEmbd);
        }
      }
      kk::Conv(s, moe, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), nullptr, AO,
               T, kEmbd, 128, 1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, moe, cs + kConvOffFfn * 3, T, kEmbd);
      kk::Add(s, cur, AO, cur, T * kEmbd);
    }
  }

  /// Work items of a dense GEMM over the T tokens of the running ubatch (tiles
  /// of 64 tokens). Tokens per dense GEMM item: long ubatches use the 128-token
  /// kernel.
  int DenseTile() const { return T >= kWideTileTokens ? 128 : 64; }
  fs::GemmItems FinalPrefillDenseItem() const {
    const int* p = final_prefill_dense_item;
    return {p, p + 1, p + 2, p + 3, 1, kFinalPrefillRows};
  }

  /// 末層の畳み込みは入力から3行遡る。各演算の先頭3行に古い履歴が
  /// 入っても、後続の履歴更新と最終出力が読む末尾まで影響しない。
  void FinishFinalPrefillRows(const LayerWeights& layer, const LayerFast& fast,
                              float* conv, int first) {
    const auto state_offset = static_cast<std::size_t>(first) * kEmbd;
    const auto attention_offset = static_cast<std::size_t>(first) * kQ;
    float* residual = cur + state_offset;
    constexpr int rows = kFinalPrefillRows;
    const float scale = 1.0f / std::sqrt(5.0f);
    if (fast.oproj)
      fs::GemmDense(s, D(layer.attn_output), kEmbd, kQ,
                    static_cast<const _Float16*>(p_ob16) + attention_offset, AOp,
                    FinalPrefillDenseItem());
    else
      G(layer.attn_output, Ob + attention_offset, kQ, AOp, kEmbd, rows);
    fs::ConvAdd(s, AOp, conv + kConvOffAttn * 3, DF(layer.attn_post_conv),
                residual, rows, kEmbd, scale);
    fs::MixJob mix{};
    const kk::MixStates states = States(cur);
    for (int i = 0; i < states.n; ++i)
      mix.st[mix.n++] = states.ptr[i] + state_offset;
    mix.query = DF(layer.ffn_res_query);
    mix.nq = 1;
    mix.ntok = rows;
    mix.outq[0] = h;
    mix.outh[0] = p_h16;
    mix.nw[0] = DF(layer.ffn_norm);
    fs::Mix(s, mix, cfg->rms_eps);
    Moe(layer, fast, {}, rows);
    fs::MoeTail(s, ye, conv + kConvOffFfn * 3, DF(layer.ffn_post_conv),
                residual, rows, kEmbd, scale);
  }

  fs::GemmItems DenseItems() {
    const int tile = DenseTile();
    return {dn_nitems, dn_ie, dn_is, dn_in, (T + tile - 1) / tile, tile};
  }
  void UploadDenseItems() {
    const int tile = DenseTile();
    const int nt = (T + tile - 1) / tile;
    dn_host.assign(static_cast<std::size_t>(1 + 3 * (U / 64 + 2)), 0);
    const int stride = U / 64 + 2;
    dn_host[0] = nt;
    for (int i = 0; i < nt; ++i) {
      dn_host[1 + i] = 0;
      dn_host[1 + stride + i] = i * tile;
      dn_host[1 + 2 * stride + i] = std::min(tile, T - i * tile);
    }
    Check(
        hipMemcpyAsync(dn_nitems, dn_host.data(), 4, hipMemcpyHostToDevice, s),
        "items");
    Check(hipMemcpyAsync(dn_ie, dn_host.data() + 1, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
    Check(hipMemcpyAsync(dn_is, dn_host.data() + 1 + stride, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
    Check(hipMemcpyAsync(dn_in, dn_host.data() + 1 + 2 * stride, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
  }

  /// The routed experts of the ubatch. True: the fast kernels left the per-slot
  /// rows in `ye` (the caller fuses their sum into the tail, MoeTail); false:
  /// the sum is in `moe`.
  bool Moe(const LayerWeights& L, const LayerFast& F,
           const std::function<void()>& side, int live_rows = 0) {
    const int rows = live_rows == 0 ? T : live_rows;
    const int E = static_cast<int>(cfg->n_expert),
              K = static_cast<int>(cfg->n_expert_used);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    fs::RouterPrefill(s, HW(L.ffn_gate_inp), h, rlog, rows, ctl_half);
    if (K == 8 && E == 128)
      fs::TopkPrefill(s, rlog, DF(L.exp_probs_b), ids_d, wts, rows,
                      cfg->expert_weights_scale);
    else
      kk::RouterTopK(s, rlog, DF(L.exp_probs_b), ids_d, wts, rows, E, K,
                     cfg->expert_weights_scale);
    const int P = rows * K;
    if (F.moe >= 0) {
      const bool live_dispatch = ifcache_prefill_moe_live_dispatch &&
                                 E == fs::kMoePrefillExperts && K == 8;
      if (live_dispatch) {
        bool& logged = live_rows == 0 ? prefill_moe_live_dispatch_logged
                                      : prefill_moe_live_dispatch_suffix_logged;
        if (!logged) {
          std::fprintf(stderr, "inkling2: prefill-moe-live-dispatch rows=%d chunk=%d\n",
                       rows, T);
          logged = true;
        }
      }
      const int tile = (live_dispatch ? rows >= fs::kMoePrefillWideRows : T >= 512)
                           ? fs::kMoePrefillWideRows : fs::kMoePrefillTailRows;
      const bool split_tail = (ifcache_prefill_moe_expert_tail || live_dispatch) &&
                              tile == fs::kMoePrefillWideRows &&
                              E == fs::kMoePrefillExperts && K == 8;
      const bool batch_experts = ifcache_prefill_moe_expert_batch &&
                                 tile == fs::kMoePrefillWideRows &&
                                 E == fs::kMoePrefillExperts && K == 8;
      const int unsplit_items = (P + tile - 1) / tile + E;
      // 短い端数は別リスト。残る各wideジョブには最低33行がある。
      const int max_items = live_dispatch && split_tail
                               ? std::min(unsplit_items, P / (fs::kMoePrefillTailRows + 1))
                               : split_tail ? P / tile : unsplit_items;
      const int max_tail_items = live_dispatch ? E
          : std::min(fs::kMoePrefillMaxTailItems,
                     (P + fs::kMoePrefillTailRows - 1) / fs::kMoePrefillTailRows + E);
      fs::MoeRoute(s, ids_d, wts, P, tile, mws, split_tail ? &mws_tail : nullptr,
                   live_dispatch);
      if (side)
        side();
      const auto gate_up = [&](int rows, const fs::MoeWs& ws, int items,
                               const int* item_range) {
        const bool wide = rows == fs::kMoePrefillWideRows;
        const bool tile_act = ifcache_prefill_moe_act_tile && wide;
        if (wide && F.prefill_moe_gu_p4_weight && items > 0) {
          if (!prefill_moe_p4_logged) {
            std::fprintf(stderr, "inkling2: prefill-moe-int4 gate/up dispatch layer=%d input_rows=%d\n",
                         prefill_moe_p4_layer, live_rows == 0 ? T : live_rows);
            prefill_moe_p4_logged = true;
          }
          const float* scales = L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr;
          fs::MoeGuPrefillInt4(s, F.prefill_moe_gu_p4_weight, scales, p_h16,
                              prefill_moe_p4_activation, p_act16, ws,
                              live_rows == 0 ? T : live_rows, items, tile_act,
                              cfg->situ_beta, cfg->situ_linear_beta);
          return;
        }
        const void* prepared = wide && item_range == nullptr
                                   ? F.prefill_moe_gu_weight : nullptr;
        fs::MoeGuPrefill(s, F.moe, rows, D(L.ffn_gate_up_exps),
                         L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr,
                         p_h16, p_act16, ws, items, cfg->situ_beta,
                         cfg->situ_linear_beta, nff, item_range, tile_act,
                         prepared ? prefill_moe_gu_weight_mode : fs::MoeGuWeightMode::kOff,
                         prepared, prepared ? prefill_moe_gu_tuning : 0);
      };
      // per-(token, slot) outputs go to `ye`, then are summed in slot order (no
      // f32 atomics: two identical prefills must give identical bits, which the
      // cache and seeded sampling rely on)
      const auto down = [&](int rows, const fs::MoeWs& ws, int items,
                            const int* item_range) {
        const bool wide = rows == fs::kMoePrefillWideRows;
        const bool tile_act = ifcache_prefill_moe_act_tile && wide;
        if (wide && F.prefill_moe_down_p4_weight && items > 0) {
          if (!prefill_moe_p4_down_logged) {
            std::fprintf(stderr, "inkling2: prefill-moe-int4 down dispatch layer=%d routed_rows=%d\n",
                         prefill_moe_p4_layer, P);
            prefill_moe_p4_down_logged = true;
          }
          const float* scales = L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr;
          fs::MoeDownPrefillInt4(s, F.prefill_moe_down_p4_weight, scales, p_act16,
                                 prefill_moe_p4_down_activation, ye, ws, P,
                                 items, tile_act);
          return;
        }
        fs::MoeDownPrefill(s, F.moe, rows, D(L.ffn_down_exps),
                           L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr,
                           p_act16, ye, ws, items, kEmbd, item_range, tile_act);
      };
      if (batch_experts) {
        const int batch_grid_items =
            (max_items + fs::kMoePrefillExpertBatches - 1) /
            fs::kMoePrefillExpertBatches;
        // GPU上で求めた連続expert区間ごとに、FP16中間値をすぐ消費する。
        for (int batch = 0; batch < fs::kMoePrefillExpertBatches; ++batch) {
          const int* range = mws.batch_offsets + batch;
          gate_up(tile, mws, batch_grid_items, range);
          down(tile, mws, batch_grid_items, range);
        }
        return true;
      }
      gate_up(tile, mws, max_items, nullptr);
      if (split_tail)
        gate_up(fs::kMoePrefillTailRows, mws_tail, max_tail_items, nullptr);
      down(tile, mws, max_items, nullptr);
      if (split_tail)
        down(fs::kMoePrefillTailRows, mws_tail, max_tail_items, nullptr);
      return true;
    }
    fs::RouteBuild(s, ids_d, P, E, off_d, sorted_d);
    kk::MoeGemm(s, static_cast<int>(L.ffn_gate_up_exps.type),
                D(L.ffn_gate_up_exps), 2 * nff, kEmbd, E,
                L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr, h,
                kEmbd, K, sorted_d, off_d, gu, 2 * nff, P);
    kk::Situ(s, gu, act, nff, P, cfg->situ_beta, cfg->situ_linear_beta);
    kk::MoeGemm(s, static_cast<int>(L.ffn_down_exps.type), D(L.ffn_down_exps),
                kEmbd, nff, E,
                L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr, act, nff, 0,
                sorted_d, off_d, ye, kEmbd, P);
    kk::MoeCombine(s, ye, wts, moe, kEmbd, rows, K);
    return false;
  }

  // =============================================================================================
  // Decode (T = 1): the whole 48-visit step as one HIP graph per
  // attention-split bucket. All position / token / session state is read from
  // device memory (d_step, d_tbl).
  // =============================================================================================
  const float* DS(const TensorRef& t) const {
    return static_cast<const float*>(dw.Ptr(t));
  }

  void GenericG(const TensorRef& wt, const float* x, float* out, int rows = 0) {
    kk::Gemm(ds, static_cast<int>(wt.type), D(wt),
             rows ? rows : static_cast<int>(wt.ne[1]),
             static_cast<int>(wt.ne[0]), x, static_cast<int>(wt.ne[0]), out,
             rows ? rows : static_cast<int>(wt.ne[1]), 1);
  }

  // the post-conv + residual of the last op is deferred so that the next mix
  // can absorb it
  struct Pending {
    bool on = false;
    fs::ConvResidArgs a{};
  } pend;
  void FlushPending() {
    if (!pend.on)
      return;
    fs::ConvResid(ds, pend.a, nb);
    pend.on = false;
  }

  void DMix(const float* last, const float* query, int nq, float* out,
            const float* const* nw = nullptr, int ostride = 0) {
    fs::MixJob mj{};
    mj.ntok = nb;
    mj.ostride = ostride;
    for (int i = 0; i < d_ns; ++i)
      mj.st[mj.n++] = d_states[i];
    mj.st[mj.n++] = last;
    mj.query = query;
    mj.out = out;
    mj.nq = nq;
    if (nw)
      for (int q = 0; q < nq; ++q)
        mj.nw[q] = nw[q];
    if (pend.on) {
      mj.qkv_pair_waves = nq == 3 && nb == 1 && ifcache_decode_qkv_mix_pair_waves;
      if (nq == 1 || mj.qkv_pair_waves ||
          (nq == 3 && nb == 1 && ifcache_decode_qkv_mix_fused)) {
        mj.has_cr = 1;
        mj.cr = pend.a;
        pend.on = false;
      } else {
        FlushPending();
      }
    }
    fs::Mix(ds, mj, cfg->rms_eps);
  }

  float* NewBlock() {
    if (nblk_alloc >= 16)
      throw std::runtime_error("inkling2: too many blocks");
    return d_blk[nblk_alloc++];
  }

  static int FullAttentionSplitLength(int bucket_ctx) {
    return std::max(std::clamp(bucket_ctx / 32, 128, 2048),
                    (bucket_ctx / 256 + 63) / 64 * 64);
  }

  [[nodiscard]] static int DenseKvEndSplit(int bucket_ctx) {
    constexpr int kFirstBucket = 2048;
    const int chunk = FullAttentionSplitLength(bucket_ctx);
    const int min_history = bucket_ctx > kFirstBucket ? bucket_ctx / 2 : 0;
    const int end_split = (min_history - fs::kDenseKvKeepRecent) / chunk;
    // 先頭の1分割をFP16のまま保ち、現バケット中の端数・直近もFP16で読む。
    return end_split > 1 ? end_split : 0;
  }

  void SelectDenseAttention(int bucket_ctx, int rows, bool one_session,
                            bool verify, bool allow_e4m3_text_copy,
                            bool allow_approx_body) {
    active_dense_int8_qk = CanUseDenseInt8Qk(rows, verify, one_session, allow_approx_body);
    active_dense_kv_format = dense_kv_format;
    if (dense_mxfp8_text_body && (!allow_approx_body || rows > dense_mxfp8_max_rows))
      active_dense_kv_format = fs::DenseKvFormat::kOff;
    else if (combined_dense_kv && active_dense_int8_qk)
      active_dense_kv_format = fs::DenseKvFormat::kInt8Key;
    else if (e4m3_text_copy_min_rows != 0 &&
             (!verify || !allow_e4m3_text_copy || rows < e4m3_text_copy_min_rows))
      active_dense_kv_format = fs::DenseKvFormat::kOff;
    else if (dense_kv_format == fs::DenseKvFormat::kInt8Key && !active_dense_int8_qk)
      active_dense_kv_format = fs::DenseKvFormat::kOff;
    active_dense_kv_end_split = one_session && active_dense_kv_format != fs::DenseKvFormat::kOff
        ? DenseKvEndSplit(bucket_ctx) : 0;
  }

  bool IsCrossPassProjectionPrefetchActive() const {
    return ifcache_verify_cross_pass_projection && verify_mode &&
           verify_one_session && nb >= 2 && decode_prefetch &&
           cfg->n_passes > 1 && cfg->core_start < cfg->core_end &&
           lf[cfg->core_start].proj;
  }

  [[nodiscard]] unsigned ActiveW3ProjectionMask(const LayerFast& fast) const {
    return nb <= decode_w3_attention_max_rows ? fast.decode_w3_projection_mask : 0u;
  }

  void PrefetchQueryProjection(int ip) {
    const LayerWeights& layer = w->layers[ip];
    const auto& fast = lf[ip];
    const auto& packed = fast.decode_projection;
    // 周回先読みと、通常起動の射影が同じ幅・物理層で同じ重みを読む。
    const unsigned active = ActiveW3ProjectionMask(fast);
    const bool key_w3 = (active & kW3ProjectionKeyValue) != 0;
    const bool query_w3 = (active & kW3ProjectionQuery) != 0;
    const void* key = key_w3 ? fast.decode_w3_projection[3]
                            : packed[3] ? packed[3] : D(layer.attn_k);
    const void* query = query_w3 ? fast.decode_w3_projection[0]
                                : packed[0] ? packed[0] : D(layer.attn_q);
    const auto query_size = query_w3 ? fs::DenseW3Bytes(kQ, kEmbd) : layer.attn_q.size_bytes;
    if (ifcache_prefetch_qk_batch && verify_mode && nb >= kMmaRows &&
        ifcache_prefetch_kib > 0 && layer.is_global) {
      // QとKの先頭を同じ起動で読み、合計先読み量は増やさない。
      const auto key_size = key_w3 ? fs::DenseW3Bytes(kKV, kEmbd) : layer.attn_k.size_bytes;
      const auto budget = std::min(query_size,
                                   static_cast<std::size_t>(ifcache_prefetch_kib) * 1024);
      const auto key_bytes = std::min(key_size, (budget / 4) & ~std::size_t{15});
      Prefetch(query, budget - key_bytes, key, key_bytes);
    } else {
      Prefetch(query, query_size);
    }
  }

  void DLayer(int ip, int slot_idx, const float* msg, int bucket_ctx,
              float* cur, const float* initial_residual,
              int verify_split_grid, bool projection_prefetched) {
    const LayerWeights& L = w->layers[ip];
    const LayerFast& F = lf[ip];
    const bool swa = !L.is_global;
    const fs::SlotEntry* slot = (direct_slots ? direct_slots : d_tbl) + slot_idx;
    const int slot_stride = direct_slots ? 0 : fs::kDecodeSlotVisits;
    const int* pos = d_step + kMaxB;

    if (F.proj && !projection_prefetched)
      PrefetchQueryProjection(ip);
    // A. attention inputs
    const float* input = initial_residual ? initial_residual : cur;
    const float* inp[3] = {input, input, input};
    const bool three = msg || !swa;  // separate q / k / v inputs
    bool normed =
        false;  // the mix already wrote the normalised inputs into d_in
    if (L.attn_res_query) {
      const int nq = swa ? 1 : 3;
      if (!msg) {
        const float* nwp[3];
        for (int j = 0; j < 3; ++j)
          nwp[j] = swa ? DS(L.attn_norm)
                       : DS(j == 0   ? L.attn_q_inp_norm
                            : j == 1 ? L.attn_k_inp_norm
                                     : L.attn_v_inp_norm);
        DMix(input, DS(L.attn_res_query), nq, d_in, nwp, kSIn);
        normed = true;
      } else {
        DMix(input, DS(L.attn_res_query), nq, d_mixed, nullptr, kSIn);
        for (int j = 0; j < 3; ++j)
          inp[j] = d_mixed + (swa ? 0 : j) * kEmbd;
      }
    } else {
      FlushPending();
    }
    // The input of this visit, now that the mix applied the previous visit's
    // deferred residual.
    if (dsp && FeatureIndex(slot_idx) >= 0)
      CaptureFeature(ds, input, nb, FeatureIndex(slot_idx), d_feat);
    fs::CtlJobs cj{};
    if (msg) {
      cj.n = 3;
      for (int j = 0; j < 3; ++j) {
        const LoopController& c = L.loop[kStreamQ + j];
        cj.x[j] = inp[j];
        cj.msg[j] = msg + j * kEmbd;
        cj.down[j] = HW(c.down);
        cj.gain[j] = HW(c.gain);
        cj.forget[j] = HW(c.forget);
        cj.half = ctl_half;
        cj.g64[j] = d_g64 + j * 64;
        cj.out[j] = d_ctl + j * kEmbd;
        cj.xs[j] = kSIn;
        cj.ms[j] = kSCtl * static_cast<int>(cfg->CoreLen());  // all core layers
        cj.gs[j] = 4 * 64;
        cj.os[j] = kSCtl;
        inp[j] = cj.out[j];
      }
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
    }
    if (!normed) {
      fs::NormJobs nj{};
      nj.n = three ? 3 : 1;
      for (int j = 0; j < nj.n; ++j) {
        nj.x[j] = inp[j];
        nj.out[j] = d_in + j * kEmbd;
        nj.xs[j] = msg ? kSCtl : kEmbd;
        nj.os[j] = kSIn;
        nj.w[j] = swa ? DS(L.attn_norm)
                      : DS(j == 0   ? L.attn_q_inp_norm
                           : j == 1 ? L.attn_k_inp_norm
                                    : L.attn_v_inp_norm);
      }
      if (msg)  // the controllers' outputs, normed in the same launch
        fs::CtlApplyRms(ds, cj, nj, d_ccnt, cfg->rms_eps, nb);
      else
        fs::Rms(ds, nj, cfg->rms_eps, nb);
    }
    const float* iq = d_in;
    const float* ik = three ? d_in + kEmbd : d_in;
    const float* iv = three ? d_in + 2 * kEmbd : d_in;

    // B. projections: Q [3072] | gate [3072] | rel [384] | K [1024] | V [1024]
    float* Qb = d_proj;
    float* Gb = d_proj + 3072;
    float* Rb = d_proj + 6144;
    float* Kb = d_proj + 6528;
    float* Vb = d_proj + 7552;
    const bool fuse_tiny =
        F.tiny &&
        F.proj;  // sink / dynamic-tap rows ride in the projection launch
    const bool pair_projection_tiles =
        ifcache_projection_tile_pair && verify_mode && verify_one_session &&
        nb >= 32;
    const bool parallel_projection_tiles =
        ifcache_projection_tile_pair_parallel && verify_mode &&
        verify_one_session && nb == Engine::kStandardVerifyRows;
    const bool narrow_projection_width = verify_mode && verify_one_session &&
        (nb == 3 || nb == 5);
    const bool narrow_qkv = narrow_projection_width &&
        (ifcache_narrow_projection == NarrowProjectionMode::kQkv ||
         ifcache_narrow_projection == NarrowProjectionMode::kBoth);
    const bool split_projection_width = verify_mode && verify_one_session &&
        (nb == 6 || nb == 7);
    const bool split_qkv = ifcache_verify_q8_split_quant && split_projection_width && three;
    const fs::ProjectionQuantScratch projection_scratch{d_qa, d_qs};
    if (verify_phases && cross_pass_projection_probe) {
      constexpr int kProjectionTileRows = 16;
      const bool mma = F.proj && nb >= (three ? kChunk : kMmaRows);
      verify_phases->BeginProjection(
          ds, {ip, slot_idx, three ? 3 : 1,
               mma ? (nb + kProjectionTileRows - 1) / kProjectionTileRows : 0,
               mma ? (parallel_projection_tiles ? 2 : pair_projection_tiles) : 0,
               L.attn_q.size_bytes + L.attn_gate.size_bytes +
                   L.attn_rel.size_bytes + L.attn_k.size_bytes +
                   L.attn_v.size_bytes});
    } else if (verify_phases && (narrow_projection_width || split_projection_width)) {
      verify_phases->Begin(ds, VerifyPhase::kProjection);
    }
    if (F.proj) {
      fs::ProjSpec ps{};
      const unsigned w3_projection_mask = ActiveW3ProjectionMask(F);
      const TensorRef* ws[5] = {&L.attn_q, &L.attn_gate, &L.attn_rel, &L.attn_k,
                                &L.attn_v};
      const int in_idx[5] = {0, 0, 0, three ? 1 : 0, three ? 2 : 0};
      ps.n = 5;
      ps.register_reduce = ifcache_projection_register_reduce;
      for (int i = 0; i < 5; ++i) {
        ps.w[i] = (w3_projection_mask & (1u << i)) ? F.decode_w3_projection[i]
                  : F.decode_projection[i] ? F.decode_projection[i] : D(*ws[i]);
        ps.m[i] = static_cast<int>(ws[i]->ne[1]);
        ps.in[i] = in_idx[i];
      }
      if (fuse_tiny) {
        auto add = [&](const TensorRef& t, int in, float* y, int rows, int ys) {
          ps.tw[ps.tn] = D(t);
          ps.ttype[ps.tn] = static_cast<int>(t.type);
          ps.trows[ps.tn] = rows;
          ps.tin[ps.tn] = in;
          ps.ty[ps.tn] = y;
          ps.tys[ps.tn] = ys;
          ++ps.tn;
        };
        add(L.attn_sink_proj, 0, d_sink, 24, 24);
        if (!swa) {
          add(L.attn_k_conv_proj, three ? 1 : 0, d_dyn, 32, 64);
          add(L.attn_v_conv_proj, three ? 2 : 0, d_dyn + 32, 32, 64);
        }
      }
      const int ni = three ? 3 : 1;
      if (w3_projection_mask != 0) {
        fs::ProjDenseW3(ds, ps, d_in, ni, d_proj, nb, kSIn, kSProj,
                        w3_projection_mask, projection_scratch);
      } else if (nb >= (three ? kChunk : kMmaRows)) {
        // one weight read for all rows, int8 WMMA
        fs::QuantRows(ds, kEmbd, d_in, ni, kSIn, nb, d_qa, d_qs);
        if (!fs::ProjMma(ds, ps, d_qa, d_qs, ni, d_proj, nb, kSIn, kSProj,
                         d_in, pair_projection_tiles, parallel_projection_tiles))
          throw std::runtime_error("inkling2: projection layout");
      } else
        for (int c0 = 0; c0 < nb; c0 += kChunk) {
          fs::ProjSpec pc = ps;
          for (int i = 0; i < pc.tn; ++i)
            pc.ty[i] += static_cast<std::size_t>(c0) * pc.tys[i];
          if (fs::ProjMulti(ds, pc, d_in + static_cast<std::size_t>(c0) * kSIn,
                            ni, d_proj + static_cast<std::size_t>(c0) * kSProj,
                            std::min(kChunk, nb - c0), kSIn, kSProj,
                            ifcache_spill_projection,
                            (narrow_qkv || split_qkv) ? &projection_scratch : nullptr)) {
            if (split_qkv)
              ++q8_split_quant_builds;
            else
              ++narrow_qkv_projection_launches;
          }
        }
    } else {
      GenericG(L.attn_q, iq, Qb);
      GenericG(L.attn_gate, iq, Gb);
      GenericG(L.attn_rel, iq, Rb);
      GenericG(L.attn_k, ik, Kb);
      GenericG(L.attn_v, iv, Vb);
    }
    if (verify_phases &&
        (cross_pass_projection_probe || narrow_projection_width || split_projection_width))
      verify_phases->End(ds);
    float* dynK = d_dyn;
    float* dynV = d_dyn + 32;
    if (fuse_tiny) {
      // computed inside the projection launch
    } else if (F.tiny) {
      fs::TinyJobs tj{};
      tj.n = 0;
      auto add = [&](const TensorRef& t, const float* x, float* y, int rows) {
        tj.w[tj.n] = D(t);
        tj.type[tj.n] = static_cast<int>(t.type);
        tj.x[tj.n] = x;
        tj.y[tj.n] = y;
        tj.rows[tj.n] = rows;
        tj.xs[tj.n] = kSIn;
        tj.ys[tj.n] = (y == d_sink) ? 24 : 64;
        ++tj.n;
      };
      add(L.attn_sink_proj, iq, d_sink, 24);
      if (!swa) {
        add(L.attn_k_conv_proj, ik, dynK, 32);
        add(L.attn_v_conv_proj, iv, dynV, 32);
      }
      fs::Tiny(ds, tj, nb);
    } else {
      GenericG(L.attn_sink_proj, iq, d_sink);
      if (!swa) {
        GenericG(L.attn_k_conv_proj, ik, dynK);
        GenericG(L.attn_v_conv_proj, iv, dynV);
      }
    }

    const bool output_w3 = F.decode_w3_output && nb <= decode_w3_attention_max_rows;
    const bool output_q2 = F.decode_q2_output && nb < kMmaRows;
    if (F.oproj)  // the output projection and the router, read during the
                  // attention
      Prefetch(output_w3 ? F.decode_w3_output
                                  : output_q2 ? F.decode_q2_output : D(L.attn_output),
               output_w3 ? F.decode_w3_output_bytes
                                  : output_q2 ? F.decode_q2_output_bytes : L.attn_output.size_bytes,
               ctl_half ? HW(L.ffn_gate_inp) : nullptr,
               ctl_half ? L.ffn_gate_inp.size_bytes / 2 : 0);
    // C. conv + clip + KV write (in the attention launch for distinct
    // sessions' rows)
    fs::KvPrepArgs ka{};
    {
      ka.k = Kb;
      ka.v = Vb;
      ka.dk = swa ? nullptr : dynK;
      ka.dv = swa ? nullptr : dynV;
      ka.wk = DS(L.attn_k_conv);
      ka.wv = DS(L.attn_v_conv);
      ka.slot = slot;
      ka.slot_stride = slot_stride;
      ka.conv_off_k = kConvOffK;
      ka.conv_off_v = kConvOffV;
      ka.pos = pos;
      ka.scale = 1.0f / std::sqrt(static_cast<float>((swa ? 1 : 2) * 4 + 1));
      ka.qk_thr = cfg->qk_clip;
      ka.eps = cfg->rms_eps;
      ka.ld = kSProj;
      ka.ldd = 64;
      ka.cap = VCap(slot_idx);
      ka.ri = VRows();
      ka.canonical_e4m3 = !swa && full_kv_e4m3;
      if (verify_mode)
        fs::KvPrep(ds, ka, nb, ifcache_kv_prep_pair_reduce);
    }
    if (verify_phases && verify_phases->profile_final_layer &&
        ip + 1 == static_cast<int>(cfg->n_phys)) {
      // K/Vを全候補で構築する場合に短縮対象となるGPU区間を測る。
      verify_phases->final_layer_tail = verify_phases->ranges.size();
      verify_phases->Begin(ds, VerifyPhase::kFinalLayerTail);
    }

    // D. attention + gate
    {
      const bool grouped = verify_mode && verify_one_session && !swa &&
                           ifcache_kv_group_rows > 0;
      auto aa = grouped ? verify_attention_options : fs::AttnArgs{};
      // 全注意のスロットは最大文脈長を確保し、ウィンドウのように周回しない。
      // 単独の各候補は同一バケットに収まるため、ホストの分割幅もそのまま使える。
      aa.linear_full_kv = !swa &&
          (verify_mode
               ? IsNarrowVerifyAttentionActive(nb, verify_one_session)
               : !sparse_decode &&
                     IsNarrowAttentionWidth(ifcache_decode_narrow_attn, nb, false));
      aa.slot = slot;
      aa.slot_stride = slot_stride;
      aa.pos = pos;
      if (grouped && nb > 1 && ifcache_verify_attn_host_live_splits)
        aa.verify_live_splits = d_step + 3 * kMaxB;
      if (grouped && !verify_sparse && IsPackedVerifyKvEnabled()) {
        aa.packed_kv = d_packed_verify_kv + slot_idx;
        aa.packed_kv_end = pos;
        aa.verify_v_tiled = ifcache_verify_v_tiled;
      }
      if (!swa && active_dense_kv_end_split > 0 && dense_kv_packed_visits[slot_idx]) {
        aa.dense_kv_end_split = active_dense_kv_end_split;
        aa.dense_kv_format = active_dense_kv_format;
        aa.packed_kv = d_packed_verify_kv + slot_idx;
      }
      aa.q = Qb;
      aa.r = Rb;
      aa.qscale = DS(L.attn_q_clip);
      aa.rclip = DS(L.attn_rel_clip);
      aa.bt = F.bt;
      aa.sink = d_sink;
      aa.gate = Gb;
      aa.out = d_ob;
      aa.ws_o = d_ws_o;
      aa.ws_m = d_ws_m;
      aa.ws_l = d_ws_l;
      aa.swa = swa ? 1 : 0;
      aa.qk_int8 = !swa && active_dense_int8_qk;
      aa.canonical_e4m3 = ka.canonical_e4m3;
      if (swa) {
        aa.chunk = 128;
        aa.nsplit = 8;
      } else {
        const int chunk = FullAttentionSplitLength(bucket_ctx);
        aa.chunk = chunk;
        aa.nsplit = (bucket_ctx + chunk - 1) / chunk;
      }
      aa.qk_thr = cfg->qk_clip;
      aa.r_thr = cfg->rel_clip;
      aa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      aa.tau_alpha = cfg->log_scale_alpha;
      aa.ldp = kSProj;
      aa.ws_tok = static_cast<int>(kMaxSplit * 8 * 12);
      if (verify_phases)
        verify_phases->Begin(ds, swa ? VerifyPhase::kWindowAttention
                                     : VerifyPhase::kFullAttention);
      if (!verify_mode && !swa && sparse_decode) {
        fs::SparseKvAttnDecode(ds, ka, aa,
                               shared_kv_summary ? active_key_summary[slot_idx]
                                                 : sparse_kv_summary[slot_idx],
                               sparse_kv_budget, sparse_kv_mask, sparse_kv_blocks,
                               sparse_decode_mandatory ? d_step + 2 * kMaxB : nullptr,
                               {.reuse = sparse_kv_select_history[slot_idx],
                                .compact = sparse_kv_select_compact,
                                .prepared = sparse_kv_prepared_query,
                                .diagnostics = prefill_far_kv_trace});
      } else if (verify_mode && !swa && verify_sparse) {
        fs::SparseKvVerify(ds, aa, nb,
                           shared_kv_summary ? active_key_summary[slot_idx]
                                             : sparse_kv_summary[slot_idx],
                           sparse_kv_budget, sparse_kv_mask, sparse_kv_blocks,
                           verify_sparse_share_this_step ? sparse_kv_share_jobs : nullptr,
                           sparse_verify_share_adaptive);
      } else if (!verify_mode) {
        fs::KvAttnDecode(ds, ka, aa, nb);
      } else {
        const int attention_chunk =
            VerifyAttentionChunk(nb, verify_one_session && !swa);
        aa.verify_chunk_rows = attention_chunk;
        aa.kv_lds_tail_avoid_spills = ifcache_spill_attention;
        aa.kv_history_wide = aa.kv_history_wide && nb == 64 &&
                            attention_chunk == kFiveGroupVerifyAttentionChunk &&
                            ifcache_kv_group_rows == 5;
        const bool share_kv = IsVerifyKvShare64(nb, verify_one_session && !swa);
        // 25+25+14（幅64）と25+25+25+21（幅96）は、いずれも
        // チャンク境界をまたがない最大5位置の組に分かれる。
        const bool batchable_width =
            nb == Engine::kStandardVerifyRows || nb == kMaxB;
        const bool batch_chunks = ifcache_verify_attn_chunk_batch && grouped &&
                                  !share_kv && batchable_width &&
                                  attention_chunk == kFiveGroupVerifyAttentionChunk &&
                                  ifcache_kv_group_rows == 5;
        if (aa.kv_history_wide || batch_chunks) {
          constexpr int kFirstDecodeBucket = 2048;
          // バケット内のどの位置でも完全な遠方履歴になる分割だけを
          // 専用起動に渡し、同じグラフをそのバケット全体で再利用する。
          const int wide_history_min_pos =
              ifcache_verify_wide_attn_tile_order && batch_chunks &&
                      nb == Engine::kStandardVerifyRows &&
                      bucket_ctx > kFirstDecodeBucket
                  ? bucket_ctx / 2 + verify_history_band * kVerifyHistoryBandRows
                  : 0;
          fs::AttnDecodeRows(ds, aa, nb, ifcache_kv_group_rows,
                             ifcache_spill_attention, verify_split_grid,
                             ifcache_verify_attn_l2_stripe, wide_history_min_pos);
        } else {
          for (int c0 = 0; c0 < nb; c0 += attention_chunk) {
            const int cn = std::min(attention_chunk, nb - c0);
            const std::size_t o = static_cast<std::size_t>(c0);
            fs::AttnArgs ac = aa;
            ac.slot = aa.slot + o * aa.slot_stride;
            ac.pos = aa.pos + o;
            if (aa.verify_live_splits)
              ac.verify_live_splits = aa.verify_live_splits + o;
            ac.q = aa.q + o * kSProj;
            ac.r = aa.r + o * kSProj;
            ac.gate = aa.gate + o * kSProj;
            ac.sink = aa.sink + o * 24;
            ac.out = aa.out + o * kQ;
            if (share_kv && cn > ifcache_kv_group_rows)
              fs::AttnDecodeRowsSharedKv(ds, ac, cn);
            else if (grouped && cn > 1)
              fs::AttnDecodeRows(ds, ac, cn, ifcache_kv_group_rows,
                                 ifcache_spill_attention, verify_split_grid);
            else
              fs::AttnDecode(ds, ac, cn);
          }
        }
      }
    }
    if (verify_phases) verify_phases->End(ds);
    if (verify_phases && narrow_projection_width)
      verify_phases->Begin(ds, VerifyPhase::kOutputProjection);
    if (output_w3) {
      fs::GemvDenseW3Output(ds, F.decode_w3_output, d_ob, d_ao, kEmbd, nb,
                           projection_scratch);
    } else if (output_q2) {
      fs::GemvNvfp4Output(ds, F.decode_q2_output, d_ob, d_ao, kEmbd, nb);
      if (!decode_q2_output_logged) {
        std::fprintf(stderr, "inkling2: decode Q2 narrow output dispatched width=%d\n", nb);
        decode_q2_output_logged = true;
      }
    } else if (F.oproj)
      if (nb >= kMmaRows) {
        fs::QuantRows(ds, kQ, d_ob, 1, kQ, nb, d_qa, d_qs);
        fs::GemvMma(ds, kQ, D(L.attn_output), d_qa, d_qs, d_ao, kEmbd, 0.f,
                    nb, ifcache_projection_register_reduce, nullptr);
      } else if (narrow_projection_width &&
                 (ifcache_narrow_projection == NarrowProjectionMode::kOutput ||
                  ifcache_narrow_projection == NarrowProjectionMode::kBoth)) {
        fs::GemvQ8Narrow(ds, D(L.attn_output), d_ob, d_ao, kEmbd, nb,
                         projection_scratch);
        ++narrow_output_projection_launches;
      } else
        for (int c0 = 0; c0 < nb; c0 += kChunk)
          fs::GemvQ8(ds, kQ, D(L.attn_output),
                     d_ob + static_cast<std::size_t>(c0) * kQ,
                     d_ao + static_cast<std::size_t>(c0) * kEmbd, kEmbd, 0.f,
                     std::min(kChunk, nb - c0));
    else
      GenericG(L.attn_output, d_ob, d_ao);
    if (verify_phases && narrow_projection_width)
      verify_phases->End(ds);
    {
      fs::ConvResidArgs ca{};
      ca.x = d_ao;
      ca.w = DS(L.attn_post_conv);
      ca.slot = slot;
      ca.slot_stride = slot_stride;
      ca.conv_off = kConvOffAttn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.residual = initial_residual;
      ca.blk = nullptr;
      ca.cap = VCap(slot_idx);
      ca.ri = VRows();
      if (ip % static_cast<int>(cfg->attn_res_block) == 0) {
        ca.blk = NewBlock();
        d_states[d_ns++] = ca.blk;
      }
      pend.on = true;
      pend.a = ca;
    }

    // F. MoE input
    if (!msg) {
      const float* nwp[1] = {DS(L.ffn_norm)};
      DMix(cur, DS(L.ffn_res_query), 1, d_h, nwp);
    } else {
      DMix(cur, DS(L.ffn_res_query), 1, d_mixf);
      fs::CtlJobs cj{};
      cj.n = 1;
      const LoopController& c = L.loop[kStreamFfn];
      cj.x[0] = d_mixf;
      cj.msg[0] = msg + 3 * kEmbd;
      cj.down[0] = HW(c.down);
      cj.gain[0] = HW(c.gain);
      cj.forget[0] = HW(c.forget);
      cj.half = ctl_half;
      cj.g64[0] = d_g64;
      cj.out[0] = d_ctl;
      cj.xs[0] = kEmbd;
      cj.ms[0] = kSCtl * static_cast<int>(cfg->CoreLen());
      cj.gs[0] = 4 * 64;
      cj.os[0] = kSCtl;
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
      fs::NormJobs nj{};
      nj.n = 1;
      nj.x[0] = d_ctl;
      nj.w[0] = DS(L.ffn_norm);
      nj.out[0] = d_h;
      nj.xs[0] = kSCtl;
      nj.os[0] = kEmbd;
      fs::CtlApplyRms(ds, cj, nj, d_ccnt, cfg->rms_eps, nb);
    }

    // G. MoE
    const bool use_w3 = F.decode_w3_gate.rows != nullptr;
    const bool use_q2 = F.decode_q2_gate != nullptr;
    const int moe_format = use_w3 ? F.decode_w3_format : use_q2 ? fs::kFmtNvfp4 : F.moe;
    const bool native_nvfp4 = !use_w3 && !use_q2 && moe_format == fs::kFmtNvfp4;
    const bool narrow_nvfp4 = native_nvfp4 && nb == 1;
    const bool group_moe_rows = ifcache_moe_group_rows > 0 && nb >= ifcache_moe_group_rows;
    const auto shared_quant = decode_nvfp4_shared_quant;
    const bool route_gate_quant = narrow_nvfp4 && !(verify_mode && group_moe_rows) &&
                                 shared_quant == Nvfp4SharedQuant::kGateUpRouter;
    if (verify_phases) {
      const auto phase = use_w3 ? VerifyPhase::kMoe
                       : moe_format == fs::kFmtNvfp4 ? VerifyPhase::kMoeNvfp4
                       : moe_format == fs::kFmtQ8 ? VerifyPhase::kMoeQ8 : VerifyPhase::kMoe;
      verify_phases->Begin(ds, phase);
    }
    const int E = static_cast<int>(cfg->n_expert);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    const auto* gate_weights = use_w3 ? F.decode_w3_gate.rows
        : use_q2 ? F.decode_q2_gate : D(L.ffn_gate_up_exps);
    const auto* down_weights = use_w3 ? F.decode_w3_down.rows
        : use_q2 ? F.decode_q2_down : D(L.ffn_down_exps);
    const float* gate_factors = use_w3 ? F.decode_w3_gate.factors
        : L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr;
    const float* down_factors = use_w3 ? F.decode_w3_down.factors
        : L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr;
    fs::Router(ds, HW(L.ffn_gate_inp), DS(L.exp_probs_b), d_h, d_rlog,
               d_counter, d_ids8, d_wts8, cfg->expert_weights_scale, nb,
               ctl_half, route_gate_quant ? d_groups.qx : nullptr);
    constexpr int kExpertSlots = 8;
    const bool prune_experts = approx_moe_expert_prune && moe_format >= 0;
    if (prune_experts) {
      fs::PruneMoeExperts(ds, {d_ids8, d_wts8, d_moe_part, nb});
      if (approx_moe_expert_prune_profile) {
        std::array<int, kMaxB * kExpertSlots> ids{};
        const int pairs = nb * kExpertSlots;
        Check(hipMemcpyAsync(ids.data(), d_ids8, pairs * sizeof(int),
                             hipMemcpyDeviceToHost, ds), "expert prune IDs");
        Check(hipStreamSynchronize(ds), "expert prune profile sync");
        const auto dropped = std::count(ids.begin(), ids.begin() + pairs, -1);
        std::fprintf(stderr,
                     "moe-expert-prune rows=%d slot=%d dropped=%zu pairs=%d\n",
                     nb, slot_idx, static_cast<size_t>(dropped), pairs);
      }
    }
    // Many rows, a full chunk, or six or more consecutive rows of one session
    // (which share most experts): each used expert's weights read once for all
    // its pairs. Fewer rows, and other sessions' rows (which share fewer
    // experts), run per pair.
    // 少数候補でも同じexpertは一つのグループに集め、端数は既存の
    // 有効行だけを処理する経路を使う。単独生成とQ8は従来どおり。
    const bool narrow_moe = !use_w3 && ifcache_verify_narrow_moe && verify_one_session &&
                            moe_format == fs::kFmtNvfp4 && nb >= 2 && nb <= 5;
    const bool fuse_quant = verify_mode && ifcache_moe_gu_quant_min_rows > 0 &&
                            nb >= ifcache_moe_gu_quant_min_rows && nff == 1152 &&
                            (!use_w3 || ifcache_moe_gu_quant_mode <= 2);
    const bool expert_dispatch =
        verify_mode && verify_one_session && nb >= fs::kMoeExpertMmaRows &&
        (use_w3 ? w3x_expert_wmma
                : ifcache_moe_expert_dispatch && moe_format == fs::kFmtNvfp4 &&
                      !ifcache_moe_group_tail_specialize &&
                      (!fuse_quant || (!ifcache_moe_gu_dense_groups &&
                                       ifcache_moe_gu_quant_mode <= 2)));
    if (moe_format >= 0 &&
        (verify_mode ? narrow_moe || expert_dispatch || group_moe_rows
                     : nb >= kChunk)) {
      const int slots = std::min(E, 8 * nb);
      const bool compact_groups = use_w3 || narrow_moe || expert_dispatch || ifcache_moe_group_compact;
      const bool mask_tail = use_w3 || narrow_moe || expert_dispatch || ifcache_moe_group_mask_tail;
      const bool specialize_tail = !use_w3 && compact_groups &&
                                   ifcache_moe_group_tail_specialize;
      const bool dense_groups = !use_w3 && ifcache_moe_gu_dense_groups && fuse_quant &&
          verify_one_session && moe_format == fs::kFmtNvfp4 &&
          compact_groups && mask_tail && !specialize_tail;
      const bool tile_down = !use_w3 && fuse_quant && !dense_groups && ifcache_moe_gu_quant_mode == 2 &&
          verify_one_session && nb == Engine::kStandardVerifyRows &&
          ifcache_moe_down_act_tile && ifcache_moe_group_compact &&
          ifcache_moe_group_mask_tail && !specialize_tail;
      const bool adaptive_quant =
          fuse_quant && !dense_groups && ifcache_moe_gu_quant_mode == 4;
      auto groups = d_groups;
      if (use_w3 && expert_dispatch) {
        groups.mma_slots = std::min(E, kExpertSlots * nb / fs::kMoeExpertMmaRows);
      } else {
        groups.mma_groups = nullptr;
      }
      if (!adaptive_quant)
        groups.fuse_gate = nullptr;
      if (!dense_groups)
        groups.dense_fused_pair = nullptr;
      if (!adaptive_quant && !dense_groups)
        groups.adaptive_qx = nullptr;
      fs::MoeRouteGroup(ds, d_ids8, 8 * nb, groups, prune_experts,
                       adaptive_quant ? ifcache_moe_gu_quant_min_saved_pct : 0,
                       mask_tail && !specialize_tail,
                       verify_mode && ifcache_moe_route_parallel_prefix);
      if (verify_phases && verify_moe_tail_profile) {
        // 診断専用。同期を追加するため、速度比較とは別の実行で使う。
        std::array<int, 128> expert_counts{};
        int used = 0;
        Check(hipMemcpyAsync(&used, d_groups.nd, sizeof(used),
                             hipMemcpyDeviceToHost, ds), "MoE expert count");
        Check(hipMemcpyAsync(expert_counts.data(), d_groups.un,
                             expert_counts.size() * sizeof(int),
                             hipMemcpyDeviceToHost, ds), "MoE expert sizes");
        std::array<int, 3> fusion{};
        std::array<std::uint8_t, 8 * kMaxB> dense_pairs{};
        if (adaptive_quant)
          Check(hipMemcpyAsync(fusion.data(), groups.fuse_gate, sizeof(fusion),
                               hipMemcpyDeviceToHost, ds), "MoE fusion decision");
        if (dense_groups)
          Check(hipMemcpyAsync(dense_pairs.data(), groups.dense_fused_pair, 8 * nb,
                               hipMemcpyDeviceToHost, ds), "MoE dense group pairs");
        Check(hipStreamSynchronize(ds), "MoE tail profile sync");
        if (adaptive_quant)
          std::fprintf(stderr,
                       "verify-moe-fusion rows=%d slot=%d fused=%d single=%d batched=%d\n",
                       nb, slot_idx, fusion[0], fusion[1], fusion[2]);
        if (used < 0 || used > E || used > static_cast<int>(expert_counts.size()))
          throw std::runtime_error("inkling2: invalid MoE profile group count");
        std::array<int, 4> groups{};
        int active_pairs = 0;
        int mma_pairs = 0;
        for (int i = 0; i < used; ++i) {
          const int count = expert_counts[i];
          if (count <= 0 || count > nb)
            throw std::runtime_error("inkling2: invalid MoE profile expert size");
          groups[0] += count / 4;
          active_pairs += count;
          if (expert_dispatch)
            mma_pairs += count - count % fs::kMoeExpertMmaRows;
          if (const int tail = count % 4)
            ++groups[tail];
        }
        std::fprintf(stderr,
                     "verify-moe-tails rows=%d slot=%d fmt=%d full=%d "
                     "tail1=%d tail2=%d tail3=%d specialized2=%d specialized3=%d\n",
                     nb, slot_idx, moe_format, groups[0], groups[1], groups[2],
                     groups[3], specialize_tail ? groups[2] : 0,
                     specialize_tail ? groups[3] : 0);
        if (expert_dispatch)
          std::fprintf(stderr,
                       "verify-moe-expert-dispatch rows=%d slot=%d mma=%d vector=%d\n",
                       nb, slot_idx, mma_pairs, active_pairs - mma_pairs);
        if (dense_groups) {
          const int fused = static_cast<int>(std::count(
              dense_pairs.begin(), dense_pairs.begin() + 8 * nb, std::uint8_t{1}));
          std::fprintf(stderr,
                       "verify-moe-dense-groups rows=%d slot=%d fused=%d fallback=%d\n",
                       nb, slot_idx, fused, active_pairs - fused);
        }
      }
      const bool prefetch_experts = !narrow_moe && ifcache_moe_prefetch_kib > 0;
      if (prefetch_experts) {
        Check(hipEventRecord(ev_pf, ds), "expert prefetch fork");
        Check(hipStreamWaitEvent(dps, ev_pf, 0), "expert prefetch fork");
        const std::size_t expert_bytes = use_w3 ? F.decode_w3_gate_expert_bytes
            : use_q2 ? F.decode_q2_gate_expert_bytes : L.ffn_gate_up_exps.size_bytes / E;
        fs::MoeTouchFirst(dps, gate_weights, expert_bytes,
                          static_cast<std::size_t>(ifcache_moe_prefetch_kib) * 1024,
                          d_groups);
        pf_open = true;
      }
      fs::MoeQuantGrouped(ds, moe_format, d_h, nb, kEmbd, groups, nullptr);
      if (prefetch_experts)
        PrefetchJoin();
      auto down_groups = groups;
      fs::MoeGuGrouped(ds, moe_format, gate_weights, gate_factors,
                       groups, slots, d_act8, nff, cfg->situ_beta,
                       cfg->situ_linear_beta, compact_groups,
                       mask_tail, specialize_tail,
                       fuse_quant ? ifcache_moe_gu_quant_mode : 0, tile_down,
                       expert_dispatch);
      if (adaptive_quant || dense_groups) {
        // GPUの判定で融合済みの量子化を省き、両経路は同じ出力を使う。
        down_groups.qx = groups.adaptive_qx;
        fs::MoeQuantGrouped(ds, moe_format, d_act8, 8 * nb, nff, down_groups,
                            prune_experts ? d_ids8 : nullptr);
      } else if (fuse_quant) {
        // gate/upの入力と出力は別バッファ。downだけが量子化後の出力を読む。
        down_groups.qx = d_act8;
      } else {
        fs::MoeQuantGrouped(ds, moe_format, d_act8, 8 * nb, nff, groups,
                            prune_experts ? d_ids8 : nullptr);
      }
      fs::MoeDownGrouped(ds, moe_format, down_weights, down_factors,
                         down_groups, slots, d_wts8, d_moe_part, kEmbd,
                         compact_groups, mask_tail, specialize_tail, tile_down,
                         expert_dispatch);
    } else if (moe_format >= 0) {
      const bool profile_nvfp4 = native_nvfp4 && decode_nvfp4_phases &&
                                 ip == decode_nvfp4_down_pack_layer;
      const bool share_w3 = use_w3 && w3x_shared_quant;
      const void* prepared_down = narrow_nvfp4 && !verify_mode ? F.decode_nvfp4_down_pack : nullptr;
      const bool share_gate = share_w3 || route_gate_quant ||
          (narrow_nvfp4 && (shared_quant == Nvfp4SharedQuant::kGateUp ||
                            shared_quant == Nvfp4SharedQuant::kBoth));
      const bool share_down = share_w3 ||
          (narrow_nvfp4 && !prepared_down && (shared_quant == Nvfp4SharedQuant::kDown ||
                                             shared_quant == Nvfp4SharedQuant::kBoth));
      const fs::MoeGroups narrow_quant{.qx = d_groups.qx};
      const int narrow_format = ifcache_decode_nvfp4_register_unpack && narrow_nvfp4
                                    ? fs::kFmtNvfp4Register : moe_format;
      if (profile_nvfp4)
        decode_nvfp4_phases->Begin(ds, VerifyPhase::kDecodeNvfp4GateUp);
      if (share_gate && !route_gate_quant)
        fs::MoeQuantGrouped(ds, moe_format, d_h, nb, kEmbd, narrow_quant, nullptr);
      fs::MoeGu(ds, narrow_format, gate_weights, gate_factors, d_h,
                d_ids8, d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, nb,
                prune_experts, share_gate ? narrow_quant.qx : nullptr);
      if (profile_nvfp4) {
        decode_nvfp4_phases->End(ds);
        decode_nvfp4_phases->Begin(ds, VerifyPhase::kDecodeNvfp4Down);
      }
      // 同じグラフのストリーム順で、gate/upが読み終えた作業領域を再利用する。
      if (share_down)
        fs::MoeQuantGrouped(ds, moe_format, d_act8, kExpertSlots * nb, nff,
                            narrow_quant, prune_experts ? d_ids8 : nullptr);
      fs::MoeDownE(ds, narrow_format, down_weights, down_factors, d_act8,
                   d_ids8, d_wts8, d_moe_part, kEmbd, nb, prune_experts,
                   prepared_down, ifcache_decode_nvfp4_down_pack_fp16,
                   share_down ? narrow_quant.qx : nullptr);
      if (profile_nvfp4)
        decode_nvfp4_phases->End(ds);
    } else {
      fs::RouteBuild(ds, d_ids8, 8, E, off_d, sorted_d);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_gate_up_exps.type),
                  D(L.ffn_gate_up_exps), 2 * nff, kEmbd, E,
                  L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr, d_h,
                  kEmbd, 8, sorted_d, off_d, gu, 2 * nff, 8);
      kk::Situ(ds, gu, act, nff, 8, cfg->situ_beta, cfg->situ_linear_beta);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_down_exps.type),
                  D(L.ffn_down_exps), kEmbd, nff, E,
                  L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, act, nff,
                  0, sorted_d, off_d, ye, kEmbd, 8);
      kk::MoeCombine(ds, ye, d_wts8, d_moe, kEmbd, 1, 8);
    }
    if (verify_phases) verify_phases->End(ds);
    {
      fs::ConvResidArgs ca{};
      ca.x = moe_format >= 0 ? d_moe_part : d_moe;
      ca.nsum = moe_format >= 0 ? 8 : 0;
      ca.w = DS(L.ffn_post_conv);
      ca.slot = slot;
      ca.slot_stride = slot_stride;
      ca.conv_off = kConvOffFfn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.blk = nullptr;
      ca.cap = VCap(slot_idx);
      ca.ri = VRows();
      pend.on = true;
      pend.a = ca;
    }
  }

  bool UseReadyMessageOverlap() const {
    return ifcache_ready_message_overlap && !ifcache_decode_message_overlap &&
           verify_mode && verify_one_session &&
           nb >= 2 && nb <= kNarrowAttentionMaxRows &&
           ifcache_message_layers > 0 &&
           ifcache_message_layers < static_cast<int>(cfg->CoreLen()) &&
           !IsCrossPassProjectionPrefetchActive();
  }

  /// Enqueues the whole decode step on `ds` (captured or run directly).
  void BuildDecode(int bucket_ctx, bool approx_head, bool head_tile_argmax,
                   int verify_split_grid = 0) {
    float* cur = d_cur;
    float* bankout = d_bankout;
    static const bool direct_prelude =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_PRELUDE_DIRECT", true);
    static const bool swap_bank =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_DECODE_BANK_SWAP", true);
    pend.on = false;
    kk::EmbedRows(ds, static_cast<int>(w->token_embd.type), D(w->token_embd),
                  kEmbd, d_step, nb, cur, kEmbd);
    kk::RmsNorm(ds, cur, kEmbd, DS(w->token_embd_norm), cur, kEmbd, kEmbd, nb,
                cfg->rms_eps);
    nblk_alloc = 0;
    d_ns = 0;
    int visit = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) {
      DLayer(ip, ip, nullptr, bucket_ctx, cur, nullptr, verify_split_grid, false);
      CaptureLoopFeature(visit, cur, DecodeLoopFeatures(), nb, ds);
      ++visit;
    }
    FlushPending();
    Check(hipMemcpyAsync(d_prelude, cur, nb * kEmbd * 4,
                         hipMemcpyDeviceToDevice, ds),
          "prelude");
    const int prelude_n = d_ns;
    const int core_len = static_cast<int>(cfg->CoreLen());
    const bool prefetch_across_pass = IsCrossPassProjectionPrefetchActive();
    const int group = ifcache_message_layers > 0 ? ifcache_message_layers : core_len;
    const bool overlap_messages =
        group < core_len && (ifcache_decode_message_overlap || UseReadyMessageOverlap());
    struct MessageFlight {
      hipStream_t main_stream;
      hipStream_t side_stream;
      bool pending = false;
      ~MessageFlight() {
        if (!pending)
          return;
        // グラフ捕捉中の失敗は CaptureGraph が終了処理する。通常起動で
        // 例外が出た場合だけ、作業領域を再利用する前に副ストリームを排出する。
        hipStreamCaptureStatus status{};
        if (hipStreamIsCapturing(main_stream, &status) == hipSuccess &&
            status == hipStreamCaptureStatusNone)
          (void)hipStreamSynchronize(side_stream);
      }
    } message_flight{ds, ps};
    const float* bank[16];
    int bank_n = 0;
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      if (pass > 0) {
        // 同じ物理層の既存の先読みを、残差確定とメッセージ構築の前へ移す。
        if (prefetch_across_pass)
          PrefetchQueryProjection(static_cast<int>(cfg->core_start));
        FlushPending();
        bank_n = 0;
        for (int i = prelude_n + 1; i < d_ns; ++i)
          bank[bank_n++] = d_states[i];
        if (swap_bank)
          std::swap(cur, bankout);
        else
          Check(hipMemcpyAsync(bankout, cur, nb * kEmbd * 4,
                               hipMemcpyDeviceToDevice, ds),
                "bankout");
        if (!direct_prelude)
          Check(hipMemcpyAsync(cur, d_prelude, nb * kEmbd * 4,
                               hipMemcpyDeviceToDevice, ds),
                "restore");
        d_ns = prelude_n;
      }
      for (int ip = static_cast<int>(cfg->core_start);
           ip < static_cast<int>(cfg->core_end); ++ip) {
        if (pass == 0) {
          DLayer(ip, ip, nullptr, bucket_ctx, cur, nullptr, verify_split_grid, false);
        } else {
          const int offset = ip - static_cast<int>(cfg->core_start);
          if (offset % group == 0) {
            // The messages of every core layer of this pass come from the same
            // bank (the previous pass), so each launch mixes one group:
            // [token][core layer][4][2304].
            const auto mix_messages = [&](hipStream_t stream, int first) {
              fs::MixJob mj{};
              mj.ntok = nb;
              for (int i = 0; i < bank_n; ++i)
                mj.st[mj.n++] = bank[i];
              mj.st[mj.n++] = bankout;
              mj.query = msgq_all + static_cast<std::size_t>(first) * kSCtl;
              mj.out = d_msgs + static_cast<std::size_t>(first) * kSCtl;
              mj.nq = 4 * std::min(group, core_len - first);
              mj.ostride = core_len * kSCtl;
              fs::Mix(stream, mj, cfg->rms_eps);
            };
            if (overlap_messages && offset > 0) {
              Check(hipStreamWaitEvent(ds, ev_decode_msg_join, 0), "decode message join");
              message_flight.pending = false;
            } else {
              mix_messages(ds, offset);
            }
            if (overlap_messages && offset + group < core_len) {
              // 次のグループだけを、前周回の確定済みバンクから別領域へ書く。
              Check(hipEventRecord(ev_decode_msg_fork, ds), "decode message fork");
              Check(hipStreamWaitEvent(ps, ev_decode_msg_fork, 0), "decode message fork");
              message_flight.pending = true;
              mix_messages(ps, offset + group);
              Check(hipEventRecord(ev_decode_msg_join, ps), "decode message ready");
            }
          }
          const int slot = static_cast<int>(cfg->n_phys) +
                           (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          DLayer(
              ip, slot,
              d_msgs + static_cast<std::size_t>(ip - cfg->core_start) * kSCtl,
              bucket_ctx, cur,
              direct_prelude && ip == static_cast<int>(cfg->core_start)
                  ? d_prelude : nullptr,
              verify_split_grid, prefetch_across_pass && offset == 0);
        }
        CaptureLoopFeature(visit, cur, DecodeLoopFeatures(), nb, ds);
        ++visit;
      }
    }
    const bool project_loop = dsp && dsp->overlaps_loop_projection();
    if (project_loop) {
      Check(hipEventRecord(ev_loop_ready, ds), "loop features ready");
      Check(hipStreamWaitEvent(ps, ev_loop_ready, 0), "loop features wait");
      dsp->ProjectLoopFeatures(ps, DecodeLoopFeatures(), nb, d_loop_projection);
      Check(hipEventRecord(ev_loop_projected, ps), "loop projection ready");
    }
    for (int ip = static_cast<int>(cfg->core_end);
         ip < static_cast<int>(cfg->n_phys); ++ip) {
      DLayer(ip, ip, nullptr, bucket_ctx, cur, nullptr, verify_split_grid, false);
      CaptureLoopFeature(visit, cur, DecodeLoopFeatures(), nb, ds);
      ++visit;
    }
    DMix(cur, DS(w->output_res_query), 1, d_mixf);
    kk::RmsNorm(ds, d_mixf, kEmbd, DS(w->output_norm), d_hn, kEmbd, kEmbd, nb,
                cfg->rms_eps);
    if (dsp)
      CaptureFeature(ds, d_hn, nb, 3, d_feat);
    PrefetchJoin();
    if (verify_phases) verify_phases->Begin(ds, VerifyPhase::kHead);
    const int V = static_cast<int>(cfg->n_vocab_text);
    if (approx_head && ifcache_head_w3_certified) {
      fs::CertifiedW3HeadArgmax(ds, {D(w->output), certified_w3_head,
          certified_w3_head_bounds, d_hn, d_qa, d_qs, logits_d, d_amax_ws,
          certified_w3_head_exact, certified_w3_head_control, d_amax, V,
          cfg->logit_softcap, certified_w3_head_counters});
    } else if (approx_head) {
      fs::ApproxHeadArgmax(ds, {D(w->output), approx_head_weights, d_hn,
                              logits_d, d_amax_ws, approx_head_exact,
                              approx_head_control, d_amax, V, cfg->logit_softcap});
    } else if (approx_head_int4) {
      fs::QuantRows(ds, kEmbd, d_hn, 1, kEmbd, nb, d_qa, d_qs);
      fs::ScoreInt4Head(ds, approx_head_weights, d_qa, d_qs, logits_d, V, nb,
                        cfg->logit_softcap);
    } else if (head_fast) {
      if (ifcache_head_mma_rows > 0 && nb >= ifcache_head_mma_rows) {
        fs::QuantRows(ds, kEmbd, d_hn, 1, kEmbd, nb, d_qa, d_qs);
        fs::GemvMma(ds, kEmbd, D(w->output), d_qa, d_qs, logits_d, V,
                    cfg->logit_softcap, nb, ifcache_projection_register_reduce,
                    head_tile_argmax ? d_head_tile_max : nullptr);
        if (head_tile_argmax)
          fs::HeadTileArgmax(ds, d_head_tile_max, nb, V, d_amax_ws, d_amax);
      } else
        for (int c0 = 0; c0 < nb; c0 += kChunk)
          fs::GemvQ8(ds, kEmbd, D(w->output),
                     d_hn + static_cast<std::size_t>(c0) * kEmbd,
                     logits_d + static_cast<std::size_t>(c0) * V, V,
                     cfg->logit_softcap, std::min(kChunk, nb - c0));
    } else {
      kk::Gemm(ds, static_cast<int>(w->output.type), D(w->output), V, kEmbd,
               d_hn, kEmbd, logits_d, V, 1);
      kk::Softcap(ds, logits_d, V, cfg->logit_softcap);
    }
    if (verify_phases) verify_phases->End(ds);
    if (project_loop)
      Check(hipStreamWaitEvent(ds, ev_loop_projected, 0), "loop projection join");
    if (verify_phases && verify_phases->final_layer_tail) {
      const auto index = *verify_phases->final_layer_tail;
      Check(hipEventRecord(verify_phases->ranges[index].end, ds),
            "verify final layer tail end");
    }
  }

  void KeepLoopProjection(Session& session, int row) {
    if (!dsp || !dsp->overlaps_loop_projection() ||
        session.draft_.loop_projection == nullptr || row < 0)
      return;
    Check(hipMemcpyAsync(session.draft_.loop_projection,
                         d_loop_projection + static_cast<std::size_t>(row) *
                                                 kLoopHeadRank,
                         kLoopHeadRank * sizeof(float), hipMemcpyDeviceToDevice,
                         ds),
          "keep loop projection");
    session.draft_.loop_projection_valid = true;
  }

  static int BucketCtx(int pos) {
    int c = 2048;
    while (c < pos + 1)
      c *= 2;
    return c;
  }

  /// Captures the decode step of the current `nb` and `ctx` into a graph.
  /// Returns graphs.end() when the capture was invalidated: the cache adapter
  /// issues hipMemcpy on the legacy stream from other threads without the
  /// engine mutex, and the runtime can refuse such a copy while a capture is
  /// open even in thread-local mode.
  std::map<std::int64_t, hipGraphExec_t>::iterator CaptureGraph(
      int ctx, std::int64_t key, bool approx_head, bool head_tile_argmax,
      int verify_split_grid = 0) {
    auto& map = verify_mode ? vgraphs : graphs;
    // 枝刈り集計はホストに読み戻す診断なので、グラフへ記録しない。
    if (approx_moe_expert_prune && approx_moe_expert_prune_profile)
      return map.end();
    // Exclusive: no cache or vision thread may issue a device call while the
    // capture is open.
    const std::unique_lock<std::shared_mutex> gate(CaptureGate());
    if (hipStreamBeginCapture(ds, hipStreamCaptureModeThreadLocal) !=
        hipSuccess) {
      (void)hipGetLastError();
      if (failed_graphs.insert(verify_mode ? -key : key).second)
        std::fprintf(
            stderr,
            "inkling2: decode graph capture could not start for context bucket "
            "%d, width %d; those steps run without a graph\n",
            ctx, nb);
      return map.end();
    }
    bool ok = true;
    try {
      BuildDecode(ctx, approx_head, head_tile_argmax, verify_split_grid);
    } catch (const std::exception&) {
      ok = false;
    }
    hipGraph_t g = nullptr;
    if (hipStreamEndCapture(ds, &g) != hipSuccess || g == nullptr)
      ok = false;
    hipGraphExec_t ex = nullptr;
    if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess)
      ok = false;
    if (g)
      (void)hipGraphDestroy(g);
    (void)hipGetLastError();
    if (!ok) {
      if (failed_graphs.insert(verify_mode ? -key : key).second)
        std::fprintf(stderr,
                     "inkling2: decode graph capture failed for context bucket "
                     "%d, width %d; those steps run without a graph\n",
                     ctx, nb);
      return map.end();
    }
    return map.emplace(key, ex).first;
  }

  /// All 48 visits can run through the batched fast kernels (needed for nb >
  /// 1).
  [[nodiscard]] bool BatchCapable() const {
    if (!head_fast)
      return false;
    for (const auto& f : lf)
      if (!f.proj || !f.oproj || !f.tiny || f.moe < 0)
        return false;
    return true;
  }

  void Decode(Session& ss, std::int32_t token, std::vector<float>* out,
              bool allow_sparse_kv = true, bool allow_approx_body = false) {
    Session* sp = &ss;
    std::vector<float>* op = out;
    DecodeN(&sp, &token, &op, 1, nullptr, nullptr, {}, nullptr, false,
            allow_sparse_kv, allow_approx_body);
  }

  void LaunchLinearSample(std::span<const Engine::LinearSample> linear, int n) {
    if (linear.empty())
      return;
    for (int r = 0; r < n; ++r) {
      h_ls_temp[r] = linear[r].temperature;
      h_ls_minp[r] = linear[r].min_p;
      h_ls_u[r] = linear[r].u;
    }
    Check(hipMemcpyAsync(d_ls_temp, h_ls_temp,
                         static_cast<std::size_t>(n) * sizeof(float),
                         hipMemcpyHostToDevice, ds),
          "ls temp");
    Check(hipMemcpyAsync(d_ls_minp, h_ls_minp,
                         static_cast<std::size_t>(n) * sizeof(float),
                         hipMemcpyHostToDevice, ds),
          "ls minp");
    Check(hipMemcpyAsync(d_ls_u, h_ls_u,
                         static_cast<std::size_t>(n) * sizeof(double),
                         hipMemcpyHostToDevice, ds),
          "ls u");
    fs::LinearSampleArgs la{};
    la.logits = logits_d;
    la.rows = n;
    la.vocab = static_cast<int>(cfg->n_vocab_text);
    la.temp = d_ls_temp;
    la.min_p = d_ls_minp;
    la.u = d_ls_u;
    la.ws = d_ls_ws;
    la.out = d_ls_out;
    fs::RowsLinearSample(ds, la);
    Check(hipMemcpyAsync(h_ls_out, d_ls_out,
                         static_cast<std::size_t>(n) * sizeof(int),
                         hipMemcpyDeviceToHost, ds),
          "ls out");
  }

  void ResetSparseSelection() {
    if (!sparse_kv_select_reuse)
      return;
    const auto bytes = fs::SparseKvSelectionStateBytes(sparse_kv_blocks);
    for (auto* state : sparse_kv_select_history)
      if (state != nullptr)
        Check(hipMemsetAsync(state, 0, bytes, ds), "sparse selection reset");
  }

  void PrepareSparseKv(Session& session, int pos, bool verification) {
    const int blocks = pos / fs::kSparseKvBlock;
    if (session.sparse_kv_generation_ == 0 ||
        session.sparse_kv_generation_ != sparse_kv_generation ||
        blocks < sparse_kv_built) {
      session.sparse_kv_generation_ = ++sparse_kv_generation;
      sparse_kv_built = 0;
      ResetSparseSelection();
    }
    if (blocks > sparse_kv_built) {
      if (sparse_kv_built == 0)
        std::fprintf(stderr, "inkling2: sparse %s K/V starts pos=%d budget=%d\n",
                     verification ? "verify" : "decode", pos, sparse_kv_budget);
      const auto* slots = direct_slots ? direct_slots : d_tbl;
      for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit) {
        auto& slot_state = session.slots_[visit];
        auto* summary = shared_kv_summary ? slot_state.key_summary : sparse_kv_summary[visit];
        const int first = shared_kv_summary ? slot_state.key_summary_blocks : sparse_kv_built;
        if (shared_kv_summary && summary != nullptr) {
          shared_kv_decode_reused += static_cast<std::size_t>(
              std::max(0, std::min(first, blocks) - sparse_kv_built));
          shared_kv_decode_scanned += static_cast<std::size_t>(std::max(0, blocks - first));
        }
        if (summary != nullptr && blocks > first) {
          fs::AttnArgs summary_args{};
          summary_args.slot = slots + visit;
          fs::BuildSparseKvSummaries(ds, summary_args, summary, first, blocks - first);
          if (shared_kv_summary)
            slot_state.key_summary_blocks = blocks;
        }
      }
      sparse_kv_built = blocks;
    }
  }

  /// One decode step of `n` (<= kMaxB) distinct sessions, one token each, as
  /// one graph launch: the weights are read once for all tokens.
  void DecodeN(Session* const* sess, const std::int32_t* tokens,
               std::vector<float>* const* outs, int n,
               std::int32_t* step_argmax = nullptr,
               const bool* pinned = nullptr,
               std::span<const Engine::LinearSample> linear = {},
               std::int32_t* step_sampled = nullptr,
               bool discard_logits = false, bool allow_sparse_kv = true,
               bool allow_approx_body = false) {
    nb = n;
    int maxpos = 0;
    constexpr int kDecodeWords = 2 * kMaxB;
    constexpr int kMandatoryWords = 4;
    static_assert(kDecodeWords + kMandatoryWords <= 4 * kMaxB);
    std::int32_t step[kDecodeWords + kMandatoryWords] = {};
    for (int b = 0; b < n; ++b) {
      const int pos = static_cast<int>(sess[b]->pos_);
      maxpos = std::max(maxpos, pos);
      step[b] = tokens[b];
      step[kMaxB + b] = pos;
    }
    const int ctx = BucketCtx(maxpos);
    sparse_decode = allow_sparse_kv && n == 1 && sparse_kv_budget != 0 &&
                    maxpos >= sparse_kv_budget;
    int step_words = kDecodeWords;
    if (sparse_decode && sparse_decode_mandatory) {
      const auto selection = PlanSparseKvMandatory(
          sess[0]->sparse_decode_mandatory_, maxpos, fs::kSparseKvBlock,
          fs::kSparseKvPinnedWindowRows);
      if (selection.Fits(sparse_kv_budget / fs::kSparseKvBlock)) {
        // Fixed device address keeps a captured graph valid for another request.
        std::ranges::copy(selection.blocks, step + kDecodeWords);
        step_words += kMandatoryWords;
        ++sparse_mandatory_steps;
        sparse_mandatory_blocks += static_cast<std::size_t>(selection.added_blocks);
      } else {
        sparse_decode = false;
        ++sparse_mandatory_fallbacks;
      }
    }
    // M2: the cache adapter writes state on the default stream; `ds` is
    // non-blocking, so order it.
    Check(hipStreamSynchronize(s), "pre-decode sync");
    std::array<fs::PackedVerifyKv, fs::kDecodeSlotVisits> dense_kv_table{};
    SelectDenseAttention(ctx, n, n == 1, false, false, allow_approx_body);
    if (active_dense_kv_end_split > 0)
      StageDenseKv(*sess[0], dense_kv_table, ctx, active_dense_kv_end_split,
                   dense_kv_decode_logged, "decode");
    Check(hipMemcpyAsync(d_step, step, step_words * sizeof(step[0]),
                         hipMemcpyHostToDevice, ds), "step");
    SelectDecodeSlots(n == 1 ? sess[0] : nullptr);
    PrepareDecodeSlotTables({sess, nullptr, n});
    if (sparse_decode && sparse_decode_only_with_verify && !sparse_decode_logged) {
      std::fprintf(stderr, "inkling2: sparse decode active pos=%d rows=1 budget=%d\n",
                   maxpos, sparse_kv_budget);
      sparse_decode_logged = true;
    }
    if (sparse_decode)
      PrepareSparseKv(*sess[0], maxpos, false);
    const bool can_shortlist_head =
        (approx_head_two_stage && approx_head_weights != nullptr) ||
        certified_w3_head != nullptr;
    const bool approx_head = can_shortlist_head && n == 1 && discard_logits &&
                             step_argmax != nullptr && linear.empty();
    const std::int64_t key = ctx * 128 + n + LoopGraphKey() +
                    (decode_prefetch ? (1 << 29) : 0) +
                    (approx_head ? (1 << 26) : 0) +
                    (sparse_decode ? (std::int64_t{1} << 40) : 0) +
                    (combined_dense_kv && active_dense_int8_qk
                         ? (std::int64_t{1} << 41) : 0) +
                    (dense_mxfp8_text_body && active_dense_kv_end_split > 0
                         ? (std::int64_t{1} << 42) : 0);
    std::optional<VerifyPhases> nvfp4_phases;
    if (profile_decode_nvfp4 && n == 1) {
      nvfp4_phases.emplace();
      decode_nvfp4_phases = &*nvfp4_phases;
      struct RestoreProfile {
        VerifyPhases*& active;
        ~RestoreProfile() { active = nullptr; }
      } restore{decode_nvfp4_phases};
      BuildDecode(ctx, approx_head, false);
    } else {
      auto it = graphs.find(key);
      if (it == graphs.end() && failed_graphs.count(key) == 0)
        it = CaptureGraph(ctx, key, approx_head, false);
      if (it != graphs.end())
        Check(hipGraphLaunch(it->second, ds), "graph launch");
      else
        BuildDecode(ctx, approx_head, false);
    }
    const std::size_t V = cfg->n_vocab_text;
    for (int b = 0; b < n; ++b) {
      if (discard_logits) {
        sess[b]->logits_.clear();
        sess[b]->logits_stale_ = false;
        continue;
      }
      if (outs[b] == nullptr) {  // device logits (Engine::Step)
        Check(hipMemcpyAsync(sess[b]->dlogits_, logits_d + b * V, V * 4,
                             hipMemcpyDeviceToDevice, ds),
              "logits copy");
        sess[b]->logits_stale_ = true;
        if (pinned != nullptr && pinned[b])
          Check(hipMemcpyAsync(h_rows + b * V, logits_d + b * V, V * 4,
                               hipMemcpyDeviceToHost, ds),
                "logits copy");
        continue;
      }
      outs[b]->resize(V);
      Check(hipMemcpyAsync(outs[b]->data(), logits_d + b * V, V * 4,
                           hipMemcpyDeviceToHost, ds),
            "logits copy");
      sess[b]->logits_stale_ = false;
    }
    if (step_argmax != nullptr) {
      if (!approx_head)
        fs::RowsArgmax(ds, logits_d, n, static_cast<int>(V), d_amax_ws, d_amax);
      Check(hipMemcpyAsync(h_amax, d_amax, static_cast<std::size_t>(n) * 4,
                           hipMemcpyDeviceToHost, ds),
            "argmax copy");
    }
    if (!linear.empty() && step_sampled != nullptr)
      LaunchLinearSample(linear, n);
    if (dsp) {
      Drafter::Rows rows[kMaxB];
      for (int b = 0; b < n; ++b)
        rows[b] = {.st = &sess[b]->draft_,
                   .feats = d_feat + static_cast<std::size_t>(b) *
                                         Drafter::kFeatureFloats,
                   .loop_features = dsp->captures_loop_features()
                                        ? DecodeLoopFeatures() +
                                              static_cast<std::size_t>(b) *
                                                  Drafter::kLoopFeatureFloats
                                        : nullptr,
                   .pos0 = sess[b]->pos_,
                   .n = 1,
                   .direct_loop = direct_loop_output != nullptr};
      dsp->InjectRows(ds, std::span<const Drafter::Rows>(rows, n));
      for (int b = 0; b < n; ++b)
        KeepLoopProjection(*sess[b], b);
    }
    Check(hipStreamSynchronize(ds), "decode sync");
    if (head_calibration_capture.is_open()) {
      std::array<float, kEmbd> row;
      for (int b = 0; b < n; ++b) {
        Check(hipMemcpy(row.data(), d_hn + b * kEmbd, sizeof(row), hipMemcpyDeviceToHost),
              "capture normalized INT4 head input");
        head_calibration_capture.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
      }
      head_calibration_capture.flush();
      if (!head_calibration_capture)
        throw std::runtime_error("inkling2: cannot write INT4 head calibration rows");
    }
    if (e4m3_text_copy_min_rows != 0 && !active_dense_int8_qk)
      ++text_copy_fp16_decode_steps;
    if (active_dense_int8_qk)
      ++dense_int8_qk_decode_steps;
    if (nvfp4_phases) {
      const auto totals = nvfp4_phases->Milliseconds();
      std::fprintf(stderr,
                   "decode-nvfp4 pos=%d phys=%d visits=%zu gate_up_ms=%.4f down_ms=%.4f\n",
                   maxpos, decode_nvfp4_down_pack_layer, nvfp4_phases->ranges.size() / 2,
                   totals[static_cast<std::size_t>(VerifyPhase::kDecodeNvfp4GateUp)],
                   totals[static_cast<std::size_t>(VerifyPhase::kDecodeNvfp4Down)]);
    }
    if (step_argmax != nullptr)
      std::memcpy(step_argmax, h_amax, static_cast<std::size_t>(n) * 4);
    if (!linear.empty() && step_sampled != nullptr)
      std::memcpy(step_sampled, h_ls_out, static_cast<std::size_t>(n) * 4);
    for (int b = 0; b < n; ++b)
      sess[b]->pos_ += 1;
    nb = 1;
  }

  void StageDenseKv(
      Session& session, std::array<fs::PackedVerifyKv, fs::kDecodeSlotVisits>& table,
      int ctx, int end_split, bool& logged, const char* phase) {
    const bool use_int8_sidecar =
        combined_dense_kv && active_dense_kv_format == fs::DenseKvFormat::kInt8Key;
    const auto& regions = use_int8_sidecar ? session.packed_int8_regions_
                                          : session.packed_verify_regions_;
    auto& packed_end = use_int8_sidecar ? session.packed_int8_end_
                                       : session.packed_verify_end_;
    const int chunk = FullAttentionSplitLength(ctx);
    const int end = end_split * chunk;
    const int first = std::max(static_cast<int>(packed_end), chunk);
    if (first < end) {
      std::string error;
      for (const auto& region : regions)
        if (!region->Ensure(end, &error))
          throw std::runtime_error("inkling2: cannot back dense KV sidecar: " + error);
    }
    for (int i = 0; i < dense_kv_visit_count; ++i) {
      const int visit = dense_kv_visits.slot[i];
      const auto& slot = session.slots_[visit];
      table[visit] = use_int8_sidecar
          ? fs::PackedVerifyKv{slot.packed_int8_k, nullptr, nullptr}
          : fs::PackedVerifyKv{slot.packed_k, nullptr, slot.packed_v};
    }
    Check(hipMemcpyAsync(d_packed_verify_kv, table.data(),
                         table.size() * sizeof(table.front()),
                         hipMemcpyHostToDevice, ds),
          "dense KV visit table");
    if (first < end)
      fs::PackDenseKv(ds, static_cast<const fs::SlotEntry*>(session.tbl_),
                         d_packed_verify_kv, first, end, dense_kv_visits,
                         dense_kv_visit_count, active_dense_kv_format,
                         dense_mxfp8_adjust_exponent);
    packed_end = end;
    if (!logged) {
      const char* format = "E4M3 KV";
      if (active_dense_kv_format == fs::DenseKvFormat::kInt8Key)
        format = "packed INT8 K";
      if (active_dense_kv_format == fs::DenseKvFormat::kE4m3Key)
        format = "E4M3 K";
      if (active_dense_kv_format == fs::DenseKvFormat::kMxFp8)
        format = dense_mxfp8_adjust_exponent ? "MXFP8 adjusted KV" : "MXFP8 KV";
      std::fprintf(stderr, "inkling2: %s %s active pos=%zu history=%d:%d visits=%d rows=%d\n",
                   format, phase, session.pos_, chunk, end, dense_kv_visit_count, nb);
      logged = true;
    }
  }

  // 正本を入れ替える復元に影響されないよう、確定済みの区間だけを作る。
  void StagePackedVerifyKv(Session& session,
                           std::array<fs::PackedVerifyKv, 48>& table) {
    const auto first = ifcache_verify_v_tiled
        ? session.packed_verify_end_
        : std::max<std::size_t>(session.packed_verify_end_, fs::kPackedVerifyKvKeep);
    if (first < session.pos_) {
      std::string error;
      constexpr std::size_t tile = fs::kVerifyVTileRows;
      const auto required_rows = ifcache_verify_v_tiled
          ? (session.pos_ + tile - 1) / tile * tile
          : session.pos_;
      for (const auto& region : session.packed_verify_regions_)
        if (!region->Ensure(required_rows, &error))
          throw std::runtime_error(
              "inkling2: cannot back packed verification KV rows: " + error);
    }
    for (std::size_t i = 0; i < table.size(); i++) {
      const auto& slot = session.slots_[i];
      table[i] = {slot.packed_k, ifcache_verify_v_tiled ? nullptr : slot.packed_v,
                  ifcache_verify_v_tiled ? slot.packed_v : nullptr};
    }
    Check(hipMemcpyAsync(d_packed_verify_kv, table.data(),
                         table.size() * sizeof(table.front()),
                         hipMemcpyHostToDevice, ds),
          "packed verification KV table");
    if (first < session.pos_)
      fs::PackVerifyKv(ds, static_cast<const fs::SlotEntry*>(session.tbl_),
                       d_packed_verify_kv, static_cast<int>(first),
                       static_cast<int>(session.pos_));
  }

  /// One verification step: for each of `ng` distinct sessions, counts[g]
  /// tokens at its next positions (rows of a session consecutive, sessions in
  /// order; at most kMaxB rows in all), every row with the arithmetic of a
  /// one-token decode at its position (the caller keeps each session's rows
  /// inside one attention bucket). No session advances; CommitVerify keeps a
  /// prefix of a session's rows.
  void VerifyN(Session* const* sess, const int* counts, int ng,
               const std::int32_t* tokens, std::span<const float>* out,
               std::int32_t* argmax,
               std::span<const Engine::LinearSample> linear,
               std::int32_t* sampled, bool allow_sparse_kv,
               bool allow_e4m3_text_copy, bool allow_approx_body,
               std::size_t* gpu_keep) {
    int n = 0;
    std::int32_t step[4 * kMaxB] = {};
    int maxpos = 0;
    for (int g = 0; g < ng; ++g) {
      const int pos = static_cast<int>(sess[g]->pos_);
      if (BucketCtx(pos + counts[g] - 1) != BucketCtx(pos))
        throw std::runtime_error("inkling2: verification crosses a bucket");
      for (int j = 0; j < counts[g]; ++j, ++n) {
        step[n] = tokens[n];
        step[kMaxB + n] = pos + j;
        step[2 * kMaxB + n] = j;
      }
      maxpos = std::max(maxpos, pos + counts[g] - 1);
    }
    nb = n;
    const int ctx = BucketCtx(maxpos);
    int step_words = 3 * kMaxB;
    if (ifcache_verify_attn_host_live_splits && ng == 1 && n > 1 &&
        ifcache_kv_group_rows > 0) {
      // 同一セッションの位置は連続するため、分割境界でだけ個数を増やす。
      const int chunk = FullAttentionSplitLength(ctx);
      int live = step[kMaxB] / chunk + 1;
      int next_boundary = live * chunk;
      for (int j = 0; j < n; ++j) {
        if (step[kMaxB + j] == next_boundary) {
          ++live;
          next_boundary += chunk;
        }
        step[3 * kMaxB + j] = live;
      }
      // 既存の転送でグラフ再生ごとに更新する。
      step_words += n;
    }
    Check(hipStreamSynchronize(s), "pre-verify sync");
    verify_sparse = allow_sparse_kv && sparse_verify &&
                    !sparse_decode_only_with_verify && ng == 1 &&
                    step[kMaxB] >= sparse_kv_budget;
    const bool sparse_share_candidate =
        n == Engine::kStandardVerifyRows && ng == 1;
    verify_sparse_share_this_step = sparse_kv_share_jobs &&
        (!sparse_verify_share_adaptive ||
         (verify_sparse && sparse_share_candidate &&
          IsAdaptiveSparseShareShape(step[kMaxB], sparse_kv_budget)));
    if (sparse_verify_share_adaptive && sparse_share_candidate) {
      if (verify_sparse_share_this_step) {
        ++sparse_share_adaptive_attempts;
      } else {
        ++sparse_share_adaptive_bypasses;
        if (!sparse_share_adaptive_skip_logged) {
          const char* reason = !sparse_verify_share ? "sharing-disabled"
              : !verify_sparse ? "dense-verification"
              : sparse_kv_budget != kAdaptiveSparseShareBudget ? "unmeasured-budget"
              : "unmeasured-depth";
          std::fprintf(stderr,
                       "inkling2: sparse-share-adaptive skipped pos=%d budget=%d reason=%s\n",
                       step[kMaxB], sparse_kv_budget, reason);
          sparse_share_adaptive_skip_logged = true;
        }
      }
    }
    const bool packed_verify = ng == 1 && !verify_sparse && IsPackedVerifyKvEnabled();
    std::array<fs::PackedVerifyKv, 48> packed_table{};
    if (packed_verify)
      StagePackedVerifyKv(*sess[0], packed_table);
    SelectDenseAttention(ctx, n, ng == 1, true, allow_e4m3_text_copy, allow_approx_body);
    const bool history_depth_bands =
        ifcache_verify_history_depth_bands && ifcache_verify_wide_attn_tile_order &&
        ifcache_verify_attn_chunk_batch && ng == 1 &&
        n == Engine::kStandardVerifyRows && ifcache_kv_group_rows == 5 &&
        VerifyAttentionChunk(n, true) == kFiveGroupVerifyAttentionChunk &&
        verify_attention_options.attn_history_pv_fused &&
        !verify_attention_options.attn_pv_wave_pack &&
        !IsVerifyKvShare64(n, true) && ifcache_verify_attn_l2_stripe == 0 &&
        !verify_sparse && !packed_verify && active_dense_kv_end_split == 0;
    verify_history_band = history_depth_bands ? VerifyHistoryBand(step[kMaxB], ctx) : 0;
    if (active_dense_kv_end_split > 0)
      StageDenseKv(*sess[0], packed_table, ctx, active_dense_kv_end_split,
                   combined_dense_kv && active_dense_int8_qk
                       ? dense_int8_verify_logged : dense_kv_verify_logged,
                   "verify");
    Check(hipMemcpyAsync(d_step, step, step_words * sizeof(step[0]),
                         hipMemcpyHostToDevice, ds),
          "step");
    // 計時イベントは依存関係に手を加えず、既存の同期で回収する。
    struct CopyProfile {
      hipEvent_t start = nullptr, end = nullptr, result = nullptr;
      ~CopyProfile() {
        for (auto event : {start, end, result})
          if (event)
            (void)hipEventDestroy(event);
      }
    } profile;
    using Clock = std::chrono::steady_clock;
    Clock::time_point copy_start, copy_end;
    static const bool measure = std::getenv("GUFO_INKLING2_VERIFY_PROFILE") != nullptr;
    if (measure) {
      Check(hipEventCreate(&profile.start), "verify copy timer");
      Check(hipEventCreate(&profile.end), "verify copy timer");
      Check(hipEventCreate(&profile.result), "verify result timer");
      Check(hipEventRecord(profile.start, ds), "verify copy start");
      copy_start = Clock::now();
    }
    SelectDecodeSlots(ng == 1 ? sess[0] : nullptr);
    const int slot_copy_calls = PrepareDecodeSlotTables({sess, counts, ng});
    if (verify_sparse) {
      PrepareSparseKv(*sess[0], step[kMaxB], true);
      if (!sparse_verify_logged) {
        std::fprintf(stderr, "inkling2: sparse verification active pos=%d rows=%d budget=%d\n",
                     step[kMaxB], n, sparse_kv_budget);
        sparse_verify_logged = true;
      }
    }
    if (measure) {
      copy_end = Clock::now();
      Check(hipEventRecord(profile.end, ds), "verify copy end");
    }
    verify_mode = true;
    verify_one_session = ng == 1;
    struct Off {
      bool* f;
      bool* one;
      ~Off() {
        *f = false;
        *one = true;
      }
    } off{&verify_mode, &verify_one_session};
    // 順位付けだけを要求したgreedy検証で、全ロジットの再読を省く。
    // CommitVerifyや後続の読み出しに備え、ロジットの書き込みは維持する。
    const bool head_tile_argmax = !approx_head_int4 && CanUseHeadTileArgmax(n) &&
                                  argmax != nullptr &&
                                  out == nullptr && linear.empty();
    // Several sessions take the per-row attention kernel: their own graphs.
    int verify_split_grid = 0;
    constexpr int kSplitsPerGridBucket = 8;
    const bool use_grid_budget =
        ifcache_verify_attn_grid_budget && !ifcache_verify_attn_tight_split_grid &&
        verify_attention_options.skip_empty_splits && !verify_sparse &&
        !packed_verify && active_dense_kv_end_split == 0 &&
        !IsVerifyKvShare64(n, ng == 1) && ifcache_verify_attn_l2_stripe == 0;
    int grid_saved_splits = 0;
    if ((ifcache_verify_attn_tight_split_grid || use_grid_budget) &&
        ng == 1 && n > 1 && ifcache_kv_group_rows > 0) {
      const int chunk = FullAttentionSplitLength(ctx);
      const int live = maxpos / chunk + 1;
      const int rounded =
          (live + kSplitsPerGridBucket - 1) / kSplitsPerGridBucket *
          kSplitsPerGridBucket;
      const int full = (ctx + chunk - 1) / chunk;
      if (!use_grid_budget || full - rounded >= kSplitsPerGridBucket) {
        verify_split_grid = rounded;
        grid_saved_splits = use_grid_budget ? full - rounded : 0;
      }
    }
    // 本文限定の近似は同じ幅・深さでも経路が変わるため、グラフを共有しない。
    static_assert(kMaxB <= (1 << 7));
    static_assert(kMaxSplit < (1 << 9));
    const auto bit = [](bool enabled, int shift) {
      return static_cast<std::int64_t>(enabled) << shift;
    };
    const std::int64_t key = (static_cast<std::int64_t>(verify_split_grid) << 43) |
        bit(sparse_verify_share_adaptive && verify_sparse_share_this_step, 57) |
        (static_cast<std::int64_t>(verify_history_band) << 55) |
        bit(combined_dense_kv && active_dense_int8_qk, 54) |
        bit((dense_mxfp8_text_body || e4m3_text_copy_min_rows != 0) &&
            active_dense_kv_end_split > 0 && !active_dense_int8_qk, 53) |
        bit(verify_sparse, 52) | bit(decode_prefetch, 42) | bit(ng > 1, 41) |
        bit(LoopGraphKey() != 0, 40) |
        (static_cast<std::int64_t>(ctx) << 8) | bit(head_tile_argmax, 7) | (n - 1);
    static const bool profile_phases = [] {
      const char* value = std::getenv("GUFO_INKLING2_VERIFY_PROFILE");
      return value != nullptr && std::string_view(value) == "phases";
    }();
    static const bool profile_final_layer = [] {
      const char* value = std::getenv("GUFO_INKLING2_VERIFY_PROFILE");
      return value != nullptr && std::string_view(value) == "final-layer";
    }();
    const bool measure_phases = profile_phases || profile_final_layer ||
                                cross_pass_projection_probe;
    VerifyPhases phases;
    phases.profile_final_layer = profile_final_layer;
    if (measure_phases) {
      verify_phases = &phases;
      struct RestoreProfile {
        VerifyPhases*& active;
        ~RestoreProfile() { active = nullptr; }
      } restore{verify_phases};
      BuildDecode(ctx, false, head_tile_argmax, verify_split_grid);
    } else {
      const std::int64_t fkey = -key;  // failed verification captures
      auto it = vgraphs.find(key);
      if (it == vgraphs.end() && failed_graphs.count(fkey) == 0) {
        it = CaptureGraph(ctx, key, false, head_tile_argmax, verify_split_grid);
        if (it == vgraphs.end())
          failed_graphs.insert(fkey);
      }
      if (it != vgraphs.end())
        Check(hipGraphLaunch(it->second, ds), "graph launch");
      else
        BuildDecode(ctx, false, head_tile_argmax, verify_split_grid);
    }
    const std::size_t V = cfg->n_vocab_text;
    if (out != nullptr) {
      Check(
          hipMemcpyAsync(h_rows, logits_d, static_cast<std::size_t>(n) * V * 4,
                         hipMemcpyDeviceToHost, ds),
          "logits copy");
      *out = {h_rows, static_cast<std::size_t>(n) * V};
    }
    if (argmax != nullptr) {
      if (!head_tile_argmax)
        fs::RowsArgmax(ds, logits_d, n, static_cast<int>(V), d_amax_ws, d_amax);
      const int* readback = d_amax;
      int readback_count = n;
      if (gpu_keep != nullptr) {
        int* decision = d_step + 4 * kMaxB;
        fs::CommitVerifiedGreedyPrefix(
            ds, d_step, d_amax, n, decision,
            static_cast<const fs::SlotEntry*>(sess[0]->tbl_), d_vcap,
            {logits_d, sess[0]->dlogits_, static_cast<int>(V)});
        readback = decision;
        readback_count = 2;
      }
      Check(hipMemcpyAsync(h_amax, readback,
                           static_cast<std::size_t>(readback_count) * sizeof(int),
                           hipMemcpyDeviceToHost, ds),
            "argmax copy");
    }
    if (!linear.empty() && sampled != nullptr)
      LaunchLinearSample(linear, n);
    if (measure)
      Check(hipEventRecord(profile.result, ds), "verify result end");
    Check(hipStreamSynchronize(ds), "verify sync");
    if (UseReadyMessageOverlap())
      ++ready_message_overlap_steps;
    if (grid_saved_splits > 0) {
      ++verify_grid_budget_steps;
      verify_grid_budget_saved_splits += static_cast<std::size_t>(grid_saved_splits);
    }
    if (history_depth_bands)
      ++verify_history_band_steps[verify_history_band];
    if (e4m3_text_copy_min_rows != 0 && !active_dense_int8_qk) {
      if (active_dense_kv_end_split > 0)
        ++text_copy_e4m3_verify_steps;
      else
        ++text_copy_fp16_verify_steps;
    }
    if (active_dense_int8_qk)
      ++dense_int8_qk_verify_steps;
    if (packed_verify)
      sess[0]->packed_verify_end_ = sess[0]->pos_;
    if (IsCrossPassProjectionPrefetchActive())
      ++cross_pass_projection_steps;
    const bool scoped_narrow_attn =
        ifcache_decode_narrow_attn == NarrowAttentionMode::kVerify3And8;
    const bool narrow_attn_active =
        (scoped_narrow_attn || measure) && IsNarrowVerifyAttentionActive(n, ng == 1);
    if (scoped_narrow_attn && narrow_attn_active) {
      if (n == kNarrowVerifySmallRows)
        ++narrow_attention_width3_steps;
      else
        ++narrow_attention_width8_steps;
    }
    if (measure) {
      float copy_ms = 0, rest_ms = 0;
      Check(hipEventElapsedTime(&copy_ms, profile.start, profile.end),
            "verify copy duration");
      Check(hipEventElapsedTime(&rest_ms, profile.end, profile.result),
            "verify result duration");
      std::fprintf(stderr,
                   "verify-profile pos=%zu rows=%d sessions=%d copy_calls=%d "
                   "copy_bytes=%zu enqueue_us=%.3f copy_stream_us=%.3f "
                   "rest_stream_us=%.3f full_chunk=%d narrow_attn=%s\n",
                   sess[0]->pos_, n, ng, slot_copy_calls,
                   slot_copy_calls == 0
                       ? std::size_t{0}
                       : n * fs::kDecodeSlotVisits * sizeof(fs::SlotEntry),
                   std::chrono::duration<double, std::micro>(copy_end - copy_start).count(),
                   copy_ms * 1000, rest_ms * 1000,
                   VerifyAttentionChunk(n, ng == 1), narrow_attn_active ? "on" : "off");
    }
    if (measure_phases) {
      const auto totals = phases.Milliseconds();
      const auto moe_nvfp4 = totals[static_cast<std::size_t>(VerifyPhase::kMoeNvfp4)];
      const auto moe_q8 = totals[static_cast<std::size_t>(VerifyPhase::kMoeQ8)];
      if (cross_pass_projection_probe)
        phases.ReportProjections(sess[0]->pos_, n);
      if (ng == 1 && (n == 3 || n == 5))
        std::fprintf(stderr, "verify-narrow-projection pos=%zu rows=%d qkv_ms=%.3f output_ms=%.3f\n",
                     sess[0]->pos_, n,
                     totals[static_cast<std::size_t>(VerifyPhase::kProjection)],
                     totals[static_cast<std::size_t>(VerifyPhase::kOutputProjection)]);
      if (ng == 1 && (n == 6 || n == 7))
        std::fprintf(stderr, "verify-q8-split-quant-profile pos=%zu rows=%d qkv_ms=%.3f\n",
                     sess[0]->pos_, n,
                     totals[static_cast<std::size_t>(VerifyPhase::kProjection)]);
      std::fprintf(stderr,
                   "verify-phases pos=%zu rows=%d full_attention_ms=%.3f "
                   "window_attention_ms=%.3f moe_ms=%.3f head_ms=%.3f kv_share64=%s\n",
                   sess[0]->pos_, n, totals[0], totals[1],
                   totals[2] + moe_nvfp4 + moe_q8, totals[3],
                   IsVerifyKvShare64(n, ng == 1) ? "on" : "off");
      std::fprintf(stderr, "verify-moe-formats pos=%zu rows=%d nvfp4_ms=%.3f q8_ms=%.3f generic_ms=%.3f\n",
                   sess[0]->pos_, n, moe_nvfp4, moe_q8, totals[2]);
      if (phases.final_layer_tail)
        std::fprintf(stderr, "verify-final-layer pos=%zu rows=%d after_kv_to_head_ms=%.3f\n",
                     sess[0]->pos_, n,
                     totals[static_cast<std::size_t>(VerifyPhase::kFinalLayerTail)]);
      if (packed_verify && ifcache_verify_v_tiled && n > 1) {
        const auto history = sess[0]->pos_;
        const auto full_tiles = history / fs::kVerifyVTileRows;
        const auto bytes_per_visit = full_tiles * fs::kVerifyVTileRows *
                                     kKV * sizeof(std::uint16_t);
        std::fprintf(stderr,
                     "verify-v-tiled rows=%zu full_tiles=%zu "
                     "full_tile_bytes_per_visit=%zu\n",
                     history, full_tiles, bytes_per_visit);
      }
    }
    if (gpu_keep != nullptr) {
      const int keep = h_amax[0];
      if (keep < 1 || keep > n)
        throw std::runtime_error("inkling2: invalid greedy prefix from GPU");
      *gpu_keep = static_cast<std::size_t>(keep);
      std::copy_n(tokens + 1, keep - 1, argmax);
      argmax[keep - 1] = h_amax[1];
      if (++gpu_greedy_commit_steps == 1)
        std::fprintf(stderr, "inkling2: GPU greedy commit active rows=%d kept=%d\n", n, keep);
    } else if (argmax != nullptr) {
      std::memcpy(argmax, h_amax, static_cast<std::size_t>(n) * 4);
    }
    if (!linear.empty() && sampled != nullptr)
      std::memcpy(sampled, h_ls_out, static_cast<std::size_t>(n) * 4);
    nb = 1;
  }

  static bool IsConvCommitBatchEnabled() {
    static const bool enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_VERIFY_CONV_COMMIT_BATCH", true);
    return enabled;
  }

  /// Keeps the first keep[g] rows of session g's verification rows, which
  /// start at step row row0[g].
  void CommitVerify(Session* const* ss, const int* keep, const int* row0,
                    int ng, const fs::CommitLogitRow* fused_logits,
                    std::size_t trusted_copy_ahead, bool gpu_committed) {
    const bool overlap = fused_logits && narrow_commit_overlap && dsp;
    struct CommitFlight {
      hipStream_t stream;
      bool pending = false;
      ~CommitFlight() {
        if (pending)
          (void)hipStreamSynchronize(stream);
      }
    } flight{dps};
    const bool batch_conv = ng > 1 && IsConvCommitBatchEnabled();
    if (batch_conv) {
      static_assert(Engine::kMaxBatchVerifyRows <= fs::kMaxCommitConvSessions);
      fs::CommitConvBatch batch{};
      for (int g = 0; g < ng; ++g)
        batch.sessions[g] = {
            static_cast<const fs::SlotEntry*>(ss[g]->tbl_), keep[g], row0[g]};
      fs::CommitVerifyConvBatch(ds, d_vcap, batch, ng);
    }
    Drafter::Rows rows[kMaxB];
    for (int g = 0; g < ng; ++g) {
      if (fused_logits) {
        flight.pending = overlap;
        fs::CommitVerifyConvAndLogits(
            overlap ? dps : ds, d_vcap,
            {static_cast<const fs::SlotEntry*>(ss[g]->tbl_), keep[g], row0[g]},
            *fused_logits);
        if (overlap)
          Check(hipEventRecord(ev_pfj, dps), "narrow commit completion");
      } else if (!batch_conv && !gpu_committed)
        fs::CommitVerifyConv(ds, static_cast<const fs::SlotEntry*>(ss[g]->tbl_),
                             d_vcap, keep[g], row0[g]);
      rows[g] = {.st = &ss[g]->draft_,
                 .feats = d_feat + static_cast<std::size_t>(row0[g]) *
                                       Drafter::kFeatureFloats,
                 .loop_features = dsp && dsp->captures_loop_features()
                                      ? DecodeLoopFeatures() +
                                            static_cast<std::size_t>(row0[g]) *
                                                Drafter::kLoopFeatureFloats
                                      : nullptr,
                 .pos0 = ss[g]->pos_,
                 .n = keep[g],
                 .direct_loop = direct_loop_output != nullptr};
    }
    if (dsp)
      dsp->InjectRows(ds, std::span<const Drafter::Rows>(rows, ng), true,
                      trusted_copy_ahead);
    for (int g = 0; g < ng; ++g)
      if (keep[g] > 0)
        KeepLoopProjection(*ss[g], row0[g] + keep[g] - 1);
    // VerifyN完了後の本体ロジット・畳み込みと、ドラフタ更新は読み書きを共有しない。
    if (overlap)
      Check(hipStreamWaitEvent(ds, ev_pfj, 0), "narrow commit join");
    if (!gpu_committed || dsp)
      Check(hipStreamSynchronize(ds), "commit sync");
    flight.pending = false;
    if (fused_logits)
      ++narrow_commit_steps;
    if (overlap)
      ++narrow_commit_overlap_steps;
    for (int g = 0; g < ng; ++g)
      ss[g]->pos_ += static_cast<std::size_t>(keep[g]);
  }

  void Tap(int visit, const char* what) {
    if (!eng->tap_ || !ShouldCaptureLoopVisit(eng->tap_visits_, visit))
      return;
    std::vector<float> row(kEmbd);
    Check(hipStreamSynchronize(s), "tap sync");
    Check(hipMemcpy(row.data(), cur, kEmbd * 4, hipMemcpyDeviceToHost),
          "tap copy");
    eng->tap_(visit, what, row);
  }

  void CaptureLoopFeature(int visit, const float* source, float* destination,
                          int rows, hipStream_t stream,
                          bool last_row_only = false) {
    if (!dsp || !dsp->captures_loop_features() || destination == nullptr)
      return;
    for (int pass = 0; pass < 3; ++pass) {
      if (visit != loop_head_visits[static_cast<std::size_t>(pass)])
        continue;
      const std::size_t feature_offset =
          static_cast<std::size_t>(pass) * kEmbd;
      const float* src = source;
      std::size_t copy_rows = static_cast<std::size_t>(rows);
      std::size_t pitch = 3 * kEmbd * sizeof(float);
      if (last_row_only) {
        src += static_cast<std::size_t>(rows - 1) * kEmbd;
        copy_rows = 1;
        pitch = kEmbd * sizeof(float);
      }
      Check(hipMemcpy2DAsync(
                destination + feature_offset, pitch, src,
                kEmbd * sizeof(float), kEmbd * sizeof(float), copy_rows,
                hipMemcpyDeviceToDevice, stream),
            "loop-head pass-end capture");
      return;
    }
  }

  // ---- one ubatch ----
  void Ubatch(Session& ss, std::span<const std::int32_t> tok, int first_idx,
              bool last_ubatch, const LogitsSink& sink,
              YieldRun* yr, std::size_t draft_observation_end,
              bool defer_draft_window) {
    T = static_cast<int>(tok.size());
    pos0 = static_cast<int>(ss.pos_);
    Check(hipMemcpyAsync(tok_d, tok.data(), tok.size() * 4,
                         hipMemcpyHostToDevice, s),
          "token copy");
    kk::EmbedRows(s, static_cast<int>(w->token_embd.type), D(w->token_embd),
                  kEmbd, tok_d, T, cur, kEmbd);
    kk::RmsNorm(s, cur, kEmbd, DF(w->token_embd_norm), cur, kEmbd, kEmbd, T,
                cfg->rms_eps);
    for (const InputRows& r :
         input_rows) {  // image rows replace the (normed) embeddings
      const std::size_t lo = std::max<std::size_t>(r.first, first_idx);
      const std::size_t hi = std::min<std::size_t>(
          r.first + r.count, first_idx + static_cast<std::size_t>(T));
      if (lo >= hi)
        continue;
      Check(hipMemcpyAsync(cur + (lo - first_idx) * kEmbd,
                           r.device + (lo - r.first) * kEmbd,
                           (hi - lo) * kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, s),
            "input rows copy");
    }
    nblocks = 0;
    UploadDenseItems();
    int visit = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) {
      Layer(ss, ip, ip, nullptr);
      CaptureLoopFeature(visit, cur, ss.draft_.loop_features, T, s, true);
      Tap(visit++, "l_out");
      MaybeYield(yr, true);
    }
    kk::Copy(s, cur, prelude, T * kEmbd);
    const int prelude_n = nblocks;
    const int core_len = static_cast<int>(cfg->CoreLen());
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      int bank_n = 0;
      if (pass > 0) {
        // The previous pass's core blocks and end state become the message bank
        // (buffer swaps).
        for (int i = prelude_n + 1; i < nblocks; ++i)
          std::swap(blocks[i], bank[bank_n++]);
        std::swap(cur, bankout);
        kk::Copy(s, prelude, cur, T * kEmbd);
        nblocks = prelude_n;
      }
      // A layer's messages depend only on the bank: the next layer's are
      // mixed on the side stream while this layer runs (two buffers).
      float* mbuf[2] = {msgs, msgs_next};
      auto launch_msgs = [&](int il) {
        const int b = (il - static_cast<int>(cfg->core_start)) & 1;
        Check(hipEventRecord(ev_bank, s), "msgs");
        Check(hipStreamWaitEvent(ps, ev_bank, 0), "msgs");
        kk::MixStates st{};
        for (int i = 0; i < bank_n; ++i)
          st.ptr[st.n++] = bank[i];
        st.ptr[st.n++] = bankout;
        // Long ubatches also take the messages' inverse RMS from the mix
        // (the controllers' gates then skip that half of their prologue); on
        // short ones the longer side-stream chain would delay the next layer.
        kk::Mix(ps, st, msgq[il], 4, kEmbd, T, mbuf[b], cfg->rms_eps,
                T >= kMsgInvTokens ? minv[b] : nullptr);
        Check(hipEventRecord(ev_msg[b], ps), "msgs");
      };
      if (pass > 0)
        launch_msgs(static_cast<int>(cfg->core_start));
      for (int ip = static_cast<int>(cfg->core_start);
           ip < static_cast<int>(cfg->core_end); ++ip) {
        const int b = (ip - static_cast<int>(cfg->core_start)) & 1;
        const bool more = ip + 1 < static_cast<int>(cfg->core_end);
        if (pass == 0) {
          Layer(ss, ip, ip, nullptr);
        } else {
          Check(hipStreamWaitEvent(s, ev_msg[b], 0), "msgs");
          // The other buffer was read by the previous layer, which is queued
          // on `s` before this point.
          const int slot = static_cast<int>(cfg->n_phys) +
                           (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          msg_inv = T >= kMsgInvTokens ? minv[b] : nullptr;
          Layer(ss, ip, slot, mbuf[b], [&] {
            if (more)
              launch_msgs(ip + 1);
          });
        }
        CaptureLoopFeature(visit, cur, ss.draft_.loop_features, T, s, true);
        Tap(visit++, "l_out");
        // A yield lets other sessions reuse the message buffers.
        if (MaybeYield(yr, true) && pass > 0 && more)
          launch_msgs(ip + 1);
      }
    }
    for (int ip = static_cast<int>(cfg->core_end);
         ip < static_cast<int>(cfg->n_phys); ++ip) {
      const LayerFast& fast = lf[ip];
      const bool prune_final = eng->prefill_final_live_rows() && !dsp && !sink &&
          input_rows.empty() &&
          !eng->tap_ && (!ubatch_cps || ubatch_cps->empty()) &&
          ip + 1 == static_cast<int>(cfg->n_phys) && w->layers[ip].is_global &&
          ip % cfg->attn_res_block != 0 && T >= 512 && T % kFinalPrefillRows == 0 &&
          fast.moe >= 0 &&
          !ifcache_prefill_moe_expert_tail && !ifcache_prefill_moe_expert_batch &&
          (prefill_far_partial == nullptr || eng->prefill_carry_softmax() ||
           eng->prefill_far_query_rows() == kFinalPrefillRows);
      if (prune_final && !final_prefill_activation_logged) {
        std::fprintf(stderr, "inkling2: prefill-final-live-rows pos=%d kept=%d/%d\n",
                     pos0, kFinalPrefillRows, T);
        final_prefill_activation_logged = true;
      }
      Layer(ss, ip, ip, nullptr, {}, prune_final ? T - kFinalPrefillRows : 0);
      CaptureLoopFeature(visit, cur, ss.draft_.loop_features, T, s, true);
      Tap(visit++, "l_out");
      if (visit < 48)
        MaybeYield(yr,
                   true);  // (the last visit is followed by the head)
    }
    ss.pos_ += T;
    const bool has_cps = ubatch_cps != nullptr && !ubatch_cps->empty();
    bool has_interior = false, has_at_end = false;
    if (has_cps) {
      for (const auto& cp : *ubatch_cps) {
        if (cp.local_t < T)
          has_interior = true;
        else
          has_at_end = true;
      }
    }
    if (!last_ubatch && !sink && !dsp && !has_cps)
      return;

    // output: attention-residual mix, norm, lm head, soft cap, crop
    const bool need_all = dsp || sink || has_interior;
    const int out_n = need_all ? T : 1;
    const std::size_t out_off =
        need_all ? 0 : static_cast<std::size_t>(T - 1) * kEmbd;
    {
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i)
        st.ptr[i] += out_off;
      kk::Mix(s, st, DF(w->output_res_query), 1, kEmbd, out_n, mixf,
              cfg->rms_eps, nullptr);
    }
    kk::RmsNorm(s, mixf, kEmbd, DF(w->output_norm), hn, kEmbd, kEmbd, out_n,
                cfg->rms_eps);
    if (dsp) {
      CaptureFeature(s, hn, T, 3, p_feat);
      std::vector<Drafter::InjectCapture> dcaps;
      if (has_interior) {
        for (const auto& cp : *ubatch_cps)
          if (cp.draft_f != nullptr)
            dcaps.push_back({cp.local_t - 1, cp.draft_f});
      }
      dsp->Inject(s, ss.draft_, p_feat, static_cast<std::size_t>(pos0), T,
                  dcaps, nullptr, dsp->captures_loop_features(), false,
                  draft_observation_end, defer_draft_window);
      if (!last_ubatch && !sink && !has_cps)
        return;
    }
    const int V = static_cast<int>(cfg->n_vocab_text);
    auto chunk = [&](const float* src_hn, int n, std::vector<float>* host) {
      G(w->output, src_hn, kEmbd, logits_d, V, n, V);
      kk::Softcap(s, logits_d, static_cast<std::int64_t>(n) * V,
                  cfg->logit_softcap);
      host->resize(static_cast<std::size_t>(n) * V);
      Check(hipMemcpyAsync(host->data(), logits_d, host->size() * 4,
                           hipMemcpyDeviceToHost, s),
            "logits copy");
      Check(hipStreamSynchronize(s), "logits sync");
    };
    std::vector<float> host;
    if (sink) {
      for (int a = 0; a < T; a += kLogitChunk) {
        const int n = std::min(kLogitChunk, T - a);
        chunk(hn + static_cast<std::size_t>(a) * kEmbd, n, &host);
        sink(static_cast<std::size_t>(first_idx + a), n, host.data());
        if (has_interior) {
          for (auto& cp : *ubatch_cps) {
            const int r = cp.local_t - 1;
            if (cp.local_t < T && r >= a && r < a + n)
              cp.logits.assign(
                  host.begin() + static_cast<std::ptrdiff_t>(r - a) * V,
                  host.begin() + static_cast<std::ptrdiff_t>(r - a + 1) * V);
          }
        }
        if ((last_ubatch || has_at_end) && a + n == T)
          ss.logits_.assign(host.end() - V, host.end());
        ss.logits_stale_ = false;
      }
    } else if (has_interior) {
      // Pack every interior checkpoint's final hidden row (and the ubatch end
      // row when needed) so the LM head weights are read once.
      std::vector<UbatchCheckpoint*> interior_ptrs;
      int n_out = 0;
      for (auto& cp : *ubatch_cps) {
        if (cp.local_t < T) {
          Check(hipMemcpyAsync(
                    mixf + static_cast<std::size_t>(n_out) * kEmbd,
                    hn + static_cast<std::size_t>(cp.local_t - 1) * kEmbd,
                    kEmbd * sizeof(float), hipMemcpyDeviceToDevice, s),
                "cp hn copy");
          interior_ptrs.push_back(&cp);
          ++n_out;
        }
      }
      const bool need_end = last_ubatch || has_at_end;
      if (need_end) {
        Check(hipMemcpyAsync(mixf + static_cast<std::size_t>(n_out) * kEmbd,
                             hn + static_cast<std::size_t>(T - 1) * kEmbd,
                             kEmbd * sizeof(float), hipMemcpyDeviceToDevice, s),
              "cp end hn copy");
        ++n_out;
      }
      chunk(mixf, n_out, &host);
      for (std::size_t i = 0; i < interior_ptrs.size(); ++i)
        interior_ptrs[i]->logits.assign(
            host.begin() + static_cast<std::ptrdiff_t>(i) * V,
            host.begin() + static_cast<std::ptrdiff_t>(i + 1) * V);
      if (need_end) {
        ss.logits_.assign(host.end() - V, host.end());
        ss.logits_stale_ = false;
      }
    } else {
      chunk(hn + static_cast<std::size_t>(need_all ? T - 1 : 0) * kEmbd, 1,
            &host);
      ss.logits_ = std::move(host);
      ss.logits_stale_ = false;
    }
  }
};

// ---------------------------------------------------------------------------------------------
Session::~Session() = default;

const std::vector<float>& Session::logits() const {
  if (logits_stale_) {
    // The step that left them synchronized its stream.
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    logits_.resize(vocab_);
    Check(
        hipMemcpy(logits_.data(), dlogits_, vocab_ * 4, hipMemcpyDeviceToHost),
        "logits copy");
    logits_stale_ = false;
  }
  return logits_;
}

std::shared_ptr<mem::StateAccount> Session::account() const {
  return state_ ? state_->account() : nullptr;
}

void Session::EnsureRows(std::size_t end) {
  std::string error;
  for (const auto& region : regions_) {
    if (!region->Ensure(end + kKvMarginRows, &error))
      throw std::runtime_error("inkling2: cannot back K/V rows: " + error);
  }
}

void Session::BackRows(std::size_t first, std::size_t end) {
  EnsureRows(end);
  if (tracks_kv_metadata_)
    for (auto& slot : slots_)
      if (slot.global)
        InvalidateKeySummaryFrom(slot, first);
  if (regions_.empty())
    return;
  // Appends keep the rows before `first`; pages a checkpoint shares are copied
  // only where the write lands in them. One barrier for every region.
  std::string error;
  for (const auto& region : regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      throw std::runtime_error("inkling2: cannot prepare K/V rows: " + error);
  if (!regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("inkling2: cannot settle K/V pages: " + error);
}

void Session::PrepareRestore(std::size_t rows) {
  InvalidatePackedKv();
  sparse_kv_generation_ = 0;
  for (auto& slot : slots_) {
    slot.prefill_far_v_end = 0;
    InvalidateKeySummaryFrom(slot, 0);
  }
  std::string error;
  for (const auto& region : regions_)
    (void)region->Restore({}, rows);
  if (!regions_.empty() && !regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("inkling2: cannot settle K/V pages: " + error);
  EnsureRows(rows);
}

void Session::InvalidatePrefillVFrom(Slot& slot, std::size_t first) {
  if (first < slot.prefill_far_v_end) {
    constexpr auto tile = fs::kPrefillFarVTileRows;
    slot.prefill_far_v_end = retain_prefill_v_tiles_ ? first / tile * tile : 0;
  }
}

void Session::InvalidateKeySummaryFrom(Slot& slot, std::size_t first) {
  const auto block = static_cast<int>(first / fs::kSparseKvBlock);
  slot.key_summary_blocks = std::min(slot.key_summary_blocks, block);
  const auto tile = static_cast<std::size_t>(fs::kPrefillFarVTileRows);
  slot.far_v8_end = std::min(slot.far_v8_end, first / tile * tile);
}

Engine::~Engine() = default;

void Engine::SetTapVisits(std::span<const int> visits) {
  if (!IsValidLoopTapVisits(visits))
    throw std::invalid_argument(
        "inkling2: tap visits are invalid: expected sorted unique indices "
        "from 0 to 47; provide valid visit indices");
  tap_visits_.assign(visits.begin(), visits.end());
}

std::unique_ptr<Engine> Engine::Create(
    std::shared_ptr<const core::GgufReader> reader, std::uint32_t max_context,
    std::string* error) {
  try {
    auto e = std::unique_ptr<Engine>(new Engine());
    std::string why;
    auto bound = Inkling2Weights::Bind(*reader, &why);
    if (!bound) {
      if (error)
        *error = "inkling2: " + why;
      return nullptr;
    }
    e->weights_ = std::move(*bound);
    e->reader_ = std::move(reader);
    e->max_context_ = max_context;
    int dev = 0;
    Check(hipGetDevice(&dev), "device");
    hipDeviceProp_t prop{};
    Check(hipGetDeviceProperties(&prop, dev), "device properties");
    if (prop.warpSize != 32)
      throw std::runtime_error("inkling2: wave32 device required");
    e->impl_ = std::make_unique<Impl>();
    const auto set_ifcache_rows = [](const char* name, int min_rows,
                                    int max_rows, int& destination) {
      const char* value = std::getenv(name);
      if (value == nullptr) {
        std::fprintf(stderr, "inkling2: %s=%d (default)\n", name, destination);
        return;
      }
      const std::string_view input(value);
      if (input == "off") {
        destination = 0;
        std::fprintf(stderr, "inkling2: %s=off\n", name);
        return;
      }
      int rows = 0;
      const auto [end, err] =
          std::from_chars(input.data(), input.data() + input.size(), rows);
      if (err != std::errc{} || end != input.data() + input.size() ||
          rows < min_rows || rows > max_rows)
        throw std::invalid_argument(std::string(name) + " must be off or an integer in [" +
                                    std::to_string(min_rows) + "," +
                                    std::to_string(max_rows) + "]");
      destination = rows;
      std::fprintf(stderr, "inkling2: %s=%d\n", name, rows);
    };
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_KV_GROUP_ROWS", 2, 5,
                     e->impl_->ifcache_kv_group_rows);
    constexpr char kVerifyKvShare64[] = "GUFO_INKLING2_IFCACHE_VERIFY_KV_SHARE_64";
    e->impl_->ifcache_verify_kv_share_64 =
        IsCacheOptionEnabled(kVerifyKvShare64, false);
    std::fprintf(stderr, "inkling2: %s=%s\n", kVerifyKvShare64,
                 e->impl_->ifcache_verify_kv_share_64 ? "on" : "off");
    const auto set_bool_option = [](const char* name, bool& destination) {
      destination = IsCacheOptionEnabled(name, destination);
      std::fprintf(stderr, "inkling2: %s=%s\n", name,
                   destination ? "on" : "off");
    };
    set_bool_option("GUFO_INKLING2_PREFILL_FINAL_LIVE_ROWS",
                    e->prefill_final_live_rows_);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_PREP_PAIR_REDUCE",
                    e->impl_->ifcache_kv_prep_pair_reduce);
    set_bool_option("GUFO_INKLING2_IFCACHE_SPILL_ATTENTION",
                     e->impl_->ifcache_spill_attention);
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_QKV_MIX_FUSED",
                    e->impl_->ifcache_decode_qkv_mix_fused);
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_QKV_MIX_PAIR_WAVES",
                    e->impl_->ifcache_decode_qkv_mix_pair_waves);
    set_bool_option("GUFO_INKLING2_IFCACHE_HEAD_TILE_ARGMAX",
                    e->impl_->ifcache_head_tile_argmax);
    set_bool_option("GUFO_INKLING2_APPROX_HEAD_TWO_STAGE",
                    e->impl_->approx_head_two_stage);
    set_bool_option("GUFO_INKLING2_APPROX_HEAD_INT4",
                    e->impl_->approx_head_int4);
    set_bool_option("GUFO_INKLING2_IFCACHE_HEAD_W3_CERTIFIED",
                    e->impl_->ifcache_head_w3_certified);
    if (e->impl_->ifcache_head_w3_certified &&
        (e->impl_->approx_head_two_stage || e->impl_->approx_head_int4))
      throw std::invalid_argument(
          "inkling2: certified W3 head requires the original Q8_0 reference head; "
          "disable the INT4 and heuristic two-stage modes");
    if (const char* path = std::getenv("GUFO_INKLING2_APPROX_HEAD_INT4_WEIGHTS")) {
      if (!*path || !e->impl_->approx_head_int4 || e->impl_->approx_head_two_stage)
        throw std::invalid_argument(
            "inkling2: calibrated head requires INT4 on and its two-stage mode off");
      e->impl_->int4_head_file = path;
    }
    if (const char* path = std::getenv("GUFO_INKLING2_HEAD_CALIBRATION_CAPTURE")) {
      if (!*path || e->impl_->approx_head_int4 || e->impl_->approx_head_two_stage)
        throw std::invalid_argument("inkling2: capture head calibration rows with the Q8 head");
      if (std::filesystem::exists(path))
        throw std::invalid_argument("inkling2: choose a new path for head calibration rows");
      auto& capture = e->impl_->head_calibration_capture;
      capture.open(path, std::ios::binary | std::ios::out);
      capture << "IH4ACT01" << core::GgufIdentityHex(*e->reader_);
      if (!capture)
        throw std::runtime_error("inkling2: cannot open head calibration capture file");
    }
    set_bool_option("GUFO_INKLING2_IFCACHE_SPILL_PREFILL",
                     e->impl_->ifcache_spill_prefill);
    bool approx_prefill_ubatch = true;
    set_bool_option("GUFO_INKLING2_APPROX_PREFILL_UBATCH", approx_prefill_ubatch);
    if (approx_prefill_ubatch)
      e->ubatch_ = kWidePrefillRows;
    set_bool_option("GUFO_INKLING2_PREFILL_TAIL_REBALANCE",
                    e->prefill_tail_rebalance_);
    set_bool_option("GUFO_INKLING2_APPROX_PREFILL_FAR_NEAR",
                    e->approx_prefill_far_near_);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_FAR_NEAR_CARRY",
                    e->prefill_carry_softmax_);
    constexpr char kCarryFarLoop[] = "GUFO_INKLING2_IFCACHE_PREFILL_CARRY_FAR_LOOP";
    e->prefill_carry_far_loop_ = e->prefill_carry_softmax_;
    set_bool_option(kCarryFarLoop, e->prefill_carry_far_loop_);
    if (e->prefill_carry_far_loop_ && !e->prefill_carry_softmax_)
      throw std::invalid_argument(std::string(kCarryFarLoop) +
                                  " requires GUFO_INKLING2_IFCACHE_PREFILL_FAR_NEAR_CARRY=1");
    constexpr char kPrefillFarVPack[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_V_PACK";
    e->impl_->ifcache_prefill_far_v_pack =
        e->prefill_carry_far_loop_ && e->impl_->ifcache_spill_prefill;
    set_bool_option(kPrefillFarVPack, e->impl_->ifcache_prefill_far_v_pack);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_RETAIN_V_TILES",
                    e->impl_->retain_prefill_v_tiles);
    if (e->impl_->ifcache_prefill_far_v_pack &&
        (!e->prefill_carry_far_loop_ || !e->impl_->ifcache_spill_prefill))
      throw std::invalid_argument(std::string(kPrefillFarVPack) +
                                  " requires PREFILL_CARRY_FAR_LOOP and SPILL_PREFILL");
    constexpr char kFarVSegment[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_V_SEGMENT";
    constexpr char kFarVFusedWrite[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_V_FUSED_WRITE";
    e->impl_->ifcache_prefill_far_v_segment = e->impl_->ifcache_prefill_far_v_pack;
    set_bool_option(kFarVSegment, e->impl_->ifcache_prefill_far_v_segment);
    set_bool_option(kFarVFusedWrite, e->impl_->ifcache_prefill_far_v_fused_write);
    if ((e->impl_->ifcache_prefill_far_v_segment ||
         e->impl_->ifcache_prefill_far_v_fused_write) &&
        !e->impl_->ifcache_prefill_far_v_pack)
      throw std::invalid_argument("inkling2: far V variants require PREFILL_FAR_V_PACK=1");
    constexpr char kPrefillFarVCompact[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_V_COMPACT";
    e->impl_->ifcache_prefill_far_v_compact = e->impl_->ifcache_prefill_far_v_pack &&
                                               !e->impl_->ifcache_prefill_far_v_fused_write;
    set_bool_option(kPrefillFarVCompact, e->impl_->ifcache_prefill_far_v_compact);
    if (e->impl_->ifcache_prefill_far_v_compact &&
        (!e->impl_->ifcache_prefill_far_v_pack || e->impl_->ifcache_prefill_far_v_fused_write))
      throw std::invalid_argument(std::string(kPrefillFarVCompact) +
                                  " requires packed far V without fused writing");
    constexpr char kPrefillKvQueryGroup[] = "GUFO_INKLING2_IFCACHE_PREFILL_KV_QUERY_GROUP";
    set_ifcache_rows(kPrefillKvQueryGroup, 2, 8, e->impl_->ifcache_prefill_kv_query_group);
    if (e->impl_->ifcache_prefill_kv_query_group != 0 && !e->prefill_carry_softmax_)
      throw std::invalid_argument(std::string(kPrefillKvQueryGroup) +
                                  " requires GUFO_INKLING2_IFCACHE_PREFILL_FAR_NEAR_CARRY=1");
    constexpr char kFarQueryRows[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_QUERY_ROWS";
    constexpr char kTailQueryTile[] = "GUFO_INKLING2_PREFILL_TAIL_QUERY_TILE";
    if (const char* value = std::getenv(kTailQueryTile)) {
      const std::string_view mode(value);
      if (mode != "off" && mode != "auto")
        throw std::invalid_argument(std::string(kTailQueryTile) + " must be off or auto");
      e->prefill_tail_query_tile_ = mode == "auto";
      std::fprintf(stderr, "inkling2: %s=%s\n", kTailQueryTile, value);
    }
    constexpr char kPrefillFarKvBudget[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_KV_BUDGET";
    if (const char* value = std::getenv(kPrefillFarKvBudget)) {
      const std::string_view option(value);
      if (option == "16384")
        e->prefill_far_kv_budget_ = 16384;
      else if (option == "32768")
        e->prefill_far_kv_budget_ = 32768;
      else if (option == "65536")
        e->prefill_far_kv_budget_ = 65536;
      else if (option != "off" && option != "0")
        throw std::invalid_argument(std::string(kPrefillFarKvBudget) +
                                    " requires off, 16384, 32768 or 65536");
      std::fprintf(stderr, "inkling2: %s=%s\n", kPrefillFarKvBudget, value);
    }
    set_bool_option("GUFO_INKLING2_APPROX_PREFILL_FAR_KV_TRACE",
                    e->impl_->prefill_far_kv_trace);
    set_bool_option("GUFO_INKLING2_IFCACHE_SPARSE_KV_SUMMARY_CACHE",
                    e->impl_->shared_kv_summary);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_K_SUMMARY_WRITE",
                    e->impl_->prefill_k_summary_write);
    constexpr char kMultiQuery[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_KV_MULTI_QUERY";
    if (const char* option = std::getenv(kMultiQuery);
        option != nullptr && std::string_view(option) == "common") {
      e->impl_->prefill_far_kv_multi_query = true;
      e->impl_->prefill_far_kv_multi_exceptions = false;
      std::fprintf(stderr, "inkling2: %s=common\n", kMultiQuery);
    } else {
      set_bool_option(kMultiQuery, e->impl_->prefill_far_kv_multi_query);
    }
    if (e->impl_->prefill_far_kv_multi_query && max_context > 524288)
      throw std::invalid_argument("inkling2: multi-query prefill selection supports at most 524288 positions");
    constexpr char kFarV8[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_V8";
    if (const char* option = std::getenv(kFarV8)) {
      const std::string_view value(option);
      if (value == "1" || value == "32768")
        e->impl_->prefill_far_v8_protected = 32768;
      else if (value == "16384")
        e->impl_->prefill_far_v8_protected = 16384;
      else if (value == "65536")
        e->impl_->prefill_far_v8_protected = 65536;
      else if (value != "off" && value != "0")
        throw std::invalid_argument(std::string(kFarV8) + " requires off, 1, 16384, 32768 or 65536");
      std::fprintf(stderr, "inkling2: %s=%s\n", kFarV8, option);
    }
    const auto parse_mass = [](const char* name, float ceiling) {
      const char* option = std::getenv(name);
      if (option == nullptr || std::string_view(option) == "off")
        return 0.f;
      const std::string_view value(option);
      float mass = 0.f;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), mass);
      if (error != std::errc{} || end != value.data() + value.size() ||
          !(mass >= 0.f && mass <= ceiling))
        throw std::invalid_argument(std::string(name) + " must be off or a valid attention mass limit");
      std::fprintf(stderr, "inkling2: %s=%g\n", name, static_cast<double>(mass));
      return mass;
    };
    e->impl_->prefill_far_kv_omit_mass =
        parse_mass("GUFO_INKLING2_APPROX_PREFILL_FAR_KV_OMIT_MASS", 0.1f);
    e->impl_->prefill_far_v_drop =
        parse_mass("GUFO_INKLING2_APPROX_PREFILL_FAR_V_DROP", 0.01f);
    set_bool_option("GUFO_INKLING2_APPROX_PREFILL_FAR_V_DROP_TILE32",
                    e->impl_->prefill_far_v_drop_tile32);
    if (e->impl_->prefill_far_v_drop_tile32 && e->impl_->prefill_far_v_drop == 0.f)
      throw std::invalid_argument("inkling2: 32-key delayed V requires FAR_V_DROP");
    if (e->impl_->prefill_far_v_drop != 0.f && e->impl_->prefill_far_kv_multi_query &&
        e->impl_->prefill_far_kv_multi_exceptions)
      throw std::invalid_argument("inkling2: delayed far V requires the common query map");
    int max_prefill_budget = e->prefill_far_kv_budget_;
    constexpr char kVisitBudgets[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_KV_VISIT_BUDGETS";
    if (const char* option = std::getenv(kVisitBudgets);
        option != nullptr && std::string_view(option) != "off") {
      e->impl_->has_prefill_sparse_visit_budget = true;
      std::string_view remaining(option);
      max_prefill_budget = 0;
      for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit) {
        if (!e->weights_.config.global_layer[e->weights_.config.PhysOfVisit(visit)])
          continue;
        const auto comma = remaining.find(',');
        const auto value = remaining.substr(0, comma);
        int budget = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), budget);
        if (error != std::errc{} || end != value.data() + value.size() ||
            (budget != 0 && budget != 16384 && budget != 32768 && budget != 65536))
          throw std::invalid_argument(std::string(kVisitBudgets) +
                                      " requires one of 0, 16384, 32768 or 65536 per global visit");
        e->impl_->prefill_sparse_visit_budget[visit] = budget;
        max_prefill_budget = std::max(max_prefill_budget, budget);
        remaining = comma == std::string_view::npos ? std::string_view{} : remaining.substr(comma + 1);
      }
      if (!remaining.empty() || std::string_view(option).ends_with(','))
        throw std::invalid_argument(std::string(kVisitBudgets) + " has extra values");
      std::fprintf(stderr, "inkling2: %s=%s\n", kVisitBudgets, option);
    }
    constexpr char kSubblocks[] = "GUFO_INKLING2_APPROX_PREFILL_FAR_KV_SUBBLOCKS";
    if (const char* option = std::getenv(kSubblocks);
        option != nullptr && std::string_view(option) != "off" && std::string_view(option) != "0") {
      const auto value = std::string_view(option);
      int boundary = 0;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), boundary);
      if (error != std::errc{} || end != value.data() + value.size() ||
          (boundary != 8 && boundary != 16 && boundary != fs::kPrefillFarKvMaxSubblockBoundary))
        throw std::invalid_argument(std::string(kSubblocks) + " requires off, 8, 16 or 32");
      auto& impl = *e->impl_;
      if (max_prefill_budget == 0 || impl.has_prefill_sparse_visit_budget ||
          !impl.prefill_k_summary_write || impl.shared_kv_summary ||
          impl.prefill_far_kv_multi_query || impl.prefill_far_kv_omit_mass != 0.f ||
          impl.prefill_far_v_drop != 0.f || impl.prefill_far_v8_protected != 0)
        throw std::invalid_argument(std::string(kSubblocks) +
            " requires uniform prefill K/V budget and fused prefill K summaries, "
            "with shared summaries and other approximate prefill selectors disabled");
      impl.prefill_far_kv_subblock_boundary = boundary;
      std::fprintf(stderr, "inkling2: %s=%d\n", kSubblocks, boundary);
    }
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_FAR_KV_RADIX", e->impl_->prefill_far_kv_radix);
    if (e->impl_->prefill_far_kv_radix &&
        (max_prefill_budget == 0 || e->impl_->prefill_far_kv_subblock_boundary != 0 ||
         e->impl_->prefill_far_kv_multi_query || e->impl_->prefill_far_kv_omit_mass != 0.f ||
         e->impl_->prefill_far_v8_protected != 0))
      throw std::invalid_argument("prefill radix requires the ordinary sparse K/V selector");
    if ((e->impl_->prefill_far_kv_omit_mass != 0.f || e->impl_->prefill_far_kv_multi_query) &&
        max_prefill_budget == 0)
      throw std::invalid_argument("inkling2: adaptive or multi-query selection requires a prefill K/V budget");
    if (e->impl_->prefill_k_summary_write && max_prefill_budget == 0 &&
        !e->impl_->shared_kv_summary && e->impl_->prefill_far_v8_protected == 0)
      throw std::invalid_argument("inkling2: fused K summaries require prefill selection or shared K summaries");
    if (e->impl_->prefill_far_v8_protected != 0 && max_prefill_budget != 0)
      throw std::invalid_argument("inkling2: far V8 requires full-history prefill");
    e->impl_->prefill_far_kv_map_capacity =
        (e->impl_->prefill_far_kv_omit_mass != 0.f ? 65536
            : std::max(e->impl_->prefill_far_v8_protected, max_prefill_budget)) / fs::kSparseKvBlock;
    if (const char* value = std::getenv(kFarQueryRows)) {
      const std::string_view rows(value);
      if (rows == "64")
        e->prefill_far_query_rows_ = 64;
      else if (rows == "96")
        e->prefill_far_query_rows_ = 96;
      else if (rows != "128" && rows != "off")
        throw std::invalid_argument(std::string(kFarQueryRows) +
                                    " must be off, 64, 96, or 128");
      if (e->prefill_far_query_rows_ != 128 && !e->approx_prefill_far_near())
        throw std::invalid_argument(std::string(kFarQueryRows) +
                                    " requires the independent far/near prefill path");
    }
    std::fprintf(stderr, "inkling2: %s=%d\n", kFarQueryRows, e->prefill_far_query_rows_);
    if (e->prefill_carry_softmax_ && e->approx_prefill_far_near_)
      std::fprintf(stderr, "inkling2: prefill carry-softmax overrides independent far/near reduction\n");
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_PV_PACK_DB",
                    e->impl_->ifcache_prefill_pv_pack_db);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_FAR_KV_DIRECT",
                    e->impl_->ifcache_prefill_far_kv_direct);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_FAR_KV_SKIP_CLAMP",
                    e->impl_->ifcache_prefill_far_kv_skip_clamp);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_FAR_KV_SKIP_MODULO",
                    e->impl_->ifcache_prefill_far_kv_skip_modulo);
    constexpr char kFarQkMode[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_QK_MODE";
    if (const char* option = std::getenv(kFarQkMode)) {
      const std::string_view mode(option);
      constexpr std::array<std::string_view, 5> modes{
          "off", "lookahead1", "lookahead2", "lds-xor", "qk-pv"};
      const auto it = std::find(modes.begin(), modes.end(), mode);
      if (it == modes.end())
        throw std::invalid_argument(std::string(kFarQkMode) +
            " requires off, lookahead1, lookahead2, lds-xor or qk-pv");
      e->impl_->ifcache_prefill_far_qk_mode = static_cast<int>(it - modes.begin());
      std::fprintf(stderr, "inkling2: %s=%s\n", kFarQkMode, option);
    }
    constexpr char kFarPvMode[] = "GUFO_INKLING2_IFCACHE_PREFILL_FAR_PV_MODE";
    if (const char* option = std::getenv(kFarPvMode)) {
      const std::string_view mode(option);
      constexpr std::array<std::string_view, 4> modes{
          "off", "unit-scale", "lookahead1", "prob-stage"};
      const auto it = std::find(modes.begin(), modes.end(), mode);
      if (it == modes.end())
        throw std::invalid_argument(std::string(kFarPvMode) +
            " requires off, unit-scale, lookahead1 or prob-stage");
      e->impl_->ifcache_prefill_far_pv_mode = static_cast<int>(it - modes.begin());
      std::fprintf(stderr, "inkling2: %s=%s\n", kFarPvMode, option);
    }
    if (e->impl_->ifcache_prefill_far_qk_mode != 0 &&
        e->impl_->ifcache_prefill_far_pv_mode != 0)
      throw std::invalid_argument("inkling2: far QK and PV tuning cannot be enabled together");
    if ((e->impl_->ifcache_prefill_far_qk_mode != 0 ||
         e->impl_->ifcache_prefill_far_pv_mode != 0) &&
        (!e->prefill_carry_far_loop_ || !e->impl_->ifcache_spill_prefill ||
         e->impl_->ifcache_prefill_kv_query_group != 0 ||
         e->impl_->ifcache_prefill_pv_pack_db ||
         (e->impl_->ifcache_prefill_far_v_pack && !e->impl_->ifcache_prefill_far_v_segment)))
      throw std::invalid_argument("inkling2: far QK/PV tuning requires carry far-loop and spill control, "
          "grouping and PV packing off, and segmentation when far V packing is on");
    set_bool_option("GUFO_INKLING2_IFCACHE_SPILL_PROJECTION",
                     e->impl_->ifcache_spill_projection);
    auto& attention_options = e->impl_->verify_attention_options;
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_CHUNK_BATCH",
                    e->impl_->ifcache_verify_attn_chunk_batch);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_WIDTH96",
                    e->impl_->ifcache_verify_width96);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_SKIP_EMPTY_SPLITS",
                    attention_options.skip_empty_splits);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_TIGHT_SPLIT_GRID",
                    e->impl_->ifcache_verify_attn_tight_split_grid);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_GRID_BUDGET",
                    e->impl_->ifcache_verify_attn_grid_budget);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HOST_LIVE_SPLITS",
                    e->impl_->ifcache_verify_attn_host_live_splits);
    const auto narrow_attention_mode =
        ParseNarrowAttentionMode(std::getenv(kDecodeNarrowAttention));
    e->impl_->ifcache_decode_narrow_attn = narrow_attention_mode;
    const char* narrow_attention_value = narrow_attention_mode == NarrowAttentionMode::kAll
        ? "on" : "off";
    if (narrow_attention_mode == NarrowAttentionMode::kVerify3And8)
      narrow_attention_value = "3,8";
    std::fprintf(stderr, "inkling2: %s=%s\n", kDecodeNarrowAttention, narrow_attention_value);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_NARROW_MOE",
                    e->impl_->ifcache_verify_narrow_moe);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_WIDE_ATTN_TILE_ORDER",
                    e->impl_->ifcache_verify_wide_attn_tile_order);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_HISTORY_DEPTH_BANDS",
                    e->impl_->ifcache_verify_history_depth_bands);
    set_bool_option("GUFO_INKLING2_MEM_SLOT_GATHER_BY_COPY_COUNT",
                    e->impl_->slot_gather_by_copy_count);
    constexpr char kNarrowCommit[] = "GUFO_INKLING2_IFCACHE_VERIFY_NARROW_COMMIT";
    const char* narrow_commit = std::getenv(kNarrowCommit);
    if (narrow_commit && std::string_view(narrow_commit) == "overlap") {
      e->impl_->ifcache_verify_narrow_commit = true;
      e->impl_->narrow_commit_overlap = true;
      std::fprintf(stderr, "inkling2: %s=overlap\n", kNarrowCommit);
    } else {
      set_bool_option(kNarrowCommit, e->impl_->ifcache_verify_narrow_commit);
    }
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_L2_ORDER",
                    attention_options.kv_l2_order);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_LDS_PAD_K",
                    attention_options.kv_lds_pad_k);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_LDS_TAIL_DIRECT",
                    attention_options.kv_lds_tail_direct);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_LDS_K_ONLY",
                    attention_options.kv_lds_k_only);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_LDS_DOUBLE_BUFFER",
                    attention_options.kv_lds_double_buffer);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HISTORY_FAST",
                    attention_options.attn_history_fast);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_KV_HISTORY_WIDE",
                    attention_options.kv_history_wide);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HISTORY_SPLIT",
                    attention_options.attn_history_split);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HISTORY_SPLIT_INLINE",
                    attention_options.reduce_history_inline);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_PV_WMMA",
                    attention_options.attn_pv_wmma);
    const bool paired_attention = e->impl_->ifcache_verify_kv_share_64 ||
                                  e->impl_->IsLdsVerifyAttentionEnabled() ||
                                  attention_options.kv_history_wide;
    // 個別の検証モードを明示した実験では既存の経路選択を優先する。
    attention_options.attn_history_pv_fused =
        !paired_attention &&
        std::getenv("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HISTORY_FAST") == nullptr &&
        std::getenv("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_PV_WMMA") == nullptr;
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_HISTORY_PV_FUSED",
                    attention_options.attn_history_pv_fused);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_ATTN_PV_WAVE_PACK",
                    attention_options.attn_pv_wave_pack);
    if ((attention_options.attn_pv_wmma ||
         attention_options.attn_history_pv_fused) && paired_attention)
      throw std::invalid_argument(
          "PV WMMA or fused history/PV requires unpaired "
          "verification attention; disable the paired KV sharing options");
    constexpr char kSparseKvBudget[] = "GUFO_INKLING2_APPROX_DECODE_KV_BUDGET";
    if (const char* option = std::getenv(kSparseKvBudget)) {
      const std::string_view value(option);
      if (value != "off" && value != "0") {
        int budget = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), budget);
        if (error != std::errc{} || end != value.data() + value.size() ||
            (budget != 4096 && budget != 8192 && budget != 16384 &&
             budget != 32768 && budget != 65536))
          throw std::invalid_argument(std::string(kSparseKvBudget) +
                                      " requires off, 4096, 8192, 16384, 32768, or 65536");
        e->impl_->sparse_kv_budget = budget;
      }
    }
    set_bool_option("GUFO_INKLING2_APPROX_VERIFY_SPARSE_KV",
                    e->impl_->sparse_verify);
    set_bool_option("GUFO_INKLING2_APPROX_DECODE_SPARSE_VERIFY_DENSE",
                    e->impl_->sparse_decode_only_with_verify);
    set_bool_option("GUFO_INKLING2_APPROX_SPARSE_KV_MANDATORY",
                    e->impl_->sparse_decode_mandatory);
    set_bool_option("GUFO_INKLING2_APPROX_VERIFY_SPARSE_KV_SHARE",
                    e->impl_->sparse_verify_share);
    set_bool_option("GUFO_INKLING2_APPROX_VERIFY_SPARSE_KV_SHARE_ADAPTIVE",
                    e->impl_->sparse_verify_share_adaptive);
    set_bool_option("GUFO_INKLING2_IFCACHE_SPARSE_KV_SELECTION_REUSE",
                    e->impl_->sparse_kv_select_reuse);
    set_bool_option("GUFO_INKLING2_IFCACHE_SPARSE_KV_SELECT_COMPACT",
                    e->impl_->sparse_kv_select_compact);
    if ((e->impl_->sparse_kv_select_reuse || e->impl_->sparse_kv_select_compact) &&
        e->impl_->sparse_kv_budget == 0)
      throw std::invalid_argument("inkling2: sparse K/V selector tuning requires a decode K/V budget");
    if (e->impl_->sparse_verify_share &&
        (!e->impl_->sparse_verify || e->impl_->sparse_decode_only_with_verify))
      throw std::invalid_argument("physical K/V sharing requires sparse verification");
    if (e->impl_->sparse_decode_only_with_verify && !e->impl_->sparse_verify)
      throw std::invalid_argument("dense verification with sparse decode requires sparse/DSpark compatibility");
    if (e->impl_->sparse_verify && e->impl_->sparse_kv_budget == 0)
      throw std::invalid_argument("sparse verification requires a decode K/V budget");
    if (e->impl_->sparse_decode_mandatory &&
        (e->impl_->sparse_kv_budget == 0 ||
         (e->impl_->sparse_verify && !e->impl_->sparse_decode_only_with_verify)))
      throw std::invalid_argument(
          "mandatory sparse K/V ranges require a decode K/V budget and dense verification");
    if (IsCacheOptionEnabled("GUFO_INKLING2_APPROX_DECODE_SPARSE_ADAPTIVE", false) &&
        (!e->impl_->sparse_decode_only_with_verify || e->impl_->sparse_kv_budget != 32768))
      throw std::invalid_argument("adaptive sparse decode requires a 32768-token K/V budget and dense verification");
    set_bool_option("GUFO_INKLING2_APPROX_VERIFY_K_E5M2",
                    e->impl_->approx_verify_k_e5m2);
    set_bool_option("GUFO_INKLING2_APPROX_VERIFY_V_E5M2",
                    e->impl_->approx_verify_v_e5m2);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_V_TILED",
                    e->impl_->ifcache_verify_v_tiled);
    if (e->impl_->ifcache_verify_v_tiled &&
        (e->impl_->approx_verify_k_e5m2 || e->impl_->approx_verify_v_e5m2))
      throw std::invalid_argument(
          "GUFO_INKLING2_IFCACHE_VERIFY_V_TILED requires exact KV; disable "
          "GUFO_INKLING2_APPROX_VERIFY_K_E5M2 and "
          "GUFO_INKLING2_APPROX_VERIFY_V_E5M2");
    if (e->impl_->IsPackedVerifyKvEnabled() &&
        (paired_attention || e->impl_->ifcache_kv_group_rows == 0))
      throw std::invalid_argument(
          "KV sidecar verification uses grouped full attention; enable KV grouping "
          "and disable paired KV options");
    constexpr char kDenseInt8Qk[] = "GUFO_INKLING2_APPROX_DECODE_DENSE_QK_INT8";
    if (const char* raw = std::getenv(kDenseInt8Qk)) {
      const std::string_view option(raw);
      if (option == "packed") {
        e->impl_->approx_decode_dense_qk_int8 = true;
        e->impl_->dense_kv_format = fs::DenseKvFormat::kInt8Key;
      } else if (option == "1") {
        e->impl_->approx_decode_dense_qk_int8 = true;
      } else if (option != "off" && option != "0") {
        throw std::invalid_argument(std::string(kDenseInt8Qk) +
                                    " must be 1, packed, 0 or off");
      }
      std::fprintf(stderr, "inkling2: %s=%s\n", kDenseInt8Qk, raw);
    }
    if (e->impl_->approx_decode_dense_qk_int8 &&
        (e->impl_->sparse_kv_budget || e->impl_->IsPackedVerifyKvEnabled() ||
         (e->impl_->ifcache_kv_group_rows > 0 &&
          (!attention_options.attn_history_pv_fused ||
           attention_options.attn_pv_wave_pack))))
      throw std::invalid_argument(
          "dense INT8 QK requires exact full KV storage; disable sparse KV and "
          "packed verify KV, and use history/PV fusion without PV wave pack "
          "when grouping verification rows");
    constexpr char kDenseKvE4m3[] = "GUFO_INKLING2_APPROX_DECODE_DENSE_KV_E4M3";
    constexpr char kE4m3MinRows[] = "GUFO_INKLING2_APPROX_E4M3_TEXT_COPY_MIN_ROWS";
    constexpr int kDefaultE4m3MinRows = 48;
    if (const char* raw = std::getenv(kDenseKvE4m3)) {
      const std::string_view option = raw;
      auto& impl = *e->impl_;
      auto format = fs::DenseKvFormat::kOff;
      if (option == "1" || option == "text-copy")
        format = fs::DenseKvFormat::kE4m3Packed;
      else if (option == "k-only")
        format = fs::DenseKvFormat::kE4m3Key;
      else if (option == "reference")
        format = fs::DenseKvFormat::kE4m3Reference;
      else if (option != "off" && option != "0")
        throw std::invalid_argument(std::string(kDenseKvE4m3) +
                                    " must be 1, k-only, reference, text-copy, 0 or off");
      const bool text_copy = option == "text-copy";
      const bool combined = text_copy && impl.dense_kv_format == fs::DenseKvFormat::kInt8Key;
      if (format != fs::DenseKvFormat::kOff &&
          (impl.IsPackedVerifyKvEnabled() || impl.sparse_kv_budget != 0 ||
           paired_attention || attention_options.attn_pv_wave_pack ||
           !attention_options.attn_history_pv_fused || impl.ifcache_kv_group_rows < 2))
        throw std::invalid_argument(
            std::string(kDenseKvE4m3) +
            " requires full-history grouped attention with history PV fusion; "
            "disable sparse KV, packed/tiled verification KV, paired KV and wave-pack PV");
      if (format != fs::DenseKvFormat::kOff && impl.approx_decode_dense_qk_int8 && !combined)
        throw std::invalid_argument(
            std::string(kDenseKvE4m3) + " allows INT8 QK only with text-copy and " +
            kDenseInt8Qk + "=packed");
      if (format != fs::DenseKvFormat::kOff)
        impl.dense_kv_format = format;
      if (text_copy)
        impl.e4m3_text_copy_min_rows = kDefaultE4m3MinRows;
      impl.combined_dense_kv = combined;
      std::fprintf(stderr, "inkling2: %s=%s\n", kDenseKvE4m3, raw);
    }
    constexpr char kDecodeKvFormat[] = "GUFO_INKLING2_APPROX_DECODE_KV_FORMAT";
    constexpr char kMxFp8Visits[] = "GUFO_INKLING2_APPROX_DECODE_MXFP8_VISITS";
    constexpr char kMxFp8MaxRows[] = "GUFO_INKLING2_APPROX_DECODE_MXFP8_MAX_ROWS";
    bool explicit_decode_kv_fp16 = false;
    if (const char* raw = std::getenv(kDecodeKvFormat)) {
      const std::string_view option(raw);
      auto& impl = *e->impl_;
      const bool body_only = option == "mxfp8-adjusted-body";
      const bool adjusted = body_only || option == "mxfp8-adjusted";
      if (option == "mxfp8" || adjusted) {
        if (impl.dense_kv_format != fs::DenseKvFormat::kOff ||
            impl.approx_decode_dense_qk_int8 || impl.IsPackedVerifyKvEnabled() ||
            paired_attention || attention_options.attn_pv_wave_pack ||
            impl.sparse_verify_share ||
            (impl.ifcache_kv_group_rows >= 2 && !attention_options.attn_history_pv_fused))
          throw std::invalid_argument(std::string(kDecodeKvFormat) +
              " MXFP8 modes use their own K/V sidecar. Disable overlapping KV packing, "
              "INT8 QK, paired KV, sparse verification sharing and PV wave pack. "
              "Grouped verification requires history PV fusion.");
        impl.dense_kv_format = fs::DenseKvFormat::kMxFp8;
        impl.dense_mxfp8_adjust_exponent = adjusted;
        impl.dense_mxfp8_text_body = body_only;
      } else if (option != "fp16") {
        throw std::invalid_argument(std::string(kDecodeKvFormat) +
                                    " must be fp16, mxfp8, mxfp8-adjusted or mxfp8-adjusted-body");
      } else {
        if (impl.dense_kv_format != fs::DenseKvFormat::kOff ||
            impl.approx_verify_k_e5m2 || impl.approx_verify_v_e5m2)
          throw std::invalid_argument(std::string(kDecodeKvFormat) +
              "=fp16 conflicts with a configured quantized decode or verification KV sidecar.");
        explicit_decode_kv_fp16 = true;
      }
      std::fprintf(stderr, "inkling2: %s=%s\n", kDecodeKvFormat, raw);
    }
    if (const char* raw = std::getenv(kMxFp8Visits)) {
      auto& impl = *e->impl_;
      if (impl.dense_kv_format != fs::DenseKvFormat::kMxFp8)
        throw std::invalid_argument(std::string(kMxFp8Visits) + " requires " +
                                    kDecodeKvFormat + " to select an MXFP8 mode");
      const std::string_view input(raw);
      std::uint64_t mask = 0;
      const auto [end, err] = std::from_chars(input.data(), input.data() + input.size(), mask);
      if (err != std::errc{} || end != input.data() + input.size() || mask == 0)
        throw std::invalid_argument(std::string(kMxFp8Visits) +
                                    " requires a nonzero decimal bitmask");
      impl.dense_mxfp8_visit_mask = mask;
      std::fprintf(stderr, "inkling2: %s=%s\n", kMxFp8Visits, raw);
    }
    if (const char* raw = std::getenv(kMxFp8MaxRows)) {
      auto& impl = *e->impl_;
      if (!impl.dense_mxfp8_text_body)
        throw std::invalid_argument(std::string(kMxFp8MaxRows) + " requires " +
                                    kDecodeKvFormat + "=mxfp8-adjusted-body");
      const std::string_view input(raw);
      int rows = 0;
      const auto [end, err] = std::from_chars(input.data(), input.data() + input.size(), rows);
      if (err != std::errc{} || end != input.data() + input.size() ||
          rows < 1 || rows > Impl::kMaxB)
        throw std::invalid_argument(std::string(kMxFp8MaxRows) + " requires rows in [1," +
                                    std::to_string(Impl::kMaxB) + "]");
      impl.dense_mxfp8_max_rows = rows;
      std::fprintf(stderr, "inkling2: %s=%d\n", kMxFp8MaxRows, rows);
    }
    if (e->impl_->dense_kv_format == fs::DenseKvFormat::kMxFp8) {
      auto& impl = *e->impl_;
      impl.dense_mxfp8_cache_tag = "mxfp8-32-e8m0-sidecar-v1";
      if (impl.dense_mxfp8_adjust_exponent)
        impl.dense_mxfp8_cache_tag += "-adjusted";
      if (impl.dense_mxfp8_text_body)
        impl.dense_mxfp8_cache_tag += "-body";
      if (impl.dense_mxfp8_visit_mask != 0)
        impl.dense_mxfp8_cache_tag += "-visits" + std::to_string(impl.dense_mxfp8_visit_mask);
      if (impl.dense_mxfp8_max_rows != Impl::kMaxB)
        impl.dense_mxfp8_cache_tag += "-rows" + std::to_string(impl.dense_mxfp8_max_rows);
    }
    if (const char* raw = std::getenv(kE4m3MinRows)) {
      if (!e->e4m3_text_copy_enabled())
        throw std::invalid_argument(std::string(kE4m3MinRows) + " requires " +
                                    kDenseKvE4m3 + "=text-copy");
      const std::string_view input(raw);
      int rows = 0;
      const auto [end, err] =
          std::from_chars(input.data(), input.data() + input.size(), rows);
      constexpr int kFirstE4m3Rows = kNarrowAttentionMaxRows + 1;
      constexpr int kLastE4m3Rows = Engine::kMaxVerifyRows;
      if (err != std::errc{} || end != input.data() + input.size() ||
          rows < kFirstE4m3Rows || rows > kLastE4m3Rows)
        throw std::invalid_argument(std::string(kE4m3MinRows) + " must be an integer in [" +
                                    std::to_string(kFirstE4m3Rows) + "," +
                                    std::to_string(kLastE4m3Rows) + "]");
      e->impl_->e4m3_text_copy_min_rows = rows;
    }
    if (e->e4m3_text_copy_enabled())
      std::fprintf(stderr, "inkling2: %s=%zu combined_int8=%d\n",
                   kE4m3MinRows, e->e4m3_text_copy_min_rows(),
                   static_cast<int>(e->combined_dense_kv_enabled()));
    constexpr char kVerifyAttnL2Stripe[] =
        "GUFO_INKLING2_IFCACHE_VERIFY_ATTN_L2_STRIPE";
    set_ifcache_rows(kVerifyAttnL2Stripe, 2, 8,
                     e->impl_->ifcache_verify_attn_l2_stripe);
    const int l2_stripe = e->impl_->ifcache_verify_attn_l2_stripe;
    if (l2_stripe != 0) {
      if (e->impl_->dense_kv_format == fs::DenseKvFormat::kE4m3Packed ||
          e->impl_->dense_kv_format == fs::DenseKvFormat::kE4m3Key ||
          e->impl_->dense_kv_format == fs::DenseKvFormat::kE4m3Reference ||
          e->impl_->dense_kv_format == fs::DenseKvFormat::kMxFp8)
        throw std::invalid_argument("FP8 KV requires L2 attention stripes to be off");
      if (l2_stripe != 2 && l2_stripe != 4 && l2_stripe != 8)
        throw std::invalid_argument(std::string(kVerifyAttnL2Stripe) +
                                    " must be off, 2, 4, or 8");
      if (!e->impl_->ifcache_verify_attn_chunk_batch ||
          e->impl_->ifcache_kv_group_rows != 5 || paired_attention ||
          attention_options.kv_l2_order || !attention_options.attn_history_pv_fused ||
          attention_options.attn_pv_wave_pack || e->impl_->IsPackedVerifyKvEnabled())
        throw std::invalid_argument(std::string(kVerifyAttnL2Stripe) +
            " requires batched grouped full attention (group rows 5) and fused "
            "history/PV; disable alternative L2 ordering, KV sharing/packing, "
            "and PV wave packing");
    }
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_ROUTE_PARALLEL_PREFIX",
                    e->impl_->ifcache_moe_route_parallel_prefix);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_MOE_EXPERT_TAIL",
                    e->impl_->ifcache_prefill_moe_expert_tail);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_MOE_LIVE_DISPATCH",
                    e->impl_->ifcache_prefill_moe_live_dispatch);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_MOE_EXPERT_BATCH",
                    e->impl_->ifcache_prefill_moe_expert_batch);
    if (e->impl_->ifcache_prefill_moe_expert_batch &&
        e->impl_->ifcache_prefill_moe_expert_tail)
      throw std::invalid_argument(
          "inkling2: prefill MoE expert batching requires expert tail splitting off");
    if (e->impl_->ifcache_prefill_moe_live_dispatch &&
        (e->impl_->ifcache_prefill_moe_expert_batch ||
         e->impl_->ifcache_prefill_moe_expert_tail))
      throw std::invalid_argument(
          "inkling2: prefill MoE live dispatch requires legacy expert batching and tail splitting off");
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFILL_MOE_ACT_TILE",
                    e->impl_->ifcache_prefill_moe_act_tile);
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_NVFP4_DOWN_PACK",
                    e->impl_->ifcache_decode_nvfp4_down_pack);
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_NVFP4_DOWN_PACK_FP16",
                    e->impl_->ifcache_decode_nvfp4_down_pack_fp16);
    e->impl_->ifcache_decode_nvfp4_down_pack |= e->impl_->ifcache_decode_nvfp4_down_pack_fp16;
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_NVFP4_REGISTER_UNPACK",
                    e->impl_->ifcache_decode_nvfp4_register_unpack);
    constexpr char kDecodeNvfp4SharedQuant[] =
        "GUFO_INKLING2_IFCACHE_DECODE_NVFP4_SHARED_QUANT";
    if (const char* option = std::getenv(kDecodeNvfp4SharedQuant)) {
      using Mode = Impl::Nvfp4SharedQuant;
      const std::string_view mode(option);
      if (mode == "gate-up")
        e->impl_->decode_nvfp4_shared_quant = Mode::kGateUp;
      else if (mode == "down")
        e->impl_->decode_nvfp4_shared_quant = Mode::kDown;
      else if (mode == "both")
        e->impl_->decode_nvfp4_shared_quant = Mode::kBoth;
      else if (mode == "gate-up-router")
        e->impl_->decode_nvfp4_shared_quant = Mode::kGateUpRouter;
      else if (mode != "off" && mode != "0")
        throw std::invalid_argument(std::string(kDecodeNvfp4SharedQuant) +
                                    " requires off, gate-up, down, both or gate-up-router");
      std::fprintf(stderr, "inkling2: %s=%s\n", kDecodeNvfp4SharedQuant, option);
    }
    set_bool_option("GUFO_INKLING2_DECODE_NVFP4_PROFILE",
                    e->impl_->profile_decode_nvfp4);
    constexpr char kDecodeNvfp4DownLayer[] =
        "GUFO_INKLING2_IFCACHE_DECODE_NVFP4_DOWN_PACK_LAYER";
    if (const char* option = std::getenv(kDecodeNvfp4DownLayer)) {
      const std::string_view value(option);
      int layer = -1;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), layer);
      if (error != std::errc{} || end != value.data() + value.size() ||
          layer < 0 || layer >= static_cast<int>(e->impl_->lf.size()))
        throw std::invalid_argument(std::string(kDecodeNvfp4DownLayer) +
                                    " requires a zero-based physical layer index");
      e->impl_->decode_nvfp4_down_pack_layer = layer;
    }
    constexpr char kMoeGuWeight[] = "GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_WEIGHT";
    if (const char* option = std::getenv(kMoeGuWeight)) {
      const std::string_view mode(option);
      if (mode == "fp16-lds")
        e->impl_->prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kFp16Lds;
      else if (mode == "fp16-direct")
        e->impl_->prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kFp16Direct;
      else if (mode == "quant-direct")
        e->impl_->prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kQuantDirect;
      else if (mode == "quant-lds")
        e->impl_->prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kQuantLds;
      else if (mode == "off")
        e->impl_->prefill_moe_gu_weight_mode = fs::MoeGuWeightMode::kOff;
      else
        throw std::invalid_argument(std::string(kMoeGuWeight) +
                                    " requires off, fp16-lds, fp16-direct, quant-direct or quant-lds");
      std::fprintf(stderr, "inkling2: %s=%s\n", kMoeGuWeight, option);
    }
    if (e->impl_->prefill_moe_gu_weight_mode != fs::MoeGuWeightMode::kOff &&
        (e->impl_->ifcache_prefill_moe_expert_tail ||
         e->impl_->ifcache_prefill_moe_expert_batch))
      throw std::invalid_argument("inkling2: prepared prefill gate/up requires expert batching and tail splitting off");
    constexpr std::array moe_gu_tuning_options{
        std::pair{"GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_PAIR_LOAD", fs::kMoeGuPairLoad},
        std::pair{"GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_LDS_SWIZZLE", fs::kMoeGuLdsSwizzle},
        std::pair{"GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_TRIM_BARRIER", fs::kMoeGuTrimBarrier},
        std::pair{"GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_COMPACT_SITU", fs::kMoeGuCompactSitu},
        std::pair{"GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_SCHEDULE", fs::kMoeGuSchedule},
    };
    for (const auto& [name, bit] : moe_gu_tuning_options) {
      bool enabled = false;
      set_bool_option(name, enabled);
      if (enabled)
        e->impl_->prefill_moe_gu_tuning |= bit;
    }
    if (e->impl_->prefill_moe_gu_tuning != 0 &&
        (e->impl_->prefill_moe_gu_weight_mode != fs::MoeGuWeightMode::kQuantLds ||
         !e->impl_->ifcache_prefill_moe_act_tile))
      throw std::invalid_argument(
          "inkling2: gate/up tuning requires quant-lds and PREFILL_MOE_ACT_TILE=1");
    constexpr char kMoeGuWeightLayer[] = "GUFO_INKLING2_IFCACHE_PREFILL_MOE_GU_WEIGHT_LAYER";
    if (const char* option = std::getenv(kMoeGuWeightLayer)) {
      const std::string_view value(option);
      int layer = -1;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), layer);
      if (error != std::errc{} || end != value.data() + value.size() ||
          layer < 0 || layer >= static_cast<int>(e->impl_->lf.size()))
        throw std::invalid_argument(std::string(kMoeGuWeightLayer) +
                                    " requires a zero-based physical layer index");
      e->impl_->prefill_moe_gu_weight_layer = layer;
    }
    constexpr char kP4GateUp[] = "GUFO_INKLING2_APPROX_PREFILL_MOE_GATE_UP_WMMA";
    if (const char* option = std::getenv(kP4GateUp)) {
      const std::string_view mode(option);
      if (mode == "int4")
        e->impl_->approx_prefill_moe_p4_gate_up = true;
      else if (mode != "off" && mode != "0")
        throw std::invalid_argument(std::string(kP4GateUp) + " requires off or int4");
      if (e->impl_->approx_prefill_moe_p4_gate_up && e->impl_->ifcache_prefill_moe_expert_batch)
        throw std::invalid_argument("inkling2: P4 gate/up requires prefill expert batching off");
    }
    constexpr char kP4Down[] = "GUFO_INKLING2_APPROX_PREFILL_MOE_DOWN_WMMA";
    if (const char* option = std::getenv(kP4Down)) {
      const std::string_view mode(option);
      if (mode == "int4")
        e->impl_->approx_prefill_moe_p4_down = true;
      else if (mode != "off" && mode != "0")
        throw std::invalid_argument(std::string(kP4Down) + " requires off or int4");
      if (e->impl_->approx_prefill_moe_p4_down &&
          e->impl_->ifcache_prefill_moe_expert_batch)
        throw std::invalid_argument("inkling2: P4 down requires prefill expert batching off");
    }
    constexpr char kMoePackedLayers[] = "GUFO_INKLING2_PREFILL_MOE_PACKED_LAYERS";
    if (const char* option = std::getenv(kMoePackedLayers);
        option != nullptr && std::string_view(option) != "off") {
      if (e->impl_->prefill_moe_gu_weight_mode != fs::MoeGuWeightMode::kQuantLds ||
          e->impl_->prefill_moe_gu_weight_layer >= 0)
        throw std::invalid_argument(std::string(kMoePackedLayers) +
                                    " requires quant-lds; unset PREFILL_MOE_GU_WEIGHT_LAYER");
      auto& layers = e->impl_->prefill_moe_packed_layers;
      std::string_view remaining(option);
      for (;;) {
        const std::size_t comma = remaining.find(',');
        const auto item = remaining.substr(0, comma);
        int layer = -1;
        const auto [end, error] = std::from_chars(item.data(), item.data() + item.size(), layer);
        if (error != std::errc{} || end != item.data() + item.size() || layer < 0 ||
            layer >= static_cast<int>(e->impl_->lf.size()) ||
            std::find(layers.begin(), layers.end(), layer) != layers.end())
          throw std::invalid_argument(std::string(kMoePackedLayers) +
                                      " requires unique comma-separated physical layer indices");
        layers.push_back(layer);
        if (comma == std::string_view::npos)
          break;
        remaining.remove_prefix(comma + 1);
      }
      std::fprintf(stderr, "inkling2: %s=%s\n", kMoePackedLayers, option);
    }
    if (e->impl_->ifcache_prefill_moe_act_tile &&
        (e->impl_->ifcache_prefill_moe_expert_batch ||
         e->impl_->ifcache_prefill_moe_expert_tail))
      throw std::invalid_argument(
          "inkling2: tiled MoE activations require prefill expert batching and tail splitting off");
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_MOE_GROUP_ROWS", 1, e->impl_->VerifyRowLimit(),
                     e->impl_->ifcache_moe_group_rows);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_MOE_GU_QUANT_MIN_ROWS", 1, e->impl_->VerifyRowLimit(),
                     e->impl_->ifcache_moe_gu_quant_min_rows);
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_GU_DENSE_GROUPS",
                    e->impl_->ifcache_moe_gu_dense_groups);
    if (const char* mode = std::getenv("GUFO_INKLING2_IFCACHE_MOE_GU_QUANT_MODE")) {
      const std::string_view option(mode);
      if (option == "single")
        e->impl_->ifcache_moe_gu_quant_mode = 1;
      else if (option == "batched")
        e->impl_->ifcache_moe_gu_quant_mode = 2;
      else if (option == "wave")
        e->impl_->ifcache_moe_gu_quant_mode = 3;
      else if (option == "adaptive")
        e->impl_->ifcache_moe_gu_quant_mode = 4;
      else
        throw std::invalid_argument(
            "GUFO_INKLING2_IFCACHE_MOE_GU_QUANT_MODE requires single, batched, wave or adaptive");
      std::fprintf(stderr, "inkling2: GUFO_INKLING2_IFCACHE_MOE_GU_QUANT_MODE=%s\n", mode);
    }
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_MOE_GU_QUANT_MIN_SAVED_PCT", 1, 100,
                     e->impl_->ifcache_moe_gu_quant_min_saved_pct);
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_DOWN_ACT_TILE",
                    e->impl_->ifcache_moe_down_act_tile);
    if (e->impl_->ifcache_moe_gu_quant_mode == 4 &&
        e->impl_->ifcache_moe_gu_quant_min_saved_pct == 0)
      throw std::invalid_argument("adaptive grouped MoE requires a positive saved sync percentage");
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_GROUP_COMPACT",
                    e->impl_->ifcache_moe_group_compact);
    // 共通内積を無効にした比較では、端数処理も既定で無効にする。
    e->impl_->ifcache_moe_group_mask_tail =
        e->impl_->ifcache_moe_group_compact;
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_GROUP_MASK_TAIL",
                    e->impl_->ifcache_moe_group_mask_tail);
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_GROUP_TAIL_SPECIALIZE",
                    e->impl_->ifcache_moe_group_tail_specialize);
    set_bool_option("GUFO_INKLING2_IFCACHE_MOE_EXPERT_DISPATCH",
                    e->impl_->ifcache_moe_expert_dispatch);
    set_bool_option("GUFO_INKLING2_IFCACHE_CROSS_PASS_PROJECTION_PROBE",
                    e->impl_->cross_pass_projection_probe);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_CROSS_PASS_PROJECTION",
                    e->impl_->ifcache_verify_cross_pass_projection);
    set_bool_option("GUFO_INKLING2_IFCACHE_PROJECTION_REGISTER_REDUCE",
                    e->impl_->ifcache_projection_register_reduce);
    set_bool_option("GUFO_INKLING2_IFCACHE_VERIFY_Q8_SPLIT_QUANT",
                    e->impl_->ifcache_verify_q8_split_quant);
    constexpr char kNarrowProjection[] = "GUFO_INKLING2_IFCACHE_VERIFY_NARROW_PROJECTION";
    const auto* narrow_projection_value = std::getenv(kNarrowProjection);
    const std::string_view narrow_projection =
        narrow_projection_value ? narrow_projection_value : "off";
    if (narrow_projection == "1")
      e->impl_->ifcache_narrow_projection = NarrowProjectionMode::kBoth;
    else if (narrow_projection == "qkv")
      e->impl_->ifcache_narrow_projection = NarrowProjectionMode::kQkv;
    else if (narrow_projection == "out")
      e->impl_->ifcache_narrow_projection = NarrowProjectionMode::kOutput;
    else if (narrow_projection != "off" && narrow_projection != "0")
      throw std::invalid_argument(std::string(kNarrowProjection) + " must be 1, qkv, out, 0 or off");
    std::fprintf(stderr, "inkling2: %s=%s\n", kNarrowProjection,
                 e->impl_->ifcache_narrow_projection == NarrowProjectionMode::kOff
                     ? "off" : narrow_projection_value);
    set_bool_option("GUFO_INKLING2_IFCACHE_PROJECTION_TILE_PAIR",
                    e->impl_->ifcache_projection_tile_pair);
    set_bool_option("GUFO_INKLING2_IFCACHE_PROJECTION_TILE_PAIR_PARALLEL",
                    e->impl_->ifcache_projection_tile_pair_parallel);
    if (e->impl_->ifcache_moe_group_mask_tail &&
        !e->impl_->ifcache_moe_group_compact)
      throw std::invalid_argument(
          "GUFO_INKLING2_IFCACHE_MOE_GROUP_MASK_TAIL requires "
          "GUFO_INKLING2_IFCACHE_MOE_GROUP_COMPACT=1");
    e->impl_->verify_moe_tail_profile =
        IsCacheOptionEnabled("GUFO_INKLING2_VERIFY_MOE_TAIL_PROFILE", false);
    set_bool_option("GUFO_INKLING2_APPROX_MOE_EXPERT_PRUNE",
                    e->impl_->approx_moe_expert_prune);
    if (const char* path = std::getenv("GUFO_INKLING2_APPROX_DECODE_W3_EXPERTS")) {
      const std::string_view option(path);
      if (option.empty())
        throw std::invalid_argument(
            "inkling2: GUFO_INKLING2_APPROX_DECODE_W3_EXPERTS requires a W3X directory or off");
      if (option != "0" && option != "off")
        e->impl_->decode_w3_directory = path;
    }
    constexpr char kDecodeDLayout[] = "GUFO_INKLING2_DECODE_D_LAYOUT";
    if (const char* value = std::getenv(kDecodeDLayout); value && *value) {
      const std::string_view mode(value);
      if (mode == "projection")
        e->impl_->decode_d_projection_layout = true;
      else if (mode != "off")
        throw std::invalid_argument(std::string(kDecodeDLayout) + " requires off or projection");
    }
    constexpr char kQ2Weights[] = "GUFO_INKLING2_APPROX_DECODE_Q2_WEIGHTS";
    if (const char* value = std::getenv(kQ2Weights)) {
      const std::string_view mode(value);
      if (mode == "q8-experts")
        e->impl_->decode_q2_q8_experts = true;
      else if (mode != "off" && mode != "0")
        throw std::invalid_argument(std::string(kQ2Weights) + " requires off or q8-experts");
      if (e->impl_->decode_q2_q8_experts && !e->impl_->decode_w3_directory.empty())
        throw std::invalid_argument("inkling2: Q2 and W3X expert replacements are mutually exclusive");
    }
    constexpr char kQ2Projection[] = "GUFO_INKLING2_APPROX_DECODE_Q2_PROJECTIONS";
    if (const char* value = std::getenv(kQ2Projection)) {
      const std::string_view mode(value);
      if (mode == "output-narrow")
        e->impl_->decode_q2_narrow_output = true;
      else if (mode != "off" && mode != "0")
        throw std::invalid_argument(std::string(kQ2Projection) + " requires off or output-narrow");
    }
    bool w3_query = false, w3_key_value = false;
    set_bool_option("GUFO_INKLING2_APPROX_DECODE_W3_ATTN_Q", w3_query);
    set_bool_option("GUFO_INKLING2_APPROX_DECODE_W3_ATTN_KV", w3_key_value);
    set_bool_option("GUFO_INKLING2_APPROX_DECODE_W3_ATTN_O", e->impl_->decode_w3_output);
    const auto set_w3_attention_limit = [](const char* name, int maximum, int& destination) {
      if (const char* value = std::getenv(name)) {
        const std::string_view input(value);
        int count = 0;
        const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), count);
        if (error != std::errc{} || end != input.data() + input.size() ||
            count < 1 || count > maximum)
          throw std::invalid_argument(std::string(name) + " requires an integer in [1," +
                                      std::to_string(maximum) + "]");
        destination = count;
      }
      std::fprintf(stderr, "inkling2: %s=%d\n", name, destination);
    };
    set_w3_attention_limit("GUFO_INKLING2_APPROX_DECODE_W3_ATTN_MAX_ROWS", kW3ProjectionMaxRows,
                          e->impl_->decode_w3_attention_max_rows);
    set_w3_attention_limit("GUFO_INKLING2_APPROX_DECODE_W3_ATTN_TAIL_LAYERS", kW3ProjectionMaxLayers,
                          e->impl_->decode_w3_attention_tail_layers);
    e->impl_->decode_w3_projection_mask =
        (w3_query ? kW3ProjectionQuery : 0) | (w3_key_value ? kW3ProjectionKeyValue : 0);
    if (e->impl_->decode_w3_output && e->impl_->decode_q2_narrow_output)
      throw std::invalid_argument("inkling2: attention output already uses Q2; "
                                  "set GUFO_INKLING2_APPROX_DECODE_Q2_PROJECTIONS=off to use W3");
    if (e->impl_->decode_w3_projection_mask != 0 || e->impl_->decode_w3_output) {
      auto& tag = e->impl_->decode_w3_attention_cache_tag;
      if (!e->impl_->decode_w3_directory.empty()) {
        tag = w3x::kCacheTag;
        tag += '+';
      }
      tag += "attn-w3-group32-v1";
      if (w3_query)
        tag += "-q";
      if (w3_key_value)
        tag += "-kv";
      if (e->impl_->decode_w3_output)
        tag += "-o";
      if (e->impl_->decode_w3_attention_max_rows < kW3ProjectionMaxRows)
        tag += "-maxrows" + std::to_string(e->impl_->decode_w3_attention_max_rows);
      if (e->impl_->decode_w3_attention_tail_layers < kW3ProjectionMaxLayers)
        tag += "-tail" + std::to_string(e->impl_->decode_w3_attention_tail_layers);
    }
    set_bool_option("GUFO_INKLING2_IFCACHE_W3X_REGISTER_UNPACK",
                    e->impl_->w3x_register_unpack);
    set_bool_option("GUFO_INKLING2_IFCACHE_W3X_SHARED_QUANT",
                    e->impl_->w3x_shared_quant);
    set_bool_option("GUFO_INKLING2_IFCACHE_W3X_EXPERT_WMMA",
                    e->impl_->w3x_expert_wmma);
    constexpr char kW3xNibblePack[] = "GUFO_INKLING2_IFCACHE_W3X_NIBBLE_PACK";
    const char* nibble = std::getenv(kW3xNibblePack);
    const std::string_view nibble_mode = nibble ? nibble : "off";
    if (nibble_mode == "1" || nibble_mode == "all")
      e->impl_->w3x_nibble_mode = W3xNibbleMode::kAll;
    else if (nibble_mode == "q8")
      e->impl_->w3x_nibble_mode = W3xNibbleMode::kQ8Layers;
    else if (nibble_mode != "off" && nibble_mode != "0")
      throw std::invalid_argument(std::string(kW3xNibblePack) + " requires all, q8, 1, 0 or off");
    if (e->impl_->decode_w3_directory.empty() &&
        (e->impl_->w3x_register_unpack || e->impl_->w3x_shared_quant ||
         e->impl_->w3x_expert_wmma || e->impl_->w3x_nibble_mode != W3xNibbleMode::kOff))
      throw std::invalid_argument(
          "inkling2: W3X tuning requires GUFO_INKLING2_APPROX_DECODE_W3_EXPERTS=<directory>");
    std::fprintf(stderr, "inkling2: %s=%s\n", kW3xNibblePack, nibble_mode.data());
    e->impl_->approx_moe_expert_prune_profile =
        IsCacheOptionEnabled("GUFO_INKLING2_APPROX_MOE_EXPERT_PRUNE_PROFILE",
                             false);
    set_bool_option("GUFO_INKLING2_IFCACHE_CTL_COMPACT",
                    e->impl_->ifcache_ctl_compact);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_HEAD_MMA_ROWS", 2, e->impl_->VerifyRowLimit(),
                     e->impl_->ifcache_head_mma_rows);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_CTL_FUSE_ROWS", 1, 4096,
                     e->impl_->ifcache_ctl_fuse_rows);
    set_bool_option("GUFO_INKLING2_IFCACHE_PREFETCH_QK_BATCH",
                    e->impl_->ifcache_prefetch_qk_batch);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_WEIGHT_PREFETCH_KIB", 1, 8192,
                     e->impl_->ifcache_prefetch_kib);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_MESSAGE_LAYERS", 1,
                     static_cast<int>(e->weights_.config.CoreLen()),
                     e->impl_->ifcache_message_layers);
    set_bool_option("GUFO_INKLING2_IFCACHE_DECODE_MESSAGE_OVERLAP",
                    e->impl_->ifcache_decode_message_overlap);
    set_bool_option("GUFO_INKLING2_IFCACHE_READY_MESSAGE_OVERLAP",
                    e->impl_->ifcache_ready_message_overlap);
    set_ifcache_rows("GUFO_INKLING2_IFCACHE_MOE_PREFETCH_KIB", 1, 8192,
                     e->impl_->ifcache_moe_prefetch_kib);
    if (const char* option = std::getenv("GUFO_INKLING2_VERIFY_ATTENTION_CHUNK")) {
      if (std::string_view(option) == "10")
        e->impl_->verify_attention_chunk = Impl::kWideVerifyAttentionChunk;
      else if (std::string_view(option) == "15")
        e->impl_->verify_attention_chunk = Impl::kThreeGroupVerifyAttentionChunk;
      else if (std::string_view(option) == "20")
        e->impl_->verify_attention_chunk = Impl::kFourGroupVerifyAttentionChunk;
      else if (std::string_view(option) == "25")
        e->impl_->verify_attention_chunk = Impl::kFiveGroupVerifyAttentionChunk;
      else if (std::string_view(option) == "30")
        e->impl_->verify_attention_chunk = Impl::kSixGroupVerifyAttentionChunk;
      else if (std::string_view(option) == "8")
        e->impl_->verify_attention_chunk = Impl::kChunk;
      else
        throw std::runtime_error(
            "inkling2: invalid GUFO_INKLING2_VERIFY_ATTENTION_CHUNK; use 8, 10, 15, 20, 25 or 30");
    }
    e->impl_->adaptive_verify_attention_chunk = IsCacheOptionEnabled(
        "GUFO_INKLING2_IFCACHE_VERIFY_CHUNK_ADAPTIVE", true);
    std::fprintf(stderr, "inkling2: verify_attention_chunk=%d adaptive=%s\n",
                 e->impl_->verify_attention_chunk,
                 e->impl_->adaptive_verify_attention_chunk ? "on" : "off");
    constexpr char kFullKvE4m3[] = "GUFO_INKLING2_APPROX_FULL_KV_E4M3";
    constexpr char kPrefillFullKvE4m3[] = "GUFO_INKLING2_APPROX_PREFILL_FULL_KV_E4M3";
    set_bool_option(kFullKvE4m3, e->impl_->full_kv_e4m3);
    bool prefill_full_kv_e4m3 = false;
    set_bool_option(kPrefillFullKvE4m3, prefill_full_kv_e4m3);
    e->impl_->full_kv_e4m3 |= prefill_full_kv_e4m3;
    if (explicit_decode_kv_fp16 && e->impl_->full_kv_e4m3)
      throw std::invalid_argument(std::string(kDecodeKvFormat) +
          "=fp16 conflicts with canonical E4M3 KV storage.");
    if ((e->impl_->prefill_far_kv_map_capacity != 0 ||
         e->impl_->prefill_far_v_drop != 0.f) &&
        (e->impl_->full_kv_e4m3 || e->approx_prefill_far_near() ||
         e->impl_->ifcache_prefill_far_qk_mode != 0 ||
         e->impl_->ifcache_prefill_far_pv_mode != 0 ||
         e->impl_->ifcache_prefill_pv_pack_db))
      throw std::invalid_argument(std::string(kPrefillFarKvBudget) +
          " requires FP16 KV, shared softmax state and standard QK/PV kernels");
    if (e->impl_->shared_kv_summary && e->impl_->full_kv_e4m3)
      throw std::invalid_argument("inkling2: shared K summaries require FP16 K");
    if (e->impl_->full_kv_e4m3 &&
        (e->impl_->dense_kv_format != fs::DenseKvFormat::kOff ||
         e->impl_->approx_decode_dense_qk_int8 || e->impl_->sparse_kv_budget != 0 ||
         e->impl_->IsPackedVerifyKvEnabled() || paired_attention ||
         e->impl_->ifcache_verify_attn_l2_stripe != 0 || e->approx_prefill_far_near() ||
         e->impl_->ifcache_prefill_far_qk_mode != 0 ||
         e->impl_->ifcache_prefill_far_pv_mode != 0 ||
         e->impl_->ifcache_prefill_pv_pack_db))
      throw std::invalid_argument(std::string(prefill_full_kv_e4m3 ? kPrefillFullKvE4m3 : kFullKvE4m3) +
          " replaces FP16 full-attention rows; disable sparse, INT8 QK, KV sidecars, "
          "paired/striped K/V attention and alternative prefill QK/PV kernels");
    if (e->impl_->full_kv_e4m3 && e->impl_->ifcache_prefill_far_v_pack)
      std::fprintf(stderr, "inkling2: canonical E4M3 replaces FP16 prefill V packing\n");
    e->impl_->s = nullptr;
    e->impl_->dw.Upload(*e->reader_, e->weights_, &e->weight_bytes_);
    e->impl_->Init(e.get());
    // Init read the small tensors it converts (router, loop controllers, bias
    // tables) through the mapping; nothing reads it again. Drop those pages
    // from the process (a later read would refault them from the file).
    for (const auto& region : e->reader_->GetMappedRegions())
      platform::ReleaseMappedPages(region.data, region.size);
    e->impl_->decode_prefetch = e->impl_->ifcache_prefetch_kib > 0;
    return e;
  } catch (const std::exception& ex) {
    if (error)
      *error = ex.what();
    return nullptr;
  }
}

Engine::StateLayout Engine::DeclareState() const {
  StateLayout layout;
  auto& state = layout.state;
  const std::size_t kv_row = static_cast<std::size_t>(kKV) * 2;  // f16
  const std::size_t global_kv_row = impl_->full_kv_e4m3 ? kFullKvE4m3RowBytes : kv_row;
  const std::size_t ring = 1024 + ubatch_;
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    if (weights_.config.global_layer[phys]) {
      // Global visits keep every position: rows backed as they are written.
      layout.k[i] = state.Context({.row_bytes = global_kv_row, .rows = max_context_});
      layout.v[i] = state.Context({.row_bytes = global_kv_row, .rows = max_context_});
      if (impl_->shared_kv_summary) {
        const auto blocks = max_context_ / fs::kSparseKvBlock;
        if (blocks != 0)
          layout.key_summary[i] = state.Fixed(
              static_cast<std::size_t>(blocks) * fs::kSparseKvSummaryBytesPerBlock);
      }
      if (impl_->prefill_far_v8_protected != 0)
        layout.far_v8[i] = state.Context({.row_bytes = kKV, .rows = max_context_});
      if (!impl_->full_kv_e4m3 && impl_->ifcache_prefill_far_v_pack &&
          !impl_->ifcache_prefill_far_v_compact)
        layout.prefill_far_v[i] =
            state.Context({.row_bytes = kv_row, .rows = max_context_});
      const auto format = impl_->DenseKvFormatForVisit(i);
      if (format == fs::DenseKvFormat::kInt8Key ||
          format == fs::DenseKvFormat::kE4m3Key) {
        const std::size_t row_bytes = format == fs::DenseKvFormat::kInt8Key
            ? fs::kDenseInt8KeyRowBytes
            : kKV;
        layout.packed_k[i] =
            state.Context({.row_bytes = row_bytes, .rows = max_context_});
      } else if (format != fs::DenseKvFormat::kOff) {
        const std::size_t row_bytes = format == fs::DenseKvFormat::kMxFp8
            ? fs::kDenseMxFp8RowBytes
            : format == fs::DenseKvFormat::kE4m3Packed ? kKV : kv_row;
        layout.packed_k[i] =
            state.Context({.row_bytes = row_bytes, .rows = max_context_});
        layout.packed_v[i] =
            state.Context({.row_bytes = row_bytes, .rows = max_context_});
      }
      if (impl_->combined_dense_kv)
        layout.packed_int8_k[i] =
            state.Context({.row_bytes = fs::kDenseInt8KeyRowBytes, .rows = max_context_});
      if (impl_->approx_verify_k_e5m2)
        layout.packed_k[i] =
            state.Context({.row_bytes = kKV, .rows = max_context_});
      if (impl_->ifcache_verify_v_tiled) {
        constexpr std::size_t tile = fs::kVerifyVTileRows;
        const auto rows = (static_cast<std::size_t>(max_context_) + tile - 1) /
                          tile * tile;
        layout.packed_v[i] = state.Context({.row_bytes = kv_row, .rows = rows});
      } else if (impl_->approx_verify_v_e5m2) {
        layout.packed_v[i] =
            state.Context({.row_bytes = kKV, .rows = max_context_});
      }
    } else {
      // Window visits keep a ring of window + one ubatch rows.
      layout.k[i] = state.Fixed(kv_row * ring);
      layout.v[i] = state.Fixed(kv_row * ring);
    }
    layout.conv[i] =
        state.Fixed(static_cast<std::size_t>(kConvChannels) * 3 * 4);
  }
  layout.table = state.Fixed(48 * sizeof(fs::SlotEntry));
  layout.logits =
      state.Fixed(static_cast<std::size_t>(weights_.config.n_vocab_text) * 4);
  if (impl_ != nullptr && impl_->dsp) {
    const bool dflash2 = has_dflash2();
    const int layers = dflash2 ? Drafter::kDFlash2Layers : Drafter::kLayers;
    const auto draft_ring = dflash2 ? Drafter::kDFlash2Window + ubatch_ : ring;
    for (int l = 0; l < layers; ++l) {
      if (dflash2 || Drafter::WindowLayer(l)) {
        layout.dk[l] = state.Fixed(kv_row * draft_ring);
        layout.dv[l] = state.Fixed(kv_row * draft_ring);
      } else {
        layout.dk[l] =
            state.Context({.row_bytes = kv_row, .rows = max_context_});
        layout.dv[l] =
            state.Context({.row_bytes = kv_row, .rows = max_context_});
      }
    }
    layout.df = state.Fixed(2304 * 4);
    if (const int rows = impl_->dsp->DeferredKvRows(max_context_, ring))
      layout.deferred_draft_kv = state.Fixed(
          rows * Drafter::kContextFeatureFloats * sizeof(std::uint16_t));
    if (const int rows = impl_->dsp->DeferredPrefillWindowRows(ring))
      layout.deferred_prefill_draft_window = state.Fixed(
          static_cast<std::size_t>(rows) * 2 * kEmbd * sizeof(std::uint16_t));
    if (impl_->dsp->captures_loop_features())
      layout.dloop = state.Fixed(Drafter::kLoopFeatureFloats * sizeof(float) *
                                 (Impl::DirectLoopFeatures() ? 2 * Impl::kMaxB : 1));
    if (impl_->dsp->overlaps_loop_projection())
      layout.dloop_projection = state.Fixed(kLoopHeadRank * sizeof(float));
  }
  return layout;
}

std::size_t Engine::session_bytes() const {
  return DeclareState().state.Bytes(mem::StateBytes::kSize);
}

std::size_t Engine::demand_mapped_bytes() const {
  if (!mem::DemandMapped())
    return 0;
  return DeclareState().state.ContextBytes(mem::StateBytes::kSize);
}

std::unique_ptr<Session> Engine::NewSession() {
  std::unique_ptr<Session> s(new Session());
  s->retain_prefill_v_tiles_ = impl_->retain_prefill_v_tiles;
  s->tracks_kv_metadata_ = impl_->shared_kv_summary || impl_->prefill_far_v8_protected != 0;
  if (impl_->shared_kv_summary)
    s->key_summary_owner_ = ++impl_->next_key_summary_owner;
  const StateLayout layout = DeclareState();
  std::string error;
  {
    std::shared_lock<std::shared_mutex> gate(CaptureGate());
    s->state_ = mem::SessionState::Create(layout.state, &error);
  }
  if (!s->state_)
    throw std::runtime_error("inkling2: session state: " + error);
  const auto& state = *s->state_;
  s->bytes_ = state.allocated_bytes();
  const std::size_t ring = 1024 + ubatch_;
  fs::SlotEntry host[48];
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    auto& sl = s->slots_[i];
    sl.global = weights_.config.global_layer[phys];
    sl.rows = sl.global ? max_context_ : ring;
    sl.row_bytes = sl.global && impl_->full_kv_e4m3 ? kFullKvE4m3RowBytes : kKV * 2;
    sl.k = state.data(layout.k[i]);
    sl.v = state.data(layout.v[i]);
    sl.conv = state.data<float>(layout.conv[i]);
    if (sl.global) {
      s->regions_.push_back(state.region(layout.k[i]));
      s->regions_.push_back(state.region(layout.v[i]));
      if (impl_->shared_kv_summary && max_context_ >= fs::kSparseKvBlock)
        sl.key_summary = state.data(layout.key_summary[i]);
      if (impl_->prefill_far_v8_protected != 0) {
        sl.far_v8 = state.data(layout.far_v8[i]);
        sl.far_v8_region = state.region(layout.far_v8[i]);
      }
      if (!impl_->full_kv_e4m3 && impl_->ifcache_prefill_far_v_pack &&
          !impl_->ifcache_prefill_far_v_compact) {
        sl.prefill_far_v = state.data(layout.prefill_far_v[i]);
        sl.prefill_far_v_region = state.region(layout.prefill_far_v[i]);
      }
      const auto format = impl_->DenseKvFormatForVisit(i);
      const bool dense_packed_v = format == fs::DenseKvFormat::kE4m3Packed ||
                                  format == fs::DenseKvFormat::kE4m3Reference ||
                                  format == fs::DenseKvFormat::kMxFp8;
      if (format != fs::DenseKvFormat::kOff || impl_->approx_verify_k_e5m2) {
        sl.packed_k = state.data(layout.packed_k[i]);
        s->packed_verify_regions_.push_back(state.region(layout.packed_k[i]));
      }
      if (dense_packed_v || impl_->approx_verify_v_e5m2 || impl_->ifcache_verify_v_tiled) {
        sl.packed_v = state.data(layout.packed_v[i]);
        s->packed_verify_regions_.push_back(state.region(layout.packed_v[i]));
      }
      if (impl_->combined_dense_kv) {
        sl.packed_int8_k = state.data(layout.packed_int8_k[i]);
        s->packed_int8_regions_.push_back(state.region(layout.packed_int8_k[i]));
      }
    }
    host[i] = {sl.k, sl.v, sl.conv, static_cast<int>(sl.rows), 0};
  }
  s->tbl_ = state.data(layout.table);
  s->dlogits_ = state.data<float>(layout.logits);
  s->vocab_ = weights_.config.n_vocab_text;
  if (impl_->dsp) {
    const bool dflash2 = has_dflash2();
    s->draft_.dflash2 = dflash2;
    const int layers = dflash2 ? Drafter::kDFlash2Layers : Drafter::kLayers;
    const auto draft_ring = dflash2 ? Drafter::kDFlash2Window + ubatch_ : ring;
    for (int l = 0; l < layers; ++l) {
      s->draft_.k[l] = state.data(layout.dk[l]);
      s->draft_.v[l] = state.data(layout.dv[l]);
      const bool window = dflash2 || Drafter::WindowLayer(l);
      s->draft_.cap[l] = window ? draft_ring : max_context_;
      if (!window) {
        s->regions_.push_back(state.region(layout.dk[l]));
        s->regions_.push_back(state.region(layout.dv[l]));
      }
    }
    s->draft_.f = state.data<float>(layout.df);
    if (const int rows = impl_->dsp->DeferredKvRows(max_context_, ring))
      s->draft_.deferred_kv = {
          .owner = impl_->dsp.get(), .stream = impl_->ds,
          .features = state.data<std::uint16_t>(layout.deferred_draft_kv),
          .capacity = rows};
    if (impl_->dsp->DeferredPrefillWindowRows(ring))
      s->draft_.deferred_prefill_window = {
          .owner = impl_->dsp.get(), .stream = impl_->s,
          .features = state.data<std::uint16_t>(layout.deferred_prefill_draft_window)};
    if (impl_->dsp->captures_loop_features()) {
      s->draft_.loop_features = state.data<float>(layout.dloop);
      if (Impl::DirectLoopFeatures())
        s->loop_banks_ = s->draft_.loop_features;
    }
    if (impl_->dsp->overlaps_loop_projection())
      s->draft_.loop_projection = state.data<float>(layout.dloop_projection);
  }
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Check(hipMemcpy(s->tbl_, host, sizeof host, hipMemcpyHostToDevice),
          "slot table");
  }
  Reset(*s);
  return s;
}

void Engine::Reset(Session& s) {
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Drafter::DiscardDeferredKv(s.draft_);
    for (auto& sl : s.slots_)
      Check(hipMemset(sl.conv, 0, kConvChannels * 3 * 4), "conv reset");
  }
  s.pos_ = 0;
  s.verify_rows_ = 0;
  s.verify_row0_ = 0;
  s.verify_gpu_keep_ = 0;
  s.InvalidatePackedKv();
  s.sparse_kv_generation_ = 0;
  for (auto& slot : s.slots_) {
    slot.prefill_far_v_end = 0;
    s.InvalidateKeySummaryFrom(slot, 0);
  }
  s.logits_.clear();
  s.logits_stale_ = false;
  s.draft_.valid = 0;
  s.draft_.first = 0;
  s.draft_.f_pos = static_cast<std::size_t>(-1);
  s.draft_.loop_pos = static_cast<std::size_t>(-1);
}

bool Engine::prefill_moe_live_dispatch() const {
  return impl_->ifcache_prefill_moe_live_dispatch;
}

bool Engine::shared_kv_summary() const {
  return impl_->shared_kv_summary;
}

int Engine::prefill_moe_p4_layer() const {
  return impl_->approx_prefill_moe_p4_gate_up ? impl_->prefill_moe_p4_layer : -1;
}

int Engine::prefill_moe_p4_down_layer() const {
  return impl_->approx_prefill_moe_p4_down ? impl_->prefill_moe_p4_layer : -1;
}

std::string Engine::prefill_kv_quality_key() const {
  const auto& i = *impl_;
  if (i.prefill_far_kv_subblock_boundary == 0 &&
      !i.has_prefill_sparse_visit_budget && !i.prefill_far_kv_multi_query &&
      i.prefill_far_kv_omit_mass == 0.f && i.prefill_far_v_drop == 0.f && i.prefill_far_v8_protected == 0)
    return {};
  std::string key = "v2:" + std::to_string(!i.prefill_far_kv_multi_query ? 0 :
                                         i.prefill_far_kv_multi_exceptions ? 2 : 1) + ':' +
      std::to_string(std::bit_cast<std::uint32_t>(i.prefill_far_kv_omit_mass)) + ':' +
      std::to_string(std::bit_cast<std::uint32_t>(i.prefill_far_v_drop)) + ':' +
      std::to_string(i.prefill_far_v8_protected) + ':' +
      std::to_string(i.prefill_far_v_drop_tile32);
  if (i.prefill_far_kv_subblock_boundary != 0)
    key += ":subblock:" + std::to_string(i.prefill_far_kv_subblock_boundary);
  if (i.has_prefill_sparse_visit_budget)
    for (int visit = 0; visit < fs::kDecodeSlotVisits; ++visit)
      if (weights_.config.global_layer[weights_.config.PhysOfVisit(visit)])
        key += ':' + std::to_string(i.prefill_sparse_visit_budget[visit]);
  return key;
}

bool Engine::batch_capable() const {
  return (sparse_decode_kv_budget() == 0 || sparse_verify_enabled()) &&
         impl_->BatchCapable();
}

int Engine::sparse_decode_kv_budget() const {
  return impl_->sparse_kv_budget;
}

bool Engine::sparse_decode_mandatory_enabled() const {
  return impl_->sparse_decode_mandatory;
}

bool Engine::sparse_verify_enabled() const {
  return impl_->sparse_verify;
}

bool Engine::e4m3_text_copy_enabled() const {
  return e4m3_text_copy_min_rows() != 0;
}

std::size_t Engine::e4m3_text_copy_min_rows() const {
  return static_cast<std::size_t>(impl_->e4m3_text_copy_min_rows);
}

std::size_t Engine::e4m3_pending_history_rows(const Session& s) const {
  const int bucket = Impl::BucketCtx(static_cast<int>(s.pos_));
  const auto chunk = static_cast<std::size_t>(Impl::FullAttentionSplitLength(bucket));
  const auto end = static_cast<std::size_t>(Impl::DenseKvEndSplit(bucket)) * chunk;
  return end - std::min(end, std::max(chunk, s.packed_verify_end_));
}

bool Engine::combined_dense_kv_enabled() const {
  return impl_->combined_dense_kv;
}

bool Engine::mxfp8_body_kv_enabled() const {
  return impl_->dense_mxfp8_text_body;
}

bool Engine::full_kv_e4m3_enabled() const {
  return impl_->full_kv_e4m3;
}

std::string_view Engine::int4_decode_head_tag() const {
  if (!impl_->approx_head_int4)
    return {};
  if (!impl_->int4_head_tag.empty())
    return impl_->int4_head_tag;
  return "int4-q8-round-v1";
}

std::string_view Engine::dense_decode_cache_tag() const {
  if (full_kv_e4m3_enabled())
    return "full-kv-e4m3-128-scale-v1";
  // 保存する K/V はFP16でも、近似の影響が後続層の状態とロジットに残る。
  if (combined_dense_kv_enabled())
    return "e4m3-text-copy-int8-qk-packed-v1";
  if (e4m3_text_copy_enabled())
    return "e4m3-text-copy-v1";
  switch (impl_->dense_kv_format) {
    case fs::DenseKvFormat::kE4m3Packed: return "e4m3-packed-v1";
    case fs::DenseKvFormat::kE4m3Key: return "e4m3-k-only-v1";
    case fs::DenseKvFormat::kE4m3Reference: return "e4m3-reference-v1";
    case fs::DenseKvFormat::kMxFp8: return impl_->dense_mxfp8_cache_tag;
    case fs::DenseKvFormat::kInt8Key: return "int8-qk-packed-v1";
    default: break;
  }
  if (impl_->approx_decode_dense_qk_int8)
    return "int8-qk-v1";
  return {};
}

std::string_view Engine::w3_decode_cache_tag() const {
  if (!impl_->decode_w3_attention_cache_tag.empty())
    return impl_->decode_w3_attention_cache_tag;
  return impl_->decode_w3_directory.empty() ? std::string_view{} : w3x::kCacheTag;
}

bool Engine::decode_q2_q8_experts() const {
  return impl_->decode_q2_q8_experts;
}

bool Engine::decode_q2_narrow_output() const {
  return impl_->decode_q2_narrow_output;
}

bool Engine::sparse_decode_only_with_verify() const {
  return impl_->sparse_decode_only_with_verify;
}

void Engine::DecodeBatch(std::span<Session* const> sessions,
                         std::span<const std::int32_t> tokens) {
  if (sessions.size() != tokens.size() || sessions.size() > kMaxDecodeBatch)
    throw std::runtime_error("inkling2: bad decode batch");
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    for (std::size_t j = 0; j < i; ++j)
      if (sessions[j] == &s)
        throw std::runtime_error("inkling2: duplicate session in decode batch");
    if (s.pos_ + 1 > max_context_)
      throw std::runtime_error("inkling2: context exhausted");
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
    s.BackRows(s.pos_, s.pos_ + 1);
  }
  if (sessions.size() >= 2 && batch_capable()) {
    std::vector<float>* outs[Impl::kMaxB];
    for (std::size_t i = 0; i < sessions.size(); ++i)
      outs[i] = &sessions[i]->logits_;
    impl_->DecodeN(sessions.data(), tokens.data(), outs,
                   static_cast<int>(sessions.size()));
    return;
  }
  for (std::size_t i = 0; i < sessions.size(); ++i)
    impl_->Decode(*sessions[i], tokens[i], &sessions[i]->logits_);
}

void Engine::DecodeBatchRows(std::span<Session* const> sessions,
                             std::span<const std::int32_t> tokens,
                             std::span<const bool> host,
                             std::span<const float>* rows, std::int32_t* argmax,
                             std::span<const LinearSample> linear,
                             std::int32_t* sampled, bool allow_sparse_kv,
                             bool allow_approx_body) {
  if (!batch_capable() || sessions.empty() ||
      sessions.size() != tokens.size() || host.size() != sessions.size() ||
      sessions.size() > kMaxDecodeBatch ||
      (!linear.empty() && linear.size() != sessions.size()))
    throw std::runtime_error("inkling2: bad decode batch");
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    for (std::size_t j = 0; j < i; ++j)
      if (sessions[j] == &s)
        throw std::runtime_error("inkling2: duplicate session in decode batch");
    if (s.pos_ + 1 > max_context_)
      throw std::runtime_error("inkling2: context exhausted");
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
    s.BackRows(s.pos_, s.pos_ + 1);
  }
  std::vector<float>* outs[Impl::kMaxB] = {};
  bool pinned[Impl::kMaxB] = {};
  for (std::size_t i = 0; i < sessions.size(); ++i)
    pinned[i] = host[i];
  impl_->DecodeN(sessions.data(), tokens.data(), outs,
                 static_cast<int>(sessions.size()), argmax, pinned, linear,
                 sampled, false, allow_sparse_kv, allow_approx_body);
  if (rows != nullptr)
    *rows = {impl_->h_rows, sessions.size() * weights_.config.n_vocab_text};
}

std::size_t Engine::VerifyRows(const Session& s) const {
  if (!batch_capable())
    return 1;
  const auto bucket = [](std::size_t pos) {
    std::size_t c = 2048;
    while (c < pos + 1)
      c *= 2;
    return c;
  };
  std::size_t n = 1;
  while (n < static_cast<std::size_t>(impl_->VerifyRowLimit()) &&
         s.pos_ + n < max_context_ &&
         (!sparse_verify_enabled() || sparse_decode_only_with_verify() ||
          s.pos_ >= static_cast<std::size_t>(impl_->sparse_kv_budget) ||
          s.pos_ + n < static_cast<std::size_t>(impl_->sparse_kv_budget)) &&
         bucket(s.pos_ + n) == bucket(s.pos_))
    ++n;
  return n;
}

void Engine::Verify(Session& s, std::span<const std::int32_t> tokens,
                    std::span<const float>* logits, std::int32_t* argmax,
                    std::span<const LinearSample> linear,
                    std::int32_t* sampled, bool allow_sparse_kv,
                    bool allow_e4m3_text_copy, bool allow_approx_body,
                    std::size_t* gpu_keep) {
  Session* sp = &s;
  const std::size_t n = tokens.size();
  VerifyBatch(std::span<Session* const>(&sp, 1),
              std::span<const std::size_t>(&n, 1), tokens, logits, argmax,
              linear, sampled, allow_sparse_kv, allow_e4m3_text_copy,
              allow_approx_body, gpu_keep);
}

void Engine::VerifyBatch(std::span<Session* const> sessions,
                         std::span<const std::size_t> counts,
                         std::span<const std::int32_t> tokens,
                         std::span<const float>* logits, std::int32_t* argmax,
                         std::span<const LinearSample> linear,
                         std::int32_t* sampled, bool allow_sparse_kv,
                         bool allow_e4m3_text_copy, bool allow_approx_body,
                         std::size_t* gpu_keep) {
  const std::lock_guard lock(mutex_);
  if (sparse_decode_kv_budget() != 0 &&
      (!sparse_verify_enabled() || sessions.size() != 1))
    throw std::runtime_error("inkling2: sparse decode K/V requires ordinary decoding");
  std::size_t total = 0;
  if (sessions.empty() || sessions.size() != counts.size())
    throw std::runtime_error("inkling2: bad verification batch");
  if (gpu_keep != nullptr && (sessions.size() != 1 || counts[0] < 2 ||
                              argmax == nullptr || logits != nullptr ||
                              !linear.empty() || sampled != nullptr))
    throw std::runtime_error("inkling2: GPU greedy commit requires a single greedy block");
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    if (sessions[g]->verify_gpu_keep_ != 0)
      throw std::runtime_error("inkling2: previous GPU prefix must be committed first");
    for (std::size_t h = 0; h < g; ++h)
      if (sessions[h] == sessions[g])
        throw std::runtime_error(
            "inkling2: duplicate session in verification batch");
    if (counts[g] == 0 || counts[g] > VerifyRows(*sessions[g]))
      throw std::runtime_error("inkling2: bad verification width");
    total += counts[g];
  }
  if (total != tokens.size() ||
      total > (sessions.size() == 1 ? kMaxVerifyRows : kMaxBatchVerifyRows) ||
      (!linear.empty() && linear.size() != total))
    throw std::runtime_error("inkling2: bad verification width");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  int cnt[kMaxVerifyRows] = {};
  std::size_t row0 = 0;
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + counts[g]);
    s.BackRows(s.pos_, s.pos_ + counts[g]);
    cnt[g] = static_cast<int>(counts[g]);
    s.verify_rows_ = counts[g];
    s.verify_row0_ = row0;
    row0 += counts[g];
  }
  impl_->VerifyN(sessions.data(), cnt, static_cast<int>(sessions.size()),
                 tokens.data(), logits, argmax, linear, sampled, allow_sparse_kv,
                 allow_e4m3_text_copy, allow_approx_body, gpu_keep);
  if (gpu_keep != nullptr)
    sessions[0]->verify_gpu_keep_ = *gpu_keep;
}

void Engine::ReadVerifyRows(std::size_t first, std::size_t count,
                            std::span<const float>* out) {
  const std::lock_guard lock(mutex_);
  const std::size_t V = weights_.config.n_vocab_text;
  const auto limit = static_cast<std::size_t>(impl_->VerifyRowLimit());
  if (count == 0 || first > limit || count > limit - first)
    throw std::runtime_error("inkling2: bad verify row read");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Check(hipMemcpyAsync(impl_->h_rows + first * V, impl_->logits_d + first * V,
                       count * V * sizeof(float), hipMemcpyDeviceToHost,
                       impl_->ds),
        "verify row read");
  Check(hipStreamSynchronize(impl_->ds), "verify row read");
  *out = {impl_->h_rows + first * V, count * V};
}

void Engine::CommitVerify(Session& s, std::size_t keep,
                          std::span<const float> logits,
                          std::size_t trusted_copy_ahead) {
  Session* sp = &s;
  CommitVerifyBatch(std::span<Session* const>(&sp, 1),
                    std::span<const std::size_t>(&keep, 1),
                    std::span<const std::span<const float>>(&logits, 1),
                    trusted_copy_ahead);
}

void Engine::CommitVerifyBatch(std::span<Session* const> sessions,
                               std::span<const std::size_t> keeps,
                               std::span<const std::span<const float>> logits,
                               std::size_t trusted_copy_ahead) {
  const std::lock_guard lock(mutex_);
  const std::size_t V = weights_.config.n_vocab_text;
  if (sessions.size() != keeps.size() || sessions.size() != logits.size() ||
      sessions.size() > kStandardVerifyRows ||
      (trusted_copy_ahead != 0 && sessions.size() != 1))
    throw std::runtime_error("inkling2: bad verification commit");
  int keep_i[kStandardVerifyRows], row0_i[kStandardVerifyRows];
  fs::CommitLogitRow fused_logits{};
  const bool gpu_committed = sessions.size() == 1 && sessions[0]->verify_gpu_keep_ != 0;
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    const std::size_t keep = keeps[g];
    if (keep == 0 || keep > s.verify_rows_ ||
        (s.verify_gpu_keep_ != 0 &&
         (!gpu_committed || keep != s.verify_gpu_keep_ || !logits[g].empty())) ||
        (!logits[g].empty() && logits[g].size() < keep * V))
      throw std::runtime_error("inkling2: bad verification commit");
    for (std::size_t h = 0; h < g; ++h)
      if (sessions[h] == &s)
        throw std::runtime_error("inkling2: bad verification commit");
  }
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    const std::size_t keep = keeps[g];
    const auto& lg = logits[g];
    if (gpu_committed) {
      s.logits_stale_ = true;
    } else if (lg.empty()) {
      const float* source = impl_->logits_d + (s.verify_row0_ + keep - 1) * V;
      if (impl_->ifcache_verify_narrow_commit && sessions.size() == 1 &&
          s.verify_rows_ >= 2 && s.verify_rows_ <= kNarrowAttentionMaxRows) {
        fused_logits = {source, s.dlogits_, static_cast<int>(V)};
      } else {
        Check(hipMemcpyAsync(s.dlogits_, source, V * sizeof(float),
                             hipMemcpyDeviceToDevice, impl_->ds),
              "logits copy");
      }
      s.logits_stale_ = true;
    } else {
      s.logits_stale_ = false;
      s.logits_.assign(lg.begin() + static_cast<std::ptrdiff_t>((keep - 1) * V),
                       lg.begin() + static_cast<std::ptrdiff_t>(keep * V));
    }
    keep_i[g] = static_cast<int>(keep);
    row0_i[g] = static_cast<int>(s.verify_row0_);
  }
  impl_->CommitVerify(sessions.data(), keep_i, row0_i,
                      static_cast<int>(sessions.size()),
                      fused_logits.source ? &fused_logits : nullptr,
                      trusted_copy_ahead, gpu_committed);
  for (auto* s : sessions) {
    s->verify_rows_ = 0;
    s->verify_row0_ = 0;
    s->verify_gpu_keep_ = 0;
  }
}

bool Engine::AttachDrafter(const std::string& path, std::string* error) {
  const std::lock_guard lock(mutex_);
  Impl& I = *impl_;
  if (I.sparse_kv_budget != 0 && !sparse_verify_enabled()) {
    if (error)
      *error = "sparse decode K/V requires DSpark to be disabled";
    return false;
  }
  if (I.dsp && I.dsp->defers_kv()) {
    if (error)
      *error = "create a new engine before replacing DSpark with deferred K/V";
    return false;
  }
  const auto& w = weights_;
  if (static_cast<int>(w.token_embd.type) != kk::kTQ8_0 || !I.head_fast) {
    if (error)
      *error = "DSpark needs the Q8_0 token embedding and LM head";
    return false;
  }
  Drafter::Target t{};
  t.token_embd = I.D(w.token_embd);
  t.token_embd_norm = I.DF(w.token_embd_norm);
  t.output = I.D(w.output);
  t.vocab = static_cast<int>(w.config.n_vocab_text);
  t.eps = w.config.rms_eps;
  t.softcap = w.config.logit_softcap;
  const char* loop_head_path = std::getenv("GUFO_INKLING2_LOOP_HEAD");
  if (loop_head_path != nullptr && *loop_head_path != '\0') {
    const std::string model_identity = core::GgufIdentityHex(*reader_);
    if (model_identity.size() != 64)
      throw std::runtime_error("inkling2: invalid GGUF identity digest length");
    for (std::size_t i = 0; i < t.model_hash.size(); ++i) {
      const auto parse_hex = [](char c) -> std::uint8_t {
        if (c >= '0' && c <= '9')
          return static_cast<std::uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f')
          return static_cast<std::uint8_t>(c - 'a' + 10);
        throw std::runtime_error("inkling2: invalid GGUF identity digest");
      };
      t.model_hash[i] = static_cast<std::uint8_t>(
          (parse_hex(model_identity[i * 2]) << 4) |
          parse_hex(model_identity[i * 2 + 1]));
    }
  }
  const char* dflash2_path = ConfiguredDFlash2WeightPath();
  auto d = Drafter::Open(dflash2_path ? dflash2_path : path, t, error,
                         dflash2_path != nullptr);
  if (!d)
    return false;
  if (d->captures_loop_features() &&
      (w.config.core_start != 6 || w.config.core_end != 18 ||
       w.config.n_passes != 3)) {
    if (error)
      *error = "loop-head capture requires core visits 17, 29, 41 "
               "(core range [6,18), three passes)";
    return false;
  }
  if (d->captures_loop_features()) {
    const std::vector<int> visits = CorePassEndVisits(
        static_cast<int>(w.config.core_start),
        static_cast<int>(w.config.core_end),
        static_cast<int>(w.config.n_passes));
    std::copy(visits.begin(), visits.end(), I.loop_head_visits.begin());
  }
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    if (I.p_feat == nullptr)
      I.p_feat =
          I.NewBuf(static_cast<std::size_t>(ubatch_) * Drafter::kFeatureFloats);
    if (I.cp_draft_f == nullptr)
      I.cp_draft_f = I.NewBuf(kMaxPassCheckpoints * kEmbd);
    if (d->captures_loop_features() && I.d_loop_feat == nullptr) {
      I.d_loop_feat = I.NewBuf(Impl::kMaxB * Drafter::kLoopFeatureFloats);
    }
    if (d->overlaps_loop_projection() && I.d_loop_projection == nullptr)
      I.d_loop_projection = I.NewBuf(Impl::kMaxB * kLoopHeadRank);
  }
  // the decode graphs gain the feature copies: capture them again
  I.DropGraphs();
  I.dsp = std::move(d);
  weight_bytes_ += I.dsp->weight_bytes();
  if (dflash2_path)
    std::fprintf(stderr, "inkling2: DFlash2 loaded, %zu weight bytes\n", I.dsp->weight_bytes());
  return true;
}

bool Engine::has_drafter() const {
  return impl_->dsp != nullptr;
}

bool Engine::has_dflash2() const {
  return impl_->dsp && impl_->dsp->is_dflash2();
}

bool Engine::has_loop_head() const {
  return impl_->dsp && impl_->dsp->has_loop_head();
}

bool Engine::has_calibrated_loop_head() const {
  return impl_->dsp && impl_->dsp->has_calibrated_loop_head();
}

bool Engine::DraftReady(const Session& s) const {
  return impl_->dsp != nullptr && Drafter::Ready(s.draft_, s.pos_);
}

int Engine::Propose(Session& s, std::int32_t anchor, int n, std::int32_t* out,
                    float* confidence, const Drafter::More& more,
                    const Drafter::Coupled* coupled, Drafter::ProposalInfo* info) {
  const std::lock_guard lock(mutex_);
  if (!DraftReady(s))
    throw std::runtime_error("inkling2: no draft context at this position");
  if (anchor < 0 ||
      static_cast<std::uint32_t>(anchor) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  return impl_->dsp->Propose(impl_->ds, s.draft_, anchor, s.pos_, n, out,
                             confidence, more, coupled, info);
}

void Engine::ExportLoopHeadInput(Session& s, std::int32_t anchor,
                                 std::span<float> output) {
  if (impl_->dsp == nullptr)
    throw std::runtime_error(
        "inkling2: loop-head trace needs DSpark; attach the draft model first");
  if (output.size() != kLoopHeadInputWidth)
    throw std::invalid_argument(
        "inkling2: loop-head input has the wrong size; provide 9216 floats");
  if (anchor < 0 ||
      static_cast<std::uint32_t>(anchor) >= weights_.config.n_vocab_text)
    throw std::invalid_argument("inkling2: loop-head anchor is out of range");
  const std::lock_guard lock(mutex_);
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  impl_->dsp->ExportLoopHeadInput(impl_->ds, s.draft_, anchor, output);
}

void Engine::ExportLoopHeadVocab(std::span<std::int32_t> output) const {
  if (impl_->dsp == nullptr)
    throw std::runtime_error(
        "inkling2: loop-head trace needs DSpark; attach the draft model first");
  impl_->dsp->ExportLoopHeadVocab(output);
}

void Engine::ProposeBatch(std::span<ProposeRequest> requests) {
  const std::lock_guard lock(mutex_);
  if (requests.size() > static_cast<std::size_t>(Drafter::kMaxSessions))
    throw std::runtime_error("inkling2: proposal batch too large");
  std::array<Drafter::Request, Drafter::kMaxSessions> r{};
  for (std::size_t g = 0; g < requests.size(); ++g) {
    ProposeRequest& q = requests[g];
    if (!DraftReady(*q.session))
      throw std::runtime_error("inkling2: no draft context at this position");
    if (q.anchor < 0 ||
        static_cast<std::uint32_t>(q.anchor) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
    for (std::size_t h = 0; h < g; ++h)
      if (requests[h].session == q.session)
        throw std::runtime_error("inkling2: duplicate session in proposals");
    r[g] = {.st = &q.session->draft_,
            .anchor = q.anchor,
            .pos = q.session->pos_,
            .n = q.n,
            .out = q.out,
            .confidence = q.confidence,
            .more = q.more ? &q.more : nullptr,
            .coupled = q.coupled};
  }
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  impl_->dsp->ProposeBatch(
      impl_->ds, std::span<Drafter::Request>(r.data(), requests.size()));
  for (std::size_t g = 0; g < requests.size(); ++g)
    requests[g].done = r[g].done;
}

void Engine::Step(Session& s, std::int32_t token, std::int32_t* argmax,
                  bool allow_sparse_kv, bool allow_approx_body) {
  const std::lock_guard lock(mutex_);
  if (s.pos_ + 1 > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (token < 0 ||
      static_cast<std::uint32_t>(token) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr)
    s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
  s.BackRows(s.pos_, s.pos_ + 1);
  Session* sp = &s;
  std::vector<float>* none = nullptr;
  impl_->DecodeN(&sp, &token, &none, 1, argmax, nullptr, {}, nullptr, false,
                 allow_sparse_kv, allow_approx_body);
}

std::int32_t Engine::StepArgmaxOnly(Session& s, std::int32_t token) {
  const std::lock_guard lock(mutex_);
  if (s.pos_ + 1 > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (token < 0 ||
      static_cast<std::uint32_t>(token) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr)
    s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
  s.BackRows(s.pos_, s.pos_ + 1);
  Session* session = &s;
  std::int32_t argmax = -1;
  impl_->DecodeN(&session, &token, nullptr, 1, &argmax, nullptr, {}, nullptr,
                 true);
  return argmax;
}

void Engine::Decode(Session& s, std::int32_t token) {
  Decode(s, token, true);
}

void Engine::Decode(Session& s, std::int32_t token, bool allow_sparse_kv,
                    bool allow_approx_body) {
  const std::lock_guard lock(mutex_);
  if (s.pos_ + 1 > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  if (token < 0 ||
      static_cast<std::uint32_t>(token) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr)
    s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
  s.BackRows(s.pos_, s.pos_ + 1);
  impl_->Decode(s, token, &s.logits_, allow_sparse_kv, allow_approx_body);
}

void Engine::Synchronize() {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Check(hipStreamSynchronize(impl_->s), "synchronize");
}

bool Engine::CanCaptureInPass(std::size_t offset, std::size_t consumed,
                              std::size_t boundary) const {
  if (consumed == 0 || boundary <= offset || boundary >= offset + consumed)
    return false;
  const auto layout = PrefillPassLayout::Plan(offset, consumed, ubatch_,
                                              prefill_tail_rebalance_);
  const std::size_t u_end = offset + layout.ChunkEnd(boundary - offset - 1);
  if (boundary == u_end)
    return true;
  // Every sliding-window ring holds `ring_rows()` rows; rows needed at
  // `boundary` start at `FirstChunkRow` (256-row chunks covering 1024 window
  // rows). They stay intact at `u_end` iff `u_end - first_chunk <= ring_rows`.
  constexpr std::size_t kWin = 1024, kChunk = 256;
  const std::size_t first_chunk =
      boundary <= kWin ? 0 : ((boundary - kWin) / kChunk) * kChunk;
  return u_end - first_chunk <= ring_rows();
}

std::size_t Engine::PrefillCheckpointScratchBytes() const {
  return static_cast<std::size_t>(48) * kConvChannels * 3 * sizeof(float) +
         (has_drafter() ? static_cast<std::size_t>(kEmbd) * sizeof(float) : 0);
}

void Engine::Forward(Session& s, std::span<const std::int32_t> tokens,
                     const LogitsSink& sink, const PrefillYield* yield,
                     std::span<const InputRows> rows,
                     std::span<const std::size_t> checkpoints,
                     const PrefillCheckpointConsumer& on_checkpoint) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2: context exhausted");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  const auto layout = PrefillPassLayout::Plan(s.pos_, tokens.size(), ubatch_,
                                              prefill_tail_rebalance_);
  if (!checkpoints.empty()) {
    if (!on_checkpoint || checkpoints.size() > kMaxPassCheckpoints)
      throw std::invalid_argument("inkling2: invalid in-pass checkpoints");
    const std::size_t start_pos = s.pos_;
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
      if ((i > 0 && checkpoints[i] <= checkpoints[i - 1]) ||
          !CanCaptureInPass(start_pos, tokens.size(), checkpoints[i]))
        throw std::invalid_argument("inkling2: unsupported in-pass boundary");
    }
  }
  Impl::YieldRun run;
  Impl::YieldRun* yr = nullptr;
  if (yield != nullptr &&
      ((yield->groups >= 2 && yield->yield) || yield->cancelled)) {
    run.spec = yield;
    run.lock = &lock;
    run.total = layout.ChunkCount() * 48;
    yr = &run;
  }
  for (const auto& r : rows)
    if (r.device == nullptr || r.first + r.count > tokens.size())
      throw std::runtime_error("inkling2: input rows outside the batch");
  const bool skip_draft_window =
      impl_->dsp && impl_->dsp->skips_prefill_window_kv() && s.pos_ == 0 &&
      yr == nullptr && !sink && !tap_ && rows.empty() && checkpoints.empty() &&
      s.hooks_ == nullptr &&
      tokens.size() > std::min(s.draft_.cap[0], s.draft_.cap[2]);
  constexpr auto draft_segment = Drafter::kPrefillWindowSegmentRows;
  const bool defer_draft_window =
      s.draft_.deferred_prefill_window.owner != nullptr &&
      layout.tail_start == layout.rows && !tokens.empty() &&
      tokens.size() % draft_segment == 0 && ubatch_ % draft_segment == 0 &&
      !skip_draft_window && !sink && !tap_ && rows.empty() && checkpoints.empty();
  // 検証からの書き込みを先に反映し、継続可能ならprefill側の保留列は維持する。
  if (s.draft_.deferred_kv.owner != nullptr ||
      (!defer_draft_window && s.draft_.deferred_prefill_window.count != 0)) {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Drafter::FinishDeferredKv(s.draft_, !defer_draft_window);
  }
  struct RowsScope {  // the yield callback may run other sessions: rows belong
                      // to this call only
    Impl* i;
    std::span<const InputRows> saved;
    std::vector<Impl::UbatchCheckpoint>* saved_cps;
    ~RowsScope() {
      i->input_rows = saved;
      i->ubatch_cps = saved_cps;
    }
  } rows_scope{impl_.get(), impl_->input_rows, impl_->ubatch_cps};
  impl_->input_rows = rows;
  // 途中状態を公開できない経路なので、異常終了時は冷状態へ戻して再試行可能にする。
  struct ResetUnpublishedDraftOnError {
    Engine& engine;
    Session& session;
    hipStream_t main, side;
    bool armed;
    ~ResetUnpublishedDraftOnError() {
      if (!armed)
        return;
      (void)hipStreamSynchronize(main);
      (void)hipStreamSynchronize(side);
      try {
        engine.Reset(session);
      } catch (const std::exception& failure) {
        std::fprintf(stderr, "inkling2: failed to reset incomplete prefill: %s\n",
                     failure.what());
      }
    }
  } draft_guard{*this, s, impl_->s, impl_->ps,
                skip_draft_window || defer_draft_window};
  const std::size_t draft_observation_end = skip_draft_window ? tokens.size() : 0;
  if (layout.tail_start != layout.rows)
    std::fprintf(stderr, "inkling2: prefill-tail-rebalance rows=%zu+%zu\n",
                 ubatch_ - PrefillPassLayout::kLongRows,
                 layout.rows - layout.tail_start);
  // 転置中はキャッシュや外部コールバックに行優先の V を公開しない。
  const bool compact_v = !impl_->full_kv_e4m3 && impl_->ifcache_prefill_far_v_compact &&
                         s.pos_ == 0 && tokens.size() > ubatch_ &&
                         yr == nullptr && !sink && !tap_ && rows.empty() &&
                         checkpoints.empty() && s.hooks_ == nullptr;
  std::array<int, 48> compact_prefix{};
  if (compact_v)
    impl_->compact_v_prefix = &compact_prefix;
  const auto restore_compact_v = [&] {
    impl_->compact_v_prefix = nullptr;
    for (std::size_t slot = 0; slot < compact_prefix.size(); ++slot) {
      if (compact_prefix[slot] == 0)
        continue;
      fs::TransposePrefillFarV(impl_->s, s.slots_[slot].v, 0,
                              compact_prefix[slot], false);
      compact_prefix[slot] = 0;
    }
  };
  struct RestoreCompactVOnError {
    const decltype(restore_compact_v)& restore;
    hipStream_t stream;
    bool armed;
    ~RestoreCompactVOnError() {
      if (!armed)
        return;
      try {
        restore();
        Check(hipStreamSynchronize(stream), "restore compact prefill V");
      } catch (const std::exception& failure) {
        std::fprintf(stderr, "inkling2: failed to restore compact prefill V: %s\n",
                     failure.what());
      }
    }
  } compact_guard{restore_compact_v, impl_->s, compact_v};
  std::size_t done = 0;
  std::size_t next_cp = 0;
  while (done < tokens.size()) {
    const std::size_t n = layout.ChunkEnd(done) - done;
    if (compact_v && n < PrefillPassLayout::kLongRows)
      restore_compact_v();
    const std::size_t u_start = s.pos_;
    const std::size_t u_end = u_start + n;
    std::vector<Impl::UbatchCheckpoint> u_cps;
    std::size_t n_interior = 0;
    while (next_cp < checkpoints.size() && checkpoints[next_cp] <= u_end) {
      const std::size_t pos = checkpoints[next_cp];
      Impl::UbatchCheckpoint item{};
      item.index = next_cp;
      item.position = pos;
      item.local_t = static_cast<int>(pos - u_start);
      u_cps.push_back(std::move(item));
      if (pos < u_end)
        ++n_interior;
      ++next_cp;
    }
    struct CpDevScope {  // the interior checkpoints' device state
      Impl* impl = nullptr;
      bool shared = false;  // impl's preallocated state, else owned below
      float* conv = nullptr;
      float* draft_f = nullptr;
      ~CpDevScope() {
        if (shared) {
          impl->cp_busy = false;
        } else if (conv != nullptr || draft_f != nullptr) {
          const std::shared_lock<std::shared_mutex> gate(CaptureGate());
          if (conv != nullptr)
            (void)hipFree(conv);
          if (draft_f != nullptr)
            (void)hipFree(draft_f);
        }
      }
    } cp_dev{.impl = impl_.get()};
    constexpr std::size_t kConvFloats = Impl::kCpConvFloats;
    if (n_interior > 0) {
      float* conv = impl_->cp_conv;
      float* draft_f = impl_->dsp ? impl_->cp_draft_f : nullptr;
      if (impl_->cp_busy) {  // a prefill inside another's yield
        const std::shared_lock<std::shared_mutex> gate(CaptureGate());
        Check(hipMalloc(reinterpret_cast<void**>(&cp_dev.conv),
                        n_interior * kConvFloats * sizeof(float)),
              "cp conv alloc");
        if (impl_->dsp)
          Check(hipMalloc(reinterpret_cast<void**>(&cp_dev.draft_f),
                          n_interior * kEmbd * sizeof(float)),
                "cp draft_f alloc");
        conv = cp_dev.conv;
        draft_f = cp_dev.draft_f;
      } else {
        impl_->cp_busy = true;
        cp_dev.shared = true;
      }
      std::size_t slot = 0;
      for (auto& cp : u_cps) {
        if (cp.position < u_end) {
          cp.conv = conv + slot * kConvFloats;
          if (draft_f != nullptr)
            cp.draft_f = draft_f + slot * kEmbd;
          ++slot;
        }
      }
    }
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + n);
    s.BackRows(s.pos_, s.pos_ + n);
    // Record drafter first position after gap-restart check for this ubatch.
    const std::size_t draft_first =
        impl_->dsp ? ((u_start > s.draft_.valid || u_start < s.draft_.first)
                          ? u_start
                          : s.draft_.first)
                   : 0;
    impl_->ubatch_cps = u_cps.empty() ? nullptr : &u_cps;
    impl_->Ubatch(s, tokens.subspan(done, n), static_cast<int>(done),
                  done + n == tokens.size(), sink, yr, draft_observation_end,
                  defer_draft_window);
    impl_->ubatch_cps = nullptr;
    done += n;
    if (!u_cps.empty()) {
      Check(hipStreamSynchronize(impl_->s), "checkpoint sync");
      for (const auto& cp : u_cps) {
        PrefillCheckpoint pub{};
        pub.position = cp.position;
        pub.valid_end = u_end;
        pub.conv = cp.conv;
        pub.logits = cp.logits;
        pub.draft_f = cp.draft_f;
        if (impl_->dsp) {
          pub.draft_first = draft_first;
          pub.draft_valid = cp.position;
          pub.draft_f_pos = cp.position - 1;
        }
        on_checkpoint(cp.index, pub);
      }
    }
    if (yr != nullptr && done < tokens.size())
      impl_->MaybeYield(yr, false);  // between ubatches
  }
  if (compact_v) {
    restore_compact_v();
    compact_guard.armed = false;
  }
  Check(hipStreamSynchronize(impl_->s), "forward sync");
  draft_guard.armed = false;
}

}  // namespace gufo::models::inkling2
