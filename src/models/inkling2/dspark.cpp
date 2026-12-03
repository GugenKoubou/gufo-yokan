#include "src/models/inkling2/dspark.hpp"
#include "src/models/inkling2/dflash2.hpp"
#include "src/models/inkling2/loop_head.hpp"
#include "src/models/inkling2/cache_option.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <stdexcept>
#include <string_view>

#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/dense_w3.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace fs = fast;
namespace kk = hip;
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark: ") + what + ": " +
                             hipGetErrorString(e));
}

// A full-history layer keeps every pending row. An overwritten ring row has
// no reader, including snapshots once their row range is chosen.
constexpr std::size_t FirstDeferredKvRow(std::size_t first, std::size_t end,
                                         std::size_t capacity, bool window) {
  return window && end > capacity ? std::max(first, end - capacity) : first;
}

static_assert(FirstDeferredKvRow(7, 30, 16, false) == 7);
static_assert(FirstDeferredKvRow(7, 23, 16, true) == 7);
static_assert(FirstDeferredKvRow(7, 24, 16, true) == 8);
static_assert(FirstDeferredKvRow(45, 50, 16, true) == 45);
static_assert([] {
  Drafter::State::DeferredKv pending{.first = 12, .rows = 9};
  pending.Truncate(15);
  if (pending.rows != 3) return false;
  pending.Truncate(12);
  return pending.rows == 0;
}());

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int kE = dsp::kEmbd;
constexpr int kFfn = dsp::kFf;
enum W3WeightOption : std::uint8_t {
  kW3Head = 1,
  kW3Down = 2,
  kW3GateUp = 4,
  kW3Markov = 8,
  kW3MarkovJoint = 16,
};
static_assert(Drafter::kLoopFeatureFloats == kLoopHeadFeatureWidth);
static_assert(kE == kLoopHeadAnchorWidth);

}  // namespace

std::uint8_t dsp::W3OptionMask() {
  constexpr std::array options{
      std::pair{"GUFO_INKLING2_APPROX_DSPARK_W3_HEAD", kW3Head},
      std::pair{"GUFO_INKLING2_APPROX_DSPARK_W3_FFN_DOWN", kW3Down},
      std::pair{"GUFO_INKLING2_APPROX_DSPARK_W3_FFN_GATE_UP", kW3GateUp},
      std::pair{"GUFO_INKLING2_APPROX_DSPARK_W3_MARKOV", kW3Markov},
      std::pair{"GUFO_INKLING2_APPROX_DSPARK_W3_MARKOV_JOINT", kW3MarkovJoint},
  };
  std::uint8_t mask = 0;
  for (const auto& [name, bit] : options)
    if (IsCacheOptionEnabled(name, false))
      mask |= bit;
  return mask;
}

struct Drafter::Impl {
  std::unique_ptr<DFlash2> dflash2;
  std::unique_ptr<GgufReader> reader;
  Target target{};
  std::vector<void*> allocs;
  float theta = 1e6f, eps = 1e-6f;
  std::uint8_t w3_options = 0;

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *k_ctx_norm, *ctx_norm;
    const void *wq, *wk, *wv, *wo, *wg, *wu, *wd, *wk_ctx, *wv_ctx;
  };
  std::array<Layer, 3> layer{};
  const float *mask = nullptr, *out_norm = nullptr, *markov_norm = nullptr,
              *bj = nullptr;
  const uint16_t *w1 = nullptr, *wj = nullptr;
  const void* wj_packed = nullptr;
  float alpha[4][4]{};

  // scratch
  float *x, *h, *q, *k, *v, *y, *g, *u, *logits, *state, *joint, *ws, *wsa,
      *mix, *d_conf;
  // Low-rank Markov correction of the proposal head: pt = (W_U W_o)^T
  // [256][head_rows] int8またはW3、cb = W_U b_o、base = W_U h_i。
  void* pt = nullptr;  // 一語彙行に対しスケールは1個
  float* ps = nullptr;
  float *cb = nullptr, *base = nullptr;
  // Proposal head: the target LM head's rows of the head_rows tokens with the
  // largest markov_w1 norms (the Loom package's choice), as a Q8_0 copy.
  static constexpr int kDefaultHeadRows = 65536;
  static constexpr int kReducedHeadRows = 32768;
  int head_rows = kReducedHeadRows;
  void* head = nullptr;
  int* head_ids = nullptr;
  std::vector<int> head_ids_host;
  bool loop_head_enabled = false;
  int loop_horizon_cap = 0;  // 0: 元の7位置を計算する
  bool loop_head_trace_enabled = false;
  std::uint16_t* loop_input_weights = nullptr;
  std::uint16_t* loop_input_bias = nullptr;
  std::uint16_t* loop_horizon_weights = nullptr;
  std::uint16_t* loop_horizon_bias = nullptr;
  std::uint8_t* loop_output_weights = nullptr;
  std::uint16_t* loop_output_bias = nullptr;
  int* loop_ids = nullptr;
  float* loop_input = nullptr;
  int* loop_packed_readback = nullptr;
  int* loop_batch_results = nullptr;
  bool incremental_confidence = false;
  bool packed_inputs = false;
  bool packed_results = false;
  bool short_final_rows = false;
  bool direct_markov = false;
  bool overlap_loop = false;
  struct HotVocab {
    int rows = 0;
    float threshold = 0.f;
    int* ids = nullptr;
    char* head = nullptr;
    void* pt = nullptr;
    float *ps = nullptr, *cb = nullptr;
  } hot;
  float *loop_hidden = nullptr, *loop_horizons = nullptr, *loop_logits = nullptr;
  dsp::LoopHeadPartial* loop_partials = nullptr;
  std::array<float, kLoopHeadHorizons> loop_threshold_host{};
  _Float16 *h16, *o16, *a16, *mix16;
  void* qa = nullptr;
  float* qs = nullptr;
  float* ikv;  // injection K | V [n][2048]
  int *d_anchor, *d_pos, *d_prev, *d_tokens;
  int* d_packed_tokens = nullptr;
  static constexpr int kResultStride = 2 * dsp::kBlock;
  // オン時は選択カーネルが各セッションの[候補|確信度]へ直接書く。
  int* ResultTokens(int session, bool packed) const {
    return packed ? d_packed_tokens + session * kResultStride : d_tokens + session * dsp::kBlock;
  }
  float* ResultConfidence(int session, bool packed) const {
    return packed ? reinterpret_cast<float*>(ResultTokens(session, true) + dsp::kBlock)
                          : d_conf + session * dsp::kBlock;
  }
  // pinned host staging: [anchor, pos] in, [tokens 8 | confidences 8] out
  int* h_in = nullptr;
  float* h_out = nullptr;
  // work items of n = 1 .. 8 rows (one item each) for injections
  int* small_items = nullptr;
  static constexpr int kBasePresetRows = 8;
  static constexpr int kWidePresetRows = 64;
  static constexpr int kCommitTileRows = 32;
  int preset_rows = kBasePresetRows;
  bool commit_tile32 = false;
  bool commit_batch_projections = false;
  bool commit_adaptive = false;
  bool defer_kv = false;
  bool profile_deferred_kv = false;
  bool prefill_window_live_kv = false;
  bool defer_prefill_window = false;
  bool profile_prefill_window = false;
  int* prefill_item_counts = nullptr;
  int* deferred_prefill_items = nullptr;
  float* deferred_prefill_ikv = nullptr;
  std::size_t adaptive_eager_tile32 = 0;
  std::size_t adaptive_eager_batched = 0;
  std::size_t adaptive_deferred_commits = 0;
  std::size_t adaptive_skipped_ring_rows = 0;
  int *it_n, *it_e, *it_s, *it_c;  // GEMM work items (n rows)
  int* blk_items;                  // the 8-row block: one item
  static constexpr int kMaxInject = kPrefillWindowSegmentRows;
  static constexpr int kDeferredTile = 64;
  static constexpr int kDeferredItems = kMaxInject / kDeferredTile;
  static constexpr int kDeferredPrefillTile = 128;
  static constexpr int kDeferredPrefillItems = kMaxInject / kDeferredPrefillTile;
  float* deferred_ikv = nullptr;
  int* deferred_counts = nullptr;
  int* deferred_starts = nullptr;
  int* deferred_experts = nullptr;
  // Snapshot callbacks can enter without the engine mutex. Enqueue each
  // projection and store together on the same decode stream and own scratch.
  std::mutex deferred_enqueue;

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  void ReleaseWeight(const void* weight) {
    const auto it = std::find(allocs.begin(), allocs.end(), weight);
    if (it == allocs.end())
      throw std::logic_error("inkling2 dspark: packed weight is not owned");
    Check(hipFree(*it), "release replaced weights");
    allocs.erase(it);
  }
  /// Streams the drafter's weights to the device without faulting the
  /// mapping (see DeviceWeights::Upload in engine.cpp).
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  ~Impl() {
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);  // queued copies target `allocs`
    }
    for (void* p : allocs)
      (void)hipFree(p);
    if (h_in)
      (void)hipHostFree(h_in);
    if (h_out)
      (void)hipHostFree(h_out);
  }

  const GgufTensorInfo& Need(std::string_view name, GgmlType type,
                             std::uint64_t elements) const {
    const GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if (t->type != type || t->ElementCount() != elements)
      throw std::runtime_error("unexpected tensor " + std::string(name));
    return *t;
  }
  const void* Upload(const GgufTensorInfo& t, std::size_t* total) {
    void* p = Alloc<char>(t.size_bytes);
    std::string error;
    if (!upload)
      upload =
          ::gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), &error);
    if (!upload || !upload->CopyMapped(t.data, t.size_bytes, p, &error))
      throw std::runtime_error("weight upload: " + error);
    *total += t.size_bytes;
    return p;
  }
  const float* F32(std::string_view n, std::uint64_t e, std::size_t* tot) {
    return static_cast<const float*>(Upload(Need(n, GgmlType::kF32, e), tot));
  }
  const void* Q8(std::string_view n, std::uint64_t e, std::size_t* tot) {
    return Upload(Need(n, GgmlType::kQ8_0, e), tot);
  }
  const uint16_t* BF16(std::string_view n, std::uint64_t e, std::size_t* tot) {
    return static_cast<const uint16_t*>(
        Upload(Need(n, GgmlType::kBF16, e), tot));
  }

  fs::GemmItems Items(int* n_items, int* e, int* s, int* c, int rows,
                      int tile = 64) {
    fs::GemmItems it{};
    it.nitems = n_items;
    it.item_e = e;
    it.item_start = s;
    it.item_n = c;
    it.max_items = (rows + tile - 1) / tile;
    it.tile = tile;
    return it;
  }
  void Gemm(hipStream_t s, const void* w, int m, int k, const void* a,
            float* out, const fs::GemmItems& it) {
    fs::GemmDense(s, w, m, k, a, out, it);
  }
};

std::unique_ptr<Drafter> Drafter::Open(const std::string& path,
                                       const Target& target,
                                       std::string* error, bool dflash2) {
  std::unique_ptr<Drafter> d(new Drafter());
  try {
    auto impl = std::make_unique<Impl>();
    impl->w3_options = dsp::W3OptionMask();
    if (dflash2) {
      if (std::getenv("GUFO_INKLING2_LOOP_HEAD") ||
          std::getenv("GUFO_INKLING2_LOOP_HEAD_TRACE"))
        throw std::invalid_argument("DFlash2 cannot use a DSpark LoopHead artifact or trace");
      if (impl->w3_options != 0)
        throw std::invalid_argument("DSpark W3 options require the DSpark drafter");
      impl->dflash2 = DFlash2::Open(path, target);
      d->weight_bytes_ = impl->dflash2->weight_bytes();
      d->impl_ = std::move(impl);
      return d;
    }
    if (IsCacheOptionEnabled("GUFO_INKLING2_MEM_DSPARK_COMMIT_PRESET_ITEMS", false))
      impl->preset_rows = Impl::kWidePresetRows;
    impl->commit_tile32 =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_DSPARK_COMMIT_TILE32", false);
    impl->commit_batch_projections = IsCacheOptionEnabled(
        "GUFO_INKLING2_MEM_DSPARK_COMMIT_BATCH_PROJECTIONS", false);
    impl->commit_adaptive = IsCacheOptionEnabled(
        "GUFO_INKLING2_IFCACHE_DSPARK_COMMIT_ADAPTIVE", false);
    impl->defer_kv = IsCacheOptionEnabled(
        "GUFO_INKLING2_IFCACHE_DSPARK_DEFER_KV", false) || impl->commit_adaptive;
    impl->prefill_window_live_kv = IsCacheOptionEnabled(
        "GUFO_INKLING2_PREFILL_DSPARK_WINDOW_LIVE_KV", false);
    impl->defer_prefill_window = IsCacheOptionEnabled(
        "GUFO_INKLING2_PREFILL_DSPARK_DEFER_WINDOW_KV", false);
    impl->profile_prefill_window =
        (impl->prefill_window_live_kv || impl->defer_prefill_window) &&
        std::getenv("GUFO_INKLING2_VERIFY_PROFILE") != nullptr;
    impl->profile_deferred_kv = impl->defer_kv &&
                               std::getenv("GUFO_INKLING2_VERIFY_PROFILE") != nullptr;
    impl->incremental_confidence =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_DSPARK_INCREMENTAL_CONFIDENCE", true);
    impl->packed_inputs =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_DSPARK_PACKED_INPUTS", true);
    impl->packed_results =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_DSPARK_PACKED_RESULTS", false);
    impl->short_final_rows =
        IsCacheOptionEnabled("GUFO_INKLING2_IFCACHE_DSPARK_SHORT_FINAL_ROWS", false);
    impl->direct_markov =
        IsCacheOptionEnabled("GUFO_INKLING2_MEM_MARKOV_FEATURE_DIRECT", true);
    if (const char* value = std::getenv("GUFO_INKLING2_DSPARK_HEAD_ROWS")) {
      const std::string_view option(value);
      if (option == "32768")
        impl->head_rows = Impl::kReducedHeadRows;
      else if (option == "65536")
        impl->head_rows = Impl::kDefaultHeadRows;
      else
        throw std::invalid_argument(
            "GUFO_INKLING2_DSPARK_HEAD_ROWS must be 65536 or 32768");
    }
    if (const char* value = std::getenv("GUFO_INKLING2_LOOP_HEAD_TRACE")) {
      if (std::string_view(value) != "1")
        throw std::invalid_argument(
            "GUFO_INKLING2_LOOP_HEAD_TRACE must be 1 when enabled");
      impl->loop_head_trace_enabled = true;
    }
    std::string err;
    impl->reader = GgufReader::OpenFile(path, &err);
    if (!impl->reader)
      throw std::runtime_error(err);
    const GgufReader& r = *impl->reader;
    if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
      throw std::runtime_error("not a DFlash/DSpark GGUF");
    // llama.cpp's layout (#32218): per-layer ctx_mix (already softmaxed),
    // ctx_norm, markov_w1 over the tokenizer rows, and markov_w2 plus bias,
    // the Markov output folded through the BF16 unembedding.
    auto u32 = [&](const char* k) { return r.GetMetadataUint32(k); };
    if (u32("dflash.block_count") != 3u ||
        u32("dflash.embedding_length") != 2304u ||
        u32("dflash.feed_forward_length") != 9216u ||
        u32("dflash.attention.head_count") != 24u ||
        u32("dflash.attention.head_count_kv") != 8u ||
        u32("dflash.block_size") != 8u ||
        // llama.cpp's n_swa: the block's 1024 previous positions plus 1
        u32("dflash.attention.sliding_window") != 1025u)
      throw std::runtime_error("unsupported DSpark hyperparameters");
    {
      const auto* m = r.FindMetadata("dflash.target_layers");
      const auto* v =
          m ? std::get_if<std::vector<std::uint64_t>>(&m->value) : nullptr;
      const auto* vi =
          m ? std::get_if<std::vector<std::int64_t>>(&m->value) : nullptr;
      std::vector<std::int64_t> ids;
      if (v)
        ids.assign(v->begin(), v->end());
      else if (vi)
        ids = *vi;
      if (ids != std::vector<std::int64_t>{5, 23, 41, 48})
        throw std::runtime_error("unsupported DSpark target layers");
    }
    impl->theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e6f);
    impl->eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                    .value_or(1e-6f);
    impl->target = target;
    std::unique_ptr<LoopHeadArtifact> loop_artifact;
    if (const char* loop_path = std::getenv("GUFO_INKLING2_LOOP_HEAD")) {
      if (*loop_path == '\0')
        throw std::invalid_argument(
            "GUFO_INKLING2_LOOP_HEAD is empty; unset it or set an artifact path");
      loop_artifact = std::make_unique<LoopHeadArtifact>(
          LoadLoopHeadArtifact(loop_path, static_cast<std::uint32_t>(target.vocab),
                               target.model_hash));
    }
    impl->overlap_loop = IsCacheOptionEnabled(
        "GUFO_INKLING2_IFCACHE_LOOP_OVERLAP", loop_artifact != nullptr);
    if (impl->overlap_loop && !loop_artifact)
      throw std::invalid_argument("loop overlap needs GUFO_INKLING2_LOOP_HEAD");
    std::size_t tot = 0;
    Impl& I = *impl;
    for (int l = 0; l < 3; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& L = I.layer[l];
      L.attn_norm = I.F32(b + "attn_norm.weight", kE, &tot);
      L.ffn_norm = I.F32(b + "ffn_norm.weight", kE, &tot);
      L.q_norm = I.F32(b + "attn_q_norm.weight", 128, &tot);
      L.k_norm = I.F32(b + "attn_k_norm.weight", 128, &tot);
      L.k_ctx_norm = I.F32(b + "attn_k_ctx_norm.weight", 128, &tot);
      L.ctx_norm = I.F32(b + "ctx_norm.weight", kE, &tot);
      L.wq = I.Q8(b + "attn_q.weight", 2304ull * 3072, &tot);
      L.wk = I.Q8(b + "attn_k.weight", 2304ull * 1024, &tot);
      L.wv = I.Q8(b + "attn_v.weight", 2304ull * 1024, &tot);
      L.wo = I.Q8(b + "attn_output.weight", 3072ull * 2304, &tot);
      L.wg = I.Q8(b + "ffn_gate.weight", 2304ull * 9216, &tot);
      L.wu = I.Q8(b + "ffn_up.weight", 2304ull * 9216, &tot);
      L.wd = I.Q8(b + "ffn_down.weight", 9216ull * 2304, &tot);
      L.wk_ctx = I.Q8(b + "attn_k_ctx.weight", 2304ull * 1024, &tot);
      L.wv_ctx = I.Q8(b + "attn_v_ctx.weight", 2304ull * 1024, &tot);
    }
    {
      // one mask row per draft slot, all copies of the checkpoint's one row
      constexpr int kSlots = dsp::kBlock - 1;
      const auto& m = I.Need("mask_embd.weight", GgmlType::kF32,
                             static_cast<std::uint64_t>(kE) * kSlots);
      const auto* row = static_cast<const char*>(m.data);
      for (int i = 1; i < kSlots; ++i)
        if (std::memcmp(row, row + static_cast<std::size_t>(i) * kE * 4,
                        static_cast<std::size_t>(kE) * 4) != 0)
          throw std::runtime_error("per-slot DSpark mask embeddings");
      void* p = I.Alloc<float>(kE);
      Check(hipMemcpy(p, row, static_cast<std::size_t>(kE) * 4,
                      hipMemcpyHostToDevice),
            "weight upload");
      tot += static_cast<std::size_t>(kE) * 4;
      I.mask = static_cast<const float*>(p);
    }
    I.out_norm = I.F32("output_norm.weight", kE, &tot);
    I.markov_norm = I.F32("markov_ctx_norm.weight", kE, &tot);
    I.bj = I.F32("joint_proj.bias", 768, &tot);
    I.wj = I.BF16("joint_proj.weight", 768ull * 5120, &tot);
    // markov_w1: one row per tokenizer token
    const auto w1_rows = static_cast<std::uint64_t>(target.vocab);
    I.w1 = I.BF16("markov_w1.weight", 256ull * w1_rows, &tot);
    // The kernels below read these weights.
    if (I.upload) {
      std::string upload_error;
      const bool uploaded = I.upload->Finish(&upload_error);
      I.upload.reset();
      if (!uploaded)
        throw std::runtime_error("weight upload: " + upload_error);
    }
    if (I.w3_options & (kW3Down | kW3GateUp | kW3MarkovJoint)) {
      // GPU に届いた重みから変換し、全行列をまとめて完了させて旧領域を開放する。
      std::vector<const void*> replaced;
      const auto pack = [&](const void*& weight, int rows, int cols) {
        const auto bytes = dense_w3::Bytes(rows, cols);
        auto* packed = I.Alloc<std::uint8_t>(bytes);
        dsp::PackW3Tiles(nullptr, weight, nullptr, packed, rows, cols);
        tot -= static_cast<std::size_t>(rows) * (cols / dense_w3::kGroup) *
               dense_w3::kQ8Bytes;
        tot += bytes;
        replaced.push_back(weight);
        weight = packed;
      };
      for (auto& layer : I.layer) {
        if (I.w3_options & kW3GateUp) {
          pack(layer.wg, kFfn, kE);
          pack(layer.wu, kFfn, kE);
        }
        if (I.w3_options & kW3Down)
          pack(layer.wd, kE, kFfn);
      }
      if (I.w3_options & kW3MarkovJoint) {
        constexpr int rows = 3 * dsp::kRank;
        constexpr int cols = dsp::kJoint;
        const auto bytes = dense_w3::Bytes(rows, cols);
        auto* packed = I.Alloc<std::uint8_t>(bytes);
        dsp::PackMarkovJointW3(nullptr, I.wj, packed);
        tot -= static_cast<std::size_t>(rows) * cols * sizeof(std::uint16_t);
        tot += bytes;
        replaced.push_back(I.wj);
        I.wj = nullptr;
        I.wj_packed = packed;
      }
      Check(hipStreamSynchronize(nullptr), "pack DSpark weights");
      for (const void* original : replaced)
        I.ReleaseWeight(original);
    }
    // the converter's softmax of each fuse row: layers 0-2, then the head
    for (int j = 0; j < 4; ++j) {
      const std::string n = j < 3
                                ? "blk." + std::to_string(j) + ".ctx_mix.weight"
                                : std::string("markov_ctx_mix.weight");
      std::memcpy(I.alpha[j], I.Need(n, GgmlType::kF32, 4).data,
                  sizeof(I.alpha[j]));
    }
    d->weight_bytes_ = tot;
    if (loop_artifact) {
      I.loop_head_enabled = true;
      I.loop_input_weights = I.Alloc<std::uint16_t>(
          loop_artifact->input_weights.size());
      I.loop_input_bias = I.Alloc<std::uint16_t>(loop_artifact->input_bias.size());
      I.loop_horizon_weights = I.Alloc<std::uint16_t>(
          loop_artifact->horizon_weights.size());
      I.loop_horizon_bias = I.Alloc<std::uint16_t>(
          loop_artifact->horizon_bias.size());
      I.loop_output_weights = I.Alloc<std::uint8_t>(
          loop_artifact->output_weights.size());
      I.loop_output_bias = I.Alloc<std::uint16_t>(
          loop_artifact->output_bias.size());
      std::vector<int> ids(loop_artifact->vocab_ids.begin(),
                           loop_artifact->vocab_ids.end());
      ids.push_back(target.vocab);  // OTHER sentinel is never emitted.
      I.loop_ids = I.Alloc<int>(ids.size());
      auto copy_to_device = [](void* dst, const void* src, std::size_t bytes,
                               const char* what) {
        Check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), what);
      };
      copy_to_device(I.loop_input_weights, loop_artifact->input_weights.data(),
                     loop_artifact->input_weights.size() * 2, "loop weights");
      copy_to_device(I.loop_input_bias, loop_artifact->input_bias.data(),
                     loop_artifact->input_bias.size() * 2, "loop bias");
      copy_to_device(I.loop_horizon_weights,
                     loop_artifact->horizon_weights.data(),
                     loop_artifact->horizon_weights.size() * 2,
                     "loop horizon weights");
      copy_to_device(I.loop_horizon_bias, loop_artifact->horizon_bias.data(),
                     loop_artifact->horizon_bias.size() * 2,
                     "loop horizon bias");
      copy_to_device(I.loop_output_weights,
                     loop_artifact->output_weights.data(),
                     loop_artifact->output_weights.size(), "loop output weights");
      copy_to_device(I.loop_output_bias, loop_artifact->output_bias.data(),
                     loop_artifact->output_bias.size() * 2,
                     "loop output bias");
      copy_to_device(I.loop_ids, ids.data(), ids.size() * sizeof(int),
                     "loop vocabulary map");
      for (std::size_t i = 0; i < I.loop_threshold_host.size(); ++i)
        I.loop_threshold_host[i] = static_cast<float>(std::bit_cast<_Float16>(
            loop_artifact->confidence_thresholds[i]));
      if (const char* cap = std::getenv("GUFO_INKLING2_LOOP_HEAD_MAX_HORIZONS")) {
        const std::string_view value(cap);
        if (value != "off") {
          const auto [end, err] = std::from_chars(
              value.data(), value.data() + value.size(), I.loop_horizon_cap);
          if (err != std::errc{} || end != value.data() + value.size() ||
              I.loop_horizon_cap < 1 ||
              I.loop_horizon_cap > static_cast<int>(kLoopHeadHorizons))
            throw std::invalid_argument(
                "GUFO_INKLING2_LOOP_HEAD_MAX_HORIZONS must be off or 1–7");
        }
      }
      if (IsCacheOptionEnabled("GUFO_INKLING2_LOOP_HEAD_SKIP_UNCALIBRATED", false) &&
          I.loop_threshold_host.front() == 1.f) {
        I.loop_head_enabled = false;
        I.overlap_loop = false;
        std::fprintf(stderr, "inkling2: loop head bypassed (first threshold=1)\n");
      }
      I.loop_hidden = I.Alloc<float>(kLoopHeadRank);
      I.loop_horizons = I.Alloc<float>(kLoopHeadHorizons * kLoopHeadRank);
      const bool mem_fused =
          IsCacheOptionEnabled("GUFO_INKLING2_MEM_LOOP_FUSED_CLASSIFY", true);
      const bool ifcache_fused =
          IsCacheOptionEnabled("GUFO_INKLING2_IFCACHE_LOOP_FUSED_CLASSIFY", true);
      if (mem_fused && ifcache_fused) {
        constexpr auto tiles =
            (kLoopHeadClasses + dsp::kLoopHeadTile - 1) / dsp::kLoopHeadTile;
        I.loop_partials = I.Alloc<dsp::LoopHeadPartial>(kLoopHeadHorizons * tiles);
      } else {
        I.loop_logits = I.Alloc<float>(kLoopHeadHorizons * kLoopHeadClasses);
      }
      if (IsCacheOptionEnabled("GUFO_INKLING2_MEM_LOOP_PACKED_READBACK", true)) {
        static_assert(sizeof(int) == sizeof(float));
        I.loop_packed_readback = I.Alloc<int>(16);
      }
      if (I.loop_head_enabled &&
          IsCacheOptionEnabled("GUFO_INKLING2_MEM_LOOP_BATCH_READBACK", false)) {
        static_assert(sizeof(int) == sizeof(float));
        I.loop_batch_results = I.Alloc<int>(16 * kMaxSessions);
      }
      tot += (loop_artifact->input_weights.size() +
              loop_artifact->input_bias.size() +
              loop_artifact->horizon_weights.size() +
              loop_artifact->horizon_bias.size() +
              loop_artifact->output_bias.size()) * 2 +
             loop_artifact->output_weights.size() + ids.size() * sizeof(int);
      std::fprintf(stderr,
                   "inkling2: loop_head=%s rank=%zu horizons=%zu candidates=%zu\n",
                   I.loop_head_enabled ? "on" : "bypassed", kLoopHeadRank,
                   kLoopHeadHorizons, kLoopHeadVocabRows);
      d->weight_bytes_ = tot;
    }
    if (I.loop_head_trace_enabled && I.loop_input == nullptr)
      I.loop_input = I.Alloc<float>(kLoopHeadInputWidth);
    constexpr int B = dsp::kBlock;
    constexpr int S = kMaxSessions;  // ProposeBatch: a slice per session
    I.x = I.Alloc<float>(S * B * kE);
    I.h = I.Alloc<float>(S * B * kE);
    I.h16 = I.Alloc<_Float16>(S * B * kE);
    I.q = I.Alloc<float>(S * B * 3072);
    I.k = I.Alloc<float>(S * B * 1024);
    I.v = I.Alloc<float>(S * B * 1024);
    I.o16 = I.Alloc<_Float16>(S * B * 3072);
    I.y = I.Alloc<float>(S * B * kE);
    I.g = I.Alloc<float>(S * B * 9216);
    I.u = I.Alloc<float>(S * B * 9216);
    I.a16 = I.Alloc<_Float16>(S * B * 9216);
    I.qa = I.Alloc<char>(static_cast<std::size_t>(S) * B * 9216);
    I.qs = I.Alloc<float>(static_cast<std::size_t>(S) * B * (9216 / 32));
    I.state = I.Alloc<float>(S * 256);
    I.joint = I.Alloc<float>(S * 1024);
    I.ws = I.Alloc<float>(S * (3 * 128 + 1));
    I.d_conf = I.Alloc<float>(S * dsp::kBlock);
    {
      // the head_rows text tokens with the largest markov_w1 rows (computed on
      // the device from the already-uploaded I.w1 so the host mapping is not
      // scanned)
      const int V = target.vocab;
      float* d_norms = nullptr;
      Check(hipMalloc(reinterpret_cast<void**>(&d_norms),
                      static_cast<std::size_t>(V) * sizeof(float)),
            "w1 norms");
      dsp::RowNormSqBf16(nullptr, I.w1, V, d_norms);
      std::vector<float> h_norms(static_cast<std::size_t>(V));
      Check(hipMemcpy(h_norms.data(), d_norms,
                      static_cast<std::size_t>(V) * sizeof(float),
                      hipMemcpyDeviceToHost),
            "w1 norms");
      (void)hipFree(d_norms);
      std::vector<std::pair<float, int>> norm(static_cast<std::size_t>(V));
      for (int t = 0; t < V; ++t)
        norm[static_cast<std::size_t>(t)] = {
            h_norms[static_cast<std::size_t>(t)], t};
      const int keep = std::min(I.head_rows, V);
      I.head_rows = keep;
      I.logits = I.Alloc<float>(static_cast<std::size_t>(S) * keep);
      std::partial_sort(norm.begin(), norm.begin() + keep, norm.end(),
                        [](const auto& a, const auto& b) {
                          return a.first > b.first ||
                                 (a.first == b.first && a.second < b.second);
                        });
      std::vector<int> ids(static_cast<std::size_t>(keep));
      for (int i = 0; i < keep; ++i)
        ids[static_cast<std::size_t>(i)] =
            norm[static_cast<std::size_t>(i)].second;
      std::sort(ids.begin(), ids.end());
      I.head_ids_host = ids;
      const auto upload_head = [&](const std::vector<int>& selected,
                                   int*& device_ids, auto*& head,
                                   void*& pt, float*& ps, float*& cb) {
      device_ids = I.Alloc<int>(selected.size());
      Check(hipMemcpy(device_ids, selected.data(), selected.size() * 4,
                      hipMemcpyHostToDevice),
            "head ids");
      const int R = static_cast<int>(selected.size());
      const auto head_bytes = I.w3_options & kW3Head
          ? dense_w3::Bytes(R, kE)
          : selected.size() * (kE / dense_w3::kGroup) * dense_w3::kQ8Bytes;
      head = I.Alloc<char>(head_bytes);
      if (I.w3_options & kW3Head)
        dsp::PackW3Tiles(nullptr, target.output, device_ids, head, R, kE);
      else
        dsp::GatherQ8Rows(nullptr, target.output, device_ids, R, head);
      tot += head_bytes;

      // 選んだBF16行をGPUで量子化・転置して、各候補の補正に使う。
      const auto& w2t = I.Need("markov_w2.weight", GgmlType::kBF16,
                               256ull * static_cast<std::uint64_t>(V));
      const auto& b2t = I.Need("markov_w2.bias", GgmlType::kF32,
                               static_cast<std::uint64_t>(V));
      const auto* w2h = static_cast<const std::uint16_t*>(w2t.data);
      const auto* b2h = static_cast<const float*>(b2t.data);
      std::vector<std::uint16_t> w2_sel(static_cast<std::size_t>(R) * 256);
      std::vector<float> cb_sel(static_cast<std::size_t>(R));
      for (int i = 0; i < R; ++i) {
        const auto t =
            static_cast<std::size_t>(selected[static_cast<std::size_t>(i)]);
        std::memcpy(&w2_sel[static_cast<std::size_t>(i) * 256], w2h + t * 256,
                    256 * sizeof(std::uint16_t));
        cb_sel[static_cast<std::size_t>(i)] = b2h[t];
      }
      std::uint16_t* dw2 = nullptr;
      Check(hipMalloc(reinterpret_cast<void**>(&dw2),
                      w2_sel.size() * sizeof(std::uint16_t)),
            "lr out");
      Check(hipMemcpy(dw2, w2_sel.data(), w2_sel.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice),
            "lr tables");
      ps = I.Alloc<float>(static_cast<std::size_t>(R));
      cb = I.Alloc<float>(static_cast<std::size_t>(R));
      const auto weight_values = static_cast<std::size_t>(dsp::kRank) * R;
      if (I.w3_options & kW3Markov) {
        auto* words = I.Alloc<std::uint16_t>(weight_values / 4);
        dsp::QuantPtW3Bf16(nullptr, dw2, R, words, ps);
        pt = words;
        tot += (weight_values / 4) * sizeof(std::uint16_t);
      } else {
        auto* values = I.Alloc<std::int8_t>(weight_values);
        dsp::QuantPtBf16(nullptr, dw2, R, values, ps);
        pt = values;
        tot += weight_values;
      }
      Check(hipMemcpy(cb, cb_sel.data(),
                      static_cast<std::size_t>(R) * sizeof(float),
                      hipMemcpyHostToDevice),
            "lr bias");
      Check(hipDeviceSynchronize(), "lr tables");
      (void)hipFree(dw2);
      tot += 2 * static_cast<std::size_t>(R) * sizeof(float);
      };
      upload_head(ids, I.head_ids, I.head, I.pt, I.ps, I.cb);
      I.base = I.Alloc<float>(static_cast<std::size_t>(S) * B * keep);
      const char* path = std::getenv("GUFO_INKLING2_IFCACHE_HOT_VOCAB_FILE");
      if (IsCacheOptionEnabled("GUFO_INKLING2_IFCACHE_DSPARK_HOT_VOCAB",
                               path != nullptr)) {
        if (path == nullptr || *path == '\0')
          throw std::invalid_argument(
              "set GUFO_INKLING2_IFCACHE_HOT_VOCAB_FILE to a calibrated ID list");
        std::ifstream file(path);
        if (!(file >> I.hot.threshold) || !std::isfinite(I.hot.threshold) ||
            I.hot.threshold <= 0.f || I.hot.threshold > 1.f)
          throw std::invalid_argument("hot vocabulary file needs a threshold in (0,1]");
        std::vector<int> hot_ids;
        while ((file >> std::ws).peek() != EOF) {
          int token = 0;
          if (!(file >> token))
            throw std::invalid_argument("hot vocabulary contains an invalid ID");
          if (hot_ids.size() == 8192 ||
              !std::binary_search(ids.begin(), ids.end(), token))
            throw std::invalid_argument("hot vocabulary exceeds 8192 rows or contains an unknown ID");
          hot_ids.push_back(token);
        }
        std::sort(hot_ids.begin(), hot_ids.end());
        if (!file.eof() || hot_ids.empty() || hot_ids.size() % 16 != 0 ||
            hot_ids.size() >= ids.size() ||
            std::adjacent_find(hot_ids.begin(), hot_ids.end()) != hot_ids.end())
          throw std::invalid_argument(
              "hot vocabulary needs a unique, proper subset of DSpark IDs in groups of 16");
        I.hot.rows = static_cast<int>(hot_ids.size());
        upload_head(hot_ids, I.hot.ids, I.hot.head, I.hot.pt, I.hot.ps, I.hot.cb);
      }
    }
    I.wsa = I.Alloc<float>(static_cast<std::size_t>(dsp::kHeads) *
                           dsp::kAttnSplits * B * (128 + 2));
    I.mix = I.Alloc<float>(static_cast<std::size_t>(Impl::kMaxInject) * 4 * kE);
    I.mix16 =
        I.Alloc<_Float16>(static_cast<std::size_t>(Impl::kMaxInject) * 3 * kE);
    I.ikv = I.Alloc<float>(static_cast<std::size_t>(Impl::kMaxInject) * 2048);
    I.d_anchor = I.Alloc<int>(3 * kMaxSessions);
    I.d_pos = I.d_anchor + kMaxSessions;
    I.d_prev = I.d_pos + kMaxSessions;
    static_assert(sizeof(int) == sizeof(float));
    I.d_tokens = I.Alloc<int>(S * dsp::kBlock);
    if (I.packed_results)
      I.d_packed_tokens = I.Alloc<int>(S * Impl::kResultStride);
    I.it_n = I.Alloc<int>(1);
    I.it_e = I.Alloc<int>(Impl::kMaxInject / 64);
    I.it_s = I.Alloc<int>(Impl::kMaxInject / 64);
    I.it_c = I.Alloc<int>(Impl::kMaxInject / 64);
    I.blk_items = I.Alloc<int>(4);
    if (I.prefill_window_live_kv || I.defer_prefill_window) {
      std::array<int, Impl::kMaxInject / 64 + 1> counts{};
      for (std::size_t i = 0; i < counts.size(); ++i)
        counts[i] = static_cast<int>(i);
      I.prefill_item_counts = I.Alloc<int>(counts.size());
      Check(hipMemcpy(I.prefill_item_counts, counts.data(), sizeof counts,
                      hipMemcpyHostToDevice), "prefill item counts");
    }
    if (I.defer_prefill_window) {
      constexpr int entries = Impl::kDeferredPrefillItems;
      std::array<int, entries * 3> items{};
      for (int i = 0; i < entries; ++i) {
        items[entries + i] = i * Impl::kDeferredPrefillTile;
        items[2 * entries + i] = Impl::kDeferredPrefillTile;
      }
      I.deferred_prefill_items = I.Alloc<int>(items.size());
      Check(hipMemcpy(I.deferred_prefill_items, items.data(), sizeof items,
                      hipMemcpyHostToDevice), "prefill deferred items");
      I.deferred_prefill_ikv = I.Alloc<float>(
          static_cast<std::size_t>(Impl::kMaxInject) * 2 * fs::kCommitKvWidth);
    }
    if (I.defer_kv) {
      constexpr int entries = Impl::kDeferredItems;
      constexpr int tile = Impl::kDeferredTile;
      constexpr int max_rows = Impl::kMaxInject;
      constexpr int columns = fs::kCommitKvWidth;
      I.deferred_ikv = I.Alloc<float>(static_cast<std::size_t>(max_rows) * 2 * columns);
      std::array<int, entries> starts{}, experts{};
      for (int i = 0; i < entries; ++i)
        starts[i] = i * tile;
      I.deferred_starts = I.Alloc<int>(entries);
      I.deferred_experts = I.Alloc<int>(entries);
      Check(hipMemcpy(I.deferred_starts, starts.data(), sizeof starts,
                      hipMemcpyHostToDevice), "deferred item starts");
      Check(hipMemcpy(I.deferred_experts, experts.data(), sizeof experts,
                      hipMemcpyHostToDevice), "deferred item experts");
      std::vector<int> counts(max_rows * (entries + 1));
      for (int rows = 1; rows <= max_rows; ++rows) {
        int* item = counts.data() + (rows - 1) * (entries + 1);
        item[0] = (rows + tile - 1) / tile;
        for (int i = 0; i < item[0]; ++i)
          item[i + 1] = std::min(tile, rows - starts[i]);
      }
      I.deferred_counts = I.Alloc<int>(counts.size());
      Check(hipMemcpy(I.deferred_counts, counts.data(), counts.size() * sizeof(int),
                      hipMemcpyHostToDevice), "deferred item counts");
    }
    Check(hipHostMalloc(reinterpret_cast<void**>(&I.h_in),
                        3 * kMaxSessions * sizeof(int)),
          "pinned");
    std::fill_n(I.h_in, 3 * kMaxSessions, 0);
    Check(hipHostMalloc(reinterpret_cast<void**>(&I.h_out),
                        16 * kMaxSessions * sizeof(float)),
          "pinned");
    I.small_items = I.Alloc<int>(I.preset_rows * 4);
    {
      std::array<int, Impl::kWidePresetRows * 4> host{};
      for (int r = 0; r < I.preset_rows; ++r) {
        host[r * 4] = 1;
        host[r * 4 + 1] = 0;
        host[r * 4 + 2] = 0;
        host[r * 4 + 3] = r + 1;
      }
      Check(hipMemcpy(I.small_items, host.data(), I.preset_rows * 4 * sizeof(int),
                      hipMemcpyHostToDevice),
            "items");
    }
    {
      const int host[4] = {1, 0, 0, B};
      Check(hipMemcpy(I.blk_items, host, sizeof host, hipMemcpyHostToDevice),
            "items");
      std::vector<int> zeros(Impl::kMaxInject / 64, 0);
      Check(hipMemcpy(I.it_e, zeros.data(), zeros.size() * 4,
                      hipMemcpyHostToDevice),
            "items");
    }
    // The host reads (mask row, alpha, markov tables) are done: drop the
    // mapping's pages from the process.
    for (const auto& region : I.reader->GetMappedRegions())
      ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    std::fprintf(stderr, "inkling2: dspark_head_rows=%d\n", I.head_rows);
    if (I.w3_options != 0)
      std::fprintf(stderr, "inkling2: dspark_w3 head=%d ffn_down=%d "
                           "ffn_gate_up=%d markov=%d markov_joint=%d\n",
                   !!(I.w3_options & kW3Head), !!(I.w3_options & kW3Down),
                   !!(I.w3_options & kW3GateUp), !!(I.w3_options & kW3Markov),
                   !!(I.w3_options & kW3MarkovJoint));
    d->impl_ = std::move(impl);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string(dflash2 ? "DFlash2 draft " : "DSpark draft ") + path +
               ": " + e.what();
    return nullptr;
  }
  return d;
}

Drafter::~Drafter() {
  if (impl_ && impl_->commit_adaptive)
    std::fprintf(stderr,
                 "inkling2: dspark-commit-adaptive eager_tile32=%zu "
                 "eager_batched=%zu deferred=%zu skipped_ring_rows=%zu\n",
                 impl_->adaptive_eager_tile32, impl_->adaptive_eager_batched,
                 impl_->adaptive_deferred_commits, impl_->adaptive_skipped_ring_rows);
}

bool Drafter::has_loop_head() const {
  return impl_ != nullptr && impl_->loop_head_enabled;
}

bool Drafter::has_calibrated_loop_head() const {
  return has_loop_head() && impl_->loop_threshold_host.front() < 1.f;
}

bool Drafter::captures_loop_features() const {
  return impl_ != nullptr &&
         (impl_->loop_head_enabled || impl_->loop_head_trace_enabled);
}

bool Drafter::is_dflash2() const { return impl_->dflash2 != nullptr; }

bool Drafter::overlaps_loop_projection() const {
  return impl_->overlap_loop;
}

bool Drafter::defers_kv() const {
  return impl_->defer_kv;
}

bool Drafter::skips_prefill_window_kv() const {
  return impl_->prefill_window_live_kv;
}

int Drafter::DeferredKvRows(std::size_t capacity, std::size_t ring) const {
  return defers_kv()
      ? static_cast<int>(std::min(capacity, ring + Impl::kMaxInject)) : 0;
}

int Drafter::DeferredPrefillWindowRows(std::size_t ring) const {
  constexpr int segments = State::DeferredPrefillWindowKv::kSegments;
  return impl_->defer_prefill_window && ring <= (segments - 1) * Impl::kMaxInject
      ? segments * Impl::kMaxInject : 0;
}

// セッションのリースが保留列を保護し、enqueueが同一ストリームの
// 投影用スクラッチを保護する。以降の観測は既存のKVを直接読める。
void Drafter::FinishPrefillWindowKv(const State& st) {
  const auto& pending = st.deferred_prefill_window;
  if (pending.count == 0)
    return;
  const std::lock_guard lock(impl_->deferred_enqueue);
  Impl& I = *impl_;
  constexpr int segments = State::DeferredPrefillWindowKv::kSegments;
  constexpr int rows = Impl::kMaxInject;
  constexpr int tile = Impl::kDeferredPrefillTile;
  constexpr int entries = Impl::kDeferredPrefillItems;
  constexpr int width = fs::kCommitKvWidth;
  constexpr auto elements = static_cast<std::size_t>(rows) * width;
  const auto* features = reinterpret_cast<const _Float16*>(pending.features);
  int projected = 0;
  for (int i = 0; i < pending.count; ++i) {
    const int index = (pending.next + segments - pending.count + i) % segments;
    const std::size_t first = pending.first[index];
    for (int l : {0, 2}) {
      const auto live = FirstDeferredKvRow(first, st.valid, st.cap[l], true);
      if (live >= first + rows)
        continue;
      const auto dead = static_cast<int>(live - first);
      const int skip = dead / tile;
      const int* items = I.deferred_prefill_items + skip;
      const fs::GemmItems jobs = {
          I.prefill_item_counts + entries - skip,
          items, items + entries, items + entries * 2, entries - skip, tile};
      const auto* input = features +
          static_cast<std::size_t>(index * 2 + l / 2) * rows * kE;
      auto* keys = I.deferred_prefill_ikv;
      auto* values = keys + elements;
      I.Gemm(pending.stream, I.layer[l].wk_ctx, width, kE, input, keys, jobs);
      I.Gemm(pending.stream, I.layer[l].wv_ctx, width, kE, input, values, jobs);
      const auto offset = static_cast<std::size_t>(dead) * width;
      dsp::KvStoreArgs store{};
      store.k = keys + offset;
      store.v = values + offset;
      store.ldk = store.ldv = width;
      store.knorm = I.layer[l].k_ctx_norm;
      store.kc = static_cast<_Float16*>(st.k[l]);
      store.vc = static_cast<_Float16*>(st.v[l]);
      store.cap = static_cast<int>(st.cap[l]);
      store.pos0 = static_cast<int>(live);
      store.n = rows - dead;
      store.theta = I.theta;
      store.eps = I.eps;
      dsp::KvStore(pending.stream, store);
      projected += rows - skip * tile;
    }
  }
  Check(hipStreamSynchronize(pending.stream), "prefill window K/V materialize");
  if (I.profile_prefill_window)
    std::fprintf(stderr, "dspark-prefill-window-materialize end=%zu segments=%d projected=%d\n",
                 st.valid, pending.count, projected);
  pending.count = 0;
}

void Drafter::FlushDeferredKv(const State& st) {
  FinishPrefillWindowKv(st);
  if (st.deferred_kv.owner == nullptr)
    return;
  const std::lock_guard lock(impl_->deferred_enqueue);
  EnqueueDeferredKv(st);
}

// deferred_enqueue protects the pending range and all scratch enqueues.
void Drafter::EnqueueDeferredKv(const State& st) {
  const auto& pending = st.deferred_kv;
  if (pending.rows == 0)
    return;
  Impl& I = *impl_;
  pending.in_flight = true;
  const auto end = pending.first + static_cast<std::size_t>(pending.rows);
  std::array<std::size_t, fs::kCommitKvLayers> projected{};
  constexpr int kv_width = fs::kCommitKvWidth;
  for (int l = 0; l < fs::kCommitKvLayers; ++l) {
    auto pos = FirstDeferredKvRow(pending.first, end, st.cap[l], WindowLayer(l));
    projected[l] = end - pos;
    if (I.commit_adaptive)
      I.adaptive_skipped_ring_rows += pos - pending.first;
    for (; pos < end;) {
      const int n = static_cast<int>(std::min<std::size_t>(end - pos, Impl::kMaxInject));
      int* counts = I.deferred_counts + (n - 1) * (Impl::kDeferredItems + 1);
      const auto items = I.Items(counts, I.deferred_experts, I.deferred_starts,
                                 counts + 1, n, Impl::kDeferredTile);
      const auto index = static_cast<std::size_t>(l) * pending.capacity +
                         pos - pending.first;
      const auto* input = reinterpret_cast<const _Float16*>(pending.features) + index * kE;
      float* keys = I.deferred_ikv;
      float* values = keys + static_cast<std::size_t>(n) * kv_width;
      I.Gemm(pending.stream, I.layer[l].wk_ctx, kv_width, kE, input, keys, items);
      I.Gemm(pending.stream, I.layer[l].wv_ctx, kv_width, kE, input, values, items);
      dsp::KvStoreArgs store{};
      store.k = keys;
      store.v = values;
      store.ldk = store.ldv = kv_width;
      store.knorm = I.layer[l].k_ctx_norm;
      store.kc = static_cast<_Float16*>(st.k[l]);
      store.vc = static_cast<_Float16*>(st.v[l]);
      store.cap = static_cast<int>(st.cap[l]);
      store.pos0 = static_cast<int>(pos);
      store.n = n;
      store.theta = I.theta;
      store.eps = I.eps;
      dsp::KvStore(pending.stream, store);
      pos += n;
    }
  }
  if (I.profile_deferred_kv)
    std::fprintf(stderr,
                 "dspark-deferred-kv first=%zu end=%zu global=%zu window0=%zu window2=%zu\n",
                 pending.first, end, projected[1], projected[0], projected[2]);
  pending.rows = 0;
}

void Drafter::FinishDeferredKv(const State& st, bool include_prefill) {
  if (include_prefill && st.deferred_prefill_window.owner != nullptr)
    st.deferred_prefill_window.owner->FinishPrefillWindowKv(st);
  const auto& pending = st.deferred_kv;
  if (pending.owner == nullptr)
    return;
  const std::lock_guard lock(pending.owner->impl_->deferred_enqueue);
  pending.owner->EnqueueDeferredKv(st);
  if (pending.in_flight) {
    Check(hipStreamSynchronize(pending.stream), "deferred K/V materialize");
    pending.in_flight = false;
  }
}

void Drafter::DiscardDeferredKv(State& st) {
  auto& prefill = st.deferred_prefill_window;
  if (prefill.count != 0) {
    const std::lock_guard lock(prefill.owner->impl_->deferred_enqueue);
    Check(hipStreamSynchronize(prefill.stream), "prefill window K/V discard");
    prefill.count = 0;
  }
  auto& pending = st.deferred_kv;
  if (pending.owner == nullptr)
    return;
  const std::lock_guard lock(pending.owner->impl_->deferred_enqueue);
  if (pending.in_flight) {
    Check(hipStreamSynchronize(pending.stream), "deferred K/V discard");
    pending.in_flight = false;
  }
  pending.rows = 0;
}

void Drafter::TruncateDeferredKv(State& st, std::size_t end) {
  if (end < st.valid && st.deferred_prefill_window.count != 0)
    st.deferred_prefill_window.owner->FinishPrefillWindowKv(st);
  auto& pending = st.deferred_kv;
  if (pending.owner == nullptr)
    return;
  const std::lock_guard lock(pending.owner->impl_->deferred_enqueue);
  pending.Truncate(end);
}

bool Drafter::DeferKv(hipStream_t s, const Rows& row, std::size_t trusted_copy_ahead) {
  Impl& I = *impl_;
  State& st = *row.st;
  auto& pending = st.deferred_kv;
  // GEMV and the optional tile32 GEMM use different accumulation kernels.
  // Only accept the same tile64 GEMM that flushes the pending batch.
  if (pending.owner != this || pending.stream != s || row.n > pending.capacity ||
      row.n <= ((I.commit_tile32 || I.commit_adaptive) ? Impl::kCommitTileRows : kMaxRows) ||
      row.n > Impl::kWidePresetRows)
    return false;
  if (captures_loop_features() && row.loop_features == nullptr)
    throw std::runtime_error("inkling2 dspark: pass-end loop features are missing");
  const std::lock_guard lock(I.deferred_enqueue);
  const bool contiguous = pending.rows != 0 &&
      row.pos0 == pending.first + static_cast<std::size_t>(pending.rows) &&
      row.n <= pending.capacity - pending.rows;
  if (I.commit_adaptive) {
    const auto ring = std::max(st.cap[0], st.cap[2]);
    const auto buffered = static_cast<std::size_t>(row.n + (contiguous ? pending.rows : 0));
    // 継続の根拠が消えたら即時経路へ戻り、既存の保留範囲を先に反映する。
    if (trusted_copy_ahead == 0 || ring == 0 ||
        (buffered < ring && trusted_copy_ahead < ring - buffered))
      return false;
  }
  if (pending.rows != 0 && !contiguous)
    EnqueueDeferredKv(st);
  if (pending.rows == 0)
    pending.first = row.pos0;

  dsp::MixArgs mix{};
  mix.feat = row.feats;
  std::memcpy(mix.alpha, I.alpha, sizeof mix.alpha);
  for (int l = 0; l < 3; ++l)
    mix.w[l] = I.layer[l].ctx_norm;
  mix.w[3] = I.markov_norm;
  mix.out = I.mix;
  mix.out16 = reinterpret_cast<_Float16*>(pending.features) +
              static_cast<std::size_t>(pending.rows) * kE;
  mix.ld16 = pending.capacity;
  if (I.direct_markov)
    mix.last_markov = st.f;
  mix.n = row.n;
  mix.eps = I.eps;
  // Use the eager kernel's mixed-precision output instructions and rounding.
  dsp::Mix(s, mix);
  if (mix.last_markov == nullptr)
    Check(hipMemcpyAsync(st.f,
                        I.mix + (static_cast<std::size_t>(row.n - 1) * 4 + 3) * kE,
                        kE * sizeof(float), hipMemcpyDeviceToDevice, s),
          "markov context");
  st.loop_projection_valid = false;
  if (captures_loop_features()) {
    auto* last = row.loop_features + static_cast<std::size_t>(row.n - 1) * kLoopFeatureFloats;
    if (row.direct_loop)
      st.loop_features = last;
    else
      Check(hipMemcpyAsync(st.loop_features, last, kLoopFeatureFloats * sizeof(float),
                           hipMemcpyDeviceToDevice, s), "loop feature capture");
    st.loop_pos = row.pos0 + static_cast<std::size_t>(row.n) - 1;
  }
  if (row.pos0 > st.valid || row.pos0 < st.first)
    st.first = row.pos0;
  st.valid = row.pos0 + static_cast<std::size_t>(row.n);
  st.f_pos = st.valid - 1;
  pending.rows += row.n;
  if (I.commit_adaptive)
    ++I.adaptive_deferred_commits;
  return true;
}

void Drafter::ProjectLoopFeatures(hipStream_t stream, const float* features,
                                  int rows, float* output) {
  dsp::LoopHeadProjectFeatures(
      stream, features,
      reinterpret_cast<const _Float16*>(impl_->loop_input_weights), rows, output);
}

void Drafter::Inject(hipStream_t s, State& st, const float* feats,
                     std::size_t pos0, int n,
                     std::span<const InjectCapture> captures,
                     const float* loop_features,
                     bool loop_features_pre_captured, bool verification_commit,
                     std::size_t prefill_observation_end, bool defer_prefill_window) {
  Impl& I = *impl_;
  if (I.dflash2) {
    I.dflash2->Inject(s, {.st = &st, .feats = feats, .pos0 = pos0, .n = n}, captures);
    return;
  }
  if (n <= 0)
    return;
  auto& pending = st.deferred_prefill_window;
  const bool stage_window = defer_prefill_window && pending.owner == this &&
      pending.stream == s && !verification_commit && captures.empty() &&
      n % Impl::kMaxInject == 0 && prefill_observation_end == 0 &&
      (pending.count == 0 || pos0 == st.valid);
  if (!stage_window)
    FinishPrefillWindowKv(st);
  st.loop_projection_valid = false;
  if (pos0 > st.valid || pos0 < st.first)
    st.first = pos0;  // a gap: the context before pos0 is missing
  const bool limit_window_rows = I.prefill_window_live_kv &&
      !verification_commit && captures.empty() && prefill_observation_end != 0;
  std::array<int, fs::kCommitKvLayers> skipped_stores{};
  std::array<int, fs::kCommitKvLayers> skipped_projections{};
  for (int done = 0; done < n; done += Impl::kMaxInject) {
    const int m = std::min(n - done, Impl::kMaxInject);
    const float* f = feats + static_cast<std::size_t>(done) * kFeatureFloats;
    const std::size_t p0 = pos0 + static_cast<std::size_t>(done);
    if (captures_loop_features()) {
      if (loop_features == nullptr && !loop_features_pre_captured)
        throw std::runtime_error(
            "inkling2 dspark: pass-end loop features are missing; enable the "
            "Inkling loop capture path");
      if (loop_features != nullptr)
        Check(hipMemcpyAsync(
                  st.loop_features,
                  loop_features + static_cast<std::size_t>(done + m - 1) *
                                      kLoopFeatureFloats,
                  kLoopFeatureFloats * sizeof(float), hipMemcpyDeviceToDevice,
                  s),
              "loop feature capture");
      st.loop_pos = p0 + static_cast<std::size_t>(m) - 1;
    }
    const bool wide_commit = verification_commit && n <= Impl::kWidePresetRows &&
                             m > kMaxRows;
    const bool batch_projections = wide_commit && (I.commit_batch_projections || I.commit_adaptive);
    const bool tile32 = wide_commit && (I.commit_tile32 || I.commit_adaptive) &&
                        m <= Impl::kCommitTileRows;
    const int tile = tile32
                         ? Impl::kCommitTileRows
                         : m >= 256 ? 128 : 64;
    std::array<int, fs::kCommitKvLayers> dead_rows{};
    if (limit_window_rows) {
      for (int l = 0; l < fs::kCommitKvLayers; ++l) {
        if (!WindowLayer(l) || prefill_observation_end <= st.cap[l])
          continue;
        const auto first_live = prefill_observation_end - st.cap[l];
        if (first_live > p0)
          dead_rows[l] = static_cast<int>(std::min<std::size_t>(m, first_live - p0));
      }
    }
    // 64位置以内は1タイルのリストを起動時に配置できる。
    fs::GemmItems it{};
    const int preset_rows = verification_commit ? I.preset_rows : Impl::kBasePresetRows;
    if (m <= preset_rows) {
      int* b = I.small_items + (m - 1) * 4;
      it = I.Items(b, b + 1, b + 2, b + 3, m, tile);
    } else {
      const int ni = (m + tile - 1) / tile;
      // Pageable stack buffer: hipMemcpyAsync stages it before returning, so
      // back-to-back ubatches never overwrite each other's item lists.
      int items[1 + 2 * (Impl::kMaxInject / 64)];
      items[0] = ni;
      for (int i = 0; i < ni; ++i) {
        items[1 + i] = i * tile;
        items[1 + ni + i] = std::min(tile, m - i * tile);
      }
      Check(hipMemcpyAsync(I.it_n, items, 4, hipMemcpyHostToDevice, s),
            "items");
      Check(hipMemcpyAsync(I.it_s, items + 1, ni * 4, hipMemcpyHostToDevice, s),
            "items");
      Check(hipMemcpyAsync(I.it_c, items + 1 + ni, ni * 4,
                           hipMemcpyHostToDevice, s),
            "items");
      it = I.Items(I.it_n, I.it_e, I.it_s, I.it_c, m, tile);
    }
    dsp::MixArgs ma{};
    ma.feat = f;
    std::memcpy(ma.alpha, I.alpha, sizeof ma.alpha);
    for (int l = 0; l < 3; ++l)
      ma.w[l] = I.layer[l].ctx_norm;
    ma.w[3] = I.markov_norm;
    ma.out = I.mix;
    ma.out16 = I.mix16;
    ma.n = m;
    ma.eps = I.eps;
    if (I.direct_markov && captures.empty())
      ma.last_markov = st.f;
    if (stage_window) {
      // 各スロットに局所層二つの正規化済み全タイルを保持する。
      constexpr int segments = State::DeferredPrefillWindowKv::kSegments;
      if (pending.count == segments &&
          p0 + m - std::max(st.cap[0], st.cap[2]) < pending.first[pending.next] + m)
        throw std::logic_error("inkling2: prefill window K/V queue would overwrite live rows");
      const auto stride = static_cast<std::size_t>(m) * kE;
      auto* staged = reinterpret_cast<_Float16*>(pending.features) +
          static_cast<std::size_t>(pending.next * 2) * stride;
      dsp::MixDeferredPrefillWindowRows(s, ma, staged, staged + stride);
      pending.first[pending.next] = p0;
      pending.next = (pending.next + 1) % segments;
      pending.count = std::min(pending.count + 1, segments);
    } else if (dead_rows[0] != 0 || dead_rows[2] != 0) {
      const auto first_tile_row = [m, tile](int dead) {
        return dead == m ? m : (dead / tile) * tile;
      };
      dsp::MixLivePrefillRows(s, ma, first_tile_row(dead_rows[0]),
                              first_tile_row(dead_rows[2]));
    } else {
      dsp::Mix(s, ma);
    }
    for (const auto& cap : captures) {
      if (cap.dst != nullptr && cap.row >= done && cap.row < done + m)
        Check(
            hipMemcpyAsync(
                cap.dst,
                I.mix + (static_cast<std::size_t>(cap.row - done) * 4 + 3) * kE,
                kE * 4, hipMemcpyDeviceToDevice, s),
            "markov checkpoint");
    }
    constexpr int kv_width = fs::kCommitKvWidth;
    const auto output_elements = static_cast<std::size_t>(m) * kv_width;
    if (batch_projections) {
      static_assert(fs::kCommitKvLayers * Impl::kWidePresetRows <= Impl::kMaxInject);
      // 各射影は同じ位置リストを読み、別々の作業領域に書く。
      fs::CommitKvProjections projections{};
      for (int l = 0; l < fs::kCommitKvLayers; ++l) {
        const _Float16* a = I.mix16 + static_cast<std::size_t>(l) * m * kE;
        float* kraw = I.ikv + (2 * l) * output_elements;
        projections.jobs[2 * l] = {I.layer[l].wk_ctx, a, kraw};
        projections.jobs[2 * l + 1] = {I.layer[l].wv_ctx, a, kraw + output_elements};
      }
      fs::GemmCommitKv(s, projections, it);
    }
    for (int l = 0; l < fs::kCommitKvLayers; ++l) {
      if (stage_window && WindowLayer(l))
        continue;
      const int dead = dead_rows[l];
      if (I.profile_prefill_window) {
        skipped_stores[l] += dead;
        skipped_projections[l] += dead == m ? m : (dead / tile) * tile;
      }
      if (dead == m)
        continue;
      float* kraw = I.ikv + (batch_projections ? 2 * l * output_elements : 0);
      float* vraw = kraw + output_elements;
      if (!batch_projections) {
        const _Float16* a = I.mix16 + static_cast<std::size_t>(l) * m * kE;
        auto live = it;
        // 生きている行のタイル内の位置を変えず、完全に不要なタイルだけを除く。
        const int skip = dead / tile;
        if (skip != 0) {
          live.max_items -= skip;
          live.nitems = I.prefill_item_counts + live.max_items;
          live.item_e += skip;
          live.item_start += skip;
          live.item_n += skip;
        }
        I.Gemm(s, I.layer[l].wk_ctx, kv_width, kE, a, kraw, live);
        I.Gemm(s, I.layer[l].wv_ctx, kv_width, kE, a, vraw, live);
      }
      dsp::KvStoreArgs ka{};
      const auto live_offset = static_cast<std::size_t>(dead) * kv_width;
      ka.k = kraw + live_offset;
      ka.v = vraw + live_offset;
      ka.ldk = ka.ldv = kv_width;
      ka.knorm = I.layer[l].k_ctx_norm;
      ka.kc = static_cast<_Float16*>(st.k[l]);
      ka.vc = static_cast<_Float16*>(st.v[l]);
      ka.cap = static_cast<int>(st.cap[l]);
      ka.pos0 = static_cast<int>(p0) + dead;
      ka.n = m - dead;
      ka.theta = I.theta;
      ka.eps = I.eps;
      dsp::KvStore(s, ka);
    }
    // the Markov context of the last row
    if (ma.last_markov == nullptr)
      Check(hipMemcpyAsync(st.f,
                         I.mix + (static_cast<std::size_t>(m - 1) * 4 + 3) * kE,
                         kE * 4, hipMemcpyDeviceToDevice, s),
          "markov context");
    st.f_pos = p0 + static_cast<std::size_t>(m) - 1;
    if (I.commit_adaptive) {
      I.adaptive_eager_tile32 += tile32;
      I.adaptive_eager_batched += batch_projections;
    }
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
  if (I.profile_prefill_window && stage_window)
    std::fprintf(stderr, "dspark-prefill-window-deferred pos=%zu rows=%d segments=%d\n",
                 pos0, n, pending.count);
  if (I.profile_prefill_window && limit_window_rows)
    std::fprintf(stderr,
                 "dspark-prefill-window-kv pos=%zu rows=%d observe=%zu "
                 "window0-project-skip=%d window0-store-skip=%d "
                 "window2-project-skip=%d window2-store-skip=%d\n",
                 pos0, n, prefill_observation_end, skipped_projections[0],
                 skipped_stores[0], skipped_projections[2], skipped_stores[2]);
}

void Drafter::InjectRows(hipStream_t s, std::span<const Rows> rows, bool verification_commit,
                         std::size_t trusted_copy_ahead) {
  Impl& I = *impl_;
  if (I.dflash2) {
    for (const auto& row : rows)
      I.dflash2->Inject(s, row, {});
    return;
  }
  if (I.defer_prefill_window)
    for (const auto& row : rows)
      if (row.n > 0)
        FinishPrefillWindowKv(*row.st);
  if (I.defer_kv) {
    if (verification_commit && rows.size() == 1 &&
        DeferKv(s, rows.front(), trusted_copy_ahead))
      return;
    for (const auto& row : rows)
      if (row.n > 0)
        FlushDeferredKv(*row.st);
  }
  int m = 0;
  for (const auto& r : rows)
    m += std::max(r.n, 0);
  if (m == 0)
    return;
  if (m > kMaxRows) {
    for (const auto& r : rows) {
      if (r.direct_loop)
        r.st->loop_features = r.loop_features +
            static_cast<std::size_t>(r.n - 1) * kLoopFeatureFloats;
      Inject(s, *r.st, r.feats, r.pos0, r.n, {},
             r.direct_loop ? nullptr : r.loop_features, r.direct_loop, true);
    }
    return;
  }
  // mix of each request's rows into rows [off, off + n) of the step;
  // F16 layers `m` rows apart, the GEMV operand
  int off = 0;
  for (const auto& r : rows) {
    if (r.n <= 0)
      continue;
    dsp::MixArgs ma{};
    ma.feat = r.feats;
    std::memcpy(ma.alpha, I.alpha, sizeof ma.alpha);
    for (int l = 0; l < 3; ++l)
      ma.w[l] = I.layer[l].ctx_norm;
    ma.w[3] = I.markov_norm;
    ma.out = I.mix + static_cast<std::size_t>(off) * 4 * kE;
    ma.out16 = I.mix16 + static_cast<std::size_t>(off) * kE;
    ma.n = r.n;
    ma.ld16 = m;
    ma.eps = I.eps;
    if (I.direct_markov)
      ma.last_markov = r.st->f;
    dsp::Mix(s, ma);
    off += r.n;
  }
  float* kraw = I.ikv;
  float* vraw = I.ikv + static_cast<std::size_t>(m) * 1024;
  for (int l = 0; l < 3; ++l) {
    const _Float16* a = I.mix16 + static_cast<std::size_t>(l) * m * kE;
    {
      const void* w[2] = {I.layer[l].wk_ctx, I.layer[l].wv_ctx};
      const int mm[2] = {1024, 1024};
      float* y[2] = {kraw, vraw};
      dsp::Gemv8N(s, 2, w, mm, kE, a, y, m, I.qa, I.qs);
    }
    off = 0;
    for (const auto& r : rows) {
      if (r.n <= 0)
        continue;
      State& st = *r.st;
      dsp::KvStoreArgs ka{};
      ka.k = kraw + static_cast<std::size_t>(off) * 1024;
      ka.v = vraw + static_cast<std::size_t>(off) * 1024;
      ka.ldk = ka.ldv = 1024;
      ka.knorm = I.layer[l].k_ctx_norm;
      ka.kc = static_cast<_Float16*>(st.k[l]);
      ka.vc = static_cast<_Float16*>(st.v[l]);
      ka.cap = static_cast<int>(st.cap[l]);
      ka.pos0 = static_cast<int>(r.pos0);
      ka.n = r.n;
      ka.theta = I.theta;
      ka.eps = I.eps;
      dsp::KvStore(s, ka);
      off += r.n;
    }
  }
  off = 0;
  for (const auto& r : rows) {
    if (r.n <= 0)
      continue;
    State& st = *r.st;
    if (r.pos0 > st.valid || r.pos0 < st.first)
      st.first = r.pos0;  // a gap: the context before pos0 is missing
    if (captures_loop_features()) {
      st.loop_projection_valid = false;
      if (r.loop_features == nullptr)
        throw std::runtime_error(
            "inkling2 dspark: pass-end loop features are missing; enable the "
            "Inkling loop capture path");
      float* last = r.loop_features +
                    static_cast<std::size_t>(r.n - 1) * kLoopFeatureFloats;
      if (r.direct_loop)
        st.loop_features = last;
      else
        Check(hipMemcpyAsync(st.loop_features, last,
                             kLoopFeatureFloats * sizeof(float),
                             hipMemcpyDeviceToDevice, s),
              "loop feature capture");
      st.loop_pos = r.pos0 + static_cast<std::size_t>(r.n) - 1;
    }
    // the Markov context of the request's last row
    if (!I.direct_markov)
      Check(hipMemcpyAsync(
              st.f,
              I.mix + (static_cast<std::size_t>(off + r.n - 1) * 4 + 3) * kE,
              kE * 4, hipMemcpyDeviceToDevice, s),
          "markov context");
    st.f_pos = r.pos0 + static_cast<std::size_t>(r.n) - 1;
    st.valid = r.pos0 + static_cast<std::size_t>(r.n);
    off += r.n;
  }
}

void Drafter::ExportLoopHeadInput(hipStream_t s, const State& st,
                                  std::int32_t anchor,
                                  std::span<float> output) {
  Impl& I = *impl_;
  if (!I.loop_head_trace_enabled)
    throw std::runtime_error(
        "inkling2 dspark: loop-head export requires "
        "GUFO_INKLING2_LOOP_HEAD_TRACE=1");
  if (output.size() != kLoopHeadInputWidth)
    throw std::invalid_argument(
        "inkling2 dspark: loop-head export requires 9216 output floats");
  if (st.loop_features == nullptr ||
      st.loop_pos == static_cast<std::size_t>(-1) ||
      st.loop_pos + 1 != st.valid)
    throw std::runtime_error(
        "inkling2 dspark: loop-head features are stale; advance or restore the "
        "session before exporting");
  if (anchor < 0 || anchor >= I.target.vocab)
    throw std::invalid_argument("inkling2 dspark: loop-head anchor is invalid");

  Check(hipMemcpyAsync(I.loop_input, st.loop_features,
                       kLoopFeatureFloats * sizeof(float),
                       hipMemcpyDeviceToDevice, s),
        "loop trace state");
  Check(hipMemcpyAsync(I.d_anchor, &anchor, sizeof(anchor),
                       hipMemcpyHostToDevice, s),
        "loop trace anchor");
  dsp::Embed(s, I.target.token_embd, I.target.token_embd_norm, I.d_anchor,
             I.mask, I.layer[0].attn_norm, I.x, I.h, I.h16, I.eps);
  Check(hipMemcpyAsync(I.loop_input + kLoopFeatureFloats, I.h,
                       kE * sizeof(float), hipMemcpyDeviceToDevice, s),
        "loop trace anchor embedding");
  Check(hipMemcpyAsync(output.data(), I.loop_input,
                       kLoopHeadInputWidth * sizeof(float),
                       hipMemcpyDeviceToHost, s),
        "loop trace readback");
  Check(hipStreamSynchronize(s), "loop trace readback");
}

void Drafter::ExportLoopHeadVocab(std::span<std::int32_t> output) const {
  const Impl& I = *impl_;
  if (!I.loop_head_trace_enabled)
    throw std::runtime_error(
        "inkling2 dspark: loop-head vocabulary export requires "
        "GUFO_INKLING2_LOOP_HEAD_TRACE=1");
  if (I.head_ids_host.size() != kLoopHeadVocabRows ||
      output.size() != kLoopHeadVocabRows)
    throw std::runtime_error(
        "inkling2 dspark: loop-head export requires exactly 32768 DSpark "
        "candidate rows; set GUFO_INKLING2_DSPARK_HEAD_ROWS=32768");
  std::copy(I.head_ids_host.begin(), I.head_ids_host.end(), output.begin());
}

int Drafter::Propose(hipStream_t s, State& st, std::int32_t anchor,
                     std::size_t pos, int n, std::int32_t* out,
                     float* confidence, const More& more,
                     const Coupled* coupled, ProposalInfo* info) {
  Request r{.st = &st,
            .anchor = anchor,
            .pos = pos,
            .n = n,
            .out = out,
            .confidence = confidence,
            .more = more ? &more : nullptr,
            .coupled = coupled,
            .skip_loop_head = info && info->skip_loop_head,
            .info = info};
  ProposeBatch(s, std::span<Request>(&r, 1));
  return r.done;
}

void Drafter::ProposeBatch(hipStream_t s, std::span<Request> req) {
  Impl& I = *impl_;
  const int S = static_cast<int>(req.size());
  if (S < 1 || S > kMaxSessions)
    throw std::runtime_error("inkling2 dspark: bad proposal batch");
  if (I.dflash2) {
    for (auto& request : req)
      I.dflash2->Propose(s, request);
    return;
  }
  constexpr int B = dsp::kBlock;
  int nmax = 0;
  for (int g = 0; g < S; ++g) {
    req[g].n = std::clamp(req[g].n, 0, kMaxDraft);
    req[g].done = 0;
    nmax = std::max(nmax, req[g].n);
    I.h_in[g] = req[g].anchor;
    I.h_in[kMaxSessions + g] = static_cast<int>(req[g].pos);
  }
  if (nmax == 0)
    return;
  const bool packed_results = S > 1 && I.packed_results;
  const bool hot = S == 1 && req.front().use_hot_vocab;
  if (hot && (I.hot.rows == 0 || req.front().coupled != nullptr))
    throw std::invalid_argument("invalid internal DSpark hot vocabulary request");
  const auto R = static_cast<std::size_t>(hot ? I.hot.rows : I.head_rows);
  const auto can_use_loop = [](const Request& r) {
    return r.n > 0 && !r.skip_loop_head && r.coupled == nullptr && r.st != nullptr &&
           r.st->loop_features != nullptr && r.pos > 0 &&
           r.st->loop_pos == r.pos - 1;
  };
  const bool batch_loop = S > 1 && I.loop_batch_results != nullptr;
  const bool use_loop_head =
      (I.loop_head_enabled && S == 1 && !hot && can_use_loop(req.front())) ||
      (batch_loop && std::ranges::any_of(req, can_use_loop));
  if (use_loop_head) {
    const auto loop_positions = [&](int requested) {
      return I.loop_horizon_cap == 0 ? static_cast<int>(kLoopHeadHorizons)
                                    : std::min(requested, I.loop_horizon_cap);
    };
    Check(hipMemcpyAsync(I.d_anchor, I.h_in, S * sizeof(int),
                         hipMemcpyHostToDevice, s),
          "loop anchor");
    for (int g = 0; g < S; ++g) {
      Request& rq = req[g];
      if (!can_use_loop(rq))
        continue;
      dsp::Embed(s, I.target.token_embd, I.target.token_embd_norm,
                 I.d_anchor + g, I.mask, I.layer[0].attn_norm, I.x, I.h,
                 I.h16, I.eps);
      dsp::LoopHeadArgs args{};
      args.features = rq.st->loop_features;
      args.anchor_embedding = I.h;
      args.projected_features = rq.st->loop_projection_valid
                                    ? rq.st->loop_projection : nullptr;
      args.input_weights = reinterpret_cast<const _Float16*>(I.loop_input_weights);
      args.input_bias = reinterpret_cast<const _Float16*>(I.loop_input_bias);
      args.horizon_weights =
          reinterpret_cast<const _Float16*>(I.loop_horizon_weights);
      args.horizon_bias = reinterpret_cast<const _Float16*>(I.loop_horizon_bias);
      args.output_weights = I.loop_output_weights;
      args.output_bias = reinterpret_cast<const _Float16*>(I.loop_output_bias);
      args.classes = static_cast<int>(kLoopHeadClasses);
      args.active_horizons = loop_positions(rq.n);
      args.hidden = I.loop_hidden;
      args.horizons = I.loop_horizons;
      args.logits = I.loop_logits;
      args.partials = I.loop_partials;
      dsp::LoopHead(s, args);
      // 同じストリームで中間領域を再利用し、転送まで結果だけを要求別に保持する。
      int* packed = batch_loop ? I.loop_batch_results + 16 * g
                              : I.loop_packed_readback;
      int* loop_tokens = packed ? packed : I.ResultTokens(g, packed_results);
      float* loop_conf = packed ? reinterpret_cast<float*>(packed + 8)
                                : I.ResultConfidence(g, packed_results);
      if (I.loop_partials != nullptr)
        dsp::LoopHeadSelectPartial(s, args, I.loop_ids, loop_tokens, loop_conf);
      else
        dsp::LoopHeadSelect(s, args, I.loop_ids, loop_tokens, loop_conf);
    }
    if (batch_loop) {
      Check(hipMemcpyAsync(I.h_out, I.loop_batch_results,
                           static_cast<std::size_t>(S) * 16 * sizeof(int),
                           hipMemcpyDeviceToHost, s),
            "batched loop proposals and confidence");
    } else {
      for (int g = 0; g < S; ++g) {
        const std::size_t count = std::min(req[g].n, loop_positions(req[g].n));
        if (I.loop_packed_readback) {
          Check(hipMemcpyAsync(I.h_out + 16 * g, I.loop_packed_readback,
                               (8 + count) * sizeof(float),
                               hipMemcpyDeviceToHost, s),
                "loop proposals and confidence");
          continue;
        }
        Check(hipMemcpyAsync(I.h_out + 16 * g, I.ResultTokens(g, packed_results),
                             count * sizeof(int), hipMemcpyDeviceToHost, s),
              "loop proposals");
        Check(hipMemcpyAsync(I.h_out + 16 * g + 8, I.ResultConfidence(g, packed_results),
                             count * sizeof(float), hipMemcpyDeviceToHost, s),
              "loop confidence");
      }
    }
    Check(hipStreamSynchronize(s), "loop proposal readback");
    std::array<Request, kMaxSessions> fallback{};
    int fallback_count = 0;
    std::array<int, kMaxSessions> fallback_index{};
    for (int g = 0; g < S; ++g) {
      Request& rq = req[g];
      const int* tokens = reinterpret_cast<const int*>(I.h_out + 16 * g);
      const float* confidence = I.h_out + 16 * g + 8;
      const int count = can_use_loop(rq)
                            ? std::min(rq.n, loop_positions(rq.n)) : 0;
      if (rq.info && count > 0 && tokens[0] != I.target.vocab)
        rq.info->first_loop_candidate = tokens[0];
      for (int i = 0; i < count; ++i) {
        if (tokens[i] == I.target.vocab ||
            confidence[i] < I.loop_threshold_host[static_cast<std::size_t>(i)] ||
            (rq.more != nullptr && !(*rq.more)(i + 1, confidence)))
          break;
        rq.out[i] = tokens[i];
        if (rq.confidence != nullptr)
          rq.confidence[i] = confidence[i];
        ++rq.done;
      }
      if (rq.info)
        rq.info->from_loop_head = rq.done > 0;
      if (rq.n > 0 && rq.done == 0) {
        fallback[fallback_count] = rq;
        fallback[fallback_count].skip_loop_head = true;
        fallback_index[fallback_count] = g;
        ++fallback_count;
      }
    }
    if (fallback_count > 0) {
      ProposeBatch(s, std::span<Request>(fallback).first(fallback_count));
      for (int i = 0; i < fallback_count; ++i)
        req[fallback_index[i]].done = fallback[i].done;
    }
    return;
  }
  if (S == 1 && I.hot.rows != 0 && !hot && req.front().coupled == nullptr) {
    auto trial = req.front();
    std::array<std::int32_t, kMaxDraft> tokens{};
    std::array<float, kMaxDraft> confidence{};
    trial.use_hot_vocab = true;
    trial.out = tokens.data();
    trial.confidence = confidence.data();
    trial.more = nullptr;
    ProposeBatch(s, std::span<Request>(&trial, 1));
    auto& request = req.front();
    int count = 0;
    for (; count < trial.done; ++count) {
      if (!std::isfinite(confidence[count]) ||
          confidence[count] < I.hot.threshold)
        break;
      if (request.more != nullptr && count + 1 < trial.done &&
          !(*request.more)(count + 1, confidence.data())) {
        ++count;
        break;
      }
    }
    if (count > 0) {
      std::copy_n(tokens.data(), count, request.out);
      if (request.confidence != nullptr)
        std::copy_n(confidence.data(), count, request.confidence);
      request.done = count;
      return;
    }
  }
  if (I.defer_kv || I.defer_prefill_window)
    for (const auto& request : req)
      FlushDeferredKv(*request.st);
  if (I.packed_inputs) {
    std::copy_n(I.h_in, S, I.h_in + 2 * kMaxSessions);
    Check(hipMemcpyAsync(I.d_anchor, I.h_in,
                         (2 * kMaxSessions + S) * sizeof(int),
                         hipMemcpyHostToDevice, s),
          "packed proposal inputs");
  } else {
    Check(hipMemcpyAsync(I.d_anchor, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
          "anchor");
    Check(hipMemcpyAsync(I.d_pos, I.h_in + kMaxSessions, 4 * S,
                         hipMemcpyHostToDevice, s),
          "pos");
    Check(hipMemcpyAsync(I.d_prev, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
          "prev");
  }
  // The block rows of session g are rows [8g, 8g + 8) of every buffer; the
  // weight GEMVs read each weight row once for all sessions (their blocks run
  // next to each other), everything else runs per session.
  for (int g = 0; g < S; ++g)
    dsp::Embed(s, I.target.token_embd, I.target.token_embd_norm, I.d_anchor + g,
               I.mask, I.layer[0].attn_norm,
               I.x + static_cast<std::size_t>(g) * B * kE,
               I.h + static_cast<std::size_t>(g) * B * kE,
               I.h16 + static_cast<std::size_t>(g) * B * kE, I.eps);
  const int nrows = B * S;
  constexpr int kFinalLayer = dsp::kLayers - 1;
  const bool short_final = I.short_final_rows && S == 1 &&
                           req.front().coupled == nullptr && nmax < kMaxDraft;
  // Markovが読む位置1〜nmaxに合わせ、既存の行番号のまま接頭辞を処理する。
  const int final_rows = short_final ? 1 + nmax : nrows;
  const auto ffn_gate_up = I.w3_options & kW3GateUp ? dsp::GemvW3N : dsp::Gemv8N;
  const auto ffn_down = I.w3_options & kW3Down ? dsp::GemvW3 : dsp::Gemv8;
  const auto project_head = I.w3_options & kW3Head ? dsp::GemvW3 : dsp::Gemv8;
  for (int l = 0; l <= kFinalLayer; ++l) {
    const auto& L = I.layer[l];
    const bool short_layer = short_final && l == kFinalLayer;
    const int output_rows = short_layer ? final_rows : nrows;
    {
      const void* w[3] = {L.wq, L.wk, L.wv};
      const int m[3] = {3072, 1024, 1024};
      float* y[3] = {I.q, I.k, I.v};
      dsp::Gemv8N(s, 3, w, m, kE, I.h16, y, nrows, I.qa, I.qs);
    }
    for (int g = 0; g < S; ++g) {
      State& st = *req[g].st;
      float* q = I.q + static_cast<std::size_t>(g) * B * 3072;
      float* k = I.k + static_cast<std::size_t>(g) * B * 1024;
      float* v = I.v + static_cast<std::size_t>(g) * B * 1024;
      dsp::QkNormRope(s, q, k, L.q_norm, L.k_norm, I.d_pos + g, I.theta, I.eps);
      dsp::AttnArgs aa{};
      aa.q = q;
      aa.k = k;
      aa.v = v;
      aa.kc = static_cast<const _Float16*>(st.k[l]);
      aa.vc = static_cast<const _Float16*>(st.v[l]);
      aa.cap = static_cast<int>(st.cap[l]);
      aa.pos = I.d_pos + g;
      aa.window = WindowLayer(l) ? static_cast<int>(kWindow) : 0;
      aa.first = static_cast<int>(st.first);
      aa.ws = I.wsa;
      aa.out16 = I.o16 + static_cast<std::size_t>(g) * B * 3072;
      if (short_layer)
        aa.query_rows = final_rows;
      const int pos_i = static_cast<int>(req[g].pos);
      const int lo =
          std::max(aa.first, aa.window ? std::max(0, pos_i - aa.window) : 0);
      const int nkeys = std::max(0, pos_i - lo) + B;
      aa.nsplits = std::clamp((nkeys + 127) / 128, 2, dsp::kAttnSplits);
      dsp::Attn(s, aa);
    }
    dsp::Gemv8(s, L.wo, kE, 3072, I.o16, I.y, output_rows, I.qa, I.qs,
               short_layer);
    dsp::AddNorm(s, I.x, I.y, L.ffn_norm, I.h, I.h16, output_rows, I.eps);
    {
      const void* w[2] = {L.wg, L.wu};
      const int m[2] = {kFfn, kFfn};
      float* y[2] = {I.g, I.u};
      ffn_gate_up(s, 2, w, m, kE, I.h16, y, output_rows, I.qa, I.qs,
                  short_layer);
    }
    dsp::Swiglu(s, I.g, I.u, I.a16, output_rows * kFfn);
    ffn_down(s, L.wd, kE, kFfn, I.a16, I.y, output_rows, I.qa, I.qs,
             short_layer);
    dsp::AddNorm(s, I.x, I.y,
                 l < kFinalLayer ? I.layer[l + 1].attn_norm : I.out_norm,
                 I.h, I.h16, output_rows, I.eps);
  }
  // 提案ヘッドもMarkovが参照する接頭辞だけを計算する。
  project_head(s, hot ? I.hot.head : I.head, static_cast<int>(R), kE, I.h16,
               I.base, final_rows, I.qa, I.qs, short_final);
  Check(hipMemsetAsync(I.state, 0, static_cast<std::size_t>(S) * 256 * 4, s),
        "rnn state");
  std::array<bool, kMaxSessions> live{};
  for (int g = 0; g < S; ++g)
    live[g] = req[g].n > 0;
  const void* correction = hot ? I.hot.pt : I.pt;
  const float* correction_scales = hot ? I.hot.ps : I.ps;
  const float* correction_bias = hot ? I.hot.cb : I.cb;
  for (int i = 1; i <= nmax; ++i) {
    bool any_more = false;
    dsp::LrBatch lrb{};
    lrb.count = 0;
    for (int g = 0; g < S; ++g) {
      if (!live[g])
        continue;
      Request& rq = req[g];
      dsp::MarkovArgs ma{};
      ma.w1 = I.w1;
      ma.wj = I.wj;
      ma.bj = I.bj;
      ma.h = I.h + static_cast<std::size_t>(g) * B * kE;
      ma.f = rq.st->f;
      ma.state = I.state + g * 256;
      ma.joint = I.joint + g * 1024;
      ma.prev = I.d_prev + g;
      ma.row = i;
      if (I.wj_packed)
        dsp::MarkovStepW3(s, ma, I.wj_packed);
      else
        dsp::MarkovStep(s, ma);
      lrb.base[lrb.count] = I.base + (static_cast<std::size_t>(g) * B + i) * R;
      lrb.lat[lrb.count] = ma.joint + 3 * dsp::kRank;
      lrb.out[lrb.count] = I.logits + static_cast<std::size_t>(g) * R;
      ++lrb.count;
    }
    if (lrb.count > 0) {
      if (I.w3_options & kW3Markov)
        dsp::LrLogitsW3Batch(s, static_cast<const std::uint16_t*>(correction),
                             correction_scales, correction_bias, lrb,
                             static_cast<int>(R));
      else
        dsp::LrLogits8Batch(s, static_cast<const std::int8_t*>(correction),
                            correction_scales, correction_bias, lrb,
                            static_cast<int>(R));
    }
    for (int g = 0; g < S; ++g) {
      if (!live[g])
        continue;
      Request& rq = req[g];
      float* logits = I.logits + static_cast<std::size_t>(g) * R;
      float* ws = I.ws + g * (3 * 128 + 1);
      if (rq.coupled != nullptr)
        dsp::CoupledSample(
            s, logits, static_cast<int>(R), I.head_ids, I.target.softcap,
            rq.coupled->temperature, rq.coupled->min_p, rq.coupled->u[i - 1],
            ws, I.ResultTokens(g, packed_results), i - 1, I.d_prev + g, I.ResultConfidence(g, packed_results));
      else
        dsp::Argmax(s, logits, static_cast<int>(R),
                    hot ? I.hot.ids : I.head_ids, ws,
                    I.ResultTokens(g, packed_results), i - 1, I.d_prev + g, I.ResultConfidence(g, packed_results));
      rq.done = i;
      if (i >= rq.n)
        live[g] = false;
      else if (rq.more != nullptr)
        any_more = true;
    }
    if (any_more) {  // read this step's probabilities to decide on the next
      for (int g = 0; g < S; ++g)
        if (live[g] && req[g].more != nullptr) {
          const int first = I.incremental_confidence ? i - 1 : 0;
          Check(hipMemcpyAsync(I.h_out + 16 * g + 8 + first,
                               I.ResultConfidence(g, packed_results) + first,
                               static_cast<std::size_t>(i - first) * sizeof(float),
                               hipMemcpyDeviceToHost, s),
                "confidence");
        }
      Check(hipStreamSynchronize(s), "propose step");
      for (int g = 0; g < S; ++g)
        if (live[g] && req[g].more != nullptr &&
            !(*req[g].more)(i, I.h_out + 16 * g + 8))
          live[g] = false;
    }
    if (std::none_of(live.begin(), live.begin() + S, [](bool b) { return b; }))
      break;
  }
  if (packed_results) {
    // 停止判定までの転送は従来どおり。確定した幅の範囲だけを後で公開する。
    Check(hipMemcpyAsync(I.h_out, I.d_packed_tokens,
                         static_cast<std::size_t>(S) * Impl::kResultStride * sizeof(int),
                         hipMemcpyDeviceToHost, s),
          "packed proposal results");
  } else {
    for (int g = 0; g < S; ++g) {
      const std::size_t d = static_cast<std::size_t>(req[g].done);
      Check(hipMemcpyAsync(I.h_out + 16 * g, I.ResultTokens(g, packed_results), d * 4,
                           hipMemcpyDeviceToHost, s),
            "drafts");
      Check(hipMemcpyAsync(I.h_out + 16 * g + 8, I.ResultConfidence(g, packed_results), d * 4,
                           hipMemcpyDeviceToHost, s),
            "confidence");
    }
  }
  Check(hipStreamSynchronize(s), "propose sync");
  for (int g = 0; g < S; ++g) {
    const std::size_t d = static_cast<std::size_t>(req[g].done);
    std::memcpy(req[g].out, I.h_out + 16 * g, d * 4);
    if (req[g].confidence != nullptr)
      std::memcpy(req[g].confidence, I.h_out + 16 * g + 8, d * 4);
  }
}

}  // namespace gufo::models::inkling2
