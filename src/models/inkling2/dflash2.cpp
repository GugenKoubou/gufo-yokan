// DFlash2の5層ブロック拡散、局所K/V注入、低ランク系列選択を実行する。
#include "src/models/inkling2/dflash2.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/families/qwen/kernels/dflash_kernels.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace {

namespace kk = hip;
namespace gpu = ::gufo::hip;
namespace df = ::gufo::hip::kernels;

constexpr int kHidden = dsp::kEmbd;
constexpr int kQuery = dsp::kDFlash2Heads * dsp::kHead;
constexpr int kKv = dsp::kKV;
constexpr int kFeedForward = 6912;
constexpr int kSelectorRank = 256;
constexpr int kSelectorCandidates = 16;
constexpr int kConvTaps = 2;
constexpr int kConvGroup = 16;
constexpr int kConvCoefficients = 2 * kConvTaps * (kHidden / kConvGroup);
constexpr int kBlock = dsp::kBlock;
constexpr int kMaskId = 200056;
constexpr int kVocabRows = 201024;
constexpr int kTokenDomain = 200058;
constexpr int kInjectTile = 512;
constexpr float kRopeTheta = 10000.0F;
constexpr float kRmsEpsilon = 1e-6F;
constexpr float kSelectorSoftcap = 30.0F;
constexpr std::string_view kSourceRevision =
    "4f9088ea66c21f2b99ed657d1941c306b03e84d2";

void Check(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dflash2: ") + operation +
                             ": " + hipGetErrorString(error));
}

struct DynamicConv {
  const float* base;
  const void* projection;
};

struct Layer {
  const float* attention_norm;
  const float* mlp_norm;
  DynamicConv attention_conv;
  DynamicConv mlp_conv;
  const void* query;
  const void* key;
  const void* value;
  const void* attention_out;
  const float* query_norm;
  const float* key_norm;
  const void* gate;
  const void* up;
  const void* down;
};

struct Projection {
  const void* weights;
  const float* input;
  float* output;
  int rows;
  int output_width;
  int input_width;
};

}  // namespace

const char* ConfiguredDFlash2WeightPath() {
  const char* option = std::getenv("GUFO_INKLING2_DFLASH2");
  if (option == nullptr || std::string_view(option) == "off")
    return nullptr;
  if (*option == '\0')
    throw std::invalid_argument(
        "GUFO_INKLING2_DFLASH2 needs a GGUF path or off");
  return option;
}

struct DFlash2::Impl {
  Drafter::Target target{};
  std::array<Layer, kLayers> layers{};
  const void *feature_projection = nullptr, *selector_projection = nullptr;
  const void *predecessor = nullptr, *successor = nullptr;
  const float *feature_norm = nullptr, *output_norm = nullptr;
  std::vector<void*> allocations;
  std::size_t weight_bytes = 0;
  float *hidden = nullptr, *norm = nullptr, *filtered = nullptr;
  float *coefficients = nullptr, *query = nullptr, *key = nullptr,
        *value = nullptr;
  float *attention = nullptr, *update = nullptr, *gate = nullptr, *up = nullptr;
  float *projected = nullptr, *logits = nullptr, *partial_scores = nullptr;
  float *confidence = nullptr, *uniforms = nullptr, *attn_scratch = nullptr;
  std::uint32_t *tokens = nullptr, *partial_ids = nullptr;
  int* position = nullptr;
  struct HostBlock {
    std::array<std::uint32_t, kBlock + 1> inputs;
    std::array<std::uint32_t, kBlock - 1> selected;
    std::array<float, kBlock - 1> confidence;
    std::array<float, kBlock - 1> uniforms;
  };
  HostBlock* host = nullptr;
  std::size_t proposals = 0;
  bool profile = false;

  ~Impl() {
    if (profile)
      std::fprintf(stderr, "inkling2 dflash2: proposal_blocks=%zu\n",
                   proposals);
    if (host)
      (void)hipHostFree(host);
    for (auto* pointer : allocations)
      (void)hipFree(pointer);
  }

  template<class T>
  T* Allocate(std::size_t count) {
    void* pointer = nullptr;
    Check(hipMalloc(&pointer, sizeof(T) * count), "allocate");
    allocations.push_back(pointer);
    return static_cast<T*>(pointer);
  }

  void AllocateScratch() {
    hidden = Allocate<float>(kInjectTile * kHidden);
    norm = Allocate<float>(kInjectTile * kHidden);
    key = Allocate<float>(kInjectTile * kKv);
    value = Allocate<float>(kInjectTile * kKv);
    filtered = Allocate<float>(kBlock * kHidden);
    coefficients = Allocate<float>(kBlock * kConvCoefficients);
    query = Allocate<float>(kBlock * kQuery);
    attention = Allocate<float>(kBlock * kQuery);
    update = Allocate<float>(kBlock * kHidden);
    gate = Allocate<float>(kBlock * kFeedForward);
    up = Allocate<float>(kBlock * kFeedForward);
    projected = Allocate<float>(Drafter::kMaxDraft * kSelectorRank);
    logits = Allocate<float>(Drafter::kMaxDraft * kVocabRows);
    const auto partial =
        Drafter::kMaxDraft * df::DFlashSelectorScratchElements(kTokenDomain);
    partial_scores = Allocate<float>(partial);
    partial_ids = Allocate<std::uint32_t>(partial);
    tokens = Allocate<std::uint32_t>(kBlock + 1);
    position = reinterpret_cast<int*>(tokens + kBlock);
    confidence = Allocate<float>(Drafter::kMaxDraft);
    uniforms = Allocate<float>(Drafter::kMaxDraft);
    attn_scratch =
        Allocate<float>(dsp::kDFlash2Heads * dsp::kDFlash2AttnSplits * kBlock *
                        (dsp::kHead + 2));
    Check(hipHostMalloc(reinterpret_cast<void**>(&host), sizeof(HostBlock)),
          "allocate pinned block");
  }

  void Project(hipStream_t stream, const Projection& p) {
    // 保存後に別のチャンク境界から作り直しても、入力特徴の丸めと積和を揃える。
    gpu::LaunchExactBf16GEMMFp32SmallBatch(p.weights, p.input, p.output, p.rows,
                                           p.output_width, p.input_width,
                                           stream);
  }

  void Convolve(hipStream_t stream, const DynamicConv& conv, unsigned side,
                const float* input) {
    if (side == 0)
      Project(stream, {conv.projection, input, coefficients, kBlock,
                       kConvCoefficients, kHidden});
    df::LaunchDFlashGroupedDynamicConv(input, coefficients, conv.base, filtered,
                                       kBlock, kHidden, kConvTaps, kConvGroup,
                                       side, stream);
  }
};

DFlash2::DFlash2() : impl_(std::make_unique<Impl>()) {}
DFlash2::~DFlash2() = default;

std::unique_ptr<DFlash2> DFlash2::Open(const std::string& path,
                                       const Drafter::Target& target) {
  if (target.vocab != kTokenDomain)
    throw std::invalid_argument(
        "inkling2 dflash2: unexpected target vocabulary");
  std::string why;
  const auto reader = core::GgufReader::OpenFile(path, &why);
  if (!reader)
    throw std::runtime_error("inkling2 dflash2: " + why);
  if (reader->GetMetadataString("general.architecture") != "inkling2_dflash2" ||
      reader->GetMetadataString("dflash2.source_revision") != kSourceRevision)
    throw std::invalid_argument(
        "inkling2 dflash2: convert the pinned BF16 checkpoint with "
        "tools/inkling2/convert_dflash2.py");
  std::unique_ptr<DFlash2> result(new DFlash2());
  auto& d = *result->impl_;
  d.allocations.reserve(110);
  d.target = target;
  const auto need = [&](std::string_view name,
                        std::initializer_list<std::uint64_t> shape) {
    const auto* t = reader->FindTensor(name);
    if (t == nullptr || t->type != core::GgmlType::kBF16 ||
        t->data == nullptr || !std::ranges::equal(t->dimensions, shape))
      throw std::invalid_argument("inkling2 dflash2: invalid BF16 tensor " +
                                  std::string(name));
    return t;
  };
  auto upload = gpu::WeightUpload::Create(reader->GetMappedRegions(), &why);
  if (!upload)
    throw std::runtime_error("inkling2 dflash2: weight upload: " + why);
  const auto matrix = [&](std::string_view name, std::uint64_t rows,
                          std::uint64_t columns) {
    const auto* t = need(name, {columns, rows});
    void* destination = d.Allocate<std::byte>(t->size_bytes);
    if (!upload->CopyMapped(t->data, t->size_bytes, destination, &why))
      throw std::runtime_error("inkling2 dflash2: weight upload: " + why);
    d.weight_bytes += t->size_bytes;
    return destination;
  };
  const auto small_tensor = [&](std::string_view name, const auto& dimensions) {
    const auto* t = need(name, dimensions);
    const auto elements = t->ElementCount();
    std::vector<float> data(elements);
    const auto* source = static_cast<const std::uint16_t*>(t->data);
    for (std::size_t i = 0; i < elements; ++i)
      data[i] =
          std::bit_cast<float>(static_cast<std::uint32_t>(source[i]) << 16U);
    auto* destination = d.Allocate<float>(elements);
    Check(hipMemcpy(destination, data.data(), elements * sizeof(float),
                    hipMemcpyHostToDevice),
          "vector upload");
    d.weight_bytes += elements * sizeof(float);
    return destination;
  };
  using Dimensions = std::initializer_list<std::uint64_t>;
  d.feature_projection = matrix("fc.weight", kHidden, Drafter::kFeatureFloats);
  d.feature_norm = small_tensor("hidden_norm.weight", Dimensions{kHidden});
  d.output_norm = small_tensor("norm.weight", Dimensions{kHidden});
  d.selector_projection = matrix("candidate_selector.hidden_projection.weight",
                                 kSelectorRank, kHidden);
  d.predecessor = matrix("candidate_selector.predecessor_codebook", kVocabRows,
                         kSelectorRank);
  d.successor = matrix("candidate_selector.successor_codebook", kVocabRows,
                       kSelectorRank);
  for (int i = 0; i < kLayers; ++i) {
    const std::string prefix = "layers." + std::to_string(i) + ".";
    d.layers[i] = {
        small_tensor(prefix + "input_layernorm.weight", Dimensions{kHidden}),
        small_tensor(prefix + "post_attention_layernorm.weight",
                     Dimensions{kHidden}),
        {small_tensor(prefix + "attention_conv.base_kernel",
                      Dimensions{kHidden, kConvTaps, 2}),
         matrix(prefix + "attention_conv.kernel_projection.weight",
                kConvCoefficients, kHidden)},
        {small_tensor(prefix + "mlp_conv.base_kernel",
                      Dimensions{kHidden, kConvTaps, 2}),
         matrix(prefix + "mlp_conv.kernel_projection.weight", kConvCoefficients,
                kHidden)},
        matrix(prefix + "self_attn.q_proj.weight", kQuery, kHidden),
        matrix(prefix + "self_attn.k_proj.weight", kKv, kHidden),
        matrix(prefix + "self_attn.v_proj.weight", kKv, kHidden),
        matrix(prefix + "self_attn.o_proj.weight", kHidden, kQuery),
        small_tensor(prefix + "self_attn.q_norm.weight",
                     Dimensions{dsp::kHead}),
        small_tensor(prefix + "self_attn.k_norm.weight",
                     Dimensions{dsp::kHead}),
        matrix(prefix + "mlp.gate_proj.weight", kFeedForward, kHidden),
        matrix(prefix + "mlp.up_proj.weight", kFeedForward, kHidden),
        matrix(prefix + "mlp.down_proj.weight", kHidden, kFeedForward),
    };
  }
  if (!upload->Finish(&why))
    throw std::runtime_error("inkling2 dflash2: weight upload: " + why);
  d.AllocateScratch();
  d.profile = std::getenv("GUFO_INKLING2_VERIFY_PROFILE") != nullptr;
  return result;
}

std::size_t DFlash2::weight_bytes() const {
  return impl_->weight_bytes;
}

void DFlash2::Inject(hipStream_t stream, const Drafter::Rows& rows,
                     std::span<const Drafter::InjectCapture> captures) {
  if (rows.n <= 0)
    return;
  auto& d = *impl_;
  auto& state = *rows.st;
  if (rows.pos0 > state.valid || rows.pos0 < state.first)
    state.first = rows.pos0;
  for (int offset = 0; offset < rows.n; offset += kInjectTile) {
    const int count = std::min(kInjectTile, rows.n - offset);
    const auto* features =
        rows.feats + static_cast<std::size_t>(offset) * Drafter::kFeatureFloats;
    const auto position = static_cast<int>(rows.pos0) + offset;
    d.Project(stream, {d.feature_projection, features, d.hidden, count, kHidden,
                       Drafter::kFeatureFloats});
    kk::RmsNorm(stream, d.hidden, kHidden, d.feature_norm, d.norm, kHidden,
                kHidden, count, kRmsEpsilon);
    for (int l = 0; l < kLayers; ++l) {
      const auto& layer = d.layers[l];
      d.Project(stream, {layer.key, d.norm, d.key, count, kKv, kHidden});
      d.Project(stream, {layer.value, d.norm, d.value, count, kKv, kHidden});
      dsp::KvStore(stream, {
                               .k = d.key,
                               .v = d.value,
                               .ldk = kKv,
                               .ldv = kKv,
                               .knorm = layer.key_norm,
                               .kc = static_cast<_Float16*>(state.k[l]),
                               .vc = static_cast<_Float16*>(state.v[l]),
                               .cap = static_cast<int>(state.cap[l]),
                               .pos0 = position,
                               .n = count,
                               .theta = kRopeTheta,
                               .eps = kRmsEpsilon,
                           });
    }
    for (const auto& capture : captures) {
      if (capture.dst && capture.row >= offset && capture.row < offset + count)
        kk::Copy(stream, d.norm + (capture.row - offset) * kHidden, capture.dst,
                 kHidden);
    }
    if (offset + count == rows.n)
      kk::Copy(stream, d.norm + (count - 1) * kHidden, state.f, kHidden);
  }
  state.valid = rows.pos0 + static_cast<std::size_t>(rows.n);
  state.f_pos = state.valid - 1;
}

void DFlash2::Propose(hipStream_t stream, Drafter::Request& request) {
  const int count = std::clamp(request.n, 0, Drafter::kMaxDraft);
  request.done = 0;
  if (count == 0)
    return;
  auto& d = *impl_;
  const auto& state = *request.st;
  auto& block = *d.host;
  block.inputs.fill(kMaskId);
  block.inputs.front() = static_cast<std::uint32_t>(request.anchor);
  block.inputs.back() = static_cast<std::uint32_t>(request.pos);
  Check(hipMemcpyAsync(d.tokens, block.inputs.data(), sizeof(block.inputs),
                       hipMemcpyHostToDevice, stream),
        "block inputs");
  kk::EmbedRows(stream, kk::kTQ8_0, d.target.token_embd, kHidden,
                reinterpret_cast<const int*>(d.tokens), kBlock, d.hidden,
                kHidden);
  kk::RmsNorm(stream, d.hidden, kHidden, d.target.token_embd_norm, d.hidden,
              kHidden, kHidden, kBlock, d.target.eps);
  for (int l = 0; l < kLayers; ++l) {
    const auto& layer = d.layers[l];
    kk::RmsNorm(stream, d.hidden, kHidden, layer.attention_norm, d.norm,
                kHidden, kHidden, kBlock, kRmsEpsilon);
    d.Convolve(stream, layer.attention_conv, 0, d.norm);
    d.Project(stream,
              {layer.query, d.filtered, d.query, kBlock, kQuery, kHidden});
    d.Project(stream, {layer.key, d.filtered, d.key, kBlock, kKv, kHidden});
    d.Project(stream, {layer.value, d.filtered, d.value, kBlock, kKv, kHidden});
    dsp::DFlash2QkNormRope(stream, d.query, d.key, layer.query_norm,
                           layer.key_norm, d.position, kRopeTheta, kRmsEpsilon);
    dsp::DFlash2Attn(stream, {.q = d.query,
                              .k = d.key,
                              .v = d.value,
                              .kc = static_cast<const _Float16*>(state.k[l]),
                              .vc = static_cast<const _Float16*>(state.v[l]),
                              .cap = static_cast<int>(state.cap[l]),
                              .pos = d.position,
                              .window = kWindow,
                              .first = static_cast<int>(state.first),
                              .ws = d.attn_scratch,
                              .out16 = nullptr,
                              .nsplits = dsp::kDFlash2AttnSplits,
                              .dflash2_out = d.attention});
    d.Project(stream, {layer.attention_out, d.attention, d.update, kBlock,
                       kHidden, kQuery});
    d.Convolve(stream, layer.attention_conv, 1, d.update);
    kk::Add(stream, d.hidden, d.filtered, d.hidden, kBlock * kHidden);
    kk::RmsNorm(stream, d.hidden, kHidden, layer.mlp_norm, d.norm, kHidden,
                kHidden, kBlock, kRmsEpsilon);
    d.Convolve(stream, layer.mlp_conv, 0, d.norm);
    d.Project(stream,
              {layer.gate, d.filtered, d.gate, kBlock, kFeedForward, kHidden});
    d.Project(stream,
              {layer.up, d.filtered, d.up, kBlock, kFeedForward, kHidden});
    df::LaunchDFlashSiLUMul(d.gate, d.up, kBlock * kFeedForward, stream);
    d.Project(stream,
              {layer.down, d.gate, d.update, kBlock, kHidden, kFeedForward});
    d.Convolve(stream, layer.mlp_conv, 1, d.update);
    kk::Add(stream, d.hidden, d.filtered, d.hidden, kBlock * kHidden);
  }
  const float* input = d.norm;
  kk::RmsNorm(stream, d.hidden + kHidden, kHidden, d.output_norm, d.norm,
              kHidden, kHidden, count, kRmsEpsilon);
  d.Project(stream, {d.selector_projection, input, d.projected, count,
                     kSelectorRank, kHidden});
  gpu::LaunchBatchedQuantGEMMFp32(core::GgmlType::kQ8_0, d.target.output, input,
                                  d.logits, count, kVocabRows, kHidden, stream);
  if (request.coupled) {
    std::copy_n(request.coupled->u, count, block.uniforms.begin());
    Check(hipMemcpyAsync(d.uniforms, block.uniforms.data(),
                         count * sizeof(float), hipMemcpyHostToDevice, stream),
          "selector uniforms");
  }
  const std::array sequences{df::DFlashSelectorSequence{
      .count = static_cast<std::uint32_t>(count),
      .temperature = request.coupled ? request.coupled->temperature : 0.0F,
      .sampling = {},
      .post_correction_softcap = kSelectorSoftcap}};
  df::LaunchDFlashSelectorBatch(
      d.logits, d.projected, d.predecessor, d.successor, d.tokens, d.confidence,
      d.partial_scores, d.partial_ids, request.coupled ? d.uniforms : nullptr,
      nullptr, nullptr, sequences, kTokenDomain, kSelectorRank,
      kSelectorCandidates, stream, kVocabRows);
  Check(hipMemcpyAsync(block.selected.data(), d.tokens + 1,
                       count * sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                       stream),
        "selector tokens");
  const bool read_confidence = request.confidence || request.more;
  if (read_confidence)
    Check(hipMemcpyAsync(block.confidence.data(), d.confidence,
                         count * sizeof(float), hipMemcpyDeviceToHost, stream),
          "selector probabilities");
  Check(hipStreamSynchronize(stream), "block synchronization");
  for (int i = 0; i < count; ++i) {
    request.out[i] = static_cast<std::int32_t>(block.selected[i]);
    if (request.confidence)
      request.confidence[i] = block.confidence[i];
    ++request.done;
    if (request.more && !(*request.more)(i + 1, block.confidence.data()))
      break;
  }
  if (d.profile)
    ++d.proposals;
}

}  // namespace gufo::models::inkling2
