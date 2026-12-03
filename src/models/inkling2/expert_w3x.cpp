// 固定版 W3X アーティファクトからGPU用の重み行を作る。
#include "src/models/inkling2/expert_w3x.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::models::inkling2::w3x {
namespace {

constexpr std::string_view kManifestSha256 =
    "ee158f4095742d422ab66a9c6ad670c9eb0c39045d31099bc5b47b4f16472b86";
constexpr int kSafetensorsLengthBytes = 8;
constexpr int kMaxArtifactHeader = 64 * 1024;
constexpr int kChunkCodeBytes = 6;
constexpr int kChunkNibbleBytes = 8;
constexpr int kScaleBytes = 4;
constexpr int kFourCodeBits = 12;
constexpr std::uint32_t kFourCodeMask = (1u << kFourCodeBits) - 1;

constexpr auto MakeNibbleTable() {
  constexpr std::array kCodeToNibble{14u, 13u, 12u, 10u, 0u, 2u, 4u, 5u};
  std::array<std::uint32_t, kFourCodeMask + 1> table{};
  for (std::size_t bits = 0; bits < table.size(); ++bits) {
    for (int i = 0; i < 4; ++i)
      table[bits] |= kCodeToNibble[(bits >> (3 * i)) & 7] << (8 * i);
  }
  return table;
}

constexpr auto kNibbleTable = MakeNibbleTable();

[[noreturn]] void Fail(const std::filesystem::path& path, std::string_view why) {
  throw std::invalid_argument("inkling2 W3X: " + path.string() + ": " +
                              std::string(why) +
                              "; provide the pinned Paiton W3X v1 artifact");
}

std::string LayerFilename(int index) {
  return std::string(index < 10 ? "layer_0" : "layer_") +
         std::to_string(index) + ".safetensors";
}

platform::ReadOnlyMappedFile OpenPinnedFile(const std::filesystem::path& path,
                                          std::string_view digest) {
  std::string error;
  auto mapping = platform::ReadOnlyMappedFile::Open(path, &error);
  if (!mapping.valid())
    Fail(path, error);
  if (crypto::Sha256Hex({mapping.data(), mapping.size()}) != digest)
    Fail(path, "SHA-256 mismatch");
  return mapping;
}

const json::Value* Require(const json::Value& obj, const std::string& key,
                           const std::filesystem::path& path) {
  const auto* result = obj.find(key);
  if (!result)
    Fail(path, "missing field " + key);
  return result;
}

std::string_view BytesAsText(std::span<const std::uint8_t> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

json::Value Parse(std::span<const std::uint8_t> bytes,
                  const std::filesystem::path& path) {
  try {
    return json::parse(BytesAsText(bytes));
  } catch (const std::exception&) {
    Fail(path, "invalid JSON header");
  }
}

struct TensorSource {
  const std::filesystem::path& path;
  const json::Value& header;
  std::span<const std::uint8_t> payload;
};

struct TensorSpec {
  std::string key;
  std::string_view dtype;
  std::span<const int> shape;
  std::size_t element_bytes;
};

std::span<const std::uint8_t> ReadTensor(const TensorSource& source,
                                         const TensorSpec& spec) {
  const auto* tensor = Require(source.header, spec.key, source.path);
  const auto* shape = Require(*tensor, "shape", source.path);
  if (tensor->member_str("dtype") != spec.dtype || !shape->is_array() ||
      shape->size() != spec.shape.size())
    Fail(source.path, "invalid dtype or rank for " + spec.key);
  std::size_t bytes = spec.element_bytes;
  for (std::size_t dim = 0; dim < spec.shape.size(); ++dim) {
    if (shape->items()[dim].as_double(-1) != spec.shape[dim])
      Fail(source.path, "invalid shape for " + spec.key);
    bytes *= static_cast<std::size_t>(spec.shape[dim]);
  }
  const auto* offsets = Require(*tensor, "data_offsets", source.path);
  if (!offsets->is_array() || offsets->size() != 2)
    Fail(source.path, "invalid payload range for " + spec.key);
  const double first = offsets->items()[0].as_double(-1);
  const double last = offsets->items()[1].as_double(-1);
  if (!(0 <= first && first <= last && last <= source.payload.size()) ||
      first != std::trunc(first) || last != std::trunc(last) ||
      static_cast<std::size_t>(last - first) != bytes)
    Fail(source.path, "invalid payload range for " + spec.key);
  return source.payload.subspan(static_cast<std::size_t>(first), bytes);
}

struct MatrixSpec {
  bool gate;
  float divisor;
  RowLayout layout;
};

Matrix ReadMatrix(const TensorSource& source, MatrixSpec spec) {
  constexpr std::array kFactorShape{kExperts};
  const std::string key = spec.gate ? "w13." : "w2.";
  const int input = spec.gate ? kHidden : kFf;
  constexpr int kOutput = kHidden;
  const int nc = CodeBytes(input);
  const int ns = input / kGroup;
  const int nr = spec.layout == RowLayout::kPacked3 ? RowBytes(input) : Nvfp4RowBytes(input);
  const std::array code_shape{kExperts, kOutput, nc};
  const std::array scale_shape{kExperts, kOutput, ns};
  const auto factors = ReadTensor(source, {key + "factor", "F32", kFactorShape, 4});
  const auto codes = ReadTensor(source, {key + "codes", "U8", code_shape, 1});
  const auto scales = ReadTensor(source, {key + "scales", "U8", scale_shape, 1});
  Matrix matrix;
  std::memcpy(matrix.factors.data(), factors.data(), factors.size());
  // NVFP4由来のW3Xは元の行列aMax由来の係数と分母を別々に保存する。
  // MXFP8由来のW3Xの係数は展開値にそのまま掛ける。
  for (float& factor : matrix.factors)
    factor /= spec.divisor;
  if (!std::all_of(matrix.factors.begin(), matrix.factors.end(),
                   [](float x) { return std::isfinite(x) && x > 0.f; }) ||
      !std::all_of(scales.begin(), scales.end(), IsFiniteScale))
    Fail(source.path, "invalid scale or factor for " + key);
  matrix.rows.resize(static_cast<std::size_t>(kExperts) * kOutput * nr);
  for (int e = 0; e < kExperts; ++e) {
    const std::size_t base = static_cast<std::size_t>(e) * kOutput;
    for (int row = 0; row < kOutput; ++row) {
      const std::size_t from = base + (spec.gate ? GateUpSourceRow(row) : row);
      auto* to = matrix.rows.data() + (base + row) * nr;
      const auto* row_codes = codes.data() + from * nc;
      const auto* row_scales = scales.data() + from * ns;
      if (spec.layout == RowLayout::kPacked3) {
        std::memcpy(to, row_codes, nc);
        std::memcpy(to + nc, row_scales, ns);
      } else {
        for (int group = 0; group < ns; ++group) {
          PackNvfp4Group(
              std::span<const std::uint8_t, kGroupCodeBytes>(
                  row_codes + group * kGroupCodeBytes, kGroupCodeBytes),
              row_scales[group],
              std::span<std::uint8_t, kNvfp4GroupBytes>(
                  to + group * kNvfp4GroupBytes, kNvfp4GroupBytes));
        }
      }
    }
  }
  return matrix;
}

LayerEntry ReadLayerEntry(const json::Value& layer, const std::filesystem::path& path) {
  const auto digest = layer.member_str("sha256");
  if (digest.size() != 64)
    Fail(path, "invalid layer digest");
  const auto scale_source = layer.member_str("scale_source");
  if (scale_source == "mx3" && !layer.contains("denominator"))
    return {digest, 1.f, 1.f};
  if (scale_source != "e4m3")
    Fail(path, "unexpected scale source or denominator");
  const auto& denominator = *Require(layer, "denominator", path);
  const auto divisor = [&](const char* key) {
    const double value = denominator.member_double(key, -1);
    if (!(value > 0 && value <= std::numeric_limits<float>::max()))
      Fail(path, std::string("invalid quantization denominator for ") + key);
    return static_cast<float>(value);
  };
  return {digest, divisor("w13"), divisor("w2")};
}

}  // namespace

void PackNvfp4Group(std::span<const std::uint8_t, kGroupCodeBytes> codes,
                    std::uint8_t scale,
                    std::span<std::uint8_t, kNvfp4GroupBytes> output) {
  static_assert(std::endian::native == std::endian::little);
  // 負スケールの符号を各E2M1値へ移し、同じ絶対値を全サブグループに持たせる。
  std::fill_n(output.begin(), kScaleBytes, scale & 0x7f);
  const std::uint32_t sign = scale & 0x80 ? 0x88888888u : 0u;
  for (int chunk = 0; chunk < kScaleBytes; ++chunk) {
    const auto* src = codes.data() + chunk * kChunkCodeBytes;
    std::uint32_t low;
    std::uint16_t high;
    std::memcpy(&low, src, sizeof(low));
    std::memcpy(&high, src + sizeof(low), sizeof(high));
    const std::uint64_t bits = low | (static_cast<std::uint64_t>(high) << 32);
    // 前半8値を下位ニブル、後半8値を上位ニブルに格納する。
    const std::uint32_t pair[]{
        (kNibbleTable[bits & kFourCodeMask] |
         (kNibbleTable[(bits >> (2 * kFourCodeBits)) & kFourCodeMask] << 4)) ^ sign,
        (kNibbleTable[(bits >> kFourCodeBits) & kFourCodeMask] |
         (kNibbleTable[bits >> (3 * kFourCodeBits)] << 4)) ^ sign,
    };
    std::memcpy(output.data() + kScaleBytes + chunk * kChunkNibbleBytes, pair, sizeof(pair));
  }
}

LayerEntries ReadManifest(const std::filesystem::path& directory) {
  const auto path = directory / "manifest.json";
  const auto bytes = OpenPinnedFile(path, kManifestSha256);
  const auto manifest = Parse({bytes.data(), bytes.size()}, path);
  const auto* layers = Require(manifest, "layers", path);
  if (manifest.member_str("format") != "W3X" ||
      Require(manifest, "version", path)->as_double(-1) != 1 ||
      !layers->is_array() || layers->size() != kLayers)
    Fail(path, "unexpected manifest");
  LayerEntries entries;
  for (int i = 0; i < kLayers; ++i) {
    const auto& layer = layers->items()[i];
    if (Require(layer, "layer", path)->as_double(-1) != i ||
        layer.member_str("file") != LayerFilename(i) ||
        layer.member_str("format") != "w3" ||
        Require(layer, "factor_stride", path)->as_double(-1) != 0)
      Fail(path, "unexpected layer entry");
    entries[i] = ReadLayerEntry(layer, path);
  }
  return entries;
}

Layer ReadLayer(const LayerInput& input, RowLayout layout) {
  static_assert(std::endian::native == std::endian::little);
  if (layout != RowLayout::kPacked3 && layout != RowLayout::kNvfp4)
    throw std::invalid_argument("inkling2 W3X: unknown GPU row layout; use packed3 or nvfp4");
  const auto& entry = input.entry;
  if (input.index < 0 || input.index >= kLayers || entry.sha256.size() != 64 ||
      !std::isfinite(entry.gate_up_divisor) || entry.gate_up_divisor <= 0 ||
      !std::isfinite(entry.down_divisor) || entry.down_divisor <= 0)
    Fail(input.directory, "invalid layer index, digest or divisor");
  const auto path = input.directory / LayerFilename(input.index);
  const auto mapping = OpenPinnedFile(path, entry.sha256);
  const std::span bytes(mapping.data(), mapping.size());
  if (bytes.size() < kSafetensorsLengthBytes)
    Fail(path, "missing safetensors header size");
  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, bytes.data(), kSafetensorsLengthBytes);
  if (header_bytes == 0 || header_bytes > kMaxArtifactHeader ||
      header_bytes > bytes.size() - kSafetensorsLengthBytes)
    Fail(path, "invalid safetensors header size");
  const auto header = Parse(bytes.subspan(kSafetensorsLengthBytes, header_bytes), path);
  const auto* meta = Require(header, "__metadata__", path);
  if (meta->member_str("format") != "W3X" || meta->member_str("version") != "1" ||
      meta->member_str("factor_stride") != "0" ||
      meta->member_str("layer") != std::to_string(input.index))
    Fail(path, "unexpected safetensors layer metadata");
  const TensorSource source{path, header, bytes.subspan(kSafetensorsLengthBytes + header_bytes)};
  return {ReadMatrix(source, {true, entry.gate_up_divisor, layout}),
          ReadMatrix(source, {false, entry.down_divisor, layout})};
}

}  // namespace gufo::models::inkling2::w3x
