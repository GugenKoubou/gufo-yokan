// Paiton W3X の整数コード、FP8 スケール、gate/up 順の単体テスト。
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include "src/models/inkling2/expert_w3x.hpp"
#include "src/models/inkling2/hip/dense_w3.hpp"

namespace {

namespace w3 = gufo::models::inkling2::w3x;
namespace dense_w3 = gufo::models::inkling2::dense_w3;

template<std::size_t... Quad>
bool CheckDenseQuads(const dense_w3::Block& block, unsigned bits,
                     std::index_sequence<Quad...>) {
  return ((dense_w3::Expand<Quad>(block) == w3::ExpandFourCodes(bits)) && ...);
}

bool CheckDenseCodes() {
  for (unsigned bits = 0; bits < (1u << 12); ++bits) {
    const auto block = dense_w3::PackQuartets(
        1.0f, bits, bits, bits, bits, bits, bits, bits, bits);
    if (!CheckDenseQuads(block, bits, std::make_index_sequence<8>{}))
      return false;
  }
  const auto varied = dense_w3::PackQuartets(
      0.5f, 0x123, 0x456, 0x789, 0xabc, 0xdef, 0x012, 0x345, 0x678);
  return dense_w3::Expand<2>(varied) == w3::ExpandFourCodes(0x789) &&
         dense_w3::Expand<5>(varied) == w3::ExpandFourCodes(0x012) &&
         varied.scale == 0.5f && dense_w3::Bytes(32768, 2304) == 37748736;
}

bool CheckNvfp4Group(const std::array<std::uint32_t, 6>& words, unsigned byte) {
  std::array<std::uint8_t, w3::kGroupCodeBytes> codes;
  std::memcpy(codes.data(), words.data(), codes.size());
  std::array<std::uint8_t, w3::kNvfp4GroupBytes> nvfp4;
  const auto scale = static_cast<std::uint8_t>(byte);
  w3::PackNvfp4Group(codes, scale, nvfp4);
  constexpr std::array kE2M1{0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  for (int i = 0; i < w3::kGroup; ++i) {
    const int chunk = i / 16;
    const int lane = i % 16;
    const unsigned packed = nvfp4[4 + 8 * chunk + lane % 8];
    const unsigned code = lane >= 8 ? packed >> 4 : packed & 15;
    const float signed_weight = (code & 8 ? -1.f : 1.f) * kE2M1[code & 7];
    unsigned source = 0;
    for (int b = 0; b < 3; ++b) {
      const int bit = 3 * i + b;
      source |= ((codes[bit / 8] >> (bit % 8)) & 1u) << b;
    }
    const float expected = (static_cast<int>(source) - 4) * w3::DecodeScale(scale);
    if (nvfp4[chunk] != (scale & 0x7f) ||
        signed_weight * w3::DecodeScale(nvfp4[chunk]) != expected)
      return false;
  }
  return true;
}

bool CheckNvfp4Matrix(const w3::Matrix& packed, const w3::Matrix& nibble, int channels) {
  const int packed_stride = w3::RowBytes(channels);
  const int nvfp4_stride = w3::Nvfp4RowBytes(channels);
  constexpr int kRows = w3::kExperts * w3::kHidden;
  if (nibble.rows.size() != static_cast<std::size_t>(kRows) * nvfp4_stride ||
      packed.factors != nibble.factors)
    return false;
  // gate/upの切り替わりとexpertの切り替わりを含めて行順を照合する。
  constexpr std::array kSampleRows{0, w3::kFf, w3::kHidden, kRows - 1};
  for (const int sample : kSampleRows) {
    const auto* from = packed.rows.data() + static_cast<std::size_t>(sample) * packed_stride;
    const auto* to = nibble.rows.data() + static_cast<std::size_t>(sample) * nvfp4_stride;
    for (int group = 0; group < channels / w3::kGroup; ++group) {
      const std::span<const std::uint8_t, w3::kGroupCodeBytes> codes(
          from + group * w3::kGroupCodeBytes, w3::kGroupCodeBytes);
      std::array<std::uint8_t, w3::kNvfp4GroupBytes> expected;
      w3::PackNvfp4Group(codes, from[w3::CodeBytes(channels) + group], expected);
      if (std::memcmp(to + group * w3::kNvfp4GroupBytes, expected.data(), expected.size()))
        return false;
    }
  }
  return true;
}

double FirstRowL2(const w3::Matrix& weights, int input_channels) {
  // 先頭expertの1行、2量子化グループを独立に復号する。
  double sum = 0;
  for (int i = 0; i < 128; ++i) {
    const int bit = 3 * i;
    const int residue = bit % 8;
    unsigned code = weights.rows[bit / 8] >> residue;
    if (residue > 5)
      code |= unsigned(weights.rows[bit / 8 + 1]) << (8 - residue);
    const double weight = (static_cast<int>(code & 7) - 4) *
        double(w3::DecodeScale(weights.rows[w3::CodeBytes(input_channels) + i / w3::kGroup])) *
        weights.factors[0];
    sum += weight * weight;
  }
  return std::sqrt(sum);
}

bool ValidateArtifact(const char* directory) {
  const auto entries = w3::ReadManifest(directory);
  struct Reference {
    int layer;
    double gu;
    double down;
  };
  // 独立にGGUFの重みを展開した先頭128値のL2。量子化での差は許容し、
  // NVFP4由来層の分母欠落とMXFP8由来層への誤適用を検出する。
  constexpr std::array reference{
      Reference{0, .24733603, .34506634},
      Reference{19, .24005216, .30235867},
      Reference{20, .24362943, .33510382},
      Reference{23, .22614591, .35936333},
  };
  for (const auto& ref : reference) {
    const auto layer = w3::ReadLayer({directory, ref.layer, entries[ref.layer]},
                                    w3::RowLayout::kPacked3);
    const auto total = layer.gate_up.rows.size() + layer.down.rows.size();
    const std::size_t expected = static_cast<std::size_t>(w3::kExperts) *
        w3::kHidden * (w3::RowBytes(w3::kHidden) + w3::RowBytes(w3::kFf));
    if (total != expected)
      return false;
    const double gu_ratio = FirstRowL2(layer.gate_up, w3::kHidden) / ref.gu;
    const double down_ratio = FirstRowL2(layer.down, w3::kFf) / ref.down;
    std::printf("W3X pinned layer %d packed bytes=%zu L2 ratios gu=%.7f down=%.7f\n",
                ref.layer, total, gu_ratio, down_ratio);
    if (!(gu_ratio > 0.88 && gu_ratio < 1.12 &&
          down_ratio > 0.88 && down_ratio < 1.12))
      return false;
    if (ref.layer == 0 || ref.layer == 20) {
      const auto nibble = w3::ReadLayer({directory, ref.layer, entries[ref.layer]},
                                       w3::RowLayout::kNvfp4);
      if (!CheckNvfp4Matrix(layer.gate_up, nibble.gate_up, w3::kHidden) ||
          !CheckNvfp4Matrix(layer.down, nibble.down, w3::kFf)) {
        std::fputs("W3X repacked artifact rows or factors disagree with packed input\n", stderr);
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (!CheckDenseCodes()) {
    std::fputs("dense W3 block layout mismatch\n", stderr);
    return 1;
  }
  namespace w3 = gufo::models::inkling2::w3x;
  constexpr unsigned kFourCodes = 1 << 12;
  for (unsigned bits = 0; bits < kFourCodes; ++bits) {
    const auto bytes = w3::ExpandFourCodes(bits);
    for (unsigned code = 0; code < 4; ++code) {
      const int expected = static_cast<int>((bits >> (3 * code)) & 7) - 4;
      const auto raw = static_cast<std::uint8_t>(bytes >> (8 * code));
      if (std::bit_cast<std::int8_t>(raw) != expected) {
        std::fputs("W3X expansion disagrees with bit reference\n", stderr);
        return 1;
      }
    }
    // すべての12ビット値を、グループ内の異なる位置と符号でも確認する。
    const std::array<std::uint32_t, 6> sample{
        bits, bits * 104729u, bits * 65521u, bits * 524287u, bits, ~bits,
    };
    if (!CheckNvfp4Group(sample, 0x38) || !CheckNvfp4Group(sample, 0xb8)) {
      std::fputs("W3X NVFP4 group disagrees with independent E2M1 reference\n", stderr);
      return 1;
    }
  }
  std::array<std::uint32_t, 6> words{};
  for (unsigned i = 0; i < 64; ++i) {
    const unsigned bit = 3 * i, code = (i * 13 + i / 3) % 8;
    words[bit / 32] |= code << (bit % 32);
    if (bit % 32 > 29)
      words[bit / 32 + 1] |= code >> (32 - bit % 32);
  }
  for (int chunk = 0; chunk < 4; ++chunk) {
    const auto six = w3::ReadSixCodeBytes(words.data(), chunk);
    for (int lane = 0; lane < 16; ++lane) {
      const auto i = static_cast<unsigned>(16 * chunk + lane);
      if ((six >> (3 * lane) & 7) != (i * 13 + i / 3) % 8) {
        std::fputs("W3X chunk disagrees with cross-dword bit reference\n", stderr);
        return 1;
      }
    }
  }
  for (unsigned byte = 0; byte < 256; ++byte) {
    const int exponent = (byte >> 3) & 15;
    const int mantissa = byte & 7;
    const bool nan = exponent == 15 && mantissa == 7;
    if (nan != !w3::IsFiniteScale(static_cast<std::uint8_t>(byte))) {
      std::fputs("W3X scale finite classification mismatch\n", stderr);
      return 1;
    }
    if (nan)
      continue;
    const float expected = (byte < 128 ? 1.f : -1.f) *
                           (exponent == 0 ? std::ldexp(float(mantissa), -9)
                                          : std::ldexp(1.f + mantissa / 8.f, exponent - 7));
    if (std::bit_cast<std::uint32_t>(expected) !=
        std::bit_cast<std::uint32_t>(w3::DecodeScale(static_cast<std::uint8_t>(byte)))) {
      std::fputs("W3X scale disagrees with E4M3FN reference\n", stderr);
      return 1;
    }
    if (!CheckNvfp4Group(words, byte)) {
      std::fputs("W3X NVFP4 group disagrees with independent E2M1 reference\n", stderr);
      return 1;
    }
  }
  for (int row = 0; row < w3::kHidden; ++row) {
    const int source = w3::GateUpSourceRow(row);
    if ((source & 1) != (row < w3::kFf ? 0 : 1) ||
        source / 2 != row % w3::kFf) {
      std::fputs("W3X checkpoint gate/up row order mismatch\n", stderr);
      return 1;
    }
  }
  if (w3::RowBytes(w3::kHidden) != 900 || w3::RowBytes(w3::kFf) != 452 ||
      w3::Nvfp4RowBytes(w3::kHidden) != 1296 ||
      w3::Nvfp4RowBytes(w3::kFf) != 648) {
    std::fputs("W3X packed row byte count mismatch\n", stderr);
    return 1;
  }
  std::puts("W3X packing, scales and gate/up rows passed");
  if (argc == 2) {
    try {
      if (!ValidateArtifact(argv[1]))
        return 1;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "W3X artifact test: %s\n", error.what());
      return 1;
    }
  } else if (argc != 1) {
    std::fputs("usage: inkling2_w3x_test [artifact_directory]\n", stderr);
    return 2;
  }
  return 0;
}
