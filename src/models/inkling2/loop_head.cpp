// Checked binary artifact loading for the optional shared loop-state head.
#include "src/models/inkling2/loop_head.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace gufo::models::inkling2 {
namespace {

constexpr std::array<char, 8> kMagic{'G', 'U', 'F', 'O', 'M', 'H', '1', '\0'};

std::uint32_t ReadU32(std::istream& input, const char* field) {
  std::array<unsigned char, 4> bytes{};
  if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
    throw std::runtime_error(std::string("loop-head artifact: truncated ") +
                             field + "; regenerate the artifact");
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8) |
         (static_cast<std::uint32_t>(bytes[2]) << 16) |
         (static_cast<std::uint32_t>(bytes[3]) << 24);
}

void ReadBytes(std::istream& input, std::vector<std::uint8_t>& output,
               std::size_t size, const char* field) {
  output.resize(size);
  if (!input.read(reinterpret_cast<char*>(output.data()),
                  static_cast<std::streamsize>(size)))
    throw std::runtime_error(std::string("loop-head artifact: truncated ") +
                             field + "; regenerate the artifact");
}

void ReadF16(std::istream& input, std::vector<std::uint16_t>& output,
             std::size_t count, const char* field) {
  output.resize(count);
  for (std::uint16_t& value : output) {
    std::array<unsigned char, 2> bytes{};
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
      throw std::runtime_error(std::string("loop-head artifact: truncated ") +
                               field + "; regenerate the artifact");
    value = static_cast<std::uint16_t>(bytes[0]) |
            (static_cast<std::uint16_t>(bytes[1]) << 8);
  }
}

bool IsFiniteF16(std::uint16_t bits) {
  return (bits & 0x7c00U) != 0x7c00U;
}

void RequireFiniteF16(const std::vector<std::uint16_t>& values,
                      const char* field) {
  if (!std::all_of(values.begin(), values.end(), IsFiniteF16))
    throw std::runtime_error(std::string("loop-head artifact: non-finite ") +
                             field + "; regenerate the artifact");
}

}  // namespace

LoopHeadArtifact LoadLoopHeadArtifact(
    const std::filesystem::path& path, std::uint32_t target_vocab,
    const std::array<std::uint8_t, 32>& expected_hash) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("loop-head artifact: cannot open " + path.string() +
                             "; check the configured path and permissions");
  input.seekg(0, std::ios::end);
  const std::streamoff file_size = input.tellg();
  if (file_size < 0 || static_cast<std::uint64_t>(file_size) !=
                           static_cast<std::uint64_t>(LoopHeadFileBytes()))
    throw std::runtime_error(
        "loop-head artifact: unexpected file size; regenerate it with the "
        "matching exporter");
  input.seekg(0, std::ios::beg);

  std::array<char, kMagic.size()> magic{};
  if (!input.read(magic.data(), static_cast<std::streamsize>(magic.size())) ||
      magic != kMagic)
    throw std::runtime_error(
        "loop-head artifact: invalid magic or truncated header; use a "
        "GUFOMH1 artifact");

  constexpr std::array<std::uint32_t, 8> kExpectedHeader{
      1, static_cast<std::uint32_t>(kLoopHeadInputWidth),
      static_cast<std::uint32_t>(kLoopHeadRank),
      static_cast<std::uint32_t>(kLoopHeadHorizons),
      static_cast<std::uint32_t>(kLoopHeadVocabRows),
      static_cast<std::uint32_t>(kLoopHeadClasses), 0, 0};
  for (std::size_t i = 0; i < kExpectedHeader.size(); ++i) {
    const std::uint32_t value = ReadU32(input, "dimension header");
    const std::uint32_t expected = i == 6 ? target_vocab : kExpectedHeader[i];
    if (value != expected)
      throw std::runtime_error(
          "loop-head artifact: incompatible header field " +
          std::to_string(i) + "; export for this model and head version");
  }

  LoopHeadArtifact artifact;
  artifact.target_vocab = target_vocab;
  if (!input.read(reinterpret_cast<char*>(artifact.model_hash.data()),
                  static_cast<std::streamsize>(artifact.model_hash.size())))
    throw std::runtime_error(
        "loop-head artifact: truncated model fingerprint; regenerate it");
  if (artifact.model_hash != expected_hash)
    throw std::runtime_error(
        "loop-head artifact: target model fingerprint mismatch; load the "
        "matching head artifact");

  artifact.vocab_ids.resize(kLoopHeadVocabRows);
  for (std::uint32_t& id : artifact.vocab_ids) {
    id = ReadU32(input, "vocabulary map");
    if (id >= target_vocab)
      throw std::runtime_error(
          "loop-head artifact: vocabulary id is outside target vocabulary; "
          "regenerate the map");
  }
  std::vector<std::uint32_t> sorted_ids = artifact.vocab_ids;
  std::sort(sorted_ids.begin(), sorted_ids.end());
  if (std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) !=
      sorted_ids.end())
    throw std::runtime_error(
        "loop-head artifact: duplicate vocabulary ids; regenerate the map");

  ReadF16(input, artifact.input_weights, kLoopHeadInputWidth * kLoopHeadRank,
          "input weights");
  ReadF16(input, artifact.input_bias, kLoopHeadRank, "input bias");
  ReadF16(input, artifact.horizon_weights,
          kLoopHeadHorizons * kLoopHeadRank * kLoopHeadRank,
          "horizon weights");
  ReadF16(input, artifact.horizon_bias, kLoopHeadHorizons * kLoopHeadRank,
          "horizon bias");
  ReadBytes(input, artifact.output_weights,
            kLoopHeadClasses * kLoopHeadQ8RowBytes, "output weights");
  ReadF16(input, artifact.output_bias, kLoopHeadClasses, "output bias");
  ReadF16(input, artifact.confidence_thresholds, kLoopHeadHorizons,
          "confidence thresholds");
  RequireFiniteF16(artifact.input_weights, "input weights");
  RequireFiniteF16(artifact.input_bias, "input bias");
  RequireFiniteF16(artifact.horizon_weights, "horizon weights");
  RequireFiniteF16(artifact.horizon_bias, "horizon bias");
  RequireFiniteF16(artifact.output_bias, "output bias");
  RequireFiniteF16(artifact.confidence_thresholds, "confidence thresholds");
  if (std::any_of(artifact.confidence_thresholds.begin(),
                  artifact.confidence_thresholds.end(),
                  [](std::uint16_t bits) {
                    return (bits & 0x8000U) != 0 || bits > 0x3c00U;
                  }))
    throw std::runtime_error(
        "loop-head artifact: confidence threshold is outside [0, 1]; "
        "regenerate calibration");
  for (std::size_t row = 0; row < kLoopHeadClasses; ++row) {
    for (std::size_t block = 0; block < 4; ++block) {
      const std::size_t offset = row * kLoopHeadQ8RowBytes + block * 34;
      const std::uint16_t scale =
          static_cast<std::uint16_t>(artifact.output_weights[offset]) |
          (static_cast<std::uint16_t>(artifact.output_weights[offset + 1])
           << 8);
      if (!IsFiniteF16(scale))
        throw std::runtime_error(
            "loop-head artifact: non-finite output scale; regenerate weights");
    }
  }
  if (input.peek() != std::char_traits<char>::eof())
    throw std::runtime_error(
        "loop-head artifact: trailing bytes; regenerate with the matching "
        "exporter");
  return artifact;
}

}  // namespace gufo::models::inkling2
