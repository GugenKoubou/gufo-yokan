// Shared loop-head artifact contract tests.
#include "src/models/inkling2/loop_head.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink = gufo::models::inkling2;

namespace {
using ink::LoopHeadArtifact;
using ink::LoopHeadFileBytes;
using ink::LoopHeadInputAt;
using ink::LoopHeadInputPart;
using ink::LoadLoopHeadArtifact;

void TestLoopInputRoutingPreservesArtifactLayout() {
  const auto first = LoopHeadInputAt(0);
  const auto last_feature = LoopHeadInputAt(ink::kLoopHeadFeatureWidth - 1);
  const auto first_anchor = LoopHeadInputAt(ink::kLoopHeadFeatureWidth);
  const auto last_anchor = LoopHeadInputAt(ink::kLoopHeadInputWidth - 1);
  assert(first.part == LoopHeadInputPart::kFeature && first.offset == 0);
  assert(last_feature.part == LoopHeadInputPart::kFeature &&
         last_feature.offset == ink::kLoopHeadFeatureWidth - 1);
  assert(first_anchor.part == LoopHeadInputPart::kAnchor &&
         first_anchor.offset == 0);
  assert(last_anchor.part == LoopHeadInputPart::kAnchor &&
         last_anchor.offset == ink::kLoopHeadAnchorWidth - 1);
}

std::filesystem::path TempPath(const std::string& suffix) {
  return std::filesystem::temp_directory_path() /
         ("gufo-loop-head-" + suffix + ".bin");
}

void WriteLe(std::ofstream& output, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8)
    output.put(static_cast<char>((value >> shift) & 0xffU));
}

void WriteArtifact(const std::filesystem::path& path,
                   const std::array<std::uint8_t, 32>& model_hash,
                   bool duplicate_vocab, bool truncate) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  assert(output.good());
  constexpr std::array<char, 8> magic{'G', 'U', 'F', 'O', 'M', 'H', '1', '\0'};
  output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  for (const std::uint32_t value :
       {1U, 9216U, 128U, 7U, 32768U, 32769U, 151936U, 0U})
    WriteLe(output, value);
  output.write(reinterpret_cast<const char*>(model_hash.data()),
               static_cast<std::streamsize>(model_hash.size()));

  for (std::uint32_t id = 0; id < 32768; ++id)
    WriteLe(output, duplicate_vocab && id == 1 ? 0U : id);
  const std::vector<char> payload(LoopHeadFileBytes() - 72 - 32768 * 4, 0);
  output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  output.close();
  if (truncate) {
    const auto size = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, size - 1);
  }
}

void TestLoadsValidatedArtifact() {
  const auto path = TempPath("valid");
  const std::array<std::uint8_t, 32> model_hash{};
  WriteArtifact(path, model_hash, false, false);
  const LoopHeadArtifact artifact = LoadLoopHeadArtifact(path, 151936, model_hash);
  assert(artifact.vocab_ids.size() == 32768);
  assert(artifact.input_weights.size() == 9216 * 128);
  assert(artifact.horizon_weights.size() == 7 * 128 * 128);
  assert(artifact.output_weights.size() == 32769 * 136);
  assert(artifact.target_vocab == 151936);
  std::filesystem::remove(path);
}

void TestRejectsDuplicateVocabularyIds() {
  const auto path = TempPath("duplicate-vocab");
  const std::array<std::uint8_t, 32> model_hash{};
  WriteArtifact(path, model_hash, true, false);
  bool rejected = false;
  try {
    (void)LoadLoopHeadArtifact(path, 151936, model_hash);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  std::filesystem::remove(path);
}

void TestRejectsModelMismatch() {
  const auto path = TempPath("model-mismatch");
  const std::array<std::uint8_t, 32> saved_hash{};
  std::array<std::uint8_t, 32> requested_hash{};
  requested_hash[0] = 1;
  WriteArtifact(path, saved_hash, false, false);
  bool rejected = false;
  try {
    (void)LoadLoopHeadArtifact(path, 151936, requested_hash);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  std::filesystem::remove(path);
}

void TestRejectsTruncatedArtifact() {
  const auto path = TempPath("truncated");
  const std::array<std::uint8_t, 32> model_hash{};
  WriteArtifact(path, model_hash, false, true);
  bool rejected = false;
  try {
    (void)LoadLoopHeadArtifact(path, 151936, model_hash);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  std::filesystem::remove(path);
}

void TestRejectsNonFiniteCalibration() {
  const auto path = TempPath("nonfinite-calibration");
  const std::array<std::uint8_t, 32> model_hash{};
  WriteArtifact(path, model_hash, false, false);
  constexpr std::streamoff kThresholdOffset =
      72 + 32768 * 4 + 9216 * 128 * 2 + 128 * 2 + 7 * 128 * 128 * 2 +
      7 * 128 * 2 + 32769 * 136 + 32769 * 2;
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(kThresholdOffset);
    file.put(static_cast<char>(0x00));
    file.put(static_cast<char>(0x7c));
  }
  bool rejected = false;
  try {
    (void)LoadLoopHeadArtifact(path, 151936, model_hash);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  std::filesystem::remove(path);
}
}  // namespace

int main() {
  TestLoopInputRoutingPreservesArtifactLayout();
  TestLoadsValidatedArtifact();
  TestRejectsDuplicateVocabularyIds();
  TestRejectsModelMismatch();
  TestRejectsTruncatedArtifact();
  TestRejectsNonFiniteCalibration();
}
