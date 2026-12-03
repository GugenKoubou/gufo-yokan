// Shared loop-head artifact layout and checked loader for Inkling 2.
// The artifact is optional and only supplies proposals; Engine::Verify remains
// the authority that decides which tokens are committed.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace gufo::models::inkling2 {

inline constexpr std::size_t kLoopHeadInputWidth = 9216;
inline constexpr std::size_t kLoopHeadFeatureWidth = 3 * 2304;
inline constexpr std::size_t kLoopHeadAnchorWidth =
    kLoopHeadInputWidth - kLoopHeadFeatureWidth;
inline constexpr std::size_t kLoopHeadRank = 128;
inline constexpr std::size_t kLoopHeadHorizons = 7;
inline constexpr std::size_t kLoopHeadVocabRows = 32768;
inline constexpr std::size_t kLoopHeadOtherClass = kLoopHeadVocabRows;
inline constexpr std::size_t kLoopHeadClasses = kLoopHeadVocabRows + 1;
inline constexpr std::size_t kLoopHeadQ8RowBytes = 136;

enum class LoopHeadInputPart : std::uint8_t { kFeature, kAnchor };

struct LoopHeadInputAddress {
  LoopHeadInputPart part;
  std::size_t offset;
};

#if defined(__HIPCC__)
#define GUFO_LOOP_HEAD_HD __host__ __device__
#else
#define GUFO_LOOP_HEAD_HD
#endif

/// Maps the serialized feature vector index to its original device buffer.
/// The first three loop states precede the anchor embedding in the artifact.
[[nodiscard]] GUFO_LOOP_HEAD_HD constexpr LoopHeadInputAddress
LoopHeadInputAt(std::size_t index) {
  return index < kLoopHeadFeatureWidth
             ? LoopHeadInputAddress{LoopHeadInputPart::kFeature, index}
             : LoopHeadInputAddress{LoopHeadInputPart::kAnchor,
                                    index - kLoopHeadFeatureWidth};
}

#undef GUFO_LOOP_HEAD_HD

/// All sizes are bytes; dense weights are IEEE F16, output rows are Q8_0.
[[nodiscard]] constexpr std::size_t LoopHeadFileBytes() {
  constexpr std::size_t kHeaderBytes = 72;
  constexpr std::size_t kVocabularyBytes = kLoopHeadVocabRows * 4;
  constexpr std::size_t kInputWeights = kLoopHeadInputWidth * kLoopHeadRank * 2;
  constexpr std::size_t kInputBias = kLoopHeadRank * 2;
  constexpr std::size_t kHorizonWeights =
      kLoopHeadHorizons * kLoopHeadRank * kLoopHeadRank * 2;
  constexpr std::size_t kHorizonBias = kLoopHeadHorizons * kLoopHeadRank * 2;
  constexpr std::size_t kOutputWeights =
      kLoopHeadClasses * kLoopHeadQ8RowBytes;
  constexpr std::size_t kOutputBias = kLoopHeadClasses * 2;
  constexpr std::size_t kConfidenceThresholds = kLoopHeadHorizons * 2;
  return kHeaderBytes + kVocabularyBytes + kInputWeights + kInputBias +
         kHorizonWeights + kHorizonBias + kOutputWeights + kOutputBias +
         kConfidenceThresholds;
}

struct LoopHeadArtifact {
  std::array<std::uint8_t, 32> model_hash{};
  std::uint32_t target_vocab = 0;
  std::vector<std::uint32_t> vocab_ids;
  std::vector<std::uint16_t> input_weights;
  std::vector<std::uint16_t> input_bias;
  std::vector<std::uint16_t> horizon_weights;
  std::vector<std::uint16_t> horizon_bias;
  std::vector<std::uint8_t> output_weights;
  std::vector<std::uint16_t> output_bias;
  std::vector<std::uint16_t> confidence_thresholds;
};

/// Loads and validates a version-1 loop-head artifact.
/// Throws with the failed contract when the file is malformed or belongs to
/// another model. `expected_hash` must be derived from the target GGUF.
[[nodiscard]] LoopHeadArtifact LoadLoopHeadArtifact(
    const std::filesystem::path& path, std::uint32_t target_vocab,
    const std::array<std::uint8_t, 32>& expected_hash);

}  // namespace gufo::models::inkling2
