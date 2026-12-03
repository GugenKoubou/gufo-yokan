// 固定版の W3X expert アーティファクトを検証し、GPU用の圧縮行に整える。
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/inkling2/expert_w3x_format.hpp"

namespace gufo::models::inkling2::w3x {

struct LayerEntry {
  std::string sha256;
  float gate_up_divisor;
  float down_divisor;
};

using LayerEntries = std::array<LayerEntry, kLayers>;

struct Matrix {
  std::vector<std::uint8_t> rows;
  std::array<float, kExperts> factors;
};

struct Layer {
  Matrix gate_up;
  Matrix down;
};

struct LayerInput {
  std::filesystem::path directory;
  int index;
  const LayerEntry& entry;
};

enum class RowLayout { kPacked3, kNvfp4 };

LayerEntries ReadManifest(const std::filesystem::path& directory);
/// 検証済みアーティファクトから、行の格納形式を選んでレイヤーを読み込む。
Layer ReadLayer(const LayerInput& input, RowLayout layout);

/// 有限のE4M3スケールを持つW3Xグループを、等価なNVFP4の一単位に並べる。
void PackNvfp4Group(std::span<const std::uint8_t, kGroupCodeBytes> codes,
                    std::uint8_t scale,
                    std::span<std::uint8_t, kNvfp4GroupBytes> output);

}  // namespace gufo::models::inkling2::w3x
