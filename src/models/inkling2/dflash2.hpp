// Inkling 2の主モデル特徴を入力とするDFlash2ブロックドラフタ。
#pragma once

#include <memory>
#include <span>
#include <string>

#include "src/models/inkling2/dspark.hpp"

namespace gufo::models::inkling2 {

// 空文字は設定ミスとして拒否し、未指定とoffは従来のドラフタ設定を使う。
[[nodiscard]] const char* ConfiguredDFlash2WeightPath();

class DFlash2 final {
public:
  static constexpr int kLayers = Drafter::kDFlash2Layers;
  static constexpr int kWindow = Drafter::kDFlash2Window;

  [[nodiscard]] static std::unique_ptr<DFlash2> Open(
      const std::string& path, const Drafter::Target& target);
  ~DFlash2();

  [[nodiscard]] std::size_t weight_bytes() const;

  // 確定済み特徴をオンデバイスで射影し、各層の局所K/Vリングへ書く。
  void Inject(hipStream_t stream, const Drafter::Rows& rows,
              std::span<const Drafter::InjectCapture> captures);
  // 全8位置の拡散ブロックを計算し、要求された長さまで候補を返す。
  void Propose(hipStream_t stream, Drafter::Request& request);

private:
  DFlash2();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::inkling2
