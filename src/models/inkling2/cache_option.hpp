// IFCACHE・MEMの真偽値設定を読み取る。
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::models::inkling2 {

inline constexpr char kGpuGreedyCommitOption[] =
    "GUFO_INKLING2_IFCACHE_GPU_GREEDY_COMMIT";

inline bool IsCacheOptionEnabled(const char* name, bool default_enabled) {
  const char* value = std::getenv(name);
  if (value == nullptr)
    return default_enabled;
  const std::string_view option(value);
  if (option == "1")
    return true;
  if (option == "0" || option == "off")
    return false;
  throw std::invalid_argument(std::string(name) + " must be 1, 0 or off");
}

}  // namespace gufo::models::inkling2
