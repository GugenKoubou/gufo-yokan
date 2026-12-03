#include "src/models/inkling2/state_layout.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <shared_mutex>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/full_kv_layout.hpp"
#include "src/models/inkling2/hip/fast.hpp"

namespace gufo::models::inkling2 {

StateLayout::StateLayout(const Inkling2Config& c, std::uint32_t ring_rows,
                         bool drafter, bool canonical_e4m3, bool dflash2,
                         bool key_summary)
    : ring_rows_(ring_rows),
      logits_bytes_(std::size_t{c.n_vocab_text} * 4),
      vocab_(c.n_vocab_text),
      drafter_(drafter) {
  if (ring_rows < kWindowRows + kRowsPerChunk - 1)
    throw std::invalid_argument(
        "inkling2: sliding-window ring smaller than a checkpoint keeps");
  const auto add = [&](Part part, cache::ComponentKind kind, std::size_t row,
                       std::size_t state, std::uint32_t visit, bool global) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    cache::ComponentDescriptor d;
    d.id = {id};
    d.layout_version = row == kFullKvE4m3RowBytes ? kFullKvE4m3LayoutVersion : 1;
    d.kind = kind;
    d.row_bytes = row;
    d.rows_per_chunk = part == Part::kKeySummary
        ? 65536 / fast::kSparseKvSummaryBytesPerBlock : row ? kRowsPerChunk : 0;
    d.state_bytes = state;
    if (kind == cache::ComponentKind::kWindowRows)
      d.window_rows = dflash2 && visit >= kVisits ? Drafter::kDFlash2Window : kWindowRows;
    components_.push_back({d, part, visit, global});
  };
  add(Part::kMeta, cache::ComponentKind::kPrivateState, 0, kMetaBytes, 0,
      false);
  add(Part::kLogits, cache::ComponentKind::kPrivateState, 0, logits_bytes_, 0,
      false);
  add(Part::kConv, cache::ComponentKind::kPrivateState, 0, kConvBytes, 0,
      false);
  for (std::uint32_t v = 0; v < kVisits; ++v) {
    const bool global = c.global_layer[c.PhysOfVisit(v)];
    const auto kind = global ? cache::ComponentKind::kAppendRows
                             : cache::ComponentKind::kWindowRows;
    const auto row_bytes = global && canonical_e4m3 ? kFullKvE4m3RowBytes : kKvRowBytes;
    add(Part::kKey, kind, row_bytes, 0, v, global);
    add(Part::kValue, kind, row_bytes, 0, v, global);
  }
  if (drafter) {
    add(Part::kDraftF, cache::ComponentKind::kPrivateState, 0, kDraftFBytes, 0,
        false);
    const std::uint32_t layers = dflash2 ? Drafter::kDFlash2Layers : kDraftLayers;
    for (std::uint32_t l = 0; l < layers; ++l) {
      const bool global = !dflash2 && !Drafter::WindowLayer(static_cast<int>(l));
      const auto kind = global ? cache::ComponentKind::kAppendRows
                               : cache::ComponentKind::kWindowRows;
      add(Part::kKey, kind, kKvRowBytes, 0, kVisits + l, global);
      add(Part::kValue, kind, kKvRowBytes, 0, kVisits + l, global);
    }
  }
  if (key_summary)
    for (std::uint32_t v = 0; v < kVisits; ++v)
      if (c.global_layer[c.PhysOfVisit(v)])
        add(Part::kKeySummary, cache::ComponentKind::kAppendRows,
            fast::kSparseKvSummaryBytesPerBlock, 0, v, true);
}

cache::Rows StateLayout::ComponentRows(const StateComponent& c, cache::Rows tokens) {
  return c.part == Part::kKeySummary ? tokens / fast::kSparseKvBlock : tokens;
}

cache::Rows StateLayout::WindowRingRows(const StateComponent& component) const {
  return ring_rows_ - kWindowRows + component.descriptor.window_rows;
}

const StateComponent& StateLayout::Component(cache::ComponentId id) const {
  if (id.value == 0 || id.value > components_.size())
    throw std::invalid_argument("invalid Inkling 2 component id");
  return components_[id.value - 1];
}

std::vector<cache::ComponentPosition> StateLayout::Positions(
    std::size_t position) const {
  std::vector<cache::ComponentPosition> p;
  p.reserve(components_.size());
  for (const auto& c : components_)
    p.push_back({c.descriptor.id, ComponentRows(c, position)});
  return p;
}

std::pair<cache::Rows, cache::Rows> StateLayout::RestoreRange(
    const cache::ComponentDescriptor& d, cache::Rows position) {
  if (d.kind == cache::ComponentKind::kPrivateState)
    return {0, d.state_bytes};
  return {cache::FirstChunkRow(d, position), position};
}

std::vector<cache::BackingClass> StateLayout::BackingPlan(
    std::size_t ram) const {
  // Rows, private frontiers and tails share the same committed pages (as the
  // in-tree continuation layouts): one class of 64 KiB pages, 90% of the RAM
  // budget.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t StateLayout::PrivateBytes() const {
  std::size_t b = 0;
  for (const auto& c : components_)
    b += c.descriptor.state_bytes;
  return b;
}

std::size_t StateLayout::CheckpointBytes(std::size_t position) const {
  std::size_t b = PrivateBytes();
  for (const auto& c : components_) {
    if (c.descriptor.kind == cache::ComponentKind::kPrivateState)
      continue;
    const auto [first, end] = RestoreRange(c.descriptor, ComponentRows(c, position));
    b += (end - first) * c.descriptor.row_bytes;
  }
  return b;
}

std::size_t StateLayout::SessionBytes(std::uint32_t context) const {
  std::size_t b = kConvBytes + (drafter_ ? kDraftFBytes : 0);
  for (const auto& c : components_)
    if (HasRows(c.descriptor.kind))
      b += c.descriptor.row_bytes * (c.global ? ComponentRows(c, context)
                                             : WindowRingRows(c));
  return b;
}

// ---------------------------------------------------------------------------------------------
// SessionStateAccess: the one place that knows the Session buffer layout.
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    // Clear it: the next launch check on this thread would report it.
    (void)hipGetLastError();
    throw std::runtime_error(std::string("inkling2 state copy: ") + what +
                             ": " + hipGetErrorString(e));
  }
}
// The cache's host buffers can be adjacent registrations, and HIP rejects a
// copy whose host range spans two; the core snapshot copies split there. They
// queue on the engine's default stream, so wait for them (after a failed
// submission too: callers reuse the buffers once a copy returns).
void Settle(hipError_t submitted, const char* what) {
  const hipError_t settled = hipStreamSynchronize(nullptr);
  Check(submitted != hipSuccess ? submitted : settled, what);
}
}  // namespace

SessionStateAccess::Stream SessionStateAccess::RowStream(const Session& s,
                                                         std::uint32_t visit,
                                                         bool value) {
  if (visit >= kVisits) {
    const std::uint32_t l = visit - kVisits;
    const std::uint32_t layers = s.draft_.dflash2 ? Drafter::kDFlash2Layers : kDraftLayers;
    if (l >= layers || s.draft_.k[l] == nullptr)
      throw std::invalid_argument("inkling2: no drafter layer for the visit");
    return {value ? s.draft_.v[l] : s.draft_.k[l], s.draft_.cap[l], kKvRowBytes,
            !s.draft_.dflash2 && !Drafter::WindowLayer(static_cast<int>(l))};
  }
  const auto& sl = s.slots_.at(visit);
  return {value ? sl.v : sl.k, sl.rows, sl.row_bytes, sl.global};
}

std::size_t SessionStateAccess::Position(const Session& s) {
  return s.pos_;
}
bool SessionStateAccess::Global(const Session& s, std::uint32_t v) {
  return RowStream(s, v, false).global;
}
std::uint32_t SessionStateAccess::RingRows(const Session& s, std::uint32_t v) {
  const auto st = RowStream(s, v, false);
  return st.global ? 0 : static_cast<std::uint32_t>(st.rows);
}
bool SessionStateAccess::HasLogits(const Session& s) {
  return s.logits_stale_ || !s.logits_.empty();
}
void SessionStateAccess::LogitsOut(const Session& s, std::byte* dst,
                                   std::size_t bytes) {
  (void)s.logits();  // copies device-held logits
  if (s.logits_.size() * 4 != bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  std::memcpy(dst, s.logits_.data(), bytes);
}

void SessionStateAccess::RowsOut(const Session& s, std::uint32_t visit,
                                 bool value, cache::Rows first, cache::Rows end,
                                 std::byte* dst) {
  const auto sl = RowStream(s, visit, value);
  const auto* base = static_cast<const std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring && end > sl.rows)
    throw std::invalid_argument("inkling2: row range beyond capacity");
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  if (visit >= kVisits && first < end)
    Drafter::FinishDeferredKv(s.draft_);
  while (first < end && copied == hipSuccess) {
    const std::size_t slot_row = ring ? first % sl.rows : first;
    const std::size_t n =
        ring ? std::min<std::size_t>(end - first, sl.rows - slot_row)
             : end - first;
    copied = hip::CopySnapshotToHost(dst, base + slot_row * sl.row_bytes,
                                     n * sl.row_bytes, nullptr);
    dst += n * sl.row_bytes;
    first += n;
  }
  Settle(copied, "rows out");
}

void SessionStateAccess::RowsIn(Session& s, std::uint32_t visit, bool value,
                                cache::Rows first, cache::Rows end,
                                const std::byte* src) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.InvalidatePackedKv();
  s.sparse_kv_generation_ = 0;
  s.draft_.first = 0;
  s.draft_.loop_pos = static_cast<std::size_t>(-1);
  const auto sl = RowStream(s, visit, value);
  if (value && visit < kVisits)
    s.InvalidatePrefillVFrom(s.slots_.at(visit), first);
  if (visit < kVisits && s.slots_[visit].global &&
      ((!value && s.slots_[visit].key_summary) || (value && s.slots_[visit].far_v8)))
    s.InvalidateKeySummaryFrom(s.slots_[visit], first);
  auto* base = static_cast<std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring) {
    if (end > sl.rows)
      throw std::invalid_argument("inkling2: row range beyond capacity");
    s.EnsureRows(end);  // BeginRestore made the pages private
  }
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Drafter::DiscardDeferredKv(s.draft_);
  while (first < end && copied == hipSuccess) {
    const std::size_t slot_row = ring ? first % sl.rows : first;
    const std::size_t n =
        ring ? std::min<std::size_t>(end - first, sl.rows - slot_row)
             : end - first;
    copied = hip::CopySnapshotToDevice(base + slot_row * sl.row_bytes, src,
                                       n * sl.row_bytes, nullptr);
    src += n * sl.row_bytes;
    first += n;
  }
  Settle(copied, "rows in");
}

void SessionStateAccess::ReadKeySummaries(Session& s, std::uint32_t visit,
                                          cache::Rows first, cache::Rows end,
                                          std::byte* dst) {
  auto& slot = s.slots_.at(visit);
  if (slot.key_summary == nullptr || end > slot.rows / fast::kSparseKvBlock || first > end)
    throw std::invalid_argument("inkling2: invalid K summary capture range");
  const auto bytes = fast::kSparseKvSummaryBytesPerBlock;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  if (end > static_cast<cache::Rows>(slot.key_summary_blocks)) {
    fast::AttnArgs args{};
    args.slot = static_cast<const fast::SlotEntry*>(s.tbl_) + visit;
    fast::BuildSparseKvSummaries(nullptr, args, slot.key_summary, slot.key_summary_blocks,
                                 static_cast<int>(end) - slot.key_summary_blocks);
  }
  Settle(hip::CopySnapshotToHost(
      dst, static_cast<const std::byte*>(slot.key_summary) + first * bytes,
      (end - first) * bytes, nullptr), "K summary capture");
  slot.key_summary_blocks = std::max(slot.key_summary_blocks, static_cast<int>(end));
}

void SessionStateAccess::WriteKeySummaries(Session& s, std::uint32_t visit,
                                           cache::Rows first, cache::Rows end,
                                           const std::byte* src) {
  auto& slot = s.slots_.at(visit);
  if (slot.key_summary == nullptr || end > slot.rows / fast::kSparseKvBlock || first > end)
    throw std::invalid_argument("inkling2: invalid K summary restore range");
  const auto bytes = fast::kSparseKvSummaryBytesPerBlock;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToDevice(static_cast<std::byte*>(slot.key_summary) + first * bytes,
                                   src, (end - first) * bytes, nullptr), "K summary restore");
}

void SessionStateAccess::PublishKeySummaries(Session& s, std::size_t position) {
  for (auto& slot : s.slots_)
    if (slot.key_summary != nullptr)
      slot.key_summary_blocks = static_cast<int>(position / fast::kSparseKvBlock);
}

std::span<const std::byte> SessionStateAccess::RowsView(const Session& s,
                                                        std::uint32_t visit,
                                                        bool value,
                                                        cache::Rows first,
                                                        cache::Rows end) {
  const auto sl = RowStream(s, visit, value);
  if (!sl.global || first > end || end > sl.rows)
    return {};
  if (visit >= kVisits && first < end &&
      (s.draft_.deferred_kv.owner != nullptr ||
       s.draft_.deferred_prefill_window.owner != nullptr)) {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Drafter::FinishDeferredKv(s.draft_);
  }
  const auto* base = static_cast<const std::byte*>(sl.base);
  return {base + first * sl.row_bytes, (end - first) * sl.row_bytes};
}

void SessionStateAccess::PrepareRestore(Session& s, std::size_t rows) {
  s.PrepareRestore(rows);
}

void SessionStateAccess::DeviceBytesOut(const void* src, std::size_t n,
                                        std::byte* dst) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToHost(dst, src, n, nullptr), "checkpoint out");
}

void SessionStateAccess::ConvVisitOut(const Session& s, std::uint32_t visit,
                                      std::size_t inner, std::size_t n,
                                      std::byte* dst) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(
      hip::CopySnapshotToHost(
          dst,
          reinterpret_cast<const std::byte*>(s.slots_.at(visit).conv) + inner,
          n, nullptr),
      "conv out");
}
void SessionStateAccess::ConvVisitIn(Session& s, std::uint32_t visit,
                                     std::size_t inner, std::size_t n,
                                     const std::byte* src) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.draft_.first = 0;
  s.draft_.loop_pos = static_cast<std::size_t>(-1);
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Drafter::DiscardDeferredKv(s.draft_);
  Settle(hip::CopySnapshotToDevice(
             reinterpret_cast<std::byte*>(s.slots_.at(visit).conv) + inner, src,
             n, nullptr),
         "conv in");
}
void SessionStateAccess::SetFrontier(Session& s, std::size_t position,
                                     const float* logits, std::size_t n) {
  if (position != s.pos_)
    s.draft_.loop_pos = static_cast<std::size_t>(-1);
  if (position < s.pos_)
    for (auto& slot : s.slots_) {
      s.InvalidatePrefillVFrom(slot, position);
      s.InvalidateKeySummaryFrom(slot, position);
    }
  s.pos_ = position;
  // A restore replaces the committed frontier rather than advancing an
  // outstanding verification, including any device-applied prefix.
  s.verify_rows_ = 0;
  s.verify_row0_ = 0;
  s.verify_gpu_keep_ = 0;
  s.InvalidatePackedKv();
  s.sparse_kv_generation_ = 0;
  // The DSpark context of a shorter prefix stays valid; a restore (RowsIn /
  // ConvVisitIn) already dropped it.
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Drafter::TruncateDeferredKv(s.draft_, std::min(s.draft_.valid, position));
  }
  s.draft_.valid = std::min(s.draft_.valid, position);
  if (s.draft_.first > s.draft_.valid)
    s.draft_.first = s.draft_.valid = 0;
  if (logits != nullptr)
    s.logits_.assign(logits, logits + n);
  else
    s.logits_.clear();
  s.logits_stale_ = false;
}
void SessionStateAccess::SetHooks(Session& s, SessionHooks* h) {
  s.hooks_ = h;
}

void SessionStateAccess::DraftOut(const Session& s, StateMeta& m) {
  if (s.draft_.f == nullptr)
    return;
  m.draft_first = s.draft_.first;
  m.draft_valid = s.draft_.valid;
  m.draft_f_pos = s.draft_.f_pos;
}
void SessionStateAccess::DraftFOut(const Session& s, std::size_t inner,
                                   std::size_t n, std::byte* dst) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to capture");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(hip::CopySnapshotToHost(
             dst, reinterpret_cast<const std::byte*>(s.draft_.f) + inner, n,
             nullptr),
         "draft out");
}
void SessionStateAccess::DraftFIn(Session& s, std::size_t inner, std::size_t n,
                                  const std::byte* src) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to restore");
  s.draft_.valid = 0;
  s.draft_.first = 0;
  s.draft_.loop_pos = static_cast<std::size_t>(-1);
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Drafter::DiscardDeferredKv(s.draft_);
  Settle(hip::CopySnapshotToDevice(
             reinterpret_cast<std::byte*>(s.draft_.f) + inner, src, n, nullptr),
         "draft in");
}
void SessionStateAccess::DraftIn(Session& s, const StateMeta& m) {
  // Only a context that reaches the frontier: rows a window still holds and
  // the Markov vector of the last token. Anything else restarts at the
  // frontier, as before.
  s.draft_.first = s.draft_.valid = 0;
  if (s.draft_.deferred_kv.owner != nullptr ||
      s.draft_.deferred_prefill_window.owner != nullptr) {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Drafter::DiscardDeferredKv(s.draft_);
  }
  s.draft_.f_pos = static_cast<std::size_t>(-1);
  s.draft_.loop_pos = static_cast<std::size_t>(-1);
  if (s.draft_.f == nullptr || m.draft_valid != s.pos_ ||
      m.draft_first > m.draft_valid || s.pos_ == 0 ||
      m.draft_f_pos != s.pos_ - 1)
    return;
  s.draft_.first = static_cast<std::size_t>(m.draft_first);
  s.draft_.valid = static_cast<std::size_t>(m.draft_valid);
  s.draft_.f_pos = static_cast<std::size_t>(m.draft_f_pos);
}

}  // namespace gufo::models::inkling2
