// Gufo text runner for Inkling 2 Mini: component cache (cache_adapter.*,
// state_layout.*) with prefix reuse, RAM and disk cache, --sessions N with
// per-session memory claims, layered prefill, batched decode across sessions.
// Speculative decoding: DSpark (--dspark-model), verified exactly (see
// DecodeStep).
//
// M5: image input. The mmproj (--mmproj) is encoded by VisionEncoder; the
// prompt carries <|content_image|>, one placeholder token per image row,
// <|end_message|>, and Prefill injects the rows in place of the placeholders'
// embeddings (Engine::Forward InputRows). The cache identity carries the
// content hash of every image.
#include "src/models/inkling2/runner.hpp"
#include "src/models/inkling2/cache_option.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/models/inkling2/cache_adapter.hpp"
#include "src/models/inkling2/copy_period.hpp"
#include "src/models/inkling2/copy_ramp.hpp"
#include "src/models/inkling2/copy_verify_policy.hpp"
#include "src/models/inkling2/dspark_policy.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/dflash2.hpp"
#include "src/models/inkling2/edit_copy.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/image_cache.hpp"
#include "src/models/inkling2/sparse_kv_policy.hpp"
#include "src/models/inkling2/prefill_pass_layout.hpp"
#include "src/models/inkling2/text/gguf_meta.hpp"
#include "src/models/inkling2/text/gufo_adapter.hpp"
#include "src/models/inkling2/vision/vision_encoder.hpp"

namespace gufo::models::inkling2 {
namespace {

namespace g = ::gufo::ext;
namespace ga = ::inkling2::text::gufo_adapter;

constexpr std::string_view kStateAbi = "inkling2-hip-m2-v2";
/// Layer groups one pass may be split into (48 visits; the host caps it by pass
/// length).
constexpr std::size_t kMaxLayerGroups = 16;
constexpr std::string_view kModelId = "inkling-2-mini";

// 比較用に複写候補だけを無効化する。DSpark の提案・検証は維持する。
bool IsPromptCopyEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("GUFO_INKLING2_PROMPT_COPY");
    return value == nullptr || std::string_view(value) != "off";
  }();
  return enabled;
}

struct Inkling2PromptContext;

bool SparseKvTextOnly() {
  static const bool enabled =
      IsCacheOptionEnabled("GUFO_INKLING2_APPROX_DECODE_KV_TEXT_ONLY", true);
  return enabled;
}

bool IsSparseTextArOnly() {
  static const bool enabled =
      IsCacheOptionEnabled("GUFO_INKLING2_APPROX_DECODE_SPARSE_TEXT_AR_ONLY", false);
  return enabled;
}

bool CanCompareSparseTextArCost(const Engine& engine) {
  return IsSparseTextArOnly() && engine.sparse_decode_kv_budget() != 0 &&
         engine.sparse_decode_only_with_verify() && !engine.sparse_decode_mandatory_enabled();
}

bool IsEditCopyBoundaryWidthEnabled() {
  static const bool enabled =
      IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_BOUNDARY_WIDTH", false);
  return enabled;
}

bool IsAdaptiveSparseEnabled() {
  static const bool enabled =
      IsCacheOptionEnabled("GUFO_INKLING2_APPROX_DECODE_SPARSE_ADAPTIVE", false);
  return enabled;
}

std::optional<int> ConfiguredDsparkDraftCap() {
  static const auto cap = [] {
    const char* value = std::getenv("GUFO_INKLING2_DSPARK_DRAFT_CAP");
    return ParseDsparkDraftCap(value ? value : "off");
  }();
  return cap;
}

bool IsDsparkCostWidthEnabled() {
  static const bool enabled =
      IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_COST_WIDTH", false);
  return enabled;
}

struct DsparkWidthTrace {
  std::array<unsigned, Drafter::kMaxDraft + 1> requested{}, verified{};

  void Report() const {
    std::fprintf(stderr, "inkling2 dspark-width");
    for (std::size_t n = 0; n < requested.size(); ++n)
      std::fprintf(stderr, " requested%zu=%u verified%zu=%u", n, requested[n],
                   n, verified[n]);
    std::fputc('\n', stderr);
  }
};

void ReportAdaptiveSparse(const AdaptiveSparseControl& policy) {
  std::fprintf(stderr,
               "inkling2 sparse-adaptive summary pauses=%u sparse_steps=%u "
               "probes=%u copy_interruptions=%u sparse_ms=%.3f\n",
               policy.pauses, policy.sparse_steps, policy.probes, policy.copies,
               policy.sparse_ms);
}

class Inkling2State final : public g::TextRunnerState {
public:
  Inkling2State(Inkling2Slot& slot, cache::Adapter& adapter)
      : slot_(&slot),
        session_(&slot.session()),
        adapter_(&adapter),
        block(slot.block) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] Inkling2Slot& slot() const { return *slot_; }
  [[nodiscard]] Inkling2CacheAdapter& adapter() const {
    return static_cast<Inkling2CacheAdapter&>(*adapter_);
  }
  /// Where the generated text stands inside the model's block structure (see
  /// Piece()). Lives in the slot: it is part of a checkpoint's metadata.
  Block& block;
  /// A reasoning budget closed the thought: no second thinking block may open
  /// (the model reopens one right after the forced close). Per request.
  bool budget_closed{false};
  /// A thought of this turn closed. With a call required no second one may
  /// open (Select): a model that decides against the call thinks again
  /// instead, past the one reasoning span the parsers know, until the token
  /// limit. With tools it may call, a second thought often plans the call, so
  /// it stays. Per request.
  bool thought_closed{false};
  /// A call is required: after a header the model writes a thought (unless
  /// a budget closed it) or one declared function name
  /// (the tokens the template writes for it), then the invoke token (see
  /// Select). Token ids of each declared name (of every request that may
  /// call one; see Piece()), as the template writes it, and the name tokens
  /// written since the last header.
  bool call_required{false};
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  std::vector<g::TextRunnerToken> call_prefix;
  /// The request's images (set by SetPromptContext; null for a text-only
  /// prompt).
  std::shared_ptr<const Inkling2PromptContext> prompt;
  /// DSpark: the token a cycle selected after its last kept row (drawing from
  /// the request's sampler) but did not emit; the next cycle emits it first,
  /// and SelectNext returns it. Per request.
  std::optional<g::TextDecodeSelection> pending;
  DsparkBackoff backoff;
  DsparkPrefixControl prefix_control;
  DsparkJointControl joint_control;
  DsparkJointControl loop_joint_control;
  DsparkWidthTrace draft_width_trace;
  AdaptiveSparseControl adaptive_sparse;
  SparseTextArTiming sparse_text_ar_timing;
  using CopyCostFeedback = std::array<std::array<CopyPrefixFeedback, 2>,
                                      static_cast<std::size_t>(CopyKind::kCount)>;
  std::unique_ptr<DecodeVerifyFeedback> decode_verify_feedback;
  std::unique_ptr<CopyCostFeedback> copy_cost_feedback;
  std::optional<std::size_t> rejected_copy_position;
  DsparkLoopAgreement loop_agreement;
  int joint_loop_misses = 0;
  int joint_loop_cooldown = 0;
  bool joint_last_loop = false;
  /// Copy drafts: the request's committed tokens (prompt and generated, valid
  /// when `history_ok`) and their index. They only propose: every token is
  /// still the one verification selects. Per request.
  std::vector<std::int32_t> history;
  bool history_ok{false};
  speculative::PromptLookup<std::int32_t> lookup;
  CopyBackoff copy_backoff;
  /// Wide copies (a request decoding alone): `copy_run` when the last cycle's
  /// copied proposals were all kept (the next cycle copies first);
  /// `copy_rows` the rows a copy may verify (kNarrowRows, doubling to
  /// Engine::kMaxVerifyRows after two whole copies of that width in a row,
  /// back to kNarrowRows after any rejected copy).
  bool copy_run{false};
  int copy_rows{0};
  int copy_streak{0};
  CopyKindWidths copy_kind_widths;
  CopyVerifyHistories copy_verify_histories{};
  CopyStageEvidenceBySource copy_stage_by_boundary{};
  std::optional<CopyVerifyCursor> copy_verify_cursor;
  HistorySourceRamp history_source_ramp;
  HistorySourceRamp edit_source_ramp;
  std::array<PhaseDraftControl, 2> phase_draft;
  std::array<DiscardedDraftBudget, 2> discarded_draft_budget;
  bool sparse_mandatory_bound = false;
  bool edit_seam_probe_reported = false;
  std::optional<CopyVerifyCursor> wide_edit_cursor;
  int wide_edit_streak = 0;
  std::optional<EditContinuation> edit_continuation;
  std::optional<EarlyEditContinuation> early_edit_continuation;
  std::optional<EditContinuation> edit_near;
  [[nodiscard]] std::shared_ptr<mem::StateAccount> state_account()
      const override {
    return session_->account();
  }
  /// Polled between a prefill pass's visits (Engine::Forward).
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  CancellationCheck cancelled;
  [[nodiscard]] g::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->allocated_bytes(),
            .temporary_scratch_bytes = 0};
  }

private:
  Inkling2Slot* slot_;
  Session* session_;
  cache::Adapter* adapter_;
};

/// Threads that stay up between decode steps for the requests' token
/// selections (a host sampler pass over the vocabulary per sampled row).
/// Run(n, f) calls f(0 .. n - 1) once each: the caller starts at once and the
/// workers take the indices left as they wake, so short work never waits for
/// a thread. One Run at a time; a second caller runs its indices alone.
class LanePool {
public:
  explicit LanePool(unsigned threads) {
    for (unsigned i = 0; i < threads; ++i)
      threads_.emplace_back([this] { Work(); });
  }
  ~LanePool() {
    {
      const std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_)
      t.join();
  }
  LanePool(const LanePool&) = delete;
  LanePool& operator=(const LanePool&) = delete;

  template<class F>
  void Run(std::size_t n, F&& f) {
    std::unique_lock owner(owner_, std::try_to_lock);
    if (n < 2 || !owner.owns_lock() || threads_.empty()) {
      for (std::size_t k = 0; k < n; ++k)
        f(k);
      return;
    }
    struct alignas(128) Cursor {
      std::atomic<std::size_t> next{0};
    } cursor;
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto share = [&] {
      for (;;) {
        const std::size_t k = cursor.next.fetch_add(1);
        if (k >= n)
          return;
        try {
          f(k);
        } catch (...) {
          const std::lock_guard lock(failure_mutex);
          if (!failure)
            failure = std::current_exception();
        }
      }
    };
    using Share = decltype(share);
    {
      const std::lock_guard lock(mutex_);
      invoke_ = [](const void* self) { (*static_cast<const Share*>(self))(); };
      argument_ = &share;
      open_ = true;
      ++generation_;
    }
    wake_.notify_all();
    share();
    {
      // workers that wake from here on find the run closed
      std::unique_lock lock(mutex_);
      open_ = false;
      done_.wait(lock, [&] { return active_ == 0; });
    }
    if (failure)
      std::rethrow_exception(failure);
  }

private:
  void Work() {
    std::uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_)
        return;
      seen = generation_;
      if (!open_)
        continue;
      const auto invoke = invoke_;
      const void* argument = argument_;
      ++active_;
      lock.unlock();
      invoke(argument);
      lock.lock();
      if (--active_ == 0)
        done_.notify_one();
    }
  }

  std::mutex owner_, mutex_;
  std::condition_variable wake_, done_;
  std::vector<std::thread> threads_;
  void (*invoke_)(const void*){nullptr};
  const void* argument_{nullptr};
  std::size_t active_{0};
  std::uint64_t generation_{0};
  bool open_{false}, stop_{false};
};

Inkling2State& Require(g::TextRunnerState& s) {
  auto* p = dynamic_cast<Inkling2State*>(&s);
  if (p == nullptr)
    throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}
const Inkling2State& Require(const g::TextRunnerState& s) {
  const auto* p = dynamic_cast<const Inkling2State*>(&s);
  if (p == nullptr)
    throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}

/// One image of a request: its decoded pixels and, once a prefill needs them,
/// its encoder rows (both shared through the runner's ImageCache).
struct ImageEntry {
  std::shared_ptr<const DecodedImage> image;
  std::size_t first = 0;  // prompt index of the first placeholder token
  std::size_t count = 0;  // rows = placeholder tokens
  // Set by Inkling2Runner::EnsureRows (under `mutex`).
  std::mutex mutex;
  std::shared_ptr<const ImageRows> rows;
};

/// What a request tells the runner beyond its tokens (SetPromptContext).
struct Inkling2PromptContext final : g::TextPromptContext {
  bool call_required{false};
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  std::vector<std::unique_ptr<ImageEntry>> images;
  /// The prompt's tokens, for copy drafts (a request whose whole prompt is
  /// restored from the cache never prefills).
  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> edit_copy_tokens;
  SparseKvMandatoryRanges sparse_mandatory{};
  std::size_t edit_copy_seam = 0;
  std::optional<EditCopySource> edit_copy_source;
  bool edit_handoff_at_seam = false;
  bool edit_early_handoff = false;
  std::unique_ptr<const EditResumeIndex> edit_resume;
  std::unique_ptr<const EarlyEditIndex> early_edit;
  std::unique_ptr<const EarlyEditIndex> edit_seam_index;
};

std::vector<std::int32_t> ToIds(std::span<const g::TextRunnerToken> t) {
  return {t.begin(), t.end()};
}

class Inkling2Runner final : public g::HipTextModelRunner {
public:
  Inkling2Runner(std::shared_ptr<Engine> engine,
                 std::unique_ptr<::inkling2::text::Tokenizer> tok,
                 std::uint32_t max_context, cache::Identity identity,
                 bool durable,
                 std::unique_ptr<vision::VisionEncoder> vision = nullptr,
                 std::string vision_identity = {}, int max_draft = 0)
      : engine_(std::move(engine)),
        tok_(std::move(tok)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)),
        max_draft_(static_cast<std::size_t>(
            std::clamp(max_draft, 0, Drafter::kMaxDraft))),
        adaptive_copy_verify_(IsCacheOptionEnabled(
            "GUFO_INKLING2_COPY_VERIFY_ADAPTIVE", false)),
        copy_width_continuity_(IsCacheOptionEnabled(
            "GUFO_INKLING2_COPY_WIDTH_CONTINUITY", false)),
        copy_width_short_history_(IsCacheOptionEnabled(
            "GUFO_INKLING2_COPY_WIDTH_SHORT_HISTORY", false)) {
    if (IsAdaptiveSparseEnabled() &&
        (max_draft_ == 0 || engine_->sparse_decode_kv_budget() != 32768 ||
         !engine_->sparse_decode_only_with_verify()))
      throw std::invalid_argument(
          "adaptive sparse decode requires DSpark, a 32768-token K/V budget "
          "and GUFO_INKLING2_APPROX_DECODE_SPARSE_VERIFY_DENSE=1");
    if (IsDsparkCostWidthEnabled() && engine_->sparse_decode_kv_budget() != 0 &&
        !CanCompareSparseTextArCost(*engine_))
      throw std::invalid_argument(
          "GUFO_INKLING2_DSPARK_COST_WIDTH with sparse K/V requires text-only AR, "
          "dense verification, and no mandatory sparse ranges");
    if (adaptive_copy_verify_) {
      const char* mode = std::getenv("GUFO_INKLING2_COPY_VERIFY");
      if (mode && std::string_view(mode) == "staged")
        throw std::invalid_argument(
            "GUFO_INKLING2_COPY_VERIFY_ADAPTIVE conflicts with "
            "GUFO_INKLING2_COPY_VERIFY=staged; unset COPY_VERIFY or select trace");
    }
    namespace d = ::inkling2::text::dialect;
    const auto id = [&](std::string_view spelling) {
      const auto t = tok_->FindSpecial(spelling);
      return t ? static_cast<g::TextRunnerToken>(*t)
               : g::TextRunnerToken{0xFFFFFFFFu};
    };
    t_header_ = id(d::kHeader);
    t_text_ = id(d::kContentText);
    t_thinking_ = id(d::kThinking);
    t_end_message_ = id(d::kEndMessage);
    t_invoke_ = id(d::kInvokeJson);
  }

  // ---- descriptor, claim, plans ----
  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    g::TextRunnerDescriptor d;
    d.model_id = std::string(kModelId);
    d.state_abi = std::string(kStateAbi);
    d.max_context = max_context_;
    d.capabilities.supports_vision = vision_ != nullptr;
    d.capabilities.incremental_prefill = true;
    d.capabilities.final_token_advance_required = false;
    d.capabilities.incremental_text_is_exact =
        true;  // the streamed pieces are the text (Piece())
    d.capabilities.prefix_reuse = true;
    d.capabilities.in_pass_checkpoint = true;
    d.capabilities.max_in_pass_checkpoints = Engine::kMaxPassCheckpoints;
    // A lone decoding request runs DecodeStep (with DSpark several tokens a
    // step; greedy rows' argmax on the device); concurrent ones keep batched
    // one-token steps.
    d.capabilities.multi_token_decode = engine_->batch_capable();
    d.capabilities.batched_multi_token_decode =
        engine_->batch_capable() && !engine_->sparse_verify_enabled() &&
        !ConfiguredDsparkDraftCap().has_value();
    d.capabilities.batched_multi_token_decode_max_width =
        Engine::kMaxDecodeBatch;
    sampling::TextSamplingValues
        v;  // Unsloth/OpenAI defaults: temperature 1, no truncation
    v.temperature = 1.0F;
    v.top_k = 0;
    v.top_p = 1.0F;
    v.min_p = 0.0F;
    d.sampling_defaults = sampling::TextSamplingDefaults{v, v, v};
    // A pass of one engine ubatch takes seconds on the M1 kernels: split it by
    // visits so other sessions keep decoding. The engine splits at visit
    // boundaries (Engine::Forward, PrefillYield) and the arithmetic of every
    // visit is unchanged.
    // Every decoding session may step between two groups: a batched step
    // costs little more than a lone one (inkling2_spec_test checks that
    // decoding inside a yield equals decoding alone).
    d.scheduling = g::TextSchedulingProfile{
        .pass_tokens = engine_->ubatch(),
        .max_layer_groups = kMaxLayerGroups,
        .max_yield_decode_width = Engine::kMaxDecodeBatch};
    return d;
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    g::TextRunnerResourceClaim c;
    c.resident_weights_bytes = engine_->weight_bytes();
    // One session = its device KV (8 global visits x max_context rows + 40
    // rings) + conv history. The host multiplies by --sessions and checks the
    // product against state_capacity_bytes, so a
    // --sessions/--context pair that cannot fit is refused at load with a
    // message that names both.
    c.per_request_state_bytes = engine_->session_bytes();
    // Activations and MoE staging are shared by all sessions and already
    // allocated by the engine.
    c.temporary_scratch_bytes = 0;
    if (vision_) {  // the encoder's weights (~0.65 GB as f16) and its workspace
                    // for a 4096-token image
      c.resident_weights_bytes =
          c.resident_weights_bytes.value_or(0) + vision_->device_bytes();
      c.temporary_scratch_bytes = c.temporary_scratch_bytes.value_or(0) +
                                  kVisionScratchBytes + ImageCache::kRowsBytes;
    }
    if (const auto memory = gufo::hip::QueryAdmissionMemory())
      c.state_capacity_bytes = memory->free_bytes;
    // RAM cache budget (--cache-ram-bytes caps it) and the host memory kept
    // free above it.
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    c.retained_snapshot_ceiling_bytes = g::HostSnapshotCeilingBytes();
    c.requires_device_runtime_lock = true;
    c.demand_mapped_state_bytes = engine_->demand_mapped_bytes();
    return c;
  }
  [[nodiscard]] std::vector<g::TextExecutionPlan> SupportedPlans()
      const override {
    // Batched decode: one weight pass for up to Engine kMaxDecodeBatch
    // sessions (AdvanceBatch).
    std::vector<g::TextExecutionPlan> plans{
        {.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    if (engine_->batch_capable() && !engine_->sparse_verify_enabled())
      for (std::size_t w = 2; w <= Engine::kMaxDecodeBatch; ++w)
        plans.push_back(
            {.kind = g::TextExecutionPlanKind::kBatched, .physical_width = w});
    return plans;
  }

  // ---- block framing ----
  // The model writes a turn as blocks:
  // <|message_model|><|content_thinking|>R<|end_message|> then either
  // <|message_model|><|content_text|>A<|end_message|> or a tool block
  // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>.
  // Gufo's response parsers know one reasoning span and "content", and
  // v0.35.0's tool grammar can name a function only once, so the framing the
  // host does not need is not streamed: the text reads
  // "<|message_model|><|content_thinking|>R<|end_message|>" (reasoning
  // open/close, see ReasoningDelimiters), then A for a text block, or
  // "<|content_invoke_tool_json|>{...}
  // <|end_message|>" for a call (stream_dialect.hpp). The decision uses only
  // committed state (Advance), so previewing a token twice is harmless.
  // Decode() stays literal.
  //
  // A grammar sees each token's own bytes, so it never allows <|content_text|>:
  // under a response format the model writes its answer right after the header
  // (unless a thought came first). An ordinary token after a header is
  // therefore a function name only when it starts a declared one; otherwise it
  // opens a text block.
  [[nodiscard]] bool StartsName(const Inkling2State& st,
                                g::TextRunnerToken token) const {
    return std::any_of(
        st.call_names.begin(), st.call_names.end(),
        [&](const auto& name) { return !name.empty() && name[0] == token; });
  }
  [[nodiscard]] std::string Piece(const Inkling2State& st,
                                  g::TextRunnerToken token) const {
    if (token == t_header_)
      return {};
    switch (st.block) {
      case Block::kAfterHeader:
        if (token == t_text_)
          return {};
        if (token == t_thinking_)
          return std::string(::inkling2::text::dialect::kHeader) +
                 std::string(tok_->TokenBytes(token));
        // The invoke token right after a header (a call written without the
        // first function name): the call starts here. The first token of a
        // function name is written again inside the JSON.
        if (token == t_invoke_)
          return std::string(tok_->TokenBytes(token));
        if (token == t_end_message_ || StartsName(st, token))
          return {};  // an empty block, or a name
        break;
      case Block::kTool:
        return token == t_invoke_ ? std::string(tok_->TokenBytes(token))
                                  : std::string{};
      case Block::kText:
        if (token == t_end_message_)
          return {};
        break;
      default:
        break;
    }
    return std::string(tok_->TokenBytes(token));
  }
  [[nodiscard]] Block NextBlock(const Inkling2State& st,
                                g::TextRunnerToken token) const {
    return NextBlock(st, st.block, token);
  }
  [[nodiscard]] Block NextBlock(const Inkling2State& st, Block current,
                                g::TextRunnerToken token) const {
    if (token == t_header_)
      return Block::kAfterHeader;
    switch (current) {
      case Block::kAfterHeader:
        if (token == t_text_)
          return Block::kText;
        if (token == t_thinking_)
          return Block::kThinking;
        if (token == t_invoke_)
          return Block::kToolBody;
        if (token == t_end_message_)
          return Block::kIdle;
        return StartsName(st, token) ? Block::kTool : Block::kText;
      case Block::kTool:
        if (token == t_invoke_)
          return Block::kToolBody;
        return token == t_end_message_ ? Block::kIdle : current;
      default:
        return token == t_end_message_ ? Block::kIdle : current;
    }
  }
  [[nodiscard]] bool StaysInText(const Inkling2State& st,
                                 g::TextRunnerToken token) const {
    return !tok_->IsStop(token) && NextBlock(st, Block::kText, token) == Block::kText;
  }
  [[nodiscard]] bool IsApproximateBodyToken(g::TextRunnerToken token) const {
    return !tok_->IsStop(token) && !tok_->IsSpecial(token);
  }

  // ---- text front-end (src/text) ----
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(tok_->VocabSize()),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              std::string(tok_->TokenBytes(id)), tok_->IsStop(id)};
        });
  }
  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(::inkling2::text::dialect::kId);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return ga::BudgetTags();
  }
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    // The streamed text carries the open framing and one <|end_message|>
    // closing the block (see Piece(); a text block's own header is dropped, so
    // no <|content_text|> follows the close).
    return {std::string(::inkling2::text::dialect::kReasoningOpen),
            std::string(::inkling2::text::dialect::kEndMessage)};
  }
  /// Grammars see the tokens' own bytes. The prompt already wrote the
  /// thought's header, so the model opens it with <|content_thinking|> alone
  /// (the streamed opener would make it write a second header, or skip the
  /// thought), and closes it with the answer block's framing, which the
  /// streamed text drops. A call written after the thought ends the phase at
  /// its header.
  [[nodiscard]] std::optional<ReasoningMarkup> ReasoningGrammarMarkers(
      const g::ChatRequest&) const override {
    return ReasoningMarkup{
        std::string(::inkling2::text::dialect::kThinking),
        std::string(::inkling2::text::dialect::kReasoningClose)};
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tok_->VocabSize());
  }
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tok_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>>
  RenderAndTokenize(const g::ChatRequest& request) const override {
    return ga::RenderAndTokenize(*tok_, request);
  }
  /// The cache snapshots the prompt before the assistant framing this runner
  /// appends when reasoning is off (<|message_model|><|content_text|> ...): the
  /// next turn writes those tokens as part of the assistant message, so a
  /// checkpoint that includes them can never be reused.
  /// The chat template's text for /apply-template: the renderer PreparePrompt
  /// tokenizes, control tokens spelled out.
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const g::ChatRequest& request) const override {
    ::inkling2::text::Rendered rendered;
    std::string err;
    if (!::inkling2::text::RenderChat(
            ga::ToMessages(request), ga::ToTools(request),
            ga::ToRenderOptions(request), &rendered, &err))
      throw std::invalid_argument(err);
    return rendered.Text();
  }

  [[nodiscard]] std::optional<g::TextPreparedPrompt> PreparePrompt(
      const g::ChatRequest& request) const override {
    // Images: decode them all first (the row count of each sets how many
    // placeholders the template writes), in the order the template renders them
    // (message order, then part order).
    std::vector<std::unique_ptr<ImageEntry>> images;
    for (const auto& message : request.messages) {
      for (const auto& part : message.images) {
        if (!vision_)
          throw std::invalid_argument(
              "image input requires the model's mmproj (--mmproj)");
        if (!part.bytes || part.bytes->empty())
          throw std::invalid_argument("empty image");
        auto entry = std::make_unique<ImageEntry>();
        const bool low = part.detail == g::ChatMessage::ImageDetail::kLow;
        entry->image = image_cache_.Decoded(part.bytes, low, [&] {
          auto out = std::make_shared<DecodedImage>();
          // Gufo's decoder (PNG, JPEG, WebP; display orientation, RGB8), the
          // one that validated the upload.
          try {
            const core::Image decoded = core::DecodeImage(*part.bytes);
            out->pixels.w = static_cast<int>(decoded.width);
            out->pixels.h = static_cast<int>(decoded.height);
            out->pixels.rgb = decoded.pixels;
            // detail: low caps the longer side at 512 pixels (at most 13 x 13
            // = 169 rows), as Gufo's Qwen path does.
            if (low)
              vision::ShrinkToFit(&out->pixels, kLowDetailMaxSide);
          } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("image decode failed: ") +
                                        e.what());
          }
          crypto::Sha256Hasher h;
          const std::uint64_t dims[2] = {
              static_cast<std::uint64_t>(out->pixels.w),
              static_cast<std::uint64_t>(out->pixels.h)};
          h.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
          h.Update(out->pixels.rgb);
          out->digest = h.Finish();
          return std::shared_ptr<const DecodedImage>(std::move(out));
        });
        entry->count =
            static_cast<std::size_t>(vision::VisionEncoder::CountTokens(
                entry->image->pixels.w, entry->image->pixels.h));
        images.push_back(std::move(entry));
      }
    }
    std::vector<std::size_t> counts;
    for (const auto& e : images)
      counts.push_back(e->count);
    ::inkling2::text::PromptTokens pt;
    auto tokens = ga::RenderAndTokenize(*tok_, request, &counts, &pt);
    if (!tokens)
      return std::nullopt;
    const std::size_t framing = ga::GenerationFramingTokens(request);
    const std::size_t prefix =
        framing != 0 && tokens->size() > framing ? tokens->size() - framing : 0;
    auto context = std::make_shared<Inkling2PromptContext>();
    static const bool edit_copy_enabled = [] {
      const char* value = std::getenv("GUFO_INKLING2_EDIT_COPY");
      return value == nullptr || std::string_view(value) == "on";
    }();
    const bool prepare_edit_copy = edit_copy_enabled && max_draft_ > 0 && IsPromptCopyEnabled();
    const bool single_edit_input = request.messages.size() == 1 &&
        request.messages.front().role == g::ChatRole::kUser &&
        request.tools.empty() && images.empty();
    const auto requested_edit = single_edit_input && prepare_edit_copy
        ? ParseEditCopy(request.messages.front().content) : std::nullopt;
    if (engine_->sparse_decode_mandatory_enabled() && single_edit_input &&
        HasLeadingEditCopyTask(request.messages.front().content)) {
      // 依頼と対象を含む入力全体を維持する。引用中の指示は判定に使わない。
      context->sparse_mandatory[0] = {0, tokens->size()};
    }
    if (max_draft_ > 0)
      context->tokens.assign(tokens->begin(), tokens->end());
    if (prepare_edit_copy && requested_edit) {
      const auto& edit = *requested_edit;
      std::vector<::inkling2::text::TokenId> original;
      std::vector<::inkling2::text::TokenId> edited;
      tok_->EncodeOrdinary(edit.original, &original);
      tok_->EncodeOrdinary(edit.edited, &edited);
      const auto [before, after] = std::mismatch(
          original.begin(), original.end(), edited.begin(), edited.end());
      if (after != edited.end()) {
        context->edit_copy_seam = static_cast<std::size_t>(after - edited.begin());
        context->edit_copy_tokens.assign(edited.begin(), edited.end());
        static const bool edit_handoff_at_seam =
            IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_HANDOFF", false);
        static const bool edit_early_handoff =
            IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_EARLY_HANDOFF", true);
        context->edit_handoff_at_seam = edit_handoff_at_seam;
        context->edit_early_handoff = edit_early_handoff;
        if (edit_handoff_at_seam || edit_early_handoff || IsEditCopyBoundaryWidthEnabled())
          context->edit_copy_source = FindEditCopySource(
              context->tokens, original,
              {context->edit_copy_seam, Engine::kStandardVerifyRows},
              edit_early_handoff || IsEditCopyBoundaryWidthEnabled());
        if (context->edit_copy_seam > 0 &&
            IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_EARLY_CONTINUE", false))
          context->early_edit = std::make_unique<EarlyEditIndex>(context->edit_copy_tokens);
        if (IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_CURSOR_SEAM", false)) {
          context->edit_seam_index = std::make_unique<EarlyEditIndex>(
              context->edit_copy_tokens,
              EditCopyWindow{context->edit_copy_seam, Engine::kStandardVerifyRows - 1});
        }
        if (IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_RESUME", false) ||
            IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_RECOVERY_CHAIN", false)) {
          const auto start = std::chrono::steady_clock::now();
          context->edit_resume = std::make_unique<EditResumeIndex>(context->edit_copy_tokens);
          if (const char* mode = std::getenv("GUFO_INKLING2_COPY_VERIFY");
              mode && std::string_view(mode) == "trace")
            std::fprintf(stderr, "inkling2 edit-resume-index tokens=%zu us=%.3f\n",
                         edited.size(), std::chrono::duration<double, std::micro>(
                                            std::chrono::steady_clock::now() - start).count());
        }
      }
    }
    context->call_required = ga::CallRequired(request);
    if (!request.tools.empty() &&
        request.tool_choice != g::ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools) {
        std::vector<::inkling2::text::TokenId> ids;
        tok_->EncodeOrdinary(tool.name, &ids);
        context->call_names.emplace_back(ids.begin(), ids.end());
      }
    }
    if (!images.empty()) {
      // The placeholders of image k are the next images[k]->count entries of
      // pt.image_positions.
      std::size_t at = 0;
      for (auto& e : images) {
        if (at + e->count > pt.image_positions.size())
          throw std::logic_error("image placeholders lost");
        e->first = pt.image_positions[at];
        at += e->count;
      }
      if (at != pt.image_positions.size())
        throw std::logic_error("image placeholders left over");
      // Cache identity: SHA-256 over the encoder identity and, per image, its
      // position, row count and pixels. The tokens (placeholders) are a
      // separate key, so a prefix reuses state only when its images are the
      // same pixels at the same positions. A boundary at or before image k's
      // first row keeps the identity of the images before it (see
      // PrefixInputIdentity).
      crypto::Sha256Hasher running;
      const auto feed = [&](const void* p, std::size_t n) {
        running.Update({static_cast<const std::uint8_t*>(p), n});
      };
      feed(vision_identity_.data(), vision_identity_.size());
      for (const auto& e : images) {
        const auto before = running.Digest();
        context->cache_prefixes.push_back(
            {e->first,
             e == images.front()
                 ? std::vector<std::uint8_t>{}
                 : std::vector<std::uint8_t>(before.begin(), before.end())});
        const std::uint64_t pos[2] = {e->first, e->count};
        feed(pos, sizeof pos);
        feed(e->image->digest.data(), e->image->digest.size());
      }
      const auto full = running.Finish();
      context->cache_identity.assign(full.begin(), full.end());
      context->images = std::move(images);
    }
    return g::TextPreparedPrompt{std::move(*tokens), std::move(context),
                                 prefix};
  }
  /// Counts without GPU work: the images are decoded for their row counts,
  /// never encoded. (The base class counts through its own PreparePrompt, which
  /// refuses images.)
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const g::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  void SetPromptContext(
      g::TextRunnerState& state,
      std::shared_ptr<const g::TextPromptContext> context) const override {
    const auto* c = dynamic_cast<const Inkling2PromptContext*>(context.get());
    auto& st = Require(state);
    if (engine_->sparse_decode_mandatory_enabled()) {
      st.sparse_mandatory_bound = c && c->sparse_mandatory[0].end != 0;
      st.session().SetSparseDecodeMandatory(c ? c->sparse_mandatory : SparseKvMandatoryRanges{});
    }
    st.prompt =
        c != nullptr && (!c->images.empty() || !c->edit_copy_tokens.empty())
            ? std::static_pointer_cast<const Inkling2PromptContext>(context)
            : nullptr;
    st.budget_closed = false;
    st.thought_closed = false;
    st.call_required = c != nullptr && c->call_required;
    st.call_names = c != nullptr ? c->call_names : decltype(st.call_names){};
    st.call_prefix.clear();
    st.pending.reset();
    st.backoff = {};
    st.prefix_control = {};
    st.joint_control = {};
    st.loop_joint_control = {};
    st.draft_width_trace = {};
    st.adaptive_sparse = {};
    st.decode_verify_feedback.reset();
    st.copy_cost_feedback.reset();
    st.rejected_copy_position.reset();
    st.loop_agreement = {};
    st.joint_loop_misses = 0;
    st.joint_loop_cooldown = 0;
    st.joint_last_loop = false;
    st.copy_backoff = {};
    st.copy_run = false;
    st.copy_rows = 0;
    st.copy_streak = 0;
    st.copy_kind_widths = {};
    st.copy_verify_histories = {};
    st.copy_stage_by_boundary = {};
    st.copy_verify_cursor.reset();
    st.history_source_ramp = {};
    st.edit_source_ramp = {};
    st.phase_draft = {};
    st.discarded_draft_budget = {};
    st.edit_seam_probe_reported = false;
    st.wide_edit_cursor.reset();
    st.wide_edit_streak = 0;
    st.edit_continuation.reset();
    st.early_edit_continuation.reset();
    st.edit_near.reset();
    st.history_ok = IsPromptCopyEnabled() && c != nullptr && !c->tokens.empty();
    if (st.history_ok)
      st.history = c->tokens;
    else
      st.history.clear();
    st.lookup.Clear();
    st.lookup.BeginRequest();
  }
  [[nodiscard]] g::InitialOutputState InitialOutputState(
      const g::ChatRequest&) const override {
    // The prompt ends with the assistant header and the model chooses the
    // block: a thought, an answer or a call. No effort level turns thinking
    // off (level 0 is the minimum, per the model card), so reasoning "off"
    // only lowers the effort and the model may still think.
    return g::InitialOutputState::kAuto;
  }
  [[nodiscard]] std::string Decode(
      std::span<const g::TextRunnerToken> tokens) const override {
    return tok_->Decode(std::span<const ::inkling2::text::TokenId>(
        tokens.data(), tokens.size()));
  }

  // ---- state ----
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t) const override {
    return MakeResources(ledger, std::nullopt);
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(sessions));
  }
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources> MakeResources(
      cache::ResourceLedger& ledger,
      std::optional<gufo::hip::ComponentTransferPlan> transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return g::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view m) {
      std::fprintf(stderr, "[inkling2 cache] %.*s\n", int(m.size()), m.data());
    };
    hooks.info = [](std::string_view m) {
      std::fprintf(stderr, "[inkling2 cache] %.*s\n", int(m.size()), m.data());
    };
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<Inkling2CacheAdapter>(engine_, identity_, durable_,
                                               engine_->ubatch()),
        ledger, std::move(hooks));
  }
  [[nodiscard]] std::unique_ptr<g::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<Inkling2State>(static_cast<Inkling2Slot&>(slot),
                                           adapter);
  }
  void ReconcileComponentState(g::TextRunnerState& state,
                               std::size_t position) const override {
    // The adapter's Validate set the frontier; the runner only checks it agrees
    // with the cache.
    if (Require(state).session().position() != position)
      throw std::logic_error(
          "Inkling 2 Mini restored position does not match the cache frontier");
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const g::TextRunnerState& state) const override {
    return Require(state).session().has_logits();
  }

  // ---- execution ----
  [[nodiscard]] std::size_t PrefillPassTokens(const Inkling2State& state,
                                               std::size_t prompt_rows,
                                               std::size_t limit) const {
    const auto offset = state.session().position();
    const std::size_t remaining = prompt_rows - offset;
    const std::size_t available = std::min({remaining,
        std::max<std::size_t>(limit, 1), kMaxStepTokens});
    if (!engine_->prefill_tail_rebalance() || available < engine_->ubatch())
      return available;
    const auto layout = PrefillPassLayout::Plan(offset, remaining,
                                                 engine_->ubatch(), true);
    const auto planned = std::min(available, layout.ChunkEnd(0));
    const auto stop = offset + planned;
    // 画像を一度に消費する上位スケジューラの契約を維持する。
    if (planned < available && state.prompt)
      for (const auto& image : state.prompt->images)
        if (image->first < stop && stop < image->first + image->count)
          return available;
    return planned;
  }

  [[nodiscard]] g::TextPrefillStep Prefill(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = Require(state);
    if (offset != st.session().position())
      throw std::logic_error(
          "Inkling 2 Mini prefill offset does not match the session position");
    if (offset >= prompt.size())
      throw std::logic_error("Inkling 2 Mini prefill has no input");
    const std::size_t consumed = PrefillPassTokens(st, prompt.size(), max_input_tokens);
    const auto ids = ToIds(prompt.subspan(offset, consumed));
    // Layered prefill: the host asks for `groups` groups of visits with a
    // decode round between.
    // A cancelled request stops the pass at the next visit (tens of
    // milliseconds) instead of finishing it.
    PrefillYield yield{st.prefill_yield_groups(), [&st] { st.YieldPrefill(); },
                       st.cancelled};
    // Image rows inside this chunk replace the placeholders' embeddings
    // (encoded on first use).
    std::vector<InputRows> rows;
    if (st.prompt) {
      for (const auto& e : st.prompt->images) {
        const std::size_t lo = std::max(e->first, offset),
                          hi = std::min(e->first + e->count, offset + consumed);
        if (lo >= hi)
          continue;
        EnsureRows(*e);
        rows.push_back({lo - offset, hi - lo,
                        e->rows->device + (lo - e->first) * kVisionDim});
      }
    }
    engine_->Forward(st.session(), ids, {},
                     yield.groups >= 2 || yield.cancelled ? &yield : nullptr,
                     rows);
    // The prompt may end inside the assistant's block (reasoning off: header +
    // text token).
    st.block = Block::kIdle;
    const auto done = offset + consumed;
    if (done == prompt.size() && max_draft_ > 0 && IsPromptCopyEnabled()) {
      st.history.assign(prompt.begin(), prompt.end());
      st.history_ok = true;
    }
    if (done == prompt.size()) {
      if (done >= 1 && prompt[done - 1] == t_header_)
        st.block = Block::kAfterHeader;
      if (done >= 2 && prompt[done - 2] == t_header_ &&
          prompt[done - 1] == t_text_)
        st.block = Block::kText;
    }
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] Block BlockAt(std::span<const g::TextRunnerToken> prompt,
                              std::size_t pos) const {
    if (pos >= 2 && prompt[pos - 2] == t_header_ && prompt[pos - 1] == t_text_)
      return Block::kText;
    if (pos >= 1 && prompt[pos - 1] == t_header_)
      return Block::kAfterHeader;
    return Block::kIdle;
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const g::TextRunnerState& state,
      std::span<const g::TextRunnerToken> prompt, std::size_t offset,
      std::size_t max_input_tokens, std::size_t boundary) const override {
    const auto& st = Require(state);
    if (offset != st.session().position() || offset >= prompt.size())
      return std::nullopt;
    const std::size_t consumed = PrefillPassTokens(st, prompt.size(), max_input_tokens);
    if (!engine_->CanCaptureInPass(offset, consumed, boundary))
      return std::nullopt;
    return engine_->PrefillCheckpointScratchBytes();
  }

  [[nodiscard]] g::TextPrefillStep PrefillThrough(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override {
    auto& st = Require(state);
    if (!consume || boundaries.empty() ||
        boundaries.size() > Engine::kMaxPassCheckpoints ||
        offset != st.session().position() || offset >= prompt.size())
      throw std::logic_error(
          "invalid Inkling 2 Mini in-pass checkpoint request");
    const auto planned = PrefillPassTokens(st, prompt.size(), max_input_tokens);
    // 実行時のプロンプトが次の保存位置で切られていても承認済み境界を含める。
    const std::size_t consumed = boundaries.back() >= offset + planned
        ? std::min({prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1),
                    kMaxStepTokens})
        : planned;
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      if ((i > 0 && boundaries[i] <= boundaries[i - 1]) ||
          !engine_->CanCaptureInPass(offset, consumed, boundaries[i]))
        throw std::logic_error(
            "invalid Inkling 2 Mini in-pass checkpoint boundary");
    }
    const auto ids = ToIds(prompt.subspan(offset, consumed));
    PrefillYield yield{st.prefill_yield_groups(), [&st] { st.YieldPrefill(); },
                       st.cancelled};
    std::vector<InputRows> rows;
    if (st.prompt) {
      for (const auto& e : st.prompt->images) {
        const std::size_t lo = std::max(e->first, offset),
                          hi = std::min(e->first + e->count, offset + consumed);
        if (lo >= hi)
          continue;
        EnsureRows(*e);
        rows.push_back({lo - offset, hi - lo,
                        e->rows->device + (lo - e->first) * kVisionDim});
      }
    }
    std::vector<Block> blocks;
    blocks.reserve(boundaries.size());
    for (const std::size_t b : boundaries)
      blocks.push_back(BlockAt(prompt, b));
    double capture_ms = 0.0;
    st.adapter().PrefillThrough(
        st.slot(), ids, boundaries, blocks,
        [&](std::size_t index) {
          const auto t0 = std::chrono::steady_clock::now();
          consume(index);
          capture_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        },
        yield.groups >= 2 || yield.cancelled ? &yield : nullptr, rows);
    st.block = Block::kIdle;
    const auto done = offset + consumed;
    if (done == prompt.size() && max_draft_ > 0 && IsPromptCopyEnabled()) {
      st.history.assign(prompt.begin(), prompt.end());
      st.history_ok = true;
    }
    if (done == prompt.size())
      st.block = BlockAt(prompt, done);
    return {.consumed_tokens = consumed,
            .decode_ready = done == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  [[nodiscard]] g::TextDecodeSelection SelectNext(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    if (st.pending) {  // a DSpark cycle drew it already
      auto sel = std::move(*st.pending);
      st.pending.reset();
      return sel;
    }
    const auto& raw = st.session().logits();
    if (raw.empty() && st.session().position() < max_context_)
      throw std::runtime_error("Inkling 2 Mini token selection has no logits");
    return Select(st, sampler, raw, st.session().position());
  }
  /// Whether Inkling's runner-level masks (`budget_closed`, `call_required`)
  /// allow `tok` in the current block state.
  [[nodiscard]] bool RunnerAllowsToken(const Inkling2State& st,
                                       g::TextRunnerToken tok) const {
    if (st.budget_closed && st.block == Block::kAfterHeader &&
        tok == t_thinking_)
      return false;
    if (st.call_required &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      const auto& prefix = st.call_prefix;
      const std::size_t V = engine_->config().n_vocab_text;
      bool any_allowed = false;
      auto check = [&](g::TextRunnerToken t) {
        if (t < V) {
          any_allowed = true;
          if (t == tok)
            return true;
        }
        return false;
      };
      if (prefix.empty() && check(t_invoke_))
        return true;
      if (prefix.empty() && st.block == Block::kAfterHeader &&
          !st.budget_closed && !st.thought_closed && check(t_thinking_))
        return true;
      for (const auto& name : st.call_names) {
        if (name.size() < prefix.size() ||
            !std::equal(prefix.begin(), prefix.end(), name.begin()))
          continue;
        if (check(name.size() == prefix.size() ? t_invoke_
                                               : name[prefix.size()]))
          return true;
      }
      return !any_allowed;
    }
    return true;
  }

  /// Applies Inkling's runner-level token masks (`budget_closed`,
  /// `call_required`) to `raw`; returns `raw` unchanged when no mask applies.
  [[nodiscard]] std::span<const float> ApplyRunnerMasks(
      const Inkling2State& st, std::span<const float> raw,
      std::vector<float>& masked) const {
    masked.clear();
    if (st.budget_closed && st.block == Block::kAfterHeader) {
      masked.assign(raw.begin(), raw.end());
      if (t_thinking_ < masked.size())
        masked[t_thinking_] = -std::numeric_limits<float>::infinity();
    }
    if (st.call_required &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      std::vector<g::TextRunnerToken> allowed;
      const auto& prefix = st.call_prefix;
      if (prefix.empty() && t_invoke_ < raw.size())
        allowed.push_back(t_invoke_);  // a call without the first name
      if (prefix.empty() && st.block == Block::kAfterHeader &&
          !st.budget_closed && !st.thought_closed && t_thinking_ < raw.size())
        allowed.push_back(t_thinking_);  // a thought before the call
      for (const auto& name : st.call_names) {
        if (name.size() < prefix.size() ||
            !std::equal(prefix.begin(), prefix.end(), name.begin()))
          continue;
        allowed.push_back(name.size() == prefix.size() ? t_invoke_
                                                       : name[prefix.size()]);
      }
      if (!allowed.empty()) {
        masked.assign(raw.size(), -std::numeric_limits<float>::infinity());
        for (const auto t : allowed)
          if (t < raw.size())
            masked[t] = raw[t];
      }
    }
    return masked.empty() ? raw : std::span<const float>(masked);
  }
  /// SelectNext's choice from the logits `raw` of the token before
  /// `position`, for the block state the committed tokens left.
  [[nodiscard]] g::TextDecodeSelection Select(Inkling2State& st,
                                              sampling::SamplerState& sampler,
                                              std::span<const float> raw,
                                              std::size_t position) const {
    if (position >= max_context_)
      return {.stop = true, .piece = {}};
    if (sampler.ForcedToken() && st.block == Block::kThinking)
      st.budget_closed = true;
    std::vector<float> masked;
    const std::span<const float> logits = ApplyRunnerMasks(st, raw, masked);
    const auto token = static_cast<g::TextRunnerToken>(sampler.Sample(logits));
    const bool stop = st.stop_at_eos() && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : Piece(st, token),
            .logprobs = sampling::CollectLogprobs(
                raw, token,
                sampler.config().logprobs)};  // the model's own distribution
  }
  void Advance(g::TextRunnerState& state,
               g::TextRunnerToken token) const override {
    auto& st = Require(state);
    const std::int32_t id = static_cast<std::int32_t>(token);
    // 推論と制御トークンの境界は全履歴で処理し、本文内だけを疎化する。
    const bool anchor_in_text = st.block == Block::kText &&
                                NextBlock(st, token) == Block::kText;
    const bool allow_sparse = !IsAdaptiveSparseEnabled() &&
        (!IsSparseTextArOnly() ||
         CanUseSparseTextAr(0, anchor_in_text, IsApproximateBodyToken(token))) &&
        (!engine_->sparse_decode_mandatory_enabled() ||
         (st.sparse_mandatory_bound && st.block == Block::kText &&
          IsApproximateBodyToken(token))) &&
        (engine_->sparse_decode_kv_budget() == 0 || !SparseKvTextOnly() ||
         anchor_in_text);
    const bool allow_approx_body =
        (engine_->combined_dense_kv_enabled() || engine_->mxfp8_body_kv_enabled()) &&
        st.block == Block::kText && IsApproximateBodyToken(token);
    engine_->Decode(st.session(), id, allow_sparse, allow_approx_body);
    CommitToken(st, token);
  }
  void CommitToken(Inkling2State& st, g::TextRunnerToken token) const {
    if (st.history_ok)
      st.history.push_back(static_cast<std::int32_t>(token));
    if (st.block == Block::kThinking && token == t_end_message_)
      st.thought_closed = true;
    if (token == t_header_)
      st.call_prefix.clear();
    else if ((st.block == Block::kAfterHeader || st.block == Block::kTool) &&
             token != t_invoke_)
      st.call_prefix.push_back(token);
    st.block = NextBlock(st, token);
  }
  /// One token for each of several sessions in a single weight pass
  /// (Engine::DecodeBatch).
  void AdvanceBatch(
      std::span<const g::TextRunnerAdvance> advances) const override {
    if (engine_->sparse_decode_kv_budget() != 0 || advances.size() < 2 ||
        advances.size() > Engine::kMaxDecodeBatch) {
      g::TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<Inkling2State*> states;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> ids;
    for (const auto& a : advances) {
      states.push_back(&Require(a.state.get()));
      sessions.push_back(&states.back()->session());
      ids.push_back(static_cast<std::int32_t>(a.token));
    }
    try {
      engine_->DecodeBatch(sessions, ids);
    } catch (...) {
      // A failed step leaves the sessions unchanged or half-advanced: report it
      // to every lane.
      for (const auto& a : advances) {
        if (a.failure != nullptr)
          *a.failure = std::current_exception();
        else
          throw;
      }
      return;
    }
    for (std::size_t i = 0; i < advances.size(); ++i)
      CommitToken(*states[i], advances[i].token);
  }
  /// Runs f(0 .. n - 1), of which `sampled` make a host sampler pass over
  /// the vocabulary. Up to kSerialRows of those run one after another on this
  /// thread, which is warm and has the sampler's own threads to itself (0.4
  /// ms a row; a selection thread woken for one row takes about 1 ms);
  /// more are spread over the selection threads.
  static constexpr std::size_t kSerialRows = 3;
  /// Rows of an ordinary DSpark verification (the anchor and seven drafts).
  static constexpr int kNarrowRows = Drafter::kMaxDraft + 1;
  template<class F>
  void ForEachLane(std::size_t n, std::size_t sampled, F&& f) const {
    if (sampled <= kSerialRows) {
      for (std::size_t k = 0; k < n; ++k)
        f(k);
      return;
    }
    lane_pool_.Run(n, f);
  }

  /// How a request's verified rows are selected and its drafts proposed.
  /// Plain greedy requests take each row's argmax from the device (the token
  /// Select would pick) and copy only the kept row's logits. Requests that
  /// sample with temperature only get coupled proposals: the drafter draws
  /// each with the uniform the request's sampler will use for that row.
  struct RowMode {
    bool greedy = false, coupled = false, gpu_linear = false;
    Drafter::Coupled cp;
  };
  [[nodiscard]] RowMode ModeOf(const Inkling2State& st,
                               const sampling::SamplerState& working) const {
    RowMode m;
    const auto& cfg = working.config();
    // Device argmax fast path for all greedy requests without penalties or
    // logprobs; constrained / budget_closed / call_required rows lazily read
    // logits only if the argmax is forbidden.
    // (temperature 0 only: CanSelectArgmax refuses a top_k = 1 request with a
    // temperature, which would read every row back on its own)
    m.greedy =
        cfg.temperature == 0.0F && !cfg.penalties_enabled() && !cfg.logprobs;
    m.coupled = !m.greedy && cfg.temperature > 0 && !cfg.constraint &&
                !working.ForcedToken() && cfg.top_k == 0 && cfg.top_p == 1 &&
                !(cfg.min_p > 0 && cfg.min_keep > 1);
    m.gpu_linear = m.coupled && cfg.temperature >= 0.1F &&
                   !cfg.reasoning_budget && !cfg.penalties_enabled() &&
                   cfg.min_p == 0.0F && !cfg.logprobs && !st.budget_closed &&
                   !st.call_required;
    if (m.coupled) {
      m.cp.temperature = cfg.temperature;
      m.cp.min_p = cfg.min_p;
      auto peek = working;  // the draws the rows' selections will make
      for (float& u : m.cp.u)
        u = static_cast<float>(peek.Uniform());
    }
    return m;
  }

  /// Copy drafts (prompt lookup): when the request's last tokens repeat an
  /// earlier stretch of its context (speculative::PromptLookup's rules: 12
  /// matching generated tokens, 24 for sampled requests, 5 where the last
  /// accepted copy left off), up to `limit` of the tokens that followed that
  /// stretch are proposed in place of the drafter's. Called after the anchor
  /// was committed. Returns the number of proposals; `start` is the index of
  /// their source and `conf` their calibration bins.
  int ProposeCopy(Inkling2State& st, bool sampled, std::size_t limit,
                  std::int32_t* drafts, float* conf, std::size_t* start) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    const std::size_t pos = st.session().position();
    // Sampled requests only: the drafter's coupled draw misses about a fifth
    // of the tokens of a copied stretch, the copied token almost none. Greedy
    // requests gain nothing (the drafter copies as well) and lose where a
    // match's continuation differs.
    if (!sampled || limit == 0 || !st.history_ok ||
        st.history.size() != pos + 1)
      return 0;
    if (!st.lookup.Step(pos))
      return 0;  // a request's first cycle copies nothing
    st.lookup.Extend(st.history, sampled);
    if (!st.copy_backoff.Copy())
      return 0;
    const std::size_t minimum =
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch;
    const auto m = st.lookup.Find(st.history, {}, minimum);
    if (m.length == 0)
      return 0;
    const std::size_t have =
        std::min(limit, st.lookup.IndexedTokens() - m.start);
    int n = 0;
    for (; static_cast<std::size_t>(n) < have; ++n) {
      const std::int32_t t = st.history[m.start + static_cast<std::size_t>(n)];
      if (tok_->IsStop(static_cast<g::TextRunnerToken>(t)))
        break;  // a stop is never kept as a draft
      drafts[n] = t;
      // an established match, or the shorter one that resumes a copy
      conf[n] = m.length >= minimum ? 0.95F : 0.85F;
    }
    *start = m.start;
    return n;
  }

  /// Rows a wide copy may verify now (the anchor included).
  static int CopyRows(const Inkling2State& st) {
    return std::max(st.copy_rows, kNarrowRows);
  }

  /// Copied proposals that continue the request's context plus `tail` (the
  /// cycle's drafts after the committed anchor), up to `limit`, written to
  /// `drafts`: speculative::PromptLookup's match rules (greedy requests).
  /// Returns their count; `start` is the index of their source. Called
  /// after the anchor was committed and lookup.Step / Extend ran.
  int CopyAfter(Inkling2State& st, std::span<const std::int32_t> tail,
                std::size_t limit, std::int32_t* drafts,
                std::size_t* start, std::size_t* match_length) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    if (limit == 0 || !st.copy_backoff.Copy())
      return 0;
    const auto m = st.lookup.Find(st.history, tail, Lookup::kMinMatch);
    if (m.length == 0)
      return 0;
    const std::size_t have =
        std::min(limit, st.lookup.IndexedTokens() - m.start);
    int n = 0;
    for (; static_cast<std::size_t>(n) < have; ++n) {
      const std::int32_t t = st.history[m.start + static_cast<std::size_t>(n)];
      if (tok_->IsStop(static_cast<g::TextRunnerToken>(t)))
        break;
      drafts[n] = t;
    }
    *start = m.start;
    if (match_length)
      *match_length = m.length;
    return n;
  }

  /// The anchor of a cycle: the pending token, or a selection from the
  /// session's logits. A non-stop anchor is accepted and committed.
  [[nodiscard]] g::TextDecodeSelection TakeAnchor(
      Inkling2State& st, sampling::SamplerState& working) const {
    Session& ss = st.session();
    g::TextDecodeSelection anchor;
    if (st.pending) {
      anchor = std::move(*st.pending);
      st.pending.reset();
    } else {
      if (ss.logits().empty() && ss.position() < max_context_)
        throw std::runtime_error(
            "Inkling 2 Mini token selection has no logits");
      anchor = Select(st, working, ss.logits(), ss.position());
    }
    if (!anchor.stop) {
      working.Accept(anchor.token);
      CommitToken(st, anchor.token);
    }
    return anchor;
  }

  /// Selects a session's verified rows (the anchor's row and `width` draft
  /// rows from position `pos`; `out` its rows' logits when not greedy, `amax`
  /// its rows' device argmax when greedy). Each row's token is selected
  /// exactly as SelectNext would select it after the tokens before it (same
  /// masks, the request's sampler on `working`), and a proposal is kept while
  /// it equals that selection; the first selection that differs, or follows
  /// the last kept row, becomes the next anchor (`st.pending`). Returns the
  /// rows kept (at least 1).
  std::size_t Resolve(Inkling2State& st, sampling::SamplerState& working,
                      g::TextDecodeStep& step, std::size_t& budget,
                      std::size_t pos, int width, const std::int32_t* drafts,
                      std::span<const float> out, const std::int32_t* amax,
                      bool greedy, std::size_t row0 = 0,
                      const std::int32_t* gpu_sampled = nullptr,
                      const std::uint64_t* gpu_draws = nullptr) const {
    const auto& cfg = working.config();
    const std::size_t V = engine_->config().n_vocab_text;
    std::size_t keep = 1;
    // Sampling with temperature only (no min-p, T >= 0.1) draws exactly one
    // uniform per token: every capped weight is positive, so there are always
    // several entries. The rows' draws are then known in advance and the
    // host sampler runs on all rows at once; tokens, draws and the published
    // RNG state are those of the rows one after another.
    const bool parallel =
        !greedy && gpu_sampled == nullptr && width > 0 &&
        cfg.temperature >= 0.1F && !cfg.constraint && !working.ForcedToken() &&
        !cfg.reasoning_budget && !cfg.penalties_enabled() && cfg.top_k == 0 &&
        cfg.top_p == 1 && cfg.min_p == 0 && !st.budget_closed &&
        !st.call_required &&
        pos + static_cast<std::size_t>(width) + 1 < max_context_;
    std::array<std::uint64_t, Engine::kMaxVerifyRows + 1> draws{};
    std::array<g::TextRunnerToken, Engine::kMaxVerifyRows> sampled{};
    if (parallel) {
      auto ahead = working;
      for (int j = 0; j <= width; ++j) {
        draws[j] = ahead.rng_state();
        (void)ahead.Uniform();
      }
      draws[width + 1] = ahead.rng_state();
      const auto sample_row = [&](int j) {
        sampling::SamplerState s = working;
        s.SetRngState(draws[j]);
        return static_cast<g::TextRunnerToken>(
            s.Sample(out.subspan(static_cast<std::size_t>(j) * V, V)));
      };
      // (rows of a request that is itself one of ForEachLane's lanes run
      // here, one after another: the pool takes one Run at a time)
      ForEachLane(static_cast<std::size_t>(width) + 1,
                  static_cast<std::size_t>(width) + 1, [&](std::size_t j) {
                    sampled[j] = sample_row(static_cast<int>(j));
                  });
    }
    int used = 0;  // rows whose selection drew (parallel / gpu_sampled)
    for (int j = 0; j <= width; ++j) {
      const std::size_t at = pos + static_cast<std::size_t>(j) + 1;
      g::TextDecodeSelection sel;
      if (gpu_sampled != nullptr && at < max_context_) {
        const auto tk = static_cast<g::TextRunnerToken>(gpu_sampled[j]);
        const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
        sel = {.stop = stop,
               .token = tk,
               .piece = stop ? std::string{} : Piece(st, tk)};
        used = j + 1;
      } else if (parallel) {
        const auto tk = sampled[j];
        const auto row = out.subspan(static_cast<std::size_t>(j) * V, V);
        const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
        sel = {.stop = stop,
               .token = tk,
               .piece = stop ? std::string{} : Piece(st, tk),
               .logprobs = sampling::CollectLogprobs(row, tk, cfg.logprobs)};
        used = j + 1;
      } else if (greedy) {
        const auto forced = working.ForcedToken();
        if (forced) {
          if (st.block == Block::kThinking)
            st.budget_closed = true;
          const auto tk = static_cast<g::TextRunnerToken>(*forced);
          const bool stop =
              at >= max_context_ || (st.stop_at_eos() && tok_->IsStop(tk));
          sel = {.stop = stop,
                 .token = tk,
                 .piece = stop ? std::string{} : Piece(st, tk)};
        } else if (at >= max_context_) {
          sel = {.stop = true, .piece = {}};
        } else if (working.CanSelectArgmax(
                       static_cast<sampling::TokenId>(amax[j]), false) &&
                   RunnerAllowsToken(
                       st, static_cast<g::TextRunnerToken>(amax[j]))) {
          const auto tk = static_cast<g::TextRunnerToken>(amax[j]);
          const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
          sel = {.stop = stop,
                 .token = tk,
                 .piece = stop ? std::string{} : Piece(st, tk)};
        } else {
          std::span<const float> row;
          engine_->ReadVerifyRows(row0 + static_cast<std::size_t>(j), 1, &row);
          sel = Select(st, working, row, at);
        }
      } else {
        sel = Select(st, working, out.subspan(j * V, V), at);
      }
      if (sel.stop) {
        step.stop = true;
        step.terminal_logprobs = std::move(sel.logprobs);
        break;
      }
      if (j < width && budget > 0 &&
          sel.token == static_cast<g::TextRunnerToken>(drafts[j])) {
        working.Accept(sel.token);
        CommitToken(st, sel.token);
        step.selections.push_back(std::move(sel));
        --budget;
        ++keep;
        continue;
      }
      st.pending = std::move(sel);
      break;
    }
    if (gpu_sampled != nullptr && gpu_draws != nullptr)
      working.SetRngState(gpu_draws[used]);
    else if (parallel)
      working.SetRngState(draws[used]);
    return keep;
  }

  /// DSpark cycle: the anchor (the pending token, or a selection from the
  /// session's logits) is emitted, the drafter proposes up to seven tokens
  /// after it, and one Engine::Verify step evaluates the anchor and the first
  /// W proposals (W from ChooseDsparkWidth); Resolve keeps the proposals the
  /// request's own selections confirm. So every emitted token and draw is the
  /// one plain decoding gives.
  [[nodiscard]] g::TextDecodeStep DecodeStep(
      g::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!engine_->batch_capable())
      return g::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    g::TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    auto& st = Require(state);
    Session& ss = st.session();
    const auto fixed_draft_cap = ConfiguredDsparkDraftCap();
    const auto before_anchor = st.block;
    sampling::SamplerState working(sampler);
    g::TextDecodeSelection anchor = TakeAnchor(st, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      sampler.CopyDrawStateFrom(working);
      if (IsAdaptiveSparseEnabled())
        ReportAdaptiveSparse(st.adaptive_sparse);
      if (fixed_draft_cap || IsDsparkCostWidthEnabled())
        st.draft_width_trace.Report();
      if (st.sparse_text_ar_timing.steps != 0)
        std::fprintf(stderr, "inkling2 sparse-text-ar steps=%zu ms=%.4f\n",
                     st.sparse_text_ar_timing.steps, st.sparse_text_ar_timing.milliseconds);
      return step;
    }
    const auto a = anchor.token;
    step.selections.push_back(std::move(anchor));
    std::size_t budget = max_tokens - 1;

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    std::int32_t drafts[Engine::kMaxVerifyRows] = {};
    float conf[Engine::kMaxVerifyRows] = {};
    int n = 0;
    const RowMode mode = ModeOf(st, working);
    const bool greedy = mode.greedy;
    const bool sampled = working.config().temperature > 0;
    const bool cost_width = greedy && IsDsparkCostWidthEnabled();
    const bool choose_before_propose = fixed_draft_cap.has_value() || cost_width;
    constexpr std::size_t kAdaptiveSparseMinDepth = 128 * 1024;
    const bool adaptive_sparse = IsAdaptiveSparseEnabled();
    const bool sparse_ar_only = IsSparseTextArOnly();
    const int sparse_budget = engine_->sparse_decode_kv_budget();
    const bool sparse_text_anchor = sparse_ar_only && sparse_budget != 0 &&
        ss.position() >= static_cast<std::size_t>(sparse_budget) &&
        CanUseSparseTextAr(0, before_anchor == Block::kText && st.block == Block::kText,
                           IsApproximateBodyToken(a));
    const bool sparse_cost_here = cost_width && sparse_text_anchor;
    const bool sparse_eligible = adaptive_sparse && greedy && !sampled &&
        before_anchor == Block::kText && st.block == Block::kText &&
        (!sparse_ar_only || IsApproximateBodyToken(a)) &&
        ss.position() >= kAdaptiveSparseMinDepth;
    auto& sparse_policy = st.adaptive_sparse;
    if (adaptive_sparse && !sparse_eligible)
      sparse_policy.Interrupt(false);
    static const bool share_decode_feedback =
        IsCacheOptionEnabled("GUFO_INKLING2_DECODE_COST_FEEDBACK", false);
    static const bool share_copy_cost =
        IsCacheOptionEnabled("GUFO_INKLING2_COPY_COST_FEEDBACK", false);
    static const bool share_dspark_cost =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_COST_FEEDBACK", false);
    const bool copy_cost_enabled =
        greedy && !sampled && (share_decode_feedback || share_copy_cost);
    const bool dspark_cost_enabled =
        greedy && !sampled && (share_decode_feedback || share_dspark_cost || cost_width);
    DecodeVerifyFeedback* decode_feedback = nullptr;
    if (copy_cost_enabled || dspark_cost_enabled) {
      if (!st.decode_verify_feedback)
        st.decode_verify_feedback = std::make_unique<DecodeVerifyFeedback>();
      decode_feedback = st.decode_verify_feedback.get();
    }
    const auto* draft_feedback = dspark_cost_enabled ? decode_feedback : nullptr;
    if (decode_feedback && decode_feedback->Visit(ss.position()) && cost_width) {
      st.joint_control.ResetCostMeasurements();
      st.loop_joint_control.ResetCostMeasurements();
      st.sparse_text_ar_timing.ResetBand();
    }
    static const CopyRamp ramp = [] {
      const char* value = std::getenv("GUFO_INKLING2_COPY_RAMP");
      const std::string_view option = value ? value : "step48";
      if (option == "fast") return CopyRamp::kFast;
      if (option == "step32") return CopyRamp::kStep32;
      if (option == "step48") return CopyRamp::kStep48;
      return CopyRamp::kStandard;
    }();
    const bool stepped = greedy && !sampled &&
                         (ramp == CopyRamp::kStep32 || ramp == CopyRamp::kStep48);
    if (stepped && st.copy_rows == 0) st.copy_rows = kSteppedCopyMinRows;
    static const bool split_copy_widths = [] {
      const char* value = std::getenv("GUFO_INKLING2_COPY_KIND_RAMP");
      return value != nullptr && std::string_view(value) == "on";
    }();
    const bool kind_ramp = stepped && split_copy_widths;
    const auto cap_for = [&](CopyKind kind) {
      return kind_ramp ? st.copy_kind_widths.Rows(kind) : CopyRows(st);
    };
    CopyKind copy_kind = CopyKind::kHistory;
    int copy_cap = cap_for(copy_kind);
    const std::size_t verify_room = engine_->VerifyRows(ss);
    const std::size_t rows_room = std::min(verify_room, Engine::kStandardVerifyRows) - 1;
    // Copies of earlier context (prompt lookup). While a copy keeps being
    // accepted, the next cycle copies first, up to CopyRows() rows in one
    // wide verification (this request decodes alone). Otherwise sampled
    // requests copy first within the drafter's width, and greedy ones append
    // a copy to the drafter's proposals when the context they extend
    // continues an earlier stretch.
    std::size_t copy_start = 0;
    int copy_width = 0;   // copied proposals verified
    int draft_width = 0;  // the drafter's proposals before them
    bool copy_only = false;
    bool copy_conf = false;  // conf[] holds the copied proposals' bins
    const bool lookup_ready = budget > 0 && max_draft_ > 0 && st.history_ok &&
                              st.history.size() == ss.position() + 1 &&
                              st.lookup.Step(ss.position());
    // 長い一致は複写だけで提案し、短い一致には独立した DSpark の確認を使う。
    static const std::string_view copy_agreement = [] {
      const char* value = std::getenv("GUFO_INKLING2_COPY_AGREE");
      return std::string_view(value ? value : "long");
    }();
    const bool long_copy = copy_agreement == "on" || copy_agreement == "long";
    const bool short_copy = copy_agreement == "on" || copy_agreement == "short";
    static const bool guard_copy_source =
        IsCacheOptionEnabled("GUFO_INKLING2_COPY_SOURCE_GUARD", false);
    bool guarded_source_checked = false;
    bool guarded_ambiguous = false;
    bool guarded_agreement = false;
    static const bool source_local_ramp =
        IsCacheOptionEnabled("GUFO_INKLING2_COPY_CURSOR_RAMP", false);
    const bool use_source_ramp = source_local_ramp && stepped && long_copy;
    std::optional<CopyVerifyCursor> source_ramp_cursor;
    constexpr std::size_t kLongCopyMatch = 8;
    constexpr int kAgreeTokens = 2;
    using Lookup = speculative::PromptLookup<std::int32_t>;
    std::int32_t matched_copy[Engine::kMaxVerifyRows];
    std::size_t match_start = 0;
    std::size_t match_length = 0;
    std::size_t fallback_match_length = 0;
    int matched_count = 0;
    std::size_t periodic_rows = 0;
    static const bool extend_periodic_copy = [] {
      const char* value = std::getenv("GUFO_INKLING2_COPY_PERIODIC");
      return value == nullptr || std::string_view(value) == "on";
    }();
    const bool edit_ready = !sampled && st.prompt &&
                            !st.prompt->edit_copy_tokens.empty() &&
                            st.history.size() > st.prompt->tokens.size();
    const bool edit_boundary_width = edit_ready && IsEditCopyBoundaryWidthEnabled();
    const bool copy_ready = lookup_ready && greedy &&
                            (edit_ready || long_copy || short_copy) &&
                            st.copy_backoff.Copy();
    static const bool continue_edit =
        IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_CONTINUE", true);
    static const bool trial_wide_ramp =
        IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_WIDTH96_RAMP", false);
    static const bool trial_wide_stage =
        IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_WIDTH96_STAGED", false);
    const bool trial_wide = trial_wide_ramp || trial_wide_stage;
    const auto previous_wide_cursor = trial_wide
        ? std::exchange(st.wide_edit_cursor, std::nullopt) : std::nullopt;
    const int previous_wide_streak = trial_wide
        ? std::exchange(st.wide_edit_streak, 0) : 0;
    const std::size_t trial_position = ss.position();
    constexpr int kWideEditMinStreak = 2;
    constexpr auto wide_candidates = Engine::kMaxVerifyRows - 1;
    const auto trusted_edit = [&](std::size_t offset) {
      return previous_wide_cursor == CopyVerifyCursor{CopyKind::kEdit, offset, trial_position};
    };
    const auto prepare_edit_copy = [&](std::span<const std::int32_t> edited,
                                      std::size_t offset, std::size_t legacy_cap,
                                      bool allow_wide) {
      const bool try_wide = allow_wide && verify_room >= Engine::kMaxVerifyRows &&
                            budget >= wide_candidates &&
                            edited.size() - offset >= wide_candidates;
      if (trial_wide && legacy_cap + 1 == Engine::kStandardVerifyRows) {
        const char* trace = std::getenv("GUFO_INKLING2_COPY_VERIFY");
        if (trace != nullptr && std::string_view(trace) == "trace")
          std::fprintf(stderr,
                       "inkling2 copy-width96 pos=%zu offset=%zu streak=%d "
                       "trusted=%d window=%zu budget=%zu available=%zu wide=%d\n",
                       ss.position(), offset, previous_wide_streak,
                       static_cast<int>(trusted_edit(offset)), verify_room, budget,
                       edited.size() - offset, static_cast<int>(try_wide));
      }
      auto cap = try_wide ? wide_candidates : legacy_cap;
      if (edit_boundary_width)
        cap = LimitEditCopyAtSeam(offset, st.prompt->edit_copy_seam, cap);
      if (cap != wide_candidates)
        cap = std::min(cap, legacy_cap);
      int count = 0;
      for (const auto token : edited.subspan(offset, cap)) {
        if (tok_->IsStop(static_cast<g::TextRunnerToken>(token)))
          break;
        drafts[count++] = token;
      }
      if (try_wide && cap == wide_candidates && static_cast<std::size_t>(count) != wide_candidates)
        return std::min(count, static_cast<int>(legacy_cap));
      return count;
    };
    const auto previous_edit = std::exchange(st.edit_continuation, std::nullopt);
    std::optional<std::size_t> continuation_offset;
    if (continue_edit && copy_ready && edit_ready && previous_edit &&
        previous_edit->position == ss.position()) {
      const auto edited = std::span(st.prompt->edit_copy_tokens);
      if (FindEditContinuation(edited, *previous_edit, static_cast<std::int32_t>(a))) {
        const auto offset = previous_edit->anchor_offset + 1;
        const auto cap = std::min({budget, rows_room, edited.size() - offset});
        copy_width = prepare_edit_copy(
            edited, offset, cap,
            !trial_wide || (trusted_edit(offset) && previous_wide_streak >= kWideEditMinStreak));
        if (copy_width > 0) {
          continuation_offset = offset;
          copy_kind = CopyKind::kEdit;
          copy_only = true;
          copy_cap = static_cast<int>(
              static_cast<std::size_t>(copy_width) == wide_candidates
                  ? Engine::kMaxVerifyRows : Engine::kStandardVerifyRows);
        }
      }
    }
    const auto previous_early = std::exchange(st.early_edit_continuation, std::nullopt);
    bool early_copy = false;
    if (copy_width == 0 && copy_ready && edit_ready &&
        (previous_early || st.prompt->early_edit)) {
      const auto edited = std::span(st.prompt->edit_copy_tokens);
      const auto anchor = static_cast<std::int32_t>(a);
      auto cap_rows = kSteppedCopyMinRows;
      std::optional<std::size_t> offset;
      if (previous_early) {
        if (previous_early->cursor.position == ss.position() &&
            FindEditContinuation(edited, previous_early->cursor, anchor)) {
          offset = previous_early->cursor.anchor_offset + 1;
          cap_rows = previous_early->rows;
        }
      } else {
        const auto generated = std::span(st.history).subspan(st.prompt->tokens.size());
        offset = st.prompt->early_edit->Find(generated, st.prompt->edit_copy_seam);
      }
      if (offset && edited[*offset - 1] == anchor) {
        const auto cap = std::min({budget, rows_room, edited.size() - *offset,
                                   static_cast<std::size_t>(cap_rows - 1)});
        copy_width = prepare_edit_copy(
            edited, *offset, cap,
            trial_wide && trusted_edit(*offset) &&
                previous_wide_streak >= kWideEditMinStreak);
        if (copy_width > 0) {
          continuation_offset = offset;
          copy_kind = CopyKind::kEdit;
          copy_only = true;
          copy_cap = static_cast<std::size_t>(copy_width) == wide_candidates
                         ? static_cast<int>(Engine::kMaxVerifyRows) : cap_rows;
          early_copy = true;
        }
      }
    }
    // 継続中は通常索引を更新せず、復帰時に確定履歴の差分を一度に取り込む。
    if (lookup_ready && !continuation_offset)
      st.lookup.Extend(st.history, sampled);
    std::optional<Lookup::Match> history_match_for_edit;
    std::optional<std::size_t> early_handoff_offset;
    bool edit_handoff = false;
    if (copy_width == 0 && copy_ready && edit_ready && long_copy &&
        !edit_boundary_width && st.prompt->edit_handoff_at_seam && st.prompt->edit_copy_source) {
      history_match_for_edit = st.lookup.Find(st.history, {}, Lookup::kKeyTokens);
      const auto& match = *history_match_for_edit;
      const auto& source = *st.prompt->edit_copy_source;
      const auto edited = std::span(st.prompt->edit_copy_tokens);
      if (match.length >= kLongCopyMatch && match.start > source.first_prompt_token) {
        const auto offset = source.first_edit_offset + match.start - source.first_prompt_token;
        if (offset <= st.prompt->edit_copy_seam &&
            edited[offset - 1] == static_cast<std::int32_t>(a)) {
          const auto cap = std::min({budget, rows_room, edited.size() - offset,
                                     static_cast<std::size_t>(copy_cap - 1)});
          // 通常複写から変更箇所まで届くときだけ、編集済みの候補に切り替える。
          if (cap > st.prompt->edit_copy_seam - offset) {
            for (const auto token : edited.subspan(offset, cap)) {
              if (tok_->IsStop(static_cast<g::TextRunnerToken>(token))) break;
              drafts[copy_width++] = token;
            }
            if (static_cast<std::size_t>(copy_width) > st.prompt->edit_copy_seam - offset) {
              continuation_offset = offset;
              copy_kind = CopyKind::kEdit;
              copy_only = early_copy = edit_handoff = true;
            } else {
              copy_width = 0;
            }
          }
        }
      }
    }
    std::optional<std::size_t> edit_offset;
    if (copy_width == 0 && copy_ready && edit_ready) {
      const auto cap = std::min<std::size_t>(
          {static_cast<std::size_t>(cap_for(CopyKind::kEdit) - 1), budget, rows_room});
      const auto edited = std::span(st.prompt->edit_copy_tokens);
      const auto generated = std::span(st.history).subspan(st.prompt->tokens.size());
      const EditCopyWindow window{st.prompt->edit_copy_seam, cap};
      if (st.prompt->edit_seam_index && !st.edit_seam_probe_reported &&
          generated.size() >= kEditSuffixTokens && cap != 0) {
        st.edit_seam_probe_reported = true;
        if (const char* trace = std::getenv("GUFO_INKLING2_COPY_VERIFY");
            trace && std::string_view(trace) == "trace")
          std::fprintf(stderr, "inkling2 edit-seam-index pos=%zu cap=%zu\n",
                       ss.position(), cap);
      }
      edit_offset = st.prompt->edit_seam_index
          ? st.prompt->edit_seam_index->FindAtSeam(generated, window)
          : FindEditCopy(generated, edited, window);
      if (edit_offset) {
        for (const auto token : edited.subspan(*edit_offset).first(
                 std::min(cap, edited.size() - *edit_offset))) {
          if (tok_->IsStop(static_cast<g::TextRunnerToken>(token))) break;
          drafts[copy_width++] = token;
        }
        if (copy_width == 0 || (!edit_boundary_width &&
            *edit_offset + static_cast<std::size_t>(copy_width) <=
                st.prompt->edit_copy_seam)) {
          edit_offset.reset();
          copy_width = 0;
        } else {
          copy_only = true;
          copy_kind = CopyKind::kEdit;
          copy_cap = cap_for(copy_kind);
        }
      }
    }
    if (copy_width == 0 && copy_ready && (long_copy || short_copy)) {
      const auto match = history_match_for_edit
          ? *history_match_for_edit : st.lookup.Find(st.history, {}, Lookup::kKeyTokens);
      if (match.length != 0) {
        const auto indexed = st.lookup.IndexedTokens();
        const std::size_t source_rows = indexed - match.start;
        const auto periodic_cap = std::min<std::size_t>(
            {static_cast<std::size_t>(cap_for(CopyKind::kPeriodic) - 1),
             budget, rows_room});
        const bool use_history_source = use_source_ramp && match.length >= kLongCopyMatch;
        const CopyVerifyCursor source_cursor{CopyKind::kHistory, match.start, ss.position()};
        const int history_rows =
            use_history_source ? st.history_source_ramp.Rows(source_cursor) : copy_cap;
        const auto history_cap = std::min<std::size_t>(
            {static_cast<std::size_t>(history_rows - 1), budget, rows_room});
        std::optional<std::size_t> offset_at_source;
        if (edit_boundary_width && st.prompt->edit_copy_source) {
          const auto& source = *st.prompt->edit_copy_source;
          if (match.start > source.first_prompt_token) {
            const auto offset = source.first_edit_offset + match.start - source.first_prompt_token;
            if (offset <= st.prompt->edit_copy_seam &&
                st.prompt->edit_copy_tokens[offset - 1] == static_cast<std::int32_t>(a))
              offset_at_source = offset;
          }
        }
        const auto saved_resume =
            guard_copy_source && st.copy_run ? st.lookup.Save().resume : Lookup::kNoState;
        const bool same_verified_source = saved_resume != Lookup::kNoState &&
            static_cast<std::size_t>(saved_resume) + 1 == match.start;
        if (guard_copy_source && !same_verified_source && long_copy &&
            match.length >= kLongCopyMatch && source_rows > 1 && history_cap > 1) {
          guarded_source_checked = true;
          // 照合長が同じで続きが異なる候補だけを、既存の探索上限の中から探す。
          const auto alternative = st.lookup.Find(
              st.history, {}, match.length, [&](std::size_t start) {
                return start != match.start && indexed - start >= kAgreeTokens &&
                    !std::equal(st.history.begin() + start,
                                st.history.begin() + start + kAgreeTokens,
                                st.history.begin() + match.start);
              });
          guarded_ambiguous = alternative.length >= match.length;
        }
        std::span<const std::int32_t> period;
        if (extend_periodic_copy && !sampled && long_copy &&
            match.length >= kLongCopyMatch && periodic_cap > source_rows &&
            !offset_at_source &&
            (!guard_copy_source || same_verified_source))
          period = FindCopyPeriod(st.history, {match.start, match.length, indexed});
        auto limit = period.empty() ? std::min(history_cap, source_rows) : periodic_cap;
        if (offset_at_source) {
          const auto seam = st.prompt->edit_copy_seam;
          // 履歴側では変更された最初のトークンを提案しない。
          limit = *offset_at_source == seam
                      ? 0 : LimitEditCopyAtSeam(*offset_at_source, seam, limit);
        }
        for (std::size_t i = 0; i < limit; ++i) {
          const auto token = i < source_rows
                                 ? st.history[match.start + i]
                                 : period[(i - source_rows) % period.size()];
          if (tok_->IsStop(static_cast<g::TextRunnerToken>(token)))
            break;
          matched_copy[matched_count++] = token;
        }
        match_start = match.start;
        match_length = match.length;
        if (long_copy && matched_count > 0 && match.length >= kLongCopyMatch &&
            !guarded_ambiguous) {
          std::copy_n(matched_copy, matched_count, drafts);
          copy_width = matched_count;
          copy_start = match_start;
          copy_only = true;
          if (static_cast<std::size_t>(matched_count) > source_rows) {
            periodic_rows = static_cast<std::size_t>(matched_count) - source_rows;
            copy_kind = CopyKind::kPeriodic;
            copy_cap = cap_for(copy_kind);
          } else if (!period.empty()) {
            copy_width = std::min(copy_width, static_cast<int>(history_cap));
          }
          if (copy_kind == CopyKind::kHistory && use_history_source) {
            copy_cap = history_rows;
            source_ramp_cursor = source_cursor;
          }
          if (copy_kind == CopyKind::kHistory && offset_at_source) {
            early_handoff_offset = offset_at_source;
          } else if (copy_kind == CopyKind::kHistory && edit_ready &&
              st.prompt->edit_early_handoff && st.prompt->edit_copy_source) {
            const auto& source = *st.prompt->edit_copy_source;
            if (match.start > source.first_prompt_token) {
              const auto offset = source.first_edit_offset + match.start - source.first_prompt_token;
              if (offset < st.prompt->edit_copy_seam &&
                  st.prompt->edit_copy_tokens[offset - 1] == static_cast<std::int32_t>(a))
                early_handoff_offset = offset;
            }
          }
        }
      }
    }
    if (copy_width == 0 && lookup_ready && st.copy_run &&
        !((long_copy || short_copy) && greedy)) {
      const int c = CopyAfter(
          st, {},
          std::min<std::size_t>(
              {static_cast<std::size_t>(copy_cap - 1), budget, rows_room}),
          drafts, &copy_start,
          copy_width_short_history_ ? &fallback_match_length : nullptr);
      if (c > 0) {
        copy_width = c;
        copy_only = true;
      }
    }
    if (copy_width == 0 && lookup_ready && sampled) {
      const int c = ProposeCopy(
          st, sampled,
          std::min<std::size_t>(
              {static_cast<std::size_t>(max_draft_), budget, rows_room}),
          drafts, conf, &copy_start);
      if (c > 0) {
        const std::lock_guard lock(dsp_mutex_);
        copy_width = ChooseDsparkWidth(conf, c, cal_copy_sampled_, costs_, 0.0);
        copy_only = copy_width > 0;
        copy_conf = copy_only;
      }
    }
    static const bool recovery_chain =
        IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_RECOVERY_CHAIN", false);
    static const bool near_edit = recovery_chain ||
        IsCacheOptionEnabled("GUFO_INKLING2_EDIT_COPY_NEAR_RESUME", false);
    std::optional<std::size_t> near_offset;
    if (near_edit && st.edit_near) {
      const auto saved = *st.edit_near;
      if (!edit_ready || ss.position() < saved.position ||
          ss.position() - saved.position > kEditNearRadius) {
        st.edit_near.reset();
      } else if (copy_ready && copy_width == 0) {
        const auto narrow = static_cast<std::size_t>(kSteppedCopyMinRows - 1);
        const auto cap = std::min({budget, rows_room,
                                   static_cast<std::size_t>(cap_for(CopyKind::kEdit) - 1),
                                   narrow});
        const auto generated = std::span(st.history).subspan(st.prompt->tokens.size());
        const auto edited = std::span(st.prompt->edit_copy_tokens);
        const auto advanced = ss.position() - saved.position;
        if (cap == narrow && saved.anchor_offset < edited.size() &&
            advanced < edited.size() - saved.anchor_offset) {
          const auto offset = FindNearbyEdit(
              generated, edited, {ss.position(), saved.anchor_offset + advanced});
          if (offset && edited.size() - *offset >= narrow) {
            const auto candidate = edited.subspan(*offset, narrow);
            if (std::ranges::none_of(candidate, [&](auto token) {
                  return tok_->IsStop(static_cast<g::TextRunnerToken>(token));
                })) {
              std::ranges::copy(candidate, drafts);
              copy_width = static_cast<int>(narrow);
              copy_only = true;
              copy_kind = CopyKind::kEdit;
              copy_cap = cap_for(copy_kind);
              near_offset = offset;
              st.edit_near.reset();
            }
          }
        }
      }
    }
    std::optional<EditResumeIndex::Match> resume;
    if (copy_width == 0 && copy_ready && edit_ready && st.prompt->edit_resume &&
        (!recovery_chain || st.edit_near)) {
      const auto resume_width = static_cast<std::size_t>(kSteppedCopyMinRows - 1);
      const auto cap = std::min({budget, rows_room,
                                 static_cast<std::size_t>(cap_for(CopyKind::kEdit) - 1),
                                 resume_width});
      if (cap == resume_width) {
        const auto generated = std::span(st.history).subspan(st.prompt->tokens.size());
        const auto edited = std::span(st.prompt->edit_copy_tokens);
        // ファイル末尾の棄却では、辞書を引いても長い復帰先がない。
        const bool can_recover = !recovery_chain ||
            (st.edit_near->anchor_offset < edited.size() &&
             edited.size() - st.edit_near->anchor_offset > resume_width);
        if (can_recover)
          resume = st.prompt->edit_resume->Find(generated);
        if (resume) {
          const auto candidate = edited.subspan(resume->offset, cap);
          if (std::ranges::none_of(candidate, [&](auto token) {
                return tok_->IsStop(static_cast<g::TextRunnerToken>(token));
              })) {
            std::ranges::copy(candidate, drafts);
            copy_width = static_cast<int>(cap);
            copy_only = true;
            copy_kind = CopyKind::kEdit;
            copy_cap = cap_for(copy_kind);
            if (recovery_chain)
              st.edit_near.reset();
          } else {
            resume.reset();
          }
        }
      }
    }
    bool copied = copy_width > 0;
    if (sparse_eligible && copied)
      sparse_policy.Interrupt(true);
    const bool sparse_paused = sparse_eligible && !copied &&
                               sparse_policy.pause_left > 0;
    const bool sparse_probe = sparse_eligible && !copied && sparse_policy.probe;
    DsparkCalibration& cal = copy_only && sampled ? cal_copy_sampled_
                             : mode.coupled       ? cal_coupled_
                                                  : cal_;
    static const bool adaptive_width =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_ADAPTIVE_WIDTH", false);
    static const bool early_pause =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_EARLY_PAUSE", false);
    static const bool joint_enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_JOINT_CONTROL", true);
    const bool joint = greedy && joint_enabled;
    static const bool phase_draft_enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_PHASE_CAP", false);
    PhaseDraftControl* phase_draft = nullptr;
    if (phase_draft_enabled && greedy && !sampled && !fixed_draft_cap &&
        before_anchor == st.block && (st.block == Block::kThinking || st.block == Block::kText))
      phase_draft = &st.phase_draft[st.block == Block::kText ? 1 : 0];
    static const bool use_copy_transition =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_COPY_TRANSITION", false);
    static const bool budget_unverified_proposals =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_DISCARDED_BUDGET", false);
    const bool copy_transition =
        (use_copy_transition || budget_unverified_proposals) && greedy && !sampled;
    DiscardedDraftBudget* discarded_budget = nullptr;
    if (budget_unverified_proposals && greedy && !sampled && !fixed_draft_cap &&
        before_anchor == st.block && (st.block == Block::kThinking || st.block == Block::kText))
      discarded_budget = &st.discarded_draft_budget[st.block == Block::kText ? 1 : 0];
    const bool after_copy_rejection = copy_transition &&
        std::exchange(st.rejected_copy_position, std::nullopt) == ss.position();
    static const bool include_discarded_proposals =
        IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_OBSERVE_ZERO_WIDTH", false);
    const bool observe_discarded = joint && include_discarded_proposals &&
                                   !choose_before_propose;
    int proposal_cap = 0;
    double paid_proposal_ms = 0.0;
    static const bool use_agreement =
        IsCacheOptionEnabled("GUFO_INKLING2_LOOP_HEAD_DSPARK_AGREEMENT", false);
    Drafter::ProposalInfo proposal_info{};
    const bool prefix_policy = greedy && !choose_before_propose &&
                               !engine_->has_calibrated_loop_head();
    auto& prefix_control = st.prefix_control;
    const bool paused = prefix_policy && early_pause && !copied &&
                        prefix_control.skip > 0;
    const bool probing = prefix_policy && early_pause &&
                         prefix_control.skip == 0 && prefix_control.probe;
    if (paused && !sparse_paused && !sparse_probe && --prefix_control.skip == 0)
      prefix_control.probe = true;
    if (!copied && !sparse_paused && budget > 0 && engine_->DraftReady(ss) &&
        (choose_before_propose || joint || sparse_probe || st.backoff.Draft()) &&
        (!paused || sparse_probe)) {
      n = static_cast<int>(std::min<std::size_t>(
          {static_cast<std::size_t>(max_draft_), budget, rows_room}));
      if (prefix_policy && adaptive_width && prefix_control.limit > 0)
        n = std::min(n, prefix_control.limit);
      if (probing || (!fixed_draft_cap && after_copy_rejection))
        n = std::min(n, 2);
      if (sparse_probe)
        n = std::min(n, AdaptiveSparseControl::kProbeDrafts);
      if (fixed_draft_cap) {
        n = std::min(n, *fixed_draft_cap);
      } else if (joint) {
        const std::lock_guard lock(dsp_mutex_);
        proposal_info.skip_loop_head = st.joint_loop_cooldown > 0;
        auto& history = st.joint_last_loop && !proposal_info.skip_loop_head
                            ? st.loop_joint_control : st.joint_control;
        const double local_plain = draft_feedback ? draft_feedback->VerifyAndCommit(1) : 0;
        if (cost_width) {
          const double plain_cost = sparse_cost_here ? st.sparse_text_ar_timing.milliseconds
              : local_plain > 0 ? local_plain : plain_greedy_ms_;
          // 疎ARをウォームアップして計り、GPUの追加同期なしで比較する。
          n = sparse_cost_here && plain_cost == 0.0
              ? 0 : history.ChooseCostWidth({n, costs_, plain_cost, *draft_feedback});
        }
        else if (!sparse_probe)
          n = history.Choose(n, costs_, local_plain > 0 ? local_plain : plain_greedy_ms_,
                             observe_discarded, draft_feedback);
      }
      if (phase_draft && n > 0 && !sparse_probe) {
        const int requested = n;
        n = phase_draft->Cap(requested);
        if (n != requested) {
          if (const char* trace = std::getenv("GUFO_INKLING2_COPY_VERIFY");
              trace && std::string_view(trace) == "trace")
            std::fprintf(stderr, "inkling2 dspark-phase-cap pos=%zu requested=%d cap=%d\n",
                         ss.position(), requested, n);
        }
      }
      if (discarded_budget && n > 0 && !sparse_probe) {
        const int requested = n;
        n = discarded_budget->Cap(requested);
        if (n != requested || after_copy_rejection) {
          if (const char* trace = std::getenv("GUFO_INKLING2_COPY_VERIFY");
              trace && std::string_view(trace) == "trace")
            std::fprintf(stderr,
                         "inkling2 dspark-discarded-budget pos=%zu requested=%d cap=%d after_copy=%d\n",
                         ss.position(), requested, n, after_copy_rejection);
        }
      }
      if (n > 0) {  // stop once the width policy would not verify another
        if (joint && proposal_info.skip_loop_head)
          --st.joint_loop_cooldown;
        proposal_cap = n;
        const struct {
          const DsparkCalibration& calibration;
          const DecodeVerifyFeedback* feedback;
        } decision_inputs{cal, draft_feedback};
        const Drafter::More more = choose_before_propose ? Drafter::More{} :
            Drafter::More{[this, &decision_inputs](int i, const float* p) {
              const std::lock_guard lock(dsp_mutex_);
              return ChooseDsparkWidth(p, i, decision_inputs.calibration, costs_,
                                       -1, -1, decision_inputs.feedback) == i;
            }};
        const auto proposal_start = discarded_budget ? Clock::now() : Clock::time_point{};
        n = engine_->Propose(
            ss, static_cast<std::int32_t>(a), n, drafts, conf, more,
            mode.coupled ? &mode.cp : nullptr, joint ? &proposal_info : nullptr);
        if (discarded_budget)
          paid_proposal_ms = std::chrono::duration<double, std::milli>(
              Clock::now() - proposal_start).count();
      }
    }
    const auto t1 = Clock::now();
    const bool observed_agreement = joint && use_agreement && !copied && n > 0 &&
                                    !choose_before_propose &&
                                    !proposal_info.from_loop_head &&
                                    proposal_info.first_loop_candidate >= 0;
    const bool agrees = observed_agreement &&
                        proposal_info.first_loop_candidate == drafts[0];
    const std::int32_t first_dspark = observed_agreement ? drafts[0] : -1;
    int width = 0;
    int original_agreement_width = -1;
    {
      const std::lock_guard lock(dsp_mutex_);
      if (n > 0 && !copied)
        costs_.ObserveDraft(
            n, std::chrono::duration<double, std::milli>(t1 - t0).count());
      width = copied  ? copy_width
              : choose_before_propose ? n
              : n > 0 ? ChooseDsparkWidth(conf, n, cal, costs_, -1, -1, draft_feedback)
                      : 0;
      if (observed_agreement) {
        const double base = cal.Estimate(conf[0]);
        const double estimated = st.loop_agreement.ShrinkEstimate(agrees, base);
        if (width > 0 && estimated < base) {
          const int adjusted = ChooseDsparkWidth(conf, n, cal, costs_, -1,
                                                 estimated, draft_feedback);
          if (adjusted < width) {
            original_agreement_width = width;
            width = adjusted;
          }
        }
      }
    }
    const bool short_agreement = short_copy && match_length < kLongCopyMatch;
    if (!copied && (short_agreement || guarded_ambiguous) && greedy &&
        width >= kAgreeTokens &&
        matched_count >= kAgreeTokens &&
        std::equal(matched_copy, matched_copy + kAgreeTokens, drafts)) {
      const int copy_count = guard_copy_source ? std::min(matched_count, width)
                                              : matched_count;
      std::copy_n(matched_copy, copy_count, drafts);
      copy_start = match_start;
      copy_width = copy_count;
      width = copy_count;
      copy_only = copied = true;
      guarded_agreement = guard_copy_source;
    }
    if (sparse_probe && n > 0 && !copied)
      width = std::max(1, width);
    if (!copied && lookup_ready && greedy && !long_copy && !short_copy) {
      // the drafter's proposals, then the copy their context continues
      const std::size_t cap = std::min<std::size_t>(
          {static_cast<std::size_t>(copy_cap - 1), budget, rows_room});
      if (cap > static_cast<std::size_t>(width)) {
        // (the anchor is already in the history)
        std::int32_t tail[Engine::kMaxVerifyRows];
        std::copy(drafts, drafts + width, tail);
        const int c = CopyAfter(st, std::span<const std::int32_t>(tail, width),
                                cap - static_cast<std::size_t>(width),
                                drafts + width, &copy_start, nullptr);
        if (c > 0) {
          draft_width = width;
          copy_width = c;
          width += c;
        }
      }
    }
    const std::size_t pos = ss.position();
    const auto proposed_rows = static_cast<std::size_t>(width) + 1;
    const bool check_continuity =
        copy_width_continuity_ && greedy && copy_only && copy_width > 0;
    const auto edit_source = continuation_offset.value_or(
        near_offset.value_or(resume ? resume->offset : edit_offset.value_or(copy_start)));
    const CopyVerifyCursor cursor{copy_kind, edit_source, pos};
    const bool contiguous = check_continuity && st.copy_verify_cursor == cursor;
    const auto history_match = fallback_match_length > 0
        ? fallback_match_length : match_length;
    auto limited = proposed_rows;
    if (check_continuity && !continuation_offset) {
      // 明示編集では、提案が変更位置を含むという条件を保つ。
      const auto required_rows =
          edit_offset ? st.prompt->edit_copy_seam - *edit_offset + 2 : 0;
      limited = LimitCopyVerifyWidth(
          {proposed_rows, match_length, required_rows}, contiguous);
    }
    const bool limit_short_history =
        copy_width_short_history_ && greedy && copy_only &&
        limited > kFirstCopyVerifyRows &&
        IsShortHistoryCopy(copy_kind, history_match);
    if (limit_short_history)
      limited = kFirstCopyVerifyRows;
    CopyPrefixFeedback* copy_feedback = nullptr;
    if (copy_cost_enabled && copy_only && copy_width > 0) {
      if (!st.copy_cost_feedback)
        st.copy_cost_feedback = std::make_unique<Inkling2State::CopyCostFeedback>();
      const auto source = static_cast<std::size_t>(copy_kind);
      const bool has_cursor = contiguous || continuation_offset.has_value();
      copy_feedback = &(*st.copy_cost_feedback)[source][has_cursor];
      // 従来の明示編集では最初の提案が変更境界をまたぐ。
      const auto seam_offset = edit_handoff ? continuation_offset : edit_offset;
      const auto required = !edit_boundary_width && seam_offset
          ? st.prompt->edit_copy_seam - *seam_offset + 2 : 2;
      limited = copy_feedback->Choose(
          {limited, required, std::chrono::duration<double, std::milli>(t1 - t0).count()},
          *decode_feedback);
    }
    const bool edit_width_limited = edit_boundary_width && copy_only && copy_width > 0 &&
                                    copy_kind == CopyKind::kEdit;
    if (edit_width_limited) {
      const auto cap = st.edit_source_ramp.Rows(cursor);
      limited = std::min(limited, static_cast<std::size_t>(cap));
      limited = 1 + LimitEditCopyAtSeam(edit_source, st.prompt->edit_copy_seam, limited - 1);
    }
    if (limited < proposed_rows) {
      const auto removed = proposed_rows - limited;
      width -= static_cast<int>(removed);
      copy_width -= static_cast<int>(removed);
      periodic_rows -= std::min(periodic_rows, removed);
    }
    const bool sparse_verification = engine_->sparse_verify_enabled();
    bool allow_sparse = true;
    if (sparse_ar_only) {
      allow_sparse = width == 0 && sparse_text_anchor;
    } else if (sparse_verification && SparseKvTextOnly()) {
      // 候補を採択した場合のブロック状態を追い、注意方式が変わる位置の手前で区切る。
      auto block = st.block;
      allow_sparse = before_anchor == Block::kText && block == Block::kText;
      int homogeneous = 0;
      if (engine_->sparse_decode_only_with_verify())
        homogeneous = width;
      for (; homogeneous < width; ++homogeneous) {
        const auto next = NextBlock(st, block, static_cast<g::TextRunnerToken>(drafts[homogeneous]));
        if ((block == Block::kText && next == Block::kText) != allow_sparse)
          break;
        block = next;
      }
      const int removed_copy = std::min(copy_width, width - homogeneous);
      copy_width -= removed_copy;
      periodic_rows -= std::min(periodic_rows, static_cast<std::size_t>(removed_copy));
      draft_width = std::min(draft_width, homogeneous);
      width = homogeneous;
    }
    const bool sparse_step = sparse_paused && width == 0 &&
                             (!sparse_ar_only || allow_sparse);
    if (adaptive_sparse) {
      allow_sparse = sparse_step;
      if (sparse_eligible && !copied && copy_width > 0)
        sparse_policy.Interrupt(true);
    }
    if (engine_->sparse_decode_mandatory_enabled())
      allow_sparse = allow_sparse && st.sparse_mandatory_bound &&
                     width == 0 && before_anchor == Block::kText &&
                     st.block == Block::kText && IsApproximateBodyToken(a);
    std::vector<std::int32_t> rows{static_cast<std::int32_t>(a)};
    rows.insert(rows.end(), drafts, drafts + width);
    std::span<const float> out;
    std::int32_t amax[Engine::kMaxVerifyRows] = {};
    std::int32_t gpu_samp[Engine::kMaxVerifyRows] = {};
    std::array<std::uint64_t, Engine::kMaxVerifyRows + 1> gpu_draws{};
    const bool use_gpu_linear =
        mode.gpu_linear &&
        pos + static_cast<std::size_t>(width) + 1 < max_context_;
    // 実候補で一括方式と同じ計測ができるよう、長い複写だけを対象にする。
    std::string_view copy_verify_mode;
    if (greedy && (copy_width > 0 || guarded_source_checked)) {
      if (const char* value = std::getenv("GUFO_INKLING2_COPY_VERIFY"))
        copy_verify_mode = value;
    }
    CopyVerifyHistory* history = nullptr;
    if (adaptive_copy_verify_ && greedy && !sampled && copy_only &&
        copy_width > 0 && rows.size() >= kMinAdaptiveCopyVerifyRows) {
      history = &st.copy_verify_histories[static_cast<std::size_t>(copy_kind)]
                                        [GetCopyVerifyWidthBand(rows.size())];
    }
    const bool adaptive_staged =
        history && CanStageCopyVerification(*history, rows.size(), st.copy_run);
    static const bool boundary_stage_enabled =
        IsCacheOptionEnabled("GUFO_INKLING2_COPY_STAGE_BY_BOUNDARY", false);
    CopyStageEvidence* stage_evidence = nullptr;
    bool boundary_staged = false;
    if (boundary_stage_enabled && greedy && !sampled && copy_only && copy_width > 0 &&
        rows.size() >= kMinAdaptiveCopyVerifyRows) {
      const bool at_seam = edit_offset || edit_handoff ||
          (continuation_offset && *continuation_offset <= st.prompt->edit_copy_seam &&
           st.prompt->edit_copy_seam - *continuation_offset < static_cast<std::size_t>(width));
      stage_evidence = &st.copy_stage_by_boundary[static_cast<std::size_t>(copy_kind)]
                                               [GetCopyVerifyWidthBand(rows.size())][at_seam];
      boundary_staged = (!st.copy_run || at_seam) && stage_evidence->CanStage();
    }
    const bool staged_wide = trial_wide_stage && continuation_offset &&
                             rows.size() == Engine::kMaxVerifyRows;
    const bool staged_copy = staged_wide || adaptive_staged || boundary_staged ||
        (copy_verify_mode == "staged" && rows.size() > kFirstCopyVerifyRows);
    const std::size_t verify_rows = staged_wide ? Engine::kStandardVerifyRows
                                    : staged_copy ? kFirstCopyVerifyRows
                                                  : rows.size();
    const auto copy_min_rows = engine_->e4m3_text_copy_min_rows();
    const auto candidates = std::span(rows).subspan(1);
    const bool combined_dense_kv = engine_->combined_dense_kv_enabled();
    const auto is_body_token = [&](std::int32_t candidate) {
      return IsApproximateBodyToken(static_cast<g::TextRunnerToken>(candidate));
    };
    const auto stays_in_text = [&](std::int32_t candidate) {
      return combined_dense_kv ? is_body_token(candidate)
          : StaysInText(st, static_cast<g::TextRunnerToken>(candidate));
    };
    const bool anchor_in_text =
        before_anchor == Block::kText && st.block == Block::kText;
    const bool allow_approx_body = !staged_copy &&
        ((combined_dense_kv && CanUseBodyInt8Qk(anchor_in_text, rows, is_body_token)) ||
         (engine_->mxfp8_body_kv_enabled() &&
          CanUseApproximateBody(anchor_in_text, rows, is_body_token)));
    const bool e4m3_eligible = !staged_copy &&
        (!combined_dense_kv || IsApproximateBodyToken(a)) &&
        CanUseE4m3TextCopy(
            {.greedy = greedy,
             .continuing = st.copy_run,
             .before_anchor_is_text = before_anchor == Block::kText,
             .after_anchor_is_text = st.block == Block::kText,
             .pure_copy = copy_only && copy_width == width && periodic_rows == 0,
             .minimum_rows = copy_min_rows},
            candidates, stays_in_text);
    static const bool budget_e4m3_packing =
        IsCacheOptionEnabled("GUFO_INKLING2_APPROX_E4M3_PACK_BUDGET", false);
    bool allow_e4m3_text_copy = e4m3_eligible;
    if (budget_e4m3_packing && e4m3_eligible) {
      const auto pending = engine_->e4m3_pending_history_rows(ss);
      if (pending != 0) {
        const auto remaining = copy_kind == CopyKind::kEdit
            ? st.prompt->edit_copy_tokens.size() -
                  std::min(edit_source, st.prompt->edit_copy_tokens.size())
            : st.lookup.IndexedTokens() - std::min(copy_start, st.lookup.IndexedTokens());
        allow_e4m3_text_copy =
            CanAmortizeE4m3Packing(pending, std::min(remaining, budget), rows.size());
        if (copy_verify_mode == "trace")
          std::fprintf(stderr,
                       "inkling2 e4m3-pack-budget pos=%zu pending=%zu remaining=%zu allow=%d\n",
                       pos, pending, std::min(remaining, budget), allow_e4m3_text_copy);
      }
    }
    std::size_t evaluated_rows = verify_rows;
    static const bool gpu_greedy_commit =
        IsCacheOptionEnabled(kGpuGreedyCommitOption, false);
    const auto& sampler_config = working.config();
    const bool commit_on_device = gpu_greedy_commit && !staged_copy &&
        verify_rows > 1 && greedy && st.block == Block::kText &&
        !st.budget_closed && !st.call_required &&
        sampler_config.can_use_unmodified_argmax() &&
        working.CanSelectArgmax(0, false) && budget >= verify_rows - 1 &&
        pos + verify_rows < max_context_ &&
        std::all_of(rows.begin() + 1, rows.end(), [&](std::int32_t candidate) {
          return IsApproximateBodyToken(static_cast<g::TextRunnerToken>(candidate));
        });
    std::size_t device_keep = 0;
    std::array<Engine::LinearSample, Engine::kMaxVerifyRows> ls{};
    if (use_gpu_linear) {
      auto ahead = working;
      const auto& scfg = working.config();
      for (int j = 0; j <= width; ++j) {
        gpu_draws[j] = ahead.rng_state();
        ls[j] = {.temperature = scfg.temperature,
                 .min_p = scfg.min_p,
                 .u = ahead.Uniform()};
      }
      gpu_draws[width + 1] = ahead.rng_state();
    }
    if (width == 0) {
      // Nothing to verify: a plain decode step (logits left on the device
      // when greedy or GPU-sampled).
      if (greedy) {
        engine_->Step(ss, static_cast<std::int32_t>(a), amax, allow_sparse,
                      allow_approx_body);
      } else if (use_gpu_linear) {
        const std::int32_t id = static_cast<std::int32_t>(a);
        Session* const sp = &ss;
        const bool host = false;
        engine_->DecodeBatchRows(
            std::span<Session* const>(&sp, 1),
            std::span<const std::int32_t>(&id, 1),
            std::span<const bool>(&host, 1), nullptr, nullptr,
            std::span<const Engine::LinearSample>(ls.data(), 1), gpu_samp,
            allow_sparse, allow_approx_body);
      } else {
        // the row's logits through the pinned buffer (the session keeps its
        // copy on the device)
        const std::int32_t id = static_cast<std::int32_t>(a);
        Session* const sp = &ss;
        const bool host = true;
        engine_->DecodeBatchRows(std::span<Session* const>(&sp, 1),
                                 std::span<const std::int32_t>(&id, 1),
                                 std::span<const bool>(&host, 1), &out,
                                 nullptr, {}, nullptr, allow_sparse, allow_approx_body);
      }
    } else {
      engine_->Verify(ss, std::span(rows).first(verify_rows),
                      (greedy || use_gpu_linear) ? nullptr : &out,
                      greedy ? amax : nullptr,
                      use_gpu_linear ? std::span<const Engine::LinearSample>(
                                           ls.data(), verify_rows)
                                     : std::span<const Engine::LinearSample>{},
                      use_gpu_linear ? gpu_samp : nullptr, allow_sparse,
                      allow_e4m3_text_copy, allow_approx_body,
                      commit_on_device ? &device_keep : nullptr);
    }
    const auto t2 = Clock::now();
    const std::size_t decided_rows = commit_on_device ? device_keep : verify_rows;
    std::size_t keep =
        Resolve(st, working, step, budget, pos, static_cast<int>(decided_rows) - 1,
                drafts, out, amax,
                greedy, 0, use_gpu_linear ? gpu_samp : nullptr,
                use_gpu_linear ? gpu_draws.data() : nullptr);
    if (width > 0) {
      static const bool adaptive_commit =
          IsCacheOptionEnabled("GUFO_INKLING2_IFCACHE_DSPARK_COMMIT_ADAPTIVE", false);
      std::size_t trusted_copy_ahead = 0;
      if (adaptive_commit && !staged_copy && copy_only && periodic_rows == 0 &&
          keep == rows.size() && !step.stop && st.pending &&
          (continuation_offset || edit_offset)) {
        const auto offset = continuation_offset.value_or(edit_offset.value_or(0));
        const auto& edited = st.prompt->edit_copy_tokens;
        const auto next = FindEditContinuation(
            edited, {pos + keep, offset + keep - 1},
            static_cast<std::int32_t>(st.pending->token));
        if (next)
          trusted_copy_ahead = std::min(budget, edited.size() - next->anchor_offset);
      }
      engine_->CommitVerify(ss, keep, {}, trusted_copy_ahead);  // keep logits on device
    }
    if (staged_copy && keep == verify_rows && !step.stop && budget > 0 && st.pending &&
        st.pending->token ==
            static_cast<g::TextRunnerToken>(rows[verify_rows])) {
      auto continuation = TakeAnchor(st, working);
      step.selections.push_back(std::move(continuation));
      --budget;
      const auto remaining = std::span(rows).subspan(verify_rows);
      engine_->Verify(ss, remaining, nullptr, amax, {}, nullptr, allow_sparse);
      evaluated_rows += remaining.size();
      const std::size_t extra =
          Resolve(st, working, step, budget, pos + verify_rows,
                  static_cast<int>(remaining.size()) - 1,
                  drafts + verify_rows, {}, amax, true);
      engine_->CommitVerify(ss, extra, {});
      keep += extra;
    }
    sampler.CopyDrawStateFrom(working);
    const auto t3 = Clock::now();
    const double cycle = std::chrono::duration<double, std::milli>(t3 - t0).count();
    const bool sparse_text_step = sparse_ar_only && width == 0 && allow_sparse &&
                                  !engine_->sparse_decode_mandatory_enabled();
    const bool isolated_sparse_step = sparse_step || sparse_text_step;
    if (sparse_cost_here && sparse_text_step && n == 0 && !copied && !step.stop)
      st.sparse_text_ar_timing.Observe(cycle);
    if (sparse_cost_here && (budget == 0 || step.stop))
      std::fprintf(stderr, "inkling2 sparse-text-ar steps=%zu ms=%.4f\n",
                   st.sparse_text_ar_timing.steps, st.sparse_text_ar_timing.milliseconds);
    if ((guarded_source_checked || guarded_agreement) && copy_verify_mode == "trace")
      std::fprintf(stderr, "inkling2 copy-source-guard pos=%zu ambiguous=%d agreed=%d kept=%zu\n",
                   pos, guarded_ambiguous, guarded_agreement, keep);
    if (sparse_step) {
      sparse_policy.ObserveSparse(cycle);
    } else if (sparse_eligible && n > 0 && !copied && copy_width == 0 && !step.stop) {
      const auto previous_pauses = sparse_policy.pauses;
      sparse_policy.ObserveDraft(static_cast<int>(keep), cycle);
      if (previous_pauses == 0 && sparse_policy.pauses != 0)
        std::fprintf(stderr, "inkling2 sparse-adaptive armed pos=%zu cycle_ms=%.3f\n",
                     pos, cycle);
    }
    if (adaptive_sparse && (budget == 0 || step.stop))
      ReportAdaptiveSparse(sparse_policy);
    if (decode_feedback && !staged_copy && !step.stop && !isolated_sparse_step) {
      decode_feedback->Observe(
          static_cast<int>(rows.size()),
          std::chrono::duration<double, std::milli>(t2 - t1).count(),
          std::chrono::duration<double, std::milli>(t3 - t2).count());
      if (copy_feedback)
        copy_feedback->Observe(rows.size(), keep);
    }
    if (history && !step.stop)
      *history = ObserveCopyVerification(*history, rows.size(), keep);
    if (stage_evidence && !step.stop)
      stage_evidence->Observe(keep);
    if (boundary_staged && copy_verify_mode == "trace")
      std::fprintf(stderr, "inkling2 copy-boundary-stage pos=%zu planned=%zu evaluated=%zu kept=%zu\n",
                   pos, rows.size(), evaluated_rows, keep);
    if (check_continuity && keep == rows.size() && !step.stop) {
      st.copy_verify_cursor = {cursor.kind, cursor.source + keep, pos + keep};
    } else if (copy_width_continuity_) {
      st.copy_verify_cursor.reset();
    }
    if (source_ramp_cursor && copy_only && copy_kind == CopyKind::kHistory) {
      st.history_source_ramp.Observe(*source_ramp_cursor, ramp,
                                     static_cast<int>(rows.size()),
                                     static_cast<int>(keep), step.stop);
    } else if (use_source_ramp) {
      st.history_source_ramp.next.reset();
    }
    if (edit_width_limited) {
      st.edit_source_ramp.Observe(cursor, CopyRamp::kStep48,
                                   static_cast<int>(rows.size()),
                                   static_cast<int>(keep), step.stop);
      if (copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-boundary-width pos=%zu source=%zu seam=%zu rows=%zu kept=%zu\n",
                     pos, edit_source, st.prompt->edit_copy_seam, rows.size(), keep);
    } else if (edit_boundary_width) {
      st.edit_source_ramp.next.reset();
    }
    const int kept = static_cast<int>(keep) - 1;  // proposals kept
    if (phase_draft && !isolated_sparse_step && !copied && copy_width == 0 && !step.stop &&
        !proposal_info.from_loop_head) {
      if (n == 0 && width == 0)
        phase_draft->ObservePlain(cycle);
      else if (n > 0 && width > 0)
        phase_draft->ObserveProposal(proposal_cap, width, kept, cycle);
    }
    const int drafted = copied ? 0 : width - copy_width;
    if (observed_agreement && (keep > 1 || st.pending.has_value())) {
      const auto selected = keep > 1 ? static_cast<g::TextRunnerToken>(drafts[0])
                                     : st.pending->token;
      st.loop_agreement.Observe(
          agrees, selected == static_cast<g::TextRunnerToken>(first_dspark));
    }
    if (original_agreement_width >= 0 && !copied && copy_width == 0) {
      ++st.loop_agreement.changed_width;
      st.loop_agreement.removed_rows +=
          static_cast<unsigned>(original_agreement_width - width);
    }
    if (joint && use_agreement && (budget == 0 || step.stop))
      std::fprintf(stderr,
                   "inkling2 joint-agreement matches=%u/%u mismatches=%u/%u width_changes=%u removed_rows=%u\n",
                   st.loop_agreement.kept[1], st.loop_agreement.seen[1],
                   st.loop_agreement.kept[0], st.loop_agreement.seen[0],
                   st.loop_agreement.changed_width, st.loop_agreement.removed_rows);
    {
      const std::lock_guard lock(dsp_mutex_);
      if (!staged_copy && !isolated_sparse_step &&
          rows.size() <= static_cast<std::size_t>(DsparkCosts::kMaxRows))
        costs_.ObserveVerify(
            static_cast<int>(rows.size()),
            std::chrono::duration<double, std::milli>(t2 - t1).count());
      const int binned = copy_only ? (copy_conf ? width : 0) : drafted;
      for (int j = 0; j < binned && j <= kept; ++j)
        cal.Observe(conf[j], j + 1 <= kept);
      // what a plain step costs requests of this kind (host sampling included)
      double& plain = greedy ? plain_greedy_ms_ : plain_sampled_ms_;
      if (discarded_budget && n > 0 && !copied && copy_width == 0 && !isolated_sparse_step &&
          !proposal_info.from_loop_head) {
        discarded_budget->Observe(width, paid_proposal_ms, plain);
      }
      if (!isolated_sparse_step && n == 0 && !copied && (!draft_feedback || width == 0))
        plain += 0.1 * (cycle - plain);
      else if (!isolated_sparse_step && !joint && !copied && copy_width == 0)
        st.backoff.Observe(static_cast<int>(keep), cycle, plain);
      if (joint && !copied && copy_width == 0 && n > 0) {
        st.joint_last_loop = proposal_info.from_loop_head;
        auto& history = st.joint_last_loop ? st.loop_joint_control
                                           : st.joint_control;
        if (width > 0)
          history.Observe(width, kept, cycle);
        if (cost_width && !step.stop && !isolated_sparse_step)
          history.ObserveProposal(proposal_cap, width, static_cast<int>(keep), cycle);
        if (observe_discarded && !step.stop) {
          history.ObserveProposal(proposal_cap, width, static_cast<int>(keep), cycle);
          if (width == 0 && st.pending)
            history.ObserveUnverifiedFirst(
                static_cast<g::TextRunnerToken>(drafts[0]) == st.pending->token);
        }
        if (proposal_info.first_loop_candidate >= 0 &&
            (keep > 1 || st.pending.has_value())) {
          const auto selected = keep > 1 ? static_cast<g::TextRunnerToken>(drafts[0])
                                         : st.pending->token;
          st.joint_loop_misses =
              static_cast<g::TextRunnerToken>(proposal_info.first_loop_candidate) ==
                      selected
                  ? 0 : st.joint_loop_misses + 1;
          if (st.joint_loop_misses >= 3 && cycle > plain * keep) {
            st.joint_loop_cooldown = 4;
            st.joint_loop_misses = 0;
          }
        }
      }
      if (prefix_policy && !copied && copy_width == 0 && width > 0) {
        prefix_control.Observe(width, kept, static_cast<int>(max_draft_), adaptive_width,
                               early_pause);
      }
    }
    if (width > 0) {
      step.draft_rounds = 1;
      step.draft_tokens = static_cast<std::size_t>(width);
      step.draft_accepted_tokens = keep - 1;
    }
    if (choose_before_propose && !copied) {
      ++st.draft_width_trace.requested[proposal_cap];
      ++st.draft_width_trace.verified[drafted];
    }
    if (choose_before_propose && (budget == 0 || step.stop))
      st.draft_width_trace.Report();
    if (copy_width > 0) {
      const int copy_kept = std::max(0, kept - draft_width);
      step.lookup_tokens = static_cast<std::size_t>(copy_width);
      step.lookup_accepted_tokens = static_cast<std::size_t>(copy_kept);
      if (copy_verify_mode == "staged" ? staged_copy : copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-verify mode=%s pos=%zu rows=%zu "
                     "evaluated=%zu kept=%zu copy_only=%d match=%zu cycle_ms=%.3f "
                     "adaptive=%d kind=%zu\n",
                     staged_copy ? "staged" : "trace", pos, rows.size(),
                     evaluated_rows, keep, copy_only, match_length,
                     std::chrono::duration<double, std::milli>(t3 - t0).count(),
                     adaptive_copy_verify_, static_cast<std::size_t>(copy_kind));
      if (allow_e4m3_text_copy && copy_verify_mode == "trace")
        std::fprintf(stderr, "inkling2 e4m3-text-copy pos=%zu rows=%zu kept=%zu\n",
                     pos, evaluated_rows, keep);
      if (check_continuity && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-width-continuity pos=%zu proposed=%zu rows=%zu "
                     "evaluated=%zu kept=%zu contiguous=%d match=%zu kind=%zu\n",
                     pos, proposed_rows, rows.size(), evaluated_rows, keep,
                     contiguous, match_length, static_cast<std::size_t>(copy_kind));
      if (source_ramp_cursor && copy_verify_mode == "trace")
        std::fprintf(stderr, "inkling2 copy-cursor-ramp pos=%zu source=%zu cap=%d rows=%zu\n",
                     pos, source_ramp_cursor->source, copy_cap, rows.size());
      if (limit_short_history && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-width-short-history pos=%zu proposed=%zu "
                     "rows=%zu evaluated=%zu kept=%zu match=%zu\n",
                     pos, proposed_rows, rows.size(), evaluated_rows, keep,
                     history_match);
      const auto source_width = static_cast<std::size_t>(copy_width) - periodic_rows;
      const auto source_kept = std::min(source_width, static_cast<std::size_t>(copy_kept));
      if (!edit_offset && !resume && !continuation_offset && !near_offset)
        st.lookup.Observe(copy_start, source_width, source_kept);
      if (edit_offset && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-copy pos=%zu offset=%zu seam=%zu proposed=%d kept=%d indexed=%d\n",
                     pos, *edit_offset, st.prompt->edit_copy_seam, copy_width, copy_kept,
                     static_cast<int>(st.prompt->edit_seam_index != nullptr));
      if (continuation_offset && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-continue pos=%zu offset=%zu proposed=%d kept=%d\n",
                     pos, *continuation_offset, copy_width, copy_kept);
      if (edit_handoff && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-handoff pos=%zu offset=%zu rows=%d proposed=%d kept=%d\n",
                     pos, *continuation_offset, copy_cap, copy_width, copy_kept);
      if (near_offset && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-near pos=%zu offset=%zu proposed=%d kept=%d\n",
                     pos, *near_offset, copy_width, copy_kept);
      if (resume && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 edit-resume pos=%zu offset=%zu keys=%d proposed=%d kept=%d\n",
                     pos, resume->offset, resume->two_keys ? 2 : 1, copy_width, copy_kept);
      if (periodic_rows > 0 && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-periodic pos=%zu proposed=%zu accepted=%zu "
                     "source=%zu rows=%zu\n",
                     pos, periodic_rows, static_cast<std::size_t>(copy_kept) - source_kept,
                     source_width, rows.size());
      st.copy_backoff.Observe(copy_width, copy_kept);
      const bool whole = kept == width;
      if (trial_wide && whole && !step.stop && st.pending && copy_only &&
          rows.size() >= Engine::kStandardVerifyRows &&
          (edit_offset || continuation_offset)) {
        const std::size_t source = continuation_offset.value_or(edit_offset.value_or(0));
        const auto next = FindEditContinuation(
            st.prompt->edit_copy_tokens, {pos + keep, source + keep - 1},
            static_cast<std::int32_t>(st.pending->token));
        if (next) {
          st.wide_edit_cursor = CopyVerifyCursor{
              CopyKind::kEdit, next->anchor_offset + 1, next->position};
          const int prior = trusted_edit(source) ? previous_wide_streak : 0;
          st.wide_edit_streak = std::min(prior + 1, kWideEditMinStreak);
        }
      }
      if (copy_transition && copy_only && !whole && !step.stop && st.pending &&
          (use_copy_transition || keep <= kFirstCopyVerifyRows))
        st.rejected_copy_position = pos + keep;
      if (early_copy && whole && !step.stop && st.pending) {
        const auto next = FindEditContinuation(
            st.prompt->edit_copy_tokens,
            {pos + keep, *continuation_offset + static_cast<std::size_t>(width)},
            static_cast<std::int32_t>(st.pending->token));
        if (next) {
          const bool inherit_history_ramp = previous_early &&
              previous_early->inherit_history_ramp && !edit_handoff;
          const int legacy_cap =
              std::min(copy_cap, static_cast<int>(Engine::kStandardVerifyRows));
          const int next_rows = legacy_cap < kSteppedCopyMinRows ||
              (inherit_history_ramp && !stepped)
              ? legacy_cap
              : AdvanceCopyRamp(inherit_history_ramp ? ramp : CopyRamp::kStep48,
                                legacy_cap, static_cast<int>(keep),
                                width + 1);
          st.early_edit_continuation = EarlyEditContinuation{
              *next, next_rows, inherit_history_ramp};
        }
      }
      // 変更境界での棄却は、主モデルの訂正が編集列と合う場合だけ引き継ぐ。
      const bool cursor_seam_reject =
          early_handoff_offset && st.prompt->edit_seam_index &&
          RejectedAtEditSeam(*early_handoff_offset, st.prompt->edit_copy_seam,
                             static_cast<std::size_t>(kept),
                             static_cast<std::size_t>(width));
      if (early_handoff_offset && !step.stop && st.pending && copy_only &&
          width == copy_width &&
          (cursor_seam_reject ||
           (whole && static_cast<std::size_t>(width) <=
                         st.prompt->edit_copy_seam - *early_handoff_offset))) {
        const auto next = FindEditContinuation(
            st.prompt->edit_copy_tokens,
            {pos + keep, *early_handoff_offset + static_cast<std::size_t>(kept)},
            static_cast<std::int32_t>(st.pending->token));
        if (next) {
          const int next_rows = stepped
              ? AdvanceCopyRamp(ramp, copy_cap, static_cast<int>(keep), width + 1)
              : copy_cap;
          st.early_edit_continuation = EarlyEditContinuation{*next, next_rows, true};
          if (copy_verify_mode == "trace")
            std::fprintf(stderr,
                         "inkling2 edit-early-handoff pos=%zu offset=%zu rows=%d accepted=%d seam_reject=%d\n",
                         pos, next->anchor_offset, next_rows, kept,
                         static_cast<int>(cursor_seam_reject));
        }
      }
      if (continue_edit && whole && !step.stop && st.pending &&
          !early_copy &&
          (edit_boundary_width || rows.size() == Engine::kStandardVerifyRows ||
           rows.size() == Engine::kMaxVerifyRows) &&
          (edit_offset || continuation_offset)) {
        const auto offset = continuation_offset.value_or(edit_offset.value_or(0));
        st.edit_continuation = FindEditContinuation(
            st.prompt->edit_copy_tokens, {pos + keep, offset + static_cast<std::size_t>(width)},
            static_cast<std::int32_t>(st.pending->token));
      }
      if (near_edit && (edit_offset || continuation_offset)) {
        st.edit_near.reset();
        if (!step.stop && st.pending) {
          const auto offset = continuation_offset.value_or(edit_offset.value_or(0));
          const auto expected = offset + static_cast<std::size_t>(kept);
          const auto& edited = st.prompt->edit_copy_tokens;
          if (expected < edited.size() &&
              edited[expected] != static_cast<std::int32_t>(st.pending->token))
            st.edit_near = EditContinuation{pos + keep, expected};
        }
      }
      st.copy_run = whole && !step.stop;
      if (kind_ramp) {
        if (!whole || (copy_only && st.copy_run))
          st.copy_kind_widths.Observe(copy_kind, ramp, static_cast<int>(keep),
                                      width + 1);
      } else if (stepped && !whole) {
        st.copy_rows = AdvanceCopyRamp(
            ramp, std::min(copy_cap, static_cast<int>(Engine::kStandardVerifyRows)),
            static_cast<int>(keep), width + 1);
      } else if (stepped && copy_only && st.copy_run) {
        st.copy_rows = AdvanceCopyRamp(ramp, copy_cap, static_cast<int>(keep),
                                       width + 1);
      } else if (!whole) {
        st.copy_rows = kNarrowRows;
        st.copy_streak = 0;
      } else if (!stepped && copy_only && width + 1 >= copy_cap) {
        if (greedy && st.copy_run && ramp == CopyRamp::kFast) {
          st.copy_rows = static_cast<int>(Engine::kStandardVerifyRows);
          st.copy_streak = 0;
        } else if (++st.copy_streak >= 2) {
          st.copy_rows = std::min(2 * copy_cap,
                                  static_cast<int>(Engine::kStandardVerifyRows));
          st.copy_streak = 0;
        }
      }
      if (copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-ramp pos=%zu cap=%d next=%d "
                     "verified=%zu kept=%zu rejected=%zu verify_ms=%.3f\n",
                     pos, copy_cap, cap_for(copy_kind), evaluated_rows, keep,
                     evaluated_rows - keep,
                     std::chrono::duration<double, std::milli>(t2 - t1).count());
      if (kind_ramp && copy_verify_mode == "trace")
        std::fprintf(stderr,
                     "inkling2 copy-kind-ramp pos=%zu kind=%zu cap=%d next=%d\n",
                     pos, static_cast<std::size_t>(copy_kind), copy_cap,
                     cap_for(copy_kind));
    } else {
      st.copy_run = false;
    }
    return step;
  }

  /// Several requests: their anchors (the pending token, or a selection from
  /// the session's logits) are emitted, each drafts after its anchor, and one
  /// Engine::VerifyBatch step evaluates every anchor and the proposals the
  /// joint width policy keeps (ChooseDsparkBatchWidths: rows go to the
  /// drafts most likely to survive while they pay for their share of the
  /// step); Resolve then keeps, per request, the proposals its own
  /// selections confirm. Without proposals the step is a batched one-token
  /// decode. Every row has the arithmetic of the request's lone one-token
  /// decode, so each request's tokens and draws are those of plain decoding.
  [[nodiscard]] std::vector<g::TextDecodeStep> DecodeBatch(
      std::span<const g::TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || decodes.size() > Engine::kMaxDecodeBatch ||
        !engine_->batch_capable() || engine_->sparse_verify_enabled() ||
        ConfiguredDsparkDraftCap())
      return g::TextModelRunner::DecodeBatch(decodes);
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    std::vector<g::TextDecodeStep> steps(decodes.size());
    std::vector<sampling::SamplerState> working;
    working.reserve(decodes.size());
    struct Lane {
      std::size_t i;  // index into decodes
      Inkling2State* st;
      Session* ss;
      std::int32_t anchor;
      std::size_t budget;
      std::size_t pos = 0;
      RowMode mode;
      int n = 0, width = 0;
      std::int32_t drafts[Drafter::kMaxDraft] = {};
      float conf[Drafter::kMaxDraft] = {};
      bool copied = false, sampled = false;  // proposals copied (prompt lookup)
      std::size_t copy_start = 0;
    };
    std::vector<Lane> lanes;
    const auto cal_of = [this](const Lane& l) -> DsparkCalibration* {
      return l.copied         ? (l.sampled ? &cal_copy_sampled_ : &cal_copy_)
             : l.mode.coupled ? &cal_coupled_
                              : &cal_;
    };
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      working.emplace_back(decodes[i].sampler.get());
      auto& step = steps[i];
      step.execution_plan = {.kind = g::TextExecutionPlanKind::kBatched,
                             .physical_width = decodes.size()};
      try {
        auto& st = Require(decodes[i].state.get());
        g::TextDecodeSelection anchor = TakeAnchor(st, working[i]);
        if (anchor.stop || decodes[i].max_tokens == 0) {
          step.stop = anchor.stop;
          step.terminal_logprobs = std::move(anchor.logprobs);
          continue;
        }
        Lane l{.i = i,
               .st = &st,
               .ss = &st.session(),
               .anchor = static_cast<std::int32_t>(anchor.token),
               .budget = decodes[i].max_tokens - 1};
        step.selections.push_back(std::move(anchor));
        lanes.push_back(l);
      } catch (...) {
        step.failure = std::current_exception();
      }
    }
    const int B = static_cast<int>(lanes.size());
    // Drafting: each lane proposes after its anchor, stopping once a further
    // row would cost more of the step than the tokens it is expected to add.
    bool drafted = false, neural = false;
    double draft_ms = 0;
    if (B >= 2 && engine_->has_drafter()) {
      bool draft = false;
      {
        const std::lock_guard lock(dsp_mutex_);
        draft = batch_backoff_[B].Draft();
      }
      std::vector<Engine::ProposeRequest> reqs;
      std::vector<Lane*> owners;
      for (auto& l : lanes) {
        try {
          l.mode = ModeOf(*l.st, working[l.i]);
          l.sampled = working[l.i].config().temperature > 0;
          if (l.budget == 0)
            continue;
          const int room = static_cast<int>(Engine::kMaxBatchVerifyRows) - B;
          const int limit = static_cast<int>(std::min<std::size_t>(
              {max_draft_, l.budget, engine_->VerifyRows(*l.ss) - 1,
               static_cast<std::size_t>(std::max(room, 0))}));
          if (limit <= 0)
            continue;
          // copied proposals first (they cost nothing)
          l.n = ProposeCopy(*l.st, l.sampled, static_cast<std::size_t>(limit),
                            l.drafts, l.conf, &l.copy_start);
          if (l.n > 0) {
            l.copied = true;
            drafted = true;
            continue;
          }
          if (!draft || !engine_->DraftReady(*l.ss))
            continue;
          l.n = limit;
          const DsparkCalibration* cal = l.mode.coupled ? &cal_coupled_ : &cal_;
          reqs.push_back({.session = l.ss,
                          .anchor = l.anchor,
                          .n = l.n,
                          .out = l.drafts,
                          .confidence = l.conf,
                          // keep drafting while the first i drafts' survival
                          // pays for the extra rows' share of a plain step
                          .more =
                              [this, cal, B](int i, const float* p) {
                                const std::lock_guard lock(dsp_mutex_);
                                double sv = 1;
                                for (int k = 0; k < i; ++k)
                                  sv *= cal->Estimate(p[k]);
                                const double per_token =
                                    costs_batch_.Verify(B) / B;
                                const double extra =
                                    costs_batch_.Verify(std::min(
                                        B + i, DsparkCosts::kMaxRows)) -
                                    costs_batch_.Verify(std::min(
                                        B + i - 1, DsparkCosts::kMaxRows));
                                return sv * per_token > extra;
                              },
                          .coupled = l.mode.coupled ? &l.mode.cp : nullptr});
          owners.push_back(&l);
        } catch (...) {
          steps[l.i].failure = std::current_exception();
          l.n = -1;  // dropped below
        }
      }
      if (!reqs.empty()) {
        const auto ts = Clock::now();
        try {
          engine_->ProposeBatch(reqs);
          for (std::size_t k = 0; k < reqs.size(); ++k) {
            owners[k]->n = reqs[k].done;
            drafted = drafted || reqs[k].done > 0;
            neural = neural || reqs[k].done > 0;
          }
        } catch (...) {
          for (auto* o : owners)
            o->n = 0;  // decode without drafts
        }
        draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts)
                       .count();
      }
      std::erase_if(lanes, [](const Lane& l) { return l.n < 0; });
    }
    const int nl = static_cast<int>(lanes.size());
    if (drafted && nl >= 1) {
      const std::lock_guard lock(dsp_mutex_);
      const float* p[Engine::kMaxDecodeBatch];
      int n[Engine::kMaxDecodeBatch], w[Engine::kMaxDecodeBatch];
      const DsparkCalibration* c[Engine::kMaxDecodeBatch];
      for (int k = 0; k < nl; ++k) {
        p[k] = lanes[k].conf;
        n[k] = lanes[k].n;
        c[k] = cal_of(lanes[k]);
      }
      ChooseDsparkBatchWidths(nl, p, n, c, costs_batch_, draft_ms, w);
      for (int k = 0; k < nl; ++k)
        lanes[k].width = w[k];
    }
    int extra = 0;
    for (const auto& l : lanes)
      extra += l.width;
    const auto t1 = Clock::now();
    if (extra == 0) {
      // A batched one-token decode of the anchors; each request's next token
      // is selected from its new logits and kept as the next anchor.
      std::vector<Session*> sessions;
      std::vector<std::int32_t> ids;
      for (const auto& l : lanes) {
        sessions.push_back(l.ss);
        ids.push_back(l.anchor);
      }
      bool ok = !sessions.empty();
      // greedy and GPU-linear rows avoid D2H logits; only host-sampled rows
      // come to the host
      std::vector<RowMode> modes(lanes.size());
      bool host[Engine::kMaxDecodeBatch] = {};
      bool gpu_lin[Engine::kMaxDecodeBatch] = {};
      std::int32_t amax[Engine::kMaxDecodeBatch] = {};
      std::int32_t gpu_samp[Engine::kMaxDecodeBatch] = {};
      Engine::LinearSample ls[Engine::kMaxDecodeBatch] = {};
      std::uint64_t next_rng[Engine::kMaxDecodeBatch] = {};
      bool any_greedy = false, any_gpu_lin = false;
      std::span<const float> out;
      const std::size_t V = engine_->config().n_vocab_text;
      if (ok) {
        try {
          for (std::size_t k = 0; k < lanes.size(); ++k) {
            modes[k] = ModeOf(*lanes[k].st, working[lanes[k].i]);
            gpu_lin[k] = modes[k].gpu_linear &&
                         lanes[k].ss->position() + 1 < max_context_;
            host[k] = !modes[k].greedy && !gpu_lin[k];
            any_greedy = any_greedy || modes[k].greedy;
            any_gpu_lin = any_gpu_lin || gpu_lin[k];
            if (gpu_lin[k]) {
              auto ahead = working[lanes[k].i];
              const auto& scfg = ahead.config();
              ls[k] = {.temperature = scfg.temperature,
                       .min_p = scfg.min_p,
                       .u = ahead.Uniform()};
              next_rng[k] = ahead.rng_state();
            }
          }
          engine_->DecodeBatchRows(
              sessions, ids, std::span<const bool>(host, lanes.size()), &out,
              any_greedy ? amax : nullptr,
              any_gpu_lin
                  ? std::span<const Engine::LinearSample>(ls, lanes.size())
                  : std::span<const Engine::LinearSample>{},
              any_gpu_lin ? gpu_samp : nullptr);
        } catch (...) {
          for (const auto& l : lanes)
            steps[l.i].failure = std::current_exception();
          ok = false;
        }
      }
      if (ok) {
        // each request's selection on its own thread (host sampling over the
        // vocabulary; the requests' states are disjoint)
        std::size_t host_rows = 0;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          host_rows += host[k] ? 1 : 0;
        ForEachLane(lanes.size(), host_rows, [&](std::size_t k) {
          const auto& l = lanes[k];
          try {
            const std::size_t at = l.ss->position();
            if (gpu_lin[k]) {
              const auto tk = static_cast<g::TextRunnerToken>(gpu_samp[k]);
              const bool stop = at >= max_context_ ||
                                (l.st->stop_at_eos() && tok_->IsStop(tk));
              l.st->pending = g::TextDecodeSelection{
                  .stop = stop,
                  .token = tk,
                  .piece = stop ? std::string{} : Piece(*l.st, tk)};
              working[l.i].SetRngState(next_rng[k]);
            } else if (modes[k].greedy) {
              const auto forced = working[l.i].ForcedToken();
              if (forced) {
                if (l.st->block == Block::kThinking)
                  l.st->budget_closed = true;
                const auto tk = static_cast<g::TextRunnerToken>(*forced);
                const bool stop = at >= max_context_ ||
                                  (l.st->stop_at_eos() && tok_->IsStop(tk));
                l.st->pending = g::TextDecodeSelection{
                    .stop = stop,
                    .token = tk,
                    .piece = stop ? std::string{} : Piece(*l.st, tk)};
              } else if (at >= max_context_) {
                l.st->pending =
                    g::TextDecodeSelection{.stop = true, .piece = {}};
              } else if (working[l.i].CanSelectArgmax(
                             static_cast<sampling::TokenId>(amax[k]), false) &&
                         RunnerAllowsToken(
                             *l.st, static_cast<g::TextRunnerToken>(amax[k]))) {
                const auto tk = static_cast<g::TextRunnerToken>(amax[k]);
                const bool stop = l.st->stop_at_eos() && tok_->IsStop(tk);
                l.st->pending = g::TextDecodeSelection{
                    .stop = stop,
                    .token = tk,
                    .piece = stop ? std::string{} : Piece(*l.st, tk)};
              } else {
                std::span<const float> row;
                engine_->ReadVerifyRows(k, 1, &row);
                l.st->pending = Select(*l.st, working[l.i], row, at);
              }
            } else {
              l.st->pending =
                  Select(*l.st, working[l.i], out.subspan(k * V, V), at);
            }
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        });
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t1)
                .count();
        const std::lock_guard lock(dsp_mutex_);
        if (nl >= 2)
          costs_batch_.ObserveVerify(nl, ms);
        // what a plain step of nl requests costs (verification steps of nl
        // rows from fewer requests are cheaper and share costs_batch_)
        double& plain = plain_batch_ms_[static_cast<std::size_t>(nl)];
        plain = plain > 0 ? plain + 0.1 * (ms - plain) : ms;
        if (neural)  // drafting that bought nothing
          batch_backoff_[B].Observe(nl, ms + draft_ms, plain / std::max(nl, 1),
                                    1.0);
      }
    } else {
      std::vector<Session*> sessions;
      std::vector<std::size_t> counts;
      std::vector<std::int32_t> rows;
      std::vector<std::size_t> first(lanes.size()), keeps(lanes.size(), 0);
      std::vector<bool> use_gpu_lin(lanes.size(), false);
      std::vector<std::array<std::uint64_t, Engine::kMaxVerifyRows + 1>>
          lane_draws(lanes.size());
      std::array<Engine::LinearSample, Engine::kMaxVerifyRows> ls{};
      bool any_greedy = false, any_host = false, any_gpu_lin = false;
      for (std::size_t k = 0; k < lanes.size(); ++k) {
        auto& l = lanes[k];
        first[k] = rows.size();
        sessions.push_back(l.ss);
        counts.push_back(static_cast<std::size_t>(1 + l.width));
        rows.push_back(l.anchor);
        rows.insert(rows.end(), l.drafts, l.drafts + l.width);
        l.pos = l.ss->position();
        use_gpu_lin[k] =
            l.mode.gpu_linear &&
            l.pos + static_cast<std::size_t>(l.width) + 1 < max_context_;
        if (use_gpu_lin[k]) {
          auto ahead = working[l.i];
          const auto& scfg = ahead.config();
          for (int j = 0; j <= l.width; ++j) {
            lane_draws[k][j] = ahead.rng_state();
            ls[first[k] + static_cast<std::size_t>(j)] = {
                .temperature = scfg.temperature,
                .min_p = scfg.min_p,
                .u = ahead.Uniform()};
          }
          lane_draws[k][l.width + 1] = ahead.rng_state();
          any_gpu_lin = true;
        } else if (l.mode.greedy) {
          any_greedy = true;
        } else {
          any_host = true;
        }
      }
      std::span<const float> out;
      std::int32_t amax[Engine::kMaxVerifyRows] = {};
      std::int32_t gpu_samp[Engine::kMaxVerifyRows] = {};
      bool ok = true;
      try {
        engine_->VerifyBatch(
            sessions, counts, rows, any_host ? &out : nullptr,
            any_greedy ? amax : nullptr,
            any_gpu_lin
                ? std::span<const Engine::LinearSample>(ls.data(), rows.size())
                : std::span<const Engine::LinearSample>{},
            any_gpu_lin ? gpu_samp : nullptr);
      } catch (...) {
        for (const auto& l : lanes)
          steps[l.i].failure = std::current_exception();
        ok = false;
      }
      const std::size_t V = engine_->config().n_vocab_text;
      const auto rows_of = [&](std::size_t k) {
        const auto& l = lanes[k];
        return (l.mode.greedy || use_gpu_lin[k])
                   ? std::span<const float>{}
                   : out.subspan(first[k] * V,
                                 static_cast<std::size_t>(1 + l.width) * V);
      };
      int emitted = 0;
      if (ok) {
        // selections on a thread per request (disjoint states), then the
        // commits in order
        std::size_t host_rows = 0;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          host_rows += (lanes[k].mode.greedy || use_gpu_lin[k])
                           ? 0
                           : static_cast<std::size_t>(1 + lanes[k].width);
        ForEachLane(lanes.size(), host_rows, [&](std::size_t k) {
          auto& l = lanes[k];
          try {
            keeps[k] = Resolve(*l.st, working[l.i], steps[l.i], l.budget, l.pos,
                               l.width, l.drafts, rows_of(k), amax + first[k],
                               l.mode.greedy, first[k],
                               use_gpu_lin[k] ? (gpu_samp + first[k]) : nullptr,
                               use_gpu_lin[k] ? lane_draws[k].data() : nullptr);
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        });
        // one commit for every lane that resolved (failed lanes keep 0); keep
        // logits lazily on device since Resolve already populated st.pending
        std::vector<Session*> cs;
        std::vector<std::size_t> ck;
        std::vector<std::span<const float>> cl;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          if (keeps[k] > 0) {
            cs.push_back(lanes[k].ss);
            ck.push_back(keeps[k]);
            cl.emplace_back();
          }
        bool committed = true;
        try {
          engine_->CommitVerifyBatch(cs, ck, cl);
        } catch (...) {
          committed = false;
          for (std::size_t k = 0; k < lanes.size(); ++k)
            if (keeps[k] > 0)
              steps[lanes[k].i].failure = std::current_exception();
        }
        for (std::size_t k = 0; k < lanes.size() && committed; ++k) {
          auto& l = lanes[k];
          const std::size_t keep = keeps[k];
          if (keep == 0)
            continue;  // failed above
          try {
            emitted += static_cast<int>(keep);
            if (l.width > 0) {
              steps[l.i].draft_rounds = 1;
              steps[l.i].draft_tokens = static_cast<std::size_t>(l.width);
              steps[l.i].draft_accepted_tokens = keep - 1;
            }
            if (l.copied && l.width > 0) {
              steps[l.i].lookup_tokens = static_cast<std::size_t>(l.width);
              steps[l.i].lookup_accepted_tokens = keep - 1;
              l.st->lookup.Observe(l.copy_start,
                                   static_cast<std::size_t>(l.width), keep - 1);
              l.st->copy_backoff.Observe(l.width, static_cast<int>(keep) - 1);
            }
            const std::lock_guard lock(dsp_mutex_);
            DsparkCalibration& cal = *cal_of(l);
            for (int j = 0; j < l.width && j < static_cast<int>(keep); ++j)
              cal.Observe(l.conf[j], j + 1 < static_cast<int>(keep));
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        }
      }
      if (ok) {
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t1)
                .count();
        const std::lock_guard lock(dsp_mutex_);
        costs_batch_.ObserveVerify(static_cast<int>(rows.size()), ms);
        const double plain = plain_batch_ms_[static_cast<std::size_t>(nl)];
        batch_backoff_[B].Observe(
            emitted,
            std::chrono::duration<double, std::milli>(Clock::now() - t0)
                .count(),
            (plain > 0 ? plain : costs_batch_.Verify(nl)) / nl, 1.0);
      }
    }
    for (std::size_t i = 0; i < decodes.size(); ++i)
      decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
    return steps;
  }

  [[nodiscard]] std::optional<g::TextDecodeSelection> PreviewFirstToken(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  /// The encoder's workspace grows to the largest image seen (up to ~1 GiB)
  /// and is needed only while one is encoded.
  void Idle() const override {
    if (!vision_)
      return;
    std::lock_guard<std::mutex> lock(vision_mutex_);
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    vision_->ReleaseWorkspace();
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const g::TextRunnerState& state) const override {
    return Require(state).session().position();
  }

private:
  static constexpr std::size_t kMaxStepTokens = 4096;
  static constexpr std::size_t kVisionDim = 2304;
  static constexpr int kLowDetailMaxSide = 512;
  static constexpr std::size_t kVisionScratchBytes = std::size_t{1} << 30;

  /// The image's encoder rows: from the image cache, or encoded once (the
  /// encoder is single-threaded) into rows of their own.
  void EnsureRows(ImageEntry& e) const {
    std::lock_guard<std::mutex> entry_lock(e.mutex);
    if (e.rows != nullptr)
      return;
    if ((e.rows = image_cache_.FindRows(e.image->digest)) != nullptr) {
      if (e.rows->count != e.count)
        throw std::logic_error(
            "inkling2: cached image rows do not match the prompt");
      return;
    }
    std::lock_guard<std::mutex> lock(vision_mutex_);
    const std::shared_lock<std::shared_mutex> gate(
        CaptureGate());  // no graph capture while image kernels run
    vision::VisionEncoder::Result r;
    std::string why;
    if (vision_stream_ == nullptr &&
        hipStreamCreate(&vision_stream_) != hipSuccess)
      throw std::runtime_error("inkling2: cannot create the vision stream");
    const auto& px = e.image->pixels;
    if (!vision_->Encode(px.rgb.data(), px.w, px.h, vision_stream_, &r, &why))
      throw std::runtime_error("inkling2: image encoding failed: " + why);
    if (static_cast<std::size_t>(r.n_tokens) != e.count ||
        r.dim != static_cast<int>(kVisionDim))
      throw std::logic_error(
          "inkling2: image encoder row count does not match the prompt");
    auto rows = std::make_shared<ImageRows>();
    if (hipMalloc(&rows->device, e.count * kVisionDim * sizeof(float)) !=
        hipSuccess) {
      rows->device = nullptr;
      throw std::runtime_error("inkling2: out of device memory for image rows");
    }
    rows->count = e.count;
    if (hipMemcpyAsync(rows->device, r.embd,
                       e.count * kVisionDim * sizeof(float),
                       hipMemcpyDeviceToDevice, vision_stream_) != hipSuccess ||
        hipStreamSynchronize(vision_stream_) != hipSuccess)
      throw std::runtime_error("inkling2: image rows copy failed");
    image_cache_.PutRows(e.image->digest, rows);
    e.rows = std::move(rows);
  }

  std::shared_ptr<Engine> engine_;
  std::unique_ptr<::inkling2::text::Tokenizer> tok_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::unique_ptr<vision::VisionEncoder> vision_;
  std::string vision_identity_;
  std::size_t max_draft_ = 0;  // proposals per request and cycle
  const bool adaptive_copy_verify_;
  const bool copy_width_continuity_;
  const bool copy_width_short_history_;
  // threads for the requests' selections (up to eight rows a step)
  mutable LanePool lane_pool_{
      std::min(7U, std::max(1U, std::thread::hardware_concurrency()) - 1)};
  mutable std::mutex vision_mutex_;
  mutable ImageCache image_cache_;
  mutable hipStream_t vision_stream_ = nullptr;
  g::TextRunnerToken t_header_{}, t_text_{}, t_thinking_{}, t_end_message_{},
      t_invoke_{};
  // DSpark width policy, shared by the requests
  mutable std::mutex dsp_mutex_;
  mutable DsparkCalibration cal_, cal_coupled_;
  // copied proposals (prompt lookup) of greedy and of sampled requests
  mutable DsparkCalibration cal_copy_, cal_copy_sampled_;
  mutable double plain_greedy_ms_ = 20.2, plain_sampled_ms_ = 20.8;
  mutable DsparkCosts costs_;
  // batched cycles: costs by total rows (several sessions' rows; plain batched
  // steps too) and a back-off per batch width
  mutable DsparkCosts costs_batch_ = DsparkCosts::Batched();
  mutable std::array<DsparkBackoff, Engine::kMaxDecodeBatch + 1>
      batch_backoff_{};
  // measured plain batched steps by request count (0: none yet)
  mutable std::array<double, Engine::kMaxDecodeBatch + 1> plain_batch_ms_{};
};

/// The layout of the identity text (schema line, artifact id,
/// tokenizer/template hash, state ABI) follows Gufo's
/// src/models/qwen/continuation_identity.cpp (MIT, v0.35.0, 0260e11).
///
/// Canonical compatibility identity of the cache adapter: everything that
/// changes what a restored checkpoint means. With a known artifact fingerprint
/// (disk cache) it is stable across processes; otherwise it names this
/// process's engine, so a RAM-only cache can never leak across loads.
cache::Identity BuildIdentity(const ext::TextRunnerOptions& options,
                              const core::GgufReader& reader,
                              const Engine& engine,
                              const std::string& fingerprint,
                              const std::string& draft_fingerprint,
                              std::string* error) {
  const auto& c = engine.config();
  ::inkling2::text::TokenizerData tokenizer;
  std::string why;
  if (!::inkling2::text::ReadTokenizerData(reader, &tokenizer, &why)) {
    if (error)
      *error = "inkling2: tokenizer metadata: " + why;
    return {};
  }
  crypto::Sha256Hasher hasher;
  const auto feed = [&](std::string_view text) {
    const std::uint64_t n = text.size();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(&n), sizeof n});
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
  };
  feed(tokenizer.model);
  feed(tokenizer.pre);
  for (const auto& t : tokenizer.tokens)
    feed(t);
  for (const auto t : tokenizer.token_types)
    feed(std::to_string(t));
  for (const auto& m : tokenizer.merges)
    feed(m);
  feed(tokenizer.chat_template);
  std::ostringstream id;
  id << "schema=inkling2-component-cache-v1\n";
  if (!fingerprint.empty())
    id << "artifact_id=" << core::kGgufIdentityScheme << ':' << fingerprint
       << '\n';
  else
    id << "artifact_id=process:" << options.model_path << ':'
       << static_cast<const void*>(&engine) << '\n';
  id << "tokenizer_template_sha256=" << hasher.FinishHex() << '\n'
     << "template_impl=inkling2-cpp-renderer-v1\n"
     << "state_abi=" << kStateAbi << '\n'
     << "kv_dtype="
     << (engine.full_kv_e4m3_enabled() ? "global:e4m3-scaled,window:f16" : "f16")
     << "\nconv_dtype=f32\nlogits_dtype=f32\nlogits_vocab="
     << c.n_vocab_text << '\n'
     << "loop=phys:" << c.n_phys << " visits:" << c.n_visits
     << " core:" << c.core_start << '-' << c.core_end
     << " passes:" << c.n_passes << " swa_window:" << c.n_swa
     << " ring_rows:" << engine.ring_rows() << " chunk_rows:" << kRowsPerChunk
     << '\n'
     << "numerics=ubatch:" << engine.ubatch() << " softcap:" << c.logit_softcap
     << " log_scale:" << c.log_scale_floor << '/' << c.log_scale_alpha
     << " rms_eps:" << c.rms_eps << '\n'
     << "adapters=none\n";
  if (engine.approx_prefill_far_near()) {
    id << "approx_prefill_far_near=v1\n";
    if (engine.prefill_far_query_rows() != 128)
      id << "approx_prefill_far_query_rows=" << engine.prefill_far_query_rows() << '\n';
  }
  if (engine.prefill_carry_softmax())
    id << "prefill_far_near_carry=v1\n";
  if (engine.prefill_final_live_rows())
    id << "prefill_final_live_rows=v1\n";
  if (engine.prefill_moe_live_dispatch())
    id << "prefill_moe_live_dispatch=v1\n";
  if (engine.prefill_tail_rebalance())
    id << "prefill_tail_rebalance=v1\n";
  if (engine.prefill_tail_query_tile())
    id << "prefill_tail_query_tile=v1\n";
  if (engine.prefill_far_kv_budget() != 0)
    id << "prefill_far_kv_budget=v1:" << engine.prefill_far_kv_budget() << '\n';
  if (engine.shared_kv_summary())
    id << "shared_kv_summary=v1\n";
  if (const auto key = engine.prefill_kv_quality_key(); !key.empty())
    id << "prefill_kv_tuning=" << key << '\n';
  const int p4_gate_up = engine.prefill_moe_p4_layer();
  const int p4_down = engine.prefill_moe_p4_down_layer();
  if (p4_gate_up >= 0)
    id << "approx_prefill_moe_p4=int4-gu-per16-v1:" << p4_gate_up << '\n';
  if (p4_down >= 0)
    id << "approx_prefill_moe_p4_down=int4-per16-v1:" << p4_down << '\n';
  if (p4_gate_up >= 0 || p4_down >= 0) {
    // P4を使うのはwideジョブだけなので、端数の振り分けも識別する。
    if (!engine.prefill_moe_live_dispatch() &&
        IsCacheOptionEnabled("GUFO_INKLING2_IFCACHE_PREFILL_MOE_EXPERT_TAIL", false))
      id << "approx_prefill_moe_p4_expert_tail=v1\n";
  }
  if (const auto dense_tag = engine.dense_decode_cache_tag(); !dense_tag.empty())
    id << "approx_dense_decode=" << dense_tag << '\n';
  if (const auto w3_tag = engine.w3_decode_cache_tag(); !w3_tag.empty())
    id << "approx_decode_w3=" << w3_tag << '\n';
  if (engine.decode_q2_q8_experts())
    id << "approx_decode_q2=q8-experts-nvfp4-v1\n";
  if (engine.decode_q2_narrow_output())
    id << "approx_decode_q2_projection=output-narrow-nvfp4-v1\n";
  if (const auto tag = engine.int4_decode_head_tag(); !tag.empty())
    id << "approx_decode_head=" << tag << '\n';
  if (const auto minimum = engine.e4m3_text_copy_min_rows();
      minimum != 0 && minimum != kWideAdaptiveCopyVerifyRows)
    id << "e4m3_text_copy_min_rows=" << minimum << '\n';
  if (engine.e4m3_text_copy_enabled() &&
      IsCacheOptionEnabled("GUFO_INKLING2_APPROX_E4M3_PACK_BUDGET", false))
    id << "e4m3_pack_budget=v1\n";
  if (engine.sparse_decode_kv_budget() != 0) {
    id << "approx_decode_kv=v2:" << engine.sparse_decode_kv_budget()
       << ":text_only=" << SparseKvTextOnly();
    if (IsSparseTextArOnly())
      id << ":text_ar_only=1";
    if (IsDsparkCostWidthEnabled() && CanCompareSparseTextArCost(engine))
      id << ":text_ar_cost=v1";
    if (engine.sparse_verify_enabled())
      id << ":verify=1";
    if (engine.sparse_decode_only_with_verify())
      id << ":dense_verify=1";
    if (IsAdaptiveSparseEnabled())
      id << ":adaptive_sparse=1";
    if (engine.sparse_decode_mandatory_enabled())
      id << ":mandatory=2";
    id << '\n';
  }
  // A drafter's context rows are part of the checkpoints.
  if (engine.has_drafter()) {
    id << (engine.has_dflash2() ? "speculative=dflash2-v1:" : "speculative=dspark:")
       << (draft_fingerprint.empty() ? "process" : draft_fingerprint) << '\n';
    if (!engine.has_dflash2()) {
      if (const auto mask = dsp::W3OptionMask())
        id << "dspark_w3=v1:" << static_cast<unsigned>(mask) << '\n';
    }
  } else {
    id << "speculative=none\n";
  }
  const auto text = id.str();
  return {text.begin(), text.end()};
}

/// The context the model was trained for (1,048,576 for Inkling 2 Mini): the
/// default when the command line names none.
std::uint32_t NativeContext(const core::GgufReader& reader) {
  const auto arch =
      reader.GetMetadataString("general.architecture").value_or("inkling2");
  return reader.GetMetadataUint32(std::string(arch) + ".context_length")
      .value_or(1048576);
}

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateInkling2TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  try {
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      core::GgufOpenOptions open;
      open.allow_unsized_tensors = true;
      std::string why;
      std::shared_ptr<core::GgufReader> opened =
          core::GgufReader::OpenFile(options.model_path, &why, open);
      if (!opened) {
        if (error)
          *error = "inkling2: cannot open " + options.model_path + ": " + why;
        return nullptr;
      }
      reader = std::move(opened);
    }
    const bool dspark =
        options.speculative.backend == ext::TextSpeculativeBackend::kDSpark;
    const char* dflash2_path = ConfiguredDFlash2WeightPath();
    const bool uses_drafter = dspark || dflash2_path != nullptr;
    const auto fixed_draft_cap = ConfiguredDsparkDraftCap();
    const bool cost_width = IsDsparkCostWidthEnabled();
    const bool joint = IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_JOINT_CONTROL", true);
    if ((fixed_draft_cap || cost_width) && !uses_drafter)
      throw std::invalid_argument("draft-cap and cost-width modes require a drafter");
    if (cost_width && (!joint || fixed_draft_cap || IsAdaptiveSparseEnabled()))
      throw std::invalid_argument(
          "GUFO_INKLING2_DSPARK_COST_WIDTH requires joint control and cannot "
          "be combined with a fixed draft cap or adaptive sparse decode");
    if (fixed_draft_cap && IsAdaptiveSparseEnabled())
      throw std::invalid_argument("a fixed DSpark draft cap conflicts with adaptive sparse decode");
    if (joint &&
        (IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_ADAPTIVE_WIDTH", false) ||
         IsCacheOptionEnabled("GUFO_INKLING2_DSPARK_EARLY_PAUSE", false)))
      throw std::invalid_argument(
          "GUFO_INKLING2_DSPARK_JOINT_CONTROL conflicts with "
          "GUFO_INKLING2_DSPARK_ADAPTIVE_WIDTH or "
          "GUFO_INKLING2_DSPARK_EARLY_PAUSE; set them to off");
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
        !dspark) {
      if (error)
        *error = "inkling2: the only speculative backend is dspark";
      return nullptr;
    }
    if (dspark && !dflash2_path && options.speculative.draft_model_path.empty()) {
      if (error)
        *error = "inkling2: DSpark needs --dspark-model";
      return nullptr;
    }
    const std::uint32_t max_context =
        options.max_context ? options.max_context : NativeContext(*reader);
    std::string why;
    auto tok = ::inkling2::text::Tokenizer::CreateFromGguf(*reader, &why);
    if (!tok) {
      if (error)
        *error = "inkling2: tokenizer: " + why;
      return nullptr;
    }
    auto engine = Engine::Create(reader, max_context, &why);
    if (!engine) {
      if (error)
        *error = why;
      return nullptr;
    }
    const char* loop_head_path = std::getenv("GUFO_INKLING2_LOOP_HEAD");
    if (loop_head_path != nullptr && (!dspark || *loop_head_path == '\0')) {
      if (error)
        *error = !dspark
                     ? "inkling2: GUFO_INKLING2_LOOP_HEAD requires an attached "
                       "DSpark model"
                     : "inkling2: GUFO_INKLING2_LOOP_HEAD is empty; unset it or "
                       "set an artifact path";
      return nullptr;
    }
    if (uses_drafter &&
        !engine->AttachDrafter(options.speculative.draft_model_path, &why)) {
      if (error)
        *error = "inkling2: " + why;
      return nullptr;
    }
    if (max_context > engine->config().n_ctx_train)
      std::fprintf(stderr,
                   "inkling2: warning: context %u exceeds the model's training "
                   "context %u\n",
                   max_context, engine->config().n_ctx_train);
    // A disk cache needs an identity that survives the process: the hash of the
    // whole artifact (computed once, cached privately by Gufo by
    // inode/size/mtime), as the in-tree runners do.
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
      try {
        fingerprint = core::GgufIdentityHex(*reader);
      } catch (const std::exception& e) {
        if (error)
          *error = std::string("inkling2: disk cache fingerprinting failed: ") +
                   e.what();
        return nullptr;
      }
    }
    std::string draft_fingerprint;
    if (uses_drafter && !fingerprint.empty()) {
      try {
        core::GgufOpenOptions draft_open;
        draft_open.allow_unsized_tensors = true;
        const auto draft = core::GgufReader::OpenFile(
            dflash2_path ? dflash2_path : options.speculative.draft_model_path,
            &why, draft_open);
        if (!draft) {
          if (error)
            *error = "inkling2: drafter: " + why;
          return nullptr;
        }
        draft_fingerprint = core::GgufIdentityHex(*draft);
      } catch (const std::exception& e) {
        if (error)
          *error = std::string("inkling2: drafter fingerprinting failed: ") +
                   e.what();
        return nullptr;
      }
    }
    const auto identity = BuildIdentity(options, *reader, *engine, fingerprint,
                                        draft_fingerprint, &why);
    if (identity.empty()) {
      if (error)
        *error = why;
      return nullptr;
    }
    const bool durable = !fingerprint.empty();
    std::unique_ptr<vision::VisionEncoder> vision;
    std::string vision_identity;
    if (!options.vision_model_path.empty()) {
      vision = std::make_unique<vision::VisionEncoder>();
      if (!vision->Load(options.vision_model_path, &why)) {
        if (error)
          *error = "inkling2: mmproj " + options.vision_model_path + ": " + why;
        return nullptr;
      }
      vision_identity = "inkling2-vision-v1:" +
                        crypto::Sha256FileHex(options.vision_model_path);
    }
    // --draft-tokens (the provider's default: the drafter's whole block)
    const int max_draft = dspark ? static_cast<int>(options.speculative.max_draft_tokens)
                                : dflash2_path ? Drafter::kMaxDraft : 0;
    return std::make_shared<Inkling2Runner>(
        std::shared_ptr<Engine>(std::move(engine)), std::move(tok), max_context,
        identity, durable, std::move(vision), std::move(vision_identity),
        max_draft);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("inkling2: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::inkling2
