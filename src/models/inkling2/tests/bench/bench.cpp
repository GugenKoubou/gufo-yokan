// Speed bench for the Inkling 2 Mini HIP engine.
//
//   inkling2_bench --model GGUF --text FILE --ctxs 64,4096,16384,32000
//   [--decode 64] [--ctx 32768]
//                  [--batch 2,3,4] [--verify] [--spec 2,3,4]
//                  [--batch-spec-check 1|2 --dspark GGUF --decode ROUNDS]
//                  [--dspark-deferred-check --dspark GGUF --decode ROWS]
//                  [--dspark-deferred-cache-check]
//                  [--spec-staged]
//                  [--spec-slot-profile | --spec-slot-quality | --spec-slot-kl]
//                  [--prefill-logits-sha256]
//                  [--comparison-logits FILE --comparison-width 1..8|16|64|96]
//                  [--comparison-single-rows N]
//                  [--prefill-comparison-logits FILE]
//                  [--comparison-argmax FILE]
//                  [--oracle-widths 1,2,3,4,5,6,7,8,64 --oracle-quality]
//                  [--argmax-only]
//                  [--loop-head-training-trace FILE --loop-samples N]
//
// --batch B...: after the single-session lines, for each B: B sessions
// (different text slices), each prefilled with C tokens, then --decode steps of
// Engine::DecodeBatch (one token per session per step, greedy). Prints the
// aggregate and per-session tok/s. --verify also runs the same sessions through
// single-token Forward calls and reports the largest logit difference and token
// agreement.
//
// --spec R...: speculative verification. A reference session decodes --decode
// greedy tokens one at a time; another replays them in Engine::Verify steps of
// R rows whose drafts are the reference tokens, one of them corrupted at
// random so that a prefix is kept (CommitVerify). Every kept row's logits are
// compared byte for byte with the reference; prints the mismatches and the
// verification step time.
//
// For every context length C: fresh session, timed prefill of C tokens (one
// Forward call, only the last logits are read back), then --decode greedy
// single-token Forward calls (timed). Prints prefill tok/s and decode tok/s
// (ms/token) at that context.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include "src/core/gguf_identity.hpp"
#include "src/core/crypto/sha256.hpp"
#include <memory>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/cache_option.hpp"
#include "src/models/inkling2/loop_trace.hpp"
#include "src/models/inkling2/state_layout.hpp"
#include "src/models/inkling2/text/tokenizer.hpp"
#include "src/models/inkling2/text/tool_dialect.hpp"

namespace {
using gufo::models::inkling2::Engine;
using gufo::models::inkling2::CorePassEndVisits;
using gufo::models::inkling2::kMaxLoopTraceSamples;
constexpr std::size_t kDeferredCheckContinuation = 8;
constexpr std::size_t kOracleContinuationRows = 2;

// 同じ AR 列で各幅を初回1回と計測5回ずつ実行する。
double LogitKl(std::span<const float> reference,
               std::span<const float> candidate) {
  const double ref_max = *std::max_element(reference.begin(), reference.end());
  const double candidate_max =
      *std::max_element(candidate.begin(), candidate.end());
  if (!std::isfinite(ref_max) || !std::isfinite(candidate_max))
    return std::numeric_limits<double>::quiet_NaN();
  double ref_sum = 0.0, candidate_sum = 0.0, weighted_delta = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double a = reference[i], b = candidate[i];
    constexpr double kMasked = -std::numeric_limits<double>::infinity();
    if ((!std::isfinite(a) && a != kMasked) ||
        (!std::isfinite(b) && b != kMasked))
      return std::numeric_limits<double>::quiet_NaN();
    candidate_sum += std::exp(b - candidate_max);
    if (a == kMasked)
      continue;
    if (b == kMasked)
      return std::numeric_limits<double>::infinity();
    const double p = std::exp(a - ref_max);
    ref_sum += p;
    weighted_delta += p * (a - b);
  }
  return std::max(0.0, weighted_delta / ref_sum + candidate_max - ref_max +
                           std::log(candidate_sum / ref_sum));
}

// 固定の教師列から、通常の本文トークンとしてGPUに渡せる位置を求める。
// ツールなしのチャットを対象にし、計時前に本文境界を確定する。
std::optional<std::vector<std::uint8_t>> BuildComparisonBodyFlags(
    const inkling2::text::Tokenizer& tok, std::span<const std::int32_t> ids,
    std::size_t context) {
  namespace dialect = inkling2::text::dialect;
  const auto header = tok.FindSpecial(dialect::kHeader);
  const auto text = tok.FindSpecial(dialect::kContentText);
  const auto thinking = tok.FindSpecial(dialect::kThinking);
  const auto end = tok.FindSpecial(dialect::kEndMessage);
  if (!header || !text || !thinking || !end || context == 0 ||
      context >= ids.size() || static_cast<std::uint32_t>(ids[context - 1]) != *header)
    return std::nullopt;
  enum class Phase { kHeader, kThink, kText, kIdle };
  Phase phase = Phase::kHeader;
  std::vector<std::uint8_t> result;
  result.reserve(ids.size() - context);
  for (const auto raw : ids.subspan(context)) {
    const auto id = static_cast<inkling2::text::TokenId>(raw);
    if (id >= tok.VocabSize()) return std::nullopt;
    const bool ordinary = !tok.IsSpecial(id) && !tok.IsStop(id);
    result.push_back(phase == Phase::kText && ordinary);
    if (id == *header)
      phase = Phase::kHeader;
    else if (id == *end || tok.IsStop(id))
      phase = Phase::kIdle;
    else if (phase == Phase::kHeader && id == *thinking)
      phase = Phase::kThink;
    else if (phase == Phase::kHeader && (id == *text || ordinary))
      phase = Phase::kText;
    else if (!ordinary)
      return std::nullopt;
  }
  return result;
}

// 入力テキストの続きを固定し、同じ位置の全語彙スコアを比較できるようにする。
bool RunLogitComparison(Engine& engine, std::span<const std::int32_t> ids,
                        std::size_t context, int count, int batch_width,
                        int single_rows,
                        const std::string& path, bool include_prefill,
                        const inkling2::text::Tokenizer* body_tokenizer) {
  std::optional<std::vector<std::uint8_t>> body_flags;
  if (body_tokenizer) {
    body_flags = BuildComparisonBodyFlags(*body_tokenizer, ids.first(context + count), context);
    if (!body_flags) {
      std::fprintf(stderr, "body comparison requires a teacher chat without tool calls "
                           "and a prompt ending in the model header\n");
      return false;
    }
  }
  std::size_t body_scoped_rows = 0;
  const std::size_t vocab = engine.config().n_vocab_text;
  std::ofstream output(path, std::ios::binary);
  const std::array header{static_cast<std::uint32_t>(vocab),
                          static_cast<std::uint32_t>(count) + include_prefill};
  output.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
  if (!output)
    return false;
  auto session = engine.NewSession();
  if (engine.sparse_decode_mandatory_enabled()) {
    // 固定列診断では先頭・直近の外にある既知の参照範囲を指定する。
    const std::size_t first = context / 4;
    const std::size_t second = context / 2;
    session->SetSparseDecodeMandatory({{{first, first + 1024},
                                        {second, second + 2048}}});
  }
  const auto prefill_begin = std::chrono::steady_clock::now();
  engine.Forward(*session, ids.first(context));
  if (include_prefill) {
    const auto prefill_elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - prefill_begin).count();
    std::printf("prefill-comparison ctx=%zu seconds=%.6f tok_s=%.4f\n",
                context, prefill_elapsed, context / prefill_elapsed);
    const auto& logits = session->logits();
    if (logits.size() != vocab)
      return false;
    output.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
  }
  double seconds = 0.0;
  double first_step_seconds = 0.0;
  std::vector<double> single_step_ms;
  single_step_ms.reserve(static_cast<std::size_t>(single_rows));
  std::array<std::int32_t, Engine::kMaxVerifyRows> selected{};
  for (int offset = 0; offset < count;) {
    const bool single_phase = offset >= batch_width &&
                              offset < batch_width + single_rows;
    const int width = single_phase ? 1 : batch_width;
    const auto tokens = ids.subspan(context + offset, width);
    const bool body = body_flags && std::all_of(
        body_flags->begin() + offset, body_flags->begin() + offset + width,
        [](std::uint8_t allowed) { return allowed != 0; });
    if (body) body_scoped_rows += width;
    const auto begin = std::chrono::steady_clock::now();
    std::span<const float> logits;
    if (width == 1) {
      engine.Decode(*session, tokens.front(), true, body);
      logits = session->logits();
    } else {
      if (engine.VerifyRows(*session) < tokens.size()) {
        std::fprintf(stderr, "comparison crossed a verification boundary\n");
        return false;
      }
      engine.Verify(*session, tokens, nullptr, selected.data(), {}, nullptr, true,
                    false, body);
    }
    const double step_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    if (offset == 0)
      first_step_seconds = step_seconds;
    seconds += step_seconds;
    if (single_phase)
      single_step_ms.push_back(step_seconds * 1000);
    if (width > 1) {
      std::printf("comparison-verify pos=%zu rows=%d ms=%.4f\n",
                  context + offset, width, step_seconds * 1000);
      engine.ReadVerifyRows(0, width, &logits);
    }
    if (logits.size() != static_cast<std::size_t>(width) * vocab)
      return false;
    if (width > 1) {
      for (int row = 0; row < width; ++row) {
        const auto scores = logits.subspan(static_cast<std::size_t>(row) * vocab, vocab);
        const auto expected = std::max_element(scores.begin(), scores.end()) - scores.begin();
        if (selected[row] != expected) {
          std::fprintf(stderr,
                       "comparison argmax mismatch pos=%zu row=%d gpu=%d host=%td\n",
                       context + offset, row, selected[row], expected);
          return false;
        }
      }
    }
    output.write(reinterpret_cast<const char*>(logits.data()),
                 logits.size_bytes());
    if (!output)
      return false;
    if (width > 1)
      engine.CommitVerify(*session, tokens.size(), {});
    offset += width;
  }
  output.close();
  if (!output)
    return false;
  for (std::size_t i = 0; i < single_step_ms.size(); ++i)
    std::printf("comparison-decode pos=%zu rows=1 ms=%.4f\n",
                context + static_cast<std::size_t>(batch_width) + i,
                single_step_ms[i]);
  if (body_flags)
    std::printf("comparison-body permitted_rows=%zu exact_rows=%zu\n", body_scoped_rows,
                static_cast<std::size_t>(count) - body_scoped_rows);
  if (include_prefill) {
    constexpr int kGreedyProbeTokens = 32;
    const auto& logits = session->logits();
    auto token = static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::printf("prefill-comparison-greedy ctx=%zu ids=", context);
    for (int i = 0; i < kGreedyProbeTokens; ++i) {
      std::printf("%s%d", i == 0 ? "" : ",", token);
      engine.Step(*session, token, &token);
    }
    std::printf("\n");
  }
  std::printf("comparison ctx=%zu width=%d rows=%d vocab=%zu "
              "compute_rows_per_second=%.4f host_full_logits=%d",
              context, batch_width, count, vocab, count / seconds,
              batch_width == 1 || single_rows > 0);
  if (single_rows > 0)
    std::printf(" single_rows=%d", single_rows);
  if (batch_width == 1 && count > 1)
    std::printf(" first_ms=%.4f steady_rows_per_second=%.4f",
                first_step_seconds * 1000., (count - 1) / (seconds - first_step_seconds));
  std::putchar('\n');
  return true;
}

// 固定の継続トークンを与え、先頭の不一致で後続の文脈がずれないようにする。
bool RunArgmaxComparison(Engine& engine, std::span<const std::int32_t> ids,
                         std::size_t context, int count,
                         const std::string& path) {
  auto session = engine.NewSession();
  engine.Forward(*session, ids.first(context));
  constexpr std::size_t kWarmSteps = 3;
  for (const auto token : ids.subspan(context, kWarmSteps))
    engine.StepArgmaxOnly(*session, token);
  std::vector<std::int32_t> selected(count);
  const auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < count; ++i)
    selected[i] = engine.StepArgmaxOnly(*session, ids[context + kWarmSteps + i]);
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(selected.data()),
               selected.size() * sizeof(selected.front()));
  output.close();
  if (!output)
    return false;
  std::printf("comparison-argmax ctx=%zu rows=%d tok_per_second=%.4f\n",
              context + kWarmSteps, count, count / seconds);
  return true;
}

// Preserve the prompt boundary while a bounded experiment writes only new KV
// rows. The live window stays in place; only the private state is restored.
class OracleCheckpoint {
public:
  explicit OracleCheckpoint(gufo::models::inkling2::Session& session,
                            bool drafter)
      : position_(session.position()), logits_(session.logits()),
        conv_(gufo::models::inkling2::kConvBytes) {
    namespace i2 = gufo::models::inkling2;
    for (std::uint32_t visit = 0; visit < i2::kVisits; ++visit)
      i2::SessionStateAccess::ConvVisitOut(session, visit, 0,
          i2::kConvBytesPerVisit, conv_.data() + visit * i2::kConvBytesPerVisit);
    if (drafter) {
      draft_.resize(i2::kDraftFBytes);
      i2::SessionStateAccess::DraftOut(session, draft_meta_);
      i2::SessionStateAccess::DraftFOut(session, 0, draft_.size(), draft_.data());
    }
  }

  void Restore(gufo::models::inkling2::Session& session) const {
    namespace i2 = gufo::models::inkling2;
    i2::SessionStateAccess::SetFrontier(session, position_, logits_.data(),
                                        logits_.size());
    for (std::uint32_t visit = 0; visit < i2::kVisits; ++visit)
      i2::SessionStateAccess::ConvVisitIn(session, visit, 0,
          i2::kConvBytesPerVisit, conv_.data() + visit * i2::kConvBytesPerVisit);
    if (!draft_.empty()) {
      i2::SessionStateAccess::DraftFIn(session, 0, draft_.size(), draft_.data());
      i2::SessionStateAccess::DraftIn(session, draft_meta_);
    }
  }

private:
  std::size_t position_;
  std::vector<float> logits_;
  std::vector<std::byte> conv_;
  gufo::models::inkling2::StateMeta draft_meta_;
  std::vector<std::byte> draft_;
};

struct OracleReference {
  std::vector<std::int32_t> tokens;
  std::vector<std::vector<float>> logits;
};

OracleReference CollectOracleReference(
    Engine& engine, gufo::models::inkling2::Session& session,
    std::size_t rows, bool quality) {
  OracleReference ref;
  const auto& first = session.logits();
  ref.tokens.push_back(static_cast<std::int32_t>(
      std::max_element(first.begin(), first.end()) - first.begin()));
  for (std::size_t row = 0; row < rows; ++row) {
    auto selected = std::int32_t{-1};
    engine.Step(session, ref.tokens.back(), &selected);
    ref.tokens.push_back(selected);
    if (quality)
      ref.logits.push_back(session.logits());
  }
  return ref;
}

using OracleClock = std::chrono::steady_clock;

double OracleElapsedMs(OracleClock::time_point start) {
  return std::chrono::duration<double, std::milli>(OracleClock::now() - start)
      .count();
}

struct OracleCycle {
  std::size_t accepted;
  bool next_matches;
  double verify_ms;
  double commit_ms;
  bool verified_commit_exact;
};

OracleCycle RunOracleCycle(Engine& engine,
                           gufo::models::inkling2::Session& session,
                           std::span<const std::int32_t> candidates,
                           const OracleReference& ref, bool check_commit) {
  std::array<std::int32_t, Engine::kStandardVerifyRows> selected{};
  const auto verify_begin = OracleClock::now();
  if (candidates.size() == 1)
    engine.Step(session, candidates.front(), selected.data());
  else
    engine.Verify(session, candidates, nullptr, selected.data());
  const double verify_ms = OracleElapsedMs(verify_begin);
  std::size_t accepted = 1;
  while (accepted < candidates.size() &&
         selected[accepted - 1] == candidates[accepted])
    ++accepted;
  const bool next_matches = selected[accepted - 1] == ref.tokens[accepted];
  std::span<const float> expected_commit;
  if (check_commit)
    engine.ReadVerifyRows(accepted - 1, 1, &expected_commit);
  const auto commit_begin = OracleClock::now();
  if (candidates.size() > 1)
    engine.CommitVerify(session, accepted, {});
  const double commit_ms =
      candidates.size() > 1 ? OracleElapsedMs(commit_begin) : 0.0;
  const bool verified_commit_exact = !check_commit ||
      std::memcmp(session.logits().data(), expected_commit.data(),
                  expected_commit.size_bytes()) == 0;
  return {accepted, next_matches, verify_ms, commit_ms, verified_commit_exact};
}

bool CheckOracleWidth(Engine& engine,
                      gufo::models::inkling2::Session& session,
                      const OracleCheckpoint& checkpoint,
                      const OracleReference& ref, std::size_t width) {
  checkpoint.Restore(session);
  const auto origin = session.position();
  const auto candidate = std::span(ref.tokens).first(width);
  std::array<std::int32_t, Engine::kStandardVerifyRows> selected{};
  const auto vocab = static_cast<std::size_t>(engine.config().n_vocab_text);
  std::span<const float> logits;
  bool verified_commit_exact = true;
  if (width == 1) {
    engine.Step(session, candidate.front(), selected.data());
    logits = session.logits();
  } else {
    engine.Verify(session, candidate, nullptr, selected.data());
    engine.ReadVerifyRows(0, width, &logits);
    engine.CommitVerify(session, width, {});
    const auto& committed = session.logits();
    verified_commit_exact = std::memcmp(committed.data(),
        logits.data() + (width - 1) * vocab, vocab * sizeof(float)) == 0;
  }
  std::size_t exact = 0, top1 = 0;
  double kl_sum = 0.0, kl_max = 0.0;
  gufo::crypto::Sha256Hasher digest;
  for (std::size_t row = 0; row < width; ++row) {
    const auto values = logits.subspan(row * vocab, vocab);
    exact += std::memcmp(values.data(), ref.logits[row].data(),
                         vocab * sizeof(float)) == 0;
    top1 += selected[row] == ref.tokens[row + 1];
    const auto kl = LogitKl(ref.logits[row], values);
    kl_sum += kl;
    kl_max = std::isfinite(kl) ? std::max(kl_max, kl) : kl;
    digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(values.data()),
                            values.size_bytes()));
  }
  std::printf("oracle-quality ctx=%zu width=%zu bitwise=%zu top1=%zu "
              "mean_kl=%.9g max_kl=%.9g verified_commit_exact=%d logits_sha256=",
              origin, width, exact, top1, kl_sum / width, kl_max,
              verified_commit_exact);
  for (const auto byte : digest.Finish())
    std::printf("%02x", static_cast<unsigned>(byte));
  std::putchar('\n');

  bool passed = top1 == width && std::isfinite(kl_sum) && verified_commit_exact;
  if (width == 1)
    return passed;
  std::array<std::size_t, 3> rejections{1, width / 2, width - 1};
  const auto last = std::unique(rejections.begin(), rejections.end());
  std::vector<std::int32_t> corrupt(candidate.begin(), candidate.end());
  for (auto it = rejections.begin(); it != last; ++it) {
    checkpoint.Restore(session);
    const auto reject = *it;
    corrupt[reject] = static_cast<std::int32_t>((candidate[reject] + 1) % vocab);
    const auto cycle = RunOracleCycle(engine, session, corrupt, ref, true);
    corrupt[reject] = candidate[reject];
    const auto& committed = session.logits();
    const auto commit_row = cycle.accepted - 1;
    const bool commit_exact = std::memcmp(committed.data(),
        ref.logits[commit_row].data(), vocab * sizeof(float)) == 0;
    std::int32_t continued = -1;
    engine.Step(session, ref.tokens[cycle.accepted], &continued);
    const auto& continuation = session.logits();
    const bool continued_exact = std::memcmp(continuation.data(),
        ref.logits[cycle.accepted].data(), vocab * sizeof(float)) == 0;
    const bool continued_top1 = continued == ref.tokens[cycle.accepted + 1];
    std::printf("oracle-reject ctx=%zu width=%zu reject_at=%zu kept=%zu "
                "commit_exact=%d continued_exact=%d continued_top1=%d "
                "verified_commit_exact=%d\n",
                origin, width, reject, cycle.accepted, commit_exact,
                continued_exact, continued_top1, cycle.verified_commit_exact);
    passed &= cycle.accepted == reject && cycle.next_matches && continued_top1 &&
              cycle.verified_commit_exact;
  }
  return passed;
}

bool RunOracleSweep(Engine& engine, std::span<const std::int32_t> prompt,
                    std::span<const std::size_t> widths, int repeats,
                    bool quality) {
  namespace i2 = gufo::models::inkling2;
  auto session = engine.NewSession();
  const auto origin = prompt.size();
  const auto max_width = *std::max_element(widths.begin(), widths.end());
  const auto trace_rows = max_width + kOracleContinuationRows;
  const auto visits = i2::kVisits + (engine.has_drafter() ? i2::kDraftLayers : 0);
  for (std::uint32_t visit = 0; visit < visits; ++visit) {
    if (!i2::SessionStateAccess::Global(*session, visit) &&
        i2::SessionStateAccess::RingRows(*session, visit) <
            std::min(origin, i2::kWindowRows) + trace_rows) {
      std::fprintf(stderr, "oracle replay would overwrite prompt KV in visit %u\n", visit);
      return false;
    }
  }
  engine.Forward(*session, prompt);
  if (engine.VerifyRows(*session) < max_width) {
    std::fprintf(stderr, "oracle widths cross a verification boundary at %zu\n", origin);
    return false;
  }
  const OracleCheckpoint checkpoint(*session, engine.has_drafter());
  const auto ref = CollectOracleReference(engine, *session, trace_rows, quality);
  const auto token_bytes = std::span(
      reinterpret_cast<const std::uint8_t*>(ref.tokens.data()),
      ref.tokens.size() * sizeof(ref.tokens.front()));
  gufo::crypto::Sha256Hasher trace_digest;
  trace_digest.Update(token_bytes);
  std::printf("oracle-trace ctx=%zu tokens=%zu sha256=", origin, ref.tokens.size());
  for (const auto byte : trace_digest.Finish())
    std::printf("%02x", static_cast<unsigned>(byte));
  std::putchar('\n');
  bool passed = true;
  for (const auto width : widths) {
    const auto candidates = std::span(ref.tokens).first(width);
    double verify_ms = 0.0, commit_ms = 0.0;
    std::size_t confirmed = 0, full = 0;
    for (int trial = 0; trial <= repeats; ++trial) {
      checkpoint.Restore(*session);
      const auto cycle = RunOracleCycle(engine, *session, candidates, ref, false);
      std::printf("oracle-cycle ctx=%zu width=%zu trial=%d warm=%d "
                  "verify_ms=%.4f commit_ms=%.4f confirmed=%zu next_matches=%d\n",
                  origin, width, trial, trial == 0, cycle.verify_ms,
                  cycle.commit_ms, cycle.accepted, cycle.next_matches);
      if (trial == 0)
        continue;
      confirmed += cycle.accepted;
      full += cycle.accepted == width && cycle.next_matches;
      verify_ms += cycle.verify_ms;
      commit_ms += cycle.commit_ms;
    }
    std::printf("oracle-summary ctx=%zu width=%zu rounds=%d confirmed=%zu full=%zu "
                "verify_ms=%.4f commit_ms=%.4f effective_tok_s=%.4f\n",
                origin, width, repeats, confirmed, full, verify_ms / repeats,
                commit_ms / repeats, 1000.0 * confirmed / (verify_ms + commit_ms));
    passed &= full == static_cast<std::size_t>(repeats);
    if (quality)
      passed &= CheckOracleWidth(engine, *session, checkpoint, ref, width);
    std::fflush(stdout);
  }
  return passed;
}

bool ParseOracleWidths(std::string_view input, std::vector<std::size_t>& widths) {
  while (!input.empty()) {
    const auto comma = input.find(',');
    const auto item = input.substr(0, comma);
    std::size_t width = 0;
    const auto [end, error] =
        std::from_chars(item.data(), item.data() + item.size(), width);
    if (error != std::errc{} || end != item.data() + item.size() ||
        width == 0 || (width > 8 && width != Engine::kStandardVerifyRows) ||
        std::find(widths.begin(), widths.end(), width) != widths.end())
      return false;
    widths.push_back(width);
    if (comma == std::string_view::npos)
      return true;
    input.remove_prefix(comma + 1);
  }
  return false;
}

bool RunSlotProfile(Engine& engine, std::span<const std::int32_t> prompt,
                    bool exact, bool measure_kl) {
  constexpr std::size_t timed_widths[] = {16, 32, Engine::kStandardVerifyRows};
  constexpr std::size_t boundary_widths[] = {
      9, 10, 11, 14, 15, 16, 19, 20, 21, 24, 25, 26, 29, 30, 31,
      Engine::kStandardVerifyRows};
  const bool read_logits = exact || measure_kl;
  const auto widths = read_logits ? std::span<const std::size_t>(boundary_widths)
                                  : std::span<const std::size_t>(timed_widths);
  const std::size_t rounds = read_logits ? 1 : 6;
  const std::size_t vocab = engine.config().n_vocab_text;
  using Clock = std::chrono::steady_clock;
  std::vector<std::int32_t> reference;
  std::vector<std::vector<float>> reference_logits;
  {
    auto session = engine.NewSession();
    engine.Forward(*session, prompt);
    for (std::size_t i = 0; i < Engine::kMaxVerifyRows + widths.size() * rounds;
         ++i) {
      const auto& logits = session->logits();
      reference.push_back(static_cast<std::int32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin()));
      engine.Decode(*session, reference.back());
      if (read_logits)
        reference_logits.push_back(session->logits());
    }
  }
  auto session = engine.NewSession();
  engine.Forward(*session, prompt);
  std::size_t offset = 0;
  for (std::size_t round = 0; round < rounds; ++round) {
    for (std::size_t width : widths) {
      if (engine.VerifyRows(*session) < width) {
        std::fprintf(stderr, "slot profile crossed a verification boundary\n");
        return false;
      }
      std::int32_t selected[Engine::kMaxVerifyRows];
      engine.Verify(*session, std::span(reference).subspan(offset, width),
                    nullptr, selected);
      const auto expected = reference.begin() + offset + 1;
      if (!measure_kl && !std::equal(selected, selected + width, expected)) {
        std::fprintf(stderr, "slot profile AR mismatch at pos=%zu rows=%zu\n",
                     prompt.size() + offset, width);
        return false;
      }
      if (read_logits) {
        std::span<const float> rows;
        engine.ReadVerifyRows(0, width, &rows);
        double kl_sum = 0.0, kl_max = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
          const auto row = rows.subspan(i * vocab, vocab);
          if (exact &&
              std::memcmp(row.data(), reference_logits[offset + i].data(),
                          vocab * sizeof(float)) != 0) {
            std::fprintf(stderr,
                         "verification logits differ at pos=%zu width=%zu row=%zu\n",
                         prompt.size() + offset, width, i);
            return false;
          }
          if (measure_kl) {
            const double kl = LogitKl(reference_logits[offset + i], row);
            if (!std::isfinite(kl)) {
              std::fprintf(stderr, "nonfinite KL at pos=%zu width=%zu row=%zu\n",
                           prompt.size() + offset, width, i);
              return false;
            }
            kl_sum += kl;
            kl_max = std::max(kl_max, kl);
          }
        }
        if (measure_kl) {
          std::size_t mismatches = 0;
          for (std::size_t i = 0; i < width; ++i)
            mismatches += selected[i] != expected[i];
          std::fprintf(stderr,
                       "slot-kl rows=%zu mean=%.9g max=%.9g greedy_mismatches=%zu\n",
                       width, kl_sum / width, kl_max, mismatches);
        }
      }
      const auto start = Clock::now();
      engine.CommitVerify(*session, 1, {});
      const double commit_us =
          std::chrono::duration<double, std::micro>(Clock::now() - start).count();
      if (exact &&
          std::memcmp(session->logits().data(), reference_logits[offset].data(),
                      vocab * sizeof(float)) != 0) {
        std::fprintf(stderr, "committed logits differ at pos=%zu width=%zu\n",
                     prompt.size() + offset, width);
        return false;
      }
      std::fprintf(stderr,
                   "slot-profile round=%zu pos=%zu rows=%zu commit_us=%.3f\n",
                   round, prompt.size() + offset, width, commit_us);
      ++offset;
    }
  }
  return true;
}

// 固定AR列で全採択と途中棄却を再現し、DSparkでは射影の幅境界も通す。
bool RunVerificationPhases(Engine& engine, std::span<const std::int32_t> prompt) {
  struct CommitCase { std::size_t width, keep; };
  constexpr std::size_t rounds = 3;
  constexpr std::size_t early_keep = 6;
  constexpr CommitCase original[] = {{32, 32}, {32, early_keep}, {48, 48},
                                     {48, early_keep}, {64, 64}, {64, early_keep}};
  constexpr CommitCase with_drafter[] = {{64, 1}, {64, 6}, {64, 16},
                                         {64, 17}, {64, 32}, {64, 33},
                                         {64, 48}, {64, 64}};
  const std::span<const CommitCase> cases = engine.has_drafter()
      ? std::span<const CommitCase>(with_drafter) : std::span<const CommitCase>(original);
  std::size_t total = 0;
  for (const auto& c : cases)
    total += rounds * (c.keep + (c.keep < c.width));
  const auto argmax = [](const std::vector<float>& logits) {
    return static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  std::vector<std::int32_t> reference;
  {
    auto ar = engine.NewSession();
    engine.Forward(*ar, prompt);
    for (std::size_t i = 0; i <= total + Engine::kMaxVerifyRows; ++i) {
      reference.push_back(argmax(ar->logits()));
      engine.Decode(*ar, reference.back());
    }
  }
  auto session = engine.NewSession();
  engine.Forward(*session, prompt);
  gufo::crypto::Sha256Hasher commit_digest;
  std::size_t offset = 0;
  for (std::size_t round = 0; round < rounds; ++round) {
    for (const auto [width, keep] : cases) {
      const bool reject = keep < width;
      if (engine.VerifyRows(*session) < width) return false;
      const auto pos = prompt.size() + offset;
      std::vector<std::int32_t> candidate(reference.begin() + offset,
                                          reference.begin() + offset + width);
      if (reject)
        candidate[keep] = (candidate[keep] + 1) %
                          static_cast<std::int32_t>(engine.config().n_vocab_text);
      std::int32_t observed[Engine::kMaxVerifyRows];
      engine.Verify(*session, candidate, nullptr, observed);
      if (!std::equal(observed, observed + keep, reference.begin() + offset + 1))
        return false;
      const auto started = std::chrono::steady_clock::now();
      engine.CommitVerify(*session, keep, {});
      const double commit_us = std::chrono::duration<double,std::micro>(
          std::chrono::steady_clock::now() - started).count();
      offset += keep;
      const auto& logits = session->logits();
      if (argmax(logits) != reference[offset]) return false;
      if (engine.has_drafter()) {
        commit_digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(logits.data()),
                                       logits.size() * sizeof(float)));
        std::array<std::int32_t, 3> proposals{};
        std::array<float, 3> confidence{};
        if (!engine.DraftReady(*session)) return false;
        const auto n = engine.Propose(*session, reference[offset], proposals.size(),
                                      proposals.data(), confidence.data());
        commit_digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(&n), sizeof(n)));
        commit_digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(proposals.data()),
                                       n * sizeof(proposals[0])));
        commit_digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(confidence.data()),
                                       n * sizeof(confidence[0])));
      }
      if (reject) {
        engine.Decode(*session, reference[offset++]);
        const auto& continuation = session->logits();
        if (argmax(continuation) != reference[offset]) return false;
        if (engine.has_drafter())
          commit_digest.Update(std::span(
              reinterpret_cast<const std::uint8_t*>(continuation.data()),
              continuation.size() * sizeof(float)));
      }
      std::fprintf(stderr,
                   "phase-case round=%zu pos=%zu rows=%zu kept=%zu commit_host_us=%.3f\n",
                   round, pos, width, keep, commit_us);
    }
  }
  if (engine.has_drafter()) {
    std::printf("commit-state-sha256=");
    for (const auto byte : commit_digest.Finish())
      std::printf("%02x", static_cast<unsigned>(byte));
    std::printf("\n");
  }
  return true;
}

// キャッシュ経路で各層のK/Vを取り出し、繰り延べ射影後の値を照合する。
bool CaptureDeferredDrafterKv(const gufo::models::inkling2::Session& session,
                             std::size_t context) {
  using Clock = std::chrono::steady_clock;
  namespace i2 = gufo::models::inkling2;
  i2::StateMeta meta{};
  i2::SessionStateAccess::DraftOut(session, meta);
  const auto end = session.position();
  if (meta.draft_valid != end || meta.draft_first > context) {
    std::fprintf(stderr, "deferred-cache-check cannot capture the whole committed range\n");
    return false;
  }
  gufo::crypto::Sha256Hasher digest;
  std::array<std::size_t, i2::kDraftLayers> captured{};
  std::array<std::array<std::string, 2>, i2::kDraftLayers> layer_digests{};
  std::vector<std::byte> bytes;
  double snapshot_ms = 0.0;
  for (std::uint32_t layer = 0; layer < i2::kDraftLayers; ++layer) {
    const std::uint32_t visit = i2::kVisits + layer;
    const auto ring = i2::SessionStateAccess::RingRows(session, visit);
    // 全履歴層では今回の確定範囲を全部、リング層では残っている物理容量分を読む。
    const auto first = ring == 0
        ? context
        : std::max<std::size_t>(meta.draft_first, end - std::min<std::size_t>(end, ring));
    captured[layer] = end - first;
    bytes.resize(captured[layer] * i2::kKvRowBytes);
    for (const bool value : {false, true}) {
      const auto started = Clock::now();
      i2::SessionStateAccess::RowsOut(session, visit, value, first, end, bytes.data());
      snapshot_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - started).count();
      const auto payload = std::span(
          reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
      digest.Update(payload);
      layer_digests[layer][value] = gufo::crypto::Sha256Hex(payload);
    }
  }
  std::array<std::byte, i2::kDraftFBytes> markov{};
  const auto markov_started = Clock::now();
  i2::SessionStateAccess::DraftFOut(session, 0, markov.size(), markov.data());
  const auto markov_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - markov_started).count();
  const auto markov_digest = gufo::crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(markov.data()), markov.size()));
  std::printf("dspark-deferred-cache-check end=%zu window0=%zu global=%zu "
              "window2=%zu snapshot_ms=%.3f kv_sha256=%s "
              "markov_ms=%.3f markov_pos=%zu markov_sha256=%s",
              end, captured[0], captured[1], captured[2], snapshot_ms,
              digest.FinishHex().c_str(), markov_ms,
              static_cast<std::size_t>(meta.draft_f_pos), markov_digest.c_str());
  for (std::size_t layer = 0; layer < layer_digests.size(); ++layer)
    std::printf(" k%zu_sha256=%s v%zu_sha256=%s", layer,
                layer_digests[layer][0].c_str(), layer,
                layer_digests[layer][1].c_str());
  std::printf("\n");
  return true;
}

// 固定列を幅64で確定し続け、DSparkの再開と主モデルの継続を照合する。
bool RunDeferredDrafterCheck(Engine& engine, std::span<const std::int32_t> ids,
                            std::size_t context, std::size_t rows,
                            bool capture_cache) {
  using Clock = std::chrono::steady_clock;
  using gufo::models::inkling2::Drafter;
  constexpr std::size_t width = Engine::kStandardVerifyRows;
  auto session = engine.NewSession();
  engine.Forward(*session, ids.first(context));
  double verify_ms = 0.0, commit_ms = 0.0;
  for (std::size_t offset = 0; offset < rows; offset += width) {
    if (engine.VerifyRows(*session) < width) {
      std::fprintf(stderr, "deferred-check crossed a verification boundary at %zu\n",
                   session->position());
      return false;
    }
    const auto started = Clock::now();
    engine.Verify(*session, ids.subspan(context + offset, width), nullptr);
    const auto verified = Clock::now();
    engine.CommitVerify(*session, width, {}, rows - offset - width);
    verify_ms +=
        std::chrono::duration<double, std::milli>(verified - started).count();
    commit_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - verified).count();
  }
  if (session->position() != context + rows || !engine.DraftReady(*session)) {
    std::fprintf(stderr,
                 "deferred-check drafter is not ready after committing %zu rows\n",
                 rows);
    return false;
  }
  if (capture_cache && !CaptureDeferredDrafterKv(*session, context))
    return false;
  const auto& logits = session->logits();
  if (logits.size() != engine.config().n_vocab_text) {
    std::fprintf(stderr, "deferred-check last committed logits are missing\n");
    return false;
  }
  auto anchor = static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
  std::array<std::int32_t, Drafter::kMaxDraft> proposals{};
  std::array<float, Drafter::kMaxDraft> confidence{};
  const auto started = Clock::now();
  const auto count = engine.Propose(*session, anchor, Drafter::kMaxDraft,
                                    proposals.data(), confidence.data());
  const auto resume_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - started).count();
  if (count <= 0 || static_cast<std::size_t>(count) > proposals.size() ||
      session->position() != context + rows) {
    std::fprintf(stderr, "deferred-check invalid proposal count or session position\n");
    return false;
  }
  gufo::crypto::Sha256Hasher draft_digest;
  const auto id_bytes = std::span(
      reinterpret_cast<const std::uint8_t*>(proposals.data()),
      count * sizeof(proposals[0]));
  const auto confidence_bytes = std::span(
      reinterpret_cast<const std::uint8_t*>(confidence.data()),
      count * sizeof(confidence[0]));
  draft_digest.Update(id_bytes);
  draft_digest.Update(confidence_bytes);
  const auto origin_anchor = anchor;
  gufo::crypto::Sha256Hasher main_digest;
  for (std::size_t i = 0; i < kDeferredCheckContinuation; ++i) {
    main_digest.Update(std::span(reinterpret_cast<const std::uint8_t*>(&anchor),
                                 sizeof(anchor)));
    engine.Step(*session, anchor, &anchor);
  }
  const auto ring = engine.ring_rows();
  std::printf("dspark-deferred-check ctx=%zu rows=%zu width=%zu ring=%u "
              "ring_overrun_rows=%zu verify_ms=%.3f commit_ms=%.3f resume_ms=%.3f "
              "measured_ms=%.3f proposals=%d draft_sha256=",
              context, rows, width, ring, rows > ring ? rows - ring : 0,
              verify_ms, commit_ms, resume_ms, verify_ms + commit_ms + resume_ms, count);
  for (const auto byte : draft_digest.Finish())
    std::printf("%02x", static_cast<unsigned>(byte));
  std::printf(" main_sha256=%s draft_ids_sha256=%s draft_confidence_sha256=%s "
              "draft_anchor=%d draft_ids=",
              main_digest.FinishHex().c_str(),
              gufo::crypto::Sha256Hex(id_bytes).c_str(),
              gufo::crypto::Sha256Hex(confidence_bytes).c_str(), origin_anchor);
  for (int i = 0; i < count; ++i)
    std::printf("%s%d", i == 0 ? "" : ",", proposals[i]);
  std::printf(" draft_confidence_bits=");
  for (int i = 0; i < count; ++i)
    std::printf("%s%08x", i == 0 ? "" : ",",
                static_cast<unsigned>(std::bit_cast<std::uint32_t>(confidence[i])));
  std::printf("\n");
  return true;
}

// 提案内容が変わっても同じ検証幅と棄却位置を保てるよう、各セッションのAR列を使う。
bool RunBatchSpecCheck(Engine& engine, std::span<const std::int32_t> prompt,
                       int sessions, int rounds) {
  using gufo::models::inkling2::Drafter;
  using gufo::models::inkling2::Session;
  using Clock = std::chrono::steady_clock;
  constexpr std::array<std::size_t, 2> widths{8, 6}, keeps{3, 5};
  static_assert(widths[0] + widths[1] <= Engine::kMaxBatchVerifyRows);
  const auto count = static_cast<std::size_t>(sessions);
  const auto length = static_cast<std::size_t>(rounds);
  const auto live_rows = count == 1 ? widths.front() : widths[0] + widths[1];
  const int vocab = static_cast<int>(engine.config().n_vocab_text);
  if (prompt.size() < 2 ||
      prompt.size() + length * keeps.back() + widths.front() > engine.max_context()) {
    std::fprintf(stderr, "batch spec check needs prompt and verification headroom\n");
    return false;
  }
  std::array<std::vector<std::int32_t>, 2> reference;
  std::array<std::unique_ptr<Session>, 2> owned;
  std::array<Session*, 2> active{};
  std::vector<std::int32_t> rotated;
  if (count == 2) {
    rotated.assign(prompt.begin(), prompt.end());
    std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end());
  }
  const auto greedy = [](const Session& session) {
    const auto& logits = session.logits();
    return static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  for (std::size_t g = 0; g < count; ++g) {
    const auto input = g == 0 ? prompt : std::span<const std::int32_t>(rotated);
    {
      auto ar = engine.NewSession();
      engine.Forward(*ar, input);
      auto& line = reference[g];
      line.push_back(greedy(*ar));
      for (std::size_t i = 0; i < length * keeps[g] + widths[g]; ++i) {
        std::int32_t next = -1;
        engine.Step(*ar, line.back(), &next);
        line.push_back(next);
      }
    }
    owned[g] = engine.NewSession();
    active[g] = owned[g].get();
    engine.Forward(*active[g], input);
    if (greedy(*active[g]) != reference[g].front())
      return false;
  }
  std::array<std::array<std::int32_t, Drafter::kMaxDraft>, 2> proposals{};
  std::array<std::array<float, Drafter::kMaxDraft>, 2> confidence{};
  std::array<Engine::ProposeRequest, 2> requests{};
  std::array<std::span<const float>, 2> logit_views{};
  std::array<std::int32_t, Engine::kMaxVerifyRows> rows{}, selected{};
  gufo::crypto::Sha256Hasher hash;
  std::size_t proposed = 0, committed = 0;
  for (std::size_t i = 0; i < length; ++i) {
    std::size_t first = 0;
    for (std::size_t g = 0; g < count; ++g) {
      const auto pos = i * keeps[g];
      if (engine.VerifyRows(*active[g]) < widths[g]) {
        std::fprintf(stderr, "batch spec check: verification width crossed a boundary\n");
        return false;
      }
      std::copy_n(reference[g].begin() + pos, widths[g], rows.begin() + first);
      // 棄却境界以降は確定しない。次のラウンドはARのトークンから再開する。
      auto& rejected = rows[first + keeps[g]];
      rejected = (rejected + 1) % vocab;
      requests[g] = {.session = active[g],
                     .anchor = rows[first],
                     .n = static_cast<int>(widths[g] - 1),
                     .out = proposals[g].data(),
                     .confidence = confidence[g].data()};
      first += widths[g];
    }
    const auto start = Clock::now();
    engine.ProposeBatch(std::span(requests).first(count));
    const auto proposal_done = Clock::now();
    engine.VerifyBatch(std::span(active).first(count), std::span(widths).first(count),
                       std::span(rows).first(live_rows), nullptr, selected.data());
    const auto verify_done = Clock::now();
    engine.CommitVerifyBatch(std::span(active).first(count),
                             std::span(keeps).first(count),
                             std::span(logit_views).first(count));
    const auto end = Clock::now();
    first = 0;
    for (std::size_t g = 0; g < count; ++g) {
      const auto accepted = std::span(selected).subspan(first, keeps[g]);
      if (requests[g].done < 0 || requests[g].done > requests[g].n ||
          !std::equal(accepted.begin(), accepted.end(),
                      reference[g].begin() + i * keeps[g] + 1) ||
          active[g]->position() != prompt.size() + (i + 1) * keeps[g]) {
        std::fprintf(stderr, "batch spec check: AR/commit mismatch round=%zu session=%zu\n",
                     i, g);
        return false;
      }
      hash.Update(std::span(reinterpret_cast<const std::uint8_t*>(accepted.data()),
                            accepted.size_bytes()));
      proposed += requests[g].done;
      committed += keeps[g];
      first += widths[g];
    }
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("batch-spec-round ctx=%zu sessions=%d round=%zu rows=%zu "
                "propose_ms=%.6f verify_ms=%.6f commit_ms=%.6f\n",
                prompt.size(), sessions, i, live_rows, ms(start, proposal_done),
                ms(proposal_done, verify_done), ms(verify_done, end));
  }
  for (std::size_t g = 0; g < count; ++g) {
    const auto pos = length * keeps[g];
    std::int32_t continuation = -1;
    engine.Step(*active[g], reference[g][pos], &continuation);
    if (continuation != reference[g][pos + 1]) {
      std::fprintf(stderr, "batch spec check: post-commit mismatch session=%zu\n", g);
      return false;
    }
  }
  std::printf("batch-spec-check ctx=%zu sessions=%d rounds=%d proposed=%zu "
              "committed=%zu sha256=", prompt.size(), sessions, rounds,
              proposed, committed);
  for (const auto byte : hash.Finish())
    std::printf("%02x", static_cast<unsigned>(byte));
  std::printf("\n");
  return true;
}

// 既知の AR 列で先行検証の打ち切りと確定後の状態を比較する。
bool RunStagedSpec(Engine& engine, std::span<const std::int32_t> prompt) {
  using Clock = std::chrono::steady_clock;
  const bool device_commit = gufo::models::inkling2::IsCacheOptionEnabled(
      gufo::models::inkling2::kGpuGreedyCommitOption, false);
  constexpr std::size_t first = 16;
  std::size_t width = 0;
  std::vector<std::size_t> mismatches;
  const std::size_t vocab = engine.config().n_vocab_text;
  const auto argmax = [](std::span<const float> logits) {
    return static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  std::vector<std::int32_t> reference;
  std::vector<std::vector<float>> logits;
  {
    auto session = engine.NewSession();
    engine.Forward(*session, prompt);
    width = engine.VerifyRows(*session);
    if (width != Engine::kStandardVerifyRows && width != Engine::kMaxVerifyRows) {
      std::fprintf(stderr, "staged spec requires a full verification window\n");
      return false;
    }
    mismatches = {width, first - 1, first, 0, 1, width - 1};
    if (width > Engine::kStandardVerifyRows)
      mismatches.push_back(Engine::kStandardVerifyRows);
    for (std::size_t mismatch : mismatches) {
      const std::size_t count = std::min(mismatch + 1, width);
      for (std::size_t i = 0; i <= count; ++i) {
        reference.push_back(argmax(session->logits()));
        engine.Decode(*session, reference.back());
        logits.push_back(session->logits());
      }
    }
    for (std::size_t i = 0; i < width; ++i) {
      reference.push_back(argmax(session->logits()));
      engine.Decode(*session, reference.back());
    }
  }

  bool exact = true;
  for (const std::size_t initial : {width, first}) {
    auto session = engine.NewSession();
    engine.Forward(*session, prompt);
    std::size_t offset = 0;
    for (const std::size_t mismatch : mismatches) {
      std::vector<std::int32_t> candidate(reference.begin() + offset,
                                          reference.begin() + offset + width);
      if (mismatch < width) {
        candidate[mismatch] = static_cast<std::int32_t>(
            (static_cast<std::size_t>(candidate[mismatch]) + 1) % vocab);
      }
      auto next = argmax(session->logits());
      std::size_t kept = 0, evaluated = 0, calls = 0, differences = 0;
      double verify_ms = 0, commit_ms = 0;
      gufo::crypto::Sha256Hasher state_digest;
      const auto hash_logits = [&](std::span<const float> scores) {
        state_digest.Update({reinterpret_cast<const std::uint8_t*>(scores.data()),
                             scores.size_bytes()});
      };
      while (kept < width && next == candidate[kept]) {
        const std::size_t count = kept == 0 ? initial : width - kept;
        if (engine.VerifyRows(*session) < count) {
          std::fprintf(stderr, "staged spec crossed a verification boundary\n");
          return false;
        }
        std::vector<std::int32_t> selected(count);
        std::size_t device_keep = 0;
        const auto start = Clock::now();
        engine.Verify(*session, std::span(candidate).subspan(kept, count),
                      nullptr, selected.data(), {}, nullptr, true, false, false,
                      device_commit && count > 1 ? &device_keep : nullptr);
        verify_ms += std::chrono::duration<double, std::milli>(Clock::now() -
                                                               start).count();
        ++calls;
        evaluated += count;
        std::size_t accept = 1;
        while (accept < count && candidate[kept + accept] == selected[accept - 1])
          ++accept;
        if (device_commit && count > 1 && device_keep != accept) {
          std::fprintf(stderr, "GPU greedy commit chose %zu rows, expected %zu\n",
                       device_keep, accept);
          return false;
        }
        std::span<const float> rows;
        engine.ReadVerifyRows(0, accept, &rows);
        hash_logits(rows);
        for (std::size_t row = 0; row < accept; ++row) {
          if (std::memcmp(rows.data() + row * vocab,
                          logits[offset + kept + row].data(),
                          vocab * sizeof(float)) != 0)
            ++differences;
        }
        const auto commit = Clock::now();
        engine.CommitVerify(*session, accept, {});
        commit_ms += std::chrono::duration<double, std::milli>(Clock::now() -
                                                               commit).count();
        kept += accept;
        next = selected[accept - 1];
        if (accept < count)
          break;
      }
      const std::size_t accepted = kept;
      if (kept < width) {
        const auto correction = Clock::now();
        engine.Decode(*session, next);
        commit_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - correction).count();
        ++kept;
      }
      if (accepted != mismatch || kept != std::min(mismatch + 1, width)) {
        std::fprintf(stderr,
                     "staged commit mismatch initial=%zu width=%zu offset=%zu "
                     "expected=%zu accepted=%zu committed=%zu\n",
                     initial, width, offset, mismatch, accepted, kept);
        return false;
      }
      const auto& committed = logits[offset + kept - 1];
      const bool committed_exact = std::memcmp(session->logits().data(),
                                               committed.data(),
                                               vocab * sizeof(float)) == 0;
      const bool committed_top1 = argmax(session->logits()) == argmax(committed);
      hash_logits(session->logits());
      engine.Decode(*session, reference[offset + kept]);
      const auto& continued = logits[offset + kept];
      if (std::memcmp(session->logits().data(), continued.data(),
                      vocab * sizeof(float)) != 0)
        ++differences;
      const bool continued_top1 = argmax(session->logits()) == argmax(continued);
      hash_logits(session->logits());
      exact &= differences == 0 && committed_exact && committed_top1 && continued_top1;
      std::printf("staged initial=%zu width=%zu ctx=%zu mismatch_offset=%zu "
                  "accepted=%zu committed=%zu evaluated=%zu calls=%zu "
                  "verify_ms=%.3f commit_ms=%.3f logit_mismatches=%zu "
                  "committed_exact=%d committed_top1=%d continued_top1=%d state_sha256=%s\n",
                  initial, width, prompt.size(), mismatch, accepted, kept,
                  evaluated, calls, verify_ms, commit_ms, differences,
                  static_cast<int>(committed_exact), static_cast<int>(committed_top1),
                  static_cast<int>(continued_top1), state_digest.FinishHex().c_str());
      std::fflush(stdout);
      offset += kept + 1;
    }
  }
  return exact;
}

bool RunLoopStateTrace(Engine& engine, std::span<const std::int32_t> ids,
                       std::size_t context_length, std::size_t sample_count,
                       const std::string& output_path) {
  using Clock = std::chrono::steady_clock;
  constexpr std::size_t kDraftCount =
      gufo::models::inkling2::Drafter::kMaxDraft;
  static_assert(sizeof(float) == sizeof(std::uint32_t));
  static_assert(std::numeric_limits<float>::is_iec559);
  const auto& config = engine.config();
  const std::vector<int> visits = CorePassEndVisits(
      static_cast<int>(config.core_start), static_cast<int>(config.core_end),
      static_cast<int>(config.n_passes));
  const std::size_t required = context_length + sample_count + kDraftCount + 1;
  if (context_length == 0 || sample_count == 0 ||
      sample_count > kMaxLoopTraceSamples || required > ids.size() ||
      context_length + sample_count >= engine.max_context()) {
    std::fprintf(stderr,
                 "loop trace request is invalid: trace bounds exceed tokens "
                 "or context; provide 1..4096 samples and draft lookahead\n");
    return false;
  }

  const std::filesystem::path reservation_path = output_path + ".lock";
  std::error_code path_error;
  const bool reserved =
      std::filesystem::create_directory(reservation_path, path_error);
  if (path_error || !reserved) {
    std::fprintf(stderr,
                 "loop trace output path is reserved: %s; %s\n",
                 output_path.c_str(),
                 path_error ? path_error.message().c_str()
                            : "choose an unused path and preserve prior results");
    return false;
  }
  const bool output_exists = std::filesystem::exists(output_path, path_error);
  if (path_error || output_exists) {
    std::error_code release_error;
    std::filesystem::remove(reservation_path, release_error);
    std::fprintf(stderr,
                 "loop trace output path is unavailable: %s; %s\n",
                 output_path.c_str(),
                 path_error ? path_error.message().c_str()
                            : "choose a new path to preserve prior results");
    return false;
  }
  std::ofstream output(output_path, std::ios::binary);
  if (!output) {
    std::error_code release_error;
    std::filesystem::remove(reservation_path, release_error);
    std::fprintf(stderr, "cannot open loop trace output %s\n",
                 output_path.c_str());
    return false;
  }
  const std::array<char, 8> magic{'G', 'U', 'F', 'O', 'L', 'P', '1', '\0'};
  const std::uint32_t version = 1;
  const std::uint32_t pass_count = static_cast<std::uint32_t>(visits.size());
  const std::uint32_t embedding = config.n_embd;
  const std::uint64_t context = context_length;
  const std::uint64_t samples = sample_count;
  const auto write_le = [&output]<typename T>(T value) {
    using U = std::make_unsigned_t<T>;
    U bits = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
      const char byte = static_cast<char>((bits >> (i * 8)) & 0xffU);
      output.write(&byte, 1);
    }
  };
  const auto write_float = [&write_le](float value) {
    write_le(std::bit_cast<std::uint32_t>(value));
  };
  output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  write_le(version);
  write_le(pass_count);
  write_le(embedding);
  write_le(context);
  write_le(samples);
  for (const int visit : visits)
    write_le(static_cast<std::int32_t>(visit));
  if (!output) {
    std::fprintf(stderr, "cannot write loop trace header %s\n",
                 output_path.c_str());
    return false;
  }

  auto session = engine.NewSession();
  engine.Forward(*session, ids.first(context_length));
  std::vector<float> states(visits.size() * config.n_embd);
  std::vector<std::uint8_t> captured(visits.size());
  engine.SetTapVisits(visits);
  std::uint64_t drafted = 0, accepted = 0;
  double tap_forward_ms = 0.0, proposal_ms = 0.0;
  for (std::size_t i = 0; i < sample_count; ++i) {
    std::fill(states.begin(), states.end(), 0.0F);
    std::fill(captured.begin(), captured.end(), 0);
    engine.SetTap([&](int visit, const char* what,
                      const std::vector<float>& row) {
      if (std::string_view(what) != "l_out")
        return;
      const auto found = std::lower_bound(visits.begin(), visits.end(), visit);
      if (found == visits.end() || *found != visit)
        return;
      const std::size_t pass =
          static_cast<std::size_t>(found - visits.begin());
      if (row.size() != config.n_embd)
        throw std::runtime_error("loop trace tap has an invalid row width");
      std::copy(row.begin(), row.end(),
                states.begin() + pass * config.n_embd);
      captured[pass] = 1;
    });
    const std::size_t position = context_length + i;
    const std::int32_t current = ids[position];
    const auto forward_start = Clock::now();
    engine.Forward(*session, std::span(&current, 1));
    tap_forward_ms += std::chrono::duration<double, std::milli>(
                          Clock::now() - forward_start)
                          .count();
    engine.SetTap({});
    if (std::find(captured.begin(), captured.end(), 0) != captured.end()) {
      std::fprintf(stderr,
                   "loop trace is incomplete: a core-pass tap was missed; "
                   "check the visit map and diagnostic filter\n");
      return false;
    }

    std::array<std::int32_t, kDraftCount> proposals{};
    std::array<float, kDraftCount> confidence{};
    int proposal_count = 0;
    const auto proposal_start = Clock::now();
    if (engine.DraftReady(*session))
      proposal_count = engine.Propose(
          *session, current, static_cast<int>(kDraftCount), proposals.data(),
          confidence.data());
    proposal_ms += std::chrono::duration<double, std::milli>(
                       Clock::now() - proposal_start)
                       .count();
    std::size_t accepted_prefix = 0;
    while (accepted_prefix < static_cast<std::size_t>(proposal_count) &&
           proposals[accepted_prefix] == ids[position + 1 + accepted_prefix])
      ++accepted_prefix;
    drafted += static_cast<std::uint64_t>(proposal_count);
    accepted += accepted_prefix;

    const std::uint64_t pos64 = position;
    const std::int32_t next_token = ids[position + 1];
    const std::uint32_t n_drafts = static_cast<std::uint32_t>(proposal_count);
    const std::uint32_t n_accepted =
        static_cast<std::uint32_t>(accepted_prefix);
    write_le(pos64);
    write_le(current);
    write_le(next_token);
    write_le(n_drafts);
    write_le(n_accepted);
    for (const auto token : proposals)
      write_le(token);
    for (const float score : confidence)
      write_float(score);
    for (const float state : states)
      write_float(state);
    if (!output) {
      std::fprintf(stderr, "cannot write loop trace record %zu\n", i);
      return false;
    }
  }
  output.close();
  if (!output) {
    std::fprintf(stderr, "cannot finish loop trace output %s\n",
                 output_path.c_str());
    return false;
  }
  std::error_code release_error;
  if (!std::filesystem::remove(reservation_path, release_error) ||
      release_error) {
    std::fprintf(stderr,
                 "loop trace was written but its reservation remains: %s; %s\n",
                 reservation_path.string().c_str(),
                 release_error ? release_error.message().c_str()
                               : "remove the stale reservation after verifying the trace");
    return false;
  }
  std::printf("loop_trace context=%zu samples=%zu passes=%zu embedding=%u "
              "visits=",
              context_length, sample_count, visits.size(), embedding);
  for (std::size_t i = 0; i < visits.size(); ++i)
    std::printf("%s%d", i == 0 ? "" : ",", visits[i]);
  std::printf(" drafted=%llu accepted=%llu tap_forward_ms=%.3f "
              "dspark_propose_ms=%.3f output=%s\n",
              static_cast<unsigned long long>(drafted),
              static_cast<unsigned long long>(accepted), tap_forward_ms,
              proposal_ms, output_path.c_str());
  return true;
}

bool RunLoopTargetTrace(Engine& engine, std::span<const std::int32_t> ids,
                        std::size_t context_length, std::size_t sample_count,
                        const std::string& output_path) {
  using Clock = std::chrono::steady_clock;
  const std::size_t required = context_length + sample_count + 1;
  if (context_length == 0 || sample_count == 0 ||
      sample_count > kMaxLoopTraceSamples || required > ids.size() ||
      context_length + sample_count >= engine.max_context()) {
    std::fprintf(stderr,
                 "loop target trace request is invalid: bounds exceed tokens "
                 "or context; provide 1..4096 samples and next-token labels\n");
    return false;
  }

  const std::filesystem::path reservation_path = output_path + ".lock";
  std::error_code path_error;
  const bool reserved =
      std::filesystem::create_directory(reservation_path, path_error);
  if (path_error || !reserved) {
    std::fprintf(stderr,
                 "loop target trace path is reserved: %s; %s\n",
                 output_path.c_str(),
                 path_error ? path_error.message().c_str()
                            : "choose an unused path and preserve prior results");
    return false;
  }
  const bool output_exists = std::filesystem::exists(output_path, path_error);
  if (path_error || output_exists) {
    std::error_code release_error;
    std::filesystem::remove(reservation_path, release_error);
    std::fprintf(stderr,
                 "loop target trace path is unavailable: %s; %s\n",
                 output_path.c_str(),
                 path_error ? path_error.message().c_str()
                            : "choose a new path to preserve prior results");
    return false;
  }
  std::ofstream output(output_path, std::ios::binary);
  if (!output) {
    std::error_code release_error;
    std::filesystem::remove(reservation_path, release_error);
    std::fprintf(stderr, "cannot open loop target trace %s\n",
                 output_path.c_str());
    return false;
  }
  const std::array<char, 8> magic{'G', 'U', 'F', 'O', 'T', 'G', '1', '\0'};
  const std::uint32_t version = 1;
  const std::uint64_t context = context_length;
  const std::uint64_t samples = sample_count;
  const auto write_le = [&output]<typename T>(T value) {
    using U = std::make_unsigned_t<T>;
    U bits = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
      const char byte = static_cast<char>((bits >> (i * 8)) & 0xffU);
      output.write(&byte, 1);
    }
  };
  output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  write_le(version);
  write_le(context);
  write_le(samples);
  if (!output) {
    std::fprintf(stderr, "cannot write loop target trace header %s\n",
                 output_path.c_str());
    return false;
  }

  auto session = engine.NewSession();
  engine.Forward(*session, ids.first(context_length));
  std::uint64_t exact = 0;
  double forward_ms = 0.0;
  for (std::size_t i = 0; i < sample_count; ++i) {
    const std::size_t position = context_length + i;
    const std::int32_t current = ids[position];
    const auto started = Clock::now();
    engine.Forward(*session, std::span(&current, 1));
    forward_ms += std::chrono::duration<double, std::milli>(Clock::now() - started)
                      .count();
    const auto logits = session->logits();
    const std::int32_t prediction = static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    const std::int32_t next_token = ids[position + 1];
    exact += static_cast<std::uint64_t>(prediction == next_token);
    write_le(static_cast<std::uint64_t>(position));
    write_le(prediction);
    write_le(next_token);
    if (!output) {
      std::fprintf(stderr, "cannot write loop target trace record %zu\n", i);
      return false;
    }
  }
  output.close();
  if (!output) {
    std::fprintf(stderr, "cannot finish loop target trace %s\n",
                 output_path.c_str());
    return false;
  }
  std::error_code release_error;
  if (!std::filesystem::remove(reservation_path, release_error) ||
      release_error) {
    std::fprintf(stderr,
                 "loop target trace was written but reservation remains: %s; %s\n",
                 reservation_path.string().c_str(),
                 release_error ? release_error.message().c_str()
                               : "remove the stale reservation after verifying the trace");
    return false;
  }
  std::printf("loop_target_trace context=%zu samples=%zu model_top1_match=%llu "
              "accuracy=%.4f forward_ms=%.3f output=%s\n",
              context_length, sample_count,
              static_cast<unsigned long long>(exact),
              static_cast<double>(exact) / static_cast<double>(sample_count),
              forward_ms, output_path.c_str());
  return true;
}

// 自回帰生成時のループヘッド入力と7段先のgreedy正解を保存する。
bool RunLoopHeadTrainingTrace(Engine& engine,
                              std::span<const std::int32_t> ids,
                              std::size_t context_length,
                              std::size_t sample_count,
                              const std::string& output_path,
                              const std::string& model_hash) {
  constexpr std::size_t kFeatures = 9216;
  constexpr std::size_t kHorizons = 7;
  constexpr std::size_t kCandidates = 32768;
  const std::size_t required = context_length + sample_count * kHorizons;
  if (!engine.has_drafter() || context_length == 0 || sample_count == 0 ||
      context_length > ids.size() || required >= engine.max_context() ||
      model_hash.size() != 64) {
    std::fprintf(stderr,
                 "loop-head trace bounds invalid: require attached DSpark, "
                 "7 generated tokens per sample, and model identity\n");
    return false;
  }
  const char* rows_option = std::getenv("GUFO_INKLING2_DSPARK_HEAD_ROWS");
  if (rows_option == nullptr || std::string_view(rows_option) != "32768") {
    std::fprintf(stderr,
                 "loop-head training trace requires "
                 "GUFO_INKLING2_DSPARK_HEAD_ROWS=32768\n");
    return false;
  }
  const std::filesystem::path reservation = output_path + ".lock";
  const std::filesystem::path partial_path = output_path + ".partial";
  std::error_code ec;
  const bool reserved = std::filesystem::create_directory(reservation, ec);
  if (!reserved || ec) {
    std::fprintf(stderr, "loop-head trace output is reserved or exists: %s\n",
                 output_path.c_str());
    return false;
  }
  struct ReservationGuard {
    std::filesystem::path path;
    ~ReservationGuard() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } reservation_guard{reservation};
  if (std::filesystem::exists(output_path) ||
      std::filesystem::exists(partial_path)) {
    std::fprintf(stderr, "loop-head trace output is reserved or exists: %s\n",
                 output_path.c_str());
    return false;
  }
  struct PartialGuard {
    std::filesystem::path path;
    ~PartialGuard() {
      std::error_code ignored;
      std::filesystem::remove(path, ignored);
    }
  } partial_guard{partial_path};
  std::ofstream output(partial_path, std::ios::binary);
  if (!output) {
    std::fprintf(stderr, "cannot open loop-head trace output: %s\n",
                 partial_path.c_str());
    return false;
  }
  const auto write_u32 = [&output](std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
      const char byte = static_cast<char>((value >> (8 * i)) & 0xffU);
      output.write(&byte, 1);
    }
  };
  const auto write_u64 = [&output](std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
      const char byte = static_cast<char>((value >> (8 * i)) & 0xffU);
      output.write(&byte, 1);
    }
  };
  const std::array<char, 8> magic{'G', 'U', 'F', 'O', 'L', 'H', '1', '\0'};
  output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  write_u32(1);
  write_u32(static_cast<std::uint32_t>(kFeatures));
  write_u32(128);
  write_u32(static_cast<std::uint32_t>(kHorizons));
  write_u32(static_cast<std::uint32_t>(kCandidates));
  write_u32(static_cast<std::uint32_t>(engine.config().n_vocab_text));
  write_u64(context_length);
  write_u64(sample_count);
  for (std::size_t i = 0; i < 32; ++i) {
    const auto byte = static_cast<char>(std::stoul(model_hash.substr(i * 2, 2),
                                                   nullptr, 16));
    output.write(&byte, 1);
  }
  gufo::crypto::Sha256Hasher prompt_hasher;
  std::vector<std::uint8_t> prompt_bytes(context_length * 4);
  for (std::size_t i = 0; i < context_length; ++i) {
    const auto token = static_cast<std::uint32_t>(ids[i]);
    for (int byte = 0; byte < 4; ++byte)
      prompt_bytes[i * 4 + static_cast<std::size_t>(byte)] =
          static_cast<std::uint8_t>((token >> (byte * 8)) & 0xffU);
  }
  prompt_hasher.Update(std::span<const std::uint8_t>(prompt_bytes));
  const auto prompt_hash = prompt_hasher.Finish();
  output.write(reinterpret_cast<const char*>(prompt_hash.data()),
               static_cast<std::streamsize>(prompt_hash.size()));
  std::vector<std::int32_t> candidate_ids(kCandidates);
  engine.ExportLoopHeadVocab(candidate_ids);
  for (const std::int32_t id : candidate_ids)
    write_u32(static_cast<std::uint32_t>(id));
  if (!output) {
    std::fprintf(stderr, "cannot write loop-head trace header\n");
    return false;
  }

  auto session = engine.NewSession();
  engine.Forward(*session, ids.first(context_length));
  std::vector<float> features(kFeatures);
  std::int32_t anchor = static_cast<std::int32_t>(
      std::max_element(session->logits().begin(), session->logits().end()) -
      session->logits().begin());
  const bool argmax_only = gufo::models::inkling2::IsCacheOptionEnabled(
      "GUFO_INKLING2_MEM_GREEDY_ARGMAX_ONLY", true) &&
      !gufo::models::inkling2::IsCacheOptionEnabled(
          "GUFO_INKLING2_APPROX_HEAD_TWO_STAGE", false);
  for (std::size_t sample = 0; sample < sample_count; ++sample) {
    engine.ExportLoopHeadInput(*session, anchor, features);
    for (const float value : features) {
      const auto bits = std::bit_cast<std::uint32_t>(value);
      write_u32(bits);
    }
    std::int32_t token = anchor;
    for (std::size_t horizon = 0; horizon < kHorizons; ++horizon) {
      std::int32_t next = -1;
      if (argmax_only)
        next = engine.StepArgmaxOnly(*session, token);
      else
        engine.Step(*session, token, &next);
      if (next < 0 || static_cast<std::uint32_t>(next) >=
                          engine.config().n_vocab_text) {
        std::fprintf(stderr, "invalid greedy label at trace row %zu\n", sample);
        return false;
      }
      write_u32(static_cast<std::uint32_t>(next));
      token = next;
    }
    anchor = token;
    if (!output) {
      std::fprintf(stderr, "failed writing loop-head trace row %zu\n", sample);
      return false;
    }
  }
  output.close();
  if (!output) {
    std::fprintf(stderr, "failed finishing loop-head trace %s\n",
                 output_path.c_str());
    return false;
  }
  std::filesystem::rename(partial_path, output_path, ec);
  if (ec) {
    std::fprintf(stderr,
                 "loop-head trace is complete but could not be finalized: %s\n",
                 ec.message().c_str());
    return false;
  }
  std::printf("loop_head_trace context=%zu samples=%zu horizons=%zu "
              "output=%s\n",
              context_length, sample_count, kHorizons, output_path.c_str());
  return true;
}
} // namespace

int main(int argc, char** argv) {
  std::string model, text, ids_in, ctxs = "64,4096", batches, specs, dspark;
  std::string loop_trace_path;
  std::string loop_target_trace_path;
  std::string loop_head_training_trace_path;
  std::size_t loop_samples = 0;
  int depth = 3;
  bool verify = false, same = false;
  bool staged = false;
  bool slot_profile = false;
  bool phase_profile = false;
  bool deferred_drafter_check = false;
  bool deferred_cache_check = false;
  bool slot_quality = false;
  bool slot_kl = false;
  bool print_prefill_hash = false;
  bool argmax_only = false;
  bool comparison_argmax = false;
  bool comparison_prefill = false;
  bool oracle_quality = false;
  std::string comparison_path;
  std::vector<std::size_t> oracle_widths;
  int comparison_width = 1;
  int comparison_single_rows = 0;
  int batch_spec_sessions = 0;
  int decode = 64;
  unsigned ctx = 32768;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (k == "--model")
      model = next();
    else if (k == "--text")
      text = next();
    else if (k == "--ids")
      ids_in = next();
    else if (k == "--ctxs")
      ctxs = next();
    else if (k == "--decode")
      decode = std::atoi(next().c_str());
    else if (k == "--batch")
      batches = next();
    else if (k == "--batch-spec-check") {
      const auto value = next();
      if (value != "1" && value != "2") {
        std::fprintf(stderr, "--batch-spec-check requires 1 or 2 sessions\n");
        return 2;
      }
      batch_spec_sessions = value == "1" ? 1 : 2;
    }
    else if (k == "--verify")
      verify = true;
    else if (k == "--spec")
      specs = next();
    else if (k == "--spec-staged")
      staged = true;
    else if (k == "--spec-phase-profile")
      phase_profile = true;
    else if (k == "--dspark-deferred-check")
      deferred_drafter_check = true;
    else if (k == "--dspark-deferred-cache-check")
      deferred_cache_check = true;
    else if (k == "--spec-slot-profile")
      slot_profile = true;
    else if (k == "--spec-slot-quality")
      slot_quality = true;
    else if (k == "--spec-slot-kl")
      slot_kl = true;
    else if (k == "--prefill-logits-sha256")
      print_prefill_hash = true;
    else if (k == "--argmax-only")
      argmax_only = true;
    else if (k == "--oracle-widths") {
      if (!oracle_widths.empty() || !ParseOracleWidths(next(), oracle_widths)) {
        std::fprintf(stderr, "oracle widths require distinct values from 1..8 or 64\n");
        return 2;
      }
    } else if (k == "--oracle-quality")
      oracle_quality = true;
    else if (k == "--comparison-logits" || k == "--comparison-argmax" ||
             k == "--prefill-comparison-logits") {
      if (!comparison_path.empty()) return 2;
      comparison_argmax = k == "--comparison-argmax";
      comparison_prefill = k == "--prefill-comparison-logits";
      comparison_path = next();
      if (comparison_path.empty()) return 2;
    } else if (k == "--comparison-width")
      comparison_width = std::atoi(next().c_str());
    else if (k == "--comparison-single-rows") {
      const auto value = next();
      const auto [end, error] = std::from_chars(
          value.data(), value.data() + value.size(), comparison_single_rows);
      if (error != std::errc{} || end != value.data() + value.size() ||
          comparison_single_rows <= 0)
        return 2;
    } else if (k == "--loop-state-trace") {
      loop_trace_path = next();
      if (loop_trace_path.empty()) {
        std::fprintf(stderr, "--loop-state-trace requires a new output path\n");
        return 2;
      }
    } else if (k == "--loop-target-trace") {
      loop_target_trace_path = next();
      if (loop_target_trace_path.empty()) {
        std::fprintf(stderr, "--loop-target-trace requires a new output path\n");
        return 2;
      }
    } else if (k == "--loop-head-training-trace") {
      loop_head_training_trace_path = next();
      if (loop_head_training_trace_path.empty()) {
        std::fprintf(stderr,
                     "--loop-head-training-trace requires a new output path\n");
        return 2;
      }
    }
    else if (k == "--loop-samples")
      loop_samples = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--dspark")
      dspark = next();
    else if (k == "--depth")
      depth = std::atoi(next().c_str());
    else if (k == "--same")
      same = true;  // identical prompts in all sessions (debug)
    else if (k == "--ctx")
      ctx = static_cast<unsigned>(std::strtoul(next().c_str(), nullptr, 10));
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  const bool loop_trace = !loop_trace_path.empty();
  const bool loop_target_trace = !loop_target_trace_path.empty();
  const bool loop_head_training_trace =
      !loop_head_training_trace_path.empty();
  const int loop_trace_modes = static_cast<int>(loop_trace) +
                               static_cast<int>(loop_target_trace) +
                               static_cast<int>(loop_head_training_trace);
  const int other_experimental_modes = static_cast<int>(staged) +
                                       static_cast<int>(slot_profile) +
                                       static_cast<int>(slot_quality) +
                                       static_cast<int>(slot_kl) +
                                       static_cast<int>(phase_profile);
  if (deferred_cache_check && !deferred_drafter_check) {
    std::fprintf(stderr, "--dspark-deferred-cache-check requires --dspark-deferred-check\n");
    return 2;
  }
  if (deferred_drafter_check &&
      (dspark.empty() || batch_spec_sessions || loop_trace_modes ||
       other_experimental_modes || !comparison_path.empty() ||
       !batches.empty() || !specs.empty() || argmax_only || verify || same ||
       print_prefill_hash)) {
    std::fprintf(stderr,
                 "--dspark-deferred-check requires --dspark and its own benchmark mode\n");
    return 2;
  }
  if (batch_spec_sessions != 0 &&
      (dspark.empty() || loop_trace_modes || other_experimental_modes ||
       !comparison_path.empty() || !batches.empty() || !specs.empty() ||
       argmax_only || verify || same || print_prefill_hash)) {
    std::fprintf(stderr, "--batch-spec-check requires --dspark and its own benchmark mode\n");
    return 2;
  }
  if (loop_trace_modes > 1 || other_experimental_modes > 1 ||
      ((loop_trace || loop_target_trace || loop_head_training_trace) &&
       (other_experimental_modes != 0 || !specs.empty() || loop_samples == 0 ||
        loop_samples > kMaxLoopTraceSamples ||
        ((loop_trace || loop_head_training_trace) && dspark.empty()) ||
        (loop_target_trace && !dspark.empty()))) ||
      (!(loop_trace || loop_target_trace || loop_head_training_trace) && other_experimental_modes != 0 &&
       (!specs.empty() || (!phase_profile && !dspark.empty())))) {
    std::fprintf(stderr, "select only one speculative benchmark mode\n");
    return 2;
  }
  if (slot_profile && std::getenv("GUFO_INKLING2_VERIFY_PROFILE") == nullptr) {
    std::fprintf(stderr, "slot profile requires GUFO_INKLING2_VERIFY_PROFILE\n");
    return 2;
  }
  std::vector<int> lens;
  {
    std::stringstream ss(ctxs);
    std::string t;
    while (std::getline(ss, t, ','))
      lens.push_back(std::atoi(t.c_str()));
  }
  std::string err;
  std::vector<std::int32_t> ids;
  if (!ids_in.empty()) {
    std::ifstream f(ids_in, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string raw = ss.str();
    ids.resize(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), ids.size() * 4);
  } else {
    auto tok = inkling2::text::Tokenizer::CreateFromGguf(model, &err);
    if (!tok) {
      std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
      return 1;
    }
    std::ifstream f(text, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    {
      const std::string input = ss.str();
      const auto e = tok->Encode(input, false);
      ids.assign(e.begin(), e.end());
    }
  }
  std::vector<int> bs;
  {
    std::stringstream ss(batches);
    std::string t;
    while (std::getline(ss, t, ','))
      bs.push_back(std::atoi(t.c_str()));
  }
  const int maxb = bs.empty() ? 1 : *std::max_element(bs.begin(), bs.end());
  if (lens.empty() && (loop_trace || loop_target_trace || loop_head_training_trace)) {
    std::fprintf(stderr, "loop trace requires at least one context length\n");
    return 2;
  }
  if ((loop_trace || loop_target_trace || loop_head_training_trace) && lens.size() != 1) {
    std::fprintf(stderr, "loop trace requires exactly one context length\n");
    return 2;
  }
  if (lens.empty() || decode <= 0) {
    std::fprintf(stderr, "context lengths and positive decode count are required\n");
    return 2;
  }
  if (oracle_quality && oracle_widths.empty()) {
    std::fprintf(stderr, "--oracle-quality requires --oracle-widths\n");
    return 2;
  }
  if (!oracle_widths.empty() &&
      (lens.size() != 1 || lens.front() <= 0 ||
       static_cast<std::size_t>(lens.front()) +
           *std::max_element(oracle_widths.begin(), oracle_widths.end()) +
           kOracleContinuationRows > ctx ||
       decode == std::numeric_limits<int>::max() ||
       !comparison_path.empty() || batch_spec_sessions ||
       loop_trace_modes || other_experimental_modes || !batches.empty() ||
       !specs.empty() || deferred_drafter_check || argmax_only || verify ||
       same || print_prefill_hash)) {
    std::fprintf(stderr, "oracle replay needs one context with room for the "
                         "widest candidate and continuation, and its own mode\n");
    return 2;
  }
  if (deferred_drafter_check &&
      (lens.size() != 1 || lens.front() <= 0 ||
       decode % Engine::kStandardVerifyRows != 0 ||
       static_cast<std::size_t>(lens.front()) + decode +
           kDeferredCheckContinuation > ctx)) {
    std::fprintf(stderr, "deferred-check requires one context and --decode divisible by %zu "
                         "with %zu more positions within --ctx\n",
                 Engine::kStandardVerifyRows, kDeferredCheckContinuation);
    return 2;
  }
  if (comparison_single_rows > 0 &&
      (comparison_path.empty() || comparison_argmax || comparison_prefill ||
       comparison_width < 2 || comparison_single_rows >= decode ||
       (decode - comparison_single_rows) / comparison_width < 2)) {
    std::fprintf(stderr, "single rows require a logit comparison with a batch before and after them\n");
    return 2;
  }
  if (!comparison_path.empty() &&
      (lens.size() != 1 || lens.front() <= 0 ||
       (comparison_width != 1 &&
        (comparison_argmax ||
         ((comparison_width < 2 || comparison_width > 8) &&
          comparison_width != 16 &&
          comparison_width != Engine::kStandardVerifyRows &&
          comparison_width != Engine::kMaxVerifyRows))) ||
       (decode - comparison_single_rows) % comparison_width != 0 ||
       (comparison_prefill && comparison_width != 1) ||
       static_cast<std::size_t>(lens.front()) + decode +
           (comparison_prefill ? 32 : comparison_argmax ? 3 : 0) > ctx ||
       argmax_only || loop_trace_modes || other_experimental_modes ||
       !bs.empty() || !specs.empty() || !dspark.empty())) {
    std::fprintf(stderr, "comparison needs one context and a positive row "
                         "count divisible by width, within context capacity\n");
    return 2;
  }
  std::size_t need = static_cast<std::size_t>(
                         *std::max_element(lens.begin(), lens.end())) +
                     static_cast<std::size_t>(maxb - 1) * 997;
  if (loop_trace)
    need = static_cast<std::size_t>(lens.front()) + loop_samples +
           gufo::models::inkling2::Drafter::kMaxDraft + 1;
  else if (loop_target_trace)
    need = static_cast<std::size_t>(lens.front()) + loop_samples + 1;
  else if (loop_head_training_trace)
    need = static_cast<std::size_t>(lens.front());
  else if (deferred_drafter_check)
    need = static_cast<std::size_t>(lens.front()) + decode;
  else if (!comparison_path.empty())
    need = static_cast<std::size_t>(lens.front()) + decode +
           (comparison_argmax ? 3 : 0);
  if (ids.size() < need) {
    std::fprintf(stderr, "only %zu tokens\n", ids.size());
    return 1;
  }
  gufo::core::GgufOpenOptions open;
  open.allow_unsized_tensors = true;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::core::GgufReader::OpenFile(model, &err, open);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  auto engine = gufo::models::inkling2::Engine::Create(reader, ctx, &err);
  if (!engine) {
    std::fprintf(stderr, "engine: %s\n", err.c_str());
    return 1;
  }
  if (!dspark.empty() && !engine->AttachDrafter(dspark, &err)) {
    std::fprintf(stderr, "dspark: %s\n", err.c_str());
    return 1;
  }
  if (deferred_drafter_check)
    return RunDeferredDrafterCheck(*engine, ids, lens.front(), decode,
                                  deferred_cache_check) ? 0 : 1;
  if (!oracle_widths.empty()) {
    if (engine->has_loop_head()) {
      std::fprintf(stderr, "oracle replay does not restore LoopHead features\n");
      return 2;
    }
    return RunOracleSweep(*engine, std::span(ids).first(lens.front()),
                          oracle_widths, decode, oracle_quality) ? 0 : 1;
  }
  if (loop_trace) {
    const int length = lens.front();
    if (length <= 0 || static_cast<unsigned>(length) >= ctx ||
        static_cast<std::size_t>(length) + loop_samples >= engine->max_context()) {
      std::fprintf(stderr,
                   "loop state trace context exceeds engine capacity; "
                   "increase --ctx or reduce the trace bounds\n");
      return 2;
    }
    return RunLoopStateTrace(*engine, ids, static_cast<std::size_t>(length),
                             loop_samples, loop_trace_path)
               ? 0
               : 1;
  }
  if (loop_target_trace) {
    const int length = lens.front();
    if (length <= 0 || static_cast<unsigned>(length) >= ctx ||
        static_cast<std::size_t>(length) + loop_samples >= engine->max_context()) {
      std::fprintf(stderr,
                   "loop target trace context exceeds engine capacity; "
                   "increase --ctx or reduce the trace bounds\n");
      return 2;
    }
    return RunLoopTargetTrace(*engine, ids, static_cast<std::size_t>(length),
                              loop_samples, loop_target_trace_path)
               ? 0
               : 1;
  }
  if (loop_head_training_trace) {
    const int length = lens.front();
    if (length <= 0 || static_cast<unsigned>(length) >= ctx ||
        static_cast<std::size_t>(length) + loop_samples * 7 >=
            engine->max_context()) {
      std::fprintf(stderr,
                   "loop-head training trace exceeds engine context; "
                   "increase --ctx or reduce --loop-samples\n");
      return 2;
    }
    const char* trace_option = std::getenv("GUFO_INKLING2_LOOP_HEAD_TRACE");
    if (trace_option == nullptr || std::string_view(trace_option) != "1") {
      std::fprintf(stderr,
                   "loop-head training trace requires "
                   "GUFO_INKLING2_LOOP_HEAD_TRACE=1\n");
      return 2;
    }
    return RunLoopHeadTrainingTrace(
               *engine, ids, static_cast<std::size_t>(length), loop_samples,
               loop_head_training_trace_path,
               gufo::core::GgufIdentityHex(*reader))
               ? 0
               : 1;
  }
  const std::size_t V = engine->config().n_vocab_text;
  if (comparison_argmax)
    return RunArgmaxComparison(*engine, ids, lens.front(), decode,
                               comparison_path) ? 0 : 1;
  if (!comparison_path.empty()) {
    std::unique_ptr<inkling2::text::Tokenizer> body_tokenizer;
    if (engine->mxfp8_body_kv_enabled()) {
      body_tokenizer = inkling2::text::Tokenizer::CreateFromGguf(*reader, &err);
      if (!body_tokenizer) {
        std::fprintf(stderr, "body comparison tokenizer: %s\n", err.c_str());
        return 1;
      }
    }
    return RunLogitComparison(*engine, ids, lens.front(), decode,
                              comparison_width, comparison_single_rows, comparison_path,
                              comparison_prefill, body_tokenizer.get()) ? 0 : 1;
  }
  if (batch_spec_sessions != 0) {
    for (const int length : lens) {
      if (length <= 1 ||
          !RunBatchSpecCheck(*engine, std::span(ids).first(static_cast<std::size_t>(length)),
                             batch_spec_sessions, decode))
        return 1;
    }
    return 0;
  }
  if (staged || slot_profile || slot_quality || slot_kl || phase_profile) {
    for (const int length : lens) {
      const unsigned required_tail = phase_profile ? 1024 : 4 * Engine::kMaxVerifyRows;
      if (length <= 0 || static_cast<unsigned>(length) >= ctx ||
          ctx - static_cast<unsigned>(length) < required_tail) {
        std::fprintf(stderr, "staged spec requires %u tokens of context headroom\n",
                     required_tail);
        return 1;
      }
      const auto prompt = std::span(ids).first(static_cast<std::size_t>(length));
      const bool passed = phase_profile ? RunVerificationPhases(*engine, prompt)
                          : slot_profile || slot_quality || slot_kl
                              ? RunSlotProfile(*engine, prompt, slot_quality,
                                               slot_kl)
                              : RunStagedSpec(*engine, prompt);
      if (!passed)
        return 1;
    }
    return 0;
  }
  auto session = engine->NewSession();
  // ---- DSpark greedy speculative decoding vs plain greedy decoding ----
  if (!dspark.empty()) {
    auto amax = [](std::span<const float> l) {
      return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) -
                                       l.begin());
    };
    for (int C : lens) {
      const std::span<const std::int32_t> prompt(ids.data(),
                                                 static_cast<std::size_t>(C));
      auto ref = engine->NewSession();
      engine->Forward(*ref, prompt);
      std::vector<std::int32_t> want{amax(ref->logits())};
      const auto r0 = std::chrono::steady_clock::now();
      while (static_cast<int>(want.size()) < decode + 8) {
        engine->Decode(*ref, want.back());
        want.push_back(amax(ref->logits()));
      }
      const double ar =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - r0)
              .count() /
          (decode + 7);
      auto sp = engine->NewSession();
      engine->Forward(*sp, prompt);
      std::vector<std::int32_t> got{amax(sp->logits())};
      std::span<const float> out;
      long drafted = 0, accepted = 0, cycles = 0;
      // calibration: [bin of the draft probability] -> (seen, accepted), for
      // drafts whose predecessors were all accepted
      long cal[10][2] = {};
      double t_prop = 0, t_ver = 0, t_com = 0;
      using SC = std::chrono::steady_clock;
      auto ms = [](SC::time_point a, SC::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      const auto s0 = std::chrono::steady_clock::now();
      while (static_cast<int>(got.size()) < decode) {
        const std::int32_t anchor = got.back();
        std::int32_t d[8] = {};
        float conf[8] = {};
        int n = 0;
        const auto c0 = SC::now();
        if (engine->DraftReady(*sp)) {
          n = std::min<int>(depth,
                            static_cast<int>(engine->VerifyRows(*sp)) - 1);
          if (n > 0)
            n = engine->Propose(*sp, anchor, n, d, conf);
        }
        const auto c1 = SC::now();
        std::vector<std::int32_t> rows{anchor};
        rows.insert(rows.end(), d, d + n);
        engine->Verify(*sp, rows, &out);
        const auto c2 = SC::now();
        int j = 0;
        while (j < n &&
               amax(std::span<const float>(out.data() + j * V, V)) == d[j])
          ++j;
        for (int i = 0; i < j; ++i)
          got.push_back(d[i]);
        for (int i = 0; i <= j && i < n; ++i) {
          const int b = std::clamp(static_cast<int>(conf[i] * 10), 0, 9);
          ++cal[b][0];
          cal[b][1] += i < j;
        }
        got.push_back(amax(std::span<const float>(out.data() + j * V, V)));
        engine->CommitVerify(*sp, static_cast<std::size_t>(j + 1), out);
        const auto c3 = SC::now();
        t_prop += ms(c0, c1);
        t_ver += ms(c1, c2);
        t_com += ms(c2, c3);
        drafted += n;
        accepted += j;
        ++cycles;
      }
      const double st =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - s0)
              .count();
      int same = 0;
      while (same < static_cast<int>(got.size()) &&
             same < static_cast<int>(want.size()) && got[same] == want[same])
        ++same;
      std::printf(
          "dspark ctx %6d depth %d  tokens %zu identical-prefix %d  accepted "
          "%ld/%ld (%.1f%%), %.2f tokens/cycle  %.2f tok/s (AR %.2f)\n",
          C, depth, got.size(), same, accepted, drafted,
          drafted ? 100.0 * accepted / drafted : 0.0,
          static_cast<double>(got.size() - 1) / cycles, (got.size() - 1) / st,
          1.0 / ar);
      std::printf(
          "  per cycle: propose %.2f ms, verify %.2f ms, commit %.2f ms\n",
          t_prop / cycles, t_ver / cycles, t_com / cycles);
      std::printf("  calibration (draft p -> accepted):");
      for (int b = 0; b < 10; ++b)
        if (cal[b][0])
          std::printf(" %.1f:%ld/%ld", b / 10.0, cal[b][1], cal[b][0]);
      std::printf("\n");
      std::fflush(stdout);
    }
    return 0;
  }
  for (int C : (batches.empty() || !verify) ? lens : std::vector<int>{}) {
    engine->Reset(*session);
    const auto t0 = std::chrono::steady_clock::now();
    engine->Forward(*session, std::span<const std::int32_t>(
                                  ids.data(), static_cast<std::size_t>(C)));
    const auto t1 = std::chrono::steady_clock::now();
    if (print_prefill_hash) {
      const auto& logits = session->logits();
      gufo::crypto::Sha256Hasher hasher;
      hasher.Update(std::span(
          reinterpret_cast<const std::uint8_t*>(logits.data()),
          logits.size() * sizeof(float)));
      const auto hash = hasher.Finish();
      std::printf("prefill-logits ctx=%d sha256=", C);
      for (const auto byte : hash)
        std::printf("%02x", static_cast<unsigned>(byte));
      std::printf("\n");
    }
    const double pf = std::chrono::duration<double>(t1 - t0).count();
    std::int32_t next = static_cast<std::int32_t>(
        std::max_element(session->logits().begin(), session->logits().end()) -
        session->logits().begin());
    // warm-up decode steps (graph capture etc.), then timed
    const auto step = [&] {
      if (argmax_only)
        return engine->StepArgmaxOnly(*session, next);
      engine->Decode(*session, next);
      return static_cast<std::int32_t>(
          std::max_element(session->logits().begin(), session->logits().end()) -
          session->logits().begin());
    };
    for (int i = 0; i < 3; ++i) {
      next = step();
    }
    std::vector<std::int32_t> selected(static_cast<std::size_t>(decode));
    const auto t2 = std::chrono::steady_clock::now();
    for (auto& token : selected)
      token = next = step();
    const auto t3 = std::chrono::steady_clock::now();
    const double dc = std::chrono::duration<double>(t3 - t2).count();
    std::printf(
        "ctx %6d  prefill %8.1f tok/s (%.2f s)   decode %6.2f tok/s (%.2f "
        "ms/tok)  [V=%zu]\n",
        C, C / pf, pf, decode / dc, dc * 1000 / decode, V);
    if (argmax_only) {
      std::printf("argmax-tokens ctx=%d", C);
      for (const auto token : selected) std::printf(" %d", token);
      std::printf("\n");
    }
    std::fflush(stdout);
  }
  // ---- speculative verification ----
  if (!specs.empty()) {
    std::vector<int> rs;
    {
      std::stringstream ss(specs);
      std::string t;
      while (std::getline(ss, t, ','))
        rs.push_back(std::atoi(t.c_str()));
    }
    auto amax = [](std::span<const float> l) {
      return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) -
                                       l.begin());
    };
    for (int C : lens) {
      auto ref = engine->NewSession();
      const std::span<const std::int32_t> prompt(ids.data(),
                                                 static_cast<std::size_t>(C));
      engine->Forward(*ref, prompt);
      std::vector<std::int32_t> toks;
      std::vector<std::vector<float>> lg;
      toks.push_back(amax(ref->logits()));
      const auto r0 = std::chrono::steady_clock::now();
      for (int i = 0; i < decode + 64; ++i) {
        engine->Decode(*ref, toks.back());
        lg.push_back(ref->logits());
        toks.push_back(amax(ref->logits()));
      }
      const double ar =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - r0)
              .count() /
          (decode + 64);
      for (int R : rs) {
        auto sp = engine->NewSession();
        engine->Forward(*sp, prompt);
        std::uint32_t rng = 12345u + static_cast<std::uint32_t>(R);
        long rows = 0, bad = 0, steps = 0;
        double vt = 0;
        std::span<const float> out;
        int i = 0;
        while (i < decode) {
          const int n =
              std::min<int>(R, static_cast<int>(engine->VerifyRows(*sp)));
          std::vector<std::int32_t> t(toks.begin() + i, toks.begin() + i + n);
          rng = rng * 1664525u + 1013904223u;
          // the first wrong draft (n: none)
          const int wrong = n > 1 ? 1 + static_cast<int>((rng >> 8) % n) : n;
          if (wrong < n)
            t[wrong] = (t[wrong] + 1) % static_cast<std::int32_t>(V);
          const auto v0 = std::chrono::steady_clock::now();
          engine->Verify(*sp, t, &out);
          vt += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              v0)
                    .count();
          ++steps;
          const int keep = wrong;
          for (int j = 0; j < keep; ++j) {
            ++rows;
            if (std::memcmp(out.data() + static_cast<std::size_t>(j) * V,
                            lg[i + j].data(), V * 4) != 0)
              ++bad;
          }
          engine->CommitVerify(*sp, static_cast<std::size_t>(keep), out);
          i += keep;
        }
        // one more plain decode after the last commit must match too
        engine->Decode(*sp, toks[i]);
        ++rows;
        if (std::memcmp(sp->logits().data(), lg[i].data(), V * 4) != 0)
          ++bad;
        // the same steps without copying the rows (device argmax only)
        double vt2 = 0;
        {
          auto s2 = engine->NewSession();
          engine->Forward(*s2, prompt);
          std::int32_t am[64];
          for (int k = 0; k < 16; ++k) {
            const int n2 =
                std::min<int>(R, static_cast<int>(engine->VerifyRows(*s2)));
            std::vector<std::int32_t> t2(toks.begin() + k,
                                         toks.begin() + k + n2);
            const auto w0 = std::chrono::steady_clock::now();
            engine->Verify(*s2, t2, nullptr, am);
            vt2 += std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - w0)
                       .count();
            engine->CommitVerify(*s2, 1, {});
          }
          vt2 /= 16;
        }
        std::printf(
            "spec R=%d ctx %6d  rows %ld mismatched %ld  verify %.2f ms/step "
            "(argmax only %.2f ms, decode %.2f ms)\n",
            R, C, rows, bad, vt * 1000 / steps, vt2 * 1000, ar * 1000);
        std::fflush(stdout);
      }
    }
    return 0;
  }
  // ---- batched decode ----
  using gufo::models::inkling2::Session;
  auto argmax = [](const std::vector<float>& l) {
    return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) -
                                     l.begin());
  };
  for (int B : bs) {
    for (int C : lens) {
      std::vector<std::unique_ptr<Session>> a,
          r;  // batched, reference (verify)
      std::vector<std::int32_t> nxt(B), nref(B);
      for (int b = 0; b < B; ++b) {
        a.push_back(engine->NewSession());
        const std::span<const std::int32_t> prompt(
            ids.data() + (same ? 0 : b * 997), static_cast<std::size_t>(C));
        engine->Forward(*a[b], prompt);
        nxt[b] = argmax(a[b]->logits());
        if (verify) {
          r.push_back(engine->NewSession());
          engine->Forward(*r[b], prompt);
          nref[b] = argmax(r[b]->logits());
        }
      }
      std::vector<Session*> sp;
      for (auto& x : a)
        sp.push_back(x.get());
      auto step = [&]() {
        engine->DecodeBatch(sp, nxt);
        for (int b = 0; b < B; ++b)
          nxt[b] = argmax(a[b]->logits());
      };
      double maxdiff = 0;
      long agree = 0, total = 0;
      for (int i = 0; i < 3; ++i)
        step();
      if (verify) {
        // reference: same tokens fed one session at a time; the batched
        // sessions are ahead by 3 steps, so replay
        for (int i = 0; i < 3; ++i)
          for (int b = 0; b < B; ++b) {
            engine->Decode(*r[b], nref[b]);
            nref[b] = argmax(r[b]->logits());
          }
      }
      const auto t2 = std::chrono::steady_clock::now();
      for (int i = 0; i < decode; ++i) {
        step();
        if (verify) {
          for (int b = 0; b < B; ++b) {
            engine->Decode(*r[b], nref[b]);
            nref[b] = argmax(r[b]->logits());
            const auto& x = a[b]->logits();
            const auto& y = r[b]->logits();
            for (std::size_t v = 0; v < x.size(); ++v)
              maxdiff = std::max(maxdiff, (double)std::abs(x[v] - y[v]));
            agree += nxt[b] == nref[b];
            ++total;
          }
        }
      }
      const auto t3 = std::chrono::steady_clock::now();
      const double dc = std::chrono::duration<double>(t3 - t2).count();
      if (verify) {
        std::printf(
            "batch %d ctx %6d  verify: max |dlogit| %.3e, argmax agree "
            "%ld/%ld\n",
            B, C, maxdiff, agree, total);
      } else {
        std::printf(
            "batch %d ctx %6d  aggregate %7.2f tok/s (%.2f ms/step)  per "
            "session %6.2f tok/s\n",
            B, C, B * decode / dc, dc * 1000 / decode, decode / dc);
      }
      std::fflush(stdout);
    }
  }
  return 0;
}
