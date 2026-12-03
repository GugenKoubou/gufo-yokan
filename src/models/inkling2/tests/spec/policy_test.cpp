// DSpark width policy (host only): a verification step that something else
// stalled must not stop drafting for the rest of the server's life.
//
// The policy drafts a token only while verifying it (a 2-row step) beats a
// plain step, and only a 2-row step re-measures Verify(2). Before the fix one
// slow 2-row sample (400 ms and more) lifted that estimate past what one draft
// can pay at any acceptance, and it never came back (PR #1340 report).
#include <cstdio>

#include "src/models/inkling2/copy_verify_policy.hpp"
#include "src/models/inkling2/dspark_policy.hpp"
#include "src/models/inkling2/moe_prefill_dispatch.hpp"
#include "src/models/inkling2/prefill_pass_layout.hpp"
#include "src/models/inkling2/prefill_far_kv_policy.hpp"
#include "src/models/inkling2/prefill_far_v_policy.hpp"
#include "src/models/inkling2/sparse_kv_policy.hpp"

namespace {
using namespace gufo::models::inkling2;

constexpr bool CheckPrefillMoeExpertCoverage() {
  using namespace gufo::models::inkling2::fast;
  for (int rows = 0; rows <= 4096; ++rows) {
    const auto jobs = SplitPrefillMoeExpertRows(rows);
    const int wide_capacity = jobs.wide * kMoePrefillWideRows;
    const int wide_live = wide_capacity < rows ? wide_capacity : rows;
    const int tail_live = rows - wide_live;
    if ((jobs.short_tail != 0) != (tail_live != 0) ||
        tail_live > kMoePrefillTailRows ||
        jobs.wide * (kMoePrefillTailRows + 1) > wide_live ||
        (jobs.wide > 0 && wide_capacity - wide_live >= kMoePrefillWideRows))
      return false;
  }
  return true;
}
static_assert(CheckPrefillMoeExpertCoverage());
static_assert(fast::SplitPrefillMoeExpertRows(32).short_tail == 1);
static_assert(fast::SplitPrefillMoeExpertRows(33).wide == 1);
static_assert(fast::SplitPrefillMoeExpertRows(128).short_tail == 0);
static_assert(fast::SplitPrefillMoeExpertRows(129).short_tail == 1);

constexpr int kPromptRows = 131072;
constexpr auto kRebalancedPass = PrefillPassLayout::Plan(0, kPromptRows + 1, 4096, true);
static_assert(kRebalancedPass.ChunkCount() == 33);
static_assert(kRebalancedPass.ChunkEnd(31 * 4096) == 31 * 4096 + 3584);
static_assert(kRebalancedPass.ChunkEnd(kRebalancedPass.tail_start - 1) ==
              kRebalancedPass.tail_start);
static_assert(kRebalancedPass.ChunkEnd(kRebalancedPass.tail_start) == kPromptRows + 1);
static_assert(PrefillPassLayout::Plan(0, 4097, 4096, true).ChunkEnd(0) == 4096);
static_assert(PrefillPassLayout::Plan(32768, 4097, 4096, true).ChunkEnd(0) == 3584);
constexpr int kSparseBlockRows = 256;
constexpr int kSparseRetainedRows = 1024;
constexpr int kSparseBudgetBlocks = 32768 / kSparseBlockRows;
constexpr SparseKvMandatoryRanges kFullInput{{{0, kPromptRows}, {}}};
constexpr SparseKvMandatoryRanges kAnnotatedInput{{{32768, 33792}, {65536, 67584}}};
constexpr SparseKvMandatoryRanges kFutureInput{{{kPromptRows + 1, kPromptRows + 2}, {}}};
static_assert(!PlanSparseKvMandatory({}, kPromptRows, kSparseBlockRows,
                                     kSparseRetainedRows).Fits(kSparseBudgetBlocks));
static_assert(!PlanSparseKvMandatory(kFullInput, kPromptRows, kSparseBlockRows,
                                     kSparseRetainedRows).Fits(kSparseBudgetBlocks));
static_assert(!PlanSparseKvMandatory(kFutureInput, kPromptRows, kSparseBlockRows,
                                     kSparseRetainedRows).Fits(kSparseBudgetBlocks));
static_assert(PlanSparseKvMandatory(kAnnotatedInput, kPromptRows, kSparseBlockRows,
                                    kSparseRetainedRows).Fits(kSparseBudgetBlocks));
static_assert(CanUseSparseTextAr(0, true, true));
static_assert(!CanUseSparseTextAr(1, true, true));
static_assert(!CanUseSparseTextAr(0, false, true));
static_assert(!CanUseSparseTextAr(0, true, false));
constexpr bool CheckIndependentSparseTiming() {
  SparseTextArTiming timing;
  timing.Observe(0.0);
  if (timing.steps != 0 || timing.milliseconds != 0.0)
    return false;
  timing.Observe(240.0);
  if (timing.steps != 1 || timing.milliseconds != 0.0)
    return false;
  timing.Observe(24.0);
  timing.Observe(240.0);
  if (timing.steps != 3 || timing.milliseconds != 27.0)
    return false;
  timing.ResetBand();
  timing.Observe(240.0);
  timing.Observe(30.0);
  return timing.steps == 5 && timing.milliseconds == 30.0;
}
static_assert(CheckIndependentSparseTiming());

constexpr bool CheckPrefillFarKvCausality() {
  using namespace gufo::models::inkling2::fast;
  constexpr int budget = 16384 / kSparseKvBlock;
  for (int offset = 0; offset < kSparseKvBlock; ++offset) {
    const int start = kPromptRows + offset;
    for (int first = start; first < start + 4096; first += kPrefillFarKvQueryRows) {
      const int last = first + kPrefillFarKvQueryRows - 1;
      const auto plan = PlanPrefillFarKvSelection({start, first, last}, budget);
      const int omitted_end = plan.candidate_blocks * kSparseKvBlock;
      if (plan.selected_blocks < kSparseKvPinnedWindowRows / kSparseKvBlock ||
          omitted_end > start ||
          first - omitted_end + 1 < kSparseKvPinnedWindowRows ||
          plan.selected_blocks + (last / kSparseKvBlock + 1 - plan.candidate_blocks) != budget)
        return false;
    }
  }
  return true;
}
static_assert(CheckPrefillFarKvCausality());
static_assert(fast::PlanPrefillFarKvSelection({16, 16, 37}, 64).selected_blocks == 0);
static_assert(fast::PlanPrefillFarKvSelection({16384, 16384, 16511}, 64).selected_blocks == 0);
static_assert(fast::PrefillFarKvBudgetForCandidate(128, 256, 0) == 64);
static_assert(fast::PrefillFarKvBudgetForCandidate(64, 256, 0) == 64);
static_assert(fast::PrefillFarKvBudgetForCandidate(256, 256, 2) == 256);
static_assert(fast::PrefillFarKvBudgetForCandidate(128, 128, 2) == 128);
static_assert(fast::FitsPrefillOmittedMass(0.05f, 0.05f));
static_assert(!fast::FitsPrefillOmittedMass(0.06f, 0.05f));
static_assert(fast::PrefillFarKvBlockId(fast::EncodePrefillFarKvBlock(132, 0x80)) == 132);
static_assert(fast::PrefillFarKvSubgroupUses(fast::EncodePrefillFarKvBlock(132, 0x80), 7));
static_assert(!fast::PrefillFarKvSubgroupUses(fast::EncodePrefillFarKvBlock(132, 0x80), 0));
static_assert(fast::PrefillFarKvSubgroupUses(132, 0));
static_assert(fast::CanOmitPrefillVContribution(0.03125f, 4.f, 0.0078125f));
static_assert(!fast::CanOmitPrefillVContribution(0.04f, 4.f, 0.0078125f));
static_assert(!fast::CanOmitPrefillVContribution(0.f, 0.f, 0.0078125f));
static_assert(!fast::CanOmitPrefillVContribution(
    0.f, std::numeric_limits<float>::infinity(), 0.0078125f));
static_assert(!fast::CanOmitPrefillVContribution(0.f, 4.f, 0.f));

static_assert(LimitEditCopyAtSeam(20, 24, 63) == 4);
static_assert(LimitEditCopyAtSeam(20, 24, 2) == 2);
static_assert(LimitEditCopyAtSeam(24, 24, 63) == 63);
static_assert(LimitEditCopyAtSeam(25, 24, 63) == 63);

bool DraftsOne(const DsparkCalibration& cal, const DsparkCosts& costs,
               float p) {
  return ChooseDsparkWidth(&p, 1, cal, costs) == 1;
}

// Cycles at the top confidence bin with the true costs (2-row 26.2 ms, plain
// 20.2 ms scaled by `depth`) after one slow 2-row sample; returns how many
// drafted.
int TwoRowSteps(double slow_ms, double depth, int cycles) {
  DsparkCalibration cal;
  DsparkCosts costs;
  costs.ObserveVerify(2, slow_ms);
  int drafted = 0;
  for (int i = 0; i < cycles; ++i) {
    if (DraftsOne(cal, costs, 0.95f)) {
      costs.ObserveVerify(2, 26.2 * depth);
      ++drafted;
    } else {
      costs.ObserveVerify(1, 20.2 * depth);
    }
  }
  return drafted;
}
}  // namespace

int main() {
  int failures = 0;
  {
    DiscardedDraftBudget budget;
    budget.Observe(0, 4.0, 20.0);
    budget.Observe(0, 4.0, 20.0);
    budget.Observe(1, 4.0, 20.0);
    if (budget.Cap(7) != 7) ++failures;
    for (int i = 0; i < 3; ++i)
      budget.Observe(0, 4.0, 20.0);
    if (budget.Cap(0) != 0 || budget.Cap(7) != 2 ||
        budget.Cap(7) != 2 || budget.Cap(7) != 7) ++failures;
  }
  {
    PhaseDraftControl phase;
    for (int i = 0; i < 3; ++i)
      phase.ObservePlain(20.0);
    for (int i = 0; i < 3; ++i)
      phase.ObserveProposal(7, 0, 0, 50.0);
    if (phase.Cap(7) != 7) ++failures;
    for (int i = 0; i < 3; ++i)
      phase.ObserveProposal(7, 7, 0, 50.0);
    for (int i = 0; i < 2; ++i) {
      if (phase.Cap(7) != 2) ++failures;
      phase.ObserveProposal(2, 2, 0, 30.0);
    }
    for (int i = 0; i < 3; ++i)
      if (phase.Cap(7) != 0) ++failures;
    if (phase.Cap(7) != 2 || phase.Cap(7) != 7) ++failures;
  }
  {
    constexpr std::int32_t kBodyToken = 7;
    constexpr std::int32_t kBoundaryToken = 19;
    std::array<std::int32_t, kWideAdaptiveCopyVerifyRows - 1> body;
    body.fill(kBodyToken);
    const auto stays_in_text = [](std::int32_t token) {
      return token != kBoundaryToken;
    };
    constexpr auto kDefaultRows = kWideAdaptiveCopyVerifyRows;
    constexpr E4m3TextCopyContext eligible{true, true, true, true, true, kDefaultRows};
    const auto activates = [&](E4m3TextCopyContext context,
                               std::span<const std::int32_t> candidates) {
      return CanUseE4m3TextCopy(context, candidates, stays_in_text);
    };
    if (!activates(eligible, body) ||
        activates(eligible, std::span(body).first(body.size() - 1)) ||
        activates({false, true, true, true, true, kDefaultRows}, body) ||
        activates({true, false, true, true, true, kDefaultRows}, body) ||
        activates({true, true, false, true, true, kDefaultRows}, body) ||
        activates({true, true, true, false, true, kDefaultRows}, body) ||
        activates({true, true, true, true, false, kDefaultRows}, body)) {
      std::fprintf(stderr, "E4M3 should require a wide continuing greedy body copy\n");
      ++failures;
    }
    body.back() = kBoundaryToken;
    if (activates(eligible, body)) {
      std::fprintf(stderr, "E4M3 must not cross the end of a text block\n");
      ++failures;
    }
    body.back() = kBodyToken;
    const auto width24 = std::span(body).first(23);
    const auto width32 = std::span(body).first(31);
    const auto width36 = std::span(body).first(35);
    const auto at_minimum = [&](std::size_t minimum_rows,
                                std::span<const std::int32_t> candidates) {
      auto context = eligible;
      context.minimum_rows = minimum_rows;
      return activates(context, candidates);
    };
    if (!at_minimum(24, width24) || at_minimum(24, width24.first(22)) ||
        at_minimum(36, width32) || !at_minimum(36, width36) ||
        at_minimum(0, body)) {
      std::fprintf(stderr, "configurable E4M3 width must count the anchor\n");
      ++failures;
    }
    if (!CanUseBodyInt8Qk(true, std::span(body).first(8), stays_in_text) ||
        CanUseBodyInt8Qk(true, std::span(body).first(9), stays_in_text) ||
        CanUseBodyInt8Qk(false, std::span(body).first(1), stays_in_text) ||
        CanUseBodyInt8Qk(true, std::span(body).first(0), stays_in_text)) {
      std::fprintf(stderr, "combined INT8 QK must stay in narrow text blocks\n");
      ++failures;
    }
    if (!CanUseApproximateBody(true, body, stays_in_text) ||
        CanUseApproximateBody(false, body, stays_in_text) ||
        CanUseApproximateBody(true, std::span(body).first(0), stays_in_text)) {
      std::fprintf(stderr, "body-only KV must require a committed text phase and eligible rows\n");
      ++failures;
    }
    body[7] = kBoundaryToken;
    const bool accepts_boundary =
        CanUseBodyInt8Qk(true, std::span(body).first(8), stays_in_text);
    if (CanUseApproximateBody(true, body, stays_in_text)) {
      std::fprintf(stderr, "body-only KV must use FP16 for a block containing a boundary\n");
      ++failures;
    }
    body.front() = kBoundaryToken;
    if (accepts_boundary ||
        CanUseBodyInt8Qk(true, std::span(body).first(1), stays_in_text)) {
      std::fprintf(stderr, "combined INT8 QK must check the anchor and all drafts\n");
      ++failures;
    }
  }
  {
    bool invalid_rejected = false;
    try {
      (void)ParseDsparkDraftCap("3");
    } catch (const std::invalid_argument&) {
      invalid_rejected = true;
    }
    if (!invalid_rejected || ParseDsparkDraftCap("off").has_value() ||
        ParseDsparkDraftCap("0") != 0 || ParseDsparkDraftCap("7") != 7) {
      std::fprintf(stderr, "fixed DSpark caps must distinguish off from zero\n");
      ++failures;
    }
  }
  {
    DsparkJointControl control;
    const DsparkCosts costs;
    DecodeVerifyFeedback feedback;
    for (int i = 0; i < 8; ++i) {
      control.Observe(1, 0, 60);
      control.ObserveProposal(1, 1, 1, 60);
    }
    const DsparkJointControl::CostWidthInputs input{7, costs, 20, feedback};
    unsigned probes = 0;
    for (int i = 0; i < 64; ++i)
      probes += control.ChooseCostWidth(input) > 0;
    if (probes != 4 || control.seen[0] != 8 || control.seen[1] != 0) {
      std::fprintf(stderr, "unprofitable DSpark widths should be sampled only on probes\n");
      ++failures;
    }
    DsparkJointControl full;
    for (int i = 0; i < 8; ++i) {
      full.Observe(7, 7, 70);
      full.ObserveProposal(7, 7, 8, 70);
      full.ObserveProposal(1, 1, 2, 50);
      full.ObserveProposal(2, 2, 3, 100);
      full.ObserveProposal(4, 4, 5, 100);
    }
    if (full.ChooseCostWidth(input) != 7 ||
        full.ChooseCostWidth({3, costs, 20, feedback}) > 3 ||
        full.ChooseCostWidth({0, costs, 20, feedback}) != 0) {
      std::fprintf(stderr, "profitable DSpark widths must respect the physical cap\n");
      ++failures;
    }
    // 他の上限での採択数から上限2の確定数を過大評価しない。
    DsparkJointControl capped;
    for (int i = 0; i < 24; ++i)
      capped.Observe(7, 7, 50);
    for (int i = 0; i < 4; ++i) {
      capped.ObserveProposal(1, 1, 1, 40);
      capped.ObserveProposal(2, 1, 1, 36);
    }
    if (capped.ChooseCostWidth({2, costs, 20, feedback}) != 0) {
      std::fprintf(stderr, "a measured cap must use its own confirmed-token rate\n");
      ++failures;
    }
  }
  {
    // 先頭候補が正しくても、幅0に落ちた提案にかかった時間で休止を選べる。
    DsparkJointControl control;
    constexpr int cap = 3;
    for (int i = 0; i < 4; ++i) {
      control.ObserveProposal(cap, 0, 1, 35.0);
      control.ObserveUnverifiedFirst(true);
    }
    if (control.Choose(cap, DsparkCosts{}, 10.0) != cap ||
        control.Choose(cap, DsparkCosts{}, 10.0, true) != 0 ||
        control.seen[0] != 4 || control.seen[1] != 0) {
      std::fprintf(stderr, "discarded draft feedback must record only the observed prefix\n");
      ++failures;
    }
  }
  {
    DecodeVerifyFeedback timing;
    CopyPrefixFeedback copies;
    timing.Visit(131008);
    for (int i = 0; i < 4; ++i) {
      timing.Observe(1, 20.0, 0.0);
      timing.Observe(2, 100.0, 1.0);
      timing.Observe(16, 20.0, 1.0);
      timing.Observe(64, 100.0, 1.0);
      copies.Observe(64, 2);
    }
    const float confidence = 0.95f;
    if (ChooseDsparkWidth(&confidence, 1, DsparkCalibration{}, DsparkCosts{},
                          -1, -1, &timing) != 0 ||
        copies.Choose({64, 2, 0}, timing) != 16 ||
        copies.Choose({64, 33, 0}, timing) != 64) {
      std::fprintf(stderr, "shared verification costs must respect the required edit seam\n");
      ++failures;
    }
    timing.Visit(131071);
    if (copies.Choose({64, 2, 0}, timing) != 16) {
      std::fprintf(stderr, "moving within a depth band must retain measured costs\n");
      ++failures;
    }
    timing.Visit(131072);
    if (copies.Choose({64, 2, 0}, timing) != 64) {
      std::fprintf(stderr, "an unrelated context depth must not reuse measured costs\n");
      ++failures;
    }
  }
  for (double slow : {300.0, 400.0, 650.0, 5000.0}) {
    // one sample moves the estimate by at most 5%: still drafting at once
    DsparkCosts costs;
    costs.ObserveVerify(2, slow);
    const bool now = DraftsOne(DsparkCalibration{}, costs, 0.95f);
    const int steps = TwoRowSteps(slow, 1.0, 10000);
    std::printf("%6.0f ms: Verify(2) %.1f, drafts next %d, 2-row steps %d\n",
                slow, costs.Verify(2), now, steps);
    if (!now || steps < 9000)
      ++failures;
  }
  // A sustained slow phase (e.g. a neighbour's prefill) raises the estimate
  // past paying; once it ends, the stale estimate relaxes and drafting resumes.
  {
    DsparkCalibration cal;
    DsparkCosts costs;
    for (int i = 0; i < 200; ++i)
      costs.ObserveVerify(2, 400);
    const bool stuck = !DraftsOne(cal, costs, 0.95f);
    int drafted = 0;
    for (int i = 0; i < 2000; ++i) {
      if (DraftsOne(cal, costs, 0.95f)) {
        costs.ObserveVerify(2, 26.2);
        ++drafted;
      } else {
        costs.ObserveVerify(1, 20.2);
      }
    }
    std::printf(
        "sustained: stopped drafting %d, 2-row steps after %d, "
        "Verify(2) %.1f\n",
        stuck, drafted, costs.Verify(2));
    if (!stuck || drafted < 1000 || costs.Verify(2) > 30)
      ++failures;
  }
  // A 2-row step that really costs too much keeps losing: relaxation retries
  // it only now and then.
  {
    DsparkCalibration cal;
    DsparkCosts costs;
    int drafted = 0;
    for (int i = 0; i < 20000; ++i) {
      if (DraftsOne(cal, costs, 0.95f)) {
        costs.ObserveVerify(2, 60);
        ++drafted;
      } else {
        costs.ObserveVerify(1, 20.2);
      }
    }
    std::printf("expensive: 2-row steps %d of 20000\n", drafted);
    if (drafted > 2000)
      ++failures;
  }
  // Batched verification up to kMaxRows = 16: an 8-session batch with high
  // draft confidence allocates drafts beyond 8 total rows.
  {
    DsparkCalibration cal;
    const DsparkCosts costs = DsparkCosts::Batched();
    constexpr int kB = 8;
    float p_hi[kB][2];
    const float* pp[kB];
    int n[kB], w[kB];
    const DsparkCalibration* cp[kB];
    for (int i = 0; i < kB; ++i) {
      p_hi[i][0] = 0.95f;
      p_hi[i][1] = 0.95f;
      pp[i] = p_hi[i];
      n[i] = 2;
      cp[i] = &cal;
    }
    ChooseDsparkBatchWidths(kB, pp, n, cp, costs, 3.0, w);
    int total_drafts = 0;
    for (int i = 0; i < kB; ++i)
      total_drafts += w[i];
    std::printf("batch B=8 high-conf: %d drafts (total rows %d)\n",
                total_drafts, kB + total_drafts);
    if (total_drafts == 0 || kB + total_drafts > DsparkCosts::kMaxRows)
      ++failures;
  }
  {
    DsparkPrefixControl policy;
    policy.Observe(7, 2, 7, true, true);
    if (policy.limit != 3 || policy.skip != 0)
      ++failures;
    policy.Observe(3, 3, 7, true, true);
    if (policy.limit != 3)
      ++failures;
    policy.Observe(3, 3, 7, true, true);
    if (policy.limit != 4)
      ++failures;
    policy.Observe(4, 0, 7, true, true);
    policy.Observe(1, 0, 7, true, true);
    if (policy.limit != 1 || policy.skip != 4)
      ++failures;
  }
  {
    DsparkPrefixControl pause_only;
    pause_only.Observe(7, 0, 7, false, true);
    pause_only.Observe(7, 0, 7, false, true);
    DsparkPrefixControl width_only;
    width_only.Observe(7, 0, 7, true, false);
    width_only.Observe(1, 0, 7, true, false);
    if (pause_only.limit != 0 || pause_only.skip != 4 ||
        width_only.limit != 1 || width_only.skip != 0)
      ++failures;
  }
  {
    DsparkJointControl control;
    for (int i = 0; i < 8; ++i)
      control.Observe(7, 0, 90.0);
    if (control.seen[0] != 8 || control.seen[1] != 0)
      ++failures;
    for (unsigned i = 1; i < DsparkJointControl::kProbePeriod; ++i)
      if (control.Choose(7, DsparkCosts{}, 20.0) != 0)
        ++failures;
    if (control.Choose(7, DsparkCosts{}, 20.0) != 1)
      ++failures;
    DsparkJointControl full;
    for (int i = 0; i < 8; ++i)
      full.Observe(7, 7, 60.0);
    if (full.Choose(7, DsparkCosts{}, 20.0) != 7 ||
        full.Choose(7, DsparkCosts{}, 20.0) <= 1)
      ++failures;
  }
  {
    AdaptiveSparseControl sparse;
    for (int i = 0; i < 3; ++i)
      sparse.ObserveDraft(1, 26.0);
    if (sparse.pause_left != 0)
      ++failures;
    for (int i = 0; i < 3; ++i)
      sparse.ObserveDraft(1, 45.0);
    if (sparse.pause_left != 4 || sparse.probe)
      ++failures;
    for (int i = 0; i < 4; ++i)
      sparse.ObserveSparse(27.0);
    if (sparse.pause_left != 0 || !sparse.probe || sparse.sparse_steps != 4)
      ++failures;
    sparse.ObserveDraft(1, 50.0);
    if (sparse.pause_left != 4 || sparse.probe || sparse.probes != 1)
      ++failures;
    sparse.Interrupt(true);
    if (sparse.pause_left != 0 || sparse.probe || sparse.copies != 1 ||
        sparse.sparse_steps != 4)
      ++failures;
    for (int i = 0; i < 3; ++i)
      sparse.ObserveDraft(2, 65.0);
    if (sparse.pause_left != 0)
      ++failures;
    for (int i = 0; i < 3; ++i)
      sparse.ObserveDraft(1, 50.0);
    for (int i = 0; i < 4; ++i)
      sparse.ObserveSparse(27.0);
    sparse.ObserveDraft(2, 43.0);
    if (sparse.pause_left != 0 || sparse.probe || sparse.probes != 2 ||
        sparse.pauses != 3)
      ++failures;
  }
  {
    DsparkLoopAgreement signal;
    if (signal.Estimate(true, 0.5) != 0.5)
      ++failures;
    for (int i = 0; i < 8; ++i) {
      signal.Observe(true, true);
      signal.Observe(false, false);
    }
    if (signal.Estimate(true, 0.5) != 0.75 ||
        signal.Estimate(false, 0.5) != 0.25)
      ++failures;
    if (signal.ShrinkEstimate(true, 0.4) != 0.4 ||
        signal.ShrinkEstimate(false, 0.9) != 0.9 ||
        signal.ShrinkEstimate(false, 0.4) >= 0.4 ||
        signal.ShrinkEstimate(false, 0.1) != 0.1)
      ++failures;
  }
  std::printf("%s\n", failures ? "FAIL" : "ok");
  return failures ? 1 : 0;
}
