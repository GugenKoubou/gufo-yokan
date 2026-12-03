// Fast kernels for the Inkling 2 Mini forward pass: the
// validated lab kernels (ext/lab: GEMV, fused projections, router, SITU MoE,
// split-K attention, WMMA grouped GEMMs) integrated into the engine, plus the
// small fused per-visit ops. MIT. Weight formats with a fast path: Q8_0 (dense,
// experts) and NVFP4 (experts). The engine falls back to the simple kernels of
// kernels.hpp for every other type.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/inkling2/moe_prefill_dispatch.hpp"
#include "src/models/inkling2/prefill_far_kv_policy.hpp"

namespace gufo::models::inkling2::fast {

/// Device table entry of one visit slot of a session (KV cache and conv
/// history). The engine keeps one table on the device that is overwritten from
/// the running session before every decode step, so a captured graph does not
/// depend on the session.
struct SlotEntry {
  void* k;
  void* v;
  float* conv;
  int cap;  // KV rows (position p lives in row p % cap)
  int pad;
};

inline constexpr int kDecodeSlotVisits = 48;
inline constexpr int kMaxSlotGatherSessions = 64;

struct SlotTableCopy {
  const SlotEntry* source;
  int first_row;
  int rows;
};

struct SlotTableGather {
  SlotTableCopy sessions[kMaxSlotGatherSessions];
};

/// セッション別の訪問表を、デコード行ごとの連続した表へ展開する。
void GatherSlotTables(hipStream_t stream, SlotEntry* destination,
                      const SlotTableGather& gather, int session_count);

/// 単独検証で参照する、正本FP16から派生した圧縮または転置済みの履歴。
struct PackedVerifyKv {
  void* key = nullptr;
  void* value = nullptr;
  void* tiled_value = nullptr;
};

inline constexpr int kPackedVerifyKvKeep = 8;
inline constexpr int kVerifyVTileRows = 16;
void PackVerifyKv(hipStream_t s, const SlotEntry* source,
                  const PackedVerifyKv* packed, int first, int end);
enum class DenseKvFormat { kOff, kE4m3Packed, kE4m3Reference, kInt8Key, kE4m3Key, kMxFp8 };
inline constexpr int kDenseMxFp8GroupChannels = 32;
inline constexpr int kDenseMxFp8PayloadBytes = 1024;
inline constexpr int kDenseMxFp8RowBytes = kDenseMxFp8PayloadBytes +
    kDenseMxFp8PayloadBytes / kDenseMxFp8GroupChannels;
inline constexpr int kDenseKvKeepRecent = 1024;
inline constexpr int kDenseInt8KvChannels = 1024;
inline constexpr int kDenseInt8KeyGroupChannels = 64;
// Each row holds signed K bytes followed by two FP32 scales per head.
inline constexpr int kDenseInt8KeyRowBytes = kDenseInt8KvChannels +
    (kDenseInt8KvChannels / kDenseInt8KeyGroupChannels) * sizeof(float);
struct DenseKvVisits {
  int slot[kDecodeSlotVisits];
};
/// 確定済み履歴を量子化し、Kは行順、E4M3のVは16キー単位のチャネル順で格納する。
void PackDenseKv(hipStream_t s, const SlotEntry* source,
                     const PackedVerifyKv* packed, int first, int end,
                     const DenseKvVisits& visits, int count, DenseKvFormat mode,
                     bool adjust_mxfp8_exponent);

enum Fmt : int {
  kFmtQ8 = 0, kFmtNvfp4 = 1, kFmtW3x = 2, kFmtW3xRegister = 3,
  kFmtNvfp4Register = 4,
};

/// 3ビット符号と行末スケールを保持するGPU行形式かを判定する。
inline constexpr bool IsW3xPackedFormat(int fmt) {
  return fmt == kFmtW3x || fmt == kFmtW3xRegister;
}

// ------------------------------------------------------------------ decode
// GEMV family (T = 1)
struct ProjSpec {  // fused Q8_0 GEMV over up to 5 matrices of K = 2304
  const void* w[5];
  int m[5];
  int in[5];  // input vector index (0..ni-1)
  int n;
  // Optional extra matrices of 24..64 rows (F32 / F16 / BF16, ggml types)
  // computed by the first blocks of the same launch from the un-quantised
  // inputs: y[b * tys + r] = W[r] . x[b][tin] (sink and dynamic-tap
  // projections).
  int tn = 0;
  const void* tw[3];
  int ttype[3];
  int trows[3];
  int tin[3];
  float* ty[3];
  int tys[3];
  bool register_reduce = false;  // Keep the MMA butterfly's partial sums in registers.
};
struct ProjectionQuantScratch {
  void* planes;
  float* scales;
};
/// y[yoff_i + r] for matrix i, x = [ni][2304]. Batched: `nb` tokens share
/// one read of the weights; token b reads x + b * ldx and writes y + b * ldy
/// (nb = 1: ldx, ldy unused). avoid_register_spills bounds register lifetimes
/// in the five-token multi-input launch. For aligned width 3 or 5, quant_scratch
/// can reuse each activation's quantization across output blocks. At six or seven
/// rows with aligned multiple inputs, both halves use the same quantization pass.
/// Returns whether a scratch-based path was dispatched.
bool ProjMulti(hipStream_t s, const ProjSpec& p, const float* x, int ni,
               float* y, int nb, int ldx, int ldy, bool avoid_register_spills,
               const ProjectionQuantScratch* quant_scratch);
/// y[r] = (softcap > 0 ? softcap * tanh(. / softcap) : .) of W[r] . x, Q8_0
/// with K 2304 or 3072. Batched: x = [nb][k] contiguous, y = [nb][m].
void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y,
            int m, float softcap, int nb = 1);
// NVFP4 attention output projection, K = 3072 and 1–8 input rows.
void GemvNvfp4Output(hipStream_t stream, const void* packed, const float* input,
                     float* output, int rows, int count);
/// The K = 3072 output projection for widths 3 and 5. Shares the quantization
/// while keeping the same Q8_0 dot product as GemvQ8.
void GemvQ8Narrow(hipStream_t s, const void* w, const float* x, float* y,
                  int m, int nb, const ProjectionQuantScratch& quant_scratch);
/// F32 (or BF16 when `half`) [128][2304] router: logits workspace [nb][128],
/// counter [nb] (zero, self-resetting), ids / wts [nb][8], x [nb][2304].
/// `quantized_gate` may receive one group64 gate/up activation when nb == 1.
void Router(hipStream_t s, const void* w, const float* bias, const float* x,
            float* logit_ws, unsigned* counter, int* ids, float* wts,
            float rscale, int nb = 1, bool half = false, void* quantized_gate = nullptr);
/// Batched: x [nb][2304], ids [nb][8], a [nb * 8][ff]. One block row per
/// (token, slot) pair. For group64 weights, `quantized_input` may point to
/// nb contiguous 2304-channel records produced by MoeQuantGrouped.
void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale,
           const float* x, const int* ids, float* a, int ff, float beta,
           float lb, int nb, bool pruned, const void* quantized_input = nullptr);
/// 下位2枠の重みが閾値以下なら、IDを負にして重みを再正規化する。
/// 落とした枠の部分出力は残差合成前にゼロにする。
struct MoePruneArgs {
  int* ids;
  float* weights;
  float* partial;
  int rows;
};
void PruneMoeExperts(hipStream_t s, const MoePruneArgs& args);
/// Same maths with one block row per (token, expert) pair: yp [nb][8][d]
/// weighted partial outputs that the next ConvResid adds in slot order
/// (ConvResidArgs::nsum = 8). Smaller blocks (one expert's activations to
/// quantise).
/// Wide steps (9 to 64 tokens) through int8 WMMA, with the outputs of
/// ProjMulti / GemvQ8 (k = 2304 or 3072): the inputs are first quantized by
/// QuantRows (`per` inputs a token, token stride ldt floats) into qa
/// (kQaBytesPerVector each) and qs (kQsFloatsPerVector each).
inline constexpr std::size_t kQaBytesPerVector = 2 * 3072 / 32 * 2 * 16;
inline constexpr std::size_t kQsFloatsPerVector = 2 * 3072 / 16;
void QuantRows(hipStream_t s, int k, const float* x, int per, int ldt, int nb,
               void* qa, float* qs);
bool ProjMma(hipStream_t s, const ProjSpec& p, const void* qa, const float* qs,
             int per, float* y, int nb, int ldx, int ldy, const float* x,
             bool pair_tiles, bool parallel_tiles);
void GemvMma(hipStream_t s, int k, const void* w, const void* qa,
             const float* qs, float* y, int m, float softcap, int nb,
             bool register_reduce, float* tile_max);

std::size_t DenseW3Bytes(int rows, int cols);
void PackDenseW3Q8(hipStream_t stream, const void* source, void* destination,
                   int rows, int cols);
void ProjDenseW3(hipStream_t stream, const ProjSpec& spec, const float* x,
                 int ni, float* y, int nb, int ldx, int ldy, unsigned w3_mask,
                 const ProjectionQuantScratch& scratch);
void GemvDenseW3Output(hipStream_t stream, const void* w, const float* x,
                       float* y, int m, int nb,
                       const ProjectionQuantScratch& scratch);
/// Q8 MMAの16語彙ずつの最大値から、各トークンのgreedy IDを確定する。
std::size_t HeadTileMaxFloats(int rows, int vocab);
void HeadTileArgmax(hipStream_t s, const float* tiles, int rows, int vocab,
                    float* ws, int* winners);
/// Pairs of a step grouped by expert (MoeRouteGroup), for MoeGuGrouped /
/// MoeDownGrouped: the same outputs as MoeGu / MoeDownE, each expert's
/// weights read once for all its pairs.
struct MoeGroups {
  int* sorted;  // [pairs]
  int* ue;      // [128] used experts
  int* ub;      // [128] start of each one's pairs in `sorted`
  int* un;      // [128] its pair count
  int* nd;      // [1] used experts
  void* qx;     // the next grouped kernel's quantized inputs (MoeQuantGrouped)
  int* fuse_gate;  // optional device decision, [use fusion, single syncs, batched syncs]
  void* adaptive_qx;  // optional final down input, separate from the gate/up input
  std::uint8_t* dense_fused_pair;  // [pairs] 1 if the router assigns the pair to a fused group
  int* mma_groups = nullptr;  // [1 + mma_slots] compact count followed by group indices
  int mma_slots = 0;          // upper bound from the number of routed pairs
};
// GPU行列経路は、同じ expert に割り当てられた16候補単位で使う。
inline constexpr int kMoeExpertMmaRows = 16;
/// parallel_prefix builds offsets and expert ranks by wave; pair order within
/// an expert is still assigned by the shared atomic scatter.
void MoeRouteGroup(hipStream_t s, const int* ids, int pairs, MoeGroups g,
                   bool pruned, int min_saved_pct, bool scalar_tail,
                   bool parallel_prefix);
void MoeTouchFirst(hipStream_t s, const void* weights, std::size_t expert_bytes,
                   std::size_t prefix_bytes, MoeGroups groups);
/// Quantizes the nv inputs x [nv][k] (k = 2304: the tokens' MoE inputs; 1152:
/// the pairs' activations) of the next grouped kernel into g.qx, once for all
/// the blocks that read them. g.qx holds kMoeQuantBytes per pair.
inline constexpr std::size_t kMoeQuantBytes = 2 * 1152 + 2 * 72 * 4;
void MoeQuantGrouped(hipStream_t s, int fmt, const float* x, int nv, int k,
                     MoeGroups g, const int* pruned_ids);
/// a [pair][ff]: SITU(gate, up) of every pair, inputs from MoeQuantGrouped(k
/// = 2304); `slots` >= used experts. Compact uses one fixed-width dot body.
/// `mask_tail` skips inactive candidates within the compact body.
/// `specialize_tail` dispatches 2- and 3-candidate tails before the dot product.
/// `fuse_quant_mode` writes a quantized down input to the output buffer (ff = 1152)
/// when nonzero. 1 uses one group, 2 batches two groups, 3 uses one wave, 4 selects two groups on-device.
/// `tile_down` uses mode 2 with four-candidate down activation tiles.
/// `expert_dispatch` mixes same-format WMMA tiles with vector tails.
void MoeGuGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                  MoeGroups g, int slots, float* a, int ff, float beta,
                  float lb, bool compact, bool mask_tail, bool specialize_tail,
                  int fuse_quant_mode, bool tile_down,
                  bool expert_dispatch = false);
/// yp [pair][d]: weighted outputs, inputs from MoeQuantGrouped(k = 1152).
/// Compact uses one fixed-width dot body and masks stores for tail rows.
/// `mask_tail` also skips inactive candidates' input loads and dot products.
/// `specialize_tail` dispatches 2- and 3-candidate tails before the dot product.
/// `tile_down` consumes the layout written by the tiled gate/up path.
/// `expert_dispatch` consumes the same GPU routing and row layout as gate/up.
void MoeDownGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                    MoeGroups g, int slots, const float* wts, float* yp, int d,
                    bool compact, bool mask_tail, bool specialize_tail,
                    bool tile_down, bool expert_dispatch = false);
/// For group64 weights on the per-expert path, `quantized_input` may point to
/// nb*8 contiguous 1152-channel records from MoeQuantGrouped in slot order.
void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale,
              const float* a, const int* ids, const float* wts, float* yp,
              int d, int nb, bool pruned, const void* prepared = nullptr,
              bool half_scales = false, const void* quantized_input = nullptr);
/// Validate the input tensor size and return its prepared storage requirement.
std::size_t MoeDownPreparedNvfp4Bytes(std::size_t bytes, bool half_scales);
/// Reorder one expert tensor, optionally materializing its exact scales as FP16.
void MoeDownPrepareNvfp4(hipStream_t s, const void* w, void* prepared,
                         std::size_t bytes, bool half_scales);

// Convert Q8_0 rows to the NVFP4 layout used by decode.
void QuantizeQ8Nvfp4(hipStream_t stream, const void* input, void* output,
                     std::size_t groups);

// ------------------------------------------------------------------ small
// fused ops
/// out = (x conv-history) conv; block != null: blk = cur, cur = conv; else cur
/// = cur + conv.
struct ConvResidArgs {
  const float* x;  // [2304] projection output
  const float* w;  // [2304][4]
  const SlotEntry* slot;
  int slot_stride = 48;
  int conv_off;
  float scale;
  float* cur;
  const float* residual = nullptr;  // null: read the residual from cur
  float* blk;    // may be null
  int nsum = 0;  // > 1: x holds [nb][nsum][2304] partial rows that are added in
                 // slot order first
  // Verification (all nb rows are consecutive positions of one session): row
  // b's history is rows b-3..b-1 of this step (the stored history before
  // row 0), the history is not written, and each row's input goes to
  // cap[(conv_off + c) * kVerifyRows + b] (CommitVerifyConv applies it).
  float* cap = nullptr;
  // With `cap`: each row's index within its session's rows (a step may verify
  // several sessions, each one's rows consecutive); null: all rows one session.
  const int* ri = nullptr;
};
/// Rows of one verification step (Engine::kMaxVerifyRows).
inline constexpr int kVerifyRows = 96;
/// Batched (nb tokens): x, cur, blk are [nb][2304]; token b uses slot[b * 48].
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb = 1);
/// After a verification step: every history of the session's 48 slots
/// becomes the last 3 inputs of (history, the first `keep` of its captured
/// rows, which start at step row `row0`).
/// `cap` is [48][6656][kVerifyRows].
void CommitVerifyConv(hipStream_t s, const SlotEntry* tbl, const float* cap,
                      int keep, int row0 = 0);

struct CommitLogitRow {
  const float* source = nullptr;
  float* destination = nullptr;
  int count = 0;
};

inline constexpr int kMaxCommitConvSessions = 16;
struct CommitConvSlice {
  const SlotEntry* table;
  int keep;
  int first;
};

/// 同じ起動で畳み込み履歴を更新し、確定したロジット行を保存する。
void CommitVerifyConvAndLogits(hipStream_t stream, const float* capture,
                               const CommitConvSlice& conv,
                               const CommitLogitRow& logits);

/// Unconstrained greedy only. Writes {kept rows, next token} to decision and
/// commits the matching prefix's convolution history and last logits row.
void CommitVerifiedGreedyPrefix(hipStream_t stream, const int* tokens,
                               const int* winners, int rows, int* decision,
                               const SlotEntry* table, const float* capture,
                               const CommitLogitRow& logits);

struct CommitConvBatch {
  CommitConvSlice sessions[kMaxCommitConvSessions];
};

/// captureの異なる区間を、各セッションの独立した畳み込み履歴へ反映する。
void CommitVerifyConvBatch(hipStream_t stream, const float* capture,
                           const CommitConvBatch& batch, int session_count);
/// out[r] = the first maximum of the finite values of row r of x [rows][n]
/// (ws: rows * 64 * 2 floats).
void RowsArgmax(hipStream_t s, const float* x, int rows, int n, float* ws,
                int* out);
/// Q4 shortlist + Q8 re-score for one greedy position. The shortlist uses
/// an empirical margin and can omit the Q8 winner. No full logits are exposed.
inline constexpr int kApproxHeadShortlist = 32;
struct ApproxHeadArgs {
  const void* q8;
  const void* packed;
  const float* x;
  float* scores;     // [vocab]
  float* reduction;  // [128]
  float* exact;      // [32]
  int* control;      // [34]
  int* winner;
  int vocab;
  float softcap;
};
std::size_t ApproxHeadBytes(int vocab);
void BuildApproxHead(hipStream_t s, const void* q8, void* packed, int vocab);
void ScoreInt4Head(hipStream_t s, const void* packed, const void* qa, const float* qs,
                   float* scores, int vocab, int rows, float softcap);
void ApproxHeadArgmax(hipStream_t s, const ApproxHeadArgs& args);
inline constexpr int kCertifiedW3HeadShortlist = 1024;
inline constexpr int kCertifiedW3HeadBoundGroups = 4;
inline constexpr int kCertifiedW3HeadMaskBits = 32;
inline constexpr int kCertifiedW3HeadCounterCount = 4;
inline constexpr int kCertifiedW3HeadControlFields = 3;
struct CertifiedW3HeadArgs {
  const void* q8;
  const void* packed;
  const float* bounds;
  const float* x;
  void* quantized;
  float* quant_scales;
  float* scores;
  float* reduction;
  float* exact;
  int* control;
  int* winner;
  int vocab;
  float softcap;
  unsigned* counters;
};
std::size_t CertifiedW3HeadBytes(int vocab);
void BuildCertifiedW3Head(hipStream_t s, const void* q8, void* packed,
                          float* bounds, int vocab);
void CertifiedW3HeadArgmax(hipStream_t s, const CertifiedW3HeadArgs& args);
/// GPU linear sampling (temperature + optional min_p, FP64 softmax weights)
/// for `rows` rows of `vocab` logits. Only rows with `temp[r] > 0` are
/// sampled; `ws` holds rows * (64 * 2 + 1) doubles.
struct LinearSampleArgs {
  const float* logits;  // [rows][vocab]
  int rows;
  int vocab;
  const float* temp;   // [rows] (device; <= 0 skips row)
  const float* min_p;  // [rows] (device)
  const double* u;     // [rows] (device)
  double* ws;          // [rows][129] (device)
  int* out;            // [rows] (device)
};
void RowsLinearSample(hipStream_t s, const LinearSampleArgs& a);

/// Attention-residual mix: states (<= 8 vectors of 2304) RMS-normalised,
/// softmax of query . state / sqrt(2304), out[q] = sum_j p_j S_j / rms_j. One
/// block per query row.
struct MixJob {
  const float* st[8];
  int n;
  const float* query;  // [nq][2304]
  float* out;          // [nq][2304]
  int nq;
  int ntok = 1;  // prefill: token count; every state pointer is then a
                 // [ntok][2304] matrix
  float*
      outq[4];  // optional per-query output matrices [ntok][2304] (else `out`)
  const float* nw[4];  // when non-null: out rows are additionally
                       // RMS-normalised with this weight
  void* outh[4] = {};  // optional F16 copies of the outq rows [ntok][2304]
  int has_cr;  // Apply the previous op's post-conv + residual first.
               // Supported for nq == 1, or nq == 3 with ntok == 1.
  ConvResidArgs cr;
  int ostride = 0;  // token stride of `out` (0: nq * 2304); decode batches
  bool qkv_pair_waves = false;  // Width-one QKV fusion with a wave per score.
};
/// Reads `bytes` from p, then `bytes2` from p2 (a cache prefetch: nothing is
/// written).
void Touch(hipStream_t s, const void* p, size_t bytes, int blocks,
           const void* p2 = nullptr, size_t bytes2 = 0);
void Mix(hipStream_t s, const MixJob& j, float eps);

/// Several RMS norms of 2304 rows in one launch.
struct NormJobs {
  const float* x[3];
  const float* w[3];  // may be null
  float* out[3];
  int n;
  int xs[3];  // token strides (decode batches)
  int os[3];
};
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb = 1);

struct CtlJobs {  // loop controllers of up to 4 streams
  const float* x[4];
  const float* msg[4];
  const void* down[4];    // [64][4608]  F32, or F16 when `half`
  const void* gain[4];    // [2304][64]
  const void* forget[4];  // [2304][64]
  int half = 0;
  float* g64[4];
  float* out[4];
  int n;
  int xs[4], ms[4], gs[4],
      os[4];  // token strides of x, msg, g64, out (decode batches)
};
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb = 1);
void CtlApply(hipStream_t s, const CtlJobs& j, int nb = 1);
/// CtlApply, then Rms of norm job i on stream i's output (nj.n == j.n) in the
/// same launch. cnt: [nb][4] zero, self-resetting.
void CtlApplyRms(hipStream_t s, const CtlJobs& j, const NormJobs& nj,
                 unsigned* cnt, float eps, int nb = 1);

struct TinyJobs {  // y = W x for matrices with 32..64 rows of K = 2304, F32 /
                   // F16 / BF16
  const void* w[3];
  int type[3];  // ggml type
  const float* x[3];
  float* y[3];
  int rows[3];
  int n;
  int xs[3], ys[3];  // token strides (decode batches)
};
void Tiny(hipStream_t s, const TinyJobs& j, int nb = 1);

struct KvPrepArgs {
  const float* k;   // [1024] raw K projection
  const float* v;   // [1024]
  const float* dk;  // [8][4] dynamic taps or null
  const float* dv;
  const float* wk;  // [1024][4] static taps
  const float* wv;
  const SlotEntry* slot;
  int slot_stride = 48;
  int conv_off_k,
      conv_off_v;  // float offsets of the conv history inside the slot
  const int* pos;
  float scale, qk_thr, eps;
  int ld = 0, ldd = 0;      // token strides of k / v and of dk / dv (decode
                            // batches); slot advances 48 entries per token
  float* cap = nullptr;     // verification capture (see ConvResidArgs::cap)
  const int* ri = nullptr;  // see ConvResidArgs::ri
  bool canonical_e4m3 = false;
};
/// pair_reduce uses independent LDS slots for the two norm statistics.
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb, bool pair_reduce);

struct AttnArgs {
  const SlotEntry* slot;
  int slot_stride = 48;
  const int* pos;
  const float* q;       // [24][128] raw
  const float* r;       // [24][16] raw
  const float* qscale;  // [24][128]
  const float* rclip;   // [24][16]
  const void* bt;       // f16 [1024][16]
  const float* sink;    // [24]
  const float* gate;    // [24*128] or null
  float* out;           // [24][128]
  float* ws_o;
  float* ws_m;
  float* ws_l;
  int swa;
  int chunk, nsplit;
  float qk_thr, r_thr, tau_floor, tau_alpha;
  int ldp = 0;     // token stride of q / r / gate (decode batches); out is
                   // [nb][3072], sink [nb][24]
  int ws_tok = 0;  // token stride of ws_m / ws_l (floats); ws_o is ws_tok * 128
  int nrows = 0;   // attn_decode_rows: rows of the step (groups of NB per z)
  const PackedVerifyKv* packed_kv = nullptr;
  const int* packed_kv_end = nullptr;
  DenseKvFormat dense_kv_format = DenseKvFormat::kOff;
  int dense_kv_end_split = 0;
  bool verify_v_tiled = false;
  int verify_chunk_rows = 0;
  bool kv_l2_order = false;
  bool kv_lds_pad_k = false;
  bool kv_lds_tail_direct = false;
  bool kv_lds_tail_avoid_spills = false;
  bool kv_lds_k_only = false;
  bool kv_lds_double_buffer = false;
  bool attn_history_fast = false;
  bool kv_history_wide = false;
  bool attn_history_split = false;
  bool reduce_history_inline = false;
  bool attn_pv_wmma = false;
  bool attn_history_pv_fused = false;
  bool attn_pv_wave_pack = false;
  bool skip_empty_splits = false;  // grouped verification only
  bool linear_full_kv = false;  // one session and one context bucket, no ring
  const int* verify_live_splits = nullptr;  // grouped verification row bounds
  bool qk_int8 = false;  // quantize Q and full-history K for QK only
  bool canonical_e4m3 = false;
};
void AttnDecode(hipStream_t s, const AttnArgs& a, int nb = 1);
/// KvPrep and the attention in one launch, then the split reduction, for rows
/// of distinct sessions (no verification capture): the same arithmetic.
void KvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                  int nb = 1);
inline constexpr int kSparseKvSummaryBytesPerBlock = 8 * 128 * 2 * sizeof(uint16_t);
inline constexpr int kPrefillKSummaryTileRows = 8;
/// 確定済みの完全ブロックから、Kのチャネル別最小値と最大値を作る。
void BuildSparseKvSummaries(hipStream_t s, const AttnArgs& a, void* summary,
                            int first_block, int block_count);
struct SparseKvSelectOptions {
  void* reuse = nullptr;
  bool compact = false;
  void* prepared = nullptr;
  bool diagnostics = false;
};
std::size_t SparseKvSelectionStateBytes(int max_blocks);
std::size_t SparseKvPreparedQueryBytes();
struct SparseKvSelectionCounts {
  std::uint64_t reused = 0;
  std::uint64_t rescored = 0;
  std::uint64_t comparable = 0;
  std::uint64_t unchanged = 0;
};
/// 同一世代の8ヘッド分を合算する診断用GPU読出し。
bool ReadSparseKvSelectionCounts(const void* state, SparseKvSelectionCounts& totals);
/// 単独の全注意で、各KVヘッドが参照するブロックを選んでから計算する。
/// scratchは 8 * max_blocks 個のint。summaryは現在の位置より前の完全ブロックを保持する。
void SparseKvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                        const void* summary, int budget_tokens, int* scratch,
                        int max_blocks, const int* mandatory_ranges = nullptr,
                        SparseKvSelectOptions select = {});
/// Uses existing KV rows and an independent block selection for each query.
/// Scratch holds [nb][8][max_blocks] integers. A nonnull share_jobs enables
/// physical block sharing for a width-64 single-session call. Adaptive sharing
/// uses a device mask and requires the larger share scratch.
void SparseKvVerify(hipStream_t s, const AttnArgs& a, int nb,
                    const void* summary, int budget_tokens, int* scratch,
                    int max_blocks, int* share_jobs, bool adaptive_share = false);
std::size_t SparseKvVerifyShareScratchWords(int budget_tokens,
                                           bool adaptive_share = false);
/// AttnDecode of nb rows of one session at consecutive positions
/// (a verification step) on a global visit: one block reads each K/V tile for
/// all rows; every row's result is AttnDecode's.
/// 退避対策は内部4行の分割でのみKVの読み出し時期を調整する。
/// wide_history_min_pos は幅64の遠方専用起動で保証される最小候補位置。0で従来起動。
void AttnDecodeRows(hipStream_t s, const AttnArgs& a, int nb,
                    int max_rows_per_group, bool avoid_register_spills,
                    int verify_split_grid = 0, int l2_stripe_splits = 0,
                    int wide_history_min_pos = 0);
/// 単一セッションの全注意で、最大5候補の2組が同じKVタイルを共有する。
void AttnDecodeRowsSharedKv(hipStream_t s, const AttnArgs& a, int nb);

/// Counting sort of pair -> expert (P <= 4096): offsets [E+1], sorted pair ids.
void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off,
                int* sorted);

// ------------------------------------------------------------------ prefill (T
// > 1)
struct GemmItems {  // work-item list for a dense GEMM over T tokens (built on
                    // the host per ubatch)
  const int* nitems;
  const int* item_e;
  const int* item_start;
  const int* item_n;
  int max_items;
  int tile = 64;  // tokens per item: 64 or 128
};
struct MoeWs {  // device scratch of the expert grouping
  int *cnt, *goff, *fill, *nitems, *item_e, *item_start, *item_n, *postok,
      *pair;
  float* posw;
  int* batch_offsets = nullptr;
};
inline constexpr int kMoePrefillExperts = 128;
inline constexpr int kMoePrefillExpertBatches = 4;
inline constexpr int kMoePrefillMaxTailItems =
    kMoePrefillExperts * (kMoePrefillWideRows / kMoePrefillTailRows);
void CvtF16(hipStream_t s, const float* x, void* h, size_t n);
/// Sets `*non_exact = 1` if any of the `n` F32 values has non-zero low 16 bits.
void CheckBf16Exact(hipStream_t s, const float* x, size_t n,
                    unsigned* non_exact);
/// Exact high-16-bit truncation of `n` F32 values to BF16 (`uint16_t`).
void F32ToBf16(hipStream_t s, const float* x, void* dst, size_t n);
/// BF16 copy of a BF16-exact F32 [rows][64] controller gain/forget matrix in
/// the k-interleaved layout k_ctl_apply_norm reads: [16][rows][4].
void CtlWeightsK4(hipStream_t s, const float* x, void* dst, int rows);
/// Copies `rows x cols` weights of ggml type `type` (0=F32, 1=F16, 30=BF16)
/// into `padded_rows x cols` F32, zero-padding rows `[rows, padded_rows)`.
void PadRowsToF32(hipStream_t s, const void* src, int type, int rows,
                  int padded_rows, int cols, float* dst);
/// out[t][r] = W[r] . x[t] (Q8_0, K 2304 or 3072, m % 64 == 0); activations f16
/// [T][k].
void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah,
               float* out, const GemmItems& it);
inline constexpr int kCommitKvLayers = 3;
inline constexpr int kCommitKvWidth = 1024;
struct CommitKvProjection {
  const void* weights;
  const _Float16* activation;
  float* output;
};
struct CommitKvProjections {
  CommitKvProjection jobs[2 * kCommitKvLayers];
};
/// DSparkの3層のK/Vを、同一の位置リストで独立に射影する。
void GemmCommitKv(hipStream_t stream, const CommitKvProjections& projections,
                  const GemmItems& items);
/// Groups the p = T*8 (token, slot) pairs by expert into work items of `tile`
/// tokens. With tail scratch, the wide list contains only complete tiles and
/// the tail list references the same sorted pairs in smaller tiles.
/// With short tails only, remainders larger than one small tile stay wide.
void MoeRoute(hipStream_t s, const int* ids, const float* wts, int p, int tile,
              const MoeWs& ws, const MoeWs* tail,
              bool short_tails_only = false);
enum class MoeGuWeightMode { kOff, kFp16Lds, kFp16Direct, kQuantDirect, kQuantLds };
enum MoeGuTuning : unsigned {
  kMoeGuPairLoad = 1u,
  kMoeGuLdsSwizzle = 2u,
  kMoeGuTrimBarrier = 4u,
  kMoeGuCompactSitu = 8u,
  kMoeGuSchedule = 16u,
};
inline constexpr unsigned kMoeGuTuningMask =
    kMoeGuPairLoad | kMoeGuLdsSwizzle | kMoeGuTrimBarrier |
    kMoeGuCompactSitu | kMoeGuSchedule;
/// Size and preparation of a fixed-shape NVFP4 gate/up layer's weight tiles.
std::size_t MoeGuPreparedWeightBytes(MoeGuWeightMode mode, int experts);
void MoeGuPrepareWeight(hipStream_t s, MoeGuWeightMode mode, const void* nvfp4,
                        void* packed_weight, int experts, unsigned tuning = 0);
std::size_t MoeGuInt4WeightBytes(int experts);
std::size_t MoeGuInt4ActBytes(int rows);
std::size_t MoeDownInt4WeightBytes(int experts);
std::size_t MoeDownInt4ActBytes(int routed_rows);
void MoeDownPrepareInt4Weight(hipStream_t stream, const void* nvfp4, void* packed,
                             int experts);
void MoeDownPrefillInt4(hipStream_t stream, const void* packed_weight,
                       const float* expert_scales, const void* activation,
                       void* packed_activation, float* output, const MoeWs& ws,
                       int routed_rows, int max_items, bool tile_act);
void MoeGuPrepareInt4Weight(hipStream_t stream, const void* nvfp4, void* packed,
                           int experts);
void MoeGuPrefillInt4(hipStream_t stream, const void* packed_weight,
                     const float* expert_scales, const void* activation,
                     void* packed_activation, void* output, const MoeWs& ws,
                     int input_rows, int max_items, bool tile_act,
                     float beta, float linear_beta);
void MoeGuPrefill(hipStream_t s, int fmt, int tile, const void* w,
                  const float* escale, const void* ah, void* act16,
                  const MoeWs& ws, int max_items, float beta, float lb, int ff,
                  const int* item_range = nullptr, bool tile_act = false,
                  MoeGuWeightMode weight_mode = MoeGuWeightMode::kOff,
                  const void* packed_weight = nullptr, unsigned tuning = 0);
/// Weighted output rows of every (token, slot) pair into `pairs` [ntok * 8][d];
/// MoeTail sums them per token in slot order (deterministic).
void MoeDownPrefill(hipStream_t s, int fmt, int tile, const void* w,
                    const float* escale, const void* act16, float* pairs,
                    const MoeWs& ws, int max_items, int d,
                    const int* item_range = nullptr, bool tile_act = false);

inline constexpr int kPrefillFarVTileRows = 32;
void PackPrefillFarV(hipStream_t s, const void* source, void* packed,
                     int first, int end);
void PackPrefillFarV8(hipStream_t s, const void* source, void* packed,
                     int first, int end, int source_packed_end = 0);
/// Convert a complete global V tile prefix without a second context buffer.
void TransposePrefillFarV(hipStream_t s, void* value, int first, int end,
                          bool to_packed);

struct PrefillAttn {
  int n, pos0, cap, swa;
  // K/V cover all n rows. A nonzero offset skips earlier full-attention
  // query blocks, with all query/output buffers still indexed from row zero.
  int first_query_row = 0;
  const float *k, *v;  // [n][1024] post-conv (when kraw is null)
  // When set: raw K/V projections, convolved here (histories, static taps,
  // optional dynamic taps, scale) instead of k / v.
  const float *kraw = nullptr, *vraw = nullptr, *kst = nullptr, *vst = nullptr;
  const float *kw = nullptr, *vw = nullptr, *kdyn = nullptr, *vdyn = nullptr;
  float conv_scale = 1.f;
  const float *q, *r;  // [n][24][128], [n][24][16] raw
  const float *qscale, *rclip;
  void *kc, *vc;  // f16 by default, or canonical E4M3 rows for full attention
  bool canonical_e4m3 = false;
  const void* far_v = nullptr;
  int far_v_end = 0;
  bool far_v_segment = false;
  bool narrow_query_tail = false;  // 最後の128行タイルだけ有効行数に合わせる
  int far_kv_budget = 0;
  int far_kv_map_capacity = 0;
  int far_kv_subblock_boundary = 0;
  bool far_kv_radix = false;
  float far_kv_omit_mass = 0.f;
  bool far_kv_multi_query = false;
  bool far_kv_multi_exceptions = true;
  bool far_kv_protect_only = false;
  void* far_kv_summary = nullptr;  // 完全なKブロックのヘッド別min/max
  void* far_kv_subblock_summary = nullptr;
  int far_kv_summary_first = 0;     // ここからpos0の直前まで作成
  int far_kv_summary_end = 0;       // 0なら従来どおりpos0まで
  void* far_kv_summary_tiles = nullptr;
  int* far_kv_map = nullptr;       // [query tile][head][count, block IDs...]
  bool far_kv_trace = false;
  float far_v_drop = 0.f;
  bool far_v_drop_tile32 = false;
  const void* far_v8 = nullptr;
  int far_v8_end = 0;
  unsigned* far_v_tuning_counts = nullptr;
  int far_qk_mode = 0;  // 0: standard, 1/2: K lookahead, 3: LDS swizzle, 4: QK/PV interleave
  int far_pv_mode = 0;  // 0: standard, 1: skip unit alpha, 2: V lookahead, 3: short probability staging
  void* far_v_write = nullptr;
  int far_v_write_end = 0;  // exclusive, aligned; newly written full tiles
  void* qn;       // f16 [n][3072] scratch
  float* rn;      // f32 [n][384] scratch
  const void* bt;
  const float *sink, *gate;
  float* out;   // [n][24][128]
  void* out16;  // when set: F16 [n][24][128] instead of `out`
  float qk_thr, r_thr, eps, tau_floor, tau_alpha;
};
/// kv_write + Q/R prologue + WMMA flash attention (gate fused when `gate` is
/// set). Optional far_partial is [n][24][130] FP32 scratch for the
/// independently reduced far segment of long global attention.
/// far_query_rows varies the far launch only. carry_softmax uses one ordered
/// reduction and bypasses mask and relative bias work on fully visible tiles.
/// kv_query_group groups adjacent workgroups by KV head on the long carry path.
/// Zero uses the original grid order.
void AttnPrefill(hipStream_t s, const PrefillAttn& a,
                 bool reduce_long_prefill_spills, bool pack_pv_db = false,
                 float* far_partial = nullptr, bool skip_far_clamp = false,
                 bool skip_far_modulo = false, int far_query_rows = 128,
                 bool carry_softmax = false, bool carry_far_loop = false,
                 int kv_query_group = 0);
/// After MoeDownPrefill: cur[t] += post conv (w, scale) of the slot sums of
/// `pairs`, with the convolution history `state` [c][3], which is then advanced
/// by the t inputs.
void MoeTail(hipStream_t s, const float* pairs, float* state, const float* w,
             float* cur, int t, int c, float scale);
/// Captures the MoE post-convolution history after the first `t` tokens of
/// `pairs` ([T][8][c]) without modifying `old_state`.
void MoeTailStateCapture(hipStream_t s, const float* pairs,
                         const float* old_state, float* dst_state, int t,
                         int c);
/// cur[t] += post conv of x with the history `state`, which is then advanced
/// (hip::Conv + ConvStateUpdate + Add in one pass).
void ConvAdd(hipStream_t s, const float* x, float* state, const float* w,
             float* cur, int t, int c, float scale);

/// Prefill loop controller and router over T tokens (F32 or exact-BF16 weights,
/// tiled SIMT).
struct CtlPJob {
  const float* x;  // [T][ldx]
  int ldx;
  const float* msg;  // [T][ldm]
  int ldm;
  const void* down;    // [64][4608]  F32, or BF16 when `half`
  const void* gain;    // [2304][64]
  const void* forget;  // [2304][64]
  float* g64;          // [T][64] scratch
  float* out;          // [T][2304]
  // optional [T] inverse RMS of each msg row (from hip::Mix), else computed
  // here
  const float* minv = nullptr;
  // optional [T] inverse RMS of each x row, summed as the gate prologue sums it
  const float* xinv = nullptr;
  int half = 0;
  // Optional RMS norm of the controlled rows (weight `nw`), fused into the
  // apply: writes `nout` (F32, may be null) and `nout16` (F16) instead of
  // `out`. Same values as hip::RmsNorm of `out`. Reads `gain4`/`forget4` (the
  // CtlWeightsK4 copies) instead of `gain`/`forget`.
  const float* nw = nullptr;
  const void* gain4 = nullptr;
  const void* forget4 = nullptr;
  float* nout = nullptr;
  void* nout16 = nullptr;
};
struct CtlPJobs {
  CtlPJob j[3];
  int n;
};
/// ループ制御とRMS正規化を実行し、compactで行間の命令展開を抑える。
void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps,
                bool compact);
/// logits[t][r] = W[r] . x[t] for the [128][2304] router (F32, or BF16 when
/// `half`).
void RouterPrefill(hipStream_t s, const void* w, const float* x, float* logits,
                   int t, bool half = false);
/// Sigmoid, biased top-8 and renormalisation of router logits [t][128] (wave
/// per token).
void TopkPrefill(hipStream_t s, const float* logits, const float* bias,
                 int* ids, float* wts, int t, float rscale);
/// out[t][r] = W[r] . x[t] (r < rows <= 64, K = 2304, W padded to 64 rows,
/// F32).
void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w,
                   int rows, float* out, int ldo, int t);

}  // namespace gufo::models::inkling2::fast
