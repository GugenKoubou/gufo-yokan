# Inkling 2 Mini experiments

Rejected or neutral changes, measured November 22–24, 2026 on Strix Halo
against the build they modified. Every variant is exact unless noted. Kept
changes are in Git history; current speeds are in [benchmarks](BENCHMARKS.md).

## Prefill

| Variant | Result |
| --- | --- |
| 128-token tiles in the 4-wave dense GEMM, or from 64-token ubatches | slower (occupancy; pp64/pp128 −7%); 128-token tiles kept from 256 tokens |
| MoE gate/up: double-buffered or prefetched weight tiles, register rings, 8 waves per SIMD, 256-token items, padding tiles computed | 2 to 30% slower or unchanged: the WMMA + LDS loop is the bound (5.4 ms of 6.0 with loads removed) |
| VGPR caps, straight-line WMMA bodies, 16×128 tiles per wave | equal or slower except where kept (down and K = 2304 dense) |
| Five attention projections, or q and gate, in one launch | pp2048 equal or −0.8% |
| Controller gate kernels with other tiles, float4 LDS or register prefetch | slower: `k_gate_p64` already moves its bytes at the DRAM ceiling |
| Attention-residual mix from one row read, or later query tiles first | slower (fewer active waves) |
| Prefill attention with register-prefetched K/V tiles | spills; pp32768 −5% |
| 32-query attention blocks | pp32768 −11% |
| 128-query blocks on window visits too | equal within noise |
| Message mixes as their own side-stream launch | pp512 −1.5%; folded into the message mix from 1,024-token ubatches |
| Router and controller gates with smaller token tiles, or blocks reordered so jobs sharing x run together (Nov 25) | equal or up to 2.5× slower: the gates are LDS-bandwidth bound, not DRAM or occupancy bound |
| Gate GEMMs with wave-uniform scalar weights, one token per lane (Nov 25) | 2 to 10× slower |
| Controller apply + norm below 512-token ubatches (Nov 25) | pp64 −1%: too few blocks; the separate kernels are kept there |
| MoE items of ≤64 tokens in a lean kernel beside the full items (Nov 25) | gate/up −2.4% only: small items are bound by their expert weight reads and barely overlap |
| MoE gate/up with activations staged in LDS, a two-deep weight prefetch, or 4 waves of 32 tokens × 128 rows (Nov 25) | full items up to +2.6%, overall 2 to 19% slower |

## Decode and verification

| Variant | Result |
| --- | --- |
| Width-one decode with per-head FP16 KV block selection | At 128K, the 32K budget increased fixed-continuation throughput from 24.09 to 35.52 positions/s, with mean KL 1.26e-4 and 128/128 matching top tokens. Experimental, default off. |
| 96-row verification for trusted edit continuation | At 128K, 235.24 to 235.89 positions/s, with 384/384 matching top tokens and 64/384 bit-identical logit rows. The 320 ms cycle target was missed. Default off. |
| NVFP4 width-one down weights packed for the consuming wave, with UE4M3 or preexpanded FP16 scales (Nov 30) | Layer 6 down time −1.58% or +7.53%, respectively. End-to-end fixed-continuation speed was within 0.24% at 4K and 0.07% at 32K. Full logits matched bitwise. Both options default off. Run `m4-nvfp4-width1-down`. |
| Shared activation quantization for width-3/5 Q8 projections (Nov 30) | At 16K, width 3 slowed by 0.33–0.49%. Width-5 Q/K/V-only was within 0.02%. Full logits matched bitwise. Default off. Run `m4-decode-five-tuning`. |
| Fused narrow commit and overlap with drafter update (Nov 30) | At 128K, overlap reduced width-2/3/5/8 commit medians by 12–15 µs. Verification plus commit medians stayed within 0.14%. Committed logits and continuation matched. Default off. Run `m4-decode-five-tuning`. |
| Earlier projection weight prefetch across a loop boundary (Nov 30) | At 16K, width-2/3/5/8/64 verification medians slowed by 0.04–0.13%. Full logits matched bitwise. Default off. Run `m4-decode-five-tuning`. |
| Full-history E4M3 sidecar with FP16 ends (Nov 30, approximate) | At 128K, fixed width-1/4 continuation improved from 35.25 to 43.96 positions/s. Mean/max KL 0.000200/0.02408 with 128/128 matching top tokens. JavaScript edit median wall time increased from 31.12 to 42.42 s across two runs per mode. Default off. Run `m4-decode-five-tuning`. |
| Dense INT8 QK with prepacked far K (Nov 30, approximate) | At 128K, fixed width-1/4 continuation improved from 35.25 to 38.57 positions/s. Mean/max KL 0.0000221/0.002317 with 128/128 matching top tokens. JavaScript edit median wall time fell from 31.12 to 28.71 s across two runs per mode, with expected output in all runs. Selected for a separate 128K approximate profile. Run `m4-decode-five-tuning`. |
| E4M3 restricted to continuing wide copies in visible text (Dec 1, approximate) | At 128K, JavaScript edit median wall time fell from 29.83 to 28.61 s across six FP16 and five scoped runs with all expected outputs. Scope activated 475 times. Both scoped and always-on ran without duplicate files in these five repetitions. Run `m4-e4m3-text-copy`. |
| E4M3 far K with FP16 V (Dec 1, approximate) | At 128K, fixed width-1/4 continuation reached 39.14 positions/s with mean/max KL 0.0000604/0.007316. All five JavaScript edits generated at least 556 of the 557 answer lines in reasoning as well. Median wall time was 62.98 s. Run `m4-e4m3-text-copy`. |
| Packed INT8 QK for narrow visible text with E4M3 for wide copies (Dec 1, approximate) | At 128K, JavaScript edit medians were 27.59, 29.91 and 27.64 s at minimum widths 24, 36 and 48, against 27.88 s for scoped E4M3 alone. Clojure differed by 0.06 s at widths 24 and 48, with one exact edit in two trials for each. Both combined modes matched top tokens on all 191 fixed continuation rows. Opt-in with minimum width 48 by default. Run `m4-e4m3-int8-dispatch`. |
| Quantising each activation once (`k_quant`) instead of per GEMV block | tg −3%: about 240 more launches per token |
| Two row iterations per wave, or 16 waves per block, in the expert GEMVs | equal or −2% |
| Expert weights held in registers, or MoE inputs read from L2 | 2% slower per token |
| Predictive expert prefetch (60% top-1 reuse between tokens) | 0.5% slower: the reads compete with latency-bound kernels |
| Mix variants (prologue in LDS, all loads first) | slower |
| MoE gate/up and down in one launch | slower from 4 rows |
| Grouped expert kernels: more pairs per wave or block, other wave counts, LDS staging, DPP lane moves, VGPR caps | 5 to 140% slower; kept for 6+ rows of one session and 8 sessions |
| Dense int8 WMMA from 8 rows for one-input projections or the output projection | within noise |
| Verification attention with the split reduction in its last block | +0.3 ms per step |
| Controller gates of 2 to 8 tokens per block | verification +0.1 to +0.3 ms |

## DSpark

| Variant | Result |
| --- | --- |
| The full 200,058-row LM head for proposals | −9% (same acceptance as the 65,536-row head) |
| A 32,768-row proposal head | acceptance 70% → 49% |
| 4-bit drafter weights | propose −5%, unpacking eats the saved bandwidth |
| Fixed confidence gates instead of the width policy | 76.0 vs 75.0 tok/s on a replay; the gap to the oracle (89.6) is the drafter's accuracy |
| Copy drafts for greedy requests | ±2%, kept for sampled requests only |
| Coupled proposals from a window of the cumulative sum | sampled −7% |
| Back-off tolerance 0 for a lone request | greedy −4% |
| Verification MoE grouped by expert at 4 rows | slower: L2 already dedups shared experts |
| No drafter injection at eight sessions (not exact for later proposals) | +0.6%, within noise |

## Host

| Variant | Result |
| --- | --- |
| Sampler exps split evenly over threads | no faster: the slowest wake-up is paid per draw; chunks taken as threads wake are kept |
| Every sampled row on its own thread | slower below four rows |

## Numerics

| Variant | Result |
| --- | --- |
| Router and controller decode copies in F16 (the extension's choice) | KL 1.416e-3 vs 1.451e-3 with exact BF16, within noise; BF16 kept |
| Compiler contraction in the fused MoE tail, or unrolled `ss += v * v` | not byte-identical; written with explicit FMAs |

## Not exact, not taken

Each would need its own quality qualification.

| Idea | Expected effect |
| --- | --- |
| Relative-position bias by WMMA (Toeplitz band, as the Loom package does) | removes most attention VALU work |
| F16 MoE slot rows instead of F32 | about 45 ms less per pp2048 |
| Rejection sampling of sampled proposals | more accepted drafts at T > 0; output distributed as AR's, not equal to it |
| Expert layers 20–23 as NVFP4, expert pruning, sparse attention from 32K (mikealanni/gufo) | faster decode/prefill at KL ~1e-3 |
| Larger prefill batches (4,096) | changes the chunking the byte comparison uses |
