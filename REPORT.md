# What was done, what came out, and what is left

Development log, 1 to 23 December 2026. **The current results are in section 0t**, on an L4, the scoring GPU. Sections 0a and 0 to 8
date from the first days on a T4 and are kept as history: their numbers, verdicts, branches and to-do lists are superseded by
sections 0b to 0t wherever they differ.

In sections 0 to 8, written on 1 December after the Colab GPU limit was reached, two kinds of evidence appear and are kept apart:
**measured on a GPU** (Colab T4) and **checked on this PC's CPU only** (accuracy or correctness, never speed).

## 0v. Convolution state as a ring: adopted (Modal L4, 28 December)

The decode layer kept the last 4 convolution inputs as [B, 6144, 4] and shifted all of them by one at every step (read 8 bytes, write 8 bytes
per channel). Now they are [B, 4, 6144] with token n in row n % 4: a step reads 3 rows and overwrites the oldest (6 + 2 bytes), 57 MB less per
step at batch 64. The channels have to be contiguous within a row, or the small write would still touch every cache line. A prefill that is
followed by decode steps converts the state once; a prefill alone is unchanged. The scored kernel `conv1d_decode` keeps the official layout.

- **Bit-identical**: 615 logit tensors over 15 batch and prompt sizes (`tools/same_output.py`), so all accuracy results still hold.
- **Batch 64: 1.6% faster**, mean of 6 old/new pairs on two cards (0.8% to 2.2%, faster in each). The medians in the logs say 2.1%, but the cards
  slow down while they warm up, and the order of the runs favoured the new version. The other scenarios show no change beyond that drift.
- The audit passes. A quick end-to-end run gave 7.63x (6.87x, 6.43x, 6.61x, 13.35x, 6.65x) at top-1 99.82%, KL 1.07e-3. That is a faster card, not the
  ring: prefill did not change either. **7.39x, from the last full run, stays the quoted figure.** Rule set before: bit-identical, at least 1% at batch 64.

## 0u. Fewer bits in the key/value cache or the weights: both rejected (Modal L4, 28 December)

Simulated in the real model: the coarser values are stored in the int8 formats, so the accuracy is that of a real kernel but no speed was measured.
Hard test, 34,752 positions (`tools/hard_acc.py --kv` and `--w6`). Rule set before the run: top-1 at most 0.1 points lower.

| variant | top-1 | KL |
|---|---|---|
| the submission (int8 cache, int8 weights) | 99.30% | 8.1e-4 |
| cache 4 bits, one scale per 32 / 64 channels | 93.15% / 92.38% | 1.7e-2 / 2.0e-2 |
| only keys / only values in 4 bits, scale per 32 | 97.61% / 94.06% | 3.9e-3 / 1.3e-2 |
| cache 5 bits, scale per 64 | 96.64% | 5.3e-3 |
| cache 6 bits, scale per 256 | 97.97% | 2.7e-3 |
| weights 6 bits with GPTQ, all layers | 98.00% | 2.9e-3 |
| only MLP in / MLP in and out | 98.59% / 98.36% | 1.5e-3 / 2.1e-3 |
| only layers 8-23 / 12-23 | 98.34% / 98.50% | 2.0e-3 / 1.9e-3 |

The speed side of the cache idea was good (`tools/probe_kv.py`): at batch 64 its reads run at 239 to 250 GB/s, and half the bytes would save at most
0.76 ms of a step. Values are more sensitive than keys. Plain rounding of the cache only; published low-bit caches use more careful schemes.

## 0t. LM head: two steps at batch 64 rejected, the decode head in prefill adopted (Modal L4, 23 December)

**Full evaluation 7.39x**: prefill 6.64x, 6.20x, 6.41x, decode 12.92x and 6.45x; development set 99.82%, KL 1.07e-3. The audit passes. The hard
test gives 99.30%, KL 8.1e-4, as in 0s. The stress test and the 64 x 4096 + 256 run were not repeated: decode did not change.

**Adopted: the last token of a prefill uses the LM head of a decode step** instead of cuBLAS on fp16 weights. At batch 1 that is `head4`,
0.558 against 2.131 ms; at batch 3 to 64 the int8 head. Against the version of 19 December, 3 alternating rounds (`tools/ab_l4.py`):

| ms | 19 December | now | |
|---|---|---|---|
| prefill 1 x 4096 | 104.821 | 103.290 | **1.015x** |
| prefill 8 x 512 | 101.344 | 101.057 | 1.003x, within the noise |
| prefill 8 x 4096 | 818.129 | 816.425 | 1.002x, within the noise |
| decode, batch 1 | 3.615 | 3.612 | 1.001x |
| decode, batch 64 (10-bit state, 0s) | 12.101 | 11.233 | **1.077x** |

Together 1.02x in the score.

**Rejected: int4 scan and int8 rescoring at batch 64** (`experiments/head4b.cu`, `tools/probe_head.py`, `tools/tune_head.py`). The kill rule was a gain
of 0.33 ms, 3% of a step, with rescoring.

- The scan alone takes 1.13 to 1.24 ms, the whole int8 head 1.37 to 1.38 ms. One to three tiles per warp and loading ahead change 3%. At this batch
  the multiplications are the limit, not the bytes.
- It would help at batch 32 (0.68 against 1.14 ms) and 16 (0.60 against 1.07 ms), before rescoring. Those batches are not scored.
- Logits within 8 of the best, per step of 64 sequences: 22,530 on WikiText, but 1,359,834 on random tokens (1.6 GB to read). KL against the fp16
  head 6.9e-4 on WikiText, int8 head 6.0e-5.

## 0s. Decode state in 10 bits: adopted (Modal L4, 22-23 December)

The base state of `gdn_layer` is stored as 10-bit integers, three rows of a column per 32-bit word, instead of fp16: 406 instead of 604 MB to
read per step at batch 64. Only `gdn_pack`, `gdn_layer` and the buffer in `gdn_backbone.py` changed.

| ms | fp16 | 10 bits | |
|---|---|---|---|
| `gdn_layer`, 18 layers, batch 64 / 32 / 8 (`tools/tune_state.py`) | 3.812 / 1.939 / 0.561 | 2.911 / 1.518 / 0.439 | 1.31x / 1.28x / 1.28x |
| the same, batch 1 | 0.449 | 0.445 | 1.01x |
| decode step, batch 64 (`tools/ab_l4.py`, 3 alternating rounds) | 11.889 | 11.021 | **1.079x** |
| decode step, batch 1, and the three prefills | | | 0.995 to 1.003x |

1.079x in one of five scenarios is 1.5% in the score. Full evaluation: **7.35x, the same number as in 0r**, because the baseline ran 1 to 2%
faster in this session (prefill 6.55x, 6.07x, 6.45x; decode 12.92x and 6.49x at 10.50 ms). Compare versions by the A/B run only.

| accuracy, top-1 / KL | fp16 | 10 bits | |
|---|---|---|---|
| 64 x 4096 + 256 steps, 16,384 positions | 99.28% / 9.0e-4 | 99.30% / 1.13e-3 | same text |
| the same, KL in steps 0-63, 64-127, 128-191, 192-255 | 8.2, 9.8, 8.8, 9.0e-4 | 9.1, 11.2, 12.5, 12.4e-4 | same text |
| hard test, 34,752 positions | 99.26% / 7.6e-4 | 99.30% / 8.1e-4 | texts partly differ |
| its two weakest inputs, temperature 1.6 and random tokens | 98.26%, 97.55% | 98.23%, 98.05% | |
| development set | 99.42% / 1.03e-3 (0r) | 99.82% / 1.07e-3 | same text |

So the cost is a slightly larger KL, far below 1e-2, and no visible change in top-1. The audit and the stress test pass on the final code.
Made no difference: words kept packed in registers, and unpacking without int-to-float conversions (both within 0.5%). The timings of `tune_state.py`, `ab_l4.py` and
the hard test used that second form of unpacking; the values are the same. The full evaluation, audit, stress test and long decode ran the final code.

The idea before this one, weights that switch fewer bits, was rejected: 1.025x on a matmul at 5 bits, see `research_notes/`.

## 0r. Final check of the submission (Modal L4, 19 December)

`my_submission/` was copied into an unchanged copy of the handout and run with the organizers' `modal_eval.py`, then once more with the
scored shapes. Code unchanged since `87f3d21`. Logs: `notes/results/l4/20261219_183145_*`.

| Run | End to end | conv1d_prefill | conv1d_decode | gdn_prefill | gdn_decode | gated_rmsnorm |
|---|---|---|---|---|---|---|
| `evaluate.py my_submission`, the handout's shapes | 7.93x | 25.76x | 4.23x | 45.19x | 4.76x | 6.50x |
| `tools/l4_eval.py my_submission`, the scored shapes | **7.35x** | 26.65x | 4.42x | 53.58x | 4.70x | 6.95x |

All checks pass in both: top-1 99.42% (10 of 1712 positions differ), KL 1.03e-3. Timed as the final scoring does, 32 decode steps
together, a step takes 3.53 ms at batch 1 and 11.88 ms at batch 64. The first import compiles the kernels in 39 s.

## 0q. Faster gdn_prefill for one sequence (Modal L4, 19 December)

`gdn_prefill` 1 x 16384 in the official evaluation, two steps: **1.633 to 1.492 to 1.420 ms, 58.97x to 62.33x to 63.99x**. 64 x 512 is
unchanged (2.647, 2.655, 2.648 ms); the kernel 50.74x to 52.24x to 52.70x. Same errors as before (o 3.6e-3, state 2.7e-3), all 18 real
layers and the audit pass. About 18 minutes of L4 time.

End to end the first step gave 7.15x, against 7.31x and 7.18x before. That is variation between runs. Old (`9a04239`) against the first
step on one L4, alternating, medians of 3 rounds: prefill 1.009x, 1.006x, 1.004x, decode 0.996x, 1.002x, so 0.3% faster on average and
not slower. Top-1 99.42%, KL 1.03e-3. The second step was not timed end to end.

First step: three changes, the same math. Measured with `tools/tune_pipe.py new`, random order, medians of 30, ms:

| version | 1 x 16384 | 1 x 4096 | 8 x 512 | 64 x 512 |
|---|---|---|---|---|
| before | 1.995 | 0.498 | 0.378 | 2.551 |
| block inverse | 1.909 | 0.478 | 0.375 | 2.486 |
| wide loads, all | 2.001 | 0.504 | 0.379 | 2.567 |
| both | 1.852 | 0.465 | 0.375 | 2.513 |
| **both, and three Gram tiles** | **1.793** | **0.451** | 0.374 | 2.507 |

- **Block inverse.** L = [A 0; B C] in 8 x 8 blocks. The helper solves for inv(A), inv(C) and -inv(C) B at the same time, 7 serial steps
  instead of 15. The state warps then do their two multiplies one after the other: U0 = r0 inv(A)^T, then U1 from [U0, r1].
  Removing the inverse completely gives 1.904, so nothing is left to gain there.
- **Wide loads.** One 16-byte load replaces four 4-byte loads, by reordering the key dimensions. Alone it gains nothing.
- **Three tiles.** The coefficients use only t >= s, so one quarter of K K^T and Q K^T was computed for nothing.

**Second step: constants.** `A_log` and `dt` of the head were read again, and exp(A_log) computed again, in every chunk. Now once, before the
loop. In one run (`tools/tune_pipe.py more`): 1 x 16384 1.924 to 1.851 ms, 1 x 4096 0.487 to 0.469, 64 x 512 2.683 to 2.630.

**Not used,** same run, 1 x 16384 against 1.924: scalars on an idle warp 1.914 (no gain on top of the constants: 1.853); four shorter
multiply chains 1.939; each Gram tile split over two warps 1.934 to 2.007.

**Also not used** (`experiments/pipe_variants.py`), 1 x 16384 against 1.852 for both: loading a and b one chunk earlier 2.409; spreading
the helper work over the four schedulers 1.867.

**What is left** (`tools/tune_pipe.py left`, on top of both, before the three tiles): at 64 x 512 removing any helper work changes nothing
(2.55 to 2.57 ms); only cached loads (2.26) or no output (2.24) help, so memory is the limit. At 1 x 16384, 1.86 ms falls to 1.57 without
the Gram matrices and to 1.30 without any helper work.

## 0p. Slice sizes under constant load, GPTQ rounding (Modal L4, 19 December)

End to end **7.31x** in the full evaluation (6.85x before); a shorter second run on the final code gave 7.18x. All correctness
checks, the audit and the robustness test pass. Kernels of the five slots did not change.

Old (`06f3edf`) against new, fresh processes taking turns, medians of 3 rounds:

| scenario | old, ms | new, ms | |
|---|---|---|---|
| prefill 1 x 4096 | 115.6 | 102.8 | 1.12x |
| prefill 8 x 512 | 110.4 | 98.7 | 1.12x |
| prefill 8 x 4096 | 919.5 | 793.3 | 1.16x |
| decode, batch 1 | 3.573 | 3.559 | 1.00x |
| decode, batch 64 | 11.87 | 11.81 | 1.01x |

**Slice sizes.** Under constant load the time per row of a cuBLAS matmul depends on the rows per call, in steps. ns per row:

| matrix | 512 | 768 | 896 | 1024 | 4096 |
|---|---|---|---|---|---|
| MLP in, 1024 > 7168 | 258.6 | **232.9** | 258.1 | 255.6 | 311.0 |
| MLP out, 3584 > 1024 | 155.6 | 126.8 | **116.0** | 144.0 | 127.1 |
| qkv, 1024 > 6144 | 242.4 | 218.9 | **198.9** | 222.3 | 274.7 |
| z, a, b, 1024 > 2080 | 101.4 | **74.6** | 92.6 | 88.2 | 78.5 |
| output, 2048 > 1024 | 98.2 | 73.9 | **67.4** | 89.2 | 76.1 |

The submission now uses 768 rows for the MLP, 896 for qkv of long prompts (256 for prompts up to 1024 tokens), 768 for z, a, b and
896 for the output. MLP in and out share one size because they share a buffer. The sizes fit this GPU and cuBLAS version.
No gain: the other memory order of any matrix (0.97 to 1.00x), running a batch in parts (0.96 to 0.97x).

**GPTQ rounding** (`my_submission/gdn_quant.py`). Same int8 and int4 formats and kernels, better rounding: errors are moved into the
columns not rounded yet, weighted by the second moments of the inputs. Those come from 64 texts the model writes itself when the
backbone is built. Cost: about 12 s more to build on an L4, peak memory 7.8 instead of 5.9 GiB in the A/B run.
Hard test, one run on the same inputs:

| weights | top-1 | KL |
|---|---|---|
| plain rounding | 99.13% | 9.6e-4 |
| best scales by squared error | 99.10% | 9.6e-4 |
| GPTQ, layers only | 99.17% | 8.4e-4 |
| **GPTQ, layers and LM head** | **99.30%** | 7.5e-4 |
| unquantized | 99.53% | 5.4e-4 |

The submission as it is now scored 99.23% (269 errors, KL 7.5e-4) in its own run; the texts the model writes for this test differ
between versions, so compare rows of one table. The two artificial inputs are still just below 98%: text sampled at temperature
1.6 97.91%, random tokens 97.64%. Published set: 99.36%, KL 1.01e-3 (99.42%, 1.20e-3 before; 11 against 10 mismatches).

**Not used:**

| idea | gain | cost |
|---|---|---|
| Two best logits again from the fp16 LM head (`experiments/top2.cu`) | +0.05 points with GPTQ | 0.2% (batch 1), 0.7% (batch 64) of a decode step |
| Batch 1 head margin 16 instead of 8 | KL 1.4e-3 to 8.2e-4, top-1 unchanged | 5% of a batch 1 step |

## 0o. Hard accuracy test, power cap, and two more rejected ideas (Modal L4, 19 December)

Nothing in `my_submission/` changed in this round. Logs: the newest `*_hard.log`, `*_next.log`, `*_next_fp8.log` in `notes/results/l4/`.

**Hard test** (`tools/hard_acc.py`): 11 kinds of input at batch 1 to 64, 34,752 positions, scored as in the official check. The
"noise floor" is the organizers' pipeline with our five kernels: exact math, only bf16 rounding differs.

| input | ours, top-1 | noise floor | ours, KL |
|---|---|---|---|
| plain text | 99.23% | 99.32% | 1.2e-3 |
| code | 99.59% | 99.44% | 1.0e-3 |
| numbers, csv, json | 99.62% | 99.06% | 9.0e-4 |
| 12 languages | 99.17% | 99.47% | 1.1e-3 |
| **text sampled at temperature 1.6** | **97.76%** | 98.61% | 1.9e-3 |
| **random tokens** | **97.49%** | 98.29% | 1.9e-3 |
| repeated patterns | 100% | 100% | 4.2e-5 |
| copy from far back | 99.50% | 97.91% | 2.7e-4 |
| chat markup | 99.97% | 99.79% | 2.8e-4 |
| mixed batches | 98.78% | 98.75% | 9.7e-4 |
| 4096-token prompts | 99.51% | 99.41% | 1.1e-3 |
| **all** | **99.13%** | **99.08%** | 9.6e-4 |

- Two inputs fall below the 98% limit. Both are text nobody writes, and exact math has only 0.3 to 0.6 points of room there itself.
- Every error is a near-tie: all 304 are at positions where the base model's best token leads by at most 0.5 logits. At the 24,782
  positions with a larger lead there is no error. A batch, not a whole input, can be lower (random tokens, batch 1: 96.88% of 192).
- What each approximation costs (all inputs, top-1 / KL): as it is 99.13% / 9.6e-4; LM head unquantized 99.23% / 8.1e-4; best
  2 logits again in fp16 99.23%; layers 0-3 unquantized 99.30%; all weights unquantized 99.53% / 5.4e-4. So the fp16 state and
  the int8 cache cost almost nothing; the int8 weights cost about 0.4 points.
- Batch 1: a head margin of 16 instead of 8 lowers KL from 2.6e-3 to 1.0e-3, with the same top-1. Margin 4: 6.7e-3.

**The L4 is always at its power cap** (`tools/probe_next.py power`). The cap is 72 W and the clock could reach 2040 MHz:

| load, repeated for 4 s | ms | clock |
|---|---|---|
| prefill 1 x 4096 | 133.7 | 1146 MHz |
| prefill 8 x 4096 | 859.7 | 1107 MHz |
| 20 matmuls 4096 x 1024 x 7168, real weights | 24.0 | 936 MHz |
| the same, all zeros | 15.7 | 1442 MHz |
| the same, real weights, slices of 1024 rows | 20.2 | 1186 MHz |

So under load, time is energy divided by 72 W. The same instructions run 1.53x faster on zeros, only because fewer bits switch.
Short runs mislead: timed alone, four slices of 1024 rows lose to one matmul of 4096 (4 x 0.258 against 0.811 ms, same log), but
under load they win by 1.19x. Matmul choices for prefill should be timed under load.

**Rejected:**

| idea | result |
|---|---|
| One level of Strassen-Winograd around cuBLAS | 7 half-size products alone are slower than one cuBLAS call (0.73 to 0.97x); with the sums 0.23 to 0.54x; error 3 to 6 times larger |
| FP8 prefill in some layers or matrices (simulated) | strict top-1 at every position 96.7 to 98.0% for any 4 layers, 96.5 to 97.3% for any one matrix kind; our bf16 noise floor is 99.0% |
| FP8 with the first token in bf16 | 94.1%, no better than 94.3% everywhere |

## 0n. Second L4 round: 12% faster end to end (Modal, 19 December)

Our five kernels already move 224 to 232 GB/s at large shapes and this L4 copies at about 233 GB/s (`tools/probe_ideas.py`), so
this round worked on the rest of the model. Logs: `notes/results/l4/20261219_*`.

**Adopted:**

| change | same result as before? | what it does |
|---|---|---|
| Last-layer cut | same math | Only the last token's logits are returned, so in the last layer the other tokens need keys and values only |
| Sliced prefill | same math | MLP and qkv projection + convolution run 1024 rows at a time through the same buffers, which stay in the 48 MB L2 |
| LM head at batch 1 | approximate | int4 scan of all 248,320 tokens, then int8 scores for every token within 8 logits of the best: 1.03 -> 0.60 ms |
| int8 key/value cache | approximate | One scale per 256-number vector, with our own attention kernels |
| gemm8tc | same weights | 16-wide tensor-core instruction, block split retuned, cuBLAS bf16 for output projections above batch 32 |

Slicing feeds the last 3 rows of each slice to the next one; convolution and state match the uncut run bit for bit
(`experiments/test_l4_decode.py`). cuBLAS may pick another kernel per slice, so logits are not bit-identical to the old ones.

Old commit (334d2ef) against new, alternating on one L4, median of 3 rounds (`tools/ab_l4.py`):

| scenario | old ms | new ms | gain |
|---|---|---|---|
| prefill 1 x 4096 | 125.548 | 116.518 | 1.078x |
| prefill 8 x 512 | 121.316 | 112.147 | 1.082x |
| prefill 8 x 4096 | 1020.270 | 936.714 | 1.089x |
| decode B=1, context 4096 (per step) | 4.100 | 3.585 | 1.144x |
| decode B=64, context 1024 (per step) | 14.147 | 11.894 | 1.189x |

Geometric mean 1.12x; peak memory 6.30 -> 5.85 GiB.

Full evaluation, all correct:

| end to end | baseline ms | ours ms | speedup |
|---|---|---|---|
| prefill 1 x 4096 | 649.81 | 105.49 | 6.03x |
| prefill 8 x 512 | 581.06 | 103.54 | 5.66x |
| prefill 8 x 4096 | 5063.23 | 914.78 | 5.58x |
| decode B=1 (per step) | 45.45 | 3.41 | 13.37x |
| decode B=64 (per step) | 67.93 | 11.46 | 5.94x |
| **geometric mean** | | | **6.85x** (was 6.04x) |

The baseline itself ran 1 to 6% slower than in the previous full run, so the 1.12x above is the fair size of the gain.
The five kernels did not get faster: 26.71x, 4.32x, 50.37x, 4.70x, 6.87x against 26.68x, 4.40x, 49.36x, 4.70x, 7.04x.

**Accuracy** (limits: top-1 98%, KL 1e-2):

| check | before | now |
|---|---|---|
| Development set, top-1 / KL | 99.47% / 9.9e-4 | 99.42% / 1.20e-3 |
| WikiText, batch 1 | 99.27% | 99.15% |
| WikiText, batch 2 (lowest) | 98.73% | 98.73% |
| WikiText, batches 8 to 64 | 99.29% | 99.29% |

Odd shapes, history independence, memory release and 64 x 4096 + 256 tokens pass. The kernels compile for sm_75, 80, 86, 89
and 90. The new code has run on the L4 only, not on a T4.

**Rejected after measuring:**

| idea | result | why not |
|---|---|---|
| FP8 tensor cores for prefill | cuBLASLt 1.60 to 2.18x faster per matmul | strict top-1 at every position 93.7%, KL 1.1e-2 (our bf16 noise floor: 99.0%, 3.0e-4) |
| FP8 on one side only | | 95.5 to 95.8% |
| int8 x int8 prefill matmul (`experiments/gemm88.cu`) | correct; 62.3 against 65.1 ms for all matmuls | 4% of matmul time for a top-1 of at most 98.0% at every position |
| int4 LM head without rescoring | | 89.5% top-1 |
| int3 LM head with rescoring | | same top-1 as int4, KL 7.4e-3 |
| Slicing the output projection | 8.50 against 6.57 ms | slower |
| Wider shared-memory loads in gemm8tc | batch 64: 6.01 against 5.38 ms | slower |

Left over: in prefill, 67 to 74% of the GPU time is still cuBLAS matmuls.

## 0m. First runs on an L4, the scoring GPU, and a new gdn_prefill kernel (Modal, 18 December)

L4 (sm_89), CUDA 13.0, torch 2.14.0, native bf16. Scored shapes from GDN_GPU_and_Scoring.pdf (`tools/l4_eval.py --quick`).
Logs are in `notes/results/l4/`.

**New kernel, `gdn_pipe_kernel`.** One block owns one head. State warps apply chunk n, helper warps compute the coefficients
of chunk n + 1 and load chunk n + 2, all in shared memory. Inputs are read once and there is no scratch buffer. Operands are
bf16 (`mma m16n8k16`). One sequence uses half-head blocks with eight helper warps, larger batches whole-head blocks with four.
GPUs below sm_80 keep the older kernels, because the new one has not run on a T4.

Same-run comparison, `tools/bench_pipe.py`, ms:

| shape | 4-token | two-pass tensor-core | single pass | used before | change |
|---|---|---|---|---|---|
| 64 x 512 | 12.727 | 6.872 | **3.049** | two-pass | 2.25x |
| 1 x 16384 | 7.007 | 6.018 | **2.026** | 4-token | 3.46x |
| 1 x 4096 | 1.526 | 1.370 | **0.490** | 4-token | 3.11x |
| 8 x 512 | 1.296 | 0.984 | **0.424** | two-pass | 2.32x |
| 8 x 4096 | 11.667 | 8.100 | **3.614** | two-pass | 2.24x |

Worst error over the check shapes and 18 real layers: o 3.6e-3, state 2.7e-3 (limit 1.5e-2).

What each step gave (64 x 512 / 1 x 16384, best variant, ms; the GPU ran hotter in the last run, so compare ratios there):

| step | 64 x 512 | 1 x 16384 |
|---|---|---|
| first version | 4.754 | 3.936 |
| rows rotated by 4 words in shared memory (an operand load hit one bank eight times) | 3.146 | 2.635 |
| Linv alone stays serial; Q K^T entries independent | 2.518 | 2.199 |
| inverse moved to the next step's first phase, fewer square roots | 2.494 | 2.181 |
| eight helper warps for half-head blocks | unchanged design | 2.026 (29% of the 4-token kernel, was 34%) |

Tried and dropped: two tiles per block (slower everywhere), rolled loops (slower, so instruction fetch is not the limit). The
first bf16 whole-head build failed with CUDA error 701 (too many registers for one SM); `__launch_bounds__` now prevents it.
At 64 x 512 removing all helper work saves only about 8%, with the 72 W power limit reached.

**Decode.** gemm8tc beats cuBLAS bf16 at every batch from 8 to 64 on the L4, so it is used up to 64 there (`tools/acc_tc8.py`;
batch 64: 11.28 against 12.36 ms per step at context 256). WikiText top-1 at batches 8 to 64: 99.29%, against 99.74% with cuBLAS.

**Results, all correct:**

| end to end | baseline | ours | speedup |
|---|---|---|---|
| prefill 1 x 4096 | 620.36 ms | 112.92 ms | 5.45x |
| prefill 8 x 512 | 561.81 | 105.07 | 5.32x |
| prefill 8 x 4096 | 4941.46 | 962.96 | 5.13x |
| decode B=1, context 4096 (per step) | 43.81 | 3.98 | 11.07x |
| decode B=64, context 1024 (per step) | 67.73 | 13.69 | 4.96x |

| kernel | shape | baseline ms | ours ms | speedup |
|---|---|---|---|---|
| gdn_prefill | 64 x 512 / 1 x 16384 | 112.987 / 92.770 | 2.643 / 1.582 | 42.75x / 58.64x |
| gdn_decode | 512 / 64 | 22.837 / 2.791 | 4.811 / 0.602 | 4.75x / 4.64x |
| gated_rmsnorm | 1048576 / 1024 | 37.642 / 0.0420 | 3.468 / 0.0092 | 10.85x / 4.56x |
| conv1d_prefill | 64 x 512 / 1 x 16384 | 96.500 / 48.346 | 3.612 / 1.840 | 26.72x / 26.27x |
| conv1d_decode | 512 / 64 | 1.567 / 0.132 | 0.276 / 0.039 | 5.69x / 3.39x |

Development set top-1 99.47%, KL 9.9e-4. Batch 1 on WikiText 99.27% (56 of 7680 wrong), batch 2 98.73%, the lowest figure
against the 98% limit. All odd shapes, memory release and history independence pass.

In prefill, 60 to 68% of the GPU time is now cuBLAS matmuls; gdn_prefill is 6 to 10%.

## 0c. fp16 tensor-core gdn_prefill on the T4 (`gpu-pending`, `tools/bench_tc16.py`, Kaggle T4, 2 December)

Chunks of 16 tokens, `mma.sync m16n8k8` in fp16 (sm_75 has no bf16 tensor cores). Correct everywhere: all CHECK and BENCH
shapes and all 18 real layers, o error 5e-4 to 1.3e-3 and S error 1e-4 to 4e-4 (limit 1.5e-2). Not yet in `main`.

| shape (B, T) | submitted | fp16 tensor-core | change |
|---|---|---|---|
| (1, 512) | 0.317 ms (8.20x) | 0.333 ms (7.83x) | 5% slower |
| (1, 4096) | 2.630 ms (7.34x) | 2.691 ms (7.03x) | 2% slower |
| (1, 16384) | 10.576 ms (7.65x) | 10.692 ms (7.49x) | 1% slower |
| (4, 2048) | 4.497 ms (8.04x) | 3.988 ms (8.93x) | **11% faster** |
| (8, 512) | 2.269 ms (7.99x) | 1.917 ms (9.36x) | **16% faster** |

Reading: with one sequence only 16 heads exist, and the serial walk over chunks dominates either way. With several
sequences the tensor cores pay off. A rule "tensor cores when B >= 4" (a batch-size rule like int8 at B <= 2, not input
detection) would raise the gdn_prefill kernel geomean by about 4% and cut the GDN part of 8x512 prefill by 16%.
**Wired in (2 December, Kaggle T4):** `gdn_lib.gdn_prefill_any` picks the tensor-core kernel for batches of 2 or more on
sm_75+ (solution slot and backbone). `tools/bench_threshold.py` (both kernels, same harness, all correct):

| B x T | 4-token | tensor-core | |
|---|---|---|---|
| 2 x 512 | 1.391 ms | 0.787 ms | +77% |
| 3 x 512 | 1.407 | 1.060 | +33% |
| 2 x 2048 | 3.280 | 2.350 | +40% |
| 3 x 2048 | 4.651 | 3.163 | +47% |
| 2 x 4096 | 6.608 | 4.391 | +50% |
| 5 x 777 | 2.932 | 2.228 | +32% |

So the threshold is 2. (One sequence stays on the 4-token kernel: the dedicated benchmark had it 1-5% faster there.)

`evaluate.py` with the kernel at B >= 4 (same run): **end to end 8.40x** (was 8.21x / 8.18x); prefill 1x4096 7.54x, 8x512
**8.27x** (was 7.75x); decode b1 9.86x, b32 8.09x. Kernels: 25.08x, 6.31x, gdn_prefill **7.35x** (was 7.19x), 5.28x, 7.95x.
Correctness: dev set top-1 99.77% (KL 6.7e-4); batch 1 99.23% (bf16) and 99.26% (fp16); all odd shapes pass; history
independence exact. The audit's "memory released" line shows the same 8,519,680 bytes as before, which is PyTorch's cuBLAS
workspace (section 0b).

Memory stress test with the final setting (batch >= 2): bytes kept after deleting the backbone 17,039,360 five times, the same as
plain PyTorch; 2220.6 MiB held after 20..120 random batches (no growth); 64x4096+256 peaks at 10.37 GiB. Prefill off the
published scenarios: 2x2048 8.08x, 3x333 8.18x, 4x512 7.51x, 16x256 8.08x, 64x33 9.17x (one sequence unchanged).

## 0l. Attention kernel and a wider batch-1 matmul: both adopted (Kaggle T4, 13 December)

**Attention (`attn_fa`, replaces the chunked attention of 0h).** One block handles 64 queries of one head and streams the keys
32 at a time up to the diagonal, with a running softmax in fp32 and the products on fp16 tensor cores, so the score matrix is
never stored. It is used for every prompt length where matmuls run in fp16 on sm_75+; with native bf16, PyTorch's flash
attention stays. Per layer it takes 3.86 ms at 1x4096 (PyTorch 8.76, chunked 6.60) and 1.34 ms at 8x512 (PyTorch 2.62). Error against fp32
2.4-2.6e-4 (chunked 4.1-4.6e-4). Raw numbers: `notes/results/t4_attn_fa.txt`.

Whole-model prefill, random order in one process, 30 rounds (`tools/ab_attn.py`), against what was used before at that length:

| B x T | before | now | speedup (middle half of rounds) |
|---|---|---|---|
| 1 x 4096 | 284.3 ms (chunked) | 267.6 ms | 1.060x (1.058-1.066) |
| 1 x 2048 | 142.3 (chunked) | 137.9 | 1.032x (1.027-1.038) |
| 2 x 2048 | 259.7 (chunked) | 250.4 | 1.037x (1.023-1.045) |
| 1 x 1024 | 73.2 (PyTorch) | 70.7 | 1.033x (1.030-1.038) |
| 4 x 1024 | 268.6 (PyTorch) | 263.7 | 1.019x (1.013-1.027) |
| 8 x 512 | 241.7 (PyTorch) | 239.1 | 1.011x (1.002-1.017) |

- 8x512 gains 2.6 ms, not the 7.7 ms that the single layers suggest. The reason was not found. A shorter A/B (8 rounds, fixed
  order) even showed 8x512 1.5% behind PyTorch, so that gain is small and uncertain.
- **What made the first version slow (9.8 ms at 1x4096):** rows in shared memory were 128 and 256 words apart, so the lanes of a
  warp hit the same bank. Rows of 132 and 264 words fixed it.

**Batch 1 (`gemv8`).** All matrices now use 8 warps per 32 outputs, each warp with an eighth of the inputs, instead of one or
four. The reads come closer to the T4's measured ceiling of 270 GB/s: GDN input 222 -> 236 GB/s, MLP down 162 -> 199, LM head 263 -> 270.
A whole step is **1.046x faster** (4.13 ms after; `tools/bench_b1.py`, log `notes/results/t4_gemv8_split.txt`). Fusing the norm, residual add and swiglu
into the matmuls gave another 0.8% of a step at best (about 0.2% end to end); not worth the extra kernels.

**Full checks on the final code** (batch-1 audit, `gpu_audit.py`, `evaluate.py`): evaluate top-1 0.9971, KL 8.96e-4; batch-1 audit 99.27%
in both modes (was 99.10% fp16, 99.23% bf16); odd shapes 99.42% (fp16) and 99.73% (bf16); history independence exact; only the
known "memory released" line (cuBLAS workspace) fails.

**End to end: 9.43x and 9.05x**, the same code on the two T4s of one session. The 9.05x GPU had just run 30 minutes of audits and
was slower in both prefill scenarios, for the baseline too (baseline 2872 against 2399 ms at 1x4096).

| scenario | cool GPU | GPU after the audits |
|---|---|---|
| prefill 1x4096 | 268.9 ms, 8.94x | 352.1 ms, 8.16x |
| prefill 8x512 | 243.9 ms, 8.98x | 309.0 ms, 8.22x |
| decode batch 1 | 3.95 ms, 10.25x | 3.96 ms, 10.17x |
| decode batch 32 | 9.96 ms, 9.64x | 10.20 ms, 9.83x |

Do not read 8.90x (0k) -> 9.43x as the gain of these two changes: GPUs and temperatures differ. The A/B runs above give
about +3% end to end (1.060, 1.011 and 1.046 on three of the four scenarios).

## 0k. Output projections stored [O, I]: adopted (`tools/ab_out.py`, Kaggle T4, 13 December)

The one cheap gain from 0j, in the whole model, old and new layout alternating in one process
(log: `notes/results/t4_out_layout.txt`):

| scenario | [I, O] | [O, I] | speedup |
|---|---|---|---|
| decode batch 32 | 9.616 ms | 9.477 ms | 1.013x (middle half of 20 rounds 1.013-1.014) |
| decode batch 17 | 8.280 ms | 8.171 ms | 1.011x |
| decode batch 64 | 14.160 ms | 14.215 ms | 0.996x |
| decode batch 1, 8; prefill 1x4096, 8x512 | | | no change |

- Worth about 0.3% end to end. The top-1 token was the same in every comparison. No extra memory.
- All checks pass (`tools/run_checks.sh`): evaluate top-1 0.9965, KL 8.96e-4; batch-1 audit 99.10% (fp16) and 99.23% (bf16);
  odd shapes 99.29% and 99.78%; history independence exact; only the known "memory released" line (cuBLAS workspace) fails.
- **This full run scored 8.90x, below the earlier 9.06x, although our times were equal or lower in all four scenarios**: 321.24,
  266.18, 4.20 and 9.95 ms against 330.87, 268.43, 4.21 and 10.12. The baseline ran faster this time (decode batch 1: 37.99 against
  41.06 ms). The score moves by about 2% between sessions, so a change of this size only shows in an A/B test.

## 0j. Every cuBLASLt algorithm for the fp16 matmuls: almost nothing left (`tools/bench_cublaslt.py`, Kaggle T4, 13 December)

All algorithms cuBLASLt offers for the five layer shapes (30-62 each: both weight layouts, row- and column-major, fp32 and
fp16 sums) against `x @ w`, interleaved, one weight matrix per layer. Two runs, log in `notes/results/t4_cublaslt.txt`:

| layer matmuls | best with fp32 sums | best with fp16 sums |
|---|---|---|
| decode batch 32 (4.9 ms) | 1.055-1.056x | 1.073x |
| prefill, 4096 rows | 1.025-1.032x | 1.011-1.029x |

- fp16 sums are at most about 2.5% faster than fp32 sums, so a T4 does not run fp32 sums at half rate. Not worth
  their 8-15 times larger error.
- The gain at batch 32 is in two shapes: 1024x2048 (out projections) 0.029 -> 0.022 ms, the first choice for weights stored
  [O, I], and 1024x3584 (MLP down) 0.044 -> 0.040 ms, the fourth choice for [I, O]. The others are within 4%.
- Everything together is worth about 1.3% end to end (9.06x -> about 9.2x, computed, not measured in the model). The log's
  decode projection assumed 7 ms of matmuls per step; these timings say 4.9 ms, which lowers it from 1.037x to about 1.027x.
- The layer matmuls read 995 MB in 4.9 ms, about 200 GB/s. Earlier stand-alone figures (about 7 ms) probably also counted the
  launch delay of each call.

## 0i. int8-weight GEMM on fp16 tensor cores for decode batches 3-16 (gemm8tc): adopted, all checks pass on the T4

`experiments/gemm8tc.cu` (appended to `gdn_kernels.cu`): reuses the gemv8 int8 weights (no extra memory), permutes k
inside each 16-wide chunk so a warp reads 128-byte lines, int8 -> fp16 with byte_perm + one exact fp16 subtraction,
mma m16n8k8, 8-warp blocks staging x in 128-input chunks, K split over blocks only when fewer than ~80 blocks.
`tools/bench_gemm8tc.py`, Kaggle T4, all matmuls of one decode step (first float-atomic version):

| batch | cuBLAS fp16 | gemm8tc |
|---|---|---|
| 8 | 9.60 ms | **6.08 ms (1.58x)** |
| 16 | 9.63 ms | **6.51 ms (1.48x)** |
| 32 | 9.49 ms | 8.74 ms (1.09x); LM head alone **1.28 against 2.10 ms** |
| 64 | 10.11 ms | 13.74 ms (slower) |

(First version with 4-warp blocks and the whole x slice staged was 0.57x at batch 32: one block per SM, latency-bound.)

**Determinism.** The first full check (3 December) failed *history independence* (largest logit difference 0.19 at
B=5 T=100 D=8): the split-K partials were added with float `atomicAdd`, whose order changes from run to run. A diagnostic
(three fresh backbones, same input) gave 0.0 with gemm8tc off and 0.29 with it on. Two fixes were measured:

| decode step, T4 | cuBLAS | float atomics (not reproducible) | per-split slices, fixed-order sum | **64-bit fixed-point integer atomics** |
|---|---|---|---|---|
| B=8 | 8.13-8.18 ms | 5.37 ms | 5.73-5.87 ms | **5.56 ms (1.47x)** |
| B=16 | 9.18-9.24 ms | 6.47 ms | 7.35-7.85 ms | **6.85 ms (1.35x)** |

Adopted: each partial is rounded to a multiple of 2^-30 (range +-8e9, far beyond any activation) and added with an integer
`atomicAdd`; integer addition does not depend on order, so the result is bit-identical on every run. Emulator: 6/6 cases
(2e-4 against the int8 reference), workspace left zero, second call bit-identical. The launcher also takes the workspace
size and never splits K beyond it.

**Threshold.** `tools/q8_threshold.py` (decode step, ms) moved the gemv8 / gemm8tc boundary from 4 to 2:

| batch | gemv8 | gemm8tc |
|---|---|---|
| 2 | 4.57 | 4.52-4.64 (tie, gemv8 kept) |
| 3 | 5.10 | **4.73** |
| 4 | 5.78 | **4.86** |

Rule in `gdn_backbone.py`: gemv8 for batches 1-2 (`Q8_MAX_B`), gemm8tc for every matmul at batches 3-16 (`TC8_MAX_B`),
and for the LM head up to batch 32 (`TC8_HEAD_MAX_B`), cuBLAS above.

**Accuracy** on WikiText (256-token prompts, 64 decoded tokens): batches of 8/16/32 (7,680 positions) cuBLAS top-1 0.9975,
KL 5.2e-4; gemm8tc **top-1 0.9932, KL 7.8e-4**. Batches of 2/3/4 (1,856 positions): gemv8 0.9957, gemm8tc 0.9968, KL 9.9e-4.

**Full checks, final version** (Kaggle T4, 3 December): `evaluate.py` correct, top-1 0.9977, KL 8.9e-4, **end to end
9.06x** (prefill 1x4096 8.17x, prefill 8x512 8.78x, decode 1 9.75x, decode 32 9.62x; the run before the fixes, with float
atomics and gemv8 to batch 4: 8.99x; the per-split version: 9.13x, noise level). Audit, fp16 and bf16: all odd shapes pass,
**history independence 0.00e+00**; the only flag is the known *memory released* 8,519,680 bytes, PyTorch's own cuBLAS
workspace (plain PyTorch control keeps the same). `robust.py`: 17,039,360 bytes kept five times (flat, as plain PyTorch),
2222.64 MiB flat over 120 batches, 64x4096+256 finite at 10.37 GiB peak; decode B=3 10.64x, B=4 10.94x (was 8.09x), B=8 10.26x, B=16 9.77x, B=32 11.13x.

## 0h. Chunked attention for long prompts: adopted from 2048 tokens, replaced in 0l (`tools/bench_attn*.py`, Kaggle T4)

`causal_attention` (now in `tools/chunked_attention.py`) (fp16 path only; GPUs with native bf16 keep PyTorch's kernel): query chunks of 256
tokens, each multiplied with the keys up to its end only (cuBLAS fp16), the 4 heads sharing a key head as one matmul,
softmax with fp32 accumulation. Exact in fp32 against SDPA on CPU; fp16 error 4.4e-4 against SDPA's 2.5e-4.
Stand-alone per layer: 1x4096 6.6 against 15.5 ms, 2x2048 3.4 against 4.2, 16x4096 101 against 138; slower at 512-1000.
Whole-model prefill, interleaved A/B in one process: 1x4096 +2.9%, 1x2048 +1.8%, 2x2048 +1.3%, 1024 and below +-0.
So it is used from T >= 2048. Full checks with it on (from 512): all pass, no leak (17,039,360 bytes, flat), peak 10.37 GiB,
end to end 8.52x on a GPU that ran about 20% slower than earlier sessions (baseline 3230 against 2672 ms at 1x4096).

## 0g. Profile, and weights stored transposed: adopted (`tools/profile_e2e.py`, `tools/bench_mm32.py`, Kaggle T4)

Profile (GPU kernel time per call): decode B=32 is 76% matmuls (11.2 ms), 23% our kernels; prefill 1x4096 is 46% matmuls,
33% our kernels (gdn_prefill 59 ms), 20% attention (PyTorch's memory-efficient kernel, 57 ms for 6 layers, about 4 TFLOP/s);
prefill 8x512 is 62% matmuls. At B=32 cuBLAS reached only 80-170 GB/s on the layer matrices. With the same weights stored
transposed ([I, O], `x @ w`) it picks other kernels: all matmuls of a B=32 step 11.08 -> 9.14 ms, B=64 12.04 -> 9.70 ms.
The backbone now stores every weight that way (no extra memory; the embedding lookup reads the transposed table).

| | before (8.40x run) | quick run | full run |
|---|---|---|---|
| **end to end** | 8.40x | **8.69x** | **8.53x** |
| prefill 1x4096 | 7.54x | 7.97x | 7.62x |
| prefill 8x512 | 8.27x | 8.61x | 8.31x |
| decode b1 | 9.86x | 9.36x | 9.48x |
| decode b32 | 8.09x (12.45 ms) | 8.87x (10.99 ms) | 8.84x (10.97 ms) |

Kernels unchanged (25.10, 6.47, 7.38, 5.28, 7.92). Correctness: dev set 99.71% (KL 7.2e-4); batch 1 99.23% (bf16) and
99.09% (fp16); odd shapes pass; history exact. `robust.py`: 17,039,360 bytes kept (as plain PyTorch), flat over 120
batches, peak 10.37 GiB; decode B=32 after 1000 steps 10.51x (was 9.36x), B=64 8.38x (was 7.45x).
Next lever seen in the profile: attention in long prefills (57 ms of 352 ms at 1x4096).

## 0f. Sequence-parallel prefill for one long sequence (idea 1): rejected on paper

Splitting one sequence into pieces needs, per piece, its local final state *and* its 128x128 transition (as much work as
the state itself), then a serial combine, then a re-run of every piece from its true start state for the outputs: 2-3x the
arithmetic. On the T4 one sequence already nearly fills the GPU. Measured per token: 0.75 us at 1x16384 against 0.59 us at
4x2048 (old kernel); tensor-core kernel 2.69 ms at 1x4096 against 3.99 ms for twice the tokens at 4x2048. So perfect
parallelism could gain at most ~1.3x, less than the extra work costs. It pays on large GPUs (many idle SMs), not on 40 SMs.

## 0e. int8 weights at decode batch 3 and 4 (idea C): adopted (`tools/bench_q8.py`, Kaggle T4)

`gemv8` (both kernels) now also takes 3 and 4 rows; at 4 rows x 3584 inputs, x needs 56 KB of shared memory, so the launcher
raises that kernel's limit (the T4 allows 64 KB). `Q8_MAX_B` in `gdn_backbone.py` went from 2 to 4. Emulator: exact layout,
error 6e-3 as at batch 1-2.

| decode step | fp16 (before) | int8 (now) |
|---|---|---|
| B = 3 | 7.57 ms | **4.96 ms** |
| B = 4 | 7.69 ms | **5.59 ms** |
| B = 2 / B = 5 | unchanged | unchanged |

Accuracy on WikiText batches of 3 and 4 (1792 positions): top-1 99.50% (9 wrong), KL 9.6e-4; with fp16 there 99.89%. Same
regime as batch 1 int8 (99.0-99.3%). The scored scenarios (batch 1 and 32) do not change. `tools/robust.py` afterwards:
no leak (17,039,360 bytes kept, as plain PyTorch; flat over 120 batches), decode B=3 **9.38x** (was 6.30x), B=4 **8.56x**
(was 6.53x), peak 10.37 GiB.

## 0d. gdn_decode with more blocks and wider loads (idea B): rejected (`tools/bench_decode.py`, Kaggle T4)

Two variants in `experiments/gdn_decode_v.cu` (emulator-exact): a head split over 4 blocks of 32 columns with the key rows
split over the threads (32 state values per thread instead of 128), with 4-byte (v1) or 16-byte (v2) loads.

| B | submitted | v1 | v2 |
|---|---|---|---|
| 1 | 0.0271 ms | 0.0279 | 0.0279 |
| 32 | 0.3359 | 0.3402 | 0.3461 |
| 256 | 2.5905 | 2.6549 | 2.6810 |

Both are 1-4% slower everywhere. At B = 256 the submitted kernel moves 537 MB in 2.59 ms, about 207 GB/s, close to what a T4
delivers in practice, so occupancy and load width were not the limit. Batch 1 is launch overhead, not work.

## 0b. Stress test of the final version (`tools/robust.py`, Kaggle T4)

- **No leak:** 5 backbones created and deleted keep 17,039,360 bytes every time, with no growth; plain PyTorch keeps exactly the
  same 2 x 8,519,680 bytes after one fp16 matmul and one CUDA graph, without any of our code. The audit's "memory released"
  failure is therefore PyTorch's own cuBLAS workspace. One backbone over 120 batches of random shape: 2220.62-2220.63 MiB throughout.
- **Largest allowed case** 64 x 4096 + 256: finite, 10.08 GiB peak with the base model loaded.
- **Sizes outside the published scenarios:** prefill 4.8x to 8.0x (4.8-5.5x for prompts of 1-100 tokens), decode 6.4x to 10.4x
  (6.4-7.0x at batch 3-16, 9.1-10.4x at batch 1-2, 9.4x at batch 32 after 1000 tokens, 7.5x at batch 64).
- **Rules scan:** no global settings, caching of results, patching, file access or evaluation data in `my_submission/`; the
  handout files are unchanged since the first commit.

## 0a. `main` after the second idea list (Kaggle T4, superseded by 0t)

**End to end 8.21x and 8.18x** (two runs; was 7.70x / 7.65x): prefill 7.61x and 7.75x, decode batch 1 **9.43x (4.21 ms, was 5.55)**,
batch 32 8.04x (12.35 ms). Kernels 25.10x, 6.31x, 7.19x, 5.28x, 7.94x, all correct. Accuracy: development set 99.71%; batch 1
99.00% (4,608 positions, fp16 mode) and 99.23% (7,680, forced bf16). Both audits pass except "memory released" (section 0).

| Idea | Result | Verdict |
|---|---|---|
| Int8 kernel split over four warps for small outputs | 0.090 -> 0.041 ms on 1024x3584 (fp16: 0.058) | **Merged: batch-1 decode 5.4 -> 4.2 ms** |
| Fused decode layer | 1-2% per step | **Merged** |
| Gate-decay restarts (adaptive, safe for any input) | correct; 3.3 -> 4.6 / 6.1 / 8.3 ms with 2 / 4 / 8 pieces | Rejected on T4; may help a larger GPU |
| Decay of real heads | after 512 tokens 30% of 1,152 head-sequences keep over half their state by decay alone; 55% are below 1e-3 | A fixed 6-8 chunk warmup is unsafe here |
| Int8 GEMM on fp16 tensor cores | batch 4: 7.8 -> 6.6 ms, batch 8: 8.3 -> 7.8, batch 16: 9.7 -> 11.6, batch 32: 12.4 -> 20.5 | Not merged; top-1 everywhere-int8 99.37% |
| W8A8 | 94.3% top-1 (CPU, 3,072 positions) | Rejected (kill rule 99.3%) |
| Mixed state, 25 / 50 / 75% of heads fp16, rest int8 | 98.97 / 99.46 / 99.90% (CPU, 2,048 positions) | Not worth it: about 1-3% at batch 32 |
| Keep/revert tile tuning | nothing above 1% | Current tiles kept |
| Compile for sm_75, 80, 86, 89, 90 | submission, int8 GEMM and restarts compile for all; tensor-core prefill for sm_80 and newer after a fix | Compiles; not run on newer GPUs |
| Neumann inverse | not tried | The 16x16 solve runs in parallel beforehand |

## 0. Kaggle run (later on 1 December, Tesla T4, torch 2.11; superseded by 0t)

| End to end | `main`, run 1 / 2 | fused decode layer (`gpu-pending`), run 1 / 2 |
|---|---|---|
| Prefill 1x4096 | 7.63x / 7.54x | 7.52x / 7.51x |
| Prefill 8x512 | 7.75x / 7.76x | 7.77x / 7.78x |
| Decode batch 1 | 7.49x / 7.37x (5.55 / 5.54 ms) | 7.39x / 7.35x (**5.43 / 5.43 ms**) |
| Decode batch 32 | 7.94x / 7.93x (12.40 / 12.43 ms) | 8.02x / 8.01x (**12.30 / 12.29 ms**) |
| Overall | 7.70x / 7.65x | 7.67x / 7.66x |

Kernels (`main`): conv1d_prefill 25.09x, conv1d_decode 6.18x, gdn_prefill 7.12x, gdn_decode 5.27x, gated_rmsnorm 7.94x; all correct.

Batch-1 accuracy of `main` (int8, 7,680 positions): **99.14%** in fp16 mode, **99.02% in forced bf16** (was 98.59% before the
fp16-logits fix); worst case 98.70% (one-token prompts, forced bf16). Development set 99.77%.

- **fp16-logits fix confirmed on a GPU** (bf16 emulated). Native bf16 hardware is still untested.
- **Fused decode layer:** compiles, correct (99.56% fp16 and 99.69% bf16 on the odd shapes, history independent), 1-2% faster per
  decode step, no visible change overall. Not merged.
- **Audit "memory released" failed** by 8,519,680 bytes. That is exactly PyTorch's default cuBLAS workspace (:4096:2:16:8 =
  8,320 KiB), so most likely PyTorch's own buffer on this torch version, not a leak. Not proven; `main` was not audited here.
- **Tensor-core prefill skipped itself:** a T4 has no bf16 tensor cores.
- Overall is 7.7x here against 8.00x on Colab: another machine, and a different PyTorch. Quote the GPU with any number.

## 1. Summary (1 December, superseded by 0t)

- **Submission-ready version: branch `main`**, folder `my_submission/`. **8.00x end to end on a T4** (two runs), all five kernels
  correct, all six PDFs match the code. It is checked out now.
- **New work: branch `gpu-pending`.** A fused decode layer, a tensor-core prefill and an int8 state. All pass tests on a CPU
  emulator. Only the fused layer has since run on a GPU (section 0); none is in the submission.
- **The bf16 accuracy problem has a likely fix.** On CPU, int8 in bf16 mode went from 98.89% to 99.41% top-1 (limit 98%).
- **Still the biggest risk:** native bf16 hardware has never been tested.

## 2. Results measured on a GPU (Colab T4)

| Version | End to end | Prefill 1x4096 | Prefill 8x512 | Decode b1 | Decode b32 |
|---|---|---|---|---|---|
| Start of the Colab session | 6.4x | 7.5x | 7.7x | 5.2x | 5.5x |
| + fused attention kernels | 6.9x | 8.1x | 8.3x | 5.8x | 5.9x |
| + deferred-write fp16 state | 7.4x | 8.1x | 8.3x | 5.9x | 7.7x |
| **+ int8 weights at batch 1-2 (`main`)** | **8.00x** | 8.07x | 8.34x | 7.88x | 7.73x |

Kernels: conv1d_prefill 25.05x, conv1d_decode 6.40x, gdn_prefill 8.31x, gdn_decode 5.32x, gated_rmsnorm 8.00x.

Accuracy of `main` on the T4: 99.77% on the development set; 99.14% at batch 1 (int8); 99.71% on 64 x 4096 + 256 real text
(measured just before int8, which that batch size does not use). Peak memory there: 9.9 GiB including the base model.
These ratios are inflated by the T4 emulating the baseline's bf16.

## 3. Every idea, and its verdict

Ideas from the screenshot:

| Idea | Status | Verdict |
|---|---|---|
| CUDA-graph decode, preallocated caches | In `main` | Keep |
| Merged projections (qkv/z/a/b, gate/up) | In `main` | Keep |
| Fused conv + SiLU, norm + gating | In `main` | Keep |
| gdn_decode: state in registers, one read, one write | In `main` | Keep |
| gdn_prefill in two passes | In `main`: coefficients in parallel, then the states chunk by chunk | Keep; the exact three-phase form suggested was not built |
| **Fused GDN decode layer** | Built on `gpu-pending`, emulator-verified | Measure on a GPU; small gain expected |
| Low-precision state | fp16 in `main`; int8 built and tested | **fp16 yes, int8 no** (section 4) |
| int8 weights, per-channel scales | Tested: 98.3% top-1 | **Rejected**; one scale per 64 weights (in `main`) instead |
| Persistent megakernel | Not built | Skip: the graph already removes launch cost on the host |
| Per-batch dispatch | Partly: int8 only at batch 1-2 | No autotuner built |

Other ideas:

| Idea | Status | Verdict |
|---|---|---|
| **Tensor-core prefill, 16-token chunks** | Built on `gpu-pending`, emulator-verified | **Most promising**; needs an L4/A100/H100 |
| Logits in fp16 everywhere | In `main` | Keep: the fix for bf16 mode |
| int8 recurrent state | Built as an option | Off |
| Low-rank / sketched state reads (simple SketchSSM/SPARE form) | Tested on CPU | **Rejected** |
| Parallel-in-time prefill | Numerics only | Not built; FlashQLA already does a form of it |
| int4 LM head | Tested on the T4: 90% | **Rejected** |
| Blockwise attention, memory preallocation | Tested on the T4 | No gain |
| Custom attention kernel | Built and adopted (0l) | 17 ms less at 1x4096 than the chunked version |

## 4. CPU experiments (`tools/cpu_accuracy.py`, raw output in `notes/results/`)

The harness runs the real model on CPU and reproduces the T4's KL values closely. Text: two papers saved on this PC.

| Weights and logits (6,144 positions) | Top-1 | KL |
|---|---|---|
| bf16 mode, bf16 logits (before the fix) | 99.25% | 7.6e-4 |
| **bf16 mode, fp16 logits (now)** | **99.79%** | 5.7e-4 |
| int8, bf16 mode, bf16 logits (before) | 98.89% | 1.6e-3 |
| **int8, bf16 mode, fp16 logits (now)** | **99.41%** | 1.3e-3 |
| int8, fp16 mode (T4) | 99.35% | 1.3e-3 |

| Decode state (2,048 positions, fp16 logits) | Top-1 | KL |
|---|---|---|
| fp32, fold every 9 | 99.61% | 5.7e-4 |
| **fp16, fold every 9 (`main`)** | **99.90%** | 5.8e-4 |
| int8, fold every 9 | 99.07% | 2.6e-3 |
| int8, fold every step | 97.12% (fails) | 9.3e-3 |
| int6 / int4, fold every 9 | 95.31% / 86.91% (fail) | 1.5e-2 / 9.0e-2 |

Finding worth presenting: folding every 9 steps instead of every step cuts the int8 state's errors about threefold.

| State read through a fixed basis (768 positions) | Top-1 | KL |
|---|---|---|
| full (128) | 99.48% | 5.5e-4 |
| rank 96 for q | 96.09% (fails) | 8.2e-3 |
| rank 64 for q | 92.19% (fails) | 2.4e-2 |
| rank 32 for q | 88.67% (fails) | 6.4e-2 |

This was a plain PCA basis from little text. The published methods are more careful, so this rejects the simple version only.
Samples of 768-2,048 positions separate large effects, not differences of a few tenths of a percent.

## 5. New kernels on `gpu-pending` (emulator-verified only)

`experiments/emu.h` and `emu.py` compile the real `.cu` files with g++ and run GPU threads as fibers. The kernels already
proven on the GPU give the right answers on it. It checks correctness, **not** speed and not whether nvcc accepts the code.

| Kernel | What it does | Emulator result |
|---|---|---|
| `gdn_layer` | conv step + recurrence + gated norm in one launch (everything is local to a head) | same as the three separate kernels (5e-7, last-bit); conv and base state bit-identical |
| `gdn_prefill_tc` | prefill on bf16 tensor cores, S^T kept as 16 accumulators that are directly the next matmul's operand | error 2.8e-3 to 4.1e-3 against a 1.5e-2 limit (T = 1 to 300, two batch sizes, one hard case) |
| int8 state | `STATE_BITS=8` | error 6.6e-3 against fp16's 8.5e-4 |

Risks: nvcc may reject something; the assembly instruction was emulated, not executed; the tensor-core version reads more
memory than it should and has no prefetching yet. It is wired into nothing until it is measured.

## 6. How good is this? (from published work)

- **Strong:** decode. Deferred writes plus fp16 gave 1.30x at batch 32 end to end.
- **Weak:** `gdn_prefill` on modern GPUs. FlashQLA reports 0.127 ms for this exact shape on an H200; a rough scaling puts ours
  1.4-2.4x behind there. The tensor-core kernel is the answer to that.
- **Not new, so credit it:** deferred writes and folding (DeltaLog arXiv:2608.15533, ReplaySSM arXiv:2610.13778), 16-bit logs,
  fp16 states, context-parallel prefill (FlashQLA).
- **Ours, as far as I found:** per-column state scaling, layers folding in different phases, one CUDA graph for it all, and the
  XOR-slot shuffle. This was a search, not a full survey: say "our design", not "first".

## 8. Not done (1 December, superseded: the L4 runs are in 0m to 0t)

- The tensor-core prefill has not run on any GPU (it needs sm_80 or newer); Kaggle offers only T4s.
- Kernel timings inside the five kernel PDFs are from the earlier T4 runs.
- No presentation slides, megakernel or autotuner.
- Native bf16 is untested; the CPU result above is strong evidence, not proof.
