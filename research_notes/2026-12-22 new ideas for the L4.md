# New ideas for the L4 (22 December 2026)

Idea 1 was measured and rejected, ideas 2 and 4 were adopted, ideas 3 and 5 rejected; idea 6 is not built or measured. "Estimate" means arithmetic from the logs in `notes/results/l4/`.
Papers are preprints, read through their HTML versions, some of them partly through summaries. Start point: 7.35x end to end.

## Where time is left

| Scenario | Limit | Largest parts |
|---|---|---|
| Prefill (3 of 5 scenarios) | energy: 72 W cap, about 1.1 of 2.04 GHz | cuBLAS bf16 matmuls, about 70% |
| Decode, batch 1 | bytes of weights | `gemv8` 2.23 of 3.24 ms |
| Decode, batch 64 | bytes of state and weights | `gdn_layer` 3.79, `gemm8tc` 4.76 of 11.36 ms |

A gain of g in one scenario changes the score by g^(1/5), a gain in all prefills by g^(3/5).

## Ideas, in the order to try them

### 1. Weights that switch fewer bits (prefill): REJECTED after measuring

Result (`tools/probe_power.py`, `modal run modal_l4.py --steps power`, log `notes/results/l4/*_power.log`). Speed against the real
weights under constant load, all runs at the 72 W cap:

| weights | MLP in | MLP out | prefill 1 x 4096 | top-1 | KL |
|---|---|---|---|---|---|
| now (8 significant bits) | 1 | 1 | 100.2 ms | 99.77% | 5.7e-4 |
| 6 bits | 1.019x | 1.017x | 1.009x | 99.41% | 1.0e-3 |
| 5 bits | 1.025x | 1.024x | 1.015x | 98.47% | 2.2e-3 |
| 4 bits | 1.038x | 1.024x | 1.021x | 96.97% | 7.5e-3 |
| neurons or hidden dimensions reordered | 0.998 to 1.002x | 0.998 to 1.005x | - | same math | |
| weights zero | 1.232x | 1.204x | - | - | - |
| weights and inputs zero | 1.407x | 1.407x | - | - | - |

- The kill rule was 3% on the MLP matmul at 5 bits: it gave 2.5%. 5 bits would raise the score by 0.9% and cost 1.3 points of top-1.
- Values do change the clock (1347 to 1902 MHz), but most of that needs zeros, not fewer mantissa bits. Order does not matter.
- Accuracy: plain rounding, no GPTQ, last token of 3,072 WikiText windows of 128 tokens. Not comparable with the hard test.

The reasoning before the test:
- Our log: the same matmuls take 24.0 ms on real weights and 15.7 ms on zeros, because the L4 is at its power cap.
- arXiv 2409.18324 (A100, GEMM): power moves by up to 38% with the values. Zeroed low bits, fewer distinct values and sorted
  matrices all lower it. Its GPUs were not capped, so run time did not change there. Ours is capped, so it should.
- arXiv 2002.05293 (simulated accelerator): reordering weight rows for small Hamming distance keeps the result and saves energy.
- a. Lossless: permute the 3,584 MLP neurons (rows of gate and up, columns of down) so that neighbours look alike.
- b. Lossy: round bf16 weights to 5 or 6 significant bits (of 8) with the GPTQ code we have. Same cuBLAS call, same format.
  About 6 bits should have an error like our int8 weights. FP8 has 4, and FP8 on one side already failed (95.5 to 95.8% strict).
- Estimate: matmuls 1.08x faster would give prefill 1.05x and the score 1.03x. The 1.08x is a guess; 1.53x is the ceiling.
- Kill rule: under constant load, less than 3% on the MLP matmul at 5 bits.

### 2. 10-bit state (decode, batch 64): ADOPTED

Result: 1.079x at batch 64, KL slightly higher, top-1 unchanged (REPORT.md 0s). The estimate before building it:
- Three values per 32-bit word: 172 instead of 256 bytes per 128 values. State read per step: about 604 to 406 MB.
- Estimate: 0.87 ms of 11.4, 1.08x in this scenario, score 1.015x. More unpacking work may eat some of it.
- Our int8 state with a fold every 9 steps: KL 2.6e-3 against 5.8e-4. Errors 4 times smaller should make the extra KL about 16
  times smaller. arXiv 2611.38968 (Qwen3.5-0.8B) finds plain int8 states nearly free on text, but on the 4B model they break
  long reasoning, so int8 stays rejected.
- If 10 bits lose accuracy: directional rounding from arXiv 2610.15709 costs no extra storage.

### 3. int4 scan and int8 rescoring for the LM head at batch 64: REJECTED

Result: the scan alone saves only 0.25 ms, multiplications are the limit (REPORT.md 0t). The estimate before building it:
- The head takes 1.30 ms and reads 254 MB. We already do the two-step version at batch 1.
- Estimate: 0.5 ms, 1.045x in this scenario, score 1.009x. Depends on how many rows 64 sequences need rescored together.
- HawkBearPig/dgpp issue 69: 4 bits prune nothing if the bound must be a proof; 6 bits do. Ours is a margin, not a proof.

### 4. The same head in prefill at batch 1: ADOPTED

Result: 1.015x on prefill 1 x 4096 (REPORT.md 0t).
- The profile shows an fp16 cuBLAS gemv of 2.17 ms for the last token; `head4` needs about 0.57 ms.
- Estimate: 1.6% of prefill 1 x 4096, score 1.003x. Small, but the kernel exists.

### 5. Mixed 6- and 8-bit weights (decode, batch 1): REJECTED

Result: the best mix tested loses 0.7 points of top-1 (REPORT.md 0u). The estimate before the test:
- 6 bits in the layers that tolerate it, 8 in the others. Estimate for half the bytes: 0.28 ms, 1.09x, score 1.017x.
- Highest accuracy risk: int8 weights already cost most of our margin.

### 6. FP8 matmuls with the outliers kept in bf16 (prefill, long shot)
- FP8 matmuls are 1.6 to 2.2x faster but failed on accuracy. Not tried: GPTQ for the FP8 weights together with a small bf16
  matmul for the worst activation channels. SharQ (arXiv 2606.26587) does the like for FP4 and recovers 43 to 63% of the loss.
- Estimate if matmuls end up 1.3x faster: prefill 1.19x, score 1.11x. Most likely outcome: still fails.

## Checked and not worth it

| Idea | Why |
|---|---|
| Compressible CUDA memory | On an RTX 5080: decode flat, prompts 2 to 4% slower (jesdga95/basalt issue 2804) |
| Low-rank shared-basis state (arXiv 2612.02307) | 9x smaller, but batch-64 decode speed equal to dense |
| State error feedback (arXiv 2611.38968) | The residual is another state to read and write every step |
| Faster exact products (Strassen, Winograd) | Strassen already lost here; no practical GPU result found |
| cuDNN linear attention (arXiv 2611.36424) | Ideas for `gdn_prefill`, which is only about 10% of prefill 1 x 4096; Blackwell only |

## Accuracy budget

Ideas 1b, 2, 3, 5 and 6 all spend the same budget. We are at 99.42% on the development set, but text at temperature 1.6 (97.91%) and
random tokens (97.64%) are already below 98%. Test every change alone and then together with `tools/hard_acc.py`.
