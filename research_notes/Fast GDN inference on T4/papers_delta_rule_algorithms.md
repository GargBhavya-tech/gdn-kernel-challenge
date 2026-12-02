# Fast inference algorithms and kernels for Gated DeltaNet / delta-rule models (papers, 2024-2026)

Scope note: Research date 2026-12-02. Most 2026 items are arXiv preprints (not peer reviewed). All speedups are the authors' own numbers. None of these papers ran on a T4 or any sm_75 GPU; the T4 notes are my inferences. Several PDFs could not be text-extracted (no poppler here), so a few details come from abstracts or HTML pages only. Where that is the case it is flagged.

Our context: Qwen3.5-0.8B, 18 GDN + 6 attention layers, head dim 128, 16 GDN heads. GDN state per sequence = 18 x 16 x 128 x 128 = 4.7M elements = 9.4 MB in fp16 (18.9 MB in fp32). At 320 GB/s, one fp16 read+write of all GDN state per token costs about 59 us per sequence. Bounding arithmetic only; no source.

## 1. Chunked/parallel delta-rule algorithms (WY, UT transform, chunkwise, context parallel, newer variants)

### Takeaway
The base algorithm is still Yang et al.'s WY/UT chunkwise form: per chunk T = (I - tril(diag(beta)KK^T,-1))^-1 diag(beta), solved by forward substitution, then W=TK, U=TV. Every later prefill paper (Gated DeltaNet, FlashQLA) builds on it. The newest prefill work, FlashQLA (Nov 2026), gets 1.7-3.1x over FLA through fusion, factoring the gate out of the triangular inverse, and intra-GPU context parallelism. These are Hopper/Blackwell TileLang kernels, but the algebraic tricks carry over to other GPUs.

### Cited Findings
- **DeltaNet chunkwise WY (Yang, Wang, Zhang, Shen, Kim; arXiv 2406.06484, NeurIPS 2024).** The compact WY representation for products of Householder matrices avoids materializing per-step matrix states, so chunkwise parallel linear attention extends to the delta rule. Complexity is O(LCd + Ld^2) with O(L/C) sequential steps. — [Yang et al. 2024](https://arxiv.org/html/2406.06484v4)
- UT-transform form: T = (I - tril(Diag(beta)KK^T, -1))^-1 Diag(beta); W = TK, U = TV. The lower-triangular inverse is done by forward substitution, and most ops become tensor-core matmuls. Hidden states are recomputed in the backward pass. — [Yang et al. 2024](https://arxiv.org/html/2406.06484v4)
- Kernel benchmark: Triton chunkwise vs. recurrent kernels at d=2048, batch x seqlen = 16384, head dims 64/128/256. The speedup grows with sequence length and head dim (more parallelism, tensor cores). The recurrent Triton kernel is about 2x faster than Schlag et al.'s original CUDA kernel. Exact multipliers are only in a figure and could not be extracted. The GPU is not stated for the kernel benchmark; H100 is used for the training-throughput figure. Typical chunk size C is 64 or 128. — [Yang et al. 2024](https://arxiv.org/html/2406.06484v4)
- Stability: L2-normalized keys with beta in (0,1) keep the eigenvalues of (I - beta k k^T) in the unit range. — [Yang et al. 2024](https://arxiv.org/html/2406.06484v4)
- **Gated DeltaNet (arXiv 2412.06464, Dec 2024, ICLR 2025).** The gating term only multiplies (intermediate) variables elementwise and leaves the matmul structure unchanged, so the WY chunkwise algorithm extends to GDN with tensor cores. — [Gated DeltaNet PDF](https://arxiv.org/pdf/2412.06464v1)
- **FlashQLA (Alibaba / Zhejiang Univ., arXiv 2611.32039, 24 Nov 2026).** Methods:
  - Fuses the chunk-local ops (KK^T plus the WY triangular solve) into one kernel, and fuses recurrence with output per partition.
  - Factors the gate out of the triangular inverse (A = Gamma A' Gamma^-1, where A' is gate-independent).
  - Accumulates the transition additively, with the cumulative matrix in FP32 and the update matmul in low precision.
  - Intra-card context parallelism: sequence partitions are joined by affine boundary summaries.
  - "Decay-aware preparation" truncates the rollout for heads with strong decay (tolerance e^-10).
  - Auto-CP picks the partition length with a latency model and can turn CP off.
  — [FlashQLA HTML](https://arxiv.org/html/2611.32039)
- FlashQLA results:
  - Single GPU forward: 1.7-3.1x over FLA at 8K-32K tokens.
  - Backward: up to 4.4x.
  - Gains are largest at small batch / long sequence, where FLA slows down as the number of sequences drops.
  - Breakdown at H=16, 1M tokens: kernels alone 1.45x; plus intra-card CP 2.81x; plus decay-aware prep 3.67x.
  - Real model at TP8: 3.25-3.56x forward, but only about 5% end-to-end TTFT gain.
  - Implementation is TileLang with warp specialization. The paper does not name the GPU in the text read.
  — [FlashQLA HTML](https://arxiv.org/html/2611.32039)
- The official FlashQLA repo describes fused TileLang kernels for Hopper and Blackwell and claims 2-3x forward / 2x backward over FLA Triton for GDN chunked prefill. — [QwenLM/FlashQLA GitHub](https://github.com/QwenLM/FlashQLA)
- **MSInfer tech report (arXiv 2607.16831, MLSys 2026 FlashInfer contest, B200).** AI-assisted GDN kernel optimization. Official 1.58x speedup, about 9.3 us decode and 239 us prefill average latency. Search-snippet level only; I did not read the paper. — [arXiv 2607.16831](https://arxiv.org/abs/2607.16831)
- **Gated DeltaNet-2 (arXiv 2605.22791)** decouples erase and write. This is an architecture change and was not investigated. — [PDF](https://arxiv.org/pdf/2605.22791)

### Inferences
- T4 portability:
  - Chunk-local WY/UT with forward substitution: portable. fp16 mma.sync m16n8k8 exists on sm_75, and our chunk-16 TC prefill already follows this pattern.
  - FlashQLA's gate factorization (A = Gamma A' Gamma^-1): portable pure algebra. It lets the gate-free KK^T/inverse be computed once, with the gate applied as diagonal scaling. With no bf16 on T4, overflow risk in Gamma^-1 must be watched: exp of the negative cumulative log-gate can exceed fp16 range within a chunk. Keep those scalings in fp32, or use a small chunk (16), or re-center per chunk.
  - FP32 cumulative transition with low-precision update matmuls: portable, and it matches our fp16-matmul / fp32-accumulate style.
  - Intra-GPU context parallelism (split one long sequence into P partitions, compute local states from zero in parallel, fix up with affine summaries): the most relevant idea for our batch-1 prefill. On 40 SMs, with 16 heads x 18 layers, one sequence gives only 16 head-blocks per layer, under half the SMs. Splitting the sequence 2-4 ways would fill the GPU. The cost is an extra state-correction pass, about one dk x dk by dk x dv matmul per partition per head.
  - Decay-aware truncation is approximate (tolerance e^-10). Probably harmless for KL <= 1e-2, but it is input-dependent work skipping, so check whether it counts as "input detection" under our rules.
- Warp specialization, TMA, and WGMMA as used in FlashQLA/TileLang are Hopper features. T4 needs cp.async-free double buffering (cp.async is sm_80+). Use plain ld.global with register prefetch.

### Gaps
- No numeric chunkwise-vs-recurrent speedups for Yang 2024 (figure only), and the GPU is not stated.
- FlashQLA's chunk size C and exact GPU are not given in the text read; the details are in an external blog.
- No paper reports any delta-rule kernel on Turing/T4 or on fp16-only hardware.
- The listed paper names "SPARE" and "On State Reduction in Linear Attention" ([arXiv 2602.04852](https://arxiv.org/pdf/2602.04852)) were not investigated. I found no source for "SPARE" as a delta-rule kernel in my searches.

## 2. Decode-time tricks for the recurrent state (deferred updates, low-rank/sparse, quantization, compression)

### Takeaway
2026 converged on one idea: stop writing the full state every token. Variants:
- DeltaLog: keep a dense base plus a log of rank-1 factors, merging every M=8 steps. Up to 1.86x kernel speedup.
- ReplaySSM: keep a checkpoint plus a buffer of inputs, flushing every L=16. 1.46-1.80x kernel, 1.20-1.47x end-to-end.
- SketchSSM: exact writes, approximate reads from a low-rank sketch. 5x GDN kernel speedup at small accuracy cost.

These are all large-batch (64-512) results, and DeltaLog warns its gains shrink at small batch. Our "deferred fp16 state with up to 8 pending rank-1 updates" is essentially DeltaLog/ReplaySSM, which validates the design. Note that both papers store value-side factors or the base in FP32 for accuracy. On state quantization the literature is split: 8-bit is near-lossless with care (LeapQuant per-window) but naive per-step INT8 can degrade at long horizons.

### Cited Findings
- **DeltaLog (Lin, Sun, Sun; arXiv 2608.15533, 16 Aug 2026).** Method:
  - The state is a dense base S-bar plus a bounded log of rank-1 updates. Most steps append; periodic merges fold the log into the base.
  - For GDN each record is (k_t, beta_t (v_t - k_t^T S_{t-1})), so the delta-rule correction is computed before appending. Each record also stores one FP32 log-decay per head.
  - Logical state: S_t = D(l)S-bar + sum_i D(l - Lambda_i) K_i U_i^T.
  - The dense base is still read every step; only writes are deferred.
  — [DeltaLog abstract](https://arxiv.org/abs/2608.15533), [DeltaLog HTML](https://arxiv.org/html/2608.15533)
- DeltaLog settings:
  - GDN merge interval M=8 (7 appends then 1 merge). For KDA, M=4.
  - Precision: key factors BF16, value factors FP32 "to limit cancellation error on the correction path", base state FP32.
  — [DeltaLog HTML](https://arxiv.org/html/2608.15533)
- DeltaLog results:
  - GDN kernel speedup vs FLA: 1.34-1.60x on H200, 1.69-1.86x on RTX 4090, at B in {64..512}.
  - Up to 7.83x lower state-write traffic and 1.64x lower total DRAM traffic.
  - End-to-end TPOT on H200: 1.08-1.20x for a GDN MoE model.
  - No results for B=1-8. The authors say small batches or small states give less opportunity, and replay/metadata overhead can offset the savings.
  — [DeltaLog HTML](https://arxiv.org/html/2608.15533), [search summary of PDF](https://arxiv.org/pdf/2608.15533)
- **ReplaySSM (Liou, Dao + NVIDIA; arXiv 2610.13778, Oct 2026).** Method:
  - The state is a checkpoint plus a buffer of the last L inputs. Non-flush steps compute the output from checkpoint + buffer without writing the state; flush every L.
  - For GDN, each record stores a correction u_t computed from the reconstructed state rather than raw v_t.
  - With a low-precision state, it caches v_t and recomputes corrections from the high-precision state at flush, which keeps low-precision error out of the recurrence.
  - Exact "up to floating-point differences". The dominant state traffic is "roughly halved".
  — [ReplaySSM HTML](https://arxiv.org/html/2610.13778)
- ReplaySSM results:
  - Setup: H100 for the 4B models, B300 for the 120B-class models. FP32 state. Main results at batch 256, L=16; sweeps over batch 1-512.
  - SSM kernel 1.46-1.80x, whole decode step 1.20-1.47x over tuned vLLM.
  - Separating read precision from recurrence precision: on Qwen3.5-4B at 128K, NVFP4 reads with an FP32 recurrence cut KL from 0.136 to 0.0038.
  - Accuracy cost (GPQA-Diamond): a shared NVFP4+SR checkpoint loses 13.05 points; NVFP4 reads with an FP16+SR (stochastic rounding) recurrence lose 2.36 points.
  — [ReplaySSM HTML](https://arxiv.org/html/2610.13778)
- **SketchSSM (Kwon, Shin, Kim, Keutzer, S. Kim, J. W. Lee; arXiv 2609.33051, Oct 2026).** Method:
  - Writes stay exact. Reads are approximated: at each flush (W=16), the state is multiplied by a fixed, offline-calibrated query basis into a sketch. Between flushes, outputs combine sketch columns with query-dependent coefficients.
  - The delta-rule erase is folded into the transition M_t = (I - beta k k^T) D_t, and the effective query is computed with an adapted WY representation, exactly and without reading the state.
  - Calibration uses WikiText-2.
  — [SketchSSM HTML](https://arxiv.org/html/2609.33051)
- SketchSSM results:
  - At mean rank 8: about 9.4-10.7x less state traffic, and the average matches FP32 on MATH-500/AIME25/GPQA/LCB.
  - At rank 4: 11.8-12.8x less traffic, at most 2.4 points average drop. RULER at 16K stays within 0.4 points.
  - GDN kernel 5.02x over Standard and 3.43x over ReplaySSM at batch 512 on B300. End-to-end up to 2.77x (Mamba-2 model).
  — [SketchSSM HTML](https://arxiv.org/html/2609.33051), [sketchssm PyPI](https://pypi.org/project/sketchssm/0.1.15/)
- **FPGA persistent-state decode accelerator (arXiv 2603.05931).** Keeps the state on-chip: 63 us/token, 4.5x faster than an H100 PCIe GPU reference. This confirms decode is state-bandwidth bound. Search-snippet level only. — [arXiv 2603.05931](https://arxiv.org/pdf/2603.05931)
- **LeapQuant (Pan, Xi, ..., Song Han, Keutzer, Stoica; arXiv 2609.38166, Sep-Nov 2026).** Training-free 8-bit state quantization for GDN/KDA:
  - Quantizes once per window, with in-window updates kept high precision.
  - "Compensator tokens" keep the largest outliers in high precision.
  - Residual smoothing before quantization.
  - Results: near-lossless vs FP32 on Qwen/Kimi/GLM models; 2.05-3.70x kernel and 1.47x end-to-end speedups on B200, RTX PRO 6000, and RTX 5090.
  — [LeapQuant abstract](https://arxiv.org/abs/2609.38166)
- **DAMP (arXiv 2608.27513).** Uniform INT8/FP8 state quantization already degrades complex reasoning; INT4/NVFP4 collapses it. Quantization error propagates through the recurrence. Search-snippet level. — [DAMP](https://arxiv.org/pdf/2608.27513)
- **"When Dynamic Scaling Fails" (Y. Jiang; arXiv 2610.15139, Oct 2026, NeurIPS 2026 workshop).**
  - A per-step quantizer inside the recurrence compounds error: "INT4 that leaves synthetic recall perfectly intact at the start destroys it a thousand steps later."
  - Scale-state feedback is the failure mode, and plain persistent scaling beat the outlier-aware schemes.
  - Group-wise INT4 is worth no more than dropping the state at 32K.
  - Recommendation: report the decode horizon at which a bit-width is certified.
  — [arXiv 2610.15139](https://arxiv.org/abs/2610.15139)
- Search snippet: that paper's NIAH table shows GDN-2B at INT8 matching unquantized at short horizons but dropping at the longest (0.08 vs 0.75). Unverified detail. — [PDF](https://arxiv.org/pdf/2610.15139)
- **LinQuant (arXiv 2610.39418).** FP32 state carried between chunks, with reads consuming an INT8 copy (one scale per head x value channel). Perplexity-only evaluation; snippet level. Also related: [Low-Bit GDN Recurrent-State Quantization (arXiv 2610.39931)](https://arxiv.org/pdf/2610.39931), not read. — [LinQuant](https://arxiv.org/pdf/2610.39418)

### Inferences
- Our deferred design already matches DeltaLog (M=8, rank-1 log). Possible improvements:
  - **Increase the pending window to 16** (ReplaySSM and SketchSSM use 16). Write traffic per token drops by about another 2x. The read cost grows because each step must apply up to 15 pending rank-1 terms to q: a dot of q with 15 keys plus 15 axpys on a 128-vector, which is tiny compared with reading 128x128. On T4 at batch 1-4 this is likely a net win if the base read dominates. Test it.
  - **ReplaySSM-style "store v, recompute correction at flush"** vs. DeltaLog-style "store the correction u_t computed at append". The papers differ on which is more accurate in low precision. DeltaLog stores u in FP32. ReplaySSM recomputes from the high-precision state, keeping low-precision error out of the recurrence. If our pending u vectors are fp16, try fp32 u (128 floats per head per pending step, cheap). That may let the base go lower precision with KL still inside budget.
  - **Split read precision from recurrence precision** (ReplaySSM). The full state could be read as int8/fp8-like (int8 with per-row scale on T4) while flushes recompute in fp32/fp16. This is the most promising quantization pattern: a 2x read-bandwidth cut with error kept out of the recurrence. The caveat is DAMP and Jiang, where naive per-step INT8 degrades reasoning at long horizons. Our check (top-1 >= 98%, KL <= 1e-2) is probably short-horizon, but validate on the longest prompts in the test set.
- **SketchSSM is calibration-based and approximate.** Possible conflicts with our rules:
  - An offline basis is not "caching results across calls" or "weight pruning", but it adds learned/calibrated parameters. Needs a rules check.
  - At rank 8 the accuracy cost was about 0 on reasoning, but KL <= 1e-2 against the reference is a stricter, per-token measure. Risky.
  - It reduces reads, which the deferred-write designs do not. At batch <= 4 on T4, where the base read is the bottleneck, it is the only paper idea that attacks the read.
- **None of the deferred-update papers show small-batch wins.** DeltaLog says gains shrink. On T4 at B=1, our per-token state traffic is about 9.4 MB fp16 read plus a write amortized over 8. That is about 30-35 us, which may be under the weight-read cost at int8 (0.8B params is about 0.8 GB, about 2.5 ms per token). So at B=1 the state is a small fraction of decode time and weights dominate. The state matters more at B=32, where our b32 decode is 10.99 ms.

### Gaps
- No paper evaluates fp16 (non-bf16) state storage specifically; most use FP32 state. ReplaySSM's FP16+SR recurrence result (−2.36 GPQA with NVFP4 reads) is the closest.
- I did not get ReplaySSM's batch-1 to batch-8 sweep numbers (beyond character 100k of the HTML).
- LeapQuant kernel details (per-head vs. per-row scales, window size) were not read beyond the abstract.
- "Low-rank state updates" as a separate idea (beyond the rank-1 log) and sparse state updates: I found no dedicated GDN paper.

## 3. Speculative / multi-token decoding for hybrid linear-attention models

### Takeaway
Verifying k draft tokens through GDN layers is essentially a mini chunked prefill. The 2026 line of work avoids per-position state snapshots:
- Compute all draft outputs with one WY/triangular solve (TreeWY), or a Neumann-series closed form for trees (Twig).
- Keep candidate updates as factors, and materialize only the accepted state at commit (Twig, SpecLA, TreeWY, ReplaySSM's pointer-move rollback).

Reported gains are 1.7x end-to-end for a pure GDN model (SpecLA, H100) and up to 4.72x for Qwen3.5 hybrids with tree drafts (Twig, A100/GB10). All need a drafter (EAGLE/MTP), which a 0.8B model may lack.

### Cited Findings
- **TreeWY (S. M. Ghantasala; arXiv 2608.20961, Aug/Oct 2026).** A tree-structured WY transform of the gated delta rule computes every draft node's output with one triangular solve. On commit it rebuilds only the accepted state from a small pseudo-value matrix, with no per-node snapshots.
  - Tested on Qwen3.5 35B and 397B.
  - Acceptance length essentially unchanged.
  - Where memory is not the bottleneck it costs "a few percent". Wide trees are "not yet a throughput win".
  - Linked implementation is chain-only.
  — [TreeWY abstract](https://arxiv.org/abs/2608.20961), [vLLM RFC #3855](https://github.com/vllm-project/vllm-torchtpu/issues/3855)
- **Twig (L. Wang et al., Nanjing Univ. + Ant Group etc.; arXiv 2608.01651, Nov 2026, submitted to HPCA 2027).** Method:
  - A closed-form all-node parallel verification using a tree factorization of the gated delta recurrence, with a finite Neumann series for the tree correction.
  - One committed state per request, with candidate updates stored as factors.
  — [Twig HTML](https://arxiv.org/html/2608.01651)
- Twig results:
  - Linear-attention verification 3.4-7.7x over the serial verifier on Qwen3.5-9B (A100 B=1: 3.4x; B=16: 7.5x; GB10 5.0-7.7x).
  - Transient state memory 82-99x smaller (4.7 GB to 57 MB for a 100-node tree).
  - End-to-end up to 4.72x over autoregressive decoding (geomean 2.74x) and 1.26x geomean over the best tree baseline.
  - Batches 1, 4, 8. Models include Qwen3.5-4B/9B/27B/122B.
  — [Twig HTML](https://arxiv.org/html/2608.01651)
- **SpecLA (Z. Wang et al.; arXiv 2607.16673, Jul 2026).** Topology-aware chain/tree verification kernels, compact factors stored during verification to recover the accepted state, confidence pruning, and an EAGLE-style drafter. Up to 1.70x end-to-end over autoregressive decoding for GDN-1.3B on one H100. — [SpecLA abstract](https://arxiv.org/abs/2607.16673)
- **ReplaySSM with speculative decoding.** Rollback becomes a buffer-pointer move, and verification computes outputs without materializing intermediate states. 1.85x / 2.10x the throughput of vLLM speculative decoding on 120B-class models at batch 512. — [ReplaySSM HTML](https://arxiv.org/html/2610.13778)
- **Deferred masked commit (vLLM RFC).** A side-effect-free verify pass with no state writes, then an on-device masked state commit after rejection sampling, for GDN/KDA. — [vLLM-torchtpu RFC #3855](https://github.com/vllm-project/vllm-torchtpu/issues/3855). Also [vLLM tpu-inference PR #3178](https://github.com/vllm-project/tpu-inference/pull/3178) (open; Mamba/GDN rollback for MTP).
- Earlier: "The Mamba in the Llama" (NeurIPS 2024) did hardware-aware speculative decoding for linear-RNN hybrids using a single cached RNN state. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/723933067ad315269b620bc0d2c05cba-Paper-Conference.pdf)
- H-Spec (arXiv 2609.24197): parallel speculative decoding without a drafter-side KV cache. Not read. — [H-Spec](https://arxiv.org/pdf/2609.24197)

### Inferences
- Our setup already holds pending rank-1 updates, so verification is structurally cheap: run the k draft tokens as a small chunk (WY over k <= 8), append their factors to the pending log, and on rejection truncate the log pointer (ReplaySSM-style). This works on T4 because the chunk solve is small and the fp16 TC path already exists.
- Spec decode only helps if the challenge allows a drafter and it does not count as caching or input detection. Qwen3.5 ships an MTP head (implied by the vLLM MTP rollback PR, which targets these hybrids), but its use in a "naive PyTorch baseline" comparison is a rules question. Output must still match the reference top-1 >= 98%. Greedy spec decoding is exact in principle, but fp16 chunk-vs-recurrent differences could flip argmax ties.
- At B=1 on a bandwidth-bound T4, verifying 4 tokens costs about the same weight read as 1. That is where spec decoding gives most, if the acceptance rate is decent.

### Gaps
- TreeWY's throughput numbers and GPUs were not extractable (PDF only, no text tool).
- No paper on spec decoding for sub-1B hybrids or on Turing GPUs.
- Whether Qwen3.5-0.8B has an MTP head was not verified from a primary source.

## 4. Hybrid models (Qwen3-Next / Qwen3.5: GDN + gated attention) inference efficiency

### Takeaway
Qwen3.5-family hybrids are now the standard testbed. ReplaySSM (Qwen3.5-4B/122B), Twig (Qwen3.5-4B to 122B), TreeWY (Qwen3.5-35B/397B), and DeltaLog/FlashQLA/SketchSSM (newer Qwen GDN MoEs) all evaluate on them. But all of these are large-batch or large-model server results on H100/H200/B300/A100.

### Cited Findings
- ReplaySSM evaluates Qwen3.5-4B and Qwen3.5-122B-A10B (GDN layers). The 1.20-1.47x decode-step gains include these. — [ReplaySSM HTML](https://arxiv.org/html/2610.13778)
- Twig uses Qwen3.5-4B/9B/27B/122B-A10B for tree speculative decoding. — [Twig HTML](https://arxiv.org/html/2608.01651)
- DeltaLog end-to-end: 1.08-1.20x TPOT on a GDN hybrid MoE (the paper calls it "Qwen3.6-35B-A3B") on H200, M=8. — [DeltaLog HTML](https://arxiv.org/html/2608.15533)
- FlashQLA on a Qwen GDN model at TP8: 3.25-3.56x prefill-kernel speedup but only about 5% TTFT gain. Kernel wins shrink end to end once attention and MLP dominate. — [FlashQLA HTML](https://arxiv.org/html/2611.32039)

### Inferences
- The FlashQLA observation (big GDN kernel win, about 5% TTFT) suggests that on our model, GDN prefill may already not be the bottleneck. Profile the 6 attention layers plus the MLPs before more GDN prefill work.

### Gaps
- I did not fetch a Qwen3-Next or Qwen3.5 technical report or blog on inference efficiency, so architecture specifics (gated attention details, MTP heads) are not sourced here.
- Model names in some papers ("Qwen3.6", "Qwen3.8") could not be cross-checked.

## 5. Small-batch decode efficiency (state read/write bandwidth bound)

### Takeaway
Decode with linear attention is state-bandwidth bound (FPGA paper: 4.5x over H100 by keeping the state on-chip). But published GPU gains from deferred writes are measured at B >= 64, and DeltaLog says small batches benefit less. For B=1-4 the only read-reducing idea is SketchSSM (approximate) or lower-precision reads (ReplaySSM/LeapQuant).

### Cited Findings
- DeltaLog: no B=1-8 results; small batch/state leaves less opportunity, and overheads can offset savings. — [DeltaLog HTML](https://arxiv.org/html/2608.15533)
- ReplaySSM sweeps batch 1-512, but the main gains are reported at 256. — [ReplaySSM HTML](https://arxiv.org/html/2610.13778)
- Twig at B=1 (A100): 3.4x verification-kernel speedup. Spec decoding is the main small-batch lever in the literature. — [Twig HTML](https://arxiv.org/html/2608.01651)
- FPGA persistent on-chip state: 63 us/token, 4.5x vs H100 PCIe. — [arXiv 2603.05931](https://arxiv.org/pdf/2603.05931)
- MSInfer reports about 9.3 us GDN decode latency on B200 (contest workload). — [arXiv 2607.16831](https://arxiv.org/abs/2607.16831)

### Inferences
- **T4 on-chip residency.** At B=1, the 18-layer fp16 GDN state is 9.4 MB, while T4 L2 is 4 MB and smem is 64 KB per SM (2.5 MB total), so the full state cannot stay on-chip. Per layer, though, the state is 16 x 128 x 128 x 2 B = 512 KB, which fits in L2. This only matters if one kernel touches a layer's state twice (read for output, then write) without L2 eviction; it is already handled if read+update is fused.
- **Ranked T4 options from this literature:**
  1. Pending window 8 to 16, with fp32 pending u-factors (DeltaLog/ReplaySSM). Low risk.
  2. Int8 read copy of the state with fp16/fp32 recurrence (ReplaySSM read/recurrence split, LinQuant). Medium risk to KL.
  3. Chunk-WY verification for speculative / MTP decoding, if allowed by the rules.
  4. Intra-GPU context parallelism for batch-1 long prefill (FlashQLA) to fill 40 SMs.
  5. Gate factoring out of the UT inverse (FlashQLA) for fewer ops in the chunk-16 prefill, with fp32 care for exp scaling since T4 has no bf16.
  6. SketchSSM: highest payoff but approximate, calibration-based, and needs a rules check.

### Gaps
- No published small-batch (B <= 4) GDN decode numbers on consumer or older GPUs. The RTX 4090 in DeltaLog is the closest, at B >= 64.
- No source quantifies the state's share of total decode time for a sub-1B hybrid. Measure this locally.
