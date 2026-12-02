# Fast small-batch LLM inference on NVIDIA T4 (sm_75): matmuls, quantized weights, attention

Research date: 2026-12-02. Budget-limited pass (about 16 tool calls). Several PDF sources (Citadel T4 microbenchmark paper, Yan et al. IPDPS'20 Turing HGEMM paper) could not be text-extracted in this session; claims that depend on them are marked as gaps. Items under "Inferences" are my reasoning or recalled background, not sourced facts.

Our context (from the assignment): Qwen3.5-0.8B (hidden 1024, MLP 3584, vocab 248320, tied LM head), custom CUDA backbone on T4. Decode b32: matmuls 9.1 ms/step (76% of step) with cuBLAS fp16. Decode b1-4: own int8 weight-only GEMV (bf16 scale per 64 weights), about 4.2 ms/token. Own int8 tensor-core GEMM lost to cuBLAS fp16 at b32 (20.5 vs 12.4 ms). W8A8 failed accuracy (94.3% top-1). Gates: top-1 >= 98%, mean KL <= 1e-2.

## 1. Best int8/int4 weight-only GEMV/GEMM kernels that run on sm_75, and how they dequantize

### Takeaway
The strongest concrete lead is vLLM's Turing port of Marlin (merged 2025-12-16), which runs W4A16 (GPTQ/AWQ) and W4A8-int8 on T4/2080 Ti using m16n8k8 issued twice per k16 step, synchronous global-to-shared loads (no cp.async on Turing) and an fp16 accumulator; on a 2080 Ti it is about 3x faster than torch fp16 at m=1 for 4096x4096 and keeps its edge through small/medium batch, while dequant+cuBLAS wins at large M. llama.cpp has int8 tensor-core MMQ gated at CC 7.5, so its quantized matmuls also use Turing tensor cores.

### Cited Findings
- vLLM PR #29901 "Marlin support for Turing (sm75)" (opened 2025-12-02, merged 2025-12-16) adds dense and MoE Marlin for sm_75, naming 2080 Ti and T4 — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- Implementation in that PR: Turing has no cp.async, so global->shared copies are synchronous loads/stores; Turing has mma m16n8k8 but not m16n8k16, so the kernel issues m16n8k8 twice to emulate m16n8k16 — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- The PR uses an FP16 accumulator on Turing only, stating FP32 accumulation halves MMA throughput on Turing; the author argues intermediate overflow is unlikely if the final result does not overflow. No accuracy measurements are reported in the PR — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- Supported on Turing: weights GPTQ, AWQ, FP8, NVFP4 (MXFP4 excluded because it needs bf16 activations, which Turing lacks); activations FP16, plus INT8 activations for GPTQ/AWQ only — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- 2080 Ti benchmarks in the PR (units not stated; plausibly ms), n=k=4096, m=1: torch fp16 0.0612, marlin-w4a16 0.0205, marlin-w4a8-int8 0.0212 (GPTQ channelwise). Group-128: marlin-w4a16 0.0212 vs exllamav2 GPTQ 0.0257. At m=4096, the GPTQ path (dequantize + cuBLAS for m>8) is faster: 1.61 vs Marlin 2.18 — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- A commenter on the PR reported Qwen3-Next AWQ still failing on Tesla T10 with a torch.compile BF16 error after Marlin loaded (shows bf16 leaks are the common Turing failure mode) — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- Upstream IST-DASLab Marlin targets Ampere (sm_80) — [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin)
- Marlin design (Ampere original): weights streamed global->shared with async copies and pipelined prefetch, weight loads bypass L2 to keep L2 for activations/outputs, scales fetched only when a tile enters a new group, multi-buffer shared-memory circular queue, register double-buffering of A fragments and quantized B fragments — [Red Hat Developer, 2024-04-17](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)
- Marlin "striped" partitioning: one CTA per SM, M/N partitioned uniformly, K non-uniformly so every CTA gets equal work (stream-K-like); partial results reduced in global memory with locks; in decode the output fits in L2, so reductions are cheap — [Red Hat Developer](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)
- Marlin reaches near-ideal (~3.87x theoretical for 4-bit + group scales) speedup up to batch ~16-32; the reasoning is that speedup holds while fewer than ~25-50 tensor-core MACs happen per 4-bit weight given FLOP:byte ratios of ~100-200. Kernel comparison was run on an A10 — [Red Hat Developer](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)
- llama.cpp PR #7676 "CUDA: use tensor cores for MMQ" added int8 tensor-core MMQ for legacy quants with a CC 7.5 (Turing) gate for the int8 MMA path; #7860 extended it to q4_K/q5_K/q6_K; #8062 optimized it (and exposed `ldmatrix` to load 16-byte instead of 4-byte blocks); #8075 made MMQ the default over cuBLAS on those GPUs — [llama.cpp #7676 commit mirror](https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/1f0dabda8d5c131f9d4632aa41de74317cdd61fb); [llama.cpp PR #8062](https://github.com/ggml-org/llama.cpp/pull/8062)
- llama.cpp #8062 numbers are only for RTX 3090/4090 (llama 8B, pp2048): MMQ vs FP16 cuBLAS on 3090 is 1.2-1.7x faster at batch 128 for several quants but 0.7-0.9x at batch 1024-2048 — [llama.cpp PR #8062](https://github.com/ggml-org/llama.cpp/pull/8062)
- exllama/exllamav2's large-batch path calls cublasHgemm with fp16 accumulation (vs PyTorch fp16 GEMM accumulating in fp32); the Marlin issue thread notes fp16 accumulation may not always be safe — [IST-DASLab/marlin issue #2](https://github.com/IST-DASLab/marlin/issues/2)
- ExLlamaV2 is archived; development continues in ExLlamaV3 — [exllamav2 README](https://raw.githubusercontent.com/turboderp-org/exllamav2/master/README.md)
- GemLite (mobiusml, now dropbox/gemlite) is a Triton library; its GEMV kernel targets M==1, splits activations into 1D chunks, uses tl.sum and atomic-add accumulation; "RevSplit-K" doubles work per program to cut scale/zero loads and is its best batch-1 option; bitpacking adapted from GPTQ Triton V2. No T4 numbers found — [gemlite](https://github.com/mobiusml/gemlite)
- On an L4 (Ada, not Turing), batch-1 decode of 7-8B models: bf16 62.32 ms/step, bnb-nf4 59.36, AutoAWQ+Marlin 45.24, GPTQ+ExLlamaV2 17.36 ms/step — common quantized paths miss the expected ~4x weight-traffic reduction (arXiv 2605.30571, 2026-05-28) — [Memory-Bound but Not Bandwidth-Limited](https://arxiv.org/abs/2605.30571)
- A blog post reports INT4 was not faster on a 2080 Ti; the author speculated the CUTLASS fused-dequant template was not compiled for sm_75 (hypothesis only) — [ai-muninn blog](https://ai-muninn.com/en/blog/why-4bit-isnt-faster-on-2080ti)
- Fast int4 -> fp16 conversion work (FasterTransformer MoE quantization) is from Kim, Henry, Fahim, Awadalla, "Who Says Elephants Can't Run", arXiv 2211.10017 (2022-11) — the abstract did not describe the conversion; the paper reports up to 26x throughput for MoE with 4-bit expert weights — [arXiv 2211.10017](https://arxiv.org/abs/2211.10017)

### Inferences
- Bandwidth check on the 2080 Ti numbers (assuming ms): fp16 4096x4096 = 33.5 MB in 61.2 us = ~548 GB/s (~89% of 616 GB/s); Marlin int4 = ~8.4 MB in 20.5 us = ~410 GB/s effective (~67%). So the Turing Marlin port gets about 3x end-to-end on a single 4096^2 layer, not the full 4x, likely because of synchronous loads (no cp.async) and launch/tail overheads.
- Our matrices are much smaller (1024x3584, 3584x1024). A 1024x3584 int4 matrix is ~1.8 MB; at ~250 GB/s that is ~7 us, so launch and tail effects dominate. Fusing (gate+up in one kernel, many projections per launch, CUDA graphs) matters as much as the dequant trick.
- Dequant trick (background knowledge, not verified this session; check against Marlin's `dequant()` in marlin_cuda_kernel.cu): for int4 -> fp16, one `lop3.b32` with mask 0x000f000f (and 0x00f000f0) ORs the nibbles into the mantissa of fp16 constant 0x6400 (=1024.0), giving two halves of 1024+q (or 1024+16q); then one `sub.f16x2`/`fma.f16x2` removes the bias (and folds the zero point and the 1/16). For int8 -> fp16, `prmt.b32` places bytes into 0x6400-style halves (magic 0x64806480 for signed int8 with bias 1152), then one subtract. The offline weight shuffle interleaves nibbles so one 32-bit load feeds two fp16x2 registers matching the mma B-fragment layout. This removes all int->float conversion instructions (I2F), which are slow.
- Turing has `ldmatrix` (sm_75+) and `mma.sync.m16n8k8.f16`, plus `mma.sync.m8n8k16.s8` (int8) and `m8n8k32.s4`; it lacks `cp.async`, `m16n8k16`, and bf16. Bf16 scales therefore need conversion on sm_75 (or store scales as fp16).
- For our b32 decode, a Marlin-style W4A16 or W8A16 kernel with fp16 mma is the most promising route to beat cuBLAS fp16: our earlier int8 TC GEMM likely lost because (a) it used int8 activations or slow dequant, (b) it lacked a stream-K/striped partition so 40 SMs were underused on skinny shapes, or (c) it did not pipeline loads. Marlin at b32 sits right at its "near-ideal" boundary (16-32).

### Gaps
- No measured T4 numbers for Marlin-Turing, exllamav2, AWQ, TensorRT-LLM weight-only, bitsandbytes, QServe, LUT-GEMM or FLUTE were found. TensorRT-LLM / FasterTransformer sm_75 status, QServe (Ampere+ target) and LUT-GEMM/FLUTE on Turing were not checked within budget.
- llama.cpp MMVQ (dp4a) T4 bandwidth figures and the exact int8 mma shape used on Turing (m8n8k16 vs emulated m16n8k16) were not found in the PRs; need to read `mma.cuh` directly.
- Accuracy of Marlin's fp16 accumulator on Turing was not reported.

## 2. How close skinny GEMMs get to T4's 320 GB/s, and the layouts/tiling that do it

### Takeaway
No source in this pass gave a measured percentage of 320 GB/s for a skinny GEMM on T4. The best-documented structure is Marlin's: one CTA per SM, stream-K-like striped K splitting with an L2-resident global reduction, deep prefetch queues and L2-bypassing weight loads. On slower-memory GPUs, batch-1 decode is close to bandwidth-bound (L4 hits ~81% of its analytic memory floor), so CUDA graphs help little there.

### Cited Findings
- T4 spec: 8.1 TFLOPS fp32, 65 TFLOPS "FP16/FP32 mixed precision", 130 TOPS int8, 260 TOPS int4, 320 GB/s GDDR6, 70 W — [NVIDIA T4 product page](https://www.nvidia.com/en-gb/data-center/tesla-t4)
- Stream-K-like striped partitioning, one CTA per SM, L2-resident partial-sum reduction — [Red Hat Developer on Marlin](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)
- On bandwidth-poor GPUs, decode reaches a high fraction of the memory floor (L4: ~81% for Qwen-2.5-7B at ctx 2048; H100: 27%); CUDA graphs give 1.259x on H100 but only 1.028x on L4 — [arXiv 2605.30571](https://arxiv.org/abs/2605.30571)
- Turing microbenchmark study (Jia et al., Citadel, 2019) covers T4 memory hierarchy, tensor-core throughput and clock throttling under power/thermal limits — [arXiv 1903.07486](https://arxiv.org/abs/1903.07486); [GTC 2019 S9839 slides](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9839-discovering-the-turing-t4-gpu-architecture-with-microbenchmarks.pdf)
- A Turing HGEMM paper (Yan et al., IPDPS'20) reports average 1.73x (RTX 2070) and 1.46x (T4) over cuBLAS for its HGEMM implementation (from a search snippet; full text not extracted) — [Yan et al. IPDPS'20](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf)

### Inferences
- Rough budget for our model: total fp16 weights for 0.8B params ~1.6 GB, of which the tied LM head is 248320 x 1024 x 2 B = ~508 MB. At 320 GB/s, the pure fp16 floor is ~5 ms/step; at a realistic ~260-280 GB/s it is ~6 ms. Our 9.1 ms (all matmuls, b32) means ~176 GB/s effective, i.e. ~55% of peak, so there is headroom even in fp16 and a lot more with int8 (floor ~2.5-3 ms) or int4 (~1.3-1.6 ms).
- At b32, compute is not negligible: ~2 x 0.8e9 x 32 = ~51 GFLOP per step. At 65 TFLOPS peak that is ~0.8 ms; at a realistic sustained 25-40 TFLOPS on a 70 W, clock-throttled T4 it is ~1.3-2 ms. So W4A16 at b32 would be roughly balanced between memory and tensor-core time; dequant ALU cost must stay small (the lop3 trick matters).
- The LM head (~1/3 of bytes) is the single biggest target: it is a 248320 x 1024 skinny GEMM; it parallelizes over N easily (no split-K needed) and quantizing it to int8 with per-row or per-64 scales typically keeps logits accurate, but must be validated against the KL gate.
- For K=1024 layers, split-K is rarely needed (N alone gives enough CTAs); for the down projection (K=3584, N=1024), split-K or stream-K across 40 SMs helps fill the GPU.
- T4 clocks drop under its 70 W cap; benchmark with sustained load and report median, since short benchmarks can over-state throughput.

### Gaps
- No measured T4 GEMV bandwidth (percent of 320 GB/s) for any public kernel was found in this pass. The Citadel paper likely has a measured T4 DRAM bandwidth figure but its PDF was not extractable here.
- Warp specialization on Turing: no source found (Turing lacks the async-copy/TMA hardware that makes it pay off on Ampere/Hopper).

## 3. W8A8 / SmoothQuant / fp16-accumulate tricks on Turing for b8-64 decode

### Takeaway
On Turing, the practical win is weight-only quantization with fp16 activations and (optionally) fp16 accumulation; W8A8 int8 activations are supported by Marlin-Turing only for GPTQ/AWQ and our own W8A8 test already failed accuracy. FP16 accumulation is a real speed lever on GeForce Turing (vLLM says FP32 accumulate halves MMA throughput), but whether T4 is likewise limited is not confirmed by any source found.

### Cited Findings
- Marlin-Turing uses FP16 accumulators because FP32 accumulation halves MMA throughput on Turing (benchmarked on 2080 Ti) — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- Marlin-Turing w4a8-int8 at m=1 on 2080 Ti was not faster than w4a16 (0.0212 vs 0.0205) — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- T4's spec lists 65 TFLOPS "mixed precision (FP16/FP32)" without stating the accumulate rate separately — [NVIDIA T4 product page](https://www.nvidia.com/en-gb/data-center/tesla-t4)
- exllamav2 uses fp16-accumulate cublasHgemm; the Marlin issue thread warns this may not always be safe — [IST-DASLab/marlin issue #2](https://github.com/IST-DASLab/marlin/issues/2)
- FP16 vs FP32 accumulate on an RTX 4090 (Ada GeForce): 330.3 vs 165.2 TFLOPS; PyTorch issue asks to use CUBLAS_COMPUTE_16F when reduced-precision reduction is allowed — [PyTorch issue #123157](https://github.com/pytorch/pytorch/issues/123157)
- Counterexample: on Jetson Thor, FP16 compute was slower than FP32 (43.77 vs 67.36 TFLOP/s) — [NVIDIA forum](https://forums.developer.nvidia.com/t/conditions-on-nvjet-kernels-on-jetson-thor/350319)

### Inferences
- Background (unverified this session): the half-rate FP32-accumulate limitation is a GeForce product restriction; datacenter parts (T4) were generally believed to run fp32-accumulate HMMA at full rate, consistent with the "65 TFLOPS mixed precision" spec. If that holds, CUBLAS_COMPUTE_16F gives little on T4 at b32. This is cheap to test: one cublasGemmEx/cublasLtMatmul call with CUBLAS_COMPUTE_16F vs CUBLAS_COMPUTE_32F on our exact shapes.
- Even at full rate, b32 decode is mostly memory-bound, so the accumulator type matters less than weight bytes. Fp16 accumulate is mainly useful inside a custom W4/W8A16 kernel to cut register pressure (half the accumulator registers) which allows larger tiles.
- Accuracy risk of fp16 accumulation is mainly for K=3584 (down proj) and large-magnitude activations; a safe middle ground is fp16 accumulate inside a k-chunk (e.g. 256-512) then add into fp32 — this costs little and bounds error.
- Given W8A8 gave 94.3% top-1, likely causes are activation outliers in a few channels (the problem SmoothQuant addresses by moving scale into weights) and GDN/attention-sensitive projections. If W8A8 is retried, SmoothQuant-style per-channel migration (alpha ~0.5) plus per-token activation scales, and keeping sensitive layers (LM head, out_proj, down_proj) at A16, are the standard fixes. But weight-only int8/int4 is the lower-risk path to the 98% / KL 1e-2 gate.

### Gaps
- No T4 measurement of CUBLAS_COMPUTE_16F vs 32F was found; no source confirms the T4 fp32-accumulate rate.
- No SmoothQuant accuracy numbers on a sub-1B model were gathered in this pass.

## 4. Attention on Turing: FlashAttention ports, xformers, SDPA, head dim 256

### Takeaway
Official FlashAttention-2 does not support Turing; the community flash-attention-turing (ssiu) port supports only head dims 64/96/128, and is up to 2.19x faster than PyTorch's attention (which on Turing dispatches to xformers memory-efficient attention) on T4 forward. No Turing FA kernel for head dim 256 was found, so for hd=256 the fallback options are PyTorch's memory-efficient kernel, FlashAttention 1.x, or our own chunked cuBLAS / custom kernel.

### Cited Findings
- FlashAttention-2 mainline targets Ampere, Ada, Hopper; README points Turing users to flash-attention-turing; earlier README said to use FlashAttention 1.x for Turing (T4, RTX 2080) — [Dao-AILab/flash-attention README](https://github.com/dao-ailab/flash-attention)
- FlashAttention-2 supports head dims up to 256 on supported architectures — [Dao-AILab/flash-attention README](https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/README.md)
- flash-attention-turing (ssiu): head dims 64, 96, 128; forward and backward; causal, GQA, varlen; no dropout, local mask or KV cache. T4 forward up to 2.19x (non-causal) and 1.95x (causal) faster than PyTorch attention, which on Turing uses xformers memory-efficient attention; forward reaches up to 66% of compute throughput on long sequences. Tested CUDA 12.4, PyTorch 2.8.0/2.5.1 — [ssiu/flash-attention-turing](https://github.com/ssiu/flash-attention-turing)
- flash-attn-legacy (sirCamp) ports FA2 to Pascal/Volta (V100/P100); no Turing or hd256 claim seen — [flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy)

### Inferences
- With hd=256, the S = QK^T tile per warp is large and register/shared-memory limits on Turing (64 KB smem per SM max carve-out, 64K registers) make an FA-style kernel hard to tile; that likely explains why ports stop at 128. A practical hd=256 approach on T4 is to split the head dimension into two 128-wide halves for QK^T accumulation (sum of two partial dot products) and keep O in two 128-wide accumulators, or stay with the current chunked cuBLAS attention for prefill (already +2.9% at 4096 per our commit log).
- For decode (1 query per sequence, b32), attention is a KV-cache read problem: a split-KV (flash-decoding) kernel that reads fp16 K/V once and parallelizes over sequence chunks will hit memory bandwidth; tensor cores are only useful when GQA groups several query heads per KV head (pack the query heads of a group into the M dimension of m16n8k8).
- Qwen3.5 mixes Gated DeltaNet layers with a few full-attention layers, so attention is a small share of step time at short context; check profiles before investing.

### Gaps
- No T4 benchmark for head dim 256 of any attention kernel (xformers, SDPA mem-efficient, FA1, FlashInfer) was found. FlashInfer sm_75 status and llama.cpp FA-for-Turing (its mma/wmma FA kernels) were not checked within budget.

## 5. cuBLAS / cuBLASLt tuning on T4

### Takeaway
Little T4-specific published guidance was found. The actionable steps are empirical: use cublasLtMatmulAlgoGetHeuristic with a large requestedAlgoCount and time each candidate on the exact shapes (and workspace size), compare CUBLAS_COMPUTE_16F vs 32F, and try layout/transpose variants, since heuristics are tuned for typical shapes not 32 x 1024 x 248320.

### Cited Findings
- Yan et al. (IPDPS'20) beat cuBLAS HGEMM on T4 by 1.46x average with a hand-tuned Turing HGEMM (search snippet), showing cuBLAS on Turing left headroom at that time — [Yan et al. IPDPS'20](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf)
- FP16 accumulate (CUBLAS_COMPUTE_16F) doubles tensor-core GEMM throughput on GeForce Ada (4090) — [PyTorch issue #123157](https://github.com/pytorch/pytorch/issues/123157); FP32 accumulate halves MMA throughput on (GeForce) Turing — [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)
- In llama.cpp, quantized MMQ kernels with int8 tensor cores were made the default over cuBLAS on Turing+ GPUs (#8075), and beat FP16 cuBLAS at batch ~128 on 3090 — [llama.cpp PR #8062](https://github.com/ggml-org/llama.cpp/pull/8062)

### Inferences
- Our transposed-weight change (x @ w) cutting b32 decode from 12.45 to 10.99 ms suggests cuBLAS algorithm choice is layout-sensitive on these shapes; timing all returned cuBLASLt algos (including split-K variants, via CUBLASLT_ALGO_CONFIG_SPLITK_NUM) per shape and caching the winning algo id at init is cheap and allowed (it caches algorithm choice, not results).
- Batching several projections that share the same input (q/k/v/gate projections; MLP gate+up) into one wider GEMM, or using cublasLt grouped/strided-batched calls, reduces launches and improves N-dimension occupancy on small layers.
- The likely bigger win at b32 than cuBLAS tuning is reducing weight bytes: an int8 W8A16 (or int4 W4A16) Marlin-style kernel with fp16 m16n8k8, lop3/prmt dequant, stream-K over 40 SMs, and fused group scales. Since our int8 GEMV (b1-4) already passes accuracy, extending the same weight format to a tensor-core W8A16 kernel for b8-64 avoids new accuracy risk.

### Gaps
- No T4-specific cuBLASLt heuristic documentation or measured CUBLAS_COMPUTE_16F accuracy/speed numbers for T4 were found.
