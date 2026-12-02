# Cut weight bytes, not state bytes, on T4

The 2025-2026 state of the art for Gated DeltaNet inference reduces to two ideas. **Prefill** uses the WY/UT chunkwise delta rule, run as fused, tensor-core, register-resident chunk kernels. **Decode** stops rewriting the recurrent state every token, through deferred rank-1 logs or input replay buffers. Our custom Qwen3.5-0.8B backbone already does both: register-resident chunked prefill, and a DeltaLog/ReplaySSM-style deferred state with 8 pending rank-1 updates. **No public engine or paper tunes any delta-rule kernel for sm_75.** Our backbone is therefore already past where the literature stops for a T4. The remaining speed is mostly in the parts we have not customised. At decode batch 32, **cuBLAS fp16 matmuls take about 9.1 of 11.0 ms** while streaming roughly 1.6 GB of fp16 weights at about 176 GB/s. In 1x4096 prefill, **attention (about 57 ms) and gdn_prefill (59 ms) together roughly equal the matmul time**. The top recommendation is a Marlin-style W8A16 tensor-core GEMM for batch 32, built on the Turing port that vLLM merged in December 2025 and reusing the int8 weights that already pass our accuracy gates. Our estimate is that it could cut the batch-32 decode step by 35-45%. The second recommendation is a causal flash-attention kernel for head dim 256 for long prefill. The third is a V-sliced tensor-core gdn_prefill for batch 1. Megakernels, speculative decoding, certified LM-head argmax, and calibrated state sketches all look attractive in the literature. Our profile or the challenge rules rule each of them out.

## Research in 2026 converged on deferred state writes and fused chunk solves

Every prefill kernel published since 2024 descends from Yang et al.'s chunkwise DeltaNet. It builds the compact WY representation through the UT transform T = (I − tril(diag(β)KKᵀ, −1))⁻¹ diag(β), solved by forward substitution. W = TK and U = TV then turn most of the work into tensor-core matmuls, at O(LCd + Ld²) cost with only L/C sequential steps ([Yang et al. 2024](https://arxiv.org/html/2406.06484v4)). Gated DeltaNet showed that the gate only multiplies intermediates elementwise, so the same chunkwise algorithm carries over unchanged ([Gated DeltaNet](https://arxiv.org/pdf/2412.06464v1)).

The newest prefill result is Alibaba's **FlashQLA** (November 2026), which reports **1.7-3.1x forward over FLA at 8K-32K tokens**. It gets there with four changes:

- **Fusion.** KKᵀ and the triangular solve run in one kernel.
- **Gate factorisation.** The gate is pulled out of the triangular inverse (A = ΓA′Γ⁻¹), so the inverse itself is gate-independent.
- **Intra-card context parallelism.** Partitions of one sequence run in parallel and are stitched together with affine boundary summaries.
- **Decay-aware truncation.** The rollout is truncated for strongly decaying heads.

On a full Qwen model at TP8, the 3.25-3.56x kernel speedup produced **only about 5% end-to-end TTFT gain** ([FlashQLA](https://arxiv.org/html/2611.32039), [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)). The lesson for us is that GDN prefill wins shrink quickly once attention and MLP time dominate.

Decode research in 2026 attacked the full-state read-modify-write that every token used to pay. Three designs compete:

- **DeltaLog** keeps a dense base plus a log of rank-1 factors and merges every M=8 steps for GDN. Keys are bf16; value factors and the base are fp32 "to limit cancellation error". It reports **1.34-1.86x GDN kernel speedups** and 1.08-1.20x TPOT, but only at batch 64-512. The authors warn that small batches leave less room and that overhead can cancel the savings ([DeltaLog](https://arxiv.org/html/2608.15533)).
- **ReplaySSM** (Tri Dao with NVIDIA) keeps a checkpoint plus the last L=16 inputs and flushes every L steps. It roughly halves state traffic and reports **1.46-1.80x SSM kernel and 1.20-1.47x decode-step gains** over tuned vLLM at batch 256. Its most useful result for us: separating read precision from recurrence precision cut KL on Qwen3.5-4B at 128K **from 0.136 to 0.0038** ([ReplaySSM](https://arxiv.org/html/2610.13778), [Tri Dao blog](https://tridao.me/blog/2026/replayssm/)).
- **SketchSSM** keeps writes exact and approximates reads through an offline-calibrated query basis. It reports **5.02x GDN kernel at batch 512** and about 10x less state traffic at rank 8 ([SketchSSM](https://arxiv.org/html/2609.33051)).

Our deferred design, an fp16 base with per-column fp32 scales, 8 pending rank-1 updates holding bf16 keys and fp32 deltas, and folds every 9th step, is essentially DeltaLog with ReplaySSM-style staggering. The literature confirms that design choice. It offers no small-batch improvement on it beyond a longer window.

State quantisation is the most contested area. LeapQuant reports near-lossless 8-bit state for GDN/KDA by quantising once per window and keeping outliers in high precision ([LeapQuant](https://arxiv.org/abs/2609.38166)). Other work points the other way. DAMP finds that uniform INT8 already hurts complex reasoning and INT4 collapses it ([DAMP](https://arxiv.org/pdf/2608.27513)). Jiang shows that a per-step quantiser inside the recurrence compounds error: "INT4 that leaves synthetic recall perfectly intact at the start destroys it a thousand steps later" ([Jiang 2026](https://arxiv.org/abs/2610.15139)). Our own int8/int4 state rejection fits this. The literature does leave one opening, which ReplaySSM and LinQuant both use: quantise only the copy that is read, and never the state that recurs ([LinQuant](https://arxiv.org/pdf/2610.39418)).

Speculative decoding for hybrids matured quickly. TreeWY verifies a whole draft tree with one triangular solve and rebuilds only the accepted state ([TreeWY](https://arxiv.org/abs/2608.20961)). Twig reports up to **4.72x end-to-end** on Qwen3.5 hybrids with tree drafts ([Twig](https://arxiv.org/html/2608.01651)). SpecLA reports 1.70x on GDN-1.3B ([SpecLA](https://arxiv.org/abs/2607.16673)). Qwen3.5 checkpoints ship a one-layer MTP head that drafts token t+2 ([mlx-lm PR #990](https://github.com/ml-explore/mlx-lm/pull/990)). None of this applies here, because the harness scores logits one step at a time. It is covered in the rejected list below.

## Every engine vendors FLA, and none targets sm_75

The open-source picture is uniform. Prefill uses FLA's chunked WY algorithm with BT=64. Decode uses a fused single-step recurrence. Projects differ in how much they fuse and where they store the state.

| Project | Prefill | Decode and state | Conv1d handling | T4 status |
|---|---|---|---|---|
| FLA | BT=64. A fused intra-chunk kkt + solve + w/u kernel; the solve uses tf32x3/bf16x3 split-precision dots ([chunk_fwd.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py)) | `fused_recurrent`: one program per (8-wide V-tile, seq, head), `num_warps=1`, fp32 state, optional in-kernel gate, sigmoid and L2-norm ([fused_recurrent.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py)) | External | Triton fallback paths only |
| vLLM | FLA chunk (BT=64) plus a dedicated `gdn_prefill_conv` | Packed decode, a ReplaySSM path, MTP-fused paths. State may be fp32, bf16 or **fp16** ([qwen_gdn_linear_attn.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)) | `causal_conv1d_update`. Fused paths require bf16 conv state | Fused paths assume bf16 |
| SGLang | FLA, CuTe-DSL, FlashInfer backends | `[slots, HV, V, K]` K-contiguous state pool; ReplaySSM ring buffer ([gdn_triton.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py), [replayssm](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/linear/fused_recurrent_linear_replayssm.py)) | Triton causal conv1d kernels | CuTe paths are SM90+ |
| llama.cpp | `gdn_single`: C=16, fp32 state held in MMA accumulators for the whole sequence, V-slicing, bf16x3 MMAs ([gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu)) | fp32 register recurrence; each warp owns 4 columns ([gated_delta_net.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated_delta_net.cu)) | ggml op | **MMA path disabled on Turing** |
| TensorRT-LLM | Vendored FLA plus FlashInfer chunk ([fla dir](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/modules/fla)) | Fused recurrent plus "cached replay" | In the mixer | Not stated |
| FlashInfer / cuDNN | Backends `cake_gdn`, `cudnn`, `sm120_cute` ([docs](https://docs.flashinfer.ai/api/gdn_prefill.html)) | cuDNN `frost_fe` fuses projection, conv1d + SiLU, update, gated RMSNorm, FP8 quant and conv shift into one CTA per (request, head) ([cuDNN](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)) | Fused, including the history shift | SM100/SM120 only |

Three patterns are relevant to us. First, **conv1d state is folded into the decode kernel** wherever performance matters. cuDNN's `frost_fe` cuts a single-request decode step from 8.58 µs to 4.90 µs on GB200, yet gains only ~4.6% TPOT from that kernel alone ([cuDNN](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)). Our fused `gdn_layer` already does this.

Second, **llama.cpp's `gdn_single` is the closest public design to a T4 prefill kernel**. It splits V across blocks because "value splitting pays off when whole heads leave at least half the SMs idle". It uses 3-MMA hi/lo splits to keep accuracy close to fp32. On Turing it is gated off: "MMA support alone does not imply a speedup" ([gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu)). FLA and llama.cpp both decided that single-pass low-precision MMAs inside the chunk solve were not accurate enough for them. Our chunk-16 fp16 path passes our gates, and fp16 has three more mantissa bits than bf16, which may be why.

Third, the only small-model tuning data point is a community packed-decode kernel for Qwen3.5-0.8B. It changes from several CTAs per head to one CTA looping over V-tiles and gains **+7% end-to-end** in vLLM on a GB10 ([triton-gdn-decode](https://huggingface.co/baladhurgesh97/triton-gdn-decode)). We already tested the opposite direction (more blocks per head), and it lost 1-4%. That is consistent with this result.

## The matmuls, not GDN, now set the pace on every scored scenario

Our own profile shows where the remaining time sits. The calculations below combine it with T4's specifications: **65 TFLOPS fp16 mixed precision and 320 GB/s** ([NVIDIA T4](https://www.nvidia.com/en-gb/data-center/tesla-t4)).

**Decode, batch 32.** The 9.1 ms of matmul streams about 1.6 GB of fp16 weights (the tied 248320×1024 LM head alone is 508 MB). That is about 176 GB/s, or 55% of peak. The layer matrices run at only 80-175 GB/s, while the LM head reaches 230-255 GB/s. Compute at batch 32 is about 51 GFLOP per step, roughly 1.3-2 ms at realistic sustained tensor-core rates. Weight bytes are therefore the binding constraint, and **halving them is the single largest lever in the project**.

`gdn_layer` takes 2.8 ms at batch 32. It moves about 18 layers × 32 sequences × 512 KB ≈ 300 MB of fp16 base state per step, plus an amortised 1/9 write. That works out to roughly 110-120 GB/s, against the ~207 GB/s we measured at batch 256. The kernel looks latency- or tail-limited at batch 32 rather than bandwidth-limited. That is an estimate and should be confirmed with Nsight.

**Decode, batch 1.** At 4.2 ms the int8 GEMV path reads about 0.8 GB at about 190 GB/s, near 60% of peak. Hazy Research's megakernel reaches 78% of H100 bandwidth ([Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)). L4, a similarly bandwidth-poor card, runs batch-1 decode at ~81% of its memory floor ([arXiv 2605.30571](https://arxiv.org/abs/2605.30571)). A realistic ceiling for us is about 240-255 GB/s, or **3.1-3.3 ms/token**. That leaves at most a 25% gain from exact optimisations alone.

**Prefill, 1x4096.** Of roughly 285 ms, matmul is 131 ms, attention was 57 ms before chunking, and gdn_prefill is 59 ms. About 0.5B non-embedding parameters × 4096 tokens × 2 is about 4 TFLOP, so the matmuls already run at about 30 TFLOPS. They are higher still if the LM head runs over every position. On a 70 W card that throttles its clocks, that is near the practical ceiling, so prefill gains must come from attention and GDN. **Prefill, 8x512** is 62% matmul, so cuBLAS algorithm choice is the main lever there.

## Turing-specific matmul, quantisation and attention techniques that still pay

**Marlin now runs on Turing.** vLLM PR #29901 (merged 2025-12-16) ports dense and MoE Marlin to sm_75 for the 2080 Ti and T4. It has to work around two missing Ampere features. There is no `cp.async`, so global-to-shared copies are plain synchronous loads. There is no m16n8k16, so the kernel issues m16n8k8 twice per k16 step. It also accumulates in fp16, because fp32 accumulation halves MMA throughput on the GeForce Turing parts it benchmarked. On a 2080 Ti at m=1, n=k=4096, W4A16 takes 0.0205 against 0.0612 for torch fp16. W4A8-int8 was no faster than W4A16 (0.0212). At m=4096, dequantise-then-cuBLAS wins ([vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)).

The original Marlin design adds three more features ([Red Hat](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)):

- Striped, stream-K-like partitioning: one CTA per SM, with uneven K splits and an L2-resident reduction.
- Weight loads that bypass L2, and deep prefetch queues.
- Near-ideal 4-bit speedup up to batch 16-32.

Our earlier int8 tensor-core GEMM had none of these features and took 20.5 ms against cuBLAS's 12.4 ms. That comparison tells us about the kernel, not about int8 on Turing.

llama.cpp has also enabled int8 tensor-core MMQ from compute capability 7.5. It loads with `ldmatrix` and made MMQ the default over cuBLAS on those GPUs ([llama.cpp PR #8062](https://github.com/ggml-org/llama.cpp/pull/8062)).

**Fast dequantisation** removes the slow int-to-float conversions. For int4, a `lop3` mask writes nibbles into the mantissa of fp16 1024.0 (0x6400), and one `fma.f16x2` removes the bias and scales. For int8, a `prmt` byte permute does the same job with a 0x6480-style magic constant. This is the trick Marlin's `dequant()` implements. The details here come from background knowledge and should be checked against Marlin's source before porting.

**FP16 accumulation** is a real speed lever on GeForce parts: 330 vs 165 TFLOPS on a 4090 ([PyTorch #123157](https://github.com/pytorch/pytorch/issues/123157)). No source confirms whether T4, a datacenter part, runs fp32-accumulate HMMA at half rate. The exllamav2 maintainers warn that fp16 accumulation "may not always be safe" ([Marlin issue #2](https://github.com/IST-DASLab/marlin/issues/2)). A five-minute `CUBLAS_COMPUTE_16F` versus `32F` test on our exact prefill shapes would settle the question.

**cuBLAS still leaves room on Turing.** A hand-tuned Turing HGEMM averaged **1.46x over cuBLAS on T4** ([Yan et al. IPDPS'20](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf)). Our own result points the same way: transposing the weights alone cut batch-32 decode from 12.45 to 10.99 ms, so cuBLAS heuristics are fragile on these shapes.

**Attention on Turing.** FlashAttention-2 does not support Turing ([FA README](https://github.com/dao-ailab/flash-attention)). The community **flash-attention-turing** port runs **up to 1.95x faster than PyTorch on T4 for causal forward** and reaches up to 66% of compute throughput. It supports only head dims 64/96/128 ([ssiu/flash-attention-turing](https://github.com/ssiu/flash-attention-turing)). No Turing kernel for head dim 256 exists. Our attention layers use head dim 256, so we would need to write that kernel ourselves.

**Platform limits.** Programmatic Dependent Launch needs CC 9.0 ([CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)). L2 persistence windows need CC 8.0 ([Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)). On T4, the only ways to overlap kernels are fusion, persistent kernels, and manual prefetch.

## Ranked next ideas for the T4 backbone

| Rank | Idea | Main scored target | Expected gain (estimate) | Accuracy risk | Effort |
|---|---|---|---|---|---|
| 1 | W8A16 tensor-core GEMM (Marlin-Turing style), LM head first | Decode b32 | 3.5-5 ms of 11.0 ms (1.4-1.7x scenario) | Low (same int8 weights as the b1 path) | High |
| 2 | Exhaustive cuBLASLt algo search plus a COMPUTE_16F probe | Prefill 8x512, prefill 1x4096, b32 | 0-10% of matmul time; possibly more if T4 is half-rate on fp32 accumulate | None (search) / medium (16F) | Low |
| 3 | Causal flash attention for head dim 256 on Turing | Prefill 1x4096 | ~25-30 ms of ~285 ms (8-10%) | Low | High |
| 4 | Batch-1 tensor-core gdn_prefill with V-slicing plus gate factoring | Prefill 1x4096; gdn_prefill kernel score | 10-20 ms (4-7%) plus kernel score | Low-medium | Medium |
| 5 | Int8 read copy of GDN state, fp16 recurrence | Decode b32; gdn_decode kernel score | 0.4-0.7 ms (4-6%) | Medium | Medium |
| 6 | Push the b1 GEMV path from 190 toward 240 GB/s | Decode b1 | 5-15% | None | Medium |
| 7 | Mixed int4 (MLP only) W4A16 | Decode b1, b32 | 10-15% b1 on top of 6 | Medium-high | Medium (after 1) |
| 8 | Longer pending window (9 → 17) | Decode b32 | ~1% | Low | Low |

### 1. Build a Marlin-style W8A16 GEMM for batch 8-64, starting with the LM head

**What to build.** Reuse the existing int8 weights with one scale per 64 weights, stored as fp16 rather than bf16, because Turing has no bf16. Write a tensor-core kernel with these features:

- Weight rows sit in the M dimension of `mma.sync.m16n8k8.f16`, and the 32 activations fill four n8 tiles. This swap-AB arrangement is our design suggestion.
- Weights dequantise with `prmt` magic-number tricks into fp16x2 fragments, laid out offline to match the B/A fragment order so that one 32-bit load feeds two registers.
- Shared memory is double-buffered by hand with register prefetch, since `cp.async` is unavailable.
- A striped, stream-K partition spreads work evenly over exactly 40 CTAs, with the L2-resident reduction Marlin uses for the K=3584 down projection.
- Accumulation stays in fp32, because the kernel is memory-bound and the fp16-accumulate gain is unproven on T4.

Start with the LM head. Its N is huge (248320), its K is only 1024, and it needs no split-K, so it is the easiest kernel to write and the largest single matrix.

**Why it fits a T4.** At batch 32, the step moves 1.6 GB at 176 GB/s, while compute needs only ~1.3-2 ms. Halving the bytes to ~0.82 GB, at the 200-230 GB/s our LM head already reaches, gives ~3.6-4.1 ms of matmul instead of 9.1 ms. The Turing Marlin port shows that this class of kernel beats cuBLAS fp16 by roughly 3x per byte-halving at small m ([vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)). Marlin's analysis puts batch 16-32 at the edge of its near-ideal zone ([Red Hat](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)). A CUDA-core GEMV cannot do this job at batch 32: 51 GFLOP on ~8-16 TFLOPS of CUDA-core throughput would take 3-6 ms on arithmetic alone.

**Expected gain.** The LM head alone saves ~1 ms (about 9% of the step). The full set of layers saves 3.5-5 ms, which would take decode b32 from ~9x to roughly 13-15x over baseline. It also lets us test whether the same kernel beats the GEMV at batch 2-4.

**Risk and effort.** Accuracy risk is low, because these weights already pass at batch 1. The main risk is engineering: the first attempt lost by 1.65x. One to two weeks.

**Sources.** [vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901), [Marlin design](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference), [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin), [llama.cpp MMQ](https://github.com/ggml-org/llama.cpp/pull/8062).

### 2. Autotune every cuBLASLt call and probe fp16 accumulation

**What to build.** At initialisation, for each exact (M, N, K, layout) shape, request every candidate from `cublasLtMatmulAlgoGetHeuristic` with a large `requestedAlgoCount`. Include split-K variants and a generous workspace. Time each candidate under sustained load and keep the fastest algorithm ID. This caches an algorithm choice, not results, so it stays within the rules.

Separately, time `CUBLAS_COMPUTE_16F` against `32F` on the 1x4096 and 8x512 prefill shapes. If 16F is much faster, use fp16 accumulation within K-chunks of 256-512 with an fp32 outer sum, which bounds the error. Also try merging projections that share an input into one wider GEMM.

**Why it fits a T4.** The transposition result shows cuBLAS heuristics mis-pick on these shapes. A hand-tuned Turing HGEMM averaged 1.46x over cuBLAS on T4 ([Yan et al.](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf)). Prefill 8x512 is 62% matmul. The 16F probe is the only cheap lever on compute-bound prefill, but it is uncertain ([PyTorch #123157](https://github.com/pytorch/pytorch/issues/123157)).

**Expected gain.** 0-10% of matmul time across all four scenarios. If T4 halves the fp32-accumulate rate, prefill matmul time could drop sharply.

**Risk and effort.** The search itself carries no accuracy risk. The 16F path carries medium risk on K=3584 and must pass the KL check. Effort is one to two days.

### 3. Write a causal flash-attention kernel for head dim 256

**What to build.** A Turing flash-attention forward kernel with fp16 m16n8k8, online softmax in fp32, and causal block skipping. Head dim 256 is split into two 128-wide halves: QKᵀ is summed over two partial products, and O is kept in two 128-wide accumulators. Q tiles are small (e.g. 64 rows) so that K/V tiles fit in 64 KB of shared memory. Start from ssiu's Turing port, which already handles GQA and causal masking.

**Why it fits a T4.** Before chunking, attention was ~57 ms (~20%) of the 1x4096 scenario, and chunked cuBLAS recovered only 2.9%. A fused kernel never materialises scores and skips the masked half. The Turing port is 1.95x faster than PyTorch's causal attention on T4 at head dim ≤128 ([flash-attention-turing](https://github.com/ssiu/flash-attention-turing)).

**Expected gain.** Halving attention saves ~25-30 ms on prefill 1x4096 (8-10%), with a smaller gain on 8x512.

**Risk and effort.** Accuracy risk is low. Head dim 256 strains registers, which may explain why no port supports it. About a week.

### 4. Bring tensor cores to batch-1 gdn_prefill through V-slicing and gate factoring

**What to build.** Extend the chunk-16 m16n8k8 prefill to batch 1 by splitting each head's 128 V columns across 2-4 blocks (slice64/slice32), the way llama.cpp's `gdn_single` does. V columns of the delta rule are independent given k, so the split is exact and needs no correction pass. This differs from the sequence splitting we already rejected. Keep the state in MMA accumulators for the whole sequence, and prefetch the next chunk's q/k while the current chunk computes.

Add FlashQLA's factoring A = ΓA′Γ⁻¹, so the gate-free KKᵀ inverse is computed once per chunk and the gate becomes diagonal scaling. Keep Γ and Γ⁻¹ in fp32, because exp(−cumulative log-gate) can exceed fp16 range within a chunk. If accuracy is marginal, add hi/lo fp16 splitting on the solve only.

**Why it fits a T4.** One sequence gives only 16 heads per layer, fewer than half of the 40 SMs. That is exactly llama.cpp's condition for value splitting ([gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu), [FlashQLA](https://arxiv.org/html/2611.32039)). The scalar chunk-of-4 kernel does not use tensor cores at all.

**Expected gain.** Our measurement that four sequences give only 1.27-1.35x per-token improvement caps the occupancy gain. A realistic target is 1.2-1.5x on the 59 ms kernel: 10-20 ms on prefill 1x4096, plus a better gdn_prefill kernel score.

**Risk and effort.** Accuracy risk is low to medium, because the fp16 MMA path already passes at batch 2 and above. About a week.

### 5. Read the GDN state from an int8 copy while the recurrence stays fp16

**What to build.** At each fold, write two things: the fp16 base with its per-column fp32 scales, and an int8 read copy with one scale per head × column. The per-step output read uses the int8 copy plus the pending rank-1 terms. Folds always start from the fp16 base, so quantisation error never enters the recurrence.

**Why it fits a T4.** This is ReplaySSM's read/recurrence split, which cut KL 36x relative to quantising the shared checkpoint ([ReplaySSM](https://arxiv.org/html/2610.13778)), and LinQuant's int8 read copy ([LinQuant](https://arxiv.org/pdf/2610.39418)). Our rejected int8 base put the error inside the recurrence, which is the failure mode Jiang documents ([Jiang](https://arxiv.org/abs/2610.15139)).

**Expected gain.** The per-step state read at batch 32 drops from ~300 MB to ~150 MB, saving roughly 0.4-0.7 ms if `gdn_layer` is bandwidth-bound. It may be less if the kernel is tail-bound, as the 110-120 GB/s estimate suggests. Profile first.

**Risk and effort.** Accuracy risk is medium. Validate on the longest contexts, keeping in mind that the int8 base already scored 99.07% top-1. Effort is three to five days.

### 6. Raise batch-1 GEMV bandwidth toward the 78-81% ceiling

**What to build.**

- Run an Nsight Systems timeline of the decode graph and add up the inter-kernel gaps.
- Fuse RMSNorm into the GEMV prologue and the residual add into its epilogue.
- Use split-K across 40 CTAs for the K=3584 down projection.
- Issue `prefetch.global.L2` for the next layer's first weight tiles during the GDN recurrence, when the SMs would otherwise wait. Availability on sm_75 is unverified.
- Merge every projection that shares an input into one launch.

**Why it fits a T4.** CUDA graphs still leave ~1.3 µs of launch time plus tail bubbles per kernel ([Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), [MPK](https://arxiv.org/html/2512.22219v1)). We currently run at 190 GB/s, against 240-255 GB/s achieved on comparable hardware ([arXiv 2605.30571](https://arxiv.org/abs/2605.30571)).

**Expected gain.** 5-15% on decode b1, exactly.

**Risk and effort.** No accuracy risk. Medium effort.

### 7. Quantise only the MLP weights to int4

**What to build.** Use W4A16 with group size 32-64 and fp16 scales, `lop3` dequantisation, and the kernels from ideas 1 and 6. Keep the LM head, the attention and GDN projections, and the output projections in int8.

**Why it fits a T4.** The MLP weights (about 264M parameters across 24 layers at hidden 1024, intermediate 3584) are a third of the bytes. Marlin-Turing shows int4 at m=1 running about 3x faster than fp16 ([vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)).

**Expected gain.** About 130 MB less per token, roughly 0.5-0.6 ms (10-15%) on b1, and a similar fraction on b32 once idea 1 exists.

**Risk and effort.** Accuracy risk is medium to high on a 0.8B model against a per-token KL ≤ 1e-2 gate. The project has no sub-1B evidence. Measure it before committing.

### 8. Lengthen the pending window

Try 16 pending rank-1 updates with a fold every 17th step, matching ReplaySSM and SketchSSM's L=16. It costs little, but the fold writes are already amortised over 9 steps, so the gain is about 1% unless profiling shows that folds cause stragglers ([ReplaySSM](https://arxiv.org/html/2610.13778)).

## Attractive ideas that do not fit this project

**Whole-model megakernels.** The only T4 data point, AutoMegaKernel, ran at **0.95-0.97x of CUDA-graphed cuBLAS on T4**, while the same kernel won 1.18-1.33x on L4. The authors blame 64 KB of shared memory forcing one block per SM ([AutoMegaKernel](https://arxiv.org/html/2606.09682v1)). The Hazy and MPK results rely on 200 KB+ shared-memory pages on A100/H100/B200 ([Hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), [MPK](https://arxiv.org/html/2512.22219v1)). Idea 6 captures most of the available gain.

**Speculative or MTP decoding.** The harness scores logits one step at a time. Even if it allowed multi-token steps, the draft would re-read the 248320-row LM head. MLX reports only 1.03-1.18x for small or fast models ([mlx-lm PR #990](https://github.com/ml-explore/mlx-lm/pull/990)), and batch 32 is matmul-bound.

**Certified or bit-plane exact LM-head argmax.** These read fewer head bytes but only certify the argmax ([exact-partial-head-sampling](https://github.com/cvs0/exact-partial-head-sampling), [dgpp #69](https://github.com/HawkBearPig/dgpp/issues/69)). Mean KL over full logits needs every logit.

**SketchSSM.** It is approximate and calibrated on WikiText-2, its gains come at batch 512, and state reads are not our bottleneck at batch 1 ([SketchSSM](https://arxiv.org/html/2609.33051)).

**Intra-card context parallelism and FlashQLA's decay-aware truncation.** Our sequence-splitting test caps the parallelism gain. Truncation is input-dependent work skipping, which is close to the rule against detecting inputs ([FlashQLA](https://arxiv.org/html/2611.32039)).

**Retrying W8A8 or W4A8.** We already measured 94.3% top-1, and Marlin's W4A8 was no faster than W4A16 at m=1 ([vLLM PR #29901](https://github.com/vllm-project/vllm/pull/29901)).

**TEAL activation sparsity.** It is lossy, untested below 7B, and its 1.53-1.8x needs sparse GEMVs that do not exist for T4 ([TEAL](https://arxiv.org/abs/2408.14690)).

**PDL, L2 persistence windows and FlashInfer/cuDNN GDN kernels.** None of them run on sm_75 ([CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html), [cuDNN](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)).

## Conclusion

On a T4, the recurrent-state problem that dominates 2026 research is largely solved for us. Our deferred fp16 state anticipated DeltaLog and ReplaySSM, and the papers' own data show that their gains fade at small batch. What remains is a weight-bandwidth problem at decode and an attention and occupancy problem at prefill. Neither is GDN-specific, and Turing tooling serves both poorly: cuBLAS reaches barely half of 320 GB/s on our skinny shapes, and no head-dim-256 flash attention exists for sm_75. The highest-return work is therefore conventional kernel engineering, applied where nobody has applied it yet.

The ranking depends on two unknowns that cheap probes can settle before committing a week of work. One is whether T4 runs fp32-accumulate HMMA at full rate, which a `CUBLAS_COMPUTE_16F` timing will show. The other is whether `gdn_layer` at batch 32 is bandwidth-bound or tail-bound, which an Nsight trace will show. If 16F turns out to be fast, compute-bound prefill gains a new lever. If `gdn_layer` is tail-bound, idea 5 drops in favour of better scheduling. The int8 tensor-core GEMM keeps the top spot in either case.
