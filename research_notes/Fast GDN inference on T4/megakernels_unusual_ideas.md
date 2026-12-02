# Megakernels, persistent kernels, and unusual low-latency ideas for a 0.8B hybrid model on T4

Context assumed throughout: Qwen3.5-0.8B (18 GDN + 6 attention layers), custom CUDA backbone on T4 (sm_75, 320 GB/s, 4 MB L2, 64 KB smem/SM). Decode is already one CUDA graph per batch shape. Batch-1 decode is 4.2 ms/token, reading about 0.8 GB of int8 weights per step, so it runs at about 190 GB/s effective (about 60% of peak). Batch-32 decode spends 76% of its time in cuBLAS matmuls. Rules: no caching across calls, no input detection, no weight pruning, top-1 >= 98%, mean KL <= 1e-2. Research date: 2026-12-02.

## 1. Megakernels / persistent whole-model kernels: what they report, what they remove, what hardware they need

### Takeaway
Megakernels report 1.0-1.7x lower batch-1 latency than vLLM/SGLang. Those wins are measured against stacks with CPU overhead and kernel-boundary bubbles, on A100/H100/B200 and other Ampere-and-newer GPUs. The only published T4 data point (AutoMegaKernel, June 2026) shows a portable cooperative megakernel running at 0.95-0.97x of CUDA-graphed cuBLAS on T4. It was slightly slower, because 64 KB smem allows only one block per SM. For a backbone that is already CUDA-graphed, expect a gain of a few percent to perhaps 10-15%, from removing the per-kernel tail and load stall and from prefetching the next layer's weights. Do not expect 1.5x.

### Cited Findings
- **Hazy Research "Look Ma, No Bubbles!" (2025-05-27).** Fuses the whole Llama-3.2-1B forward pass into one kernel for batch-1 bf16 decode. The forward pass takes under 1 ms on H100 (about 2.5x faster than vLLM, over 1.5x faster than SGLang) and under 680 us on B200 (over 3.5x faster than vLLM). — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **Same post, motivation.** Llama-1B batch-1 decode is memory-bound, and kernel bubbles limit it to about 770 forward passes/s on H100 against a theoretical limit of about 1,350. The megakernel reaches 78% of H100 memory bandwidth. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles); [search summary of the same](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **Same post, overheads removed:**
  - Kernel launch costs about 2.1 us per dummy kernel on a stream and about 1.3 us inside CUDA graphs (H100).
  - Wave-tail idle SMs.
  - Per-kernel load stalls before compute.
  - Coarse PDL synchronization: attention still waits for all of Q/K/V.
  - The megakernel starts loading the next instruction's weights while the previous instruction is still storing. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **Same post, design.**
  - An on-GPU interpreter runs per-SM instruction lists that are scheduled in Python ahead of time.
  - Fused instructions: RMSNorm+QKV+RoPE; attention; O-proj+residual; RMSNorm+up/gate+SiLU; down-proj+residual; RMSNorm+LM-head.
  - Shared memory is split into 13 pages of 16 KiB (213 kB on H100), and pages are handed to the next instruction early.
  - Dependencies use global-memory counters, at finer granularity than whole ops (e.g., the down-proj input is split into 4 chunks, each with its own counter).
  - Matrix-vector work runs on CUDA cores on Hopper.
  - The post does not state a TMA dependency, but the 213 kB page layout is H100-specific. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **Mirage Persistent Kernel (MPK).** arXiv 2512.22219 (Dec 2025), OSDI '26. A compiler plus in-kernel runtime that lowers tensor programs to SM-level task graphs with decentralized scheduling.
  - Batch-1 gains are 1.0-1.7x across models and GPUs. Gains are largest for smaller models and newer GPUs.
  - Qwen3-8B on A100: 12.5 ms/token with MPK, against about 14.5 ms for vLLM/SGLang, with an estimated lower bound of about 10 ms. — [arXiv HTML](https://arxiv.org/html/2512.22219v1); [OSDI page](https://www.usenix.org/conference/osdi26/presentation/cheng)
- **MPK hardware.**
  - Evaluated only on A100, H100, and B200; sm_75 is not mentioned.
  - Uses 32 KB smem pages (5 per SM on A100, 7 on H100/B200).
  - Uses device-memory semaphores and NVSHMEM.
  - Uses TMA on Hopper/Blackwell for MoE gather. — [arXiv HTML](https://arxiv.org/html/2512.22219v1)
- **MPK gain sources.**
  - Launch overhead that remains even with CUDA graphs.
  - Removal of kernel barriers: cross-task pipelining gave 1.2-1.3x on Qwen3-8B's final linear layer on B200.
  - Moving CPU-side scheduling into the GPU.
  - Prefetching the next task's inputs into smem. — [arXiv HTML](https://arxiv.org/html/2512.22219v1)
- **MPK README headline.** Claims a 1.2x-6.7x latency reduction, which differs from the paper's 1.7x. The baselines probably differ. — [MPK README](https://raw.githubusercontent.com/mirage-project/mirage/mpk/README.md)
- **AutoMegaKernel (arXiv 2606.09682, 2026-06-08).** Generates one persistent cooperative kernel per HF Llama-family model. It uses:
  - `cudaLaunchCooperativeKernel`, one block per SM, and `grid.sync()`;
  - device-scope release/acquire counters for producer/consumer sync;
  - `cp.async` multi-buffered staging and an L2 prefetch hint;
  - no TMA. — [arXiv HTML](https://arxiv.org/html/2606.09682v1)
- **AutoMegaKernel int8 (W8A16) results** against CUDA-graphed cuBLAS bf16, kernel-only:
  - L4: 1.18-1.33x.
  - L40S: 1.25-1.27x.
  - A10G: 1.00-1.08x.
  - **T4 (sm_75): 0.95-0.97x, not a win.** The authors attribute this to the 64 KB smem allowing one block/SM (occupancy).
  - The int8 win elsewhere comes from reading fewer bytes, not from a faster kernel.
  - On RTX 5090, CUDA-graphed eager cuBLAS (1.08 ms) beat the auto-tuned megakernel (1.23 ms). — [arXiv HTML](https://arxiv.org/html/2606.09682v1)
- **AutoMegaKernel against eager per-op.** Its 3.6x gain over naive per-op eager comes from removing launches and inter-op HBM round trips. Most of that is already captured by CUDA graphs. — [arXiv HTML](https://arxiv.org/html/2606.09682v1)
- **ForgeMegakernel (arXiv 2609.12379).** A "general framework for decode megakernels" (2026). Search found it, but I could not fetch the PDF, so it is unverified. — [arXiv PDF](https://arxiv.org/pdf/2609.12379)
- **ThunderKittens / HipKittens / ThunderMittens.**
  - ThunderKittens (ICLR 2025, arXiv 2410.20399) is a tile-abstraction framework. — [arXiv](https://arxiv.org/html/2410.20399)
  - HipKittens (arXiv 2511.08083, Nov 2025, MLSys 2026) ports the same tile primitives to AMD MI325X/MI355X and is competitive with AMD's hand-written assembly. — [arXiv](https://arxiv.org/html/2511.08083v1); [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-11-09-hk)
  - ThunderMittens (Apple Silicon) appears only as a passing mention. — [Hazy HK blog](https://hazyresearch.stanford.edu/blog/2025-11-09-hk)
- **Hazy follow-up (2025-09-28).** A throughput-oriented tensor-parallel Llama-70B megakernel; not relevant to a single T4 at batch 1. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)

### Inferences
- **Our headroom.** 0.8 GB / 4.2 ms is about 190 GB/s, about 60% of T4's 320 GB/s. The Hazy megakernel hits 78% of peak on H100. Hitting 75-80% on T4 (about 240-255 GB/s) would give about 3.1-3.3 ms/token, the realistic ceiling for any bubble-removal approach at batch 1. That ceiling assumes nothing else (GDN state reads, KV reads) is significant.
- **What a T4 megakernel needs.** The approach does not inherently need Hopper: counters, flags, persistent blocks, and grid sync all predate Hopper. AutoMegaKernel ran on T4. However:
  - T4's 64 KB smem/SM rules out the Hazy/MPK page sizes.
  - `cp.async` is Ampere-only (sm_80+). This is from general PTX knowledge, not fetched here; verify. On sm_75 the weight-prefetch overlap must use plain loads into registers/smem, double-buffered by hand, or `prefetch.global.L2` PTX.
- **A cheaper alternative to a full megakernel.** The win available on T4 is mostly "next layer's weights already streaming while this layer's tail and reductions finish." A partial version may capture most of it: one persistent kernel per GDN/attention block, or a kernel that issues L2 prefetches for the next layer's first weight tiles during its epilogue. The 4 MB L2 holds about 4 MB of int8 weights, roughly one large projection slice.
- **GDN fits a megakernel badly in one respect.** The GDN recurrent state update is a per-head serial dependency. The state is 128x128 per head in fp32, which is sizable. It must sit between the in-projection and out-projection GEMVs, so it is the natural place for SMs to idle. Scheduling other heads' work or the next layer's weight prefetch into that gap is where a megakernel would pay.
- **Batch 32 is matmul-bound (76% cuBLAS).** Megakernels give little there; MPK's gains are batch-1 headline numbers.

### Gaps
- No Turing-specific megakernel paper or repo was found other than AutoMegaKernel's T4 row.
- No source reports megakernel results for GDN / linear-attention hybrid models.
- I could not read ForgeMegakernel's PDF (fetch blocked).

## 2. CUDA graphs, launch overhead, PDL, L2 prefetch/persistence on sm_75

### Takeaway
Programmatic Dependent Launch requires compute capability 9.0+. L2 persistence windows (`cudaAccessPolicyWindow`) require compute capability 8.0+. Neither is available on T4. With CUDA graphs, the remaining per-kernel cost is about 1.3 us of launch plus the tail/ramp bubble (measured on H100). On T4, the levers are fewer kernels (fusion), in-kernel overlap, and manual L2 prefetch.

### Cited Findings
- **PDL requires CC 9.0+.** NVIDIA's CUDA Programming Guide says the PDL APIs need at least compute capability 9.0 to provide overlapping execution. CUDA 13.5 exposes PDL in the Python toolchain, again "on GPUs with compute capability 9.0 or newer." — [CUDA Programming Guide, PDL](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html); [CUDA features archive](https://docs.nvidia.com/cuda/cuda-features-archive/index.html)
- **L2 persistence requires CC 8.0+.** "Devices of compute capability 8.0 and above have the capability to influence persistence of data in the L2 cache." The set-aside size is configured with `cudaLimitPersistingL2CacheSize` and an access policy window on a stream or graph kernel node. — [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- **Launch cost.** A dummy kernel costs about 2.1 us on a stream and about 1.3 us in a CUDA graph (H100). Hazy also counts wave tails and per-kernel load stalls as separate bubbles. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **CUDA graphs still leave overhead.** MPK notes launch overhead persists with CUDA graphs and counts kernel barriers as pipeline bubbles. — [MPK arXiv](https://arxiv.org/html/2512.22219v1)
- **AutoMegaKernel uses an L2 prefetch hint plus cp.async** pipelining as its tunable weight-streaming mechanism. — [arXiv HTML](https://arxiv.org/html/2606.09682v1)

### Inferences
- **Bounding the overhead in our graph.** Count the kernels in our decode graph. At roughly 1.3-3 us of launch plus bubble per kernel (H100 figure; T4 is likely similar or worse), 100-150 kernels/token would be about 0.2-0.45 ms, or 5-10% of 4.2 ms. An nsys timeline of gaps between kernels would bound this directly.
- **Turing substitutes:**
  - Fuse more ops: RMSNorm into the following GEMV prologue, residual add into the GEMV epilogue.
  - Within a long kernel, issue `prefetch.global.L2` (PTX, available on sm_75 per PTX docs, not verified here) for the next layer's first weight tiles.
  - Running a separate "prefetch stream" kernel concurrently would compete for the same 320 GB/s. It helps only to fill bubbles, not to add bandwidth.

### Gaps
- No T4-measured launch-latency or graph-node overhead figures were found.
- `prefetch.global.L2` behavior on Turing was not verified with a source.

## 3. Speculative decoding / self-speculation / MTP for small and hybrid models

### Takeaway
Qwen3.5 checkpoints ship a 1-layer MTP head that drafts token t+2, so self-speculation needs no extra model. On weight-bandwidth-bound batch-1 decode, verifying 2 tokens costs nearly the same as 1, so the theoretical gain is up to about (1+p)/(1+draft cost). Reported MLX gains are 1.3-1.57x on 27B and only 1.03-1.18x on smaller or faster-decoding models. GDN state rollback is solved by snapshotting or by ReplaySSM-style input buffers. For 0.8B, the draft must re-read the LM head, which is large relative to the backbone and erodes the gain. Whether speculation is legal at all depends on whether the challenge harness measures a generation loop or per-step logits.

### Cited Findings
- **Qwen3.5 built-in MTP head.** Qwen3.5 checkpoints include `mtp_num_hidden_layers: 1`. It takes the pre-norm hidden state at t and the embedding of token t+1, applies separate norms and a linear fuse, runs one full-attention layer, and produces logits through the shared `lm_head`. It predicts token t+2.
  - The mlx-lm PR (opened 2026-03-13, unmerged) says Qwen3.5-0.8B was "manually validated" but gives no speed numbers for it. — [mlx-lm PR #990](https://github.com/ml-explore/mlx-lm/pull/990)
- **Reported MTP speedups (self-reported, Apple GPUs):**
  - Qwen3.6-27B 4-bit, temp 0: 1.57x at 88% acceptance.
  - Qwen3.5-35B-A3B: 1.04x at 85% acceptance. The author's bandwidth model is `speedup = (1+p)/(beta+delta)`; MTP overhead is large relative to a fast baseline.
  - 9B on M5 Max: +11.3%.
  - Reports on quantized MTP weights conflict (from 0% to about 46% acceptance). — [mlx-lm PR #990](https://github.com/ml-explore/mlx-lm/pull/990)
- **GDN rollback in mlx-lm.** Verification feeds [confirmed, draft], and GatedDeltaNet snapshots its conv/SSM state after the confirmed token. On rejection the snapshot is restored and the KV cache trimmed. — [mlx-lm PR #990](https://github.com/ml-explore/mlx-lm/pull/990)
- **ReplaySSM (Tri Dao blog, about 2026-06; NVIDIA).** Instead of a state snapshot per draft position (T times more state traffic), it caches per-step inputs. Rollback becomes a pointer move.
  - For GDN it caches u = beta(v - S k) rather than raw v.
  - Speculative verification uses a chunked delta rule with one TxT triangular solve.
  - Reported 1.87-1.96x speculative over standard decoding, at serving batch sizes on H100/B300.
  - **No batch-1 results.** — [ReplaySSM blog](https://tridao.me/blog/2026/replayssm/); [NVIDIA blog](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- **STree (NeurIPS 2025, arXiv 2505.14969).** Tree speculative decoding for SSM/hybrid models, done by accumulating state transition matrices along the tree. The authors note overhead at short input lengths and that it "will not universally improve generation speed." — [arXiv](https://arxiv.org/html/2505.14969v2)
- **Mamba-in-the-Llama (NeurIPS 2024)** introduced hardware-aware speculative sampling for Mamba/hybrid models. — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/723933067ad315269b620bc0d2c05cba-Paper-Conference.pdf)
- **MTP origin.** Gloeckle et al. report MTP enabling self-speculative decoding up to 3x faster across batch sizes. — [arXiv 2404.19737](https://ar5iv.labs.arxiv.org/html/2404.19737)
- **Qwen3.5-0.8B as a draft.** A llama.cpp PR uses Qwen3.5-0.8B as a draft for a 27B target and reports 0.83 acceptance on a code prompt. This is a different use case. — [llama.cpp PR #22673](https://github.com/ggml-org/llama.cpp/pull/22673)

### Inferences
- **Cost model for us at batch 1.**
  - A 2-token verify on our backbone costs about the same weight read as 1 token (weight-bound). The GDN chunked/serial update for 2 tokens is cheap.
  - The MTP draft step costs one attention layer, plus fc, plus **a full LM-head read**.
  - With tied embeddings and a ~248k vocab x 1024 hidden (unverified for Qwen3.5-0.8B; check the config), the LM head is about 250M params, about 250 MB in int8. That is roughly 30% of the 0.8 GB per-step read.
  - So the draft costs about 0.35x a step. With p of about 0.7-0.85, speedup is about (1+p)/(1+0.35+verify overhead), roughly 1.2-1.3x.
  - Pairing it with an exact top-k LM-head shortcut (section 4), or a smaller draft vocabulary (the draft need not be exact), would raise this. VocabTrim targets exactly this case. — [VocabTrim arXiv 2506.22694](https://arxiv.org/html/2506.22694)
- **Rule compliance.**
  - Greedy speculative decoding reproduces the target's greedy tokens. Verification logits come from a 2-token forward pass rather than a 1-token one, so numerics differ slightly; KL should stay far below 1e-2 if the kernels are consistent.
  - Snapshots and replay buffers live within a call, so this is not "caching across calls."
  - If the harness scores per-step logits against a teacher-forced reference, or calls one step at a time, speculation gives nothing. This must be checked against the challenge harness.
- **Batch 32.** Matmul-bound at 76% cuBLAS, so verifying 2x tokens costs real compute. Speculation gains shrink or turn negative, consistent with vLLM's speculative path falling below standard decoding at serving batch sizes (as ReplaySSM describes).

### Gaps
- No measured MTP acceptance or speedup for Qwen3.5-0.8B's own head was found.
- No speculative-decoding results on T4 were found.
- The Qwen3.5-0.8B vocabulary size and tied-embedding status were not confirmed here.

## 4. Other unusual ideas: exact LM-head shortcuts, activation sparsity, fusion, exact layer skipping

### Takeaway
The most promising "exact" trick is a certified-bound LM head for argmax: read a compressed shadow of the head, bound every row's logit, and fully compute only the candidates. It is bit-exact for argmax by construction, but the existing evidence is CPU-only GitHub work. It can also only reduce the head bytes we already read in int8, and the full logit vector is still needed if the harness computes KL over the whole vocabulary.

Activation sparsity (TEAL) reports 1.53-1.8x but is lossy; it might fit inside KL <= 1e-2 at low sparsity, though this is unverified for 0.8B. RMSNorm/residual fusion into GEMV prologue/epilogue is standard (the Hazy instruction set does exactly this). No source showed an "exact" layer-skipping method.

### Cited Findings
- **Certified partial-head sampling.**
  - Stores an int8 shadow of the head, with per-row scale and residual group norms.
  - The upper bound is U_i = s_i<q_i,h> + sum_g |e_i^(g)| |h^(g)| + sigma, via Cauchy-Schwarz per group.
  - The shadow alone is 26% of the fp32 head's bytes.
  - CPU-only: about 1.26x on cold cache, and slower on hot cache at B=1.
  - Exact sampling via shared Gumbel noise.
  - No GPU results. — [exact-partial-head-sampling repo](https://github.com/cvs0/exact-partial-head-sampling)
- **Bit-plane exact argmax (GitHub issue).** Reports bit-identical argmax while reading 25-33% fewer head bytes. The bound becomes useful only at 6 high bits; at 4 bits it is useless. — [dgpp issue #69](https://github.com/HawkBearPig/dgpp/issues/69)
- **Exact top-m via block maxima.** A chunk whose max is not among the m largest chunk maxima holds no top-m element. — [mlx-serve PR #432](https://github.com/ddalcu/mlx-serve/pull/432)
- **Lossless vocabulary reduction** is a separate line of work (arXiv 2510.08102). — [arXiv PDF](https://arxiv.org/pdf/2510.08102)
- **TEAL (ICLR 2025).** Magnitude-thresholds hidden activations, so the matching weight columns are skipped.
  - 40-50% model-wide sparsity "with minimal performance degradation" on Llama-2/3 and Mistral.
  - Single-batch decode speedups of 1.53x at 40% and 1.8x at 50%.
  - Compatible with weight quantization. — [arXiv 2408.14690](https://arxiv.org/abs/2408.14690); [GitHub](https://github.com/FasterDecoding/TEAL)
- **Hazy megakernel fused instructions:** RMSNorm+QKV+RoPE, O-proj+residual, RMSNorm+up/gate+SiLU, down-proj+residual, RMSNorm+LM-head. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **Tensor cores for batch-1 GEMV.** Hazy runs matrix-vector work on CUDA cores on Hopper; tensor cores help only marginally on Blackwell. — [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles). AutoMegaKernel's GEMV also has no tensor-core path, with DP4A/tensor-core GEMV listed as future work. — [arXiv HTML](https://arxiv.org/html/2606.09682v1)

### Inferences
- **LM head for us.** It is already int8, so a 4-bit or 6-bit high-plane shadow plus a candidate re-read saves perhaps 25-50% of the head bytes (an estimate). At roughly 30% of the per-step bytes (if vocab ~248k), that is about 8-15% of batch-1 time.
  - **Major caveat:** if the scoring computes KL over the full distribution, the full logits (or at least the softmax normalizer) are still needed every step. Then this only works if KL is computed from returned top-k logits, or if the bound-based normalizer approximation is accurate enough. Check what the harness consumes.
  - It is legal under "no weight pruning" because all weights remain and the bound certifies the result.
- **DP4A on sm_75.** int8 dot-products with int8-quantized activations would halve the dequant ALU work in the GEMV. At batch 1 we are bandwidth-bound, so the payoff is small unless dequant is currently the limiter. At batch 32, int8 tensor-core IMMA on Turing (int8 mma.sync is supported on sm_75; general knowledge, unverified here) could beat fp16 cuBLAS for the 76%-matmul phase. Activation quantization error has to be checked against KL.
- **TEAL-style activation sparsity** is not weight pruning, but it is lossy. Low sparsity (about 20-30%) on the MLP down-proj input only might stay under KL 1e-2. A 0.8B model is likely more sensitive than 7B+ models; this is unverified.
- **Exact layer skipping.** No credible sources were found. Any skipping is approximate and would need to be validated against the top-1/KL thresholds.

### Gaps
- No GPU (let alone T4) measurements of certified LM-head bounds were found.
- No TEAL results on sub-1B or hybrid GDN models were found.
- No sources on fp16-accumulation tricks or batch-invariant kernels relevant to T4 latency were found within the call budget.

## 5. Anything demonstrated on T4 / Turing / old GPUs

### Takeaway
The only directly relevant T4 datapoint is AutoMegaKernel's int8 sweep. On T4, a portable persistent megakernel reached only 0.95-0.97x of CUDA-graphed cuBLAS, limited by 64 KB smem and one block/SM occupancy. MPK, Hazy, ReplaySSM, and STree are all evaluated on Ampere-or-newer hardware.

### Cited Findings
- **AutoMegaKernel int8 sweep** covered L4, L40S, A10G, and T4. On T4 (320 GB/s) it ran at 0.95-0.97x, "not a win," attributed to occupancy (64 KB smem, one block/SM). By contrast, L4 (300 GB/s, sm_89) gained 1.18-1.33x. — [arXiv HTML](https://arxiv.org/html/2606.09682v1)
- **MPK** evaluated only A100/H100/B200. — [arXiv HTML](https://arxiv.org/html/2512.22219v1)
- **Search** for "megakernel T4 / Turing / sm_75" returned no other Turing-specific megakernel work. — [search: AutoMegaKernel listing](https://huggingface.co/papers/2606.09682.md)

### Inferences
- **Feature split.**
  - Hopper-only (sm_90+): PDL, TMA, thread-block clusters/DSMEM.
  - Ampere+ (sm_80+): L2 persistence windows and `cp.async`. The `cp.async` claim is from PTX docs, not verified here.
  - Available on sm_75: persistent cooperative kernels, grid sync, global-memory flag/counter sync, CUDA graphs, int8 DP4A and int8/fp16 `mma.sync` tensor cores, and (per PTX docs, unverified) `prefetch.global.L2`.
- **The L4 vs T4 contrast** suggests that if a T4 megakernel is attempted, it must be designed for T4's 64 KB smem: smaller pages (4-8 KB) and multiple warps that use register double-buffering to keep loads in flight. A port of an Ampere/Hopper design would not work well.

### Gaps
- No Colab/Kaggle T4 benchmarks of megakernels, speculative decoding with MTP, or certified LM-head tricks were found.
