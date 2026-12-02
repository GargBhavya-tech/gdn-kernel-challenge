# Open-source GDN / delta-rule kernels and Qwen3-Next / Qwen3.5 inference engines (survey, Dec 2026)

Method note: sources are the projects' own source files on GitHub (read via `gh api` at HEAD of the default branch, Dec 2026), plus project docs and a few third-party pages. File links point at the default branch, so line contents may drift. Where only a search snippet was available it is marked as such.

## fla-org/flash-linear-attention: chunk_gated_delta_rule and fused_recurrent (algorithm, chunk size, precision, state layout, decode fusion)

### Takeaway
FLA is the reference that vLLM, SGLang and TRT-LLM vendor. Its decode path is a simple sequential, fp32-state, one-program-per-(V-tile, seq, head) Triton kernel with gate, beta-sigmoid and q/k L2-norm optionally fused in. Its prefill is a WY-representation chunked algorithm with BT=64. Its newest trick is a fused "kkt + triangular solve + w/u" intra-chunk kernel that uses split-precision (tf32x3 / bf16x3) dot products for the solve.

### Cited Findings
- The `fla/ops/gated_delta_rule/` directory contains `chunk.py`, `chunk_fwd.py`, `chunk_bwd.py`, `fused_recurrent.py`, `gate.py`, `naive.py`, `wy_fast.py` and a `backends/` directory — [FLA dir](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule)
- **fused_recurrent grid and layout:** a 1-D grid of `NV * N * HV` programs (V-tile x sequence x value head). Time is a sequential `tl.range(0, T)` loop inside each program. `BK = next_pow2(K)`, so the whole K dimension sits in one block. `BV = min(8, ...)` by default, or `min(16, ...)` on Hopper without `gk`. Launch uses `num_warps=1, num_stages=3` — [fused_recurrent.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- **fused_recurrent state:** default state layout is `[K, V]` per head, with optional `state_v_first=True` giving `[V, K]`. The state `b_h` is always accumulated in fp32 and `final_state` is allocated fp32. `inplace_final_state=True` aliases `ht` to `h0`, which is safe because each program reads its slice before writing it — [fused_recurrent.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- **fused_recurrent order of operations per token:** decay `b_h *= exp(g)` (optionally after computing `g = -exp(A_log)*softplus(g+dt_bias)` in-kernel via `use_gate_in_kernel`), then the optional per-K `gk` and per-V `gv` decays, then `v' = beta*(v - h^T k)`, then `h += k v'^T`, then `o = h^T q`. Further in-kernel fusions:
  - q/k L2-norm (`use_qk_l2norm_in_kernel`, eps 1e-6) followed by the `scale` multiply
  - `use_beta_sigmoid_in_kernel`
  - `allow_neg_eigval`, which gives beta*2 in the range [0, 2)

  Backward raises NotImplementedError, so this kernel is inference only — [fused_recurrent.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py)
- **chunk_fwd intra-chunk stage:** default `chunk_size=64`, and only 16/32/64 are accepted. For BT=64 (non-Intel) it runs two kernels:
  1. `chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk` with BC=16 computes the diagonal 2BCx2BC blocks of `(I+A)^-1` and writes fp32 diagonal inverses.
  2. `chunk_gated_delta_rule_fwd_kernel_inter_solve_fused` merges the off-diagonal block and computes `w` and `u` directly. This skips `recompute_w_u_fwd`.

  BT=16 or Intel falls back to the unfused `chunk_scaled_dot_kkt_fwd` (fp32 out) -> `solve_tril` -> `recompute_w_u_fwd` — [chunk_fwd.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py)
- **chunk_fwd precision:** accumulators are fp32. Some `u` dots use `allow_tf32=False`. Solve precision is set by `FLA_TRIL_PRECISION`. On TF32-capable GPUs with Triton > 3.6.0 the diagonal uses `'tf32x3'` and the off-diagonal dot uses `'bf16x3'`, otherwise `'ieee'`/`'tf32'`. `USE_RECURSIVE_DOUBLING` is enabled when the diagonal is not 'ieee'. Autotune BK/BV is `[(64,64),(128,64),(64,128)]` on Ampere-class shared-memory configs and `[(32,32),(64,64)]` otherwise — [chunk_fwd.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py)
- HF transformers' pure-PyTorch fallback `torch_chunk_gated_delta_rule` is written to match FLA's API (argument `g`, `use_qk_l2norm_in_kernel`, l2norm eps 1e-6 "to align with ... FLA"). It is replaced by the FLA kernel from the Hub when available (`@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")`) — [modeling_qwen3_5.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

### Inferences
- FLA decode does nothing clever: `num_warps=1` programs over 8-wide V tiles. It is latency- and occupancy-oriented rather than bandwidth-optimal, and engines have replaced it with "packed" variants (see below).
- The split-precision trick (hi/lo decomposition, 3 MMAs) is now used in both FLA (`bf16x3`/`tf32x3` for the triangular solve) and llama.cpp (bf16x3 for the whole chunk). This is evidence that plain bf16/fp16 single-pass MMAs inside the chunk solve were judged too inaccurate by these projects. On a T4 the analogue would be fp16 hi/lo splits on m16n8k8 HMMA (fp16 has more mantissa than bf16, so 2 terms may suffice). This is our inference, not something any repo does on sm_75.
- Triton itself dropped pre-sm_80 support for many features, so FLA's tf32x3/bf16x3 paths do not apply on T4. FLA kernels on T4 would run the fp32 fallback (not verified).

### Gaps
- `chunk_gated_delta_rule_fwd_h` (inter-chunk state recurrence) and `chunk_fwd_o` were not read in detail. Specifically, I did not verify whether h is stored per chunk in fp32 or bf16 in the current version.
- No official FLA benchmark numbers for decode/prefill on T4 or any Turing GPU were found.

## Engines: vLLM, SGLang, llama.cpp, TensorRT-LLM, MLC-LLM, HF transformers (GDN layers, conv1d state, decode state, custom kernels, T4 support)

### Takeaway
Every major engine uses FLA's chunked algorithm (BT=64) for prefill and a fused single-step recurrence for decode. They differ in four areas:
- (a) **How much is fused into the decode kernel.** The most aggressive is one kernel fusing conv1d + gating + L2-norm + delta update + gated RMSNorm + quant.
- (b) **State layout.** SGLang and vLLM packed decode use `[slots, HV, V, K]`, with K contiguous.
- (c) **State dtype.** vLLM's fused decode accepts fp32/bf16/fp16 state. SGLang has a bf16-state option.
- (d) **"ReplaySSM".** This avoids writing the full state every decode step.

llama.cpp has the only hand-written CUDA (non-Triton, non-CuTe) prefill kernel with tensor cores, but it is explicitly disabled on Turing.

### Cited Findings

**vLLM**
- The Qwen3-Next/Qwen3.5 GDN layer is `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (~3,000 lines). It imports:
  - `causal_conv1d_fn` and `causal_conv1d_update`, plus a dedicated `gdn_prefill_conv` op
  - FLA's `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule_packed_decode` and `fused_recurrent_gated_delta_rule_replayssm`
  - `l2norm_fwd`
  - `fused_gdn_decode_post_conv_mtp_triton`
  - ROCm aiter kernels `causal_conv1d_update_single_token`, `fused_rearrange_sigmoid_gdr` and `fused_gdn_decode_qkvz`

  — [qwen_gdn_linear_attn.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)
- vLLM declares `FUSED_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)`, so its fused GDN decode supports fp16 or bf16 recurrent state, not just fp32. Decode paths include `_forward_core_decode_non_spec`, `_replayssm_decode`, `_forward_core_decode_spec_fused_norm` and `_forward_core_decode_spec_post_conv_fused_norm`. Selection is controlled by `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` and `VLLM_GDN_DECODE_KERNEL` (a `cuda` option exists, with an "unsupported" reason path). Several fused paths require a bf16 model dtype and a bf16 conv state — [qwen_gdn_linear_attn.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)
- The prefill warmup comment says "All kernels use BT = chunk_size (64)" — [qwen_gdn_linear_attn.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)
- vLLM docs (v0.18) show `self.enable_packed_recurrent_decode = envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` — [vLLM docs qwen3_next v0.18](https://docs.vllm.ai/en/v0.18.0/api/vllm/model_executor/models/qwen3_next/)
- **Third-party packed decode tuned for Qwen3.5-0.8B (on GB10):** a drop-in `fused_recurrent_gated_delta_rule_packed_decode` uses one CTA per head that loops over V-tiles (BV=32, num_warps=4) instead of launching NV=4 CTAs per head. It reports 205.45 -> ~219.9 median decode tok/s (+7% end to end) in vLLM, with atol/rtol 2e-2 against FLA — [baladhurgesh97/triton-gdn-decode (HF)](https://huggingface.co/baladhurgesh97/triton-gdn-decode)

**SGLang**
- **GDN backend structure:** the backend `python/sglang/srt/layers/attention/linear/gdn_backend.py` imports:
  - `fused_gdn_gating`
  - Triton `causal_conv1d_fn` and update kernels
  - `gdn_track_ssm_state` (prefix-cache state tracking during prefill)
  - kernel backends: `TritonGDNKernel`, `CuteDSLGDNKernel`, `FlyDSLGDNKernel` (AMD), `gdn_flashinfer`, and XPU/NPU variants

  It also has env flags `SGLANG_GDN_DECODE_FUSION_*` — [gdn_backend.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/gdn_backend.py)
- **Triton backend:** `TritonGDNKernel` uses FLA `chunk_gated_delta_rule` for extend, `fused_recurrent_gated_delta_rule_packed_decode` for packed decode, `fused_sigmoid_gating_delta_rule_update` for decode/target-verify, and `fused_recurrent_linear_replayssm_decode`. Its documented state pool layout is `ssm_states: [num_slots, HV, V, K]` (V-first, K contiguous), indexed by `ssm_state_indices` — [gdn_triton.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py)
- `CuteDSLGDNKernel` (CUTLASS CuTe DSL) provides decode and extend. Extend expects a "log-space float32 gate per (token, v-head)", and the backend selects by `torch.cuda.get_device_capability()` — [gdn_cutedsl.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kernels/gdn_cutedsl.py)
- **ReplaySSM (ported from vLLM `fused_recurrent_replayssm.py`, commit 3c85112):**
  - **Problem:** plain packed decode reads and writes the full state S [HV,V,K] every step.
  - **Mechanism:** ReplaySSM keeps a per-slot ring buffer of the last L steps' (d, k, g) and writes the full state only every L steps (a "flush"). On other steps it reconstructs the readout as `S = Diag(A)·S0 + Σ_j d_j (W_j ⊙ k_j)^T`, computed in K-tiles and never materialized.
  - **Effect:** per-step state traffic roughly halves (read-only, instead of read + write).
  - **Exactness:** at L=1 it reduces algebraically to the packed decode kernel.
  - **Scope:** one kernel covers GDN (scalar gate) and KDA (per-K gate).

  — [fused_recurrent_linear_replayssm.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/linear/fused_recurrent_linear_replayssm.py)
- SGLang has benchmark scripts `benchmark/bench_linear_attention/bench_gdn_decode.py`, `bench_gdn_prefill.py`, `bench_gdn_prefill_cutedsl.py` and `benchmark/kernels/attention/bench_gdn_replayssm_decode.py`, as well as `cutedsl_gdn_mtp_ring.py` and a `gdn_blackwell` kernel package — [sglang repo search results](https://github.com/sgl-project/sglang/tree/main/benchmark/bench_linear_attention)
- A ROCm ATOM PR mentions an SGLang setting that stores the GDN SSM state in bf16 (search snippet only) — [ROCm/ATOM PR #838](https://github.com/ROCm/ATOM/pull/838)

**llama.cpp (ggml CUDA)**
- **Fused GDN op history:** PR #19504 (b8233) added fused `GGML_OP_GATED_DELTA_NET` with CPU and CUDA backends. #20340 enabled a "chunked fused GDN path". #20391 "shard columns across warps to reduce register pressure" for S_v=128. Commit e30f1fdf removed redundant state transposes and added `--fused-gdn [on|off|auto]` — [commit d28961d8](https://app.semanticdiff.com/gh/ngxson/llama.cpp/commit/d28961d81e73e32b295d0ad638f3ff14676aeeda), [commit e30f1fdf](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/commit/e30f1fdf74ea9238ff562901aa974c75aab6619b)
- **Recurrent (autoregressive) kernel, `gated_delta_net.cu`:**
  - **Grid and block:** grid `(H, n_seqs, ceil(S_v/(4*num_warps)))`. Each warp owns 4 state columns with `lanes_per_col = 32/4 = 8` lanes per column, so for S_v=128 each lane holds 16 fp32 state rows in registers (`float s_shard[rows_per_lane]`).
  - **Occupancy:** `num_warps` starts at 4 and halves while SMs would be idle.
  - **Layout and precision:** state is stored transposed (column-contiguous) and all math is fp32.
  - **Per-token loop:** `kv = S^T k`, then `delta = (v - g*kv)*beta`, then `S = g*S + k*delta`, then `o = S^T q * scale`. It loops tokens sequentially inside one launch.
  - **Extra features:** template variants for KDA (per-row gate), `keep_rs_t` per-token state snapshots (for speculative rollback), and "replay" of pending tokens.

  — [gated_delta_net.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated_delta_net.cu)
- **Tensor-core chunked kernel, `gated-delta-net-mma.cu`:**
  - **Structure:** a single kernel `gdn_single<C, V, BLOCKS>` with `__launch_bounds__(256)` and chunk size C=16. The fp32 state lives in MMA accumulator tiles in registers for the whole sequence. Each block owns a V-slice (32, 64 or 128 columns of the 128-wide head).
  - **Per chunk:** an fp32 prefix-scan of gates via warp shuffles, then `(I+A)^-1` by forward substitution, then `solved = inverse * delta`, then `out = base_output + P*solved`, then `S = decay(chunk)*S + K^T*(solved*decay_to_end)`.
  - **Precision:** every product uses bf16 hi/lo splitting with 3 MMAs (`mma(al,bh); mma(ah,bl); mma(ah,bh)`), which "preserve[s] both BF16 first-order residual terms".
  - **Pipelining:** it prefetches the next chunk's q/k rows to hide global-load latency.
  - **Path selection:** `whole_head` (V=128), `slice64`, or `slice32` with 1 or 2 blocks/SM ("Value splitting pays off when whole heads leave at least half the SMs idle").

  — [gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu)
- **T4 / sm_75 in llama.cpp:** the MMA kernel is compiled only under `AMPERE_MMA_AVAILABLE` (or AMD WMMA/MFMA). Path selection says "Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup", and it enables only GA10x, Ada, Blackwell and GB10 (not even A100). On T4, llama.cpp therefore uses the fp32 register recurrent kernel for both prefill and decode — [gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu)
- Recent llama.cpp work (#31669) replaced state rollback with "replay" of pending GDN tokens inside the GDN op, for speculative decoding — [llama.cpp commit log for gated-delta-net-mma.cu](https://github.com/ggml-org/llama.cpp/commits/master/ggml/src/ggml-cuda/gated-delta-net-mma.cu)
- The CUDA kernel reportedly gives no gain over CPU on AMD Strix Halo via HIP, and Vulkan has no GDN shader (issue at b8234) — [llama.cpp issue #20354](https://github.com/ggml-org/llama.cpp/issues/20354)

**TensorRT-LLM**
- TRT-LLM vendors FLA Triton ops under `tensorrt_llm/_torch/modules/fla/` (`chunk.py`, `chunk_delta_h.py`, `wy_fast.py`, `fused_recurrent.py`, `fused_sigmoid_gating_recurrent.py`), plus `flashinfer_chunk.py`, `cached_replay.py` and `flashinfer_cached_replay.py`. The mixer is `tensorrt_llm/_torch/modules/mamba/gdn_mixer.py` — [TRT-LLM fla dir](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/modules/fla)

**FlashInfer / cuDNN**
- FlashInfer exposes `gated_delta_rule_decode`, with K-major state `[B, HV, K, V]`, and `chunk_gated_delta_rule`, with backends `auto | flashinfer | cake_gdn | cudnn | sm120_cute`. `auto` uses native SM90/SM100/SM120 kernels — [FlashInfer gdn_prefill docs](https://docs.flashinfer.ai/api/gdn_prefill.html), [gdn_decode docs](https://docs.flashinfer.ai/generated/flashinfer.gdn_decode.gated_delta_rule_decode.html)
- **cuDNN "frost_fe" fused GDN decode/verify:**
  - **What is fused:** one CuTe-DSL kernel per step, after the FP8 QKVZ projection, covering the BA projection, causal conv1d + SiLU, q/k RMS scaling, gated delta-rule update, gated RMSNorm, static FP8 output quant, and the conv-history shift.
  - **State handling:** 128x128 fp32 state rows stay in registers and move through padded shared memory via `cp.async.bulk`.
  - **Launch geometry:** one CTA (256 threads) per (request, V-head), with an optional 2-CTA cluster splitting the state rows. Geometry is chosen from request count and SM count, and PDL is optional.
  - **Performance (GB200):**

    | Step | `frost` | `frost_fe` |
    |---|---|---|
    | Decode, 1 request | 8.58 µs | 4.90 µs |
    | Verify, T=6 | 15.01 µs | 12.77 µs |

  - **End to end:** time per output token improves ~4.6% from the kernel alone.
  - **Support:** SM100/SM120 only, cc 11.x declined, experimental.

  — [cuDNN gdn_decode_flashinfer_backend](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)
- The MLSys 2026 FlashInfer contest (GDN decode/prefill on B200) winner report cites ~9.3 µs decode and ~239 µs prefill average and a 1.58x official speedup — [arXiv 2607.16831](https://arxiv.org/abs/2607.16831)

**MLC-LLM / HF transformers**
- MLC-LLM has a `python/mlc_llm/model/qwen35/qwen35_model.py` model definition (TVM/TIR-compiled). Its kernel details were not inspected — [mlc-llm qwen35](https://github.com/mlc-ai/mlc-llm/blob/main/python/mlc_llm/model/qwen35/qwen35_model.py)
- HF transformers Qwen3.5 uses Hub kernels when available (`causal_conv1d_update` / `causal_conv1d_fn` from the `causal_conv1d` package, `chunk_gated_delta_rule` from FLA), otherwise PyTorch fallbacks. The conv state is updated by `causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)` at decode — [modeling_qwen3_5.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

### Inferences
- **T4 support.** No engine ships a GDN kernel specifically tuned for sm_75. Triton-based paths (vLLM, SGLang, TRT-LLM, FLA) may run on T4, but their fast fused variants often assume bf16, which T4 lacks natively. CuTe-DSL, FlashInfer and cuDNN paths are SM90+/SM100+/SM120. llama.cpp's fp32 recurrent kernel is the only clearly T4-compatible custom CUDA GDN kernel, and its MMA kernel is gated off on Turing. Our custom backbone is therefore already in territory nobody else has optimized.
- **Candidate ideas not yet in our backbone (to check against our code):**
  1. **ReplaySSM-style decode.** Avoid writing the 128x128 state every step and write only every L steps. This keeps state in HBM unchanged across calls (no cross-call caching), so it should not violate the rules, but it changes numerics slightly (reconstruction order).
  2. **fp16/bf16 recurrent state storage with fp32 compute.** vLLM allows fp16 state, which halves state traffic. Accuracy vs our KL<=1e-2 budget must be measured.
  3. **One mega-fused decode kernel per GDN layer.** Fuse conv1d + conv-state shift + gating + L2-norm + delta update + gated RMSNorm, as cuDNN frost_fe does. Even on T4 this removes several launches per layer per token.
  4. **Single-kernel chunked prefill with state resident in registers across chunks and C=16 chunks.** This is llama.cpp's design. We could port it to T4 using fp16 m16n8k8 HMMA with hi/lo splitting.
  5. **V-slicing the state across CTAs when heads < SMs/2.** T4 has 40 SMs and Qwen3.5-0.8B has 16 V-heads per GDN layer (model config not verified in this survey), so batch-1 prefill/decode would leave SMs idle without V-splitting.
  6. **Choosing the V-tile loop in one CTA per head versus many CTAs per head by batch size.** The Qwen3.5-0.8B packed-decode repo got +7% from this.
- **Back-of-envelope state traffic (our inference; assumes 16 heads x 128x128 fp32 state x 18 GDN layers):** state per sequence is ~18.9 MB. At batch 32, read+write is ~1.2 GB per decode step, about 3.8 ms at T4's ~320 GB/s peak. If our decode b32 step (~11 ms) spends noticeable time in GDN state I/O, fp16 state (halving it) and/or ReplaySSM (dropping the write) are the highest-leverage ideas. If our state is already fp16, ReplaySSM is still applicable.

### Gaps
- No published GDN benchmark numbers on T4/Turing from any engine were found.
- vLLM `fused_gdn_decode_post_conv_mtp_triton` and `gdn_prefill_conv` internals were not read.
- I could not confirm whether vLLM's `VLLM_GDN_DECODE_KERNEL=cuda` is a hand-written CUDA kernel or which architectures it supports.
- SGLang's CuTe-DSL GDN kernel internals and its minimum SM were not read beyond the capability check.
- MLC-LLM's GDN implementation details (TIR schedule, chunked or not) are unknown.
- ReplaySSM's measured speedups were not found, though benchmark scripts exist. Its numerics with fp16 state are also unknown.

## Other notable repos and tricks (TileLang, ThunderKittens, Mamba, community ports, older GPUs)

### Takeaway
Within this budget, the transferable tricks came from the engines above, not from TileLang/ThunderKittens examples (not inspected). The recurring patterns are:
- state resident in registers for the whole sequence (llama.cpp MMA, cuDNN frost_fe)
- split-precision tensor-core products to keep fp32-like accuracy
- per-token state snapshots or replay buffers for speculative/multi-token decode
- runtime launch geometry chosen from SM count and batch size

### Cited Findings
- **NVIDIA Megatron-Core** ships a `fused_recurrent_gated_delta_rule_update` op (recurrent GDR forward) under `core.ssm.ops.gdp` — [Megatron-Core docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.ssm.ops.gdp.fused_recurrent.html)
- **Modular MAX** has a Mojo `gated_delta` state-space kernel for Qwen3.5, described in search results as a prefill-oriented two-pass design (search snippet; not read in full) — [Modular gated_delta docs](https://docs.modular.com/max/api/kernels/state_space/gated_delta/)
- **AWS Neuron** has a Qwen3.5 GDN NKI kernel for prefill, plus a companion batched single-token decode kernel (search snippet) — [qwen35-deltanet-neuron-kernels](https://huggingface.co/jburtoft/qwen35-deltanet-neuron-kernels)
- **Multi-token decode / speculative verify:**
  - cuDNN verify processes T draft tokens in one launch, writing each token's state to its own slot, up to 35 tokens per request on cc 10.0 — [cuDNN doc](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)
  - llama.cpp's `keep_rs_t` writes per-token snapshots — [gated_delta_net.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated_delta_net.cu)
- **Reproducible fused kernels:** cuDNN frost_fe exposes all tuning knobs as compile-time options that keep fp32 arithmetic unchanged, so outputs stay bitwise identical to the reference backend — [cuDNN doc](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend.md)

### Inferences
- Multi-token decode (speculative) is not applicable to our rules unless the harness supplies multiple tokens, so it is lower priority.
- For prefill on T4, the closest existing design to copy is llama.cpp's `gdn_single` (C=16, register-resident state, V-slicing). The main porting work is replacing bf16x3 `mma.m16n8k16.bf16` with sm_75 `mma.m16n8k8.f16` (hi/lo fp16 split). Whether 2 MMAs (hi*hi + cross term) are enough to meet KL<=1e-2 would need a test.

### Gaps
- TileLang linear-attention examples, ThunderKittens linear-attention kernels, mamba_ssm/causal-conv1d CUDA internals (including sm_75 builds) and the NVlabs GatedDeltaNet repo were not inspected because of the tool-call budget.
- No repository reporting delta-rule speedups on consumer Turing/Volta GPUs (T4, RTX 20xx) was found.
