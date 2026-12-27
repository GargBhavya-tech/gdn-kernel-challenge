# Gated DeltaNet Kernel Challenge: submission

Five CUDA C++ kernels and a complete backbone for Qwen3.5-0.8B. On an NVIDIA L4 with the scored shapes, the whole model runs
**7.39x** faster than the baseline (geometric mean of the five scenarios) and passes every check in `evaluate.py`.

- [Run it](#run-it)
- [Results](#results)
- [What is in this directory](#what-is-in-this-directory)
- [How the kernels work](#how-the-kernels-work)
- [How the backbone works](#how-the-backbone-works)
- [Approximations and accuracy](#approximations-and-accuracy)
- [Limits](#limits)
- [How it follows the rules](#how-it-follows-the-rules)
- [Own work and existing code](#own-work-and-existing-code)
- [Troubleshooting](#troubleshooting)

## Run it

### What it needs

| | |
|---|---|
| GPU | NVIDIA L4 (24 GB), the scoring GPU. Others: see [Limits](#limits) |
| CUDA toolkit | `nvcc`; measured with 13.0 |
| Python packages | `torch` (measured with 2.14.0), `safetensors`, `huggingface_hub`, as in the handout's `requirements.txt` |
| Extra packages | none, so there is no `requirements.txt` here |
| Model | `Qwen/Qwen3.5-0.8B`, or a local copy in `GDN_MODEL_PATH` |
| Write access | to this directory: the compiled kernels are cached in `.build/` |

There is no build step. The first import compiles `gdn_kernels.cu` for the GPU in the machine, which takes about 40 seconds on the L4 machine we
used. Later runs reuse the library.

### On a machine with a GPU

Put this directory into the handout folder, next to `evaluate.py`, as `my_submission`. Then, from the handout folder:

```bash
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B

python evaluate.py my_submission                  # everything; writes my_submission/score.json
python evaluate.py my_submission --quick          # the same with fewer timing repetitions
python evaluate.py my_submission --kernels-only   # only the five kernels
python evaluate.py my_submission --e2e-only       # only the backbone
python evaluate.py my_submission --slots gdn_decode --kernels-only --quick   # one kernel
python evaluate.py my_submission --test-set FILE  # the backbone's correctness on another test set
```

If `nvcc` is not on the `PATH` or in `/usr/local/cuda/bin`, set `GDN_NVCC` to its full path.

### On an L4 through Modal

With the organizers' `modal_eval.py` (section 2 of their GPU and scoring document) next to `evaluate.py`:

```bash
pip install modal
modal setup
modal run modal_eval.py --args "my_submission"
```

We ran exactly this, on an unchanged copy of the handout: every check passed.

### Use it from Python

Run this from the handout folder:

```python
import torch
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

path = model_path()
sub = load_submission("my_submission")
bb = sub.backbone(load_weights(path), load_dims(path))

ids = torch.randint(0, 248000, (8, 512), device="cuda")   # [batch, prompt length]
logits = bb.prefill(ids, max_len=512 + 32)                # [8, 248320], room for 32 decode steps
for _ in range(32):
    logits = bb.decode(logits.argmax(-1))                 # one new token per sequence
```

## Results

NVIDIA L4, CUDA 13.0, PyTorch 2.14.0. These are the shapes and scenarios of the scoring document, timed with the handout's code. The
end-to-end times come from one full run of this version. The five kernels have not changed since 19 December, and their times are from
the full run of that day.

### End to end

| Scenario | Points | Baseline, ms | Ours, ms | Speedup |
|---|---|---|---|---|
| `prefill_b1_t4096` | 5 | 630.96 | 94.93 | 6.64x |
| `prefill_b8_t512` | 5 | 578.93 | 92.89 | 6.20x |
| `prefill_b8_t4096` | 10 | 5118.67 | 797.64 | 6.41x |
| `decode_b1_ctx4096` | 10 | 44.19 | 3.42 | 12.92x |
| `decode_b64_ctx1024` | 10 | 68.23 | 10.57 | 6.45x |
| **Geometric mean** | | | | **7.39x** |

Decode times are per step. The handout's code times single steps, while the final scoring times 32 steps together; timed that way, a step
takes 3.61 ms at batch 1 and 11.23 ms at batch 64. A speedup here is the
median of the ratios of each round, as `evaluate.py` computes it, so it can differ a little from the ratio of the two times. Over our last
six full runs the end-to-end number was between 7.15x and 7.39x.

### Kernels

| Kernel | Shape | Points | Baseline, ms | Ours, ms | Speedup |
|---|---|---|---|---|---|
| `gdn_prefill` | 64 x 512 | 10 | 115.1 | 2.651 | 43.43x |
| `gdn_prefill` | 1 x 16384 | 5 | 94.72 | 1.433 | 66.09x |
| `gdn_decode` | B = 512 | 10 | 22.85 | 4.807 | 4.75x |
| `gdn_decode` | B = 64 | 5 | 2.803 | 0.6021 | 4.66x |
| `gated_rmsnorm` | N = 1,048,576 | 2 | 37.73 | 3.469 | 10.88x |
| `gated_rmsnorm` | N = 1,024 | 2 | 0.041 | 0.0092 | 4.44x |
| `conv1d_prefill` | 64 x 512 | 2 | 96.63 | 3.557 | 27.16x |
| `conv1d_prefill` | 1 x 16384 | 1 | 48.21 | 1.843 | 26.15x |
| `conv1d_decode` | B = 512 | 2 | 1.571 | 0.2734 | 5.75x |
| `conv1d_decode` | B = 64 | 1 | 0.1321 | 0.0389 | 3.39x |

### Correctness

| Check | Result | Limit |
|---|---|---|
| Five kernels, all cases of `evaluate.py` | 58 of 58 pass | all |
| Backbone, top-1 agreement on the development set | 99.82% of 1,712 positions (99.36% to 99.82% over our versions) | at least 98% |
| Backbone, mean KL divergence on the development set | 1.1e-3 | below 1e-2 |
| GPU memory, batch 64 with 4,096 tokens and 256 steps | 8.3 GiB peak, with the base model loaded | 24 GB |

## What is in this directory

| File | What it does |
|---|---|
| `solution.py` | The five kernel functions and `Backbone`: the file the evaluator loads |
| `gdn_kernels.cu` | All CUDA kernels and their launch functions |
| `gdn_lib.py` | Compiles the kernels with the handout's `load_cuda`, binds them through `ctypes`, picks the prefill kernel for the GPU |
| `gdn_backbone.py` | The backbone: weight layout, prefill, the decode step and its CUDA graph |
| `gdn_quant.py` | Rounds the decode weights to int8 and int4 with GPTQ when the backbone is built |
| `docs/*.pdf` | One page per kernel and one for the backbone |

## How the kernels work

Each kernel reads its inputs once, keeps everything in between in registers or shared memory, and writes its outputs once. The baseline
runs a chain of PyTorch operations and stores every intermediate result in GPU memory.

### conv1d_prefill

The causal width-4 convolution with SiLU. One block takes 512 channels and 64 tokens, and one thread takes 4 channels. The thread walks
down the tokens with the last three inputs in registers. The block that holds the last token also writes the convolution state.
Details: [docs/conv1d_prefill.pdf](docs/conv1d_prefill.pdf).

### conv1d_decode

One step of the same convolution. One thread takes 4 channels, shifts their packed 64-bit states, computes the dot products and SiLU,
and writes the states back. Details: [docs/conv1d_decode.pdf](docs/conv1d_decode.pdf).

### gated_rmsnorm

One warp takes 4 rows, and each lane holds 4 of a row's 128 values. The warp sums the squares with shuffles and applies norm, weight and
gate in the same pass. Details: [docs/gated_rmsnorm.pdf](docs/gated_rmsnorm.pdf).

### gdn_decode

One step of the recurrence. One block takes one head of one sequence, and each of its 128 threads owns one value column of the state. We
write the output in terms of the old state, so both products with the state come from a single read of it:

```text
delta = beta (v - d S^T k)      o = d S^T q + delta (k.q)      S <- d S + k delta^T
```

Details: [docs/gdn_decode.pdf](docs/gdn_decode.pdf).

### gdn_prefill

The recurrence over a whole prompt, in chunks of 16 tokens. One block keeps the state of one head in registers for the whole prompt and
works as a pipeline over the chunks. In step n:

| Warps | Work |
|---|---|
| State warps | apply chunk n to the state, on bf16 tensor cores |
| Helper warps | compute the coefficients of chunk n + 1 |
| The same helpers | load chunk n + 2 from GPU memory |

- The accumulators that hold the state are, once rounded to bf16, the operand of the next multiply. Reading the state moves no data.
- Only a 16 x 16 triangular inverse is serial. It is split into 8 x 8 blocks that are solved together, in 7 steps.
- With one sequence there are only 16 heads, too few for the GPU, so two blocks share a head and each has more helpers.

Details: [docs/gdn_prefill.pdf](docs/gdn_prefill.pdf).

## How the backbone works

The backbone computes all 24 layers for every token and returns real logits for all 248,320 vocabulary entries. Details:
[docs/backbone.pdf](docs/backbone.pdf).

### Prefill

- **Fused projections.** The four input projections of a GDN layer are stored as one matrix, and so are the q, k and v projections of an
  attention layer and the two input projections of an MLP.
- **Slices.** The MLP and the GDN projections run a few hundred rows at a time through small buffers. The wide intermediate results then
  stay in the L2 cache. The slice sizes were timed on an L4.
- **Last layer.** Only the last token's logits are returned. In the last layer, the other tokens therefore compute the keys and values
  that this token reads, and nothing else. Its logits come from the LM head of a decode step (below), which reads fewer bytes than fp16.
- **Large prompts.** Prefills above 65,536 tokens run a few sequences at a time, which bounds the memory.

### Decode

- **One CUDA graph** holds a whole step, from token ids to logits. It is captured once per batch size and cache length.
- **int8 weights.** A decode step is mostly limited by reading weights. Two kernels multiply with int8 weights: `gemv8` at batch 1 and 2,
  `gemm8tc` on tensor cores from batch 3 to 64. Above batch 32 the output projections use cuBLAS in bf16.
- **GPTQ rounding.** While it is being built, the backbone writes 64 short texts itself, records the inputs of every matmul, and uses them
  to round the weights with less error. It needs no data file. On the L4 this adds about 12 seconds to the build, which is not timed.
- **Two-stage LM head at batch 1.** An int4 copy of the weights gives all logits. Every token within 8 logits of the best one is then
  computed again in int8.
- **Deferred state updates.** A layer keeps its last updates in a short list and folds them into the state every 9th step, so it seldom
  writes the whole state. The state is stored in 10 bits per value, a third less to read than fp16: a step at batch 64 takes 1.08x less time. The layers take turns: every step folds exactly 2 of the 18. The last 4 convolution inputs are a ring: a step reads 3 and overwrites the oldest, with identical results and 1.6% less time at batch 64.
- **int8 key/value cache,** with one scale per vector.

## Approximations and accuracy

The rules allow approximations that pass the correctness check. These are all of ours:

| Where | Approximation |
|---|---|
| Decode matmuls | weights in int8, with one scale per 64 weights |
| LM head at batch 1 | logits more than 8 below the best come from int4 weights |
| Decode state | 10-bit integers, three in a 32-bit word, with one fp32 scale per column |
| Keys and values in decode | int8, with one fp32 scale per vector |
| `gdn_prefill` | tensor-core operands in bf16, sums and state in fp32 |

Prefill matmuls use the original bf16 weights, except the LM head of the last token, which is the one of a decode step. The five scored kernels use no quantized weights.

We also wrote a harder test than the development set: 34,752 positions over 11 kinds of input, at batch 1 to 64. The backbone agrees with
the base model on 99.30% of them, with a mean KL of 8.1e-4. Two artificial inputs are at the limit of 98%: text sampled at temperature 1.6
(98.23%) and random tokens (98.05%). Earlier versions got 97.5% to 98.3% there, and single batch sizes can be lower. With only our five
kernels in the organizers' pipeline, which has no quantized weights, the same run gave 98.73% and 98.44% on those two. Every mismatch of the
full backbone was at a position where the base model's two best logits were less than 0.3 apart.

## Limits

- **Sizes:** batch 1 to 64, prompts of 1 to 4,096 tokens and up to 256 decode steps, as the task asks. The five kernels take any batch size
  and length.
- **Other GPUs:** the code picks fp16 kernels for GPUs without bf16 tensor cores, such as a T4. An earlier version passed all checks on a
  T4; this version has only been run on an L4.
- **Tuning:** the slice sizes and the batch limits between kernels were chosen on an L4. Elsewhere the results stay correct, but the speed may
  not be the best possible.

## How it follows the rules

| Rule | Here |
|---|---|
| All five kernels defined | yes, all five are our own CUDA kernels |
| One-page PDF per kernel and for the backbone | six PDFs in `docs/` |
| Extra libraries listed | none used |
| Same model, no layers or tokens skipped | yes; the last layer computes for every token whatever the returned logits depend on |
| General code, no caching of results, no input detection | code paths depend only on batch size, length and GPU |
| No process-global state changed | no PyTorch or CUDA settings, environment variables or patches; work runs on PyTorch's current stream |
| Code stays in the submission directory | yes; `gdnbench/` and `evaluate.py` are unchanged |

## Own work and existing code

**Own:** all kernels in `gdn_kernels.cu`, the weight layouts, the decode graph and cache structure, the batched GPTQ code, and the way these
parts are combined.

**Existing code that we call:**

- the handout's `gdnbench.cuda.load_cuda`, which compiles and loads the kernels;
- PyTorch: cuBLAS matmuls, scaled dot-product attention in prefill, softmax, indexing and `CUDAGraph`;
- NVIDIA's `cuda_bf16.h` and `cuda_fp16.h` conversions.

**Structure taken from the handout:** `gated_rmsnorm` starts from the same layout as `examples/cuda_rmsnorm`. The layer, attention and
rotary-embedding formulas follow `gdnbench/model.py`.

**Published ideas that we implemented ourselves, without using the authors' code:**

| Idea | Source | Used in |
|---|---|---|
| Delta rule in chunks | Yang et al., arXiv:2412.06464 | `gdn_prefill` |
| State as a base plus pending updates | DeltaLog, arXiv:2608.15533; ReplaySSM, arXiv:2610.13778 | decode |
| Recurrent state in few bits | studied in arXiv:2611.38968 and arXiv:2610.39931; the 10-bit format is ours | decode |
| Weight rounding | GPTQ, arXiv:2210.17323 | `gdn_quant.py` |
| Quantized weights on tensor cores, int8 conversion by byte permutes | Marlin (IST-DASLab) | `gemm8tc` |
| Attention without storing the scores | FlashAttention, arXiv:2205.14135 | `attn_fa`, only on GPUs without bf16 |
| Output head in two stages | FlashHead, arXiv:2603.14591 | `head4` |
| Quantized key/value cache | KIVI, arXiv:2402.02750 | decode |
| MLP of a prefill in pieces | PrefillOnly, arXiv:2505.07203 | prefill slices |

## Troubleshooting

| Message | What to do |
|---|---|
| `nvcc not found; set GDN_NVCC` | Install the CUDA toolkit, or set `GDN_NVCC` to the full path of `nvcc` |
| `nvcc failed: ...` | The toolkit must support the GPU. The compiler's own message follows |
| Permission error on `.build` | Make this directory writable |
| Out of memory on a small GPU | Add `--share-weights` to the `evaluate.py` command |
| The first run seems to hang at the start | It is compiling the kernels; this happens once |
