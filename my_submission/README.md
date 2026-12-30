# Gated DeltaNet Kernel Challenge: our submission

Qwen3.5-0.8B is a small language model. We rewrote the parts that run on the GPU, and on an NVIDIA L4 the whole model now runs **7.39x**
faster than the baseline. It passes every check in `evaluate.py`.

- [The idea in one minute](#the-idea-in-one-minute)
- [Words we use](#words-we-use)
- [Run it](#run-it)
- [Results](#results)
- [What is in this folder](#what-is-in-this-folder)
- [How the kernels work](#how-the-kernels-work)
- [How the whole model works](#how-the-whole-model-works)
- [Where we approximate, and how accurate it is](#where-we-approximate-and-how-accurate-it-is)
- [Limits](#limits)
- [How we follow the rules](#how-we-follow-the-rules)
- [What is ours and what is not](#what-is-ours-and-what-is-not)
- [If something goes wrong](#if-something-goes-wrong)

## The idea in one minute

Think of the GPU as a kitchen with thousands of cooks. The cooks are fast, but the food is in a storage room down the hall. Most of the
time is lost walking.

The baseline walks to the storage room after every small step. It fetches some numbers, does one thing, puts them back, and then fetches
them again for the next step. Our code fetches the numbers once, does all the steps while they are at hand, and puts the answer back once.

The model has two jobs, and they are slow for different reasons:

| Job | What happens | Why it is slow | What we did |
|---|---|---|---|
| Prefill | The model reads your prompt, all tokens at once | A lot of arithmetic | Better use of the GPU's matrix units, and fewer trips to memory |
| Decode | The model writes the answer, one token at a time | It reads all its weights again for every token | Smaller numbers, so there is less to read |

## Words we use

| Word | Meaning |
|---|---|
| Token | A word or a piece of a word |
| Weights | The numbers the model learned in training |
| Layer | One stage of the model. This one has 24: 18 Gated DeltaNet layers and 6 attention layers |
| Kernel | A small program that runs on the GPU |
| Thread, warp, block | One worker, a team of 32 workers, and a group of teams |
| Registers, shared memory, GPU memory | The worker's hands, the table of the group, and the storage room: from fastest to slowest |
| Tensor cores | Special GPU units that multiply small matrices very fast |
| Matmul | Matrix multiplication, the most common calculation in the model |
| State | The memory of a Gated DeltaNet layer: a table of 128 x 128 numbers for each of its 16 heads |
| fp32, bf16, fp16, int8, int4 | Number formats with 32, 16, 16, 8 and 4 bits. Fewer bits are faster to read but less exact |
| Logits | The score the model gives to every possible next token |
| B, T, N | Number of sequences, tokens per sequence, and rows |

## Run it

### What you need

| | |
|---|---|
| GPU | NVIDIA L4 (24 GB), the scoring GPU. For others, see [Limits](#limits) |
| CUDA toolkit | `nvcc`. We used 13.0 |
| Python packages | `torch` (we used 2.14.0), `safetensors` and `huggingface_hub`, as in the handout's `requirements.txt` |
| Extra packages | None, so there is no `requirements.txt` here |
| Model | `Qwen/Qwen3.5-0.8B`, or a local copy in `GDN_MODEL_PATH` |
| Write access | To this folder, because the compiled kernels are saved in `.build/` |

You do not have to build anything. The first run compiles `gdn_kernels.cu` for your GPU, which took about 40 seconds on our L4 machine.
Later runs use the saved result.

### On a machine with a GPU

Put this folder next to `evaluate.py` in the handout and call it `my_submission`. If you cloned our repository, it is already there. Then
run this from the folder that contains `evaluate.py`:

```bash
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B

python evaluate.py my_submission                  # everything; writes my_submission/score.json
python evaluate.py my_submission --quick          # the same, with fewer repetitions
python evaluate.py my_submission --kernels-only   # only the five kernels
python evaluate.py my_submission --e2e-only       # only the whole model
python evaluate.py my_submission --slots gdn_decode --kernels-only --quick   # one kernel
python evaluate.py my_submission --test-set FILE  # accuracy on another test set
```

If the computer cannot find `nvcc`, set `GDN_NVCC` to its full path.

### On an L4 through Modal

Save the organizers' `modal_eval.py` (section 2 of their GPU and scoring document) next to `evaluate.py`. Then:

```bash
pip install modal
modal setup
modal run modal_eval.py --args "my_submission"
```

We did exactly this with a fresh clone of our repository, and every check passed.

### Use it in your own Python code

Run this from the folder that contains `evaluate.py`:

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

We measured on an NVIDIA L4 with CUDA 13.0 and PyTorch 2.14.0, using the handout's own timing code and the sizes from the scoring document.

### The whole model

| Scenario | Points | Baseline, ms | Ours, ms | Speedup |
|---|---|---|---|---|
| `prefill_b1_t4096` | 5 | 630.96 | 94.93 | 6.64x |
| `prefill_b8_t512` | 5 | 578.93 | 92.89 | 6.20x |
| `prefill_b8_t4096` | 10 | 5118.67 | 797.64 | 6.41x |
| `decode_b1_ctx4096` | 10 | 44.19 | 3.42 | 12.92x |
| `decode_b64_ctx1024` | 10 | 68.23 | 10.57 | 6.45x |
| **Average (geometric mean)** | | | | **7.39x** |

- The numbers change a little from run to run. Our last seven full runs gave between 7.15x and 7.53x. The table shows a run from 23 December.
  After it we made one small change to decode, and the full run with that change gave 7.53x.
- Decode times are for one step. The handout times single steps, but the final scoring times 32 steps together. Timed that way, the version in
  the table needs 3.61 ms per step for one sequence and 11.23 ms for 64.
- `evaluate.py` compares the two versions round by round and takes the middle value. So a speedup can differ a little from the two times next to it.

### The five kernels

These times are from 19 December. The kernels have not changed since then.

| Kernel | Size | Points | Baseline, ms | Ours, ms | Speedup |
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

### Is it still correct?

| Check | Result | Limit |
|---|---|---|
| The five kernels, all cases of `evaluate.py` | 58 of 58 pass | all |
| Our top token is the same as the original model's (development set) | 99.82% of 1,712 positions | at least 98% |
| Mean KL divergence: how far our scores are from the original ones | 1.1e-3 | below 1e-2 |
| GPU memory at 64 sequences, 4,096 tokens and 256 steps | 8.3 GiB, with the original model also loaded | 24 GB |

## What is in this folder

| File | What it does |
|---|---|
| `solution.py` | The file the evaluator loads: the five kernel functions and `Backbone` |
| `gdn_kernels.cu` | All our GPU kernels |
| `gdn_lib.py` | Compiles the kernels, makes them callable from Python, and picks the prefill kernel that suits the GPU |
| `gdn_backbone.py` | The whole model: prefill and decode |
| `gdn_quant.py` | Rounds the weights to 8 and 4 bits while the model loads |
| `docs/*.pdf` | One page for each kernel and one for the whole model |

## How the kernels work

All five follow the same plan. Read the input once, keep everything in the fast memory while working, and write the answer once.

### conv1d_prefill

It mixes every token with the three tokens before it. One thread takes 4 of the 6144 channels and walks down 64 tokens, and it keeps the last
three inputs in registers so that it never has to fetch them again. The block with the last token also saves the last four inputs, because
decode needs them later. More: [docs/conv1d_prefill.pdf](docs/conv1d_prefill.pdf).

### conv1d_decode

This is the same mixing for one new token. The four remembered inputs of a channel fit into 64 bits, so we shift them like beads on a string:
the oldest falls off and the new one goes on. More: [docs/conv1d_decode.pdf](docs/conv1d_decode.pdf).

### gated_rmsnorm

It brings each row of 128 numbers to a standard size, then turns every number up or down. One warp takes 4 rows, and each thread holds 4
numbers of a row. The threads add up their parts in pairs until everyone knows the total. More:
[docs/gated_rmsnorm.pdf](docs/gated_rmsnorm.pdf).

### gdn_decode

It updates the memory of a Gated DeltaNet layer with one new token. For each token, the layer fades the old memory a little, checks what the
memory already says, writes only the difference, and then looks up its answer.

Done in that order, the big table would be read twice. We changed the formulas so that both lookups use the old table, and one read is enough:

```text
delta = beta (v - d S^T k)      o = d S^T q + delta (k.q)      S <- d S + k delta^T
```

More: [docs/gdn_decode.pdf](docs/gdn_decode.pdf).

### gdn_prefill

It does the same for a whole prompt. The hard part is that every token needs the table that the token before it left behind, so the tokens
seem to have to wait in line.

We take 16 tokens at a time. Their effect on each other fits into a small 16 x 16 triangle. Once the triangle is solved, all 16 can use the big
table together. The work runs like an assembly line. In step n:

| Who | Work |
|---|---|
| State warps | use tokens of group n to read and update the table, on tensor cores |
| Helper warps | solve the triangle of group n + 1 |
| The same helpers | fetch group n + 2 from GPU memory, so nobody waits for it later |

- The table stays in registers from the first token to the last. The tensor cores also add up their results in those registers, so using the
  table moves no data.
- Only the triangle has to be solved in order. We cut it into 8 x 8 pieces and solve them side by side, in 7 steps.
- With one sequence there are only 16 heads, too few to keep the GPU busy. Two blocks then share a head, and each has more helpers.

More: [docs/gdn_prefill.pdf](docs/gdn_prefill.pdf).

## How the whole model works

We run all 24 layers for every token and return a real score for all 248,320 entries of the vocabulary. The summary on one page is
[docs/backbone.pdf](docs/backbone.pdf).

### Prefill: reading the prompt

- We join small matrices that use the same input, so there are fewer and larger multiplications.
- Some layers produce very wide results. We work on a few hundred rows at a time, so these results stay in the GPU's cache and skip the slow
  main memory. We timed the sizes on an L4.
- Only the scores after the last token are returned. In the last layer, the other tokens compute only what this last token reads from them
  (their keys and values).
- Prompts with more than 65,536 tokens in total run a few sequences at a time, so the memory does not overflow.

### Decode: writing the answer

- The weights have 8 bits instead of 16, so there is half as much to read. One kernel (`gemv8`) handles 1 or 2 sequences, and another (`gemm8tc`)
  handles 3 to 64 on tensor cores. Above 32 sequences the output projections stay in 16 bits.
- Rounding to 8 bits makes small errors. While it loads, the model writes 64 short texts, and we use them to round in a way that makes the errors
  cancel out better. The method is called GPTQ. It needs no extra data file and adds about 12 seconds to loading, which is not timed.
- With one sequence, the last matrix runs in two rounds. A rough 4-bit copy scores every token. Every token within 8 points of the best is then
  scored again in 8 bits.
- Rewriting the whole state table for every token is slow. So each layer writes its changes on a short list and adds the list to the table every
  9th step. The layers take turns, and each step updates exactly 2 of the 18.
- The table uses 10 bits per number, a third less to read than 16 bits. With 64 sequences this made a step 1.08x faster.
- The last 4 convolution inputs sit in a ring. A step reads three and overwrites the oldest, with exactly the same results. With 64 sequences
  this saves 1.6% of a step.
- The attention keys and values are stored in 8 bits.
- One whole step is recorded as a CUDA graph. The GPU can then replay it without waiting for Python.

## Where we approximate, and how accurate it is

The rules allow approximations if the accuracy check passes. This is the full list:

| Where | What we round |
|---|---|
| Decode matmuls | Weights in int8, with one scale per 64 weights |
| Last matrix, with one sequence | Scores more than 8 below the best come from int4 weights |
| State table in decode | 10-bit numbers, three in a 32-bit word, with one fp32 scale per column |
| Keys and values in decode | int8, with one fp32 scale per vector |
| `gdn_prefill` | bf16 going into the tensor cores; all sums and the state are fp32 |

Prefill uses the original bf16 weights, except for the scores of the last token, which come from the same last matrix as in decode. The five scored
kernels use no rounded weights.

The development set is small, so we wrote a harder test: 34,752 positions, 11 kinds of text, and 1 to 64 sequences.

- Our top token matches the original model at 99.30% of the positions. The mean KL is 8.1e-4.
- Two unnatural inputs come close to the limit of 98%: very random writing (temperature 1.6) with 98.23%, and random tokens with 98.05%. Earlier
  versions got 97.5% to 98.3% there, and a single batch size can be lower.
- For comparison, the organizers' own pipeline with only our five kernels, and no rounded weights, gets 98.73% and 98.44% on those two.
- Every time our model disagreed, the original model was nearly undecided: its two best scores were less than 0.3 apart.

## Limits

- The whole model supports 1 to 64 sequences, prompts of 1 to 4,096 tokens and up to 256 decode steps, as the task asks. The five kernels take
  any number of sequences and any length.
- On GPUs without bf16 tensor cores, such as a T4, the code switches to fp16 kernels. An earlier version passed all checks on a T4. We have run
  this version only on an L4.
- We chose the piece sizes and the switch points between kernels on an L4. On another GPU the results stay correct, but other settings may be
  faster.

## How we follow the rules

| Rule | What we do |
|---|---|
| All five kernels defined | Yes, and all five are our own CUDA kernels |
| One page per kernel and one for the backbone | Six PDFs in `docs/` |
| Extra libraries listed | We use none |
| Same model, no skipped layers or tokens | Yes. In the last layer, every token computes all that the returned scores depend on |
| General code, no saved results, no recognizing of test inputs | The code looks only at the batch size, the length and the GPU |
| No changes to global settings | We change no PyTorch or CUDA settings, no environment variables, and patch nothing. All work runs on PyTorch's current stream |
| Code stays in this folder | Yes. `gdnbench/` and `evaluate.py` are unchanged |

## What is ours and what is not

We wrote all kernels in `gdn_kernels.cu`, the way the weights are stored, the decode graph and its caches, the GPTQ code, and the way everything
fits together.

We call this existing code:

- `gdnbench.cuda.load_cuda` from the handout, to compile and load the kernels
- PyTorch: cuBLAS matmuls, attention in prefill, softmax, indexing and `CUDAGraph`
- NVIDIA's `cuda_bf16.h` and `cuda_fp16.h`, to convert between number formats

We took this structure from the handout: `gated_rmsnorm` starts from the layout of `examples/cuda_rmsnorm`, and the formulas for the layers,
attention and rotary embedding follow `gdnbench/model.py`.

These ideas are from published work. We wrote our own code for all of them:

| Idea | Source | Where we use it |
|---|---|---|
| Delta rule in groups of tokens | Yang et al., arXiv:2412.06464 | `gdn_prefill` |
| State as a table plus a list of changes | DeltaLog, arXiv:2608.15533; ReplaySSM, arXiv:2610.13778 | decode |
| State in few bits | Studied in arXiv:2611.38968 and arXiv:2610.39931. The 10-bit format is ours | decode |
| Careful rounding of weights | GPTQ, arXiv:2210.17323 | `gdn_quant.py` |
| Small weights on tensor cores, int8 conversion by moving bytes | Marlin (IST-DASLab) | `gemm8tc` |
| Attention without storing the scores | FlashAttention, arXiv:2205.14135 | `attn_fa`, only on GPUs without bf16 |
| Last matrix in two rounds | FlashHead, arXiv:2603.14591 | `head4` |
| Keys and values in few bits | KIVI, arXiv:2402.02750 | decode |
| MLP of a prefill in pieces | PrefillOnly, arXiv:2505.07203 | prefill |

## If something goes wrong

| What you see | What to do |
|---|---|
| `nvcc not found; set GDN_NVCC` | Install the CUDA toolkit, or set `GDN_NVCC` to the full path of `nvcc` |
| `nvcc failed: ...` | Check that your CUDA toolkit supports your GPU. The compiler's own message follows |
| Permission error on `.build` | Make this folder writable |
| Out of memory on a small GPU | Add `--share-weights` to the `evaluate.py` command |
| The first run seems to hang at the start | Wait. It is compiling the kernels, which happens only once |
