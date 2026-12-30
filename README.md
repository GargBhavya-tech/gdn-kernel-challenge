# Gated DeltaNet Kernel Challenge

This is our entry for the Gated DeltaNet Kernel Challenge. The task: make a small language model, Qwen3.5-0.8B, run as fast as possible on a GPU
without changing its answers.

We wrote five GPU programs (kernels) and a new version of the whole model around them. On an NVIDIA L4 the model runs **7.39x faster** than the
baseline, and every correctness check passes.

**Our submission is the folder [`my_submission/`](my_submission/). Start with its [README](my_submission/README.md).** It explains the idea in one
minute, how to run it, all results, and how each part works.

## Run it

You need an NVIDIA GPU (we used an L4) and the CUDA toolkit. From this folder:

```bash
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B
python evaluate.py my_submission
```

## What is in this repository

| Path | What it is |
|---|---|
| `my_submission/` | Our submission: the code, its README and the one-page PDFs |
| `evaluate.py`, `gdnbench/`, `data/`, `examples/`, `submission_template/`, `profile_slots.py`, `CODEBASE.md` | The organizers' handout. We did not change its code |
| `docs_src/` | The HTML files the PDFs are made from |
| `tools/` | Our scripts for testing and timing. `l4_eval.py` runs `evaluate.py` with the scored sizes, and `make_package.py` builds the zip |
| `modal_l4.py` | Runs those scripts on a rented L4 through Modal |
| `experiments/` | Ideas we tried and measured. They are not part of the submission |
| `REPORT.md`, `notes/` | Our work log, notes and the raw output of the L4 runs |

## Get our numbers yourself

On an L4, from this folder:

```bash
python tools/l4_eval.py my_submission      # the sizes used in the final scoring
python evaluate.py my_submission           # the sizes in the handout
```

Or from any computer with a Modal account:

```bash
modal run modal_l4.py --steps build,full
```

## Build the zip

```bash
python tools/make_package.py               # writes dist/my_submission.zip
```
