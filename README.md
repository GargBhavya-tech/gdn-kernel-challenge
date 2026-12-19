# Gated DeltaNet Kernel Challenge

Our entry for the Gated DeltaNet Kernel Challenge: five CUDA C++ kernels and a backbone that run Qwen3.5-0.8B 7.35x faster than the
baseline on an NVIDIA L4 (geometric mean of the five scored scenarios), with every correctness check passing.

**The submission is [`my_submission/`](my_submission/). Start with its [README](my_submission/README.md):** how to run it, all results, and
how each part works.

```bash
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3.5-0.8B
python evaluate.py my_submission
```

## What is in this repository

| Path | Content |
|---|---|
| `my_submission/` | The submission: code, README and the one-page PDFs |
| `evaluate.py`, `gdnbench/`, `data/`, `examples/`, `submission_template/`, `profile_slots.py`, `CODEBASE.md` | The organizers' handout, code unchanged |
| `docs_src/` | HTML sources of the PDFs |
| `tools/` | Our measurement and test scripts. `l4_eval.py` runs `evaluate.py` with the scored shapes, `make_package.py` builds the zip |
| `modal_l4.py` | Runs those scripts on an L4 through Modal |
| `experiments/` | Variants that we measured, not part of the submission |
| `REPORT.md`, `notes/` | Development log, notes and raw logs of the L4 runs |

## Reproduce the numbers

On an L4, from this directory:

```bash
python tools/l4_eval.py my_submission      # the shapes and scenarios of the final scoring
python evaluate.py my_submission           # the handout's own shapes
```

Or from any machine with a Modal account:

```bash
modal run modal_l4.py --steps build,full
```

## Build the zip

```bash
python tools/make_package.py               # writes dist/my_submission.zip
```
