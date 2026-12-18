# L4 session on Modal: run sheet

First session done on 18 December; results are in REPORT.md, section 0m. Extra steps: `pipe` (all prefill kernels), `tune`
(cost of each part of the new one), `acc` (int8 decode accuracy).

Budget: about $1 of credit = about 75 L4-minutes. All commands run in PowerShell from the project folder.

## Before any GPU time (free or nearly free)

1. Sign in once: `modal setup` (opens a browser).
2. Download the model, tokenizer and WikiText into the Modal Volume, on a CPU machine (no GPU):
   `modal run modal_l4.py --prep-only`
   The first time also builds the image (a few minutes). Wait for `prep done: model ... GiB`.

## The GPU run (about 25 minutes, about $0.35)

`modal run modal_l4.py --skip-prep`

Steps, in order, each with its own time limit:

| step | what it shows | about |
|---|---|---|
| env | GPU, driver, CUDA, torch, native bf16 | 10 s |
| build | the kernels compile with CUDA 13 for sm_89 (stops the run if not) | 40 s |
| kernels | the five kernels at the scored shapes: correct, and times | 3 min |
| e2e | development-set correctness, then the five scored scenarios | 6 min |
| audit | odd shapes, history independence, memory | 4 min |
| sweep | decode 32 steps as scored for each matmul choice; profiles of all five scenarios | 4 min |
| b1 | top-1 at batch 1 on WikiText (int8 path in real bf16) | 4 min |

Output streams to the terminal. Logs and JSON reports land in `notes/results/l4/`.

## If something goes wrong

- Run cut off or terminal closed: `modal run modal_l4.py --fetch` copies the finished steps' logs.
- Only some steps: `modal run modal_l4.py --skip-prep --steps build,kernels`
- Final check after fixes (not --quick, about 8 minutes): `modal run modal_l4.py --skip-prep --steps build,full`
- Stop a run: Ctrl+C in the terminal (Modal stops the container; billing stops with it).

## Plan for the hour

1. Default run (25 min). Read the results offline; GPU time is not used while we read and fix.
2. Fix anything that failed, and pick the matmul choices from the sweep.
3. Second run, only the steps that changed (10-20 min).
4. Keep about 10 minutes in reserve for a final `build,full` check.
