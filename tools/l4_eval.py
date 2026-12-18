#!/usr/bin/env python3
"""evaluate.py with the benchmarks of the final scoring (GDN_GPU_and_Scoring.pdf, sections 3.1 and 3.2) instead of the
handout's. Same arguments as evaluate.py. The handout's gdnbench is not changed on disk.

Differences from the real scoring, which this cannot copy: points come from the fastest team's time, and decode is
timed there as 32 steps together (median of 3 rounds); here each step is timed against the baseline's.
Run from the project root on a GPU."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import gdnbench.settings as S  # noqa: E402  (before evaluate imports kernel_bench and e2e_bench, which copy these names)

S.BENCH_SHAPES = {
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1048576, 1024],
}
S.E2E_SCENARIOS = [
    dict(name="prefill_b1_t4096", kind="prefill", batch=1, prompt=4096),
    dict(name="prefill_b8_t512", kind="prefill", batch=8, prompt=512),
    dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096),
    dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32),
    dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32),
]

sys.argv[0] = os.path.join(ROOT, "evaluate.py")
runpy.run_path(sys.argv[0], run_name="__main__")
