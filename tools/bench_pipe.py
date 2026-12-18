#!/usr/bin/env python3
"""Every gdn_prefill kernel on this GPU: correctness on all check shapes and the 18 real layers, then times in random order.

    python tools/bench_pipe.py [--rounds 15] [--small]      # --small leaves out 64 x 512 (a T4 has 16 GB)
"""
import argparse
import random
import statistics
import sys
import time

sys.path[:0] = [".", "tools", "my_submission"]
import torch

from gdnbench import kernel_bench as KB
from gdnbench import load_submission
from gdnbench.e2e_bench import eval_token_ids
from gdnbench.model import Qwen35
from gdnbench.settings import CHECK_SHAPES

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=15)
ap.add_argument("--small", action="store_true")
args = ap.parse_args()
sub = load_submission("my_submission")
import gdn_lib as G

cap = torch.cuda.get_device_capability()
print(torch.cuda.get_device_name(0), "sm_%d%d" % cap, flush=True)
kinds = ["chunk4", "tc16", "pipe8", "pipe4"] + (["pipe8b", "pipe4b"] if cap >= (8, 0) else [])
fn = sub.slots.gdn_prefill

base = Qwen35.from_pretrained()
P, real = KB.LayerParams(base), KB.record_real_inputs(base, eval_token_ids(1, 1000), layers=range(18))["gdn_prefill"]
del base
torch.cuda.empty_cache()
shapes = [(1, 512), (1, 4096), (1, 16384), (2, 2048), (4, 2048), (8, 512), (8, 4096)] + ([] if args.small else [(64, 512)])
cases = [(str(s), KB.make_inputs("gdn_prefill", s, P, seed=100 + j)) for j, s in enumerate(CHECK_SHAPES["gdn_prefill"] + [(1, 4096)])]
cases += [(f"real layer {j}", tuple(x.cuda() for x in r)) for j, r in enumerate(real)]
good = {}
for kind in kinds:
    G.PREFILL = kind
    worst, good[kind] = [0.0, 0.0], True
    for name, inp in cases:
        ok, m = KB.check_case(fn, "gdn_prefill", inp)
        if not ok:
            good[kind] = False
            print("FAIL", kind, name, str(m)[:300], flush=True)
            if not isinstance(m, (list, tuple)) or any("rel_l2" not in x for x in m):
                break
        worst = [max(w, x.get("rel_l2", 0.0)) for w, x in zip(worst, m)] if ok else worst
    print(f"{kind:<7} correct: {good[kind]}  worst rel_l2: o {worst[0]:.1e}, state {worst[1]:.1e}", flush=True)
del cases, real
ran = [k for k in kinds if good[k]]
rng = random.Random(0)
for s in shapes:
    try:
        inp = KB.make_inputs("gdn_prefill", s, P, seed=7)
        t = {k: [] for k in ran}
        rounds = args.rounds if s[0] * s[1] <= 16384 else max(5, args.rounds // 2)
        for r in range(rounds + 1):
            rng.shuffle(ran)
            for k in ran:
                G.PREFILL = k
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = fn(*inp)
                torch.cuda.synchronize()
                if r:
                    t[k].append((time.perf_counter() - t0) * 1e3)
                del out
        med = {k: statistics.median(t[k]) for k in kinds if good[k]}
        best = min(med, key=med.get)
        print(f"{str(s):<11}", "  ".join(f"{k} {v:.3f}{'*' if k == best else ''}" for k, v in med.items()), "ms", flush=True)
        del inp
    except torch.OutOfMemoryError as e:
        print(s, "out of memory:", str(e)[:100], flush=True)
    torch.cuda.empty_cache()
print("PIPEDONE")
