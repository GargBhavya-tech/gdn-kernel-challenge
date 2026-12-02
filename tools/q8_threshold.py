#!/usr/bin/env python3
"""From which decode batch gemm8tc (int8 weights on tensor cores) beats gemv8, and is decode with gemm8tc bit-reproducible.
Decode-step time at batches 2..8 for Q8_MAX_B = 4, 3, 2, 1 (gemv8 up to Q8_MAX_B, gemm8tc above), then accuracy on
WikiText at batches 2, 3 and 4 with gemm8tc. Run from the project root on a GPU."""
import gc
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import check_top1, make_test_set
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_backbone as BB

path = model_path()
dims, W = load_dims(path), load_weights(path)
bb = A.make(sub, W, dims)


def ms(fn, n=40):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)
    for _ in range(5):
        one()
    return statistics.median(one() for _ in range(n))


print(torch.cuda.get_device_name(0), flush=True)
for B in (2, 3, 4, 5, 8):
    r = {}
    for q in (4, 3, 2, 1):
        BB.Q8_MAX_B = q
        bb._drop_state()
        ids = torch.randint(1000, 150000, (B, 256), device="cuda")
        bb.prefill(ids, 320)
        r[q] = round(ms(lambda: bb.decode(ids[:, 0])), 3)
    print(f"   decode B={B}: " + ", ".join(f"Q8_MAX_B={q} {t} ms" for q, t in r.items()), flush=True)

BB.Q8_MAX_B = 1
tok = A.text_rows(5, 108, seed=3)
runs = []
for rep in range(3):
    b2 = A.make(sub, W, dims)
    runs.append(A.run(b2, tok, 100, 8, keep=lambda t: t.float().cpu()))
    del b2
    gc.collect()
d = max((a - b).abs().max().item() for i in (1, 2) for a, b in zip(runs[0], runs[i]))
print(f"   B=5 T=100 D=8, three fresh backbones: largest logit difference {d}", flush=True)

base = SlotBackbone(W, dims, baseline_slots())
tk = A.long_tokens(None, 300000)
ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
      for b in make_test_set([tk], [(2, 256, 64)] * 4 + [(3, 256, 64)] * 3 + [(4, 256, 64)] * 3, seed=41)["batches"]]
for q in (4, 1):
    BB.Q8_MAX_B = q
    bb._drop_state()
    r = check_top1(base, bb, ts, dims.vocab)
    print(f"   Q8_MAX_B={q}, WikiText batches of 2/3/4: top-1 {r['top1']:.4f} ({r['mismatches']} of {r['positions']} wrong) "
          f"KL {r['kl_mean']:.2e}", flush=True)
print("Q8DONE")
