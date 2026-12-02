#!/usr/bin/env python3
"""int8 weights (gemv8) at decode batch 3 and 4: speed and accuracy against fp16, with Q8_MAX_B = 2 and 4. Run from the
project root on a GPU."""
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
base = SlotBackbone(W, dims, baseline_slots())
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
for B in (2, 3, 4, 5):
    r = []
    for q in (2, 4, 2, 4):
        BB.Q8_MAX_B = q
        bb._drop_state()
        ids = torch.randint(1000, 150000, (B, 256), device="cuda")
        bb.prefill(ids, 320)
        r.append(round(ms(lambda: bb.decode(ids[:, 0])), 3))
    print(f"   decode B={B}: Q8_MAX_B=2 {r[0]}, {r[2]} ms | Q8_MAX_B=4 {r[1]}, {r[3]} ms", flush=True)
tok = A.long_tokens(None, 300000)
ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
      for b in make_test_set([tok], [(3, 256, 64)] * 4 + [(4, 512, 64)] * 4, seed=21)["batches"]]
for q in (2, 4):
    BB.Q8_MAX_B = q
    bb._drop_state()
    r = check_top1(base, bb, ts, dims.vocab)
    print(f"   Q8_MAX_B={q}, WikiText batches of 3 and 4: top-1 {r['top1']:.4f} ({r['mismatches']} of {r['positions']} wrong) "
          f"KL {r['kl_mean']:.2e}", flush=True)
print("Q8DONE")
