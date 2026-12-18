#!/usr/bin/env python3
"""Accuracy of decode at batches 8 to 64 (gemm8tc: int8 weights on tensor cores) against the reference model on
WikiText, and the decode-step time with and without it. Run from the project root on a GPU."""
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

ON = BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B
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
for B in (8, 16, 24, 32, 48, 64):
    r = []
    for on in (0, 1, 0, 1):
        BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B = ON if on else (0, 0)
        bb._drop_state()
        ids = torch.randint(1000, 150000, (B, 256), device="cuda")
        bb.prefill(ids, 320)
        r.append(round(ms(lambda: bb.decode(ids[:, 0])), 3))
    print(f"   decode B={B}: cuBLAS {r[0]}, {r[2]} ms | with gemm8tc {r[1]}, {r[3]} ms", flush=True)
BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B = ON
tok = A.long_tokens(None, 300000)
ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
      for b in make_test_set([tok], [(8, 256, 64)] * 3 + [(16, 256, 64)] * 2 + [(32, 256, 64)] * 2 + [(64, 64, 64)] * 4, seed=31)["batches"]]
for on in (0, 1):
    BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B = ON if on else (0, 0)
    bb._drop_state()
    r = check_top1(base, bb, ts, dims.vocab)
    print(f"   {'gemm8tc' if on else 'cuBLAS'}, WikiText batches of 8/16/32/64: top-1 {r['top1']:.4f} "
          f"({r['mismatches']} of {r['positions']} wrong) KL {r['kl_mean']:.2e}", flush=True)
print("ACCDONE")
