#!/usr/bin/env python3
"""A/B in one process: whole-model prefill with PyTorch's attention against causal_attention (ATTN_MIN_T toggled),
interleaved so that clock changes hit both alike. Run from the project root on a GPU."""
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_backbone as BB

path = model_path()
bb = A.make(sub, load_weights(path), load_dims(path))


def ms(fn):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


print(torch.cuda.get_device_name(0), flush=True)
for B, T in ((1, 4096), (8, 512), (1, 2048), (2, 2048), (1, 1024), (4, 1024)):
    x = torch.randint(1000, 150000, (B, T), device="cuda")
    r = {0: [], 1: []}
    for rep in range(8):
        for on in (0, 1):
            BB.ATTN_MIN_T = 1 if on else 10 ** 9
            t = ms(lambda: bb.prefill(x, T))
            if rep >= 2:
                r[on].append(t)
    a, b = statistics.median(r[0]), statistics.median(r[1])
    print(f"   prefill {B}x{T}: PyTorch attention {a:.1f} ms | ours {b:.1f} ms | {(a / b - 1) * 100:+.1f}%", flush=True)
print("ABDONE")
