#!/usr/bin/env python3
"""Decode at batch 32 is matmul-bound. For each weight shape of the model: F.linear(x, W) against x @ W^T with W stored
transposed, and the bandwidth each reaches (bytes of W per ms). Run on a GPU."""
import statistics

import torch
import torch.nn.functional as F


def ms(fn, n=50):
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
tot = {}
for O, I, count in ((8224, 1024, 18), (5120, 1024, 6), (7168, 1024, 24), (1024, 3584, 24), (1024, 2048, 24),
                    (248320, 1024, 1)):
    W = (torch.randn(O, I, device="cuda") * .02).half()
    Wt = W.t().contiguous()
    for B in (8, 32, 64):
        x = torch.randn(B, I, device="cuda").half()
        a = ms(lambda: F.linear(x, W))
        b = ms(lambda: x @ Wt)
        gb = O * I * 2 / 1e6
        tot.setdefault(B, [0, 0])
        tot[B][0] += a * count
        tot[B][1] += b * count
        print(f"   {O}x{I} B={B}: linear {a:.3f} ms ({gb / a:.0f} GB/s) | x@Wt {b:.3f} ms ({gb / b:.0f} GB/s)", flush=True)
for B, (a, b) in tot.items():
    print(f"   all matmuls of one decode step, B={B}: linear {a:.2f} ms, x@Wt {b:.2f} ms")
print("MMDONE")
