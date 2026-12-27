#!/usr/bin/env python3
"""How much a smaller key/value cache could save at batch 64: time of the two cache readers for all 6 attention layers, and of the
same readers at half the context, which is half the bytes (and half the arithmetic, so the saving is an upper bound).
Random data, one buffer per layer so that nothing stays in the L2 cache. On a GPU, from the project root."""
import statistics
import sys

sys.path[:0] = [".", "my_submission"]
import torch

import gdn_lib as G

B, KV, N = 64, 2, 6
q = torch.randn(B, 8, 1, 256, device="cuda").bfloat16()


def setup(cap):
    c = [[torch.randint(-127, 128, (B, KV, cap, 256), dtype=torch.int8, device="cuda") for _ in range(2)] for _ in range(N)]
    s = torch.full((B, KV, cap), .01, device="cuda")
    pos = torch.tensor([cap - 1], device="cuda")
    p = torch.empty(B * KV, 4, cap, device="cuda")
    part, out = torch.empty(B * KV * -(-cap // 128) * 1024, device="cuda"), torch.empty_like(q)

    def score():
        for k, _ in c:
            G.attn8_score(q.data_ptr(), k.data_ptr(), s.data_ptr(), pos.data_ptr(), p.data_ptr(), B * KV, cap, 0)

    def value():
        for _, v in c:
            G.attn8_value(p.data_ptr(), v.data_ptr(), s.data_ptr(), pos.data_ptr(), part.data_ptr(), out.data_ptr(), B * KV, cap, 0)
    score(); p.copy_(p.softmax(-1))
    return score, value


runs = {(cap, n): f for cap in (1024, 512) for n, f in zip(("score", "value"), setup(cap))}
t = {k: [] for k in runs}
for _ in range(12):
    for k, f in runs.items():
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(10): f()
        a.record()
        for _ in range(40): f()
        b.record(); b.synchronize()
        t[k].append(a.elapsed_time(b) / 40)
m = {k: statistics.median(v[1:]) for k, v in t.items()}
for n in ("score", "value"):
    gb = N * B * KV * 1024 * 256 / 1e9
    print(f"   {n}: context 1024 {m[1024, n]:.3f} ms ({gb / m[1024, n] * 1e3:.0f} GB/s), context 512 {m[512, n]:.3f} ms")
print(f"   upper bound of the saving with half the bytes: {sum(m[1024, n] - m[512, n] for n in ('score', 'value')):.3f} ms per step")
