#!/usr/bin/env python3
"""A/B in one process: output projections stored [O, I] (as the submission has them) against [I, O] (as before), in the
whole model. The order alternates every round, so that clock changes hit both alike. Run from the project root on a GPU."""
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
path = model_path()
bb = A.make(sub, load_weights(path), load_dims(path))
new = [L["out"] for L in bb.layers]
assert all(tuple(w.shape) == (1024, 2048) for w in new)
old = [w.t().contiguous() for w in new]
for a, b in zip(new, old):
    bb.q8[id(b)] = bb.q8[id(a)]                  # the int8 copies are the same ones


def use(ws):
    for L, w in zip(bb.layers, ws):
        L["out"] = w
    bb._drop_state()                             # a captured decode graph holds the weights it was captured with


def ms(fn):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


def decode(B, T=64, N=64):
    tok = torch.randint(1000, 150000, (B, T), generator=torch.Generator().manual_seed(B)).cuda()
    bb.prefill(tok, T + N)
    step = tok[:, 0]
    for _ in range(6):                           # warm up and capture
        out = bb.decode(step)
    return ms(lambda: [bb.decode(step) for _ in range(N - 8)]) / (N - 8), out.float().clone()


def prefill(B, T):
    x = torch.randint(1000, 150000, (B, T), generator=torch.Generator().manual_seed(B)).cuda()
    bb.prefill(x, T)
    out = []
    t = ms(lambda: out.append(bb.prefill(x, T)))
    return t, out[0].float().clone()


def ab(name, fn, rounds):
    r, o = {0: [], 1: []}, {}
    for k in range(rounds + 1):
        for on in ((0, 1) if k % 2 else (1, 0)):
            use(new if on else old)
            t, o[on] = fn()
            if k:
                r[on].append(t)
    q = sorted(a / b for a, b in zip(r[0], r[1]))
    n = len(q)
    print(f"   {name}: [I,O] {statistics.median(r[0]):.3f} ms | [O,I] {statistics.median(r[1]):.3f} ms | {statistics.median(q):.4f}x "
          f"(middle half {q[n // 4]:.4f}-{q[-1 - n // 4]:.4f}) | top-1 equal {(o[0].argmax(-1) == o[1].argmax(-1)).float().mean():.3f}, "
          f"largest logit difference {(o[0] - o[1]).abs().max():.1e}", flush=True)


print(torch.cuda.get_device_name(0), flush=True)
for B in (32, 64, 17, 8, 1):
    ab(f"decode B={B}", lambda: decode(B), 20)
for B, T in ((1, 4096), (8, 512)):
    ab(f"prefill {B}x{T}", lambda: prefill(B, T), 12)
print("ABDONE")
