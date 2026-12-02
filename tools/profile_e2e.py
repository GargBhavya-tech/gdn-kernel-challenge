#!/usr/bin/env python3
"""Where the time goes: GPU kernel time of a decode step at batch 32 (context 256) and of a 1x4096 prefill, by kernel and by
group (matmul, attention, our kernels, other). Decode is profiled outside the CUDA graph (same kernels, real durations).
Run from the project root on a GPU."""
import sys
from collections import defaultdict

sys.path[:0] = [".", "tools", "my_submission"]
import torch
from torch.profiler import ProfilerActivity, profile

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
path = model_path()
dims, W = load_dims(path), load_weights(path)
bb = A.make(sub, W, dims)
OURS = ("gdn_", "conv1d", "gated_rmsnorm", "add_norm", "swiglu", "attn_qkv", "attn_gate", "gemv8")


def group(name):
    n = name.lower()
    if any(k in n for k in OURS):
        return "our kernels"
    if any(k in n for k in ("fmha", "flash", "attention", "efficient", "softmax")):
        return "attention"
    if any(k in n for k in ("gemm", "gemv", "sm75", "cutlass", "turing", "s1688", "h1688", "ampere", "volta")):
        return "matmul"
    return "other"


def report(title, fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t > 0 and e.device_type.name == "CUDA":
            rows.append((t / reps / 1000, e.count // reps, e.key))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    groups = defaultdict(float)
    for t, _, k in rows:
        groups[group(k)] += t
    print(f"== {title}: {total:.2f} ms of GPU kernels per call", flush=True)
    print("   " + " | ".join(f"{g} {t:.2f} ms ({t / total * 100:.0f}%)" for g, t in sorted(groups.items(), key=lambda x: -x[1])))
    for t, c, k in rows[:18]:
        print(f"   {t:8.3f} ms  x{c:<4} {group(k):<11} {k[:95]}", flush=True)


print(torch.cuda.get_device_name(0), flush=True)
ids = torch.randint(1000, 150000, (32, 256), device="cuda")
bb.prefill(ids, 512)
st = bb.st
st.ids.copy_(ids[:, 0])


def dec():
    st.pos.fill_(256)
    bb._decode_step(st)


report("decode B=32, context 256 (graph replay measured 12.5 ms)", dec, 10)
x = torch.randint(1000, 150000, (1, 4096), device="cuda")
report("prefill 1x4096 (measured 376 ms)", lambda: bb.prefill(x, 4096), 2)
x8 = torch.randint(1000, 150000, (8, 512), device="cuda")
report("prefill 8x512 (measured 307 ms)", lambda: bb.prefill(x8, 512), 2)
print("PROFDONE")
