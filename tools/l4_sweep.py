#!/usr/bin/env python3
"""Measurements for the tuning decisions on the scoring GPU (an L4), in one process.

1. The two scored decode scenarios timed as the scoring does: prefill (untimed), then 32 decode steps timed together,
   median of 3 rounds, for each way of doing the matmuls (int8 gemv8, int8 gemm8tc on tensor cores, plain cuBLAS).
   Variants run in turn inside every round, so clock changes hit all of them alike. Also: does the next token agree
   with the current setting.
2. Where the GPU time goes (by kernel and group) in all five scored scenarios.
Run from the project root on a GPU."""
import statistics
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
import gdn_backbone as BB

path = model_path()
dims, W = load_dims(path), load_weights(path)
bb = A.make(sub, W, dims)
del W
print(torch.cuda.get_device_name(0), "| torch", torch.__version__, "| matmul dtype", bb.mm,
      "| native bf16", torch.cuda.is_bf16_supported(including_emulation=False), flush=True)

# (Q8_MAX_B, TC8_MAX_B, TC8_HEAD_MAX_B): gemv8 up to Q8_MAX_B, gemm8tc up to TC8_MAX_B (LM head: TC8_HEAD_MAX_B), cuBLAS above
NOW = (BB.Q8_MAX_B, BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B)
VARIANTS = {
    1: {"now: int8 gemv8": NOW, "int8 gemm8tc": (0, 64, 64), "cuBLAS bf16": (0, 0, 0)},
    64: {"now: cuBLAS bf16": NOW, "LM head int8 gemm8tc": (2, 16, 64), "all int8 gemm8tc": (2, 64, 64)},
}


def set_variant(v):
    BB.Q8_MAX_B, BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B = v
    bb._drop_state()                             # the captured graph has the old choice baked in


def run32(B, T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    prompt = torch.randint(1000, 150000, (B, T), generator=g, device="cuda")
    nxt = torch.randint(1000, 150000, (B, 32), generator=g, device="cuda")
    bb.prefill(prompt, T + 32)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for i in range(32):
        out = bb.decode(nxt[:, i])
    e.record()
    e.synchronize()
    return s.elapsed_time(e), out.float().argmax(-1)


print("== 1. decode, 32 steps timed together (ms per 32 steps), median of 3 rounds", flush=True)
for B, T in ((1, 4096), (64, 1024)):
    V = VARIANTS[B]
    times, tops, bad = {n: [] for n in V}, {}, set()
    for rnd in range(4):                          # round 0 is warm-up (graph capture, cuBLAS heuristics)
        for n, v in V.items():
            if n in bad:
                continue
            try:
                set_variant(v)
                t, top = run32(B, T, seed=rnd)
            except Exception as ex:               # a variant that fails is reported, the others go on
                print(f"   B={B} {n}: FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)
                bad.add(n)
                torch.cuda.synchronize()
                continue
            if rnd:
                times[n].append(t)
            tops[n] = top
    ref = tops.get(next(iter(V)))
    for n in V:
        if n in bad or not times[n]:
            continue
        same = "" if ref is None else f" | last next token same as now: {int((tops[n] == ref).sum())}/{B}"
        print(f"   decode B={B} ctx {T}: {n:<22} {statistics.median(times[n]):8.2f} ms"
              f" ({statistics.median(times[n]) / 32:.3f} per step){same}", flush=True)
set_variant(NOW)


# ------------------------------------------------------------------------------------------ 2. profiles
OURS = ("gdn_", "conv1d", "gated_rmsnorm", "add_norm", "swiglu", "attn_qkv", "attn_gate", "gemv8", "gemm8tc", "attn_fa")


def group(name):
    n = name.lower()
    if any(k in n for k in OURS):
        return "our kernels"
    if any(k in n for k in ("fmha", "flash", "attention", "efficient", "softmax")):
        return "attention"
    if any(k in n for k in ("gemm", "gemv", "cutlass", "sm80", "sm89", "sm90", "ampere", "s16816", "xmma", "nvjet")):
        return "matmul"
    return "other"


def report(title, fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    rows = []
    for ev in prof.key_averages():
        t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
        if t > 0 and ev.device_type.name == "CUDA":
            rows.append((t / reps / 1000, ev.count // reps, ev.key))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    groups = defaultdict(float)
    for t, _, k in rows:
        groups[group(k)] += t
    print(f"== {title}: {total:.2f} ms of GPU kernels per call", flush=True)
    print("   " + " | ".join(f"{g} {t:.2f} ms ({t / total * 100:.0f}%)" for g, t in sorted(groups.items(), key=lambda x: -x[1])))
    for t, c, k in rows[:20]:
        print(f"   {t:8.3f} ms  x{c:<4} {group(k):<11} {k[:110]}", flush=True)


print("== 2. profiles (decode steps outside the CUDA graph: same kernels, real durations)", flush=True)
for B, T in ((1, 4096), (64, 1024)):
    ids = torch.randint(1000, 150000, (B, T), device="cuda")
    bb.prefill(ids, T + 32)
    st = bb.st
    st.ids.copy_(ids[:, 0])

    def dec(st=st, T=T):
        st.pos.fill_(T)
        bb._decode_step(st)

    report(f"decode step B={B}, context {T}", dec, 10)
for B, T, reps in ((1, 4096, 2), (8, 512, 2), (8, 4096, 1)):
    x = torch.randint(1000, 150000, (B, T), device="cuda")
    report(f"prefill {B}x{T}", lambda x=x, T=T: bb.prefill(x, T), reps)
print("peak memory", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB")
print("SWEEPDONE")
