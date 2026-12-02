#!/usr/bin/env python3
"""Where should gdn_prefill switch to the tensor-core kernel? Times both kernels of my_submission at small batch sizes, and
checks both against the reference. Run from the project root on a GPU."""
import statistics
import sys

sys.path[:0] = [".", "my_submission"]
import torch

from gdnbench import kernel_bench as KB
from gdnbench import load_submission

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_lib as G


def ms(fn, n=30):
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


def run(args, tc):
    qkv, a, b, A, dt = args
    B, T, _ = qkv.shape
    o = torch.empty(B, T, 16, 128, dtype=torch.bfloat16, device="cuda")
    S = torch.empty(B, 16, 128, 128, device="cuda")
    old = G.TC16_MIN_B
    G.TC16_MIN_B = 1 if tc else 10 ** 9
    try:
        G.gdn_prefill_any(*(x.data_ptr() for x in args), o.data_ptr(), S.data_ptr(), B, T, 16, 0)
    finally:
        G.TC16_MIN_B = old
    return o, S


print(torch.cuda.get_device_name(0), "TC16_MIN_B =", G.TC16_MIN_B)
for B, T in ((1, 512), (2, 512), (3, 512), (4, 512), (2, 2048), (3, 2048), (2, 4096), (3, 1000), (5, 777)):
    g = torch.Generator(device="cuda").manual_seed(B * 7919 + T)
    qkv = (torch.randn(B, T, 6144, device="cuda", generator=g) * .5).bfloat16()
    a = torch.randn(B, T, 16, device="cuda", generator=g).bfloat16()
    b = torch.randn(B, T, 16, device="cuda", generator=g).bfloat16()
    A = torch.rand(16, device="cuda", generator=g) * 2 - 1
    dt = torch.rand(16, device="cuda", generator=g) - .5
    args = (qkv, a, b, A, dt)
    ok = all(KB.check_case(lambda *z, t=t: run(z, t), "gdn_prefill", args)[0] for t in (0, 1))
    t0, t1 = ms(lambda: run(args, 0)), ms(lambda: run(args, 1))
    print(f"   B={B} T={T}: {'ok' if ok else 'FAIL'} | 4-token {t0:.3f} ms | tensor-core {t1:.3f} ms | "
          f"{(t0 / t1 - 1) * 100:+.1f}%", flush=True)
print("THRESHDONE")
