#!/usr/bin/env python3
"""Time of all int8 decode matmuls of one step (gemm8tc) per build variant: every layer's own weight copy, LM head included.
Builds first, then timings one at a time, interleaved. Run from the project root."""
import concurrent.futures
import ctypes
import os
import statistics
import sys
import tempfile

sys.path[:0] = [".", "my_submission"]
import torch
import torch.nn.functional as F

import gdn_backbone as BB
from gdnbench.cuda import load_cuda

torch.set_grad_enabled(False)
BF, FP = torch.bfloat16, torch.float16
NEW = os.path.abspath("my_submission/gdn_kernels.cu")
VAR = {"min blocks 80": (NEW, [])}
for b in (1, 20, 40, 60):
    VAR[f"min blocks {b}"] = (NEW, [f"-DGT_MINB={b}"])
SHAPES = ((8224, 1024, 18), (5120, 1024, 6), (7168, 1024, 24), (1024, 3584, 24), (1024, 2048, 24), (248320, 1024, 1))


def build(item):
    name, (src, flags) = item
    fn = load_cuda([src], "g8", extra_flags=flags, build_dir=tempfile.mkdtemp()).gemm8tc_launch
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    return name, fn


def ms(fn):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record(); e.synchronize()
    return s.elapsed_time(e)


with concurrent.futures.ThreadPoolExecutor(4) as ex:
    libs = list(ex.map(build, VAR.items()))
print(torch.cuda.get_device_name(0), len(libs), "builds", flush=True)
st = torch.cuda.current_stream().cuda_stream
ws, cnt = torch.zeros(64 * 8224, device="cuda"), torch.zeros(8192, dtype=torch.int32, device="cuda")
W, WB = {}, {}                                                  # WB: the same shapes for cuBLAS, stored as the backbone does
for O, I, n in SHAPES:
    q, s = BB._quantize((torch.randn(O, I, device="cuda") * .02).half())
    W[O, I] = [(q.clone(), s.clone()) for _ in range(n)]
    w = (torch.randn(O, I, device="cuda") * .02).to(FP if O > 9000 else BF)
    WB[O, I] = [w.clone() if (O, I) == (1024, 2048) else w.t().contiguous().clone() for _ in range(n)]
for B in (64, 48, 32, 24, 16, 8, 4):
    data = {k: (torch.randn(B, k[1], device="cuda").to(FP if k[0] > 9000 else BF), torch.empty(B, k[0], device="cuda", dtype=FP if k[0] > 9000 else BF)) for k in W}
    ref = {}

    def run(fn, k):
        x, y = data[k]
        for q, s in W[k]:
            e = fn(q.data_ptr(), s.data_ptr(), x.data_ptr(), y.data_ptr(), ws.data_ptr(), cnt.data_ptr(), k[1], k[0], B,
                   int(k[0] > 9000), ws.numel(), st)
            assert e == 0, e
    def blas(k):
        for w in WB[k]:
            F.linear(data[k][0], w) if k == (1024, 2048) else data[k][0] @ w
    t = {(v, k): [] for v in [v for v, _ in libs] + ["cuBLAS"] for k in W}
    for v, fn in libs:                                        # warm up, and every variant must agree with the first
        for k in W:
            run(fn, k)
            y = data[k][1].float()
            ref.setdefault(k, y.clone())
            d = ((y - ref[k]).norm() / ref[k].norm()).item()
            assert d < 5e-3, (v, k, d)
    for k in W:
        blas(k)
    for r in range(9):
        for k in W:
            t["cuBLAS", k].append(ms(lambda: blas(k)))
        for v, fn in (libs if r % 2 == 0 else libs[::-1]):
            for k in W:
                t[v, k].append(ms(lambda: run(fn, k)))
    for v in [v for v, _ in libs] + ["cuBLAS"]:
        m = [statistics.median(t[v, k]) for k in W]
        print(f"   B={B:<3} {v:<26} total {sum(m):6.3f} ms | " + "  ".join(f"{k[0]}x{k[1]} {x:.3f}" for k, x in zip(W, m)), flush=True)
print("TUNEDONE")
