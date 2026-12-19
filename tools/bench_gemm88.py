#!/usr/bin/env python3
"""The int8 x int8 prefill matmul (gemm88) against bf16 cuBLAS: correctness, then time per shape, build variant and slice size.
Weights are `count` separate copies, one per layer, so that they come from DRAM as in the model. Run from the project root.
All builds finish before anything is timed."""
import concurrent.futures
import ctypes
import os
import statistics
import subprocess
import sys
import tempfile

sys.path[:0] = [".", "my_submission"]
import torch

import gdn_backbone as BB
from gdnbench.cuda import load_cuda

torch.set_grad_enabled(False)
torch.manual_seed(0)
BF = torch.bfloat16
FMT = 0 if torch.cuda.is_bf16_supported(including_emulation=False) else 1
MM = torch.float16 if FMT else BF
SRC = os.path.join(tempfile.mkdtemp(), "g88.cu")                       # the kernel is an experiment: not in the submission
open(SRC, "w").write("\n".join(open(f).read() for f in ("my_submission/gdn_kernels.cu", "experiments/gemm88.cu")))
VARIANTS = {"plain": [], "bounds2": ["-DG88_BLOCKS=2"], "bounds1": ["-DG88_BLOCKS=1"],
            "no scales (diagnosis)": ["-DG88_NOSCALE"], "no scales, bounds2": ["-DG88_NOSCALE", "-DG88_BLOCKS=2"]}
SHAPES = ((8224, 1024, 18, "GDN in"), (7168, 1024, 24, "MLP up"), (1024, 3584, 24, "MLP down"), (5120, 1024, 6, "attn in"))


def build(item):
    name, flags = item
    d = tempfile.mkdtemp()
    lib = load_cuda([SRC], "g88", extra_flags=flags, build_dir=d)
    so = next(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".so"))
    out = subprocess.run(["cuobjdump", "-elf", so], capture_output=True, text=True).stdout
    regs = [ln.strip() for ln in out.splitlines() if "gemm88" in ln and "REG" in ln.upper()][:2]
    fn = lib.gemm88_launch
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    q = lib.quant_rows_launch
    q.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    return name, fn, regs, q


def ms(fn, n=9):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        return s.elapsed_time(e)
    one()
    return statistics.median(one() for _ in range(n))


def fake(w):
    r = w.float().view(w.shape[0], -1, 64)
    s = (r.abs().amax(-1, keepdim=True) / 127).to(BF).float()
    return ((r / s.clamp(min=1e-30)).round().clamp(-127, 127) * s).view(w.shape)


print(torch.cuda.get_device_name(0), flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:
    libs = list(ex.map(build, VARIANTS.items()))
for name, _, regs, _ in libs:
    print("   built", name, regs, flush=True)
quant = libs[0][3]
libs = [x[:3] for x in libs]
stream = torch.cuda.current_stream().cuda_stream
total = {}
for O, I, count, name in SHAPES:
    w = (torch.randn(O, I, device="cuda") * .02).to(MM)
    ws = [BB._quantize(w) for _ in range(count)]
    wb = [w.t().contiguous().clone() for _ in range(count)]
    for R in (37, 4096):                                    # 37: an odd size, for correctness only
        x = torch.randn(R, I, device="cuda").to(BF).to(MM)
        P = (R + 31) // 32 * 32
        x8, sx = torch.empty(P * I, dtype=torch.int8, device="cuda"), torch.empty(P * I // 64, dtype=BF, device="cuda")
        y = torch.empty(R, O, dtype=MM, device="cuda")
        ref = fake(x) @ fake(w).t()
        quant(x.data_ptr(), x8.data_ptr(), sx.data_ptr(), I, R, 0, FMT, stream)
        for v, fn, _ in libs:
            y.zero_()
            e = fn(ws[0][0].data_ptr(), ws[0][1].data_ptr(), x8.data_ptr(), sx.data_ptr(), y.data_ptr(), I, O, R, FMT, stream)
            assert e == 0, (v, e)
            err = ((y.float() - ref).norm() / ref.norm()).item()
            assert err < 3e-3 or "diagnosis" in v or "no scales" in v, (name, R, v, err)
    for S in (4096, 1024, 512):                             # rows per slice, the output buffer reused
        def base():
            for k in range(count):
                for i in range(0, 4096, S):
                    torch.matmul(x[i:i + S], wb[k], out=y[:S])

        def mine(fn):
            for k in range(count):
                for i in range(0, 4096, S):
                    quant(x[i:i + S].data_ptr(), x8.data_ptr(), sx.data_ptr(), I, S, 0, FMT, stream)
                    fn(ws[k][0].data_ptr(), ws[k][1].data_ptr(), x8.data_ptr(), sx.data_ptr(), y.data_ptr(), I, O, S, FMT, stream)
        r = [("cuBLAS", ms(base))] + [(v, ms(lambda: mine(fn))) for v, fn, _ in libs]
        for v, t in r:
            total[S, v] = total.get((S, v), 0) + t
        print(f"   {name} {O}x{I} x{count}, slices of {S}, ms: " + " | ".join(f"{v} {t:.2f}" for v, t in r), flush=True)
    del ws, wb
for S in (4096, 1024, 512):
    print(f"   TOTAL slices of {S}: " + " | ".join(f"{v} {t:.1f}" for (s, v), t in total.items() if s == S))
print("BENCHDONE")
