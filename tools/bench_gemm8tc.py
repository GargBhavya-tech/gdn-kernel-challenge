#!/usr/bin/env python3
"""gemm8tc (experiments/gemm8tc.cu, int8 weights on fp16 tensor cores) against cuBLAS fp16 (x @ W^T stored transposed, as
the backbone does) on every decode matrix of the model, and the total for one decode step. Run from the project root."""
import os
import statistics
import sys
import tempfile
from ctypes import c_int, c_void_p

sys.path[:0] = ["."]
import torch

from gdnbench.cuda import load_cuda

src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": torch.bfloat16}
exec(src[src.index("def _quantize"):src.index("class _State")].split("\nATTN_CHUNK")[0], ns)
tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "g8.cu")
open(p, "w").write(open("my_submission/gdn_kernels.cu").read() + "\n" + open("experiments/gemm8tc.cu").read())
lib = load_cuda([p], name="g8", build_dir=tmp)
f = lib.gemm8tc_launch
f.restype, f.argtypes = c_int, [c_void_p] * 6 + [c_int] * 4 + [c_void_p]


def g8(*a):
    e = f(*[x.data_ptr() if isinstance(x, torch.Tensor) else x for x in a], torch.cuda.current_stream().cuda_stream)
    assert not e, e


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
ws, cnt = torch.zeros(64 * 248320, device="cuda"), torch.zeros(8192, dtype=torch.int32, device="cuda")
tot = {}
for O, I, count in ((8224, 1024, 18), (5120, 1024, 6), (7168, 1024, 24), (1024, 3584, 24), (1024, 2048, 24), (248320, 1024, 1)):
    W = (torch.randn(O, I, device="cuda") * .02).half()
    Wt = W.t().contiguous()
    q, s = ns["_quantize"](W)
    row = []
    for B in (8, 16, 32, 64):
        x = torch.randn(B, I, device="cuda").half()
        y = torch.empty(B, O, device="cuda", dtype=torch.float16)
        a = ms(lambda: x @ Wt)
        b = ms(lambda: g8(q, s, x, y, ws, cnt, I, O, B, 1))
        ref = (x @ Wt).float()
        err = ((y.float() - ref).norm() / ref.norm()).item()
        clean = bool(ws.abs().max() == 0) and bool(cnt.abs().max() == 0)
        tot.setdefault(B, [0, 0])
        tot[B][0] += a * count
        tot[B][1] += b * count
        mb = O * I / 1e6
        row.append(f"B{B} cublas {a:.3f} | int8tc {b:.3f} ({mb / b:.0f} GB/s int8){'' if err < 2e-2 and clean else f' BAD err {err:.1e} clean {clean}'}")
    print(f"   {O}x{I}: " + " | ".join(row), flush=True)
for B, (a, b) in tot.items():
    print(f"   all matmuls of one decode step, B={B}: cuBLAS fp16 {a:.2f} ms | int8 tensor-core {b:.2f} ms ({a / b:.2f}x)", flush=True)
print("G8DONE")
