#!/usr/bin/env python3
"""gdn_decode variants (experiments/gdn_decode_v.cu) against the submitted kernel on a GPU: correctness against the
reference and time. Run from the project root."""
import os
import statistics
import sys
import tempfile
from ctypes import c_int, c_void_p

sys.path[:0] = ["."]
import torch
import torch.nn.functional as F

from gdnbench import reference as R
from gdnbench.cuda import load_cuda

torch.set_grad_enabled(False)
tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "dv.cu")
open(p, "w").write(open("my_submission/gdn_kernels.cu").read() + "\n" + open("experiments/gdn_decode_v.cu").read())
lib = load_cuda([p], name="dv", build_dir=tmp)


def bind(name):
    f = getattr(lib, name + "_launch")
    f.restype, f.argtypes = c_int, [c_void_p] * 7 + [c_int] * 3 + [c_void_p]
    return lambda *a: f(*[x.data_ptr() if isinstance(x, torch.Tensor) else x for x in a], torch.cuda.current_stream().cuda_stream)


K = {v: bind(v) for v in ("gdn_decode", "gdn_decode_v1", "gdn_decode_v2")}


def ms(fn, n=100):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)
    for _ in range(10):
        one()
    return statistics.median(one() for _ in range(n))


print(torch.cuda.get_device_name(0))
for B in (1, 4, 8, 32, 64, 256):
    g = torch.Generator(device="cuda").manual_seed(B)
    qkv = F.silu(torch.randn(B, 6144, device="cuda", generator=g) * 1.5).bfloat16()
    a = torch.randn(B, 16, device="cuda", generator=g).bfloat16()
    b = torch.randn(B, 16, device="cuda", generator=g).bfloat16()
    A = torch.rand(16, device="cuda", generator=g) * 2 - 1
    dt = torch.rand(16, device="cuda", generator=g) - .5
    S0 = torch.randn(B, 16, 128, 128, device="cuda", generator=g) * .05
    Sr = S0.clone()
    ro = R.gdn_decode(qkv, a, b, A, dt, Sr).float()
    row = []
    for v, f in K.items():
        S, o = S0.clone(), torch.empty(B, 16, 128, dtype=torch.bfloat16, device="cuda")
        f(qkv, a, b, A, dt, S, o, B, 16, 0)
        eo = ((o.float() - ro).norm() / ro.norm()).item()
        es = ((S - Sr).norm() / Sr.norm()).item()
        ok = eo < 1e-2 and es < 1e-4
        S = S0.clone()
        t = ms(lambda: f(qkv, a, b, A, dt, S, o, B, 16, 0))
        row.append(f"{v[11:] or 'submitted'} {t:.4f} ms{'' if ok else f' FAIL o {eo:.1e} S {es:.1e}'}")
    gb = B * 16 * 128 * 128 * 8 / 1e9
    print(f"   B={B:<4} ({gb * 1000:.0f} MB moved) | " + " | ".join(row), flush=True)
print("DECDONE")
