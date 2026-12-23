#!/usr/bin/env python3
"""gdn_layer (decode) with the old fp16 state against the packed 10-bit state, and variants of the latter. On a GPU.
    python tools/tune_state.py ab_old          # ab_old: a copy of the submission from before the change
One step is 18 layers with their own buffers and phases, as in the model. Variants take turns."""
import os
import statistics
import subprocess
import sys
import tempfile
import time
from ctypes import CDLL, c_float, c_int, c_void_p

import torch

old, new = (open(f"{d}/gdn_kernels.cu", encoding="utf8").read() for d in (sys.argv[1], "my_submission"))


def sub(s, *pairs):
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


# all 128 values unpacked before the first barrier, as floats in registers
keep = sub(new, ("for (int m = 0; m < SW; ++m) s[m] = sp[m * D];",
                 "for (int m = 0; m < SW; ++m) s[m] = sp[m * D];\n    float sf[D];\n#pragma unroll\n    for (int i = 0; i < D; ++i) sf[i] = st_get(s[i / 3], i % 3);"),
           ("const float x = st_get(s[i / 3], i % 3);", "const float x = sf[i];"))
# unpacking without int-to-float conversions: the field goes into the mantissa of a float
trick = sub(new, ("{ return (float)((int)(w >> (10 * j) & 0x3ffu) - 512); }", """{
    if (j == 0) return __uint_as_float((w & 0x3ffu) | 0x4b000000u) - 8389120.f;             // 2^23 + 512
    if (j == 1) return __uint_as_float((w & 0xffc00u) | 0x46000000u) - 8704.f;              // 2^13 + 512
    return __uint_as_float(((w >> 7) & 0x7fe000u) | 0x44800000u) - 1536.f;                  // 2^10 + 512
}"""))
V = {"old: fp16": (old, 128 * 128 * 2), "10 bits, packed in registers": (new, 43 * 128 * 4), "10 bits, floats in registers": (keep, 43 * 128 * 4),
     "10 bits, no int-to-float conversions": (trick, 43 * 128 * 4)}
tmp, procs = tempfile.mkdtemp(), []
for i, (n, (src, _)) in enumerate(V.items()):
    open(f"{tmp}/{i}.cu", "w").write(src)
    a, b = torch.cuda.get_device_capability()
    procs.append(subprocess.Popen(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{a}{b}", "-shared", "-Xcompiler", "-fPIC", "-o", f"{tmp}/{i}.so", f"{tmp}/{i}.cu"]))
assert not any(p.wait() for p in procs)
P, I, F = c_void_p, c_int, c_float
fns = {}
for i, n in enumerate(V):
    f = CDLL(f"{tmp}/{i}.so").gdn_layer_launch
    f.restype, f.argtypes = I, [P] * 13 + [I, F, I, I, P]
    fns[n] = f
dev, L, BF = "cuda", 18, torch.bfloat16
for B in (64, 32, 8, 1):
    z = lambda *s, dt=torch.float32: torch.zeros(L, B, *s, dtype=dt, device=dev)
    p, conv_, w = torch.randn(B, 8224, device=dev).to(BF), z(6144, 4, dt=BF), (torch.randn(6144, 4, device=dev) / 2).to(BF)
    A, dt, nw = torch.zeros(16, device=dev) - 3, torch.zeros(16, device=dev), torch.ones(128, device=dev)
    state = z(16, 128 * 128 * 2, dt=torch.uint8)
    cs, pk, pd, om = z(16, 128), z(16, 9, 128, dt=BF), z(16, 9, 128), z(16, 9)
    pos, y, steps = torch.zeros(1, dtype=torch.long, device=dev), torch.empty(B, 2048, dtype=BF, device=dev), 36 * (2 if B > 8 else 12)
    res = {n: [] for n in V}
    for r in range(6):
        for n in list(V) if r % 2 else list(V)[::-1]:
            state.zero_(); cs.fill_(1e-3); om.zero_()
            if "10" in n:
                state.view(torch.int32).fill_(512 * (1 + 1024 + 1024 ** 2))
            def run(k):
                for s in range(k):
                    for l in range(L):
                        fns[n](p.data_ptr(), conv_[l].data_ptr(), w.data_ptr(), A.data_ptr(), dt.data_ptr(), state[l].data_ptr(), cs[l].data_ptr(),
                               pk[l].data_ptr(), pd[l].data_ptr(), om[l].data_ptr(), pos.data_ptr(), nw.data_ptr(), y.data_ptr(), B, 1e-6, l % 9, 0, None)
                    pos.add_(1)
            run(36); torch.cuda.synchronize()
            t = time.perf_counter(); run(steps); torch.cuda.synchronize()
            res[n].append((time.perf_counter() - t) / steps * 1e3)
            assert torch.isfinite(y.float()).all()
    print(f"== B={B}, ms per step of {L} layers")
    b = res["old: fp16"]
    for n, t in res.items():
        print(f"   {n:<38} {statistics.median(t):7.3f} ms  {statistics.median(x / v for x, v in zip(b, t)):.3f}x   state {V[n][1] * 16 * B * L / 1e6:.0f} MB", flush=True)
