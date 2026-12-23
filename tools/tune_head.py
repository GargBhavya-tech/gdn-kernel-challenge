#!/usr/bin/env python3
"""Variants of the batched int4 scan (experiments/head4b.cu) at batch 64 against the int8 head. On a GPU."""
import os
import statistics
import subprocess
import sys
import tempfile
from ctypes import CDLL, c_int, c_void_p

sys.path[:0] = [".", "my_submission"]
import torch

import gdn_backbone as BB
import gdn_lib as G

base = open("my_submission/gdn_kernels.cu", encoding="utf8").read()
src = open("experiments/head4b.cu", encoding="utf8").read()


def sub(s, *pairs):
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


tiles = lambda s, n: s.replace("head4b_scan_kernel<N, 2>", f"head4b_scan_kernel<N, {n}>").replace("const int grid = (O + GT_W * 32 - 1) / (GT_W * 32);", f"const int grid = (O + GT_W * 16 * {n} - 1) / (GT_W * 16 * {n});")
# the weights of the next group are requested before the current one is multiplied
i, j = src.index("            u32 a[TW][2][2];"), src.index("            float tmp[TW][NO][4];")
body = src[i:j]
ahead = src[:i] + "            u32 a[TW][2][2];\n#pragma unroll\n            for (int j = 0; j < TW * 4; ++j) a[j / 4][j / 2 % 2][j % 2] = nx[j / 4][j / 2 % 2][j % 2];\n            LOADNX(grp + 1)\n" + src[j:]
load = body.replace("            u32 a[TW][2][2];\n", "").replace("a[j][u]", "nx[j][u]").replace("const bool ok = tl * 16 < O;", "const bool ok = tl * 16 < O && (GRP) < G64;").replace("+ grp * 2", "+ (GRP) * 2").replace("#pragma unroll", '_Pragma("unroll")')
macro = "#define LOADNX(GRP) " + " \\\n".join(l for l in load.rstrip().split("\n")) + "\n"
ahead = sub(ahead, ("template <int NO, int TW>\n__global__ void head4b_scan_kernel", macro + "template <int NO, int TW>\n__global__ void head4b_scan_kernel"),
            ("    for (int kc = 0; kc < I; kc += GT_CH) {", "    u32 nx[TW][2][2];\n    LOADNX(0)\n    for (int kc = 0; kc < I; kc += GT_CH) {"))
V = {"2 tiles per warp": src, "1 tile per warp": tiles(src, 1), "2 tiles, loads one group ahead": ahead, "1 tile, loads one group ahead": tiles(ahead, 1),
     "3 tiles, loads one group ahead": tiles(ahead, 3)}
if "--print" in sys.argv:
    print(ahead); sys.exit()
tmp, ps = tempfile.mkdtemp(), []
a, b = torch.cuda.get_device_capability()
for k, s in enumerate(V.values()):
    open(f"{tmp}/{k}.cu", "w").write(base + s)
    ps.append(subprocess.Popen(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{a}{b}", "-shared", "-Xcompiler", "-fPIC", "-o", f"{tmp}/{k}.so", f"{tmp}/{k}.cu"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
fns = {}
for k, (n, p) in enumerate(zip(V, ps)):
    out = p.communicate()[0]
    assert p.returncode == 0, out[-3000:]
    f = CDLL(f"{tmp}/{k}.so").head4b_scan_launch
    f.restype, f.argtypes = c_int, [c_void_p] * 5 + [c_int] * 3 + [c_void_p]
    fns[n] = f
O, B = 248320, 64
w = (torch.randn(O, 1024, device="cuda") * .02).half()
(q8, s8), (q4, s4) = BB._quantize(w), BB._quantize4(w)
x, best = torch.randn(B, 1024, device="cuda").half(), torch.zeros(64, dtype=torch.int32, device="cuda")
y = torch.empty(B, O, dtype=torch.float16, device="cuda")
ws, cnt = torch.zeros(64 * 8224, device="cuda"), torch.zeros(2048, dtype=torch.int32, device="cuda")
runs = {"int8 head": lambda: G.gemm8tc(q8.data_ptr(), s8.data_ptr(), x.data_ptr(), y.data_ptr(), ws.data_ptr(), cnt.data_ptr(), 1024, O, B, 1, ws.numel())}
for n, f in fns.items():
    runs[n] = lambda f=f: f(q4.data_ptr(), s4.data_ptr(), x.data_ptr(), y.data_ptr(), best.data_ptr(), 1024, O, B, None)
ref = None
for n in fns:
    runs[n](); torch.cuda.synchronize()
    ref = y.clone() if ref is None else ref
    assert torch.equal(ref, y), n
t = {n: [] for n in runs}
for r in range(10):
    for n in list(runs)[:: 1 if r % 2 else -1]:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(30):
            runs[n]()
        s.record()
        for _ in range(100):
            runs[n]()
        e.record(); e.synchronize()
        t[n].append(s.elapsed_time(e) / 100)
for n, v in t.items():
    print(f"   {n:<34} {statistics.median(v):.3f} ms", flush=True)
