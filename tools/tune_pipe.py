#!/usr/bin/env python3
"""Where the single-pass prefill kernel spends its time: compiles textual variants of it side by side and times them in random
order on random inputs. A variant that removes work is wrong on purpose; it shows what that work costs.

    python tools/tune_pipe.py
"""
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int, c_void_p

sys.path[:0] = ["."]
import torch

from gdnbench.cuda import load_cuda

src = open("my_submission/gdn_kernels.cu", encoding="utf8").read()
head = src[:src.index("// ------------------------------------------------------------------------------------------------ conv1d_decode")]
tc = src[src.index("// ===== fp16 tensor-core gdn_prefill"):src.index("// a 16 x 16 A operand from two 16 x 8")]
pipe = src[src.index("// ===== single-pass gdn_prefill"):src.index("// ===== int8-weight GEMM on fp16")]
BASE = head + tc + pipe

VARIANTS = {                                       # name: [(old, new), ...]
    "base": [],
    "no inverse": [("for (int s = 0; s < PT - 1; ++s) {", "for (int s = 0; s < 1; ++s) {")],
    "no L": [("if (live && (hw & 3) == 0) {", "if (false) {")],
    "no Qd": [("if (live && (hw & 3) == 1) {", "if (false) {")],
    "no scalars": [("if (live && hw == 2 && lane < PT) {", "if (false) {")],
    "no a, b": [("if (hw == 3) {", "if (false) {")],
    "no gram": [("if (live && hw < 4) {", "if (false) {")],
    "no |q|^2": [("if (live && hw >= PH - 4) {", "if (false) {")],
    "no helper work": [("const bool live = ch + 1 >= 0 && ch + 1 < nc;", "const bool live = false;")],
}


DIRS = []


def make(name):
    s = BASE
    for a, b in VARIANTS[name]:
        assert s.count(a) == 1, (name, s.count(a), a)
        s = s.replace(a, b)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "v.cu")
    open(p, "w").write(s)
    if name == "base":
        DIRS.append(d)
    f = load_cuda([p], name="v", build_dir=d).gdn_prefill_pipe_launch
    f.restype, f.argtypes = c_int, [c_void_p] * 7 + [c_int] * 6 + [c_void_p]
    return f


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        fns = dict(zip(VARIANTS, ex.map(make, VARIANTS)))
    so = [os.path.join(r, f) for r, _, fs in os.walk(DIRS[0]) for f in fs if f.endswith(".so")][0]
    sass, fname, count = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout, None, {}
    for line in sass.splitlines():                     # instructions, spills (STL/LDL) and shared-memory accesses per kernel
        if "Function :" in line:
            fname = line.split(":")[1].strip()
            count[fname] = [0, 0, 0, 0]
        elif fname and re.search(r"/\*[0-9a-f]{4,}\*/", line) and ";" in line:
            c = count[fname]
            c[0] += 1
            c[1] += " STL" in line or " LDL" in line
            c[2] += " LDS" in line or " STS" in line
            c[3] += "HMMA" in line or "BMMA" in line
    for k, c in count.items():
        if "pipe" in k:
            print(k, "instructions %d, spills %d, shared %d, mma %d" % tuple(c))
    torch.manual_seed(0)
    A, dt = torch.rand(16, device="cuda") * 2, torch.rand(16, device="cuda") - 4
    for B, T, vts in ((1, 16384, (8, 4)), (64, 512, (8, 4))):
        qkv = torch.randn(B, T, 6144, device="cuda", dtype=torch.bfloat16)
        a, b = (torch.randn(B, T, 16, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        o = torch.empty(B, T, 2048, device="cuda", dtype=torch.bfloat16)
        S = torch.empty(B, 16, 128, 128, device="cuda")
        ptr = [x.data_ptr() for x in (qkv, a, b, A, dt, o, S)]
        stream = torch.cuda.current_stream().cuda_stream
        jobs = [(n, v, p) for n in fns for v in vts for p in (0, 1)]
        ts = {j: [] for j in jobs}
        for r in range(13):
            random.shuffle(jobs)
            for j in jobs:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                e = fns[j[0]](*ptr, B, T, 16, 0, j[1], j[2], stream)
                torch.cuda.synchronize()
                ts[j].append((time.perf_counter() - t0) * 1e3 if not e else float("nan"))
        print(f"{B}x{T}", subprocess.run("nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader",
                                         shell=True, capture_output=True, text=True).stdout.strip())
        for n in fns:
            print(f"  {n:<22}", "  ".join(f"vt{v}{'b' if not p else 'h'} {statistics.median(ts[n, v, p][1:]):.3f}" for v in vts for p in (0, 1)), flush=True)
        del qkv, a, b, o, S
    print("TUNEDONE")
