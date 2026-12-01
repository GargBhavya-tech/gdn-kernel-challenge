#!/usr/bin/env python3
"""GPU benchmark of the newest ideas, part 1: compile checks and the int8 skinny GEMM. Run from the project root."""
import os
import re
import statistics
import subprocess
import sys
import tempfile
from ctypes import c_float, c_int, c_void_p

sys.path[:0] = [".", "tools", "experiments"]
import torch
import torch.nn.functional as F

from gdnbench import load_dims, load_submission, model_path
from gdnbench import kernel_bench as KB
from gdnbench.cuda import load_cuda, nvcc_path
from gdnbench.e2e_bench import eval_token_ids
from gdnbench.weights import load_weights
from test_new import q8_layout

torch.set_grad_enabled(False)
P, I, FL = [c_void_p], [c_int], [c_float]
FLAGS = ["-DSTATE_BITS=16"]
TMP = tempfile.mkdtemp()
subprocess.run([sys.executable, "experiments/make_cp.py"], check=True)
K = open("my_submission/gdn_kernels.cu").read()


def rd(n):
    return "\n" + open("experiments/" + n).read()


def lib(name, src):
    p = os.path.join(TMP, name + ".cu")
    open(p, "w").write(src)
    return load_cuda([p], name=name, build_dir=TMP, extra_flags=FLAGS)


def bind(l, name, types):
    f = getattr(l, name + "_launch")
    f.restype, f.argtypes = c_int, types + [c_void_p]

    def call(*a):
        e = f(*[x.data_ptr() if isinstance(x, torch.Tensor) else x for x in a], torch.cuda.current_stream().cuda_stream)
        assert not e, (name, e)
    return call


def ms(fn, n=40):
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


def layout(w):
    return tuple(torch.cat(z) for z in zip(*[q8_layout(c) for c in w.split(8192)]))


GEMM = lib("gemm8", K + rd("gemm8.cu"))
gemm8, gemv8 = bind(GEMM, "gemm8", P * 4 + I * 4), bind(GEMM, "gemv8", P * 4 + I * 4)
sub = load_submission("my_submission")
import gdn_backbone as BB

if __name__ == "__main__":
    print(torch.cuda.get_device_name(0), torch.__version__)
    print("== compile checks", flush=True)
    for nm, src in (("submission", K), ("tensor-core prefill", K + rd("gdn_prefill_tc.cu")), ("gemm8", K + rd("gemm8.cu")),
                    ("restart", K + rd("gdn_prefill_cp.cu"))):
        p, out = os.path.join(TMP, "c.cu"), []
        open(p, "w").write(src)
        for arch in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90"):
            if arch == "sm_75" and nm.startswith("tensor"):
                continue
            r = subprocess.run([nvcc_path(), "-O3", "-std=c++17", "-arch=" + arch, *FLAGS, "-c", "-o", os.path.join(TMP, "c.o"), p],
                               capture_output=True, text=True)
            out.append(arch + (" ok" if r.returncode == 0 else " FAIL " + (r.stderr.strip().splitlines() or ["?"])[0][:200]))
        print("  ", nm, "|", ", ".join(out), flush=True)
    print("== gemm8 against F.linear in fp16, ms (and gemv8)", flush=True)
    for O, In in ((8224, 1024), (7168, 1024), (1024, 3584), (1024, 2048), (248320, 1024)):
        w = (torch.randn(O, In, device="cuda") * .03).half()
        (q, s), (qv, sv), row = layout(w), BB._quantize(w), []
        for B in (1, 2, 4, 8, 16, 32, 64):
            x, y = torch.randn(B, In, device="cuda").bfloat16().half(), torch.empty(B, O, device="cuda", dtype=torch.float16)
            a = ms(lambda: F.linear(x, w))
            b = ms(lambda: gemm8(q, s, x, y, In, O, B, 1))
            r = F.linear(x, w).float()
            err = ((y.float() - r).norm() / r.norm()).item()
            c = f" (gemv8 {ms(lambda: gemv8(qv, sv, x, y, In, O, B, 1)):.3f})" if B <= 2 else ""
            row.append(f"B{B} {a:.3f} -> {b:.3f}{c}" + (f" ERR {err:.1e}" if err > 2e-2 else ""))
        print(f"   {O}x{In} |", " | ".join(row), flush=True)
    print("PART1DONE")
