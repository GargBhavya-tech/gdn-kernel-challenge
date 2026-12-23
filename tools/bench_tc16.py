#!/usr/bin/env python3
"""Tensor-core gdn_prefill (experiments/gdn_prefill_tc16.cu, needs sm_75+) on a GPU: correctness, and time against the baseline
and the submitted kernel.    python tools/bench_tc16.py"""
import os
import sys
import tempfile
from ctypes import c_int, c_void_p

sys.path[:0] = [".", "tools"]
import torch

from gdnbench import baseline_slots, load_submission
from gdnbench import kernel_bench as KB
from gdnbench.cuda import load_cuda
from gdnbench.e2e_bench import eval_token_ids
from gdnbench.model import Qwen35
from gdnbench.settings import BENCH_SHAPES, CHECK_SHAPES
from gdnbench.timing import L2Flush, Spin

major, minor = torch.cuda.get_device_capability()
print(torch.cuda.get_device_name(0), f"sm_{major}{minor}")
if major < 7:
    sys.exit("no fp16 tensor cores on this GPU: nothing to test")
src = open("my_submission/gdn_kernels.cu").read() + "\n" + open("experiments/gdn_prefill_tc16.cu").read()
tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "tc.cu")
open(path, "w").write(src)
fn = load_cuda([path], name="tc", build_dir=tmp).gdn_prefill_tc16_launch
fn.restype, fn.argtypes = c_int, [c_void_p] * 10 + [c_int] * 3 + [c_void_p]


def tc(qkv, a, b, A, dt):
    B, T, _ = qkv.shape
    n = B * 16 * ((T + 15) // 16)

    def e(*s, dtype=torch.bfloat16):
        return torch.empty(*s, dtype=dtype, device="cuda")
    o, S = e(B, T, 16, 128), e(B, 16, 128, 128, dtype=torch.float32)
    t = (qkv, a, b, A, dt, e(n * 52, dtype=torch.float32), e(n * 512), e(n * 2048), o, S)
    err = fn(*[x.data_ptr() for x in t], B, T, 16, torch.cuda.current_stream().cuda_stream)
    assert not err, err
    return o, S


base = Qwen35.from_pretrained()
P, real = KB.LayerParams(base), KB.record_real_inputs(base, eval_token_ids(1, 1000), layers=range(18))["gdn_prefill"]
del base
torch.cuda.empty_cache()
cases = [(str(s), KB.make_inputs("gdn_prefill", s, P, seed=100 + j))
         for j, s in enumerate(CHECK_SHAPES["gdn_prefill"] + BENCH_SHAPES["gdn_prefill"])]
cases += [(f"real layer {j}", tuple(x.cuda() for x in r)) for j, r in enumerate(real)]
for name, args in cases:
    ok, m = KB.check_case(tc, "gdn_prefill", args)
    print("ok  " if ok else "FAIL", name,
          [{k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in x.items() if k != "trace"} for x in m])
sub = load_submission("my_submission")
flush, spin = L2Flush(), Spin(1.0)
for s in BENCH_SHAPES["gdn_prefill"] + [(8, 512), (1, 512)]:
    out = []
    for nm, f in (("submitted", sub.slots.gdn_prefill), ("fp16 tensor-core", tc)):
        t, err = KB.time_shape("gdn_prefill", f, baseline_slots().gdn_prefill, s, P, flush, spin, False)
        ms, b = t["submission"]["median_ms"], t["baseline"]["median_ms"]
        out.append(f"{nm} {ms:.4f} ms ({b / ms:.2f}x){' ERR ' + err[:80] if err else ''}")
    print(s, "|", " | ".join(out))
print("TCDONE")
