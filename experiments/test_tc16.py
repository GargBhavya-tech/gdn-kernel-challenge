"""Tensor-core prefill on the emulator against the reference."""
import sys, time
sys.path[:0] = [".", "experiments"]
from test_emu import *
from test_emu import _P, _I
print("build", flush=True)
tc = bind(emu.build("my_submission/gdn_kernels.cu", "experiments/gdn_prefill_tc16.cu"), "gdn_prefill_tc16", _P * 10 + _I * 3)
for B, T, hard in ((1, 1, 0), (1, 16, 0), (1, 37, 0), (2, 64, 0), (1, 300, 0), (1, 300, 1)):
    t0 = time.time()
    qkv, a, b, A, dt = prefill_inputs(B, T)
    if hard:
        A, b = A * 0 - 30, b * 0 + 8
    n = B * H * ((T + 15) // 16)
    o, S = torch.empty(B, T, H, D, dtype=BF), torch.empty(B, H, D, D)
    tc(qkv, a, b, A, dt, torch.empty(n * 52), torch.empty(n * 512, dtype=BF), torch.empty(n * 2048, dtype=BF), o, S, B, T, 16)
    ro, rS = R.gdn_prefill(qkv, a, b, A, dt)
    check(f"fp16 tensor-core prefill {B}x{T}{' hard' if hard else ''} o", o, ro, 1.5e-2)
    check(f"fp16 tensor-core prefill {B}x{T}{' hard' if hard else ''} S  ({time.time() - t0:.0f} s)", S, rS, 1.5e-2)
