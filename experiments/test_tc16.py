"""Tensor-core prefill (now inside my_submission/gdn_kernels.cu) on the emulator against the reference. fmt 1 feeds a and b as
fp16, as the backbone does in fp16 mode."""
import sys, time
sys.path[:0] = [".", "experiments"]
from test_emu import *
from test_emu import _P, _I
print("build", flush=True)
tc = bind(emu.build("my_submission/gdn_kernels.cu"), "gdn_prefill_tc16", _P * 10 + _I * 4)
for B, T, hard, fmt in ((1, 1, 0, 0), (1, 16, 0, 0), (1, 37, 0, 0), (2, 64, 0, 0), (1, 300, 0, 0), (1, 300, 1, 0),
                        (2, 50, 0, 1), (1, 300, 1, 1)):
    t0 = time.time()
    qkv, a, b, A, dt = prefill_inputs(B, T)
    if hard:
        A, b = A * 0 - 30, b * 0 + 8
    if fmt:                                       # the kernel reads fp16 a, b and rounds them to bf16, like gdn_coef_kernel
        a16, b16 = a.half(), b.half()
        a, b = a16.to(BF), b16.to(BF)
    n = B * H * ((T + 15) // 16)
    o, S = torch.empty(B, T, H, D, dtype=BF), torch.empty(B, H, D, D)
    tc(qkv, a16 if fmt else a, b16 if fmt else b, A, dt, torch.empty(n * 52), torch.empty(n * 512, dtype=BF),
       torch.empty(n * 2048, dtype=BF), o, S, B, T, 16, fmt)
    ro, rS = R.gdn_prefill(qkv, a, b, A, dt)
    tag = f"fp16 tensor-core prefill {B}x{T}{' hard' if hard else ''} fmt {fmt}"
    check(tag + " o", o, ro, 1.5e-2)
    check(tag + f" S  ({time.time() - t0:.0f} s)", S, rS, 1.5e-2)
