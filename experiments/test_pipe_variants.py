"""The variants of experiments/pipe_variants.py on the emulator against the reference (python experiments/test_pipe_variants.py
"all three"): every block split, both operand formats, odd lengths, weak decay with strong updates (hard), strong decay, zero keys, and guard bytes around the outputs."""
import sys, time
sys.path[:0] = [".", "experiments"]
from test_emu import *
from test_emu import _P, _I
import os, tempfile
import pipe_variants as V
name = sys.argv[1]
src = os.path.join(tempfile.mkdtemp(), "v.cu")
open(src, "w", encoding="utf8").write(V.apply(open("my_submission/gdn_kernels.cu", encoding="utf8").read(), {**V.NEW, **V.MORE}[name]))
f = bind(emu.build(src), "gdn_prefill_pipe", _P * 7 + _I * 6)
good = True
cases = [(1, 1, "", 0), (1, 16, "", 0), (1, 17, "", 0), (2, 37, "", 0), (2, 64, "", 0), (1, 300, "", 0), (1, 300, "hard", 0),
         (1, 100, "decay", 0), (1, 100, "zero", 0), (2, 50, "", 1)]
for B, T, kind, fmt in cases:
    qkv, a, b, A, dt = prefill_inputs(B, T)
    if kind == "hard":
        A, b = A * 0 - 30, b * 0 + 8
    if kind == "decay":
        A, a = A * 0 + 4, a * 0 + 6
    if kind == "zero":
        qkv[:, 20:60] = 0
    aa, bb = a, b
    if fmt:
        aa, bb = a.half(), b.half()
        a, b = aa.to(BF), bb.to(BF)
    ro, rS = R.gdn_prefill(qkv, a, b, A, dt)
    for prec in (0, 1):
        for vt in (8, 4):
            t0, G = time.time(), 4096
            bo, bS = torch.full((B * T * H * D + 2 * G,), 7., dtype=BF), torch.full((B * H * D * D + 2 * G,), 7.)
            o, S = bo[G:-G].view(B, T, H, D), bS[G:-G].view(B, H, D, D)
            e = f(qkv, aa, bb, A, dt, o, S, B, T, 16, fmt, vt, prec)
            tag = f"pipe {'fp16' if prec else 'bf16'} vt {vt} {B}x{T} {kind} fmt {fmt}"
            good &= e == 0 and check(tag + " o", o, ro, 1.5e-2) and check(tag + f" S ({time.time() - t0:.0f} s)", S, rS, 1.5e-2)
            clean = all((x[:G] == 7).all() and (x[-G:] == 7).all() for x in (bo, bS))
            good &= clean
            if not clean:
                print("FAIL wrote outside its outputs", tag)
print("ALL OK" if good else "FAILED")
