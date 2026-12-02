"""Emulator check of the gdn_decode variants (experiments/gdn_decode_v.cu) against the reference. From the project root."""
import sys
sys.path[:0] = [".", "experiments"]
from test_emu import *
from test_emu import _P, _I
lib2 = emu.build("my_submission/gdn_kernels.cu", "experiments/gdn_decode_v.cu")
for v in ("gdn_decode", "gdn_decode_v1", "gdn_decode_v2"):
    f = bind(lib2, v, _P * 7 + _I * 3)
    for B, fmt in ((1, 0), (3, 0), (2, 1)):
        qkv = F.silu(torch.randn(B, 6144) * 1.5).to(BF)
        a, b = torch.randn(B, H).to(BF), torch.randn(B, H).to(BF)
        A, dt = params()
        S0 = torch.randn(B, H, D, D) * .05
        S, o = S0.clone(), torch.empty(B, H, D, dtype=BF)
        f(qkv, a.half() if fmt else a, b.half() if fmt else b, A, dt, S, o, B, 16, fmt)
        if fmt:
            a, b = a.half().to(BF), b.half().to(BF)
        Sr = S0.clone()
        ro = R.gdn_decode(qkv, a, b, A, dt, Sr)
        check(f"{v} B={B} fmt {fmt} o", o, ro, 1e-3)
        check(f"{v} B={B} fmt {fmt} S", S, Sr, 1e-4)
