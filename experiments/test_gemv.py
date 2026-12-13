"""Emulator test of gemv8 (all kernels) with the layout of gdn_backbone._quantize."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import BF, FP, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": torch.bfloat16}
exec(src[src.index("def _quantize"):src.index("class _State")], ns)
g = bind(emu.build("my_submission/gdn_kernels.cu"), "gemv8", _P * 4 + _I * 4)
for O, I, B, fmt in ((1024, 3584, 1, 1), (1024, 2048, 1, 0), (5120, 1024, 1, 0), (1024, 2048, 2, 1), (1024, 3584, 2, 0), (8224, 1024, 1, 1), (1024, 3584, 3, 1), (1024, 3584, 4, 0), (8224, 1024, 3, 0), (7168, 1024, 4, 1)):
    mm = FP if fmt else BF
    w, x = (torch.randn(O, I) * .05).half(), torch.randn(B, I).to(BF).to(mm)
    q, s = ns["_quantize"](w)
    y = torch.empty(B, O, dtype=mm)
    g(q, s, x, y, I, O, B, fmt)
    check(f"gemv8 {O}x{I} B={B} fmt {fmt}", y.float(), x.float() @ w.float().T, 1e-2)
