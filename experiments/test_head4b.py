"""Emulator test of the batched int4 scan (experiments/head4b.cu). From the project root."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import FP, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": torch.bfloat16}
exec(src[src.index("def _quantize"):src.index("class _State")], ns)
g = bind(emu.build("my_submission/gdn_kernels.cu", "experiments/head4b.cu"), "head4b_scan", _P * 5 + _I * 3)
for O, I, B in ((544, 1024, 64), (96, 512, 9), (256, 128, 3)):
    w, x = (torch.randn(O, I) * .05).half(), torch.randn(B, I).to(FP)
    q, s = ns["_quantize4"](w)
    y, best = torch.empty(B, O, dtype=FP), torch.zeros(B, dtype=torch.int32)
    g(q, s, x, y, best, I, O, B)
    u = q.view(O // 32, I // 32, 32, 16).transpose(1, 2).reshape(O, I // 2).to(torch.int32)
    u = torch.stack([u & 15, u >> 4], -1).view(O, I)
    wq = (torch.where(u > 7, u - 16, u).float().view(O, I // 64, 64) * s.view(O // 32, I // 64, 32).transpose(1, 2).reshape(O, I // 64, 1).float()).view(O, I)
    ref = x.float() @ wq.T
    check(f"head4b scan {O}x{I} B={B}", y.float(), ref, 1e-3)
    check(f"   best", best.float() / 65536, ref.amax(1), 1e-3)
