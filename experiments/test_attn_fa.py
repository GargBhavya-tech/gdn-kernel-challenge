"""Emulator test of attn_fa (gdn_kernels.cu) against exact attention in fp64. From the project root."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import FP, _I, _P, bind, check, emu
fa = bind(emu.build("my_submission/gdn_kernels.cu"), "attn_fa", _P * 4 + _I * 3)
bad = 0
for B, T, cap, sc in ((1, 1, 1, 1), (1, 7, 64, 1), (1, 33, 33, 3), (2, 64, 70, 1), (1, 65, 128, 8), (2, 200, 256, 3), (1, 256, 256, 1)):
    q, k, v = (torch.randn(B * 8, T, 256) * sc).to(FP), (torch.randn(B * 2, cap, 256)).to(FP), torch.randn(B * 2, cap, 256).to(FP)
    k[:, T:], v[:, T:] = float("nan"), float("nan")
    o = torch.full((B * 8, T, 256), 7., dtype=FP)
    assert fa(q, k, v, o, B, T, cap) == 0
    s = q.double() @ k[:, :T].double().repeat_interleave(4, 0).transpose(1, 2) / 16
    s.masked_fill_(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    bad += not check(f"attn_fa {B}x{T} cap {cap} scale {sc}", o, s.softmax(-1) @ v[:, :T].double().repeat_interleave(4, 0), 2e-3)
print("FAILED" if bad else "all ok")
