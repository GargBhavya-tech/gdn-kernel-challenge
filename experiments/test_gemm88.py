"""Emulator test of the int8 x int8 prefill matmul (gemm88) and of quant_rows, against the same arithmetic in PyTorch."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
import torch.nn.functional as F
from test_emu import BF, FP, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": BF}
exec(src[src.index("def _quantize"):src.index("class _State")], ns)
lib = emu.build("my_submission/gdn_kernels.cu", "experiments/gemm88.cu")
mm88, quant = bind(lib, "gemm88", _P * 5 + _I * 4), bind(lib, "quant_rows", _P * 3 + _I * 4)
torch.manual_seed(0)


def fake(w):
    r = w.float().view(w.shape[0], -1, 64)
    s = (r.abs().amax(-1, keepdim=True) / 127).to(BF).float()
    return ((r / s.clamp(min=1e-30)).round().clamp(-127, 127) * s).view(w.shape)


for O, I, R, fmt in ((32, 64, 1, 0), (160, 1024, 37, 0), (1024, 3584, 130, 0), (8224, 1024, 33, 0), (96, 2048, 256, 1), (256, 128, 100, 1)):
    mm, P = FP if fmt else BF, (R + 31) // 32 * 32
    w, x = (torch.randn(O, I) * .05).to(mm), (torch.randn(R, I) * torch.logspace(-2, 1, I)[None]).to(BF).to(mm)
    x[0, :64] = 0
    q, s = ns["_quantize"](w)
    x8, sx = torch.full((P * I + 64,), 77, dtype=torch.int8), torch.empty(P * I // 64, dtype=BF)
    quant(x, x8, sx, I, R, 0, fmt)
    assert (x8[P * I:] == 77).all()
    back = (x8[:P * I].view(P // 32, I // 16, 32, 16).transpose(1, 2).reshape(P, I // 64, 64).float()
            * sx.view(P // 32, I // 64, 32).transpose(1, 2).reshape(P, I // 64, 1).float()).view(P, I)
    check(f"quant_rows {R}x{I} fmt {fmt}", back[:R], fake(x), 2e-3)
    assert (back[R:] == 0).all()
    y = torch.full((R * O + 64,), 3., dtype=mm)
    mm88(q, s, x8, sx, y, I, O, R, fmt)
    assert (y[R * O:] == 3).all(), "wrote past the end"
    check(f"gemm88 {O}x{I} R={R} fmt {fmt}", y[:R * O].view(R, O).float(), back[:R] @ fake(w).T, 3e-3)
for R, fmt in ((5, 0), (64, 1)):
    mm, P = FP if fmt else BF, (R + 31) // 32 * 32
    g = torch.randn(R, 2 * 3584).to(BF).to(mm)
    x8, sx = torch.empty(P * 3584, dtype=torch.int8), torch.empty(P * 56, dtype=BF)
    quant(g, x8, sx, 3584, R, 1, fmt)
    back = (x8.view(P // 32, 224, 32, 16).transpose(1, 2).reshape(P, 56, 64).float()
            * sx.view(P // 32, 56, 32).transpose(1, 2).reshape(P, 56, 1).float()).view(P, 3584)[:R]
    check(f"quant_rows swiglu R={R} fmt {fmt}", back, fake(F.silu(g[:, :3584].float()) * g[:, 3584:].float()), 2e-3)
