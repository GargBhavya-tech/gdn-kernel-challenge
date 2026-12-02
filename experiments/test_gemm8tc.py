"""Emulator test of gemm8tc (experiments/gemm8tc.cu) with the gemv8 weight layout of gdn_backbone._quantize."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import BF, FP, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": torch.bfloat16}
exec(src[src.index("def _quantize"):src.index("class _State")].split("\nATTN_CHUNK")[0], ns)
g = bind(emu.build("my_submission/gdn_kernels.cu"), "gemm8tc", _P * 6 + _I * 5)
ws, cnt = torch.zeros(64 * 8224), torch.zeros(8192, dtype=torch.int32)
for O, I, B, fmt in ((64, 128, 5, 1), (96, 1024, 9, 1), (1024, 2048, 32, 1), (160, 3584, 3, 0), (20480, 256, 17, 1), (64, 256, 64, 0)):
    mm = FP if fmt else BF
    w, x = (torch.randn(O, I) * .05).half(), torch.randn(B, I).to(BF).to(mm)
    q, s = ns["_quantize"](w)
    y = torch.empty(B, O, dtype=mm)
    g(q, s, x, y, ws, cnt, I, O, B, fmt, ws.numel())
    y2 = torch.empty_like(y)
    g(q, s, x, y2, ws, cnt, I, O, B, fmt, ws.numel())
    r = w.float().view(O, I // 64, 64)
    sc = (r.abs().amax(-1) / 127).to(BF).float()
    wq = ((r / sc[..., None]).round().clamp(-127, 127) * sc[..., None]).view(O, I)
    check(f"gemm8tc {O}x{I} B={B} fmt {fmt}", y.float(), x.float() @ wq.T, 2e-3)
    print("   workspace left zero:", bool(ws.abs().max() == 0 and cnt.abs().max() == 0), "| second call bit-identical:",
          torch.equal(y, y2), flush=True)
