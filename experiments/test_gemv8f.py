"""Emulator test of gemv8f: every variant against add_norm, gemv8 and swiglu run one after another."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import BF, FP, _F, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py").read()
ns = {"torch": torch, "BF16": torch.bfloat16}
exec(src[src.index("def _quantize"):src.index("class _State")], ns)
L = emu.build("my_submission/gdn_kernels.cu", "experiments/gemv8f.cu")
gemv8, norm, swiglu = bind(L, "gemv8", _P * 4 + _I * 4), bind(L, "add_norm", _P * 4 + _I + _F + _I), bind(L, "swiglu", _P * 2 + _I * 2)
gv, gf = bind(L, "gemv8v", _P * 4 + _I * 5), bind(L, "gemv8f", _P * 7 + _I * 4 + _F + _I)
bad = 0
for fmt in (1, 0):
    mm = FP if fmt else BF
    for O, I in ((8224, 1024), (1024, 3584), (1024, 2048)):
        q, s = ns["_quantize"]((torch.randn(O, I) * .05).half())
        x, r = torch.randn(1, I).to(BF).to(mm), torch.empty(1, O, dtype=mm)
        gemv8(q, s, x, r, I, O, 1, fmt)
        for P, v in [(1, i) for i in range(8)] + [(2, i) for i in range(4)] + [(4, i) for i in range(4)]:
            S, G = (((1, 4), (1, 4), (2, 4), (4, 4), (4, 2), (8, 1), (16, 1), (8, 2)) if P == 1 else ((1, 2), (2, 2), (2, 1), (4, 1)))[v]
            n = I // 64 // P
            if n % S or n // S % G or (P > 1 and O > 4096):
                continue
            y = torch.full((P, O), 7., dtype=mm if P == 1 else torch.float32)
            assert gv(q, s, x, y, I, O, P, v, fmt) == 0
            bad += not check(f"gemv8v {O}x{I} P={P} var {v} fmt {fmt}", y.float().sum(0), r[0].float(), 2e-3 if fmt else 6e-3)
    for O, post in ((8224, 0), (5120, 0), (7168, 1)):
        q, s = ns["_quantize"]((torch.randn(O, 1024) * .05).half())
        h, nw = (torch.randn(1, 1024) * 3).to(BF), (torch.randn(1024) * .3).to(BF)
        parts = torch.randn(2, 1024)
        for npx, xr in ((0, None), (0, parts.sum(0).to(mm)), (2, parts)):
            h1, n, r = h.clone(), torch.empty(1, 1024, dtype=mm), torch.empty(1, O, dtype=mm)
            norm(h1, 0 if xr is None else parts.sum(0).to(mm), nw, n, 1, 1e-6, fmt)
            gemv8(q, s, n, r, 1024, O, 1, fmt)
            if post:
                u = torch.empty(1, 3584, dtype=mm); swiglu(r, u, 1, fmt); r = u
            for v in range(4):
                ho, y = h.clone(), torch.full_like(r, 7.)
                assert gf(q, s, h, 0 if xr is None else xr, nw, ho, y, O, npx, post, v, 1e-6, fmt) == 0
                bad += not check(f"gemv8f {O} post {post} npx {npx} {'x' if xr is not None else '-'} var {v} fmt {fmt}", y.float(), r.float(), 3e-3 if fmt else 1e-2)
                bad += not torch.equal(ho, h1)
                if v == 0 and not torch.equal(y, r): print("   note: var 0 not bit-identical")
print("FAILED" if bad else "all ok", bad)
