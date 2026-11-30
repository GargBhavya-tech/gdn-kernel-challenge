"""Runs the CUDA kernels on the CPU emulator and compares them with gdnbench/reference.py. From the project root:

    python experiments/test_emu.py
"""
import math
import os
import sys
from ctypes import c_float, c_int, c_void_p

sys.path[:0] = [".", "experiments"]
import torch
import torch.nn.functional as F

import emu
from gdnbench import reference as R

torch.manual_seed(0)
BF, FP = torch.bfloat16, torch.float16
H, D, M = 16, 128, 9
lib = emu.build("my_submission/gdn_kernels.cu")
_P, _I, _F = [c_void_p], [c_int], [c_float]


def bind(lib, name, types):
    f = getattr(lib, name + "_launch")
    f.restype, f.argtypes = c_int, types + [c_void_p]
    return lambda *a: f(*[x.data_ptr() if isinstance(x, torch.Tensor) else x for x in a], 0)


K = {n: bind(lib, n, t) for n, t in dict(
    conv1d_prefill=_P * 4 + _I * 4, conv1d_decode=_P * 4 + _I * 3, gdn_prefill=_P * 8 + _I * 4, gdn_decode=_P * 7 + _I * 3,
    gated_rmsnorm=_P * 4 + _I + _F + _I * 2, gdn_pack=_P * 4 + _I, gdn_decode_lazy=_P * 12 + _I * 4,
    gdn_layer=_P * 13 + _I + _F + _I * 2).items()}


def err(a, b):
    d = (a.double() - b.double())
    return d.norm().item() / max(b.double().norm().item(), 1e-30), d.abs().max().item() / max(b.double().abs().max().item(), 1e-30)


def check(name, a, b, tol):
    e = err(a, b)
    ok = e[0] <= tol and a.shape == b.shape
    print(f"[{'ok' if ok else 'FAIL'}] {name:<44} rel_l2 {e[0]:.1e} max {e[1]:.1e}", flush=True)
    return ok


def params():
    A = (torch.rand(H) * 16).clamp(min=.1).log()
    dt = torch.exp(torch.rand(H) * (math.log(.1) - math.log(.001)) + math.log(.001))
    return A, dt + torch.log(-torch.expm1(-dt))


def prefill_inputs(B, T):
    rn = lambda *s: torch.randn(*s).to(BF)
    return (F.silu(torch.randn(B, T, 6144) * 1.5).to(BF), rn(B, T, H), rn(B, T, H)) + params()


def gdn_prefill(qkv, a, b, A, dt):
    B, T, _ = qkv.shape
    o, S = torch.empty(B, T, H, D, dtype=BF), torch.empty(B, H, D, D)
    K["gdn_prefill"](qkv, a, b, A, dt, torch.empty(B * H * ((T + 3) // 4) * 36), o, S, B, T, 16, 0)
    return o, S


if __name__ == "__main__":
    # the kernels that already run on a GPU: this validates the emulator
    for B, T in ((1, 1), (1, 37), (2, 65)):
        x, w = torch.randn(B, T, 6144).to(BF), torch.randn(6144, 4).to(BF)
        y, st = torch.empty_like(x), torch.empty(B, 6144, 4, dtype=BF)
        K["conv1d_prefill"](x, w, y, st, B, T, 1536, 0)
        ry, rs = R.conv1d_prefill(x, w)
        check(f"conv1d_prefill {B}x{T} y", y, ry, 1e-2)
        check(f"conv1d_prefill {B}x{T} state", st, rs, 0)
        inp = prefill_inputs(B, T)
        o, S = gdn_prefill(*inp)
        ro, rS = R.gdn_prefill(*inp)
        check(f"gdn_prefill {B}x{T} o", o, ro, 1.5e-2)
        check(f"gdn_prefill {B}x{T} S", S, rS, 1.5e-2)

    # the whole decode layer: separate kernels against the fused one and against the reference, over 40 steps
    for fmt, mm in ((0, BF), (1, FP)):
        B, eps, T0 = 2, 1e-6, 20
        A, dt = params()
        w, nw = (torch.randn(6144, 4) * .5).to(BF), torch.rand(D) + .5
        inp = prefill_inputs(B, T0)[:3] + (A, dt)
        _, S0 = R.gdn_prefill(*inp)
        mk = lambda: (torch.empty(B, H, D, D, dtype=FP), torch.empty(B, H, D), torch.zeros(B, H, M, D, dtype=BF),
                      torch.zeros(B, H, M, D), torch.empty(B, H, M))
        sa, sb = mk(), mk()
        for s in (sa, sb):
            K["gdn_pack"](S0, s[0], s[1], s[4], B)
        ca = torch.randn(B, 6144, 4).to(BF)
        cb, cr, Sr = ca.clone(), ca.clone(), S0.clone()
        ya_all, yb_all, yr_all = [], [], []
        for step in range(40):
            pos = torch.tensor([T0 + step])
            p = torch.randn(B, 8224).to(mm)
            pf = p.to(BF)
            # separate kernels
            qkv, o, ya = torch.empty(B, 6144, dtype=BF), torch.empty(B, 2048, dtype=BF), torch.empty(B, 2048, dtype=mm)
            pp = p.data_ptr()
            K["conv1d_decode"](p, ca, w, qkv, B, 2056, fmt)
            K["gdn_decode_lazy"](qkv, pp + 8192 * 2, pp + 8208 * 2, A, dt, *sa, pos, o, B, 5, 8224, fmt)
            K["gated_rmsnorm"](o, pp + 6144 * 2, nw, ya, B * 16, eps, 2056, fmt)
            # fused kernel
            yb = torch.empty(B, 2048, dtype=mm)
            K["gdn_layer"](p, cb, w, A, dt, *sb, pos, nw, yb, B, eps, 5, fmt)
            # reference
            q1 = R.conv1d_decode(pf[:, :6144].contiguous(), cr, w)
            oo = R.gdn_decode(q1, pf[:, 8192:8208].contiguous(), pf[:, 8208:].contiguous(), A, dt, Sr)
            yr = R.gated_rmsnorm(oo.reshape(-1, D), pf[:, 6144:8192].reshape(-1, D), nw, eps).view(B, 2048)
            ya_all.append(ya), yb_all.append(yb), yr_all.append(yr)
        ya, yb, yr = (torch.stack(x).float() for x in (ya_all, yb_all, yr_all))
        check(f"decode layer fmt {fmt}: fused vs separate", yb, ya, 1e-5)
        check(f"decode layer fmt {fmt}: conv state", cb, cr, 0)
        check(f"decode layer fmt {fmt}: fused vs reference", yb, yr, 1e-2)
        check(f"decode layer fmt {fmt}: base state", sb[0], sa[0], 0)

    # int8 base state: the fused layer against the reference
    lib8 = emu.build("my_submission/gdn_kernels.cu", flags=("-DSTATE_BITS=8",))
    pack8, layer8 = bind(lib8, "gdn_pack", _P * 4 + _I), bind(lib8, "gdn_layer", _P * 13 + _I + _F + _I * 2)
    B, A, dt = 2, *params()
    w, nw = (torch.randn(6144, 4) * .5).to(BF), torch.rand(D) + .5
    inp = prefill_inputs(B, 60)[:3] + (A, dt)
    _, S0 = R.gdn_prefill(*inp)
    s8 = (torch.empty(B, H, D, D, dtype=torch.int8), torch.empty(B, H, D), torch.zeros(B, H, M, D, dtype=BF),
          torch.zeros(B, H, M, D), torch.empty(B, H, M))
    pack8(S0, s8[0], s8[1], s8[4], B)
    cb = torch.randn(B, 6144, 4).to(BF)
    cr, Sr, ys, yr = cb.clone(), S0.clone(), [], []
    for step in range(60):
        p = torch.randn(B, 8224).to(BF)
        y = torch.empty(B, 2048, dtype=BF)
        layer8(p, cb, w, A, dt, *s8, torch.tensor([60 + step]), nw, y, B, 1e-6, 2, 0)
        q1 = R.conv1d_decode(p[:, :6144].contiguous(), cr, w)
        oo = R.gdn_decode(q1, p[:, 8192:8208].contiguous(), p[:, 8208:].contiguous(), A, dt, Sr)
        ys.append(y), yr.append(R.gated_rmsnorm(oo.reshape(-1, D), p[:, 6144:8192].reshape(-1, D), nw, 1e-6).view(B, 2048))
    check("decode layer, int8 state: vs reference", torch.stack(ys).float(), torch.stack(yr).float(), 2e-2)
