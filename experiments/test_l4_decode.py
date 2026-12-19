"""Emulator tests of the int8 key/value cache, the int4/int8 LM head and the convolution on slices."""
import sys
sys.path[:0] = [".", "experiments"]
import torch
from test_emu import BF, FP, _F, _I, _P, bind, check, emu
src = open("my_submission/gdn_backbone.py", encoding="utf8").read()
ns = {"torch": torch, "BF16": BF}
exec(src[src.index("def _quantize(w)"):src.index("class _State")], ns)
lib = emu.build("my_submission/gdn_kernels.cu")
torch.manual_seed(0)
P, I, F = _P, _I, _F
conv = bind(lib, "conv1d_prefill", P * 4 + I * 5)
qkv, qkv8 = bind(lib, "attn_qkv", P * 9 + I * 3 + F + I), bind(lib, "attn_qkv8", P * 11 + I * 2 + F + I)
pack = bind(lib, "kv8_pack", P * 3 + I * 4)
score, value = bind(lib, "attn8_score", P * 5 + I * 3), bind(lib, "attn8_value", P * 6 + I * 3)
head = bind(lib, "head4", P * 7 + I * 2 + F)


def same(name, a, b):
    print(f"[{'ok' if torch.equal(a, b) else 'FAIL'}] {name}", flush=True)
    assert torch.equal(a, b), name


# a sequence cut into pieces gives the same convolution and state, bit for bit
w, x = torch.randn(6144, 4).to(BF), torch.randn(1, 200, 6144).to(BF)
y, st = torch.empty_like(x), torch.empty(1, 6144, 4, dtype=BF)
conv(x, w, y, st, 1, 200, 1536, 0, 0)
for cuts in ((0, 64, 128, 200), (0, 100, 197, 200), (0, 5, 199, 200)):
    y2, st2 = torch.empty_like(x), torch.empty_like(st)
    for a, b in zip(cuts, cuts[1:]):
        buf = torch.cat([x[0, a - 3:a] if a else torch.full((3, 6144), 9.).to(BF), x[0, a:b]])
        out = torch.empty(b - a, 6144, dtype=BF)
        conv(buf[3:], w, out, st2, 1, b - a, 1536, int(a > 0), 0)
        y2[0, a:b] = out
    same(f"conv1d_prefill in pieces {cuts}", y2, y)
    same(f"   its state {cuts}", st2, st)

for B, T, cap, fmt in ((1, 1, 64, 0), (2, 37, 192, 0), (3, 130, 192, 1), (1, 300, 320, 0)):
    mm = FP if fmt else BF
    H = 2 * B
    k, v = (torch.randn(H, T, 256).to(BF).to(mm) for _ in range(2))
    kc, vc = (torch.full((H, cap, 256), 55, dtype=torch.int8) for _ in range(2))
    ks, vs = torch.full((H, cap), 1e9), torch.full((H, cap), 1e9)
    pack(k, kc, ks, H, T, cap, fmt); pack(v, vc, vs, H, T, cap, fmt)
    check(f"kv8_pack B={B} T={T} fmt {fmt}", kc[:, :T].float() * ks[:, :T, None], k.float(), 2e-2)
    same("   nothing written after T", kc[:, T:], torch.full_like(kc[:, T:], 55))
    # one decode step: the new token's vectors, then attention over 0..pos
    p, wq, wk = torch.randn(B, 5120).to(BF).to(mm), torch.randn(256).to(BF), torch.randn(256).to(BF)
    cos, sin, pos = torch.randn(512, 64).to(BF), torch.randn(512, 64).to(BF), torch.tensor([T])
    q, q2 = torch.empty(B, 8, 1, 256, dtype=mm), torch.empty(B, 8, 1, 256, dtype=mm)
    kr, vr = torch.zeros(H, cap, 256, dtype=mm), torch.zeros(H, cap, 256, dtype=mm)
    qkv(p, wq, wk, cos, sin, pos, q, kr, vr, 1, cap, B, 1e-6, fmt)
    qkv8(p, wq, wk, cos, sin, pos, q2, kc, vc, ks, vs, cap, B, 1e-6, fmt)
    same("   attn_qkv8 query", q2, q)
    check("   attn_qkv8 new key", kc[:, T].float() * ks[:, T, None], kr[:, T].float(), 2e-2)
    check("   attn_qkv8 new value", vc[:, T].float() * vs[:, T, None], vr[:, T].float(), 2e-2)
    kf, vf = kc[:, :T + 1].float() * ks[:, :T + 1, None], vc[:, :T + 1].float() * vs[:, :T + 1, None]
    s = torch.empty(H, 4, cap)
    score(q2, kc, ks, pos, s, H, cap, fmt)
    qf = q.float().view(H, 4, 256)
    check("   attn8_score", s[..., :T + 1], qf @ kf.transpose(1, 2) / 16, 1e-5)
    assert (s[..., T + 1:] == float("-inf")).all()
    pr = s.softmax(-1)
    out, part = torch.empty(B, 8, 1, 256, dtype=mm), torch.empty(H * -(-cap // 128) * 1024)
    value(pr, vc, vs, pos, part, out, H, cap, fmt)
    check("   attn8_value", out.float().view(H, 4, 256), pr[..., :T + 1] @ vf, 3e-3)

for O, margin in ((64, 0.), (2048, 1.), (2048, 1e9)):
    W, x = (torch.randn(O, 1024) * .05).half(), torch.randn(1, 1024).half()
    (q4, s4), (q8, s8) = ns["_quantize4"](W), ns["_quantize"](W)
    y, best = torch.empty(1, O, dtype=FP), torch.zeros(1, dtype=torch.int32)
    head(q4, s4, q8, s8, x, y, best, 1024, O, margin)
    b = q4.view(O // 32, 32, 32, 16).transpose(1, 2).reshape(O, 512).int()
    n4 = torch.stack([b & 15, b >> 4], -1).view(O, 1024)
    n4 = torch.where(n4 > 7, n4 - 16, n4).view(O, 16, 64).float() * s4.view(O // 32, 16, 32).transpose(1, 2).reshape(O, 16, 1).float()
    l4 = (n4.view(O, 1024) @ x.float().T).T
    n8 = q8.view(O // 32, 64, 32, 16).transpose(1, 2).reshape(O, 16, 64).float() * s8.view(O // 32, 16, 32).transpose(1, 2).reshape(O, 16, 1).float()
    l8 = (n8.view(O, 1024) @ x.float().T).T
    keep = l4.half().float() >= l4.max() - margin
    check(f"head4 O={O} margin {margin:g}: {int(keep.sum())} rescored", y.float(), torch.where(keep, l8, l4), 1e-3)
    print(f"   int4 weight error {((n4.view(O, 1024) - W.float()).norm() / W.float().norm()).item():.3f}")
print("ALL OK")
