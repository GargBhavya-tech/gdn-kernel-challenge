"""Emulator test of attn_kv (keys and values only, last layer of a prefill): must equal attn_qkv bit for bit."""
import sys

sys.path[:0] = [".", "experiments"]
import torch

from test_emu import BF, FP, _F, _I, _P, bind, emu

K8 = "my_submission/gdn_kernels.cu"
lib = emu.build(K8)
full, kv = bind(lib, "attn_qkv", _P * 9 + _I * 3 + _F + _I), bind(lib, "attn_kv", _P * 6 + _I * 3 + _F + _I)
torch.manual_seed(0)
cos, sin = torch.randn(256, 64).to(BF), torch.randn(256, 64).to(BF)
wq, wk = torch.randn(256).to(BF), torch.randn(256).to(BF)
for B, T, cap, fmt in ((1, 1, 1, 0), (2, 37, 64, 0), (3, 64, 64, 1), (1, 130, 192, 0)):
    mm = FP if fmt else BF
    p = torch.randn(B * T, 5120).to(BF).to(mm)
    q = torch.empty(B, 8, T, 256, dtype=mm)
    a, b = [[torch.zeros(B, 2, cap, 256, dtype=mm) for _ in range(2)] for _ in range(2)]
    full(p, wq, wk, cos, sin, 0, q, a[0], a[1], T, cap, B * T, 1e-6, fmt)
    kv(p[:, 4096:].contiguous(), wk, cos, sin, b[0], b[1], T, cap, B * T, 1e-6, fmt)
    ok = all(torch.equal(x, y) for x, y in zip(a, b)) and a[0].abs().sum() > 0
    print(f"attn_kv B={B} T={T} cap={cap} fmt={fmt}: {'ok' if ok else 'FAIL'}")
    assert ok
print("ALL OK")
