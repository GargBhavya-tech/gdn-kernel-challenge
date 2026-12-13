#!/usr/bin/env python3
"""causal_attention (chunked_attention.py, replaced by attn_fa) against PyTorch's scaled_dot_product_attention in fp16: time per layer and error
against an fp32 reference, at the model's attention shape (8 heads, 2 key heads, head size 256). Run from the project
root on a GPU."""
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch
import torch.nn.functional as F

from gdnbench import load_submission

load_submission("my_submission")
from chunked_attention import causal_attention


def ms(fn, n=10):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)
    for _ in range(3):
        one()
    return statistics.median(one() for _ in range(n))


def sdpa(q, kc, vc, T):
    B = q.shape[0]
    k, v = (x[:, :, None, :T].expand(-1, -1, 4, -1, -1).reshape(B, 8, T, 256) for x in (kc, vc))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=256 ** -0.5)


print(torch.cuda.get_device_name(0), flush=True)
for B, T in ((1, 4096), (8, 512), (1, 1000), (2, 2048), (16, 4096), (64, 33), (3, 37)):
    g = torch.Generator(device="cuda").manual_seed(T)
    # q and k are RMS-normalised per head in the model, so unit-scale entries
    q = torch.randn(B, 8, T, 256, device="cuda", generator=g).half()
    kc = torch.randn(B, 2, T, 256, device="cuda", generator=g).half()
    vc = torch.randn(B, 2, T, 256, device="cuda", generator=g).half()
    ref = sdpa(q.float()[:, :, :min(T, 1024)], kc.float(), vc.float(), min(T, 1024)) if B * T <= 16384 else None
    a, b = ms(lambda: sdpa(q, kc, vc, T)), ms(lambda: causal_attention(q, kc, vc, T, 256 ** -0.5))
    err = ""
    if ref is not None:
        t = min(T, 1024)
        for nm, o in (("sdpa", sdpa(q, kc, vc, T)), ("ours", causal_attention(q, kc, vc, T, 256 ** -0.5))):
            err += f" {nm} err {((o[:, :, :t].float() - ref).norm() / ref.norm()).item():.1e}"
    torch.cuda.reset_peak_memory_stats()
    causal_attention(q, kc, vc, T, 256 ** -0.5)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    print(f"   B={B} T={T}: sdpa {a:.3f} ms | ours {b:.3f} ms ({a / b:.2f}x) | peak {peak:.0f} MiB{err}", flush=True)
print("ATTNDONE")
