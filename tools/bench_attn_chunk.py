#!/usr/bin/env python3
"""causal_attention against SDPA for several chunk sizes (ATTN_CHUNK_ELEMS), fp16, model attention shape. GPU."""
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch
import torch.nn.functional as F

from gdnbench import load_submission

load_submission("my_submission")
import chunked_attention as BB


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
for B, T in ((1, 4096), (1, 2048), (2, 2048), (8, 512), (1, 16384)):
    q = torch.randn(B, 8, T, 256, device="cuda").half()
    kc, vc = torch.randn(B, 2, T, 256, device="cuda").half(), torch.randn(B, 2, T, 256, device="cuda").half()
    row = [f"sdpa {ms(lambda: sdpa(q, kc, vc, T)):.3f}"]
    for lg in (20, 21, 22, 23, 24, 26):
        BB.ATTN_CHUNK_ELEMS = 1 << lg
        C = max(64, min(T, (1 << lg) // (B * 8 * T)) // 64 * 64)
        row.append(f"C={C} {ms(lambda: BB.causal_attention(q, kc, vc, T, 256 ** -0.5)):.3f}")
    print(f"   B={B} T={T}: " + " | ".join(row), flush=True)
print("CHUNKDONE")
