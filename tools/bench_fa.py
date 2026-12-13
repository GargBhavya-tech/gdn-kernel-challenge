#!/usr/bin/env python3
"""attn_fa (gdn_kernels.cu) against PyTorch's attention and the chunked one used before, fp16 on a GPU: error against fp32
and time per layer. Run from the project root."""
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch
import torch.nn.functional as F

from gdnbench import load_submission

torch.set_grad_enabled(False)
load_submission("my_submission")
import gdn_lib as G
from chunked_attention import causal_attention


def ours(q, k, v, T):
    o = torch.empty_like(q)
    G.attn_fa(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), q.shape[0], T, k.shape[2])
    return o


def sdpa(q, k, v, T):
    k, v = (x[:, :, None].expand(-1, -1, 4, -1, -1).reshape(q.shape) for x in (k, v))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1 / 16)


def ms(f):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    f()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


fs = {"PyTorch": sdpa, "chunked": lambda q, k, v, T: causal_attention(q, k, v, T, 1 / 16), "attn_fa": ours}
print(torch.cuda.get_device_name(0), flush=True)
for B, T in ((1, 64), (1, 256), (1, 1024), (8, 512), (1, 2048), (2, 2048), (1, 4096), (1, 4001), (4, 4096)):
    q, k, v = (torch.randn(B, h, T, 256, device="cuda").half() for h in (8, 2, 2))
    ref = sdpa(q.float(), k.float(), v.float(), T) if T * B <= 4096 else None
    t = {n: [] for n in fs}
    for r in range(12):
        for n, f in fs.items():
            t[n].append(ms(lambda: f(q, k, v, T)))
    print(f"   {B}x{T}: " + " | ".join(f"{n} {statistics.median(t[n][2:]):.3f} ms" + ("" if ref is None else
          f" err {(f(q, k, v, T).float() - ref).norm() / ref.norm():.1e}") for n, f in fs.items()), flush=True)
print("FADONE")
