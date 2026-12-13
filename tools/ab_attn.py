#!/usr/bin/env python3
"""A/B in one process: whole-model prefill with PyTorch's attention, the chunked one used before, and attn_fa,
interleaved so that clock changes hit both alike. Run from the project root on a GPU."""
import random
import statistics
import sys

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_backbone as BB
from chunked_attention import causal_attention

path = model_path()
bb = A.make(sub, load_weights(path), load_dims(path))


def ms(fn):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


def with_attn(attn):
    """Backbone._attn_prefill with another attention(q, kc, vc, T, scale)."""
    def f(self, i, L, n, st, T, b0):
        B = n.shape[0]
        if i in st.k:
            kc, vc = st.k[i][b0:b0 + B], st.v[i][b0:b0 + B]
        else:
            kc, vc = (torch.empty(B, self.kv, T, self.hd, dtype=self.mm, device=n.device) for _ in range(2))
        p, q = self._attn_qkv(L, n, kc, vc, T, None)
        return self._attn_out(L, p, attn(q, kc, vc, T, self.hd ** -0.5), T)
    return f


def sdpa(q, kc, vc, T, scale):
    k, v = (x[:, :, None, :T].expand(-1, -1, q.shape[1] // x.shape[1], -1, -1).reshape(q.shape) for x in (kc, vc))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


V = {"PyTorch": with_attn(sdpa), "chunked": with_attn(causal_attention), "attn_fa": BB.Backbone._attn_prefill}
print(torch.cuda.get_device_name(0), flush=True)
for B, T in ((1, 4096), (8, 512), (1, 2048), (2, 2048), (1, 1024), (4, 1024)):
    x = torch.randint(1000, 150000, (B, T), device="cuda")
    r, y = {n: [] for n in V}, {}
    for rep in range(32):
        for n in random.sample(list(V), len(V)):         # random order, so no variant always follows the same one
            BB.Backbone._attn_prefill = V[n]
            o = {}
            t = ms(lambda: o.update(o=bb.prefill(x, T)))
            y[n] = o["o"].float()
            if rep >= 2:
                r[n].append(t)
    ref = y["PyTorch"]
    print(f"   prefill {B}x{T}: " + " | ".join(f"{n} {statistics.median(v):.1f} ms" for n, v in r.items()), flush=True)
    for n in ("PyTorch", "chunked"):
        q = statistics.quantiles([a / b for a, b in zip(r[n], r["attn_fa"])], n=4)
        print(f"      attn_fa against {n}: {q[1]:.4f}x (middle half {q[0]:.4f}-{q[2]:.4f})", flush=True)
    for n in ("chunked", "attn_fa"):
        top = ref.topk(2, -1).values
        same = (y[n].argmax(-1) == ref.argmax(-1)).flatten()
        gap = (top[..., 0] - top[..., 1]).flatten()
        print(f"      {n}: largest logit difference {(y[n] - ref).abs().max():.3f}, next token same {int(same.sum())}/{same.numel()}"
              f", top-2 gap where it differs {[round(g, 3) for g in gap[~same].tolist()]}", flush=True)
print("ABDONE")
