#!/usr/bin/env python3
"""Is a two-step LM head (int4 scan, int8 for tokens near the best) worth it at batch 64? On a GPU, from the project root.
1. Time of the int4 scan (experiments/head4b.cu) against the int8 head of the submission.
2. How many logits lie within a margin of the best, per step of 64 sequences, and what the int8 pass would read.
3. KL and top-1 of every choice against the unquantized fp16 head, on the same hidden states.
Kill rule, fixed before the run: scan + 32 MB of logits read again + candidates must save at least 3% of a batch-64 step (0.33 ms)."""
import json
import os
import statistics
import sys
import tempfile
from ctypes import c_int, c_void_p

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.cuda import load_cuda
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_lib as G

path = model_path()
bb = A.make(sub, load_weights(path), load_dims(path))
tmp = tempfile.mkdtemp()
open(f"{tmp}/h.cu", "w").write(open("my_submission/gdn_kernels.cu", encoding="utf8").read() + open("experiments/head4b.cu", encoding="utf8").read())
scan = load_cuda([f"{tmp}/h.cu"], name="h", build_dir=tmp).head4b_scan_launch
scan.restype, scan.argtypes = c_int, [c_void_p] * 5 + [c_int] * 3 + [c_void_p]
q4, s4 = bb.head4
V, best = bb.embed.shape[1], torch.zeros(64, dtype=torch.int32, device="cuda")


def int4(x):
    y = torch.empty(x.shape[0], V, dtype=torch.float16, device="cuda")
    assert scan(q4.data_ptr(), s4.data_ptr(), x.data_ptr(), y.data_ptr(), best.data_ptr(), 1024, V, x.shape[0], None) == 0
    return y


# ---------------------------------------------------------------- hidden states of real decode steps
wiki = torch.as_tensor(A.long_tokens(None, 60000), device="cuda").long()
ev = torch.tensor(json.load(open("data/eval_tokens.json"))["token_ids"], device="cuda")
g = torch.Generator(device="cuda").manual_seed(1)
T, D = 256, 16
sets = {"WikiText": wiki[:64 * (T + D)].view(64, -1), "evaluation text": torch.stack([ev[i * 12:i * 12 + T + D] for i in range(64)]),
        "random tokens": torch.randint(0, 248000, (64, T + D), device="cuda", generator=g)}
hid, head = {}, type(bb)._head
for name, ids in sets.items():
    keep = []
    bb._head = lambda x: (keep.append(x.clone()), head(bb, x))[1]
    bb.prefill(ids[:, :T], T + D)
    keep.clear()
    for t in range(D):
        bb.st.ids.copy_(ids[:, T + t])
        bb._decode_step(bb.st)
    hid[name] = torch.stack(keep)
    del bb._head

# ---------------------------------------------------------------- 1. time, the real step's other work replaced by nothing
x = hid["WikiText"][0]


def ms(fn, n=40):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record(); e.synchronize()
    return s.elapsed_time(e) / n


y = int4(x)
print("== time under constant load, ms")
for B in (64, 32, 16):
    a = [(ms(lambda: bb._linear(x[:B], bb.embed)), ms(lambda: int4(x[:B])), ms(lambda: y.amax())) for _ in range(9)][1:]
    m = [statistics.median(c) for c in zip(*a)]
    print(f"   B={B}: int8 head {m[0]:.3f} | int4 scan {m[1]:.3f} | reading the 32 MB of logits (amax) {m[2]:.3f}", flush=True)
T8 = {}

# ---------------------------------------------------------------- 2. and 3.
for name, H in hid.items():
    cnt, res = {}, {}
    for h in H:
        ref = (h @ bb.embed).float()
        lp = ref.log_softmax(-1)
        y4, y8 = int4(h).float(), bb._linear(h, bb.embed).float()
        gap = y4.amax(-1, keepdim=True) - y4
        opts = {"int8 (now)": y8, "int4 alone": y4}
        order = gap.argsort(-1).argsort(-1)
        for m in (4, 6, 8, 10):
            c = gap <= m
            cnt.setdefault(m, []).append(torch.stack([c.sum(-1).float(), c.any(0).sum().float().expand(64)]))
            opts[f"margin {m}"] = torch.where(c, y8, y4)
        for k in (64, 256, 1024):
            opts[f"margin 8, at most {k}"] = torch.where((gap <= 8) & (order < k), y8, y4)
        for n, o in opts.items():
            kl = (lp.exp() * (lp - o.log_softmax(-1))).sum(-1)
            hit = ref.gather(1, o.argmax(-1, keepdim=True))[:, 0] == ref.amax(-1)
            res.setdefault(n, []).append(torch.stack([kl, hit.float()]))
    print(f"== {name}: {len(H)} steps of 64")
    for m, c in cnt.items():
        c = torch.stack(c)
        n = c[:, 0]
        print(f"   within {m:>2}: per sequence median {n.median().item():.0f}, mean {n.mean().item():.0f}, max {n.max().item():.0f} | per step "
              f"{n.sum(-1).mean().item():.0f} logits, {c[:, 1, 0].mean().item():.0f} different tokens | row copy {n.sum(-1).mean().item() * 1152 / 1e6:.0f} MB")
    for n, r in res.items():
        r = torch.cat(r, 1)
        print(f"   {n:<24} KL {r[0].mean().item():.2e}  top-1 {r[1].mean().item():.4f}")

# ---------------------------------------------------------------- the one-token head of a batch-1 prefill
x1 = x[:1]
a = [(ms(lambda: x1 @ bb.embed, 20), ms(lambda: head(bb, x1), 20)) for _ in range(9)][1:]
print("== batch 1, last token of a prefill: cuBLAS fp16 {:.3f} ms, head4 {:.3f} ms".format(*(statistics.median(c) for c in zip(*a))))
