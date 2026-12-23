#!/usr/bin/env python3
"""Do weights that switch fewer bits make prefill faster on the power-capped L4? Nothing in my_submission/ changes.
    python tools/probe_power.py
1. The two MLP matmuls of a real layer with real inputs, cuBLAS bf16, in the slices of the submission. Only the values differ:
   every variant is copied into the same buffers. Each one runs under constant load right after the unchanged weights.
     p bits: weights rounded to p significant bits (bf16 has 8). Reordered: MLP neurons or hidden dimensions permuted, which
     keeps the result of the model. Random order and Gaussian weights are controls.
2. The whole prefill 1 x 4096 with every matmul weight rounded.
3. What that rounding costs: last-token logits of 3,072 WikiText windows against the base model (tie-aware top-1, KL).
Kill rule, fixed before the run: less than 3% on the MLP matmul at 5 bits."""
import statistics
import subprocess
import sys
import threading
import time

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
BF = torch.bfloat16
sub = load_submission("my_submission")
import gdn_backbone as BB
import gdn_lib as G

BB.GPTQ = False                                  # decode weights are not used here
path = model_path()
dims, W = load_dims(path), load_weights(path)
bb, base = A.make(sub, W, dims), SlotBackbone(W, dims, baseline_slots())
text = torch.as_tensor(A.long_tokens(None, 420000), device="cuda").long()
S = BB.MLP_SLICE


def bits(w, p):
    m, e = torch.frexp(w.float())
    return torch.ldexp((m * 2 ** p).round() / 2 ** p, e).to(w.dtype)


# ---------------------------------------------------------------- clock and power, sampled all the time
rows = []
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw.instant,temperature.gpu", "--format=csv,noheader,nounits",
                        "-lms", "100"], stdout=subprocess.PIPE, text=True)
threading.Thread(target=lambda: [rows.append((time.time(), l)) for l in smi.stdout], daemon=True).start()


def load(fn, seconds, warm=0.7):
    """mean ms of fn, run back to back, and the clock and power meanwhile"""
    t0 = time.time()
    while time.time() - t0 < warm:
        fn(); torch.cuda.synchronize()
    t0, k = time.time(), 0
    while time.time() - t0 < seconds:
        fn(); torch.cuda.synchronize(); k += 1
    t1 = time.time()
    v = [l.split(", ") for t, l in list(rows) if t0 < t < t1]
    mean = lambda i: statistics.mean(float(x[i]) for x in v) if v else float("nan")
    return 1e3 * (t1 - t0) / k, mean(0), mean(1), mean(2)


def compare(title, variants, put, fn, seconds, rounds=2):
    """variants {name: values}; put(values) copies them in. The first one is the reference, run before every other one."""
    names = list(variants)
    ref, res = names[0], {n: [] for n in names}
    for r in range(rounds):
        for n in (names[1:] if r % 2 == 0 else names[:0:-1]):
            put(variants[ref]); a = load(fn, seconds)
            put(variants[n]); b = load(fn, seconds)
            res[ref].append((1.0,) + a); res[n].append((a[0] / b[0],) + b)
    put(variants[ref])
    print(f"== {title}", flush=True)
    for n in names:
        c = list(zip(*res[n]))
        print(f"   {n:<46} {statistics.mean(c[1]):8.3f} ms  {statistics.mean(c[0]):.3f}x ({min(c[0]):.3f} to {max(c[0]):.3f}) | "
              f"{statistics.mean(c[2]):5.0f} MHz {statistics.mean(c[3]):5.1f} W {statistics.mean(c[4]):.0f} C", flush=True)


# ---------------------------------------------------------------- 1. single matmuls
CLS, grab = type(bb), {}
orig = CLS._mlp_rows


def spy(self, L, n):
    if L is self.layers[11]:
        grab["x"] = n.view(-1, 1024).clone()
    return orig(self, L, n)


CLS._mlp_rows = spy
bb.prefill(text[:4096].view(1, 4096), 4096)
CLS._mlp_rows = orig
x, w, d = grab["x"], bb.layers[11]["mlp"].clone(), bb.layers[11]["down"].clone()     # [4096, 1024], [1024, 7168], [3584, 1024]
R = 4096 // S * S
x = x[:R]
u = torch.empty(R, 3584, dtype=BF, device="cuda")
g_all = (x @ w).contiguous()
G.swiglu(g_all.data_ptr(), u.data_ptr(), R, 0)
rnd = torch.Generator(device="cuda").manual_seed(0)


def greedy(v):
    """order of the rows of v (signs) in which each row is close to the one before it"""
    s, left = torch.sign(v.float()), torch.ones(v.shape[0], dtype=torch.bool, device=v.device)
    sim, i, out = s @ s.t(), 0, []
    for _ in range(v.shape[0]):
        out.append(i); left[i] = False
        i = int(sim[i].masked_fill(~left, -1e9).argmax())
    return torch.tensor(out, device=v.device)


def first_pc(v):
    v = v.float()
    return (v @ torch.linalg.eigh(v.t() @ v)[1][:, -1]).argsort()


nets = {"sorted by first principal direction": first_pc(torch.cat([w.t()[:3584], w.t()[3584:], d], 1)),
        "greedy by equal signs": greedy(torch.cat([w.t()[:3584], w.t()[3584:], d], 1)),
        "random (control)": torch.randperm(3584, device="cuda", generator=rnd)}
hid = x.float().abs().mean(0).argsort()


def variants(x, w, neuron, hidden):
    V = {"real weights and inputs": (x, w)}
    V.update({f"weights {p} bits": (x, bits(w, p)) for p in (7, 6, 5, 4, 3)})
    V.update({"weights 5 bits, inputs 5 bits": (bits(x, 5), bits(w, 5)), "inputs 5 bits": (bits(x, 5), w)})
    V.update({f"neurons {k}": neuron(p) for k, p in nets.items()})
    V["hidden dimensions sorted by input size"] = hidden(hid)
    V["Gaussian weights, same size (control)"] = (x, (torch.randn(w.shape, device="cuda", generator=rnd) * w.float().std()).to(BF))
    V["weights zero"] = (x, torch.zeros_like(w))
    V["weights and inputs zero"] = (torch.zeros_like(x), torch.zeros_like(w))
    return V


def bench(name, x, w, V):
    a, b = x.clone(), w.clone()
    y = torch.empty(S, w.shape[1], dtype=BF, device="cuda")

    def put(v):
        a.copy_(v[0]); b.copy_(v[1])

    def fn():
        for _ in range(6):
            for i in range(0, R, S):
                torch.matmul(a[i:i + S], b, out=y)
    compare(f"{name}, 6 x {R} rows in slices of {S}", V, put, fn, 1.3)


bench("MLP in, 1024 > 7168", x, w, variants(x, w, lambda p: (x, w[:, torch.cat([p, p + 3584])]), lambda p: (x[:, p], w[p])))
bench("MLP out, 3584 > 1024", u, d, variants(u, d, lambda p: (u[:, p], d[p]), lambda p: (u, d[:, p])))

# ---------------------------------------------------------------- 2. the whole prefill
where = [(L, k) for L in bb.layers for k in ("proj", "mlp", "down", "out", "proj_kv") if k in L]
orig_w = [L[k].clone() for L, k in where]


def put_all(p):
    for (L, k), o in zip(where, orig_w):
        L[k].copy_(o if p is None else bits(o, p))


ids = text[:4096].view(1, 4096)
compare("prefill 1 x 4096, all matmul weights rounded", {"now": None, "6 bits": 6, "5 bits": 5, "4 bits": 4}, put_all,
        lambda: bb.prefill(ids, 4096), 3.0, rounds=3)

# ---------------------------------------------------------------- 3. accuracy
wins = text[4096:4096 + 48 * 64 * 128].view(48, 64, 128)
kl, hit = {}, {}
for t in wins:
    b = base.prefill(t, 128)
    b = b.view(64, -1).float()
    lb, top = b.log_softmax(-1), b.amax(-1)
    for p in (None, 7, 6, 5, 4):
        put_all(p)
        o = bb.prefill(t, 128).view(64, -1).float()
        kl.setdefault(p, []).append((lb.exp() * (lb - o.log_softmax(-1))).sum(-1))
        hit.setdefault(p, []).append(b.gather(1, o.argmax(-1, keepdim=True))[:, 0] == top)
print("== accuracy of plain rounding (no GPTQ), 3,072 last-token positions against the base model")
for p in kl:
    h = torch.cat(hit[p])
    print(f"   {'now' if p is None else f'{p} bits':<8} top-1 {h.float().mean().item():.2%} ({int((~h).sum())} differ) | KL {torch.cat(kl[p]).mean().item():.2e}")
smi.terminate()
print("done")
