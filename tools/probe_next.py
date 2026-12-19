#!/usr/bin/env python3
"""Cheap probes for the next speed ideas, on the GPU, before any kernel is written.
    python tools/probe_next.py power      # clock and power draw while our prefill and cuBLAS run: is the 72 W cap the limit?
    python tools/probe_next.py strassen   # one level of Strassen-Winograd around cuBLAS: ceiling, real time, error
    python tools/probe_next.py fp8        # which layers and matrices could run prefill in FP8 (simulated, every position)"""
import statistics
import subprocess
import sys
import threading
import time

sys.path[:0] = [".", "tools", "my_submission"]
import torch
import torch.nn.functional as F

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
BF, E4 = torch.bfloat16, torch.float8_e4m3fn
sub = load_submission("my_submission")
import gdn_backbone as BB
import gdn_lib as G

path = model_path()
dims, W = load_dims(path), load_weights(path)
bb = A.make(sub, W, dims)
del W
CLS = type(bb)


def gpu_ms(fn, n=9):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        return s.elapsed_time(e)
    one(); one()
    return statistics.median(one() for _ in range(n))


def power():
    q = "clocks.sm,power.draw.instant,temperature.gpu,clocks_event_reasons.sw_power_cap"
    print("   limits:", subprocess.run(["nvidia-smi", "--query-gpu=power.limit,clocks.max.sm,clocks.mem", "--format=csv"], capture_output=True, text=True).stdout.replace("\n", " | "))

    def watch(name, fn, seconds=4.0):
        p = subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
        rows = []
        th = threading.Thread(target=lambda: [rows.append((time.time(), l)) for l in p.stdout], daemon=True)
        th.start()
        t0, k = time.time(), 0
        while time.time() - t0 < seconds:
            fn(); torch.cuda.synchronize(); k += 1
        t1 = time.time()
        p.terminate(); th.join(2)
        v = [l.split(", ") for t, l in rows if t0 + 1 < t < t1]
        num = lambda i: statistics.mean(float(x[i]) for x in v)
        print(f"   {name:<44} {1e3 * (t1 - t0) / k:8.2f} ms | clock {num(0):5.0f} MHz | {num(1):5.1f} W | {num(2):.0f} C | power cap active "
              f"{sum('Active' == x[3].strip() for x in v) / len(v):.0%}", flush=True)
        time.sleep(1)
    ids = torch.randint(1000, 150000, (8, 4096), device="cuda")
    watch("prefill 1x4096", lambda: bb.prefill(ids[:1], 4096))
    watch("prefill 8x4096", lambda: bb.prefill(ids, 4096))
    x, w = torch.randn(4096, 1024, device="cuda").to(BF), bb.layers[0]["mlp"]
    y = torch.empty(4096, 7168, dtype=BF, device="cuda")
    for name, a, b in (("matmul 4096x1024x7168, real weights", x, w), ("the same, all zeros", torch.zeros_like(x), torch.zeros_like(w))):
        watch(name, lambda: [torch.matmul(a, b, out=y) for _ in range(20)])
    k = 1024
    watch("the same in slices of 1024 rows", lambda: [torch.matmul(x[i:i + k], w, out=y[:k]) for _ in range(20) for i in range(0, 4096, k)])


def strassen():
    """Winograd's form with 7 products. The weight sums are computed once; they cost 1.75x the memory of the matrix."""
    def prep(w):                                                  # w [I, O]
        i, o = w.shape[0] // 2, w.shape[1] // 2
        w = w.float()
        b11, b12, b21, b22 = w[:i, :o], w[:i, o:], w[i:, :o], w[i:, o:]
        t1 = b12 - b11; t2 = b22 - t1; t3 = b22 - b12; t4 = t2 - b21
        return [z.to(BF).contiguous() for z in (b11, b21, b22, t1, t2, t3, t4)]

    def left(x):
        r, i = x.shape[0] // 2, x.shape[1] // 2
        a11, a12, a21, a22 = x[:r, :i], x[:r, i:], x[r:, :i], x[r:, i:]
        s1 = a21 + a22; s2 = s1 - a11; s3 = a11 - a21; s4 = a12 - s2
        return a11, a12, s4, s1, s2, s3, a22

    def products(l, w):                                           # p1 .. p7
        return [l[0] @ w[0], l[1] @ w[1], l[2] @ w[2], l[6] @ w[6], l[3] @ w[3], l[4] @ w[4], l[5] @ w[5]]

    def join(p):
        u2 = p[0] + p[5]; u3 = u2 + p[6]; u4 = u2 + p[4]
        return torch.cat([torch.cat([p[0] + p[1], u4 + p[2]], 1), torch.cat([u3 - p[3], u3 + p[4]], 1)], 0)
    tok = torch.as_tensor(A.long_tokens(None, 300000)[:8192], device="cuda").long().view(2, 4096)
    grab, orig = {}, CLS._mlp_rows
    def spy(self, L, n):
        grab.setdefault("mlp", (n.view(-1, 1024).clone(), L["mlp"]))
        u = torch.empty(n.numel() // 1024, 3584, dtype=self.mm, device=n.device)
        G.swiglu((n.view(-1, 1024) @ L["mlp"]).data_ptr(), u.data_ptr(), u.shape[0], self.fmt)
        grab.setdefault("down", (u, L["down"]))
        return orig(self, L, n)
    CLS._mlp_rows = spy
    bb.prefill(tok, 4096)
    CLS._mlp_rows = orig
    x0 = grab["mlp"][0]
    grab["qkv"] = (x0, bb.layers[0]["proj"][:, :6144].contiguous())
    for name, (x, w) in grab.items():
        tw = prep(w)
        for R in (8192, 4096, 2048, 1024):
            a = x[:R]
            ref = a.float() @ w.float()
            err = lambda y: ((y.float() - ref).norm() / ref.norm()).item()
            worst = lambda y: ((y.float() - ref).norm(dim=1) / ref.norm(dim=1)).max().item()
            l = [z.contiguous() for z in left(a)]
            t = gpu_ms(lambda: a @ w), gpu_ms(lambda: products(l, tw)), gpu_ms(lambda: join(products(left(a), tw)))
            s, pl = join(products(left(a), tw)), a @ w
            print(f"   {name:<5} {R}x{w.shape[0]}x{w.shape[1]}: cuBLAS {t[0]:.3f} ms | 7 products alone {t[1]:.3f} ({t[0] / t[1]:.3f}x) | with the sums "
                  f"{t[2]:.3f} ({t[0] / t[2]:.3f}x) | error {err(s):.1e}, cuBLAS {err(pl):.1e} | worst row {worst(s):.1e}, {worst(pl):.1e}", flush=True)


def fp8():
    def q(x):
        s = x.abs().amax(-1, keepdim=True).clamp(min=1e-20) / 240
        return (x / s).to(E4).to(x.dtype) * s
    bb.layers[-1].pop("proj_kv", None)                            # every position of the last layer is needed here
    tok = torch.as_tensor(A.long_tokens(None, 300000)[:16 * 1024], device="cuda").view(16, 1024).long()
    E, LIN = bb.embed.float(), CLS._linear
    where = {L[k].data_ptr(): (i, k) for i, L in enumerate(bb.layers) for k in ("proj", "mlp", "down", "out")}
    cache, rule, peel = {}, (lambda i, k: False), 0

    def mm(x, w, key):
        oi = w.shape[1] == x.shape[-1]
        if not rule(*key):
            return F.linear(x, w) if oi else x @ w
        if key not in cache:
            z = q((w if oi else w.t()).float())
            cache[key] = z if oi else z.t()
        y = q(x.float())
        if peel:
            y.view(-1, T, y.shape[-1])[:, :peel] = x.float().view(-1, T, y.shape[-1])[:, :peel]
        return (y @ (cache[key].t() if oi else cache[key])).to(BF)
    T = 1024

    def mlp(self, L, n):
        i = where[L["mlp"].data_ptr()][0]
        x = n.view(-1, 1024)
        g = mm(x, L["mlp"], (i, "mlp"))
        u = torch.empty(x.shape[0], 3584, dtype=BF, device=x.device)
        G.swiglu(g.data_ptr(), u.data_ptr(), x.shape[0], 0)
        return mm(u, L["down"], (i, "down")).view(n.shape).contiguous()

    def conv(self, i, L, x, st, B, T_, b0):
        p = mm(x, L["proj"][:, :6144], (i, "proj")).contiguous()
        y = torch.empty(B * T_, 6144, dtype=BF, device=x.device)
        G.conv1d_prefill(p.data_ptr(), L["conv_w"].data_ptr(), y.data_ptr(), st.conv[i][b0:].data_ptr(), B, T_, 1536, 0, 0)
        return y

    def lin(self, x, w):
        return mm(x, w, where[w.data_ptr()]).contiguous() if w.data_ptr() in where else LIN(self, x, w)
    CLS._mlp_rows, CLS._conv_rows, CLS._linear = mlp, conv, lin
    keep, AN = {}, CLS._add_norm
    def spy(self, h, x, w):
        keep["n"] = AN(self, h, x, w)
        return keep["n"]
    CLS._add_norm = spy

    def hidden():
        out = []
        for row in tok:
            bb.prefill(row[None], T)
            out.append(keep["n"][0].clone())
        assert out[0].shape[0] == T, out[0].shape
        return out
    ref = hidden()

    def run(name, r, p=0):
        nonlocal rule, peel
        rule, peel = r, p
        bad = kl = 0
        for h, r0 in zip(hidden(), ref):
            a, b = (r0.float() @ E).log_softmax(-1), (h.float() @ E).log_softmax(-1)
            bad += (a.argmax(-1) != b.argmax(-1)).sum().item()
            kl += (a.exp() * (a - b)).sum(-1).sum().item()
        print(f"   FP8 {name:<40} strict top-1 {1 - bad / tok.numel():.4f}  KL {kl / tok.numel():.2e}", flush=True)
    run("nowhere (check: must be 1 and 0)", lambda i, k: False)
    run("everywhere", lambda i, k: True)
    run("everywhere, first token bf16", lambda i, k: True, 1)
    for a in range(0, 24, 4):
        run(f"only layers {a}-{a + 3}", lambda i, k, a=a: a <= i < a + 4)
    run("all but layers 0-3", lambda i, k: i > 3)
    run("all but layers 0-3 and 20-23", lambda i, k: 3 < i < 20)
    for kk in ("proj", "mlp", "down", "out"):
        run(f"only {kk}", lambda i, k, kk=kk: k == kk)
    run("only mlp, layers 4-23", lambda i, k: k == "mlp" and i > 3)


for w in sys.argv[1:]:
    print("==", w, torch.cuda.get_device_name(0), flush=True)
    {"power": power, "strassen": strassen, "fp8": fp8}[w]()
print("NEXTDONE")
