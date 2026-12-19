#!/usr/bin/env python3
"""Timing for the head rechecks (decode) and the prefill settings under constant load.
    python tools/time_steps.py decode prefill
The L4 is power-limited, so a setting is run back to back for a while and its mean time counts. Settings take turns in every
round, and each is compared with the current one of the same round."""
import statistics
import sys
import time

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
sub = load_submission("my_submission")
import gdn_backbone as BB

path = model_path()
dims, W = load_dims(path), load_weights(path)
bb = A.make(sub, W, dims)
del W
CLS = type(bb)
text = torch.as_tensor(A.long_tokens(None, 300000), device="cuda").long()


def table(title, times):
    """times {name: [ms per round]}, the first name is the current setting."""
    base = next(iter(times.values()))
    print("   " + title, flush=True)
    for n, t in times.items():
        r = [a / b for a, b in zip(base, t)]
        print(f"      {n:<44} {statistics.median(t):9.3f} ms   {statistics.median(r):.4f}x of now  (rounds {min(r):.4f} to {max(r):.4f})", flush=True)


def decode():
    V = {"now": 8.0, "margin 12": 12.0, "margin 16": 16.0}
    for B, T in ((1, 4096),):
        ids = text[:B * (T + 32)].view(B, T + 32)
        names = list(V)
        times = {n: [] for n in names}
        for r in range(8):
            for n in names if r % 2 else names[::-1]:
                BB.HEAD_MARGIN = V[n]
                bb._drop_state()
                bb.prefill(ids[:, :T], T + 32)
                for i in range(32):                           # warm: clocks and caches
                    bb.decode(ids[:, T + i])
                best = []
                for _ in range(3):
                    bb.st.pos.fill_(T)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for i in range(32):
                        bb.decode(ids[:, T + i])
                    torch.cuda.synchronize()
                    best.append((time.perf_counter() - t0) / 32 * 1e3)
                if r:
                    times[n].append(statistics.median(best))
        table(f"decode step, batch {B}, context {T}", times)
    BB.HEAD_MARGIN = V["now"]
    bb._drop_state()


def prefill():
    tokens = BB.MAX_PREFILL_TOKENS
    BB.ZAB_SLICE = BB.OUT_SLICE = 1 << 30
    kinds = ("mlp", "down", "proj", "out")
    plain = [{k: L[k] for k in kinds} for L in bb.layers]
    turned = [{k: L[k].t().contiguous().t() for k in kinds} for L in bb.layers]     # the same matrix in the other memory order

    def use(v):
        BB.MLP_SLICE = v.get("mlp", 1024)
        BB.CONV_SLICE = BB.CONV_STEP = v.get("conv", 1024)        # CONV_LONG does not matter then
        BB.MAX_PREFILL_TOKENS = v.get("tokens", tokens)
        for L, p, t in zip(bb.layers, plain, turned):
            for k in kinds:
                L[k] = t[k] if k in v.get("turn", ()) else p[k]

    def measure(ids, V, rounds, seconds):
        times = {n: [] for n in V}
        for r in range(rounds):
            for n in V if r % 2 == 0 else list(V)[::-1]:
                use(V[n])
                bb.prefill(ids, ids.shape[1])
                torch.cuda.synchronize()
                t0 = t1 = time.perf_counter()
                k = 0
                while t1 - t0 < seconds:
                    bb.prefill(ids, ids.shape[1])
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    k += 1
                times[n].append((t1 - t0) / k * 1e3)
        return times
    for B, T in ((1, 4096), (8, 512), (8, 4096)):
        ids = text[:B * T].view(B, T)
        V = {"now": {}, **{f"mlp slices of {s}": dict(mlp=s) for s in (512, 2048, 4096)},
             **{f"conv slices of {s}": dict(conv=s) for s in (512, 2048)}, **{f"{k} in the other order": dict(turn=(k,)) for k in kinds}}
        if B * T > 4096:
            V |= {f"batch cut at {n} tokens": dict(tokens=n) for n in (4096, 8192, 16384)}
        measure(ids, {"now": {}}, 1, 4)                        # heat up
        times = measure(ids, V, 4, 1.5)
        table(f"prefill {B} x {T}", times)
        gain = {n: statistics.median(a / b for a, b in zip(times["now"], t)) for n, t in times.items()}
        both = {}
        for key in ("mlp", "conv", "tokens"):
            c = [(gain[n], V[n][key]) for n in V if key in V[n] and gain[n] > 1.003]
            if c:
                both[key] = max(c)[1]
        both["turn"] = tuple(V[n]["turn"][0] for n in V if "turn" in V[n] and gain[n] > 1.003)
        table(f"the winners together: {both}", measure(ids, {"now": {}, "together": both}, 5, 2))
    use({})


def slices():
    """Rows per call of every prefill matmul: (mlp, conv group, conv step, zab, out), against 1024 and whole for the last two."""
    W_ = 1 << 30
    V = {"old: 1024": (1024, 1024, 1024, W_, W_), "mlp 768": (768, 1024, 1024, W_, W_), "+ conv step 896": (768, 1024, 896, W_, W_),
         "+ conv 256": (768, 256, 256, W_, W_), "+ zab 768": (768, 1024, 896, 768, W_), "+ out 896": (768, 1024, 896, W_, 896),
         "all": (768, 1024, 896, 768, 896), "all, conv 256": (768, 256, 256, 768, 896)}
    for B, T in ((1, 4096), (8, 512), (8, 4096)):
        ids, times = text[:B * T].view(B, T), {n: [] for n in V}
        for r in range(-1, 6):
            for n in V if r % 2 == 0 else list(V)[::-1]:
                BB.MLP_SLICE, BB.CONV_SLICE, BB.CONV_STEP, BB.ZAB_SLICE, BB.OUT_SLICE = V[n]
                bb.prefill(ids, T)
                torch.cuda.synchronize()
                t0 = t1 = time.perf_counter()
                k = 0
                while t1 - t0 < (1.5 if r >= 0 else 0.5):
                    bb.prefill(ids, T)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    k += 1
                if r >= 0:
                    times[n].append((t1 - t0) / k * 1e3)
        table(f"prefill {B} x {T}", times)


def rows():
    """Every prefill matmul alone under constant load, by rows per call: ns per row (16384 real input rows in turn)."""
    L = bb.layers[0]
    ids, got = text[:4096].view(1, 4096), {}
    MLP, LIN = CLS._mlp_rows, CLS._linear

    def spy(self, L, n):
        if "mlp" not in got:
            x = n.view(-1, 1024).clone()
            u = torch.empty(x.shape[0], 3584, dtype=self.mm, device=x.device)
            g = x @ L["mlp"]
            BB.G.swiglu(g.data_ptr(), u.data_ptr(), x.shape[0], self.fmt)
            got.update(mlp=x, down=u)
        return MLP(self, L, n)

    def lin(self, x, w):
        got.setdefault("out", x.view(-1, x.shape[-1]).clone())
        return LIN(self, x, w)
    CLS._mlp_rows, CLS._linear = spy, lin
    bb.prefill(ids, 4096)
    CLS._mlp_rows, CLS._linear = MLP, LIN
    x = got["mlp"]
    M = {"mlp": (x, L["mlp"]), "down": (got["down"], L["down"]), "qkv": (x, L["proj"][:, :6144]), "zab": (x, L["proj"][:, 6144:]),
         "out": (got["out"], L["out"].t())}
    R = [128, 256, 384, 512, 576, 640, 704, 736, 768, 800, 832, 896, 960, 1024, 1152, 1280, 1536, 2048, 4096]
    print("   ns per row     " + "".join(f"{r:>7}" for r in R), flush=True)
    for name, (x, w) in M.items():
        res = {r: [] for r in R}
        for rnd in range(3):
            for r in R if rnd % 2 else R[::-1]:
                y = torch.empty(r, w.shape[1], dtype=bb.mm, device="cuda")
                parts = [x[i:i + r] for i in range(0, 4096 - r + 1, r)]
                torch.cuda.synchronize()
                t0 = t1 = time.perf_counter()
                k = 0
                while t1 - t0 < 0.4:
                    for _ in range(4):
                        for p in parts:
                            torch.matmul(p, w, out=y)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    k += 4 * len(parts) * r
                res[r].append((t1 - t0) / k * 1e9)
        print(f"   {name:<5}{w.shape[0]:>5}>{w.shape[1]:<5} " + "".join(f"{statistics.median(v):7.1f}" for v in res.values()), flush=True)


for w in sys.argv[1:]:
    print("==", w, torch.cuda.get_device_name(0), flush=True)
    {"decode": decode, "prefill": prefill, "slices": slices, "rows": rows}[w]()
print("TIMEDONE")
