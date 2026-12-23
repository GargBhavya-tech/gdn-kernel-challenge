#!/usr/bin/env python3
"""Accuracy of backbone approximations, on the CPU, without the GPU kernels. Run from the project root.

    python tools/cpu_accuracy.py weights|state|lowrank [rows] [tokens]

The base model (bf16, reference kernels) and every variant run the same text side by side, one layer at a time (weights
are read from disk per layer, so memory stays small). Matmuls are computed in fp32 and rounded to the variant's format.
All positions of a prompt are compared: tie-aware top-1 and KL, as in evaluate.py. `noise` models another correct
implementation: a relative error before rounding, which flips some bf16 roundings as different kernels do.

The recorded results used two papers (PDFs) saved on the author's PC. They are not in the repository: elsewhere only
data/eval_text.txt is read, and a run that needs more tokens than it has stops at the assertion in text_tokens.
"""
import glob
import os
import re
import sys
import time

sys.path[:0] = ["."]
import torch
import torch.nn.functional as F
from safetensors import safe_open

from gdnbench import load_dims, model_path, reference as R
from gdnbench.model import rmsnorm_zc, rotate_half

torch.set_grad_enabled(False)
torch.manual_seed(0)
BF, FP = torch.bfloat16, torch.float16
PATH = model_path()
d = load_dims(PATH)
PRE = "model.language_model."
CH = 8192
STATS = {}


class Weights:
    def __init__(self):
        self.files = [safe_open(f, "pt") for f in sorted(glob.glob(os.path.join(PATH, "*.safetensors")))]
        self.where = {k: f for f in self.files for k in f.keys()}

    def __getitem__(self, k):
        return self.where[PRE + k].get_tensor(PRE + k).to(BF)


def q8(w, g=64, bits=8):
    """Group-wise quantization of w [O, I] as in gdn_backbone._quantize; returns fp32 values."""
    x = w.float()
    y = x.view(x.shape[0], -1, g or x.shape[1])
    lv = 2 ** (bits - 1) - 1
    s = (y.abs().amax(-1, keepdim=True) / lv).to(BF).float().clamp(min=1e-30)
    return ((y / s).round().clamp(-lv, lv) * s).view_as(x)


class Variant:
    def __init__(self, name, mm=BF, logits=None, noise=0.0, quant=None, gdn=None, a8=False, stats=False):
        self.a8, self.stats = a8, stats
        self.name, self.mm, self.logits, self.noise, self.quant, self.gdn = name, mm, logits or mm, noise, quant, gdn
        self.agree, self.kl = [], []

    def jitter(self, y):
        return y * (1 + self.noise * torch.randn_like(y)) if self.noise else y

    def lin(self, x, w):
        xf = x.float()
        if self.a8:                              # dynamic int8 activations, one scale per token
            sc = (xf.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-30)
            xf = (xf / sc).round() * sc
        y = xf @ (self.quant(w) if self.quant else w.float()).T
        return self.jitter(y).to(self.mm).to(BF)

    def recur(self, *a):
        if self.stats:
            g = R.prepare(*a)[3]                                            # [B, T, H]
            T = g.shape[1]
            for n in (128, 256, 384, 512):
                if n < T:
                    STATS.setdefault(n, []).append(g[:, T - n:].sum(1).flatten())
        if self.gdn:
            o = self.gdn(*a)
        else:
            o, _ = R.delta_rule_chunked(*R.prepare(*a))
        return self.jitter(o).to(BF)


def gdn_layer(V, x, L):
    B, T, _ = x.shape
    qkv, z, a, b = (V.lin(x, L[n]) for n in ("qkv", "z", "a", "b"))
    qkv, _ = R.conv1d_prefill(qkv, L["conv"])
    o = V.recur(qkv, a, b, L["A"], L["dt"])
    y = R.gated_rmsnorm(o.reshape(-1, 128), z.reshape(-1, 128), L["norm"], d.eps)
    return V.lin(y.view(B, T, -1), L["out"])


def attn_layer(V, x, L):
    B, T, _ = x.shape
    H, K, D, rd = d.n_heads, d.n_kv_heads, d.head_dim, d.rotary_dim
    q, gate = V.lin(x, L["q"]).view(B, T, H, 2 * D).chunk(2, -1)
    q = rmsnorm_zc(q, L["qn"], d.eps).transpose(1, 2)
    k = rmsnorm_zc(V.lin(x, L["k"]).view(B, T, K, D), L["kn"], d.eps).transpose(1, 2)
    v = V.lin(x, L["v"]).view(B, T, K, D).transpose(1, 2)
    inv = 1.0 / (d.rope_theta ** (torch.arange(0, rd, 2).float() / rd))
    e = torch.arange(T).float()[:, None] * inv[None]
    e = torch.cat((e, e), -1)
    c, s = e.cos().to(BF)[None, None], e.sin().to(BF)[None, None]

    def rot(t):
        return torch.cat((t[..., :rd] * c + rotate_half(t[..., :rd]) * s, t[..., rd:]), -1).float()
    q, k, v = rot(q), rot(k), v.float()
    k, v = (t[:, :, None].expand(-1, -1, H // K, -1, -1).reshape(B, H, T, D) for t in (k, v))
    out = V.jitter(F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=D ** -0.5))
    out = out.to(V.mm).to(BF).transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate.reshape(B, T, -1))
    return V.lin(out, L["o"])


def run(variants, tok, first=0):
    """variants[0] is the base. tok [B, T]; rows before `first` are not scored."""
    W, t0 = Weights(), time.time()
    emb = W["embed_tokens.weight"]
    hs = [emb[tok].clone() for _ in variants]
    for i, kind in enumerate(d.layer_types):
        p, lin = f"layers.{i}.", kind == "linear_attention"
        n1, n2 = W[p + "input_layernorm.weight"], W[p + "post_attention_layernorm.weight"]
        M = {n: W[p + f"mlp.{n}_proj.weight"] for n in ("gate", "up", "down")}
        if lin:
            q = p + "linear_attn."
            L = {n: W[q + f"in_proj_{n}.weight"] for n in ("qkv", "z", "a", "b")}
            L.update(out=W[q + "out_proj.weight"], conv=W[q + "conv1d.weight"].squeeze(1), A=W[q + "A_log"].float(),
                     dt=W[q + "dt_bias"].float(), norm=W[q + "norm.weight"].float())
        else:
            q = p + "self_attn."
            L = {n: W[q + f"{n}_proj.weight"] for n in ("q", "k", "v", "o")}
            L.update(qn=W[q + "q_norm.weight"], kn=W[q + "k_norm.weight"])
        for j, V in enumerate(variants):
            h = hs[j]
            h = h + (gdn_layer if lin else attn_layer)(V, rmsnorm_zc(h, n1, d.eps), L)
            x = rmsnorm_zc(h, n2, d.eps)
            hs[j] = h + V.lin(F.silu(V.lin(x, M["gate"])) * V.lin(x, M["up"]), M["down"])
        print(f"layer {i + 1}/{d.n_layers} {time.time() - t0:.0f} s", flush=True)
    nf = W["norm.weight"]
    hs = [rmsnorm_zc(h, nf, d.eps)[first:].reshape(-1, d.hidden).float() for h in hs]
    quants = {V.quant for V in variants}
    for j in range(0, hs[0].shape[0], 128):
        ys = [torch.empty(len(h[j:j + 128]), d.vocab) for h in hs]
        for c in range(0, d.vocab, CH):
            for qz in quants:
                w = qz(emb[c:c + CH]) if qz else emb[c:c + CH].float()
                for n, V in enumerate(variants):
                    if V.quant is qz:
                        ys[n][:, c:c + CH] = V.jitter(hs[n][j:j + 128] @ w.T).to(V.logits)
        lb, la = ys[0], F.log_softmax(ys[0], -1)
        for V, y in zip(variants[1:], ys[1:]):
            m = y.argmax(-1, keepdim=True)
            V.agree.append((lb.gather(-1, m)[:, 0] == lb.max(-1).values).float())
            V.kl.append((la.exp() * (la - F.log_softmax(y, -1))).sum(-1))
    print(f"{tok.shape[0]} x {tok.shape[1]} tokens, {time.time() - t0:.0f} s")
    for V in variants[1:]:
        a, k = torch.cat(V.agree), torch.cat(V.kl)
        print(f"{V.name:<32} top1 {a.mean().item():.4f} ({int((a == 0).sum())} of {a.numel()} wrong)  "
              f"KL {k.mean().item():.2e} max {k.max().item():.2e}", flush=True)


# ------------------------------------------------------------------------------------------------ deferred decode
def lazy(M, fmt, rank_q=0, rank_k=0, keep=0.0):
    """gdn_decode_lazy with fold period M and a column-scaled base in fp16 (fmt 16) or intN (fmt 8, 6, 4); fmt 32: fp32.
    Starts from S = 0; all heads and sequences fold in step. rank_q, rank_k: read the base only through a fixed basis of that
    rank per head (PCA of q or k over the first half of the rows), a simple form of the published sketch / low-rank reads."""
    def enc(n):
        mx = n.abs().amax(-2).clamp(min=1e-30)
        x = n / mx[..., None, :]
        hi = x.half().float() if keep else None
        if fmt == 16:
            x = x.half().float()
        else:
            lv = 2 ** (fmt - 1) - 1
            x = (x * lv).round() / lv
        if keep:                                                            # the longest-memory heads stay in fp16
            x = torch.where(long_heads[0][None, :, None, None], hi, x)
        return x, mx
    long_heads = [None]

    def f(qkv, a, b, A, dt):
        q, k, v, g, be = R.prepare(qkv, a, b, A, dt)
        B, T, H, D = q.shape
        if keep:
            m = torch.zeros(H, dtype=torch.bool)
            m[g.mean((0, 1)).argsort(descending=True)[:int(round(keep * H))]] = True
            long_heads[0] = m

        def basis(x, r):
            y = x[:B // 2].transpose(0, 2).reshape(H, -1, D)
            return torch.linalg.eigh(y.transpose(1, 2) @ y)[1][..., -r:]
        Pq, Pk = (basis(x, r) if r else None for x, r in ((q, rank_q), (k, rank_k)))
        Sq, cs = torch.zeros(B, H, D, D), torch.zeros(B, H, D)
        o = torch.empty(B, T, H, D)
        pk, pd, om = torch.zeros(B, H, M, D), torch.zeros(B, H, M, D), torch.zeros(B, H, M)
        for t in range(T):
            qt, kt, vt = q[:, t], k[:, t], v[:, t]
            dec, bt, s = g[:, t].exp()[..., None], be[:, t][..., None], t % M
            qk = torch.stack((qt, kt), -2)                                  # [B, H, 2, D]
            rd = qk if Pq is None and Pk is None else torch.stack(
                [z if P is None else (z[..., None, :] @ P @ P.transpose(1, 2))[..., 0, :] for z, P in ((qt, Pq), (kt, Pk))], -2)
            r = cs[..., None, :] * (rd @ Sq) + (om[..., None, :] * (qk @ pk.transpose(-1, -2))) @ pd
            dl = (vt - dec * r[..., 1, :]) * bt
            o[:, t] = dec * r[..., 0, :] + dl * (qt * kt).sum(-1, keepdim=True)
            cs, om = cs * dec, om * dec
            pk[:, :, s], pd[:, :, s], om[:, :, s] = kt, dl, 1.0
            if s == M - 1:
                n = cs[..., None, :] * Sq + pk.transpose(-1, -2) @ (om[..., None] * pd)
                Sq, cs = enc(n) if fmt < 32 else (n, torch.ones_like(cs))
                om = torch.zeros_like(om)
        return o
    return f


def text_tokens(n):
    """Two papers saved on the author's PC (skipped where missing), then the handout's evaluation text."""
    from pypdf import PdfReader
    from tokenizers import Tokenizer
    base = os.path.expanduser("~/.claude/projects/C--Master-Brain-Projects-gdn-kernel-challenge")
    txt = []
    for f in sorted(glob.glob(os.path.join(base, "*", "tool-results", "webfetch-17960631*.pdf"))):
        t = " ".join(p.extract_text() for p in PdfReader(f).pages[:14])
        txt.append(re.sub(r"\s+", " ", re.sub(r"/uni\w+", " ", t)))
    txt.append(open("data/eval_text.txt", encoding="utf8").read())
    ids = Tokenizer.from_file(os.path.join(PATH, "tokenizer.json")).encode(" ".join(txt)).ids
    assert len(ids) >= n, (len(ids), n)
    return ids[:n]


if __name__ == "__main__":
    mode = sys.argv[1]
    B, T = (int(x) for x in (sys.argv[2:4] or ("16", "256")))
    tok = torch.tensor(text_tokens(B * T)).view(B, T)
    e = 1e-6

    def g64(w):
        return q8(w, 64)
    if mode == "weights":
        vs = [Variant("base"), Variant("bf16, bf16 logits", noise=e), Variant("bf16, fp16 logits", noise=e, logits=FP),
              Variant("fp16, fp16 logits", mm=FP, noise=e),
              Variant("int8 bf16, bf16 logits", noise=e, quant=g64),
              Variant("int8 bf16, fp16 logits", noise=e, quant=g64, logits=FP),
              Variant("int8 bf16, fp32 logits", noise=e, quant=g64, logits=torch.float32),
              Variant("int8 fp16, fp16 logits", mm=FP, noise=e, quant=g64)]
    elif mode == "decay":
        run([Variant("base", stats=True), Variant("copy")], tok)
        for n, v in STATS.items():
            v = torch.cat(v)
            print(f"after {n} tokens: state left (median) {v.median().exp().item():.1e}; heads below 1e-3: "
                  f"{(v < -6.9).float().mean().item():.3f}, below 1e-2: {(v < -4.6).float().mean().item():.3f}, "
                  f"still above 0.5: {(v > -0.69).float().mean().item():.3f}  ({v.numel()} heads)")
        sys.exit()
    elif mode == "w8a8":
        def row(w):
            return q8(w, 0)
        vs = [Variant("base"), Variant("fp16", mm=FP, noise=e), Variant("W8 g64, A16", mm=FP, noise=e, quant=g64),
              Variant("W8 g64, A8", mm=FP, noise=e, quant=g64, a8=True), Variant("W8 per row, A8", mm=FP, noise=e, quant=row, a8=True),
              Variant("W16, A8", mm=FP, noise=e, a8=True)]
    elif mode == "mixed":
        def mx(k):
            return Variant(f"state int8, {k:.0%} of heads fp16", noise=e, logits=FP, gdn=lazy(9, 8, keep=k))
        vs = [Variant("base"), Variant("state fp16", noise=e, logits=FP, gdn=lazy(9, 16)), mx(0.25), mx(0.5), mx(0.75)]
    elif mode == "lowrank":
        def lr(q, k):
            return Variant(f"read rank q {q or 128}, k {k or 128}", noise=e, logits=FP, gdn=lazy(9, 16, q, k))
        run([Variant("base"), lr(0, 0), lr(96, 0), lr(64, 0), lr(32, 0), lr(64, 64), lr(96, 96)], tok, first=B // 2)
        sys.exit()
    else:
        def mk(M, f):
            fmt = "fp%d" % f if f >= 16 else "int%d" % f
            return Variant(f"state {fmt}, fold every {M}", noise=e, logits=FP, gdn=lazy(M, f))
        vs = [Variant("base"), Variant("reference recurrence", noise=e, logits=FP), mk(9, 32), mk(9, 16), mk(9, 8), mk(1, 8),
              mk(9, 6), mk(9, 4)]
    run(vs, tok)
