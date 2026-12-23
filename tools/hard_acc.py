#!/usr/bin/env python3
"""A much harder accuracy test than the development set, and which approximation causes the errors. Run from the project root.

Eleven kinds of input: plain text, code, numbers, text the model writes itself in 12 languages, the same at high temperature (many
near-ties), random tokens, repeated patterns, copying from far back, chat markup, mixed batches and 4096-token prompts. All at
batch 1, 2, 16 and 64, against the base model as in the official check (tie-aware top-1 and KL, teacher-forced).
"noise floor" is the organizers' own pipeline with our five kernels: exact math in bf16, only rounding differs. What we lose beyond
it comes from our approximations; the other rows switch them off one by one.
    python tools/hard_acc.py [--quick] [--quant | --own]      # --quant: ways to choose the int8 weights, --own: only ours"""
import glob
import json
import os
import random
import sys

SUB = os.environ.get("SUBMISSION", "my_submission")          # another folder: SUBMISSION=ab_old
sys.path[:0] = [".", "tools", SUB]
import torch

import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import make_test_set
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
QUICK = "--quick" in sys.argv
sub = load_submission(SUB)
import gdn_backbone as BB
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

tk = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3.5-0.8B", "tokenizer.json"))
path = model_path()
dims, W = load_dims(path), load_weights(path)
base, exact = SlotBackbone(W, dims, baseline_slots()), SlotBackbone(W, dims, sub.slots)
BB.GPTQ = BB.GPTQ and "--quant" not in sys.argv
bb = A.make(sub, W, dims)
CLS = type(bb)
rng = random.Random(7)


# ---------------------------------------------------------------- inputs
def enc(s):
    return tk.encode(s).ids


def sampled(seeds, n, temp):
    """64 texts that the model writes itself, n tokens each; every seed text starts several of them."""
    rows = [enc(seeds[i % len(seeds)]) for i in range(64)]
    T = min(len(r) for r in rows)
    x = torch.tensor([r[:T] for r in rows], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(11)
    out, lg = [x], bb.prefill(x, T + n)
    for _ in range(n):
        t = torch.multinomial((lg.float() / temp).softmax(-1), 1, generator=g)
        out.append(t)
        lg = bb.decode(t[:, 0])
    return torch.cat(out, 1).tolist()


SEEDS = ["The history of the river valley begins with", "Die Geschichte der Stadt beginnt im Jahr", "La historia de la ciudad comienza en",
         "L'histoire de cette ville commence par une", "这座城市的历史可以追溯到很久以前，当时人们", "この町の歴史はとても古く、江戸時代には",
         "История этого города начинается в середине", "इस शहर का इतिहास बहुत पुराना है और यहाँ", "تاريخ هذه المدينة يعود إلى زمن بعيد جدا",
         "이 도시의 역사는 아주 오래되었으며 조선", "Lịch sử của thành phố này bắt đầu từ năm", "Η ιστορία αυτής της πόλης αρχίζει από το"]


def numbers():
    s = []
    for i in range(900):
        a, b = rng.randrange(10 ** rng.randrange(1, 7)), rng.randrange(10 ** rng.randrange(1, 7))
        s.append(rng.choice([f"{a} + {b} = {a + b}\n", f"{a} * {b % 100} = {a * (b % 100)}\n", f"{i},{a},{b / 100:.2f},{a % 2 == 0}\n",
                             json.dumps({"id": a, "price": b / 100, "tags": [hex(a), str(b)]}) + "\n"]))
    return enc("".join(s))


def copying():
    out = []
    for _ in range(64):
        keys = [f"{rng.choice('ABCDEFGHJK')}{rng.randrange(1000, 9999)}" for _ in range(60)]
        val = {k: rng.randrange(10 ** 6) for k in keys}
        text = "".join(f"The code of {k} is {val[k]}. " for k in keys)
        ask = "".join(f"The code of {k} is {val[k]}. " for k in rng.sample(keys, 14))
        out.append(enc(text + "\n" + ask)[-1100:])
    return out


def chat():
    s = ""
    for _ in range(160):
        a, b = rng.randrange(100), rng.randrange(100)
        s += f"<|im_start|>user\nWhat is {a} plus {b}? Answer in JSON.<|im_end|>\n<|im_start|>assistant\n<think>\n{a} + {b} = {a + b}\n</think>\n\n{{\"answer\": {a + b}}}<|im_end|>\n"
    return enc(s)


def patterns():
    out = []
    for p in [1, 1, 2, 3, 5, 7, 16, 17, 31, 64] * 4:
        unit = [rng.randrange(200, 100000) for _ in range(p)]
        out.append((unit * 600)[:600])
    return out


wiki = A.long_tokens(None, 300000)
code = enc("\n".join(open(f, encoding="utf8", errors="ignore").read()[:20000] for f in sorted(glob.glob(os.path.dirname(os.__file__) + "/*.py"))[:40]))
pools = {
    "plain text": [wiki], "code": [code], "numbers, csv, json": [numbers()], "12 languages": sampled(SEEDS, 320, 1.0),
    "high temperature": sampled(SEEDS, 320, 1.6), "random tokens": [[rng.randrange(248000) for _ in range(20000)]],
    "repeated patterns": patterns(), "copy from far back": copying(), "chat markup": [chat()],
}
n = 1 if QUICK else 2
CFG = [(1, 64, 96)] * n + [(2, 128, 96)] * n + [(16, 200, 48), (64, 100, 32)]
sets = {}
for j, (name, pool) in enumerate(pools.items()):
    far = name == "copy from far back"
    cfg = [(B, 850, D) if far else (B, T, D) for B, T, D in CFG]
    sets[name] = make_test_set(pool, cfg, seed=100 + j)["batches"]
flat = [t for p in pools.values() for t in p]
sets["mixed batches"] = make_test_set([rng.choice(p) for p in pools.values() for _ in range(4)], [(2, 128, 96)] * n + [(16, 200, 48), (64, 100, 32)], seed=5)["batches"]
sets["prompts of 4096"] = make_test_set([wiki, code], [(1, 4096, 256), (2, 4096, 128), (8, 4096, 64)], seed=6)["batches"]


# ---------------------------------------------------------------- variants of our backbone
LIN, HEAD = CLS._linear, CLS._head
NOW = (BB.Q8_MAX_B, BB.TC8_MAX_B, BB.TC8_HEAD_MAX_B, BB.HEAD_MARGIN)
kind = {id(L[k]): (i, k) for i, L in enumerate(bb.layers) for k in ("proj", "mlp", "down", "out")}


def full(x, w):
    return x @ w.t() if w.shape[1] == x.shape[-1] else x @ w


def skip(test):
    """the matmuls for which test(layer, kind) holds run unquantized in decode"""
    def lin(self, x, w):
        return full(x, w) if id(w) in kind and test(*kind[id(w)]) else LIN(self, x, w)
    return dict(lin=lin)


def rescored(margin):
    def head(self, x):
        y = HEAD(self, x)
        return torch.where(y >= y.amax(-1, keepdim=True) - margin, x @ self.embed, y)
    return dict(head=head)


VARIANTS = {
    "our version": {},
    "head unquantized": dict(head=lambda self, x: x @ self.embed),
    "head: best 2 logits again in fp16": rescored(2.0),
    "B=1 head margin 4": dict(margin=4.0),
    "B=1 head margin 16": dict(margin=16.0),
    "layer 0 unquantized": skip(lambda i, k: i == 0),
    "layers 0-3 unquantized": skip(lambda i, k: i < 4),
    "layers 20-23 unquantized": skip(lambda i, k: i > 19),
    "proj unquantized": skip(lambda i, k: k == "proj"),
    "mlp unquantized": skip(lambda i, k: k == "mlp"),
    "down unquantized": skip(lambda i, k: k == "down"),
    "out unquantized": skip(lambda i, k: k == "out"),
    "all weights unquantized": dict(lin=lambda self, x, w: full(x, w), head=lambda self, x: x @ self.embed),
}
if "--quant" in sys.argv:                                         # the backbone was built with plain rounding, see above
    import gdn_quant
    import quant8
    old, old4, E = dict(bb.q8), bb.head4, id(bb.embed)
    gdn_quant.refine(bb)
    gq, g4, bb.q8, bb.head4 = bb.q8, bb.head4, old, old4
    VARIANTS = {
        "our version": {},                                        # plain rounding
        "best 2 logits again": rescored(2.0),
        "best scales by squared error": dict(q8=quant8.all_mse(bb)),
        "gptq layers": dict(q8={**gq, E: old[E]}),
        "gptq layers and heads": dict(q8=gq, head4=g4),
        "all weights unquantized": VARIANTS["all weights unquantized"],
    }
if "--own" in sys.argv:
    VARIANTS = {"our version": {}}
OWN = (bb.q8, bb.head4)


def use(v):
    CLS._linear, CLS._head = v.get("lin", LIN), v.get("head", HEAD)
    BB.HEAD_MARGIN = v.get("margin", NOW[3])
    bb.q8, bb.head4 = v.get("q8", OWN[0]), v.get("head4", OWN[1])
    bb._drop_state()


# ---------------------------------------------------------------- run
def logits(m, p, c):
    yield m.prefill(p, p.shape[1] + c.shape[1])
    for j in range(c.shape[1] - 1):
        yield m.decode(c[:, j])


rec = {}                                                          # (variant, input, B) -> list of [ok, kl, margin, step]


def compare(who, name, B, ref, gen):
    for step, ((lb, mx, gap), ls) in enumerate(zip(ref, gen)):
        a, b = lb.float().log_softmax(-1), ls.float().log_softmax(-1)
        ok = lb.gather(-1, ls.argmax(-1, keepdim=True))[:, 0] == mx
        assert torch.isfinite(ls.float()).all(), (who, name, B, step)
        rec.setdefault((who, name, B), []).append(torch.stack([ok.float(), (a.exp() * (a - b)).sum(-1), gap,
                                                               torch.full_like(gap, step)], -1))


for name, batches in sets.items():
    for b in batches:
        p, c = torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda")
        B, ref = p.shape[0], []
        for lb in logits(base, p, c):
            t = lb.float().topk(2, -1).values
            ref.append((lb.clone(), lb.max(-1).values, t[:, 0] - t[:, 1]))
        base.cache = None
        compare("noise floor", name, B, ref, logits(exact, p, c))
        exact.cache = None
        for v, d in VARIANTS.items():
            if v.startswith("B=1") and B > 1:
                continue
            use(d)
            compare(v, name, B, ref, logits(bb, p, c))
        use({})
        del ref
        torch.cuda.empty_cache()
    q = {w: torch.cat([x for k, v in rec.items() if k[0] == w and k[1] == name for x in v]) for w in ("noise floor", "our version")}
    print(f"   {name:<20} {len(q['our version']):>5} positions | top-1 ours {q['our version'][:, 0].mean():.4f}, floor {q['noise floor'][:, 0].mean():.4f}"
          f" | KL ours {q['our version'][:, 1].mean():.2e}, floor {q['noise floor'][:, 1].mean():.2e} max {q['our version'][:, 1].max():.2e}", flush=True)


def get(w, name=None, B=None):
    r = [x for k, v in rec.items() if k[0] == w and name in (None, k[1]) and B in (None, k[2]) for x in v]
    return torch.cat(r) if r else None


print("== top-1 by input and batch size, ours / noise floor (limit 0.98)")
for name in sets:
    print(f"   {name:<20} " + " | ".join(f"B={B} {get('our version', name, B)[:, 0].mean():.4f} / {get('noise floor', name, B)[:, 0].mean():.4f}"
                                          for B in (1, 2, 8, 16, 64) if get("our version", name, B) is not None))
print("== errors by how far the base model's best token leads its second (logits)")
for lo, hi in ((-1, 0), (0, .13), (.13, .26), (.26, .51), (.51, 1.01), (1.01, 1e9)):
    r = []
    for w in ("our version", "noise floor"):
        x = get(w)
        x = x[(x[:, 2] > lo) & (x[:, 2] <= hi)]
        r.append(f"{w} {int((1 - x[:, 0]).sum())} wrong of {len(x)}")
    print(f"   lead {max(lo, 0):.2f} to {hi:<6g} " + " | ".join(r))
x = get("our version", "prompts of 4096", 1)
print("== 4096-token prompt, batch 1, KL by decode step: " + ", ".join(f"{a}-{a + 63}: {x[(x[:, 3] >= a) & (x[:, 3] < a + 64), 1].mean():.2e}" for a in range(0, 256, 64)))
print("== which approximation costs what (all inputs): top-1 and KL")
print(f"   {'':<36}" + "".join(f"{'B=' + str(B):<20}" for B in (1, 2, 16, 64)) + "all")
for w in ["noise floor", *VARIANTS]:
    s = ""
    for B in (1, 2, 16, 64, None):
        x = get(w, None, B)
        s += f"{f'{x[:, 0].mean():.4f} {x[:, 1].mean():.2e}' if x is not None else '-':<20}"
    print(f"   {w:<36}{s}", flush=True)
print("HARDDONE")
