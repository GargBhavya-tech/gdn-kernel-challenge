#!/usr/bin/env python3
"""GPU audit of my_submission, beyond what evaluate.py covers. Not part of the submission.

    python tools/gpu_audit.py                   # build, kernels, global state, odd shapes, graph reuse
    python tools/gpu_audit.py --force-bf16      # same, with the backbone's bf16 path (emulated on a T4)
    python tools/gpu_audit.py --hard            # only 64 x 4096 + 256 on real text (slow: the base runs 2 rows at a time)

--hard needs `datasets` and `tokenizers` (it downloads WikiText-2 and the model's tokenizer), or --tokens FILE,
a JSON list of token ids (at least rows * 4352 of them).
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, ROOT)

import torch

from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench import kernel_bench as KB
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import load_cuda
from gdnbench.e2e_bench import _compare
from gdnbench.settings import E2E_KL_MAX, E2E_TOP1_MIN
from gdnbench.weights import load_weights

FAILED = []

# (batch, prompt, decode steps). Order matters: it revisits sizes, shrinks and grows batches, crosses the 64-token
# cache bucket, reuses a graph with a shorter prompt, and mixes in prefill-only calls (D = 0 here means max_len == T).
CASES = [(1, 1, 8), (1, 1, 100), (3, 2, 8), (1, 63, 1), (1, 63, 2), (1, 64, 1), (1, 65, 8), (1, 127, 4), (1, 60, 4),
         (7, 37, 8), (64, 1, 4), (64, 33, 8), (64, 129, 4), (1, 1, 8), (64, 33, 8), (5, 100, 0), (5, 100, 8), (33, 5, 8),
         (2, 1000, 8), (1, 1021, 8), (2, 999, 9), (1, 4095, 8), (1, 4096, 8), (1, 4033, 64), (1, 3, 70)]

# One process-wide setting per line; the submission must leave all of them as it found them.
SETTINGS = {
    "tf32": lambda: torch.backends.cuda.matmul.allow_tf32,
    "cudnn": lambda: (torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                      torch.backends.cudnn.allow_tf32),
    "matmul_precision": torch.get_float32_matmul_precision,
    "default_dtype": torch.get_default_dtype,
    "grad": torch.is_grad_enabled,
    "deterministic": torch.are_deterministic_algorithms_enabled,
    "sdp": lambda: (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.math_sdp_enabled()),
    "stream": lambda: torch.cuda.current_stream().cuda_stream,
    "cuda_rng": lambda: torch.cuda.get_rng_state().sum().item(),
    "environ": lambda: dict(os.environ),
    "torch_fns": lambda: tuple(id(f) for f in (torch.empty, torch.zeros, torch.nn.functional.linear,
                                               torch.nn.functional.embedding,
                                               torch.nn.functional.scaled_dot_product_attention, torch.cuda.Event)),
    "gdnbench_fns": lambda: tuple(sorted((m, n, id(v)) for m, mod in list(sys.modules.items()) if m.startswith("gdnbench")
                                         for n, v in vars(mod).items() if callable(v))),
}


def report(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def guarded(name, fn):
    try:
        fn()
    except Exception as e:
        traceback.print_exc()
        report(name, False, f"raised {type(e).__name__}: {e}")
    gc.collect()
    torch.cuda.empty_cache()


def make(sub, weights, dims):
    return sub.backbone({k: v.clone() for k, v in weights.items()}, dims)


def text_rows(B, n, seed):
    ids = json.load(open(os.path.join(ROOT, "data", "eval_tokens.json")))["token_ids"]
    ids = (ids * (n // len(ids) + 2))            # repeats past ~1000 tokens; --hard is the test on real long text
    g = torch.Generator().manual_seed(seed)
    off = torch.randint(0, len(ids) - n + 1, (B,), generator=g).tolist()
    return torch.tensor([ids[o:o + n] for o in off], device="cuda")


# ------------------------------------------------------------------------------------------------ checks
def check_build():
    with tempfile.TemporaryDirectory() as d:
        t = time.time()
        load_cuda([os.path.join(ROOT, "my_submission", "gdn_kernels.cu")], name="audit", build_dir=d)
        t = time.time() - t
    report("clean build", t < 120, f"{t:.1f} s")


def check_kernels(sub, base):
    P = KB.LayerParams(base.model)
    seqs = [(b, t) for b in (1, 2, 5) for t in (1, 2, 3, 4, 5, 7, 8, 63, 64, 65, 127, 129)] + [(64, 5), (64, 67), (1, 4097)]
    shapes = {"conv1d_prefill": seqs, "gdn_prefill": seqs, "conv1d_decode": [1, 2, 5, 33, 64, 255],
              "gdn_decode": [1, 2, 5, 33, 64, 255], "gated_rmsnorm": [1, 2, 3, 4, 5, 15, 17, 31, 33, 127, 4097]}
    for slot, shp in shapes.items():
        bad = []
        for j, s in enumerate(shp):
            ok, m = KB.check_case(getattr(sub.slots, slot), slot, KB.make_inputs(slot, s, P, seed=7000 + j))
            if not ok:
                bad.append((s, [x.get("error") for x in m]))
        report(f"kernel {slot}", not bad, f"{len(shp) - len(bad)}/{len(shp)} odd shapes {bad[:3]}")


@torch.no_grad()
def run(bb, tokens, T, D, keep=lambda x: x):
    """Logits of the prefill and of the D - 1 following decode steps (D = 0: prefill with max_len == T)."""
    out = [keep(bb.prefill(tokens[:, :T], T + D))]
    for j in range(max(D - 1, 0)):
        out.append(keep(bb.decode(tokens[:, T + j])))
    return out


def check_backbone(sub, base, weights, dims):
    """Odd shapes against the base model, then the same cases in reverse on a new instance: any dependence on what the
    backbone ran before (a stale state, mask or graph) shows up as a difference."""
    data = [text_rows(B, T + max(D, 1), seed=i) for i, (B, T, D) in enumerate(CASES)]
    bb, first, agree_all, kl_all = make(sub, weights, dims), [], [], []
    for (B, T, D), tok in zip(CASES, data):
        ours = run(bb, tok, T, D, keep=lambda x: x.cpu())
        theirs = run(base, tok, T, max(D, 1))
        base.cache = None
        agree, kl, finite = [], [], True
        for lb, ls in zip(theirs, ours):
            a, _, k, f = _compare(lb, ls.cuda(), dims.vocab)
            agree.append(a.float()); kl.append(k); finite &= f
        agree, kl = torch.cat(agree), torch.cat(kl)
        agree_all.append(agree); kl_all.append(kl)
        first.append(ours)
        # few positions per case, so a single near-tie can miss 98%: a case fails only on clearly wrong output
        report(f"backbone B={B} T={T} D={D}", finite and kl.mean().item() < 5 * E2E_KL_MAX and agree.mean().item() > 0.8,
               f"top-1 {agree.mean().item():.4f} of {agree.numel()}, KL {kl.mean().item():.1e}")
        torch.cuda.empty_cache()
    agree, kl = torch.cat(agree_all), torch.cat(kl_all)
    report("backbone, all odd shapes", agree.mean().item() >= E2E_TOP1_MIN and kl.mean().item() <= E2E_KL_MAX,
           f"top-1 {agree.mean().item():.4f} of {agree.numel()}, KL mean {kl.mean().item():.1e} max {kl.max().item():.1e}")
    del bb
    gc.collect(); torch.cuda.empty_cache()

    bb, worst, where = make(sub, weights, dims), 0.0, None
    for (B, T, D), tok, ref in list(zip(CASES, data, first))[::-1]:
        for a, b in zip(run(bb, tok, T, D, keep=lambda x: x.cpu()), ref):
            d = (a.float() - b.float()).abs().max().item()
            if not d <= worst:                   # also catches NaN
                worst, where = d, (B, T, D)
    report("history independence", worst <= 1e-6, f"largest logit difference {worst:.2e} {where or ''}")


def check_state(sub, weights, dims):
    before = {k: f() for k, f in SETTINGS.items()}
    gc.collect(); torch.cuda.empty_cache()
    mem = torch.cuda.memory_allocated()
    bb = make(sub, weights, dims)
    tok = text_rows(4, 80, seed=1)
    run(bb, tok, 64, 8)
    run(bb, tok, 64, 0)
    del bb, tok
    gc.collect(); torch.cuda.empty_cache()
    after = {k: f() for k, f in SETTINGS.items()}
    changed = [k for k in before if before[k] != after[k]]
    report("global state", not changed, f"changed: {changed}" if changed else "unchanged")
    left = torch.cuda.memory_allocated() - mem
    report("memory released", left < 2 ** 20, f"{left} bytes left after deleting the backbone")


# ------------------------------------------------------------------------------------------------ hard case
def long_tokens(path, need):
    if path:
        ids = json.load(open(path))
    else:
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3.5-0.8B", "tokenizer.json"))
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        ids = []
        for split in ("test", "validation", "train"):
            ids += tk.encode("".join(ds[split]["text"])).ids if len(ids) < need else []
    assert len(ids) >= need, f"need {need} tokens, have {len(ids)}"
    return ids[:need]


@torch.no_grad()
def check_hard(sub, base, weights, dims, path, B, base_rows, kl_every=16, T=4096, D=256):
    n = T + D
    tok = torch.tensor(long_tokens(path, B * n)).view(B, n)      # non-overlapping windows
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    bb = make(sub, weights, dims)
    dev = tok.cuda()
    top, kept, finite = [], {}, True
    for j in range(D):
        ls = bb.prefill(dev[:, :T], n) if j == 0 else bb.decode(dev[:, T + j - 1])
        finite &= bool(torch.isfinite(ls).all())
        top.append(ls.argmax(-1))
        if j % kl_every == 0:
            kept[j] = ls.cpu()
    top = torch.stack(top, 1)
    print(f"ours done: peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, {held / 1e9:.2f} GB of it the base model", flush=True)
    del bb, ls
    gc.collect(); torch.cuda.empty_cache()

    match, kls, t0 = [], [], time.time()
    for r0 in range(0, B, base_rows):
        s = slice(r0, min(r0 + base_rows, B))
        for j in range(D):
            lb = base.prefill(dev[s, :T], n) if j == 0 else base.decode(dev[s, T + j - 1])
            match.append(lb.gather(-1, top[s, j:j + 1])[:, 0] == lb.max(-1).values)
            if j in kept:
                kls.append(_compare(lb, kept[j][s].cuda(), dims.vocab)[2])
        base.cache = None
        torch.cuda.empty_cache()
        print(f"  base rows {s.stop}/{B}: top-1 {torch.cat(match).float().mean().item():.4f}, "
              f"KL {torch.cat(kls).mean().item():.2e}, {time.time() - t0:.0f} s", flush=True)
    m, k = torch.cat(match).float(), torch.cat(kls)
    ms = torch.cat([torch.stack(match[i:i + D]) for i in range(0, len(match), D)], 1).float()          # [step, row]
    ks = torch.cat([torch.stack([x.flatten() for x in kls[i:i + len(kept)]]) for i in range(0, len(kls), len(kept))], 1)
    for a in range(0, D, 64):
        print(f"  steps {a}-{a + 63}: top-1 {ms[a:a + 64].mean().item():.4f}, KL {ks[a // kl_every:(a + 64) // kl_every].mean().item():.2e}")
    report(f"hard case {B}x{T}+{D}", finite and m.mean().item() >= E2E_TOP1_MIN and k.mean().item() <= E2E_KL_MAX,
           f"top-1 {m.mean().item():.4f} of {m.numel()} positions; KL mean {k.mean().item():.2e} max {k.max().item():.2e} "
           f"over {k.numel()} (every {kl_every}th step)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--force-bf16", action="store_true")
    ap.add_argument("--tokens")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--base-rows", type=int, default=2)
    a = ap.parse_args()
    if a.force_bf16:                             # only the audit process; the submission itself is untouched
        torch.cuda.is_bf16_supported = lambda *_, **__: True
    print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, native bf16: "
          f"{'forced' if a.force_bf16 else torch.cuda.is_bf16_supported(including_emulation=False)}")
    if not a.hard:
        guarded("clean build", check_build)      # its own build folder, so always a real compile
    sub = load_submission(os.path.join(ROOT, os.environ.get("SUBMISSION", "my_submission")))
    path = model_path()
    dims, weights = load_dims(path), load_weights(path)
    base = SlotBackbone(weights, dims, baseline_slots())
    if a.hard:
        guarded("hard case", lambda: check_hard(sub, base, weights, dims, a.tokens, a.rows, a.base_rows))
    else:
        guarded("kernels", lambda: check_kernels(sub, base))
        guarded("state", lambda: check_state(sub, weights, dims))
        guarded("backbone", lambda: check_backbone(sub, base, weights, dims))
    print("\nFAILED: " + ", ".join(FAILED) if FAILED else "\nall checks passed")
    sys.exit(bool(FAILED))


if __name__ == "__main__":
    main()
