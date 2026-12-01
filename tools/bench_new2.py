#!/usr/bin/env python3
"""Part 2: adaptive-restart prefill, keep/revert tile tuning, and decode with the int8 GEMM at every batch size."""
from bench_new import *

import gpu_audit as A
from gdnbench import baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import check_top1, load_test_set, make_test_set

path = model_path()
dims, W = load_dims(path), load_weights(path)
base = SlotBackbone(W, dims, baseline_slots())
real = KB.record_real_inputs(base.model, eval_token_ids(1, 1000), layers=range(18))["gdn_prefill"]
par = KB.LayerParams(base.model)
SH = {"conv1d_prefill": [(1, 4096), (4, 2048), (1, 16384)], "gdn_prefill": [(1, 4096), (4, 2048), (1, 16384)],
      "gated_rmsnorm": [16, 4096, 65536, 262144]}
INP = {k: [KB.make_inputs(k, s, par, seed=9) for s in v] for k, v in SH.items()}


def new(*s, dtype=torch.float32):
    return torch.empty(*s, dtype=dtype, device="cuda")


print("== restart prefill", flush=True)
cp = bind(lib("cp", K + rd("gdn_prefill_cp.cu")), "gdn_prefill_cp", P * 8 + I * 4 + FL)


def run_cp(args, pieces, eps=1e-4):
    B, T, _ = args[0].shape
    o, S = new(B, T, 16, 128, dtype=torch.bfloat16), new(B, 16, 128, 128)
    cp(*args, new(B * 16 * ((T + 3) // 4) * 36), o, S, B, T, 16, pieces, eps)
    return o, S


for j in (0, 6, 12, 17):
    a = tuple(x.cuda() for x in real[j])
    ok = [KB.check_case(lambda *z: run_cp(z, p), "gdn_prefill", a)[0] for p in (2, 4)]
    print(f"   real layer {j}: correct {ok},", " ".join(f"pieces {p}: {ms(lambda: run_cp(a, p)):.3f} ms" for p in (1, 2, 4, 8)), flush=True)
for s, a in zip(SH["gdn_prefill"], INP["gdn_prefill"]):
    print("  ", s, f"submitted {ms(lambda: sub.slots.gdn_prefill(*a), 20):.3f} ms |",
          " ".join(f"pieces {p}: {ms(lambda: run_cp(a, p), 20):.3f}" for p in (1, 2, 4, 8)), flush=True)

print("== tile tuning (KEEP only if more than 1% faster)", flush=True)


def c_conv(l):
    f = bind(l, "conv1d_prefill", P * 4 + I * 4)
    return lambda a: f(a[0], a[1], torch.empty_like(a[0]), new(a[0].shape[0], 6144, 4, dtype=torch.bfloat16), *a[0].shape[:2], 1536, 0)


def c_norm(l):
    f = bind(l, "gated_rmsnorm", P * 4 + I + FL + I * 2)
    return lambda a: f(a[0], a[1], a[2], torch.empty_like(a[0]), a[0].shape[0], a[3], 512, 0)


def c_pre(l):
    f = bind(l, "gdn_prefill", P * 8 + I * 4)

    def call(a):
        B, T, _ = a[0].shape
        f(*a, new(B * 16 * ((T + 3) // 4) * 36), new(B, T, 16, 128, dtype=torch.bfloat16), new(B, 16, 128, 128), B, T, 16, 0)
    return call


def tune(slot, make, variants):
    ref = None
    for tag, pairs in [("current", [])] + variants:
        src = K
        for x, y in pairs:
            assert src.count(x) == 1, x
            src = src.replace(x, y)
        call = make(lib("t_" + re.sub(r"\W", "", slot + tag), src))
        t = [ms(lambda: call(a), 60) for a in INP[slot]]
        g = statistics.geometric_mean(t)
        ref = ref or g
        print(f"   {slot:<15} {tag:<14} {[round(x, 4) for x in t]} {(ref / g - 1) * 100:+.1f}%{'  KEEP' if g < ref * .99 else ''}", flush=True)


TT = "CONV_TT = 64, CONV_U = 8"
tune("conv1d_prefill", c_conv, [(f"TT{t} U{u}", [(TT, f"CONV_TT = {t}, CONV_U = {u}")])
                                for t, u in ((32, 8), (128, 8), (256, 8), (64, 4), (64, 16), (128, 16))])
tune("gated_rmsnorm", c_norm, [(f"rows {r}", [("NORM_R = 4;", f"NORM_R = {r};")]) for r in (1, 2, 8)])
G = "B * H * (D / W) / 2, 64"
tune("gdn_prefill", c_pre, [("1 warp/block", [(G, "B * H * (D / W), 32")]), ("4 warps/block", [(G, "B * H * (D / W) / 4, 128")])])

print("== decode with the int8 GEMM at every batch size", flush=True)
bb, old, q16, ON = A.make(sub, W, dims), BB.Backbone._linear, {}, [0]


def linear(self, x, w):
    if not ON[0] or x.dim() != 2 or not 2 < x.shape[0] <= 64:
        return old(self, x, w)
    if id(w) not in q16:
        q16[id(w)] = layout(w)
    y = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device="cuda")
    gemm8(*q16[id(w)], x, y, x.shape[1], w.shape[0], x.shape[0], int(x.dtype == torch.float16))
    return y


for L in bb.layers:
    for k in ("proj", "out", "mlp", "down"):
        q16[id(L[k])] = layout(L[k])
q16[id(bb.embed)] = layout(bb.embed)
BB.Backbone._linear = linear
for B in (4, 8, 16, 32, 64):
    r = []
    for on in (0, 1, 0, 1):
        ON[0] = on
        bb._drop_state()
        ids = torch.randint(1000, 150000, (B, 256), device="cuda")
        bb.prefill(ids, 320)
        r.append(round(ms(lambda: bb.decode(ids[:, 0]), 40), 3))
    print(f"   decode B={B}: fp16 {r[0]}, {r[2]} ms | int8 {r[1]}, {r[3]} ms", flush=True)
tok = A.long_tokens(None, 300000)
ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
      for b in make_test_set([tok], [(32, 64, 64)] * 2 + [(8, 256, 64)] * 4, seed=11)["batches"]]
for on in (0, 1):
    for nm, t in (("dev set", load_test_set()), ("WikiText", ts)):
        ON[0] = on
        bb._drop_state()
        r = check_top1(base, bb, t, dims.vocab)
        print(f"   {'int8 at every batch' if on else 'int8 at B<=2 only'}, {nm}: top-1 {r['top1']:.4f} "
              f"({r['mismatches']} of {r['positions']} wrong) KL {r['kl_mean']:.2e}", flush=True)
print("NEWDONE")
