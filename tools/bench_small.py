#!/usr/bin/env python3
"""Batch-1/2 decode: int8 split kernel or fp16 for the small output matrices. Also the tensor-core compile check."""
from bench_new import *
import gpu_audit as A
from gdnbench import baseline_slots
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import check_top1, make_test_set

print("== tensor-core compile", flush=True)
p = os.path.join(TMP, "c.cu")
open(p, "w").write(K + rd("gdn_prefill_tc.cu"))
for arch in ("sm_80", "sm_86", "sm_89", "sm_90"):
    r = subprocess.run([nvcc_path(), "-O3", "-std=c++17", "-arch=" + arch, *FLAGS, "-c", "-o", os.path.join(TMP, "c.o"), p], capture_output=True, text=True)
    print("  ", arch, "ok" if r.returncode == 0 else "FAIL " + r.stderr[:300], flush=True)
print("== small matrices, ms: fp16 -> int8 split", flush=True)
for O, In in ((1024, 3584), (1024, 2048)):
    w = (torch.randn(O, In, device="cuda") * .03).half()
    qv, sv = BB._quantize(w)
    for B in (1, 2):
        x, y = torch.randn(B, In, device="cuda").bfloat16().half(), torch.empty(B, O, device="cuda", dtype=torch.float16)
        a, b = ms(lambda: F.linear(x, w), 100), ms(lambda: gemv8(qv, sv, x, y, In, O, B, 1), 100)
        r = F.linear(x, w).float()
        print(f"   {O}x{In} B={B}: {a:.4f} -> {b:.4f}  err {((y.float() - r).norm() / r.norm()).item():.1e}", flush=True)
path = model_path()
dims, W = load_dims(path), load_weights(path)
base, bb = SlotBackbone(W, dims, baseline_slots()), A.make(sub, W, dims)
old, MODE = BB.Backbone._linear, ["int8"]
BB.Backbone._linear = lambda self, x, w: F.linear(x, w) if MODE[0] == "fp16 small" and w.shape[0] == 1024 else old(self, x, w)
print("== decode step, ms", flush=True)
for B in (1, 2):
    r = []
    for MODE[0] in ("int8", "fp16 small") * 2:
        bb._drop_state()
        ids = torch.randint(1000, 150000, (B, 512), device="cuda")
        bb.prefill(ids, 640)
        r.append(round(ms(lambda: bb.decode(ids[:, 0]), 100), 3))
    print(f"   B={B}: int8 everywhere {r[0]}, {r[2]} | small matrices in fp16 {r[1]}, {r[3]}", flush=True)
tok = A.long_tokens(None, 300000)
ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
      for b in make_test_set([tok], [(1, 1, 128)] * 12 + [(1, 64, 128)] * 12 + [(1, 512, 128)] * 12, seed=21)["batches"]]
for MODE[0] in ("int8", "fp16 small"):
    bb._drop_state()
    r = check_top1(base, bb, ts, dims.vocab)
    print(f"   batch 1, {MODE[0]}: top-1 {r['top1']:.4f} ({r['mismatches']} of {r['positions']} wrong) KL {r['kl_mean']:.2e}", flush=True)
print("SMALLDONE")
