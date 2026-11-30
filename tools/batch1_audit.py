#!/usr/bin/env python3
"""Top-1 and KL of the backbone at batch 1-2 (the int8 decode path) on real text. Run from the project root.

    python tools/batch1_audit.py [--force-bf16]
"""
import sys

sys.path[:0] = [".", "tools"]
import torch

import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import check_top1, make_test_set
from gdnbench.weights import load_weights

if "--force-bf16" in sys.argv:
    torch.cuda.is_bf16_supported = lambda *_, **__: True
torch.set_grad_enabled(False)
sub = load_submission("my_submission")
path = model_path()
dims, W = load_dims(path), load_weights(path)
base, tokens = SlotBackbone(W, dims, baseline_slots()), A.long_tokens(None, 300000)
bb = A.make(sub, W, dims)
print(torch.cuda.get_device_name(0), "matmul dtype", bb.mm, flush=True)
wrong = total = 0
for seed, (name, cfg) in enumerate([("B=1 T=1", [(1, 1, 128)] * 12), ("B=1 T=3", [(1, 3, 128)] * 12),
                                    ("B=1 T=64", [(1, 64, 128)] * 12), ("B=1 T=512", [(1, 512, 128)] * 12),
                                    ("B=1 T=2048", [(1, 2048, 256)] * 6), ("B=2 T=256", [(2, 256, 128)] * 8)], 1):
    ts = [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
          for b in make_test_set([tokens], cfg, seed=seed)["batches"]]
    r = check_top1(base, bb, ts, dims.vocab)
    if name.startswith("B=1"):
        wrong, total = wrong + r["mismatches"], total + r["positions"]
    print(f"{name:<12} top1 {r['top1']:.4f} ({r['mismatches']} of {r['positions']} wrong) KL {r['kl_mean']:.2e} max {r['kl_max']:.2e}",
          flush=True)
print(f"all B=1      top1 {1 - wrong / total:.4f} ({wrong} of {total} wrong)")
