#!/usr/bin/env python3
"""Do several submission folders give bit-identical logits? For changes of data layout only. On a GPU, from the project root.
    python tools/same_output.py ab_prev ab_prev my_submission      # the first folder twice: shows that the check itself is repeatable
Each folder runs in its own process; every prefill and decode step is hashed. Prompt lengths cover all remainders mod 4 and 9."""
import hashlib
import json
import subprocess
import sys

CASES = [(1, T) for T in (1, 2, 3, 4, 5, 64, 129, 1027)] + [(2, 130), (3, 7), (8, 513), (16, 200), (64, 1), (64, 99), (64, 1024)]
STEPS = 40


def one(folder):
    sys.path[:0] = ["."]
    import torch

    from gdnbench import load_dims, load_submission, model_path
    from gdnbench.weights import load_weights
    torch.set_grad_enabled(False)
    path = model_path()
    bb = load_submission(folder).backbone(load_weights(path), load_dims(path))
    g = torch.Generator(device="cuda").manual_seed(0)
    out = {}
    for B, T in CASES:
        ids = torch.randint(1000, 150000, (B, T + STEPS), device="cuda", generator=g)
        x = [bb.prefill(ids[:, :T], T + STEPS)] + [bb.decode(ids[:, T + s]) for s in range(STEPS)]
        assert all(torch.isfinite(v.float()).all() for v in x), (B, T)
        out[f"{B}x{T}"] = [hashlib.sha256(v.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for v in x]
    print("SAME " + json.dumps(out))


if sys.argv[1] == "--one":
    one(sys.argv[2])
    sys.exit()
res = []
for d in sys.argv[1:]:
    p = subprocess.run([sys.executable, __file__, "--one", d], capture_output=True, text=True)
    line = next((x for x in p.stdout.splitlines() if x.startswith("SAME ")), None)
    if line is None:
        sys.exit(f"{d} failed:\n{p.stdout[-2000:]}{p.stderr[-3000:]}")
    res.append(json.loads(line[5:]))
bad = 0
for i, (d, r) in enumerate(zip(sys.argv[2:], res[1:]), 2):
    diff = {c: [s for s, (a, b) in enumerate(zip(res[0][c], r[c])) if a != b] for c in r}
    diff = {c: v for c, v in diff.items() if v}
    bad += bool(diff)
    print(f"   {sys.argv[1]} against {d} (run {i}): " + ("bit-identical, " + str(sum(map(len, r.values()))) + " logit tensors" if not diff
          else "DIFFERENT, first step per case (0 = prefill): " + str({c: v[0] for c, v in diff.items()})))
sys.exit(bad > 0)
