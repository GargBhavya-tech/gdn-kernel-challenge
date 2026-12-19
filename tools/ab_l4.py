#!/usr/bin/env python3
"""Times the five scored end-to-end scenarios of one or more submission folders, alternating between them in fresh processes.
    python tools/ab_l4.py ab_old my_submission [--rounds 3]
The old folder comes from a commit: mkdir ab_old; git archive 334d2ef my_submission | tar -x -C ab_old --strip-components=1
Prefill: median of 9 runs. Decode: 32 steps timed together, as in the scoring, median of 5. Only one process runs at a time."""
import json
import statistics
import subprocess
import sys
import time

SC = (("prefill_b1_t4096", 1, 4096, 0), ("prefill_b8_t512", 8, 512, 0), ("prefill_b8_t4096", 8, 4096, 0),
      ("decode_b1_ctx4096", 1, 4096, 32), ("decode_b64_ctx1024", 64, 1024, 32))


def one(folder):
    sys.path[:0] = ["."]
    import torch

    from gdnbench import load_dims, load_submission, model_path
    from gdnbench.weights import load_weights
    torch.set_grad_enabled(False)
    path = model_path()
    dims = load_dims(path)
    bb = load_submission(folder).backbone(load_weights(path), dims)
    g = torch.Generator(device="cuda").manual_seed(0)
    out = {}
    for name, B, T, steps in SC:
        ids = torch.randint(1000, 150000, (B, T + steps), device="cuda", generator=g)
        t = []
        for r in range(6 if steps else 10):
            if steps:
                bb.prefill(ids[:, :T], T + steps)
                bb.decode(ids[:, T])                              # the first step also builds caches
                bb.prefill(ids[:, :T], T + steps)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if steps:
                for s in range(steps):
                    bb.decode(ids[:, T + s])
            else:
                bb.prefill(ids, T)
            torch.cuda.synchronize()
            t.append((time.perf_counter() - t0) * 1e3 / max(1, steps))
        out[name] = statistics.median(t[1:])
    out["peak GiB"] = torch.cuda.max_memory_allocated() / 2**30
    print("AB " + json.dumps(out))


if sys.argv[1] == "--one":
    one(sys.argv[2])
    sys.exit()
rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 3
dirs = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
res = {d: [] for d in dirs}
for r in range(rounds):
    for d in dirs if r % 2 == 0 else dirs[::-1]:
        p = subprocess.run([sys.executable, __file__, "--one", d], capture_output=True, text=True)
        line = next((x for x in p.stdout.splitlines() if x.startswith("AB ")), None)
        if line is None:
            sys.exit(f"{d} failed:\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
        res[d].append(json.loads(line[3:]))
        print(f"   round {r} {d:<16} " + "  ".join(f"{k} {v:.3f}" for k, v in res[d][-1].items()), flush=True)
med = {d: {k: statistics.median(x[k] for x in res[d]) for k in res[d][0]} for d in dirs}
for k in med[dirs[0]]:
    print(f"   {k:<20} " + " | ".join(f"{d} {med[d][k]:.3f}" for d in dirs) + f" | {med[dirs[0]][k] / med[dirs[-1]][k]:.3f}x")
print("ABDONE")
