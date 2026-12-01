"""Stress test on a GPU: memory growth, sizes outside the published scenarios, and the largest allowed case."""
import gc, random, subprocess, sys
sys.path[:0] = [".", "tools"]
import torch, torch.nn.functional as F
if "control" in sys.argv:                        # no code of ours: what PyTorch itself keeps after an fp16 matmul in a CUDA graph
    w, x = torch.zeros(64, 64, device="cuda").half(), torch.zeros(2, 64, device="cuda").half()
    base = torch.cuda.memory_allocated()
    F.linear(x, w); a = torch.cuda.memory_allocated() - base
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = F.linear(x, w)
    del g, y; gc.collect(); torch.cuda.empty_cache()
    print("control, plain PyTorch: kept after a matmul", a, "bytes, after a graph", torch.cuda.memory_allocated() - base); sys.exit()
subprocess.run([sys.executable, __file__, "control"])
import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.e2e_bench import _compare, _timed
from gdnbench.weights import load_weights
torch.set_grad_enabled(False)
path = model_path(); dims, W = load_dims(path), load_weights(path)
sub, base = load_submission("my_submission"), SlotBackbone(W, dims, baseline_slots())
mem = lambda: (gc.collect(), torch.cuda.empty_cache(), torch.cuda.memory_allocated())[2]
ids = lambda B, T: torch.randint(1000, 150000, (B, T), device="cuda")
m0, out = mem(), []
for i in range(5):                               # create and destroy whole backbones
    bb = A.make(sub, W, dims); bb.prefill(ids(3, 50), 60); bb.decode(ids(3, 1)[:, 0]); bb.prefill(ids(1, 9), 9); del bb
    out.append(mem() - m0)
print("bytes kept after deleting a backbone, 5 times:", out, flush=True)
bb, rng, marks = A.make(sub, W, dims), random.Random(0), []
for n in range(120):                             # one backbone, 120 batches of random shape
    B, T, D = rng.choice([1, 2, 3, 5, 8, 17, 32, 64]), rng.choice([1, 2, 3, 63, 64, 65, 200, 511]), rng.choice([0, 1, 2, 9, 33])
    x = ids(B, T + D + 1); bb.prefill(x[:, :T], T + D)
    for j in range(max(D - 1, 0)): bb.decode(x[:, T + j])
    if n % 20 == 19:
        bb.prefill(ids(2, 64), 128); marks.append(mem() - m0)
print("MiB held in the same state after 20, 40, .. 120 batches:", [round(v / 2 ** 20, 2) for v in marks], flush=True)
print("speed outside the published scenarios (ms, baseline / ours):", flush=True)
med = lambda f, n: sorted(_timed(f) for _ in range(n))[n // 2]
for B, T in ((1, 1), (1, 7), (1, 100), (1, 1000), (2, 2048), (3, 333), (4, 512), (16, 256), (32, 64), (64, 33)):
    x = ids(B, T); bb.prefill(x, T); base.prefill(x, T)
    b, s = med(lambda: base.prefill(x, T), 5), med(lambda: bb.prefill(x, T), 5); base.cache = None
    print(f"   prefill {B}x{T}: {b:.1f} / {s:.1f} = {b / s:.2f}x", flush=True)
for B, T in ((1, 1), (1, 2000), (2, 100), (3, 100), (4, 300), (8, 300), (16, 100), (32, 1000), (64, 100)):
    x = ids(B, T); base.prefill(x, T + 60); bb.prefill(x, T + 60)
    b, s = med(lambda: base.decode(x[:, 0]), 20), med(lambda: bb.decode(x[:, 0]), 40); base.cache = None
    print(f"   decode B={B} after {T}: {b:.2f} / {s:.2f} = {b / s:.2f}x", flush=True)
bb._drop_state(); mem(); torch.cuda.reset_peak_memory_stats()
x = ids(64, 4096); bb.prefill(x, 4352)
for j in range(256): l = bb.decode(x[:, j])
print("64x4096+256: finite", bool(torch.isfinite(l).all()), "peak GiB with the base model loaded", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
print("ROBUSTDONE")
