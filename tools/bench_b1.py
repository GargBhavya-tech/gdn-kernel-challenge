#!/usr/bin/env python3
"""Batch-1 decode: gemv8 variants and fused neighbours (experiments/gemv8f.cu) on a GPU. First the memory ceiling, then every
matrix shape alone (one copy per layer, so weights come from DRAM), then whole decode steps, old and new alternating.
"now" is the gemv8 of my_submission, which is variant 5 since 13 December. Run from the project root."""
import os
import statistics
import sys
import tempfile
from ctypes import c_float, c_int, c_void_p

sys.path[:0] = [".", "tools", "my_submission"]
import torch

import gpu_audit as A
from gdnbench import load_dims, load_submission, model_path
from gdnbench.cuda import load_cuda
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
READ = r"""
template <int W> __global__ void rd_kernel(const uint4* __restrict__ p, size_t n, u32* out) {
    const size_t per = n / ((size_t)gridDim.x * W * 32) / 8 * 8;
    const int warp = blockIdx.x * W + threadIdx.x / 32, lane = threadIdx.x & 31;
    const uint4* q = p + (size_t)warp * per * 32 + lane;
    u32 a = 0;
    for (size_t i = 0; i < per; i += 8) {
        uint4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = q[(i + k) * 32];
#pragma unroll
        for (int k = 0; k < 8; ++k) a ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
    }
    if (a == 0x12345678u) out[0] = a;
}
extern "C" int rd_launch(const void* p, void* out, int mb, int W, int blocks, void* stream) {
    const size_t n = (size_t)mb * 65536;
    if (W == 4) rd_kernel<4><<<blocks, 128, 0, (cudaStream_t)stream>>>((const uint4*)p, n, (u32*)out);
    else rd_kernel<8><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint4*)p, n, (u32*)out);
    return (int)cudaGetLastError();
}
"""
tmp = tempfile.mkdtemp()
src = os.path.join(tmp, "b1.cu")
open(src, "w").write(open("my_submission/gdn_kernels.cu").read() + open("experiments/gemv8f.cu").read() + READ)
lib = load_cuda([src], name="b1", build_dir=tmp)


def bind(name, types):
    f = getattr(lib, name + "_launch")
    f.restype, f.argtypes = c_int, types + [c_void_p]

    def call(*a):
        e = f(*[x.data_ptr() if isinstance(x, torch.Tensor) else x for x in a], torch.cuda.current_stream().cuda_stream)
        assert e == 0, (name, e)
    return call


P, I, FL = [c_void_p], [c_int], [c_float]
gv, gf, rd = bind("gemv8v", P * 4 + I * 5), bind("gemv8f", P * 7 + I * 4 + FL + I), bind("rd", P * 2 + I * 3)
sub = load_submission("my_submission")
import gdn_backbone as BB
G = BB.G


def ms(fn):
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)


def rounds(fns, n):
    t = [[] for _ in fns]
    for r in range(n + 2):
        for i in (range(len(fns)) if r % 2 else reversed(range(len(fns)))):
            v = ms(fns[i])
            if r > 1:
                t[i].append(v)
    return t


print(torch.cuda.get_device_name(0), flush=True)
buf = torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")
o32 = torch.zeros(4, dtype=torch.int32, device="cuda")
cfg = [(4, 80), (4, 160), (8, 160), (4, 640)]
t = rounds([lambda W=W, b=b: rd(buf, o32, 512, W, b) for W, b in cfg], 10)
print("== read ceiling, GB/s: " + ", ".join(f"{W} warps x {b}: {512 * 1.048576 / statistics.median(x):.0f}" for (W, b), x in zip(cfg, t)), flush=True)
del buf

path = model_path()
dims = load_dims(path)
bb = A.make(sub, load_weights(path), dims)
gdn = [L for L in bb.layers if L["gdn"]]
att = [L for L in bb.layers if not L["gdn"]]
sets = {"GDN in 8224x1024": [L["proj"] for L in gdn], "attn in 5120x1024": [L["proj"] for L in att],
        "MLP up 7168x1024": [L["mlp"] for L in bb.layers], "MLP down 1024x3584": [L["down"] for L in bb.layers],
        "out 1024x2048": [L["out"] for L in bb.layers], "head 248320x1024": [bb.embed]}
print("== gemv8 variants, us per matrix (GB/s)", flush=True)
for name, ws in sets.items():
    q = [bb.q8[id(w)] for w in ws]
    O, In = [int(v) for v in name.split()[-1].split("x")]
    x = torch.randn(1, In, device="cuda").bfloat16().half()
    y = torch.empty(4, O, device="cuda")
    var = [(1, v) for v in range(8)] + ([(p, v) for p in (2, 4) for v in range(4)] if O == 1024 else [])
    ok = []
    for p, v in var:
        S, g = (((1, 4), (1, 4), (2, 4), (4, 4), (4, 2), (8, 1), (16, 1), (8, 2)) if p == 1 else ((1, 2), (2, 2), (2, 1), (4, 1)))[v]
        n = In // 64 // p
        if n % S == 0 and n // S % g == 0:
            ok.append((p, v))
    reps = max(1, 48 // len(q)) if O < 10000 else 2
    fns = [lambda: [G.gemv8(a.data_ptr(), b.data_ptr(), x.data_ptr(), y.data_ptr(), In, O, 1, 1) for _ in range(reps) for a, b in q]]
    fns += [lambda p=p, v=v: [gv(a, b, x, y, In, O, p, v, 1) for _ in range(reps) for a, b in q] for p, v in ok]
    t = rounds(fns, 12)
    us = [statistics.median(z) / reps / len(q) * 1000 for z in t]
    gb = O * In * (1 + 2 / 64) / 1e3
    print(f"   {name}: now {us[0]:.1f} ({gb / us[0]:.0f}) | " + ", ".join(f"P{p}v{v} {u:.1f} ({gb / u:.0f})" for (p, v), u in zip(ok, us[1:])), flush=True)
n = torch.empty(1, 1024, device="cuda", dtype=torch.float16)
h = torch.randn(1, 1024, device="cuda").bfloat16()
g7, u3 = torch.randn(1, 7168, device="cuda").half(), torch.empty(1, 3584, device="cuda", dtype=torch.float16)
nw = bb.layers[0]["in_norm"]
t = rounds([lambda: [bb._add_norm(h, None, nw) for _ in range(50)], lambda: [G.swiglu(g7.data_ptr(), u3.data_ptr(), 1, 1) for _ in range(50)]], 12)
print(f"   add_norm {statistics.median(t[0]) * 20:.1f} us, swiglu {statistics.median(t[1]) * 20:.1f} us each", flush=True)

# ------------------------------------------------------------------------------------------------ whole step
OLD, CFG = BB.Backbone._decode_step, {}


def small(self, x, w, O, pv):
    """A 1024-output matrix: (y, number of partial rows)."""
    if pv is None:
        return BB.Backbone._linear(self, x, w), 0
    p, v = pv
    a, b = self.q8[id(w)]
    y = torch.empty((p, 1024), dtype=torch.float32 if p > 1 else x.dtype, device=x.device)
    gv(a, b, x, y, x.shape[1], 1024, p, v, 1)
    return y, p if p > 1 else 0


def new_step(self, st):
    fv, ov, dv = CFG["f"], CFG["out"], CFG["down"]
    h, x, npx = (self._embed(st.ids) if hasattr(self, "_embed") else torch.nn.functional.embedding(st.ids, self.embed)).to(BB.BF16).contiguous(), None, 0
    hide = self.arange[:st.key[1]] > st.pos
    eps = self.d.eps

    def fused(w, norm, O, post=0):
        nonlocal h
        a, b = self.q8[id(w)]
        if fv is None:
            n = self._add_norm(h, x, norm)
            y = torch.empty(1, O, dtype=torch.float16, device=h.device)
            gv(a, b, n, y, 1024, O, 1, CFG.get("v", 5), 1)
            if post:
                u = torch.empty(1, 3584, dtype=torch.float16, device=h.device)
                G.swiglu(y.data_ptr(), u.data_ptr(), 1, 1)
                y = u
            return y
        ho = h if x is None else torch.empty_like(h)
        y = torch.empty(1, 3584 if post else O, dtype=torch.float16, device=h.device)
        gf(a, b, h, 0 if x is None else x, norm, ho, y, O, npx, post, fv, eps, 1)
        h = ho
        return y
    hold = {}

    def hook(y, w):                              # first call in a sublayer: the projection, already computed; then the output
        if "p" in hold:
            return hold.pop("p")
        hold["n"] = 0
        r, hold["n"] = small(self, y, w, 1024, ov)
        return r
    nn = [L["in_norm"] for L in self.layers]
    for i, L in enumerate(self.layers):
        hold["p"] = fused(L["proj"], nn[i], 8224 if L["gdn"] else 5120)
        self._linear = hook
        try:
            x = self._gdn(i, L, h, st, None) if L["gdn"] else self._attn_decode(i, L, h, st, hide)
        finally:
            del self._linear
        npx = hold["n"]
        u = fused(L["mlp"], L["post_norm"], 7168, 1)
        x, npx = small(self, u, L["down"], 1024, dv)
    st.pos.add_(1)
    return fused(self.embed, self.next_norm[-1], max(self.embed.shape))




ids = torch.randint(1000, 150000, (1, 512), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))


def setup(c):
    BB.Backbone._decode_step = OLD if c is None else new_step
    CFG.clear()
    CFG.update(c or {})
    bb._drop_state()
    bb.prefill(ids, 640)
    for j in range(4):
        r = bb.decode(ids[:, j])
    return r.float().clone()


def step(c):
    r = setup(c)
    return ms(lambda: [bb.decode(ids[:, 0]) for _ in range(100)]) / 100, r


cs = [None] + [dict(f=f, out=o, down=d) for f, o, d in ((None, None, None), (None, None, (1, 5)), (None, (1, 5), (1, 5)), (3, (1, 5), (1, 5)))]
cs += [dict(cs[3], v=6, out=(1, 6)), dict(cs[3], v=7), dict(cs[3], v=7, out=(1, 7))]
T = [[] for _ in cs]
for r in range(9):
    for i in (range(len(cs)) if r % 2 else reversed(range(len(cs)))):
        v, lg = step(cs[i])
        if r:
            T[i].append(v)
        if i == 0:
            ref = lg
        elif r == 8:
            print(f"   max logit difference {(lg - ref).abs().max():.2e}, top-1 {'same' if lg.argmax() == ref.argmax() else 'differs'}: {cs[i]}", flush=True)
print("== decode step at batch 1, ms", flush=True)
for c, v in zip(cs, T):
    print(f"   {statistics.median(v):.4f} ({statistics.median(a / b for a, b in zip(T[0], v)):.4f}x) {'now' if c is None else {k: z for k, z in c.items() if k != 'd'}}", flush=True)
print("B1DONE")
