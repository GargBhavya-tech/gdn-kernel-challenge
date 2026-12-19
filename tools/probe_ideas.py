#!/usr/bin/env python3
"""Screens ideas on the GPU before any kernel is written: speed limits first, then accuracy with simulated number formats.
    python tools/probe_ideas.py [speed] [prefill] [decode]
The accuracy of prefill is measured at EVERY prompt position, not only the last one: the official check averages one prefill
position with many decode positions, which would hide a bad prefill."""
import ctypes
import os
import statistics
import sys
import tempfile

sys.path[:0] = [".", "tools", "my_submission"]
import torch
import torch.nn.functional as F

import bench_cublaslt as LT
import gpu_audit as A
from gdnbench import baseline_slots, load_dims, load_submission, model_path
from gdnbench.backbone import SlotBackbone
from gdnbench.cuda import load_cuda
from gdnbench.e2e_bench import check_top1, make_test_set
from gdnbench.weights import load_weights

torch.set_grad_enabled(False)
WHAT = sys.argv[1:] or ["speed", "prefill", "decode"]
E4 = torch.float8_e4m3fn
BF = torch.bfloat16
sub = load_submission("my_submission")
import gdn_lib as G

path = model_path()
dims, W = load_dims(path), load_weights(path)
base = SlotBackbone(W, dims, baseline_slots()) if "decode" in WHAT else None
bb = A.make(sub, W, dims)
CLS = type(bb)
LIN = CLS._linear


def gpu_ms(fn, n=15):
    def one():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        return s.elapsed_time(e)
    one(); one()
    return statistics.median(one() for _ in range(n))


# ---------------------------------------------------------------- speed limits
BW = r"""
#include <cstdint>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {       // every thread 16 bytes, warps 512 in a row
    unsigned a = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}
__global__ void cp(const uint4* __restrict__ p, uint4* __restrict__ q, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) q[i] = p[i];
}
__global__ void rw(uint4* p, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = p[i]; v.x ^= 1u; p[i] = v; }
}
extern "C" void go(int k, void* p, void* q, size_t n, int blocks, void* s) {
    cudaStream_t st = (cudaStream_t)s;
    if (k == 0) rd<<<blocks, 256, 0, st>>>((const uint4*)p, n, (unsigned*)q);
    if (k == 1) cp<<<blocks, 256, 0, st>>>((const uint4*)p, (uint4*)q, n);
    if (k == 2) rw<<<blocks, 256, 0, st>>>((uint4*)p, n);
}
"""


def speed():
    d = tempfile.mkdtemp()
    open(os.path.join(d, "bw.cu"), "w").write(BW)
    lib = load_cuda([os.path.join(d, "bw.cu")], "bw")
    P = ctypes.c_void_p
    lib.go.argtypes = [ctypes.c_int, P, P, ctypes.c_size_t, ctypes.c_int, P]
    a, b = (torch.zeros(1 << 29, dtype=torch.uint8, device="cuda") for _ in range(2))
    st = torch.cuda.current_stream().cuda_stream
    for k, name, f in ((0, "read", 1), (1, "copy", 2), (2, "update in place", 2)):
        r = []
        for blocks in (232, 464, 4096, 1 << 17):
            ms = gpu_ms(lambda: lib.go(k, a.data_ptr(), b.data_ptr(), a.numel() // 16, blocks, st), 7)
            r.append(f"{blocks} blocks {a.numel() * f / ms / 1e6:.0f}")
        print(f"   bandwidth, {name}, GB/s: " + ", ".join(r), flush=True)
    del a, b
    # MLP and GDN projection on slices of the rows, reusing one buffer, so that intermediates stay in the L2 cache
    n = torch.randn(4096, 1024, device="cuda").to(BF)
    for c in (4096, 2048, 1024, 512, 256):
        def mlp():
            for L in bb.layers:
                for i in range(0, 4096, c):
                    bb._mlp(L, n[i:i + c])
        def proj():
            for L in bb.layers:
                for i in range(0, 4096, c):
                    LIN(bb, n[i:i + c], L["proj"])
        torch.cuda.empty_cache()
        print(f"   slices of {c} rows: 24 MLPs {gpu_ms(mlp, 7):.2f} ms, 24 input projections {gpu_ms(proj, 7):.2f} ms", flush=True)
    # FP8 through cuBLASLt against bf16 through PyTorch
    src = LT.CPP.replace("const cudaDataType h = CUDA_R_16F;",
                         "const cudaDataType h = CUDA_R_8F_E4M3, hc = fp16 ? CUDA_R_32F : CUDA_R_16BF; fp16 = 0; k.fp16 = 0;")
    for s in ("&k.c, h,",):
        assert s in src
        src = src.replace(s, "&k.c, hc,")
    LT.CPP = src
    lt = LT.build()
    ws = torch.empty(LT.WSMAX, dtype=torch.uint8, device="cuda")
    for O, I, count, name in LT.SHAPES:
        R = 4096
        x, w = torch.randn(R, I, device="cuda"), torch.randn(O, I, device="cuda")
        x8, wo = x.to(E4), w.to(E4)
        wi = wo.t().contiguous()
        ref = x8.float() @ wo.float().t()
        xb, wb = x.to(BF), w.t().contiguous().to(BF)
        t0 = gpu_ms(lambda: xb @ wb)
        best = []
        for f32 in (0, 1):
            y = torch.empty(R, O, device="cuda", dtype=torch.float32 if f32 else BF)
            lt.lt_clear()
            meta = []
            for wT in (0, 1):
                for row in (0, 1):
                    k = lt.lt_add(R, I, O, wT, row, f32, LT.WSMAX, 60)
                    if k < 0:
                        print(f"      heuristic error {k}: wT {wT} row {row} f32 {f32}")
                    meta += [(wT, row)] * max(k, 0)
            for i, (wT, row) in enumerate(meta):
                pw = (ctypes.c_void_p * 1)((wi if wT else wo).data_ptr())
                def go():
                    e = lt.lt_run(i, x8.data_ptr(), pw, 1, 0, y.data_ptr(), ws.data_ptr(), LT.WSMAX, row, 1, st)
                    assert e == 0, e
                try:
                    y.zero_(); go()
                    err = ((y.float() - ref).norm() / ref.norm()).item()
                    if err < 2e-2:
                        best.append((gpu_ms(go, 5), "fp32" if f32 else "bf16", wT, row, err))
                except AssertionError:
                    pass
        best.sort()
        print(f"   {name} {O}x{I}, 4096 rows: bf16 PyTorch {t0:.3f} ms ({2 * R * O * I / t0 / 1e9:.0f} TFLOP/s) | FP8 cuBLASLt "
              + (f"{best[0][0]:.3f} ms ({t0 / best[0][0]:.2f}x) out {best[0][1]} wT {best[0][2]} row {best[0][3]} err {best[0][4]:.1e}"
                 if best else "none") + f" | {len(best)} usable", flush=True)


# ---------------------------------------------------------------- simulated formats
def fp8(x, dim=-1):
    s = x.abs().amax(dim, keepdim=True).clamp(min=1e-20) / 240
    return (x / s).clamp(-448, 448).to(E4).to(x.dtype) * s


def i8(x, g=0, bits=8):
    """signed integers, one scale per group of g entries of the last axis"""
    lv = 2 ** (bits - 1) - 1
    y = x.reshape(*x.shape[:-1], -1, g or x.shape[-1])
    s = (y.abs().amax(-1, keepdim=True) / lv).to(BF).to(x.dtype).clamp(min=1e-20)
    return ((y / s).round().clamp(-lv, lv) * s).reshape(x.shape)


def weight(w, oi, f):
    z = (w if oi else w.t()).float()
    z = f(z)
    return (z if oi else z.t()).contiguous()


def all_logits(toks):
    """next-token logits of our prefill at every position (fp32 head, so head rounding does not blur the comparison)"""
    keep = {}
    orig = CLS._add_norm
    def spy(self, h, x, w):
        n = orig(self, h, x, w); keep["n"] = n
        return n
    CLS._add_norm = spy
    try:
        for row in toks:
            bb.prefill(row[None], row.numel())
            yield keep["n"][0]
    finally:
        CLS._add_norm = orig


def prefill_acc():
    tok = A.long_tokens(None, 300000)
    toks = torch.as_tensor(tok[:16 * 1024], device="cuda").view(16, 1024).long()
    E = bb.embed.float()
    ref = [h.clone() for h in all_logits(toks)]
    kinds = {}
    for L in bb.layers:
        for k in ("proj", "out", "mlp", "down"):
            kinds[id(L[k])] = k

    def run(name, fw, fx, only=None):
        cache = {}
        def lin(self, x, w):
            k = kinds.get(id(w))
            if x.dim() != 3 or k is None or (only and k not in only):
                return LIN(self, x, w)
            oi = w.shape[1] == x.shape[-1]
            if id(w) not in cache:
                cache[id(w)] = weight(w, oi, fw)
            q = fx(x.float())
            return (q @ cache[id(w)].t() if oi else q @ cache[id(w)]).to(BF)
        CLS._linear = lin
        try:
            top = kl = n = 0
            for h, r in zip(all_logits(toks), ref):
                a, b = (r.float() @ E).log_softmax(-1), (h.float() @ E).log_softmax(-1)
                top += (a.argmax(-1) == b.argmax(-1)).sum().item(); n += a.shape[0]
                kl += (a.exp() * (a - b)).sum(-1).sum().item()
        finally:
            CLS._linear = LIN
        print(f"   prefill {name:<46} strict top-1 {top / n:.4f}  KL {kl / n:.2e}  ({n} positions)", flush=True)
    idt = lambda z: z
    print("   (reference: our own bf16 prefill)")
    run("fp32 matmuls (noise floor)", idt, idt)
    run("W fp8, x bf16", fp8, idt)
    run("W int8 per 64, x bf16", lambda z: i8(z, 64), idt)
    run("W bf16, x fp8", idt, fp8)
    run("W fp8, x fp8", fp8, fp8)
    run("W int8 per 64, x fp8", lambda z: i8(z, 64), fp8)
    run("W int8 per row, x int8 per token", i8, i8)
    for g in (32, 64, 128, 256):
        run(f"W int8 per {g}, x int8 per {g}", lambda z: i8(z, g), lambda z: i8(z, g))
    for only in (("mlp", "down"), ("proj", "out"), ("mlp",), ("down",), ("proj",), ("out",)):
        run(f"W, x int8 per 64, only {'+'.join(only)}", lambda z: i8(z, 64), lambda z: i8(z, 64), only)


def decode_acc():
    tok = A.long_tokens(None, 300000)
    def sets(cfg, seed):
        return [(torch.tensor(b["prompt"], device="cuda"), torch.tensor(b["continuation"], device="cuda"))
                for b in make_test_set([tok], cfg, seed=seed)["batches"]]
    small = sets([(1, 64, 128)] * 8 + [(1, 512, 128)] * 8 + [(2, 256, 128)] * 8, 5)
    big = sets([(8, 256, 64)] * 3 + [(32, 256, 64)] * 2 + [(64, 64, 64)] * 2, 31)
    def report(name, ts):
        bb._drop_state()
        r = check_top1(base, bb, ts, dims.vocab)
        print(f"   decode {name:<52} top-1 {r['top1']:.4f} ({r['mismatches']} of {r['positions']}) KL {r['kl_mean']:.2e}", flush=True)
    report("as it is, batch 1-2", small)
    E = bb.embed
    for bits, g, K in ((4, 64, 0), (4, 64, 64), (4, 64, 512), (4, 32, 64), (4, 32, 512), (3, 32, 512)):
        Eq = torch.cat([i8(c.float(), g, bits) for c in E.t().split(16384)]).half().t().contiguous()
        def lin(self, x, w):
            if w is not E or x.dim() != 2:
                return LIN(self, x, w)
            y = (x.float() @ Eq.float()).half()
            if K:
                full = LIN(self, x, w)
                ix = y.topk(K, dim=-1).indices
                y = y.scatter(-1, ix, full.gather(-1, ix))
            return y
        CLS._linear = lin
        report(f"LM head int{bits} per {g}, best {K} again in int8", small)
        CLS._linear = LIN
    report("as it is, batch 8-64", big)
    AD = CLS._attn_decode
    for g in (256, 64):
        def ad(self, i, L, n, st, hide):
            k, v = st.k, st.v
            # the new token's key is written by _attn_qkv into the real cache, so quantize a view right before the reads
            class Q(dict):
                pass
            orig = CLS._attn_qkv
            def qkv(self2, L2, n2, kc, vc, T, pos):
                r = orig(self2, L2, n2, kc, vc, T, pos)
                st.k, st.v = {**k, i: i8(kc.float(), g).to(kc.dtype)}, {**v, i: i8(vc.float(), g).to(vc.dtype)}
                return r
            CLS._attn_qkv = qkv
            try:
                return AD(self, i, L, n, st, hide)
            finally:
                CLS._attn_qkv = orig
                st.k, st.v = k, v
        CLS._attn_decode = ad
        report(f"key/value cache int8 per {g}, batch 8-64", big)
        report(f"key/value cache int8 per {g}, batch 1-2", small)
        CLS._attn_decode = AD


print(torch.cuda.get_device_name(0), LT.clocks(), flush=True)
for w in WHAT:
    print("==", w, flush=True)
    {"speed": speed, "prefill": prefill_acc, "decode": decode_acc}[w]()
print("PROBEDONE", LT.clocks())
