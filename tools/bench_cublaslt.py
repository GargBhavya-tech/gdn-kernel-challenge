#!/usr/bin/env python3
"""Does PyTorch's cuBLAS call leave speed on the table? For every fp16 matmul shape the backbone gives to cuBLAS, time
every algorithm cuBLASLt offers (both weight layouts, row- and column-major descriptions, fp32 and fp16 accumulation)
against `x @ w` as the backbone runs it. Stand-alone: needs one GPU, PyTorch and the CUDA headers, no project files.

1. Screen every candidate briefly.  2. Re-time the best few, interleaved with PyTorch.  3. Confirm the winner alone
against PyTorch with fresh, interleaved samples: only this last number is reported, so picking a lucky sample does not help.
"""
import ctypes
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

import torch

CPP = r"""
#include <cublasLt.h>
#include <vector>
static cublasLtHandle_t H;
struct Cand { cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; size_t ws; int fp16; };
static std::vector<Cand> C;
#define CK(e) do { cublasStatus_t s_ = (e); if (s_ != CUBLAS_STATUS_SUCCESS) return -(int)s_ - 1000; } while (0)
extern "C" int lt_init() { CK(cublasLtCreate(&H)); return (int)cublasLtGetVersion(); }
extern "C" void lt_clear() { C.clear(); }            // descriptors are few and small: not freed
// y [R, O] = x [R, I] * w, all row-major in memory. wT = 1: w stored [I, O]; 0: stored [O, I]. Returns the number added.
extern "C" int lt_add(long R, long I, long O, int wT, int row, int fp16, long wsmax, int maxn) {
    Cand k{};
    k.fp16 = fp16;
    const cudaDataType h = CUDA_R_16F;
    CK(cublasLtMatmulDescCreate(&k.d, fp16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, fp16 ? CUDA_R_16F : CUDA_R_32F));
    cublasOperation_t t = CUBLAS_OP_T;
    if (row) {                                        // C = x w
        CK(cublasLtMatrixLayoutCreate(&k.a, h, R, I, I));
        CK(wT ? cublasLtMatrixLayoutCreate(&k.b, h, I, O, O) : cublasLtMatrixLayoutCreate(&k.b, h, O, I, I));
        CK(cublasLtMatrixLayoutCreate(&k.c, h, R, O, O));
        if (!wT) CK(cublasLtMatmulDescSetAttribute(k.d, CUBLASLT_MATMUL_DESC_TRANSB, &t, sizeof t));
        cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
        CK(cublasLtMatrixLayoutSetAttribute(k.a, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o));
        CK(cublasLtMatrixLayoutSetAttribute(k.b, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o));
        CK(cublasLtMatrixLayoutSetAttribute(k.c, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof o));
    } else {                                          // the same bytes seen column-major: C^T = w^T x^T
        CK(wT ? cublasLtMatrixLayoutCreate(&k.a, h, O, I, O) : cublasLtMatrixLayoutCreate(&k.a, h, I, O, I));
        CK(cublasLtMatrixLayoutCreate(&k.b, h, I, R, I));
        CK(cublasLtMatrixLayoutCreate(&k.c, h, O, R, O));
        if (!wT) CK(cublasLtMatmulDescSetAttribute(k.d, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t));
    }
    cublasLtMatmulPreference_t p;
    CK(cublasLtMatmulPreferenceCreate(&p));
    uint64_t w = (uint64_t)wsmax;
    CK(cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof w));
    std::vector<cublasLtMatmulHeuristicResult_t> r(maxn);
    int n = 0;
    cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(H, k.d, k.a, k.b, k.c, k.c, p, maxn, r.data(), &n);
    cublasLtMatmulPreferenceDestroy(p);
    if (s == CUBLAS_STATUS_NOT_SUPPORTED) return 0;
    CK(s);
    int added = 0;
    for (int i = 0; i < n; ++i)
        if (r[i].state == CUBLAS_STATUS_SUCCESS) { k.algo = r[i].algo; k.ws = r[i].workspaceSize; C.push_back(k); ++added; }
    return added;
}
extern "C" int lt_run(int i, const void* x, const void** ws_, int nw, int pos, void* y, void* ws, long wscap, int row, int reps, void* stream) {
    Cand& k = C[i];
    const float a = 1.f, b = 0.f;
    const unsigned short a16 = 0x3c00, b16 = 0;
    for (int r = 0; r < reps; ++r) {
        const void* w = ws_[(pos + r) % nw];         // a different matrix each time, as in the model: no L2 hits
        CK(cublasLtMatmul(H, k.d, k.fp16 ? (const void*)&a16 : &a, row ? x : w, k.a, row ? w : x, k.b,
                          k.fp16 ? (const void*)&b16 : &b, y, k.c, y, k.c, &k.algo, ws, (size_t)wscap, (cudaStream_t)stream));
    }
    return 0;
}
extern "C" void lt_info(int i, int* out) {            // algorithm id, split-K, tile code, workspace KB
    size_t n; int v;
    const cublasLtMatmulAlgoConfigAttributes_t at[3] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_TILE_ID};
    for (int j = 0; j < 3; ++j) {
        v = -1;
        cublasLtMatmulAlgoConfigGetAttribute(&C[i].algo, at[j], &v, sizeof v, &n);
        out[j] = v;
    }
    out[3] = (int)(C[i].ws >> 10);
}
"""


def build():
    """Compile against the CUDA headers, resolve the symbols from the cuBLASLt that PyTorch itself loaded."""
    a = torch.randn(64, 64, device="cuda").half()
    (a @ a).sum().item()
    libs = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libcublasLt.so" in line})
    if not libs:
        sys.exit("cuBLASLt is not loaded as a shared library by this PyTorch")
    ctypes.CDLL(libs[0], mode=ctypes.RTLD_GLOBAL)
    nvcc = os.path.realpath(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    incs = [os.path.join(os.path.dirname(os.path.dirname(nvcc)), "include"), "/usr/local/cuda/include", "/usr/include"]
    inc = next((i for i in incs if os.path.exists(os.path.join(i, "cublasLt.h"))), None)
    if inc is None:
        sys.exit(f"cublasLt.h not found in {incs}")
    d = tempfile.mkdtemp()
    src, so = os.path.join(d, "lt.cpp"), os.path.join(d, "lt.so")
    open(src, "w").write(CPP)
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", inc, "-o", so, src], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    lib = ctypes.CDLL(so)
    P, L, I = ctypes.c_void_p, ctypes.c_long, ctypes.c_int
    lib.lt_add.argtypes = [L, L, L, I, I, I, L, I]
    lib.lt_run.argtypes = [I, P, P, I, I, P, P, L, I, I, P]
    lib.lt_info.argtypes = [I, P]
    v = lib.lt_init()
    if v < 0:
        sys.exit(f"cublasLtCreate failed: {v}")
    print(f"   cuBLASLt {v} from {libs[0]}", flush=True)
    return lib


def gpu_ms(fn, reps):
    """GPU time per call of fn(n), which launches n calls. One extra call first, so the GPU is busy when the clock starts
    and the CPU's launch delay is not counted."""
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn(1)
    s.record()
    fn(reps)
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / reps


def interleaved(fns, rounds, reps):
    out = [[] for _ in fns]
    for r in range(rounds):
        order = range(len(fns)) if r % 2 == 0 else reversed(range(len(fns)))
        for i in order:
            out[i].append(gpu_ms(fns[i], reps))
    ms = [statistics.median(o) for o in out]          # ratios are taken within a round: the T4's clock drifts under load
    return ms, [statistics.median(a / b for a, b in zip(o, out[0])) for o in out]


def clocks():
    r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip().replace("\n", " ; ")


SHAPES = ((8224, 1024, 18, "GDN in"), (5120, 1024, 6, "attn in"), (7168, 1024, 24, "MLP up"), (1024, 3584, 24, "MLP down"),
          (1024, 2048, 24, "out proj"))
WSMAX = 64 << 20


def main():
    print(torch.cuda.get_device_name(0), "torch", torch.__version__, "| clocks", clocks(), flush=True)
    lib = build()
    stream = torch.cuda.current_stream().cuda_stream
    ws = torch.empty(WSMAX, dtype=torch.uint8, device="cuda")
    torch.manual_seed(0)
    totals = {}
    for R in (32, 4096):                              # decode at batch 32; prefill rows of both 1x4096 and 8x512
        tot = totals[R] = [0.0, 0.0, 0.0]
        for O, I, count, name in SHAPES:
            W = (torch.randn(O, I, device="cuda") * .02).half()
            w1 = W.t().contiguous()                   # `count` separate copies, one per layer, so that weights come from DRAM
            w = {0: [W.clone() for _ in range(count)], 1: [w1.clone() for _ in range(count)]}
            pw = {k: (ctypes.c_void_p * count)(*[t.data_ptr() for t in v]) for k, v in w.items()}
            pos = [0]
            x = torch.randn(R, I, device="cuda").half()
            y = torch.empty(R, O, device="cuda", dtype=torch.float16)
            ref = x.float() @ w1.float()
            lib.lt_clear()
            meta = []                                 # (w layout, row, fp16, index within its heuristic list)
            for fp16 in (0, 1):
                for wT in (1, 0):
                    for row in (0, 1):
                        n = lib.lt_add(R, I, O, wT, row, fp16, WSMAX, 300)
                        if n < 0:
                            print(f"   heuristic error {n} (wT {wT} row {row} fp16 {fp16})")
                        meta += [(wT, row, fp16, i) for i in range(max(n, 0))]

            def lt(i):
                wT, row, _, _ = meta[i]

                def f(reps):
                    e = lib.lt_run(i, x.data_ptr(), pw[wT], count, pos[0], y.data_ptr(), ws.data_ptr(), WSMAX, row, reps, stream)
                    pos[0] = (pos[0] + reps) % count
                    if e:
                        raise RuntimeError(f"cublasLtMatmul error {e}")
                return f

            def base(reps):
                for _ in range(reps):
                    torch.matmul(x, w[1][pos[0]], out=y)
                    pos[0] = (pos[0] + 1) % count

            def err():
                return ((y.float() - ref).norm() / ref.norm()).item()

            reps = max(12, count) if R == 32 else 3
            base(3)
            e0 = err()
            good, bad = [], 0
            for i in range(len(meta)):
                try:
                    y.zero_()
                    lt(i)(1)
                    e = err()
                    if not e < 5e-2:
                        bad += 1
                        continue
                    good.append((min(gpu_ms(lt(i), max(1, reps // 3)) for _ in range(3)), i, e))
                except RuntimeError:
                    bad += 1
            line = []
            t0 = None
            for fp16 in (0, 1):
                top = [(i, e) for _, i, e in sorted(g for g in good if meta[g[1]][2] == fp16)[:6]]
                if not top:
                    line.append("none")
                    tot[1 + fp16] = float("nan")
                    continue
                _, q = interleaved([base] + [lt(i) for i, _ in top], 12, reps)
                k = min(range(len(top)), key=lambda j: q[1 + j])
                i, e = top[k]
                (tb, tw), (_, q) = interleaved([base, lt(i)], 40, reps)                     # the reported, fresh measurement
                t0 = tb if t0 is None else t0
                info = (ctypes.c_int * 4)()
                lib.lt_info(i, info)
                wT, row, _, rank = meta[i]
                tot[1 + fp16] += t0 * min(1.0, q) * count                         # keep PyTorch's call where it wins
                line.append(f"{tw:.4f} ms ({1 / q:.3f}x, err {e:.1e}, {'[I,O]' if wT else '[O,I]'} {'row' if row else 'col'}"
                            f" rank {rank} algo {info[0]} splitK {info[1]} tile {info[2]} ws {info[3]}K)")
            tot[0] += t0 * count
            print(f"   rows {R} {name} {O}x{I}: PyTorch {t0:.4f} ms (err {e0:.1e}) | best fp32-sum {line[0]} | best fp16-sum {line[1]}"
                  f" | {len(good)} candidates, {bad} rejected", flush=True)
            del W, w, x, y, ref
        a, b, c = tot
        print(f"   LAYER MATMULS rows {R}: PyTorch {a:.2f} ms | tuned, fp32 sums {b:.2f} ms ({a / b:.3f}x) | tuned, fp16 sums {c:.2f} ms"
              f" ({a / c:.3f}x) | clocks {clocks()}", flush=True)
    # what it would mean end to end: the four scenarios weigh equally (geometric mean)
    # (scenario ms, ms of it in these matmuls: profile for prefill, stand-alone timings for decode, rows)
    now = {"prefill 1x4096": (330.87, 131., 4096), "prefill 8x512": (268.43, 131., 4096), "decode b32": (10.12, 4.9, 32)}
    for j, label in ((1, "fp32 sums"), (2, "fp16 sums")):
        g, parts = 1.0, []
        for k, (ms, mm, R) in now.items():
            r = ms / (ms - mm * (1 - totals[R][j] / totals[R][0]))
            g *= r
            parts.append(f"{k} {r:.3f}x")
        print(f"   PROJECTED with {label}: {', '.join(parts)}; end to end 9.06x -> {9.06 * g ** .25:.2f}x", flush=True)
    print("LTDONE", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
