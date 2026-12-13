
// ================================================================== batch-1 gemv8 with fused neighbours (gemv8f)
// Appended to gdn_kernels.cu; same int8 weights and layout as gemv8, one row of x. The first weights are requested before
// anything else, so memory is busy while x is prepared.
//   S     warps that share a tile of 32 outputs (each takes 1/S of the inputs), TP tiles per block, G groups of 64 inputs
//         per round of loads
//   PRE   x is not read but computed: hout = h + xr, x = norm(hout) * (1 + nw), as add_norm does (I = 1024). Every block
//         computes it, block 0 writes hout. xr: null, fp16/bf16 (npx = 0), or npx rows of fp32 partial sums
//   POST  0: y = W x   1: y = silu(gate) * up, as swiglu does, from W's two output halves   2: fp32 partial sums,
//         P blocks per tile with 1/P of the inputs each; the next kernel's PRE adds them
template <int F> __device__ __forceinline__ u16 store1(float f) { return F ? __half_as_ushort(__float2half(f)) : to_bf16(f); }

template <int F, int S, int TP, int G, int PRE, int POST>
__global__ void gemv8f_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u16* __restrict__ x,
                              const u64* __restrict__ h, const void* __restrict__ xr, const u64* __restrict__ nw,
                              u64* __restrict__ hout, void* __restrict__ y, int I, int O, int P, int npx, float eps) {
    extern __shared__ float4 xsf[];
    __shared__ float sum[TP][S][32];
    const int t = threadIdx.x, lane = t & 31, seg = (t >> 5) % S, tp = (t >> 5) / S;
    const int tb = blockIdx.x / P, part = blockIdx.x % P;
    const int tile = POST == 1 ? tb + tp * (O / 64) : tb * TP + tp;
    const int Gp = I / 64 / P, Gs = Gp / S, gp = part * Gp, g0 = gp + seg * Gs;
    const bool on = tile * 32 < O;
    const uint4* wp = w + (size_t)tile * (I / 16) * 32 + lane;
    const u16* sp = s + (size_t)tile * (I / 64) * 32 + lane;
    uint4 p[4 * G];
    u16 sc[G];
    if (on) {
#pragma unroll
        for (int k = 0; k < 4 * G; ++k) p[k] = wp[(g0 * 4 + k) * 32];
#pragma unroll
        for (int k = 0; k < G; ++k) sc[k] = sp[(g0 + k) * 32];
    }
    if (PRE) {
        __shared__ float pt[8];
        constexpr int N = 32 * S * TP, R = PRE ? (256 + N - 1) / N : 1;      // N = 64, 128 or 256 threads
        float hf[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = r * N + t;
            if (j >= 256) break;
            unpack4(h[j], hf[r]);
            if (xr) {
                float xf[4];
                if (npx) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) xf[i] = 0.f;
                    for (int q = 0; q < npx; ++q) {
                        const float4 v = ((const float4*)xr)[q * 256 + j];
                        xf[0] += v.x; xf[1] += v.y; xf[2] += v.z; xf[3] += v.w;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) xf[i] = load1<F>(store1<F>(xf[i]));
                } else unpack4(as_bf16<F>(((const u64*)xr)[j]), xf);
#pragma unroll
                for (int i = 0; i < 4; ++i) hf[r][i] += xf[i];
                const u64 nh = pack4(hf[r]);
                if (blockIdx.x == 0) hout[j] = nh;
                unpack4(nh, hf[r]);
            }
            const float ss = warp_sum(hf[r][0] * hf[r][0] + hf[r][1] * hf[r][1] + hf[r][2] * hf[r][2] + hf[r][3] * hf[r][3]);
            if (lane == 0) pt[j >> 5] = ss;
        }
        __syncthreads();
        float all = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) all += pt[i];
        const float inv = rsqrtf(all * (1.f / 1024.f) + eps);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float wf[4], o[4];
            if (r * N + t >= 256) break;
            unpack4(nw[r * N + t], wf);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[i] = bf_lo(to_bf16(hf[r][i] * inv * (1.f + wf[i])));
                if (F) o[i] = __half2float(__float2half(o[i]));
            }
            xsf[r * N + t] = make_float4(o[0], o[1], o[2], o[3]);
        }
    } else {
        const u64* x4 = (const u64*)x + gp * 16;
        for (int i = t; i < Gp * 16; i += blockDim.x) {
            const u64 v = x4[i];
            const u32 lo = (u32)v, hi = (u32)(v >> 32);
            xsf[i] = F ? make_float4(half_bits(lo & 0xffffu), half_bits(lo >> 16), half_bits(hi & 0xffffu), half_bits(hi >> 16))
                      : make_float4(bf_lo(lo), bf_hi(lo), bf_lo(hi), bf_hi(hi));
        }
    }
    __syncthreads();
    float acc = 0.f;
    if (on)
        for (int g = g0;;) {
#pragma unroll
            for (int k = 0; k < G; ++k) {
                float a = 0.f;
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    const uint4 q4 = p[k * 4 + m / 4];
                    const u32 z = m % 4 == 0 ? q4.x : m % 4 == 1 ? q4.y : m % 4 == 2 ? q4.z : q4.w;
                    const float4 v = xsf[(g - gp + k) * 16 + m];
                    a += (float)(signed char)z * v.x;
                    a += (float)(signed char)(z >> 8) * v.y;
                    a += (float)(signed char)(z >> 16) * v.z;
                    a += (float)(signed char)(z >> 24) * v.w;
                }
                acc += bf_lo(sc[k]) * a;
            }
            g += G;
            if (g >= g0 + Gs) break;
#pragma unroll
            for (int k = 0; k < 4 * G; ++k) p[k] = wp[(g * 4 + k) * 32];
#pragma unroll
            for (int k = 0; k < G; ++k) sc[k] = sp[(g + k) * 32];
        }
    if (S > 1 || POST == 1) {
        sum[tp][seg][lane] = acc;
        __syncthreads();
        if (seg) return;
        acc = sum[tp][0][lane];
#pragma unroll
        for (int i = 1; i < S; ++i) acc += sum[tp][i][lane];
    }
    if (!on) return;
    if (POST == 1) {
        if (tp) return;
        float up = sum[1 % TP][0][lane];
#pragma unroll
        for (int i = 1; i < S; ++i) up += sum[1 % TP][i][lane];
        const float o = bf_lo(to_bf16(silu(load1<F>(store1<F>(acc))))) * load1<F>(store1<F>(up));
        const float b = bf_lo(to_bf16(o));
        ((u16*)y)[tile * 32 + lane] = store1<F>(b);
    } else if (POST == 2) ((float*)y)[(size_t)part * O + tile * 32 + lane] = acc;
    else ((u16*)y)[tile * 32 + lane] = store1<F>(acc);
}

#define GF(F, S, TP, G, PRE, POST, GRID)                                                                               \
    gemv8f_kernel<F, S, TP, G, PRE, POST><<<GRID, 32 * S * TP, (size_t)I / P * sizeof(float), (cudaStream_t)stream>>>(   \
        (const uint4*)w, (const u16*)s, (const u16*)x, (const u64*)h, xr, (const u64*)nw, (u64*)hout, y, I, O, P, npx, eps)
#define GFV(id, S, TP, G, PRE, POST, GRID)                                                                             \
    case id: if (fmt) GF(1, S, TP, G, PRE, POST, GRID); else GF(0, S, TP, G, PRE, POST, GRID); break;

// plain y = W x: var picks the shape of the work; P > 1 writes P rows of fp32 partial sums
extern "C" int gemv8v_launch(const void* w, const void* s, const void* x, void* y, int I, int O, int P, int var, int fmt,
                             void* stream) {
    const void *h = nullptr, *xr = nullptr, *nw = nullptr;
    void* hout = nullptr;
    const int npx = 0, T = O / 32;
    const float eps = 0.f;
    if (P == 1) switch (var) {
        GFV(0, 1, 4, 4, 0, 0, (T + 3) / 4)
        GFV(1, 1, 8, 4, 0, 0, (T + 7) / 8)
        GFV(2, 2, 2, 4, 0, 0, (T + 1) / 2)
        GFV(3, 4, 1, 4, 0, 0, T)
        GFV(4, 4, 1, 2, 0, 0, T)
        GFV(5, 8, 1, 1, 0, 0, T)
        GFV(6, 16, 1, 1, 0, 0, T)
        GFV(7, 8, 1, 2, 0, 0, T)
        default: return (int)cudaErrorInvalidValue;
    } else switch (var) {
        GFV(0, 1, 1, 2, 0, 2, T * P)
        GFV(1, 2, 1, 2, 0, 2, T * P)
        GFV(2, 2, 1, 1, 0, 2, T * P)
        GFV(3, 4, 1, 1, 0, 2, T * P)
        default: return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

// I = 1024, x from the residual h (PRE); post = 1: with swiglu
extern "C" int gemv8f_launch(const void* w, const void* s, const void* h, const void* xr, const void* nw, void* hout, void* y,
                             int O, int npx, int post, int var, float eps, int fmt, void* stream) {
    const void* x = nullptr;
    const int I = 1024, P = 1, T = O / 32;
    if (post) switch (var) {
        GFV(0, 1, 2, 4, 1, 1, T / 2)
        GFV(1, 2, 2, 4, 1, 1, T / 2)
        GFV(2, 4, 2, 2, 1, 1, T / 2)
        GFV(3, 8, 2, 1, 1, 1, T / 2)
        default: return (int)cudaErrorInvalidValue;
    } else switch (var) {
        GFV(0, 1, 4, 4, 1, 0, (T + 3) / 4)
        GFV(1, 2, 2, 4, 1, 0, (T + 1) / 2)
        GFV(2, 4, 1, 2, 1, 0, T)
        GFV(3, 8, 1, 1, 1, 0, T)
        default: return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}
#undef GF
#undef GFV
