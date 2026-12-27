// CUDA kernels for the five Gated DeltaNet slots of Qwen3.5-0.8B.
// Fixed sizes: H = 16 heads, D = 128, C = 3*H*D = 6144 channels, K = 4. bf16 in/out. Arithmetic is fp32, except in the
// tensor-core (mma) kernels: their operands are bf16 or fp16 and their sums fp32.
//
// Kernels marked template <int F> are shared with the backbone, where projections are fused and may be computed in fp16
// on GPUs without native bf16 (F = 1; F = 0 is bf16). fp16 values are rounded to bf16 on load, so the arithmetic that
// follows is the same; the stride arguments let them read q/k/v, z, a and b out of one fused projection row.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

typedef unsigned long long u64;      // four packed bf16 values
typedef unsigned int u32;
typedef unsigned short u16;

constexpr int H = 16, D = 128;
constexpr int ROW4 = 1536;           // C / 4: packed groups of four channels in one token's qkv row
constexpr int HEAD4 = 32;            // D / 4
constexpr int K_OFF4 = 512, V_OFF = 4096;
constexpr float L2_EPS = 1e-6f;
constexpr float Q_SCALE = 0.08838834764831845f;   // 128^-0.5

// ------------------------------------------------------------------------------------------------ helpers
__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }

__device__ __forceinline__ void unpack4(u64 p, float* f) {
    const u32 lo = (u32)p, hi = (u32)(p >> 32);
    f[0] = bf_lo(lo); f[1] = bf_hi(lo); f[2] = bf_lo(hi); f[3] = bf_hi(hi);
}

__device__ __forceinline__ u16 to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16(f)); }

__device__ __forceinline__ u64 pack4(const float* f) {
    const u32 lo = (u32)to_bf16(f[0]) | ((u32)to_bf16(f[1]) << 16);
    const u32 hi = (u32)to_bf16(f[2]) | ((u32)to_bf16(f[3]) << 16);
    return (u64)lo | ((u64)hi << 32);
}

// F = 1: four fp16 -> four bf16, and (pack_mm) four floats -> bf16 rounding -> fp16
__device__ __forceinline__ float half_bits(u32 x) { return __half2float(__ushort_as_half((u16)x)); }

template <int F> __device__ __forceinline__ u64 as_bf16(u64 p) {
    if (F == 0) return p;
    const u32 lo = (u32)p, hi = (u32)(p >> 32);
    const float f[4] = {half_bits(lo & 0xffffu), half_bits(lo >> 16), half_bits(hi & 0xffffu), half_bits(hi >> 16)};
    return pack4(f);
}

template <int F> __device__ __forceinline__ float load1(u16 x) { return F ? bf_lo(to_bf16(half_bits(x))) : bf_lo(x); }

template <int F> __device__ __forceinline__ u64 pack_mm(const float* f) {
    const u64 b = pack4(f);
    if (F == 0) return b;
    float g[4];
    unpack4(b, g);
    u32 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __half_as_ushort(__float2half(g[i]));
    return (u64)(h[0] | (h[1] << 16)) | ((u64)(h[2] | (h[3] << 16)) << 32);
}

__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

// ------------------------------------------------------------------------------------------------ conv1d_decode
// One thread per four channels. A channel's state is 4 bf16 = 64 bits, so shift-and-append is a 64-bit funnel shift.
template <int F>
__global__ void conv1d_decode_kernel(const u64* __restrict__ x, uint4* __restrict__ state, const uint4* __restrict__ w,
                                     u64* __restrict__ y, int n, int xs4) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int cg = id % ROW4;
    const u64 xp = as_bf16<F>(x[(size_t)(id / ROW4) * xs4 + cg]);
    const u32 xlo = (u32)xp, xhi = (u32)(xp >> 32);
    const u32 xs[4] = {xlo & 0xffffu, xlo >> 16, xhi & 0xffffu, xhi >> 16};
    const uint4 s[2] = {state[2 * id], state[2 * id + 1]};
    const uint4 ww[2] = {w[2 * cg], w[2 * cg + 1]};
    uint4 ns[2];
    float out[4];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const u32 a0 = (s[p].x >> 16) | (s[p].y << 16), a1 = (s[p].y >> 16) | (xs[2 * p] << 16);
        const u32 b0 = (s[p].z >> 16) | (s[p].w << 16), b1 = (s[p].w >> 16) | (xs[2 * p + 1] << 16);
        ns[p] = make_uint4(a0, a1, b0, b1);
        out[2 * p] = silu(bf_lo(ww[p].x) * bf_lo(a0) + bf_hi(ww[p].x) * bf_hi(a0) +
                          bf_lo(ww[p].y) * bf_lo(a1) + bf_hi(ww[p].y) * bf_hi(a1));
        out[2 * p + 1] = silu(bf_lo(ww[p].z) * bf_lo(b0) + bf_hi(ww[p].z) * bf_hi(b0) +
                              bf_lo(ww[p].w) * bf_lo(b1) + bf_hi(ww[p].w) * bf_hi(b1));
    }
    state[2 * id] = ns[0];
    state[2 * id + 1] = ns[1];
    y[id] = pack4(out);
}

// ------------------------------------------------------------------------------------------------ conv1d_prefill
// A block owns 512 channels x CONV_TT tokens; each thread slides a 3-token window down the time axis for four
// channels, so every input is read once (plus 3 warm-up rows per tile). The last tile also emits conv_state.
constexpr int CONV_TT = 64, CONV_U = 8;

template <int F>
__global__ void conv1d_prefill_kernel(const u64* __restrict__ x, const uint4* __restrict__ w, u64* __restrict__ y,
                                      uint4* __restrict__ state, int T, int xs4, int warm) {
    const int cg = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.z, ts = blockIdx.y * CONV_TT;
    const int te = min(ts + CONV_TT, T);
    const u64* xp = x + (size_t)b * T * xs4 + cg;
    u64* yp = y + (size_t)b * T * ROW4 + cg;
    const uint4 w0 = w[2 * cg], w1 = w[2 * cg + 1];
    const float wf[4][4] = {{bf_lo(w0.x), bf_hi(w0.x), bf_lo(w0.y), bf_hi(w0.y)},
                            {bf_lo(w0.z), bf_hi(w0.z), bf_lo(w0.w), bf_hi(w0.w)},
                            {bf_lo(w1.x), bf_hi(w1.x), bf_lo(w1.y), bf_hi(w1.y)},
                            {bf_lo(w1.z), bf_hi(w1.z), bf_lo(w1.w), bf_hi(w1.w)}};
    u64 p[CONV_U + 3];                           // p[i..i+3] are the four inputs of output i
    p[0] = p[1] = p[2] = 0;
    if (ts > 0 || warm) {                        // warm: x continues a sequence, its last 3 inputs are in front of it
        
#pragma unroll
        for (int i = 0; i < 3; ++i) p[i] = as_bf16<F>(xp[(size_t)(ts - 3 + i) * xs4]);
    }
    u64 l0 = 0, l1 = 0, l2 = 0, l3 = 0;
    for (int t = ts; t < te; t += CONV_U) {
#pragma unroll
        for (int i = 0; i < CONV_U; ++i) p[3 + i] = t + i < te ? as_bf16<F>(xp[(size_t)(t + i) * xs4]) : 0ull;
        float f[CONV_U + 3][4];
#pragma unroll
        for (int i = 0; i < CONV_U + 3; ++i) unpack4(p[i], f[i]);
#pragma unroll
        for (int i = 0; i < CONV_U; ++i) {
            if (t + i < te) {
                float o[4];
#pragma unroll
                for (int m = 0; m < 4; ++m)
                    o[m] = silu(wf[m][0] * f[i][m] + wf[m][1] * f[i + 1][m] + wf[m][2] * f[i + 2][m] + wf[m][3] * f[i + 3][m]);
                yp[(size_t)(t + i) * ROW4] = pack4(o);
            }
            if (t + i == T - 1) { l0 = p[i]; l1 = p[i + 1]; l2 = p[i + 2]; l3 = p[i + 3]; }
        }
        p[0] = p[CONV_U]; p[1] = p[CONV_U + 1]; p[2] = p[CONV_U + 2];
    }
    if (te == T) {                               // transpose the last four inputs: state[b, c, j] = x[b, T-4+j, c]
        const u32 a[4] = {(u32)l0, (u32)l1, (u32)l2, (u32)l3};
        const u32 c[4] = {(u32)(l0 >> 32), (u32)(l1 >> 32), (u32)(l2 >> 32), (u32)(l3 >> 32)};
        uint4* sp = state + 2 * ((size_t)b * ROW4 + cg);
        sp[0] = make_uint4((a[0] & 0xffffu) | (a[1] << 16), (a[2] & 0xffffu) | (a[3] << 16),
                           (a[0] >> 16) | (a[1] & 0xffff0000u), (a[2] >> 16) | (a[3] & 0xffff0000u));
        sp[1] = make_uint4((c[0] & 0xffffu) | (c[1] << 16), (c[2] & 0xffffu) | (c[3] << 16),
                           (c[0] >> 16) | (c[1] & 0xffff0000u), (c[2] >> 16) | (c[3] & 0xffff0000u));
    }
}

// ------------------------------------------------------------------------------------------------ gated_rmsnorm
constexpr int NORM_R = 4;                        // rows per warp, all loads issued up front

template <int F>
__global__ void gated_rmsnorm_kernel(const u64* __restrict__ x, const u64* __restrict__ z, const float4* __restrict__ w,
                                     u64* __restrict__ y, int n_rows, float eps, int zs4) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * NORM_R;
    if (row0 >= n_rows) return;
    const float4 wv = w[lane];
    const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
    u64 xp[NORM_R], zp[NORM_R];
#pragma unroll
    for (int r = 0; r < NORM_R; ++r)
        if (row0 + r < n_rows) {
            xp[r] = x[(size_t)(row0 + r) * HEAD4 + lane];
            zp[r] = as_bf16<F>(z[(size_t)((row0 + r) / H) * zs4 + ((row0 + r) % H) * HEAD4 + lane]);
        }
#pragma unroll
    for (int r = 0; r < NORM_R; ++r)
        if (row0 + r < n_rows) {
            float xf[4], zf[4], o[4];
            unpack4(xp[r], xf);
            unpack4(zp[r], zf);
            const float ss = warp_sum(xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3]);
            const float inv = rsqrtf(ss * (1.f / D) + eps);
#pragma unroll
            for (int m = 0; m < 4; ++m) o[m] = wf[m] * (xf[m] * inv) * silu(zf[m]);
            y[(size_t)(row0 + r) * HEAD4 + lane] = pack_mm<F>(o);
        }
}

// ------------------------------------------------------------------------------------------------ gdn_decode
// One block per head, one thread per value column. The thread keeps its whole 128-entry state column in registers,
// so the state is read once and written once: with o = d S^T q + delta (k.q), both products use the old state.
template <int F>
__global__ void gdn_decode_kernel(const u16* __restrict__ qkv, const u16* __restrict__ a, const u16* __restrict__ b,
                                  const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ S,
                                  u16* __restrict__ o, int as) {
    __shared__ float sq[D], sk[D];
    __shared__ float4 part[4];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const size_t idx = blockIdx.x;
    const int h = (int)(idx % H);
    const size_t bi = idx / H;
    const u16* row = qkv + bi * 6144 + h * D + t;
    float* sp = S + idx * D * D + t;

    float s[D];
#pragma unroll
    for (int i = 0; i < D; ++i) s[i] = sp[i * D];
    const float q = bf_lo(row[0]), k = bf_lo(row[2048]), v = bf_lo(row[4096]);
    sq[t] = q;
    sk[t] = k;
    const float qq = warp_sum(q * q), kk = warp_sum(k * k), qk = warp_sum(q * k);
    if (lane == 0) part[warp] = make_float4(qq, kk, qk, 0.f);
    __syncthreads();

    const float rq = rsqrtf(part[0].x + part[1].x + part[2].x + part[3].x + L2_EPS) * Q_SCALE;
    const float rk = rsqrtf(part[0].y + part[1].y + part[2].y + part[3].y + L2_EPS);
    const float kq = (part[0].z + part[1].z + part[2].z + part[3].z) * rq * rk;
    const float d = expf(-expf(A_log[h]) * softplus(load1<F>(a[bi * as + h]) + dt[h]));
    const float beta = sigmoid(load1<F>(b[bi * as + h]));

    float ks = 0.f, qs = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        ks += s[i] * sk[i];
        qs += s[i] * sq[i];
    }
    const float delta = (v - d * rk * ks) * beta;
    o[idx * D + t] = to_bf16(d * rq * qs + delta * kq);
    const float kd = rk * delta;
#pragma unroll
    for (int i = 0; i < D; ++i) sp[i * D] = d * s[i] + sk[i] * kd;
}

// ------------------------------------------------------------------------------------------------ gdn_prefill
// Chunks of four tokens. Within a chunk (S = state before it; D_t, D_ts = decay over tokens 0..t, s+1..t):
//     delta_t = beta_t (v_t - D_t S^T k^_t) - sum_{s<t} beta_t D_ts (k^_t . k^_s) delta_s
//     o_t     = D_t S^T q^_t + sum_{s<=t} D_ts (q^_t . k^_s) delta_s
//     S      <- D_3 S + sum_s D_3s k^_s delta_s^T
// Pass 1 computes every scalar coefficient of these formulas, in parallel over chunks and heads. Pass 2 walks the chunks.
// Value columns are independent, so one warp owns 8 columns of one head for the whole sequence, with no synchronization.
constexpr int NCOEF4 = 9;            // float4 per (batch, head, chunk)
// coefficient layout (floats): 0 alpha_a[4] | 4 alpha_b[4] | 8 beta[4] | 12 L[6] | 18 Q[10] | 28 ev[4] | 32 Dc

template <int F>
__global__ void gdn_coef_kernel(const u64* __restrict__ qkv, const u16* __restrict__ a, const u16* __restrict__ b,
                                const float* __restrict__ A_log, const float* __restrict__ dt, float4* __restrict__ coef,
                                int T, int nc, int total, int as) {
    const int lane = threadIdx.x & 31;
    const int id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;     // [b][h][chunk]
    if (id >= total) return;
    const int ch = id % nc, bh = id / nc;
    const int h = bh % H, bi = bh / H;
    float q[4][4], k[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tok = ch * 4 + t;
        u64 qp = 0, kp = 0;
        if (tok < T) {
            const u64* r = qkv + ((size_t)bi * T + tok) * ROW4 + h * HEAD4 + lane;
            qp = r[0];
            kp = r[K_OFF4];
        }
        unpack4(qp, q[t]);
        unpack4(kp, k[t]);
    }
    float kk[4][4], qk[4][4], rk[4], rq[4], gc[4], beta[4];
    float g_sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int s = 0; s <= t; ++s) {
            kk[t][s] = warp_sum(k[t][0] * k[s][0] + k[t][1] * k[s][1] + k[t][2] * k[s][2] + k[t][3] * k[s][3]);
            qk[t][s] = warp_sum(q[t][0] * k[s][0] + q[t][1] * k[s][1] + q[t][2] * k[s][2] + q[t][3] * k[s][3]);
        }
        const float qq = warp_sum(q[t][0] * q[t][0] + q[t][1] * q[t][1] + q[t][2] * q[t][2] + q[t][3] * q[t][3]);
        rk[t] = rsqrtf(kk[t][t] + L2_EPS);
        rq[t] = rsqrtf(qq + L2_EPS) * Q_SCALE;
    }
    if (lane != 0) return;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int tok = ch * 4 + t;
        beta[t] = 0.f;
        if (tok < T) {                           // padding tokens: no decay, no update
            const size_t j = ((size_t)bi * T + tok) * as + h;
            g_sum += -expf(A_log[h]) * softplus(load1<F>(a[j]) + dt[h]);
            beta[t] = sigmoid(load1<F>(b[j]));
        }
        gc[t] = g_sum;
    }
    float c[36];
    int iL = 12, iQ = 18;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float Dt = expf(gc[t]);
        c[t] = Dt * rk[t];
        c[4 + t] = Dt * rq[t];
        c[8 + t] = beta[t];
        c[28 + t] = expf(gc[3] - gc[t]) * rk[t];
#pragma unroll
        for (int s = 0; s <= t; ++s) {
            const float Dts = expf(gc[t] - gc[s]);
            if (s < t) c[iL++] = beta[t] * Dts * kk[t][s] * rk[t] * rk[s];
            c[iQ++] = Dts * qk[t][s] * rq[t] * rk[s];
        }
    }
    c[32] = expf(gc[3]);
    c[33] = c[34] = c[35] = 0.f;
    float4* out = coef + (size_t)id * NCOEF4;
#pragma unroll
    for (int i = 0; i < NCOEF4; ++i) out[i] = make_float4(c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]);
}

// Lane l holds key rows 4l..4l+3. Its column slot i holds column i ^ (l & 7) of the warp's 8 columns: with this
// lane-dependent naming, the reduce-scatter (sums over key rows) and the all-gather (deltas) are plain XOR shuffles
// between fixed registers, about one shuffle per sum instead of five.
constexpr int W = 8;

__global__ void gdn_prefill_kernel(const u64* __restrict__ qkv, const float4* __restrict__ coef, float* __restrict__ S_out,
                                   u16* __restrict__ o, int T, int nc) {
    const int lane = threadIdx.x & 31, lc = lane & (W - 1);
    const int gid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;        // [b][h][tile]
    const int tile = gid % (D / W), bh = gid / (D / W);
    const int h = bh % H, bi = bh / H;
    const int col0 = tile * W;
    const u64* rows = qkv + (size_t)bi * T * ROW4 + h * HEAD4 + lane;
    const u16* vcol = (const u16*)(qkv + (size_t)bi * T * ROW4) + V_OFF + h * D + col0 + lc;
    u16* ocol = o + (size_t)bi * T * H * D + h * D + col0 + lc;
    const float4* cp = coef + (size_t)bh * nc * NCOEF4;

    float S[4][W];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < W; ++i) S[r][i] = 0.f;

    u64 nq[4], nk[4];                            // next chunk's raw q, k: loaded one chunk ahead to hide latency
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        nq[t] = t < T ? rows[(size_t)t * ROW4] : 0ull;
        nk[t] = t < T ? rows[(size_t)t * ROW4 + K_OFF4] : 0ull;
    }
    for (int ch = 0; ch < nc; ++ch, cp += NCOEF4) {
        float q[4][4], k[4][4], v[4];
        const int tok0 = ch * 4;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            unpack4(nq[t], q[t]);
            unpack4(nk[t], k[t]);
            const int nt = tok0 + 4 + t;
            nq[t] = nt < T ? rows[(size_t)nt * ROW4] : 0ull;
            nk[t] = nt < T ? rows[(size_t)nt * ROW4 + K_OFF4] : 0ull;
            v[t] = tok0 + t < T ? bf_lo(vcol[(size_t)(tok0 + t) * 6144]) : 0.f;
        }
        const float4 aa = cp[0], ab = cp[1], be = cp[2], l0 = cp[3], l1 = cp[4], q1 = cp[5], q2 = cp[6], ev = cp[7];
        const float Dc = cp[8].x;

        float x[W][8];                           // per column slot: a_0..a_3, b_0..b_3 (partial sums over this lane)
#pragma unroll
        for (int i = 0; i < W; ++i)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                x[i][t] = S[0][i] * k[t][0] + S[1][i] * k[t][1] + S[2][i] * k[t][2] + S[3][i] * k[t][3];
                x[i][4 + t] = S[0][i] * q[t][0] + S[1][i] * q[t][1] + S[2][i] * q[t][2] + S[3][i] * q[t][3];
            }
#pragma unroll
        for (int half = W / 2; half > 0; half >>= 1)                      // reduce-scatter onto the lane's own column
#pragma unroll
            for (int i = 0; i < half; ++i)
#pragma unroll
                for (int m = 0; m < 8; ++m) x[i][m] += __shfl_xor_sync(0xffffffffu, x[i + half][m], half);
#pragma unroll
        for (int off = W; off < 32; off <<= 1)
#pragma unroll
            for (int m = 0; m < 8; ++m) x[0][m] += __shfl_xor_sync(0xffffffffu, x[0][m], off);

        const float* s = x[0];
        const float d0 = be.x * (v[0] - aa.x * s[0]);
        const float d1 = be.y * (v[1] - aa.y * s[1]) - l0.x * d0;
        const float d2 = be.z * (v[2] - aa.z * s[2]) - l0.y * d0 - l0.z * d1;
        const float d3 = be.w * (v[3] - aa.w * s[3]) - l0.w * d0 - l1.x * d1 - l1.y * d2;
        const float o0 = ab.x * s[4] + l1.z * d0;
        const float o1 = ab.y * s[5] + l1.w * d0 + q1.x * d1;
        const float o2 = ab.z * s[6] + q1.y * d0 + q1.z * d1 + q1.w * d2;
        const float o3 = ab.w * s[7] + q2.x * d0 + q2.y * d1 + q2.z * d2 + q2.w * d3;
        if (lane < W) {
            if (tok0 < T) ocol[(size_t)tok0 * H * D] = to_bf16(o0);
            if (tok0 + 1 < T) ocol[(size_t)(tok0 + 1) * H * D] = to_bf16(o1);
            if (tok0 + 2 < T) ocol[(size_t)(tok0 + 2) * H * D] = to_bf16(o2);
            if (tok0 + 3 < T) ocol[(size_t)(tok0 + 3) * H * D] = to_bf16(o3);
        }
        float dl[W][4];
        dl[0][0] = ev.x * d0; dl[0][1] = ev.y * d1; dl[0][2] = ev.z * d2; dl[0][3] = ev.w * d3;
#pragma unroll
        for (int half = 1; half < W; half <<= 1)                          // all-gather the deltas of all 8 columns
#pragma unroll
            for (int i = 0; i < half; ++i)
#pragma unroll
                for (int t = 0; t < 4; ++t) dl[i + half][t] = __shfl_xor_sync(0xffffffffu, dl[i][t], half);
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < W; ++i)
                S[r][i] = Dc * S[r][i] + k[0][r] * dl[i][0] + k[1][r] * dl[i][1] + k[2][r] * dl[i][2] + k[3][r] * dl[i][3];
    }
    float* so = S_out + (size_t)bh * D * D + lane * 4 * D + col0;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < W; ++i) so[r * D + (i ^ lc)] = S[r][i];
}

// ------------------------------------------------------------------------------------------------ backbone kernels
// h += x (bf16 residual), then n = h / rms(h) * (1 + w): the residual add and the pre-norm of the next sublayer.
// One block per token, four channels per thread. x == nullptr: norm only.
template <int F>
__global__ void add_norm_kernel(u64* __restrict__ h, const u64* __restrict__ x, const u64* __restrict__ w,
                                u64* __restrict__ n, float eps) {
    __shared__ float part[8];
    const int t = threadIdx.x;
    const size_t j = (size_t)blockIdx.x * 256 + t;
    float hf[4], wf[4], o[4];
    unpack4(h[j], hf);
    unpack4(w[t], wf);
    if (x) {
        float xf[4];
        unpack4(as_bf16<F>(x[j]), xf);
#pragma unroll
        for (int i = 0; i < 4; ++i) hf[i] += xf[i];
        const u64 nh = pack4(hf);
        h[j] = nh;
        unpack4(nh, hf);
    }
    const float ss = warp_sum(hf[0] * hf[0] + hf[1] * hf[1] + hf[2] * hf[2] + hf[3] * hf[3]);
    if ((t & 31) == 0) part[t >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += part[i];
    const float inv = rsqrtf(sum * (1.f / 1024.f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = hf[i] * inv * (1.f + wf[i]);
    n[j] = pack_mm<F>(o);
}

// out = silu(gate) * up, from rows of [gate(3584) | up(3584)]
template <int F>
__global__ void swiglu_kernel(const u64* __restrict__ in, u64* __restrict__ out, size_t n4) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n4) return;
    const size_t row = id / 896, c = id % 896;
    float g[4], u[4], o[4];
    unpack4(as_bf16<F>(in[row * 1792 + c]), g);
    unpack4(as_bf16<F>(in[row * 1792 + 896 + c]), u);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = bf_lo(to_bf16(silu(g[i]))) * u[i];
    out[id] = pack_mm<F>(o);
}

// Gated DeltaNet decode with deferred state writes. The state of a head is
//     S = cs[v] * Sq[k, v] + sum_j om[j] * pk[j, k] * pd[j, v]
// Sq: 10-bit integers, -511 to 511, packed as below; cs: the fp32 column scales; pk (raw bf16 k), pd (fp32 delta), om: up to
// LAZY pending rank-1 updates. A step only decays cs and om and appends one update. Every LAZY-th step of a layer folds
// the pending updates into Sq; layers have different phases, so every step costs the same. om = 0 marks unused entries.
constexpr int LAZY = 9;
// One 32-bit word holds rows 3m, 3m + 1, 3m + 2 of a column, so a head is [43][128] words, a third less than in fp16, and
// every load of a warp is one full 128-byte line. The fields hold value + 512.
constexpr int SW = (D + 2) / 3;
__device__ __forceinline__ float st_get(u32 w, int j) { return (float)((int)(w >> (10 * j) & 0x3ffu) - 512); }
__device__ __forceinline__ u32 st_put(float x, int j) { return (u32)(__float2int_rn(x) + 512) << (10 * j); }

__global__ void gdn_pack_kernel(const float* __restrict__ S, u32* __restrict__ Sq, float* __restrict__ cs,
                                float* __restrict__ om) {
    const size_t idx = blockIdx.x;
    const int t = threadIdx.x;
    float s[D], mx = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) s[i] = S[idx * D * D + i * D + t];
#pragma unroll
    for (int i = 0; i < D; ++i) mx = fmaxf(mx, fabsf(s[i]));
    const float inv = mx > 1e-30f ? 511.f / mx : 0.f;
#pragma unroll
    for (int m = 0; m < SW; ++m) {
        u32 x = 0u;
#pragma unroll
        for (int j = 0; j < 3; ++j) x |= st_put(3 * m + j < D ? s[3 * m + j] * inv : 0.f, j);
        Sq[(idx * SW + m) * D + t] = x;
    }
    cs[idx * D + t] = mx * (1.f / 511.f);
    if (t < LAZY) om[idx * LAZY + t] = 0.f;
}

// A whole Gated DeltaNet layer step between its two matmuls: conv1d_decode, the deferred-write recurrence above and gated_rmsnorm in one launch.
// All three are local to a head, so a block (one per sequence and head, one thread per value column) needs nothing from
// the others. p: fused projection rows [qkv 6144 | z 2048 | a 16 | b 16]; y: [B, 2048], the input of the output matmul.
// The conv outputs and o are rounded to bf16 as if they had been stored.
// The last 4 conv inputs are a ring [B, 4, 6144]: the input of token n is in row n % 4. A step reads the 3 rows it needs and
// overwrites the oldest, half the bytes of shifting [B, 6144, 4] by one.
template <int F>
__device__ __forceinline__ float conv_step(const u16* p, u16* ring, const u64* w, int token, u16* bits) {
    const u16 x = F ? to_bf16(half_bits(*p)) : *p;
    float f[4], c[4];
#pragma unroll
    for (int m = 0; m < 3; ++m) f[m] = bf_lo(ring[((token + 1 + m) & 3) * 6144]);
    f[3] = bf_lo(x);
    ring[(token & 3) * 6144] = x;
    unpack4(*w, c);
    *bits = to_bf16(silu(c[0] * f[0] + c[1] * f[1] + c[2] * f[2] + c[3] * f[3]));
    return bf_lo(*bits);
}

template <int F>
__global__ void gdn_layer_kernel(const u16* __restrict__ p, u16* __restrict__ conv, const u64* __restrict__ conv_w,
                                 const float* __restrict__ A_log, const float* __restrict__ dt, u32* __restrict__ Sq,
                                 float* __restrict__ cs, u16* __restrict__ pk, float* __restrict__ pd, float* __restrict__ om,
                                 const long long* __restrict__ pos, const float* __restrict__ norm_w, u16* __restrict__ y,
                                 int phase, float eps) {
    __shared__ float sq[D], sk[D];
    __shared__ float part[4][3 + 2 * LAZY];
    __shared__ float km[LAZY][D];
    __shared__ float pn[4];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const size_t idx = blockIdx.x;
    const int h = (int)(idx % H);
    const size_t bi = idx / H;
    const u16* row = p + bi * 8224;
    const int col = h * D + t;
    u16* cst = conv + bi * 4 * 6144 + col;
    u32* sp = Sq + idx * SW * D + t;
    u16* kp = pk + idx * LAZY * D + t;
    float* dp = pd + idx * LAZY * D + t;
    const int token = (int)*pos, slot = (token + phase) % LAZY;

    float kj[LAZY], dj[LAZY], w[LAZY], acc[3 + 2 * LAZY];
    u32 s[SW];                                   // unpacked where it is used
#pragma unroll
    for (int m = 0; m < SW; ++m) s[m] = sp[m * D];
    const float c = cs[idx * D + t];
    u16 k_raw, unused;
    const float q = conv_step<F>(row + col, cst, conv_w + col, token, &unused);
    const float k = conv_step<F>(row + 2048 + col, cst + 2048, conv_w + 2048 + col, token, &k_raw);
    const float v = conv_step<F>(row + 4096 + col, cst + 4096, conv_w + 4096 + col, token, &unused);
#pragma unroll
    for (int j = 0; j < LAZY; ++j) {
        kj[j] = bf_lo(kp[j * D]);
        dj[j] = dp[j * D];
        w[j] = om[idx * LAZY + j];
    }
    sq[t] = q;
    sk[t] = k;
    acc[0] = q * q;
    acc[1] = k * k;
    acc[2] = q * k;
#pragma unroll
    for (int j = 0; j < LAZY; ++j) {
        acc[3 + j] = kj[j] * q;
        acc[3 + LAZY + j] = kj[j] * k;
    }
#pragma unroll
    for (int m = 0; m < 3 + 2 * LAZY; ++m) {
        const float x = warp_sum(acc[m]);
        if (lane == 0) part[warp][m] = x;
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 3 + 2 * LAZY; ++m) acc[m] = part[0][m] + part[1][m] + part[2][m] + part[3][m];
    const float rq = rsqrtf(acc[0] + L2_EPS) * Q_SCALE;
    const float rk = rsqrtf(acc[1] + L2_EPS);
    const float kq = acc[2] * rq * rk;
    const float d = expf(-expf(A_log[h]) * softplus(load1<F>(row[8192 + h]) + dt[h]));
    const float beta = sigmoid(load1<F>(row[8208 + h]));
    float ks = 0.f, qs = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const float x = st_get(s[i / 3], i % 3);
        ks += x * sk[i];
        qs += x * sq[i];
    }
    ks *= c;
    qs *= c;
#pragma unroll
    for (int j = 0; j < LAZY; ++j) {
        qs += w[j] * acc[3 + j] * dj[j];
        ks += w[j] * acc[3 + LAZY + j] * dj[j];
    }
    const float delta = (v - d * rk * ks) * beta;
    const float o = bf_lo(to_bf16(d * rq * qs + delta * kq));
    const float ss = warp_sum(o * o);
    if (lane == 0) pn[warp] = ss;
    const bool fold = slot == LAZY - 1;
    if (fold) {                                  // fold all pending updates and this one into the base
        kj[LAZY - 1] = k;
        dj[LAZY - 1] = delta;
#pragma unroll
        for (int j = 0; j < LAZY; ++j) km[j][t] = kj[j] * (j == LAZY - 1 ? rk : w[j] * d);
    }
    __syncthreads();

    const float inv = rsqrtf((pn[0] + pn[1] + pn[2] + pn[3]) * (1.f / D) + eps);
    const float out = norm_w[t] * (o * inv) * silu(load1<F>(row[6144 + col]));
    y[bi * 2048 + col] = F ? __half_as_ushort(__float2half(bf_lo(to_bf16(out)))) : to_bf16(out);
    if (!fold) {
        cs[idx * D + t] = c * d;
        kp[slot * D] = k_raw;
        dp[slot * D] = delta;
        if (t < LAZY) om[idx * LAZY + t] = t == slot ? rk : w[t] * d;
        return;
    }
    const float cd = c * d;
    float mx = 0.f, sc = 0.f;
    for (int pass = 0; pass < 2; ++pass) {       // the largest entry, then the same sums again to store them
#pragma unroll
        for (int m = 0; m < SW; ++m) {
            u32 o = 0u;
#pragma unroll
            for (int f = 0; f < 3; ++f) {
                const int i = 3 * m + f;
                float x = 0.f;
                if (i < D) {
                    x = cd * st_get(s[m], f);
#pragma unroll
                    for (int j = 0; j < LAZY; ++j) x += km[j][i] * dj[j];
                }
                if (pass == 0) mx = fmaxf(mx, fabsf(x));
                else o |= st_put(x * sc, f);
            }
            if (pass) sp[m * D] = o;
        }
        sc = mx > 1e-30f ? 511.f / mx : 0.f;
    }
    cs[idx * D + t] = mx * (1.f / 511.f);
    if (t < LAZY) om[idx * LAZY + t] = 0.f;
}

// One vector of 256 entries, 8 per lane, to int8 with one scale.
__device__ __forceinline__ void kv8_store(const float* x, u64* dst, float* scale) {
    const int lane = threadIdx.x & 31;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(x[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const float s = m * (1.f / 127.f), inv = s > 0.f ? 1.f / s : 0.f;
    u32 o[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i)
        o[i >> 2] |= ((u32)__float2int_rn(fminf(fmaxf(x[i] * inv, -127.f), 127.f)) & 0xffu) << (i % 4 * 8);
    dst[lane] = (u64)o[0] | ((u64)o[1] << 32);
    if (lane == 0) *scale = s;
}

// Prefill keys or values [heads, T, 256] into the int8 cache [heads, cap, 256].
template <int F>
__global__ void kv8_pack_kernel(const u64* __restrict__ x, u64* __restrict__ c, float* __restrict__ s, int heads, int T, int cap) {
    const int id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (id >= heads * T) return;
    float f[8];
    unpack4(as_bf16<F>(x[(size_t)id * 64 + lane * 2]), f);
    unpack4(as_bf16<F>(x[(size_t)id * 64 + lane * 2 + 1]), f + 4);
    const size_t i = (size_t)(id / T) * cap + id % T;
    kv8_store(f, c + i * 32, s + i);
}

// Decode attention over the int8 cache, for `heads` key heads with 4 query heads each. Blocks take A8_ROWS positions; a warp
// loads 2 positions (512 consecutive bytes) at a time, and lane l holds channels 16 (l % 16) .. + 15 of position l / 16.
constexpr int A8_ROWS = 128;
__device__ __forceinline__ void i8x16(const uint4& v, float* f) {
    const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = (float)(signed char)(w[i >> 2] >> (i % 4 * 8));
}

template <int F>                                                     // scores q.k / 16; -inf after the current position
__global__ void attn8_score_kernel(const u64* __restrict__ q, const uint4* __restrict__ k, const float* __restrict__ ks,
                                   const long long* __restrict__ pos, float* __restrict__ s, int cap) {
    const int lane = threadIdx.x & 31, c = lane & 15, h = blockIdx.x, last = (int)*pos;
    float qf[4][16];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u64 v = q[((size_t)h * 4 + j) * 64 + c * 4 + i];
            if (F) unpack4(as_bf16<1>(v), qf[j] + i * 4); else unpack4(v, qf[j] + i * 4);
        }
    const size_t base = (size_t)h * cap;
    const int r1 = min((int)(blockIdx.y + 1) * A8_ROWS, cap);
    for (int r = blockIdx.y * A8_ROWS + threadIdx.x / 32 * 2; r < r1; r += blockDim.x / 32 * 2) {
        const int row = r + (lane >> 4);
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        if (row <= last && row < cap) {
            float f[16];
            i8x16(k[(base + row) * 16 + c], f);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 16; ++i) a[j] += f[i] * qf[j][i];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int d = 8; d; d >>= 1) a[j] += __shfl_xor_sync(0xffffffffu, a[j], d);
        if (c == 0 && row < cap) {
            const float sc = row <= last ? ks[base + row] * 0.0625f : 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) s[((size_t)h * 4 + j) * cap + row] = row <= last ? a[j] * sc : -INFINITY;
        }
    }
}

// Probabilities times values: each block sums its positions into part [heads][chunks][4][256], attn8_sum adds the chunks.
__global__ void attn8_value_kernel(const float* __restrict__ p, const uint4* __restrict__ v, const float* __restrict__ vs,
                                   const long long* __restrict__ pos, float4* __restrict__ part, int cap) {
    __shared__ float4 sh[8][4][4][16];                                // [warp][query head][4 of 16 channels][lane]
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, c = lane & 15, h = blockIdx.x, last = (int)*pos;
    const size_t base = (size_t)h * cap;
    const int r1 = min(min((int)(blockIdx.y + 1) * A8_ROWS, cap), last + 1);
    float a[4][16];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 16; ++i) a[j][i] = 0.f;
    for (int row = blockIdx.y * A8_ROWS + wp * 2 + (lane >> 4); row < r1; row += blockDim.x / 32 * 2) {
        float f[16];
        i8x16(v[(base + row) * 16 + c], f);
        const float sc = vs[base + row];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = p[((size_t)h * 4 + j) * cap + row] * sc;
#pragma unroll
            for (int i = 0; i < 16; ++i) a[j][i] += w * f[i];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 16; ++i) a[j][i] += __shfl_xor_sync(0xffffffffu, a[j][i], 16);
    if (lane < 16)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) sh[wp][j][i][c] = make_float4(a[j][i * 4], a[j][i * 4 + 1], a[j][i * 4 + 2], a[j][i * 4 + 3]);
    __syncthreads();
    const int j = threadIdx.x >> 6, i = threadIdx.x & 3, e = (threadIdx.x & 63) >> 2;     // 256 threads, 4 channels each
    float4 o = sh[0][j][i][e];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        const float4 x = sh[w][j][i][e];
        o.x += x.x; o.y += x.y; o.z += x.z; o.w += x.w;
    }
    const int chunks = (cap + A8_ROWS - 1) / A8_ROWS;
    part[((size_t)h * chunks + blockIdx.y) * 256 + threadIdx.x] = o;
}

template <int F>
__global__ void attn8_sum_kernel(const float4* __restrict__ part, u64* __restrict__ out, int chunks) {
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < chunks; ++c) {
        const float4 x = part[((size_t)blockIdx.x * chunks + c) * 256 + threadIdx.x];
        o[0] += x.x; o[1] += x.y; o[2] += x.z; o[3] += x.w;
    }
    out[(size_t)blockIdx.x * 256 + threadIdx.x] = pack_mm<F>(o);
}

// Full attention, before the scores. A fused projection row is [8 x (q 256 | gate 256) | 2 x k 256 | 2 x v 256]. One warp
// per (token, vector): q and k are RMS-normalized, their first 64 entries rotated; v is only copied. Keys and values go
// straight to their place in the cache (cap tokens per sequence and head). pos0 == nullptr: positions start at 0.
constexpr int AROW4 = 1280, AVEC = 12;     // u64 per fused row; 8 q + 2 k + 2 v
__device__ __forceinline__ float rbf(float x) { return bf_lo(to_bf16(x)); }

// V0 = 8: only keys and values, from rows [2 x k 256 | 2 x v 256] (the last layer of a prefill).
// C8: keys and values go into an int8 cache instead, one fp32 scale per vector (ks, vs).
template <int F, int V0 = 0, int C8 = 0>
__global__ void attn_qkv_kernel(const u64* __restrict__ p, const u64* __restrict__ wq, const u64* __restrict__ wk,
                                const u64* __restrict__ cos_t, const u64* __restrict__ sin_t,
                                const long long* __restrict__ pos0, u64* __restrict__ q, u64* __restrict__ kc,
                                u64* __restrict__ vc, int T, int cap, int total, float eps,
                                float* __restrict__ ks = nullptr, float* __restrict__ vs = nullptr) {
    const int lane = threadIdx.x & 31;
    const int id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (id >= total) return;
    const int vec = V0 + id % (AVEC - V0), row = id / (AVEC - V0);
    const int b = row / T, t = row % T;
    const int pos = t + (pos0 ? (int)*pos0 : 0);
    const u64* src = V0 ? p + (size_t)row * 256 + (vec - 8) * 64 + lane * 2
                        : p + (size_t)row * AROW4 + (vec < 8 ? vec * 128 : 1024 + (vec - 8) * 64) + lane * 2;
    float x[8];
    unpack4(as_bf16<F>(src[0]), x);
    unpack4(as_bf16<F>(src[1]), x + 4);
    if (vec < 10) {
        const u64* w = (vec < 8 ? wq : wk) + lane * 2;
        float wf[8], y[8], ss = 0.f;
        unpack4(w[0], wf);
        unpack4(w[1], wf + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
        const float inv = rsqrtf(warp_sum(ss) * (1.f / 256.f) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = rbf(x[i] * inv * (1.f + wf[i]));
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = __shfl_xor_sync(0xffffffffu, x[i], 4);     // the entry 32 places away
        if (lane < 8) {
            float c[8], s[8];
            const size_t j = (size_t)pos * 16 + lane * 2;
            unpack4(cos_t[j], c);
            unpack4(cos_t[j + 1], c + 4);
            unpack4(sin_t[j], s);
            unpack4(sin_t[j + 1], s + 4);
            const float sg = lane < 4 ? -1.f : 1.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = rbf(x[i] * c[i]) + rbf(sg * y[i] * s[i]);
        }
    }
    if (C8 && vec >= 8) {
        const size_t i = (size_t)(b * 2 + (vec & 1)) * cap + pos;    // vec 8, 9: key heads 0, 1; vec 10, 11: value heads
        kv8_store(x, (vec < 10 ? (u64*)kc : (u64*)vc) + i * 32, (vec < 10 ? ks : vs) + i);
        return;
    }
    u64* dst = vec < 8    ? q + ((size_t)(b * 8 + vec) * T + t) * 64
               : vec < 10 ? kc + ((size_t)(b * 2 + vec - 8) * cap + pos) * 64
                          : vc + ((size_t)(b * 2 + vec - 10) * cap + pos) * 64;
    dst[lane * 2] = pack_mm<F>(x);
    dst[lane * 2 + 1] = pack_mm<F>(x + 4);
}

// Full attention, after the values: y[token, head, :] = out[b, head, t, :] * sigmoid(gate), the gate read from the fused
// projection row. sb, sh, st: u64 strides of out along batch, head and token.
template <int F>
__global__ void attn_gate_kernel(const u64* __restrict__ p, const u64* __restrict__ out, u64* __restrict__ y, int T, size_t n4,
                                 int sb, int sh, int st) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n4) return;
    const size_t row = id / 512;
    const int c = (int)(id % 512), h = c / 64, e = c % 64;
    const size_t b = row / T, t = row % T;
    float xf[4], gf[4], o[4];
    unpack4(as_bf16<F>(out[b * sb + (size_t)h * sh + t * st + e]), xf);
    unpack4(as_bf16<F>(p[row * AROW4 + h * 128 + 64 + e]), gf);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = xf[i] * rbf(sigmoid(gf[i]));
    y[id] = pack_mm<F>(o);
}

// y = W x for NB rows x [NB, I] -> y [NB, O], W in int8 with one bf16 scale per output and 64 consecutive inputs. At small
// batches a decode step is limited by reading the weights, so halving their bytes is what counts. Layout: one warp owns 32
// outputs; w [O/32][I/16][32][16] and s [O/32][I/64][32], so every load is contiguous across its lanes. I % 256 == 0,
// O % 32 == 0. x is kept in shared memory as fp32.
template <int F, int NB>
__global__ void gemv8_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u16* __restrict__ x,
                             u16* __restrict__ y, int I, int O) {
    extern __shared__ float xs[];
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (int i = threadIdx.x; i < I; i += blockDim.x)
#pragma unroll
        for (int b = 0; b < NB; ++b) xs[b * I + i] = F ? half_bits(x[b * I + i]) : bf_lo(x[b * I + i]);
    __syncthreads();
    if (tile * 32 >= O) return;
    const uint4* wp = w + (size_t)tile * (I / 16) * 32 + lane;
    const u16* sp = s + (size_t)tile * (I / 64) * 32 + lane;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    for (int g = 0; g < I / 64; g += 4) {
        uint4 p[16];
        float sc[4];
#pragma unroll
        for (int k = 0; k < 16; ++k) p[k] = wp[(g * 4 + k) * 32];
#pragma unroll
        for (int k = 0; k < 4; ++k) sc[k] = bf_lo(sp[(g + k) * 32]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) a[b] = 0.f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint4 q4 = p[k * 4 + m / 4];
                const u32 z = m % 4 == 0 ? q4.x : m % 4 == 1 ? q4.y : m % 4 == 2 ? q4.z : q4.w;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float q = (float)(signed char)(z >> (8 * c));
#pragma unroll
                    for (int b = 0; b < NB; ++b) a[b] += q * xs[b * I + (g + k) * 64 + m * 4 + c];
                }
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) acc[b] += sc[k] * a[b];
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
        y[(size_t)b * O + tile * 32 + lane] = F ? __half_as_ushort(__float2half(acc[b])) : to_bf16(acc[b]);
}

// One row of x (batch 1). Eight warps share 32 outputs and take an eighth of the inputs each: many small requests in flight
// read the weights fastest (T4: 220-237 GB/s on the layer matrices, against 162-223 with larger pieces; the ceiling of a
// plain read is 272). The first weights are requested before x is prepared. I / 64 must be a multiple of 8.
template <int F>
__global__ void gemv8_one_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u64* __restrict__ x,
                                 u16* __restrict__ y, int I) {
    extern __shared__ float4 xs4[];
    __shared__ float sum[8][32];
    const int t = threadIdx.x, lane = t & 31, seg = t >> 5, G8 = I / 512, g0 = seg * G8;
    const uint4* wp = w + (size_t)blockIdx.x * (I / 16) * 32 + lane;
    const u16* sp = s + (size_t)blockIdx.x * (I / 64) * 32 + lane;
    uint4 p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = wp[(g0 * 4 + k) * 32];
    u16 sc = sp[g0 * 32];
    for (int i = t; i < I / 4; i += blockDim.x) {
        const u64 v = x[i];
        const u32 lo = (u32)v, hi = (u32)(v >> 32);
        xs4[i] =
            F ? make_float4(half_bits(lo & 0xffffu), half_bits(lo >> 16), half_bits(hi & 0xffffu), half_bits(hi >> 16))
              : make_float4(bf_lo(lo), bf_hi(lo), bf_lo(hi), bf_hi(hi));
    }
    __syncthreads();
    float acc = 0.f;
    for (int g = g0;;) {
        float a = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint4 q4 = p[m / 4];
            const u32 z = m % 4 == 0 ? q4.x : m % 4 == 1 ? q4.y : m % 4 == 2 ? q4.z : q4.w;
            const float4 v = xs4[g * 16 + m];
            a += (float)(signed char)z * v.x;
            a += (float)(signed char)(z >> 8) * v.y;
            a += (float)(signed char)(z >> 16) * v.z;
            a += (float)(signed char)(z >> 24) * v.w;
        }
        acc += bf_lo(sc) * a;
        if (++g == g0 + G8) break;
#pragma unroll
        for (int k = 0; k < 4; ++k) p[k] = wp[(g * 4 + k) * 32];
        sc = sp[g * 32];
    }
    sum[seg][lane] = acc;
    __syncthreads();
    if (seg) return;
#pragma unroll
    for (int i = 1; i < 8; ++i) acc += sum[i][lane];
    y[blockIdx.x * 32 + lane] = F ? __half_as_ushort(__float2half(acc)) : to_bf16(acc);
}

// Two to four rows and few outputs: the four warps of a block share 32 outputs and take a quarter of the inputs each, so that four
// times as many warps work and x reaches shared memory four times faster. I / 64 must be a multiple of 8.
template <int F, int NB>
__global__ void gemv8_split_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u16* __restrict__ x,
                             u16* __restrict__ y, int I, int O) {
    extern __shared__ float xs[];
    __shared__ float sum[4][32 * NB];
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x, seg = threadIdx.x / 32, G4 = I / 256;
    for (int i = threadIdx.x; i < I; i += blockDim.x)
#pragma unroll
        for (int b = 0; b < NB; ++b) xs[b * I + i] = F ? half_bits(x[b * I + i]) : bf_lo(x[b * I + i]);
    __syncthreads();
    const uint4* wp = w + (size_t)tile * (I / 16) * 32 + lane;
    const u16* sp = s + (size_t)tile * (I / 64) * 32 + lane;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    for (int g = seg * G4; g < (seg + 1) * G4; g += 2) {
        uint4 p[8];
        float sc[2];
#pragma unroll
        for (int k = 0; k < 8; ++k) p[k] = wp[(g * 4 + k) * 32];
#pragma unroll
        for (int k = 0; k < 2; ++k) sc[k] = bf_lo(sp[(g + k) * 32]);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) a[b] = 0.f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint4 q4 = p[k * 4 + m / 4];
                const u32 z = m % 4 == 0 ? q4.x : m % 4 == 1 ? q4.y : m % 4 == 2 ? q4.z : q4.w;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float q = (float)(signed char)(z >> (8 * c));
#pragma unroll
                    for (int b = 0; b < NB; ++b) a[b] += q * xs[b * I + (g + k) * 64 + m * 4 + c];
                }
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) acc[b] += sc[k] * a[b];
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) sum[seg][b * 32 + lane] = acc[b];
    __syncthreads();
    if (seg) return;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float v = sum[0][b * 32 + lane] + sum[1][b * 32 + lane] + sum[2][b * 32 + lane] + sum[3][b * 32 + lane];
        y[(size_t)b * O + tile * 32 + lane] = F ? __half_as_ushort(__float2half(v)) : to_bf16(v);
    }
}

// ------------------------------------------------------------------------------------------------ launchers
#define LAUNCH(kernel, grid, block, ...)                                                   \
    do {                                                                                   \
        if (fmt) kernel<1><<<grid, block, 0, (cudaStream_t)stream>>>(__VA_ARGS__);         \
        else kernel<0><<<grid, block, 0, (cudaStream_t)stream>>>(__VA_ARGS__);             \
    } while (0)

// xs4: u64 stride between tokens of x (1536 = plain [.., 6144]); zs4: same for z (512); as: element stride of a, b (16)
extern "C" int conv1d_decode_launch(const void* x, void* state, const void* w, void* y, int B, int xs4, int fmt, void* stream) {
    const int n = B * ROW4, block = 256;
    LAUNCH(conv1d_decode_kernel, (n + block - 1) / block, block, (const u64*)x, (uint4*)state, (const uint4*)w, (u64*)y, n, xs4);
    return (int)cudaGetLastError();
}

extern "C" int conv1d_prefill_launch(const void* x, const void* w, void* y, void* state, int B, int T, int xs4, int warm,
                                     int fmt, void* stream) {
    const dim3 grid(ROW4 / 128, (T + CONV_TT - 1) / CONV_TT, B);
    LAUNCH(conv1d_prefill_kernel, grid, 128, (const u64*)x, (const uint4*)w, (u64*)y, (uint4*)state, T, xs4, warm);
    return (int)cudaGetLastError();
}

extern "C" int gated_rmsnorm_launch(const void* x, const void* z, const void* w, void* y, int n_rows, float eps, int zs4,
                                    int fmt, void* stream) {
    const int rows_per_block = 8 * NORM_R;
    LAUNCH(gated_rmsnorm_kernel, (n_rows + rows_per_block - 1) / rows_per_block, 256, (const u64*)x, (const u64*)z,
           (const float4*)w, (u64*)y, n_rows, eps, zs4);
    return (int)cudaGetLastError();
}

extern "C" int gdn_decode_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt, void* S,
                                 void* o, int B, int as, int fmt, void* stream) {
    LAUNCH(gdn_decode_kernel, B * H, D, (const u16*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log,
           (const float*)dt, (float*)S, (u16*)o, as);
    return (int)cudaGetLastError();
}

// coef: scratch of B * H * ceil(T/4) * 36 floats
extern "C" int gdn_prefill_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt,
                                  void* coef, void* o, void* S, int B, int T, int as, int fmt, void* stream) {
    const int nc = (T + 3) / 4, total = B * H * nc;
    LAUNCH(gdn_coef_kernel, (total + 3) / 4, 128, (const u64*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log,
           (const float*)dt, (float4*)coef, T, nc, total, as);
    gdn_prefill_kernel<<<B * H * (D / W) / 2, 64, 0, (cudaStream_t)stream>>>(
        (const u64*)qkv, (const float4*)coef, (float*)S, (u16*)o, T, nc);
    return (int)cudaGetLastError();
}

extern "C" int add_norm_launch(void* h, const void* x, const void* w, void* n, int rows, float eps, int fmt, void* stream) {
    LAUNCH(add_norm_kernel, rows, 256, (u64*)h, (const u64*)x, (const u64*)w, (u64*)n, eps);
    return (int)cudaGetLastError();
}

extern "C" int gdn_layer_launch(const void* p, void* conv, const void* conv_w, const void* A_log, const void* dt, void* Sq,
                                void* cs, void* pk, void* pd, void* om, const void* pos, const void* norm_w, void* y, int B,
                                float eps, int phase, int fmt, void* stream) {
    LAUNCH(gdn_layer_kernel, B * H, D, (const u16*)p, (u16*)conv, (const u64*)conv_w, (const float*)A_log, (const float*)dt,
           (u32*)Sq, (float*)cs, (u16*)pk, (float*)pd, (float*)om, (const long long*)pos, (const float*)norm_w, (u16*)y, phase,
           eps);
    return (int)cudaGetLastError();
}

extern "C" int gdn_pack_launch(const void* S, void* Sq, void* cs, void* om, int B, void* stream) {
    gdn_pack_kernel<<<B * H, D, 0, (cudaStream_t)stream>>>((const float*)S, (u32*)Sq, (float*)cs, (float*)om);
    return (int)cudaGetLastError();
}

extern "C" int attn_qkv_launch(const void* p, const void* wq, const void* wk, const void* cos_t, const void* sin_t,
                               const void* pos0, void* q, void* kc, void* vc, int T, int cap, int rows, float eps, int fmt,
                               void* stream) {
    const int total = rows * AVEC;
    LAUNCH(attn_qkv_kernel, (total + 7) / 8, 256, (const u64*)p, (const u64*)wq, (const u64*)wk, (const u64*)cos_t,
           (const u64*)sin_t, (const long long*)pos0, (u64*)q, (u64*)kc, (u64*)vc, T, cap, total, eps);
    return (int)cudaGetLastError();
}

// attn_qkv for one token per sequence with an int8 cache: kc, vc int8 [B, 2, cap, 256], ks, vs fp32 [B, 2, cap]
extern "C" int attn_qkv8_launch(const void* p, const void* wq, const void* wk, const void* cos_t, const void* sin_t,
                                const void* pos0, void* q, void* kc, void* vc, void* ks, void* vs, int cap, int B, float eps,
                                int fmt, void* stream) {
    const int total = B * AVEC;
#define AQ8(F) attn_qkv_kernel<F, 0, 1><<<(total + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const u64*)p, (const u64*)wq, \
        (const u64*)wk, (const u64*)cos_t, (const u64*)sin_t, (const long long*)pos0, (u64*)q, (u64*)kc, (u64*)vc, 1, cap, total, \
        eps, (float*)ks, (float*)vs)
    if (fmt) AQ8(1); else AQ8(0);
#undef AQ8
    return (int)cudaGetLastError();
}

extern "C" int kv8_pack_launch(const void* x, void* c, void* s, int heads, int T, int cap, int fmt, void* stream) {
    LAUNCH(kv8_pack_kernel, (heads * T + 7) / 8, 256, (const u64*)x, (u64*)c, (float*)s, heads, T, cap);
    return (int)cudaGetLastError();
}

extern "C" int attn8_score_launch(const void* q, const void* k, const void* ks, const void* pos, void* s, int heads, int cap,
                                  int fmt, void* stream) {
    const dim3 grid(heads, (cap + A8_ROWS - 1) / A8_ROWS);
    LAUNCH(attn8_score_kernel, grid, 256, (const u64*)q, (const uint4*)k, (const float*)ks, (const long long*)pos, (float*)s, cap);
    return (int)cudaGetLastError();
}

// part: scratch of heads * ceil(cap / 128) * 1024 floats
extern "C" int attn8_value_launch(const void* p, const void* v, const void* vs, const void* pos, void* part, void* out, int heads,
                                  int cap, int fmt, void* stream) {
    const int chunks = (cap + A8_ROWS - 1) / A8_ROWS;
    const dim3 grid(heads, chunks);
    attn8_value_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>((const float*)p, (const uint4*)v, (const float*)vs,
                                                               (const long long*)pos, (float4*)part, cap);
    LAUNCH(attn8_sum_kernel, heads, 256, (const float4*)part, (u64*)out, chunks);
    return (int)cudaGetLastError();
}

extern "C" int attn_kv_launch(const void* p, const void* wk, const void* cos_t, const void* sin_t, void* kc, void* vc, int T,
                              int cap, int rows, float eps, int fmt, void* stream) {
    const int total = rows * (AVEC - 8);
#define AKV(F) attn_qkv_kernel<F, 8><<<(total + 7) / 8, 256, 0, (cudaStream_t)stream>>>((const u64*)p, nullptr, (const u64*)wk, \
        (const u64*)cos_t, (const u64*)sin_t, nullptr, nullptr, (u64*)kc, (u64*)vc, T, cap, total, eps)
    if (fmt) AKV(1); else AKV(0);
#undef AKV
    return (int)cudaGetLastError();
}

extern "C" int attn_gate_launch(const void* p, const void* out, void* y, int rows, int T, int sb, int sh, int st, int fmt,
                                void* stream) {
    const size_t n4 = (size_t)rows * 512;
    LAUNCH(attn_gate_kernel, (unsigned)(n4 / 256), 256, (const u64*)p, (const u64*)out, (u64*)y, T, n4, sb, sh, st);
    return (int)cudaGetLastError();
}

extern "C" int gemv8_launch(const void* w, const void* s, const void* x, void* y, int I, int O, int B, int fmt, void* stream) {
    if (B == 1 && I % 512 == 0) {
        const size_t shx = I * sizeof(float);
        if (fmt) gemv8_one_kernel<1><<<O / 32, 256, shx, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)s, (const u64*)x, (u16*)y, I);
        else gemv8_one_kernel<0><<<O / 32, 256, shx, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)s, (const u64*)x, (u16*)y, I);
        return (int)cudaGetLastError();
    }
    if (O < 4096 && I % 512 == 0) {
        const size_t shs = (size_t)B * I * sizeof(float);
#define GEMV8S(F, NB)                                                                                                          gemv8_split_kernel<F, NB><<<O / 32, 128, shs, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)s, (const u16*)x,                                                                           (u16*)y, I, O)
        if (B == 2) { if (fmt) GEMV8S(1, 2); else GEMV8S(0, 2); }
        else if (B == 3) { if (fmt) GEMV8S(1, 3); else GEMV8S(0, 3); }
        else if (B == 4) {                       // 4 x 3584 floats of x exceed the default 48 KB of shared memory
            if (shs > 48 * 1024) {
                cudaFuncSetAttribute(gemv8_split_kernel<1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shs);
                cudaFuncSetAttribute(gemv8_split_kernel<0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shs);
            }
            if (fmt) GEMV8S(1, 4); else GEMV8S(0, 4);
        }
        else return (int)cudaErrorInvalidValue;
#undef GEMV8S
        return (int)cudaGetLastError();
    }
    const int warps = O >= 4096 ? 4 : 1;         // per block; few outputs: one-warp blocks, so more SMs take part
    const int blocks = (O / 32 + warps - 1) / warps;
    const size_t sh = (size_t)B * I * sizeof(float);
#define GEMV8(F, NB)                                                                     \
    gemv8_kernel<F, NB><<<blocks, warps * 32, sh, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)s, (const u16*)x, \
                                                                          (u16*)y, I, O)
    if (B == 1) { if (fmt) GEMV8(1, 1); else GEMV8(0, 1); }
    else if (B == 2) { if (fmt) GEMV8(1, 2); else GEMV8(0, 2); }
    else if (B == 3) { if (fmt) GEMV8(1, 3); else GEMV8(0, 3); }
    else if (B == 4) {
        if (sh > 48 * 1024) {
            cudaFuncSetAttribute(gemv8_kernel<1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh);
            cudaFuncSetAttribute(gemv8_kernel<0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh);
        }
        if (fmt) GEMV8(1, 4); else GEMV8(0, 4);
    }
    else return (int)cudaErrorInvalidValue;
#undef GEMV8
    return (int)cudaGetLastError();
}

extern "C" int swiglu_launch(const void* in, void* out, int rows, int fmt, void* stream) {
    const size_t n4 = (size_t)rows * 896;
    LAUNCH(swiglu_kernel, (unsigned)((n4 + 255) / 256), 256, (const u64*)in, (u64*)out, n4);
    return (int)cudaGetLastError();
}

// ===== fp16 tensor-core gdn_prefill for batches of several sequences (generated by experiments/make_tc16.py) =====
constexpr int TC16 = 16;                        // tokens per chunk
constexpr int TC16_SC = 3 * TC16 + 4;             // scalars per chunk: ba[16] beta[16] ab[16] Dc, pad
constexpr int TC16_MAT = 2 * TC16 * TC16;           // bf16 per chunk: QL[t][s], EL[t][s]
constexpr int TC16_KT = D * TC16;                 // bf16 per chunk: k transposed, [key][token]

__device__ __forceinline__ u16 f2h(float x) { return __half_as_ushort(__float2half(fminf(fmaxf(x, -65504.f), 65504.f))); }
__device__ __forceinline__ u32 packh(float a, float b) { return (u32)f2h(a) | ((u32)f2h(b) << 16); }
__device__ __forceinline__ u32 bf2h(u32 x) { return packh(bf_lo(x), bf_hi(x)); }   // two bf16 -> two fp16
#ifdef __CUDACC__
__device__ __forceinline__ void mma_k8(float* C, u32 a0, u32 a1, u32 b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(a0), "r"(a1), "r"(b0), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
#endif
}
#else
#define mma_k8 mma_f16k8
#endif
// one 16x16x16 product as two 16x8x8 ones: the k16 fragments are the two k8 fragments side by side
__device__ __forceinline__ void mma16(float* C, const u32* A, const u32* B) {
    mma_k8(C, A[0], A[1], B[0]);
    mma_k8(C, A[2], A[3], B[1]);
}

// a 16 x 16 A operand from two 16 x 8 accumulators (columns 0-7 and 8-15)
__device__ __forceinline__ void acc_to_a16(const float* c0, const float* c1, u32* A) {
    A[0] = packh(c0[0], c0[1]);
    A[1] = packh(c0[2], c0[3]);
    A[2] = packh(c1[0], c1[1]);
    A[3] = packh(c1[2], c1[3]);
}

template <int F>
__global__ void gdn_tc16_coef_kernel(const u16* __restrict__ qkv, const u16* __restrict__ a, const u16* __restrict__ b,
                                   const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ sc,
                                   u16* __restrict__ mat, u16* __restrict__ kt, int T, int nc, int total, int as) {
    __shared__ float kk[4][TC16][TC16], qk[4][TC16][TC16], qq[4][TC16], st[4][4][TC16];   // per warp; st: rk, rq, gc, beta
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int id = blockIdx.x * (blockDim.x / 32) + wp;
    const bool live = id < total;
    const int ch = live ? id % nc : 0, bh = live ? id / nc : 0;
    const int h = bh % H, bi = bh / H;
    const u16* base = qkv + ((size_t)bi * T + (size_t)ch * TC16) * 6144 + h * D;
    const int g = lane / 4, tid = lane % 4, left = T - ch * TC16;
    if (live) {
        float gkk[2][4], gqk[2][4], gqq[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) gkk[j][i] = gqk[j][i] = gqq[j][i] = 0.f;
#pragma unroll
        for (int blk = 0; blk < D / 16; ++blk) {
            u32 Ak[4], Aq[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {                    // rows g, g + 8; key columns 2 tid, 2 tid + 1 (+ 8)
                const int row = g + (i & 1) * 8, key = blk * 16 + tid * 2 + (i >> 1) * 8;
                Aq[i] = row < left ? bf2h(*(const u32*)(base + (size_t)row * 6144 + key)) : 0u;
                Ak[i] = row < left ? bf2h(*(const u32*)(base + (size_t)row * 6144 + 2048 + key)) : 0u;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                u32 Bk[2], Bq[2];
                const int row = j * 8 + g;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int key = blk * 16 + tid * 2 + i * 8;
                    Bq[i] = row < left ? bf2h(*(const u32*)(base + (size_t)row * 6144 + key)) : 0u;
                    Bk[i] = row < left ? bf2h(*(const u32*)(base + (size_t)row * 6144 + 2048 + key)) : 0u;
                }
                mma16(gkk[j], Ak, Bk);
                mma16(gqk[j], Aq, Bk);
                mma16(gqq[j], Aq, Bq);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = g + (i >> 1) * 8, cl = j * 8 + tid * 2 + (i & 1);
                kk[wp][row][cl] = gkk[j][i];
                qk[wp][row][cl] = gqk[j][i];
                if (row == cl) qq[wp][row] = gqq[j][i];
            }
    }
    __syncthreads();
    if (live && lane < TC16) {
        const int t = lane;
        st[wp][0][t] = rsqrtf(kk[wp][t][t] + L2_EPS);
        st[wp][1][t] = rsqrtf(qq[wp][t] + L2_EPS) * Q_SCALE;
        float gg = 0.f, be = 0.f;
        if (t < left) {
            const size_t j = ((size_t)bi * T + ch * TC16 + t) * as + h;
            gg = -expf(A_log[h]) * softplus(load1<F>(a[j]) + dt[h]);
            be = sigmoid(load1<F>(b[j]));
        }
        st[wp][2][t] = gg;
        st[wp][3][t] = be;
    }
    __syncthreads();
    if (!live || lane >= TC16) return;
    float gc[TC16], run = 0.f;
#pragma unroll
    for (int t = 0; t < TC16; ++t) { run += st[wp][2][t]; gc[t] = run; }
    const int c = lane;                                      // column c of Linv, QL and EL
    float x[TC16];
#pragma unroll
    for (int t = 0; t < TC16; ++t) {
        float s = t == c ? 1.f : 0.f;
        if (t > c) {
            float acc = 0.f;
#pragma unroll
            for (int u = 0; u < t; ++u)
                if (u >= c) acc += expf(gc[t] - gc[u]) * kk[wp][t][u] * st[wp][0][u] * x[u];
            s = -st[wp][3][t] * st[wp][0][t] * acc;
        }
        x[t] = s;
    }
    u16* m = mat + (size_t)id * TC16_MAT;
#pragma unroll
    for (int t = 0; t < TC16; ++t) {
        float acc = 0.f;
#pragma unroll
        for (int u = 0; u <= t; ++u)
            if (u >= c) acc += expf(gc[t] - gc[u]) * qk[wp][t][u] * st[wp][0][u] * x[u];
        m[t * TC16 + c] = f2h(acc * st[wp][1][t]);
        m[TC16 * TC16 + t * TC16 + c] = f2h(expf(run - gc[t]) * st[wp][0][t] * x[t]);
    }
    float* s = sc + (size_t)id * TC16_SC;
    const float Dt = expf(gc[c]);
    s[c] = st[wp][3][c] * Dt * st[wp][0][c];
    s[TC16 + c] = st[wp][3][c];
    s[2 * TC16 + c] = Dt * st[wp][1][c];
    if (c == 0) s[3 * TC16] = expf(run);
    u16* kd = kt + (size_t)id * TC16_KT;                       // k transposed: token c of every key
#pragma unroll
    for (int key = 0; key < D; ++key) kd[key * TC16 + c] = c < left ? f2h(bf_lo(base[(size_t)c * 6144 + 2048 + key])) : (u16)0;
}

__global__ void gdn_tc16_prefill_kernel(const u16* __restrict__ qkv, const float* __restrict__ sc, const u16* __restrict__ mat,
                                      const u16* __restrict__ kt, float* __restrict__ S_out, u16* __restrict__ o, int T,
                                      int nc) {
    const int lane = threadIdx.x & 31, g = lane / 4, tid = lane % 4;
    const int gid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;       // [b][h][value tile]
    const int tile = gid % (D / 16), bh = gid / (D / 16);
    const int h = bh % H, bi = bh / H, col0 = tile * 16;
    const u16* base = qkv + (size_t)bi * T * 6144 + h * D;
    u16* ob = o + (size_t)bi * T * H * D + h * D + col0;
    float S[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) S[n][i] = 0.f;

    for (int ch = 0; ch < nc; ++ch) {
        const size_t cid = (size_t)bh * nc + ch;
        const float* s = sc + cid * TC16_SC;
        const u16* m = mat + cid * TC16_MAT;
        const u16* kd = kt + cid * TC16_KT;
        const u16* row0 = base + (size_t)ch * TC16 * 6144;
        const int left = T - ch * TC16;
        float Yk[2][4], Yq[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) Yk[j][i] = Yq[j][i] = 0.f;
#pragma unroll
        for (int blk = 0; blk < D / 16; ++blk) {
            u32 A[4];
            acc_to_a16(S[2 * blk], S[2 * blk + 1], A);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                u32 Bq[2], Bk[2];
                const int row = j * 8 + g;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int key = blk * 16 + tid * 2 + i * 8;
                    Bq[i] = row < left ? bf2h(*(const u32*)(row0 + (size_t)row * 6144 + key)) : 0u;
                    Bk[i] = row < left ? bf2h(*(const u32*)(row0 + (size_t)row * 6144 + 2048 + key)) : 0u;
                }
                mma16(Yk[j], A, Bk);
                mma16(Yq[j], A, Bq);
            }
        }
        float r[2][4], O[2][4], U[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = j * 8 + tid * 2 + (i & 1), vc = col0 + g + (i >> 1) * 8;
                const float v = tok < left ? bf_lo(row0[(size_t)tok * 6144 + 4096 + vc]) : 0.f;
                r[j][i] = s[TC16 + tok] * v - s[tok] * Yk[j][i];
                O[j][i] = s[2 * TC16 + tok] * Yq[j][i];
                U[j][i] = 0.f;
            }
        u32 A[4];
        acc_to_a16(r[0], r[1], A);
#pragma unroll
        for (int j = 0; j < 2; ++j) {                        // B [k = s, n = t] = M[t][s]
            u32 Bq[2], Be[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int at = (j * 8 + g) * TC16 + tid * 2 + i * 8;
                Bq[i] = *(const u32*)(m + at);
                Be[i] = *(const u32*)(m + TC16 * TC16 + at);
            }
            mma16(O[j], A, Bq);
            mma16(U[j], A, Be);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = j * 8 + tid * 2 + (i & 1);
                if (tok < left) ob[(size_t)(ch * TC16 + tok) * H * D + g + (i >> 1) * 8] = to_bf16(O[j][i]);
            }
        acc_to_a16(U[0], U[1], A);
        const float Dc = s[3 * TC16];
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            u32 B[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) B[i] = *(const u32*)(kd + (n * 8 + g) * TC16 + tid * 2 + i * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) S[n][i] *= Dc;
            mma16(S[n], A, B);
        }
    }
    float* so = S_out + (size_t)bh * D * D;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) so[(n * 8 + tid * 2 + (i & 1)) * D + col0 + g + (i >> 1) * 8] = S[n][i];
}

// sc, mat, kt: scratch of B * H * ceil(T/16) chunks with TC16_SC floats, TC16_MAT bf16 and TC16_KT bf16 each
extern "C" int gdn_prefill_tc16_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt,
                                     void* sc, void* mat, void* kt, void* o, void* S, int B, int T, int as, int fmt, void* stream) {
    const int nc = (T + 15) / 16, total = B * H * nc;
    LAUNCH(gdn_tc16_coef_kernel, (total + 3) / 4, 128,
        (const u16*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log, (const float*)dt, (float*)sc, (u16*)mat, (u16*)kt,
        T, nc, total, as);
    gdn_tc16_prefill_kernel<<<B * H * (D / 16) / 2, 64, 0, (cudaStream_t)stream>>>(
        (const u16*)qkv, (const float*)sc, (const u16*)mat, (const u16*)kt, (float*)S, (u16*)o, T, nc);
    return (int)cudaGetLastError();
}

// ===== single-pass gdn_prefill on tensor cores: bf16 mma m16n8k16 (sm_80 and newer) or fp16 mma m16n8k8 (sm_75) =====
// The 16-token chunk recurrence of gdn_prefill_tc16 with delta = r Linv^T formed explicitly, so that only Linv needs a serial
// computation. One block owns one head of one sequence (or a part of its value columns) and runs a three-stage pipeline over
// the chunks in shared memory:
//     step ch:  helper warps load chunk ch + 2 from global memory and compute the coefficients of chunk ch + 1,
//               VT state warps (16 value columns each) apply chunk ch to S^T, kept in fp32 as 16 accumulators per warp.
// The 16 x 16 triangle is inverted in 8 x 8 blocks, L = [A 0; B C]: the helper solves for inv(A), inv(C) and -inv(C) B at once
// (7 serial steps), and a state warp computes U0 = r0 inv(A)^T, then U1 from [U0, r1]. Operands are read from shared memory
// 16 bytes at a time: lane pair tid of accumulator n holds key word (n / 4) * 16 + tid * 4 + n % 4.
// Every input is read from global memory once, there is no scratch buffer, and a load has a whole step to arrive, so
// neither memory traffic (many heads) nor memory latency (one sequence) is paid twice.
constexpr int PT = 16;                          // tokens per chunk

// Word w of token t's 64-word q or k row in shared memory. Rows are rotated by 4 words per token, so that the eight rows a
// tensor-core operand load touches fall into different memory banks (without it every such load takes eight cycles).
__device__ __forceinline__ int rot(int t, int w) { return t * 64 + ((w + 4 * t) & 63); }

#ifdef __CUDACC__
__device__ __forceinline__ void mma_bf16(float* C, const u32* A, const u32* B) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
#endif
}
#endif

// P = 0: operands are bf16, P = 1: fp16. q and k are converted once, when a helper warp stores them in shared memory.
template <int P> __device__ __forceinline__ void pmma(float* C, const u32* A, const u32* B) {
    if (P) mma16(C, A, B);
    else mma_bf16(C, A, B);
}
template <int P> __device__ __forceinline__ u32 ppack(float a, float b) {
    if (P) return packh(a, b);
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);                     // one conversion instruction for the pair
    return *(const u32*)&v;
}
template <int P> __device__ __forceinline__ u16 pone(float a) { return P ? f2h(a) : to_bf16(a); }
template <int P> __device__ __forceinline__ uint4 pconv(uint4 x) {
    if (P) { x.x = bf2h(x.x); x.y = bf2h(x.y); x.z = bf2h(x.z); x.w = bf2h(x.w); }
    return x;
}
template <int P> __device__ __forceinline__ float psq(u32 x) {
    const float lo = P ? half_bits(x & 0xffffu) : bf_lo(x), hi = P ? half_bits(x >> 16) : bf_hi(x);
    return lo * lo + hi * hi;
}
template <int P> __device__ __forceinline__ void pacc(const float* c0, const float* c1, u32* A) {
    A[0] = ppack<P>(c0[0], c0[1]);
    A[1] = ppack<P>(c0[2], c0[3]);
    A[2] = ppack<P>(c1[0], c1[1]);
    A[3] = ppack<P>(c1[2], c1[3]);
}

// The launch bounds make the compiler keep a block's registers within one SM (at 384 threads that is 168 per thread).
template <int VT, int PH, int P>                // value tiles of 16 columns = state warps; helper warps (4 or 8); format
__global__ __launch_bounds__((VT + PH) * 32, 1) void gdn_pipe_kernel(const uint4* __restrict__ qkv, const u16* __restrict__ a, const u16* __restrict__ b,
                                const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ S_out,
                                uint4* __restrict__ o, int T, int nc, int as, int fmt) {
    __shared__ uint4 sq[3][PT][16], sk[3][PT][16], sv[3][PT][2 * VT];         // ring of raw chunks
    __shared__ float4 kk[PT][4], qk[PT][4];                                   // of chunk ch + 1: [s][t] = k_t . k_s, q_t . k_s
    __shared__ float qq[PT], sg[2][PT], sb[2][PT], lt[PT][PT];                // |q|^2; log decay over tokens 0..t; beta; L^T
    __shared__ float c_ba[2][PT], c_be[2][PT], c_ab[2][PT], c_ev[2][PT], c_dc[2];      // coefficients, by chunk parity
    __shared__ u32 m_li[PT][PT / 2], m_qd[2][PT][PT / 2];                     // block inverse [t][s] of chunk ch; rq_t D(t, s) (q_t . k_s)
    __shared__ uint4 so[VT][32];                                              // a warp's outputs, for 16-byte stores
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane / 4, tid = lane % 4;
    const int part = blockIdx.x % (8 / VT), bh = blockIdx.x / (8 / VT), h = bh % H, bi = bh / H;
    const bool helper = w >= VT;
    const float rate = helper ? -expf(A_log[h]) : 0.f, dth = helper ? dt[h] : 0.f;
    const int hw = w - VT, hid = hw * 32 + lane;
    constexpr int LT = 2 * PH, NL = 16 / LT, NV = VT > PH ? VT / PH : 1;      // loading lanes per token; uint4 per lane
    const uint4* rows = qkv + (size_t)bi * T * 768 + h * 16;                  // 768 uint4 per token; q 0, k 256, v 512
    const u16* pa = a + (size_t)bi * T * as + h;
    const u16* pb = b + (size_t)bi * T * as + h;
    float S[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) S[n][i] = 0.f;

    for (int ch = -2; ch < nc; ++ch) {
        const int r0 = (ch + 3) % 3, r1 = (ch + 4) % 3, r2 = (ch + 5) % 3, p0 = ch & 1, p1 = p0 ^ 1;
        if (helper) {
            // ---- start loading chunk ch + 2 (they arrive while this warp works on chunk ch + 1)
            const int l0 = (ch + 2) * PT, tok = hid / LT, pc = hid % LT;
            uint4 lq[NL], lk[NL], lv[NV];
            u32 la = 0, lb = 0;
            const uint4 zero = make_uint4(0, 0, 0, 0);
            const bool in = l0 + tok < T;
            const uint4* rp = rows + (size_t)(l0 + tok) * 768 + pc;
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                lq[i] = in ? rp[i * LT] : zero;
                lk[i] = in ? rp[256 + i * LT] : zero;
            }
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                const int u = hid + i * 32 * PH, vt = u / (2 * VT);
                lv[i] = u < VT * 32 && l0 + vt < T ? rows[(size_t)(l0 + vt) * 768 + 512 + part * 2 * VT + u % (2 * VT)] : zero;
            }
            const bool lin = hw == 3 && l0 + lane < T && lane < PT;
            if (lin) {
                la = pa[(size_t)(l0 + lane) * as];
                lb = pb[(size_t)(l0 + lane) * as];
            }
            // ---- Gram matrices K K^T and Q K^T of chunk ch + 1. Only t >= s is used, so three warps are enough
            const bool live = ch + 1 >= 0 && ch + 1 < nc;
            if (live && hw < 3) {                            // rows 0-7 | 8-15 of A: K | K, K 8-15 | Q 8-15, Q | Q
                const int j = hw == 1;
                const u32* kb = (const u32*)sk[r1];
                const u32 *lo = hw == 2 ? (const u32*)sq[r1] : kb, *up = hw ? (const u32*)sq[r1] : kb;
                float C[4] = {0.f, 0.f, 0.f, 0.f}, C2[4] = {0.f, 0.f, 0.f, 0.f};     // two shorter chains
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {             // any order of the 128 dimensions gives the same sum
                    const uint4 a0 = *(const uint4*)&lo[rot(j * 8 + g, bp * 16 + tid * 4)], a1 = *(const uint4*)&up[rot(8 + g, bp * 16 + tid * 4)];
                    const uint4 bv = *(const uint4*)&kb[rot(j * 8 + g, bp * 16 + tid * 4)];
                    const u32 A0[4] = {a0.x, a1.x, a0.y, a1.y}, A1[4] = {a0.z, a1.z, a0.w, a1.w}, B0[2] = {bv.x, bv.y}, B1[2] = {bv.z, bv.w};
                    pmma<P>(C, A0, B0);
                    pmma<P>(C2, A1, B1);
                }
                float *G0 = (float*)(hw == 2 ? qk : kk), *G1 = (float*)(hw ? qk : kk);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int s = j * 8 + tid * 2 + i;
                    G0[s * PT + j * 8 + g] = C[i] + C2[i];
                    G1[s * PT + 8 + g] = C[2 + i] + C2[2 + i];
                }
            }
            if (live && hw >= PH - 4) {                      // |q|^2, four tokens per warp
                const int qt = (hw & 3) * 4 + lane / 8;
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 x = sq[r1][qt][(lane % 8 + i * 8 + qt) & 15];
                    s += psq<P>(x.x) + psq<P>(x.y) + psq<P>(x.z) + psq<P>(x.w);
                }
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane % 8 == 0) qq[qt] = s;
            }
            // ---- block inverse of chunk ch, from the L^T of the last step: token s is subtracted from all later tokens of its
            //      block at once, the only serial chain of the coefficients
            if (ch >= 0 && hw == PH - 4) {
                // lanes 0-7: inv(A), 8-15: inv(C), 16-23: -inv(C) B, 24-31: the zero block
                const int c = lane & 15, hi = (lane >> 3) == 1 || (lane >> 3) == 2 ? 8 : 0;
                float x[8];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float4 v = ((const float4*)lt[c & 7])[2 + i];
                    const bool m = (lane >> 3) == 2;
                    x[4 * i] = m ? -v.x : hi + 4 * i == c ? 1.f : 0.f;
                    x[4 * i + 1] = m ? -v.y : hi + 4 * i + 1 == c ? 1.f : 0.f;
                    x[4 * i + 2] = m ? -v.z : hi + 4 * i + 2 == c ? 1.f : 0.f;
                    x[4 * i + 3] = m ? -v.w : hi + 4 * i + 3 == c ? 1.f : 0.f;
                }
#pragma unroll
                for (int s = 0; s < 7; ++s) {
                    float l[8];
#pragma unroll
                    for (int i = (s + 1) / 4; i < 2; ++i) {
                        const float4 v = ((const float4*)lt[hi + s])[hi / 4 + i];
                        l[4 * i] = v.x; l[4 * i + 1] = v.y; l[4 * i + 2] = v.z; l[4 * i + 3] = v.w;
                    }
#pragma unroll
                    for (int u = s + 1; u < 8; ++u) x[u] -= l[u] * x[s];
                }
                u16* li = (u16*)m_li;
#pragma unroll
                for (int u = 0; u < 8; ++u) li[(hi + u) * PT + c] = pone<P>(x[u]);
            }
            __syncthreads();
            // ---- coefficients of chunk ch + 1, every entry on its own
            if (live && (hw & 3) == 0) {                           // L^T[s][t] = beta_t rk_t^2 D(t, s) (k_t . k_s)
                const float* K1 = (const float*)kk;          // symmetric, so it is read as [s][t] like L^T
                const int t = lane & 15;
                const float ft = __fdividef(sb[p1][t], K1[t * 17] + L2_EPS), gt = sg[p1][t];
#pragma unroll
                for (int i = 0; i < 32 / PH; ++i) {
                    const int s = (i + (hw >> 2) * 4) * 2 + (lane >> 4);
                    lt[s][t] = s < t ? ft * __expf(gt - sg[p1][s]) * K1[s * PT + t] : 0.f;
                }
            }
            if (live && (hw & 3) == 1) {
                const int t = lane & 15;
                const float rq = rsqrtf(qq[t] + L2_EPS) * Q_SCALE, gt = sg[p1][t];
                u16* qd = (u16*)m_qd[p1];
#pragma unroll
                for (int i = 0; i < 32 / PH; ++i) {
                    const int s = (i + (hw >> 2) * 4) * 2 + (lane >> 4);
                    qd[t * PT + s] = pone<P>(s <= t ? rq * __expf(gt - sg[p1][s]) * ((const float*)qk)[s * PT + t] : 0.f);
                }
            }
            if (live && hw == 2 && lane < PT) {
                const int t = lane;
                const float rk = rsqrtf(((const float*)kk)[t * 17] + L2_EPS), gt = sg[p1][t], ge = sg[p1][PT - 1];
                const float Dt = __expf(gt), be = sb[p1][t] * rk;
                c_be[p1][t] = be;
                c_ba[p1][t] = be * Dt * rk;
                c_ab[p1][t] = Dt * rsqrtf(qq[t] + L2_EPS) * Q_SCALE;
                c_ev[p1][t] = __expf(ge - gt);
                if (t == 0) c_dc[p1] = __expf(ge);
            }
            // ---- chunk ch + 2 goes into the ring slot that chunk ch - 1 has left
#pragma unroll
            for (int i = 0; i < NL; ++i) {
                sq[r2][tok][(pc + i * LT + tok) & 15] = pconv<P>(lq[i]);
                sk[r2][tok][(pc + i * LT + tok) & 15] = pconv<P>(lk[i]);
            }
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                const int u = hid + i * 32 * PH;
                if (u < VT * 32) sv[r2][u / (2 * VT)][(u + u / (2 * VT)) % (2 * VT)] = lv[i];
            }
            if (hw == 3) {                                   // padding tokens: no decay, no update
                const float av = fmt ? load1<1>((u16)la) : load1<0>((u16)la), bv = fmt ? load1<1>((u16)lb) : load1<0>((u16)lb);
                float pre = lin ? rate * softplus(av + dth) : 0.f, tot = pre;
#pragma unroll
                for (int off = 1; off < PT; off <<= 1) {     // prefix sum over the tokens
                    const float x = __shfl_xor_sync(0xffffffffu, tot, off);
                    if (lane & off) pre += x;
                    tot += x;
                }
                if (lane < PT) {
                    sg[p0][lane] = pre;
                    sb[p0][lane] = lin ? sigmoid(bv) : 0.f;
                }
            }
        } else {
            float Yk[2][4], Yq[2][4];
            const bool live = ch >= 0;
            const u32* qb = (const u32*)sq[r0];
            const u32* kb = (const u32*)sk[r0];
            if (live) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) Yk[j][i] = Yq[j][i] = 0.f;
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {             // S^T k, S^T q
                    u32 A0[4], A1[4];
                    pacc<P>(S[4 * bp], S[4 * bp + 1], A0);
                    pacc<P>(S[4 * bp + 2], S[4 * bp + 3], A1);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int at = rot(j * 8 + g, bp * 16 + tid * 4);
                        const uint4 x = *(const uint4*)&kb[at], y = *(const uint4*)&qb[at];
                        const u32 k0[2] = {x.x, x.y}, k1[2] = {x.z, x.w}, q0[2] = {y.x, y.y}, q1[2] = {y.z, y.w};
                        pmma<P>(Yk[j], A0, k0);
                        pmma<P>(Yq[j], A0, q0);
                        pmma<P>(Yk[j], A1, k1);
                        pmma<P>(Yq[j], A1, q1);
                    }
                }
            }
            __syncthreads();
            if (live) {
                const u16* vb = (const u16*)sv[r0];
                float r[2][4], O[2][4], U[2][4];             // U: rk delta, from r and the block inverse
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int t = j * 8 + tid * 2 + (i & 1);
                        r[j][i] = c_be[p0][t] * bf_lo(vb[t * VT * 16 + (w * 16 + g + (i >> 1) * 8 + t * 8) % (VT * 16)]) - c_ba[p0][t] * Yk[j][i];
                        O[j][i] = c_ab[p0][t] * Yq[j][i];
                        U[j][i] = 0.f;
                    }
                u32 A[4];
                pacc<P>(r[0], r[1], A);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    u32 Bm[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) Bm[i] = m_li[j * 8 + g][tid + i * 4];
                    pmma<P>(U[j], A, Bm);
                    A[2 * j] = ppack<P>(U[j][0], U[j][1]);           // [U0, r1], then [U0, U1]
                    A[2 * j + 1] = ppack<P>(U[j][2], U[j][3]);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    u32 Bm[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) Bm[i] = m_qd[p0][j * 8 + g][tid + i * 4];
                    pmma<P>(O[j], A, Bm);
#pragma unroll
                    for (int i = 0; i < 4; ++i) U[j][i] *= c_ev[p0][j * 8 + tid * 2 + (i & 1)];
                }
                pacc<P>(U[0], U[1], A);
                const float Dc = c_dc[p0];
#pragma unroll
                for (int bp = 0; bp < 4; ++bp) {             // S^T <- Dc S^T + U K; the B operand is K^T, read from K
                    u32 Bm[4][2];
                    const u32 sel = g & 1 ? 0x7632 : 0x5410;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = i * 8 + tid * 2, kw = bp * 16 + (g / 2) * 4;
                        const uint4 x = *(const uint4*)&kb[rot(t, kw)], y = *(const uint4*)&kb[rot(t + 1, kw)];
                        Bm[0][i] = __byte_perm(x.x, y.x, sel);
                        Bm[1][i] = __byte_perm(x.y, y.y, sel);
                        Bm[2][i] = __byte_perm(x.z, y.z, sel);
                        Bm[3][i] = __byte_perm(x.w, y.w, sel);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) S[4 * bp + e][i] *= Dc;
                        pmma<P>(S[4 * bp + e], A, Bm[e]);
                    }
                }
                u16* ow = (u16*)so[w];
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) ow[(j * 8 + tid * 2 + (i & 1)) * 16 + g + (i >> 1) * 8] = to_bf16(O[j][i]);
                __syncwarp();
                const int t = ch * PT + lane / 2;
                if (t < T) o[((size_t)bi * T + t) * 256 + h * 16 + (part * VT + w) * 2 + (lane & 1)] = so[w][lane];
            }
        }
        __syncthreads();
    }
    if (helper) return;
    float* out = S_out + (size_t)bh * D * D + (part * VT + w) * 16 + g;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) out[(((n >> 2) * 16 + tid * 4 + (n & 3)) * 2 + (i & 1)) * D + (i >> 1) * 8] = S[n][i];
}

// vt: value tiles (16 columns each) per block: 8 = a whole head, 4 = half a head with twice the helpers, for few heads;
// prec: 0 = bf16 operands (sm_80 and newer), 1 = fp16 (sm_75)
extern "C" int gdn_prefill_pipe_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt, void* o,
                                       void* S, int B, int T, int as, int fmt, int vt, int prec, void* stream) {
    if (vt != 8 && vt != 4) return (int)cudaErrorInvalidValue;
    const int nc = (T + PT - 1) / PT, blocks = B * H * (8 / vt);
#define PIPE(V, N, P)                                                                                                 \
    gdn_pipe_kernel<V, N, P><<<blocks, (V + N) * 32, 0, (cudaStream_t)stream>>>(                                      \
        (const uint4*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log, (const float*)dt, (float*)S, (uint4*)o, \
        T, nc, as, fmt)
    if (vt == 8) {
        if (prec) PIPE(8, 4, 1);
        else PIPE(8, 4, 0);
    } else {
        if (prec) PIPE(4, 8, 1);
        else PIPE(4, 8, 0);
    }
#undef PIPE
    return (int)cudaGetLastError();
}

// ===== int8-weight GEMM on fp16 tensor cores for decode batches 3..64 (first version: experiments/gemm8tc.cu) =====
// The batch limits per GPU are Q8_MAX_B and the TC8_* constants in gdn_backbone.py.
// y = x W^T for a decode batch, W in int8 with one bf16 scale per output and 64 inputs, on fp16 tensor cores
// (mma m16n8k8, sm_75 and newer). Reuses the gemv8 weight layout (no extra copy):
//   q: [O/32][I/16][32 rows][16 bytes], s: [O/32][I/64][32] bf16.
// Within each 16-wide k chunk the k order is permuted (a sum does not care): lane (g, tid) takes bytes 4tid..4tid+3 of rows
// g and g+8, which are its A fragments for both k8 halves, so a warp reads 8 rows x 16 bytes = one 128-byte line per load.
// The block's slice of x is staged in shared memory once (one barrier). Small matrices split K over blocks (KS); the last
// block of a row block to finish writes y. The partials are added as 64-bit fixed point (2^-30 steps, range +-8e9) with
// integer atomics, which give the same sum in any order: bit-reproducible. The last block zeroes its workspace and counter,
// so the kernel leaves no state.
#ifdef __CUDACC__
__device__ __forceinline__ void mma8(float* C, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(a0), "r"(a1), "r"(b0), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}
#if __CUDA_ARCH__ >= 800                                             // both halves of 16 inputs in one instruction
__device__ __forceinline__ void mma8x2(float* C, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}
#else
__device__ __forceinline__ void mma8x2(float* C, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    mma8(C, a0, a1, b0);
    mma8(C, a2, a3, b1);
}
#endif
// bytes b0, b1 (selector 0x5140) or b2, b3 (0x5342) of q, signed int8 -> two exact fp16: 0x64xx is 1024 + xx, minus 1152
__device__ __forceinline__ u32 i8pair(u32 q, u32 sel) {
    const u32 v = __byte_perm(q ^ 0x80808080u, 0x64646464u, sel);
    const __half2 r = __hsub2(*(const __half2*)&v, __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *(const u32*)&r;
}
__device__ __forceinline__ float ld_cg(const float* p) { return __ldcg(p); }
#else
#define mma8 mma_f16k8
static void mma8x2(float* C, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) { mma8(C, a0, a1, b0); mma8(C, a2, a3, b1); }
static u32 i8pair(u32 q, u32 sel) {
    const int lo = sel == 0x5140u ? 0 : 16;
    const float a = (float)(signed char)((q >> lo) & 0xffu), b = (float)(signed char)((q >> (lo + 8)) & 0xffu);
    return (u32)__half_as_ushort(__float2half(a)) | ((u32)__half_as_ushort(__float2half(b)) << 16);
}
static float ld_cg(const float* p) { return *p; }
#endif

#ifndef GT_MINB
#define GT_MINB 40                                                   // split K until there are this many blocks (tuned on an L4)
#endif
constexpr int GT_W = 8, GT_CH = 128, GT_LD = GT_CH / 2 + 4;   // warps per block; inputs per staged chunk; row stride (u32)
template <int F, int NO, int TW>          // NO: 8-row groups of the batch (B <= 8 NO); TW: 16-row tiles per warp
__global__ void gemm8tc_kernel(const u32* __restrict__ q, const u16* __restrict__ s,
        const u16* __restrict__ x, u16* __restrict__ y, float* __restrict__ ws, int* __restrict__ cnt, int I, int O, int B,
        int KS) {
    extern __shared__ float xsmf[];
    u32* xsm = (u32*)xsmf;                                            // [NO*8][GT_LD] fp16 pairs of one 128-input chunk
    const int Ik = I / KS, k0 = blockIdx.y * Ik;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, tid = lane & 3;
    const int tile0 = (blockIdx.x * GT_W + w) * TW;                  // first 16-row tile of this warp
    const int C16 = I / 16, G64 = I / 64;
    float acc[TW][NO][4];
#pragma unroll
    for (int j = 0; j < TW; ++j)
#pragma unroll
        for (int n = 0; n < NO; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][n][i] = 0.f;
    for (int kc = k0; kc < k0 + Ik; kc += GT_CH) {
    __syncthreads();                                                 // the previous chunk is consumed
    for (int e = t; e < NO * 8 * (GT_CH / 2); e += GT_W * 32) {
        const int r = e / (GT_CH / 2), cc = e % (GT_CH / 2);
        u32 v = 0;
        if (r < B) {
            const u16* p = x + (size_t)r * I + kc + 2 * cc;
            v = F ? *(const u32*)p
                  : (u32)__half_as_ushort(__float2half(bf_lo(p[0]))) | ((u32)__half_as_ushort(__float2half(bf_lo(p[1]))) << 16);
        }
        xsm[r * GT_LD + cc] = v;
    }
    __syncthreads();
    const int c0 = kc / 16;
    for (int c = c0; c < c0 + GT_CH / 16; c += 4) {                  // one 64-input group per iteration
        u32 a[TW][4][2];
#pragma unroll
        for (int j = 0; j < TW; ++j) {
            const int tl = tile0 + j, row = tl * 16 + g;
            const bool ok = row < O;
            const size_t base = (size_t)(tl >> 1) * C16 * 128 + (size_t)((tl & 1) * 16 + g) * 4 + tid;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[j][u][0] = ok ? q[base + (size_t)(c + u) * 128] : 0u;
                a[j][u][1] = ok ? q[base + (size_t)(c + u) * 128 + 32] : 0u;   // row g + 8
            }
        }
        float tmp[TW][NO][4];
#pragma unroll
        for (int j = 0; j < TW; ++j)
#pragma unroll
            for (int n = 0; n < NO; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) tmp[j][n][i] = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            u32 b0[NO], b1[NO];
#pragma unroll
            for (int n = 0; n < NO; ++n) {
                const u32* xr = xsm + (n * 8 + g) * GT_LD + (c + u - c0) * 8 + tid * 2;
                b0[n] = xr[0];
                b1[n] = xr[1];
            }
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const u32 lo0 = i8pair(a[j][u][0], 0x5140u), lo1 = i8pair(a[j][u][1], 0x5140u);
                const u32 hi0 = i8pair(a[j][u][0], 0x5342u), hi1 = i8pair(a[j][u][1], 0x5342u);
#pragma unroll
                for (int n = 0; n < NO; ++n) mma8x2(tmp[j][n], lo0, lo1, hi0, hi1, b0[n], b1[n]);
            }
        }
        const int grp = c / 4;
#pragma unroll
        for (int j = 0; j < TW; ++j) {
            const int tl = tile0 + j;
            if (tl * 16 >= O) continue;
            const u16* sp = s + ((size_t)(tl >> 1) * G64 + grp) * 32 + (tl & 1) * 16 + g;
            const float s0 = bf_lo(sp[0]), s1 = bf_lo(sp[8]);
#pragma unroll
            for (int n = 0; n < NO; ++n) {
                acc[j][n][0] += s0 * tmp[j][n][0];
                acc[j][n][1] += s0 * tmp[j][n][1];
                acc[j][n][2] += s1 * tmp[j][n][2];
                acc[j][n][3] += s1 * tmp[j][n][3];
            }
        }
    }
    }
    // C fragment: rows (outputs) g, g + 8 of the tile; columns (batch) n*8 + 2tid, +1
    if (KS == 1) {
#pragma unroll
        for (int j = 0; j < TW; ++j)
#pragma unroll
            for (int n = 0; n < NO; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int b = n * 8 + tid * 2 + (i & 1), o = (tile0 + j) * 16 + g + (i >> 1) * 8;
                    if (b < B && o < O) y[(size_t)b * O + o] = F ? __half_as_ushort(__float2half(acc[j][n][i])) : to_bf16(acc[j][n][i]);
                }
        return;
    }
#pragma unroll
    for (int j = 0; j < TW; ++j)
#pragma unroll
        for (int n = 0; n < NO; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int b = n * 8 + tid * 2 + (i & 1), o = (tile0 + j) * 16 + g + (i >> 1) * 8;
                if (b < B && o < O)
                    atomicAdd((unsigned long long*)ws + (size_t)b * O + o,
                              (unsigned long long)__float2ll_rn(acc[j][n][i] * 1073741824.f));
            }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (t == 0) last = atomicAdd(cnt + blockIdx.x, 1) == KS - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int r0 = blockIdx.x * GT_W * 16 * TW, rows = min(GT_W * 16 * TW, O - r0);
    for (int e = t; e < B * rows; e += GT_W * 32) {
        const int b = e / rows, o = r0 + e % rows;
        long long* p = (long long*)ws + (size_t)b * O + o;
        const float v = __ll2float_rn(__ldcg(p)) * 9.31322574615478515625e-10f;     // * 2^-30
        *p = 0;
        y[(size_t)b * O + o] = F ? __half_as_ushort(__float2half(v)) : to_bf16(v);
    }
    if (t == 0) cnt[blockIdx.x] = 0;
}

// ws: wscap floats, used as B * O 64-bit sums when K is split (only if 2 B O <= wscap); ws and cnt (>= ceil(O / 128)
// ints) zero on the first call, and the kernel leaves them zero
extern "C" int gemm8tc_launch(const void* q, const void* s, const void* x, void* y, void* ws, void* cnt, int I, int O, int B,
                              int fmt, int wscap, void* stream) {
    if (B < 1 || B > 64 || I % GT_CH || O % 32) return (int)cudaErrorInvalidValue;
    const int NO = B <= 8 ? 1 : B <= 16 ? 2 : B <= 32 ? 4 : 8;
    const int TW = O >= GT_W * 32 * 80 ? 2 : 1;                     // two tiles per warp only when blocks stay plentiful
    const int rb = (O + GT_W * 16 * TW - 1) / (GT_W * 16 * TW);
    int KS = 1;                                                      // split K only to give the SMs enough blocks
    while (rb * KS < GT_MINB && KS < I / GT_CH) {
        int n = KS + 1;
        while ((I / GT_CH) % n) ++n;
        if ((size_t)2 * B * O > (size_t)wscap) break;
        KS = n;
    }
    const size_t sh = (size_t)NO * 8 * GT_LD * 4;
    const dim3 grid(rb, KS);
#define G8(F, N, T) gemm8tc_kernel<F, N, T><<<grid, GT_W * 32, sh, (cudaStream_t)stream>>>((const u32*)q, (const u16*)s,         (const u16*)x, (u16*)y, (float*)ws, (int*)cnt, I, O, B, KS)
#define G8N(F, T) do { if (NO == 1) G8(F, 1, T); else if (NO == 2) G8(F, 2, T); else if (NO == 4) G8(F, 4, T); else G8(F, 8, T); } while (0)
    if (fmt) { if (TW == 2) G8N(1, 2); else G8N(1, 1); }
    else { if (TW == 2) G8N(0, 2); else G8N(0, 1); }
#undef G8N
#undef G8
    return (int)cudaGetLastError();
}

// ===== causal attention for prompts on fp16 tensor cores (mma m16n8k8, sm_75) =====
// q, out [B*8, T, 256]; kc, vc [B*2, cap, 256] in fp16; heads 0-3 of a sequence use key head 0, heads 4-7 key head 1.
// One block: FA_M query tokens of one head against all keys up to the diagonal, FA_N at a time. Scores never leave the
// chip: the softmax is computed on the fly (running row maximum and sum, fp32), as in FlashAttention. Eight warps: 16
// queries x half of the 256 channels each. The two halves of a score are added through shared memory; then each warp
// multiplies the probabilities with its half of the values. The next keys and values are requested before the current
// ones are used. Longest blocks first.
// Row strides in shared memory are padded so that the 32 threads of a warp always hit 32 different banks.
constexpr int FA_KS = 132, FA_VS = 264, FA_SH = (32 * FA_KS + 16 * FA_VS + 8 * 16 * 32) * 4;   // words per row; bytes
constexpr int FA_M = 64, FA_N = 32, FA_H = 8, FA_KV = 2;

__global__ void attn_fa_kernel(const u32* __restrict__ q, const uint4* __restrict__ kc, const uint4* __restrict__ vc,
                               u32* __restrict__ out, int B, int T, int cap) {
    extern __shared__ uint4 fa_sh[];
    u32* sk = (u32*)fa_sh;                          // keys [token][256 fp16]
    u32* sv = sk + FA_N * FA_KS;                    // values [token pair][channel]
    float* ex = (float*)(sv + FA_N / 2 * FA_VS);    // partial scores [warp][16][lane]
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, g = lane >> 2, c = lane & 3;
    const int heads = B * FA_H, hd = blockIdx.x % heads, nq = (T + FA_M - 1) / FA_M;
    const int q0 = (nq - 1 - (int)blockIdx.x / heads) * FA_M, r0 = q0 + (wp & 3) * 16 + g, r1 = r0 + 8, hf = wp >> 2;
    const size_t kh = (size_t)(hd / FA_H * FA_KV + hd % FA_H / (FA_H / FA_KV)) * cap;
    const uint4 *kp = kc + kh * 32 + lane, *vp = vc + kh * 32 + lane;
    u32 qa[16][2];
    {
        const u32* qp = q + (size_t)hd * T * 128 + hf * 64 + c;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            qa[k][0] = r0 < T ? qp[(size_t)r0 * 128 + k * 4] : 0u;
            qa[k][1] = r1 < T ? qp[(size_t)r1 * 128 + k * 4] : 0u;
        }
    }
    const int ke = (min(q0 + FA_M, T) + FA_N - 1) / FA_N;
    float O[16][4], mx0 = -1e30f, mx1 = -1e30f, l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) O[n][i] = 0.f;
    uint4 kn[4], vn[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kn[i] = kp[(size_t)min(i * 8 + wp, T - 1) * 32];
        vn[i] = vp[(size_t)min((i / 2 * 8 + wp) * 2 + (i & 1), T - 1) * 32];
    }
    for (int j = 0; j < ke; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*)(sk + (i * 8 + wp) * FA_KS + lane * 4) = kn[i];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u32* d = sv + (i * 8 + wp) * FA_VS + lane * 8;
            const uint4 a = vn[2 * i], b = vn[2 * i + 1];
            d[0] = (a.x & 0xffffu) | (b.x << 16); d[1] = (a.x >> 16) | (b.x & 0xffff0000u);
            d[2] = (a.y & 0xffffu) | (b.y << 16); d[3] = (a.y >> 16) | (b.y & 0xffff0000u);
            d[4] = (a.z & 0xffffu) | (b.z << 16); d[5] = (a.z >> 16) | (b.z & 0xffff0000u);
            d[6] = (a.w & 0xffffu) | (b.w << 16); d[7] = (a.w >> 16) | (b.w & 0xffff0000u);
        }
        __syncthreads();
        if (j + 1 < ke) {
            const int t0 = (j + 1) * FA_N;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kn[i] = kp[(size_t)min(t0 + i * 8 + wp, T - 1) * 32];
                vn[i] = vp[(size_t)min(t0 + (i / 2 * 8 + wp) * 2 + (i & 1), T - 1) * 32];
            }
        }
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = 0.f;
            const u32* b = sk + (n * 8 + g) * FA_KS + hf * 64 + c;
#pragma unroll
            for (int k = 0; k < 16; ++k) mma_k8(s[n], qa[k][0], qa[k][1], b[k * 4]);
#pragma unroll
            for (int i = 0; i < 4; ++i) ex[(wp * 16 + n * 4 + i) * 32 + lane] = s[n][i];
        }
        __syncthreads();
        const bool diag = (j + 1) * FA_N > q0;
        float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = j * FA_N + n * 8 + c * 2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[n][i] = (s[n][i] + ex[((wp ^ 4) * 16 + n * 4 + i) * 32 + lane]) * 0.0625f;          // 256^-0.5
                if (diag && col + (i & 1) > (i < 2 ? r0 : r1)) s[n][i] = -1e30f;
            }
            m0 = fmaxf(m0, fmaxf(s[n][0], s[n][1]));
            m1 = fmaxf(m1, fmaxf(s[n][2], s[n][3]));
        }
#pragma unroll
        for (int o = 1; o < 4; o *= 2) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }
        m0 = fmaxf(m0, mx0);
        m1 = fmaxf(m1, mx1);
        if (m0 != mx0 || m1 != mx1) {
            const float f0 = __expf(mx0 - m0), f1 = __expf(mx1 - m1);
            l0 *= f0; l1 *= f1;
#pragma unroll
            for (int n = 0; n < 16; ++n) { O[n][0] *= f0; O[n][1] *= f0; O[n][2] *= f1; O[n][3] *= f1; }
            mx0 = m0; mx1 = m1;
        }
        u32 pa[4][2];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float a = __expf(s[n][0] - m0), b = __expf(s[n][1] - m0), d = __expf(s[n][2] - m1), e = __expf(s[n][3] - m1);
            l0 += a + b; l1 += d + e;
            pa[n][0] = packh(a, b);
            pa[n][1] = packh(d, e);
        }
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_k8(O[n], pa[k][0], pa[k][1], sv[(k * 4 + c) * FA_VS + hf * 128 + n * 8 + g]);
        __syncthreads();
    }
#pragma unroll
    for (int o = 1; o < 4; o *= 2) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    l0 = 1.f / l0; l1 = 1.f / l1;
    u32* op = out + (size_t)hd * T * 128 + hf * 64 + c;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        if (r0 < T) op[(size_t)r0 * 128 + n * 4] = packh(O[n][0] * l0, O[n][1] * l0);
        if (r1 < T) op[(size_t)r1 * 128 + n * 4] = packh(O[n][2] * l1, O[n][3] * l1);
    }
}

extern "C" int attn_fa_launch(const void* q, const void* kc, const void* vc, void* out, int B, int T, int cap, void* stream) {
    static const int once = (int)cudaFuncSetAttribute(attn_fa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SH);
    if (once) return once;
    attn_fa_kernel<<<(T + FA_M - 1) / FA_M * B * FA_H, 256, FA_SH, (cudaStream_t)stream>>>((const u32*)q, (const uint4*)kc,
                                                                                    (const uint4*)vc, (u32*)out, B, T, cap);
    return (int)cudaGetLastError();
}

// ===== LM head for one sequence: int4 scan, then int8 for the tokens that matter =====
// At batch 1 a step is limited by reading weights and the head is a third of them. Pass 1 computes every logit from int4
// weights (half the bytes) and the largest one. Pass 2 recomputes, from the int8 weights, each logit within `margin` of it,
// that is every token whose probability is at least e^-margin of the best token's. All others keep their int4 logit.
// q4 [O/32][I/32][32 rows][16 bytes], two weights per byte (low half first), one fp16-exact bf16 scale per 64 inputs; fp16 x, y.
constexpr float H4_FIX = 65536.f;                                   // the maximum is kept as a 16.16 fixed-point integer
__global__ void head4_scan_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u64* __restrict__ x,
                                  u16* __restrict__ y, int* __restrict__ best, int I) {
    extern __shared__ float4 h4x[];
    __shared__ float sum[8][32];
    const int t = threadIdx.x, lane = t & 31, seg = t >> 5, G8 = I / 512, g0 = seg * G8;
    const uint4* wp = w + (size_t)blockIdx.x * (I / 32) * 32 + lane;
    const u16* sp = s + (size_t)blockIdx.x * (I / 64) * 32 + lane;
    for (int i = t; i < I / 4; i += blockDim.x) {
        const u64 v = x[i];
        const u32 lo = (u32)v, hi = (u32)(v >> 32);
        h4x[i] = make_float4(half_bits(lo & 0xffffu), half_bits(lo >> 16), half_bits(hi & 0xffffu), half_bits(hi >> 16));
    }
    uint4 p[2];
    p[0] = wp[g0 * 2 * 32];
    p[1] = wp[(g0 * 2 + 1) * 32];
    __syncthreads();
    float acc = 0.f;
    for (int g = g0; g < g0 + G8; ++g) {
        if (g > g0) {
            p[0] = wp[g * 2 * 32];
            p[1] = wp[(g * 2 + 1) * 32];
        }
        float a = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {                              // 4 weights of one 16-bit piece
            const uint4 q = p[m / 8];
            const u32 z = (m % 8 < 2 ? q.x : m % 8 < 4 ? q.y : m % 8 < 6 ? q.z : q.w) >> (m % 2 * 16);
            const float4 v = h4x[g * 16 + m];
            a += (float)((int)(z << 28) >> 28) * v.x;
            a += (float)((int)(z << 24) >> 28) * v.y;
            a += (float)((int)(z << 20) >> 28) * v.z;
            a += (float)((int)(z << 16) >> 28) * v.w;
        }
        acc += bf_lo(sp[g * 32]) * a;
    }
    sum[seg][lane] = acc;
    __syncthreads();
    if (seg) return;
#pragma unroll
    for (int i = 1; i < 8; ++i) acc += sum[i][lane];
    y[blockIdx.x * 32 + lane] = __half_as_ushort(__float2half(acc));
    float m = acc;
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (lane == 0) atomicMax(best, (int)(m * H4_FIX));
}

__global__ void head4_rescore_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const uint4* __restrict__ x,
                                     u16* __restrict__ y, const int* __restrict__ best, int I, int O, float margin) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, lane = o & 31;
    if (o >= O) return;
    if (half_bits(y[o]) < (float)*best * (1.f / H4_FIX) - margin) return;
    const uint4* wp = w + (size_t)(o >> 5) * (I / 16) * 32 + lane;
    const u16* sp = s + (size_t)(o >> 5) * (I / 64) * 32 + lane;
    float acc = 0.f;
    for (int g = 0; g < I / 64; ++g) {
        float a = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 q = wp[(g * 4 + c) * 32], v0 = x[g * 8 + c * 2], v1 = x[g * 8 + c * 2 + 1];
            const u32 qs[4] = {q.x, q.y, q.z, q.w}, v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int k = 0; k < 16; ++k)
                a += (float)(signed char)(qs[k / 4] >> (k % 4 * 8)) * half_bits(k & 1 ? v[k / 2] >> 16 : v[k / 2] & 0xffffu);
        }
        acc += bf_lo(sp[g * 32]) * a;
    }
    y[o] = __half_as_ushort(__float2half(acc));
}

extern "C" int head4_launch(const void* q4, const void* s4, const void* q8, const void* s8, const void* x, void* y, void* best,
                            int I, int O, float margin, void* stream) {
    if (I % 512 || O % 32) return (int)cudaErrorInvalidValue;
    const size_t shx = I * sizeof(float);
    cudaMemsetAsync(best, 0x80, 4, (cudaStream_t)stream);            // a very negative integer
    head4_scan_kernel<<<O / 32, 256, shx, (cudaStream_t)stream>>>((const uint4*)q4, (const u16*)s4, (const u64*)x, (u16*)y,
                                                                  (int*)best, I);
    head4_rescore_kernel<<<(O + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const uint4*)q8, (const u16*)s8, (const uint4*)x,
                                                                            (u16*)y, (const int*)best, I, O, margin);
    return (int)cudaGetLastError();
}
