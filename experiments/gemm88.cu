// Experiment, not part of the submission: int8 x int8 prefill matmul. Correct, but only 4% faster than cuBLAS bf16 on an L4
// (62.3 against 65.1 ms for the sliced input projections and MLPs), and it costs accuracy. Compiled after gdn_kernels.cu.
// ===== prefill matmuls on int8 tensor cores: int8 weights times int8 activations =====
// y[r, o] = sum over groups g of 64 inputs: sw[o, g] * sx[r, g] * (integer dot product of 64 int8 pairs). One scale per group
// on BOTH sides keeps large activations from spoiling the precision of the others. The products run as mma m16n8k16 s8 x s8,
// twice the peak rate of bf16. Weights and activations share the layout of gemv8: q [N/32][I/16][32 rows][16 bytes],
// s [N/32][I/64][32] bf16. In it, lane t of a warp finds its operand fragment at word t, so no ldmatrix is needed.
// One block: 128 outputs x 128 rows, one group at a time through two shared-memory slots; the next group is requested from
// global memory before the current one is computed. fp32 sums stay in registers.
// Integer to float without a conversion: the sums start at the bits of 12582912.f = 1.5 * 2^23, where a float has steps of 1,
// so the result read as a float is 12582912 + sum exactly (|sum| <= 64 * 127^2 < 2^22).
#ifdef __CUDACC__
__device__ __forceinline__ void mma_s8(u32* C, u32 a0, u32 a1, u32 b0, const u32* Z) {                       // C = Z + A B
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
                 : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(Z[0]), "r"(Z[1]), "r"(Z[2]), "r"(Z[3]));
}
#endif
constexpr u32 I2F_BITS = 0x4b400000u;
constexpr int G88_O = 128;                                          // outputs per block

constexpr int G88_T = 256, G88_SLOT = G88_T * 4 + G88_T / 4;         // threads; uint4 per slot: operands, then scales
#ifdef G88_BLOCKS                                                    // blocks per SM the registers must leave room for
#define G88_BOUNDS __launch_bounds__(256, G88_BLOCKS)
#else
#define G88_BOUNDS
#endif

// Thread t moves one whole row of a group: t < 128 the weights of output t, else the activations of row t - 128. It reads the
// 64 bytes as four 16-byte pieces, transposes them in registers, and stores them so that a warp's fragments for all four
// products of a group are one 16-byte load per lane: load units, not tensor cores, were the limit with 4-byte loads.
template <int F>
__global__ void G88_BOUNDS gemm88_kernel(const uint4* __restrict__ w, const u16* __restrict__ sw, const uint4* __restrict__ x,
                              const u16* __restrict__ sx, uint4* __restrict__ y, int I, int O, int R) {
    extern __shared__ uint4 g88_sh[];
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5, g = lane >> 2, tid = lane & 3;
    const int wm = wp & 1, wn = wp >> 1, G = I / 64;                  // the warp's 64 outputs and 32 rows
    const bool isx = t >= G88_O;
    const int row = t & (G88_O - 1), T = (isx ? blockIdx.y : blockIdx.x) * 4 + (row >> 5);
    const bool live = T < (isx ? (R + 31) / 32 : O / 32);
    const uint4* src = (isx ? x : w) + (size_t)T * G * 128 + (row & 31);
    const u16* ssrc = (isx ? sx : sw) + (size_t)T * G * 32 + (row & 31);
    // scales: of weights as pairs (output r, r + 8), of activations in row order; both one 8-byte load per lane
    const int spos = isx ? G88_O + row : (row >> 4) * 16 + (row & 7) * 2 + ((row >> 3) & 1);
    uint4 pl[4];
    float ps;
    auto fetch = [&](int kg) {
#pragma unroll
        for (int c = 0; c < 4; ++c) pl[c] = live ? src[(size_t)kg * 128 + c * 32] : make_uint4(0u, 0u, 0u, 0u);
        ps = live ? bf_lo(ssrc[(size_t)kg * 32]) : 0.f;
    };
    auto put = [&](int slot) {
        uint4* d = g88_sh + slot * G88_SLOT;
        d[t * 4] = make_uint4(pl[0].x, pl[1].x, pl[2].x, pl[3].x);
        d[t * 4 + 1] = make_uint4(pl[0].y, pl[1].y, pl[2].y, pl[3].y);
        d[t * 4 + 2] = make_uint4(pl[0].z, pl[1].z, pl[2].z, pl[3].z);
        d[t * 4 + 3] = make_uint4(pl[0].w, pl[1].w, pl[2].w, pl[3].w);
        ((float*)(d + G88_T * 4))[spos] = ps;
    };
    const u32 Z[4] = {I2F_BITS, I2F_BITS, I2F_BITS, I2F_BITS};
    float acc[4][4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][i][c] = 0.f;
    fetch(0);
    put(0);
    __syncthreads();
    for (int kg = 0; kg < G; ++kg) {
        if (kg + 1 < G) fetch(kg + 1);
        const uint4* sl = g88_sh + (kg & 1) * G88_SLOT;
        const float2* fw = (const float2*)(sl + G88_T * 4);
        const float2* fx = fw + G88_O / 2;
        uint4 b[4];
        float2 sb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {                               // 8-row tile i of this warp
            b[i] = sl[(G88_O + (wn * 4 + i) * 8) * 4 + lane];
            sb[i] = fx[(wn * 4 + i) * 4 + tid];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {                               // 16-output tile j
            const int jb = wm * 4 + j;
            const uint4 a0 = sl[jb * 64 + lane], a1 = sl[jb * 64 + 32 + lane];
            const float2 sa = fw[jb * 8 + g];
            u32 c[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_s8(c[i], a0.x, a1.x, b[i].x, Z);
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_s8(c[i], a0.y, a1.y, b[i].y, c[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_s8(c[i], a0.z, a1.z, b[i].z, c[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_s8(c[i], a0.w, a1.w, b[i].w, c[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 4; ++k)
#ifdef G88_NOSCALE                                                   // speed diagnosis only: wrong results
                    acc[j][i][k] += __uint_as_float(c[i][k]);
#else
                    acc[j][i][k] += (__uint_as_float(c[i][k]) - 12582912.f) * ((k < 2 ? sa.x : sa.y) * (k & 1 ? sb[i].y : sb[i].x));
#endif
        }
        if (kg + 1 < G) put((kg + 1) & 1);
        __syncthreads();
    }
    u16* os = (u16*)g88_sh;                                          // [128 rows][128 outputs], then 16-byte stores
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = (wn * 4 + i) * 8 + tid * 2 + (k & 1), o = (wm * 4 + j) * 16 + g + (k >> 1) * 8;
                os[r * G88_O + o] = F ? __half_as_ushort(__float2half(acc[j][i][k])) : to_bf16(acc[j][i][k]);
            }
    __syncthreads();
    for (int e = t; e < 128 * (G88_O / 8); e += G88_T) {
        const int r = blockIdx.y * 128 + e / (G88_O / 8), o = blockIdx.x * G88_O + e % (G88_O / 8) * 8;
        if (r < R && o < O) y[(size_t)r * (O / 8) + o / 8] = g88_sh[e];
    }
}

// Activations to int8 in the layout above, one scale per row and 64 inputs. One warp: 32 rows x 64 inputs, a row per lane, so
// each of its stores is 512 consecutive bytes. SW = 1: x = silu(gate) * up from rows of [gate(I) | up(I)], as in swiglu.
template <int F, int SW>
__global__ void quant_rows_kernel(const uint4* __restrict__ x, uint4* __restrict__ q, u16* __restrict__ s, int I, int R) {
    const int lane = threadIdx.x & 31, G = I / 64, id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int T = id / G, g = id % G, r = T * 32 + lane;
    if (T >= (R + 31) / 32) return;
    float v[64], mx = 0.f;
    uint4 a[8], b[8];
    const uint4* p = x + (size_t)r * (I / 8 * (SW + 1)) + g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = r < R ? p[i] : make_uint4(0u, 0u, 0u, 0u);
        if (SW) b[i] = r < R ? p[I / 8 + i] : make_uint4(0u, 0u, 0u, 0u);
    }
    auto val = [](u32 w, int h) { return F ? half_bits((u16)(h ? w >> 16 : w)) : (h ? bf_hi(w) : bf_lo(w)); };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const u32 aw[4] = {a[i].x, a[i].y, a[i].z, a[i].w}, bw[4] = {b[i].x, b[i].y, b[i].z, b[i].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = val(aw[k >> 1], k & 1);
            if (SW) f = silu(f) * val(bw[k >> 1], k & 1);
            v[i * 8 + k] = f;
            mx = fmaxf(mx, fabsf(f));
        }
    }
    const u16 sc = to_bf16(mx * (1.f / 127.f));
    const float sf = bf_lo(sc), inv = sf > 0.f ? 1.f / sf : 0.f;
    s[((size_t)T * G + g) * 32 + lane] = sc;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        u32 o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            o[k] = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                o[k] |= ((u32)__float2int_rn(fminf(fmaxf(v[c * 16 + k * 4 + j] * inv, -127.f), 127.f)) & 0xffu) << (8 * j);
        }
        q[((size_t)T * G + g) * 128 + c * 32 + lane] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

extern "C" int gemm88_launch(const void* w, const void* sw, const void* x, const void* sx, void* y, int I, int O, int R, int fmt,
                             void* stream) {
    if (I % 64 || O % 32) return (int)cudaErrorInvalidValue;
    const dim3 grid((O + G88_O - 1) / G88_O, (R + 127) / 128);
    const size_t sh = 2 * 16 * (size_t)G88_SLOT;
#define G88(F) gemm88_kernel<F><<<grid, G88_T, sh, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)sw, (const uint4*)x, \
        (const u16*)sx, (uint4*)y, I, O, R)
    if (fmt) G88(1); else G88(0);
#undef G88
    return (int)cudaGetLastError();
}

extern "C" int quant_rows_launch(const void* x, void* q, void* s, int I, int R, int swiglu, int fmt, void* stream) {
    const int blocks = ((R + 31) / 32 * (I / 64) + 7) / 8;
#define QR(F, S) quant_rows_kernel<F, S><<<blocks, 256, 0, (cudaStream_t)stream>>>((const uint4*)x, (uint4*)q, (u16*)s, I, R)
    if (swiglu) { if (fmt) QR(1, 1); else QR(0, 1); }
    else { if (fmt) QR(1, 0); else QR(0, 0); }
#undef QR
    return (int)cudaGetLastError();
}
