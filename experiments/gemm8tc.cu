// y = x W^T for a decode batch (5..64 rows), W in int8 with one bf16 scale per output and 64 inputs, on fp16 tensor cores
// (mma m16n8k8, sm_75). Appended to gdn_kernels.cu. Reuses the gemv8 weight layout (no extra copy):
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
// bytes b0, b1 (selector 0x5140) or b2, b3 (0x5342) of q, signed int8 -> two exact fp16: 0x64xx is 1024 + xx, minus 1152
__device__ __forceinline__ u32 i8pair(u32 q, u32 sel) {
    const u32 v = __byte_perm(q ^ 0x80808080u, 0x64646464u, sel);
    const __half2 r = __hsub2(*(const __half2*)&v, __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *(const u32*)&r;
}
__device__ __forceinline__ float ld_cg(const float* p) { return __ldcg(p); }
#else
#define mma8 mma_f16k8
static u32 i8pair(u32 q, u32 sel) {
    const int lo = sel == 0x5140u ? 0 : 16;
    const float a = (float)(signed char)((q >> lo) & 0xffu), b = (float)(signed char)((q >> (lo + 8)) & 0xffu);
    return (u32)__half_as_ushort(__float2half(a)) | ((u32)__half_as_ushort(__float2half(b)) << 16);
}
static float ld_cg(const float* p) { return *p; }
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
                for (int n = 0; n < NO; ++n) {
                    mma8(tmp[j][n], lo0, lo1, b0[n]);
                    mma8(tmp[j][n], hi0, hi1, b1[n]);
                }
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
    int KS = 1;                                                      // split K only to give 40 SMs at least ~80 blocks
    while (rb * KS < 80 && KS < I / GT_CH) {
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
