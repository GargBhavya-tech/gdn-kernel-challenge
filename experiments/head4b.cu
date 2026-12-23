// ===== int4 scan of the LM head for a decode batch, on fp16 tensor cores =====
// Appended to gdn_kernels.cu. y = x W4^T for up to 8 NO rows, weights and scales in the layout of head4 ([O/32][I/32][32 rows]
// [16 bytes], two weights per byte), and best[b] = the largest logit of row b in 16.16 fixed point. As in gemm8tc the inputs are
// permuted inside a piece of 32: lane (g, tid) takes bytes 4tid .. 4tid + 3 of rows g and g + 8, eight weights each, which are its
// A fragments for two 16 x 8 x 16 multiplies. A nibble becomes an exact fp16 by 0x640n = 1024 + n, minus 1032.
#ifdef __CUDACC__
__device__ __forceinline__ u32 i4pair(u32 q) {                       // the two low nibbles, stored with an offset of 8
    const u32 v = 0x64006400u | (q & 0xfu) | ((q & 0xf0u) << 12);
    const __half2 r = __hsub2(*(const __half2*)&v, __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408)));
    return *(const u32*)&r;
}
#else
static u32 i4pair(u32 q) {
    return (u32)__half_as_ushort(__float2half((float)(q & 15u) - 8.f)) | ((u32)__half_as_ushort(__float2half((float)((q >> 4) & 15u) - 8.f)) << 16);
}
#endif

template <int NO, int TW>
__global__ void head4b_scan_kernel(const u32* __restrict__ q, const u16* __restrict__ s, const u16* __restrict__ x,
                                   u16* __restrict__ y, int* __restrict__ best, int I, int O, int B) {
    extern __shared__ float xsmf[];
    __shared__ float mx[GT_W][NO * 8];
    u32* xsm = (u32*)xsmf;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, tid = lane & 3;
    const int tile0 = (blockIdx.x * GT_W + w) * TW, P32 = I / 32, G64 = I / 64;
    float acc[TW][NO][4];
#pragma unroll
    for (int j = 0; j < TW; ++j)
#pragma unroll
        for (int n = 0; n < NO; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][n][i] = 0.f;
    for (int kc = 0; kc < I; kc += GT_CH) {
        __syncthreads();
        for (int e = t; e < NO * 8 * (GT_CH / 2); e += GT_W * 32) {
            const int r = e / (GT_CH / 2), cc = e % (GT_CH / 2);
            xsm[r * GT_LD + cc] = r < B ? *(const u32*)(x + (size_t)r * I + kc + 2 * cc) : 0u;
        }
        __syncthreads();
        for (int c = 0; c < GT_CH / 64; ++c) {                       // one 64-input group
            const int grp = kc / 64 + c;
            u32 a[TW][2][2];
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const int tl = tile0 + j;
                const bool ok = tl * 16 < O;
                const size_t base = ((size_t)(tl >> 1) * P32 + grp * 2) * 128 + (size_t)((tl & 1) * 16 + g) * 4 + tid;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    a[j][u][0] = (ok ? q[base + u * 128] : 0u) ^ 0x88888888u;
                    a[j][u][1] = (ok ? q[base + u * 128 + 32] : 0u) ^ 0x88888888u;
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
            for (int u = 0; u < 4; ++u) {                            // u / 2: piece of 32 inputs, u % 2: half of the lane's bytes
                u32 b0[NO], b1[NO];
#pragma unroll
                for (int n = 0; n < NO; ++n) {
                    const u32* xr = xsm + (n * 8 + g) * GT_LD + c * 32 + (u >> 1) * 16 + tid * 4 + (u & 1) * 2;
                    b0[n] = xr[0];
                    b1[n] = xr[1];
                }
#pragma unroll
                for (int j = 0; j < TW; ++j) {
                    const u32 r0 = a[j][u >> 1][0] >> ((u & 1) * 16), r1 = a[j][u >> 1][1] >> ((u & 1) * 16);
                    const u32 l0 = i4pair(r0), l1 = i4pair(r1), h0 = i4pair(r0 >> 8), h1 = i4pair(r1 >> 8);
#pragma unroll
                    for (int n = 0; n < NO; ++n) mma8x2(tmp[j][n], l0, l1, h0, h1, b0[n], b1[n]);
                }
            }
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
#pragma unroll
    for (int n = 0; n < NO; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = n * 8 + tid * 2 + i;
            float m = -32768.f;
#pragma unroll
            for (int j = 0; j < TW; ++j)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int o = (tile0 + j) * 16 + g + k * 8;
                    if (b < B && o < O) {
                        y[(size_t)b * O + o] = __half_as_ushort(__float2half(acc[j][n][k * 2 + i]));
                        m = fmaxf(m, acc[j][n][k * 2 + i]);
                    }
                }
#pragma unroll
            for (int d = 16; d >= 4; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
            if (g == 0) mx[w][b] = m;
        }
    __syncthreads();
    if (t < B) {
        float m = mx[0][t];
#pragma unroll
        for (int i = 1; i < GT_W; ++i) m = fmaxf(m, mx[i][t]);
        atomicMax(best + t, (int)(fminf(m, 32767.f) * H4_FIX));
    }
}

extern "C" int head4b_scan_launch(const void* q4, const void* s4, const void* x, void* y, void* best, int I, int O, int B,
                                  void* stream) {
    if (B < 1 || B > 64 || I % GT_CH || O % 32) return (int)cudaErrorInvalidValue;
    const int NO = B <= 8 ? 1 : B <= 16 ? 2 : B <= 32 ? 4 : 8;
    const size_t sh = (size_t)NO * 8 * GT_LD * 4;
    const int grid = (O + GT_W * 32 - 1) / (GT_W * 32);
    cudaMemsetAsync(best, 0x80, 4 * B, (cudaStream_t)stream);
#define H4B(N) head4b_scan_kernel<N, 2><<<grid, GT_W * 32, sh, (cudaStream_t)stream>>>((const u32*)q4, (const u16*)s4, (const u16*)x, (u16*)y, (int*)best, I, O, B)
    if (NO == 1) H4B(1); else if (NO == 2) H4B(2); else if (NO == 4) H4B(4); else H4B(8);
#undef H4B
    return (int)cudaGetLastError();
}
