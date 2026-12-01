// y = W x for a small batch, W in int8 (one bf16 scale per output and 64 inputs), on fp16 tensor cores (sm_70 and newer).
// Appended to gdn_kernels.cu. Weight-byte traffic is half of fp16; int8 is widened to fp16 in the kernel (exact).
// Layout: w [O/16][I/64][2][32 lanes][16 bytes], s [O/16][I/64][16]: every lane loads exactly its A fragments.
#ifdef __CUDACC__
__device__ __forceinline__ void mma_f16k8(float* C, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(a0), "r"(a1), "r"(b0), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}
#endif

__device__ __forceinline__ u32 i8_to_h2(u32 x) {              // two low bytes -> two fp16
    return (u32)__half_as_ushort(__float2half((float)(signed char)(x & 0xffu))) |
           ((u32)__half_as_ushort(__float2half((float)(signed char)((x >> 8) & 0xffu))) << 16);
}

template <int F, int NO>                                      // NO: octets of the batch
__global__ void gemm8_kernel(const uint4* __restrict__ w, const u16* __restrict__ s, const u16* __restrict__ x,
                             u16* __restrict__ y, int I, int O, int B) {
    __shared__ u32 xs[NO * 8][32];                            // 64 inputs of every row, fp16 pairs
    const int t = threadIdx.x, lane = t & 31, g = lane / 4, tid = lane % 4;
    const int tile = blockIdx.x * (blockDim.x / 32) + t / 32;
    const bool live = tile * 16 < O;
    float acc[NO][4];
#pragma unroll
    for (int n = 0; n < NO; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;
    for (int grp = 0; grp < I / 64; ++grp) {
        for (int e = t; e < NO * 8 * 32; e += blockDim.x) {
            const int r = e / 32, c = e % 32;
            u32 v = 0;
            if (r < B) {
                const u16* p = x + (size_t)r * I + grp * 64 + c * 2;
                if (F) v = *(const u32*)p;
                else v = (u32)__half_as_ushort(__float2half(bf_lo(p[0]))) | ((u32)__half_as_ushort(__float2half(bf_lo(p[1]))) << 16);
            }
            xs[r][c] = v;
        }
        __syncthreads();
        if (live) {
            const size_t at = (size_t)tile * (I / 64) + grp;
            const uint4 p0 = w[at * 64 + lane], p1 = w[at * 64 + 32 + lane];
            const u32 q[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            float tmp[NO][4];
#pragma unroll
            for (int n = 0; n < NO; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) tmp[n][i] = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const u32 a0 = i8_to_h2(q[k]), a1 = i8_to_h2(q[k] >> 16);
#pragma unroll
                for (int n = 0; n < NO; ++n) mma_f16k8(tmp[n], a0, a1, xs[n * 8 + g][k * 4 + tid]);
            }
            const float s0 = bf_lo(s[at * 16 + g]), s1 = bf_lo(s[at * 16 + g + 8]);
#pragma unroll
            for (int n = 0; n < NO; ++n) {
                acc[n][0] += s0 * tmp[n][0];
                acc[n][1] += s0 * tmp[n][1];
                acc[n][2] += s1 * tmp[n][2];
                acc[n][3] += s1 * tmp[n][3];
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int n = 0; n < NO; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = n * 8 + tid * 2 + (i & 1);
            if (r < B) y[(size_t)r * O + tile * 16 + g + (i >> 1) * 8] = F ? __half_as_ushort(__float2half(acc[n][i])) : to_bf16(acc[n][i]);
        }
}

extern "C" int gemm8_launch(const void* w, const void* s, const void* x, void* y, int I, int O, int B, int fmt, void* stream) {
    const int warps = O >= 4096 ? 4 : 2, blocks = (O / 16 + warps - 1) / warps;
#define GEMM8(F, NO)                                                                                                      \
    gemm8_kernel<F, NO><<<blocks, warps * 32, 0, (cudaStream_t)stream>>>((const uint4*)w, (const u16*)s, (const u16*)x, \
                                                                         (u16*)y, I, O, B)
    if (B <= 8) { if (fmt) GEMM8(1, 1); else GEMM8(0, 1); }
    else if (B <= 16) { if (fmt) GEMM8(1, 2); else GEMM8(0, 2); }
    else if (B <= 32) { if (fmt) GEMM8(1, 4); else GEMM8(0, 4); }
    else if (B <= 64) { if (fmt) GEMM8(1, 8); else GEMM8(0, 8); }
    else return (int)cudaErrorInvalidValue;
#undef GEMM8
    return (int)cudaGetLastError();
}
