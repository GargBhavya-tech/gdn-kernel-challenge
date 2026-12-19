// Not in the submission (REPORT.md 0p): +0.05 points of top-1 for 0.2 to 0.7% of a decode step. To try it, append this to
// gdn_kernels.cu, bind it with _bind("top2", _P * 4 + _I * 3) and call it at the end of Backbone._head.
// ===== the two best logits of every sequence again, from the unquantized LM head =====
// Wrong tokens are near-ties, so only the top two matter. Pass 1: the two largest logits of each of 16 parts of a row, as
// (order-preserving 16-bit key) << 14 | position in the part. Pass 2 merges the parts and recomputes both logits in fp32
// from the fp16 weights w [I, O]. y [B, O] fp16, x [B, I] fp16, cand: scratch of B * 32 ints. O % 64 == 0, O <= 2^18.
constexpr int TOP_PARTS = 16;
__device__ __forceinline__ void top2(u32& a, u32& b, u32 c, u32 d) {   // a >= b, c >= d -> the two largest of the four
    const u32 hi = a > c ? a : c, lo = a > c ? c : a, m = b > d ? b : d;
    a = hi;
    b = lo > m ? lo : m;
}
__global__ void top2_scan_kernel(const u64* __restrict__ y, u32* __restrict__ cand, int O) {
    __shared__ u32 sh[8][2];
    const int n4 = O / TOP_PARTS / 4, t = threadIdx.x;
    const u64* yp = y + (size_t)blockIdx.x * n4;                        // row b, part p: block b * 16 + p
    u32 a = 0, b = 0;
    for (int i = t; i < n4; i += 256) {
        const u64 v = yp[i];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32 h = (u32)(v >> (16 * k)) & 0xffffu;
            top2(a, b, ((h & 0x8000u ? h ^ 0xffffu : h | 0x8000u) << 14) | (u32)(i * 4 + k), 0);
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const u32 c = __shfl_xor_sync(0xffffffffu, a, d), e = __shfl_xor_sync(0xffffffffu, b, d);
        top2(a, b, c, e);
    }
    if ((t & 31) == 0) { sh[t >> 5][0] = a; sh[t >> 5][1] = b; }
    __syncthreads();
    if (t) return;
    for (int i = 1; i < 8; ++i) top2(a, b, sh[i][0], sh[i][1]);
    cand[blockIdx.x * 2] = a;
    cand[blockIdx.x * 2 + 1] = b;
}

__global__ void top2_rescore_kernel(const u16* __restrict__ w, const u16* __restrict__ x, u16* __restrict__ y,
                                    const u32* __restrict__ cand, int I, int O) {
    __shared__ float sh[8][2];
    const int t = threadIdx.x, row = blockIdx.x;
    u32 key[2] = {0, 0};
    int id[2] = {0, 0};
    for (int p = 0; p < TOP_PARTS; ++p)
        for (int k = 0; k < 2; ++k) {
            const u32 c = cand[(row * TOP_PARTS + p) * 2 + k], q = (c >> 14) + 1;
            const int o = p * (O / TOP_PARTS) + (int)(c & 0x3fffu);
            if (q > key[0]) { key[1] = key[0]; id[1] = id[0]; key[0] = q; id[0] = o; }
            else if (q > key[1]) { key[1] = q; id[1] = o; }
        }
    float s[2] = {0.f, 0.f};
    for (int i = t; i < I; i += 256) {
        const float v = half_bits(x[(size_t)row * I + i]);
        s[0] += v * half_bits(w[(size_t)i * O + id[0]]);
        s[1] += v * half_bits(w[(size_t)i * O + id[1]]);
    }
    s[0] = warp_sum(s[0]);
    s[1] = warp_sum(s[1]);
    if ((t & 31) == 0) { sh[t >> 5][0] = s[0]; sh[t >> 5][1] = s[1]; }
    __syncthreads();
    if (t > 1) return;
    float r = 0.f;
    for (int i = 0; i < 8; ++i) r += sh[i][t];
    y[(size_t)row * O + id[t]] = __half_as_ushort(__float2half(r));
}

extern "C" int top2_launch(const void* w, const void* x, void* y, void* cand, int I, int O, int B, void* stream) {
    if (O % 64 || O > 1 << 18) return (int)cudaErrorInvalidValue;
    top2_scan_kernel<<<B * TOP_PARTS, 256, 0, (cudaStream_t)stream>>>((const u64*)y, (u32*)cand, O);
    top2_rescore_kernel<<<B, 256, 0, (cudaStream_t)stream>>>((const u16*)w, (const u16*)x, (u16*)y, (const u32*)cand, I, O);
    return (int)cudaGetLastError();
}
