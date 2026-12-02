// Experimental gdn_decode variants; appended to gdn_kernels.cu. Same arguments as gdn_decode_launch.
// Both split a head over 4 blocks of 32 value columns (4x the blocks: 64 at batch 1) and split the key rows over the
// threads of a block, so a thread keeps 32 state values instead of 128 (more resident warps, more loads in flight).
//   v1: thread = 1 column x 32 rows (warp g owns rows 32g..32g+31), 4-byte loads, partial sums through shared memory.
//   v2: thread = 4 columns x 8 rows, 16-byte loads; partial sums by shuffles inside a warp, then shared memory.

__device__ __forceinline__ void dec_norms(const u16* row, int t, float* sq, float* sk, float4* part, float& rq, float& rk,
                                          float& kq) {
    const float q = bf_lo(row[t]), k = bf_lo(row[2048 + t]);
    sq[t] = q;
    sk[t] = k;
    const float qq = warp_sum(q * q), kk = warp_sum(k * k), qk = warp_sum(q * k);
    if ((t & 31) == 0) part[t >> 5] = make_float4(qq, kk, qk, 0.f);
    __syncthreads();
    rq = rsqrtf(part[0].x + part[1].x + part[2].x + part[3].x + L2_EPS) * Q_SCALE;
    rk = rsqrtf(part[0].y + part[1].y + part[2].y + part[3].y + L2_EPS);
    kq = (part[0].z + part[1].z + part[2].z + part[3].z) * rq * rk;
}

template <int F>
__global__ void gdn_decode_v1_kernel(const u16* __restrict__ qkv, const u16* __restrict__ a,
        const u16* __restrict__ b, const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ S,
        u16* __restrict__ o, int as) {
    __shared__ float sq[D], sk[D], pk[4][32], pq[4][32], dl[32];
    __shared__ float4 part[4];
    const int t = threadIdx.x, c = t & 31, g = t >> 5;
    const size_t idx = blockIdx.x >> 2;
    const int cb = blockIdx.x & 3, h = (int)(idx % H), col = cb * 32 + c;
    const size_t bi = idx / H;
    const u16* row = qkv + bi * 6144 + h * D;
    float* sp = S + idx * D * D + (size_t)(g * 32) * D + col;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = sp[i * D];
    float rq, rk, kq;
    dec_norms(row, t, sq, sk, part, rq, rk, kq);
    float ks = 0.f, qs = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        ks += s[i] * sk[g * 32 + i];
        qs += s[i] * sq[g * 32 + i];
    }
    pk[g][c] = ks;
    pq[g][c] = qs;
    const float d = expf(-expf(A_log[h]) * softplus(load1<F>(a[bi * as + h]) + dt[h]));
    __syncthreads();
    if (g == 0) {
        const float K = pk[0][c] + pk[1][c] + pk[2][c] + pk[3][c], Q = pq[0][c] + pq[1][c] + pq[2][c] + pq[3][c];
        const float beta = sigmoid(load1<F>(b[bi * as + h]));
        const float delta = (bf_lo(row[4096 + col]) - d * rk * K) * beta;
        o[idx * D + col] = to_bf16(d * rq * Q + delta * kq);
        dl[c] = rk * delta;
    }
    __syncthreads();
    const float kd = dl[c];
#pragma unroll
    for (int i = 0; i < 32; ++i) sp[i * D] = d * s[i] + sk[g * 32 + i] * kd;
}

template <int F>
__global__ void gdn_decode_v2_kernel(const u16* __restrict__ qkv, const u16* __restrict__ a,
        const u16* __restrict__ b, const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ S,
        u16* __restrict__ o, int as) {
    __shared__ float sq[D], sk[D], pk[4][32], pq[4][32], dl[32];
    __shared__ float4 part[4];
    const int t = threadIdx.x, c4 = t & 7, g = t >> 3, w = t >> 5;    // g: rows 8g..8g+7
    const size_t idx = blockIdx.x >> 2;
    const int cb = blockIdx.x & 3, h = (int)(idx % H);
    const size_t bi = idx / H;
    const u16* row = qkv + bi * 6144 + h * D;
    float4* sp = (float4*)(S + idx * D * D + (size_t)(g * 8) * D + cb * 32) + c4;
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = sp[i * (D / 4)];
    float rq, rk, kq;
    dec_norms(row, t, sq, sk, part, rq, rk, kq);
    float ks[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float kv = sk[g * 8 + i], qv = sq[g * 8 + i];
        ks[0] += s[i].x * kv; ks[1] += s[i].y * kv; ks[2] += s[i].z * kv; ks[3] += s[i].w * kv;
        qs[0] += s[i].x * qv; qs[1] += s[i].y * qv; qs[2] += s[i].z * qv; qs[3] += s[i].w * qv;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {                 // lanes c4, c4+8, c4+16, c4+24 hold the same columns
        ks[j] += __shfl_xor_sync(0xffffffffu, ks[j], 8);
        ks[j] += __shfl_xor_sync(0xffffffffu, ks[j], 16);
        qs[j] += __shfl_xor_sync(0xffffffffu, qs[j], 8);
        qs[j] += __shfl_xor_sync(0xffffffffu, qs[j], 16);
    }
    if ((t & 31) < 8)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[w][c4 * 4 + j] = ks[j];
            pq[w][c4 * 4 + j] = qs[j];
        }
    const float d = expf(-expf(A_log[h]) * softplus(load1<F>(a[bi * as + h]) + dt[h]));
    __syncthreads();
    if (t < 32) {
        const int col = cb * 32 + t;
        const float K = pk[0][t] + pk[1][t] + pk[2][t] + pk[3][t], Q = pq[0][t] + pq[1][t] + pq[2][t] + pq[3][t];
        const float beta = sigmoid(load1<F>(b[bi * as + h]));
        const float delta = (bf_lo(row[4096 + col]) - d * rk * K) * beta;
        o[idx * D + col] = to_bf16(d * rq * Q + delta * kq);
        dl[t] = rk * delta;
    }
    __syncthreads();
    const float k0 = dl[c4 * 4], k1 = dl[c4 * 4 + 1], k2 = dl[c4 * 4 + 2], k3 = dl[c4 * 4 + 3];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float kv = sk[g * 8 + i];
        sp[i * (D / 4)] = make_float4(d * s[i].x + kv * k0, d * s[i].y + kv * k1, d * s[i].z + kv * k2, d * s[i].w + kv * k3);
    }
}

extern "C" int gdn_decode_v1_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt, void* S,
                                    void* o, int B, int as, int fmt, void* stream) {
    LAUNCH(gdn_decode_v1_kernel, B * H * 4, 128, (const u16*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log,
           (const float*)dt, (float*)S, (u16*)o, as);
    return (int)cudaGetLastError();
}

extern "C" int gdn_decode_v2_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt, void* S,
                                    void* o, int B, int as, int fmt, void* stream) {
    LAUNCH(gdn_decode_v2_kernel, B * H * 4, 128, (const u16*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log,
           (const float*)dt, (float*)S, (u16*)o, as);
    return (int)cudaGetLastError();
}
