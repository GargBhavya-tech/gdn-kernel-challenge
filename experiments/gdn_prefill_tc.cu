// gdn_prefill on tensor cores (bf16 mma.sync, sm_80 and newer). Appended to gdn_kernels.cu, whose helpers it uses.
//
// Chunks of 16 tokens. With raw (unnormalized) q, k and S^T stored as [V, K]:
//     r    = beta v - (beta D rk) (S^T k)                    [V, 16]
//     o    = (D rq) (S^T q) + r QL^T                         QL = Q Linv,  Linv = (I + L)^-1
//     S^T <- Dc S^T + (r EL^T) K                             EL = diag(ev) Linv
// Pass 1 (one warp per head and chunk) computes every coefficient; its Gram matrices also run on tensor cores. Pass 2: one
// warp owns 16 value columns of one head for the whole sequence and keeps S^T in fp32 as 16 accumulators of 16 x 8. An
// accumulator pair is exactly one 16 x 16 A operand after rounding to bf16, so reading S needs no data movement.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#ifndef EMU_H_MMA
#ifdef __CUDACC__
__device__ __forceinline__ void mma_bf16(float* C, const u32* A, const u32* B) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
                 : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(C[0]), "f"(C[1]), "f"(C[2]), "f"(C[3]));
}
#endif
#endif

constexpr int TC = 16;                        // tokens per chunk
constexpr int TC_SC = 3 * TC + 4;             // scalars per chunk: ba[16] beta[16] ab[16] Dc, pad
constexpr int TC_MAT = 2 * TC * TC;           // bf16 per chunk: QL[t][s], EL[t][s]
constexpr int TC_KT = D * TC;                 // bf16 per chunk: k transposed, [key][token]

__device__ __forceinline__ u32 pack2(float a, float b) { return (u32)to_bf16(a) | ((u32)to_bf16(b) << 16); }

// a 16 x 16 A operand from two 16 x 8 accumulators (columns 0-7 and 8-15)
__device__ __forceinline__ void acc_to_a(const float* c0, const float* c1, u32* A) {
    A[0] = pack2(c0[0], c0[1]);
    A[1] = pack2(c0[2], c0[3]);
    A[2] = pack2(c1[0], c1[1]);
    A[3] = pack2(c1[2], c1[3]);
}

__global__ void gdn_tc_coef_kernel(const u16* __restrict__ qkv, const u16* __restrict__ a, const u16* __restrict__ b,
                                   const float* __restrict__ A_log, const float* __restrict__ dt, float* __restrict__ sc,
                                   u16* __restrict__ mat, u16* __restrict__ kt, int T, int nc, int total, int as) {
    __shared__ float kk[4][TC][TC], qk[4][TC][TC], qq[4][TC], st[4][4][TC];   // per warp; st: rk, rq, gc, beta
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int id = blockIdx.x * (blockDim.x / 32) + wp;
    const bool live = id < total;
    const int ch = live ? id % nc : 0, bh = live ? id / nc : 0;
    const int h = bh % H, bi = bh / H;
    const u16* base = qkv + ((size_t)bi * T + (size_t)ch * TC) * 6144 + h * D;
    const int g = lane / 4, tid = lane % 4, left = T - ch * TC;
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
                Aq[i] = row < left ? *(const u32*)(base + (size_t)row * 6144 + key) : 0u;
                Ak[i] = row < left ? *(const u32*)(base + (size_t)row * 6144 + 2048 + key) : 0u;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                u32 Bk[2], Bq[2];
                const int row = j * 8 + g;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int key = blk * 16 + tid * 2 + i * 8;
                    Bq[i] = row < left ? *(const u32*)(base + (size_t)row * 6144 + key) : 0u;
                    Bk[i] = row < left ? *(const u32*)(base + (size_t)row * 6144 + 2048 + key) : 0u;
                }
                mma_bf16(gkk[j], Ak, Bk);
                mma_bf16(gqk[j], Aq, Bk);
                mma_bf16(gqq[j], Aq, Bq);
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
    if (live && lane < TC) {
        const int t = lane;
        st[wp][0][t] = rsqrtf(kk[wp][t][t] + L2_EPS);
        st[wp][1][t] = rsqrtf(qq[wp][t] + L2_EPS) * Q_SCALE;
        float gg = 0.f, be = 0.f;
        if (t < left) {
            const size_t j = ((size_t)bi * T + ch * TC + t) * as + h;
            gg = -expf(A_log[h]) * softplus(bf_lo(a[j]) + dt[h]);
            be = sigmoid(bf_lo(b[j]));
        }
        st[wp][2][t] = gg;
        st[wp][3][t] = be;
    }
    __syncthreads();
    if (!live || lane >= TC) return;
    float gc[TC], run = 0.f;
#pragma unroll
    for (int t = 0; t < TC; ++t) { run += st[wp][2][t]; gc[t] = run; }
    const int c = lane;                                      // column c of Linv, QL and EL
    float x[TC];
#pragma unroll
    for (int t = 0; t < TC; ++t) {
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
    u16* m = mat + (size_t)id * TC_MAT;
#pragma unroll
    for (int t = 0; t < TC; ++t) {
        float acc = 0.f;
#pragma unroll
        for (int u = 0; u <= t; ++u)
            if (u >= c) acc += expf(gc[t] - gc[u]) * qk[wp][t][u] * st[wp][0][u] * x[u];
        m[t * TC + c] = to_bf16(acc * st[wp][1][t]);
        m[TC * TC + t * TC + c] = to_bf16(expf(run - gc[t]) * st[wp][0][t] * x[t]);
    }
    float* s = sc + (size_t)id * TC_SC;
    const float Dt = expf(gc[c]);
    s[c] = st[wp][3][c] * Dt * st[wp][0][c];
    s[TC + c] = st[wp][3][c];
    s[2 * TC + c] = Dt * st[wp][1][c];
    if (c == 0) s[3 * TC] = expf(run);
    u16* kd = kt + (size_t)id * TC_KT;                       // k transposed: token c of every key
#pragma unroll
    for (int key = 0; key < D; ++key) kd[key * TC + c] = c < left ? base[(size_t)c * 6144 + 2048 + key] : (u16)0;
}

__global__ void gdn_tc_prefill_kernel(const u16* __restrict__ qkv, const float* __restrict__ sc, const u16* __restrict__ mat,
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
        const float* s = sc + cid * TC_SC;
        const u16* m = mat + cid * TC_MAT;
        const u16* kd = kt + cid * TC_KT;
        const u16* row0 = base + (size_t)ch * TC * 6144;
        const int left = T - ch * TC;
        float Yk[2][4], Yq[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) Yk[j][i] = Yq[j][i] = 0.f;
#pragma unroll
        for (int blk = 0; blk < D / 16; ++blk) {
            u32 A[4];
            acc_to_a(S[2 * blk], S[2 * blk + 1], A);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                u32 Bq[2], Bk[2];
                const int row = j * 8 + g;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int key = blk * 16 + tid * 2 + i * 8;
                    Bq[i] = row < left ? *(const u32*)(row0 + (size_t)row * 6144 + key) : 0u;
                    Bk[i] = row < left ? *(const u32*)(row0 + (size_t)row * 6144 + 2048 + key) : 0u;
                }
                mma_bf16(Yk[j], A, Bk);
                mma_bf16(Yq[j], A, Bq);
            }
        }
        float r[2][4], O[2][4], U[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = j * 8 + tid * 2 + (i & 1), vc = col0 + g + (i >> 1) * 8;
                const float v = tok < left ? bf_lo(row0[(size_t)tok * 6144 + 4096 + vc]) : 0.f;
                r[j][i] = s[TC + tok] * v - s[tok] * Yk[j][i];
                O[j][i] = s[2 * TC + tok] * Yq[j][i];
                U[j][i] = 0.f;
            }
        u32 A[4];
        acc_to_a(r[0], r[1], A);
#pragma unroll
        for (int j = 0; j < 2; ++j) {                        // B [k = s, n = t] = M[t][s]
            u32 Bq[2], Be[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int at = (j * 8 + g) * TC + tid * 2 + i * 8;
                Bq[i] = *(const u32*)(m + at);
                Be[i] = *(const u32*)(m + TC * TC + at);
            }
            mma_bf16(O[j], A, Bq);
            mma_bf16(U[j], A, Be);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = j * 8 + tid * 2 + (i & 1);
                if (tok < left) ob[(size_t)(ch * TC + tok) * H * D + g + (i >> 1) * 8] = to_bf16(O[j][i]);
            }
        acc_to_a(U[0], U[1], A);
        const float Dc = s[3 * TC];
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            u32 B[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) B[i] = *(const u32*)(kd + (n * 8 + g) * TC + tid * 2 + i * 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) S[n][i] *= Dc;
            mma_bf16(S[n], A, B);
        }
    }
    float* so = S_out + (size_t)bh * D * D;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) so[(n * 8 + tid * 2 + (i & 1)) * D + col0 + g + (i >> 1) * 8] = S[n][i];
}
#endif

// sc, mat, kt: scratch of B * H * ceil(T/16) chunks with TC_SC floats, TC_MAT bf16 and TC_KT bf16 each
extern "C" int gdn_prefill_tc_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt,
                                     void* sc, void* mat, void* kt, void* o, void* S, int B, int T, int as, void* stream) {
    const int nc = (T + 15) / 16, total = B * H * nc;
    gdn_tc_coef_kernel<<<(total + 3) / 4, 128, 0, (cudaStream_t)stream>>>(
        (const u16*)qkv, (const u16*)a, (const u16*)b, (const float*)A_log, (const float*)dt, (float*)sc, (u16*)mat, (u16*)kt,
        T, nc, total, as);
    gdn_tc_prefill_kernel<<<B * H * (D / 16) / 2, 64, 0, (cudaStream_t)stream>>>(
        (const u16*)qkv, (const float*)sc, (const u16*)mat, (const u16*)kt, (float*)S, (u16*)o, T, nc);
    return (int)cudaGetLastError();
}
