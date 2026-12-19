// ===== single-pass gdn_prefill on tensor cores: bf16 mma m16n8k16 (sm_80 and newer) or fp16 mma m16n8k8 (sm_75) =====
// The 16-token chunk recurrence of gdn_prefill_tc16 with delta = r Linv^T formed explicitly, so that only Linv needs a serial
// computation. One block owns one head of one sequence (or a part of its value columns) and runs a three-stage pipeline over
// the chunks in shared memory:
//     step ch:  helper warps load chunk ch + 2 from global memory and compute the coefficients of chunk ch + 1,
//               VT state warps (16 value columns each) apply chunk ch to S^T, kept in fp32 as 16 accumulators per warp.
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
    __shared__ u32 m_li[PT][PT / 2], m_qd[2][PT][PT / 2];                     // Linv[t][s] of chunk ch; rq_t D(t, s) (q_t . k_s)
    __shared__ uint4 so[VT][32];                                              // a warp's outputs, for 16-byte stores
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane / 4, tid = lane % 4;
    const int part = blockIdx.x % (8 / VT), bh = blockIdx.x / (8 / VT), h = bh % H, bi = bh / H;
    const bool helper = w >= VT;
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
            // ---- Gram matrices of chunk ch + 1: warps 0, 1 take columns 0-7, 8-15 of K K^T, warps 2, 3 those of Q K^T
            const bool live = ch + 1 >= 0 && ch + 1 < nc;
            if (live && hw < 4) {
                const int j = hw & 1;
                const u32* kb = (const u32*)sk[r1];
                const u32* ab = hw < 2 ? kb : (const u32*)sq[r1];
                float C[4] = {0.f, 0.f, 0.f, 0.f}, C2[4] = {0.f, 0.f, 0.f, 0.f};     // two shorter chains
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    u32 A[4], Bm[2];
#pragma unroll
                    for (int i = 0; i < 4; ++i) A[i] = ab[rot(g + (i & 1) * 8, blk * 8 + tid + (i >> 1) * 4)];
#pragma unroll
                    for (int i = 0; i < 2; ++i) Bm[i] = kb[rot(j * 8 + g, blk * 8 + tid + i * 4)];
                    pmma<P>(blk & 1 ? C2 : C, A, Bm);
                }
                float* G = (float*)(hw < 2 ? kk : qk);
#pragma unroll
                for (int i = 0; i < 4; ++i) G[(j * 8 + tid * 2 + (i & 1)) * PT + g + (i >> 1) * 8] = C[i] + C2[i];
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
            // ---- Linv of chunk ch, from the L^T of the last step: column c starts as e_c, then token s is subtracted from
            //      all later tokens at once, the only serial chain of the coefficients
            if (ch >= 0 && hw == PH - 4 && lane < PT) {
                const int c = lane;
                float x[PT];
#pragma unroll
                for (int u = 0; u < PT; ++u) x[u] = u == c ? 1.f : 0.f;
#pragma unroll
                for (int s = 0; s < PT - 1; ++s) {
                    float l[PT];
#pragma unroll
                    for (int i = (s + 1) / 4; i < 4; ++i) {
                        const float4 v = ((const float4*)lt[s])[i];
                        l[4 * i] = v.x; l[4 * i + 1] = v.y; l[4 * i + 2] = v.z; l[4 * i + 3] = v.w;
                    }
#pragma unroll
                    for (int u = s + 1; u < PT; ++u) x[u] -= l[u] * x[s];
                }
                u16* li = (u16*)m_li;
#pragma unroll
                for (int u = 0; u < PT; ++u) li[u * PT + c] = pone<P>(x[u]);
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
                float pre = lin ? -expf(A_log[h]) * softplus(av + dt[h]) : 0.f, tot = pre;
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
                for (int blk = 0; blk < 8; ++blk) {          // S^T k, S^T q
                    u32 A[4];
                    pacc<P>(S[2 * blk], S[2 * blk + 1], A);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        u32 Bq[2], Bk[2];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int at = rot(j * 8 + g, blk * 8 + tid + i * 4);
                            Bq[i] = qb[at];
                            Bk[i] = kb[at];
                        }
                        pmma<P>(Yk[j], A, Bk);
                        pmma<P>(Yq[j], A, Bq);
                    }
                }
            }
            __syncthreads();
            if (live) {
                const u16* vb = (const u16*)sv[r0];
                float r[2][4], O[2][4], U[2][4];             // U: rk delta = r Linv^T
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
                }
                pacc<P>(U[0], U[1], A);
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
                for (int n = 0; n < 16; ++n) {               // S^T <- Dc S^T + U K; the B operand is K^T, read from K
                    u32 Bm[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = i * 8 + tid * 2, kw = n * 4 + g / 2;
                        Bm[i] = __byte_perm(kb[rot(t, kw)], kb[rot(t + 1, kw)], g & 1 ? 0x7632 : 0x5410);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) S[n][i] *= Dc;
                    pmma<P>(S[n], A, Bm);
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
        for (int i = 0; i < 4; ++i) out[(n * 8 + tid * 2 + (i & 1)) * D + (i >> 1) * 8] = S[n][i];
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

