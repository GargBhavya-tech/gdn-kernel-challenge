// Minimal CUDA emulator for Windows: one fiber per GPU thread, blocks run one after another. Enough for the kernels of
// this project (warp shuffles, block barriers, shared memory, and the m16n8k16 tensor-core instruction).
#pragma once
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#define __device__
#define __global__ static
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __restrict__ __restrict
#define __shared__ static
#define __CUDA_ARCH__ 800
typedef void* cudaStream_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
static int cudaGetLastError() { return 0; }
enum { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
static size_t emu_maxsh = 49152;                 // raised by cudaFuncSetAttribute (one value for all kernels), at most 64 KB
template <class K> static int cudaFuncSetAttribute(K, int, int v) { if (v > 65536) return 1; if ((size_t)v > emu_maxsh) emu_maxsh = v; return 0; }
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
static float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
// blocks run one after another and threads are fibers on one OS thread: atomics are plain read-modify-writes
template <class T> static T atomicAdd(T* p, T v) { T o = *p; *p = o + v; return o; }
template <class T> static T atomicMax(T* p, T v) { T o = *p; *p = o > v ? o : v; return o; }
static int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { memset(p, v, n); return 0; }
static void __threadfence() {}
template <class T> static T __ldcg(const T* p) { return *p; }
static long long __float2ll_rn(float x) { return llrintf(x); }
static inline int __float2int_rn(float x) { return (int)nearbyintf(x); }
static float __ll2float_rn(long long x) { return (float)x; }
struct idx3 { int x, y, z; };
static idx3 threadIdx, blockIdx, blockDim;
using std::max;
using std::min;

// ---------------------------------------------------------------- scalar helpers
struct __half { unsigned short v; };
struct __nv_bfloat16 { unsigned short v; };
static float __uint_as_float(unsigned x) { float f; memcpy(&f, &x, 4); return f; }
static unsigned __float_as_uint(float f) { unsigned x; memcpy(&x, &f, 4); return x; }
static float __half2float(__half h) { return _cvtsh_ss(h.v); }
static __half __ushort_as_half(unsigned short x) { return {x}; }
static unsigned short __half_as_ushort(__half h) { return h.v; }
static __half __float2half(float f) { return {(unsigned short)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT)}; }
static __nv_bfloat16 __float2bfloat16(float f) {
    const unsigned b = __float_as_uint(f);
    if (f != f) return {0x7fff};
    return {(unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16)};
}
static unsigned short __bfloat16_as_ushort(__nv_bfloat16 x) { return x.v; }
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16(a), __float2bfloat16(b)}; }
static float rsqrtf(float x) { return 1.f / sqrtf(x); }
static float __fdividef(float a, float b) { return a / b; }
static float __expf(float x) { return expf(x); }

// ---------------------------------------------------------------- scheduler
static const int EMU_MAXT = 512;
static void* emu_main = nullptr;
static void* emu_fiber[EMU_MAXT];
static int emu_nf = 0, emu_n = 0, emu_cur = 0;
static bool emu_done[EMU_MAXT], emu_wait[EMU_MAXT];
static int emu_phase[EMU_MAXT];
static std::function<void()> emu_body;
static char emu_shared[65536];
struct emu_slot { unsigned w[6]; };
static emu_slot emu_buf[2][EMU_MAXT];

static void emu_yield() { SwitchToFiber(emu_main); }
static void CALLBACK emu_proc(void* p) {
    const int t = (int)(intptr_t)p;
    for (;;) {
        emu_body();
        emu_done[t] = true;
        emu_yield();
    }
}

static void emu_launch(dim3 grid, dim3 block, size_t sh, std::function<void()> f) {
    if (!emu_main) emu_main = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiber(nullptr);
    emu_n = block.x;
    if (emu_n > EMU_MAXT || sh > emu_maxsh) abort();
    for (; emu_nf < emu_n; ++emu_nf) emu_fiber[emu_nf] = CreateFiberEx(65536, 1 << 20, 0, emu_proc, (void*)(intptr_t)emu_nf);
    emu_body = f;
    blockDim = {(int)block.x, 1, 1};
    for (unsigned z = 0; z < grid.z; ++z)
        for (unsigned y = 0; y < grid.y; ++y)
            for (unsigned x = 0; x < grid.x; ++x) {
                for (int t = 0; t < emu_n; ++t) emu_done[t] = emu_wait[t] = false, emu_phase[t] = 0;
                blockIdx = {(int)x, (int)y, (int)z};
                for (int live = emu_n; live;) {
                    for (int t = 0; t < emu_n; ++t)
                        if (!emu_done[t]) {
                            emu_cur = t;
                            threadIdx = {t, 0, 0};
                            SwitchToFiber(emu_fiber[t]);
                        }
                    live = 0;
                    bool all = true;
                    for (int t = 0; t < emu_n; ++t)
                        if (!emu_done[t]) { ++live; all &= emu_wait[t]; }
                    if (live && all)
                        for (int t = 0; t < emu_n; ++t) emu_wait[t] = false;
                }
            }
}

static void __syncthreads() {
    const int t = emu_cur;
    emu_wait[t] = true;
    while (emu_wait[t]) emu_yield();
}

static void __syncwarp() { emu_yield(); }        // lanes of a warp run in lockstep between yields
static unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned long long v = ((unsigned long long)y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
    return r;
}

template <class T> static T __shfl_xor_sync(unsigned, T val, int off) {
    const int t = emu_cur, ph = emu_phase[t]++ & 1;
    memcpy(emu_buf[ph][t].w, &val, sizeof(T));
    emu_yield();
    T r;
    memcpy(&r, emu_buf[ph][(t & ~31) | ((t & 31) ^ off)].w, sizeof(T));
    return r;
}

// C += A B, A 16x16 and B 16x8 in bf16, C 16x8 in fp32, with the register layout of mma.sync.aligned.m16n8k16
static void mma_bf16(float* C, const unsigned* A, const unsigned* B) {
    const int t = emu_cur, ph = emu_phase[t]++ & 1, w0 = t & ~31, l = t & 31;
    memcpy(emu_buf[ph][t].w, A, 16);
    memcpy(emu_buf[ph][t].w + 4, B, 8);
    emu_yield();
    auto half = [](unsigned x, int h) { return __uint_as_float(h ? x & 0xffff0000u : x << 16); };
    for (int i = 0; i < 4; ++i) {
        const int m = l / 4 + (i >= 2 ? 8 : 0), n = (l % 4) * 2 + (i & 1);
        float s = 0.f;
        for (int k = 0; k < 16; ++k) {
            const emu_slot& a = emu_buf[ph][w0 + (m % 8) * 4 + (k % 8) / 2];
            const emu_slot& b = emu_buf[ph][w0 + n * 4 + (k % 8) / 2];
            s += half(a.w[(m >= 8) + 2 * (k >= 8)], k & 1) * half(b.w[4 + (k >= 8)], k & 1);
        }
        C[i] += s;
    }
}

// C += A B, A 16x8 and B 8x8 in fp16, C 16x8 in fp32 (mma.sync.aligned.m16n8k8)
static void mma_f16k8(float* C, unsigned a0, unsigned a1, unsigned b0) {
    const int t = emu_cur, ph = emu_phase[t]++ & 1, w0 = t & ~31, l = t & 31;
    emu_buf[ph][t].w[0] = a0, emu_buf[ph][t].w[1] = a1, emu_buf[ph][t].w[2] = b0;
    emu_yield();
    auto half = [](unsigned x, int h) { return _cvtsh_ss((unsigned short)(h ? x >> 16 : x)); };
    for (int i = 0; i < 4; ++i) {
        const int m = l / 4 + (i >= 2 ? 8 : 0), n = (l % 4) * 2 + (i & 1);
        float s = 0.f;
        for (int k = 0; k < 8; ++k)
            s += half(emu_buf[ph][w0 + (m % 8) * 4 + k / 2].w[m >= 8], k & 1) * half(emu_buf[ph][w0 + n * 4 + k / 2].w[2], k & 1);
        C[i] += s;
    }
}

// C = Z + A B, A 16x16 and B 16x8 in int8, C 16x8 in int32 (mma.sync.aligned.m16n8k16, s8 x s8). C holds the integers' bits.
static void mma_s8(unsigned* C, unsigned a0, unsigned a1, unsigned b0, const unsigned* Z) {
    const int t = emu_cur, ph = emu_phase[t]++ & 1, w0 = t & ~31, l = t & 31;
    emu_buf[ph][t].w[0] = a0, emu_buf[ph][t].w[1] = a1, emu_buf[ph][t].w[2] = b0;
    emu_yield();
    auto byte = [](unsigned x, int k) { return (int)(signed char)(x >> (8 * (k & 3))); };
    for (int i = 0; i < 4; ++i) {
        const int m = l / 4 + (i >= 2 ? 8 : 0), n = (l % 4) * 2 + (i & 1);
        int s = 0;
        for (int k = 0; k < 16; ++k)
            s += byte(emu_buf[ph][w0 + (m % 8) * 4 + k / 4].w[m >= 8], k) * byte(emu_buf[ph][w0 + n * 4 + k / 4].w[2], k);
        C[i] = Z[i] + (unsigned)s;
    }
}
