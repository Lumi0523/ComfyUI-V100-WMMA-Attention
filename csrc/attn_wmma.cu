// =============================================================================
//  ComfyUI-V100-WMMA-Attention
//  FlashAttention-2 style forward for sm_70 (Volta / V100), hand-written WMMA.
//
//    - non-causal, head_dim = 128, fp16 in / fp16 out, fp32 accumulation
//    - Br = 128 query rows per CTA, Bc = 64 key rows per step, 8 warps
//    - v1: warp w exclusively owns query rows [16w, 16w+16) -> softmax needs no
//          cross-warp reduction, only two __shfl_xor per row
//    - v2: warp pairing, B-fragments reused across two row tiles
//    - K/V prefetched global->register, then register->shared
//    - fully strided Q/K/V/O: consumes ComfyUI's non-contiguous tensors with
//      zero copies, and can write the output already fused as [B, N, H*D]
//
//  Copyright (C) 2026  GPL-3.0-or-later.  See LICENSE.
// =============================================================================
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

using namespace nvcuda;

#ifdef _WIN32
#define H3EXPORT __declspec(dllexport)
#else
#define H3EXPORT
#endif

#define WARPS    8
#define NTHREADS (WARPS * 32)
#define BR       128
#define BC       64
#define HD       128
#define QS       (HD + 16)    // 144 halves = 288 B = 72 words -> 8-bank shift per row
#define PS       (BC + 16)    // 80

#define SMEM_HALVES (BR * QS + 2 * BC * QS + BR * PS)
#define SMEM_BYTES  (SMEM_HALVES * 2)
#define SMEM_BYTES_V2 (SMEM_BYTES + WARPS * 32 * 2 * 4)

// ---------------------------------------------------------------------------
// Volta m16n16k16 fp32 accumulator layout (MEASURED on V100, not assumed):
//   row = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4 + ((i >> 1) & 1) * 2
//   col = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8 + (i & 1) + ((i >> 2) & 1) * 4
// Lanes sharing a row differ in bits 1 and 3 -> row reduction = shfl_xor 2 and 8.
// (The widely copied "shfl_xor 1 and 2" is the Ampere layout and is WRONG here.)
// Element pairs (0,1) (2,3) (4,5) (6,7) are horizontally adjacent -> half2 stores.
// ---------------------------------------------------------------------------

// strides are in ELEMENTS (halves), last dim must be contiguous
typedef struct { long long sb, sh, sn; } WStride;
typedef struct { WStride q, k, v, o; int H; float scale; } WArgs;

// ---------------------------------------------------------------------------
// v1
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(NTHREADS, 1)
attn_fwd(const half* __restrict__ Qg, const half* __restrict__ Kg,
         const half* __restrict__ Vg, half* __restrict__ Og,
         int N, WArgs a)
{
    extern __shared__ half smem[];
    half* Qs = smem;
    half* Ks = Qs + BR * QS;
    half* Vs = Ks + BC * QS;
    half* Ps = Vs + BC * QS;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int g    = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
    const int c    = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
    const int qrow = w * 16;

    const long long qsn = a.q.sn, ksn = a.k.sn, vsn = a.v.sn, osn = a.o.sn;

    const int q0 = blockIdx.x * BR;
    const int bi = blockIdx.y / a.H;
    const int hi = blockIdx.y - bi * a.H;
    const half* Qb = Qg + bi * a.q.sb + hi * a.q.sh;
    const half* Kb = Kg + bi * a.k.sb + hi * a.k.sh;
    const half* Vb = Vg + bi * a.v.sb + hi * a.v.sh;
    half*       Ob = Og + bi * a.o.sb + hi * a.o.sh;

    // ---- Q tile: 128 x 128 halves = 2048 float4 / 256 threads = 8 each ----
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * NTHREADS;
        int r   = idx >> 4;
        int c8  = (idx & 15) << 3;
        int gr  = q0 + r;
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 val = (gr < N) ? *reinterpret_cast<const float4*>(Qb + gr * qsn + c8) : z;
        *reinterpret_cast<float4*>(Qs + r * QS + c8) = val;
    }

    float4 kr[4], vr[4];
    const int nt = (N + BC - 1) / BC;

    #define PREFETCH(J)                                                              \
        do {                                                                         \
            int k0_ = (J) * BC;                                                      \
            _Pragma("unroll")                                                        \
            for (int i = 0; i < 4; ++i) {                                            \
                int idx = tid + i * NTHREADS;                                        \
                int r   = idx >> 4;                                                  \
                int c8  = (idx & 15) << 3;                                           \
                int gr  = k0_ + r;                                                   \
                float4 z = make_float4(0.f, 0.f, 0.f, 0.f);                          \
                if (gr < N) {                                                        \
                    kr[i] = *reinterpret_cast<const float4*>(Kb + gr * ksn + c8);    \
                    vr[i] = *reinterpret_cast<const float4*>(Vb + gr * vsn + c8);    \
                } else { kr[i] = z; vr[i] = z; }                                     \
            }                                                                        \
        } while (0)

    #define COMMIT()                                                                 \
        do {                                                                         \
            _Pragma("unroll")                                                        \
            for (int i = 0; i < 4; ++i) {                                            \
                int idx = tid + i * NTHREADS;                                        \
                int r   = idx >> 4;                                                  \
                int c8  = (idx & 15) << 3;                                           \
                *reinterpret_cast<float4*>(Ks + r * QS + c8) = kr[i];                \
                *reinterpret_cast<float4*>(Vs + r * QS + c8) = vr[i];                \
            }                                                                        \
        } while (0)

    PREFETCH(0);
    COMMIT();
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) wmma::fill_fragment(o[t], 0.f);

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
    const float scale2 = a.scale * 1.4426950408889634f;   // fold log2(e) -> exp2

    for (int j = 0; j < nt; ++j) {
        if (j + 1 < nt) PREFETCH(j + 1);
        const int k0 = j * BC;

        // ---------------- S = Q K^T ----------------
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) wmma::fill_fragment(s[t], 0.f);

        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aq;
            wmma::load_matrix_sync(aq, Qs + qrow * QS + kk, QS);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(b, Ks + (t * 16) * QS + kk, QS);
                wmma::mma_sync(s[t], aq, b, s[t]);
            }
        }

        // ---------------- online softmax ----------------
#ifdef NO_SOFTMAX
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[t].x[i] *= scale2;
#else
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int col = t * 16 + ((i >> 2) & 1) * 4 + (i & 1) + c;
                float val = (k0 + col < N) ? s[t].x[i] * scale2 : -INFINITY;
                s[t].x[i] = val;
                if (((i >> 1) & 1) == 0) mx0 = fmaxf(mx0, val);
                else                     mx1 = fmaxf(mx1, val);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));

        float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        if (nm0 == -INFINITY) nm0 = 0.f;
        if (nm1 == -INFINITY) nm1 = 0.f;
        float a0 = exp2f(m0 - nm0), a1 = exp2f(m1 - nm1);

        float sum0 = 0.f, sum1 = 0.f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = exp2f(s[t].x[i] - ((((i >> 1) & 1) == 0) ? nm0 : nm1));
                s[t].x[i] = p;
                if (((i >> 1) & 1) == 0) sum0 += p;
                else                     sum1 += p;
            }
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
        m0 = nm0; m1 = nm1;
#endif

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                int row = qrow + g + ((i >> 1) & 1) * 2;
                int col = t * 16 + ((i >> 2) & 1) * 4 + c;
                *reinterpret_cast<__half2*>(Ps + row * PS + col) =
                    __floats2half2_rn(s[t].x[i], s[t].x[i + 1]);
            }
        }
        __syncwarp();

#ifndef NO_SOFTMAX
        // most tiles do not raise the row max -> skip the whole O rescale
        if (!__all_sync(0xffffffffu, (a0 == 1.f) && (a1 == 1.f))) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    o[t].x[i] *= ((((i >> 1) & 1) == 0) ? a0 : a1);
            }
        }
#endif

        // ---------------- O += P V ----------------
        #pragma unroll
        for (int kk = 0; kk < BC; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, Ps + qrow * PS + kk, PS);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, Vs + kk * QS + t * 16, QS);
                wmma::mma_sync(o[t], pa, vb, o[t]);
            }
        }

        __syncthreads();
        if (j + 1 < nt) COMMIT();
        __syncthreads();
    }

    // ---------------- epilogue ----------------
    float inv0 = (l0 > 0.f) ? 1.f / l0 : 0.f;
    float inv1 = (l1 > 0.f) ? 1.f / l1 : 0.f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            int row = qrow + g + ((i >> 1) & 1) * 2;
            int col = t * 16 + ((i >> 2) & 1) * 4 + c;
            int gr  = q0 + row;
            if (gr < N) {
                float f = (((i >> 1) & 1) == 0) ? inv0 : inv1;
                *reinterpret_cast<__half2*>(Ob + gr * osn + col) =
                    __floats2half2_rn(o[t].x[i] * f, o[t].x[i + 1] * f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// v2: warp pairing + 2 row-tiles per warp.
//   warp w -> query rows [(w>>1)*32, +32), column half (w&1)
//   B-fragments reused across both row tiles: 76 -> 56 shared loads per warp.
//   Row max exchanged with the partner warp once per tile; row sums merged
//   only in the epilogue.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(NTHREADS, 1)
attn_fwd_v2(const half* __restrict__ Qg, const half* __restrict__ Kg,
            const half* __restrict__ Vg, half* __restrict__ Og,
            int N, WArgs a)
{
    extern __shared__ half smem[];
    half* Qs = smem;
    half* Ks = Qs + BR * QS;
    half* Vs = Ks + BC * QS;
    half* Ps = Vs + BC * QS;
    float* Pmax = reinterpret_cast<float*>(Ps + BR * PS);
    float* Pl   = Pmax + WARPS * 32;

    const int tid  = threadIdx.x;
    const int w    = tid >> 5;
    const int lane = tid & 31;
    const int g    = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
    const int c    = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
    const int hf   = w & 1;
    const int pw   = w ^ 1;
    const int qb   = (w >> 1) * 32;
    const int s0   = hf * 2;
    const int o0   = hf * 4;
    const bool leader = ((lane & 10) == 0);

    const long long qsn = a.q.sn, ksn = a.k.sn, vsn = a.v.sn, osn = a.o.sn;

    const int q0 = blockIdx.x * BR;
    const int bi = blockIdx.y / a.H;
    const int hi = blockIdx.y - bi * a.H;
    const half* Qb = Qg + bi * a.q.sb + hi * a.q.sh;
    const half* Kb = Kg + bi * a.k.sb + hi * a.k.sh;
    const half* Vb = Vg + bi * a.v.sb + hi * a.v.sh;
    half*       Ob = Og + bi * a.o.sb + hi * a.o.sh;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * NTHREADS;
        int rr  = idx >> 4;
        int c8  = (idx & 15) << 3;
        int gr  = q0 + rr;
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 val = (gr < N) ? *reinterpret_cast<const float4*>(Qb + gr * qsn + c8) : z;
        *reinterpret_cast<float4*>(Qs + rr * QS + c8) = val;
    }

    float4 kr[4], vr[4];
    const int nt = (N + BC - 1) / BC;
    const float scale2 = a.scale * 1.4426950408889634f;

    PREFETCH(0);
    COMMIT();
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[2][4];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt)
        #pragma unroll
        for (int u = 0; u < 4; ++u) wmma::fill_fragment(o[rt][u], 0.f);

    float m[2][2], l[2][2];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) { m[rt][h] = -INFINITY; l[rt][h] = 0.f; }

    for (int j = 0; j < nt; ++j) {
        if (j + 1 < nt) PREFETCH(j + 1);
        const int k0 = j * BC;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s[2][2];
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt)
            #pragma unroll
            for (int u = 0; u < 2; ++u) wmma::fill_fragment(s[rt][u], 0.f);

        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u)
                wmma::load_matrix_sync(b[u], Ks + ((s0 + u) * 16) * QS + kk, QS);
            #pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aq;
                wmma::load_matrix_sync(aq, Qs + (qb + rt * 16) * QS + kk, QS);
                #pragma unroll
                for (int u = 0; u < 2; ++u) wmma::mma_sync(s[rt][u], aq, b[u], s[rt][u]);
            }
        }

        float mx[2][2];
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            mx[rt][0] = -INFINITY; mx[rt][1] = -INFINITY;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int col = (s0 + u) * 16 + ((i >> 2) & 1) * 4 + (i & 1) + c;
                    float val = (k0 + col < N) ? s[rt][u].x[i] * scale2 : -INFINITY;
                    s[rt][u].x[i] = val;
                    mx[rt][(i >> 1) & 1] = fmaxf(mx[rt][(i >> 1) & 1], val);
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                mx[rt][h] = fmaxf(mx[rt][h], __shfl_xor_sync(0xffffffffu, mx[rt][h], 2));
                mx[rt][h] = fmaxf(mx[rt][h], __shfl_xor_sync(0xffffffffu, mx[rt][h], 8));
            }
            if (leader) {
                Pmax[w * 32 + rt * 16 + g]     = mx[rt][0];
                Pmax[w * 32 + rt * 16 + g + 2] = mx[rt][1];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            mx[rt][0] = fmaxf(mx[rt][0], Pmax[pw * 32 + rt * 16 + g]);
            mx[rt][1] = fmaxf(mx[rt][1], Pmax[pw * 32 + rt * 16 + g + 2]);
        }

        float nm[2][2], al[2][2];
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float t = fmaxf(m[rt][h], mx[rt][h]);
                if (t == -INFINITY) t = 0.f;
                nm[rt][h] = t;
                al[rt][h] = exp2f(m[rt][h] - t);
            }
            float sum[2] = {0.f, 0.f};
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int h = (i >> 1) & 1;
                    float p = exp2f(s[rt][u].x[i] - nm[rt][h]);
                    s[rt][u].x[i] = p;
                    sum[h] += p;
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 2);
                sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 8);
                l[rt][h] = l[rt][h] * al[rt][h] + sum[h];
                m[rt][h] = nm[rt][h];
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    int row = qb + rt * 16 + g + ((i >> 1) & 1) * 2;
                    int col = (s0 + u) * 16 + ((i >> 2) & 1) * 4 + c;
                    *reinterpret_cast<__half2*>(Ps + row * PS + col) =
                        __floats2half2_rn(s[rt][u].x[i], s[rt][u].x[i + 1]);
                }
            }
        }
        __syncthreads();

        if (!__all_sync(0xffffffffu, (al[0][0] == 1.f) && (al[0][1] == 1.f)
                                  && (al[1][0] == 1.f) && (al[1][1] == 1.f))) {
            #pragma unroll
            for (int rt = 0; rt < 2; ++rt)
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        o[rt][u].x[i] *= al[rt][(i >> 1) & 1];
        }

        #pragma unroll
        for (int kk = 0; kk < BC; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u)
                wmma::load_matrix_sync(vb[u], Vs + kk * QS + (o0 + u) * 16, QS);
            #pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, Ps + (qb + rt * 16) * PS + kk, PS);
                #pragma unroll
                for (int u = 0; u < 4; ++u) wmma::mma_sync(o[rt][u], pa, vb[u], o[rt][u]);
            }
        }

        __syncthreads();
        if (j + 1 < nt) COMMIT();
        __syncthreads();
    }

    if (leader) {
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            Pl[w * 32 + rt * 16 + g]     = l[rt][0];
            Pl[w * 32 + rt * 16 + g + 2] = l[rt][1];
        }
    }
    __syncthreads();
    float inv[2][2];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float tot = l[rt][h] + Pl[pw * 32 + rt * 16 + g + h * 2];
            inv[rt][h] = (tot > 0.f) ? 1.f / tot : 0.f;
        }
    }
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt)
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                int row = qb + rt * 16 + g + ((i >> 1) & 1) * 2;
                int col = (o0 + u) * 16 + ((i >> 2) & 1) * 4 + c;
                int gr  = q0 + row;
                if (gr < N) {
                    float f = inv[rt][(i >> 1) & 1];
                    *reinterpret_cast<__half2*>(Ob + gr * osn + col) =
                        __floats2half2_rn(o[rt][u].x[i] * f, o[rt][u].x[i + 1] * f);
                }
            }
}

// ---------------------------------------------------------------------------
// layout probe: C[r][c] = 100*r + c, dump every lane's 8 accumulator elements
// ---------------------------------------------------------------------------
extern "C" __global__ void layout_probe(float* out)
{
    __shared__ half A[256], B[256];
    int t = threadIdx.x;
    for (int idx = t; idx < 256; idx += 32) {
        int r = idx >> 4, cc = idx & 15;
        A[idx] = __float2half(cc == 0 ? (float)r : (cc == 1 ? 1.f : 0.f));
        B[idx] = __float2half(r == 0 ? 100.f : (r == 1 ? (float)cc : 0.f));
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    wmma::load_matrix_sync(a, A, 16);
    wmma::load_matrix_sync(b, B, 16);
    wmma::mma_sync(acc, a, b, acc);
    for (int i = 0; i < 8; ++i) out[t * 8 + i] = acc.x[i];
}

// ---------------------------------------------------------------------------
// host exports
// ---------------------------------------------------------------------------
extern "C" H3EXPORT int attn_smem_bytes(void) { return SMEM_BYTES; }
extern "C" H3EXPORT int attn_head_dim(void)   { return HD; }

extern "C" H3EXPORT int attn_device_ok(int dev)
{
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
    return (p.major == 7 && p.minor == 0) ? 1 : 0;
}

static int ensure_attr(int variant)
{
    static bool done[2] = {false, false};
    int vi = (variant == 2) ? 1 : 0;
    if (done[vi]) return 0;
    int bytes = vi ? SMEM_BYTES_V2 : SMEM_BYTES;
    void* fn  = vi ? (void*)attn_fwd_v2 : (void*)attn_fwd;
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return (int)e;
    done[vi] = true;
    return 0;
}

// fully strided entry point. strides in ELEMENTS, last dim contiguous.
extern "C" H3EXPORT int attn_launch_strided(
    const void* Q, const void* K, const void* V, void* O,
    int B, int H, int N, int D,
    long long qsb, long long qsh, long long qsn,
    long long ksb, long long ksh, long long ksn,
    long long vsb, long long vsh, long long vsn,
    long long osb, long long osh, long long osn,
    float scale, int variant, void* stream)
{
    if (D != HD) return -3;
    if (N <= 0 || B <= 0 || H <= 0) return -4;
    int rc = ensure_attr(variant);
    if (rc) return rc;
    WArgs a;
    a.q.sb = qsb; a.q.sh = qsh; a.q.sn = qsn;
    a.k.sb = ksb; a.k.sh = ksh; a.k.sn = ksn;
    a.v.sb = vsb; a.v.sh = vsh; a.v.sn = vsn;
    a.o.sb = osb; a.o.sh = osh; a.o.sn = osn;
    a.H = H; a.scale = scale;
    dim3 grid((N + BR - 1) / BR, B * H);
    int bytes = (variant == 2) ? SMEM_BYTES_V2 : SMEM_BYTES;
    if (variant == 2)
        attn_fwd_v2<<<grid, NTHREADS, bytes, (cudaStream_t)stream>>>(
            (const half*)Q, (const half*)K, (const half*)V, (half*)O, N, a);
    else
        attn_fwd<<<grid, NTHREADS, bytes, (cudaStream_t)stream>>>(
            (const half*)Q, (const half*)K, (const half*)V, (half*)O, N, a);
    return (int)cudaGetLastError();
}

// contiguous [BH, N, 128] convenience wrapper (used by the tests)
extern "C" H3EXPORT int attn_launch(const void* Q, const void* K, const void* V, void* O,
                                    int BH, int N, int D, float scale, int variant, void* stream)
{
    long long bh = (long long)N * HD;
    return attn_launch_strided(Q, K, V, O, 1, BH, N, D,
                               bh, bh, HD, bh, bh, HD, bh, bh, HD, bh, bh, HD,
                               scale, variant, stream);
}

extern "C" H3EXPORT int probe_launch(void* out, void* stream)
{
    layout_probe<<<1, 32, 0, (cudaStream_t)stream>>>((float*)out);
    return (int)cudaGetLastError();
}
