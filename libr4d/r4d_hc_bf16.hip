// r4d_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter, hc_read,
// hc_write and hc_project.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// ============================== hc_read is two kernels ==============================
//
// The read is
//
//     N   = grouped_rmsnorm(h)                     [HN]   HN = hc * n
//     d   = silu(W_down @ N / hc)                  [LR]   LR = lowrank
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )  [n]
//     inj = 2 * sigmoid(W_inj @ N / hc)            [hc]
//
// `x` depends on all of `d`, so no workgroup can produce a channel of `x` before every column of
// `d` exists. The kernel boundary serves as the grid-wide barrier, without cooperative launch.
// For a small decode step (E4M3, hc 4, n 2560, up to seven rows), hc_read_fused_kernel runs A and
// B as one grid instead, its B blocks waiting on a ticket-ordered counter (see that kernel's note).
//
// Weight traffic, not arithmetic, decides the decomposition. At Qwen3.8-Flash-Next's shape
// (n 2560, hc 4, LR 320) each mixing matrix is 6.55 MB and there are 96 connections: 1.27 GB per
// step, a 2.1 ms floor at ~600 GB/s, against a negligible 6.6M MACs per token. So each weight byte
// must be read once per step:
//
//   kernel A   grid (ceil(LR/64), T). A workgroup owns 64 columns of W_down and reads all of h
//              for the norm, so W_down is read once and h ceil(LR/64) times per row (100 KB
//              against 1.3 MB of W_down per workgroup).
//   kernel B   grid (n/128, T). A workgroup owns 128 channels (hc*128 rows of W_up), so W_up is
//              read once, and `u` is never materialised because the workgroup holds all hc rows of
//              a channel and does the mean itself.
//
// 128 channels are exactly one fp8 scale group, so kernel B also quantises `x` to fp8 with no
// extra pass or launch (a separate quant_act_fp8 at 96 connections would cost ~0.43 ms of launch
// overhead).
//
// Tiled path: above ~8 rows the per-row kernels would re-read both matrices per row, so the
// products run tiled. A tile over the flattened channel index (64 consecutive `j`) covers one
// sub-stream, putting a channel's hc terms in different workgroups; `u` must then go through
// `ubuf` and a third kernel (`hc_mix`), costing a launch and a 1.28 MB round trip per connection.
//
// `hc_up_mix_tiled_kernel` instead tiles over (sub-stream, channel) pairs: the same W_up bytes in
// hc runs of NT/hc rows, with all hc terms of a channel in one workgroup. A workgroup then owns
// NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
// workgroups covering a group quantise it (1-2% of the step at multi-sequence decode, same
// output). At the 128-row prefill tile the same pairing is `hc_up_mix_wide_kernel`, which keeps a
// channel's sub-streams in one lane's accumulators instead of LDS.
//
// ============================== matching the reference ==============================
//
// libref/ref_hc.cpp is the oracle. torch's grouped norm returns `.type_as(x)`, so the reference
// model reads a bf16 N in both matrix products and the final multiply. This kernel narrows N, `d`
// and sigmoid(u) in the same places. Sums of squares are f32 here and f64 there, within bf16
// tolerance.
#include <hip/hip_runtime.h>

#include "r4d_ika.h"   // lever IKA (DRAFTER track round 50): R4D_IKA_ENTRY()
#include <atomic>
#include <chrono>
#include <cstdio>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <dlfcn.h>   // Qwen loop round 88 lever HPR: the core's rad_tape_capturing (dlsym RTLD_DEFAULT)
#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_chain.h"
#include "r4d_pfc.h"   // qwen-amd lever PFC (sched lane): the prefill hc chain's chained launches
#include "r4d_gdn_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include "r4d_fwht.h"
#include "r4d_hc_fp8.h"
#include "r4d_q8.h"

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. Halving `ta` only doubles redundant
 * work, since each workgroup re-reads all of `h` and the norm weight (60 KiB here) before its own
 * W_down columns (4.8 MB of re-read at ta=4, 2.4 MB at ta=8). A kernel short of blocks should
 * double the number at its own call site. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kUpTB    = 128;    // CHANNELS a workgroup owns -- and one fp8 scale group
constexpr int kFp8Grp  = 128;
constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long weight row

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

/* bf16 in whole registers. gfx12's compiler holds a 16-bit value in a register half: shorts written
 * through a union cost a half move each before the pack, and a lone d16 load leaves the other half
 * live, waiting on that register's last write. These helpers keep values 32 bits wide (pairs packed
 * with f2bf2, same rounding as f2bf; halves read by shift and mask; lone bf16 loaded zero-extended)
 * and give the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
__device__ __forceinline__ void bf8_f(r4d_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
/* Read through a global pointer; through a generic one the load is still flat_load_d16_b16. */
typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

/* ---- E4M3 mixing matrices (r4d_hc_fp8.h) ------------------------------------------------
 *
 * Every kernel reading mix_down or mix_up has an F8 form, selected by the stored dtype: a row is
 * its codes then its f32 group scales, `ld` bytes apart. Per-row kernels multiply codes in f32 and
 * scale each group's partial sum; tiled kernels decode into their bf16 staging tile with the scale
 * applied and keep the bf16 WMMA. The bf16 form compiles from the same text with F8 false. */

/* Eight E4M3 codes, two dwords of them, to f32 in order: v_cvt_pk_f32_fp8, two a time. */
__device__ __forceinline__ void e4m3x8(uint32_t lo, uint32_t hi, float* f) {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, true);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

/* Eight bf16 of a uint4 to f32, in order. */
__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i]     = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

/* e4m3x8_bf16 on codes already in registers. */
__device__ __forceinline__ uint4 e4m3x8_bf16v(uint2 c, float sc) {
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}
/* Eight codes of an E4M3 row, decoded and scaled into the bf16 a tiled kernel stages. */
__device__ __forceinline__ uint4 e4m3x8_bf16(const unsigned char* __restrict__ codes, float sc) {
    const uint2 c = *(const uint2*)codes;
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}

/* A wave's dot of the natural-order LDS vector with one E4M3 row of mix_down. A lane takes sixteen
 * consecutive codes of every 512-element step (one 16-byte load, so a wave requests 512 bytes like
 * the bf16 dots). The sixteen share one 128-group, whose scale multiplies the lane's partial sum
 * for the step. kU steps are loaded before the first is summed. K is a multiple of 512. */
constexpr long kHc8Step = kWave * 16;

__device__ __forceinline__ float hc8_dot16(const unsigned short* __restrict__ sv, uint4 c) {
    float wf[16], nf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    bf16x8(*(const uint4*)sv, nf);
    bf16x8(*(const uint4*)(sv + 8), nf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ float hc8_dot_down(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr, long K,
                                              int lane) {
    const float* __restrict__ sr = (const float*)(wr + K);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c[kU];
        float s[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c[u] = *(const uint4*)(wr + e);
            s[u] = sr[e / r4d_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            acc = fmaf(hc8_dot16(sv + e, c[u]), s[u], acc);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        acc = fmaf(hc8_dot16(sv + e, *(const uint4*)(wr + e)), sr[e / r4d_hc8::kDownGroup], acc);
    }
    return acc;
}

/* hc8_dot_down for two rows of W_down at once, one read of N from LDS feeding both, so a wave
 * owning two columns (four rows of a decode step) reads the 20 KB vector once rather than once per
 * column; kernel A's dots are LDS-bound. Each row's sum is the same fmaf sequence as
 * hc8_dot_down's. */
__device__ __forceinline__ float hc8_dot16n(const float* nf, uint4 c) {
    float wf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ void hc8_dot_down2(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr0,
                                              const unsigned char* __restrict__ wr1, long K,
                                              int lane, float& out0, float& out1) {
    const float* __restrict__ sr0 = (const float*)(wr0 + K);
    const float* __restrict__ sr1 = (const float*)(wr1 + K);
    float acc0 = 0.0f, acc1 = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c0[kU], c1[kU];
        float s0[kU], s1[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c0[u] = *(const uint4*)(wr0 + e);
            c1[u] = *(const uint4*)(wr1 + e);
            s0[u] = sr0[e / r4d_hc8::kDownGroup];
            s1[u] = sr1[e / r4d_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            float nf[16];
            bf16x8(*(const uint4*)(sv + e), nf);
            bf16x8(*(const uint4*)(sv + e + 8), nf + 8);
            acc0 = fmaf(hc8_dot16n(nf, c0[u]), s0[u], acc0);
            acc1 = fmaf(hc8_dot16n(nf, c1[u]), s1[u], acc1);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        float nf[16];
        bf16x8(*(const uint4*)(sv + e), nf);
        bf16x8(*(const uint4*)(sv + e + 8), nf + 8);
        acc0 = fmaf(hc8_dot16n(nf, *(const uint4*)(wr0 + e)), sr0[e / r4d_hc8::kDownGroup], acc0);
        acc1 = fmaf(hc8_dot16n(nf, *(const uint4*)(wr1 + e)), sr1[e / r4d_hc8::kDownGroup], acc1);
    }
    out0 = acc0;
    out1 = acc1;
}

/* One thread's quarter of an E4M3 row of mix_up against RG rows of `d` in LDS. The quarter is the
 * row's scale group (r4d_hc8::up_group), so its partial sums are complete before scaling, and four
 * threads' sums make the row. All of a quarter's sixteen-code loads issue before the first is used
 * (five at lowrank 320); kUpMaxQ bounds lowrank at 512. */
constexpr int kUpMaxQ = 8;
template <int RG>
__device__ __forceinline__ void hc8_dot_up(const float* __restrict__ sd, long lr,
                                           const unsigned char* __restrict__ wr, int q4,
                                           float* acc) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
    uint4 c[kUpMaxQ];
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) c[i] = *(const uint4*)(wr + k0 + 16 * i);
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[16];
        e4m3x8(c[i].x, c[i].y, wf);
        e4m3x8(c[i].z, c[i].w, wf + 8);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float* dr = sd + (long)r * lr + k0 + 16 * i;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[r] = fmaf(wf[t], dr[t], acc[r]);
        }
    }
    const float sc = ((const float*)(wr + lr))[q4];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float a = acc[r] * sc;
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[r] = a;
    }
}

/* hc8_up_dot_rows over `d` already in floats: the same fmaf sequence on the same values. */
template <int RG, int RPT, typename Q>
__device__ __forceinline__ void hc8_up_dot_rows_f(const float* __restrict__ sdf, long lr, const Q* o,
                                                  int q4, float (*acc)[RG]) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[m][r] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i >= nq) break;
        float wf[RPT][16];
#pragma unroll
        for (int m = 0; m < RPT; ++m) {
            e4m3x8(o[m].c[i].x, o[m].c[i].y, wf[m]);
            e4m3x8(o[m].c[i].z, o[m].c[i].w, wf[m] + 8);
        }
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float4* dr = (const float4*)(sdf + (long)r * lr + k0 + 16 * i);
            const float4 d0 = dr[0], d1 = dr[1], d2 = dr[2], d3 = dr[3];
            const float dv[16] = { d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w,
                                   d2.x, d2.y, d2.z, d2.w, d3.x, d3.y, d3.z, d3.w };
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int m = 0; m < RPT; ++m) acc[m][r] = fmaf(wf[m][t], dv[t], acc[m][r]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            float a = acc[m][r] * o[m].sc;
            a += __shfl_xor(a, 1);
            a += __shfl_xor(a, 2);
            acc[m][r] = a;
        }
}

/* hc8_dot_up split at its loads, so a kernel can issue them before `d` exists: a
 * quarter's codes and its group scale, then the same arithmetic in the same order. */
struct Hc8UpQuarter {
    uint4 c[kUpMaxQ];
    float sc;
};
__device__ __forceinline__ void hc8_up_load(const unsigned char* __restrict__ wr, long lr,
                                            int q4, Hc8UpQuarter& o) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) o.c[i] = *(const uint4*)(wr + k0 + 16 * i);
    o.sc = ((const float*)(wr + lr))[q4];
}
/* RPT rows of W_up with the same quarter against RG rows of `d`: each value of `d` read from LDS
 * feeds RPT products, and `d` sits in LDS as the bf16 it is, sixteen values in two 16-byte reads
 * (the quarter, its group and lr are multiples of 16 by r4d_hc8::group_ok, and the base is aligned).
 * Read as floats a value at a time, the dot would be a chain of LDS round trips. Each (row, r)
 * accumulates the same fmaf sequence on the same values as hc8_dot_up. */
template <int RG, int RPT>
__device__ __forceinline__ void hc8_up_dot_rows(const unsigned short* __restrict__ sdh, long lr,
                                                const Hc8UpQuarter* o, int q4,
                                                float (*acc)[RG]) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[m][r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[RPT][16];
#pragma unroll
        for (int m = 0; m < RPT; ++m) {
            e4m3x8(o[m].c[i].x, o[m].c[i].y, wf[m]);
            e4m3x8(o[m].c[i].z, o[m].c[i].w, wf[m] + 8);
        }
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const unsigned short* dr = sdh + (long)r * lr + k0 + 16 * i;
            float dv[16];
            bf8_f(*(const uint4*)dr, *(float(*)[8])dv);
            bf8_f(*(const uint4*)(dr + 8), *(float(*)[8])(dv + 8));
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int m = 0; m < RPT; ++m) acc[m][r] = fmaf(wf[m][t], dv[t], acc[m][r]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < RPT; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            float a = acc[m][r] * o[m].sc;
            a += __shfl_xor(a, 1);
            a += __shfl_xor(a, 2);
            acc[m][r] = a;
        }
}

/* On the VALU, not the LDS crossbar (r4d_common.h). The norm prologue reduces `hc + 1`
 * accumulators back to back with a runtime `hc`, so the exchanges form one long dependency chain.
 * Bit-identical: same lanes, same order. */
__device__ __forceinline__ float wave_sum(float v) { return r4d_wave_sum(v); }

/* A barrier that orders LDS only. __syncthreads() fences at workgroup scope, which in
 * WGP mode on gfx12 waits for every outstanding global load: a load issued for the next pass of a
 * K loop cannot stay in flight across it, so a software-pipelined loop runs as serially as the
 * plain one. Where a barrier guards only LDS tiles, this one leaves global loads in flight.
 * The explicit s_wait_dscnt is the gfx12 drain the release fence is meant to lower to but
 * misses across a loop back-edge; see lds_barrier() in r4d_common.h. */
__device__ __forceinline__ void hc_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#ifndef R4D_EMU_HOST
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) { R4D_IKA_ENTRY();
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__
void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                          unsigned short* __restrict__ h,
                          long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}
/* The plain and chained forms (r4d_chain.h; qfn-on-ds lever HWC, hc_readv bit 13): every block leaves through the wrapper. */
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) { R4D_IKA_ENTRY();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
}
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_write(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                       unsigned short* __restrict__ h,
                       long rows, long n, int hc, long yrow, long irow, long hrow) {
    r4d_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    r4d_chain_done();
}

/* The same write, eight elements a thread (fn4 hcw, rebased 9.11.2026 from the 1.15.1 line's b9ebe5f):
 * 16-byte loads and stores of `y` and every stream of `h` where the plain form moves 2 bytes a thread
 * (127, mpB prefill profile: 204 us a call at a 2048-row piece against ~147 us of traffic at 640 GB/s).
 * The same arithmetic on every element in the same expression, f2bf(bf2f(h) + g[c] * bf2f(y)) --
 * f2bf2 packs with f2bf's rounding and bf16w_lo / _hi are bf2f -- so the bytes equal the plain
 * form's. One work item = (row, 8-element word); a row's gains are read per stream from `inj`
 * (8 bytes, cached), not staged: rows of one workgroup differ. Taken under hc_write_vec() when n,
 * both row pitches and both bases are 16-byte multiples. */
__device__ __forceinline__
void hc_write_vec_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                              unsigned short* __restrict__ h,
                              long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long wpr  = n >> 3;                                  /* 8-element words a row */
    const long item = (long)blockIdx.x * kThreads + threadIdx.x;
    if (item >= rows * wpr) return;
    const long r = item / wpr, i0 = (item - r * wpr) * 8;
    const uint4 yw = *(const uint4*)(y + r * yrow + i0);
    float yv[8];
    bf8_f(yw, yv);
    unsigned short* hp = h + r * hrow + i0;
    for (int c = 0; c < hc; ++c) {
        const float g = bf2f(inj[r * irow + c]);
        uint4* p = (uint4*)(hp + (long)c * n);
        float hv[8];
        bf8_f(*p, hv);
        float o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = hv[k] + g * yv[k];
        *p = f2bf8(o);
    }
}
__global__ __launch_bounds__(kThreads)
void hc_write_vec_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                         unsigned short* __restrict__ h,
                         long rows, long n, int hc, long yrow, long irow, long hrow) { R4D_IKA_ENTRY();
    hc_write_vec_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
}
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_write_vec(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                           unsigned short* __restrict__ h,
                           long rows, long n, int hc, long yrow, long irow, long hrow) {
    r4d_chain_wait();
    hc_write_vec_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    r4d_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow, float scale) { R4D_IKA_ENTRY();
    const long r = blockIdx.y;
    if (r >= rows || on[r] == 0) return;   /* a row's switch: the whole workgroup takes it */
    unsigned short* hp = h + r * hrow + (long)blockIdx.x * n;

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * v[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = r4d_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * v[i]);
}

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but
 * summing in the scalar form's order.
 *
 * A strided `j = lane` loop issues 64-byte loads per wave instruction (219 GB/s here, against 631
 * for the lm head). Eight contiguous bf16 per lane (512 bytes) reaches 554 but changes which j a
 * lane owns, and so the last bit of every output. So the wide load is staged through LDS and each
 * lane reads back its strided subset, ascending (lane L sums j = L, L+32, ...). This is also
 * faster than reordering j (8.9 us vs 9.0, scalar 29.9), whose lanes conflict on `sN`'s banks.
 * `stage` is this wave's own 256-entry slot, so no barrier is needed: a wave's LDS operations
 * complete in order.
 *
 * An unaligned row (base or `HN % 8`) falls back to the scalar loop. */
__device__ __forceinline__ float sv_at(const unsigned short* p, long i) { return bf2f(p[i]); }
__device__ __forceinline__ float sv_at(const float* p, long i) { return p[i]; }

/* `kU` is how many loads a wave keeps in flight, which sets kernel A's speed. With one load per
 * iteration the global latency is fully exposed: 40 workgroups of 8 waves keep only 320 x 512 B in
 * flight, 258 GB/s, while kernel B reaches 504 GB/s on the same bytes because each wave owns eight
 * rows. Block count (40 to 160) makes no difference; depth does. So kU loads are issued into
 * registers first (back-to-back global_load_dwordx4), then walked through LDS one at a time.
 *
 * Bit-identical: the summation order is unchanged, only arrival time moves. The staging slot is
 * reused kU times (kU ordered LDS round trips, ~100 cycles each) rather than replicated, which
 * would raise kernel A's LDS from 25 to 37 KiB and halve its occupancy. */
template <int kU, typename SV>
__device__ __forceinline__ float wave_dot_lds(const SV* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane, unsigned short* stage) {
    constexpr long kPer = kWave * 8;
    float acc = 0.0f;
    long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if (kU > 1) {
            for (; j + kPer * kU <= HN; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int jj = lane + t * kWave;
                        acc += sv_at(sv, j + (long)u * kPer + jj) * bf2f(stage[jj]);
                    }
                }
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = lane + t * kWave;
                acc += sv_at(sv, j + jj) * bf2f(stage[jj]);
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) acc += sv_at(sv, i) * bf2f(wr[i]);
    return acc;
}

/* Swizzled form: N is held in LDS transposed within each 256-element chunk, and the weight is
 * transposed by the load.
 *
 * wave_dot_lds reads N at strided addresses (lane L takes L, L+32, ...). A strided 16-bit LDS read
 * puts 32 lanes on 16 banks, two cycles for half a cycle's bytes; with the weight's matching reads
 * the inner loop is 228 instructions for 32 lane-FMAs, and the kernel is issue-bound (M=1 at
 * 6.55 MB and M=4 at 26.2 MB both take 18.7 us).
 *
 * N layout: within a 256-element chunk, logical p is stored at physical (p % 32) * 8 + (p / 32),
 * so lane L's eight elements are one conflict-free ds_load_b128. Requires n % 256 == 0 so a chunk
 * never straddles a sub-stream; otherwise the plain layout and loop are used (the `swz` flag).
 * Whoever writes N pays: a plain staged copy transposed in LDS would be an 8-way conflict, so
 * staging and rescale are one pass in which a thread reads its eight `h` and `w` from global and
 * writes one ds_store_b128. The sum of squares then reads `h` from global (20 KiB a block against
 * 320 KiB of W_down). Its order is unchanged: thread tid accumulates i = tid, tid + 256, ...
 *
 * Weight: `global_load_tr_b128` (r4d_common.h) gives lane j of each 8-lane group element j from
 * all eight lanes' addresses. With L = 8g + i naming `wr + j + 8g + 32i`, lane L receives elements
 * L, L+32, ... L+224 in ascending order, all 16-byte aligned (`swz` requires `down` aligned). This
 * removes the staging store and eight conflicting ds_load_u16 per chunk; no `stage` slot is used.
 *
 * Bit-identical: lane L multiplies the same elements in the same order; only addresses move. */
template <int kU>
__device__ __forceinline__ float wave_dot_swz(const unsigned short* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kPer * kU <= HN; j += kPer * kU) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
            v[u] = __builtin_bit_cast(uint4, load_tr_b128(wr + j + (long)u * kPer + woff));
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const uint4 g = *(const uint4*)(sv + j + (long)u * kPer + lane * 8);
            const unsigned short* gp = (const unsigned short*)&g;
            const unsigned short* wp = (const unsigned short*)&v[u];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
        }
    }
    for (; j + kPer <= HN; j += kPer) {
        const uint4 g = *(const uint4*)(sv + j + lane * 8);
        const unsigned short* gp = (const unsigned short*)&g;
        const uint4 w = __builtin_bit_cast(uint4, load_tr_b128(wr + j + woff));
        const unsigned short* wp = (const unsigned short*)&w;
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
    }
    return acc;
}

/* ============================================================== mtp_enter
 *
 * The multi-token-prediction head's entry. It lives here because it has hc_read's shape: a wide
 * stream, a grouped norm over it, and a matvec whose weight dominates traffic.
 *
 *     ne[j]    = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
 *     fe[i]    = fc_e[i] . ne
 *     nh[k][j] = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)          rs[k] over sub-stream k
 *     x[k*n+i] = fc_h[i] . nh[k] + fe[i]                         for each of the hc sub-streams
 *
 * fc_h[i] is read once and used hc times. The two square matrices are 13.1 MB here and the
 * arithmetic is negligible, so a workgroup owns kMtpOutTB output channels, stages `nh` and `ne` in
 * LDS, and walks each weight row once with hc accumulators live (hc separate dots would read fc_h
 * hc times).
 *
 * Every workgroup recomputes the norms: 25 KB of `h` and `e` against its 327 KB of weights,
 * cheaper than a second launch and a scratch buffer for five scalars. */
constexpr int kMtpOutTB = 32;    // output channels a workgroup owns: 80 blocks at n = 2560
/* From this many rows the tiled form is used: at one row the per-row kernel reads the weight once
 * and is the floor; from two rows the tiled form is never worse per step and up to 2.7x faster per
 * call. */
constexpr long kMtpTileMinRows = 2;
/* `nh` + `ne` in LDS, in elements: 64 KiB less the staging slots and reduction planes. */
constexpr long kMtpLdsMaxN = 28672;

/* One pass over a weight row with hc accumulators live, staged through LDS as in wave_dot_lds to
 * keep the summation order (lane L sums j = L, L+32, ...). */
template <int kU>
__device__ __forceinline__ void wave_dot_hc(const unsigned short* __restrict__ sv, long svstride,
                                            int hc, const unsigned short* __restrict__ wr, long n,
                                            int lane, unsigned short* stage, float* acc) {
    constexpr long kPer = kWave * 8;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u && (n % 8) == 0) {
        if (kU > 1) {
            for (; j + kPer * kU <= n; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int  jj = lane + t * kWave;
                        const long jg = j + (long)u * kPer + jj;
                        const float wv = bf2f(stage[jj]);
                        for (int c = 0; c < hc; ++c)
                            acc[c] += bf2f(sv[(long)c * svstride + jg]) * wv;
                    }
                }
            }
        }
        for (; j + kPer <= n; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int  jj = lane + t * kWave;
                const long jg = j + jj;
                const float wv = bf2f(stage[jj]);
                for (int c = 0; c < hc; ++c)
                    acc[c] += bf2f(sv[(long)c * svstride + jg]) * wv;
            }
        }
    }
    for (long i = j + lane; i < n; i += kWave) {
        const float wv = bf2f(wr[i]);
        for (int c = 0; c < hc; ++c) acc[c] += bf2f(sv[(long)c * svstride + i]) * wv;
    }
}

/* Both weight rows of one output channel in one pass, over `nh` and `ne` held transposed per
 * 256-element chunk as in wave_dot_swz: a lane's eight elements are one ds_load_b128 per stream,
 * and each weight row arrives transposed by global_load_tr_b128. The fc_h row feeds the hc stream
 * accumulators, the fc_e row feeds `ae`; all 2*kU loads of an iteration issue before the first is
 * read.
 *
 * The plain-layout pair (wave_dot_hc, wave_dot_lds) uses conflicting strided 16-bit LDS reads and
 * an accumulator array indexed by runtime `hc` (private memory). Here a chunk is hc + 1
 * conflict-free loads and the accumulators are unrolled over kHcMax with a guard, so they stay in
 * registers. Bit-identical to that pair: each accumulator's summation order is unchanged. */
template <int kU>
__device__ __forceinline__ void wave_dot_mtp_swz(const unsigned short* __restrict__ snh,
                                                 const unsigned short* __restrict__ sne,
                                                 const unsigned short* __restrict__ wh_row,
                                                 const unsigned short* __restrict__ we_row,
                                                 long n, int hc, int lane, float* acc, float& ae) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    auto chunk = [&](long jc, const uint4& vh, const uint4& ve) {
        const unsigned short* wp = (const unsigned short*)&vh;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c < hc) {
                const uint4 g = *(const uint4*)(snh + (long)c * n + jc);
                const unsigned short* gp = (const unsigned short*)&g;
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[c] += bf2f(gp[t]) * bf2f(wp[t]);
            }
        }
        const uint4 g = *(const uint4*)(sne + jc);
        const unsigned short* gp = (const unsigned short*)&g;
        const unsigned short* ep = (const unsigned short*)&ve;
#pragma unroll
        for (int t = 0; t < 8; ++t) ae += bf2f(gp[t]) * bf2f(ep[t]);
    };
    long j = 0;
    for (; j + kPer * kU <= n; j += kPer * kU) {
        uint4 vh[kU], ve[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            vh[u] = __builtin_bit_cast(uint4, load_tr_b128(wh_row + j + (long)u * kPer + woff));
            ve[u] = __builtin_bit_cast(uint4, load_tr_b128(we_row + j + (long)u * kPer + woff));
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) chunk(j + (long)u * kPer + lane * 8, vh[u], ve[u]);
    }
    for (; j + kPer <= n; j += kPer) {
        const uint4 vh = __builtin_bit_cast(uint4, load_tr_b128(wh_row + j + woff));
        const uint4 ve = __builtin_bit_cast(uint4, load_tr_b128(we_row + j + woff));
        chunk(j + lane * 8, vh, ve);
    }
}

__global__ __launch_bounds__(kThreads)
void mtp_enter_kernel(const unsigned short* __restrict__ h, const unsigned short* __restrict__ e,
                      const float* __restrict__ wh, const float* __restrict__ we,
                      const unsigned short* __restrict__ fch,
                      const unsigned short* __restrict__ fce,
                      unsigned short* __restrict__ x,
                      long rows, long n, int hc, int flat, float eps, float wadd,
                      long hrow, long erow, long xrow) { R4D_IKA_ENTRY();
    extern __shared__ unsigned short sM[];        /* [hc * n] nh, then [n] ne */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_pe[kWaves];
    __shared__ float s_scale[kHcMax];
    __shared__ float s_rse;
    __shared__ unsigned short s_stage[kWaves][kWave * 8];

    const long r = blockIdx.y;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    unsigned short* s_nh = sM;
    unsigned short* s_ne = sM + HN;

    const unsigned short* hp = h + r * hrow;
    const unsigned short* ep = e + r * erow;
    unsigned short*       xp = x + r * xrow;

    const int tid  = (int)threadIdx.x;
    const int wave = tid / kWave;
    const int lane = tid % kWave;

    /* ---- sums of squares: one partial per sub-stream plus the embedding's, in one pass. The
     * `flat` norm adds the same partials together. */
    float part[kHcMax];
#pragma unroll
    for (int c = 0; c < kHcMax; ++c) part[c] = 0.0f;
    float pe = 0.0f;
    /* kSsIter iterations' loads issue before the first is summed, so a thread's ten iterations
     * wait out two load latencies instead of ten. Same elements, same order. */
    constexpr int kSsIter = 5;
    long i = tid;
    for (; i + (long)(kSsIter - 1) * kThreads < n; i += (long)kSsIter * kThreads) {
        uint32_t ev[kSsIter], hv[kSsIter][kHcMax];
#pragma unroll
        for (int q = 0; q < kSsIter; ++q) {
            const long iq = i + (long)q * kThreads;
            ev[q] = bfw(ep + iq);
#pragma unroll
            for (int c = 0; c < kHcMax; ++c)
                if (c < hc) hv[q][c] = bfw(hp + (long)c * n + iq);
        }
#pragma unroll
        for (int q = 0; q < kSsIter; ++q) {
            const float evf = bfw_f(ev[q]);
            pe += evf * evf;
#pragma unroll
            for (int c = 0; c < kHcMax; ++c)
                if (c < hc) { const float v = bfw_f(hv[q][c]); part[c] += v * v; }
        }
    }
    for (; i < n; i += kThreads) {
        const float ev = bf2f(ep[i]);
        pe += ev * ev;
        for (int c = 0; c < hc; ++c) {
            const float v = bf2f(hp[(long)c * n + i]);
            part[c] += v * v;
        }
    }
    for (int c = 0; c < hc; ++c) part[c] = wave_sum(part[c]);
    pe = wave_sum(pe);
    if (lane == 0) {
        for (int c = 0; c < hc; ++c) s_part[wave][c] = part[c];
        s_pe[wave] = pe;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int c = 0; c < hc; ++c) {
            float v = 0.0f;
            for (int w = 0; w < kWaves; ++w) v += s_part[w][c];
            s_scale[c] = v;
            tot += v;
        }
        if (flat) {
            const float sc = 1.0f / sqrtf(tot / (float)HN + eps);
            for (int c = 0; c < hc; ++c) s_scale[c] = sc;
        } else {
            for (int c = 0; c < hc; ++c)
                s_scale[c] = 1.0f / sqrtf(s_scale[c] / (float)n + eps);
        }
        float ve = 0.0f;
        for (int w = 0; w < kWaves; ++w) ve += s_pe[w];
        s_rse = 1.0f / sqrtf(ve / (float)n + eps);
    }
    __syncthreads();

    /* Transposed layout when the shape allows (as in hc_read_a): every 256-element chunk inside
     * one stream and every weight row 16-byte aligned. Otherwise the plain layout; both write the
     * same values. */
    constexpr long kPer = kWave * 8;
    const bool swz = (n % kPer == 0) && (((uintptr_t)fch & 15u) == 0u)
                  && (((uintptr_t)fce & 15u) == 0u);

    /* ---- the normed vectors, staged bf16, so one pass over each weight row suffices. */
    {
        const float rse = s_rse;
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements lane + 32t of its chunk,
             * written as one 16-byte store at physical lane * 8 (see wave_dot_swz). */
            const int lane8 = tid & (kWave - 1);
            for (int c = -1; c < hc; ++c) {
                const unsigned short* src = c < 0 ? ep : hp + (long)c * n;
                const float* wv = c < 0 ? we : wh + (long)c * n;
                const float sc  = c < 0 ? rse : s_scale[c];
                unsigned short* dst = c < 0 ? s_ne : s_nh + (long)c * n;
                for (long base = 0; base < n; base += (long)kThreads * 8) {
                    const long q = base + (long)tid * 8;
                    if (q >= n) break;
                    const long ch = q & ~(kPer - 1);
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long li = ch + lane8 + (long)t * kWave;
                        out[t] = bfw_f(bfw(src + li)) * sc * (wv[li] + wadd);
                    }
                    *(uint4*)(dst + q) = f2bf8(out);
                }
            }
        } else {
            for (long i = tid; i < n; i += kThreads)
                s_ne[i] = f2bf(bf2f(ep[i]) * rse * (we[i] + wadd));
            for (int c = 0; c < hc; ++c) {
                const float sc  = s_scale[c];
                const long  base = (long)c * n;
                for (long i = tid; i < n; i += kThreads)
                    s_nh[base + i] = f2bf(bf2f(hp[base + i]) * sc * (wh[base + i] + wadd));
            }
        }
    }
    __syncthreads();

    /* ---- this workgroup's output channels: one weight row read, hc + 1 dots from it. */
    const long i0 = (long)blockIdx.x * kMtpOutTB;
    for (int t = wave; t < kMtpOutTB; t += kWaves) {
        const long i = i0 + t;
        if (i >= n) break;
        float acc[kHcMax];
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) acc[c] = 0.0f;
        float ae = 0.0f;
        if (swz) {
            wave_dot_mtp_swz<kDotU>(s_nh, s_ne, fch + i * n, fce + i * n, n, hc, lane, acc, ae);
        } else {
            wave_dot_hc<kDotU>(s_nh, n, hc, fch + i * n, n, lane, s_stage[wave], acc);
            ae = wave_dot_lds<kDotU>(s_ne, fce + i * n, n, lane, s_stage[wave]);
        }
        ae = wave_sum(ae);
        for (int c = 0; c < hc; ++c) {
            const float v = wave_sum(acc[c]);
            if (lane == 0) xp[(long)c * n + i] = f2bf(v + ae);
        }
    }
}

/* Kernel A's static LDS beside N (reduction planes and staging slots). N's dynamic allocation must
 * fit in the rest of 64 KiB, so the launcher bounds hc * n with this; the kernel asserts it. */
constexpr long kHcReadAStaticLds = (long)(kWaves * kHcMax + kHcMax) * (long)sizeof(float)
                                 + (long)kWaves * kWave * 8 * (long)sizeof(unsigned short);

/* ============================================================== hc_read, kernel A
 *
 * The grouped norm, then `d = silu(W_down @ N / hc)` for this workgroup's `ta` columns. One
 * workgroup also produces the hc inject gains and publishes the per-stream norm scales for kernel
 * B, which reads only its own 128 channels of `h` and so cannot recompute them.
 *
 * LDS holds N as bf16 (HN * 2 bytes, 20 KiB here), so the columns share one pass over `h` and one
 * grouped reduction. It is transposed per 256-element chunk; see wave_dot_swz. */
/* Waves per SIMD: nine for the E4M3 dot, as tuned. Unconstrained, LLVM 24 builds it at 120 VGPRs
 * for twelve waves, 11-20% slower at the 4-7 rows of a speculative decode step. The bf16 form keeps
 * the full range; pinning it would change its code.
 *
 * HCP and PER, when nonzero, are hc and n / kThreads known at compile time (4 and 10 at
 * Flash-Next's shape). Thread t's elements of `h` are then t + e * kThreads for e < HCP * PER, the
 * stream being e / PER, so every one of them and of the norm weight can be loaded before the first
 * is used: one round trip from the cache instead of one per stream for the sums of squares and
 * again for N. Those ten-odd dependent latencies, not bytes, set the kernel's time at decode. The
 * sums and N take the same values in the same order, so the output is bit-identical to the loops
 * below. */
template <bool F8, int HCP = 0, int PER = 0>
__device__ __forceinline__ void hc_read_a_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd, unsigned bx, unsigned by,
                      unsigned xpub) {
    /* 16-byte aligned, for the 16-byte LDS reads of the dots. The dynamic region starts
     * after the kernel's static LDS, which in hc_read_fused_kernel is not a multiple of 16; a
     * misaligned base makes the fused form's A blocks three times slower at four rows. */
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long kPer = kWave * 8;

    const long r  = by;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    /* The inject gains get a block of their own for load balance. With ta = kWaves every wave does
     * one dot over HN; adding the gains to a column-owning block would give its waves a second
     * one, and that slowest block would set the kernel's duration. So the grid is one wider and
     * the last block owns no columns. */
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;
    const unsigned short* __restrict__ down = (const unsigned short*)downv;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. The E4M3 dot reads N in natural order, so only the bf16 form transposes. */
    const bool swz = !F8 && (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);

    /* ---- sums of squares, one stream at a time, straight from `h`. One stream at a time keeps
     * the accumulator a scalar; an array indexed by runtime `hc` would live in scratch.
     *
     * This prologue is latency-bound, not traffic-bound: 20 KiB against the block's 320 KiB of
     * W_down, yet 6.7 of the kernel's 18.7 us at the decode grid, because ten dependent iterations
     * wait on loads with nothing else resident. Issuing kPreSs iterations' loads first turns eight
     * serial latencies into one, bit-identically. Wider loads (these bytes are served from the
     * 64 MB last-level cache, not DRAM), reading `h` once instead of twice, and deeper prefetch
     * were all measured as no gain. */
    if constexpr (HCP > 0) {
        /* The preloaded form (see the kernel's note): N stays the natural-order E4M3 layout. */
        static_assert(F8, "only the E4M3 dot reads N in natural order");
        constexpr int kE = HCP * PER;
        uint32_t hv[kE];
        float    wv[kE];
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long)e * kThreads);
            wv[e] = w[tid + (long)e * kThreads];
        }
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) { const float v = bfw_f(hv[c * PER + p]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tid + (long)e * kThreads] = f2bf(bfw_f(hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else {
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long cb = (long)c * n;
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. Looped per stream rather
     * than computing `j / n`, a 64-bit integer division per element (a software sequence here). */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. A wave covers one chunk, so `ch` is wave-uniform and the
             * `h` and `w` reads stay coalesced. */
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                if (q >= n) break;
                const long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long li = ch + lane + (long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long i = tid;
            for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    }

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)bx * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        float acc;
        if constexpr (F8) {
            /* This wave's next column too, when it has one (hc8_dot_down2). */
            const long k2 = k + kWaves;
            if (k2 < k0 + ta && k2 < lr) {
                float acc2;
                hc8_dot_down2<kDotU>(sN, (const unsigned char*)downv + k * dld,
                                     (const unsigned char*)downv + k2 * dld, HN, lane, acc, acc2);
                acc  = wave_sum(acc);
                acc2 = wave_sum(acc2);
                if (lane == 0) {
                    dout[r * lr + k]  = f2bf(siluf_(acc * inv_hc));
                    dout[r * lr + k2] = f2bf(siluf_(acc2 * inv_hc));
                }
                k = k2;
                continue;
            }
            acc = hc8_dot_down<kDotU>(sN, (const unsigned char*)downv + k * dld, HN, lane);
        } else {
            const unsigned short* wr = down + k * HN;
            acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                      : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        }
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <bool F8, int HCP = 0, int PER = 0>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(F8 ? 9 : 1, F8 ? 9 : 16)))
void hc_read_a_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd) { R4D_IKA_ENTRY();
    hc_read_a_body<F8, HCP, PER>(h, w, downv, dld, injw, dout, inj, scaleout, rows, n, hc, lr, ta,
                                 hrow, irow, eps, wadd, blockIdx.x, blockIdx.y, gridDim.x - 1u);
}

/* ============================================================== hc_read, kernel B1
 *
 * `u = sigmoid(W_up @ d)`, one wave per row of W_up. Separate from the mix for occupancy: the mix
 * owns 128 channels (hc*128 rows of W_up), only twenty workgroups at width 2560 on 64 CUs, while
 * this kernel runs HN/64 = 160 workgroups on the same bytes. `u` costs a 20 KiB-per-row round trip
 * through scratch against 6.55 MiB of weight.
 *
 * RG rows share one block and one pass over the weight. With the row on blockIdx.y, a depth-3 MTP
 * verify (four rows) streams W_up four times; the last-level cache absorbs most of it (1.4x, not
 * 4x), but needlessly. `d` is 320 floats per row, so RG rows fit in LDS and a wave takes RG dots
 * from each weight row it loads (~3% of a multi-row step, same output). RG=1 is the one-row case.
 *
 * At the decode grid this moves 6.55 MB in 14.9 us (440 GB/s; the part reads 621 cold). Measured
 * slower: four rows in flight per wave (+16%); kUpRows 16 or 128; staging the 64-element tail as
 * one wide load (+4.6%; both narrow loads hit one 128-byte line); eight consecutive rows per wave
 * instead of strided (+9.9%; strided rows make a block's eight waves read one contiguous burst);
 * and register-staging the tail (+13.1%; the compiler hoists the wait in front of the chunk load).
 * A block-cooperative stage of the span would take 40 KiB of LDS (1 block per CU instead of 7).
 *
 * Bit-identical to wave_dot_lds: only the loop nest changes (rows move innermost), and `acc[]` is
 * indexed by an unrolled constant so it stays in registers; a runtime `rows` bound would put it in
 * scratch. */

/* RG rows of the LDS vector against one contiguous bf16 weight row, read once. `sv_ld` is the row
 * pitch of `sv`. */
template <int RG>
__device__ __forceinline__ void wave_dot_lds_rows(const float* __restrict__ sv, long sv_ld,
                                                  const unsigned short* __restrict__ wr, long HN,
                                                  int lane, unsigned short* stage,
                                                  float* __restrict__ acc) {
    constexpr long kPer = kWave * 8;
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + j + jj) * wv;
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) {
        const float wv = bf2f(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + i) * wv;
    }
}

template <int RG, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_up_kernel(const void* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
                  unsigned short* __restrict__ ubuf, long rows, long hn, long lr) { R4D_IKA_ENTRY();
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    const long r0 = (long)blockIdx.y * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;

    /* A dead row of the tail group is zero-filled, so its dot is defined; its store is dropped. */
    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    const long j0 = (long)blockIdx.x * kUpRows;
    /* The E4M3 form takes a row four threads at a time, a quarter (one scale group) each, so 256
     * threads cover the block's 64 rows in one pass. */
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
        const int  tr = tid >> 2, q4 = tid & 3;
        const long j  = j0 + tr;
        float acc[RG];
        hc8_dot_up<RG>(sd, lr, (const unsigned char*)upv + (j < hn ? j : hn - 1) * uld, q4, acc);
#pragma unroll
        for (int r = 0; r < RG; ++r)
            if (q4 == 0 && j < hn && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(acc[r]));
        return;
    }
    for (long t = wave; t < kUpRows; t += kWaves) {
        const long j = j0 + t;
        if (j >= hn) break;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            /* Narrowed as in the reference, where the sigmoid output is bf16 before the multiply. */
            if (lane == 0 && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(a));
        }
    }
}

/* Rotated fp8 codes of one 128-channel group, for a consumer whose weight carries a 128-wide
 * Hadamard (the w4a8h expert plane). A wave holds the group four consecutive values per lane (the
 * r4d_fwht_wave<128> layout), loaded by the caller from the stored bf16, and quantises exactly as
 * the rotated quant_act_fp8 kernel does (transform, absmax, scale, clamp, packing), so no separate
 * launch over `x` is needed. */
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    *(unsigned*)(qg + lane * 4) = (unsigned)pk;
}

/* The fused form's wait (hc_read_fused_kernel, below): its B blocks hold here until every A
 * block has published `d` and the scales. */
/* Tickets, A blocks done, B blocks past the wait; then decode form G's tile counters. */
constexpr unsigned kHcGTilesMax = 192;   /* tiles x row groups */
/* qfn-on-ds lever HRF (Qwen loop round 44): behind the tile counters, hc_read_hrf's own -- [0] tickets, [1] blocks finished, [2 + g]
 * row group g's kernel A' blocks done (g < kHcHrfGroups); the last block to finish clears them for the next launch on the stream. */
constexpr unsigned kHcHrfGroups = 14;
constexpr unsigned kHcHrfCtr = 2 + kHcHrfGroups;
constexpr unsigned kHcSyncCtr = 3 + kHcGTilesMax + kHcHrfCtr;

__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        const unsigned long t0 = wall_clock64();
        /* Relaxed while polling, acquired once after: an acquire load also invalidates the
         * vector caches, and a poll of them would keep emptying them under the A blocks. */
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            /* 0.5 s at the 100 MHz wall clock. A blocks that never finish are a counter fault:
             * trap rather than read a stale `d`, as the all-reduce handshakes do. */
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u
            == nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    /* Every wave, not only thread 0's: a workgroup's waves can sit on both CUs of a WGP, each
     * with its own vector cache, and `d` must be read past it. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/* ============================================================== hc_read, kernels B and B2 as one
 *
 * hc_up tiles the flattened index, so a channel's hc terms land in different workgroups and `u`
 * round-trips through `ubuf` into hc_mix, a dependent launch that costs more than either kernel's
 * work at one row.
 *
 * This workgroup instead owns 64 / hc channels in all hc sub-streams (the same 64 rows of W_up and
 * grid, as hc runs of 64 / hc rows), so `u` stays in LDS. An arrival counter replaces the whole
 * 128-channel scale group, as in hc_up_mix_tiled: the last workgroup covering a group of a row
 * group quantises it from the bf16 `x` the others wrote.
 *
 * Bit-identical to the pair: the same per-row dots and narrowing as hc_up, the mean over c
 * ascending as in hc_mix, and codes from the same bf16 values and amax. */
/* RPT > 1 (E4M3 only) gives the workgroup RPT * 64 rows of W_up, RPT a thread with one
 * quarter each (hc8_up_dot_rows), and 1 / RPT the grid (kUpRpt). WAIT is the fused form's
 * (hc_read_fused_kernel): `d` and kernel A's scales are read only after hc_role_wait. */
template <int RG, bool F8, bool I8 = false, int RPT = 1, bool WAIT = false, bool PREW = false>
__device__ __forceinline__ void hc_up_mix_body(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd, unsigned bx, unsigned by,
                      unsigned int* __restrict__ sync = nullptr, unsigned na = 0, unsigned nb_all = 0) {
    static_assert(RPT == 1 || F8, "several rows a thread is the E4M3 form's");
    constexpr int kBR = kUpRows * RPT;              /* rows of W_up this workgroup owns */
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    __shared__ unsigned short s_u[RG * kBR];
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    const long r0 = (long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kBR / hc;                      /* channels this workgroup owns */
    const long i0  = (long)bx * ipb;

    /* Every load this kernel makes before its first barrier, issued together: at decode the
     * kernel is a chain of dependent latencies, not a stream of bytes. `d` goes first, all of a
     * thread's share at once (lr is at most two thread strides here), since loads return in order
     * and `d` is what the barrier waits on; then this thread's quarter row of W_up, which does not
     * depend on `d`; then, when one mix item a thread covers the block's (RG * ipb <= the thread
     * count, always at hc 4), the hc values N of its channel from `h`, the norm gain and kernel
     * A's scales. Only the issue order moves; the arithmetic sees the same values in the same
     * order, so the result is bit-identical. */
    constexpr int kDStage = 2;
    const bool dpre = lr <= (long)kDStage * kThreads;
    unsigned short dv[RG][kDStage];                 /* bf16 bits; the E4M3 dot keeps them as is */
    /* PREW (the chained form): the constant W_up quarters first, then the chain wait,
     * then everything the predecessor wrote. */
    if (!PREW && dpre && !WAIT) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                dv[r][s] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
            }
        }
    }
    const int  t = tid >> 2, q4 = tid & 3;
    Hc8UpQuarter wq[RPT];
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
#pragma unroll
        for (int m = 0; m < RPT; ++m) {
            const int  tt = t + kUpRows * m;
            const long j = (long)(tt / ipb) * n + i0 + tt % ipb;
            hc8_up_load((const unsigned char*)upv + j * uld, lr, q4, wq[m]);
        }
    }
    const bool one = RG * ipb <= kThreads;
    /* PF: the chained E4M3 form issues everything the predecessor wrote in one batch. */
    constexpr bool PF = PREW && F8;
    float NpreP[kHcMax];
    uint4 dq[2];
    if constexpr (PF) {
        const bool item = one && tid < RG * ipb;
        const int  rl = item ? tid / ipb : 0, ii = tid - rl * ipb;
        const long rP = r0 + rl < rows ? r0 + rl : rows - 1;
        float wvP[kHcMax];
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) wvP[c] = (item && c < hc) ? w[(long)c * n + i0 + ii] : 0.0f;
        r4d_chain_wait();
        const long live = rows - r0 < RG ? rows - r0 : RG;
        const int  nq8 = (int)(live * lr / 8);
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int i = tid + s2 * kThreads;
            dq[s2] = i < nq8 ? ((const uint4*)(dbuf + r0 * lr))[i] : make_uint4(0u, 0u, 0u, 0u);
        }
        float hvP[kHcMax], scP[kHcMax];
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            hvP[c] = (item && c < hc) ? bf2f(h[rP * hrow + (long)c * n + i0 + ii]) : 0.0f;
            scP[c] = (item && c < hc) ? scalein[rP * kHcMax + c] : 0.0f;
        }
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) NpreP[c] = nbf(hvP[c] * scP[c] * (wvP[c] + wadd));
    } else if constexpr (PREW) {
        r4d_chain_wait();
        if (dpre) {
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const bool live = r0 + r < rows;
#pragma unroll
                for (int s2 = 0; s2 < kDStage; ++s2) {
                    const long k = tid + (long)s2 * kThreads;
                    dv[r][s2] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                }
            }
        }
    }
    float Npre[kHcMax];
    if constexpr (WAIT) {
        /* The fused form (hc_read_fused_kernel): `h` and the gain here, kernel A's half after it. */
        float hv[kHcMax], wv[kHcMax];
        const int  rl = one && tid < RG * ipb ? tid / ipb : 0, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long j = (long)c * n + i0 + ii;
                hv[c] = bf2f(h[r * hrow + j]);
                wv[c] = w[j];
            }
        }
        hc_role_wait(sync, na, nb_all);
        if (dpre) {
#pragma unroll
            for (int rr = 0; rr < RG; ++rr) {
                const bool live = r0 + rr < rows;
#pragma unroll
                for (int s2 = 0; s2 < kDStage; ++s2) {
                    const long k = tid + (long)s2 * kThreads;
                    dv[rr][s2] = (live && k < lr) ? dbuf[(r0 + rr) * lr + k] : (unsigned short)0;
                }
            }
        }
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                Npre[c] = nbf(hv[c] * scalein[r * kHcMax + c] * (wv[c] + wadd));
            }
        }
    } else if constexpr (PF) {
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) Npre[c] = NpreP[c];
    } else if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long j = (long)c * n + i;
            Npre[c] = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
        }
    }

    /* `d` as bf16 for the E4M3 dot (hc8_up_dot_rows), as floats for the bf16 one; as floats for the
     * chained E4M3 form (PF). */
    unsigned short* const sdh = (unsigned short*)sd;
    if constexpr (PF) {
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int i = tid + s2 * kThreads;
            if (i < RG * (int)lr / 8) {
                float f[8];
                bf8_f(dq[s2], f);
                float4* dst = (float4*)(sd + (long)i * 8);
                dst[0] = make_float4(f[0], f[1], f[2], f[3]);
                dst[1] = make_float4(f[4], f[5], f[6], f[7]);
            }
        }
    } else if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                if (k >= lr) continue;
                if constexpr (F8) sdh[(long)r * lr + k] = dv[r][s];
                else              sd[(long)r * lr + k] = bf2f(dv[r][s]);
            }
    } else {
        /* Row by row rather than `k / lr`, a 64-bit division per element. */
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr; k += kThreads) {
                const unsigned short v = live ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                if constexpr (F8) sdh[(long)r * lr + k] = v;
                else              sd[(long)r * lr + k] = bf2f(v);
            }
        }
    }
    __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. The
     * E4M3 form takes each row four threads at a time, as in hc_up_kernel. */
    if constexpr (F8) {
        float acc[RPT][RG];
        if constexpr (PF) hc8_up_dot_rows_f<RG, RPT>(sd, lr, wq, q4, acc);
        else              hc8_up_dot_rows<RG, RPT>(sdh, lr, wq, q4, acc);
#pragma unroll
        for (int m = 0; m < RPT; ++m)
#pragma unroll
            for (int r = 0; r < RG; ++r)
                if (q4 == 0) s_u[r * kBR + t + kUpRows * m] = f2bf(sigmoidf_(acc[m][r]));
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kBR + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    if (one) {
        if (tid < RG * ipb) {
            const int  rl = tid / ipb, ii = tid - rl * ipb;
            const long r  = r0 + rl;
            if (r < rows) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Npre[c];
                }
                acc *= inv_hc;
                x[r * xrow + i0 + ii] = f2bf(acc);
            }
        }
    } else
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long j = (long)c * n + i;
            const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if (!q || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    /* The reset goes after this block's codes (wave 0 always quantises a row), so the
     * acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &ctr[slot], tid == 0 };

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    /* A lane's four channels, read once for the amax, the codes and the rotation; separate reads
     * would each be a dependent round trip at the end of the step's chain. The amax is over the
     * same 128 values and max is exact, so the result is bit-identical. */
    static_assert(kUpTB == 4 * kWave, "a lane holds four channels of the group");
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) qs[r * srow + base / kUpTB] = sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;
    if (rq) hc_rot_group(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
}

template <int RG, bool F8, bool I8 = false, int RPT = 1>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_kernel(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    hc_up_mix_body<RG, F8, I8, RPT>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, blockIdx.x, blockIdx.y);
}

/* Its chained form (r4d_chain.h): the body waits itself, after the W_up loads (PREW). */
template <int RG, bool F8, bool I8 = false, int RPT = 1>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_up_mix(const void* __restrict__ upv, long uld,
                        const unsigned short* __restrict__ dbuf,
                        const unsigned short* __restrict__ h, const float* __restrict__ w,
                        const float* __restrict__ scalein,
                        unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                        float* __restrict__ qs, unsigned char* __restrict__ rq,
                        float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                        long rows, long n, int hc, long lr, long hrow, long xrow,
                        long qrow, long srow, long rqrow, long rsrow, float wadd) {
    hc_up_mix_body<RG, F8, I8, RPT, false, true>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, blockIdx.x, blockIdx.y);
    r4d_chain_done();
}

/* ============================================================== hc_read, decode form G (A')
 *
 * Kernel A for one to eight decode rows at Flash-Next's shape as
 * (16-column tile, sub-stream c) blocks plus one inject tile: the grouped norm of stream c needs
 * only h[r, c, :], so a block holds every row of the step and reads its W_down slice once. The
 * slice and the norm gain are constant and load before the chain wait; everything after it is one
 * round trip for h, the norm (hc_read_a_body's arithmetic: same scales, same N), bf16 WMMA dots
 * and a deterministic finisher: the last of a tile's hc blocks sums their partials in ascending c.
 *
 * WMMA operand order (r4d_gdn_wmma.h): lane half hh of a 32-wide K chunk takes 16 contiguous
 * elements, the first eight in one step and the last eight in the next, for N and for W alike, so
 * both operands map every K slot to the same element and each chunk's 32 products are summed. A
 * chunk lies in one 128-wide scale group; a wave's 320-wide slice spans at most three, and the
 * accumulator is scaled and folded into P at each group change. */
constexpr long kHcGN      = 2560;                   /* n: the form's only width */
constexpr int  kHcGTile   = 16;                     /* W_down columns a block owns */
constexpr int  kHcGSlice  = (int)kHcGN / kWaves;    /* 320: K a wave covers in its stream */
constexpr int  kHcGChunks = kHcGSlice / 32;         /* 10 */
constexpr int  kHcGPer    = (int)kHcGN / kThreads;  /* 10 values of h a thread a row */
constexpr int  kHcXRing   = 6;                      /* lever HCX: W_down chunks in flight a wave (5 ahead) */

__device__ __forceinline__ v8bf hcg_e4m3_v8bf(uint32_t lo, uint32_t hi) {
    float f[8];
    e4m3x8(lo, hi, f);
    union { unsigned u[4]; v8bf v; } r;
#pragma unroll
    for (int i = 0; i < 4; ++i)       /* exact: an E4M3 value has three mantissa bits */
        r.u[i] = __builtin_amdgcn_perm(__float_as_uint(f[2 * i + 1]), __float_as_uint(f[2 * i]),
                                       0x07060302u);
    return r.v;
}
__device__ __forceinline__ v8bf hcg_v8bf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    union { uint4 u; v8bf v; } r;
    r.u = make_uint4(a, b, c, d);
    return r.v;
}

template <int RG, bool CH>
__device__ __forceinline__ void hc_read_g_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [RG][kHcGN] */
    __shared__ float s_red[kWaves][16][16];
    __shared__ float s_part[kWaves][RG];
    __shared__ float s_scale[RG];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * kHcGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    const bool itile = t == ntd;
    /* This block's row group: rows r0 .. r0 + rr - 1 of the step (RG a group, the last may be short). */
    const long r0 = (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    part += (long)blockIdx.y * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (long)blockIdx.y * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * kHcGN + (long)wave * kHcGSlice;   /* the wave's first K */
    const long kl = kslice + 16 * hh;                                /* the lane half's */

    /* ---- constant operands, before the chain wait */
    uint4 wc[kHcGChunks];
    float wsc[3] = { 0.0f, 0.0f, 0.0f };
    const long g0 = kslice / r4d_hc8::kDownGroup;
    if (!itile) {
        long k = (long)t * kHcGTile + col;
        if (k >= lr) k = lr - 1;
        const unsigned char* row = downv + k * dld;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) wc[j] = *(const uint4*)(row + kl + 32 * j);
        const float* sr = (const float*)(row + HN);
#pragma unroll
        for (int i = 0; i < 3; ++i) wsc[i] = sr[g0 + i < NG ? g0 + i : NG - 1];
    } else {
        /* The inject rows are bf16: the slice's first half (five chunks, two loads each) now. */
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int j = 0; j < kHcGChunks / 2; ++j) {
            wc[2 * j]     = *(const uint4*)(row + kl + 32 * j);
            wc[2 * j + 1] = *(const uint4*)(row + kl + 32 * j + 8);
        }
    }
    float wv[kHcGPer];
#pragma unroll
    for (int p = 0; p < kHcGPer; ++p) wv[p] = w[(long)c * kHcGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm of stream c for every row, as hc_read_a_body's preloaded form */
    uint32_t hv[RG][kHcGPer];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p)
            hv[r][p] = bfw(h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * kHcGN + tid + (long)p * kThreads);
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[r][p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    __syncthreads();
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)kHcGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float sc = s_scale[r];
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p)
            sN[(long)r * kHcGN + tid + (long)p * kThreads] = f2bf(bfw_f(hv[r][p]) * sc * (wv[p] + wadd));
    }
    __syncthreads();

    /* ---- the dots: rows of N as A (rows past RG repeat the last; their D rows are dropped) */
    const unsigned short* nr = sN + (long)(col < rr ? col : rr - 1) * kHcGN + (kl - (long)c * kHcGN);
    float P[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) P[e] = 0.0f;
    v8f D = {};
    if (!itile) {
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) {
            const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
            if (g != gi) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { P[e] = fmaf(D[e], wsc[gi], P[e]); D[e] = 0.0f; }
                gi = g;
            }
            const uint4 a0 = *(const uint4*)(nr + 32 * j);
            const uint4 a1 = *(const uint4*)(nr + 32 * j + 8);
            D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w), hcg_e4m3_v8bf(wc[j].x, wc[j].y), D);
            D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w), hcg_e4m3_v8bf(wc[j].z, wc[j].w), D);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = fmaf(D[e], wsc[gi], P[e]);
    } else {
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1) {
#pragma unroll
                for (int j = 0; j < kHcGChunks / 2; ++j) {
                    const long o = kl + 32 * (j + half * (kHcGChunks / 2));
                    wc[2 * j]     = *(const uint4*)(row + o);
                    wc[2 * j + 1] = *(const uint4*)(row + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kHcGChunks / 2; ++j) {
                const int jj = j + half * (kHcGChunks / 2);
                const uint4 a0 = *(const uint4*)(nr + 32 * jj);
                const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
                D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                        hcg_v8bf(wc[2 * j].x, wc[2 * j].y, wc[2 * j].z, wc[2 * j].w), D);
                D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                        hcg_v8bf(wc[2 * j + 1].x, wc[2 * j + 1].y, wc[2 * j + 1].z, wc[2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = D[e];
    }

    /* ---- the waves' partials, summed in ascending wave order; this block's into scratch */
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = P[e];
    __syncthreads();
    const long pstride = (long)RG * kHcGTile;                 /* one stream's partials of a tile */
    float* const pt = part + (long)t * hc * pstride;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + r * kHcGTile + n] = v;
    }

    /* ---- the tile's last block finishes: c ascending, then silu or the doubled sigmoid */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    __syncthreads();
    if (!s_last) return;
    /* Every wave: a workgroup's waves may sit on both CUs of a WGP, each with its own cache. The
     * reset goes after the payload, so this acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        const float* pp = pt + r * kHcGTile + n;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        const float inv_hc = 1.0f / (float)hc;
        if (r >= rr) {
        } else if (!itile) {
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        } else if (n < hc && inj) {
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* ============================================================== hc_read, decode form S (A' for 9..16 rows)
 *
 * As form G's kernel A', but the norm's scale is applied after the dot:
 * the A operand bf16(h * (w + wadd)) is formed from h in global memory per WMMA fragment, so nothing of N sits in
 * LDS and one block takes every row of the step (MT m-tiles). A lane's squares of h ride along; the block sums
 * them per row in a fixed order (a whole stream a block: every tile gets the same scale). P = sum over the
 * stream's groups of D_g * w_scale_g is multiplied by s[r, c] after the waves' fixed-order sum. */
template <int MT, bool CH>
__device__ __forceinline__ void hc_read_s_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    constexpr int RM = 16 * MT;                      /* rows the m-tiles hold */
    __shared__ float s_red[kWaves][16][RM];
    __shared__ __attribute__((aligned(16))) float s_w[kHcGN];   /* this stream's w + wadd */
    __shared__ float s_ss[kWaves][RM];
    __shared__ float s_sc[RM];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * kHcGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    const bool itile = t == ntd;
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * kHcGN + (long)wave * kHcGSlice;
    const long kl = kslice + 16 * hh;
    /* This block's row group (RM rows a group; the last may be short). */
    {
        const long r0 = (long)blockIdx.y * RM;
        h += r0 * hrow;
        dout += r0 * lr;
        if (inj) inj += r0 * irow;
        if (scaleout) scaleout += r0 * kHcMax;
        part += (long)blockIdx.y * (ntd + 1) * hc * RM * kHcGTile;
        tctr += (long)blockIdx.y * (ntd + 1);
        rows = rows - r0 < RM ? rows - r0 : RM;
    }

    /* ---- constant operands, before the chain wait (form G's) */
    uint4 wc[kHcGChunks];
    float wsc[3] = { 0.0f, 0.0f, 0.0f };
    const long g0 = kslice / r4d_hc8::kDownGroup;
    if (!itile) {
        long k = (long)t * kHcGTile + col;
        if (k >= lr) k = lr - 1;
        const unsigned char* row = downv + k * dld;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) wc[j] = *(const uint4*)(row + kl + 32 * j);
        const float* sr = (const float*)(row + HN);
#pragma unroll
        for (int i = 0; i < 3; ++i) wsc[i] = sr[g0 + i < NG ? g0 + i : NG - 1];
    } else {
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int j = 0; j < kHcGChunks / 2; ++j) {
            wc[2 * j]     = *(const uint4*)(row + kl + 32 * j);
            wc[2 * j + 1] = *(const uint4*)(row + kl + 32 * j + 8);
        }
    }
#pragma unroll
    for (int p = 0; p < kHcGPer; ++p) {
        const long i = tid + (long)p * kThreads;
        s_w[i] = w[(long)c * kHcGN + i] + wadd;
    }
    if constexpr (CH) r4d_chain_wait();
    __syncthreads();

    /* ---- the dots, A = bf16(h * (w + wadd)) per fragment, squares alongside */
    const float* wl = s_w + (kl - (long)c * kHcGN);
    const unsigned short* irow_w = injw + (long)(col < hc ? col : hc - 1) * HN;
    float ss[MT];
    float P[MT][8];
#pragma unroll 1
    for (int mt = 0; mt < MT; ++mt) {
        const long r = 16 * mt + col;
        const unsigned short* hrp = h + (r < rows ? r : rows - 1) * hrow + kl;
        if (itile && mt > 0) {
#pragma unroll
            for (int jj = 0; jj < kHcGChunks / 2; ++jj) {
                wc[2 * jj]     = *(const uint4*)(irow_w + kl + 32 * jj);
                wc[2 * jj + 1] = *(const uint4*)(irow_w + kl + 32 * jj + 8);
            }
        }
        float ssm = 0.0f, Pm[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) Pm[e] = 0.0f;
        v8f D = {};
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) {
            if (!itile) {
                const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
                if (g != gi) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { Pm[e] = fmaf(D[e], wsc[gi], Pm[e]); D[e] = 0.0f; }
                    gi = g;
                }
            } else if (j == kHcGChunks / 2) {
#pragma unroll
                for (int jj = 0; jj < kHcGChunks / 2; ++jj) {
                    const long o = kl + 32 * (jj + kHcGChunks / 2);
                    wc[2 * jj]     = *(const uint4*)(irow_w + o);
                    wc[2 * jj + 1] = *(const uint4*)(irow_w + o + 8);
                }
            }
            v8bf bA, bB;
            if (!itile) {
                bA = hcg_e4m3_v8bf(wc[j].x, wc[j].y);
                bB = hcg_e4m3_v8bf(wc[j].z, wc[j].w);
            } else {
                const int q = 2 * (j % (kHcGChunks / 2));
                bA = hcg_v8bf(wc[q].x, wc[q].y, wc[q].z, wc[q].w);
                bB = hcg_v8bf(wc[q + 1].x, wc[q + 1].y, wc[q + 1].z, wc[q + 1].w);
            }
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint4 hv4 = *(const uint4*)(hrp + 32 * j + 8 * hf);
                const float4 wa = *(const float4*)(wl + 32 * j + 8 * hf), wb = *(const float4*)(wl + 32 * j + 8 * hf + 4);
                const float wf[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
                float v[8];
                bf8_f(hv4, v);
                float av[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { ssm = fmaf(v[e], v[e], ssm); av[e] = v[e] * wf[e]; }
                const uint4 pa = f2bf8(av);
                D = mma(hcg_v8bf(pa.x, pa.y, pa.z, pa.w), hf ? bB : bA, D);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) Pm[e] = itile ? D[e] : fmaf(D[e], wsc[gi], Pm[e]);
        /* MT is 1 or 2: select into the per-m-tile arrays without a dynamic register index */
#pragma unroll
        for (int q = 0; q < MT; ++q)
            if (q == mt) {
                ss[q] = ssm;
#pragma unroll
                for (int e = 0; e < 8; ++e) P[q][e] = Pm[e];
            }
    }

    /* ---- the stream's scale for every row: lanes l and l + 16 hold the same row's two halves */
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const float v = ss[mt] + __shfl_xor(ss[mt], 16);
        if (hh == 0) s_ss[wave][16 * mt + col] = v;
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][col][16 * mt + 8 * hh + e] = P[mt][e];
    }
    __syncthreads();
    if (tid < RM) {
        float q = 0.0f;
        for (int k = 0; k < kWaves; ++k) q += s_ss[k][tid];
        s_sc[tid] = __frsqrt_rn(q / (float)kHcGN + eps);
        if (t == 0 && scaleout && tid < rows) scaleout[(long)tid * kHcMax + c] = s_sc[tid];
    }
    __syncthreads();
    const long pstride = (long)rows * kHcGTile;
    float* const pt = part + (long)t * hc * pstride;
    for (int i = tid; i < rows * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + i] = v * s_sc[r];
    }

    /* ---- the tile's last block finishes, as form G's */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    __syncthreads();
    if (!s_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    const float inv_hc = 1.0f / (float)hc;
    for (int i = tid; i < rows * kHcGTile; i += kThreads) {
        const int r = i / kHcGTile, n = i % kHcGTile;
        const float* pp = pt + i;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        if (!itile) {
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        } else if (n < hc && inj) {
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* ============================================================== hc_read, kernel B3 (forms G and S)
 * Kernel B for forms G and S at lr 320: the up product as WMMA over d with W_up's exact quarter
 * scales, then the mix in each lane. Block b: channels 32b .. 32b + 31 of all streams; wave w:
 * channels 32b + 4w .. + 3 (16 W_up rows). RG: the step's rows (1..16). W_up and its scales load
 * before the chain wait. */
constexpr int kHcBCh = 32;                         /* channels a block */

/* qfn-on-ds Q17 (Qwen loop round 4, 21.11.2026; bench only): the per-block phase timeline of the bi_dec decode read's
 * kernels -- A' (G16 / G16p, region 0) and B3 at 16 rows a group (region 1). r4d_hc_tl(1) makes the launcher take the TL
 * copies: the same bodies (TL = true) with thread 0 storing wall_clock64 (100 MHz) right after each block-wide barrier
 * into the bench's buffer [region][block][k] (g_hc_tlp, allocated by r4d_hc_tl(1); 8 bytes of module memory otherwise), and
 * in word 7 HW_ID1 << 32 | flags << 24 | blockIdx.y << 12 | blockIdx.x. The stamps write only that buffer: every output byte
 * is the plain kernel's. TL = false (every engine launch) adds no instruction. */
constexpr int kHcTlMax = 2048;                     /* blocks a region */
constexpr int kHcTlW   = 8;                        /* words a block */
__device__ unsigned long long* g_hc_tlp;
template <bool TL>
__device__ __forceinline__ void hc_tl_put(int region, int k) {
    if constexpr (TL) {
        unsigned long long* const tb = g_hc_tlp;
        if (threadIdx.x != 0 || !tb) return;
        const unsigned b = blockIdx.y * gridDim.x + blockIdx.x;
        if (b < (unsigned)kHcTlMax)
            tb[((unsigned long long)region * kHcTlMax + b) * kHcTlW + k] = (unsigned long long)wall_clock64();
    }
}
template <bool TL>
__device__ __forceinline__ void hc_tl_end(int region, unsigned flags) {
    if constexpr (TL) {
        unsigned long long* const tb = g_hc_tlp;
        if (threadIdx.x != 0 || !tb) return;
        const unsigned b = blockIdx.y * gridDim.x + blockIdx.x;
        if (b >= (unsigned)kHcTlMax) return;
        const unsigned long long t = (unsigned long long)wall_clock64();
        const unsigned hw = (unsigned)__builtin_amdgcn_s_getreg((31 << 11) | 23);   /* HW_ID1 */
        unsigned long long* const r = tb + ((unsigned long long)region * kHcTlMax + b) * kHcTlW;
        r[5] = t;
        r[7] = ((unsigned long long)hw << 32) | ((unsigned long long)(flags & 0xffu) << 24)
               | ((unsigned long long)(blockIdx.y & 0xfffu) << 12) | (unsigned long long)(blockIdx.x & 0xfffu);
    }
}

/* qfn-on-ds lever B3D below 32 rows (Qwen loop round 40, QUEUE Q75): PD = bf16 elements of padding after each d row in LDS (0 = today),
 * hc_up_wx_body's PD note word for word: lane (col, hh) reads row min(col, rows - 1) of a 640 B pitch = 32 mod 64 banks -> up to 4-way
 * conflicts on every d fragment read; PD 8 = 36 mod 64. Only the LDS layout moves: the same bytes. */
template <int RG, bool CH, bool I8, bool TL = false, int PD = 0>
__device__ __forceinline__ void hc_up_w_body(
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd) {
    constexpr int hc = 4;
    constexpr int kLr = 320, kQ = kLr / 4, kStepsQ = kQ / 16;              /* 80 codes, 5 steps a quarter */
    __shared__ __attribute__((aligned(16))) unsigned short sd[RG * (kLr + PD)];  /* d [RG][lr (+ PD)] */
    __shared__ float s_usc[kWaves][16][4];
    __shared__ unsigned s_arrived;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    hc_tl_put<TL>(1, 0);
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kHcBCh;
    const long iw = i0 + 4 * wave;
    /* fn4 BI (hc_read's bi_dec): row group blockIdx.y of RG rows (the last may be short) -- a launch of one group is
     * today's (r0 0, every row of the step). A row's bytes do not depend on its group: its d row is one WMMA column. */
    const long r0 = (long)blockIdx.y * RG;
    rows = rows - r0 < RG ? rows - r0 : RG;
    dbuf += r0 * kLr;
    h += r0 * hrow;
    scalein += r0 * kHcMax;
    x += r0 * xrow;
    if (q) { q += r0 * qrow; qs += r0 * srow; }
    if (rq) { rq += r0 * rqrow; rqs += r0 * rsrow; }

    /* ---- constant operands before the chain wait: this lane's W_up row (m = col), its half of every quarter */
    const unsigned char* wr = upv + ((long)(col & 3) * n + iw + (col >> 2)) * uld;
    uint2 wc[4][kStepsQ];
#pragma unroll
    for (int qq = 0; qq < 4; ++qq)
#pragma unroll
        for (int st = 0; st < kStepsQ; ++st) wc[qq][st] = *(const uint2*)(wr + qq * kQ + 40 * hh + 8 * st);
    if (hh == 0) {
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) s_usc[wave][col][qq] = ((const float*)(wr + kLr))[qq];
    }
    float wv[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < hc; ++c) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
    if constexpr (CH) r4d_chain_wait();

    /* ---- one batch: d (uint4, contiguous rows), the mix items' h and scales */
    constexpr int kD8 = RG * kLr / 8;
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < kD8 && k < (int)rows * (kLr / 8) ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
    const int rr = col < (int)rows ? col : (int)rows - 1;
    float sc[4];
    uint32_t hv2[4];
#pragma unroll
    for (int c = 0; c < hc; ++c) {
        sc[c] = scalein[(long)rr * kHcMax + c];
        hv2[c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
    }
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if constexpr (PD == 0) { if (k < kD8) ((uint4*)sd)[k] = dq[i]; }
        else { if (k < kD8) *(uint4*)(sd + (long)(k / (kLr / 8)) * (kLr + PD) + 8 * (k % (kLr / 8))) = dq[i]; }   /* lever B3D (Q75) */
    }
    float Npre[2][4];
#pragma unroll
    for (int c = 0; c < hc; ++c)
#pragma unroll
        for (int a = 0; a < 2; ++a)
            Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);
    __syncthreads();
    hc_tl_put<TL>(1, 1);

    /* ---- the up product: per quarter five WMMA steps, folded with the quarter's scale */
    float U[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) U[e] = 0.0f;
    const unsigned short* dr = sd + (long)rr * (kLr + PD) + 40 * hh;
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
        v8f D = {};
#pragma unroll
        for (int st = 0; st < kStepsQ; ++st) {
            const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
            D = mma(hcg_e4m3_v8bf(wc[qq][st].x, wc[qq][st].y), hcg_v8bf(b.x, b.y, b.z, b.w), D);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) U[e] = fmaf(D[e], s_usc[wave][8 * hh + e][qq], U[e]);
    }
    hc_tl_put<TL>(1, 4);   /* Q17 timeline: wave 0's up product done (word 4, B3 only) */

    /* ---- sigmoid, narrowed; the mix in the lane (D row 8hh + e = channel 2hh + e/4, stream e%4) */
    const float inv_hc = 1.0f / (float)hc;
    if (col < RG && col < rows) {
        float acc[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            acc[a] = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) acc[a] += nbf(sigmoidf_(U[4 * a + c])) * Npre[a][c];
            acc[a] *= inv_hc;
        }
        *(uint32_t*)(x + (long)col * xrow + iw + 2 * hh) = f2bf2(acc[0], acc[1]);
    }
    if (!q || !ctr) { hc_tl_end<TL>(1, 2u); return; }

    /* ---- the 128-channel group's last block quantises it */
    const int nb = kUpTB / kHcBCh;
    __threadfence();
    __syncthreads();
    hc_tl_put<TL>(1, 2);
    const unsigned slot = (unsigned)(i0 / kUpTB + (long)blockIdx.y * (n / kUpTB));
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    hc_tl_put<TL>(1, 3);
    if (s_arrived + 1u != (unsigned)nb) { hc_tl_end<TL>(1, 0u); return; }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const long base = (i0 / kUpTB) * kUpTB;
    for (int r = wave; r < RG && r < rows; r += kWaves) {
        const unsigned short* const xr = x + (long)r * xrow + base;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / scq;
        if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + (long)r * qrow + base + lane * 4) = (unsigned)pk;
        if (rq) hc_rot_group(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
    if (tid == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    hc_tl_end<TL>(1, 1u);
}

#define R4D_HCW_PARAMS                                                                            \
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,       \
    const unsigned short* __restrict__ h, const float* __restrict__ w,                            \
    const float* __restrict__ scalein, unsigned short* __restrict__ x, unsigned char* __restrict__ q, \
    float* __restrict__ qs, unsigned char* __restrict__ rq, float* __restrict__ rqs,              \
    unsigned int* __restrict__ ctr, long rows, long n, long lr, long hrow, long xrow, long qrow,  \
    long srow, long rqrow, long rsrow, float wadd
#define R4D_HCW_ARGS upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, lr, hrow, xrow, \
    qrow, srow, rqrow, rsrow, wadd
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_w_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_w_body<RG, false, I8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_up_w(R4D_HCW_PARAMS) {
    hc_up_w_body<RG, true, I8>(R4D_HCW_ARGS);
    r4d_chain_done();
}
/* qfn-on-ds Q17 (bench only, r4d_hc_tl): B3 with the phase timeline, region 1. The TL copies keep the plain kernels' VGPR
 * count, so the same number of blocks is resident a WGP: B3 capped at the plain kernel's 118 VGPRs (the stamps alone took
 * it to 127) and held there by a clobber of v117, A' G16p / G16 raised to the plain 194 / 130 by a clobber of the top
 * register (the stamps let the compiler drop to 191 / 120). The bench prints the residency it measures. */
/* qfn-on-ds lever HCO (Qwen loop round 4, 21.11.2026; RADIANCE_FN4_HC_OCC bit 2): B3 at 16 rows a group with the register budget
 * of 16 waves a SIMD (<= 96 VGPRs: 8 blocks a WGP resident instead of 6 at 118). The same body, the same arithmetic in the same
 * order (only the allocation moves): every output byte is hc_up_w_kernel<16>'s. R6 (hctl1): at 64 / 128 rows B3 runs 2.1 / 4.0
 * rounds of ~12 us blocks at 6 a WGP. */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(16, 16))) void hc_up_w_o_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_w_body<RG, false, I8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_num_vgpr(118))) void hc_up_w_tl_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    asm volatile("" ::: "v117");
    hc_up_w_body<RG, false, I8, true>(R4D_HCW_ARGS);
}
/* qfn-on-ds lever B3D below 32 rows (Qwen loop round 40, QUEUE Q75; RADIANCE_FN4_HC_B3X_D=1 / fn4 hc_b3x_d 1): kernel B3 with d's LDS rows
 * padded by 8 bf16 (hc_up_w_body's PD note), plain and chained; the same bytes */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_w_d_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_w_body<RG, false, I8, false, 8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_up_w_d(R4D_HCW_PARAMS) {
    hc_up_w_body<RG, true, I8, false, 8>(R4D_HCW_ARGS);
    r4d_chain_done();
}
/* (no timeline copy of HCO bit 2's B3: at the 16-waves budget the stamped body spills 18 VGPRs; under r4d_hc_tl B3 stays today's) */

/* qfn-on-ds lever B3X (Qwen loop round 34, QUEUE Q56; hc_readv bit 16): kernel B3 with a whole 128-channel quantiser group a block
 * (kUpTB) instead of 32 channels (kHcBCh): each wave runs B3's per-wave work for FOUR 4-channel sub-tiles (its 16 channels), every
 * sub-tile's 16 W_up rows loaded before the chain wait (the loads overlap the predecessor's tail), and the block quantises its group
 * from its own x rows in LDS after one barrier -- no threadfence, no tile counter, no acquire, no global re-read (hctl1 at 128 rows:
 * B3 = 640 blocks in 4.03 rounds of ~11.8 us, a block = W_up loads -> d stage -> MMA -> x store -> fence -> atomic -> the last of
 * four re-reads x and quantises). Per (row, channel) the arithmetic is hc_up_w_body's word for word (the same W_up rows / halves,
 * quarter folds, d columns, Npre, sigmoid, mix and 1/4; the quantiser's same reads of the same bf16 x values, wave max, scale,
 * pack and rotation), so every output byte (x, q, qs, rq, rqs) is B3's at every height. */
/* qfn-on-ds round 39 (QUEUE Q70, bench only): AB = an UPPER-BOUND ablation of the served B3X (E) form (wrong bytes, timing only; 0 in
 * every engine instance): bit 2 = W_up's e4m3 words into the WMMA as raw bf16 bits (no conversion), bit 4 = the gate's sigmoid as
 * v_rcp_f32 of (1 + exp) instead of the IEEE division (div_scale / div_fmas / div_fixup chain). */
/* qfn-on-ds lever B3D (Qwen loop round 40, QUEUE Q74): PD = bf16 elements of padding after each d row in LDS (0 = today). Every d
 * fragment read is lane (col, hh) at row col: a 320-element row = 640 B = 160 dwords = 32 mod 64 banks, so in each 8-lane quarter of a
 * ds_load_b128 four lanes share one 4-bank set (a 4-way conflict on all 40 reads a wave); PD 8 = 164 dwords = 36 mod 64 puts the 8
 * lanes on 8 distinct sets. Only the LDS layout moves: the same values into the same WMMAs in the same order -> the same bytes. */
/* qfn-on-ds lever HRF (Qwen loop round 44): TK = the block's (x, y) from the caller (tkx, tky: hc_read_hrf's ticket) and, after the
 * W_up prologue, a wait for its own row group's kernel A' blocks (gw reaching gwn, hc_hrf_wait) instead of the chained form's wait;
 * false in every other instance (the same code). */
__device__ __forceinline__ void hc_hrf_wait(const unsigned int* __restrict__ gw, unsigned gwn);
/* lever HRF: a TK instance keeps its LDS arrays in the launch's dynamic LDS at these byte offsets (one role a block, so the A' and
 * B3X layouts share it; hc_read_hrf launches with kHrfLds bytes) -- the static arrays of a TK instance shrink to one element */
extern __shared__ __attribute__((aligned(16))) unsigned char hc_hrf_dyn[];
constexpr unsigned kHrfA16(unsigned b) { return (b + 15u) & ~15u; }
constexpr unsigned kHrfARed   = kHrfA16(4u * 2560u);                          /* A': sW [kHcGN] f32 at 0 */
constexpr unsigned kHrfAPart  = kHrfARed + kHrfA16(4u * 2u * 8u * 16u * 16u);  /* s_red [2][kWaves][16][16] */
constexpr unsigned kHrfAScale = kHrfAPart + kHrfA16(4u * 8u * 16u);           /* s_part [kWaves][16] */
constexpr unsigned kHrfALast  = kHrfAScale + kHrfA16(4u * 16u);               /* s_scale [16] */
constexpr unsigned kHrfAEnd   = kHrfALast + kHrfA16(4u * 16u);                /* s_last [<= 16] */
constexpr unsigned kHrfBUsc   = kHrfA16(2u * 16u * (320u + 8u));              /* B3X: sd [16][320 + 8] bf16 at 0 */
constexpr unsigned kHrfBSx    = kHrfBUsc + kHrfA16(4u * 4u * 8u * 16u * 4u);  /* s_usc [kSub][kWaves][16][4] */
constexpr unsigned kHrfBEnd   = kHrfBSx + kHrfA16(2u * 16u * 128u);           /* sx [16][kUpTB] bf16 */
constexpr unsigned kHrfLds    = kHrfAEnd > kHrfBEnd ? kHrfAEnd : kHrfBEnd;
template <int RG, bool CH, bool I8, bool TL = false, bool E = false, int AB = 0, int PD = 0, bool TK = false>
__device__ __forceinline__ void hc_up_wx_body(
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd, int tkx = 0, int tky = 0, const unsigned int* __restrict__ gw = nullptr, unsigned gwn = 0) {
    (void)ctr;
    constexpr int hc = 4;
    constexpr int kLr = 320, kQ = kLr / 4, kStepsQ = kQ / 16;
    constexpr int kSub = kUpTB / kHcBCh;                                  /* 4 sub-tiles of 4 channels a wave */
    __shared__ __attribute__((aligned(16))) unsigned short sd_s[TK ? 8 : RG * (kLr + PD)];  /* d [RG][lr (+ PD)] */
    __shared__ float s_usc_s[TK ? 1 : kSub][kWaves][16][4];
    __shared__ __attribute__((aligned(16))) unsigned short sx_s[TK ? 1 : RG][kUpTB]; /* this block's x rows (the quantiser's input) */
    /* lever HRF: a TK instance's arrays in the dynamic LDS (kHrfB*; RG 16, PD 8 there) */
    static_assert(!TK || (RG == 16 && PD == 8 && kSub == 4 && kLr == 320), "lever HRF's B3X layout");
    unsigned short* const sd = TK ? (unsigned short*)hc_hrf_dyn : sd_s;
    float (*const s_usc)[kWaves][16][4] = TK ? (float (*)[kWaves][16][4])(hc_hrf_dyn + kHrfBUsc) : s_usc_s;
    unsigned short (*const sx)[kUpTB] = TK ? (unsigned short (*)[kUpTB])(hc_hrf_dyn + kHrfBSx) : sx_s;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    hc_tl_put<TL>(1, 0);
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = TK ? (long)tkx * kUpTB : (long)blockIdx.x * kUpTB;
    const long r0 = TK ? (long)tky * RG : (long)blockIdx.y * RG;
    rows = rows - r0 < RG ? rows - r0 : RG;
    dbuf += r0 * kLr;
    h += r0 * hrow;
    scalein += r0 * kHcMax;
    x += r0 * xrow;
    if (q) { q += r0 * qrow; qs += r0 * srow; }
    if (rq) { rq += r0 * rqrow; rqs += r0 * rsrow; }
    /* sub-tile s of wave `wave` = hc_up_w_body's block i0 + kHcBCh s, wave `wave`: channels iw(s) .. + 3 */
    auto iw_of = [&](int sbt) -> long { return i0 + (long)kHcBCh * sbt + 4 * wave; };

    /* ---- W_up streamed as 8 steps t = (pass hf, quarter qq), a pass = two sub-tiles: this lane's half of the quarter of both
     * sub-tiles' W_up rows (m = col), two buffers (step t + 1 loaded while t's WMMAs run); step 0 before the chain wait
     * (the loads overlap the predecessor's tail); every sub-tile's quarter scales into LDS */
    constexpr int kPass = 2, kSteps = (kSub / kPass) * 4;
    uint2 wq[2][kPass][kStepsQ];
    auto load_t = [&](int t) {
        const int hf = t / 4, qq = t % 4;
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb) {
            const unsigned char* wr = upv + ((long)(col & 3) * n + iw_of(kPass * hf + sb) + (col >> 2)) * uld;
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) wq[t % 2][sb][st] = *(const uint2*)(wr + qq * kQ + 40 * hh + 8 * st);
        }
    };
    load_t(0);
    if (hh == 0) {
#pragma unroll
        for (int sbt = 0; sbt < kSub; ++sbt) {
            const unsigned char* wr = upv + ((long)(col & 3) * n + iw_of(sbt) + (col >> 2)) * uld;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) s_usc[sbt][wave][col][qq] = ((const float*)(wr + kLr))[qq];
        }
    }
    if constexpr (CH) r4d_chain_wait();
    if constexpr (TK) hc_hrf_wait(gw, gwn);   /* lever HRF: this row group's d is written (its A' blocks done) */

    /* ---- one batch: d (uint4, contiguous rows) into LDS */
    constexpr int kD8 = RG * kLr / 8;
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < kD8 && k < (int)rows * (kLr / 8) ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
    const int rr = col < (int)rows ? col : (int)rows - 1;
    float sc[4];
#pragma unroll
    for (int c = 0; c < hc; ++c) sc[c] = scalein[(long)rr * kHcMax + c];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if constexpr (PD == 0) { if (k < kD8) ((uint4*)sd)[k] = dq[i]; }
        else { if (k < kD8) *(uint4*)(sd + (long)(k / (kLr / 8)) * (kLr + PD) + 8 * (k % (kLr / 8))) = dq[i]; }   /* lever B3D */
    }
    __syncthreads();
    hc_tl_put<TL>(1, 1);

    const unsigned short* dr = sd + (long)rr * (kLr + PD) + 40 * hh;
    const float inv_hc = 1.0f / (float)hc;
    /* lever B3E (qfn-on-ds round 38; RADIANCE_FN4_HC_B3X_E=1): the pass epilogue's operands -- per sub-tile this lane's 8 norm weights
     * and 4 h words -- issued as ONE batch during the pass's last quarter step, ahead of the next pass's W_up prefetch. Today's
     * epilogue loads them one or two at a time with s_wait_loadcnt 0x0 after each (ISA: ~10 serial round trips a pass, each also
     * draining the next pass's W_up prefetch issued just before). The same values (w + wadd at the same point), the same arithmetic in
     * the same order: the same bytes. */
    float ewv[kPass][hc][2];
    uint32_t ehv[kPass][hc];
    auto epi_load = [&](int hf) __attribute__((always_inline)) {
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb) {
            const long iw = iw_of(kPass * hf + sb);
#pragma unroll
            for (int c = 0; c < hc; ++c) {
#pragma unroll
                for (int a = 0; a < 2; ++a) ewv[sb][c][a] = w[(long)c * n + iw + 2 * hh + a];
                ehv[sb][c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
            }
        }
    };
#pragma unroll
    for (int hf = 0; hf < kSub / kPass; ++hf) {
        /* round 35 timeline (TL only): word 4 = wave 0 at pass 1's start (pass 0 = word 1 -> 4, pass 1 = word 4 -> 2) */
        if (hf == 1) hc_tl_put<TL>(1, 4);
        /* ---- the up product of the pass's two sub-tiles: per (sub-tile, quarter) five WMMA steps folded with the quarter's scale
         * (hc_up_w_body's chain per sub-tile); a quarter's five d fragments read once for both */
        float U[kPass][8];
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb)
#pragma unroll
            for (int e = 0; e < 8; ++e) U[sb][e] = 0.0f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const int t = hf * 4 + qq;
            /* the scheduler keeps each step's loads in their step (unpinned, it hoists all eight steps' and spills) */
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (E) { if (qq == 3) epi_load(hf); }   /* lever B3E: before the next pass's prefetch, so its waits leave that in flight */
            if (t + 1 < kSteps) load_t(t + 1);
            v8f D[kPass];
#pragma unroll
            for (int sb = 0; sb < kPass; ++sb) D[sb] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) {
                const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                const v8bf B = hcg_v8bf(b.x, b.y, b.z, b.w);
#pragma unroll
                for (int sb = 0; sb < kPass; ++sb) {
                    if constexpr ((AB & 2) != 0)   /* ablation (bench only): no e4m3 -> bf16 conversion */
                        D[sb] = mma(hcg_v8bf(wq[t % 2][sb][st].x, wq[t % 2][sb][st].y, wq[t % 2][sb][st].x, wq[t % 2][sb][st].y), B, D[sb]);
                    else
                    D[sb] = mma(hcg_e4m3_v8bf(wq[t % 2][sb][st].x, wq[t % 2][sb][st].y), B, D[sb]);
                }
            }
#pragma unroll
            for (int sb = 0; sb < kPass; ++sb)
#pragma unroll
                for (int e = 0; e < 8; ++e) U[sb][e] = fmaf(D[sb][e], s_usc[kPass * hf + sb][wave][8 * hh + e][qq], U[sb][e]);
        }
        /* ---- per sub-tile: Npre, sigmoid, narrowed; the mix in the lane (D row 8hh + e = channel 2hh + e/4, stream e%4) */
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb) {
            const long iw = iw_of(kPass * hf + sb);
            float wv[2][4];
            uint32_t hv2[4];
#pragma unroll
            for (int c = 0; c < hc; ++c) {
                if constexpr (E) {
#pragma unroll
                    for (int a = 0; a < 2; ++a) wv[a][c] = ewv[sb][c][a] + wadd;
                    hv2[c] = ehv[sb][c];
                } else {
#pragma unroll
                for (int a = 0; a < 2; ++a) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
                hv2[c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
                }
            }
            float Npre[2][4];
#pragma unroll
            for (int c = 0; c < hc; ++c)
#pragma unroll
                for (int a = 0; a < 2; ++a)
                    Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);
            if (col < RG && col < rows) {
                float acc[2];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    acc[a] = 0.0f;
#pragma unroll
                    for (int c = 0; c < hc; ++c) {
                        if constexpr ((AB & 4) != 0)   /* ablation (bench only): rcp instead of the IEEE division */
                            acc[a] += nbf(__builtin_amdgcn_rcpf(1.0f + __expf(-U[sb][4 * a + c]))) * Npre[a][c];
                        else
                        acc[a] += nbf(sigmoidf_(U[sb][4 * a + c])) * Npre[a][c];
                    }
                    acc[a] *= inv_hc;
                }
                const uint32_t xv = f2bf2(acc[0], acc[1]);
                *(uint32_t*)(x + (long)col * xrow + iw + 2 * hh) = xv;
                *(uint32_t*)(&sx[col][iw - i0 + 2 * hh]) = xv;
            }
        }
    }
    hc_tl_put<TL>(1, 2);
    if (!q) { hc_tl_end<TL>(1, 2u); return; }

    /* ---- the 128-channel group = this block: quantise its rows from LDS (hc_up_w_body's last block's code on the same values) */
    __syncthreads();
    hc_tl_put<TL>(1, 3);
    const long base = i0;
    for (int r = wave; r < RG && r < rows; r += kWaves) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(sx[r][lane * 4 + j]);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / scq;
        if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + (long)r * qrow + base + lane * 4) = (unsigned)pk;
        if (rq) hc_rot_group(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
    hc_tl_end<TL>(1, 1u);
}
template <int RG, bool I8, bool E = false>
__global__ __launch_bounds__(kThreads) void hc_up_wx_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, false, E>(R4D_HCW_ARGS);
}
/* qfn-on-ds round 35 (bench only, r4d_hc_tl): B3X with the phase timeline, region 1 (words 0 start, 1 d staged, 4 pass 1 start
 * (wave 0), 2 passes done (thread 0), 3 the quantiser's barrier, 5 end) */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_wx_tl_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, true>(R4D_HCW_ARGS);
}
/* qfn-on-ds round 39 (QUEUE Q70, bench only, r4d_hc_tl / r4d_hc_ab): the served B3X form (E, lever B3E) with the phase timeline, and
 * its ablation copies AB */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_wx_tle_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, true, true>(R4D_HCW_ARGS);
}
template <int RG, bool I8, int AB>
__global__ __launch_bounds__(kThreads) void hc_up_wx_ab_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, false, true, AB>(R4D_HCW_ARGS);
}
template <int RG, bool I8, bool E = false>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_up_wx(R4D_HCW_PARAMS) {
    hc_up_wx_body<RG, true, I8, false, E>(R4D_HCW_ARGS);
    r4d_chain_done();
}
/* qfn-on-ds lever B3D (Qwen loop round 40, QUEUE Q74; RADIANCE_FN4_HC_B3X_D=1): the served B3X (B3E's form) with d's LDS rows padded
 * by 8 bf16 (hc_up_wx_body's PD note); plain, chained (the engine's) and TL (the bench's timeline) instances. */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_wx_d_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, false, true, 0, 8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_up_wx_d(R4D_HCW_PARAMS) {
    hc_up_wx_body<RG, true, I8, false, true, 0, 8>(R4D_HCW_ARGS);
    r4d_chain_done();
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_wx_tled_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, true, true, 0, 8>(R4D_HCW_ARGS);
}
/* qfn-on-ds lever HCO2 (Qwen loop round 40, QUEUE Q73; RADIANCE_FN4_HC_OCC bit 16): the served B3X (lever B3E's form) with the register
 * budget of 8 waves a SIMD (<= 192 VGPRs: 4 blocks a WGP resident instead of the 3 its 216 VGPRs allow; LDS 22,528 B x 4 fits 128 KB).
 * The same body, the same arithmetic in the same order -- only the register allocation moves -- so every output byte is
 * hc_up_wx_kernel<RG, I8, true>'s. Why (slot t2, FINDINGS DEV note 05:07): at 128 rows cold B3X's span is 36.81 us at 2 blocks a WGP
 * and 24.72 at 3 (+1 resident block = 1.49x the read's throughput). The chained twin is the engine's; the TL copy is the bench's. */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_up_wx_o_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, false, true>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void r4dchain_hc_up_wx_o(R4D_HCW_PARAMS) {
    hc_up_wx_body<RG, true, I8, false, true>(R4D_HCW_ARGS);
    r4d_chain_done();
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_up_wx_tleo_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, true, true>(R4D_HCW_ARGS);
}
/* qfn-on-ds round 40 (QUEUE Q77): HCO2's B3X at 8 waves a SIMD WITH lever B3D's padded d rows (hc_occ bit 16 + hc_b3x_d 1). Slot d1: once the
 * LDS conflict was gone, B3X's block time still grew less than its residency (7.49 us at ~2 a WGP, 9.91 at ~3 = +13 % throughput a WGP from
 * the 3rd block), so a 4th block may pay where o1's (conflict-bound) did not. The same bytes. */
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_up_wx_od_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, false, true, 0, 8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void r4dchain_hc_up_wx_od(R4D_HCW_PARAMS) {
    hc_up_wx_body<RG, true, I8, false, true, 0, 8>(R4D_HCW_ARGS);
    r4d_chain_done();
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_up_wx_tleod_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wx_body<RG, false, I8, true, true, 0, 8>(R4D_HCW_ARGS);
}

/* qfn-on-ds lever B3P (Qwen loop round 39, QUEUE Q71; RADIANCE_FN4_HC_B3X_P = the row floor, 0 = off): kernel B3X with a PAIR of
 * 16-row groups a block -- each W_up fragment is loaded and converted (e4m3 -> bf16) once and goes into BOTH groups' WMMAs. Why
 * (slot t1, FINDINGS DEV note 04:25): at 128 rows B3X's block time grows with the blocks sharing its WGP (9.40 us at ~2 a WGP,
 * 14.86 at ~3; pass phases 3.74 -> 5.82 us) while removing its VALU work (the W_up conversion, the sigmoid's division) bought
 * only 1.6 us of 64.5 -- a shared memory path, not issue: per read the 160 blocks re-read the whole W_up (3.3 MB) once a 16-row
 * group (26 MB of L2 traffic at 128 rows); a pair halves that and the block count (160 -> 80: one round instead of 1.95).
 * Per row everything is hc_up_wx_body's (E off): the same quarter chains of five WMMAs with the same W fragment and the same d
 * fragment, the same scale folds, sigmoid, mix, narrowing and quantiser on the same values in the same order -> every output
 * byte = B3X's = B3's. The second group's d rows past `rows` are staged as zeros and its stores guarded, as B3X's own tail. */
template <int RG, bool CH, bool I8>
__device__ __forceinline__ void hc_up_wxp_body(
    const unsigned char* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    const unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd) {
    (void)ctr; (void)lr;
    constexpr int hc = 4, GP = 2;
    constexpr int kLr = 320, kQ = kLr / 4, kStepsQ = kQ / 16;
    constexpr int kSub = kUpTB / kHcBCh;                                       /* 4 sub-tiles of 4 channels a wave */
    __shared__ __attribute__((aligned(16))) unsigned short sd[GP * RG * kLr];  /* d [GP][RG][lr] */
    __shared__ float s_usc[kSub][kWaves][16][4];
    __shared__ __attribute__((aligned(16))) unsigned short sx[GP * RG][kUpTB]; /* the pair's x rows (the quantiser's input) */
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kUpTB;
    const long r0 = (long)blockIdx.y * (GP * RG);
    const long prows = rows - r0 < GP * RG ? rows - r0 : GP * RG;              /* the pair's rows, 1..2 RG */
    const long gr0 = prows < RG ? prows : RG, gr1 = prows - gr0;               /* group 0 / group 1 rows (gr1 may be 0) */
    dbuf += r0 * kLr;
    h += r0 * hrow;
    scalein += r0 * kHcMax;
    x += r0 * xrow;
    if (q) { q += r0 * qrow; qs += r0 * srow; }
    if (rq) { rq += r0 * rqrow; rqs += r0 * rsrow; }
    auto iw_of = [&](int sbt) -> long { return i0 + (long)kHcBCh * sbt + 4 * wave; };

    /* one sub-tile a pass (B3X: two): with two groups, two sub-tiles' accumulators + the next step's W_up spilled (20 VGPRs);
     * each sub-tile's chain is the same either way (its five-step quarters, its folds) */
    constexpr int kPass = 1, kSteps = (kSub / kPass) * 4;
    constexpr int kRing = 3;   /* W_up steps in flight: this one + two ahead (B3X: one ahead; a step here is half B3X's bytes) */
    uint2 wq[kRing][kPass][kStepsQ];
    auto load_t = [&](int t) {
        const int hf = t / 4, qq = t % 4;
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb) {
            const unsigned char* wr = upv + ((long)(col & 3) * n + iw_of(kPass * hf + sb) + (col >> 2)) * uld;
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) wq[t % kRing][sb][st] = *(const uint2*)(wr + qq * kQ + 40 * hh + 8 * st);
        }
    };
    load_t(0);
    load_t(1);
    if (hh == 0) {
#pragma unroll
        for (int sbt = 0; sbt < kSub; ++sbt) {
            const unsigned char* wr = upv + ((long)(col & 3) * n + iw_of(sbt) + (col >> 2)) * uld;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) s_usc[sbt][wave][col][qq] = ((const float*)(wr + kLr))[qq];
        }
    }
    if constexpr (CH) r4d_chain_wait();

    /* ---- one batch: both groups' d (uint4, contiguous rows of the pair) into LDS, rows past the pair as zeros */
    constexpr int kD8 = GP * RG * kLr / 8;
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < kD8 && k < (int)prows * (kLr / 8) ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
    /* this lane's row of the pair, per group (B3X's clamp within the group; an empty second group reads group 0's row: unused) */
    const int rr0 = col < (int)gr0 ? col : (int)gr0 - 1;
    const int rrg[GP] = { rr0, gr1 > 0 ? RG + (col < (int)gr1 ? col : (int)gr1 - 1) : rr0 };
    float sc[GP][4];
#pragma unroll
    for (int g = 0; g < GP; ++g)
#pragma unroll
        for (int c = 0; c < hc; ++c) sc[g][c] = scalein[(long)rrg[g] * kHcMax + c];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if (k < kD8) ((uint4*)sd)[k] = dq[i];
    }
    __syncthreads();

    const unsigned short* dr0 = sd + (long)rrg[0] * kLr + 40 * hh;
    const unsigned short* dr1 = sd + (long)rrg[1] * kLr + 40 * hh;
    const float inv_hc = 1.0f / (float)hc;
    /* the sub-tile epilogue's operands (lever B3E's form): its 8 norm weights and both groups' 4 h words, issued at the third quarter
     * step BEFORE the ring's next two W_up steps, so the epilogue's waits leave those in flight (the plain issue order drained them) */
    static_assert(kPass == 1, "the epilogue batch below is per sub-tile");
    float ewv[hc][2];
    uint32_t ehv[GP][hc];
    auto epi_load = [&](int hf) __attribute__((always_inline)) {
        const long iw = iw_of(hf);
#pragma unroll
        for (int c = 0; c < hc; ++c) {
#pragma unroll
            for (int a = 0; a < 2; ++a) ewv[c][a] = w[(long)c * n + iw + 2 * hh + a];
#pragma unroll
            for (int g = 0; g < GP; ++g) ehv[g][c] = *(const uint32_t*)(h + (long)rrg[g] * hrow + (long)c * n + iw + 2 * hh);
        }
    };
#pragma unroll
    for (int hf = 0; hf < kSub / kPass; ++hf) {
        float U[GP][kPass][8];
#pragma unroll
        for (int g = 0; g < GP; ++g)
#pragma unroll
            for (int sb = 0; sb < kPass; ++sb)
#pragma unroll
                for (int e = 0; e < 8; ++e) U[g][sb][e] = 0.0f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const int t = hf * 4 + qq;
            __builtin_amdgcn_sched_barrier(0);
            if (qq == 2) epi_load(hf);
            if (t + 2 < kSteps) load_t(t + 2);
            v8f D[GP][kPass];
#pragma unroll
            for (int g = 0; g < GP; ++g)
#pragma unroll
                for (int sb = 0; sb < kPass; ++sb) D[g][sb] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            /* the two groups' d fragments one k-step ahead (pinned: unpinned, the compiler hoists a quarter's ten LDS loads = 40 VGPRs
             * and spills) */
            uint4 nb0 = *(const uint4*)(dr0 + qq * kQ), nb1 = *(const uint4*)(dr1 + qq * kQ);
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) {
                __builtin_amdgcn_sched_barrier(0);
                const uint4 b0 = nb0, b1 = nb1;
                if (st + 1 < kStepsQ) {
                    nb0 = *(const uint4*)(dr0 + qq * kQ + 8 * (st + 1));
                    nb1 = *(const uint4*)(dr1 + qq * kQ + 8 * (st + 1));
                }
                const v8bf B0 = hcg_v8bf(b0.x, b0.y, b0.z, b0.w);
                const v8bf B1 = hcg_v8bf(b1.x, b1.y, b1.z, b1.w);
#pragma unroll
                for (int sb = 0; sb < kPass; ++sb) {
                    const v8bf A = hcg_e4m3_v8bf(wq[t % kRing][sb][st].x, wq[t % kRing][sb][st].y);   /* once for both groups */
                    D[0][sb] = mma(A, B0, D[0][sb]);
                    D[1][sb] = mma(A, B1, D[1][sb]);
                }
            }
#pragma unroll
            for (int g = 0; g < GP; ++g)
#pragma unroll
                for (int sb = 0; sb < kPass; ++sb)
#pragma unroll
                    for (int e = 0; e < 8; ++e) U[g][sb][e] = fmaf(D[g][sb][e], s_usc[kPass * hf + sb][wave][8 * hh + e][qq], U[g][sb][e]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int sb = 0; sb < kPass; ++sb) {
            const long iw = iw_of(kPass * hf + sb);
            float wv[2][4];
#pragma unroll
            for (int c = 0; c < hc; ++c)
#pragma unroll
                for (int a = 0; a < 2; ++a) wv[a][c] = ewv[c][a] + wadd;
#pragma unroll
            for (int g = 0; g < GP; ++g) {
                const long grows = g ? gr1 : gr0;
                uint32_t hv2[4];
#pragma unroll
                for (int c = 0; c < hc; ++c) hv2[c] = ehv[g][c];
                float Npre[2][4];
#pragma unroll
                for (int c = 0; c < hc; ++c)
#pragma unroll
                    for (int a = 0; a < 2; ++a)
                        Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[g][c] * wv[a][c]);
                /* the mix in every lane (a lane past the group's rows works on its clamped row; only the stores are guarded): with the
                 * whole mix under the guard the compiler sank the h words' loads into it, behind a wait that drained the W_up ring */
                float acc[2];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    acc[a] = 0.0f;
#pragma unroll
                    for (int c = 0; c < hc; ++c) acc[a] += nbf(sigmoidf_(U[g][sb][4 * a + c])) * Npre[a][c];
                    acc[a] *= inv_hc;
                }
                const uint32_t xv = f2bf2(acc[0], acc[1]);
                asm volatile("" :: "v"(xv));   /* xv materialised here, outside the guard: keeps the mix (and its loads) from sinking into it */
                if (col < RG && col < grows) {
                    *(uint32_t*)(x + (long)(g * RG + col) * xrow + iw + 2 * hh) = xv;
                    *(uint32_t*)(&sx[g * RG + col][iw - i0 + 2 * hh]) = xv;
                }
            }
        }
    }
    if (!q) return;

    /* ---- the 128-channel group = this block: quantise the pair's rows from LDS (B3X's code on the same values) */
    __syncthreads();
    const long base = i0;
    for (int r = wave; r < GP * RG && r < prows; r += kWaves) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(sx[r][lane * 4 + j]);
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = r4d_wave_max(m);
        const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / scq;
        if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + (long)r * qrow + base + lane * 4) = (unsigned)pk;
        if (rq) hc_rot_group(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void hc_up_wxp_kernel(R4D_HCW_PARAMS) { R4D_IKA_ENTRY();
    hc_up_wxp_body<RG, false, I8>(R4D_HCW_ARGS);
}
template <int RG, bool I8>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_up_wxp(R4D_HCW_PARAMS) {
    hc_up_wxp_body<RG, true, I8>(R4D_HCW_ARGS);
    r4d_chain_done();
}

/* qfn-on-ds lever B3R (Qwen loop round 1, 20.11.2026; hc_readv bits 11-12): kernel B3 under bi_dec with GPB 16-row
 * groups a block instead of one. The constant operands -- this lane's W_up row halves, their quarter scales, the norm
 * weights -- load ONCE a block (today: once a 16-row group, so a 128-row read loads W_up's 3.28 MB eight times); then the
 * block walks its groups in order. Per group everything is hc_up_w_body<16>'s: the group's d rows staged the same way,
 * the same five WMMA steps a quarter with the same quarter-scale folds, the same mix, the same 128-channel quantiser in
 * the group's last-arriving block on the same counter slot (i0 / kUpTB + g * (n / kUpTB)). A row's bytes do not depend on
 * its group (its d row is one WMMA column) nor on which block walks the group, so every output byte is B3's. Unchained
 * only (the chain wait sits before a single group's operands). */
template <bool I8>
__global__ __launch_bounds__(kThreads)
void hc_up_w_gb_kernel(R4D_HCW_PARAMS, int gpb) { R4D_IKA_ENTRY();
    constexpr int RG = 16;
    constexpr int hc = 4;
    constexpr int kLr = 320, kQ = kLr / 4, kStepsQ = kQ / 16;
    __shared__ __attribute__((aligned(16))) unsigned short sd[RG * kLr];
    __shared__ float s_usc[kWaves][16][4];
    __shared__ unsigned s_arrived;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kHcBCh;
    const long iw = i0 + 4 * wave;
    const long gy = (rows + RG - 1) / RG;
    const long gbeg = (long)blockIdx.y * gpb;
    const long gend = gbeg + gpb < gy ? gbeg + gpb : gy;

    /* ---- constant operands, once a block (hc_up_w_body's loads) */
    const unsigned char* wr = upv + ((long)(col & 3) * n + iw + (col >> 2)) * uld;
    uint2 wc[4][kStepsQ];
#pragma unroll
    for (int qq = 0; qq < 4; ++qq)
#pragma unroll
        for (int st = 0; st < kStepsQ; ++st) wc[qq][st] = *(const uint2*)(wr + qq * kQ + 40 * hh + 8 * st);
    if (hh == 0) {
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) s_usc[wave][col][qq] = ((const float*)(wr + kLr))[qq];
    }
    float wv[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < hc; ++c) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
    const float inv_hc = 1.0f / (float)hc;
    const int nb = kUpTB / kHcBCh;
    const long base = (i0 / kUpTB) * kUpTB;

#pragma unroll 1
    for (long g = gbeg; g < gend; ++g) {
        /* every thread is past group g - 1 (its sd reads, its s_arrived read) before sd / s_arrived are rewritten */
        if (g > gbeg) __syncthreads();
        /* W_up stays packed E4M3 across the groups: the opaque touch keeps the compiler from hoisting the bf16 widening
         * out of the loop (80 more VGPRs: 247 a lane, half B3's occupancy); the widening is per group, as in B3 */
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) asm volatile("" : "+v"(wc[qq][st].x), "+v"(wc[qq][st].y));
        const long r0 = g * RG;
        const long grows = rows - r0 < RG ? rows - r0 : RG;
        const unsigned short* const dg = dbuf + r0 * kLr;
        const unsigned short* const hg = h + r0 * hrow;
        const float* const sg = scalein + r0 * kHcMax;
        unsigned short* const xg = x + r0 * xrow;

        /* ---- one batch: d (uint4, contiguous rows), the mix items' h and scales */
        constexpr int kD8 = RG * kLr / 8;
        uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
        for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
            const int k = tid + i * kThreads;
            dq[i] = k < kD8 && k < (int)grows * (kLr / 8) ? ((const uint4*)dg)[k] : make_uint4(0u, 0u, 0u, 0u);
        }
        const int rr = col < (int)grows ? col : (int)grows - 1;
        float sc[4];
        uint32_t hv2[4];
#pragma unroll
        for (int c = 0; c < hc; ++c) {
            sc[c] = sg[(long)rr * kHcMax + c];
            hv2[c] = *(const uint32_t*)(hg + (long)rr * hrow + (long)c * n + iw + 2 * hh);
        }
#pragma unroll
        for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
            const int k = tid + i * kThreads;
            if (k < kD8) ((uint4*)sd)[k] = dq[i];
        }
        float Npre[2][4];
#pragma unroll
        for (int c = 0; c < hc; ++c)
#pragma unroll
            for (int a = 0; a < 2; ++a)
                Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);
        __syncthreads();

        /* ---- the up product: per quarter five WMMA steps, folded with the quarter's scale */
        float U[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) U[e] = 0.0f;
        const unsigned short* dr = sd + (long)rr * kLr + 40 * hh;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            v8f D = {};
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) {
                const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                D = mma(hcg_e4m3_v8bf(wc[qq][st].x, wc[qq][st].y), hcg_v8bf(b.x, b.y, b.z, b.w), D);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) U[e] = fmaf(D[e], s_usc[wave][8 * hh + e][qq], U[e]);
        }

        /* ---- sigmoid, narrowed; the mix in the lane (D row 8hh + e = channel 2hh + e/4, stream e%4) */
        if (col < RG && col < grows) {
            float acc[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                acc[a] = 0.0f;
#pragma unroll
                for (int c = 0; c < hc; ++c) acc[a] += nbf(sigmoidf_(U[4 * a + c])) * Npre[a][c];
                acc[a] *= inv_hc;
            }
            *(uint32_t*)(xg + (long)col * xrow + iw + 2 * hh) = f2bf2(acc[0], acc[1]);
        }
        if (!q || !ctr) continue;

        /* ---- the 128-channel group's last block quantises this group's rows */
        __threadfence();
        __syncthreads();
        const unsigned slot = (unsigned)(i0 / kUpTB + g * (n / kUpTB));
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_arrived + 1u != (unsigned)nb) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        unsigned char* const qg = q + r0 * qrow;
        float* const qsg = qs + r0 * srow;
        for (int r = wave; r < RG && r < grows; r += kWaves) {
            const unsigned short* const xr = xg + (long)r * xrow + base;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / scq;
            if (lane == 0) qsg[(long)r * srow + base / kUpTB] = scq;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            *(unsigned*)(qg + (long)r * qrow + base + lane * 4) = (unsigned)pk;
            if (rq) hc_rot_group(v, lane, rq + (r0 + r) * rqrow + base, rqs + (r0 + r) * rsrow + base / kUpTB);
        }
        if (tid == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}
template <int MT>
__global__ __launch_bounds__(kThreads)
void hc_read_s_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const unsigned char* __restrict__ downv, long dld,
                           const unsigned short* __restrict__ injw,
                           unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                           float* __restrict__ scaleout, float* __restrict__ part,
                           unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                           float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_s_down_body<MT, false>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                   hrow, irow, eps, wadd, ntd, rows);
}
template <int MT>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_read_s_down(const unsigned short* __restrict__ h, const float* __restrict__ w,
                             const unsigned char* __restrict__ downv, long dld,
                             const unsigned short* __restrict__ injw,
                             unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                             float* __restrict__ scaleout, float* __restrict__ part,
                             unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                             float eps, float wadd, int ntd, long rows) {
    hc_read_s_down_body<MT, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                  hrow, irow, eps, wadd, ntd, rows);
    r4d_chain_done();
}

template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const unsigned char* __restrict__ downv, long dld,
                           const unsigned short* __restrict__ injw,
                           unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                           float* __restrict__ scaleout, float* __restrict__ part,
                           unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                           float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g_down_body<RG, false>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                   hrow, irow, eps, wadd, ntd, rows);
}
/* The chained form: the body waits itself, after the constant loads. */
template <int RG>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_read_g_down(const unsigned short* __restrict__ h, const float* __restrict__ w,
                             const unsigned char* __restrict__ downv, long dld,
                             const unsigned short* __restrict__ injw,
                             unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                             float* __restrict__ scaleout, float* __restrict__ part,
                             unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                             float eps, float wadd, int ntd, long rows) {
    hc_read_g_down_body<RG, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                  hrow, irow, eps, wadd, ntd, rows);
    r4d_chain_done();
}

/* qfn-on-ds lever HCO bit 4 (Qwen loop round 4, 21.11.2026; READY R6: A''s prologue + norm is 59-69 % of a block, the norm loop
 * one row at a time -- 10 loads, wait for all, sum, wave sum, store -- behind the W_down fragment loads issued first): the norm
 * rows with their loads DEPTH rows ahead (fully unrolled, static buffers), before the W_down loads. Every row's sum is the same
 * expression in the same order (a thread's ten values in order, the wave sum, s_part[wave][r]); only when the loads are issued
 * moves. */
template <int RG, int DEPTH>
__device__ __forceinline__ void hc_g_norm_rows_np(const unsigned short* __restrict__ h, long hrow, int c, int rr,
                                                  int tid, int lane, int wave, float (*s_part)[RG]) {
    uint32_t hv[DEPTH][kHcGPer];
#pragma unroll
    for (int d = 0; d < DEPTH && d < RG; ++d) {
        const unsigned short* hr = h + (long)(d < rr ? d : rr - 1) * hrow + (long)c * kHcGN;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) hv[d][p] = bfw(hr + tid + (long)p * kThreads);
    }
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[r % DEPTH][p]); acc += v * v; }
        if (r + DEPTH < RG) {
            const int rn = r + DEPTH;
            const unsigned short* hr = h + (long)(rn < rr ? rn : rr - 1) * hrow + (long)c * kHcGN;
#pragma unroll
            for (int p = 0; p < kHcGPer; ++p) hv[r % DEPTH][p] = bfw(hr + tid + (long)p * kThreads);
        }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
}

/* fn4 BI (hc_bi 5, 12.11.2026; 204: the one-launch read +24..35 % at 64 rows): form G's kernel A' at 16 rows a block -- the
 * WMMA's full A height, half the blocks and half the weight loads of 8-row groups -- with N built in registers from h and
 * the norm weight (staged in LDS) instead of an [RG][n] LDS plane (16 rows would not fit). Every element of N is the same
 * expression in the same order (bf16(bf16(h) * scale * (w + wadd))), the scales the same per-row sums, the dots the same
 * WMMA sequence a row: each row's bytes are form G's (and its alone read's). Rows h must be 16-byte aligned. */
template <int RG, bool CH, bool TL = false, bool NP = false>
__device__ __forceinline__ void hc_read_g16_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    __shared__ float sW[kHcGN];                                            /* stream c's norm weight */
    __shared__ float s_red[kWaves][16][16];
    __shared__ float s_part[kWaves][RG];
    __shared__ float s_scale[RG];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * kHcGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    hc_tl_put<TL>(0, 0);
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    const bool itile = t == ntd;
    /* This block's row group: rows r0 .. r0 + rr - 1 of the step (RG a group, the last may be short). */
    const long r0 = (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    part += (long)blockIdx.y * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (long)blockIdx.y * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * kHcGN + (long)wave * kHcGSlice;   /* the wave's first K */
    const long kl = kslice + 16 * hh;                                /* the lane half's */

    /* lever HCO bit 4: the norm rows first, their loads ahead (hc_g_norm_rows_np), then the constant operands (unchained
     * only: h is read before the chain wait's place) */
    static_assert(!(NP && CH), "the NP norm reads h before the chain wait");
    if constexpr (NP) hc_g_norm_rows_np<RG, 4>(h, hrow, c, rr, tid, lane, wave, s_part);
    /* ---- constant operands, before the chain wait */
    uint4 wc[kHcGChunks];
    float wsc[3] = { 0.0f, 0.0f, 0.0f };
    const long g0 = kslice / r4d_hc8::kDownGroup;
    if (!itile) {
        long k = (long)t * kHcGTile + col;
        if (k >= lr) k = lr - 1;
        const unsigned char* row = downv + k * dld;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) wc[j] = *(const uint4*)(row + kl + 32 * j);
        const float* sr = (const float*)(row + HN);
#pragma unroll
        for (int i = 0; i < 3; ++i) wsc[i] = sr[g0 + i < NG ? g0 + i : NG - 1];
    } else {
        /* The inject rows are bf16: the slice's first half (five chunks, two loads each) now. */
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int j = 0; j < kHcGChunks / 2; ++j) {
            wc[2 * j]     = *(const uint4*)(row + kl + 32 * j);
            wc[2 * j + 1] = *(const uint4*)(row + kl + 32 * j + 8);
        }
    }
#pragma unroll
    for (int p = 0; p < kHcGPer; ++p) sW[tid + p * kThreads] = w[(long)c * kHcGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm of stream c for every row: form G's sums (a thread's ten elements in order, the wave sum,
     * the waves in order) */
    if constexpr (!NP)
    for (int r = 0; r < RG; ++r) {
        const unsigned short* hr = h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * kHcGN;
        uint32_t hv[kHcGPer];
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) hv[p] = bfw(hr + tid + (long)p * kThreads);
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    __syncthreads();
    hc_tl_put<TL>(0, 1);
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)kHcGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    __syncthreads();
    hc_tl_put<TL>(0, 2);

    /* ---- the dots: rows of N as A (rows past RG repeat the last; their D rows are dropped) */
    const int  rowl = col < rr ? col : rr - 1;
    const float scl = s_scale[rowl];
    const long e0 = kl - (long)c * kHcGN;                                  /* this lane half's first element */
    const unsigned short* hrw = h + (long)rowl * hrow + (long)c * kHcGN;
    /* eight consecutive elements of N from element e, packed as the plane stored them */
    auto nb8 = [&](long e) -> uint4 {
        const uint4 hq = *(const uint4*)(hrw + e);
        const uint32_t hw[4] = { hq.x, hq.y, hq.z, hq.w };
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned short n0 = f2bf(bfw_f(hw[q] & 0xffffu) * scl * (sW[e + 2 * q] + wadd));
            const unsigned short n1 = f2bf(bfw_f(hw[q] >> 16) * scl * (sW[e + 2 * q + 1] + wadd));
            o[q] = (uint32_t)n0 | ((uint32_t)n1 << 16);
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    };
    float P[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) P[e] = 0.0f;
    v8f D = {};
    if (!itile) {
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) {
            const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
            if (g != gi) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { P[e] = fmaf(D[e], wsc[gi], P[e]); D[e] = 0.0f; }
                gi = g;
            }
            const uint4 a0 = nb8(e0 + 32 * j);
            const uint4 a1 = nb8(e0 + 32 * j + 8);
            D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w), hcg_e4m3_v8bf(wc[j].x, wc[j].y), D);
            D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w), hcg_e4m3_v8bf(wc[j].z, wc[j].w), D);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = fmaf(D[e], wsc[gi], P[e]);
    } else {
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1) {
#pragma unroll
                for (int j = 0; j < kHcGChunks / 2; ++j) {
                    const long o = kl + 32 * (j + half * (kHcGChunks / 2));
                    wc[2 * j]     = *(const uint4*)(row + o);
                    wc[2 * j + 1] = *(const uint4*)(row + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kHcGChunks / 2; ++j) {
                const int jj = j + half * (kHcGChunks / 2);
                const uint4 a0 = nb8(e0 + 32 * jj);
                const uint4 a1 = nb8(e0 + 32 * jj + 8);
                D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                        hcg_v8bf(wc[2 * j].x, wc[2 * j].y, wc[2 * j].z, wc[2 * j].w), D);
                D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                        hcg_v8bf(wc[2 * j + 1].x, wc[2 * j + 1].y, wc[2 * j + 1].z, wc[2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = D[e];
    }

    /* ---- the waves' partials, summed in ascending wave order; this block's into scratch */
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = P[e];
    __syncthreads();
    hc_tl_put<TL>(0, 3);
    const long pstride = (long)RG * kHcGTile;                 /* one stream's partials of a tile */
    float* const pt = part + (long)t * hc * pstride;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + r * kHcGTile + n] = v;
    }

    /* ---- the tile's last block finishes: c ascending, then silu or the doubled sigmoid */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    __syncthreads();
    hc_tl_put<TL>(0, 4);
    if (!s_last) { hc_tl_end<TL>(0, 0u); return; }
    /* Every wave: a workgroup's waves may sit on both CUs of a WGP, each with its own cache. The
     * reset goes after the payload, so this acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        const float* pp = pt + r * kHcGTile + n;
        float acc = pp[0];
        acc += pp[pstride];
        acc += pp[2 * pstride];
        acc += pp[3 * pstride];
        const float inv_hc = 1.0f / (float)hc;
        if (r >= rr) {
        } else if (!itile) {
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        } else if (n < hc && inj) {
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
    hc_tl_end<TL>(0, 1u);
}

/* fn4 BI (hc_bi 5, 12.11.2026; x17: G16 at 64 rows still +35 % over today's forms): G16 with TWO 16-column tiles a block
 * (hc_readv bit 8 with bit 6) -- each 16-row group of h read and built into N once for two tiles of W_down (half the blocks,
 * half the h reads), the two tiles' WMMAs fed by the same A fragments. Per tile the arithmetic is G16's (the same chunk
 * order, the same group-scale folds, the same wave and stream sums), so every row's bytes are G16's = form G's. The inject
 * tile (bf16 gains) keeps a block of its own: blocks p < ntd / 2 take tiles 2p, 2p + 1; block ntd / 2 the inject tile. */
template <int RG, bool CH, bool PRE = false, int NTB = 2, bool TL = false, bool NP = false>
__device__ __forceinline__ void hc_read_g16p_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows) {
    __shared__ float sW[kHcGN];
    __shared__ float s_red[NTB][kWaves][16][16];
    __shared__ float s_part[kWaves][RG];
    __shared__ float s_scale[RG];
    __shared__ unsigned s_last[NTB];
    constexpr int  hc = 4;
    constexpr long HN = hc * kHcGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    hc_tl_put<TL>(0, 0);
    const int pb = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    const int npairs = ntd / NTB;
    const bool itile = pb == npairs;
    const int nt_here = itile ? 1 : NTB;
    int tt[NTB];
#pragma unroll
    for (int u = 0; u < NTB; ++u) tt[u] = itile ? ntd : NTB * pb + u;
    const long r0 = (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    part += (long)blockIdx.y * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (long)blockIdx.y * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * kHcGN + (long)wave * kHcGSlice;
    const long kl = kslice + 16 * hh;

    /* lever HCO bit 4: the norm rows first, their loads ahead (hc_g_norm_rows_np), then the constant operands */
    static_assert(!(NP && CH), "the NP norm reads h before the chain wait");
    if constexpr (NP && !PRE) hc_g_norm_rows_np<RG, 4>(h, hrow, c, rr, tid, lane, wave, s_part);
    /* ---- constant operands, before the chain wait */
    uint4 wc[NTB][kHcGChunks];
    float wsc[NTB][3];
#pragma unroll
    for (int u = 0; u < NTB; ++u) wsc[u][0] = wsc[u][1] = wsc[u][2] = 0.0f;
    const long g0 = kslice / r4d_hc8::kDownGroup;
    if (!itile) {
#pragma unroll
        for (int u = 0; u < NTB; ++u) {
            long k = (long)tt[u] * kHcGTile + col;
            if (k >= lr) k = lr - 1;
            const unsigned char* row = downv + k * dld;
#pragma unroll
            for (int j = 0; j < kHcGChunks; ++j) wc[u][j] = *(const uint4*)(row + kl + 32 * j);
            const float* sr = (const float*)(row + HN);
#pragma unroll
            for (int i = 0; i < 3; ++i) wsc[u][i] = sr[g0 + i < NG ? g0 + i : NG - 1];
        }
    } else {
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int j = 0; j < kHcGChunks / 2; ++j) {
            wc[0][2 * j]     = *(const uint4*)(row + kl + 32 * j);
            wc[0][2 * j + 1] = *(const uint4*)(row + kl + 32 * j + 8);
        }
    }
#pragma unroll
    for (int p = 0; p < kHcGPer; ++p) sW[tid + p * kThreads] = w[(long)c * kHcGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm: G16's (= form G's) sums; PRE (hc_readv bit 9): already in scaleout, from hc_g_scale_kernel's
     * same sums, read back instead of one pass a block */
    if constexpr (PRE) {
        if (tid < RG) s_scale[tid] = scaleout[(long)(tid < rr ? tid : rr - 1) * kHcMax + c];
        __syncthreads();
    } else {
    /* ---- the grouped norm: G16's (= form G's) sums */
        if constexpr (!NP)
        for (int r = 0; r < RG; ++r) {
            const unsigned short* hr = h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * kHcGN;
            uint32_t hv[kHcGPer];
    #pragma unroll
            for (int p = 0; p < kHcGPer; ++p) hv[p] = bfw(hr + tid + (long)p * kThreads);
            float acc = 0.0f;
    #pragma unroll
            for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][r] = acc;
        }
        __syncthreads();
        hc_tl_put<TL>(0, 1);
        if (tid < RG) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)kHcGN + eps);
            if (pb == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
        }
        __syncthreads();
        hc_tl_put<TL>(0, 2);
    }

    const int  rowl = col < rr ? col : rr - 1;
    const float scl = s_scale[rowl];
    const long e0 = kl - (long)c * kHcGN;
    const unsigned short* hrw = h + (long)rowl * hrow + (long)c * kHcGN;
    auto nb8 = [&](long e) -> uint4 {
        const uint4 hq = *(const uint4*)(hrw + e);
        const uint32_t hw[4] = { hq.x, hq.y, hq.z, hq.w };
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned short n0 = f2bf(bfw_f(hw[q] & 0xffffu) * scl * (sW[e + 2 * q] + wadd));
            const unsigned short n1 = f2bf(bfw_f(hw[q] >> 16) * scl * (sW[e + 2 * q + 1] + wadd));
            o[q] = (uint32_t)n0 | ((uint32_t)n1 << 16);
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    };
    float P[NTB][8];
#pragma unroll
    for (int u = 0; u < NTB; ++u)
#pragma unroll
        for (int e = 0; e < 8; ++e) P[u][e] = 0.0f;
    if (!itile) {
        v8f D[NTB];
#pragma unroll
        for (int u = 0; u < NTB; ++u) D[u] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int gi = 0;
#pragma unroll
        for (int j = 0; j < kHcGChunks; ++j) {
            const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
            if (g != gi) {
#pragma unroll
                for (int u = 0; u < NTB; ++u)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { P[u][e] = fmaf(D[u][e], wsc[u][gi], P[u][e]); D[u][e] = 0.0f; }
                gi = g;
            }
            const uint4 a0 = nb8(e0 + 32 * j);
            const uint4 a1 = nb8(e0 + 32 * j + 8);
            const v8bf A0 = hcg_v8bf(a0.x, a0.y, a0.z, a0.w), A1 = hcg_v8bf(a1.x, a1.y, a1.z, a1.w);
#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                D[u] = mma(A0, hcg_e4m3_v8bf(wc[u][j].x, wc[u][j].y), D[u]);
                D[u] = mma(A1, hcg_e4m3_v8bf(wc[u][j].z, wc[u][j].w), D[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < NTB; ++u)
#pragma unroll
            for (int e = 0; e < 8; ++e) P[u][e] = fmaf(D[u][e], wsc[u][gi], P[u][e]);
    } else {
        v8f D = {};
        const unsigned short* row = injw + (long)(col < hc ? col : hc - 1) * HN;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1) {
#pragma unroll
                for (int j = 0; j < kHcGChunks / 2; ++j) {
                    const long o = kl + 32 * (j + half * (kHcGChunks / 2));
                    wc[0][2 * j]     = *(const uint4*)(row + o);
                    wc[0][2 * j + 1] = *(const uint4*)(row + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kHcGChunks / 2; ++j) {
                const int jj = j + half * (kHcGChunks / 2);
                const uint4 a0 = nb8(e0 + 32 * jj);
                const uint4 a1 = nb8(e0 + 32 * jj + 8);
                D = mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                        hcg_v8bf(wc[0][2 * j].x, wc[0][2 * j].y, wc[0][2 * j].z, wc[0][2 * j].w), D);
                D = mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                        hcg_v8bf(wc[0][2 * j + 1].x, wc[0][2 * j + 1].y, wc[0][2 * j + 1].z, wc[0][2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[0][e] = D[e];
    }

    /* ---- per tile: the waves' partials in ascending wave order into scratch, the tile's last block finishes */
#pragma unroll
    for (int u = 0; u < NTB; ++u)
        if (u < nt_here) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[u][wave][col][8 * hh + e] = P[u][e];
        }
    __syncthreads();
    hc_tl_put<TL>(0, 3);
    const long pstride = (long)RG * kHcGTile;
    for (int u = 0; u < nt_here; ++u) {
        float* const pt = part + (long)tt[u] * hc * pstride;
        if (tid < RG * kHcGTile) {
            const int r = tid / kHcGTile, n = tid % kHcGTile;
            float v = 0.0f;
            for (int k = 0; k < kWaves; ++k) v += s_red[u][k][n][r];
            pt[(long)c * pstride + r * kHcGTile + n] = v;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0)
        for (int u = 0; u < nt_here; ++u)
            s_last[u] = __hip_atomic_fetch_add(&tctr[tt[u]], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)hc;
    __syncthreads();
    hc_tl_put<TL>(0, 4);
    for (int u = 0; u < nt_here; ++u) {
        if (!s_last[u]) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const float* const pt = part + (long)tt[u] * hc * pstride;
        if (tid < RG * kHcGTile) {
            const int r = tid / kHcGTile, n = tid % kHcGTile;
            const float* pp = pt + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            const float inv_hc = 1.0f / (float)hc;
            if (r >= rr) {
            } else if (!itile) {
                const long k = (long)tt[u] * kHcGTile + n;
                if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
            } else if (n < hc && inj) {
                inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
            }
        }
        __syncthreads();
        if (tid == 0) __hip_atomic_store(&tctr[tt[u]], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if constexpr (TL) {
        unsigned fl = 0;
        for (int u = 0; u < nt_here; ++u) fl |= s_last[u] ? (1u << u) : 0u;
        hc_tl_end<TL>(0, fl);
    }
}
/* fn4 BI (hc_readv bit 9): form G's per-row norm scales once a (stream, 16-row group), for G16p's PRE form -- the same
 * thread mapping (ten elements a thread in order), the wave sum, the waves in order, the same __frsqrt_rn. */
__global__ __launch_bounds__(kThreads)
void hc_g_scale_kernel(const unsigned short* __restrict__ h, float* __restrict__ scaleout, long hrow, float eps, long rows) { R4D_IKA_ENTRY();
    __shared__ float s_part[kWaves][16];
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int c = (int)blockIdx.x;
    const long r0 = (long)blockIdx.y * 16;
    const int  rr = (int)(rows - r0 < 16 ? rows - r0 : 16);
    h += r0 * hrow;
    for (int r = 0; r < rr; ++r) {
        const unsigned short* hr = h + (long)r * hrow + (long)c * kHcGN;
        uint32_t hv[kHcGPer];
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) hv[p] = bfw(hr + tid + (long)p * kThreads);
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    __syncthreads();
    if (tid < rr) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        scaleout[(r0 + tid) * kHcMax + c] = __frsqrt_rn(ss / (float)kHcGN + eps);
    }
}
/* qfn-on-ds lever HCX (Qwen loop round 34): the chained twins of bit 9's two launches (the scale kernel's body unchanged between
 * the wait and the done), so bit 9 is taken under `chain` too -- BEST runs every decode read chained (RADIANCE_FN4_CHAIN=1), where
 * the bit-9 branch required !chain and never ran: stk3's 'with chains on its gain is gone' read an unengaged arm. */
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_g_scale(const unsigned short* __restrict__ h, float* __restrict__ scaleout, long hrow, float eps, long rows) {
    r4d_chain_wait();
    __shared__ float s_part[kWaves][16];
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int c = (int)blockIdx.x;
    const long r0 = (long)blockIdx.y * 16;
    const int  rr = (int)(rows - r0 < 16 ? rows - r0 : 16);
    h += r0 * hrow;
    for (int r = 0; r < rr; ++r) {
        const unsigned short* hr = h + (long)r * hrow + (long)c * kHcGN;
        uint32_t hv[kHcGPer];
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) hv[p] = bfw(hr + tid + (long)p * kThreads);
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    __syncthreads();
    if (tid < rr) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        scaleout[(r0 + tid) * kHcMax + c] = __frsqrt_rn(ss / (float)kHcGN + eps);
    }
    r4d_chain_done();
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_read_g16pp_down(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                 const unsigned char* __restrict__ downv, long dld,
                                 const unsigned short* __restrict__ injw,
                                 unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                 float* __restrict__ scaleout, float* __restrict__ part,
                                 unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                 float eps, float wadd, int ntd, long rows) {
    hc_read_g16p_down_body<RG, true, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                           hrow, irow, eps, wadd, ntd, rows);
    r4d_chain_done();
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16pp_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const unsigned char* __restrict__ downv, long dld,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ scaleout, float* __restrict__ part,
                               unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                               float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                            hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16q_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                              const unsigned char* __restrict__ downv, long dld,
                              const unsigned short* __restrict__ injw,
                              unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                              float* __restrict__ scaleout, float* __restrict__ part,
                              unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                              float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, false, 4>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                                hrow, irow, eps, wadd, ntd, rows);
}
/* qfn-on-ds lever HCO (RADIANCE_FN4_HC_OCC bit 1): A' G16p with the register budget of 8 waves a SIMD (<= 192 VGPRs: 4 blocks a WGP
 * resident instead of 3 at 194; LDS 27,208 B x 4 fits). The same body and arithmetic: every output byte is
 * hc_read_g16p_down_kernel<16>'s. R6 (hctl1): at 64 / 128 rows A' runs 2.2 / 4.1 rounds of ~10-13 us blocks at 3 a WGP. */
template <int RG>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void hc_read_g16p_down_o_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                const unsigned char* __restrict__ downv, long dld,
                                const unsigned short* __restrict__ injw,
                                unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                float* __restrict__ scaleout, float* __restrict__ part,
                                unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                      hrow, irow, eps, wadd, ntd, rows);
}
/* qfn-on-ds lever HCO bit 4: A' with the norm rows' loads ahead (NP), at today's budget (np) or with bit 1's (onp); G16 np */
#define HC_G16_ARGS_DECL const unsigned short* __restrict__ h, const float* __restrict__ w,                              \
                         const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,     \
                         unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,                            \
                         float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr, long lr, \
                         long hrow, long irow, float eps, float wadd, int ntd, long rows
#define HC_G16_ARGS h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps, wadd, ntd, rows
template <int RG>
__global__ __launch_bounds__(kThreads) void hc_read_g16p_down_np_kernel(HC_G16_ARGS_DECL) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, false, 2, false, true>(HC_G16_ARGS);
}
template <int RG>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_read_g16p_down_onp_kernel(HC_G16_ARGS_DECL) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, false, 2, false, true>(HC_G16_ARGS);
}
template <int RG>
__global__ __launch_bounds__(kThreads) void hc_read_g16_down_np_kernel(HC_G16_ARGS_DECL) { R4D_IKA_ENTRY();
    hc_read_g16_down_body<RG, false, false, true>(HC_G16_ARGS);
}
#undef HC_G16_ARGS
#undef HC_G16_ARGS_DECL
/* qfn-on-ds Q17 (bench only, r4d_hc_tl): A' G16 / G16p with the phase timeline, region 0 */
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16p_down_tl_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                 const unsigned char* __restrict__ downv, long dld,
                                 const unsigned short* __restrict__ injw,
                                 unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                 float* __restrict__ scaleout, float* __restrict__ part,
                                 unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                 float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    asm volatile("" ::: "v193");
    hc_read_g16p_down_body<RG, false, false, 2, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                                      hrow, irow, eps, wadd, ntd, rows);
}
/* qfn-on-ds Q17 / HCO (bench only): the timelines of HCO's A' instances at their budgets -- bit 1 (o: <= 192 VGPRs), bit 4 G16p
 * (np: 191 untimed -> held <= 192) and G16 (np: 126 untimed -> held in the 121-144 granule by a clobber of v125) */
template <int RG>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void hc_read_g16p_down_tl_o_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                   const unsigned char* __restrict__ downv, long dld,
                                   const unsigned short* __restrict__ injw,
                                   unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                   float* __restrict__ scaleout, float* __restrict__ part,
                                   unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                   float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, false, 2, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                                      hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8)))
void hc_read_g16p_down_tl_np_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                    const unsigned char* __restrict__ downv, long dld,
                                    const unsigned short* __restrict__ injw,
                                    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                    float* __restrict__ scaleout, float* __restrict__ part,
                                    unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                    float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false, false, 2, true, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                                            hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16_down_tl_np_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                   const unsigned char* __restrict__ downv, long dld,
                                   const unsigned short* __restrict__ injw,
                                   unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                   float* __restrict__ scaleout, float* __restrict__ part,
                                   unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                   float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    asm volatile("" ::: "v125");
    hc_read_g16_down_body<RG, false, true, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                                 hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16_down_tl_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                const unsigned char* __restrict__ downv, long dld,
                                const unsigned short* __restrict__ injw,
                                unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                float* __restrict__ scaleout, float* __restrict__ part,
                                unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    asm volatile("" ::: "v129");
    hc_read_g16_down_body<RG, false, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                           hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16p_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                              const unsigned char* __restrict__ downv, long dld,
                              const unsigned short* __restrict__ injw,
                              unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                              float* __restrict__ scaleout, float* __restrict__ part,
                              unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                              float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16p_down_body<RG, false>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                      hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_read_g16p_down(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                const unsigned char* __restrict__ downv, long dld,
                                const unsigned short* __restrict__ injw,
                                unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                float* __restrict__ scaleout, float* __restrict__ part,
                                unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                                float eps, float wadd, int ntd, long rows) {
    hc_read_g16p_down_body<RG, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                     hrow, irow, eps, wadd, ntd, rows);
    r4d_chain_done();
}

/* qfn-on-ds lever HCX (Qwen loop round 34, QUEUE Q56; RADIANCE_FN4_HC_X = NTS, read once): kernel A' with NTS 16-column W_down
 * tiles a block (4, 5 or 10; the inject tile keeps a block of its own), the h side built ONCE a block and kept in registers while
 * W_down streams tile by tile (tile u + 1's loads in flight during tile u's WMMAs). G16p builds the same 16-row group's N slice in
 * every one of its 11 blocks a (stream, group) and reads its h twice there (norm, N): at 128 rows ~56 MB of h a read beside ~26 MB
 * of W (hctl1: warm 87.8 us ~ cold 96.6 us whole read = L2 traffic, not DRAM). Here a (stream, group) runs 20 / NTS + 1 blocks:
 * h ~26 / 21 / 13 MB a read at NTS 4 / 5 / 10. Per tile the arithmetic is G16p's word for word (each wave's 10-chunk K chain
 * over its 320-wide slice with the same group-scale folds, the waves' partials summed 0..7 ascending from 0, the streams' by the
 * tile's last block 0..3 ascending; the norm = G16p's loop), so every output byte is G16p's = G16's = form G's at every height:
 * no reference change, and a floor (RADIANCE_FN4_HC_X_MIN) moves no answer. */
/* qfn-on-ds round 39 (QUEUE Q70, bench only): AB = an UPPER-BOUND ablation of the served HXS + LE A' (wrong bytes, timing only; 0 in
 * every engine instance = no instruction changes): bit 1 = N's fragments are h's raw words (no norm weight load, scale multiply or
 * bf16 rounding: the N build's VALU removed), bit 2 = W_down's e4m3 words go into the WMMA as raw bf16 bits (no e4m3 -> bf16
 * conversion). r4d_hc_ab picks them for r4d_selftest --perfhcssb's HXT cells. */
/* qfn-on-ds lever HRF (Qwen loop round 44): TK = the block's (x, y) come from the caller (tkx, tky: hc_read_hrf's ticket) instead of
 * blockIdx; false in every other instance (the same code). */
template <int RG, bool CH, int NTS, bool PRE = false, bool TL = false, bool NPX = false, int LB = 0, int AB = 0, bool TK = false>
__device__ __forceinline__ void hc_read_g16x_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows, int tkx = 0, int tky = 0) {
    __shared__ float sW_s[TK ? 1 : kHcGN];
    __shared__ float s_red_s[TK ? 1 : 2][kWaves][16][16];
    __shared__ float s_part_s[TK ? 1 : kWaves][RG];
    __shared__ float s_scale_s[TK ? 1 : RG];
    __shared__ unsigned s_last_s[TK ? 1 : NTS];
    /* lever HRF: a TK instance's arrays in the dynamic LDS (kHrfA*) */
    static_assert(!TK || (RG == 16 && NTS <= 16 && kWaves == 8 && kHcGN == 2560), "lever HRF's A' layout");
    float* const sW = TK ? (float*)hc_hrf_dyn : sW_s;
    float (*const s_red)[kWaves][16][16] = TK ? (float (*)[kWaves][16][16])(hc_hrf_dyn + kHrfARed) : s_red_s;
    float (*const s_part)[RG] = TK ? (float (*)[RG])(hc_hrf_dyn + kHrfAPart) : s_part_s;
    float* const s_scale = TK ? (float*)(hc_hrf_dyn + kHrfAScale) : s_scale_s;
    unsigned* const s_last = TK ? (unsigned*)(hc_hrf_dyn + kHrfALast) : s_last_s;
    constexpr int  hc = 4;
    constexpr long HN = hc * kHcGN;
    constexpr long NG = HN / r4d_hc8::kDownGroup;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    hc_tl_put<TL>(0, 0);
    const int pb = TK ? tkx / hc : (int)blockIdx.x / hc, c = TK ? tkx % hc : (int)blockIdx.x % hc;
    const int nsets = ntd / NTS;
    const bool itile = pb == nsets;
    const int nt_here = itile ? 1 : NTS;
    const long r0 = TK ? (long)tky * RG : (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    part += (TK ? (long)tky : (long)blockIdx.y) * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (TK ? (long)tky : (long)blockIdx.y) * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * kHcGN + (long)wave * kHcGSlice;
    const long kl = kslice + 16 * hh;
    const long g0 = kslice / r4d_hc8::kDownGroup;
    auto tile_of = [&](int u) -> int { return itile ? ntd : NTS * pb + u; };

    /* ---- constant operands, before the chain wait: the first kHcXRing - 1 W_down chunks of tile 0 + its group scales (W_down
     * then streams as a ring of kHcXRing chunks, chunk t + kHcXRing - 1 loaded while chunk t's WMMAs run: ~24 VGPRs instead of a
     * tile's 40 x 2), or the inject rows' first half; sW */
    constexpr int NC = kHcGChunks, TOT = NTS * NC, RING = kHcXRing;
    uint4 wr[RING];
    float wsb[2][3];
#pragma unroll
    for (int b = 0; b < 2; ++b) wsb[b][0] = wsb[b][1] = wsb[b][2] = 0.0f;
    /* lever XLB bit 2 (qfn-on-ds round 38; RADIANCE_FN4_HC_X_LB & 2): the group scales as one array per tile parity instead of wsb[2][3].
     * The fold's wsb[u & 1][gi] (gi a runtime group index) is lowered as ONE six-way select over both tiles' scales (ISA of the served HXS
     * kernel: v_cndmask over all six) -- and tile u + 1's three scales are loaded at tile u's chunk 5 with its chunk 0, so the select
     * waits s_wait_loadcnt 0x0 there: every tile drains the whole W_down ring mid-tile. Per parity, a tile's fold selects among its own
     * three, loaded a tile earlier; the same value into the same fmaf: the same bytes. */
    float wse[3] = { 0.0f, 0.0f, 0.0f }, wso[3] = { 0.0f, 0.0f, 0.0f };
    auto wsc = [&](int u, int gi) -> float {
        if constexpr ((LB & 2) != 0) return (u & 1) ? wso[gi] : wse[gi];
        else return wsb[u & 1][gi];
    };
    auto ld_chunk = [&](int t) {
        const int u = t / NC, j = t % NC;
        long k = (long)tile_of(u) * kHcGTile + col;
        if (k >= lr) k = lr - 1;
        const unsigned char* row = downv + k * dld;
        wr[t % RING] = *(const uint4*)(row + kl + 32 * j);
        if (j == 0) {
            const float* sr = (const float*)(row + HN);
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                if constexpr ((LB & 2) != 0) {
                    const float v = sr[g0 + i < NG ? g0 + i : NG - 1];
                    if (u & 1) wso[i] = v; else wse[i] = v;
                } else {
                    wsb[u & 1][i] = sr[g0 + i < NG ? g0 + i : NG - 1];
                }
            }
        }
    };
    const unsigned short* irw = injw + (long)(col < hc ? col : hc - 1) * HN;
    uint4 wi[kHcGChunks];
    /* lever HCO2 (qfn-on-ds round 40, QUEUE Q73; LB bit 4, the 8-waves-a-SIMD instances only): the inject block's first-half rows
     * are loaded after the N build, beside the second half's, instead of here -- held across the chain wait and the N build they
     * are 40 VGPRs beside the ring's 20 (the allocator keeps both branches' arrays live), and at the 192-VGPR budget they went to
     * scratch (census r40: 56 VGPRs spilled, 116 B a lane). The same values into the same WMMAs in the same order: the same bytes. */
    if (!itile) {
#pragma unroll
        for (int t = 0; t < RING - 1 && t < TOT; ++t) ld_chunk(t);
    } else if constexpr ((LB & 4) == 0) {
#pragma unroll
        for (int j = 0; j < kHcGChunks / 2; ++j) {
            wi[2 * j]     = *(const uint4*)(irw + kl + 32 * j);
            wi[2 * j + 1] = *(const uint4*)(irw + kl + 32 * j + 8);
        }
    }
#pragma unroll
    for (int p = 0; p < kHcGPer; ++p) sW[tid + p * kThreads] = w[(long)c * kHcGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm: G16p's loop (= form G's sums); PRE (hc_readv bit 9): already in scaleout, from hc_g_scale_kernel's
     * same sums (G16pp's read) */
    if constexpr (PRE) {
        if (tid < RG) s_scale[tid] = scaleout[(long)(tid < rr ? tid : rr - 1) * kHcMax + c];
        __syncthreads();
        hc_tl_put<TL>(0, 1);
        hc_tl_put<TL>(0, 2);
    } else {
    /* NPX (qfn-on-ds round 35, RADIANCE_FN4_HC_X_NP / the bench's arm): the same rows' sums with their loads four rows ahead
     * (hc_g_norm_rows_np, lever HCO bit 4's helper), AFTER the chain wait so h is the predecessor's -- the same expression in the
     * same order a row, only when the loads are issued moves */
    if constexpr (NPX) {
        hc_g_norm_rows_np<RG, 4>(h, hrow, c, rr, tid, lane, wave, s_part);
    } else {
    for (int r = 0; r < RG; ++r) {
        const unsigned short* hr = h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * kHcGN;
        uint32_t hv[kHcGPer];
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) hv[p] = bfw(hr + tid + (long)p * kThreads);
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kHcGPer; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    }
    __syncthreads();
    hc_tl_put<TL>(0, 1);
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)kHcGN + eps);
        if (pb == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    __syncthreads();
    hc_tl_put<TL>(0, 2);
    }

    const int  rowl = col < rr ? col : rr - 1;
    const float scl = s_scale[rowl];
    const long e0 = kl - (long)c * kHcGN;
    const unsigned short* hrw = h + (long)rowl * hrow + (long)c * kHcGN;
    auto nb8 = [&](long e) -> uint4 {
        const uint4 hq = *(const uint4*)(hrw + e);
        const uint32_t hw[4] = { hq.x, hq.y, hq.z, hq.w };
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned short n0 = f2bf(bfw_f(hw[q] & 0xffffu) * scl * (sW[e + 2 * q] + wadd));
            const unsigned short n1 = f2bf(bfw_f(hw[q] >> 16) * scl * (sW[e + 2 * q + 1] + wadd));
            o[q] = (uint32_t)n0 | ((uint32_t)n1 << 16);
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    };
    /* ---- N once a block: this wave's 16 rows x 320 slice as WMMA A fragments (80 VGPRs) */
    v8bf A0[kHcGChunks], A1[kHcGChunks];
#pragma unroll
    for (int j = 0; j < kHcGChunks; ++j) {
        if constexpr ((AB & 1) != 0) {   /* ablation (bench only): raw h words, no N arithmetic */
            const uint4 a0 = *(const uint4*)(hrw + e0 + 32 * j);
            const uint4 a1 = *(const uint4*)(hrw + e0 + 32 * j + 8);
            A0[j] = hcg_v8bf(a0.x, a0.y, a0.z, a0.w);
            A1[j] = hcg_v8bf(a1.x, a1.y, a1.z, a1.w);
        } else {
        const uint4 a0 = nb8(e0 + 32 * j);
        const uint4 a1 = nb8(e0 + 32 * j + 8);
        A0[j] = hcg_v8bf(a0.x, a0.y, a0.z, a0.w);
        A1[j] = hcg_v8bf(a1.x, a1.y, a1.z, a1.w);
        }
    }
    const long pstride = (long)RG * kHcGTile;
    /* the waves' partials of tile u (s_red[u & 1]) in ascending wave order into the tile's stream slot */
    auto put_part = [&](int u) {
        if (tid < RG * kHcGTile) {
            const int r = tid / kHcGTile, n = tid % kHcGTile;
            float v = 0.0f;
            for (int k = 0; k < kWaves; ++k) v += s_red[u & 1][k][n][r];
            part[(long)tile_of(u) * hc * pstride + (long)c * pstride + r * kHcGTile + n] = v;
        }
    };
    if (!itile) {
#pragma unroll
        for (int u = 0; u < NTS; ++u) {
            v8f D = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float P[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) P[e] = 0.0f;
            int gi = 0;
#pragma unroll
            for (int j = 0; j < kHcGChunks; ++j) {
                const int t = u * NC + j;
                if (t + RING - 1 < TOT) ld_chunk(t + RING - 1);
                const int g = (int)((kslice + 32 * j) / r4d_hc8::kDownGroup - g0);
                if (g != gi) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { P[e] = fmaf(D[e], wsc(u, gi), P[e]); D[e] = 0.0f; }
                    gi = g;
                }
                const uint4 wq = wr[t % RING];
                if constexpr ((AB & 2) != 0) {   /* ablation (bench only): no e4m3 -> bf16 conversion */
                    D = mma(A0[j], hcg_v8bf(wq.x, wq.y, wq.z, wq.w), D);
                    D = mma(A1[j], hcg_v8bf(wq.x, wq.y, wq.z, wq.w), D);   /* the same quad: no moves */
                } else {
                D = mma(A0[j], hcg_e4m3_v8bf(wq.x, wq.y), D);
                D = mma(A1[j], hcg_e4m3_v8bf(wq.z, wq.w), D);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) P[e] = fmaf(D[e], wsc(u, gi), P[e]);
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[u & 1][wave][col][8 * hh + e] = P[e];
            /* lever XLB (qfn-on-ds round 38, QUEUE Q67; RADIANCE_FN4_HC_X_LB=1): this barrier publishes s_red (LDS) only -- put_part
             * reads it, writes `part` with no fence (the block's one __threadfence follows the loop) and tile u + 2 writes s_red[u & 1]
             * after tile u + 1's barrier -- so an LDS-only barrier is enough, and it leaves the ring's next-tile W_down chunks in
             * flight (__syncthreads = an all-space fence: s_wait_loadcnt 0 here, a drained ring at each of the NTS - 1 boundaries).
             * The same loads, WMMAs and sums in the same order: the same bytes. */
            if constexpr ((LB & 1) != 0) hc_lds_barrier(); else __syncthreads();
            if (u == 0) hc_tl_put<TL>(0, 3);
            put_part(u);
        }
    } else {
        /* the inject tile: G16p's itile chain (bf16 gains, two halves of the slice's rows) */
        v8f D = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1 || (LB & 4) != 0) {
#pragma unroll
                for (int j = 0; j < kHcGChunks / 2; ++j) {
                    const long o = kl + 32 * (j + half * (kHcGChunks / 2));
                    wi[2 * j]     = *(const uint4*)(irw + o);
                    wi[2 * j + 1] = *(const uint4*)(irw + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kHcGChunks / 2; ++j) {
                const int jj = j + half * (kHcGChunks / 2);
                D = mma(A0[jj], hcg_v8bf(wi[2 * j].x, wi[2 * j].y, wi[2 * j].z, wi[2 * j].w), D);
                D = mma(A1[jj], hcg_v8bf(wi[2 * j + 1].x, wi[2 * j + 1].y, wi[2 * j + 1].z, wi[2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[0][wave][col][8 * hh + e] = D[e];
        __syncthreads();
        hc_tl_put<TL>(0, 3);
        put_part(0);
    }
    __threadfence();
    __syncthreads();
    hc_tl_put<TL>(0, 4);
    if (tid == 0)
        for (int u = 0; u < nt_here; ++u)
            s_last[u] = __hip_atomic_fetch_add(&tctr[tile_of(u)], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == (unsigned)hc;
    __syncthreads();
    unsigned tl_fl = 0;
    for (int u = 0; u < nt_here; ++u) {
        if (!s_last[u]) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int tu = tile_of(u);
        const float* const pt = part + (long)tu * hc * pstride;
        if (tid < RG * kHcGTile) {
            const int r = tid / kHcGTile, n = tid % kHcGTile;
            const float* pp = pt + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            const float inv_hc = 1.0f / (float)hc;
            if (r >= rr) {
            } else if (!itile) {
                const long k = (long)tu * kHcGTile + n;
                if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
            } else if (n < hc && inj) {
                inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
            }
        }
        __syncthreads();
        if (tid == 0) __hip_atomic_store(&tctr[tu], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        tl_fl = 1u;
    }
    hc_tl_end<TL>(0, tl_fl);
    (void)tl_fl;
}
#define HC_G16X_DECL const unsigned short* __restrict__ h, const float* __restrict__ w,                               \
                     const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,      \
                     unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,                             \
                     float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr, long lr,  \
                     long hrow, long irow, float eps, float wadd, int ntd, long rows
#define HC_G16X_ARGS h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps, wadd, ntd, rows
template <int RG, int NTS, bool PRE = false, bool NPX = false, int LB = 0>
__global__ __launch_bounds__(kThreads) void hc_read_g16x_down_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, PRE, false, NPX, LB>(HC_G16X_ARGS);
}
template <int RG, int NTS, bool PRE = false, bool NPX = false, int LB = 0>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_read_g16x_down(HC_G16X_DECL) {
    hc_read_g16x_down_body<RG, true, NTS, PRE, false, NPX, LB>(HC_G16X_ARGS);
    r4d_chain_done();
}
/* qfn-on-ds round 35 (bench only, r4d_hc_tl): HCX with the phase timeline, region 0 -- stamps after the norm's two barriers, tile 0's
 * barrier, the partials' fence + barrier, and the end (flag = this block finished a tile) */
template <int RG, int NTS, bool NPX = false>
__global__ __launch_bounds__(kThreads) void hc_read_g16x_down_tl_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, false, true, NPX>(HC_G16X_ARGS);
}
/* qfn-on-ds round 39 (QUEUE Q70, bench only, r4d_hc_tl / r4d_hc_ab): the served HXS + LE A' (PRE, LB) with the phase timeline
 * (words 0 start, 1 = 2 the scales read, 3 tile 0's barrier, 4 the partials' fence + barrier, 5 end), and its ablation copies AB */
template <int RG, int NTS, int LB>
__global__ __launch_bounds__(kThreads) void hc_read_g16x_down_tlp_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, true, true, false, LB>(HC_G16X_ARGS);
}
template <int RG, int NTS, int LB, int AB>
__global__ __launch_bounds__(kThreads) void hc_read_g16x_down_ab_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, true, false, false, LB, AB>(HC_G16X_ARGS);
}
/* qfn-on-ds lever HCO2 (Qwen loop round 40, QUEUE Q73; RADIANCE_FN4_HC_OCC bit 8): the served HXS + LE A' (PRE, LB) with the register
 * budget of 8 waves a SIMD (<= 192 VGPRs: 4 blocks a WGP instead of the 3 its 221 VGPRs allow; LDS 26,704 B x 4 fits 128 KB). The same
 * body and arithmetic in the same order (only the allocation moves): every output byte is hc_read_g16x_down_kernel<RG, NTS, true,
 * false, LB>'s. Why (slot t2): at 128 rows cold A''s span is 36.94 us at 2 blocks a WGP and 23.28 at 3 (+1 block = 1.59x). Plain,
 * chained (the engine's) and TL (the bench's timeline) instances; served with LB 7 = XLB's 3 + bit 4 (the inject block's rows loaded
 * after the N build: without it the budget spilled 56 VGPRs to scratch). */
template <int RG, int NTS, int LB>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_read_g16x_down_o_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, true, false, false, LB>(HC_G16X_ARGS);
}
template <int RG, int NTS, int LB>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void r4dchain_hc_read_g16x_down_o(HC_G16X_DECL) {
    hc_read_g16x_down_body<RG, true, NTS, true, false, false, LB>(HC_G16X_ARGS);
    r4d_chain_done();
}
template <int RG, int NTS, int LB>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 8))) void hc_read_g16x_down_tlpo_kernel(HC_G16X_DECL) { R4D_IKA_ENTRY();
    hc_read_g16x_down_body<RG, false, NTS, true, true, false, LB>(HC_G16X_ARGS);
}

template <int RG>
__global__ __launch_bounds__(kThreads)
void hc_read_g16_down_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                             const unsigned char* __restrict__ downv, long dld,
                             const unsigned short* __restrict__ injw,
                             unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                             float* __restrict__ scaleout, float* __restrict__ part,
                             unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                             float eps, float wadd, int ntd, long rows) { R4D_IKA_ENTRY();
    hc_read_g16_down_body<RG, false>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                     hrow, irow, eps, wadd, ntd, rows);
}
template <int RG>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_read_g16_down(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const unsigned char* __restrict__ downv, long dld,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ scaleout, float* __restrict__ part,
                               unsigned int* __restrict__ tctr, long lr, long hrow, long irow,
                               float eps, float wadd, int ntd, long rows) {
    hc_read_g16_down_body<RG, true>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr,
                                    hrow, irow, eps, wadd, ntd, rows);
    r4d_chain_done();
}


/* ============================================================== lever HRF: the HXS read's A' and B3X as one grid, a row group at a time
 *
 * qfn-on-ds lever HRF (Qwen loop round 44; RADIANCE_FN4_HC_RF = the row floor, fn4 switch hc_rf): the served bi_dec read from 32 rows is
 * two launches -- kernel A' (HXS: hc_read_g16x_down, 24 blocks a 16-row group) and kernel B3X (B3D: hc_up_wx, 20 blocks a group) -- with
 * the kernel boundary as the barrier between them. But B3X's blocks of row group g read only group g's `d` (and the write's scales, `h`
 * and the weights, all ready before the read starts): nothing of the other groups. pbs1's stamps (c32, 128 rows): A' 37.1 us after its
 * predecessor, then B3X 19.6 us after A''s last block; A''s 192 blocks run 2.6 rounds of 96 slots, so the last round's slots idle while
 * its last blocks finish, and B3X's 160 blocks start only after that (slot t1: 5.1 us between A''s last block and B3X's first unchained).
 * Here one launch holds both: a block's role comes from a ticket (lever F's rule: every A' ticket is handed out before any B3X ticket, so
 * the blocks a B3X block waits for are resident -- no deadlock, no co-residency assumed), A' tickets in group order, and a B3X block of
 * group g waits only for group g's 24 A' blocks (hc_hrf_wait), so the first groups' up products run in the slots A''s last round leaves.
 * Each block runs the served body word for word (hc_read_g16x_down_body<16, 4, PRE, LB 3>, hc_up_wx_body<16, E, PD 8>) on its ticket's
 * (x, y): every output byte is the two launches'. The chained form waits for its predecessor before the ticket (a ticket never races a
 * previous launch's reset); the last block to finish clears the counters (one stream: launches never overlap past the chain). */
__device__ __forceinline__ void hc_hrf_wait(const unsigned int* __restrict__ gw, unsigned gwn) {
    if (threadIdx.x == 0) {
        const unsigned long t0 = wall_clock64();
        /* relaxed while polling, acquired once after (as hc_role_wait) */
        while (__hip_atomic_load(gw, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gwn) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();   /* 0.5 s: a counter fault, never a stale `d` */
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");   /* every wave: a workgroup's waves can sit on both CUs of a WGP */
}
#define HC_HRF_DECL const unsigned short* __restrict__ h, const float* __restrict__ w,                                   \
                    const unsigned char* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,          \
                    unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj, float* __restrict__ scale,     \
                    float* __restrict__ part, unsigned int* __restrict__ tctr, long lr, long hrow, long irow, float eps, \
                    float wadd, int ntd, long rows, const unsigned char* __restrict__ upv, long uld,                    \
                    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,              \
                    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ qctr, long n,   \
                    long xrow, long qrow, long srow, long rqrow, long rsrow, unsigned int* __restrict__ hrf,            \
                    unsigned na, unsigned gxa, unsigned gxb, unsigned nag, unsigned tot
#define HC_HRF_ARGS h, w, downv, dld, injw, dbuf, inj, scale, part, tctr, lr, hrow, irow, eps, wadd, ntd, rows, upv, uld, x, q, qs, rq, \
                    rqs, qctr, n, xrow, qrow, srow, rqrow, rsrow, hrf, na, gxa, gxb, nag, tot
template <bool I8, bool CH>
__device__ __forceinline__ void hc_read_hrf_body(HC_HRF_DECL) {
    if constexpr (CH) r4d_chain_wait();
    __shared__ unsigned s_tk;
    if (threadIdx.x == 0) s_tk = __hip_atomic_fetch_add(&hrf[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_tk;
    if (tk < na) {
        const int gy = (int)(tk / gxa), gx = (int)(tk % gxa);
        hc_read_g16x_down_body<16, false, 4, true, false, false, 3, 0, true>(h, w, downv, dld, injw, dbuf, inj, scale, part, tctr, lr,
                                                                          hrow, irow, eps, wadd, ntd, rows, gx, gy);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_fetch_add(&hrf[2 + gy], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - na;
        const int gy = (int)(b / gxb), gx = (int)(b % gxb);
        hc_up_wx_body<16, false, I8, false, true, 0, 8, true>(upv, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, qctr, rows, n, lr, hrow,
                                                               xrow, qrow, srow, rqrow, rsrow, wadd, gx, gy, &hrf[2 + gy], nag);
    }
    __syncthreads();
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(&hrf[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u == tot) {
        const unsigned ng = (unsigned)((rows + 15) / 16);
        __hip_atomic_store(&hrf[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&hrf[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        for (unsigned g = 0; g < ng && g < kHcHrfGroups; ++g)
            __hip_atomic_store(&hrf[2 + g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}
template <bool I8>
__global__ __launch_bounds__(kThreads) void hc_read_hrf_kernel(HC_HRF_DECL) { R4D_IKA_ENTRY();
    hc_read_hrf_body<I8, false>(HC_HRF_ARGS);
}
template <bool I8>
__global__ __launch_bounds__(kThreads) void r4dchain_hc_read_hrf(HC_HRF_DECL) {
    hc_read_hrf_body<I8, true>(HC_HRF_ARGS);
    r4d_chain_done();
}

/* ============================================================== hc_read, A and B in one grid
 *
 * At decode, kernel A is mostly latency (its norm prologue and the L2 round trips around
 * its dots) with memory idle meanwhile, and kernel B cannot ask for W_up until A has ended. Run
 * together, B's 3.4 MB of W_up is read while A's prologue waits, and B's work after it is short.
 *
 * Roles are handed out by ticket, not block index: a block's first act is an atomic increment of
 * sync[0], and tickets below `na` run kernel A's body (then add one to sync[1]), the rest kernel
 * B's. A B block loads its W_up rows, then waits for sync[1] to reach `na`. Every block holding a
 * smaller ticket has already started, so the blocks it waits on are resident and finish whatever
 * the waiters do: no co-residency is assumed and none can deadlock. The last B block past the
 * wait clears the three counters for the next launch on this stream (stream order publishes it).
 * A wait that runs past half a second traps rather than hang the card or read a stale `d`; it
 * cannot happen with the counters in order.
 *
 * Bit-identical to the two launches: the same bodies, the same per-block work. */
template <int RG, bool I8, int RPT, int HCP, int PER>
__device__ __forceinline__ void hc_read_fused_kernel_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj,
                          float* __restrict__ scale, long ta, long irow, float eps,
                          const void* __restrict__ upv, long uld,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long rows, long n, int hc, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd,
                          unsigned int* __restrict__ sync,
                          unsigned na, unsigned gxa, unsigned gxb, unsigned nb_all) {
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < na) {
        hc_read_a_body<true, HCP, PER>(h, w, downv, dld, injw, dbuf, inj, scale, rows, n, hc, lr,
                                       ta, hrow, irow, eps, wadd, tk % gxa, tk / gxa, gxa - 1u);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const unsigned b = tk - na;
    hc_up_mix_body<RG, true, I8, RPT, true>(upv, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr,
                                            rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow,
                                            wadd, b % gxb, b / gxb, sync, na, nb_all);
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
template <int RG, bool I8, int RPT, int HCP, int PER>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(9, 9)))
void hc_read_fused_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj,
                          float* __restrict__ scale, long ta, long irow, float eps,
                          const void* __restrict__ upv, long uld,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long rows, long n, int hc, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd,
                          unsigned int* __restrict__ sync,
                          unsigned na, unsigned gxa, unsigned gxb, unsigned nb_all) { R4D_IKA_ENTRY();
    hc_read_fused_kernel_body<RG, I8, RPT, HCP, PER>(h, w, downv, dld, injw, dbuf, inj, scale, ta, irow, eps, upv, uld, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, sync, na, gxa, gxb, nb_all);
}
template <int RG, bool I8, int RPT, int HCP, int PER>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(9, 9)))
void r4dchain_hc_read_fused(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj,
                          float* __restrict__ scale, long ta, long irow, float eps,
                          const void* __restrict__ upv, long uld,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long rows, long n, int hc, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd,
                          unsigned int* __restrict__ sync,
                          unsigned na, unsigned gxa, unsigned gxb, unsigned nb_all) {
    r4d_chain_wait();
    hc_read_fused_kernel_body<RG, I8, RPT, HCP, PER>(h, w, downv, dld, injw, dbuf, inj, scale, ta, irow, eps, upv, uld, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, sync, na, gxa, gxb, nb_all);
    r4d_chain_done();
}

/* Row group size: the row count, up to eight. RG is a template parameter so `acc[RG]` stays in
 * registers. Every size from 1 to 8 is instantiated, so up to eight rows read the weight once
 * (a five-row verify split 4 + 1 would read W_up twice). Output bytes do not depend on RG.
 *
 * LDS bounds it: RG rows of `d` are RG*lr floats beside 4 KiB of staging, so a wide low rank gets
 * the largest group that fits rather than a launch failure. */
static inline long hc_up_rg(long long rows, long long lr) {
    constexpr long kLdsCap = 60 * 1024;          /* leave the 4 KiB of staging slots room */
    long rg = rows < 8 ? (rows > 1 ? (long)rows : 1) : 8;
    while (rg > 1 && (long long)rg * lr * (long long)sizeof(float) > kLdsCap) --rg;
    return rg;
}

static inline int hc_up_launch(const RadTensor* up, long uld, bool f8, const unsigned short* dbuf,
                               unsigned short* ubuf, long long rows, long long HN, long long lr,
                               RadStream stream) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)((HN + kUpRows - 1) / kUpRows),
                    (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UP1_CASE(RG_, F8_)                                                                    \
    emit_rc = R4D_EMIT(stream, (hc_up_kernel<RG_, F8_>), grid, dim3(kThreads), lds, upp, uld,    \
                       dbuf, ubuf, (long)rows, (long)HN, (long)lr)
    switch (rg) {
        case 8:  if (f8) HC_UP1_CASE(8, true); else HC_UP1_CASE(8, false); break;
        case 7:  if (f8) HC_UP1_CASE(7, true); else HC_UP1_CASE(7, false); break;
        case 6:  if (f8) HC_UP1_CASE(6, true); else HC_UP1_CASE(6, false); break;
        case 5:  if (f8) HC_UP1_CASE(5, true); else HC_UP1_CASE(5, false); break;
        case 4:  if (f8) HC_UP1_CASE(4, true); else HC_UP1_CASE(4, false); break;
        case 3:  if (f8) HC_UP1_CASE(3, true); else HC_UP1_CASE(3, false); break;
        case 2:  if (f8) HC_UP1_CASE(2, true); else HC_UP1_CASE(2, false); break;
        default: if (f8) HC_UP1_CASE(1, true); else HC_UP1_CASE(1, false); break;
    }
#undef HC_UP1_CASE
    return emit_rc;
}

/* Rows of W_up a thread (hc_up_mix_kernel's RPT), where the wider workgroup's channels
 * still divide a scale group and the width. Two: at Flash-Next's shape (cold caches, the fused
 * form at one, two and four rows) two beats one at every row count, and four runs past the
 * register budget and loses to two. */
constexpr int kUpRpt = 2;
static inline int hc_up_rpt(bool f8, int hc, long n) {
    int rpt = f8 ? kUpRpt : 1;
    while (rpt > 1 && ((kUpRows * rpt) % hc || kUpTB % ((kUpRows * rpt) / hc) ||
                       n % ((kUpRows * rpt) / hc)))
        rpt >>= 1;
    return rpt;
}

/* ============================================================== the two-grid decode kernels
 *
 * hc_read's decode path as two launches: kernel A, then the up-mix kernel in a second launch, and
 * the tiled up-mix with its K passes unpipelined. r4d_hc_read_pin_decode(1) selects them, so
 * r4d_selftest can compare the served forms against them byte for byte and --perfhc can time both
 * from one build. They are the reference for that comparison; keep them as they are. */
static int g_hc_decode_form = 0;

template <bool F8>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(F8 ? 9 : 1, F8 ? 9 : 16)))
void hc_read_a_2grid_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const void* __restrict__ downv, long dld,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd) { R4D_IKA_ENTRY();
    extern __shared__ unsigned short sN[];          /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long kPer = kWave * 8;

    const long r  = blockIdx.y;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    /* The inject gains get a block of their own for load balance. With ta = kWaves every wave does
     * one dot over HN; adding the gains to a column-owning block would give its waves a second
     * one, and that slowest block would set the kernel's duration. So the grid is one wider and
     * the last block owns no columns. */
    const bool pub = (blockIdx.x == gridDim.x - 1);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;
    const unsigned short* __restrict__ down = (const unsigned short*)downv;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. The E4M3 dot reads N in natural order, so only the bf16 form transposes. */
    const bool swz = !F8 && (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);

    /* ---- sums of squares, one stream at a time, straight from `h`. One stream at a time keeps
     * the accumulator a scalar; an array indexed by runtime `hc` would live in scratch.
     *
     * This prologue is latency-bound, not traffic-bound: 20 KiB against the block's 320 KiB of
     * W_down, yet 6.7 of the kernel's 18.7 us at the decode grid, because ten dependent iterations
     * wait on loads with nothing else resident. Issuing kPreSs iterations' loads first turns eight
     * serial latencies into one, bit-identically. Wider loads (these bytes are served from the
     * 64 MB last-level cache, not DRAM), reading `h` once instead of twice, and deeper prefetch
     * were all measured as no gain. */
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long cb = (long)c * n;
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. Looped per stream rather
     * than computing `j / n`, a 64-bit integer division per element (a software sequence here). */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. A wave covers one chunk, so `ch` is wave-uniform and the
             * `h` and `w` reads stay coalesced. */
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                if (q >= n) break;
                const long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long li = ch + lane + (long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long i = tid;
            for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)blockIdx.x * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        float acc;
        if constexpr (F8) {
            acc = hc8_dot_down<kDotU>(sN, (const unsigned char*)downv + k * dld, HN, lane);
        } else {
            const unsigned short* wr = down + k * HN;
            acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                      : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        }
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <int RG, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_2grid_kernel(const void* __restrict__ upv, long uld,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    extern __shared__ float sd[];                   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    __shared__ unsigned short s_u[RG * kUpRows];
    const unsigned short* __restrict__ up = (const unsigned short*)upv;
    const long r0 = (long)blockIdx.y * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kUpRows / hc;                  /* channels this workgroup owns */
    const long i0  = (long)blockIdx.x * ipb;

    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. The
     * E4M3 form takes each row four threads at a time, as in hc_up_kernel. */
    if constexpr (F8) {
        static_assert(kUpRows * 4 == kThreads, "four threads a row of W_up");
        const int  t = tid >> 2, q4 = tid & 3;
        const long j = (long)(t / ipb) * n + i0 + t % ipb;
        float acc[RG];
        hc8_dot_up<RG>(sd, lr, (const unsigned char*)upv + j * uld, q4, acc);
#pragma unroll
        for (int r = 0; r < RG; ++r)
            if (q4 == 0) s_u[r * kUpRows + t] = f2bf(sigmoidf_(acc[r]));
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kUpRows + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long j = (long)c * n + i;
            const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kUpRows + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if (!q || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    /* The reset goes after this block's codes (wave 0 always quantises a row), so the
     * acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &ctr[slot], tid == 0 };

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float m = 0.0f;
    for (int t = lane; t < kUpTB; t += kWave) m = fmaxf(m, fabsf(bf2f(xr[t])));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) qs[r * srow + base / kUpTB] = sc;
    for (int d = lane; d < kUpTB / 4; d += kWave) {
        const int c4 = d * 4;
        const uint32_t pk = q8_pack4<I8>(bf2f(xr[c4 + 0]), bf2f(xr[c4 + 1]), bf2f(xr[c4 + 2]),
                                         bf2f(xr[c4 + 3]), inv);
        *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
    }
    if (rq) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
        hc_rot_group(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
    }
}

static inline int hc_up_mix_2grid_launch(const RadTensor* up, long uld, bool f8, bool i8,
                                        const unsigned short* dbuf,
                                        const unsigned short* h, const float* w, const float* scale,
                                        unsigned short* x, unsigned char* q, float* qs,
                                        unsigned char* rq, float* rqs,
                                        unsigned int* ctr, long long rows, long long n, int hc,
                                        long long lr, long long hrow, long long xrow, long long qrow,
                                        long long srow, long long rqrow, long long rsrow, float wadd,
                                        RadStream stream) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)(n / (kUpRows / hc)), (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UPMIX_CASE3(RG_, F8_, I8_)                                                            \
    emit_rc = R4D_EMIT(stream, (hc_up_mix_2grid_kernel<RG_, F8_, I8_>), grid, dim3(kThreads), lds,     \
                       upp, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, (long)rows, (long)n,  \
                       hc,                                                                        \
                       (long)lr, (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,     \
                       (long)rsrow, wadd)
#define HC_UPMIX_CASE(RG_, F8_)                                                                  \
    do { if (i8) HC_UPMIX_CASE3(RG_, F8_, true); else HC_UPMIX_CASE3(RG_, F8_, false); } while (0)
    switch (rg) {
        case 8:  if (f8) HC_UPMIX_CASE(8, true); else HC_UPMIX_CASE(8, false); break;
        case 7:  if (f8) HC_UPMIX_CASE(7, true); else HC_UPMIX_CASE(7, false); break;
        case 6:  if (f8) HC_UPMIX_CASE(6, true); else HC_UPMIX_CASE(6, false); break;
        case 5:  if (f8) HC_UPMIX_CASE(5, true); else HC_UPMIX_CASE(5, false); break;
        case 4:  if (f8) HC_UPMIX_CASE(4, true); else HC_UPMIX_CASE(4, false); break;
        case 3:  if (f8) HC_UPMIX_CASE(3, true); else HC_UPMIX_CASE(3, false); break;
        case 2:  if (f8) HC_UPMIX_CASE(2, true); else HC_UPMIX_CASE(2, false); break;
        default: if (f8) HC_UPMIX_CASE(1, true); else HC_UPMIX_CASE(1, false); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_CASE3
    return emit_rc;
}

/* hc_up_mix_kernel's launch: hc_up's row group; counter slots are (rows / rg) row groups of
 * n / kUpTB scale groups. */
static inline int hc_up_mix_launch(const RadTensor* up, long uld, bool f8, bool i8,
                                   const unsigned short* dbuf,
                                   const unsigned short* h, const float* w, const float* scale,
                                   unsigned short* x, unsigned char* q, float* qs,
                                   unsigned char* rq, float* rqs,
                                   unsigned int* ctr, long long rows, long long n, int hc,
                                   long long lr, long long hrow, long long xrow, long long qrow,
                                   long long srow, long long rqrow, long long rsrow, float wadd,
                                   RadStream stream, bool ch = false) {
    if (g_hc_decode_form == 1)
        return hc_up_mix_2grid_launch(up, uld, f8, i8, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr,
                                     rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd,
                                     stream);
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const int rpt = hc_up_rpt(f8, hc, n);
    const dim3 grid((unsigned)(n / (kUpRows * rpt / hc)), (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
    const void* upp = up->data;
#define HC_UPMIX_K(RG_, F8_, I8_, RPT_)                                                          \
    emit_rc = R4D_EMIT(stream, (ch ? &r4dchain_hc_up_mix<RG_, F8_, I8_, RPT_>                  \
                                   : &hc_up_mix_kernel<RG_, F8_, I8_, RPT_>), grid, dim3(kThreads), lds, \
                       upp, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, (long)rows, (long)n,  \
                       hc,                                                                        \
                       (long)lr, (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,     \
                       (long)rsrow, wadd)
#define HC_UPMIX_F8(RG_, I8_)                                                                    \
    do { if (rpt == 2) HC_UPMIX_K(RG_, true, I8_, 2); else HC_UPMIX_K(RG_, true, I8_, 1); } while (0)
#define HC_UPMIX_CASE(RG_)                                                                       \
    do { if (f8) { if (i8) HC_UPMIX_F8(RG_, true); else HC_UPMIX_F8(RG_, false); }               \
         else if (i8) HC_UPMIX_K(RG_, false, true, 1); else HC_UPMIX_K(RG_, false, false, 1); } while (0)
    switch (rg) {
        case 8:  HC_UPMIX_CASE(8); break;
        case 7:  HC_UPMIX_CASE(7); break;
        case 6:  HC_UPMIX_CASE(6); break;
        case 5:  HC_UPMIX_CASE(5); break;
        case 4:  HC_UPMIX_CASE(4); break;
        case 3:  HC_UPMIX_CASE(3); break;
        case 2:  HC_UPMIX_CASE(2); break;
        default: HC_UPMIX_CASE(1); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_F8
#undef HC_UPMIX_K
    return emit_rc;
}

/* ============================================================== hc_read, kernel B2
 *
 * `x = mean_c( u[c] * N[c] )` for this workgroup's 128 channels, plus their fp8 codes: 128 is one
 * scale group, so the amax needs no second pass.
 *
 * N is rebuilt from `h` and kernel A's published scales (512 elements here, against 20 KiB to
 * carry the whole row). */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_mix_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                   const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
                   unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                   float* __restrict__ qs, unsigned char* __restrict__ rq,
                   float* __restrict__ rqs,
                   long rows, long n, int hc, long hrow, long xrow,
                   long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    __shared__ float s_x[kUpTB];
    __shared__ float s_amax[kWaves];

    const long r = blockIdx.y;
    if (r >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long i0  = (long)blockIdx.x * kUpTB;
    const long hn  = (long)hc * n;

    const float inv_hc = 1.0f / (float)hc;
    if (tid < kUpTB) {
        const long i = i0 + tid;
        float acc = 0.0f;
        if (i < n) {
            for (int c = 0; c < hc; ++c) {
                const long j = (long)c * n + i;
                const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                     * (w[j] + wadd));
                acc += bf2f(ubuf[r * hn + j]) * Nv;
            }
            acc *= inv_hc;
            x[r * xrow + i] = f2bf(acc);
        }
        s_x[tid] = acc;
    }
    if (!q) return;
    __syncthreads();

    /* Quantise what was written: `s_x` is narrowed to bf16 first, as the reference reads it back. */
    float m = 0.0f;
    for (int t = tid; t < kUpTB; t += kThreads) m = fmaxf(m, fabsf(nbf(s_x[t])));
    m = r4d_wave_max(m);
    if (lane == 0) s_amax[wave] = m;
    __syncthreads();
    float amax = 0.0f;
    for (int k = 0; k < kWaves; ++k) amax = fmaxf(amax, s_amax[k]);
    const float sc  = amax > 0.0f ? amax * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (tid == 0) qs[r * srow + blockIdx.x] = sc;
    /* Four codes per lane packed into one dword, as in r4d_quant_act_fp8. */
    if (tid < kUpTB / 4) {
        const long c0 = i0 + (long)tid * 4;
        float v[4];
        for (int j = 0; j < 4; ++j) v[j] = (c0 + j) < n ? nbf(s_x[tid * 4 + j]) : 0.0f;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        if (c0 < n) *(unsigned*)(q + r * qrow + c0) = (unsigned)pk;
    }
    /* The rotated codes from the same narrowed values; the launch requires whole groups. */
    if (rq && wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nbf(s_x[lane * 4 + j]);
        hc_rot_group(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + blockIdx.x);
    }
}

/* ==================================================== hc_read, the tiled path
 *
 * The kernels above put rows on the grid, so each token reads its whole slice of the mixing
 * matrices. Right at decode; at a 2048-token prefill chunk it is 2.5 TB of weight traffic per step
 * (56% of a Flash-Next prefill step).
 *
 * Above a row threshold the two products run as tiled GEMMs: a workgroup owns 128 rows and 64
 * output columns and reuses each weight tile across its rows, so the weight is read
 * ceil(rows/128) times. Only the summation order changes (WMMA fragments instead of lane-strided
 * partials), the same kind of reordering the per-row form already has against the reference.
 *
 * The norm moves out: N for 128 rows is 2.5 MB, too big for LDS. The scales get their own kernel
 * (one pass over `h`) and the GEMM rebuilds N while staging each A tile, which it must stage
 * anyway.
 *
 * Two GEMMs, not one: a workgroup owning a whole 128-channel scale group of the mix would own
 * hc*128 = 512 rows of W_up but only 16 rows of accumulator, re-reading the weight rows/16 times.
 * Instead a workgroup owns sixteen channels of every sub-stream with an arrival counter for the
 * scale group (hc_up_mix_tiled_kernel at decode tiles, hc_up_mix_wide_kernel at prefill).
 */
constexpr int kTNT = 64;            // output columns a workgroup owns: four n tiles
/* kTNT is fitted to decode shapes. The tiled down product's grid is (ncol/kTNT, rows/rt, HN/kc), so
 * `h` is re-read per column tile and the weight per row tile; at decode h is small, but at a
 * 2048-row chunk six reads of `h` (251 MB) outweigh the weight (105 MB). So the prefill tile uses
 * hc_down_wide_kernel with kWideNT columns per workgroup, keeping hc_down_kchunk's split counted at
 * kTNT columns (at 2048 rows, splits of 1, 3, 4, 5 and 8 are all slower than its 2; no split
 * leaves 48 workgroups on 64 CUs). */
constexpr int kTKT = 64;            // K staged per pass
constexpr int kTAP = kTKT + 4;      // LDS row pitch in shorts (136 B): 8-byte aligned, and a
                                    // fragment's 16 lanes hit 16 distinct bank pairs (as in the
                                    // kkt solve).
constexpr long kTileMinRows = 64;   // from here the 128-row tile fills and the down product needs
                                    // no K-split: the prefill form.
constexpr long kDecMinRows  = 8;    // below this the per-row kernels win; the two forms are level
                                    // at eight rows, and the tiled form gains ~25% of the step by
                                    // eight concurrent sequences.

/* ==================================================== the norm scales, alone
 *
 * The inject gains ride along as extra columns of the down product (hc_down_tiled_kernel), so
 * streams are independent and the grid is (hc, rows): one rsqrt per (row, stream), no LDS copy of
 * N. Bit-identical to the fused form: same thread stride, wave_sum and ascending sum over the wave
 * partials. Removing the launch itself would need `h`'s producer (hc_write, another op with its
 * own arena) to compute the scales. */
__device__ __forceinline__ void hc_norm_scale_kernel_body(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                          long rows, long n, long hrow, float eps) {
    __shared__ float s_part[kWaves];
    const long r = blockIdx.y, c = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow + c * n;
    float acc = 0.0f;
    for (long i = tid; i < n; i += kThreads) { const float v = bf2f(hp[i]); acc += v * v; }
    acc = wave_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k];
        scaleout[r * kHcMax + c] = __frsqrt_rn(ss / (float)n + eps);
    }
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
__global__ __launch_bounds__(kThreads)
void hc_norm_scale_kernel(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                          long rows, long n, long hrow, float eps) { R4D_IKA_ENTRY();
    hc_norm_scale_kernel_body(h, scaleout, rows, n, hrow, eps);
}
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_norm_scale(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                          long rows, long n, long hrow, float eps) {
    r4d_chain_wait();
    hc_norm_scale_kernel_body(h, scaleout, rows, n, hrow, eps);
    r4d_chain_done();
}

/* ==================================================== tile shape follows the row count
 *
 * RT varies with rows: 128 suits thousands of rows, but at 32 it would stage 128 rows to use 32
 * and leave the down product five workgroups on 64 CUs (the 128-row tile at decode roughly doubles
 * the step at one sequence; kTileMinRows guards it).
 *
 * Wave mapping follows RT: WM = min(MT, waves) waves across the m-tiles and WN = waves/WM across
 * the n-tiles. RT 128 gives one m-tile per wave (WM 8, WN 1).
 *
 * Only the down product splits K: its output is [rows, 320], five 64-column tiles, while the up
 * product's [rows, 10240] already fills the part. Split blocks write f32 partials over blockIdx.z
 * (ksplit * rows * lr floats, 655 KB at the decode band) and a reduce pass sums them in ascending z
 * and applies the silu.
 */
constexpr int kTKSPLIT_WANT = 128;   // workgroups the down product aims to cover the part with

/* ==================================================== d = silu(W_down @ N / hc), tiled
 *
 * C[RT rows, NT cols] over K = hc*n. The A tile is N, rebuilt from `h` while staged; the launch
 * requires n % kTKT == 0, so a K slice never straddles a stream and the scale index is one divide
 * per tile.
 *
 * `part` non-null is the split-K form: the block owns K in [z*kc, min(HN, (z+1)*kc)) and writes its
 * raw f32 accumulator; silu and /hc move to the reduce. With `part` null, z is 0 and the epilogue
 * applies them.
 *
 * The inject gains ride along as hc more columns: `inj[c] = 2 sigmoid(W_inj[c] . N / hc)` uses the
 * same staged A, and W_inj [hc, HN] is just more weight rows (a separate kernel would cost ~18 us
 * at eight sequences). `ncol` is lr + hc with gains, lr without; columns at or past lr read injw
 * and take the sigmoid epilogue. */
template <int RT, int NT, bool F8>
__device__ __forceinline__ void hc_down_tiled_kernel_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const float* __restrict__ scalein,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ part,
                          long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                          long kc, float wadd) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)blockIdx.y * RT;
    const long c0 = (long)blockIdx.x * NT;
    const long ka = (long)blockIdx.z * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = ka; k0 < kb; k0 += kTKT) {
        const int c = (int)(k0 / n);
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const float sc = scalein[r * kHcMax + c];
            const float* wp = w + k0 + k8;
            float f8v[8];
            bf8_f(*(const uint4*)(h + r * hrow + k0 + k8), f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * sc * (wp[e] + wadd);
            *(uint4*)(sA + rr * kTAP + k8) = f2bf8(f8v);
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            if (F8 && col < lr) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const long k = k0 + k8;
                *(uint4*)(sB + tt * kTAP + k8) =
                    e4m3x8_bf16(row + k, ((const float*)(row + HN))[k / r4d_hc8::kDownGroup]);
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                *(uint4*)(sB + tt * kTAP + k8) = *(const uint4*)(src + k0 + k8);
            }
        }
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long col = c0 + nt * 16 + nn;
            if (col >= ncol) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[im][in][e];
                if (part)          part[((long)blockIdx.z * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
        }
    }
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_tiled_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const float* __restrict__ scalein,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ part,
                          long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                          long kc, float wadd) { R4D_IKA_ENTRY();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
}
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_down_tiled(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const void* __restrict__ downv, long dld,
                          const float* __restrict__ scalein,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ part,
                          long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                          long kc, float wadd) {
    r4d_chain_wait();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
    r4d_chain_done();
}

/* fn4 hc_readv (bit 0): hc_down_tiled_kernel<RT, kTNT, true> software-pipelined. A slice's global
 * operands (h, the scale, w, the E4M3 codes and their group scale, or the inject rows) are loaded
 * into registers a slice ahead, so the loads of slice t + 1 are in flight while slice t is staged
 * and multiplied; the barriers order LDS only (hc_lds_barrier), so they do not wait for them. Every
 * staged value is the plain kernel's -- the same expressions on the same operands, f8v * sc *
 * (w + wadd), e4m3x8_bf16v = e4m3x8_bf16 on the same codes -- and the WMMA chain per accumulator is
 * the same slices in ascending order from zero, so the partials (or the one-chunk epilogue) are
 * byte-identical. NT is kTNT; F8 only (a bf16 mix_down keeps the plain kernel). */
template <int RT>
__global__ __launch_bounds__(kThreads)
void hc_down_tiled_pipe_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const void* __restrict__ downv, long dld,
                               const float* __restrict__ scalein,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ part,
                               long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                               long kc, float wadd) { R4D_IKA_ENTRY();
    constexpr int NT = kTNT;
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;
    constexpr int kAPer = RT * (kTKT / 8) / kThreads, kBPer = NT * (kTKT / 8) / kThreads;
    static_assert(kAPer * kThreads == RT * (kTKT / 8) && kBPer * kThreads == NT * (kTKT / 8),
                  "whole staging items a thread");

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)blockIdx.y * RT;
    const long c0 = (long)blockIdx.x * NT;
    const long ka = (long)blockIdx.z * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;
    const long nsl = (kb - ka + kTKT - 1) / kTKT;

    /* This thread's staging items, as the plain loop deals them (idx = tid + i * kThreads). */
    const unsigned short* hp[kAPer];
    long ar[kAPer];
    int  arr[kAPer], ak8[kAPer];
#pragma unroll
    for (int i = 0; i < kAPer; ++i) {
        const int idx = tid + i * kThreads;
        arr[i] = idx / (kTKT / 8); ak8[i] = (idx % (kTKT / 8)) * 8;
        long r = r0 + arr[i]; if (r >= rows) r = rows - 1;
        ar[i] = r;
        hp[i] = h + r * hrow + ak8[i];
    }
    const unsigned char* brow[kBPer];
    const unsigned short* bsrc[kBPer];
    bool bf8[kBPer];
    int  btt[kBPer], bk8[kBPer];
#pragma unroll
    for (int j = 0; j < kBPer; ++j) {
        const int idx = tid + j * kThreads;
        btt[j] = idx / (kTKT / 8); bk8[j] = (idx % (kTKT / 8)) * 8;
        long col = c0 + btt[j]; if (col >= ncol) col = ncol - 1;
        bf8[j]  = col < lr;
        brow[j] = (const unsigned char*)downv + (bf8[j] ? col : 0) * dld;
        bsrc[j] = injw ? injw + (bf8[j] ? 0 : col - lr) * HN : nullptr;
    }

    uint4 ch[kAPer]; float csc[kAPer]; float4 cw0[kAPer], cw1[kAPer];
    uint2 cb[kBPer]; float cbs[kBPer]; uint4 cbi[kBPer];
    auto fetch = [&](long k0, uint4* hv, float* sc, float4* w0, float4* w1, uint2* bc, float* bs,
                     uint4* bi) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAPer; ++i) {
            hv[i] = *(const uint4*)(hp[i] + k0);
            sc[i] = scalein[ar[i] * kHcMax + c];
            w0[i] = *(const float4*)(w + k0 + ak8[i]);
            w1[i] = *(const float4*)(w + k0 + ak8[i] + 4);
        }
#pragma unroll
        for (int j = 0; j < kBPer; ++j) {
            const long k = k0 + bk8[j];
            if (bf8[j]) {
                bc[j] = *(const uint2*)(brow[j] + k);
                bs[j] = ((const float*)(brow[j] + HN))[k / r4d_hc8::kDownGroup];
            } else {
                bi[j] = *(const uint4*)(bsrc[j] + k);
            }
        }
    };
    fetch(ka, ch, csc, cw0, cw1, cb, cbs, cbi);

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long t = 0; t < nsl; ++t) {
        /* The next slice's operands; after the last slice the first's again, in bounds. */
        const long kn = (t + 1 < nsl) ? ka + (t + 1) * kTKT : ka;
        uint4 nh[kAPer]; float nsc[kAPer]; float4 nw0[kAPer], nw1[kAPer];
        uint2 nb[kBPer]; float nbs[kBPer]; uint4 nbi[kBPer];
        fetch(kn, nh, nsc, nw0, nw1, nb, nbs, nbi);
        hc_lds_barrier();
#pragma unroll
        for (int i = 0; i < kAPer; ++i) {
            const float wv[8] = { cw0[i].x, cw0[i].y, cw0[i].z, cw0[i].w,
                                  cw1[i].x, cw1[i].y, cw1[i].z, cw1[i].w };
            float f8v[8];
            bf8_f(ch[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * csc[i] * (wv[e] + wadd);
            *(uint4*)(sA + arr[i] * kTAP + ak8[i]) = f2bf8(f8v);
        }
#pragma unroll
        for (int j = 0; j < kBPer; ++j)
            *(uint4*)(sB + btt[j] * kTAP + bk8[j]) = bf8[j] ? e4m3x8_bf16v(cb[j], cbs[j]) : cbi[j];
        hc_lds_barrier();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
#pragma unroll
        for (int i = 0; i < kAPer; ++i) { ch[i] = nh[i]; csc[i] = nsc[i]; cw0[i] = nw0[i]; cw1[i] = nw1[i]; }
#pragma unroll
        for (int j = 0; j < kBPer; ++j) { cb[j] = nb[j]; cbs[j] = nbs[j]; cbi[j] = nbi[j]; }
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long col = c0 + nt * 16 + nn;
            if (col >= ncol) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[im][in][e];
                if (part)          part[((long)blockIdx.z * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
        }
    }
}

/* The split-K reduce: partials summed in ascending z (reproducible), then the epilogue: silu for a
 * W_down column, doubled sigmoid for an inject column. */
__device__ __forceinline__ void hc_down_reduce_kernel_body(const float* __restrict__ part, unsigned short* __restrict__ dout,
                           unsigned short* __restrict__ inj, long rows, long lr, long ncol,
                           long irow, int ksplit, float inv_hc) {
    const long i   = (long)blockIdx.x * kThreads + threadIdx.x;
    const long tot = rows * ncol;
    if (i >= tot) return;
    /* Eight loads before the adds: with one `s +=` per iteration a deep split becomes a dependent
     * chain of DRAM latency. The add order is unchanged (as in gemm_fp8a8's splitk_reduce_kernel). */
    float s = 0.0f;
    int   z = 0;
    for (; z + 8 <= ksplit; z += 8) {
        float v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = part[(long)(z + t) * tot + i];
#pragma unroll
        for (int t = 0; t < 8; ++t) s += v[t];
    }
    for (; z < ksplit; ++z) s += part[(long)z * tot + i];
    const long r = i / ncol, col = i - r * ncol;
    if (col < lr) dout[r * lr + col] = f2bf(siluf_(s * inv_hc));
    else          inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(s * inv_hc));
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
__global__ __launch_bounds__(kThreads)
void hc_down_reduce_kernel(const float* __restrict__ part, unsigned short* __restrict__ dout,
                           unsigned short* __restrict__ inj, long rows, long lr, long ncol,
                           long irow, int ksplit, float inv_hc) { R4D_IKA_ENTRY();
    hc_down_reduce_kernel_body(part, dout, inj, rows, lr, ncol, irow, ksplit, inv_hc);
}
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_down_reduce(const float* __restrict__ part, unsigned short* __restrict__ dout,
                           unsigned short* __restrict__ inj, long rows, long lr, long ncol,
                           long irow, int ksplit, float inv_hc) {
    r4d_chain_wait();
    hc_down_reduce_kernel_body(part, dout, inj, rows, lr, ncol, irow, ksplit, inv_hc);
    r4d_chain_done();
}

/* fn4 F1a (RADIANCE_FN4_HC_FUSEDOWN=1): the split-K down product with its reduce in one launch.
 * Every workgroup writes its partial as hc_down_tiled does; the last of a tile's gridDim.z
 * workgroups to arrive (a self-resetting counter per (x, y) tile, hc_down_ctr) sums the tile's
 * partials in ascending z from 0.0f -- the adds hc_down_reduce makes, in its order -- and applies
 * its epilogue. Same bytes; one launch and one ordered dependency fewer. A thread reduces kFrG
 * outputs together, so a tile's 2048 outputs over 26 partials are four rounds of 64 loads, not 32
 * dependent ones. */
constexpr int kFrG = 8;
template <int RT, int NT>
__device__ __forceinline__ void hc_down_fold_reduce_tail(const float* part, unsigned short* dout,
                                                         unsigned short* inj, unsigned int* ctr,
                                                         long rows, long lr, long ncol, long irow,
                                                         float inv_hc) {
    const long r0 = (long)blockIdx.y * RT, c0 = (long)blockIdx.x * NT;
    if (r0 >= rows || c0 >= ncol) return;        /* the body wrote nothing; its tile does not exist */
    const int ks = (int)gridDim.z;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)ks) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    /* No other workgroup of this launch touches the slot again; the next launch is stream-ordered. */
    if (threadIdx.x == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    const long tot  = rows * ncol;
    const long nr   = (rows - r0 < RT) ? rows - r0 : RT;
    const long nc   = (ncol - c0 < NT) ? ncol - c0 : NT;
    const long nout = nr * nc;
    for (long o0 = threadIdx.x; o0 < nout; o0 += (long)kFrG * kThreads) {
        long  idx[kFrG];
        float s[kFrG];
#pragma unroll
        for (int g = 0; g < kFrG; ++g) {
            const long o = o0 + (long)g * kThreads;
            const long rr = o / nc, cc = o - rr * nc;
            idx[g] = (o < nout) ? (r0 + rr) * ncol + c0 + cc : -1;
            s[g]   = 0.0f;
        }
        int z = 0;
        for (; z + 8 <= ks; z += 8) {
            float v[kFrG][8];
#pragma unroll
            for (int g = 0; g < kFrG; ++g)
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    v[g][t] = idx[g] >= 0 ? part[(long)(z + t) * tot + idx[g]] : 0.0f;
#pragma unroll
            for (int g = 0; g < kFrG; ++g)
#pragma unroll
                for (int t = 0; t < 8; ++t) s[g] += v[g][t];
        }
        for (; z < ks; ++z)
#pragma unroll
            for (int g = 0; g < kFrG; ++g)
                if (idx[g] >= 0) s[g] += part[(long)z * tot + idx[g]];
#pragma unroll
        for (int g = 0; g < kFrG; ++g) {
            if (idx[g] < 0) continue;
            const long r = idx[g] / ncol, col = idx[g] - r * ncol;
            if (col < lr) dout[r * lr + col] = f2bf(siluf_(s[g] * inv_hc));
            else          inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(s[g] * inv_hc));
        }
    }
}

/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_tiled_fr_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                             const void* __restrict__ downv, long dld,
                             const float* __restrict__ scalein,
                             const unsigned short* __restrict__ injw,
                             unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                             float* __restrict__ part,
                             long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                             long kc, float wadd, unsigned int* __restrict__ ctr, float inv_hc) { R4D_IKA_ENTRY();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
    hc_down_fold_reduce_tail<RT, NT>(part, dout, inj, ctr, rows, lr, ncol, irow, inv_hc);
}
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_down_tiled_fr(const unsigned short* __restrict__ h, const float* __restrict__ w,
                               const void* __restrict__ downv, long dld,
                               const float* __restrict__ scalein,
                               const unsigned short* __restrict__ injw,
                               unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                               float* __restrict__ part,
                               long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                               long kc, float wadd, unsigned int* __restrict__ ctr, float inv_hc) {
    r4d_chain_wait();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
    hc_down_fold_reduce_tail<RT, NT>(part, dout, inj, ctr, rows, lr, ncol, irow, inv_hc);
    r4d_chain_done();
}

/* fn4 F1a v2: the same reduce with few registers, so the kernel keeps the plain down product's
 * occupancy (the first tail's 64 scalar loads in flight took the kernel to 226 VGPRs, 6 waves a SIMD
 * against 16). A thread owns quads of four consecutive columns (16-byte loads; the caller checks
 * ncol % 4 == 0 and a 16-byte-aligned plane) and reads four partials of each at a time. Every output
 * still adds z ascending from 0.0f, one add per partial -- hc_down_reduce's sequence -- so the bytes
 * are the pair's. */
template <int RT, int NT>
__device__ __forceinline__ void hc_down_fold_reduce_tail_v2(const float* part, unsigned short* dout,
                                                            unsigned short* inj, unsigned int* ctr,
                                                            long rows, long lr, long ncol, long irow,
                                                            float inv_hc) {
    const long r0 = (long)blockIdx.y * RT, c0 = (long)blockIdx.x * NT;
    if (r0 >= rows || c0 >= ncol) return;
    const int ks = (int)gridDim.z;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived2;
    const unsigned slot = blockIdx.y * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0)
        s_arrived2 = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                            __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived2 + 1u != (unsigned)ks) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (threadIdx.x == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    const long nr = (rows - r0 < RT) ? rows - r0 : RT;
    const long nc = (ncol - c0 < NT) ? ncol - c0 : NT;        /* a multiple of four */
    const int  nq = (int)(nc / 4);
    const long nquads = nr * nq;
    const unsigned tot4 = (unsigned)(rows * ncol / 4);          /* one partial plane, in quads */
    const float4* P = (const float4*)part;
    for (long q = threadIdx.x; q < nquads; q += kThreads) {
        const long rr = q / nq, cq = q - rr * nq;
        const long r = r0 + rr, col = c0 + 4 * cq;
        const unsigned at = (unsigned)((r * ncol + col) / 4);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int z = 0;
        for (; z + 4 <= ks; z += 4) {
            const float4 a = P[at + (unsigned)(z + 0) * tot4];
            const float4 b = P[at + (unsigned)(z + 1) * tot4];
            const float4 c = P[at + (unsigned)(z + 2) * tot4];
            const float4 d = P[at + (unsigned)(z + 3) * tot4];
            s.x += a.x; s.x += b.x; s.x += c.x; s.x += d.x;
            s.y += a.y; s.y += b.y; s.y += c.y; s.y += d.y;
            s.z += a.z; s.z += b.z; s.z += c.z; s.z += d.z;
            s.w += a.w; s.w += b.w; s.w += c.w; s.w += d.w;
        }
        for (; z < ks; ++z) {
            const float4 a = P[at + (unsigned)z * tot4];
            s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w;
        }
        const float sv[4] = { s.x, s.y, s.z, s.w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const long cc = col + e;
            if (cc < lr) dout[r * lr + cc] = f2bf(siluf_(sv[e] * inv_hc));
            else         inj[r * irow + (cc - lr)] = f2bf(2.0f * sigmoidf_(sv[e] * inv_hc));
        }
    }
}

template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_tiled_fr2_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                              const void* __restrict__ downv, long dld,
                              const float* __restrict__ scalein,
                              const unsigned short* __restrict__ injw,
                              unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                              float* __restrict__ part,
                              long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                              long kc, float wadd, unsigned int* __restrict__ ctr, float inv_hc) { R4D_IKA_ENTRY();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
    hc_down_fold_reduce_tail_v2<RT, NT>(part, dout, inj, ctr, rows, lr, ncol, irow, inv_hc);
}
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_down_tiled_fr2(const unsigned short* __restrict__ h, const float* __restrict__ w,
                                const void* __restrict__ downv, long dld,
                                const float* __restrict__ scalein,
                                const unsigned short* __restrict__ injw,
                                unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                                float* __restrict__ part,
                                long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                                long kc, float wadd, unsigned int* __restrict__ ctr, float inv_hc) {
    r4d_chain_wait();
    hc_down_tiled_kernel_body<RT, NT, F8>(h, w, downv, dld, scalein, injw, dout, inj, part, rows, n, hc, lr, ncol, hrow, irow, kc, wadd);
    hc_down_fold_reduce_tail_v2<RT, NT>(part, dout, inj, ctr, rows, lr, ncol, irow, inv_hc);
    r4d_chain_done();
}

/* The prefill tile: rows, down-product columns per workgroup and up-product channels per
 * workgroup. 112 columns is three tiles over 320 + 4, the fewest that fit the 128-row A tile and
 * the B tile in LDS twice per CU; faster than 64 and 128 at 129 to 4096 rows. */
constexpr int kWideRT = 128, kWideNT = 112, kWideCH = 16;

/* The prefill form, pinnable for tests: 0 the launcher's rule, 1 the decode tiles' kernels at
 * RT 128 (hc_down_tiled, then hc_up_tiled into `ubuf` and hc_mix), 2 the wide kernels (refusing
 * shapes they are not built for), 3 the PF2 form (hc_pf2_launch; refused likewise, and below
 * kPf2MinRows, where `u` is not sized for its weight planes). */
static int g_hc_prefill_form = 0;

/* fn4 F1a: the split-K down product reduces in its own launch (hc_down_tiled_fr_kernel) when
 * RADIANCE_FN4_HC_FUSEDOWN is set and not 0; r4d_hc_read_fuse_down pins it for r4d_selftest.
 * -1 until the environment is read. */
static std::atomic<int> g_hc_fuse_down{-1};
/* 0 off, 1 the first tail (hc_down_fold_reduce_tail, 226 VGPRs: 6 waves a SIMD), 2 the low-register
 * tail (hc_down_fold_reduce_tail_v2, 16-byte loads of four columns, four partials at a time). The
 * environment names the form (a bare "1" is the first). */
static int hc_fuse_down() {
    int v = g_hc_fuse_down.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_FUSEDOWN");
        const int on = (e && *e && *e != '0') ? (std::atoi(e) == 2 ? 2 : 1) : 0;
        int want = -1;
        g_hc_fuse_down.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_fuse_down.load(std::memory_order_relaxed);
    }
    return v;
}

/* fn4 F1n: the decode tiles' norm scales from hc_pf2_prep_kernel's scale blocks (one wave per
 * (row, stream), 16-byte loads, five chunks in flight; the same sums in the same order as
 * hc_norm_scale_kernel, which PF2 already relies on) instead of hc_norm_scale_kernel, whose ten
 * dependent 2-byte loads a thread measured 18.0 us at 33-64 rows against 2.0 us at <= 32 (115,
 * c16 stamps). RADIANCE_FN4_HC_NORMWAVE set and not 0; r4d_hc_read_norm_wave pins it. */
static std::atomic<int> g_hc_norm_wave{-1};
/* 0 off, 1 at every row count, N >= 2 from N rows (the stock kernel below: 2.0 us at <= 32 rows,
 * nothing to win there). The environment takes the same number. */
static bool hc_norm_wave(long rows) {
    int v = g_hc_norm_wave.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_NORMWAVE");
        const int on = (e && *e && *e != '0') ? (std::atoi(e) > 1 ? std::atoi(e) : 1) : 0;
        int want = -1;
        g_hc_norm_wave.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_norm_wave.load(std::memory_order_relaxed);
    }
    return v == 1 || (v >= 2 && rows >= v);
}

/* fn4 hcw: hc_write eight elements a thread (hc_write_vec_kernel, same bytes) when
 * RADIANCE_FN4_HC_WRITEVEC is set and not 0 -- 1 at every row count, N >= 2 from N rows (a decode
 * step's 16 rows make 20 workgroups of the eight-wide form against 160 of the plain one);
 * r4d_hc_write_vec pins it, rad_fn4_switch("hc_writevec") changes it between steps. -1 until the
 * environment is read. */
static std::atomic<int> g_hc_write_vec{-1};
static bool hc_write_vec(long rows) {
    int v = g_hc_write_vec.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_WRITEVEC");
        const int on = (e && *e && *e != '0') ? (std::atoi(e) > 1 ? std::atoi(e) : 1) : 0;
        int want = -1;
        g_hc_write_vec.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_write_vec.load(std::memory_order_relaxed);
    }
    return v == 1 || (v >= 2 && rows >= v);
}

/* fn4 hc_readv: faster forms of hc_read with the same bytes, a bit mask (RADIANCE_FN4_HC_READV,
 * r4d_hc_readv, rad_fn4_switch("hc_readv")): bit 0 the decode tiles (17-64 rows: the down product
 * software-pipelined, hc_down_tiled_pipe_kernel, and from 33 rows the down product and the up-mix at
 * the 32-row tile -- the split-K kept at the 64-row tile's chunk), bit 1 the PF2 prefill form's down
 * product at 32 rows a workgroup (hc_down_pf2_r32_kernel), bit 2 PF2's norm scales inside the down product
 * (hc_down_pf2_fs_kernel; lost in 138), bit 3 the norm scales from the preceding hc_write (W1b: hc_write's
 * optional `ss` output, the read's optional `ss` input, both [rows][kHcMax] f32, used from kHcSsMinRows rows;
 * see hc_ss_on), bits 4-5 the codes stage's groups a wave (W2, hc_quant_rows_g_kernel: 0 one, 1 two, 2 four, 3 five);
 * bits 6-10 the bi_dec kernel-A' forms (G16, PF2 column split, G16p, scales once, G16q); bits 11-12 (qfn-on-ds lever B3R)
 * kernel B3 under bi_dec past 16 rows with 1 (0, today), 2 (1), 4 (2) or every (3) 16-row group a block (b3r_gpb); bit 13
 * (qfn-on-ds lever HWC) hc_write in its chained forms (hc_write_chain); bit 14 (qfn-on-ds PF probe HCF, Qwen loop round 28: TIMING
 * ONLY, wrong bytes) a decode (bi_dec) read of more than 16 rows reads only its first 16; bit 15 (qfn-on-ds lever HCX, round 34) kernel
 * A' with NTS W_down tiles a block (hc_x); bit 16 (lever B3X, round 34) kernel B3 with a 128-channel group a block (hc_b3x); bit 18
 * (lever PLF, Qwen loop round 100) bit 8's G16p from 17 rows instead of 32 (hc_p_floor). -1 until the environment is read. */
static std::atomic<int> g_hc_readv{-1};
static int hc_readv() {
    int v = g_hc_readv.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_READV");
        const int on = (e && *e) ? (std::atoi(e) & 524287) : 0;   /* bits 0-13 + bit 14 (PF probe HCF) + bits 15 / 16 (levers HCX / B3X) + bit 17 (lever SSB) + bit 18 (lever PLF) */
        int want = -1;
        g_hc_readv.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_readv.load(std::memory_order_relaxed);
    }
    return v;
}
/* qfn-on-ds lever HWC (hc_readv bit 13, Qwen loop round 19): hc_write in its chained forms where its row chains, up to
 * kHcWriteChainRows rows. The engine read (test ms15, in process A B B A 363 / 8555): full-row step 32 rows 24.20 / 24.24 ->
 * 23.93 / 23.92 ms, 64 rows 34.94 / 34.96 -> 35.21 / 35.24 ms, 128 rows 52.46 / 52.36 -> 52.36 / 52.25 ms, 5 / 25 rows
 * unchanged: a gain at 32 rows, a loss at 64 -- so the chain rule's own bound (r4d_chain_rows_ok, 32 rows) now. */
constexpr long kHcWriteChainRows = kR4dChainMaxRows;
static bool hc_write_chain() { return (hc_readv() & 8192) != 0; }
/* qfn-on-ds lever B3R: 16-row groups a block of kernel B3 under bi_dec at `rows` decode rows (hc_readv bits 11-12) */
static int b3r_gpb(long rows) {
    const int code = (hc_readv() >> 11) & 3;
    const long gy = (rows + 15) / 16;
    return code == 0 ? 1 : code == 1 ? 2 : code == 2 ? 4 : (int)gy;
}
/* fn4 SP-serial (14.11.2026, switch hc_pinpf2, RADIANCE_FN4_HC_PINPF2 at start): 1 = a read whose K split is pinned to a
 * taller height (kc_rows > rows: SP's part reads) takes the PF2 form below kPf2MinRows too, where its band's `u` holds the
 * planes (a band of at least kPf2MinRows rows; else the wide form as today). The same bytes: PF2 and the wide form are one
 * chain of WMMAs at one split (Q1 14.11.: --spqcheck form 3 parts = the segment read whole at h 1073 / 1135 / 1984, 155 vs
 * 189 us at 285 rows cold). 0 = today's rule. -1 until the environment is read. */
static std::atomic<int> g_hc_pinpf2{-1};
static int hc_pinpf2() {
    int v = g_hc_pinpf2.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_PINPF2");
        const int on = (e && *e && *e != '0') ? 1 : 0;
        int want = -1;
        g_hc_pinpf2.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_pinpf2.load(std::memory_order_relaxed);
    }
    return v;
}
/* fn4 hc_readv bit 3 (W1b): from this many rows an hc_write handed an `ss` operand stores the next read's norm
 * scales there, and an hc_read handed the same operand takes them instead of its own pass. Both sides decide by
 * the same rule (the bit, these rows, an f32 [rows][kHcMax] operand), and the architecture hands the operand to
 * a read only right after the write that filled it, so a read never trusts scales nobody wrote. 17: up to 16
 * rows decode forms G and S compute their norms inside kernel A' and would not use them. */
constexpr long kHcSsMinRows = 17;
static bool hc_ss_on(long rows) { return (hc_readv() & 8) != 0 && rows >= kHcSsMinRows; }
/* The `ss` operand when it is usable for `rows` rows: f32, kHcMax a row, at least `rows` rows; else null. */
static const RadTensor* hc_ss_operand(const RadTensor* t, long rows) {
    if (!t || !t->data || t->dtype != RAD_F32 || !hc_ss_on(rows)) return nullptr;
    long long n = 0;
    const long long pitch = r4d_rows_pitch(t, kHcMax, &n);
    return (pitch == kHcMax && n >= rows && (((uintptr_t)t->data & 15u) == 0u)) ? t : nullptr;
}
/* fn4 hc_upmix: other tiles for hc_read's up-mix, same bytes (RADIANCE_FN4_HC_UPMIX, r4d_hc_upmix,
 * rad_fn4_switch("hc_upmix")): value & 7 picks PF2's (prefill) form -- 0 stock (hc_up_mix_wide_kernel<4,
 * false, 256>), 1 RT 256 CH 16 with `h` loaded after the K loop, 2 RT 128 CH 32, 3 RT 128 CH 32 `h` after,
 * 4 RT 128 CH 16 (hc_up_mix_pf3_kernel), 5 the stock tile with A from L2 and N in registers (hc_up_mix_pf5_kernel)
 * -- and bit 3 (8) runs the decode tiles' 33-64-row up-mix at the
 * 64-row tile pipelined (with hc_readv bit 0; else the 32-row tile it takes). -1 until read. */
static std::atomic<int> g_hc_upmix{-1};
static int hc_upmix() {
    int v = g_hc_upmix.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_UPMIX");
        int on = (e && *e) ? std::atoi(e) : 0;
        if (on < 0 || on > 15 || (on & 7) > 5) on = 0;
        int want = -1;
        g_hc_upmix.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_upmix.load(std::memory_order_relaxed);
    }
    return v;
}
/* fn4 BI (hc_bi, 12.11.2026; RADIANCE_FN4_HC_BI, rad_fn4_switch("hc_bi")): batch invariance of hc_read. 184's
 * bicheck: every form change by row count moves a row's bytes (per-row kernels below kDecMinRows, the tiled family
 * above with the K split from the row-tile count, the norm scales from three sources). 1 = up to kHcBiRows rows ONE
 * family: the tiled one from a single row at the 32-row tile, the down product's K split fixed at the one-tile split,
 * the norm scales always hc_norm_scale_kernel (no `ss`, no wave form), no pipelined / fused-reduce / 64-row up-mix
 * forms -- so a row's bytes are the same at every row count up to kHcBiRows (a decode or verify step at any load; the
 * architecture reads a mixed step's decode rows and each short prefill sequence in reads of their own). Above it the
 * forms as before. A one-time change for 1..7 rows (they leave the per-row kernels). 0 = today's forms. */
constexpr long kHcBiRows = 64;
static std::atomic<int> g_hc_bi{-1};
static int hc_bi() {
    int v = g_hc_bi.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_BI");
        const int on = (e && *e) ? (std::atoi(e) == 5 ? 5 : std::atoi(e) == 3 ? 3 : std::atoi(e) == 2 ? 2 : std::atoi(e) > 0 ? 1 : 0) : 0;
        int want = -1;
        g_hc_bi.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_bi.load(std::memory_order_relaxed);
    }
    return v;
}
/* fn4 engagement counter (RADIANCE_FN4_FORMCTR=1 at start, 13.11.2026; measurement only, no byte or launch changes):
 * the form each hc_read call took, a device, counted where the launcher issues it -- a recorded pass counts once, at
 * its recording (its plays do not call the launcher; the tape's issue check keeps them the same launches), a
 * profiled run issues every step live. Cumulative lines "fn4 formctr dev D readv V hc_bi B: FORM calls/rows-mean/max
 * [bd N] ..." to stderr at most every 2 s at an issue, and before any fn4 switch lands (rad_fn4_switch). */
/* B3R (qfn-on-ds lever, hc_readv bits 11-12) counts kernel B3's grouped form beside the call's kernel-A' form, so a read
 * that takes it is counted twice (once A's form, once B3R). */
enum { kFcPf2, kFcTiled, kFcFused, kFcS, kFcG16q, kFcG16pp, kFcG16p, kFcG16, kFcG, kFcRowA, kFcA2, kFcApre, kFcA, kFcB3R, kFcG16x, kFcB3X, kFcN };
static const char* const kFcName[kFcN] = {"pf2", "tiled", "fused", "S", "G16q", "G16pp", "G16p", "G16", "G", "rowA",
                                          "A2", "Apre", "A", "B3R", "G16x", "B3X"};
static std::atomic<unsigned long long> g_fc_calls[16][kFcN], g_fc_rows[16][kFcN], g_fc_bd[16][kFcN];
static std::atomic<long> g_fc_max[16][kFcN];
static std::atomic<long long> g_fc_last{0};
static std::mutex g_fc_m;
static bool fc_on() {
    static const bool on = [] { const char* e = std::getenv("RADIANCE_FN4_FORMCTR"); return e && *e && *e != '0'; }();
    return on;
}
static void fc_dump() {
    std::lock_guard<std::mutex> lk(g_fc_m);
    for (int d = 0; d < 16; ++d) {
        char line[1024];
        int o = std::snprintf(line, sizeof line, "fn4 formctr dev %d readv %d hc_bi %d:", d, hc_readv(), hc_bi());
        bool any = false;
        for (int f = 0; f < kFcN && o < (int)sizeof line - 64; ++f) {
            const unsigned long long c = g_fc_calls[d][f].load(std::memory_order_relaxed);
            if (!c) continue;
            any = true;
            o += std::snprintf(line + o, sizeof line - o, " %s %llu/%.1f/%ld bd %llu;", kFcName[f], c,
                               (double)g_fc_rows[d][f].load(std::memory_order_relaxed) / (double)c,
                               g_fc_max[d][f].load(std::memory_order_relaxed),
                               g_fc_bd[d][f].load(std::memory_order_relaxed));
        }
        if (any) std::fprintf(stderr, "%s\n", line);
    }
    std::fflush(stderr);
}
static void fc_add(int f, long rows, bool bd) {
    if (!fc_on()) return;
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 16) d = 15;
    g_fc_calls[d][f].fetch_add(1, std::memory_order_relaxed);
    g_fc_rows[d][f].fetch_add((unsigned long long)rows, std::memory_order_relaxed);
    if (bd) g_fc_bd[d][f].fetch_add(1, std::memory_order_relaxed);
    long m = g_fc_max[d][f].load(std::memory_order_relaxed);
    while (rows > m && !g_fc_max[d][f].compare_exchange_weak(m, rows, std::memory_order_relaxed)) {}
    const long long now = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count();
    long long last = g_fc_last.load(std::memory_order_relaxed);
    if (now - last < 2000 || !g_fc_last.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
    fc_dump();
}
/* Test hook (measurement only, r4d_hc_pf2_stages): which of PF2's launches run -- 1 the prologue,
 * 2 the down product, 4 the split-K reduce, 8 the up-mix, 16 the codes. A mask other than 31
 * leaves the outputs incomplete; r4d_selftest --perfhcv times the cumulative masks. */
static std::atomic<int> g_hc_pf2_stages{31};
/* qfn-on-ds Q17 (bench only): r4d_hc_tl(1) = the bi_dec read's A' (G16 / G16p) and B3 (16-row groups) launch their TL copies */
static std::atomic<int> g_hc_tl{0};
/* qfn-on-ds round 39 (QUEUE Q70, bench only): r4d_hc_ab(mask) = the served HXS + LE read's ablation copies, unchained launches only --
 * bits 0-1 A' (1 no N arithmetic, 2 no W_down conversion), bits 2-3 B3X (4 no W_up conversion, 8 the sigmoid by rcp). 0 = none. */
static std::atomic<int> g_hc_ab{0};
/* qfn-on-ds round 39 (QUEUE Q70, bench only): r4d_hc_tl_lds(bytes) = dynamic LDS added to the served form's TL launches, so fewer blocks
 * fit a WGP (128 KB of LDS a WGP: + 37,000 B -> 2 of A' (26,704 B static) or B3X (22,528 B) instead of the VGPR-bound 3). 0 = none. */
static std::atomic<int> g_hc_tl_lds{0};
/* qfn-on-ds lever HCO: RADIANCE_FN4_HC_OCC bit mask (read once; r4d_hc_occ sets it): 1 A' G16p, 2 B3 at 16-row groups in their
 * occupancy instances (hc_read_g16p_down_o_kernel / hc_up_w_o_kernel); 4 A' G16 / G16p with the norm rows' loads ahead
 * (hc_g_norm_rows_np; with 1: G16p's onp instance). Lever HCO2 (Qwen loop round 40, QUEUE Q73): 8 the served HXS + LE A' (HCX PRE at
 * NTS 4 with hc_x_lb 3) and 16 the served B3X (hc_b3x_e 1) in their 8-waves-a-SIMD instances (hc_read_g16x_down_o_kernel /
 * hc_up_wx_o_kernel and their chained twins); in any other form bits 8 / 16 change nothing. 0 / unset = today's kernels. -1 until read. */
static std::atomic<int> g_hc_occ{-1};
static int hc_occ() {
    int v = g_hc_occ.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_OCC");
        int want = -1;
        g_hc_occ.compare_exchange_strong(want, (e && *e) ? (std::atoi(e) & 31) : 0, std::memory_order_relaxed);
        v = g_hc_occ.load(std::memory_order_relaxed);
        if (v > 0) std::fprintf(stderr, "radiance: libr4d: lever HCO (RADIANCE_FN4_HC_OCC=%d): the bi_dec read's%s%s%s%s%s (the same "
                                        "bytes)\n", v, (v & 1) ? " A' G16p at the occupancy register budget;" : "",
                                (v & 2) ? " B3 (16-row groups) at the occupancy register budget;" : "",
                                (v & 4) ? " A' G16 / G16p with the norm rows' loads ahead;" : "",
                                (v & 8) ? " lever HCO2: the HXS + LE A' at 8 waves a SIMD (4 blocks a WGP);" : "",
                                (v & 16) ? " lever HCO2: B3X (B3E form) at 8 waves a SIMD (4 blocks a WGP)" : "");
    }
    return v;
}

/* qfn-on-ds (Qwen loop round 7, QUEUE Q17): RADIANCE_FN4_HC_PRE_MIN=N (read once) -- hc_readv bit 9's form (G16pp: the norm
 * scales once a (stream, group), then G16p reading them) only for bi_dec reads of at least N rows; below it the read takes the
 * form bits 8 / 6 give (G16p from 32 rows, else G16). G16 / G16p / G16pp give the same bytes (their notes), so the floor moves
 * no answer. 0 / unset = no floor (bit 9 as before). */
static int hc_pre_min() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_PRE_MIN");
        const int n = (e && *e) ? std::atoi(e) : 0;
        if (n > 0) std::fprintf(stderr, "radiance: libr4d: hc_readv bit 9 (G16pp) from %d rows (RADIANCE_FN4_HC_PRE_MIN)\n", n);
        return n > 0 ? n : 0;
    }();
    return v;
}

/* qfn-on-ds lever HCX (Qwen loop round 34, QUEUE Q56): hc_readv bit 15 (32768, in process) -- the bi_dec read's kernel A' as
 * hc_read_g16x_down (NTS W_down tiles a block, N built once a block) wherever bit 8 would run G16p (>= 32 rows) and rows >=
 * RADIANCE_FN4_HC_X_MIN (default 32); NTS = RADIANCE_FN4_HC_X (4, 5 or 10; default 5; read once). The same bytes as G16p (its
 * note), so neither the bit nor the floor moves an answer. The bench hook r4d_hc_x(NTS) turns it on without the bit (0 = off). */
static int hc_x_ok(int v) { return v == 4 || v == 5 || v == 10 ? v : 0; }
static std::atomic<int> g_hc_x_bench{0};
static int hc_x_width() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_X");
        const int n = (e && *e) ? hc_x_ok(std::atoi(e)) : 0;
        return n > 0 ? n : 5;
    }();
    return v;
}
/* qfn-on-ds round 35 (lever HCX's NPX arm): RADIANCE_FN4_HC_X_NP=1 (read once) = HCX's norm rows with their loads four rows ahead,
 * after the chain wait (hc_g_norm_rows_np); the same bytes. The bench sets the env per arm. */
static bool hc_x_np() {
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_X_NP");
        const bool on = e && *e && *e != '0';
        if (on) std::fprintf(stderr, "radiance: libr4d: lever HCX's NPX arm (RADIANCE_FN4_HC_X_NP): the norm rows' loads four rows ahead "
                                     "after the chain wait (the same bytes)\n");
        return on;
    }();
    return v;
}
/* qfn-on-ds lever XLB (Qwen loop round 38, QUEUE Q67): RADIANCE_FN4_HC_X_LB = 1 / 2 / 3 (a mask, read once) = HCX's PRE form at NTS 4
 * (the hero's HXS: lever SSB's scales, RADIANCE_FN4_HC_X=4) with the W_down ring kept in flight: bit 1 an LDS-only barrier at each
 * tile boundary, bit 2 the group-scale fold reading only its own tile's scales (no mid-tile s_wait_loadcnt 0); the same bytes. The
 * bench hook r4d_hc_x_lb(0..3) overrides the env (-1 = the env). Other NTS / forms: today's. */
static std::atomic<int> g_hc_x_lb_bench{-1};
static int hc_x_lb() {
    const int b = g_hc_x_lb_bench.load(std::memory_order_relaxed);
    if (b >= 0) return b & 3;
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_X_LB");
        const int m = (e && e[0] >= '0' && e[0] <= '3' && e[1] == '\0') ? e[0] - '0' : 0;
        if (m) std::fprintf(stderr, "radiance: libr4d: lever XLB (RADIANCE_FN4_HC_X_LB=%d): HCX's PRE form at 4 tiles a block keeps its W_down "
                                    "ring in flight -- %s%s%s (the same bytes)\n", m, (m & 1) ? "LDS-only tile barriers" : "",
                     (m & 3) == 3 ? " + " : "", (m & 2) ? "the group-scale fold on its own tile's scales" : "");
        return m;
    }();
    return v;
}
/* qfn-on-ds lever PLF (Qwen loop round 100; hc_readv bit 18 = 262144, in process): bit 8's G16p (two W_down tiles a block) from 17 rows
 * instead of 32, where the bi_dec read runs G16 at 17-31 rows = two 16-row groups. Why (q5m1s live stamps, the AgentX c32 point's
 * 4-7-sequence decode passes, card 0): G16 is 84 blocks a group at Flash-Next's lr 320 (20 tiles + the inject tile, x 4 streams), so two
 * groups are 168 blocks against ~160 resident (130 VGPRs: 5 a WGP x 32 WGPs) -- a second round: 20.4 / 21.0 us a call on the pass's path
 * at 20 / 25 rows vs 10.2 at 15 rows (one group); G16p's two groups are 2 x 44 = 88 blocks at 3 a WGP = one round. The same bytes (G16p's
 * note: per tile G16's arithmetic, so every row's bytes are G16's = form G's). HCX (bit 15) keeps its own floor (>= 32 rows). Off = 32. */
static int hc_p_floor() { return (hc_readv() & 262144) ? 17 : 32; }
static int hc_x_min() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_X_MIN");
        const int n = (e && *e) ? std::atoi(e) : 0;
        return n > 0 ? n : 32;
    }();
    return v;
}
static int hc_readv();
static int hc_x() {
    const int b = g_hc_x_bench.load(std::memory_order_relaxed);
    if (b > 0) return b;
    if (!(hc_readv() & 32768)) return 0;
    static const bool said = [] {
        std::fprintf(stderr, "radiance: libr4d: lever HCX (hc_readv bit 15): the bi_dec read's kernel A' with %d W_down tiles a block, "
                             "N built once a block, from %d rows (RADIANCE_FN4_HC_X / _MIN; the same bytes as G16p)\n",
                     hc_x_width(), hc_x_min());
        return true;
    }();
    (void)said;
    return hc_x_width();
}
/* qfn-on-ds lever B3X (Qwen loop round 34, QUEUE Q56): hc_readv bit 16 (65536, in process) -- the bi_dec read's kernel B3 as
 * hc_up_wx (a whole 128-channel quantiser group a block) from RADIANCE_FN4_HC_B3X_MIN rows (default 32); the same bytes as B3. The
 * bench hook r4d_hc_b3x(1) turns it on without the bit. */
static std::atomic<int> g_hc_b3x_bench{0};
static int hc_b3x_min() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_B3X_MIN");
        const int n = (e && *e) ? std::atoi(e) : 0;
        return n > 0 ? n : 32;
    }();
    return v;
}
/* qfn-on-ds lever B3E (Qwen loop round 38): RADIANCE_FN4_HC_B3X_E=1 (read once) = B3X's pass epilogue operands as one batch in the pass's
 * last quarter step (no serial s_wait_loadcnt 0 chain, the next pass's W_up prefetch left in flight); the same bytes. The bench hook
 * r4d_hc_b3x_e(0 / 1) overrides the env (-1 = the env). */
static std::atomic<int> g_hc_b3x_e_bench{-1};
static bool hc_b3x_e() {
    const int b = g_hc_b3x_e_bench.load(std::memory_order_relaxed);
    if (b >= 0) return b == 1;
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_B3X_E");
        const bool on = e && e[0] == '1' && e[1] == '\0';
        if (on) std::fprintf(stderr, "radiance: libr4d: lever B3E (RADIANCE_FN4_HC_B3X_E): B3X's pass epilogue operands issued as one batch "
                                     "in the pass's last quarter step (the same bytes)\n");
        return on;
    }();
    return v;
}
/* qfn-on-ds lever B3D (Qwen loop round 40, QUEUE Q74): RADIANCE_FN4_HC_B3X_D=1 (read once) = the served B3X (B3E's form) with d's LDS
 * rows padded by 8 bf16 (hc_up_wx_d_kernel; no 4-way bank conflict on the d fragment reads); the same bytes. Where B3E's form runs, and
 * (QUEUE Q75) in the bi_dec read's kernel B3 below 32 rows (hc_up_w_d_kernel). The bench hook r4d_hc_b3x_d(0 / 1) overrides the env (-1 =
 * the env). */
static std::atomic<int> g_hc_b3x_d_bench{-1};
static bool hc_b3x_d() {
    const int b = g_hc_b3x_d_bench.load(std::memory_order_relaxed);
    if (b >= 0) return b == 1;
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_B3X_D");
        const bool on = e && e[0] == '1' && e[1] == '\0';
        if (on) std::fprintf(stderr, "radiance: libr4d: lever B3D (RADIANCE_FN4_HC_B3X_D): B3X's d rows in LDS padded by 8 bf16 (no bank "
                                     "conflict on the d fragment reads; the same bytes)\n");
        return on;
    }();
    return v;
}
/* qfn-on-ds lever B3P (Qwen loop round 39, QUEUE Q71): RADIANCE_FN4_HC_B3X_P=N (read once) = kernel B3X with a pair of 16-row groups a
 * block (hc_up_wxp) at reads of >= N rows (N >= 32; 0 / unset = off); the same bytes as B3X. The fn4 switch hc_b3x_p / bench hook
 * r4d_hc_b3x_p(N) overrides the env (-1 = the env). Where it runs it replaces B3E's form (B3P has no batched-epilogue variant). */
static std::atomic<int> g_hc_b3x_p_bench{-1};
static int hc_b3x_p() {
    const int b = g_hc_b3x_p_bench.load(std::memory_order_relaxed);
    if (b >= 0) return b;
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_B3X_P");
        int n = (e && *e) ? std::atoi(e) : 0;
        if (n != 0 && n < 32) n = 32;
        if (n > 0) std::fprintf(stderr, "radiance: libr4d: lever B3P (RADIANCE_FN4_HC_B3X_P=%d): kernel B3X with a pair of 16-row groups "
                                        "a block from %d rows -- each W_up fragment loaded and converted once for both (the same bytes)\n", n, n);
        return n < 0 ? 0 : n;
    }();
    return v;
}
/* qfn-on-ds lever HRF (Qwen loop round 44): RADIANCE_FN4_HC_RF=N (read once) = the served HXS read (A' HXS + LE, B3X B3E + B3D, from
 * the write's scales) as ONE launch, hc_read_hrf, at bi_dec reads of >= N rows (N >= 32; 0 / unset = off): B3X's blocks of a row group
 * start when that group's A' blocks are done instead of after the whole A' grid; the same bytes. The fn4 switch hc_rf / bench hook
 * r4d_hc_rf(N) overrides the env (-1 = the env). */
static std::atomic<int> g_hc_rf_bench{-1};
static int hc_rf() {
    const int b = g_hc_rf_bench.load(std::memory_order_relaxed);
    if (b >= 0) return b;
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_HC_RF");
        int n = (e && *e) ? std::atoi(e) : 0;
        if (n != 0 && n < 32) n = 32;
        if (n > 0) std::fprintf(stderr, "radiance: libr4d: lever HRF (RADIANCE_FN4_HC_RF=%d): the HXS hc read's A' and B3X as one launch from "
                                        "%d rows -- a row group's up product starts when its own A' blocks are done (the same bytes)\n", n, n);
        return n < 0 ? 0 : n;
    }();
    return v;
}
static bool hc_b3x() {
    if (g_hc_b3x_bench.load(std::memory_order_relaxed) > 0) return true;
    if (!(hc_readv() & 65536)) return false;
    static const bool said = [] {
        std::fprintf(stderr, "radiance: libr4d: lever B3X (hc_readv bit 16): the bi_dec read's kernel B3 with a 128-channel quantiser "
                             "group a block, from %d rows (RADIANCE_FN4_HC_B3X_MIN; the same bytes as B3)\n", hc_b3x_min());
        return true;
    }();
    (void)said;
    return true;
}

/* ==================================================== d = silu(W_down @ N / hc) at the PREFILL tile
 *
 * hc_down_tiled_kernel at RT 128 has three costs at a 2048-row chunk: a sixth 64-column tile
 * rebuilds the whole A tile and runs every WMMA for four inject columns; every column tile rebuilds
 * the same N; and slice loads never overlap the WMMAs.
 *
 * This kernel takes NT columns per workgroup, skips n-tiles past the last real column, and issues
 * the next slice's global loads into registers before this slice's WMMAs. A thread stages one
 * fixed 8-wide column of four A rows, so the norm weight is loaded once per slice.
 *
 * Arithmetic and bytes match hc_down_tiled_kernel (same N, W_down decode, 16x16 tiles, K order and
 * hc_down_kchunk split; r4d_selftest checks). With hc_up_mix_wide_kernel, hc_read at
 * Qwen3.8-Flash-Next's shape takes 767 us against 1134 at 2048 rows. */
template <int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_down_wide_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                         const void* __restrict__ downv, long dld,
                         const float* __restrict__ scalein,
                         const unsigned short* __restrict__ injw,
                         unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                         float* __restrict__ part,
                         long rows, long n, int hc, long lr, long ncol, long hrow, long irow,
                         long kc, float wadd) { R4D_IKA_ENTRY();
    constexpr int RT = kWideRT, NT16 = NT / 16;
    constexpr int kKV = kTKT / 8;                              /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;                        /* rows between a thread's A rows */
    constexpr int kAV = RT / kRS;
    constexpr int kBV = (NT * kKV + kThreads - 1) / kThreads;
    /* Waves tile the block 4 (rows) x 2 (columns), each holding two m-tiles and up to four
     * n-tiles: six LDS fragment reads per eight WMMA instead of eight per seven, so the block's
     * reads per k step fall from 64 fragments to 44. A wave's column half is `wave / kDWM`, so
     * waves w and w + 4 (one of each half) share a SIMD. */
    constexpr int kDWM = 4, kDTM = RT / 16 / kDWM, kDTN = (NT16 + 1) / 2;
    static_assert(kDWM * 2 == kWaves && kDTM * 16 * kDWM == RT && RT % kRS == 0,
                  "the waves cover the tile, whole A rows a pass");
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    const long r0 = (long)blockIdx.y * RT;
    const long c0 = (long)blockIdx.x * NT;
    const long ka = (long)blockIdx.z * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || c0 >= ncol || ka >= HN) return;
    const int nlive = (ncol - c0 >= NT) ? NT16 : (int)((ncol - c0 + 15) / 16);

    const int k8a = (tid % kKV) * 8, ar = tid / kKV;
    long arow[kAV];
#pragma unroll
    for (int i = 0; i < kAV; ++i) {
        const long r = r0 + ar + i * kRS;
        arow[i] = r < rows ? r : rows - 1;
    }

    /* The bf16-weight form stages through a native vector: in uint4 LLVM 24 keeps these arrays in
     * scratch. The fp8 form is promoted either way and keeps uint4, at its tuned register count. */
    using Stg = std::conditional_t<F8, uint4, r4d_u32x4>;
    Stg pa[kAV];
    float psc[kAV], pw[8];
    Stg pb[kBV];
    float pbs[kBV];
    auto fetch = [&](long k0) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            pa[i]  = *(const Stg*)(h + arow[i] * hrow + k0 + k8a);
            psc[i] = scalein[arow[i] * kHcMax + c];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) pw[e] = w[k0 + k8a + e];
#pragma unroll
        for (int b = 0; b < kBV; ++b) {
            const int idx = tid + b * kThreads, tt = idx / kKV, k8 = (idx % kKV) * 8;
            if (idx >= NT * kKV || tt >= nlive * 16) continue;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            const long k = k0 + k8;
            if (F8 && col < lr) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const uint2 cc = *(const uint2*)(row + k);
                pb[b]  = Stg{cc.x, cc.y, 0u, 0u};
                pbs[b] = ((const float*)(row + HN))[k / r4d_hc8::kDownGroup];
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                pb[b] = *(const Stg*)(src + k);
            }
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            float f8v[8];
            bf8_f(pa[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * psc[i] * (pw[e] + wadd);
            *(uint4*)(sA + (ar + i * kRS) * kTAP + k8a) = f2bf8(f8v);
        }
#pragma unroll
        for (int b = 0; b < kBV; ++b) {
            const int idx = tid + b * kThreads, tt = idx / kKV, k8 = (idx % kKV) * 8;
            if (idx >= NT * kKV || tt >= nlive * 16) continue;
            long col = c0 + tt; if (col >= ncol) col = ncol - 1;
            Stg v = pb[b];
            if constexpr (F8) {
                if (col < lr) {
                    float f[8];
                    e4m3x8(v.x, v.y, f);
#pragma unroll
                    for (int e = 0; e < 8; ++e) f[e] = f[e] * pbs[b];
                    v = f2bf8(f);
                }
            }
            *(Stg*)(sB + tt * kTAP + k8) = v;
        }
    };

    const int wm = wave % kDWM, nb = (wave / kDWM) * kDTN;     /* first m-tile / n-tile */
    v8f acc[kDTM][kDTN];
#pragma unroll
    for (int i = 0; i < kDTM; ++i)
#pragma unroll
        for (int j = 0; j < kDTN; ++j) acc[i][j] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(ka);
    for (long k0 = ka; k0 < kb; k0 += kTKT) {
        __syncthreads();
        stage();
        __syncthreads();
        if (k0 + kTKT < kb) fetch(k0 + kTKT);
        /* Each fragment is read once a k step and taken to every tile of the wave that uses it;
         * each accumulator still sees its k steps in ascending order. */
#pragma unroll
        for (int ks = 0; ks < kTKT / 16; ++ks) {
            v8bf af[kDTM];
#pragma unroll
            for (int i = 0; i < kDTM; ++i)
                af[i] = frag(sA, kTAP, (wm * kDTM + i) * 16, ks * 16, lane);
#pragma unroll
            for (int j = 0; j < kDTN; ++j) {
                if (nb + j >= nlive) continue;
                const v8bf bf = frag(sB, kTAP, (nb + j) * 16, ks * 16, lane);
#pragma unroll
                for (int i = 0; i < kDTM; ++i) acc[i][j] = mma(af[i], bf, acc[i][j]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int j = 0; j < kDTN; ++j) {
        if (nb + j >= nlive) continue;
        const long col = c0 + (nb + j) * 16 + nn;
        if (col >= ncol) continue;
#pragma unroll
        for (int i = 0; i < kDTM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + (wm * kDTM + i) * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[i][j][e];
                if (part)          part[((long)blockIdx.z * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
    }
}

/* Eight elements of row j of W_up at k as staged bf16: the stored bf16, or eight E4M3 codes decoded
 * with their group's scale. A group is a multiple of sixteen codes, so eight aligned codes never
 * straddle two groups. */

template <bool F8>
__device__ __forceinline__ uint4 hc_up_stage(const void* __restrict__ upv, long uld, long j, long k,
                                            long lr) {
    if constexpr (F8) {
        const unsigned char* row = (const unsigned char*)upv + j * uld;
        return e4m3x8_bf16(row + k, ((const float*)(row + lr))[k / r4d_hc8::up_group(lr)]);
    } else {
        return *(const uint4*)((const unsigned short*)upv + j * lr + k);
    }
}

/* ==================================================== u = sigmoid(W_up @ d), tiled
 *
 * C[RT rows, NT channels] over K = lowrank. Same tiling; the A tile is `d` straight from scratch
 * and the K loop is five passes. No K-split: hn/NT is already 160 workgroups. */
template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void hc_up_tiled_kernel(const void* __restrict__ upv, long uld,
                        const unsigned short* __restrict__ dbuf,
                        unsigned short* __restrict__ ubuf, long rows, long hn, long lr) { R4D_IKA_ENTRY();
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long j0 = (long)blockIdx.x * NT;
    if (r0 >= rows || j0 >= hn) return;

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = *(const uint4*)(dbuf + r * lr + k);
            *(uint4*)(sA + rr * kTAP + k8) = v;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long j = j0 + tt; if (j >= hn) j = hn - 1;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, j, k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }

    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long j = j0 + nt * 16 + nn;
            if (j >= hn) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r < rows) ubuf[r * hn + j] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
}

/* ==================================== hc_read, kernels B and B2 in one launch, tiled
 *
 * `x = mean_c( u[c] * N[c] )` without materialising `u`. The tile is over (stream, channel) pairs,
 * so all hc terms of a channel's mean are in one workgroup (see the file header).
 *
 * The B tile becomes hc runs of NT/hc rows of W_up (same bytes), and a workgroup owns only
 * NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
 * covering workgroups quantise the group from the bf16 the others wrote. That tail runs on the
 * same 20 workgroups hc_mix would use, so it costs less than the launch it saves.
 *
 * Bit-identical to the unfused pair: `u` and `N` are narrowed to bf16 where hc_mix would read them
 * back, both pass through LDS as bf16, and the sum over c ascends. */
template <int RT, int NT, bool F8, bool I8 = false, bool P64 = false>
__device__ __forceinline__ void hc_up_mix_tiled_kernel_body(const void* __restrict__ upv, long uld,
                            const unsigned short* __restrict__ dbuf,
                            const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const float* __restrict__ scalein,
                            unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                            long rows, long n, int hc, long lr, long hrow, long xrow,
                            long qrow, long srow, long rqrow, long rsrow, float wadd) {
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    __shared__ unsigned short s_u[RT * NT];
    __shared__ unsigned short s_N[RT * NT];
    __shared__ long           s_j[NT];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = NT / hc;                       /* channels this workgroup owns */
    const long r0  = (long)blockIdx.y * RT;
    const long i0  = (long)blockIdx.x * ipb;
    if (r0 >= rows) return;

    /* The column map, once: tile column t is sub-stream t % hc of channel i0 + t / hc. */
    if (tid < NT) s_j[tid] = (long)(tid % hc) * n + i0 + tid / hc;
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* The WMMA of one staged pass. */
    auto mma = [&]() {
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    };

    /* At the decode tile (RT 32, E4M3, lr a whole number of passes) the K loop is
     * software-pipelined: a pass issues the next pass's loads before staging its own from
     * registers, and the mix's operands are loaded with the first pass. Addresses are computed
     * once, nothing branches and the barriers order LDS only (hc_lds_barrier), so the waits stay
     * partial; the kernel is bound less by memory than by its staging, barriers and WMMA. The
     * staged values are the loop's own, in the same order: bit-identical. */
    constexpr int  kAPer = RT * (kTKT / 8) / kThreads, kBPer = NT * (kTKT / 8) / kThreads;
    constexpr int  kNPer = RT * NT / kThreads;
    /* fn4 hc_upmix (decode, P64): the same pipeline at the 64-row tile, two A vectors a thread. */
    constexpr bool kPipe = F8 && ((RT == 32 && kAPer == 1) || (P64 && RT == 64 && kAPer == 2))
                           && kBPer * kThreads == NT * (kTKT / 8) && kNPer * kThreads == RT * NT;
    const bool pipe = kPipe && lr % kTKT == 0;
    float nh[kPipe ? kNPer : 1], nw[kPipe ? kNPer : 1], nsc[kPipe ? kNPer : 1];
    if constexpr (kPipe) {
        if (pipe) {
            const int nit = (int)(lr / kTKT), G = (int)r4d_hc8::up_group(lr);
            constexpr int kAP = kAPer > 0 ? kAPer : 1;
            const int rrA = tid / (kTKT / 8), k8A = (tid % (kTKT / 8)) * 8;
            const unsigned short* ap[kAP];
#pragma unroll
            for (int ia = 0; ia < kAP; ++ia) {
                long rA = r0 + rrA + ia * (kThreads / (kTKT / 8));
                if (rA >= rows) rA = rows - 1;
                ap[ia] = dbuf + rA * lr + k8A;
            }
            const unsigned char* bp[kBPer];
            int k8B[kBPer], ttB[kBPer];
#pragma unroll
            for (int b = 0; b < kBPer; ++b) {
                const int idx = tid + b * kThreads;
                ttB[b] = idx / (kTKT / 8);
                k8B[b] = (idx % (kTKT / 8)) * 8;
                bp[b]  = (const unsigned char*)upv + s_j[ttB[b]] * uld;
            }
            uint4 ca[kAP];
#pragma unroll
            for (int ia = 0; ia < kAP; ++ia) ca[ia] = *(const uint4*)ap[ia];
            uint2 cb[kBPer];
            float cs[kBPer];
#pragma unroll
            for (int b = 0; b < kBPer; ++b) {
                cb[b] = *(const uint2*)(bp[b] + k8B[b]);
                cs[b] = ((const float*)(bp[b] + lr))[k8B[b] / G];
            }
#pragma unroll
            for (int q2 = 0; q2 < kNPer; ++q2) {
                const int  idx = tid + q2 * kThreads;
                const int  rl = idx / NT, rem = idx - rl * NT;
                const int  c  = rem / ipb, ii = rem - c * ipb;
                long r = r0 + rl;
                if (r >= rows) r = rows - 1;
                const long j = (long)c * n + i0 + ii;
                nh[q2]  = bf2f(h[r * hrow + j]);
                nsc[q2] = scalein[r * kHcMax + c];
                nw[q2]  = w[j];
            }
            for (int it = 0; it < nit; ++it) {
                /* The next pass's operands; after the last pass the first's again, in bounds. */
                const int kn = it + 1 < nit ? (it + 1) * kTKT : 0;
                uint4 na[kAP];
#pragma unroll
                for (int ia = 0; ia < kAP; ++ia) na[ia] = *(const uint4*)(ap[ia] + kn);
                uint2 nb[kBPer];
                float ns[kBPer];
#pragma unroll
                for (int b = 0; b < kBPer; ++b) {
                    nb[b] = *(const uint2*)(bp[b] + kn + k8B[b]);
                    ns[b] = ((const float*)(bp[b] + lr))[(kn + k8B[b]) / G];
                }
                hc_lds_barrier();
#pragma unroll
                for (int ia = 0; ia < kAP; ++ia)
                    *(uint4*)(sA + (rrA + ia * (kThreads / (kTKT / 8))) * kTAP + k8A) = ca[ia];
#pragma unroll
                for (int b = 0; b < kBPer; ++b)
                    *(uint4*)(sB + ttB[b] * kTAP + k8B[b]) = e4m3x8_bf16v(cb[b], cs[b]);
                hc_lds_barrier();
                mma();
#pragma unroll
                for (int ia = 0; ia < kAP; ++ia) ca[ia] = na[ia];
#pragma unroll
                for (int b = 0; b < kBPer; ++b) {
                    cb[b] = nb[b];
                    cs[b] = ns[b];
                }
            }
        }
    }

    if (!pipe)
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, s_j[tt], k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
        mma();
    }
    /* N in a separate coalesced pass: in the WMMA epilogue consecutive lanes hold consecutive
     * sub-streams, so reading `h` there would stride n elements per lane. Here consecutive threads
     * take consecutive channels of one sub-stream, as in hc_mix. */
    if (pipe) {
#pragma unroll
        for (int q2 = 0; q2 < (kPipe ? kNPer : 1); ++q2) {
            const int  idx = tid + q2 * kThreads;
            const int  rl = idx / NT, rem = idx - rl * NT;
            const int  c  = rem / ipb, ii = rem - c * ipb;
            if (r0 + rl < rows) s_N[rl * NT + ii * hc + c] = f2bf(nh[q2] * nsc[q2] * (nw[q2] + wadd));
        }
    } else
    for (int idx = tid; idx < RT * NT; idx += kThreads) {
        const int  rl = idx / NT, rem = idx - rl * NT;
        const int  c  = rem / ipb, ii = rem - c * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long j = (long)c * n + i0 + ii;
        s_N[rl * NT + ii * hc + c] =
            f2bf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
    }

    /* u from the accumulators. */
    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const int  t = nt * 16 + nn;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                s_u[(r - r0) * NT + t] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RT * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const unsigned short* const up_ = s_u + rl * NT + ii * hc;
        const unsigned short* const np_ = s_N + rl * NT + ii * hc;
        float a = 0.0f;
        for (int c = 0; c < hc; ++c) a += bf2f(up_[c]) * bf2f(np_[c]);
        x[r * xrow + i0 + ii] = f2bf(a * inv_hc);
    }
    if (!q || !ctr) return;

    /* The group's last workgroup quantises it; `nb` workgroups cover one 128-channel group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (gridDim.x / nb) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* The rotated codes need a whole wave per row, while the codes below use kThreads / RT threads
     * per row, so the rotation walks the tile's rows a wave at a time first. */
    /* Both finishers below load what they read before using any of it (the rotation every row
     * of the wave's, the codes a thread's four-channel runs) rather than one dependent load at a
     * time, since the tail of this kernel is one block's latency chain. The codes' amax is over
     * the same 128 values, so the result is bit-identical. */
    if (rq) {
        const long gb = (i0 / kUpTB) * kUpTB;
        constexpr int kRPW = (RT + kWaves - 1) / kWaves;   /* rows a wave */
        float v[kRPW][4];
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            const unsigned short* const xr = x + (r < rows ? r : rows - 1) * xrow + gb;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] = bf2f(xr[lane * 4 + j]);
        }
#pragma unroll
        for (int i = 0; i < kRPW; ++i) {
            const long r = r0 + wave + i * kWaves;
            if (wave + i * kWaves >= RT || r >= rows) break;
            hc_rot_group(v[i], lane, rq + r * rqrow + gb, rqs + r * rsrow + gb / kUpTB);
        }
    }

    constexpr int kTPR = kThreads / RT;             /* threads a row; RT divides kThreads */
    constexpr int kRuns = (kUpTB / 4) / kTPR;       /* a thread's four-channel runs */
    const int  rl = tid / kTPR, lr_ = tid % kTPR;
    const long r  = r0 + rl;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float xv[kRuns][4];
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[u][j] = bf2f(xr[(lr_ + u * kTPR) * 4 + j]);
    float m = 0.0f;
#pragma unroll
    for (int u = 0; u < kRuns; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(xv[u][j]));
    m = r4d_xor_max<kTPR>(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lr_ == 0) qs[r * srow + base / kUpTB] = sc;
#pragma unroll
    for (int u = 0; u < kRuns; ++u) {
        const int c4 = (lr_ + u * kTPR) * 4;
        const uint32_t pk = q8_pack4<I8>(xv[u][0], xv[u][1], xv[u][2], xv[u][3], inv);
        *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
    }
}

/* fn4 hc_upmix (decode): the 64-row tile pipelined (P64) -- one launch the 33-64-row step, mix_up read once. */
template <int RT, int NT, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_tiled_p64_kernel(const void* __restrict__ upv, long uld,
                                const unsigned short* __restrict__ dbuf,
                                const unsigned short* __restrict__ h, const float* __restrict__ w,
                                const float* __restrict__ scalein,
                                unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                                float* __restrict__ qs, unsigned char* __restrict__ rq,
                                float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                                long rows, long n, int hc, long lr, long hrow, long xrow,
                                long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    hc_up_mix_tiled_kernel_body<RT, NT, F8, I8, true>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
}
/* The plain and chained forms (r4d_chain.h): every block leaves through the wrapper. */
template <int RT, int NT, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_tiled_kernel(const void* __restrict__ upv, long uld,
                            const unsigned short* __restrict__ dbuf,
                            const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const float* __restrict__ scalein,
                            unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                            long rows, long n, int hc, long lr, long hrow, long xrow,
                            long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    hc_up_mix_tiled_kernel_body<RT, NT, F8, I8>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
}
template <int RT, int NT, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_up_mix_tiled(const void* __restrict__ upv, long uld,
                            const unsigned short* __restrict__ dbuf,
                            const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const float* __restrict__ scalein,
                            unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                            long rows, long n, int hc, long lr, long hrow, long xrow,
                            long qrow, long srow, long rqrow, long rsrow, float wadd) {
    r4d_chain_wait();
    hc_up_mix_tiled_kernel_body<RT, NT, F8, I8>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
    r4d_chain_done();
}

/* The tiled up-mix with its K passes unpipelined, for r4d_hc_read_pin_decode(1) (see the
 * two-grid decode kernels above). */
template <int RT, int NT, bool F8, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_tiled_2grid_kernel(const void* __restrict__ upv, long uld,
                            const unsigned short* __restrict__ dbuf,
                            const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const float* __restrict__ scalein,
                            unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                            long rows, long n, int hc, long lr, long hrow, long xrow,
                            long qrow, long srow, long rqrow, long rsrow, float wadd) { R4D_IKA_ENTRY();
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];
    __shared__ unsigned short s_u[RT * NT];
    __shared__ unsigned short s_N[RT * NT];
    __shared__ long           s_j[NT];

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = NT / hc;                       /* channels this workgroup owns */
    const long r0  = (long)blockIdx.y * RT;
    const long i0  = (long)blockIdx.x * ipb;
    if (r0 >= rows) return;

    /* The column map, once: tile column t is sub-stream t % hc of channel i0 + t / hc. */
    if (tid < NT) s_j[tid] = (long)(tid % hc) * n + i0 + tid / hc;
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
        for (int idx = tid; idx < RT * (kTKT / 8); idx += kThreads) {
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long r = r0 + rr; if (r >= rows) r = rows - 1;
            const long ka = k0 + k8;
            uint4 va = make_uint4(0u, 0u, 0u, 0u);
            if (ka + 8 <= lr) va = *(const uint4*)(dbuf + r * lr + ka);
            *(uint4*)(sA + rr * kTAP + k8) = va;
        }
        for (int idx = tid; idx < NT * (kTKT / 8); idx += kThreads) {
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const long k = k0 + k8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k + 8 <= lr) v = hc_up_stage<F8>(upv, uld, s_j[tt], k, lr);
            *(uint4*)(sB + tt * kTAP + k8) = v;
        }
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sA, kTAP, mt, sB, kTAP, nt, lane, acc[im][in]);
            }
        }
    }
    /* N in a separate coalesced pass: in the WMMA epilogue consecutive lanes hold consecutive
     * sub-streams, so reading `h` there would stride n elements per lane. Here consecutive threads
     * take consecutive channels of one sub-stream, as in hc_mix. */
    for (int idx = tid; idx < RT * NT; idx += kThreads) {
        const int  rl = idx / NT, rem = idx - rl * NT;
        const int  c  = rem / ipb, ii = rem - c * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long j = (long)c * n + i0 + ii;
        s_N[rl * NT + ii * hc + c] =
            f2bf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c] * (w[j] + wadd));
    }

    /* u from the accumulators. */
    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const int  t = nt * 16 + nn;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + mt * 16 + e0 + e;
                if (r >= rows) continue;
                s_u[(r - r0) * NT + t] = f2bf(sigmoidf_(acc[im][in][e]));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    for (int idx = tid; idx < RT * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const unsigned short* const up_ = s_u + rl * NT + ii * hc;
        const unsigned short* const np_ = s_N + rl * NT + ii * hc;
        float a = 0.0f;
        for (int c = 0; c < hc; ++c) a += bf2f(up_[c]) * bf2f(np_[c]);
        x[r * xrow + i0 + ii] = f2bf(a * inv_hc);
    }
    if (!q || !ctr) return;

    /* The group's last workgroup quantises it; `nb` workgroups cover one 128-channel group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = blockIdx.y * (gridDim.x / nb) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* The rotated codes need a whole wave per row, while the codes below use kThreads / RT threads
     * per row, so the rotation walks the tile's rows a wave at a time first. */
    if (rq) {
        const long gb = (i0 / kUpTB) * kUpTB;
        for (int rl = wave; rl < RT; rl += kWaves) {
            const long r = r0 + rl;
            if (r >= rows) break;
            const unsigned short* const xr = x + r * xrow + gb;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
            hc_rot_group(v, lane, rq + r * rqrow + gb, rqs + r * rsrow + gb / kUpTB);
        }
    }

    constexpr int kTPR = kThreads / RT;             /* threads a row; RT divides kThreads */
    const int  rl = tid / kTPR, lr_ = tid % kTPR;
    const long r  = r0 + rl;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    float m = 0.0f;
    for (int t = lr_; t < kUpTB; t += kTPR) m = fmaxf(m, fabsf(bf2f(xr[t])));
    m = r4d_xor_max<kTPR>(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lr_ == 0) qs[r * srow + base / kUpTB] = sc;
    for (int d = lr_; d < kUpTB / 4; d += kTPR) {
        const int c4 = d * 4;
        const uint32_t pk = q8_pack4<I8>(bf2f(xr[c4 + 0]), bf2f(xr[c4 + 1]), bf2f(xr[c4 + 2]),
                                         bf2f(xr[c4 + 3]), inv);
        *(unsigned*)(q + r * qrow + base + c4) = (unsigned)pk;
    }
}

/* ==================================== hc_read, kernels B and B2 in one launch at the prefill tile
 *
 * At RT 128 hc_up_mix_tiled_kernel's two staging planes plus the A tile take 58 KiB of LDS (one
 * workgroup per CU), and the unfused pair moves 42 MB through `ubuf` each way per call at a
 * 2048-row chunk, plus a third launch.
 *
 * Neither plane is needed when a lane holds every sub-stream of a channel: a WMMA accumulator gives
 * lane `l` column `l & 15` of each 16-column n-tile, so with n-tile `c` holding sub-stream c of the
 * workgroup's sixteen channels, a channel's hc terms are one lane's `acc[c]`. N is staged once,
 * coalesced, into the A tile's LDS after the K loop. LDS use equals the unfused up product's.
 *
 * Bit-identical to the unfused pair: `u` and N are narrowed to bf16 as hc_mix reads them, and the
 * sum over c ascends in the same `a += u * N` form. fp8 codes come via the arrival counter, as in
 * hc_up_mix_tiled_kernel.
 *
 * MW = RT / 128 m-tiles per wave: 128 here (one), 256 in the PF2 form over its decoded mix_up (two,
 * so each B fragment read feeds two WMMAs). The accumulators are one flat array, acc[mi * HC + c],
 * because an [MW][HC] array changes gfx1201's register allocation for the 128-row form. Rows keep
 * their place in a 16-row tile at either RT, so both produce the same bytes. */
template <int HC, bool F8, int RT = kWideRT>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_wide_kernel(const void* __restrict__ upv, long uld,
                           const unsigned short* __restrict__ dbuf,
                           const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const float* __restrict__ scalein,
                           unsigned short* __restrict__ x,
                           long rows, long n, long lr, long hrow, long xrow, float wadd) { R4D_IKA_ENTRY();
    constexpr int CH = kWideCH, NT = HC * CH;
    constexpr int MW = RT / 16 / kWaves;                        /* m-tiles a wave */
    static_assert(MW >= 1 && MW * 16 * kWaves == RT, "the waves cover the rows");
    static_assert(RT * NT <= RT * kTAP, "N must fit in the A tile's LDS");
    __shared__ unsigned short sA[RT * kTAP];
    __shared__ unsigned short sB[NT * kTAP];

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;

    /* Every global load is issued a step early. The mix's `h` (42 MB per call at a 2048-row chunk,
     * needed only after the product) is loaded into registers before the K loop so its latency
     * hides under the matrix work, and the loop holds the next slice's A rows and weight codes in
     * registers during this slice's WMMA, as in hc_down_wide_kernel. Output is unchanged.
     *
     * A thread's slots are fixed: A and B rows `tid / 8 + 32 i` at column `(tid % 8) * 8` of a
     * slice, and for N the (row, sub-stream, eight channels) that idx `tid + 256 i` names. */
    constexpr int kKV = kTKT / 8;                               /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;                         /* rows between a thread's rows */
    constexpr int kAV = RT / kRS, kBV = NT / kRS;
    constexpr int kNV = RT * HC * (CH / 8) / kThreads;
    static_assert(RT % kRS == 0 && NT % kRS == 0 && (RT * HC * (CH / 8)) % kThreads == 0,
                  "every thread stages whole vectors");
    const int k8a = (tid % kKV) * 8, tr = tid / kKV;

    uint4 pn[kNV];
    float pns[kNV];
#pragma unroll
    for (int i = 0; i < kNV; ++i) {
        const int  idx = tid + i * kThreads;
        const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
        const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
        const long r  = r0 + rl;
        pn[i] = make_uint4(0u, 0u, 0u, 0u);
        pns[i] = 0.0f;
        if (r < rows) {
            pn[i]  = *(const uint4*)(h + r * hrow + (long)c * n + i0 + i8);
            pns[i] = scalein[r * kHcMax + c];
        }
    }

    uint4 pa[kAV], pb[kBV];
    float pbs[kBV];
    auto fetch = [&](long k0) {
        const long k = k0 + k8a;
        const bool in = k + 8 <= lr;
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            long r = r0 + tr + i * kRS; if (r >= rows) r = rows - 1;
            pa[i] = in ? *(const uint4*)(dbuf + r * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
        /* Tile row tt is sub-stream tt / CH of channel i0 + tt % CH. */
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            const int  tt = tr + i * kRS;
            const long j  = (long)(tt / CH) * n + i0 + tt % CH;
            pb[i] = make_uint4(0u, 0u, 0u, 0u);
            pbs[i] = 0.0f;
            if (!in) continue;
            if constexpr (F8) {
                const unsigned char* row = (const unsigned char*)upv + j * uld;
                const uint2 cc = *(const uint2*)(row + k);
                pb[i]  = make_uint4(cc.x, cc.y, 0u, 0u);
                pbs[i] = ((const float*)(row + lr))[k / r4d_hc8::up_group(lr)];
            } else {
                pb[i] = *(const uint4*)((const unsigned short*)upv + j * lr + k);
            }
        }
    };

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(0);
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kAV; ++i) *(uint4*)(sA + (tr + i * kRS) * kTAP + k8a) = pa[i];
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            uint4 v = pb[i];
            if constexpr (F8) {
                float f[8];
                e4m3x8(v.x, v.y, f);
#pragma unroll
                for (int e = 0; e < 8; ++e) f[e] = f[e] * pbs[i];
                v = k0 + k8a + 8 <= lr ? f2bf8(f) : make_uint4(0u, 0u, 0u, 0u);
            }
            *(uint4*)(sB + (tr + i * kRS) * kTAP + k8a) = v;
        }
        __syncthreads();
        if (k0 + kTKT < lr) fetch(k0 + kTKT);
        /* A's fragments are read once per k step and used for every n-tile, B's for every m-tile.
         * Each accumulator still sees its k steps in ascending order. */
#pragma unroll
        for (int ks = 0; ks < kTKT / 16; ++ks) {
            v8bf af[MW];
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                af[mi] = frag(sA, kTAP, (wave * MW + mi) * 16, ks * 16, lane);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8bf bf = frag(sB, kTAP, c * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * HC + c] = mma(af[mi], bf, acc[mi * HC + c]);
            }
        }
    }
    __syncthreads();

    /* N for the tile, [RT][HC][CH] bf16 in the A tile's LDS, from the `h` loaded before the loop. */
    unsigned short* const sN = sA;
#pragma unroll
    for (int i = 0; i < kNV; ++i) {
        const int  idx = tid + i * kThreads;
        const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
        const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
        if (r0 + rl >= rows) continue;
        const long j  = (long)c * n + i0 + i8;
        float f8v[8];
        bf8_f(pn[i], f8v);
#pragma unroll
        for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * pns[i] * (w[j + e] + wadd);
        *(uint4*)(sN + (rl * HC + c) * CH + i8) = f2bf8(f8v);
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)HC;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int  rl = (wave * MW + mi) * 16 + e0 + e;
            const long r  = r0 + rl;
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c)
                a += bf2f(f2bf(sigmoidf_(acc[mi * HC + c][e]))) * bf2f(sN[(rl * HC + c) * CH + nn]);
            if (r < rows) x[r * xrow + i0 + nn] = f2bf(a * inv_hc);
        }
}

/* fn4 hc_upmix (prefill): PF2's up product and mix (hc_up_mix_wide_kernel<4, false, 256> over the decoded
 * bf16 mix_up) at other tiles. A workgroup owns RT rows and CH channels of every sub-stream: n-tile t is
 * sub-stream t / (CH / 16), channels (t % (CH / 16)) * 16 .. + 15, so a lane still holds every sub-stream
 * of its channels (lane l, column l & 15 of each n-tile). CH 32 makes each (row, sub-stream) run of the
 * mix's `h` 64 contiguous bytes (32 at CH 16) and halves the workgroups that re-stage `d`; PRE false
 * loads `h` after the K loop instead of holding it in registers across it (201 VGPRs at RT 256).
 * Bit-identical: every u is the same WMMA chain over the same five K slices (k-steps ascending), narrowed
 * to bf16 as before; N is the same expression on the same operands; the mix sums c ascending in the same
 * `a += u * N` form. LDS: the staging tiles, then N in their union ([RT][4][CH] bf16). */
template <int RT, int CH, bool PRE>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_pf3_kernel(const unsigned short* __restrict__ ub, long lr_,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          long rows, long n, long lr, long hrow, long xrow, float wadd) { R4D_IKA_ENTRY();
    constexpr int HC = 4, NT = HC * CH, NTT = NT / 16, PPC = CH / 16;
    constexpr int MW = RT / 16 / kWaves;
    static_assert(MW >= 1 && MW * 16 * kWaves == RT && CH % 16 == 0, "the waves cover the rows");
    static_assert(RT * HC * CH <= (RT + NT) * kTAP, "N must fit in the staging tiles' LDS");
    __shared__ unsigned short sAB[(RT + NT) * kTAP];
    unsigned short* const sA = sAB;
    unsigned short* const sB = sAB + RT * kTAP;
    (void)lr_;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;

    constexpr int kKV = kTKT / 8, kRS = kThreads / kKV;
    constexpr int kAV = RT / kRS, kBV = NT / kRS;
    constexpr int kNV = RT * HC * (CH / 8) / kThreads;
    static_assert(RT % kRS == 0 && NT % kRS == 0 && (RT * HC * (CH / 8)) % kThreads == 0,
                  "every thread stages whole vectors");
    const int k8a = (tid % kKV) * 8, tr = tid / kKV;

    uint4 pn[kNV];
    float pns[kNV];
    auto loadN = [&]() {
#pragma unroll
        for (int i = 0; i < kNV; ++i) {
            const int  idx = tid + i * kThreads;
            const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
            const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
            const long r  = r0 + rl;
            pn[i] = make_uint4(0u, 0u, 0u, 0u);
            pns[i] = 0.0f;
            if (r < rows) {
                pn[i]  = *(const uint4*)(h + r * hrow + (long)c * n + i0 + i8);
                pns[i] = scalein[r * kHcMax + c];
            }
        }
    };
    if constexpr (PRE) loadN();

    uint4 pa[kAV], pb[kBV];
    auto fetch = [&](long k0) {
        const long k = k0 + k8a;
        const bool in = k + 8 <= lr;
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            long r = r0 + tr + i * kRS; if (r >= rows) r = rows - 1;
            pa[i] = in ? *(const uint4*)(dbuf + r * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
        /* Tile row tt is sub-stream tt / CH of channel i0 + tt % CH. */
#pragma unroll
        for (int i = 0; i < kBV; ++i) {
            const int  tt = tr + i * kRS;
            const long j  = (long)(tt / CH) * n + i0 + tt % CH;
            pb[i] = in ? *(const uint4*)(ub + j * lr + k) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    v8f acc[MW * NTT];
#pragma unroll
    for (int c = 0; c < MW * NTT; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch(0);
    for (long k0 = 0; k0 < lr; k0 += kTKT) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kAV; ++i) *(uint4*)(sA + (tr + i * kRS) * kTAP + k8a) = pa[i];
#pragma unroll
        for (int i = 0; i < kBV; ++i) *(uint4*)(sB + (tr + i * kRS) * kTAP + k8a) = pb[i];
        __syncthreads();
        if (k0 + kTKT < lr) fetch(k0 + kTKT);
#pragma unroll
        for (int ks = 0; ks < kTKT / 16; ++ks) {
            v8bf af[MW];
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                af[mi] = frag(sA, kTAP, (wave * MW + mi) * 16, ks * 16, lane);
#pragma unroll
            for (int t = 0; t < NTT; ++t) {
                const v8bf bf = frag(sB, kTAP, t * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * NTT + t] = mma(af[mi], bf, acc[mi * NTT + t]);
            }
        }
    }
    if constexpr (!PRE) loadN();
    __syncthreads();

    /* N for the tile, [RT][HC][CH] bf16, in the staging tiles' LDS. */
    unsigned short* const sN = sAB;
#pragma unroll
    for (int i = 0; i < kNV; ++i) {
        const int  idx = tid + i * kThreads;
        const int  rl = idx / (HC * CH / 8), rem = idx % (HC * CH / 8);
        const int  c  = rem / (CH / 8), i8 = (rem % (CH / 8)) * 8;
        if (r0 + rl >= rows) continue;
        const long j  = (long)c * n + i0 + i8;
        float f8v[8];
        bf8_f(pn[i], f8v);
#pragma unroll
        for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * pns[i] * (w[j + e] + wadd);
        *(uint4*)(sN + (rl * HC + c) * CH + i8) = f2bf8(f8v);
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)HC;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
#pragma unroll
        for (int pp = 0; pp < PPC; ++pp)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int  rl = (wave * MW + mi) * 16 + e0 + e;
                const long r  = r0 + rl;
                const int  ch = pp * 16 + nn;
                float a = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c)
                    a += bf2f(f2bf(sigmoidf_(acc[mi * NTT + c * PPC + pp][e]))) * bf2f(sN[(rl * HC + c) * CH + ch]);
                if (r < rows) x[r * xrow + i0 + ch] = f2bf(a * inv_hc);
            }
}

/* fn4 hc_upmix 5 (prefill): PF2's up product and mix with the stock tile (RT 256 rows, 16 channels of every
 * sub-stream, two m-tiles a wave) but the CU freed: the A operand (d, 1.3 MB at 2048 rows, L2-resident) is read as
 * WMMA fragments straight from global memory (fragGo: the same row / k layout frag() reads from LDS, rows past
 * `rows` clamped as the stock staging clamps them), a slice ahead; only B (mix_up, 64 rows x 64 k a slice) goes
 * through LDS, double-buffered, one barrier a slice; and N is computed per lane in registers before the K loop
 * (each lane's 2 x 4 x 8 values, (h * scale) * (w + wadd) narrowed to bf16 as the stock sN holds them). LDS 17 KB
 * instead of 43.5, so two or three workgroups share a CU and one's epilogue overlaps another's WMMA (133: the stock
 * form at one workgroup a CU, 59.7 TFLOP/s, 268 GB/s). Bit-identical: each accumulator runs the same k-steps in
 * ascending order over the same fragment values; the mix sums c ascending in the same `a += u * N` form. */
/* lever PFC: hc_up_mix_pf5_kernel's body, word for word, for its chained form only (the plain kernel keeps its own text so its
 * code object stays the served one; a change to one must be made to both). */
template <int RT, int LR>
__device__ __forceinline__
void hc_up_mix_pf5_body(const unsigned short* __restrict__ ub, long lr_,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          long rows, long n, long lr, long hrow, long xrow, float wadd) {
    constexpr int HC = 4, CH = 16, NT = HC * CH;
    constexpr int MW = RT / 16 / kWaves, KST = kTKT / 16;
    constexpr int NSL = LR / kTKT;   /* slices */
    static_assert(MW >= 1 && MW * 16 * kWaves == RT && LR % kTKT == 0, "the waves cover the rows; whole slices");
    __shared__ unsigned short sB[2 * NT * kTAP];
    (void)lr_; (void)lr;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;

    /* B staging: tile row tt = tid / 8 + 32 i is sub-stream tt / CH of channel i0 + tt % CH, 8 k a thread. */
    constexpr int kKV = kTKT / 8, kRS = kThreads / kKV;
    static_assert(NT == 2 * kRS, "two B vectors a thread");
    const int k8b = (tid % kKV) * 8, tb = tid / kKV;
    /* plain scalars, not an array: an array here stayed in scratch (48 B a lane) */
    const unsigned short* const b0p = ub + ((long)(tb / CH) * n + i0 + tb % CH) * LR + k8b;
    const unsigned short* const b1p = ub + ((long)((tb + kRS) / CH) * n + i0 + (tb + kRS) % CH) * LR + k8b;
    uint4 pb0 = *(const uint4*)b0p, pb1 = *(const uint4*)b1p;

    const int e0 = 8 * (lane >> 4), nn = lane & 15;

    unsigned aoff[MW];
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
        aoff[mi] = rowGo((unsigned)LR, (int)(r0 + (wave * MW + mi) * 16), (int)(rows - 1), lane);

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* A fragments a slice ahead (the slice loop is not unrolled, so only two slices' fragments are live). */
    v8bf af[KST][MW];
#pragma unroll
    for (int ks = 0; ks < KST; ++ks)
#pragma unroll
        for (int mi = 0; mi < MW; ++mi) af[ks][mi] = fragGo(dbuf, aoff[mi] + (unsigned)(ks * 16));
    *(uint4*)(sB + tb * kTAP + k8b) = pb0;
    *(uint4*)(sB + (tb + kRS) * kTAP + k8b) = pb1;
    if constexpr (NSL > 1) { pb0 = *(const uint4*)(b0p + kTKT); pb1 = *(const uint4*)(b1p + kTKT); }
    hc_lds_barrier();
#pragma unroll 1
    for (int t = 0; t < NSL; ++t) {
        const int tn = (t + 1 < NSL) ? t + 1 : t;
        v8bf an[KST][MW];
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                an[ks][mi] = fragGo(dbuf, aoff[mi] + (unsigned)(tn * kTKT + ks * 16));
        const unsigned short* const cur = sB + (t & 1) * (NT * kTAP);
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8bf bf = frag(cur, kTAP, c * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * HC + c] = mma(af[ks][mi], bf, acc[mi * HC + c]);
            }
        /* slice t + 1's B into the other tile (its last reads were slice t - 1's, before the last barrier), then
         * slice t + 2's into registers (the last slices re-read the last, in bounds) */
        unsigned short* const nxt = sB + ((t + 1) & 1) * (NT * kTAP);
        *(uint4*)(nxt + tb * kTAP + k8b) = pb0;
        *(uint4*)(nxt + (tb + kRS) * kTAP + k8b) = pb1;
        const int t2 = (t + 2 < NSL) ? t + 2 : (NSL - 1);
        pb0 = *(const uint4*)(b0p + t2 * kTKT); pb1 = *(const uint4*)(b1p + t2 * kTKT);
        hc_lds_barrier();
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int mi = 0; mi < MW; ++mi) af[ks][mi] = an[ks][mi];
    }

    /* N for this lane's slots, after the K loop: rows (wave * MW + mi) * 16 + e0 + e, channel i0 + nn, every stream,
     * (h * scale) * (w + wadd) narrowed to bf16 as the stock sN holds it. Loaded here, not held across the loop: the
     * loop's registers are dead by now, and the CU's other workgroups cover the latency. */
    const float inv_hc = 1.0f / (float)HC;
    float wj[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wj[c] = w[(long)c * n + i0 + nn] + wadd;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        float hv[HC][8];
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                long r = r0 + (wave * MW + mi) * 16 + e0 + e; if (r >= rows) r = rows - 1;
                hv[c][e] = bf2f(h[r * hrow + (long)c * n + i0 + nn]) * scalein[r * kHcMax + c];
            }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const long r = r0 + (wave * MW + mi) * 16 + e0 + e;
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float nv = bf2f(f2bf(hv[c][e] * wj[c]));
                a += bf2f(f2bf(sigmoidf_(acc[mi * HC + c][e]))) * nv;
            }
            if (r < rows) x[r * xrow + i0 + nn] = f2bf(a * inv_hc);
        }
    }
}
/* The plain form, as it was (its code object unchanged: the body is NOT shared with the chained form below, whose copy is
 * hc_up_mix_pf5_body above -- lever PFC; a change to one must be made to both). */
template <int RT, int LR>
__global__ __launch_bounds__(kThreads)
void hc_up_mix_pf5_kernel(const unsigned short* __restrict__ ub, long lr_,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          long rows, long n, long lr, long hrow, long xrow, float wadd) { R4D_IKA_ENTRY();
    constexpr int HC = 4, CH = 16, NT = HC * CH;
    constexpr int MW = RT / 16 / kWaves, KST = kTKT / 16;
    constexpr int NSL = LR / kTKT;   /* slices */
    static_assert(MW >= 1 && MW * 16 * kWaves == RT && LR % kTKT == 0, "the waves cover the rows; whole slices");
    __shared__ unsigned short sB[2 * NT * kTAP];
    (void)lr_; (void)lr;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long r0 = (long)blockIdx.y * RT;
    const long i0 = (long)blockIdx.x * CH;
    if (r0 >= rows) return;

    /* B staging: tile row tt = tid / 8 + 32 i is sub-stream tt / CH of channel i0 + tt % CH, 8 k a thread. */
    constexpr int kKV = kTKT / 8, kRS = kThreads / kKV;
    static_assert(NT == 2 * kRS, "two B vectors a thread");
    const int k8b = (tid % kKV) * 8, tb = tid / kKV;
    /* plain scalars, not an array: an array here stayed in scratch (48 B a lane) */
    const unsigned short* const b0p = ub + ((long)(tb / CH) * n + i0 + tb % CH) * LR + k8b;
    const unsigned short* const b1p = ub + ((long)((tb + kRS) / CH) * n + i0 + (tb + kRS) % CH) * LR + k8b;
    uint4 pb0 = *(const uint4*)b0p, pb1 = *(const uint4*)b1p;

    const int e0 = 8 * (lane >> 4), nn = lane & 15;

    unsigned aoff[MW];
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
        aoff[mi] = rowGo((unsigned)LR, (int)(r0 + (wave * MW + mi) * 16), (int)(rows - 1), lane);

    v8f acc[MW * HC];
#pragma unroll
    for (int c = 0; c < MW * HC; ++c) acc[c] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* A fragments a slice ahead (the slice loop is not unrolled, so only two slices' fragments are live). */
    v8bf af[KST][MW];
#pragma unroll
    for (int ks = 0; ks < KST; ++ks)
#pragma unroll
        for (int mi = 0; mi < MW; ++mi) af[ks][mi] = fragGo(dbuf, aoff[mi] + (unsigned)(ks * 16));
    *(uint4*)(sB + tb * kTAP + k8b) = pb0;
    *(uint4*)(sB + (tb + kRS) * kTAP + k8b) = pb1;
    if constexpr (NSL > 1) { pb0 = *(const uint4*)(b0p + kTKT); pb1 = *(const uint4*)(b1p + kTKT); }
    hc_lds_barrier();
#pragma unroll 1
    for (int t = 0; t < NSL; ++t) {
        const int tn = (t + 1 < NSL) ? t + 1 : t;
        v8bf an[KST][MW];
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int mi = 0; mi < MW; ++mi)
                an[ks][mi] = fragGo(dbuf, aoff[mi] + (unsigned)(tn * kTKT + ks * 16));
        const unsigned short* const cur = sB + (t & 1) * (NT * kTAP);
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const v8bf bf = frag(cur, kTAP, c * 16, ks * 16, lane);
#pragma unroll
                for (int mi = 0; mi < MW; ++mi)
                    acc[mi * HC + c] = mma(af[ks][mi], bf, acc[mi * HC + c]);
            }
        /* slice t + 1's B into the other tile (its last reads were slice t - 1's, before the last barrier), then
         * slice t + 2's into registers (the last slices re-read the last, in bounds) */
        unsigned short* const nxt = sB + ((t + 1) & 1) * (NT * kTAP);
        *(uint4*)(nxt + tb * kTAP + k8b) = pb0;
        *(uint4*)(nxt + (tb + kRS) * kTAP + k8b) = pb1;
        const int t2 = (t + 2 < NSL) ? t + 2 : (NSL - 1);
        pb0 = *(const uint4*)(b0p + t2 * kTKT); pb1 = *(const uint4*)(b1p + t2 * kTKT);
        hc_lds_barrier();
#pragma unroll
        for (int ks = 0; ks < KST; ++ks)
#pragma unroll
            for (int mi = 0; mi < MW; ++mi) af[ks][mi] = an[ks][mi];
    }

    /* N for this lane's slots, after the K loop: rows (wave * MW + mi) * 16 + e0 + e, channel i0 + nn, every stream,
     * (h * scale) * (w + wadd) narrowed to bf16 as the stock sN holds it. Loaded here, not held across the loop: the
     * loop's registers are dead by now, and the CU's other workgroups cover the latency. */
    const float inv_hc = 1.0f / (float)HC;
    float wj[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wj[c] = w[(long)c * n + i0 + nn] + wadd;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi) {
        float hv[HC][8];
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                long r = r0 + (wave * MW + mi) * 16 + e0 + e; if (r >= rows) r = rows - 1;
                hv[c][e] = bf2f(h[r * hrow + (long)c * n + i0 + nn]) * scalein[r * kHcMax + c];
            }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const long r = r0 + (wave * MW + mi) * 16 + e0 + e;
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float nv = bf2f(f2bf(hv[c][e] * wj[c]));
                a += bf2f(f2bf(sigmoidf_(acc[mi * HC + c][e]))) * nv;
            }
            if (r < rows) x[r * xrow + i0 + nn] = f2bf(a * inv_hc);
        }
    }
}
/* lever PFC: the chained form (r4d_chain.h), every block through the wrapper */
template <int RT, int LR>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_up_mix_pf5(const unsigned short* __restrict__ ub, long lr_,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x,
                          long rows, long n, long lr, long hrow, long xrow, float wadd) {
    r4d_chain_wait();
    hc_up_mix_pf5_body<RT, LR>(ub, lr_, dbuf, h, w, scalein, x, rows, n, lr, hrow, xrow, wadd);
    r4d_chain_done();
}

/* fp8 codes of `x` at the prefill tile, plus the rotated codes: one wave per (row, 128-channel
 * scale group), after hc_up_mix_wide_kernel. Quantising inside that kernel would leave the last of
 * eight workgroups walking the group's 128 rows alone behind a counter and fences (82 of its
 * 356 us at a 2048-row chunk); this launch streams over `x` at memory speed. Same bytes: the amax
 * is exact in any order and each code converts the same bf16 by the same scale. */
/* One (row r, group g) of the codes from its 128 bf16 (four a lane, `raw`): the amax, scale, packing and rotation every
 * form below shares. */
template <bool I8>
__device__ __forceinline__ void hc_quant_group(uint2 raw, int lane, long r, long g, unsigned char* __restrict__ q,
                                               float* __restrict__ qs, unsigned char* __restrict__ rq,
                                               float* __restrict__ rqs, long qrow, long srow, long rqrow, long rsrow) {
    const long base = g * kUpTB;
    const unsigned short* xs = reinterpret_cast<const unsigned short*>(&raw);
    float v[4], t[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = bf2f(xs[j]); t[j] = v[j]; }

    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (lane == 0) qs[r * srow + g] = sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;

    if (rq) hc_rot_group(t, lane, rq + r * rqrow + base, rqs + r * rsrow + g);
}

template <bool I8>
__device__ __forceinline__
void hc_quant_rows_kernel_body(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                               float* __restrict__ qs, unsigned char* __restrict__ rq,
                               float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                               long srow, long rqrow, long rsrow) {
    const int  lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const long item = (long)blockIdx.x * kWaves + wave;
    if (item >= rows * ngrp) return;
    const long r = item / ngrp, g = item % ngrp;
    const uint2 raw = *(const uint2*)(x + r * xrow + g * kUpTB + lane * 4);
    hc_quant_group<I8>(raw, lane, r, g, q, qs, rq, rqs, qrow, srow, rqrow, rsrow);
}
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void hc_quant_rows_kernel(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                          long srow, long rqrow, long rsrow) { R4D_IKA_ENTRY();
    hc_quant_rows_kernel_body<I8>(x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
}
/* lever PFC: the chained form (r4d_chain.h), every block through the wrapper */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_quant_rows(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                            long srow, long rqrow, long rsrow) {
    r4d_chain_wait();
    hc_quant_rows_kernel_body<I8>(x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
    R4D_PFC_MUT_SCALE(qs, srow);
    r4d_chain_done();
}

/* fn4 W2 (hc_readv bits 4-5): the same codes, G consecutive groups of a row a wave -- the wave's G loads go out
 * together, then each group runs hc_quant_group unchanged, so the bytes are the stock form's. 1/G as many waves, each
 * with G loads in flight: the stock form's 40960 one-group waves at a 2048-row call are ~20 rounds of a load's
 * latency plus three shuffle chains (57-61 us for ~21 MB, ~56 % of the card's bandwidth). `ngrp` a multiple of G. */
template <bool I8, int G>
__device__ __forceinline__
void hc_quant_rows_g_kernel_body(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                                 float* __restrict__ qs, unsigned char* __restrict__ rq,
                                 float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                                 long srow, long rqrow, long rsrow) {
    const int  lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const long npr = ngrp / G;
    const long item = (long)blockIdx.x * kWaves + wave;
    if (item >= rows * npr) return;
    const long r = item / npr, g0 = (item - r * npr) * G;
    uint2 raw[G];
#pragma unroll
    for (int k = 0; k < G; ++k) raw[k] = *(const uint2*)(x + r * xrow + (g0 + k) * kUpTB + lane * 4);
#pragma unroll
    for (int k = 0; k < G; ++k) hc_quant_group<I8>(raw[k], lane, r, g0 + k, q, qs, rq, rqs, qrow, srow, rqrow, rsrow);
}
template <bool I8, int G>
__global__ __launch_bounds__(kThreads)
void hc_quant_rows_g_kernel(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                            float* __restrict__ qs, unsigned char* __restrict__ rq,
                            float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                            long srow, long rqrow, long rsrow) { R4D_IKA_ENTRY();
    hc_quant_rows_g_kernel_body<I8, G>(x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
}
/* lever PFC: the chained form (r4d_chain.h), every block through the wrapper */
template <bool I8, int G>
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_quant_rows_g(const unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                              float* __restrict__ qs, unsigned char* __restrict__ rq,
                              float* __restrict__ rqs, long rows, long ngrp, long xrow, long qrow,
                              long srow, long rqrow, long rsrow) {
    r4d_chain_wait();
    hc_quant_rows_g_kernel_body<I8, G>(x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
    R4D_PFC_MUT_SCALE(qs, srow);
    r4d_chain_done();
}

/* The mix finisher's arrival counters, one block per stream (as gemm_fp8a8's split_ctr): a
 * self-resetting counter is sound only while two launches of its kernel cannot overlap, which one
 * stream guarantees. Allocation failure is not an error; the caller runs the unfused pair. */
constexpr unsigned kMaxMixCtr = 2048;

/* The slots, at file scope so r4d_hc_mix_ctr_release (a test hook) can free them. */
struct HcMixSlot { std::atomic<RadStream> key{nullptr}; std::atomic<unsigned int*> ctr{nullptr}; };
static std::mutex g_hc_mix_m[16];
static HcMixSlot g_hc_mix_slot[16][4];

unsigned int* hc_mix_ctr(RadStream s) {
    /* A lock a device: zeroing a block waits for the card, and under tensor parallelism the card
     * can be inside an all-reduce whose other half the peer rank has yet to issue, so a peer's
     * first call must not wait behind this card's (see split_ctr). */
    std::mutex (&m)[16] = g_hc_mix_m;
    HcMixSlot (&slot)[16][4] = g_hc_mix_slot;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].key.load(std::memory_order_acquire) == s)
            return slot[dev][i].ctr.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].key.load(std::memory_order_relaxed) == s)
            return slot[dev][i].ctr.load(std::memory_order_relaxed);
    int fi = -1;
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess)
        return nullptr;
    /* Zero before any launch reads it. In the engine hipMemset is the AQL backend's and has
     * finished when it returns (core/device/aql.cpp); under HIP's own runtime (r4d_selftest) it
     * runs on the null stream, which a non-blocking stream does not wait for, so wait here. */
    if (hipMemset(p, 0, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_relaxed);
    slot[dev][fi].key.store(s, std::memory_order_release);
    return (unsigned int*)p;
}

/* fn4 F1a's arrival counters, one per (column tile, row tile) of the down product: a block per
 * stream of its own, allocated as hc_mix_ctr's and sound for the same reason (one stream never
 * overlaps two launches of the kernel). Allocation failure is not an error; the caller launches
 * the unfused pair. */
constexpr unsigned kMaxDownCtr = 1024;

static unsigned int* hc_down_ctr(RadStream s) {
    static std::mutex m[16];
    struct Slot { std::atomic<RadStream> key{nullptr}; std::atomic<unsigned int*> ctr{nullptr}; };
    static Slot slot[16][4];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].key.load(std::memory_order_acquire) == s)
            return slot[dev][i].ctr.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].key.load(std::memory_order_relaxed) == s)
            return slot[dev][i].ctr.load(std::memory_order_relaxed);
    int fi = -1;
    for (int i = 0; i < 4; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)kMaxDownCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
    if (hipMemset(p, 0, (size_t)kMaxDownCtr * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_relaxed);
    slot[dev][fi].key.store(s, std::memory_order_release);
    return (unsigned int*)p;
}

static inline void hc_up_mix_tiled_launch(int rt, bool f8, bool i8, const void* up, long uld,
                                          const unsigned short* dbuf, const unsigned short* h,
                                          const float* w, const float* scale, unsigned short* x,
                                          unsigned char* q, float* qs, unsigned char* rq,
                                          float* rqs, unsigned int* ctr,
                                          long rows, long n, int hc, long lr, long hrow,
                                          long xrow, long qrow, long srow, long rqrow, long rsrow,
                                          float wadd, RadStream s, bool p64 = false) {
    const dim3 gm((unsigned)(n / (kTNT / hc)), (unsigned)((rows + rt - 1) / rt));
    /* fn4 hc_upmix bit 3: the 64-row tile pipelined (E4M3, unchained, the launcher's decode form). */
    if (p64 && f8 && rt == 64 && !g_r4d_chain_arg && g_hc_decode_form == 0) {
        if (i8) (void)R4D_EMIT(s, (&hc_up_mix_tiled_p64_kernel<64, kTNT, true, true>), gm, dim3(kThreads), 0, up, uld, dbuf, h, w,
                               scale, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
        else    (void)R4D_EMIT(s, (&hc_up_mix_tiled_p64_kernel<64, kTNT, true, false>), gm, dim3(kThreads), 0, up, uld, dbuf, h, w,
                               scale, x, q, qs, rq, rqs, ctr, rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd);
        return;
    }
    /* Through r4d_emit, so r4d_record_dispatches sees which form ran. */
#define HC_UM_K(K_)                                                                               \
    (void)R4D_EMIT(s, K_, gm, dim3(kThreads), 0, up, uld, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr, \
                   rows, n, hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd)
#define HC_UM_CASE3(RT_, F8_, I8_)                                                               \
    do {                                                                                         \
        if (g_hc_decode_form == 1) HC_UM_K((hc_up_mix_tiled_2grid_kernel<RT_, kTNT, F8_, I8_>));   \
        else HC_UM_K((g_r4d_chain_arg ? &r4dchain_hc_up_mix_tiled<RT_, kTNT, F8_, I8_>               \
                                      : &hc_up_mix_tiled_kernel<RT_, kTNT, F8_, I8_>));               \
    } while (0)
#define HC_UM_CASE(RT_, F8_)                                                                     \
    do { if (i8) HC_UM_CASE3(RT_, F8_, true); else HC_UM_CASE3(RT_, F8_, false); } while (0)
    if (f8) { if (rt == 32) HC_UM_CASE(32, true);  else HC_UM_CASE(64, true); }
    else    { if (rt == 32) HC_UM_CASE(32, false); else HC_UM_CASE(64, false); }
#undef HC_UM_CASE
#undef HC_UM_CASE3
#undef HC_UM_K
}

/* The codes of `x` and the rotated codes, after a mix that writes only `x`: hc_quant_rows_kernel
 * over every (row, scale group). No-op without codes. */
static inline void hc_quant_rows_launch(bool i8, const unsigned short* x, unsigned char* q,
                                        float* qs, unsigned char* rq, float* rqs, long rows,
                                        long n, long xrow, long qrow, long srow, long rqrow,
                                        long rsrow, RadStream s, bool ch = false) {
    if (!q) return;
    const long ngrp = n / kUpTB;
    /* fn4 W2: hc_readv's bits 4-5 pick G (1, 2, 4, 5); a G that does not divide the row's groups takes the stock form.
     * Through r4d_emit, so r4d_record_dispatches sees which form ran. */
    static const int kG[4] = { 1, 2, 4, 5 };
    const int G = kG[(hc_readv() >> 4) & 3];
    if (G > 1 && ngrp % G == 0) {
        const unsigned nb = (unsigned)((rows * (ngrp / G) + kWaves - 1) / kWaves);
/* lever PFC (`ch`): the chained twins, one R4D_EMIT each so the emitted name is the form that ran */
#define HC_QG(I8_, G_) do { if (ch) (void)R4D_EMIT(s, (&r4dchain_hc_quant_rows_g<I8_, G_>), dim3(nb), dim3(kThreads), 0, x, q, qs, \
                                                   rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow); \
                            else (void)R4D_EMIT(s, (&hc_quant_rows_g_kernel<I8_, G_>), dim3(nb), dim3(kThreads), 0, x, q, qs, rq, \
                                                rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow); } while (0)
        if (i8) { if (G == 2) HC_QG(true, 2);  else if (G == 4) HC_QG(true, 4);  else HC_QG(true, 5); }
        else    { if (G == 2) HC_QG(false, 2); else if (G == 4) HC_QG(false, 4); else HC_QG(false, 5); }
#undef HC_QG
        return;
    }
    const long items = rows * ngrp;
    if (ch && i8)
        (void)R4D_EMIT(s, &r4dchain_hc_quant_rows<true>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                       dim3(kThreads), 0, x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
    else if (ch)
        (void)R4D_EMIT(s, &r4dchain_hc_quant_rows<false>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                       dim3(kThreads), 0, x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
    else if (i8)
        (void)R4D_EMIT(s, &hc_quant_rows_kernel<true>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                       dim3(kThreads), 0, x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
    else
        (void)R4D_EMIT(s, &hc_quant_rows_kernel<false>, dim3((unsigned)((items + kWaves - 1) / kWaves)),
                       dim3(kThreads), 0, x, q, qs, rq, rqs, rows, ngrp, xrow, qrow, srow, rqrow, rsrow);
}

static inline void hc_up_mix_wide_launch(bool f8, bool i8, const void* up, long uld,
                                         const unsigned short* dbuf, const unsigned short* h,
                                         const float* w, const float* scale, unsigned short* x,
                                         unsigned char* q, float* qs, unsigned char* rq,
                                         float* rqs,
                                         long rows, long n, long lr, long hrow, long xrow,
                                         long qrow, long srow, long rqrow, long rsrow, float wadd,
                                         RadStream s) {
    const dim3 gm((unsigned)(n / kWideCH), (unsigned)((rows + kWideRT - 1) / kWideRT));
#define HC_UMW_CASE(F8_)                                                                         \
    hipLaunchKernelGGL((hc_up_mix_wide_kernel<4, F8_>), gm, dim3(kThreads), 0, (hipStream_t)s,   \
                       up, uld, dbuf, h, w, scale, x, rows, n, lr, hrow, xrow, wadd)
    if (f8) HC_UMW_CASE(true); else HC_UMW_CASE(false);
#undef HC_UMW_CASE
    hc_quant_rows_launch(i8, x, q, qs, rq, rqs, rows, n, xrow, qrow, srow, rqrow, rsrow, s);
}

/* ==================================================== hc_read, second prefill form (PF2)
 *
 * Used for prefill chunks of at least kPf2MinRows rows whose shape fits (hc 4, n a multiple of
 * 256, at most kPf2MaxNT column n-tiles), with either mixing-matrix dtype; pinned form 3 forces it
 * at any 128-row tile of such a band. Other prefill calls use the wide form. Same steps and bytes
 * as the wide form, with the work redistributed (711 -> 611 us per call at a 2048-row chunk on
 * gfx1201, E4M3 matrices):
 *
 *   N is built once: a PF2 workgroup owns 64 rows and every column, where hc_down_wide_kernel's
 *   three column tiles each rebuild N from `h`.
 *   Weights are decoded once, in the prologue, into the `u` scratch (no fused form uses it),
 *   instead of by every row tile. At bf16 the prologue copies mix_down and mix_up is read in place.
 *   The down product's B skips LDS: each 16-column n-tile belongs to one wave, so the prologue
 *   writes the decoded matrix in WMMA fragment order and a fragment is one 512-byte load. Only N
 *   goes through LDS, double-buffered, one barrier per slice.
 *   The up product uses a 256-row tile (hc_up_mix_wide_kernel at RT 256, two m-tiles per wave),
 *   so each B fragment read feeds two WMMAs.
 *
 * Same bytes: every output element is the same chain of 16x16x16 WMMAs over the same fragments in
 * the same order (layout from r4d_gdn_wmma.h), the down product keeps hc_down_kchunk's K-split at
 * the 128-row tile with the same reduce, and the norm scales match hc_norm_scale_kernel's order.
 * r4d_selftest compares all three forms byte for byte at both dtypes.
 *
 * r4d_rad_hc_read_scratch sizes `u` for both planes at every band reaching kPf2MinRows
 * (hc_u_rows). */
constexpr int  kPf2RT      = 64;                 // down product: rows a workgroup, four m-tiles
constexpr int  kPf2NW      = 3;                  // down product: n-tiles a wave, at most
constexpr int  kPf2MaxNT   = kWaves * kPf2NW;    // ...so ceil((lr + hc) / 16) <= 24
constexpr int  kPf2UpRT    = 256;                // up product: rows a workgroup, two m-tiles a wave
constexpr long kPf2MinRows = 512;                // the rule's floor, and where `u` holds the planes

/* The prologue: per-stream norm scales and the two weight planes in one launch, since the down
 * product needs all three and none depends on another.
 *
 * Blocks [0, nnb) compute the scales, one wave per (row, stream), matching hc_norm_scale_kernel
 * (a workgroup per (row, stream): thread t sums elements t, t + 256, ... ascending, waves fold with
 * r4d_wave_sum, thread 0 adds the eight wave totals). Here lane L loads elements 8L .. 8L + 7 of
 * each 256-element chunk, holding threads 8L .. 8L + 7's running sums, and a wave-private LDS slot
 * puts them back in thread order so lane L of the k-th r4d_wave_sum holds thread 32k + L's sum.
 * Same sums, same scale. No barrier: a wave's LDS operations complete in order.
 *
 * Blocks [nnb, ...) write the planes, a 16-byte vector per item:
 *
 *   `plane`, the down product's B in fragment order: [ntt][HN/16][32 lanes][8 bf16]. Lane l of the
 *   fragment for n-tile nt and k-step g holds column nt*16 + (l & 15) at k = 16g + 4(l >> 4)
 *   + {0..3, 8..11}, as frag() reads an LDS tile. Columns below lr are mix_down (decoded, or
 *   copied at bf16), the next hc the inject weights, and the pad clamps to the last real column,
 *   as the wide form's staging does.
 *   `udec`, mix_up decoded to plain [HN][lr] bf16 (E4M3 only; a bf16 mix_up is read in place).
 *
 * Every decoded element is f2bf(code * scale) as in the wide form's staging. */
/* The wave's sum of squares from its lanes' eight running sums: back into thread order through `st`, then the k-th
 * wave_sum over threads 32k .. 32k + 31, in ascending k. Every lane returns it. */
__device__ __forceinline__ float hc_wave_ss_tail(const float (&acc)[8], int lane, float* __restrict__ st) {
#pragma unroll
    for (int e = 0; e < 8; ++e) st[lane * 8 + e] = acc[e];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kWaves; ++k) ss += wave_sum(st[k * kWave + lane]);
    return ss;
}

/* One (row, stream)'s norm scale by one wave -- hc_norm_scale_kernel's sums in its order (see hc_pf2_prep_kernel):
 * lane L loads elements 8L .. 8L + 7 of each 256-element chunk (thread 8L .. 8L + 7's running sums), the wave-private
 * `st` (kThreads floats) puts them back in thread order, and lane L of the k-th wave_sum holds thread 32k + L's sum.
 * Every lane returns the scale. Shared by the PF2 prologue and (fn4 hc_readv bit 2) the PF2 down product. */
__device__ __forceinline__ float hc_scale_wave(const unsigned short* __restrict__ hp, long n, float eps, int lane,
                                               float* __restrict__ st) {
    /* Five chunks' loads in flight before the first is summed; summation order is unchanged. */
    constexpr int kU = 5;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    long j0 = 0;
    for (; j0 + kU * kThreads <= n; j0 += kU * kThreads) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) v[u] = *(const uint4*)(hp + j0 + u * kThreads + lane * 8);
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            float f[8];
            bf16x8(v[u], f);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
        }
    }
    for (; j0 < n; j0 += kThreads) {
        float f[8];
        bf16x8(*(const uint4*)(hp + j0 + lane * 8), f);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
    }
    return __frsqrt_rn(hc_wave_ss_tail(acc, lane, st) / (float)n + eps);
}

/* fn4 hc_readv bit 3 (W1b): hc_write's update of one (row, stream) by one wave -- h = f2bf(h + g * y), the
 * expression hc_write_vec_kernel evaluates, on the same elements -- with hc_scale_wave's sums taken on the bytes
 * it stores: lane L owns elements 8L .. 8L + 7 of each 256-element chunk, the chunks in ascending order, the same
 * tail. So the scale equals, bit for bit, what the next read's pass over the stored stream computes, and that pass
 * can go. `hp` is read and written in place, one 16-byte word a lane at a time. */
__device__ __forceinline__ float hc_write_scale_wave(unsigned short* hp, const unsigned short* __restrict__ yp,
                                                     float g, long n, float eps, int lane, float* __restrict__ st) {
    constexpr int kU = 5;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
    auto one = [&](uint4 hw, uint4 yw, unsigned short* p) {
        float hv[8], yv[8], o[8];
        bf8_f(hw, hv);
        bf8_f(yw, yv);
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = hv[k] + g * yv[k];
        const uint4 w = f2bf8(o);
        *(uint4*)p = w;
        float f[8];
        bf16x8(w, f);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += f[e] * f[e];
    };
    long j0 = 0;
    for (; j0 + kU * kThreads <= n; j0 += kU * kThreads) {
        uint4 hw[kU], yw[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            hw[u] = *(const uint4*)(hp + j0 + u * kThreads + lane * 8);
            yw[u] = *(const uint4*)(yp + j0 + u * kThreads + lane * 8);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) one(hw[u], yw[u], hp + j0 + u * kThreads + lane * 8);
    }
    for (; j0 < n; j0 += kThreads)
        one(*(const uint4*)(hp + j0 + lane * 8), *(const uint4*)(yp + j0 + lane * 8), hp + j0 + lane * 8);
    return __frsqrt_rn(hc_wave_ss_tail(acc, lane, st) / (float)n + eps);
}

/* hc_write with the next read's norm scales (fn4 hc_readv bit 3): one wave a (row, stream), a workgroup two rows'
 * four streams (so the four waves of a row read its `y` together, from cache after the first). `ssout` is
 * [rows][kHcMax], the read's scale layout. n a multiple of 256, every base and pitch 16-byte aligned. */
__device__ __forceinline__
void hc_write_ss_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                             unsigned short* __restrict__ h, float* __restrict__ ssout,
                             long rows, long n, int hc, long yrow, long irow, long hrow, float eps) {
    __shared__ float s_t[kWaves][kThreads];
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long p = (long)blockIdx.x * kWaves + wave;
    if (p >= rows * hc) return;
    const long r = p / hc;
    const int  c = (int)(p - r * hc);
    const float g  = bf2f(inj[r * irow + c]);
    const float sc = hc_write_scale_wave(h + r * hrow + (long)c * n, y + r * yrow, g, n, eps, lane, s_t[wave]);
    if (lane == 0) ssout[r * kHcMax + c] = sc;
}
__global__ __launch_bounds__(kThreads)
void hc_write_ss_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                        unsigned short* __restrict__ h, float* __restrict__ ssout,
                        long rows, long n, int hc, long yrow, long irow, long hrow, float eps) { R4D_IKA_ENTRY();
    hc_write_ss_kernel_body(y, inj, h, ssout, rows, n, hc, yrow, irow, hrow, eps);
}
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_write_ss(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                          unsigned short* __restrict__ h, float* __restrict__ ssout,
                          long rows, long n, int hc, long yrow, long irow, long hrow, float eps) {
    r4d_chain_wait();
    hc_write_ss_kernel_body(y, inj, h, ssout, rows, n, hc, yrow, irow, hrow, eps);
    r4d_chain_done();
}

__device__ __forceinline__
void hc_pf2_prep_body(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                        long rows, long n, int hc, long hrow, float eps, long nnb,
                        const void* __restrict__ downv, long dld, bool f8,
                        const unsigned short* __restrict__ injw,
                        const unsigned char* __restrict__ up8, long uld,
                        uint4* __restrict__ plane, unsigned short* __restrict__ udec,
                        long lr, long ncol, long ntt) {
    __shared__ float s_t[kWaves][kThreads];
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long HN = (long)hc * n;
    if ((long)blockIdx.x < nnb) {
        const long p = (long)blockIdx.x * kWaves + wave;
        if (p >= rows * hc) return;
        const long r = p / hc;
        const int  c = (int)(p - r * hc);
        const float sc = hc_scale_wave(h + r * hrow + (long)c * n, n, eps, lane, s_t[wave]);
        if (lane == 0) scaleout[r * kHcMax + c] = sc;
        return;
    }

    const long KS   = HN / 16;
    const long nswz = ntt * KS * kWave;
    const long nup  = udec ? HN * (lr / 8) : 0;
    const long step = ((long)gridDim.x - nnb) * kThreads;
    for (long v = ((long)blockIdx.x - nnb) * kThreads + tid; v < nswz + nup; v += step) {
        if (v < nswz) {
            const long f   = v / kWave;
            const int  l   = (int)(v - f * kWave);
            const long nt  = f / KS, g = f - nt * KS;
            long col = nt * 16 + (l & 15);
            if (col >= ncol) col = ncol - 1;
            const long k = g * 16 + 4 * (l >> 4);
            uint4 o;
            if (col < lr && f8) {
                const unsigned char* row = (const unsigned char*)downv + col * dld;
                const float sc = ((const float*)(row + HN))[k / r4d_hc8::kDownGroup];
                float fv[8];
                e4m3x8(*(const uint32_t*)(row + k), *(const uint32_t*)(row + k + 8), fv);
#pragma unroll
                for (int e = 0; e < 8; ++e) fv[e] = fv[e] * sc;
                o = f2bf8(fv);
            } else {
                const unsigned short* src = (col < lr) ? (const unsigned short*)downv + col * HN
                                                       : injw + (col - lr) * HN;
                const uint2 lo = *(const uint2*)(src + k), hi = *(const uint2*)(src + k + 8);
                o = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
            plane[v] = o;
        } else {
            const long u  = v - nswz;
            const long j  = u / (lr / 8), k8 = (u - j * (lr / 8)) * 8;
            const unsigned char* row = up8 + j * uld;
            *(uint4*)(udec + j * lr + k8) =
                e4m3x8_bf16(row + k8, ((const float*)(row + lr))[k8 / r4d_hc8::up_group(lr)]);
        }
    }
}
__global__ __launch_bounds__(kThreads)
void hc_pf2_prep_kernel(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                        long rows, long n, int hc, long hrow, float eps, long nnb,
                        const void* __restrict__ downv, long dld, bool f8,
                        const unsigned short* __restrict__ injw,
                        const unsigned char* __restrict__ up8, long uld,
                        uint4* __restrict__ plane, unsigned short* __restrict__ udec,
                        long lr, long ncol, long ntt) { R4D_IKA_ENTRY();
    hc_pf2_prep_body(h, scaleout, rows, n, hc, hrow, eps, nnb, downv, dld, f8, injw, up8, uld, plane, udec, lr, ncol, ntt);
}
/* lever PFC: the chained form (r4d_chain.h), every block through the wrapper */
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_pf2_prep(const unsigned short* __restrict__ h, float* __restrict__ scaleout,
                        long rows, long n, int hc, long hrow, float eps, long nnb,
                        const void* __restrict__ downv, long dld, bool f8,
                        const unsigned short* __restrict__ injw,
                        const unsigned char* __restrict__ up8, long uld,
                        uint4* __restrict__ plane, unsigned short* __restrict__ udec,
                        long lr, long ncol, long ntt) {
    r4d_chain_wait();
    hc_pf2_prep_body(h, scaleout, rows, n, hc, hrow, eps, nnb, downv, dld, f8, injw, up8, uld, plane, udec, lr, ncol, ntt);
    r4d_chain_done();
}

/* d = silu(W_down @ N / hc) and the inject gains, PF2: a workgroup owns 64 rows, every column and
 * one K chunk (hc_down_kchunk's at the 128-row tile, so partials match the wide form's).
 *
 * Wave w owns n-tiles w, w + 8 and w + 16 (those below ntt) across all four m-tiles: twelve
 * accumulators, each B fragment feeding four WMMAs and each A fragment three. B comes straight
 * from `plane` a slice ahead: the next slice's fragment for a k-step is loaded as soon as this
 * slice's has been consumed. N is built from `h` into one of two LDS tiles while the other is
 * read, one barrier per slice.
 *
 * Each accumulator sees its chunk's K steps in ascending order from zero with the wide form's
 * fragments, so partials (or the one-chunk epilogue) match. */
template <int RT_, bool FS = false>
__device__ __forceinline__ void hc_down_pf2_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                        const uint4* __restrict__ plane, const float* __restrict__ scalein,
                        unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                        float* __restrict__ part,
                        long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                        long irow, long kc, float wadd, float* __restrict__ scaleout = nullptr,
                        float eps = 0.0f) {
    constexpr int RT = RT_, MT = RT / 16, NW = kPf2NW;
    constexpr int kKV = kTKT / 8;                    /* 16-byte vectors a staged row */
    constexpr int kRS = kThreads / kKV;              /* rows between a thread's A rows */
    constexpr int kAV = RT / kRS;
    constexpr int KST = kTKT / 16;                   /* k-steps a slice */
    static_assert(RT % kRS == 0 && MT * 16 == RT, "whole A rows a pass");
    __shared__ __attribute__((aligned(16))) unsigned short sA[2 * RT * kTAP];

    /* `wave` via readfirstlane, so skipping an n-tile is a scalar branch rather than an EXEC mask. */
    const int  tid = threadIdx.x, lane = tid & (kWave - 1);
    const int  wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const long HN = (long)hc * n, KS = HN / 16;
    const long r0 = (long)blockIdx.x * RT;
    const long ka = (long)blockIdx.y * kc;
    const long kb = (ka + kc < HN) ? ka + kc : HN;
    if (r0 >= rows || ka >= HN) return;
    const long nsl = (kb - ka) / kTKT;

    /* fn4 hc_readv bit 2 (FS): this chunk's streams' norm scales for this workgroup's rows, computed here (the
     * prologue's scale blocks, hc_scale_wave, one wave a (row, stream)) into LDS and out to `scaleout` for the
     * up-mix -- the chunk is whole streams (the launcher checks kc % n), so each scale has one owner -- instead of in
     * the prologue: its pass over `h` goes, and the staging below re-reads these rows from cache. Same sums, same
     * scale bits. The A staging tile is free until the first stage, so the per-wave sum slots borrow it. */
    __shared__ float s_sc[FS ? RT * kHcMax : 1];
    if constexpr (FS) {
        static_assert(2 * RT * kTAP * sizeof(unsigned short) >= kWaves * kThreads * sizeof(float),
                      "the sum slots fit the staging tile");
        float* const s_t = reinterpret_cast<float*>(sA) + wave * kThreads;
        const int  cs = (int)(ka / n), ncs = (int)((kb - ka) / n);
        const long nr = (rows - r0 < RT) ? rows - r0 : RT;
        for (long p = wave; p < nr * ncs; p += kWaves) {
            const long rl = p / ncs;
            const int  c  = cs + (int)(p - rl * ncs);
            const long r  = r0 + rl;
            const float sc = hc_scale_wave(h + r * hrow + (long)c * n, n, eps, lane, s_t);
            if (lane == 0) { s_sc[rl * kHcMax + c] = sc; scaleout[r * kHcMax + c] = sc; }
        }
        __syncthreads();
    }

    const int k8a = (tid % kKV) * 8, ar = tid / kKV;
    long arow[kAV];
#pragma unroll
    for (int i = 0; i < kAV; ++i) {
        const long r = r0 + ar + i * kRS;
        arow[i] = r < rows ? r : rows - 1;
    }
    uint4 pa[kAV];
    float psc[kAV], pw[8];
    auto fetchA = [&](long k0) {
        const int c = (int)(k0 / n);
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            pa[i]  = *(const uint4*)(h + arow[i] * hrow + k0 + k8a);
            if constexpr (FS) psc[i] = s_sc[(arow[i] - r0) * kHcMax + c];
            else              psc[i] = scalein[arow[i] * kHcMax + c];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) pw[e] = w[k0 + k8a + e];
    };
    auto stageA = [&](unsigned short* dst) {
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            float f8v[8];
            bf8_f(pa[i], f8v);
#pragma unroll
            for (int e = 0; e < 8; ++e) f8v[e] = f8v[e] * psc[i] * (pw[e] + wadd);
            *(uint4*)(dst + (ar + i * kRS) * kTAP + k8a) = f2bf8(f8v);
        }
    };

    /* This lane's fragment stream for each of the wave's n-tiles, from the chunk's first k-step. */
    bool live[NW];
    const uint4* bp[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const long nt = wave + i * kWaves;
        /* fn4 hc_readv bit 7 (the column split, grid.z = NW): workgroup z keeps only its waves' i == z n-tiles -- a
         * third of the weight plane a workgroup; every accumulator's K order unchanged, so the same bytes */
        live[i] = nt < ntt && (gridDim.z == 1 || i == (int)blockIdx.z);
        bp[i] = plane + ((live[i] ? nt : 0) * KS + ka / 16) * kWave + lane;
    }
    uint4 rb[KST][NW];
#pragma unroll
    for (int s = 0; s < KST; ++s)
#pragma unroll
        for (int i = 0; i < NW; ++i)
            rb[s][i] = live[i] ? bp[i][(long)s * kWave] : make_uint4(0u, 0u, 0u, 0u);

    v8f acc[MT][NW];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NW; ++i) acc[m][i] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* No branch on the slice in the loop body: the last slice prefetches itself again into the
     * unread tile, costing one redundant slice of loads per call but keeping every wait count
     * straight-line. */
    fetchA(ka);
    stageA(sA);
    __syncthreads();
    for (long t = 0; t < nsl; ++t) {
        const long tn = (t + 1 < nsl) ? t + 1 : t;
        const unsigned short* const cur = sA + (t & 1) * (RT * kTAP);
        fetchA(ka + tn * kTKT);
#pragma unroll
        for (int s = 0; s < KST; ++s) {
            v8bf af[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) af[m] = frag(cur, kTAP, m * 16, s * 16, lane);
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                if (!live[i]) continue;
                union { uint4 q; v8bf f; } bu;
                bu.q = rb[s][i];
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][i] = mma(af[m], bu.f, acc[m][i]);
                rb[s][i] = bp[i][(tn * KST + s) * kWave];
            }
        }
        stageA(sA + ((t + 1) & 1) * (RT * kTAP));
        __syncthreads();
    }

    const float inv_hc = 1.0f / (float)hc;
    const int   e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        if (!live[i]) continue;
        const long col = (long)(wave + i * kWaves) * 16 + nn;
        if (col >= ncol) continue;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const long r = r0 + m * 16 + e0 + e;
                if (r >= rows) continue;
                const float v = acc[m][i][e];
                if (part)          part[((long)blockIdx.y * rows + r) * ncol + col] = v;
                else if (col < lr) dout[r * lr + col] = f2bf(siluf_(v * inv_hc));
                else               inj[r * irow + (col - lr)] = f2bf(2.0f * sigmoidf_(v * inv_hc));
            }
    }
}

/* The stock PF2 down product (64 rows a workgroup) and fn4 hc_readv's (bit 1) 32-row form: at a
 * 2048-row chunk the stock grid is 32 x ks = 64 workgroups, one per CU, so a CU shared with the
 * all-reduce lane's blocks holds the whole kernel back; 32 rows double the grid. Each accumulator
 * is still one (m-tile, n-tile) over the chunk's k-steps ascending from zero with the same
 * fragments, so the partials and the epilogue are byte-identical. */
__global__ __launch_bounds__(kThreads)
void hc_down_pf2_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                        const uint4* __restrict__ plane, const float* __restrict__ scalein,
                        unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                        float* __restrict__ part,
                        long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                        long irow, long kc, float wadd) { R4D_IKA_ENTRY();
    hc_down_pf2_body<kPf2RT>(h, w, plane, scalein, dout, inj, part, rows, n, hc, lr, ncol, ntt, hrow,
                             irow, kc, wadd);
}
/* fn4 hc_readv bit 2: the same with the norm scales computed in the down product (FS). */
template <int RT>
__global__ __launch_bounds__(kThreads)
void hc_down_pf2_fs_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const uint4* __restrict__ plane, const float* __restrict__ scalein,
                           unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                           float* __restrict__ part,
                           long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                           long irow, long kc, float wadd, float* __restrict__ scaleout, float eps) { R4D_IKA_ENTRY();
    hc_down_pf2_body<RT, true>(h, w, plane, scalein, dout, inj, part, rows, n, hc, lr, ncol, ntt, hrow,
                               irow, kc, wadd, scaleout, eps);
}
__global__ __launch_bounds__(kThreads)
void hc_down_pf2_r32_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                            const uint4* __restrict__ plane, const float* __restrict__ scalein,
                            unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                            float* __restrict__ part,
                            long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                            long irow, long kc, float wadd) { R4D_IKA_ENTRY();
    hc_down_pf2_body<32>(h, w, plane, scalein, dout, inj, part, rows, n, hc, lr, ncol, ntt, hrow,
                         irow, kc, wadd);
}
/* lever PFC: the chained form (r4d_chain.h), every block through the wrapper */
__global__ __launch_bounds__(kThreads)
void r4dchain_hc_down_pf2_r32(const unsigned short* __restrict__ h, const float* __restrict__ w,
                              const uint4* __restrict__ plane, const float* __restrict__ scalein,
                              unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                              float* __restrict__ part,
                              long rows, long n, int hc, long lr, long ncol, long ntt, long hrow,
                              long irow, long kc, float wadd) {
    r4d_chain_wait();
    hc_down_pf2_body<32>(h, w, plane, scalein, dout, inj, part, rows, n, hc, lr, ncol, ntt, hrow,
                         irow, kc, wadd);
    r4d_chain_done();
}

/* K per down-product workgroup: enough z-blocks that lr/kTNT * z covers the part, rounded to whole
 * kTKT slices so a slice never straddles a sub-stream. Returns HN when one block covers K (the
 * prefill form, un-split epilogue). */

/* ==================================================== mtp_enter, tiled
 *
 * The per-row form reads both square matrices (26.2 MB) once per row, 210 MB per call at eight
 * concurrent sequences. As for the gated residual, the fix is a tiled GEMM.
 *
 * It is two products sharing one accumulator. With output rows (r, k), one per sub-stream of each
 * token,
 *
 *     x[(r,k)][i] = nh[(r,k)] . fc_h[i]  +  ne[r] . fc_e[i]
 *
 * is C[R, n] over K = n with R = rows*hc; the second term's A operand `ne[r]` repeats for a token's
 * hc rows. The fc_e product is computed hc times, using otherwise idle WMMA slots, so each weight
 * is read once.
 *
 * Norm scales are recomputed per block, since the op has no scratch hook: `h` and `e` (25 KiB per
 * row) stay in cache against 655 KiB of weight per block. The reduction order differs from the
 * per-row kernel's, so scales can differ in the last bit; acceptable for a draft head. */
/* The column tile follows the row tile. There is no K-split (the two products share an
 * accumulator, and a split would need a reduce launch and scratch), so the grid is n / NT
 * workgroups per row tile, each summing squares for every row of its tile first. Narrow tiles add
 * workgroups for the weight stream but repeat that prologue. At n = 2560, us per call:
 *
 *     columns   M=2   M=4   M=8   M=16   M=32
 *       16       68    70    72    124    280
 *       32       48    50    55     92    303
 *       64       60    63    69    103    189
 *
 * so 32 up to the 64-row tile and 64 at the 128-row one. The choice does not change any output. */
constexpr int kMtpTNTNarrow = 32, kMtpTNTWide = 64;

template <int RT, int NT, bool F8>
__global__ __launch_bounds__(kThreads)
void mtp_enter_tiled_kernel(const unsigned short* __restrict__ h, const unsigned short* __restrict__ e,
                            const float* __restrict__ wh, const float* __restrict__ we,
                            const void* __restrict__ fchv, const void* __restrict__ fcev, long fld,
                            unsigned short* __restrict__ x,
                            long rows, long n, int hc, int flat, float eps, float wadd,
                            long hrow, long erow, long xrow) { R4D_IKA_ENTRY();
    __shared__ unsigned short sAh[RT * kTAP];
    __shared__ unsigned short sAe[RT * kTAP];
    __shared__ unsigned short sBh[NT * kTAP];
    __shared__ unsigned short sBe[NT * kTAP];
    __shared__ float s_rs[RT];                 /* one per OUTPUT row (r,k) */
    __shared__ float s_re[RT];                 /* ne's scale, replicated per output row */
    __shared__ float s_et[RT + 1];             /* ne's scale, one per token of the tile */

    constexpr int MT = RT / 16, NT16 = NT / 16;
    constexpr int WM = (MT < kWaves) ? MT : kWaves, WN = kWaves / WM;
    constexpr int AM = (MT + WM - 1) / WM, AN = (NT16 + WN - 1) / WN;

    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long R    = rows * hc;
    const long r0   = (long)blockIdx.y * RT;
    const long j0   = (long)blockIdx.x * NT;
    if (r0 >= R || j0 >= n) return;

    /* ---- the scales, one output row per wave. `flat` sums the whole wide row (the same partials
     * added together).
     *
     * The sums of squares are latency chains (80 dependent loads per lane per row) and unhidden
     * they dominated (~170 us per call against ~50 for the weight stream). So a wave keeps loads in
     * flight: kSsRows rows at a time, kSsPre of each row's loads issued before the first is summed.
     * The embedding's scale is per token, since a token's hc output rows share `e`.
     *
     * Bit-identical: each row is summed by one wave, lane j = lane, lane + 32, ... ascending. */
    constexpr int kSsPre = 8, kSsRows = 4;
    auto sumsq = [&](const unsigned short* const* p, int nr, long len, float* out) {
        float acc[kSsRows];
#pragma unroll
        for (int k = 0; k < kSsRows; ++k) acc[k] = 0.0f;
        long j = lane;
        for (; j + (long)(kSsPre - 1) * kWave < len; j += (long)kSsPre * kWave) {
            uint32_t v[kSsRows][kSsPre];
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) {
#pragma unroll
                    for (int q = 0; q < kSsPre; ++q) v[k][q] = bfw(p[k] + j + (long)q * kWave);
                }
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) {
#pragma unroll
                    for (int q = 0; q < kSsPre; ++q) { const float f = bfw_f(v[k][q]); acc[k] += f * f; }
                }
        }
        for (; j < len; j += kWave)
#pragma unroll
            for (int k = 0; k < kSsRows; ++k)
                if (k < nr) { const float f = bf2f(p[k][j]); acc[k] += f * f; }
#pragma unroll
        for (int k = 0; k < kSsRows; ++k)
            if (k < nr) out[k] = wave_sum(acc[k]);
    };
    const long hlen = flat ? (long)hc * n : n;
    for (int rb = wave; rb < RT; rb += kWaves * kSsRows) {
        const unsigned short* p[kSsRows];
        int nr = 0;
        for (int rr = rb; rr < RT && nr < kSsRows; rr += kWaves, ++nr) {
            const long Ri = r0 + rr;
            const long rt = (Ri < R) ? Ri / hc : rows - 1, kt = (Ri < R) ? Ri % hc : 0;
            p[nr] = h + rt * hrow + (flat ? 0 : kt * n);
        }
        float ss[kSsRows];
        sumsq(p, nr, hlen, ss);
        if (lane == 0)
            for (int k = 0; k < nr; ++k)
                s_rs[rb + k * kWaves] = __frsqrt_rn(ss[k] / (float)hlen + eps);
    }
    /* The tile's tokens [t0, t1]: those of its real rows; padding rows past R use `rows - 1`, the
     * last real row's token. */
    const long t0 = r0 / hc;
    const long t1 = ((r0 + RT < R) ? (r0 + RT - 1) : (R - 1)) / hc;
    for (long tb = t0 + wave; tb <= t1; tb += kWaves * kSsRows) {
        const unsigned short* p[kSsRows];
        int nr = 0;
        for (long tt = tb; tt <= t1 && nr < kSsRows; tt += kWaves, ++nr) p[nr] = e + tt * erow;
        float ss[kSsRows];
        sumsq(p, nr, n, ss);
        if (lane == 0)
            for (int k = 0; k < nr; ++k)
                s_et[tb - t0 + k * kWaves] = __frsqrt_rn(ss[k] / (float)n + eps);
    }
    __syncthreads();
    for (int rr = tid; rr < RT; rr += kThreads) {
        const long Ri = r0 + rr;
        s_re[rr] = s_et[((Ri < R) ? Ri / hc : rows - 1) - t0];
    }
    __syncthreads();

    v8f acc[AM][AN];
#pragma unroll
    for (int im = 0; im < AM; ++im)
#pragma unroll
        for (int in = 0; in < AN; ++in) acc[im][in] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    /* The next K slice is loaded into registers while this one computes; otherwise each of the
     * n / kTKT slices exposes a full global latency, with few workgroups per CU at decode. A
     * thread's share of slice k + 1 (raw `h`, `e` and norm-weight values for its A items, weight
     * rows for its B items) is issued after slice k is written to LDS and awaited at the next
     * write. Values are unchanged. */
    constexpr int kAI = (RT * (kTKT / 8) + kThreads - 1) / kThreads;
    constexpr int kBI = (NT * (kTKT / 8) + kThreads - 1) / kThreads;
    struct APre { uint4 h, e; float4 wh0, wh1, we0, we1; };
    APre ap[kAI];
    /* A weight item is eight bf16 of a row, or at E4M3 its eight codes and their group's scale. */
    struct BPre16 { uint4 v; };
    struct BPre8  { uint2 c; float s; };
    using BPre = typename std::conditional<F8, BPre8, BPre16>::type;
    BPre bph[kBI], bpe[kBI];
    auto bload = [&](const void* base, long j, long k, BPre& o) {
        if constexpr (F8) {
            const unsigned char* row = (const unsigned char*)base + j * fld;
            o.c = *(const uint2*)(row + k);
            o.s = ((const float*)(row + n))[k / r4d_hc8::kDownGroup];
        } else {
            o.v = *(const uint4*)((const unsigned short*)base + j * n + k);
        }
    };
    auto bval = [&](const BPre& o) -> uint4 {
        if constexpr (F8) {
            float f[8];
            e4m3x8(o.c.x, o.c.y, f);
#pragma unroll
            for (int q = 0; q < 8; ++q) f[q] = f[q] * o.s;
            return f2bf8(f);
        } else {
            return o.v;
        }
    };
    /* An A item's rows are the same every K step: its token and sub-stream (a 64-bit division by
     * `hc`) are computed once here as element offsets. Inside the step, gfx12's compiler would
     * redo the division every slice. */
    uint32_t aoh[kAI], aoe[kAI], aow[kAI], ak8[kAI];
#pragma unroll
    for (int a = 0; a < kAI; ++a) {
        const int idx = tid + a * kThreads;
        const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
        const long Ri = r0 + rr;
        const long rt = (Ri < R) ? Ri / hc : rows - 1, kt = (Ri < R) ? Ri % hc : 0;
        aoh[a] = (uint32_t)(rt * hrow + kt * n + k8);
        aoe[a] = (uint32_t)(rt * erow + k8);
        aow[a] = (uint32_t)(kt * n + k8);
        ak8[a] = (uint32_t)k8;
    }
    auto issue = [&](long k0) {
#pragma unroll
        for (int a = 0; a < kAI; ++a) {
            const int idx = tid + a * kThreads;
            if (idx >= RT * (kTKT / 8)) break;
            ap[a].h   = *(const uint4*)(h + aoh[a] + k0);
            ap[a].e   = *(const uint4*)(e + aoe[a] + k0);
            ap[a].wh0 = *(const float4*)(wh + aow[a] + k0);
            ap[a].wh1 = *(const float4*)(wh + aow[a] + k0 + 4);
            ap[a].we0 = *(const float4*)(we + ak8[a] + k0);
            ap[a].we1 = *(const float4*)(we + ak8[a] + k0 + 4);
        }
#pragma unroll
        for (int b = 0; b < kBI; ++b) {
            const int idx = tid + b * kThreads;
            if (idx >= NT * (kTKT / 8)) break;
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            long j = j0 + tt; if (j >= n) j = n - 1;
            bload(fchv, j, k0 + k8, bph[b]);
            bload(fcev, j, k0 + k8, bpe[b]);
        }
    };
    issue(0);

    for (long k0 = 0; k0 < n; k0 += kTKT) {
        __syncthreads();
#pragma unroll
        for (int a = 0; a < kAI; ++a) {
            const int idx = tid + a * kThreads;
            if (idx >= RT * (kTKT / 8)) break;
            const int rr = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            const float sc = s_rs[rr], se = s_re[rr];
            const float wp[8] = { ap[a].wh0.x, ap[a].wh0.y, ap[a].wh0.z, ap[a].wh0.w,
                                  ap[a].wh1.x, ap[a].wh1.y, ap[a].wh1.z, ap[a].wh1.w };
            const float wq[8] = { ap[a].we0.x, ap[a].we0.y, ap[a].we0.z, ap[a].we0.w,
                                  ap[a].we1.x, ap[a].we1.y, ap[a].we1.z, ap[a].we1.w };
            float f8v[8];
            bf8_f(ap[a].h, f8v);
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * sc * (wp[q] + wadd);
            *(uint4*)(sAh + rr * kTAP + k8) = f2bf8(f8v);
            bf8_f(ap[a].e, f8v);
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * se * (wq[q] + wadd);
            *(uint4*)(sAe + rr * kTAP + k8) = f2bf8(f8v);
        }
#pragma unroll
        for (int b = 0; b < kBI; ++b) {
            const int idx = tid + b * kThreads;
            if (idx >= NT * (kTKT / 8)) break;
            const int tt = idx / (kTKT / 8), k8 = (idx % (kTKT / 8)) * 8;
            *(uint4*)(sBh + tt * kTAP + k8) = bval(bph[b]);
            *(uint4*)(sBe + tt * kTAP + k8) = bval(bpe[b]);
        }
        if (k0 + kTKT < n) issue(k0 + kTKT);
        __syncthreads();
#pragma unroll
        for (int im = 0; im < AM; ++im) {
            const int mt = wave / WN + im * WM;
            if (mt >= MT) continue;
#pragma unroll
            for (int in = 0; in < AN; ++in) {
                const int nt = wave % WN + in * WN;
                if (nt >= NT16) continue;
                acc[im][in] = gemm<kTKT / 16>(sAh, kTAP, mt, sBh, kTAP, nt, lane, acc[im][in]);
                acc[im][in] = gemm<kTKT / 16>(sAe, kTAP, mt, sBe, kTAP, nt, lane, acc[im][in]);
            }
        }
    }

    const int e0 = 8 * (lane >> 4), nn = lane & 15;
#pragma unroll
    for (int im = 0; im < AM; ++im) {
        const int mt = wave / WN + im * WM;
        if (mt >= MT) continue;
#pragma unroll
        for (int in = 0; in < AN; ++in) {
            const int nt = wave % WN + in * WN;
            if (nt >= NT16) continue;
            const long j = j0 + nt * 16 + nn;
            if (j >= n) continue;
            /* The eight rows are consecutive output rows: one division for the first, then the
             * (token, sub-stream) pair is stepped. */
            const long Rq = r0 + mt * 16 + e0;
            long tq = Rq / hc, kq = Rq % hc;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (Rq + q < R) x[tq * xrow + kq * n + j] = f2bf(acc[im][in][q]);
                if (++kq == hc) { kq = 0; ++tq; }
            }
        }
    }
}
/* ==================================================== mtp_enter from 32 tokens up
 *
 * The tiled kernel above suits a draft round's few rows; beyond that its costs grow with rows: it
 * computes the embedding term `ne[r] . fc_e[i]` once per output row, and each of its 40 column
 * blocks re-sums squares and re-stages the same A rows (6.2 ms per 2048-token chunk).
 *
 * Here the two products are separate GEMMs. Scales take one pass, a wave per row
 * (mtp_prefill_scale_kernel). The embedding term is a [rows, n] GEMM kept in f32 scratch; the
 * stream term is the [rows * hc, n] GEMM whose epilogue adds the token's embedding term before the
 * single bf16 rounding. Both use mtp_prefill_gemm_kernel: 128 x 128 tiles, eight waves of 64 x 32,
 * the next K tile in registers during compute, A normalised and weights decoded on the way to LDS.
 *
 * Bytes differ from the tiled kernel's (which accumulates both products together per K step);
 * acceptable for a draft head the trunk verifies. */
/* The form switches at 32 tokens: below, the grid is n/128 = 20 blocks and the three launches cost
 * ~100 us regardless of rows. us per call (tiled / this form), Flash-Next:
 *
 *      tokens    8        16       32        64        128       512        2048
 *              52 / 98  88 / 105  182 / 117  267 / 158  433 / 213  1540 / 627  6180 / 2430 */
constexpr long kMtpPrefillRows = 32;

/* One wave per row: rows [0, R) are the output rows (t, k) over `h` (sub-stream k of token t, or
 * the whole wide row when `flat`), rows [R, R + rows) the tokens over `e`. A lane sums j = lane,
 * lane + 32, ... in order, eight loads ahead of the adds. */
__global__ __launch_bounds__(kThreads)
void mtp_prefill_scale_kernel(const unsigned short* __restrict__ h,
                              const unsigned short* __restrict__ e,
                              float* __restrict__ rs, float* __restrict__ re,
                              long rows, long n, int hc, int flat, float eps, long hrow,
                              long erow) { R4D_IKA_ENTRY();
    const int  lane = threadIdx.x & (kWave - 1);
    const long row  = (long)blockIdx.x * kWaves + threadIdx.x / kWave;
    const long R    = rows * hc;
    if (row >= R + rows) return;
    const bool tok = row >= R;
    const long len = tok ? n : (flat ? (long)hc * n : n);
    const unsigned short* p = tok ? e + (row - R) * erow
                                  : h + (row / hc) * hrow + (flat ? 0 : (row % hc) * n);
    constexpr int kPre = 8;
    float acc = 0.0f;
    long j = lane;
    for (; j + (long)(kPre - 1) * kWave < len; j += (long)kPre * kWave) {
        uint32_t v[kPre];
#pragma unroll
        for (int q = 0; q < kPre; ++q) v[q] = bfw(p + j + (long)q * kWave);
#pragma unroll
        for (int q = 0; q < kPre; ++q) { const float f = bfw_f(v[q]); acc += f * f; }
    }
    for (; j < len; j += kWave) { const float f = bf2f(p[j]); acc += f * f; }
    acc = wave_sum(acc);
    if (lane == 0) {
        const float s = __frsqrt_rn(acc / (float)len + eps);
        if (tok) re[row - R] = s; else rs[row] = s;
    }
}

#define MP_BK    64                  /* K a staged tile: four WMMA k steps */
#define MP_PITCH (MP_BK + 8)         /* 144-byte LDS rows, as r4d_gemm_bf16_nt_tiled's */
#define MP_TM    4                   /* WMMA tiles a wave over M ... */
#define MP_TN    2                   /* ... and over N: 64 x 32 a wave, 128 x 128 a block */

/* C = normalise(A) @ fc^T for one of the two products. EPASS: A is `e`, one row per token, and the
 * f32 result goes to `eterm`. Otherwise A is `h` read as rows (t, k), and the result plus the
 * token's `eterm` row is rounded once into `x`. Weights are bf16 rows or, with F8, E4M3 rows with
 * f32 128-column group scales in each row's tail (r4d_hc_fp8.h), `fld` bytes apart. */
template <bool F8, bool EPASS>
__global__ __launch_bounds__(kThreads)
void mtp_prefill_gemm_kernel(const unsigned short* __restrict__ src, long srow,
                             const float* __restrict__ gain, const float* __restrict__ rscale,
                             const void* __restrict__ fcv, long fld,
                             float* __restrict__ eterm, unsigned short* __restrict__ x,
                             long rows, long n, int hc, float wadd, long xrow) { R4D_IKA_ENTRY();
    constexpr int BM = 2 * MP_TM * 16, BN = 4 * MP_TN * 16;
    constexpr int CPR = MP_BK / 8;                      /* 16-byte chunks a staged row */
    constexpr int AL = BM * CPR / kThreads, WL = BN * CPR / kThreads;
    static_assert(BM * CPR % kThreads == 0 && BN * CPR % kThreads == 0, "whole chunks");
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * MP_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * MP_PITCH];

    const int  tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
    const int  wm = wave / 4, wn = wave % 4;
    const long Mr = EPASS ? rows : rows * (long)hc;     /* A rows of this product */
    const long m0 = (long)blockIdx.y * BM, n0 = (long)blockIdx.x * BN;

    /* A thread's staging slots: chunk c = tid + 256 i is tile row c / CPR, K offset (c % CPR) * 8.
     * Each slot's row source, gain offset and scale are fixed for the whole K loop. */
    const unsigned short* asrc[AL];
    const float* again[AL];
    float asc[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gr = m0 + r < Mr ? m0 + r : Mr - 1;
        const long t = EPASS ? gr : gr / hc, kk = EPASS ? 0 : gr % hc;
        asrc[i]  = src + t * srow + kk * n + k8;
        again[i] = gain + kk * n + k8;
        asc[i]   = rscale[gr];
        adst[i]  = sA + r * MP_PITCH + k8;
    }
    const unsigned char* wrow[WL];
    const unsigned short* wsrc[WL];
    unsigned short* wdst[WL];
    int wk8[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gj = n0 + r < n ? n0 + r : n - 1;
        wrow[i] = (const unsigned char*)fcv + gj * fld;
        wsrc[i] = (const unsigned short*)fcv + gj * n + k8;
        wk8[i]  = k8;
        wdst[i] = sW + r * MP_PITCH + k8;
    }

    const unsigned short* fa = sA + (wm * MP_TM * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * MP_TN * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);

    v8f acc[MP_TM][MP_TN];
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) acc[i][j] = (v8f)(0.f);

    /* The next K tile's raw bytes, in registers while this one computes. */
    uint4  ra[AL];
    float4 rg0[AL], rg1[AL];
    uint2  rc[WL];
    float  rsc[WL];
    r4d_u32x4 rw[WL];                               /* registers; uint4 would sit in scratch */
    auto fetch = [&](long k0) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            ra[i]  = *(const uint4*)(asrc[i] + k0);
            rg0[i] = *(const float4*)(again[i] + k0);
            rg1[i] = *(const float4*)(again[i] + k0 + 4);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                const long k = k0 + wk8[i];
                rc[i]  = *(const uint2*)(wrow[i] + k);
                rsc[i] = ((const float*)(wrow[i] + n))[k / r4d_hc8::kDownGroup];
            } else {
                rw[i] = *(const r4d_u32x4*)(wsrc[i] + k0);
            }
        }
    };
    fetch(0);

    const long nk = n / MP_BK;
    for (long kt = 0; kt < nk; ++kt) {
        __syncthreads();                                /* the previous tile's fragments are read */
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            float f8v[8];
            bf8_f(ra[i], f8v);
            const float g[8] = { rg0[i].x, rg0[i].y, rg0[i].z, rg0[i].w,
                                 rg1[i].x, rg1[i].y, rg1[i].z, rg1[i].w };
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * asc[i] * (g[q] + wadd);
            *(uint4*)adst[i] = f2bf8(f8v);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                float f[8];
                e4m3x8(rc[i].x, rc[i].y, f);
#pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = f[q] * rsc[i];
                *(uint4*)wdst[i] = f2bf8(f);
            } else {
                *(r4d_u32x4*)wdst[i] = rw[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nk) fetch((kt + 1) * MP_BK);
#pragma unroll
        for (int s = 0; s < MP_BK / 16; ++s) {
            v8bf af[MP_TM], bf[MP_TN];
#pragma unroll
            for (int i = 0; i < MP_TM; ++i) af[i] = fragP(fa + i * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < MP_TN; ++j) bf[j] = fragP(fw + j * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < MP_TM; ++i)
#pragma unroll
                for (int j = 0; j < MP_TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
        }
    }

    /* Lane l holds column l & 15 of a tile and rows 8 (l >> 4) + e. */
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) {
            const long col = n0 + (wn * MP_TN + j) * 16 + (lane & 15);
            const long mb  = m0 + (wm * MP_TM + i) * 16 + 8 * (lane >> 4);
            if (col >= n) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const long m = mb + q;
                if (m >= Mr) continue;
                if constexpr (EPASS) {
                    eterm[m * n + col] = acc[i][j][q];
                } else {
                    const long t = m / hc, kk = m % hc;
                    x[t * xrow + kk * n + col] = f2bf(acc[i][j][q] + eterm[t * n + col]);
                }
            }
        }
}
/* qfn-on-ds lever MTE (Qwen loop round 45, QUEUE Q85; fn4 switch mtp_dec bit 4, RADIANCE_FN4_MTP_DEC): the prefill form's two
 * products at a draft pass's few tokens. pbs1 (c32, 32-row draft pass): mtp_enter 135.3 us for 13.1 MB of E4M3 weight (a ~21 us
 * floor at 640 GB/s): each product is n / 128 = 20 blocks, each walking all 40 K tiles of 64 one after another with one tile in
 * flight -- a latency chain, not a bandwidth bound. Here both products run in ONE launch (grid.y: the embedding product's row
 * tiles, then the stream product's) with K split SK ways over grid.z: block (x, y, z) walks K tiles [z kc, (z + 1) kc) with
 * mtp_prefill_gemm_kernel's staging, prefetch and WMMA order word for word and writes its f32 tile to `part` (z-major); then
 * mtp_prefill_sk_reduce_kernel sums each output's SK stream partials and SK embedding partials in ascending z and rounds once
 * into x. Other bytes than the one-chain form's (the K sum in SK pieces): drafts only -- the trunk verifies every draft. The
 * same bytes on every call (no atomics, a fixed order). */
template <bool F8>
__global__ __launch_bounds__(kThreads)
void mtp_prefill_gemm_sk_kernel(const unsigned short* __restrict__ h, long hrow,
                                const unsigned short* __restrict__ e, long erow,
                                const float* __restrict__ wh, const float* __restrict__ we,
                                const float* __restrict__ rs, const float* __restrict__ re,
                                const void* __restrict__ fchv, const void* __restrict__ fcev, long fld,
                                float* __restrict__ part, long rows, long n, int hc, float wadd,
                                int ye, long kc) {
    constexpr int BM = 2 * MP_TM * 16, BN = 4 * MP_TN * 16;
    constexpr int CPR = MP_BK / 8;
    constexpr int AL = BM * CPR / kThreads, WL = BN * CPR / kThreads;
    static_assert(BM * CPR % kThreads == 0 && BN * CPR % kThreads == 0, "whole chunks");
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * MP_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * MP_PITCH];

    const bool epass = (int)blockIdx.y < ye;   /* uniform a block */
    const unsigned short* src = epass ? e : h;
    const long srow = epass ? erow : hrow;
    const float* gain = epass ? we : wh;
    const float* rscale = epass ? re : rs;
    const void* fcv = epass ? fcev : fchv;
    const long R = rows * (long)hc;
    const long Mr = epass ? rows : R;
    /* part: [SK][rows + R][n] f32, the embedding product's rows first */
    float* pz = part + ((long)blockIdx.z * (rows + R) + (epass ? 0 : rows)) * n;

    const int  tid = threadIdx.x, wave = tid / kWave, lane = tid & (kWave - 1);
    const int  wm = wave / 4, wn = wave % 4;
    const long m0 = (long)(epass ? (int)blockIdx.y : (int)blockIdx.y - ye) * BM, n0 = (long)blockIdx.x * BN;

    const unsigned short* asrc[AL];
    const float* again[AL];
    float asc[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gr = m0 + r < Mr ? m0 + r : Mr - 1;
        const long t = epass ? gr : gr / hc, kk = epass ? 0 : gr % hc;
        asrc[i]  = src + t * srow + kk * n + k8;
        again[i] = gain + kk * n + k8;
        asc[i]   = rscale[gr];
        adst[i]  = sA + r * MP_PITCH + k8;
    }
    const unsigned char* wrow[WL];
    const unsigned short* wsrc[WL];
    unsigned short* wdst[WL];
    int wk8[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int  c = tid + kThreads * i, r = c / CPR, k8 = (c % CPR) * 8;
        const long gj = n0 + r < n ? n0 + r : n - 1;
        wrow[i] = (const unsigned char*)fcv + gj * fld;
        wsrc[i] = (const unsigned short*)fcv + gj * n + k8;
        wk8[i]  = k8;
        wdst[i] = sW + r * MP_PITCH + k8;
    }

    const unsigned short* fa = sA + (wm * MP_TM * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);
    const unsigned short* fw = sW + (wn * MP_TN * 16 + (lane & 15)) * MP_PITCH + 4 * (lane >> 4);

    v8f acc[MP_TM][MP_TN];
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) acc[i][j] = (v8f)(0.f);

    uint4  ra[AL];
    float4 rg0[AL], rg1[AL];
    uint2  rc[WL];
    float  rsc[WL];
    r4d_u32x4 rw[WL];
    auto fetch = [&](long k0) {
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            ra[i]  = *(const uint4*)(asrc[i] + k0);
            rg0[i] = *(const float4*)(again[i] + k0);
            rg1[i] = *(const float4*)(again[i] + k0 + 4);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                const long k = k0 + wk8[i];
                rc[i]  = *(const uint2*)(wrow[i] + k);
                rsc[i] = ((const float*)(wrow[i] + n))[k / r4d_hc8::kDownGroup];
            } else {
                rw[i] = *(const r4d_u32x4*)(wsrc[i] + k0);
            }
        }
    };
    const long nk = n / MP_BK;
    const long kt0 = (long)blockIdx.z * kc, kt1 = kt0 + kc < nk ? kt0 + kc : nk;
    if (kt0 < kt1) fetch(kt0 * MP_BK);
    for (long kt = kt0; kt < kt1; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            float f8v[8];
            bf8_f(ra[i], f8v);
            const float g[8] = { rg0[i].x, rg0[i].y, rg0[i].z, rg0[i].w,
                                 rg1[i].x, rg1[i].y, rg1[i].z, rg1[i].w };
#pragma unroll
            for (int q = 0; q < 8; ++q) f8v[q] = f8v[q] * asc[i] * (g[q] + wadd);
            *(uint4*)adst[i] = f2bf8(f8v);
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            if constexpr (F8) {
                float f[8];
                e4m3x8(rc[i].x, rc[i].y, f);
#pragma unroll
                for (int q = 0; q < 8; ++q) f[q] = f[q] * rsc[i];
                *(uint4*)wdst[i] = f2bf8(f);
            } else {
                *(r4d_u32x4*)wdst[i] = rw[i];
            }
        }
        __syncthreads();
        if (kt + 1 < kt1) fetch((kt + 1) * MP_BK);
#pragma unroll
        for (int s = 0; s < MP_BK / 16; ++s) {
            v8bf af[MP_TM], bf[MP_TN];
#pragma unroll
            for (int i = 0; i < MP_TM; ++i) af[i] = fragP(fa + i * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < MP_TN; ++j) bf[j] = fragP(fw + j * 16 * MP_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < MP_TM; ++i)
#pragma unroll
                for (int j = 0; j < MP_TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < MP_TM; ++i)
#pragma unroll
        for (int j = 0; j < MP_TN; ++j) {
            const long col = n0 + (wn * MP_TN + j) * 16 + (lane & 15);
            const long mb  = m0 + (wm * MP_TM + i) * 16 + 8 * (lane >> 4);
            if (col >= n) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const long m = mb + q;
                if (m < Mr) pz[m * n + col] = acc[i][j][q];
            }
        }
}

/* Lever MTE's sum: x[(t, k)][c] = bf16(sum_z stream_z[(t, k)][c] + sum_z emb_z[t][c]), z ascending, one rounding (the one-chain
 * form's single rounding of acc + eterm). One thread an output element. */
__global__ __launch_bounds__(kThreads)
void mtp_prefill_sk_reduce_kernel(const float* __restrict__ part, unsigned short* __restrict__ x,
                                  long rows, long n, int hc, int sk, long xrow) {
    const long R = rows * (long)hc;
    const long i = (long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= R * n) return;
    const long m = i / n, col = i % n, t = m / hc, kk = m % hc;
    const long zs = (rows + R) * n;
    float hs = 0.0f, es = 0.0f;
    for (int z = 0; z < sk; ++z) {
        es += part[z * zs + t * n + col];
        hs += part[z * zs + (rows + m) * n + col];
    }
    x[t * xrow + kk * n + col] = f2bf(hs + es);
}
#undef MP_BK
#undef MP_PITCH
#undef MP_TM
#undef MP_TN

/* The prefill form's scratch: the stream rows' scales, the tokens' scales, and the embedding term
 * in f32, each region 256-byte aligned. */
static inline long long mtp_prefill_bytes(long long rows, long long n, long long hc) {
    auto al = [](long long b) { return (b + 255) & ~255LL; };
    return al(rows * hc * 4) + al(rows * 4) + al(rows * n * 4);
}

/* ==================================================== down-product workgroup count
 *
 * The split counts row tiles (`nrt`) as well as column tiles. Counting only ceil(ncol/kTNT) (five
 * or six workgroups), or disabling the split at rt = 128, leaves a large decode step (e.g. sixteen
 * sequences at depth 3) with six workgroups on 64 CUs, a ~25% throughput cliff. As a function of
 * the whole grid, the split turns itself off once the grid is wide enough (about 2800 rows at this
 * model's ncol). */
static inline long hc_down_kchunk(long long lr, long long HN, long long nrt) {
    const long long nb     = ((lr + kTNT - 1) / kTNT) * (nrt > 0 ? nrt : 1);
    const long long chunks = (HN + kTKT - 1) / kTKT;
    long long want = (kTKSPLIT_WANT + nb - 1) / nb;
    if (want < 1) want = 1;
    if (want > chunks) want = chunks;
    return (long)(((chunks + want - 1) / want) * kTKT);
}
/* The row tile for a row count, defined once so the planner and the call site agree.
 *
 * Strictly greater than 64: at exactly 64 rows a 128-row tile re-reads the weight just as often
 * (once) but wastes half its LDS traffic and WMMA slots on clamped duplicate rows, and its 26112 B
 * of LDS fits two workgroups per WGP instead of three. Do not change to `>=`. */
static inline int hc_down_rt(long long rows) {
    return (rows > kTileMinRows) ? 128 : (rows > 32 ? 64 : 32);
}

/* The partial buffer for any row count up to the band's M, in bytes.
 *
 * `ks * rows` is not monotone in rows (fewer rows take a coarser tile and a deeper split), so the
 * band is walked rather than its endpoints checked. Once row tiles alone cover the part the split
 * is off and the buffer grows linearly, so the walk stops there and takes M as the last candidate.
 *
 * Invariant: derive the split from `lr` on both sides and size for the widest `ncol` a gain fold
 * can produce, or the partial buffer overruns. */
static inline long long hc_part_bytes(long long M, long long lr, long long HN) {
    const long long ncol = lr + (long long)kHcMax;
    const long long hi   = (M < 4096) ? M : 4096;
    long long worst = 0;
    for (long long r = 1; r <= hi; ++r) {
        const long long nrt = (r + hc_down_rt(r) - 1) / hc_down_rt(r);
        const long long ks  = (HN + hc_down_kchunk(lr, HN, nrt) - 1) / hc_down_kchunk(lr, HN, nrt);
        const long long b   = ks * r * ncol * 4;
        if (b > worst) worst = b;
    }
    if (M > hi) {
        const long long nrt = (M + hc_down_rt(M) - 1) / hc_down_rt(M);
        const long long ks  = (HN + hc_down_kchunk(lr, HN, nrt) - 1) / hc_down_kchunk(lr, HN, nrt);
        const long long b   = ks * M * ncol * 4;
        if (b > worst) worst = b;
    }
    return worst;
}

static inline void hc_down_tiled_launch(int rt, bool f8, const unsigned short* h, const float* w,
                                        const void* down, long dld, const float* scale,
                                        const unsigned short* injw,
                                        unsigned short* dbuf, unsigned short* inj, float* part,
                                        long rows, long n, int hc, long lr, long ncol, long hrow,
                                        long irow, long kc, float wadd, RadStream s) {
    const long HN = (long)hc * n;
    const dim3 gd((unsigned)((ncol + kTNT - 1) / kTNT), (unsigned)((rows + rt - 1) / rt),
                  (unsigned)((HN + kc - 1) / kc));
#define HC_DOWN_CASE(RT_, F8_)                                                                   \
    hipLaunchKernelGGL((g_r4d_chain_arg ? &r4dchain_hc_down_tiled<RT_, kTNT, F8_>                \
                                        : &hc_down_tiled_kernel<RT_, kTNT, F8_>), gd, dim3(kThreads), 0, \
                       (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part, rows, n,  \
                       hc, lr, ncol, hrow, irow, kc, wadd)
    switch (rt) {
        case 32:  if (f8) HC_DOWN_CASE(32, true);  else HC_DOWN_CASE(32, false);  break;
        case 64:  if (f8) HC_DOWN_CASE(64, true);  else HC_DOWN_CASE(64, false);  break;
        default:  if (f8) HC_DOWN_CASE(128, true); else HC_DOWN_CASE(128, false); break;
    }
#undef HC_DOWN_CASE
}

/* fn4 F1a: hc_down_tiled_launch's grid with the reduce folded in (hc_down_tiled_fr_kernel); `part`
 * non-null and a split of at least two, `ctr` gridDim.x * gridDim.y zeroed counters. */
static inline void hc_down_tiled_fr_launch(int rt, bool f8, const unsigned short* h, const float* w,
                                           const void* down, long dld, const float* scale,
                                           const unsigned short* injw,
                                           unsigned short* dbuf, unsigned short* inj, float* part,
                                           long rows, long n, int hc, long lr, long ncol, long hrow,
                                           long irow, long kc, float wadd, unsigned int* ctr,
                                           float inv_hc, bool v2, RadStream s) {
    const long HN = (long)hc * n;
    const dim3 gd((unsigned)((ncol + kTNT - 1) / kTNT), (unsigned)((rows + rt - 1) / rt),
                  (unsigned)((HN + kc - 1) / kc));
    /* Through r4d_emit, so r4d_record_dispatches sees the folded form (the pair launches through
     * hipLaunchKernelGGL, which it does not record). */
#define HC_DOWN_FR_CASE(RT_, F8_)                                                                \
    (void)R4D_EMIT(s, (v2 ? (g_r4d_chain_arg ? &r4dchain_hc_down_tiled_fr2<RT_, kTNT, F8_>        \
                                             : &hc_down_tiled_fr2_kernel<RT_, kTNT, F8_>)         \
                          : (g_r4d_chain_arg ? &r4dchain_hc_down_tiled_fr<RT_, kTNT, F8_>         \
                                             : &hc_down_tiled_fr_kernel<RT_, kTNT, F8_>)), gd, dim3(kThreads), 0, \
                   h, w, down, dld, scale, injw, dbuf, inj, part, rows, n,                       \
                   hc, lr, ncol, hrow, irow, kc, wadd, ctr, inv_hc)
    switch (rt) {
        case 32:  if (f8) HC_DOWN_FR_CASE(32, true);  else HC_DOWN_FR_CASE(32, false);  break;
        case 64:  if (f8) HC_DOWN_FR_CASE(64, true);  else HC_DOWN_FR_CASE(64, false);  break;
        default:  if (f8) HC_DOWN_FR_CASE(128, true); else HC_DOWN_FR_CASE(128, false); break;
    }
#undef HC_DOWN_FR_CASE
}

static inline void hc_down_wide_launch(bool f8, const unsigned short* h, const float* w,
                                       const void* down, long dld, const float* scale,
                                       const unsigned short* injw,
                                       unsigned short* dbuf, unsigned short* inj, float* part,
                                       long rows, long n, int hc, long lr, long ncol, long hrow,
                                       long irow, long kc, float wadd, RadStream s) {
    const long HN = (long)hc * n;
    const dim3 gd((unsigned)((ncol + kWideNT - 1) / kWideNT),
                  (unsigned)((rows + kWideRT - 1) / kWideRT), (unsigned)((HN + kc - 1) / kc));
#define HC_DW_CASE(F8_)                                                                          \
    hipLaunchKernelGGL((hc_down_wide_kernel<kWideNT, F8_>), gd, dim3(kThreads), 0,               \
                       (hipStream_t)s, h, w, down, dld, scale, injw, dbuf, inj, part, rows, n,  \
                       hc, lr, ncol, hrow, irow, kc, wadd)
    if (f8) HC_DW_CASE(true); else HC_DW_CASE(false);
#undef HC_DW_CASE
}

static inline void hc_up_tiled_launch(int rt, bool f8, const void* up, long uld,
                                      const unsigned short* dbuf, unsigned short* ubuf, long rows,
                                      long hn, long lr, RadStream s) {
    const dim3 gu((unsigned)((hn + kTNT - 1) / kTNT), (unsigned)((rows + rt - 1) / rt));
#define HC_UP_CASE(RT_, F8_)                                                                     \
    hipLaunchKernelGGL((hc_up_tiled_kernel<RT_, kTNT, F8_>), gu, dim3(kThreads), 0,               \
                       (hipStream_t)s, up, uld, dbuf, ubuf, rows, hn, lr)
    switch (rt) {
        case 32:  if (f8) HC_UP_CASE(32, true);  else HC_UP_CASE(32, false);  break;
        case 64:  if (f8) HC_UP_CASE(64, true);  else HC_UP_CASE(64, false);  break;
        default:  if (f8) HC_UP_CASE(128, true); else HC_UP_CASE(128, false); break;
    }
#undef HC_UP_CASE
}

/* The PF2 form's weight planes in the `u` scratch, in bytes: mix_down (and the inject weights) in
 * fragment order over ntt n-tiles, then (E4M3 only) mix_up decoded to [HN][lr] bf16. */
static inline long long pf2_plane_bytes(long long HN, long long lr, long long ntt, bool f8) {
    return ntt * 16 * HN * 2 + (f8 ? HN * lr * 2 : 0);
}

/* Rows of `u` in the scratch, [rows][HN] bf16: the band's M and, at a band reaching the PF2 rule,
 * at least the rows its planes need at the widest fold (ncol = lr + hc) and either dtype,
 * ceil((lr + hc) / 16) * 16 + lr. The scratch hook and the launcher both size `u` from this. */
static inline long long hc_u_rows(long long M, long long lr, long long hc) {
    const long long pf2 = ((lr + hc + 15) / 16) * 16 + lr;
    return (M >= kPf2MinRows && pf2 > M) ? pf2 : M;
}

/* Qwen loop round 88, lever HPR (fn4 hc_plane, RADIANCE_FN4_HC_PLANE at start; QUEUE Q177): PF2's weight planes kept.
 * The prologue (hc_pf2_prep_kernel) decodes a connection's mix_down (+ inject weights) into the WMMA fragment plane and
 * mix_up E4M3 -> bf16; on the served stack (hc_readv bit 3: the norm scales are already in `scale`) it does nothing else,
 * so its output depends on the WEIGHTS ALONE. A pipelined step reads every connection once a piece (step_pipelined: the
 * pre-mixer connection for p = 0 .. K - 1 back to back, the pre-MoE one piece by piece beside the MoE), so at span 2 each
 * plane is decoded twice in a row (q5co: 194 prologues a 4,096-row piece, 97 connections; 116 us p50 each beside the
 * pushes). N > 0 keeps the last N decoded planes in device slots of this (device, stream) -- libr4d's own memory, one
 * hipMalloc of N x the plane at the first PF2 read -- keyed by the weights (mix_down / mix_up / inject_w pointers, their
 * pitches, HN, lowrank, the fold, the dtype): a read whose planes a slot holds skips the decode (the prologue keeps only
 * its norm-scale blocks, if any) and its down product / up-mix read the slot; a miss decodes into the least recently
 * used slot. The slot bytes are the bytes the prologue writes into `u` today (the same kernel on the same weights), so
 * every output byte is today's. Ordering: hc_* rows are stream-ordered (rad_kernel_concurrent excludes them), live
 * dispatches keep the barrier bit, so a slot's decode precedes its readers and its next decode follows them. Tapes: the
 * lever engages only while no tape is being captured (the core's rad_tape_capturing): a recorded pass decodes into `u`
 * as today and its play touches no slot, so a slot's tag never goes stale (weights do not move after load). 0 = today;
 * -1 until the environment is read. */
static std::atomic<int> g_hc_plane{-1};
static int hc_plane() {
    int v = g_hc_plane.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_HC_PLANE");
        int on = (e && *e) ? std::atoi(e) : 0;
        if (on < 0) on = 0;
        if (on > 4) on = 4;
        int want = -1;
        g_hc_plane.compare_exchange_strong(want, on, std::memory_order_relaxed);
        v = g_hc_plane.load(std::memory_order_relaxed);
    }
    return v;
}
struct HprKey {
    const void* down; const void* up; const void* injw;
    long dld, uld, HN, lr, ncol; bool f8;
    bool operator==(const HprKey& o) const {
        return down == o.down && up == o.up && injw == o.injw && dld == o.dld && uld == o.uld && HN == o.HN &&
               lr == o.lr && ncol == o.ncol && f8 == o.f8;
    }
};
struct HprSet {
    int dev = -1; RadStream s = nullptr;
    unsigned char* base = nullptr; long long slot_bytes = 0; int nslots = 0;
    HprKey key[4]; bool valid[4] = { false, false, false, false }; unsigned long long used[4] = { 0, 0, 0, 0 };
    unsigned long long tick = 0;
};
static std::mutex g_hpr_mu;
static HprSet g_hpr_sets[32];
static int g_hpr_nsets = 0;
static std::atomic<long long> g_hpr_hits{0}, g_hpr_decodes{0}, g_hpr_capture{0}, g_hpr_nomem{0};
static std::atomic<int> g_hpr_untaped{0};   /* r4d_selftest: no tapes in this process */
static bool hpr_capturing() {
    using CapFn = int (*)(void);
    static CapFn cap = [] { return (CapFn)dlsym(RTLD_DEFAULT, "rad_tape_capturing"); }();
    if (cap) return cap() != 0;
    return g_hpr_untaped.load(std::memory_order_relaxed) == 0;   /* no tape query: only where no pass is recorded */
}
/* The slot for these weights on (this device, `s`): returns it and sets *hit when it already holds their planes; nullptr
 * (today's `u`) when the lever is off, a tape is open, the memory is not there or the planes do not fit a slot. */
static unsigned char* hpr_take(RadStream s, const HprKey& k, long long need, bool* hit) {
    *hit = false;
    const int ns = hc_plane();
    if (ns <= 0) return nullptr;
    if (hpr_capturing()) { g_hpr_capture.fetch_add(1, std::memory_order_relaxed); return nullptr; }
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(g_hpr_mu);
    HprSet* st = nullptr;
    for (int i = 0; i < g_hpr_nsets; ++i)
        if (g_hpr_sets[i].dev == dev && g_hpr_sets[i].s == s) { st = &g_hpr_sets[i]; break; }
    if (!st) {
        if (g_hpr_nsets >= (int)(sizeof(g_hpr_sets) / sizeof(g_hpr_sets[0]))) return nullptr;
        st = &g_hpr_sets[g_hpr_nsets++];
        st->dev = dev; st->s = s;
    }
    if (!st->base) {
        if (st->slot_bytes < 0) return nullptr;   /* refused once: no retry */
        const long long sb = (need + 255) / 256 * 256;
        void* p = nullptr;
        /* the slots the switch asks for at the first PF2 read (a later larger value uses these) */
        if (hipMalloc(&p, (size_t)(sb * ns)) != hipSuccess || !p) {
            (void)hipGetLastError();
            st->slot_bytes = -1;
            g_hpr_nomem.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "radiance: libr4d: lever HPR (hc_plane %d): no device memory for %d x %lld bytes of plane slots on "
                                 "device %d: PF2 reads decode into `u` as today\n", ns, ns, sb, dev);
            return nullptr;
        }
        st->base = (unsigned char*)p; st->slot_bytes = sb; st->nslots = ns;
        static std::atomic<int> said{0};
        if (said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever HPR (hc_plane %d): PF2's weight planes kept in %d slots of %lld bytes "
                                 "a (device, stream), allocated at the first PF2 read; a read whose planes a slot holds skips the "
                                 "decode (the same bytes)\n", ns, ns, sb);
    }
    if (need > st->slot_bytes) return nullptr;
    const int use = ns < st->nslots ? ns : st->nslots;
    ++st->tick;
    for (int i = 0; i < use; ++i)
        if (st->valid[i] && st->key[i] == k) {
            st->used[i] = st->tick; *hit = true;
            g_hpr_hits.fetch_add(1, std::memory_order_relaxed);
            return st->base + (long long)i * st->slot_bytes;
        }
    int v = 0;
    for (int i = 0; i < use; ++i) {
        if (!st->valid[i]) { v = i; break; }
        if (st->used[i] < st->used[v]) v = i;
    }
    st->key[v] = k; st->valid[v] = true; st->used[v] = st->tick;
    g_hpr_decodes.fetch_add(1, std::memory_order_relaxed);
    return st->base + (long long)v * st->slot_bytes;
}

/* The PF2 form: prologue, down product, reduce, up product and mix, codes. `wsp` is the plane
 * space (the `u` buffer); the caller has checked it holds pf2_plane_bytes() and that hc is 4.
 * Returns a RAD code. */
static int hc_pf2_launch(bool f8, bool i8, const unsigned short* h, const float* w,
                         const void* down, long dld, const void* up, long uld,
                         const unsigned short* injw, unsigned short* dbuf, float* scale,
                         unsigned char* wsp, float* part, unsigned short* x,
                         unsigned short* inj, unsigned char* q, float* qs, unsigned char* rq,
                         float* rqs, long rows, long n, int hc, long lr, long ncol, long hrow,
                         long irow, long xrow, long qrow, long srow, long rqrow, long rsrow,
                         long kc, int ks, float eps, float wadd, bool sc_ready, RadStream s,
                         bool zsplit = false, bool pfc = false) {
    const long HN  = (long)hc * n;
    const long ntt = (ncol + 15) / 16;                        /* plane n-tiles */
    /* lever HPR: a kept plane of these weights, or the slot to decode them into (nullptr: `u` as today) */
    bool hpr_hit = false;
    if (unsigned char* sl = hpr_take(s, HprKey{ down, up, injw, dld, uld, HN, lr, ncol, f8 },
                                     pf2_plane_bytes(HN, lr, ntt, f8), &hpr_hit))
        wsp = sl;
    uint4* const          plane = (uint4*)wsp;
    unsigned short* const udec  = f8 ? (unsigned short*)(wsp + ntt * 16 * HN * 2) : nullptr;
    const unsigned short* ubf   = f8 ? udec : (const unsigned short*)up;

    const long nnb  = (rows * hc + kWaves - 1) / kWaves;
    const long work = ntt * (HN / 16) * kWave + (udec ? HN * (lr / 8) : 0);
    long ndec = (work + kThreads - 1) / kThreads;
    if (ndec > 512) ndec = 512;
    if (hpr_hit) ndec = 0;   /* lever HPR: the slot holds these planes -- only the norm-scale blocks (if any) run */
    const int stg = g_hc_pf2_stages.load(std::memory_order_relaxed);
    const bool r32 = (hc_readv() & 2) != 0;
    /* fn4 hc_readv bit 2: the norm scales in the down product (whole-stream K chunks only); the prologue then
     * decodes the weight planes alone. Bit 3 (`sc_ready`): `scale` already holds them (the preceding hc_write
     * stored them), so neither computes them and the prologue decodes the planes alone. */
    const bool fsc = !sc_ready && (hc_readv() & 4) != 0 && kc % n == 0;
    const long nnb_p = (fsc || sc_ready) ? 0 : nnb;
    if ((stg & 1) && nnb_p + ndec > 0) {   /* lever HPR: a kept plane under sc_ready / fsc launches no prologue */
    if (pfc)   /* lever PFC: the chained form */
    hipLaunchKernelGGL(r4dchain_hc_pf2_prep, dim3((unsigned)(nnb_p + ndec)), dim3(kThreads), 0,
                       (hipStream_t)s, h, scale, rows, n, hc, hrow, eps, nnb_p, down, dld, f8, injw,
                       (const unsigned char*)up, uld, plane, udec, lr, ncol, ntt);
    else
    hipLaunchKernelGGL(hc_pf2_prep_kernel, dim3((unsigned)(nnb_p + ndec)), dim3(kThreads), 0,
                       (hipStream_t)s, h, scale, rows, n, hc, hrow, eps, nnb_p, down, dld, f8, injw,
                       (const unsigned char*)up, uld, plane, udec, lr, ncol, ntt);
    }
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    float* const kpart = ks > 1 ? part : nullptr;
    /* Through r4d_emit, so r4d_record_dispatches sees which down product ran. */
    if ((stg & 2) && fsc)
        (void)R4D_EMIT(s, (r32 ? &hc_down_pf2_fs_kernel<32> : &hc_down_pf2_fs_kernel<kPf2RT>),
                       dim3((unsigned)((rows + (r32 ? 31 : kPf2RT - 1)) / (r32 ? 32 : kPf2RT)), (unsigned)ks),
                       dim3(kThreads), 0, h, w, (const uint4*)plane, (const float*)scale, dbuf, inj,
                       kpart, rows, n, hc, lr, ncol, ntt, hrow, irow, kc, wadd, scale, eps);
    else if ((stg & 2) && r32 && pfc)   /* lever PFC: the chained form */
        (void)R4D_EMIT(s, &r4dchain_hc_down_pf2_r32, dim3((unsigned)((rows + 31) / 32), (unsigned)ks, zsplit ? (unsigned)kPf2NW : 1u),
                       dim3(kThreads), 0, h, w, (const uint4*)plane, (const float*)scale, dbuf, inj,
                       kpart, rows, n, hc, lr, ncol, ntt, hrow, irow, kc, wadd);
    else if ((stg & 2) && r32)
        (void)R4D_EMIT(s, &hc_down_pf2_r32_kernel, dim3((unsigned)((rows + 31) / 32), (unsigned)ks, zsplit ? (unsigned)kPf2NW : 1u),
                       dim3(kThreads), 0, h, w, (const uint4*)plane, (const float*)scale, dbuf, inj,
                       kpart, rows, n, hc, lr, ncol, ntt, hrow, irow, kc, wadd);
    else if (stg & 2)
        (void)R4D_EMIT(s, &hc_down_pf2_kernel,
                       dim3((unsigned)((rows + kPf2RT - 1) / kPf2RT), (unsigned)ks, zsplit ? (unsigned)kPf2NW : 1u),
                       dim3(kThreads), 0, h, w, (const uint4*)plane, (const float*)scale, dbuf, inj,
                       kpart, rows, n, hc, lr, ncol, ntt, hrow, irow, kc, wadd);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;

    if (ks > 1 && (stg & 4)) {
        const long tot = rows * ncol;
        if (pfc)   /* lever PFC: the chained form (r4dchain_hc_down_reduce, CRW's) */
        hipLaunchKernelGGL(r4dchain_hc_down_reduce,
                           dim3((unsigned)((tot + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                           (hipStream_t)s, (const float*)part, dbuf, inj, rows, lr, ncol, irow, ks,
                           1.0f / (float)hc);
        else
        hipLaunchKernelGGL(hc_down_reduce_kernel,
                           dim3((unsigned)((tot + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                           (hipStream_t)s, (const float*)part, dbuf, inj, rows, lr, ncol, irow, ks,
                           1.0f / (float)hc);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }

    /* The up product and mix: the wide kernel at 256 rows over a bf16 mix_up with row pitch lr
     * (the decoded plane, or the stored matrix at bf16). */
    const int umv = hc_upmix() & 7;
    if ((stg & 8) && umv) {
        const unsigned gy256 = (unsigned)((rows + 255) / 256), gy128 = (unsigned)((rows + 127) / 128);
#define HC_PF3(RT_, CH_, PRE_)                                                                     \
        (void)R4D_EMIT(s, (&hc_up_mix_pf3_kernel<RT_, CH_, PRE_>), dim3((unsigned)(n / CH_),          \
                       RT_ == 256 ? gy256 : gy128), dim3(kThreads), 0, ubf, lr,                    \
                       (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr,    \
                       hrow, xrow, wadd)
        switch (umv) {
            case 5:
                if (lr == 320 && pfc) {   /* lever PFC: the chained form */
                    (void)R4D_EMIT(s, (&r4dchain_hc_up_mix_pf5<256, 320>), dim3((unsigned)(n / 16), gy256), dim3(kThreads), 0,
                                   ubf, lr, (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr, hrow,
                                   xrow, wadd);
                } else if (lr == 320) {
                    (void)R4D_EMIT(s, (&hc_up_mix_pf5_kernel<256, 320>), dim3((unsigned)(n / 16), gy256), dim3(kThreads), 0,
                                   ubf, lr, (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr, hrow,
                                   xrow, wadd);
                } else {
                    hipLaunchKernelGGL((hc_up_mix_wide_kernel<4, false, kPf2UpRT>),
                                       dim3((unsigned)(n / kWideCH), (unsigned)((rows + kPf2UpRT - 1) / kPf2UpRT)),
                                       dim3(kThreads), 0, (hipStream_t)s, (const void*)ubf, lr,
                                       (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr, hrow,
                                       xrow, wadd);
                }
                break;
            case 1:  HC_PF3(256, 16, false); break;
            case 2:  HC_PF3(128, 32, true);  break;
            case 3:  HC_PF3(128, 32, false); break;
            default: HC_PF3(128, 16, true);  break;
        }
#undef HC_PF3
    } else if (stg & 8)
    hipLaunchKernelGGL((hc_up_mix_wide_kernel<4, false, kPf2UpRT>),
                       dim3((unsigned)(n / kWideCH), (unsigned)((rows + kPf2UpRT - 1) / kPf2UpRT)),
                       dim3(kThreads), 0, (hipStream_t)s, (const void*)ubf, lr,
                       (const unsigned short*)dbuf, h, w, (const float*)scale, x, rows, n, lr, hrow,
                       xrow, wadd);
    if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    if (stg & 16) hc_quant_rows_launch(i8, x, q, qs, rq, rqs, rows, n, xrow, qrow, srow, rqrow, rsrow, s, pfc);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace

// ============================================================== the plugin ABI entry points

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H, HCW_SS };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS, HCR_SS };

/* LDS for kernel A's bf16 N beside its static planes: gfx1201 gives a workgroup 64 KiB, so N gets
 * 64 KiB less kHcReadAStaticLds (30576 elements). The row table claims `n <= 7552` and `hc <= 4`
 * (30208); the shim refuses larger shapes instead of failing the launch. */
static const long kHcLdsMaxHN = (65536 - kHcReadAStaticLds) / (long)sizeof(unsigned short);

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow) {
    *n  = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc <= 1 || *hc > kHcMax) return R4D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r4d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R4D_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int r4d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, HCE_X);
    const RadTensor* h = r4d_opt(a, HCE_H);
    if (!x || !h) return R4D_NO(RAD_E_INVAL);
    R4D_DT(x, RAD_BF16); R4D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return (int)hipGetLastError();
}

extern "C" int r4d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r4d_opt(a, HCW_Y);
    const RadTensor* inj = r4d_opt(a, HCW_INJ);
    const RadTensor* h   = r4d_opt(a, HCW_H);
    if (!y || !inj || !h) return R4D_NO(RAD_E_INVAL);
    R4D_DT(y, RAD_BF16); R4D_DT(inj, RAD_BF16); R4D_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r4d_rows_pitch(y, n, &yrows);
    const long long irow = r4d_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R4D_NO(RAD_E_STRIDE);

    /* fn4 hc_readv bit 3 (W1b): the next read's norm scales into `ss` (hc_ss_operand's rule, which the read applies
     * to the same operand). Where every access is 16-byte aligned and n is whole 256-element chunks, the write
     * itself computes them (hc_write_ss_kernel); elsewhere the plain write runs and then the read's own pass
     * (hc_norm_scale_kernel) into `ss`, so a read handed `ss` always finds them. `eps` is the read's; a write asked
     * for scales without it is refused rather than guessed. */
    const RadTensor* ss = hc_ss_operand(r4d_opt(a, HCW_SS), (long)rows);
    /* qfn-on-ds lever HWC (hc_readv bit 13, Qwen loop round 19): the write's chained forms (r4d_chain.h: the same bodies between
     * a wait and an add) where the row chains and the step holds at most kHcWriteChainRows rows. Past arw_rows the write
     * sits between two chained kernels (the two-shot all-reduce before it, the read after it); its plain form kept the
     * barrier bit on both sides (Qwen loop prof5 stamps: 96 + 85-94 ordered gaps a trunk pass at 32-128 rows). */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 &&
                    ((hc_write_chain() && ((long)rows <= kHcWriteChainRows || r4d_chain_rows_ok(rows, kChainFamHcWrite)))   /* IDEAS lever CRW: bit 8 */
                     || hc_pfc(rows));   /* lever PFC: the prefill write's chained form (rows above kR4dChainWideRows only) */
    float eps = 0.0f;
    if (ss) {
        const double e = r4d_getf(a, "eps", -1.0);
        if (!(e >= 0.0)) return R4D_NO(RAD_E_INVAL);
        eps = (float)e;
        if ((n % kThreads) == 0 && (yrow % 8) == 0 && (hrow % 8) == 0 &&
            ((uintptr_t)y->data % 16) == 0 && ((uintptr_t)h->data % 16) == 0) {
            const long nb = ((long)rows * hc + kWaves - 1) / kWaves;
            return R4D_EMIT(stream, (ch ? &r4dchain_hc_write_ss : &hc_write_ss_kernel), dim3((unsigned)nb), dim3(kThreads), 0,
                            (const unsigned short*)y->data, (const unsigned short*)inj->data,
                            (unsigned short*)h->data, (float*)ss->data, (long)rows, (long)n, (int)hc,
                            (long)yrow, (long)irow, (long)hrow, eps);
        }
    }

    /* fn4 hcw: the eight-wide form where every 16-byte access is aligned (same bytes). Through
     * r4d_emit, so r4d_record_dispatches sees which form ran. */
    if (hc_write_vec((long)rows) && (n % 8) == 0 && (yrow % 8) == 0 && (hrow % 8) == 0 &&
        ((uintptr_t)y->data % 16) == 0 && ((uintptr_t)h->data % 16) == 0) {
        const long items = (long)rows * (long)(n / 8);
        const unsigned vblocks = (unsigned)((items + kThreads - 1) / kThreads);
        const int wrc = R4D_EMIT(stream, (ch ? &r4dchain_hc_write_vec : &hc_write_vec_kernel), dim3(vblocks), dim3(kThreads), 0,
                                 (const unsigned short*)y->data,
                                 (const unsigned short*)inj->data, (unsigned short*)h->data,
                                 (long)rows, (long)n, (int)hc, (long)yrow, (long)irow, (long)hrow);
        if (wrc != RAD_OK || !ss) return wrc;
    } else {
        const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
        const int wrc = R4D_EMIT(stream, (ch ? &r4dchain_hc_write : &hc_write_kernel), dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                                 (const unsigned short*)y->data,
                                 (const unsigned short*)inj->data, (unsigned short*)h->data,
                                 (long)rows, (long)n, (int)hc, (long)yrow, (long)irow, (long)hrow);
        if (wrc != RAD_OK || !ss) return wrc;
    }
    /* The scales the fused form could not take: the read's own pass, into `ss`. */
    return R4D_EMIT(stream, (ch ? &r4dchain_hc_norm_scale : &hc_norm_scale_kernel), dim3((unsigned)hc, (unsigned)rows), dim3(kThreads), 0,
                    (const unsigned short*)h->data, (float*)ss->data, (long)rows, (long)n, (long)hrow, eps);
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int r4d_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r4d_opt(a, HCP_H);
    const RadTensor* v  = r4d_opt(a, HCP_V);
    const RadTensor* on = r4d_opt(a, HCP_ON);
    if (!h || !v || !on) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(v, RAD_F32); R4D_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long vrows = 0, onrows = 0;
    if (r4d_rows_pitch(v, n, &vrows) < 0 || vrows != 1) return R4D_NO(RAD_E_STRIDE);
    if (r4d_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R4D_NO(RAD_E_STRIDE);

    return R4D_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow,
                    (float)r4d_getf(a, "scale", 1.0));
}

enum { MTE_H = 0, MTE_E, MTE_WH, MTE_WE, MTE_FCH, MTE_FCE, MTE_X };

/* qfn-on-ds lever MTE (Qwen loop round 45): bit 4 of the Qwen switch mtp_dec (the architecture takes bits 1 / 2, this library
 * bit 4; RADIANCE_FN4_MTP_DEC at start, the core's start-value rule); RADIANCE_FN4_MTE_SK = the K split (2..10, default 4),
 * RADIANCE_FN4_MTE_MIN = the fewest tokens it takes (default 8; a band without scratch keeps today's form); the bench hook
 * r4d_mte_bench(v) overrides the switch (-1 = the switch). */
constexpr long kMteMaxRows = 128;
static std::atomic<int> g_mtp_dec{-1};
static std::atomic<int> g_mte_bench{-1};
extern "C" void r4d_mte_bench(int v) { g_mte_bench.store(v, std::memory_order_relaxed); }
/* The switch's value as this library holds it (the start env until the first POST). Also read by r4d_gemm_w2a8_nt.hip (bit 8,
 * lever W2K, Qwen loop round 47): r4d_mtp_dec_bits(). */
extern "C" int r4d_mtp_dec_bits(void) {
    int v = g_mtp_dec.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_FN4_MTP_DEC");
        int n = 0;
        if (e && *e && *e != '0') { n = std::atoi(e); n = n > 1 ? n : 1; }
        int expect = -1;
        g_mtp_dec.compare_exchange_strong(expect, n & 31, std::memory_order_relaxed);
        v = g_mtp_dec.load(std::memory_order_relaxed);
    }
    return v;
}
static bool mte_on() {
    const int b = g_mte_bench.load(std::memory_order_relaxed);
    if (b >= 0) return (b & 4) != 0;
    return (r4d_mtp_dec_bits() & 4) != 0;
}
static long long mte_sk(long long n) {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_FN4_MTE_SK");
        const int k = e && *e ? std::atoi(e) : 4;
        return k >= 2 && k <= 10 ? k : 4;
    }();
    const long long nk = n / 64;
    return v < nk ? v : nk;
}
static long mte_min() {
    static const long v = [] {
        const char* e = std::getenv("RADIANCE_FN4_MTE_MIN");
        const long k = e && *e ? std::atol(e) : 8;
        return k >= 1 ? k : 8;
    }();
    return v;
}
static void mte_note(long long rows, long long sk) {
    static std::atomic<int> said{0};
    if (said.exchange(1) == 0)
        std::fprintf(stderr, "radiance: libr4d: lever MTE (mtp_dec bit 4): first split-K mtp_enter at %lld tokens (K in %lld pieces, "
                             "one launch for both products + the sum; drafts only)\n", rows, sk);
}

extern "C" int r4d_rad_mtp_enter(const RadArgs* a, RadStream stream) {
    int emit_rc = RAD_OK;
    const RadTensor* h   = r4d_opt(a, MTE_H);
    const RadTensor* e   = r4d_opt(a, MTE_E);
    const RadTensor* wh  = r4d_opt(a, MTE_WH);
    const RadTensor* we  = r4d_opt(a, MTE_WE);
    const RadTensor* fch = r4d_opt(a, MTE_FCH);
    const RadTensor* fce = r4d_opt(a, MTE_FCE);
    const RadTensor* x   = r4d_opt(a, MTE_X);
    if (!h || !e || !wh || !we || !fch || !fce || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(e, RAD_BF16); R4D_DT(x, RAD_BF16);
    R4D_DT(wh, RAD_F32); R4D_DT(we, RAD_F32);
    /* Both fc matrices bf16, or both E4M3 rows with f32 128-column group scales in each row's tail
     * (r4d_hc_fp8.h at K = n), per the stored dtype. */
    const bool f8 = fch->dtype == RAD_F8E4M3;
    if (f8) { R4D_DT(fce, RAD_F8E4M3); } else { R4D_DT(fch, RAD_BF16); R4D_DT(fce, RAD_BF16); }

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long HN = n * hc;
    /* `nh` and `ne` stay in LDS for the second phase, so the wide stream plus one row must fit
     * beside the staging slots and reduction planes in 64 KiB. */
    if ((HN + n) > kMtpLdsMaxN) return R4D_NO(RAD_E_SHAPE);

    long long erows = 0, xrows = 0;
    const long long erow = r4d_rows_pitch(e, n, &erows);
    const long long xrow = r4d_rows_pitch(x, HN, &xrows);
    if (erow < 0 || xrow < 0 || erows < rows || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(wh) < HN || r4d_numel(we) < n) return R4D_NO(RAD_E_SHAPE);
    /* A stored row's pitch in the stored dtype's elements. At E4M3 the declared shape ([n, n])
     * arrives, so the pitch comes from the layout rule, as in hc_read. */
    long long fld = n;
    if (f8) {
        if (!r4d_hc8::group_ok(n, r4d_hc8::kDownGroup)) return R4D_NO(RAD_E_SHAPE);
        if (fch->rank != 2 || fch->shape[0] != n || fch->shape[1] != n ||
            fce->rank != 2 || fce->shape[0] != n || fce->shape[1] != n)
            return R4D_NO(RAD_E_SHAPE);
        fld = r4d_hc8::row_bytes(n, r4d_hc8::kDownGroup);
    } else if (r4d_numel(fch) < n * n || r4d_numel(fce) < n * n) {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (!r4d_contig(wh) || !r4d_contig(we) || !r4d_contig(fch) || !r4d_contig(fce))
        return R4D_NO(RAD_E_STRIDE);

    /* `ngroup` == 1 is the flat norm: one rsqrt over the whole wide row instead of one per
     * sub-stream. The checkpoint does not determine which, so it is a parameter; the default is
     * grouped, as in every gated residual of this architecture. */
    const long long ngroup = r4d_geti_or(a, "ngroup", hc);
    if (ngroup != 1 && ngroup != hc) return R4D_NO(RAD_E_SHAPE);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    const unsigned blocks = (unsigned)((n + kMtpOutTB - 1) / kMtpOutTB);
    const size_t   lds    = (size_t)(HN + n) * sizeof(unsigned short);

    /* The row count picks the form, as for the gated residual: the per-row kernel is the floor at
     * one row but re-reads the weight per row. */
    const long R = rows * hc;
    const bool tileable = (n % kTKT) == 0 && (n % 8) == 0 && (hrow % 8) == 0
        && (((uintptr_t)h->data & 15u) == 0u) && (((uintptr_t)e->data & 15u) == 0u)
        && (((uintptr_t)fch->data & 15u) == 0u) && (((uintptr_t)fce->data & 15u) == 0u)
        && (((uintptr_t)wh->data & 15u) == 0u) && (((uintptr_t)we->data & 15u) == 0u)
        && (erow % 8) == 0;
    /* E4M3 fc rows always use the tiled kernel, even at one row (46 us, against 57 for a per-row
     * E4M3 dot): the per-row kernel's advantage is its transposed LDS layout, which codes cannot
     * use. A shape the tile cannot take is refused. */
    if (f8 && !tileable) return R4D_NO(RAD_E_SHAPE);
    /* qfn-on-ds lever MTE (mtp_dec bit 4): a draft pass's few tokens through the split-K prefill products, where the scratch
     * holds the partials (the band's scratch is sized at its ceiling, so a band below kMtpPrefillRows has none: today's form) */
    if (tileable && mte_on() && rows >= mte_min() && rows <= kMteMaxRows) {
        const long long sk = mte_sk(n);
        auto al = [](long long b) { return (b + 255) & ~255LL; };
        const long long need = al(R * 4) + al(rows * 4) + al((long long)sk * (rows + R) * n * 4);
        if (sk > 1 && a->scratch && a->scratch_bytes >= need) {
            float* rs = (float*)a->scratch;
            float* re = (float*)((unsigned char*)a->scratch + al(R * 4));
            float* pt = (float*)((unsigned char*)a->scratch + al(R * 4) + al(rows * 4));
            const unsigned sb = (unsigned)((R + rows + kWaves - 1) / kWaves);
            hipLaunchKernelGGL(mtp_prefill_scale_kernel, dim3(sb), dim3(kThreads), 0, (hipStream_t)stream,
                               (const unsigned short*)h->data, (const unsigned short*)e->data, rs, re,
                               (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, (long)hrow, (long)erow);
            const int ye = (int)((rows + 127) / 128), yh = (int)((R + 127) / 128);
            const long kc = (n / 64 + sk - 1) / sk;
            const dim3 gg((unsigned)((n + 127) / 128), (unsigned)(ye + yh), (unsigned)sk);
            if (f8)
                hipLaunchKernelGGL(mtp_prefill_gemm_sk_kernel<true>, gg, dim3(kThreads), 0, (hipStream_t)stream,
                                   (const unsigned short*)h->data, (long)hrow, (const unsigned short*)e->data, (long)erow,
                                   (const float*)wh->data, (const float*)we->data, rs, re, (const void*)fch->data,
                                   (const void*)fce->data, (long)fld, pt, (long)rows, (long)n, (int)hc, wadd, ye, kc);
            else
                hipLaunchKernelGGL(mtp_prefill_gemm_sk_kernel<false>, gg, dim3(kThreads), 0, (hipStream_t)stream,
                                   (const unsigned short*)h->data, (long)hrow, (const unsigned short*)e->data, (long)erow,
                                   (const float*)wh->data, (const float*)we->data, rs, re, (const void*)fch->data,
                                   (const void*)fce->data, (long)fld, pt, (long)rows, (long)n, (int)hc, wadd, ye, kc);
            hipLaunchKernelGGL(mtp_prefill_sk_reduce_kernel, dim3((unsigned)((R * n + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                               (hipStream_t)stream, (const float*)pt, (unsigned short*)x->data, (long)rows, (long)n, (int)hc,
                               (int)sk, (long)xrow);
            mte_note(rows, sk);
            return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
        }
    }
    /* The prefill form from kMtpPrefillRows tokens, on its scratch; it accepts every shape the
     * tile does. */
    if (rows >= kMtpPrefillRows && tileable) {
        if (!a->scratch || a->scratch_bytes < mtp_prefill_bytes(rows, n, hc))
            return R4D_NO(RAD_E_SCRATCH);
        auto al = [](long long b) { return (b + 255) & ~255LL; };
        float* rs = (float*)a->scratch;
        float* re = (float*)((unsigned char*)a->scratch + al(R * 4));
        float* et = (float*)((unsigned char*)a->scratch + al(R * 4) + al(rows * 4));
        const unsigned sb = (unsigned)((R + rows + kWaves - 1) / kWaves);
        hipLaunchKernelGGL(mtp_prefill_scale_kernel, dim3(sb), dim3(kThreads), 0,
                           (hipStream_t)stream,
                           (const unsigned short*)h->data, (const unsigned short*)e->data, rs, re,
                           (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, (long)hrow,
                           (long)erow);
        const dim3 ge((unsigned)((n + 127) / 128), (unsigned)((rows + 127) / 128));
        const dim3 gh((unsigned)((n + 127) / 128), (unsigned)((R + 127) / 128));
#define MTP_PF(F8_, EP_, G_, SRC_, SROW_, GAIN_, RSC_, FC_)                                      \
        hipLaunchKernelGGL((mtp_prefill_gemm_kernel<F8_, EP_>), G_, dim3(kThreads), 0,           \
                           (hipStream_t)stream, (const unsigned short*)SRC_, (long)SROW_,       \
                           (const float*)GAIN_, RSC_, (const void*)FC_, (long)fld, et,           \
                           (unsigned short*)x->data, (long)rows, (long)n, (int)hc, wadd,         \
                           (long)xrow)
        if (f8) {
            MTP_PF(true,  true,  ge, e->data, erow, we->data, re, fce->data);
            MTP_PF(true,  false, gh, h->data, hrow, wh->data, rs, fch->data);
        } else {
            MTP_PF(false, true,  ge, e->data, erow, we->data, re, fce->data);
            MTP_PF(false, false, gh, h->data, hrow, wh->data, rs, fch->data);
        }
#undef MTP_PF
        return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
    }
    if ((f8 || rows >= kMtpTileMinRows) && tileable) {
        const int rt = (R > 64) ? 128 : (R > 32) ? 64 : 32;
        const int nt = rt >= 128 ? kMtpTNTWide : kMtpTNTNarrow;
        const dim3 gm((unsigned)((n + nt - 1) / nt), (unsigned)((R + rt - 1) / rt));
#define MTP_TILE_CASE(RT_, NT_, F8_)                                                             \
        emit_rc = R4D_EMIT(stream, (mtp_enter_tiled_kernel<RT_, NT_, F8_>), gm, dim3(kThreads), 0, \
                           (const unsigned short*)h->data,                                       \
                           (const unsigned short*)e->data, (const float*)wh->data,               \
                           (const float*)we->data, (const void*)fch->data,                       \
                           (const void*)fce->data, (long)fld, (unsigned short*)x->data,          \
                           (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, wadd,         \
                           (long)hrow, (long)erow, (long)xrow)
        switch (rt) {
            case 32:  if (f8) MTP_TILE_CASE(32, kMtpTNTNarrow, true);
                      else    MTP_TILE_CASE(32, kMtpTNTNarrow, false);  break;
            case 64:  if (f8) MTP_TILE_CASE(64, kMtpTNTNarrow, true);
                      else    MTP_TILE_CASE(64, kMtpTNTNarrow, false);  break;
            default:  if (f8) MTP_TILE_CASE(128, kMtpTNTWide, true);
                      else    MTP_TILE_CASE(128, kMtpTNTWide, false);   break;
        }
#undef MTP_TILE_CASE
        if (emit_rc != RAD_OK) return emit_rc;
        return (int)hipGetLastError();
    }

    emit_rc = R4D_EMIT(stream, mtp_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), lds,
                       (const unsigned short*)h->data,
                       (const unsigned short*)e->data, (const float*)wh->data,
                       (const float*)we->data, (const unsigned short*)fch->data,
                       (const unsigned short*)fce->data, (unsigned short*)x->data,
                       (long)rows, (long)n, (int)hc, ngroup == 1 ? 1 : 0, eps, wadd,
                       (long)hrow, (long)erow, (long)xrow);
    if (emit_rc != RAD_OK) return emit_rc;
    return (int)hipGetLastError();
}

/* The prefill form's scratch, for a band that reaches it. The form is chosen per call, so a band
 * reaching kMtpPrefillRows is sized at its ceiling `M`. */
extern "C" int64_t r4d_rad_mtp_enter_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    return M >= kMtpPrefillRows ? mtp_prefill_bytes(M, n, hc) : 0;
}
/* `d` between the two kernels, with the per-stream norm scales beside it. Sized from the band's `M`,
 * not the operand: the arena is sized once per band and the launch checks the same number. */
extern "C" int64_t r4d_rad_hc_read_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || lr <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    /* `d` [M, lowrank] bf16, the per-stream norm scales [M, kHcMax] f32, and `u` [M, hc*n] bf16
     * (20 KiB per row here; it gives the up matvec its own grid). At a band reaching the PF2 rule
     * `u` also holds the weight planes (hc_u_rows).
     *
     * Plus the split-K partials: every row count below a few thousand splits, so this is not
     * bounded by kTileMinRows; hc_part_bytes walks the band. */
    const long long HN   = hc * n;
    /* The split must come from the same number here and at the call site. Only the call site knows
     * whether there are inject weights, so both derive `kc` from `lr` and the buffer is sized for
     * the widest ncol; mismatched derivations overrun the partial buffer. */
    const long long base = M * ((long long)lr * 2 + (long long)kHcMax * 4) + hc_u_rows(M, lr, hc) * HN * 2;
    const long long tot  = base + hc_part_bytes(M, lr, HN);
    /* fn4 BI (bi_dec): form G's partials for every 8-row group of the band */
    if (r4d_geti_or(a, "bi_dec", 0) != 0) {
        /* 8-row groups, or 16-row ones (hc_readv bit 6, G16): the larger of the two */
        const long long gp = base + ((M + 15) / 16) * ((lr + kHcGTile - 1) / kHcGTile + 1) * hc * 16 * kHcGTile * 4;
        return gp > tot ? gp : tot;
    }
    return tot;
}

/* fn4 SP-hc: hc_codes -- hc_read's codes stage alone over rows a caller already holds (x [M][n] bf16): the plain
 * codes (E4M3, or int8 when q is I8) and their scales, and with rq / rqs the rotated E4M3 codes, by the same kernels
 * hc_read's finisher runs (hc_quant_rows_launch), so codes of the same x are the same bytes. Operands: x, q, qs, rq?,
 * rqs?; params n, group (128). A sequence-parallel residual reads its shard and gathers x; every rank then codes all
 * rows from the gathered x. */
enum { HCC_X = 0, HCC_Q, HCC_S, HCC_RQ, HCC_RS };
extern "C" int r4d_rad_hc_codes(const RadArgs* a, RadStream s) {
    const RadTensor* x   = r4d_opt(a, HCC_X);
    const RadTensor* q   = r4d_opt(a, HCC_Q);
    const RadTensor* qs  = r4d_opt(a, HCC_S);
    const RadTensor* rq  = r4d_opt(a, HCC_RQ);
    const RadTensor* rqs = r4d_opt(a, HCC_RS);
    if (!x || !q || !qs) return R4D_NO(RAD_E_INVAL);
    R4D_DT(x, RAD_BF16);
    if (q->dtype != RAD_I8 && q->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    R4D_DT(qs, RAD_F32);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (rq) { R4D_DT(rq, RAD_F8E4M3); R4D_DT(rqs, RAD_F32); }
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || n % kUpTB || r4d_geti_or(a, "group", 0) != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, qrows = 0, srows = 0, rqrows = 0, rsrows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &rows);
    const long long qrow = r4d_rows_pitch(q, n, &qrows);
    const long long srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
    if (xrow < 0 || qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        rqrow = r4d_rows_pitch(rq, n, &rqrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &rsrows);
        if (rqrow < 0 || rsrow < 0 || rqrows < rows || rsrows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    if (rows <= 0) return RAD_OK;
    hc_quant_rows_launch(q->dtype == RAD_I8, (const unsigned short*)x->data, (unsigned char*)q->data,
                         (float*)qs->data, rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,
                         (long)rows, (long)n, (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, s,
                         r4d_geti_or(a, "chain", 0) != 0 && hc_pfc(rows));   /* lever PFC */
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_hc_read(const RadArgs* a, RadStream s) {
    int emit_rc = RAD_OK;
    const RadTensor* h    = r4d_opt(a, HCR_H);
    const RadTensor* w    = r4d_opt(a, HCR_W);
    const RadTensor* down = r4d_opt(a, HCR_DOWN);
    const RadTensor* up   = r4d_opt(a, HCR_UP);
    const RadTensor* injw = r4d_opt(a, HCR_INJW);
    const RadTensor* x    = r4d_opt(a, HCR_X);
    const RadTensor* inj  = r4d_opt(a, HCR_INJ);
    const RadTensor* q    = r4d_opt(a, HCR_Q);
    const RadTensor* qs   = r4d_opt(a, HCR_S);
    const RadTensor* rq   = r4d_opt(a, HCR_RQ);
    const RadTensor* rqs  = r4d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(w, RAD_F32);
    /* The mixing matrices are both bf16 or both E4M3 rows (r4d_hc_fp8.h), per the stored dtype
     * written by this row's layout hook. */
    const bool f8 = down->dtype == RAD_F8E4M3;
    if (f8) { R4D_DT(up, RAD_F8E4M3); } else { R4D_DT(down, RAD_BF16); R4D_DT(up, RAD_BF16); }
    R4D_DT(x, RAD_BF16);
    /* An inject weight without an `inj` output (or vice versa) is inconsistent and refused. */
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (injw) { R4D_DT(injw, RAD_BF16); R4D_DT(inj, RAD_BF16); }
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    /* The codes' dtype is the format: E4M3 for an fp8 trunk, int8 for an int8 one (gemm_i8a8_*),
     * on the same scale grid (r4d_q8.h). The rotated codes stay E4M3, as the routed experts'
     * operand. */
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q) R4D_DT(qs, RAD_F32);
    const bool i8 = q && q->dtype == RAD_I8;
    /* The rotated codes are produced by the plain codes' finisher, so they require them. */
    if ((rq != nullptr) != (rqs != nullptr) || (rq && !q)) return R4D_NO(RAD_E_INVAL);
    if (rq) { R4D_DT(rq, RAD_F8E4M3); R4D_DT(rqs, RAD_F32); }

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long HN = n * hc;
    if (HN > kHcLdsMaxHN) return R4D_NO(RAD_E_SHAPE);
    /* A workgroup owns 128 channels and their scale group, so n must be whole groups. */
    if (n % kUpTB) return R4D_NO(RAD_E_SHAPE);
    /* qfn-on-ds PF probe HCF (Qwen loop round 28, QUEUE Q56's upper bound; hc_readv bit 14 = 16384, in process): a decode
     * read (bi_dec) of more than 16 rows reads only its FIRST 16 -- the rows past them keep the x / codes / gains of an earlier
     * step: WRONG BYTES, timing only. A step's time with every decode read at its 16-row cost is the most any rows-cheap form
     * of the read (W_down / W_up read once a step for every 16-row group) can take off: today the read runs 3.5 / 5.4 / 9.6 ms a
     * c8 / c16 / c32 trunk pass (prof5) against a ~1 ms weight floor. Prefill reads (no bi_dec) are untouched. */
    if ((hc_readv() & 16384) && rows > 16 && r4d_geti_or(a, "bi_dec", 0) != 0) rows = 16;

    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (lr <= 0) return R4D_NO(RAD_E_SHAPE);
    /* Row pitch in elements of the stored dtype: HN or lr for bf16, the stored row's bytes for
     * E4M3, whose dot needs K a multiple of its 256-element step and whose up rows split into four
     * sixteen-code quarters of at most kUpMaxQ loads. */
    long long dld = HN, uld = lr;
    if (f8) {
        const long long gd = r4d_hc8::down_group(HN), gu = r4d_hc8::up_group(lr);
        if (!r4d_hc8::group_ok(HN, gd) || !r4d_hc8::group_ok(lr, gu) || HN % kHc8Step ||
            gu / 16 > kUpMaxQ)
            return R4D_NO(RAD_E_SHAPE);
        /* A weight's RadTensor carries the declared shape with the stored dtype (as for the fp8
         * lm_head), so the row pitch is derived by the layout hook's rule; the engine's layout-tag
         * check guarantees the plane matches. */
        if (down->rank != 2 || down->shape[0] != lr || down->shape[1] != HN ||
            up->rank != 2 || up->shape[0] != HN || up->shape[1] != lr)
            return R4D_NO(RAD_E_SHAPE);
        dld = r4d_hc8::row_bytes(HN, gd);
        uld = r4d_hc8::row_bytes(lr, gu);
    } else if (r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr) {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (r4d_numel(w) < HN) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up)) return R4D_NO(RAD_E_STRIDE);
    if (injw && (!r4d_contig(injw) || r4d_numel(injw) < hc * HN)) return R4D_NO(RAD_E_STRIDE);

    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    long long irow = hc;
    if (inj) {
        irow = r4d_rows_pitch(inj, hc, &irows);
        if (irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    }

    long long qrow = 0, srow = 0;
    if (q) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        /* A lane stores its four codes as one dword. */
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_STRIDE);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* Check what this launch touches, not the scratch hook's total: the hook walks the band, which
     * is too slow per launch. `d`, the scales and `u` sit at offsets fixed by the band's M; the
     * split-K partials are checked in the tiled branch, where the split is known. */
    const long long Mband = r4d_geti_or(a, "M", 0);
    if (Mband <= 0) return R4D_NO(RAD_E_SHAPE);
    /* `d`, the scales and `u` are sized from the band; a wider step would overrun them. */
    if (rows > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long ubytes = hc_u_rows(Mband, lr, hc) * HN * 2;
    const long long fixed  = Mband * (lr * 2 + (long long)kHcMax * 4) + ubytes;
    if (!a->scratch || a->scratch_bytes < fixed) return R4D_NO(RAD_E_SCRATCH);
    unsigned short* dbuf  = (unsigned short*)a->scratch;
    float*          scale = (float*)((unsigned char*)a->scratch + Mband * lr * 2);
    unsigned short* ubuf  = (unsigned short*)((unsigned char*)a->scratch
                                              + Mband * (lr * 2 + kHcMax * 4));

    /* The column tile is chosen to fill the grid: 64 of 320 columns per workgroup would be five
     * workgroups on 64 CUs. Narrowing costs one extra pass over `h` per workgroup (20 KiB against
     * up to 1.3 MiB of weight). It only narrows; rows past kDecMinRows take the tiled path, so
     * `rows` here is a one-to-seven-row speculative window. */
    /* fn4 BI (hc_bi): 1 = rows up to kHcBiRows through one family (above); 2 = the reference-keeping form -- rows up to
     * kHcBiRows through the per-row kernels the 1..7-row reads take today (bf16 mixing; E4M3's decode forms G / S are
     * not covered and keep today's), so a decode row's bytes are today's alone bytes at every height. */
    const int  bim = hc_bi();
    const bool bi  = bim == 1 && rows <= kHcBiRows;
    const bool bi2 = bim == 2 && !f8 && rows <= kHcBiRows;
    const bool can_tile = (n % kTKT) == 0 && (HN % 8) == 0 && (lr % 8) == 0 && (hrow % 8) == 0
                          && (((uintptr_t)h->data & 15u) == 0u)
                          && (((uintptr_t)down->data & 15u) == 0u)
                          && (((uintptr_t)up->data & 15u) == 0u);
    /* The row count picks the form. The per-row kernels read both mixing matrices once per row:
     * four rows is hidden by an issue-bound kernel, but 32 (eight sequences at depth 3) is 210 MB
     * per connection. So from kDecMinRows the products run tiled, 128 rows when there are enough
     * (prefill), else 32 or 64 with a K-split down product. Below kDecMinRows the per-row kernels
     * win. */
    bool fused = false;
    /* Decode forms G (one to eight rows) and S (9..16) at Flash-Next's shape with the inject gains:
     * kernel A' as (tile, stream) blocks, its partials after `fixed` and its tile counters behind the
     * fused form's, then kernel B3. From 17 rows the tiled path (chained) measured faster (x8 +2.9 %
     * against two 16-row groups of form S). */
    /* fn4 BI (bi_dec 1, the hc_bi 5 twin: a step's decode rows, every height in one launch): form G's kernel A' in
     * 8-row groups on grid.y, then kernel B3 in 16-row groups on grid.y -- each row's bytes are the ones its own
     * sequence's alone read (four rows, form G at RG 4, B3 at RG 4) gives, as hc_bi 3's reads of <= 8 rows a launch
     * (A': a row's norm, dots and finisher touch only that row; B3: its d row is one WMMA column). No form S, no
     * tiled form: a shape form G does not take is refused, never read in another form. */
    const bool bidec = r4d_geti_or(a, "bi_dec", 0) != 0;
    /* fn4 BI (bi_dec without the inject gains: the final read, 13.11.2026): today's alone read of a sequence's 1 + n_spec
     * rows is the per-row kernels (kernel A one block a (column tile, row), a wave a column, hc8_dot_down's fmaf order;
     * the up-mix a thread's quarter a (W_up row, row)) -- no sum crosses rows, and the column tiling (`ta`) and the
     * up-mix's row group only place them -- so every height reads through them, never tiled: one launch for all the
     * step's decode rows, each row's bytes its alone read's. */
    const bool bidec_r = bidec && !(injw && inj);
    constexpr long hcg_max = 16;
    const long hcg_nt = (lr + kHcGTile - 1) / kHcGTile;
    unsigned int* hcg_ctr = nullptr;
    float* hcg_part = nullptr;
    /* Form S: one block a (tile, stream) holds every row. */
    const bool hcs = !bidec && rows > 8 && rows <= 16 && (hrow % 8) == 0
                     && (((uintptr_t)h->data & 15u) == 0u) && (((uintptr_t)w->data & 15u) == 0u);
    /* fn4 hc_readv bit 6 under bi_dec: past 8 rows the 16-row form G (G16, N built in registers), its rows 16-byte aligned */
    const bool g16 = bidec && rows > 8 && (hc_readv() & 64) != 0 && (hrow % 8) == 0 && (((uintptr_t)h->data & 15u) == 0u);
    const long hcg_rg = hcs || g16 ? 16 : rows <= 8 ? rows : 8;     /* rows a group of kernel A' */
    const long hcg_gy = (rows + hcg_rg - 1) / hcg_rg;
    if (!bi && f8 && hc == 4 && n == kHcGN && lr % kHcGTile == 0 && lr <= 2L * kThreads
        && (hcg_nt + 1) * hcg_gy <= (long)kHcGTilesMax
        && rows >= 1 && (rows <= hcg_max || bidec) && injw && inj && g_hc_decode_form == 0
        && a->scratch_bytes >= fixed + hcg_gy * (hcg_nt + 1) * hc * hcg_rg * kHcGTile * 4) {
        unsigned int* mc = hc_mix_ctr(s);
        if (mc) {
            hcg_ctr  = mc + kMaxMixCtr + 3;
            hcg_part = (float*)((unsigned char*)a->scratch + fixed);
        }
    }
    const bool hcg = hcg_ctr != nullptr;
    const bool hcg_ch = hcg && r4d_geti_or(a, "chain", 0) != 0;
    /* Kernel B3 for forms G and S at lr 320, a single row group (bi_dec: 16-row groups); else the chained up-mix. */
    const bool hcw = hcg && lr == 320 && (rows <= 16 || bidec) && (rows <= 8 || hcs || bidec) && (n % 128) == 0
                     && (hrow % 2) == 0 && (xrow % 2) == 0;
    if (bidec && !bidec_r && !hcw) return R4D_NO(RAD_E_SHAPE);
    const bool tiled  = can_tile && ((rows >= kDecMinRows && !bi2) || bi) && !hcg && !bidec_r;
    /* fn4 hc_readv bit 3 (W1b): the norm scales the preceding hc_write stored in `ss` (hc_ss_operand, the rule the
     * write applied), on the unchained tiled forms; there they replace this read's pass and `scale` points at them. */
    const bool chained_tiles = r4d_geti_or(a, "chain", 0) != 0 && rows <= 64;   /* chain_arg's rule below */
    const RadTensor* ssin = tiled && !chained_tiles && !bi ? hc_ss_operand(r4d_opt(a, HCR_SS), (long)rows) : nullptr;
    if (ssin) scale = (float*)ssin->data;
    if (tiled) {
        /* The chained forms of the tiled kernels (r4d_chain.h) at decode heights, where the row
         * resolved with `chain`. */
        const R4dChainArg chain_arg(r4d_geti_or(a, "chain", 0) != 0 && rows <= 64);
        const int  rt   = bi ? 32 : hc_down_rt(rows);
        /* The inject gains, if any, are hc more columns of the same GEMM. */
        const bool fold = injw != nullptr && inj != nullptr;
        const long ncol = fold ? lr + hc : lr;
        const long nrt  = (rows + rt - 1) / rt;
        const bool wdown = rt == kWideRT && g_hc_prefill_form != 1;
        /* fn4 SP-hc on the exact wire (12.11.2026): `kc_rows`, the height whose K split this read takes -- a rank's quarter
         * of a pipelined piece reads with the whole piece's split (the same row tile above 64 rows, the same PF2 form from
         * kPf2MinRows), so every row's down product sums in today's order: byte-identical to the piece read whole. */
        const long long kcr = r4d_geti_or(a, "kc_rows", 0);
        const long nrt_k = kcr > rows ? (long)((kcr + rt - 1) / rt) : nrt;
        const long kc   = hc_down_kchunk(lr, HN, bi ? 1 : nrt_k);   /* fn4 BI: the one-tile split at every row count */
        const int  ks   = (int)((HN + kc - 1) / kc);
        /* fn4 hc_readv bit 0 at the decode tiles: the pipelined down product and, from 33 rows,
         * the 32-row tile for it and the up-mix; kc stays the one `rt` gives, so the split-K and
         * its reduce are unchanged. Unchained, E4M3, w 16-byte aligned. */
        const bool vdec = !bi && (hc_readv() & 1) && f8 && rt <= 64 && !g_r4d_chain_arg
                          && (((uintptr_t)w->data & 15u) == 0u) && (lr % kTKT) == 0;
        /* fn4 hc_upmix bit 3: from 33 rows the up-mix at the 64-row tile, pipelined, instead. */
        const bool um64 = vdec && rt == 64 && (hc_upmix() & 8) != 0;
        const int  rt_k = vdec ? 32 : rt;
        const int  rt_u = um64 ? 64 : rt_k;
        if (ks > 1 && a->scratch_bytes < fixed + (long long)ks * rows * ncol * 4)
            return R4D_NO(RAD_E_SCRATCH);
        float*     part = (ks > 1) ? (float*)((unsigned char*)a->scratch + fixed) : nullptr;

        /* PF2 (hc_pf2_launch) at the 128-row tile, same bytes: used from kPf2MinRows rows when
         * the shape fits (hc 4, n a multiple of 256, at most kPf2MaxNT column n-tiles), else the
         * wide form. Its planes live in `u`, sized by the scratch hook at every band the rule
         * reaches, so the room check can only refuse a pin below kPf2MinRows. A pin also refuses
         * an unsupported shape, so a test cannot pass on a form it did not ask for. */
        const long ntt       = (ncol + 15) / 16;
        const bool pf2_shape = rt == kWideRT && hc == 4 && (n % kThreads) == 0
                               && ntt <= (long)kPf2MaxNT;
        const bool pf2       = g_hc_prefill_form == 3
                               || (g_hc_prefill_form == 0 && rows >= kPf2MinRows && pf2_shape)
                               /* fn4 hc_pinpf2: a pinned part below kPf2MinRows, where the band's `u` holds the planes */
                               || (g_hc_prefill_form == 0 && pf2_shape && kcr > rows && hc_pinpf2() > 0
                                   && ubytes >= pf2_plane_bytes(HN, lr, ntt, f8));
        if (pf2) {
            if (!pf2_shape) return R4D_NO(RAD_E_SHAPE);
            if (ubytes < pf2_plane_bytes(HN, lr, ntt, f8)) return R4D_NO(RAD_E_SCRATCH);
            fc_add(kFcPf2, (long)rows, bidec);
            const int prc = hc_pf2_launch(
                f8, i8, (const unsigned short*)h->data, (const float*)w->data, down->data,
                (long)dld, up->data, (long)uld, fold ? (const unsigned short*)injw->data : nullptr,
                dbuf, scale, (unsigned char*)ubuf, part, (unsigned short*)x->data,
                fold ? (unsigned short*)inj->data : nullptr,
                q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,
                rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,
                (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow, (long)irow, (long)xrow,
                (long)qrow, (long)srow, (long)rqrow, (long)rsrow, kc, ks, eps, wadd, ssin != nullptr, s,
                (hc_readv() & 128) != 0 && kcr > rows,
                r4d_geti_or(a, "chain", 0) != 0 && hc_pfc(rows));   /* lever PFC */
            return prc == RAD_OK ? RAD_OK : R4D_NO(prc);
        }
        fc_add(kFcTiled, (long)rows, bidec);

        /* The per-s norm scales: one workgroup per (row, s). fn4 F1n (off by default): one wave per
         * (row, s) through hc_pf2_prep_kernel's scale blocks alone -- a grid of exactly nnb blocks,
         * so no block reaches its plane loop -- where its 16-byte loads fit (n a multiple of 256,
         * rows 8-aligned) and nothing is chained. Through r4d_emit, so r4d_record_dispatches sees it. */
        if (ssin) {
            /* the scales are already in `ss` */
        } else if (!bi && hc_norm_wave((long)rows) && !g_r4d_chain_arg && (n % kThreads) == 0 && (hrow % 8) == 0
            && (((uintptr_t)h->data & 15u) == 0u)) {
            const long nnb = ((long)rows * hc + kWaves - 1) / kWaves;
            (void)R4D_EMIT(s, &hc_pf2_prep_kernel, dim3((unsigned)nnb), dim3(kThreads), 0,
                           (const unsigned short*)h->data, scale, (long)rows, (long)n, (int)hc,
                           (long)hrow, eps, nnb, (const void*)nullptr, 0L, false,
                           (const unsigned short*)nullptr, (const unsigned char*)nullptr, 0L,
                           (uint4*)nullptr, (unsigned short*)nullptr, (long)lr, ncol, 0L);
        } else
        hipLaunchKernelGGL((g_r4d_chain_arg ? &r4dchain_hc_norm_scale : &hc_norm_scale_kernel),
                           dim3((unsigned)hc, (unsigned)rows), dim3(kThreads), 0, (hipStream_t)s,
                           (const unsigned short*)h->data, scale,
                           (long)rows, (long)n, (long)hrow, eps);
        if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

        /* fn4 F1a: the reduce folded into the down product's launch (off by default). */
        unsigned int* dctr = nullptr;
        const int fd_form = hc_fuse_down();
        /* the v2 tail's 16-byte loads need 4-column rows and a 16-byte-aligned partial plane */
        const bool fd_v2 = fd_form == 2 && (ncol % 4) == 0 && part && (((uintptr_t)part & 15u) == 0u);
        if (ks > 1 && !wdown && !vdec && !bi && (fd_form == 1 || fd_v2)
            && ((ncol + kTNT - 1) / kTNT) * nrt <= (long)kMaxDownCtr)
            dctr = hc_down_ctr(s);
        if (vdec) {
            const dim3 gd((unsigned)((ncol + kTNT - 1) / kTNT), (unsigned)((rows + 31) / 32),
                          (unsigned)((HN + kc - 1) / kc));
            (void)R4D_EMIT(s, &hc_down_tiled_pipe_kernel<32>, gd, dim3(kThreads), 0,
                           (const unsigned short*)h->data, (const float*)w->data, down->data,
                           (long)dld, (const float*)scale,
                           fold ? (const unsigned short*)injw->data : nullptr, dbuf,
                           fold ? (unsigned short*)inj->data : nullptr, part, (long)rows, (long)n,
                           (int)hc, (long)lr, ncol, (long)hrow, (long)irow, kc, wadd);
        } else if (wdown)
            hc_down_wide_launch(f8, (const unsigned short*)h->data, (const float*)w->data,
                                down->data, (long)dld, scale,
                                fold ? (const unsigned short*)injw->data : nullptr,
                                dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                                (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                                (long)irow, kc, wadd, s);
        else if (dctr)
            hc_down_tiled_fr_launch(rt, f8, (const unsigned short*)h->data, (const float*)w->data,
                                    down->data, (long)dld, scale,
                                    fold ? (const unsigned short*)injw->data : nullptr,
                                    dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                                    (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                                    (long)irow, kc, wadd, dctr, 1.0f / (float)hc, fd_v2, s);
        else
            hc_down_tiled_launch(rt, f8, (const unsigned short*)h->data, (const float*)w->data,
                                 down->data, (long)dld, scale,
                                 fold ? (const unsigned short*)injw->data : nullptr,
                                 dbuf, fold ? (unsigned short*)inj->data : nullptr, part,
                                 (long)rows, (long)n, (int)hc, (long)lr, ncol, (long)hrow,
                                 (long)irow, kc, wadd, s);
        if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

        if (ks > 1 && !dctr) {
            const long tot = (long)rows * ncol;
            hipLaunchKernelGGL((g_r4d_chain_arg ? &r4dchain_hc_down_reduce : &hc_down_reduce_kernel),
                               dim3((unsigned)((tot + kThreads - 1) / kThreads)), dim3(kThreads),
                               0, (hipStream_t)s,
                               part, dbuf, fold ? (unsigned short*)inj->data : nullptr,
                               (long)rows, (long)lr, ncol, (long)irow, ks, 1.0f / (float)hc);
            if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
        }

        /* Up product and mix in one launch when the tile divides into (s, channel) pairs and
         * the finisher's counters fit: hc_up_mix_tiled_kernel at 32- and 64-row tiles,
         * hc_up_mix_wide_kernel at the prefill tile (registers instead of the 58 KiB of LDS staging
         * planes). */
        const int ipb = (hc > 0 && (kTNT % hc) == 0) ? kTNT / hc : 0;
        const long ntile = (long)(n / kUpTB) * ((rows + rt_u - 1) / rt_u);
        unsigned int* mctr = nullptr;
        const bool wide = rt == kWideRT && hc == 4 && g_hc_prefill_form != 1;
        if (g_hc_prefill_form == 2 && !wide) return R4D_NO(RAD_E_SHAPE);
        fused = wide || (rt_u <= 64 && ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0
                         && ntile <= (long)kMaxMixCtr);
        if (fused && !wide && q) { mctr = hc_mix_ctr(s); fused = (mctr != nullptr); }
        if (fused && wide)
            hc_up_mix_wide_launch(f8, i8, up->data, (long)uld, dbuf, (const unsigned short*)h->data,
                                  (const float*)w->data, scale, (unsigned short*)x->data,
                                  q ? (unsigned char*)q->data : nullptr,
                                  q ? (float*)qs->data : nullptr,
                                  rq ? (unsigned char*)rq->data : nullptr,
                                  rq ? (float*)rqs->data : nullptr,
                                  (long)rows, (long)n, (long)lr, (long)hrow, (long)xrow,
                                  (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, s);
        else if (fused)
            hc_up_mix_tiled_launch(rt_u, f8, i8, up->data, (long)uld, dbuf,
                                   (const unsigned short*)h->data, (const float*)w->data, scale,
                                   (unsigned short*)x->data,
                                   q ? (unsigned char*)q->data : nullptr,
                                   q ? (float*)qs->data : nullptr,
                                   rq ? (unsigned char*)rq->data : nullptr,
                                   rq ? (float*)rqs->data : nullptr, mctr,
                                   (long)rows, (long)n, (int)hc, (long)lr, (long)hrow,
                                   (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow,
                                   wadd, s, um64);
        else
            hc_up_tiled_launch(rt, f8, up->data, (long)uld, dbuf, ubuf,
                               (long)rows, (long)HN, (long)lr, s);
        if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    } else {
    long long ta = kDownTAMax;
    /* Target two workgroups per WGP, i.e. one per CU, since want_wg() returns WGPs (see its note).
     * A one-WGP target would accept 44 blocks at a depth-3 verify (four rows, ta = 32); the one-CU
     * target is worth ~1.3% of the step there. Below about 64 blocks the step degrades sharply.
     *
     * The ladder halves ta, landing on 44 / 84 / 164 blocks. At one row ta's floor of 4 (81 blocks,
     * 18.6 us) is a sharp optimum: ta 5 (65 blocks) is +50%, ta 3 (108) +76%, while ta 11-24 sit
     * within 1.7 us of each other. Performance is not smooth in block count, so leave ta at 4. */
    while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;

    /* The preloaded prologue at the shape it is instantiated for (hc 4, n 2560), and
     * there kernels A and B as one grid (hc_read_fused_kernel) when the row group is the whole
     * step, the up-mix fuses (q's counters or none) and the per-stream counters exist. */
    const bool pre = f8 && hc == 4 && n == 10LL * kThreads && g_hc_decode_form != 1;
    if (pre && !hcg) {
        const long rgf = hc_up_rg(rows, lr);
        const int       rpt = hc_up_rpt(true, (int)hc, n);
        const long ipf = (long)kUpRows * rpt / hc;
        const long lds = HN * 2 > rgf * lr * 4 ? HN * 2 : rgf * lr * 4;
        unsigned int* fctr = (rgf >= rows && rgf <= 7 && kUpTB % ipf == 0 && n % ipf == 0
                              && lds + kHcReadAStaticLds + 8 * kUpRows * 4 * 2 + 256 <= 65536)
                                 ? hc_mix_ctr(s) : nullptr;
        if (fctr) {
            fc_add(kFcFused, (long)rows, bidec);
            const unsigned gxa = (unsigned)((lr + ta - 1) / ta) + 1u;
            const unsigned na  = gxa * (unsigned)rows;
            const unsigned gxb = (unsigned)(n / ipf);
            const unsigned nbf_ = gxb;          /* one row group */
            /* The chained form (r4d_chain.h) where the row resolved with `chain`. */
            const bool ch = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows, kChainFamHcRead);
#define HC_FUSED_K(RG_, I8_, RPT_)                                                               \
            emit_rc = R4D_EMIT(s, (ch ? &r4dchain_hc_read_fused<RG_, I8_, RPT_, 4, 10>            \
                                      : &hc_read_fused_kernel<RG_, I8_, RPT_, 4, 10>),           \
                dim3(na + nbf_), dim3(kThreads), (unsigned)lds,                                  \
                (const unsigned short*)h->data, (const float*)w->data, (const void*)down->data,   \
                (long)dld, injw ? (const unsigned short*)injw->data : nullptr, dbuf,             \
                inj ? (unsigned short*)inj->data : nullptr, scale, (long)ta, (long)irow, eps, \
                (const void*)up->data, (long)uld, (unsigned short*)x->data,                  \
                q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,            \
                rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,        \
                q ? fctr : nullptr, (long)rows, (long)n, (int)hc, (long)lr,        \
                (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow, \
                (long)rsrow, wadd, fctr + kMaxMixCtr, na, gxa, gxb, nbf_)
#define HC_FUSED_R(RG_, I8_)                                                                     \
            do { if (rpt == 2) HC_FUSED_K(RG_, I8_, 2); else HC_FUSED_K(RG_, I8_, 1); } while (0)
#define HC_FUSED_CASE(RG_)                                                                       \
            do { if (i8) HC_FUSED_R(RG_, true); else HC_FUSED_R(RG_, false); } while (0)
            switch (rgf) {
                case 7:  HC_FUSED_CASE(7); break;
                case 6:  HC_FUSED_CASE(6); break;
                case 5:  HC_FUSED_CASE(5); break;
                case 4:  HC_FUSED_CASE(4); break;
                case 3:  HC_FUSED_CASE(3); break;
                case 2:  HC_FUSED_CASE(2); break;
                default: HC_FUSED_CASE(1); break;
            }
#undef HC_FUSED_CASE
#undef HC_FUSED_R
#undef HC_FUSED_K
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
            return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
        }
    }

#define HC_READ_A(KERNEL_)                                                                       \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)((lr + ta - 1) / ta) + 1u, (unsigned)rows),              \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                             \
             (const unsigned short*)h->data, (const float*)w->data, (const void*)down->data,       \
             (long)dld, injw ? (const unsigned short*)injw->data : nullptr, dbuf,                 \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,     \
             (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd)
    /* qfn-on-ds lever SSB (Qwen loop round 35; hc_readv bit 17 with bits 3 + 8): the bi_dec read's kernel A' takes the norm
     * scales its hc_write handed (`ss`, fn4 W1b: hc_write_scale_wave = thread 8L + e's ten squares in chunk order, the k-th
     * wave_sum over threads 32k .. 32k + 31, k ascending, then rsqrt(ss / n + eps) -- G16 / G16p's norm loop term for term), so
     * G16pp's / HCX's PRE bodies read them and no block runs the norm pass, and no hc_g_scale launch either; B3 reads the same
     * `scale`. From 32 rows (the G16p / HCX heights; G16 below keeps its pass). The same bytes by construction. */
    const RadTensor* const ssb_in = (bidec && !bidec_r && hcg && g16 && rows >= 32 && (hc_readv() & 131072) != 0
                                     && (hc_readv() & 256) != 0 && (hcg_nt % 2) == 0)
                                        ? hc_ss_operand(r4d_opt(a, HCR_SS), (long)rows) : nullptr;
    /* lever HRF (round 44): the served HXS read (A' with the write's scales, NTS 4, XLB 3; B3X with B3E + B3D) as ONE launch at the
     * B3X emission below; A''s leaf records it instead of launching. Only where both served forms would run, unchained-bench forms off. */
    const int  hrf_min = hc_rf();
    const bool hrf_go = hrf_min > 0 && rows >= hrf_min && ssb_in != nullptr && hcw && hc_b3x() && rows >= hc_b3x_min()
                        && (n % kUpTB) == 0 && hc_b3x_e() && hc_b3x_d() && !(hc_occ() & 24)
                        && !(hc_b3x_p() > 0 && rows >= hc_b3x_p() && rows > 16) && g_hc_ab.load(std::memory_order_relaxed) == 0
                        && g_hc_tl.load(std::memory_order_relaxed) == 0
                        && (g_hc_pf2_stages.load(std::memory_order_relaxed) & 10) == 10 && hcg_gy <= (long)kHcHrfGroups;
    bool hrf_defer = false;
    if (ssb_in) {
        scale = (float*)ssb_in->data;
        static const bool said = [] {
            std::fprintf(stderr, "radiance: libr4d: lever SSB (hc_readv bit 17): the bi_dec read's kernel A' takes the norm scales its "
                                 "hc_write handed (`ss`, bit 3) from 32 rows -- no norm pass in A', no scale launch (the same bits)\n");
            return true;
        }();
        (void)said;
    }
    if (hcg && hcs) {
#define HC_S_K(MT_)                                                                              \
        emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_s_down<MT_> : &hc_read_s_down_kernel<MT_>), \
                           dim3((unsigned)((hcg_nt + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), 0, \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const unsigned char*)down->data, (long)dld,                          \
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,  \
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd, \
                           (int)hcg_nt, (long)rows)
        fc_add(kFcS, (long)rows, bidec);
        HC_S_K(1);
#undef HC_S_K
    } else if (bidec && !bidec_r && !(g_hc_pf2_stages.load(std::memory_order_relaxed) & 2)) {
        /* fn4 test hook (r4d_hc_pf2_stages, timing only): under bi_dec, mask bit 1 off skips kernel A' (G / G16 / G16p) */
    } else if (hcg && g16 && (hc_readv() & 256) != 0 && hc_x() > 0 && (hcg_nt % hc_x()) == 0 && rows >= 32
               && rows >= hc_x_min()) {
        /* qfn-on-ds lever HCX: kernel A' with NTS tiles a block (RADIANCE_FN4_HC_X), where bit 8 would take G16p; the same bytes */
        fc_add(kFcG16x, (long)rows, bidec);
        const int nts = hc_x();
        const dim3 gx((unsigned)((hcg_nt / nts + 1) * hc), (unsigned)hcg_gy);
        /* with bit 9 (from RADIANCE_FN4_HC_PRE_MIN rows): the norm scales once a (stream, group) first (G16pp's), the blocks read them */
        const bool xpre = ((hc_readv() & 512) != 0 && rows >= hc_pre_min()) || ssb_in != nullptr;
        if (xpre && !ssb_in)
            emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_g_scale : &hc_g_scale_kernel), dim3((unsigned)hc, (unsigned)hcg_gy),
                               dim3(kThreads), 0, (const unsigned short*)h->data, scale, (long)hrow, eps, (long)rows);
#define HC_X_K(NTS_, PRE_, NPX_, LB_)                                                            \
        emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g16x_down<16, NTS_, PRE_, NPX_, LB_>     \
                               : (!PRE_ && g_hc_tl.load(std::memory_order_relaxed)) ? &hc_read_g16x_down_tl_kernel<16, NTS_, NPX_> \
                               : &hc_read_g16x_down_kernel<16, NTS_, PRE_, NPX_, LB_>), \
                           gx, dim3(kThreads), 0,                                                \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const unsigned char*)down->data, (long)dld,                          \
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,  \
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd, \
                           (int)hcg_nt, (long)rows)
        if (emit_rc == RAD_OK) {
            const bool xnp = hc_x_np();
            const int xlb = (xpre && nts == 4) ? hc_x_lb() : 0;   /* lever XLB (bits 1 / 2) */
            if (xlb == 1) HC_X_K(4, true, false, 1);
            else if (xlb == 2) HC_X_K(4, true, false, 2);
            else if (xlb == 3) {
                /* round 39 (QUEUE Q70, bench only, unchained): the served form's timeline copy (r4d_hc_tl) or ablation copies (r4d_hc_ab) */
                const int ab = g_hc_ab.load(std::memory_order_relaxed) & 3;
                const bool tl = g_hc_tl.load(std::memory_order_relaxed) != 0;
                const bool occ8 = (hc_occ() & 8) != 0;   /* lever HCO2 (round 40, QUEUE Q73): the 8-waves-a-SIMD instances */
                if (!hcg_ch && (tl || ab)) {
                    auto* const fn = tl ? (occ8 ? &hc_read_g16x_down_tlpo_kernel<16, 4, 7> : &hc_read_g16x_down_tlp_kernel<16, 4, 3>)
                                   : ab == 1 ? &hc_read_g16x_down_ab_kernel<16, 4, 3, 1>
                                   : ab == 2 ? &hc_read_g16x_down_ab_kernel<16, 4, 3, 2>
                                             : &hc_read_g16x_down_ab_kernel<16, 4, 3, 3>;
                    emit_rc = R4D_EMIT(s, fn, gx, dim3(kThreads), tl ? (uint32_t)g_hc_tl_lds.load(std::memory_order_relaxed) : 0u,
                                       (const unsigned short*)h->data, (const float*)w->data,
                                       (const unsigned char*)down->data, (long)dld,
                                       (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                                       scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                                       (int)hcg_nt, (long)rows);
                } else if (occ8) {
                    emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g16x_down_o<16, 4, 7> : &hc_read_g16x_down_o_kernel<16, 4, 7>),
                                       gx, dim3(kThreads), 0,
                                       (const unsigned short*)h->data, (const float*)w->data,
                                       (const unsigned char*)down->data, (long)dld,
                                       (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                                       scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                                       (int)hcg_nt, (long)rows);
                } else if (hrf_go) hrf_defer = true;   /* lever HRF: A' runs inside hc_read_hrf, launched at B3X's place */
                else HC_X_K(4, true, false, 3);
            }
            else if (xpre) { if (nts == 4) HC_X_K(4, true, false, 0); else if (nts == 5) HC_X_K(5, true, false, 0); else HC_X_K(10, true, false, 0); }
            else if (xnp)  { if (nts == 4) HC_X_K(4, false, true, 0); else if (nts == 5) HC_X_K(5, false, true, 0); else HC_X_K(10, false, true, 0); }
            else           { if (nts == 4) HC_X_K(4, false, false, 0); else if (nts == 5) HC_X_K(5, false, false, 0); else HC_X_K(10, false, false, 0); }
        }
#undef HC_X_K
    } else if (hcg && g16 && (hc_readv() & 1024) != 0 && (hcg_nt % 4) == 0 && !hcg_ch && rows >= 32) {
        /* fn4 hc_readv bit 10: G16 with FOUR tiles a block (the inject tile alone), unchained */
        fc_add(kFcG16q, (long)rows, bidec);
        emit_rc = R4D_EMIT(s, &hc_read_g16q_down_kernel<16>,
                           dim3((unsigned)((hcg_nt / 4 + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), 0,
                           (const unsigned short*)h->data, (const float*)w->data,
                           (const unsigned char*)down->data, (long)dld,
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                           (int)hcg_nt, (long)rows);
    } else if (hcg && g16 && (((hc_readv() & 768) == 768 && (hcg_nt % 2) == 0 && rows >= hc_pre_min()) || ssb_in)) {
        /* fn4 hc_readv bit 9 (with 8): the norm scales once a (stream, group), then G16p reading them; chained under `chain`
         * (qfn-on-ds round 34: the twins r4dchain_hc_g_scale / r4dchain_hc_read_g16pp_down; before, !chain kept it off in BEST) */
        fc_add(kFcG16pp, (long)rows, bidec);
        if (!ssb_in)   /* lever SSB: the write's scales are already in `scale` */
            emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_g_scale : &hc_g_scale_kernel), dim3((unsigned)hc, (unsigned)hcg_gy), dim3(kThreads), 0,
                               (const unsigned short*)h->data, scale, (long)hrow, eps, (long)rows);
        if (emit_rc == RAD_OK)
            emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g16pp_down<16> : &hc_read_g16pp_down_kernel<16>),
                               dim3((unsigned)((hcg_nt / 2 + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), 0,
                               (const unsigned short*)h->data, (const float*)w->data,
                               (const unsigned char*)down->data, (long)dld,
                               (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                               scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                               (int)hcg_nt, (long)rows);
    } else if (hcg && g16 && (hc_readv() & 256) != 0 && (hcg_nt % 2) == 0 && rows >= hc_p_floor()) {
        /* fn4 hc_readv bit 8: G16 with two tiles a block (and the inject tile alone), from 32 rows (x19 / x21 one card:
         * 16 rows +4 % slower, 32 -6 %, 64 -7 %); lever PLF (bit 18): from 17 rows (hc_p_floor) */
        fc_add(kFcG16p, (long)rows, bidec);
        if (rows < 32) {   /* said once a process: a card run reads that bit 18 reached a 17-31-row read */
            static std::atomic<int> said{0};
            if (!said.exchange(1))
                std::fprintf(stderr, "radiance: libr4d: lever PLF (hc_readv bit 18): the bi_dec read's kernel A' as G16p (two W_down tiles a "
                                     "block) at %ld rows -- two 16-row groups in one round of blocks (the same bytes as G16)\n", (long)rows);
        }
        emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g16p_down<16>
                               : g_hc_tl.load(std::memory_order_relaxed)
                                   ? ((hc_occ() & 4) ? &hc_read_g16p_down_tl_np_kernel<16>
                                      : (hc_occ() & 1) ? &hc_read_g16p_down_tl_o_kernel<16> : &hc_read_g16p_down_tl_kernel<16>)
                               : (hc_occ() & 4) ? ((hc_occ() & 1) ? &hc_read_g16p_down_onp_kernel<16>
                                                                  : &hc_read_g16p_down_np_kernel<16>)
                               : (hc_occ() & 1) ? &hc_read_g16p_down_o_kernel<16>
                               : &hc_read_g16p_down_kernel<16>),
                           dim3((unsigned)((hcg_nt / 2 + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), 0,
                           (const unsigned short*)h->data, (const float*)w->data,
                           (const unsigned char*)down->data, (long)dld,
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                           (int)hcg_nt, (long)rows);
    } else if (hcg && g16) {
        fc_add(kFcG16, (long)rows, bidec);
        emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g16_down<16>
                               : g_hc_tl.load(std::memory_order_relaxed)
                                   ? ((hc_occ() & 4) ? &hc_read_g16_down_tl_np_kernel<16> : &hc_read_g16_down_tl_kernel<16>)
                               : (hc_occ() & 4) ? &hc_read_g16_down_np_kernel<16>
                               : &hc_read_g16_down_kernel<16>),
                           dim3((unsigned)((hcg_nt + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), 0,
                           (const unsigned short*)h->data, (const float*)w->data,
                           (const unsigned char*)down->data, (long)dld,
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd,
                           (int)hcg_nt, (long)rows);
    } else if (hcg) {
#define HC_G_K(RG_)                                                                              \
        emit_rc = R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_g_down<RG_> : &hc_read_g_down_kernel<RG_>), \
                           dim3((unsigned)((hcg_nt + 1) * hc), (unsigned)hcg_gy), dim3(kThreads), \
                           (unsigned)(RG_ * kHcGN * sizeof(unsigned short)),                     \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const unsigned char*)down->data, (long)dld,                          \
                           (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data,  \
                           scale, hcg_part, hcg_ctr, (long)lr, (long)hrow, (long)irow, eps, wadd, \
                           (int)hcg_nt, (long)rows)
        fc_add(kFcG, (long)rows, bidec);
        switch (hcg_rg) {
            case 8:  HC_G_K(8); break;
            case 7:  HC_G_K(7); break;
            case 6:  HC_G_K(6); break;
            case 5:  HC_G_K(5); break;
            case 4:  HC_G_K(4); break;
            case 3:  HC_G_K(3); break;
            case 2:  HC_G_K(2); break;
            default: HC_G_K(1); break;
        }
#undef HC_G_K
    } else if (g_hc_decode_form == 1) {
        fc_add(bidec_r ? kFcRowA : kFcA2, (long)rows, bidec);
        emit_rc = f8 ? HC_READ_A(hc_read_a_2grid_kernel<true>) : HC_READ_A(hc_read_a_2grid_kernel<false>);
    } else if (pre) {
        fc_add(bidec_r ? kFcRowA : kFcApre, (long)rows, bidec);
        emit_rc = HC_READ_A((hc_read_a_kernel<true, 4, 10>));
    } else {
        fc_add(bidec_r ? kFcRowA : kFcA, (long)rows, bidec);
        emit_rc = f8 ? HC_READ_A(hc_read_a_kernel<true>) : HC_READ_A(hc_read_a_kernel<false>);
    }
#undef HC_READ_A
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    /* Up product and mix in one launch whenever hc divides a workgroup's 64 rows and the
     * finisher's counters fit (always, at this model's hc 4). */
    const long long ipb   = (hc > 0 && (kUpRows % hc) == 0) ? kUpRows / hc : 0;
    const long long slots = ((rows + hc_up_rg(rows, lr) - 1) / hc_up_rg(rows, lr)) * (n / kUpTB);
    unsigned int* mctr = nullptr;
    fused = ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0 && slots <= (long long)kMaxMixCtr;
    if (fused && q) {
        mctr = hc_mix_ctr(s);
        fused = (mctr != nullptr);
    }
    if (bidec && !bidec_r && (!fused || (n / kUpTB) * ((rows + 15) / 16) > (long long)kMaxMixCtr)) return R4D_NO(RAD_E_SHAPE);
    if (bidec_r && !fused) return R4D_NO(RAD_E_SHAPE);
    if (hrf_defer) {
        /* lever HRF (round 44): A' (HXS, PRE, XLB 3) and B3X (B3E + B3D) in one grid: tickets [0, na) A' in group order, then B3X; a
         * B3X block waits for its group's gxa A' blocks; counters behind the tile counters (kHcHrfCtr) */
        unsigned int* const qctr = q ? mctr : nullptr;
        unsigned int* const hrf = hcg_ctr + kHcGTilesMax;
        const unsigned gxa = (unsigned)((hcg_nt / 4 + 1) * hc), gxb = (unsigned)(n / kUpTB);
        const unsigned na = gxa * (unsigned)hcg_gy, nb = gxb * (unsigned)((rows + 15) / 16);
        fc_add(kFcB3X, (long)rows, bidec);
#define HC_HRF_K(I8_)                                                                            \
        R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_read_hrf<I8_> : &hc_read_hrf_kernel<I8_>), dim3(na + nb), dim3(kThreads), kHrfLds, \
                 (const unsigned short*)h->data, (const float*)w->data, (const unsigned char*)down->data, (long)dld,        \
                 (const unsigned short*)injw->data, dbuf, (unsigned short*)inj->data, scale, hcg_part, hcg_ctr, (long)lr,  \
                 (long)hrow, (long)irow, eps, wadd, (int)hcg_nt, (long)rows, (const unsigned char*)up->data, (long)uld,     \
                 (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,          \
                 rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr, qctr, (long)n, (long)xrow,     \
                 (long)qrow, (long)srow, (long)rqrow, (long)rsrow, hrf, na, gxa, gxb, gxa, na + nb)
        emit_rc = i8 ? HC_HRF_K(true) : HC_HRF_K(false);
#undef HC_HRF_K
        static std::atomic<int> said{0};
        if (said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever HRF: first fused HXS read at %ld rows (%u A' + %u B3X blocks, %s)\n", (long)rows,
                         na, nb, hcg_ch ? "chained" : "plain");
    } else
    if (hcw && bidec && !(g_hc_pf2_stages.load(std::memory_order_relaxed) & 8)) {
        /* fn4 test hook (timing only): under bi_dec, mask bit 3 off skips kernel B3 */
    } else if (hcw && bidec && hc_b3x() && rows >= hc_b3x_min() && (n % kUpTB) == 0) {
        /* qfn-on-ds lever B3X (hc_readv bit 16): kernel B3 with a whole 128-channel quantiser group a block; the same bytes */
        unsigned int* const qctr = q ? mctr : nullptr;
        fc_add(kFcB3X, (long)rows, bidec);
#define HC_UPWX_K(I8_, E_)                                                                       \
        R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_up_wx<16, I8_, E_>                                     \
                     : (!E_ && g_hc_tl.load(std::memory_order_relaxed)) ? &hc_up_wx_tl_kernel<16, I8_> \
                     : &hc_up_wx_kernel<16, I8_, E_>),                                              \
                 dim3((unsigned)(n / kUpTB), (unsigned)((rows + 15) / 16)), dim3(kThreads), 0,    \
                 (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,          \
                 (const unsigned short*)h->data, (const float*)w->data,                          \
                 (const float*)scale, (unsigned short*)x->data,                                   \
                 q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                 rq ? (unsigned char*)rq->data : nullptr,                                         \
                 rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,           \
                 (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                 (long)rsrow, wadd)
        const int b3ab = (g_hc_ab.load(std::memory_order_relaxed) >> 2) & 3;   /* round 39 (QUEUE Q70, bench only) */
        const int b3p = hc_b3x_p();
        if (b3p > 0 && rows >= b3p && rows > 16) {
            /* qfn-on-ds lever B3P (round 39, QUEUE Q71): a pair of 16-row groups a block; the same bytes */
#define HC_UPWXP_K(I8_)                                                                          \
            R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_up_wxp<16, I8_> : &hc_up_wxp_kernel<16, I8_>),            \
                     dim3((unsigned)(n / kUpTB), (unsigned)((rows + 31) / 32)), dim3(kThreads), 0,    \
                     (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,          \
                     (const unsigned short*)h->data, (const float*)w->data,                          \
                     (const float*)scale, (unsigned short*)x->data,                                   \
                     q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                     rq ? (unsigned char*)rq->data : nullptr,                                         \
                     rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,           \
                     (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                     (long)rsrow, wadd)
            emit_rc = i8 ? HC_UPWXP_K(true) : HC_UPWXP_K(false);
#undef HC_UPWXP_K
        } else
        if (hc_b3x_e() && i8 && !hcg_ch && (b3ab || g_hc_tl.load(std::memory_order_relaxed))) {
            /* round 39: the served B3X (E) form's timeline copy (r4d_hc_tl) or ablation copies (r4d_hc_ab), int8 codes, unchained */
            auto* const fn = g_hc_tl.load(std::memory_order_relaxed)
                               ? ((hc_occ() & 16) ? (hc_b3x_d() ? &hc_up_wx_tleod_kernel<16, true> : &hc_up_wx_tleo_kernel<16, true>)   /* HCO2 (+ B3D) */
                                  : hc_b3x_d() ? &hc_up_wx_tled_kernel<16, true> : &hc_up_wx_tle_kernel<16, true>)   /* B3D */
                           : b3ab == 1 ? &hc_up_wx_ab_kernel<16, true, 2>
                           : b3ab == 2 ? &hc_up_wx_ab_kernel<16, true, 4>
                                       : &hc_up_wx_ab_kernel<16, true, 6>;
            const uint32_t tlds = g_hc_tl.load(std::memory_order_relaxed) ? (uint32_t)g_hc_tl_lds.load(std::memory_order_relaxed) : 0u;
            emit_rc = R4D_EMIT(s, fn, dim3((unsigned)(n / kUpTB), (unsigned)((rows + 15) / 16)), dim3(kThreads), tlds,
                               (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,
                               (const unsigned short*)h->data, (const float*)w->data,
                               (const float*)scale, (unsigned short*)x->data,
                               q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,
                               rq ? (unsigned char*)rq->data : nullptr,
                               rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,
                               (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,
                               (long)rsrow, wadd);
        } else
        if (hc_b3x_e() && hc_b3x_d() && !(hc_occ() & 16)) {
            /* lever B3D (round 40, QUEUE Q74): the served B3X (B3E's form) with d's LDS rows padded; the same bytes */
#define HC_UPWXD_K(I8_)                                                                          \
            R4D_EMIT(s, (hcg_ch ? &r4dchain_hc_up_wx_d<16, I8_> : &hc_up_wx_d_kernel<16, I8_>),            \
                     dim3((unsigned)(n / kUpTB), (unsigned)((rows + 15) / 16)), dim3(kThreads), 0,    \
                     (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,          \
                     (const unsigned short*)h->data, (const float*)w->data,                          \
                     (const float*)scale, (unsigned short*)x->data,                                   \
                     q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                     rq ? (unsigned char*)rq->data : nullptr,                                         \
                     rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,           \
                     (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                     (long)rsrow, wadd)
            emit_rc = i8 ? HC_UPWXD_K(true) : HC_UPWXD_K(false);
#undef HC_UPWXD_K
        } else
        if (hc_b3x_e() && (hc_occ() & 16)) {
            /* lever HCO2 (round 40, QUEUE Q73): the served B3X (B3E's form) at 8 waves a SIMD; the same bytes */
#define HC_UPWXO_K(I8_)                                                                          \
            R4D_EMIT(s, (hc_b3x_d() ? (hcg_ch ? &r4dchain_hc_up_wx_od<16, I8_> : &hc_up_wx_od_kernel<16, I8_>)   /* + B3D (Q77) */ \
                         : (hcg_ch ? &r4dchain_hc_up_wx_o<16, I8_> : &hc_up_wx_o_kernel<16, I8_>)),            \
                     dim3((unsigned)(n / kUpTB), (unsigned)((rows + 15) / 16)), dim3(kThreads), 0,    \
                     (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,          \
                     (const unsigned short*)h->data, (const float*)w->data,                          \
                     (const float*)scale, (unsigned short*)x->data,                                   \
                     q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                     rq ? (unsigned char*)rq->data : nullptr,                                         \
                     rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,           \
                     (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                     (long)rsrow, wadd)
            emit_rc = i8 ? HC_UPWXO_K(true) : HC_UPWXO_K(false);
#undef HC_UPWXO_K
        } else
        if (hc_b3x_e()) emit_rc = i8 ? HC_UPWX_K(true, true) : HC_UPWX_K(false, true);   /* lever B3E */
        else            emit_rc = i8 ? HC_UPWX_K(true, false) : HC_UPWX_K(false, false);
#undef HC_UPWX_K
    } else if (hcw && bidec && rows > 16 && !hcg_ch && b3r_gpb(rows) > 1) {
        /* qfn-on-ds lever B3R (hc_readv bits 11-12): B3 with GPB 16-row groups a block, W_up loaded once a block */
        const int  gpb = b3r_gpb(rows);
        const long gy  = (rows + 15) / 16;
        unsigned int* const qctr = q ? mctr : nullptr;
        fc_add(kFcB3R, (long)rows, bidec);
#define HC_UPW_GB(I8_)                                                                           \
        R4D_EMIT(s, &hc_up_w_gb_kernel<I8_>, dim3((unsigned)(n / kHcBCh), (unsigned)((gy + gpb - 1) / gpb)), \
                 dim3(kThreads), 0,                                                               \
                 (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf,          \
                 (const unsigned short*)h->data, (const float*)w->data,                          \
                 (const float*)scale, (unsigned short*)x->data,                                   \
                 q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,           \
                 rq ? (unsigned char*)rq->data : nullptr,                                         \
                 rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr,           \
                 (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,                     \
                 (long)rsrow, wadd, gpb)
        emit_rc = i8 ? HC_UPW_GB(true) : HC_UPW_GB(false);
#undef HC_UPW_GB
    } else if (hcw) {
        unsigned int* const qctr = q ? mctr : nullptr;
        /* lever B3D below 32 rows (round 40, QUEUE Q75): the bi_dec read's B3 with padded d rows under the same switch as B3X's */
        const bool b3d_lo = bidec && hc_b3x_d();
#define HC_UPW_K(RG_, I8_)                                                                       \
        emit_rc = R4D_EMIT(s, (hcg_ch ? (b3d_lo ? &r4dchain_hc_up_w_d<RG_, I8_> : &r4dchain_hc_up_w<RG_, I8_>) \
                               : (RG_ == 16 && g_hc_tl.load(std::memory_order_relaxed)) ? &hc_up_w_tl_kernel<16, I8_> \
                               : (RG_ == 16 && (hc_occ() & 2)) ? &hc_up_w_o_kernel<16, I8_>     \
                               : b3d_lo ? &hc_up_w_d_kernel<RG_, I8_>                           \
                               : &hc_up_w_kernel<RG_, I8_>),                                     \
                           dim3((unsigned)(n / kHcBCh), (unsigned)((rows + RG_ - 1) / RG_)),    \
                           dim3(kThreads), 0,                                                     \
                           (const unsigned char*)up->data, (long)uld, (const unsigned short*)dbuf, \
                           (const unsigned short*)h->data, (const float*)w->data,                \
                           (const float*)scale, (unsigned short*)x->data,                         \
                           q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr, \
                           rq ? (unsigned char*)rq->data : nullptr,                               \
                           rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n, (long)lr, \
                           (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow,           \
                           (long)rsrow, wadd)
#define HC_UPW_R(RG_) do { if (i8) HC_UPW_K(RG_, true); else HC_UPW_K(RG_, false); } while (0)
        switch (rows > 16 ? 16 : rows) {   /* bi_dec past 16 rows: 16-row groups on grid.y */
            case 16: HC_UPW_R(16); break; case 15: HC_UPW_R(15); break; case 14: HC_UPW_R(14); break;
            case 13: HC_UPW_R(13); break; case 12: HC_UPW_R(12); break; case 11: HC_UPW_R(11); break;
            case 10: HC_UPW_R(10); break; case 9: HC_UPW_R(9); break;   case 8: HC_UPW_R(8); break;
            case 7: HC_UPW_R(7); break;   case 6: HC_UPW_R(6); break;   case 5: HC_UPW_R(5); break;
            case 4: HC_UPW_R(4); break;   case 3: HC_UPW_R(3); break;   case 2: HC_UPW_R(2); break;
            default: HC_UPW_R(1); break;
        }
#undef HC_UPW_R
#undef HC_UPW_K
    } else if (fused)
        emit_rc = hc_up_mix_launch(up, (long)uld, f8, i8, dbuf, (const unsigned short*)h->data,
                                   (const float*)w->data,
                                   scale, (unsigned short*)x->data,
                                   q ? (unsigned char*)q->data : nullptr,
                                   q ? (float*)qs->data : nullptr,
                                   rq ? (unsigned char*)rq->data : nullptr,
                                   rq ? (float*)rqs->data : nullptr, mctr, rows, n, (int)hc, lr,
                                   hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s, hcg_ch);
    else
        emit_rc = hc_up_launch(up, (long)uld, f8, dbuf, ubuf, rows, HN, lr, s);
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    }

    if (!fused) {
#define HC_MIX_EMIT(I8_)                                                                         \
        R4D_EMIT(s, hc_mix_kernel<I8_>,                                                          \
                 dim3((unsigned)(n / kUpTB), (unsigned)rows),                                    \
                 dim3(kThreads), 0,                                                              \
                 (const unsigned short*)h->data, (const float*)w->data, ubuf, scale,             \
                 (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,                \
                 q ? (float*)qs->data : nullptr,                                                 \
                 rq ? (unsigned char*)rq->data : nullptr,                                        \
                 rq ? (float*)rqs->data : nullptr,                                               \
                 (long)rows, (long)n, (int)hc, (long)hrow, (long)xrow,                           \
                 (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd)
        emit_rc = i8 ? HC_MIX_EMIT(true) : HC_MIX_EMIT(false);
#undef HC_MIX_EMIT
    }

    if (emit_rc != RAD_OK) return emit_rc;
    return (int)hipGetLastError();
}

extern "C" void r4d_hc_read_pin_prefill(int form) { g_hc_prefill_form = form; }
extern "C" void r4d_hc_read_pin_decode(int form) { g_hc_decode_form = form; }
extern "C" void r4d_hc_read_fuse_down(int on) { g_hc_fuse_down.store(on < 0 ? 0 : on, std::memory_order_relaxed); }
extern "C" void r4d_hc_read_norm_wave(int on) { g_hc_norm_wave.store(on < 0 ? 0 : on, std::memory_order_relaxed); }
extern "C" void r4d_hc_write_vec(int on) { g_hc_write_vec.store(on < 0 ? 0 : on, std::memory_order_relaxed); }
/* r4d_selftest's setter. Qwen loop round 36 (FINDINGS DEV answer, slot h2): it kept bits 0-12 only (v & 8191, round 1's range), so
 * every bench arm that set bit 13+ through it ran with the bit off -- slot h2's lever SSB cells (bit 17) all read 'ss not read'.
 * Now the switch's own range (0..524287 since lever PLF, round 100); the engine's path (r4d_fn4_switch_fn / RADIANCE_FN4_HC_READV) always had it. */
extern "C" void r4d_hc_readv(int v) { g_hc_readv.store(v < 0 ? 0 : (v & 524287), std::memory_order_relaxed); }
/* Test hook (r4d_selftest, fn4): frees this device's mix-counter slots. hc_mix_ctr keeps four
 * streams a device and never frees a slot, so a test that makes a stream a case runs out after four
 * and every later case takes the unfused up product (and no decode form G / S) -- the stock and the
 * fn4 forms alike, so their bytes still compare but the forms meant to be compared do not run. Only
 * between cases, with the device idle. */
extern "C" void r4d_hc_mix_ctr_release() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return;
    std::lock_guard<std::mutex> lk(g_hc_mix_m[dev]);
    (void)hipDeviceSynchronize();
    for (int i = 0; i < 4; ++i) {
        unsigned int* p = g_hc_mix_slot[dev][i].ctr.load(std::memory_order_relaxed);
        g_hc_mix_slot[dev][i].key.store(nullptr, std::memory_order_relaxed);
        g_hc_mix_slot[dev][i].ctr.store(nullptr, std::memory_order_relaxed);
        if (p) (void)hipFree(p);
    }
}
extern "C" void r4d_hc_read_pinpf2(int on) { g_hc_pinpf2.store(on > 0 ? 1 : 0, std::memory_order_relaxed); }
extern "C" void r4d_hc_upmix(int v) { g_hc_upmix.store((v < 0 || v > 15 || (v & 7) > 5) ? 0 : v, std::memory_order_relaxed); }
extern "C" void r4d_hc_pf2_stages(int m) { g_hc_pf2_stages.store(m <= 0 ? 31 : (m & 31), std::memory_order_relaxed); }
/* Qwen loop round 88 lever HPR (test hooks, r4d_selftest --hcplane): r4d_hc_plane_set(N) slots (0 off, 1..4), as fn4 hc_plane;
 * r4d_hc_plane_untaped(1): this process records no tape (the selftest has no rad_tape_capturing), so the lever may engage;
 * r4d_hc_plane_reset(poison): every slot's tag dropped (poison 0), or (poison 1, the NEGATIVE CONTROL) every kept slot's bytes
 * overwritten with 0x3c while its tag stays -- a hit must then read the poison; r4d_hc_plane_stats(out[4]): hits, decodes,
 * reads a tape kept on `u`, slot allocations refused. Device idle only (reset / poison synchronise the device). */
extern "C" void r4d_hc_plane_set(int n) { g_hc_plane.store(n < 0 ? 0 : (n > 4 ? 4 : n), std::memory_order_relaxed); }
extern "C" void r4d_hc_plane_untaped(int on) { g_hpr_untaped.store(on ? 1 : 0, std::memory_order_relaxed); }
extern "C" void r4d_hc_plane_reset(int poison) {
    std::lock_guard<std::mutex> lk(g_hpr_mu);
    int cur = -1;
    (void)hipGetDevice(&cur);
    for (int i = 0; i < g_hpr_nsets; ++i) {
        HprSet& st = g_hpr_sets[i];
        if (!st.base) continue;
        if (poison) {
            (void)hipSetDevice(st.dev);
            (void)hipDeviceSynchronize();
            for (int k = 0; k < st.nslots; ++k)
                if (st.valid[k]) (void)hipMemset(st.base + (long long)k * st.slot_bytes, 0x3c, (size_t)st.slot_bytes);
            (void)hipDeviceSynchronize();
        } else {
            for (int k = 0; k < 4; ++k) { st.valid[k] = false; st.used[k] = 0; }
        }
    }
    if (cur >= 0) (void)hipSetDevice(cur);
}
extern "C" void r4d_hc_plane_stats(long long* out) {
    if (!out) return;
    out[0] = g_hpr_hits.load(std::memory_order_relaxed);
    out[1] = g_hpr_decodes.load(std::memory_order_relaxed);
    out[2] = g_hpr_capture.load(std::memory_order_relaxed);
    out[3] = g_hpr_nomem.load(std::memory_order_relaxed);
}
/* qfn-on-ds Q17 (bench only): the per-block phase timeline (g_hc_tlp's note). r4d_hc_tl(1) on, r4d_hc_tl_reset() zeroes the
 * records before a launch, r4d_hc_tl_read(out, region, max) copies min(max, 2048) records of 8 words of a region (0 A', 1 B3)
 * after it; a block that did not run reads 0. */
static unsigned long long* g_hc_tl_buf = nullptr;   /* the bench's device buffer (r4d_hc_tl) */
constexpr size_t kHcTlBytes = (size_t)2 * kHcTlMax * kHcTlW * sizeof(unsigned long long);
/* qfn-on-ds lever HCO (bench / test hook): the occupancy instances' mask, as RADIANCE_FN4_HC_OCC */
extern "C" void r4d_hc_occ(int m) { g_hc_occ.store(m < 0 ? 0 : (m & 31), std::memory_order_relaxed); }
/* qfn-on-ds lever HCX (bench / test hook): kernel A' with NTS tiles a block on (4, 5, 10) without hc_readv bit 15, or off (else) */
extern "C" void r4d_hc_x(int m) { g_hc_x_bench.store(hc_x_ok(m), std::memory_order_relaxed); }
/* qfn-on-ds lever XLB (bench / test hook): HCX's PRE form at NTS 4, mask 0..3 (bit 1 LDS-only tile barriers, bit 2 the own-tile scale
 * fold), -1 = the env */
extern "C" void r4d_hc_x_lb(int m) { g_hc_x_lb_bench.store(m < 0 ? -1 : (m & 3), std::memory_order_relaxed); }
/* qfn-on-ds lever B3E (bench / test hook): B3X's batched pass-epilogue operands on (1) / off (0), -1 = the env */
extern "C" void r4d_hc_b3x_e(int on) { g_hc_b3x_e_bench.store(on < 0 ? -1 : (on > 0 ? 1 : 0), std::memory_order_relaxed); }
/* qfn-on-ds lever B3D (bench / test hook): B3X's padded d rows on (1) / off (0), -1 = the env */
extern "C" void r4d_hc_b3x_d(int on) { g_hc_b3x_d_bench.store(on < 0 ? -1 : (on > 0 ? 1 : 0), std::memory_order_relaxed); }
/* qfn-on-ds round 39 (QUEUE Q70, bench hook): the served HXS + LE read's ablation copies (g_hc_ab's note); 0 = none */
extern "C" void r4d_hc_ab(int m) { g_hc_ab.store(m < 0 ? 0 : (m & 15), std::memory_order_relaxed); }
/* qfn-on-ds round 39 (QUEUE Q70, bench hook): dynamic LDS bytes on the served form's TL launches (0..38,000) */
extern "C" void r4d_hc_tl_lds(int b) { g_hc_tl_lds.store(b < 0 ? 0 : (b > 38000 ? 38000 : b), std::memory_order_relaxed); }
/* qfn-on-ds lever B3P (bench / test hook): B3X's pair form from N rows (0 off), -1 = the env */
extern "C" void r4d_hc_b3x_p(int nrows) { g_hc_b3x_p_bench.store(nrows < 0 ? -1 : (nrows > 0 && nrows < 32 ? 32 : nrows), std::memory_order_relaxed); }
/* qfn-on-ds lever HRF (bench / test hook, round 44): the fused HXS read from N rows (0 off), -1 = the env */
extern "C" void r4d_hc_rf(int nrows) { g_hc_rf_bench.store(nrows < 0 ? -1 : (nrows > 0 && nrows < 32 ? 32 : nrows), std::memory_order_relaxed); }
/* qfn-on-ds lever B3X (bench / test hook): kernel B3 as hc_up_wx on (1) without hc_readv bit 16, or off (0) */
extern "C" void r4d_hc_b3x(int on) { g_hc_b3x_bench.store(on > 0 ? 1 : 0, std::memory_order_relaxed); }
extern "C" void r4d_hc_tl(int on) {
    if (on && !g_hc_tl_buf) {
        void* p = nullptr;
        if (hipMalloc(&p, kHcTlBytes) != hipSuccess) return;
        if (hipMemset(p, 0, kHcTlBytes) != hipSuccess || hipMemcpyToSymbol(HIP_SYMBOL(g_hc_tlp), &p, sizeof p) != hipSuccess) {
            (void)hipFree(p); return;
        }
        g_hc_tl_buf = (unsigned long long*)p;
    }
    g_hc_tl.store(on && g_hc_tl_buf ? 1 : 0, std::memory_order_relaxed);
}
extern "C" int r4d_hc_tl_reset() {
    if (!g_hc_tl_buf) return -1;
    return hipMemset(g_hc_tl_buf, 0, kHcTlBytes) == hipSuccess && hipDeviceSynchronize() == hipSuccess ? 0 : -1;
}
extern "C" int r4d_hc_tl_read(unsigned long long* out, int region, int max) {
    if (!g_hc_tl_buf || region < 0 || region > 1 || max <= 0) return -1;
    const int n = max < kHcTlMax ? max : kHcTlMax;
    return hipMemcpy(out, g_hc_tl_buf + (size_t)region * kHcTlMax * kHcTlW, (size_t)n * kHcTlW * sizeof(unsigned long long),
                     hipMemcpyDeviceToHost) == hipSuccess ? n : -1;
}
/* fn4 runtime switches (the core's runtime/fn4_switch.h calls this between steps, every rank thread
 * parked): hc_read's two forms, hc_write's eight-wide form, hc_read's faster forms (hc_readv) and the
 * all-reduce lane's thread count (ar_lanethreads, r4d_ar_entry.hip). 1 = applied, 0 = not a libr4d switch. */
extern "C" int r4d_ar_sdma_set(int on);   /* fn4 SDMA-AR (r4d_ar_entry.hip) */
extern "C" int r4d_rg_tail_set(int value);   /* qfn-on-ds lever RGT (r4d_moe.hip): the router's ranking per row tile */
extern "C" void r4d_gemm_fp8a8_pin_pp(int v);   /* qfn-on-ds lever F8P (r4d_gemm_fp8a8.hip): -1 the env, 0 off, 1 on */
extern "C" void r4d_gdn_epd(int on);   /* qfn-on-ds lever EPD (r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip): -1 the env */
/* qfn-on-ds: the Qwen line's libr4d switches, reached through libr4d's one rad_fn4_switch (r4d_ds41_ggml.hip), which takes
 * the ds41 line's names first and hands every other name here. */
extern "C" void r4d_fn4_fc_dump_if_on() { if (fc_on()) fc_dump(); }
/* qfn-on-ds lever KVX (Qwen loop round 54, Q105): r4d_kv_resolve.hip -- declared here, not in r4d.h (a header edit rebuilds every kernel) */
extern "C" int r4d_kv_fix_set(int on);
extern "C" int r4d_fn4_switch_fn(const char* name, int value) {
    if (!name) return 0;
    if (!std::strcmp(name, "chain_rows")) {   /* IDEAS lever CRW (r4d_chain.h): families chained up to kR4dChainWideRows */
        if (value < 0 || value > kChainRowsMax) return -1;
        r4d_chain_rows_mask().store(value, std::memory_order_relaxed);
        return 1;
    }
    if (!std::strcmp(name, "sched_form")) {   /* qwen-amd sched lane (r4d_pfc.h): bit 1 lever PFC; 2 PPW (the plugin), 4..64 the lane's, 128 the GEMM lane's FOLD-V (its libr4d) */
        if (value < 0 || value > kSchedFormMax) return -1;
        r4d_sched_form().store(value, std::memory_order_relaxed);
        return 1;
    }
    if (!std::strcmp(name, "hc_fusedown")) { g_hc_fuse_down.store(value < 0 ? 0 : (value > 2 ? 2 : value), std::memory_order_relaxed); return 1; }
    if (!std::strcmp(name, "hc_normwave")) { g_hc_norm_wave.store(value < 0 ? 0 : value, std::memory_order_relaxed); return 1; }
    if (!std::strcmp(name, "hc_writevec")) { g_hc_write_vec.store(value < 0 ? 0 : value, std::memory_order_relaxed); return 1; }
    if (!std::strcmp(name, "hc_readv")) {
        if (value < 0 || value > 524287) return -1;   /* bit 6: G16; 7: the PF2 column split; 8: G16 two tiles a block; 9: + scales once; 10: four tiles; 11-12: B3R; 13: HWC (hc_write chained); 14: PF probe HCF (timing only); 15: lever HCX; 16: lever B3X; 17: lever SSB (A' takes the write's scales); 18: lever PLF (bit 8's G16p from 17 rows) */
        g_hc_readv.store(value, std::memory_order_relaxed);
        return 1;
    }
    if (!std::strcmp(name, "hc_bi")) {   /* fn4 BI: hc_read's one family (1) / the per-row forms (2) up to kHcBiRows;
                                          * 3 = today's forms here (the architecture reads decode rows <= 8 at a time) */
        if (value < 0 || value > 5 || value == 4) return -1;   /* 5: hc_bi 3 + the bi_dec twin (architecture) */
        g_hc_bi.store(value, std::memory_order_relaxed);
        return 1;
    }
    if (!std::strcmp(name, "ar_lanethreads")) return r4d_ar_lane_threads_set(value);
    if (!std::strcmp(name, "ar_xpush")) return r4d_ar_xpush_set(value);   /* fn4 RSF */
    if (!std::strcmp(name, "ar_fence")) return r4d_ar_fence_set(value);   /* fn4 PFF (qwen/prefill) */
    if (!std::strcmp(name, "kvs_vic")) return r4d_kv_vic_set(value);   /* fn4 kvs_vic (qwen/KV-STREAM-EXACT.md) */
    if (!std::strcmp(name, "kvs_flat")) return r4d_kv_flat_set(value);   /* qfn-on-ds lever KVF (Qwen loop round 52, Q101) */
    if (!std::strcmp(name, "kvs_fix")) return r4d_kv_fix_set(value);   /* qfn-on-ds lever KVX (Qwen loop round 54, Q105) */
    if (!std::strcmp(name, "ar_sdma")) return r4d_ar_sdma_set(value);   /* fn4 SDMA-AR */
    if (!std::strcmp(name, "ar_laneblocks")) return r4d_ar_lane_blocks_set(value);
    if (!std::strcmp(name, "ar_lanethreads_s")) return r4d_ar_lane_threads_s_set(value);   /* qfn-on-ds lever LSK */
    if (!std::strcmp(name, "ar_laneblocks_s")) return r4d_ar_lane_blocks_s_set(value);     /* qfn-on-ds lever LSK */
    if (!std::strcmp(name, "rg_tail")) return r4d_rg_tail_set(value);   /* qfn-on-ds lever RGT (r4d_moe.hip) */
    if (!std::strcmp(name, "hc_x_lb")) {   /* qfn-on-ds lever XLB: HCX's PRE form at NTS 4, mask 0..3 */
        if (value < 0 || value > 3) return -1;
        r4d_hc_x_lb(value);
        return 1;
    }
    if (!std::strcmp(name, "hc_b3x_e")) {   /* qfn-on-ds lever B3E: B3X's batched pass-epilogue operands */
        if (value < 0 || value > 1) return -1;
        r4d_hc_b3x_e(value);
        return 1;
    }
    if (!std::strcmp(name, "hc_b3x_d")) {   /* qfn-on-ds lever B3D (round 40): B3X's d rows padded in LDS */
        if (value < 0 || value > 1) return -1;
        r4d_hc_b3x_d(value);
        static std::atomic<int> said{0};
        if (value == 1 && said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever B3D (hc_b3x_d 1): B3X's d rows in LDS padded by 8 bf16 (the same bytes)\n");
        return 1;
    }
    if (!std::strcmp(name, "gdn_epd")) {   /* qfn-on-ds lever EPD (round 41, r4d_gdn_recurrent_update_*.hip): the GDN update's epilogue after its loop;
                                            * 2 = + lever QKS (each token's normalised q / k staged once in LDS) */
        /* 3 = EPD + lever GRP (round 41, QUEUE Q80); 4 = lever QSC (round 47, QUEUE Q84); 8 = lever ZXL, 12 = QSC + ZXL (round 48,
         * QUEUE Q90: the prologue's 16-bit loads in whole registers, issued together); 5..7 / 9..11 have no instance: refused */
        if (value < 0 || value > 12 || (value > 4 && value != 8 && value != 12)) return -1;
        r4d_gdn_epd(value);
        static std::atomic<int> said{0};
        if (value >= 8 && said.exchange(value) != value)
            std::fprintf(stderr, "radiance: libr4d: lever ZXL (gdn_epd %d): the GDN decode update's prologue 16-bit loads in whole registers, "
                                 "issued together%s (the same bytes)\n", value, value == 12 ? " + lever QSC" : "");
        else if (value == 4 && said.exchange(value) != value)
            std::fprintf(stderr, "radiance: libr4d: lever QSC (gdn_epd 4): the GDN decode update's q / k l2 scales once a call, not in "
                                 "every token by every row (the same bytes)\n");
        else if (value >= 1 && said.exchange(value) != value)
            std::fprintf(stderr, "radiance: libr4d: lever EPD (gdn_epd %d): the GDN decode update's per-token norm / output / codes after its "
                                 "token loop%s (the same bytes)\n", value, value == 2 ? " + lever QKS (q / k normalised once a token)"
                                 : value == 3 ? " + lever GRP (the replay's factor blocks staged at once)" : "");
        return 1;
    }
    if (!std::strcmp(name, "mtp_dec")) {   /* qfn-on-ds lever MTE (round 45): bit 4 = mtp_enter's split-K form at a draft pass's tokens
                                            * (bits 1 / 2 are the architecture's, lever MTD); bit 8 = lever W2K (round 47,
                                            * r4d_gemm_w2a8_nt.hip): the draft head's w2a8 GEMM at sk 4 / nt 0 where DFlash2's pin
                                            * cannot divide K; bit 16 = lever W2N (round 49): with bit 8, the same split with
                                            * the non-temporal weight loads kept (nt 1) */
        if (value < 0 || value > 31) return -1;
        g_mtp_dec.store(value, std::memory_order_relaxed);
        static std::atomic<int> said{0}, said8{0};
        if ((value & 4) && said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever MTE (mtp_dec bit 4): mtp_enter at %ld..%ld tokens in the split-K prefill form "
                                 "(drafts only)\n", mte_min(), kMteMaxRows);
        if ((value & 8) && said8.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever W2K (mtp_dec bit 8): the w2a8 draft head at sk 4 / nt %d where K %% 1024 != 0 "
                                 "(drafts only%s)\n", (value & 16) ? 1 : 0, (value & 16) ? "; lever W2N, bit 16: the non-temporal loads kept" : "");
        return 1;
    }
    if (!std::strcmp(name, "hc_rf")) {   /* qfn-on-ds lever HRF (round 44): the HXS read's A' + B3X as one launch from N rows, 0 off */
        if (value < 0 || value > 4096) return -1;
        r4d_hc_rf(value);
        static std::atomic<int> said{0};
        if (value > 0 && said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever HRF (hc_rf %d): the HXS hc read's A' and B3X as one launch, a row group's up "
                                 "product after its own A' blocks (the same bytes)\n", value);
        return 1;
    }
    if (!std::strcmp(name, "hc_b3x_p")) {   /* qfn-on-ds lever B3P (round 39): B3X's group-pair form from N rows, 0 off */
        if (value < 0 || value > 4096) return -1;
        r4d_hc_b3x_p(value);
        return 1;
    }
    if (!std::strcmp(name, "f8_pp")) {   /* qfn-on-ds lever F8P (r4d_gemm_fp8a8.hip): 0 today's int8 narrow tile, 1 its twin */
        if (value < 0 || value > 1) return -1;
        r4d_gemm_fp8a8_pin_pp(value);
        return 1;
    }
    if (!std::strcmp(name, "hc_pinpf2")) {   /* fn4 SP-serial: pinned parts below kPf2MinRows through PF2 */
        if (value < 0 || value > 1) return -1;
        g_hc_pinpf2.store(value, std::memory_order_relaxed);
        return 1;
    }
    if (!std::strcmp(name, "hc_plane")) {   /* Qwen loop round 88 lever HPR: PF2's weight planes kept in N slots (0 = today) */
        if (value < 0 || value > 4) return -1;
        g_hc_plane.store(value, std::memory_order_relaxed);
        static std::atomic<int> said{0};
        if (value > 0 && said.exchange(1) == 0)
            std::fprintf(stderr, "radiance: libr4d: lever HPR (hc_plane %d): PF2 reads keep their weight planes in %d slots a "
                                 "(device, stream) outside a tape; a kept plane's decode is skipped (the same bytes)\n", value, value);
        return 1;
    }
    if (!std::strcmp(name, "hc_upmix")) {
        if (value < 0 || value > 15 || (value & 7) > 5) return -1;
        g_hc_upmix.store(value, std::memory_order_relaxed);
        return 1;
    }
    return 0;
}
