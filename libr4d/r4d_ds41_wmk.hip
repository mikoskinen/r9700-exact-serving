/* r4d_ds41_wmk.hip -- lever WMK (ds41-wmk2, 13.11.2026): gg_wk_kernel, the part-order WMMA form of gemm_nt_ggml /
 * logits_gemm_ggml / gemm_nt_ggml_pair / the K1 folds a / e, in a unit of its own (its own code object: nothing of it is
 * loaded on a card until a part-order launch is issued). Includes r4d_ds41_ggml.hip's block section and its WMMA
 * section (R4D_GG_BLOCKS_ONLY + R4D_GG_WM_SRC, as r4d_ds41_ggml_pf.hip does): the Wq decoders, the staging helpers and
 * gg_wmma are the stock kernel's own source. Entry r4d_gg_wk_run (r4d_ds41_wmk.h); the bench counters r4d_gg_wk_count /
 * r4d_gg_wk_last. */
#define R4D_GG_BLOCKS_ONLY 1
#define R4D_GG_WM_SRC 1
#define R4D_GG_WM_PARTFOLD 1   /* the stock WMMA kernel's template here carries the part fold (r4d_ds41_ggml.hip's unit: not) */
#include "r4d_ds41_ggml.hip"
#include "r4d_ika.h"   // lever IKA (DRAFTER track round 50): R4D_IKA_ENTRY()
/* Lever WMK's prefill rows (stage 3, G3): lever GPF's tile forms (gg_pf_kernel, the stock WMMA arithmetic in other
 * geometries) compiled here with the part fold -- the same part order as gg_wk_kernel's, so a row's bytes are the same in
 * a <= 48-row launch and in a prefill launch of any height. r4d_ds41_ggml_pf.hip's own unit keeps the stock order. */
#define R4D_GG_PF_KERNEL_ONLY 1
#define R4D_GG_PF_PARTFOLD 1
#include "r4d_ds41_ggml_pf.hip"
#include "r4d_ds41_ggml_pf.h"
#include "r4d_ds41_wmk.h"

#include <algorithm>
#include <atomic>
#include <type_traits>
#include <vector>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
/* ================================================================== gg_wk_kernel (ds41-wmk, BENCH prototype 13.11.2026)
 *
 * The WMMA form for every row count with the K range split across waves -- a NEW per-output order (the "part order"),
 * defined once and for every M, tile place and launch geometry:
 *   S = K / 128 slabs; P = gg_wk_parts(K) = the largest of 8, 4, 2 that divides S (1 otherwise) equal consecutive parts;
 *   part p's partial = gg_wm_kernel's arithmetic over the part's values alone (its WMMA chains a scale group, the group
 *   scale fma chain over the part's groups in ascending K from +0.0f), an f32;
 *   y = ((p0 + p1) + p2) + ... + p(P-1), f32 adds in ascending part order, rounded once to the output dtype.
 * P = 1 is gg_wm_kernel's order (the bytes of the stock kernel). Rows are independent in every operation, so a row's
 * bytes do not depend on M, on its place in a tile or on the geometry below.
 *
 * Geometry (a block = 8 waves, one 16-row tile of M): KP of the K range's P / KP-part runs side by side (KP = 1, 2, 4;
 * KP divides P), each on NS = 8 / KP waves of 32 weight rows (two 16-column tiles), so a block is 32 NS weight rows and
 * its waves walk S / KP slabs in step: the tile's 16 rows are staged at the KP runs' current slabs (the stock staging
 * with the M tiles replaced by the K runs: KP 16-byte chunks a thread a slab, the group sums by DPP), one barrier a
 * slab. A wave ends a part by folding it: run 0's waves keep the running total (they hold the prefix), the other
 * runs' waves store their parts' partials in LDS, and after the last slab run 0's waves add them in part order and
 * write the outputs. Two weights of one type and K (lever 1U-GQ's pairs) are one launch: the grid's first gy0 block
 * rows are the first weight's. */
struct GgWkArgs {
    const uint16_t* x[2];
    long long x_ld[2];
    const uint8_t* w[2];
    long long w_ld;
    void* y[2];
    long long y_ld[2];
    int N[2];
    int gy0;                             /* grid.y rows of weight 0 */
    int M, K, P;
    int S, SW, SP, PPW;                  /* slabs: of K, a wave's run, a part; parts a run */
    int pfm, pfl;                        /* weight prefetch: 0 the stock loop, 1 none, 2 unrolled (full waves); lines */
    long long psb;                       /* bytes a slab a weight row */
    /* Lever K1 folds a / e in the part-order form (PRO > 0, ds41-wmk2): the activation's producer computed in the
     * staging, from its own input in x[0] (PRO 1: rmsnorm's x [M, K]; PRO 2: swiglu_clamped's gate_up [M, 2K], the up
     * half at x + K), each value the producer's expression rounded to bf16 as the producer stores it (the bytes of
     * rmsnorm / swiglu_clamped then gemm_nt_ggml); grid column 0 also stores them to h, the producer's own output. */
    const float* g;                      /* PRO 1: the f32 gain [K] */
    float eps, wadd, mult;               /* PRO 1: rmsnorm's scalars as its launch reads them */
    int nw;                              /* PRO 1: the waves of rmsnorm's workgroup a row (r4d_act_threads(M, K) / 32) */
    float limit;                         /* PRO 2 */
    uint16_t* h;
    long long h_ld;
    int h_al;
    int fpp;                             /* PRO 1: lever FPP's prologue (GgWkFold pro 3; gg_fold_norm_rows) */
    int tl;                              /* round 30 bench: gg_wk3_kernel's block stamps (R4D_WK3_TL) */
    /* Lever DHX's XGS (DRAFTER track 28.11.2026 round 278, bench): the staged activation's group sums of q6_K's chain init, precomputed
     * once a call (gg_xgs_kernel, the stock expression) as [K / 16 groups][xgs_ld rows] f32 a weight's input; read by the AB 2048
     * instances instead of each block summing its staged chunks. */
    const float* xgs[2];
    int xgs_ld;
};

/* Lever FPP (DRAFTER track 20.11.2026 round 33): fold a's norm prologue (PRO 1) with RB rows' loads in flight at once. The old loop
 * runs a wave's rows one after another (row m's K / 256 strided loads, its wave sum, then row m + 1), so the prologue costs ~1.2 us
 * a live row before the K loop starts (xeon r33a: q6_K q_b at 16 rows the fold 47.7 us vs its plain GEMM 28.0; r32d at 48 rows the
 * G2 fold 84-94 vs 32.5). Here a wave holds RB rows' running sums: each column step issues the RB rows' loads together, then adds
 * them. Every row's arithmetic is the old loop's: lane `lane` of virtual wave vw = wave sums columns 32 vw + lane, + 256, ... from 0
 * in order (the same expression, so the same contraction), r4d_wave_sum, s_ws[m][vw] -- the same bytes (a row past mc loads the
 * last live row and stores nothing). */
template <int RB>
__device__ __forceinline__ void gg_fold_norm_rows(const uint16_t* x, long long x_ld, int r0, int mc, int K, int wave, int lane,
                                                  float (*s_ws)[8]) {
    for (int m0 = 0; m0 < mc; m0 += RB) {
        const uint16_t* xr[RB];
        float ss[RB];
#pragma unroll
        for (int u = 0; u < RB; ++u) {
            xr[u] = x + (long long)(r0 + min(m0 + u, mc - 1)) * x_ld;
            ss[u] = 0.0f;
        }
        for (int c = wave * 32 + lane; c < K; c += 256) {
            float v[RB];
#pragma unroll
            for (int u = 0; u < RB; ++u) v[u] = bf16_to_f32(xr[u][c]);
#pragma unroll
            for (int u = 0; u < RB; ++u) ss[u] += v[u] * v[u];
        }
#pragma unroll
        for (int u = 0; u < RB; ++u) {
            const float t = r4d_wave_sum(ss[u]);
            if (lane == 0 && m0 + u < mc) s_ws[m0 + u][wave] = t;
        }
    }
}


constexpr int gg_wk_parts(long long K) {
    const long long S = K / kWmS;
    return S % 8 == 0 ? 8 : S % 4 == 0 ? 4 : S % 2 == 0 ? 2 : 1;
}

/* TL (round 30, bench only, env R4D_WK3_TL=1): thread 0 of each block adds its entry / exit clock (wall_clock64, 100 MHz) to
 * g_wk3_tl = { min entry, max exit, sum of block durations, blocks, max entry }; gg_wk3_run syncs and prints a WK3TL line. Round 35: gg_wk_kernel (G1) too
 * (r4d_gg_wk_run prints WK1TL). */
__device__ unsigned long long g_wk3_tl[5];
struct Wk3Tl {
    unsigned long long t0;
    __device__ __forceinline__ Wk3Tl() : t0((unsigned long long)wall_clock64()) {}
    __device__ __forceinline__ void done(bool on) const {
        if (!on || threadIdx.x != 0) return;
        const unsigned long long t1 = (unsigned long long)wall_clock64();
        atomicMin(&g_wk3_tl[0], t0); atomicMax(&g_wk3_tl[1], t1); atomicAdd(&g_wk3_tl[2], t1 - t0); atomicAdd(&g_wk3_tl[3], 1ull);
        atomicMax(&g_wk3_tl[4], t0);
    }
};
/* WL (lever WMK stage 2, G1): each wave stages ITS OWN run's 16 rows a slab into its own LDS region, single-buffered, so the
 * K loop has no block barrier (a wave-scope fence a slab); the staged values, the group sums (the same lanes, the same
 * DPP partners, the same order) and every operation after them are the block-staged form's, so the bytes are the same. */
/* DP (stage 2, r6 bench): 1 = the raw words a slab ahead as gg_wm_kernel loads them (the early words a slab ahead, the rest reloaded
 * in place after their last use: half a slab of latency); 2 = every raw word of slab t + 2 loaded at slab t's start into a ring of
 * three register sets (two slabs of loads in flight, no in-place reloads). Only the load timing differs: the same operations. */
/* Round 42 (bench, AB bit 128): the q6_K weight in a TILE-INTERLEAVED copy -- for 16-row tile T and slab s (half a block, 128 K
 * values) the 16 rows' slab pieces are 1,696 contiguous bytes, row r at 106 r: its 64 ql bytes (block offset 64 c), its 32 qh bytes
 * (128 + 32 c), its 8 scales (192 + 8 c) and d (208, both slabs carry it). A lane loads the same words into the same registers as
 * Wq<GG_Q6_K>::load / reload, so the decode, WMMA and scale fma (bfrag / scale, inherited) and every output byte are unchanged. */
struct Wq6Il : Wq<GG_Q6_K> {
    __device__ static __forceinline__ void lql(const uint8_t* b, int h, int i, uint32_t* r) {
        const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 32 * (i >> 1) + 16 * (i & 1) + 8 * h);
        r[2 * i] = q.x;
        r[2 * i + 1] = q.y;
    }
    __device__ static __forceinline__ void lqh(const uint8_t* b, int h, int i, uint32_t* r) {
        const gg_u32x2 q = *(gg_gu64a2)(const void*)(b + 64 + 16 * i + 8 * h);
        r[8 + 2 * i] = q.x;
        r[9 + 2 * i] = q.y;
    }
    __device__ static __forceinline__ void load(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)s * kIl6;
#pragma unroll
        for (int i = 0; i < 4; ++i) lql(b, h, i, r);
        lqh(b, h, 0, r);
        lqh(b, h, 1, r);
        const gg_u32x2 sc = *(gg_gu64a2)(const void*)(b + 96);
        r[12] = sc.x;
        r[13] = sc.y;
        r[14] = gg_u16(b + 104);
    }
    template <int J>
    __device__ static __forceinline__ void reload(const uint8_t* row, int s, int h, uint32_t* r) {
        const uint8_t* b = row + (long long)s * kIl6;
        if constexpr (J >= 4) lql(b, h, J - 4, r);
        if constexpr (J == 3) r[12] = *(gg_gu32a2)(const void*)(b + 96);
        if constexpr (J == 7) r[13] = *(gg_gu32a2)(const void*)(b + 100);
    }
};
/* AB (DRAFTER round 35, BENCH ablation only, env R4D_WK3_AB as gg_wk3_kernel's; outputs NOT the part order under AB != 0): bit 1 no
 * weight loads in the K loop (the prologue's words reused), bit 2 no per-slab activation staging, bit 4 no math (the raw words folded). */
/* Round 43 (bench, AB bits 128 / 256 as gg_wk3_kernel's): G1 on the q6_K tile-interleaved copies IL-A / IL-B (Wq6Il / Wq6Il2: the
 * same words into the same registers, so the same bytes); the prefetch (pfm 0 / 2) takes a wave's two tile-slab pairs (2 x 3,392 B). */
template <int T, int KP, bool WL, typename OT, int PRO = 0, int DP = 1, int AB = 0>
__global__ __launch_bounds__(256) void gg_wk_kernel(GgWkArgs A) { R4D_IKA_ENTRY();
    const Wk3Tl wtl;
    /* lever Q8IL (round 44): AB 256 on q8_0 = its tile-interleaved form (Wq8Il) */
    using W0 = std::conditional_t<(AB & 256) != 0, std::conditional_t<T == GG_Q8_0, Wq8Il, std::conditional_t<T == GG_Q5_K, Wq5Il, Wq6Il2>>,
                                  std::conditional_t<(AB & 128) != 0, Wq6Il, Wq<T>>>;   /* Q5IL (round 45): q5_K's */
    using W = std::conditional_t<(AB & 512) != 0 && T == GG_Q6_K, Wq6Cif<W0>, W0>;   /* lever CIF (round 196): q6_K without the chain init */
    constexpr long long ILB = T == GG_Q8_0 ? kIl8 : T == GG_Q5_K ? kIl5 : kIl6;   /* bytes a tile-slab (IL-B) */
    using Pf = typename W::Pf;
    static_assert(W::TB == 0, "gg_wk_kernel: the table types are not built");
    constexpr int NS = 8 / KP;
    constexpr int BM = WL ? 16 : 16 * KP;      /* rows of a staged region (WL: a wave's own) */
    constexpr int NX = WL ? 8 : KP;            /* 16-byte chunks a thread stages a slab */
    constexpr int NB = WL ? 1 : 2;             /* staging buffers */
    constexpr int NR = WL ? 8 : 1;             /* staged regions (WL: one a wave) */
    constexpr int XE = BM * kWmXP;
    constexpr int XGE = W::XG > 0 ? kWmS / W::XG * BM : 0;
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kp = __builtin_amdgcn_readfirstlane(wave / NS), ns = __builtin_amdgcn_readfirstlane(wave % NS);
    const int mi = (int)blockIdx.y >= A.gy0 ? 1 : 0;
    const int n0 = ((int)blockIdx.y - (mi ? A.gy0 : 0)) * (32 * NS);
    const int N = A.N[mi];
    const int r0 = (int)blockIdx.x * 16, r1 = min(r0 + 16, A.M);
    const int wreg = WL ? __builtin_amdgcn_readfirstlane(wave) : 0;
    uint16_t* Xs = (uint16_t*)(void*)gg_smem + wreg * XE;
    float* Xg = (float*)(void*)(gg_smem + NR * NB * XE * 2) + wreg * XGE;
    float* Pp = (float*)(void*)(gg_smem + NR * NB * XE * 2 + NR * NB * XGE * 4);
    auto sync = [&]() {
        if constexpr (WL) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        } else {
            lds_barrier();
        }
    };
    const int S = A.S, SW = A.SW, SP = A.SP, PPW = A.PPW;
    const int sb = kp * SW;                                         /* the wave's first slab */
    const uint8_t* wb = A.w[mi];
    const int h = lane >> 4, c16 = lane & 15;
    const uint8_t* wr[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + ns * 32 + nt * 16 + c16;
        const long long nn = n < N ? n : N - 1;
        if constexpr ((AB & 256) != 0) wr[nt] = wb + (nn >> 4) * (long long)A.S * ILB;
        else if constexpr ((AB & 128) != 0) wr[nt] = wb + (nn >> 4) * (long long)A.S * kIl6 + (nn & 15) * kIl6R;
        else wr[nt] = wb + nn * A.w_ld;
    }
    /* Activation staging: KP 16-byte chunks a thread a slab (the tile's row tid >> 4, values 8 (tid & 15), at run i's
     * slab); a row past M stages the tile's last row (rows are independent; its outputs are not written). WL: 8 chunks a
     * lane of the wave's own run (row (lane >> 4) + 2 i, values 8 (lane & 15)): a chunk's DPP partners (lane ^ 1, ^ 2) are
     * the same row's neighbouring chunks, as in the block staging. */
    const uint16_t* xsrc[NX];
    int xdo[NX], xgo[NX];
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int row = WL ? (lane >> 4) + 2 * i : tid >> 4, kc = (tid & 15) * 8;
        const int run = WL ? kp : i, srow = WL ? row : i * 16 + row;
        xsrc[i] = A.x[mi] + (long long)min(r0 + row, r1 - 1) * A.x_ld[mi] + kc + (long long)run * SW * kWmS;
        xdo[i] = srow * kWmXP + kc;
        xgo[i] = ((tid & 15) * 8 / (W::XG > 0 ? W::XG : 1)) * BM + srow;
    }
    r4d_u32x4 xr[NX];
    /* PRO 1: the norm scale of each live row of the tile (mr_norm_scales' arithmetic = rmsnorm_body's: virtual wave vw's
     * lane sums columns 32 vw + lane, + 256, ... in order from 0, r4d_wave_sum, the eight sums in order, then nw - 8
     * zeros, rsqrtf(sum / K + eps)); the gain's 8 values of a chunk (the same columns in every WL chunk of a lane). */
    __shared__ float s_ws[PRO == 1 ? 16 : 1][8], s_sc[PRO == 1 ? 16 : 1];
    constexpr int NGQ = PRO == 1 ? (WL ? 1 : NX) : 1;
    float4 gq[NGQ][2];
    r4d_u32x4 xu[PRO == 2 ? NX : 1];   /* PRO 2: the up half's chunks */
    const bool hw = PRO > 0 && blockIdx.y == 0 && (!WL || ns == 0);   /* this thread's staged chunks go to h too */
    int xt = 0;   /* the run slab xr holds (the h column of a fold's chunk) */
    auto xload = [&](int t) {
        xt = t;
#pragma unroll
        for (int i = 0; i < NX; ++i) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + t * kWmS);
        if constexpr (PRO == 2) {
#pragma unroll
            for (int i = 0; i < NX; ++i) xu[i] = *(gg_gu128)(const void*)(xsrc[i] + A.K + t * kWmS);
        }
        if constexpr (PRO == 1) {
#pragma unroll
            for (int i = 0; i < NGQ; ++i) {
                const int k = (WL ? kp : i) * SW * kWmS + t * kWmS + (tid & 15) * 8;
                gq[i][0] = *(const float4*)(const void*)(A.g + k);
                gq[i][1] = *(const float4*)(const void*)(A.g + k + 4);
            }
        }
    };
    /* the producer's bf16 octet of chunk i (row lr of the tile, columns k .. k + 7) in place of the raw chunk */
    auto produce = [&](int i, int lr) {
        if constexpr (PRO > 0) {
            uint16_t hb[8];
            if constexpr (PRO == 1) {
                const float sc = s_sc[lr];
                const float gv[8] = { gq[WL ? 0 : i][0].x, gq[WL ? 0 : i][0].y, gq[WL ? 0 : i][0].z, gq[WL ? 0 : i][0].w,
                                      gq[WL ? 0 : i][1].x, gq[WL ? 0 : i][1].y, gq[WL ? 0 : i][1].z, gq[WL ? 0 : i][1].w };
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float x = (t & 1) ? bf16w_hi(xr[i][t >> 1]) : bf16w_lo(xr[i][t >> 1]);
                    hb[t] = f32_to_bf16(x * sc * (gv[t] + A.wadd) * A.mult);
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float gg = fminf((t & 1) ? bf16w_hi(xr[i][t >> 1]) : bf16w_lo(xr[i][t >> 1]), A.limit);
                    const float uu = fminf(fmaxf((t & 1) ? bf16w_hi(xu[i][t >> 1]) : bf16w_lo(xu[i][t >> 1]), -A.limit), A.limit);
                    hb[t] = f32_to_bf16((gg / (1.0f + expf(-gg))) * uu);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) xr[i][q] = (uint32_t)hb[2 * q] | ((uint32_t)hb[2 * q + 1] << 16);
        }
    };
    auto xstore = [&](int b) {
        uint16_t* xs = Xs + b * XE;
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            if constexpr (PRO > 0) {
                const int row = WL ? (lane >> 4) + 2 * i : tid >> 4;   /* the tile row this chunk stages */
                const int lr = min(row, r1 - r0 - 1);
                produce(i, lr);
                if (hw && row < r1 - r0) {   /* a live row's octet to h (a re-staged last slab writes the same bytes again) */
                    const int k = (WL ? kp : i) * SW * kWmS + xt * kWmS + (tid & 15) * 8;
                    uint16_t* d = A.h + (long long)(r0 + row) * A.h_ld + k;
                    if (A.h_al) {
                        *(r4d_u32x4*)(void*)d = xr[i];
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            d[2 * q] = (uint16_t)(xr[i][q] & 0xffffu);
                            d[2 * q + 1] = (uint16_t)(xr[i][q] >> 16);
                        }
                    }
                }
            }
            *(r4d_u32x4*)(void*)(xs + xdo[i]) = xr[i];
            if constexpr (W::XG > 0) {
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
                if constexpr (W::XG == 32)
                    sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
                Xg[b * XGE + xgo[i]] = W::XGK * sm;
            }
        }
    };
    const uint8_t* prow = gg_sptr(wb + (long long)(n0 + ns * 32) * A.w_ld);
    const int prmax = __builtin_amdgcn_readfirstlane(N - 1 - (n0 + ns * 32));   /* rows past N: the last */
    const long long psb = A.psb;
    const int pfl = A.pfl, pfm = A.pfm;
    auto prefetch = [&](int s) {
        if (pfm == 1) return;
        if constexpr ((AB & 384) != 0) {   /* round 43: the wave's two tiles, slabs s + 3 and s + 4 (contiguous in a tile) */
            const long long t0 = (long long)(n0 + ns * 32) >> 4, tl = (long long)(N - 1) >> 4;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                const uint8_t* pp = gg_sptr(wb + (std::min(t0 + nt, tl) * (long long)S + min(s + 3, S - 1)) * ILB);
                __builtin_amdgcn_s_prefetch_data(pp, 27);
                if constexpr (ILB > 1792) __builtin_amdgcn_s_prefetch_data(pp + 1792, 5);   /* Q8IL: 2,176 bytes a tile-slab */
            }
            return;
        }
        const uint8_t* p = prow + (long long)min(s + 3, S - 1) * psb;
        if (pfm == 2 && prmax >= 31) {
#pragma unroll
            for (int i = 0; i < 32; ++i) __builtin_amdgcn_s_prefetch_data(p + (long long)i * A.w_ld, pfl);
            return;
        }
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            __builtin_amdgcn_s_prefetch_data(p, pfl);
            if (i < prmax) p += A.w_ld;
        }
    };
    const uint16_t* xa = Xs + ((WL ? 0 : kp * 16) + c16) * kWmXP;
    const float* xgl = Xg + 8 * h + (WL ? 0 : kp * 16);
    gg_v8f acc[2], tot[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        acc[j] = (gg_v8f)(0.0f);
        tot[j] = (gg_v8f)(0.0f);
    }
    uint32_t rE[2][2][W::RAW], rR[2][W::RAW];
    uint32_t rF[DP == 2 ? 3 : 1][2][W::RAW];   /* DP 2: the ring (slab t in set t % 3) */
    xload(0);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if constexpr (DP == 2) {
            W::load(wr[nt], sb, h, rF[0][nt]);
            W::load(wr[nt], sb + (1 < SW ? 1 : SW - 1), h, rF[1][nt]);
            if constexpr ((AB & 1) != 0) {
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rF[2][nt][k] = rF[0][nt][k];
            }
        } else {
            uint32_t t[W::RAW];
            W::load(wr[nt], sb, h, t);
#pragma unroll
            for (int k = 0; k < W::RAW; ++k) {
                if ((W::EARLY >> k) & 1u) { rE[0][nt][k] = t[k]; if constexpr ((AB & 1) != 0) rE[1][nt][k] = t[k]; }
                else rR[nt][k] = t[k];
            }
        }
    }
    /* Lever FPH (DRAFTER track 23.11.2026 round 139): PRO 1's norm prologue issued HERE, after the K loop's first x chunks and
     * weight slab are requested (G1, gg_wk_kernel): their DRAM / L2 round trips run under the prologue's column steps instead of
     * after them. The same loads, values and arithmetic in another issue order (rule A); produce() reads s_sc only from xstore on. */
    if constexpr (PRO == 1) {
        const int mc = r1 - r0;
        if (A.fpp) gg_fold_norm_rows<16>(A.x[0], A.x_ld[0], r0, mc, A.K, wave, lane, s_ws);   /* lever FPP */
        else
        for (int pv = wave; pv < mc * 8; pv += 8) {
            const int m = pv >> 3, vw = pv & 7;
            const uint16_t* xr0 = A.x[0] + (long long)(r0 + m) * A.x_ld[0];
            float ss = 0.0f;
            for (int c = vw * 32 + lane; c < A.K; c += 256) {
                const float v = bf16_to_f32(xr0[c]);
                ss += v * v;
            }
            ss = r4d_wave_sum(ss);
            if (lane == 0) s_ws[m][vw] = ss;
        }
        lds_barrier();
        if (tid < mc) {
            float tt = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tt += s_ws[tid][w];
            for (int w = 8; w < A.nw; ++w) tt += 0.0f;
            s_sc[tid] = rsqrtf(tt / (float)A.K + A.eps);
        }
        lds_barrier();
    }
    xstore(0);
    xload(1 < SW ? 1 : SW - 1);
    r4d_u32x4 bf[2][2];
    Pf pf[2];
    sync();
    {
        uint32_t rc[2][W::RAW];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int k = 0; k < W::RAW; ++k)
                rc[nt][k] = DP == 2 ? rF[0][nt][k] : ((W::EARLY >> k) & 1u) ? rE[0][nt][k] : rR[nt][k];
        if constexpr (W::PIPE) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) bf[0][nt] = W::template bfrag<0>(rc[nt], h, pf[nt], sb);
        }
    }
    int pleft = SP, pgp = kp * PPW;   /* slabs left in the wave's current part, the part's index */
    /* Slab t of the wave's run (the K range's slab s = sb + t) from buffer / raw set PB = t & 1: gg_wm_kernel's slab. */
    auto slab = [&](auto pc, auto cc, int t) {
        constexpr int PB = decltype(pc)::value, RS = decltype(cc)::value;   /* DP 2: slab t's ring set */
        const int pbr = DP == 2 ? (t & 1) : PB;                                /* slab t's LDS buffer */
        const int s = sb + t;
        uint32_t rc[2][W::RAW];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int k = 0; k < W::RAW; ++k)
                rc[nt][k] = DP == 2 ? rF[RS][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
        const int sn = t + 1 < SW ? s + 1 : s;
        if (pbr == 0 && (AB & 1) == 0) prefetch(s);
        if constexpr ((AB & 1) != 0) {
        } else if constexpr (DP == 2) {   /* slab t + 2 into the set slab t - 1 held */
            const int s2 = sb + (t + 2 < SW ? t + 2 : SW - 1);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) W::load(wr[nt], s2, h, rF[(RS + 2) % 3][nt]);
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t tw[W::RAW];
                W::load(wr[nt], sn, h, tw);
#pragma unroll
                for (int k = 0; k < W::RAW; ++k)
                    if ((W::EARLY >> k) & 1u) rE[PB ^ 1][nt][k] = tw[k];
            }
        }
        if constexpr ((AB & 4) != 0) {   /* ablation: no math -- the slab's raw words folded into one value (their loads stay) */
            uint32_t xw = 0;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) xw ^= rc[nt][k];
            acc[0][0] += __uint_as_float(xw & 0x3fffffffu);
            if constexpr (W::ROLL && DP == 1 && (AB & 1) == 0)
                gg_for<8>([&](auto jc) {
                    constexpr int J = decltype(jc)::value;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
                });
            if constexpr (!WL && (AB & 2) == 0) {
                xstore(pbr ^ 1);
                xload(t + 2 < SW ? t + 2 : SW - 1);
            }
        } else {
        const uint16_t* xb = xa + (WL ? 0 : pbr * XE);
        const float* xg = xgl + (WL ? 0 : pbr * XGE);
        gg_v8f P[2];
        r4d_u32x4 af[2];
        gg_v8f ci;
        af[0] = *(const r4d_u32x4*)(const void*)(xb + W::xoff(0, h));
        if constexpr (W::CINIT && W::PIPE) ci = *(const gg_v8f*)(const void*)(xg);
        gg_for<8>([&](auto jc) {
            constexpr int J = decltype(jc)::value, C = J & 1;
            if constexpr (!W::PIPE) {
                if constexpr (J < 7) af[C ^ 1] = *(const r4d_u32x4*)(const void*)(xb + W::xoff(J + 1, h));
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
            } else if constexpr (J < 7) {
                af[C ^ 1] = *(const r4d_u32x4*)(const void*)(xb + W::xoff(J + 1, h));
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) W::template pre<J + 1>(rc[nt], h, gg_smem, pf[nt]);
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int k = 0; k < W::RAW; ++k)
                        rc[nt][k] = DP == 2 ? rF[(RS + 1) % 3][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB ^ 1][nt][k] : rR[nt][k];
                    W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
                }
            }
            gg_v8f g8;
            if constexpr (W::MINS && W::PIPE && J % W::SPG == W::SPG - 1)
                g8 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM);
            if constexpr (J % W::SPG == 0) {
                gg_v8f c0 = (gg_v8f)(0.0f);
                if constexpr (W::CINIT && W::PIPE) c0 = ci;
                else if constexpr (W::CINIT) c0 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) P[nt] = gg_wmma(af[C], bf[C][nt], c0);
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) P[nt] = gg_wmma(af[C], bf[C][nt], P[nt]);
            }
            if constexpr (W::CINIT && W::PIPE && J < 7 && (J + 1) % W::SPG == 0)
                ci = *(const gg_v8f*)(const void*)(xg + ((J + 1) * 16 / W::XG) * BM);
            if constexpr (W::PIPE) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    bf[C ^ 1][nt] = W::template bfrag<(J + 1) & 7>(rc[nt], h, pf[nt], J < 7 ? s : sn);
            }
            if constexpr (J % W::SPG == W::SPG - 1) {
                float sc[2], mn[2];
                if constexpr (J < 7 || !W::PIPE) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        sc[nt] = W::scale(rc[nt], J / W::SPG, s);
                        if constexpr (W::MINS) mn[nt] = W::mins(rc[nt], J / W::SPG, s);
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t ro[W::RAW];
#pragma unroll
                        for (int k = 0; k < W::RAW; ++k) ro[k] = DP == 2 ? rF[RS][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
                        sc[nt] = W::scale(ro, J / W::SPG, s);
                        if constexpr (W::MINS) mn[nt] = W::mins(ro, J / W::SPG, s);
                    }
                }
                if constexpr (W::MINS && !W::PIPE) g8 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        acc[nt][q] = __builtin_fmaf(P[nt][q], sc[nt], acc[nt][q]);
                        if constexpr (W::MINS) acc[nt][q] = __builtin_fmaf(g8[q], mn[nt], acc[nt][q]);
                    }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) gg_pin8(acc[nt]);
            }
            if constexpr (W::ROLL && DP == 1 && (AB & 1) == 0) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
            }
            if constexpr (J == 3 && !WL && (AB & 2) == 0) {
                xstore(pbr ^ 1);
                xload(t + 2 < SW ? t + 2 : SW - 1);
            }
            __builtin_amdgcn_sched_barrier(0);
        });
        }   /* AB 4 */
        if constexpr ((AB & 2) != 0) {
        } else if constexpr (WL) {   /* the one buffer: slab t + 1 in once slab t's reads are issued (a wave's LDS ops run in order) */
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            xstore(0);
            sync();
            xload(t + 2 < SW ? t + 2 : SW - 1);
        } else {
            lds_barrier();
        }
        /* A part ends with this slab: fold it (run 0 holds the prefix; the others keep their partials for run 0). */
        if (--pleft == 0) {
            const int gp = pgp;
            pleft = SP;
            ++pgp;
            if (kp == 0) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int q = 0; q < 8; ++q) tot[nt][q] = gp == 0 ? acc[nt][q] : tot[nt][q] + acc[nt][q];
            } else if constexpr (KP > 1) {
                float* pp = Pp + ((gp - PPW) * NS * 32 + ns * 32 + lane) * 16;
                *(gg_v8f*)(void*)pp = acc[0];
                *(gg_v8f*)(void*)(pp + 8) = acc[1];
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[nt] = (gg_v8f)(0.0f);
                gg_pin8(tot[nt]);
            }
        }
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    int t = 0;
    if constexpr (DP == 2) {
        for (; t + 2 < SW; t += 3) {
            slab(I0{}, I0{}, t);
            slab(I1{}, I1{}, t + 1);
            slab(I0{}, I2{}, t + 2);
        }
        if (t < SW) slab(I0{}, I0{}, t);
        if (t + 1 < SW) slab(I1{}, I1{}, t + 1);
    } else {
        for (; t + 1 < SW; t += 2) {
            slab(I0{}, I0{}, t);
            slab(I1{}, I0{}, t + 1);
        }
        if (t < SW) slab(I0{}, I0{}, t);
    }
    if constexpr (KP > 1) {
        lds_barrier();
        if (kp != 0) return;
        for (int gp = PPW; gp < A.P; ++gp) {
            const float* pp = Pp + ((gp - PPW) * NS * 32 + ns * 32 + lane) * 16;
            const gg_v8f a0 = *(const gg_v8f*)(const void*)pp, a1 = *(const gg_v8f*)(const void*)(pp + 8);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                tot[0][q] = tot[0][q] + a0[q];
                tot[1][q] = tot[1][q] + a1[q];
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + ns * 32 + nt * 16 + c16;
        if (n >= N) continue;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int row = r0 + 8 * h + q;
            if (row >= r1) continue;
            gg_put((OT*)A.y[mi] + (long long)row * A.y_ld[mi] + n, tot[nt][q]);
        }
    }
    wtl.done(A.tl != 0);
}

/* gg_wk_kernel's launch (ds41-wmk, bench). g_gg_wk, the bench pin r4d_gg_wk_pin (no engine path sets it): 0 off; else
 * bits 0-3 the KP cap (1, 2, 4), bit 4 P = 1 (the stock kernel's order: its bytes), bit 5 KP = the cap whenever the
 * parts allow it, bits 8-15 the block target of the rule (0: 32): the smallest KP whose grid has at least that many
 * blocks, else the largest allowed; bit 6 no weight prefetch, bit 17 the unrolled prefetch; bit 7 the launch asks for
 * 64 KiB of LDS (one block a WGP); bit 16 a grid of more than 64 KP = 1 blocks takes the cap (the head). Stage 2 (ds41-wmk2):
 * bit 18 WL -- each wave stages its own run's slab (no block barrier in the K loop), and a cap of 8 (bits 0-3 >= 8) allows
 * KP 8; bit 19 the rule counts the blocks of ONE 16-row tile (so M 17..48 keep M <= 16's KP instead of dropping to KP 1).
 * Stage 2 (r6 bench): bit 23 DP 2 (gg_wk_kernel's raw words two slabs ahead in a ring of three register sets; not with WL).
 * bit 24: G2 (bit 21) with KP 1 instead of P / 2 (o_b / engram ran fastest at KP 1 in gg_wk_kernel's rule).
 * Every code computes the same part order: the bytes do not depend on the code. */
std::atomic<long long> g_gg_wk_count{0};
std::atomic<int> g_gg_wk_last{0};
/* ------------------------------------------------------------------ gg_wk3_kernel (G2: M 17..48, ds41-wmk2 stage 2)
 * The part order (the same bytes as gg_wk_kernel) with NM 16-row tiles a block, so a weight word is decoded once for up to 48
 * rows (gg_wk_kernel re-decodes it in every 16-row block). A block = KP runs x NS = 8 / KP column groups of waves, a wave NT
 * column tiles x NM row tiles; the K range's P parts split over the runs, a run owning PPW = P / KP <= 2 consecutive parts.
 * Activations staged ONE slab at a time (single buffer: 2 barriers a slab) -- KP runs x 16 NM rows, the stock staging's
 * chunks and group sums; a run-0 wave keeps the running total (tot), a later run's wave keeps its first part's partial in
 * registers (hold) and its last in acc; after the K loop those partials are written over the staging region, and run 0 adds
 * them in part order. Every output: the part partials of gg_wm_kernel's arithmetic, folded ((p0 + p1) + ...) in f32, rounded once.
 * PRO 1 / 2 (stage 2, r5): lever K1's folds a / e in the staging exactly as gg_wk_kernel's (the producer's bf16 octet of each staged
 * chunk, rmsnorm's row scales from a block prologue in mr_norm_scales' order; grid row 0 also stores h) -- the same bytes as the
 * producer's launch then the GEMM. */
__global__ __launch_bounds__(256) void gg_il6_pack_kernel(const uint8_t* src, long long w_ld, uint8_t* dst, long long N, int S) { R4D_IKA_ENTRY();
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;   /* (tile, slab, row) */
    const long long tiles = (N + 15) / 16;
    if (i >= tiles * S * 16) return;
    const int r = (int)(i & 15), sl = (int)((i >> 4) % S);
    const long long t = (i >> 4) / S;
    const long long n = std::min(t * 16 + r, N - 1);
    const uint8_t* b = src + n * w_ld + (long long)(sl >> 1) * 210;
    const int c = sl & 1;
    uint8_t* d = dst + (t * S + sl) * kIl6 + r * kIl6R;
    for (int k = 0; k < 64; ++k) d[k] = b[64 * c + k];
    for (int k = 0; k < 32; ++k) d[64 + k] = b[128 + 32 * c + k];
    for (int k = 0; k < 8; ++k) d[96 + k] = b[192 + 8 * c + k];
    d[104] = b[208];
    d[105] = b[209];
}
__global__ __launch_bounds__(256) void gg_il6b_pack_kernel(const uint8_t* src, long long w_ld, uint8_t* dst, long long N, int S) { R4D_IKA_ENTRY();
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;   /* (tile, slab, lane) */
    const long long tiles = (N + 15) / 16;
    if (i >= tiles * S * 32) return;
    const int L = (int)(i & 31), sl = (int)((i >> 5) % S), c16 = L & 15, h = L >> 4;
    const long long t = (i >> 5) / S;
    const long long n = std::min(t * 16 + c16, N - 1);
    const uint8_t* b = src + n * w_ld + (long long)(sl >> 1) * 210;
    const int c = sl & 1;
    uint8_t* d = dst + (t * S + sl) * kIl6;
    for (int q = 0; q < 4; ++q)
        for (int k = 0; k < 8; ++k) d[256 * q + 8 * L + k] = b[64 * c + 32 * (q >> 1) + 16 * (q & 1) + 8 * h + k];
    for (int q = 0; q < 2; ++q)
        for (int k = 0; k < 8; ++k) d[1024 + 256 * q + 8 * L + k] = b[128 + 32 * c + 16 * q + 8 * h + k];
    if (h == 0) {
        for (int k = 0; k < 8; ++k) d[1536 + 8 * c16 + k] = b[192 + 8 * c + k];
        d[1664 + 2 * c16] = b[208];
        d[1664 + 2 * c16 + 1] = b[209];
    }
}
__global__ __launch_bounds__(256) void gg_il6_flush_kernel(const uint4* p, long long n, uint32_t* o) { R4D_IKA_ENTRY();
    uint32_t a = 0;
    for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long long)gridDim.x * 256) { const uint4 v = p[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x9e3779b9u) o[0] = a;
}
/* Lever HSS (DRAFTER track 24.11.2026 round 195): one slab half's staged chunks of gg_wk3_kernel's half-slab map -- chunk i (flat
 * f = 256 i + tid) stages into half f / (128 NX) (even NX: i < NX / 2 is half 0); the store writes the chunk and its group sums (a
 * group's 16 / 32 values sit in lanes f ^ 1 / f ^ 2 of one row, as in the stock map), the load fetches slab t's chunk. Helpers of
 * their own so the stock instances' source is unchanged. */
template <int NX>
__device__ __forceinline__ bool gg_hss_in(int i, int hf, int tid) {
    if constexpr (NX % 2 == 0) return (i < NX / 2 ? 0 : 1) == hf;
    else return (256 * i + tid) / (128 * NX) == hf;
}
template <int NX>
__device__ __forceinline__ void gg_hss_load(int hf, int t, int tid, r4d_u32x4* xr, const uint16_t* const* xsrc) {
#pragma unroll
    for (int i = 0; i < NX; ++i)
        if (gg_hss_in<NX>(i, hf, tid)) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + t * kWmS);
}
template <int NX, typename W>
__device__ __forceinline__ void gg_hss_store(int hf, int tid, const r4d_u32x4* xr, const int* xdo, const int* xgo, uint16_t* Xs, float* Xg) {
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        if (!gg_hss_in<NX>(i, hf, tid)) continue;
        *(r4d_u32x4*)(void*)(Xs + xdo[i]) = xr[i];
        if constexpr (W::XG > 0) {
            float sm = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
            sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
            if constexpr (W::XG == 32)
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
            Xg[xgo[i]] = W::XGK * sm;
        }
    }
}
/* AB (DRAFTER track 20.11.2026 round 30, BENCH ablation only, env R4D_WK3_AB; outputs are NOT the part order under AB != 0): which
 * part of a slab costs the call -- bit 1 no weight loads in the K loop (the prologue's words reused), bit 2 no per-slab activation
 * staging (the two block barriers, the LDS store and the next slab's global load: slab 0's staging reused), bit 4 no math (no A
 * fragment reads, no decode, no WMMA, no scale fma; the raw words folded into one value so their loads stay). */
template <int T, int KP, int NM, int NT, typename OT, int PRO = 0, int DP = 1, int AB = 0>   /* DP: as gg_wk_kernel's */
__global__ __launch_bounds__(256) void gg_wk3_kernel(GgWkArgs A) { R4D_IKA_ENTRY();
    const Wk3Tl wtl;
    using W0 = std::conditional_t<(AB & 256) != 0, std::conditional_t<T == GG_Q8_0, Wq8Il, std::conditional_t<T == GG_Q5_K, Wq5Il, Wq6Il2>>,
                                  std::conditional_t<(AB & 128) != 0, Wq6Il, Wq<T>>>;   /* round 42 bench: the tile-interleaved q6_K copies; Q8IL (round 44): q8_0's; Q5IL (round 45): q5_K's */
    using W = std::conditional_t<(AB & 512) != 0 && T == GG_Q6_K, Wq6Cif<W0>, W0>;   /* lever CIF (round 196): q6_K without the chain init */
    constexpr long long ILB = T == GG_Q8_0 ? kIl8 : T == GG_Q5_K ? kIl5 : kIl6;
    using Pf = typename W::Pf;
    static_assert(W::TB == 0 && !W::PIPE || W::TB == 0, "gg_wk3_kernel: the table types are not built");
    constexpr int NS = 8 / KP;
    constexpr int BMr = 16 * NM;                 /* rows a run stages */
    constexpr int BM = KP * BMr;
    constexpr int NX = KP * NM;                  /* 16-byte chunks a thread stages a slab */
    constexpr int XE = BM * kWmXP;
    constexpr int XGE = W::XG > 0 ? kWmS / W::XG * BM : 0;
    /* Lever HSS (DRAFTER track 24.11.2026 round 195; AB bit 1024): HALF-SLAB staging. The one staging buffer is read as two halves,
     * K 0..63 (steps J 0..3) and K 64..127 (J 4..7) of the slab, each with its group sums. A block barrier after step 3 (every wave
     * done with half 0 of slab t) lets half 0 of slab t + 1 be stored at once and its loads for slab t + 2 issued, while the waves go
     * on to half 1 of slab t; after step 7 the same for half 1. Half 0 of slab t + 1 was stored before that second barrier, so slab
     * t + 1 starts without another: ONE barrier a half instead of barrier / store / barrier a slab, the stores behind the math.
     * Chunks are re-mapped so a thread's chunks split evenly over the halves (flat chunk f = 256 i + tid: half f / (128 NX), row
     * (f mod 128 NX) / 8, values 64 half + 8 (f mod 8)); for odd NX one chunk splits by waves 0-3 / 4-7 (wave-uniform). The same
     * values in the same LDS places, the same reads, WMMAs and fmas in the same order: every output's bytes are the stock form's
     * (rule A). PRO 0 only (the folds keep the stock staging); not with the AB ablations 1 / 2 / 4. */
    constexpr bool HS = (AB & 1024) != 0;
    static_assert(!HS || (PRO == 0 && (AB & 7) == 0), "gg_wk3_kernel: HSS is PRO 0 without the staging ablations");
    /* Lever DHX's XGS (round 278, AB bit 2048): the group sums of each staged slab come from A.xgs (gg_xgs_kernel's, the same f32 as the
     * stock staging's sum, DPP fold and XGK product) -- a thread loads NXG of the block's XGE sums a slab ahead with its x chunks and
     * stores them at the stock LDS places (flat f = 256 i + tid = g BM + run BMr + row): the same values, the same reads and WMMAs, so
     * every output is the stock form's (rule A). PRO 0, no HSS / staging ablations, q6_K (XG 16) only. */
    constexpr bool XS = (AB & 2048) != 0;
    static_assert(!XS || (PRO == 0 && !HS && (AB & 7) == 0 && W::XG == 16), "gg_wk3_kernel: XGS is q6_K PRO 0 with the stock staging");
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kp = __builtin_amdgcn_readfirstlane(wave / NS), ns = __builtin_amdgcn_readfirstlane(wave % NS);
    const int mi = (int)blockIdx.y >= A.gy0 ? 1 : 0;
    const int n0 = ((int)blockIdx.y - (mi ? A.gy0 : 0)) * (16 * NT * NS);
    const int N = A.N[mi];
    const int r0 = (int)blockIdx.x * BMr, r1 = min(r0 + BMr, A.M);
    uint16_t* Xs = (uint16_t*)(void*)gg_smem;
    float* Xg = (float*)(void*)(gg_smem + XE * 2);
    float* Pp = (float*)(void*)gg_smem;           /* after the K loop: the later runs' part partials, over the staging */
    const int S = A.S, SW = A.SW, SP = A.SP, PPW = A.PPW;
    const int sb = kp * SW;
    const uint8_t* wb = A.w[mi];
    const int h = lane >> 4, c16 = lane & 15;
    const uint8_t* wr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n = n0 + (ns * NT + nt) * 16 + c16;
        const long long nn = n < N ? n : N - 1;
        if constexpr ((AB & 256) != 0) wr[nt] = wb + (nn >> 4) * (long long)A.S * ILB;
        else if constexpr ((AB & 128) != 0) wr[nt] = wb + (nn >> 4) * (long long)A.S * kIl6 + (nn & 15) * kIl6R;
        else wr[nt] = wb + nn * A.w_ld;
    }
    /* chunk i = run (i / NM) at its slab, tile row (i % NM) * 16 + (tid >> 4), values 8 (tid & 15); a row past M stages the last */
    const uint16_t* xsrc[NX];
    int xdo[NX], xgo[NX];
    if constexpr (HS) {
#pragma unroll
        for (int i = 0; i < NX; ++i) {   /* lever HSS: flat chunk f = 256 i + tid; half f / (128 NX), row (f mod 128 NX) / 8, values 64 half + 8 (f mod 8) */
            const int f = 256 * i + tid, hf = f / (128 * NX), g = f - hf * (128 * NX), R = g >> 3;
            const int run = R / BMr, row = R - run * BMr, kc = 64 * hf + (g & 7) * 8;
            xsrc[i] = A.x[mi] + (long long)min(r0 + row, r1 - 1) * A.x_ld[mi] + kc + (long long)run * SW * kWmS;
            xdo[i] = (run * BMr + row) * kWmXP + kc;
            xgo[i] = (kc / (W::XG > 0 ? W::XG : 1)) * BM + run * BMr + row;
        }
    } else {   /* the stock map, its source unchanged */
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int run = i / NM, row = (i % NM) * 16 + (tid >> 4), kc = (tid & 15) * 8;
        xsrc[i] = A.x[mi] + (long long)min(r0 + row, r1 - 1) * A.x_ld[mi] + kc + (long long)run * SW * kWmS;
        xdo[i] = (run * BMr + row) * kWmXP + kc;
        xgo[i] = ((tid & 15) * 8 / (W::XG > 0 ? W::XG : 1)) * BM + run * BMr + row;
    }
    }
    r4d_u32x4 xr[NX];
    /* XGS: sum f = 256 i + tid of the block's XGE = g BM + run BMr + row (the stock xgo of its chunk pair); its slab-0 source */
    constexpr int NXG = XS ? (XGE + 255) / 256 : 1;
    const float* xgsp[NXG];
    float gs[NXG];
    if constexpr (XS) {
#pragma unroll
        for (int i = 0; i < NXG; ++i) {
            const int f = min(256 * i + tid, XGE - 1), g = f / BM, rr = f - g * BM, run = rr / BMr, row = rr - run * BMr;
            xgsp[i] = A.xgs[mi] + ((long long)run * SW * (kWmS / 16) + g) * A.xgs_ld + min(r0 + row, r1 - 1);
            gs[i] = 0.0f;
        }
    }
    /* PRO 1: the norm scale of each live row (gg_wk_kernel's prologue over up to 16 NM rows); the gain's octets a run */
    __shared__ float s_ws[PRO == 1 ? 16 * NM : 1][8], s_sc[PRO == 1 ? 16 * NM : 1];
    float4 gq[PRO == 1 ? KP : 1][2];
    r4d_u32x4 xu[PRO == 2 ? NX : 1];   /* PRO 2: the up half's chunks */
    const bool hw = PRO > 0 && blockIdx.y == 0;   /* grid row 0's staged chunks (every live chunk once) go to h too */
    int xt = 0;   /* the run slab xr holds (the h column of a fold's chunk) */
    auto xload = [&](int t) {
        xt = t;
#pragma unroll
        for (int i = 0; i < NX; ++i) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + t * kWmS);
        if constexpr (XS) {
#pragma unroll
            for (int i = 0; i < NXG; ++i) gs[i] = *(const __attribute__((address_space(1))) float*)(const void*)(xgsp[i] + (long long)t * (kWmS / 16) * A.xgs_ld);
        }
        if constexpr (PRO == 2) {
#pragma unroll
            for (int i = 0; i < NX; ++i) xu[i] = *(gg_gu128)(const void*)(xsrc[i] + A.K + t * kWmS);
        }
        if constexpr (PRO == 1) {
#pragma unroll
            for (int r = 0; r < KP; ++r) {
                const int k = r * SW * kWmS + t * kWmS + (tid & 15) * 8;
                gq[r][0] = *(const float4*)(const void*)(A.g + k);
                gq[r][1] = *(const float4*)(const void*)(A.g + k + 4);
            }
        }
    };
    /* the producer's bf16 octet of chunk i (row lr of the tile, run i / NM) in place of the raw chunk: gg_wk_kernel's produce */
    auto produce = [&](int i, int lr) {
        if constexpr (PRO > 0) {
            uint16_t hb[8];
            if constexpr (PRO == 1) {
                const int r = i / NM;
                const float sc = s_sc[lr];
                const float gv[8] = { gq[r][0].x, gq[r][0].y, gq[r][0].z, gq[r][0].w, gq[r][1].x, gq[r][1].y, gq[r][1].z, gq[r][1].w };
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float x = (t & 1) ? bf16w_hi(xr[i][t >> 1]) : bf16w_lo(xr[i][t >> 1]);
                    hb[t] = f32_to_bf16(x * sc * (gv[t] + A.wadd) * A.mult);
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float gg = fminf((t & 1) ? bf16w_hi(xr[i][t >> 1]) : bf16w_lo(xr[i][t >> 1]), A.limit);
                    const float uu = fminf(fmaxf((t & 1) ? bf16w_hi(xu[i][t >> 1]) : bf16w_lo(xu[i][t >> 1]), -A.limit), A.limit);
                    hb[t] = f32_to_bf16((gg / (1.0f + expf(-gg))) * uu);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) xr[i][q] = (uint32_t)hb[2 * q] | ((uint32_t)hb[2 * q + 1] << 16);
        }
    };
    auto xstore = [&]() {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            if constexpr (PRO > 0) {
                const int run = i / NM, row = (i % NM) * 16 + (tid >> 4);   /* the chunk's run and tile row */
                const int lr = min(row, r1 - r0 - 1);
                produce(i, lr);
                if (hw && row < r1 - r0) {   /* a live row's octet to h (a re-staged last slab writes the same bytes again) */
                    const int k = run * SW * kWmS + xt * kWmS + (tid & 15) * 8;
                    uint16_t* d = A.h + (long long)(r0 + row) * A.h_ld + k;
                    if (A.h_al) {
                        *(r4d_u32x4*)(void*)d = xr[i];
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            d[2 * q] = (uint16_t)(xr[i][q] & 0xffffu);
                            d[2 * q + 1] = (uint16_t)(xr[i][q] >> 16);
                        }
                    }
                }
            }
            *(r4d_u32x4*)(void*)(Xs + xdo[i]) = xr[i];
            if constexpr (W::XG > 0 && !XS) {
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
                if constexpr (W::XG == 32)
                    sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
                Xg[xgo[i]] = W::XGK * sm;
            }
        }
        if constexpr (XS) {
#pragma unroll
            for (int i = 0; i < NXG; ++i)
                if (XGE % 256 == 0 || 256 * i + tid < XGE) Xg[256 * i + tid] = gs[i];
        }
    };
    const uint16_t* xa = Xs + (kp * BMr + c16) * kWmXP;
    const float* xgl = Xg + kp * BMr + 8 * h;
    gg_v8f acc[NM][NT], tot[NM][NT];
#pragma unroll
    for (int m = 0; m < NM; ++m)
#pragma unroll
        for (int j = 0; j < NT; ++j) { acc[m][j] = (gg_v8f)(0.0f); tot[m][j] = (gg_v8f)(0.0f); }
    uint32_t rE[2][NT][W::RAW], rR[NT][W::RAW];
    uint32_t rF[DP == 2 ? 3 : 1][NT][W::RAW];   /* DP 2: the ring (slab t in set t % 3) */
    xload(0);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (DP == 2) {
            W::load(wr[nt], sb, h, rF[0][nt]);
            W::load(wr[nt], sb + (1 < SW ? 1 : SW - 1), h, rF[1][nt]);
            if constexpr ((AB & 1) != 0) {
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rF[2][nt][k] = rF[0][nt][k];
            }
        } else {
            uint32_t t[W::RAW];
            W::load(wr[nt], sb, h, t);
#pragma unroll
            for (int k = 0; k < W::RAW; ++k) {
                if ((W::EARLY >> k) & 1u) rE[0][nt][k] = t[k];
                else rR[nt][k] = t[k];
            }
        }
    }
    /* Lever FPH (DRAFTER track 23.11.2026 round 139): PRO 1's norm prologue issued HERE, after the K loop's first x chunks and
     * weight slab are requested (G2, gg_wk3_kernel): their DRAM / L2 round trips run under the prologue's column steps instead of
     * after them. The same loads, values and arithmetic in another issue order (rule A); produce() reads s_sc only from xstore on. */
    if constexpr (PRO == 1) {
        const int mc = r1 - r0;
        if (A.fpp) gg_fold_norm_rows<16 * NM>(A.x[0], A.x_ld[0], r0, mc, A.K, wave, lane, s_ws);   /* lever FPP: the block's rows in one round (r33c: NM 2 q6_K 34.2 -> 33.5 us vs rounds of 16) */
        else
        for (int pv = wave; pv < mc * 8; pv += 8) {
            const int m = pv >> 3, vw = pv & 7;
            const uint16_t* xr0 = A.x[0] + (long long)(r0 + m) * A.x_ld[0];
            float ss = 0.0f;
            for (int c = vw * 32 + lane; c < A.K; c += 256) {
                const float v = bf16_to_f32(xr0[c]);
                ss += v * v;
            }
            ss = r4d_wave_sum(ss);
            if (lane == 0) s_ws[m][vw] = ss;
        }
        lds_barrier();
        if (tid < mc) {
            float tt = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tt += s_ws[tid][w];
            for (int w = 8; w < A.nw; ++w) tt += 0.0f;
            s_sc[tid] = rsqrtf(tt / (float)A.K + A.eps);
        }
        lds_barrier();
    }
    xstore();
    xload(1 < SW ? 1 : SW - 1);
    r4d_u32x4 bf[2][NT];
    Pf pf[NT];
    lds_barrier();
    {
        uint32_t rc[NT][W::RAW];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < W::RAW; ++k)
                rc[nt][k] = DP == 2 ? rF[0][nt][k] : ((W::EARLY >> k) & 1u) ? rE[0][nt][k] : rR[nt][k];
        if constexpr (W::PIPE) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) bf[0][nt] = W::template bfrag<0>(rc[nt], h, pf[nt], sb);
        }
    }
    int pleft = SP, pgp = 0;   /* slabs left in the wave's current part; the part's index within the run */
    auto slab = [&](auto pc, auto cc, int t) {
        constexpr int PB = decltype(pc)::value, RS = decltype(cc)::value;   /* DP 2: slab t's ring set */
        const int s = sb + t;
        uint32_t rc[NT][W::RAW];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int k = 0; k < W::RAW; ++k)
                rc[nt][k] = DP == 2 ? rF[RS][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
        if constexpr ((AB & 64) != 0) {   /* round 42: the reused words vary a slab (no hoisting of their decode out of the slab loop) */
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] ^= (uint32_t)t;
        }
        const int sn = t + 1 < SW ? s + 1 : s;
        if constexpr ((AB & 1) != 0) {
        } else if constexpr (DP == 2) {   /* slab t + 2 into the set slab t - 1 held */
            const int s2 = sb + (t + 2 < SW ? t + 2 : SW - 1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) W::load(wr[nt], s2, h, rF[(RS + 2) % 3][nt]);
        } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t tw[W::RAW];
                W::load(wr[nt], sn, h, tw);
#pragma unroll
                for (int k = 0; k < W::RAW; ++k)
                    if ((W::EARLY >> k) & 1u) rE[PB ^ 1][nt][k] = tw[k];
            }
        }
        if constexpr ((AB & 4) != 0) {   /* ablation: no math -- the slab's raw words folded into one value (their loads stay) */
            uint32_t xw = 0;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) xw ^= rc[nt][k];
            acc[0][0][0] += __uint_as_float(xw & 0x3fffffffu);
            if constexpr (W::ROLL && DP == 1 && (AB & 1) == 0)
                gg_for<8>([&](auto jc) {
                    constexpr int J = decltype(jc)::value;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
                });
        } else {
        gg_v8f P[NM][NT];
        r4d_u32x4 af[2][NM];
        gg_v8f ci[NM];
#pragma unroll
        for (int mt = 0; mt < NM; ++mt) {
            af[0][mt] = *(const r4d_u32x4*)(const void*)(xa + mt * 16 * kWmXP + W::xoff(0, h));
            if constexpr (W::CINIT && W::PIPE) ci[mt] = *(const gg_v8f*)(const void*)(xgl + mt * 16);
        }
        gg_for<8>([&](auto jc) {
            constexpr int J = decltype(jc)::value, C = J & 1;
            if constexpr (!W::PIPE) {
                if constexpr (J < 7 && !(HS && J == 3)) {   /* HSS: step 4's A fragment (half 1) after step 3's barrier */
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xa + mt * 16 * kWmXP + W::xoff(J + 1, h));
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if constexpr ((AB & 16) != 0) {   /* round 42 ablation: no B decode (the raw words as the fragment) */
                        r4d_u32x4 b;
#pragma unroll
                        for (int w = 0; w < 4; ++w) b[w] = rc[nt][(4 * J + w) % W::RAW];
                        bf[C][nt] = b;
                    } else bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
                }
            } else if constexpr (J < 7) {
                if constexpr (!(HS && J == 3)) {   /* HSS: step 4's A fragment (half 1) after step 3's barrier */
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xa + mt * 16 * kWmXP + W::xoff(J + 1, h));
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) W::template pre<J + 1>(rc[nt], h, gg_smem, pf[nt]);
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int k = 0; k < W::RAW; ++k)
                        rc[nt][k] = DP == 2 ? rF[(RS + 1) % 3][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB ^ 1][nt][k] : rR[nt][k];
                    W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
                }
            }
            gg_v8f g8[NM];
            if constexpr (W::MINS && W::PIPE && J % W::SPG == W::SPG - 1) {
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) g8[mt] = *(const gg_v8f*)(const void*)(xgl + (J * 16 / W::XG) * BM + mt * 16);
            }
#pragma unroll
            for (int mt = 0; mt < NM; ++mt) {
                if constexpr (J % W::SPG == 0) {
                    gg_v8f c0 = (gg_v8f)(0.0f);
                    if constexpr (W::CINIT && W::PIPE) c0 = ci[mt];
                    else if constexpr (W::CINIT && (AB & 32) == 0) c0 = *(const gg_v8f*)(const void*)(xgl + (J * 16 / W::XG) * BM + mt * 16);   /* AB 32 (round 42): no C init */
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], c0);
                } else {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], P[mt][nt]);
                }
            }
            if constexpr (W::CINIT && W::PIPE && J < 7 && (J + 1) % W::SPG == 0) {
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) ci[mt] = *(const gg_v8f*)(const void*)(xgl + ((J + 1) * 16 / W::XG) * BM + mt * 16);
            }
            if constexpr (W::PIPE) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) bf[C ^ 1][nt] = W::template bfrag<(J + 1) & 7>(rc[nt], h, pf[nt], J < 7 ? s : sn);
            }
            if constexpr (J % W::SPG == W::SPG - 1) {
                float sc[NT], mn[NT];
                if constexpr (J < 7 || !W::PIPE) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        sc[nt] = W::scale(rc[nt], J / W::SPG, s);
                        if constexpr (W::MINS) mn[nt] = W::mins(rc[nt], J / W::SPG, s);
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        uint32_t ro[W::RAW];
#pragma unroll
                        for (int k = 0; k < W::RAW; ++k) ro[k] = DP == 2 ? rF[RS][nt][k] : ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
                        sc[nt] = W::scale(ro, J / W::SPG, s);
                        if constexpr (W::MINS) mn[nt] = W::mins(ro, J / W::SPG, s);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    if constexpr (W::MINS && !W::PIPE) g8[mt] = *(const gg_v8f*)(const void*)(xgl + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            if constexpr ((AB & 8) != 0) { if (q != 0) continue; }   /* round 42 ablation: the scale fma on 1 of 8 */
                            acc[mt][nt][q] = __builtin_fmaf(P[mt][nt][q], sc[nt], acc[mt][nt][q]);
                            if constexpr (W::MINS) acc[mt][nt][q] = __builtin_fmaf(g8[mt][q], mn[nt], acc[mt][nt][q]);
                        }
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) gg_pin8(acc[mt][nt]);
                }
            }
            if constexpr (W::ROLL && DP == 1 && (AB & 1) == 0) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (HS && J == 3) {
                /* lever HSS: every wave done with half 0 of slab t -> half 0 of slab t + 1 in, slab t + 2's half-0 loads. Past this
                 * barrier every wave has also stored its half 1 of slab t (after the previous slab's step-7 barrier), so step 4's A
                 * fragment is read here, not a step ahead (r195a: read before it, a fast wave raced a slow wave's half-1 store) */
                lds_barrier();
                if (t + 1 < SW) gg_hss_store<NX, W>(0, tid, xr, xdo, xgo, Xs, Xg);
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xa + mt * 16 * kWmXP + W::xoff(J + 1, h));
                if (t + 2 < SW) gg_hss_load<NX>(0, t + 2, tid, xr, xsrc);
                __builtin_amdgcn_sched_barrier(0);
            }
        });
        }   /* AB 4 */
        /* the one buffer: every wave done reading slab t, then slab t + 1 in, then slab t + 2's loads */
        if constexpr (HS) {   /* lever HSS: the same for half 1; half 0 of slab t + 1 is in since before this barrier */
            lds_barrier();
            if (t + 1 < SW) gg_hss_store<NX, W>(1, tid, xr, xdo, xgo, Xs, Xg);
            if (t + 2 < SW) gg_hss_load<NX>(1, t + 2, tid, xr, xsrc);
        } else if constexpr ((AB & 2) == 0) {
            lds_barrier();
            xstore();
            lds_barrier();
            xload(t + 2 < SW ? t + 2 : SW - 1);
        }
        /* a part ends with this slab: run 0 folds it into its total; a later run's first part goes to hold (= tot here) */
        if (--pleft == 0) {
            pleft = SP;
            const int gp = pgp++;
            if (gp == 0 || kp == 0) {
#pragma unroll
                for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) tot[mt][nt][q] = gp == 0 ? acc[mt][nt][q] : tot[mt][nt][q] + acc[mt][nt][q];
                        gg_pin8(tot[mt][nt]);
                    }
#pragma unroll
                for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) acc[mt][nt] = (gg_v8f)(0.0f);
            }
            /* a later run's second part stays in acc */
        }
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    int t = 0;
    if constexpr (DP == 2) {
        for (; t + 2 < SW; t += 3) {
            slab(I0{}, I0{}, t);
            slab(I1{}, I1{}, t + 1);
            slab(I0{}, I2{}, t + 2);
        }
        if (t < SW) slab(I0{}, I0{}, t);
        if (t + 1 < SW) slab(I1{}, I1{}, t + 1);
    } else {
        for (; t + 1 < SW; t += 2) {
            slab(I0{}, I0{}, t);
            slab(I1{}, I0{}, t + 1);
        }
        if (t < SW) slab(I0{}, I0{}, t);
    }
    if constexpr (KP > 1) {
        /* the later runs' partials (part kp PPW: tot, part kp PPW + 1: acc) over the staging region, then run 0 folds in order */
        lds_barrier();
        if (kp != 0) {
            float* pp0 = Pp + ((((kp - 1) * PPW) * NS + ns) * 32 + lane) * (NM * NT * 8);
#pragma unroll
            for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) *(gg_v8f*)(void*)(pp0 + (mt * NT + nt) * 8) = tot[mt][nt];
            if (PPW == 2) {
                float* pp1 = Pp + ((((kp - 1) * PPW + 1) * NS + ns) * 32 + lane) * (NM * NT * 8);
#pragma unroll
                for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) *(gg_v8f*)(void*)(pp1 + (mt * NT + nt) * 8) = acc[mt][nt];
            }
        }
        lds_barrier();
        if (kp != 0) return;
        for (int g = 0; g < (KP - 1) * PPW; ++g) {
            const float* pp = Pp + ((g * NS + ns) * 32 + lane) * (NM * NT * 8);
#pragma unroll
            for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const gg_v8f a = *(const gg_v8f*)(const void*)(pp + (mt * NT + nt) * 8);
#pragma unroll
                    for (int q = 0; q < 8; ++q) tot[mt][nt][q] = tot[mt][nt][q] + a[q];
                }
        }
    }
#pragma unroll
    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n = n0 + (ns * NT + nt) * 16 + c16;
            if (n >= N) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int row = r0 + mt * 16 + 8 * h + q;
                if (row >= r1) continue;
                gg_put((OT*)A.y[mi] + (long long)row * A.y_ld[mi] + n, tot[mt][nt][q]);
            }
        }
    wtl.done(A.tl != 0);
}

template <int T>
constexpr unsigned gg_wk_lds(int kp, int P, bool wl = false) {
    if (wl)   /* a region a wave, single-buffered */
        return (unsigned)(8 * (16 * kWmXP * 2 + (Wq<T>::XG > 0 ? (kWmS / Wq<T>::XG) * 16 * 4 : 0)) +
                          (kp > 1 ? (P - P / kp) * (8 / kp) * 32 * 64 : 0));
    return (unsigned)(2 * 16 * kp * kWmXP * 2 + (Wq<T>::XG > 0 ? 2 * (kWmS / Wq<T>::XG) * 16 * kp * 4 : 0) +
                      (kp > 1 ? (P - P / kp) * (8 / kp) * 32 * 64 : 0));
}
template <int T, int CI = 0>
/* il (lever Q6IL, round 44): the weight is the stored tile-interleaved q6_K (type q6_K_il16b): only the IL-B instances (template AB
 * 384: Wq6Il2 + the tile pointers), never the native-row kernels; a geometry without one declines (the caller's IL fallback runs).
 * CI (lever CIF, round 196): 512 = q6_K's chain-init-free instances (AB bit 512) of every served geometry, no bench ablation; 0 = today. */
int gg_launch_wk_t(RadStream s, int code, int kp, bool f32out, int pro, const GgWkArgs& A, dim3 grid, int abo = -1, bool il = false) {
    static_assert(CI == 0 || (CI == 512 && T == GG_Q6_K), "gg_launch_wk_t: CIF is q6_K's");
    /* (Q6IL / Q8IL / Q5IL: every type with a tile-interleaved form) */
    const bool wl = (code & 262144) != 0;
    const bool dp2 = (code & 8388608) != 0 && !wl;   /* bit 23: DP 2 (two slabs of raw words in flight; block staging only) */
    const unsigned lds = (code & 128) ? 65536u : gg_wk_lds<T>(kp, A.P, wl);
    if constexpr (T == GG_Q8_0) {   /* lever Q8IL (round 44): the tile-interleaved q8_0 (Wq8Il) in the stock q8_0 G1 sets, bf16 only */
        if (il) {
            if (f32out) return R4D_WK_DECLINE;
            if (pro) {   /* the stock fold sets: PRO 1 / 2 DP 1, PRO 2 DP 2 (q8_0 has no PRO 1 DP 2) */
#define GG_WK_FIL8(KPV, WLV, PV, DPV)                                                                               \
                if (kp == KPV && wl == WLV && pro == PV && dp2 == (DPV == 2)) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, uint16_t, PV, DPV, 384>), grid, dim3(256), lds, A);
                if (dp2) {
                    GG_WK_FIL8(1, false, 2, 2) GG_WK_FIL8(2, false, 2, 2) GG_WK_FIL8(4, false, 2, 2)
                    return R4D_WK_DECLINE;
                }
                GG_WK_FIL8(1, false, 1, 1) GG_WK_FIL8(2, false, 1, 1) GG_WK_FIL8(1, true, 1, 1) GG_WK_FIL8(2, true, 1, 1)
                GG_WK_FIL8(1, false, 2, 1) GG_WK_FIL8(2, false, 2, 1) GG_WK_FIL8(4, false, 2, 1) GG_WK_FIL8(1, true, 2, 1) GG_WK_FIL8(2, true, 2, 1)
                GG_WK_FIL8(4, true, 2, 1)
#undef GG_WK_FIL8
                return R4D_WK_DECLINE;
            }
            if (dp2) {
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                return R4D_WK_DECLINE;
            }
            if (wl) {
                if (kp == 8) return R4D_EMIT(s, (gg_wk_kernel<T, 8, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                return R4D_WK_DECLINE;
            }
            if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            return R4D_WK_DECLINE;
        }
    }
    if constexpr (T == GG_Q5_K) {   /* lever Q5IL (round 45): the tile-interleaved q5_K (Wq5Il) in the stock q5_K G1 sets, bf16 only */
        if (il) {
            if (f32out) return R4D_WK_DECLINE;
#define GG_WK_FIL5(KPV, WLV, PV, DPV)                                                                               \
            if (kp == KPV && wl == WLV && pro == PV && dp2 == (DPV == 2)) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, uint16_t, PV, DPV, 384>), grid, dim3(256), lds, A);
            if (pro) {   /* the stock fold sets: PRO 1 DP 2 at KP 1 / 2; PRO 1 / 2 DP 1 */
                if (dp2) {
                    GG_WK_FIL5(1, false, 1, 2) GG_WK_FIL5(2, false, 1, 2)
                    return R4D_WK_DECLINE;
                }
                GG_WK_FIL5(1, false, 1, 1) GG_WK_FIL5(2, false, 1, 1) GG_WK_FIL5(1, true, 1, 1) GG_WK_FIL5(2, true, 1, 1)
                GG_WK_FIL5(1, false, 2, 1) GG_WK_FIL5(2, false, 2, 1) GG_WK_FIL5(4, false, 2, 1) GG_WK_FIL5(1, true, 2, 1) GG_WK_FIL5(2, true, 2, 1)
                GG_WK_FIL5(4, true, 2, 1)
                return R4D_WK_DECLINE;
            }
#undef GG_WK_FIL5
            if (dp2) {
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 2, 384>), grid, dim3(256), lds, A);
                return R4D_WK_DECLINE;
            }
            if (wl) {
                if (kp == 8) return R4D_EMIT(s, (gg_wk_kernel<T, 8, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, true, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
                return R4D_WK_DECLINE;
            }
            if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 1, 384>), grid, dim3(256), lds, A);
            return R4D_WK_DECLINE;
        }
    }
    if (pro) {   /* the folds (bf16 out): the (KP, WL) their K allows (q_b K 1280: P 2; shexp down 768 / 512: P 2 / 4) */
        if (f32out) return R4D_WK_DECLINE;
        if constexpr (T == GG_Q6_K) {   /* round 43 bench: the folds on IL-B (R4D_WK3_AB 384) */
            static const int abf = [] { const char* e = std::getenv("R4D_WK3_AB"); return e ? std::atoi(e) : 0; }();
            if (il || (!CI && (abo >= 0 ? abo : abf) == 384)) {
#define GG_WK_FIL(KPV, WLV, PV, DPV)                                                                                \
                if (kp == KPV && wl == WLV && pro == PV && dp2 == (DPV == 2)) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, uint16_t, PV, DPV, 384 | CI>), grid, dim3(256), lds, A);
                GG_WK_FIL(1, false, 1, 1) GG_WK_FIL(2, false, 1, 1) GG_WK_FIL(1, true, 1, 1) GG_WK_FIL(2, true, 1, 1)
                GG_WK_FIL(1, false, 2, 1) GG_WK_FIL(2, false, 2, 1) GG_WK_FIL(4, false, 2, 1) GG_WK_FIL(1, true, 2, 1) GG_WK_FIL(2, true, 2, 1)
                GG_WK_FIL(4, true, 2, 1) GG_WK_FIL(1, false, 1, 2) GG_WK_FIL(2, false, 1, 2) GG_WK_FIL(1, false, 2, 2) GG_WK_FIL(2, false, 2, 2)
                GG_WK_FIL(4, false, 2, 2)
#undef GG_WK_FIL
                return R4D_WK_DECLINE;
            }
        }
#define GG_WK_F(KPV, WLV, PV)                                                                                     \
        if (kp == KPV && wl == WLV && pro == PV) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, uint16_t, PV, 1, CI>), grid, dim3(256), lds, A);
#define GG_WK_F2(KPV, PV)                                                                                         \
        if (kp == KPV && pro == PV) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, uint16_t, PV, 2, CI>), grid, dim3(256), lds, A);
        if (dp2) {
            if constexpr (T != GG_Q8_0) { GG_WK_F2(1, 1) GG_WK_F2(2, 1) }
            if constexpr (T != GG_Q5_K) { GG_WK_F2(1, 2) GG_WK_F2(2, 2) GG_WK_F2(4, 2) }
            return R4D_WK_DECLINE;
        }
        GG_WK_F(1, false, 1) GG_WK_F(2, false, 1) GG_WK_F(1, true, 1) GG_WK_F(2, true, 1)
        GG_WK_F(1, false, 2) GG_WK_F(2, false, 2) GG_WK_F(4, false, 2) GG_WK_F(1, true, 2) GG_WK_F(2, true, 2) GG_WK_F(4, true, 2)
#undef GG_WK_F
#undef GG_WK_F2
        return R4D_WK_DECLINE;
    }
    /* DRAFTER round 43 bench (env R4D_WK3_AB 128 IL-A / 384 IL-B, q6_K, no fold): G1 on the tile-interleaved copy (r4d_gg_wk_run swaps
     * the weight pointers); the forms the decode band serves: WL KP 1 / 2 / 4 / 8 (f32 + bf16), block staging KP 1 / 2 / 4 DP 1 bf16 + DP 2 */
    static const int ab0 = [] { const char* e = std::getenv("R4D_WK3_AB"); return e ? std::atoi(e) : 0; }();
    const int ab = CI ? 0 : abo >= 0 ? abo : ab0;   /* round 43: the IL byte check's stock launch passes 0; CIF: no bench ablation */
    if constexpr (T == GG_Q6_K) {
        if ((il || ab == 128 || ab == 384) && !pro) {
#define GG_WK_IL(ABV)                                                                                                            \
            if (dp2) {                                                                                                           \
                if (kp == 1 && !f32out) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 2, ABV>), grid, dim3(256), lds, A); \
                if (kp == 2 && !f32out) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 2, ABV>), grid, dim3(256), lds, A); \
                if (kp == 4 && !f32out) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 2, ABV>), grid, dim3(256), lds, A); \
                return R4D_WK_DECLINE;                                                                                           \
            }                                                                                                                    \
            if (wl) {                                                                                                            \
                if (f32out) {                                                                                                    \
                    if (kp == 8) return R4D_EMIT(s, (gg_wk_kernel<T, 8, true, float, 0, 1, ABV>), grid, dim3(256), lds, A);      \
                    if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, true, float, 0, 1, ABV>), grid, dim3(256), lds, A);      \
                    return R4D_WK_DECLINE;                                                                                       \
                }                                                                                                                \
                if (kp == 8) return R4D_EMIT(s, (gg_wk_kernel<T, 8, true, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);       \
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, true, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);       \
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, true, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);       \
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, true, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);       \
                return R4D_WK_DECLINE;                                                                                           \
            }                                                                                                                    \
            if (f32out) {                                                                                                        \
                if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, float, 0, 1, ABV>), grid, dim3(256), lds, A);         \
                if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, float, 0, 1, ABV>), grid, dim3(256), lds, A);         \
                if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, float, 0, 1, ABV>), grid, dim3(256), lds, A);         \
                return R4D_WK_DECLINE;                                                                                           \
            }                                                                                                                    \
            if (kp == 1) return R4D_EMIT(s, (gg_wk_kernel<T, 1, false, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);          \
            if (kp == 2) return R4D_EMIT(s, (gg_wk_kernel<T, 2, false, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);          \
            if (kp == 4) return R4D_EMIT(s, (gg_wk_kernel<T, 4, false, uint16_t, 0, 1, ABV>), grid, dim3(256), lds, A);          \
            return R4D_WK_DECLINE;
            if constexpr (CI == 0) { if (ab == 128 && !il) { GG_WK_IL(128) } }
            GG_WK_IL(384 | CI)
#undef GG_WK_IL
        }
    }
    if constexpr (CI == 0) if ((ab == 1 || ab == 3 || ab == 6) && !wl && !f32out) {   /* bench ablations: not in the CIF set */
#define GG_WK_AB(KPV, DPV)                                                                                          \
        if (kp == KPV && dp2 == (DPV == 2)) {                                                                       \
            if (ab == 1) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, uint16_t, 0, DPV, 1>), grid, dim3(256), lds, A); \
            if (ab == 3) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, uint16_t, 0, DPV, 3>), grid, dim3(256), lds, A); \
            return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, uint16_t, 0, DPV, 6>), grid, dim3(256), lds, A);           \
        }
        GG_WK_AB(1, 1) GG_WK_AB(2, 1) GG_WK_AB(4, 1)
        if constexpr (T == GG_Q6_K) { GG_WK_AB(1, 2) GG_WK_AB(2, 2) }
#undef GG_WK_AB
    }
    if (dp2) {
#define GG_WK_X2(KPV)                                                                                         \
        if (kp == KPV) {                                                                                      \
            if (f32out) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, float, 0, 2, CI>), grid, dim3(256), lds, A); \
            return R4D_EMIT(s, (gg_wk_kernel<T, KPV, false, uint16_t, 0, 2, CI>), grid, dim3(256), lds, A);          \
        }
        GG_WK_X2(1) GG_WK_X2(2) GG_WK_X2(4)
#undef GG_WK_X2
        return R4D_NO(RAD_E_SHAPE);
    }
#define GG_WK_X(KPV, WLV)                                                                              \
    if (kp == KPV && wl == WLV) {                                                                      \
        if (f32out) return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, float, 0, 1, CI>), grid, dim3(256), lds, A);   \
        return R4D_EMIT(s, (gg_wk_kernel<T, KPV, WLV, uint16_t, 0, 1, CI>), grid, dim3(256), lds, A);            \
    }
    GG_WK_X(1, false)
    GG_WK_X(2, false)
    GG_WK_X(4, false)
    GG_WK_X(1, true)
    GG_WK_X(2, true)
    GG_WK_X(4, true)
    GG_WK_X(8, true)
#undef GG_WK_X
    return R4D_NO(RAD_E_SHAPE);
}
/* 1 or 2 weights (nm) of one type at one K over the same M rows under the launch code `code` (g_gg_wk's bits: the bench
 * pin's value, or kWmkCode for the engine's lever WMK); R4D_WK_DECLINE when the form does not take the call. fo (nm 1
 * only): a fold's producer in the staging (lever WMK's folds a / e); a fold it declines runs as its two launches, the
 * same bytes. */

}  // namespace

/* Lever HSS (DRAFTER track 24.11.2026 round 195): G2's half-slab staging (gg_wk3_kernel AB bit 1024) on the tile-interleaved weights
 * (the served IL-B forms), no fold, at the G2 geometries the engine's ds41_wmk 19 serves at 17..48 rows: KP 4 / 1 at NM 3 / 2, NT 1,
 * DP 1 (+ KP 1 NM 2 DP 2: q_b), and the q6_K head's f32 KP 1 (NM 3 NT 2 / NM 2 NT 1); any other geometry takes the stock IL instance.
 * A MASK of call classes (r195a: the gain depends on the geometry): 1 = q5_K / q6_K at KP 4 (NM 3 / 2: the pairs, o_a), 2 = q5_K /
 * q6_K at KP 1 NM 2 (o_b, engram_kv, q_b DP 2, the head at 17..32), 4 = q5_K / q6_K at KP 1 NM 3 (engram_kv, q_b, the head NT 2 at
 * 33..48), 8 = every q8_0 form. Set by fn4 ds41_wmk + 100 x mask (e.g. 119 = mode 19's codes + class 1; reads back as given), or at
 * load by RADIANCE_DS41_HSS / R4D_WK3_HSS = the mask (0..15) while no switch value has been set. The same bytes as the stock staging
 * (rule A). */
std::atomic<int> g_wk3_hss{-1};
int r4d_gg_wk3_hss_get() {
    int v = g_wk3_hss.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_DS41_HSS");
        if (!e) e = std::getenv("R4D_WK3_HSS");
        int unread = -1;
        const int a = e ? std::atoi(e) : 0, want = a >= 0 && a <= 15 ? a : 0;
        if (g_wk3_hss.compare_exchange_strong(unread, want) && want)
            std::fprintf(stderr, "radiance: libr4d: lever HSS (G2 half-slab staging on the tile-interleaved weights) classes %d on from load\n", want);
        v = g_wk3_hss.load(std::memory_order_relaxed);
    }
    return v;
}
void r4d_gg_wk3_hss_set(int mask) { g_wk3_hss.store(mask >= 0 && mask <= 15 ? mask : 0, std::memory_order_relaxed); }
/* Lever CIF (DRAFTER track 25.11.2026 round 196; COORD 22:43: built as a switch, OFF by default): every q6_K part-order launch --
 * G1 / G2 (gg_wk_kernel / gg_wk3_kernel, folds PRO 1 / 2, DP 2, the HSS staging, the f32 head) and the prefill rows (gg_pf_kernel's
 * form 326 / the IL form) on native or tile-interleaved weights -- in the chain-init-free decode Wq6Cif (template AB bit 512, FI bit
 * 32): the WMMA sees q6 - 32, every chain starts at +0.0f, no staged group sums. RULE B (a reference change: each 16-value group's
 * f32 WMMA sum rounds another way); one part order at every row count under the switch (a row's bytes do not depend on M, the
 * launch code, its tile or the weight layout). Set by fn4 ds41_wmk + 10000 (e.g. 10119 = mode 19 + HSS class 1 + CIF; reads back
 * as given), or at load by RADIANCE_DS41_CIF=1 while no switch value has been set. Bench: R4D_CIF_PIN=0 / 1 overrides both. Unset /
 * 0: today's instances and bytes. */
std::atomic<int> g_wk_cif{-1};
int r4d_gg_wk_cif_get() {
    static const int pin = [] { const char* e = std::getenv("R4D_CIF_PIN"); return e && (e[0] == '0' || e[0] == '1') && !e[1] ? e[0] - '0' : -1; }();
    if (pin >= 0) return pin;
    int v = g_wk_cif.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("RADIANCE_DS41_CIF");
        int unread = -1;
        const int want = e && e[0] == '1' && !e[1] ? 1 : 0;
        if (g_wk_cif.compare_exchange_strong(unread, want) && want)
            std::fprintf(stderr, "radiance: libr4d: lever CIF (q6_K without the chain init, RULE B) on from load\n");
        v = g_wk_cif.load(std::memory_order_relaxed);
    }
    return v;
}
void r4d_gg_wk_cif_set(int on) { g_wk_cif.store(on == 1 ? 1 : 0, std::memory_order_relaxed); }
/* Which weights take CIF (round 196, r196b / r196c on xeon GPU1, IL us a call): every q6_K weight of K >= 1024 -- the shared expert's down
 * (fold e, K 768 / 512) keeps the stock decode (CIF +7..+13 % there at 1..48 rows: the decode is its cost, no chain init to save at that K).
 * A weight's K never changes, so each weight runs ONE arithmetic at every row count either way (batch invariance holds per weight). */
bool r4d_gg_wk_cif_for(int ty, long long K) { return ty == GG_Q6_K && K >= 1024 && r4d_gg_wk_cif_get() > 0; }

/* G2's launch (code bit 21, M 17..48, no fold): NM = ceil(M / 16) row tiles in one block row, KP = P / 2 (a run owns <= 2 parts),
 * NT = 2 column tiles a wave at NM 2 where the partials fit 64 KiB (they reuse the staging), else 1 (NM 3; bit 22: always 1). */
/* Lever DHX's XGS (DRAFTER track 28.11.2026 round 278, bench): q6_K's chain-init group sums of x [M, K] once a call -- out[a ld + m]
 * = XGK x (s0 + s1), s0 / s1 the two 8-value chunks of group a (values 16 a .. 16 a + 15 of row m) summed as gg_wk3_kernel's xstore
 * sums a staged chunk (from +0.0f, (lo + hi) a word in order) and folded as its DPP add folds them (the even lane's own chunk first):
 * the same f32 the stock staging stores in LDS. */
__global__ __launch_bounds__(256) void gg_xgs_kernel(const uint16_t* x, long long x_ld, int M, int ng, float* out, int ld) { R4D_IKA_ENTRY();
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= ng * M) return;
    const int m = idx % M, a = idx / M;
    const uint16_t* p = x + (long long)m * x_ld + 16LL * a;
    const r4d_u32x4 c0 = *(gg_gu128)(const void*)p, c1 = *(gg_gu128)(const void*)(p + 8);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) s0 += bf16w_lo(c0[k]) + bf16w_hi(c0[k]);
#pragma unroll
    for (int k = 0; k < 4; ++k) s1 += bf16w_lo(c1[k]) + bf16w_hi(c1[k]);
    s0 += s1;
    out[(long long)a * ld + m] = Wq<GG_Q6_K>::XGK * s0;
}
template <int T, int CI = 0>   /* CI 512 (lever CIF, round 196): q6_K's chain-init-free instances (AB bit 512), no bench ablation */
static int gg_launch_wk3_t(RadStream s, int kp, int nmt, int nt, bool f32out, int pro, bool dp2, const GgWkArgs& A, dim3 grid,
                           unsigned lds, int abo = -1, bool il = false, bool hs = false, bool xs = false) {   /* abo 0 (round 42 bench): the stock kernel whatever R4D_WK3_AB says */
    static_assert(CI == 0 || (CI == 512 && T == GG_Q6_K), "gg_launch_wk3_t: CIF is q6_K's");
    /* lever DHX's XGS (round 278, bench): the q6_K IL-B instances whose group sums come from A.xgs (AB 2048); no instance -> decline */
    if (xs) {
        if constexpr (T == GG_Q6_K && CI == 0) {
            if (!il || pro || f32out || hs) return R4D_WK_DECLINE;
#define GG_WK3_XGS(KPV, NMV, NTV, DPV)                                                                                   \
            if (kp == KPV && nmt == NMV && nt == NTV && (DPV == 2) == dp2)                                                \
                return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, 0, DPV, 384 | 2048>), grid, dim3(256), lds, A);
            GG_WK3_XGS(4, 3, 1, 1) GG_WK3_XGS(4, 2, 1, 1) GG_WK3_XGS(4, 3, 1, 2) GG_WK3_XGS(4, 2, 1, 2)
            GG_WK3_XGS(4, 2, 2, 1) GG_WK3_XGS(4, 2, 2, 2) GG_WK3_XGS(2, 3, 1, 1) GG_WK3_XGS(2, 2, 1, 1)
            GG_WK3_XGS(1, 2, 1, 1) GG_WK3_XGS(1, 3, 1, 1) GG_WK3_XGS(1, 4, 1, 1) GG_WK3_XGS(1, 2, 1, 2) GG_WK3_XGS(1, 3, 1, 2)
            GG_WK3_XGS(1, 2, 2, 1) GG_WK3_XGS(1, 2, 2, 2)
#undef GG_WK3_XGS
        }
        return R4D_WK_DECLINE;
    }
    /* lever HSS (round 195): the half-slab instances of the IL-B forms (hs: il, no fold, the switch on) */
    if (hs && il && !pro) {
#define GG_WK3_HSI(KPV, NMV, NTV, DPV)                                                                                   \
        if (kp == KPV && nmt == NMV && nt == NTV && (DPV == 2) == dp2 && !f32out)                                         \
            return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, 0, DPV, 1408 | CI>), grid, dim3(256), lds, A);
        GG_WK3_HSI(4, 3, 1, 1) GG_WK3_HSI(4, 2, 1, 1) GG_WK3_HSI(1, 3, 1, 1) GG_WK3_HSI(1, 2, 1, 1) GG_WK3_HSI(1, 2, 1, 2)
#undef GG_WK3_HSI
        if constexpr (T == GG_Q6_K) {
            if (f32out && kp == 1 && nmt == 3 && nt == 2 && !dp2) return R4D_EMIT(s, (gg_wk3_kernel<T, 1, 3, 2, float, 0, 1, 1408 | CI>), grid, dim3(256), lds, A);
            if (f32out && kp == 1 && nmt == 2 && nt == 1 && !dp2) return R4D_EMIT(s, (gg_wk3_kernel<T, 1, 2, 1, float, 0, 1, 1408 | CI>), grid, dim3(256), lds, A);
        }
    }
    /* levers Q6IL / Q8IL / Q5IL: as gg_launch_wk_t's il */
    if constexpr (T == GG_Q8_0) {   /* lever Q8IL (round 44): the stock q8_0 G2 sets on Wq8Il, bf16 only (the folds: PRO 2 at DP 1, the stock rule) */
        if (il) {
            if (f32out) return R4D_WK_DECLINE;
#define GG_WK3_IL8(KPV, NMV, NTV, PV, DPV)                                                                              \
            if (kp == KPV && nmt == NMV && nt == NTV && pro == PV) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, PV, DPV, 384>), grid, dim3(256), lds, A);
            if (pro) {
                if (pro != 2) return R4D_WK_DECLINE;
                GG_WK3_IL8(1, 2, 2, 2, 1) GG_WK3_IL8(1, 3, 1, 2, 1) GG_WK3_IL8(1, 2, 1, 2, 1)
                GG_WK3_IL8(2, 2, 2, 2, 1) GG_WK3_IL8(2, 3, 1, 2, 1) GG_WK3_IL8(2, 2, 1, 2, 1)
                return R4D_WK_DECLINE;
            }
            if (dp2) {
                GG_WK3_IL8(1, 2, 2, 0, 2) GG_WK3_IL8(1, 3, 1, 0, 2) GG_WK3_IL8(1, 2, 1, 0, 2)
                GG_WK3_IL8(2, 2, 2, 0, 2) GG_WK3_IL8(2, 3, 1, 0, 2) GG_WK3_IL8(2, 2, 1, 0, 2)
                GG_WK3_IL8(4, 2, 2, 0, 2) GG_WK3_IL8(4, 3, 1, 0, 2) GG_WK3_IL8(4, 2, 1, 0, 2)
                return R4D_WK_DECLINE;
            }
            GG_WK3_IL8(1, 2, 2, 0, 1) GG_WK3_IL8(1, 3, 2, 0, 1) GG_WK3_IL8(1, 2, 1, 0, 1) GG_WK3_IL8(1, 3, 1, 0, 1) GG_WK3_IL8(1, 4, 1, 0, 1)
            GG_WK3_IL8(2, 2, 2, 0, 1) GG_WK3_IL8(2, 3, 2, 0, 1) GG_WK3_IL8(2, 2, 1, 0, 1) GG_WK3_IL8(2, 3, 1, 0, 1)
            GG_WK3_IL8(4, 2, 2, 0, 1) GG_WK3_IL8(4, 3, 2, 0, 1) GG_WK3_IL8(4, 2, 1, 0, 1) GG_WK3_IL8(4, 3, 1, 0, 1)
#undef GG_WK3_IL8
            return R4D_WK_DECLINE;
        }
    }

    if constexpr (T == GG_Q5_K) {   /* lever Q5IL (round 45): the stock q5_K G2 sets on Wq5Il, bf16 only (the folds: PRO 1 at DP 1, the stock rule) */
        if (il) {
            if (f32out) return R4D_WK_DECLINE;
#define GG_WK3_IL5(KPV, NMV, NTV, PV, DPV)                                                                              \
            if (kp == KPV && nmt == NMV && nt == NTV && pro == PV) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, PV, DPV, 384>), grid, dim3(256), lds, A);
            if (pro) {
                if (pro != 1) return R4D_WK_DECLINE;
                GG_WK3_IL5(1, 2, 2, 1, 1) GG_WK3_IL5(1, 3, 1, 1, 1) GG_WK3_IL5(1, 2, 1, 1, 1)
                return R4D_WK_DECLINE;
            }
            if (dp2) {
                GG_WK3_IL5(1, 2, 2, 0, 2) GG_WK3_IL5(1, 3, 1, 0, 2) GG_WK3_IL5(1, 2, 1, 0, 2)
                GG_WK3_IL5(2, 2, 2, 0, 2) GG_WK3_IL5(2, 3, 1, 0, 2) GG_WK3_IL5(2, 2, 1, 0, 2)
                GG_WK3_IL5(4, 2, 2, 0, 2) GG_WK3_IL5(4, 3, 1, 0, 2) GG_WK3_IL5(4, 2, 1, 0, 2)
                return R4D_WK_DECLINE;
            }
            GG_WK3_IL5(1, 2, 2, 0, 1) GG_WK3_IL5(1, 3, 2, 0, 1) GG_WK3_IL5(1, 2, 1, 0, 1) GG_WK3_IL5(1, 3, 1, 0, 1) GG_WK3_IL5(1, 4, 1, 0, 1)
            GG_WK3_IL5(2, 2, 2, 0, 1) GG_WK3_IL5(2, 3, 2, 0, 1) GG_WK3_IL5(2, 2, 1, 0, 1) GG_WK3_IL5(2, 3, 1, 0, 1)
            GG_WK3_IL5(4, 2, 2, 0, 1) GG_WK3_IL5(4, 3, 2, 0, 1) GG_WK3_IL5(4, 2, 1, 0, 1) GG_WK3_IL5(4, 3, 1, 0, 1)
#undef GG_WK3_IL5
            return R4D_WK_DECLINE;
        }
    }

    /* DRAFTER round 30 bench ablation (env R4D_WK3_AB = 1..7, read once; outputs not the part order): the drafter's q8_0 G2 combos
     * (DP 1, bf16) and the head's q6_K (KP 1, f32; DP 2 at NM 2 NT 2, DP 1 at NM 3 NT 1) */
    static const int ab0 = [] { const char* e = std::getenv("R4D_WK3_AB"); const int v = e ? std::atoi(e) : 0;
                                if (v) std::fprintf(stderr, "libr4d: gg_wk3 ABLATION %d (bench only)\n", v); return v; }();
    const int ab = CI ? 0 : ab0;   /* lever CIF: no bench ablation */
    if constexpr (CI == 0) if (abo >= 0 || il ? false : (ab > 0 && ab < 512 && !pro)) {
#define GG_WK3_AB(KPV, NMV, NTV, OTV, DPV)                                                                                \
        if (kp == KPV && nmt == NMV && nt == NTV && (DPV == 2) == dp2 && f32out == std::is_same<OTV, float>::value) {     \
            switch (ab) {                                                                                                  \
            case 1: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 1>), grid, dim3(256), lds, A);       \
            case 2: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 2>), grid, dim3(256), lds, A);       \
            case 3: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 3>), grid, dim3(256), lds, A);       \
            case 4: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 4>), grid, dim3(256), lds, A);       \
            case 6: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 6>), grid, dim3(256), lds, A);       \
            default: break;                                                                                                \
            }                                                                                                              \
        }
        if constexpr (T == GG_Q8_0) {
            GG_WK3_AB(4, 2, 1, uint16_t, 1) GG_WK3_AB(4, 3, 1, uint16_t, 1) GG_WK3_AB(1, 2, 1, uint16_t, 1) GG_WK3_AB(1, 3, 1, uint16_t, 1)
        }
        if constexpr (T == GG_Q6_K) { GG_WK3_AB(1, 2, 2, float, 2) GG_WK3_AB(1, 3, 1, float, 1) }
        /* round 42: the math by part (64 = the reused words vary a slab; 3|64 math only, + 8 scale fma 1 of 8, + 16 no B decode,
         * + 32 no C init, all three = the WMMAs and their A reads) at the head's HRS forms (NM 3 NT 2 / NM 2 NT 1, f32) and DG2's
         * q6_K pair form (KP 4 NM 3 NT 1, bf16) */
#define GG_WK3_AB2(KPV, NMV, NTV, OTV, DPV)                                                                               \
        if (kp == KPV && nmt == NMV && nt == NTV && (DPV == 2) == dp2 && f32out == std::is_same<OTV, float>::value) {     \
            switch (ab) {                                                                                                  \
            case 1: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 1>), grid, dim3(256), lds, A);       \
            case 3: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 3>), grid, dim3(256), lds, A);       \
            case 6: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 6>), grid, dim3(256), lds, A);       \
            case 67: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 67>), grid, dim3(256), lds, A);     \
            case 75: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 75>), grid, dim3(256), lds, A);     \
            case 83: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 83>), grid, dim3(256), lds, A);     \
            case 99: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 99>), grid, dim3(256), lds, A);     \
            case 123: return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 123>), grid, dim3(256), lds, A);   \
            case 128: if constexpr (T == GG_Q6_K) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 128>), grid, dim3(256), lds, A); break; \
            case 134: if constexpr (T == GG_Q6_K) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 134>), grid, dim3(256), lds, A); break; \
            case 384: if constexpr (T == GG_Q6_K) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 384>), grid, dim3(256), lds, A); break; \
            case 390: if constexpr (T == GG_Q6_K) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, OTV, 0, DPV, 390>), grid, dim3(256), lds, A); break; \
            default: break;                                                                                                \
            }                                                                                                              \
        }
        if constexpr (T == GG_Q6_K) { GG_WK3_AB2(1, 3, 2, float, 1) GG_WK3_AB2(1, 2, 1, float, 1) GG_WK3_AB2(4, 3, 1, uint16_t, 1) }
#undef GG_WK3_AB2
        if constexpr (T != GG_Q8_0) { GG_WK3_AB(1, 3, 1, uint16_t, 1) GG_WK3_AB(4, 3, 1, uint16_t, 1) GG_WK3_AB(4, 2, 1, uint16_t, 1) }   /* round 35: q_b's plain GEMM at 33..48 rows (52499524); DG2's G2 NT 1 (6362180) */
#undef GG_WK3_AB
    }
    /* DRAFTER round 43 bench: IL-B (R4D_WK3_AB 384) at EVERY geometry the launch below serves for q6_K (bf16; f32 at KP 1, the head's),
     * no fold; a geometry without an IL-B instance declines (never the stock kernel on the interleaved copy) */
    if constexpr (T == GG_Q6_K) {
        if ((il || (abo < 0 && ab == 384)) && !pro) {
#define GG_WK3_IL(KPV, NMV, NTV, DPV)                                                                                     \
            if (kp == KPV && nmt == NMV && nt == NTV && (DPV == 2) == dp2) {                                              \
                if (f32out) {                                                                                             \
                    if constexpr (KPV == 1) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, float, 0, DPV, 384 | CI>), grid, dim3(256), lds, A); \
                    return R4D_WK_DECLINE;                                                                                \
                }                                                                                                         \
                return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, 0, DPV, 384 | CI>), grid, dim3(256), lds, A);    \
            }
            GG_WK3_IL(1, 2, 2, 2) GG_WK3_IL(1, 3, 1, 2) GG_WK3_IL(1, 2, 1, 2)
            GG_WK3_IL(2, 2, 2, 2) GG_WK3_IL(2, 3, 1, 2) GG_WK3_IL(2, 2, 1, 2)
            GG_WK3_IL(4, 2, 2, 2) GG_WK3_IL(4, 3, 1, 2) GG_WK3_IL(4, 2, 1, 2)
            GG_WK3_IL(1, 2, 2, 1) GG_WK3_IL(1, 3, 2, 1) GG_WK3_IL(1, 2, 1, 1) GG_WK3_IL(1, 3, 1, 1) GG_WK3_IL(1, 4, 1, 1)
            GG_WK3_IL(2, 2, 2, 1) GG_WK3_IL(2, 3, 2, 1) GG_WK3_IL(2, 2, 1, 1) GG_WK3_IL(2, 3, 1, 1)
            GG_WK3_IL(4, 2, 2, 1) GG_WK3_IL(4, 3, 2, 1) GG_WK3_IL(4, 2, 1, 1) GG_WK3_IL(4, 3, 1, 1)
#undef GG_WK3_IL
            return R4D_WK_DECLINE;
        }
    }
    if (dp2 && !pro) {   /* bit 23: DP 2 (bench) at the (NM, NT) the launch picks: (2, 2), (3, 1), bit 22's (2, 1) */
#define GG_WK3_X2(KPV, NMV, NTV)                                                                                         \
        if (kp == KPV && nmt == NMV && nt == NTV) {                                                                       \
            if (f32out) {                                                                                                 \
                if constexpr (KPV == 4 || (KPV == 1 && T == GG_Q6_K)) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, float, 0, 2, CI>), grid, dim3(256), lds, A); \
                return R4D_WK_DECLINE;                                                                                    \
            }                                                                                                             \
            return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, 0, 2, CI>), grid, dim3(256), lds, A);               \
        }
        GG_WK3_X2(1, 2, 2) GG_WK3_X2(1, 3, 1) GG_WK3_X2(1, 2, 1)
        GG_WK3_X2(2, 2, 2) GG_WK3_X2(2, 3, 1) GG_WK3_X2(2, 2, 1)
        GG_WK3_X2(4, 2, 2) GG_WK3_X2(4, 3, 1) GG_WK3_X2(4, 2, 1)
#undef GG_WK3_X2
        return R4D_WK_DECLINE;
    }
    if (pro) {   /* the folds (bf16 out) at the K their shapes have: q_b K 1280 (P 2: KP 1, q5_K / q6_K), shexp down 768 / 512 (KP 1 / 2) */
        if (f32out) return R4D_WK_DECLINE;
        if constexpr (T == GG_Q6_K) {   /* round 43 bench: the folds on IL-B (R4D_WK3_AB 384) */
            if (il || (abo < 0 && ab == 384)) {
#define GG_WK3_FIL(KPV, NMV, NTV, PV)                                                                                   \
                if (kp == KPV && nmt == NMV && nt == NTV && pro == PV) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, PV, 1, 384 | CI>), grid, dim3(256), lds, A);   /* DP 1 whatever bit 23 says: the stock fold path's rule */
                GG_WK3_FIL(1, 2, 2, 1) GG_WK3_FIL(1, 3, 1, 1) GG_WK3_FIL(1, 2, 1, 1)
                GG_WK3_FIL(1, 2, 2, 2) GG_WK3_FIL(1, 3, 1, 2) GG_WK3_FIL(1, 2, 1, 2)
                GG_WK3_FIL(2, 2, 2, 2) GG_WK3_FIL(2, 3, 1, 2) GG_WK3_FIL(2, 2, 1, 2)
#undef GG_WK3_FIL
                return R4D_WK_DECLINE;
            }
        }
#define GG_WK3_F(KPV, NMV, NTV, PV)                                                                                     \
        if (kp == KPV && nmt == NMV && nt == NTV && pro == PV) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, PV, 1, CI>), grid, dim3(256), lds, A);
        if constexpr (T != GG_Q8_0) { GG_WK3_F(1, 2, 2, 1) GG_WK3_F(1, 3, 1, 1) GG_WK3_F(1, 2, 1, 1) }
        if constexpr (T != GG_Q5_K) {
            GG_WK3_F(1, 2, 2, 2) GG_WK3_F(1, 3, 1, 2) GG_WK3_F(1, 2, 1, 2)
            GG_WK3_F(2, 2, 2, 2) GG_WK3_F(2, 3, 1, 2) GG_WK3_F(2, 2, 1, 2)
        }
#undef GG_WK3_F
        return R4D_WK_DECLINE;
    }
#define GG_WK3_X(KPV, NMV, NTV)                                                                                       \
    if (kp == KPV && nmt == NMV && nt == NTV) {                                                                         \
        if (f32out) {   /* DRAFTER round 6 (bench): the head at KP 1 too (bit 24), q6_K only */                       \
            if constexpr (KPV == 4 || (KPV == 1 && T == GG_Q6_K)) return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, float, 0, 1, CI>), grid, dim3(256), lds, A); \
            return R4D_WK_DECLINE;                                                                                      \
        }                                                                                                               \
        return R4D_EMIT(s, (gg_wk3_kernel<T, KPV, NMV, NTV, uint16_t, 0, 1, CI>), grid, dim3(256), lds, A);                       \
    }
    GG_WK3_X(1, 2, 2) GG_WK3_X(1, 3, 2) GG_WK3_X(1, 2, 1) GG_WK3_X(1, 3, 1)
    GG_WK3_X(1, 4, 1)   /* tp8 loop D22 (bit 25, 49..64 rows): four row tiles at KP 1 (the head's WHG form under ds41_wmk 5) */
    GG_WK3_X(2, 2, 2) GG_WK3_X(2, 3, 2) GG_WK3_X(2, 2, 1) GG_WK3_X(2, 3, 1)
    GG_WK3_X(4, 2, 2) GG_WK3_X(4, 3, 2) GG_WK3_X(4, 2, 1) GG_WK3_X(4, 3, 1)
#undef GG_WK3_X
    return R4D_WK_DECLINE;
}
/* Round 42 / 43 bench (R4D_WK3_AB & 384, q6_K, no fold): the weights' tile-interleaved copies (IL-A 128 / IL-B 256), cached by pointer +
 * an 8 KiB check; a pack is followed by a 256 MiB read so the timed launch starts cold. Shared by G1 (r4d_gg_wk_run) and G2. */
static bool gg_il_swap(GgWkArgs& A, int ty, const GgWkFold* fo, int tlab, int nm, const uint8_t* const* wd, const long long* Nv, long long K,
                       long long w_ld) {
    if ((tlab & 384) && ty == GG_Q6_K && (!fo || tlab == 384)) {   /* round 42 bench: the weights' tile-interleaved copies (cached by pointer + 8 KiB check); round 43: folds at IL-B */
        static const int ilfast = [] { const char* e = std::getenv("R4D_WK3_ILFAST"); return e && e[0] == '1' ? 1 : 0; }();   /* round 43: key = pointer only, no D2H check (chain timing) */
        struct Il { const void* src; long long N, K, ld; int mode; std::vector<uint8_t> chk; uint8_t* dst; };
        const int ilm = (tlab & 256) ? 2 : 1;
        bool packed = false;
        static std::vector<Il> cache;
        for (int i = 0; i < nm; ++i) {
            const long long N_ = Nv[i], S_ = K / kWmS, bytes = N_ * w_ld;
            std::vector<uint8_t> chk(ilfast ? 0 : 8192);
            if (!ilfast) {
                (void)hipMemcpy(chk.data(), wd[i], 4096, hipMemcpyDeviceToHost);
                (void)hipMemcpy(chk.data() + 4096, (const uint8_t*)wd[i] + bytes - 4096, 4096, hipMemcpyDeviceToHost);
            }
            uint8_t* dst = nullptr;
            for (auto& c : cache)
                if (c.src == wd[i] && c.N == N_ && c.K == K && c.ld == w_ld && c.mode == ilm && c.chk == chk) dst = c.dst;
            if (!dst) {
                if (cache.size() >= (ilfast ? 512u : 64u)) { (void)hipFree(cache.front().dst); cache.erase(cache.begin()); }
                const long long tiles = (N_ + 15) / 16;
                if (hipMalloc((void**)&dst, (size_t)(tiles * S_ * kIl6)) != hipSuccess) return false;
                const long long th = tiles * S_ * (ilm == 2 ? 32 : 16);
                if (ilm == 2) hipLaunchKernelGGL(gg_il6b_pack_kernel, dim3((unsigned)((th + 255) / 256)), dim3(256), 0, 0, (const uint8_t*)wd[i], w_ld, dst, N_, (int)S_);
                else hipLaunchKernelGGL(gg_il6_pack_kernel, dim3((unsigned)((th + 255) / 256)), dim3(256), 0, 0, (const uint8_t*)wd[i], w_ld, dst, N_, (int)S_);
                (void)hipDeviceSynchronize();
                cache.push_back(Il{ wd[i], N_, K, w_ld, ilm, chk, dst });
                packed = true;
            }
            A.w[i] = dst;
            if (nm == 1) A.w[1] = dst;
        }
        if (packed) {   /* the pack left the copy in L2 / MALL: read 256 MiB so the timed launch starts cold, as --cold's flush */
            static uint4* fb = nullptr;
            static uint32_t* fo4 = nullptr;
            if (!fb && (hipMalloc((void**)&fb, 256u << 20) != hipSuccess || hipMemset(fb, 1, 256u << 20) != hipSuccess || hipMalloc((void**)&fo4, 64) != hipSuccess)) fb = nullptr;
            if (fb) hipLaunchKernelGGL(gg_il6_flush_kernel, dim3(1024), dim3(256), 0, 0, (const uint4*)fb, (long long)((256u << 20) / 16), fo4);
            (void)hipDeviceSynchronize();
        }
    }
    return true;
}
static int gg_wk3_run(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld,
               const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld, const long long* Nv, long long M,
               long long K, const GgWkFold* fo, int il = 0) {
    const int P = gg_wk_parts(K);
    const int kp = (code & 16777216) || P < 2 ? 1 : P / 2;   /* bit 24: KP 1 (one run holds the running total; no LDS partials) */
    /* DRAFTER track round 36 (lever G2R): bit 26 = TWO row tiles a block and ceil(M / 32) block rows (grid x), 33..64 rows: KP P / 2
     * fits LDS at 64 rows (NM 4 at KP 4 stages 69.6 KiB), and twice the waves a SIMD for G2's latency-bound math (r35 ISA: 3.5 waves a
     * SIMD at NM 3). The block rows of one column group are dispatched next to each other (x fastest): the second reads the weight
     * words the first pulled into L2. A row's bytes: the part order, independent of its tile / block row (--wmgcheck). */
    const bool rt2 = (code & 67108864) != 0;
    const int nmt = rt2 ? (int)std::min<long long>(2, (M + 15) / 16) : (int)((M + 15) / 16);
    const unsigned gx = rt2 ? (unsigned)((M + 31) / 32) : 1u;
    /* tp8 loop D22: four row tiles (49..64 rows, code bit 25) only at KP 1 (KP > 1 at four tiles stages past 64 KiB) */
    if (nmt < 2 || nmt > ((code & 33554432) ? 4 : 3) || kp > 4 || (nmt == 4 && kp != 1) || gx > 2) return R4D_WK_DECLINE;
    const unsigned xg = Wq<GG_Q6_K>::XG > 0 ? (unsigned)(kWmS / 16 * 16 * nmt * kp * 4) : 0u;   /* the widest group sums (q6_K) */
    const unsigned stage = (unsigned)(kp * 16 * nmt * kWmXP * 2) + xg;
    auto parts_lds = [&](int nt) { return (unsigned)((kp - 1) * (P / kp) * (8 / kp) * 32 * nmt * nt * 8 * 4); };
    /* NT 2 at two row tiles; three tiles take NT 1 (NM 3 x NT 2 spills: 24-212 B of scratch in the 14.11. code object) -- except under
     * bit 28 (DRAFTER track 20.11.2026 round 31, lever HRS): NT 2 at three row tiles too (the instantiated <KP 1, NM 3, NT 2> form: 256
     * VGPRs + 3 spilled, 2 blocks a WGP; the head at 40 / 48 rows 321.3 / 322.2 -> 286.0 / 289.3 us card-timed, xeon r31d) */
    int nt = (code & 4194304) || (nmt >= 3 && !(nmt == 3 && (code & 268435456))) ? 1 : 2;
    if (nt == 2 && std::max(stage, parts_lds(2)) > 65536u) nt = 1;
    /* Lever HRS (round 31): bits 29 / 30 pad the block's dynamic LDS so FEWER blocks are resident at once (fewer weight rows in flight:
     * r30g gpat, the head's q6_K bytes slab-major over every row 483 GB/s, row group after row group 604): 29 alone 60 KiB (2 blocks a
     * WGP of 128 KiB), 30 alone 40 KiB (3), both 30 KiB (4). Launch geometry only: a row's bytes as without the pad (--wmgcheck). */
    const unsigned lpad = !(code & (536870912 | 1073741824)) ? 0u : (code & 536870912) && (code & 1073741824) ? 30720u
                          : (code & 536870912) ? 61440u : 40960u;
    const unsigned lds = std::max(std::max(stage, parts_lds(nt)), lpad);
    if (lds > 65536u) return R4D_WK_DECLINE;
    const int NS = 8 / kp;
    GgWkArgs A{};
    long long gy = 0;
    for (int i = 0; i < 2; ++i) {
        const int j = i < nm ? i : 0;
        A.x[i] = xd[j]; A.x_ld[i] = x_ld[j]; A.w[i] = wd[j]; A.y[i] = yd[j]; A.y_ld[i] = y_ld[j]; A.N[i] = (int)Nv[j];
        if (i < nm) {
            if (i == 1) A.gy0 = (int)gy;
            gy += (Nv[i] + 16 * nt * NS - 1) / (16 * nt * NS);
        }
    }
    if (nm == 1) A.gy0 = (int)gy;
    A.w_ld = w_ld;
    A.M = (int)M; A.K = (int)K; A.P = P;
    A.S = (int)(K / kWmS); A.SW = A.S / kp; A.SP = A.S / P; A.PPW = P / kp;
    A.psb = w_ld / A.S;
    A.pfm = 1; A.pfl = 0;
    if (fo) {
        A.g = fo->g; A.eps = fo->eps; A.wadd = fo->wadd; A.mult = fo->mult; A.nw = fo->nw; A.limit = fo->limit;
        A.h = fo->h; A.h_ld = fo->h_ld; A.h_al = fo->h_al;
        A.fpp = fo->pro == 3 ? 1 : 0;   /* lever FPP: pro 3 = fold a (PRO 1) with gg_fold_norm_rows' prologue */
    }
    if (gy > 65535) return R4D_WK_DECLINE;
    const int pro = fo ? (fo->pro == 3 ? 1 : fo->pro) : 0;
    const bool dp2 = (code & 8388608) != 0;
    int rc;
    const dim3 grid(gx, (unsigned)gy);
    static const int tl = [] { const char* e = std::getenv("R4D_WK3_TL"); return e && e[0] == '1' ? 1 : 0; }();
    static const int tlab = [] { const char* e = std::getenv("R4D_WK3_AB"); return e ? std::atoi(e) : 0; }();
    const GgWkArgs A0 = A;   /* round 42: the stored-layout arguments (the IL byte check) */
    if (!il && !gg_il_swap(A, ty, fo, tlab, nm, wd, Nv, K, w_ld)) return R4D_WK_DECLINE;
    if (tl) {
        A.tl = 1;
        const unsigned long long z[5] = { ~0ull, 0ull, 0ull, 0ull, 0ull };
        (void)hipMemcpyToSymbol(HIP_SYMBOL(g_wk3_tl), z, sizeof z);
    }
    /* lever HSS (round 195): the call's class in the switch's mask (1 KP 4, 2 KP 1 NM 2, 4 KP 1 NM 3: q5_K / q6_K; 8 q8_0) */
    const int hsm = il && !pro ? r4d_gg_wk3_hss_get() : 0;
    const int hcl = ty == GG_Q8_0 ? 8 : kp == 4 ? 1 : kp == 1 && nmt == 2 ? 2 : kp == 1 && nmt == 3 ? 4 : 0;
    const bool hs = hsm > 0 && (hsm & hcl) != 0;
    /* lever DHX's XGS (round 278, bench env R4D_WK3_XGS: 1 = the sums kernel before every IL q6_K call, 2 = only when the input / M /
     * K / N0 key changes (a chain over one input: the GEMM alone)); M <= 64, K <= 6144, no fold, no HSS, no CIF, bf16 out */
    static const int xgsm = [] { const char* e = std::getenv("R4D_WK3_XGS"); const int v = e ? std::atoi(e) : 0;
                                 if (v) std::fprintf(stderr, "libr4d: gg_wk3 XGS bench mode %d (q6_K IL group sums precomputed)\n", v); return v; }();
    bool xs = false;
    if (xgsm && il && !pro && !hs && !f32out && ty == GG_Q6_K && !r4d_gg_wk_cif_for(ty, K) && M <= 64 && K / 16 <= 384) {
        static float* xb = nullptr;
        static long long key[7] = {};
        if (!xb && hipMalloc((void**)&xb, (size_t)2 * 64 * 384 * 4) != hipSuccess) xb = nullptr;
        if (xb) {
            const int ng = (int)(K / 16);
            const bool same = nm == 1 || (xd[1] == xd[0] && x_ld[1] == x_ld[0]);
            const long long k2[7] = { (long long)(uintptr_t)xd[0], (long long)(uintptr_t)(nm > 1 ? xd[1] : xd[0]), x_ld[0], nm > 1 ? x_ld[1] : x_ld[0], M, K, Nv[0] };
            const bool fresh = xgsm != 2 || std::memcmp(key, k2, sizeof key) != 0;
            int prc = RAD_OK;
            for (int i = 0; i < (same ? 1 : 2) && fresh; ++i)
                prc |= R4D_EMIT(s, gg_xgs_kernel, dim3((unsigned)((ng * M + 255) / 256)), dim3(256), 0, xd[i], x_ld[i], (int)M, ng, xb + (size_t)i * 64 * 384, 64);
            if (prc == RAD_OK) {
                std::memcpy(key, k2, sizeof key);
                A.xgs[0] = xb; A.xgs[1] = same ? xb : xb + (size_t)64 * 384; A.xgs_ld = 64;
                xs = true;
            }
        }
    }
    rc = R4D_WK_DECLINE;
    if (xs) {
        rc = gg_launch_wk3_t<GG_Q6_K>(s, kp, nmt, nt, f32out, pro, dp2, A, grid, lds, -1, true, false, true);
        static std::atomic<int> warned{0};
        if (rc == R4D_WK_DECLINE && !warned.exchange(1))
            std::fprintf(stderr, "libr4d: XGS: no instance for kp %d nmt %d nt %d dp %d (stock launch)\n", kp, nmt, nt, dp2 ? 2 : 1);
    }
    if (rc == R4D_WK_DECLINE) switch (ty) {
    case GG_Q8_0: rc = gg_launch_wk3_t<GG_Q8_0>(s, kp, nmt, nt, f32out, pro, dp2, A, grid, lds, -1, il != 0, hs); break;
    case GG_Q6_K: rc = r4d_gg_wk_cif_for(ty, K) ? gg_launch_wk3_t<GG_Q6_K, 512>(s, kp, nmt, nt, f32out, pro, dp2, A, grid, lds, -1, il != 0, hs)   /* lever CIF */
                                               : gg_launch_wk3_t<GG_Q6_K>(s, kp, nmt, nt, f32out, pro, dp2, A, grid, lds, -1, il != 0, hs); break;
    default: rc = gg_launch_wk3_t<GG_Q5_K>(s, kp, nmt, nt, f32out, pro, dp2, A, grid, lds, -1, il != 0, hs); break;
    }
    static const int ilchk = [] { const char* e = std::getenv("R4D_WK3_ILCHK"); return e && e[0] == '1' ? 1 : 0; }();
    if (!il && ilchk && (tlab & 384) && ty == GG_Q6_K && (!fo || tlab == 384) && rc != R4D_WK_DECLINE) {   /* round 42: the IL launch's bytes vs the stock kernel on the stored layout */
        (void)hipDeviceSynchronize();
        const size_t ob = f32out ? 4 : 2;
        GgWkArgs B = A0;
        void* sy[2] = { nullptr, nullptr };
        for (int i = 0; i < nm; ++i) { (void)hipMalloc(&sy[i], (size_t)M * (size_t)y_ld[i] * ob); B.y[i] = sy[i]; }
        if (nm == 1) B.y[1] = sy[0];
        const int rs = gg_launch_wk3_t<GG_Q6_K>(s, kp, nmt, nt, f32out, pro, dp2, B, grid, lds, 0);
        (void)hipDeviceSynchronize();
        long long dif = 0, tot = 0;
        for (int i = 0; i < nm; ++i) {
            std::vector<uint8_t> a((size_t)((M - 1) * y_ld[i] + Nv[i]) * ob), b(a.size());   /* round 43: a pair's second output is a column view: read its extent only */
            (void)hipMemcpy(a.data(), yd[i], a.size(), hipMemcpyDeviceToHost);
            (void)hipMemcpy(b.data(), sy[i], b.size(), hipMemcpyDeviceToHost);
            for (long long r = 0; r < M; ++r) {
                tot += Nv[i];
                for (long long n = 0; n < Nv[i]; ++n) dif += std::memcmp(&a[(r * y_ld[i] + n) * ob], &b[(r * y_ld[i] + n) * ob], ob) != 0;
            }
            (void)hipFree(sy[i]);
        }
        std::fprintf(stderr, "IL42CHK ab %d N %lld K %lld M %lld kp %d nmt %d nt %d: %lld of %lld outputs differ (stock rc %d)\n", tlab,
                     (long long)(nm == 2 ? Nv[0] + Nv[1] : Nv[0]), K, M, kp, nmt, nt, dif, tot, rs);
    }
    if (rc != R4D_WK_DECLINE) {
        g_gg_wk_count.fetch_add(1, std::memory_order_relaxed);
        g_gg_wk_last.store(kp * 100 + P + 10000 * nmt + 100000 * nt, std::memory_order_relaxed);
    }
    if (tl && rc != R4D_WK_DECLINE) {
        unsigned long long r[5] = {};
        (void)hipDeviceSynchronize();
        (void)hipMemcpyFromSymbol(r, HIP_SYMBOL(g_wk3_tl), sizeof r);
        if (r[3])
            std::fprintf(stderr, "WK3TL ty %d N %lld K %lld M %lld kp %d nmt %d nt %d dp %d ab %d blocks %llu span %.2f mean_block %.2f last_entry %.2f hs %d\n",
                         ty, (long long)(nm == 2 ? Nv[0] + Nv[1] : Nv[0]), K, M, kp, nmt, nt, dp2 ? 2 : 1, tlab, r[3],
                         (double)(r[1] - r[0]) / 100.0, (double)r[2] / (double)r[3] / 100.0, (double)(r[4] - r[0]) / 100.0, hs ? 1 : 0);
    }
    return rc;
}

static int gg_wk_run(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld,
                     const int* x_al, const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld,
                     const long long* Nv, long long M, long long K, const GgWkFold* fo, int il) {
    if (!code || (ty != GG_Q5_K && ty != GG_Q6_K && ty != GG_Q8_0) || K % (2 * kWmS) || M > 0x7fffff)
        return R4D_WK_DECLINE;
    if (fo && (nm != 1 || f32out || ((fo->pro == 1 || fo->pro == 3) && (!fo->g || ((uintptr_t)fo->g & 15u))) || !fo->h))
        return R4D_WK_DECLINE;
    for (int i = 0; i < nm; ++i)
        if (!x_al[i]) return R4D_WK_DECLINE;
    /* bit 21: G2 (row tiles a block) at 17..48 rows, folds included; bit 25 (tp8 loop D22, ds41_wmk 5's head): G2 to 64 rows;
     * declined -> the rule below */
    if ((code & 2097152) && M > 16 && M <= ((code & (33554432 | 67108864)) ? 64 : 48)) {   /* bit 26 (lever G2R): to 64 rows too */
        const int g2 = gg_wk3_run(s, code, ty, f32out, nm, xd, x_ld, wd, w_ld, yd, y_ld, Nv, M, K, fo, il);
        if (g2 != R4D_WK_DECLINE) return g2;
    }
    const bool wl = (code & 262144) != 0;   /* bit 18: G1's wave-local staging (KP up to 8) */
    const int cap = (code & 15) >= 8 && wl ? 8 : (code & 15) >= 4 ? 4 : (code & 15) >= 2 ? 2 : 1;
    const int P = (code & 16) ? 1 : gg_wk_parts(K);
    const long long target = ((code >> 8) & 255) ? ((code >> 8) & 255) : 32;
    const long long gx = (M + 15) / 16;
    const long long gxr = (code & 524288) ? 1 : gx;   /* bit 19: the rule counts a 16-row tile's blocks (KP as at M <= 16) */
    auto blocks = [&](int kp) {
        long long b = 0;
        for (int i = 0; i < nm; ++i) b += (Nv[i] + 256 / kp - 1) / (256 / kp);
        return b * gxr;
    };
    int kp = 1;
    if (code & 32) {
        while (kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2;
    } else {
        while (blocks(kp) < target && kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2;
    }
    if ((code & 65536) && blocks(1) > 64)
        while (kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2;
    while (kp > 1 && gg_wk_lds<GG_Q6_K>(kp, P, wl) > 65536u) kp /= 2;
    GgWkArgs A{};
    long long gy = 0;
    for (int i = 0; i < 2; ++i) {
        const int j = i < nm ? i : 0;
        A.x[i] = xd[j]; A.x_ld[i] = x_ld[j]; A.w[i] = wd[j]; A.y[i] = yd[j]; A.y_ld[i] = y_ld[j]; A.N[i] = (int)Nv[j];
        if (i < nm) {
            if (i == 1) A.gy0 = (int)gy;
            gy += (Nv[i] + 256 / kp - 1) / (256 / kp);
        }
    }
    if (nm == 1) A.gy0 = (int)gy;
    A.w_ld = w_ld;
    A.M = (int)M; A.K = (int)K; A.P = P;
    A.S = (int)(K / kWmS); A.SW = A.S / kp; A.SP = A.S / P; A.PPW = P / kp;
    A.psb = w_ld / A.S;
    A.pfl = (int)((2 * A.psb + 127) / 128 < 31 ? (2 * A.psb + 127) / 128 : 31);
    A.pfm = (code & 64) ? 1 : (code & 131072) ? 2 : 0;
    if (fo) {
        A.g = fo->g; A.eps = fo->eps; A.wadd = fo->wadd; A.mult = fo->mult; A.nw = fo->nw; A.limit = fo->limit;
        A.h = fo->h; A.h_ld = fo->h_ld; A.h_al = fo->h_al;
        A.fpp = fo->pro == 3 ? 1 : 0;   /* lever FPP */
    }
    if (gy > 65535 || gx > 65535) return R4D_WK_DECLINE;
    g_gg_wk_count.fetch_add(1, std::memory_order_relaxed);
    g_gg_wk_last.store(kp * 100 + P, std::memory_order_relaxed);
    const dim3 grid((unsigned)gx, (unsigned)gy);
    /* round 35 bench (env R4D_WK3_TL=1): G1's block stamps, a WK1TL line a launch (the launch synced: card time, not chain time) */
    static const int tl = [] { const char* e = std::getenv("R4D_WK3_TL"); return e && e[0] == '1' ? 1 : 0; }();
    static const int tlab = [] { const char* e = std::getenv("R4D_WK3_AB"); return e ? std::atoi(e) : 0; }();
    if (tl) {
        A.tl = 1;
        const unsigned long long z[5] = { ~0ull, 0ull, 0ull, 0ull, 0ull };
        (void)hipMemcpyToSymbol(HIP_SYMBOL(g_wk3_tl), z, sizeof z);
    }
    const int pro = fo ? (fo->pro == 3 ? 1 : fo->pro) : 0;
    const GgWkArgs A0 = A;   /* round 43: the stored-layout arguments (the IL byte check) */
    if (!il && !gg_il_swap(A, ty, fo, tlab, nm, wd, Nv, K, w_ld)) return R4D_WK_DECLINE;
    int rc;
    switch (ty) {
    case GG_Q8_0: rc = gg_launch_wk_t<GG_Q8_0>(s, code, kp, f32out, pro, A, grid, -1, il != 0); break;
    case GG_Q6_K: rc = r4d_gg_wk_cif_for(ty, K) ? gg_launch_wk_t<GG_Q6_K, 512>(s, code, kp, f32out, pro, A, grid, -1, il != 0)   /* lever CIF */
                                               : gg_launch_wk_t<GG_Q6_K>(s, code, kp, f32out, pro, A, grid, -1, il != 0); break;
    default: rc = gg_launch_wk_t<GG_Q5_K>(s, code, kp, f32out, pro, A, grid, -1, il != 0); break;
    }
    static const int ilchk1 = [] { const char* e = std::getenv("R4D_WK3_ILCHK"); return e && e[0] == '1' ? 1 : 0; }();
    if (!il && ilchk1 && (tlab & 384) && ty == GG_Q6_K && (!fo || tlab == 384) && rc == 0) {   /* round 43: G1's IL launch bytes vs the stock kernel on the stored layout */
        (void)hipDeviceSynchronize();
        const size_t ob = f32out ? 4 : 2;
        GgWkArgs B = A0;
        void* sy[2] = { nullptr, nullptr };
        for (int i = 0; i < nm; ++i) { (void)hipMalloc(&sy[i], (size_t)M * (size_t)y_ld[i] * ob); B.y[i] = sy[i]; }
        if (nm == 1) B.y[1] = sy[0];
        const int rs = gg_launch_wk_t<GG_Q6_K>(s, code, kp, f32out, pro, B, grid, 0);
        (void)hipDeviceSynchronize();
        long long dif = 0, tot = 0;
        for (int i = 0; i < nm; ++i) {
            std::vector<uint8_t> a((size_t)((M - 1) * y_ld[i] + Nv[i]) * ob), b(a.size());   /* round 43: a pair's second output is a column view: read its extent only */
            (void)hipMemcpy(a.data(), yd[i], a.size(), hipMemcpyDeviceToHost);
            (void)hipMemcpy(b.data(), sy[i], b.size(), hipMemcpyDeviceToHost);
            for (long long r = 0; r < M; ++r) {
                tot += Nv[i];
                for (long long n = 0; n < Nv[i]; ++n) dif += std::memcmp(&a[(r * y_ld[i] + n) * ob], &b[(r * y_ld[i] + n) * ob], ob) != 0;
            }
            (void)hipFree(sy[i]);
        }
        std::fprintf(stderr, "IL43CHK1 ab %d N %lld K %lld M %lld kp %d wl %d: %lld of %lld outputs differ (stock rc %d)\n", tlab,
                     (long long)(nm == 2 ? Nv[0] + Nv[1] : Nv[0]), K, M, kp, (code & 262144) ? 1 : 0, dif, tot, rs);
    }
    if (tl && rc == 0) {
        unsigned long long r[5] = {};
        (void)hipDeviceSynchronize();
        (void)hipMemcpyFromSymbol(r, HIP_SYMBOL(g_wk3_tl), sizeof r);
        if (r[3])
            std::fprintf(stderr, "WK1TL ty %d N %lld K %lld M %lld kp %d nmt %lld nt 2 dp %d ab %d blocks %llu span %.2f mean_block %.2f last_entry %.2f\n",
                         ty, (long long)(nm == 2 ? Nv[0] + Nv[1] : Nv[0]), K, M, kp, gx, (code & 8388608) ? 2 : 1, tlab, r[3],
                         (double)(r[1] - r[0]) / 100.0, (double)r[2] / (double)r[3] / 100.0, (double)(r[4] - r[0]) / 100.0);
    }
    return rc;
}
int r4d_gg_wk_run(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld,
                  const int* x_al, const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld,
                  const long long* Nv, long long M, long long K, const GgWkFold* fo) {
    return gg_wk_run(s, code, ty, f32out, nm, xd, x_ld, x_al, wd, w_ld, yd, y_ld, Nv, M, K, fo, 0);
}
int r4d_gg_wk_run_il(RadStream s, int code, int ty, bool f32out, int nm, const uint16_t* const* xd, const long long* x_ld, const int* x_al,
                     const uint8_t* const* wd, long long w_ld, void* const* yd, const long long* y_ld, const long long* Nv, long long M,
                     long long K, const GgWkFold* fo) {
    return gg_wk_run(s, code, ty, f32out, nm, xd, x_ld, x_al, wd, w_ld, yd, y_ld, Nv, M, K, fo, 1);
}

extern "C" long long r4d_gg_wk_count() { return g_gg_wk_count.load(std::memory_order_relaxed); }
extern "C" int r4d_gg_wk_last() { return g_gg_wk_last.load(std::memory_order_relaxed); }

/* ------------------------------------------------------------------ gg_wq_kernel: the stock WMMA kernel's code with the part fold
 * at the stock occupancy (ds41-wmk2 stage 3, 14.11.2026)
 *
 * gg_wm_kernel (r4d_ds41_ggml.hip) with the part fold costs its 48-VGPR running total a resident block a WGP: 216-233 -> 254-256
 * VGPRs (+ an 80-byte spill on q6_K), 6 -> 5 waves a SIMD, 3 -> 2 blocks a WGP (gfx1201: 1536 VGPRs a lane, granule 24), and that
 * residency loss was W's whole prefill penalty (FINDINGS F5: form 0 = the stock kernel held to 2 blocks by LDS, within 1 %).
 * gg_wq_kernel is the same code -- the same staging, the same K-step pipeline, the same Wq decoders, the same per-output
 * arithmetic (the part order, gg_wk_kernel's bytes) -- with NT column tiles a wave (1 or 2) and WN waves a block (8 or 16):
 * NT 1 halves a lane's accumulators, chains, B fragments and raw weight words, so the fold's total fits at 8 waves a SIMD.
 * WN 16 keeps a block 256 weight rows (the stock staging per weight row; waves 8..15 stage nothing), WN 8 at NT 1 makes it 128.
 * Every output's operations are gg_wm_kernel's (PARTFOLD) whatever NT / WN: the bytes are W's (rows = row alone, any M). */
namespace {
/* FI 1 (one-step chains only, SPG 1 = Q6_K): a K step's WMMA for tile t is followed by tile t - 1's scale fma (the same fma, the same
 * order per output), so two tiles' partials are live instead of NM x NT -- the registers the fold's total needs at NT 2. */
/* FI 2 (bit 1): the stock occupancy asked of the compiler (amdgpu_waves_per_eu 6 = <= 240 VGPRs at 1536 a lane, granule 24, i.e. 3
 * blocks of 8 waves a WGP): what does not fit spills -- the running total, touched once a part (every S / P slabs), is the cheapest. */
template <int T, int MT, int NT, int WN, typename OT, int FI = 0>
__global__ __launch_bounds__(32 * WN) __attribute__((amdgpu_waves_per_eu((FI & 2) ? 6 : 1))) void gg_wq_kernel(GgTiledArgs A) { R4D_IKA_ENTRY();
    /* FI 16 (lever Q5IL, DRAFTER track round 45): the weight is q5_K TILE-INTERLEAVED (Wq5Il): a lane's row pointer is its 16-row tile's
     * base and the prefetch walks the wave's tiles; the same words into the same registers, so the bytes of the native form */
    constexpr bool IL = (FI & 16) != 0;
    static_assert(!IL || T == GG_Q5_K, "gg_wq_kernel: the tile-interleaved form here is q5_K's");
    using W = std::conditional_t<IL, Wq5Il, Wq<T>>;
    using Pf = typename W::Pf;
    constexpr int BM = 16 * MT, BN = 16 * NT * WN;
    constexpr int XE = BM * kWmXP;
    constexpr int XGE = W::XG > 0 ? kWmS / W::XG * BM : 0;
    static_assert(WN == 8 || WN == 16, "the staging takes 256 threads");
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nmt, s_any;
    __shared__ int s_tok[BM];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const bool stg = WN == 8 || tid < 256;   /* the staging threads (wave-uniform) */
    const int r0 = (int)blockIdx.x * BM, r1 = min(r0 + BM, A.M);
    if (tid == 0) {
        s_nmt = 0;
        s_any = 0;
    }
    if (tid < BM) s_tok[tid] = r0 + tid < r1 ? r0 + tid : -1;
    __syncthreads();
    if (tid < BM && s_tok[tid] >= 0) {
        atomicMax(&s_nmt, tid / 16 + 1);
        atomicMax(&s_any, s_tok[tid]);
    }
    __syncthreads();
    const int nmt = __builtin_amdgcn_readfirstlane(s_nmt);
    const int n0 = (int)blockIdx.y * BN;
    if (nmt == 0) return;   /* (no dead block: r0 < M always) */
    W::table(gg_smem);
    uint16_t* Xs = (uint16_t*)(void*)(gg_smem + W::TB);
    float* Xg = (float*)(void*)(gg_smem + W::TB + 2 * XE * 2);
    const uint8_t* wb = A.w;
    const int h = lane >> 4, c16 = lane & 15;
    const uint8_t* wr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int n = n0 + wave * 16 * NT + nt * 16 + c16;
        const long long nn = n < A.N ? n : A.N - 1;
        if constexpr (IL) wr[nt] = wb + (nn >> 4) * (long long)(A.K / kWmS) * kIl5;
        else wr[nt] = wb + nn * A.w_ld;
    }
    const int tany = s_any;
    const uint16_t* xsrc[MT];
    int xdo[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int q = (tid & 255) + 256 * i, row = q >> 4, kc = (q & 15) * 8;
        const int tk = s_tok[row];
        xsrc[i] = A.x + (long long)(tk >= 0 ? tk : tany) * A.x_ld + kc;
        xdo[i] = row * kWmXP + kc;
    }
    r4d_u32x4 xr[MT];
    auto xload = [&](int s) {
        if (!stg) return;
#pragma unroll
        for (int i = 0; i < MT; ++i) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + s * kWmS);
    };
    auto xstore = [&](int b) {
        if (!stg) return;
        uint16_t* xs = Xs + b * XE;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            *(r4d_u32x4*)(void*)(xs + xdo[i]) = xr[i];
            if constexpr (W::XG > 0) {
                const int q = (tid & 255) + 256 * i;
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
                if constexpr (W::XG == 32)
                    sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
                Xg[b * XGE + ((q & 15) * 8 / W::XG) * BM + (q >> 4)] = W::XGK * sm;
            }
        }
    };
    const int S = A.K / kWmS;
    const uint8_t* prow = gg_sptr(wb + (long long)(n0 + __builtin_amdgcn_readfirstlane(wave) * 16 * NT) * A.w_ld);
    const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 16 * NT));
    const long long psb = A.w_ld / S;
    const int pfl = (int)min(31LL, (2 * psb + 127) / 128);
    auto prefetch = [&](int s) {
        if constexpr (IL) {   /* Q5IL: the wave's NT tiles' slab s + 3 (the tile-block's bytes in load order) */
            const long long t0 = (long long)(n0 + __builtin_amdgcn_readfirstlane(wave) * 16 * NT) >> 4, tl = (long long)(A.N - 1) >> 4;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                __builtin_amdgcn_s_prefetch_data(gg_sptr(wb + ((t0 + nt < tl ? t0 + nt : tl) * (long long)S + min(s + 3, S - 1)) * kIl5), 27);
            return;
        }
        const uint8_t* p = prow + (long long)min(s + 3, S - 1) * psb;
#pragma unroll 1
        for (int i = 0; i < 16 * NT; ++i) {
            __builtin_amdgcn_s_prefetch_data(p, pfl);
            if (i < prmax) p += A.w_ld;
        }
    };
    const uint16_t* xa = Xs + c16 * kWmXP;
    const float* xgl = Xg + 8 * h;
    auto run = [&](auto nmc) {
        constexpr int NM = decltype(nmc)::value;
        auto live = [&](int mt) { return !W::GUARD || mt < nmt; };
        gg_v8f acc[NM][NT], tot[NM][NT];
#pragma unroll
        for (int i = 0; i < NM; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j] = (gg_v8f)(0.0f);
                tot[i][j] = (gg_v8f)(0.0f);
            }
        /* the part order: a part is SPP slabs (S / P, P = 8 / 4 / 2 / 1 by K), each part's chain from +0.0, the parts added in
         * order into the running total, rounded once (gg_wm_kernel's PARTFOLD) */
        const int SPP = S / (S % 8 == 0 ? 8 : S % 4 == 0 ? 4 : S % 2 == 0 ? 2 : 1);
        uint32_t rE[2][NT][W::RAW], rR[NT][W::RAW];
        xload(0);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t t[W::RAW];
            W::load(wr[nt], 0, h, t);
#pragma unroll
            for (int k = 0; k < W::RAW; ++k) {
                if ((W::EARLY >> k) & 1u) rE[0][nt][k] = t[k];
                else rR[nt][k] = t[k];
            }
        }
        xstore(0);
        xload(1);
        r4d_u32x4 bf[2][NT];
        Pf pf[NT];
        lds_barrier();
        {
            uint32_t rc[NT][W::RAW];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[0][nt][k] : rR[nt][k];
            if constexpr (W::PIPE) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) bf[0][nt] = W::template bfrag<0>(rc[nt], h, pf[nt], 0);
            }
        }
        auto slab = [&](auto pc, int s) {
            constexpr int PB = decltype(pc)::value;
            uint32_t rc[NT][W::RAW];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
            const int sn = s + 1 < S ? s + 1 : s;
            if constexpr (PB == 0) prefetch(s);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t t[W::RAW];
                W::load(wr[nt], sn, h, t);
#pragma unroll
                for (int k = 0; k < W::RAW; ++k)
                    if ((W::EARLY >> k) & 1u) rE[PB ^ 1][nt][k] = t[k];
            }
            const uint16_t* xb = xa + PB * XE;
            const float* xg = xgl + PB * XGE;
            gg_v8f P[NM][NT];
            r4d_u32x4 af[2][NM];
            gg_v8f ci[NM];
#pragma unroll
            for (int mt = 0; mt < NM; ++mt) {
                if (live(mt)) {
                    af[0][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(0, h));
                    if constexpr (W::CINIT && W::PIPE) ci[mt] = *(const gg_v8f*)(const void*)(xg + mt * 16);
                }
            }
            gg_for<8>([&](auto jc) {
                constexpr int J = decltype(jc)::value, C = J & 1;
                /* FI bit 2 (two-step chains, SPG 2 = Q8_0 / Q5_K): a scale group's two K steps run at its second step, tile by tile --
                 * the chain wmma(A1, B1, wmma(A0, B0, c0)), then its fma(s), the same operations per output -- so one or two tiles'
                 * chains are live instead of NM x NT across the two steps. The first step only stages its fragments (both A / B
                 * fragment sets are double-buffered already). */
                constexpr bool FG = (FI & 4) && W::SPG == 2 && !W::CINIT;
                if constexpr (FG && (J & 1)) {
                    if constexpr (!W::PIPE) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
                    }
                    float sg[NT], mg[NT];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        sg[nt] = W::scale(rc[nt], J / 2, s);
                        if constexpr (W::MINS) mg[nt] = W::mins(rc[nt], J / 2, s);
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) {
                        if (!live(mt)) continue;
                        gg_v8f gm = (gg_v8f)(0.0f);
                        if constexpr (W::MINS) gm = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            gg_v8f pc = gg_wmma(af[C ^ 1][mt], bf[C ^ 1][nt], (gg_v8f)(0.0f));
                            pc = gg_wmma(af[C][mt], bf[C][nt], pc);
#pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                acc[mt][nt][q] = __builtin_fmaf(pc[q], sg[nt], acc[mt][nt][q]);
                                if constexpr (W::MINS) acc[mt][nt][q] = __builtin_fmaf(gm[q], mg[nt], acc[mt][nt][q]);
                            }
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) gg_pin8(acc[mt][nt]);
                }
                if constexpr (!W::PIPE) {
                    if constexpr (J < 7) {
#pragma unroll
                        for (int mt = 0; mt < NM; ++mt)
                            if (live(mt))
                                af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
                    }
                    if constexpr (!(FG && (J & 1))) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
                    }
                } else if constexpr (J < 7) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt))
                            af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) W::template pre<J + 1>(rc[nt], h, gg_smem, pf[nt]);
                } else {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                        for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB ^ 1][nt][k] : rR[nt][k];
                        W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
                    }
                }
                gg_v8f g8[NM];
                if constexpr (W::MINS && W::PIPE && J % W::SPG == W::SPG - 1) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
                }
                constexpr bool FIS = (FI & 1) && W::SPG == 1 && !W::MINS && !W::PIPE;   /* the interleaved step (Q6_K) */
                if constexpr (FIS) {
                    float scf[NT];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) scf[nt] = W::scale(rc[nt], J, s);
                    gg_v8f pp = (gg_v8f)(0.0f);
                    gg_v8f c0 = (gg_v8f)(0.0f);
                    /* tile t = (mt, nt) in mt-major order, compile-time indices: WMMA t, then tile t - 1's fma */
                    gg_for<NM * NT>([&](auto tc) {
                        constexpr int t = decltype(tc)::value, mt = t / NT, nt = t % NT;
                        if constexpr (W::CINIT && nt == 0) c0 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
                        const gg_v8f pc = gg_wmma(af[C][mt], bf[C][nt], c0);
                        if constexpr (t > 0) {
                            constexpr int qm = (t - 1) / NT, qn = (t - 1) % NT;
#pragma unroll
                            for (int q = 0; q < 8; ++q) acc[qm][qn][q] = __builtin_fmaf(pp[q], scf[qn], acc[qm][qn][q]);
                        }
                        pp = pc;
                    });
                    {
                        constexpr int qm = (NM * NT - 1) / NT, qn = (NM * NT - 1) % NT;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[qm][qn][q] = __builtin_fmaf(pp[q], scf[qn], acc[qm][qn][q]);
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) gg_pin8(acc[mt][nt]);
                } else if constexpr (!FG)
                {
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    if (live(mt)) {
                        if constexpr (J % W::SPG == 0) {
                            gg_v8f c0 = (gg_v8f)(0.0f);
                            if constexpr (W::CINIT && W::PIPE) c0 = ci[mt];
                            else if constexpr (W::CINIT) c0 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < NT; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], c0);
                        } else {
#pragma unroll
                            for (int nt = 0; nt < NT; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], P[mt][nt]);
                        }
                    }
                }
                }
                if constexpr (W::CINIT && W::PIPE && J < 7 && (J + 1) % W::SPG == 0) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) ci[mt] = *(const gg_v8f*)(const void*)(xg + ((J + 1) * 16 / W::XG) * BM + mt * 16);
                }
                if constexpr (W::PIPE) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
                        bf[C ^ 1][nt] = W::template bfrag<(J + 1) & 7>(rc[nt], h, pf[nt], J < 7 ? s : sn);
                }
                if constexpr (J % W::SPG == W::SPG - 1 && !((FI & 1) && W::SPG == 1 && !W::MINS && !W::PIPE) && !FG) {
                    float sc[NT], mn[NT];
                    if constexpr (J < 7 || !W::PIPE) {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            sc[nt] = W::scale(rc[nt], J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(rc[nt], J / W::SPG, s);
                        }
                    } else {
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            uint32_t ro[W::RAW];
#pragma unroll
                            for (int k = 0; k < W::RAW; ++k) ro[k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
                            sc[nt] = W::scale(ro, J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(ro, J / W::SPG, s);
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) {
                        if (live(mt)) {
                            if constexpr (W::MINS && !W::PIPE) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                                for (int q = 0; q < 8; ++q) {
                                    acc[mt][nt][q] = __builtin_fmaf(P[mt][nt][q], sc[nt], acc[mt][nt][q]);
                                    if constexpr (W::MINS) acc[mt][nt][q] = __builtin_fmaf(g8[mt][q], mn[nt], acc[mt][nt][q]);
                                }
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) gg_pin8(acc[mt][nt]);
                }
                if constexpr (W::ROLL) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
                }
                if constexpr (J == 3) {
                    xstore(PB ^ 1);
                    xload(s + 2 < S ? s + 2 : S - 1);
                }
                __builtin_amdgcn_sched_barrier(0);
            });
            lds_barrier();
            if ((s + 1) % SPP == 0) {   /* a part ends with this slab: the first part as it is, then total + part */
                const bool first = s + 1 == SPP;
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    if (!live(mt)) continue;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) tot[mt][nt][q] = first ? acc[mt][nt][q] : tot[mt][nt][q] + acc[mt][nt][q];
                        acc[mt][nt] = (gg_v8f)(0.0f);
                        gg_pin8(tot[mt][nt]);
                    }
                }
            }
        };
        for (int s = 0; s < S; s += 2) {
            slab(std::integral_constant<int, 0>{}, s);
            slab(std::integral_constant<int, 1>{}, s + 1);
        }
        gg_for<MT>([&](auto mc) {
            constexpr int mt = decltype(mc)::value;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = n0 + wave * 16 * NT + nt * 16 + c16;
                if (n >= A.N) continue;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int lr = mt * 16 + 8 * h + q, row = r0 + lr;
                    if (row >= r1) continue;
                    float v = 0.0f;
                    if constexpr (mt < NM) v = s_tok[lr] >= 0 ? tot[mt][nt][q] : 0.0f;
                    gg_put((OT*)A.y + (long long)row * A.y_ld + n, v);
                }
            }
        });
    };
    if constexpr (W::GUARD) {
        run(std::integral_constant<int, MT>{});
    } else {
        gg_for<MT>([&](auto ic) {
            constexpr int NM = decltype(ic)::value + 1;
            if (nmt == NM) run(std::integral_constant<int, NM>{});
        });
    }
}
/* gg_wq form codes: 9000 + 100 MT + 10 NT + WN / 8 (e.g. 9312 = MT 3, NT 1, 16 waves; 9321 = the stock geometry + fold, = form 0). */
/* + 4 for FI bit 0 (the interleaved step), + 50 for FI bit 1 (the stock occupancy asked: 9371 = 9321 at <= 240 VGPRs) */
constexpr int wq_code(int mt, int nt, int wn, int fi = 0) { return 9000 + 100 * mt + 10 * nt + wn / 8 + 4 * (fi & 1) + 50 * ((fi >> 1) & 1) + 500 * ((fi >> 2) & 1); }
#define WQ_FORMS(X) X(3, 1, 16, 0) X(3, 1, 8, 0) X(4, 1, 16, 0) X(4, 1, 8, 0) X(3, 2, 8, 0) X(2, 2, 8, 0) \
    X(3, 2, 8, 1) X(3, 1, 16, 1) X(4, 1, 8, 1) X(4, 2, 8, 1)   /* FI 1: the interleaved step (Q6_K; the other types run it as FI 0) */ \
    X(3, 2, 8, 2) X(3, 2, 8, 3) X(4, 1, 8, 2) X(4, 2, 8, 3)   /* FI 2 / 3: <= 240 VGPRs asked (spills allowed) */ \
    X(3, 2, 8, 4) X(3, 2, 8, 6)   /* FI 4 / 6: the group-interleaved step (Q8_0 / Q5_K), without / with the occupancy ask: 9821 / 9871 */
template <int T, int MT, int NT, int WN, int FI>
int wq_launch_f(RadStream s, bool f32out, const GgTiledArgs& A) {
    constexpr int BM = 16 * MT, BN = 16 * NT * WN;
    const dim3 grid((unsigned)((A.M + BM - 1) / BM), (unsigned)((A.N + BN - 1) / BN));
    if (grid.y > 65535u) return R4D_WK_DECLINE;
    const unsigned lds = pf_lds<T>(MT);   /* = gg_wm_lds at BM 16 MT */
    constexpr int F = (T == GG_Q6_K ? (FI & 3) : (FI & 6)) | (FI & 16);   /* bit 0 acts on Q6_K only, bit 2 on Q8_0 / Q5_K only; 16 = Q5IL */
    if (f32out) return R4D_EMIT(s, (gg_wq_kernel<T, MT, NT, WN, float, F>), grid, dim3(32 * WN), lds, A);
    return R4D_EMIT(s, (gg_wq_kernel<T, MT, NT, WN, uint16_t, F>), grid, dim3(32 * WN), lds, A);
}
template <int T>
int wq_launch_t(RadStream s, int code, bool f32out, const GgTiledArgs& A) {
#define WQ_L(mt, nt, wn, fi) if (code == wq_code(mt, nt, wn, fi)) return wq_launch_f<T, mt, nt, wn, fi>(s, f32out, A);
    WQ_FORMS(WQ_L)
#undef WQ_L
    return R4D_WK_DECLINE;
}
bool wq_known(int code) {
#define WQ_K(mt, nt, wn, fi) if (code == wq_code(mt, nt, wn, fi)) return true;
    WQ_FORMS(WQ_K)
#undef WQ_K
    return false;
}
}  // namespace

/* ------------------------------------------------------------------ the prefill rows (G3)
 * r4d_gg_wkpf_run: y[M, N] = x[M, K] . w[N, K]^T above the decode band under ds41_wmk 1, in the part order, on lever GPF's form
 * `form` (the one gg_pf would pick, 0 = the stock geometry 322); a form not built here with the part fold runs 322. The
 * geometry moves time, never bytes (each output's operations are the part order's in every form). */
namespace {
#define WKPF_FORMS(X) X(3, 2, 8, 0) X(4, 2, 8, 0) X(4, 2, 8, 1) X(3, 2, 8, 1) X(3, 2, 4, 0) X(2, 2, 8, 0) \
    X(4, 1, 16, 0) X(4, 1, 16, 1) X(2, 1, 16, 0)   /* one column tile a wave, 16 waves: half the accumulators a lane (the fold's total fits) */ \
    X(3, 2, 8, 3) X(3, 2, 8, 7) X(3, 2, 8, 11)   /* tp8 loop A5b: 326 + the chain-init ring (gg_pf_kernel CR, Q6_K): 334 (11 VGPRs spill at the
    part fold; 434 spilled 176), its two-register ring CR2: 350, and CR with the last column tile's part total in LDS (TL): 366; bench pin only */
/* The running total in registers (measured 14.11., --perfwkpf, one card: the scratch-held total TS costs +30..110 % a launch,
 * more than the registers' spills). g_wkpf_ts (bench pin r4d_gg_wkpf_ts): 0 / 1 registers, 2 scratch.
 * The form: 322 (the stock geometry; the fastest part-order form at most dense shapes, 14.11.), whatever gg_pf picks; the bench
 * pin r4d_gg_wkpf_follow(1) makes it follow gg_pf's pick (the form timing). */
int g_wkpf_ts = 0;
int g_wkpf_follow = 0;
int g_wkpf_default = -1;   /* bench pin r4d_gg_wkpf_default: the form W's prefill rows run (0 = the stock kernel + fold; -1 the table) */
/* W's prefill form by (type, N, K) (the table below; every form computes the same bytes). Filled from --perfwkpf (one card, M 2048 /
 * 4096); a shape not listed runs DEFAULT_FORM. */
constexpr int kWkpfDefault = 326;
struct WkpfEnt { int ty, N, K, form; };
/* r8 (14.11., one card, ONE session per type group, the steady state: each arm timed after a >= 120 ms warm burst, median of 3 alternating rounds; runs/wmk2-s24/wq6 + wq58, tools/wqbest.py over M 2048 + 4096): Q6_K GPF 326 with the part fold at x0.98-1.04 of the stock kernel on every shape; Q8_0 GPF 414 at x0.89-0.93; Q5_K the gg_wq forms 9221 (MT 2 NT 2) / 9411 (MT 4 NT 1) or 326 at x1.05-1.13. Rank-0 weighted dense prefill vs int16's production forms (stock + its P0 table's 426 / 422): x1.063 (M 2048) / x1.064 (M 4096); r5-r7's table x1.16 (another harness). A shape not listed: kWkpfType (by type). */
const WkpfEnt kWkpfTab[] = {
    { GG_Q5_K, 512, 5120, 9221 }, { GG_Q5_K, 1024, 4096, 9221 }, { GG_Q5_K, 1280, 5120, 9411 }, { GG_Q5_K, 5120, 2048, 9411 },
    { GG_Q5_K, 8192, 1280, 326 }, { GG_Q6_K, 512, 5120, 326 }, { GG_Q6_K, 1024, 4096, 326 }, { GG_Q6_K, 1024, 5120, 326 },
    { GG_Q6_K, 1280, 5120, 326 }, { GG_Q6_K, 1536, 5120, 326 }, { GG_Q6_K, 5120, 512, 326 }, { GG_Q6_K, 5120, 768, 326 },
    { GG_Q6_K, 5120, 2048, 326 }, { GG_Q6_K, 8192, 1280, 326 }, { GG_Q6_K, 25600, 6144, 326 }, { GG_Q8_0, 1024, 5120, 414 },
    { GG_Q8_0, 1536, 5120, 414 }, { GG_Q8_0, 5120, 512, 414 }, { GG_Q8_0, 5120, 768, 414 }
};
/* a shape the table does not list (e.g. the drafter's q8_0 sidecar linears): the type's best form over the bench's shapes */
int kWkpfType(int ty) { return ty == GG_Q8_0 ? 414 : ty == GG_Q5_K ? 9411 : kWkpfDefault; }
int wkpf_form_tab(int ty, long long N, long long K) {
    for (const WkpfEnt& e : kWkpfTab)
        if (e.ty == ty && e.N == N && e.K == K) return e.form;
    return kWkpfType(ty);
}
template <int T, int MT, int NT, int WN, int FI>
int wkpf_launch_f(RadStream s, bool f32out, const GgTiledArgs& A) {
    const dim3 grid((unsigned)((A.M + 16 * MT - 1) / (16 * MT)), (unsigned)((A.N + 16 * NT * WN - 1) / (16 * NT * WN)));
    if (grid.y > 65535u) return R4D_WK_DECLINE;
    const unsigned lds = pf_lds<T>(MT) + ((FI & 8) && NT > 1 ? 32u * WN * MT * 8u * 4u : 0u);   /* TL: the waves' part totals */
    const bool ts = g_wkpf_ts == 2;
    if (ts) {
        if (f32out) return R4D_EMIT(s, (gg_pf_kernel<T, MT, NT, WN, float, 8, FI>), grid, dim3(32 * WN), lds, A);
        return R4D_EMIT(s, (gg_pf_kernel<T, MT, NT, WN, uint16_t, 8, FI>), grid, dim3(32 * WN), lds, A);
    }
    if (f32out) return R4D_EMIT(s, (gg_pf_kernel<T, MT, NT, WN, float, 0, FI>), grid, dim3(32 * WN), lds, A);
    return R4D_EMIT(s, (gg_pf_kernel<T, MT, NT, WN, uint16_t, 0, FI>), grid, dim3(32 * WN), lds, A);
}
template <int T>
int wkpf_launch_t(RadStream s, int code, bool f32out, const GgTiledArgs& A) {
    if (code >= 9000) return wq_launch_t<T>(s, code, f32out, A);   /* gg_wq_kernel (stage 3: the stock code at the stock occupancy) */
    if (code == 0) {   /* the stock WMMA kernel (gg_wm_kernel, MT 3) with the part fold */
        const dim3 grid((unsigned)((A.M + 47) / 48), (unsigned)((A.N + kWmBN - 1) / kWmBN));
        if (grid.y > 65535u) return R4D_WK_DECLINE;
        const unsigned lds = pf_lds<T>(3);
        if (f32out) return R4D_EMIT(s, (gg_wm_kernel<T, 3, false, float>), grid, dim3(256), lds, A);
        return R4D_EMIT(s, (gg_wm_kernel<T, 3, false, uint16_t>), grid, dim3(256), lds, A);
    }
#define WKPF_L(mt, nt, wn, fi) if (code == pf_code(mt, nt, wn, fi, 0)) return wkpf_launch_f<T, mt, nt, wn, fi>(s, f32out, A);
    WKPF_FORMS(WKPF_L)
#undef WKPF_L
    return wkpf_launch_f<T, 3, 2, 8, 0>(s, f32out, A);   /* 322, the stock geometry */
}
std::atomic<int> g_wkpf_last{0};
}  // namespace

int r4d_gg_wkpf_run(RadStream s, int ty, bool f32out, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w,
                    long long w_ld, void* y, long long y_ld, long long M, long long N, long long K, int form) {
    if ((ty != GG_Q5_K && ty != GG_Q6_K && ty != GG_Q8_0) || !x_al || K % (2 * kWmS) || M < 1 || M > 0x7fffffff || N > 0x7fffffff)
        return R4D_WK_DECLINE;
    GgTiledArgs A{};
    A.x = x; A.x_ld = x_ld;
    A.w = w; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
    A.y = y; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = 1; A.tab_bytes = 0;
    if (!g_wkpf_follow) form = g_wkpf_default >= 0 ? g_wkpf_default : wkpf_form_tab(ty, N, K);
    /* DRAFTER track 18.11.2026 (r4d_selftest --perfwkpf, one card, W us 414 -> 214 at M 56 / 80 / 120): the DSpark drafter's K-heavy q8_0
     * linears (DLW sidecar: q_a 1280x5120 63.4 / 63.1 / 63.3 -> 45.4 / 45.2 / 45.9, o_a 1024x4096 51.8 / 51.7 / 51.5 -> 36.7 / 37.0 / 36.8,
     * kv 512x5120 62.8 / 62.4 / 61.8 -> 44.2 / 44.3 / 44.0, shexp 1536x5120 62.2 / 62.4 / 63.0 -> 44.7 / 44.8 / 45.7, 1024x5120 62.5 / 62.8 /
     * 62.9 -> 44.4 / 44.8 / 44.8) at a drafting lane's 10-32 sequences x 5 rows run one column tile a wave in 16 waves; the same bytes (every
     * W form computes the part order). Not under a bench pin. */
    if (!g_wkpf_follow && g_wkpf_default < 0 && ty == GG_Q8_0 && K >= 4096 && N <= 2048 && M >= 49 && M <= 160) form = pf_code(2, 1, 16, 0, 0);
    if (r4d_gg_wk_cif_for(ty, K)) {   /* lever CIF (round 196): the q6_K table's form 326 (MT 3 NT 2 WN 8, folds interleaved) in
                                                     * the chain-init-free decode, whatever the bench pins say (one form: the decode band's bytes) */
        g_wkpf_last.store(pf_code(3, 2, 8, 1, 0) + 32000, std::memory_order_relaxed);
        const dim3 grid((unsigned)((A.M + 47) / 48), (unsigned)((A.N + 255) / 256));   /* wkpf_launch_f's at MT 3 NT 2 WN 8 (no TS pin) */
        if (grid.y > 65535u) return R4D_WK_DECLINE;
        const unsigned lds = pf_lds<GG_Q6_K>(3);
        if (f32out) return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, float, 0, 33>), grid, dim3(256), lds, A);
        return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, uint16_t, 0, 33>), grid, dim3(256), lds, A);
    }
    g_wkpf_last.store(form, std::memory_order_relaxed);
    switch (ty) {
    case GG_Q8_0: return wkpf_launch_t<GG_Q8_0>(s, form, f32out, A);
    case GG_Q6_K: return wkpf_launch_t<GG_Q6_K>(s, form, f32out, A);
    default: return wkpf_launch_t<GG_Q5_K>(s, form, f32out, A);
    }
}
/* Lever Q6IL (round 44): the prefill rows (and every call the decode band's IL forms decline) on the tile-interleaved q6_K -- GPF
 * form 326 (MT 3 NT 2 WN 8, the folds interleaved: the q6_K table's form at every DeepSeek-V4.1 shape) with the part fold and FI bit
 * 16 (Wq6Il2 + the tile pointers): the part order, the bytes of the native form's 326 (and of every other part-order form). The
 * bench pins (r4d_gg_wkpf_default / follow / ts) do not apply: one form. */
int r4d_gg_wkpf_run_il(RadStream s, int ty, bool f32out, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w, void* y,
                       long long y_ld, long long M, long long N, long long K) {
    if ((ty != GG_Q6_K && ty != GG_Q8_0 && ty != GG_Q5_K) || !x_al || K % (2 * kWmS) || M < 1 || M > 0x7fffffff || N > 0x7fffffff || N % 16) return R4D_WK_DECLINE;
    GgTiledArgs A{};
    A.x = x; A.x_ld = x_ld;
    A.w = w; A.wtab = nullptr; A.w_ld = ty == GG_Q8_0 ? K / 32 * 34 : ty == GG_Q5_K ? K / 256 * 176 : K / kWmS * kIl6R; A.w_es = 0;
    A.y = y; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = 1; A.tab_bytes = 0;
    if (ty == GG_Q8_0) {   /* lever Q8IL (round 44): the native q8_0 rows' forms -- the table's 414 (MT 4 NT 1 WN 16), the drafter's K-heavy rule 214 */
        if (f32out) return R4D_WK_DECLINE;
        const bool f214 = K >= 4096 && N <= 2048 && M >= 49 && M <= 160;
        g_wkpf_last.store((f214 ? pf_code(2, 1, 16, 0, 0) : pf_code(4, 1, 16, 0, 0)) + 16000, std::memory_order_relaxed);
        return f214 ? wkpf_launch_f<GG_Q8_0, 2, 1, 16, 16>(s, false, A) : wkpf_launch_f<GG_Q8_0, 4, 1, 16, 16>(s, false, A);
    }
    if (ty == GG_Q5_K) {   /* lever Q5IL (round 45): the native q5_K table's forms (kWkpfTab) -- gg_wq 9221 (MT 2 NT 2) / 9411 (MT 4 NT 1) or GPF 326 */
        if (f32out) return R4D_WK_DECLINE;
        const int form = wkpf_form_tab(GG_Q5_K, N, K);
        g_wkpf_last.store(form + 16000, std::memory_order_relaxed);
        if (form == 9221) return wq_launch_f<GG_Q5_K, 2, 2, 8, 16>(s, false, A);
        if (form == 9411) return wq_launch_f<GG_Q5_K, 4, 1, 8, 16>(s, false, A);
        return wkpf_launch_f<GG_Q5_K, 3, 2, 8, 17>(s, false, A);
    }
    const bool cif = r4d_gg_wk_cif_for(GG_Q6_K, K);   /* lever CIF (round 196): FI 49 = 17 + 32, the chain-init-free decode */
    g_wkpf_last.store(pf_code(3, 2, 8, 1, 0) + (cif ? 48000 : 16000), std::memory_order_relaxed);
    const dim3 grid((unsigned)((A.M + 47) / 48), (unsigned)((A.N + 255) / 256));
    if (grid.y > 65535u) return R4D_WK_DECLINE;
    const unsigned lds = pf_lds<GG_Q6_K>(3);
    if (cif) {
        if (f32out) return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, float, 0, 49>), grid, dim3(256), lds, A);
        return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, uint16_t, 0, 49>), grid, dim3(256), lds, A);
    }
    if (f32out) return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, float, 0, 17>), grid, dim3(256), lds, A);
    return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, 3, 2, 8, uint16_t, 0, 17>), grid, dim3(256), lds, A);
}
/* Lever HPF (round 197): the IL q6_K head (f32 out) in another IL prefill geometry -- MT 16-row tiles a block (the kernel runs the live
 * tiles only), NT column tiles a wave, WN waves; FI 17 (folds interleaved + IL) as form 326. r197d prices them against 326 and the served
 * decode codes at 1..64 rows (the head's 32320 x 5120 rank shard). */
template <int MT, int NT, int WN>
static int wkpf_il_head_f(RadStream s, const GgTiledArgs& A) {
    const dim3 grid((unsigned)((A.M + 16 * MT - 1) / (16 * MT)), (unsigned)((A.N + 16 * NT * WN - 1) / (16 * NT * WN)));
    if (grid.y > 65535u) return R4D_WK_DECLINE;
    g_wkpf_last.store(pf_code(MT, NT, WN, 1, 0) + 16000, std::memory_order_relaxed);
    return R4D_EMIT(s, (gg_pf_kernel<GG_Q6_K, MT, NT, WN, float, 0, 17>), grid, dim3(32 * WN), pf_lds<GG_Q6_K>(MT), A);
}
int r4d_gg_wkpf_run_il_head(RadStream s, int form, const uint16_t* x, long long x_ld, int x_al, const uint8_t* w, void* y, long long y_ld,
                            long long M, long long N, long long K) {
    if (form == 326 || r4d_gg_wk_cif_for(GG_Q6_K, K)) return r4d_gg_wkpf_run_il(s, GG_Q6_K, true, x, x_ld, x_al, w, y, y_ld, M, N, K);
    if (!x_al || K % (2 * kWmS) || M < 1 || M > 0x7fffffff || N > 0x7fffffff || N % 16) return R4D_WK_DECLINE;
    GgTiledArgs A{};
    A.x = x; A.x_ld = x_ld;
    A.w = w; A.wtab = nullptr; A.w_ld = K / kWmS * kIl6R; A.w_es = 0;
    A.y = y; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = 1; A.tab_bytes = 0;
    switch (form) {
    case 226: return wkpf_il_head_f<2, 2, 8>(s, A);
    case 126: return wkpf_il_head_f<1, 2, 8>(s, A);
    case 316: return wkpf_il_head_f<3, 1, 8>(s, A);
    case 216: return wkpf_il_head_f<2, 1, 8>(s, A);
    case 325: return wkpf_il_head_f<3, 2, 4>(s, A);
    case 315: return wkpf_il_head_f<3, 1, 4>(s, A);
    default: return R4D_WK_DECLINE;
    }
}
extern "C" int r4d_gg_wkpf_last() { return g_wkpf_last.load(std::memory_order_relaxed); }
extern "C" void r4d_gg_wkpf_ts(int v) { g_wkpf_ts = v == 1 || v == 2 ? v : 0; }
extern "C" void r4d_gg_wkpf_follow(int on) { g_wkpf_follow = on ? 1 : 0; }
extern "C" void r4d_gg_wkpf_default(int form) { g_wkpf_default = form; }
