/* Canonical MXFP4 experts: packed E2M1 codes and E8M0 bytes remain in their
 * source layout, including mapped host expert tables. A wave decodes packed
 * words into exact E4M3 staging bytes for FP8 WMMA. Activation then weight
 * scales fold in F32 per 32 values, matching the reference grouping. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_mxfp4.h"
#include <climits>
#include <algorithm>
#include <cstring>
#include <cstdlib>

namespace {
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
    int stage_out, out16;
    int i8;   /* DRAFTER round 242: int8 activations (quant_act_i8g) on the iu8 P64 form */
    int fch;  /* DRAFTER round 243, lever FCH: the a8 P64 form's fp8 chunk chain (rule B) */
};
__device__ const uint8_t* entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}
/* E2M1 values are exactly representable in E4M3. Stage those codes directly,
 * use FP8 WMMA, and fold each 32-wide E8M0 scale into the F32 accumulator.
 * No persistent expansion or checkpoint relayout is needed. */
/* Eight codes of a packed word to their E4M3 bytes in k order, by table (r4d_mxfp4.h, v_perm on
 * the magnitude): the bytes of the bytewise arithmetic decode in about a third of the
 * instructions. */
#ifndef R4D_I8_X
#define R4D_I8_X 0   /* bench-only diagnostics (WRONG values; xeon r242j/n): 1 fp8 WMMA in the iu8 forms, 2 the fp8 decode,
                      * 3 the chunk chain without its span check, 4 no compute at all (staging only, both forms) */
#endif
#ifndef R4D_P64_X
#define R4D_P64_X 0  /* DRAFTER round 243 bench-only diagnostics of the P64 form's a8 path (WRONG values): 5 compute only (no load /
                      * store of a stage, barriers kept), 6 the fold as one add a row (raw summed, no scale products), 7 no
                      * sched_barrier between a stage's 32-groups, 8 = 5 + 6, 9 no A staging after stage 0 (weights staged), 10 no
                      * weight staging after stage 0 (A staged) */
#endif
template <bool I8 = false>
__device__ __forceinline__ uint2 mx_codes8(uint32_t packed, uint32_t d = 0) {
    uint32_t lo, hi;
    if constexpr (I8 && R4D_I8_X != 2) r4d_mxfp4_unpack8_i8(packed, &lo, &hi, d);
    else r4d_mxfp4_unpack8_exact(packed, &lo, &hi);
    return uint2{ lo, hi };
}
/* DRAFTER round 243 (lever FCH, rule B): eight e2m1 codes -> eight E4M3 bytes of the value x 2^d (d <= 3: at most 6 x 8 = 48,
 * exact in E4M3), by the exact table with d added to each non-zero entry's exponent field. I8 = 3 of the P64 form. */
template <int I8>
__device__ __forceinline__ uint2 mx_codes8x(uint32_t packed, uint32_t d) {
    if constexpr (I8 == 3) {
        uint32_t lo, hi;
        r4d_mxfp4_unpack8_t(packed, R4D_MXFP4_MAG0_LO + d * 0x08080800u, R4D_MXFP4_MAG0_HI + d * 0x08080808u, &lo, &hi);
        return uint2{ lo, hi };
    } else
        return mx_codes8<(I8 != 0)>(packed, d);
}
/* The row-group form: a one-wave block per (16 columns, 16 sorted rows), the rows split at each
 * expert boundary. */
__global__ void moe_mxfp4_fp8_kernel(const uint8_t* a, const float* as, const void* w0,
                                     const void* s0, const void* w1, const void* s1,
                                     const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    __shared__ __align__(16) uint8_t aa[16 * 136], bb[16 * 136];
    const int tid = threadIdx.x, lane = tid & 31, col0 = blockIdx.x * 16;
    const int first = blockIdx.y * 16, group_end = min((int)(blockIdx.y + 1) * 16, m.T);
    for (int start = first; start < group_end;) {
        if (sorted[start] < 0 || offset[m.experts] <= start) {
            if (tid < 16 && col0 + tid < m.N) y[(long)start * m.yr + col0 + tid] = 0;
            ++start;
            continue;
        }
        int lo = 0, hi = m.experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (offset[mid] <= start)
                lo = mid;
            else
                hi = mid;
        }
        const int cls = lo & 1, end = min(group_end, offset[lo + 1]);
        if (end <= start) return;
        const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
        const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
        if (!w) {   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
            start = end;
            continue;
        }
        auto total = r4d_fp8::acc_zero();
        for (int kb = 0; kb < m.k[cls]; kb += 128) {
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int ar = start + r < end && sorted[start + r] >= 0
                                   ? (m.sorted_a ? start + r : sorted[start + r] / m.topk)
                                   : -1;
                uint2 av{};
                if (ar >= 0 && ar < m.Arows) __builtin_memcpy(&av, a + (long)ar * m.ar + kb + d, 8);
                *reinterpret_cast<uint2*>(aa + r * 136 + d) = av;
            }
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int n = col0 + r, part = n / (m.N / m.parts), within = n % (m.N / m.parts);
                const int wn = part * (m.n[cls] / m.parts) + within;
                uint32_t packed = 0;
                if (n < m.N && within < m.n[cls] / m.parts)
                    __builtin_memcpy(&packed, w + (long)wn * m.wrow[cls] + (kb + d) / 2, 4);
                *reinterpret_cast<uint2*>(bb + r * 136 + d) = mx_codes8(packed);
            }
            __syncthreads();
            const int n = col0 + (lane & 15), part = n / (m.N / m.parts),
                      within = n % (m.N / m.parts);
            const int wn = part * (m.n[cls] / m.parts) + within;
            const bool valid = n < m.N && within < m.n[cls] / m.parts;
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int exp = valid ? ws[(long)wn * m.srow[cls] + kb / 32 + group] : 127;
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, 0, k, lane),
                                       r4d_fp8::frag<128>(bb, 0, k, lane), raw);
                // E8M0 maps directly to the F32 exponent field; code zero is 2^-127,
                // a representable subnormal, and code 255 is NaN.
                const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                    : exp      ? ((uint32_t)exp << 23)
                                                               : 0x00400000u);
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = start + (lane >> 4) * 8 + row;
                    if (r < end) {
                        const int ar = sorted[r] < 0 ? -1 : m.sorted_a ? r : sorted[r] / m.topk;
                        if (ar >= 0 && ar < m.Arows)
                            total[row] += raw[row] * as[(long)ar * m.asr + kb / 128] * scale;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = start + (lane >> 4) * 8 + row, n = col0 + (lane & 15);
            if (r < end && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
        }
        start = end;
    }
}

/* An expert's weight and exponent rows reached through entry() are generic pointers, so their loads
 * compile to flat loads, which every LDS wait (s_wait_dscnt) also waits for: a barrier then stalls
 * on the prefetch. The tables hold device or device-mapped host addresses, so a global load reads
 * the same bytes. Byte-aligned, as a stacked plane's row pitch may be odd. */
typedef r4d_u32x4 mx_g16 __attribute__((aligned(1)));
typedef uint32_t mx_g4 __attribute__((aligned(1)));
__device__ __forceinline__ r4d_u32x4 mx_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g16*)p;
}
__device__ __forceinline__ uint32_t mx_ldg4(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g4*)p;
}
/* The GLM prefill form: jobs of 32 rows of one expert by 64 columns, eight waves, with its loads a
 * stage ahead. Expert e begins at job floor(offset[e]/32)+e: the extra job per expert bounds the
 * padding without a prefix-sum pass, and every live job owns one row tile of one expert, so hot
 * experts still spread across independent blocks. A job's row table resolves into LDS once; the
 * next 128 of K (activation bytes, weight codes, an exponent dword a column, the activation
 * scales) is loaded into registers while the current stage computes from LDS, where a form that
 * loads after the barrier waits on three dependent latencies a stage: the routing entry, the
 * activation row it names, and the exponent bytes. A job begins at its first row even when that
 * slot is dropped; rows are independent, so the bytes are the same.
 * The exponents are decoded once, at staging; the fold carries no row predicate, the epilogue
 * writes a dropped row's zero instead.
 * One stage ahead only: a deeper prefetch measured slower on the expert-major forms. The barriers
 * order LDS only (lds_barrier), so the prefetch stays in flight across them and L0 keeps the
 * activation rows the next column block reads. */
__global__ __launch_bounds__(256)
    R4D_WAVES(16) void moe_mxfp4_prefill_kernel(const uint8_t* a, const float* as, const void* w0,
                                                const void* s0, const void* w1, const void* s1,
                                                const int* sorted, const int* offset, uint16_t* y,
                                                MxMeta m) {
    constexpr int BN = 64, BM = 32, Threads = 256, P = 136;
    static_assert(BM * 128 / 16 == Threads && BN * 64 / 16 == Threads,
                  "one 16-byte chunk a thread and operand");
    __shared__ __align__(16) uint8_t aa[BM * P], bb[BN * P];
    __shared__ __align__(16) float ss[4 * BN];
    __shared__ float sa[BM];
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col0 = blockIdx.x * BN;
    const int wave_col = wave & 3, wave_row = wave >> 2;
    const int job = blockIdx.y, tail = offset[m.experts] / BM + m.experts;
    if (job >= tail) {
        const int r0 = offset[m.experts] + (job - tail) * BM;
        for (int r = r0; r < min(r0 + BM, m.T); ++r)
            if (tid < BN && col0 + tid < m.N) y[(long)r * m.yr + col0 + tid] = 0;
        return;
    }
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (offset[mid] / BM + mid <= job)
            lo = mid;
        else
            hi = mid;
    }
    const int first = offset[lo] + (job - (offset[lo] / BM + lo)) * BM,
              end = min(first + BM, offset[lo + 1]);
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    // The block's columns are fixed, so each thread's weight row and exponent row are too.
    const int wcol = tid >> 2, wd = (tid & 3) * 16, wn_c = col0 + wcol, wn_w = wn_c % pw;
    const bool wvalid = wn_c < m.N && wn_w < cw;
    const uint8_t* wp = w + (long)((wn_c / pw) * cw + wn_w) * m.wrow[cls] + wd;
    const int en_c = col0 + tid, en_w = en_c % pw;
    const bool evalid = tid < BN && en_c < m.N && en_w < cw;
    const uint8_t* ep = ws + (long)((en_c / pw) * cw + en_w) * m.srow[cls];
    lds_barrier();
    const int arow = tid >> 3, ad = (tid & 7) * 16, a_src = src[arow];
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + ad;
    const int sa_row = tid - BN, sa_src = sa_row >= 0 && sa_row < BM ? src[sa_row] : -1;
    const float* asp = as + (long)max(sa_src, 0) * m.asr;
    const int rowbase = wave_row * 16 + (lane >> 4) * 8, mycol = wave_col * 16 + (lane & 15);
    const bool live = first + wave_row * 16 < end;
    bool rv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
    r4d_u32x4 ra, rw;
    uint32_t rs = 0x7f7f7f7fu;
    float rsa = 0;
    auto load = [&](int k0) {
        ra = r4d_u32x4{ 0, 0, 0, 0 };
        if (a_src >= 0) __builtin_memcpy(&ra, ap + k0, 16);
        rw = r4d_u32x4{ 0, 0, 0, 0 };
        if (wvalid) rw = mx_ldg16(wp + k0 / 2);
        if (evalid) rs = mx_ldg4(ep + k0 / 32);
        if (sa_src >= 0) rsa = asp[k0 / 128];
    };
    auto store = [&]() {
        *reinterpret_cast<r4d_u32x4*>(aa + arow * P + ad) = ra;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint2*>(bb + wcol * P + 2 * wd + 8 * t) = mx_codes8(rw[t]);
        if (tid < BN) {
            // E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
            // subnormal, and code 255 is NaN.
            float sc[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t exp = (rs >> (8 * g)) & 0xffu;
                sc[g] = __uint_as_float(exp == 255 ? 0x7fc00000u : exp ? (exp << 23) : 0x00400000u);
            }
            *reinterpret_cast<float4*>(ss + 4 * tid) = make_float4(sc[0], sc[1], sc[2], sc[3]);
        }
        if (sa_row >= 0 && sa_row < BM) sa[sa_row] = rsa;
    };
    auto total = r4d_fp8::acc_zero();
    load(0);
    for (int k0 = 0; k0 < kc; k0 += 128) {
        store();
        lds_barrier();
        if (k0 + 128 < kc) load(k0 + 128);
        if (live) {
            const float4 sc4 = *reinterpret_cast<const float4*>(ss + 4 * mycol);
            const float scales[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            float activation[8];
#pragma unroll
            for (int row = 0; row < 8; ++row) activation[row] = sa[rowbase + row];
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, wave_row * 16, k, lane),
                                       r4d_fp8::frag<128>(bb, wave_col * 16, k, lane), raw);
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                for (int row = 0; row < 8; ++row)
                    total[row] += raw[row] * activation[row] * scales[group];
                // Two groups' WMMA chains at a time: with all four in flight the kernel takes 104
                // VGPRs, 12 waves a SIMD at gfx1201's 24-register granule instead of 16.
                if (group == 1) sched_barrier();
            }
        }
        lds_barrier();
    }
#pragma unroll
    for (int row = 0; row < 8; ++row) {
        const int r = first + rowbase + row, n = col0 + mycol;
        if (r < end && n < m.N) y[(long)r * m.yr + n] = rv[row] ? f32_to_bf16(total[row]) : 0;
    }
}

/* The wide prefill form (P64): jobs of BM rows of one expert, blocks of BN columns, eight waves
 * as BM/16 row waves times 8/(BM/16) column waves, so a wave holds BN/(16*column waves) tiles of
 * 16x16 and reuses each A fragment across them. M32N64 reads every expert slice once per 32 rows
 * and a fragment pair per WMMA pair; at 57 rows an expert (2048 tokens) BM 64 halves the slice
 * reads, and a row wave past the run's end skips its compute, so the taller job costs no WMMA.
 *
 * Resident (K <= 256, down): the job's whole A tile sits in LDS for the block's CT column tiles,
 * walked as one stage sequence whose next stage (weight codes, exponents) is loaded while the
 * current one computes, across tile boundaries; A is read once per CT tiles instead of once per
 * column block. Otherwise (gate_up) A streams with the weights, a stage ahead.
 *
 * Each element keeps the row-group form's sequence: per 128 of K in order, per 32-wide group a
 * fresh WMMA pair from zero, folded as (raw * activation scale) * E8M0 scale and added, two
 * roundings and an add (the unit is built -ffp-contract=off). The tiles of a wave are separate
 * accumulators, so no element sees another order. `stage_out` writes the output through LDS in
 * 16-byte rows instead of a lane's 2-byte column stores. */
template <int BM, int BN, int StageK, int CT, bool Resident>
struct MxP64 {
    static constexpr int Threads = 256, WR = BM / 16, WC = 8 / WR, TC = BN / (16 * WC),
                         KB = StageK / 128;
    static constexpr int KR = 256, AK = Resident ? KR : StageK, PA = AK + 8, PB = StageK + 8,
                         PO = 2 * BN + 16;
    static constexpr int TPA = Threads / BM, ACh = StageK / 16 / TPA, RCh = KR / 16 / TPA;
    static constexpr int TPW = Threads / BN, WCh = StageK / 32 / TPW,
                         SAK = Resident ? KR / 128 : KB;
    static constexpr int BB = BN * PB > BM * PO ? BN * PB : BM * PO;
    static constexpr int Lds = BM * PA + 16 * KB * BN + 4 * SAK * BM + BB + 4 * BM;
    // The waves a SIMD the LDS admits (128 KiB a WGP, a block's eight waves over four SIMDs):
    // stating it keeps the compiler from trading the stage registers for waves it cannot get.
    static constexpr int Waves = 2 * (131072 / Lds > 8 ? 8 : 131072 / Lds);
};
/* DRAFTER lever MXJ (26.11.2026): the live-jobs grid of the P64 form (template Compact). Job j names the call's j-th live
 * job (an expert's rows in BM-row tiles, experts in order), then the BM-row tiles past offset[experts] (dropped slots,
 * zeroed); a block past both exits. One parallel read of offset[0 .. E] (two experts a thread, E <= 512) and a block scan
 * of the experts' tile counts replace the per-block binary search's ~log2(E) DEPENDENT offset reads, and the grid is
 * ceil(T / BM) + min(E, T) + 1 jobs instead of ceil(T / BM) + E (at decode heights most of those E name no row). The job's
 * rows and columns, and every element's sequence, are the P64 form's: no byte moves. Returns 0 exit, 1 live, 2 tail;
 * *e / *first / *end are the live job's expert and rows, *first the tail job's first row. 256 threads (8 waves of 32). */
template <int BM>
__device__ __forceinline__ int mx_live_job(const int* offset, int E, int T, int job, int* sh, int* e, int* first,
                                           int* end) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, e0 = 2 * tid;
    const int o0 = e0 < E ? offset[e0] : 0, o1 = e0 < E ? offset[e0 + 1] : 0,
              o2 = e0 + 1 < E ? offset[e0 + 2] : 0, oe = offset[E];
    const int c0 = e0 < E ? (o1 - o0 + BM - 1) / BM : 0, c1 = e0 + 1 < E ? (o2 - o1 + BM - 1) / BM : 0;
    int v = c0 + c1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up(v, d, 32);
        if (lane >= d) v += t;
    }
    if (lane == 31) sh[wave] = v;
    if (tid == 0) sh[8] = -1;
    lds_barrier();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int s = sh[w];
        total += s;
        if (w < wave) base += s;
    }
    const int excl = base + v - c0 - c1;
    if (job >= excl && job < excl + c0) {
        sh[8] = e0;
        sh[9] = o0 + (job - excl) * BM;
        sh[10] = o1;
    } else if (job >= excl + c0 && job < excl + c0 + c1) {
        sh[8] = e0 + 1;
        sh[9] = o1 + (job - excl - c0) * BM;
        sh[10] = o2;
    }
    lds_barrier();
    const int le = sh[8];
    if (le >= 0) {
        *e = le;
        *first = sh[9];
        *end = min(sh[9] + BM, sh[10]);
        return 1;
    }
    const int r0 = oe + (job - total) * BM;
    if (job < total || r0 >= T) return 0;
    *first = r0;
    return 2;
}
/* DRAFTER round 242, template I8 (the iu8 twin, rule B): the same jobs, tiles and stages on int8 operands. The activations are
 * int8 with an f32 scale a (row, 128 of K) (quant_act_i8g). A weight column's four E8M0 of a 128-chunk span at most 3 in the
 * release (layer 3: every (column, chunk) of 32 experts, 99.9 % span <= 1; whole rows <= 3). The E2M1 codes are staged as exact
 * int8 of twice the value (r4d_mxfp4_unpack8_i8); a 32-group is a v_wmma_i32_16x16x16_iu8 pair from zero (|sum| <= 32 x 12 x
 * 127), and the chunk's four sums are combined in int32 as sum_g << (E_g - min) (exact for a span <= 12), then folded once:
 * total += (acc x 2^(min - 128)) x activation scale (fma), where the fp8 form folds every group. A wave whose columns span
 * more (or hold code 255) folds each group with its own 2^(E8M0 - 128) for that chunk. Exact int32 sums either way. */
template <int BM, int BN, int StageK, int CT, bool Resident, bool Compact = false, int I8 = 0, int PF = 1>
__global__ __launch_bounds__(256)
    R4D_WAVES((MxP64<BM, BN, StageK, CT, Resident>::Waves)) void moe_mxfp4_p64_kernel(
        const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
        const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    using G = MxP64<BM, BN, StageK, CT, Resident>;
    constexpr int Threads = G::Threads, WC = G::WC, TC = G::TC, KB = G::KB, AK = G::AK, PA = G::PA,
                  PB = G::PB;
    /* I8: 0 the a8 form; 1 / 2 the iu8 twin's group fold / chunk chain (round 242); 3 lever FCH (round 243): the chunk chain on
     * the a8 form's fp8 operands (E4M3 codes x 2^(E8M0 - chunk min), fp8 WMMA, one fold a 128; rule B). */
    constexpr bool IQ = I8 == 1 || I8 == 2, CH = I8 == 2 || I8 == 3;
    constexpr int PO = G::PO, TPA = G::TPA, TPW = G::TPW, SAK = G::SAK;
    static_assert(BM % 16 == 0 && 8 % G::WR == 0 && TC >= 1 && TC * 16 * WC == BN &&
                      CT >= 1 && G::ACh >= 1 && G::WCh >= 1 && BN * KB <= Threads &&
                      BM * SAK <= Threads && G::Lds <= 65536,
                  "stage chunks must divide evenly over the block, in 64 KiB of LDS");
    __shared__ __align__(16) uint8_t aa[BM * PA], bb[G::BB];
    __shared__ __align__(16) float ss[4 * KB * BN], sa[SAK * BM];
    __shared__ float ss128[I8 ? KB * BN : 1];   /* the iu8 twin: 2^(chunk min - 128), negative = the 32-group form */
    __shared__ int sflag[2];   /* the iu8 twin: a stage holds a column chunk spanning more than 3 (parity of the stage) */
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wave_row = wave / WC,
              wave_col = wave % WC;
    const int colb = blockIdx.x * (BN * CT), job = blockIdx.y;
    int lo = 0, first = 0, end = 0;
    if constexpr (Compact) {
        __shared__ int jsh[11];
        const int kind = mx_live_job<BM>(offset, m.experts, m.T, job, jsh, &lo, &first, &end);
        if (kind == 0) return;
        if (kind == 2) {
            const int r0 = first, rows = min(r0 + BM, m.T) - r0;
            for (int i = tid; i < rows * BN * CT; i += Threads) {
                const int n = colb + i % (BN * CT);
                if (n < m.N) y[(long)(r0 + i / (BN * CT)) * m.yr + n] = 0;
            }
            return;
        }
    } else {
        const int tail = offset[m.experts] / BM + m.experts;
        if (job >= tail) {
            const int r0 = offset[m.experts] + (job - tail) * BM, rows = min(r0 + BM, m.T) - r0;
            for (int i = tid; i < rows * BN * CT; i += Threads) {
                const int n = colb + i % (BN * CT);
                if (n < m.N) y[(long)(r0 + i / (BN * CT)) * m.yr + n] = 0;
            }
            return;
        }
        int hi = m.experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (offset[mid] / BM + mid <= job)
                lo = mid;
            else
                hi = mid;
        }
        first = offset[lo] + (job - (offset[lo] / BM + lo)) * BM;
        end = min(first + BM, offset[lo + 1]);
    }
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    lds_barrier();
    // A thread's A chunks share one row and its weight chunks one column, so each keeps a single
    // row pointer; neighbouring threads cover neighbouring 16 bytes, as one coalesced row.
    const int arow = tid / TPA, a0 = tid % TPA, a_src = src[arow];
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + a0 * 16;
    const int wcol = tid / TPW, w0c = tid % TPW, ecol = tid / KB, ekb = tid % KB, skb = tid / BM;
    const int sa_src = tid < BM * SAK ? src[tid % BM] : -1;
    const float* asp = as + (long)max(sa_src, 0) * m.asr;
    const int rowbase = wave_row * 16 + (lane >> 4) * 8, colw = wave_col * 16 * TC;
    const bool live = first + wave_row * 16 < end;
    const uint8_t *wp = w, *ep = ws, *wep = ws;
    bool wvalid = false, evalid = false;
    auto columns = [&](int col0) {
        const int wn = col0 + wcol, wi = wn % pw, en = col0 + ecol, ei = en % pw;
        wvalid = wn < m.N && wi < cw;
        wp = w + (long)((wn / pw) * cw + wi) * m.wrow[cls] + w0c * 16;
        if constexpr (CH) wep = ws + (long)((wn / pw) * cw + wi) * m.srow[cls];
        evalid = tid < BN * KB && en < m.N && ei < cw;
        ep = ws + (long)((en / pw) * cw + ei) * m.srow[cls];
    };
    if constexpr (Resident) {
#pragma unroll
        for (int i = 0; i < G::RCh; ++i) {
            const int d = (a0 + i * TPA) * 16;
            r4d_u32x4 v{ 0, 0, 0, 0 };
            if (a_src >= 0 && d < kc) __builtin_memcpy(&v, ap + i * TPA * 16, 16);
            *reinterpret_cast<r4d_u32x4*>(aa + arow * PA + d) = v;
        }
        if (tid < BM * SAK) sa[tid] = sa_src >= 0 && skb * 128 < kc ? asp[skb] : 0;
    }
    const int ksn = (kc + StageK - 1) / StageK,
              tiles = min(CT, (m.N - colb + BN - 1) / BN), S = tiles * ksn;   /* CT 1 unless Resident, or lever MXJ's
                                                                                 * streamed column tiles (r241: CT > 1 with A re-staged a stage) */
    /* A stage's registers between its global loads and its LDS store. PF 2 (DRAFTER lever PF2, round 243): two sets, the loads
     * of stage s + 2 issued right after stage s is stored, so two stages of loads are in flight across a compute (rule A: the
     * same bytes land in the same LDS places before the same compute). */
    struct Regs {
        r4d_u32x4 ra[Resident ? 1 : G::ACh], rw[G::WCh];
        uint32_t rew[I8 ? G::WCh : 1];   /* the iu8 twin: a code chunk's own column's E8M0 dword of its 128-chunk */
        uint32_t re;
        float rsa;
    };
    Regs R0, R1;
    int sidx = 0;                     /* the iu8 twin: the stage store() stages */
    int cur = -1;
    int nst = 0;   /* stores done (diagnostics 9 / 10) */
    constexpr bool kXA = !I8 && R4D_P64_X == 9, kXW = !I8 && R4D_P64_X == 10;
    auto load = [&](int s, Regs& R) {
        auto& ra = R.ra; auto& rw = R.rw; auto& rew = R.rew; auto& re = R.re; auto& rsa = R.rsa;
        const int tile = s / ksn, k0 = (s - tile * ksn) * StageK;
        const bool skipA = kXA && s > 0, skipW = kXW && s > 0;
        if (tile != cur) {
            cur = tile;
            columns(colb + tile * BN);
        }
        if constexpr (!Resident) if (!skipA) {
#pragma unroll
            for (int i = 0; i < G::ACh; ++i) {
                ra[i] = r4d_u32x4{ 0, 0, 0, 0 };
                if (a_src >= 0 && k0 + (a0 + i * TPA) * 16 < kc)
                    __builtin_memcpy(&ra[i], ap + k0 + i * TPA * 16, 16);
            }
            rsa = 0;
            if (tid < BM * KB) rsa = sa_src >= 0 && k0 + skb * 128 < kc ? asp[k0 / 128 + skb] : 0;
        }
        if (skipW) return;
#pragma unroll
        for (int i = 0; i < G::WCh; ++i) {
            rw[i] = r4d_u32x4{ 0, 0, 0, 0 };
            if (wvalid && k0 + (w0c + i * TPW) * 32 < kc)
                rw[i] = mx_ldg16(wp + k0 / 2 + i * TPW * 16);
            if constexpr (CH) {
                rew[i] = 0x7f7f7f7fu;
                if (wvalid && k0 + (w0c + i * TPW) * 32 < kc) rew[i] = mx_ldg4(wep + ((k0 / 32 + w0c + i * TPW) & ~3));
            }
        }
        re = 0x7f7f7f7fu;
        if (evalid && k0 + ekb * 128 < kc) re = mx_ldg4(ep + (k0 + ekb * 128) / 32);
    };
    auto store = [&](Regs& R) {
        auto& ra = R.ra; auto& rw = R.rw; auto& rew = R.rew; auto& re = R.re; auto& rsa = R.rsa;
        (void)ra; (void)rew; (void)rsa;
        const bool skipA = kXA && nst > 0, skipW = kXW && nst > 0;
        ++nst;
        if constexpr (!Resident) if (!skipA) {
#pragma unroll
            for (int i = 0; i < G::ACh; ++i)
                *reinterpret_cast<r4d_u32x4*>(aa + arow * PA + (a0 + i * TPA) * 16) = ra[i];
            if (tid < BM * KB) sa[tid] = rsa;
        }
        if (skipW) return;
#pragma unroll
        for (int i = 0; i < G::WCh; ++i) {
            uint32_t d = 0;
            if constexpr (CH) {   /* the shift of this 32-group in its column's chunk; 0 where the chunk spans more than 3 */
                const uint32_t x = rew[i], b0 = x & 0xffu, b1 = (x >> 8) & 0xffu, b2 = (x >> 16) & 0xffu, b3 = x >> 24;
                const uint32_t mn = min(min(b0, b1), min(b2, b3)), mxe = max(max(b0, b1), max(b2, b3));
                const uint32_t eg = (x >> (8 * ((w0c + i * TPW) & 3))) & 0xffu;
                d = mxe - mn <= 3u && mxe != 255u ? eg - mn : 0u;
            }
#pragma unroll
            for (int t = 0; t < 4; ++t)
                *reinterpret_cast<uint2*>(bb + wcol * PB + (w0c + i * TPW) * 32 + 8 * t) =
                    mx_codes8x<I8>(rw[i][t], d);
        }
        if constexpr (CH) {
            if (tid == 0) sflag[(sidx + 1) & 1] = 0;   /* the next stage's flag; read only after two more barriers */
        }
        if (tid < BN * KB) {
// E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
// subnormal, and code 255 is NaN.
            uint32_t mn = 0, fast = 0;
            if constexpr (I8) {
                const uint32_t b0 = re & 0xffu, b1 = (re >> 8) & 0xffu, b2 = (re >> 16) & 0xffu, b3 = re >> 24;
                mn = min(min(b0, b1), min(b2, b3));
                const uint32_t mxe = max(max(b0, b1), max(b2, b3));
                fast = CH && mxe - mn <= 3u && mxe != 255u;
                if constexpr (IQ)
                    ss128[ekb * BN + ecol] = __uint_as_float(mn >= 2 ? ((mn - 1) << 23) : (0x00400000u >> (1 - mn)));
                else   /* lever FCH: 2^(min - 127), E4M3 codes carry the e2m1 values themselves */
                    ss128[ekb * BN + ecol] = __uint_as_float(mn ? (mn << 23) : 0x00400000u);
                if (CH && !fast) atomicOr(&sflag[sidx & 1], 1);
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t exp = fast ? mn : (re >> (8 * g)) & 0xffu;
                if constexpr (IQ)   /* 2^(e - 128): the int8 codes are twice the e2m1 values (x 2^d in a shifted chunk) */
                    ss[(ekb * 4 + g) * BN + ecol] =
                        __uint_as_float(exp == 255 ? 0x7fc00000u
                                        : exp >= 2 ? ((exp - 1) << 23)
                                                   : (0x00400000u >> (1 - exp)));
                else
                ss[(ekb * 4 + g) * BN + ecol] =
                    __uint_as_float(exp == 255 ? 0x7fc00000u
                                    : exp      ? (exp << 23)
                                               : 0x00400000u);
            }
        }
        if constexpr (I8) ++sidx;
    };
    r4d_fp8::f8v total[TC];
#pragma unroll
    for (int t = 0; t < TC; ++t) total[t] = r4d_fp8::acc_zero();
    if constexpr (CH) {
        if (tid == 0) sflag[0] = 0;
        lds_barrier();
    }
    auto compute = [&](int s) {
        if constexpr (R4D_I8_X == 4) return;   /* diagnostic: staging only (loads, decode, barriers), no WMMA / fold */
        const int k0 = (s % ksn) * StageK;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            if (k0 + kb * 128 >= kc) break;
            const float* sar = sa + (Resident ? k0 / 128 + kb : kb) * BM + rowbase;
            float activation[8];
#pragma unroll
            for (int row = 0; row < 8; ++row) activation[row] = sar[row];
            const int ka = (Resident ? k0 : 0) + kb * 128;
            if constexpr (I8) {
                /* the iu8 twin: where every column chunk of the stage spans <= 3 (the codes staged x 2^(E8M0 - chunk min)) a
                 * tile's chunk is two interleaved chains of four v_wmma_i32_16x16x16_iu8 (even / odd 16-deep steps), added in
                 * int32 and folded once: total += (sum x 2^(min - 128)) x activation scale (fma). Else each group from zero,
                 * folded with its own scale (2^(min - 128) for a shifted column, 2^(E8M0 - 128) for the others). */
                if (CH && __builtin_amdgcn_readfirstlane(sflag[s & 1]) == 0) {
                    r4d_fp8::i2v fa[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) fa[q] = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + q * 16, lane);
                    r4d_fp8::f8v r2[TC][2];
#pragma unroll
                    for (int t = 0; t < TC; ++t) { r2[t][0] = r4d_fp8::acc_zero(); r2[t][1] = r4d_fp8::acc_zero(); }
#pragma unroll
                    for (int q = 0; q < 8; ++q)
#pragma unroll
                        for (int t = 0; t < TC; ++t)
                            r2[t][q & 1] = r4d_fp8::mma8<IQ && R4D_I8_X != 1>(fa[q], r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + q * 16, lane), r2[t][q & 1]);
#pragma unroll
                    for (int t = 0; t < TC; ++t) {
                        const float s128 = ss128[kb * BN + colw + t * 16 + (lane & 15)];
                        if constexpr (IQ) {
                            const auto a0 = __builtin_bit_cast(r4d_fp8::i8v, r2[t][0]), a1 = __builtin_bit_cast(r4d_fp8::i8v, r2[t][1]);
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                total[t][row] = __builtin_fmaf((float)(a0[row] + a1[row]) * s128, activation[row], total[t][row]);
                        } else {   /* lever FCH: the two f32 chains added, then one fma fold a 128 */
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                total[t][row] = __builtin_fmaf((r2[t][0][row] + r2[t][1][row]) * s128, activation[row], total[t][row]);
                        }
                    }
                } else {
#pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        const auto fa0 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32, lane);
                        const auto fa1 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32 + 16, lane);
#pragma unroll
                        for (int t = 0; t < TC; ++t) {
                            auto raw = r4d_fp8::mma8<IQ && R4D_I8_X != 1>(fa0, r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32, lane),
                                                                    r4d_fp8::acc_zero());
                            raw = r4d_fp8::mma8<IQ && R4D_I8_X != 1>(fa1, r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32 + 16, lane), raw);
                            const float scale = ss[(kb * 4 + group) * BN + colw + t * 16 + (lane & 15)];
#pragma unroll
                            for (int row = 0; row < 8; ++row)
                                total[t][row] = __builtin_fmaf(r4d_fp8::acc_val<IQ>(raw[row]) * scale, activation[row], total[t][row]);
                        }
                        sched_barrier();
                    }
                }
                continue;
            }
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const auto fa0 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32, lane);
                const auto fa1 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32 + 16, lane);
#pragma unroll
                for (int t = 0; t < TC; ++t) {
                    auto raw = r4d_fp8::mma8<(I8 != 0)>(
                        fa0, r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32, lane),
                        r4d_fp8::acc_zero());
                    raw = r4d_fp8::mma8<(I8 != 0)>(
                        fa1,
                        r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32 + 16, lane),
                        raw);
                    const float scale = ss[(kb * 4 + group) * BN + colw + t * 16 + (lane & 15)];
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
                    if constexpr (R4D_P64_X == 6 || R4D_P64_X == 8) {
#pragma unroll
                        for (int row = 0; row < 8; ++row) total[t][row] += raw[row];
                        continue;
                    }
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        total[t][row] += r4d_fp8::acc_val<(I8 != 0)>(raw[row]) * activation[row] * scale;
                }
                // One group's TC chains at a time: they already give the WMMA pipe independent
                // work, and a second group in flight would double the raw registers.
                if constexpr (R4D_P64_X != 7) sched_barrier();
            }
        }
    };
    auto epilogue = [&](int col0) {
        if (m.stage_out) {
            if (live) {
#pragma unroll
                for (int t = 0; t < TC; ++t) {
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        *reinterpret_cast<uint16_t*>(bb + (rowbase + row) * PO +
                                                     2 * (colw + t * 16 + (lane & 15))) =
                            src[rowbase + row] >= 0 ? f32_to_bf16(total[t][row]) : 0;
                }
            }
            lds_barrier();
            for (int j = tid; j < BM * BN / 8; j += Threads) {
                const int r = j / (BN / 8), c = (j % (BN / 8)) * 8, n = col0 + c;
                if (first + r >= end || n >= m.N) continue;
                const r4d_u32x4 v = *reinterpret_cast<const r4d_u32x4*>(bb + r * PO + 2 * c);
                uint16_t* dst = y + (long)(first + r) * m.yr + n;
                if (m.out16 && n + 8 <= m.N)
                    *reinterpret_cast<r4d_u32x4*>(dst) = v;
                else
                    for (int q = 0; q < 8 && n + q < m.N; ++q)
                        dst[q] = (uint16_t)(v[q / 2] >> (16 * (q & 1)));
            }
            lds_barrier();
        } else if (live) {
#pragma unroll
            for (int t = 0; t < TC; ++t) {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = first + rowbase + row, n = col0 + colw + t * 16 + (lane & 15);
                    if (r < end && n < m.N)
                        y[(long)r * m.yr + n] =
                            src[rowbase + row] >= 0 ? f32_to_bf16(total[t][row]) : 0;
                }
            }
        }
    };
    constexpr bool kStage = I8 || (R4D_P64_X != 5 && R4D_P64_X != 8);   /* diagnostics 5 / 8: compute only */
    auto step = [&](int s, Regs& R) {
        if (kStage) store(R);
        lds_barrier();
        if (kStage && s + PF < S) load(s + PF, R);
        if (live) compute(s);
        lds_barrier();
        if (s % ksn == ksn - 1) {
            epilogue(colb + (s / ksn) * BN);
#pragma unroll
            for (int t = 0; t < TC; ++t) total[t] = r4d_fp8::acc_zero();
        }
    };
    load(0, R0);
    if (!kStage) store(R0);   /* diagnostics 5 / 8: stage 0 stays in LDS for every stage (written, so no load folds to undef) */
    if constexpr (PF == 2) {
        if (kStage && S > 1) load(1, R1);
        for (int s = 0; s < S; s += 2) {
            step(s, R0);
            if (s + 1 < S) step(s + 1, R1);
        }
    } else
        for (int s = 0; s < S; ++s) step(s, R0);
}

/* DRAFTER lever MXR (26.11.2026; bench pin form 6 only, NOT in any rule: xeon r241d/e down 290-385 us vs MXJ's P64 294-367 at
 * 16-32 tokens, 0..-3 %): the register form for short K (DeepSeek's ETP=1 down: N 5120, K 512 / 640 a class). A block
 * = one live job of the live-jobs grid (MXJ; BM 16 rows of one expert) x 8 waves x TW 16-column tiles a wave. Each lane loads
 * ITS OWN B fragment words straight into registers -- the packed word K / 8 + h of its column (the word the P64 form's store
 * decodes into that lane's frag bytes) and its column's E8M0 dword of a 128-chunk -- for all KCH 128-chunks of a round at
 * once: no LDS staging of B and no barrier inside a round (P64 at K 640 runs five load -> barrier -> compute stages a block).
 * The job's A rows and activation scales sit in LDS for the round (the P64 frag reads). Every element keeps the row-group
 * sequence: per 128 of K in order, per 32-group a fresh WMMA pair from zero on the same fragment bytes, folded as
 * (raw * activation scale) * E8M0 scale and added (-ffp-contract=off): the same bytes as every a8 form. */
template <int KCH, int TW>
__global__ __launch_bounds__(256) void moe_mxfp4_reg_kernel(const uint8_t* a, const float* as, const void* w0,
                                                            const void* s0, const void* w1, const void* s1,
                                                            const int* sorted, const int* offset, uint16_t* y,
                                                            MxMeta m) {
    constexpr int BM = 16, KR = 128 * KCH, PA = KR + 8, BN = 8 * 16 * TW;
    __shared__ __align__(16) uint8_t aa[BM * PA];
    __shared__ float sa[KCH * BM];
    __shared__ int src[BM];
    __shared__ int jsh[11];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, c = lane & 15, h = lane >> 4;
    const int colb = blockIdx.x * BN, job = blockIdx.y;
    int lo = 0, first = 0, end = 0;
    const int kind = mx_live_job<BM>(offset, m.experts, m.T, job, jsh, &lo, &first, &end);
    if (kind == 0) return;
    if (kind == 2) {
        const int r0 = first, rows = min(r0 + BM, m.T) - r0;
        for (int i = tid; i < rows * BN; i += 256) {
            const int n = colb + i % BN;
            if (n < m.N) y[(long)(r0 + i / BN) * m.yr + n] = 0;
        }
        return;
    }
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    const uint8_t* wp[TW];
    const uint8_t* ep[TW];
    bool valid[TW];
#pragma unroll
    for (int t = 0; t < TW; ++t) {
        const int n = colb + (wave * TW + t) * 16 + c, wi = n % pw;
        valid[t] = n < m.N && wi < cw;
        const long row = (long)((n / pw) * cw + wi);
        wp[t] = w + row * m.wrow[cls] + h * 4;
        ep[t] = ws + row * m.srow[cls];
    }
    r4d_fp8::f8v total[TW];
#pragma unroll
    for (int t = 0; t < TW; ++t) total[t] = r4d_fp8::acc_zero();
    for (int k0 = 0; k0 < kc; k0 += KR) {
        uint32_t bw[TW][KCH][8], ew[TW][KCH];
#pragma unroll
        for (int t = 0; t < TW; ++t)
#pragma unroll
            for (int q = 0; q < KCH; ++q) {
                const int kq = k0 + q * 128;
                const bool on = valid[t] && kq < kc;
#pragma unroll
                for (int j = 0; j < 8; ++j) bw[t][q][j] = on ? mx_ldg4(wp[t] + (kq + j * 16) / 2) : 0u;
                ew[t][q] = on ? mx_ldg4(ep[t] + kq / 32) : 0x7f7f7f7fu;
            }
        lds_barrier();   /* src (first round) / the previous round's frag reads */
        for (int j = tid; j < BM * (KR / 16); j += 256) {
            const int r = j / (KR / 16), d = (j % (KR / 16)) * 16, sr = src[r];
            r4d_u32x4 v{ 0, 0, 0, 0 };
            if (sr >= 0 && k0 + d < kc) __builtin_memcpy(&v, a + (long)sr * m.ar + k0 + d, 16);
            *reinterpret_cast<r4d_u32x4*>(aa + r * PA + d) = v;
        }
        if (tid < BM * KCH) {
            const int r = tid % BM, q = tid / BM, sr = src[r];
            sa[q * BM + r] = sr >= 0 && k0 + q * 128 < kc ? as[(long)sr * m.asr + k0 / 128 + q] : 0;
        }
        lds_barrier();
#pragma unroll
        for (int q = 0; q < KCH; ++q) {
            if (k0 + q * 128 >= kc) break;
            float activation[8];
#pragma unroll
            for (int row = 0; row < 8; ++row) activation[row] = sa[q * BM + h * 8 + row];
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const auto fa0 = r4d_fp8::frag<KR>(aa, 0, q * 128 + group * 32, lane);
                const auto fa1 = r4d_fp8::frag<KR>(aa, 0, q * 128 + group * 32 + 16, lane);
#pragma unroll
                for (int t = 0; t < TW; ++t) {
                    const uint2 b0 = mx_codes8(bw[t][q][2 * group]), b1 = mx_codes8(bw[t][q][2 * group + 1]);
                    r4d_fp8::i2v f0, f1;
                    f0[0] = (int)b0.x;
                    f0[1] = (int)b0.y;
                    f1[0] = (int)b1.x;
                    f1[1] = (int)b1.y;
                    auto raw = r4d_fp8::mma(fa0, f0, r4d_fp8::acc_zero());
                    raw = r4d_fp8::mma(fa1, f1, raw);
                    const uint32_t exp = (ew[t][q] >> (8 * group)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
#pragma unroll
                    for (int row = 0; row < 8; ++row) total[t][row] += raw[row] * activation[row] * scale;
                }
                sched_barrier();
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TW; ++t) {
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = first + h * 8 + row, n = colb + (wave * TW + t) * 16 + c;
            if (r < end && n < m.N) y[(long)r * m.yr + n] = src[h * 8 + row] >= 0 ? f32_to_bf16(total[t][row]) : 0;
        }
    }
}

/* The decode form, expert-major: a block per (column block, expert) takes every row of its expert
 * in 16-row tiles, so an expert slice is read from memory once however its rows fall in the
 * sorted order (row groups re-read it once per group its run spans). Parallelism is column
 * blocks times touched experts. Split-K would sum partials in another order than the row-group
 * form and lose its bits, so each element keeps that form's sequence: per 128 of K in order, per
 * 32-wide group a fresh WMMA pair, folded as raw * activation scale * E8M0 scale.
 *
 * A stage of StageK of K is loaded into registers while the previous one computes from LDS; at
 * gate_up's K of 4096 the 256 stage measured fastest. Block row `experts` zeroes the dropped rows
 * past offset[experts]. */
template <int Waves, int StageK>
__global__ __launch_bounds__(32 * Waves) void moe_mxfp4_expert_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    constexpr int BN = 16 * Waves, Threads = 32 * Waves, KB = StageK / 128, P = StageK + 8;
    constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads;
    constexpr int SChunks = (BN * KB + Threads - 1) / Threads;
    static_assert(StageK % Threads == 0 && (BN * StageK / 32) % Threads == 0 && 16 * KB <= Threads,
                  "stage chunks must divide evenly over the block");
    __shared__ __align__(16) uint8_t aa[16 * P], bb[BN * P];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KB];
    __shared__ int src[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col0 = blockIdx.x * BN,
              e = blockIdx.y;
    if (e == m.experts) {
        const int r0 = offset[m.experts];
        for (long i = tid; i < (long)(m.T - r0) * BN; i += Threads) {
            const int n = col0 + (int)(i % BN);
            if (n < m.N) y[(long)(r0 + i / BN) * m.yr + n] = 0;
        }
        return;
    }
    const int lo = offset[e], hi = offset[e + 1];
    if (lo >= hi) return;
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int c, bool& valid) {
        const int n = col0 + c, within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        __syncthreads();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        __syncthreads();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        uint4 ra[AChunks], rw[WChunks];
        uint32_t rs[SChunks];
        float rsa = 0;
        auto load = [&](int k0) {
#pragma unroll
            for (int i = 0; i < AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                ra[i] = uint4{ 0, 0, 0, 0 };
                if (ar >= 0 && k0 + d < kc)
                    __builtin_memcpy(&ra[i], a + (long)ar * m.ar + k0 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(c, valid);
                rw[i] = uint4{ 0, 0, 0, 0 };
                if (valid && k0 + 2 * d < kc)
                    __builtin_memcpy(&rw[i], w + (long)wn * m.wrow[cls] + k0 / 2 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(c, valid);
                rs[i] = 0x7f7f7f7fu;
                if (j < BN * KB && valid && kb < kc)
                    __builtin_memcpy(&rs[i], ws + (long)wn * m.srow[cls] + kb / 32, 4);
            }
            if (tid < 16 * KB) {
                const int ar = src[tid / KB], kb = k0 + (tid % KB) * 128;
                rsa = ar >= 0 && kb < kc ? as[(long)ar * m.asr + kb / 128] : 0;
            }
        };
        auto store = [&]() {
#pragma unroll
            for (int i = 0; i < AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<uint4*>(aa + r * P + d) = ra[i];
            }
#pragma unroll
            for (int i = 0; i < WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                const uint32_t q[4] = { rw[i].x, rw[i].y, rw[i].z, rw[i].w };
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    *reinterpret_cast<uint2*>(bb + c * P + 2 * d + 8 * t) = mx_codes8(q[t]);
            }
#pragma unroll
            for (int i = 0; i < SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = rs[i];
            }
            if (tid < 16 * KB) sa[tid] = rsa;
        };
        auto total = r4d_fp8::acc_zero();
        load(0);
        for (int k0 = 0; k0 < kc; k0 += StageK) {
            store();
            __syncthreads();
            if (k0 + StageK < kc) load(k0 + StageK);
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    auto raw = r4d_fp8::acc_zero();
#pragma unroll
                    for (int k = kb * 128 + group * 32; k < kb * 128 + (group + 1) * 32; k += 16)
                        raw = r4d_fp8::mma(r4d_fp8::frag<StageK>(aa, 0, k, lane),
                                           r4d_fp8::frag<StageK>(bb, wave * 16, k, lane), raw);
                    const uint32_t exp = (exps >> (8 * group)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[row] * sa[(rowbase + row) * KB + kb] * scale;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = r0 + rowbase + row, n = col0 + mycol;
            if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
        }
    }
}

/* The expert-major form for a short K, same per-element sequence as the one above: a block walks
 * ColTiles column tiles of 64, each over K in stages of StageK, as one stage sequence with the
 * next stage loaded into registers while the current one computes. At down's K of 256 a single
 * stage leaves a block nothing to overlap; 128 stages over four tiles give it eight, and halve
 * LDS and registers a block, so twice the blocks are resident. Measured fastest for down at
 * every routed-row count up to 16384, prefill forms included. A deeper prefetch, two-wave
 * blocks and non-temporal weight loads measured slower. */
typedef unsigned mx_u4 __attribute__((ext_vector_type(4)));
template <int StageK>
struct MxStage {
    static constexpr int Threads = 128, BN = 64, KB = StageK / 128;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads;
    static constexpr int SChunks = (BN * KB + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa;
};
template <int StageK, int ColTiles>
__global__ __launch_bounds__(128) void moe_mxfp4_expert_staged_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    using St = MxStage<StageK>;
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, P = StageK + 8;
    static_assert(StageK % Threads == 0 && (BN * StageK / 32) % Threads == 0 && 16 * KB <= Threads,
                  "stage chunks must divide evenly over the block");
    __shared__ __align__(16) uint8_t aa[16 * P], bb[BN * P];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KB];
    __shared__ int src[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, e = blockIdx.y;
    const int colb = blockIdx.x * (BN * ColTiles);
    if (e == m.experts) {
        const int r0 = offset[m.experts];
        for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
            const int n = colb + (int)(i % (BN * ColTiles));
            if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
        }
        return;
    }
    const int lo = offset[e], hi = offset[e + 1];
    if (lo >= hi) return;
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    const int ksn = (kc + StageK - 1) / StageK, tiles = min(ColTiles, (m.N - colb + BN - 1) / BN),
              S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) {
        const int within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        __syncthreads();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        __syncthreads();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        auto load = [&](int s, St& R) {
            const int col0 = colb + (s / ksn) * BN, k0 = (s % ksn) * StageK;
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                R.a[i] = mx_u4{ 0, 0, 0, 0 };
                if (ar >= 0 && k0 + d < kc)
                    __builtin_memcpy(&R.a[i], a + (long)ar * m.ar + k0 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.w[i] = mx_u4{ 0, 0, 0, 0 };
                if (valid && k0 + 2 * d < kc)
                    __builtin_memcpy(&R.w[i], w + (long)wn * m.wrow[cls] + k0 / 2 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.s[i] = 0x7f7f7f7fu;
                if (j < BN * KB && valid && kb < kc)
                    __builtin_memcpy(&R.s[i], ws + (long)wn * m.srow[cls] + kb / 32, 4);
            }
            if (tid < 16 * KB) {
                const int ar = src[tid / KB], kb = k0 + (tid % KB) * 128;
                R.sa = ar >= 0 && kb < kc ? as[(long)ar * m.asr + kb / 128] : 0;
            }
        };
        auto store = [&](const St& R) {
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<mx_u4*>(aa + r * P + d) = R.a[i];
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    *reinterpret_cast<uint2*>(bb + c * P + 2 * d + 8 * t) = mx_codes8(R.w[i][t]);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = R.s[i];
            }
            if (tid < 16 * KB) sa[tid] = R.sa;
        };
        auto total = r4d_fp8::acc_zero();
        auto compute = [&](int s) {
            const int k0 = (s % ksn) * StageK;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    auto raw = r4d_fp8::acc_zero();
#pragma unroll
                    for (int k = kb * 128 + group * 32; k < kb * 128 + (group + 1) * 32; k += 16)
                        raw = r4d_fp8::mma(r4d_fp8::frag<StageK>(aa, 0, k, lane),
                                           r4d_fp8::frag<StageK>(bb, wave * 16, k, lane), raw);
                    const uint32_t exp = (exps >> (8 * group)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[row] * sa[(rowbase + row) * KB + kb] * scale;
                }
            }
            if (s % ksn == ksn - 1) {
                const int n = colb + (s / ksn) * BN + mycol;
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = r0 + rowbase + row;
                    if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
                }
                total = r4d_fp8::acc_zero();
            }
        };
        St R;
        load(0, R);
        for (int s = 0; s < S; ++s) {
            store(R);
            __syncthreads();
            if (s + 1 < S) load(s + 1, R);
            compute(s);
            __syncthreads();
        }
    }
}

/* The small-M form at GLM's TP8 slices: expert-major with the same per-element sequence as the two
 * forms above, so their bytes. A verify pass of one stream routes 8 to 48 rows over as many
 * experts, and there those forms spend their time around the loads: an expert's block was a long
 * chain of short stages, and the blocks the LDS admitted came in rounds whose last one ran nearly
 * empty. This form shortens and thins the chain:
 *  - Block row y takes the y-th touched expert (a wave counts the non-empty runs by ballot), so the
 *    grid has min(experts, rows) + 1 rows rather than one an expert, most of them idle.
 *  - Weight codes stay packed in LDS and are decoded at the fragment read, which halves the
 *    weight tile; gate_up stages 512 of K, so a stage reads 256 bytes of each weight row where the
 *    256 stage read 128, and down reads its 128-byte rows whole over four column tiles.
 *  - Loads are unconditional from clamped addresses and masked at the store, so a store waits for
 *    its own stage and not the prefetch; weight rows load through global pointers, the barriers
 *    order LDS only, and a 128 of K reads its activation scales and eight fragment pairs before its
 *    WMMA chains. */
template <int StageK>
struct MxSmall {
    static constexpr int Threads = 128, BN = 64, KB = StageK / 128, PA = StageK + 8,
                         PB = StageK / 2 + 8;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads,
                         SChunks = (BN * KB + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa;
    uint32_t ok;
};
template <int StageK, int ColTiles>
__global__ __launch_bounds__(128) void moe_mxfp4_small_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    using St = MxSmall<StageK>;
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, PA = St::PA, PB = St::PB;
    static_assert(St::AChunks <= 8 && St::WChunks <= 16 && St::SChunks <= 4 &&
                      16 * KB <= Threads && BN * PB >= 4 * 513,
                  "stage chunks must fit the load mask and the offsets the weight tile");
    __shared__ __align__(16) uint8_t aa[16 * PA], bb[BN * PB];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KB];
    __shared__ int src[16];
    __shared__ int pick;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int colb = blockIdx.x * (BN * ColTiles);
    if ((int)blockIdx.y == (int)gridDim.y - 1) {
        const int r0 = offset[m.experts];
        for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
            const int n = colb + (int)(i % (BN * ColTiles));
            if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
        }
        return;
    }
    {
        // The offsets in the weight tile, whose bytes are free until the first stage.
        int* offs = reinterpret_cast<int*>(bb);
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const int x = tid + q * Threads;
            if (x <= m.experts) offs[x] = offset[x];
        }
        lds_barrier();
        if (wave == 0) {
            int want = blockIdx.y, found = -1;
            for (int base = 0; base < m.experts; base += 32) {
                const int x = base + lane;
                const bool live = x < m.experts && offs[x + 1] > offs[x];
                const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
                const int n = __builtin_popcount(mask);
                if (want < n) {
                    const uint32_t below = mask & ((1u << lane) - 1u);
                    found = base + __builtin_ctz(__builtin_amdgcn_ballot_w32(
                                       live && __builtin_popcount(below) == want));
                    break;
                }
                want -= n;
            }
            if (lane == 0) pick = found;
        }
        lds_barrier();
    }
    const int e = pick;
    if (e < 0) return;
    const int lo = offset[e], hi = offset[e + 1];
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    if (!w) return;   /* a null table entry: the expert is skipped, its rows left as they are (lever XO) */
    const int ksn = (kc + StageK - 1) / StageK, tiles = min(ColTiles, (m.N - colb + BN - 1) / BN),
              S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) {
        const int within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        lds_barrier();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        lds_barrier();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        auto load = [&](int s, St& L) {
            const int col0 = colb + (s / ksn) * BN, k0 = (s % ksn) * StageK;
            uint32_t ok = 0;
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                const bool v = ar >= 0 && k0 + d < kc;
                __builtin_memcpy(&L.a[i], a + (v ? (long)ar * m.ar + k0 + d : 0), 16);
                ok |= (uint32_t)v << i;
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                const bool v = valid && k0 + 2 * d < kc;
                const r4d_u32x4 q = mx_ldg16(w + (v ? (long)wn * m.wrow[cls] + k0 / 2 + d : 0));
                L.w[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                ok |= (uint32_t)v << (8 + i);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                const bool v = j < BN * KB && valid && kb < kc;
                L.s[i] = mx_ldg4(ws + (v ? (long)wn * m.srow[cls] + kb / 32 : 0));
                ok |= (uint32_t)v << (24 + i);
            }
            {
                const int ar = src[(tid / KB) & 15], kb = k0 + (tid % KB) * 128;
                const bool v = tid < 16 * KB && ar >= 0 && kb < kc;
                L.sa = as[v ? (long)ar * m.asr + kb / 128 : 0];
                ok |= (uint32_t)v << 28;
            }
            L.ok = ok;
        };
        auto store = [&](const St& L) {
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<mx_u4*>(aa + r * PA + d) =
                    (L.ok >> i) & 1u ? L.a[i] : mx_u4{ 0, 0, 0, 0 };
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                const mx_u4 q = (L.ok >> (8 + i)) & 1u ? L.w[i] : mx_u4{ 0, 0, 0, 0 };
                *reinterpret_cast<uint2*>(bb + c * PB + d) = uint2{ q[0], q[1] };
                *reinterpret_cast<uint2*>(bb + c * PB + d + 8) = uint2{ q[2], q[3] };
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = (L.ok >> (24 + i)) & 1u ? L.s[i] : 0x7f7f7f7fu;
            }
            if (tid < 16 * KB) sa[(tid % KB) * 16 + tid / KB] = (L.ok >> 28) & 1u ? L.sa : 0.f;
        };
        auto total = r4d_fp8::acc_zero();
        auto compute = [&](int s) {
            const int k0 = (s % ksn) * StageK;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
                float act[8];
#pragma unroll
                for (int row = 0; row < 8; ++row) act[row] = sa[kb * 16 + rowbase + row];
                r4d_fp8::i2v fa[8], fb[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int k = kb * 128 + 16 * t;
                    fa[t] = r4d_fp8::frag<StageK>(aa, 0, k, lane);
                    const uint2 v = mx_codes8(
                        *reinterpret_cast<const uint32_t*>(bb + mycol * PB + (k + rowbase) / 2));
                    fb[t] = r4d_fp8::i2v{ (int)v.x, (int)v.y };
                }
                r4d_fp8::f8v raw[4];
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    raw[g] = r4d_fp8::mma(fa[2 * g], fb[2 * g], r4d_fp8::acc_zero());
#pragma unroll
                for (int g = 0; g < 4; ++g) raw[g] = r4d_fp8::mma(fa[2 * g + 1], fb[2 * g + 1], raw[g]);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t exp = (exps >> (8 * g)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[g][row] * act[row] * scale;
                }
            }
            if (s % ksn == ksn - 1) {
                const int n = colb + (s / ksn) * BN + mycol;
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = r0 + rowbase + row;
                    if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
                }
                total = r4d_fp8::acc_zero();
            }
        };
        St L;
        load(0, L);
        for (int s = 0; s < S; ++s) {
            store(L);
            lds_barrier();
            if (s + 1 < S) load(s + 1, L);
            compute(s);
            lds_barrier();
        }
    }
}

int table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k, long* step,
          int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return RAD_E_STRIDE;
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}
/* r4d_moe_mxfp4_pin_small: 0 the rule, 1 the small-M form at any GLM slice up to 384 routed rows
 * (TP4 as well as TP8, past the rule's bounds), 2 never, 3 as 1 with the K256 x4 tiles whatever
 * K. For r4d_selftest --perfmx to measure the form where the rule does not take it. */
int g_mx_small_pin = 0;
/* MXFP4 TP8 (b), 26.11.2026 -- R4D_MX_P64_DS=1 at load (read once): DeepSeek V4.1's routed experts WHOLE on their rank
 * (deepseek41 RADIANCE_DS41_MX_A8=1 at RADIANCE_DS41_ETP=0: gate_up 4608 x 5120 in two parts by token rows, down 5120 x
 * 2304 by sorted rows, top 6) take the P64 form from a routed-row bound per projection, at tiles measured on the xeon
 * (GPU2, tp8/mx4tp8/a8/xeon-a8.md). Unset (or any other value): these shapes keep the expert-major band to 511 rows and
 * the row groups above it, today's launches. Every form keeps the row-group form's per-element sequence (per 128 of K
 * in order, a fresh WMMA pair a 32-group, folded raw * activation scale * E8M0 scale), so the switch moves no byte. */
int mx_p64_ds() {
    static const int v = [] {
        const char* e = std::getenv("R4D_MX_P64_DS");
        return e && e[0] == '1' && !e[1] ? 1 : 0;
    }();
    return v;
}
/* r4d_moe_mxfp4_pin_form (bench hook, r4d_selftest / dbench; never set in serving): 0 the rule; 1 the P64 form at tile
 * `g_mx_pin_tile` (kDsTile's index) with the LDS output when `g_mx_pin_so`, any shape; 2 the expert-major form at any row
 * count; 3 the pipelined prefill form (BM32 BN64 K128); 4 the row groups. */
int g_mx_form_pin = 0, g_mx_pin_tile = 0, g_mx_pin_so = 0;
int g_mx_i8form = 0;   /* DRAFTER round 242 bench hook: 0 the rule, 1 / 2 the iu8 twin's group fold / chunk chain */
#ifndef DJ_GU16
#define DJ_GU16 0    /* BM32 BN64 K256 */
#endif
#ifndef DJ_DOWN
#define DJ_DOWN 14   /* BM16 BN128 K256, 4 column tiles a block (streamed) */
#endif
/* DRAFTER lever MXJ: g_mx_dj = the live-jobs grid (Compact) for the DS ETP=1 P64 tiles the rule takes up to 192 routed rows,
 * and below 96 rows those tiles instead of the expert-major form (R4D_MX_DJ=1 at load; bench hook r4d_moe_mxfp4_dj). */
int g_mx_dj = -1;
int mx_dj() {
    if (g_mx_dj < 0) {
        const char* e = std::getenv("R4D_MX_DJ");
        g_mx_dj = e && e[0] == '1' && !e[1] ? 1 : 0;
    }
    return g_mx_dj;
}
/* DRAFTER lever FCH (round 243, rule B): the a8 P64 form's chunk chain on fp8 operands (template I8 = 3) for calls of at least
 * kFchMin routed rows: R4D_MX_FCH=1 at load (read once); bench hook r4d_moe_mxfp4_fch (0 off, 1 the rule, 2 every P64 call). */
int g_mx_fch = -1;
#ifndef R4D_FCH_MIN
#define R4D_FCH_MIN 6144
#endif
int mx_fch() {
    if (g_mx_fch < 0) {
        const char* e = std::getenv("R4D_MX_FCH");
        g_mx_fch = e && e[0] == '1' && !e[1] ? 1 : 0;
    }
    return g_mx_fch;
}
/* DRAFTER lever PF2 (round 243, rule A): the a8 P64 form (and FCH) with two stages of loads in flight (template PF 2) at calls of
 * at least R4D_PF2_MIN routed rows: R4D_MX_PF2=1 at load (read once); bench hook r4d_moe_mxfp4_pf2 (0 off, 1 the rule, 2 every
 * P64 call). The same bytes.
 * DRAFTER lever PF2D (round 246): R4D_MX_PF2=2 at load = EVERY P64 call, decode heights included -- a call whose experts are
 * read in place from pinned host memory (XO2's pooled gate_up / down, heat-demoted units) is bound by the loads in flight a
 * block, not by the link: xeon r246a/b one card, us a routed layer-chain 12 / 16 / 28 rows with 1 / 3 / 4 host experts a stage
 * 890 -> 757 / 1,875 -> 1,434 / 2,686 -> 2,094 (-15 / -24 / -22 %), all experts resident 16-48 rows within +-0.5 % (r246c/d);
 * out hashes identical (rule A). */
int g_mx_pf2 = -1;
#ifndef R4D_PF2_MIN
#define R4D_PF2_MIN 6144
#endif
int mx_pf2(int T) {
    if (g_mx_pf2 < 0) {
        const char* e = std::getenv("R4D_MX_PF2");
        g_mx_pf2 = e && (e[0] == '1' || e[0] == '2') && !e[1] ? e[0] - '0' : 0;
    }
    return g_mx_pf2 == 2 || (g_mx_pf2 == 1 && T >= R4D_PF2_MIN);
}
template <int BM, int BN, int SK, bool C = false, int CT = 1>
int mx_p64_ds_emit(RadStream stream, const RadTensor* aq, const RadTensor* as, const RadTensor* const* w,
                   const RadTensor* const* s, const RadTensor* sorted, const RadTensor* off,
                   const RadTensor* y, const MxMeta& m) {
    const long jobs = C ? ((long)m.T + BM - 1) / BM + std::min<long>(m.experts, m.T) + 1
                        : ((long)m.T + BM - 1) / BM + m.experts;
    if (jobs > 65535) return RAD_E_SHAPE;
    if (m.i8 == 1)   /* DRAFTER round 242: the iu8 twin, the 32-group fold (decode heights) */
        return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C, 1>),
                        dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    if (m.i8 == 2)   /* the iu8 twin, the chunk chain (shifted codes, one fold a 128) */
        return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C, 2>),
                        dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    if (m.fch && mx_pf2(m.T))   /* levers FCH + PF2 */
        return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C, 3, 2>),
                        dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    if (mx_pf2(m.T) && !m.fch)   /* lever PF2: two stages of loads in flight */
        return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C, 0, 2>),
                        dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    if (m.fch)   /* lever FCH: the fp8 chunk chain */
        return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C, 3>),
                        dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, false, C>),
                    dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0, (const uint8_t*)aq->data,
                    (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                    (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
}
/* Lever MXR: the register form at KCH 128-chunks a round, TW column tiles a wave, on the live-jobs grid (BM 16). */
template <int KCH, int TW>
int mx_reg_emit(RadStream stream, const RadTensor* aq, const RadTensor* as, const RadTensor* const* w,
                const RadTensor* const* s, const RadTensor* sorted, const RadTensor* off, const RadTensor* y,
                const MxMeta& m) {
    const long jobs = ((long)m.T + 15) / 16 + std::min<long>(m.experts, m.T) + 1;
    if (jobs > 65535) return RAD_E_SHAPE;
    return R4D_EMIT(stream, (moe_mxfp4_reg_kernel<KCH, TW>), dim3(((long)m.N + 128 * TW - 1) / (128 * TW), jobs),
                    dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                    w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
}
int mx_reg_tile(int tile, RadStream stream, const RadTensor* aq, const RadTensor* as, const RadTensor* const* w,
                const RadTensor* const* s, const RadTensor* sorted, const RadTensor* off, const RadTensor* y,
                const MxMeta& m) {
    switch (tile) {
    case 0: return mx_reg_emit<5, 1>(stream, aq, as, w, s, sorted, off, y, m);
    case 1: return mx_reg_emit<5, 2>(stream, aq, as, w, s, sorted, off, y, m);
    case 2: return mx_reg_emit<2, 1>(stream, aq, as, w, s, sorted, off, y, m);
    case 3: return mx_reg_emit<4, 1>(stream, aq, as, w, s, sorted, off, y, m);
    case 4: return mx_reg_emit<3, 2>(stream, aq, as, w, s, sorted, off, y, m);
    default: return RAD_E_INVAL;
    }
}
/* The tiles (BM rows of one expert, BN columns, the K stage), by index: what the bench hook pins and the rule names. */
int mx_p64_ds_tile(int tile, RadStream stream, const RadTensor* aq, const RadTensor* as,
                   const RadTensor* const* w, const RadTensor* const* s, const RadTensor* sorted,
                   const RadTensor* off, const RadTensor* y, const MxMeta& m, bool compact = false) {
#define MX_DS(BM, BN, SK)                                                                         \
    (compact ? mx_p64_ds_emit<BM, BN, SK, true>(stream, aq, as, w, s, sorted, off, y, m)          \
             : mx_p64_ds_emit<BM, BN, SK>(stream, aq, as, w, s, sorted, off, y, m))
    switch (tile) {
    case 0: return MX_DS(32, 64, 256);
    case 1: return MX_DS(64, 64, 256);
    case 2: return MX_DS(64, 128, 128);
    case 3: return MX_DS(32, 128, 256);
    case 4: return MX_DS(64, 128, 256);
    case 5: return MX_DS(16, 128, 256);
    case 6: return MX_DS(32, 64, 128);
    case 7: return MX_DS(64, 64, 128);
    case 8: return MX_DS(32, 128, 128);
    case 9: return MX_DS(128, 64, 128);
    /* lever MXJ's streamed column tiles (CT tiles a block, one stage sequence across them; bench pins, r241) */
    case 11: return compact ? mx_p64_ds_emit<32, 128, 128, true, 2>(stream, aq, as, w, s, sorted, off, y, m) : RAD_E_INVAL;
    case 12: return compact ? mx_p64_ds_emit<32, 128, 128, true, 4>(stream, aq, as, w, s, sorted, off, y, m) : RAD_E_INVAL;
    case 13: return compact ? mx_p64_ds_emit<16, 128, 256, true, 2>(stream, aq, as, w, s, sorted, off, y, m) : RAD_E_INVAL;
    case 14: return compact ? mx_p64_ds_emit<16, 128, 256, true, 4>(stream, aq, as, w, s, sorted, off, y, m) : RAD_E_INVAL;
    case 15: return compact ? mx_p64_ds_emit<32, 64, 256, true, 2>(stream, aq, as, w, s, sorted, off, y, m) : RAD_E_INVAL;
    default: return RAD_E_INVAL;
    }
#undef MX_DS
}
int body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const auto *aq = rad_arg_in(a, 0), *as = rad_arg_in(a, 1), *sorted = rad_arg_in(a, 4),
               *off = rad_arg_in(a, 5);
    const auto* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return RAD_E_INVAL;
    MxMeta m{};
    const long n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r4d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r4d_geti_or(a, "K_odd", k0) };
    const long ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0),
               parts = r4d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        r4d_geti_or(a, "group", 0) != 128)
        return RAD_E_SHAPE;
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return RAD_E_SHAPE;
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc =
            table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q], &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return RAD_E_DTYPE;
        rc = table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if ((aq->dtype != RAD_F8E4M3 && aq->dtype != RAD_I8) || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != m.K / 128 || as->stride[1] != 1 || as->stride[0] < m.K / 128 ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return RAD_E_SHAPE;
    const char* ord = r4d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return RAD_E_INVAL;
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return RAD_E_SHAPE;
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    /* DRAFTER round 242, the iu8 twin's form by routed rows a call (m.T = tokens x 6, both projections): the 32-group fold (1)
     * below 6,144, the chunk chain (2) from 6,144 (xeon r242t-za, ETP=1 rank 0 layer 20 w640, us a layer-chain group / chain:
     * 16 tokens 534.1 / 564.9, 64 1,254.6 (chain gate_up) / 1,335.7, 96 1,710.3 / 1,721.9, 128 1,591.9 / 1,612.2, 512 2,418.4 /
     * 2,451.4, 1,024 3,319.5 / 3,292.9, 2,048 5,053.8 / 4,963.6, 4,096 9,085.4 / 8,672.3). Bench hook r4d_moe_mxfp4_i8form. */
    m.i8 = aq->dtype != RAD_I8 ? 0 : g_mx_i8form ? g_mx_i8form : m.T < 6144 ? 1 : 2;
    m.fch = !m.i8 && (mx_fch() == 2 || (mx_fch() == 1 && m.T >= R4D_FCH_MIN)) ? 1 : 0;   /* lever FCH (P64 forms only) */
    /* MXFP4 TP8 (b): the bench hook's pinned forms (r4d_moe_mxfp4_pin_form), then DeepSeek's whole-expert shapes under
     * R4D_MX_P64_DS (mx_p64_ds above). */
    const RadTensor* const wq[2] = { w[0], w[1] };
    const RadTensor* const sq[2] = { s[0], s[1] };
    if (g_mx_form_pin == 6) return m.i8 ? RAD_E_DTYPE : mx_reg_tile(g_mx_pin_tile, stream, aq, as, wq, sq, sorted, off, y, m);   /* lever MXR */
    if (g_mx_form_pin == 1 || g_mx_form_pin == 5) {   /* 5: the P64 tile on the live-jobs grid (lever MXJ) */
        m.stage_out = g_mx_pin_so;
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        return mx_p64_ds_tile(g_mx_pin_tile, stream, aq, as, wq, sq, sorted, off, y, m, g_mx_form_pin == 5);
    }
    const bool ds_ep = (mx_p64_ds() || m.i8) && top == 6 && nn[0] == nn[1] && kk[0] == kk[1] &&
                       ((parts == 2 && nn[0] == 4608 && kk[0] == 5120) ||
                        (parts == 1 && nn[0] == 5120 && kk[0] == 2304));
    /* The tile by routed rows a call (m.T = tokens x 6, both projections), measured on the xeon (GPU2, cold, layer 20's real
     * values on EP rank 0's 96 experts, X7 routing; tp8/mx4tp8/a8/xeon-a8.md, screen 1): under 768 rows (128 tokens) BM16 BN128
     * K256 from 96 rows (16 / 32 / 64 tokens: 556 / 879 / 1,098 us a layer-chain against the expert-major form's 571 / 898 /
 * 1,135); to 3,071
     * rows gate_up BM32 BN64 K256, down BM32 BN128 K128 (128 / 256 tokens: 1,532 / 1,819 against the row groups' 7,496 /
     * 11,107 that serve these heights today); to 6,143 gate_up BM32 BN64 K128 (512 tokens: 2,274 against 17,497); from 6,144
     * rows (1,024 tokens) BM64 BN128 K128 with the LDS output for both (1,024 / 2,048 / 4,096 tokens: 2,910 / 4,671 / 8,097
     * against 28,718 / 53,240 / 94,666). */
    if (ds_ep && g_mx_form_pin == 0 && (m.T >= 96 || m.i8)) {   /* below 16 tokens (unmeasured): the expert-major form, the same bytes;
                                                                    * the iu8 twin (round 242): tile 5 on the live-jobs grid there */
        const int tile = m.T < 768 ? 5 : m.T < 6144 ? (m.sorted_a ? 8 : m.T < 3072 ? 0 : 6) : 2;
        m.stage_out = tile == 2;
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        const int rc = mx_p64_ds_tile(tile, stream, aq, as, wq, sq, sorted, off, y, m, m.i8 && m.T < 96);
        if (rc != RAD_E_SHAPE) return rc;   /* a grid past 65,535 jobs: the forms below */
    }
    /* MXFP4 TP8 (b2), R4D_MX_P64_DS: DeepSeek's ETP=1 width slices (deepseek41 RADIANCE_DS41_ETP=1 + RADIANCE_DS41_MX_A8: every
     * rank holds all 384 experts as parity-class slices, ds41_etp.h etp_slice: 640 / 512 wide, either class the wider) -- gate_up
     * in two parts at K 5120 and N 2 x the class's width, down N 5120 at K the class's width, each width a multiple of 128 below
     * the whole 2,304 -- take P64 tiles by routed rows a call (m.T = tokens x 6), measured on the xeon (GPU2, cold, layer 20's
     * real values on a rank's 384 slices, X7 routing; tp8/mx4tp8/a8/xeon-etp.md): from 96 rows gate_up BM32 BN64 K256 (16 / 64 /
     * 256 tokens 346 / 802 / 1,175 us against the expert-major form's 350 / 819 / 1,535), from 3,072 BM32 BN128 K128 (1,024 / 2,048:
     * 1,773 / 2,777), from 18,432 BM64 BN64 K256 with the LDS output (4,096: 5,090 against 5,487); down BM32 BN128 K128 (16 / 64 /
     * 256: 240 / 486 / 704 against 247 / 540 / 918), from 6,144 BM64 BN128 K128 with the LDS output (1,024 / 4,096: 1,178 /
     * 2,836). Below 96 rows the expert-major form. The same per-element sequence: no byte moves. */
    const auto ds_w = [](long v) { return v >= 128 && v < 2304 && v % 128 == 0; };
    const bool ds_etp = !ds_ep && (mx_p64_ds() || m.i8) && top == 6 &&
                        ((parts == 2 && kk[0] == 5120 && kk[1] == 5120 && ds_w(nn[0] / 2) && ds_w(nn[1] / 2)) ||
                         (parts == 1 && nn[0] == 5120 && nn[1] == 5120 && ds_w(kk[0]) && ds_w(kk[1])));
    /* DRAFTER lever MXJ (R4D_MX_DJ=1): at the ETP=1 slices gate_up up to 192 routed rows (32 tokens) on the live-jobs grid at
     * tile 0 (also under 96 rows, instead of the expert-major form's (E + 1) x N / 64 blocks); the down below. First screen (xeon GPU1 r241, layer 20 w640, rank 0, us a layer-chain: 5 / 10 / 20 tokens (uniform routing) -12.1 / -12.0 /
     * -5.4 %, 16 / 32 tokens (X7) -7.5 / -2.9 %; at 48 / 64 tokens +1.1 / +2.9 %, so not there). Every form, the same bytes. */
    /* r241k/l: the down call (sorted rows, K = the class width) on the live-jobs grid at BM16 BN128 K256 with FOUR column tiles a
     * block streamed as one stage sequence (tile 14) up to 384 rows (64 tokens): down us a call at 5 / 10 / 20 / 48 / 64 tokens
     * 99-103 / 165-174 / 294-304 (the grid alone) -> 93-98 / 157-167 / 274-286, and 383-439 / 433-513 (today's tile 8) -> 331-370 /
     * 381-461. gate_up keeps tile 0 (on the grid up to 192 rows). */
    const bool dj = (mx_dj() == 1 || m.i8) && m.T <= (m.sorted_a ? 384 : 192);   /* the iu8 twin: MXJ's grid always */
    if (ds_etp && g_mx_form_pin == 0 && (m.T >= 96 || dj)) {
        const int tile = dj && m.sorted_a ? DJ_DOWN
                         : m.T < 96 ? DJ_GU16
                         : m.sorted_a ? (m.T < 6144 ? 8 : 2) : m.T < 3072 ? 0 : m.T < 18432 ? 8 : 1;
        m.stage_out = (m.sorted_a && tile == 2) || (!m.sorted_a && tile == 1);
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        const int rc = mx_p64_ds_tile(tile, stream, aq, as, wq, sq, sorted, off, y, m, dj);
        if (rc != RAD_E_SHAPE) return rc;
    }
    if (m.i8) return RAD_E_DTYPE;   /* the iu8 twin exists for the P64 forms only */
    // Validated GLM projections at TP4 and TP8: retain the small/decode path and other models.
    const bool glm_prefill = ne == 288 && top == 8 && nn[0] == nn[1] && kk[0] == kk[1] &&
                             ((parts == 2 && (nn[0] == 1024 || nn[0] == 512) && kk[0] == 4096) ||
                              (parts == 1 && nn[0] == 4096 && (kk[0] == 512 || kk[0] == 256)));
    const bool tp8 = glm_prefill && (nn[0] == 512 || kk[0] == 256);
    /* The P64 form from a routed-row bound per projection, ahead of the expert-major band (its
     * down bound overlaps it): gate_up from 769 rows, where the prefill forms begin, down from
     * 20 rows an expert at GLM's 288. At GLM's TP8 slices only, the measured ones; a grid P64
     * cannot address takes the forms below. The tile follows the rows an expert, measured at the
     * TP8 slices (perfmx, cold): down BM32 BN64 K128 over four column tiles up to 3072 tokens
     * (2048: 647 against 831 us), above BM64 BN128 K128 x4 with the LDS output (4096: 1101
     * against 1607); gate_up BM32 BN64 K256 up to 1536 tokens (768: 563 against 660), BM64 BN64
     * K256 up to 3072 (2048: 941 against 995), above BM64 BN128 K128 with the LDS output (4096:
     * 1715 against 1915). */
    const bool resident = m.K <= 256, wide = m.T >= 24576;
    const long bm = wide || (!resident && m.T >= 12288) ? 64 : 32;
    if (g_mx_form_pin == 0 && tp8 && m.T >= (m.sorted_a ? 5760 : 769) && (m.T + bm - 1) / bm + m.experts <= 65535) {
        m.stage_out = wide;
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        const long jobs = (m.T + bm - 1) / bm + m.experts;
#define MX_P64(BM, BN, SK, CT, R)                                                                  \
    R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, R>),                                    \
             dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0,                      \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, \
             s[1]->data, (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m)
        if (resident) return wide ? MX_P64(64, 128, 128, 4, true) : MX_P64(32, 64, 128, 4, true);
        if (wide) return MX_P64(64, 128, 128, 1, false);
        return bm == 64 ? MX_P64(64, 64, 256, 1, false) : MX_P64(32, 64, 256, 1, false);
#undef MX_P64
    }
    /* The small-M form at GLM's slices, ahead of the expert-major band (perfmx, cold, its output
     * byte-identical to the expert-major form's). At the TP8 slices: gate_up up to 384 routed rows,
     * down up to 32, where it stops gaining (at 5 to 8 tokens it reads 3 to 5 % slower than the
     * staged form); on gfx1201 it is 6 to 16 % faster than the expert-major form for gate_up from
     * 1 to 48 tokens, and 4 to 23 % for down from 1 to 4. At the TP4 slices (--perfmx-tp 4):
     * gate_up from 2 to 48 tokens, 3 to 18 % faster (at one token it reads 5 % slower), and down
     * up to 48 tokens at the K256 x4 tiles, 37 % faster at one token and 4 % at 48. */
    const bool tp8_small = tp8 && m.T <= (m.sorted_a ? 32 : 384);
    const bool tp4 = glm_prefill && !tp8;
    const bool tp4_small = tp4 && m.T <= 384 && (m.sorted_a || m.T > m.topk);
    if (g_mx_form_pin == 0 && (g_mx_small_pin == 1 || g_mx_small_pin == 3
            ? glm_prefill && m.T <= 384
            : g_mx_small_pin != 2 && (tp8_small || tp4_small))) {
        const long rows = std::min<long>(m.experts, m.T) + 1;
#define MX_SMALL(SK, CT)                                                                           \
    R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT>),                                             \
             dim3(((long)m.N + 64 * CT - 1) / (64 * CT), rows), dim3(128), 0,                      \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,             \
             w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,              \
             (uint16_t*)y->data, m)
        return m.K <= 256 || g_mx_small_pin == 3 || (g_mx_small_pin == 0 && tp4 && m.sorted_a)
                   ? MX_SMALL(256, 4)
                   : MX_SMALL(512, 1);
#undef MX_SMALL
    }
    /* The expert-major form up to a routed-row bound per projection (token rows: gate_up, sorted
     * rows: down), measured at GLM's TP8 slices: gate_up up to 768 rows, where the prefill form
     * overtakes it, down up to 6143 rows (at 8192 the pipelined prefill form reads the slice
     * 2.2 times less often and wins by a quarter). Other shapes keep the decode band. A K of 256
     * takes 128 stages over four column tiles, a longer K the 256 stage over one. */
    if (g_mx_form_pin == 2 || (g_mx_form_pin == 0 && m.T <= (tp8 ? (m.sorted_a ? 6143 : 768) : 511))) {
#define MX_EXPERTS(KERNEL, C)                                                                      \
    R4D_EMIT(stream, KERNEL, dim3(((long)m.N + 64 * C - 1) / (64 * C), m.experts + 1), dim3(128),  \
             0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,          \
             w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,              \
             (uint16_t*)y->data, m)
        if (m.K <= 256) return MX_EXPERTS((moe_mxfp4_expert_staged_kernel<128, 4>), 4);
        return MX_EXPERTS((moe_mxfp4_expert_kernel<4, 256>), 1);
#undef MX_EXPERTS
    }
    /* From 512 routed rows (past the expert-major band) the GLM prefill form at GLM's slices, in
     * jobs of 32 rows of one expert; elsewhere the row groups, 16 sorted rows a block. */
    const bool pipe = g_mx_form_pin == 3 || (g_mx_form_pin == 0 && glm_prefill && m.T >= 512);
    const int jobs = pipe ? (m.T + 31) / 32 + m.experts : (m.T + 15) / 16;
    if (jobs > 65535) return RAD_E_SHAPE;
    if (pipe)
        return R4D_EMIT(stream, moe_mxfp4_prefill_kernel, dim3(((long)m.N + 63) / 64, jobs),
                        dim3(256), 0, (const uint8_t*)aq->data, (const float*)as->data,
                        w[0]->data, s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                        (const int*)off->data, (uint16_t*)y->data, m);
    return R4D_EMIT(stream, moe_mxfp4_fp8_kernel, dim3(((long)m.N + 15) / 16, jobs), dim3(32), 0,
                    (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                    w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                    (uint16_t*)y->data, m);
}
}
extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return body(a, stream); }
extern "C" void r4d_moe_mxfp4_pin_small(int form) { g_mx_small_pin = form; }
/* DRAFTER lever MXJ bench hook: 1 the live-jobs grid in the rule (as R4D_MX_DJ=1), 0 off. */
extern "C" void r4d_moe_mxfp4_dj(int on) { g_mx_dj = on == 1 ? 1 : 0; }
/* DRAFTER round 242 bench hook: the iu8 twin's form (0 the rule, 1 the 32-group fold, 2 the chunk chain). */
extern "C" void r4d_moe_mxfp4_i8form(int form) { g_mx_i8form = form == 1 || form == 2 ? form : 0; }
/* DRAFTER round 243 bench hook: lever FCH (0 off, 1 the rule, 2 every P64 call). */
extern "C" void r4d_moe_mxfp4_fch(int on) { g_mx_fch = on == 1 || on == 2 ? on : 0; }
/* DRAFTER round 243 bench hook: lever PF2 (0 off, 1 the rule, 2 every P64 call). */
extern "C" void r4d_moe_mxfp4_pf2(int on) { g_mx_pf2 = on == 1 || on == 2 ? on : 0; }
/* MXFP4 TP8 (b) bench hook: see g_mx_form_pin. */
extern "C" void r4d_moe_mxfp4_pin_form(int form, int tile, int stage_out) {
    g_mx_form_pin = form;
    g_mx_pin_tile = tile;
    g_mx_pin_so = stage_out;
}
