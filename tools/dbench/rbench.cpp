/* rbench (DRAFTER track, tp8 loop 19.11.2026 round 17) -- one card, the TRUNK's router (DeepSeek-V4.1: K 5120, 384 experts, top 6,
 * sqrtsoftplus + bias, norm; bf16 weights; every expert local = TP4's expert split) at a lane's rows, through libr4d's own code
 * (r4d_ds41_elem.hip included whole, so the stock templates are the served ones):
 *   stock  router_gemm_scored_scatter_kernel = the served fused launch at <= 48 rows (form --form, 8 = the rule at 17..48; 0 = the
 *          stock map); also run above 48 rows here (the engine caps it at 48: kRgsMaxRows) to price the 49..64-row case
 *   gemm   its GEMM part alone (tile_wave on the same map, no arrival / tail)
 *   tail   router_scored_scatter_kernel on the logits (= the served 49..64-row selection + sort launch)
 *   rgp    lever RGP: the same GEMM map, then a per-ROW-GROUP last arriver runs router_scored_row for its R rows (in parallel across
 *          row groups) into a slot list, and the last row group runs the stock small sort -- every output the stock bytes
 * Timing: warm = --iters launches back to back between two events (mean); cold = each launch after a 256 MiB READ (TESTING.md rule 2; --coldw:
 * a 256 MiB memset, r17a-f's method), median of 60.
 * usage: rbench [--rows 16,24,32,40,48,56,64] [--iters 200] [--form 8] */
#include "r4d_ds41_elem.hip"

#include <algorithm>
#include <functional>
#include <type_traits>
#include <cstdio>
#include <string>
#include <vector>

const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;
unsigned int* r4d_8a8_split_ctr(RadStream, const void*) { return nullptr; }
static int g_form = 8;
static int g_coldw = 0;   /* --coldw: the round-17 r17a-f cold = a 256 MiB WRITE (memset) before each launch; default the read (TESTING.md rule 2) */
int r4d_f32dec_rgs_form(int) { return g_form; }

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace rb {

/* the GEMM part of the fused launch alone (router_gemm_scored_scatter_kernel's first two lines) */
template <int R, int C, int U, uint32_t NW>
__global__ __launch_bounds__(NW * 32) void gemm_only_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg,
                                                            long lp, int m, int ne, int K) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int c0 = ((int)blockIdx.x * (int)NW + wave) * C, r0 = (int)blockIdx.y * R;
    if (c0 < ne && r0 < m) r4d_gf32::tile_wave<R, C, U, uint16_t>(x, wt, lg, xp, wtp, lp, m, ne, K, c0, r0, lane);
}

/* lever RGP: per-row-group selection. ctr[0] = the row groups' arrival counter, ctr[1 + y] = row group y's workgroups' counter
 * (each reset by its last arriver, as the stock counter). slots[m * k] = the sort's slot list (sort_place of the row's experts, -1
 * outside the slice), handed from the row groups to the sorting workgroup through memory (release / acquire fences as the
 * stock launch hands its logits). */
template <int R, int C, int U, uint32_t NW, bool INV>
__global__ __launch_bounds__(NW * 32) void rgp_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg, long lp,
                                                      int m, int ne, int K, const float* bias, long bp, int32_t* ids, long ip,
                                                      float* weights, long wp, int32_t* sorted, int32_t* off, int32_t* cnt,
                                                      int32_t* inv, int n_local, int k, int norm, float factor, int base,
                                                      r4d_moesort::Protect prot, unsigned* ctr, int32_t* slots) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int c0 = ((int)blockIdx.x * (int)NW + wave) * C, r0 = (int)blockIdx.y * R;
    if (c0 < ne && r0 < m) r4d_gf32::tile_wave<R, C, U, uint16_t>(x, wt, lg, xp, wtp, lp, m, ne, K, c0, r0, lane);
    __shared__ unsigned s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = ctr + 1 + blockIdx.y;
        const unsigned old = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.x ? 1u : 0u;
        if (s_last) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();   /* the row group's logits from the other workgroups */
    for (int r = r0 + wave; r < r0 + R && r < m; r += (int)NW) {
        const int e = router_scored_row<12, kSqrtSoftplus>(lg, lp, bias, bp, ids, ip, weights, wp, r, ne, k, norm, factor, lane) - base;
        if (lane < k) slots[r * k + lane] = e >= 0 && e < n_local ? r4d_moesort::sort_place(e, (uint32_t)n_local, prot) : -1;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.y ? 1u : 0u;
        if (s_last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    __shared__ r4d_moesort::ScatterLds<NW> sl;
    for (int e = threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
    for (int i = threadIdx.x; i < m * k; i += (int)(NW * 32)) sl.e[i] = __hip_atomic_load(slots + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    r4d_moesort::scatter_small_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
}


/* lever RGW (round 17): the router GEMM with 16-byte loads and the stock arithmetic. The stock tile_wave gives lane l the k
 * residue class l (k = l, l+32, ... ascending, fmaf) and then the xor butterfly 16, 8, 4, 2, 1 over the 32 class sums. Here a
 * group of 4 lanes holds the 32 classes (lane sub holds classes 8 sub .. 8 sub + 7: one uint4 = 8 bf16 of k a step), each class
 * the same ascending fmaf chain; the butterfly's levels 16 / 8 run across the group's lanes (xor 2 / xor 1), levels 4 / 2 / 1
 * inside the lane, so every logit is the stock bytes (fp addition commutes: own + other = other + own). A wave = 8 groups x C
 * experts each, R rows; FUSED adds rgp's per-row-group selection and the small sort. */
__device__ __forceinline__ void bf8(const uint4 v, float* f) {
    const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) { f[2 * i] = __uint_as_float(d[i] << 16); f[2 * i + 1] = __uint_as_float(d[i] & 0xffff0000u); }
}
template <int R, int C, int U, uint32_t NW, bool FUSED>
__global__ __launch_bounds__(NW * 32) void rgw_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg, long lp,
                                                      int m, int ne, int K, const float* bias, long bp, int32_t* ids, long ip,
                                                      float* weights, long wp, int32_t* sorted, int32_t* off, int32_t* cnt,
                                                      int n_local, int k, int norm, float factor, int base,
                                                      r4d_moesort::Protect prot, unsigned* ctr, int32_t* slots) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, g = lane >> 2, sub = lane & 3;
    const int wc0 = ((int)blockIdx.x * (int)NW + wave) * 8 * C, c0 = wc0 + g * C, r0 = (int)blockIdx.y * R;
    if (wc0 < ne && r0 < m) {
        const uint4* xr[R];
        const uint4* wr[C];
#pragma unroll
        for (int q = 0; q < R; ++q) xr[q] = (const uint4*)(x + (long)(r0 + q < m ? r0 + q : m - 1) * xp);
#pragma unroll
        for (int c = 0; c < C; ++c) wr[c] = (const uint4*)(wt + (long)(c0 + c < ne ? c0 + c : ne - 1) * wtp);
        float acc[R][C][8];
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[q][c][j] = 0.0f;
        const int nb = K / 8;   /* uint4 a row; the caller holds K % (32 U) == 0 */
        for (int kb = sub; kb < nb; kb += 4 * U) {
            uint4 wv[U][C], xv[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int c = 0; c < C; ++c) wv[u][c] = wr[c][kb + 4 * u];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int q = 0; q < R; ++q) xv[u][q] = xr[q][kb + 4 * u];
            __builtin_amdgcn_sched_barrier(0);   /* every load of the step issued before its FMAs (the scheduler otherwise sinks them) */
#pragma unroll
            for (int u = 0; u < U; ++u) {
                float wf[C][8];
#pragma unroll
                for (int c = 0; c < C; ++c) bf8(wv[u][c], wf[c]);
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    float xf[8];
                    bf8(xv[u][q], xf);
#pragma unroll
                    for (int c = 0; c < C; ++c)
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[q][c][j] = fmaf(xf[j], wf[c][j], acc[q][c][j]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int c = 0; c < C; ++c) {
                float* s = acc[q][c];
#pragma unroll
                for (int j = 0; j < 8; ++j) s[j] += __shfl_xor(s[j], 2, 32);   /* level 16: class ^ 16 = sub ^ 2 */
#pragma unroll
                for (int j = 0; j < 8; ++j) s[j] += __shfl_xor(s[j], 1, 32);   /* level 8: sub ^ 1 */
                const float t0 = s[0] + s[4], t1 = s[1] + s[5], t2 = s[2] + s[6], t3 = s[3] + s[7];   /* level 4 */
                const float u0 = t0 + t2, u1 = t1 + t3;                                               /* level 2 */
                const float v = u0 + u1;                                                              /* level 1 */
                if (sub == 0 && r0 + q < m && c0 + c < ne) lg[(long)(r0 + q) * lp + c0 + c] = v;
            }
    }
    if constexpr (FUSED) {
        __shared__ unsigned s_last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned* cc = ctr + 1 + blockIdx.y;
            const unsigned old = __hip_atomic_fetch_add(cc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = old + 1u == gridDim.x ? 1u : 0u;
            if (s_last) __hip_atomic_store(cc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        for (int r = r0 + wave; r < r0 + R && r < m; r += (int)NW) {
            const int e = router_scored_row<12, kSqrtSoftplus>(lg, lp, bias, bp, ids, ip, weights, wp, r, ne, k, norm, factor, lane) - base;
            if (lane < k) slots[r * k + lane] = e >= 0 && e < n_local ? r4d_moesort::sort_place(e, (uint32_t)n_local, prot) : -1;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned old = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = old + 1u == gridDim.y ? 1u : 0u;
            if (s_last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        __shared__ r4d_moesort::ScatterLds<NW> sl;
        for (int e = threadIdx.x; e < n_local; e += (int)(NW * 32)) sl.cnt[e] = 0;
        for (int i = threadIdx.x; i < m * k; i += (int)(NW * 32)) sl.e[i] = __hip_atomic_load(slots + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        lds_barrier();
        r4d_moesort::scatter_small_place<NW, false>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, nullptr);
    }
}

/* TESTING.md rule 2's cold: a 256 MiB READ through the hierarchy before each launch (clean lines, no write-back on eviction) */
__global__ __launch_bounds__(256) void flush_read_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint32_t acc = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { const uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}


/* lever RGL (round 17, bench only): the router GEMM with its operands streamed through LDS -- the stock arithmetic (lane l: k = l, l+32,
 * ... ascending fmaf, then the butterfly) on LDS reads; the workgroup loads chunk c+1 with 16-byte loads into registers while it computes
 * chunk c, then parks them in the other LDS buffer (double buffer). Waves WR x WC, each an R x C tile; a workgroup RG = R WR rows x
 * EG = C WC experts. XF: x parked as f32 (converted once a workgroup) instead of bf16. */
template <int R, int C, int WR, int WC, int KC, bool XF>
__global__ __launch_bounds__(WR * WC * 32) void rgl_gemm_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg,
                                                                 long lp, int m, int ne, int K) {
    constexpr int NW = WR * WC, NT = NW * 32, RG = R * WR, EG = C * WC;
    constexpr int WV = EG * KC / 8, XV = RG * KC / 8, NV = (WV + XV + NT - 1) / NT;   /* uint4 a chunk, a thread */
    typedef typename std::conditional<XF, float, uint16_t>::type XT;
    __shared__ uint16_t sw[2][EG][KC];
    __shared__ XT sx[2][RG][KC];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wr = wave / WC, wc = wave % WC;
    const int e0 = (int)blockIdx.x * EG, r0 = (int)blockIdx.y * RG;
    uint4 st[NV];
    auto issue = [&](int c) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i * NT;
            if (v < WV) {
                const int e = v / (KC / 8), o = v % (KC / 8), ec = e0 + e < ne ? e0 + e : ne - 1;
                st[i] = ((const uint4*)(wt + (long)ec * wtp + (long)c * KC))[o];
            } else if (v < WV + XV) {
                const int q = (v - WV) / (KC / 8), o = (v - WV) % (KC / 8), rc = r0 + q < m ? r0 + q : m - 1;
                st[i] = ((const uint4*)(x + (long)rc * xp + (long)c * KC))[o];
            }
        }
    };
    auto park = [&](int b) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i * NT;
            if (v < WV) {
                const int e = v / (KC / 8), o = v % (KC / 8);
                *(uint4*)&sw[b][e][o * 8] = st[i];
            } else if (v < WV + XV) {
                const int q = (v - WV) / (KC / 8), o = (v - WV) % (KC / 8);
                if constexpr (XF) {
                    float f[8];
                    bf8(st[i], f);
                    *(float4*)&sx[b][q][o * 8] = make_float4(f[0], f[1], f[2], f[3]);
                    *(float4*)&sx[b][q][o * 8 + 4] = make_float4(f[4], f[5], f[6], f[7]);
                } else {
                    *(uint4*)&sx[b][q][o * 8] = st[i];
                }
            }
        }
    };
    float sum[R][C];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) sum[q][c] = 0.0f;
    const int nch = K / KC;
    issue(0);
    park(0);
    lds_barrier();
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        if (ch + 1 < nch) issue(ch + 1);
#pragma unroll 4
        for (int kk = 0; kk < KC / 32; ++kk) {
            const int j = kk * 32 + lane;
            float wf[C];
#pragma unroll
            for (int c = 0; c < C; ++c) wf[c] = bf16_to_f32(sw[b][wc * C + c][j]);
#pragma unroll
            for (int q = 0; q < R; ++q) {
                float v;
                if constexpr (XF) v = sx[b][wr * R + q][j];
                else v = bf16_to_f32(sx[b][wr * R + q][j]);
#pragma unroll
                for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, wf[c], sum[q][c]);
            }
        }
        if (ch + 1 < nch) park(b ^ 1);
        lds_barrier();
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = sum[q][c];
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v, mask, 32);
            const int r = r0 + wr * R + q, e = e0 + wc * C + c;
            if (lane == 0 && r < m && e < ne) lg[(long)r * lp + e] = v;
        }
}

/* lever RGC (round 18, bench only): RGW's class groups on RGL's LDS double buffer. A 4-lane group holds the 32 k classes of an
 * output (lane sub: classes 8 sub .. 8 sub + 7, one 16-byte LDS read of 8 values a 32-k block), each class the stock ascending fmaf
 * chain, then RGW's butterfly (levels 16 / 8 across the group, 4 / 2 / 1 inside the lane) = the stock bytes. A wave = 8 groups;
 * group g takes the wave's experts c * 8 + g (c < C) and the wave's R rows. Workgroup = WR x WC waves: RG = R WR rows, EG = 8 C WC
 * experts, chunks of KC values double-buffered in LDS (16-byte global loads of chunk c+1 in flight while chunk c computes). Weight
 * rows parked at KC + 32 bf16 (row stride = 64 B mod 256: a half-wave's 4 groups on 4 distinct bank quarters); XF: x parked as f32
 * (converted once a workgroup), else bf16. WF: the weights parked as f32 too (no conversion in the loop). */
template <int R, int C, int WR, int WC, int KC, bool XF, bool WF>
__global__ __launch_bounds__(WR * WC * 32) void rgc_gemm_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg,
                                                                 long lp, int m, int ne, int K) {
    constexpr int NW = WR * WC, NT = NW * 32, RG = R * WR, EG = 8 * C * WC;
    constexpr int WV = EG * KC / 8, XV = RG * KC / 8, NV = (WV + XV + NT - 1) / NT;
    constexpr int WS = WF ? KC + 16 : KC + 32, XS = XF ? KC + 16 : KC + 32;   /* elements a parked row */
    typedef typename std::conditional<XF, float, uint16_t>::type XT;
    typedef typename std::conditional<WF, float, uint16_t>::type WTT;
    __shared__ __attribute__((aligned(16))) WTT sw[2][EG * WS];
    __shared__ __attribute__((aligned(16))) XT sx[2][RG * XS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wr = wave / WC, wc = wave % WC, g = lane >> 2, sub = lane & 3;
    const int e0 = (int)blockIdx.x * EG, r0 = (int)blockIdx.y * RG;
    uint4 st[NV];
    auto issue = [&](int ch) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i * NT;
            if (v < WV) {
                const int e = v / (KC / 8), o = v % (KC / 8), ec = e0 + e < ne ? e0 + e : ne - 1;
                st[i] = ((const uint4*)(wt + (long)ec * wtp + (long)ch * KC))[o];
            } else if (v < WV + XV) {
                const int q = (v - WV) / (KC / 8), o = (v - WV) % (KC / 8), rc = r0 + q < m ? r0 + q : m - 1;
                st[i] = ((const uint4*)(x + (long)rc * xp + (long)ch * KC))[o];
            }
        }
    };
    auto park = [&](int b) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int v = tid + i * NT;
            if (v < WV) {
                const int e = v / (KC / 8), o = v % (KC / 8);
                if constexpr (WF) {
                    float f[8];
                    bf8(st[i], f);
                    *(float4*)&sw[b][e * WS + o * 8] = make_float4(f[0], f[1], f[2], f[3]);
                    *(float4*)&sw[b][e * WS + o * 8 + 4] = make_float4(f[4], f[5], f[6], f[7]);
                } else {
                    *(uint4*)&sw[b][e * WS + o * 8] = st[i];
                }
            } else if (v < WV + XV) {
                const int q = (v - WV) / (KC / 8), o = (v - WV) % (KC / 8);
                if constexpr (XF) {
                    float f[8];
                    bf8(st[i], f);
                    *(float4*)&sx[b][q * XS + o * 8] = make_float4(f[0], f[1], f[2], f[3]);
                    *(float4*)&sx[b][q * XS + o * 8 + 4] = make_float4(f[4], f[5], f[6], f[7]);
                } else {
                    *(uint4*)&sx[b][q * XS + o * 8] = st[i];
                }
            }
        }
    };
    float acc[R][C][8];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[q][c][j] = 0.0f;
    const int nch = K / KC;
    issue(0);
    park(0);
    lds_barrier();
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        if (ch + 1 < nch) issue(ch + 1);
#pragma unroll 2
        for (int blk = 0; blk < KC / 32; ++blk) {
            const int ko = blk * 32 + 8 * sub;
            float wf[C][8];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int e = wc * 8 * C + c * 8 + g;
                if constexpr (WF) {
                    const float4 a = *(const float4*)&sw[b][e * WS + ko], d = *(const float4*)&sw[b][e * WS + ko + 4];
                    wf[c][0] = a.x; wf[c][1] = a.y; wf[c][2] = a.z; wf[c][3] = a.w; wf[c][4] = d.x; wf[c][5] = d.y; wf[c][6] = d.z; wf[c][7] = d.w;
                } else {
                    bf8(*(const uint4*)&sw[b][e * WS + ko], wf[c]);
                }
            }
#pragma unroll
            for (int q = 0; q < R; ++q) {
                float xf[8];
                const int rq = wr * R + q;
                if constexpr (XF) {
                    const float4 a = *(const float4*)&sx[b][rq * XS + ko], d = *(const float4*)&sx[b][rq * XS + ko + 4];
                    xf[0] = a.x; xf[1] = a.y; xf[2] = a.z; xf[3] = a.w; xf[4] = d.x; xf[5] = d.y; xf[6] = d.z; xf[7] = d.w;
                } else {
                    bf8(*(const uint4*)&sx[b][rq * XS + ko], xf);
                }
#pragma unroll
                for (int c = 0; c < C; ++c)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[q][c][j] = fmaf(xf[j], wf[c][j], acc[q][c][j]);
            }
        }
        if (ch + 1 < nch) park(b ^ 1);
        lds_barrier();
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float* s = acc[q][c];
#pragma unroll
            for (int j = 0; j < 8; ++j) s[j] += __shfl_xor(s[j], 2, 32);   /* level 16 */
#pragma unroll
            for (int j = 0; j < 8; ++j) s[j] += __shfl_xor(s[j], 1, 32);   /* level 8 */
            const float t0 = s[0] + s[4], t1 = s[1] + s[5], t2 = s[2] + s[6], t3 = s[3] + s[7];
            const float u0 = t0 + t2, u1 = t1 + t3;
            const float v = u0 + u1;
            const int r = r0 + wr * R + q, e = e0 + wc * 8 * C + c * 8 + g;
            if (sub == 0 && r < m && e < ne) lg[(long)r * lp + e] = v;
        }
}

/* lever RGT (round 19, bench only): the stock arithmetic (lane l: k = l, l+32, ... ascending fmaf, then the xor butterfly 16 .. 1)
 * on operands parked in LDS TRANSPOSED by k class: a chunk of KC = 32 S values of a row is parked as [class l][slot s] (value
 * k = 32 s + l at lane l, slot s), so lane l reads S consecutive steps of ITS OWN chain with one 16-byte LDS read (x: f32, 4 slots
 * a float4; weights: bf16, S slots a read) -- no lane-strided 2-byte reads (RGL) and no 8-class accumulators (RGC). Staging: a
 * unit = one row (or expert) x one group of 8 classes x all S slots = S 16-byte global loads (k = 32 s + 8 j4 .. + 7), transposed
 * in registers, 8 (x: 8 S / 4) LDS writes; double buffer, one barrier a chunk. Classes swizzled by row: row o's class l at slot
 * l ^ (o & 7) (the staging writes of 8 rows x 4 class groups spread over the banks; a lane's read stays one slot of 32 distinct). Waves WR x WC, each an R x C tile; a workgroup
 * RG = R WR rows x EG = C WC experts. Every output = the stock fmaf chain in the stock order, the stock butterfly. */
template <int R, int C, int WR, int WC, int S, int D = 1>
__global__ __launch_bounds__(WR * WC * 32) void rgt_gemm_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg,
                                                                 long lp, int m, int ne, int K) {
    static_assert(S == 4 || S == 8, "S");
    constexpr int NW = WR * WC, NT = NW * 32, RG = R * WR, EG = C * WC, KC = 32 * S, Q4 = S / 4;
    constexpr int NUN = (RG + EG) * 4, NU = (NUN + NT - 1) / NT;   /* staging units a chunk, a thread */
    typedef typename std::conditional<S == 8, uint4, uint2>::type WV;
    __shared__ float4 sx[2][RG][Q4][32];
    __shared__ WV sw[2][EG][32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wr = wave / WC, wc = wave % WC;
    const int e0 = (int)blockIdx.x * EG, r0 = (int)blockIdx.y * RG;
    uint4 st[D][NU][S];   /* D: chunks in flight (a register ring; chunk ch in set ch % D) */
    auto issue = [&](int ch, int dset) {
#pragma unroll
        for (int i = 0; i < NU; ++i) {
            const int u = tid + i * NT;
            if (u < NUN) {
                const int j4 = u & 3, o = u >> 2;
                const uint16_t* src;
                if (o < RG) { const int rc = r0 + o < m ? r0 + o : m - 1; src = x + (long)rc * xp; }
                else { const int ec = e0 + o - RG < ne ? e0 + o - RG : ne - 1; src = wt + (long)ec * wtp; }
                src += (long)ch * KC + 8 * j4;
#pragma unroll
                for (int s = 0; s < S; ++s) st[dset][i][s] = *(const uint4*)(const void*)(src + 32 * s);
            }
        }
    };
    auto park = [&](int b, int dset) {
#pragma unroll
        for (int i = 0; i < NU; ++i) {
            const int u = tid + i * NT;
            if (u < NUN) {
                const int j4 = u & 3, o = u >> 2;
#pragma unroll
                for (int c8 = 0; c8 < 8; ++c8) {
                    const int cl = 8 * j4 + c8, wd = c8 >> 1, sh = (c8 & 1) * 16;
                    uint32_t hv[S];
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        const uint4 sv = st[dset][i][s];
                        const uint32_t d = wd == 0 ? sv.x : wd == 1 ? sv.y : wd == 2 ? sv.z : sv.w;
                        hv[s] = (d >> sh) & 0xffffu;
                    }
                    if (o < RG) {
#pragma unroll
                        for (int q = 0; q < Q4; ++q)
                            sx[b][o][q][cl ^ (o & 7)] = make_float4(__uint_as_float(hv[4 * q] << 16), __uint_as_float(hv[4 * q + 1] << 16),
                                                          __uint_as_float(hv[4 * q + 2] << 16), __uint_as_float(hv[4 * q + 3] << 16));
                    } else {
                        WV wv;
                        if constexpr (S == 8) wv = make_uint4(hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16), hv[4] | (hv[5] << 16), hv[6] | (hv[7] << 16));
                        else wv = make_uint2(hv[0] | (hv[1] << 16), hv[2] | (hv[3] << 16));
                        sw[b][o - RG][cl ^ ((o - RG) & 7)] = wv;
                    }
                }
            }
        }
    };
    float sum[R][C];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) sum[q][c] = 0.0f;
    const int nch = K / KC;   /* a multiple of D (the callers' shapes) */
#pragma unroll
    for (int d = 0; d < D; ++d) issue(d, d);
    park(0, 0);
    lds_barrier();
    for (int ch0 = 0; ch0 < nch; ch0 += D)
#pragma unroll
    for (int dd = 0; dd < D; ++dd) {
        const int ch = ch0 + dd, b = ch & 1;
        if (ch + D < nch) issue(ch + D, dd);
        uint32_t wvr[C][2 * Q4];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const WV v = sw[b][wc * C + c][lane ^ ((wc * C + c) & 7)];
            if constexpr (S == 8) { wvr[c][0] = v.x; wvr[c][1] = v.y; wvr[c][2] = v.z; wvr[c][3] = v.w; }
            else { wvr[c][0] = v.x; wvr[c][1] = v.y; }
        }
#pragma unroll
        for (int q4 = 0; q4 < Q4; ++q4) {
            float4 xv[R];
#pragma unroll
            for (int q = 0; q < R; ++q) xv[q] = sx[b][wr * R + q][q4][lane ^ ((wr * R + q) & 7)];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint32_t d = wvr[c][2 * q4 + (t >> 1)];
                    const float wf = __uint_as_float((t & 1) ? (d & 0xffff0000u) : (d << 16));
#pragma unroll
                    for (int q = 0; q < R; ++q) {
                        const float xq = t == 0 ? xv[q].x : t == 1 ? xv[q].y : t == 2 ? xv[q].z : xv[q].w;
                        sum[q][c] = fmaf(xq, wf, sum[q][c]);
                    }
                }
            }
        }
        if (ch + 1 < nch) park(b ^ 1, (dd + 1) % D);
        lds_barrier();
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float v = sum[q][c];
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) v += __shfl_xor(v, mask, 32);
            const int r = r0 + wr * R + q, e = e0 + wc * C + c;
            if (lane == 0 && r < m && e < ne) lg[(long)r * lp + e] = v;
        }
}

/* lever RGM (DRAFTER track round 39, bench first): the router GEMM on v_wmma_f32_16x16x16_bf16 -- NOT the stock fmaf chain: rule B.
 * A workgroup = one 16-expert tile x RT row tiles (16 rows each); its S waves split K into S slices of K / S (wave w: k in
 * [w K/S, (w+1) K/S)); in a WMMA step lane half h supplies k = w K/S + h K/(2S) + 8 j .. + 7 for BOTH operands (A = x row nl,
 * B = weight row e0 + nl: one 16-byte load each), so a lane streams its half-slice contiguously. Each wave's 16 x 16 partials go to
 * LDS and the workgroup folds them in wave order ((p0 + p1) + p2) + ... -- the same order for every logit at every M: a row's
 * logits depend only on its own x row (deterministic, batch-invariant). FUSED: then RGP's tail -- the row group's last arriving
 * workgroup (ctr[1 + y]) runs router_scored_row for its RT 16 rows (a row a wave, wrapping) into the slot list, the last row group
 * (ctr[0]) runs the stock small sort: given the logits, ids / weights / sorted / offsets / counts are the stock function's bytes. */
typedef __bf16 rgm_v8bf __attribute__((ext_vector_type(8)));
typedef float rgm_v8f __attribute__((ext_vector_type(8)));
/* TM >= 4: the selection's per-expert part (router_scored_row's score and rank key, kSqrtSoftplus) moved into the GEMM epilogue,
 * one logit a thread across every workgroup (the same element functions: ds_exp_n<1> / ds_log1p_n<1> / sqrtf / ds_rank_key, so the
 * same bits); the row's tail then reads the keys and runs the stock 6 rounds, the weights from the scores of the chosen experts. */
__device__ __forceinline__ int rgm_select_row(const unsigned long long* keys, const float* pv, long kp, int32_t* ids, long ip,
                                              float* weights, long wp, long r, int ne, int k, int norm, float factor, int lane) {
    unsigned long long key[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) { const int e = lane + 32 * i; key[i] = e < ne ? keys[r * kp + e] : 0ull; }
    unsigned long long below = ~0ull, mine = 0;
    for (int j = 0; j < k; ++j) {
        unsigned long long best = 0;
#pragma unroll
        for (int i = 0; i < 12; ++i) { const unsigned long long c = key[i] < below ? key[i] : 0ull; best = c > best ? c : best; }
        best = ds_wave_max_u64(best);
        if (lane == j) mine = best;
        below = best;
    }
    const int e = mine ? (int)~(uint32_t)mine : 0;
    const float chosen = pv[r * kp + e];
    float total = 0;
    for (int j = 0; j < k; ++j) total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) { ids[r * ip + lane] = e; weights[r * wp + lane] = chosen * mult; }
    return e;
}
template <int S, int RT, int U, int TM, int ET = 1>   /* TM: 0 GEMM only, 1 + counters / fences, 2 + selection, 3 + sort (full); 4 = 3 with the
                                                         epilogue keys, 5 = 4 without the sort. ET: 16-expert tiles a wave (one A load for ET WMMAs) */
__global__ __launch_bounds__(S * 32) void rgm_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg, long lp,
                                                     int m, int ne, int K, const float* bias, long bp, int32_t* ids, long ip,
                                                     float* weights, long wp, int32_t* sorted, int32_t* off, int32_t* cnt,
                                                     int n_local, int k, int norm, float factor, int base,
                                                     r4d_moesort::Protect prot, unsigned* ctr, int32_t* slots,
                                                     unsigned long long* keys, float* pv) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, nl = lane & 15, h = lane >> 4;
    const int e0 = (int)blockIdx.x * 16 * ET, r0 = (int)blockIdx.y * 16 * RT;
    const int ks = K / S, half = ks >> 1, J = ks >> 4;   /* K % (16 S) == 0 */
    const long kb = (long)wave * ks + (long)h * half;
    const uint4* bpp[ET];
#pragma unroll
    for (int q = 0; q < ET; ++q) { const int e = e0 + 16 * q + nl; bpp[q] = (const uint4*)(wt + (long)(e < ne ? e : ne - 1) * wtp + kb); }
    const uint4* app[RT];
    bool rv[RT];
#pragma unroll
    for (int t = 0; t < RT; ++t) {
        const int r = r0 + 16 * t + nl;
        rv[t] = r < m;
        app[t] = (const uint4*)(x + (long)(r < m ? r : 0) * xp + kb);
    }
    rgm_v8f c[RT][ET];
#pragma unroll
    for (int t = 0; t < RT; ++t)
#pragma unroll
        for (int q = 0; q < ET; ++q) c[t][q] = (rgm_v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    int ntv = 0;   /* row tiles with any valid row: the rest skip their WMMAs */
#pragma unroll
    for (int t = 0; t < RT; ++t) ntv += r0 + 16 * t < m ? 1 : 0;
    for (int j = 0; j < J; j += U) {
        uint4 bv[U][ET], av[U][RT];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < ET; ++q) bv[u][q] = bpp[q][j + u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < RT; ++t) {
                uint4 z = { 0u, 0u, 0u, 0u };
                if (t < ntv) { z = app[t][j + u]; if (!rv[t]) z = (uint4){ 0u, 0u, 0u, 0u }; }
                av[u][t] = z;
            }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < RT; ++t)
                if (t < ntv)
#pragma unroll
                    for (int q = 0; q < ET; ++q)
                        c[t][q] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(rgm_v8bf, av[u][t]),
                                                                                   __builtin_bit_cast(rgm_v8bf, bv[u][q]), c[t][q]);
    }
    __shared__ float sp[S][RT * ET * 256];
    /* D lane L: column (expert) L % 16, rows 8 (L / 16) + i */
#pragma unroll
    for (int t = 0; t < RT; ++t)
#pragma unroll
        for (int q = 0; q < ET; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) sp[wave][(t * ET + q) * 256 + (8 * h + i) * 16 + nl] = c[t][q][i];
    __syncthreads();
    for (int q = threadIdx.x; q < RT * ET * 256; q += S * 32) {
        const int tq = q >> 8, row = r0 + 16 * (tq / ET) + ((q >> 4) & 15), col = e0 + 16 * (tq % ET) + (q & 15);
        float s = sp[0][q];
#pragma unroll
        for (int w = 1; w < S; ++w) s += sp[w][q];
        if (row < m && col < ne) {
            lg[(long)row * lp + col] = s;
            if (TM >= 4) {   /* router_scored_row's score + key for this logit (kSqrtSoftplus) */
                float t1[1] = { s };
                ds_exp_n(t1);
                ds_log1p_n(t1);
                const float pp = sqrtf(s > 20.0f ? s : t1[0]);
                pv[(long)row * lp + col] = pp;
                keys[(long)row * lp + col] = ds_rank_key(pp + bias[(long)col * bp], col);
            }
        }
    }
    if (TM == 0) return;
    __shared__ unsigned s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* gc = ctr + 1 + blockIdx.y;
        const unsigned old = __hip_atomic_fetch_add(gc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.x ? 1u : 0u;
        if (s_last) __hip_atomic_store(gc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();   /* the row group's logits from its other workgroups */
    if (TM >= 2)
    for (int r = r0 + wave; r < r0 + 16 * RT && r < m; r += S) {
        const int ee = (TM >= 4 ? rgm_select_row(keys, pv, lp, ids, ip, weights, wp, r, ne, k, norm, factor, lane)
                                : router_scored_row<12, kSqrtSoftplus>(lg, lp, bias, bp, ids, ip, weights, wp, r, ne, k, norm, factor, lane)) - base;
        if (lane < k) slots[r * k + lane] = ee >= 0 && ee < n_local ? r4d_moesort::sort_place(ee, (uint32_t)n_local, prot) : -1;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.y ? 1u : 0u;
        if (s_last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last || TM < 3 || TM == 5) return;
    __threadfence();
    __shared__ r4d_moesort::ScatterLds<(uint32_t)S> sl;
    for (int ex = threadIdx.x; ex < n_local; ex += S * 32) sl.cnt[ex] = 0;
    for (int i = threadIdx.x; i < m * k; i += S * 32) sl.e[i] = __hip_atomic_load(slots + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    r4d_moesort::scatter_small_place<(uint32_t)S, false>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, nullptr);
}

/* lever RGK (DRAFTER track round 39, EXACT): RGP (form 19's map: tile_wave R x C a wave, NW waves) with the selection's per-expert part
 * moved into the GEMM workgroup's epilogue -- each logit's score + rank key (router_scored_row's element functions) by one thread of the
 * workgroup that formed it, then the row group's tail runs rgm_select_row on the keys: logits = tile_wave's (the stock bytes), the
 * selection's function unchanged, so every output is the stock launch's bytes. */
template <int R, int C, int U, uint32_t NW, int TM>   /* TM 3 = full, 5 = no sort */
__global__ __launch_bounds__(NW * 32) void rgk_kernel(const uint16_t* x, long xp, const uint16_t* wt, long wtp, float* lg, long lp,
                                                      int m, int ne, int K, const float* bias, long bp, int32_t* ids, long ip,
                                                      float* weights, long wp, int32_t* sorted, int32_t* off, int32_t* cnt,
                                                      int n_local, int k, int norm, float factor, int base,
                                                      r4d_moesort::Protect prot, unsigned* ctr, int32_t* slots,
                                                      unsigned long long* keys, float* pv) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int cb = (int)blockIdx.x * (int)NW * C, c0 = cb + wave * C, r0 = (int)blockIdx.y * R;
    if (c0 < ne && r0 < m) r4d_gf32::tile_wave<R, C, U, uint16_t>(x, wt, lg, xp, wtp, lp, m, ne, K, c0, r0, lane);
    __syncthreads();   /* the workgroup's logits (written by its waves' lane 0) */
    for (int q = threadIdx.x; q < R * (int)NW * C; q += (int)NW * 32) {
        const int row = r0 + q / ((int)NW * C), col = cb + q % ((int)NW * C);
        if (row < m && col < ne) {
            const float s = lg[(long)row * lp + col];
            float t1[1] = { s };
            ds_exp_n(t1);
            ds_log1p_n(t1);
            const float pp = sqrtf(s > 20.0f ? s : t1[0]);
            pv[(long)row * lp + col] = pp;
            keys[(long)row * lp + col] = ds_rank_key(pp + bias[(long)col * bp], col);
        }
    }
    __shared__ unsigned s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* gc = ctr + 1 + blockIdx.y;
        const unsigned old = __hip_atomic_fetch_add(gc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.x ? 1u : 0u;
        if (s_last) __hip_atomic_store(gc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int r = r0 + wave; r < r0 + R && r < m; r += (int)NW) {
        const int ee = rgm_select_row(keys, pv, lp, ids, ip, weights, wp, r, ne, k, norm, factor, lane) - base;
        if (lane < k) slots[r * k + lane] = ee >= 0 && ee < n_local ? r4d_moesort::sort_place(ee, (uint32_t)n_local, prot) : -1;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = old + 1u == gridDim.y ? 1u : 0u;
        if (s_last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last || TM == 5) return;
    __threadfence();
    __shared__ r4d_moesort::ScatterLds<NW> sl;
    for (int ex = threadIdx.x; ex < n_local; ex += (int)NW * 32) sl.cnt[ex] = 0;
    for (int i = threadIdx.x; i < m * k; i += (int)NW * 32) sl.e[i] = __hip_atomic_load(slots + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    r4d_moesort::scatter_small_place<NW, false>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, nullptr);
}

}  // namespace rb

static RadTensor T(void* d, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = acc; acc *= shape[i]; }
    return t;
}
static uint16_t h_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static uint64_t g_rs = 0x5EEDD00Dull;
static uint64_t rnd() { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
static double gauss() { double u = ((rnd() >> 11) + 1.0) / 9007199254740993.0, v = (rnd() >> 11) / 9007199254740992.0; return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v); }
static uint64_t fnv(const void* p, size_t n) { const uint8_t* b = (const uint8_t*)p; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } return h; }

int main(int argc, char** argv) {
    std::vector<int> rows = { 16, 24, 32, 40, 48, 56, 64 };
    int iters = 200;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string("0"); };
        if (a == "--rows") { rows.clear(); std::string s = nx(); size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); rows.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--form") g_form = std::atoi(nx().c_str());
        else if (a == "--coldw") g_coldw = 1;
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 1; }
    }
    constexpr int K = 5120, NE = 384, TK = 6, NL = 384, MMAX = 64;
    const float factor = 1.5f;
    std::vector<uint16_t> hw((size_t)NE * K), hx((size_t)MMAX * K);
    std::vector<float> hb(NE);
    for (auto& v : hw) v = h_to_bf16((float)(gauss() * 0.02));
    for (auto& v : hb) v = (float)(gauss() * 0.05);
    for (int r = 0; r < MMAX; ++r) { const double s = std::ldexp(1.0, (int)(rnd() % 5) - 2); for (int i = 0; i < K; ++i) hx[(size_t)r * K + i] = h_to_bf16((float)(gauss() * s)); }
    void *dx, *dw, *db, *dcold, *dctr, *dslots, *dkeys, *dpv;
    CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMalloc(&dw, hw.size() * 2)); CK(hipMalloc(&db, hb.size() * 4));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dcold, (size_t)256 << 20)); CK(hipMemset(dcold, 1, (size_t)256 << 20));
    CK(hipMalloc(&dctr, 4096)); CK(hipMemset(dctr, 0, 4096));
    CK(hipMalloc(&dslots, MMAX * TK * 4));
    CK(hipMalloc(&dkeys, (size_t)MMAX * NE * 8)); CK(hipMalloc(&dpv, (size_t)MMAX * NE * 4));
    /* two output sets (A = stock, B = the variant), each with a guard tail */
    const size_t tail = 64, szl = (size_t)MMAX * NE * 4 + tail, szk = (size_t)MMAX * TK * 4 + tail, szo = (size_t)(NL + 1) * 4 + tail, szc = (size_t)NL * 4 + tail;
    void* o[2][6];
    const size_t sz[6] = { szl, szk, szk, szk, szo, szc };
    for (int f = 0; f < 2; ++f) for (int j = 0; j < 6; ++j) CK(hipMalloc(&o[f][j], sz[j]));
    r4d_moesort::Protect prot; std::memset(&prot, 0, sizeof(prot));
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    hipStream_t st; CK(hipStreamCreate(&st));
    auto timeit = [&](auto&& launch, double* warm, double* cold) {
        for (int i = 0; i < 5; ++i) launch();
        CK(hipStreamSynchronize(st));
        CK(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) launch();
        CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1)); *warm = ms * 1000.0 / iters;
        std::vector<double> c;
        for (int i = 0; i < 60; ++i) {
            if (g_coldw) CK(hipMemsetAsync(dcold, i & 0xff, (size_t)256 << 20, st));
            else hipLaunchKernelGGL(rb::flush_read_kernel, dim3(2048), dim3(256), 0, st, (const uint4*)dcold, ((size_t)256 << 20) / 16, (unsigned*)dctr + 1000);
            CK(hipEventRecord(e0, st)); launch(); CK(hipEventRecord(e1, st)); CK(hipEventSynchronize(e1));
            CK(hipEventElapsedTime(&ms, e0, e1)); c.push_back(ms * 1000.0);
        }
        std::sort(c.begin(), c.end()); *cold = c[c.size() / 2];
    };
    std::printf("rbench: K %d, %d experts (all local), top %d, sqrtsoftplus + bias, norm, bf16 weights (%.2f MB), iters %d, stock form %d\n",
                K, NE, TK, NE * K * 2 / 1e6, iters, g_form);
    for (int M : rows) {
        const RadTensor x = T(dx, RAD_BF16, { M, K }), w = T(dw, RAD_BF16, { NE, K }), bias = T(db, RAD_F32, { NE });
        RadTensor ot[2][6];
        for (int f = 0; f < 2; ++f) {
            ot[f][0] = T(o[f][0], RAD_F32, { M, NE }); ot[f][1] = T(o[f][1], RAD_I32, { M, TK }); ot[f][2] = T(o[f][2], RAD_F32, { M, TK });
            ot[f][3] = T(o[f][3], RAD_I32, { M * TK }); ot[f][4] = T(o[f][4], RAD_I32, { NL + 1 }); ot[f][5] = T(o[f][5], RAD_I32, { NL });
        }
        auto stock = [&](int f) {
            const int rc = rgs_emit<uint16_t, kSqrtSoftplus>(st, x, w, ot[f][0], bias, ot[f][1], ot[f][2], ot[f][3], ot[f][4], ot[f][5],
                                                             nullptr, M, NE, K, NL, TK, 1, factor, 0, prot, (unsigned*)dctr);
            if (rc < 0) { std::fprintf(stderr, "stock rc %d\n", rc); std::exit(3); }
        };
        auto gemm = [&]() {
            hipLaunchKernelGGL((rb::gemm_only_kernel<4, 8, 8, 16u>), dim3((NE + 16 * 8 - 1) / (16 * 8), (M + 3) / 4), dim3(16 * 32), 0, st,
                               (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], (long)NE, M, NE, K);
        };
        auto tail_ = [&]() {
            const int rc = router_scored_scatter_emit<kSqrtSoftplus>(st, ot[0][0], bias, ot[1][1], ot[1][2], &ot[1][3], &ot[1][4], &ot[1][5],
                                                                    nullptr, 0, nullptr, M, NE, NL, TK, 1, factor, 0, prot);
            if (rc < 0) { std::fprintf(stderr, "tail rc %d\n", rc); std::exit(3); }
        };
#define RGP(R, C, U, NW)                                                                                                              \
        [&]() {                                                                                                                       \
            hipLaunchKernelGGL((rb::rgp_kernel<R, C, U, NW, false>), dim3((NE + (NW) * (C) - 1) / ((NW) * (C)), (M + (R) - 1) / (R)), \
                               dim3((NW) * 32), 0, st, (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], \
                               (long)NE, M, NE, K, (const float*)db, 1L, (int32_t*)o[1][1], (long)TK, (float*)o[1][2], (long)TK,      \
                               (int32_t*)o[1][3], (int32_t*)o[1][4], (int32_t*)o[1][5], (int32_t*)nullptr, NL, TK, 1, factor, 0, prot, \
                               (unsigned*)dctr + 64, (int32_t*)dslots);                                                              \
        }
#define RGW(R, C, U, NW, FU)                                                                                                          \
        [&]() {                                                                                                                       \
            hipLaunchKernelGGL((rb::rgw_kernel<R, C, U, NW, FU>), dim3((NE + (NW) * 8 * (C) - 1) / ((NW) * 8 * (C)), (M + (R) - 1) / (R)), \
                               dim3((NW) * 32), 0, st, (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], \
                               (long)NE, M, NE, K, (const float*)db, 1L, (int32_t*)o[1][1], (long)TK, (float*)o[1][2], (long)TK,      \
                               (int32_t*)o[1][3], (int32_t*)o[1][4], (int32_t*)o[1][5], NL, TK, 1, factor, 0, prot,                  \
                               (unsigned*)dctr + 512, (int32_t*)dslots);                                                             \
        }
        /* reference bytes */
        for (int j = 0; j < 6; ++j) { CK(hipMemset(o[0][j], 0xA5, sz[j])); }
        stock(0); CK(hipStreamSynchronize(st));
        std::vector<uint64_t> ref(6);
        std::vector<uint8_t> hbuf(szl);
        for (int j = 0; j < 6; ++j) { CK(hipMemcpy(hbuf.data(), o[0][j], sz[j], hipMemcpyDeviceToHost)); ref[j] = fnv(hbuf.data(), sz[j]); }
        auto check = [&](auto&& launch, int j0, int j1) {
            for (int j = 0; j < 6; ++j) CK(hipMemset(o[1][j], 0xA5, sz[j]));
            launch(); launch(); CK(hipStreamSynchronize(st));
            std::string bad;
            for (int j = j0; j < j1; ++j) { CK(hipMemcpy(hbuf.data(), o[1][j], sz[j], hipMemcpyDeviceToHost)); if (fnv(hbuf.data(), sz[j]) != ref[j]) bad += " " + std::to_string(j); }
            return bad.empty() ? std::string("same") : "DIFFER(" + bad + ")";
        };
        double w_, c_;
        timeit([&]() { stock(0); }, &w_, &c_);
        std::printf("M %2d stock(form %d)            warm %6.2f cold %6.2f\n", M, g_form, w_, c_);
        timeit(gemm, &w_, &c_);
        std::printf("M %2d gemm 4x8 U8 NW16 alone    warm %6.2f cold %6.2f [logits %s]\n", M, w_, c_, check(gemm, 0, 1).c_str());
        {   /* the tail on the stock logits: write the logits first */
            auto t2 = [&]() { tail_(); };
            timeit(t2, &w_, &c_);
            for (int j = 1; j < 6; ++j) CK(hipMemset(o[1][j], 0xA5, sz[j]));
            tail_(); CK(hipStreamSynchronize(st));
            std::string kt;
            for (int j = 1; j < 6; ++j) { CK(hipMemcpy(hbuf.data(), o[1][j], sz[j], hipMemcpyDeviceToHost)); if (fnv(hbuf.data(), sz[j]) != ref[j]) kt += " " + std::to_string(j); }
            std::printf("M %2d tail (scored_scatter)     warm %6.2f cold %6.2f [%s]\n", M, w_, c_, kt.empty() ? "same" : ("DIFFER(" + kt + ")").c_str());
        }
#define RGPT(R, C, U, NW) do { auto f_ = RGP(R, C, U, NW); timeit(f_, &w_, &c_); \
            std::printf("M %2d rgp %dx%d U%-2d NW%-2d grid %3d   warm %6.2f cold %6.2f [%s]\n", M, R, C, U, (int)NW, \
                        ((NE + (NW) * (C) - 1) / ((NW) * (C))) * ((M + (R) - 1) / (R)), w_, c_, check(f_, 0, 6).c_str()); } while (0)

#define RGWT(R, C, U, NW) do { auto g_ = RGW(R, C, U, NW, false); timeit(g_, &w_, &c_); \
            std::printf("M %2d rgw gemm %dx%d U%d NW%d grid %3d   warm %6.2f cold %6.2f [logits %s]\n", M, R, C, U, (int)NW, \
                        ((NE + (NW) * 8 * (C) - 1) / ((NW) * 8 * (C))) * ((M + (R) - 1) / (R)), w_, c_, check(g_, 0, 1).c_str()); \
            auto f_ = RGW(R, C, U, NW, true); timeit(f_, &w_, &c_); \
            std::printf("M %2d rgw+sel  %dx%d U%d NW%d            warm %6.2f cold %6.2f [%s]\n", M, R, C, U, (int)NW, w_, c_, check(f_, 0, 6).c_str()); } while (0)
        if (std::getenv("RB_PORT")) {   /* lever RGK (round 39): libr4d's rgs_emit forms (the served code) -- form 21 vs 19 / 8, with and without the inverse */
            static void* dinv[2] = { nullptr, nullptr };
            if (!dinv[0]) { CK(hipMalloc(&dinv[0], MMAX * TK * 4 + 64)); CK(hipMalloc(&dinv[1], MMAX * TK * 4 + 64)); }
            const RadTensor iv[2] = { T(dinv[0], RAD_I32, { M * TK }), T(dinv[1], RAD_I32, { M * TK }) };
            auto portf = [&](int f, int set, bool withinv) { return [&, f, set, withinv]() { const int sv = g_form; g_form = f;
                const int rc = rgs_emit<uint16_t, kSqrtSoftplus>(st, x, w, ot[set][0], bias, ot[set][1], ot[set][2], ot[set][3], ot[set][4], ot[set][5],
                    withinv ? &iv[set] : nullptr, M, NE, K, NL, TK, 1, factor, 0, prot, (unsigned*)dctr);
                g_form = sv; if (rc < 0) { std::fprintf(stderr, "port rc %d\n", rc); std::exit(3); } }; };
            for (int wi = 0; wi < 2; ++wi) {
                /* reference: form 19 into set 0 (and inv 0), candidate into set 1 */
                for (int f : { 21, 8 }) {
                    for (int j = 0; j < 6; ++j) { CK(hipMemset(o[0][j], 0xA5, sz[j])); CK(hipMemset(o[1][j], 0xA5, sz[j])); }
                    CK(hipMemset(dinv[0], 0xA5, MMAX * TK * 4 + 64)); CK(hipMemset(dinv[1], 0xA5, MMAX * TK * 4 + 64));
                    portf(19, 0, wi)(); portf(f, 1, wi)(); portf(f, 1, wi)(); CK(hipStreamSynchronize(st));
                    std::string bad;
                    std::vector<uint8_t> h0(szl), h1(szl);
                    for (int j = 0; j < 6; ++j) {
                        CK(hipMemcpy(h0.data(), o[0][j], sz[j], hipMemcpyDeviceToHost)); CK(hipMemcpy(h1.data(), o[1][j], sz[j], hipMemcpyDeviceToHost));
                        if (std::memcmp(h0.data(), h1.data(), sz[j])) bad += " " + std::to_string(j);
                    }
                    if (wi) { CK(hipMemcpy(h0.data(), dinv[0], MMAX * TK * 4 + 64, hipMemcpyDeviceToHost)); CK(hipMemcpy(h1.data(), dinv[1], MMAX * TK * 4 + 64, hipMemcpyDeviceToHost));
                              if (std::memcmp(h0.data(), h1.data(), MMAX * TK * 4 + 64)) bad += " inv"; }
                    std::printf("PORTCHK M %2d | form %d vs form 19%s, launched twice: %s\n", M, f, wi ? " (with the inverse)" : "", bad.empty() ? "6 outputs + guard tails IDENTICAL" : ("DIFFER" + bad).c_str());
                }
            }
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2, b1, b2, c1, c2, d1, d2, e1_, e2_;
                timeit(portf(19, 1, false), &a1, &a2); timeit(portf(21, 1, false), &b1, &b2); timeit(portf(8, 1, false), &c1, &c2);
                timeit(portf(0, 1, false), &d1, &d2); timeit(portf(3, 1, false), &e1_, &e2_);
                std::printf("PORT M %2d rep %d | libr4d form 19 (RGP) %6.2f / %6.2f | form 21 (RGK) %6.2f / %6.2f | form 8 (ds41_f32dec 1 at 17..48) %6.2f / %6.2f"
                            " | stock (form 0) %6.2f / %6.2f | form 3 (1's rule at 9..16) %6.2f / %6.2f  (warm / cold us)\n",
                            M, rep, a1, a2, b1, b2, c1, c2, d1, d2, e1_, e2_);
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_RGM")) {   /* lever RGM (round 39): the WMMA router (rule B) vs the served form (--form 19) */
            struct Arm { std::string name; std::function<void()> f; bool fused; };
#define RGML(S_, RT_, U_, FU_, ET_) Arm{ std::string(FU_ == 4 ? "rgm+sel keys" : FU_ == 5 ? "rgm keys no sort" : FU_ == 3 ? "rgm+sel" : FU_ == 2 ? "rgm tm2 (no sort)" : FU_ == 1 ? "rgm tm1 (sync only)" : "rgm gemm") + " S" #S_ " RT" #RT_ " U" #U_ " ET" #ET_, \
                std::function<void()>([&]() { hipLaunchKernelGGL((rb::rgm_kernel<S_, RT_, U_, FU_, ET_>), \
                dim3((NE + 16 * (ET_) - 1) / (16 * (ET_)), (M + 16 * (RT_) - 1) / (16 * (RT_))), dim3((S_) * 32), 0, st, \
                (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], (long)NE, M, NE, K, (const float*)db, 1L, \
                (int32_t*)o[1][1], (long)TK, (float*)o[1][2], (long)TK, (int32_t*)o[1][3], (int32_t*)o[1][4], (int32_t*)o[1][5], NL, TK, 1, \
                factor, 0, prot, (unsigned*)dctr + 256, (int32_t*)dslots, (unsigned long long*)dkeys, (float*)dpv); }), FU_ == 3 || FU_ == 4 }
#define RGKL(R_, C_, U_, NW_, TM_) Arm{ std::string(TM_ == 5 ? "rgk keys no sort" : "rgk (exact)") + " " #R_ "x" #C_ " U" #U_ " NW" #NW_, \
                std::function<void()>([&]() { hipLaunchKernelGGL((rb::rgk_kernel<R_, C_, U_, NW_, TM_>), \
                dim3((NE + (NW_) * (C_) - 1) / ((NW_) * (C_)), (M + (R_) - 1) / (R_)), dim3((NW_) * 32), 0, st, \
                (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], (long)NE, M, NE, K, (const float*)db, 1L, \
                (int32_t*)o[1][1], (long)TK, (float*)o[1][2], (long)TK, (int32_t*)o[1][3], (int32_t*)o[1][4], (int32_t*)o[1][5], NL, TK, 1, \
                factor, 0, prot, (unsigned*)dctr + 128, (int32_t*)dslots, (unsigned long long*)dkeys, (float*)dpv); }), TM_ == 3 }
            std::vector<Arm> v = { RGML(8, 1, 8, 4, 1), RGML(8, 1, 8, 4, 2), RGKL(4, 4, 8, 8u, 3), RGKL(4, 4, 8, 8u, 5), RGKL(4, 4, 16, 8u, 3),
                                   RGKL(4, 8, 8, 16u, 3), RGKL(2, 4, 8, 8u, 3), RGML(16, 1, 4, 4, 2), RGML(8, 1, 8, 5, 2) };
            const char* only = std::getenv("RB_RGM_ONLY");
            /* reference: the served form's outputs (set 0); host copies */
            std::vector<float> lref((size_t)M * NE), lb((size_t)M * NE);
            std::vector<int32_t> iref((size_t)M * TK), ib((size_t)M * TK);
            std::vector<float> wref((size_t)M * TK), wb((size_t)M * TK);
            CK(hipMemcpy(lref.data(), o[0][0], lref.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(iref.data(), o[0][1], iref.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(wref.data(), o[0][2], wref.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < v.size(); ++i) {
                if (only && std::to_string(i) != only) continue;
                for (int j = 0; j < 6; ++j) CK(hipMemset(o[1][j], 0xA5, sz[j]));
                v[i].f(); CK(hipStreamSynchronize(st));
                std::vector<uint64_t> h1(6);
                for (int j = 0; j < 6; ++j) { CK(hipMemcpy(hbuf.data(), o[1][j], sz[j], hipMemcpyDeviceToHost)); h1[j] = fnv(hbuf.data(), sz[j]); }
                CK(hipMemcpy(lb.data(), o[1][0], lb.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(ib.data(), o[1][1], ib.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(wb.data(), o[1][2], wb.size() * 4, hipMemcpyDeviceToHost));
                /* repeat: the same bytes */
                for (int j = 0; j < 6; ++j) CK(hipMemset(o[1][j], 0xA5, sz[j]));
                v[i].f(); v[i].f(); CK(hipStreamSynchronize(st));
                int rep_bad = 0;
                for (int j = 0; j < (v[i].fused ? 6 : 1); ++j) { CK(hipMemcpy(hbuf.data(), o[1][j], sz[j], hipMemcpyDeviceToHost)); rep_bad += fnv(hbuf.data(), sz[j]) != h1[j]; }
                /* batch invariance: this M's logits rows = the first M rows of the M 64 run (g_rgm64 kept per arm) */
                static std::vector<std::vector<float>> l64(16);
                if (M == 64) l64[i] = lb;
                int bi_bad = -1;
                if (!l64[i].empty()) { bi_bad = 0; for (size_t q = 0; q < lb.size(); ++q) bi_bad += std::memcmp(&lb[q], &l64[i][q], 4) != 0; }
                /* vs the served form (rule B reading) */
                double mad = 0, mrel = 0, wmad = 0; int rows_ids = 0, lg_diff = 0;
                for (size_t q = 0; q < lb.size(); ++q) {
                    const double d = std::fabs((double)lb[q] - lref[q]); mad = std::max(mad, d);
                    if (std::fabs(lref[q]) > 1e-3) mrel = std::max(mrel, d / std::fabs(lref[q]));
                    lg_diff += std::memcmp(&lb[q], &lref[q], 4) != 0;
                }
                for (int r = 0; r < M; ++r) {
                    std::vector<int32_t> a(iref.begin() + r * TK, iref.begin() + (r + 1) * TK), b(ib.begin() + r * TK, ib.begin() + (r + 1) * TK);
                    std::vector<int32_t> as = a, bs = b; std::sort(as.begin(), as.end()); std::sort(bs.begin(), bs.end());
                    if (as != bs) { ++rows_ids; continue; }
                    for (int j = 0; j < TK; ++j) wmad = std::max(wmad, (double)std::fabs(wb[r * TK + j] - wref[r * TK + j]));
                }
                /* the tail's function: the served 49..64-row selection + sort launch on THIS arm's logits = the arm's outputs 1..5 */
                std::string tailk = "-";
                if (v[i].fused) {
                    for (int j = 1; j < 6; ++j) CK(hipMemset(o[0][j], 0xA5, sz[j]));
                    const int rc = router_scored_scatter_emit<kSqrtSoftplus>(st, ot[1][0], bias, ot[0][1], ot[0][2], &ot[0][3], &ot[0][4], &ot[0][5],
                                                                            nullptr, 0, nullptr, M, NE, NL, TK, 1, factor, 0, prot);
                    if (rc < 0) { std::fprintf(stderr, "tail rc %d\n", rc); std::exit(3); }
                    CK(hipStreamSynchronize(st));
                    tailk = "same";
                    for (int j = 1; j < 6; ++j) { CK(hipMemcpy(hbuf.data(), o[0][j], sz[j], hipMemcpyDeviceToHost)); if (fnv(hbuf.data(), sz[j]) != h1[j]) tailk = "DIFFER"; }
                    /* restore the reference set 0 */
                    stock(0); CK(hipStreamSynchronize(st));
                }
                std::printf("RGMCHK M %2d | %-22s repeat %s | rows vs M64 %s | vs served: logits differ %d / %d, max |d| %.3g, max rel %.3g, rows with another top-%d set %d / %d, max |d weight| (same set) %.3g | stock tail on its logits %s\n",
                            M, v[i].name.c_str(), rep_bad ? "DIFFER" : "same", bi_bad < 0 ? "n/a" : (bi_bad ? ("DIFFER " + std::to_string(bi_bad)).c_str() : "same"),
                            lg_diff, (int)lb.size(), mad, mrel, TK, rows_ids, M, wmad, tailk.c_str());
            }
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2;
                timeit([&]() { stock(0); }, &a1, &a2);
                std::printf("RGM M %2d rep %d | served form %d %6.2f / %6.2f\n", M, rep, g_form, a1, a2);
                for (size_t i = 0; i < v.size(); ++i) {
                    if (only && std::to_string(i) != only) continue;
                    double b1, b2;
                    timeit(v[i].f, &b1, &b2);
                    std::printf("RGM M %2d rep %d | %-22s %6.2f / %6.2f  (warm / cold us)\n", M, rep, v[i].name.c_str(), b1, b2);
                }
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_RGT")) {   /* lever RGT: the GEMM alone, A B x 2 vs the stock GEMM alone (round 19) */
#define RGTL(R, C, WR, WC, S, D) std::make_pair(std::string(#R "x" #C " " #WR "x" #WC " S" #S " D" #D), \
                std::function<void()>([&]() { hipLaunchKernelGGL((rb::rgt_gemm_kernel<R, C, WR, WC, S, D>), \
                dim3((NE + (C) * (WC) - 1) / ((C) * (WC)), (M + (R) * (WR) - 1) / ((R) * (WR))), dim3((WR) * (WC) * 32), 0, st, \
                (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], (long)NE, M, NE, K); }))
            std::vector<std::pair<std::string, std::function<void()>>> v = {
                RGTL(4, 8, 2, 2, 4, 1), RGTL(4, 8, 2, 2, 4, 2), RGTL(4, 8, 4, 2, 4, 1), RGTL(4, 8, 4, 2, 4, 2), RGTL(4, 8, 2, 2, 8, 1),
                RGTL(4, 8, 4, 2, 8, 1), RGTL(4, 4, 2, 4, 4, 1), RGTL(4, 4, 2, 4, 4, 2), RGTL(2, 8, 2, 2, 4, 2), RGTL(4, 8, 4, 1, 4, 1),
                RGTL(4, 4, 2, 2, 4, 2), RGTL(8, 8, 2, 2, 4, 1), RGTL(8, 4, 2, 2, 4, 1), RGTL(4, 8, 2, 4, 4, 1) };
            const char* only = std::getenv("RB_RGT_ONLY");
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2;
                timeit(gemm, &a1, &a2);
                std::printf("RGT M %2d rep %d | stock gemm 4x8U8NW16 %6.2f / %6.2f\n", M, rep, a1, a2);
                for (size_t i = 0; i < v.size(); ++i) {
                    if (only && std::to_string(i) != only) continue;
                    const std::string k = rep == 0 ? check(v[i].second, 0, 1) : std::string("-");
                    double b1, b2;
                    timeit(v[i].second, &b1, &b2);
                    std::printf("RGT M %2d rep %d | %-20s %6.2f / %6.2f [%s]\n", M, rep, v[i].first.c_str(), b1, b2, k.c_str());
                }
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_RGC")) {   /* lever RGC: the GEMM alone, A B x 2 vs the stock GEMM alone (round 18) */
#define RGCL(R, C, WR, WC, KC, XF, WF) std::make_pair(std::string(#R "x" #C " " #WR "x" #WC " KC" #KC " xf" #XF " wf" #WF), \
                std::function<void()>([&]() { hipLaunchKernelGGL((rb::rgc_gemm_kernel<R, C, WR, WC, KC, XF, WF>), \
                dim3((NE + 8 * (C) * (WC) - 1) / (8 * (C) * (WC)), (M + (R) * (WR) - 1) / ((R) * (WR))), dim3((WR) * (WC) * 32), 0, st, \
                (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, (float*)o[1][0], (long)NE, M, NE, K); }))
            std::vector<std::pair<std::string, std::function<void()>>> v = {
                RGCL(4, 2, 2, 2, 256, true, false), RGCL(4, 2, 2, 2, 256, false, false), RGCL(4, 4, 2, 1, 128, true, false),
                RGCL(2, 2, 4, 2, 256, true, false), RGCL(4, 2, 2, 2, 128, true, true) };
            const char* only = std::getenv("RB_RGC_ONLY");
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2;
                timeit(gemm, &a1, &a2);
                std::printf("RGC M %2d rep %d | stock gemm 4x8U8NW16 %6.2f / %6.2f\n", M, rep, a1, a2);
                for (size_t i = 0; i < v.size(); ++i) {
                    if (only && std::to_string(i) != only) continue;
                    const std::string k = rep == 0 ? check(v[i].second, 0, 1) : std::string("-");
                    double b1, b2;
                    timeit(v[i].second, &b1, &b2);
                    std::printf("RGC M %2d rep %d | %-28s %6.2f / %6.2f [%s]\n", M, rep, v[i].first.c_str(), b1, b2, k.c_str());
                }
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_RGL")) {   /* lever RGL: the GEMM alone, A B x 2 vs the stock GEMM alone */
            auto sg = gemm;
#define RGLL(R, C, WR, WC, KC, XF) [&]() { hipLaunchKernelGGL((rb::rgl_gemm_kernel<R, C, WR, WC, KC, XF>), dim3((NE + (C) * (WC) - 1) / ((C) * (WC)), \
                (M + (R) * (WR) - 1) / ((R) * (WR))), dim3((WR) * (WC) * 32), 0, st, (const uint16_t*)dx, (long)K, (const uint16_t*)dw, (long)K, \
                (float*)o[1][0], (long)NE, M, NE, K); }
            auto l1 = RGLL(4, 4, 2, 4, 512, false);
            auto l2 = RGLL(4, 4, 2, 4, 256, true);
            auto l3 = RGLL(4, 4, 1, 8, 256, true);
            auto l4 = RGLL(4, 2, 2, 4, 512, false);
            auto l5 = RGLL(2, 4, 2, 4, 512, false);
            auto l6 = RGLL(4, 4, 2, 2, 512, false);
            const std::string k1 = check(l1, 0, 1), k2 = check(l2, 0, 1), k3 = check(l3, 0, 1), k4 = check(l4, 0, 1), k5 = check(l5, 0, 1), k6 = check(l6, 0, 1);
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2, b1, b2, c1, c2, d1, d2, e1_, e2_, f1, f2, g1, g2;
                timeit(sg, &a1, &a2); timeit(l1, &b1, &b2); timeit(l2, &c1, &c2); timeit(l3, &d1, &d2); timeit(l4, &e1_, &e2_); timeit(l5, &f1, &f2); timeit(l6, &g1, &g2);
                std::printf("RGL M %2d rep %d | stock gemm 4x8U8NW16 %6.2f / %6.2f | 4x4 2x4 KC512 bf %6.2f / %6.2f [%s] | 4x4 2x4 KC256 f32x %6.2f / %6.2f [%s]"
                            " | 4x4 1x8 KC256 f32x %6.2f / %6.2f [%s] | 4x2 2x4 KC512 %6.2f / %6.2f [%s] | 2x4 2x4 KC512 %6.2f / %6.2f [%s] | 4x4 2x2 KC512 %6.2f / %6.2f [%s]\n",
                            M, rep, a1, a2, b1, b2, k1.c_str(), c1, c2, k2.c_str(), d1, d2, k3.c_str(), e1_, e2_, k4.c_str(), f1, f2, k5.c_str(), g1, g2, k6.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_AB")) {   /* A B C D, twice: the stock fused launch vs the exact candidates */
            auto pa = RGP(4, 4, 8, 8u);
            auto pb = RGW(4, 2, 4, 4u, true);
            auto pc = RGP(4, 4, 16, 8u);
            std::string ka = check(pa, 0, 6), kb = check(pb, 0, 6), kc = check(pc, 0, 6);
            /* the libr4d port (r4d_ds41_elem.hip forms 19 / 20 through rgs_emit, this unit's form stub) */
            auto port = [&](int f) { return [&, f]() { const int sv = g_form; g_form = f; const int rc = rgs_emit<uint16_t, kSqrtSoftplus>(st, x, w,
                ot[1][0], bias, ot[1][1], ot[1][2], ot[1][3], ot[1][4], ot[1][5], nullptr, M, NE, K, NL, TK, 1, factor, 0, prot, (unsigned*)dctr);
                g_form = sv; if (rc < 0) { std::fprintf(stderr, "port rc %d\n", rc); std::exit(3); } }; };
            auto p19 = port(19), p20 = port(20);
            const std::string k19 = check(p19, 0, 6), k20 = check(p20, 0, 6);
            double q1, q2, r1, r2;
            timeit(p19, &q1, &q2);
            timeit(p20, &r1, &r2);
            std::printf("PORT M %2d | libr4d form 19 (RGP 4x4 U8 NW8) %6.2f / %6.2f [%s] | form 20 (RGP 4x4 U16 NW8) %6.2f / %6.2f [%s]\n", M, q1, q2,
                        k19.c_str(), r1, r2, k20.c_str());
            for (int rep = 0; rep < 2; ++rep) {
                double a1, a2, b1, b2, c1, c2, d1, d2;
                timeit([&]() { stock(0); }, &a1, &a2);
                timeit(pa, &b1, &b2);
                timeit(pb, &c1, &c2);
                timeit(pc, &d1, &d2);
                std::printf("AB M %2d rep %d | stock form %d %6.2f / %6.2f | rgp 4x4 U8 NW8 %6.2f / %6.2f [%s] | rgw+sel 4x2 U4 NW4 %6.2f / %6.2f [%s]"
                            " | rgp 4x4 U16 NW8 %6.2f / %6.2f [%s]  (warm / cold us)\n", M, rep, g_form, a1, a2, b1, b2, ka.c_str(), c1, c2, kb.c_str(),
                            d1, d2, kc.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (std::getenv("RB_RGW_ONLY") == nullptr) {
        RGPT(4, 8, 8, 16u);
        RGPT(4, 4, 8, 16u);
        RGPT(4, 4, 8, 8u);
        RGPT(4, 2, 8, 16u);
        RGPT(4, 2, 8, 8u);
        RGPT(2, 4, 8, 16u);
        RGPT(4, 4, 16, 8u);
        RGPT(4, 4, 16, 4u);
        RGPT(2, 4, 16, 8u);
        RGPT(4, 2, 16, 8u);
        RGPT(2, 2, 16, 8u);
        RGPT(8, 2, 8, 8u);
        RGPT(8, 4, 8, 8u);
        RGPT(8, 4, 8, 4u);
        RGPT(2, 2, 32, 4u);
        }
        RGWT(4, 2, 2, 4u);
        RGWT(4, 2, 4, 4u);
        RGWT(8, 2, 2, 4u);
        RGWT(4, 4, 2, 4u);
        RGWT(8, 1, 2, 4u);
        RGWT(4, 1, 4, 4u);
        RGWT(8, 2, 2, 2u);
        RGWT(4, 2, 2, 8u);
        RGWT(2, 2, 4, 4u);
        RGWT(4, 2, 2, 2u);
        std::fflush(stdout);
    }
    return 0;
}
