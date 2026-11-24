/* r4d_ds41_psf.hip -- lever PSF W1 (DRAFTER track rounds 166-168; tp8 loop COORD 02:43, READY 02:59 design note): op
 * ds41_q_window = the DSpark stage's attention q segment as served on the q8_0 tile-interleaved weights (Q8IL) under lever WMK,
 *   gemm_nt_ggml_pair (q_a + kv over x) -> rmsnorm (q_a's N columns, gain g) -> gemm_nt_ggml (q_b over the norm's output)
 *   -> ds41_rope_rows (q_b's output in place; optional: absent cos_sin / positions end the window with q_b, the form lever DQR's
 *      stages take, whose rope is folded into the attention)
 * as ONE launch: G resident blocks x 256 threads; each phase loops its LIBRARY grid (block (x, y) = v % gx, v / gx for v =
 * blockIdx.x, + G, ...) with the library's own body (r4d_ds41_psf_body.inc, generated at build time from r4d_ds41_wmk.hip /
 * r4d_model_bf16.hip / r4d_ds41_elem.hip by r4d_ds41_psf_gen.py: only the block index and the LDS pointer come from here), an
 * agent-scope grid barrier only at the three true dependencies (pair -> norm -> q_b -> rope). Every output is the chain's byte for
 * byte (rule A): each GEMM phase is the part-order kernel the chain launches at that height (its plan below is gg_wk_run /
 * gg_wk3_run's under the library's own wmk_code), the norm is rmsnorm_kernel's row body (its bytes at every width), the rope loops
 * its rows as rope_rows_kernel does. A height whose plan is not one of this unit's instances, or a call outside lever WMK (switch
 * off, the bench pin, another type), runs the chain itself: the four library launches, the same bytes.
 * Measured (one card, xeon GPU1, kit/psf r166e: the served EPL lib, cold weight sets, the leader's AQL env): -4.8..-5.1 us a stage
 * at 5 / 10 / 20 / 40 / 48 rows (the chain 52.4-56.8 us card span) = ~-15 us a drafter pass at every height.
 * The grid barrier needs its G blocks resident together: G <= the occupancy query x the processors (and <= 64); a block that waits
 * longer than the bound (another queue holding the CUs) records an error and goes on -- the drafter's proposals only, never the
 * served text (verification keeps it); r4d_ds41_psf_errors() counts them. */
#define R4D_GG_BLOCKS_ONLY 1
#define R4D_GG_WM_SRC 1
#define R4D_GG_WM_PARTFOLD 1
#include "r4d_ds41_ggml.hip"
#include "r4d_ika.h"
#if __has_include("r4d_ika_x.h")
#include "r4d_ika_x.h"   /* the trees with lever CIK-X: r4d_ds41_elem.hip's copied kernels (mix_finish_kernel) enter with R4D_IKA_ENTRY_X() */
#endif
#include "r4d_ds41_wmk.h"
#include "r4d_ds41_qrt.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_ds41_psf.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "r4d_ds41_psf_body.inc"

extern "C" {
/* the launch code the chain's part-order call takes at the height, or 0 (r4d_ds41_ggml.hip: lever WMK's switch, band and table) */
int r4d_gg_wk_take_code(int ty, long long Ntot, long long K, long long M, int il);
int r4d_rad_gemm_nt_ggml_pair(const RadArgs*, RadStream);
int r4d_rad_gemm_nt_ggml_tiled(const RadArgs*, RadStream);
int r4d_rad_rmsnorm(const RadArgs*, RadStream);
int r4d_rad_ds41_rope_rows(const RadArgs*, RadStream);
int r4d_rad_rmsnorm_rope_roundtrip_kv_store(const RadArgs*, RadStream);
}

namespace {
std::atomic<long long> g_psf_win{ 0 }, g_psf_chain{ 0 }, g_psf_logged{ 0 }, g_psf_kvwin{ 0 }, g_psf_kvsep{ 0 };
__device__ unsigned long long g_psf_err;

/* A GEMM phase's arguments: GgWkArgs's fields at PRO 0 (the fold's fields are zero there; the window rebuilds the struct) */
struct PsfGL {
    const uint16_t* x[2]; const uint8_t* w[2]; void* y[2];
    long long x_ld[2], y_ld[2], w_ld, psb;
    int N[2], gy0, M, K, P, S, SW, SP, PPW, pfm, pfl, gx, gy;
};
__device__ __forceinline__ GgWkArgs psf_gg(const PsfGL& L) {
    GgWkArgs A{};
    A.x[0] = L.x[0]; A.x[1] = L.x[1]; A.x_ld[0] = L.x_ld[0]; A.x_ld[1] = L.x_ld[1];
    A.w[0] = L.w[0]; A.w[1] = L.w[1]; A.w_ld = L.w_ld; A.y[0] = L.y[0]; A.y[1] = L.y[1];
    A.y_ld[0] = L.y_ld[0]; A.y_ld[1] = L.y_ld[1]; A.N[0] = L.N[0]; A.N[1] = L.N[1]; A.gy0 = L.gy0;
    A.M = L.M; A.K = L.K; A.P = L.P; A.S = L.S; A.SW = L.SW; A.SP = L.SP; A.PPW = L.PPW; A.pfm = L.pfm; A.pfl = L.pfl;
    A.psb = L.psb;
    return A;
}
/* the library template's arguments as served on Q8IL (AB 384: Wq8Il, bf16 out, no fold, DP 1) */
template <int KP>
struct PhG1 { static __device__ __forceinline__ void run(const GgWkArgs& A, PsfVb vb, uint8_t* sm) { gg_wk_body<GG_Q8_0, KP, false, uint16_t, 0, 1, 384>(A, vb, sm); } };
template <int KP, int NM, int NT>
struct PhG2 { static __device__ __forceinline__ void run(const GgWkArgs& A, PsfVb vb, uint8_t* sm) { gg_wk3_body<GG_Q8_0, KP, NM, NT, uint16_t, 0, 1, 384>(A, vb, sm); } };

struct PsfNormL { const uint16_t* x; const float* g; uint16_t* y; float eps, wadd, mult; uint32_t n, x_ld, y_ld, M; };
struct PsfRopeL { uint16_t* x; const float* cs; const int32_t* pos; long xp, cp, cst, ps, M, tab_rows; int hd, half, off, pairs, gptj; float sign; unsigned gx, gy; };
/* lever PSF W1k (round 170): the window key's fold (rmsnorm_rope_roundtrip_kv_store over the pair's N2 columns, one head, bf16 cache) */
struct PsfKvL { const uint16_t* x; const float* w; uint16_t* y; const float* cs; const int32_t* pos; const int32_t* slot; uint16_t* kv;
                uint32_t x_ld, y_ld, n, bs, n_blocks; float eps; int cp, cst, tab, half, off; };
/* the q rope (ROPE) and the kv fold (KVV) share the slot: one or the other in a window */
union PsfQX { PsfRopeL rp; PsfKvL kv; };
struct PsfQArgs { PsfGL a, c; PsfNormL nb; PsfQX u; unsigned* bar; int G; };
static_assert(sizeof(PsfQArgs) <= 480, "ds41_q_window: the kernel arguments must fit the AQL slot with the hidden arguments");

/* the grid barrier (agent scope), bounded: a wait past 2^24 polls records an error and goes on (never a hang) */
__device__ __forceinline__ void psf_gsync(unsigned* bar, unsigned target) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        unsigned n = 0;
        while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(0);
            if (++n > (1u << 24)) { atomicAdd(&g_psf_err, 1ull); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/* ROPE false: the window ends with q_b (the stage's rope runs elsewhere: lever DQR folds it into the attention).
 * KVV > 0 (lever PSF W1k, round 170; not with ROPE): phase 2 also runs the window key's fold over the pair's kv_ rows -- the library's
 * norm_rope_rt_kernel body for a row it launches at KVV threads (r4d_act_threads), run by 256 (psf_norm_rope_rt_body: its sum formed
 * at KVV virtual threads), a row a block after the q norm's rows */
template <class PA, class PC, bool ROPE, uint32_t KVV = 0>
__global__ __launch_bounds__(256) void psf_qwin_kernel(PsfQArgs p) { R4D_IKA_ENTRY();
    static_assert(!(ROPE && KVV), "the q rope and the kv fold share the argument slot");
    extern __shared__ __attribute__((aligned(16))) uint8_t psf_smem[];
    const int G = p.G;
    {   /* phase 1: q_a + kv (the pair's library grid) */
        const GgWkArgs A = psf_gg(p.a);
        const int na = p.a.gx * p.a.gy;
        for (int v = (int)blockIdx.x; v < na; v += G) { PA::run(A, PsfVb{ v % p.a.gx, v / p.a.gx }, psf_smem); __syncthreads(); }
    }
    psf_gsync(p.bar, (unsigned)G);
    /* phase 2: rmsnorm of q_a's columns, a row a block (rmsnorm_kernel's row body at 256 threads: its bytes at every width); KVV: then
     * the kv fold's rows */
    const uint32_t n2 = KVV ? 2u * p.nb.M : p.nb.M;
    for (uint32_t r = blockIdx.x; r < n2; r += (uint32_t)G) {
        if (r < p.nb.M) {
            psfn::psf_rmsnorm_body<true, 256u, uint16_t>(r, p.nb.x, p.nb.g, p.nb.y, p.nb.n, p.nb.eps, p.nb.wadd, p.nb.mult, p.nb.x_ld,
                                                          p.nb.y_ld, p.nb.M);
        } else if constexpr (KVV > 0) {
            const PsfKvL& k = p.u.kv;
            r4d_ds41q::FzRope fr;
            fr.cs = k.cs; fr.cp = k.cp; fr.cst = k.cst; fr.pos = k.pos; fr.ps = 1; fr.tab_rows = k.tab;
            fr.hd = (int)k.n; fr.half = k.half; fr.off = k.off; fr.pairs = k.half; fr.gptj = 1; fr.sign = 1.0f;
            psfe::FzKv kv;
            kv.slot = k.slot; kv.kv = k.kv; kv.bs = k.bs; kv.n_blocks = k.n_blocks; kv.slotb = 0;
            psfe::psf_norm_rope_rt_body<true, 256u, KVV, true, false>(r - p.nb.M, (uint16_t*)psf_smem, k.x, k.x_ld, (const void*)k.w, k.y,
                                                                    k.y_ld, k.n, k.eps, 0.0f, 1.0f, p.nb.M, fr, 32, r4d_ds41q::kFp8,
                                                                    r4d_ds41q::kUe8m0, kv);
        }
        __syncthreads();
    }
    psf_gsync(p.bar, 2u * (unsigned)G);
    {   /* phase 3: q_b */
        const GgWkArgs C = psf_gg(p.c);
        const int nc = p.c.gx * p.c.gy;
        for (int v = (int)blockIdx.x; v < nc; v += G) { PC::run(C, PsfVb{ v % p.c.gx, v / p.c.gx }, psf_smem); __syncthreads(); }
    }
    if constexpr (ROPE) {
    psf_gsync(p.bar, 3u * (unsigned)G);
    {   /* phase 4: the rope over q_b's output, in place (rope_rows_kernel's body: rows looped over the grid's y) */
        const PsfRopeL& r = p.u.rp;
        const int nr = (int)(r.gx * r.gy);
        for (int v = (int)blockIdx.x; v < nr; v += G)
            psfn::psf_rope_rows_body(PsfVb{ v % (int)r.gx, v / (int)r.gx }, r.gy, r.x, r.xp, r.cs, r.cp, r.cst, r.pos, r.ps, r.M,
                                     r.tab_rows, r.hd, r.half, r.off, r.pairs, r.gptj, r.sign);
    }
    }
    /* self-reset: the block that leaves last zeroes both words for the next launch */
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned e = __hip_atomic_fetch_add(p.bar + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (e + 1u == (unsigned)G) {
            __hip_atomic_store(p.bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(p.bar + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* ---- host: a GEMM's plan at a height = what the chain launches there (gg_wk_run / gg_wk3_run, r4d_ds41_wmk.hip, under the code the
 * library's wmk_code gives the call: the pair's at N + N2, q_b's at Nb), restricted to this unit's instances; -1 = not one of them */
struct PsfG { const void* x[2]; long long x_ld[2]; const void* w[2]; long long w_ld; void* y[2]; long long y_ld[2]; long long N[2];
              int nm; long long M, K; };
struct PsfPlan { int g2, kp, nmt, nt; unsigned lds; PsfGL L; };
int psf_plan(const PsfG& h, PsfPlan* out) {
    const long long Ntot = h.nm == 2 ? h.N[0] + h.N[1] : h.N[0], K = h.K, M = h.M;
    if (K % (2 * kWmS) || M < 1 || M > 48) return -1;
    const int code = r4d_gg_wk_take_code(GG_Q8_0, Ntot, K, M, 1);
    if (!code) return -1;
    PsfGL L{};
    PsfPlan p{};
    const int P0 = gg_wk_parts(K);
    /* gg_wk_run's G2 branch (bit 21) and gg_wk3_run's arithmetic; a G2 decline falls to G1 there too */
    if ((code & 2097152) && M > 16 && M <= ((code & (33554432 | 67108864)) ? 64 : 48)) {
        const int P = P0;
        const int kp = (code & 16777216) || P < 2 ? 1 : P / 2;
        const bool rt2 = (code & 67108864) != 0;
        const int nmt = (int)((M + 15) / 16);
        bool take = !rt2 && nmt >= 2 && nmt <= 3 && kp <= 4;
        const unsigned xg = Wq<GG_Q6_K>::XG > 0 ? (unsigned)(kWmS / 16 * 16 * nmt * kp * 4) : 0u;
        const unsigned stage = (unsigned)(kp * 16 * nmt * kWmXP * 2) + xg;
        auto parts_lds = [&](int nt) { return (unsigned)((kp - 1) * (P / kp) * (8 / kp) * 32 * nmt * nt * 8 * 4); };
        int nt = (code & 4194304) || (nmt >= 3 && !(nmt == 3 && (code & 268435456))) ? 1 : 2;
        if (nt == 2 && std::max(stage, parts_lds(2)) > 65536u) nt = 1;
        const bool lpad = (code & (536870912 | 1073741824)) != 0;
        const unsigned lds = std::max(stage, parts_lds(nt));
        if (lds > 65536u) take = false;   /* gg_wk3_run declines: G1 below (as the library) */
        if (take) {
            if (lpad || (code & 8388608) || nt != 1) return -1;   /* the LDS pad / DP 2 / NT 2 forms: not instanced here */
            const int NS = 8 / kp;
            long long gy = 0;
            for (int i = 0; i < 2; ++i) {
                const int j = i < h.nm ? i : 0;
                L.x[i] = (const uint16_t*)h.x[j]; L.x_ld[i] = h.x_ld[j]; L.w[i] = (const uint8_t*)h.w[j]; L.y[i] = h.y[j];
                L.y_ld[i] = h.y_ld[j]; L.N[i] = (int)h.N[j];
                if (i < h.nm) { if (i == 1) L.gy0 = (int)gy; gy += (h.N[i] + 16 * nt * NS - 1) / (16 * nt * NS); }
            }
            if (h.nm == 1) L.gy0 = (int)gy;
            if (gy > 65535) return -1;
            L.w_ld = h.w_ld; L.M = (int)M; L.K = (int)K; L.P = P;
            L.S = (int)(K / kWmS); L.SW = L.S / kp; L.SP = L.S / P; L.PPW = P / kp; L.psb = h.w_ld / L.S;
            L.pfm = 1; L.pfl = 0; L.gx = 1; L.gy = (int)gy;
            p.g2 = 1; p.kp = kp; p.nmt = nmt; p.nt = nt; p.lds = lds; p.L = L;
            *out = p;
            return 0;
        }
    }
    /* gg_wk_run's G1 */
    const bool wl = (code & 262144) != 0;
    if (wl || (code & 8388608)) return -1;   /* WL staging / DP 2: not instanced here */
    const int cap = (code & 15) >= 8 && wl ? 8 : (code & 15) >= 4 ? 4 : (code & 15) >= 2 ? 2 : 1;
    const int P = (code & 16) ? 1 : P0;
    const long long target = ((code >> 8) & 255) ? ((code >> 8) & 255) : 32;
    const long long gx = (M + 15) / 16;
    const long long gxr = (code & 524288) ? 1 : gx;
    auto blocks = [&](int kp) {
        long long b = 0;
        for (int i = 0; i < h.nm; ++i) b += (h.N[i] + 256 / kp - 1) / (256 / kp);
        return b * gxr;
    };
    int kp = 1;
    if (code & 32) { while (kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2; }
    else { while (blocks(kp) < target && kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2; }
    if ((code & 65536) && blocks(1) > 64)
        while (kp * 2 <= cap && P % (kp * 2) == 0) kp *= 2;
    while (kp > 1 && gg_wk_lds<GG_Q6_K>(kp, P, wl) > 65536u) kp /= 2;
    long long gy = 0;
    for (int i = 0; i < 2; ++i) {
        const int j = i < h.nm ? i : 0;
        L.x[i] = (const uint16_t*)h.x[j]; L.x_ld[i] = h.x_ld[j]; L.w[i] = (const uint8_t*)h.w[j]; L.y[i] = h.y[j];
        L.y_ld[i] = h.y_ld[j]; L.N[i] = (int)h.N[j];
        if (i < h.nm) { if (i == 1) L.gy0 = (int)gy; gy += (h.N[i] + 256 / kp - 1) / (256 / kp); }
    }
    if (h.nm == 1) L.gy0 = (int)gy;
    if (gy > 65535 || gx > 65535) return -1;
    L.w_ld = h.w_ld; L.M = (int)M; L.K = (int)K; L.P = P;
    L.S = (int)(K / kWmS); L.SW = L.S / kp; L.SP = L.S / P; L.PPW = P / kp; L.psb = h.w_ld / L.S;
    L.pfl = (int)((2 * L.psb + 127) / 128 < 31 ? (2 * L.psb + 127) / 128 : 31);
    L.pfm = (code & 64) ? 1 : (code & 131072) ? 2 : 0;
    L.gx = (int)gx; L.gy = (int)gy;
    p.g2 = 0; p.kp = kp; p.nmt = (int)gx; p.nt = 2;
    p.lds = (code & 128) ? 65536u : gg_wk_lds<GG_Q8_0>(kp, P, wl);
    p.L = L;
    *out = p;
    return 0;
}

/* the instance: the grid barrier's two words (+ padding to a line), one set a resolved op from a per-device block; a call with no
 * instance (a bench, r4d_selftest) takes its device's spare set */
struct PsfInst { unsigned* bar; int dev; };
std::mutex g_psf_mu;
std::map<int, std::pair<unsigned*, int>> g_psf_blocks;   /* device -> (words, sets handed out) */
constexpr int kPsfSets = 256, kPsfStride = 16;
unsigned* psf_words(int dev, bool spare) {
    std::lock_guard<std::mutex> lk(g_psf_mu);
    auto& b = g_psf_blocks[dev];
    if (!b.first) {
        void* q = nullptr;
        if (hipMalloc(&q, (size_t)kPsfSets * kPsfStride * sizeof(unsigned)) != hipSuccess) return nullptr;
        if (hipMemset(q, 0, (size_t)kPsfSets * kPsfStride * sizeof(unsigned)) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(q);
            return nullptr;
        }
        b.first = (unsigned*)q;
        b.second = 1;   /* set 0: the spare */
    }
    if (spare) return b.first;
    if (b.second >= kPsfSets) return nullptr;
    return b.first + (size_t)(b.second++) * kPsfStride;
}

/* the occupancy bound of an instance (blocks of 256 threads at lds bytes, a processor x the processors, <= 64) */
template <class K>
int psf_cap(K k, unsigned lds) {
    int per = 0, dev = 0, mp = 0;
    (void)hipGetDevice(&dev);
    if (hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) mp = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 256, lds) != hipSuccess) per = 0;
    return std::min(per * mp, 64);
}

template <class PA, class PC, bool ROPE, uint32_t KVV = 0>
int psf_go(RadStream s, PsfQArgs& q, unsigned lds) {
    auto k = psf_qwin_kernel<PA, PC, ROPE, KVV>;
    if (KVV) lds = std::max(lds, q.u.kv.n * 2u);   /* the fold's row in LDS (norm_rope_rt_kernel's dynamic n bf16) */
    static std::mutex mu;
    static std::map<std::pair<int, unsigned>, int> caps;
    int dev = 0;
    (void)hipGetDevice(&dev);
    int cap;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = caps.find({ dev, lds });
        if (it == caps.end()) it = caps.emplace(std::make_pair(dev, lds), psf_cap(k, lds)).first;
        cap = it->second;
    }
    const int need = std::max(std::max(q.a.gx * q.a.gy, q.c.gx * q.c.gy), std::max((int)q.nb.M * (KVV ? 2 : 1), ROPE ? (int)(q.u.rp.gx * q.u.rp.gy) : 0));
    q.G = std::min(need, cap);
    if (q.G < 1) return R4D_WK_DECLINE;
    return R4D_EMIT(s, k, dim3((unsigned)q.G), dim3(256), lds, q);
}
/* this unit's instances: the plans lever WMK's mode 19 gives the DSpark q segment (r166a: G1 KP 4 + KP 1 at <= 16 rows, G2 NT 1 KP 4
 * + KP 1 at NM 2 / 3), with the neighbouring KP of each */
template <bool R>
int psf_dispatch_r(RadStream s, const PsfPlan& pa, const PsfPlan& pc, PsfQArgs& q) {
    const unsigned lds = std::max(pa.lds, pc.lds);
    if (!pa.g2 && !pc.g2) {
        if (pa.kp == 4 && pc.kp == 1) return psf_go<PhG1<4>, PhG1<1>, R>(s, q, lds);
        if (pa.kp == 4 && pc.kp == 2) return psf_go<PhG1<4>, PhG1<2>, R>(s, q, lds);
        if (pa.kp == 2 && pc.kp == 1) return psf_go<PhG1<2>, PhG1<1>, R>(s, q, lds);
        if (pa.kp == 1 && pc.kp == 1) return psf_go<PhG1<1>, PhG1<1>, R>(s, q, lds);
        return R4D_WK_DECLINE;
    }
    if (pa.g2 && pc.g2 && pa.nmt == pc.nmt && pa.nt == 1 && pc.nt == 1) {
        if (pa.nmt == 2 && pa.kp == 4 && pc.kp == 1) return psf_go<PhG2<4, 2, 1>, PhG2<1, 2, 1>, R>(s, q, lds);
        if (pa.nmt == 3 && pa.kp == 4 && pc.kp == 1) return psf_go<PhG2<4, 3, 1>, PhG2<1, 3, 1>, R>(s, q, lds);
        if (pa.nmt == 2 && pa.kp == 1 && pc.kp == 1) return psf_go<PhG2<1, 2, 1>, PhG2<1, 2, 1>, R>(s, q, lds);
        if (pa.nmt == 3 && pa.kp == 1 && pc.kp == 1) return psf_go<PhG2<1, 3, 1>, PhG2<1, 3, 1>, R>(s, q, lds);
    }
    return R4D_WK_DECLINE;
}
/* lever PSF W1k: the kv fold's instances = the served q plans (r166a) at the fold's library width there (r4d_act_threads(M, 512):
 * 1024 at <= 32 rows, 512 at 33..72) */
int psf_dispatch_kv(RadStream s, const PsfPlan& pa, const PsfPlan& pc, PsfQArgs& q, int vthr) {
    const unsigned lds = std::max(pa.lds, pc.lds);
    if (!pa.g2 && !pc.g2 && pa.kp == 4 && pc.kp == 1 && vthr == 1024) return psf_go<PhG1<4>, PhG1<1>, false, 1024>(s, q, lds);
    if (pa.g2 && pc.g2 && pa.nmt == pc.nmt && pa.nt == 1 && pc.nt == 1 && pa.kp == 4 && pc.kp == 1) {
        if (pa.nmt == 2 && vthr == 1024) return psf_go<PhG2<4, 2, 1>, PhG2<1, 2, 1>, false, 1024>(s, q, lds);
        if (pa.nmt == 3 && vthr == 512) return psf_go<PhG2<4, 3, 1>, PhG2<1, 3, 1>, false, 512>(s, q, lds);
    }
    return R4D_WK_DECLINE;
}
int psf_dispatch(RadStream s, const PsfPlan& pa, const PsfPlan& pc, PsfQArgs& q, bool rope) {
    return rope ? psf_dispatch_r<true>(s, pa, pc, q) : psf_dispatch_r<false>(s, pa, pc, q);
}

/* ---- the chain itself (the four library launches, the operands wired as r4d_fuse_ds41_q_window names them) */
RadParam pint(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof p); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pstr(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof p); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
RadParam pf64(const char* k, double v) { RadParam p; std::memset(&p, 0, sizeof p); p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
int psf_chain(const RadArgs* a, RadStream s, long long M) {
    const char* ty = r4d_gets(a, "type");
    const char* dt = r4d_gets(a, "dtype");
    const long long N = r4d_geti_or(a, "N", 0), N2 = r4d_geti_or(a, "N2", 0), K = r4d_geti_or(a, "K", 0), Nb = r4d_geti_or(a, "Nb", 0);
    RadTensor none;
    std::memset(&none, 0, sizeof none);
    auto sub = [&](const RadTensor* t, int n, const RadParam* p, int np) {
        RadArgs b = *a;
        b.t = t; b.n_t = n; b.p = p; b.n_p = np; b.scratch = nullptr; b.scratch_bytes = 0; b.instance = nullptr;
        return b;
    };
    const RadTensor t0[] = { a->t[0], a->t[1], none, a->t[2], a->t[7], a->t[8] };
    const RadParam p0[] = { pint("M", M), pint("N", N), pint("N2", N2), pint("K", K), pstr("type", ty), pstr("dtype", dt) };
    RadArgs b0 = sub(t0, 6, p0, 6);
    int rc = r4d_rad_gemm_nt_ggml_pair(&b0, s);
    if (rc != RAD_OK) return rc;
    std::vector<RadParam> p1 = { pint("M", M), pint("n", N), pf64("eps", r4d_getf(a, "eps", 1e-6)), pstr("dtype", dt) };
    if (rad_param_find(a->p, a->n_p, "wadd")) p1.push_back(pf64("wadd", r4d_getf(a, "wadd", 0.0)));
    if (rad_param_find(a->p, a->n_p, "mult")) p1.push_back(pf64("mult", r4d_getf(a, "mult", 1.0)));
    const RadTensor t1[] = { a->t[7], a->t[3], a->t[9] };
    RadArgs b1 = sub(t1, 3, p1.data(), (int)p1.size());
    if ((rc = r4d_rad_rmsnorm(&b1, s)) != RAD_OK) return rc;
    const RadTensor t2[] = { a->t[9], a->t[4], a->t[10] };
    const RadParam p2[] = { pint("M", M), pint("N", Nb), pint("K", N), pstr("type", ty), pstr("dtype", dt) };
    RadArgs b2 = sub(t2, 3, p2, 5);
    if ((rc = r4d_rad_gemm_nt_ggml_tiled(&b2, s)) != RAD_OK) return rc;
    if (!a->t[5].data) return RAD_OK;   /* no rope operands: the chain ends with q_b */
    const RadTensor t3[] = { a->t[10], a->t[5], a->t[6] };
    const RadParam p3[] = { pint("M", M), pint("n_head", r4d_geti_or(a, "n_head", 0)), pint("head_dim", r4d_geti_or(a, "head_dim", 0)),
                            pint("rot", r4d_geti_or(a, "rot", 0)), pint("off", r4d_geti_or(a, "off", -1)), pstr("mode", r4d_gets(a, "mode")),
                            pint("inverse", r4d_geti_or(a, "inverse", -1)), pstr("dtype", dt) };
    RadArgs b3 = sub(t3, 3, p3, 8);
    return r4d_rad_ds41_rope_rows(&b3, s);
}
/* lever PSF W1k: the window key's fold as the library's own launch (operands [8] y2 = kv_, [11] kv gain, [12] kvn, [15] / [16] its rope
 * table / positions, [13] slot mapping, [14] the cache; params kv_eps, kv_rot, kv_off, block_size, kv_dtype) */
int psf_kv_chain(const RadArgs* a, RadStream s, long long M) {
    const long long N2 = r4d_geti_or(a, "N2", 0);
    RadArgs b = *a;
    const RadTensor t[] = { a->t[8], a->t[11], a->t[12], a->t[15], a->t[16], a->t[13], a->t[14] };
    const RadParam p[] = { pint("M", M), pint("n", N2), pf64("eps", r4d_getf(a, "kv_eps", 1e-6)), pint("n_head", 1), pint("head_dim", N2),
                           pint("rot", r4d_geti_or(a, "kv_rot", 0)), pint("off", r4d_geti_or(a, "kv_off", -1)), pstr("mode", "gptj"),
                           pint("inverse", 0), pint("block", 32), pstr("format", "fp8_e4m3"), pstr("scale", "ue8m0"),
                           pstr("dtype", r4d_gets(a, "dtype")), pint("block_size", r4d_geti_or(a, "block_size", 0)),
                           pstr("kv_dtype", r4d_gets(a, "kv_dtype")) };
    b.t = t; b.n_t = 7; b.p = p; b.n_p = 15; b.scratch = nullptr; b.scratch_bytes = 0; b.instance = nullptr;
    return r4d_rad_rmsnorm_rope_roundtrip_kv_store(&b, s);
}
long long psf_ld(const RadTensor* t, long long M, long long n) { return M > 1 ? (long long)t->stride[0] : n; }
bool psf_al16(const void* p, long long ld) { return ((uintptr_t)p & 15u) == 0 && (ld & 7) == 0; }
}  // namespace

extern "C" long long r4d_ds41_psf_windows(void) { return g_psf_win.load(std::memory_order_relaxed); }
extern "C" long long r4d_ds41_psf_chains(void) { return g_psf_chain.load(std::memory_order_relaxed); }
extern "C" long long r4d_ds41_psf_kv_windows(void) { return g_psf_kvwin.load(std::memory_order_relaxed); }
extern "C" long long r4d_ds41_psf_kv_separate(void) { return g_psf_kvsep.load(std::memory_order_relaxed); }
extern "C" long long r4d_ds41_psf_errors(void) {
    unsigned long long v = 0;
    (void)hipMemcpyFromSymbol(&v, HIP_SYMBOL(g_psf_err), sizeof v);
    return (long long)v;
}

extern "C" int r4d_rad_ds41_q_window_init(const RadParam*, int, int, int, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    unsigned* w = psf_words(dev, false);
    if (!w) return RAD_E_NOMEM;
    *out = new PsfInst{ w, dev };
    return RAD_OK;
}
extern "C" void r4d_rad_ds41_q_window_fini(void* inst) { delete (PsfInst*)inst; }

/* Operands: [0] x  [1] w (q_a)  [2] w2 (kv)  [3] g (q_a's norm gain, f32)  [4] wb (q_b)  [5] cs  [6] pos (both optional)
 *           [7] y (q_a's output)  [8] y2 (kv's)  [9] h (the norm's)  [10] q (q_b's, roped in place)
 *           lever PSF W1k (round 170), all optional, together: [11] kv_w (the window key's norm gain)  [12] kv_y (the fold's output)
 *           [13] slot_mapping  [14] kv_cache [n_blocks, 1, block_size, N2]  [15] kv_cos_sin  [16] kv_positions -- the fold
 *           rmsnorm_rope_roundtrip_kv_store (y2 -> kv_y + the cache rows; kv_eps, kv_rot, kv_off, block_size, kv_dtype) after the chain */
extern "C" int r4d_rad_ds41_q_window(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 11; ++i)
        if (!a->t[i].data && i != 5 && i != 6) return R4D_NO(RAD_E_INVAL);
    /* lever PSF W1k: the window key's fold where its operands are given (all six or none) */
    const bool kvf = a->n_t >= 17 && a->t[11].data != nullptr;
    if (kvf)
        for (int i = 12; i < 17; ++i)
            if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    /* cos_sin + positions present: the q rope is the fourth phase; both absent: the window ends with q_b */
    const bool rope = a->t[5].data != nullptr;
    if (rope != (a->t[6].data != nullptr)) return R4D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &w = a->t[1], &w2 = a->t[2], &g = a->t[3], &wb = a->t[4], &cs = a->t[5], &pos = a->t[6];
    const RadTensor &y = a->t[7], &y2 = a->t[8], &h = a->t[9], &q = a->t[10];
    const long long N = r4d_geti_or(a, "N", 0), N2 = r4d_geti_or(a, "N2", 0), K = r4d_geti_or(a, "K", 0), Nb = r4d_geti_or(a, "Nb", 0);
    if (x.rank != 2 || x.dtype != RAD_BF16 || x.shape[1] != K || N <= 0 || N2 <= 0 || Nb <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long M = x.shape[0];
    const char* ty = r4d_gets(a, "type");
    const char* mode = r4d_gets(a, "mode");
    /* the window's case: Q8IL weights in their stored form, an f32 gain, the q rope (gptj, forward), the rows lever WMK serves */
    const bool q8il = ty && !std::strcmp(ty, "q8_0_il16b");
    const long long nh = r4d_geti_or(a, "n_head", 0), hd = r4d_geti_or(a, "head_dim", 0), rot = r4d_geti_or(a, "rot", 0);
    const long long off = r4d_geti_or(a, "off", -1), inv = r4d_geti_or(a, "inverse", -1);
    const long long x_ld = psf_ld(&x, M, K), y_ld = psf_ld(&y, M, N), y2_ld = psf_ld(&y2, M, N2), h_ld = psf_ld(&h, M, N),
                    q_ld = psf_ld(&q, M, Nb);
    const bool rope_ok = !rope || (mode && !std::strcmp(mode, "gptj") && inv == 0 && nh * hd == Nb && rot >= 2 && !(rot & 1) &&
                                   off >= 0 && off + rot <= hd && cs.dtype == RAD_F32 && cs.rank == 2 && cs.shape[1] == rot &&
                                   pos.dtype == RAD_I32 && rad_tensor_numel(&pos) >= M);
    bool win = q8il && g.dtype == RAD_F32 && rope_ok && w.data != w2.data &&
               psf_al16(x.data, x_ld) && psf_al16(h.data, h_ld) && x_ld <= 0x7fffffff &&
               /* the stored Q8IL rows (the layout hook's form: u8 [rows, K / 32 x 34]); a float logical form (rad-kbench's operands) runs the chain */
               w.dtype == RAD_U8 && w2.dtype == RAD_U8 && wb.dtype == RAD_U8 && w.rank == 2 && w2.rank == 2 && wb.rank == 2 &&
               w.shape[0] >= N && w2.shape[0] >= N2 && wb.shape[0] >= Nb && w.shape[1] == K / 32 * 34 && w2.shape[1] == K / 32 * 34 &&
               wb.shape[1] == N / 32 * 34;
    PsfPlan pa{}, pc{};
    if (win) {
        /* the stored Q8IL rows: K / 32 blocks of 34 bytes a row (gg_weight2's w_ld for the type) */
        const long long wl = K / 32 * 34, wbl = N / 32 * 34;
        const PsfG ga{ { x.data, x.data }, { x_ld, x_ld }, { w.data, w2.data }, wl, { y.data, y2.data }, { y_ld, y2_ld }, { N, N2 }, 2, M, K };
        const PsfG gc{ { h.data, h.data }, { h_ld, h_ld }, { wb.data, wb.data }, wbl, { q.data, q.data }, { q_ld, q_ld }, { Nb, Nb }, 1, M, N };
        win = psf_plan(ga, &pa) == 0 && psf_plan(gc, &pc) == 0;
    }
    /* the fold in the window: bf16 cache, f32 gain, one head of N2 (rot / off even), contiguous slots / positions, no q rope (the
     * two share the argument slot), a width the fold's instances have (r4d_act_threads(M, N2) 1024 / 512) */
    int kvthr = 0;
    if (win && kvf && !rope) {
        const RadTensor &kw = a->t[11], &ky = a->t[12], &sl = a->t[13], &kc = a->t[14], &kcs = a->t[15], &kpos = a->t[16];
        const long long krot = r4d_geti_or(a, "kv_rot", 0), koff = r4d_geti_or(a, "kv_off", -1), kbs = r4d_geti_or(a, "block_size", 0);
        const char* kd = r4d_gets(a, "kv_dtype");
        const long long ky_ld = psf_ld(&ky, M, N2);
        const bool ok = kd && !std::strcmp(kd, "bf16") && kw.dtype == RAD_F32 && rad_tensor_numel(&kw) >= N2 && ky.dtype == RAD_BF16 &&
                        ky.rank == 2 && ky.shape[0] == M && ky.shape[1] == N2 && (M == 1 || ky.stride[1] == 1) && sl.dtype == RAD_I32 &&
                        rad_tensor_numel(&sl) == M && (sl.rank != 1 || M == 1 || sl.stride[0] == 1) && kc.dtype == RAD_BF16 && kc.rank == 4 &&
                        kc.shape[1] == 1 && kc.shape[2] == kbs && kc.shape[3] == N2 && kc.shape[0] >= 1 && kbs >= 1 &&
                        kcs.dtype == RAD_F32 && kcs.rank == 2 && kcs.shape[1] == krot && kpos.dtype == RAD_I32 && kpos.rank == 1 &&
                        kpos.shape[0] == M && (M == 1 || kpos.stride[0] == 1) && krot >= 2 && !(krot & 1) && koff >= 0 && !(koff & 1) &&
                        koff + krot <= N2 && N2 % 32 == 0 && N2 <= 2048 && y2_ld <= 0x7fffffff && ky_ld <= 0x7fffffff &&
                        kc.shape[0] <= 0xffffffffLL && kcs.shape[0] <= 0x7fffffff && kcs.stride[0] <= 0x7fffffff;
        if (ok) kvthr = r4d_act_threads((int)M, (int)N2);
    }
    if (win) {
        PsfQArgs qa{};
        qa.a = pa.L; qa.c = pc.L;
        qa.nb = PsfNormL{ (const uint16_t*)y.data, (const float*)g.data, (uint16_t*)h.data, (float)r4d_getf(a, "eps", 1e-6),
                          (float)r4d_getf(a, "wadd", 0.0), (float)r4d_getf(a, "mult", 1.0), (uint32_t)N, (uint32_t)y_ld,
                          (uint32_t)h_ld, (uint32_t)M };
        PsfRopeL r{};
        if (rope) {
        r.x = (uint16_t*)q.data; r.xp = q_ld; r.cs = (const float*)cs.data; r.cp = (long)cs.stride[0]; r.cst = (long)cs.stride[1];
        r.pos = (const int32_t*)pos.data; r.ps = 1; r.M = M; r.tab_rows = (long)cs.shape[0];
        r.hd = (int)hd; r.half = (int)(rot / 2); r.off = (int)off; r.pairs = (int)(nh * (rot / 2)); r.gptj = 1; r.sign = 1.0f;
        r.gx = (unsigned)((r.pairs + 255) / 256);
        r.gy = r4d_cliff_rows((uint32_t)std::min<long long>(M, 65535), r.gx, 8);
        }
        if (kvthr) {
            const RadTensor &kw = a->t[11], &ky = a->t[12], &sl = a->t[13], &kc = a->t[14], &kcs = a->t[15], &kpos = a->t[16];
            PsfKvL& k = qa.u.kv;
            k.x = (const uint16_t*)y2.data; k.w = (const float*)kw.data; k.y = (uint16_t*)ky.data; k.cs = (const float*)kcs.data;
            k.pos = (const int32_t*)kpos.data; k.slot = (const int32_t*)sl.data; k.kv = (uint16_t*)kc.data; k.x_ld = (uint32_t)y2_ld;
            k.y_ld = (uint32_t)(M > 1 ? ky.stride[0] : N2); k.n = (uint32_t)N2; k.bs = (uint32_t)r4d_geti_or(a, "block_size", 0);
            k.n_blocks = (uint32_t)kc.shape[0]; k.eps = (float)r4d_getf(a, "kv_eps", 1e-6); k.cp = (int)kcs.stride[0];
            k.cst = (int)kcs.stride[1]; k.tab = (int)kcs.shape[0]; k.half = (int)(r4d_geti_or(a, "kv_rot", 0) / 2);
            k.off = (int)r4d_geti_or(a, "kv_off", -1);
        } else {
            qa.u.rp = r;
        }
        int dev = 0;
        (void)hipGetDevice(&dev);
        const PsfInst* in = (const PsfInst*)a->instance;
        qa.bar = in && in->dev == dev ? in->bar : psf_words(dev, true);
        if (qa.bar) {
            int rc = kvthr ? psf_dispatch_kv(s, pa, pc, qa, kvthr) : R4D_WK_DECLINE;
            const bool kvin = rc != R4D_WK_DECLINE;
            if (!kvin) {
                if (kvthr) qa.u.rp = r;   /* the fold is not this instance's: the window alone, the fold's own launch after it */
                rc = psf_dispatch(s, pa, pc, qa, rope);
            }
            if (rc != R4D_WK_DECLINE) {
                if (rc == RAD_OK) g_psf_win.fetch_add(1, std::memory_order_relaxed);
                if (rc == RAD_OK && kvin) g_psf_kvwin.fetch_add(1, std::memory_order_relaxed);
                if (rc == RAD_OK && kvf && !kvin) {
                    g_psf_kvsep.fetch_add(1, std::memory_order_relaxed);
                    rc = psf_kv_chain(a, s, M);
                }
                return rc;
            }
        }
    }
    g_psf_chain.fetch_add(1, std::memory_order_relaxed);
    if (q8il && g_psf_logged.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "radiance: libr4d: lever PSF W1: ds41_q_window at %lld rows runs its chain (no window instance for the "
                             "plans: pair %s KP %d NM %d / q_b %s KP %d NM %d; codes %d / %d)\n", M, pa.g2 ? "G2" : "G1", pa.kp, pa.nmt,
                     pc.g2 ? "G2" : "G1", pc.kp, pc.nmt, r4d_gg_wk_take_code(GG_Q8_0, N + N2, K, M, 1),
                     r4d_gg_wk_take_code(GG_Q8_0, Nb, N, M, 1));
    const int rc = psf_chain(a, s, M);
    if (rc != RAD_OK || !kvf) return rc;
    g_psf_kvsep.fetch_add(1, std::memory_order_relaxed);
    return psf_kv_chain(a, s, M);
}

/* ======================================================================================================================== lever PSF W1o
 * (DRAFTER track round 170; tp8 loop COORD 02:43 item (3), W1's second part; one-card oracle r167 = kit/psf psfo): op ds41_o_window =
 * the DSpark stage's attention O SEGMENT as served under dspark_mhr's DOF + DML with lever 1U-GQ's output pair,
 *   rope_rows_roundtrip (o in place; the rope_rt8 form)  ->  gemm_nt_ggml_pair (o's two column halves -> oa's two halves)
 *   mhc_mix (h -> pre, post, comb: the stock split, then the finish)                     ->  gemm_nt_ggml (oa -> out)
 * as ONE launch: G resident blocks x 256 threads, three phases between two agent-scope grid barriers (the true dependencies):
 *   phase 1  the split's first s1 blocks, then rope_rt8's        (the split reads h only; the rope o)
 *   phase 2  the o_a pair's blocks, then the split's rest         (o_a reads the roped o)
 *   phase 3  o_b's blocks, then the finish's (a wave a row)       (o_b reads oa, the finish every split partial)
 * s1 = the split blocks phase 2's spare blocks cannot take (the oracle's 'spread' form). Each phase runs the LIBRARY body over its
 * library grid (r4d_ds41_psf_body.inc, generated from the library's own sources), the GEMM plans = the chain's (psf_plan above), the
 * split's partition = mix_emit's at the height, so every output is the chain's byte for byte (rule A). The window takes the heights its
 * oracle measured a gain at: <= 24 rows with the stock split body (R 1 at <= 8, R 4 above), 25..32 with lever MXS's LDS split body at
 * R 8 (the same partials by mix_split_lds_kernel's note); 33 rows and up run the chain (r167e / f: no window form wins there yet).
 * Measured (xeon GPU1, r167e / f, the served EPL lib, cold weights, the leader's AQL env, card span a stage): 61.24 -> 55.56 / 64.52 ->
 * 57.36 / 66.84 -> 61.20 / 67.12 -> 61.52 us at 5 / 10 / 20 / 24 rows; 69.08 -> 65.76 / 69.80 -> 65.76 at 28 / 32. */
extern "C" {
int r4d_ds41_rope8_take(void);
int r4d_ds41_mix_form(long rows, int hc, int h_al16);
int r4d_rad_rope_rows_roundtrip(const RadArgs*, RadStream);
int r4d_rad_mhc_mix(const RadArgs*, RadStream);
}
namespace {
std::atomic<long long> g_psfo_win{ 0 }, g_psfo_chain{ 0 }, g_psfo_logged{ 0 };
/* the kernel arguments, compact (the kernarg holds 480 B): GgWkArgs / FzRope / MixOut rebuilt in the kernel with the same values */
struct PsfOG2 { const uint16_t* x[2]; const uint8_t* w[2]; void* y[2]; int x_ld, y_ld, w_ld, psb, N0, N1, gy0, M, K, P, S, SW, SP, PPW, pfm, pfl, gx, gy; };
struct PsfOG1 { const uint16_t* x; const uint8_t* w; void* y; int x_ld, y_ld, w_ld, psb, N, gy0, M, K, P, S, SW, SP, PPW, pfm, pfl, gx, gy; };
struct PsfORope { uint16_t* x; const float* cs; const int32_t* pos; int xp, n, rows, cp, cst, ps, tab, hd, half, off, pairs, gptj, fmt, sc, rgx, rgy; float sign; };
struct PsfOSplit { const uint16_t* h; const float* fn; float* part; int hp, fp, width, chunks, sgy, rows; };
struct PsfOMix { const float* scale; const float* base; float* pre; float* post; float* comb; int sst, bst, prp, prs, pop, pos, cp, cs, iters; float eps, heps; };
struct PsfOArgs { PsfOG2 a; PsfOG1 b; PsfORope r; PsfOSplit s; PsfOMix m; unsigned* bar; int G, s1; };
static_assert(sizeof(PsfOArgs) <= 480, "ds41_o_window: the kernel arguments must fit the AQL slot with the hidden arguments");

__device__ __forceinline__ GgWkArgs psfo_g2(const PsfOG2& L) {
    GgWkArgs A{};
    A.x[0] = L.x[0]; A.x[1] = L.x[1]; A.x_ld[0] = L.x_ld; A.x_ld[1] = L.x_ld;
    A.w[0] = L.w[0]; A.w[1] = L.w[1]; A.w_ld = L.w_ld; A.y[0] = L.y[0]; A.y[1] = L.y[1];
    A.y_ld[0] = L.y_ld; A.y_ld[1] = L.y_ld; A.N[0] = L.N0; A.N[1] = L.N1; A.gy0 = L.gy0;
    A.M = L.M; A.K = L.K; A.P = L.P; A.S = L.S; A.SW = L.SW; A.SP = L.SP; A.PPW = L.PPW; A.pfm = L.pfm; A.pfl = L.pfl;
    A.psb = L.psb;
    return A;
}
__device__ __forceinline__ GgWkArgs psfo_g1(const PsfOG1& L) {   /* psf_plan's nm 1 form: the second slot repeats the first */
    GgWkArgs A{};
    A.x[0] = L.x; A.x[1] = L.x; A.x_ld[0] = L.x_ld; A.x_ld[1] = L.x_ld;
    A.w[0] = L.w; A.w[1] = L.w; A.w_ld = L.w_ld; A.y[0] = L.y; A.y[1] = L.y;
    A.y_ld[0] = L.y_ld; A.y_ld[1] = L.y_ld; A.N[0] = L.N; A.N[1] = L.N; A.gy0 = L.gy0;
    A.M = L.M; A.K = L.K; A.P = L.P; A.S = L.S; A.SW = L.SW; A.SP = L.SP; A.PPW = L.PPW; A.pfm = L.pfm; A.pfl = L.pfl;
    A.psb = L.psb;
    return A;
}

/* MR / MTS: the split's rows a group and column steps a load batch (mix_emit's partition at the height); ML: lever MXS's LDS body */
template <class PA, class PB, int MR, int MTS, bool ML>
__global__ __launch_bounds__(256) void psf_owin_kernel(PsfOArgs p) { R4D_IKA_ENTRY();
    extern __shared__ __attribute__((aligned(16))) uint8_t psf_smem[];
    const int G = p.G;
    const PsfOSplit& sp = p.s;
    const int ns = sp.chunks * sp.sgy, nr = p.r.rgx * p.r.rgy, s1 = p.s1, nf = (sp.rows + 7) / 8;
    auto split_v = [&](int w) {
        const PsfVb vb{ w % sp.chunks, w / sp.chunks };
        if constexpr (ML) {
            psfe::psf_mix_split_lds_body<4, MR, 8, MTS>(vb, (unsigned)sp.sgy, psf_smem, sp.h, (long)sp.hp, sp.fn, (long)sp.fp, sp.part,
                                                        sp.width, sp.chunks, (long)sp.rows);
            __syncthreads();   /* its staging rows are read until its last step: the next body's LDS writes wait */
        } else {
            psfe::psf_mix_split_body<4, MR, 8, MTS>(vb, (unsigned)sp.sgy, sp.h, (long)sp.hp, sp.fn, (long)sp.fp, sp.part, sp.width,
                                                    sp.chunks, (long)sp.rows);
        }
    };
    {   /* phase 1: the split's first s1 blocks, then rope_rt8's (o in place) */
        const PsfORope& q = p.r;
        r4d_ds41q::FzRope fr;
        fr.cs = q.cs; fr.cp = q.cp; fr.cst = q.cst; fr.pos = q.pos; fr.ps = q.ps; fr.tab_rows = q.tab;
        fr.hd = q.hd; fr.half = q.half; fr.off = q.off; fr.pairs = q.pairs; fr.gptj = q.gptj; fr.sign = q.sign;
        for (int v = (int)blockIdx.x; v < s1 + nr; v += G) {
            if (v < s1) split_v(v);
            else {
                const int w = v - s1;
                psfe::psf_rope_rt8_body(PsfVb{ w % q.rgx, w / q.rgx }, (unsigned)q.rgy, q.x, (long)q.xp, q.n, (long)q.rows, fr, q.fmt, q.sc);
            }
        }
    }
    psf_gsync(p.bar, (unsigned)G);
    {   /* phase 2: the o_a pair, then the split's rest */
        const GgWkArgs A = psfo_g2(p.a);
        const int na = p.a.gx * p.a.gy;
        for (int v = (int)blockIdx.x; v < na + (ns - s1); v += G) {
            if (v < na) { PA::run(A, PsfVb{ v % p.a.gx, v / p.a.gx }, psf_smem); __syncthreads(); }
            else split_v(s1 + v - na);
        }
    }
    psf_gsync(p.bar, 2u * (unsigned)G);
    {   /* phase 3: o_b, then the finish (mix_finish_kernel's row, a wave a row: 8 rows a block) */
        const GgWkArgs B = psfo_g1(p.b);
        const PsfOMix& m = p.m;
        psfe::MixOut mo;
        mo.scale = m.scale; mo.sst = m.sst; mo.base = m.base; mo.bst = m.bst; mo.pre = m.pre; mo.prp = m.prp; mo.prs = m.prs;
        mo.post = m.post; mo.pop = m.pop; mo.pos = m.pos; mo.comb = m.comb; mo.cp = m.cp; mo.cs = m.cs; mo.width = sp.width;
        mo.iters = m.iters; mo.eps = m.eps; mo.heps = m.heps;
        const int nb = p.b.gx * p.b.gy;
        for (int v = (int)blockIdx.x; v < nb + nf; v += G) {
            if (v < nb) { PB::run(B, PsfVb{ v % p.b.gx, v / p.b.gx }, psf_smem); __syncthreads(); }
            else {
                const long row = (long)(v - nb) * 8 + (long)(threadIdx.x >> 5);
                if (row < (long)sp.rows) psfe::mix_finish_row<4>(sp.part, sp.chunks, mo, row, (int)(threadIdx.x & 31));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* self-reset: the block that leaves last zeroes both words for the next launch */
        const unsigned e = __hip_atomic_fetch_add(p.bar + 1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (e + 1u == (unsigned)G) {
            __hip_atomic_store(p.bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(p.bar + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

bool psfo_int(long long v) { return v >= 0 && v <= 0x7fffffffLL; }
bool psfo_g2_of(const PsfGL& L, PsfOG2* o) {
    if (L.x_ld[0] != L.x_ld[1] || L.y_ld[0] != L.y_ld[1] || !psfo_int(L.x_ld[0]) || !psfo_int(L.y_ld[0]) || !psfo_int(L.w_ld) ||
        !psfo_int(L.psb))
        return false;
    for (int i = 0; i < 2; ++i) { o->x[i] = L.x[i]; o->w[i] = L.w[i]; o->y[i] = L.y[i]; }
    o->x_ld = (int)L.x_ld[0]; o->y_ld = (int)L.y_ld[0]; o->w_ld = (int)L.w_ld; o->psb = (int)L.psb; o->N0 = L.N[0]; o->N1 = L.N[1];
    o->gy0 = L.gy0; o->M = L.M; o->K = L.K; o->P = L.P; o->S = L.S; o->SW = L.SW; o->SP = L.SP; o->PPW = L.PPW; o->pfm = L.pfm;
    o->pfl = L.pfl; o->gx = L.gx; o->gy = L.gy;
    return true;
}
bool psfo_g1_of(const PsfGL& L, PsfOG1* o) {
    if (L.x[1] != L.x[0] || L.w[1] != L.w[0] || L.y[1] != L.y[0] || L.N[1] != L.N[0] || L.x_ld[0] != L.x_ld[1] ||
        L.y_ld[0] != L.y_ld[1] || !psfo_int(L.x_ld[0]) || !psfo_int(L.y_ld[0]) || !psfo_int(L.w_ld) || !psfo_int(L.psb))
        return false;
    o->x = L.x[0]; o->w = L.w[0]; o->y = L.y[0]; o->x_ld = (int)L.x_ld[0]; o->y_ld = (int)L.y_ld[0]; o->w_ld = (int)L.w_ld;
    o->psb = (int)L.psb; o->N = L.N[0]; o->gy0 = L.gy0; o->M = L.M; o->K = L.K; o->P = L.P; o->S = L.S; o->SW = L.SW; o->SP = L.SP;
    o->PPW = L.PPW; o->pfm = L.pfm; o->pfl = L.pfl; o->gx = L.gx; o->gy = L.gy;
    return true;
}

template <class PA, class PB, int MR, int MTS, bool ML>
int psfo_go(RadStream s, PsfOArgs& q, unsigned lds) {
    auto k = psf_owin_kernel<PA, PB, MR, MTS, ML>;
    if (ML) lds = std::max(lds, (unsigned)(MR * psfe::kMixCols * 2));   /* the LDS split's staging rows */
    static std::mutex mu;
    static std::map<std::pair<int, unsigned>, int> caps;
    int dev = 0;
    (void)hipGetDevice(&dev);
    int cap;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = caps.find({ dev, lds });
        if (it == caps.end()) it = caps.emplace(std::make_pair(dev, lds), psf_cap(k, lds)).first;
        cap = it->second;
    }
    if (cap < 1) return R4D_WK_DECLINE;
    /* the spread: phase 2 takes the split blocks the o_a pair leaves of the resident blocks, phase 1 the rest */
    const int na = q.a.gx * q.a.gy, nb = q.b.gx * q.b.gy, ns = q.s.chunks * q.s.sgy, nr = q.r.rgx * q.r.rgy, nf = (q.s.rows + 7) / 8;
    q.s1 = std::max(0, ns - std::max(0, cap - na));
    const int need = std::max(std::max(q.s1 + nr, na + (ns - q.s1)), nb + nf);
    q.G = std::min(need, cap);
    if (q.G < 1) return R4D_WK_DECLINE;
    return R4D_EMIT(s, k, dim3((unsigned)q.G), dim3(256), lds, q);
}
/* this unit's instances: the plans lever WMK's mode 19 gives the DSpark o segment (r167a: o_a G1 KP 4 + o_b G1 KP 1 at <= 16 rows, o_a G1
 * KP 2 + o_b G2 NT 1 KP 1 NM 2 at 17..32) x the split's partition (sv 0: R 1 TS kMixSteps; 1: R 4 TS 4; 2: MXS's LDS body R 8 TS 4) */
int psfo_dispatch(RadStream s, const PsfPlan& pa, const PsfPlan& pb, int sv, PsfOArgs& q) {
    const unsigned lds = std::max(pa.lds, pb.lds);
    if (!pa.g2 && !pb.g2 && pa.kp == 4 && pb.kp == 1) {
        if (sv == 0) return psfo_go<PhG1<4>, PhG1<1>, 1, psfe::kMixSteps, false>(s, q, lds);
        if (sv == 1) return psfo_go<PhG1<4>, PhG1<1>, 4, 4, false>(s, q, lds);
    }
    if (!pa.g2 && pb.g2 && pa.kp == 2 && pb.kp == 1 && pb.nmt == 2 && pb.nt == 1) {
        if (sv == 1) return psfo_go<PhG1<2>, PhG2<1, 2, 1>, 4, 4, false>(s, q, lds);
        if (sv == 2) return psfo_go<PhG1<2>, PhG2<1, 2, 1>, 8, 4, true>(s, q, lds);
    }
    return R4D_WK_DECLINE;
}

/* ---- the chain itself (the five library launches: rope, pair, mix split + finish, o_b), the operands as r4d_rad_ds41_o_window names
 * them; the pair's operands are o's / oa's column halves */
RadTensor psfo_cols(const RadTensor& t, long long c0, long long n) {
    RadTensor v = t;
    v.data = (uint8_t*)t.data + c0 * (long long)t.stride[1] * (t.dtype == RAD_BF16 ? 2 : 4);
    v.shape[1] = n;
    return v;
}
int psfo_chain(const RadArgs* a, RadStream s, long long M) {
    const char* ty = r4d_gets(a, "type");
    const char* dt = r4d_gets(a, "dtype");
    const long long N = r4d_geti_or(a, "N", 0), N2 = r4d_geti_or(a, "N2", 0), K = r4d_geti_or(a, "K", 0), Nb = r4d_geti_or(a, "Nb", 0);
    auto sub = [&](const RadTensor* t, int n, const RadParam* p, int np) {
        RadArgs b = *a;
        b.t = t; b.n_t = n; b.p = p; b.n_p = np; b.scratch = nullptr; b.scratch_bytes = 0; b.instance = nullptr;
        return b;
    };
    const RadTensor t0[] = { a->t[0], a->t[1], a->t[2] };
    const RadParam p0[] = { pint("M", M), pint("n_head", r4d_geti_or(a, "n_head", 0)), pint("head_dim", r4d_geti_or(a, "head_dim", 0)),
                            pint("rot", r4d_geti_or(a, "rot", 0)), pint("off", r4d_geti_or(a, "off", -1)), pstr("mode", r4d_gets(a, "mode")),
                            pint("inverse", r4d_geti_or(a, "inverse", -1)), pint("block", r4d_geti_or(a, "block", 0)),
                            pstr("format", r4d_gets(a, "format")), pstr("scale", r4d_gets(a, "scale")), pstr("dtype", dt) };
    RadArgs b0 = sub(t0, 3, p0, 11);
    int rc = r4d_rad_rope_rows_roundtrip(&b0, s);
    if (rc != RAD_OK) return rc;
    const RadTensor t1[] = { psfo_cols(a->t[0], 0, K), a->t[3], psfo_cols(a->t[0], K, K), a->t[4], psfo_cols(a->t[10], 0, N),
                             psfo_cols(a->t[10], N, N2) };
    const RadParam p1[] = { pint("M", M), pint("N", N), pint("N2", N2), pint("K", K), pstr("type", ty), pstr("dtype", dt) };
    RadArgs b1 = sub(t1, 6, p1, 6);
    if ((rc = r4d_rad_gemm_nt_ggml_pair(&b1, s)) != RAD_OK) return rc;
    const RadTensor t2[] = { a->t[6], a->t[7], a->t[8], a->t[9], a->t[12], a->t[13], a->t[14] };
    const RadParam p2[] = { pint("M", M), pint("n", r4d_geti_or(a, "n", 0)), pint("hc", r4d_geti_or(a, "hc", 0)),
                            pint("iterations", r4d_geti_or(a, "iterations", 0)), pf64("eps", r4d_getf(a, "eps", 0.0)),
                            pf64("hc_eps", r4d_getf(a, "hc_eps", 0.0)), pstr("dtype", dt) };
    RadArgs b2 = sub(t2, 7, p2, 7);
    b2.scratch = a->scratch; b2.scratch_bytes = a->scratch_bytes;
    if ((rc = r4d_rad_mhc_mix(&b2, s)) != RAD_OK) return rc;
    const RadTensor t3[] = { a->t[10], a->t[5], a->t[11] };
    const RadParam p3[] = { pint("M", M), pint("N", Nb), pint("K", N + N2), pstr("type", ty), pstr("dtype", dt) };
    RadArgs b3 = sub(t3, 3, p3, 5);
    return r4d_rad_gemm_nt_ggml_tiled(&b3, s);
}
}  // namespace

extern "C" long long r4d_ds41_psfo_windows(void) { return g_psfo_win.load(std::memory_order_relaxed); }
extern "C" long long r4d_ds41_psfo_chains(void) { return g_psfo_chain.load(std::memory_order_relaxed); }
extern "C" int r4d_rad_ds41_o_window_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return r4d_rad_ds41_q_window_init(p, n_p, rank, world, out);   /* the same instance: the grid barrier's two words */
}
extern "C" void r4d_rad_ds41_o_window_fini(void* inst) { r4d_rad_ds41_q_window_fini(inst); }
/* mhc_mix's scratch at the op's largest M: the split's partials, rows x chunks x (MIX + 1) f32 (r4d_rad_mhc_mix_scratch) */
extern "C" int64_t r4d_rad_ds41_o_window_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 2 || hc > 8 || hc * n > (1LL << 30)) return 0;
    return (int64_t)(M * ((hc * n + psfe::kMixCols - 1) / psfe::kMixCols) * (hc * (hc + 2) + 1) * (long long)sizeof(float));
}

/* Operands: [0] o (the attention output; roped in place)  [1] cos_sin  [2] positions  [3] w0, [4] w1 (o_a's two groups, over o's
 *           column halves)  [5] wb (o_b)  [6] h (the streams)  [7] fn  [8] hc_scale  [9] hc_base  [10] oa (the pair's two halves;
 *           o_b's input)  [11] out (o_b's)  [12] pre  [13] post  [14] comb */
extern "C" int r4d_rad_ds41_o_window(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 15) return R4D_NO(RAD_E_INVAL);
    for (int i = 0; i < 15; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);
    const RadTensor &o = a->t[0], &cs = a->t[1], &pos = a->t[2], &w0 = a->t[3], &w1 = a->t[4], &wb = a->t[5], &h = a->t[6];
    const RadTensor &fn = a->t[7], &sc = a->t[8], &bs = a->t[9], &oa = a->t[10], &out = a->t[11], &pre = a->t[12], &post = a->t[13];
    const RadTensor& comb = a->t[14];
    const long long N = r4d_geti_or(a, "N", 0), N2 = r4d_geti_or(a, "N2", 0), K = r4d_geti_or(a, "K", 0), Nb = r4d_geti_or(a, "Nb", 0);
    const long long nh = r4d_geti_or(a, "n_head", 0), hd = r4d_geti_or(a, "head_dim", 0), rot = r4d_geti_or(a, "rot", 0);
    const long long off = r4d_geti_or(a, "off", -1), inv = r4d_geti_or(a, "inverse", -1), blk = r4d_geti_or(a, "block", 0);
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0), iters = r4d_geti_or(a, "iterations", 0);
    if (o.rank != 2 || o.dtype != RAD_BF16 || o.shape[1] != 2 * K || nh * hd != 2 * K || N <= 0 || N2 <= 0 || K <= 0 || Nb <= 0)
        return R4D_NO(RAD_E_SHAPE);
    const long long M = o.shape[0];
    const char* ty = r4d_gets(a, "type");
    const char* mode = r4d_gets(a, "mode");
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "scale");
    const bool q8il = ty && !std::strcmp(ty, "q8_0_il16b");
    const long long o_ld = psf_ld(&o, M, 2 * K), oa_ld = psf_ld(&oa, M, N + N2), out_ld = psf_ld(&out, M, Nb), h_ld = psf_ld(&h, M, hc * n);
    const long long width = hc * n, mix = hc * (hc + 2), chunks = (width + psfe::kMixCols - 1) / psfe::kMixCols;
    const int64_t need = (int64_t)M * chunks * (mix + 1) * (int64_t)sizeof(float);
    /* the rope: rope_rt_body's rope_rt8 path (gptj lanes, blocks of 32, 16-byte rows; the pin / RADIANCE_DS41_ROPE8 on), fp8 / ue8m0 */
    const bool rope_ok = mode && !std::strcmp(mode, "gptj") && (inv == 0 || inv == 1) && blk == 32 && fs && !std::strcmp(fs, "fp8_e4m3") &&
                         ss && !std::strcmp(ss, "ue8m0") && rot >= 2 && !(rot & 1) && off >= 0 && !(off & 1) && off + rot <= hd &&
                         !(hd & 1) && hd % 8 == 0 && (2 * K) % 8 == 0 && o_ld % 8 == 0 && o.stride[1] == 1 && ((uintptr_t)o.data & 15u) == 0 &&
                         cs.dtype == RAD_F32 && cs.rank == 2 && cs.shape[1] == rot && pos.dtype == RAD_I32 && pos.rank == 1 &&
                         pos.shape[0] == M && (M == 1 || pos.stride[0] == 1) && r4d_ds41_rope8_take() > 0;
    /* the mix: hc 4, the stock two-launch form at this height, its scratch given; the window's heights 1..32 */
    const bool mix_ok = hc == 4 && iters >= 1 && iters <= 256 && h.dtype == RAD_BF16 && h.rank == 2 && h.shape[1] == width &&
                        h.stride[1] == 1 && fn.dtype == RAD_F32 && fn.rank == 2 && fn.shape[0] == mix && fn.shape[1] == width && fn.stride[1] == 1 &&
                        sc.dtype == RAD_F32 && sc.rank == 1 && sc.shape[0] == 3 && bs.dtype == RAD_F32 && bs.rank == 1 && bs.shape[0] == mix &&
                        pre.dtype == RAD_F32 && post.dtype == RAD_F32 && comb.dtype == RAD_F32 && pre.rank == 2 && post.rank == 2 &&
                        comb.rank == 2 && h.shape[0] == M && pre.shape[0] == M && pre.shape[1] == hc && post.shape[0] == M &&
                        post.shape[1] == hc && comb.shape[0] == M && comb.shape[1] == hc * hc && oa.rank == 2 && oa.shape[0] == M &&
                        oa.shape[1] == N + N2 && oa.stride[1] == 1 && out.rank == 2 && out.shape[0] == M && out.shape[1] == Nb &&
                        a->scratch && a->scratch_bytes >= need && M >= 1 && M <= 32 &&
                        r4d_ds41_mix_form((long)M, 4, psf_al16(h.data, h_ld) ? 1 : 0) == 0;
    bool win = q8il && rope_ok && mix_ok && w0.data != w1.data && psf_al16(o.data, o_ld) && psf_al16(oa.data, oa_ld) && N % 8 == 0 &&
               K % 8 == 0 && w0.dtype == RAD_U8 && w1.dtype == RAD_U8 && wb.dtype == RAD_U8 && w0.rank == 2 && w1.rank == 2 && wb.rank == 2 &&
               w0.shape[0] >= N && w1.shape[0] >= N2 && wb.shape[0] >= Nb && w0.shape[1] == K / 32 * 34 && w1.shape[1] == K / 32 * 34 &&
               wb.shape[1] == (N + N2) / 32 * 34 && o_ld <= 0x7fffffff && h_ld <= 0x7fffffff;
    PsfPlan pa{}, pb{};
    if (win) {
        const long long wl = K / 32 * 34, wbl = (N + N2) / 32 * 34;
        const uint16_t* od = (const uint16_t*)o.data;
        uint16_t* oad = (uint16_t*)oa.data;
        const PsfG ga{ { od, od + K }, { o_ld, o_ld }, { w0.data, w1.data }, wl, { oad, oad + N }, { oa_ld, oa_ld }, { N, N2 }, 2, M, K };
        const PsfG gb{ { oad, oad }, { oa_ld, oa_ld }, { wb.data, wb.data }, wbl, { out.data, out.data }, { out_ld, out_ld }, { Nb, Nb }, 1, M,
                       N + N2 };
        win = psf_plan(ga, &pa) == 0 && psf_plan(gb, &pb) == 0;
    }
    if (win) {
        PsfOArgs q{};
        win = psfo_g2_of(pa.L, &q.a) && psfo_g1_of(pb.L, &q.b);
        /* rope_rt8 over o: gx8 x the rows (the library's grid; a row loops at any grid: the same bytes) */
        PsfORope& r = q.r;
        r.x = (uint16_t*)o.data; r.cs = (const float*)cs.data; r.pos = (const int32_t*)pos.data; r.xp = (int)o_ld; r.n = (int)(2 * K);
        r.rows = (int)M; r.cp = (int)cs.stride[0]; r.cst = (int)cs.stride[1]; r.ps = 1; r.tab = (int)std::min<long long>(cs.shape[0], 0x7fffffff);
        r.hd = (int)hd; r.half = (int)(rot / 2); r.off = (int)off; r.pairs = (int)(nh * (rot / 2)); r.gptj = 1; r.sign = inv ? -1.0f : 1.0f;
        r.fmt = r4d_ds41q::kFp8; r.sc = r4d_ds41q::kUe8m0;
        r.rgx = (int)((2 * K / 8 + 255) / 256);
        r.rgy = (int)r4d_cliff_rows((uint32_t)std::min<long long>(M, 65535), (uint32_t)r.rgx, 8);
        /* the split: mix_emit's partition at the height (R 1 TS kMixSteps at <= 8 rows, R 4 TS 4 at 9..24; MXS's LDS body R 8 above) */
        const int sv = M <= 8 ? 0 : M <= 24 ? 1 : 2;
        const int R = sv == 0 ? 1 : sv == 1 ? 4 : 8;
        PsfOSplit& sp = q.s;
        sp.h = (const uint16_t*)h.data; sp.fn = (const float*)fn.data; sp.part = (float*)a->scratch; sp.hp = (int)h_ld;
        sp.fp = (int)fn.stride[0]; sp.width = (int)width; sp.chunks = (int)chunks; sp.sgy = (int)((M + R - 1) / R); sp.rows = (int)M;
        if (sv == 2 && !psf_al16(h.data, h_ld)) win = false;   /* the LDS body's 16-byte row loads */
        PsfOMix& mx = q.m;
        mx.scale = (const float*)sc.data; mx.base = (const float*)bs.data; mx.pre = (float*)pre.data; mx.post = (float*)post.data;
        mx.comb = (float*)comb.data; mx.sst = (int)sc.stride[0]; mx.bst = (int)bs.stride[0]; mx.prp = (int)pre.stride[0];
        mx.prs = (int)pre.stride[1]; mx.pop = (int)post.stride[0]; mx.pos = (int)post.stride[1]; mx.cp = (int)comb.stride[0];
        mx.cs = (int)comb.stride[1]; mx.iters = (int)iters; mx.eps = (float)r4d_getf(a, "eps", 0.0); mx.heps = (float)r4d_getf(a, "hc_eps", 0.0);
        int dev = 0;
        (void)hipGetDevice(&dev);
        const PsfInst* in = (const PsfInst*)a->instance;
        q.bar = in && in->dev == dev ? in->bar : psf_words(dev, true);
        if (win && q.bar) {
            const int rc = psfo_dispatch(s, pa, pb, sv, q);
            if (rc != R4D_WK_DECLINE) {
                if (rc == RAD_OK) g_psfo_win.fetch_add(1, std::memory_order_relaxed);
                return rc;
            }
        }
    }
    g_psfo_chain.fetch_add(1, std::memory_order_relaxed);
    if (q8il && M <= 32 && g_psfo_logged.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "radiance: libr4d: lever PSF W1o: ds41_o_window at %lld rows runs its chain (rope8 %d, mix form %d, plans: o_a %s KP %d "
                             "NM %d / o_b %s KP %d NM %d)\n", M, r4d_ds41_rope8_take(), r4d_ds41_mix_form((long)M, (int)hc, 1), pa.g2 ? "G2" : "G1",
                     pa.kp, pa.nmt, pb.g2 ? "G2" : "G1", pb.kp, pb.nmt);
    return psfo_chain(a, s, M);
}
