/* tests/r4d_emu: the four-rank EXACT TWO-SHOT all-reduce's transport on the host -- r4d_ar_twoshot_Nrank_exact.hip's
 * r4d_ar_twoshot_wide_exact_kernel (the trunk's decode-height attention all-reduce from ts_min on, and the body every
 * gather two-shot shares) on FOUR ranks emulated in four PROCESSES over shared memory: each rank's instance (scratch
 * slots [parity][source] with regions A / B, flags [block][source], the sequence and parity counters) in one shared
 * mapping, the peer pushes plain stores into it, the flags the emulator's system-scope atomics (host atomics), every
 * launch the real kernel through the emulator (r4d_ar_twoshot_Nrank_exact.hip compiled with R4D_AR_TWOSHOT_EMU_KERNELS:
 * its kernels, not the fp8 gather or the host side). Until now the transport needed four cards (r4d_selftest's
 * ar_twoshot_4rank_exact case). (tp8 loop DECODE round 78, QUEUE W50b: the host bed for lever ARPN's review, W50.)
 *
 *   BYTES     every rank's out = the fp32 ascending-rank fold of the four inputs, rounded once (what the kernel promises),
 *             at DeepSeek-V4.1's residual width 5120 from 7 to 64 rows and odd widths (shards one word apart), 1 .. 16
 *             blocks, 64 / 256 / 1024 threads, the lockstep and XPUSH first hops, in place and out of place; a guard word
 *             past out untouched. Interleaved on the SAME instance (as a trunk layer issues them): the MoE gather's
 *             two-shot (r4d_ar_gather_twoshot_kernel<4>, pcn_a's all-reduce) at DeepSeek-V4.1's routing shape, its out =
 *             the fold of the four ranks' unfused moe_gather partials (r4d_moegather::gather_kernel).
 *   REGION B  lever ARPN form (a)'s premise (FINDINGS DECODE PRE-REVIEW 08:58): after launch k a reader that takes its own
 *             shard from out and every peer shard from its OWN scratch's region B at launch k's parity assembles out's
 *             bytes -- read (1) right after the launch, (2) after a stall on that rank while the peers run into launch
 *             k + 1 (they push launch k + 1's first hop into this rank's other-parity region A and wait for it), and
 *             (3) after this rank's launch k + 1 has run: unchanged only where launch k + 2's first hop cannot reach it
 *             (k + 2's region A of the same parity is [0, its shard) and region B sits at each launch's own sh_max, so a
 *             longer k + 2 overwrites k's region B as soon as the peers enter k + 2 -- they need nothing more of this rank):
 *             a reader must finish before its rank's NEXT launch on the instance; the reachable reads are counted, not
 *             checked. Controls (must DIFFER, else the checks are vacuous): the read after launch k + 2 wherever k + 2
 *             wrote those words, and a read at the parity counter's value after launch k + 1 (the reader taking the counter
 *             instead of its own launch's parity).
 *   COUNTERS  after the run each rank's instance is what the launches leave: parity word b = launches (lockstep, every
 *             launch steps all of them), handshake word b = launches whose grid held block b, flag [b][src] = 2 x that
 *             count from every peer (2 s - 1 then 2 s a launch), 0 from itself.
 *
 *   ARPN      lever ARPN (DRAFTER round 135, libr4d ds41_mix_wv thousands 3): launches of kind 2 run the two-shot WITHOUT its
 *             local assemble (r4d_ar_twoshot_wide_exact_noasm_kernel) and then the op's reader (r4d_ds41_pcn_rd ->
 *             pcn_vec_rd_kernel) over mhc_post_collapse_rmsnorm's operands in place on the message, interleaved on the same
 *             instance with the plain and gather launches and the stalls above: its x after the reader (the peers' words
 *             stored back) = the fold, and out / xc / y = the stock mhc_post_collapse_rmsnorm (ds41_mix_wv 0) over the fold
 *             byte for byte; controls (must differ): the reader at the other parity, and out before the reader (the
 *             assemble skipped: the peer shards still hold this rank's own contribution).
 *
 *   D86       tp8 loop D86 (DECODE round 81): libr4d fn4 ar_xpush's fields A / G / N / T (r4d_ar_dg.h) -- (1) the decision
 *             functions r4d_ar_entry.hip applies, at every field, height, pin and bound, against the rule they must leave alone
 *             outside their band (v 0 / 1 = the old switch); (2) the KERNELS at the grids and forms five switch values give at
 *             the served decode heights (8..64 rows of 5120), derived through those functions, interleaved on the one instance:
 *             the plain two-shot (kind 0) and lever ARPN (kinds 2 / 3) at A / N, the MoE gather's two-shot (kind 1) at G / N,
 *             and THE ONE-SHOT (kind 4: r4d_ar_oneshot_wide_exact_kernel, r4d_ar_oneshot_Nrank_exact.hip compiled with
 *             R4D_AR_ONESHOT_EMU_KERNELS) where T keeps the plain all-reduce / ARPN's message on it -- every out = the fold;
 *             a one-shot launch writes no region B (no read after it) and its first hop reaches an earlier launch's region B
 *             wherever its whole message is longer than that launch's sh_max (counted like a longer two-shot's).
 *
 *   r4d_emu_ds41ar2s (R4D_AR2S_SLOW=0: no stalls) */
#include <hip/hip_runtime.h>

#define R4D_AR_TWOSHOT_EMU_KERNELS 1
#include "r4d_ar_twoshot_Nrank_exact.hip"
#define R4D_AR_ONESHOT_EMU_KERNELS 1   /* tp8 loop D86: the one-shot's kernel (field T), not its host side */
#include "r4d_ar_oneshot_Nrank_exact.hip"
#include "r4d_ar_dg.h"                  /* tp8 loop D86: the switch's decision functions */
#include "r4d_moe_gather.h"   /* the unfused gather: the gather two-shot's reference partials */
#include "rad_abi.h"

/* lever ARPN: the reader and the stock op it must match (libr4d r4d_ds41_elem.hip, linked from the emulator's objects) */
extern "C" int r4d_ds41_pcn_rd(const RadArgs* a, RadStream stream, const void* rb, const unsigned* par_word, long slot16,
                               const int* off5, int sh_max, int rank, int xw);
extern "C" int r4d_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream s);
void r4d_mix_wv_set(int v);

#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kWs = 4, kNbw = R4D_AR_WIDE_MAX_BLOCKS;
constexpr int kD = 5120;                                     /* DeepSeek-V4.1's residual width (bf16) */
constexpr int kMaxRows = 64;
constexpr long kN16Max = (long)kMaxRows * kD * 2 / 16;       /* 40,960 words */
constexpr long kSlot16 = kN16Max;                            /* regions A and B of the longest shard (2 x 10,240 words), and
                                                                tp8 loop D86's one-shot: the whole 64-row message (as the engine's
                                                                slot, sized from max_numel, holds) */
constexpr uint32_t kGuard = 0x6a75ba5eu;

struct Inst {                                                /* one rank's all-reduce instance, r4d_ar_entry.hip's layout */
    int4 scratch[2 * kWs * kSlot16];                         /* slot [parity][source] at (parity * 4 + source) * slot16 */
    unsigned flags[kNbw * kWs];                              /* [block][source] */
    unsigned seq[2 * kNbw + 1];                              /* handshake [0, nbw), parity [nbw, 2 nbw), landed [2 nbw] */
};
struct Res {
    long long launches, gathers, words, bad_out, bad_guard, bad_b0, bad_b1, exposed, exposed_hit, ctl_k2, ctl_par, ctl_runs, bad_ctr, stalls, ahead;
    long long arpn, arpn_rc, arpn_bad, arpn_ctl_par, arpn_ctl_asm, arpn_w1k;
    int done;
    char first[240];
};
struct Shared {
    Inst inst[kWs];
    unsigned bar_n, bar_gen;
    Res res[kWs];
};
struct Launch { int kind, rows, width, nb, nt, form, inplace, slow, slow_us; };   /* kind 0 all_reduce, 1 the MoE gather's, 2 ARPN
                                                                                       (3 its _w1k op), 4 the one-shot (D86's T) */

void barrier(Shared* sh) {
    const unsigned g = __atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST);
    if (__atomic_add_fetch(&sh->bar_n, 1u, __ATOMIC_SEQ_CST) == (unsigned)kWs) {
        __atomic_store_n(&sh->bar_n, 0u, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&sh->bar_gen, 1u, __ATOMIC_SEQ_CST);
    } else
        while (__atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST) == g) sched_yield();
}
void note(Res& r, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void note(Res& r, const char* fmt, ...) {
    if (r.first[0]) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(r.first, sizeof r.first, fmt, ap);
    va_end(ap);
}

/* rank r's input element j of launch i: a bf16 of varied sign and exponent, the same in every process */
uint16_t in_bits(uint64_t seed, int i, int r, long j) {
    uint64_t x = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)r << 56) ^ ((uint64_t)j * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;
    const float m = (float)((x >> 11) & 0xFFFFF) / (float)0x100000 - 0.5f;   /* [-0.5, 0.5) */
    const int e = (int)((x >> 40) % 13) - 6;                                  /* 2^-6 .. 2^6 */
    const __hip_bfloat16 b(std::ldexp(m, e));
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}
float bf_f(uint16_t u) { uint32_t w = (uint32_t)u << 16; float f; std::memcpy(&f, &w, 4); return f; }
uint16_t f_bf(float f) { const __hip_bfloat16 b(f); uint16_t u; std::memcpy(&u, &b, 2); return u; }

template <int FORM>
void launch(const Launch& L, const int4* in, R4DArWidePeers<int4, kWs - 1> peers, Inst& me, int4* out,
            const R4DArShardOff<kWs>& sh, int rank) {
    /* drain 3 / acq 0 / pub 1: the W1P twin's transport settings (the emulator's fences and store counter are no-ops) */
    R4D_EMIT(nullptr, (r4d_ar_twoshot_wide_exact_kernel<__hip_bfloat16, 8, kWs, false, FORM>), dim3(L.nb), dim3(L.nt), 0,
             in, peers, (const int4*)me.scratch, (unsigned*)me.flags, out, (unsigned*)me.seq, sh, (int)kSlot16, rank, 3, 0, 1,
             (long long*)nullptr, (unsigned*)nullptr, 1, (long long*)nullptr);
}

/* tp8 loop D86: the plain all-reduce's ONE-SHOT (field T) on the same instance (its launcher's arguments: my_base = this
 * rank's scratch, the slot stride, drain 3 / acq 0 / pub 1, no link gate) */
void launch_oneshot(const Launch& L, const int4* in, R4DArWidePeers<int4, kWs - 1> peers, Inst& me, int4* out, int rank) {
    R4D_EMIT(nullptr, (r4d_ar_oneshot_wide_exact_kernel<__hip_bfloat16, 8, kWs>), dim3(L.nb), dim3(L.nt), 0, in, peers,
             (const int4*)me.scratch, (unsigned*)me.flags, out, (unsigned*)me.seq, (int)((long)L.rows * L.width / 8), (int)kSlot16,
             rank, 3, 0, 1, (long long*)nullptr, (unsigned*)nullptr);
}

/* lever ARPN: the same launch without its local assemble */
template <int FORM>
void launch_noasm(const Launch& L, const int4* in, R4DArWidePeers<int4, kWs - 1> peers, Inst& me, int4* out,
                  const R4DArShardOff<kWs>& sh, int rank) {
    R4D_EMIT(nullptr, (r4d_ar_twoshot_wide_exact_noasm_kernel<__hip_bfloat16, 8, kWs, FORM>), dim3(L.nb), dim3(L.nt), 0,
             in, peers, (const int4*)me.scratch, (unsigned*)me.flags, out, (unsigned*)me.seq, sh, (int)kSlot16, rank, 3, 0, 1,
             (long long*)nullptr, (unsigned*)nullptr, 1, (long long*)nullptr);
}
/* lever ARPN: mhc_post_collapse_rmsnorm's operands over the message x (in place, [M, 5120]) and this launch's other inputs */
struct PcnIn {
    std::vector<uint16_t> h, o, xc, y;
    std::vector<float> post, comb, pre, w;
};
void pcn_in(PcnIn& p, uint64_t seed, int i, int rank, int M) {
    const long W = 4L * kD;
    p.h.resize((size_t)M * W);
    for (long j = 0; j < (long)M * W; ++j) p.h[(size_t)j] = in_bits(seed ^ 0xa4e0ull, 2000 + i, rank, j);
    p.post.resize((size_t)M * 4); p.pre.resize((size_t)M * 4); p.comb.resize((size_t)M * 16); p.w.resize((size_t)kD);
    std::mt19937 rng((uint32_t)(seed ^ (uint64_t)(i * 131 + rank * 7 + 3)));
    for (auto& v : p.post) v = 0.5f + (float)(rng() % 1000) / 2500.0f;
    for (auto& v : p.pre) v = 0.1f + (float)(rng() % 1000) / 1100.0f;
    for (auto& v : p.comb) v = ((float)(rng() % 2001) - 1000.0f) / 3300.0f;
    for (auto& v : p.w) v = 0.8f + (float)(rng() % 1000) / 2500.0f;
    p.o.assign((size_t)M * W, 0xA5A5); p.xc.assign((size_t)M * kD, 0xA5A5); p.y.assign((size_t)M * kD, 0xA5A5);
}
RadTensor tens(const void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = const_cast<void*>(d);
    t.dtype = dt;
    t.rank = c > 0 ? 2 : 1;
    t.shape[0] = r; t.stride[0] = c > 0 ? c : 1;
    if (c > 0) { t.shape[1] = c; t.stride[1] = 1; }
    return t;
}
/* the op over x (the reader with rb / par / geometry, else the stock op); p's outputs written */
int pcn_run(PcnIn& p, uint16_t* x, int M, bool reader, const Inst* me, const unsigned* par, const R4DArShardOff<kWs>* sh,
            int rank, int xw = 1) {
    std::vector<RadTensor> t = { tens(x, RAD_BF16, M, kD), tens(p.h.data(), RAD_BF16, M, 4L * kD), tens(p.post.data(), RAD_F32, M, 4),
                                 tens(p.comb.data(), RAD_F32, M, 16), tens(p.o.data(), RAD_BF16, M, 4L * kD),
                                 tens(p.pre.data(), RAD_F32, M, 4), tens(p.xc.data(), RAD_BF16, M, kD), tens(p.w.data(), RAD_F32, kD, 0),
                                 tens(p.y.data(), RAD_BF16, M, kD) };
    std::vector<RadParam> q = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 }, { "n", RAD_P_INT, kD, 0, nullptr, 0.0 },
                                { "hc", RAD_P_INT, 4, 0, nullptr, 0.0 }, { "eps", RAD_P_F64, 0, 0, nullptr, 1e-6 },
                                { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 } };
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = q.data(); a.n_p = (int)q.size(); a.world_size = 1;
    if (!reader) return r4d_rad_mhc_post_collapse_rmsnorm(&a, nullptr);
    int off5[5];
    for (int k = 0; k < 5; ++k) off5[k] = sh->off[k];
    return r4d_ds41_pcn_rd(&a, nullptr, me->scratch, par, kSlot16, off5, sh->sh_max, rank, xw);
}
/* tp8 loop W51c: the stock op over x as lever BI issues it at a decode segment of more than 32 rows -- pieces of <= 32 rows (rows
 * [r0, r0 + 32) a launch, each operand sliced by rows), the bytes ar_mhc_post_collapse_rmsnorm_w1k's reader must give */
int pcn_run_pieces(PcnIn& p, uint16_t* x, int M) {
    for (int r0 = 0; r0 < M; r0 += 32) {
        const int n = M - r0 < 32 ? M - r0 : 32;
        std::vector<RadTensor> t = { tens(x + (size_t)r0 * kD, RAD_BF16, n, kD), tens(p.h.data() + (size_t)r0 * 4 * kD, RAD_BF16, n, 4L * kD),
                                     tens(p.post.data() + (size_t)r0 * 4, RAD_F32, n, 4), tens(p.comb.data() + (size_t)r0 * 16, RAD_F32, n, 16),
                                     tens(p.o.data() + (size_t)r0 * 4 * kD, RAD_BF16, n, 4L * kD), tens(p.pre.data() + (size_t)r0 * 4, RAD_F32, n, 4),
                                     tens(p.xc.data() + (size_t)r0 * kD, RAD_BF16, n, kD), tens(p.w.data(), RAD_F32, kD, 0),
                                     tens(p.y.data() + (size_t)r0 * kD, RAD_BF16, n, kD) };
        std::vector<RadParam> q = { { "M", RAD_P_INT, n, 0, nullptr, 0.0 }, { "n", RAD_P_INT, kD, 0, nullptr, 0.0 },
                                    { "hc", RAD_P_INT, 4, 0, nullptr, 0.0 }, { "eps", RAD_P_F64, 0, 0, nullptr, 1e-6 },
                                    { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 } };
        RadArgs a{};
        a.t = t.data(); a.n_t = (int)t.size(); a.p = q.data(); a.n_p = (int)q.size(); a.world_size = 1;
        const int rc = r4d_rad_mhc_post_collapse_rmsnorm(&a, nullptr);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

/* the reader lever ARPN form (a) would run: own shard from out, peer shards from this rank's region B at `parity` */
void read_b(const Inst& me, const R4DArShardOff<kWs>& sh, int rank, int parity, const std::vector<uint16_t>& out,
            std::vector<uint16_t>& got) {
    got = out;
    for (int o = 0; o < kWs; ++o) {
        if (o == rank) continue;
        const int4* b = me.scratch + ((size_t)parity * kWs + o) * kSlot16 + sh.sh_max;
        std::memcpy(got.data() + (size_t)sh.off[o] * 8, b, (size_t)(sh.off[o + 1] - sh.off[o]) * 16);
    }
}
long differ(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, long n, long* first) {
    long d = 0;
    *first = -1;
    for (long j = 0; j < n; ++j)
        if (a[(size_t)j] != b[(size_t)j]) { if (*first < 0) *first = j; ++d; }
    return d;
}

struct Pending { int i, parity; R4DArShardOff<kWs> sh; long n; std::vector<uint16_t> want, out; };

/* The MoE gather two-shot's launch i (r4d_ar_gather_twoshot_kernel<4>: moe_gather_all_reduce's form from ts_min on, the
 * all-reduce pcn_a reads after every trunk MoE layer): DeepSeek-V4.1's shape (n 5120, top_k 6, 384 experts = 96 a rank,
 * f32 slot weights, the shared arm with its gate plane of ones), the expert-parallel routing of test_argts (distinct
 * experts a token, one slot in 31 dropped; a rank's sort holds its own experts' slots), the same data in every process.
 * want = the exact fold of the four ranks' unfused moe_gather partials (r4d_moegather::gather_kernel). */
struct GatherData {
    int M, n, k, T;
    std::vector<float> ew;
    std::vector<int32_t> sorted[kWs], inv[kWs];
    std::vector<uint16_t> ye[kWs], sh[kWs], sg;
};
void gather_data(GatherData& g, uint64_t seed, int i, int M) {
    g.M = M; g.n = kD; g.k = 6; g.T = M * g.k;
    const int E = 384, El = E / kWs, T = g.T, n = g.n, k = g.k;
    std::mt19937 rng((uint32_t)(seed ^ (uint64_t)(i * 7919 + 17)));
    std::vector<int32_t> ex((size_t)T, -1);
    for (int tok = 0; tok < M; ++tok)
        for (int j = 0; j < k; ++j) {
            if (rng() % 31 == 0) continue;
            int32_t e = 0;
            bool dup = true;
            while (dup) {
                e = (int32_t)(rng() % (uint32_t)E);
                dup = false;
                for (int q = 0; q < j; ++q) dup = dup || ex[(size_t)(tok * k + q)] == e;
            }
            ex[(size_t)(tok * k + j)] = e;
        }
    g.ew.resize((size_t)T);
    for (int t = 0; t < T; ++t) g.ew[(size_t)t] = (float)(rng() % 100000 + 1) / 40000.0f;
    g.sg.assign((size_t)M, f_bf(1.0f));
    for (int r = 0; r < kWs; ++r) {
        g.sorted[r].assign((size_t)T, -1);
        g.inv[r].assign((size_t)T, -1);
        int pos = 0;
        for (int32_t e = r * El; e < (r + 1) * El; ++e)
            for (int t = 0; t < T; ++t)
                if (ex[(size_t)t] == e) g.sorted[r][(size_t)pos++] = t;
        for (int t = 0; t < pos; ++t) g.inv[r][(size_t)g.sorted[r][(size_t)t]] = t;
        g.ye[r].resize((size_t)T * n);
        for (long j = 0; j < (long)T * n; ++j) g.ye[r][(size_t)j] = in_bits(seed ^ 0x5eedull, 1000 + i, r, j);
        g.sh[r].resize((size_t)M * n);
        for (long j = 0; j < (long)M * n; ++j) g.sh[r][(size_t)j] = in_bits(seed ^ 0x5badull, 1000 + i, r, j);
    }
}
R4dArGather gather_args(const GatherData& g, int r) {
    R4dArGather G;
    std::memset(&G, 0, sizeof G);
    G.ye = g.ye[r].data();
    G.ew = reinterpret_cast<const unsigned short*>(g.ew.data());
    G.sorted = g.sorted[r].data();
    G.sh = g.sh[r].data();
    G.sg = g.sg.data();
    G.ye_ld = g.n; G.ew_ld = g.k; G.sh_ld = g.n; G.sg_ld = 1;
    G.top_k = g.k; G.T = g.T; G.sig = 0; G.ew_f32 = 1;
    return G;
}
void gather_want(const GatherData& g, std::vector<uint16_t>& want) {
    const long mn = (long)g.M * g.n;
    std::vector<float> acc((size_t)mn, 0.0f);
    std::vector<uint16_t> yg((size_t)mn);
    for (int r = 0; r < kWs; ++r) {   /* moe_gather's kernel, as its launcher picks: self-scan up to 512 slots, else the table */
        const bool small = g.T <= (int)r4d_moegather::kGatherSelfT;
        const int32_t* tab = small ? nullptr : g.inv[r].data();
        const int32_t* srt = small ? g.sorted[r].data() : nullptr;
        R4D_EMIT(nullptr, (r4d_moegather::gather_kernel<256, true>), dim3((unsigned)g.M, (unsigned)((g.n + 255) / 256)), dim3(256),
                 0, g.ye[r].data(), (const void*)g.ew.data(), tab, yg.data(), (uint32_t)g.M, (uint32_t)g.n, (uint32_t)g.k,
                 (uint32_t)g.n, (uint32_t)g.k, (uint32_t)g.n, srt, (uint32_t)g.T, g.sh[r].data(), g.sg.data(), (uint32_t)g.n,
                 1u, 0);
        for (long j = 0; j < mn; ++j) acc[(size_t)j] += bf_f(yg[(size_t)j]);
    }
    want.resize((size_t)mn);
    for (long j = 0; j < mn; ++j) want[(size_t)j] = f_bf(acc[(size_t)j]);
}

int rank_main(Shared* S, int rank, const std::vector<Launch>& plan, uint64_t seed, bool slow_on) {
    Res& R = S->res[rank];
    Inst& me = S->inst[rank];
    R4DArWidePeers<int4, kWs - 1> peers{};
    for (int p = 0; p < kWs - 1; ++p) {
        const int g = p < rank ? p : p + 1;   /* ascending global rank without this one (ar_twoshot_launch's order) */
        peers.scratch[p] = S->inst[g].scratch;
        peers.flags[p] = S->inst[g].flags;
        peers.rank[p] = g;
    }
    /* the slow rank's stall: sleep, then wait (up to 3 s) until every peer has taken launch i + 1's sequence (its parity
     * word): what follows runs with all three peers inside the next launch, measured, not assumed (they prepare a gather's
     * data first) */
    auto stall = [&](size_t i) {
        usleep((useconds_t)plan[i].slow_us);
        ++R.stalls;
        bool all = false;
        for (int w = 0; w < 3000 && i + 1 < plan.size() && !all; ++w) {
            all = true;
            for (int q = 0; q < kWs && all; ++q)
                if (q != rank && __atomic_load_n(&S->inst[q].seq[kNbw], __ATOMIC_SEQ_CST) != (unsigned)(i + 2)) all = false;
            if (!all) usleep(1000);
        }
        if (all) ++R.ahead;
    };
    std::vector<Pending> pend;   /* the last two launches' reads, re-checked after the next ones */
    std::vector<long> blk(kNbw, 0);
    for (size_t i = 0; i < plan.size(); ++i) {
        const Launch& L = plan[i];
        const long n = (long)L.rows * L.width, n16 = n / 8;
        long off[kWs + 1];
        R4DArShardOff<kWs> sh{};
        sh.sh_max = (int)r4d_ar_shard_table(n16, kWs, nullptr, off);
        for (int s = 0; s <= kWs; ++s) sh.off[s] = (int)off[s];
        /* inputs and the reference fold (fp32, ascending rank, rounded once) */
        std::vector<uint16_t> x((size_t)n + 16), y((size_t)n + 16), want((size_t)n);
        GatherData gd;
        if (L.kind == 1) {
            gather_data(gd, seed, (int)i, L.rows);
            gather_want(gd, want);
        }
        for (long j = 0; j < n && L.kind != 1; ++j) {   /* the plain all-reduce's and ARPN's inputs (kinds 0 / 2) */
            float acc = 0.0f;
            for (int r = 0; r < kWs; ++r) {
                const uint16_t u = in_bits(seed, (int)i, r, j);
                if (r == rank) x[(size_t)j] = u;
                acc += bf_f(u);
            }
            want[(size_t)j] = f_bf(acc);
        }
        for (int k = 0; k < 16; ++k) x[(size_t)n + k] = y[(size_t)n + k] = (uint16_t)(kGuard >> (k & 1 ? 16 : 0));
        for (long j = 0; j < n; ++j) y[(size_t)j] = 0x7fc1;   /* junk: an unwritten word shows */
        std::vector<uint16_t>& o = L.inplace || L.kind >= 1 ? x : y;
        if (L.kind == 1) {   /* the gather writes its words into y4 (its only buffer), then reduces and assembles there */
            for (long j = 0; j < n; ++j) x[(size_t)j] = 0x7fc1;
            R4D_EMIT(nullptr, (r4d_ar_gather_twoshot_kernel<kWs>), dim3(L.nb), dim3(L.nt), 0, (int4*)x.data(), peers,
                     (const int4*)me.scratch, (unsigned*)me.flags, (unsigned*)me.seq, sh, (int)(L.width / 8), (int)kSlot16, rank,
                     3, 0, 1, gather_args(gd, rank), (long long*)nullptr, (unsigned*)nullptr);
            ++R.gathers;
        } else if (L.kind == 2 || L.kind == 3) {   /* lever ARPN: the two-shot without its assemble, then the op's reader on the message
                                                      (kind 3, tp8 loop W51c: the _w1k op's reader at 1024 threads, rows 33 .. 64) */
            const bool w1k = L.kind == 3;
            if (L.form == R4D_AR8_FORM_XPUSH)
                launch_noasm<R4D_AR8_FORM_XPUSH>(L, (const int4*)x.data(), peers, me, (int4*)x.data(), sh, rank);
            else
                launch_noasm<R4D_AR8_FORM_LOCKSTEP>(L, (const int4*)x.data(), peers, me, (int4*)x.data(), sh, rank);
            ++R.arpn;
            /* a slow rank stalls between the op's two launches: the peers run into launch i + 1 meanwhile */
            if (slow_on && L.slow == rank) stall(i);
            /* control 1: out without the assemble differs from the fold (the peer shards still hold this rank's input) */
            long fa = -1;
            if (differ(x, want, n, &fa)) ++R.arpn_ctl_asm;
            PcnIn pr, pc, ps;
            pcn_in(pr, seed, (int)i, rank, L.rows);
            pc = pr;
            ps = pr;
            /* the stock op over the fold (the reference) */
            std::vector<uint16_t> xs(want.begin(), want.begin() + n);
            r4d_mix_wv_set(0);
            const int rcs = w1k ? pcn_run_pieces(ps, xs.data(), L.rows) : pcn_run(ps, xs.data(), L.rows, false, nullptr, nullptr, nullptr, rank);
            if (w1k) ++R.arpn_w1k;
            /* control 2: the reader at the other parity (on a copy of x): its x and its y must differ from the reference */
            std::vector<uint16_t> xc2(x.begin(), x.begin() + n);
            const unsigned bad = me.seq[kNbw] ^ 1u;
            const int rc2 = pcn_run(pc, xc2.data(), L.rows, true, &me, &bad, &sh, rank, w1k ? 3 : 1);
            if (rc2 == RAD_OK && differ(xc2, want, n, &fa) && pc.y != ps.y) ++R.arpn_ctl_par;
            /* the reader at the launch's parity (the parity word = block 0's), x in place */
            const int rc = pcn_run(pr, x.data(), L.rows, true, &me, &me.seq[kNbw], &sh, rank, w1k ? 3 : 1);
            if (rc != RAD_OK || rc2 != RAD_OK || rcs != RAD_OK) {
                note(R, "launch %zu rank %d (ARPN, rows %d): rc reader %d / other parity %d / stock %d", i, rank, L.rows, rc, rc2, rcs);
                ++R.arpn_rc;
            }
            long d = 0;
            for (size_t j = 0; j < pr.o.size(); ++j) d += pr.o[j] != ps.o[j];
            for (size_t j = 0; j < pr.xc.size(); ++j) d += pr.xc[j] != ps.xc[j];
            for (size_t j = 0; j < pr.y.size(); ++j) d += pr.y[j] != ps.y[j];
            if (d) {
                note(R, "launch %zu rank %d (ARPN, rows %d nb %d nt %d form %d): out / xc / y %ld words differ from the stock op over "
                        "the fold", i, rank, L.rows, L.nb, L.nt, L.form, d);
                R.arpn_bad += d;
            }
        } else if (L.kind == 4)   /* tp8 loop D86: the one-shot (field T) */
            launch_oneshot(L, (const int4*)x.data(), peers, me, (int4*)o.data(), rank);
        else if (L.form == R4D_AR8_FORM_XPUSH)
            launch<R4D_AR8_FORM_XPUSH>(L, (const int4*)x.data(), peers, me, (int4*)o.data(), sh, rank);
        else
            launch<R4D_AR8_FORM_LOCKSTEP>(L, (const int4*)x.data(), peers, me, (int4*)o.data(), sh, rank);
        ++R.launches;
        R.words += n16;
        for (int b = 0; b < L.nb && b < kNbw; ++b) ++blk[(size_t)b];
        long f = -1;
        const long dout = differ(o, want, n, &f);
        if (dout) {
            note(R, "launch %zu rank %d (rows %d width %d nb %d nt %d form %d inplace %d): out %ld words differ, first %ld "
                    "(%04x want %04x)", i, rank, L.rows, L.width, L.nb, L.nt, L.form, L.inplace, dout, f, o[(size_t)f],
                 want[(size_t)f]);
            R.bad_out += dout;
        }
        for (int k = 0; k < 16; ++k)
            if (o[(size_t)n + k] != (uint16_t)(kGuard >> (k & 1 ? 16 : 0))) {
                note(R, "launch %zu rank %d: guard word %d past out overwritten", i, rank, k);
                ++R.bad_guard;
            }
        const int parity = (int)((i + 1) & 1);   /* r4d_ar_seq_take: (parity word + 1) & 1, the word = launches before */
        if (me.seq[kNbw] != (unsigned)(i + 1)) {
            note(R, "launch %zu rank %d: parity word %u, want %zu", i, rank, me.seq[kNbw], i + 1);
            ++R.bad_ctr;
        }
        /* the slow rank stalls BEFORE its read: its peers run into launch i + 1 meanwhile (lever ARPN, kind 2: the stall
         * ran between the launch and the op's reader, above) */
        if (slow_on && L.slow == rank && L.kind != 2 && L.kind != 3) stall(i);
        std::vector<uint16_t> got;
        read_b(me, sh, rank, parity, o, got);
        const long d0 = L.kind == 4 ? 0 : differ(got, want, n, &f);   /* tp8 loop D86: a one-shot writes no region B */
        if (d0) {
            note(R, "launch %zu rank %d: region B read right after the launch%s: %ld words differ, first %ld", i, rank,
                 slow_on && L.slow == rank ? " (after the stall)" : "", d0, f);
            R.bad_b0 += d0;
        }
        /* earlier launches' reads again: i - 1 (one launch between: must hold), i - 2 (the contract broken: must not) */
        for (Pending& p : pend) {
            std::vector<uint16_t> g2;
            read_b(me, p.sh, rank, p.parity, p.out, g2);
            const long d = differ(g2, p.want, p.n, &f);
            if ((int)i - p.i == 1) {
                /* After this rank's launch p.i + 1 the peers may already be in launch p.i + 2 (they need nothing more of
                 * this rank to finish p.i + 1), whose FIRST HOP pushes into this rank's slot [p's parity][src] region A =
                 * words [0, this rank's shard in p.i + 2): it reaches launch p.i's region B (from p.sh_max on) when
                 * p.i + 2 carries a longer shard. Only there may the read differ; anywhere else it must not. */
                long a2 = 0;
                if ((size_t)p.i + 2 < plan.size()) {
                    const Launch& L2 = plan[(size_t)p.i + 2];
                    long o2[kWs + 1];
                    r4d_ar_shard_table((long)L2.rows * L2.width / 8, kWs, nullptr, o2);
                    a2 = L2.kind == 4 ? (long)L2.rows * L2.width / 8   /* tp8 loop D86: a one-shot's first hop = its whole message */
                                      : o2[rank + 1] - o2[rank];
                }
                if (a2 > p.sh.sh_max) {
                    ++R.exposed;
                    if (d) ++R.exposed_hit;
                } else if (d) {
                    note(R, "launch %d rank %d: region B read after launch %zu: %ld words differ, first %ld (launch %d's first hop "
                            "ends at %ld <= its region B at %d)", p.i, rank, i, d, f, p.i + 2, a2, p.sh.sh_max);
                    R.bad_b1 += d;
                }
                /* control: the parity counter's value now (launch i's) instead of launch p.i's own */
                std::vector<uint16_t> g3;
                read_b(me, p.sh, rank, (int)(me.seq[kNbw] & 1u), p.out, g3);
                if (differ(g3, p.want, p.n, &f)) ++R.ctl_par;
            } else if ((int)i - p.i == 2) {
                /* launch i (= p.i + 2, launch p.i's parity) wrote this rank's slot [parity][o] at [0, my shard) (region A)
                 * and [sh_max, sh_max + o's shard) (region B) of ITS geometry: the control counts where that meets the
                 * words launch p.i's reader takes, [p.sh_max, p.sh_max + o's shard) -- a smaller launch k + 2 leaves
                 * them (region B sits at each launch's own sh_max) */
                bool meets = false;
                for (int q = 0; q < kWs; ++q) {
                    if (q == rank) continue;
                    const long r0 = p.sh.sh_max, r1 = r0 + (p.sh.off[q + 1] - p.sh.off[q]);
                    if (L.kind == 4) {   /* tp8 loop D86: a one-shot wrote slot [parity][q] at [0, its whole message) */
                        if (r0 < n16 && 0 < r1) meets = true;
                        continue;
                    }
                    const long a1 = sh.off[rank + 1] - sh.off[rank];
                    const long b0 = sh.sh_max, b1 = b0 + (sh.off[q + 1] - sh.off[q]);
                    if ((r0 < a1 && 0 < r1) || (r0 < b1 && b0 < r1)) meets = true;
                }
                if (meets) {
                    ++R.ctl_runs;
                    if (d) ++R.ctl_k2;
                }
            }
        }
        pend.erase(std::remove_if(pend.begin(), pend.end(), [&](const Pending& p) { return (int)i - p.i >= 2; }), pend.end());
        if (L.kind != 4)   /* tp8 loop D86: nothing reads a one-shot's region B */
            pend.push_back(Pending{ (int)i, parity, sh, n, want, std::vector<uint16_t>(o.begin(), o.begin() + n) });
    }
    /* the instance after the run: parity words = launches, handshake word b = launches with block b, flags 2x that */
    barrier(S);
    const long K = (long)plan.size();
    for (int b = 0; b < kNbw; ++b) {
        if (me.seq[kNbw + b] != (unsigned)K) { note(R, "rank %d: parity word %d = %u, want %ld", rank, b, me.seq[kNbw + b], K); ++R.bad_ctr; }
        if (me.seq[b] != (unsigned)blk[(size_t)b]) {
            note(R, "rank %d: handshake word %d = %u, want %ld", rank, b, me.seq[b], blk[(size_t)b]);
            ++R.bad_ctr;
        }
        for (int s = 0; s < kWs; ++s) {
            const unsigned want = s == rank ? 0u : (unsigned)(2 * blk[(size_t)b]);
            if (me.flags[b * kWs + s] != want) {
                note(R, "rank %d: flag [%d][%d] = %u, want %u", rank, b, s, me.flags[b * kWs + s], want);
                ++R.bad_ctr;
            }
        }
    }
    R.done = 1;
    return 0;
}

}  // namespace

int main() {
    const uint64_t seed = 0x2a2b2c2d0078ull;
    const char* se = std::getenv("R4D_AR2S_SLOW");
    const bool slow_on = !se || std::strcmp(se, "0");
    std::mt19937 rng(781123);
    std::vector<Launch> plan;
    /* tp8 loop D86: the decision functions (host only), before the ranks start */
    int dg_cases = 0, dg_fails = 0;
    auto dg = [&](bool ok, const char* what, long a, long b) {
        ++dg_cases;
        if (!ok) { ++dg_fails; std::printf("FAIL D86 decision: %s (%ld, %ld)\n", what, a, b); }
    };
    {
        const long r16 = 16L * kD, r48 = 48L * kD, r64 = 64L * kD, r65 = 65L * kD, big = 4160L * kD;
        for (int v : { 0, 1 }) {   /* the old switch: every field 0 = the rule everywhere */
            dg(r4d_ar_dg_known(v), "v 0 / 1 known", v, 0);
            for (long n : { r16, r48, r64, r65, big }) {
                dg(r4d_ar_dg_blocks(v, n, 0, 2, false) == 2 && r4d_ar_dg_blocks(v, n, 0, 4, true) == 4, "v 0 / 1 keep the rule's blocks", v, n);
                dg(r4d_ar_dg_threads(v, n, 1024) == 1024, "v 0 / 1 keep the tuned threads", v, n);
                dg(r4d_ar_dg_ts_min(v, n, 32768) == 32768, "v 0 / 1 keep the tuned ts_min", v, n);
            }
        }
        for (int v : { 2, -1, 250, 25000, 400000, 65000000, 1 + 10 * 25 }) dg(!r4d_ar_dg_known(v), "refused", v, 0);
        for (int v : { 41, 208000, 16000060, 32124120, 48316241, 64000000, 24240 + 300000 + 1 }) dg(r4d_ar_dg_known(v), "known", v, 0);
        /* A: the plain / ARPN two-shot only, decode heights only, a pin first */
        dg(r4d_ar_dg_blocks(40, r16, 0, 2, false) == 4 && r4d_ar_dg_blocks(40, r16, 0, 2, true) == 2, "A 4: plain 4, gather the rule", 40, r16);
        dg(r4d_ar_dg_blocks(40, r64, 0, 2, false) == 4 && r4d_ar_dg_blocks(40, r65, 0, 2, false) == 2, "A 4 to 64 rows, not 65", 40, r65);
        dg(r4d_ar_dg_blocks(40, big, 0, 16, false) == 16, "A 4 leaves a cold chunk's grid", 40, big);
        dg(r4d_ar_dg_blocks(40, r16, 8, 2, false) == 8 && r4d_ar_dg_blocks(4000, r16, 8, 4, true) == 8, "a RADIANCE_TUNE pin first", 40, 8);
        /* G: the gather only */
        dg(r4d_ar_dg_blocks(6000, r48, 0, 3, true) == 6 && r4d_ar_dg_blocks(6000, r48, 0, 2, false) == 2, "G 6: gather 6, plain the rule", 6000, r48);
        /* N */
        dg(r4d_ar_dg_threads(100000, r16, 1024) == 256 && r4d_ar_dg_threads(200000, r16, 1024) == 512 &&
           r4d_ar_dg_threads(300000, r16, 512) == 1024 && r4d_ar_dg_threads(100000, r65, 1024) == 1024, "N 1 / 2 / 3, decode heights", 0, 0);
        /* T: <= T rows of 5120 on the one-shot; the tuned 0 (no two-shot at all) kept; never past 64 rows */
        dg(r4d_ar_dg_ts_min(16000000, 16L * kD, 32768) == 0 && r4d_ar_dg_ts_min(16000000, 16L * kD + 8, 32768) == 32768,
           "T 16: 16 rows one-shot, a word more the two-shot", 16, 16L * kD);
        dg(r4d_ar_dg_ts_min(64000000, r64, 32768) == 0 && r4d_ar_dg_ts_min(64000000, r65, 32768) == 32768, "T 64: to 64 rows", 64, r65);
        dg(r4d_ar_dg_ts_min(16000000, r16, 0) == 0 && r4d_ar_dg_ts_min(16000000, r48, 0) == 0, "tuned 0 kept", 16, 0);
        dg(r4d_ar_dg_ts_min(16000000, 4L * kD, 32768) == 0, "T below ts_min: the one-shot as before", 16, 4L * kD);
        /* the fields apart: X never moves a grid; T never a block count */
        dg(r4d_ar_dg_blocks(1, r16, 0, 2, false) == 2 && r4d_ar_dg_x(48316241) == 1 && r4d_ar_dg_a(48316241) == 24 &&
           r4d_ar_dg_g(48316241) == 16 && r4d_ar_dg_n(48316241) == 3 && r4d_ar_dg_t(48316241) == 48, "fields apart", 48316241, 0);
    }
    std::printf("%s D86 decision functions: %d cases, %d failed\n", dg_fails ? "FAIL" : "ok  ", dg_cases, dg_fails);
    /* the served decode band first (rows 7..64 at 5120: nb_for_shard's 2 / 3 blocks of 1,024 threads), then the spread */
    const int rows[] = { 7, 8, 16, 28, 40, 48, 50, 64, 9, 31, 33, 57 };
    for (int k = 0; k < 12; ++k)   /* as a trunk layer issues them: the attention's all-reduce, then the MoE gather's */
        for (int kind = 0; kind < 2; ++kind)
            plan.push_back(Launch{ kind, rows[k], kD, k < 8 ? (rows[k] >= 56 ? 3 : 2) : 2 + k % 3, 1024, R4D_AR8_FORM_LOCKSTEP,
                                   k & 1, -1, 0 });
    /* lever ARPN: the attention's all-reduce as the ARPN op (kind 2, in place) before each layer's MoE gather, the served
     * band, both first hops, a slow rank on every other one */
    for (int k = 0; k < 12; ++k)
        for (int kind = 1; kind < 3; ++kind)
            plan.push_back(Launch{ kind == 1 ? 2 : 1, rows[k], kD, rows[k] >= 56 ? 3 : 2, 1024,
                                   kind == 1 && (k & 1) ? R4D_AR8_FORM_XPUSH : R4D_AR8_FORM_LOCKSTEP, 1,
                                   kind == 1 && (k & 1) ? k % kWs : -1, 2000 + 900 * k });
    /* tp8 loop W51c: the _w1k op (kind 3) at lever BI's 33 .. 64-row decode segments, before a MoE gather, both first hops, a slow
     * rank on every other one */
    const int rows3[] = { 33, 40, 47, 48, 56, 64 };
    for (int k = 0; k < 6; ++k)
        for (int kind = 1; kind < 3; ++kind)
            plan.push_back(Launch{ kind == 1 ? 3 : 1, rows3[k], kD, rows3[k] >= 56 ? 3 : 2, 1024,
                                   kind == 1 && (k & 1) ? R4D_AR8_FORM_XPUSH : R4D_AR8_FORM_LOCKSTEP, 1,
                                   kind == 1 && (k & 1) ? (k + 1) % kWs : -1, 2500 + 700 * k });
    /* tp8 loop D86: the KERNELS at the grids / forms five switch values give (through r4d_ar_dg.h, as r4d_ar_entry.hip applies
     * them) at the served decode heights, one layer's attention all-reduce (or ARPN) then its MoE gather, interleaved on the
     * instance as a switch flip mid-run issues them */
    const int dvals[] = { 41, 208000, 16000060, 32124120, 48316241 };
    const int drows[] = { 8, 16, 21, 24, 29, 32, 40, 43, 48, 57, 64 };
    long long d86 = 0, d86_one = 0;
    for (int v : dvals)
        for (int r : drows) {
            const long n = (long)r * kD, n16 = n / 8, sh16 = n16 / kWs;
            int rule = (int)(sh16 / 2688);   /* nb_for_shard (cap 24 >= 8), then the gather's floor of a block a 8,192 words */
            rule = rule < 2 ? 2 : rule > 8 ? 8 : rule;
            int grule = rule;
            const int g = (int)((n16 + 8191) / 8192);
            if (grule < g) grule = g < 16 ? g : 16;
            const bool one = r4d_ar_dg_ts_min(v, n, 32768) == 0;   /* field T: the attention's all-reduce on the one-shot */
            const int nt = r4d_ar_dg_threads(v, n, 1024);
            int onb = (int)(n16 / 1400);                            /* the one-shot's grid: nb_for over the message (cap 24) */
            onb = onb < 4 ? 4 : onb > 24 ? 24 : onb;
            const int akind = one ? 4 : (v % 3 == 0 ? 0 : (r > 32 ? 3 : 2));   /* plain or ARPN (its _w1k op above 32 rows) */
            plan.push_back(Launch{ akind, r, kD, one ? onb : r4d_ar_dg_blocks(v, n, 0, rule, false), one ? 1024 : nt,
                                   R4D_AR8_FORM_LOCKSTEP, 1, -1, 0 });
            plan.push_back(Launch{ 1, r, kD, r4d_ar_dg_blocks(v, n, 0, grule, true), nt, R4D_AR8_FORM_LOCKSTEP, 1, -1, 0 });
            d86 += 2;
            d86_one += one;
        }
    const int nbs[] = { 1, 2, 3, 4, 8, 16 }, nts[] = { 64, 256, 1024 };
    for (int k = 0; k < 96; ++k) {
        Launch L{};
        L.kind = (int)(rng() % 3);
        L.rows = 1 + (int)(rng() % kMaxRows);
        /* every fourth an odd width: words16 % 4 != 0 -> the first shards one word longer than the last */
        L.width = k % 4 == 3 && L.kind == 0 ? kD - 8 * (1 + (int)(rng() % 3)) : kD;   /* ARPN / gather: 5120 (the op's n) */
        L.nb = nbs[rng() % 6];
        L.nt = nts[rng() % 3];
        L.form = k % 3 == 1 && L.kind != 1 ? R4D_AR8_FORM_XPUSH : R4D_AR8_FORM_LOCKSTEP;
        L.inplace = (int)(rng() % 2);
        L.slow = rng() % 2 == 0 ? (int)(rng() % kWs) : -1;
        L.slow_us = 2000 + (int)(rng() % 12000);
        plan.push_back(L);
    }
    for (Launch& L : plan)   /* a word a rank at least; odd widths keep whole 16-byte words */
        if ((long)L.rows * L.width / 8 < kWs) L.rows = 1;
    void* m = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { std::printf("FAIL ds41ar2s: no shared memory\n"); return 1; }
    Shared* S = (Shared*)m;
    std::memset(S, 0, sizeof(Shared));
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid[kWs];
    for (int r = 0; r < kWs; ++r) {
        pid[r] = fork();
        if (pid[r] == 0) {
            alarm(600);   /* a handshake that never completes traps first (R4D_AR_SPIN_MAX); this ends the rest */
            _exit(rank_main(S, r, plan, seed, slow_on));
        }
    }
    int st[kWs];
    for (int r = 0; r < kWs; ++r) {
        st[r] = -1;
        if (pid[r] > 0) waitpid(pid[r], &st[r], 0);
    }
    Res t{};
    std::string ex, first;
    bool up = true;
    for (int r = 0; r < kWs; ++r) {
        const Res& x = S->res[r];
        t.launches += x.launches; t.gathers += x.gathers; t.words += x.words; t.bad_out += x.bad_out; t.bad_guard += x.bad_guard;
        t.bad_b0 += x.bad_b0; t.bad_b1 += x.bad_b1; t.ctl_k2 += x.ctl_k2; t.ctl_par += x.ctl_par; t.ctl_runs += x.ctl_runs;
        t.bad_ctr += x.bad_ctr; t.stalls += x.stalls; t.ahead += x.ahead; t.exposed += x.exposed; t.exposed_hit += x.exposed_hit;
        t.arpn += x.arpn; t.arpn_rc += x.arpn_rc; t.arpn_bad += x.arpn_bad; t.arpn_ctl_par += x.arpn_ctl_par;
        t.arpn_ctl_asm += x.arpn_ctl_asm; t.arpn_w1k += x.arpn_w1k;
        const bool ok = pid[r] > 0 && WIFEXITED(st[r]) && WEXITSTATUS(st[r]) == 0 && x.done;
        up = up && ok;
        if (!ok) ex += " rank " + std::to_string(r) + (pid[r] <= 0 ? " not started" : WIFSIGNALED(st[r]) ? " killed by signal " +
                       std::to_string(WTERMSIG(st[r])) : " exit " + std::to_string(WEXITSTATUS(st[r])));
        if (first.empty() && x.first[0]) first = x.first;
    }
    int cases = 0, fails = 0;
    auto check = [&](bool ok, const std::string& what) {
        ++cases;
        if (!ok) ++fails;
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    };
    check(up, "four ranks ran every launch and exited 0" + ex);
    check(t.bad_out == 0 && t.bad_guard == 0,
          "out = the fp32 ascending-rank fold rounded once (the gather's: of the four unfused moe_gather partials), every rank, "
          "every launch (" + std::to_string(t.launches) + " launches, " + std::to_string(t.gathers) + " of them the MoE gather's, " + std::to_string(t.words) + " words; " + std::to_string(t.bad_out) + " differ, " +
          std::to_string(t.bad_guard) + " guard words hit)");
    check(t.bad_b0 == 0, "region B at the launch's parity + own shard = out, right after the launch (" +
                         std::to_string(t.stalls) + " reads after a stall, in " + std::to_string(t.ahead) +
                         " of them all three peers inside the next launch; " +
                         std::to_string(t.bad_b0) + " differ)");
    check(t.bad_b1 == 0, "the same read after this rank's NEXT launch: unchanged wherever launch k + 2's first hop cannot "
                         "reach region B (" + std::to_string(t.bad_b1) + " words differ)");
    /* measured, not a pass / fail: how often a reader issued AFTER its rank's next launch is overwritten (lever ARPN:
     * the reader must finish before this rank's next launch on the instance, not merely before launch k + 2) */
    std::printf("     reads after the next launch where k + 2's first hop CAN reach region B (k + 2 carries a longer shard): "
                "%lld, overwritten in %lld\n", t.exposed, t.exposed_hit);
    check(t.ctl_runs > 0 && t.ctl_k2 == t.ctl_runs,
          "control: the read after the instance's launch k + 2 differs wherever k + 2 wrote those words (" + std::to_string(t.ctl_k2) + " of " +
          std::to_string(t.ctl_runs) + ")");
    long long after_ts = 0;   /* launches k + 1 whose launch k left a region B to read (tp8 loop D86: a one-shot leaves none) */
    for (size_t i = 1; i < plan.size(); ++i) after_ts += plan[i - 1].kind != 4;
    check(t.ctl_par > 0 && t.ctl_par == (long long)kWs * after_ts,
          "control: the read at the parity counter's value after launch k + 1 differs in every case (" +
          std::to_string(t.ctl_par) + " of " + std::to_string((long long)kWs * after_ts) + ")");
    check(t.arpn > 0 && t.arpn_w1k > 0 && t.arpn_rc == 0 && t.arpn_bad == 0,
          "lever ARPN: the two-shot without its assemble + the reader (pcn_vec_rd_kernel): x = the fold (above) and out / xc / y = "
          "the stock mhc_post_collapse_rmsnorm over the fold byte for byte (" + std::to_string(t.arpn) + " rank launches; " +
          std::to_string(t.arpn_bad) + " words differ, " + std::to_string(t.arpn_rc) + " refused; tp8 loop W51c: " +
          std::to_string(t.arpn_w1k) + " of them the _w1k op's reader at 33..64 rows vs the stock op in <= 32-row pieces)");
    check(t.arpn > 0 && t.arpn_ctl_par == t.arpn && t.arpn_ctl_asm == t.arpn,
          "lever ARPN controls: the reader at the other parity differs (" + std::to_string(t.arpn_ctl_par) + " of " +
          std::to_string(t.arpn) + "), out before the reader differs from the fold (" + std::to_string(t.arpn_ctl_asm) + ")");
    check(t.bad_ctr == 0, "counters + flags: parity words = launches, handshake word b = launches holding block b, flags 2x (" +
                          std::to_string(t.bad_ctr) + " wrong)");
    check(dg_fails == 0 && d86 > 0 && d86_one > 0,
          "tp8 loop D86: the decision functions (" + std::to_string(dg_cases) + " cases) and the kernels at five ar_xpush values' "
          "grids / forms (" + std::to_string(d86) + " launches, " + std::to_string(d86_one) + " of them the one-shot by T) -- their "
          "bytes in the two checks above");
    if (!first.empty()) std::printf("     first: %s\n", first.c_str());
    std::printf("ds41ar2s: %d of %d checks pass\n", cases - fails, cases);
    munmap(m, sizeof(Shared));
    return fails ? 1 : 0;
}
