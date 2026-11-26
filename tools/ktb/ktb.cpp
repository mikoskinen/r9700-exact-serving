/* ktb (kernel-team-1126 measurement harness, 26.11.2026) = dbench-i8 (kit/r242, d651bfc9 source) + the W4A8 INT4 bench kernel
 * (forms W4mMnNwW[xMODE]) on the same rows / routing / stages, + a pass timing with events only at pass edges (KTR lines).
 * Was: dbench-i8 (DRAFTER round 242, 26.11.2026): dbench-mxj + forms i8 / i8pT[s] / i8jT[s] (the iu8 twin of moe_gemm_mxfp4a8's P64
 * form: E2M1 x 2 as exact int8, activations int8 a (row, 128) by r4d_quant_act_i8, v_wmma_i32_16x16x16_iu8), a host check of
 * the iu8 outputs against the device-quantised operands (--i8check), and a real-activation chain error (--xreal X --ridx IDX:
 * layer L's MoE input rows + top-6 ids; --wfile-whole: the release's 96 whole experts of that layer): stage 0's gate_up ->
 * SwiGLU (limit 10) -> down per form, pooled rms rel vs the stock (xm, bf16 activations) chain.
 * Was: dbench-a8 (MXFP4 TP8 (b), 26.11.2026): dbench at ds41-drafter b0223e09 + --model ep (DeepSeek's trunk experts WHOLE on an
 * EP rank: 96 of 384 a rank, top 6, gate_up 4608 x 5120 in two parts, down 5120 x 2304; --ep-rank R takes the routing records'
 * experts [96 R, 96 R + 96)), the a8 arm's `parts` as the engine declares it, forms mx7 (drafter_mx 7) and the a8 arm at pinned
 * moe_gemm_mxfp4a8 forms (pTILE[s]: P64 tile, s = LDS output; a8x expert-major; a8p pipelined prefill; a8r row groups), each
 * byte-compared with the first a8 arm (the rule). Was:
 * dbench (DRAFTER track, tp8 loop 18.11.2026) -- one card, the DSpark drafter's routed MXFP4 experts as one drafter pass
 * runs them: 3 stages x (gate_up 4608 x 5120 by token rows, down 5120 x 2304 by sorted rows), 32 experts a rank, top 3
 * of 128, `tokens` = 5 rows a sequence (engine_draft.cpp block_shape: DSpark proposes its whole block of 5). The calls
 * go through libr4d's own entries (moe_gemm_ggml type=mxfp4: r4d_rad_moe_gemm_mxfp4_gemv / _tiled, compiled from the
 * branch's r4d_ds41_mxfp4.hip / r4d_ds41_mxfp4_mr.hip with the plugin's flags), the stock path (drafter_mx off) vs the
 * drafter_mx rule vs pinned forms, every output byte-compared with the stock path's.
 *
 * Timing as the engine streams them: each stage's experts are their own weights (3 x 601 MB a rank), the 6 calls of a pass
 * issued back to back on one stream with an event between calls, `iters` passes; a call's time is its event interval
 * (median over the passes), the pass the sum. 1.8 GB a pass >> the 64 MB MALL, so every call reads its experts from DRAM.
 *
 * Routing: --route synth (default; r4d_selftest's mx_route, the 10.11. drkbench form: a sequence's rows draw 7 in 10 of
 * their experts from a pool of 6 of its own) or --route FILE, an R4D_MXDUMP capture (40 ints a record: n_expert, tokens,
 * T, off[0 .. n_expert]); a record's counts are kept and its slots assigned round robin over the tokens.
 *
 * usage: dbench [--tokens 40,80] [--iters 30] [--forms stock,rule,s1m8,...] [--route synth|FILE] [--rec-stride N]
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rad_abi.h"

/* r4d_emit.h's dispatch log (r4d_rows.cpp in the plugin). */
const void** r4d_dispatch_log = nullptr;
int r4d_dispatch_cap = 0;
int r4d_dispatch_n = 0;

extern "C" int r4d_rad_moe_gemm_mxfp4_gemv(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_moe_gemm_mxfp4_tiled(const RadArgs* a, RadStream s);
extern "C" void r4d_mx_mr_pin(int on, int h, int r, int mt, int wn, int grid);
extern "C" const char* r4d_mx_mr_last();
extern "C" void r4d_mx_mr_cap(int tokens);
extern "C" void r4d_mx_gemv_order(int on);
extern "C" void r4d_mx_wm_slab(int bytes);
void r4d_mx_mr_set(int on);
/* The a8 arms (COORDINATOR 19:52): libr4d's moe_gemm_mxfp4a8 (r4d_moe_mxfp4.hip body(): canonical planes, E2M1 codes as exact
 * E4M3 bytes, fp8 WMMA, the E8M0 and the activation scales folded in f32 a 32-group) on activations quantised by
 * r4d_quant_act_fp8 (E4M3, an f32 scale a (row, 128 of K)). Speed and value movement only: not the stock bytes. */
extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream stream);
extern "C" void r4d_moe_mxfp4_pin_form(int form, int tile, int stage_out);
extern "C" void r4d_moe_mxfp4_dj(int on);   /* DRAFTER lever MXJ: the live-jobs grid in the rule */
static int g_ep = 0, g_ep_rank = 0;   /* --model ep: records of 384 experts, this rank's 96 */
/* --hostmap F (MXFP4 TP8 (b) HOSTMAP): a seeded random F of each stage's experts (both projections, both weight forms: the 17-byte
 * blocks and the canonical planes) in pinned host memory the card reads in place (hipHostMalloc mapped + coherent = fine-grained,
 * as the engine's host pool locks its range to the fine-grained pool), the rest in VRAM; the pointer tables name either. */
static double g_hm = 0;
static uint64_t g_hm_seed = 0x484d;
static std::vector<std::vector<char>> g_hsel;   /* [stage][expert] host-mapped */
static void* hm_alloc(size_t n, void** dev) {
    void* p = nullptr;
    if (hipHostMalloc(&p, n, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess || !p) { std::fprintf(stderr, "hipHostMalloc %zu failed\n", n); std::exit(2); }
    if (hipHostGetDevicePointer(dev, p, 0) != hipSuccess) { std::fprintf(stderr, "hipHostGetDevicePointer failed\n"); std::exit(2); }
    return p;
}
extern "C" int r4d_quant_act_fp8(long a, long q, long s, int M, int K, int x_ld, int q_ld, int s_ld, long stream);
static int g_a8 = 0;   /* 0 off; 1 quant + a8 GEMM; 2 a8 GEMM only (activations quantised before); 3 quant only */
extern "C" int r4d_quant_act_i8(long a, long q, long s, int M, int K, int x_ld, int q_ld, int s_ld, long stream);
static int g_i8 = 0;   /* round 242: the a8 arms at int8 activations (the iu8 twin) */
extern "C" void r4d_moe_mxfp4_i8form(int form);
/* kt-mxf-1126: the MXF form (libr4d/r4d_moe_mxf.hip): the release bytes re-laid in WMMA fragment order, no LDS operands, no
 * barrier in the K loop, fp8 WMMA with weights as A, the served fp8 activations carried a 128. Forms: "mxf" (the height rule)
 * and "F<ttmax>n<nw>p<pf>[l][x<mode>]" pinned (l = temporal weight loads; default nontemporal). */
extern "C" int r4d_mxf_pack(const void* codes, const void* e8, int N, int K, void* out, void* scratch, int db3, long stream);
extern "C" size_t r4d_mxf_bytes(int N, int K, int db3);
extern "C" int r4d_mxf_items(const int* off, int nE, int RB, int* items, int cap, long stream);
extern "C" int r4d_mxf_items_cap(int nE, int TR, int RB);
extern "C" int r4d_mxf_gemm(const void* A, const float* As, long lda, int sld, const void* const* W, const int* sorted, const int* off,
                            const int* items, int cap, void* Y, long ldy, int N0, int N1, int K0, int K1, int topk, int gather, int parts,
                            int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, long stream);
extern "C" int r4d_mxf_subtest(void);
/* kt-mxf2-1126 (round 2): r4d_mxf_gemm2 (fuse / waves), the quant + items launch, the served swiglu_clamped_quant (bench copy) */
extern "C" int r4d_mxf_gemm2(const void* A, const float* As, long lda, int sld, const void* const* W, const int* sorted, const int* off,
                             const int* items, int cap, void* Y, long ldy, int N0, int N1, int K0, int K1, int topk, int gather, int parts,
                             int ttmax, int nw, int pf, int wpol, int xpf, int mode, int db3, int epi, int fuse, int waves, void* Hq, float* Hs,
                             long ldq, int sldq, float limit, long stream);
extern "C" int r4d_mxf_quant_items(const void* x, void* q, float* s, int M, int K, const int* off, int nE, int RB, int* items, int cap, long stream);
extern "C" int r4d_mxf_chain_dec(const void* x, int M, int K, void* aq, float* as, const void* const* Wg, const void* const* Wd, const int* sorted,
                                 const int* off, int nE, int topk, int* items, int cap, void* Hq, float* Hs, long ldq, int sldq, void* Y, long ldy,
                                 int N0g, int N1g, int K0d, int K1d, int Nd, int db3, float limit, int* sync, int epoch, long stream);
extern "C" int r4d_mxf_swq_ref(const void* gu, long gp, int M, int n, void* q, long qp, float* s, long sp, float limit, long stream);
/* round 2 forms "mxg[d][Q][S][B][x<mode>]": the round-2 rule -- d 3-bit d plane; by default the quant + items launch, the fused
 * SwiGLU + quant gate_up epilogue (decode: 8 waves x 1 gate + 1 up tile; prefill: 4 waves x 2 + 2) and 128-row items at prefill;
 * Q / S / B switch one of them off. --swq: the unfused fp8 chains (a8, a8j, mxf*, mxg..S) run the served swiglu_clamped_quant on
 * their own gate_up output as the down call's quantiser (the engine's op) instead of quantising random bf16 rows. */
static int g_r2 = 0, g_r2_qi = 1, g_r2_fuse = 1, g_r2_big = 1, g_swq = 0, g_r2_w8 = 0, g_r2_xl = 0, g_r2_bm = 0, g_r2_chain = 0, g_r2_xc = 0, g_r2_d8 = 0;
static int g_r2_chain_max = 192;   /* the one-launch decode chain up to this many routed rows (ETP: 32 tokens; above it the two-launch form wins, r2-dec-c3) */   /* C: decode chain in one launch; X: its device-scope loads */
static void* g_mxftab3m[12][2];   /* round 2: the 3-bit d plane with bundle-major code records */   /* W: the prefill fused gate_up on 8 waves x 2 tiles */
static const float kSwigluLimit = 10.0f;   /* DeepSeek V4.1 swiglu_limit (deepseek41.cpp default 10) */
static int g_mxf = 0, g_mxf_rule = 0, g_mxf_tt = 4, g_mxf_nw = 2, g_mxf_pf = 2, g_mxf_pol = 0, g_mxf_xpf = 1, g_mxf_mode = 0;
static int g_mxf_tt_pf = 4, g_mxf_nw_pf = 4, g_mxf_pf_pf = 2, g_mxf_pol_pf = 0, g_mxf_xpf_pf = 0;   /* the rule's prefill-height form
                                                                        * (F4n4p2ls: 4x4 tiles, temporal weights, activations at the bundle start) */
static int g_mxf_tt_dec = 4, g_mxf_nw_dec = 2, g_mxf_pf_dec = 2, g_mxf_pol_dec = 1, g_mxf_xpf_dec = 1;   /* the rule's decode-height form
                                                                        * (F4n2p2: 4x2 tiles, nontemporal weights); both TTMAX 4: same bits */
static int g_mxf_dec_rows = 2;   /* the rule: the decode form while routed rows <= this x experts a rank (ETP: <= 128 tokens) */
static void* g_mxftab[12][2];   /* [stage][proj] device table of kE MXF record pointers (8-bit d plane) */
static void* g_mxftab3[12][2];  /* the same with the 3-bit d plane (forms with d) */
static int g_mxf_db3 = 0, g_mxf_epi = 0;
static int g_xh = 0;   /* --xh: cross-height rule B (stage 0 rows by slot id vs the first height's; needs --xreal) */
static int g_mxfchk = 0;   /* --mxfcheck: host double reference on the device-quantised fp8 rows (stage 0 sample) */
static int g_whole = 0;
static float g_warm_ms = 0;   /* kernel-team --warm-ms */   /* --wfile-whole: the file holds 96 WHOLE experts (W 2304) */
/* verifier r2 (branch kt-v2-1126): --stress N: after a form's timing at <= 128 tokens, N more passes with a device byte compare of
 * every call's live output rows against its first (correctness-pass) output after each call; --stress-share: every stage's
 * one-launch chain uses ONE counter buffer (stage 0's) and one process-wide epoch, so consecutive launches on that buffer carry
 * different routings / work lists (as an engine with one buffer would). Kernels unchanged. */
static int g_stress = 0, g_stress_share = 0;
static int* g_sync_shared = nullptr;
static int g_epoch_shared = 0;
__global__ void v2_cmp_kernel(const uint4* a, const uint4* b, size_t n, unsigned long long* bad) {
    unsigned long long c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 x = a[i], y = b[i];
        c += (x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w) ? 1ull : 0ull;
    }
    if (c) atomicAdd(bad, c);
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)
#include "w4part.inc"

static uint16_t h_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static RadTensor T(void* d, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t; std::memset(&t, 0, sizeof(t));
    t.data = d; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t acc = 1;
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
    return t;
}
static RadParam PI(const char* k, long long v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
static RadParam PS(const char* k, const char* v) { RadParam p; std::memset(&p, 0, sizeof(p)); p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* ---- routing */
struct Route { std::vector<int32_t> sorted, off; int64_t live = 0, experts = 0, rmax = 0; };
static constexpr int64_t kEG = 128;
/* experts a rank and top-k: the drafter's 32 of 128 / 3 (default) or, --model main, the main model's TP4 rank: all 384 / 6 */
static int64_t kE = 32, kTopK = 3;

static int g_pool = 6, g_pin10 = 7;   /* --pool / --pin10: a sequence's expert pool and the tenths of picks drawn from it */
static Route route_synth(int64_t tokens, int rank, uint64_t seed) {
    uint64_t rs = seed;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    std::vector<std::vector<int32_t>> by((size_t)kEG);
    std::vector<int32_t> pool((size_t)g_pool);
    for (int64_t t = 0; t < tokens; ++t) {
        if (t % 5 == 0)
            for (auto& p : pool) p = (int32_t)(rnd() % kEG);
        int32_t pick[3] = { -1, -1, -1 };
        for (int j = 0; j < kTopK; ++j) {
            int32_t e; int guard = 0;
            do { e = ((int)(rnd() % 10) < g_pin10) ? pool[(size_t)(rnd() % pool.size())] : (int32_t)(rnd() % kEG); }
            while ((e == pick[0] || e == pick[1] || e == pick[2]) && ++guard < 64);
            pick[j] = e;
            by[(size_t)e].push_back((int32_t)(t * kTopK + j));
        }
    }
    Route r; r.off.assign((size_t)(kE + 1), 0);
    for (int64_t e = 0; e < kE; ++e) {
        const auto& v = by[(size_t)(rank * kE + e)];
        r.off[(size_t)(e + 1)] = r.off[(size_t)e] + (int32_t)v.size();
        r.sorted.insert(r.sorted.end(), v.begin(), v.end());
        r.experts += !v.empty();
        r.rmax = std::max<int64_t>(r.rmax, (int64_t)v.size());
    }
    r.live = (int64_t)r.sorted.size();
    r.sorted.resize((size_t)(tokens * kTopK), -1);
    return r;
}

/* An R4D_MXDUMP record's counts: off[0..n] of this rank's experts; slots assigned so that expert e's k-th row is token
 * (c + k) mod tokens with distinct tokens an expert (round robin start c over the experts). */
static Route route_counts(const std::vector<int32_t>& off, int64_t tokens) {
    Route r; r.off = off;
    int64_t c = 0;
    for (int64_t e = 0; e + 1 < (int64_t)off.size(); ++e) {
        const int64_t n = off[(size_t)e + 1] - off[(size_t)e];
        for (int64_t k = 0; k < n; ++k) r.sorted.push_back((int32_t)(((c + k) % tokens) * kTopK + (e % kTopK)));
        c += n;
        r.experts += n > 0;
        r.rmax = std::max(r.rmax, n);
    }
    r.live = (int64_t)r.sorted.size();
    r.sorted.resize((size_t)(tokens * kTopK), -1);
    return r;
}

static int g_rec_start = 0;   /* --rec-start: the first matching record taken (then every `stride`-th) */
static std::vector<std::vector<int32_t>> read_records(const char* path, int64_t tokens, int want, int stride, int64_t ne = -1) {
    if (ne < 0) ne = kE;
    std::vector<std::vector<int32_t>> out;
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(2); }
    int32_t r[40];
    long long idx = 0;
    while (std::fread(r, 4, 40, f) == 40 && (int)out.size() < want) {
        if (r[0] == (int32_t)ne && r[1] == tokens) {
            if (idx >= g_rec_start && (idx - g_rec_start) % stride == 0) out.emplace_back(r + 3, r + 3 + ne + 1);
            ++idx;
        }
    }
    std::fclose(f);
    return out;
}

/* ---- weights: random MXFP4 blocks, exponents near 127 */
static void mx_blocks(std::vector<uint8_t>& w, int64_t rows, int64_t K, uint64_t seed) {
    uint64_t rs = seed;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    const int64_t nb = K / 32;
    w.resize((size_t)(rows * nb * 17));
    for (int64_t b = 0; b < rows * nb; ++b) {
        uint8_t* p = w.data() + b * 17;
        p[0] = (uint8_t)(118 + rnd() % 14);
        for (int i = 1; i < 17; ++i) p[i] = (uint8_t)rnd();
    }
}

struct Proj { const char* name; int64_t N, K; bool sorted_rows; };
static Proj kProj[2] = { { "gate_up", 4608, 5120, false }, { "down", 5120, 2304, true } };
/* --model main (COORDINATOR 19:47): the main model's routed experts at one TP4 rank, a uniform width W of 2304 (default 576:
 * the average of the served 640 / 512 split, the same bytes): gate_up 2W x 5120, down 5120 x W, 384 experts, top 6. */
static void set_main(int64_t W) { kE = 384; kTopK = 6; kProj[0].N = 2 * W; kProj[1].K = W; }
/* --model dtp: the drafter's experts tensor-parallel instead of expert-parallel -- every rank holds a W-wide slice (default 576 =
 * 2304 / 4) of all 128 experts: gate_up 2W x 5120, down 5120 x W, top 3. */
static void set_dtp(int64_t W) { kE = 128; kTopK = 3; kProj[0].N = 2 * W; kProj[1].K = W; }
static void set_ep() { kE = 96; kTopK = 6; kProj[0].N = 4608; kProj[1].K = 2304; g_ep = 1; }
/* --model etp (MXFP4 TP8 (b2)): DeepSeek's ETP=1 rank -- all 384 experts as parity-class width slices (ds41_etp.h etp_slice: 18
 * 128-blocks, the even experts' extra blocks on ranks 0-1, the odd ones' on ranks 2-3: ranks 0-1 even 640 / odd 512 wide, ranks 2-3
 * even 512 / odd 640), top 6; gate_up N 2 W_class K 5120 (parts 2), down N 5120 K W_class. a8 forms only (no stock: the 17-byte
 * kernels take one width); weights = the file's own canonical planes (W 512 = a 640 slice's first 512 columns). */
static int g_etp = 0;
static int64_t g_W[2] = { 640, 512 };
static void set_etp(int rank) {
    kE = 384; kTopK = 6; g_etp = 1;
    g_W[0] = rank < 2 ? 640 : 512; g_W[1] = rank < 2 ? 512 : 640;
    const int64_t wm = std::max(g_W[0], g_W[1]);
    kProj[0].N = 2 * wm; kProj[1].K = wm;
}

/* X7's EXL3R4D_ROUTEDUMP records (520 int32: n_expert, rows (= tokens x top_k), off[0 .. n_expert]) of the main model's
 * gate_up launches: records with n_expert == kE and rows == tokens x kTopK, from --rec-start, every stride-th. */
static std::vector<std::vector<int32_t>> read_records_x7(const char* path, int64_t tokens, int want, int stride, int start) {
    std::vector<std::vector<int32_t>> out;
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(2); }
    std::vector<int32_t> r(520);
    long long idx = 0;
    while (std::fread(r.data(), 4, 520, f) == 520 && (int)out.size() < want) {
        if (r[0] == (int32_t)(g_ep ? 384 : kE) && r[1] == tokens * kTopK) {
            if (idx >= start && (idx - start) % stride == 0) {
                if (!g_ep) out.emplace_back(r.begin() + 2, r.begin() + 2 + kE + 1);
                else {
                    std::vector<int32_t> o((size_t)kE + 1, 0);
                    const int32_t b = r[2 + 96 * g_ep_rank];
                    for (int64_t e = 0; e <= kE; ++e) o[(size_t)e] = r[(size_t)(2 + 96 * g_ep_rank + e)] - b;
                    out.push_back(o);
                }
            }
            ++idx;
        }
    }
    std::fclose(f);
    return out;
}

struct Call {          /* one (stage, projection) launch */
    std::vector<RadTensor> ts;
    std::vector<RadParam> ps;
    RadArgs a{};
    bool gemv = false;
    size_t ybytes = 0;
    void* y = nullptr;
    Route rt;
    int p = 0, stage = 0;
    /* a8: quantised activations, the canonical planes' pointer tables (even / odd experts), its own args */
    void *aq = nullptr, *as = nullptr, *w8[2] = { nullptr, nullptr }, *s8[2] = { nullptr, nullptr };
    int64_t AR = 0, K = 0, N = 0;
    std::vector<RadTensor> ts8;
    std::vector<RadParam> ps8;
    RadArgs a8{};
    void* w4work[3] = { nullptr, nullptr, nullptr };   /* kernel-team: W4 work items (expert, first row) at MT 1 / 2 / 4 */
    int w4n[3] = { 0, 0, 0 };
    int* mxitems = nullptr;   /* kt-mxf: the stage's work list (built by its gate_up call, read by its down call) */
    int mxcap16 = 0;
    struct Call* dn = nullptr;   /* round 2: a gate_up call's down call (the fused epilogue writes its aq / as) */
    void* guy = nullptr;         /* round 2: a down call's gate_up output (--swq) */
    struct Call* gup = nullptr;  /* round 2: a down call's gate_up call (the one-launch decode chain) */
    int* mxsync = nullptr;       /* round 2: the chain's device counters (a stage; zero between launches) */
    int mxepoch = 0;             /* round 2: the chain's launch epoch (a stage) */
    /* round 2: the down call's quantiser -- --swq: the served swiglu_clamped_quant on this stage's gate_up output; else the bench's
     * stand-in (r4d_quant_act_fp8 on this call's bf16 rows) */
    int quant_down(hipStream_t s) {
        if (g_swq && guy) return r4d_mxf_swq_ref(guy, (long)kProj[0].N, (int)AR, (int)K, aq, (long)K, (float*)as, (long)(K / 128), kSwigluLimit, (long)(uintptr_t)s);
        return r4d_quant_act_fp8((long)(uintptr_t)ts[0].data, (long)(uintptr_t)aq, (long)(uintptr_t)as, (int)AR, (int)K, 0, 0, 0, (long)(uintptr_t)s);
    }
    int launch(hipStream_t s) {
        if (g_mxf && g_r2) {   /* round 2 rule */
            const int64_t TR = (int64_t)rt.sorted.size();
            const bool dec = TR <= (int64_t)g_mxf_dec_rows * kE;
            int tt = 4, nw = 4, pf = 2, pol = 0, xpf = 0, waves = 4;
            if (dec) { tt = 4; nw = 2; pol = 1; xpf = 1; }
            else if (g_r2_big) tt = 8;
            const int RB = 16 * tt, cap = r4d_mxf_items_cap((int)kE, (int)TR, RB);
            if (dec && g_r2_chain && g_r2_fuse && g_etp && TR <= (int64_t)g_r2_chain_max) {   /* the whole decode chain in the down call's one launch; the gate_up call is empty */
                if (p == 0) return 0;
                Call& g = *gup;
                return r4d_mxf_chain_dec(g.ts[0].data, (int)g.AR, (int)g.K, g.aq, (float*)g.as, (const void* const*)(g_r2_bm ? g_mxftab3m : g_mxf_db3 ? g_mxftab3 : g_mxftab)[stage][0],
                                         (const void* const*)(g_r2_bm ? g_mxftab3m : g_mxf_db3 ? g_mxftab3 : g_mxftab)[stage][1], (const int*)ts[2].data, (const int*)ts[3].data,
                                         (int)kE, (int)kTopK, g.mxitems, cap, aq, (float*)as, (long)K, (int)(K / 128), ts[4].data, (long)N,
                                         (int)(2 * g_W[0]), (int)(2 * g_W[1]), (int)g_W[0], (int)g_W[1], (int)N, g_mxf_db3 | (g_r2_bm ? 2 : 0) | (g_r2_xc ? 4 : 0), kSwigluLimit,
                                         (g_stress_share && g_sync_shared) ? g_sync_shared : g.mxsync,
                                         (g_stress_share && g_sync_shared) ? ++g_epoch_shared : ++g.mxepoch, (long)(uintptr_t)s);
            }
            const bool fz = g_r2_fuse && p == 0;
            if (p == 0) {
                if (g_r2_qi) { const int r = r4d_mxf_quant_items(ts[0].data, aq, (float*)as, (int)AR, (int)K, (const int*)ts[3].data, (int)kE, RB, mxitems, mxcap16, (long)(uintptr_t)s); if (r) return r; }
                else {
                    int r = r4d_quant_act_fp8((long)(uintptr_t)ts[0].data, (long)(uintptr_t)aq, (long)(uintptr_t)as, (int)AR, (int)K, 0, 0, 0, (long)(uintptr_t)s);
                    if (r) return r;
                    r = r4d_mxf_items((const int*)ts[3].data, (int)kE, RB, mxitems, mxcap16, (long)(uintptr_t)s); if (r) return r;
                }
            } else if (!g_r2_fuse) { const int r = quant_down(s); if (r) return r; }
            if (fz) { waves = (dec || g_r2_w8) ? 8 : 4; nw = (dec || g_r2_w8) ? 2 : 4; }
            if (!dec && g_r2_xl) waves |= 256;
            if (dec && p == 1 && g_r2_d8) waves = 8;
            const int N0 = (int)(g_etp ? (p == 0 ? 2 * g_W[0] : N) : N), N1 = (int)(g_etp ? (p == 0 ? 2 * g_W[1] : N) : N);
            const int K0 = (int)(g_etp ? (p == 0 ? K : g_W[0]) : K), K1 = (int)(g_etp ? (p == 0 ? K : g_W[1]) : K);
            return r4d_mxf_gemm2(aq, (const float*)as, (long)K, (int)(K / 128), (const void* const*)(g_r2_bm ? g_mxftab3m : g_mxf_db3 ? g_mxftab3 : g_mxftab)[stage][p], (const int*)ts[2].data,
                                 (const int*)ts[3].data, mxitems, cap, ts[4].data, (long)N, N0, N1, K0, K1, (int)kTopK, p == 0 ? 1 : 0, p == 0 ? 2 : 1,
                                 tt, nw, pf, pol, xpf, g_mxf_mode, g_mxf_db3 | (g_r2_bm ? 2 : 0), 0, fz ? 1 : 0, waves, fz ? dn->aq : nullptr, fz ? (float*)dn->as : nullptr,
                                 fz ? (long)dn->K : 0L, fz ? (int)(dn->K / 128) : 0, kSwigluLimit, (long)(uintptr_t)s);
        }
        if (g_mxf) {   /* kt-mxf: the served fp8 quantiser (unchanged) + the work list (gate_up) + the MXF GEMM */
            const int rc = p == 1 ? quant_down(s) : r4d_quant_act_fp8((long)(uintptr_t)ts[0].data, (long)(uintptr_t)aq, (long)(uintptr_t)as, (int)AR, (int)K, 0, 0, 0,
                                             (long)(uintptr_t)s);
            if (rc) return rc;
            const int64_t TR = (int64_t)rt.sorted.size();
            int tt = g_mxf_tt, nw = g_mxf_nw, pf = g_mxf_pf, pol = g_mxf_pol, xpf = g_mxf_xpf;
            if (g_mxf_rule) {
                if (TR <= (int64_t)g_mxf_dec_rows * kE) { tt = g_mxf_tt_dec; nw = g_mxf_nw_dec; pf = g_mxf_pf_dec; pol = g_mxf_pol_dec; xpf = g_mxf_xpf_dec; }
                else { tt = g_mxf_tt_pf; nw = g_mxf_nw_pf; pf = g_mxf_pf_pf; pol = g_mxf_pol_pf; xpf = g_mxf_xpf_pf; }
            }
            const int RB = 16 * tt, cap = r4d_mxf_items_cap((int)kE, (int)TR, RB);
            if (p == 0) { const int r = r4d_mxf_items((const int*)ts[3].data, (int)kE, RB, mxitems, mxcap16, (long)(uintptr_t)s); if (r) return r; }
            const int N0 = (int)(g_etp ? (p == 0 ? 2 * g_W[0] : N) : N), N1 = (int)(g_etp ? (p == 0 ? 2 * g_W[1] : N) : N);
            const int K0 = (int)(g_etp ? (p == 0 ? K : g_W[0]) : K), K1 = (int)(g_etp ? (p == 0 ? K : g_W[1]) : K);
            return r4d_mxf_gemm(aq, (const float*)as, (long)K, (int)(K / 128), (const void* const*)(g_mxf_db3 ? g_mxftab3 : g_mxftab)[stage][p], (const int*)ts[2].data,
                                (const int*)ts[3].data, mxitems, cap, ts[4].data, (long)N, N0, N1, K0, K1, (int)kTopK, p == 0 ? 1 : 0, p == 0 ? 2 : 1,
                                tt, nw, pf, pol, xpf, g_mxf_mode, g_mxf_db3, g_mxf_epi, (long)(uintptr_t)s);
        }
        if (g_w4) {   /* kernel-team: the W4A8 INT4 form -- per-row int8 quant (one launch) + the grouped iu8 kernel */
            hipLaunchKernelGGL(kt_quant_i8, dim3((unsigned)AR), dim3(128), 0, s, (const uint16_t*)ts[0].data, (int8_t*)aq, (float*)as, (int)K);
            const int mi = g_w4_mt == 1 ? 0 : g_w4_mt == 2 ? 1 : 2;
            const int64_t Nmax = N, cols = g_w4_wv * g_w4_npw;
            const int N0 = (int)(p == 0 ? 2 * g_W[0] : N), N1 = (int)(p == 0 ? 2 * g_W[1] : N);
            const int K0 = (int)(p == 0 ? K : g_W[0]), K1 = (int)(p == 0 ? K : g_W[1]);
            if (!w4n[mi]) return 0;
            dim3 grid((unsigned)((Nmax / 16 + cols - 1) / cols), (unsigned)w4n[mi]), block((unsigned)(32 * g_w4_wv));
            hipLaunchKernelGGL(kt_w4_pick(g_w4_mt, g_w4_npw, g_w4_mode), grid, block, 0, s, (const int8_t*)aq, (const float*)as,
                               (const kt_u4v* const*)g_w4tab[stage][p], (const float* const*)g_w4stab[stage][p], (const int*)ts[2].data,
                               (const int*)ts[3].data, (const int2*)w4work[mi], (uint16_t*)ts[4].data, (int)K, (int)Nmax, N0, N1, K0, K1,
                               (int)kTopK, p == 0 ? 1 : 0);
            return 0;
        }
        if (g_a8) {
            if (g_a8 != 2) {
                const int rc = (p == 1 && g_swq && !g_i8) ? quant_down(s) : (g_i8 ? r4d_quant_act_i8 : r4d_quant_act_fp8)((long)(uintptr_t)ts[0].data, (long)(uintptr_t)aq,
                                                 (long)(uintptr_t)as, (int)AR, (int)K, 0, 0, 0, (long)(uintptr_t)s);
                if (rc) return rc;
            }
            if (g_a8 == 3) return 0;
            const int64_t TR = (int64_t)rt.sorted.size();
            const int64_t N0 = g_etp ? (p == 0 ? 2 * g_W[0] : N) : N, K0 = g_etp ? (p == 0 ? K : g_W[0]) : K;
            const int64_t N1 = g_etp ? (p == 0 ? 2 * g_W[1] : N) : N, K1 = g_etp ? (p == 0 ? K : g_W[1]) : K;
            ts8 = { T(aq, g_i8 ? RAD_I8 : RAD_F8E4M3, { AR, K }), T(as, RAD_F32, { AR, K / 128 }), T(w8[0], RAD_FP4E2M1, { (kE + 1) / 2, N0, K0 }),
                    T(s8[0], RAD_U8, { (kE + 1) / 2, N0, K0 / 32 }), T(ts[2].data, RAD_I32, { TR }), T(ts[3].data, RAD_I32, { kE + 1 }),
                    T(w8[1], RAD_FP4E2M1, { kE / 2, N1, K1 }), T(s8[1], RAD_U8, { kE / 2, N1, K1 / 32 }), T(ts[4].data, RAD_BF16, { TR, N }) };
            ts8[2].stride[0] = 0; ts8[3].stride[0] = 0; ts8[6].stride[0] = 0; ts8[7].stride[0] = 0;   /* pointer tables */
            a8.t = ts8.data(); a8.n_t = (int)ts8.size(); a8.p = ps8.data(); a8.n_p = (int)ps8.size(); a8.world_size = 1;
            return r4d_rad_moe_mxfp4(&a8, (RadStream)s);
        }
        return gemv ? r4d_rad_moe_gemm_mxfp4_gemv(&a, (RadStream)s) : r4d_rad_moe_gemm_mxfp4_tiled(&a, (RadStream)s);
    }
};

struct Form { std::string name; int on, h, r, mt, wn, grid; };

/* ---- round 242: the canonical planes' device pointers (stage, projection, class) for the host check, real activations */
static std::vector<void*> g_w8p[12][2][2], g_s8p[12][2][2];
static int g_i8check = 0;
static std::vector<uint16_t> g_xreal;   /* --xreal: bf16 [rows][5120] */
static std::vector<int32_t> g_ridx;     /* --ridx: int32 [rows][6] */
static int64_t g_xrows = 0;
static float e2m1v(int c) { static const float t[16] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6 }; return t[c & 15]; }
struct ChkStats { long long n = 0, nbig = 0; double sd = 0, sr = 0, maxrel = 0; };
/* The iu8 call's output against the host formula on the device-quantised int8 activations and the canonical planes, a sample
 * of (live row, column) pairs: y = sum_g 2^(E - 127) x as[row][g / 4] x sum_k q[row][k] x e2m1(code[k]) (double). */
static void check_i8(const struct Call& c, const std::vector<uint8_t>& got, ChkStats* st);

/* ---- value comparison (a rule-B form against the stock bytes) */
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
struct DiffStats { long long n = 0, ndiff = 0; int maxulp = 0; double maxabs = 0, maxref = 0, sdiff = 0, sref = 0, adiff = 0, aref = 0; };
static void diff_stats(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, DiffStats* d, size_t nvals = 0) {
    const uint16_t* x = (const uint16_t*)a.data(); const uint16_t* y = (const uint16_t*)b.data();
    const size_t nv = nvals ? std::min(nvals, a.size() / 2) : a.size() / 2;
    for (size_t i = 0; i < nv; ++i) {
        const float fx = bf2f(x[i]), fy = bf2f(y[i]);
        ++d->n;
        if (x[i] != y[i]) {
            ++d->ndiff;
            auto ord = [](uint16_t v) { return (v & 0x8000) ? -(int)(v & 0x7fff) : (int)v; };
            d->maxulp = std::max(d->maxulp, std::abs(ord(x[i]) - ord(y[i])));
        }
        d->maxabs = std::max(d->maxabs, (double)std::fabs(fx - fy));
        d->maxref = std::max(d->maxref, (double)std::fabs(fx));
        d->sdiff += (double)(fx - fy) * (fx - fy); d->sref += (double)fx * fx;
        d->adiff += std::fabs((double)fx - fy); d->aref += std::fabs((double)fx);
    }
}

/* ---- rule B: the form against itself -- (1) the same call again, (2) each expert's rows reversed (every row in another
 * tile position with other co-rows; for down the activation rows move with their slots), (3) every 3rd live slot dropped:
 * each surviving row's bytes must equal its row in the first run. */
static int g_rb = 0;
static int rule_b_check(Call& c, hipStream_t s, const std::vector<uint8_t>& y0, long long* rows) {
    const Proj& P = kProj[c.p];
    const int64_t TR = (int64_t)c.rt.sorted.size(), N = P.N, K = P.K;
    const bool asort = P.sorted_rows;
    int fail = 0;
    auto run = [&](const std::vector<int32_t>& so, const std::vector<uint16_t>* xperm, std::vector<uint8_t>& out) {
        void* dso = c.ts[2].data; void* dx = c.ts[0].data;
        void* nso = nullptr; void* nx = nullptr;
        CK(hipMalloc(&nso, (size_t)TR * 4)); CK(hipMemcpy(nso, so.data(), (size_t)TR * 4, hipMemcpyHostToDevice));
        c.ts[2].data = nso;
        if (xperm) { CK(hipMalloc(&nx, xperm->size() * 2)); CK(hipMemcpy(nx, xperm->data(), xperm->size() * 2, hipMemcpyHostToDevice)); c.ts[0].data = nx; }
        c.a.t = c.ts.data();
        CK(hipMemsetAsync(c.y, 0xff, c.ybytes, s));
        c.launch(s); CK(hipStreamSynchronize(s));
        out.resize(c.ybytes); CK(hipMemcpy(out.data(), c.y, c.ybytes, hipMemcpyDeviceToHost));
        c.ts[2].data = dso; c.ts[0].data = dx; c.a.t = c.ts.data();
        hipFree(nso); if (nx) hipFree(nx);
    };
    /* (1) repeat */
    { std::vector<uint8_t> o; run(c.rt.sorted, nullptr, o); if (o != y0) ++fail; *rows += TR; }
    /* the permutation: reversed within each expert's live rows */
    std::vector<int64_t> pi((size_t)TR);
    for (int64_t i = 0; i < TR; ++i) pi[(size_t)i] = i;
    for (int64_t e = 0; e + 1 < (int64_t)c.rt.off.size(); ++e) {
        int64_t a = c.rt.off[(size_t)e], b = c.rt.off[(size_t)e + 1];
        for (int64_t i = a; i < b; ++i) pi[(size_t)i] = a + (b - 1 - i);
    }
    std::vector<uint16_t> hx;
    if (asort) { hx.resize((size_t)(TR * K)); CK(hipMemcpy(hx.data(), c.ts[0].data, hx.size() * 2, hipMemcpyDeviceToHost)); }
    for (int variant = 0; variant < 2; ++variant) {
        std::vector<int32_t> so((size_t)TR);
        std::vector<uint16_t> xp;
        for (int64_t i = 0; i < TR; ++i) so[(size_t)i] = c.rt.sorted[(size_t)pi[(size_t)i]];
        if (variant == 1) { int64_t k = 0; for (int64_t i = 0; i < TR; ++i) if (so[(size_t)i] >= 0 && (k++ % 3) == 2) so[(size_t)i] = -1; }
        if (asort) {
            xp.resize(hx.size());
            for (int64_t i = 0; i < TR; ++i) std::memcpy(&xp[(size_t)(i * K)], &hx[(size_t)(pi[(size_t)i] * K)], (size_t)K * 2);
        }
        std::vector<uint8_t> o; run(so, asort ? &xp : nullptr, o);
        for (int64_t i = 0; i < TR; ++i) {
            if (so[(size_t)i] < 0) continue;
            ++*rows;
            if (std::memcmp(&o[(size_t)(i * N * 2)], &y0[(size_t)(pi[(size_t)i] * N * 2)], (size_t)N * 2)) { ++fail; break; }
        }
    }
    return fail;
}

/* round 2: rule B over a stage's chain (gate_up -> [SwiGLU + quant] -> down), for the fused forms and --swq: both calls run with
 * the same permuted slot list -- (1) repeat, (2) each expert's rows reversed, (3) reversed + every 3rd live slot dropped -- and
 * each surviving down row must equal its slot's row of the first run, byte for byte. */
static int rule_b_chain(Call& g, Call& d, hipStream_t s, const std::vector<uint8_t>& y0, long long* rows) {
    const int64_t TR = (int64_t)d.rt.sorted.size(), N = kProj[1].N;
    int fail = 0;
    auto run = [&](const std::vector<int32_t>& so, std::vector<uint8_t>& out) {
        void* gso = g.ts[2].data; void* dso = d.ts[2].data;
        void* nso = nullptr;
        CK(hipMalloc(&nso, (size_t)TR * 4)); CK(hipMemcpy(nso, so.data(), (size_t)TR * 4, hipMemcpyHostToDevice));
        g.ts[2].data = nso; d.ts[2].data = nso; g.a.t = g.ts.data(); d.a.t = d.ts.data();
        CK(hipMemsetAsync(d.y, 0xff, d.ybytes, s));
        g.launch(s); d.launch(s); CK(hipStreamSynchronize(s));
        out.resize(d.ybytes); CK(hipMemcpy(out.data(), d.y, d.ybytes, hipMemcpyDeviceToHost));
        g.ts[2].data = gso; d.ts[2].data = dso; g.a.t = g.ts.data(); d.a.t = d.ts.data();
        hipFree(nso);
    };
    { std::vector<uint8_t> o; run(d.rt.sorted, o); if (o != y0) ++fail; *rows += TR; }
    std::vector<int64_t> pi((size_t)TR);
    for (int64_t i = 0; i < TR; ++i) pi[(size_t)i] = i;
    for (int64_t e = 0; e + 1 < (int64_t)d.rt.off.size(); ++e) {
        const int64_t a = d.rt.off[(size_t)e], b = d.rt.off[(size_t)e + 1];
        for (int64_t i = a; i < b; ++i) pi[(size_t)i] = a + (b - 1 - i);
    }
    for (int variant = 0; variant < 2; ++variant) {
        std::vector<int32_t> so((size_t)TR);
        for (int64_t i = 0; i < TR; ++i) so[(size_t)i] = d.rt.sorted[(size_t)pi[(size_t)i]];
        if (variant == 1) { int64_t k = 0; for (int64_t i = 0; i < TR; ++i) if (so[(size_t)i] >= 0 && (k++ % 3) == 2) so[(size_t)i] = -1; }
        std::vector<uint8_t> o; run(so, o);
        for (int64_t i = 0; i < TR; ++i) {
            if (so[(size_t)i] < 0) continue;
            ++*rows;
            if (std::memcmp(&o[(size_t)(i * N * 2)], &y0[(size_t)(pi[(size_t)i] * N * 2)], (size_t)N * 2)) { ++fail; break; }
        }
    }
    return fail;
}

/* kt-mxf: the fp8 forms' output against the host formula on the device-quantised e4m3 activations and the canonical planes, a
 * sample of (live row, column) pairs: y = sum_g 2^(E - 127) x as[row][g / 4] x sum_k e4m3(q[row][k]) x e2m1(code[k]) (double). */
static double e4m3v(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    return s ? -v : v;
}
static void check_mxf(const Call& c, const std::vector<uint8_t>& got, ChkStats* cs, long long* nd6) {
    const Proj& P = kProj[c.p];
    const int64_t AR = c.AR, K = c.K, N = c.N, TR = (int64_t)c.rt.sorted.size();
    std::vector<uint8_t> q((size_t)(AR * K)); std::vector<float> as((size_t)(AR * (K / 128)));
    CK(hipMemcpy(q.data(), c.aq, q.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(as.data(), c.as, as.size() * 4, hipMemcpyDeviceToHost));
    const int parts = c.p == 0 ? 2 : 1;
    std::vector<int64_t> live;
    for (int64_t i = 0; i < TR; ++i) if (c.rt.sorted[(size_t)i] >= 0) live.push_back(i);
    const int64_t nr = std::min<int64_t>(64, (int64_t)live.size());
    std::vector<uint8_t> codes, scs;
    for (int64_t a = 0; a < nr; ++a) {
        const int64_t i = live[(size_t)(a * (int64_t)live.size() / nr)];
        int64_t e = 0; while (c.rt.off[(size_t)e + 1] <= i) ++e;
        const int cls = (int)(e & 1);
        const int64_t Nc = g_etp ? (c.p == 0 ? 2 * g_W[cls] : N) : N, Kc = g_etp ? (c.p == 0 ? K : g_W[cls]) : K;
        const int64_t ar = P.sorted_rows ? i : c.rt.sorted[(size_t)i] / kTopK;
        for (int j = 0; j < 48; ++j) {
            const int64_t n = (j * 997 + a * 131) % N, part = n / (N / parts), within = n % (N / parts);
            const uint16_t gv = ((const uint16_t*)got.data())[(size_t)(i * N + n)];
            if (within >= Nc / parts) continue;
            const int64_t wn = part * (Nc / parts) + within;
            codes.resize((size_t)(Kc / 2)); scs.resize((size_t)(Kc / 32));
            CK(hipMemcpy(codes.data(), (const uint8_t*)g_w8p[c.stage][c.p][cls][(size_t)(e / 2)] + wn * (Kc / 2), codes.size(), hipMemcpyDeviceToHost));
            CK(hipMemcpy(scs.data(), (const uint8_t*)g_s8p[c.stage][c.p][cls][(size_t)(e / 2)] + wn * (Kc / 32), scs.size(), hipMemcpyDeviceToHost));
            int mx = 0, mn = 255; for (uint8_t v : scs) { mx = std::max<int>(mx, v); mn = std::min<int>(mn, v); }
            if (mx - mn >= 6) ++*nd6;
            double ref = 0;
            for (int64_t g = 0; g < Kc / 32; ++g) {
                double sum = 0;
                for (int k = 0; k < 32; ++k) {
                    const int64_t kk = g * 32 + k;
                    const int code = (codes[(size_t)(kk / 2)] >> (4 * (kk & 1))) & 15;
                    sum += e4m3v(q[(size_t)(ar * K + kk)]) * (double)e2m1v(code);
                }
                ref += std::ldexp(sum, (int)scs[(size_t)g] - 127) * (double)as[(size_t)(ar * (K / 128) + g / 4)];
            }
            const double v = (double)bf2f(gv), d = v - ref;
            ++cs->n; cs->sd += d * d; cs->sr += ref * ref;
            if (std::fabs(ref) > 1e-6) cs->maxrel = std::max(cs->maxrel, std::fabs(d) / std::fabs(ref));
            if (std::fabs(d) > 0.0079 * std::fabs(ref) + 1e-6) ++cs->nbig;
        }
    }
}
/* kt-mxf: value difference of two forms' outputs over the live rows (non-finite reference values skipped: unwritten columns) */
struct RelErr { double sd = 0, sr = 0; long long n = 0; };
static void rel_err(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, size_t nv, RelErr* r) {
    const uint16_t* x = (const uint16_t*)ref.data(); const uint16_t* y = (const uint16_t*)got.data();
    nv = std::min(nv, ref.size() / 2);
    for (size_t i = 0; i < nv; ++i) {
        const double a = bf2f(x[i]), b = bf2f(y[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) continue;
        r->sd += (a - b) * (a - b); r->sr += a * a; ++r->n;
    }
}
/* kt-mxf --xh: stage-0 output rows by slot id (token x top_k + j) at the first height a form runs; later heights compare */
#include <map>
static std::map<std::string, std::map<int32_t, std::vector<uint8_t>>> g_xhrows;
static void xh_check(const std::string& key, const Call& c, const std::vector<uint8_t>& got, long long* nc, long long* nf) {
    auto& m = g_xhrows[key];
    const int64_t N = kProj[c.p].N, TR = (int64_t)c.rt.sorted.size();
    const bool first = m.count(-7) == 0;
    for (int64_t i = 0; i < TR; ++i) {
        const int32_t sl = c.rt.sorted[(size_t)i];
        if (sl < 0) continue;
        const uint8_t* row = got.data() + (size_t)(i * N * 2);
        auto it = m.find(sl);
        if (it == m.end()) { if (first) m[sl] = std::vector<uint8_t>(row, row + N * 2); continue; }
        ++*nc;
        if (std::memcmp(it->second.data(), row, (size_t)N * 2)) ++*nf;
    }
    if (first) m[-7] = {};   /* the first height is stored once */
}
static void check_i8(const Call& c, const std::vector<uint8_t>& got, ChkStats* cs) {
    const Proj& P = kProj[c.p];
    const int64_t AR = c.AR, K = c.K, N = c.N, TR = (int64_t)c.rt.sorted.size();
    std::vector<int8_t> q((size_t)(AR * K)); std::vector<float> as((size_t)(AR * (K / 128)));
    CK(hipMemcpy(q.data(), c.aq, q.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(as.data(), c.as, as.size() * 4, hipMemcpyDeviceToHost));
    const int parts = c.p == 0 ? 2 : 1;
    std::vector<int64_t> live;
    for (int64_t i = 0; i < TR; ++i) if (c.rt.sorted[(size_t)i] >= 0) live.push_back(i);
    const int64_t nr = std::min<int64_t>(48, (int64_t)live.size());
    std::vector<uint8_t> codes, scs;
    for (int64_t a = 0; a < nr; ++a) {
        const int64_t i = live[(size_t)(a * (int64_t)live.size() / nr)];
        int64_t e = 0; while (c.rt.off[(size_t)e + 1] <= i) ++e;
        const int cls = (int)(e & 1);
        const int64_t Nc = g_etp ? (c.p == 0 ? 2 * g_W[cls] : N) : N, Kc = g_etp ? (c.p == 0 ? K : g_W[cls]) : K;
        const int64_t ar = P.sorted_rows ? i : c.rt.sorted[(size_t)i] / kTopK;
        for (int j = 0; j < 48; ++j) {
            const int64_t n = (j * 997 + a * 131) % N, part = n / (N / parts), within = n % (N / parts);
            const uint16_t gv = ((const uint16_t*)got.data())[(size_t)(i * N + n)];
            if (within >= Nc / parts) continue;
            const int64_t wn = part * (Nc / parts) + within;
            codes.resize((size_t)(Kc / 2)); scs.resize((size_t)(Kc / 32));
            CK(hipMemcpy(codes.data(), (const uint8_t*)g_w8p[c.stage][c.p][cls][(size_t)(e / 2)] + wn * (Kc / 2), codes.size(), hipMemcpyDeviceToHost));
            CK(hipMemcpy(scs.data(), (const uint8_t*)g_s8p[c.stage][c.p][cls][(size_t)(e / 2)] + wn * (Kc / 32), scs.size(), hipMemcpyDeviceToHost));
            double ref = 0;
            for (int64_t g = 0; g < Kc / 32; ++g) {
                long long sum = 0;
                for (int k = 0; k < 32; ++k) {
                    const int64_t kk = g * 32 + k;
                    const int code = (codes[(size_t)(kk / 2)] >> (4 * (kk & 1))) & 15;
                    sum += (long long)q[(size_t)(ar * K + kk)] * (long long)std::lrint(2.0f * e2m1v(code));
                }
                ref += std::ldexp((double)sum * 0.5, (int)scs[(size_t)g] - 127) * (double)as[(size_t)(ar * (K / 128) + g / 4)];
            }
            const double v = (double)bf2f(gv), d = v - ref;
            ++cs->n; cs->sd += d * d; cs->sr += ref * ref;
            if (std::fabs(ref) > 1e-6) cs->maxrel = std::max(cs->maxrel, std::fabs(d) / std::fabs(ref));
            if (std::fabs(d) > 0.0079 * std::fabs(ref) + 1e-6) ++cs->nbig;
        }
    }
}
/* SwiGLU (limit 10) of a gate_up output row (gate = columns [0, N/2), up = [N/2, N)) into a bf16 down input row. */
static void swiglu_rows(const std::vector<uint8_t>& gu, int64_t N, const std::vector<int32_t>& sorted, int64_t W, std::vector<uint16_t>* h) {
    const uint16_t* g = (const uint16_t*)gu.data();
    const int64_t TR = (int64_t)sorted.size();
    h->assign((size_t)(TR * W), 0);
    for (int64_t i = 0; i < TR; ++i) {
        if (sorted[(size_t)i] < 0) continue;
        for (int64_t c = 0; c < W; ++c) {
            float a = std::min(bf2f(g[(size_t)(i * N + c)]), 10.0f), u = std::min(std::max(bf2f(g[(size_t)(i * N + N / 2 + c)]), -10.0f), 10.0f);
            (*h)[(size_t)(i * W + c)] = h_to_bf16(a / (1.0f + std::exp(-a)) * u);
        }
    }
}

static std::string fmt_stage(int st, double mx, double mean) {
    char b[96]; std::snprintf(b, sizeof b, " s%d max %.1f mean %.1f;", st, mx, mean); return b;
}
static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; size_t p = 0;
    while (p <= s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); if (q > p) v.push_back(s.substr(p, q - p)); p = q + 1; }
    return v;
}
static bool parse_form(const std::string& n0, Form* f) {
    f->name = n0; f->h = 4; f->r = 1; f->mt = 4; f->wn = 0; f->grid = 0;
    std::string n = n0;
    /* a trailing _gGRID: the grid cap */
    if (size_t q = n.find("_g"); q != std::string::npos) { f->grid = std::atoi(n.c_str() + q + 2); n = n.substr(0, q); }
    {   /* kernel-team: W4mMnNwW[xMODE] -- the W4A8 INT4 bench kernel (h = MT, r = NPW, mt = WV, wn = MODE) */
        int a = 0, b = 0, c = 0, d = 0;
        if (n.size() > 2 && n[0] == 'W' && n[1] == '4') {
            const int k = std::sscanf(n.c_str() + 2, "m%dn%dw%dx%d", &a, &b, &c, &d);
            if (k >= 3 && (a == 1 || a == 2 || a == 4) && (b == 1 || b == 2 || b == 4) && c >= 1 && c <= 8) {
                f->on = -20; f->h = a; f->r = b; f->mt = c; f->wn = k == 4 ? d : 0; return true;
            }
            return false;
        }
    }
    if (n.size() >= 3 && n.compare(0, 3, "mxg") == 0) {   /* round 2: mxg[d][Q][S][B][x<mode>] */
        f->on = -22; f->h = -1; f->grid = 0; f->wn = 0; f->r = 0;
        size_t q = 3;
        if (q < n.size() && n[q] == 'd') { f->grid |= 8; ++q; }
        for (; q < n.size(); ++q) {
            if (n[q] == 'Q') f->r |= 1; else if (n[q] == 'S') f->r |= 2; else if (n[q] == 'B') f->r |= 4; else if (n[q] == 'W') f->r |= 8;
            else if (n[q] == 'L') f->r |= 16;
            else if (n[q] == 'M') f->r |= 32;
            else if (n[q] == 'C') f->r |= 64;   /* decode heights: quant + items + gate_up (fused) + down in ONE launch */
            else if (n[q] == 'X') f->r |= 128;  /* with C: device-scope activation loads instead of an acquire fence a block */
            else if (n[q] == 'D') f->r |= 256;  /* decode heights, two launches: the down call on 8 waves (the chain's down shape) */   /* bundle-major code records (the packer's other record order) */   /* the 64-row prefill form with the activations through LDS (XL; implies B) */
            else if (n[q] == 'x') { f->wn = std::atoi(n.c_str() + q + 1); break; }
            else return false;
        }
        return true;
    }
    if (n.size() >= 3 && n.compare(0, 3, "mxf") == 0 && n.find_first_not_of("de", 3) == std::string::npos) {   /* kt-mxf: the height rule, [d] 3-bit d plane, [e] LDS epilogue */
        f->on = -21; f->h = -1; f->grid = (n.find('d', 3) != std::string::npos ? 8 : 0) | (n.find('e', 3) != std::string::npos ? 16 : 0); return true;
    }
    {   /* kt-mxf: F<ttmax>n<nw>p<pf>[l|u][s][x<mode>] pinned (h = ttmax, r = nw, mt = pf, wn = mode, grid = weight policy + 4 x single
         * activation buffer: l temporal (0), default nontemporal (1), u last use (3); s = activations loaded at the bundle start) */
        int a = 0, b = 0, c = 0;
        if (n.size() > 1 && n[0] == 'F' && std::sscanf(n.c_str() + 1, "%dn%dp%d", &a, &b, &c) == 3) {
            if (!(a == 1 || a == 2 || a == 4) || !(b == 1 || b == 2 || b == 4) || !(c == 2 || c == 4)) return false;
            f->on = -21; f->h = a; f->r = b; f->mt = c; f->wn = 0; f->grid = 1;
            const char* q = std::strchr(n.c_str() + 1, 'p') + 2;
            if (*q == 'l') { f->grid = 0; ++q; } else if (*q == 'u') { f->grid = 3; ++q; }
            if (*q == 's') { f->grid += 4; ++q; }
            if (*q == 'd') { f->grid += 8; ++q; }
            if (*q == 'e') { f->grid += 16; ++q; }
            if (*q == 'x') f->wn = std::atoi(q + 1);
            return true;
        }
    }
    if (n == "stock") { f->on = 0; return true; }
    if (n == "rule") { f->on = -1; return true; }
    if (n == "mx2") { f->on = -2; return true; }   /* the switch drafter_mx 2, no pin */
    if (n == "a8") { f->on = -3; return true; }    /* fp8 quant + moe_gemm_mxfp4a8 a call */
    if (n == "mx3") { f->on = -6; return true; }   /* the switch drafter_mx 3 (xm_a8_kernel: fp8 x fp8 on the 17-byte blocks) */
    if (n == "a8g") { f->on = -4; return true; }   /* moe_gemm_mxfp4a8 only (activations quantised before) */
    if (n == "mx7") { f->on = -7; return true; }   /* the switch drafter_mx 7 (the pair's served xm_wm form) */
    if (n == "a8x") { f->on = -8; f->h = 2; return true; }   /* a8, the expert-major form pinned */
    if (n == "a8p") { f->on = -8; f->h = 3; return true; }   /* a8, the pipelined prefill form pinned */
    if (n == "a8r") { f->on = -8; f->h = 4; return true; }   /* a8, the row groups pinned */
    {   /* pT / pTs: a8 at the P64 tile T (r4d_moe_mxfp4.hip mx_p64_ds_tile), s = the LDS output; jT / jTs: the same tile on the
         * live-jobs grid (DRAFTER lever MXJ, pin form 5) */
        int t = 0; char so = 0;
        if (n.size() >= 2 && n[0] == 'p' && std::sscanf(n.c_str() + 1, "%d%c", &t, &so) >= 1) { f->on = -8; f->h = 1; f->r = t; f->mt = so == 's'; return true; }
        if (n.size() >= 2 && n[0] == 'j' && std::sscanf(n.c_str() + 1, "%d%c", &t, &so) >= 1) { f->on = -8; f->h = 5; f->r = t; f->mt = so == 's'; return true; }
        if (n.size() >= 2 && n[0] == 'r' && n != "rule" && std::sscanf(n.c_str() + 1, "%d", &t) == 1) { f->on = -8; f->h = 6; f->r = t; f->mt = 0; return true; }
    }
    if (n == "a8j") { f->on = -9; return true; }   /* the a8 rule with lever MXJ (R4D_MX_DJ=1) */
    if (n == "i8") { f->on = -12; return true; }   /* round 242: the iu8 twin by its rule (int8 activations) */
    if (n == "i8g") { f->on = -12; f->wn = 1; return true; }   /* the iu8 twin, rule tiles, the 32-group fold pinned */
    if (n == "i8c") { f->on = -12; f->wn = 2; return true; }   /* the iu8 twin, rule tiles, the chunk chain pinned */
    {   /* i8pT[s] / i8jT[s]: the iu8 twin pinned at P64 tile T (j = on the live-jobs grid) */
        int t = 0; char so = 0;
        if (n.size() >= 4 && n.compare(0, 3, "i8p") == 0 && std::sscanf(n.c_str() + 3, "%d%c", &t, &so) >= 1) { f->on = -13; f->h = 1; f->r = t; f->mt = so == 's'; return true; }
        if (n.size() >= 4 && n.compare(0, 3, "i8j") == 0 && std::sscanf(n.c_str() + 3, "%d%c", &t, &so) >= 1) { f->on = -13; f->h = 5; f->r = t; f->mt = so == 's'; return true; }
    }
    if (n == "a8e") { f->on = -11; return true; }  /* the a8 rule as the process env sets it (R4D_MX_DJ read at load; no hook) */
    if (n == "a8q") { f->on = -5; return true; }   /* the fp8 quant only */
    {   /* qNT: the long-run WMMA form (rule B) */
        int a = 0;
        if (std::sscanf(n.c_str(), "q%d", &a) == 1) { f->on = 1; f->h = 4096; f->r = 1; f->mt = a; return true; }
    }
    {   /* wWRnNT[pPD][wWN]: the WMMA form (rule B) */
        int a = 0, b = 0, c = 0, d = 0, ab = 0;
        if (std::sscanf(n.c_str(), "w%dn%dp%da%d", &a, &b, &d, &ab) == 4) { f->on = 1; f->h = 1024 + d + 16 * ab; f->r = a; f->mt = b; return true; }
        if (std::sscanf(n.c_str(), "w%dn%dp%dw%d", &a, &b, &d, &c) == 4) { f->on = 1; f->h = 1024 + d; f->r = a; f->mt = b; f->wn = c; return true; }
        if (std::sscanf(n.c_str(), "w%dn%dp%d", &a, &b, &d) == 3) { f->on = 1; f->h = 1024 + d; f->r = a; f->mt = b; return true; }
        if (std::sscanf(n.c_str(), "w%dn%dw%d", &a, &b, &c) == 3) { f->on = 1; f->h = 1024; f->r = a; f->mt = b; f->wn = c; return true; }
        if (std::sscanf(n.c_str(), "w%dn%d", &a, &b) == 2) { f->on = 1; f->h = 1024; f->r = a; f->mt = b; return true; }
    }
    {   /* xRmMT[wWN]: the tiled order's forms with EX (the segment's rows only); dMT[wWN]: the 8-byte-row form */
        int a = 0, b = 0, c = 0;
        if (std::sscanf(n.c_str(), "d%dw%d", &b, &c) == 2) { f->on = 1; f->h = 2; f->r = 1; f->mt = b; f->wn = c; return true; }
        if (std::sscanf(n.c_str(), "d%d", &b) == 1) { f->on = 1; f->h = 2; f->r = 1; f->mt = b; return true; }
        int ab = 0;
        if (std::sscanf(n.c_str(), "a%dx%dm%d", &ab, &a, &b) == 3) { f->on = 1; f->h = 1 | (ab << 1); f->r = a; f->mt = b; return true; }
        if (std::sscanf(n.c_str(), "x%dm%dw%d", &a, &b, &c) == 3) { f->on = 1; f->h = 1; f->r = a; f->mt = b; f->wn = c; return true; }
        if (std::sscanf(n.c_str(), "x%dm%d", &a, &b) == 2) { f->on = 1; f->h = 1; f->r = a; f->mt = b; return true; }
    }
    /* sRmMT[wWN] (the tiled order's forms) or gHrRmMT[wWN] (the gemv band's) */
    int a = 0, b = 0, c = 0;
    if (std::sscanf(n.c_str(), "s%dm%dw%d", &a, &b, &c) == 3) { f->on = 1; f->h = 0; f->r = a; f->mt = b; f->wn = c; return true; }
    if (std::sscanf(n.c_str(), "s%dm%d", &a, &b) == 2) { f->on = 1; f->h = 0; f->r = a; f->mt = b; return true; }
    int d = 0;
    if (std::sscanf(n.c_str(), "g%dr%dm%dw%d", &a, &b, &c, &d) == 4) { f->on = 1; f->h = a; f->r = b; f->mt = c; f->wn = d; return true; }
    if (std::sscanf(n.c_str(), "g%dr%dm%d", &a, &b, &c) == 3) { f->on = 1; f->h = a; f->r = b; f->mt = c; return true; }
    return false;
}
static void apply_form(const Form& f) {
    g_mxf = f.on == -21 || f.on == -22;
    g_r2 = f.on == -22;
    if (g_r2) { g_mxf_rule = 1; g_mxf_mode = f.wn; g_mxf_db3 = (f.grid & 8) ? 1 : 0; g_mxf_epi = 0; g_r2_qi = !(f.r & 1); g_r2_fuse = !(f.r & 2); g_r2_big = !(f.r & 4); g_r2_w8 = (f.r & 8) ? 1 : 0; g_r2_xl = (f.r & 16) ? 1 : 0; if (g_r2_xl) g_r2_big = 0; g_r2_bm = (f.r & 32) ? 1 : 0; g_r2_chain = (f.r & 64) ? 1 : 0; g_r2_xc = (f.r & 128) ? 1 : 0; g_r2_d8 = (f.r & 256) ? 1 : 0; }
    else if (g_mxf) {
        g_mxf_rule = f.h < 0; g_mxf_mode = f.wn; g_mxf_db3 = (f.grid & 8) ? 1 : 0; g_mxf_epi = (f.grid & 16) ? 1 : 0;
        if (!g_mxf_rule) { g_mxf_tt = f.h; g_mxf_nw = f.r; g_mxf_pf = f.mt; g_mxf_pol = f.grid & 3; g_mxf_xpf = (f.grid & 4) ? 0 : 1; }
    }
    g_w4 = f.on == -20;
    if (g_w4) { g_w4_mt = f.h; g_w4_npw = f.r; g_w4_wv = f.mt; g_w4_mode = f.wn; }
    g_a8 = f.on == -3 || f.on == -8 || f.on == -9 || f.on == -11 || f.on == -12 || f.on == -13 ? 1 : f.on == -4 ? 2 : f.on == -5 ? 3 : 0;
    g_i8 = f.on == -12 || f.on == -13;
    r4d_moe_mxfp4_i8form(f.on == -12 ? f.wn : 0);
    const bool pin = f.on == -8 || f.on == -13;
    r4d_moe_mxfp4_pin_form(pin ? f.h : 0, pin ? f.r : 0, pin ? f.mt : 0);
    if (f.on != -11) r4d_moe_mxfp4_dj(f.on == -9 ? 1 : 0);
    if (g_a8) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(0); return; }
    if (f.on == -7) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(7); return; }
    if (f.on == -6) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(3); return; }
    if (f.on == 0) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(0); }
    else if (f.on == -2) { r4d_mx_mr_pin(0, 0, 0, 0, 0, 0); r4d_mx_mr_set(2); }
    else if (f.on < 0) { r4d_mx_mr_set(1); r4d_mx_mr_pin(-1, 0, 0, 0, 0, 0); }
    else { r4d_mx_mr_set(1); r4d_mx_mr_pin(1, f.h, f.r, f.mt, f.wn, f.grid); }
}

int main(int argc, char** argv) {
    std::string toks = "40,80", forms = "stock,rule", route = "synth";
    int iters = 30, rec_stride = 2, stages = 3, cap = 0, gemv_order = 0;
    std::string model = "drafter", wfile, route_x7;
    int64_t width = 576, wfw = 0;
    int quad = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--tokens") toks = nx();
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--forms") forms = nx();
        else if (a == "--route") route = nx();
        else if (a == "--rec-stride") rec_stride = std::atoi(nx().c_str());
        else if (a == "--stages") stages = std::atoi(nx().c_str());
        else if (a == "--cap") cap = std::atoi(nx().c_str());
        else if (a == "--gemv-order") gemv_order = 1;
        else if (a == "--pool") g_pool = std::atoi(nx().c_str());
        else if (a == "--rec-start") g_rec_start = std::atoi(nx().c_str());
        else if (a == "--pin10") g_pin10 = std::atoi(nx().c_str());
        else if (a == "--rb") g_rb = 1;
        else if (a == "--wslab") r4d_mx_wm_slab(std::atoi(nx().c_str()));
        else if (a == "--model") model = nx();
        else if (a == "--width") width = std::atoll(nx().c_str());
        else if (a == "--wfile") wfile = nx();
        else if (a == "--wfile-width") wfw = std::atoll(nx().c_str());
        else if (a == "--route-x7") route_x7 = nx();
        else if (a == "--quad") quad = 1;
        else if (a == "--ep-rank") g_ep_rank = std::atoi(nx().c_str());
        else if (a == "--hostmap") g_hm = std::atof(nx().c_str());
        else if (a == "--hm-seed") g_hm_seed = std::strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--i8check") g_i8check = 1;
        else if (a == "--warm-ms") g_warm_ms = (float)std::atof(nx().c_str());
        else if (a == "--wfile-whole") { g_whole = 1; wfw = 2304; }
        else if (a == "--subtest") { const int b = r4d_mxf_subtest(); std::printf("MXF subtest (every e4m3 byte through fp8 WMMA x identity): %s (%d of 256 wrong)\n", b == 0 ? "EXACT" : "FAIL", b); if (b) return 1; }
        else if (a == "--xh") g_xh = 1;
        else if (a == "--swq") g_swq = 1;
        else if (a == "--chain-max") g_r2_chain_max = std::atoi(nx().c_str());
        else if (a == "--stress") g_stress = std::atoi(nx().c_str());
        else if (a == "--stress-share") g_stress_share = 1;
        else if (a == "--mxfcheck") g_mxfchk = 1;
        else if (a == "--mxf-dec") { if (std::sscanf(nx().c_str(), "%d,%d,%d,%d,%d,%d", &g_mxf_tt_dec, &g_mxf_nw_dec, &g_mxf_pf_dec, &g_mxf_pol_dec, &g_mxf_xpf_dec, &g_mxf_dec_rows) < 5) return 2; }
        else if (a == "--mxf-pf") { if (std::sscanf(nx().c_str(), "%d,%d,%d,%d,%d", &g_mxf_tt_pf, &g_mxf_nw_pf, &g_mxf_pf_pf, &g_mxf_pol_pf, &g_mxf_xpf_pf) < 5) return 2; }
        else if (a == "--xreal" || a == "--ridx") {
            const std::string fn = nx(); FILE* f = std::fopen(fn.c_str(), "rb");
            if (!f) { std::fprintf(stderr, "cannot read %s\n", fn.c_str()); return 2; }
            std::fseek(f, 0, SEEK_END); const long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
            if (a == "--xreal") { g_xreal.resize((size_t)sz / 2); if (std::fread(g_xreal.data(), 2, g_xreal.size(), f) != g_xreal.size()) return 2; g_xrows = (int64_t)g_xreal.size() / 5120; }
            else { g_ridx.resize((size_t)sz / 4); if (std::fread(g_ridx.data(), 4, g_ridx.size(), f) != g_ridx.size()) return 2; }
            std::fclose(f);
        }
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    if (model == "main") set_main(width);
    else if (model == "ep") set_ep();
    else if (model == "etp") set_etp(g_ep_rank);
    else if (model == "dtp") set_dtp(width);
    else if (model != "drafter" && model != "ep" && model != "etp") { std::fprintf(stderr, "--model is drafter, dtp, main or ep\n"); return 2; }
    /* --quad (the EP vs TP question, DRAFTER round 3): 12 consecutive stage records of rank 0's drafter capture (stride --rec-stride)
     * stand for 3 stages x 4 ranks (stage st, rank r = record 4 st + r). drafter: 12 calls, each its own rank's 32 experts (EP:
     * a stage waits for the slowest of its 4); dtp: 3 calls over all 128 experts, the 4 records' counts side by side (TP). */
    if (quad) stages = model == "drafter" ? 12 : 3;
    if (stages > 12) { std::fprintf(stderr, "--stages <= 12\n"); return 2; }
    if (!route_x7.empty()) route = route_x7;
    std::printf("model %s: %lld experts a rank, top %lld, gate_up %lld x %lld, down %lld x %lld; weights %s\n", model.c_str(), (long long)kE,
                (long long)kTopK, (long long)kProj[0].N, (long long)kProj[0].K, (long long)kProj[1].N, (long long)kProj[1].K,
                wfile.empty() ? "random MXFP4 blocks" : wfile.c_str());
    std::vector<Form> fl;
    for (auto& n : split(forms)) { Form f; if (!parse_form(n, &f)) { std::fprintf(stderr, "bad form %s\n", n.c_str()); return 2; } fl.push_back(f); }
    if (!g_etp && (fl.empty() || fl[0].on != 0)) fl.insert(fl.begin(), Form{ "stock", 0, 0, 0, 0, 0, 0 });
    if (!g_xreal.empty()) std::printf("real activations: %lld rows of %s; real routing %zu rows\n", (long long)g_xrows, "--xreal", g_ridx.size() / 6);
    if (g_etp) for (auto& f : fl) if (f.on > -3) { std::fprintf(stderr, "--model etp runs the a8 forms only\n"); return 2; }
    r4d_mx_mr_cap(cap);   /* 0: the shipped bound (48 tokens) */
    r4d_mx_gemv_order(gemv_order);   /* 1: every call in the gemv band's order (stock = mx_gemv_kernel at any tokens) */
    if (gemv_order) std::printf("gemv order at every token count: the reference is the stock gemv kernel\n");
    hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
    std::printf("synth routing: pool %d, %d/10 of picks from it\n", g_pool, g_pin10);
    std::printf("ktb: %s pci %02x:%02x, %d WGPs, %d MHz, mem %d MHz x %d bit; route %s; iters %d; stages %d; forms' token cap %d\n", pr.gcnArchName,
                pr.pciBusID, pr.pciDeviceID, pr.multiProcessorCount, pr.clockRate / 1000, pr.memoryClockRate / 1000, pr.memoryBusWidth, route.c_str(), iters, stages, cap > 0 ? cap : 48);
    hipStream_t s; CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

    bool want_a8 = false;
    for (auto& f : fl) want_a8 |= f.on <= -3;
    /* weights: stage x projection, 32 experts each, a pointer table; for the a8 arms also the canonical planes (E2M1 codes,
     * element 2i in the low nibble of byte i, [N, K/2]; E8M0 [N, K/32]) of the same values, even / odd experts' tables */
    void* wtab[12][2]; size_t ebytes[2];
    void* w8tab[12][2][2] = {}; void* s8tab[12][2][2] = {};
    /* --wfile (mxslice.py's canonical planes of one layer, expert after expert): the same weights at every stage, each stage its
     * own copy in device memory (no stage reads another's bytes from a cache) */
    std::vector<uint8_t> wf;
    if (!wfile.empty()) {
        FILE* f = std::fopen(wfile.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot read %s\n", wfile.c_str()); return 2; }
        const int64_t W = wfw > 0 ? wfw : kProj[1].K, per = 2 * W * (5120 / 2 + 5120 / 32) + 5120 * (W / 2 + W / 32);
        if (W < kProj[1].K && !g_ep) { std::fprintf(stderr, "--wfile-width %lld is below --width %lld\n", (long long)W, (long long)kProj[1].K); return 2; }
        wf.resize((size_t)((g_ep ? (g_whole ? 96 : 384) : kE) * per));
        if (std::fread(wf.data(), 1, wf.size(), f) != wf.size()) { std::fprintf(stderr, "%s: short (want %zu B)\n", wfile.c_str(), wf.size()); return 2; }
        std::fclose(f);
    }
    std::vector<uint8_t> hwf[2];   /* the file's weights as 17-byte blocks, built once a projection */
    g_hsel.assign((size_t)stages, std::vector<char>((size_t)kE, 0));
    if (g_hm > 0)
        for (int st = 0; st < stages; ++st) {
            std::vector<int> idx((size_t)kE);
            for (int64_t e = 0; e < kE; ++e) idx[(size_t)e] = (int)e;
            uint64_t rs = g_hm_seed * 1000003ull + (uint64_t)st + 1;
            for (int64_t i = kE - 1; i > 0; --i) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; std::swap(idx[(size_t)i], idx[(size_t)(rs % (uint64_t)(i + 1))]); }
            const int64_t nh = (int64_t)std::llround(g_hm * (double)kE);
            for (int64_t i = 0; i < nh && i < kE; ++i) g_hsel[(size_t)st][(size_t)idx[(size_t)i]] = 1;
        }
    if (g_hm > 0) {
        std::printf("hostmap %.3f: experts in pinned host memory (fine-grained, mapped) a stage:", g_hm);
        for (int st = 0; st < stages; ++st) { int n = 0; for (char c : g_hsel[(size_t)st]) n += c; std::printf(" s%d %d", st, n); }
        std::printf(" of %lld\n", (long long)kE);
    }
    if (g_etp) {
        if (wf.empty()) { std::fprintf(stderr, "--model etp needs --wfile\n"); return 2; }
        const int64_t WF = wfw > 0 ? wfw : 640, per = 2 * WF * (5120 / 2 + 5120 / 32) + 5120 * (WF / 2 + WF / 32);
        for (int p = 0; p < 2; ++p) ebytes[p] = (size_t)(p == 0 ? (2 * g_W[0] + 2 * g_W[1]) * 5120 : 5120 * (g_W[0] + g_W[1])) * 17 / 64;
        for (int st = 0; st < stages; ++st)
            for (int p = 0; p < 2; ++p) {
                CK(hipMalloc(&wtab[st][p], 8));   /* the 17-byte table: unused here */
                for (int cls = 0; cls < 2; ++cls) {
                    const int64_t W = g_W[cls], N = p == 0 ? 2 * W : 5120, K = p == 0 ? 5120 : W, cb = N * K / 2, sbb = N * K / 32;
                    const int64_t ncls = (kE + 1 - cls) / 2;
                    std::vector<uint8_t> codes((size_t)(ncls * cb)), sc((size_t)(ncls * sbb));
                    for (int64_t j = 0; j < ncls; ++j) {
                        const int64_t e = 2 * j + cls;
                        const uint8_t* base = wf.data() + e * per + (p == 0 ? 0 : 2 * WF * (5120 / 2 + 5120 / 32));
                        const int64_t fcr = p == 0 ? 5120 / 2 : WF / 2, fsr = p == 0 ? 5120 / 32 : WF / 32;
                        const uint8_t* fsc = base + (p == 0 ? 2 * WF : 5120) * fcr;
                        for (int64_t n = 0; n < N; ++n) {
                            const int64_t fr = p == 0 ? (n / W) * WF + n % W : n;
                            std::memcpy(codes.data() + j * cb + n * (K / 2), base + fr * fcr, (size_t)(K / 2));
                            std::memcpy(sc.data() + j * sbb + n * (K / 32), fsc + fr * fsr, (size_t)(K / 32));
                        }
                    }
                    uint8_t *dc = nullptr, *ds = nullptr;
                    CK(hipMalloc((void**)&dc, codes.size())); CK(hipMemcpy(dc, codes.data(), codes.size(), hipMemcpyHostToDevice));
                    CK(hipMalloc((void**)&ds, sc.size())); CK(hipMemcpy(ds, sc.data(), sc.size(), hipMemcpyHostToDevice));
                    std::vector<void*> pc, ps;
                    for (int64_t j = 0; j < ncls; ++j) { pc.push_back(dc + j * cb); ps.push_back(ds + j * sbb); }
                    g_w8p[st][p][cls] = pc; g_s8p[st][p][cls] = ps;
                    CK(hipMalloc(&w8tab[st][p][cls], pc.size() * sizeof(void*)));
                    CK(hipMemcpy(w8tab[st][p][cls], pc.data(), pc.size() * sizeof(void*), hipMemcpyHostToDevice));
                    CK(hipMalloc(&s8tab[st][p][cls], ps.size() * sizeof(void*)));
                    CK(hipMemcpy(s8tab[st][p][cls], ps.data(), ps.size() * sizeof(void*), hipMemcpyHostToDevice));
                }
            }
    } else
    for (int st = 0; st < stages; ++st)
        for (int p = 0; p < 2; ++p) {
            const Proj& P = kProj[p];
            const int64_t rb = P.K / 32 * 17; ebytes[p] = (size_t)(P.N * rb);
            std::vector<uint8_t> hwl;
            std::vector<uint8_t>& hw = wf.empty() ? hwl : hwf[p];
            if (wf.empty()) mx_blocks(hw, kE * P.N, P.K, 0xFEEDull ^ (uint64_t)P.N ^ ((uint64_t)st << 40));
            else if (hw.empty()) {
                /* the file holds width WF >= W: gate rows [0, W) and up rows [WF, WF + W) of its 2 WF; down's first W / 2 code
                 * bytes and W / 32 scales of each row */
                const int64_t W = kProj[1].K, WF = wfw > 0 ? wfw : W, per = 2 * WF * (5120 / 2 + 5120 / 32) + 5120 * (WF / 2 + WF / 32), nb = P.K / 32;
                const int64_t fcr = p == 0 ? 5120 / 2 : WF / 2, fsr = p == 0 ? 5120 / 32 : WF / 32;   /* the file's row bytes */
                hw.resize((size_t)(kE * P.N * nb * 17));
                if (g_ep) {
                    /* --model ep: whole expert j of 96 composed from the file's W-wide slices of experts 4j .. 4j + 3 (rank r's
                     * file expert 384 / 4 slices), gate / up row n from slice n / WF row n % WF, down's 32-column block b from
                     * slice (32 b) / WF block b % (WF / 32): every value a real weight of the layer at the served shapes */
                    const int64_t Wh = 2304, nbs = WF / 32;
                    for (int64_t j = 0; j < kE; ++j)
                        for (int64_t n = 0; n < P.N; ++n)
                            for (int64_t b = 0; b < nb; ++b) {
                                int64_t fe, fr, fb;
                                if (p == 0) { const int64_t part = n / Wh, w = n % Wh; fe = 4 * j + w / WF; fr = part * WF + w % WF; fb = b; }
                                else { fe = 4 * j + (b * 32) / WF; fr = n; fb = b % nbs; }
                                if (g_whole) fe = j;   /* round 242: the file's whole expert j */
                                const uint8_t* base = wf.data() + fe * per + (p == 0 ? 0 : 2 * WF * (5120 / 2 + 5120 / 32));
                                const uint8_t* sc = base + (p == 0 ? 2 * WF : 5120) * fcr;
                                uint8_t* q = hw.data() + ((j * P.N + n) * nb + b) * 17;
                                q[0] = sc[fr * fsr + fb];
                                const uint8_t* c = base + fr * fcr + fb * 16;
                                uint8_t el[32];
                                for (int i = 0; i < 16; ++i) { el[2 * i] = c[i] & 15; el[2 * i + 1] = c[i] >> 4; }
                                for (int jj = 0; jj < 16; ++jj) q[1 + jj] = (uint8_t)(el[jj] | (el[jj + 16] << 4));
                            }
                } else
                for (int64_t e = 0; e < kE; ++e) {
                    const uint8_t* base = wf.data() + e * per + (p == 0 ? 0 : 2 * WF * (5120 / 2 + 5120 / 32));
                    const uint8_t* cd = base;
                    const uint8_t* sc = base + (p == 0 ? 2 * WF : 5120) * fcr;
                    for (int64_t n = 0; n < P.N; ++n)
                        for (int64_t b = 0; b < nb; ++b) {
                            const int64_t fr = p == 0 && n >= W ? n - W + WF : n;   /* the file's row */
                            uint8_t* q = hw.data() + ((e * P.N + n) * nb + b) * 17;
                            q[0] = sc[fr * fsr + b];
                            const uint8_t* c = cd + fr * fcr + b * 16;
                            uint8_t el[32];
                            for (int i = 0; i < 16; ++i) { el[2 * i] = c[i] & 15; el[2 * i + 1] = c[i] >> 4; }
                            for (int j = 0; j < 16; ++j) q[1 + j] = (uint8_t)(el[j] | (el[j + 16] << 4));
                        }
                }
            }
            uint8_t* d = nullptr; CK(hipMalloc((void**)&d, hw.size()));
            CK(hipMemcpy(d, hw.data(), hw.size(), hipMemcpyHostToDevice));
            std::vector<void*> ptrs((size_t)kE);
            for (int64_t e = 0; e < kE; ++e) ptrs[(size_t)e] = d + e * (int64_t)ebytes[p];
            {   /* --hostmap: this stage's host experts' blocks from pinned host memory */
                int64_t nh = 0; for (char c : g_hsel[(size_t)st]) nh += c;
                if (nh) {
                    void* hd = nullptr; uint8_t* h = (uint8_t*)hm_alloc((size_t)(nh * (int64_t)ebytes[p]), &hd);
                    int64_t k = 0;
                    for (int64_t e = 0; e < kE; ++e) if (g_hsel[(size_t)st][(size_t)e]) {
                        std::memcpy(h + k * (int64_t)ebytes[p], hw.data() + e * (int64_t)ebytes[p], ebytes[p]);
                        ptrs[(size_t)e] = (uint8_t*)hd + k * (int64_t)ebytes[p]; ++k;
                    }
                }
            }
            CK(hipMalloc(&wtab[st][p], kE * sizeof(void*)));
            CK(hipMemcpy(wtab[st][p], ptrs.data(), kE * sizeof(void*), hipMemcpyHostToDevice));
            if (want_a8) {
                const int64_t nb = P.K / 32, cb = P.N * P.K / 2, sbb = P.N * nb;
                std::vector<uint8_t> codes((size_t)(kE * cb)), sc((size_t)(kE * sbb));
                for (int64_t e = 0; e < kE; ++e)
                    for (int64_t n = 0; n < P.N; ++n)
                        for (int64_t b = 0; b < nb; ++b) {
                            const uint8_t* q = hw.data() + ((e * P.N + n) * nb + b) * 17;
                            sc[(size_t)(e * sbb + n * nb + b)] = q[0];
                            uint8_t el[32];
                            for (int j = 0; j < 16; ++j) { el[j] = q[1 + j] & 15; el[j + 16] = q[1 + j] >> 4; }
                            uint8_t* o = codes.data() + e * cb + n * (P.K / 2) + b * 16;
                            for (int i = 0; i < 16; ++i) o[i] = (uint8_t)(el[2 * i] | (el[2 * i + 1] << 4));
                        }
                uint8_t *dc = nullptr, *ds = nullptr;
                CK(hipMalloc((void**)&dc, codes.size())); CK(hipMemcpy(dc, codes.data(), codes.size(), hipMemcpyHostToDevice));
                CK(hipMalloc((void**)&ds, sc.size())); CK(hipMemcpy(ds, sc.data(), sc.size(), hipMemcpyHostToDevice));
                std::vector<void*> hc((size_t)kE, nullptr), hs((size_t)kE, nullptr);
                {   /* --hostmap: this stage's host experts' canonical planes from pinned host memory */
                    int64_t nh = 0; for (char c : g_hsel[(size_t)st]) nh += c;
                    if (nh) {
                        void *hcd = nullptr, *hsd = nullptr;
                        uint8_t* hcp = (uint8_t*)hm_alloc((size_t)(nh * cb), &hcd);
                        uint8_t* hsp = (uint8_t*)hm_alloc((size_t)(nh * sbb), &hsd);
                        int64_t k = 0;
                        for (int64_t e = 0; e < kE; ++e) if (g_hsel[(size_t)st][(size_t)e]) {
                            std::memcpy(hcp + k * cb, codes.data() + e * cb, (size_t)cb);
                            std::memcpy(hsp + k * sbb, sc.data() + e * sbb, (size_t)sbb);
                            hc[(size_t)e] = (uint8_t*)hcd + k * cb; hs[(size_t)e] = (uint8_t*)hsd + k * sbb; ++k;
                        }
                    }
                }
                for (int cls = 0; cls < 2; ++cls) {
                    std::vector<void*> pc, ps;
                    for (int64_t e = cls; e < kE; e += 2) { pc.push_back(hc[(size_t)e] ? hc[(size_t)e] : dc + e * cb); ps.push_back(hs[(size_t)e] ? hs[(size_t)e] : ds + e * sbb); }
                    g_w8p[st][p][cls] = pc; g_s8p[st][p][cls] = ps;
                    CK(hipMalloc(&w8tab[st][p][cls], pc.size() * sizeof(void*)));
                    CK(hipMemcpy(w8tab[st][p][cls], pc.data(), pc.size() * sizeof(void*), hipMemcpyHostToDevice));
                    CK(hipMalloc(&s8tab[st][p][cls], ps.size() * sizeof(void*)));
                    CK(hipMemcpy(s8tab[st][p][cls], ps.data(), ps.size() * sizeof(void*), hipMemcpyHostToDevice));
                }
            }
        }

    bool want_mxf = false, want_mxf3 = false, want_mxf3m = false;
    for (auto& f : fl) { want_mxf |= (f.on == -21 || f.on == -22) && !(f.grid & 8); want_mxf3 |= (f.on == -21 || (f.on == -22 && !(f.r & 32))) && (f.grid & 8); want_mxf3m |= f.on == -22 && (f.grid & 8) && (f.r & 32); }
    for (int db3 = 0; db3 < 4; ++db3) {   /* kt-mxf: each stage's canonical planes packed into MXF records on the device (its own copy a stage); 3 = 3-bit d, bundle-major */
        if (db3 == 2) continue;
        if (!(db3 == 3 ? want_mxf3m : db3 ? want_mxf3 : want_mxf)) continue;
        double tb = 0;
        void* scratch = nullptr; CK(hipMalloc(&scratch, 8192));
        for (int st = 0; st < stages; ++st)
            for (int p = 0; p < 2; ++p) {
                std::vector<void*> tab((size_t)kE, nullptr);
                for (int64_t e = 0; e < kE; ++e) {
                    const int cls = (int)(e & 1);
                    const int64_t Nc = g_etp ? (p == 0 ? 2 * g_W[cls] : 5120) : kProj[p].N, Kc = g_etp ? (p == 0 ? 5120 : g_W[cls]) : kProj[p].K;
                    const size_t nb = (r4d_mxf_bytes((int)Nc, (int)Kc, db3) + 255) & ~(size_t)255;
                    void* d = nullptr; CK(hipMalloc(&d, nb)); tb += (double)r4d_mxf_bytes((int)Nc, (int)Kc, db3);
                    if (const int prc = r4d_mxf_pack(g_w8p[st][p][cls][(size_t)(e / 2)], g_s8p[st][p][cls][(size_t)(e / 2)], (int)Nc, (int)Kc, d, scratch, db3, 0)) {
                        std::fprintf(stderr, "mxf pack failed (rc %d%s)\n", prc, prc == 4 ? ": an E8M0 row span > 7, the 3-bit d plane cannot hold it" : ""); return 2;
                    }
                    CK(hipDeviceSynchronize());
                    tab[(size_t)e] = d;
                }
                void** tabp = db3 == 3 ? &g_mxftab3m[st][p] : db3 ? &g_mxftab3[st][p] : &g_mxftab[st][p];
                CK(hipMalloc(tabp, (size_t)kE * 8)); CK(hipMemcpy(*tabp, tab.data(), (size_t)kE * 8, hipMemcpyHostToDevice));
            }
        CK(hipFree(scratch));
        std::printf("MXF records (%s d plane): %.1f MB over %d stages = %.1f MB a stage, all %lld experts\n", db3 == 3 ? "3-bit, bundle-major" : db3 ? "3-bit" : "8-bit", tb / 1e6, stages,
                    tb / 1e6 / stages, (long long)kE);
    }
    bool want_w4 = false;
    for (auto& f : fl) want_w4 |= f.on == -20;
    if (want_w4) {   /* kernel-team: the W4 forms' synthetic int4 weights, the ETP parity classes, each stage its own copy */
        if (!g_etp) { std::fprintf(stderr, "W4 forms need --model etp\n"); return 2; }
        for (int st = 0; st < stages; ++st)
            for (int p = 0; p < 2; ++p) {
                std::vector<void*> wp((size_t)kE), sp((size_t)kE);
                for (int cls = 0; cls < 2; ++cls) {
                    const int64_t W = g_W[cls], N = p == 0 ? 2 * W : 5120, K = p == 0 ? 5120 : W, ncls = (kE + 1 - cls) / 2;
                    const size_t cb = (size_t)(N * K / 2);
                    g_w4bytes[p][cls] = cb + (size_t)N * 4;
                    void *dw = nullptr, *ds = nullptr;
                    CK(hipMalloc(&dw, (size_t)ncls * cb)); CK(hipMalloc(&ds, (size_t)(ncls * N) * 4));
                    hipLaunchKernelGGL(kt_fill_rand, dim3(4096), dim3(256), 0, 0, (unsigned*)dw, (size_t)ncls * cb / 4, (unsigned)(0x1234 + 97 * st + 13 * p + cls));
                    hipLaunchKernelGGL(kt_fill_scale, dim3(1024), dim3(256), 0, 0, (float*)ds, (size_t)(ncls * N), (unsigned)(0x4321 + 97 * st + 13 * p + cls));
                    for (int64_t j = 0; j < ncls; ++j) { wp[(size_t)(2 * j + cls)] = (char*)dw + j * cb; sp[(size_t)(2 * j + cls)] = (char*)ds + j * N * 4; }
                }
                CK(hipMalloc(&g_w4tab[st][p], (size_t)kE * 8)); CK(hipMemcpy(g_w4tab[st][p], wp.data(), (size_t)kE * 8, hipMemcpyHostToDevice));
                CK(hipMalloc(&g_w4stab[st][p], (size_t)kE * 8)); CK(hipMemcpy(g_w4stab[st][p], sp.data(), (size_t)kE * 8, hipMemcpyHostToDevice));
            }
        CK(hipDeviceSynchronize());
        std::printf("W4 weights: synthetic int4 + f32 a channel, bytes an expert gate_up %zu / %zu, down %zu / %zu (class 0 / 1)\n",
                    g_w4bytes[0][0], g_w4bytes[0][1], g_w4bytes[1][0], g_w4bytes[1][1]);
    }
    int fails = 0;
    for (auto& ts_ : split(toks)) {
        const int64_t tk = std::atoll(ts_.c_str());
        /* routing per stage */
        std::vector<Route> rts;
        if (!g_ridx.empty()) {   /* round 242: the real top-6 ids of the first tk rows (this rank's experts), every stage */
            if (tk > (int64_t)g_ridx.size() / 6) { std::printf("tokens %lld: only %zu real rows\n", (long long)tk, g_ridx.size() / 6); continue; }
            const int64_t e0 = g_ep ? 96 * g_ep_rank : 0;
            for (int st = 0; st < stages; ++st) {
                std::vector<std::vector<int32_t>> by((size_t)kE);
                for (int64_t t = 0; t < tk; ++t)
                    for (int j = 0; j < (int)kTopK; ++j) {
                        const int64_t e = g_ridx[(size_t)(t * 6 + j)] - e0;
                        if (e >= 0 && e < kE) by[(size_t)e].push_back((int32_t)(t * kTopK + j));
                    }
                Route r; r.off.assign((size_t)(kE + 1), 0);
                for (int64_t e = 0; e < kE; ++e) {
                    const auto& v = by[(size_t)e];
                    r.off[(size_t)(e + 1)] = r.off[(size_t)e] + (int32_t)v.size();
                    r.sorted.insert(r.sorted.end(), v.begin(), v.end());
                    r.experts += !v.empty();
                    r.rmax = std::max<int64_t>(r.rmax, (int64_t)v.size());
                }
                r.live = (int64_t)r.sorted.size();
                r.sorted.resize((size_t)(tk * kTopK), -1);
                rts.push_back(r);
            }
        } else if (route == "epsynth") {   /* DRAFTER r241: every token kTopK distinct experts of kE drawn uniformly (--model etp: 384 / 6) */
            for (int st = 0; st < stages; ++st) {
                uint64_t rs = 0xE5A2Cull + (uint64_t)tk + 1000003ull * (uint64_t)st;
                auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
                std::vector<std::vector<int32_t>> by((size_t)kE);
                const int64_t NE = g_ep ? 4 * kE : kE, e0 = g_ep ? kE * g_ep_rank : 0;   /* round 242: --model ep draws over all 384 and
                                                                                         * keeps rank R's slots (as tools/dbench r238-r240) */
                for (int64_t t = 0; t < tk; ++t) {
                    std::vector<int32_t> pk;
                    while ((int64_t)pk.size() < kTopK) {
                        const int32_t e = (int32_t)(rnd() % (uint64_t)NE);
                        if (std::find(pk.begin(), pk.end(), e) == pk.end()) pk.push_back(e);
                    }
                    for (int j = 0; j < (int)kTopK; ++j)
                        if (pk[(size_t)j] >= e0 && pk[(size_t)j] < e0 + kE) by[(size_t)(pk[(size_t)j] - e0)].push_back((int32_t)(t * kTopK + j));
                }
                Route r; r.off.assign((size_t)(kE + 1), 0);
                for (int64_t e = 0; e < kE; ++e) {
                    const auto& v = by[(size_t)e];
                    r.off[(size_t)(e + 1)] = r.off[(size_t)e] + (int32_t)v.size();
                    r.sorted.insert(r.sorted.end(), v.begin(), v.end());
                    r.experts += !v.empty();
                    r.rmax = std::max<int64_t>(r.rmax, (int64_t)v.size());
                }
                r.live = (int64_t)r.sorted.size();
                r.sorted.resize((size_t)(tk * kTopK), -1);
                rts.push_back(r);
            }
        } else if (route == "synth") {
            for (int st = 0; st < stages; ++st) rts.push_back(route_synth(tk, 0, 0xD5A2Cull + (uint64_t)tk + 1000003ull * (uint64_t)st));
        } else if (quad) {
            auto recs = read_records(route.c_str(), tk, 12, rec_stride, 32);
            if ((int)recs.size() < 12) { std::printf("tokens %lld: %zu records (need 12)\n", (long long)tk, recs.size()); continue; }
            if (model == "drafter") for (int i = 0; i < 12; ++i) rts.push_back(route_counts(recs[(size_t)i], tk));
            else {
                for (int st = 0; st < 3; ++st) {
                    std::vector<int32_t> off(129, 0);
                    for (int r = 0; r < 4; ++r)
                        for (int e = 0; e < 32; ++e) {
                            const auto& q = recs[(size_t)(4 * st + r)];
                            off[(size_t)(32 * r + e + 1)] = off[(size_t)(32 * r + e)] + (q[(size_t)e + 1] - q[(size_t)e]);
                        }
                    if (off[128] > tk * kTopK) {   /* more slots than the tokens' picks: cut the last experts' rows */
                        std::printf("  stage %d: %d slots over 4 records > %lld, cut\n", st, off[128], (long long)(tk * kTopK));
                        for (auto& v : off) v = std::min<int32_t>(v, (int32_t)(tk * kTopK));
                    }
                    rts.push_back(route_counts(off, tk));
                }
            }
        } else {
            auto recs = route_x7.empty() ? read_records(route.c_str(), tk, stages, rec_stride)
                                         : read_records_x7(route.c_str(), tk, stages, rec_stride, g_rec_start);
            if ((int)recs.size() < stages) { std::printf("tokens %lld: %zu records in %s (need %d)\n", (long long)tk, recs.size(), route.c_str(), stages); continue; }
            for (int st = 0; st < stages; ++st) rts.push_back(route_counts(recs[(size_t)st], tk));
        }
        std::vector<Call> calls;
        for (int st = 0; st < stages; ++st)
            for (int p = 0; p < 2; ++p) {
                const Proj& P = kProj[p];
                Call c; c.rt = rts[(size_t)st]; c.p = p; c.stage = st;
                const int64_t TR = (int64_t)c.rt.sorted.size(), AR = P.sorted_rows ? TR : tk, rb = P.K / 32 * 17;
                std::vector<uint16_t> hx((size_t)(AR * P.K));
                uint64_t rs = 0x777ull + (uint64_t)tk + 7919ull * (uint64_t)(2 * st + p);
                for (auto& v : hx) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; v = h_to_bf16((float)((int)(rs % 2001) - 1000) / 250.0f); }
                if (!g_xreal.empty() && p == 0 && P.K == 5120 && AR <= g_xrows)   /* round 242: the real MoE input rows */
                    std::memcpy(hx.data(), g_xreal.data(), hx.size() * 2);
                void *dx, *dso, *dof, *dy;
                CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
                CK(hipMalloc(&dso, (size_t)TR * 4)); CK(hipMemcpy(dso, c.rt.sorted.data(), (size_t)TR * 4, hipMemcpyHostToDevice));
                CK(hipMalloc(&dof, (size_t)(kE + 1) * 4)); CK(hipMemcpy(dof, c.rt.off.data(), (size_t)(kE + 1) * 4, hipMemcpyHostToDevice));
                c.ybytes = (size_t)(TR * P.N) * 2;
                CK(hipMalloc(&dy, c.ybytes)); c.y = dy;
                c.ts = { T(dx, RAD_BF16, { AR, P.K }), T(wtab[st][p], RAD_U8, { kE, P.N, rb }), T(dso, RAD_I32, { TR }),
                         T(dof, RAD_I32, { kE + 1 }), T(dy, RAD_BF16, { TR, P.N }) };
                c.ts[1].stride[0] = 0;   /* a table of expert pointers, as the engine hands them */
                c.ps = { PI("M", tk), PI("N", P.N), PI("K", P.K), PI("n_expert", kE), PI("top_k", kTopK),
                         PS("a_order", P.sorted_rows ? "sorted" : "token"), PS("type", "mxfp4"), PS("dtype", "bf16") };
                c.a.t = c.ts.data(); c.a.n_t = (int)c.ts.size(); c.a.p = c.ps.data(); c.a.n_p = (int)c.ps.size(); c.a.world_size = 1;
                c.gemv = tk <= 16 || gemv_order;
                if (want_a8) {
                    c.AR = AR; c.K = P.K; c.N = P.N;
                    CK(hipMalloc(&c.aq, (size_t)(AR * P.K))); CK(hipMalloc(&c.as, (size_t)(AR * (P.K / 128)) * 4));
                    for (int cls = 0; cls < 2; ++cls) { c.w8[cls] = w8tab[st][p][cls]; c.s8[cls] = s8tab[st][p][cls]; }
                    if (want_w4)   /* kernel-team: W4 work items (expert, first row of an MT x 16-row block) */
                        for (int mi = 0; mi < 3; ++mi) {
                            const int mt = 1 << mi;
                            std::vector<int2> wk;
                            for (int64_t e = 0; e < kE; ++e) {
                                const int ne = c.rt.off[(size_t)e + 1] - c.rt.off[(size_t)e];
                                for (int r0 = 0; r0 < ne; r0 += 16 * mt) wk.push_back(int2{ (int)e, r0 });
                            }
                            c.w4n[mi] = (int)wk.size();
                            if (!wk.empty()) { CK(hipMalloc(&c.w4work[mi], wk.size() * sizeof(int2))); CK(hipMemcpy(c.w4work[mi], wk.data(), wk.size() * sizeof(int2), hipMemcpyHostToDevice)); }
                        }
                    if (want_mxf || want_mxf3 || want_mxf3m) {   /* kt-mxf: one work-list buffer a stage, sized for 16-row blocks (the largest list) */
                        c.mxcap16 = r4d_mxf_items_cap((int)kE, (int)TR, 16);
                        if (p == 0) CK(hipMalloc((void**)&c.mxitems, (size_t)(2 + 2 * c.mxcap16) * 4));
                        else c.mxitems = calls.back().mxitems;
                    }
                    c.ps8 = { PI("N", g_etp && p == 0 ? 2 * g_W[0] : P.N), PI("K", g_etp && p == 1 ? g_W[0] : P.K), PI("n_expert", kE),
                              PI("top_k", kTopK), PI("group", 128), PS("a_order", P.sorted_rows ? "sorted" : "token"), PI("parts", p == 0 ? 2 : 1),
                              PI("N_odd", g_etp && p == 0 ? 2 * g_W[1] : P.N), PI("K_odd", g_etp && p == 1 ? g_W[1] : P.K) };
                }
                calls.push_back(std::move(c));
            }
        for (auto& c : calls) { c.a.t = c.ts.data(); c.a.p = c.ps.data(); }
        for (size_t i = 0; i + 1 < calls.size(); ++i)   /* round 2: a stage's gate_up -> down links */
            if (calls[i].p == 0 && calls[i + 1].p == 1 && calls[i].stage == calls[i + 1].stage) {
                calls[i].dn = &calls[i + 1]; calls[i + 1].guy = calls[i].y; calls[i + 1].gup = &calls[i];
                if (want_a8 && !calls[i].mxsync) { const size_t nb = (size_t)(4 + 2 * (calls[i].mxcap16 + 64)) * 4; CK(hipMalloc((void**)&calls[i].mxsync, nb)); CK(hipMemset(calls[i].mxsync, 0, nb)); }
            }
        if (g_stress_share && !calls.empty()) { g_sync_shared = calls[0].mxsync; std::printf("V2 stress-share: one chain counter buffer for all stages (%p), one epoch\n", (void*)g_sync_shared); }
        if (model == "main" || g_ep) std::printf("== tokens %lld (main model rows, %lld slots%s):", (long long)tk, (long long)(tk * kTopK), g_ep ? ", EP rank's 96 whole experts" : "");
        else std::printf("== tokens %lld (%lld sequences x 5):", (long long)tk, (long long)(tk / 5));
        for (int st = 0; st < stages; ++st) std::printf(" stage %d live %lld experts, %lld slots, run max %lld;", st, (long long)rts[(size_t)st].experts, (long long)rts[(size_t)st].live, (long long)rts[(size_t)st].rmax);
        std::printf("\n");
        {   /* --hostmap: live experts read from host memory, and their bytes a pass (both projections; MXFP4 = 17 bytes a 32) */
            long long hl = 0, ll = 0;
            for (int st = 0; st < stages; ++st)
                for (int64_t e = 0; e < kE; ++e) {
                    const bool live = rts[(size_t)st].off[(size_t)e + 1] > rts[(size_t)st].off[(size_t)e];
                    ll += live; hl += live && g_hsel[(size_t)st][(size_t)e];
                }
            std::printf("   HOSTMAP live experts host-mapped %lld of %lld (%.1f %%), host-mapped live bytes a pass %.1f MB of %.1f MB\n", hl, ll,
                        ll ? 100.0 * hl / ll : 0.0, (double)hl * (double)(ebytes[0] + ebytes[1]) / 1e6, (double)ll * (double)(ebytes[0] + ebytes[1]) / 1e6);
        }
        std::vector<std::vector<uint8_t>> ref(calls.size()), outa8(calls.size()), outi8(calls.size()), outmx(calls.size());
        double stock_pass = 0;
        for (const Form& f : fl) {
            apply_form(f);
            /* correctness: each call once, bytes vs the stock path's */
            bool same = true; std::string formdesc;
            DiffStats dst, dstp[2]; long long rbn = 0; int rb_fail = 0, vs_a8 = 0, vs_a8_n = 0, vs_i8 = 0, vs_i8_n = 0;
            ChkStats chk;
            int vs_mx = 0, vs_mx_n = 0; long long nd6 = 0, xhn = 0, xhf = 0; RelErr ea8[2];
            std::vector<uint8_t> prev_got;
            std::vector<std::vector<uint8_t>> firsts(calls.size());   /* verifier r2: --stress reference outputs */
            std::string hashes;   /* FNV-1a 64 of each call's whole output: two processes compare byte for byte */
            for (size_t i = 0; i < calls.size(); ++i) {
                if (!g_xreal.empty() && calls[i].p == 1 && i > 0 && !prev_got.empty()) {   /* round 242: the chain -- this form's own gate_up -> SwiGLU */
                    std::vector<uint16_t> h;
                    swiglu_rows(prev_got, kProj[0].N, calls[i].rt.sorted, kProj[1].K, &h);
                    CK(hipMemcpy(calls[i].ts[0].data, h.data(), h.size() * 2, hipMemcpyHostToDevice));
                }
                CK(hipMemsetAsync(calls[i].y, 0xff, calls[i].ybytes, s));
                static const void* dlog[16];
                r4d_dispatch_log = dlog; r4d_dispatch_cap = 16; r4d_dispatch_n = 0;
                const int rc = calls[i].launch(s);
                r4d_dispatch_log = nullptr;
                if (i < 2 && r4d_dispatch_n > 0) std::printf("             %s %s: last kernel %p (%d launches)\n", f.name.c_str(), kProj[calls[i].p].name,
                                                            dlog[std::min(r4d_dispatch_n, 16) - 1], r4d_dispatch_n);
                CK(hipStreamSynchronize(s));
                if (rc != 0) { std::printf("  %s: call %zu rc %d\n", f.name.c_str(), i, rc); same = false; continue; }
                if (g_r2) formdesc = std::string("kt-mxf2 MXF round-2 rule (") + (g_r2_qi ? "quant+items one launch" : "quant, items") + (g_r2_fuse ? ", SwiGLU+quant fused in gate_up" : "") + (g_r2_big ? ", 128-row items at prefill" : "") + ")";
                else if (g_mxf) formdesc = "kt-mxf MXF (fragment-order release bytes, fp8 WMMA, no LDS operands)";
                else if (g_w4) formdesc = "kernel-team W4A8 INT4 (synthetic weights)";
                else if (g_a8) { formdesc = g_a8 == 3 ? "r4d_quant_act_fp8 only" : f.on == -13 ? "iu8 twin, pinned form" : f.on == -12 ? "iu8 twin (r4d_rad_moe_mxfp4, int8 activations)" : f.on == -8 ? "moe_gemm_mxfp4a8, pinned form" : "moe_gemm_mxfp4a8 (r4d_rad_moe_mxfp4)"; }
                else {
                    if (i == 0 && f.on != 0) formdesc = r4d_mx_mr_last();
                    if (f.on != 0 && i > 0 && formdesc != r4d_mx_mr_last()) formdesc += std::string(" / ") + r4d_mx_mr_last();
                }
                if (g_a8 == 3) continue;
                std::vector<uint8_t> got(calls[i].ybytes);
                CK(hipMemcpy(got.data(), calls[i].y, calls[i].ybytes, hipMemcpyDeviceToHost));
                if (calls[i].p == 0) prev_got = got;
                if (g_i8 && g_i8check && calls[i].stage == 0) check_i8(calls[i], got, &chk);
                const bool fzg = g_r2 && g_r2_fuse && calls[i].p == 0;   /* round 2: a fused gate_up writes no bf16 output (its h is the down call's input) */
                const bool chainb = calls[i].p == 1 && i > 0 && ((g_r2 && g_r2_fuse) || (g_swq && !g_i8 && (g_mxf || g_a8)));
                if (g_stress > 0 && tk <= 128 && !fzg) firsts[i] = got;
                if (fzg) { hashes += " (fused)"; continue; }
                if (g_mxf && g_mxf_mode == 0) {   /* kt-mxf: vs the first MXF arm (bytes), vs the a8 arm (values), host check, cross-height */
                    const size_t nv = (size_t)(calls[i].rt.live * kProj[calls[i].p].N);
                    if (g_mxf_mode == 0) {
                        if (outmx[i].empty()) outmx[i] = got;
                        else { vs_mx += std::memcmp(got.data(), outmx[i].data(), std::min(nv * 2, got.size())) ? 1 : 0; vs_mx_n++; }
                    }
                    if (!outa8[i].empty()) rel_err(outa8[i], got, nv, &ea8[calls[i].p]);
                    if (g_mxfchk && calls[i].stage == 0) check_mxf(calls[i], got, &chk, &nd6);
                    if (g_xh && calls[i].stage == 0 && !g_xreal.empty()) xh_check(f.name + "/" + kProj[calls[i].p].name, calls[i], got, &xhn, &xhf);
                }
                if (g_i8) {
                    const size_t nv = (size_t)(calls[i].rt.live * kProj[calls[i].p].N) * 2;
                    if (outi8[i].empty()) outi8[i] = got;
                    else { vs_i8 += std::memcmp(got.data(), outi8[i].data(), std::min(nv, got.size())) ? 1 : 0; vs_i8_n++; }
                }
                {
                    uint64_t h = 1469598103934665603ull;
                    for (uint8_t v : got) { h ^= v; h *= 1099511628211ull; }
                    char hb[40]; std::snprintf(hb, sizeof hb, " %016llx", (unsigned long long)h); hashes += hb;
                }
                const bool a8ref = (f.on == -3 || f.on == -11) && outa8[i].empty();
                if (a8ref) outa8[i] = got;
                if ((f.on == -3 || f.on == -6 || f.on == -8 || f.on == -9 || f.on == -11) && !a8ref && !outa8[i].empty()) {
                    const size_t nv = (size_t)(calls[i].rt.live * kProj[calls[i].p].N) * 2;
                    vs_a8 += std::memcmp(got.data(), outa8[i].data(), std::min(nv, got.size())) ? 1 : 0;
                    vs_a8_n++;
                }
                if (f.on == 0) ref[i] = got;
                else if (!ref[i].empty() && got != ref[i]) {
                    same = false;
                    diff_stats(ref[i], got, &dst, (size_t)(calls[i].rt.live * kProj[calls[i].p].N));
                    diff_stats(ref[i], got, &dstp[calls[i].p], (size_t)(calls[i].rt.live * kProj[calls[i].p].N));
                }
                if (f.on != 0 && g_rb && g_a8 != 2) {
                    rb_fail += chainb ? rule_b_chain(calls[i - 1], calls[i], s, got, &rbn) : rule_b_check(calls[i], s, got, &rbn);
                    /* round 2: rule_b_check leaves its last (permuted) run in the call's output; a --swq down call reads the gate_up
                     * output, so the gate_up call runs once more with the stage's own routing */
                    if (!chainb && g_swq && calls[i].p == 0 && calls[i].dn) { calls[i].launch(s); CK(hipStreamSynchronize(s)); }
                }
            }
            /* timing: passes back to back, an event before each call */
            const size_t nc = calls.size();
            std::vector<hipEvent_t> ev((nc + 1) * (size_t)iters);
            for (auto& e : ev) CK(hipEventCreate(&e));
            for (int w = 0; w < 5; ++w) for (auto& c : calls) c.launch(s);
            if (g_warm_ms > 0) {   /* kernel-team --warm-ms: this form's passes back to back for MS ms first (as perfmoe warms), so every
                                    * form is timed in the card's sustained clock / power state at the 210 W cap */
                hipEvent_t w0, w1; CK(hipEventCreate(&w0)); CK(hipEventCreate(&w1));
                float wms = 0; CK(hipEventRecord(w0, s));
                for (int guard = 0; guard < 100000 && wms < g_warm_ms; ++guard) {
                    for (auto& c : calls) c.launch(s);
                    CK(hipEventRecord(w1, s)); CK(hipEventSynchronize(w1)); CK(hipEventElapsedTime(&wms, w0, w1));
                }
                CK(hipEventDestroy(w0)); CK(hipEventDestroy(w1));
            }
            for (int it = 0; it < iters; ++it) {
                for (size_t i = 0; i < nc; ++i) { CK(hipEventRecord(ev[(size_t)it * (nc + 1) + i], s)); calls[i].launch(s); }
                CK(hipEventRecord(ev[(size_t)it * (nc + 1) + nc], s));
            }
            CK(hipStreamSynchronize(s));
            std::vector<std::vector<float>> t(nc);
            std::vector<float> pass;
            for (int it = 0; it < iters; ++it) {
                float tot = 0;
                for (size_t i = 0; i < nc; ++i) {
                    float ms = 0; CK(hipEventElapsedTime(&ms, ev[(size_t)it * (nc + 1) + i], ev[(size_t)it * (nc + 1) + i + 1]));
                    t[i].push_back(ms * 1000.f); tot += ms * 1000.f;
                }
                pass.push_back(tot);
            }
            for (auto& e : ev) CK(hipEventDestroy(e));
            /* kernel-team: the same passes with events only at the pass edges (as perfmoe times its layers) */
            std::vector<float> pass2;
            {
                std::vector<hipEvent_t> pe((size_t)iters + 1);
                for (auto& e : pe) CK(hipEventCreate(&e));
                for (int w = 0; w < 2; ++w) for (auto& c : calls) c.launch(s);
                CK(hipEventRecord(pe[0], s));
                for (int it = 0; it < iters; ++it) { for (auto& c : calls) c.launch(s); CK(hipEventRecord(pe[(size_t)it + 1], s)); }
                CK(hipStreamSynchronize(s));
                for (int it = 0; it < iters; ++it) { float ms = 0; CK(hipEventElapsedTime(&ms, pe[(size_t)it], pe[(size_t)it + 1])); pass2.push_back(ms * 1000.f); }
                for (auto& e : pe) CK(hipEventDestroy(e));
            }
            auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return (double)v[v.size() / 2]; };
            const double pm = med(pass);
            {
                std::vector<float> a = pass, b = pass2; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                double gu = 0, dn = 0, wb = 0, wb4 = 0; long long live = 0;
                for (size_t i = 0; i < calls.size(); ++i) {
                    (calls[i].p == 0 ? gu : dn) += med(t[i]);
                    wb += (double)calls[i].rt.experts * (double)ebytes[calls[i].p];
                    if (calls[i].p == 0) live += calls[i].rt.experts;
                    for (int64_t e = 0; e < kE; ++e)
                        if (calls[i].rt.off[(size_t)e + 1] > calls[i].rt.off[(size_t)e]) wb4 += (double)g_w4bytes[calls[i].p][e & 1];
                }
                std::printf("KTR warm=%.0f form=%s tok=%lld ev_chain=%.1f ev_min=%.1f ev_max=%.1f pe_chain=%.1f pe_min=%.1f pe_max=%.1f gu=%.1f dn=%.1f live=%lld mxMB=%.1f w4MB=%.1f iters=%d\n",
                            g_warm_ms, f.name.c_str(), (long long)tk, pm / stages, a.front() / stages, a.back() / stages, med(pass2) / stages, b.front() / stages,
                            b.back() / stages, gu / stages, dn / stages, live, wb / 1e6 / stages, wb4 / 1e6 / stages, iters);
            }
            if (g_stress > 0 && tk <= 128) {   /* verifier r2: N passes, every call's live rows compared on the device after it */
                std::vector<void*> dref(nc, nullptr);
                unsigned long long* dbad = nullptr;
                CK(hipMalloc(&dbad, nc * 8)); CK(hipMemset(dbad, 0, nc * 8));
                size_t ncmp = 0;
                for (size_t i = 0; i < nc; ++i)
                    if (!firsts[i].empty()) { CK(hipMalloc(&dref[i], firsts[i].size())); CK(hipMemcpy(dref[i], firsts[i].data(), firsts[i].size(), hipMemcpyHostToDevice)); ++ncmp; }
                hipEvent_t s0, s1; CK(hipEventCreate(&s0)); CK(hipEventCreate(&s1)); CK(hipEventRecord(s0, s));
                for (int it = 0; it < g_stress; ++it)
                    for (size_t i = 0; i < nc; ++i) {
                        if (calls[i].launch(s)) { std::printf("V2STRESS launch rc != 0\n"); break; }
                        if (dref[i]) {
                            const size_t nv = (size_t)calls[i].rt.live * (size_t)kProj[calls[i].p].N * 2 / 16;
                            hipLaunchKernelGGL(v2_cmp_kernel, dim3(256), dim3(256), 0, s, (const uint4*)calls[i].y, (const uint4*)dref[i], nv, dbad + i);
                        }
                    }
                CK(hipEventRecord(s1, s)); CK(hipStreamSynchronize(s));
                float sms = 0; CK(hipEventElapsedTime(&sms, s0, s1));
                std::vector<unsigned long long> hb(nc, 0);
                CK(hipMemcpy(hb.data(), dbad, nc * 8, hipMemcpyDeviceToHost));
                unsigned long long tot = 0; std::string per;
                for (size_t i = 0; i < nc; ++i) { tot += hb[i]; char b[48]; std::snprintf(b, sizeof b, " s%d.%s=%llu%s", calls[i].stage, kProj[calls[i].p].name, hb[i], dref[i] ? "" : "(nc)"); per += b; }
                std::printf("V2STRESS form=%s tok=%lld passes=%d share=%d compared_calls=%zu launches_per_pass=%zu bad16B=%llu |%s | %.1f ms\n", f.name.c_str(), (long long)tk,
                            g_stress, g_stress_share, ncmp, nc, tot, per.c_str(), sms);
                if (tot) ++fails;
                for (auto* d : dref) if (d) hipFree(d);
                hipFree(dbad); CK(hipEventDestroy(s0)); CK(hipEventDestroy(s1));
            }
            if (f.on == 0) stock_pass = pm;
            double bytes = 0;
            for (auto& c : calls) bytes += (double)c.rt.experts * (double)ebytes[c.p];
            std::printf("  %-10s pass %8.1f us (x%.2f vs stock) %6.0f GB/s of live experts | bytes %s | %s\n", f.name.c_str(), pm,
                        stock_pass > 0 ? stock_pass / pm : 0.0, bytes / (pm * 1e3), f.on == 0 ? "reference" : same ? "IDENTICAL" : "DIFFER",
                        formdesc.c_str());
            std::printf("             a layer-chain (gate_up + down) %.1f us; live-expert bytes a pass %.1f MB (%.2f MB a live expert-chain)\n",
                        pm / stages, bytes / 1e6, (double)(ebytes[0] + ebytes[1]) / 1e6);
            if (!same)
                std::printf("             vs stock: %lld of %lld values differ, max %d bf16 ulp, max |d| / max |ref| %.3g, mean |d| / mean |ref| %.3g, rms rel %.3g\n",
                            dst.ndiff, dst.n, dst.maxulp, dst.maxref > 0 ? dst.maxabs / dst.maxref : 0.0,
                            dst.aref > 0 ? dst.adiff / dst.aref : 0.0,
                            dst.n > 0 && dst.sref > 0 ? std::sqrt(dst.sdiff / dst.sref) : 0.0);
            if (vs_a8_n) std::printf("             vs the a8 arm (quant_act_fp8 + moe_gemm_mxfp4a8 on the canonical planes): %s (%d of %d calls differ in live rows)\n",
                                     vs_a8 ? "DIFFER" : "IDENTICAL", vs_a8, vs_a8_n);
            if (vs_a8) ++fails;
            if (vs_i8_n) std::printf("             vs the first iu8 arm: %s (%d of %d calls differ in live rows)\n", vs_i8 ? "DIFFER" : "IDENTICAL", vs_i8, vs_i8_n);
            if (vs_i8) ++fails;
            if (vs_mx_n) std::printf("             vs the first MXF arm: %s (%d of %d calls differ in live rows)\n", vs_mx ? "DIFFER" : "IDENTICAL", vs_mx, vs_mx_n);
            if (vs_mx) ++fails;
            for (int pp = 0; pp < 2; ++pp)
                if (ea8[pp].n) std::printf("             MXF vs the a8 arm %s (same fp8 activations): rms rel %.4g (%lld values)\n", kProj[pp].name,
                                           ea8[pp].sr > 0 ? std::sqrt(ea8[pp].sd / ea8[pp].sr) : 0.0, ea8[pp].n);
            if (xhn || (g_xh && g_mxf)) std::printf("             cross-height rule B (stage 0 rows by slot vs the first height): %s (%lld of %lld rows differ)\n",
                                                    xhf ? "FAIL" : "IDENTICAL", xhf, xhn);
            if (xhf) ++fails;
            if (g_mxf && chk.n) {
                std::printf("             mxfcheck (stage 0, host double on the device-quantised e4m3 rows x release planes): %lld values (%lld in rows of E8M0 span >= 6), rms rel %.3g, max rel %.3g, %lld beyond 2 bf16 ulp\n",
                            chk.n, nd6, chk.sr > 0 ? std::sqrt(chk.sd / chk.sr) : 0.0, chk.maxrel, chk.nbig);
                if (chk.sr > 0 && std::sqrt(chk.sd / chk.sr) > 0.01) ++fails;
                chk.n = 0;
            }
            if (chk.n) {
                std::printf("             i8check (stage 0, host int64 sums x scales in double on the device-quantised rows): %lld values, rms rel %.3g, max rel %.3g, %lld beyond 2 bf16 ulp\n",
                            chk.n, chk.sr > 0 ? std::sqrt(chk.sd / chk.sr) : 0.0, chk.maxrel, chk.nbig);
                if (chk.sr > 0 && std::sqrt(chk.sd / chk.sr) > 0.01) ++fails;
            }
            if (!same && f.on != 0)
                for (int pp = 0; pp < 2; ++pp)
                    if (dstp[pp].n)
                        std::printf("             vs stock %s%s: rms rel %.4g, mean |d| / mean |ref| %.4g, max |d| / max |ref| %.3g (%lld values)\n", kProj[pp].name,
                                    !g_xreal.empty() && pp == 1 ? " (CHAIN: this form's own gate_up -> SwiGLU -> down)" : "",
                                    dstp[pp].sref > 0 ? std::sqrt(dstp[pp].sdiff / dstp[pp].sref) : 0.0, dstp[pp].aref > 0 ? dstp[pp].adiff / dstp[pp].aref : 0.0,
                                    dstp[pp].maxref > 0 ? dstp[pp].maxabs / dstp[pp].maxref : 0.0, dstp[pp].n);
            if (f.on != 0 && g_rb)
                std::printf("             rule B: %s (repeat + rows reversed within experts + every 3rd slot dropped: %lld rows compared)\n",
                            rb_fail ? "FAIL" : "deterministic and placement-invariant", rbn);
            if (rb_fail) ++fails;
            if (!hashes.empty()) std::printf("             out hash:%s\n", hashes.c_str());
            std::printf("             calls us:");
            for (size_t i = 0; i < nc; ++i) {
                const double m = med(t[i]);
                std::printf(" s%d.%s %.1f (%.0f GB/s)", calls[i].stage, kProj[calls[i].p].name, m,
                            (double)calls[i].rt.experts * (double)ebytes[calls[i].p] / (m * 1e3));
            }
            std::printf("\n");
            if (quad && model == "drafter" && nc == 24) {   /* EP: a stage = the slowest of its 4 ranks */
                double crit = 0, mean = 0;
                std::string per;
                for (int st = 0; st < 3; ++st) {
                    double mx = 0, sm = 0;
                    for (int r = 0; r < 4; ++r) { const size_t i = (size_t)(2 * (4 * st + r)); const double v = med(t[i]) + med(t[i + 1]); mx = std::max(mx, v); sm += v; }
                    crit += mx; mean += sm / 4;
                    per += fmt_stage(st, mx, sm / 4);
                }
                std::printf("             EP (4 ranks' records a stage): critical (slowest rank a stage) %.1f us a pass, mean rank %.1f |%s\n", crit, mean, per.c_str());
            }
            if (f.on != 0 && !same && !((f.h >= 1024 || f.on == -2 || f.on == -6) && g_rb) && f.on > -3) ++fails;
            std::fflush(stdout);
        }
        apply_form(fl[0]);
        for (auto& c : calls) { hipFree(c.ts[0].data); hipFree(c.ts[2].data); hipFree(c.ts[3].data); hipFree(c.y); if (c.aq) hipFree(c.aq); if (c.as) hipFree(c.as); for (auto* w : c.w4work) if (w) hipFree(w); if (c.p == 0 && c.mxitems) hipFree(c.mxitems); }
    }
    std::printf("DBVERDICT %s\n", fails ? "SOME FORM DIFFERS" : "all forms byte-identical to the stock path");
    return fails ? 1 : 0;
}
