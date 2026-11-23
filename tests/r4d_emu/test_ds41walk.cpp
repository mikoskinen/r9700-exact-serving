/* tests/r4d_emu: lever W1 (RADIANCE_DS41_DSPARK_WALK), DeepSeek-V4.1's DSpark Markov walk over the whole
 * vocabulary, on the host SIMT emulator.
 *
 * dspark_walk_step (libr4d/r4d_ds41_walk.hip) runs one walk step on one rank's vocabulary shard; deepseek41
 * issues it `steps` + 1 times with an all_gather of the per-rank keys between steps. This test runs that
 * sequence for W = 1 .. 4 ranks (the shards as deepseek41 splits the vocabulary, shard_begin / shard_extent;
 * the gather as all_gather moves the bytes: rank w's key of sequence s at [s][w]) and holds every rank's
 * tokens to a plain host walk byte for byte:
 *
 *   prev = anchor; for l: u = pred[prev] (zeros for an id outside the vocabulary);
 *     tok[l] = the first v (lowest id) with the greatest logits[l][v] + fma-chain_r(u[r], succ[v][r]),
 *              NaN scores skipped, no score at all -> 0;  prev = tok[l]
 *
 * Cases: random tables and logits (bf16-valued logits, so equal logits are common) at ranks 32 / 64 / 256, one
 * to eleven sequences (two passes of eight), anchors in and out of the vocabulary; forced ties -- the same score
 * at two ids in different shards and in one shard, -0 against +0, an out-of-vocabulary predecessor (scores =
 * logits); NaN and -inf logits, a row of NaN only. Each case also checks the tokens' padding columns are left
 * alone. With RADIANCE_DS41_WALK_TABLES=<dir> (markov_w1.bf16 / markov_w2.bf16: the checkpoint's
 * mtp.2.markov_head embed / head tables, [129280, 256] bf16 each, extracted from the .rad) the real tables run
 * at the real vocabulary over four ranks, random seeds, plus a forced cross-shard tie on them, and the test
 * prints where in the head's own order each walked token sat (how often the walk leaves the head's top 32).
 *
 * Every case runs both forms of the kernel -- form 0 (a thread reads its own succ row) and form 1 (lever W1b: the block's
 * rows staged through LDS in 64-element chunks as whole lines) -- and requires every rank's key of every step (the
 * score's bits) to be the same in both, besides the tokens matching the plain walk.
 *
 * THE GATHER (10.11.2026: the first full-vocabulary query pass on the cards died in ar_gather_4rank, "refused op
 * 'all_gather' ... numel=16 dtype=f32 row=2" -- an 8-byte key a row, where libr4d's all-gather moves whole 16-byte
 * words a row): the keys now travel in 16-byte slots, and every case above runs the planes at deepseek41's geometry
 * (ds41_walk_geom.h). The last section builds, from that same header, the all_gather operands deepseek41 issues
 * between steps -- every world 2 / 3 / 4 / 8, sequences a pass 1 .. 16, every sequence count S and step, at a
 * 256-byte-aligned plane as the arena places it -- and holds each to libr4d's own launch-time admission of the
 * gather rows (r4d_ar_gather_admit.h, which ar_gather_wide_setup calls); the 8-byte geometry that failed on the
 * cards must be refused there. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "ref_host.h"
#include "r4d_ar_gather_admit.h"
#include "../../arch/deepseek41/ds41_walk_geom.h"
#include <algorithm>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include "r4d_ar_wide.h"   /* lever W1P's twin: R4D_AR_WIDE_MAX_BLOCKS, the instance's counter layout */

extern "C" void r4d_conf_cnf(int on);   /* lever CNF (DRAFTER round 67): conf_cnf_kernel, the same bytes */
/* lever W1P (DRAFTER round 127; DECODE review W46): the WMMA walk step whose last block gathers the keys (r4d_ds41_walk.hip) */
extern "C" int r4d_ds41_walk_ag_launch(const RadArgs* a, RadStream stream, const long* ps, const long* pf, long my_scratch,
                                       long my_flags, long seq_ctrs, long slot16, int rank, int drain, int acq, int pub);
extern "C" void r4d_walk_wm(int on);
extern "C" void r4d_walk_geo(int le, int pf, int tpw);

namespace {

int64_t per_rank(int64_t total, int world) {   /* arch/common/rad_arch.h vocab_per_rank */
    if (total % world == 0) return total / world;
    const int64_t per = (total + world - 1) / world;
    return (per + 127) / 128 * 128;
}
int64_t sh_begin(int64_t total, int world, int rank) {
    const int64_t b = per_rank(total, world) * rank;
    return b < total ? b : total;
}
int64_t sh_extent(int64_t total, int world, int rank) {
    const int64_t b = sh_begin(total, world, rank), e = std::min(total, b + per_rank(total, world));
    return e > b ? e - b : 0;
}

struct Walk {
    int V = 0, R = 0, S = 0, steps = 5, astride = 5;
    const uint16_t* w1 = nullptr;          /* pred [V, R] */
    const uint16_t* w2 = nullptr;          /* succ [V, R] */
    std::vector<float> logits;             /* [S * steps, V] */
    std::vector<int32_t> anchor;           /* [(S - 1) * astride + 1] */
};

/* The plain walk: every id, in order. */
std::vector<int32_t> ref_walk(const Walk& w) {
    std::vector<int32_t> out((size_t)w.S * w.steps);
    std::vector<float> u((size_t)w.R);
    for (int s = 0; s < w.S; ++s) {
        int32_t prev = w.anchor[(size_t)s * w.astride];
        for (int l = 0; l < w.steps; ++l) {
            const bool ok = prev >= 0 && prev < w.V;
            for (int r = 0; r < w.R; ++r) u[(size_t)r] = ok ? b2f(w.w1[(size_t)prev * w.R + r]) : 0.0f;
            const float* lg = w.logits.data() + (size_t)(s * w.steps + l) * w.V;
            bool have = false;
            float best = 0.0f;
            int32_t tok = 0;
            for (int v = 0; v < w.V; ++v) {
                const uint16_t* row = w.w2 + (size_t)v * w.R;
                float acc = 0.0f;
                for (int r = 0; r < w.R; ++r) acc = std::fma(u[(size_t)r], b2f(row[r]), acc);
                const float sc = lg[v] + acc;
                if (std::isnan(sc)) continue;
                if (!have || sc > best) { have = true; best = sc; tok = v; }
            }
            out[(size_t)s * w.steps + l] = tok;
            prev = tok;
        }
    }
    return out;
}

RadTensor mat(void* d, uint32_t dt, int64_t r, int64_t c, int64_t pitch) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}
RadTensor vec(void* d, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}
RadParam pint(const char* k, int64_t v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }

int g_cases = 0, g_fails = 0;

/* The sharded walk over W ranks as deepseek41 issues it; every rank's tokens (pitch steps + 2, padding
 * sentinel -77) into `tok[w]`. Returns false on a refused launch. */
bool sharded_walk(const Walk& w, int W, std::vector<std::vector<int32_t>>& tok, std::string* why, int form = 0,
                  std::vector<uint64_t>* keylog = nullptr, std::vector<uint64_t>* plane = nullptr, int64_t wseqs = 0,
                  int64_t ppitch = 0) {
    const int S = w.S, steps = w.steps, tp = steps + 2;
    std::vector<std::vector<float>> lg((size_t)W);
    std::vector<int64_t> beg((size_t)W), ext((size_t)W), lp((size_t)W);
    for (int r = 0; r < W; ++r) {
        beg[(size_t)r] = sh_begin(w.V, W, r);
        ext[(size_t)r] = sh_extent(w.V, W, r);
        lp[(size_t)r] = std::max<int64_t>(1, ext[(size_t)r] + 3);       /* a padded pitch */
        lg[(size_t)r].assign((size_t)(S * steps) * lp[(size_t)r], 1e30f);
        for (int i = 0; i < S * steps; ++i)
            for (int64_t j = 0; j < ext[(size_t)r]; ++j)
                lg[(size_t)r][(size_t)(i * lp[(size_t)r] + j)] = w.logits[(size_t)i * w.V + beg[(size_t)r] + j];
    }
    tok.assign((size_t)W, std::vector<int32_t>((size_t)S * tp, -77));
    /* 16-byte key slots (ds41_walk_geom.h): keys [S, kSlot] f32 = [S][2] u64, gath [S, W * kSlot] = [S][2 W] u64 */
    const int64_t KC = ds41walk::keys_cols(), GC = ds41walk::gath_cols(W), U = ds41walk::kSlot / 2;
    std::vector<std::vector<uint64_t>> keys((size_t)W, std::vector<uint64_t>((size_t)S * U));
    std::vector<uint64_t> gath((size_t)S * W * U, 0);
    for (int step = 0; step <= steps; ++step) {
        for (int r = 0; r < W; ++r) {
            std::fill(keys[(size_t)r].begin(), keys[(size_t)r].end(), 0ull);
            RadTensor t[7] = {
                mat(lg[(size_t)r].data(), RAD_F32, (int64_t)S * steps, ext[(size_t)r], lp[(size_t)r]),
                vec((void*)w.anchor.data(), RAD_I32, (int64_t)w.anchor.size()),
                step > 0 ? mat(gath.data(), RAD_F32, S, GC, GC) : RadTensor{},
                mat((void*)w.w1, RAD_BF16, w.V, w.R, w.R),
                mat((void*)w.w2, RAD_BF16, w.V, w.R, w.R),
                step < steps ? mat(keys[(size_t)r].data(), RAD_F32, S, KC, KC) : RadTensor{},
                mat(tok[(size_t)r].data(), RAD_I32, S, steps, tp),
            };
            RadParam p[11] = { pint("M", S), pint("step", step), pint("steps", steps), pint("rank", w.R),
                               pint("n_vocab", w.V), pint("N", ext[(size_t)r]), pint("vocab_off", beg[(size_t)r]),
                               pint("world", W), pint("anchor_stride", w.astride), RadParam{} };
            p[9].key = "dtype";
            p[9].kind = RAD_P_STR;
            p[9].sval = "f32";
            p[10] = pint("form", form);
            RadArgs a{};
            a.t = t;
            a.n_t = 7;
            a.p = p;
            a.n_p = 11;
            const int rc = r4d_rad_dspark_walk_step(&a, nullptr);
            if (rc != RAD_OK) {
                if (why) *why = "rank " + std::to_string(r) + " step " + std::to_string(step) + " rc " + std::to_string(rc);
                return false;
            }
        }
        if (step < steps && keylog)   /* every rank's keys of the step: the scores' bits, for the form comparison */
            for (int r = 0; r < W; ++r) keylog->insert(keylog->end(), keys[(size_t)r].begin(), keys[(size_t)r].end());
        if (step < steps)   /* all_gather, row-interleaved by slot: y[s][w] = rank w's x[s], whole slots */
            for (int s = 0; s < S; ++s)
                for (int r = 0; r < W; ++r)
                    for (int64_t q = 0; q < U; ++q)
                        gath[(size_t)((s * W + r) * U + q)] = keys[(size_t)r][(size_t)(s * U + q)];
        /* lever CWK's twin (conf_twin): the same gathers stacked as deepseek41 keeps them -- step l's rows at
         * ds41walk::step_row(l, wseqs) of one plane, `ppitch` u64 a row (dspark_walk_keys_all) */
        if (step < steps && plane)
            for (int s = 0; s < S; ++s)
                for (int64_t q = 0; q < (int64_t)W * U; ++q)
                    (*plane)[(size_t)((ds41walk::step_row(step, wseqs) + s) * ppitch + q)] = gath[(size_t)(s * W * U + q)];
    }
    return true;
}

/* Lever CWK (DRAFTER round 124; deepseek41 RADIANCE_DS41_DSPARK_CWK / dspark_mhr + 131072, DECODE review W44): the confidence
 * head's KEYS form (dspark_conf with keys_world / keys_step / keys_rows: every predecessor id from the walk's gathered keys
 * plane) against its TOKENS form (today's: the ids dspark_walk_step wrote to tokens[s][j - 1]) over ONE walk's own planes --
 * the tokens rank 0 wrote and the gathers stacked as deepseek41 issues them (step l at step_row(l, wseqs), rank w's slot at
 * [w]) -- not over synthetic keys. Rows j < J must be the tokens form's bit for bit, rows j >= J untouched; both conf kernels
 * (conf_kernel / lever CNF's conf_cnf_kernel). `xsteps` = the op's steps (the x rows a sequence: the block, or H under DHS),
 * J = keys_rows (the walked depth). Returns the number of failures (0 / 1). */
int conf_twin(const char* what, const Walk& w, int W, int64_t wseqs, int64_t pad, int xsteps, int J, std::mt19937& rng) {
    const int S = w.S, steps = w.steps, D = 300;
    const int64_t U = ds41walk::kSlot / 2, ppitch = (int64_t)W * U + pad;   /* u64 a row; pad 0 = deepseek41's plane */
    std::vector<std::vector<int32_t>> tok;
    std::vector<uint64_t> plane((size_t)(ds41walk::plane_rows(steps, wseqs) * ppitch), 0x5a5a5a5a5a5a5a5aull);
    std::string why;
    ++g_cases;
    if (!sharded_walk(w, W, tok, &why, 0, nullptr, &plane, wseqs, ppitch)) {
        std::printf("%-58s the walk refused (%s)\n", what, why.c_str());
        ++g_fails;
        return 1;
    }
    /* the tokens form's plane: rank 0's tokens at a pitch of the op's steps + 1 (padding -9: a row the op must not read) */
    const int tp = std::max(xsteps, steps) + 1;
    std::vector<int32_t> tk((size_t)S * tp, -9);
    for (int s = 0; s < S; ++s)
        for (int l = 0; l < steps; ++l) tk[(size_t)s * tp + l] = tok[0][(size_t)s * (steps + 2) + l];
    std::normal_distribution<float> nd(0.f, 1.f);
    const int xld = D + 4;
    std::vector<uint16_t> x((size_t)S * xsteps * xld);
    for (auto& v : x) v = f2b(nd(rng));
    std::vector<float> cw((size_t)(D + w.R));
    for (auto& v : cw) v = nd(rng) * 0.05f;
    const double bias = -0.375;
    int bad = 0, touched = 0, refused = 0;
    for (const int cnf : { 0, 1 }) {
        r4d_conf_cnf(cnf);
        const int old = xsteps + 3;
        std::vector<float> o0((size_t)S * old, 777.0f), o1((size_t)S * old, 777.0f);
        for (const int keys : { 0, 1 }) {
            RadTensor t[6] = {
                mat(x.data(), RAD_BF16, (int64_t)S * xsteps, D, xld),
                vec((void*)w.anchor.data(), RAD_I32, (int64_t)w.anchor.size()),
                keys ? mat(plane.data(), RAD_F32, ds41walk::plane_rows(steps, wseqs), ds41walk::gath_cols(W), ppitch * 2)
                     : mat(tk.data(), RAD_I32, S, tp, tp),
                mat((void*)w.w1, RAD_BF16, w.V, w.R, w.R),
                vec(cw.data(), RAD_F32, (int64_t)cw.size()),
                mat(keys ? o1.data() : o0.data(), RAD_F32, S, xsteps, old),
            };
            RadParam p[11] = { pint("M", S), pint("steps", xsteps), pint("n_embd", D), pint("rank", w.R), pint("n_vocab", w.V),
                               pint("anchor_stride", w.astride), RadParam{}, RadParam{}, pint("keys_world", W),
                               pint("keys_step", wseqs), pint("keys_rows", J) };
            p[6].key = "bias"; p[6].kind = RAD_P_F64; p[6].dval = bias;
            p[7].key = "dtype"; p[7].kind = RAD_P_STR; p[7].sval = "bf16";
            RadArgs a{};
            a.t = t; a.n_t = 6; a.p = p; a.n_p = keys ? 11 : 8;
            refused += r4d_rad_dspark_conf(&a, nullptr) != RAD_OK;
        }
        for (int s = 0; s < S; ++s)
            for (int j = 0; j < old; ++j) {
                const float a = o0[(size_t)s * old + j], b = o1[(size_t)s * old + j];
                if (j < J) bad += std::memcmp(&a, &b, 4) != 0 || b == 777.0f;
                else touched += b != 777.0f;
            }
    }
    r4d_conf_cnf(0);
    const bool ok = !refused && !bad && !touched;
    std::printf("%-58s V %5d S %2d W %d wseqs %2lld pad %lld steps %d J %d: %s\n", what, w.V, S, W, (long long)wseqs, (long long)pad,
                xsteps, J, refused ? "REFUSED" : bad ? "DIFFERS" : touched ? "ROWS PAST J TOUCHED"
                : "keys form = tokens form, bit for bit (both kernels)");
    if (!ok) ++g_fails;
    return ok ? 0 : 1;
}

/* Run one walk at every W in `worlds` against the plain walk. */
void check(const char* what, const Walk& w, std::initializer_list<int> worlds, const std::vector<int32_t>* want_in = nullptr) {
    const std::vector<int32_t> want = want_in ? *want_in : ref_walk(w);
    for (int W : worlds) {
        ++g_cases;
        std::vector<std::vector<int32_t>> tok, tok1;
        std::vector<uint64_t> k0, k1;
        std::string why, why1;
        int bad = 0, pad = 0, first = -1;
        /* form 0 (a thread reads its row) and form 1 (lever W1b: rows staged through LDS) -- the same keys, bit for bit */
        const bool ran0 = sharded_walk(w, W, tok, &why, 0, &k0);
        const bool ran1 = sharded_walk(w, W, tok1, &why1, 1, &k1);
        const bool ran = ran0 && ran1;
        if (!ran1 && why.empty()) why = "form 1: " + why1;
        const bool same_keys = ran && k0 == k1 && tok == tok1;
        if (ran)
            for (int r = 0; r < W; ++r)
                for (int s = 0; s < w.S; ++s) {
                    for (int l = 0; l < w.steps; ++l)
                        if (tok[(size_t)r][(size_t)s * (w.steps + 2) + l] != want[(size_t)s * w.steps + l]) {
                            if (first < 0) first = r * 1000000 + s * 100 + l;
                            ++bad;
                        }
                    for (int l = w.steps; l < w.steps + 2; ++l) pad += tok[(size_t)r][(size_t)s * (w.steps + 2) + l] != -77;
                }
        const bool ok = ran && !bad && !pad && same_keys;
        std::printf("%-58s V %6d R %3d S %2d W %d: %s", what, w.V, w.R, w.S, W,
                    !ran ? "LAUNCH REFUSED" : bad ? "DIFFERS" : pad ? "PADDING TOUCHED"
                    : !same_keys ? "FORM 1 KEYS DIFFER FROM FORM 0" : "byte-identical to the plain walk (forms 0 and 1, every key)");
        if (!ran) std::printf(" (%s)", why.c_str());
        if (bad) std::printf(" (%d token(s) of %d x %d ranks; first rank %d seq %d pos %d)", bad, w.S * w.steps, W,
                             first / 1000000, first / 100 % 10000, first % 100);
        std::printf("  tokens[0] %d %d %d %d %d\n", want[0], want[1 % want.size()], want[2 % want.size()],
                    want[3 % want.size()], want[4 % want.size()]);
        if (!ok) ++g_fails;
    }
}

/* Random tables at magnitude `ts`, logits ~ N(0, ls) rounded to bf16 (ties among equal logits). */
void fill_random(Walk& w, std::vector<uint16_t>& w1, std::vector<uint16_t>& w2, std::mt19937& rng, float ts, float ls,
                 bool bad_anchor) {
    std::normal_distribution<float> nd(0.f, 1.f);
    w1.resize((size_t)w.V * w.R);
    w2.resize((size_t)w.V * w.R);
    for (auto& x : w1) x = f2b(nd(rng) * ts);
    for (auto& x : w2) x = f2b(nd(rng) * ts);
    w.w1 = w1.data();
    w.w2 = w2.data();
    w.logits.resize((size_t)w.S * w.steps * w.V);
    for (auto& x : w.logits) x = rb(nd(rng) * ls);
    w.anchor.assign((size_t)(w.S - 1) * w.astride + 1, 0);
    std::uniform_int_distribution<int> id(0, w.V - 1);
    for (int s = 0; s < w.S; ++s) w.anchor[(size_t)s * w.astride] = id(rng);
    if (bad_anchor && w.S > 1) {
        w.anchor[0] = -1;
        w.anchor[(size_t)(w.S - 1) * w.astride] = w.V + 3;
    }
}


/* ---- Lever W1P (DRAFTER round 127, deepseek41 RADIANCE_DS41_DSPARK_W1P / dspark_mhr + 262144; DECODE review W46, 23.11.2026):
 * libr4d's dspark_walk_step_ag -- the WMMA walk step whose LAST block runs ar_gather_4rank's one-shot protocol for the step's
 * key slots (r4d_ds41_walk.hip walk_ag_tail: a ticket in the first key slot's bytes 8..11, a one-block sequence take, push
 * (key, 0, 0) into slot [parity][rank] of every peer's scratch, publish 2 * seq, wait, place [s][w]) -- on FOUR ranks emulated
 * in four PROCESSES over shared memory (the instance's scratch, flags and counters; the emulator's system-scope atomics are
 * host atomics), against the pair it replaces: dspark_walk_step + the all_gather's bytes (rank w's whole 16-byte slot of
 * sequence s at gath[s][w], r4d_ar_gather_Nrank.hip's placement at row 4). Every rank's tokens (padding columns included),
 * every step's gathered rows (at a padded pitch too: the padding words untouched) and keys plane (the ticket word = the
 * launch's block count, every other byte the pair's) must be the pair's; after all walks the instance's counters and flags
 * must be those K ONE-BLOCK ar_gather_4rank launches leave (handshake word 0 = K, words 1.. 0, every parity word K, the
 * landed counter 0; flag [0][src] = 2 K from every peer), so an all_gather that follows on the instance (a WSP pass's step 0,
 * the next pass's gathers) stays in step. Forms: the four WMMA geometries (lever WKG's le / pf) at 1 / 2 / 4 tiles a wave
 * (4-16 blocks a launch), S 1 / 5 / 8 / 16, blocks of 2 / 3 / 5 and a DHD cut (3 steps at the block's anchor pitch 5), a
 * full and a partial last tile, two walks a geometry. */
constexpr int kW1pRanks = 4, kW1pSlot = 16, kW1pMaxB = 5, kW1pNbw = R4D_AR_WIDE_MAX_BLOCKS;
struct W1pInst {                                   /* one rank's all-gather instance (r4d_ar_entry.hip's buffers, at its layout) */
    int4 scratch[2 * kW1pRanks * kW1pSlot];        /* slot [parity][source] at (parity * 4 + source) * slot16 */
    unsigned flags[kW1pNbw * kW1pRanks + 2 * kW1pNbw];   /* [b][source] + the push-check words (unused by the gather) */
    unsigned seq[2 * kW1pNbw + 1];                 /* handshake [0, nbw), parity [nbw, 2 nbw), landed [2 nbw] */
};
struct W1pRes {
    long long bad_tok, bad_gath, bad_keys, bad_ticket, bad_ctr, launches, refused, cases;
    int done;
    char first[200];
};
struct W1pShared {
    W1pInst inst[kW1pRanks];
    uint64_t xk[kW1pRanks][kW1pMaxB][kW1pSlot * 2];   /* the pair's exchange: rank w's keys of step l, 16-byte slots */
    unsigned bar_n, bar_gen;
    W1pRes res[kW1pRanks];
};
struct W1pCfg { int V, S, steps, astride, le, pf, tpw, gp; };
void w1p_barrier(W1pShared* sh) {
    const unsigned g = __atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST);
    if (__atomic_add_fetch(&sh->bar_n, 1u, __ATOMIC_SEQ_CST) == (unsigned)kW1pRanks) {
        __atomic_store_n(&sh->bar_n, 0u, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&sh->bar_gen, 1u, __ATOMIC_SEQ_CST);
    } else
        while (__atomic_load_n(&sh->bar_gen, __ATOMIC_SEQ_CST) == g) sched_yield();
}
void w1p_note(W1pRes& r, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void w1p_note(W1pRes& r, const char* fmt, ...) {
    if (r.first[0]) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(r.first, sizeof r.first, fmt, ap);
    va_end(ap);
}
/* One rank's process: every config, the pair then W1P, twice. */
int w1p_rank(W1pShared* sh, int rank, const std::vector<W1pCfg>& cfgs, const std::vector<Walk>& walks) {
    W1pRes& res = sh->res[rank];
    r4d_walk_wm(1);
    long ps[3], pf[3];
    for (int i = 0; i < 3; ++i) {
        const int peer = i < rank ? i : i + 1;   /* ascending global rank without this one */
        ps[i] = (long)(uintptr_t)sh->inst[peer].scratch;
        pf[i] = (long)(uintptr_t)sh->inst[peer].flags;
    }
    W1pInst& me = sh->inst[rank];
    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const W1pCfg& c = cfgs[ci];
        const Walk& w = walks[ci];
        r4d_walk_geo(c.le, c.pf, c.tpw);
        const int S = c.S, B = c.steps, tp = B + 2, GP = c.gp;
        const int64_t beg = sh_begin(w.V, kW1pRanks, rank), N = sh_extent(w.V, kW1pRanks, rank), lp = N + 3;
        std::vector<float> lg((size_t)(S * B) * lp, 1e30f);
        for (int i = 0; i < S * B; ++i)
            for (int64_t j = 0; j < N; ++j) lg[(size_t)(i * lp + j)] = w.logits[(size_t)i * w.V + beg + j];
        const unsigned blocks = N > 0 ? (unsigned)(((N + 15) / 16 + 4 * c.tpw - 1) / (4 * c.tpw)) : 1u;
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<uint64_t> kp((size_t)B * S * 2, 0), ka((size_t)B * S * 2, 0);
            std::vector<float> gpl((size_t)B * S * GP), gal((size_t)B * S * GP);
            std::memset(gpl.data(), 0xA5, gpl.size() * 4);
            std::memset(gal.data(), 0xA5, gal.size() * 4);
            std::vector<int32_t> tpl((size_t)S * tp, -77), tal((size_t)S * tp, -77);
            for (int form = 0; form < 2; ++form) {   /* 0: the pair (step + the all_gather's bytes), 1: W1P */
                std::vector<uint64_t>& keys = form ? ka : kp;
                std::vector<float>& gath = form ? gal : gpl;
                std::vector<int32_t>& tok = form ? tal : tpl;
                for (int l = 0; l <= B; ++l) {
                    RadTensor t[8] = {
                        mat(lg.data(), RAD_F32, (int64_t)S * B, N, lp),
                        vec((void*)w.anchor.data(), RAD_I32, (int64_t)w.anchor.size()),
                        l > 0 ? mat(gath.data() + (size_t)(l - 1) * S * GP, RAD_F32, S, 16, GP) : RadTensor{},
                        mat((void*)w.w1, RAD_BF16, w.V, w.R, w.R),
                        mat((void*)w.w2, RAD_BF16, w.V, w.R, w.R),
                        l < B ? mat(keys.data() + (size_t)l * S * 2, RAD_F32, S, 4, 4) : RadTensor{},
                        mat(tok.data(), RAD_I32, S, B, tp),
                        l < B ? mat(gath.data() + (size_t)l * S * GP, RAD_F32, S, 16, GP) : RadTensor{},
                    };
                    RadParam p[13] = { pint("M", S), pint("step", l), pint("steps", B), pint("rank", w.R), pint("n_vocab", w.V),
                                       pint("N", N), pint("vocab_off", beg), pint("world", kW1pRanks),
                                       pint("anchor_stride", c.astride), RadParam{}, pint("form", 0),
                                       pint("world_size", kW1pRanks), pint("numel", kW1pSlot * 4) };
                    p[9].key = "dtype"; p[9].kind = RAD_P_STR; p[9].sval = "f32";
                    RadArgs a{};
                    a.t = t; a.p = p;
                    const bool ag = form == 1 && l < B;
                    a.n_t = ag ? 8 : 7;
                    a.n_p = ag ? 13 : 11;
                    int rc;
                    if (ag) {
                        a.rank = rank; a.world_size = kW1pRanks;
                        rc = r4d_ds41_walk_ag_launch(&a, nullptr, ps, pf, (long)(uintptr_t)me.scratch, (long)(uintptr_t)me.flags,
                                                     (long)(uintptr_t)me.seq, kW1pSlot, rank, 3, 0, 1);
                        ++res.launches;
                    } else
                        rc = r4d_rad_dspark_walk_step(&a, nullptr);
                    if (rc != RAD_OK) {
                        ++res.refused;
                        w1p_note(res, "cfg %zu rank %d form %d step %d: rc %d", ci, rank, form, l, rc);
                        return 2;   /* the peers would wait at this step's gather: the parent's timeout ends them */
                    }
                    if (form == 0 && l < B) {   /* the all_gather: rank w's whole slot s at gath[s][w] */
                        std::memcpy(sh->xk[rank][l], keys.data() + (size_t)l * S * 2, (size_t)S * 16);
                        w1p_barrier(sh);
                        for (int s2 = 0; s2 < S; ++s2)
                            for (int r = 0; r < kW1pRanks; ++r)
                                std::memcpy(&gath[(size_t)(l * S + s2) * GP + 4 * r], &sh->xk[r][l][s2 * 2], 16);
                        w1p_barrier(sh);
                    }
                }
            }
            ++res.cases;
            for (size_t i = 0; i < tpl.size(); ++i)
                if (tpl[i] != tal[i]) {
                    w1p_note(res, "cfg %zu rep %d rank %d: token [%zu][%zu] W1P %d, the pair %d", ci, rep, rank, i / tp, i % tp,
                             tal[i], tpl[i]);
                    ++res.bad_tok;
                }
            for (size_t i = 0; i < gpl.size(); ++i)
                if (std::memcmp(&gpl[i], &gal[i], 4)) {
                    w1p_note(res, "cfg %zu rep %d rank %d: gathered step %zu row %zu word %zu W1P %08x, the pair %08x", ci, rep, rank,
                             i / ((size_t)S * GP), i / GP % S, i % GP, __builtin_bit_cast(unsigned, gal[i]),
                             __builtin_bit_cast(unsigned, gpl[i]));
                    ++res.bad_gath;
                }
            for (int l = 0; l < B; ++l)
                for (int s2 = 0; s2 < S; ++s2)
                    for (int q = 0; q < 2; ++q) {
                        const size_t i = (size_t)(l * S + s2) * 2 + q;
                        if (s2 == 0 && q == 1) {   /* the ticket: bytes 8..11 = the launch's blocks, 12..15 zero; the pair's zero */
                            if (ka[i] != (uint64_t)blocks || kp[i] != 0) {
                                w1p_note(res, "cfg %zu rep %d rank %d step %d: the ticket word %llx (want %x), the pair's %llx", ci, rep,
                                         rank, l, (unsigned long long)ka[i], blocks, (unsigned long long)kp[i]);
                                ++res.bad_ticket;
                            }
                        } else if (ka[i] != kp[i]) {
                            w1p_note(res, "cfg %zu rep %d rank %d step %d: keys row %d u64 %d W1P %llx, the pair %llx", ci, rep, rank, l,
                                     s2, q, (unsigned long long)ka[i], (unsigned long long)kp[i]);
                            ++res.bad_keys;
                        }
                    }
        }
    }
    /* the instance after K launches = after K one-block ar_gather_4rank launches (r4d_ar_seq_take at b 0 of 1) */
    w1p_barrier(sh);
    const unsigned K = (unsigned)res.launches;
    for (int i = 0; i < 2 * kW1pNbw + 1; ++i) {
        const unsigned want = i == 0 ? K : i < kW1pNbw ? 0u : i < 2 * kW1pNbw ? K : 0u;
        if (me.seq[i] != want) { w1p_note(res, "rank %d: counter word %d = %u, want %u", rank, i, me.seq[i], want); ++res.bad_ctr; }
    }
    for (int i = 0; i < kW1pNbw * kW1pRanks; ++i) {
        const unsigned want = i < kW1pRanks && i != rank ? 2u * K : 0u;
        if (me.flags[i] != want) { w1p_note(res, "rank %d: flag word %d = %u, want %u", rank, i, me.flags[i], want); ++res.bad_ctr; }
    }
    res.done = 1;
    return 0;
}
/* The four processes; returns failures (0 or 1). */
int w1p_twin(std::mt19937& rng) {
    const std::vector<W1pCfg> cfgs = {
        { 4096, 1, 2, 2, 0, 0, 4, 16 },    /* S 1, the short block of 2, today's geometry, deepseek41's tight plane */
        { 4096, 16, 5, 5, 0, 0, 4, 16 },   /* 16 sequences, the drafter's block of 5 */
        { 4000, 5, 3, 3, 1, 0, 2, 20 },    /* a partial last tile (1000 a rank), le, 2 tiles a wave, a padded gathered pitch */
        { 4096, 8, 3, 5, 0, 1, 1, 16 },    /* a DHD cut (3 of 5 at the block's pitch), pf, 1 tile a wave = 16 blocks */
        { 4000, 16, 2, 2, 1, 1, 4, 20 },   /* le + pf, a padded pitch */
        { 4096, 5, 5, 5, 1, 1, 1, 16 },
    };
    std::vector<Walk> walks(cfgs.size());
    std::vector<std::vector<uint16_t>> t1(cfgs.size()), t2(cfgs.size());
    for (size_t i = 0; i < cfgs.size(); ++i) {
        Walk& w = walks[i];
        w.V = cfgs[i].V; w.R = 256; w.S = cfgs[i].S; w.steps = cfgs[i].steps; w.astride = cfgs[i].astride;
        fill_random(w, t1[i], t2[i], rng, 0.4f, 2.5f, i == 2);
    }
    void* m = mmap(nullptr, sizeof(W1pShared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { std::printf("lever W1P twin: no shared memory\n"); ++g_cases; ++g_fails; return 1; }
    W1pShared* sh = (W1pShared*)m;
    std::memset(sh, 0, sizeof(W1pShared));
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid[kW1pRanks];
    for (int r = 0; r < kW1pRanks; ++r) {
        pid[r] = fork();
        if (pid[r] == 0) {
            alarm(600);   /* a gather that never completes: the transport traps first (R4D_AR_SPIN_MAX), this ends the rest */
            _exit(w1p_rank(sh, r, cfgs, walks));
        }
    }
    int st[kW1pRanks];
    for (int r = 0; r < kW1pRanks; ++r) {
        st[r] = -1;
        if (pid[r] > 0) waitpid(pid[r], &st[r], 0);
    }
    W1pRes t{};
    std::string ex, first;
    bool up = true;
    for (int r = 0; r < kW1pRanks; ++r) {
        const W1pRes& x = sh->res[r];
        t.bad_tok += x.bad_tok; t.bad_gath += x.bad_gath; t.bad_keys += x.bad_keys; t.bad_ticket += x.bad_ticket;
        t.bad_ctr += x.bad_ctr; t.launches += x.launches; t.refused += x.refused; t.cases += x.cases;
        const bool ok = pid[r] > 0 && WIFEXITED(st[r]) && WEXITSTATUS(st[r]) == 0 && x.done;
        up = up && ok;
        if (!ok) ex += " rank " + std::to_string(r) + (pid[r] <= 0 ? " not started" : WIFSIGNALED(st[r]) ? " killed by signal " +
                       std::to_string(WTERMSIG(st[r])) : " exit " + std::to_string(WEXITSTATUS(st[r])));
        if (first.empty() && x.first[0]) first = x.first;
    }
    const bool pass = up && !t.bad_tok && !t.bad_gath && !t.bad_keys && !t.bad_ticket && !t.bad_ctr && !t.refused;
    ++g_cases;
    std::printf("%-58s %lld walks a rank x 4 processes, %lld W1P launches: tokens %lld, gathered words %lld, keys %lld, tickets %lld, "
                "counters / flags %lld differ%s%s%s%s\n", "lever W1P: walk + gather in one launch vs the pair, 4 ranks",
                t.cases / kW1pRanks, t.launches, t.bad_tok, t.bad_gath, t.bad_keys, t.bad_ticket, t.bad_ctr,
                ex.empty() ? "" : ";", ex.c_str(), first.empty() ? "" : "; first: ", first.c_str());
    munmap(m, sizeof(W1pShared));
    if (!pass) { ++g_fails; return 1; }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && !std::strcmp(argv[1], "--quick");
    std::mt19937 rng(4101);

    /* ---- random tables and logits */
    struct Rnd { int V, R, S; float ts, ls; bool bad; };
    const Rnd rnd[] = { { 1000, 32, 1, 0.5f, 2.f, false }, { 1537, 64, 3, 0.4f, 3.f, true },
                        { 2048, 256, 8, 0.4f, 2.5f, false }, { 3001, 256, 11, 0.4f, 2.5f, true },
                        { 777, 512, 2, 0.3f, 1.f, false },   { 4096, 96, 5, 0.4f, 0.5f, true } };
    for (const Rnd& c : rnd) {
        for (int seed = 0; seed < (quick ? 1 : 3); ++seed) {
            Walk w;
            w.V = c.V; w.R = c.R; w.S = c.S;
            std::vector<uint16_t> w1, w2;
            fill_random(w, w1, w2, rng, c.ts, c.ls, c.bad);
            check(c.bad ? "random, anchors out of the vocabulary" : "random", w, { 1, 2, 3, 4 });
        }
    }

    /* ---- tp8 loop D18: DSpark's short block (deepseek41 RADIANCE_DS41_DSPARK_SHORT=1 / 2): the walk at 1 / 2 steps, the
     * anchors at stride 1 / 2 (each sequence's block of that many rows), the tokens at a wider pitch (the proposal row's) */
    for (const int st : { 1, 2 })
        for (const Rnd& c : rnd) {
            Walk w;
            w.V = c.V; w.R = c.R; w.S = c.S; w.steps = st; w.astride = st;
            std::vector<uint16_t> w1, w2;
            fill_random(w, w1, w2, rng, c.ts, c.ls, c.bad);
            check(st == 1 ? "short block of 1 row (one step)" : "short block of 2 rows (two steps)", w, { 1, 2, 3, 4 });
        }

    /* ---- DRAFTER track round 11, lever DHD (RADIANCE_DRAFT_HEAD_CUT): the engine cuts a query pass at the drafter's own
     * block of 5 to the first H rows of each block -- the head's logits [S x H], the walk declared at steps H with the
     * anchors still at the block's pitch 5. Its tokens must be the first H of the uncut 5-step walk over the same rows,
     * byte for byte (the uncut walk's own result, not only the plain walk's). */
    for (const int H : { 1, 2, 3, 4 })
        for (const Rnd& c : rnd) {
            Walk w5;
            w5.V = c.V; w5.R = c.R; w5.S = c.S; w5.steps = 5; w5.astride = 5;
            std::vector<uint16_t> w1, w2;
            fill_random(w5, w1, w2, rng, c.ts, c.ls, c.bad);
            std::vector<std::vector<int32_t>> full;
            std::string why;
            if (!sharded_walk(w5, 4, full, &why)) { std::printf("head cut: the uncut walk refused (%s)\n", why.c_str()); ++g_fails; continue; }
            Walk wh = w5;
            wh.steps = H;
            wh.logits.assign((size_t)w5.S * H * w5.V, 0.0f);
            for (int s = 0; s < w5.S; ++s)
                for (int l = 0; l < H; ++l)
                    std::memcpy(&wh.logits[(size_t)(s * H + l) * w5.V], &w5.logits[(size_t)(s * 5 + l) * w5.V], (size_t)w5.V * 4);
            std::vector<int32_t> want((size_t)w5.S * H);
            for (int s = 0; s < w5.S; ++s)
                for (int l = 0; l < H; ++l) want[(size_t)s * H + l] = full[0][(size_t)s * (5 + 2) + l];
            char what[96];
            std::snprintf(what, sizeof what, "lever DHD: head cut to %d of 5 rows = the uncut walk's first %d", H, H);
            check(what, wh, { 1, 2, 3, 4 }, &want);
        }

    /* ---- forced ties */
    {
        Walk w;
        w.V = 2500; w.R = 64; w.S = 4;
        std::vector<uint16_t> w1, w2;
        fill_random(w, w1, w2, rng, 0.4f, 2.f, false);
        /* (a) ids a < b in different shards (at W 4: 625 a shard) with the same succ row and the same logit, both
         * far above the rest at every position of sequence 0: the lower id wins whatever the shard order. */
        const int a = 300, b = 2100, c = 310;
        for (int r = 0; r < w.R; ++r) { w2[(size_t)b * w.R + r] = w2[(size_t)a * w.R + r]; w2[(size_t)c * w.R + r] = w2[(size_t)a * w.R + r]; }
        for (int l = 0; l < w.steps; ++l) {
            float* lg = w.logits.data() + (size_t)(0 * w.steps + l) * w.V;
            lg[a] = lg[b] = 60.f;
        }
        /* (b) sequence 1: the same with b = 310 in a's own shard, and the tie at the higher id first in the row */
        for (int l = 0; l < w.steps; ++l) {
            float* lg = w.logits.data() + (size_t)(1 * w.steps + l) * w.V;
            lg[c] = lg[a] = 61.f;
        }
        /* (c) sequence 2: the anchor out of the vocabulary and pred row of id 0 zero, so its scores are the
         * logits themselves at step 0: two equal maxima, 1900 and 40 (the lower wins) */
        w.anchor[(size_t)2 * w.astride] = -5;
        {
            float* lg = w.logits.data() + (size_t)(2 * w.steps + 0) * w.V;
            lg[1900] = lg[40] = 70.f;
        }
        /* (d) sequence 3: -0 against +0 as the best score -- the anchor's pred row zero (dot = +0), every logit of
         * step 0 negative but -0 at 2200 and +0 at 900: they tie, 900 wins; then -0 at 77 and +0 at 2300 at step 1
         * after a zero pred row for 900: 77 wins */
        const int an = 1234;
        w.anchor[(size_t)3 * w.astride] = an;
        for (int r = 0; r < w.R; ++r) { w1[(size_t)an * w.R + r] = 0; w1[(size_t)900 * w.R + r] = 0; }
        {
            float* lg0 = w.logits.data() + (size_t)(3 * w.steps + 0) * w.V;
            float* lg1 = w.logits.data() + (size_t)(3 * w.steps + 1) * w.V;
            for (int v = 0; v < w.V; ++v) { lg0[v] = -1.f - std::fabs(lg0[v]); lg1[v] = -1.f - std::fabs(lg1[v]); }
            lg0[2200] = -0.0f; lg0[900] = 0.0f;
            lg1[77] = -0.0f; lg1[2300] = 0.0f;
        }
        const std::vector<int32_t> want = ref_walk(w);
        const bool expect = want[0] == a && want[(size_t)1 * w.steps] == a && want[(size_t)2 * w.steps] == 40 &&
                            want[(size_t)3 * w.steps] == 900 && want[(size_t)3 * w.steps + 1] == 77;
        ++g_cases;
        std::printf("%-58s the plain walk takes the lower id at each forced tie: %s\n", "forced ties (reference)",
                    expect ? "yes" : "NO");
        if (!expect) ++g_fails;
        check("forced ties: cross-shard, same shard, logits only, -0/+0", w, { 1, 2, 3, 4 }, &want);
    }
    {
        /* NaN and -inf logits; sequence 1 step 2 all NaN (token 0), sequence 0 step 1 all -inf but one NaN */
        Walk w;
        w.V = 1800; w.R = 32; w.S = 3;
        std::vector<uint16_t> w1, w2;
        fill_random(w, w1, w2, rng, 0.4f, 2.f, false);
        for (size_t i = 0; i < w.logits.size(); i += 37) w.logits[i] = std::numeric_limits<float>::quiet_NaN();
        for (size_t i = 5; i < w.logits.size(); i += 53) w.logits[i] = -std::numeric_limits<float>::infinity();
        float* all_nan = w.logits.data() + (size_t)(1 * w.steps + 2) * w.V;
        for (int v = 0; v < w.V; ++v) all_nan[v] = std::numeric_limits<float>::quiet_NaN();
        float* all_inf = w.logits.data() + (size_t)(0 * w.steps + 1) * w.V;
        for (int v = 0; v < w.V; ++v) all_inf[v] = -std::numeric_limits<float>::infinity();
        all_inf[1500] = std::numeric_limits<float>::quiet_NaN();
        check("NaN / -inf logits, a row of NaN only", w, { 1, 2, 3, 4 });
    }

    /* ---- the checkpoint's tables at the real vocabulary */
    const char* td = std::getenv("RADIANCE_DS41_WALK_TABLES");
    if (td && *td && !quick) {
        const int V = 129280, R = 256;
        std::vector<uint16_t> w1((size_t)V * R), w2((size_t)V * R);
        bool loaded = true;
        for (int k = 0; k < 2; ++k) {
            const std::string p = std::string(td) + (k ? "/markov_w2.bf16" : "/markov_w1.bf16");
            FILE* f = std::fopen(p.c_str(), "rb");
            std::vector<uint16_t>& dst = k ? w2 : w1;
            if (!f || std::fread(dst.data(), 2, dst.size(), f) != dst.size()) { loaded = false; std::printf("real tables: cannot read %s\n", p.c_str()); }
            if (f) std::fclose(f);
        }
        if (!loaded) {
            ++g_cases; ++g_fails;
        } else {
            int picks = 0, out32 = 0, out16 = 0, worst = 0;
            for (int seed = 0; seed < 4; ++seed) {
                Walk w;
                w.V = V; w.R = R; w.S = seed == 3 ? 3 : 1 + seed % 2;
                w.w1 = w1.data(); w.w2 = w2.data();
                std::normal_distribution<float> nd(0.f, 1.f);
                std::uniform_int_distribution<int> id(0, V - 1);
                w.logits.resize((size_t)w.S * w.steps * V);
                /* a head's logits: a broad N(0, 2.5) body and a few tokens 3-9 above it */
                for (auto& x : w.logits) x = nd(rng) * 2.5f;
                for (int i = 0; i < w.S * w.steps; ++i)
                    for (int k = 0; k < 6; ++k) w.logits[(size_t)i * V + id(rng)] += 3.f + 6.f * std::fabs(nd(rng)) / 2.f;
                w.anchor.assign((size_t)(w.S - 1) * w.astride + 1, 0);
                for (int s = 0; s < w.S; ++s) w.anchor[(size_t)s * w.astride] = id(rng);
                const std::vector<int32_t> want = ref_walk(w);
                check("checkpoint tables, real vocabulary", w, { 4 }, &want);
                if (seed == 0) check("checkpoint tables, real vocabulary", w, { 3 }, &want);
                /* where the walked token sits in the head's own order */
                for (int i = 0; i < w.S * w.steps; ++i) {
                    const float* lg = w.logits.data() + (size_t)i * V;
                    const float t = lg[want[(size_t)i]];
                    int above = 0;
                    for (int v = 0; v < V; ++v) above += lg[v] > t || (lg[v] == t && v < want[(size_t)i]);
                    ++picks; out32 += above >= 32; out16 += above >= 16; worst = std::max(worst, above);
                }
            }
            std::printf("checkpoint tables: %d walked tokens, %d outside the head's top 16, %d outside its top 32 "
                        "(the deepest at head rank %d) -- synthetic logits, information only\n", picks, out16, out32, worst + 1);
            /* a forced cross-shard tie on the real tables: id 129000's succ row copied to 500, equal logits on top */
            Walk w;
            w.V = V; w.R = R; w.S = 1;
            std::vector<uint16_t> w2t(w2);
            for (int r = 0; r < R; ++r) w2t[(size_t)129000 * R + r] = w2t[(size_t)500 * R + r];
            w.w1 = w1.data(); w.w2 = w2t.data();
            std::normal_distribution<float> nd(0.f, 1.f);
            w.logits.resize((size_t)w.steps * V);
            for (auto& x : w.logits) x = nd(rng) * 2.5f;
            for (int l = 0; l < w.steps; ++l) w.logits[(size_t)l * V + 500] = w.logits[(size_t)l * V + 129000] = 80.f;
            w.anchor.assign(1, 4242);
            const std::vector<int32_t> want = ref_walk(w);
            ++g_cases;
            const bool lower = want[0] == 500;
            std::printf("%-58s the plain walk takes id 500 over 129000: %s\n", "checkpoint tables, cross-shard tie", lower ? "yes" : "NO");
            if (!lower) ++g_fails;
            check("checkpoint tables, cross-shard tie (500 vs 129000)", w, { 4 }, &want);
        }
    } else {
        std::printf("checkpoint tables: not run (RADIANCE_DS41_WALK_TABLES unset%s)\n", quick ? ", or --quick" : "");
    }
    /* ---- lever CWK (DRAFTER round 124, DECODE review W44): the confidence head's keys form over the walk's own planes, every
     * form deepseek41 declares it in -- the block (d.cwk[5]: steps 5, J 5), a DHD cut WITHOUT DHS (d.cwk[H]: steps 5 over the
     * block's x rows, J H, the walk at H steps), a DHD cut WITH DHS (hs_cwk[H]: steps H, J H, the anchors at the block's
     * pitch 5), the short block (Short::cwk: 2 steps, pitch 2) -- at worlds 2 / 3 / 4, wseqs 16 (the plane's rows past S
     * unused) and wseqs = S at a padded row, anchors in and out of the vocabulary, and the NaN / -inf walk (a step with no key:
     * token 0). */
    {
        int f = 0;
        for (const Rnd& c : rnd) {
            Walk w;
            w.V = c.V; w.R = c.R; w.S = c.S;
            std::vector<uint16_t> w1, w2;
            fill_random(w, w1, w2, rng, c.ts, c.ls, c.bad);
            for (int W : { 2, 3, 4 }) {
                f += conf_twin("lever CWK: the block (d.cwk[5])", w, W, 16, 0, 5, 5, rng);
                if (W != 3) f += conf_twin("lever CWK: the block, wseqs = S, a padded plane row", w, W, w.S, 1, 5, 5, rng);
            }
        }
        for (const int H : { 1, 2, 3, 4 })
            for (int k = 0; k < 6; k += quick ? 3 : 1) {
                const Rnd& c = rnd[k];
                Walk w;
                w.V = c.V; w.R = c.R; w.S = c.S; w.steps = H; w.astride = 5;
                std::vector<uint16_t> w1, w2;
                fill_random(w, w1, w2, rng, c.ts, c.ls, c.bad);
                f += conf_twin("lever CWK: a DHD cut, no DHS (d.cwk[H] at steps 5)", w, 4, 16, 0, 5, H, rng);
                f += conf_twin("lever CWK: a DHD cut under DHS (hs_cwk[H] at steps H)", w, 4, 16, 0, H, H, rng);
            }
        for (const Rnd& c : rnd) {
            Walk w;
            w.V = c.V; w.R = c.R; w.S = c.S; w.steps = 2; w.astride = 2;
            std::vector<uint16_t> w1, w2;
            fill_random(w, w1, w2, rng, c.ts, c.ls, c.bad);
            f += conf_twin("lever CWK: the short block of 2 (Short::cwk)", w, 4, 16, 0, 2, 2, rng);
        }
        {
            Walk w;
            w.V = 1800; w.R = 32; w.S = 3;
            std::vector<uint16_t> w1, w2;
            fill_random(w, w1, w2, rng, 0.4f, 2.f, false);
            for (size_t i = 0; i < w.logits.size(); i += 37) w.logits[i] = std::numeric_limits<float>::quiet_NaN();
            float* all_nan = w.logits.data() + (size_t)(1 * w.steps + 2) * w.V;
            for (int v = 0; v < w.V; ++v) all_nan[v] = std::numeric_limits<float>::quiet_NaN();
            for (int W : { 2, 4 }) f += conf_twin("lever CWK: NaN logits, a step with no key (token 0)", w, W, 16, 0, 5, 5, rng);
        }
        std::printf("%-58s %s\n", "lever CWK: keys form vs tokens form over the walk's planes", f ? "FAILURES above" : "all equal");
    }

    /* ---- the gather between steps, as deepseek41 issues it, against libr4d's admission of the gather rows */
    {
        ++g_cases;
        const bool same = ds41walk::kSlot == R4D_DS41_WALK_SLOT;
        std::printf("%-58s deepseek41's slot %lld f32 = libr4d's R4D_DS41_WALK_SLOT %d: %s\n", "key slot", (long long)ds41walk::kSlot,
                    R4D_DS41_WALK_SLOT, same ? "yes" : "NO");
        if (!same) ++g_fails;
        const int64_t block = 5;
        int calls = 0, refused = 0;
        std::string first;
        for (int W : { 2, 3, 4, 8 })
            for (int64_t wseqs : { 1, 2, 3, 5, 8, 16 }) {
                const int64_t KR = ds41walk::plane_rows(block, wseqs), KC = ds41walk::keys_cols(), GC = ds41walk::gath_cols(W);
                /* the arena's planes, 256-byte aligned */
                float* kp = (float*)std::aligned_alloc(256, (size_t)((KR * KC * 4 + 255) / 256 * 256));
                float* gp = (float*)std::aligned_alloc(256, (size_t)((KR * GC * 4 + 255) / 256 * 256));
                for (int64_t S = 1; S <= wseqs; ++S)
                    for (int64_t l = 0; l < block; ++l) {
                        const int64_t r0 = ds41walk::step_row(l, wseqs);
                        RadTensor x = mat(kp + r0 * KC, RAD_F32, S, KC, KC), y = mat(gp + r0 * GC, RAD_F32, S, GC, GC);
                        long long dp = -1, sp = -1;
                        const int rc = r4d_ar_gather_admit(&x, &y, W, (long)ds41walk::gather_numel(wseqs), 4,
                                                           ds41walk::gather_row(), &dp, &sp);
                        ++calls;
                        if (rc != RAD_OK || dp != 0 || sp != 0) {
                            if (!refused++) first = "world " + std::to_string(W) + " wseqs " + std::to_string(wseqs) + " S " +
                                                    std::to_string(S) + " step " + std::to_string(l) + ": rc " + std::to_string(rc);
                        }
                    }
                std::free(kp);
                std::free(gp);
            }
        ++g_cases;
        std::printf("%-58s %d issues (world 2/3/4/8, 1-16 sequences a pass, every S and step): %s%s\n",
                    "the walk's all_gather vs libr4d's gather admission", calls, refused ? "REFUSED " : "all admitted",
                    refused ? first.c_str() : "");
        if (refused) ++g_fails;
        /* the geometry that failed on the cards: an 8-byte key a row */
        float* kp = (float*)std::aligned_alloc(256, 4096);
        float* gp = (float*)std::aligned_alloc(256, 4096);
        RadTensor x = mat(kp, RAD_F32, 1, 2, 2), y = mat(gp, RAD_F32, 1, 8, 8);
        const int old = r4d_ar_gather_admit(&x, &y, 4, 16, 4, 2, nullptr, nullptr);
        std::free(kp);
        std::free(gp);
        ++g_cases;
        std::printf("%-58s refused: %s (rc %d)\n", "the old 8-byte key row (row 2 f32), as on the cards", old != RAD_OK ? "yes" : "NO", old);
        if (old == RAD_OK) ++g_fails;
    }
    /* ---- lever W1P: the walk step with its four-rank gather in its last block (four processes; R4D_W1P_TWIN=0 skips) */
    if (!std::getenv("R4D_W1P_TWIN") || std::strcmp(std::getenv("R4D_W1P_TWIN"), "0")) w1p_twin(rng);
    std::printf("ds41 walk: %d case(s), %d failure(s)\n", g_cases, g_fails);
    return g_fails ? 1 : 0;
}
