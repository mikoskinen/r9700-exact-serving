/* tests/r4d_emu: levers K3B and K4A (qwen-cstruct LOG [K3B], 02.12.2026) of kv_resolve (libr4d/r4d_kv_resolve.hip) on the
 * host SIMT emulator.
 *
 *   K3B  step 3b's pass over every ring slot (the free count; under kvs_fix the unstamped count and their largest heat) is
 *        replaced by a per-layer occupancy word the core keeps after the group's 16 control words and the kernel grows by its
 *        placements into free slots (`ctl` handed as 16 + layer + 1 words);
 *   K4A  step 4a's free list (kvs_vic) is built only up to the call's miss count, in coalesced windows.
 *
 * Each scenario is a sequence of steps on one streamed group of L layers sharing one `ctl` (epoch, hand, counters), as the
 * served group's 13 layers do: every step resolves each layer's selection once. Five arms run the SAME selections, each on its
 * own copy of the state (the host mirror is shared, read only):
 *
 *   R   today's kernel (Kq 0: `ctl` 16 words, no K4A)              -- the reference
 *   K3  lever K3B                                                  K4  lever K4A
 *   KB  both                                                       C   both + the emulator's checking instance
 *
 * After EVERY call each arm's rewritten selection, residency map, reverse map, slot state (epochs and heats), ctl[0..15] and
 * every ring byte must equal R's, and a K3B arm's word must equal the map's count of occupied slots. The checking instance
 * also walks 3b and builds the full free list inside the kernel and records (r4d_kv_chk) any call where the kept free count
 * differs from the walk's, where kvs_fix's unstamped count (slots - this call's hits) or largest heat (<= 3) differ, where
 * K4A's list is not the full list's first min(count, misses) entries, or where step 4 ran out of K4A's list while the full
 * one had more. A libref port (libref/ref_kvstream.cpp's contract, as tests/r4d_emu/test_kvres.cpp's ref_resolve, with the
 * K3B word) runs beside R in the served form and must agree with it too.
 *
 * Between steps: sequences end and start (ids reused: nothing is freed, as under kvs_apart), slots are freed through a host
 * path that keeps the word (a stand-in for any path that empties slots: none does today but the reset), and the maps are
 * reset as core/kvstream/stage.cpp resets them (every map, slot state and word; ctl kept).
 *
 * Mutation controls that must FAIL (the checking instance must report): step 4's serial placements leave the word alone
 * (kvchk 8), a host free that does not update the word, and K4A's list one entry short (kvchk 16).
 *
 * Rings: 2,000 slots (more claims than slots: the overflow path), 6,000 (fills and wraps within the run; one with ids mostly
 * below the ring, so identity placements take free slots K4A's list names), 82,080 (today's --kv-resident 328,320) and
 * 164,160 (656,640: lever KRG's doubled ring), cold (part-filled: where K4A acts) and prefilled near full with scattered
 * holes (full within a call: 4a then CLOCK in one call; one with the free count about the call's misses), up to 13 layers
 * on one ctl. Forms: the served kvs_vic 1 / kvs_flat 4 / kvs_fix 2 and six other vic / flat / fix forms. `quick` as the
 * first argument: the served form only. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" int r4d_rad_kv_resolve(const RadArgs* a, RadStream stream);
extern "C" int64_t r4d_rad_kv_resolve_scratch(const RadArgs* a);
extern "C" {
struct R4dKvChk {
    long long calls, free_calls, free_bad, avail_bad, heat_bad, list_calls, list_bad, list_short;
    int32_t* full;
    long long full_room;
};
extern R4dKvChk r4d_kv_chk;
}

namespace {

RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    return t;
}

uint8_t block_byte(int64_t l, int64_t b, int64_t i) { return (uint8_t)((29 * b + 7 * l + i) & 0xff); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t x) : s(x * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); }
    int64_t below(int64_t n) { return n > 0 ? (int64_t)(((uint64_t)next() << 21 ^ next()) % (uint64_t)n) : 0; }
};

/* One streamed group: L layers (maps, ring) and one ctl of 16 + L words (the K3B words after the 16). */
struct Group {
    int64_t L = 1, blocks = 1, slots = 1, bbytes = 16;
    std::vector<std::vector<int32_t>> res, sblk, sst;
    std::vector<std::vector<uint8_t>> pool;
    std::vector<int32_t> ctl;
    void shape(int64_t L_, int64_t blocks_, int64_t slots_, int64_t bbytes_) {
        L = L_; blocks = blocks_; slots = slots_; bbytes = bbytes_;
        res.assign((size_t)L, std::vector<int32_t>((size_t)blocks, -1));
        sblk.assign((size_t)L, std::vector<int32_t>((size_t)slots, -1));
        sst.assign((size_t)L, std::vector<int32_t>((size_t)(slots * 2), 0));
        pool.assign((size_t)L, std::vector<uint8_t>((size_t)(slots * bbytes), 0xEE));
        ctl.assign((size_t)(16 + L), 0);
    }
    int64_t occupied(int64_t l) const {
        int64_t n = 0;
        for (int32_t v : sblk[(size_t)l]) n += v >= 0;
        return n;
    }
};

/* The host mirrors, one a layer, shared by every arm (kv_resolve only reads them). */
struct Mirror {
    std::vector<std::vector<uint8_t>> host;
    void make(const Group& g) {
        host.assign((size_t)g.L, std::vector<uint8_t>((size_t)(g.blocks * g.bbytes)));
        for (int64_t l = 0; l < g.L; ++l)
            for (int64_t b = 0; b < g.blocks; ++b)
                for (int64_t i = 0; i < g.bbytes; ++i) host[(size_t)l][(size_t)(b * g.bbytes + i)] = block_byte(l, b, i);
    }
};

struct Form { int vic, flat, fix; const char* name; };

/* An arm: its K bits (kvchk adds the emulator's checking / mutation bits), whether it hands `ctl` with the layer's word. */
struct Arm { const char* name; bool k3b; int k4a; int kvchk; };

int dev_resolve(Group& g, const Mirror& mir, int64_t l, std::vector<int32_t>& sel, std::vector<int32_t>& nsel, int64_t M,
                int64_t pitch, const Form& f, const Arm& a, std::vector<int32_t>& scratch) {
    int64_t nlist = 1;
    while (nlist < g.slots) nlist <<= 1;
    const int64_t ctn = a.k3b ? 16 + l + 1 : 16;
    RadTensor t[8] = { tens(sel.data(), RAD_I32, { M, pitch }),
                       tens(nsel.data(), RAD_I32, { M }),
                       tens(g.res[(size_t)l].data(), RAD_I32, { g.blocks }),
                       tens(g.sblk[(size_t)l].data(), RAD_I32, { g.slots }),
                       tens(g.sst[(size_t)l].data(), RAD_I32, { g.slots, 2 }),
                       tens(g.ctl.data(), RAD_I32, { ctn }),
                       tens(const_cast<uint8_t*>(mir.host[(size_t)l].data()), RAD_U8, { g.blocks, g.bbytes }),
                       tens(g.pool[(size_t)l].data(), RAD_U8, { g.slots, g.bbytes }) };
    RadParam p[10]{};
    int np = 0;
    p[np++] = { "M", RAD_P_INT, M };
    p[np++] = { "blocks", RAD_P_INT, g.blocks };
    p[np++] = { "slots", RAD_P_INT, g.slots };
    p[np++] = { "sel_pitch", RAD_P_INT, pitch };
    p[np++] = { "block_bytes", RAD_P_INT, g.bbytes };
    p[np++] = { "flat", RAD_P_INT, f.flat };
    p[np++] = { "fix", RAD_P_INT, f.fix };
    p[np++] = { "vic", RAD_P_INT, f.vic };
    p[np++] = { "k4a", RAD_P_INT, a.k4a };
    p[np++] = { "kvchk", RAD_P_INT, a.kvchk };
    RadArgs ra{};
    ra.t = t;
    ra.n_t = 8;
    ra.p = p;
    ra.n_p = np;
    const int64_t need = r4d_rad_kv_resolve_scratch(&ra);
    const int64_t base = nlist + 2 * g.slots;
    const int64_t want = std::max<int64_t>(base, (need + 3) / 4 + 2);
    if ((int64_t)scratch.size() < want) scratch.assign((size_t)want, 0);
    ra.scratch = scratch.data();
    ra.scratch_bytes = (int64_t)scratch.size() * 4;
    return r4d_rad_kv_resolve(&ra, nullptr);
}

/* libref's contract (libref/ref_kvstream.cpp, as test_kvres.cpp's ref_resolve) with lever K3B's word: the reference R must
 * agree with it on every call of the served form. */
int32_t heat_up(int32_t h) { return h < 0 ? 1 : (h < 3 ? h + 1 : 3); }
int32_t heat_down(int32_t h) { return h > 0 ? (h >> 1) : 0; }
bool ref_resolve(Group& g, const Mirror& mir, int64_t l, std::vector<int32_t>& sel, const std::vector<int32_t>& nsel, int64_t M,
                 int64_t pitch) {
    const int64_t slots = g.slots, bbytes = g.bbytes;
    int32_t* const R = g.res[(size_t)l].data();
    int32_t* const SB = g.sblk[(size_t)l].data();
    int32_t* const ST = g.sst[(size_t)l].data();
    int32_t* const C = g.ctl.data();
    int32_t* const OCC = C + 16 + l;
    if (*OCC != g.occupied(l)) return false;   /* libref refuses a word that is not the map's count */
    std::vector<int64_t> off, ent;
    for (int64_t q = 0; q < M; ++q)
        for (int64_t i = 0; i < nsel[(size_t)q]; ++i) { off.push_back(q * pitch + i); ent.push_back(sel[(size_t)(q * pitch + i)]); }
    const int32_t epoch = (int32_t)((uint32_t)C[0] + 1u);
    std::vector<int32_t> miss;
    for (size_t e = 0; e < ent.size(); ++e) {
        const int32_t b = (int32_t)ent[e];
        const int32_t s = R[b];
        if (s >= 0) {
            if (ST[(size_t)s * 2] != epoch) { ST[(size_t)s * 2] = epoch; ST[(size_t)s * 2 + 1] = heat_up(ST[(size_t)s * 2 + 1]); }
        } else if (s == -1) { R[b] = -2; miss.push_back(b); }
    }
    std::sort(miss.begin(), miss.end());
    int64_t free_left = 0;
    for (int64_t s = 0; s < slots; ++s)
        if (SB[s] < 0 && ST[(size_t)s * 2] != epoch) ++free_left;
    int64_t hand = C[1], placed = 0;
    bool overflow = false;
    for (size_t k = 0; k < miss.size(); ++k) {
        const int32_t b = miss[k];
        int64_t victim = -1;
        if ((int64_t)b < slots && ST[(int64_t)b * 2] != epoch && (SB[b] < 0 || SB[b] == b)) victim = b;
        if (victim < 0 && free_left > 0) {
            int64_t h = hand;
            for (int64_t sc = 0; sc < slots; ++sc) {
                const int64_t s = h;
                h = h + 1 == slots ? 0 : h + 1;
                if (ST[(size_t)s * 2] == epoch || SB[s] >= 0) continue;
                victim = s; hand = h; break;
            }
            if (victim < 0) free_left = 0;
        }
        if (victim < 0)
            for (int64_t sc = 0; sc < 3 * slots; ++sc) {
                const int64_t s = hand;
                hand = hand + 1 == slots ? 0 : hand + 1;
                if (ST[(size_t)s * 2] == epoch) continue;
                if (SB[s] >= 0 && ST[(size_t)s * 2 + 1] > 0) { ST[(size_t)s * 2 + 1] = heat_down(ST[(size_t)s * 2 + 1]); continue; }
                victim = s; break;
            }
        if (victim < 0) { overflow = true; break; }
        if (SB[victim] < 0 && free_left > 0) --free_left;
        if (SB[victim] < 0) ++*OCC;
        if (SB[victim] >= 0) R[SB[victim]] = -1;
        SB[victim] = b;
        ST[(size_t)victim * 2] = epoch;
        ST[(size_t)victim * 2 + 1] = heat_up(ST[(size_t)victim * 2 + 1]);
        R[b] = (int32_t)victim;
        ++placed;
    }
    for (size_t k = (size_t)placed; k < miss.size(); ++k) R[miss[k]] = -1;
    for (int64_t k = 0; k < placed; ++k) {
        const int32_t b = miss[(size_t)k];
        std::memcpy(g.pool[(size_t)l].data() + (int64_t)R[b] * bbytes, mir.host[(size_t)l].data() + (int64_t)b * bbytes,
                    (size_t)bbytes);
    }
    for (size_t e = 0; e < ent.size(); ++e) { const int32_t s = R[ent[e]]; sel[(size_t)off[e]] = s >= 0 ? s : 0; }
    int64_t used = 0;
    for (int64_t s = 0; s < slots; ++s) used += ST[(size_t)s * 2] == epoch;
    const int64_t uni = used + (int64_t)miss.size() - placed;
    C[0] = epoch; C[1] = (int32_t)hand; C[2] = (int32_t)placed;
    if (overflow) C[3] = 1;
    if (uni > C[10]) C[10] = (int32_t)uni;
    if (placed > C[11]) C[11] = (int32_t)placed;
    if ((int64_t)miss.size() > C[12]) C[12] = (int32_t)miss.size();
    uint64_t* const ctr = (uint64_t*)(C + 4);
    ctr[0] += (uint64_t)placed; ctr[1] += (uint64_t)ent.size(); ctr[2] += 1u;
    return true;
}

/* The selection of a step: `S` decoding sequences of `R` rows each (one + speculative), every row up to `pitch` distinct ids
 * of its sequence's context -- the context's last 64 blocks, then picks spread over it with a drifting dense window, the rows
 * of one sequence sharing most of them (the MTP rows of a QSA selection). */
struct Seq { int64_t base = 0, n = 0; };
struct Load {
    int64_t S = 1, R = 1, pitch = 513;
    std::vector<Seq> seq;
    void make_rows(int64_t step, Rng& rng, std::vector<int32_t>& sel, std::vector<int32_t>& nsel, int64_t* M_out) const {
        const int64_t M = S * R;
        sel.assign((size_t)(M * pitch), -1);
        nsel.assign((size_t)M, 0);
        std::vector<int32_t> pick;
        std::vector<uint8_t> seen;
        for (int64_t j = 0; j < S; ++j) {
            const Seq& q = seq[(size_t)j];
            const int64_t want = std::min<int64_t>(pitch - 1, q.n);
            seen.assign((size_t)q.n, 0);
            pick.clear();
            auto add = [&](int64_t o) { if (o >= 0 && o < q.n && !seen[(size_t)o]) { seen[(size_t)o] = 1; pick.push_back((int32_t)(q.base + o)); } };
            for (int64_t o = q.n - 1; o >= 0 && o >= q.n - 64; --o) add(o);
            const int64_t W = std::max<int64_t>(want * 3, 1);
            const int64_t lo = q.n > W ? (step * 37 + j * 101) % (q.n - W) : 0;
            int guard = 0;
            while ((int64_t)pick.size() < want && guard++ < 50 * (int)want)
                add((rng.below(3) == 0) ? rng.below(q.n) : lo + rng.below(std::min<int64_t>(W, q.n)));
            for (int64_t r = 0; r < R; ++r) {
                const int64_t row = j * R + r;
                /* rows past the first trade a tenth of their picks for others of the context */
                std::vector<int32_t> rp = pick;
                if (r > 0)
                    for (size_t k = 64; k < rp.size(); k += 10) {
                        const int64_t o = rng.below(q.n);
                        if (!seen[(size_t)o]) { seen[(size_t)o] = 1; rp[k] = (int32_t)(q.base + o); }
                    }
                const int64_t n = std::min<int64_t>((int64_t)rp.size(), pitch);
                for (int64_t i = 0; i < n; ++i) sel[(size_t)(row * pitch + i)] = rp[(size_t)i];
                nsel[(size_t)row] = (int32_t)n;
            }
        }
        *M_out = M;
    }
};

struct Scenario {
    const char* name;
    int64_t L, blocks, slots;
    int64_t S, R;
    int64_t ctx_lo, ctx_hi;      /* context sizes in blocks */
    int steps;
    int64_t prefill;             /* slots per layer made resident before the first step (scattered), 0 = cold */
    int turnover;                /* every this many steps one sequence ends and a new one starts (0 = never) */
    int free_every, free_n;      /* the host free of free_n slots a layer before every free_every-th step (0 = never) */
    int reset_at;                /* the maps reset before this step (0 = never) */
};

struct Stats {
    long long calls = 0, mism = 0, refuse = 0, word_bad = 0, ref_bad = 0, misses = 0, with_miss = 0, vlist_calls = 0;
    long long clock_calls = 0;
};

const char* kArmNames[] = { "R", "K3", "K4", "KB", "C" };

/* Run one scenario in one form with the arms; the mutation `mut` (0 none, 1 = kvchk 8 on arm C, 2 = the host free leaves C's
 * word, 3 = kvchk 16 on arm C) applies to arm C only. Returns the number of failures (mismatch / refusal / word / ref). */
int run(const Scenario& sc, const Form& f, int mut, bool with_ref, Stats* out, R4dKvChk* chk_out, bool verbose) {
    const Arm arms[5] = { { "R", false, 0, 0 }, { "K3", true, 0, 0 }, { "K4", false, 1, 0 }, { "KB", true, 1, 0 },
                          { "C", true, 1, 4 | (mut == 1 ? 8 : 0) | (mut == 3 ? 16 : 0) } };
    const int NA = 5;
    Group g0;
    g0.shape(sc.L, sc.blocks, sc.slots, 16);
    Mirror mir;
    mir.make(g0);
    Rng rng(1234567u + (uint64_t)sc.slots * 31 + (uint64_t)sc.steps);
    /* a prefilled ring: scattered occupied slots holding distinct ids, their bytes, heats 0..3, epochs of earlier calls */
    if (sc.prefill > 0) {
        g0.ctl[0] = 5000;
        g0.ctl[1] = (int32_t)rng.below(sc.slots);
        for (int64_t l = 0; l < sc.L; ++l) {
            std::vector<int32_t> slot_ids((size_t)sc.slots);
            for (int64_t s = 0; s < sc.slots; ++s) slot_ids[(size_t)s] = (int32_t)s;
            for (int64_t s = sc.slots - 1; s > 0; --s) std::swap(slot_ids[(size_t)s], slot_ids[(size_t)rng.below(s + 1)]);
            std::vector<uint8_t> used((size_t)sc.blocks, 0);
            for (int64_t k = 0; k < sc.prefill; ++k) {
                const int64_t s = slot_ids[(size_t)k];
                int64_t b;
                do b = rng.below(sc.blocks); while (used[(size_t)b]);
                used[(size_t)b] = 1;
                g0.sblk[(size_t)l][(size_t)s] = (int32_t)b;
                g0.res[(size_t)l][(size_t)b] = (int32_t)s;
                g0.sst[(size_t)l][(size_t)(2 * s)] = (int32_t)(1 + rng.below(5000));
                g0.sst[(size_t)l][(size_t)(2 * s + 1)] = (int32_t)rng.below(4);
                for (int64_t i = 0; i < g0.bbytes; ++i) g0.pool[(size_t)l][(size_t)(s * g0.bbytes + i)] = block_byte(l, b, i);
            }
            g0.ctl[(size_t)(16 + l)] = (int32_t)sc.prefill;
        }
    }
    std::vector<Group> g((size_t)NA, g0);
    Group gref = g0;
    std::vector<std::vector<int32_t>> scratch((size_t)NA);
    std::vector<int32_t> full((size_t)sc.slots);
    r4d_kv_chk = R4dKvChk{};
    r4d_kv_chk.full = full.data();
    r4d_kv_chk.full_room = sc.slots;
    /* the sequences: contexts at random places of the id space */
    Load ld;
    ld.S = sc.S; ld.R = sc.R;
    auto new_seq = [&](Rng& r) {
        Seq q;
        q.n = sc.ctx_lo + r.below(sc.ctx_hi - sc.ctx_lo + 1);
        q.base = r.below(sc.blocks - q.n);
        return q;
    };
    for (int64_t j = 0; j < sc.S; ++j) ld.seq.push_back(new_seq(rng));
    int fails = 0;
    std::vector<int32_t> sel0, nsel0;
    for (int step = 0; step < sc.steps; ++step) {
        if (sc.turnover > 0 && step > 0 && step % sc.turnover == 0)
            ld.seq[(size_t)(step / sc.turnover % sc.S)] = new_seq(rng);
        for (auto& q : ld.seq) if (q.base + q.n < sc.blocks) ++q.n;   /* the context grows */
        if (sc.free_every > 0 && step > 0 && step % sc.free_every == 0) {
            /* a host path that empties slots (the K3B word kept): free_n occupied slots a layer, maps consistent */
            for (int64_t l = 0; l < sc.L; ++l) {
                std::vector<int64_t> occ;
                for (int64_t s = 0; s < sc.slots; ++s) if (g[0].sblk[(size_t)l][(size_t)s] >= 0) occ.push_back(s);
                for (int64_t k = 0; k < sc.free_n && !occ.empty(); ++k) {
                    const size_t i = (size_t)rng.below((int64_t)occ.size());
                    const int64_t s = occ[i];
                    occ[i] = occ.back(); occ.pop_back();
                    auto fr = [&](Group& x, bool keep_word) {
                        const int32_t b = x.sblk[(size_t)l][(size_t)s];
                        if (b < 0) return;
                        x.res[(size_t)l][(size_t)b] = -1;
                        x.sblk[(size_t)l][(size_t)s] = -1;
                        if (keep_word) --x.ctl[(size_t)(16 + l)];
                    };
                    for (int a = 0; a < NA; ++a) fr(g[(size_t)a], !(a == 4 && mut == 2));
                    fr(gref, true);
                }
            }
        }
        if (sc.reset_at > 0 && step == sc.reset_at) {
            /* core/kvstream/stage.cpp's reset: every map -1, slot state 0, the K3B words 0 (kvstream_occ_reset); ctl kept */
            auto rs = [&](Group& x) {
                for (int64_t l = 0; l < sc.L; ++l) {
                    std::fill(x.res[(size_t)l].begin(), x.res[(size_t)l].end(), -1);
                    std::fill(x.sblk[(size_t)l].begin(), x.sblk[(size_t)l].end(), -1);
                    std::fill(x.sst[(size_t)l].begin(), x.sst[(size_t)l].end(), 0);
                    x.ctl[(size_t)(16 + l)] = 0;
                }
            };
            for (auto& x : g) rs(x);
            rs(gref);
        }
        for (int64_t l = 0; l < sc.L; ++l) {
            int64_t M = 0;
            ld.make_rows(step * 131 + l, rng, sel0, nsel0, &M);
            std::vector<std::vector<int32_t>> sel((size_t)NA, sel0), nsel((size_t)NA, nsel0);
            const R4dKvChk before = r4d_kv_chk;
            for (int a = 0; a < NA; ++a) {
                const int rc = dev_resolve(g[(size_t)a], mir, l, sel[(size_t)a], nsel[(size_t)a], M, ld.pitch, f, arms[a],
                                           scratch[(size_t)a]);
                if (rc != RAD_OK) { std::printf("  FAIL %s arm %s step %d layer %lld refused (%d)\n", sc.name, arms[a].name, step, (long long)l, rc); ++out->refuse; ++fails; }
            }
            ++out->calls;
            const int64_t placed = g[0].ctl[2];
            out->misses += placed;
            if (placed > 0) ++out->with_miss;
            if (r4d_kv_chk.list_calls > before.list_calls) ++out->vlist_calls;
            if (g[0].occupied(l) == sc.slots) ++out->clock_calls;
            for (int a = 1; a < NA; ++a) {
                const Group& x = g[(size_t)a];
                const Group& r = g[0];
                size_t bad = 0;
                bad += sel[(size_t)a] != sel[0];
                bad += x.res[(size_t)l] != r.res[(size_t)l];
                bad += x.sblk[(size_t)l] != r.sblk[(size_t)l];
                bad += x.sst[(size_t)l] != r.sst[(size_t)l];
                bad += !std::equal(x.ctl.begin(), x.ctl.begin() + 16, r.ctl.begin());
                bad += x.pool[(size_t)l] != r.pool[(size_t)l];
                if (bad) {
                    ++out->mism;
                    if (!(a == 4 && mut)) {
                        ++fails;
                        if (out->mism <= 3)
                            std::printf("  FAIL %s %s arm %s differs from R at step %d layer %lld (%zu parts)\n", sc.name, f.name,
                                        arms[a].name, step, (long long)l, bad);
                    }
                    /* a diverged mutant carries on from its own state (its later calls are compared all the same) */
                }
                if (arms[a].k3b && x.ctl[(size_t)(16 + l)] != x.occupied(l)) {
                    ++out->word_bad;
                    if (!(a == 4 && mut)) {
                        ++fails;
                        if (out->word_bad <= 3)
                            std::printf("  FAIL %s %s arm %s word %d != occupied %lld at step %d layer %lld\n", sc.name, f.name,
                                        arms[a].name, x.ctl[(size_t)(16 + l)], (long long)x.occupied(l), step, (long long)l);
                    }
                }
            }
            if (with_ref) {
                std::vector<int32_t> rsel = sel0;
                if (!ref_resolve(gref, mir, l, rsel, nsel0, M, ld.pitch)) { ++out->ref_bad; ++fails; std::printf("  FAIL %s libref port refused the word\n", sc.name); }
                const Group& r = g[0];
                size_t bad = 0;
                bad += rsel != sel[0];
                bad += gref.res[(size_t)l] != r.res[(size_t)l];
                bad += gref.sblk[(size_t)l] != r.sblk[(size_t)l];
                bad += gref.sst[(size_t)l] != r.sst[(size_t)l];
                bad += !std::equal(gref.ctl.begin(), gref.ctl.begin() + 16, r.ctl.begin());
                bad += gref.pool[(size_t)l] != r.pool[(size_t)l];
                bad += gref.ctl[(size_t)(16 + l)] != g[3].ctl[(size_t)(16 + l)];
                if (bad) {
                    ++out->ref_bad; ++fails;
                    if (out->ref_bad <= 3)
                        std::printf("  FAIL %s %s libref port differs from R at step %d layer %lld (%zu parts)\n", sc.name, f.name, step,
                                    (long long)l, bad);
                }
            }
        }
        if (verbose) {
            std::printf("    step %2d: occupied %lld / %lld (layer 0), placed %d, hand %d\n", step, (long long)g[0].occupied(0),
                        (long long)sc.slots, g[0].ctl[2], g[0].ctl[1]);
            std::fflush(stdout);
        }
    }
    *chk_out = r4d_kv_chk;
    r4d_kv_chk.full = nullptr;
    return fails;
}

}  /* namespace */

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    /* name, L, blocks, slots, S, R, ctx lo / hi, steps, prefill, turnover, free every / n, reset at */
    const Scenario sc[] = {
        { "ring 6,000 x 2 layers: cold -> full -> CLOCK, frees, reset", 2, 60000, 6000, 4, 2, 2000, 9000, 26, 0, 4, 9, 700, 18 },
        { "ring 6,000 x 3: identity-heavy ids, holes freed every 2nd step", 3, 12000, 6000, 4, 2, 800, 2500, 24, 3000, 3, 2, 600, 0 },
        { "ring 2,000 x 2: more claims than slots (overflow)", 2, 40000, 2000, 4, 2, 3000, 6000, 4, 0, 0, 0, 0, 0 },
        { "ring 82,080 x 13 cold, c1 x 5 rows (D14 b1-like)", 13, 160000, 82080, 1, 5, 30000, 40000, 20, 0, 0, 0, 0, 0 },
        { "ring 82,080 x 2 cold -> full, 16 seqs x 4 rows", 2, 600000, 82080, 16, 4, 4000, 16000, 14, 0, 2, 0, 0, 0 },
        { "ring 82,080 x 2 prefilled 81,000, 16 x 4 rows, frees", 2, 600000, 82080, 16, 4, 4000, 16000, 6, 81000, 1, 2, 900, 0 },
        { "ring 82,080 x 3 prefilled 81,400, c1 x 5 (free ~ misses)", 3, 160000, 82080, 1, 5, 30000, 40000, 8, 81400, 0, 3, 300, 0 },
        { "ring 164,160 (KRG) x 13 cold, c1 x 5 rows", 13, 300000, 164160, 1, 5, 30000, 40000, 10, 0, 0, 0, 0, 0 },
        { "ring 164,160 (KRG) x 2 cold -> full, 16 x 4 rows", 2, 900000, 164160, 16, 4, 4000, 16000, 28, 0, 2, 0, 0, 0 },
        { "ring 164,160 (KRG) x 2 prefilled 163,000, 16 x 4, frees", 2, 900000, 164160, 16, 4, 4000, 16000, 6, 163000, 1, 2, 1500, 0 },
    };
    const Form forms[] = {
        { 1, 4, 2, "served vic 1 / flat 4 (KVE) / fix 2 (CRF)" },
        { 1, 0, 0, "vic 1 / flat 0 / fix 0" },
        { 1, 1, 1, "vic 1 / flat 1 / fix 1 (KVX)" },
        { 1, 2, 2, "vic 1 / flat 2 (KVM) / fix 2" },
        { 1, 3, 1, "vic 1 / flat 3 (KVW) / fix 1" },
        { 0, 0, 0, "vic 0 (serial) / flat 0 / fix 0" },
        { 0, 4, 2, "vic 0 / flat 4 / fix 2" },
    };
    const int nsc = (int)(sizeof sc / sizeof sc[0]), nf = quick ? 1 : (int)(sizeof forms / sizeof forms[0]);
    int fails = 0;
    long long tot_calls = 0;
    std::printf("levers K3B / K4A: arms R (today), K3, K4, KB (both), C (both + checks) on the same selections\n");
    std::printf("| scenario | form | calls | calls with a miss | placed | calls with the ring full | calls through 4a (C) | "
                "C 3b checks | C free / avail / heat bad | C list checks | C list bad / short | arm mismatches | word bad | "
                "libref port | s |\n");
    for (int fi = 0; fi < nf; ++fi)
        for (int si = 0; si < nsc; ++si) {
            Stats st;
            R4dKvChk c{};
            const auto t0 = std::chrono::steady_clock::now();
            const bool ref = fi == 0;
            const int fl = run(sc[si], forms[fi], 0, ref, &st, &c, false);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const int cbad = (int)(c.free_bad + c.avail_bad + c.heat_bad + c.list_bad + c.list_short);
            fails += fl + cbad;
            tot_calls += st.calls;
            std::printf("| %s | %s | %lld | %lld | %lld | %lld | %lld | %lld | %lld / %lld / %lld | %lld | %lld / %lld | %lld | %lld | %s | %.1f |\n",
                        sc[si].name, forms[fi].name, st.calls, st.with_miss, st.misses, st.clock_calls, st.vlist_calls,
                        c.free_calls, c.free_bad, c.avail_bad, c.heat_bad, c.list_calls, c.list_bad, c.list_short, st.mism,
                        st.word_bad, ref ? (st.ref_bad ? "DIFFERS" : "= R") : "-", s);
            std::fflush(stdout);
        }
    /* the mutation controls: each must be reported by the checking instance (and its state is let diverge) */
    std::printf("\nmutation controls (served form; arm C mutated, must FAIL):\n");
    std::printf("| control | scenario | C free bad | C list bad / short | C word bad | C state differs from R (calls) | result |\n");
    struct Mut { int mut; const char* name; int scn; };
    const Mut muts[] = {
        { 1, "step 4's serial placements leave the word (a missed count on a placement)", 0 },
        { 1, "the same", 3 },
        { 2, "a host free that does not update the word", 0 },
        { 2, "the same", 5 },
        { 3, "K4A's list one entry short", 3 },
        { 3, "the same", 1 },
        { 3, "the same", 4 },
    };
    for (const Mut& m : muts) {
        Stats st;
        R4dKvChk c{};
        fails += run(sc[m.scn], forms[0], m.mut, false, &st, &c, false);   /* the unmutated arms must still agree */
        const bool caught = m.mut == 3 ? (c.list_bad + c.list_short) > 0 : c.free_bad > 0;
        if (!caught) ++fails;
        std::printf("| %s | %s | %lld | %lld / %lld | %lld | %lld | %s |\n", m.name, sc[m.scn].name, c.free_bad, c.list_bad,
                    c.list_short, st.word_bad, st.mism, caught ? "FAILS as required" : "NOT CAUGHT");
        std::fflush(stdout);
    }
    std::printf("\nK3B / K4A: %lld calls a form-scenario cell, %s\n", tot_calls, fails ? "FAIL" : "all arms byte-identical to R");
    return fails ? 1 : 0;
}
