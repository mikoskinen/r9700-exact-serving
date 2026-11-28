/* advance_test.cpp -- the card's bookkeeping between passes (core/sched/advance_impl.h), run on
 * host arrays, against the host's own acceptance rule and hand-computed rows.
 *
 * advance_impl.h is shared by the kernel and the host backend, so these rows are the arithmetic
 * the card runs. The slab below is carved the way BatchBuilder carves a build: one int32 array
 * per field, a row descriptor block, AdvGroup records and per-group tables.
 */
#include "rad_test.h"

#include "sample/accept.h"
#include "sched/advance_impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

using namespace rad;

namespace {

static_assert(sizeof(AdvGroup) == 72, "AdvGroup's layout is part of the card's slab");

/* Word offsets of every array the advance reads or writes. Up to kSeq rows, kTok tokens and
 * kGroups KV groups, each group with a kPitch-entry block table per row. */
struct Slab {
    static constexpr int kSeq = 8, kTok = 64, kPitch = 16, kGroups = 2;
    enum : int32_t {
        ROWS  = 0,                              /* [4][kSeq] row descriptors */
        TOK   = ROWS + 4 * kSeq,
        POS   = TOK + kTok,
        CTX   = POS + kTok,
        ACC   = CTX + kSeq,
        OUT   = ACC + kSeq,
        SID   = OUT + kTok,
        CU    = SID + kSeq,
        Q     = CU + kSeq + 8,
        ROPE  = Q + kSeq,                       /* [3][kTok] */
        GRP   = ROPE + 3 * kTok,                /* [kGroups] AdvGroup, sizeof/4 words each */
        SLOT  = GRP + (int)(sizeof(AdvGroup) / 4) * kGroups,  /* [kGroups][kTok] */
        USED  = SLOT + kGroups * kTok,          /* [kGroups][kSeq] */
        BT    = USED + kGroups * kSeq,          /* [kGroups][kSeq][kPitch] */
        FIRST = BT + kGroups * kSeq * kPitch,   /* [kGroups][kSeq] */
        PAR   = FIRST + kGroups * kSeq,         /* [kTok] spec_parent, when a test stages trees */
        RPOS  = PAR + kTok,                     /* [kGroups][kSeq] a runtime window's ring_pos (D196 test) */
        TLEN  = RPOS + kGroups * kSeq,          /* [kGroups][kSeq] its table length in blocks */
        END   = TLEN + kGroups * kSeq
    };
    alignas(16) int32_t w[END] = {};
    StepSlot st[kSeq];
    int32_t  src[3 * kTok] = {};
    int32_t  eog[8] = {};
    AdvanceArgs a;

    /* `n_groups` groups: group 0 paged with `block` tokens a block, group 1 (when present) a
     * state group. Every block table starts as block b at entry b, so slot == position. */
    Slab(const Slab&) = delete;   /* `a` points into the object */
    explicit Slab(int mode, int n_groups = 1, int block = 16) {
        std::memset(st, 0x7f, sizeof st);
        a.mode = mode;
        a.n_groups = n_groups;
        a.slab = reinterpret_cast<char*>(w);
        a.row_off = ROWS * 4;  a.row_pitch = kSeq;
        a.tok_off = TOK * 4;   a.pos_off = POS * 4; a.ctx_off = CTX * 4; a.acc_off = ACC * 4;
        a.out_off = OUT * 4;   a.sid_off = SID * 4; a.cu_off = CU * 4;   a.q_off = Q * 4;
        a.grp_off = GRP * 4;
        a.st = st;
        a.src = src;
        a.eog = eog;
        for (int g = 0; g < n_groups; ++g) {
            AdvGroup G{};
            G.block_size = g == 0 ? block : 1;
            G.paged = g == 0 ? 1 : 0;
            G.pitch = g == 0 ? kPitch : 1;
            G.slot_off  = (int64_t)(SLOT + g * kTok) * 4;
            G.used_off  = (int64_t)(USED + g * kSeq) * 4;
            G.bt_off    = (int64_t)(BT + g * kSeq * kPitch) * 4;
            G.first_off = (int64_t)(FIRST + g * kSeq) * 4;
            std::memcpy(reinterpret_cast<char*>(w) + GRP * 4 + g * (int)sizeof(AdvGroup), &G,
                        sizeof G);
            for (int i = 0; i < kSeq; ++i)
                for (int b = 0; b < kPitch; ++b) bt(g, i)[b] = b;
        }
    }

    int32_t* bt(int g, int i) { return &w[BT + (g * kSeq + i) * kPitch]; }
    int32_t& first(int g, int i) { return w[FIRST + g * kSeq + i]; }
    int32_t& used(int g, int i) { return w[USED + g * kSeq + i]; }
    int32_t& slot(int g, int t) { return w[SLOT + g * kTok + t]; }

    /* Row i: a device row or not, its tokens [k, k + n), its context, the StepSlot it names, and
     * the advance's row descriptor (first verified token row, first sampled row, mode number). */
    void row(int i, bool dev, int k, int n, int ctx, int card, int rtok, int rout, int aux) {
        w[ROWS + i] = dev ? 1 : 0;
        w[ROWS + kSeq + i] = rtok;
        w[ROWS + 2 * kSeq + i] = rout;
        w[ROWS + 3 * kSeq + i] = aux;
        w[CU + i] = k;
        w[CU + i + 1] = k + n;
        w[Q + i] = n;
        w[CTX + i] = ctx;
        w[SID + i] = card;
        if (i + 1 > a.n_seq) a.n_seq = i + 1;
    }
    void set_eog(std::initializer_list<int32_t> ids) {
        int n = 0;
        for (int32_t t : ids) eog[n++] = t;
        std::sort(eog, eog + n);
        a.n_eog = n;
    }
    void run() { for (int i = 0; i < a.n_seq; ++i) adv_row(a, i); }
    void run_nospill() { for (int i = 0; i < a.n_seq; ++i) adv_row<true>(a, i); }
    /* Group g as a runtime window (D196 test): ring_blocks blocks, the rows' ring_pos / table length in RPOS / TLEN. */
    void ring(int g, int ring_blocks) {
        AdvGroup G;
        std::memcpy(&G, reinterpret_cast<char*>(w) + GRP * 4 + g * (int)sizeof(AdvGroup), sizeof G);
        G.ring = 1;
        G.ring_blocks = ring_blocks;
        G.rpos_off = (int64_t)(RPOS + g * kSeq) * 4;
        G.tlen_off = (int64_t)(TLEN + g * kSeq) * 4;
        std::memcpy(reinterpret_cast<char*>(w) + GRP * 4 + g * (int)sizeof(AdvGroup), &G, sizeof G);
    }
};

uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s >> 8; }

}  /* namespace */

/* ================================================================== the end-of-generation cut */

/* The host's cut: the first end-of-generation token among the accepted drafts and the target's
 * own token is emitted and ends the run; a run without one is kept whole. */
TEST(the_end_of_generation_cut_keeps_the_stop_token_and_drops_what_follows) {
    const int32_t out[3] = { 5, 9, 7 };            /* two accepted drafts, then the target's */
    auto in = [](std::initializer_list<int32_t> s) {
        return [s](int32_t t) { return std::find(s.begin(), s.end(), t) != s.end(); };
    };
    CHECK_EQ(accept_cut_at_eog(out, 2, in({})), 2);
    CHECK_EQ(accept_cut_at_eog(out, 2, in({ 5 })), 0);      /* the first draft ends it */
    CHECK_EQ(accept_cut_at_eog(out, 2, in({ 9 })), 1);
    CHECK_EQ(accept_cut_at_eog(out, 2, in({ 7 })), 2);      /* the target's own token */
    CHECK_EQ(accept_cut_at_eog(out, 2, in({ 9, 5 })), 0);   /* the earliest wins */
    CHECK_EQ(accept_cut_at_eog(out, 0, in({ 9 })), 0);      /* nothing accepted past out[0] */
}

/* ================================================================== ADV_ACCEPT */

/* The card's acceptance is the host's: for any drafts, targets and end-of-generation set, a row's
 * StepSlot holds the drafts accept_greedy accepts, cut at the first end-of-generation token
 * (accept_cut_at_eog), and the token after them. The engine refuses a step where the two
 * disagree, so a drift between the copies stops serving; and the card's count positions every
 * later pass, so a wrong one writes K/V at the wrong positions. Rows that sampled nothing keep
 * their StepSlot. Seeded; a failure prints the case. */
TEST(the_cards_acceptance_is_accept_greedy_and_the_end_of_generation_cut) {
    const uint32_t seed = 0x5eed2a2u;
    uint32_t rng = seed;
    int bad = 0, cut_cases = 0, partial = 0;
    for (int c = 0; c < 10000 && !bad; ++c) {
        Slab s(ADV_ACCEPT);
        /* Tokens from {1, 2, 3}, so drafts often agree; stop tokens a subset of {2, 3, 8}. */
        int n_eog = 0;
        int32_t eog_ids[3];
        for (int32_t t : { 2, 3, 8 }) if (lcg(rng) % 3 == 0) eog_ids[n_eog++] = t;
        for (int j = 0; j < n_eog; ++j) s.eog[j] = eog_ids[j];
        s.a.n_eog = n_eog;
        auto is_eog = [&](int32_t t) {
            return std::find(eog_ids, eog_ids + n_eog, t) != eog_ids + n_eog;
        };

        const int n_rows = 1 + (int)(lcg(rng) % 4);
        int k = 0, out_row = 0;
        int32_t cards[Slab::kSeq];
        for (int i = 0; i < Slab::kSeq; ++i) cards[i] = i;
        for (int i = Slab::kSeq - 1; i > 0; --i) std::swap(cards[i], cards[lcg(rng) % (i + 1)]);
        struct Want { int card, rout, acc, tok, head, hrow; } want[4];
        for (int i = 0; i < n_rows; ++i) {
            const int kind = (int)(lcg(rng) % 4);      /* 0: mid-prefill, 1: last chunk, else decode */
            const int n_spec = kind >= 2 ? (int)(lcg(rng) % 9) : 0;
            const int n_tok = kind >= 2 ? 1 + n_spec : 2 + (int)(lcg(rng) % 5);
            const int ctx = (int)(lcg(rng) % 1000);
            const int rtok = k + n_tok - 1 - n_spec;
            const int rout = kind == 0 ? -1 : out_row;
            s.row(i, kind >= 2, k, n_tok, ctx, cards[i], rtok, rout, n_spec);
            int32_t draft[8] = {}, target[9] = {};
            for (int j = 0; j < n_tok; ++j) s.w[Slab::TOK + k + j] = 50 + j;
            for (int j = 0; j < n_spec; ++j) {
                draft[j] = 1 + (int32_t)(lcg(rng) % 3);
                s.w[Slab::TOK + rtok + 1 + j] = draft[j];
            }
            for (int j = 0; j <= n_spec; ++j) {
                target[j] = (j < n_spec && lcg(rng) % 10 < 7) ? draft[j]
                                                              : 1 + (int32_t)(lcg(rng) % 3);
                if (rout >= 0) s.src[rout + j] = target[j];
            }
            want[i] = { cards[i], rout, -1, 0, 0, 0 };
            if (rout >= 0) {
                int32_t out[9] = {}, acc = -1;
                CHECK_OK(accept_greedy(draft, n_spec, target, out, &acc));
                const int32_t cut = accept_cut_at_eog(out, acc, is_eog);
                cut_cases += cut < acc;
                partial += cut > 0 && cut < n_spec;
                want[i].acc = cut;
                want[i].tok = out[cut];
                want[i].head = ctx + (rtok - k) + cut;
                want[i].hrow = rtok + cut;   /* the row of the last accepted position */
                out_row += 1 + n_spec;
            }
            k += n_tok;
        }
        s.run();
        for (int i = 0; i < n_rows && !bad; ++i) {
            const StepSlot& S = s.st[want[i].card];
            bool ok;
            if (want[i].rout < 0) {
                StepSlot untouched;
                std::memset(&untouched, 0x7f, sizeof untouched);
                ok = std::memcmp(&S, &untouched, sizeof S) == 0;
            } else {
                ok = S.acc == want[i].acc && S.tok[0] == want[i].tok && S.n_acc == want[i].acc + 1 &&
                     S.head == want[i].head && S.ctx == want[i].head + 1 &&
                     S.hrow == want[i].hrow;
            }
            if (!ok) {
                bad = 1;
                CHECK(ok);
                std::fprintf(stderr, "    seed 0x%x, case %d, row %d: card acc %d tok %d head %d "
                             "ctx %d n_acc %d; host acc %d tok %d head %d (sampled row %d)\n",
                             seed, c, i, S.acc, S.tok[0], S.head, S.ctx, S.n_acc, want[i].acc,
                             want[i].tok, want[i].head, want[i].rout);
            }
        }
    }
    CHECK_EQ(bad, 0);
    /* The draw reaches the interesting branches, not only full acceptance or none. */
    CHECK(cut_cases > 100);
    CHECK(partial > 100);
}

/* The same over trees (rad_drafter_tree): a row whose spec_parent marks a tree verify is accepted
 * by accept_tree's walk (the lowest-numbered child that is the target's pick at its parent, from
 * the bonus token down), cut at the first end-of-generation token, and the StepSlot carries the
 * accepted nodes for ADV_COMPACT. Random trees of 0-8 nodes over {1, 2, 3}, so siblings often
 * share a token and the lowest-numbered one must win. Seeded; a failure prints the case. */
TEST(the_cards_tree_acceptance_is_accept_tree_and_the_end_of_generation_cut) {
    const uint32_t seed = 0x7ee5eedu;
    uint32_t rng = seed;
    int bad = 0, deep = 0, branched = 0, cut_cases = 0;
    for (int c = 0; c < 10000 && !bad; ++c) {
        Slab s(ADV_ACCEPT);
        s.a.parent_off = Slab::PAR * 4;
        for (int t = 0; t < Slab::kTok; ++t) s.w[Slab::PAR + t] = -2;
        int n_eog = 0;
        int32_t eog_ids[3];
        for (int32_t t : { 2, 3, 8 }) if (lcg(rng) % 4 == 0) eog_ids[n_eog++] = t;
        for (int j = 0; j < n_eog; ++j) s.eog[j] = eog_ids[j];
        s.a.n_eog = n_eog;
        auto is_eog = [&](int32_t t) {
            return std::find(eog_ids, eog_ids + n_eog, t) != eog_ids + n_eog;
        };

        const int n_rows = 1 + (int)(lcg(rng) % 4);
        int k = 0, out_row = 0;
        struct Want { int card, acc, tok, head, hrow; int32_t path[8]; } want[4];
        for (int i = 0; i < n_rows; ++i) {
            const int n_spec = (int)(lcg(rng) % 9);
            const int n_tok = 1 + n_spec;
            const int ctx = (int)(lcg(rng) % 1000);
            const int rtok = k;                       /* a decode row: its first token is the bonus */
            s.row(i, true, k, n_tok, ctx, i, rtok, out_row, n_spec);
            int32_t draft[8] = {}, parent[8] = {}, target[9] = {};
            s.w[Slab::TOK + rtok] = 50;
            s.w[Slab::PAR + rtok] = -1;                /* the root: this row is a tree verify */
            for (int j = 1; j <= n_spec; ++j) {
                parent[j - 1] = (int32_t)(lcg(rng) % (uint32_t)j);
                draft[j - 1] = 1 + (int32_t)(lcg(rng) % 3);
                s.w[Slab::TOK + rtok + j] = draft[j - 1];
                s.w[Slab::PAR + rtok + j] = (rtok - k) + parent[j - 1];
                branched += parent[j - 1] != j - 1;
            }
            for (int r = 0; r <= n_spec; ++r) {
                target[r] = 1 + (int32_t)(lcg(rng) % 3);
                s.src[out_row + r] = target[r];
            }
            int32_t out[9] = {}, path[8] = {}, acc = -1;
            CHECK_OK(accept_tree(draft, parent, n_spec, target, out, path, &acc));
            const int32_t cut = accept_cut_at_eog(out, acc, is_eog);
            deep += cut >= 2;
            cut_cases += cut < acc;
            /* the row of the last node on the accepted path: rows are nodes, in order */
            want[i] = { i, cut, out[cut], ctx + cut, rtok + (cut == 0 ? 0 : path[cut - 1]), {} };
            std::memcpy(want[i].path, path, sizeof path);
            out_row += 1 + n_spec;
            k += n_tok;
        }
        s.run();
        for (int i = 0; i < n_rows && !bad; ++i) {
            const StepSlot& S = s.st[want[i].card];
            bool ok = S.acc == want[i].acc && S.tok[0] == want[i].tok && S.n_acc == want[i].acc + 1 &&
                      S.head == want[i].head && S.ctx == want[i].head + 1 && S.npath == want[i].acc &&
                      S.hrow == want[i].hrow;
            for (int t = 0; ok && t < want[i].acc; ++t) ok = S.path[t] == want[i].path[t];
            if (!ok) {
                bad = 1;
                CHECK(ok);
                std::fprintf(stderr, "    seed 0x%x, case %d, row %d: card acc %d tok %d npath %d; "
                             "host acc %d tok %d\n", seed, c, i, S.acc, S.tok[0], S.npath,
                             want[i].acc, want[i].tok);
            }
        }
    }
    CHECK_EQ(bad, 0);
    /* The draw reaches branching trees, accepted paths of two nodes or more, and the cut. */
    CHECK(branched > 1000);
    CHECK(deep > 100);
    CHECK(cut_cases > 100);
}

/* ================================================================== RADIANCE_DRAFT_FORCE_AL */

/* The value's two spellings and its refusals (sched/force_al.h fal_parse): one AL for every depth, or DEPTH:AL pairs
 * with every unlisted depth reading the largest listed one below it (the smallest listed one below the first). */
TEST(force_al_parses_one_al_or_depth_pairs_and_refuses_the_rest) {
    ForceAl f;
    std::string why, desc;
    CHECK(fal_parse("2.47", &f, &why, &desc));
    CHECK_EQ(f.on, 1);
    CHECK_EQ(desc, std::string("every depth: 2.47"));
    for (int d = 1; d < kFalDepths; ++d) CHECK_EQ(f.m[d], fal_fixed(2.47));
    CHECK(fal_parse("1:1.65,2:2.06,3:2.32,4:2.47", &f, &why, &desc));
    CHECK_EQ(desc, std::string("1: 1.65, 2: 2.06, 3: 2.32, 4: 2.47"));
    CHECK_EQ(f.m[1], fal_fixed(1.65));
    CHECK_EQ(f.m[3], fal_fixed(2.32));
    CHECK_EQ(f.m[4], fal_fixed(2.47));
    CHECK_EQ(f.m[9], fal_fixed(2.47));               /* past the last listed depth: its AL */
    CHECK(fal_parse("3:2.32,4:2.47", &f, &why, &desc));
    CHECK_EQ(f.m[1], fal_fixed(2.32));               /* below the first listed depth: the first's */
    CHECK_EQ(f.m[2], fal_fixed(2.32));
    CHECK_EQ(f.m[0], 0u);
    for (const char* bad : { "", "0.9", "66", "abc", "2.47x", "4:5.1", "0:1.5", "17:2", "2:2,2:2.1", "2:", ":2", "2;2.0" })
        CHECK(!fal_parse(bad, &f, &why, &desc));
    CHECK_EQ(fal_fixed(2.47) >> 24, 1u);
    CHECK_EQ(fal_fixed(1.0), 0u);
}

/* The card's forced acceptance is the host's (Engine::collect_step: accept_forced over fal_count's draw, then the cut
 * over the EMITTED tokens): for any drafts, targets, stop tokens, keys and slots, a row's StepSlot holds the host's count
 * and the token after it -- the draft itself where a forced draft is the stop token. The engine refuses a step where the
 * two disagree. Seeded; a failure prints the case. */
TEST(the_cards_forced_acceptance_is_the_hosts_with_the_cut_over_the_emitted_tokens) {
    ForceAl f;
    std::string why;
    CHECK(fal_parse("1:1.65,2:2.06,3:2.32,4:2.47,5:2.59,6:2.66,7:3.1,8:4.4", &f, &why, nullptr));
    uint32_t rng = 0xfa1ce5u;
    int bad = 0, cut_on_draft = 0, forced_wrong = 0, kept_eos = 0;
    for (int c = 0; c < 10000 && !bad; ++c) {
        Slab s(ADV_ACCEPT);
        s.a.fal = f;
        s.a.fal.key = lcg(rng);
        s.a.fal.seed = 0x51ed5eedu;
        int n_eog = 0;
        int32_t eog_ids[3];
        for (int32_t t : { 2, 3, 8 }) if (lcg(rng) % 4 == 0) eog_ids[n_eog++] = t;
        for (int j = 0; j < n_eog; ++j) s.eog[j] = eog_ids[j];
        s.a.n_eog = n_eog;
        auto is_eog = [&](int32_t t) { return std::find(eog_ids, eog_ids + n_eog, t) != eog_ids + n_eog; };
        const int n_rows = 1 + (int)(lcg(rng) % 4);
        int k = 0, out_row = 0;
        struct Want { int card, acc, tok, head, hrow; } want[4];
        for (int i = 0; i < n_rows; ++i) {
            const int n_spec = (int)(lcg(rng) % 9);
            const int ctx = (int)(lcg(rng) % 1000);
            const int card = (i + c) % Slab::kSeq;   /* rows name distinct slots, moving with the case */
            /* F77: a row whose request runs under ignore_eos carries kAdvAuxKeepEos; its drafted stop tokens do not cut */
            const bool ign = lcg(rng) % 3 == 0;
            s.row(i, true, k, 1 + n_spec, ctx, card, k, out_row, n_spec | (ign ? (int32_t)kAdvAuxKeepEos : 0));
            int32_t draft[8] = {}, target[9] = {};
            s.w[Slab::TOK + k] = 50;
            for (int j = 0; j < n_spec; ++j) { draft[j] = 1 + (int32_t)(lcg(rng) % 9); s.w[Slab::TOK + k + 1 + j] = draft[j]; }
            for (int j = 0; j <= n_spec; ++j) { target[j] = 1 + (int32_t)(lcg(rng) % 9); s.src[out_row + j] = target[j]; }
            int32_t out[9] = {}, acc = -1;
            const int32_t n = fal_count(s.a.fal, s.a.fal.key, card, n_spec);
            CHECK_OK(accept_forced(draft, n_spec, target, n, out, &acc));
            const int32_t cut = ign ? acc : accept_cut_at_eog(out, acc, is_eog);
            kept_eos += ign && accept_cut_at_eog(out, acc, is_eog) < acc;
            cut_on_draft += cut < acc;
            for (int j = 0; j < cut; ++j) forced_wrong += draft[j] != target[j];
            want[i] = { card, cut, out[cut], ctx + cut, k + cut };
            out_row += 1 + n_spec;
            k += 1 + n_spec;
        }
        s.run();
        for (int i = 0; i < n_rows && !bad; ++i) {
            const StepSlot& S = s.st[want[i].card];
            const bool ok = S.acc == want[i].acc && S.tok[0] == want[i].tok && S.n_acc == want[i].acc + 1 &&
                            S.head == want[i].head && S.ctx == want[i].head + 1 && S.hrow == want[i].hrow;
            if (!ok) {
                bad = 1;
                CHECK(ok);
                std::fprintf(stderr, "    case %d, row %d: card acc %d tok %d head %d; host acc %d tok %d head %d\n", c, i,
                             S.acc, S.tok[0], S.head, want[i].acc, want[i].tok, want[i].head);
            }
        }
    }
    CHECK_EQ(bad, 0);
    CHECK(cut_on_draft > 100);    /* a forced draft that is a stop token ends the run on the card too */
    CHECK(kept_eos > 50);         /* ... unless the request runs under ignore_eos (F77) */
    CHECK(forced_wrong > 1000);   /* the forced count accepts drafts the target did not draw */
}

/* RADIANCE_DRAFT_FORCE_AL_CUT=0 (ForceAl::nocut): no cut inside a forced verify -- the card keeps every drawn draft and
 * the token after them, stop tokens or not, as the host does (collect_step skips accept_cut_at_eog). Every draft a stop
 * token here, so the cut form would end every verify at 0. Seeded. */
TEST(the_forced_acceptance_without_the_cut_keeps_every_drawn_draft_on_the_card_and_the_host) {
    ForceAl f;
    std::string why;
    CHECK(fal_parse("1:1.65,2:2.06,3:2.32,4:2.47,5:2.59,6:2.66,7:3.1,8:4.4", &f, &why, nullptr));
    f.nocut = 1;
    uint32_t rng = 0xc0ffeeu;
    int bad = 0;
    int64_t kept = 0;
    for (int c = 0; c < 4000 && !bad; ++c) {
        Slab s(ADV_ACCEPT);
        s.a.fal = f;
        s.a.fal.key = lcg(rng);
        s.set_eog({ 2, 3 });
        const int n_spec = 1 + (int)(lcg(rng) % 8);
        const int card = c % Slab::kSeq;
        s.row(0, true, 0, 1 + n_spec, 500, card, 0, 0, n_spec);
        int32_t draft[8] = {}, target[9] = {};
        s.w[Slab::TOK] = 50;
        for (int j = 0; j < n_spec; ++j) { draft[j] = 2 + (int32_t)(lcg(rng) % 2); s.w[Slab::TOK + 1 + j] = draft[j]; }
        for (int j = 0; j <= n_spec; ++j) { target[j] = 4 + (int32_t)(lcg(rng) % 5); s.src[j] = target[j]; }
        int32_t out[9] = {}, acc = -1;
        const int32_t n = fal_count(s.a.fal, s.a.fal.key, card, n_spec);
        CHECK_OK(accept_forced(draft, n_spec, target, n, out, &acc));
        s.run();
        const StepSlot& S = s.st[card];
        if (!(S.acc == acc && S.acc == n && S.tok[0] == out[acc] && S.tok[0] == target[n] && S.head == 500 + n)) {
            bad = 1;
            CHECK(false);
            std::fprintf(stderr, "    case %d: card acc %d tok %d; host acc %d tok %d (drawn %d)\n", c, S.acc, S.tok[0], acc,
                         out[acc], n);
        }
        kept += n;
    }
    CHECK_EQ(bad, 0);
    CHECK(kept > 4000);   /* drafts that are all stop tokens were kept */
}

/* The forced count's mean is AL - 1 at every depth of the golden Qwen curve (thinking on, SPEED-Bench coding; AgentX):
 * 10,000 verifies a depth on the card's acceptance, over keys that step by one and four slots, with drafts that never
 * equal the target (the agreement rule would accept none). Within 1 % of the AL, and only floor(AL - 1) or one more a
 * verify (vLLM's minimum-variance schedule). Negative control: the same rows without `fal.on` accept nothing. */
TEST(the_forced_acceptance_length_is_the_golden_one_within_a_percent_over_ten_thousand_verifies) {
    ForceAl f;
    std::string why;
    CHECK(fal_parse("1:1.65,2:2.06,3:2.32,4:2.47", &f, &why, nullptr));
    f.seed = 0x51ed5eedu;
    const double golden[5] = { 0, 1.65, 2.06, 2.32, 2.47 };
    for (int d = 1; d <= 4; ++d) {
        int64_t sum = 0, off = 0, natural = 0;
        const int lo = (int)std::floor(golden[d] - 1.0);
        for (int c = 0; c < 10000; ++c) {
            for (int arm = 0; arm < 2; ++arm) {
                Slab s(ADV_ACCEPT);
                if (arm == 0) { s.a.fal = f; s.a.fal.key = 1000u + (uint32_t)(c / 4); }
                const int card = c % 4;
                s.row(0, true, 0, 1 + d, 100, card, 0, 0, d);
                s.w[Slab::TOK] = 50;
                for (int j = 0; j < d; ++j) s.w[Slab::TOK + 1 + j] = 7;     /* drafts 7, targets 9: never agree */
                for (int j = 0; j <= d; ++j) s.src[j] = 9;
                s.run();
                const int acc = s.st[card].acc;
                if (arm == 0) { sum += acc; off += acc != lo && acc != lo + 1; }
                else natural += acc;
            }
        }
        const double al = 1.0 + (double)sum / 10000.0;
        std::fprintf(stderr, "    depth %d: realized AL %.4f over 10,000 verifies, golden %.2f (%+.2f %%)\n", d, al, golden[d],
                     100.0 * (al - golden[d]) / golden[d]);
        CHECK(std::fabs(al - golden[d]) <= 0.01 * golden[d]);
        CHECK_EQ(off, 0);
        CHECK_EQ(natural, 0);
    }
}

/* FINDINGS F77 (AgentX smoke agx1: AL 2.1079 vs 2.47 at depth 4, 32.5 % of verifies cut at a drafted stop token although
 * every request ran under ignore_eos): on a text whose drafts are ALL stop tokens, a row under ignore_eos (kAdvAuxKeepEos)
 * realizes the golden AL within 1 % over 10,000 verifies, as a text without stops does; the same rows without the bit
 * (a request that a stop token ends) accept nothing -- the cut at the first drafted stop, the negative control. */
TEST(under_ignore_eos_drafted_stop_tokens_keep_the_golden_acceptance_length) {
    ForceAl f;
    std::string why;
    CHECK(fal_parse("1:1.65,2:2.06,3:2.32,4:2.47", &f, &why, nullptr));
    f.seed = 0x51ed5eedu;
    const double golden[5] = { 0, 1.65, 2.06, 2.32, 2.47 };
    for (int d = 1; d <= 4; ++d) {
        int64_t keep = 0, ends = 0;
        for (int c = 0; c < 10000; ++c) {
            for (int arm = 0; arm < 2; ++arm) {
                Slab s(ADV_ACCEPT);
                s.a.fal = f;
                s.a.fal.key = 7000u + (uint32_t)(c / 4);
                s.set_eog({ 2 });
                const int card = c % 4;
                s.row(0, true, 0, 1 + d, 100, card, 0, 0, d | (arm == 0 ? (int32_t)kAdvAuxKeepEos : 0));
                s.w[Slab::TOK] = 50;
                for (int j = 0; j < d; ++j) s.w[Slab::TOK + 1 + j] = 2;     /* every draft the stop token */
                for (int j = 0; j <= d; ++j) s.src[j] = 9;
                s.run();
                (arm == 0 ? keep : ends) += s.st[card].acc;
            }
        }
        const double al = 1.0 + (double)keep / 10000.0;
        std::fprintf(stderr, "    stops drafted, ignore_eos, depth %d: realized AL %.4f, golden %.2f (%+.2f %%); without ignore_eos %.4f\n",
                     d, al, golden[d], 100.0 * (al - golden[d]) / golden[d], 1.0 + (double)ends / 10000.0);
        CHECK(std::fabs(al - golden[d]) <= 0.01 * golden[d]);
        CHECK_EQ(ends, 0);
    }
}

/* tp8 DRAFTER round 157 (COORD 22:21, DS AGENTX IMAGE): the golden DeepSeek V4.1 Flash DSpark curve (probabilistic draft,
 * block verify; SPEED-Bench coding, ~/gpu/agentx/notes/golden/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml),
 * both thinking modes, depths 1-5 (the drafter's block 5; the pair verifies 1..5 under --draft-window adaptive and its short
 * blocks of 2 / 3). (a) The card's ADV_ACCEPT over 10,000 verifies a depth, eight slots a key (keys step as the pair's
 * step numbers), drafts that never agree: realized AL within 1 % of the golden, every count floor or floor + 1;
 * (b) the same with EVERY draft the stop token under ignore_eos (kAdvAuxKeepEos): within 1 %, 0 cut; without the bit
 * nothing is accepted (the negative control); (c) the draw itself over 10,000 keys x 64 slots (the pair's slot range
 * at --max-num-seqs 64): the host's fal_count mean within 0.25 % of AL - 1 at every depth. */
TEST(the_golden_deepseek_dspark_curve_is_realized_within_a_percent_at_every_depth_and_both_modes) {
    struct Mode { const char* name; const char* table; double al[6]; };
    const Mode modes[2] = { { "thinking_off", "1:1.88,2:2.62,3:3.27,4:3.73,5:4.07", { 0, 1.88, 2.62, 3.27, 3.73, 4.07 } },
                            { "thinking_on", "1:1.81,2:2.43,3:2.90,4:3.26,5:3.51", { 0, 1.81, 2.43, 2.90, 3.26, 3.51 } } };
    for (const Mode& md : modes) {
        ForceAl f;
        std::string why, desc;
        CHECK(fal_parse(md.table, &f, &why, &desc));
        f.seed = 0x51ed5eedu;
        for (int d = 1; d <= 5; ++d) {
            const int lo = (int)std::floor(md.al[d] - 1.0);
            int64_t sum = 0, off = 0, keep = 0, ends = 0, cut = 0;
            for (int c = 0; c < 10000; ++c) {
                const int card = c % 8;
                const uint32_t key = 40000u + (uint32_t)(c / 8);
                for (int arm = 0; arm < 3; ++arm) {
                    Slab s(ADV_ACCEPT);
                    s.a.fal = f;
                    s.a.fal.key = key;
                    if (arm > 0) s.set_eog({ 2 });
                    s.row(0, true, 0, 1 + d, 100, card, 0, 0, d | (arm == 1 ? (int32_t)kAdvAuxKeepEos : 0));
                    s.w[Slab::TOK] = 50;
                    for (int j = 0; j < d; ++j) s.w[Slab::TOK + 1 + j] = arm == 0 ? 7 : 2;   /* arm 1 / 2: every draft a stop */
                    for (int j = 0; j <= d; ++j) s.src[j] = 9;
                    s.run();
                    const int acc = s.st[card].acc;
                    if (arm == 0) { sum += acc; off += acc != lo && acc != lo + 1; }
                    else if (arm == 1) { keep += acc; cut += acc < fal_count(f, key, card, d); }
                    else ends += acc;
                }
            }
            const double al = 1.0 + (double)sum / 10000.0, alk = 1.0 + (double)keep / 10000.0;
            double draw = 0;
            for (uint32_t k = 0; k < 10000; ++k)
                for (int sl = 0; sl < 64; ++sl) draw += fal_count(f, 90000u + k, sl, d);
            draw = 1.0 + draw / 640000.0;
            std::fprintf(stderr, "    DS %s depth %d: golden %.2f; card AL %.4f (%+.2f %%), stops drafted under ignore_eos %.4f "
                                 "(%+.2f %%, %lld cut), without ignore_eos %.4f; draw over 64 slots %.4f (%+.3f %%)\n",
                         md.name, d, md.al[d], al, 100.0 * (al - md.al[d]) / md.al[d], alk,
                         100.0 * (alk - md.al[d]) / md.al[d], (long long)cut, 1.0 + (double)ends / 10000.0, draw,
                         100.0 * (draw - md.al[d]) / md.al[d]);
            CHECK(std::fabs(al - md.al[d]) <= 0.01 * md.al[d]);
            CHECK(std::fabs(alk - md.al[d]) <= 0.01 * md.al[d]);
            CHECK(std::fabs(draw - md.al[d]) <= 0.0025 * md.al[d]);
            CHECK_EQ(off, 0);
            CHECK_EQ(cut, 0);
            CHECK_EQ(ends, 0);
        }
        /* a depth past the table (the walk never verifies more than its block 5): reads depth 5's AL */
        CHECK_EQ(f.m[6], f.m[5]);
    }
}

/* ================================================================== ADV_TRUNK */

/* A verify step issued ahead takes its rows from the StepSlots: the bonus token and the head's
 * proposals as tokens, positions from the committed context, the rollback count, each group's
 * length and every slot through the row's own block table. Rows differ in offset, length,
 * context and StepSlot; a host row keeps what the host staged; a position past the table's pitch
 * or on an unassigned block gets no slot. A wrong row here writes K/V into another sequence's
 * blocks or reads the wrong token, with no error anywhere. */
TEST(a_step_issued_ahead_takes_every_rows_tokens_positions_and_slots_from_its_step_slot) {
    Slab s(ADV_TRUNK, /*n_groups=*/2, /*block=*/4);
    /* Row 0: three positions (two drafts) for card 2, block b of its table at 100 + 3b. */
    s.row(0, true, 0, 3, /*ctx bound=*/45, /*card=*/2, 0, 0, 2);
    for (int b = 0; b < Slab::kPitch; ++b) s.bt(0, 0)[b] = 100 + 3 * b;
    s.st[2].ctx = 37; s.st[2].n_acc = 2;
    s.st[2].tok[0] = 501; s.st[2].tok[1] = 502; s.st[2].tok[2] = 503;
    /* Row 1: a host-staged prefill row, which no advance may touch. */
    s.row(1, false, 3, 2, 70, 4, 4, -1, 0);
    s.w[Slab::TOK + 3] = 900; s.w[Slab::TOK + 4] = 901;
    s.w[Slab::POS + 3] = 70;  s.w[Slab::POS + 4] = 71;
    s.slot(0, 3) = 1234;      s.slot(0, 4) = 1235;
    s.w[Slab::ACC + 1] = 1;
    s.used(0, 1) = 72;
    /* Row 2: one position for card 0, whose second block was never assigned. */
    s.row(2, true, 5, 1, 64, 0, 5, 3, 0);
    s.bt(0, 2)[1] = -1;
    s.st[0].ctx = 6; s.st[0].n_acc = 1; s.st[0].tok[0] = 777;
    /* Row 3: three positions for card 5 in a table rebased at 8; the last falls past the
     * pitch (position 72 is block (72 - 8) / 4 = 16). */
    s.row(3, true, 6, 3, 80, 5, 6, 4, 2);
    s.first(0, 3) = 8;
    s.st[5].ctx = 70; s.st[5].n_acc = 3;
    s.st[5].tok[0] = 601; s.st[5].tok[1] = 602; s.st[5].tok[2] = 603;
    s.run();

    const int32_t tok[9]  = { 501, 502, 503, 900, 901, 777, 601, 602, 603 };
    const int32_t pos[9]  = { 37, 38, 39, 70, 71, 6, 70, 71, 72 };
    /* Paged slot = table[(p - first) / 4] * 4 + p % 4. */
    const int32_t slot[9] = { (100 + 3 * 9) * 4 + 1, (100 + 3 * 9) * 4 + 2, (100 + 3 * 9) * 4 + 3,
                              1234, 1235, -1, 15 * 4 + 2, 15 * 4 + 3, -1 };
    for (int t = 0; t < 9; ++t) {
        CHECK_EQ(s.w[Slab::TOK + t], tok[t]);
        CHECK_EQ(s.w[Slab::POS + t], pos[t]);
        CHECK_EQ(s.slot(0, t), slot[t]);
    }
    const int32_t ctx[4] = { 37, 70, 6, 70 }, acc[4] = { 2, 1, 1, 3 };
    const int32_t used0[4] = { 40, 72, 7, 65 }, used1[4] = { 40, 0, 7, 73 };
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ(s.w[Slab::CTX + i], ctx[i]);
        CHECK_EQ(s.w[Slab::ACC + i], acc[i]);
        CHECK_EQ(s.used(0, i), used0[i]);   /* from the table's first position */
        CHECK_EQ(s.used(1, i), used1[i]);   /* a state group counts from 0 and has no slots */
    }
    for (int t = 0; t < 9; ++t) CHECK_EQ(s.slot(1, t), 0);
}

/* A row the card moves keeps the host's offset between its position and its rotary position on
 * all three planes (a text row after an image rotates at its index plus a shift); a row whose
 * position does not move keeps the host's three components, which differ for a media token. A
 * wrong shift misplaces every M-RoPE text row after a picture during speculation. */
TEST(a_moved_row_keeps_its_rotary_shift_and_an_unmoved_row_keeps_its_components) {
    Slab s(ADV_TRUNK);
    s.a.rope_off = Slab::ROPE * 4;
    s.a.rope_pitch = 3;
    int32_t* r = &s.w[Slab::ROPE];
    /* Row 0 (one position) moves from the bound 120 to 100; its rotary index was 120 + 7. */
    s.row(0, true, 0, 1, 120, 0, 0, 0, 0);
    s.w[Slab::POS + 0] = 120;
    r[0] = 127; r[3 + 0] = 127; r[6 + 0] = 127;
    s.st[0].ctx = 100; s.st[0].n_acc = 1; s.st[0].tok[0] = 11;
    /* Row 1 (two positions) is already where the card puts it: a media row's three components
     * stay as the host staged them. */
    s.row(1, true, 1, 2, 50, 1, 1, 1, 1);
    s.w[Slab::POS + 1] = 50; s.w[Slab::POS + 2] = 51;
    r[1] = 10; r[3 + 1] = 20; r[6 + 1] = 30;
    r[2] = 31; r[3 + 2] = 21; r[6 + 2] = 11;
    s.st[1].ctx = 50; s.st[1].n_acc = 1; s.st[1].tok[0] = 12; s.st[1].tok[1] = 13;
    s.run();
    CHECK_EQ(s.w[Slab::POS + 0], 100);
    for (int p = 0; p < 3; ++p) CHECK_EQ(r[3 * p + 0], 107);
    CHECK_EQ(r[1], 10); CHECK_EQ(r[3 + 1], 20); CHECK_EQ(r[6 + 1], 30);
    CHECK_EQ(r[2], 31); CHECK_EQ(r[3 + 2], 21); CHECK_EQ(r[6 + 2], 11);
}

/* ================================================================== the draft passes */

/* Round r reads row i's proposal at i * src_pitch: a head with a proposal buffer lays rows out at
 * its own pitch. Reading at i instead gives sequence i the proposal of sequence i / pitch, and
 * acceptance collapses with no error. Both the round's token and the final take follow it. */
TEST(draft_rounds_read_each_rows_proposal_at_the_buffers_pitch) {
    for (int mode : { (int)ADV_ROUND, (int)ADV_TAKE }) {
        Slab s(mode);
        s.a.round = 3;
        s.a.src_pitch = 3;
        for (int i = 0; i < 3; ++i) {
            s.row(i, true, i, 1, 0, /*card=*/2 - i, i, i, 0);
            s.st[2 - i].head = 100 * (i + 1);
            for (int c = 0; c < 3; ++c) s.src[i * 3 + c] = 1000 * (i + 1) + c;
        }
        s.run();
        for (int i = 0; i < 3; ++i) {
            const StepSlot& S = s.st[2 - i];
            if (mode == ADV_ROUND) {
                CHECK_EQ(S.tok[2], 1000 * (i + 1));
                CHECK_EQ(s.w[Slab::TOK + i], 1000 * (i + 1));
                CHECK_EQ(s.w[Slab::POS + i], 100 * (i + 1) + 2);   /* head + round - 1 */
                CHECK_EQ(s.w[Slab::CTX + i], 100 * (i + 1) + 2);
            } else {
                CHECK_EQ(S.tok[3], 1000 * (i + 1));
            }
        }
    }
}

/* A history pass with `aux` host-staged positions before the verified ones: those keep the host's
 * tokens, the verified positions up to the last committed one take the sampled tokens, and rows
 * past it repeat it, so no rejected draft's hidden state reaches the head's cache. */
TEST(a_history_pass_keeps_the_hosts_rows_and_repeats_the_last_committed_one) {
    Slab s(ADV_HIST);
    s.row(0, true, 0, 5, 0, 1, 0, 6, /*aux=*/2);
    s.w[Slab::TOK + 0] = 41; s.w[Slab::TOK + 1] = 42;
    s.w[Slab::OUT + 0] = 20;
    s.st[1].head = 103; s.st[1].acc = 1;
    s.src[6] = 7001; s.src[7] = 7002; s.src[8] = 7003;
    s.run();
    /* base = head - acc - aux = 100; rows reach index aux + acc = 3. */
    const int32_t pos[5] = { 100, 101, 102, 103, 103 }, tok[5] = { 41, 42, 7001, 7002, 7002 };
    for (int j = 0; j < 5; ++j) {
        CHECK_EQ(s.w[Slab::POS + j], pos[j]);
        CHECK_EQ(s.w[Slab::TOK + j], tok[j]);
        CHECK_EQ(s.w[Slab::OUT + j], 20 + (j < 3 ? j : 3));
        CHECK_EQ(s.slot(0, j), pos[j]);
    }
    CHECK_EQ(s.w[Slab::CTX], 100);
    CHECK_EQ(s.used(0, 0), 104);        /* ends at the last committed position, 103 */
}

/* Attention places row j of a q_len-row run at seqused - q_len + j and reads keys up to there
 * (attn_paged's contract, libref/ref_attn.cpp; libr4d's decode kernel computes the same `pos`).
 * So on every pass the card stages, the last row of a run -- round 1's input on a history pass,
 * the only row whose output the head goes on with -- must sit exactly at its own position, and no
 * row may count past its own: a key past it is a position the head's layer has not written for
 * this sequence. (After a verify that accepted acc < n_spec drafts, a history pass's whole run
 * length would put its last row n_spec - acc positions too far.) */
TEST(no_draft_pass_row_reads_keys_past_its_own_position) {
    const int n_spec = 3;
    for (int aux = 0; aux <= 2; ++aux)
        for (int acc = 0; acc <= n_spec; ++acc) {
            Slab s(ADV_HIST);
            const int n = aux + 1 + n_spec, head = 200 + aux + acc;
            s.row(0, true, 0, n, 0, /*card=*/3, 0, 0, aux);
            s.st[3].head = head; s.st[3].acc = acc;
            s.run();
            const int32_t used = s.used(0, 0);
            for (int j = 0; j < n; ++j)
                CHECK(used - n + j <= s.w[Slab::POS + j]);
            CHECK_EQ(s.w[Slab::POS + n - 1], head);
            CHECK_EQ(used - n + (n - 1), head);
        }
    for (int round = 2; round <= n_spec; ++round) {
        Slab s(ADV_ROUND);
        s.a.round = round;
        s.row(0, true, 0, 1, 0, /*card=*/1, 0, 0, 0);
        s.st[1].head = 300;
        s.run();
        CHECK_EQ(s.used(0, 0) - 1, s.w[Slab::POS]);
        CHECK_EQ(s.w[Slab::POS], 300 + round - 1);
    }
}

/* The same pass right after a one- or two-token prompt, where the run is longer than the context
 * it ends at (head + 1 < aux + 1 + n_spec): its first rows then count before position 0. Nothing
 * reads their output and attention gives such a row zeros (op_attn_paged_rows_before_the_context
 * in ref_test); what must hold is that every row still stores at a real position of its own
 * table, the context is at least one key, and the last row sits at the committed position. */
TEST(a_history_pass_right_after_a_tiny_prompt_stores_every_row_at_a_real_position) {
    const int n_spec = 3;
    int negative = 0;
    for (int base = 1; base <= 2; ++base)            /* the bonus token's position: a 1-2 token prompt */
        for (int aux = 0; aux <= 2; ++aux)
            for (int acc = 0; acc <= n_spec; ++acc) {
                Slab s(ADV_HIST, /*n_groups=*/1, /*block=*/4);
                const int n = aux + 1 + n_spec, head = base + aux + acc;
                s.row(0, true, 0, n, 0, /*card=*/2, 0, 0, aux);
                s.st[2].head = head; s.st[2].acc = acc;
                s.run();
                const int32_t used = s.used(0, 0);
                CHECK_EQ(used, head + 1);
                CHECK(used >= 1);
                for (int j = 0; j < n; ++j) {
                    const int32_t p = s.w[Slab::POS + j];
                    CHECK(p >= base && p <= head);
                    CHECK_EQ(s.slot(0, j), p);         /* block b at entry b: slot == position */
                }
                CHECK_EQ(used - n + (n - 1), head);
                if (used - n < 0) ++negative;
            }
    CHECK(negative > 0);                            /* the cases the test is for were reached */
}

/* What the card writes into a draft pass, for both head shapes. A verify at positions 101..105
 * accepted two drafts: committed position 103, trunk token 7003; slot p is position p. A head
 * with its own cache gets the verified run, tail repeated, and a cacheless head the committed
 * position; both get a context ending there, every round. */
TEST(the_card_stages_a_cacheless_head_at_the_committed_position) {
    auto slab = [](Slab& s, int n_rows, int round, bool shared, int shift) {
        s.a.round = round;
        s.a.shared_kv = shared ? 1 : 0;
        s.a.rot_shift = shift;
        s.row(0, true, 0, n_rows, 0, 0, 0, 0, 0);
        s.w[Slab::OUT] = 40;   /* the host staged the run's first trunk row */
        s.src[0] = 7001; s.src[1] = 7002; s.src[2] = 7003; s.src[3] = 7004; s.src[4] = 7005;
        s.st[0].head = 103; s.st[0].acc = 2; s.st[0].ctx = 104; s.st[0].n_acc = 3;
        s.st[0].tok[0] = 7003;
    };
    /* The history pass. */
    {
        Slab o(ADV_HIST);
        slab(o, 5, 0, false, 0);
        o.run();
        const int32_t pos[5] = { 101, 102, 103, 103, 103 }, tok[5] = { 7001, 7002, 7003, 7003, 7003 };
        for (int j = 0; j < 5; ++j) {
            CHECK_EQ(o.w[Slab::POS + j], pos[j]);
            CHECK_EQ(o.w[Slab::TOK + j], tok[j]);
            CHECK_EQ(o.w[Slab::OUT + j], 40 + (j < 2 ? j : 2));
            CHECK_EQ(o.slot(0, j), pos[j]);
        }
        CHECK_EQ(o.used(0, 0), 104);        /* the committed positions and no more */
        CHECK_EQ(o.w[Slab::CTX], 101);
    }
    for (int shift = 0; shift < 2; ++shift) {
        Slab s(ADV_HIST);
        slab(s, 1, 0, true, shift);
        s.run();
        CHECK_EQ(s.w[Slab::POS], 103 + shift);
        CHECK_EQ(s.w[Slab::TOK], 7003);
        CHECK_EQ(s.w[Slab::OUT], 42);
        CHECK_EQ(s.used(0, 0), 104);        /* the committed positions and no more */
        CHECK_EQ(s.w[Slab::CTX], 103);
    }
    /* Round 3: the old head two positions on, the cacheless one where it was. */
    {
        Slab o(ADV_ROUND);
        slab(o, 1, 3, false, 0);
        o.src[0] = 9001;
        o.run();
        CHECK_EQ(o.w[Slab::POS], 105);
        CHECK_EQ(o.used(0, 0), 106);
        CHECK_EQ(o.w[Slab::TOK], 9001);
        CHECK_EQ(o.st[0].tok[2], 9001);
    }
    for (int shift = 0; shift < 2; ++shift) {
        Slab s(ADV_ROUND);
        slab(s, 1, 3, true, shift);
        s.src[0] = 9001;
        s.run();
        CHECK_EQ(s.w[Slab::POS], 103 + shift);
        CHECK_EQ(s.used(0, 0), 104);
        CHECK_EQ(s.w[Slab::CTX], 103);
        CHECK_EQ(s.w[Slab::TOK], 9001);
        CHECK_EQ(s.st[0].tok[2], 9001);
    }
}

/* ================================================================== the block drafter */

/* A block drafter's query row on the card: the anchor (the verify's chosen token) at the
 * committed end, the row's mask id (`aux`) at every position after it, slots through the row's
 * own table and the group's length to the block's end. The host staged the furthest the anchor
 * could be; a host row is left as staged. A wrong base drafts from the wrong position and
 * acceptance collapses with no error; a wrong slot writes the drafter's K/V into another block. */
TEST(a_block_query_row_takes_its_anchor_and_position_from_the_step_slot) {
    Slab s(ADV_BLOCK, /*n_groups=*/1, /*block=*/4);
    /* Row 0: a block of four for card 3, staged at 60; the card has it at 50. */
    s.row(0, true, 0, 4, 60, 3, 0, -1, /*mask=*/4);
    for (int b = 0; b < Slab::kPitch; ++b) s.bt(0, 0)[b] = 100 + b;
    s.st[3].ctx = 50; s.st[3].tok[0] = 777;
    /* Row 1: host-staged, untouched. */
    s.row(1, false, 4, 2, 30, 4, 0, -1, 9);
    s.w[Slab::TOK + 4] = 900; s.w[Slab::TOK + 5] = 901;
    s.w[Slab::POS + 4] = 30;  s.w[Slab::POS + 5] = 31;
    /* Row 2: card 1 at 7 with mask 9; its block 1 (positions 4..7) was never assigned. */
    s.row(2, true, 6, 4, 20, 1, 0, -1, 9);
    s.bt(0, 2)[1] = -1;
    s.st[1].ctx = 7; s.st[1].tok[0] = 555;
    s.run();

    const int32_t tok[10] = { 777, 4, 4, 4, 900, 901, 555, 9, 9, 9 };
    const int32_t pos[10] = { 50, 51, 52, 53, 30, 31, 7, 8, 9, 10 };
    const int32_t slot[10] = { 112 * 4 + 2, 112 * 4 + 3, 113 * 4 + 0, 113 * 4 + 1, 0, 0,
                               -1, 8, 9, 10 };
    for (int t = 0; t < 10; ++t) {
        CHECK_EQ(s.w[Slab::TOK + t], tok[t]);
        CHECK_EQ(s.w[Slab::POS + t], pos[t]);
        CHECK_EQ(s.slot(0, t), slot[t]);
    }
    CHECK_EQ(s.w[Slab::CTX + 0], 50);
    CHECK_EQ(s.w[Slab::CTX + 1], 30);
    CHECK_EQ(s.w[Slab::CTX + 2], 7);
    CHECK_EQ(s.used(0, 0), 54);
    CHECK_EQ(s.used(0, 2), 11);
    CHECK_EQ(s.st[3].tok[0], 777);   /* the anchor stays the next verify's first token */
}

/* The block's proposals go into the slot behind the anchor, row i's from i * src_pitch: exactly
 * the tokens the next verify reads after its first. The anchor and host rows are untouched. */
TEST(a_block_take_puts_each_rows_proposals_behind_its_anchor) {
    Slab s(ADV_BTAKE);
    s.a.round = 3;
    s.a.src_pitch = 3;
    for (int i = 0; i < 3; ++i) {
        s.row(i, true, 4 * i, 4, 0, /*card=*/2 - i, 0, -1, 4);
        s.st[2 - i].tok[0] = 50 + i;
        for (int c = 0; c < 3; ++c) s.src[i * 3 + c] = 1000 * (i + 1) + c;
    }
    s.row(3, false, 12, 4, 0, 5, 0, -1, 4);
    s.src[9] = 4242;
    s.run();
    for (int i = 0; i < 3; ++i) {
        const StepSlot& S = s.st[2 - i];
        CHECK_EQ(S.tok[0], 50 + i);
        for (int c = 0; c < 3; ++c) CHECK_EQ(S.tok[1 + c], 1000 * (i + 1) + c);
    }
    CHECK(s.st[5].tok[1] != 4242);
}

/* The chain a pipelined block-drafter step runs, row for row: the verify's acceptance, the query
 * block at the committed end, the take, then the step issued ahead. A verify at 101..105 (four
 * drafts) accepts two, so the anchor is the target's third pick at 104, and the next verify
 * starts there with the anchor and the block's proposals. */
TEST(a_block_drafter_step_on_the_card_continues_where_the_verify_left_off) {
    StepSlot st;
    /* The verify: 7000 then drafts 7101..7104; the target picks 7101, 7102, 9999, ... */
    {
        Slab v(ADV_ACCEPT);
        v.row(0, false, 0, 5, 101, 1, 0, 0, 4);
        const int32_t t[5] = { 7000, 7101, 7102, 7103, 7104 };
        const int32_t y[5] = { 7101, 7102, 9999, 1, 2 };
        for (int j = 0; j < 5; ++j) { v.w[Slab::TOK + j] = t[j]; v.src[j] = y[j]; }
        v.run();
        st = v.st[1];
    }
    CHECK_EQ(st.acc, 2);
    CHECK_EQ(st.ctx, 104);
    CHECK_EQ(st.tok[0], 9999);
    /* The query block of four, staged at the furthest anchor, 106. */
    {
        Slab q(ADV_BLOCK);
        q.st[1] = st;
        q.row(0, true, 0, 4, 106, 1, 0, -1, 4);
        q.run();
        const int32_t tok[4] = { 9999, 4, 4, 4 };
        for (int j = 0; j < 4; ++j) {
            CHECK_EQ(q.w[Slab::TOK + j], tok[j]);
            CHECK_EQ(q.w[Slab::POS + j], 104 + j);
        }
        st = q.st[1];
    }
    /* Its three proposals, then the next verify of 1 + 3. */
    {
        Slab t(ADV_BTAKE);
        t.st[1] = st;
        t.a.round = 3;
        t.a.src_pitch = 3;
        t.row(0, true, 0, 4, 106, 1, 0, -1, 4);
        t.src[0] = 8001; t.src[1] = 8002; t.src[2] = 8003;
        t.run();
        st = t.st[1];
    }
    {
        Slab n(ADV_TRUNK);
        n.st[1] = st;
        n.row(0, true, 0, 4, 106, 1, 0, 0, 3);
        n.run();
        const int32_t tok[4] = { 9999, 8001, 8002, 8003 };
        for (int j = 0; j < 4; ++j) {
            CHECK_EQ(n.w[Slab::TOK + j], tok[j]);
            CHECK_EQ(n.w[Slab::POS + j], 104 + j);
        }
        CHECK_EQ(n.w[Slab::CTX], 104);
        CHECK_EQ(n.w[Slab::ACC], 3);
    }
}

/* ================================================================== D196: the advance without a private segment */

/* adv_row<true> (RADIANCE_ADV_NOSPILL=1, tp8 loop D196) is adv_row<false> without ADV_TRUNK's dep[] / at[] tables and
 * ADV_CTXTREE's at[] table (the card's rad_step_advance keeps 544 B of scratch a work-item for them, 68 MiB a leader card):
 * a node's depth is read back from the position the branch wrote for its parent, the store positions are adv_groups'
 * ADV_AT_RUN / ADV_AT_PATH. Both forms run on twin slabs from the same seeded draw, every mode, and every word the advance
 * can write (tokens, positions, the three rotary planes, spec_parent, context, rollback, out rows, every group's used and
 * slots) and every StepSlot must be byte-equal: trees and chains, parents out of range (adv_parent's fallback), host rows,
 * rows that sampled nothing, positions past the table, unassigned blocks, a runtime window that wraps, a 64-node tree,
 * and ADV_CTXTREE paths that are a tree's (npath = acc), a chain's (npath 0), out of range or repeating a row. */
TEST(d196_the_advance_without_its_tables_writes_what_the_tables_form_writes_in_every_mode) {
    const uint32_t seed = 0xd196a5u;
    uint32_t rng = seed;
    const int modes[] = { ADV_TRUNK, ADV_CTXTREE, ADV_ACCEPT, ADV_HIST, ADV_ROUND, ADV_TAKE, ADV_BLOCK, ADV_BTAKE };
    int bad = 0, tree_rows = 0, chain_rows = 0, ctx_rows = 0, ctx_path_rows = 0, long_trees = 0, wraps = 0;
    for (int c = 0; c < 20000 && !bad; ++c) {
        const int mode = modes[c % 8];
        const int n_groups = 1 + (int)(lcg(rng) % 2), block = (lcg(rng) % 2) ? 4 : 16;
        const uint32_t draw = lcg(rng) * 2654435761u + (uint32_t)c;
        const bool one_long = (c % 97) == 0 && (mode == ADV_TRUNK || mode == ADV_CTXTREE);
        Slab A(mode, n_groups, block), B(mode, n_groups, block);
        for (Slab* s : { &A, &B }) {
            uint32_t r = draw;
            const bool rope = lcg(r) % 2, tree = one_long || lcg(r) % 4 != 0, wrap = lcg(r) % 3 == 0;
            s->a.parent_off = tree ? Slab::PAR * 4 : -1;
            if (rope) { s->a.rope_off = Slab::ROPE * 4; s->a.rope_pitch = Slab::kTok; }
            s->a.round = 1 + (int)(lcg(r) % 3);
            s->a.src_pitch = 3;
            s->a.shared_kv = (mode == ADV_HIST || mode == ADV_ROUND) && lcg(r) % 4 == 0;
            if (wrap) s->ring(0, 2 + (int)(lcg(r) % 3));
            for (int i = 0; i < Slab::kSeq; ++i) {
                StepSlot& S = s->st[i];
                S.ctx = (int32_t)(lcg(r) % 120); S.n_acc = 1 + (int32_t)(lcg(r) % 4);
                S.acc = (int32_t)(lcg(r) % 9); S.head = S.ctx + S.acc + (int32_t)(lcg(r) % 3);
                for (int j = 0; j <= RAD_SCHED_MAX_SPEC; ++j) S.tok[j] = 1000 + (int32_t)(lcg(r) % 50);
                for (int j = 0; j < RAD_SCHED_MAX_SPEC; ++j)
                    S.par[j] = lcg(r) % 8 == 0 ? (int32_t)(lcg(r) % 70) - 3 : (int32_t)(lcg(r) % (uint32_t)(j + 1));
                S.ntree = one_long ? RAD_SCHED_MAX_SPEC : (int32_t)(lcg(r) % 70);
                const uint32_t pk = lcg(r) % 4;   /* a tree's path, a chain's, a random one (may repeat or leave the run), none */
                S.npath = pk == 0 ? S.acc : pk == 1 ? 0 : pk == 2 ? (int32_t)(lcg(r) % (uint32_t)(S.acc + 1)) : S.acc;
                int32_t at = 0;
                for (int t = 0; t < RAD_SCHED_MAX_SPEC; ++t) {
                    at += 1 + (int32_t)(lcg(r) % 3);
                    S.path[t] = pk == 2 ? (int32_t)(lcg(r) % 24) - 2 : at;
                }
                S.hrow = (int32_t)(lcg(r) % 64);
                for (int g = 0; g < n_groups; ++g) {
                    s->first(g, i) = lcg(r) % 4 == 0 ? (int32_t)(lcg(r) % 20) : 0;
                    for (int b = 0; b < Slab::kPitch; ++b)
                        s->bt(g, i)[b] = lcg(r) % 16 == 0 ? -1 : (int32_t)(lcg(r) % 200);
                    s->w[Slab::RPOS + g * Slab::kSeq + i] = (int32_t)(lcg(r) % 6) * block;
                    s->w[Slab::TLEN + g * Slab::kSeq + i] = lcg(r) % 3 == 0 ? 0 : 3 + (int32_t)(lcg(r) % 8);
                }
            }
            for (int t = 0; t < Slab::kTok; ++t) {
                s->w[Slab::TOK + t] = 50 + (int32_t)(lcg(r) % 9);
                s->w[Slab::POS + t] = (int32_t)(lcg(r) % 150);
                s->w[Slab::OUT + t] = (int32_t)(lcg(r) % 40);
                s->w[Slab::PAR + t] = (int32_t)(lcg(r) % 5) - 2;
                for (int q = 0; q < 3; ++q) s->w[Slab::ROPE + q * Slab::kTok + t] = (int32_t)(lcg(r) % 300);
                for (int g = 0; g < n_groups; ++g) s->slot(g, t) = 7777;
            }
            for (int t = 0; t < 3 * Slab::kTok; ++t) s->src[t] = 1000 + (int32_t)(lcg(r) % 50);
            s->set_eog({ 1003, 1017 });
            /* rows: offsets in order, lengths 1..9 (one row of 64 nodes now and then) */
            const int n_rows = one_long ? 1 : 1 + (int)(lcg(r) % Slab::kSeq);
            int k = 0;
            int32_t cards[Slab::kSeq];
            for (int i = 0; i < Slab::kSeq; ++i) cards[i] = i;
            for (int i = Slab::kSeq - 1; i > 0; --i) std::swap(cards[i], cards[lcg(r) % (i + 1)]);
            for (int i = 0; i < n_rows; ++i) {
                const int n = one_long ? Slab::kTok : 1 + (int)(lcg(r) % 9);
                if (k + n > Slab::kTok) break;
                const bool dev = lcg(r) % 8 != 0;
                const int rout = lcg(r) % 6 == 0 ? -1 : (int)(lcg(r) % (uint32_t)(2 * Slab::kTok));
                const int aux = (int)(lcg(r) % 9);
                s->row(i, dev, k, n, (int)(lcg(r) % 150), cards[i], k + (int)(lcg(r) % (uint32_t)n), rout, aux);
                if (s == &A && dev && mode == ADV_TRUNK) {
                    const StepSlot& S = A.st[cards[i]];
                    if (tree && n > 1 && S.ntree >= n - 1) { ++tree_rows; long_trees += n == Slab::kTok; }
                    else ++chain_rows;
                }
                if (s == &A && dev && mode == ADV_CTXTREE) {
                    ++ctx_rows;
                    const StepSlot& S = A.st[cards[i]];
                    for (int t = 0; t < S.acc; ++t) {
                        const int32_t rr = t < S.npath ? S.path[t] : t + 1;
                        if (rr >= 1 && rr < n) { ++ctx_path_rows; break; }
                    }
                }
                k += n;
            }
            if (s == &A) wraps += wrap;
        }
        A.run();
        B.run_nospill();
        const bool same_w = std::memcmp(A.w, B.w, sizeof A.w) == 0;
        const bool same_st = std::memcmp(A.st, B.st, sizeof A.st) == 0;
        if (!same_w || !same_st) {
            ++bad;
            int first = -1;
            for (int t = 0; t < Slab::END && first < 0; ++t) if (A.w[t] != B.w[t]) first = t;
            std::fprintf(stderr, "  case %d (seed 0x%x) mode %d: words %s (first differing word %d: %d vs %d), StepSlots %s\n", c,
                         seed, mode, same_w ? "equal" : "DIFFER", first, first >= 0 ? A.w[first] : 0, first >= 0 ? B.w[first] : 0,
                         same_st ? "equal" : "DIFFER");
        }
    }
    CHECK_EQ(bad, 0);
    std::fprintf(stderr, "  D196: 20000 twin draws, ADV_TRUNK tree rows %d (64-node %d), chain rows %d, ADV_CTXTREE rows %d "
                         "(with a path row %d), runtime windows %d, 0 differ = %s\n",
                 tree_rows, long_trees, chain_rows, ctx_rows, ctx_path_rows, wraps, bad == 0 ? "yes" : "NO");
    CHECK(tree_rows > 1000);
    CHECK(long_trees > 0);
    CHECK(ctx_path_rows > 1000);
}

/* The tree forms by hand, adv_row<true> alone: a 5-node tree (node 0 the bonus token; 1 and 2 under 0; 3 under 2; 4 under 3)
 * rotates at base + depth and stores at base + node, and ADV_CTXTREE's accepted path {2, 3} stores at base + 1, base + 2 while
 * the rejected nodes 1 and 4 store nowhere. */
TEST(d196_the_tables_free_tree_forms_rotate_at_the_depth_and_store_at_the_node_or_nowhere) {
    {
        Slab s(ADV_TRUNK, 1, 4);
        s.a.parent_off = Slab::PAR * 4;
        s.row(0, true, 0, 5, 40, 3, 0, 0, 4);
        StepSlot& S = s.st[3];
        S.ctx = 21; S.n_acc = 2; S.ntree = 4;
        for (int j = 0; j < 5; ++j) S.tok[j] = 300 + j;
        S.par[0] = 0; S.par[1] = 0; S.par[2] = 2; S.par[3] = 3;   /* parents of nodes 1..4 */
        s.run_nospill();
        const int32_t pos[5] = { 21, 22, 22, 23, 24 }, par[5] = { -1, 0, 0, 2, 3 };
        for (int j = 0; j < 5; ++j) {
            CHECK_EQ(s.w[Slab::TOK + j], 300 + j);
            CHECK_EQ(s.w[Slab::POS + j], pos[j]);
            CHECK_EQ(s.w[Slab::PAR + j], par[j]);
            CHECK_EQ(s.slot(0, j), 21 + j);           /* table b -> b, so slot = the store position base + j */
        }
        CHECK_EQ(s.w[Slab::CTX], 21);
        CHECK_EQ(s.w[Slab::ACC], 2);
        CHECK_EQ(s.used(0, 0), 26);
    }
    {
        Slab s(ADV_CTXTREE, 1, 4);
        s.row(0, true, 0, 5, 40, 1, 0, 0, 0);
        StepSlot& S = s.st[1];
        S.acc = 2; S.head = 33; S.npath = 2; S.path[0] = 2; S.path[1] = 3;
        s.run_nospill();
        const int32_t pos[5] = { 31, 31, 32, 33, 31 }, slot[5] = { 31, -1, 32, 33, -1 };
        for (int j = 0; j < 5; ++j) {
            CHECK_EQ(s.w[Slab::POS + j], pos[j]);
            CHECK_EQ(s.slot(0, j), slot[j]);
        }
        CHECK_EQ(s.w[Slab::CTX], 31);
        CHECK_EQ(s.used(0, 0), 36);
    }
}

RAD_TEST_MAIN()
