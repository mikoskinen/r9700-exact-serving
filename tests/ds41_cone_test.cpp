/* tests/ds41_cone_test.cpp -- lever PSK's row plans in deepseek41 (arch/deepseek41/ds41_psk_cone.h), host arithmetic only:
 *
 *   rows / plan_end   the cut rows of a layer and the stager's layer end, as design 1 / 2 issue them; lever PSK-L20
 *                     (ds41-pskl20) starts the scan at the last kv source (20).
 *   the cone rule     a row-level model of a prompt prefilled in chunks under design 1 / 2 (targets: the prompt's end,
 *                     every K-th grid point, or every chunk end), window 128, 40 layers, every row through layer 19
 *                     (layer 20 too with PSK-L20 off): a row's window key at layer l is right iff its layer input is; its
 *                     output iff its input and every key of its window at l are. Checked at every chunk: every row's
 *                     layer-20 input right (the latent / index keys come from it); at every target the window state of
 *                     every layer whole (the window - 1 keys the next position reads); at the prompt's end the last
 *                     row's layer-39 output and the DSpark taps (inputs of 37-39) of its last 129 rows. With PSK-L20 on
 *                     as off; and a control (layer 20's cone without its window of slack) fails, so the model has teeth.
 *   cone replay       lever PSK-CR (ds41-pskcr): a second row model -- a prompt whose global KV the prefix cache holds up
 *                     to `at` (the deepest grid point under a hit at any H), started at the grid point at or below
 *                     at - C_0 with NO state (every window key before it wrong, the Engram token window too unless it
 *                     is 0), its chunks up to `at` cut at EVERY layer to at's cone with no layer-20 need (no store),
 *                     then the prompt's rest as design 2 (K4 / K8 / tail-only targets); the Engram layers 1 / 14 read a
 *                     row's last 4 tokens through the token window. Checked: at `at` every layer's window keys, and from
 *                     there every chunk's layer-20 inputs, every target's window state, the end's output and taps -- for
 *                     hits at every grid point / off-grid position of several prompts, random chunkings of the replay
 *                     and of the rest, and shared heads (the second / third prompt replay at the head's grid point, the
 *                     third's snapshot at the head is whole and a fourth resumed from it is right). Controls that must
 *                     fail: a replay cone without its window of slack, a replay starting one chunk short of C_0, and
 *                     no replay at all (the fresh state read at `at`).
 *   conversations     ds41-pskcr2: snapshots carry their CONTENT (CrSnap: every layer's window keys before the position,
 *                     the token window) and a resumed request gets exactly that. A conversation is served as the
 *                     scheduler does (the deepest snapshot under the match; a replay only where the grid point lies more
 *                     than one grid step over it; a snapshot at a replay's end and at the targets past the start): every
 *                     snapshot taken is whole, every request's rows are a cold run's, at most one replay a conversation
 *                     and every later turn from a snapshot (B / C / T, fixed + random turn chains). Controls that must
 *                     fail: e9e529d's policy replays every turn; a snapshot inside a replay, or at the end of a replay
 *                     without its slack, is not whole and the turn resumed from it is wrong.
 *   pfctx_runs        lever PSK-DS: the context pass's runs -- every entry's last window + 1 rows covered, runs sorted,
 *                     disjoint, each >= 160 rows, fewer rows than the pass; no plan where nothing is skipped, the
 *                     entries cannot be told apart, or the pass is short. */
#include "rad_test.h"

#include "../arch/deepseek41/ds41_psk_cone.h"
#include "../arch/deepseek41/ds41_pf_layers.h"   /* tp8 loop P42 */

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kNL = 40, kW = 128, kFirst = 21, kL20 = 20;

/* The prefill of one prompt of N positions in `chunks` ([s, e) each, in order) under the targets `tg` (sorted chunk ends,
 * the prompt's end among them); `l20` lever PSK-L20; `c20` layer 20's cone (0: the rule's). Returns "" or what broke. */
std::string cone_model(int64_t N, const std::vector<std::pair<int64_t, int64_t>>& chunks, const std::vector<int64_t>& tg,
                       bool l20, int64_t c20 = 0) {
    std::vector<std::vector<uint8_t>> key((size_t)kNL, std::vector<uint8_t>((size_t)N, 0));
    std::vector<uint8_t> in((size_t)N), out((size_t)N);
    std::vector<int32_t> pre((size_t)N + 1);
    std::vector<std::vector<uint8_t>> tap(3, std::vector<uint8_t>((size_t)N, 0));
    const int cut0 = l20 ? kL20 : kFirst;
    for (const auto& ch : chunks) {
        const int64_t s = ch.first, e = ch.second, n = e - s;
        /* the first target past the chunk's first position */
        int64_t T1 = -1;
        for (int64_t t : tg)
            if (t > s) { T1 = t; break; }
        if (T1 < e) return "target list does not cover chunk " + std::to_string(s);
        const int32_t ahead = (int32_t)(T1 - e);
        for (int64_t p = s; p < e; ++p) in[(size_t)p] = 1;   /* the embedding: right */
        for (int l = 0; l < kNL; ++l) {
            int64_t a = s;   /* computed rows [a, e) */
            if (l >= cut0) {
                const int64_t C = (l == kL20 && c20 > 0) ? c20 : ds41cone::cone(kNL, kW, l);
                a = e - ds41cone::rows(C, ahead, n);
            }
            if (l == 20)   /* the latent / index keys: every row's layer-20 input */
                for (int64_t p = s; p < e; ++p)
                    if (!in[(size_t)p]) return "layer-20 input wrong at " + std::to_string(p);
            if (l >= 37)   /* the tap: the layer's input over every row of a layer the pass runs */
                for (int64_t p = s; p < e; ++p) tap[(size_t)(l - 37)][(size_t)p] = a < e && in[(size_t)p];
            /* the keys first (the pass stores a row's window key before any row's attention reads it) */
            for (int64_t p = a; p < e; ++p) key[(size_t)l][(size_t)p] = in[(size_t)p];
            const int64_t w0 = std::max<int64_t>(0, s - kW);
            pre[(size_t)w0] = 0;
            for (int64_t p = w0; p < e; ++p) pre[(size_t)p + 1] = pre[(size_t)p] + key[(size_t)l][(size_t)p];
            for (int64_t p = s; p < e; ++p) {
                if (p < a) { out[(size_t)p] = 0; continue; }
                const int64_t q0 = std::max<int64_t>(0, p - kW + 1);
                out[(size_t)p] = in[(size_t)p] && pre[(size_t)p + 1] - pre[(size_t)q0] == p + 1 - q0;
            }
            for (int64_t p = s; p < e; ++p) in[(size_t)p] = out[(size_t)p];
        }
        if (std::binary_search(tg.begin(), tg.end(), e))
            for (int l = 0; l < kNL; ++l)
                for (int64_t q = std::max<int64_t>(0, e - kW + 1); q < e; ++q)
                    if (!key[(size_t)l][(size_t)q])
                        return "target " + std::to_string(e) + ": layer " + std::to_string(l) + " key " + std::to_string(q) + " wrong";
        if (e == N) {
            if (!in[(size_t)N - 1]) return "the last row's output wrong";
            for (int64_t p = std::max<int64_t>(0, N - kW - 1); p < N; ++p)
                for (int k = 0; k < 3; ++k)
                    if (!tap[(size_t)k][(size_t)p]) return "tap " + std::to_string(37 + k) + " wrong at " + std::to_string(p);
        }
    }
    return "";
}

std::vector<std::pair<int64_t, int64_t>> chunked(int64_t N, int64_t first, int64_t rest) {
    std::vector<std::pair<int64_t, int64_t>> c;
    for (int64_t s = 0; s < N;) {
        const int64_t e = std::min(N, s + (c.empty() ? first : rest));
        c.push_back({ s, e });
        s = e;
    }
    return c;
}

/* design 2's targets: every K-th chunk end (the checkpoint grid's K-th, 2K-th, ... point) and the prompt's end */
std::vector<int64_t> targets_k(const std::vector<std::pair<int64_t, int64_t>>& c, int64_t N, int K) {
    std::vector<int64_t> t;
    for (size_t i = 0; i < c.size(); ++i)
        if (c[i].second == N || (i + 1) % (size_t)K == 0) t.push_back(c[i].second);
    return t;
}
std::vector<int64_t> targets_all(const std::vector<std::pair<int64_t, int64_t>>& c) {
    std::vector<int64_t> t;
    for (const auto& ch : c) t.push_back(ch.second);
    return t;
}

}  // namespace

namespace {

/* ------------------------------------------------------------------ lever PSK-CR: the cone replay's row model */
constexpr int64_t kGO = 2048, kGS = 4096;   /* the production grid: --checkpoint-interval 2048, --prefill-span 2 */
constexpr int kNgram = 4;                   /* the Engram's n-gram (its token window: ngram - 1 ids) */
int64_t gfloor(int64_t p) { return p < kGO ? 0 : kGO + (p - kGO) / kGS * kGS; }
/* the cold chunker's chunks of [a, e) on the grid (a on it): to the next grid point, then 4096 each */
std::vector<std::pair<int64_t, int64_t>> grid_chunks(int64_t a, int64_t e) {
    std::vector<std::pair<int64_t, int64_t>> c;
    for (int64_t s = a; s < e;) {
        const int64_t nx = s < kGO ? kGO : gfloor(s) + kGS;
        const int64_t t = std::min(e, nx);
        c.push_back({ s, t });
        s = t;
    }
    return c;
}
/* the chunks with a boundary at `p` too (a request's checkpoint_at splits the chunk it falls in, plan_chunk) */
std::vector<std::pair<int64_t, int64_t>> split_at(std::vector<std::pair<int64_t, int64_t>> c, int64_t p) {
    for (size_t i = 0; i < c.size(); ++i)
        if (c[i].first < p && p < c[i].second) {
            const int64_t e = c[i].second;
            c[i].second = p;
            c.insert(c.begin() + (long)i + 1, { p, e });
            break;
        }
    return c;
}
std::vector<std::pair<int64_t, int64_t>> random_chunks(int64_t a, int64_t e, std::mt19937& rng, int64_t lo = 16) {
    std::vector<std::pair<int64_t, int64_t>> c;
    for (int64_t s = a; s < e;) {
        const int64_t t = std::min(e, s + lo + (int64_t)(rng() % (uint32_t)(4097 - lo)));
        c.push_back({ s, t });
        s = t;
    }
    return c;
}
/* a request's targets past `at` up to N: the end, the tail snapshot (the grid point under N - 16), every K-th grid point
 * (K 0: tail-only), checkpoint_at (> 0) */
std::vector<int64_t> cr_targets(int64_t at, int64_t N, int K, int64_t ckpt_at = 0) {
    std::vector<int64_t> t{ N };
    const int64_t tail = gfloor(N - 16);
    if (tail > at && tail >= kGO) t.push_back(tail);
    for (int64_t i = 1; K > 0; ++i) {
        const int64_t q = kGO + (i - 1) * kGS;
        if (q >= N) break;
        if (q > at && i % K == 0) t.push_back(q);
    }
    if (ckpt_at > at && ckpt_at < N) t.push_back(ckpt_at);
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

/* ds41-pskcr2: a snapshot's content in the row model -- every layer's window keys of [pos - window + 1, pos), right or
 * not, and whether the Engram token window (the last ngram - 1 ids) is right. A restore hands exactly this to the next
 * request (the window section + the conv state of a checkpoint slot); nothing is assumed whole. */
struct CrSnap {
    int64_t pos = 0;
    std::vector<std::vector<uint8_t>> key;   /* [layer][q - (pos - window + 1)], q in [max(0, pos - window + 1), pos) */
    bool ids = false;
    bool whole() const {
        for (const auto& l : key)
            for (uint8_t b : l)
                if (!b) return false;
        return ids;
    }
};

struct CrRun {
    int64_t N = 0, at = 0, from = 0;
    std::vector<std::pair<int64_t, int64_t>> replay, rest;   /* chunks: [from, at) and [at, N) */
    std::vector<int64_t> tg;                                /* the rest's targets (N among them) */
    bool l20 = false;
    int64_t cone_sub = 0;       /* a control: every replay cone this many rows short */
    bool restored = false;      /* resumed from a snapshot at `from` (= at): the window and token window whole there */
    /* ds41-pskcr2: resumed from this snapshot at `from` (= its pos): its content, not assumed whole */
    const CrSnap* rsnap = nullptr;
    /* ds41-pskcr2: the chunk ends at which the run takes a snapshot, captured into *snaps (the scheduler's psk_ckpt: a
     * replay's end, and past it the request's targets) */
    std::vector<int64_t> snap_at;
    std::vector<CrSnap>* snaps = nullptr;
};
/* Returns "" or what broke. A row's Engram ids (layers 1 and 14, in front of the block) are right iff its ngram - 1
 * predecessors are known: from 0 (the eos window, as cold), or inside rows the sequence ran since its start, or a
 * restored token window. */
std::string cr_model(const CrRun& R) {
    const int64_t N = R.N;
    std::vector<std::vector<uint8_t>> key((size_t)kNL, std::vector<uint8_t>((size_t)N, 0));
    std::vector<uint8_t> in((size_t)N), out((size_t)N);
    std::vector<int32_t> pre((size_t)N + 1);
    std::vector<std::vector<uint8_t>> tap(3, std::vector<uint8_t>((size_t)N, 0));
    if (R.restored)
        for (int l = 0; l < kNL; ++l)
            for (int64_t q = std::max<int64_t>(0, R.from - kW + 1); q < R.from; ++q) key[(size_t)l][(size_t)q] = 1;
    if (R.rsnap) {   /* ds41-pskcr2: the snapshot's own content */
        if (R.rsnap->pos != R.from) return "restored a snapshot of " + std::to_string(R.rsnap->pos) + " at " +
                                           std::to_string(R.from);
        const int64_t q0 = std::max<int64_t>(0, R.from - kW + 1);
        for (int l = 0; l < kNL; ++l)
            for (int64_t q = q0; q < R.from; ++q) key[(size_t)l][(size_t)q] = R.rsnap->key[(size_t)l][(size_t)(q - q0)];
    }
    const auto ids_ok = [&](int64_t p) {
        return R.from == 0 || R.restored || (R.rsnap && R.rsnap->ids) || p - (kNgram - 1) >= R.from;
    };
    const int cut0 = R.l20 ? kL20 : kFirst;
    std::vector<std::pair<std::pair<int64_t, int64_t>, bool>> all;
    for (const auto& c : R.replay) all.push_back({ c, true });
    for (const auto& c : R.rest) all.push_back({ c, false });
    int64_t prev = R.from;
    for (const auto& ce : all) {
        const int64_t s = ce.first.first, e = ce.first.second, n = e - s;
        const bool rp = ce.second;
        if (s != prev) return "chunks not contiguous at " + std::to_string(s);
        prev = e;
        if (rp && e > R.at) return "a replay chunk crosses at";
        int32_t ahead = 0;
        if (rp) {
            ahead = (int32_t)(R.at - e);
        } else {
            int64_t T1 = -1;
            for (int64_t t : R.tg)
                if (t > s) { T1 = t; break; }
            if (T1 < e) return "target list does not cover chunk " + std::to_string(s);
            ahead = (int32_t)(T1 - e);
        }
        for (int64_t p = s; p < e; ++p) in[(size_t)p] = 1;   /* the embedding: right */
        for (int l = 0; l < kNL; ++l) {
            int64_t a = s;   /* computed rows [a, e) */
            if (rp || l >= cut0) {
                const int64_t C = ds41cone::cone(kNL, kW, l) - (rp ? R.cone_sub : 0);
                a = e - ds41cone::rows(C, ahead, n);
            }
            if (!rp && l == 20)   /* the latent / index keys this chunk stores: every row's layer-20 input */
                for (int64_t p = s; p < e; ++p)
                    if (!in[(size_t)p]) return "layer-20 input wrong at " + std::to_string(p);
            if (l == 1 || l == 14)   /* the Engram block: the row's own ids */
                for (int64_t p = s; p < e; ++p) in[(size_t)p] = in[(size_t)p] && ids_ok(p);
            if (l >= 37)
                for (int64_t p = s; p < e; ++p) tap[(size_t)(l - 37)][(size_t)p] = a < e && in[(size_t)p];
            for (int64_t p = a; p < e; ++p) key[(size_t)l][(size_t)p] = in[(size_t)p];
            const int64_t w0 = std::max<int64_t>(0, s - kW);
            pre[(size_t)w0] = 0;
            for (int64_t p = w0; p < e; ++p) pre[(size_t)p + 1] = pre[(size_t)p] + key[(size_t)l][(size_t)p];
            for (int64_t p = s; p < e; ++p) {
                if (p < a) { out[(size_t)p] = 0; continue; }
                const int64_t q0 = std::max<int64_t>(0, p - kW + 1);
                out[(size_t)p] = in[(size_t)p] && pre[(size_t)p + 1] - pre[(size_t)q0] == p + 1 - q0;
            }
            for (int64_t p = s; p < e; ++p) in[(size_t)p] = out[(size_t)p];
        }
        if (R.snaps && std::find(R.snap_at.begin(), R.snap_at.end(), e) != R.snap_at.end()) {   /* ds41-pskcr2 */
            CrSnap sn;
            sn.pos = e;
            const int64_t q0 = std::max<int64_t>(0, e - kW + 1);
            sn.key.assign((size_t)kNL, {});
            for (int l = 0; l < kNL; ++l)
                sn.key[(size_t)l].assign(key[(size_t)l].begin() + q0, key[(size_t)l].begin() + e);
            sn.ids = ids_ok(e);
            R.snaps->push_back(std::move(sn));
        }
        const bool tgt = (rp && e == R.at) || (!rp && std::binary_search(R.tg.begin(), R.tg.end(), e));
        if (tgt) {
            for (int l = 0; l < kNL; ++l)
                for (int64_t q = std::max<int64_t>(0, e - kW + 1); q < e; ++q)
                    if (!key[(size_t)l][(size_t)q])
                        return std::string(rp ? "replay end " : "target ") + std::to_string(e) + ": layer " +
                               std::to_string(l) + " key " + std::to_string(q) + " wrong";
            if (rp)   /* the DSpark taps of the replay end's last window + 1 rows come out too */
                for (int64_t p = std::max<int64_t>(0, e - kW - 1); p < e; ++p)
                    for (int k = 0; k < 3; ++k)
                        if (!tap[(size_t)k][(size_t)p]) return "replay end tap " + std::to_string(37 + k) + " wrong";
        }
        if (e == N) {
            if (!in[(size_t)N - 1]) return "the last row's output wrong";
            for (int64_t p = std::max<int64_t>(0, N - kW - 1); p < N; ++p)
                for (int k = 0; k < 3; ++k)
                    if (!tap[(size_t)k][(size_t)p]) return "tap " + std::to_string(37 + k) + " wrong at " + std::to_string(p);
        }
    }
    if (prev != N) return "chunks end at " + std::to_string(prev);
    return "";
}
/* The scheduler's replay for a hit of `H` tokens on a prompt of N (Scheduler::psk_cr_resume): at = the grid point under
 * min(H, N - 1), from = the grid point under at - C_0; {at <= 0}: none. */
CrRun cr_plan(int64_t N, int64_t H, int K, bool l20) {
    CrRun R;
    R.N = N;
    R.at = gfloor(std::min(H, N - 1));
    R.from = gfloor(std::max<int64_t>(0, R.at - ds41cone::cone(kNL, kW, 0)));
    R.replay = grid_chunks(R.from, R.at);
    R.rest = grid_chunks(R.at, N);
    R.tg = cr_targets(R.at, N, K);
    R.l20 = l20;
    return R;
}

}  // namespace

TEST(cone_replay_restores_every_window_at_its_end) {
    CHECK_EQ(ds41cone::cone(kNL, kW, 0), (int64_t)5152);
    int checked = 0;
    /* hits at every grid point and between them, K4 / K8 / tail-only, PSK-L20 off and on */
    for (int64_t N : { (int64_t)136216, (int64_t)64000, (int64_t)25600 + 3000, (int64_t)9000, (int64_t)6200 })
        for (int K : { 4, 8, 0 })
            for (bool l20 : { false, true })
                for (int64_t H = 2048; H < N; H += (N > 70000 ? 2048 * 5 + 77 : 1024 + 31)) {
                    const CrRun R = cr_plan(N, H, K, l20);
                    if (R.at <= 0) continue;
                    const std::string r = cr_model(R);
                    if (!r.empty())
                        fprintf(stderr, "N %lld H %lld at %lld from %lld K %d l20 %d: %s\n", (long long)N, (long long)H,
                                (long long)R.at, (long long)R.from, K, (int)l20, r.c_str());
                    CHECK(r.empty());
                    ++checked;
                }
    /* random chunkings of the replay and of the rest (pieces of 16 .. 4096 rows, as mixed steps cut them) */
    std::mt19937 rng(20261112 + 3);
    for (int it = 0; it < 60; ++it) {
        const int64_t N = 7000 + (int64_t)(rng() % 60000), H = 2048 + (int64_t)(rng() % (uint32_t)(N - 2048));
        CrRun R = cr_plan(N, H, (int)(it % 3 == 0 ? 0 : it % 3 == 1 ? 4 : 8), it % 2 == 1);
        if (R.at <= 0) continue;
        if (it % 4 != 3) R.replay = random_chunks(R.from, R.at, rng, it % 4 == 2 ? 1 : 16);
        if (it % 4 != 0) {   /* the rest in random pieces: targets at the end, or at every piece's end */
            R.rest = random_chunks(R.at, N, rng);
            R.tg.clear();
            if (it % 2) for (const auto& c : R.rest) R.tg.push_back(c.second);
            else R.tg.push_back(N);
        }
        const std::string r = cr_model(R);
        if (!r.empty()) fprintf(stderr, "random %d N %lld H %lld: %s\n", it, (long long)N, (long long)H, r.c_str());
        CHECK(r.empty());
        ++checked;
    }
    CHECK(checked > 150);
}

TEST(cone_replay_serves_a_shared_head_and_its_snapshot) {
    /* prompts B and C share A's head of h tokens, then diverge: each hits at h, replays at the grid point under it and
     * goes on; C takes the head's snapshot (checkpoint_at = branch_at = h, a target) -- its window state at h is whole,
     * so D, resumed from that snapshot (no replay), is right too */
    for (int64_t h : { (int64_t)25600, (int64_t)14336, (int64_t)30000, (int64_t)6144, (int64_t)2100 })
        for (int K : { 4, 8, 0 })
            for (bool l20 : { false, true }) {
                const int64_t N = h + 9000;
                CrRun B = cr_plan(N, h, K, l20);
                CHECK(cr_model(B).empty());
                CrRun C = B;
                C.tg = cr_targets(C.at, N, K, h);
                C.rest = split_at(C.rest, h);
                CHECK(std::binary_search(C.tg.begin(), C.tg.end(), h) || h == C.at);
                const std::string rc = cr_model(C);
                if (!rc.empty()) fprintf(stderr, "head %lld K %d: C %s\n", (long long)h, K, rc.c_str());
                CHECK(rc.empty());
                CrRun D;
                D.N = N + 500;
                D.at = D.from = h;
                D.restored = true;
                D.rest = grid_chunks(h, D.N);
                D.tg = cr_targets(h, D.N, K);
                D.l20 = l20;
                const std::string rd = cr_model(D);
                if (!rd.empty()) fprintf(stderr, "head %lld K %d: D %s\n", (long long)h, K, rd.c_str());
                CHECK(rd.empty());
            }
}

TEST(cone_replay_controls_fail) {
    /* each control breaks one premise of the replay, and the model must say so -- or it proves nothing */
    const int64_t N = 40000, H = 30000;
    CrRun R = cr_plan(N, H, 4, true);
    CHECK_EQ(R.at, (int64_t)26624);
    CHECK_EQ(R.from, (int64_t)18432);
    CHECK(cr_model(R).empty());
    {   /* a cone without its window of slack */
        CrRun c = R;
        c.cone_sub = kW;
        CHECK(!cr_model(c).empty());
    }
    {   /* a replay one chunk short (from at - 4096 < at - C_0: layer 0's cone not reached) */
        CrRun c = R;
        c.from = R.at - kGS;
        c.replay = grid_chunks(c.from, c.at);
        CHECK(!cr_model(c).empty());
    }
    {   /* no replay: the fresh state read at `at` */
        CrRun c = R;
        c.from = c.at;
        c.replay.clear();
        CHECK(!cr_model(c).empty());
    }
    {   /* a replay from inside C_0 (off the grid): C_0 itself holds; the last start that holds lies within the cones'
         * slack (C_l - C_(l+1) = window, a row reads window - 1 back; the DSpark taps' 129 rows bind at 70), and every start
         * past it fails */
        CrRun c = R;
        const int64_t C0 = ds41cone::cone(kNL, kW, 0);
        int64_t last_ok = -1;
        for (int64_t d = 0; d <= 256; d += 1) {
            c.from = R.at - C0 + d;
            c.replay = { { c.from, R.at - kGS }, { R.at - kGS, R.at } };
            if (cr_model(c).empty()) last_ok = d;
        }
        CHECK_EQ(last_ok >= 0, true);
        CHECK(last_ok < kW);   /* 70: the taps' 129 rows at layers 37..39 bind first */
        fprintf(stderr, "cone replay: starts up to %lld rows inside C_0 hold, none past them\n", (long long)last_ok);
        for (int64_t d = last_ok + 1; d <= 256; d += 17) {
            c.from = R.at - C0 + d;
            c.replay = { { c.from, R.at - kGS }, { R.at - kGS, R.at } };
            CHECK(!cr_model(c).empty());
        }
    }
}

namespace {

/* ------------------------------------------------------------------ ds41-pskcr2: conversations over the replay */
/* How the scheduler serves one request of a conversation (admit_one + psk_cr_resume + psk_ckpt), in the row model: the
 * cache's deepest snapshot at or below min(match, N - 1) (`reuse`, 0 none) and the grid point `at` under the same; arm B
 * (cr off) resumes at reuse; C / T: no replay where at <= reuse (not needed) or at - reuse <= one grid step (the cheaper
 * path, `cheaper`), else a replay from the grid point under at - C_0 to at. Snapshots (taken): a replay's end
 * (`end_snap`), and past the start the request's targets below N (the tail, K's grid points; tail-only: K 0). The
 * resumed request gets the snapshot's CONTENT (CrSnap), never an assumed-whole window. */
struct CrPolicy { bool cr = true, cheaper = true, end_snap = true; };
struct CrServed {
    std::string err;
    int how = 0;                   /* 0 cold, 1 resumed from a snapshot, 2 a replay */
    int64_t start = 0, at = 0, reuse = 0;
    std::vector<CrSnap> snaps;     /* what it took */
};
CrServed cr_serve(int64_t N, int64_t match, int K, bool l20, const CrPolicy& pol, const std::vector<CrSnap>& avail,
                  int64_t cone_sub = 0, int64_t extra_snap = 0) {
    CrServed o;
    const CrSnap* best = nullptr;
    const int64_t lim = std::min(match, N - 1);
    for (const CrSnap& x : avail)
        if (x.pos <= lim && (!best || x.pos > best->pos)) best = &x;
    o.reuse = best ? best->pos : 0;
    o.at = gfloor(lim);
    CrRun R;
    R.N = N;
    R.l20 = l20;
    R.snaps = &o.snaps;
    if (match > 0 && pol.cr && o.at > o.reuse && !(pol.cheaper && o.at - o.reuse <= kGS)) {
        o.how = 2;
        R.at = o.at;
        R.from = gfloor(std::max<int64_t>(0, o.at - ds41cone::cone(kNL, kW, 0)));
        R.replay = grid_chunks(R.from, R.at);
        R.cone_sub = cone_sub;
        if (pol.end_snap) R.snap_at.push_back(R.at);
        if (extra_snap > 0) R.snap_at.push_back(extra_snap);   /* a control: a snapshot inside the replay */
        o.start = R.from;
    } else {
        o.how = o.reuse > 0 ? 1 : 0;
        R.at = R.from = o.start = o.reuse;
        R.rsnap = best && o.reuse > 0 ? best : nullptr;
    }
    R.rest = grid_chunks(R.at, N);
    R.tg = cr_targets(R.at, N, K);
    for (int64_t t : R.tg)
        if (t < N) R.snap_at.push_back(t);
    o.err = cr_model(R);
    return o;
}
/* A conversation: a cold text of `cold` tokens, then requests each sharing `match` tokens with the one before (the first:
 * with the cold text); the cache keeps every snapshot taken on the current path (a later request's path leaves the ones
 * past its match behind). */
struct CrConv {
    std::string err;
    int replays = 0;
    std::vector<CrServed> t;
    bool all_whole = true;   /* every snapshot taken whole (every layer's window keys, the token window) */
};
CrConv cr_conversation(int64_t cold, const std::vector<std::pair<int64_t, int64_t>>& turns, int K, bool l20,
                       const CrPolicy& pol = CrPolicy{}) {
    CrConv c;
    CrPolicy coldp = pol;
    std::vector<CrSnap> avail = cr_serve(cold, 0, K, l20, coldp, {}).snaps;
    for (const CrSnap& x : avail) c.all_whole = c.all_whole && x.whole();
    for (const auto& tn : turns) {
        std::vector<CrSnap> keep;
        for (CrSnap& x : avail)
            if (x.pos <= tn.second) keep.push_back(std::move(x));
        avail = std::move(keep);
        CrServed r = cr_serve(tn.first, tn.second, K, l20, pol, avail);
        if (!r.err.empty() && c.err.empty())
            c.err = "request " + std::to_string(c.t.size() + 1) + " (N " + std::to_string(tn.first) + ", match " +
                    std::to_string(tn.second) + "): " + r.err;
        c.replays += r.how == 2;
        for (CrSnap& x : r.snaps) {
            c.all_whole = c.all_whole && x.whole();
            bool dup = false;
            for (const CrSnap& y : avail) dup = dup || y.pos == x.pos;
            if (!dup) avail.push_back(x);
        }
        c.t.push_back(std::move(r));
    }
    return c;
}

}  // namespace

/* ds41-pskcr2: the defect r00zzz-cz-tz-scr2 showed -- a request served by a replay took no snapshot, so every next turn
 * of the conversation replayed again -- and its fix, in the row model: the replay's end H is a snapshot whose content
 * (every layer's window keys of [H - 127, H), the Engram token window) is whole, the same state the request itself goes
 * on from; every later turn resumes from a snapshot (the replay's end or a tail) with that content handed over, never
 * assumed, and its answer's rows are a cold run's (end row, taps, every target's window, every chunk's layer-20 input).
 * Conversations of 3-4 turns under B (K4, no replay) / C (K4 + replay) / T (tail-only + replay), PSK-L20 off and on:
 * gpu02's (64k text, a 40960 hit then follow-up turns), sched_test's (52000, 4 turns), scr2's 20480 -> 24576 -> 23747
 * order, the first-chunk hit 4096, turns ending 200 / 228 rows past the replay's end, and 120 random ones (texts 20k-90k, turn 1 anywhere, answers 32-4000 + messages
 * 16-800, re-render 0-8 tokens): at most ONE replay a conversation (C / T: none, or turn 1's), B none, every later turn
 * from a snapshot. A 9000-token answer moves the grid point two steps past the tail: a second replay is the cheaper exact
 * path there, and exact. */
TEST(cone_replay_conversations_resume_from_whole_snapshots) {
    struct Arm { char a; int K; bool cr; };
    int checked = 0;
    for (const Arm arm : { Arm{ 'B', 4, false }, Arm{ 'C', 4, true }, Arm{ 'T', 0, true } })
        for (bool l20 : { false, true }) {
            CrPolicy pol;
            pol.cr = arm.cr;
            const std::vector<std::pair<int64_t, std::vector<std::pair<int64_t, int64_t>>>> fixed = {
                { 64000, { { 38212, 38150 }, { 38304, 38270 }, { 38560, 38500 }, { 41700, 41600 } } },
                { 52000, { { 41000, 40496 }, { 41168, 41056 }, { 44272, 44160 }, { 44432, 44320 } } },
                { 52000, { { 18917, 18592 }, { 22290, 18592 }, { 23747, 22608 } } },
                { 52000, { { 4100, 4000 }, { 4300, 4160 }, { 6900, 6800 } } },
                /* turns that end 200 / 228 rows past the snapshot they resume at (the replay's end): layer 39's cone of
                 * their end reads its window there, every layer below too (and the DSpark taps' 129 rows are their own) */
                { 52000, { { 41000, 40496 }, { 39112, 39000 }, { 39140, 39010 } } },
            };
            for (const auto& fc : fixed) {
                const CrConv c = cr_conversation(fc.first, fc.second, arm.K, l20, pol);
                if (!c.err.empty()) fprintf(stderr, "conversation %c l20 %d cold %lld: %s\n", arm.a, (int)l20,
                                            (long long)fc.first, c.err.c_str());
                CHECK(c.err.empty());
                CHECK(c.all_whole);
                CHECK(c.replays <= (arm.cr ? 1 : 0));
                for (size_t k = 1; k < c.t.size(); ++k) CHECK_EQ(c.t[k].how, 1);
                ++checked;
            }
            /* gpu02's turn chain: turn 1's grid point 34816 lies one step over K4's anchor 30720 -- B / C resume there
             * (C: the cheaper path) -- while T, with no snapshot under it, replays; every later turn from 34816 */
            {
                const CrConv c = cr_conversation(64000, fixed[0].second, arm.K, l20, pol);
                CHECK_EQ(c.t[0].at, (int64_t)34816);
                CHECK_EQ(c.t[0].how, arm.a == 'T' ? 2 : 1);
                CHECK_EQ(c.t[1].start, (int64_t)34816);
                CHECK_EQ(c.t[2].start, (int64_t)34816);
            }
            /* scr2's first-chunk hit: cold (no replay of [0, 2048)) in every arm */
            {
                const CrConv c = cr_conversation(52000, fixed[3].second, arm.K, l20, pol);
                CHECK_EQ(c.t[0].how, 0);
                CHECK_EQ(c.replays, 0);
            }
            std::mt19937 rng(20261112 + 7 + (uint32_t)arm.a + (l20 ? 100 : 0));
            for (int it = 0; it < 20; ++it) {
                const int64_t cold = 20000 + (int64_t)(rng() % 70000);
                int64_t m = 2048 + (int64_t)(rng() % (uint32_t)(cold - 2048)), n = m + 64 + (int64_t)(rng() % 3000);
                std::vector<std::pair<int64_t, int64_t>> turns{ { n, m } };
                const int nt = 3 + (int)(rng() % 2);
                for (int k = 1; k < nt; ++k) {
                    const int64_t a = 32 + (int64_t)(rng() % 3969), msg = 16 + (int64_t)(rng() % 785);
                    const int64_t mm = n + a - (int64_t)(rng() % 9);
                    n = n + a + msg;
                    turns.push_back({ n, mm });
                }
                const CrConv c = cr_conversation(cold, turns, arm.K, l20, pol);
                if (!c.err.empty()) fprintf(stderr, "random %c l20 %d it %d: %s\n", arm.a, (int)l20, it, c.err.c_str());
                CHECK(c.err.empty());
                CHECK(c.all_whole);
                CHECK(c.replays <= (arm.cr ? 1 : 0));
                CHECK(c.t[0].how == 2 || c.replays == 0);
                for (size_t k = 1; k < c.t.size(); ++k) CHECK_EQ(c.t[k].how, 1);
                ++checked;
            }
            /* a 9000-token answer: turn 3's grid point two steps past turn 2's tail -- a second replay, the cheaper
             * exact path (C / T), exact */
            {
                const CrConv c = cr_conversation(52000, { { 41000, 40496 }, { 41168, 41056 }, { 50300, 50160 } }, arm.K,
                                                 l20, pol);
                CHECK(c.err.empty());
                CHECK(c.all_whole);
                CHECK_EQ(c.t[2].how, arm.cr ? 2 : 1);
                ++checked;
            }
        }
    CHECK(checked >= 6 * 26);
}

/* ds41-pskcr2's controls -- each must fail, or the model proves nothing: (a) e9e529d's policy (no snapshot at the
 * replay's end, a replay wherever the grid point has none) replays at EVERY turn of sched_test's conversation; (b) a
 * snapshot taken inside the replay (its first chunk's end: layers 9..39 not run there) is not whole, and the turn resumed
 * from it is wrong; (c) the end snapshot of a replay whose cones lack two windows of slack is not whole (layers 38 / 39),
 * and a turn resumed from it that reads its window there (its end 200 rows past it) is wrong. */
TEST(cone_replay_conversation_controls_fail) {
    const std::vector<std::pair<int64_t, int64_t>> turns = { { 41000, 40496 }, { 41168, 41056 }, { 44272, 44160 },
                                                             { 44432, 44320 } };
    for (int K : { 4, 0 }) {
        CrPolicy old;
        old.cheaper = false;
        old.end_snap = false;
        const CrConv c = cr_conversation(52000, turns, K, false, old);
        CHECK(c.err.empty());       /* exact -- only slow */
        CHECK(c.replays > 1);       /* the at-most-once check sees it */
        CHECK_EQ(c.t[1].how, 2);
    }
    CrPolicy pol;
    std::vector<CrSnap> cold = cr_serve(52000, 0, 0, false, pol, {}).snaps;   /* tail-only: the tail 51200 only */
    std::vector<CrSnap> path;
    for (const CrSnap& x : cold)
        if (x.pos <= 40496) path.push_back(x);
    {   /* (b) */
        const CrServed t1 = cr_serve(41000, 40496, 0, false, pol, path, 0, /*extra_snap=*/34816);
        CHECK(t1.err.empty());
        CHECK_EQ(t1.how, 2);
        const CrSnap* in = nullptr;
        for (const CrSnap& x : t1.snaps)
            if (x.pos == 34816) in = &x;
        REQUIRE(in != nullptr);
        CHECK(!in->whole());
        const CrServed t2 = cr_serve(36000, 35000, 0, false, pol, { *in });
        CHECK_EQ(t2.how, 1);
        CHECK(!t2.err.empty());
    }
    {   /* (c): two windows short -- layers 38 and 39 end without their window at H */
        const CrServed t1 = cr_serve(41000, 40496, 0, false, pol, path, /*cone_sub=*/2 * kW);
        CHECK(!t1.err.empty());
        const CrSnap* end = nullptr;
        for (const CrSnap& x : t1.snaps)
            if (x.pos == 38912) end = &x;
        REQUIRE(end != nullptr);
        CHECK(!end->whole());
        /* a turn ending 200 rows past the snapshot: its rows [H, H + 95) at layer 38 read the missing keys, and layer 39's
         * cone of its end and its taps read those rows */
        const CrServed t2 = cr_serve(39112, 39000, 0, false, pol, { *end });
        CHECK_EQ(t2.how, 1);
        CHECK(!t2.err.empty());
    }
}

TEST(cone_rows_and_cones_are_design_2s) {
    CHECK_EQ(ds41cone::cone(kNL, kW, 21), (int64_t)2464);
    CHECK_EQ(ds41cone::cone(kNL, kW, 20), (int64_t)2592);
    CHECK_EQ(ds41cone::cone(kNL, kW, 39), (int64_t)160);
    for (int64_t n : { 1, 100, 160, 161, 2048, 2592, 4096 })
        for (int32_t ah : { 0, 1, 100, 2400, 2463, 2464, 2591, 2592, 5000, ds41cone::kNoHint })
            for (int l = 20; l < kNL; ++l) {
                const int64_t C = ds41cone::cone(kNL, kW, l), r = ds41cone::rows(C, ah, n);
                const int64_t want = ah == ds41cone::kNoHint ? n : ah >= C ? 0 : std::min(n, std::max(C - ah, (int64_t)160));
                CHECK_EQ(r, want);
            }
    /* nested: layer 20's cut rows hold layer 21's, and above the floor exactly one window more */
    for (int64_t n = 1; n <= 4160; n += 7)
        for (int32_t ah = 0; ah <= 6000; ah += 13) {
            const int64_t r20 = ds41cone::rows(ds41cone::cone(kNL, kW, 20), ah, n), r21 = ds41cone::rows(ds41cone::cone(kNL, kW, 21), ah, n);
            CHECK(r20 >= r21);
            if (r21 > 0 && r21 < n && ds41cone::cone(kNL, kW, 21) - ah > 160) CHECK_EQ(r20, std::min(n, r21 + kW));
        }
}

/* tp8 loop P30t-psk: a cut segment's launch stays in its uncut launch's int8 band (the tiled band above 64 rows is row-invariant,
 * r4d_emu test_ds41tw) and takes the twin exactly when the uncut one does, at every rows floor twin_cut_safe allows; controls: a
 * cut floor inside the narrow band, and a rows floor above lever PSK's 160, each break it */
TEST(cone_cut_keeps_the_int8_twins_band_and_choice) {
    CHECK(ds41cone::twin_cut_safe(1));
    CHECK(ds41cone::twin_cut_safe(160));
    CHECK(!ds41cone::twin_cut_safe(161));
    CHECK(!ds41cone::twin_cut_safe(0));
    CHECK_EQ(ds41cone::twin_band(64), 0);
    CHECK_EQ(ds41cone::twin_band(65), 1);
    long long cases = 0, cut = 0;
    std::vector<int32_t> ahs = { 0, 1, 2, 63, 64, 65, 159, 160, 161, ds41cone::kNoHint };
    for (int32_t ah = 0; ah <= 6000; ah += 101) ahs.push_back(ah);
    for (int32_t ah = 2300; ah <= 2600; ah += 3) ahs.push_back(ah);   /* C_20 / C_21 edges */
    for (int64_t n = 1; n <= 4160; ++n)
        for (int32_t ah : ahs)
            for (int l = 0; l < kNL; ++l) {   /* layers 0..20 too: lever PSK-CR's replays cut there */
                const int64_t r = ds41cone::rows(ds41cone::cone(kNL, kW, l), ah, n);
                ++cases;
                if (r == 0 || r == n) continue;
                ++cut;
                CHECK(r >= ds41cone::kBase && r < n);
                CHECK_EQ(ds41cone::twin_band(r), ds41cone::twin_band(n));
                for (int64_t tr : { 1, 2, 16, 64, 65, 100, 160 }) CHECK_EQ(r >= tr, n >= tr);
            }
    CHECK(cut > 100000);   /* the sweep cuts */
    CHECK(cases > 1000000);
    /* control 1: a cut floor of 48 (inside the narrow band) moves some n > 64 into it */
    int moved = 0;
    for (int64_t n = 65; n <= 4160 && !moved; ++n)
        for (int32_t ah : ahs) {
            if (ah == ds41cone::kNoHint) continue;
            const int64_t C = ds41cone::cone(kNL, kW, 39);
            if ((int64_t)ah >= C) continue;
            const int64_t r = std::min(n, std::max(C - (int64_t)ah, (int64_t)48));
            moved += ds41cone::twin_band(r) != ds41cone::twin_band(n);
        }
    CHECK(moved > 0);
    /* control 2: a rows floor of 161 lets a 160-row cut keep GGUF while its uncut segment takes the twin */
    int flipped = 0;
    for (int64_t n = 161; n <= 4160 && !flipped; ++n)
        for (int32_t ah : ahs) {
            const int64_t r = ds41cone::rows(ds41cone::cone(kNL, kW, 39), ah, n);
            flipped += r > 0 && (r >= 161) != (n >= 161);
        }
    CHECK(flipped > 0);
}

/* tp8 loop P30t-psk bit 128: at every SP threshold twin_sub_safe allows, every T at or above it cuts four quarters of more than
 * 64 rows (the tiled band), each taking the twin as the whole segment does (269 = 4 x 67 + 1 -> 68 / 68 / 68 / 65); control:
 * below 269 some T leaves its last quarter in the narrow band (265 -> 67 / 67 / 67 / 64) */
TEST(cone_sp_quarters_keep_the_int8_twins_band) {
    CHECK_EQ(ds41cone::kTwinSubMinT, (int64_t)269);
    CHECK_EQ(ds41cone::sp_quarter_min(265), (int64_t)64);
    CHECK_EQ(ds41cone::sp_quarter_min(269), (int64_t)65);
    CHECK(ds41cone::twin_sub_safe(1024, 1));
    CHECK(ds41cone::twin_sub_safe(269, 65));
    CHECK(!ds41cone::twin_sub_safe(268, 1));
    CHECK(!ds41cone::twin_sub_safe(1024, 66));
    for (int64_t thr : { 269, 300, 512, 1024, 2048 })
        for (int64_t T = thr; T <= 16384; ++T) {
            const int64_t q = (T + 3) / 4;
            int64_t least = INT64_MAX;
            for (int r = 0; r < 4; ++r) {
                const int64_t r0 = std::min<int64_t>(r * q, T), n = std::max<int64_t>(0, std::min(q, T - r0));
                least = std::min(least, n);
            }
            CHECK_EQ(least, ds41cone::sp_quarter_min(T));
            CHECK_EQ(ds41cone::twin_band(least), 1);
            for (int64_t tr : { 1, 16, 65 }) CHECK_EQ(least >= tr, T >= tr);
        }
    int narrow = 0;   /* control: below the least safe threshold some T leaves a quarter in the narrow band */
    for (int64_t T = 260; T < ds41cone::kTwinSubMinT; ++T) narrow += ds41cone::twin_band(ds41cone::sp_quarter_min(T)) == 0;
    CHECK(narrow > 0);
}

TEST(cone_plan_end_starts_at_the_split_layer) {
    const int32_t rw[1] = { 4096 };
    struct C { int32_t ah; int from21, from20; };
    for (const C c : { C{ 0, kNL, kNL }, C{ 2463, 22, 22 }, C{ 2464, 21, 21 }, C{ 2500, 21, 21 },
                       C{ 2591, 21, 21 }, C{ 2592, 21, 20 }, C{ 9000, 21, 20 } }) {
        const int32_t ah[1] = { c.ah };
        const int e21 = ds41cone::plan_end(kNL, kW, kFirst, 1, ah, rw), e20 = ds41cone::plan_end(kNL, kW, kL20, 1, ah, rw);
        CHECK_EQ(e21, c.from21);
        CHECK_EQ(e20, c.from20);
    }
    /* two sequences: the pass ends where neither runs a row */
    const int32_t ah2[2] = { 9000, 2500 }, rw2[2] = { 4096, 2048 };
    CHECK_EQ(ds41cone::plan_end(kNL, kW, kL20, 2, ah2, rw2), 21);
    const int32_t ah3[2] = { 9000, 9000 };
    CHECK_EQ(ds41cone::plan_end(kNL, kW, kL20, 2, ah3, rw2), 20);
    /* an unplanned sequence (no hint resolved to "every row") runs every layer */
    const int32_t ah4[1] = { ds41cone::kNoHint };
    CHECK_EQ(ds41cone::plan_end(kNL, kW, kL20, 1, ah4, rw), kNL);
}

/* lever PSK-CR: a replay entry is cut from layer 0 -- its first chunk (the target one chunk past its end) runs layers
 * 0..8 only (C_8 = 4128 > 4096 >= C_9), its last every layer; beside a planned entry cut from 21 the pass runs at least
 * through 20, and an entry cut from 0 with no hint resolved runs every layer */
TEST(cone_plan_end_from_a_replay) {
    const int32_t rw[2] = { 4096, 4096 };
    const int32_t from0[2] = { 0, 0 }, mixed[2] = { 0, kFirst };
    struct C { int32_t ah; int want; };
    for (const C c : { C{ 4096, 9 }, C{ 0, kNL }, C{ 1000, 33 }, C{ 5152, 0 }, C{ 5100, 1 } }) {
        const int32_t ah[1] = { c.ah };
        CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 1, ah, rw, from0), c.want);
    }
    const int32_t ah2[2] = { 4096, 9000 };
    CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 2, ah2, rw, mixed), kFirst);
    const int32_t ah3[2] = { 4096, 2500 };
    CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 2, ah3, rw, mixed), 21);
    const int32_t ah4[2] = { 4096, 1000 };
    CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 2, ah4, rw, mixed), 33);
    /* the same as plan_end where every entry starts at one layer */
    for (int32_t a = 0; a < 6000; a += 97) {
        const int32_t ah[2] = { a, a / 2 }, f21[2] = { kFirst, kFirst }, f20[2] = { kL20, kL20 };
        CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 2, ah, rw, f21), ds41cone::plan_end(kNL, kW, kFirst, 2, ah, rw));
        CHECK_EQ(ds41cone::plan_end_from(kNL, kW, 2, ah, rw, f20), ds41cone::plan_end(kNL, kW, kL20, 2, ah, rw));
    }
}

TEST(cone_rule_holds_with_the_split_layer) {
    struct P { int64_t N, first, rest; };
    int checked = 0;
    for (const P p : { P{ 136216, 2048, 4096 }, P{ 64000, 2048, 4096 }, P{ 16000, 2048, 4096 }, P{ 9000, 2048, 2048 },
                       P{ 4096 * 5 + 50, 4096, 4096 }, P{ 2048 * 3 + 130, 2048, 2048 }, P{ 2600, 2600, 2600 },
                       P{ 300, 300, 300 }, P{ 5000, 2048, 1000 } }) {
        const auto c = chunked(p.N, p.first, p.rest);
        for (const auto& tg : { targets_all(c), targets_k(c, p.N, 4), targets_k(c, p.N, 8), targets_k(c, p.N, 1000) })
            for (bool l20 : { false, true }) {
                const std::string r = cone_model(p.N, c, tg, l20);
                if (!r.empty()) fprintf(stderr, "N %lld chunks %lld/%lld targets %zu l20 %d: %s\n", (long long)p.N,
                                        (long long)p.first, (long long)p.rest, tg.size(), (int)l20, r.c_str());
                CHECK(r.empty());
                ++checked;
            }
    }
    /* random chunkings (pieces of 16 .. 4096 rows, as mixed steps cut them), targets every K-th grid end or every end */
    std::mt19937 rng(20261112);
    for (int it = 0; it < 24; ++it) {
        const int64_t N = 3000 + (int64_t)(rng() % 30000);
        std::vector<std::pair<int64_t, int64_t>> c;
        for (int64_t s = 0; s < N;) {
            const int64_t e = std::min(N, s + 16 + (int64_t)(rng() % 4081));
            c.push_back({ s, e });
            s = e;
        }
        const auto tg = it % 2 ? targets_all(c) : std::vector<int64_t>{ N };
        for (bool l20 : { false, true }) {
            const std::string r = cone_model(N, c, tg, l20);
            if (!r.empty()) fprintf(stderr, "random %d N %lld l20 %d: %s\n", it, (long long)N, (int)l20, r.c_str());
            CHECK(r.empty());
            ++checked;
        }
    }
    CHECK(checked > 100);
}

TEST(cone_rule_control_layer_20_without_its_slack_fails) {
    /* layer 20 cut to layer 21's cone (no window of slack): layer 21's first rows read layer-20 outputs whose window at 20
     * was not stored -- the model must say so, or it proves nothing */
    const auto c = chunked(16000, 2048, 4096);
    CHECK(cone_model(16000, c, targets_all(c), true).empty());
    CHECK(!cone_model(16000, c, targets_all(c), true, ds41cone::cone(kNL, kW, 21)).empty());
}

namespace {
/* positions for entries of the given lengths, each at its own base (far apart: told apart) */
std::vector<int32_t> pos_of(const std::vector<int64_t>& len, std::vector<int64_t>* starts = nullptr) {
    std::vector<int32_t> p;
    int32_t base = 1000;
    for (int64_t n : len) {
        if (starts) starts->push_back((int64_t)p.size());
        for (int64_t j = 0; j < n; ++j) p.push_back(base + (int32_t)j);
        base += (int32_t)n + 100000;
    }
    return p;
}
std::string runs_ok(const std::vector<int64_t>& len, int64_t keep, int64_t mr, const std::vector<std::pair<int64_t, int64_t>>& ru,
                    int64_t kept) {
    std::vector<int64_t> st;
    const auto p = pos_of(len, &st);
    const int64_t T = (int64_t)p.size();
    std::vector<uint8_t> cov((size_t)T, 0);
    int64_t tot = 0, last = -1;
    for (const auto& u : ru) {
        if (u.first < 0 || u.second <= 0 || u.first + u.second > T) return "run out of range";
        if (u.first <= last) return "runs overlap or unsorted";
        if (u.second < mr) return "run shorter than min";
        for (int64_t r = u.first; r < u.first + u.second; ++r) cov[(size_t)r] = 1;
        tot += u.second;
        last = u.first + u.second - 1;
    }
    if (tot != kept) return "kept count";
    if (tot >= T) return "nothing skipped";
    for (size_t i = 0; i < len.size(); ++i)
        for (int64_t r = st[i] + std::max<int64_t>(0, len[i] - keep); r < st[i] + len[i]; ++r)
            if (!cov[(size_t)r]) return "entry " + std::to_string(i) + " row " + std::to_string(r) + " not run";
    return "";
}
}  // namespace

TEST(pfctx_runs_keep_each_entrys_last_window_in_runs_of_160) {
    std::vector<std::pair<int64_t, int64_t>> ru;
    int64_t kept = 0;
    {   /* one 4096-row chunk: its last 129 rows, widened back to 160 */
        const auto p = pos_of({ 4096 });
        CHECK(ds41cone::pfctx_runs(p.data(), 4096, 1, 129, 160, &ru, &kept));
        REQUIRE_EQ(ru.size(), (size_t)1);
        CHECK_EQ(ru[0].first, (int64_t)3936);
        CHECK_EQ(ru[0].second, (int64_t)160);
        CHECK_EQ(kept, (int64_t)160);
    }
    {   /* decode rows ahead of a chunk and a short prefill after it: the decode run widened forward to 160 */
        const std::vector<int64_t> len = { 6, 6, 2048, 30 };
        const auto p = pos_of(len);
        CHECK(ds41cone::pfctx_runs(p.data(), (int64_t)p.size(), 4, 129, 160, &ru, &kept));
        CHECK_EQ(runs_ok(len, 129, 160, ru, kept), std::string());
        REQUIRE_EQ(ru.size(), (size_t)2);
        CHECK_EQ(ru[0].first, (int64_t)0);
        CHECK_EQ(ru[0].second, (int64_t)160);
        CHECK_EQ(ru[1].first + ru[1].second, (int64_t)2090);
    }
    {   /* every entry within the window: the pass as it is */
        const auto p = pos_of({ 6, 129, 100, 5 });
        CHECK(!ds41cone::pfctx_runs(p.data(), (int64_t)p.size(), 4, 129, 160, &ru, &kept));
        CHECK_EQ(kept, (int64_t)p.size());
    }
    {   /* two entries whose positions continue each other cannot be told apart: no plan */
        std::vector<int32_t> p;
        for (int32_t j = 0; j < 4000; ++j) p.push_back(j);   /* entry 0: 0..1999, entry 1: 2000..3999 */
        CHECK(!ds41cone::pfctx_runs(p.data(), 4000, 2, 129, 160, &ru, &kept));
        CHECK(!ds41cone::pfctx_runs(nullptr, 4000, 1, 129, 160, &ru, &kept));
    }
    {   /* a short pass, or a long entry whose cut would leave less than a run */
        const auto p = pos_of({ 150 });
        CHECK(!ds41cone::pfctx_runs(p.data(), 150, 1, 129, 160, &ru, &kept));
        const auto q = pos_of({ 200 });
        CHECK(ds41cone::pfctx_runs(q.data(), 200, 1, 129, 160, &ru, &kept));
        CHECK_EQ(kept, (int64_t)160);
    }
    /* random steps: decode entries (1 .. 6 rows) then prefill pieces (1 .. 4160 rows) */
    std::mt19937 rng(1112);
    int cut = 0;
    for (int it = 0; it < 4000; ++it) {
        std::vector<int64_t> len;
        const int nd = (int)(rng() % 9), np = 1 + (int)(rng() % 3);
        for (int i = 0; i < nd; ++i) len.push_back(1 + (int64_t)(rng() % 6));
        for (int i = 0; i < np; ++i) len.push_back(1 + (int64_t)(rng() % (it % 3 ? 4160 : 300)));
        const auto p = pos_of(len);
        const bool c = ds41cone::pfctx_runs(p.data(), (int64_t)p.size(), (int64_t)len.size(), 129, 160, &ru, &kept);
        if (c) {
            ++cut;
            const std::string r = runs_ok(len, 129, 160, ru, kept);
            if (!r.empty()) fprintf(stderr, "random %d: %s\n", it, r.c_str());
            CHECK(r.empty());
        } else {
            /* no plan: nothing could be skipped (every entry within the window) or a run would cover the pass */
            CHECK_EQ(kept, (int64_t)p.size());
        }
    }
    CHECK(cut > 1000);
}
RAD_TEST_MAIN()

/* ================================================================== lever G: the tail grid (ds41-tailgrid) */
/* fn4 sched_tail_grid F under tail-only anchors (ds41_psk 4 + ds41_psk_cr 1, the line's pin): a prompt's targets are its
 * end and its FINE tail f = the deepest multiple of F at or below N - 128 (where that lies past the grid point under the
 * end; Scheduler::tail_checkpoint), the last cold chunk is cut at f, the snapshot is taken at that chunk end, and the
 * next turn starts at f from the snapshot's CONTENT (CrSnap: nothing assumed whole), runs to the end of the cold piece
 * that holds f (plan_chunk's off-grid start) and on on the grid, cut again at its own fine tail. Beside other work
 * option D cuts a piece at multiples of 2048 inside it (>= 128 rows a side). Checked by the row model for every turn of
 * fixed and random conversations, every F, PSK-L20 on / off: every target's window state whole, every row's layer-20
 * input right, the end's output and taps right, the snapshot whole. Controls that must fail: the fine snapshot taken at
 * a chunk end that is NOT a target (the cone of the prompt's end does not reach its window), and a turn resumed at the
 * fine point with nothing restored. */
namespace {
int64_t tg_tail(int64_t N, int64_t F) {
    const int64_t g = gfloor(N - 1), f = N > 128 ? (N - 128) / F * F : 0;
    return f > g && f > kGO ? f : (g > kGO ? g : -1);
}
/* the scheduler's chunks of [a, N) under the lever: the cold pieces from a (a fine tail starts inside one), the tail's
 * cut, and -- `mixed` -- option D's cuts at multiples of 2048 inside a piece, >= 128 rows a side */
std::vector<std::pair<int64_t, int64_t>> tg_chunks(int64_t a, int64_t N, int64_t tail, bool mixed) {
    std::vector<std::pair<int64_t, int64_t>> c = grid_chunks(a, N);
    if (tail > a) c = split_at(c, tail);
    if (!mixed) return c;
    std::vector<std::pair<int64_t, int64_t>> o;
    for (const auto& p : c) {
        int64_t s = p.first;
        for (int64_t e = (s / 2048 + 1) * 2048; e < p.second; e += 2048)
            if (e - s >= 128 && p.second - e >= 128) { o.push_back({ s, e }); s = e; }
        o.push_back({ s, p.second });
    }
    return o;
}
struct TgConv { std::string err; int turns = 0; int64_t old_rows = 0, grid_rows = 0; };
/* `lens`: the prompts of a conversation (each extends the previous). `no_target`: a control -- the fine tail is cut and
 * snapshotted but is not a target. `no_restore`: a control -- a turn starts at the fine tail with nothing restored. */
TgConv tg_conv(const std::vector<int64_t>& lens, int64_t F, bool l20, bool mixed, bool no_target = false,
               bool no_restore = false) {
    TgConv out;
    std::vector<CrSnap> snaps;   /* the conversation's snapshots, by position */
    int64_t prev_n = 0;
    for (size_t k = 0; k < lens.size(); ++k) {
        const int64_t N = lens[k];
        const CrSnap* rs = nullptr;
        if (k > 0)
            for (const CrSnap& s : snaps)
                if (s.pos < prev_n && (s.pos == gfloor(s.pos) || N - s.pos >= 128) && (!rs || s.pos > rs->pos))
                    rs = &s;   /* the deepest under the match that admit_one takes (off the grid: >= 128 rows left) */
        CrRun R;
        R.N = N;
        R.l20 = l20;
        const int64_t rs_pos = rs ? rs->pos : -1;   /* (rs points into `snaps`, which grows below) */
        R.from = R.at = rs ? rs->pos : 0;
        if (rs && !no_restore) R.rsnap = rs;
        const int64_t tail = tg_tail(N, F);
        R.rest = tg_chunks(R.from, N, tail, mixed);
        R.tg = { N };
        if (tail > R.from && !no_target) R.tg.insert(R.tg.begin(), tail);
        std::vector<CrSnap> got;
        if (tail > R.from) R.snap_at = { tail };
        R.snaps = &got;
        const std::string why = cr_model(R);
        if (!why.empty()) { out.err = "turn " + std::to_string(k) + " (N " + std::to_string(N) + "): " + why; return out; }
        for (const auto& c : R.rest)
            if (c.second - c.first < 128 && !(c.first == gfloor(c.first) && c.second == N)) {
                out.err = "turn " + std::to_string(k) + ": a piece of " + std::to_string(c.second - c.first) + " rows";
                return out;
            }
        if (rs_pos >= 0) { out.old_rows += prev_n - rs_pos; out.grid_rows += prev_n - gfloor(prev_n - 1); }
        for (CrSnap& s : got) {
            if (!s.whole()) { out.err = "turn " + std::to_string(k) + ": the snapshot at " + std::to_string(s.pos) + " is not whole"; return out; }
            snaps.push_back(std::move(s));
        }
        prev_n = N;
        ++out.turns;
    }
    return out;
}
}  // namespace

TEST(tail_grid_conversations_resume_whole_at_the_fine_tail) {
    const std::vector<int64_t> fixed = { 52000, 52600, 57000, 57300, 61500, 61700, 66000 };
    for (int64_t F : { 128, 256, 512, 1024, 2048 })
        for (int l20 = 0; l20 < 2; ++l20)
            for (int mixed = 0; mixed < 2; ++mixed) {
                const TgConv c = tg_conv(fixed, F, l20 != 0, mixed != 0);
                CHECK_EQ(c.err, std::string(""));
                CHECK_EQ(c.turns, 7);
                CHECK(c.old_rows >= 6 * 128 && c.old_rows < 6 * (128 + F));
            }
    std::mt19937 rng(20261113u);
    int64_t old_rows = 0, grid_rows = 0;
    int turns = 0;
    for (int conv = 0; conv < 40; ++conv) {
        std::vector<int64_t> lens = { 2200 + (int64_t)(rng() % 60000u) };
        for (int k = 0; k < 6; ++k) lens.push_back(lens.back() + 70 + (int64_t)(rng() % 5500u));
        const int64_t F = (int64_t[]){ 128, 256, 512, 1024, 2048 }[conv % 5];
        const TgConv c = tg_conv(lens, F, (conv / 4) % 2 != 0, (conv / 8) % 2 != 0);
        if (!c.err.empty()) std::fprintf(stderr, "conv %d F %lld: %s\n", conv, (long long)F, c.err.c_str());
        CHECK_EQ(c.err, std::string(""));
        old_rows += c.old_rows;
        grid_rows += c.grid_rows;
        turns += c.turns;
    }
    CHECK_EQ(turns, 40 * 7);
    CHECK(old_rows * 2 < grid_rows);   /* the rows a turn re-prefills below its previous prompt's end: under half the grid's */
}

TEST(tail_grid_controls_fail) {
    const std::vector<int64_t> fixed = { 52000, 52600, 57000, 57300 };
    /* the fine tail cut and snapshotted but not a target: the cone of the prompt's end does not reach its window */
    int failed = 0;
    for (int64_t F : { 256, 512, 1024 })
        failed += !tg_conv(fixed, F, true, false, /*no_target=*/true).err.empty();
    CHECK_EQ(failed, 3);
    /* a turn started at the fine tail with nothing restored: its first rows read windows nobody wrote */
    CHECK(!tg_conv(fixed, 512, true, false, false, /*no_restore=*/true).err.empty());
    CHECK(!tg_conv(fixed, 512, false, true, false, /*no_restore=*/true).err.empty());
}

/* ------------------------------------------------------------------ tp8 loop P42: RADIANCE_DS41_PF_LAYERS's grouping and lines */
namespace {
ds41pfl::Rec pfl_rec(int64_t pos0, int64_t rows, float pre, int l0, int l1, float ms) {
    ds41pfl::Rec r;
    r.pos0 = pos0;
    r.rows = rows;
    r.pre_ms = pre;
    for (int l = l0; l <= l1; ++l) r.lms.push_back({ l, ms });
    return r;
}
bool has_quiet(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }
bool has(const std::string& s, const char* t) {
    if (s.find(t) != std::string::npos) return true;
    std::fprintf(stderr, "  missing '%s' in: %s\n", t, s.c_str());
    return false;
}
}  // namespace

TEST(pf_layers_reads_a_leaders_cold_prompt_body_and_last_two_chunks) {
    ds41pfl::Acc a(8192, 128);
    /* four 2,048-row chunks; the leader's heads (layers 0-9, 12 ms a layer, 1 ms before layer 0) and tails (32-39, 0.25 ms a
     * layer) in a lane order: h0 h1 t0 h2 t1 h3 t2 t3 */
    const int64_t P[4] = { 0, 2048, 4096, 6144 };
    auto head = [&](int i) { return pfl_rec(P[i], 2048, 1.0f, 0, 9, 12.0f); };
    auto tail = [&](int i) { return pfl_rec(P[i], 2048, 0.0f, 32, 39, i == 3 ? 5.0f : 0.25f); };
    std::vector<std::string> out;
    for (const ds41pfl::Rec& r : { head(0), head(1), tail(0), head(2), tail(1), head(3), tail(2), tail(3) }) {
        out = a.add(r);
        CHECK(out.empty());   /* the same prompt: chunk 0's tail is no new prompt */
    }
    CHECK(a.open());
    out = a.add(head(0));     /* the next prompt's first head closes this one */
    CHECK_EQ(out.size(), (size_t)2);
    if (out.size() == 2) {
        CHECK(has(out[0], "prompt of 8192 rows, 4 chunks, 8 records; body 2 chunks / 4096 rows"));
        CHECK(has(out[0], ", 0 5.86, "));       /* 12 ms a 2,048-row head = 5.86 ms a 1k rows */
        CHECK(has(out[0], ", 32 0.12, "));      /* 0.25 ms a 2,048-row tail */
        CHECK(has(out[0], "pre 0.24, "));       /* 2 x 1 ms over 4 records of 2,048 rows */
        CHECK(has(out[1], "the last two chunks 2048@4096 / 2048@6144"));
        CHECK(has(out[1], ", 9 12.00 / 12.00, "));
        CHECK(has(out[1], ", 39 0.25 / 5.00; sums"));
    }
    CHECK_EQ(ds41pfl::lname(ds41pfl::kRx + 10), std::string("rx10"));   /* a receive's own bucket */
    CHECK_EQ(ds41pfl::lname(ds41pfl::kPre), std::string("pre"));
    CHECK(a.open());          /* the new prompt's head is in */
    out = a.flush();          /* one chunk under 8,192 rows: the summary only (every 128) */
    CHECK(out.empty());
    CHECK(!a.open());
}

TEST(pf_layers_groups_follower_segments_and_short_prompts) {
    ds41pfl::Acc a(8192, 2);
    /* a follower pass in two layer segments ([10, 21), [21, 32)) is one chunk, not two prompts */
    CHECK(a.add(pfl_rec(0, 1100, 0.0f, 10, 20, 6.0f)).empty());
    CHECK(a.add(pfl_rec(0, 1100, 0.0f, 21, 31, 3.0f)).empty());
    /* the next newcomer starts a new prompt; the first short prompt goes into the summary, no line yet */
    CHECK(a.add(pfl_rec(0, 1100, 0.0f, 10, 20, 6.0f)).empty());
    CHECK(a.add(pfl_rec(0, 1100, 0.0f, 21, 31, 3.0f)).empty());
    const std::vector<std::string> out = a.flush();   /* the second short prompt: the summary line (every 2) */
    CHECK_EQ(out.size(), (size_t)1);
    if (out.size() == 1) {
        CHECK(has(out[0], "2 prompts under 8192 rows (2200 rows): ms a 1k rows by layer: "));
        CHECK(has(out[0], ", 10 5.45, "));      /* 6 ms a 1,100-row segment */
        CHECK(has(out[0], ", 31 2.73; layers sum"));
    }
    /* a two-chunk prompt: no last-two line, both chunks are the body */
    ds41pfl::Acc b(4096, 128);
    CHECK(b.add(pfl_rec(0, 4096, 0.0f, 10, 31, 20.0f)).empty());
    CHECK(b.add(pfl_rec(4096, 1000, 0.0f, 10, 31, 9.0f)).empty());
    const std::vector<std::string> o2 = b.flush();
    CHECK_EQ(o2.size(), (size_t)1);
    if (o2.size() == 1) CHECK(has(o2[0], "prompt of 5096 rows, 2 chunks, 2 records; body 2 chunks / 5096 rows"));
}

/* tp8 loop P42 step 2 (RADIANCE_DS41_PF_OPS): records with op-group marks fold into the per-layer lines exactly as the same records
 * without them (a group's time goes to the layer's ops bucket: rx<l> where the layer received, else l), and two more lines name
 * the groups -- the body in ms a 1k rows by layer and group, the last two chunks in ms (a / b), each with a by-group total */
TEST(pf_ops_fold_into_the_layer_lines_and_name_the_groups) {
    using namespace ds41pfl;
    /* a follower pass of layers 10-11 of `rows` rows: layer 10 receives (X1: `w` ms), then its ops in groups n 1, q 2, i 3, f 4 ms
     * (x rows / 1,000 for a body chunk: ms a 1k rows stay whole numbers); layer 11 has no receive: in 0.5, n 1, q 2, a 3, f 4 */
    auto pass = [](int64_t pos0, int64_t rows, float w, bool ops) {
        Rec r;
        r.pos0 = pos0;
        r.rows = rows;
        const float k = (float)rows / 1000.0f;
        r.lms.push_back({ 10, w });
        r.lms.push_back({ kRx + 10, 0.25f * k });   /* the ops before the first group */
        const std::pair<int, float> g10[] = { { 1, 1.0f }, { 2, 2.0f }, { 4, 3.0f }, { 7, 4.0f } };
        const std::pair<int, float> g11[] = { { 1, 1.0f }, { 2, 2.0f }, { 5, 3.0f }, { 7, 4.0f } };
        if (ops) {
            for (const auto& g : g10) r.lms.push_back({ sub_id(10, g.first), g.second * k });
        } else {
            r.lms.back().second += 10.0f * k;
        }
        r.lms.push_back({ 11, 0.5f * k });
        if (ops) {
            for (const auto& g : g11) r.lms.push_back({ sub_id(11, g.first), g.second * k });
            r.lrows = { { 10, rows }, { 11, rows / 2 } };   /* layer 11 cut to half its rows */
        } else {
            r.lms.back().second += 10.0f * k;
        }
        return r;
    };
    CHECK_EQ(sub_l(sub_id(31, 8)), 31);
    CHECK_EQ(sub_g(sub_id(31, 8)), 8);
    CHECK(is_sub(sub_id(0, 0)) && !is_sub(kRx + 39) && !is_sub(kPre));
    CHECK_EQ(std::string(gname(4)), std::string("i"));
    for (bool ops : { false, true }) {
        Acc a(4096, 128);
        const int64_t P[4] = { 0, 2000, 4000, 6000 };
        for (int i = 0; i < 4; ++i) CHECK(a.add(pass(P[i], 2000, i == 0 ? 50.0f : 8.0f, ops)).empty());
        const std::vector<std::string> out = a.flush();
        CHECK_EQ(out.size(), (size_t)(ops ? 4 : 2));
        if (out.size() < 2) continue;
        /* the per-layer lines: the same with and without group marks */
        CHECK(has(out[0], "body 2 chunks / 4000 rows: ms a 1k rows by layer: "));
        CHECK(has(out[0], ", 10 14.50, 11 10.50, rx10 10.25; layers sum 35.25"));   /* (50 + 8) / 4; 0.5 + 10; 0.25 + 10 */
        CHECK(has(out[1], ", 10 8.00 / 8.00, 11 21.00 / 21.00, rx10 20.50 / 20.50; sums"));
        if (!ops || out.size() < 4) continue;
        CHECK(has(out[2], "ops (RADIANCE_DS41_PF_OPS): body 2 chunks / 4000 rows, ms a 1k rows by layer"));
        CHECK(has(out[2], "10 [rx 14.50 in 0.25 n 1.00 q 2.00 i 3.00 f 4.00], 11 [in 0.50 n 1.00 q 2.00 a 3.00 f 4.00]"));
        CHECK(has(out[2], "; by group: rx 14.50, in 0.75, n 2.00, q 4.00, i 3.00, a 3.00, f 8.00"));
        CHECK(has(out[3], "the last two chunks 2000@4000 / 2000@6000, ms by layer (a / b): "));
        CHECK(has(out[3], "10 [rows 2000/2000 rx 8.00/8.00 in 0.50/0.50 n 2.00/2.00 q 4.00/4.00 i 6.00/6.00 f 8.00/8.00]"));
        CHECK(has(out[3], "11 [rows 1000/1000 in 1.00/1.00 n 2.00/2.00"));   /* the rows the layer ran after the cut */
        CHECK(!has_quiet(out[2], "[rows"));   /* the body line names no layer rows (every layer ran the chunk's) */
        CHECK(has(out[3], "; by group: rx 8.00/8.00, in 1.50/1.50, n 4.00/4.00, q 8.00/8.00, i 6.00/6.00, a 6.00/6.00, f 16.00/16.00"));
    }
    /* short prompts' records with group marks: the summary (folded) and, beside it, an ops summary every `every` prompts */
    Acc s(8192, 2);
    CHECK(s.add(pass(0, 1000, 1.0f, true)).empty());
    CHECK(s.flush().empty());   /* the first short prompt: no line yet (every 2) */
    CHECK(s.add(pass(0, 1000, 3.0f, true)).empty());
    const std::vector<std::string> o2 = s.flush();
    CHECK_EQ(o2.size(), (size_t)2);
    if (o2.size() == 2) {
        CHECK(has(o2[0], "2 prompts under 8192 rows (2000 rows): ms a 1k rows by layer: "));
        CHECK(has(o2[0], ", 10 2.00, 11 10.50, rx10 10.25; layers sum"));
        CHECK(has(o2[1], "2 prompts under 8192 rows, ops (RADIANCE_DS41_PF_OPS): ms a 1k rows by layer: "));
        CHECK(has(o2[1], "10 [rx 2.00 in 0.25 n 1.00 q 2.00 i 3.00 f 4.00], 11 [in 0.50 n 1.00 q 2.00 a 3.00 f 4.00]; by group: rx 2.00,"));
    }
    /* without group marks: no ops summary */
    Acc u(8192, 1);
    CHECK(u.add(pass(0, 1100, 1.0f, false)).empty());
    CHECK_EQ(u.flush().size(), (size_t)1);
}

/* tp8 loop P53 (RADIANCE_DS41_PF_OPS=2): the finer marks p / m / h / g split a / r / f where they start; a record with them folds
 * into the per-layer lines exactly as the same record with only P42's nine groups (and as one without any mark), the ops lines
 * name them after o with each split group's time divided as the marks say, and the by-group total adds to the same layer sum */
TEST(pf_ops2_finer_groups_split_a_r_f_and_fold_the_same) {
    using namespace ds41pfl;
    CHECK_EQ(std::string(gname(kGP)), std::string("p"));
    CHECK_EQ(std::string(gname(kGM)), std::string("m"));
    CHECK_EQ(std::string(gname(kGH)), std::string("h"));
    CHECK_EQ(std::string(gname(kGG)), std::string("g"));
    CHECK_EQ(std::string(gname(kGroups3)), std::string("?"));   /* tp8 loop D167: the table now ends at 17 groups */
    CHECK_EQ(sub_g(sub_id(39, kGG)), kGG);
    CHECK_EQ(sub_l(sub_id(39, kGG)), 39);
    CHECK(sub_id(38, kGG) < sub_id(39, 0));   /* a layer's 32 slots hold the 17 groups (16 with 13 before D167) */
    /* a leader head pass of layer 3 (no receive) of `rows` rows: in 0.5, n 1, q 2, then a 6 / r 4 / f 12 / o 1 ms a 1k rows,
     * where level 2 splits a = 2 + p 4, r = 1.5 + m 1 + h 1.5, f = 9 + g 3 (the same marks' times summed) */
    auto pass = [](int64_t pos0, int64_t rows, int level) {
        Rec r;
        r.pos0 = pos0;
        r.rows = rows;
        const float k = (float)rows / 1000.0f;
        r.lms.push_back({ 3, 0.5f * k });
        if (level == 0) {
            r.lms.back().second += 26.0f * k;
            return r;
        }
        std::vector<std::pair<int, float>> g = { { 1, 1.0f }, { 2, 2.0f } };
        if (level == 1) {
            g.insert(g.end(), { { 5, 6.0f }, { 6, 4.0f }, { 7, 12.0f }, { 8, 1.0f } });
        } else {
            g.insert(g.end(), { { 5, 2.0f }, { kGP, 4.0f }, { 6, 1.5f }, { kGM, 1.0f }, { kGH, 1.5f }, { 7, 9.0f }, { kGG, 3.0f },
                                { 8, 1.0f } });
        }
        for (const auto& q : g) r.lms.push_back({ sub_id(3, q.first), q.second * k });
        return r;
    };
    std::vector<std::string> lines[3];
    for (int level = 0; level < 3; ++level) {
        Acc a(4096, 128);
        const int64_t P[4] = { 0, 2000, 4000, 6000 };
        for (int i = 0; i < 4; ++i) CHECK(a.add(pass(P[i], 2000, level)).empty());
        lines[level] = a.flush();
        CHECK_EQ(lines[level].size(), (size_t)(level ? 4 : 2));
    }
    if (lines[0].size() == 2 && lines[1].size() == 4 && lines[2].size() == 4) {
        for (int level = 1; level < 3; ++level) {   /* the per-layer lines: one text at every level */
            CHECK_EQ(lines[level][0], lines[0][0]);
            CHECK_EQ(lines[level][1], lines[0][1]);
        }
        CHECK(has(lines[0][0], "body 2 chunks / 4000 rows: ms a 1k rows by layer: pre 0.00, 3 26.50; layers sum 26.50"));
        CHECK(has(lines[1][2], "3 [in 0.50 n 1.00 q 2.00 a 6.00 r 4.00 f 12.00 o 1.00]; by group: in 0.50, n 1.00, q 2.00, a 6.00, "
                               "r 4.00, f 12.00, o 1.00"));
        CHECK(has(lines[2][2], "3 [in 0.50 n 1.00 q 2.00 a 2.00 r 1.50 f 9.00 o 1.00 p 4.00 m 1.00 h 1.50 g 3.00]; by group: in 0.50, "
                               "n 1.00, q 2.00, a 2.00, r 1.50, f 9.00, o 1.00, p 4.00, m 1.00, h 1.50, g 3.00"));
        CHECK(has(lines[2][3], "3 [in 1.00/1.00 n 2.00/2.00 q 4.00/4.00 a 4.00/4.00 r 3.00/3.00 f 18.00/18.00 o 2.00/2.00 p 8.00/8.00 "
                               "m 2.00/2.00 h 3.00/3.00 g 6.00/6.00]"));
        /* level 1's lines carry none of the finer names */
        CHECK(!has_quiet(lines[1][2], " p ") && !has_quiet(lines[1][2], " g ") && !has_quiet(lines[1][3], " m "));
    }
    /* control: a mark with a group past the table names "?" (a wrong group id would show, not vanish) */
    CHECK_EQ(std::string(gname(17)), std::string("?"));
}

/* tp8 loop D167 (RADIANCE_DS41_PF_OPS=3, DECODE round 132): the MoE pass's stage marks u / v / w / x split f where they start
 * (MoeFP8::PfMark 1 .. 4); a record with them folds into the per-layer lines exactly as the same record at levels 0 / 1 / 2, the
 * ops lines name them after g with f's time divided as the marks say, a layer's 32 slots keep layer 39's x below layer 40's
 * first group, and a short prompt's summary carries them too */
TEST(pf_ops3_moe_stages_split_f_and_fold_the_same) {
    using namespace ds41pfl;
    CHECK_EQ(std::string(gname(kGU)), std::string("u"));
    CHECK_EQ(std::string(gname(kGV)), std::string("v"));
    CHECK_EQ(std::string(gname(kGW)), std::string("w"));
    CHECK_EQ(std::string(gname(kGX)), std::string("x"));
    CHECK_EQ(sub_g(sub_id(39, kGX)), kGX);
    CHECK_EQ(sub_l(sub_id(39, kGX)), 39);
    CHECK(sub_id(39, kGX) < sub_id(40, 0));
    CHECK(sub_id(63, kGX) < kSub + 64 * kSubStride && !is_sub(kRx + 63));
    /* layer 3 (no receive) as in pf_ops2's case; level 3 splits its f = 9 into f 1 (router chain) + u 4 + v 0.5 + w 3 + x 0.5 */
    auto pass = [](int64_t pos0, int64_t rows, int level) {
        Rec r;
        r.pos0 = pos0;
        r.rows = rows;
        const float k = (float)rows / 1000.0f;
        r.lms.push_back({ 3, 0.5f * k });
        if (level == 0) {
            r.lms.back().second += 26.0f * k;
            return r;
        }
        std::vector<std::pair<int, float>> g = { { 1, 1.0f }, { 2, 2.0f }, { 5, 2.0f }, { kGP, 4.0f }, { 6, 1.5f }, { kGM, 1.0f },
                                                 { kGH, 1.5f } };
        if (level == 2) {
            g.insert(g.end(), { { 7, 9.0f } });
        } else {
            g.insert(g.end(), { { 7, 1.0f }, { kGU, 4.0f }, { kGV, 0.5f }, { kGW, 3.0f }, { kGX, 0.5f } });
        }
        g.insert(g.end(), { { kGG, 3.0f }, { 8, 1.0f } });
        for (const auto& q : g) r.lms.push_back({ sub_id(3, q.first), q.second * k });
        return r;
    };
    std::vector<std::string> lines[4];
    for (int level : { 0, 2, 3 }) {
        Acc a(4096, 128);
        const int64_t P[4] = { 0, 2000, 4000, 6000 };
        for (int i = 0; i < 4; ++i) CHECK(a.add(pass(P[i], 2000, level)).empty());
        lines[level] = a.flush();
        CHECK_EQ(lines[level].size(), (size_t)(level ? 4 : 2));
    }
    if (lines[0].size() == 2 && lines[2].size() == 4 && lines[3].size() == 4) {
        CHECK_EQ(lines[3][0], lines[0][0]);   /* the per-layer lines: one text at every level */
        CHECK_EQ(lines[3][1], lines[0][1]);
        CHECK_EQ(lines[3][0], lines[2][0]);
        CHECK(has(lines[3][2], "3 [in 0.50 n 1.00 q 2.00 a 2.00 r 1.50 f 1.00 o 1.00 p 4.00 m 1.00 h 1.50 g 3.00 u 4.00 v 0.50 w 3.00 "
                               "x 0.50]; by group: in 0.50, n 1.00, q 2.00, a 2.00, r 1.50, f 1.00, o 1.00, p 4.00, m 1.00, h 1.50, "
                               "g 3.00, u 4.00, v 0.50, w 3.00, x 0.50"));
        CHECK(has(lines[3][3], "3 [in 1.00/1.00 n 2.00/2.00 q 4.00/4.00 a 4.00/4.00 r 3.00/3.00 f 2.00/2.00 o 2.00/2.00 p 8.00/8.00 "
                               "m 2.00/2.00 h 3.00/3.00 g 6.00/6.00 u 8.00/8.00 v 1.00/1.00 w 6.00/6.00 x 1.00/1.00]"));
        /* level 2's lines carry none of the stage names */
        CHECK(!has_quiet(lines[2][2], " u ") && !has_quiet(lines[2][2], " w ") && !has_quiet(lines[2][3], " x "));
    }
    /* a short prompt's summary (every 2 prompts here, as RADIANCE_DS41_PF_EVERY=2 sets it) names the stages too */
    Acc sm(8192, 2);
    CHECK(sm.add(pass(0, 1100, 3)).empty());
    CHECK(sm.flush().empty());
    CHECK(sm.add(pass(0, 1100, 3)).empty());
    const std::vector<std::string> sl = sm.flush();
    CHECK_EQ(sl.size(), (size_t)2);
    if (sl.size() == 2) {
        CHECK(has(sl[0], "2 prompts under 8192 rows (2200 rows): ms a 1k rows by layer: pre 0.00, 3 26.50; layers sum 26.50"));
        CHECK(has(sl[1], "3 [in 0.50 n 1.00 q 2.00 a 2.00 r 1.50 f 1.00 o 1.00 p 4.00 m 1.00 h 1.50 g 3.00 u 4.00 v 0.50 w 3.00 x 0.50]"));
    }
    /* the host issue times (set by PF_OPS=3 only): one more line a prompt / summary, the per-layer and ops lines unchanged; a
     * record without them (host_ms < 0, levels <= 2) adds nothing (the sizes above) */
    auto timed = [&](int64_t pos0, int64_t rows, float host, float moe) {
        Rec r = pass(pos0, rows, 3);
        r.host_ms = host;
        r.host_moe_ms = moe;
        return r;
    };
    Acc th(4096, 128);
    const int64_t Q[4] = { 0, 2000, 4000, 6000 };
    for (int i = 0; i < 4; ++i) CHECK(th.add(timed(Q[i], 2000, 10.0f, 4.0f)).empty());
    const std::vector<std::string> tl = th.flush();
    CHECK_EQ(tl.size(), (size_t)5);
    if (tl.size() == 5 && lines[3].size() == 4) {
        for (int i = 0; i < 4; ++i) CHECK_EQ(tl[i], lines[3][i]);
        /* 4 records x 2000 rows: issue 40 ms = 5.00 a 1k rows, MoE 16 ms = 2.00, card (0.5 + 26) x 2 x 4 = 212 ms = 26.50 */
        CHECK(has(tl[4], "prompt of 8000 rows, host (RADIANCE_DS41_PF_OPS=3): 4 records, the calls' issue 5.00 ms a 1k rows (the MoE "
                         "sections 2.00), their card time 26.50 ms a 1k rows (40.0 / 212.0 ms in all)"));
    }
    Acc ts(8192, 2);
    CHECK(ts.add(timed(0, 1000, 30.0f, 20.0f)).empty());
    CHECK(ts.flush().empty());
    CHECK(ts.add(timed(0, 1000, 10.0f, 4.0f)).empty());
    const std::vector<std::string> tsl = ts.flush();
    CHECK_EQ(tsl.size(), (size_t)3);
    if (tsl.size() == 3)
        CHECK(has(tsl[2], "2 prompts under 8192 rows, host (RADIANCE_DS41_PF_OPS=3): 2 records, the calls' issue 20.00 ms a 1k rows "
                          "(the MoE sections 12.00), their card time 26.50 ms a 1k rows (40.0 / 53.0 ms in all)"));
}
