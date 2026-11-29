/* engine_lanes.cpp -- tp8 S5: the leader of a two-node pipeline with lanes (core/sched/lanes.h).
 *
 * One lane (tp8 S4, Engine::step_loop) runs a step's three stage passes in turn -- the leader's head
 * (the embedding, stage_send X1), the follower's layers, the leader's tail (stage_recv X2, its layers,
 * the head, the sampler) -- and only then builds the next step, so each machine waits on the other.
 * With N lanes each lane is a scheduler with one step in flight, and the leader issues the lanes'
 * passes in one queue order on its stream:
 *
 *   leader   | head A1 | tail B0 ......| head B1 | tail A1 ......| head A2 | tail B1 ......|
 *   follower |    | mid A1 ......| mid B1 ......| mid A2 ......| mid B2 ......|
 *
 * Every tail waits on the card for its lane's X2 (stage_recv), every follower pass for its X1, so
 * a pass issued before its input lands costs no host round trip. The loop:
 *
 *   1. plan every lane with no step in flight (its scheduler's step()), in turn from the lane after
 *      the last one planned, ship its build to the follower and issue its head pass;
 *   2. issue the tail of the oldest lane step in flight (heads go out first, so the follower always
 *      has the next lane's X1), its drafter's passes behind it, wait for its tokens, commit, finish
 *      its drafter; that lane is then free and step 1 plans it again.
 *
 * Serialised on purpose, with the reason:
 *   - one tail is outstanding at a time: the sampler's staging, the readback, the drafter's slots,
 *     the step-end event and StepOut are the step loop's single copies, so a second tail would need
 *     its own (the leader's host gap between two tails stays on its stream: section "what needs
 *     cards" of S5-LANES.md prices it);
 *   - no step is issued ahead (issue_ahead): its rows would be advanced on the leader's cards, which
 *     the follower does not have (positions, slots, acceptance; S6 can carry them in X1);
 *   - a switch change (fn4) lands at a head release, as at a step release on one machine; a lane step
 *     already in flight then runs its tail under the new setting (its head and the follower's pass ran
 *     under the old): exact levers only change speed; one that changes arithmetic is changed with
 *     the pipeline idle;
 *   - the prefix cache's host tier stays off (tp8 S6); a prefix hit's restores go before its head (on the
 *     follower before its pass, from the step frame: pp_ck_list), its saves behind its tail (on the follower
 *     behind its pass). A chunk with a checkpoint or a restore is never lent in pieces (lanes.cpp), and the
 *     sequence's next chunk is planned only after its commit, so no other lane's part writes the state a
 *     save copies between the head and the save; a snapshot is the prefix cache's only from its step's
 *     commit (commit_checkpoint), so a restore from it is planned behind the save on both nodes;
 *   - the KV-copy check (RADIANCE_PP_KV_CHECK) compares the copies with no lane step in flight: when one is
 *     due, the loop stops planning until every tail is in, then sends it (two lanes' copies would otherwise
 *     differ by the step whose head ran and whose tail has not); with RADIANCE_PP_KV_CHECK_DEFER=1 (tp8 loop P37) a
 *     check due while prompt rows are in flight or waiting waits for a round without them (at most N more trunk
 *     steps), so it does not drain a cold prompt's pipeline -- it still goes out with no lane step in flight;
 *   - the depth-0 context skip (draft_ctxskip) keeps the trunk's rows of consecutive steps in one
 *     ring on the card; lanes interleave their steps, so the skip is refused (fn4 and at start).
 * Every lane's step numbers come from one counter (lanes.h): a step number names one build on both
 * nodes. The tail's and the drafter's state belong to one lane at a time: cur_sched_ is that lane
 * from its tail release to its drafter's finish.
 */
#include "engine_priv.h"

#include "net/node_link.h"
#include "runtime/fn4_switch.h"
#include "util/stallwatch.h"
#include "device/device.h"   /* tp8 loop P7: card-local events (rad_event_create_local) */
#include "pp_nodeidle.h"     /* tp8 dev D8 */
#include "sched/geometry.h"  /* tp8 loop P23: prefill_shared_tok */
#include "sched/tcopy.h"     /* tp8 loop D46 */
#include "sched/draft_conf.h" /* tp8 loop D80: the confidence gate's policy */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <thread>

namespace rad {

bool pp_x1_ids();   /* engine_node.cpp: the plugin declared X1's token-ids part (tp8 dev D10 round 2) */
int pp_band_k();    /* engine_node.cpp: the band the plugin declared (tp8 loop P28) */
int pp_tail_band_k();   /* engine_node.cpp: the tail band the plugin declared (tp8 loop D39) */
int pp_rband_l();       /* engine_node.cpp: the reverse band layer the plugin declared (tp8 loop P41) */
int pp_tail_copy();     /* engine_node.cpp: the plugin's tail band copy form, 0 none (D46, core/sched/tcopy.h) */
std::vector<int32_t> pp_segments();   /* engine_node.cpp: the boundaries the plugin declared on this node (tp8 dev M4 / M9) */

/* tp8 loop P7 (RADIANCE_PP_PF_TIMELINE=1; FINDINGS F6 22:37): where a lone cold prompt's time goes on the leader. The
 * leader's chunk rhythm on the cards fits rows x 0.078-0.081 ms + a fixed 13-23 ms a chunk (lq18 / lq19), and a prefill
 * pass is unrecorded, so RADIANCE_AQL_STAMP does not see it. Here card-local events go onto rank 0's stream around every
 * part of a lone prefill's lane steps (A before a head's release, B after its ranks issued it, C before a tail's
 * release, D after its drafter): an event completes when the stream reaches it, so the time from one record to the next
 * is that part's card time (B - A, D - C: a tail waits on the card for its X2) or, from a part's end to the next part's
 * start, what the card did meanwhile (idle while the host had not issued the next part, or work outside the brackets).
 * The host's own time a chunk (plan, head release = prepare + restores + ship, the ranks' head issue, the tail's issue,
 * collect + commit + drafter finish) beside it; one line a prompt once its first token is in. Events are taken from a
 * pool (at most kCap) and read in stream order with rad_event_query, so nothing waits on them. */
struct PfTimeline {
    enum Kind : uint8_t { kA, kB, kC, kD };
    static constexpr size_t kCap = 2048;
    struct Rec { RadEvent ev; uint8_t kind; uint64_t seq; int ci; };
    struct Chunk { int64_t rows = 0, ctx = 0; float gap_a = -1, head = -1, gap_c = -1, tail = -1, issue = -1;   /* issue: tp8 loop P31 */
                   /* tp8 loop R78: a second event at the head's start kept to the tail's start (another lane's parts may run between,
                    * so A -> C is not a pair of neighbouring records), with the host times of both releases */
                   RadEvent ak = nullptr; uint64_t ha_ns = 0, hc_ns = 0; float a2c = -1; };
    struct Prompt {
        std::vector<Chunk> ch;
        double plan = 0, rel = 0, issue = 0, tissue = 0, fin = 0;
        int64_t nh = 0, nt = 0;
    };
    RadStream s = nullptr;
    std::vector<RadEvent> pool;
    size_t made = 0;
    std::deque<Rec> recs;
    Rec last{ nullptr, 0, 0, -1 };
    std::map<uint64_t, Prompt> by_seq;
    std::map<int, std::pair<uint64_t, int>> by_step;   /* step -> (seq, chunk) between its head and its tail */
    double plan_ms = 0;                                /* the loop's last plan, for the head that follows it */
    int64_t dropped = 0, unread = 0;

    ~PfTimeline() {
        for (auto& kv : by_seq) release(kv.second);   /* tp8 loop R78: the kept head starts back to the pool */
        for (RadEvent e : pool) rad_event_destroy(e);
        for (const Rec& r : recs) rad_event_destroy(r.ev);
        if (last.ev) rad_event_destroy(last.ev);
    }
    RadEvent take() {
        if (!pool.empty()) { RadEvent e = pool.back(); pool.pop_back(); return e; }
        if (made >= kCap) return nullptr;
        RadEvent e = nullptr;
        if (rad_event_create_local(&e) < 0) return nullptr;
        ++made;
        return e;
    }
    /* tp8 loop R78: the chunk's head start, kept (recorded right behind its A) */
    void keep_a(Chunk& c) {
        RadEvent e = take();
        if (!e) { ++dropped; return; }
        if (rad_event_record(e, s) < 0) { pool.push_back(e); ++dropped; return; }
        c.ak = e;
        c.ha_ns = rad_mono_ns();
    }
    void release(Prompt& P) {
        for (Chunk& c : P.ch)
            if (c.ak) { pool.push_back(c.ak); c.ak = nullptr; }
    }
    void mark(Kind k, uint64_t seq, int ci) {
        RadEvent e = take();
        if (!e) { ++dropped; return; }
        if (rad_event_record(e, s) < 0) { pool.push_back(e); ++dropped; return; }
        recs.push_back({ e, (uint8_t)k, seq, ci });
    }
    /* The records whose events completed, in stream order: each one's time since its predecessor. */
    void drain() {
        while (!recs.empty() && rad_event_query(recs.front().ev) == 1) {
            const Rec r = recs.front();
            recs.pop_front();
            if (r.kind == kC) {   /* tp8 loop R78: the chunk's head start -> this tail start, on the card */
                auto it = by_seq.find(r.seq);
                if (it != by_seq.end() && r.ci >= 0 && (size_t)r.ci < it->second.ch.size()) {
                    Chunk& c = it->second.ch[(size_t)r.ci];
                    if (c.ak) {
                        float ms = 0.0f;
                        if (rad_event_elapsed_ms(c.ak, r.ev, &ms) < 0) ++unread;
                        else c.a2c = ms;
                        pool.push_back(c.ak);
                        c.ak = nullptr;
                    }
                }
            }
            if (last.ev && last.seq == r.seq) {
                float ms = 0.0f;
                auto it = by_seq.find(r.seq);
                if (rad_event_elapsed_ms(last.ev, r.ev, &ms) < 0) ++unread;
                else if (it != by_seq.end() && r.ci >= 0 && (size_t)r.ci < it->second.ch.size()) {
                    Chunk& c = it->second.ch[(size_t)r.ci];
                    (r.kind == kA ? c.gap_a : r.kind == kB ? c.head : r.kind == kC ? c.gap_c : c.tail) = ms;
                }
            }
            if (last.ev) pool.push_back(last.ev);
            last = r;
        }
    }
};

/* tp8 loop P7: a timeline chunk's collect is in; at its prompt's first token, the prompt's line (every record up to its
 * last tail has completed: the collect waited for that step's end). */
static void pf_finish(PfTimeline* tl, const RadBatch* b, uint64_t t0, bool tok) {
    auto it = tl->by_step.find(b->step);
    if (it == tl->by_step.end()) { tl->drain(); return; }
    const uint64_t seq = it->second.first;
    tl->by_step.erase(it);
    auto pit = tl->by_seq.find(seq);
    if (pit != tl->by_seq.end()) pit->second.fin += (double)(rad_mono_ns() - t0) / 1e6;
    tl->drain();
    if (!tok || pit == tl->by_seq.end()) return;
    const PfTimeline::Prompt& P = pit->second;
    const size_t n = P.ch.size();
    int64_t rows = 0;
    double head = 0, tail = 0, ga = 0, gc = 0, gmax = -1;
    int nga = 0, ngc = 0, nhead = 0, ntail = 0;
    size_t gmax_at = 0;
    bool gmax_head = true;
    double imax = -1;   /* tp8 loop P31: the longest head issue and where */
    size_t imax_at = 0;
    for (size_t k = 0; k < n; ++k) {
        const PfTimeline::Chunk& c = P.ch[k];
        rows += c.rows;
        if (c.issue > imax) { imax = c.issue; imax_at = k; }
        if (c.head >= 0) { head += c.head; ++nhead; }
        if (c.tail >= 0 && k + 1 < n) { tail += c.tail; ++ntail; }
        if (c.gap_a >= 0) {
            ga += c.gap_a; ++nga;
            if (c.gap_a > gmax) { gmax = c.gap_a; gmax_at = k; gmax_head = true; }
        }
        if (c.gap_c >= 0) {
            gc += c.gap_c; ++ngc;
            if (c.gap_c > gmax) { gmax = c.gap_c; gmax_at = k; gmax_head = false; }
        }
    }
    const double nh = std::max<int64_t>(P.nh, 1), nt = std::max<int64_t>(P.nt, 1);
    const float last = n ? P.ch[n - 1].tail : -1.0f;
    RAD_INFO("prefill timeline (RADIANCE_PP_PF_TIMELINE=1, tp8 loop P7): request %llu, %zu chunks, %lld rows; the leader's "
             "rank-0 card: heads %.1f ms (%d; %.2f ms a 1k rows), tails %.1f ms (%d before the last; a tail waits on the card "
             "for its X2), the last tail %.1f ms (its X2 = the follower's last chunk + its cone part, then layers t.. + head + "
             "sampler + drafter), idle or other work between parts %.1f ms (before heads %.1f in %d, before tails %.1f in %d; "
             "the longest %.1f before chunk %zu's %s); host a chunk: plan %.2f + head release %.2f (prepare, restores, ship) + "
             "head issue %.2f (the ranks' issue; the first chunk's %.2f, the longest %.2f at chunk %zu) ms, tail issue %.2f, collect + "
             "commit + drafter finish %.2f ms; events dropped %lld, unread %lld", (unsigned long long)seq, n, (long long)rows, head,
             nhead, rows > 0 ? head * 1000.0 / (double)rows : 0.0, tail, ntail, (double)last, ga + gc, ga, nga, gc, ngc,
             gmax < 0 ? 0.0 : gmax, gmax_at, gmax_head ? "head" : "tail", P.plan / nh, P.rel / nh, P.issue / nh,
             n ? (double)P.ch[0].issue : -1.0, imax, imax_at, P.tissue / nt, P.fin / nt, (long long)tl->dropped,
             (long long)tl->unread);
    /* every chunk, 16 a line: index rows@context: idle before | head ms, idle before | tail ms */
    for (size_t k0 = 0; k0 < n; k0 += 16) {
        std::string t;
        for (size_t k = k0; k < n && k < k0 + 16; ++k) {
            const PfTimeline::Chunk& c = P.ch[k];
            t += fmt("%s%zu:%lld@%lld %.1f|%.1f %.1f|%.1f", k > k0 ? "  " : "", k, (long long)c.rows, (long long)c.ctx,
                     (double)c.gap_a, (double)c.head, (double)c.gap_c, (double)c.tail);
        }
        RAD_INFO("prefill timeline request %llu chunks %zu-%zu (rows@context: idle before | head ms, idle before | tail ms; "
                 "-1 = not read): %s", (unsigned long long)seq, k0, std::min(n, k0 + 16) - 1, t.c_str());
    }
    /* tp8 loop R78: per chunk, the host's head release -> tail release (X) beside the card's head start -> tail start (Y): X - Y = the
     * head's queue on the leader's card less the tail's (the tail's own queue is a few ms: its release -> the first token = the tail
     * + the commit), and Y - head = head end -> tail start (X1, the follower's queue and passes, X2) */
    for (size_t k0 = 0; k0 < n; k0 += 16) {
        std::string t;
        int read = 0;
        for (size_t k = k0; k < n && k < k0 + 16; ++k) {
            const PfTimeline::Chunk& c = P.ch[k];
            const double x = c.hc_ns > c.ha_ns && c.ha_ns ? (double)(c.hc_ns - c.ha_ns) / 1e6 : -1.0;
            if (c.a2c >= 0 && x >= 0) ++read;
            t += fmt("%s%zu: %.1f|%.1f|%.1f", k > k0 ? "  " : "", k, x, (double)c.a2c,
                     c.a2c >= 0 && c.head >= 0 ? (double)(c.a2c - c.head) : -1.0);
        }
        RAD_INFO("prefill timeline request %llu head -> tail (RADIANCE_PP_PF_TIMELINE=1, tp8 loop R78) chunks %zu-%zu (host head release -> "
                 "tail release | card head start -> tail start | head end -> tail start ms; -1 = not read; %d read): %s",
                 (unsigned long long)seq, k0, std::min(n, k0 + 16) - 1, read, t.c_str());
    }
    tl->release(pit->second);
    tl->by_seq.erase(pit);
}

void Engine::lane_select(int l) {
    cur_sched_ = &sched_of(l);
    issue_sched_.store(cur_sched_, std::memory_order_release);
}

void Engine::pp_stamp(const char* what, int lane, int step, uint64_t t0, uint64_t t1) {
    if (!pp_stamps_) return;
    std::fprintf(pp_stamps_, "%s %d %d %llu %llu\n", what, lane, step, (unsigned long long)t0, (unsigned long long)t1);
    if ((++pp_stamp_n_ & 255) == 0) std::fflush(pp_stamps_);
}

int Engine::lanes_init(const std::vector<BatchBuilder::RankIO>& rio) {
    lane_sched_.clear();
    std::vector<Scheduler*> all{ &sched_ };
    for (int l = 1; l < n_lanes_; ++l) {
        auto s = std::make_unique<Scheduler>(sched_, l, n_lanes_, &lanes_);
        RAD_TRY(s->init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
        s->set_eog(sched_.eog_ids());
        all.push_back(s.get());
        lane_sched_.push_back(std::move(s));
    }
    lanes_.init(all);
    /* tp8 M56: at W(h > 0, t) the leader's head part runs layers [0, h) and writes their state (lanes.h) */
    lanes_.set_head_state(cfg_.pp_cut_h > 0);
    /* tp8 loop P70 (lever SNH): the start value of fn4 pp_snap_head, named once (the start line that proves the lever is live) */
    if (n_lanes_ > 1 && std::getenv("RADIANCE_PP_SNAP_HEAD") && fn4::pp_snap_head() > 0) {
        if (cfg_.pp_cut_h > 0)
            RAD_INFO("lanes: RADIANCE_PP_SNAP_HEAD=1 (tp8 loop P70, lever SNH; fn4 pp_snap_head) -- a follow-up turn's snapshot at its chunk's "
                     "end is saved by node part (head-layer rows [0, %d) behind the head, the rest behind the tail), so the chunk after it is "
                     "lent before the commit", cfg_.pp_cut_h);
        else
            RAD_WARN("lanes: RADIANCE_PP_SNAP_HEAD=1 (tp8 loop P70) at h = 0: the head writes no state, no snapshot holds its sequence; "
                     "nothing to save by part");
    }
    /* tp8 loop P92 (the IDEAS track's lever DER on the pair, COORD 14:43): RADIANCE_PC_RETAIN (read where the prefix cache is made,
     * PrefixCache::retain_order_) picks the full snapshot store's victim on the LEADER; the follower's store writes the slot ids the
     * leader hands it, so the order is the leader's alone -- named once at start so a card row can tell the arm from its log */
    if (n_lanes_ > 1)
        if (const char* rv = std::getenv("RADIANCE_PC_RETAIN"); rv && *rv) {
            const int v = std::atoi(rv);
            if (v >= 1 && v <= 2)
                RAD_INFO("lanes: prefix cache (tp8 loop P92, IDEAS lever DER): RADIANCE_PC_RETAIN=%d -- a full snapshot store gives up %s; "
                         "the leader's cache picks the victim, the follower's store follows its slot ids", v,
                         v == 1 ? "the snapshots of the session whose newest use is oldest first, the shallowest first and its tip last"
                                : "the least recently used snapshot that is not its session's tip first, a tip only when every one left is");
        }
    /* tp8 loop P94 (lever SRB's seat valve): named once at start */
    if (n_lanes_ > 1)
        if (const char* sv = std::getenv("RADIANCE_SCHED_SRB_SEAT"); sv && sv[0] == '1' && !sv[1])
            RAD_INFO("lanes: lever SRB's seat valve (RADIANCE_SCHED_SRB_SEAT=1, tp8 loop P94): a waiting prompt the room gate's early count "
                     "cannot seat now is not the rule's choice (the plan chooses again without it), and it or one admission refused for "
                     "room is set aside until a sequence of its lane frees its KV or 5 s pass; acts under fn4 sched_bi_srpt > 0 only");
    /* tp8 loop P82 (RADIANCE_PC_MISS / lever PCK): the start values, named once */
    if (n_lanes_ > 1 && (std::getenv("RADIANCE_PC_MISS") || std::getenv("RADIANCE_PC_KEEP")))
        RAD_INFO("lanes: prefix cache (tp8 loop P82): miss accounting %s (RADIANCE_PC_MISS), fn4 pc_keep %d at start (RADIANCE_PC_KEEP; "
                 "lever PCK: P + 4 x R, P the retention a full store runs, R the publish trim's free reserve)",
                 pc_iface_ && !pc_iface_->pmr_summary().empty() ? "on" : "off", fn4::pc_keep());
    /* tp8 S5 review: draft_ctxskip=1 refused by name under lanes (fn4), not accepted and left off: a run kit
     * that reads its switches back drops it instead of stopping on a value that differs */
    /* tp8 dev D4: under RADIANCE_PP_CTXSKIP_LANES=1 the ring is one region a lane (ctxskip_setup), so the skip is taken */
    if (!(ctxs_.ready && ctxs_.lanes > 1)) fn4::ctxskip_refuse_lanes();
    /* Every lane's batch is its own set of recordings (Ctx::pass_key reads its slab's pointers). P3 round 2: a chain stage runs one
     * pass a range of its own each lane step (the looped layout's gpu03 stages two), each its own recording, so it keeps the cap
     * a lane for every range: the two-node node's recordings a lane, not half of them */
    int tape_parts = 1;
    if (cfg_.pp_chain() && pp_follower()) {
        tape_parts = 0;
        for (size_t j = 1; j + 1 < cfg_.pp_hops.size(); ++j) tape_parts += cfg_.pp_hops[j].node == cfg_.pp_rank;
        tape_parts = std::max(1, tape_parts);
    }
    for (auto& rk : ranks_) rk->ctx.set_tape_lanes(n_lanes_ * tape_parts);
    /* lane l holds cards [l * S / N, (l + 1) * S / N) (Scheduler::init) */
    const int64_t per = (cfg_.max_seqs + n_lanes_ - 1) / n_lanes_, least = cfg_.max_seqs / n_lanes_;
    RAD_INFO("two-node pipeline: %d lanes, each a scheduler with its own step slab on every card and at most %lld "
             "sequences (cards %lld-%lld a lane); the newcomer's chunks over the lanes %s (whole chunks of the "
             "one-process grid: the chunks an idle engine plans, one a lane in turn; RADIANCE_PP_SPLIT=0 off)%s", n_lanes_,
             (long long)per, (long long)least, (long long)per, lanes_.split_on() ? "on" : "off",
             cfg_.pp_cut_h > 0 ? "; a chunk that takes a snapshot is followed by its next chunk only after its commit "
                                 "(the head part writes layers [0, h)'s state)" : "");
    if (!lanes_.lend_busy())
        RAD_INFO("two-node pipeline: a newcomer's chunk is lent only to a lane with no request of its own "
                 "(RADIANCE_PP_LEND_BUSY=0): a decoding lane never carries another lane's chunk");
    if (lanes_.bg_lane() >= 0)
        RAD_INFO("two-node pipeline: lane(s) %d-%d are background prefill lanes (RADIANCE_PP_BG_LANE=%d, tp8 dev M8): they hold no "
                 "sequence (the other %d lane(s) split the %lld cards), and a newcomer planned whole beside decode rows is lent whole to "
                 "one, its first token there, so the home lane's step carries its decode rows alone; cold prompts' chunks keep to lanes "
                 "0-%d%s", lanes_.bg_lane(), n_lanes_ - 1, lanes_.bg_n(), n_lanes_ - lanes_.bg_n(), (long long)cfg_.max_seqs,
                 lanes_.bg_lane() - 1,
                 lanes_.lend_split() || lanes_.lend_mixed() ? " (before RADIANCE_PP_LEND_MIXED, which takes what it leaves)" : "");
    if (const int64_t bgr = LaneSet::bg_rows_env(); bgr > 0) {   /* tp8 loop D47 */
        if (lanes_.bg_lane() >= 0 && lanes_.bg_rows(cfg_.max_seqs) < cfg_.max_seqs)
            RAD_INFO("two-node pipeline: RADIANCE_PP_BG_ROWS=%lld (tp8 loop D47) -- the BG lanes' step slabs carve their block tables "
                     "for %lld rows, not --max-num-seqs %lld, and a BG lane takes a lent newcomer only while its inbox holds fewer "
                     "than %lld (else the next BG lane, or its home as a MIXED step)", (long long)bgr, (long long)bgr,
                     (long long)cfg_.max_seqs, (long long)bgr);
        else
            RAD_INFO("two-node pipeline: RADIANCE_PP_BG_ROWS=%lld is not taken (tp8 loop D47): %s", (long long)bgr,
                     lanes_.bg_lane() < 0 ? "it needs RADIANCE_PP_BG_LANE" : "not below --max-num-seqs");
    }
    if (const int64_t lm = LaneSet::lane_rows_env(); lm > 0)   /* tp8 loop D47b */
        RAD_INFO("two-node pipeline: RADIANCE_PP_LANE_ROWS=%lld (tp8 loop D47b) -- a decode lane's step slab (lanes 1 ..; lane 0, the MERGE "
                 "target, keeps --max-num-seqs) carves its block tables for its own cards + %lld rows (%lld at --max-num-seqs %lld over %d "
                 "decode lanes), and takes a lent piece only while its inbox holds fewer than %lld", (long long)lm, (long long)lm,
                 (long long)LaneSet::lane_rows(cfg_.max_seqs / std::max(1, n_lanes_ - lanes_.bg_n()), lm, cfg_.max_seqs),
                 (long long)cfg_.max_seqs, n_lanes_ - lanes_.bg_n(), (long long)lm);
    if (const int d = fn4::pp_wait_steal(); d > 0)   /* tp8 loop P65 */
        RAD_INFO("two-node pipeline: RADIANCE_PP_WAIT_STEAL=%d (tp8 loop P65, lever WST) -- a decode lane's plan first takes fresh waiting "
                 "requests (no plan of their lane since their arrival) from the other decode lanes' queues while it has a free card for "
                 "each and the two lanes' live counts stay within %d, and admits them itself (fn4 pp_wait_steal; 0 = only the lane a "
                 "request was routed to admits it)%s%s", d, d & 255,
                 (d & 256) ? "; + 256 (tp8 loop P76, lever WSH): also requests their lane's --prefill-interleave hold alone keeps out "
                             "(every plan of it so far a hold, nothing asked for them) while the taking lane holds none" : "",
                 (d & 512) ? "; + 512 (tp8 loop P80, lever WSL): the bound shrinks at low load -- min(D, (a + b) / 4) with a + b the two "
                             "lanes' live total (one or two sequences never moved, four kept 2 + 2)" : "");
    if (lanes_.bg_lane() >= 0)
        RAD_INFO("two-node pipeline: a lent piece's commit opens its home request's drafter range as the home's own chunk would, so "
                 "a newcomer the BG lane ran whole drafts from its second token on (tp8 loop F22)");
    if (lanes_.bg_lane() >= 0 && lanes_.bg_split())
        RAD_INFO("two-node pipeline: RADIANCE_PP_BG_SPLIT=%d -- %s%s", lanes_.bg_split(), lanes_.bg_n() >= 2
                     ? "a BG newcomer is cut at the 512-grid point nearest its middle (>= 128 rows a side) and its two pieces go to two "
                       "BG lanes in the planning order (tp8 dev M8)"
                     : "not taken: it needs RADIANCE_PP_BG_LANE=2 or more",
                 lanes_.bg_split() == 2 && lanes_.bg_n() >= 2
                     ? ", only where both lanes are idle: an empty inbox and no BG step in flight, else whole (tp8 loop D62)" : "");
    if (lanes_.bg_hold_ms() > 0)
        RAD_INFO("two-node pipeline: RADIANCE_PP_BG_HOLD_MS=%lld -- a newcomer the BG lanes have no room for is left out of its "
                 "home's step (the step goes out with its decode rows alone) and planned again at the home's next step, for a BG "
                 "lane to take whole; after %lld ms of holding it runs at home as today's MIXED step (tp8 dev D11)",
                 (long long)lanes_.bg_hold_ms(), (long long)lanes_.bg_hold_ms());
    if (const char* bp = std::getenv("RADIANCE_PP_BG_PIECES"); bp && *bp)
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_PIECES=%s is ignored: the switch was removed 18.11. (tp8 dev D12, never on cards)", bp);
    /* tp8 loop P23s: the in-process switches pp_bg_room / pp_bg_join_ms start at the env's values (0 without a BG lane) */
    fn4::note_sched(fn4::kPpBgRoom, (int)lanes_.bg_room_value());   /* tp8 loop D146: + 1048576 x K (BGC) */
    fn4::note_sched(fn4::kPpBgJoinMs, (int)lanes_.bg_join_ms());
    /* tp8 loop D62: fn4 pp_bg_split starts at RADIANCE_PP_BG_SPLIT (0 unset; 0 without a BG lane) */
    fn4::note_sched(fn4::kPpBgSplit, lanes_.bg_lane() >= 0 ? lanes_.bg_split() : 0);
    /* tp8 MERGE: fn4 pp_merge starts at RADIANCE_PP_MERGE (0 unset), taken with two decode lanes or more */
    {
        int v = 0;
        if (const char* pm = std::getenv("RADIANCE_PP_MERGE"); pm && *pm) v = std::max(0, std::min(127 + 128 * 63, std::atoi(pm)));
        if (v >= 128 && !(v & 3)) {   /* tp8 loop P81 (lever MLB): a load bound needs bit 1 or 2 -- as fn4's check refuses it */
            RAD_WARN("two-node pipeline: RADIANCE_PP_MERGE=%d: + 128 x N (lever MLB) bounds bit 1 or 2 by the decode load, and neither is "
                     "set -- taken as %d", v, v & 127);
            v &= 127;
        }
        if (lanes_.decode_n() < 2) v = 0;
        pp_merge_.store(v, std::memory_order_relaxed);
        fn4::note_sched(fn4::kPpMerge, v);
        if (v)
            RAD_INFO("two-node pipeline: RADIANCE_PP_MERGE=%d (fn4 pp_merge, tp8 MERGE) -- %s%s", v,
                     (v & 2) ? "the decode lanes run as ONE lane (lane 0) always"
                             : (v & 1) ? "the decode lanes run as ONE lane (lane 0) while a BG lane has a step in flight, split back when none"
                                       : "no merge",
                     (v & 8) ? "; no BG step's leader parts in segments (RADIANCE_PP_LEAD_SEG declared or not)"
                     : (v & 4) ? "; a BG step's leader parts in segments only with the merge on (with RADIANCE_PP_LEAD_SEG)" : "");
        if (v >= 128)
            RAD_INFO("two-node pipeline: lever MLB (fn4 pp_merge + 128 x N, tp8 loop P81): the merge acts only while the decode lanes' last "
                     "steps decoded <= %d sequences (Scheduler::decoded_seqs over the lanes that are not parked); above it the lanes run "
                     "split, as with pp_merge 0", v >> 7);
        int ms = 0;
        if (const char* m = std::getenv("RADIANCE_PP_MERGE_MS"); m && *m) ms = std::max(0, std::min(60000, std::atoi(m)));
        pp_merge_ms_.store(ms, std::memory_order_relaxed);
        fn4::note_sched(fn4::kPpMergeMs, ms);
        if (v && ((v & 16) || ms))
            RAD_INFO("two-node pipeline: tp8 MERGE -- %s%s", (v & 16) ? "while merged a newcomer the BG lanes have no room for is held for "
                     "them (RADIANCE_PP_MERGE_HOLD_MS, D11's hold)" : "", ms ? fmt("; the lanes stay merged %d ms after the last BG work "
                     "(RADIANCE_PP_MERGE_MS, fn4 pp_merge_ms)", ms).c_str() : "");
    }
    if (lanes_.bg_room() > 0)
        RAD_INFO("two-node pipeline: RADIANCE_PP_BG_ROOM=%lld -- a BG lane's inbox (its next step) takes lent newcomers up to %lld "
                 "rows (the shared budget %lld otherwise), so the newcomers that arrive while a BG step runs go to the next one "
                 "together, each its own BI segment; fn4 ds41_bi 7 (lever PMM) runs their routed MoE as one pass a layer (tp8 loop "
                 "P23)", (long long)lanes_.bg_room(), (long long)std::min<int64_t>(lanes_.bg_room(), cfg_.max_tok),
                 (long long)std::min<int64_t>(cfg_.max_tok, prefill_shared_tok(cfg_)));
    else if (const char* br = std::getenv("RADIANCE_PP_BG_ROOM"); br && *br && lanes_.bg_coal() <= 0)
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_ROOM=%s is not taken: %s (tp8 loop P23)", br,
                 lanes_.bg_lane() < 0 ? "it needs RADIANCE_PP_BG_LANE" : "not 256 .. 65536 rows (+ 1048576 x K, K 1 .. 8: D146)");
    if (lanes_.bg_coal() > 0)   /* tp8 loop D146 */
        RAD_INFO("two-node pipeline: lever BGC (RADIANCE_PP_BG_ROOM + 1048576 x %d, tp8 loop D146) -- while %d or more BG lanes are busy "
                 "(a step in flight or pieces waiting), a lent newcomer tries the busy BG lanes first (the oldest step first) and an idle one "
                 "only when none has room (%lld rows)%s, so newcomers arriving during a BG step ride the next BG pass together; LBG / LBP "
                 "walks keep the idle BG lanes%s%s",
                 lanes_.bg_coal(), lanes_.bg_coal(),
                 (long long)(lanes_.bg_room() > 0 ? std::min<int64_t>(lanes_.bg_room(), cfg_.max_tok)
                                                  : std::min<int64_t>(cfg_.max_tok, prefill_shared_tok(cfg_))),
                 lanes_.bg_join_ms() > 0 ? fmt(" or its step in flight is not predicted to commit within %lld ms", (long long)lanes_.bg_join_ms()).c_str() : "",
                 lanes_.bg_split() ? " -- NOT ACTING: RADIANCE_PP_BG_SPLIT takes two lanes a newcomer" : "",
                 lanes_.bg_hold_c() > 0
                     ? fmt("; lever BGH (+ 16777216 x %d, tp8 loop D146b): a BG lane holding ONE whole newcomer plans nothing for up to %d ms "
                           "while a decode lane runs requests, so the next newcomer joins it%s", lanes_.bg_hold_c(), 100 * lanes_.bg_hold_c(),
                           lanes_.bg_hold_load() > 0
                               ? fmt("; lever BGL (+ 536870912 x %d, tp8 loop D178): only while the decode lanes run at most %d requests",
                                     lanes_.bg_hold_load(), lanes_.bg_hold_max_seqs()).c_str()
                               : "").c_str()
                     : "");
    if (lanes_.bg_join_ms() > 0)
        RAD_INFO("two-node pipeline: RADIANCE_PP_BG_JOIN_MS=%lld -- a newcomer past the shared budget's room joins a busy BG lane's "
                 "inbox only while that lane's step in flight is predicted to commit within %lld ms (its rows x the BG steps' measured "
                 "us a row); else it runs at home as a MIXED step, as without RADIANCE_PP_BG_ROOM (tp8 loop P23b)",
                 (long long)lanes_.bg_join_ms(), (long long)lanes_.bg_join_ms());
    else if (const char* bj = std::getenv("RADIANCE_PP_BG_JOIN_MS"); bj && *bj)
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_JOIN_MS=%s is not taken: %s (tp8 loop P23b)", bj,
                 lanes_.bg_room() <= 0 ? "it needs RADIANCE_PP_BG_ROOM (and RADIANCE_PP_BG_LANE)" : "not 1 .. 60000 ms");
    if (const char* bh = std::getenv("RADIANCE_PP_BG_HOLD_MS"); lanes_.bg_hold_ms() <= 0 && bh && *bh)
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_HOLD_MS=%s is not taken: %s (tp8 dev D11)", bh,
                 lanes_.bg_lane() < 0 ? "it needs RADIANCE_PP_BG_LANE" : "not 1 .. 60000 ms");
    if (lanes_.bg_lane() == 1)
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_LANE leaves ONE decode lane at --pp-lanes %d: decode steps no longer overlap on "
                 "the two nodes (use --pp-lanes %d)", n_lanes_, n_lanes_ + 1);
    if (const char* rf = std::getenv("RADIANCE_PP_READY_FIRST"); lanes_.bg_lane() >= 0 && !(rf && !std::strcmp(rf, "1")))
        RAD_WARN("two-node pipeline: RADIANCE_PP_BG_LANE without RADIANCE_PP_READY_FIRST=1: a decode lane's tail waits behind a BG "
                 "step's in the leader's order (tp8 dev M8)");
    if (lanes_.lend_split())
        RAD_INFO("two-node pipeline: a newcomer planned whole beside decode rows is cut at the 512-grid point nearest its middle and "
                 "its rest lent to one lane with an empty inbox and nothing waiting, its first token there (RADIANCE_PP_LEND_MIXED=2, "
                 "tp8 dev M5b)");
    if (lanes_.lend_mixed())
        RAD_INFO("two-node pipeline: a newcomer that lever BI's option D cuts beside decode rows lends the pieces one process "
                 "cuts next to the lanes that plan next, its first token in the last (RADIANCE_PP_LEND_MIXED=1, tp8 dev M5)%s",
                 fn4::sched_bi_chunk() == 3 ? "" : " -- inactive until fn4 sched_bi_chunk is 3");
    if (!lanes_.span_on())
        RAD_INFO("two-node pipeline: a lone prefill plans one checkpoint interval a chunk, not --prefill-span %d's span "
                 "(RADIANCE_PP_SPAN=0): the lanes run two of its chunks at once", cfg_.prefill_span);
    if (lanes_.span_on() && lanes_.span_short() > 0)
        RAD_INFO("two-node pipeline: a lone prefill of at most %lld rows plans one checkpoint interval a chunk "
                 "(RADIANCE_PP_SPAN_SHORT, tp8 loop P7); a longer one --prefill-span %d's span chunks%s; fn4 pp_prb_x + 32768 (lever SSO, "
                 "tp8 loop P148) makes it act as 0 in process (%s now)",
                 (long long)lanes_.span_short(), cfg_.prefill_span, lanes_.span_tail() > 0 ? " (and RADIANCE_PP_SPAN_TAIL below)" : "",
                 (fn4::pp_prb_x() & 32768) ? "on" : "off");
    if (lanes_.span_on() && lanes_.span_tail() > 0)
        RAD_INFO("two-node pipeline: a lone prefill plans --prefill-span %d's span chunks, and one checkpoint interval a "
                 "chunk in its last %lld rows (RADIANCE_PP_SPAN_TAIL, tp8 loop P7): a shorter drain at the prompt's end",
                 cfg_.prefill_span, (long long)lanes_.span_tail());
    if (lanes_.span_first() > 0)
        RAD_INFO("two-node pipeline: a lone cold prompt planned one checkpoint interval a chunk, of more than two intervals, runs "
                 "its first interval as %lld + the rest rows (RADIANCE_PP_SPAN_FIRST, tp8 loop P34): the follower's first pass "
                 "waits for a %lld-row head%s", (long long)lanes_.span_first(), (long long)lanes_.span_first(),
                 !lanes_.span_on() || lanes_.span_short() > 0 || lanes_.span_tail() > 0
                     ? "" : " -- inactive: RADIANCE_PP_SPAN=0, _SPAN_SHORT or _SPAN_TAIL names those prompts");
    if (lanes_.span_inner())
        RAD_INFO("two-node pipeline: a chunk those cuts reach that carries a snapshot inside (lever TI's tail) is cut too, "
                 "before the snapshot, at checkpoint-interval boundaries (RADIANCE_PP_SPAN_INNER=1, tp8 loop P14)%s",
                 !lanes_.span_on() || lanes_.span_short() > 0 || lanes_.span_tail() > 0
                     ? "" : " -- inactive: RADIANCE_PP_SPAN=0, _SPAN_SHORT or _SPAN_TAIL names those cuts");
    return RAD_OK;
}

/* A lane step's first leader pass: its build shipped to the follower, then the leader's part up to
 * and including stage_send X1, with no sampler (kIssueModel). */
/* tp8 loop P7: the lane step's one prefill entry when it is a lone prefill's chunk (the timeline's steps), else null */
/* tp8 loop D88: RADIANCE_LOG_STEP_HOST's line under lanes (the lane's scheduler note of this step's plan) */
static void lane_host_line(const Scheduler& sc, int lane, const RadBatch* b, double min_ms) {
    if (!sc.host_note_on()) return;
    const Scheduler::HostNote& h = sc.host_note();
    if (h.step_ms < min_ms) return;
    static const char* const site[Scheduler::kEvSites] = { "prewait", "gate", "ensure", "overdue", "grow", "noa" };
    std::string ev;
    for (int k = 0; k < Scheduler::kEvSites; ++k)
        if (h.ev_n[k] > 0) ev += fmt(" %s %lld/%lld/%.2f", site[k], (long long)h.ev_n[k], (long long)h.ev_got[k], h.ev_ms[k]);
    RAD_INFO("lane-step-host lane %d step %d %s: sched %.2f ms: lock %.2f walk %.2f asked %lld restores %lld / %.2f ms; evict "
             "calls/entries/ms:%s | waiting %lld running %lld | agr refused %lld stops %lld on %lld", lane, b ? b->step : -1,
             !b ? "-" : b->phase == RAD_PHASE_PREFILL ? "prefill" : b->phase == RAD_PHASE_DECODE ? "decode" : "MIXED", h.step_ms,
             h.lock_ms, h.walk_ms, (long long)h.asked, (long long)h.restores, h.restore_ms, ev.empty() ? " none" : ev.c_str(),
             (long long)h.waiting, (long long)h.running, (long long)h.agr[0], (long long)h.agr[1], (long long)h.agr[2]);
}

static const StepEntry* pf_entry(const RadBatch* b, const StepPlan& plan) {
    if (!b || b->phase != RAD_PHASE_PREFILL || plan.e.size() != 1 || !plan.e[0].is_prefill) return nullptr;
    return &plan.e[0];
}

/* tp8 loop P28: RADIANCE_PP_BAND_MIN_SEQS=N (default 0: always) -- band passes only while the decode lanes' last steps decoded
 * >= N sequences together: the c32 direction moves newcomer work to the leader, which is the bound node at low load (c16: its
 * drafter), so a load-chosen band leaves those cells W(h, t)'s. Read with RADIANCE_PP_BAND; counts at the run's end. */
static int64_t g_band_min_seqs = 0, g_band_low = 0;
/* tp8 loop P28: a lane step's band k (0: not a band pass) -- a BG lane's step whose prompts are all fresh (no context, no
 * snapshot restore: the leader holds no band layer's prefix) */
int Engine::pp_band_step(int lane, const RadBatch* b) {
    if (!pp_band_on_ || !b || !lanes_.is_bg(lane) || b->n_tok > pp_band_max_rows_) return 0;
    const int k = pp_band_k();
    if (k <= 0) return 0;
    if (g_band_min_seqs > 0) {
        int64_t dec = 0;
        for (int l = 0; l < n_lanes_; ++l)
            if (!lanes_.is_bg(l)) dec += sched_of(l).decoded_seqs();
        if (dec < g_band_min_seqs) { ++g_band_low; return 0; }
    }
    const StepPlan& p = sched_of(lane).plan();
    if (p.e.empty()) return 0;
    for (const StepEntry& e : p.e)
        if (!e.is_prefill || e.ctx_len != 0 || e.ckpt_restore >= 0 || e.n_spec > 0) return 0;
    if (pp_band_off_) {   /* tp8 loop D36: fn4 pp_lead_seg + 256 -- this band step runs W(h, t)'s */
        ++pp_band_off_n_;
        return 0;
    }
    return k;
}

/* tp8 loop D35: a decode step shipped -- the gap since its lane's last decode collect (D10's issue-ahead ships before that
 * collect: those steps find no collect time and are not counted) */
void Engine::dch_note_head(int lane, const RadBatch* b) {
    if (!pp_link_ || lane < 0 || lane >= RAD_PP_MAX_LANES || !dch_collect_ns_[lane]) return;
    if (b->phase != RAD_PHASE_DECODE) {   /* a prompt step between: not a decode chain */
        dch_collect_ns_[lane] = 0;
        if (pph_) pph_->t[lane][0] = 0;   /* tp8 loop D60: nor a chain of its */
        return;
    }
    const uint64_t shipped = rad_mono_ns();
    if (pph_ && pph_->t[lane][0]) pph_->t[lane][7] = shipped;   /* tp8 loop D60: release + ship done */
    if (pph_ && pph_rm_ == pph_->rm && pph_->t[lane][0]) {   /* tp8 loop D78: this head's parts, read at the chain's close */
        pph_->rm[PostPhases::kRNote] = shipped;
        for (int k = 0; k < PostPhases::kRN; ++k) pph_->rl[lane][k] = pph_->rm[k];
        pph_->rl_draft[lane] = pph_->rm_draft;
        pph_->rl_bytes[lane] = pph_->rm_bytes;
        pph_->rl_on[lane] = true;
    }
    const double g = (double)(shipped - dch_collect_ns_[lane]) / 1e6;
    dch_collect_ns_[lane] = 0;
    ++dch_n_;
    dch_ms_ += g;
    dch_max_ms_ = std::max(dch_max_ms_, g);
    ++dch_hist_[std::min<size_t>(511, (size_t)(g * 10.0))];
}
std::string Engine::dch_text() const {
    double p50 = 0;
    int64_t acc = 0;
    for (size_t i = 0; i < 512; ++i) {
        acc += dch_hist_[i];
        if (dch_n_ > 0 && 2 * acc >= dch_n_) { p50 = (double)i / 10.0 + 0.05; break; }
    }
    return fmt("%lld decode steps of the lanes: their collect -> the lane's next decode step shipped p50 %.2f / mean %.2f ms (max %.1f); the "
               "collect's wait for the card mean %.2f ms over %lld collects", (long long)dch_n_, p50, dch_n_ ? dch_ms_ / (double)dch_n_ : 0.0,
               dch_max_ms_, dch_wait_n_ ? dch_wait_ms_ / (double)dch_wait_n_ : 0.0, (long long)dch_wait_n_);
}

/* tp8 loop D60: one chain's phases (ms) into a window's / the run's sums and 0.01-ms histograms */
void Engine::PostPhases::Acc::add(const double* v, bool dend, bool x2w) {
    ++n;
    if (dend) ++n_dend;
    if (x2w) { ++n_x2w; x2w_ms += std::max(0.0, v[kHost] - v[kIssue]); }   /* the card's gap before this lane's next head */
    for (int k = 0; k < kN; ++k) {
        ms[k] += v[k];
        ++hist[k][std::min<size_t>(kBins - 1, (size_t)std::max(0.0, v[k] * 100.0))];
    }
}
double Engine::PostPhases::Acc::p50(int k) const {
    int64_t acc = 0;
    for (int i = 0; i < kBins; ++i) {
        acc += hist[k][i];
        if (n > 0 && 2 * acc >= n) return (double)i / 100.0 + 0.005;
    }
    return 0;
}
/* the chain of `lane` closes once its next decode head has been issued (the ranks back from the barrier): every phase from the
 * marks, which telescope -- the parts' sum is the whole (t[0] -> now) */
void Engine::pph_close(int lane) {
    if (!pph_ || lane < 0 || lane >= RAD_PP_MAX_LANES) return;
    uint64_t* t = pph_->t[lane];
    if (!t[0]) return;
    if (!t[7]) {   /* a head that shipped no decode step (a BG step's segments): no chain */
        t[0] = 0;
        ++pph_->win_drop;
        ++pph_->run_drop;
        return;
    }
    uint64_t now = rad_mono_ns();
    if (pph_issued_ns_[lane]) {   /* tp8 loop D91 (lever SAI): issued when the ranks were back, before the frame's sends */
        now = std::min(now, pph_issued_ns_[lane]);
        pph_issued_ns_[lane] = 0;
    }
    /* a mark the path did not set (a step without a drafter wait, a plan the loop made before the collect) takes the one before */
    for (int k = 1; k < 8; ++k)
        if (t[k] < t[k - 1]) t[k] = t[k - 1];
    auto d = [](uint64_t a, uint64_t b) { return b > a ? (double)(b - a) / 1e6 : 0.0; };
    double v[PostPhases::kN];
    v[PostPhases::kCommit] = d(t[0], t[1]);
    v[PostPhases::kDwait]  = d(t[1], t[2]);
    v[PostPhases::kFinish] = d(t[2], t[3]);
    v[PostPhases::kBook]   = d(t[3], t[4]);
    v[PostPhases::kLoop]   = d(t[4], t[5]);
    v[PostPhases::kPlan]   = d(t[5], t[6]);
    v[PostPhases::kShip]   = d(t[6], t[7]);
    v[PostPhases::kIssue]  = d(t[7], now);
    v[PostPhases::kHost]   = d(t[2], now);
    v[PostPhases::kAll]    = d(t[0], now);
    pph_->win.add(v, pph_->dend[lane], pph_->x2w[lane]);
    pph_->run.add(v, pph_->dend[lane], pph_->x2w[lane]);
    if (pph_->rl_on[lane]) {   /* tp8 loop D78: release + ship by part, telescoping from the plan's end t[6] to the ship mark t[7] */
        pph_->rl_on[lane] = false;
        const uint64_t* m = pph_->rl[lane];
        double r[PostPhases::kRN];
        uint64_t prev = t[6];
        for (int k = 0; k < PostPhases::kRN; ++k) {
            const uint64_t mk = k == PostPhases::kRNote ? t[7] : std::min(std::max(m[k], prev), t[7]);   /* a mark not set = no time */
            r[k] = d(prev, mk);
            prev = mk;
        }
        for (PostPhases::RAcc* a : { &pph_->rwin, &pph_->rrun }) {
            ++a->n;
            a->draft_frames += pph_->rl_draft[lane];
            a->frame_bytes += pph_->rl_bytes[lane];
            for (int k = 0; k < PostPhases::kRN; ++k) {
                a->ms[k] += r[k];
                ++a->hist[k][std::min<size_t>(PostPhases::kBins - 1, (size_t)std::max(0.0, r[k] * 100.0))];
            }
        }
    }
    for (int k = 0; k < 8; ++k) t[k] = 0;
}
double Engine::PostPhases::RAcc::p50(int k) const {
    int64_t acc = 0;
    for (int i = 0; i < kBins; ++i) {
        acc += hist[k][i];
        if (n > 0 && 2 * acc >= n) return (double)i / 100.0 + 0.005;
    }
    return 0;
}
/* tp8 loop D78: the D60 line's 'release + ship' by part (POST_PHASES=2) */
std::string Engine::pph_rtext(const PostPhases::RAcc& a, const char* when) const {
    const double n = a.n > 0 ? (double)a.n : 1.0;
    auto pm = [&](int k) { return fmt("%.2f / %.2f", a.p50(k), a.ms[k] / n); };
    double sum = 0;
    for (int k = 0; k < PostPhases::kRN; ++k) sum += a.ms[k] / n;
    return fmt("two-node pipeline: the leader's release + ship by part%s (tp8 loop D78): %lld decode heads; p50 / mean ms -- the lane loop "
               "after the plan %s, select + clears %s, the fn4 switches %s, psk_release %s, the draft lend / W %s, the arena %s, the "
               "ranks' kv.follow %s, kvstream runs + bound %s, checkpoint restores %s, the band choice %s, the drafter builds sent %s "
               "(%.2f a head), the frame made %s (%.0f bytes a head), the frame sent %s, the notes %s; their mean sum %.2f ms (= release "
               "+ ship)",
               when, (long long)a.n, pm(PostPhases::kRLoop).c_str(), pm(PostPhases::kRSel).c_str(), pm(PostPhases::kRSw).c_str(),
               pm(PostPhases::kRPsk).c_str(), pm(PostPhases::kRLend).c_str(), pm(PostPhases::kRArena).c_str(),
               pm(PostPhases::kRFollow).c_str(), pm(PostPhases::kRKvs).c_str(), pm(PostPhases::kRRestore).c_str(),
               pm(PostPhases::kRBand).c_str(), pm(PostPhases::kRDraftQ).c_str(), (double)a.draft_frames / n,
               pm(PostPhases::kRFrame).c_str(), (double)a.frame_bytes / n, pm(PostPhases::kRSend).c_str(),
               pm(PostPhases::kRNote).c_str(), sum);
}
std::string Engine::pph_text(const PostPhases::Acc& a, int64_t drops, const char* when, double window_s) const {
    const double n = a.n > 0 ? (double)a.n : 1.0;
    auto pm = [&](int k) { return fmt("%.2f / %.2f", a.p50(k), a.ms[k] / n); };
    return fmt("two-node pipeline: the leader host after a decode lane's collect, by phase%s (tp8 loop D60): %lld chains (%lld not closed); "
               "p50 / mean ms -- "
               "commit %s, the drafter's end (card) %s (%.0f %% had ended before the wait), drafter finish %s, bookkeeping %s, the loop "
               "until the lane plans %s, plan %s, release + ship %s, the ranks' issue %s; the drafter's end -> its next head issued %s, "
               "collect -> head issued %s; another lane's X2 had landed at the drafter's end in %.1f %% of chains: %.1f ms from their "
               "drafter's end to their next head's issue (the leader card's gap if nothing else was queued)%s",
               when, (long long)a.n, (long long)drops, pm(PostPhases::kCommit).c_str(), pm(PostPhases::kDwait).c_str(), 100.0 * (double)a.n_dend / n,
               pm(PostPhases::kFinish).c_str(), pm(PostPhases::kBook).c_str(), pm(PostPhases::kLoop).c_str(),
               pm(PostPhases::kPlan).c_str(), pm(PostPhases::kShip).c_str(), pm(PostPhases::kIssue).c_str(),
               pm(PostPhases::kHost).c_str(), pm(PostPhases::kAll).c_str(), 100.0 * (double)a.n_x2w / n, a.x2w_ms,
               window_s > 0 ? fmt(" = %.2f %% of the window", a.x2w_ms / (window_s * 10.0)).c_str() : "");
}

/* tp8 loop D39: a lane step's tail band j (0: not a tail band pass) -- P28's rule (a BG lane's step whose prompts are all fresh,
 * no context, no snapshot restore, no draft rows, <= RADIANCE_PP_BAND_MAX_ROWS rows) and no head band in the same step */
int Engine::pp_tband_step(int lane, const RadBatch* b, bool count) {
    if (!pp_tband_on_ || !b || b->n_tok > pp_band_max_rows_) return 0;
    const int j = pp_tail_band_k();
    if (j <= 0) return 0;
    const StepPlan& p = sched_of(lane).plan();
    if (p.e.empty()) return 0;
    /* fn4 pp_tband (-1 never requested = the start's RADIANCE_PP_TAIL_BAND value): 0 none, 1 a BG lane's step of fresh prompts, 2
     * (tp8 loop D39b) + a step of prompt rows only on ANY lane (a lone cold prompt plans on its home decode lane: lane_split_bg
     * lends a BG lane only a newcomer's whole rest beside decode rows) and the later chunks of a prompt whose every chunk so far
     * ran as a tail band pass */
    const int sv0 = fn4::get(fn4::kPpTband), sv1 = sv0 < 0 ? pp_tband_start_ : sv0;
    /* tp8 loop D50: 4 + 1024 x N -- the form (sv) and the decode load N above which a clean stretch's decode step bands too */
    const int sv = sv1 & 1023, tload = (sv1 >> 10) & 63;
    /* tp8 loop D46: 3 = 1's (a BG lane's steps below, as 2's) + a decode lane's step while a BG step is in flight, when every
     * sequence in it has its band state on the leader (the plugin's copy since its first row); drafts, context, MIXED rows all go.
     * tp8 loop D50: 4 = 3 in EVERY stretch (a held decode step is a band pass whether a BG step is in flight or not: at a cut one
     * layer below the published one, W(h, t + 1), that is W(h, t)'s decode -- the in-process control); 4 + 1024 x N (N 1 .. 63) =
     * 3's band in a BG stretch, and in a clean one only while the decode lanes' last steps decoded > N sequences (the load
     * --draft-short-from reads): a clean stretch at low load keeps the band layer on the follower */
    if (sv == 6) {
        /* tp8 loop P170 (lever CBD): a long cold prompt's chunks only, on any lane -- every entry a prefill of no restore / draft /
         * replay; a first chunk (ctx 0) only of a prompt of more than one chunk and >= pp_tband_cold_min_ rows, a later chunk only
         * while its sequence ran every chunk so far as a tail band pass (D39b: the leader holds the band layer's keys of all its
         * rows). A fresh newcomer of one chunk, a MIXED or decode step: W(h, t)'s, as pp_tband 0. Where the band layer runs only
         * (rule A, D39's published ops). */
        bool later = false;
        for (const StepEntry& e : p.e) {
            bool ok = e.is_prefill && e.ckpt_restore < 0 && e.n_spec == 0 && !e.cr_replay;
            if (ok && e.ctx_len != 0) ok = pp_tband_seq_.count(e.seq) != 0;
            else if (ok) ok = !e.produces_token && e.req && (int64_t)e.req->prompt.size() >= pp_tband_cold_min_;
            if (!ok) {
                if (count && p.e.size() > 0 && p.e[0].is_prefill) ++pp_tband_cold_keep_;
                return 0;
            }
            later = later || e.ctx_len != 0;
        }
        if (count) {
            ++pp_tband_cold_n_;
            if (later) ++pp_tband_cont_n_;
        }
        return j;
    }
    if (count && !lanes_.is_bg(lane)) ++pp_tband_dec_seen_;   /* tp8 loop D50: every decode lane's step judged here */
    if (sv >= 3 && !lanes_.is_bg(lane)) {
        if (!pp_tband_copy_) return 0;
        bool on = pp_tband_bg_;
        if (sv == 5) on = pp_tband_by_bound(count);   /* tp8 loop D51: the measured bound decides, in every stretch */
        if (!on && sv == 4) {
            if (tload == 0) {
                on = true;
            } else {
                int dec = 0;
                for (int q = 0; q < n_lanes_; ++q)
                    if (!lanes_.is_bg(q)) dec += sched_of(q).decoded_seqs();
                on = dec > tload;
                if (!on && count) ++pp_tband_dec_low_;
            }
        }
        if (!on) return 0;
        if (!tcopy::held(pp_tcopy_seq_, pp_tband_copy_, p.e)) {
            if (count) ++pp_tband_dec_skip_;
            return 0;
        }
        if (count) {
            ++pp_tband_dec_n_;
            if (!pp_tband_bg_) ++pp_tband_dec_clean_;
        }
        return j;
    }
    if (!lanes_.is_bg(lane) && sv < 2) return 0;
    static const bool t_cont_only = [] {   /* RADIANCE_PP_TEST_TBAND_CONT_ONLY=1: later chunks only -- the negative control */
        const char* v = std::getenv("RADIANCE_PP_TEST_TBAND_CONT_ONLY");
        return v && !std::strcmp(v, "1");
    }();
    bool later = false;
    for (const StepEntry& e : p.e) {
        if (!e.is_prefill || e.ckpt_restore >= 0 || e.n_spec > 0) return 0;
        if (e.ctx_len != 0) {
            if (sv < 2 || (!t_cont_only && !pp_tband_seq_.count(e.seq))) return 0;
            later = true;
        } else if (t_cont_only) {
            return 0;
        }
    }
    /* fn4 pp_tband 0 (step 2c's in-process control): this fresh BG step runs W(h, t)'s */
    if (sv == 0) {
        if (count) ++pp_tband_off_n_;
        return 0;
    }
    if (count && later) ++pp_tband_cont_n_;
    return j;
}

/* tp8 loop D51 (fn4 pp_tband 5): whether this decode step bands by the measured bound -- the follower's recent card working share
 * (its last heartbeat load report, at most 4 windows old) against the leader's own over the same window (RADIANCE_PP_TBAND_BOUND_MS,
 * default 200): the follower busier by more than RADIANCE_PP_TBAND_BOUND_H permille (default 20) -> band (the layer to the leader),
 * the leader busier by as much -> no band (the layer on the follower), in between the last decision. Either share missing (no
 * RADIANCE_PP_NODE_IDLE here, no RADIANCE_PP_LOAD_REPORT_MS on the follower, too little covered yet) -> 3's rule (a BG step in
 * flight). Order of where the band layer runs only: both forms are D50's (rule A). */
bool Engine::pp_tband_by_bound(bool count) {
    int age = -1, lpm = -1;
    /* tp8 loop D65: fn4 pp_tband_bound once a request set it (W + 10000 x H), else the start's window / hysteresis as before */
    int wms = pp_bound_ms_, wh = pp_bound_h_;
    pp_t5_sw_ = fn4::pp_tband_bound(&wms, &wh);
    pp_t5_wms_ = wms;
    pp_t5_wh_ = wh;
    const int fpm = pp_link_ ? pp_link_->peer_load(&age) : -1;
    if (pp_ni_) {
        /* the samples kept: 4 windows (at the start's window: what the first judge set, as before) */
        if (const uint64_t keep = 4ull * (uint64_t)wms * 1000000ull; pp_ni_->recent_keep_ns != keep) pp_ni_->recent_keep_ns = keep;
        lpm = pp_ni_->recent_pm((uint64_t)wms * 1000000ull);
    }
    if (fpm < 0 || lpm < 0 || age < 0 || age > 4 * wms) {
        if (count) ++pp_t5_fb_;
        return pp_tband_bg_;
    }
    if (fpm > lpm + wh) pp_t5_on_ = true;
    else if (lpm > fpm + wh) pp_t5_on_ = false;
    if (count) {
        ++(pp_t5_on_ ? pp_t5_band_ : pp_t5_keep_);
        pp_t5_lsum_ += lpm;
        pp_t5_fsum_ += fpm;
    }
    return pp_t5_on_;
}

std::string Engine::t5_text(const char* when) const {
    const int64_t n = pp_t5_band_ + pp_t5_keep_;
    return fmt("two-node pipeline: the tail band by the measured bound%s (fn4 pp_tband 5, tp8 loop D51): %lld decode lanes' steps judged "
               "by it, %lld banded (the follower busier), %lld kept the band layer on the follower (the leader busier), %lld fell back to "
               "3's rule (no fresh load report); mean recent card working leader %.1f %% / follower %.1f %% over %d ms windows, hysteresis "
               "%d permille; %llu load reports came", when, (long long)n, (long long)pp_t5_band_, (long long)pp_t5_keep_,
               (long long)pp_t5_fb_, n ? pp_t5_lsum_ / (double)n / 10.0 : 0.0, n ? pp_t5_fsum_ / (double)n / 10.0 : 0.0, pp_t5_wms_,
               pp_t5_wh_, pp_link_ ? (unsigned long long)pp_link_->load_reports_in() : 0ull) +
           (pp_t5_sw_ ? fmt(" (window / hysteresis from fn4 pp_tband_bound %d, tp8 loop D65)", pp_t5_wms_ + 10000 * pp_t5_wh_) : std::string());
}

/* tp8 loop D137 (lever BGN, fn4 pp_long_bg + 16384): the lends each BG lane took (cumulative: an arm's own = two lines' difference) */
static std::string bgn_text(const LaneSet& lanes, const char* when) {
    const std::vector<int64_t> by = lanes.lane_lends();
    std::string per;
    for (int l = lanes.bg_lane(); l >= 0 && l < (int)by.size(); ++l) per += fmt("%slane %d %lld", per.empty() ? "" : ", ", l, (long long)by[(size_t)l]);
    return fmt("two-node pipeline: lever BGN (fn4 pp_long_bg + 16384, tp8 loop D137; %s now: pp_long_bg %d): lends each BG lane took %s: %s",
               fn4::long_bg_bgn(fn4::pp_long_bg()) ? "on" : "off", fn4::pp_long_bg(), when, per.c_str());
}

/* tp8 loop D50: the tail band's counters, cumulative (a cell = two lines' difference; kit d50cell.py), at the D32 line's period
 * (RADIANCE_PP_BGRATE_LINE_S) and at the run's end -- with the plugin's copy only */
std::string Engine::tband_text(const char* when) const {
    const int sv0 = fn4::get(fn4::kPpTband);
    return fmt("two-node pipeline: tail band%s (tp8 loop D46 / D50): %lld decode lanes' steps judged, %lld ran as tail band passes (%lld "
               "with no BG step in flight), %lld kept W(h, t)'s for a sequence not held, %lld clean ones kept W(h, t)'s by the load rule; "
               "%lld lane steps ran as tail band passes in all; pp_tband %d", when, (long long)pp_tband_dec_seen_, (long long)pp_tband_dec_n_,
               (long long)pp_tband_dec_clean_, (long long)pp_tband_dec_skip_, (long long)pp_tband_dec_low_, (long long)pp_tband_n_,
               sv0 < 0 ? pp_tband_start_ : sv0);
}

/* tp8 loop D39b: after a step's head decided its tail band -- which sequences have run every chunk as a tail band pass */
void Engine::pp_tband_note(int lane, int tband) {
    if (!pp_tband_on_) return;
    if (pp_tband_copy_) tcopy::note(pp_tcopy_seq_, pp_tband_copy_, tband > 0, sched_of(lane).plan().e);   /* tp8 loop D46 */
    for (const StepEntry& e : sched_of(lane).plan().e) {
        if (!e.is_prefill) { pp_tband_seq_.erase(e.seq); continue; }
        if (tband > 0 && (e.ctx_len == 0 || pp_tband_seq_.count(e.seq))) pp_tband_seq_[e.seq] = 1;
        else pp_tband_seq_.erase(e.seq);
    }
    if (pp_tband_seq_.size() > 4096) pp_tband_seq_.clear();   /* prompts never finished: forgotten (they run W(h, t)'s) */
}

/* tp8 loop P41: a lane step's reverse band layer l (0: not a reverse pass) -- fn4 pp_rband v (-1 = the start's
 * RADIANCE_PP_RBAND_EVERY; 0 none): p = v & 15 (1..15), the chunk index i of its sequence reverses where i % p == (v >> 4) & 15;
 * + 256: not the chunk before the last either (one whose end is within RADIANCE_PP_MAX_NUM_BATCHED-sized rows of the prompt's end,
 * here the step's own row cap). The step: ONE prefill entry (no decode row, no draft, no restore, no replay), not the prompt's last
 * chunk, and its sequence clean (its first chunk at ctx 0 without a restore, no decode entry since: pp_rband_note). Never a band /
 * tail band step (the caller asks only without them). */
int Engine::pp_rband_step(int lane, const RadBatch* b, int* keys) {
    /* step 5: *keys = 1 when the step is such a chunk of a clean sequence but not reversed (and not the prompt's last chunk): its
     * X1 crosses in the keys form, so a later chunk of it may reverse; 0 otherwise (no keys cross: pp_rband 0 = the program
     * without the reverse band but its declares, decode / MIXED / BG passes unchanged) */
    if (keys) *keys = 0;
    const int l = pp_rband_l();
    if (l <= 0 || !b || cfg_.pp_cut_h - 1 != l) return 0;
    const int sv0 = fn4::get(fn4::kPpRband), v = sv0 < 0 ? pp_rband_start_ : sv0;
    const int p = v & 15, ph = (v >> 4) & 15;
    if (p <= 0) return 0;
    const StepPlan& sp = sched_of(lane).plan();
    if (sp.e.size() != 1) return 0;
    const StepEntry& e = sp.e[0];
    if (!e.is_prefill || e.n_spec > 0 || e.ckpt_restore >= 0 || e.cr_replay || e.produces_token || e.n_tokens != b->n_tok) return 0;
    int32_t idx = 0;
    if (e.ctx_len > 0) {
        const auto it = pp_rband_seq_.find(e.seq);
        if (it == pp_rband_seq_.end()) {
            ++pp_rband_unclean_;
            return 0;
        }
        idx = it->second;
    }
    if (keys) *keys = 1;   /* a clean sequence's lone chunk that is not its last: the keys cross unless it reverses */
    if (idx % p != ph % p) return 0;
    if ((v & 256) && e.req) {
        const int64_t left = (int64_t)e.req->prompt.size() - (int64_t)e.ctx_len - (int64_t)e.n_tokens;
        if (left <= (int64_t)std::max<int64_t>(b->n_tok, 1)) {
            ++pp_rband_end_;
            return 0;
        }
    }
    if (keys) *keys = 0;
    return l;
}

/* tp8 loop P41: after a step's head decided -- which sequences keep the follower's copy of layer l's window whole */
void Engine::pp_rband_note(int lane, int rband, int rkeys) {
    if (pp_rband_l() <= 0) return;
    /* step 5: a sequence stays clean only through chunks that reversed or crossed in the keys form (the follower then holds
     * layer l's window keys of every row so far); any other pass with its rows (a MIXED / BG step, a segmented head, pp_rband 0,
     * its last chunk) drops it -- safe: a dropped sequence only runs W(h, t)'s */
    const bool kept = rband > 0 || rkeys > 0;
    for (const StepEntry& e : sched_of(lane).plan().e) {
        if (!kept || !e.is_prefill || e.ckpt_restore >= 0 || e.cr_replay || e.n_spec > 0) { pp_rband_seq_.erase(e.seq); continue; }
        if (e.ctx_len == 0) { pp_rband_seq_[e.seq] = 1; continue; }
        const auto it = pp_rband_seq_.find(e.seq);
        if (it != pp_rband_seq_.end()) ++it->second;
    }
    if (pp_rband_seq_.size() > 4096) pp_rband_seq_.clear();   /* prompts never finished: forgotten (they run W(h, t)'s) */
}

int Engine::lane_head(int lane, const RadBatch* b) {
    /* tp8 loop D78 (RADIANCE_PP_POST_PHASES=2): a decode head whose lane's chain is open marks its release + ship by part (log
     * only; every return below drops the marks) */
    struct RmOff {
        uint64_t*& p;
        ~RmOff() { p = nullptr; }
    } rm_off{ pph_rm_ };
    if (pph_ && pph_->level >= 2 && lane >= 0 && lane < RAD_PP_MAX_LANES && pph_->t[lane][0] && b && b->phase == RAD_PHASE_DECODE) {
        for (uint64_t& x : pph_->rm) x = 0;
        pph_->rm_draft = pph_->rm_bytes = 0;
        pph_->rm[PostPhases::kRLoop] = rad_mono_ns();
        pph_rm_ = pph_->rm;
    }
    lane_select(lane);
    if (lane >= 0 && lane < RAD_PP_MAX_LANES) pph_issued_ns_[lane] = 0;   /* tp8 loop D91 */
    /* tp8 loop P7 (RADIANCE_PP_PF_TIMELINE=1): this chunk's head, bracketed on rank 0's stream */
    const StepEntry* pfe = pf_tl_ ? pf_entry(b, lsched().plan()) : nullptr;
    const uint64_t pf0 = pfe ? rad_mono_ns() : 0;
    clear_fresh_states();
    /* tp8 loop D36: the band the lane loop chose for this step, if it chose one (taken first: every return below is a failure) */
    const int band_pre = pp_band_pre_;
    pp_band_pre_ = -1;
    if (pph_rm_) pph_rm_[PostPhases::kRSel] = rad_mono_ns();   /* tp8 loop D78 */
    if (const int ps = prepare_release(b); ps < 0) return ps;
    if (!pp_trunk_pending_[lane]) {
        RAD_ERR("two-node pipeline: lane %d's step %d was released without its build", lane, b->step);
        return RAD_E_STATE;
    }
    pp_trunk_pending_[lane] = false;
    /* tp8 S6: a prefix hit's snapshot restores, on this node's streams before the head (the follower runs them from
     * the frame before its pass); the tail reads the restored state on the same stream */
    RAD_TRY(restore_checkpoints());
    RAD_TRY(kvram_step(lane));   /* KVRAM: before the pass and before the frame that carries the records */
    if (pph_rm_) pph_rm_[PostPhases::kRRestore] = rad_mono_ns();   /* tp8 loop D78 */
    /* tp8 loop P70: a step with a snap_head entry saves its snapshot's head-layer rows behind THIS head, so its head must run
     * exactly [0, h): no band, tail band or reverse pass (the scheduler sets snap_head only for follow-up turns, which none of them
     * takes; this keeps it so whatever the lane loop pre-chose) */
    bool snaph = false;
    for (const StepEntry& e : lsched().plan().e) snaph = snaph || e.snap_head;
    /* tp8 loop P28: the frame says so; the head runs [0, h + k) */
    const int band = snaph ? 0 : band_pre >= 0 ? band_pre : pp_band_step(lane, b);
    /* tp8 loop D39: a tail band (never beside a head band); the frame says so, the lane keeps j for its tail part */
    const int tband = snaph || band > 0 ? 0 : pp_tband_step(lane, b, true);
    /* tp8 loop P41: a reverse pass (never beside a band / tail band); the frame says so */
    int rkeys = 0;   /* step 5: X1 in the keys form */
    const int rband = snaph || band > 0 || tband > 0 ? 0 : pp_rband_step(lane, b, &rkeys);
    if (pph_rm_) pph_rm_[PostPhases::kRBand] = rad_mono_ns();   /* tp8 loop D78 */
    pp_ship_band_ = band;
    pp_ship_tband_ = tband;
    pp_ship_rband_ = rband;
    pp_ship_rkeys_ = rkeys;
    /* tp8 loop D91 (lever SAI, fn4 host_spin + 4096): the frame made now, sent once the ranks have issued the head (below) --
     * not where pp_ship owes a KV-copy check before the frame (it ships first, as before) */
    const bool sai = pp_link_ && fn4::ship_after_issue() && pp_sai_load_ok() && !(pp_ship_kv_due(true) && ++pp_sai_kv_ > 0);
    const int ss = sai ? pp_ship_make(b, lane) : pp_ship(b, true, lane);
    pp_ship_band_ = 0;
    pp_ship_tband_ = 0;
    pp_ship_rband_ = 0;
    pp_ship_rkeys_ = 0;
    if (ss < 0) return ss;
    pp_rband_note(lane, rband, rkeys);   /* tp8 loop P41 */
    if (rband) {
        ++pp_rband_n_;
        pp_rband_rows_ += b->n_tok;
    }
    if (rkeys) ++pp_rkeys_n_;
    if ((size_t)lane < pp_tband_lane_.size()) pp_tband_lane_[(size_t)lane] = tband;
    if (tband) ++pp_tband_n_;
    pp_tband_note(lane, tband);   /* tp8 loop D39b */
    dch_note_head(lane, b);   /* tp8 loop D35 */
    if (band) ++pp_band_n_;
    pp_set_pass(lane, RAD_PP_PART_HEAD, 0, 0, band, 0, 0, rband, rkeys);
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(b, std::memory_order_release);
    const uint64_t t0 = pp_stamps_ ? rad_mono_ns() : 0;
    PfTimeline::Prompt* pfp = nullptr;
    int pf_ci = -1;
    uint64_t pf1 = 0;
    if (pfe) {   /* the ranks wait at the barrier: rank 0's stream is the engine thread's to record on */
        if (pf_tl_->by_seq.size() > 64) {   /* prompts never finished */
            pf_tl_->release(pf_tl_->by_seq.begin()->second);
            pf_tl_->by_seq.erase(pf_tl_->by_seq.begin());
        }
        pfp = &pf_tl_->by_seq[pfe->seq];
        pf_ci = (int)pfp->ch.size();
        PfTimeline::Chunk c;
        c.rows = pfe->n_tokens;
        c.ctx = pfe->ctx_len;
        pfp->ch.push_back(c);
        pf_tl_->by_step[b->step] = { pfe->seq, pf_ci };
        pfp->plan += pf_tl_->plan_ms;
        pf1 = rad_mono_ns();
        pfp->rel += (double)(pf1 - pf0) / 1e6;
        pf_tl_->mark(PfTimeline::kA, pfe->seq, pf_ci);
        pf_tl_->keep_a(pfp->ch[(size_t)pf_ci]);   /* tp8 loop R78 */
    }
    if (pp_ni_) {
        pp_ni_->tag(PpNodeIdle::kPartHead, b->phase, b->n_seq, b->n_tok);   /* tp8 loop D68 */
        pp_ni_->begin();              /* tp8 dev D8 */
    }
    hiss_want_ = pp_stamps_ != nullptr;   /* tp8 loop D37: rank 0 times its run_step of this head */
    hiss_t0_ = hiss_t1_ = 0;
    /* lever HLE (tp8 loop P150, fn4 pp_prb_x + 65536, the leader's): this head part's stager walks its own layers [0, h) only; the
     * tail part's release (prepare_release -> psk_release) sets PSK's end again, and so does the line below once the ranks issued */
    const int32_t hle_end = pp_follower() || b->phase == RAD_PHASE_DECODE || b->draft_pass != 0
                                ? prb_end_   /* a decode step's head never arms the stager: nothing to shorten, nothing counted */
                                : hle_head_layer_end((fn4::pp_prb_x() & 65536) != 0, prb_end_, cfg_.pp_cut_h, band, rband);
    if (hle_end != prb_end_) {
        for (auto& r : ranks_) r->stager.set_layer_end(hle_end);
        ++hle_n_;
        hle_rows_ += b->n_tok;
        if (hle_n_ == 1 || hle_n_ % 64 == 0)
            RAD_INFO("lever HLE (fn4 pp_prb_x + 65536, tp8 loop P150): step %d's head part (%lld rows) runs layers [0, %d), so its prefill "
                     "stager walks no further than layer %d (the pass's PSK end %s): the tail layers are staged by the tail part; %lld "
                     "heads so far (%lld rows)", b->step, (long long)b->n_tok, cfg_.pp_cut_h, (int)hle_end,
                     prb_end_ == INT32_MAX ? "none" : std::to_string(prb_end_).c_str(), (long long)hle_n_, (long long)hle_rows_);
    }
    /* lever CBL (tp8 loop P172): a band step's weights back before its ranks issue; any other head may lend them */
    if (bw_capable_)
        if (const int bh = bw_head(lane, tband); bh < 0) return bh;
    /* lever LRL (tp8 loop P163 (e)): the prompt's last head rolls PEL's leave -- each rank's mover armed with the leave's parts */
    if (prb_mode_)
        if (const int la = lrl_arm_head(b, band, rband, snaph); la < 0) return la;
    barrier_->arrive_and_wait();      /* release the ranks */
    barrier_->arrive_and_wait();      /* and wait for them */
    if (prb_mode_)   /* lever LRL: the parts' results; PRB's lists without what they moved (PEL's leave below takes the rest) */
        if (const int ld = lrl_disarm_head(b); ld < 0) return ld;
    if (hle_end != prb_end_)
        for (auto& r : ranks_) r->stager.set_layer_end(prb_end_);   /* lever HLE: PSK's end for any pass before the next release */
    if (sai && lane >= 0 && lane < RAD_PP_MAX_LANES) pph_issued_ns_[lane] = rad_mono_ns();   /* tp8 loop D91: D60's 'issued' */
    if (prb_mode_)   /* lever PEL (tp8 loop P133): the prompt's last head is issued, the body may leave now */
        if (const int pl = prb_head_issued(b); pl < 0) return pl;
    if (pp_ni_) pp_ni_->end();
    if (hiss_want_) {   /* tp8 loop D37: 'hiss' = rank 0's run_step entry .. return (the release is the 'head' stamp's t0) */
        hiss_want_ = false;
        pp_stamp("hiss", lane, b->step, hiss_t0_, hiss_t1_);
    }
    if (pfp) {
        pf_tl_->mark(PfTimeline::kB, pfe->seq, pf_ci);
        const double iss = (double)(rad_mono_ns() - pf1) / 1e6;
        pfp->issue += iss;
        if (pf_ci >= 0 && (size_t)pf_ci < pfp->ch.size()) pfp->ch[(size_t)pf_ci].issue = (float)iss;   /* tp8 loop P31 */
        ++pfp->nh;
    }
    /* busy from the release to X1's publish (the host backend notes it; a card leaves it 0) */
    if (pp_stamps_) {
        const RadPpRing* x1 = pp_send_[lane * RAD_PP_N_RINGS + RAD_PP_X1];
        pp_stamp("head", lane, b->step, t0, x1 && x1->ready_ns ? x1->ready_ns : rad_mono_ns());
    }
    pp_set_pass(lane, RAD_PP_PART_WHOLE);
    if (sai) {   /* tp8 loop D91: the drafter builds queued and the frame, now that the head is on the card (off D78's head path) */
        uint64_t* const rm = pph_rm_;
        pph_rm_ = nullptr;
        const int as = pp_ship_after();
        pph_rm_ = rm;
        if (as < 0) return as;
    }
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) RAD_ERR("lane %d step %d's head pass failed: %s -- the engine cannot continue", lane, b->step, rad_strerror(st));
    /* tp8 loop P70: the head is issued on the rank streams and the ranks are parked: its snap_head snapshots' head-layer rows go now,
     * ahead (stream order) of any later head that writes those layers' state; the rest of each goes behind this step's tail */
    if (st >= 0 && snaph) RAD_TRY(save_checkpoints(1));
    return st;
}

void Engine::lanes_note(int64_t lane_steps, int64_t rounds_two) {
    const LaneSet::Counts c = lanes_.counts();
    /* tp8 prefill P0: why chunks were not lent / sequences waited (LaneSet::kWhyN), summed over the run */
    std::string why;
    for (int k = 0; k < LaneSet::kWhyN; ++k)
        why += fmt("%s%s %lld", k ? ", " : "", LaneSet::why_name(k), (long long)c.why[k]);
    RAD_INFO("two-node pipeline: %lld lane steps, %lld of them with another lane's step in flight at their tail; "
             "newcomer split: %lld pieces lent (%lld rows, %lld carrying a first token), %lld committed; not lent / "
             "waited: %s%s", (long long)lane_steps, (long long)rounds_two, (long long)c.pieces, (long long)c.rows,
             (long long)c.token_pieces, (long long)c.done, why.c_str(),
             lanes_.lend_mixed() ? fmt("; %lld lends from newcomers option D cut beside decode rows (RADIANCE_PP_LEND_MIXED=1, tp8 "
                                       "dev M5)", (long long)c.dpieces).c_str()
             : lanes_.lend_split() ? fmt("; %lld newcomers split on the 512 grid beside decode rows (RADIANCE_PP_LEND_MIXED=2, tp8 "
                                         "dev M5b)", (long long)c.dpieces).c_str() : "");
    {   /* tp8 loop P44 (fn4 sched_srf): its counts summed over the lanes' schedulers */
        int64_t t[Scheduler::kSrfN] = {}, one[Scheduler::kSrfN];
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                ls->srf_counts(one);
                for (int k = 0; k < Scheduler::kSrfN; ++k) t[k] += one[k];
            }
        if (fn4::sched_srf() > 0 || t[Scheduler::kSrfSteps] > 0)
            RAD_INFO("two-node pipeline: fn4 sched_srf %d (tp8 loop P44, prompts one at a time, the fewest rows left first): %lld lane "
                     "plans under the rule, %lld of them a prompt alone in a spanned step; %lld times a running prompt sat a plan out, "
                     "%lld admissions held, %lld choices skipped by the KV valve", fn4::sched_srf(), (long long)t[Scheduler::kSrfSteps],
                     (long long)t[Scheduler::kSrfAlone], (long long)t[Scheduler::kSrfOut], (long long)t[Scheduler::kSrfHeld],
                     (long long)t[Scheduler::kSrfKv]);
    }
    {   /* tp8 loop P87 (lever SRB, fn4 sched_bi_srpt): its counts summed over the lanes' schedulers */
        int64_t t[Scheduler::kSrbN] = {}, one[Scheduler::kSrbN];
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                ls->srb_counts(one);
                for (int k = 0; k < Scheduler::kSrbN; ++k) t[k] += one[k];
            }
        if (fn4::sched_bi_srpt() > 0 || t[Scheduler::kSrbSteps] > 0)
            RAD_INFO("two-node pipeline: lever SRB (fn4 sched_bi_srpt %d now, tp8 loop P87: the step's prefill to the prompt with the "
                     "fewest rows left%s): %lld decode-lane plans chose, %lld of them not today's choice (%lld waiting prompts admitted "
                     "ahead of a running prefill), %lld by the age bound; %lld prefix probes; the choice admitted %lld, refused %lld; "
                     "running prefills sat out %lld plans%s", fn4::sched_bi_srpt(),
                     fn4::sched_bi_srpt() >= 2 ? fmt(", %d-ms age bound", fn4::sched_bi_srpt()).c_str() : "",
                     (long long)t[Scheduler::kSrbSteps], (long long)t[Scheduler::kSrbAhead], (long long)t[Scheduler::kSrbAdmitAhead],
                     (long long)t[Scheduler::kSrbAged], (long long)t[Scheduler::kSrbProbe], (long long)t[Scheduler::kSrbAdmitted],
                     (long long)t[Scheduler::kSrbRefused], (long long)t[Scheduler::kSrbOut],
                     /* tp8 loop P94: the seat valve's count, only when it is on (the line's text is today's otherwise) */
                     lanes_.lane(0) && lanes_.lane(0)->srb_seat()
                         ? fmt("; seat valve (RADIANCE_SCHED_SRB_SEAT=1, tp8 loop P94): %lld waiting choices set aside for want of room",
                               (long long)t[Scheduler::kSrbSeat]).c_str() : "");
    }
    {   /* tp8 loop D88 (lever AGR, RADIANCE_SCHED_ADMIT_GATE): the admission walk's work over the run, summed over the lanes'
         * schedulers -- what F78's stall was made of (restores refused afterwards, the room gate's evictions) and AGR's own
         * counts; printed once a prompt was restored or evicted for, or with the switch on */
        Scheduler::AdmitCounts t;
        int gate = 0;
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                const Scheduler::AdmitCounts c = ls->admit_counts();
                gate = std::max(gate, ls->admit_gate());
                t.asked += c.asked;
                t.restores += c.restores;
                t.restore_ms += c.restore_ms;
                for (int k = 0; k < 3; ++k) t.agr[k] += c.agr[k];
                t.gpb += c.gpb;   /* tp8 loop D94 */
                for (int k = 0; k < 5; ++k) t.guc[k] += c.guc[k];   /* tp8 loop D108 / D119 */
                for (int k = 0; k < Scheduler::kEvSites; ++k) { t.ev_n[k] += c.ev_n[k]; t.ev_got[k] += c.ev_got[k]; }
            }
        int64_t evn = 0;
        for (int k = 0; k < Scheduler::kEvSites; ++k) evn += t.ev_n[k];
        if (gate || t.restores > 0 || evn > 0) {
            static const char* const site[Scheduler::kEvSites] = { "prewait", "gate", "ensure", "overdue", "grow", "noa" };
            std::string ev;
            for (int k = 0; k < Scheduler::kEvSites; ++k)
                if (t.ev_n[k] > 0) ev += fmt(" %s %lld/%lld", site[k], (long long)t.ev_n[k], (long long)t.ev_got[k]);
            RAD_INFO("two-node pipeline: admission (tp8 loop D88): %lld requests asked by the lanes' walks, %lld prefix-tier restore calls "
                     "(%.1f ms; a pipeline node has no host tier: no copy), prefix-cache evict calls/entries by site:%s; lever AGR (RADIANCE_SCHED_ADMIT_GATE=%d): %lld fresh prompts "
                     "refused before a restore, %lld walks ended at a refused fresh prompt, %lld let on to the room gate; lever GPB (bit 8, "
                     "tp8 loop D94): %lld room-gate refusals asked no eviction%s%s",
                     (long long)t.asked, (long long)t.restores, t.restore_ms, ev.empty() ? " none" : ev.c_str(), gate,
                     (long long)t.agr[0], (long long)t.agr[1], (long long)t.agr[2], (long long)t.gpb,
                     (gate & 16) ? fmt("; lever GUC (bit 16, tp8 loop D108): %lld room-gate refusals, %lld preempted waits, %lld overdue "
                                       "loops asked no eviction (a window's blocks / a state slot short, which no eviction frees)",
                                       (long long)t.guc[0], (long long)t.guc[1], (long long)t.guc[2]).c_str() : "",
                     (gate & 32) ? fmt("; GUC at the grow / NOA sites (bit 32, tp8 loop D119): %lld growth refusals, %lld NOA pieces asked "
                                       "no eviction", (long long)t.guc[3], (long long)t.guc[4]).c_str() : "");
        }
    }
    {   /* tp8 loop D110 (reads only): the prefix cache's host time on the lanes' schedulers by call site (the engine's step thread,
         * which issues every lane's passes on a pipeline leader), and insert_inc's whole publishes by cause -- printed once the
         * cache was called */
        Scheduler::PcHostCounts t;
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                const Scheduler::PcHostCounts c = ls->pc_host_counts();
                for (int k = 0; k < Scheduler::kPchN; ++k) {
                    t.n[k] += c.n[k];
                    t.ms[k] += c.ms[k];
                    t.max_ms[k] = std::max(t.max_ms[k], c.max_ms[k]);
                }
            }
        int64_t any = 0;
        double all_ms = 0;
        for (int k = 0; k < Scheduler::kPchN; ++k) { any += t.n[k]; all_ms += t.ms[k]; }
        if (any > 0) {
            static const char* const site[Scheduler::kPchN] = { "a running prompt's chunk (D55b)", "its prompt done (D55)", "a close",
                                                                 "a preemption", "the admission's adopting lookup",
                                                                 "the preempted wait's lookup", "the room gate's estimate (lookup)",
                                                                 "SRB's probe" };
            auto part = [&](int k0, int k1) {
                std::string o;
                for (int k = k0; k < k1; ++k)
                    if (t.n[k] > 0)
                        o += fmt("%s%s %lld in %.1f ms (longest %.1f)", o.empty() ? "" : ", ", site[k], (long long)t.n[k], t.ms[k],
                                 t.max_ms[k]);
                return o.empty() ? std::string("none") : o;
            };
            const Scheduler* l0 = lanes_.n() > 0 ? lanes_.lane(0) : nullptr;
            const std::string inc = l0 ? l0->pc_inc_note() : std::string();
            /* tp8 loop D116: once fn4 pc_entry was POSTed, the entry the cache runs now (the counts above are the run's, over every entry) */
            const std::string ent = fn4::pc_entry_set() ? fmt("; %lld-token entries now (fn4 pc_entry %d, tp8 loop D116)",
                                                                (long long)(l0 ? l0->pc_entry_tokens() : 0), fn4::pc_entry())
                                                         : std::string();
            RAD_INFO("two-node pipeline: prefix cache on the step thread (tp8 loop D110; reads only): %.1f ms in all; publishes by "
                     "site: %s; lookups by site: %s%s%s%s", all_ms, part(Scheduler::kPchPubChunk, Scheduler::kPchLkAdopt).c_str(),
                     part(Scheduler::kPchLkAdopt, Scheduler::kPchN).c_str(), inc.empty() ? "" : "; ", inc.c_str(), ent.c_str());
        }
    }
    {   /* tp8 loop D109: the room gates' refusals by cause, summed over the lanes' schedulers (each counts its own walk's refusals),
         * and the newest census of a window / slot group a refusal named -- printed once anything was refused */
        Scheduler::RoomWhyCounts t;
        const Scheduler* l0 = lanes_.n() > 0 ? lanes_.lane(0) : nullptr;
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                const Scheduler::RoomWhyCounts c = ls->room_why_counts();
                for (int k = 0; k < 2; ++k) {
                    for (int w = 0; w < Scheduler::kWhyN; ++w) {
                        t.n[k][w] += c.n[k][w];
                        for (int g = 0; g < Scheduler::kWhyGroups; ++g) t.g[k][w][g] += c.g[k][w][g];
                    }
                    t.own_tok[k] += c.own_tok[k]; t.rest_tok[k] += c.rest_tok[k]; t.room_tok[k] += c.room_tok[k];
                }
                for (int g = 0; g < Scheduler::kWhyGroups; ++g)
                    if (c.census[g].total >= 0 && c.census[g].at_us > t.census[g].at_us) t.census[g] = c.census[g];
            }
        int64_t tot = 0;
        for (int k = 0; k < 2; ++k) for (int w = 0; w < Scheduler::kWhyN; ++w) tot += t.n[k][w];
        if (l0 && l0->room_why_on() && tot > 0) {
            /* each cause names itself whole (a reader -- kit/d109read.py -- splits the line on '; ' outside parentheses) */
            static const char* const why[Scheduler::kWhyN] = {
                "a full group short beside the runners' whole rests (D56: the request and the runners' next blocks alone fit)",
                "a full group short without them", "its own growth refused by a window's blocks",
                "its own growth refused by a state slot", "its own growth refused by a full group",
                "a runner's next token refused by a window's blocks", "a runner's next token refused by a state slot",
                "a runner's next token refused by a full group", "none (the tests passed when read again)" };
            auto part = [&](int k) {
                int64_t n = 0;
                for (int w = 0; w < Scheduler::kWhyN; ++w) n += t.n[k][w];
                std::string o = fmt("%lld", (long long)n);
                for (int w = 0; w < Scheduler::kWhyN; ++w) {
                    if (!t.n[k][w]) continue;
                    std::string gs;
                    for (int g = 0; g < Scheduler::kWhyGroups; ++g)
                        if (t.g[k][w][g])
                            gs += fmt("%s%s %lld", gs.empty() ? "" : ", ",
                                      g == Scheduler::kWhyGroups - 1 ? "no group alone" : l0->kv_group_name(g), (long long)t.g[k][w][g]);
                    o += fmt("; %s %lld (%s)", why[w], (long long)t.n[k][w], gs.c_str());
                }
                const int64_t nf = t.n[k][Scheduler::kWhyRests] + t.n[k][Scheduler::kWhyFull];
                if (nf > 0)
                    o += fmt("; at the full-group refusals the request's own need %.0f, the runners' rests + next blocks %.0f, the room "
                             "%.0f tokens (means)", t.own_tok[k] / nf, t.rest_tok[k] / nf, t.room_tok[k] / nf);
                return o;
            };
            std::string cen;
            for (int g = 0; g < Scheduler::kWhyGroups; ++g) {
                const Scheduler::RoomWhyCensus& c = t.census[g];
                if (c.total < 0) continue;
                cen += fmt("%s %s: %lld of %lld held -- %lld by the %lld runners, %lld by %lld waiting requests with a sequence, %lld by "
                           "%lld closed ones whose free is deferred, %lld by no request a lane knows (the KV manager holds %lld sequences)",
                           cen.empty() ? "" : ";", l0->kv_group_name(g), (long long)c.held, (long long)c.total, (long long)c.by_run,
                           (long long)c.n_run, (long long)c.by_queued, (long long)c.n_queued, (long long)c.by_closed, (long long)c.n_closed,
                           (long long)(c.held - c.by_run - c.by_queued - c.by_closed), (long long)c.kv_seqs);
            }
            RAD_INFO("two-node pipeline: room refusals by cause (tp8 loop D109; reads only): fresh prompts sent back by the room gate %s | "
                     "preempted recomputes sent back by their wait %s%s%s", part(0).c_str(), part(1).c_str(),
                     cen.empty() ? "" : " | the newest census of a group a window / slot refusal named (in slots or blocks):",
                     cen.c_str());
        }
    }
    {   /* tp8 loop P82 (RADIANCE_PC_MISS=1; lever PCK, fn4 pc_keep): what the prefix cache lost to evictions, by cause, and its
         * snapshot store -- so ONE run says whether a long session's next turn missed for the store, the free reserve or the room */
        const Scheduler* l0 = lanes_.n() > 0 ? lanes_.lane(0) : nullptr;
        const std::string pm = l0 ? l0->pc_note() : std::string();   /* under the step lock: the lanes plan meanwhile */
        /* the scheduler side, summed over the lanes: the publish trims and every evict call by site (calls / entries / ms) */
        Scheduler::AdmitCounts t;
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                const Scheduler::AdmitCounts c = ls->admit_counts();
                t.trim_n += c.trim_n; t.trim_got += c.trim_got; t.trim_ms += c.trim_ms;
                for (int k = 0; k < Scheduler::kEvSites; ++k) { t.ev_n[k] += c.ev_n[k]; t.ev_got[k] += c.ev_got[k]; t.ev_ms[k] += c.ev_ms[k]; }
            }
        static const char* const site[Scheduler::kEvSites] = { "prewait", "gate", "ensure", "overdue", "grow", "noa" };
        std::string ev = fmt("publish trims %lld / %lld / %.0f ms", (long long)t.trim_n, (long long)t.trim_got, t.trim_ms);
        for (int k = 0; k < Scheduler::kEvSites; ++k)
            if (t.ev_n[k] > 0) ev += fmt(", %s %lld / %lld / %.0f ms", site[k], (long long)t.ev_n[k], (long long)t.ev_got[k], t.ev_ms[k]);
        if (!pm.empty() || fn4::pc_keep() != 0)
            RAD_INFO("two-node pipeline: prefix cache (tp8 loop P82; fn4 pc_keep %d now = retention %s, free reserve %s): %s; evictions "
                     "calls / entries / ms: %s",
                     fn4::pc_keep(), (const char* const[]){ "the start's", "geometric-backoff", "tip-only", "keep-all" }[fn4::pc_keep() % 4],
                     (const char* const[]){ "a quarter", "an eighth", "a sixteenth", "a thirty-second", "none" }[std::min(fn4::pc_keep() / 4, 4)],
                     pm.empty() ? "the accounting is off (RADIANCE_PC_MISS=1 turns it on)" : pm.c_str(), ev.c_str());
    }
    {   /* tp8 loop D93 (lever FWS): the prefix cache's LRU walks -- how many, the entries they visited, the calls answered without
         * one (F87: a futile gate call = two walks over every entry a live sequence shares, ~144 ms each at c32 AgentX) */
        const Scheduler* l0 = lanes_.n() > 0 ? lanes_.lane(0) : nullptr;
        const std::string ws = l0 ? l0->pc_walk_note() : std::string();   /* under the step lock: the lanes plan meanwhile */
        if (!ws.empty()) RAD_INFO("two-node pipeline: %s", ws.c_str());
        /* tp8 loop D98 (RADIANCE_PREFIX_EXACT): stale snapshots a lookup found / refused, retired, F72's case counted */
        const std::string es = l0 ? l0->pc_egn_note() : std::string();
        if (!es.empty()) RAD_INFO("two-node pipeline: %s", es.c_str());
        /* tp8 loop D102 (RADIANCE_PREFIX_UNREST): F72's rule / UNR3's overlays */
        const std::string us = l0 ? l0->pc_unrest_note() : std::string();
        /* tp8 loop D103: + the switch (fn4 pc_unrest: the mode the next /reset_prefix_cache hands the cache) */
        if (!us.empty())
            RAD_INFO("two-node pipeline: %s; fn4 pc_unrest %d (tp8 loop D103: the mode a /reset_prefix_cache takes)", us.c_str(),
                     fn4::pc_unrest());
    }
    {   /* tp8 loop D89 (lever DLH, fn4 draft_dcap_n + 200): each decode lane's head depth under draft_dcap_n's rows -- the cycles,
         * those whose head depth in force cut the window under the deepest stop (D7's choice, not a sequence's stop), those the
         * hold set, and the cycles by head depth; printed where a lane ran the adaptive window under those rows */
        std::string per;
        int n_rows = 0, low = 0, mx = 0, lmax = 0;
        for (int l = 0; l < lanes_.n(); ++l) {
            const Scheduler* ls = lanes_.lane(l);
            if (!ls || lanes_.is_bg(l)) continue;
            const DraftController& d = ls->draft_ctl();
            if (!d.adaptive() || d.lo_cycles() <= 0) continue;
            n_rows = d.dcap_n() % 100;
            low = d.dcap_low() ? 1 : low;
            lmax = d.dcap_low_max() ? 1 : lmax;
            mx = d.params().max_depth;
            std::string at;
            for (int k = 1; k < DraftController::kLoAt && k <= mx; ++k)
                at += fmt("%s%lld", k > 1 ? " / " : "", (long long)d.lo_at(k));
            per += fmt("%slane %d: %lld cycles, %lld with the head depth under the deepest stop, %lld held by it; by head "
                       "depth 1 .. %d: %s", per.empty() ? "" : "; ", l, (long long)d.lo_cycles(), (long long)d.lo_cut(),
                       (long long)d.lo_held(), std::min(mx, DraftController::kLoAt - 1), at.c_str());
        }
        if (!per.empty())
            RAD_INFO("two-node pipeline: draft depth under %d decode rows a lane (tp8 loop D89; lever DLH %s, fn4 draft_dcap_n + 200): %s",
                     n_rows, low ? (lmax ? "on (+ 400): the head depth held at the drafter's maximum there"
                                         : "on: the head depth held at the deepest stop there")
                                 : "off: the adaptive window's choice", per.c_str());
    }
    if (lanes_.long_lane() >= 0) {   /* PRB track 29.11. lever LLP-H */
        const LaneSet::LlpCounts c = lanes_.llp_counts();
        RAD_INFO("two-node pipeline: lever LLP-H (RADIANCE_PP_LONG_LANE=%d) over the run -- %lld requests sent to lane %d past the picked "
                 "lane's row bound, %lld WST moves and %lld decode-lane lends turned away (kept home)", lanes_.long_lane(),
                 (long long)c.picked, lanes_.long_lane(), (long long)c.wst_kept, (long long)c.lend_kept);
    }
    if (lanes_.lane_rows_m() > 0)   /* tp8 loop D47b */
        RAD_INFO("two-node pipeline: a decode lane's rows (RADIANCE_PP_LANE_ROWS=%lld, tp8 loop D47b) turned away %lld lends over the run",
                 (long long)lanes_.lane_rows_m(), (long long)lanes_.lane_rows_kept());
    if (lanes_.bg_lane() >= 0 && (lanes_.bgn_seen() || std::getenv("RADIANCE_PP_BGN_TEST_LINE")))   /* tp8 loop D137 (lever BGN) */
        RAD_INFO("%s", bgn_text(lanes_, "over the run").c_str());
    if (lanes_.bg_lane() >= 0)
        RAD_INFO("two-node pipeline: BG lane(s) from %d (RADIANCE_PP_BG_LANE, tp8 dev M8): %lld newcomers lent whole beside decode "
                 "rows (%lld rows; %lld of them in two pieces on the 512 grid, RADIANCE_PP_BG_SPLIT / pp_bg_split; %lld whole for want "
                 "of two lanes' room, %lld for a busy BG lane under pp_bg_split 2); kept home: a prefix restore %lld, the BG lanes' room "
                 "%lld, not a planner %lld; drafter ranges opened by a lent piece's commit %lld (on, tp8 loop F22)%s%s%s%s%s", lanes_.bg_lane(),
                 (long long)c.bg, (long long)c.bg_rows, (long long)c.bg_split, (long long)c.bg_skip[LaneSet::kBgSplitRoom],
                 (long long)c.bg_skip[LaneSet::kBgSplitBusy],
                 (long long)c.bg_skip[LaneSet::kBgRestore], (long long)c.bg_skip[LaneSet::kBgRoom],
                 (long long)c.bg_skip[LaneSet::kBgOrder], (long long)c.bg_floor,
                 lanes_.bg_hold_ms() > 0
                     ? fmt("; held for the BG lanes' room (RADIANCE_PP_BG_HOLD_MS=%lld, tp8 dev D11): %lld newcomers over %lld "
                           "steps, %lld then lent to a BG lane, %lld ran at home after the hold ran out, held %.1f ms each on "
                           "average (the longest %.1f)", (long long)lanes_.bg_hold_ms(), (long long)c.hold_reqs,
                           (long long)c.hold_steps, (long long)c.hold_lent, (long long)c.hold_home,
                           c.hold_lent + c.hold_home > 0 ? (double)c.hold_us / 1000.0 / (double)(c.hold_lent + c.hold_home) : 0.0,
                           (double)c.hold_max_us / 1000.0).c_str()
                     : "",
                 lanes_.bg_rows(cfg_.max_seqs) < cfg_.max_seqs
                     ? fmt("; a BG lane's %lld-row slab turned away %lld lends (RADIANCE_PP_BG_ROWS, tp8 loop D47)",
                           (long long)lanes_.bg_rows(cfg_.max_seqs), (long long)lanes_.bg_rows_kept()).c_str()
                     : "",
                 c.long_bg || c.long_held || c.long_home
                     ? fmt("; lever LBG (fn4 pp_long_bg %d now, tp8 loop P59b): %lld pieces of long prompts beside decode rows lent to idle "
                           "BG lanes (%lld rows), %lld plans held for a BG lane, %lld MIXED chunks left at home (no idle BG lane, nothing "
                           "in flight)%s%s", fn4::pp_long_bg(), (long long)c.long_bg, (long long)c.long_bg_rows, (long long)c.long_held,
                           (long long)c.long_home,
                           c.lbt_planned > 0
                               ? fmt("; LBT (+ 16, tp8 loop R79): %lld chunks planned through a decode lane's prefill hold for the idle BG "
                                     "lanes, %lld of them lent %lld pieces (%lld rows), %lld lent nothing (dropped, never home)",
                                     (long long)c.lbt_planned, (long long)c.lbt_lent, (long long)c.lbt_pieces, (long long)c.lbt_rows,
                                     (long long)c.lbt_none).c_str()
                               : "",
                           fn4::long_bg_lbw(fn4::pp_long_bg()) || c.lbw_pieces > 0
                               ? fmt("; LBW (+ 64, tp8 loop P79b): %lld of the pieces the span piece an idle engine plans (%lld rows, %lld of "
                                     "them wider than the shared budget)", (long long)c.lbw_pieces, (long long)c.lbw_rows,
                                     (long long)c.lbw_wide).c_str()
                               : "").c_str()
                     : "",
                 fn4::pp_bg_restore() > 0 || c.rbg_whole || c.rbg_long
                     ? fmt("; lever RBG (fn4 pp_bg_restore %d now, tp8 loop P67): %lld follow-up turns' rests lent whole WITH their snapshot "
                           "restore, %lld first pieces of longer rests with it (LBG); their pieces committed %lld, taken back by a failed build "
                           "%lld, snapshots pinned now %lld", fn4::pp_bg_restore(), (long long)c.rbg_whole, (long long)c.rbg_long,
                           (long long)c.rbg_done, (long long)c.rbg_back,
                           (long long)(c.rbg_whole + c.rbg_long - c.rbg_done - c.rbg_back)).c_str()
                     : "",
                 fn4::pp_bg_restore() >= 2 || c.rbh_held || c.rbh_pins
                     ? fmt("; lever RBH (pp_bg_restore 2, tp8 loop P77): %lld plans a restore entry was held for a BG lane, held restores "
                           "then lent %lld / run home %lld, the hold's pins taken %lld / released %lld (held now %lld)", (long long)c.rbh_held,
                           (long long)c.rbh_lent, (long long)c.rbh_home, (long long)c.rbh_pins, (long long)c.rbh_unpins,
                           (long long)(c.rbh_pins - c.rbh_unpins)).c_str()
                     : "");
    if (fn4::pp_wait_steal() > 0 || c.wst || c.wst_bound || c.wst_card || c.wsl_bound)   /* tp8 loop P65 */
        RAD_INFO("two-node pipeline: lever WST (fn4 pp_wait_steal %d now, tp8 loop P65): %lld waiting requests a decode lane's plan took "
                 "from another decode lane's queue; takes refused: %lld for the lanes' live-count bound, %lld for want of a free card%s%s",
                 fn4::pp_wait_steal(), (long long)c.wst, (long long)c.wst_bound, (long long)c.wst_card,
                 (fn4::pp_wait_steal() & 512) || c.wsl_bound
                     ? fmt(", %lld for lever WSL's load bound (+ 512, tp8 loop P80: min(D, (a + b) / 4))", (long long)c.wsl_bound).c_str()
                     : "",
                 (fn4::pp_wait_steal() & 256) || c.wst_held || c.wst_held_hold
                     ? fmt("; lever WSH (+ 256, tp8 loop P76): %lld of the takes out of their lane's --prefill-interleave hold, %lld "
                           "held-only requests left for the taking lane's own hold", (long long)c.wst_held, (long long)c.wst_held_hold).c_str()
                     : "");
    if (fn4::long_bg_lba_rows(fn4::pp_long_bg()) > 0 || c.lba_plans || c.lba_asked)   /* tp8 loop P86 */
        RAD_INFO("two-node pipeline: lever LBA (fn4 pp_long_bg %d now = rests of <= %d rows, tp8 loop P86): %lld plans ran LBG's walk before "
                 "the admission walk and took %lld rows out (%lld chunks lent, %lld held); %lld asks past a head refused for budget admitted "
                 "%lld whole rests (%lld rows), refused %lld as not a whole rest of <= 256 x k rows (not asked again), %lld for room / the "
                 "pool / a card", fn4::pp_long_bg(), fn4::long_bg_lba_rows(fn4::pp_long_bg()), (long long)c.lba_plans,
                 (long long)c.lba_rows, (long long)c.lba_lent, (long long)c.lba_held, (long long)c.lba_asked, (long long)c.lba_adm,
                 (long long)c.lba_rows_adm, (long long)c.lba_no, (long long)c.lba_room);
    {   /* tp8 loop D127 (lever LBL, fn4 pp_lbp + 4): its line once on or once it acted; RADIANCE_PP_LBL_TEST_LINE=1 (host tests) prints it
         * with LBL off too, so a control arm shows its last chunks planned home beside decode rows */
        static const bool test_line = [] {
            const char* e = std::getenv("RADIANCE_PP_LBL_TEST_LINE");
            return e && e[0] == '1' && !e[1];
        }();
        if (fn4::lbp_lbl(fn4::pp_lbp()) || c.lbl[LaneSet::kLblLent] || c.lbl[LaneSet::kLblHeld] || test_line)
            RAD_INFO("two-node pipeline: lever LBL (fn4 pp_lbp %d now, + 4 = on, tp8 loop D127): last chunks of prompts with LBG pieces in "
                     "flight -- %lld plans lent them through LBG's walk (%lld of them the first-token piece), %lld plans held one for an "
                     "idle BG lane, %lld planned home beside decode rows (a MIXED last chunk: LBL off); with nothing of it in flight "
                     "(M8's turn, LBL or not): %lld lent whole, %lld kept home beside decode rows (no BG lane's room)", fn4::pp_lbp(),
                     (long long)c.lbl[LaneSet::kLblLent], (long long)c.lbl[LaneSet::kLblTok], (long long)c.lbl[LaneSet::kLblHeld],
                     (long long)c.lbl[LaneSet::kLblHome], (long long)c.lbl[LaneSet::kLblM8], (long long)c.lbl[LaneSet::kLblIdleHome]);
        /* tp8 loop D129 (lever CRL, fn4 pp_long_bg + 8192): cone replays' chunks beside decode rows -- lent as LBG pieces, held for a BG
         * lane, or run home (RADIANCE_PP_CRL_LINE=1: the line with CRL off too, so a control arm shows its replay chunks run home) */
        static const bool crl_line = [] {
            const char* e = std::getenv("RADIANCE_PP_CRL_LINE");
            return e && e[0] == '1' && !e[1];
        }();
        if (fn4::long_bg_crl(fn4::pp_long_bg()) || c.crl[LaneSet::kCrlPieces] || c.crl[LaneSet::kCrlHeld] || crl_line)
            RAD_INFO("two-node pipeline: lever CRL (fn4 pp_long_bg %d now, + 8192 = on, tp8 loop D129): cone replays' chunks beside decode "
                     "rows -- %lld replay pieces (%lld rows) lent to idle BG lanes through LBG's walk (+ %lld pieces of the same walks past "
                     "the replay's end), %lld plans held one for an idle BG lane, %lld plans ran one home beside decode rows",
                     fn4::pp_long_bg(), (long long)c.crl[LaneSet::kCrlPieces], (long long)c.crl[LaneSet::kCrlRows],
                     (long long)c.crl[LaneSet::kCrlAfter], (long long)c.crl[LaneSet::kCrlHeld], (long long)c.crl[LaneSet::kCrlHome]);
    }
    /* tp8 loop P107: LBG / RBH time-hold episodes (first hold to lend / home), the longest, those past twice the bound; holds re-armed
     * in the plan their bound ran out in (lever LBA's second walk: today's form) and expiries that stood (HXP, pp_long_bg + 4096) */
    if (fn4::long_bg_hxp(fn4::pp_long_bg()) || c.hold_ep_lent || c.hold_ep_home || c.hxp_rearm || c.hxp_stood)
        RAD_INFO("two-node pipeline: tp8 loop P107 (fn4 pp_long_bg %d now, HXP %s; bound %lld ms): %lld time-hold episodes (LBG / RBH, "
                 "first hold to lend / home) ended lent %lld / home %lld, mean %.1f ms, the longest %.1f ms, %lld longer than twice the "
                 "bound; %lld holds re-armed in the plan their bound ran out in, %lld expiries stood for their plan; while episodes were "
                 "open their chunks went through no LBG walk and were not planned in %lld plans (an SRB sit-out %lld, the lane's "
                 "--prefill-interleave hold %lld, not planned otherwise %lld), of them in the episodes past twice the bound %lld / %lld / "
                 "%lld, whose longest gap between two LBG walks was %.1f ms",
                 fn4::pp_long_bg(), fn4::long_bg_hxp(fn4::pp_long_bg()) ? "on" : "off", (long long)lanes_.long_hold_ms(),
                 (long long)(c.hold_ep_lent + c.hold_ep_home), (long long)c.hold_ep_lent, (long long)c.hold_ep_home,
                 c.hold_ep_lent + c.hold_ep_home > 0 ? (double)c.hold_ep_us / 1000.0 / (double)(c.hold_ep_lent + c.hold_ep_home) : 0.0,
                 (double)c.hold_ep_max_us / 1000.0, (long long)c.hold_ep_past, (long long)c.hxp_rearm, (long long)c.hxp_stood,
                 (long long)(c.hold_ep_unw[0] + c.hold_ep_unw[1] + c.hold_ep_unw[2]), (long long)c.hold_ep_unw[0],
                 (long long)c.hold_ep_unw[1], (long long)c.hold_ep_unw[2], (long long)c.hold_ep_past_unw[0],
                 (long long)c.hold_ep_past_unw[1], (long long)c.hold_ep_past_unw[2], (double)c.hold_ep_past_gap_us / 1000.0);
    /* tp8 loop P107b (lever HRB, fn4 pp_long_bg + 32768 held / + 65536 lent): plans whose early LBA walk gave the held / lent chunks' rows
     * back to the step's budget, the rows, and what those plans admitted (the line once HRB is on or acted) */
    if (fn4::long_bg_hrb(fn4::pp_long_bg()) || c.hrb_plans)
        RAD_INFO("two-node pipeline: tp8 loop P107b (fn4 pp_long_bg %d now, HRB held %s / lent %s): %lld plans gave %lld rows back to "
                 "the step's budget (%lld of chunks held for a BG lane, %lld of chunks lent to one); %lld of those plans admitted %lld "
                 "request(s); HRW (+ 131072, tp8 loop P107c) %s: %lld plans re-walked the running prompts the running walk did not reach, "
                 "planning %lld chunk(s) (%lld rows)", fn4::pp_long_bg(), (fn4::long_bg_hrb(fn4::pp_long_bg()) & 1) ? "on" : "off",
                 (fn4::long_bg_hrb(fn4::pp_long_bg()) & 2) ? "on" : "off", (long long)c.hrb_plans,
                 (long long)(c.hrb_rows_held + c.hrb_rows_lent), (long long)c.hrb_rows_held, (long long)c.hrb_rows_lent,
                 (long long)c.hrb_adm_plans, (long long)c.hrb_adm, fn4::long_bg_hrw(fn4::pp_long_bg()) ? "on" : "off",
                 (long long)c.hrw_plans, (long long)c.hrw_chunks, (long long)c.hrw_rows);
    if (fn4::pp_snap_head() > 0 || snap_head_saves_ > 0)   /* tp8 loop P70 */
        RAD_INFO("two-node pipeline: lever SNH (fn4 pp_snap_head %d now, tp8 loop P70): %lld follow-up turns' snapshots saved by node "
                 "part -- head-layer rows [0, %d) behind the head, the rest behind the tail -- so the chunk after each was lent before the "
                 "commit", fn4::pp_snap_head(), (long long)snap_head_saves_, cfg_.pp_cut_h);
}

int Engine::step_loop_lanes() {
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("step loop: could not bind rank 0's device");
    StepOut so;
    int idle = 0;
    std::vector<uint64_t> cancel;
    /* As step_loop for a pipeline node: no step issued ahead (see the head comment). */
    pipelining_ = false;
    early_ids_ = !cfg_.kld() && !embedding_;
    dbg_inf_init();   /* tp8 loop P97 round 91 (RADIANCE_DEBUG_PP_INFLIGHT, debug; unset: nothing) */
    if (tree_) {
        RAD_ERR("speculation: drafter '%s' proposes trees, which are verified only on steps issued ahead; a "
                "two-node pipeline issues none", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    if (ctxs_.ready && ctxs_.on && ctxs_.lanes <= 1) {
        RAD_WARN("two-node pipeline with %d lanes: the depth-0 context skip (draft_ctxskip) keeps consecutive "
                 "steps' rows in one ring; lanes interleave their steps, so it is off", n_lanes_);
        ctxs_.on = 0;
    }
    const bool t_on = (int)log_level() >= (int)Log::Debug;
    {   /* tp8 loop D88: RADIANCE_LOG_STEP_HOST=<ms> under lanes -- a 'lane-step-host' line for every lane step whose scheduler
         * step() took at least <ms> (0: every one): the scheduler's split (lock, admission walk, restores, evictions by site) and
         * lever AGR's counts. The engine's phases interleave the lanes, so they are not split here (step_loop's line has them). */
        const char* e = std::getenv("RADIANCE_LOG_STEP_HOST");
        step_host_ms_ = e ? std::max(0.0, std::atof(e)) : -1;
        if (step_host_ms_ >= 0)
            RAD_INFO("RADIANCE_LOG_STEP_HOST=%g (tp8 loop D88, qfn-on-ds Q92's timer under lanes): a 'lane-step-host' line for every lane "
                     "step whose plan took at least %g ms -- the scheduler's lock / admission walk / restores / evictions by site, AGR's "
                     "counts", step_host_ms_, step_host_ms_);
    }
    /* tp8 dev 1b: RADIANCE_PP_TAIL_AHEAD=1 (both nodes; the follower does nothing with it) -- the next lane's model part
     * goes out before this lane's collect, so the leader's cards run it while the host commits, plans and ships. Only
     * where the leader's head part issues no work the follower waits on (RADIANCE_PP_FOLLOWER_EMBED=1 at W(0, t)):
     * otherwise the next head would queue behind both tails and the follower would start it late. */
    tail_ahead_ = false;
    tail_ahead_n_ = 0;
    if (const char* ta = std::getenv("RADIANCE_PP_TAIL_AHEAD"); ta && !std::strcmp(ta, "1")) {
        const char* fe = std::getenv("RADIANCE_PP_FOLLOWER_EMBED");
        const bool fe_on = fe && !std::strcmp(fe, "1") && cfg_.pp_cut_h == 0;
        tail_ahead_ = fe_on && !embedding_;
        if (tail_ahead_ && ti_capable_)
            RAD_INFO("two-node pipeline: RADIANCE_PP_TAIL_AHEAD=1 with lever TI on this node -- a step that saves a snapshot "
                     "inside its chunk keeps its model part with its sampler (tp8 loop FINDINGS F43)");
        RAD_INFO("two-node pipeline: RADIANCE_PP_TAIL_AHEAD=1 %s", tail_ahead_
                     ? "-- a lane step's model part is issued while the lane before it is collected and committed; its "
                       "sampler and drafter after that commit (tp8 dev 1b)"
                     : "is not taken: it needs RADIANCE_PP_FOLLOWER_EMBED=1 at a cut W(0, t) (the leader's head part then "
                       "issues nothing the follower waits on)");
    }
    /* tp8 dev D7: RADIANCE_PP_DECODE_FIRST=1 (both nodes; the follower does nothing with it) -- in each planning round the
     * lanes with only decode rows to plan go before those with prompt rows (LaneSet::prefill_pending), round-robin kept
     * within each group: a decode lane's step then runs on the follower ahead of a newcomer's long MIXED pass and its tail on
     * the leader while the follower runs that pass, instead of queueing behind it on both nodes (PROFILE 20:58). Only the
     * order of the heads changes: step composition and step numbers, not a row's bytes; a lender still lends to the lanes
     * that plan right behind it. */
    bool decode_first = false;
    if (const char* df = std::getenv("RADIANCE_PP_DECODE_FIRST"); df && !std::strcmp(df, "1")) {
        decode_first = true;
        RAD_INFO("two-node pipeline: RADIANCE_PP_DECODE_FIRST=1 -- each round plans the lanes with decode rows alone before "
                 "those with prompt rows to plan (tp8 dev D7)");
    }
    int64_t reordered = 0, held = 0;
    /* tp8 dev M4: RADIANCE_PP_READY_FIRST=1 (both nodes; the follower does nothing with it; not with TAIL_AHEAD) -- when the
     * oldest lane step in flight is a long pass (>= RADIANCE_PP_SEG_ROWS rows, default 512) whose X2 has not landed, the
     * tail of a later lane step whose X2 has landed goes first (a decode step of its own sequences: its rows read only
     * committed KV, none the long pass writes); the host waits for the first X2 to land instead of queueing the long pass's
     * tail on the stream, where every other lane's tail would wait behind it. With the follower's segments (the follower
     * runs other lanes' passes between the long pass's segments) the other lanes' steps then complete during the long
     * pass. Only the order of the tails changes, never a step's composition. */
    bool ready_first = false;
    int64_t rf_rows = 512, rf_taken = 0, rf_waits = 0;
    if (const char* v = std::getenv("RADIANCE_PP_SEG_ROWS"); v && *v) rf_rows = std::max<int64_t>(1, std::atoll(v));
    if (const char* rf = std::getenv("RADIANCE_PP_READY_FIRST"); rf && !std::strcmp(rf, "1")) {
        ready_first = !tail_ahead_;
        RAD_INFO("two-node pipeline: RADIANCE_PP_READY_FIRST=1 %s", ready_first
                     ? fmt("-- a later lane step's tail goes before a pass of >= %lld rows whose X2 has not landed (tp8 dev "
                           "M4)", (long long)rf_rows).c_str()
                     : "is not taken with RADIANCE_PP_TAIL_AHEAD=1");
    }
    /* tp8 dev D10 (RADIANCE_PP_ISSUE_AHEAD=1, both nodes; not with TAIL_AHEAD, not with FOLLOWER_EMBED): an undrafted lane's
     * next DECODE step is planned and its head part released BEFORE this step's collect -- one machine's issue-ahead
     * (Scheduler::step_next: every row one position on, the card's ADV_TRUNK writing its token ids behind this step's
     * sampler), the frame shipped at once -- so the lane chain is the cards' (sampler -> the head part -> X1 -> the follower's
     * pass, which waits on its card for X1) and not the leader's host path (collect, commit, plan, build, ship) nor the
     * follower's start on the frame (PROFILE 20:58: ~2.2 ms of each node's ~2.7 ms idle a 19.0 ms lane step at c32). Only
     * where the follower reads no token id: the follower refuses the switch where its pass does (deepseek41's Engram layers,
     * its own embedding). Taken per tail only for a lane step of decode rows alone, none drafted, nothing lent to or from its
     * lane, its drafter proposing nothing, no KV-copy check due; else the step after it is planned after the commit, as before.
     * Only the order of issue changes, never a row's step: the step issued ahead is the one step() would plan there. */
    bool ia = false;
    int64_t ia_n = 0, ia_skip = 0;
    /* tp8 dev D10 round 2: why a tail went without (loop RESULTS lq60: 1,122 ahead vs 1,732 without at W(15,35)), so the next
     * round knows which rule costs the most -- 0 KV check due, 1 a BG lane, 2 lent pieces waiting in its inbox, 3 not a decode
     * step (MIXED / prefill), 4 its drafter proposing (block / serial rows this cycle), 5 a row lent / prefill / drafted / not
     * producing, 6 Scheduler::step_next declined (a request waiting to be admitted, a row ending, the pool, the hybrid) */
    enum { kIaKv, kIaBg, kIaInbox, kIaPhase, kIaDraft, kIaRow, kIaNext, kIaWhy };
    int64_t ia_why[kIaWhy] = {};
    uint64_t ia_line_ns = 0;
    uint64_t sai_line_ns = 0;   /* tp8 loop D91: the SAI line's last (once a minute) */
    if (const char* v = std::getenv("RADIANCE_PP_ISSUE_AHEAD"); v && !std::strcmp(v, "1")) {
        const char* fe = std::getenv("RADIANCE_PP_FOLLOWER_EMBED");
        const bool fe_on = fe && !std::strcmp(fe, "1");
        /* tp8 dev D10 round 2: beside the follower's own embedding when the plugin's X1 carries the step's token ids (the
         * leader's card's, sent by the head part after ADV_TRUNK) and the follower takes them before its lookup */
        const bool ids = pp_x1_ids();
        ia = !tail_ahead_ && (!fe_on || ids) && !embedding_;
        RAD_INFO("two-node pipeline: RADIANCE_PP_ISSUE_AHEAD=1 %s%s", ia
                     ? "-- an undrafted decode lane's next step is planned, its head part released and its frame shipped before "
                       "this step's collect (tp8 dev D10)"
                     : fe_on && !ids ? "is not taken with RADIANCE_PP_FOLLOWER_EMBED=1 (the follower would embed token ids it "
                                       "does not have yet)"
                                     : "is not taken with RADIANCE_PP_TAIL_AHEAD=1",
                 ia && ids ? "; X1 carries the step's token ids, which the follower takes before it reads any (round 2)" : "");
    }
    /* tp8 loop D80 (RADIANCE_PP_POST_AHEAD=1, the leader): a DRAFTED decode lane's next step is planned right after its commit,
     * its head released and its frame shipped while the card still runs the step's drafter passes (lane_tail_finish), instead
     * of after the host's wait for them (lq248-ms12: the drafter's end -> its next head issued 0.43-0.45 ms p50, the leader card
     * idle 462-513 us a chain in the clean stretches). It rides D10's machinery (ADV_TRUNK writes the token ids on the card,
     * X1 carries them to the follower): RADIANCE_PP_ISSUE_AHEAD=1 on both nodes is required; unset = the program before. */
    bool post_ahead = false, post_away = false;
    if (const char* v = std::getenv("RADIANCE_PP_POST_AHEAD"); v && *v && std::strcmp(v, "0") != 0) {
        if (std::strcmp(v, "1") != 0 && std::strcmp(v, "2") != 0) {
            RAD_ERR("two-node pipeline: RADIANCE_PP_POST_AHEAD=%s: only 1 (tp8 loop D80), 2 (+ D80c) or 0", v);
            return fail_loop(RAD_E_INVAL);
        }
        /* the follower already refused RADIANCE_PP_ISSUE_AHEAD=1 where its pass reads token ids X1 does not carry */
        post_ahead = ia;
        /* tp8 loop D80c (=2): also a lane whose other running requests are all away -- a newcomer lent whole to a BG lane with
         * its first token's piece (Scheduler::set_post_away) -- plans its decoding sequences' next step after the commit */
        post_away = post_ahead && v[0] == '2';
        for (int l = 0; l < lanes_.n(); ++l)
            if (Scheduler* ls = lanes_.lane(l)) ls->set_post_away(post_away);
        if (post_away)
            RAD_INFO("two-node pipeline: RADIANCE_PP_POST_AHEAD=2 -- D80 (below) and also beside a newcomer AWAY on another lane (lent "
                     "whole with its first token's piece): the lane's decoding sequences' next step is planned after the commit, the "
                     "newcomer joins at the step after (tp8 loop D80c)");
        RAD_INFO("two-node pipeline: RADIANCE_PP_POST_AHEAD=1 %s", post_ahead
                     ? (pp_x1_ids() ? "-- a drafted decode lane's next step is planned after its commit, its head released and its "
                                      "frame shipped while the card runs the step's drafter passes (tp8 loop D80; X1 carries the "
                                      "step's token ids)"
                                    : "-- a drafted decode lane's next step is planned after its commit, its head released and its "
                                      "frame shipped while the card runs the step's drafter passes (tp8 loop D80; the follower reads "
                                      "no token id)")
                     : "is not taken: it needs RADIANCE_PP_ISSUE_AHEAD=1 taken on this node (tp8 loop D80)");
    }
    int64_t post_skip[3] = {};   /* tp8 loop D80: why the loop did not ask -- KV check due / a BG or relay lane / not a decode lane step */
    auto post_line = [&](const char* when) {
        RAD_INFO("two-node pipeline: %lld lane steps' heads issued in their lane's drafter wait after the commit (RADIANCE_PP_POST_AHEAD=1, "
                 "tp8 loop D80)%s, %.3f ms ahead of the drafter's end on average -- without: a confidence gate cut %lld, no block "
                 "drafter cycle %lld, ids not read early %lld, step_next_post declined %lld; not asked: KV check due %lld, a BG / relay "
                 "lane %lld, a lent / MIXED / prefill step or inbox %lld", (long long)pp_post_n_, when,
                 pp_post_n_ ? pp_post_lead_ms_ / (double)pp_post_n_ : 0.0, (long long)pp_post_why_[kPostConf],
                 (long long)pp_post_why_[kPostDraft], (long long)pp_post_why_[kPostEarly], (long long)pp_post_why_[kPostNext],
                 (long long)post_skip[0], (long long)post_skip[1], (long long)post_skip[2]);
        /* tp8 loop D80c: step_next_post's declines by why, every lane's (Scheduler::kPostNo*), and the steps planned beside an away
         * newcomer (RADIANCE_PP_POST_AHEAD=2 only) */
        int64_t pw[Scheduler::kPostNoN] = {}, pa = 0;
        for (int l = 0; l < lanes_.n(); ++l)
            if (const Scheduler* ls = lanes_.lane(l)) {
                for (int k = 0; k < Scheduler::kPostNoN; ++k) pw[k] += ls->post_why_n(k);
                pa += ls->post_away_n();
            }
        RAD_INFO("two-node pipeline: step_next_post declined by why (tp8 loop D80c)%s -- just committed state %lld, a request waiting / "
                 "a held prompt %lld, a newcomer away on another lane %lld (planned beside one at RADIANCE_PP_POST_AHEAD=2: %lld), "
                 "another request outside the step %lld, a hybrid lookup %lld, a row not decoding / lent / ended %lld, a PRD replay %lld, "
                 "KV / context / build %lld", when, (long long)pw[Scheduler::kPostNoState], (long long)pw[Scheduler::kPostNoQueue],
                 (long long)pw[Scheduler::kPostNoAway], (long long)pa, (long long)pw[Scheduler::kPostNoOther],
                 (long long)pw[Scheduler::kPostNoHybrid], (long long)pw[Scheduler::kPostNoEntry], (long long)pw[Scheduler::kPostNoReplay],
                 (long long)pw[Scheduler::kPostNoKv]);
    };
    /* tp8 dev M9 (RADIANCE_PP_LEAD_SEG=k, the leader; the plugin reads k and declares the boundaries; with RADIANCE_PP_BG_LANE,
     * not with TAIL_AHEAD): a BG lane's step of >= RADIANCE_PP_SEG_ROWS rows runs its leader parts in layer segments -- the
     * head [0, h) and the tail [t, n) at the boundaries the plugin declared on this node -- and between two of them the loop
     * plans, heads and tails the other lanes (a tail once its X2 has landed: a decode step of its own sequences, or the oldest
     * step in flight), so a newcomer's leader part no longer holds every decode part on the leader's stream behind it (loop
     * FINDINGS F28: the follower then waits for X1, the stall line names the BG step). The next segment goes out once the
     * last one ran on rank 0's card; the frame goes to the follower with the head's last segment. One BG step in segments at a
     * time (the boundary ring buffer is one a rank). Only the order of issue changes, never a step's composition: a segment
     * boundary saves and restores the pass's live set on each rank, as the follower's do (tp8 dev M4). */
    /* kLsHeadShip (tp8 loop P27, RADIANCE_PP_LEAD_SEG_SHIP=1): the head's last segment is issued, its frame still held until
     * that segment has run on rank 0's card (lship_ev[lane]); then kLsHeadDone */
    enum { kLsNone = 0, kLsHead, kLsHeadDone, kLsTail, kLsHeadShip };
    struct LSeg {
        int st = kLsNone; const RadBatch* b = nullptr; std::vector<std::pair<int, int>> parts; size_t k = 0; bool mixed = false;
        uint64_t ship_ns = 0;       /* P27: the last head segment's issue */
        /* tp8 loop D32: the step's pp_lead_seg form / stride at its plan; whole_tail: its tail runs whole (no tail boundary
         * kept, or form 2 found no decode lane busy when its X2 landed) */
        int form = 1, stride = 1;
        bool whole_tail = false;
        int band = 0;               /* tp8 loop D36: the step's band k (its head's last segment ends at h + k), 0 none */
        int lflags = 0;             /* tp8 loop D40: RAD_PP_LSEG_SP on its head segments (pp_lead_seg + 512) */
        int ring = 0;               /* tp8 loop D32: the plugin's boundary ring the step's segments use (its lane % rings) */
        int tband = 0;              /* tp8 loop D64: the step's tail band j (its tail starts at t - j), 0 none */
        int64_t ship_s0 = 0, ship_s1 = 0;   /* P27: frames shipped by then since the first segment / at the last one's issue */
        /* tp8 loop D95 (lever LSO, pp_lead_seg + 524288): the step carries a piece of a longer prompt and runs in segments under
         * LSO's two order rules (a later head of one of its requests flushes its head segments; its tail starts after every older
         * step of one of its requests had its tail taken) */
        bool lso = false;
        bool lso_held = false;      /* tp8 loop D95: its tail start was held once by rule 2 (counted once) */
    };
    std::vector<LSeg> lsg((size_t)n_lanes_);
    std::vector<int32_t> lseg_hb, lseg_tb;
    bool lseg = false;
    int64_t lseg_steps = 0, lseg_parts = 0, lseg_between = 0, lseg_polls = 0, lseg_inside = 0, lseg_msteps = 0;
    /* tp8 dev M9b (RADIANCE_PP_LEAD_SEG_MIXED=1, with LEAD_SEG): a decode lane's MIXED newcomer step (a newcomer kept home while the
     * BG lane is busy) runs its leader parts in segments too, when it carries and lends no piece; at most one pass holds the
     * plugin's boundary ring (its head or tail segments in flight) at a time -- a step that finds it held runs that part whole */
    bool lseg_mixed = false;
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_MIXED"); v && !std::strcmp(v, "1")) lseg_mixed = true;
    /* host tests (RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS): a BG segment goes out no sooner than this after the last one, so the
     * other lanes' tails find their place between them on a backend whose launches finish at issue */
    uint64_t lseg_wait_ns = 0, lseg_last_ns = 0;
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_TEST_WAIT_MS"); v && *v)
        lseg_wait_ns = (uint64_t)std::max<int64_t>(0, std::atoll(v)) * 1000000ull;
    /* rank 0's events after a pass's segments, two in turn; RADIANCE_PP_LEAD_SEG_AHEAD=1 (default 0): a segment goes out once
     * the one before the last ran (one queued behind the running one, as the follower's SEG_AHEAD), so a newcomer's leader part
     * does not wait for the host between its segments; 0: once the last one ran */
    /* tp8 loop D32: two a lane (with RADIANCE_PP_LEAD_SEG_RINGS=2 two BG steps run their segments at once, each in turn on its own) */
    std::vector<RadEvent> lseg_ev((size_t)n_lanes_ * 2, nullptr);
    struct EvReset { std::vector<RadEvent>* v; ~EvReset() { for (RadEvent e : *v) if (e) rad_event_destroy(e); } } lseg_ev_reset{ &lseg_ev };
    auto lev = [&](int l, int64_t k) -> RadEvent& { return lseg_ev[(size_t)l * 2 + (size_t)(k & 1)]; };
    int lseg_ahead = 0;
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_AHEAD"); v && !std::strcmp(v, "1")) lseg_ahead = 1;
    /* tp8 loop P27 (RADIANCE_PP_LEAD_SEG_SHIP=1, with LEAD_SEG; default 0 = the frame goes out with the last head segment's
     * issue, as M9 built it): the frame goes once that segment has RUN on rank 0's card -- its X1 is then sent, so the
     * follower's card does not sit in the BG pass's X1 receive (loop FINDINGS F47 item 4: p50 85-95 ms a BG newcomer, 4.5 % of
     * the c32 follower) while the leader finishes the head, and the decode frames issued between the head's segments reach
     * the follower ahead of it. Only when each frame goes changes, never a pass: the held frame is the one made at the first
     * segment (its release's PSK plan, clears, checkpoint words and switch table), as M9 holds it today between the first
     * and the last segment. Host tests: RADIANCE_PP_LEAD_SEG_SHIP_TEST_WAIT_MS holds it that long past the last issue too. */
    std::vector<RadEvent> lship_ev;
    struct EvVecReset { std::vector<RadEvent>* v; ~EvVecReset() { for (RadEvent e : *v) if (e) rad_event_destroy(e); } } lship_ev_reset{ &lship_ev };
    uint64_t lship_wait_ns = 0;
    int64_t lship_n = 0, lship_ahead = 0, lship_late = 0;
    uint64_t lship_ns_sum = 0, lship_ns_max = 0;
    lseg_ship_ = false;
    struct ShipReset { Engine* e; ~ShipReset() { e->lseg_ship_ = false; } } lship_reset{ this };
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG"); v && *v && std::atoi(v) > 0) {
        for (int32_t x : pp_segments()) {
            if (x > 0 && x < cfg_.pp_cut_h) lseg_hb.push_back(x);
            else if (x > cfg_.pp_cut_t && x < RAD_PP_SEG_END) lseg_tb.push_back(x);
        }
        lseg = lanes_.bg_lane() >= 0 && !tail_ahead_ && (!lseg_hb.empty() || !lseg_tb.empty());
        for (RadEvent& e : lseg_ev)
            if (lseg && rad_event_create(&e) < 0) {
                RAD_ERR("two-node pipeline: could not create the leader's segment event");
                return fail_loop(RAD_E_DEVICE);
            }
        if (const char* sv = std::getenv("RADIANCE_PP_LEAD_SEG_SHIP"); lseg && !lseg_hb.empty() && sv && !std::strcmp(sv, "1")) {
            lship_ev.assign((size_t)n_lanes_, nullptr);
            for (RadEvent& e : lship_ev)
                if (rad_event_create(&e) < 0) {
                    RAD_ERR("two-node pipeline: could not create the leader's ship events (RADIANCE_PP_LEAD_SEG_SHIP)");
                    return fail_loop(RAD_E_DEVICE);
                }
            lseg_ship_ = true;
            if (const char* w = std::getenv("RADIANCE_PP_LEAD_SEG_SHIP_TEST_WAIT_MS"); w && *w)
                lship_wait_ns = (uint64_t)std::max<int64_t>(0, std::atoll(w)) * 1000000ull;
        } else if (sv && !std::strcmp(sv, "1")) {
            RAD_WARN("two-node pipeline: RADIANCE_PP_LEAD_SEG_SHIP=1 is not taken: %s (tp8 loop P27)",
                     !lseg ? "it needs RADIANCE_PP_LEAD_SEG taken" : "no head boundary is declared on this node");
        }
        std::string hs, ts;
        for (int32_t x : lseg_hb) hs += fmt("%s%d", hs.empty() ? "" : ", ", (int)x);
        for (int32_t x : lseg_tb) ts += fmt("%s%d", ts.empty() ? "" : ", ", (int)x);
        if (lseg)
            RAD_INFO("two-node pipeline: RADIANCE_PP_LEAD_SEG=%s -- a BG lane's step%s of >= %lld rows runs its leader head in segments "
                     "at layers [%s] and its tail at [%s] of W(%d,%d), the other lanes' parts between them (tp8 dev M9)%s", v,
                     lseg_mixed ? " and a decode lane's MIXED newcomer step (RADIANCE_PP_LEAD_SEG_MIXED=1, M9b)" : "",
                     (long long)rf_rows, hs.empty() ? "none: whole" : hs.c_str(), ts.empty() ? "none: whole" : ts.c_str(),
                     cfg_.pp_cut_h, cfg_.pp_cut_t,
                     lseg_ahead ? "; a segment goes out once the one before the last ran (RADIANCE_PP_LEAD_SEG_AHEAD=1)" : "");
        if (lseg_ship_)
            RAD_INFO("two-node pipeline: RADIANCE_PP_LEAD_SEG_SHIP=1 -- a segmented head's frame goes to the follower once its last "
                     "segment has run on rank 0's card (its X1 sent), the frames issued meanwhile ahead of it (tp8 loop P27)%s",
                     lship_wait_ns ? fmt("; held >= %llu ms past the last issue (RADIANCE_PP_LEAD_SEG_SHIP_TEST_WAIT_MS)",
                                         (unsigned long long)(lship_wait_ns / 1000000ull)).c_str() : "");
        if (!lseg)
            RAD_WARN("two-node pipeline: RADIANCE_PP_LEAD_SEG=%s is not taken: %s (tp8 dev M9)", v,
                     lanes_.bg_lane() < 0 ? "it needs RADIANCE_PP_BG_LANE" : tail_ahead_ ? "not with RADIANCE_PP_TAIL_AHEAD=1"
                                                                                    : "the plugin declared no boundary on this node");
    }
    /* tp8 loop D32 (LSP, fn4 pp_lead_seg, the leader's; fn4_switch.h): form + 16 x stride -- 0 a BG step's leader parts whole
     * (BEST's program beside the declared boundaries), 1 M9 as built, 2 decode first; the start value RADIANCE_PP_LEAD_SEG_FORM
     * (default 1 = today's M9) where the boundaries were taken, else 0 (the switch then takes 0 only) */
    int lsp_start = 0;
    if (lseg) {
        lsp_start = 1;
        if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_FORM"); v && *v) {
            const int x = std::atoi(v);
            /* tp8 loop D36: + 256 = no band passes; D40: + 8 = the tail whole, + 512 = SP in the head's segments */
            /* tp8 loop D49b: + 1024 x N = segments only while the decode lanes' last steps decoded <= N sequences */
            /* tp8 loop F81: + 65536 = no position-order guard; D64: + 131072 = a tail band BG step's head in segments */
            /* tp8 loop D95: + 524288 = lever LSO (a long prompt's pieces in segments, in position order); + 1048576 = pieces only */
            if (x >= 0 && x <= 4194303 && (x & 7) <= 2) lsp_start = x;   /* tp8 loop D113: + 2097152 = lever DHA */
            else RAD_WARN("two-node pipeline: RADIANCE_PP_LEAD_SEG_FORM=%s is not taken: form + 8 x tail-whole + 16 x stride (+ 256, "
                          "+ 512, + 1024 x N, + 65536, + 131072, + 262144, + 524288, + 1048576, + 2097152), form 0 / 1 / 2 (tp8 loop D32 / D40 / D49b / "
                          "F81 / D64 / D95 / D113); 1 (M9 as built)", v);
        }
        RAD_INFO("two-node pipeline: fn4 pp_lead_seg starts at %d (form %d%s, stride %d%s%s; RADIANCE_PP_LEAD_SEG_FORM, tp8 loop D32): 0 "
                 "= a BG step's leader parts whole, 1 = M9 as built, 2 = decode first (a decode tail whose X2 landed and its lane's "
                 "next head go before the BG step's next segment, one segment in the stream, parts whole while no decode lane is "
                 "busy); + 8 = the tail whole (D40); + 16 x s = every s-th declared boundary; + 256 = no band passes (D36); + 512 = "
                 "the head's segments may run the plugin's SP plan (D40, RADIANCE_DS41_SPHC_LSEG=1); + 1024 x N = segments only while "
                 "the decode lanes' last steps decoded <= N sequences, the parts whole above (D49b); a step carrying a prompt entry "
                 "that is not a whole fresh prompt runs its parts whole (the position-order guard, F81; + 65536 = none); + 131072 = "
                 "a tail band BG step's head in these segments, its tail whole (D64; else such a step runs whole), + 262144 = its tail in "
                 "segments too, from t - j (D64b)%s%s", lsp_start,
                 lsp_start & 7, (lsp_start & 7) == 0 ? ": whole" : (lsp_start & 7) == 1 ? ": M9" : ": decode first",
                 std::max(1, (lsp_start >> 4) & 15), (lsp_start & 8) ? ", tail whole" : "", (lsp_start & 512) ? ", SP word" : "",
                 ((lsp_start >> 10) & 63) ? fmt("; starts with N = %d", (lsp_start >> 10) & 63).c_str() : "",
                 (lsp_start & 131072) ? "; starts with tail band heads in segments (D64)" : "");
        /* tp8 loop D95: lever LSO's own start line (the bit is read at each plan, so a later fn4 request turns it on too) */
        RAD_INFO("two-node pipeline: pp_lead_seg + 524288 = lever LSO (tp8 loop D95)%s -- a BG step whose prompt entries are pieces of "
                 "longer prompts (no snapshot restore, no cone replay) runs its leader parts in segments as a whole fresh prompt does, "
                 "in position order: a later head of one of its requests first issues its remaining head segments, and its tail starts "
                 "only after every older step in flight carrying one of its requests had its tail taken%s",
                 (lsp_start & 524288) ? ((lsp_start & 1048576) ? ": ON at start, pieces only (+ 1048576: whole fresh prompts' BG steps whole)"
                                                               : ": ON at start")
                                      : ": off at start",
                 lseg_ship_ ? "; NOT with RADIANCE_PP_LEAD_SEG_SHIP=1 (P27's held frames): the guard keeps such steps whole" : "");
    }
    fn4::lead_seg_register(lseg);
    auto lsp_now = [&]() {
        if (!lseg) return 0;
        const int v = fn4::get(fn4::kPpLeadSeg);
        return v < 0 ? lsp_start : v;   /* never requested: the start's */
    };
    /* the declared boundaries a stride keeps: every s-th */
    auto lsp_kept = [](const std::vector<int32_t>& bs, int stride) {
        std::vector<int32_t> o;
        int j = 0;
        for (int32_t x : bs)
            if (++j % std::max(1, stride) == 0) o.push_back(x);
        return o;
    };
    int64_t lsp_first = 0, lsp_whole = 0, lsp_wtail = 0;
    int64_t lsp_spseg = 0, lsp_tw8 = 0;   /* tp8 loop D40: head segments issued with the SP word; steps whose tail + 8 kept whole */
    int64_t lsp_load = 0;                 /* tp8 loop D49b: BG steps whose parts ran whole by + 1024 x N (decode load above N) */
    int64_t lsp_pos = 0;                  /* tp8 loop F81: steps whose parts ran whole by the position-order guard */
    int64_t lsp_tbh = 0;                  /* tp8 loop D64: tail band BG steps whose head ran in segments (+ 131072) */
    int64_t lsp_tbt = 0;                  /* tp8 loop D64b: ... whose tail ran in segments from t - j (+ 262144) */
    /* tp8 loop D95 (lever LSO, pp_lead_seg + 524288): steps carrying a piece of a longer prompt that the position-order guard let
     * into segments under LSO's rules, of them their head in segments; heads that flushed another step's head segments first (and
     * the segments so issued); tail starts held for an older step of one of their requests */
    int64_t lso_n = 0, lso_nh = 0, lso_fl = 0, lso_fsegs = 0, lso_tw = 0;
    int64_t lso_fresh = 0;   /* tp8 loop D95: BG steps of whole fresh prompts kept whole by + 1048576 (pieces only) */
    /* tp8 loop D113 (lever DHA, pp_lead_seg + 2097152): the planned steps whose heads wait, in plan order; the counts for its line */
    /* wait: the decode lanes' steps (lane, step) whose tails were ready when it was held -- it goes once each of them left the fifo (its
     * tail taken, the lane's next head issued at the round's top before this check); a step held only to keep plan order has none */
    struct DhaPend { int l; const RadBatch* b; uint64_t p0, p1; std::vector<size_t> inbox0; uint64_t t; std::vector<std::pair<int, int>> wait;
                     int rounds = 0, plans = 0; };   /* tp8 loop D120: the loop's rounds begun / the lane plans made while it was held */
    std::vector<DhaPend> dha_pend;
    int64_t dha_held = 0, dha_issued = 0, dha_bound_n = 0, dha_ahead = 0;
    /* tp8 loop D120: heads released inside their round, before a later lane's plan (at the bound / once the lanes they waited for planned) */
    int64_t dha_mid = 0, dha_mid_bound = 0, dha_s2 = 0;   /* dha_s2: at the bound while step 2 awaited a tail */
    double dha_s2_ms_max = 0;   /* tp8 loop D120: the longest step-2 collect (tail, commit, drafter) made while a head was held */
    int dha_plans_max = 0;      /* tp8 loop D120: the most lane plans a held head waited through */
    double dha_ms = 0, dha_ms_max = 0;
    bool dha_seen = false;
    uint64_t dha_bound_ns = 200ull * 1000000ull;   /* the longest a head waits (RADIANCE_PP_DHA_BOUND_MS, 1 .. 60000; host tests) */
    if (const char* v = std::getenv("RADIANCE_PP_DHA_BOUND_MS"); v && *v && std::atoi(v) > 0)
        dha_bound_ns = (uint64_t)std::min(60000, std::atoi(v)) * 1000000ull;
    /* tp8 loop D120 (host tests only): every lane plan made while a head is held sleeps this long first -- a slow plan (the AgentX
     * starts' admission walks / eviction rounds: lq330 x1d 0.26-1.80 s) without the cards */
    uint64_t dha_test_plan_us = 0;
    const bool dha_trace = std::getenv("RADIANCE_PP_DHA_TRACE") && std::atoi(std::getenv("RADIANCE_PP_DHA_TRACE")) > 0;   /* D120: a line a release */
    /* tp8 loop D120: RADIANCE_PP_DHA_ROUND_END=1 = D113 / D117's release points only (the round's end): the A/B control */
    const bool dha_round_end = std::getenv("RADIANCE_PP_DHA_ROUND_END") && std::atoi(std::getenv("RADIANCE_PP_DHA_ROUND_END")) > 0;
    if (const char* v = std::getenv("RADIANCE_PP_DHA_TEST_PLAN_MS"); v && *v && std::atoi(v) > 0)
        dha_test_plan_us = (uint64_t)std::min(10000, std::atoi(v)) * 1000ull;
    if (lseg)
        RAD_INFO("two-node pipeline: pp_lead_seg + 2097152 = lever DHA (tp8 loop D113)%s -- a BG step of >= %lld rows planned while decode "
                 "lanes' tails are ready (X2 landed) holds its head until each of those tails was taken (at most %.0f ms), so those lanes' next "
                 "heads go to rank 0's stream before it; the prompt-carrying steps planned behind it wait behind it, in plan order",
                 (lsp_start & 2097152) ? ": ON at start" : ": off at start", (long long)rf_rows, (double)dha_bound_ns / 1e6);
    if (pp_link_ && lanes_.bg_lane() >= 0)   /* tp8 loop D117: the same rule without the LSO ring */
        RAD_INFO("two-node pipeline: fn4 pp_dha = lever DHA without the LSO ring (tp8 loop D117)%s -- the rule of pp_lead_seg + 2097152 "
                 "(BG steps of >= %lld rows, at most %.0f ms), %s; 0 = today",
                 fn4::pp_dha() == 1 ? ": ON at start (RADIANCE_PP_DHA=1)" : ": off at start", (long long)rf_rows, (double)dha_bound_ns / 1e6,
                 lseg ? "beside RADIANCE_PP_LEAD_SEG (either switch turns it on)" : "without RADIANCE_PP_LEAD_SEG (no segment ring on this node)");
    /* tp8 loop D95: the requests of the prompt entries (StepEntry::seq) of each lane's step in flight, set at its head in the planning
     * loop, cleared when its tail is taken -- what LSO's two rules compare (empty for a decode-only step) */
    std::vector<std::vector<uint64_t>> lso_seqs((size_t)n_lanes_);
    /* host tests only (RADIANCE_PP_LSO_TEST_RULES=m): bit 1 drops rule 1, bit 2 rule 2 -- the mutants pp_e2e d95 runs beside LSO */
    int lso_mut = 0;
    if (const char* v = std::getenv("RADIANCE_PP_LSO_TEST_RULES"); v && *v) {
        lso_mut = std::atoi(v) & 3;
        RAD_WARN("two-node pipeline: RADIANCE_PP_LSO_TEST_RULES=%d -- lever LSO WITHOUT its rule%s %s (a host test's mutant; never on cards)",
                 lso_mut, lso_mut == 3 ? "s" : "", lso_mut == 3 ? "1 and 2" : lso_mut == 1 ? "1" : "2");
    }
    auto lso_shares = [](const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        for (uint64_t x : a)
            for (uint64_t y : b)
                if (x == y) return true;
        return false;
    };
    /* tp8 loop D32 (RADIANCE_PP_LEAD_SEG_RINGS=2, the leader; its plugin reads the same env and declares a second ring): a BG
     * step's segments use ring lane % rings, so the two BG lanes of B2L (lanes 2 / 3) each segment while the other does */
    int lseg_rings = 1;
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_RINGS"); lseg && v && !std::strcmp(v, "2")) {
        lseg_rings = 2;
        RAD_INFO("two-node pipeline: RADIANCE_PP_LEAD_SEG_RINGS=2 -- two boundary rings a card (the plugin's): a lane's BG step uses ring "
                 "lane %% 2, so two BG lanes run their leader parts in segments at once (tp8 loop D32)");
    }
    int64_t lsp_both = 0;   /* BG steps whose segments began while another ring's were in flight */
    /* tp8 loop P28 (RADIANCE_PP_BAND=1, the leader): fresh BG steps run as band passes of the plugin's band */
    pp_band_on_ = false;
    /* P3K (29.11.2026): a --pp-stages chain's stages run no band / tail band / reverse band pass (chain_loop refuses one by name and
     * the chain goes down), while the leader's plugin still declares them from the two-node env (RADIANCE_DS41_PP_*BAND on W(h, t)):
     * the leader of a chain takes none of the three, whatever the env says (said once) */
    if (cfg_.pp_chain() && pp_leader())
        for (const char* e : { "RADIANCE_PP_BAND", "RADIANCE_PP_TAIL_BAND", "RADIANCE_PP_RBAND_EVERY" })
            if (const char* v = std::getenv(e); v && *v && std::strcmp(v, "0"))
                RAD_WARN("pipeline chain (P3K): %s=%s is not taken by a chain's leader -- the stages run no band / tail band / reverse "
                         "pass (their loop refuses one): every step runs the stages' plain ranges", e, v);
    if (const char* bv = std::getenv("RADIANCE_PP_BAND"); bv && !std::strcmp(bv, "1") && !cfg_.pp_chain()) {
        if (pp_band_k() > 0 && lanes_.bg_lane() >= 0) {
            pp_band_on_ = true;
            /* a newcomer's step, not a cold prompt's chunk (those are the cold cells' and run SP: RADIANCE_DS41_SPHC) */
            pp_band_max_rows_ = 2047;
            if (const char* mr = std::getenv("RADIANCE_PP_BAND_MAX_ROWS"); mr && *mr) pp_band_max_rows_ = std::max<int64_t>(1, std::atoll(mr));
            g_band_min_seqs = 0;
            g_band_low = 0;
            if (const char* ms = std::getenv("RADIANCE_PP_BAND_MIN_SEQS"); ms && *ms) g_band_min_seqs = std::max<int64_t>(0, std::atoll(ms));
            if (g_band_min_seqs > 0)
                RAD_INFO("two-node pipeline: RADIANCE_PP_BAND_MIN_SEQS=%lld -- band passes only while the decode lanes' last steps "
                         "decoded >= %lld sequences together (tp8 loop P28)", (long long)g_band_min_seqs, (long long)g_band_min_seqs);
            RAD_INFO("two-node pipeline: RADIANCE_PP_BAND=1 -- a BG lane's step of fresh prompts runs as a band pass: the head over "
                     "[0, %d), the follower from %d (the plugin's band %d; steps of <= %lld rows, RADIANCE_PP_BAND_MAX_ROWS; tp8 loop P28)",
                     cfg_.pp_cut_h + pp_band_k(), cfg_.pp_cut_h + pp_band_k(), pp_band_k(), (long long)pp_band_max_rows_);
        } else {
            RAD_WARN("two-node pipeline: RADIANCE_PP_BAND=1 is not taken: %s (tp8 loop P28)",
                     pp_band_k() <= 0 ? "the plugin declared no band (RADIANCE_DS41_PP_BAND=k on both nodes)"
                                      : "it needs RADIANCE_PP_BG_LANE");
        }
    }
    /* tp8 loop D39 (RADIANCE_PP_TAIL_BAND=1, the leader): fresh BG steps run as tail band passes of the plugin's tail band */
    pp_tband_on_ = false;
    pp_tband_copy_ = 0;
    pp_tband_lane_.assign((size_t)n_lanes_, 0);
    pp_tband_seq_.clear();
    pp_tcopy_seq_.clear();
    /* tp8 loop D50: 4 / 4 + 1024 x N (N 1 .. 63) as well (fn4 pp_tband's values) */
    auto tband_env_ok = [](const char* v) {
        if (!v || !*v) return false;
        for (const char* c = v; *c; ++c)
            if (*c < '0' || *c > '9') return false;
        const long x = std::strtol(v, nullptr, 10);
        return (x >= 1 && x <= 6) || (x > 1024 && x <= 4 + 1024 * 63 && (x & 1023) == 4);   /* tp8 loop D51: 5; P170: 6 */
    };
    if (const char* tv = std::getenv("RADIANCE_PP_TAIL_BAND"); tband_env_ok(tv) && !cfg_.pp_chain()) {   /* P3K: not on a chain */
        pp_tband_start_ = std::atoi(tv);   /* tp8 loop D39b: 2 = the later chunks of an all-band prompt too; D46: 3 = + decode lanes */
        if (pp_tail_band_k() > 0 && lanes_.bg_lane() >= 0 && !pp_band_on_) {
            pp_tband_on_ = true;
            if (!std::getenv("RADIANCE_PP_BAND")) {   /* P28's row cap, read here when RADIANCE_PP_BAND did not read it */
                pp_band_max_rows_ = 2047;
                if (const char* mr = std::getenv("RADIANCE_PP_BAND_MAX_ROWS"); mr && *mr) pp_band_max_rows_ = std::max<int64_t>(1, std::atoll(mr));
            }
            RAD_INFO("two-node pipeline: RADIANCE_PP_TAIL_BAND=%d -- a BG lane's step of fresh prompts runs as a tail band pass: the "
                     "follower over [%d, %d) (then the band layers' own KV stores), the leader's tail from %d (the plugin's tail band %d; "
                     "steps of <= %lld rows; tp8 loop D39)%s", pp_tband_start_, cfg_.pp_cut_h, cfg_.pp_cut_t - pp_tail_band_k(),
                     cfg_.pp_cut_t - pp_tail_band_k(), pp_tail_band_k(), (long long)pp_band_max_rows_,
                     pp_tband_start_ == 2 ? "; and so does a later chunk of a prompt whose every chunk so far ran as one (D39b)" : "");
            /* tp8 loop P170 (lever CBD): pp_tband 6's prompt floor, read at start (the leader's) */
            pp_tband_cold_min_ = 8192;
            if (const char* cm = std::getenv("RADIANCE_PP_TBAND_COLD_MIN"); cm && *cm) pp_tband_cold_min_ = std::max<int64_t>(1, std::atoll(cm));
            RAD_INFO("two-node pipeline: fn4 pp_tband 6 (lever CBD, tp8 loop P170) bands only a long cold prompt's chunks: a prompt-only "
                     "step of the first chunk of a prompt of more than one chunk and >= %lld rows (RADIANCE_PP_TBAND_COLD_MIN), and its later "
                     "chunks while every chunk so far banded -- layer %d of their cone rows on the leader; one-chunk newcomers, MIXED and "
                     "decode steps keep W(%d, %d)'s%s", (long long)pp_tband_cold_min_, cfg_.pp_cut_t - pp_tail_band_k(), cfg_.pp_cut_h,
                     cfg_.pp_cut_t, pp_tband_start_ == 6 ? " -- RADIANCE_PP_TAIL_BAND=6 from the start" : "");
            /* tp8 loop D46: with the plugin's copy, pp_tband 3 (a decode lane's step while a BG step is in flight) may be set */
            pp_tband_copy_ = pp_tail_copy();
            if (pp_tband_copy_)
                RAD_INFO("two-node pipeline: the plugin keeps the tail band layers' state on the leader for every sequence (its tail "
                         "copy, form %d: %s; tp8 loop D46): fn4 pp_tband 3 runs a decode lane's step as a tail band pass too while a BG "
                         "step is in flight%s", pp_tband_copy_, pp_tband_copy_ == 1 ? "every pass that is no tail band pass"
                         : "decode-only passes, a window of that many positions", (pp_tband_start_ & 1023) >= 3 ? " -- on from the start "
                         "(RADIANCE_PP_TAIL_BAND=3 / 4)" : "");
            if (pp_tband_copy_)
                RAD_INFO("two-node pipeline: fn4 pp_tband 4 runs a held decode lane's step as a tail band pass in EVERY stretch, 4 + 1024 x N "
                         "in a BG stretch and in a clean one only while the decode lanes' last steps decoded > N sequences: layer %d on the "
                         "leader for such a step, on the follower for the others (tp8 loop D50)%s", cfg_.pp_cut_t - pp_tail_band_k(),
                         (pp_tband_start_ & 1023) == 4 ? fmt(" -- RADIANCE_PP_TAIL_BAND=%d from the start (N = %d)", pp_tband_start_,
                                                             (pp_tband_start_ >> 10) & 63).c_str() : "");
            /* tp8 loop D51: fn4 pp_tband 5's window and hysteresis (the leader's; the follower reads the window for its report) */
            pp_bound_ms_ = 200;
            pp_bound_h_ = 20;
            if (const char* v = std::getenv("RADIANCE_PP_TBAND_BOUND_MS"); v && *v) pp_bound_ms_ = std::min(5000, std::max(20, std::atoi(v)));
            if (const char* v = std::getenv("RADIANCE_PP_TBAND_BOUND_H"); v && *v) pp_bound_h_ = std::min(500, std::max(0, std::atoi(v)));
            if (pp_tband_copy_)
                RAD_INFO("two-node pipeline: fn4 pp_tband 5 runs a held decode lane's step as a tail band pass while the FOLLOWER's card "
                         "worked more than the leader's by > %d permille over the last %d ms (its load report: RADIANCE_PP_LOAD_REPORT_MS "
                         "on the follower, RADIANCE_PP_NODE_IDLE on both), keeps layer %d on the follower while the leader's did, else as "
                         "the last step; no fresh report -> 3's rule (tp8 loop D51; RADIANCE_PP_TBAND_BOUND_MS / _H)%s", pp_bound_h_,
                         pp_bound_ms_, cfg_.pp_cut_t - pp_tail_band_k(), pp_tband_start_ == 5 ? " -- RADIANCE_PP_TAIL_BAND=5 from the start" : "");
            if ((pp_tband_start_ & 1023) >= 3 && (pp_tband_start_ & 1023) != 6 && !pp_tband_copy_) {   /* P170: 6 needs no copy */
                RAD_WARN("two-node pipeline: RADIANCE_PP_TAIL_BAND=%d runs as 1: the plugin declared no tail band copy (tp8 loop D46: "
                         "RADIANCE_DS41_PP_TBAND_COPY=1 / RADIANCE_LLAMA_PP_TBAND_COPY=1 on both nodes)", pp_tband_start_);
                pp_tband_start_ = 1;
            }
        } else {
            RAD_WARN("two-node pipeline: RADIANCE_PP_TAIL_BAND=1 is not taken: %s (tp8 loop D39)",
                     pp_tail_band_k() <= 0 ? "the plugin declared no tail band" : pp_band_on_ ? "not beside RADIANCE_PP_BAND=1"
                                                                                          : "it needs RADIANCE_PP_BG_LANE");
        }
    }
    fn4::tband_register(pp_tband_on_ ? (pp_tband_copy_ > 0 ? 2 : 1) : 0);   /* tp8 loop D39 step 2c: fn4 pp_tband 1 needs it taken; D46: 3 the copy */
    /* tp8 loop P41 (RADIANCE_PP_RBAND_EVERY=v on the leader = fn4 pp_rband's start value; unset 0 = no reverse pass): with the plugin's
     * reverse band (RADIANCE_DS41_PP_RBAND=1 / RADIANCE_LLAMA_PP_RBAND=1 on both nodes) */
    pp_rband_start_ = 0;
    pp_rband_n_ = pp_rband_rows_ = pp_rband_unclean_ = pp_rband_end_ = pp_rkeys_n_ = 0;
    pp_rband_seq_.clear();
    if (const char* rv = std::getenv("RADIANCE_PP_RBAND_EVERY"); rv && *rv && !cfg_.pp_chain()) {   /* P3K: not on a chain */
        const int v = std::atoi(rv);
        if (v < 0 || v > 511 || ((v & 15) == 0 && v != 0)) {
            RAD_WARN("two-node pipeline: RADIANCE_PP_RBAND_EVERY=%s is not taken: 0 .. 511 with p = v & 15 >= 1 (tp8 loop P41)", rv);
        } else {
            pp_rband_start_ = v;
        }
    }
    if (pp_rband_l() > 0)
        RAD_INFO("two-node pipeline: the plugin declared the reverse (head) band layer %d (tp8 loop P41): fn4 pp_rband %d at start "
                 "(RADIANCE_PP_RBAND_EVERY; p = v & 15, phase (v >> 4) & 15, + 256 not the chunk before the last) runs a lone prompt "
                 "chunk's head over [0, %d) + layer %d's key chain and the follower from %d%s", pp_rband_l(), pp_rband_start_,
                 pp_rband_l(), pp_rband_l(), pp_rband_l(), cfg_.pp_cut_h - 1 != pp_rband_l() ? " -- NOT TAKEN: not h - 1 of the cut" : "");
    else if (pp_rband_start_ > 0)
        RAD_WARN("two-node pipeline: RADIANCE_PP_RBAND_EVERY=%d runs no reverse pass: the plugin declared no reverse band "
                 "(RADIANCE_DS41_PP_RBAND=1 on both nodes; tp8 loop P41)", pp_rband_start_);
    /* tp8 loop D36 (RADIANCE_PP_LEAD_SEG_BAND=1, the leader; default unset = a band step's head whole, as P28 built it): a band
     * step's head in LSP's segments too -- [0, b1) .. [b_last, h + k) at the head boundaries the plugin declared, the band word on
     * every segment, the held frame a band frame -- so the k layers a band pass adds to the leader's BG head no longer hold every
     * decode head behind them (P28's kill: lq138, the follower's freed newcomer work came back as waiting). The same passes in the
     * same order on rank 0's stream: a band pass's arithmetic is P28's, its segments' boundaries M9's (their live sets of W(h, t)
     * hold what the band layers and X1 at h + k read below a boundary, ds41layers::band_crossing / lead_segment_crossing). */
    bool lseg_band = false;
    pp_band_seg_n_ = 0;
    pp_band_off_n_ = 0;
    pp_band_off_ = false;
    if (const char* v = std::getenv("RADIANCE_PP_LEAD_SEG_BAND"); v && !std::strcmp(v, "1")) {
        lseg_band = lseg && pp_band_on_ && !lseg_hb.empty();
        if (lseg_band)
            RAD_INFO("two-node pipeline: RADIANCE_PP_LEAD_SEG_BAND=1 -- a band step's head runs in segments too, the last one [%d, %d) "
                     "(tp8 loop D36)", (int)lseg_hb.back(), cfg_.pp_cut_h + pp_band_k());
        else
            RAD_WARN("two-node pipeline: RADIANCE_PP_LEAD_SEG_BAND=1 is not taken: %s (tp8 loop D36)",
                     !pp_band_on_ ? "it needs RADIANCE_PP_BAND=1 taken" : !lseg ? "it needs RADIANCE_PP_LEAD_SEG taken"
                                                                        : "no head boundary is declared on this node");
    }
    if (const char* sv = std::getenv("RADIANCE_PP_LEAD_SEG_SHIP"); !lseg_ship_ && sv && !std::strcmp(sv, "1") &&
        !(std::getenv("RADIANCE_PP_LEAD_SEG") && std::atoi(std::getenv("RADIANCE_PP_LEAD_SEG")) > 0))
        RAD_WARN("two-node pipeline: RADIANCE_PP_LEAD_SEG_SHIP=1 is not taken: it needs RADIANCE_PP_LEAD_SEG (tp8 loop P27)");
    uint64_t lseg_line_ns = rad_mono_ns();
    /* tp8 dev D11: RADIANCE_PP_BG_HOLD_MS's counts (run so far) once a minute, so a cell's window is the difference of two lines */
    uint64_t hold_line_ns = rad_mono_ns();
    /* tp8 loop P23: the BG lanes' steps (run so far) once a minute under RADIANCE_PP_BG_ROOM, so a cell's window is the difference
     * of two lines: steps, newcomers, steps with >= 2 newcomers (batched) and their newcomers / rows, >= 3, the widest step */
    uint64_t bgst_line_ns = rad_mono_ns();
    bool bgst_seen = false;   /* tp8 loop P23s: the room was on at some point (the switch) */
    uint64_t sb_line_ns = bgst_line_ns;   /* tp8 loop D18: the short block's minute line */
    auto bgst_line = [&](const char* when) {
        const LaneSet::Counts c = lanes_.counts();
        RAD_INFO("two-node pipeline: BG steps%s (RADIANCE_PP_BG_ROOM=%lld, tp8 loop P23): %lld steps with %lld newcomers; %lld steps "
                 "with >= 2 newcomers (%lld newcomers, %lld rows), %lld with >= 3; the widest %lld rows; kept home for the BG lanes' "
                 "room %lld%s%s", when, (long long)lanes_.bg_room(), (long long)c.bgst_n, (long long)c.bgst_newc, (long long)c.bgst_b2,
                 (long long)c.bgst_b2_newc, (long long)c.bgst_b2_rows, (long long)c.bgst_b3, (long long)c.bgst_max_rows,
                 (long long)c.bg_skip[LaneSet::kBgRoom],
                 (lanes_.bg_join_ms() > 0
                     ? fmt("; past the shared room (RADIANCE_PP_BG_JOIN_MS=%lld, P23b): %lld joined a busy BG lane, %lld ran at home "
                           "(its step in flight not within %lld ms); BG steps %.2f us a row (plan to commit)",
                           (long long)lanes_.bg_join_ms(), (long long)c.bg_join_yes, (long long)c.bg_join_no,
                           (long long)lanes_.bg_join_ms(), (double)c.bg_us_row_x100 / 100.0)
                     : std::string()).c_str(),
                 (lanes_.bg_coal() > 0 || c.bgc[LaneSet::kBgcPlans] > 0
                     ? fmt("; lever BGC (tp8 loop D146, K %d now): %lld newcomer lends with K BG lanes busy, %lld of them to a busy BG lane, "
                           "%lld to an idle one; lever BGH (D146b, H %d ms now): %lld plans held, %lld holds ended with company, %lld alone",
                           lanes_.bg_coal(), (long long)c.bgc[LaneSet::kBgcPlans], (long long)c.bgc[LaneSet::kBgcBusy],
                           (long long)c.bgc[LaneSet::kBgcIdle], 100 * lanes_.bg_hold_c(), (long long)c.bgc[LaneSet::kBghHeld],
                           (long long)c.bgc[LaneSet::kBghCompany], (long long)c.bgc[LaneSet::kBghAlone]) +
                       /* tp8 loop D178 (lever BGL): only once it is on or has counted (the line above is today's otherwise) */
                       (lanes_.bg_hold_load() > 0 || c.bgc[LaneSet::kBghLoad] > 0
                            ? fmt("; lever BGL (D178, at most %d decode requests now): %lld newcomers not held at a higher load",
                                  lanes_.bg_hold_max_seqs(), (long long)c.bgc[LaneSet::kBghLoad])
                            : std::string())
                     : std::string()).c_str());
    };
    auto hold_line = [&]() {
        const LaneSet::Counts c = lanes_.counts();
        RAD_INFO("two-node pipeline: RADIANCE_PP_BG_HOLD_MS=%lld so far (tp8 dev D11): %lld newcomers held over %lld steps, %lld "
                 "then lent to a BG lane, %lld ran at home after the hold ran out (held %.1f ms in all, the longest %.1f); BG "
                 "lanes took %lld newcomers, the BG lanes' room kept %lld home or held", (long long)lanes_.bg_hold_ms(),
                 (long long)c.hold_reqs, (long long)c.hold_steps, (long long)c.hold_lent, (long long)c.hold_home,
                 (double)c.hold_us / 1000.0, (double)c.hold_max_us / 1000.0, (long long)c.bg,
                 (long long)c.bg_skip[LaneSet::kBgRoom]);
    };
    /* tp8 loop D113: lever DHA's counts (cumulative; a cell = two lines' difference) -- the same text whichever switch turned the rule on
     * (pp_lead_seg + 2097152 under RADIANCE_PP_LEAD_SEG, or fn4 pp_dha, tp8 loop D117), so kit/d111read.py reads either */
    auto dha_line = [&](const char* when) {
        if (dha_seen || dha_held > 0)
            RAD_INFO("two-node pipeline: lever DHA (pp_lead_seg + 2097152, tp8 loop D113)%s: %lld steps' heads held behind ready decode tails "
                     "(BG steps and the prompt-carrying steps planned behind them), %lld issued, %lld at the %.0f-ms bound; held %.1f ms in "
                     "all, the longest %.1f ms; %lld decode-only heads went ahead of a held one; %lld released inside their round before a "
                     "later lane's plan, %lld of them at the bound, %lld at the bound while a tail was awaited, the longest tail collect with "
                     "a head held %.1f ms, the most lane plans a held head waited through %d (tp8 loop D120)", when,
                     (long long)dha_held, (long long)dha_issued, (long long)dha_bound_n, (double)dha_bound_ns / 1e6, dha_ms, dha_ms_max,
                     (long long)dha_ahead, (long long)dha_mid, (long long)dha_mid_bound, (long long)dha_s2, dha_s2_ms_max, dha_plans_max);
    };
    auto lseg_line = [&](const char* when) {
        RAD_INFO("two-node pipeline: %lld BG steps ran their leader parts in %lld segments, %lld other lanes' tails while one "
                 "was in flight (%lld of them between two of its segments), %lld polls with nothing to issue "
                 "(RADIANCE_PP_LEAD_SEG, tp8 dev M9)%s%s; pp_lead_seg %d now (tp8 loop D32): %lld tails taken first while a BG "
                 "step was in segments, %lld BG steps ran their head whole and %lld their tail whole with no decode lane busy; %d "
                 "boundary ring(s), %lld BG parts began their segments beside another BG step's; %lld head segments carried "
                 "the SP word (+ 512), %lld BG steps kept their tail whole by + 8 (tp8 loop D40), %lld BG steps ran their parts "
                 "whole by the decode load rule (+ 1024 x N, tp8 loop D49b), %lld steps ran their parts whole by the position-order "
                 "guard (a prompt entry that is not a whole fresh prompt; + 65536 = no guard, tp8 loop F81), %lld tail band BG steps "
                 "ran their head in segments, their tail whole (+ 131072, tp8 loop D64), %lld tail band BG steps ran their tail in "
                 "segments from t - j (+ 262144, tp8 loop D64b)",
                 (long long)lseg_steps, (long long)lseg_parts, (long long)lseg_between,
                 (long long)lseg_inside, (long long)lseg_polls,
                 lseg_mixed ? fmt("; %lld MIXED newcomer steps of decode lanes among them (RADIANCE_PP_LEAD_SEG_MIXED=1, M9b)",
                                  (long long)lseg_msteps).c_str() : "", when, lsp_now(), (long long)lsp_first,
                 (long long)lsp_whole, (long long)lsp_wtail, lseg_rings, (long long)lsp_both, (long long)lsp_spseg,
                 (long long)lsp_tw8, (long long)lsp_load, (long long)lsp_pos, (long long)lsp_tbh, (long long)lsp_tbt);
        if (lseg_ship_)
            RAD_INFO("two-node pipeline: %lld segmented heads' frames shipped after their last segment ran (RADIANCE_PP_LEAD_SEG_SHIP=1, "
                     "tp8 loop P27)%s: held past the last segment's issue %.2f ms on average, the longest %.2f; %lld other frames went "
                     "ahead of them since their first segment, %lld of them after the last segment's issue", (long long)lship_n, when,
                     lship_n ? (double)lship_ns_sum / 1e6 / (double)lship_n : 0.0, (double)lship_ns_max / 1e6,
                     (long long)lship_ahead, (long long)lship_late);
        if ((lsp_now() & (524288 | 1048576)) || lso_n > 0 || lso_fresh > 0)   /* tp8 loop D95 */
            RAD_INFO("two-node pipeline: lever LSO (pp_lead_seg + 524288, tp8 loop D95)%s: %lld steps carrying a piece of a longer prompt "
                     "ran their leader parts in segments in position order (%lld of them their head), %lld heads first issued another "
                     "step's remaining head segments of one of their requests (%lld segments), %lld tail starts waited for an older "
                     "step of one of their requests; %lld BG steps of whole fresh prompts ran whole by + 1048576 (pieces only)", when,
                     (long long)lso_n, (long long)lso_nh, (long long)lso_fl, (long long)lso_fsegs, (long long)lso_tw, (long long)lso_fresh);
        dha_line(when);   /* tp8 loop D113 (+ D117: the same line when fn4 pp_dha turned the rule on without RADIANCE_PP_LEAD_SEG) */
    };
    /* the boundary ring is held while a pass's head or tail segments are in flight */
    auto lseg_ring_busy = [&](int ring) {
        for (const LSeg& q : lsg)
            if ((q.st == kLsHead || q.st == kLsTail) && q.ring == ring) return true;
        return false;
    };
    /* whether a pass's next segment (index s.k of its part) may go out: the one lseg_ahead before the last has run */
    auto lseg_seg_ok = [&](const LSeg& q, int l) {
        const int64_t w = (int64_t)q.k - 1 - (q.form == 2 ? 0 : lseg_ahead);   /* tp8 loop D32: form 2 one at a time */
        if (w >= 0 && rad_event_query(lev(l, w)) == 0) return false;
        if (q.form != 2 || lseg_rings < 2) return true;
        /* tp8 loop D32, two rings, form 2: one BG segment in the stream over both BG steps (each other step's last one ran) */
        for (int o = 0; o < n_lanes_; ++o) {
            const LSeg& r = lsg[(size_t)o];
            if (o != l && (r.st == kLsHead || r.st == kLsTail) && r.k >= 1 && rad_event_query(lev(o, (int64_t)r.k - 1)) == 0) return false;
        }
        return true;
    };
    auto lseg_busy = [&]() {
        for (const LSeg& s : lsg)
            if (s.st != kLsNone) return true;
        return false;
    };
    auto ia_ok = [&](int l, const RadBatch* bb, bool kv_due_now) {
        if (!ia) return false;
        const int why = kv_due_now ? kIaKv : lanes_.is_bg(l) ? kIaBg : lanes_.inbox_n(l) > 0 ? kIaInbox
                        : bb->phase != RAD_PHASE_DECODE ? kIaPhase
                        : (block_rows_ > 0 || (serial_drafting() && serial_rows_ > 0)) ? kIaDraft : -1;
        if (why >= 0) { ++ia_why[why]; return false; }
        for (const StepEntry& e : sched_of(l).plan().e)
            if (e.home >= 0 || e.is_prefill || e.n_spec > 0 || !e.produces_token) { ++ia_why[kIaRow]; return false; }
        return true;
    };
    auto ia_line = [&](const char* when) {
        RAD_INFO("two-node pipeline: %lld lane steps issued ahead of the collect before them, %lld tails without "
                 "(RADIANCE_PP_ISSUE_AHEAD=1, tp8 dev D10)%s -- without: KV check due %lld, a BG lane %lld, lent pieces in its "
                 "inbox %lld, a MIXED / prefill step %lld, its drafter proposing %lld, a row lent / prefill / drafted %lld, "
                 "step_next declined %lld", (long long)ia_n, (long long)ia_skip, when, (long long)ia_why[kIaKv],
                 (long long)ia_why[kIaBg], (long long)ia_why[kIaInbox], (long long)ia_why[kIaPhase],
                 (long long)ia_why[kIaDraft], (long long)ia_why[kIaRow], (long long)ia_why[kIaNext]);
    };
    auto x2_landed = [&](int l) {
        const RadPpRing* x2 = pp_recv_[l * RAD_PP_N_RINGS + RAD_PP_X2];
        return x2 && __atomic_load_n(&x2->landed, __ATOMIC_ACQUIRE) > __atomic_load_n(&x2->taken[0], __ATOMIC_ACQUIRE);
    };
    /* a lane step that may go before an older one: decode rows of its own sequences only (they read committed KV; a prompt's
     * chunk may read an earlier chunk's still in flight, a lent piece its home's), and no piece lent to its lane waiting in
     * its inbox (a home lends to the lanes in flight in their commit order, and each takes its piece at its next plan) */
    /* tp8 dev M9b: a step whose head ran (whole or in segments) and whose X2 has landed waits for the boundary ring for its tail
     * segments: a new head then runs whole rather than take the ring before it */
    auto lseg_tail_waits = [&](int ring) {
        if (lseg_tb.empty()) return false;
        for (int q = 0; q < n_lanes_; ++q)
            if (lsg[(size_t)q].st == kLsHeadDone && !lsg[(size_t)q].whole_tail && lsg[(size_t)q].ring == ring && x2_landed(q))
                return true;
        return false;
    };
    auto carries_lent = [&](int l) {
        if (sched_of(l).plan().phase != RAD_PHASE_DECODE || lanes_.inbox_n(l) > 0) return true;
        for (const StepEntry& e : sched_of(l).plan().e)
            if (e.home >= 0) return true;
        return false;
    };
    /* tp8 dev D7: a lane with prompt rows to plan waits ONE round while another lane's decode step is in flight (and nothing
     * was lent to it), so that lane's next step goes to the follower ahead of the long MIXED pass: the follower then runs it
     * before the MIXED pass and the leader its tail during it (one more decode step a newcomer than without). */
    std::vector<char> held_once((size_t)n_lanes_, 0);
    /* tp8 dev 1b: per lane, whether its step in flight has its model part / its sampler part released */
    std::vector<char> m_out((size_t)n_lanes_, 0), s_out((size_t)n_lanes_, 0);
    rad::StallWatch step_watch("step", 20000);
    /* tp8 dev D8: RADIANCE_PP_NODE_IDLE=1 (either node) */
    std::unique_ptr<PpNodeIdle> ni_own;
    struct NiReset { Engine* e; ~NiReset() { e->pp_ni_ = nullptr; } } ni_reset{ this };
    pp_node_idle_open(&ni_own);
    /* tp8 loop P7: RADIANCE_PP_PF_TIMELINE=1 (the leader; the follower ignores it) */
    std::unique_ptr<PfTimeline> pf_own;
    struct PfReset { Engine* e; ~PfReset() { e->pf_tl_ = nullptr; } } pf_reset{ this };
    if (const char* v = std::getenv("RADIANCE_PP_PF_TIMELINE"); v && !std::strcmp(v, "1")) {
        pf_own = std::make_unique<PfTimeline>();
        pf_own->s = ranks_[0]->ctx.stream();
        pf_tl_ = pf_own.get();
        RAD_INFO("two-node pipeline: RADIANCE_PP_PF_TIMELINE=1 -- a lone prefill's chunks are timed on rank 0's card "
                 "(card-local events around every head and tail) with the host's time a chunk: one line a prompt at its "
                 "first token (tp8 loop P7)%s", tail_ahead_ ? "; with RADIANCE_PP_TAIL_AHEAD=1 a tail whose model part "
                 "went ahead is not timed" : "");
    }
    /* The lanes with a head issued, oldest first; their tails go in this order (the order of their
     * X2 on the follower's stream). */
    std::deque<std::pair<int, const RadBatch*>> fifo;
    /* tp8 loop D113 (lever DHA): the decode lanes' steps in flight whose tails are ready (X2 landed, no BG segments, nothing lent): (lane, step) */
    auto dha_ready = [&]() {
        std::vector<std::pair<int, int>> w;
        for (const auto& f : fifo)
            if (!lanes_.is_bg(f.first) && lsg[(size_t)f.first].st == kLsNone && x2_landed(f.first) && !carries_lent(f.first))
                w.emplace_back(f.first, f.second->step);
        return w;
    };
    /* ... whether a held head still waits for one of those (its step still in the fifo) */
    auto dha_waits = [&](const std::vector<std::pair<int, int>>& w) {
        for (const auto& [q, st] : w)
            for (const auto& f : fifo)
                if (f.first == q && f.second->step == st) return true;
        return false;
    };
    /* ... and whether the step just planned (the selected lane's) carries prompt rows: a prefill / MIXED step, a prompt entry, a lent row */
    auto dha_carries = [&](const RadBatch* bb) {
        if (bb->phase != RAD_PHASE_DECODE) return true;
        for (const StepEntry& e : lsched().plan().e)
            if (e.is_prefill || e.home >= 0) return true;
        return false;
    };
    /* tp8 loop M2 (the PROFILE of 20:58: 320-430 ms with no lane step issued after every MIXED step): the time between two
     * lane-step heads while a step was in flight; a gap over 100 ms is a stall, named with the tail committed last before
     * it (its lane, phase and rows). One line a minute while lane steps run, and the run's at stop. */
    struct Gaps {
        struct Win {
            uint64_t t0 = 0; int64_t steps0 = 0, n = 0; double ms = 0, max_ms = 0; std::string worst;
            /* tp8 loop P6: the leader's host time in prefill / MIXED lane steps (a non-token chunk's collect waits for
             * nothing, so a host that blocks here is what keeps two chunks from overlapping): plan, head issue, tail */
            int64_t nh = 0, nt = 0; double plan_ms = 0, head_ms = 0, tail_ms = 0, tail_max = 0, head_max = 0;
        };
        Win win, run;
        uint64_t last = 0;
        int tl = -1, tphase = -1;
        int64_t ttok = 0;
        static void add(Win& w, double g, const std::string& why) {
            ++w.n;
            w.ms += g;
            if (g > w.max_ms) { w.max_ms = g; w.worst = why; }
        }
        void head(bool none_in_flight, int64_t steps) {
            const uint64_t now = rad_mono_ns();
            for (Win* w : { &win, &run }) if (!w->t0) { w->t0 = now; w->steps0 = steps; }
            if (last && !none_in_flight) {
                const double g = (double)(now - last) / 1e6;
                if (g > 100.0) {
                    const std::string why = fmt("%.0f ms after lane %d's %s step of %lld rows", g, tl,
                                                tphase == RAD_PHASE_PREFILL ? "prefill"
                                                : tphase == RAD_PHASE_DECODE ? "decode" : "MIXED", (long long)ttok);
                    add(win, g, why);
                    add(run, g, why);
                }
            }
            last = now;
        }
        void tail(int lane, const RadBatch* b) { tl = lane; tphase = b->phase; ttok = b->n_tok; }
        void host_head(const RadBatch* b, uint64_t p0, uint64_t p1, uint64_t h1) {
            if (b->phase == RAD_PHASE_DECODE) return;
            for (Win* w : { &win, &run }) {
                ++w->nh; w->plan_ms += (double)(p1 - p0) / 1e6; w->head_ms += (double)(h1 - p1) / 1e6;
                w->head_max = std::max(w->head_max, (double)(h1 - p1) / 1e6);
            }
        }
        void host_tail(const RadBatch* b, uint64_t t0, uint64_t t1) {
            if (b->phase == RAD_PHASE_DECODE) return;
            for (Win* w : { &win, &run }) {
                ++w->nt; w->tail_ms += (double)(t1 - t0) / 1e6;
                w->tail_max = std::max(w->tail_max, (double)(t1 - t0) / 1e6);
            }
        }
        static void note(const Win& w, const char* what, int64_t steps) {
            if (!w.t0) return;
            const double wall = (double)(rad_mono_ns() - w.t0) / 1e9;
            const std::string host = w.nh || w.nt
                ? fmt("; host in %lld prefill / MIXED lane step(s): plan %.1f + head issue %.1f ms a step (longest %.1f), "
                      "tail %.1f ms a step (longest %.1f)", (long long)std::max(w.nh, w.nt), w.nh ? w.plan_ms / w.nh : 0.0,
                      w.nh ? w.head_ms / w.nh : 0.0, w.head_max, w.nt ? w.tail_ms / w.nt : 0.0, w.tail_max)
                : std::string();
            RAD_INFO("two-node pipeline: lane-step stalls over %s (%.1f s, %lld lane steps): %lld head gaps > 100 ms with a "
                     "step in flight, %.0f ms in all (%.1f %% of the wall)%s%s%s", what, wall, (long long)(steps - w.steps0),
                     (long long)w.n, w.ms, wall > 0 ? w.ms / 10.0 / wall : 0.0, w.worst.empty() ? "" : "; the longest ",
                     w.worst.c_str(), host.c_str());
        }
        void minute(int64_t steps) {
            if (!win.t0 || rad_mono_ns() - win.t0 < 60ull * 1000000000ull) return;
            note(win, "the last minute", steps);
            win = Win{};
        }
        void end(int64_t steps) const { note(run, "the run", steps); }
    } gaps;
    std::vector<char> busy((size_t)n_lanes_, 0);
    /* tp8 loop D32: a decode lane has a step in flight (form 2 segments a BG step's parts only then: a lone prompt -- the cold
     * cells -- keeps its one launch chain) */
    auto decode_live = [&]() {
        for (int q = 0; q < n_lanes_; ++q)
            if (!lanes_.is_bg(q) && busy[(size_t)q]) return true;
        return false;
    };
    /* tp8 loop D49b: the decode load pp_lead_seg + 1024 x N is judged by -- the sequences the decode lanes' last steps decoded
     * (Scheduler::decoded_seqs, the load --draft-short-from reads) */
    auto decode_seqs = [&]() {
        int n = 0;
        for (int q = 0; q < n_lanes_; ++q)
            if (!lanes_.is_bg(q)) n += sched_of(q).decoded_seqs();
        return n;
    };
    /* tp8 loop D95 (lever LSO), rule 1: lane o's step (LSO's, in head segments) issues its remaining head segments now, back to back
     * on the ranks' streams -- what a whole head issues, the pacing between them dropped -- so a later head of one of its requests
     * runs after all of its layers [0, h) (F81: a later piece's head between an earlier piece's segments put layer 8's compressed-KV
     * copy out of order). The segment calls are the adv loop's. */
    auto lso_flush = [&](int o) -> int {
        LSeg& s = lsg[(size_t)o];
        while (s.st == kLsHead) {
            const int s0 = s.parts[s.k].first, s1 = s.parts[s.k].second;
            const bool last = s.k + 1 == s.parts.size();
            if (const int rs = lane_head_seg(o, s.b, s0, s1, false, last, s.band, s.lflags); rs < 0) return rs;
            if (s.lflags) ++lsp_spseg;   /* tp8 loop D40 */
            ++lseg_parts;
            ++lso_fsegs;
            lseg_last_ns = rad_mono_ns();
            if (last) {
                s.st = kLsHeadDone;
                s.parts.clear();
                s.k = 0;
            } else {
                if (rad_event_record(lev(o, (int64_t)s.k), ranks_[0]->ctx.stream()) < 0) return RAD_E_DEVICE;
                ++s.k;
            }
        }
        return 0;
    };
    /* tp8 loop D95, rule 2: whether lane l's step (LSO's) may start its tail segments -- every older step in flight (fifo is oldest
     * first; a step leaves it when its tail, or its last tail segment, is taken) carrying one of its requests has had its tail taken.
     * A whole tail behind an older step in segments already waits (the pick's `passed`); this is the other order: two rings, or the
     * adv loop's lane-index walk, could start a later piece's tail segments before an older piece's tail. */
    auto lso_tail_free = [&](int l) {
        if (!lsg[(size_t)l].lso) return true;
        for (const auto& f : fifo) {
            if (f.first == l) return true;
            if (lso_shares(lso_seqs[(size_t)f.first], lso_seqs[(size_t)l])) return false;
        }
        return true;
    };
    /* ... and whether a step that is no BG step in segments may take its tail now (the pick below's rule for those) */
    auto decode_ready = [&]() {
        bool passed = false;
        for (const auto& f : fifo) {
            if (lsg[(size_t)f.first].st != kLsNone) { passed = true; continue; }
            if (!x2_landed(f.first)) {
                if (!passed) return false;
                continue;
            }
            if (!passed || !carries_lent(f.first)) return true;
        }
        return false;
    };
    /* tp8 loop D32: the decode rate with a BG step in flight vs without (the quantity LSP / R9 / MERGE move; the MERGE line's
     * definitions, so the numbers compare across images): a round with work in flight is BG time while a BG lane has a step in
     * flight or a newcomer in its inbox; a decode lane's commit counts its tokens (each produced row + its accepted drafts) by the
     * state at the commit; a gap > 100 ms between decode commits with a BG step in flight is a stop. One line a minute
     * (RADIANCE_PP_BGRATE_LINE_S) and at the run's end, cumulative: a cell = two lines' difference. Only with a BG lane. */
    struct Bgr {
        uint64_t last = 0, last_dec = 0;
        bool last_bg = false;
        double bg_s = 0, nobg_s = 0, stop_ms = 0;
        int64_t tok_bg = 0, tok_nobg = 0, stops = 0, bg_commits = 0;
    } bgr;
    const bool bgr_on = lanes_.bg_lane() >= 0;
    uint64_t bgr_every = 60000000000ull, bgr_line_ns = rad_mono_ns(), dch_line_ns = 0;
    if (const char* v = std::getenv("RADIANCE_PP_BGRATE_LINE_S"); v && *v && std::atoi(v) > 0) bgr_every = (uint64_t)std::atoi(v) * 1000000000ull;
    /* tp8 loop D60 (RADIANCE_PP_POST_PHASES=1, this node = the leader): D35's chain by phase, a line at RADIANCE_PP_BGRATE_LINE_S's period
     * (the window since the last one) and one over the run; timestamps on the engine thread only -- no step, issue or byte changes */
    pph_.reset();
    /* tp8 loop D79 (RADIANCE_PP_DRAFT_SHIP=1, the leader of a pipeline): the drafter builds out at the drafter wait; unset / 0 = at
     * the next head (pp_ship) as before */
    pp_draft_ship_ = false;
    pp_dship_n_ = pp_dship_builds_ = 0;
    pp_dship_ms_ = 0;
    if (const char* v = std::getenv("RADIANCE_PP_DRAFT_SHIP"); v && *v && std::strcmp(v, "0") != 0) {
        if (!std::strcmp(v, "1") && pp_link_) {
            pp_draft_ship_ = true;
            RAD_INFO("two-node pipeline: RADIANCE_PP_DRAFT_SHIP=1 -- a lane's drafter builds go to the follower while the host waits for "
                     "the drafter's passes on the card, not on the next head's path (tp8 loop D79; the link's message order unchanged)");
        } else {
            RAD_WARN("two-node pipeline: RADIANCE_PP_DRAFT_SHIP=%s is not taken: 1 (the leader of a pipeline) or unset (tp8 loop D79)", v);
        }
    }
    if (const char* v = std::getenv("RADIANCE_PP_POST_PHASES"); v && *v && std::strcmp(v, "0") != 0) {
        if ((!std::strcmp(v, "1") || !std::strcmp(v, "2")) && pp_link_) {
            pph_ = std::make_unique<PostPhases>();
            pph_->win_t0 = rad_mono_ns();
            pph_->level = v[0] - '0';
            RAD_INFO("two-node pipeline: RADIANCE_PP_POST_PHASES=%s -- the leader host's path from a decode lane's collect to its next "
                     "decode head's issue, by phase%s, every %llu s and over the run (tp8 loop D60%s; a log line only)", v,
                     pph_->level >= 2 ? ", and its release + ship by part" : "", (unsigned long long)(bgr_every / 1000000000ull),
                     pph_->level >= 2 ? " + D78" : "");
        } else {
            RAD_WARN("two-node pipeline: RADIANCE_PP_POST_PHASES=%s is not taken: 1 / 2 (the leader of a pipeline) or unset (tp8 loop "
                     "D60 / D78)", v);
        }
    }
    auto bgr_line = [&](const char* when) {
        const double r_bg = bgr.bg_s > 0 ? (double)bgr.tok_bg / bgr.bg_s : 0.0, r_no = bgr.nobg_s > 0 ? (double)bgr.tok_nobg / bgr.nobg_s : 0.0;
        RAD_INFO("two-node pipeline: decode beside BG steps%s (tp8 loop D32): decode tokens with a BG step in flight %lld in %.1f s = %.1f tok/s, "
                 "without %lld in %.1f s = %.1f tok/s, ratio %.3f; decode-commit gaps > 100 ms with a BG step in flight %lld (%.0f ms), BG "
                 "steps committed %lld (%.1f ms a BG step); pp_lead_seg %d", when, (long long)bgr.tok_bg, bgr.bg_s, r_bg,
                 (long long)bgr.tok_nobg, bgr.nobg_s, r_no, r_no > 0 ? r_bg / r_no : 0.0, (long long)bgr.stops, bgr.stop_ms,
                 (long long)bgr.bg_commits, bgr.bg_commits ? bgr.stop_ms / (double)bgr.bg_commits : 0.0, lsp_now());
    };
    int next = 0;   /* the lane planned first on the next round */
    int64_t lane_steps = 0, rounds_two = 0;
    int64_t kv_check_at = 0;   /* tp8 S6: trunk steps shipped at the last KV-copy check */
    /* tp8 build lane (lever LBP, fn4 pp_lbp): the engine's pulls that lent (per round the switch's value; the line once it was set) */
    int64_t lbp_pulls = 0, lbp_rows_n = 0, lbo_pulls = 0;   /* lbo_pulls: tp8 loop PREFILL round 97, pulls made in LBO's order */
    int64_t lbk_skips = 0, lbk_asks = 0;   /* tp8 loop D141 (lever LBK): idle BG lanes' pulls not made at the cap / asked under a cap */
    bool lbp_seen = false;
    uint64_t lbp_line_ns = 0;
    uint64_t bgn_line_ns = 0;   /* tp8 loop D137 (lever BGN) */
    std::vector<int> planners_now;
    /* host tests (RADIANCE_PP_LBP_TEST_HOLD_MS=N): a decode lane plans no sooner than N ms after its last commit -- the cards' order
     * (a decode lane's step in flight ~30-230 ms while a BG piece commits) on a backend whose decode steps end at once */
    uint64_t lbp_test_hold_ns = 0;
    if (const char* v = std::getenv("RADIANCE_PP_LBP_TEST_HOLD_MS"); v && *v) lbp_test_hold_ns = (uint64_t)std::max(0, std::atoi(v)) * 1000000ull;
    std::vector<uint64_t> lbp_commit_ns((size_t)n_lanes_, 0);
    auto lbp_line = [&](const char* when) {
        int64_t n = 0, pieces = 0, rows = 0, none = 0, why[Scheduler::kLbpWhyN] = {}, mut_ov = 0;
        for (int d = 0; d < lanes_.decode_n() && d < n_lanes_; ++d) {
            if (lanes_.is_bg(d)) continue;
            const Scheduler& sd = sched_of(d);
            mut_ov += sd.lbp_mut_ov();
            n += sd.lbp_n();
            pieces += sd.lbp_pieces();
            rows += sd.lbp_rows();
            none += sd.lbp_none();
            for (int k = 0; k < Scheduler::kLbpWhyN; ++k) why[k] += sd.lbp_why(k);
        }
        RAD_INFO("two-node pipeline: lever LBP (fn4 pp_lbp %d now, tp8 build lane)%s: %lld pulls lent %lld pieces (%lld rows) of running LBG "
                 "prompts to idle BG lanes at their plan instead of the home's next plan; %lld decode-lane asks found nothing to lend; the "
                 "engine's pulls %lld (%lld rows); prompts passed over: no LBG piece yet %lld, every row lent %lld, held / a piece in an inbox / its first-token "
                 "piece out %lld, a restore / replay / bypass / sit-out / media %lld, its own chunk in the home's step %lld, no piece %lld, "
                 "the walk lent nothing (KV / room) %lld%s", fn4::pp_lbp(), when, (long long)n, (long long)pieces, (long long)rows,
                 (long long)none, (long long)lbp_pulls, (long long)lbp_rows_n, (long long)why[0], (long long)why[1], (long long)why[2], (long long)why[3],
                 (long long)why[4], (long long)why[5], (long long)why[6],
                 lbo_pulls > 0 ? fmt("; pulls in lever LBO's order (fn4 pp_lbp 2: the fewest rows left first, tp8 loop PREFILL round 97) %lld",
                                     (long long)lbo_pulls).c_str() : "");
        /* tp8 loop D141 (lever LBK): its own line once a cap was asked */
        if (lbk_asks > 0)
            RAD_INFO("two-node pipeline: lever LBK (fn4 pp_lbp + 8 x K, tp8 loop D141; K now %d)%s: %lld idle BG lanes' pulls asked under a cap, "
                     "%lld not made (K other BG lanes busy: the lane planned its own work)", fn4::lbp_cap(fn4::pp_lbp()), when,
                     (long long)lbk_asks, (long long)lbk_skips);
        /* host tests only (RADIANCE_PP_LBP_TEST_MUT=1, DECODE round 113): the mutant's pulls over rows in flight, its own line */
        if (mut_ov > 0) RAD_INFO("two-node pipeline: lever LBP test mutant (RADIANCE_PP_LBP_TEST_MUT=1)%s: %lld pulls lent over rows in flight",
                                 when, (long long)mut_ov);
    };
    /* tp8 loop P37: the due check's deferral / drain with prompt rows in flight (the step it began at, -1 = none) + counts */
    int64_t kv_defer_from = -1, kv_drain_from = -1, kv_deferred = 0, kv_drained = 0;
    bool kv_draining = false;
    /* tp8 MERGE (fn4 pp_merge, core/sched/lanes.h merge_into / split_from): while wanted, decode lanes 1 .. nd-1 are parked and
     * lane 0 runs every decode sequence. A merge first DRAINS (lane 0 waits until no decode lane has a step in flight), then
     * moves the parked lanes' requests and free cards to lane 0; at each of lane 0's plans while merged a parked lane's
     * stragglers (a newcomer whose piece was in a BG lane) follow. A split happens at lane 0's plan with no decode lane in flight.
     * The counts are cumulative (a cell = two minute lines' difference). */
    const bool merge_ok = lanes_.decode_n() >= 2 && !tail_ahead_ && !ia;
    if (!merge_ok && pp_merge_.load(std::memory_order_relaxed))
        RAD_WARN("two-node pipeline: fn4 pp_merge is not taken: %s (tp8 MERGE)",
                 lanes_.decode_n() < 2 ? "fewer than two decode lanes" : "not with RADIANCE_PP_TAIL_AHEAD / RADIANCE_PP_ISSUE_AHEAD");
    struct Merge {
        bool on = false, draining = false;
        uint64_t t_want = 0, t_on = 0, last = 0, last_dec = 0;
        bool last_bg = false, last_work = false;
        int64_t merges = 0, splits = 0, drains = 0, sweeps = 0;
        double drain_ms = 0, merged_s = 0, wall_s = 0, bg_s = 0, nobg_s = 0, stop_ms = 0;
        int64_t tok_bg = 0, tok_nobg = 0, steps_m = 0, tok_m = 0, rows_m = 0, steps_s = 0, tok_s = 0, rows_s = 0;
        int64_t stops = 0, bg_commits = 0, moved_in = 0, moved_out = 0, cards = 0, w_lent = 0, w_ctx = 0, w_other = 0;
        int64_t relay_steps = 0;   /* bit 32: BG steps a parked lane ran */
        void note(const LaneSet::MoveCounts& c, bool in) {
            (in ? moved_in : moved_out) += c.moved;
            cards += c.cards;
            w_lent += c.lent;
            w_ctx += c.ctx;
            w_other += c.other;
        }
    } mg;
    std::vector<char> lane_merged((size_t)n_lanes_, 0);   /* the lane's step in flight was planned merged */
    std::vector<char> lane_relay((size_t)n_lanes_, 0);    /* ... was a relay lane's BG step (bit 32) */
    uint64_t mg_line_ns = rad_mono_ns();
    /* the counts run from the start (pp_merge 0 too), so the start's own split-lane reading is the A of an in-process A / B */
    const bool mg_seen = merge_ok;
    /* bit 16: D11's hold while merged, this long at most (then the newcomer runs at home as today's MIXED step) */
    int64_t mg_hold_ms = 1500;
    if (const char* v = std::getenv("RADIANCE_PP_MERGE_HOLD_MS"); v && *v && std::atoi(v) > 0) mg_hold_ms = std::min(60000, std::atoi(v));
    uint64_t mg_bg_last = 0;   /* the last round with BG work (pp_merge_ms' clock) */
    int64_t mg_held_rounds = 0, mg_hyst_rounds = 0;
    int64_t mg_tails_first = 0;   /* bit 64: decode tails taken before a long pass whose X2 had landed */
    int64_t mlb_over_rounds = 0;  /* tp8 loop P81 (lever MLB): rounds a merge was wanted but the decode load was over the bound */
    int mg_pm_last = pp_merge_.load(std::memory_order_relaxed);
    /* the line's period (RADIANCE_PP_MERGE_LINE_S, default 60 s); it prints at every pp_merge change too, so a switch arm's
     * window is the difference of the lines at its two ends */
    uint64_t mg_line_every = 60000000000ull;
    if (const char* v = std::getenv("RADIANCE_PP_MERGE_LINE_S"); v && *v && std::atoi(v) > 0)
        mg_line_every = (uint64_t)std::atoi(v) * 1000000000ull;
    auto mg_line = [&](const char* when) {
        const double r_bg = mg.bg_s > 0 ? (double)mg.tok_bg / mg.bg_s : 0.0, r_no = mg.nobg_s > 0 ? (double)mg.tok_nobg / mg.nobg_s : 0.0;
        RAD_INFO("two-node pipeline: merge%s (fn4 pp_merge=%d, tp8 MERGE): %lld merges (%lld drains, %.1f ms), %lld splits, merged %.1f "
                 "s of %.1f s; decode lane steps merged %lld (%lld tokens, %lld rows) / split %lld (%lld tokens, %lld rows); decode "
                 "tokens with a BG step in flight %lld in %.1f s = %.1f tok/s, without %lld in %.1f s = %.1f tok/s, ratio %.3f; "
                 "decode-commit gaps > 100 ms with a BG step in flight %lld (%.0f ms), BG steps committed %lld (%.1f ms a BG step); "
                 "requests moved in %lld / out %lld (+ %lld at later plans), free cards %lld, left behind: lent %lld, kept context rows "
                 "%lld, in a step %lld; held for the BG lanes %lld newcomers over %lld steps (%lld lent later, %lld home after the hold), "
                 "rounds merged by a hold %lld / by pp_merge_ms=%d %lld; relay lane BG steps %lld; decode tails before a landed long pass %lld; lever MLB (+ 128 x N, tp8 loop P81) bound %d: %lld rounds "
                 "wanting the merge with the decode load over it", when, pp_merge_.load(std::memory_order_relaxed), (long long)mg.merges,
                 (long long)mg.drains, mg.drain_ms, (long long)mg.splits, mg.merged_s, mg.wall_s, (long long)mg.steps_m,
                 (long long)mg.tok_m, (long long)mg.rows_m, (long long)mg.steps_s, (long long)mg.tok_s, (long long)mg.rows_s,
                 (long long)mg.tok_bg, mg.bg_s, r_bg, (long long)mg.tok_nobg, mg.nobg_s, r_no, r_no > 0 ? r_bg / r_no : 0.0,
                 (long long)mg.stops, mg.stop_ms, (long long)mg.bg_commits, mg.bg_commits ? mg.stop_ms / (double)mg.bg_commits : 0.0,
                 (long long)mg.moved_in, (long long)mg.moved_out, (long long)mg.sweeps, (long long)mg.cards, (long long)mg.w_lent,
                 (long long)mg.w_ctx, (long long)mg.w_other, (long long)lanes_.counts().hold_reqs, (long long)lanes_.counts().hold_steps,
                 (long long)lanes_.counts().hold_lent, (long long)lanes_.counts().hold_home, (long long)mg_held_rounds,
                 pp_merge_ms_.load(std::memory_order_relaxed), (long long)mg_hyst_rounds, (long long)mg.relay_steps, (long long)mg_tails_first,
                 pp_merge_.load(std::memory_order_relaxed) >> 7, (long long)mlb_over_rounds);
    };
    while (!stopping_.load(std::memory_order_acquire)) {
        step_watch.progress();
        stuck_beat();   /* tp8 loop item 7 */
        if (debug_hang_k_ > 0) debug_hang_at(pp_steps_shipped_, "leader's lane");
        if (pp_link_ && !pp_link_->alive()) {
            RAD_ERR("two-node pipeline: the link to the follower is down (%s): failing every request",
                    pp_link_->why().c_str());
            return fail_loop(RAD_E_IO);
        }
        lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
        phase_t_ = std::chrono::steady_clock::now();
        for (DhaPend& d : dha_pend) ++d.rounds;   /* tp8 loop D120 */
        /* tp8 dev 1b: the oldest lane step's model part went ahead: its sampler and drafter now, before any other release
         * (a head's would change the arena level its sampler reads the logits at) */
        if (tail_ahead_ && !fifo.empty()) {
            const auto [fl, fb] = fifo.front();
            if (m_out[(size_t)fl] && !s_out[(size_t)fl]) {
                if (const int ts = lane_tail_issue(fl, fb, so, cancel, t_on, true); ts < 0) return fail_loop(ts);
                s_out[(size_t)fl] = 1;
            }
        }
        /* 1. every lane with no step in flight plans, in turn; each one's head goes out at once. The lanes
         * that plan before `l` plans again, in that order, are the idle ones after it -- planned right
         * behind it, before anything else -- then those in flight, oldest first (their commits come
         * before l's). A newcomer's chunk planned by `l` lends its pieces to them in that order
         * (lanes.h), so on both nodes the pieces run in position order. */
        /* tp8 S6: a KV-copy check due waits for every lane step in flight (the head comment), then goes out
         * before the next build */
        const bool kv_due = pp_kv_check_every_ > 0 && pp_steps_shipped_ - kv_check_at >= pp_kv_check_every_;
        /* tp8 loop P37: whether prompt rows are in flight or waiting (a lone prompt's chunks, a newcomer): a drain now
         * puts one pass of bubble on both nodes inside that prompt (lq212: 134-251 ms in 5 of 12 colds). Without
         * RADIANCE_PP_KV_CHECK_DEFER the check still drains at once and the line below says so; with it the check waits
         * for a round without them, at most every more trunk steps (then it drains as before). */
        bool kv_hold = kv_due && (!fifo.empty() || !dha_pend.empty());   /* tp8 loop D113: a held head counts as in flight */
        if (kv_hold && !kv_draining) {   /* a drain once begun runs to its end (a newcomer arriving meanwhile waits) */
            bool prompt_rows = false;
            for (const auto& f : fifo) prompt_rows = prompt_rows || f.second->phase != RAD_PHASE_DECODE;
            for (int k = 0; k < n_lanes_ && !prompt_rows; ++k) prompt_rows = lanes_.prefill_pending(k) || lanes_.inbox_n(k) > 0;
            if (prompt_rows && pp_kv_check_defer_ && pp_steps_shipped_ - kv_check_at < 2 * (int64_t)pp_kv_check_every_) {
                kv_hold = false;
                if (kv_defer_from < 0) kv_defer_from = pp_steps_shipped_;
            } else {
                kv_draining = true;
                if (prompt_rows) kv_drain_from = pp_steps_shipped_;
            }
        }
        if (kv_due && fifo.empty() && dha_pend.empty()) {
            pp_kv_check_send();
            if (kv_defer_from >= 0 || kv_drain_from >= 0)
                RAD_INFO("two-node pipeline: the KV-copy check due after trunk step %lld went out after step %lld: %s (tp8 loop P37; "
                         "%lld deferred, %lld drained with prompt rows in flight so far)",
                         (long long)(kv_check_at + pp_kv_check_every_), (long long)pp_steps_shipped_,
                         kv_drain_from >= 0
                             ? (pp_kv_check_defer_ ? "drained the pipeline with prompt rows in flight at the deferral's bound "
                                                     "(no lane planned until every tail was in)"
                                                   : "drained the pipeline with prompt rows in flight (no lane planned until "
                                                     "every tail was in: one pass of bubble on both nodes inside a prompt; "
                                                     "RADIANCE_PP_KV_CHECK_DEFER=1 defers it)")
                             : "deferred while prompt rows were in flight (RADIANCE_PP_KV_CHECK_DEFER=1)",
                         (long long)(kv_deferred + (kv_drain_from < 0 ? 1 : 0)), (long long)(kv_drained + (kv_drain_from >= 0 ? 1 : 0)));
            if (kv_drain_from >= 0) ++kv_drained;
            else if (kv_defer_from >= 0) ++kv_deferred;
            kv_defer_from = kv_drain_from = -1;
            kv_draining = false;
            kv_check_at = pp_steps_shipped_;
            kv_hold = false;
        }
        /* tp8 MERGE: the state for this round -- the time since the last round goes to the last round's state; merge when wanted
         * (lane 0 then waits for the drain), the drain's end or a straggler sweep when lane 0 is idle, a split when not wanted */
        const int pm = merge_ok ? pp_merge_.load(std::memory_order_relaxed) : 0;
        bool hold0 = false;   /* lane 0 does not plan this round (the drain) */
        if (merge_ok && pm != mg_pm_last) {   /* a switch change: the counts so far, under the value that ran until now */
            if (mg_seen) mg_line(fmt(" so far (pp_merge %d -> %d)", mg_pm_last, pm).c_str());
            mg_pm_last = pm;
            mg_line_ns = rad_mono_ns();
        }
        if (merge_ok) {
            const uint64_t now = rad_mono_ns();
            bool bg_busy = false;
            for (int l = 0; l < n_lanes_; ++l) {
                if (lanes_.is_bg(l) && (busy[(size_t)l] || lanes_.inbox_n(l) > 0)) bg_busy = true;
                if (lane_relay[(size_t)l] && busy[(size_t)l]) bg_busy = true;   /* bit 32: a relay lane's BG step in flight */
                if (mg.on && l > 0 && l < lanes_.decode_n() && (pm & 32) && lanes_.inbox_n(l) > 0) bg_busy = true;
            }
            /* only time with work in flight counts (the pipeline idle between cells is neither state) */
            if (mg.last && mg.last_work) {
                const double dt = (double)(now - mg.last) / 1e9;
                mg.wall_s += dt;
                (mg.last_bg ? mg.bg_s : mg.nobg_s) += dt;
                if (mg.on) mg.merged_s += dt;
            }
            mg.last = now;
            mg.last_bg = bg_busy;
            /* bit 16: D11's hold acts while merged (LaneSet::bg_hold_ms), and a held newcomer is BG work: the lanes stay merged */
            lanes_.set_merge_hold_ms((pm & 16) && (pm & 3) ? mg_hold_ms : 0);
            bool held = false;
            if ((pm & 16) && (pm & 3) && !bg_busy) {
                held = lanes_.held_now() > 0;
                if (held) ++mg_held_rounds;
            }
            if (bg_busy || held) mg_bg_last = now;
            /* pp_merge_ms: merged that long after the last BG work */
            const uint64_t hyst = (uint64_t)pp_merge_ms_.load(std::memory_order_relaxed) * 1000000ull;
            const bool lingers = mg.on && !bg_busy && !held && hyst > 0 && mg_bg_last && now - mg_bg_last < hyst;
            if (lingers) ++mg_hyst_rounds;
            /* tp8 loop P81 (lever MLB, + 128 x N): bits 1 / 2 act only while the decode lanes' last steps decoded <= N sequences
             * (the lanes that are not parked: a parked lane's count is its last step's before the merge) */
            const int mlb_n = pm >> 7;
            bool mlb_over = false;
            if (mlb_n > 0) {
                int n = 0;
                for (int q = 0; q < n_lanes_; ++q)
                    if (!lanes_.is_bg(q) && !lanes_.parked(q)) n += sched_of(q).decoded_seqs();
                mlb_over = n > mlb_n;
                if (mlb_over && ((pm & 2) || bg_busy || held)) ++mlb_over_rounds;
            }
            const bool want = !mlb_over && ((pm & 2) || ((pm & 1) && (bg_busy || held || lingers)));
            bool dec_busy = false;   /* a decode lane has a step in flight */
            for (int l = 0; l < lanes_.decode_n(); ++l) dec_busy = dec_busy || busy[(size_t)l];
            if (want && !mg.on) {
                mg.on = true;
                mg.draining = true;
                mg.t_want = now;
                ++mg.merges;
                mg.note(lanes_.merge_into(0), true);   /* pick() names lane 0 from now; idle lanes' requests move at once */
            }
            if (mg.on && mg.draining) {
                if (dec_busy) {
                    hold0 = true;
                } else if (want) {
                    mg.note(lanes_.merge_into(0), true);
                    mg.draining = false;
                    mg.t_on = now;
                    ++mg.drains;
                    mg.drain_ms += (double)(now - mg.t_want) / 1e6;
                    pp_stamp("merge", 0, (int)lane_steps, mg.t_want, now);
                } else {   /* the BG work ended before the drain did: back to the split lanes */
                    mg.drain_ms += (double)(now - mg.t_want) / 1e6;
                    mg.note(lanes_.split_from(0), false);
                    mg.on = mg.draining = false;
                    ++mg.splits;
                    pp_stamp("split", 0, (int)lane_steps, mg.t_want, now);
                }
            } else if (mg.on && !want && !dec_busy) {
                mg.note(lanes_.split_from(0), false);
                mg.on = false;
                ++mg.splits;
                pp_stamp("split", 0, (int)lane_steps, mg.t_on ? mg.t_on : mg.t_want, now);
            } else if (mg.on && !busy[0] && lanes_.parked_live() > 0) {
                const LaneSet::MoveCounts c = lanes_.merge_into(0);   /* stragglers: a newcomer's piece came back */
                mg.sweeps += c.moved;
                mg.cards += c.cards;
            }
        }
        /* tp8 MERGE bit 32: while merged (drained), the parked lanes with nothing of their own take whole newcomers as BG lanes */
        const bool relay = merge_ok && (pm & 32) && mg.on && !mg.draining;
        lanes_.set_relay(relay);
        pp_relay_mask_ = 0;
        if (relay)
            for (int l = 1; l < lanes_.decode_n() && l < 32; ++l) pp_relay_mask_ |= 1u << l;
        const int lbp_v = fn4::lbp_pull_form(fn4::pp_lbp());   /* tp8 loop PREFILL round 97: 2 = lever LBO (SRB's order); D127: + 4 = LBL */
        const int lbk_k = fn4::lbp_cap(fn4::pp_lbp());          /* tp8 loop D141 (lever LBK): + 8 x K = the pull only under K busy BG lanes */
        const bool lbp_on = (lbp_v == 1 || lbp_v == 2) && lanes_.bg_lane() >= 0;   /* tp8 build lane LBP */
        if (lbp_on) lbp_seen = true;
        std::vector<int> todo;
        if (!kv_hold) {
            for (int k = 0; k < n_lanes_; ++k) todo.push_back((next + k) % n_lanes_);
            if (decode_first) {
                const std::vector<int> was = todo;
                /* idle lanes with decode rows alone first (a busy lane is skipped below wherever it stands), so a change of
                 * order is a decode lane put ahead of a lane with prompt rows */
                std::stable_partition(todo.begin(), todo.end(), [&](int l) { return !busy[(size_t)l] && !lanes_.prefill_pending(l); });
                if (todo != was) ++reordered;
            }
        }
        /* tp8 MERGE: a parked decode lane plans nothing and takes nothing (no planner order names it) */
        auto parked = [&](int m) { return mg.on && m != 0 && m < lanes_.decode_n(); };
        /* bit 32: a parked lane plans only its inbox (a whole newcomer lent to it) and only while it holds nothing of its own */
        auto relay_ready = [&](int m) { return relay && parked(m) && lanes_.inbox_n(m) > 0 && lanes_.live(m) == 0; };
        /* tp8 loop D113 (lever DHA): pp_lead_seg + 2097152 under RADIANCE_PP_LEAD_SEG, or (D117) fn4 pp_dha 1 with or without it */
        const bool dha_on = (lseg && (lsp_now() & 2097152) != 0) || fn4::pp_dha() == 1;
        if (dha_on) dha_seen = true;
        /* tp8 loop D113 (lever DHA): a planned step's head goes out here -- at once (every step as before), or later for a BG step DHA
         * holds (pp_lead_seg + 2097152) together with every prompt-carrying step planned behind it, in their plan order. The body is the
         * planning loop's issue block as it was (LSO's rule 1, the band / segment choice, lane_head or the first head segment, fifo). */
        auto issue_head = [&](int l, const RadBatch* b, uint64_t p0, uint64_t p1, const std::vector<size_t>& inbox0) -> int {
            lane_select(l);
            /* tp8 loop D95 (lever LSO): this step's requests (its prompt entries), and rule 1 -- before its head goes out (whole or a first
             * segment), a step still in head segments under LSO that carries one of them issues the rest of its head */
            {
                std::vector<uint64_t>& qs = lso_seqs[(size_t)l];
                qs.clear();
                for (const StepEntry& e : lsched().plan().e)
                    if (e.is_prefill) qs.push_back(e.seq);
                bool flushed = false;
                if (!qs.empty() && !(lso_mut & 1))
                    for (int o = 0; o < n_lanes_; ++o)
                        if (o != l && lsg[(size_t)o].lso && lsg[(size_t)o].st == kLsHead && lso_shares(lso_seqs[(size_t)o], qs)) {
                            ++lso_fl;
                            flushed = true;
                            if (const int rs = lso_flush(o); rs < 0) return fail_loop(rs);
                        }
                /* lane_head_seg selects its own lane: back to this one, whose plan the rest of this round reads (lsched()) */
                if (flushed) lane_select(l);
            }
            if (pp_tband_copy_) {   /* tp8 loop D46: the stretch this step's head sees (D32 / D45's: a BG lane busy or holding a newcomer) */
                bool bgb = false;
                for (int q = 0; q < n_lanes_; ++q)
                    if (lanes_.is_bg(q) && (busy[(size_t)q] || lanes_.inbox_n(q) > 0)) bgb = true;
                pp_tband_bg_ = bgb;
            }
            /* tp8 dev M9: a BG lane's step (M9b, RADIANCE_PP_LEAD_SEG_MIXED=1: also a decode lane's MIXED newcomer step that
             * carries and lends no piece): its head's first segment only, or its whole head where no head boundary is declared
             * or another pass holds the boundary ring (then its tail may still run in segments) */
            /* tp8 loop P28: a band step's head runs whole -- tp8 loop D36 (RADIANCE_PP_LEAD_SEG_BAND=1): in segments too, its last
             * one [s, h + k); the step's band is decided here once and handed to lane_head when its head runs whole after all */
            const int lsv = lsp_now(), lform = lsv & 7, lstride = std::max(1, (lsv >> 4) & 15);   /* tp8 loop D32 */
            const bool ltail_whole = (lsv & 8) != 0;   /* tp8 loop D40: + 8 = the tail whole */
            const int llflags = (lsv & 512) ? RAD_PP_LSEG_SP : 0;   /* tp8 loop D40: + 512 = the SP word on the head's segments */
            pp_band_off_ = (lsv & 256) != 0;   /* tp8 loop D36: + 256 = no band passes (pp_band_step reads it) */
            const bool relay_step = relay && parked(l);   /* tp8 MERGE bit 32: this step is a relay lane's BG step */
            /* D32's pp_lead_seg decides HOW a BG step's leader parts go (form / stride); MERGE's pp_merge bits 4 / 8 WHETHER (4: only with
             * the merge on, 8: never) */
            bool seg_step = lseg && lform != 0 && b->n_tok >= rf_rows && (lanes_.is_bg(l) || relay_step) && !(pm & 8) &&
                            (!(pm & 4) || (pm & 3) != 0);
            const int sband = seg_step ? pp_band_step(l, b) : -1;
            if (sband > 0 && !lseg_band) seg_step = false;
            /* tp8 loop D39: a tail band step runs whole -- tp8 loop D64: + 131072 = its HEAD in these segments, its tail whole (the
             * frame keeps the tail band flag, the follower's parts and the leader's tail are the band pass's; at --pp-cut 10,33
             * with D51 every fresh BG step is one, so without it LSP never segments a BG step there) */
            int stband = 0;
            if (seg_step && sband <= 0) {
                const int tj = pp_tband_step(l, b);
                if (tj > 0 && (lsv & 131072)) stband = tj;
                else if (tj > 0) seg_step = false;
            }
            if (seg_step && lform == 2 && !decode_live()) {   /* D32: no decode lane busy -> whole, as BEST */
                seg_step = false;
                ++lsp_whole;
            }
            /* tp8 loop D49b: + 1024 x N -- above N decoded sequences the parts run whole (form 0's program for this step) */
            const int lrows = (lsv >> 10) & 63;
            const bool load_whole = lseg && lform != 0 && lrows > 0 && decode_seqs() > lrows;
            if (seg_step && load_whole) {
                seg_step = false;
                ++lsp_load;
            }
            /* tp8 loop F81 (= QUEUE F75g, LSP's own position-order guard): a step in segments lets later heads / tails go between
             * its segments on rank 0's stream, so it may carry only rows no other step carries -- every prompt entry a WHOLE FRESH
             * prompt (context 0, its last row the prompt's last, no snapshot / cone replay). A piece of a longer prompt (the rest a
             * home lane lent, P23s's batched BG steps carry them: lq225 'all' step 43611 = 696 rows at context 30720 beside two
             * newcomers) runs its parts whole, in issue order = position order as every whole head. + 65536 = no guard (the F75 /
             * F81 form, the card's negative control). */
            const bool pos_guard = !(lsv & 65536);
            auto whole_fresh = [&]() {
                for (const StepEntry& e : lsched().plan().e)
                    if (e.is_prefill && (e.ctx_len != 0 || !e.produces_token || e.ckpt_restore >= 0 || e.cr_replay)) return false;
                return true;
            };
            /* tp8 loop D95 (lever LSO, + 524288 beside the guard): a step whose prompt entries are pieces of longer prompts with no
             * snapshot restore or cone replay runs in segments too, LSO's two rules keeping position order (not with P27's held
             * frames, RADIANCE_PP_LEAD_SEG_SHIP=1: a held frame could go after a later piece's) */
            bool lso_step = false;
            /* tp8 loop D95: + 1048576 = LSO's pieces ONLY -- a step of whole fresh prompts runs its parts whole (LSP's own segments
             * off), so an A/B of the bit moves the pieces alone (a c4 / c8 newcomer keeps BEST's whole parts: D49 / D49b's cost) */
            if (seg_step && (lsv & 1048576) && whole_fresh()) {
                seg_step = false;
                ++lso_fresh;
            }
            if (seg_step && pos_guard && !whole_fresh()) {
                bool piece_ok = (lsv & 524288) && !lseg_ship_;
                for (const StepEntry& e : lsched().plan().e)
                    if (e.is_prefill && (e.ckpt_restore >= 0 || e.cr_replay)) piece_ok = false;
                if (piece_ok) {
                    lso_step = true;
                } else {
                    seg_step = false;
                    ++lsp_pos;
                }
            }
            if (lseg && lform != 0 && lseg_mixed && !seg_step && !load_whole && !(pm & 8) && (lform == 1 || !lanes_.is_bg(l)) &&
                b->n_tok >= rf_rows && b->phase == RAD_PHASE_MIXED && (!pos_guard || whole_fresh())) {
                seg_step = true;
                for (const StepEntry& e : lsched().plan().e) seg_step = seg_step && e.home < 0;
                for (int m2 = 0; m2 < n_lanes_; ++m2) seg_step = seg_step && lanes_.inbox_n(m2) <= inbox0[(size_t)m2];
                seg_step = seg_step && lanes_.inbox_n(l) == 0;
            }
            /* tp8 loop P70 (DECODE pre-review 23.11.): a step with a snap_head entry runs its head whole -- its snapshot's head-layer
             * rows are saved at the end of lane_head (save_checkpoints(1)), which a head in segments (lane_head_seg) never reaches;
             * F81's position guard already keeps such a step whole (not a whole fresh prompt), pp_lead_seg + 65536 lifts that guard */
            if (seg_step)
                for (const StepEntry& e : lsched().plan().e) seg_step = seg_step && !e.snap_head;
            if (seg_step) {
                LSeg& s = lsg[(size_t)l];
                s = LSeg{};
                s.b = b;
                s.mixed = !lanes_.is_bg(l) && !relay_step;
                s.form = lform;
                s.stride = lstride;
                /* tp8 loop D64: a band step's tail whole -- + 262144 (D64b): in segments too, the first from t - j (X2's receive) */
                s.whole_tail = (stband > 0 && !(lsv & 262144)) || ltail_whole || lsp_kept(lseg_tb, lstride).empty();
                s.tband = stband;
                if (ltail_whole && !lsp_kept(lseg_tb, lstride).empty()) ++lsp_tw8;   /* tp8 loop D40 */
                s.lflags = llflags;
                s.ring = l % lseg_rings;
                s.band = std::max(0, sband);   /* tp8 loop D36 */
                s.lso = lso_step;              /* tp8 loop D95 */
                const std::vector<int32_t> hb = lsp_kept(lseg_hb, lstride);
                if (!hb.empty() && !lseg_ring_busy(s.ring) && !lseg_tail_waits(s.ring)) {
                    if (lseg_rings > 1 && lseg_ring_busy(1 - s.ring)) ++lsp_both;
                    int a = 0;
                    for (int32_t x : hb) { s.parts.emplace_back(a, (int)x); a = x; }
                    s.parts.emplace_back(a, cfg_.pp_cut_h + s.band);   /* tp8 loop D36: a band step's head ends at h + k */
                    if (const int hs = lane_head_seg(l, b, s.parts[0].first, s.parts[0].second, true, false, s.band, s.lflags, stband);
                        hs < 0)
                        return fail_loop(hs);
                    if (s.lflags) ++lsp_spseg;   /* tp8 loop D40 */
                    if (stband > 0) ++lsp_tbh;   /* tp8 loop D64 */
                    if (s.lso) ++lso_nh;         /* tp8 loop D95 */
                    if (rad_event_record(lev(l, 0), ranks_[0]->ctx.stream()) < 0) return fail_loop(RAD_E_DEVICE);
                    s.ship_s0 = pp_steps_shipped_;   /* tp8 loop P27 */
                    s.k = 1;
                    s.st = kLsHead;
                    ++lseg_parts;
                    lseg_last_ns = rad_mono_ns();
                } else {
                    pp_band_pre_ = sband;   /* tp8 loop D36: the band decided above (-1: none decided) */
                    if (const int hs = lane_head(l, b); hs < 0) return fail_loop(hs);
                    s.st = kLsHeadDone;
                }
                ++lseg_steps;
                if (s.mixed) ++lseg_msteps;
                if (s.lso) ++lso_n;   /* tp8 loop D95 */
            } else {
                pp_band_pre_ = sband;   /* tp8 loop D36: the band decided above (-1: lane_head decides) */
                if (const int hs = lane_head(l, b); hs < 0) return fail_loop(hs);
            }
            if (pph_) pph_close(l);   /* tp8 loop D60: the head issued */
            gaps.host_head(b, p0, p1, rad_mono_ns());
            gaps.head(fifo.empty(), lane_steps);
            lane_merged[(size_t)l] = mg.on && l == 0 ? 1 : 0;   /* tp8 MERGE */
            lane_relay[(size_t)l] = relay_step ? 1 : 0;
            if (relay_step) ++mg.relay_steps;
            busy[(size_t)l] = 1;
            held_once[(size_t)l] = 0;
            fifo.emplace_back(l, b);
            dbg_inf_record(l, b);   /* tp8 loop P97 round 91 (debug) */
            return RAD_OK;
        };
        /* tp8 loop D113 (lever DHA): the held heads go out in plan order once the decode steps each waits for left the fifo (or at the bound,
         * or with the switch off); a head held only for plan order goes right after the one before it. tp8 loop D120 (TEST note 09:12 25.11.:
         * lq330 x1d held a head 1,438 ms under a 200-ms bound): this check ran only at the round's end, after every lane's plan -- a round
         * whose plans walked the admission / ran eviction rounds (lq330 x1d: 102 plans of 0.25-1.80 s; the 1,438-ms hold = lane 0's 1,403.5-ms
         * plan of grow evictions) held the head through all of them. Now it also runs before each later plan of the round (`mid`): a head goes
         * there at the bound, or once each lane it waited for took its tail AND planned again this round (or has its next step in flight) --
         * the round-end rule's meaning (those lanes' next heads first), without the plans of the lanes after them. Order of issue only. */
        std::vector<char> dha_planned((size_t)n_lanes_, 0);
        /* mode: 0 the round's end (as D113), 1 before a later plan of the round, 2 while step 2 awaits a tail (the bound alone) */
        auto dha_release = [&](int mode) -> int {
            if (mode != 0 && dha_round_end) return RAD_OK;
            while (!dha_pend.empty()) {
                const uint64_t now = rad_mono_ns();
                const bool at_bound = now - dha_pend.front().t >= dha_bound_ns;
                if (dha_on && !at_bound) {
                    if (mode == 2 || dha_waits(dha_pend.front().wait)) break;
                    if (mode == 1) {   /* tp8 loop D120: the lanes it waited for have planned this round (or have a step in flight again) */
                        bool all = true;
                        for (const auto& w : dha_pend.front().wait)
                            all = all && (dha_planned[(size_t)w.first] || busy[(size_t)w.first]);
                        if (!all) break;
                    }
                }
                const DhaPend d = dha_pend.front();
                dha_pend.erase(dha_pend.begin());
                const double ms = (double)(now - d.t) / 1e6;
                dha_ms += ms;
                dha_ms_max = std::max(dha_ms_max, ms);
                dha_plans_max = std::max(dha_plans_max, d.plans);
                if (at_bound) ++dha_bound_n;
                if (mode == 1) {
                    ++dha_mid;
                    if (at_bound) ++dha_mid_bound;
                } else if (mode == 2) {
                    ++dha_s2;
                }
                ++dha_issued;
                const uint64_t i0 = dha_trace ? rad_mono_ns() : 0;
                if (const int rc = issue_head(d.l, d.b, d.p0, d.p1, d.inbox0); rc < 0) return rc;
                if (dha_trace)
                    RAD_INFO("two-node pipeline: DHA trace (RADIANCE_PP_DHA_TRACE, tp8 loop D120): lane %d step %lld held %.1f ms over %d round(s), "
                             "released %s%s after %d lane plan(s); its head's issue took %.1f ms", d.l, (long long)d.b->step, ms, d.rounds,
                             mode == 1 ? "before a later plan" : mode == 2 ? "in step 2" : "at the round's end", at_bound ? " at the bound" : "",
                             d.plans, (double)(rad_mono_ns() - i0) / 1e6);
            }
            return RAD_OK;
        };
        for (size_t at = 0; at < todo.size(); ++at) {
            const int l = todo[at];
            if (busy[(size_t)l]) continue;
            if ((parked(l) && !relay_ready(l)) || (l == 0 && hold0)) continue;
            if (lbp_test_hold_ns && !lanes_.is_bg(l) && lbp_commit_ns[(size_t)l] && rad_mono_ns() - lbp_commit_ns[(size_t)l] < lbp_test_hold_ns)
                continue;   /* tp8 build lane LBP's host bed only */
            if (decode_first && !held_once[(size_t)l] && lanes_.prefill_pending(l) && lanes_.inbox_n(l) == 0) {
                bool decode_in_flight = false;
                for (const auto& f : fifo) decode_in_flight = decode_in_flight || !lanes_.prefill_pending(f.first);
                if (decode_in_flight) {
                    held_once[(size_t)l] = 1;
                    ++held;
                    continue;
                }
            }
            std::vector<int> idle_after;
            {
                std::vector<int> order, relay_idle;
                for (int j = 1; j < n_lanes_; ++j) {
                    const int m = (l + j) % n_lanes_;
                    if (m == 0 && hold0) continue;   /* tp8 MERGE: it will not plan next */
                    if (parked(m)) {   /* tp8 MERGE: only as a relay lane (bit 32), after the idle BG lanes */
                        if (relay && !busy[(size_t)m] && lanes_.live(m) == 0) relay_idle.push_back(m);
                        continue;
                    }
                    if (!busy[(size_t)m]) { order.push_back(m); idle_after.push_back(m); }
                }
                for (int m : relay_idle) { order.push_back(m); idle_after.push_back(m); }
                for (const auto& f : fifo)
                    if (!parked(f.first) || (relay && lane_relay[(size_t)f.first])) order.push_back(f.first);
                if (lbp_on) planners_now = order;   /* tp8 build lane LBP: restored after a pull */
                lanes_.set_planners(std::move(order));
            }
            /* tp8 build lane (lever LBP, fn4 pp_lbp 1): an idle BG lane with an empty inbox about to plan -- each decode lane lends its
             * running LBG prompt's next piece to it NOW (Scheduler::lbp_pull: the walk its next plan would make), so the piece's head goes
             * out in this round, not after the home's next commit; one piece a pull, the decode lanes asked in order 0, 1, ... */
            bool lbk_cap_hit = false;
            if (lbp_on && lbk_k > 0 && lanes_.is_bg(l) && lanes_.inbox_n(l) == 0 && !mg.on) {
                /* tp8 loop D141 (lever LBK; FINDINGS DECODE ANSWER 10:0x 26.11., lq350-sta ilm3b): at most K BG lanes run pulled pieces --
                 * the pull waits while K OTHER BG lanes have a step in flight or a piece in their inbox; this lane plans its own work */
                int other = 0;
                for (int m = 0; m < n_lanes_; ++m)
                    if (m != l && lanes_.is_bg(m) && (busy[(size_t)m] || lanes_.inbox_n(m) > 0)) ++other;
                ++lbk_asks;
                if (other >= lbk_k) { lbk_cap_hit = true; ++lbk_skips; }
            }
            if (lbp_on && !lbk_cap_hit && lanes_.is_bg(l) && lanes_.inbox_n(l) == 0 && !mg.on) {
                lanes_.set_planners({ l });
                /* tp8 loop PREFILL round 97 (lever LBO, fn4 pp_lbp 2; FINDINGS PREFILL NOTE 16:24 25.11.: in lane order a 645k prompt took
                 * 71 % of an arm's BG rows and the cold rests behind it waited 47-112 s): the decode lanes asked fewest rows left first --
                 * each lane's least (Scheduler::lbp_least_left), ties in lane order -- and inside a lane the same order (SRB's) */
                std::vector<std::pair<int64_t, int>> ask;
                for (int d = 0; d < lanes_.decode_n() && d < n_lanes_; ++d) {
                    if (lanes_.is_bg(d)) continue;
                    const int64_t left = lbp_v == 2 ? sched_of(d).lbp_least_left() : 0;
                    if (lbp_v == 2 && left < 0) continue;   /* nothing a pull could lend there */
                    ask.emplace_back(left, d);
                }
                if (lbp_v == 2) std::stable_sort(ask.begin(), ask.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [left, d] : ask) {
                    (void)left;
                    int64_t rr = 0;
                    if (sched_of(d).lbp_pull(&rr, lbp_v == 2) > 0) {
                        ++lbp_pulls;
                        lbp_rows_n += rr;
                        if (lbp_v == 2) ++lbo_pulls;
                        break;
                    }
                }
                lanes_.set_planners(planners_now);
            }
            /* tp8 loop D120: a held head at its bound, or whose lanes planned, goes before this plan (a plan may walk / evict for a second) */
            if (!dha_pend.empty()) {
                if (const int rc = dha_release(1); rc < 0) return rc;
                if (!dha_pend.empty() && dha_test_plan_us) std::this_thread::sleep_for(std::chrono::microseconds(dha_test_plan_us));
            }
            lane_select(l);
            /* tp8 dev M9b: the inboxes before this plan (a plan that lends grows one: then its step is not segmented) */
            std::vector<size_t> inbox0;
            if (lseg_mixed)
                for (int m2 = 0; m2 < n_lanes_; ++m2) inbox0.push_back(lanes_.inbox_n(m2));
            const uint64_t p0 = rad_mono_ns();
            const RadBatch* b = lsched().step();
            const uint64_t p1 = rad_mono_ns();
            dha_planned[(size_t)l] = 1;   /* tp8 loop D120 */
            for (DhaPend& d : dha_pend) ++d.plans;
            if (pf_tl_) pf_tl_->plan_ms = (double)(p1 - p0) / 1e6;
            if (const std::string why = lanes_.broken(); !why.empty()) {
                RAD_ERR("two-node pipeline: %s -- the engine stops", why.c_str());
                return fail_loop(RAD_E_STATE);
            }
            if (pph_ && l < RAD_PP_MAX_LANES && pph_->t[l][0]) {   /* tp8 loop D60: the plan of the lane's next step */
                if (b) {
                    pph_->t[l][5] = p0;
                    pph_->t[l][6] = p1;
                } else {   /* the plan found nothing (the lane idles or waits): no chain */
                    pph_->t[l][0] = 0;
                    ++pph_->win_drop;
                    ++pph_->run_drop;
                }
            }
            if (!b) continue;
            if (t_on) phase_mark(PH_PLAN);
            /* tp8 loop D113 (lever DHA, pp_lead_seg + 2097152): a BG step of >= RADIANCE_PP_SEG_ROWS rows planned while decode lanes'
             * tails are ready (X2 landed: step 2 takes them next) keeps its head back until each of those steps left the fifo, so the decode lanes'
             * next heads go to rank 0's stream BEFORE it and their passes run on the follower while it runs here; every prompt-carrying
             * step planned behind a held one waits behind it (plan order = issue order among them: position order); decode-only steps
             * go at once. Order of issue only (rule A, as ready-first). */
            std::vector<std::pair<int, int>> dha_w;
            if (dha_on && lanes_.is_bg(l) && b->n_tok >= rf_rows) dha_w = dha_ready();
            if (dha_on && (!dha_pend.empty() || !dha_w.empty()) && dha_carries(b)) {
                dha_pend.push_back(DhaPend{ l, b, p0, p1, inbox0, rad_mono_ns(), std::move(dha_w) });
                busy[(size_t)l] = 1;
                held_once[(size_t)l] = 0;
                ++dha_held;
                next = (l + 1) % n_lanes_;
                todo.insert(todo.begin() + (ptrdiff_t)at + 1, idle_after.begin(), idle_after.end());
                continue;
            }
            if (!dha_pend.empty()) ++dha_ahead;   /* a decode-only head ahead of a held one */
            if (const int rc = issue_head(l, b, p0, p1, inbox0); rc < 0) return rc;
            next = (l + 1) % n_lanes_;
            /* the idle lanes it may have lent to plan next, in its order */
            todo.insert(todo.begin() + (ptrdiff_t)at + 1, idle_after.begin(), idle_after.end());
        }
        /* tp8 loop D113 (lever DHA): the round's end -- the held heads whose waited decode steps left the fifo (their lanes planned), at the
         * bound, or with the switch off (D120: dha_release; it also runs before each plan above) */
        if (const int rc = dha_release(0); rc < 0) return rc;
        mg.last_work = !fifo.empty();   /* tp8 MERGE: the next round's time counts only with work in flight */
        if (fifo.empty()) {
            mg.last_dec = 0;   /* tp8 MERGE: an idle pipeline is no decode stop */
            bgr.last = 0;   /* tp8 loop D32: idle time is neither state */
            step_batch_.store(nullptr, std::memory_order_release);
            drain_completed();
            sched_.publish(/*idle=*/true);
            for (auto& ls : lane_sched_) ls->publish(/*idle=*/true);
            bool deferred = sched_.has_deferred();
            for (auto& ls : lane_sched_) deferred = deferred || ls->has_deferred();
            if (deferred) {
                for (auto& rk : ranks_) (void)rad_stream_sync(rk->ctx.stream());
                sched_.release_deferred();
                for (auto& ls : lane_sched_) ls->release_deferred();
            }
            tier_tick();
            expire_tick(rad_mono_ns());
            loan_tick(/*idle=*/true);
            kvram_pair_lend_tick();   /* VRAM audit 26.11. (track K): no-op unless RADIANCE_KVRAM_LEND_PAIR=1 on a pipeline */
            /* Lever PIE (tp8 loop P132): the body enters ahead of the next prompt after RADIANCE_PP_PRB_IDLE_MS idle (every rank
             * parked: nothing in flight); and the PRB swaps' copy line */
            if (prb_mode_)
                if (const int pe = prb_idle_tick(rad_mono_ns()); pe < 0) return pe;
            if (idle < 200) ++idle;
            std::this_thread::sleep_for(std::chrono::microseconds(idle * 5));
            continue;
        }
        idle = 0;
        pie_since_ = 0;   /* lever PIE: work in flight ends the idle stretch */
        if (bgr_on) {   /* tp8 loop D32: this round's time by the state at its start */
            const uint64_t now = rad_mono_ns();
            bool bg_busy = false;
            for (int q = 0; q < n_lanes_; ++q)
                if ((lanes_.is_bg(q) && (busy[(size_t)q] || lanes_.inbox_n(q) > 0)) || (lane_relay[(size_t)q] && busy[(size_t)q]))
                    bg_busy = true;   /* tp8 MERGE: a relay lane's BG step counts as one */
            if (bgr.last) (bgr.last_bg ? bgr.bg_s : bgr.nobg_s) += (double)(now - bgr.last) / 1e9;
            bgr.last = now;
            bgr.last_bg = bg_busy;
            if (pp_ni_) pp_ni_->bg = bg_busy;   /* tp8 loop D45: the node-idle line's stretch (RADIANCE_PP_NODE_IDLE=2), the same state */
        }
        const bool two_in_flight = fifo.size() >= 2;
        /* 2. the oldest lane step's tail, its drafter, its commit (tp8 dev M4 ready-first: or a later one's, above) */
        size_t pick = 0;
        bool lseg_last = false;   /* tp8 dev M9: the pick is a BG step's last tail segment (with its sampler) */
        if (lseg && lseg_busy()) {
            /* tp8 dev M9: the BG step's next segment once its last one ran; its tail's first once its X2 landed */
            int adv = 0;
            /* tp8 loop D32 form 2: a step's tail that may go now (a decode tail whose X2 landed) goes before any BG segment due;
             * its lane's next head then goes at the next round's top, before that segment too */
            bool dfirst = false;
            for (const LSeg& q : lsg)
                if (q.st != kLsNone && q.form == 2) { dfirst = decode_ready(); break; }
            if (dfirst) ++lsp_first;
            for (int l = 0; l < n_lanes_ && adv == 0 && !dfirst; ++l) {
                LSeg& s = lsg[(size_t)l];
                if (s.st == kLsHead || (s.st == kLsTail && s.k + 1 < s.parts.size())) {
                    if (!lseg_seg_ok(s, l)) continue;
                    if (lseg_wait_ns && rad_mono_ns() - lseg_last_ns < lseg_wait_ns) continue;
                    const int s0 = s.parts[s.k].first, s1 = s.parts[s.k].second;
                    const bool last = s.st == kLsHead && s.k + 1 == s.parts.size();
                    const int rs = s.st == kLsHead ? lane_head_seg(l, s.b, s0, s1, false, last, s.band, s.lflags) : lane_tail_seg(l, s.b, s0, s1);
                    if (rs < 0) return fail_loop(rs);
                    if (s.st == kLsHead && s.lflags) ++lsp_spseg;   /* tp8 loop D40 */
                    ++lseg_parts;
                    lseg_last_ns = rad_mono_ns();
                    ++adv;
                    if (last && lseg_ship_) {
                        /* tp8 loop P27: the frame waits for this segment's run (its X1 sent) */
                        if (rad_event_record(lship_ev[(size_t)l], ranks_[0]->ctx.stream()) < 0) return fail_loop(RAD_E_DEVICE);
                        s.st = kLsHeadShip;
                        s.ship_ns = rad_mono_ns();
                        s.ship_s1 = pp_steps_shipped_;
                        s.parts.clear();
                        s.k = 0;
                    } else if (last) {
                        s.st = kLsHeadDone;
                        s.parts.clear();
                        s.k = 0;
                    } else {
                        if (rad_event_record(lev(l, (int64_t)s.k), ranks_[0]->ctx.stream()) < 0) return fail_loop(RAD_E_DEVICE);
                        ++s.k;
                    }
                } else if (s.st == kLsHeadShip) {
                    /* tp8 loop P27: ship the held frame once the head's last segment has run */
                    const uint64_t now = rad_mono_ns();
                    if (lship_wait_ns && now - s.ship_ns < lship_wait_ns) continue;
                    const int q = rad_event_query(lship_ev[(size_t)l]);
                    if (q < 0) return fail_loop(RAD_E_DEVICE);
                    if (q == 0) continue;
                    if (const int rs = pp_ship_release(l); rs < 0) return fail_loop(rs);
                    const uint64_t d = now - s.ship_ns;
                    ++lship_n;
                    lship_ns_sum += d;
                    lship_ns_max = std::max(lship_ns_max, d);
                    lship_ahead += pp_steps_shipped_ - 1 - s.ship_s0;
                    lship_late += pp_steps_shipped_ - 1 - s.ship_s1;
                    s.st = kLsHeadDone;
                    ++adv;
                } else if (s.st == kLsHeadDone && !s.whole_tail && x2_landed(l) && !lseg_ring_busy(s.ring)) {
                    if (!(lso_mut & 2) && !lso_tail_free(l)) {   /* tp8 loop D95 (LSO rule 2): an older step of one of its requests has its tail to take */
                        if (!s.lso_held) ++lso_tw;
                        s.lso_held = true;
                        continue;
                    }
                    if (s.form == 2 && !decode_live()) {   /* tp8 loop D32: no decode lane busy -> the tail whole */
                        s.whole_tail = true;
                        ++lsp_wtail;
                        continue;
                    }
                    int a = cfg_.pp_cut_t - s.tband;   /* tp8 loop D64b: a tail band step's tail from t - j */
                    if (s.tband > 0) ++lsp_tbt;
                    for (int32_t x : lsp_kept(lseg_tb, s.stride)) { s.parts.emplace_back(a, (int)x); a = x; }
                    s.parts.emplace_back(a, RAD_PP_SEG_END);
                    if (const int rs = lane_tail_seg(l, s.b, s.parts[0].first, s.parts[0].second); rs < 0) return fail_loop(rs);
                    if (lseg_rings > 1 && lseg_ring_busy(1 - s.ring)) ++lsp_both;
                    if (rad_event_record(lev(l, 0), ranks_[0]->ctx.stream()) < 0) return fail_loop(RAD_E_DEVICE);
                    s.k = 1;
                    s.st = kLsTail;
                    ++lseg_parts;
                    lseg_last_ns = rad_mono_ns();
                    ++adv;
                }
            }
            /* the tail to take now: the BG step's last segment (its previous one ran) or its whole tail (no tail boundary,
             * X2 landed); else the oldest other step whose X2 landed -- past a BG step only a decode step of its own
             * sequences (ready-first's rule); none: back to the top (plan, the next segment) */
            size_t want = SIZE_MAX;
            bool passed = false;
            for (size_t i = 0; i < fifo.size() && want == SIZE_MAX; ++i) {
                const int fl = fifo[i].first;
                const LSeg& s = lsg[(size_t)fl];
                if (s.st == kLsTail && s.k + 1 == s.parts.size()) {
                    if (lseg_seg_ok(s, fl)) { want = i; lseg_last = true; }
                    passed = true;
                    continue;
                }
                if (s.st == kLsHeadDone && s.whole_tail) {
                    if (x2_landed(fl) && !passed) want = i;
                    passed = true;
                    continue;
                }
                if (s.st != kLsNone) { passed = true; continue; }
                if (!x2_landed(fl)) {
                    if (!passed) break;   /* the oldest step: its tail first, once its X2 lands */
                    continue;
                }
                if (!passed || !carries_lent(fl)) want = i;
            }
            if (want == SIZE_MAX) {
                if (adv == 0) {
                    ++lseg_polls;
                    fn4::nap_us(20);   /* tp8 loop D61: a spin of 20 us under host_spin site 8 */
                }
                continue;
            }
            pick = want;
            if (lsg[(size_t)fifo[pick].first].st == kLsNone) {
                ++lseg_between;
                /* ... and inside a BG part: between two of its segments (not while it waits for its X2) */
                for (const LSeg& s : lsg)
                    if (s.st == kLsHead || (s.st == kLsTail && s.k > 0)) { ++lseg_inside; break; }
            }
            if (lseg_last) ++lseg_parts;
        } else if (ready_first && fifo.size() >= 2 && fifo.front().second->n_tok >= rf_rows &&
                   ((pm & 64) || !x2_landed(fifo.front().first))) {
            /* tp8 MERGE bit 64 (decode tails first): a later decode-only step whose X2 landed goes before the long pass even when the
             * long pass's X2 landed too -- its tail is a few ms on rank 0's stream where the long pass's tail + collect hold it ~100 ms
             * (lq187: the merged lane's tail taken 100-600 ms after its head behind BG tails / heads). Only the order of tails changes,
             * as ready-first's: a decode step of its own sequences reads only committed KV. */
            bool waited = false;
            for (;;) {
                /* tp8 loop D120: a held head at its bound goes while this waits (the follower may run a long pass for a second) */
                if (!dha_pend.empty())
                    if (const int rc = dha_release(2); rc < 0) return rc;
                if (!(pm & 64) && x2_landed(fifo.front().first)) break;
                for (size_t i = 1; i < fifo.size() && !pick; ++i)
                    if (x2_landed(fifo[i].first) && !carries_lent(fifo[i].first)) pick = i;
                if (pick) { if (x2_landed(fifo.front().first)) ++mg_tails_first; break; }
                if ((pm & 64) && x2_landed(fifo.front().first)) break;
                if (stopping_.load(std::memory_order_acquire) || (pp_link_ && !pp_link_->alive())) break;
                waited = true;
                fn4::nap_us(20);   /* tp8 loop D61: a spin of 20 us under host_spin site 8 */
            }
            if (waited) ++rf_waits;
            if (pick) ++rf_taken;
        }
        if (two_in_flight) ++rounds_two;
        /* tp8 loop D120: a held head at its bound goes before this tail's collect (the host waits there for the card); while one is held
         * and this tail's X2 has not landed (the follower runs a long pass ahead of it), the host waits for X2 here in 20-us naps instead of
         * in the collect, so the head goes at its bound (host bed: never taken -- 'at the bound while a tail was awaited' 0 in d113 / d117 /
         * d120: the host backend's collect is synchronous compute after X2 lands, 4-189 ms with a head held; its card effect is unmeasured) */
        if (!dha_pend.empty() && dha_on && !dha_round_end && lsg[(size_t)fifo[pick].first].st == kLsNone) {
            while (!dha_pend.empty() && !x2_landed(fifo[pick].first)) {
                if (const int rc = dha_release(2); rc < 0) return rc;
                if (dha_pend.empty() || stopping_.load(std::memory_order_acquire) || (pp_link_ && !pp_link_->alive())) break;
                fn4::nap_us(20);
            }
        }
        if (!dha_pend.empty())
            if (const int rc = dha_release(2); rc < 0) return rc;
        const uint64_t dha_c0 = dha_pend.empty() ? 0 : rad_mono_ns();   /* tp8 loop D120: a collect made while a head is held */
        const auto [lane, b] = fifo[pick];
        fifo.erase(fifo.begin() + (ptrdiff_t)pick);
        lso_seqs[(size_t)lane].clear();   /* tp8 loop D95: its tail taken (a step issued ahead below carries decode rows only) */
        /* tp8 dev M9: a BG step's last tail segment goes out with its sampler (lane_tail_issue reads tail_seg0_) */
        tail_seg0_ = lseg_last ? lsg[(size_t)lane].parts.back().first : 0;
        if (lsg[(size_t)lane].st != kLsNone) lsg[(size_t)lane] = LSeg{};
        const uint64_t tt0 = rad_mono_ns();   /* tp8 loop P6: the tail's host time (after a ready-first wait) */
        const RadBatch* nb = nullptr;         /* tp8 dev D10: the lane's next step, issued ahead */
        if (!tail_ahead_ && ia) {
            if (const int ts = lane_tail_issue(lane, b, so, cancel, t_on, false); ts < 0) return fail_loop(ts);
            if (ia_ok(lane, b, kv_due)) {
                lane_select(lane);
                /* the card's acceptance of this step, which ADV_TRUNK continues from: a block or serial drafter ran it
                 * behind the sampler (issue_*_drafter); without a drafter only a pipelining engine does */
                if (!block_drafting() && !serial_drafting() && !pipelining_) {
                    fal_arm((uint32_t)b->step, so);   /* RADIANCE_DRAFT_FORCE_AL: this ADV_ACCEPT's draw key = collect's */
                    if (const int ac = advance_all(ADV_ACCEPT, 0, false); ac < 0) return fail_loop(ac);
                }
                nb = lsched().step_next();
                if (!nb) ++ia_why[kIaNext];
                if (nb) {
                    /* its rows' token ids, positions and slots on the card behind this step's sampler (and drafter) */
                    if (const int as = advance_all(ADV_TRUNK, 0, false); as < 0) return fail_loop(as);
                    pp_ship_ahead_ = true;   /* round 2: the frame says so (the follower waits for its X1 off the card) */
                    const int hs = lane_head(lane, nb);
                    pp_ship_ahead_ = false;
                    if (hs < 0) return fail_loop(hs);
                }
            }
            if (!nb) ++ia_skip;
            /* tp8 loop D80: D10 took nothing -- a drafted decode lane's next step after the commit, in its drafter wait */
            if (!nb && post_ahead) {
                const int pw = kv_due ? 0 : (lanes_.is_bg(lane) || lane_relay[(size_t)lane] || mg.on) ? 1
                               : (b->phase != RAD_PHASE_DECODE || carries_lent(lane)) ? 2 : -1;
                if (pw >= 0) ++post_skip[pw];
                pp_post_want_ = pw < 0;
                if (pp_post_want_ && pp_tband_copy_) {   /* tp8 loop D46: the stretch this head sees, as the planning loop sets it */
                    bool bgb = false;
                    for (int q = 0; q < n_lanes_; ++q)
                        if (lanes_.is_bg(q) && (busy[(size_t)q] || lanes_.inbox_n(q) > 0)) bgb = true;
                    pp_tband_bg_ = bgb;
                }
            }
            pp_post_nb_ = nullptr;
            const int fs = lane_tail_finish(lane, b, so, t_on);
            pp_post_want_ = false;
            if (fs < 0) return fail_loop(fs);
            const bool post = !nb && pp_post_nb_;
            if (post) nb = pp_post_nb_;
            pp_post_nb_ = nullptr;
            if (nb) {
                lane_select(lane);
                lsched().promote_next();
                gaps.head(false, lane_steps);
                fifo.emplace_back(lane, nb);
                dbg_inf_record(lane, nb);   /* tp8 loop P97 round 91 (debug) */
                if (!post) ++ia_n;
            }
        } else if (!tail_ahead_) {
            if (const int ts = lane_tail(lane, b, so, cancel, t_on); ts < 0) return fail_loop(ts);
        } else {
            if (!s_out[(size_t)lane])
                if (const int ts = lane_tail_issue(lane, b, so, cancel, t_on, m_out[(size_t)lane] != 0); ts < 0)
                    return fail_loop(ts);
            /* tp8 dev 1b: the next lane step's model part, in head order, behind this one's drafter and step end; its
             * sampler goes out at the top of the next round, with nothing released between. tp8 loop FINDINGS F43: not
             * for a step whose save patches a snapshot inside its chunk (lever TI): the patch copies the CONV window from
             * the ids the rank's LAST part mapped, and a model part issued ahead has other lanes' parts after it */
            auto ti_inside = [&](int l) {
                if (!ti_capable_) return false;
                for (const StepEntry& e : sched_of(l).plan().e)
                    if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok < e.n_tokens - 1) return true;
                return false;
            };
            if (!fifo.empty() && !m_out[(size_t)fifo.front().first] && !ti_inside(fifo.front().first)) {
                if (const int ms = lane_tail_model(fifo.front().first, fifo.front().second); ms < 0) return fail_loop(ms);
                m_out[(size_t)fifo.front().first] = 1;
            }
            if (const int fs = lane_tail_finish(lane, b, so, t_on); fs < 0) return fail_loop(fs);
            m_out[(size_t)lane] = s_out[(size_t)lane] = 0;
        }
        tail_seg0_ = 0;
        busy[(size_t)lane] = nb ? 1 : 0;
        if (lbp_test_hold_ns && (size_t)lane < lbp_commit_ns.size()) lbp_commit_ns[(size_t)lane] = rad_mono_ns();   /* LBP's host bed */
        if (dha_c0) dha_s2_ms_max = std::max(dha_s2_ms_max, (double)(rad_mono_ns() - dha_c0) / 1e6);   /* tp8 loop D120 */
        if (bgr_on) {   /* tp8 loop D32: the decode tokens this commit emitted, by the state at the commit (MERGE's relay lane = BG) */
            const uint64_t now = rad_mono_ns();
            if (lanes_.is_bg(lane) || lane_relay[(size_t)lane]) {
                ++bgr.bg_commits;
            } else {
                int64_t tok = 0;
                const StepPlan& pl = sched_of(lane).plan();
                for (size_t i = 0; i < pl.e.size(); ++i) {
                    const StepEntry& e = pl.e[i];
                    if (e.home >= 0 || e.is_prefill || !e.produces_token) continue;
                    tok += 1 + (i < so.accepted.size() ? std::max<int32_t>(0, so.accepted[i]) : 0);
                }
                bool bg_now = false;
                for (int q = 0; q < n_lanes_; ++q)
                    if ((lanes_.is_bg(q) && (busy[(size_t)q] || lanes_.inbox_n(q) > 0)) || (lane_relay[(size_t)q] && busy[(size_t)q]))
                        bg_now = true;
                (bg_now ? bgr.tok_bg : bgr.tok_nobg) += tok;
                if (tok > 0) {
                    if (bgr.last_dec && bg_now && now - bgr.last_dec > 100000000ull) {
                        ++bgr.stops;
                        bgr.stop_ms += (double)(now - bgr.last_dec) / 1e6;
                    }
                    bgr.last_dec = now;
                }
            }
            if (now - bgr_line_ns >= bgr_every) {
                bgr_line(" so far");
                if (pp_tband_copy_) RAD_INFO("%s", tband_text(" so far").c_str());   /* tp8 loop D50: the tail band by cell */
                if (pp_t5_band_ + pp_t5_keep_ + pp_t5_fb_ > 0) RAD_INFO("%s", t5_text(" so far").c_str());   /* tp8 loop D51 */
                bgr_line_ns = now;
            }
        }
        if (pp_link_ && dch_n_ > 0) {   /* tp8 loop D35: the decode chain's host part, at the D32 line's period */
            const uint64_t now = rad_mono_ns();
            if (!dch_line_ns) dch_line_ns = now;
            if (now - dch_line_ns >= bgr_every) {
                RAD_INFO("two-node pipeline: decode chain on the leader host so far (tp8 loop D35): %s", dch_text().c_str());
                dch_line_ns = now;
                if (const std::string sl = fn4::spin_line(); !sl.empty())   /* tp8 loop D61 */
                    RAD_INFO("two-node pipeline: %s, since its last change (tp8 loop D61)", sl.c_str());
                if (const std::string sl = fn4::slack_line(); !sl.empty())   /* tp8 loop D63 */
                    RAD_INFO("two-node pipeline: %s, since its last change (tp8 loop D63)", sl.c_str());
                if (pph_) {   /* tp8 loop D60: the window since the last line */
                    const double ws = (double)(now - pph_->win_t0) / 1e9;
                    RAD_INFO("%s", pph_text(pph_->win, pph_->win_drop, fmt(" over the last %.1f s", ws).c_str(), ws).c_str());
                    if (pph_->level >= 2) {   /* tp8 loop D78 */
                        RAD_INFO("%s", pph_rtext(pph_->rwin, fmt(" over the last %.1f s", ws).c_str()).c_str());
                        pph_->rwin = PostPhases::RAcc{};
                    }
                    pph_->win = PostPhases::Acc{};
                    pph_->win_drop = 0;
                    pph_->win_t0 = now;
                }
            }
        }
        /* tp8 MERGE: the decode tokens this commit emitted (each decode row's sampled token + its accepted drafts), by the state
         * at the commit (a BG step in flight or not) and by the lane form the step ran in; a gap > 100 ms since the last decode
         * commit while a BG step is in flight is a full stop */
        if (mg_seen && merge_ok) {
            const uint64_t now = rad_mono_ns();
            if (lanes_.is_bg(lane) || lane_relay[(size_t)lane]) {
                ++mg.bg_commits;
            } else {
                int64_t tok = 0, rows = 0;
                const StepPlan& pl = sched_of(lane).plan();
                for (size_t i = 0; i < pl.e.size(); ++i) {
                    const StepEntry& e = pl.e[i];
                    if (e.home >= 0 || e.is_prefill || !e.produces_token) continue;
                    rows += e.n_tokens;
                    tok += 1 + (i < so.accepted.size() ? std::max<int32_t>(0, so.accepted[i]) : 0);
                }
                bool bg_now = false;
                for (int q = 0; q < n_lanes_; ++q)
                    if ((lanes_.is_bg(q) && (busy[(size_t)q] || lanes_.inbox_n(q) > 0)) || (lane_relay[(size_t)q] && busy[(size_t)q]))
                        bg_now = true;
                (bg_now ? mg.tok_bg : mg.tok_nobg) += tok;
                if (lane_merged[(size_t)lane]) { ++mg.steps_m; mg.tok_m += tok; mg.rows_m += rows; }
                else                           { ++mg.steps_s; mg.tok_s += tok; mg.rows_s += rows; }
                if (tok > 0) {
                    if (mg.last_dec && bg_now && now - mg.last_dec > 100000000ull) {
                        ++mg.stops;
                        mg.stop_ms += (double)(now - mg.last_dec) / 1e6;
                    }
                    mg.last_dec = now;
                }
            }
            if (now - mg_line_ns >= mg_line_every) {
                mg_line(" so far");
                mg_line_ns = now;
            }
        }
        lane_merged[(size_t)lane] = 0;
        lane_relay[(size_t)lane] = 0;
        gaps.host_tail(b, tt0, rad_mono_ns());
        gaps.tail(lane, b);
        if (++lane_steps == 1 || lane_steps % 4096 == 0) lanes_note(lane_steps, rounds_two);
        /* tp8 loop D91 (lever SAI): its counts (run so far) once a minute while it is on or has acted, so a cell's window is the
         * difference of two lines */
        if (pp_sai_n_ > 0 || pp_sai_kv_ > 0 || pp_sai_over_ > 0) {
            const uint64_t now = rad_mono_ns();
            if (now - sai_line_ns >= 60000000000ull) {
                RAD_INFO("two-node pipeline: %s over the run so far", pp_sai_text().c_str());
                sai_line_ns = now;
            }
        }
        /* tp8 dev D10 round 2: the counts (run so far) once a minute, so a cell's window is the difference of two lines */
        if (ia) {
            const uint64_t now = rad_mono_ns();
            if (lane_steps == 1 || now - ia_line_ns >= 60000000000ull) {
                ia_line(lane_steps == 1 ? "" : " over the run so far");
                if (post_ahead) post_line(lane_steps == 1 ? "" : " over the run so far");   /* tp8 loop D80 */
                ia_line_ns = now;
            }
        }
        /* tp8 dev M9: the counts (run so far) once a minute, as D10's */
        if (lbp_seen) {   /* tp8 build lane LBP: its counts at the D32 line's period, once the switch was set */
            const uint64_t now = rad_mono_ns();
            if (!lbp_line_ns) lbp_line_ns = now;
            if (now - lbp_line_ns >= bgr_every) {
                lbp_line(" so far");
                lbp_line_ns = now;
            }
        }
        if (lanes_.bg_lane() >= 0 && lanes_.bgn_seen()) {   /* tp8 loop D137 (lever BGN): its by-lane lends at the D32 line's period */
            const uint64_t now = rad_mono_ns();
            if (!bgn_line_ns) bgn_line_ns = now;
            if (now - bgn_line_ns >= bgr_every) {
                RAD_INFO("%s", bgn_text(lanes_, "so far").c_str());
                bgn_line_ns = now;
            }
        }
        if (lseg) {
            const uint64_t now = rad_mono_ns();
            if (now - lseg_line_ns >= bgr_every) {   /* tp8 loop D32: RADIANCE_PP_BGRATE_LINE_S's period (default 60 s, as before) */
                lseg_line(" so far");
                lseg_line_ns = now;
            }
        } else if (dha_seen) {   /* tp8 loop D117: DHA by fn4 pp_dha without RADIANCE_PP_LEAD_SEG -- its counts at the same period */
            const uint64_t now = rad_mono_ns();
            if (now - lseg_line_ns >= bgr_every) {
                dha_line(" so far");
                lseg_line_ns = now;
            }
        }
        if (lanes_.bg_hold_ms() > 0) {
            const uint64_t now = rad_mono_ns();
            if (now - hold_line_ns >= 60000000000ull) {
                hold_line();
                hold_line_ns = now;
            }
        }
        if (lanes_.bg_room() > 0 || lanes_.bg_coal() > 0 || bgst_seen) {   /* tp8 loop P23s: also once pp_bg_room was on; D146: BGC */
            bgst_seen = true;
            const uint64_t now = rad_mono_ns();
            if (now - bgst_line_ns >= 60000000000ull) {
                bgst_line(" so far");
                bgst_line_ns = now;
            }
        }
        gaps.minute(lane_steps);
        if (pp_ni_) pp_ni_->minute();
        if (drafter_short_ > 0) {   /* tp8 loop D18: once a minute */
            const uint64_t now = rad_mono_ns();
            if (now - sb_line_ns >= 60000000000ull) {
                short_block_line(" so far");
                sb_line_ns = now;
            }
        }
    }
    lanes_note(lane_steps, rounds_two);
    gaps.end(lane_steps);
    if (pp_ni_) pp_ni_->stop();
    if (tail_ahead_)
        RAD_INFO("two-node pipeline: %lld lane steps' model parts were issued ahead of the lane before them's collect "
                 "(RADIANCE_PP_TAIL_AHEAD=1)", (long long)tail_ahead_n_);
    if (decode_first)
        RAD_INFO("two-node pipeline: %lld planning rounds put a decode lane before a lane with prompt rows, %lld times a lane "
                 "with prompt rows waited a round behind a decode lane in flight (RADIANCE_PP_DECODE_FIRST=1)",
                 (long long)reordered, (long long)held);
    if (ready_first)
        RAD_INFO("two-node pipeline: %lld lane steps' tails went before an older long pass whose X2 had not landed, %lld "
                 "waits for a first X2 (RADIANCE_PP_READY_FIRST=1)", (long long)rf_taken, (long long)rf_waits);
    if (lseg) lseg_line("");
    else dha_line("");   /* tp8 loop D117: DHA by fn4 pp_dha alone (prints only if it ever ran) */
    if (lbp_seen) lbp_line(" over the run");   /* tp8 build lane LBP */
    if (bgr_on) bgr_line(" over the run");   /* tp8 loop D32 */
    if (bgr_on && pp_tband_copy_) RAD_INFO("%s", tband_text(" over the run").c_str());   /* tp8 loop D50 */
    if (pp_t5_band_ + pp_t5_keep_ + pp_t5_fb_ > 0) RAD_INFO("%s", t5_text(" over the run").c_str());   /* tp8 loop D51 */
    if (pp_link_ && dch_n_ > 0)                /* tp8 loop D35 */
        RAD_INFO("two-node pipeline: decode chain on the leader host over the run (tp8 loop D35): %s", dch_text().c_str());
    if (pph_) RAD_INFO("%s", pph_text(pph_->run, pph_->run_drop, " over the run", 0).c_str());   /* tp8 loop D60 */
    if (pph_ && pph_->level >= 2) RAD_INFO("%s", pph_rtext(pph_->rrun, " over the run").c_str());   /* tp8 loop D78 */
    if (pp_draft_ship_)   /* tp8 loop D79 */
        RAD_INFO("two-node pipeline: drafter builds shipped at the drafter wait over the run (tp8 loop D79): %lld flushes, %lld builds, "
                 "%.3f ms a flush", (long long)pp_dship_n_, (long long)pp_dship_builds_, pp_dship_n_ ? pp_dship_ms_ / (double)pp_dship_n_ : 0.0);
    if (pp_tband_on_) RAD_INFO("two-node pipeline: %lld lane steps ran as tail band passes (RADIANCE_PP_TAIL_BAND=1, tp8 loop D39); "
                               "%lld fresh BG steps ran W(h, t)'s under fn4 pp_tband 0; %lld of the tail band passes carried a later chunk "
                               "(pp_tband 2, D39b); pp_tband 6 (lever CBD, tp8 loop P170): %lld long cold prompt steps banded, %lld "
                               "prompt-only steps kept W(h, t)'s", (long long)pp_tband_n_, (long long)pp_tband_off_n_, (long long)pp_tband_cont_n_,
                               (long long)pp_tband_cold_n_, (long long)pp_tband_cold_keep_);
    if (pp_tband_copy_) RAD_INFO("two-node pipeline: %lld decode lanes' steps ran as tail band passes while a BG step was in flight "
                                 "(pp_tband 3, tp8 loop D46); %lld such steps kept W(h, t)'s for a sequence whose band state the leader "
                                 "does not hold; %zu sequences held; %lld of the band passes had no BG step in flight (pp_tband 4, "
                                 "tp8 loop D50), %lld clean-stretch decode steps kept W(h, t)'s at a decode load <= N (4 + 1024 x N)",
                                 (long long)pp_tband_dec_n_, (long long)pp_tband_dec_skip_, pp_tcopy_seq_.size(),
                                 (long long)pp_tband_dec_clean_, (long long)pp_tband_dec_low_);
    if (pp_rband_l() > 0)
        RAD_INFO("two-node pipeline: %lld lane steps ran as reverse (head band) passes, %lld rows, the follower from layer %d (tp8 loop P41); "
                 "%lld lone prompt chunks kept W(h, t)'s for a sequence the follower's layer-%d window copy may miss, %lld as the chunk "
                 "before the last (pp_rband + 256); %lld lane steps crossed X1 in the keys form", (long long)pp_rband_n_,
                 (long long)pp_rband_rows_, pp_rband_l(), (long long)pp_rband_unclean_, pp_rband_l(), (long long)pp_rband_end_,
                 (long long)pp_rkeys_n_);
    if (pp_band_on_) RAD_INFO("two-node pipeline: %lld lane steps ran as band passes (RADIANCE_PP_BAND=1, tp8 loop P28); %lld fresh BG steps ran "
                              "W(h, t)'s under RADIANCE_PP_BAND_MIN_SEQS=%lld", (long long)pp_band_n_, (long long)g_band_low,
                              (long long)g_band_min_seqs);
    if (lseg_band) RAD_INFO("two-node pipeline: %lld band steps ran their head in segments (RADIANCE_PP_LEAD_SEG_BAND=1, tp8 loop D36)",
                            (long long)pp_band_seg_n_);
    if (pp_band_on_ && pp_band_off_n_ > 0)
        RAD_INFO("two-node pipeline: %lld fresh BG steps ran W(h, t)'s under pp_lead_seg + 256 (no band passes, tp8 loop D36)",
                 (long long)pp_band_off_n_);
    if (lanes_.bg_room() > 0 || lanes_.bg_coal() > 0 || bgst_seen) bgst_line(" over the run");
    if (mg_seen && merge_ok) mg_line(" over the run");   /* tp8 MERGE */
    if (ia) ia_line(" over the run");
    if (post_ahead) post_line(" over the run");   /* tp8 loop D80 */
    if (pp_sai_n_ > 0 || pp_sai_kv_ > 0 || pp_sai_over_ > 0 || fn4::ship_after_issue())
        RAD_INFO("two-node pipeline: %s over the run", pp_sai_text().c_str());   /* tp8 loop D91 */
    short_block_line(" over the run");   /* tp8 loop D18 */
    if (prb_mode_) plg_line("the stop", true);   /* tp8 loop D203 (lever PLG): only when it ever acted */
    if (fal_.on) fal_note(true);   /* RADIANCE_DRAFT_FORCE_AL: the realized AL by depth at the stop */
    if (dbg_inf_mode_ > 0) {   /* tp8 loop P97 round 91 (debug) */
        std::lock_guard<std::mutex> lk(dbg_inf_mu_);
        std::string by;
        for (const auto& [site, n] : dbg_inf_sites_) by += fmt("%s%s %lld", by.empty() ? " (KVManager::" : ", ", site.c_str(), (long long)n);
        if (!by.empty()) by += ")";
        RAD_INFO("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%d (tp8 loop P97): %lld lane steps tracked (up to %lld blocks a step); "
                 "%lld blocks went free while a step in flight writes them%s; %lld blocks a host-tier restore chain wrote while a step in "
                 "flight writes them; %lld blocks a host-tier write-back gathered while a step in flight writes them", dbg_inf_mode_,
                 (long long)dbg_inf_steps_, (long long)dbg_inf_max_, (long long)dbg_inf_freed_, by.c_str(), (long long)dbg_inf_restored_,
                 (long long)dbg_inf_wb_);
        RAD_INFO("two-node pipeline: RADIANCE_DEBUG_PP_INFLIGHT=%d (tp8 loop P97 round 92): %lld blocks a lane step wrote while their "
                 "host-tier write-back gather was not landed (W2)", dbg_inf_mode_, (long long)dbg_inf_wb2_);
        if (dbg_inf_defer_ > 0)   /* tp8 loop P97 round 92 */
            RAD_INFO("two-node pipeline: RADIANCE_KV_TIER_WB_DEFER=%d (tp8 loop P97): %lld write-back entr%s deferred to a later tick in "
                     "%lld tick(s) (a step in flight wrote their blocks%s)", dbg_inf_defer_, (long long)dbg_inf_deferred_,
                     dbg_inf_deferred_ == 1 ? "y" : "ies", (long long)dbg_inf_defer_ticks_,
                     dbg_inf_defer_ == 2 ? ", or the host control's first write-back of each entry" : "");
    }
    if (wb_fence_ == 1) {   /* tp8 loop P97 round 92 */
        RAD_INFO("host KV tier: RADIANCE_KV_TIER_WB_FENCE=1 (tp8 loop P97): %lld write-back batch(es) fenced on every rank's compute "
                 "stream", (long long)wb_fenced_);
    }
    return RAD_OK;
}

/* The tail of lane `lane`'s step `b`, whose head is out: Engine::step_loop's step from its sampler's
 * staging on, released as the leader's part from stage_recv X2 (kIssueAll), then its drafter, its
 * collect and commit -- with lsched() this lane's scheduler throughout. */
int Engine::lane_tail(int lane, const RadBatch* b, StepOut& so, std::vector<uint64_t>& cancel, bool t_on) {
    if (const int is = lane_tail_issue(lane, b, so, cancel, t_on, false); is < 0) return is;
    return lane_tail_finish(lane, b, so, t_on);
}

/* tp8 dev 1b: the tail's model part alone (kIssueModel: X2's receive, layers t.., the head's logits; no sampler), issued
 * ahead of its sampler as Engine::issue_ahead issues one machine's next step. Nothing is released between it and its
 * sampler part (step_loop_lanes): the arena level and every buffer the model part wrote are the sampler's. */
int Engine::lane_tail_model(int lane, const RadBatch* b) {
    lane_select(lane);
    prb_tail_rel_ = true;   /* lever PRB: a tail release */
    const int ps0 = prepare_release(b, /*switches=*/false);
    prb_tail_rel_ = false;
    if (const int ps = ps0; ps < 0) return ps;
    pp_set_pass(lane, RAD_PP_PART_TAIL, 0, 0, 0, 0, pp_tband_of(lane));   /* tp8 loop D39: from t - j on a tail band step */
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(b, std::memory_order_release);
    const uint64_t t0 = pp_stamps_ ? rad_mono_ns() : 0;
    if (pp_ni_) {
        pp_ni_->tag(PpNodeIdle::kPartTailModel, b->phase, b->n_seq, b->n_tok);   /* tp8 loop D68 */
        pp_ni_->begin();              /* tp8 dev D8 */
    }
    barrier_->arrive_and_wait();      /* release the ranks */
    barrier_->arrive_and_wait();      /* and wait for them */
    if (pp_ni_) pp_ni_->end();
    if (pp_stamps_) {
        const RadPpRing* x2 = pp_recv_[lane * RAD_PP_N_RINGS + RAD_PP_X2];
        const uint64_t t1 = rad_mono_ns();
        pp_stamp("tail", lane, b->step, x2 && x2->taken_ns > t0 ? x2->taken_ns : t0, t1);
    }
    pp_set_pass(lane, RAD_PP_PART_WHOLE);
    ++tail_ahead_n_;
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) RAD_ERR("lane %d step %d's model part, issued ahead, failed: %s -- the engine cannot continue", lane, b->step,
                        rad_strerror(st));
    return st;
}

/* tp8 dev M9: one segment [s0, s1) of a BG lane step's head part. The first takes what lane_head takes before its release
 * (the fresh states, the release with its switches, the prefix restores) and holds the step's frame; the last ships it
 * (the follower then issues its pass, which waits on its card for X1 as always) and ends with X1's send. */
int Engine::lane_head_seg(int lane, const RadBatch* b, int s0, int s1, bool first, bool last, int band, int lflags, int tband) {
    lane_select(lane);
    if (first) {
        clear_fresh_states();
        if (const int ps = prepare_release(b); ps < 0) return ps;
        if (!pp_trunk_pending_[lane]) {
            RAD_ERR("two-node pipeline: lane %d's step %d was released without its build", lane, b->step);
            return RAD_E_STATE;
        }
        pp_trunk_pending_[lane] = false;
        /* tp8 loop D39: a segmented step is no tail band step -- tp8 loop D64 (pp_lead_seg + 131072): unless the lane loop
         * decided its tail band j (never beside a head band): then as lane_head's, the lane keeps j for its (whole) tail */
        if (band > 0) tband = 0;
        if (!tband) {   /* the published order of these notes for a segmented step */
            if ((size_t)lane < pp_tband_lane_.size()) pp_tband_lane_[(size_t)lane] = 0;
            pp_tband_note(lane, 0);   /* tp8 loop D39b: its prompts' later chunks run W(h, t)'s */
        }
        pp_rband_note(lane, 0, 0);   /* tp8 loop P41: a segmented step is no reverse pass and crosses no keys: its prompts drop */
        RAD_TRY(restore_checkpoints());
        RAD_TRY(kvram_step(lane));   /* KVRAM: before the first segment and the held frame */
        /* tp8 loop D36: a band step's held frame says so (flags bit 2: the follower's parts start at h + k); D64: a tail band
         * step's (flags bit 3: the follower's parts end at t - j) */
        pp_ship_band_ = band;
        pp_ship_tband_ = tband;
        const int hs = pp_ship_hold(b, lane);
        pp_ship_band_ = 0;
        pp_ship_tband_ = 0;
        if (hs < 0) return hs;
        if (tband) {   /* tp8 loop D64: lane_head's order -- the frame made, then the lane's j and the notes */
            if ((size_t)lane < pp_tband_lane_.size()) pp_tband_lane_[(size_t)lane] = tband;
            ++pp_tband_n_;
            pp_tband_note(lane, tband);
        }
        if (band) {
            ++pp_band_n_;
            ++pp_band_seg_n_;
        }
        /* lever CBL (tp8 loop P172): a segmented step's first segment as lane_head -- a band step's weights back before its ranks
         * issue (its tail reads them), any other step may lend */
        if (bw_capable_)
            if (const int bh = bw_head(lane, tband); bh < 0) return bh;
    } else if (const int ps = prepare_release(b, /*switches=*/false); ps < 0) {
        return ps;
    }
    if (last && !lseg_ship_) RAD_TRY(pp_ship_release(lane));   /* tp8 loop P27: else the lane loop ships it after the run */
    /* tp8 loop D36: every segment of a band step is the band pass's (the plugin's X1 at h + k, the band layers in the last
     * segment [s, h + k)) */
    pp_set_pass(lane, RAD_PP_PART_HEAD, s0, s1, band, lflags);   /* tp8 loop D40: RAD_PP_LSEG_SP with pp_lead_seg + 512 */
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(b, std::memory_order_release);
    const uint64_t t0 = pp_stamps_ ? rad_mono_ns() : 0;
    if (pp_ni_) {
        pp_ni_->tag(PpNodeIdle::kPartHeadSeg, b->phase, b->n_seq, b->n_tok);   /* tp8 loop D68 */
        pp_ni_->begin();              /* tp8 dev D8 */
    }
    barrier_->arrive_and_wait();      /* release the ranks */
    barrier_->arrive_and_wait();      /* and wait for them */
    if (pp_ni_) pp_ni_->end();
    /* tp8 loop D32: a BG head segment's issue (host release to return; readers count 'hseg' apart from 'head') */
    if (pp_stamps_) pp_stamp("hseg", lane, b->step, t0, rad_mono_ns());
    pp_set_pass(lane, RAD_PP_PART_WHOLE);
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0)
        RAD_ERR("lane %d step %d's head segment [%d, %d) failed: %s -- the engine cannot continue", lane, b->step, s0, s1,
                rad_strerror(st));
    return st;
}

/* tp8 dev M9: one model-part segment [s0, s1) of a BG lane step's tail (s0 == t: from X2's receive), not the last one (that
 * one goes with the sampler: lane_tail_issue from tail_seg0_) */
int Engine::lane_tail_seg(int lane, const RadBatch* b, int s0, int s1) {
    lane_select(lane);
    prb_tail_rel_ = true;   /* lever PRB: a tail release */
    const int ps0 = prepare_release(b, /*switches=*/false);
    prb_tail_rel_ = false;
    if (const int ps = ps0; ps < 0) return ps;
    pp_set_pass(lane, RAD_PP_PART_TAIL, s0, s1, 0, 0, pp_tband_of(lane));
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(b, std::memory_order_release);
    const uint64_t t0 = pp_stamps_ ? rad_mono_ns() : 0;
    if (pp_ni_) {
        pp_ni_->tag(PpNodeIdle::kPartTailSeg, b->phase, b->n_seq, b->n_tok);   /* tp8 loop D68 */
        pp_ni_->begin();              /* tp8 dev D8 */
    }
    barrier_->arrive_and_wait();      /* release the ranks */
    barrier_->arrive_and_wait();      /* and wait for them */
    if (pp_ni_) pp_ni_->end();
    if (pp_stamps_) pp_stamp("tseg", lane, b->step, t0, rad_mono_ns());   /* tp8 loop D32 */
    pp_set_pass(lane, RAD_PP_PART_WHOLE);
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0)
        RAD_ERR("lane %d step %d's tail segment [%d, %d) failed: %s -- the engine cannot continue", lane, b->step, s0, s1,
                rad_strerror(st));
    return st;
}

/* The tail's release (its model part too unless `model_done`), its drafter's passes and its step end. */
int Engine::lane_tail_issue(int lane, const RadBatch* b, StepOut& so, std::vector<uint64_t>& cancel, bool t_on,
                            bool model_done) {
    lane_select(lane);
    const StepPlan& plan = lsched().plan();
    /* tp8 loop P7: this chunk's tail on the timeline (the default path: its model part not issued ahead) */
    PfTimeline::Prompt* pfp = nullptr;
    uint64_t pf_seq = 0, pft0 = 0;
    int pf_ci = -1;
    if (pf_tl_ && !model_done) {
        auto it = pf_tl_->by_step.find(b->step);
        if (it != pf_tl_->by_step.end()) {
            auto pit = pf_tl_->by_seq.find(it->second.first);
            if (pit != pf_tl_->by_seq.end()) {
                pfp = &pit->second;
                pf_seq = it->second.first;
                pf_ci = it->second.second;
                pft0 = rad_mono_ns();
            }
        }
    }
    so.reqs.clear();
    so.first_row.assign(plan.e.size(), -1);
    int32_t logit_row = 0;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token) continue;
        so.first_row[i] = logit_row;
        logit_row += 1 + e.n_spec;
        so.reqs.push_back(const_cast<Request*>(e.req));
    }
    so.n_rows = logit_row;
    if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return ss;

    /* As step_loop's stage_sampler. */
    auto stage_sampler = [&]() -> int {
        if (so.reqs.empty() || embedding_) return RAD_OK;
        for (Request* rq : so.reqs) {
            if (!rq) continue;
            bool failed = false;
            for (auto& rk : ranks_) {
                if (rk->sampler.has_request(rq->id)) continue;
                std::string err;
                if (rk->sampler.begin_request(rq->id, rq->sp, &err) < 0) {
                    RAD_ERR("sampler: request %llu could not be started: %s; cancelling it",
                            (unsigned long long)rq->id, err.c_str());
                    failed = true;
                    break;
                }
            }
            if (failed) {
                for (auto& rk : ranks_) rk->sampler.end_request(rq->id);
                cancel.push_back(rq->id);
                continue;
            }
            rq->speculation_fixed = ranks_[0]->sampler.speculation_fixed(rq->id);
        }
        if (t_on) phase_mark(PH_BEGIN);
        if (mtp_couple_)
            for (const StepEntry& e : plan.e) {
                if (!e.produces_token || !e.ngram || e.n_spec <= 0) continue;
                ++couple_n_lookup_;
                for (auto& rk : ranks_) {
                    const int cs = rk->sampler.set_mtp_couple(e.seq, nullptr, 0);
                    if (cs < 0 && cs != RAD_E_NOTFOUND) return cs;
                }
            }
        for (auto& rk : ranks_) {
            const int s = rk->sampler.build_step(so.reqs, b->step);
            if (s < 0) { RAD_ERR("sampler build_step: %s", rad_strerror(s)); return s; }
            for (uint64_t id : rk->sampler.take_failed()) cancel.push_back(id);
        }
        if (t_on) phase_mark(PH_BUILD);
        return RAD_OK;
    };

    static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
    /* tp8 loop D128 (DECODE round 112, log only): RADIANCE_LOG_STEPS=2 also names every prompt entry past the first 8 (the prompt entries
     * sit after a MIXED step's decode entries, so beside >= 8 decode rows they were never shown: 62 of lq337 K's 78 MIXED steps that
     * match no prompt line), in the same '[i] slot= q= ctx=' form; 1 / any other value = today's line */
    static const bool log_steps_all = [] {
        const char* e = std::getenv("RADIANCE_LOG_STEPS");
        return e && e[0] == '2' && !e[1];
    }();
    if (log_steps) {
        std::string s = fmt("lane %d step %d %s n_seq=%lld n_tok=%lld", lane, b->step,
                            b->phase == RAD_PHASE_PREFILL ? "prefill" : b->phase == RAD_PHASE_DECODE ? "decode" : "MIXED",
                            (long long)b->n_seq, (long long)b->n_tok);
        for (int i = 0; i < b->n_seq && i < 8; ++i)
            s += fmt("  [%d] slot=%d q=%d ctx=%d%s", i, plan.e[(size_t)i].slot, plan.e[(size_t)i].n_tokens,
                     plan.e[(size_t)i].ctx_len, plan.e[(size_t)i].home >= 0 ? fmt(" (lane %d's)", plan.e[(size_t)i].home).c_str() : "");
        if (log_steps_all)
            for (int i = 8; i < b->n_seq && (size_t)i < plan.e.size(); ++i)
                if (plan.e[(size_t)i].is_prefill)
                    s += fmt("  [%d] slot=%d q=%d ctx=%d%s", i, plan.e[(size_t)i].slot, plan.e[(size_t)i].n_tokens, plan.e[(size_t)i].ctx_len,
                             plan.e[(size_t)i].home >= 0 ? fmt(" (lane %d's)", plan.e[(size_t)i].home).c_str() : "");
        RAD_INFO("%s", s.c_str());
    }
    if (t_on) phase_mark(PH_PRE);

    {
        std::lock_guard<std::mutex> lk(build_mu_);
        build_ready_  = false;
        build_status_ = RAD_OK;
    }
    /* The tail's release: the arena level and the follower pools for its rows, no switch change. tp8 dev 1b: its model
     * part went ahead (lane_tail_model), so this release issues the sampler alone, at the level that part set. */
    if (!model_done) {
        prb_tail_rel_ = true;   /* lever PRB: a tail release */
        const int ps0 = prepare_release(b, /*switches=*/false);
        prb_tail_rel_ = false;
        if (const int ps = ps0; ps < 0) return ps;
        /* tp8 dev M9: the last of a BG step's tail segments (from boundary tail_seg0_ to the end) with its sampler */
        pp_set_pass(lane, RAD_PP_PART_TAIL, tail_seg0_, tail_seg0_ > 0 ? RAD_PP_SEG_END : 0, 0, 0, pp_tband_of(lane));   /* tp8 loop D39 */
        issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
    } else {
        issue_what_.store(kIssueSampler, std::memory_order_release);
    }
    step_batch_.store(b, std::memory_order_release);
    const uint64_t t0 = pp_stamps_ ? rad_mono_ns() : 0;
    if (pfp) {
        if (pf_ci >= 0 && (size_t)pf_ci < pfp->ch.size()) pfp->ch[(size_t)pf_ci].hc_ns = rad_mono_ns();   /* tp8 loop R78 */
        pf_tl_->mark(PfTimeline::kC, pf_seq, pf_ci);
    }
    if (pp_ni_) {   /* tp8 loop D68: the tail with its logits + sampler (the sampler alone when its model part went ahead) */
        pp_ni_->tag(model_done ? PpNodeIdle::kPartSampler : PpNodeIdle::kPartTail, b->phase, b->n_seq, b->n_tok);
        pp_ni_->begin();              /* tp8 dev D8: the tail, its drafter and its step end */
    }
    barrier_->arrive_and_wait();      /* release the ranks */
    int bst = RAD_OK;
    {
        bst = stage_sampler();
        {
            std::lock_guard<std::mutex> lk(build_mu_);
            build_ready_  = true;
            build_status_ = bst;
        }
        build_cv_.notify_all();
    }
    barrier_->arrive_and_wait();      /* wait for them */
    /* busy from X2's arrival (rank 0 took it) to the join; the wait for X2 before it is not */
    if (pp_stamps_ && !model_done) {
        const RadPpRing* x2 = pp_recv_[lane * RAD_PP_N_RINGS + RAD_PP_X2];
        const uint64_t t1 = rad_mono_ns();
        pp_stamp("tail", lane, b->step, x2 && x2->taken_ns > t0 ? x2->taken_ns : t0, t1);
    }
    /* The drafter's passes behind the tail cross nothing: a whole pass of the lane. */
    pp_set_pass(lane, RAD_PP_PART_WHOLE);
    if (prb_mode_ && tfl_step_ >= 0)   /* lever TFL (tp8 loop P134): the tail fill goes back behind this tail's kernels */
        if (const int pt = prb_tail_issued(b); pt < 0) return pt;
    if (bw_capable_)   /* lever CBL (tp8 loop P172): a band step's tail issued -- a mark behind it on every rank */
        if (const int bt = bw_tail_issued(lane); bt < 0) return bt;
    if (t_on) phase_mark(PH_RANKS);
    /* tp8 S5 review: a row the sampler refused may be another lane's (a newcomer's last piece, which
     * samples its first token here): the cancel goes to the lane holding the request, or the request
     * would commit a token its sampler never staged. */
    for (uint64_t id : cancel) {
        Scheduler* o = lanes_.owner(id);
        (o ? *o : lsched()).cancel(id);
    }
    cancel.clear();
    if (bst < 0) return bst;
    int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("lane %d step %d failed: %s -- the engine cannot continue", lane, b->step, rad_strerror(st));
        return st;
    }
    if (!(block_drafting() && drafter_snap_)) RAD_TRY(save_checkpoints(2));   /* tp8 loop P70: 2 = 0 without snap_head entries */
    if (t_on) phase_mark(PH_SAVE);
    /* tp8 loop D68b: the drafter + step end as a part of its own in the parts line (a continuation mark; ranks parked: after the join) */
    if (pp_ni_) pp_ni_->begin_more(PpNodeIdle::kPartDrafter, b->phase, b->n_seq, b->n_tok);
    st = block_drafting() ? issue_block_drafter(b->step, so) : issue_serial_drafter(b->step, so);
    if (st < 0) return st;
    if (pfp) {
        pf_tl_->mark(PfTimeline::kD, pf_seq, pf_ci);
        pfp->tissue += (double)(rad_mono_ns() - pft0) / 1e6;
        ++pfp->nt;
    }
    RAD_TRY(stream_probe_issue(b));
    RAD_TRY(mark_step_end(b, so));
    /* tp8 dev 1b: the scored rows' copies here, before another lane's model part can follow on the stream (a no-op
     * outside --kld-record; with nothing between, the copies sit where collect's score_rows put them) */
    if (cfg_.kld()) RAD_TRY(score_rows_issue(b, so));
    if (pp_ni_) pp_ni_->end();
    return RAD_OK;
}

/* The tail's collect, commit and drafter finish (lane_tail_issue ran; tp8 dev 1b: another lane's model part may have
 * been released since, so this lane is selected again). */
int Engine::lane_tail_finish(int lane, const RadBatch* b, StepOut& so, bool t_on) {
    lane_select(lane);
    const StepPlan& plan = lsched().plan();
    /* tp8 loop P7: whether this is a timeline chunk, and the one with its prompt's first token */
    const uint64_t pff0 = pf_tl_ ? rad_mono_ns() : 0;
    const bool pf_tok = pf_tl_ && pf_entry(b, plan) && plan.e[0].produces_token;
    const uint64_t dcw0 = rad_mono_ns();   /* tp8 loop D35: the collect's wait */
    int st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
    if (t_on) phase_mark(PH_COLLECT);
    if (st < 0) return st;
    dbg_inf_release(b);   /* tp8 loop P97 round 91 (debug): its writes are done on both nodes; the commit below may free */
    if (pp_link_ && b->phase == RAD_PHASE_DECODE && lane >= 0 && lane < RAD_PP_MAX_LANES) {
        const uint64_t now = rad_mono_ns();
        dch_wait_ms_ += (double)(now - dcw0) / 1e6;
        ++dch_wait_n_;
        dch_collect_ns_[lane] = now;
        if (pph_) {   /* tp8 loop D60: a decode chain opens at its collect */
            for (int k = 0; k < 8; ++k) pph_->t[lane][k] = 0;
            pph_->t[lane][0] = now;
            pph_->dend[lane] = pph_->x2w[lane] = false;
        }
    }
    const bool pph_on = pph_ && lane >= 0 && lane < RAD_PP_MAX_LANES && pph_->t[lane][0] != 0;   /* tp8 loop D60 */
    if (pp_link_)
        for (int k = 0; k < n_lanes_ * RAD_PP_N_RINGS; ++k)
            for (RadPpRing* q : { pp_send_[k], pp_recv_[k] })
                if (q && __atomic_load_n(&q->abort, __ATOMIC_ACQUIRE)) {
                    RAD_ERR("two-node pipeline: lane %d step %d: ring %d was aborted (%s): the step's tokens are not used",
                            lane, b->step, k, pp_link_->alive() ? "a stage op gave up" : pp_link_->why().c_str());
                    return RAD_E_IO;
                }
    couple_verify_evidence(b->step);
    if (cfg_.kld()) RAD_TRY(score_rows_take(b, so));
    dump_buffers(ranks_[0]->ctx, b->step);
    static const int prof_every = [] {
        const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
        const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
        return n > 0 ? n : 32;
    }();
    if (cfg_.profile_ops && b->step > 0 && (b->step % prof_every) == 0)
        for (auto& rk : ranks_) rk->ctx.dump_profile();
    RAD_TRACE("lane %d step %d: %lld tok / %lld seq, %lld logit row(s) -> tokens %s", lane, b->step, (long long)b->n_tok,
              (long long)b->n_seq, (long long)b->n_out,
              so.token.empty() ? "(none)" : fmt("%d%s", so.token[0], so.token.size() > 1 ? " ..." : "").c_str());

    Scheduler::StepResult res{};
    res.n_seq      = (int)plan.e.size();
    res.n_accepted = so.accepted.data();
    res.token      = so.token.data();
    res.eos        = so.eos.data();
    if (!so.lp.empty()) {
        res.lp        = so.lp.data();
        res.first_row = so.first_row.data();
    }
    res.path = so.path.empty() ? nullptr : so.path.data();
    st = lsched().commit(res);
    if (t_on) phase_mark(PH_COMMIT);
    if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return st; }
    dconf_commit(plan, so, b->step);
    if (so.n_rows > 0) RAD_TRY(stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0));
    if (pph_on) {   /* tp8 loop D60: the commit's end; whether the drafter's passes had ended by now (no wait owed: ended) */
        pph_->t[lane][1] = rad_mono_ns();
        pph_->dend[lane] = !so.early || rad_event_query(step_end_) == 1;
    }
    /* tp8 loop D80 (RADIANCE_PP_POST_AHEAD=1; the loop asked: a decode lane, nothing lent to or from it, no KV-copy check due):
     * the host holds this step's acceptance already (the ids were read ahead of the drafter's passes, so.early) and the commit has
     * moved every row to its exact end -- so the lane's next step is planned now (each drafting row at the drafter's count), its
     * token ids written on the card behind the query pass (ADV_TRUNK: the bonus token + ADV_BTAKE's proposals), its head released
     * and its frame shipped (X1 carries the ids: D10 round 2), all while the card runs the drafter; the card runs the head right
     * behind it. A confidence gate that cuts this cycle needs the query pass first: not then. Only the order of issue changes. */
    uint64_t post_t0 = 0;
    if (pp_post_want_) {
        const bool cuts = conf_val_ && dconf::policy_of(conf_val_).cuts();
        const int why = !block_drafting() || block_rows_ <= 0 || tree_ || couple_cycle_ ? kPostDraft : !so.early ? kPostEarly
                        : cuts ? kPostConf : -1;
        if (why >= 0) {
            ++pp_post_why_[why];
        } else {
            /* the drafter's count for each row whose proposal finish_block_drafter publishes (set_draft); a row it skips (its sampler
             * allows no speculation) verifies none, so the card's ADV_TRUNK stages its bonus token alone */
            for (int i = 0; i < block_rows_; ++i)
                if (ranks_[0]->sampler.allows_speculation(block_row_[(size_t)i].seq))
                    lsched().expect_draft(block_row_[(size_t)i].seq, block_steps_);
            const RadBatch* nb = lsched().step_next_post();
            if (!nb) {
                ++pp_post_why_[kPostNext];
            } else {
                RAD_TRY(advance_all(ADV_TRUNK, 0, false));
                /* tp8 loop D60 / D78: this chain's next head is not planned on the loop's path -- the chain is dropped */
                if (pph_on) {
                    pph_->t[lane][0] = 0;
                    ++pph_->win_drop;
                    ++pph_->run_drop;
                }
                pp_ship_ahead_ = true;   /* the follower takes the step's token ids from X1 (round 2) */
                const int hs = lane_head(lane, nb);
                pp_ship_ahead_ = false;
                if (hs < 0) return hs;
                lane_select(lane);
                pp_post_nb_ = nb;
                ++pp_post_n_;
                post_t0 = rad_mono_ns();
            }
        }
    }
    /* tp8 loop D79 (RADIANCE_PP_DRAFT_SHIP=1): the drafter builds this lane's tail queued (and any other lane's still queued) go out
     * now, in the host's wait for the drafter's passes, not on the next head's path; the same messages in the same order */
    if (pp_draft_ship_ && so.early && !pp_draft_q_.empty()) {
        const uint64_t s0 = rad_mono_ns();
        pp_dship_builds_ += (int64_t)pp_draft_q_.size();
        RAD_TRY(pp_draft_flush());
        ++pp_dship_n_;
        pp_dship_ms_ += (double)(rad_mono_ns() - s0) / 1e6;
    }
    if (so.early) {
        /* tp8 loop D61 (host_spin site 2): spin on the drafter's end first, then block as before (a no-op wait when it ended) */
        if (const int64_t spin = fn4::host_spin_ns(fn4::kSpinDrafterEnd); spin > 0) {
            const uint64_t s0 = rad_mono_ns();
            uint64_t s1 = s0;
            int q = 0;
            for (uint32_t k = 1;; ++k) {
                if ((q = rad_event_query(step_end_)) != 0) break;
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                if ((k & 15) == 0 && (int64_t)((s1 = rad_mono_ns()) - s0) >= spin) break;
            }
            if (q < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step, rad_strerror(q)); return q; }
            fn4::note_spin(fn4::kSpinDrafterEnd, q == 1, (q == 1 ? rad_mono_ns() : s1) - s0);
        }
        st = rad_event_sync(step_end_);
        if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step, rad_strerror(st)); return st; }
        so.early = false;
    }
    if (post_t0) pp_post_lead_ms_ += (double)(rad_mono_ns() - post_t0) / 1e6;   /* tp8 loop D80: how far ahead of the drafter's end */
    if (pph_on) {   /* tp8 loop D60: the drafter's end as the host sees it; another lane's X2 in, its tail not yet taken */
        pph_->t[lane][2] = rad_mono_ns();
        for (int q = 0; q < n_lanes_ && q < RAD_PP_MAX_LANES; ++q) {
            const RadPpRing* x2 = q == lane ? nullptr : pp_recv_[q * RAD_PP_N_RINGS + RAD_PP_X2];
            if (x2 && __atomic_load_n(&x2->landed, __ATOMIC_ACQUIRE) > __atomic_load_n(&x2->taken[0], __ATOMIC_ACQUIRE))
                pph_->x2w[lane] = true;
        }
    }
    st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
    if (st < 0) return st;
    if (pph_on) pph_->t[lane][3] = rad_mono_ns();   /* tp8 loop D60 */
    lsched().step_finished();
    tier_tick();
    loan_tick(/*idle=*/false);
    kvram_pair_lend_tick();   /* VRAM audit 26.11. (track K): no-op unless RADIANCE_KVRAM_LEND_PAIR=1 on a pipeline */
    const uint64_t now = rad_mono_ns();
    arena_tick(now);
    expire_tick(now);
    drain_completed();
    lsched().publish(/*idle=*/false);
    if (step_host_ms_ >= 0) lane_host_line(lsched(), lane, b, step_host_ms_);   /* tp8 loop D88 */
    if (pph_on) pph_->t[lane][4] = rad_mono_ns();   /* tp8 loop D60: the bookkeeping's end */
    if (pf_tl_) pf_finish(pf_tl_, b, pff0, pf_tok);
    if (t_on) {
        phase_mark(PH_DRAFT);
        if (++phase_n_ == 128) {
            double tot = 0;
            for (int i = 0; i < PH_N; ++i) tot += phase_us_[i];
            RAD_DEBUG("lane step %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f ranks %.2f save %.2f collect %.2f "
                      "commit %.2f draft %.2f (mean/128)", b->phase == RAD_PHASE_DECODE ? "decode" : "other",
                      tot / 128000.0, phase_us_[PH_PLAN] / 128000.0, phase_us_[PH_BEGIN] / 128000.0,
                      phase_us_[PH_BUILD] / 128000.0, phase_us_[PH_PRE] / 128000.0, phase_us_[PH_RANKS] / 128000.0,
                      phase_us_[PH_SAVE] / 128000.0, phase_us_[PH_COLLECT] / 128000.0, phase_us_[PH_COMMIT] / 128000.0,
                      phase_us_[PH_DRAFT] / 128000.0);
            for (int i = 0; i < PH_N; ++i) phase_us_[i] = 0;
            phase_n_ = 0;
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
