/* lanes.h -- tp8 S5: the lanes of a two-node pipeline (abi/rad_pp.h, core/engine_node.cpp).
 *
 * One engine on two machines runs a step's layers on one machine, then the other. With one step in
 * flight (tp8 S4) the two machines work in turn. Lanes make them work at once: the leader runs up to
 * --pp-lanes independent step streams, each a Scheduler of its own, and while one lane's step is on
 * the follower's layers another lane's is on the leader's.
 *
 *   - A sequence is bound to one lane for life (the lane its request was routed to: the one with the
 *     fewest live requests, then the fewest drafted rows). Each lane has its own request table, step
 *     plan, draft controller (so draft depth and dcap follow the lane's own occupancy), batch builder
 *     (its own staging slab on every card, so a step of one lane never overwrites another's arrays),
 *     and its own pair of rings on each node. Every lane has at most one step in flight.
 *   - The lanes share one lock (lane 0's) and the KV pool, and number their steps in one sequence,
 *     so a block id or a step number means one thing on both nodes. The card indices (StepSlots) are
 *     split between them, so no two lanes' sequences share a slot.
 *   - Newcomer split: a prefill chunk a lane plans is cut into one piece a lane, in queue order: the
 *     first piece runs in its own step, the others in the next steps of the other lanes, each of
 *     which plans before this lane plans again (the engine tells the set the order), so on every node
 *     the pieces run in position order and each piece's keys are in place before the next reads them.
 *     The lane that owns the request commits every piece (lane_piece_done). A lone cold prompt so
 *     alternates its pieces between the lanes: a two-stage chunk pipeline.
 *
 * Exactness rests on the build's invariance to step composition (which rows share a step, how a
 * prompt is cut into pieces): the bytes of every row are the same in any step that carries it. Lanes
 * and pieces change only composition. The pieces keep to the quantum grid and to at least
 * RADIANCE_PP_SPLIT_MIN rows (default 128, the line's row count above which no kernel form depends on
 * a piece's rows); RADIANCE_PP_SPLIT=0 turns the split off (lanes stay). On one lane nothing here is
 * built: the engine's scheduler runs as before.
 *
 * Every method below that names "_locked" is called with the lanes' lock held (from inside a lane
 * scheduler's own locked method); the others take it.
 */
#pragma once
#include "batch.h"
#include "scheduler.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

class LaneSet {
public:
    /* `lanes[0]` is the engine's scheduler; every other a Scheduler built on it (its lock). */
    void init(std::vector<Scheduler*> lanes);
    int  n() const { return (int)lanes_.size(); }
    Scheduler* lane(int l) const { return l >= 0 && l < (int)lanes_.size() ? lanes_[(size_t)l] : nullptr; }

    /* ---- requests (HTTP threads) */
    /* The lane a new request goes to: the fewest live requests (running + waiting), then the fewest
     * drafted rows, then the most free cards, then the lowest index (RADIANCE_PP_PICK=rr: equally
     * loaded lanes in turn). */
    int  pick() const { return pick(-1); }
    /* PRB track 29.11. lever LLP-H (RADIANCE_PP_LONG_LANE=L[,M]; the leader's, read at init): `reach` = the request's longest row
     * (llp_reach: prompt + min(max_tokens, M)); a request whose reach passes the picked lane's row bound (bt_row_tokens: its
     * lever SBT / LLP-T T where capped, else --max-model-len) goes to decode lane L when L's bound is larger -- the long rows of
     * a run on the one lane whose tables hold them (RADIANCE_STEP_BT_LANE_TOKENS gives it no cap), the others' steps never
     * trimmed beside them. Off (unset, reach < 0, merged) = pick(). Only which lane a sequence lives in moves (rule A). */
    int  pick(int64_t reach) const;
    void set_pick_rr(bool on) { pick_rr_ = on; }
    static bool long_lane_env(int* lane, int64_t* m);
    int  long_lane() const { return long_lane_; }
    int64_t llp_reach(const Request& r) const {
        return (int64_t)r.prompt.size() + std::min<int64_t>(std::max<int32_t>(r.max_tokens, 0), long_m_);
    }
    /* lane l's row bound (Scheduler's builder: bt_row_tokens) */
    int64_t row_tokens(int l) const;
    /* LLP-H's counts: requests sent to the long lane, WST moves it turned away, decode-lane lends it kept home */
    struct LlpCounts { int64_t picked = 0, wst_kept = 0, lend_kept = 0; };
    LlpCounts llp_counts() const {
        if (!mu_) return {};
        std::lock_guard<std::mutex> lk(*mu_);
        return LlpCounts{ llp_picked_, llp_wst_, llp_lend_ };
    }
    void note_llp_lend_locked() { ++llp_lend_; }
    /* The lane holding request `id`, or null. */
    Scheduler* owner(uint64_t id) const;
    /* tp8 dev D7: whether lane `l` has prompt rows to plan (a waiting request, or a running one whose prompt is not all
     * computed or lent): its next step would carry prefill rows (MIXED / prefill), not decode rows alone. Takes the lock. */
    bool prefill_pending(int l) const;
    /* tp8 loop D203 (lever PLG, the leader's PRB gate): how many running requests over every lane DECODE -- their prompt wholly
     * computed (n_computed >= the prompt), so a prompt still in its pieces (lent ones too) is not counted. Takes the lock. */
    int64_t decoding() const;
    /* ... and how many pieces other lanes lent it wait in its inbox (it must plan them in the promised order). */
    size_t inbox_n(int l) const {
        std::lock_guard<std::mutex> lk(*mu_);
        return l >= 0 && l < (int)inbox_.size() ? inbox_[(size_t)l].size() : 0;
    }
    /* Every lane's published copy (Scheduler::observed_metrics), summed: counters, queues and rates
     * add (the lanes run at once); the KV pool is one, so its groups are lane 0's. */
    SchedMetrics observed_metrics() const;
    /* Every lane's live request table, one after another. */
    int observed_requests(Scheduler::ReqStat* out, int max) const;

    /* ---- the newcomer split (engine thread, the lanes' lock held inside a lane's step()) */
    /* The engine sets, before a lane plans, the lanes that will plan before that lane plans again,
     * in the order they will: lanes with no step in flight first, then those in flight, oldest
     * first. A lane lends its pieces to them in that order. */
    void set_planners(std::vector<int> order) {
        std::lock_guard<std::mutex> lk(*mu_);
        order_ = std::move(order);
    }
    bool split_on() const { return split_on_; }
    /* tp8 prefill P1 (RADIANCE_PP_SPAN=0): a lone prefill under lanes plans --prefill-span's span pieces and cuts each at
     * its interior checkpoint-interval boundaries that leave >= 128 rows a side (Scheduler::plan_chunk, lane_span_cut):
     * every boundary of the span plan stays, the pieces between are whole intervals, so the lanes keep two of its chunks
     * in flight where a span chunk (4,096 rows) went only to an idle lane and filled the window pool at three. (Before
     * FINDINGS F3 21:38 it dropped the span: 64k's tail became 512 + 114 rows, its text moved.) Default on (1): spans. */
    bool span_on() const { return span_on_; }
    void set_span(bool on) { span_on_ = on; }
    /* tp8 loop P7 (RADIANCE_PP_SPAN_TAIL=X rows, 0 = off): the same cut as RADIANCE_PP_SPAN=0, but only for a span piece
     * that starts within the last X rows of its prompt (Scheduler::lane_span_cut): the span plan's 4,096-row chunks for
     * the body (half the chunks of the interval plan: each chunk costs the leader a fixed ~13-23 ms, lq18 / lq19) and
     * whole intervals at the end, where the follower's lag behind the leader is the drain (C' lq19: drain 609 / 771 /
     * 834 ms vs the span plan's 765 / 928 / 1003). Every boundary is one of the span plan's or an interval boundary,
     * as RADIANCE_PP_SPAN=0's (cold texts identical at 16k / 64k / 128k, lq19). Default 0: today's plan. */
    int64_t span_tail() const { return span_tail_; }
    void set_span_tail(int64_t rows) { span_tail_ = rows > 0 ? rows : 0; }
    /* tp8 loop P7 (RADIANCE_PP_SPAN_SHORT=N rows, 0 = off): RADIANCE_PP_SPAN=0's cut for every span piece of a prompt of at
     * most N rows. On the cards the span plan's step from a 2,048- to a 4,096-row chunk leaves the follower idle ~one
     * 2,048-row chunk's time once (lq18 / lq25 16k 1.97-1.98 s), which interval chunks avoid (lq19 / lq20 C' 1.84-1.87 s)
     * at a fixed ~13-23 ms a chunk more on the leader -- the better trade for a short prompt, the worse for a long one
     * (C' 64k / 128k +2.4 / +1.2 %). Every boundary is the span plan's or an interval boundary. Default 0: today's plan. */
    int64_t span_short() const { return span_short_; }
    void set_span_short(int64_t rows) { span_short_ = rows > 0 ? rows : 0; }
    /* tp8 loop P34 (RADIANCE_PP_SPAN_FIRST=F rows, 0 = off): a lone cold prompt the span cut plans in intervals (SPAN=0, or
     * SPAN_SHORT's prompts) and that holds more than two intervals runs its FIRST interval as two pieces, [0, F) and [F, I),
     * when both have >= kBiMinPiece rows and F is on the quantum: the follower's first pass waits for an F-row head instead
     * of an I-row one (the pipeline's fill; BEST lq202b 16k: ~111 ms of its 1.40 s, the follower the bound). Every other
     * boundary is the cut plan's; F is off the resume grid and takes no checkpoint (the interval's end takes its own, as
     * before). Exact as every piece of the cut is (option D: no kernel form depends on a piece's rows from kBiMinPiece on).
     * Default 0: today's plan. */
    int64_t span_first() const { return span_first_; }
    void set_span_first(int64_t rows) { span_first_ = rows > 0 ? rows : 0; }
    /* tp8 loop P14 (RADIANCE_PP_SPAN_INNER=1, with RADIANCE_PP_SPAN=0 / SPAN_TAIL / SPAN_SHORT): a span piece that carries a
     * snapshot inside it (lever TI's tail snapshot of the prompt's last chunk) is cut too, at its first interior interval
     * boundary that leaves >= kBiMinPiece rows a side AND the snapshot in the later piece; that piece is planned again with
     * the snapshot inside it (its interval boundary takes the periodic one, as every cut piece's end does). At --prefill-span
     * 2 a cold prompt's last chunk spans one interval + its tail (no such boundary: 16k / 64k / 128k unchanged); at span 4
     * it spans up to three intervals + the tail (lq41: 5,537 / 6,258 / 6,209 rows into the drain), which this cuts to
     * intervals + the tail, the span-2 / interval plan's end. Default off: today's plan. */
    bool span_inner() const { return span_inner_; }
    void set_span_inner(bool on) { span_inner_ = on; }
    /* tp8 loop M2 (RADIANCE_PP_LEND_BUSY=0): a chunk is lent only to a lane with no request of its own running or
     * waiting. Lent into a lane that decodes, a whole chunk is planned first in that lane's step (lane_reserve) and its
     * decoders ride a MIXED step of up to 2,048 rows: the stall the 20:58 PROFILE measured, now in the lane that had
     * none; and the prompt's plan is no longer the one a lane of decoders plans (lever DST / option D cut it on its grid
     * beside decode rows, whatever their count). Default 1: lent within the borrower's room, as before. */
    bool lend_busy() const { return lend_busy_; }
    void set_lend_busy(bool on) { lend_busy_ = on; }
    /* tp8 dev M5 (RADIANCE_PP_LEND_MIXED=1): a newcomer that lever BI's option D (sched_bi_chunk 3) cuts beside decode rows
     * lends the pieces one process cuts after this step's piece (its grid, >= 128 rows a side, the room one process plans
     * them at) one a lane to the lanes that plan next, as a cold prompt's chunks go: piece k's follower pass then runs beside
     * piece k - 1's leader tail, and the borrower's decoders keep a decode room beside the piece. Default off. */
    bool lend_mixed() const { return lend_mixed_ == 1; }
    void set_lend_mixed(bool on) { lend_mixed_ = on ? 1 : 0; }
    /* tp8 dev M5b (RADIANCE_PP_LEND_MIXED=2): the published admission (the newcomer planned whole beside decode rows, as one
     * process plans it) and, at the split, the home's whole-prompt MIXED entry cut on the 512 grid near its middle (>= 128
     * rows a side; the grid lq21's loadid found answer-neutral), its rest lent to ONE lane with an empty inbox and no request
     * waiting -- else the entry stays whole. */
    bool lend_split() const { return lend_mixed_ == 2; }
    void set_lend_split(bool on) { lend_mixed_ = on ? 2 : 0; }
    /* tp8 dev M8 (RADIANCE_PP_BG_LANE=k, 1 <= k < --pp-lanes): the LAST k lanes are background prefill lanes. They hold no
     * sequence (pick() and Scheduler::init's card split skip them: the other lanes split --max-num-seqs), and a newcomer that a
     * lane plans whole beside its decoders (a MIXED step's prompt entry that produces its first token, no prefix restore) is
     * lent WHOLE to one of them (Scheduler::lane_split_bg: the first in the planning order with room): its chunk is the home's
     * own plan -- no new cut -- and the home's step goes out with its decode rows alone. With k = 2 two newcomers are in flight
     * at once (one's leader tail beside the next one's follower segments). Cold prompts' chunks keep to the other lanes. The
     * follower runs the BG lanes' passes in layer segments (RADIANCE_PP_SEG_LAYERS, without RADIANCE_PP_SEG_PREFILL) with the
     * decode lanes' passes between them; the leader's RADIANCE_PP_READY_FIRST=1 lets decode tails go before them. Default 0. */
    static int bg_env();   /* k from the environment (0: off) */
    /* tp8 loop D47 (RADIANCE_PP_BG_ROWS=N, 1 .. 256; with BG lanes, the same value on both nodes): a BG lane's step slab carves
     * its block tables for N rows instead of --max-num-seqs (each row --max-model-len wide: at 32 x 1 M that is ~512 MiB a card
     * a lane, the whole of a BG lane's slab), and lane_split_bg lends into a BG lane only while its inbox holds fewer than N
     * pieces (a newcomer then goes to the next BG lane with room, or runs at home, as when its rows do not fit). A BG lane's
     * step is its inbox (it holds no sequence of its own), so its plans keep to N sequences; build() refuses more by name.
     * Capacity / step composition only. 0 (unset): --max-num-seqs, today. bg_rows(max_seqs) = a BG lane's cap. */
    static int64_t bg_rows_env();
    int64_t bg_rows(int64_t max_seqs) const {
        return bg_lane() >= 0 && bg_rows_n_ > 0 && bg_rows_n_ < max_seqs ? bg_rows_n_ : max_seqs;
    }
    void note_bg_rows_kept_locked() { ++bg_rows_kept_; }
    /* tp8 loop D47b (RADIANCE_PP_LANE_ROWS=M, 1 .. 256; the same value on both nodes): a decode lane (not a BG lane, not lane 0 =
     * the MERGE target, which keeps --max-num-seqs rows) carves its
     * block tables for its own cards + M rows (its own sequences never exceed its cards: Scheduler::init's split), and
     * lane_split_own lends a piece into it only while its inbox holds fewer than M (else the piece stays home, as when its rows
     * do not fit). 0 (unset): --max-num-seqs, today. lane_rows(cards, max_seqs) = a decode lane's rows. */
    static int64_t lane_rows_env();
    int64_t lane_rows_m() const { return lane_rows_m_; }
    static int64_t lane_rows(int64_t cards, int64_t m, int64_t max_seqs) {
        return m > 0 && cards + m < max_seqs ? cards + m : max_seqs;
    }
    /* VRAM audit 26.11. (RADIANCE_PP_LANE0_ROWS=1 with RADIANCE_PP_LANE_ROWS=M; set at start, the same value on both nodes):
     * lane 0 carves its block tables at its own cards + M rows as the other decode lanes do, and the MERGE target is gone -- fn4
     * pp_merge is held at 0 (Engine: the switch is refused while this is set). Every row is 12 MiB a card a lane at
     * --max-model-len 1048576 (DeepSeek's paged groups), so lane 0's 32 -> 20 rows return 144 MiB a card. Unset: lane 0 keeps
     * --max-num-seqs rows, today. */
    static bool lane0_rows_env();
    void note_lane_rows_kept_locked() { ++lane_rows_kept_; }
    int64_t lane_rows_kept() const { std::lock_guard<std::mutex> lk(*mu_); return lane_rows_kept_; }
    int64_t bg_rows_kept() const { std::lock_guard<std::mutex> lk(*mu_); return bg_rows_kept_; }
    /* the first BG lane, or -1 */
    int  bg_lane() const { return bg_ > 0 && (int)lanes_.size() > bg_ ? (int)lanes_.size() - bg_ : -1; }
    int  bg_n() const { return bg_lane() >= 0 ? bg_ : 0; }
    bool is_bg(int l) const { return bg_lane() >= 0 && l >= bg_lane() && l < (int)lanes_.size(); }
    void set_bg(int k) { bg_ = k > 0 ? k : 0; }
    /* tp8 loop D137 (lever BGN, fn4 pp_long_bg + 16384): whether lane l may take a lend -- a BG lane only while it is among the value's
     * first N BG lanes under BGN (every BG lane otherwise: today), any other lane always. Asked by every lend path that names a BG lane
     * (lane_split_bg, the lone cold chunks of pp_cold_bg, M5b; LBG / LBT / LBP keep to their N already). */
    bool bg_usable(int l) const;
    /* its run-end reading: the lends each lane took (lend_locked's counted ones), and whether BGN was seen set at a lend path */
    std::vector<int64_t> lane_lends() const {
        if (!mu_) return {};
        std::lock_guard<std::mutex> lk(*mu_);
        return lent_to_;
    }
    bool bgn_seen() const { return bgn_seen_.load(std::memory_order_relaxed); }
    /* M8's counts: newcomers lent whole to the BG lane, their rows, and why one stayed home (a prefix restore, the BG lane's
     * room, the BG lane not among this plan's planners) */
    enum { kBgRestore, kBgRoom, kBgOrder, kBgSplitRoom, kBgSplitBusy, kBgWhyN };   /* kBgSplitBusy: tp8 loop D62, pp_bg_split 2 */
    void note_bg_locked(int64_t rows) { ++bg_lent_; bg_rows_ += rows; }
    /* RADIANCE_PP_BG_SPLIT=1 (with two BG lanes or more): a newcomer cut on the 512 grid near its middle, its two pieces to two
     * BG lanes in the planning order (Scheduler::lane_split_bg). tp8 loop D62 (fn4 pp_bg_split, the env its start value): 2 = the
     * same cut only where both lanes are idle (bg_idle_locked), else the newcomer goes whole; 0 = whole always (today). */
    int  bg_split() const { return bg_split_; }
    void set_bg_split(int mode) { bg_split_ = mode >= 0 && mode <= 2 ? mode : 0; }
    void note_bg_split_locked() { ++bg_split_n_; }
    /* tp8 loop D62: a BG lane with nothing to run -- an empty inbox and no step of its own in flight (its plan noted by
     * note_bg_take_locked, not yet committed) */
    bool bg_idle_locked(int lane) const {
        if (lane < 0 || (size_t)lane >= inbox_.size() || !inbox_[(size_t)lane].empty()) return false;
        return (size_t)lane >= bgt0_.size() || bgt0_[(size_t)lane] <= 0;
    }
    /* tp8 loop F22 (with BG lanes): a lent piece's commit records the block
     * drafter's range in its home's request as the home's own Scheduler::block_end would have (the lane that ran the piece
     * ran the drafter's context pass over its rows: block_begin mirrors every entry, the drafter's KV is the sequence's in
     * the one pool). A newcomer lent WHOLE to a BG lane otherwise reached its home's first block_begin with no range, so
     * draft_floor() was its prompt's end (hit_holes_draft_) and it drafted nothing for its first window of tokens (lq46:
     * 1,582 undrafted decode rows in the c16 window, 13 newcomers x ~128). Always on where BG lanes are on (its opt-out
     * RADIANCE_PP_BG_DRAFT_FLOOR=0 was removed 18.11., tp8 loop REPORT rule 7). */
    bool bg_draft_floor() const { return bg_lane() >= 0; }
    void note_bg_floor_locked() { ++bg_floor_n_; }
    void note_bg_skip_locked(int k) { if (k >= 0 && k < kBgWhyN) ++bg_skip_[k]; }
    /* tp8 dev D11 (RADIANCE_PP_BG_HOLD_MS=N, 1 .. 60000; with BG lanes): a newcomer the BG lanes have no room for (kBgRoom) is
     * left out of its home's step -- the step goes out with its decode rows alone -- and planned again at the home's next step,
     * when a BG lane may take it whole; after N ms of holding it runs at home as today's MIXED step. A held newcomer has no
     * prefix restore planned (those stay home, kBgRestore). 0 (unset): off, today's MIXED step at once. */
    int64_t bg_hold_ms() const {
        if (bg_lane() < 0) return 0;
        /* tp8 MERGE (pp_merge bit 16 with the merge on): D11's hold at merge_hold_ms (RADIANCE_PP_MERGE_HOLD_MS) -- a newcomer the
         * BG lanes have no room for waits for them (the lanes merge for the BG work in flight) instead of a MIXED step */
        return bg_hold_ms_ > 0 ? bg_hold_ms_ : merge_hold_ms_;
    }
    void set_merge_hold_ms(int64_t ms) { merge_hold_ms_ = ms > 0 ? ms : 0; }
    void set_bg_hold_ms(int64_t ms) { bg_hold_ms_ = ms > 0 ? ms : 0; }
    /* tp8 loop P23 (RADIANCE_PP_BG_ROOM=N, 256 .. 65536 rows; with BG lanes): a BG lane's inbox -- and so its step -- may hold up to
     * N rows of lent newcomers (capped at --max-num-batched-tokens) instead of the shared budget (min(MNBT, ChunkGeometry::
     * shared_tok), 2112 at the DS geometry: one ~1.1k newcomer), so the newcomers that arrive while a BG step runs go to the BG
     * lane's next step TOGETHER (one pass, each prompt its own BI segment and PSK cone; under fn4 ds41_bi 7 one routed-MoE pass
     * a layer for all of them) instead of running at home as MIXED steps. A step of several sequences above the shared budget is
     * what lever NOA plans on one machine. 0 (unset): the shared budget, today. bg_room_cap(base) = the cap lane_split_bg uses. */
    int64_t bg_room() const { return bg_lane() >= 0 ? bg_room_ : 0; }
    /* tp8 loop D146 (lever BGC): the room's value may carry + kBgCoalUnit x K (K = 1 .. 8, the field above 2^20); the rows below it */
    static constexpr int64_t kBgCoalUnit = 1048576;
    /* tp8 loop D146b (lever BGH): + 16777216 x H (H 1 .. 20 = 100 .. 2000 ms) on top of K */
    static constexpr int64_t kBgHoldUnit = 16777216;
    /* tp8 loop D178 (lever BGL, DECODE round 137): + 536870912 x L (L 1 .. 3, with H >= 1) on top of H */
    static constexpr int64_t kBgLoadUnit = 536870912;
    void set_bg_room(int64_t v) {
        const int64_t rows = v > 0 ? v % kBgCoalUnit : 0, k = v > 0 ? (v % kBgHoldUnit) / kBgCoalUnit : 0,
                      h = v > 0 ? (v % kBgLoadUnit) / kBgHoldUnit : 0, l = v > 0 ? v / kBgLoadUnit : 0;
        bg_room_ = rows > 0 ? rows : 0;
        bg_coal_ = k >= 1 && k <= 8 ? (int)k : 0;
        bg_hold_c_ = bg_coal_ > 0 && h >= 1 && h <= 20 ? (int)h : 0;
        bg_hold_load_ = bg_hold_c_ > 0 && l >= 1 && l <= 3 ? (int)l : 0;
    }
    /* tp8 loop D146 (lever BGC = RADIANCE_PP_BG_ROOM / fn4 pp_bg_room + 1048576 x K, K = 1 .. 8; with BG lanes): while K or more BG
     * lanes are BUSY (a step in flight or pieces in the inbox: not bg_idle_locked), a lent newcomer (lane_split_bg's whole M8 lend)
     * tries the busy BG lanes FIRST -- in the planning order, the oldest step first -- and an idle one only when no busy one has
     * room (the BG room, or the shared budget without one; P23b's join window, when set, bounds the wait for the step in flight).
     * Newcomers that arrive while a BG step runs then ride the next BG pass together: a pass's expert bytes are ~fixed from ~160
     * rows (>= 92 % of the experts routed), so on the MXFP4 pair (pooled experts staged / read over PCIe) a second newcomer in the
     * pass costs its compute only. LBG / LBP walks and the cold chunks keep taking IDLE BG lanes as before. Which step a newcomer
     * rides only (rule A; multi-newcomer BG steps = P23 / NOA's exact form). 0 (today): idle BG lanes first. Not with
     * RADIANCE_PP_BG_SPLIT / pp_bg_split (the split takes two lanes). */
    int  bg_coal() const { return bg_lane() >= 0 ? bg_coal_ : 0; }
    /* tp8 loop D146b (lever BGH = BGC's value + 16777216 x H, H 1 .. 20; needs K >= 1): a BG lane whose inbox holds ONE whole
     * newcomer (lane_split_bg's lend; no LBG / LBP / cold piece) and that has no step in flight does not plan while a decode lane
     * runs requests and the newcomer has waited less than H x 100 ms (Scheduler::bgh_hold): BGC sends the next newcomer to that
     * lane (an inbox makes it busy), so two newcomers ride one BG pass; at H the lone one goes alone. Order of issue only (rule A).
     * Costs the held newcomer up to H x 100 ms of TTFT. 0: no hold (BGC as it is). */
    int  bg_hold_c() const { return bg_coal() > 0 ? bg_hold_c_ : 0; }
    int64_t bg_hold_us() const { return 100000LL * bg_hold_c(); }
    /* tp8 loop D178 (lever BGL = BGH's value + 536870912 x L, L 1 .. 3; needs H >= 1): BGH holds a lone newcomer only while the
     * decode lanes run at most 8 x L requests (Scheduler::bgh_hold counts their running sequences); above that it plans at once, as
     * BGC without a hold. Why (M, mx153-pair 27.11., two cells an arm): BGH 500 ms + BRP / BRL rungs = c16 +10.5 % at TTFT p50
     * +0.4..+0.5 s, but c32 +3.1 % (inside the cells' spread) at TTFT p50 +0.5..+0.7 s: at 32 requests the newcomers come about
     * twice as often, so the hold buys little and its TTFT price stays; BGL keeps the hold where it pays. Order of issue only
     * (rule A). 0: BGH at every load (as it is). */
    int  bg_hold_load() const { return bg_hold_c() > 0 ? bg_hold_load_ : 0; }
    int  bg_hold_max_seqs() const { return 8 * bg_hold_load(); }
    /* the switch's value: the rows + kBgCoalUnit x K + kBgHoldUnit x H + kBgLoadUnit x L */
    int64_t bg_room_value() const {
        return bg_room() + kBgCoalUnit * (int64_t)bg_coal() + kBgHoldUnit * (int64_t)bg_hold_c() + kBgLoadUnit * (int64_t)bg_hold_load();
    }
    /* lane's inbox: one whole newcomer only (BGH's case), and how long (us) its inbox has been non-empty */
    bool inbox_one_whole_locked(int lane) const {
        return lane >= 0 && (size_t)lane < inbox_.size() && inbox_[(size_t)lane].size() == 1 && inbox_[(size_t)lane][0].whole;
    }
    int64_t inbox_age_us_locked(int lane, int64_t now_us) const {
        return lane >= 0 && (size_t)lane < inbox_t0_.size() && inbox_t0_[(size_t)lane] > 0 ? now_us - inbox_t0_[(size_t)lane] : 0;
    }
    bool bg_step_in_flight_locked(int lane) const { return lane >= 0 && (size_t)lane < bgt0_.size() && bgt0_[(size_t)lane] > 0; }
    /* tp8 loop D179 (lever PHS, DECODE round 145; the engine's release, the lock NOT held): a BG lane BGH holds right now -- its inbox
     * holds ONE whole newcomer, a plan of this inbox's episode was held (Scheduler::bgh_hold marked it), no step of the lane in flight:
     * true with the first such lane, its episode's start (the inbox's first lend, us) and the newcomer's rows. Takes the lock. */
    bool bgh_hold_now(int* lane, int64_t* t0_us, int64_t* rows) const {
        if (!mu_) return false;
        std::lock_guard<std::mutex> lk(*mu_);
        for (int l = 0; l < (int)inbox_.size(); ++l) {
            if (!is_bg(l) || (size_t)l >= bgh_held_.size() || !bgh_held_[(size_t)l]) continue;
            if (!inbox_one_whole_locked(l) || bg_step_in_flight_locked(l)) continue;
            if (lane) *lane = l;
            if (t0_us) *t0_us = (size_t)l < inbox_t0_.size() ? inbox_t0_[(size_t)l] : 0;
            if (rows) *rows = inbox_[(size_t)l][0].e.n_tokens;
            return true;
        }
        return false;
    }
    /* its counts: plans where BGC put the busy BG lanes first, newcomers then lent to a busy BG lane / to an idle one (no busy lane
     * had room or the join window refused) */
    enum { kBgcPlans, kBgcBusy, kBgcIdle, kBghHeld, kBghCompany, kBghAlone, kBghLoad, kBgcN };   /* + BGH: plans held, holds ended with company / alone;
                                                                                                  + BGL (D178): plans BGH would have held, not held at the load */
    void note_bgc_locked(int which) { if (which >= 0 && which < kBgcN) ++bgc_[which]; }
    void note_bgh_held_locked(int lane) {   /* tp8 loop D146b: a plan held; the inbox's episode marked */
        ++bgc_[kBghHeld];
        if ((size_t)lane < bgh_held_.size()) bgh_held_[(size_t)lane] = 1;
    }
    int64_t bg_room_cap(int64_t base, int64_t max_tok) const {
        return bg_room() > 0 ? std::max(base, std::min(bg_room(), max_tok)) : base;
    }
    /* its counts (every BG lane step that took lent pieces): steps, newcomers (pieces with their first token), steps with >= 2 /
     * >= 3 newcomers, their rows, the widest step */
    void note_bg_step_locked(int64_t newc, int64_t rows) {
        ++bgst_n_;
        bgst_newc_ += newc;
        if (newc >= 2) { ++bgst_b2_; bgst_b2_newc_ += newc; bgst_b2_rows_ += rows; }
        if (newc >= 3) ++bgst_b3_;
        if (rows > bgst_max_rows_) bgst_max_rows_ = rows;
    }
    /* tp8 loop P23b (RADIANCE_PP_BG_JOIN_MS=N, 1 .. 60000; with RADIANCE_PP_BG_ROOM): a newcomer that the shared budget's room
     * would keep home (today's MIXED step at once) joins a BUSY BG lane's inbox past that room only when the BG lane's step in
     * flight is predicted to commit within N ms -- its rows x the BG steps' measured us a row (plan to commit, a running mean) --
     * else it runs at home as today, so a batch never makes a newcomer wait out a long BG step. No measurement yet, or no step in
     * flight: it joins (P23's rule). 0 (unset): P23 as it is. */
    int64_t bg_join_ms() const { return bg_room() > 0 || bg_coal() > 0 ? bg_join_ms_ : 0; }   /* D146: with BGC too */
    void set_bg_join_ms(int64_t ms) { bg_join_ms_ = ms > 0 ? ms : 0; }
    /* a BG lane took its inbox (`rows`) into a step at `now_us` / committed that step */
    void note_bg_take_locked(int lane, int64_t rows, int64_t now_us) {
        if (lane < 0 || (size_t)lane >= bgt0_.size()) return;
        bgt0_[(size_t)lane] = now_us > 0 ? now_us : 1;
        bgrows_[(size_t)lane] = rows;
    }
    void note_bg_commit_locked(int lane, int64_t now_us) {
        if (lane < 0 || (size_t)lane >= bgt0_.size() || bgt0_[(size_t)lane] <= 0) return;
        const int64_t rows = bgrows_[(size_t)lane], us = now_us - bgt0_[(size_t)lane];
        bgt0_[(size_t)lane] = 0;
        if (rows <= 0 || us <= 0) return;
        const double r = (double)us / (double)rows;
        bg_us_row_ = bg_us_row_n_ == 0 ? r : 0.8 * bg_us_row_ + 0.2 * r;   /* a running mean that follows the load */
        ++bg_us_row_n_;
    }
    /* us until lane's BG step in flight is predicted to commit: 0 with none in flight, -1 with no measurement yet */
    int64_t bg_remaining_us_locked(int lane, int64_t now_us) const {
        if (lane < 0 || (size_t)lane >= bgt0_.size() || bgt0_[(size_t)lane] <= 0) return 0;
        if (bg_us_row_n_ == 0) return -1;
        return std::max<int64_t>(0, bgt0_[(size_t)lane] + (int64_t)(bg_us_row_ * (double)bgrows_[(size_t)lane]) - now_us);
    }
    void note_bg_join_locked(bool joined) { ++(joined ? bg_join_yes_ : bg_join_no_); }
    /* its counts: steps a newcomer was held out of, newcomers held, of them lent to a BG lane later / run at home after the
     * hold ran out, and the held time (first hold to its lend or home step) in all and the longest */
    void note_hold_locked(bool first) { ++hold_steps_; if (first) ++hold_reqs_; }
    void note_hold_end_locked(bool lent, int64_t us) {
        ++(lent ? hold_lent_ : hold_home_);
        hold_us_ += us;
        if (us > hold_max_us_) hold_max_us_ = us;
    }
    /* ---- tp8 MERGE (fn4 pp_merge; Engine::step_loop_lanes): lane membership in process. The decode lanes (all but the BG lanes)
     * run as ONE lane `to` while merged: the others are parked (never planned, never a planner), pick() names `to`, and their
     * requests and free cards move to `to`. A MOVE is a request's SchedReq leaving one lane's tables for another's (a new slot,
     * the same card, KV, drafter range, proposal and estimates), under the lock, between two IDLE lanes (no step open or issued
     * ahead in either). Movable: in running_ / waiting_, in no step (no lent piece in flight or in an inbox, no held snapshot),
     * not pending free or reap, no kept context rows (the depth-0 skip's rows live in their lane's ring region). Exact: a move
     * changes only which lane's steps carry the sequence -- composition, as lanes themselves do. */
    struct MoveCounts {
        int64_t moved = 0, cards = 0;   /* requests moved, free cards moved */
        int64_t lent = 0, ctx = 0, other = 0, busy = 0;   /* left where they were: a lent piece, kept rows, a step / free; a busy lane */
    };
    /* every movable request and free card of the decode lanes other than `to` into `to`; `to`'s drafter takes the merged rule */
    MoveCounts merge_into(int to);
    /* `from`'s movable requests over the decode lanes (live requests balanced, every other one in its running order first),
     * free cards so every decode lane holds max_seqs / decode lanes (held + free); `from`'s drafter back to its own rule */
    MoveCounts split_from(int from);
    int  merged_to() const { return merged_to_.load(std::memory_order_acquire); }
    bool parked(int l) const {
        const int m = merged_to();
        return m >= 0 && l != m && l >= 0 && l < (int)lanes_.size() && !is_bg(l);
    }
    /* requests a parked lane still holds (any state), read under the lock: 0 = nothing left to move */
    int64_t parked_live() const;
    /* lane l's live requests (running + waiting), under the lock */
    int64_t live(int l) const;
    /* tp8 MERGE bit 32 (the relay lane): while merged a PARKED decode lane with no request of its own takes whole newcomers as a
     * BG lane does (lane_split_bg names it after the idle BG lanes), so a third newcomer's head can start beside the other two's
     * parts instead of waiting for a BG lane's commit; never a cold prompt's chunk */
    void set_relay(bool on) { relay_ = on; }
    bool relay_bg(int l) const { return relay_ && parked(l); }
    /* newcomers held out of their decode lane's steps for the BG lanes now (D11's hold: SchedReq::bg_hold_us), read under the lock */
    int64_t held_now() const;
    int  decode_n() const { return (int)lanes_.size() - bg_n(); }
    int64_t split_min() const { return split_min_; }
    /* Overrides the environment's (tests). */
    void set_split(bool on, int64_t min_rows) { split_on_ = on; split_min_ = min_rows > 0 ? min_rows : split_min_; }
    /* tp8 S5 + S6: the leader's head part writes sequence state (a cut W(h, t) with h > 0: layers [0, h) are the
     * head's). Then a chunk that takes a snapshot is never followed by another chunk of its sequence before its commit
     * (the next chunk's head would rewrite the layers [0, h) state the snapshot copies behind the tail). */
    void set_head_state(bool on) { head_state_ = on; }
    bool head_state() const { return head_state_; }

    struct Piece {
        int       home = -1;
        StepEntry e;
        bool      cold = false;   /* tp8 loop P58 (lever CDP): a lone cold prompt's chunk lent to a BG lane (fn4 pp_cold_bg 1) */
        bool      whole = false;  /* tp8 loop D146b: a newcomer's whole rest lent by lane_split_bg (M8), unsplit */
    };
    const std::vector<int>& planners_locked() const { return order_; }
    void    lend_locked(int to, const Piece& p, bool count = true) {
        if (inbox_[(size_t)to].empty() && (size_t)to < inbox_t0_.size()) inbox_t0_[(size_t)to] = mono_now_us();   /* D146b */
        inbox_[(size_t)to].push_back(p);
        if (!count) return;
        ++lent_;
        if ((size_t)to < lent_to_.size()) ++lent_to_[(size_t)to];   /* tp8 loop D137: by lane */
    }
    int64_t inbox_rows_locked(int lane) const;
    size_t  inbox_n_locked(int lane) const { return inbox_[(size_t)lane].size(); }
    /* Moves lane `lane`'s pieces into `out`. */
    void    take_locked(int lane, std::vector<Piece>* out);
    /* Takes back lane `home`'s piece of request `seq` at `ctx_len` from lane `to`'s inbox (a lender's
     * step whose build failed: Scheduler::lane_unsplit_own); false when it is not there. */
    bool    unlend_locked(int to, int home, uint64_t seq, int32_t ctx_len);
    void    unnote_lent_locked(int64_t rows, bool tok) { rows_ -= rows; if (tok) --tok_; }

    /* tp8 prefill P0: why a newcomer's chunk was not lent, or its sequence waited (Counts::why, the leader's lanes
     * line and each prompt's own line at its first token, Scheduler::lane_prompt_note):
     *   kOffGrid   its home chunk is not the one an idle engine plans there (other rows cut it): not lent at all;
     *   kSnap      a chunk taking a snapshot at a cut W(h > 0, t) (the head writes state): not lent, or lent last;
     *   kWideBusy  a span-wide chunk and the next planner is busy (wide chunks go only to an idle lane);
     *   kRoom      the next planner's inbox / cards are full;
     *   kKv        its KV (the window group from the keep floor) was refused (lends never preempt);
     *   kNoLane    every lane that plans before the home plans again has a chunk of it already;
     *   kHold      a plan that left the sequence out, waiting for a lent snapshot's commit (lent_hold);
     *   kWinWait   a plan in which its next home chunk waited for its lent chunks (KV refused while they hold it);
     *   kBusy      the next planner runs requests of its own and RADIANCE_PP_LEND_BUSY=0 (lend_busy). */
    enum { kOffGrid, kSnap, kWideBusy, kRoom, kKv, kNoLane, kHold, kWinWait, kBusy, kWhyN };
    static const char* why_name(int k) {
        static const char* const n[kWhyN] = { "off the one-process grid", "a snapshot at h > 0", "wide vs a busy lane",
                                              "borrower room", "KV refused", "no lane left", "held for a snapshot's commit",
                                              "waited for its lent chunks' window", "a borrower with requests of its own" };
        return k >= 0 && k < kWhyN ? n[k] : "?";
    }
    void note_why_locked(int k) { if (k >= 0 && k < kWhyN) ++why_[k]; }
    /* tp8 loop P58 (lever CDP, fn4 pp_cold_bg 1): chunks of lone cold prompts lent to idle BG lanes, their rows; true the first time
     * (the caller names the lever once a run) */
    bool note_cold_bg_locked(int64_t rows) { cold_bg_rows_ += rows; return cold_bg_n_++ == 0; }
    int64_t cold_bg_n() const { std::lock_guard<std::mutex> lk(*mu_); return cold_bg_n_; }
    /* tp8 loop P59b (lever LBG, fn4 pp_long_bg N): pieces of long prompts beside decode rows lent to idle BG lanes and their rows (true
     * the first time: the caller names the lever once a run), plans in which such a prompt was held for a BG lane (pieces of it in
     * flight, none idle), and its MIXED chunks left at home (no idle BG lane, nothing of it in flight) */
    bool note_long_bg_locked(int64_t rows) { long_bg_rows_ += rows; return long_bg_n_++ == 0; }
    void note_long_held_locked() { ++long_held_; }
    void note_long_home_locked() { ++long_home_; }
    /* tp8 loop D127 (lever LBL, fn4 pp_lbp + 4; QUEUE P102 (b)): a decode lane's LAST chunk (a token-producing entry) of a prompt whose LBG
     * pieces are in flight -- under LBL its walk lent pieces (one count a plan; kLblTok: of them, the first-token piece) or it was held for
     * a BG lane (one count a plan); kLblHome: planned home beside the lane's decode rows as today's MIXED last chunk (LBL off; counted
     * either way, printed with LBL's line); with NOTHING of it in flight (M8's turn, either way): kLblM8 lent whole (M8 / its D11 hold),
     * kLblIdleHome kept home beside decode rows (no BG lane had room: the case LBL leaves as today) */
    enum { kLblLent, kLblTok, kLblHeld, kLblHome, kLblM8, kLblIdleHome, kLblN };
    void note_lbl_locked(int k) { if (k >= 0 && k < kLblN) ++lbl_n_[k]; }
    /* tp8 loop D129 (lever CRL, fn4 pp_long_bg + 8192): a PSK-CR cone replay's chunk beside decode rows -- kCrlPieces / kCrlRows: the replay
     * pieces LBG's walk lent (flagged, starting below cr_end) and their rows; kCrlAfter: pieces of the same walks past cr_end (the prompt's
     * ordinary pieces); kCrlHeld: plans such a chunk was held for a BG lane; kCrlHome: plans it ran home beside decode rows (CRL off, or
     * the walk refused it) -- counted either way */
    enum { kCrlPieces, kCrlRows, kCrlAfter, kCrlHeld, kCrlHome, kCrlN };
    void note_crl_locked(int k, int64_t v = 1) { if (k >= 0 && k < kCrlN) crl_n_[k] += v; }
    /* tp8 loop R79 (lever LBT, fn4 pp_long_bg + 16): chunks a decode lane planned through its --prefill-interleave hold for the idle BG
     * lanes (one count a planned entry), of them the ones that lent >= 1 piece (their pieces / rows; also counted in LBG's), and the
     * ones dropped with nothing lent (a refusal, or another such entry took the idle lanes first) */
    /* tp8 loop P79b (lever LBW, fn4 pp_long_bg + 64): LBG pieces that are the span piece an idle engine plans (longer than the no-span
     * piece), their rows, those wider than the shared budget (the BG step's one sequence); true the first time (named once a run) */
    bool note_lbw_locked(int64_t rows, bool wide) { lbw_rows_ += rows; lbw_wide_ += wide ? 1 : 0; return lbw_pieces_++ == 0; }
    /* tp8 loop P86 (lever LBA, fn4 pp_long_bg + 128 x k): plans whose LBG walk ran before the admission walk and took rows out of the
     * plan (chunks lent / held, their rows); the asks past a head refused for budget, the requests they admitted (their rows) and the
     * refusals (not a whole rest of <= 256 x k rows: never asked again; no room or the pool / card now); true the first admission */
    void note_lba_early_locked(int64_t lent, int64_t held, int64_t rows, bool plan = true) {
        if (plan) ++lba_plans_;   /* tp8 loop P107c: HRW's second walk of a plan is not another plan */
        lba_lent_ += lent;
        lba_held_ += held;
        lba_rows_ += rows;
    }
    bool note_lba_ask_locked(int rc, bool no, int64_t rows) {
        ++lba_asked_;
        if (rc == 0) { lba_rows_adm_ += rows; return lba_adm_++ == 0; }
        ++(no ? lba_no_ : lba_room_);
        return false;
    }
    void note_lbt_locked(int64_t pieces, int64_t rows) {
        ++lbt_planned_;
        if (pieces > 0) { ++lbt_lent_; lbt_pieces_ += pieces; lbt_rows_ += rows; }
        else ++lbt_none_;
    }
    /* tp8 loop P67 (lever RBG, fn4 pp_bg_restore 1): a follow-up turn's entry lent to a BG lane WITH its snapshot restore (whole: M8;
     * the first piece of a longer rest: LBG), true the first time (the caller names the lever once a run); a pinned restore's piece
     * committed (unpinned there) / taken back by a failed build (unpinned, the hit given back) */
    bool note_rbg_locked(bool whole) { ++(whole ? rbg_whole_ : rbg_long_); return rbg_whole_ + rbg_long_ == 1; }
    void note_rbg_done_locked() { ++rbg_done_; }
    void note_rbg_back_locked() { ++rbg_back_; }
    /* tp8 loop P77 (lever RBH, fn4 pp_bg_restore 2): a restore entry held for a BG lane (one count a plan; true the first time: the caller
     * names the lever once a run), a held restore then lent / run home (the bound out, or a refusal), and the hold's pins taken / released */
    bool note_rbh_held_locked() { return rbh_held_++ == 0; }
    void note_rbh_lent_locked() { ++rbh_lent_; }
    void note_rbh_home_locked() { ++rbh_home_; }
    void note_rbh_pin_locked(bool pin) { ++(pin ? rbh_pins_ : rbh_unpins_); }
    /* tp8 loop P107: a time-hold episode (LBG's RADIANCE_PP_LONG_BG_HOLD_MS hold / RBH's, from the first hold) ended lent / home after
     * `us`, `past` when longer than twice the bound; a hold re-armed in the plan its bound ran out in (lever LBA's second walk; today's
     * form); an expiry that stood for its plan (HXP, pp_long_bg + 4096) */
    void note_hold_ep_locked(bool lent, int64_t us, bool past, int64_t gap_us = 0, const int32_t* unwalked = nullptr) {
        ++(lent ? hold_ep_lent_ : hold_ep_home_);
        hold_ep_us_ += us;
        hold_ep_max_us_ = std::max(hold_ep_max_us_, us);
        if (past) ++hold_ep_past_;
        /* tp8 loop P107 (PREFILL round 105 reading aid): the plans an episode's chunk went through no LBG walk and was not planned (SRB
         * sit-out / --prefill-interleave hold / not planned otherwise), over every episode and over those past twice the bound, and the
         * past ones' longest gap between two LBG walks */
        for (int k = 0; k < 3 && unwalked; ++k) {
            hold_ep_unw_[k] += unwalked[k];
            if (past) hold_ep_past_unw_[k] += unwalked[k];
        }
        if (past) hold_ep_past_gap_us_ = std::max(hold_ep_past_gap_us_, gap_us);
    }
    void note_hxp_locked(bool stood) { ++(stood ? hxp_stood_ : hxp_rearm_); }
    /* tp8 loop P107b (lever HRB, fn4 pp_long_bg + 32768 / + 65536): a plan whose early LBA walk gave held / lent chunks' rows back to the
     * step's budget (the rows of each kind), and the requests such a plan's admission walk then admitted (0 counted: a plan that admitted
     * none) */
    void note_hrb_back_locked(int64_t held_rows, int64_t lent_rows, bool plan = true) {
        if (plan) ++hrb_plans_;
        hrb_rows_held_ += held_rows;
        hrb_rows_lent_ += lent_rows;
    }
    void note_hrb_adm_locked(int64_t n) { if (n > 0) { ++hrb_adm_plans_; hrb_adm_ += n; } }
    /* tp8 loop P107c (lever HRW, + 131072): a plan's re-walk of the running prompts the running walk did not reach -- the plans that ran it,
     * the chunks it planned and their rows */
    void note_hrw_locked(int64_t n, int64_t rows) { ++hrw_plans_; hrw_chunks_ += n; hrw_rows_ += rows; }
    /* tp8 loop P59b (RADIANCE_PP_LONG_BG_HOLD_MS=H, 0 .. 60000, default 5000): with no idle BG lane and nothing of the prompt in flight,
     * its chunk is held too -- out of the home's step, planned again at the next -- for up to H ms from its first such hold, so a second
     * long prompt on the lane (or BG lanes busy with newcomers for a moment) does not fall back to a MIXED chunk that arms the
     * --prefill-interleave hold (which plans no prompt row on the lane: every LBG walk there stops with it). 0: held only while pieces of
     * it are in flight. After H ms, or on a KV / slab refusal: today's MIXED chunk. */
    int64_t long_hold_ms() const { return long_hold_ms_; }
    /* tp8 loop P65: a decode lane `lane` starts its plan (Scheduler::step, the lock held): every decode lane's FRESH waiting request
     * (not admitted yet) notes the first decode plan after its arrival and, in `lane`'s own queue, a plan of its home lane (the wait
     * at the scheduler split by the lanes line); then lever WST (fn4 pp_wait_steal D > 0): fresh waiting requests of the other decode
     * lanes that no plan has seen yet move to `lane`'s queue, oldest first, while `lane` has a free card for each beyond its own
     * waiting requests and the two lanes' live counts (running + waiting) differ by at most D after the move -- this plan admits
     * them (rule A: a request's tokens do not depend on its lane). Returns the requests moved. Nothing on a BG lane, while merged.
     * tp8 loop P76 (lever WSH, d = D + 256): ALSO a waiting request every plan of its lane so far HELD under --prefill-interleave
     * (Scheduler::kAwHold each, no admission walk asked for it: nothing looked up, reserved or refused -- fresh in substance) while
     * that lane's hold goes on, when `lane` is not in a hold of its own -- the same bound and free-card rule; the hold keeps its
     * lane's decode rows from MIXED chunks, and the request's rows ride `lane`'s plan instead (M8 lends a newcomer whole to an idle
     * BG lane as before). D + 256 with D 1 .. 8; the bound is D.
     * tp8 loop P80 (lever WSL, d + 512 on either form): the bound shrinks at low load -- a move must ALSO leave the two lanes' live
     * counts within (a + b) / 4 of each other (a + b = the two lanes' live total, which the move does not change; integer division):
     * D_eff = min(D, (a + b) / 4). One or two sequences (c1 / c2) are never moved, four (c4) keep 2 + 2 (a 3 + 1 split refused),
     * eight and more move as D says. */
    int  wait_scan_locked(int lane, int d);
    void set_long_hold_ms(int64_t ms) { long_hold_ms_ = ms >= 0 && ms <= 60000 ? ms : 5000; }

    /* Counters (any thread, under the lock): pieces lent, pieces committed, rows lent. */
    struct Counts {
        int64_t pieces = 0, done = 0, rows = 0, token_pieces = 0; int64_t why[kWhyN] = {}; int64_t dpieces = 0;
        int64_t bg = 0, bg_rows = 0, bg_skip[kBgWhyN] = {}, bg_split = 0;   /* tp8 dev M8 */
        int64_t bg_floor = 0;   /* tp8 loop F22: requests whose drafter range a lent piece's commit opened */
        int64_t hold_steps = 0, hold_reqs = 0, hold_lent = 0, hold_home = 0, hold_us = 0, hold_max_us = 0;   /* tp8 dev D11 */
        /* tp8 loop P23: BG lane steps with lent pieces, their newcomers, steps with >= 2 / >= 3 newcomers (+ the >= 2 ones'
         * newcomers and rows), the widest BG step */
        int64_t bgst_n = 0, bgst_newc = 0, bgst_b2 = 0, bgst_b3 = 0, bgst_b2_newc = 0, bgst_b2_rows = 0, bgst_max_rows = 0;
        /* tp8 loop P23b: newcomers past the shared room that joined a busy BG lane / were sent home by RADIANCE_PP_BG_JOIN_MS, the
         * BG steps' measured us a row (x 100) */
        int64_t bg_join_yes = 0, bg_join_no = 0, bg_us_row_x100 = 0;
        int64_t bgc[kBgcN] = {};   /* tp8 loop D146 (lever BGC): note_bgc_locked's counts */
        int64_t long_bg = 0, long_bg_rows = 0, long_held = 0, long_home = 0;   /* tp8 loop P59b (lever LBG) */
        int64_t lbt_planned = 0, lbt_lent = 0, lbt_none = 0, lbt_pieces = 0, lbt_rows = 0;   /* tp8 loop R79 (lever LBT) */
        int64_t lbw_pieces = 0, lbw_rows = 0, lbw_wide = 0;   /* tp8 loop P79b (lever LBW): span pieces, rows, wider than the shared budget */
        /* tp8 loop P86 (lever LBA): plans with rows taken out before the walk, chunks lent / held there, their rows; asks past a refused
         * head, admitted (rows), refused as not a whole short rest / for room, pool or card */
        int64_t lba_plans = 0, lba_lent = 0, lba_held = 0, lba_rows = 0, lba_asked = 0, lba_adm = 0, lba_rows_adm = 0, lba_no = 0, lba_room = 0;
        /* tp8 loop P65 (lever WST, fn4 pp_wait_steal D): waiting requests a decode lane's plan took from another decode lane's queue,
         * and the takes refused for the lanes' live-count bound / for want of a free card (a fresh request another lane held) */
        int64_t wst = 0, wst_bound = 0, wst_card = 0;
        /* tp8 loop P76 (lever WSH, + 256): of `wst`, the requests taken out of their lane's prefill hold; held-only requests not taken
         * because the taking lane was in a hold of its own */
        int64_t wst_held = 0, wst_held_hold = 0;
        /* tp8 loop P80 (lever WSL, + 512): takes the D bound let through but the load-scaled bound (a + b) / 4 refused */
        int64_t wsl_bound = 0;
        /* tp8 loop P67 (lever RBG): restores lent whole / as LBG's first piece, their pieces committed, taken back by a failed build */
        int64_t rbg_whole = 0, rbg_long = 0, rbg_done = 0, rbg_back = 0;
        /* tp8 loop P77 (lever RBH): plans a restore entry was held for a BG lane, held restores later lent / run home, the hold's pins
         * taken / released (equal once nothing is held) */
        int64_t rbh_held = 0, rbh_lent = 0, rbh_home = 0, rbh_pins = 0, rbh_unpins = 0;
        int64_t lbl[kLblN] = {};   /* tp8 loop D127 (lever LBL): note_lbl_locked's counts */
        int64_t crl[kCrlN] = {};   /* tp8 loop D129 (lever CRL): note_crl_locked's counts */
        /* tp8 loop P107: time-hold episodes ended lent / home, their summed / longest us, those past twice the bound; holds re-armed
         * in their expiry's plan, expiries that stood (HXP) */
        int64_t hold_ep_lent = 0, hold_ep_home = 0, hold_ep_us = 0, hold_ep_max_us = 0, hold_ep_past = 0, hxp_rearm = 0, hxp_stood = 0;
        int64_t hold_ep_unw[3] = {}, hold_ep_past_unw[3] = {}, hold_ep_past_gap_us = 0;   /* tp8 loop P107 (round 105 reading aid) */
        /* tp8 loop P107b (lever HRB): plans that gave rows back, the held / lent rows given back, plans of them that admitted >= 1, the
         * requests they admitted */
        int64_t hrb_plans = 0, hrb_rows_held = 0, hrb_rows_lent = 0, hrb_adm_plans = 0, hrb_adm = 0;
        int64_t hrw_plans = 0, hrw_chunks = 0, hrw_rows = 0;   /* tp8 loop P107c (lever HRW) */
    };
    Counts counts() const {
        std::lock_guard<std::mutex> lk(*mu_);
        Counts c;
        c.pieces = lent_;
        c.done = done_;
        c.rows = rows_;
        c.token_pieces = tok_;
        c.dpieces = dpiece_;
        for (int k = 0; k < kWhyN; ++k) c.why[k] = why_[k];
        c.bg = bg_lent_;
        c.bg_rows = bg_rows_;
        for (int k = 0; k < kBgWhyN; ++k) c.bg_skip[k] = bg_skip_[k];
        c.bg_split = bg_split_n_;
        c.bg_floor = bg_floor_n_;
        c.hold_steps = hold_steps_;
        c.hold_reqs = hold_reqs_;
        c.hold_lent = hold_lent_;
        c.hold_home = hold_home_;
        c.hold_us = hold_us_;
        c.hold_max_us = hold_max_us_;
        c.bgst_n = bgst_n_;
        c.bgst_newc = bgst_newc_;
        c.bgst_b2 = bgst_b2_;
        c.bgst_b3 = bgst_b3_;
        c.bgst_b2_newc = bgst_b2_newc_;
        c.bgst_b2_rows = bgst_b2_rows_;
        c.bgst_max_rows = bgst_max_rows_;
        c.bg_join_yes = bg_join_yes_;
        c.bg_join_no = bg_join_no_;
        c.bg_us_row_x100 = (int64_t)(bg_us_row_ * 100.0);
        for (int k = 0; k < kBgcN; ++k) c.bgc[k] = bgc_[k];
        c.long_bg = long_bg_n_;
        c.long_bg_rows = long_bg_rows_;
        c.long_held = long_held_;
        c.long_home = long_home_;
        c.lbt_planned = lbt_planned_;
        c.lbt_lent = lbt_lent_;
        c.lbt_none = lbt_none_;
        c.lbt_pieces = lbt_pieces_;
        c.lbt_rows = lbt_rows_;
        c.lbw_pieces = lbw_pieces_;
        c.lbw_rows = lbw_rows_;
        c.lbw_wide = lbw_wide_;
        c.lba_plans = lba_plans_;
        c.lba_lent = lba_lent_;
        c.lba_held = lba_held_;
        c.lba_rows = lba_rows_;
        c.lba_asked = lba_asked_;
        c.lba_adm = lba_adm_;
        c.lba_rows_adm = lba_rows_adm_;
        c.lba_no = lba_no_;
        c.lba_room = lba_room_;
        c.wst = wst_n_;
        c.wst_bound = wst_bound_;
        c.wst_card = wst_card_;
        c.wst_held = wst_held_;
        c.wst_held_hold = wst_held_hold_;
        c.wsl_bound = wsl_bound_;
        c.rbg_whole = rbg_whole_;
        c.rbg_long = rbg_long_;
        c.rbg_done = rbg_done_;
        c.rbg_back = rbg_back_;
        c.rbh_held = rbh_held_;
        c.rbh_lent = rbh_lent_;
        c.rbh_home = rbh_home_;
        c.rbh_pins = rbh_pins_;
        c.rbh_unpins = rbh_unpins_;
        for (int k = 0; k < kLblN; ++k) c.lbl[k] = lbl_n_[k];
        for (int k = 0; k < kCrlN; ++k) c.crl[k] = crl_n_[k];
        c.hold_ep_lent = hold_ep_lent_;
        c.hold_ep_home = hold_ep_home_;
        c.hold_ep_us = hold_ep_us_;
        c.hold_ep_max_us = hold_ep_max_us_;
        c.hold_ep_past = hold_ep_past_;
        c.hxp_rearm = hxp_rearm_;
        c.hxp_stood = hxp_stood_;
        for (int k = 0; k < 3; ++k) { c.hold_ep_unw[k] = hold_ep_unw_[k]; c.hold_ep_past_unw[k] = hold_ep_past_unw_[k]; }
        c.hold_ep_past_gap_us = hold_ep_past_gap_us_;
        c.hrb_plans = hrb_plans_;
        c.hrb_rows_held = hrb_rows_held_;
        c.hrb_rows_lent = hrb_rows_lent_;
        c.hrb_adm_plans = hrb_adm_plans_;
        c.hrb_adm = hrb_adm_;
        c.hrw_plans = hrw_plans_;
        c.hrw_chunks = hrw_chunks_;
        c.hrw_rows = hrw_rows_;
        return c;
    }
    void note_lent_locked(int64_t rows, bool tok) { rows_ += rows; if (tok) ++tok_; }
    /* tp8 dev M5: a newcomer option D cut beside decode rows lent its next pieces this step */
    void note_dpiece_locked() { ++dpiece_; }
    /* A piece was taken out of position order (the planning order the engine promised was not
     * kept): the pipeline's answers would be wrong, so the engine stops on it. */
    void note_broken_locked(const std::string& why) { if (broken_.empty()) broken_ = why; }
    std::string broken() const {
        std::lock_guard<std::mutex> lk(*mu_);
        return broken_;
    }
    void note_done_locked() { ++done_; }

private:
    std::vector<Scheduler*> lanes_;
    std::mutex* mu_ = nullptr;
    std::vector<int> order_;
    std::vector<std::vector<Piece>> inbox_;
    bool    pick_rr_ = false;               /* RADIANCE_PP_PICK=rr (pick) */
    mutable std::atomic<uint64_t> rr_{ 0 };
    bool    split_on_ = true;
    int64_t cold_bg_n_ = 0, cold_bg_rows_ = 0;   /* tp8 loop P58 (lever CDP) */
    int64_t long_bg_n_ = 0, long_bg_rows_ = 0, long_held_ = 0, long_home_ = 0;   /* tp8 loop P59b (lever LBG) */
    int64_t lbt_planned_ = 0, lbt_lent_ = 0, lbt_none_ = 0, lbt_pieces_ = 0, lbt_rows_ = 0;   /* tp8 loop R79 (lever LBT) */
    int64_t lbw_pieces_ = 0, lbw_rows_ = 0, lbw_wide_ = 0;   /* tp8 loop P79b (lever LBW) */
    int64_t lba_plans_ = 0, lba_lent_ = 0, lba_held_ = 0, lba_rows_ = 0, lba_asked_ = 0, lba_adm_ = 0, lba_rows_adm_ = 0, lba_no_ = 0,
            lba_room_ = 0;   /* tp8 loop P86 (lever LBA) */
    int64_t wst_n_ = 0, wst_bound_ = 0, wst_card_ = 0;   /* tp8 loop P65 (lever WST) */
    int64_t wst_held_ = 0, wst_held_hold_ = 0;           /* tp8 loop P76 (lever WSH) */
    int64_t wsl_bound_ = 0;                               /* tp8 loop P80 (lever WSL) */
    int64_t rbg_whole_ = 0, rbg_long_ = 0, rbg_done_ = 0, rbg_back_ = 0;   /* tp8 loop P67 (lever RBG) */
    int64_t rbh_held_ = 0, rbh_lent_ = 0, rbh_home_ = 0, rbh_pins_ = 0, rbh_unpins_ = 0;   /* tp8 loop P77 (lever RBH) */
    int64_t lbl_n_[kLblN] = {};             /* tp8 loop D127 (lever LBL) */
    int64_t crl_n_[kCrlN] = {};             /* tp8 loop D129 (lever CRL) */
    int64_t hold_ep_lent_ = 0, hold_ep_home_ = 0, hold_ep_us_ = 0, hold_ep_max_us_ = 0, hold_ep_past_ = 0, hxp_rearm_ = 0,
            hxp_stood_ = 0;   /* tp8 loop P107 */
    int64_t hold_ep_unw_[3] = {}, hold_ep_past_unw_[3] = {}, hold_ep_past_gap_us_ = 0;   /* tp8 loop P107 (round 105 reading aid) */
    int64_t hrb_plans_ = 0, hrb_rows_held_ = 0, hrb_rows_lent_ = 0, hrb_adm_plans_ = 0, hrb_adm_ = 0;   /* tp8 loop P107b (lever HRB) */
    int64_t hrw_plans_ = 0, hrw_chunks_ = 0, hrw_rows_ = 0;   /* tp8 loop P107c (lever HRW) */
    int64_t long_hold_ms_ = 5000;           /* RADIANCE_PP_LONG_BG_HOLD_MS (long_hold_ms, tp8 loop P59b) */
    bool    span_on_ = true;                /* RADIANCE_PP_SPAN (span_on) */
    int64_t span_tail_ = 0;                 /* RADIANCE_PP_SPAN_TAIL (span_tail) */
    int64_t span_short_ = 0;                /* RADIANCE_PP_SPAN_SHORT (span_short) */
    int64_t span_first_ = 0;                /* RADIANCE_PP_SPAN_FIRST (span_first, tp8 loop P34) */
    bool    span_inner_ = false;            /* RADIANCE_PP_SPAN_INNER (span_inner, tp8 loop P14) */
    bool    lend_busy_ = true;              /* RADIANCE_PP_LEND_BUSY (lend_busy) */
    int     lend_mixed_ = 0;                /* RADIANCE_PP_LEND_MIXED 1 (lend_mixed, tp8 dev M5) / 2 (lend_split, M5b) */
    int     bg_ = 0;                        /* RADIANCE_PP_BG_LANE=k (bg_lane, tp8 dev M8) */
    int64_t bg_lent_ = 0, bg_rows_ = 0, bg_skip_[kBgWhyN] = {}, bg_split_n_ = 0;
    int     bg_split_ = 0;                  /* RADIANCE_PP_BG_SPLIT=1 / 2 (bg_split, tp8 dev M8; 2 and fn4 pp_bg_split: tp8 loop D62) */
    int64_t bg_floor_n_ = 0;
    int64_t bg_hold_ms_ = 0;                /* RADIANCE_PP_BG_HOLD_MS (bg_hold_ms, tp8 dev D11) */
    int64_t bg_room_ = 0;                   /* RADIANCE_PP_BG_ROOM (bg_room, tp8 loop P23) */
    int64_t bg_rows_n_ = 0;                 /* RADIANCE_PP_BG_ROWS (bg_rows, tp8 loop D47) */
    int64_t bg_rows_kept_ = 0;              /* lends a BG lane's rows cap turned away (tp8 loop D47) */
    int64_t lane_rows_m_ = 0;               /* RADIANCE_PP_LANE_ROWS (lane_rows_m, tp8 loop D47b) */
    int64_t lane_rows_kept_ = 0;            /* lends a decode lane's rows cap turned away (tp8 loop D47b) */
    int     long_lane_ = -1;                /* RADIANCE_PP_LONG_LANE=L (PRB track 29.11. lever LLP-H; -1 off) */
    int64_t long_m_ = 16384;                /* RADIANCE_PP_LONG_LANE's ,M: the max_tokens a reach counts at most */
    mutable int64_t llp_picked_ = 0;        /* LLP-H: requests pick() sent to the long lane (under the lock) */
    int64_t llp_wst_ = 0, llp_lend_ = 0;    /* LLP-H: WST moves / decode-lane lends turned away (under the lock) */
    std::vector<int64_t> lent_to_;          /* tp8 loop D137: counted lends by the lane that took them */
    mutable std::atomic<bool> bgn_seen_{ false };   /* tp8 loop D137: BGN set at a lend path once */
    int64_t bg_join_ms_ = 0;                /* RADIANCE_PP_BG_JOIN_MS (bg_join_ms, tp8 loop P23b) */
    int     bg_coal_ = 0;                   /* RADIANCE_PP_BG_ROOM's + 1048576 x K (bg_coal, tp8 loop D146, lever BGC) */
    int     bg_hold_c_ = 0;                 /* + 16777216 x H (bg_hold_c, tp8 loop D146b, lever BGH) */
    int     bg_hold_load_ = 0;              /* + 536870912 x L (bg_hold_load, tp8 loop D178, lever BGL) */
    std::vector<int64_t> inbox_t0_;         /* D146b: when a lane's inbox went from empty to non-empty (us, steady) */
    std::vector<char> bgh_held_;            /* D146b: the lane's current inbox was held at least once */
    static int64_t mono_now_us();
    int64_t bgc_[kBgcN] = {};
    std::vector<int64_t> bgt0_, bgrows_;    /* a BG lane's step in flight: when it took its inbox, its rows */
    double  bg_us_row_ = 0.0;
    int64_t bg_us_row_n_ = 0, bg_join_yes_ = 0, bg_join_no_ = 0;
    int64_t bgst_n_ = 0, bgst_newc_ = 0, bgst_b2_ = 0, bgst_b3_ = 0, bgst_b2_newc_ = 0, bgst_b2_rows_ = 0, bgst_max_rows_ = 0;
    int64_t hold_steps_ = 0, hold_reqs_ = 0, hold_lent_ = 0, hold_home_ = 0, hold_us_ = 0, hold_max_us_ = 0;
    int64_t split_min_ = 128;
    bool    head_state_ = false;
    int64_t lent_ = 0, done_ = 0, rows_ = 0, tok_ = 0, dpiece_ = 0;
    int64_t why_[kWhyN] = {};
    std::string broken_;
    std::atomic<int> merged_to_{ -1 };      /* tp8 MERGE: the merged decode lane, -1 split */
    int64_t merge_hold_ms_ = 0;             /* tp8 MERGE bit 16: D11's hold while merged (bg_hold_ms) */
    bool    relay_ = false;                 /* tp8 MERGE bit 32: parked lanes take whole newcomers (relay_bg) */
    /* tp8 MERGE: why `q` (in `s`) may not move now (MoveCounts' fields 2..4 as 0 / 1 / 2), -1 movable; and the move itself */
    int  unmovable_locked(const Scheduler& s, const SchedReq& q) const;
    void move_locked(Scheduler& src, int32_t slot, Scheduler& dst);
};

}  /* namespace rad */
