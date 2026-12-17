/* stage.cpp -- see stage.h, which states the ordering rule. */
#include "kvstream/stage.h"

#include "device/device.h"
#include "kvstream/bind.h"
#include "kvstream/cst.h"
#include "kvstream/nvmetier.h"
#include "kvstream/mirror.h"
#include "kvstream/plan.h"
#include "runtime/fn4_switch.h"
#include "runtime/wtab.h"
#include "device/xp_pieces.h"

#include <algorithm>
#include <cstdlib>

namespace rad {

namespace {
/* The layer staged most recently on this rank thread; reset at every pass. */
thread_local int g_last_layer = -1;
/* S3-P: the fill's row take / piece copy is taken only after the rank stream has been waited (one
 * host wait a FILL, in stage_src: see the comment there). */
/* What the pass staged, reported at the next pass's start. */
struct PassStage {
    uint64_t layers = 0, bytes = 0, batches = 0, descs = 0;
    int64_t  tokens = 0, ctx = 0, live_row = 0;   /* live_row: the history one layer reads */
    int64_t  bound_blocks = 0;                    /* blocks a layer's copy covers, the gaps it joins included */
    int64_t  runs = 0;                            /* ranges a layer's list carries */
    int      phase = -1;
};
thread_local PassStage g_pass;
/* Waits out a stage list still in flight (defined beside g_pipe). */
static void stage_pipe_drain(Ctx* c);
/* Enqueues that list's wait in stream order, without touching the pipe (defined beside g_pipe). */
static void stage_pipe_prove(Ctx* c);

bool trace_stage() {
    static const bool on = std::getenv("RADIANCE_KV_STAGE_TRACE") != nullptr;
    return on;
}

/* Under RADIANCE_KV_STAGE_TRACE, one line per pass that staged: the bytes it moved against the
 * bytes of history it could read. */
void report_pass() {
    if (!g_pass.layers || !trace_stage()) return;
    const double live = (double)g_pass.live_row * (double)g_pass.layers;
    RAD_INFO("kv streaming: stage pass phase=%d tokens=%lld ctx=%lld: %llu layers, %.1f MiB moved, "
             "%.1f MiB of live history (%.1fx), bound %lld blocks in %lld ranges",
             g_pass.phase, (long long)g_pass.tokens, (long long)g_pass.ctx,
             (unsigned long long)g_pass.layers, (double)g_pass.bytes / (1024.0 * 1024.0),
             live / (1024.0 * 1024.0), live > 0.0 ? (double)g_pass.bytes / live : 0.0,
             (long long)g_pass.bound_blocks, (long long)g_pass.runs);
    RAD_INFO("kv streaming: stage pass DMA: %llu list(s), %llu descriptor(s)%s",
             (unsigned long long)g_pass.batches, (unsigned long long)g_pass.descs,
             g_pass.live_row > 0 ? "" : "");
}
}  /* namespace */

/* A pass visits its layers in order and may ask for one layer once per attention launch, so a
 * layer is staged once and a consecutive repeat is already done. */
static void kvstage_begin_pass() {
    report_pass();
    g_last_layer = -1;
    g_pass = PassStage();
}

/* S6 (NOMIRROR): the stage's runs name blocks the fill reads from their ROWS, and the step's own
 * selection need not cover them (the MTP head's history pass stages every sequence's whole
 * history). Those ids go through the S2 fetch driver BEFORE the pass -- the one mechanism that
 * makes a store-only block resident in a row -- so the fill can never find a block the build
 * named and nobody reserved: the ring fills rows for the blocks it has, a resident block is a
 * no-op, and a block with neither a row nor a store extent fails the step by name, where the
 * cause is. Rows the fetch fills get the free hook's one-commit deferral like any other.
 *
 * THE FETCH IS THE GROUP'S, NOT THE RANK'S. Which run set a pass stages is decided here, once, so
 * the engine's pre-release fetch (Engine::kvstream_stage_fetch, every rank, before any rank is
 * released into the pass) and the seam name exactly the same blocks. It is not done per rank in
 * kvstream_enter: a rank that failed the fetch alone would skip the group's setup and its issue
 * gate would cut its kernels from the pass, while its peers issue theirs and wait on the device
 * collectives for a rank that will never arrive -- the 07.12 NOMIRROR stop's hang (a futexed step
 * thread in RankBarrier::arrive_and_wait beside two ranks in kfd_wait_on_events). A seam decision
 * that can change the pass must be taken while the ranks are parked and applied to all of them. */

/* The stage ranges the pass's seam fetches into tier rows: kvstream_enter's own choice for group
 * `i` -- the slot view stages nothing, a CST build's translated ranges, else the step's bound
 * ranges (lever RIDE: the prefill half's for a riding pass). Null when the pass stages nothing,
 * the group has no stage, or the tier is not in rows mode (the mirror is the source then, and a
 * cache miss is not a step failure). */
const std::vector<KVStageRun>* kvstream_pass_stage_runs(Ctx* c, const RadBatch* b, int i) {
    if (!c || !b || i < 0 || i >= b->n_kv_groups || !b->kv[i].stream) return nullptr;
    if (!nvmetier_rows_mode()) return nullptr;
    KVPoolBinding* kb = c->kv_binding(b->kv[i].group);
    if (!kb || !kb->has_stage) return nullptr;
    if (kb->has_slots && kb->slot_table && b->kv[i].block_table == kb->slot_table) return nullptr;
    if (kb->has_cst || kvstream_cst_tokens() > 0) {
        if (kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) == KVView::Stage) {
            /* a build the seam refuses (its table is not the translated one) names no runs; the
             * refusal itself is kvstream_enter's and is deterministic on every rank */
            if (!kb->cst_table || b->kv[i].block_table != kb->cst_table) return nullptr;
            return &kvcst().runs;
        }
    }
    if (!kb->has_ride_runs) return nullptr;
    /* A RING pass stages nothing (its selection resolves into the ring), even though the seam
     * still records the step's bound ranges on the binding for a later staged pass of the step.
     * Fetching them here would fill rows with a whole history a decode step never reads -- and
     * under NOMIRROR, past RADIANCE_KV_NVME_ROWS, fail the step on a row the pass does not need. */
    if (kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) != KVView::Stage) return nullptr;
    return kvstream_ride_step(b) ? &kb->stage_runs_ride : &kb->stage_runs_full;
}

void kvstream_run_ids(const std::vector<KVStageRun>& runs, int64_t block_bytes,
                      std::vector<int32_t>* ids) {
    ids->clear();
    if (block_bytes <= 0) return;
    for (const KVStageRun& r : runs) {
        if (r.off < 0 || r.bytes <= 0) continue;
        const int64_t b0 = r.off / block_bytes, b1 = (r.off + r.bytes - 1) / block_bytes;
        for (int64_t k = b0; k <= b1; ++k) ids->push_back((int32_t)k);
    }
    std::sort(ids->begin(), ids->end());
    ids->erase(std::unique(ids->begin(), ids->end()), ids->end());
}

/* S3-P: state a pass's fill window to the group's tier (core/mem/kvnvmetier.h, "the staged pass's
 * row return"). It is opened for a STAGED, NON-RIDING pass only: such a pass issues no resolve (its
 * selection stays block ids), so its rows' only readers are the host-built stage lists, and the fill
 * may take a row back once the list that read it has landed. A riding pass resolves its decode rows on
 * the card, so every row stays until the commit there and the window stays shut. */
static void stage_window(const RadKVStream* st, const KVPoolBinding* kb, bool new_step, bool hold_step) {
    if (!st) return;
    /* AUDIT #1 (16.12.): at a NEW step this group's hold was just proven landed (kvstream_enter's
     * enqueued wait + rad_stream_sync) -- release it here, in the tier, which counts the transition.
     * A release with nothing set is ignored and not counted. */
    if (hold_step) rad_kv_nvme_stage_hold((const void*)st, 0);
    /* 13.12.: a STEP that ended WITHOUT a commit (its fill failed by name, the step was refused)
     * left the window open and the reserve un-parked; the next STEP's enter settles it here, before
     * this step's window, so one failed fill does not cascade into every later build's "block(s)
     * this step writes have no row" (kvnvmetier.h, stage_settle). A pass that follows another pass
     * of the SAME step (the drafter's / the head's own) is normal -- its window stays open as
     * before, which is why the marker is the step, not the pass. A step whose predecessor
     * committed finds the window shut and is a no-op. */
    if (new_step) nvmetier_stage_settle(st);
    /* 13.12., the gate cell's AgentX window (step 20269): a staged RIDING pass used to state 0, so its
     * fill could neither take a row (stage_return_any: !stage_pass_) nor return one -- the first block
     * of a lowered prefill context failed the fill by name. The ride now states its own mode (2): the
     * window stays shut, the fill is served from the parked reserve's share. */
    nvmetier_stage_pass(st, !(kb && kb->depth == 1) ? 0 : (kb->ride ? 2 : 1));
}

void kvstream_enter(Ctx* c, const RadBatch* b) {
    kvstage_begin_pass();
    if (!c || !b) return;
    g_pass.tokens = b->n_tok;
    g_pass.ctx    = b->max_ctx_len;
    g_pass.phase  = b->phase;
    /* 13.12.: the STEP marker the staged pass's window settle keys on (stage_window). Every pass of
     * one step carries the step's number; a pass of the same step is normal and keeps the window. */
    static thread_local int64_t last_step = -1;
    const bool new_step = b->step >= 0 && b->step != last_step;
    last_step = b->step;
    /* AUDIT #1: A STEP BOUNDARY IS THE ONE HOST PROOF THE STAGE TAKES FOR FREE. A hold may outlive its
     * pass (the caller's tail is waited only on the stream), so at a NEW step: enqueue that wait, sync
     * the stream, then release the groups' holds. Never before the sync -- the descriptors may still be
     * in flight. A release with nothing set is ignored by the tier and not counted. */
    bool hold_step = false;
    if (new_step) {
        for (int i = 0; i < b->n_kv_groups && !hold_step; ++i)
            if (b->kv[i].stream) hold_step = rad_kv_nvme_stage_hold_live((const void*)b->kv[i].stream) != 0;
        if (hold_step) {
            stage_pipe_prove(c);
            if (rad_stream_sync(c->stream()) < 0) hold_step = false;   /* a faulted stream: keep it */
        }
    }
    for (int i = 0; i < b->n_kv_groups; ++i) {
        if (!b->kv[i].stream) continue;
        KVPoolBinding* kb = c->kv_binding(b->kv[i].group);
        if (!kb || !kb->has_stage) continue;
        /* Qwen build lane, lever KVSC (kvstream/slotc.h): a pass whose batch names this rank's slot table takes the slot
         * view -- the cache holds its blocks, the build promoted the missing ones; nothing is staged and no map moves. A
         * stage list an earlier pass left in flight lands first (it writes the same allocation). */
        if (kb->has_slots && kb->slot_table && b->kv[i].block_table == kb->slot_table) {
            stage_pipe_drain(c);
            kb->slot_on = true;
            kb->ride = false;
            kv_binding_enter_slots(*kb);
            stage_window(b->kv[i].stream, kb, new_step, hold_step);
            continue;
        }
        kb->slot_on = false;
        /* Qwen CORUN-STRUCT lane, lever CST (kvstream/cst.h): the stage is a fixed capacity of translated slots. A staged pass
         * whose batch names this rank's translated table takes it with its build's ranges (mirror block b -> slot s(b)); a
         * staged pass that does not (a batch the builder did not translate) would read and write ids as slots, past or across
         * the stage: its step fails. A ring pass is today's. */
        kb->cst_on = false;
        if (kb->has_cst || kvstream_cst_tokens() > 0) {
            const KVView v = kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec);
            if (v == KVView::Stage) {
                if (!kb->cst_table || b->kv[i].block_table != kb->cst_table) {
                    kv_binding_enter(*kb, KVView::Ring);
                    rad_step_fail(c, "kv streaming: lever CST (RADIANCE_FN4_KVS_CST): a staged pass whose build was not "
                                     "translated (its block table is not the step slab's translated table); on the compact "
                                     "stage its block ids would address other slots");
                    continue;
                }
                kv_binding_enter(*kb, KVView::Stage);
                kb->cst_on = true;
                kb->ride = kb->depth == 1 && kb->stage_apart && kvstream_ride_step(b);
                kb->stage_runs = kvcst().runs;
                /* the build kept the decode rows' ids exactly when it rode: a pass riding otherwise would resolve slots as
                 * ids, or read ids as slots */
                if (kb->ride != kvcst().ride) {
                    kb->cst_on = false;
                    kv_binding_enter(*kb, KVView::Ring);
                    rad_step_fail(c, "kv streaming: lever CST (RADIANCE_FN4_KVS_CST): the pass's ride (lever RIDE) differs from "
                                     "its build's translation");
                    continue;
                }
                stage_window(b->kv[i].stream, kb, new_step, hold_step);
                if (kb->stage.bytes > 0 && b->kv[i].stream->block_bytes > 0) {
                    const int64_t reach = b->max_ctx_len + b->max_q_len;
                    const int64_t live_blocks = (reach + b->kv[i].block_size - 1) / std::max<int64_t>(1, b->kv[i].block_size);
                    const int64_t row = live_blocks * b->kv[i].stream->block_bytes;
                    if (row > g_pass.live_row) g_pass.live_row = row;
                    int64_t staged = 0;
                    for (const KVStageRun& r : kb->stage_runs) staged += r.bytes;
                    const int64_t bound = staged / b->kv[i].stream->block_bytes;
                    if (bound > g_pass.bound_blocks) g_pass.bound_blocks = bound;
                    if ((int64_t)kb->stage_runs.size() > g_pass.runs) g_pass.runs = (int64_t)kb->stage_runs.size();
                }
                continue;
            }
        }
        const bool was_stage = kb->depth == 1;
        kv_binding_enter(*kb, kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec));
        /* lever RIDE: the trunk MIXED pass of a riding step stages the prefill sequences' ranges and its decode rows attend
         * on the ring; every other pass of the step (the MTP head's history pass, drafts) stages every sequence's */
        kb->ride = false;
        if (kb->has_ride_runs) {
            kb->ride = kb->depth == 1 && kb->stage_apart && kvstream_ride_step(b);
            kb->stage_runs = kb->ride ? kb->stage_runs_ride : kb->stage_runs_full;
        }
        stage_window(b->kv[i].stream, kb, new_step, hold_step);
        /* Back on the ring after a staged pass, the residency maps describe bytes the stage has
         * overwritten. A staged pass copies whole layers to the pool at block-id identity (block b
         * at base + b * block_bytes), which overlaps the ring's slots of other layers, and the
         * copy leaves the maps alone: a decode that trusts them reads another layer's, or another
         * request's, KV without a fault. The maps are reset, so the first ring pass resolves every
         * live block from the mirror as a request's first pass does. `slots < blocks` holds for
         * every stream with a stage: bringup gives a stream whose ring covers its context no
         * mirror, no resolve and no stage. */
        /* fn4 kvs_bi bit 2 (15.11.2026, qwen/KV-STREAM-EXACT.md): also when a staged pass BEGINS. On the stage the
         * cache operand is the stage, and the streamed store writes kv_cache[res[block]] for every block the maps call
         * resident: a ring slot's index used as a block id inside the stage, i.e. this step's token written into
         * another block's row of the layer the attention reads next (store_stage_identity then writes the right row,
         * but the wrong one stays). The maps of the ring passes before are still set, so a MIXED step after decode
         * steps wrote its decode sequences' new tokens over block ids = their slots -- a block of whichever sequence
         * holds that id. With the maps reset at the stage's start the store writes the mirror (and the stage at
         * identity) only; the ring is overwritten by the stage either way and resolves from the mirror afterwards. */
        const bool kvs_reset_in = !was_stage && kb->depth == 1 && (fn4::kvs_bi() & 2) != 0;
        /* fn4 kvs_apart: a stage funded beside the ring never overwrites it, and the staged pass's stores keep the ring
         * current (the cache operand's ring view), so the maps stay valid: no reset either way, the ring stays warm. */
        if (!kb->stage_apart && ((was_stage && kb->depth == 0) || kvs_reset_in)) {
            const RadKVStream* st = b->kv[i].stream;
            const int64_t bb     = st->block_bytes;
            const int64_t blocks = bb > 0 ? st->host_layer_stride / bb : 0;
            const int64_t layers = st->host_layer_stride > 0
                                       ? st->host_bytes / st->host_layer_stride : 0;
            if (blocks > 0 && layers > 0 && st->slots > 0 && st->slots < blocks) {
                /* A list of the pass that just ended lands before the refill, not after it. */
                stage_pipe_drain(c);
                (void)rad_memset_async(st->res, 0xff,
                                       layers * blocks * (int64_t)sizeof(int32_t), c->stream());
                (void)rad_memset_async(st->slot_block, 0xff,
                                       layers * st->slots * (int64_t)sizeof(int32_t),
                                       c->stream());
                (void)rad_memset_async(st->slot_state, 0,
                                       layers * st->slots * 2 * (int64_t)sizeof(int32_t),
                                       c->stream());
                /* lever K3B: every slot is free again */
                (void)kvstream_occ_reset(st, layers, c->stream());
            }
        }
        /* The history one layer can read, up to the longest sequence's end, for the report. */
        if (kb->stage.bytes > 0 && b->kv[i].block_size > 0 && b->kv[i].stream->block_bytes > 0) {
            const int64_t reach = b->max_ctx_len + b->max_q_len;
            const int64_t live_blocks = (reach + b->kv[i].block_size - 1) / b->kv[i].block_size;
            const int64_t row = std::min(live_blocks * b->kv[i].stream->block_bytes, kb->stage.bytes);
            if (row > g_pass.live_row) g_pass.live_row = row;
            int64_t staged = 0;
            for (const KVStageRun& r : kb->stage_runs) staged += r.bytes;
            const int64_t bound = staged / b->kv[i].stream->block_bytes;
            if (bound > g_pass.bound_blocks) g_pass.bound_blocks = bound;
            if ((int64_t)kb->stage_runs.size() > g_pass.runs) g_pass.runs = (int64_t)kb->stage_runs.size();
        }
    }
}

void kvstream_runs(const std::vector<const std::vector<int32_t>*>& tables, int64_t block_bytes,
                   std::vector<KVStageRun>* out) {
    out->clear();
    if (block_bytes <= 0) return;
    using Run = std::pair<int64_t, int64_t>;   /* [first, end) in blocks */
    thread_local std::vector<Run> r, m, j;
    thread_local std::vector<int64_t> gaps;
    r.clear();
    /* Runs of consecutive ids in table order: an allocator that hands out ascending ids makes a
     * long table a few runs, so the sort below is over runs, not entries. */
    for (const std::vector<int32_t>* t : tables) {
        if (!t) continue;
        for (const int32_t id : *t) {
            if (id < 0) continue;
            if (!r.empty() && r.back().second == id) ++r.back().second;
            else r.emplace_back((int64_t)id, (int64_t)id + 1);
        }
    }
    if (r.empty()) return;
    std::sort(r.begin(), r.end());
    m.clear();
    for (const Run& x : r) {
        if (!m.empty() && x.first <= m.back().second + kStageGapBlocks)
            m.back().second = std::max(m.back().second, x.second);
        else
            m.push_back(x);
    }
    if ((int64_t)m.size() > kStageMaxRuns) {
        /* Join across the smallest gaps: every gap up to the one that leaves kStageMaxRuns. */
        gaps.clear();
        for (size_t i = 1; i < m.size(); ++i) gaps.push_back(m[i].first - m[i - 1].second);
        const size_t cut = m.size() - (size_t)kStageMaxRuns;   /* gaps to close, at least */
        std::nth_element(gaps.begin(), gaps.begin() + (ptrdiff_t)(cut - 1), gaps.end());
        const int64_t th = gaps[cut - 1];
        j.clear();
        for (const Run& x : m) {
            if (!j.empty() && x.first - j.back().second <= th) j.back().second = x.second;
            else j.push_back(x);
        }
        m.swap(j);
    }
    for (const Run& x : m)
        out->push_back(KVStageRun{ x.first * block_bytes, (x.second - x.first) * block_bytes });
}

bool kvstream_ride_step(const RadBatch* b) {
    if (!kvstream_ride() || !b || kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) != KVView::Stage) return false;
    int streamed = 0;
    for (int i = 0; i < b->n_kv_groups; ++i) streamed += b->kv[i].stream ? 1 : 0;
    /* the rule itself is kvstream_ride_shape's (plan.h), which the builder applies before the batch exists (lever CST) */
    return kvstream_ride_shape(b->phase, b->draft_pass, (int64_t)b->n_seq, (int64_t)b->n_seq_decode, (int64_t)b->n_tok_decode,
                               (int64_t)b->max_q_len_decode, streamed);
}

void kvstream_step_runs(const KVManager& kv, const RadBatch* b, const std::vector<uint64_t>* seqs,
                        std::vector<std::vector<KVStageRun>>* runs,
                        std::vector<std::vector<KVStageRun>>* ride_runs) {
    runs->resize((size_t)std::max(0, (int)kv.n_groups()));
    const bool stages = b && kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) == KVView::Stage;
    /* lever RIDE: the prefill sequences' ranges too (the batch's first n_seq_decode sequences decode: batch_split) */
    const bool ride = ride_runs && stages && seqs && kvstream_ride_step(b) && (int64_t)seqs->size() == (int64_t)b->n_seq;
    if (ride_runs) {
        ride_runs->resize(runs->size());
        for (auto& r : *ride_runs) r.clear();
    }
    thread_local std::vector<const std::vector<int32_t>*> tables;
    for (int g = 0; g < kv.n_groups(); ++g) {
        std::vector<KVStageRun>& out = (*runs)[(size_t)g];
        out.clear();
        const RadKVStream* st = kv.stream_view(g);
        if (!st || st->block_bytes <= 0) continue;
        if (ride) {
            tables.clear();
            for (size_t i = (size_t)b->n_seq_decode; i < seqs->size(); ++i) tables.push_back(&kv.block_table((*seqs)[i], g));
            kvstream_runs(tables, st->block_bytes, &(*ride_runs)[(size_t)g]);
        }
        if (stages && seqs) {
            tables.clear();
            for (const uint64_t q : *seqs) tables.push_back(&kv.block_table(q, g));
            kvstream_runs(tables, st->block_bytes, &out);
            if (!out.empty()) continue;
        }
        const int64_t top = kv.held_top_blocks(g);
        if (top > 0) out.push_back(KVStageRun{ 0, top * st->block_bytes });
    }
}

void kvstream_bound_live(Ctx* c, const std::vector<std::vector<KVStageRun>>& runs,
                         const std::vector<std::vector<KVStageRun>>* ride_runs) {
    if (!c) return;
    for (size_t g = 0; g < runs.size(); ++g) {
        KVPoolBinding* b = c->kv_binding((int)g);
        if (!b || !b->has_stage) continue;
        b->stage_runs = runs[g];
        /* lever RIDE: both sets for kvstream_enter to pick from by pass. Every eligible step rides (a recorded pass then
         * replays against the view it was recorded with): an empty prefill set falls back to the full one (empty = the
         * whole row), which stages the decode rows' blocks too -- unread, since they attend on the ring. */
        b->has_ride_runs = ride_runs != nullptr;
        b->ride = false;
        if (b->has_ride_runs) {
            b->stage_runs_full = runs[g];
            b->stage_runs_ride = g < ride_runs->size() && !(*ride_runs)[g].empty() ? (*ride_runs)[g] : runs[g];
        }
    }
}

namespace {

/* A staged layer's copy: ranges of its mirror row (by group-local position, not model layer) to
 * the same offsets from the pool base, where both views start. */
struct StageSrc {
    std::vector<uint64_t> src, dst, len;
    int64_t               bytes = 0;      /* the ranges' total */
};

/* Defined below: whether the card has the DMA queue the pipelined path needs, and the piece copy the
 * staged pass's fill waits for (S3-P). */
bool dma_stage(Ctx* c);
bool stage_copy_now(Ctx* c, const StageSrc& s);

bool stage_src(Ctx* ctx, int group, const RadKVGroupBatch* kvb, int layer, StageSrc* o) {
    const KVPoolBinding* b = ctx->kv_binding(group);
    const RadKVStream* st = kvb ? kvb->stream : nullptr;
    if (!b || !st) return false;
    const int64_t li = ctx->kv_layer_index(group, layer);
    if (!st->host || st->block_bytes <= 0 || st->host_layer_stride <= 0 || li < 0) return false;
    const uint8_t* row = st->host + li * st->host_layer_stride;
    /* The stage holds one layer, and the mirror row is one layer of the same layout. */
    int64_t end = b->bytes;
    if (end <= 0 || end > st->host_layer_stride) end = st->host_layer_stride;
    o->src.clear(); o->dst.clear(); o->len.clear();
    o->bytes = 0;
    /* S6 (NOMIRROR): the mirror is a one-block placeholder, so CST's mirror-offset runs would name
     * bytes that do not exist. The rows below serve the same runs block by block at the same
     * offsets; CST stays the mirror mode's path, byte for byte. */
    const int32_t* rowmap = nvmetier_rows_mode() ? nvmetier_row_map(st) : nullptr;
    int64_t plane_rows = 0;
    const uint8_t* plane = rowmap ? nvmetier_plane_layer(st, li, &plane_rows) : nullptr;
    if (rowmap && !plane) return false;
    /* lever CST (kvstream/cst.h): a translated run, mirror offset `off` to stage offset `dst`; never clipped -- a run past
     * either end is a translation bug, and copying part of it would leave the attention a partial block */
    if (!rowmap && b->cst_on) {
        for (const KVStageRun& r : b->stage_runs) {
            if (r.dst < 0 || r.off < 0 || r.bytes <= 0 || r.off + r.bytes > st->host_layer_stride || r.dst + r.bytes > b->bytes)
                return false;
            o->src.push_back((uint64_t)(uintptr_t)(row + r.off));
            o->dst.push_back((uint64_t)(uintptr_t)((uint8_t*)b->base + r.dst));
            o->len.push_back((uint64_t)r.bytes);
            o->bytes += r.bytes;
        }
        return o->bytes > 0;
    }
    if (!rowmap) {
        /* The mirror is the authority (no NOMIRROR): today's path, byte for byte -- one range a run
         * of the step's block table, clipped to the layer's row (add()'s rule), or the whole row when
         * the step names no blocks. */
        auto add = [&](int64_t off, int64_t n) {
            if (off >= end) return;
            n = std::min(n, end - off);
            if (n <= 0) return;
            o->src.push_back((uint64_t)(uintptr_t)(row + off));
            o->dst.push_back((uint64_t)(uintptr_t)((uint8_t*)b->base + off));
            o->len.push_back((uint64_t)n);
            o->bytes += n;
        };
        if (b->stage_runs.empty()) add(0, end);
        for (const KVStageRun& r : b->stage_runs) add(r.off, r.bytes);
        return o->bytes > 0;
    }
    /* S6: under NOMIRROR the mirror is not the host copy -- the device store writes the tier's rows --
     * so the stage is filled from the ROWS. A row is one block, and a lever CST run is TRANSLATED
     * (source offset `off` to stage offset `dst`), so the copy is byte-exact within each run, split
     * at block boundaries to read each block from its own row: a copy that wrote the source offset
     * into the stage would put blocks where the attention does not read them (the 07.12 gate C
     * long-prompt divergence). A block with no row cannot be staged: refuse the fill (the caller
     * fails the step by name).
     *
     * S3-P, THE FILL IN PIECES (09.12.). One layer's list names every staged block, and every one of
     * them must have a row when the list is armed; a plane smaller than the pass's set cannot hold
     * them all at once (the 1M cold: 262,144 staged blocks + 16,384 reserve > 270,336 rows; AgentX
     * c32: ~700k blocks). The fill therefore copies the layer in PIECES: a piece is the prefix of the
     * layer's ranges whose misses the free rows can take. It is copied into the stage and WAITED FOR
     * HERE, and its rows are then taken back (stage_return: the blocks' extents are in the store, so
     * the next layer's copy re-fetches them, CRC- and incarnation-checked -- a cache event, never a
     * data-path change). The LAST piece is left in `*o` for the caller's own arm, so a plane that
     * holds the whole set runs exactly today's code (one list, the pipe's protocol, the ride).
     *
     * Why taking a piece's rows back is safe: a pass on the stage view issues no resolve (its
     * selection stays block ids, arch/common/rad_block_attn_gated_fp8.h), so the only reader of a
     * row is a stage list, and a list is built and waited for on this thread. When the next piece (or
     * the next layer) is built, every list that read the piece has landed -- and the store's launches
     * read only the step's own written blocks, whose rows the engine reserved and pinned. */
    bool rowless = false;
    int32_t rowless_blk = -1;
    const int64_t bb = st->block_bytes;
    const int64_t id_blocks = st->host_layer_stride / bb;
    const bool pieces = stage_pieces_on(nvmetier_stage_return_on(), dma_stage(ctx));
    /* AUDIT #13: a riding pass stages only its prefill ranges, but its fill is the SAME fill: its
     * make-room path is the tier's riding share (the fill's margin, then the parked reserve above
     * build_floor_), unreachable while `!b->ride` was here -- the 13.12 AgentX stop. */
    /* S3-P: the rows one make-room take returns -- the ceiling of the piece the walk then builds
     * (a block is one token; 4,096 rows = 8 MiB a layer). At a full plane (the AgentX c32 cell:
     * 282,624 rows against ~700k staged blocks) a one-row take made one host-waited list a block. */
    constexpr int64_t kStageTake = 4096;
    /* The layer's source spans, in walk order. A CST build's runs are translated (validated as the
     * mirror branch validates them -- never clipped: a run past either end is a translation bug);
     * every other range is identity, and a group with no ranges copies the whole row. */
    thread_local std::vector<KVStageRun> spans;
    thread_local std::vector<int32_t> piece_ids;
    /* The piece's next misses, handed to the fetch driver as one batch (the walk's own fetches are
     * then hits): the read pool's batch when armed, else ensure_ids' one drain a batch. */
    thread_local std::vector<int32_t> piece_fetch;
    spans.clear();
    if (b->cst_on) {
        for (const KVStageRun& r : b->stage_runs) {
            if (r.dst < 0 || r.off < 0 || r.bytes <= 0 || r.off + r.bytes > st->host_layer_stride ||
                r.dst + r.bytes > b->bytes)
                return false;
            spans.push_back(r);
        }
    } else if (b->stage_runs.empty()) {
        if (end > 0) spans.push_back(KVStageRun{0, end, -1});
    } else {
        for (const KVStageRun& r : b->stage_runs) {
            if (r.off < 0 || r.bytes <= 0 || r.off >= end) continue;
            const int64_t n = std::min(r.bytes, end - r.off);   /* the mirror branch's clip */
            if (n > 0) spans.push_back(KVStageRun{r.off, n, -1});
        }
    }
    /* The walk's resume point: span `si`, `so` bytes into it. A miss leaves BOTH where they are, so
     * the next walk retries the same block after the caller has made room. */
    size_t  si = 0;
    int64_t so = 0;
    /* THE PIECE'S ROW BUDGET (17.12., the exclusion list's bound). The rows one piece names are the
     * set no taker may lower or re-scatter until its copy lands; one warm layer (every row resident,
     * no miss) would otherwise name the whole plane and the step's build would find nothing to
     * reserve -- the 17.12. gate's own stall. The walk stops at stage_piece_row_cap(); the piece it
     * has built is copied, its rows returned, and the walk resumes from this cursor, so the rows
     * beyond the cap are named by the NEXT piece and never left unprotected. `piece_rows` counts the
     * rows the current piece actually names (a repeat is not a new row but still one its DMA reads). */
    int64_t piece_rows = 0;
    const int64_t piece_cap = pieces ? stage_piece_row_cap(plane_rows) : 0;
    /* SET BY THE WALK when a descriptor's row is no longer its block's (a re-scatter between the
     * rowmap read above and the registration): the fill fails by name rather than copying a stale
     * descriptor (below). */
    int32_t stale_block = -1;
    /* S4-STAGEBATCH (16.12.): THE WALK'S STORE READS ARE A BATCH TOO. On the 16.12. cells a big
     * prefill step read its staged set from the store ONE BLOCK A CALL through
     * `rad_kv_nvme_fetch(st, &miss_blk, 1)` (the sequential ensure() path, ~0.135 ms O_DIRECT a
     * block: 1.08M reads = 147 s in the 187 s step 34248, 1.37M = 189 s in the 238 s step 36708 --
     * 78-79 % of the step's ranks time) whenever the plane had room for the whole layer, because the
     * walk only stopped on a miss when the plane was full. The next kStageTake ids from the cursor
     * go to the same fetch driver as ONE call (collect_next below is the helper prefetch_next uses
     * too): ensure_ids() takes its read-pool batch when it has the readers -- the same rows, the
     * same CRC-32C and incarnation checks, the same store bytes, timing only. A cursor already
     * batched (prefetch_next() or a failed batch) is not re-batched until the walk moves past it. */
    thread_local std::vector<int32_t> walk_fetch;
    size_t  last_fetch_si = (size_t)-1;
    int64_t last_fetch_so = -1;
    auto collect_next = [&](size_t s0, int64_t o0, std::vector<int32_t>* out) {
        out->clear();
        if ((int64_t)out->capacity() < kStageTake) out->reserve((size_t)kStageTake);
        for (size_t fj = s0; fj < spans.size() && (int64_t)out->size() < kStageTake; ++fj) {
            const KVStageRun& rr = spans[fj];
            const int64_t st0 = fj == s0 ? o0 : 0;
            for (int64_t o2 = st0; o2 < rr.bytes && (int64_t)out->size() < kStageTake;) {
                const int64_t blk = (rr.off + o2) / bb;
                if (blk >= id_blocks) break;                  /* past the id space: nothing to fetch */
                out->push_back((int32_t)blk);
                const int64_t in_blk = rr.off + o2 - blk * bb;
                o2 += std::min(rr.bytes - o2, bb - in_blk);
            }
        }
    };
    auto batch_fetch_at = [&](void) {
        collect_next(si, so, &walk_fetch);
        last_fetch_si = si;
        last_fetch_so = so;
        /* AUDIT #1 (16.12.): the piece's hold is set at its FIRST descriptor (the walk, below) and
         * released only where a landing is host-proven (this fill's rad_stream_sync with nothing
         * built, a host-waited piece copy, the next fill's sync of an armed tail, or a new STEP's
         * boundary). The fetch sets nothing: keying protection on the fetch left a piece built
         * entirely of hits unprotected. */
        if (!walk_fetch.empty())
            (void)rad_kv_nvme_fetch((const void*)st, walk_fetch.data(), (int64_t)walk_fetch.size());
    };
    auto walk = [&](StageSrc* p) -> bool {   /* true = the walk finished */
        for (; si < spans.size(); ++si, so = 0) {
            const KVStageRun& r = spans[si];
            const int64_t d0 = r.dst >= 0 ? r.dst : r.off;
            while (so < r.bytes) {
                const int64_t src = r.off + so;
                const int64_t dsto = d0 + so;
                const int64_t blk = src / bb;
                const bool past = blk >= id_blocks;
                const int32_t rw = past ? -1 : rowmap[blk];
                int64_t in_blk = src - blk * bb;
                if (rw < 0 || (int64_t)rw >= plane_rows) {
                    /* A block PAST the id space names nothing the tier can hold (a translated run
                     * whose slot lies outside the space), and a block still being written has no row
                     * and no extent by design: the pass's mask covers the latter's positions, exactly
                     * as the mirror path's stale bytes are. Both are SKIPPED -- and the cursors
                     * advance by the skipped span: a `continue` that left the cursor where it was
                     * spins here forever, which is exactly the block-15 d1 smoke stop (07.12.). Only a
                     * FINAL block inside the space with neither a row nor an extent is the alarm the
                     * fill refuses by name. */
                    const int64_t c = std::min({ r.bytes - so, bb - in_blk, (int64_t)b->bytes - dsto });
                    if (c <= 0) { so = r.bytes; break; }
                    if (past || !rad_kv_nvme_is_final((const void*)st, (long long)blk)) { so += c; continue; }
                    /* S3: the plane is a CACHE -- a FINAL block inside the space may have no row
                     * while the store holds its extent. The stage knows its block list on the host,
                     * so it fetches the block here (`ensure()` into a free row, the same CRC-checked
                     * read the resolve's doorbell runs) and reads the row the fetch published:
                     * `rowmap` is the tier's own pinned array, so the re-read sees it. A block the
                     * store cannot serve is still the alarm below. */
                    if (rad_kv_nvme_fetch) {
                        /* S4-STAGEBATCH (16.12.): the miss reads its BATCH, once a cursor position
                         * (above). The block's row is then there -- the batch's ensures publish the
                         * rows into the tier's own pinned rowmap -- and the loop re-reads it. A
                         * block still rowless after the batch (no room, or a payload the store
                         * refuses) is the piece's stop: the caller makes room or names the block. */
                        if (last_fetch_si != si || last_fetch_so != so) batch_fetch_at();
                        if (rowmap[blk] >= 0 && (int64_t)rowmap[blk] < plane_rows)
                            continue;   /* the row exists now: the loop re-reads it */
                    }
                    return false;   /* stopped at this block: the piece's caller makes room */
                }
                int64_t c = std::min({ r.bytes - so, bb - in_blk, (int64_t)b->bytes - dsto });
                if (c <= 0) { so = r.bytes; break; }
                /* THE PIECE IS FULL: stop BEFORE this descriptor, so the piece's exclusion set can
                 * never name the plane (stage.h, stage_piece_row_cap). The caller copies the piece it
                 * has and the walk resumes right here. `piece_rows > 0` implies a descriptor is
                 * already in hand, so this is never a stop with an empty piece. */
                if (pieces && piece_rows >= piece_cap) return false;
                const int64_t piece_room = pieces ? piece_cap - piece_rows : (int64_t)1 << 62;
                /* MERGE: consecutive blocks whose rows are consecutive are one contiguous readable
                 * span (plane + r*bb), so they go out as ONE descriptor. A 1M-token pass would
                 * otherwise hand the DMA ring a descriptor a block -- tens of thousands a list, and
                 * the ring stalls (07.12 gate C: the cold 1M cell hung on a full DMA ring under
                 * NOMIRROR while the mirror mode, which copies CST's runs whole, decoded the same
                 * cell). The bytes and their order are the copy above, byte for byte. */
                int64_t cur = c;
                if (in_blk == 0 && c == bb) {
                    while (so + cur < r.bytes && dsto + cur < (int64_t)b->bytes) {
                        const int64_t nb = (src + cur) / bb;
                        const int32_t nr = nb < id_blocks ? rowmap[nb] : -1;
                        if (nr < 0 || (int64_t)nr >= plane_rows) break;
                        if ((int64_t)nr != (int64_t)rw + (cur / bb)) break;
                        if ((int64_t)b->bytes - (dsto + cur) < bb) break;
                        /* THE MERGE IS BOUNDED BY THE PIECE'S REMAINING ROOM TOO (17.12.): a warm
                         * run of consecutive rows would otherwise be ONE descriptor naming the whole
                         * plane, which the piece's cap could not see. The descriptor's rows are
                         * ceil((in_blk + cur) / bb); the next step must keep that within `room`. */
                        const int64_t inc = std::min(r.bytes - (so + cur), bb);
                        if ((in_blk + cur + inc + bb - 1) / bb > piece_room) break;
                        cur += inc;
                    }
                }
                /* THE EXCLUSION LIST, ONE DESCRIPTOR AT A TIME (17.12.). The rows this descriptor
                 * reads are named in the tier BEFORE it is pushed: from here no path may lower or
                 * re-scatter one of them (the piece's DMA reads straight out of them), while every
                 * row it does NOT name stays available -- to the fill's own make-room take, to the
                 * floor, and to the step's build reservation, which the coarse hold used to starve
                 * (the 17.12. card gate: 196,640 rows, "the live take empty", a rank-barrier
                 * timeout). The run is the descriptor's own: `rw` is its first row and the merge above
                 * only joins rows that are consecutive, so the last row it touches is the one holding
                 * the run's last byte. One call a descriptor, O(rows) bit sets -- the same order as
                 * the per-block loop below that collects the piece's ids.
                 *
                 * REGISTERED WHENEVER THE DESCRIPTOR EXISTS -- NOT GATED ON `pieces` (17.12., the
                 * review's finding 11). `pieces` is the MAKE-ROOM/row-return mode (stage_pieces_on:
                 * the lever and the DMA queue); with it off stage_window STILL opens the pass's
                 * window (stage_window, below) while this walk still builds these descriptors, so a
                 * set gated on `pieces` would leave that armed list unprotected against the pass's
                 * floor and the commit's reserve -- the pre-existing hole, and no longer needed: a
                 * descriptor that reads plane rows must not have them moved, whatever the mode. The
                 * CAP above stays gated on `pieces` because only the piece loop can split a piece;
                 * the lever-off path keeps its one-list rule (and, if such a list would name the
                 * plane, its build fails by name rather than a byte being copied wrong). The hold
                 * flag is set by the registration itself (the tier's stage_protect_run), so the
                 * scalar setter is not called here. */
                const int64_t prot_n = (in_blk + cur + bb - 1) / bb;
                {
                    /* THE DESCRIPTOR IS REGISTERED BY ITS BLOCK, NOT BY ITS ROW INDEX ALONE (17.12.,
                     * the adversarial review's finding 2). The rowmap read above is this thread's;
                     * this fill holds no lock between it and this call, and the step's build (the
                     * scheduler's own thread) can lower and re-scatter a row in that window. A
                     * row-index-only set would then name the ROW and miss that it now holds another
                     * block's bytes: the descriptor would copy the wrong bytes, silently. The tier
                     * verifies row_map_[first_block + k] == first_row + k for every k (the merge above
                     * only joins consecutive blocks to consecutive rows) and answers a negative count
                     * when one is off -- the fill then FAILS BY NAME, never copies a stale descriptor. */
                    const int64_t named = rad_kv_nvme_stage_protect_run((const void*)st, (int32_t)blk, rw, prot_n);
                    if (named < 0) { stale_block = (int32_t)blk; return false; }
                    piece_rows += prot_n;
                }
                p->src.push_back((uint64_t)(uintptr_t)(plane + (int64_t)rw * bb + in_blk));
                p->dst.push_back((uint64_t)(uintptr_t)((uint8_t*)b->base + dsto));
                p->len.push_back((uint64_t)cur);
                p->bytes += cur;
                /* The blocks the descriptor covers: the rows this piece's copy makes dead. */
                if (pieces)
                    for (int64_t k = 0; k < cur; k += bb - ((src + k) % bb)) {
                        const int32_t id = (int32_t)((src + k) / bb);
                        if (piece_ids.empty() || piece_ids.back() != id) piece_ids.push_back(id);
                    }
                so += cur;
            }
        }
        return true;
    };
    /* The piece loop: walk, and on a miss make room (a piece that has been copied and waited for may
     * give its rows back; with nothing built yet, no list is in flight at all, so any unpinned row
     * may go). Without the lever the first missed block is the alarm, exactly as before. */
    int64_t stalled = 0;
    bool synced = false;   /* this FILL: one host wait before its first take or piece copy (below) */
    /* THE PIECE'S MISSES ARE ONE POOLED BATCH, AT EVERY RETRY (14.12., the 14.12. AX warm-up's 170 s
     * step). The 13.12. batch below ran only when the walk stopped with an EMPTY list (`o->src.empty()`
     * -- the plane refused the first block). After a piece's rows came back the walk's misses went
     * through `rad_kv_nvme_fetch` ONE ID AT A TIME -- the sequential path, one synchronous O_DIRECT
     * read on the step thread, ~600 us a block (the tier's counters: `read pool 8 threads, 80
     * batches, 218,730 reads` against `from store 1,202,515` -- 984k serial reads). At a plane smaller
     * than the pass's set (32 sessions' contexts, 680k blocks against 282,624 rows) that was the
     * fill's whole cost. Here the same call is made after every piece as well: the same ids, the same
     * reads through the same fetch driver (its read pool when armed), the same CRC-32C + incarnation
     * checks and the same rows -- timing only (the tier's own words, kvnvmpool_test), never a byte. */
    auto prefetch_next = [&]() {
        collect_next(si, so, &piece_fetch);
        last_fetch_si = si;
        last_fetch_so = so;
        if (!piece_fetch.empty())
            (void)rad_kv_nvme_fetch((const void*)st, piece_fetch.data(), (int64_t)piece_fetch.size());
    };
    for (;;) {
        piece_ids.clear();
        piece_rows = 0;   /* a new piece: the row budget is per piece (17.12.) */
        if (walk(o)) break;
        if (stale_block >= 0) {
            /* A descriptor's row was re-scattered between the walk's rowmap read and its
             * registration: the piece MUST NOT be copied (its bytes would be another block's). Named
             * failure -- the step is refused on the block, never served stale bytes. */
            RAD_ERR("kv streaming: a prefill stage block %d was re-scattered under the fill's own walk "
                    "(its row no longer holds it): the piece cannot be copied; the step fails by name",
                    stale_block);
            return false;
        }
        if (!pieces) { rowless = true; rowless_blk = (int32_t)((spans[si].off + so) / bb); break; }
        if (!synced) {
            /* THE FILL'S OWN HOST WAIT (13.12., the AgentX c32 cell's 20 s piece timeouts). Every
             * layer aliases offset 0 of the stage, and stage.h's rule 4 ("the copy of L+1 starts
             * after L's attention reads") holds for the PIPELINED tail list by its ride. A
             * HOST-WAITED piece has no ride: its only ordering is queue order behind the previous
             * layer's tail -- and that tail landed BEFORE layer L's attention started. So a piece
             * could overwrite the stage under an attention still reading it, and its host wait fell
             * on whatever the compute stream still held. One host wait here (layer L's attention,
             * its store and every earlier launch have completed) makes the pieces exact by the same
             * rule as the tail AND takes the copy off the stream's critical path: it is issued
             * into an empty queue and lands in ms. Only on the path that needs rows or a piece --
             * a layer whose blocks are all resident still runs the pipelined path untouched. This
             * also supersedes the old once-a-pass sync (it is taken per fill, which is strictly
             * stronger: it orders against an earlier pass's resolve as well). */
            synced = true;
            if (rad_stream_sync(ctx->stream()) < 0) {
                rowless = true;
                rowless_blk = (int32_t)((spans[si].off + so) / bb);
                break;
            }
            /* AUDIT #1 (16.12.): this sync is past every event wait the caller enqueued for an
             * earlier list (kvstage_run's two rad_event_wait calls), so everything armed before this
             * fill has landed. Release ONLY when this fill holds nothing of its own: a built piece is
             * still pending and its copy below is the proof that releases it. */
            if (o->src.empty()) rad_kv_nvme_stage_hold((const void*)st, 0);
        }
        if (o->src.empty()) {
            /* nothing built yet: no list names a row, so any unpinned row may go (the fill's
             * statement). THE TAKE IS A BATCH (13.12., the AgentX c32 cell at a full plane): one
             * row a take made the piece ONE BLOCK -- a host-waited DMA list, a store read and a
             * plane scan a block, ~600 us a block on the served form; kStageTake rows make the
             * piece the batch (8 MiB a layer), so the fill copies a batch a list. A fetch that
             * fails for another reason (a payload the store refuses) still drains the plane
             * slowly: bound the retries and name the block. */
            if (nvmetier_stage_return_any(st, kStageTake) <= 0 || ++stalled > 8) {
                /* synced (the block above) and o->src is empty: the earlier lists landed, nothing of
                 * this fill is pending -- the only failure return that may release the hold. */
                rad_kv_nvme_stage_hold((const void*)st, 0);
                rowless = true;
                rowless_blk = (int32_t)((spans[si].off + so) / bb);
                break;
            }
            /* AND ITS STORE READS ARE A BATCH (13.12.): the walk below finds its misses one block
             * at a time -- a synchronous store read each -- which at a full plane is the fill's
             * whole cost (the AgentX c32 cell: ~38k misses a 4096-token prefill chunk, 10-25 s).
             * The piece's next kStageTake block ids go through the fetch driver ONCE: the same
             * reads, the same CRC-32C + incarnation checks and the same rows (one drain a batch
             * instead of one an id; the read pool's readers when RADIANCE_KV_NVME_READ_POOL is
             * armed), and the walk's own fetch is then a hit. (14.12.: the lambda above; it runs
             * after every piece too, so a walk that keeps finding resident rows never falls back
             * to one read a block.) */
            prefetch_next();
            continue;   /* the same block is retried */
        }
        /* The piece's bytes must be in the stage before its rows may be reused -- and before the
         * layer's store writes this step's tokens into them. A copy that cannot be issued or does not
         * land in 20 s fails the fill by name (the caller's wait would read a half-filled stage). */
        /* AUDIT #1: a piece's descriptors are dead only when its bytes have landed; stage_copy_now is
         * a host wait on the list's own completion word, so the release belongs after it. A copy that
         * fails keeps the hold: its re-issued list may still land and reads these same plane rows. */
        if (!stage_copy_now(ctx, *o)) {
            RAD_ERR("kv streaming: a staged pass's piece (layer %d, %lld segment(s), %lld B) could not "
                    "be copied into the stage; the fill fails by name", layer,
                    (long long)o->len.size(), (long long)o->bytes);
            return false;
        }
        rad_kv_nvme_stage_hold((const void*)st, 0);
        g_pass.bytes += (uint64_t)o->bytes;
        const int64_t took = nvmetier_stage_return(st, piece_ids.data(), (int64_t)piece_ids.size());
        o->src.clear(); o->dst.clear(); o->len.clear(); o->bytes = 0;
        if (took <= 0 && ++stalled > 2) {
            rowless = true;
            rowless_blk = (int32_t)((spans[si].off + so) / bb);
            break;
        }
        if (took > 0) stalled = 0;
        /* THE ROWS THE PIECE GAVE BACK ARE THE NEXT PIECE'S (14.12.): fetch the misses the walk will
         * meet next as ONE batch now, so the walk does not read them one a block. */
        prefetch_next();
    }
    /* AUDIT #1 (16.12.), THE HOLD'S EXIT RULE: release at the exit ONLY when this fill leaves no
     * built piece (`o->src` empty). A walk that SUCCEEDS still leaves its LAST piece in `*o` for the
     * caller's own arm (above), and that arm is not a host proof -- so the hold is KEPT here and the
     * next host proof releases it: the next fill's rad_stream_sync (above, past the waits the caller
     * enqueued for the armed list), a host-waited piece copy, a take refused after that sync, or the
     * new STEP's boundary (kvstream_enter's prove + sync). A failed copy returns above and keeps it by
     * construction; a failed sync keeps it too while a piece is in hand (g1 decision [8]), and the
     * next step's boundary is the net either way. Releasing unconditionally here instead dropped the
     * hold before the caller armed the tail, so the next fill's first-miss floor could lower -- and
     * its next batch re-scatter -- the rows that tail's descriptors name (finding 1, across fills).
     * With `pieces` off a list this fill built is still named (the registration is not gated on the
     * mode, above), so the exit rule is the same: `o->src` empty means nothing of this fill's is
     * pending and the release is a host proof. */
    if (o->src.empty() && rad_kv_nvme_stage_hold) rad_kv_nvme_stage_hold((const void*)st, 0);
    if (rowless) {
        /* BLKDBG: the refused block's whole row-map history (reserve/fill/forget/evict with the
         * actor and the epoch), so a rowless stage range names its own cause. */
        rad_kv_nvme_dump_block((const void*)st, (long long)rowless_blk);
        static std::atomic<int> said{0};
        if (!(said.fetch_or(1) & 1))
            RAD_ERR("kv streaming: a prefill stage block %d has no row in the NVMe tier (NOMIRROR): "
                    "the stage cannot be filled from the store, so the step fails by name",
                    rowless_blk);
        return false;
    }
    return o->bytes > 0;
}

/* Whether the card has the DMA queue the pipelined path needs. */
bool dma_stage(Ctx* c) {
    static const bool on = rad_xp_supported(c->device()) != 0;
    return on;
}

/* S3-P: ONE PIECE's copy, issued and WAITED FOR ON THE HOST here: the caller takes the piece's rows
 * back and the layer's store writes over them, so the bytes must be in the stage before this call
 * returns. The list protocol is the pipe's own (a DMA list writes its completion word; the host polls
 * it, 20 s bound), but with no ride: a ride is released by the compute stream, and this call must not
 * depend on a stream that may be parked behind the layer's own work. Bounded like arm_and_submit's
 * split: no list is longer than the ring's room in dwords. */
bool stage_copy_now(Ctx* c, const StageSrc& s) {
    if (s.len.empty()) return true;
    static thread_local uint32_t* word = nullptr;
    if (!word) word = (uint32_t*)rad_dev_alloc_uncached(64);
    if (!word) return false;
    const int cf = fn4::core_form();
    const bool kvx = (cf & 64) != 0;
    /* lever KVX-T is NOT taken here (13.12., the AgentX c32 cell): THIS list is waited for on the
     * host inside the step -- the caller takes its rows back only after the bytes landed -- so a
     * gate on the card's SDMA-AR busy word would put a collective's whole duration into the fill,
     * and the 20 s bound failed the step by name four times on that wait (layers 40, 39, 35).
     * The PIPELINED lists keep the gate (arm_and_submit): they share the engine while the
     * compute stream runs ahead, which is the lever's case. Same bytes, same order; only the cut
     * differs (an ungated section's pieces are kXpMaxCopy, not kXpGatePiece). */
    const unsigned flags = RAD_XP_NO_YIELD | (kvx ? RAD_XP_ENGINE0 : 0u);
    const int64_t ring = rad_xp_depth(c->device());
    const int64_t n = (int64_t)s.len.size();
    /* A range whose own packets exceed the ring's room can never be issued: fail the fill by name
     * (the caller refuses the step) rather than block inside the queue's room check. */
    if (ring > 0)
        for (int64_t k = 0; k < n; ++k)
            if (kvx::xp_range_dwords(s.len[(size_t)k], false) > ring - kvx::kXpListSlack) return false;
    int64_t done = 0;
    while (done < n) {
        int64_t take = n - done;
        if (ring > 0) take = kvx::xp_batch_segments(n - done, s.len.data() + done, false, ring);
        if (take <= 0) return false;
        *word = 1u;   /* host store before the submit; the list writes 0 at its end */
        if (rad_xp_list(c->device(), nullptr, (int)take, s.src.data() + done, s.dst.data() + done,
                        s.len.data() + done, word, 0, flags) != RAD_OK)
            return false;
        /* ONE RE-ISSUE ON A TIMEOUT (13.12.): a list whose word has not been written in 20 s is the
         * engine not having run it (the fill's own host wait is a sync of the stream before it, so
         * this is the device's own progress, not a ride). The same descriptors write the same bytes
         * to the same stage offsets, so a second list is exact; the first may still land and writes
         * the same bytes again. One re-issue, then the fill fails by name. */
        for (int tries = 0;; ++tries) {
            const auto t0 = std::chrono::steady_clock::now();
            while (*(volatile uint32_t*)word != 0u &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20))
                std::this_thread::yield();
            if (*(volatile uint32_t*)word == 0u) break;
            if (tries >= 1) return false;
            uint64_t nb = 0;
            for (int64_t k = done; k < done + take; ++k) nb += s.len[(size_t)k];
            RAD_INFO("rank %d: kv streaming: a stage piece's list (%lld segment(s), %lld B) has not "
                     "landed in 20 s (behind %lld list(s)); re-issued once", c->rank(),
                     (long long)take, (long long)nb, (long long)rad_xp_behind(c->device()));
            *word = 1u;
            if (rad_xp_list(c->device(), nullptr, (int)take, s.src.data() + done, s.dst.data() + done,
                            s.len.data() + done, word, 0, flags) != RAD_OK)
                return false;
        }
        done += take;
    }
    ++g_pass.batches;
    g_pass.descs += (uint64_t)n;
    return true;
}

/* The one list in flight per rank thread: the layer it fills and the ride it waits on. */
struct StagePipe {
    RadEvent done = nullptr;
    int      inflight = -1;    /* the layer the outstanding list fills */
    int      group = -1;
    void*    mark = nullptr;
    int64_t  bytes = 0;        /* what that list was told to move, for the pass's counter */
};
thread_local StagePipe g_pipe;
/* The layer's ranges, rebuilt for each list: rad_xp_list writes them into its ring at once. */
thread_local StageSrc g_src;
thread_local bool g_warned_ride = false;

/* A list handed over by arm_and_submit() is normally waited for by the next kvstage_wait or
 * consumed by kvstage_next, but a pass can end with one in flight. On the transition back to the
 * ring such a list, still writing base + 0, would land on the ring's layer-0 slots after the
 * refill the map reset causes, and `res` would call another layer's bytes resident. */
static void stage_pipe_drain(Ctx* c) {
    if (g_pipe.inflight < 0) return;
    (void)rad_event_wait(c->stream(), g_pipe.done);
    g_pipe.inflight = -1;
    g_pipe.group    = -1;
    g_pipe.bytes    = 0;
    rad_ride_release(g_pipe.mark, nullptr, 0);
    g_pipe.mark = nullptr;
}

/* AUDIT #1 (16.12.), the STEP BOUNDARY's proof: enqueue the outstanding list's wait in stream order
 * so the caller's rad_stream_sync covers it. rad_event_wait is "stream waits; no host sync", so the
 * sync alone would prove nothing. It does not touch g_pipe's fields: kvstage_run's own wait for the
 * same event is idempotent. */
static void stage_pipe_prove(Ctx* c) {
    if (g_pipe.inflight >= 0 && g_pipe.done) (void)rad_event_wait(c->stream(), g_pipe.done);
}

/* Arm the completion word in stream order and hand the list over. The arm (a 1 written by the
 * weight table's patch dispatch, runtime/wtab.h) is also what completes the list's ride, so the
 * list cannot write its 0 before the 1 the wait looks for. */
bool arm_and_submit(Ctx* c, int group, int layer, const StageSrc& s, void* mark) {
    uint32_t* word = nullptr;
    if (!g_pipe.done || rad_event_dma(g_pipe.done, c->stream(), &word) < 0) return false;
    WtabPatch arm;
    arm.n = 1;
    arm.dst[0] = (void**)(void*)word;
    arm.val[0] = (void*)(uintptr_t)1;
    if (wtab_patch(arm, c->stream()) < 0) return false;
    /* No yield: the compute stream waits on this copy, so yielding the link to a hold whose release
     * is behind that wait would deadlock (docs/KV-STREAMING.md §6.1). */
    /* Qwen lane L2 lever KVX (fn4 core_form bit 64, read at every list, so a tape's play follows the switch): the list goes to the
     * card's engine-0 DMA queue instead of the prefetch queue, which shares engine 1 with libr4d's SDMA-AR copies (one engine
     * round-robins the two queues a packet at a time). The same packets in the same order, the same `done` word and ride: timing
     * only. Each rank thread says when its lists change engine (the kit's engagement line). */
    const int cf = fn4::core_form();
    const bool kvx = (cf & 64) != 0;
    /* lever KVX-T (core_form bit 32) is NOT taken by the STAGE path (13.12., the AgentX c32 cell):
     * a gated list's POLL waits for the card's SDMA-AR busy word, and under the S3 staged fill's
     * churn the engine was found wedged behind it -- "a full DMA ring has seen no queue advance for
     * 5 s" with a hung aql_wait_signal / k_sdma_waitq kernel named on every card, twelve times in
     * one cell, after which the fill failed by name at its 20 s bounds (piece copies of 2 KiB and of
     * 8 MiB alike). The lever's measured share (6.33 ms of a 4,096-row pass, 03.12.) is not worth a
     * wedged device. The packets are the pre-KVX-T ones: the same bytes in the same order. */
    const bool kvt = false;
    thread_local int kvx_last = -1;
    if ((kvx ? 1 : 0) + (kvt ? 2 : 0) != kvx_last) {
        RAD_INFO("rank %d: kv streaming: lever KVX (core_form bit 64): the stage lists now go to DMA engine %d (%s); lever KVX-T "
                 "(core_form bit 32) is not taken by the stage path (the same ungated packets)", c->rank(), kvx ? 0 : 1,
                 kvx ? "a queue of their own; the SDMA-AR copies keep engine 1" : "the prefetch queue, beside the SDMA-AR copies");
        kvx_last = (kvx ? 1 : 0) + (kvt ? 2 : 0);
    }
    /* BOUNDED BATTLES (07.12 gate C, the 1M DMA jam): a list longer than the ring's room would
     * block this thread inside the engine's room check while the engine waits for that same
     * list's arm. Split the fill into lists of xp_seg_max(ring depth) segments, submit them in
     * order and WAIT for each before the next (its arm was patched on the stream before its list,
     * so the wait is ordered after the list that writes its word); the last keeps today's pipe
     * protocol. A single segment larger than the ring, or more batches than the ceiling, fails
     * the step by name -- never a wait. */
    static const int64_t kMaxBatches = 4096;
    const int64_t ring = rad_xp_depth(c->device());
    const int64_t nseg = (int64_t)s.len.size();
    /* An UNKNOWN ring depth (the DMA queue not opened yet on the first fill, or a backend with no
     * xp_depth) must NOT refuse the fill: it is then issued as today's single list, and only a
     * KNOWN ring that cannot hold it is split. Returning false here failed the first pass with no
     * named error and wedged the step -- the 07.12 mirror regression, bisected to e3601863. */
    const bool ring_known = ring > 0;
    /* The batches are sized in DWORDS (07.12. review, M2): a gated piece emits a 6-dword POLL plus
     * its 7-dword COPY and a long range several COPYs, so one packet a segment under-counted the
     * ring and a "fits" batch overran it -- dma_put then blocked this thread in its room wait while
     * the ring waited for this list's own mark (the mirror-mode stage wedge; mirror stage ranges are
     * multi-MiB). A lone range whose own packets exceed the ring's room fails the step by name. */
    for (size_t k = 0; k < s.len.size(); ++k)
        if (ring_known && kvx::xp_range_dwords(s.len[k], kvt) > ring - kvx::kXpListSlack) {
            rad_step_fail(c, "kv streaming: a stage range needs more DMA ring room than the ring "
                             "has; the fill cannot be issued (the step fails by name, it never waits)");
            return false;
        }
    /* ONE LIST WHEN THE DWORDS FIT (07.12. second shape): a list is legal with many COPY descriptors,
     * so a fill the ring can hold must never split -- that restores mirror mode's single list (and
     * its pipe protocol) byte for byte, and the small first passes never split at all. */
    int64_t total_dw = 0;
    for (size_t k = 0; k < s.len.size(); ++k) total_dw += kvx::xp_range_dwords(s.len[k], kvt);
    const int64_t batches = (!ring_known || total_dw <= ring - kvx::kXpListSlack)
                                ? 1 : kvx::xp_batches_for(s.len.data(), nseg, kvt, ring);
    if (batches > kMaxBatches) {
        rad_step_fail(c, "kv streaming: the stage fill needs more DMA batches than the ceiling "
                         "(4096); the step fails by name rather than wait");
        return false;
    }
    if (batches > 1) {
        static std::atomic<int> said{0};
        if (!(said.fetch_or(1) & 1))
            RAD_INFO("kv streaming: the stage fill is split into bounded DMA lists: ring %lld "
                     "dwords, %lld segment(s) in %lld dword(s) a list within ring - %lld; this fill "
                     "%lld segments in %lld list(s)", (long long)ring,
                     (long long)kvx::xp_batch_segments(nseg, s.len.data(), kvt, ring),
                     (long long)kvx::xp_range_dwords(s.len[0], kvt), (long long)kvx::kXpListSlack,
                     (long long)nseg, (long long)batches);
    }
    g_pass.batches += (uint64_t)batches;
    g_pass.descs   += (uint64_t)nseg;
    int64_t done = 0;
    while (done < nseg && batches > 1) {
        const int64_t take = kvx::xp_batch_segments(nseg - done, s.len.data() + done, kvt, ring);
        if (done + take >= nseg) break;   /* the tail keeps the pipe's own word, as today */
        /* EACH BATCH'S WORD IS WRITTEN BY ITS OWN DMA LIST (07.12. third shape): rad_xp_list writes
         * done_val to `done` at the list's end (device.h's contract), so the host wait below can
         * ONLY be satisfied by DMA progress -- no arm patch on the compute stream and no event_dma,
         * nothing that a stream parked behind an AR kernel has to advance (the old arm-on-stream
         * word and the later many-outstanding-batches shape both jammed the ring at 1M: the
         * k_sdma_waitq room wait blocked this thread while the AR waited on it). The word is the
         * pipe's own per-list protocol; the last batch keeps the pipe's arm/event protocol exactly,
         * so an unsplit fill is byte for byte today's. */
        static thread_local uint32_t* batch_word = nullptr;
        if (!batch_word) batch_word = (uint32_t*)rad_dev_alloc_uncached(64);
        if (!batch_word) {
            rad_step_fail(c, "kv streaming: the stage fill's split has no completion word (a pinned "
                             "allocation failed); the step fails by name");
            return false;
        }
        *batch_word = 1u;   /* host store before the submit; the list writes 0 at its end */
        /* NO RIDE EITHER (07.12., the 1M cell's named timeout): a ride is released by the compute
         * stream, so a batch whose mark is a ride cannot start while that stream is parked behind
         * the AR kernel -- the same circularity one step earlier. A split batch starts at once;
         * the ring's own room check (DMA progress) is its backpressure, and the per-batch
         * completion wait above means at most one batch is outstanding at a time. */
        const int rc = rad_xp_list(c->device(), nullptr, (int)take, s.src.data() + done,
                                   s.dst.data() + done, s.len.data() + done, batch_word, 0,
                                   RAD_XP_NO_YIELD | (kvx ? RAD_XP_ENGINE0 : 0u) | (kvt ? RAD_XP_GATE_AR : 0u));
        if (rc != RAD_OK) {
            rad_step_fail(c, "kv streaming: a bounded DMA batch of the stage fill could not be "
                             "issued; the step fails by name");
            return false;
        }
        /* Bounded HOST wait on the DMA's own word (no lock is held here: the stage driver takes
         * none). A batch that does not complete in 20 s fails the step by name, never waits. */
        const auto bt0 = std::chrono::steady_clock::now();
        while (*(volatile uint32_t*)batch_word != 0u &&
               std::chrono::steady_clock::now() - bt0 < std::chrono::seconds(20))
            std::this_thread::yield();
        if (*(volatile uint32_t*)batch_word != 0u) {
            rad_step_fail(c, "kv streaming: a bounded DMA batch of the stage fill did not complete "
                             "within 20 s (the DMA queue's own word); the step fails by name");
            return false;
        }
        done += take;
    }
    /* the tail (and, unsplit, the whole fill) on the pipe's own word: today's protocol */
    if (rad_xp_list(c->device(), mark, (int)(nseg - done), s.src.data() + done,
                    s.dst.data() + done, s.len.data() + done, word, 0, RAD_XP_NO_YIELD | (kvx ? RAD_XP_ENGINE0 : 0u) | (kvt ? RAD_XP_GATE_AR : 0u)) != RAD_OK)
        return false;
    g_pipe.inflight = layer;
    g_pipe.group = group;
    g_pipe.mark = mark;
    g_pipe.bytes = s.bytes;
    if (trace_stage())
        RAD_INFO("kv streaming: handed over layer %d (%lld bytes), behind %lld", layer,
                 (long long)s.bytes, (long long)rad_xp_behind(c->device()));
    return true;
}

/* The copy on the compute stream: for a backend with no DMA queue, and when no ride is spare. */
int serial_stage(Ctx* c, const StageSrc& s) {
    RadStream st = c->stream();
    for (size_t i = 0; i < s.len.size(); ++i) {
        void* d = (void*)(uintptr_t)s.dst[i];
        const void* f = (const void*)(uintptr_t)s.src[i];
        const int64_t n = (int64_t)s.len[i];
        const int rc = ((n | (int64_t)s.dst[i] | (int64_t)s.src[i]) & 15) == 0
                           ? rad_memcpy_ranges_async(d, f, n, nullptr, 0, st)
                           : rad_memcpy_async(d, f, n, st);
        if (rc < 0) return rc;
    }
    return 0;
}

void count_stage(Ctx* c, int layer, int64_t bytes) {
    g_last_layer = layer;
    g_pass.layers += 1;
    g_pass.bytes  += (uint64_t)bytes;
    if (trace_stage() && c->rank() == 0)
        RAD_INFO("kv streaming: stage layer %d (%lld bytes)", layer, (long long)bytes);
}

/* While recording, a host tape step that re-runs the arm and the submit at every play. */
int stage_issue_host(Ctx* c, int group, int layer, bool after) {
    if (c->recording())
        return c->tape_kv_stage(after, group, layer);
    return kvstage_run(c, group, layer, after);
}

}  /* namespace */

/* Before the layer's store: wait for the pipelined copy, or copy now. 1 when staged, 0 when the
 * group has no stage view. A failure fails the step and returns 1, so the caller stops rather
 * than read an unstaged layer. */
static int kvstage_wait(Ctx* c, int group, const RadKVGroupBatch* kvb, int layer) {
    if (!c || !kvb || !kvb->stream) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (b && b->slot_on) {   /* lever KVSC: the layer's promotion list, not a stage copy */
        if (layer == g_last_layer) return 1;
        return stage_issue_host(c, group, layer, false);
    }
    if (!b || !b->has_stage || b->depth != 1) return 0;
    if (layer == g_last_layer) return 1;
    return stage_issue_host(c, group, layer, false);
}

/* After every attention launch of `layer`: start the copy of the group's next layer, riding the
 * next dispatch on the compute stream. Nothing reads the stage again before the next layer's
 * wait. */
static int kvstage_next(Ctx* c, int group, int layer) {
    if (!c) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (!b || b->slot_on || !b->has_stage || b->depth != 1) return 0;   /* lever KVSC: no next copy to start */
    return stage_issue_host(c, group, layer, true);
}

int kvstage_run(Ctx* c, int group, int layer, bool after) {
    if (!c) return 0;
    const RadBatch* b = c->batch();
    const RadKVGroupBatch* kvb = nullptr;
    if (b)
        for (int i = 0; i < b->n_kv_groups; ++i)
            if ((int)b->kv[i].group == group) { kvb = &b->kv[i]; break; }
    if (!kvb || !kvb->stream) return 0;
    const KVPoolBinding* kb = c->kv_binding(group);
    /* lever KVSC: before the layer's store, the stream waits for this rank's last promotion list of the layer (the build
     * issued it behind every pass before this one, or ahead of them when nothing in flight touches what it moves); a list
     * already landed costs one barrier that passes. Nothing to do after the attention. Re-run at every play (tape_kv_stage). */
    if (kb && kb->slot_on) {
        if (after) return 0;
        const int64_t li = c->kv_layer_index(group, layer);
        if (li >= 0 && (size_t)li < kb->slot_ev.size() && kb->slot_ev_live[(size_t)li] && kb->slot_ev[(size_t)li]) {
            if (rad_event_wait(c->stream(), kb->slot_ev[(size_t)li]) < 0) {
                rad_step_fail(c, "kv streaming: the compute stream could not wait for the slot cache's promotion copy of a "
                                 "layer (lever KVSC); the layer's attention would read slots the copy has not filled");
                return 1;
            }
        }
        count_stage(c, layer, 0);
        return 1;
    }
    if (!kb || !kb->has_stage || kb->depth != 1) return 0;

    if (!after) {
        /* Make `layer`'s row whole. A pipelined list was handed over at the layer before; its
         * wait is a barrier on the compute stream. */
        if (g_pipe.inflight >= 0 && (g_pipe.inflight != layer || g_pipe.group != group)) {
            /* A list for a layer this pass does not read (one an earlier pass started): it must
             * land before anything rewrites the buffer. */
            (void)rad_event_wait(c->stream(), g_pipe.done);
            g_pipe.inflight = -1;
            g_pipe.bytes = 0;
            rad_ride_release(g_pipe.mark, nullptr, 0);
            g_pipe.mark = nullptr;
        }
        if (g_pipe.inflight == layer && g_pipe.group == group) {
            if (rad_event_wait(c->stream(), g_pipe.done) < 0) {
                rad_step_fail(c, "kv streaming: the compute stream could not wait for the stage copy "
                                 "the DMA engine is filling; the layer's attention would read the "
                                 "previous layer's bytes");
                return 1;
            }
            const int64_t moved = g_pipe.bytes;
            g_pipe.inflight = -1;
            g_pipe.bytes = 0;
            rad_ride_release(g_pipe.mark, nullptr, 0);
            g_pipe.mark = nullptr;
            count_stage(c, layer, moved);
            return 1;
        }
        StageSrc& s = g_src;
        if (!stage_src(c, group, kvb, layer, &s)) {
            rad_step_fail(c, kb->cst_on ? "kv streaming: lever CST (RADIANCE_FN4_KVS_CST): a translated range of the pass lies "
                                          "outside the layer's mirror row or the stage (or the pass has none), so the attention "
                                          "would read an unstaged layer"
                                        : "kv streaming: a layer needs its prefill stage but the group has no host "
                                          "mirror row for it, so the attention would read an unstaged layer");
            return 1;
        }
        /* Nothing pipelined (the pass's first layer): copy now and wait, in the layer's prologue. */
        if (dma_stage(c)) {
            if (!g_pipe.done && rad_event_create_local(&g_pipe.done) < 0) g_pipe.done = nullptr;
            void* mark = nullptr;
            if (g_pipe.done && rad_ride(c->stream(), &mark) == RAD_OK) {
                if (arm_and_submit(c, group, layer, s, mark)) {
                    const bool ok = rad_event_wait(c->stream(), g_pipe.done) >= 0;
                    g_pipe.inflight = -1;
                    rad_ride_release(mark, nullptr, 0);
                    if (ok) {
                        count_stage(c, layer, s.bytes);
                        return 1;
                    }
                } else {
                    rad_ride_release(mark, nullptr, 0);
                }
            }
        }
        if (serial_stage(c, s) < 0) {
            rad_step_fail(c, "kv streaming: the prefill stage copy failed; the layer's attention "
                             "would read the previous layer's bytes");
            return 1;
        }
        count_stage(c, layer, s.bytes);
        return 1;
    }

    /* The group's next bound layer, if any. */
    int next = -1;
    const auto& ls = kb->layer_slot;
    for (int l = layer + 1; l < (int)ls.size(); ++l)
        if (c->kv_layer_index(group, l) >= 0) { next = l; break; }
    if (next < 0 || !dma_stage(c)) return 0;
    if (!g_pipe.done && rad_event_create_local(&g_pipe.done) < 0) g_pipe.done = nullptr;
    if (!g_pipe.done) return 0;
    StageSrc& s = g_src;
    if (!stage_src(c, group, kvb, next, &s)) return 0;
    /* No spare ride: the next layer's wait copies it on the compute stream. */
    void* mark = nullptr;
    if (rad_ride(c->stream(), &mark) != RAD_OK) {
        if (!g_warned_ride) {
            g_warned_ride = true;
            RAD_INFO("rank %d: kv streaming: no spare ride for the stage's DMA list, so its layer "
                     "copies serially", c->rank());
        }
        return 0;
    }
    if (!arm_and_submit(c, group, next, s, mark)) {
        rad_ride_release(mark, nullptr, 0);
        return 0;
    }
    return 0;
}

}  /* namespace rad */

extern "C" int rad_kv_stage_layer(RadCtx* c, rad_kvgroup group, const RadKVGroupBatch* kvb,
                                  int layer) {
    using namespace rad;
    if (!c || !kvb || !kvb->stream) return 0;
    const int r = kvstage_wait(static_cast<Ctx*>(c), group, kvb, layer);
    /* fn4 kvs_apart: 2 = staged on a stage funded beside the ring (the store then also keeps the ring current); lever RIDE:
     * 3 = that, and the pass's decode rows ride the ring (their blocks are not staged: they resolve and attend on the ring) */
    if (r == 1) {
        const KVPoolBinding* b = static_cast<Ctx*>(c)->kv_binding(group);
        if (b && b->stage_apart) return b->ride ? 3 : 2;
    }
    return r;
}

/* Qwen build lane, lever KVSC: the translated flat slots of the pass's build (this rank's copy), for the identity store of a
 * pass on the slot view; null on every other pass (the identity store then takes the batch's own slots, as today). */
extern "C" const int32_t* rad_kv_stage_slots(RadCtx* c, rad_kvgroup group) {
    using namespace rad;
    if (!c) return nullptr;
    const KVPoolBinding* b = static_cast<Ctx*>(c)->kv_binding(group);
    if (b && b->cst_on) return b->cst_flat;   /* lever CST: a translated pass's flat slots (kvstream/cst.h) */
    return b && b->slot_on ? b->slot_flat : nullptr;
}

extern "C" int rad_kv_stage_next(RadCtx* c, rad_kvgroup group, int layer) {
    using namespace rad;
    if (!c) return 0;
    return kvstage_next(static_cast<Ctx*>(c), group, layer);
}

/* Qwen lane L2 lever KVX-T: libr4d asks at every SDMA-AR launch whether to mark it on the card's busy word (dlsym from the engine
 * binary): 1 while fn4 core_form bit 32 is set. */
extern "C" int rad_kvx_gate_on(void) { return (rad::fn4::core_form() & 32) != 0; }
