/* engine.cpp -- the step loop and the server: Engine construction, the per-rank threads, the
 * step loop and the server it runs under. Bring-up, the drafters and the buffer probe live in
 * their own files (engine_priv.h).
 */
#include "engine_priv.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/shape_driver.h"
#include "kld.h"
#include "mm/processor.h"
#include "mm/media.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "kvstream/cst.h"
#include "kvstream/latch.h"
#include "kvstream/nvmetier.h"
#include "kvstream/plan.h"
#include "kvstream/stage.h"
#include "sample/accept.h"
#include "sched/scheduler.h"
#include "runtime/fn4_switch.h"
#include "server/adapters.h"
#include "server/server.h"
#include "server/sink.h"
#include "server/liveview.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <algorithm>
#include <map>
#include <fstream>
#include <functional>
#include <utility>
#include <vector>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>

#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
#include <string>
#endif

namespace rad {

#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
namespace {
struct KVRollbackTestEvidence {
    bool waiting_for_greedy = false;
    std::string report_path;
    uint64_t seq = 0;
    int step = -1;
    int proposals = 0;
    int accepted = -1;
    int32_t group = -1;
    int64_t prefix_before = 0;
    int64_t rollback_tokens_before = 0;
    int64_t rollback_to_tokens = 0;
    int64_t prefix_after_rollback = -1;
    int64_t first_block_pos = 0;
    int64_t block_size = 0;
    int64_t n_layers = 0;
    int64_t bytes_per_layer = 0;
    std::vector<int32_t> logical_blocks;
    std::vector<int32_t> physical_slots;
    std::vector<uint8_t> before;
    uint64_t after_hash = 0;
    bool bytes_equal = false;
    bool mapping_equal = false;
    bool negative_control_detected = false;
};

uint64_t kv_test_hash(const std::vector<uint8_t>& bytes) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    return h;
}

bool kv_test_bytes_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

template<class RankT>
bool kv_test_snapshot(RankT& rank, uint64_t seq, int32_t group, int64_t prefix_tokens,
                      int64_t* first_block_pos, std::vector<int32_t>* logical,
                      std::vector<int32_t>* physical, std::vector<uint8_t>* bytes) {
    const KVGroupPlan* p = rank.kv.plan(group);
    if (!p || p->zero || !p->paged() || p->kind != RAD_KV_FULL || p->streamed() || p->bks ||   /* lever BKS: slots */
        p->n_layers <= 0 || p->block_size <= 0 || !p->base) return false;
    const auto& table = rank.kv.block_table(seq, group);
    const int64_t first_pos = rank.kv.first_block_pos(seq, group);
    if (first_pos < 0 || prefix_tokens < first_pos) return false;
    const int64_t complete = (prefix_tokens - first_pos) / p->block_size;
    if (complete <= 0 || complete > (int64_t)table.size()) return false;
    if (first_block_pos) *first_block_pos = first_pos;
    /* Snapshot every complete block in the retained pre-verify prefix. The trailing partial
     * block is omitted because accepted verify tokens may legitimately fill its unused slots. */
    const int64_t nblocks = complete;
    const int64_t layer_bytes = p->layer_bytes_per_block();
    const int64_t block_bytes = p->n_layers * layer_bytes;
    if (nblocks <= 0 || layer_bytes <= 0 || p->bytes_per_block != block_bytes) return false;
    if (rad_dev_set(rank.device) < 0 || rad_stream_sync(rank.ctx.stream()) < 0) return false;
    logical->clear();
    physical->clear();
    logical->reserve((size_t)nblocks);
    physical->reserve((size_t)nblocks);
    bytes->resize((size_t)nblocks * (size_t)block_bytes);
    for (int64_t b = 0; b < nblocks; ++b) {
        const int32_t id = table[(size_t)b];
        if (id < 0 || id >= p->pool_blocks()) return false;
        logical->push_back((int32_t)(first_pos / p->block_size + b));
        physical->push_back(id);
        for (int64_t layer = 0; layer < p->n_layers; ++layer) {
            const auto* src = static_cast<const uint8_t*>(p->base) +
                              layer * p->layer_stride() + (int64_t)id * layer_bytes;
            auto* dst = bytes->data() + b * block_bytes + layer * layer_bytes;
            if (rad_memcpy_async(dst, src, layer_bytes, rank.ctx.stream()) < 0) return false;
        }
    }
    return rad_stream_sync(rank.ctx.stream()) >= 0;
}

void kv_test_write_report(const KVRollbackTestEvidence& e, bool greedy, int greedy_token,
                          int64_t tokens_at_greedy) {
    if (e.report_path.empty()) return;
    std::ofstream f(e.report_path, std::ios::trunc);
    if (!f) return;
    f << "{\"partial_rejection_observed\":true,\"step\":" << e.step
      << ",\"sequence\":" << e.seq << ",\"proposals\":" << e.proposals
      << ",\"accepted\":" << e.accepted << ",\"group\":" << e.group
      << ",\"prefix_tokens_before_verify\":" << e.prefix_before
      << ",\"rollback_tokens_before\":" << e.rollback_tokens_before
      << ",\"rollback_to_tokens\":" << e.rollback_to_tokens
      << ",\"prefix_tokens_after\":" << e.prefix_after_rollback
      << ",\"first_block_pos\":" << e.first_block_pos
      << ",\"block_size\":" << e.block_size << ",\"layers\":" << e.n_layers
      << ",\"bytes_per_layer\":" << e.bytes_per_layer << ",\"logical_blocks\":[";
    for (size_t i = 0; i < e.logical_blocks.size(); ++i) f << (i ? "," : "") << e.logical_blocks[i];
    f << "],\"physical_slots\":[";
    for (size_t i = 0; i < e.physical_slots.size(); ++i) f << (i ? "," : "") << e.physical_slots[i];
    f << "],\"committed_prefix_bytes\":" << e.before.size()
      << ",\"before_hash\":" << kv_test_hash(e.before)
      << ",\"after_hash\":" << e.after_hash
      << ",\"bytes_equal\":" << (e.bytes_equal ? "true" : "false")
      << ",\"mapping_equal\":" << (e.mapping_equal ? "true" : "false")
      << ",\"negative_control_detected\":" << (e.negative_control_detected ? "true" : "false")
      << ",\"next_greedy_decode_observed\":" << (greedy ? "true" : "false")
      << ",\"tokens_at_next_greedy_decode\":" << (greedy ? tokens_at_greedy : -1)
      << ",\"next_greedy_token\":" << (greedy ? greedy_token : -1) << "}\n";
}

KVRollbackTestEvidence& kv_test_evidence() {
    static KVRollbackTestEvidence e;
    return e;
}

template<class Output, class Ranks>
void kv_test_before_commit(const StepPlan& plan, const Output& so, int step, Ranks& ranks) {
    auto& e = kv_test_evidence();
    if (!e.waiting_for_greedy && !e.report_path.empty() && e.accepted < 0) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& entry = plan.e[i];
            if (entry.seq == e.seq && step == e.step && entry.n_spec == e.proposals &&
                (so.accepted[i] <= 0 || so.accepted[i] >= e.proposals)) {
                e = KVRollbackTestEvidence{};
                return;
            }
        }
    }
    if (!e.waiting_for_greedy) return;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& entry = plan.e[i];
        if (entry.seq == e.seq && entry.req && entry.req->sp.greedy() &&
            so.first_row[i] >= 0) {
            kv_test_write_report(e, true, so.token[i], ranks[0]->kv.seq_tokens(e.seq));
            e.waiting_for_greedy = false;
            break;
        }
    }
}

template<class Ranks>
void kv_test_prepare(const StepPlan& plan, int step, Ranks& ranks) {
    auto& e = kv_test_evidence();
    if (!e.report_path.empty() || e.waiting_for_greedy) return;
    const char* path = std::getenv("RADIANCE_TEST_KV_ROLLBACK_REPORT");
    if (!path || !*path) return;
    for (const StepEntry& entry : plan.e) {
        if (!entry.req || entry.n_spec != 7) continue;
        const int64_t prefix = entry.ctx_len;
        for (int32_t g = 0; g < ranks[0]->kv.n_groups(); ++g) {
            const KVGroupPlan* p = ranks[0]->kv.plan(g);
            if (!p || p->kind != RAD_KV_FULL || p->zero || p->streamed() || p->bks ||
                prefix < p->block_size) continue;
            KVRollbackTestEvidence candidate;
            candidate.report_path = path;
            candidate.seq = entry.seq;
            candidate.step = step;
            candidate.proposals = entry.n_spec;
            candidate.group = g;
            candidate.prefix_before = prefix;
            candidate.block_size = p->block_size;
            candidate.n_layers = p->n_layers;
            candidate.bytes_per_layer = p->layer_bytes_per_block();
            if (!kv_test_snapshot(*ranks[0], entry.seq, g, prefix, &candidate.first_block_pos,
                                  &candidate.logical_blocks, &candidate.physical_slots,
                                  &candidate.before)) continue;
            e = std::move(candidate);
            return;
        }
    }
}

template<class RankT>
void kv_test_rollback(uint64_t seq, int proposals, int accepted, int64_t valid,
                      bool before, RankT& rank) {
    auto& e = kv_test_evidence();
    if (e.report_path.empty() || e.waiting_for_greedy || seq != e.seq ||
        proposals != e.proposals || proposals != 7 || accepted <= 0 || accepted >= proposals)
        return;
    if (before) {
        e.accepted = accepted;
        e.rollback_tokens_before = rank.kv.seq_tokens(seq);
        e.rollback_to_tokens = valid;
        return;
    }
    std::vector<int32_t> logical, physical;
    std::vector<uint8_t> after;
    int64_t first_block_pos = -1;
    const bool copied = kv_test_snapshot(rank, seq, e.group, std::min(e.prefix_before, valid),
                                         &first_block_pos, &logical, &physical, &after);
    bool mapping_equal = copied && first_block_pos == e.first_block_pos &&
                         logical == e.logical_blocks && physical == e.physical_slots;
    const bool bytes_equal = copied && kv_test_bytes_equal(after, e.before);
    e.after_hash = copied ? kv_test_hash(after) : 0;
    e.bytes_equal = bytes_equal;
    std::vector<uint8_t> mutated = e.before;
    if (!mutated.empty()) mutated[0] ^= 1;
    e.negative_control_detected = !mutated.empty() && !kv_test_bytes_equal(e.before, mutated);
    const int64_t after_tokens = rank.kv.seq_tokens(seq);
    mapping_equal = mapping_equal && after_tokens == e.rollback_to_tokens;
    e.mapping_equal = mapping_equal;
    e.prefix_after_rollback = after_tokens;
    kv_test_write_report(e, false, -1, -1);
    e.waiting_for_greedy = true;
    (void)valid;  // rollback's requested length is emitted by the manager as after_tokens
}
} // namespace
#endif

/* The operator's RADIANCE_* names, captured at construction for the diagnostics report. */
Engine::Engine(Config cfg)
    : cfg_(std::move(cfg)), env_set_(diag::env_names(environ, "RADIANCE_")) {}

int32_t* Engine::Readback::reserve(int64_t count) {
    if (count <= n) return p;
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = static_cast<int32_t*>(rad_dev_alloc(count * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
    n = p ? count : 0;
    return p;
}

Engine::Readback::~Readback() {
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
}

Engine::~Engine() {
    /* The control vector's per-rank direction copies. Uploaded at declare, outside any arena, so
     * nothing else frees them; each rank's copy is freed with that rank's device bound, since the
     * allocator is per device. */
    for (const auto& r : ranks_) {
        if (!r || (size_t) r->index >= cvec_views_.size()) continue;
        const float* d = cvec_views_[(size_t) r->index].dir;
        if (!d) continue;
        if (rad_dev_set(r->device) < 0) continue;
        rad_dev_free((void*) d, RAD_MEM_DEVICE);
        cvec_views_[(size_t) r->index].dir = nullptr;
    }
    cvec_views_.clear();
    /* --profile-ops prints its final table here, the last point where the program still holds
     * the op table the rows name. */
    if (cfg_.profile_ops) for (auto& r : ranks_) r->ctx.dump_profile();
    /* (the step's pinned read-back targets -- KV streaming's counters, the KL / pooled / score rows -- are freed below, after
     * the drains: Qwen loop round 64, FINDINGS TEST note 15:08) */
    /* The tiering summary, here for the same reason, and only for a dynamic plan. Its per-layer
     * residency histogram shows whether the global ranking starved a layer, which a hit rate
     * cannot. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        LogRank lr(r->index);
        RAD_INFO("%s", r->heat.report().c_str());
        RAD_INFO("  routing evidence: %llu layer-histograms credited, %llu layer-sweeps found "
                 "nothing new, %llu dropped by a ring shallower than the run-ahead",
                 (unsigned long long)r->heat_credited, (unsigned long long)r->heat_idle,
                 (unsigned long long)r->ctx.route_dropped());
        RAD_INFO("%s", r->mover.report().c_str());
    }
    /* Drain the transfer streams before the contexts. Ctx::shutdown drains the compute streams
     * and frees the arena, but the mover's stream also copies into the arena (the prefill
     * stager's ring, lent slab slots) and would otherwise drain only later, with the mover. A fill
     * landing in a freed arena is a GPU memory fault. */
    for (auto& r : ranks_)
        if (RadStream s = r->mover.transfer_stream()) (void)rad_stream_sync(s);
    for (auto& r : ranks_) {
        r->ctx.shutdown();
        if (r->bg_ready) r->bg_ctx.shutdown();   /* qfn-on-ds lever BGL stage 2 */
    }
    /* The pinned host memory a step's own copies land in, freed only now that every compute stream has drained (Qwen loop
     * round 64, FINDINGS TEST note 15:08): a stop leaves the step issued ahead in flight (step_loop exits at its top with
     * `ahead` set), and its stream_probe_issue copies (aql_copy_link into stream_ctl_p_) ran after the free that stood above
     * -- agx34s / agx45s 'GPU memory fault ... inside FREED host-pinned 512 B ... freed 0.1-0.2 s ago', fatal, exit 70, the
     * kernel log's gfxhub page fault. */
    if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
    stream_ctl_p_ = nullptr;
    if (stream_ctlr_p_) rad_dev_free(stream_ctlr_p_, RAD_MEM_HOST_PINNED);
    stream_ctlr_p_ = nullptr;
    for (float* p : kld_host_) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    kld_host_.clear();
    if (pooled_host_) rad_dev_free(pooled_host_, RAD_MEM_HOST_PINNED);
    pooled_host_ = nullptr;
    for (auto& r : ranks_) if (r->score_host) { rad_dev_free(r->score_host, RAD_MEM_HOST_PINNED); r->score_host = nullptr; }
    /* The streamed groups' host mirrors are pinned outside every pool; freed after the contexts,
     * since a pass reads them. Safe after a failed bring-up. */
    for (auto& r : ranks_) r->kv.free_stream(rad_device_allocator());
    step_state_fini();
    ranks_.clear();
    for (TableCopy& c : table_copies_) table_copy_free(&c);
    table_copies_.clear();
    for (TableCopy& c : table_files_) ::munmap(c.base, c.bytes);
    table_files_.clear();
    for (void* p : card_copies_) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
    card_copies_.clear();
    for (TableShare& t : table_shares_) table_share_close(&t);
    table_shares_.clear();
    rad_tools_registry().close();
}

/* ================================================================== 7. serve */
/* The step loop, where every component meets. Threading per spec §1: HTTP threads feed a request
 * queue, one scheduler thread produces one step, and one thread per tensor-parallel rank owns one
 * device.
 *
 * The batch is shared by pointer and the handoff is a barrier (rank_barrier.h), entered twice per
 * step: to release the ranks against the batch, and to join them before the sampler's answer is
 * read. The scheduler thread takes part, so the width is tp + 1.
 */

int Engine::declare_sampler(int rank, RadBuilder* b, int64_t logits_width, bool sizing) {
    Rank& r = *ranks_[(size_t)rank];
    /* A sizing declare uses a throwaway sampler: the chain must be in the Program so the buffer
     * list matches, but the rank's sampler keeps the real declare's handles. */
    Sampler scratch;
    Sampler& smp = sizing ? scratch : r.sampler;
    rad_buf scratch_tok = 0;
    rad_buf& tok = sizing ? scratch_tok : r.tok_buf;

    SamplerConfig sc{};
    sc.n_vocab       = meta_.n_vocab;
    /* This rank's vocabulary width, from the declared logits buffer (see rad_tools_declare).
     * meta_.n_vocab is the whole model's on every rank. */
    sc.n_vocab_local = logits_width > 0 ? logits_width : meta_.n_vocab;
    /* This rank's first vocabulary row, which the width cannot tell. The rule restates
     * arch/common/rad_arch.h's shard_begin rather than passing through the ABI, and is checked
     * against the declared width, so a plugin that shards differently is refused at startup
     * instead of sampling with the wrong ids. */
    sc.vocab_off = 0;
    if (sc.n_vocab_local < sc.n_vocab) {
        /* rad_arch.h vocab_per_rank: the even share when tp divides the vocabulary, otherwise
         * ceil(n / tp) rounded up to a 128-row block so a block-scaled head can be cut there; the
         * last rank is short. */
        const int64_t ceil_per = (sc.n_vocab + cfg_.tp - 1) / cfg_.tp;
        const int64_t per = (sc.n_vocab % cfg_.tp == 0) ? sc.n_vocab / cfg_.tp
                                                        : (ceil_per + 127) / 128 * 128;
        sc.vocab_off = per * rank;
        const int64_t want = std::min<int64_t>(per, sc.n_vocab - sc.vocab_off);
        if (sc.vocab_off >= sc.n_vocab || want != sc.n_vocab_local) {
            RAD_ERR("rank %d declared %lld logits columns of a %lld-token vocabulary at --tp %d; "
                    "the contiguous equal split this sampler assumes wants %lld. The plugin and "
                    "core/engine.cpp disagree about which rows this rank owns.",
                    rank, (long long)sc.n_vocab_local, (long long)sc.n_vocab, cfg_.tp,
                    (long long)want);
            return RAD_E_INVAL;
        }
    }
    sc.max_seqs      = cfg_.max_seqs;
    sc.max_spec      = cfg_.n_spec;
    /* The real step bound, not the sizing declare's level: the sampler's planes must be the same
     * buffers in every declare of the program (plan_level compares them), and a step can sample
     * no more rows than the real bound lets it carry tokens. */
    sc.max_tok       = cfg_.max_tok;
    sc.rank          = rank;
    sc.world_size    = cfg_.tp;
    sc.draft_coupling = cfg_.draft_coupling;
    RAD_TRY(smp.declare(b, sc));

    /* Where the chain writes the sampled ids. The engine declares it because rad-kbench drives the
     * same chain against its own buffer. PERSIST, since the step loop copies it back after the
     * step, when a transient's storage may belong to another buffer. One id per sampler row,
     * capped as the rows are (SamplerConfig::max_tok). */
    RadBufDecl d{};
    d.dtype    = RAD_I32;
    d.rank     = 1;
    d.shape[0] = cfg_.max_seqs * (cfg_.n_spec > 0 ? cfg_.n_spec + 1 : 1);
    if (cfg_.max_tok > 0)
        d.shape[0] = std::min<int64_t>(d.shape[0], std::max<int64_t>(cfg_.max_tok, cfg_.max_seqs));
    d.kind     = RAD_BUF_PERSIST;
    tok = rad_decl_buffer(b, "sampler.tokens", &d);
    return tok ? RAD_OK : RAD_E_STATE;
}

/* ------------------------------------------------------------------ the tiering seam
 *
 * The heat engine dispatches per step, not per layer: the mover relocates only between steps
 * (Ctx::run_step syncs the residency table once at its top), so a mid-step table edit would be
 * seen by some issues and not others.
 *
 * It runs once per step, after the step's forward pass is queued:
 *
 *   - After, so it runs under the pass instead of in front of it (ahead of a draft pass the
 *     device is idle). Its changes cannot reach the pass just issued: table edits apply at the
 *     next run_step, and a freed slot is quarantined behind an event recorded after this pass.
 *   - On the trunk pass only, since a swap rarely clears the hysteresis between passes of one
 *     step and each call ranks the whole movable set. Draft-pass histograms accumulate in the
 *     step's bank and are credited next step, weighted by pass count.
 *   - `begin_dispatch` only retires; the issue call below is the other half. Retiring without
 *     issuing stalls the mover (mover.h).
 *   - It credits the previous step's histograms, whose copies land asynchronously while that step
 *     runs (spec §5.5); `histogram_ready` says which have landed.
 *
 * On long prefill chunks the host runs many steps ahead of the card, so most histograms have not
 * landed and are skipped (about 2% credited with 2048-token chunks, nearly all at decode shapes).
 * The counters report this, and the link panel's expert-streaming share reads near zero for the
 * same reason.
 *
 * `heat_seen` prevents crediting a bank twice: a bank keeps its counts until the next report, so a
 * step where a layer did not route (a drafter pass) would re-credit the stale plane.
 */
/* Every landed histogram of a step before `before_step`, oldest first per layer, into
 * `r.heat_rows`; nothing is credited yet. */
void Engine::find_histograms(Rank& r, int before_step) {
    const int n_layer = r.ctx.n_route_layers();
    if ((int)r.heat_seen.size() != n_layer) r.heat_seen.assign((size_t)n_layer, -1);
    /* Find all histograms first, then credit them in order. Each is a card-written row in host
     * memory (every line a cache miss), and one credit is too little work to hide the next fetch.
     * Prefetching two rows ahead keeps 32 lines in flight, about what one core sustains. */
    int8_t landed[kRouteBanks];
    std::memset(landed, -1, sizeof landed);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    rows.clear();
    for (int l = 0; l < n_layer; ++l) {
        /* Drain every landed histogram for the layer. The host runs this once per issued step,
         * possibly far ahead of the card, so several may have landed since the last visit, and the
         * newest is often still in flight. */
        int seen = r.heat_seen[(size_t)l];
        bool any = false;
        for (;;) {
            const int bank = r.ctx.next_histogram(l, seen, before_step, landed);
            if (bank < 0) break;
            const int32_t* h = r.ctx.last_histogram(l, bank);
            if (!h) break;
            rows.push_back({l, bank, h});
            seen = r.ctx.last_histogram_step(l, bank);
            any = true;
        }
        if (!any) ++r.heat_idle;
    }
}

/* --expert-stats: one found histogram into the rank's tally (place/xstats.h), from the same row
 * the heat engine reads. The caller holds the tally. */
static void xstats_credit(XsTally* xs, Ctx& ctx, int layer, int bank, const int32_t* h) {
    const RadRouting* rt = ctx.last_routing(layer);
    const int64_t n = rt ? std::min<int64_t>(rt->n_expert, ctx.route_n_expert()) : 0;
    xs->credit(layer, ctx.last_histogram_step(layer, bank), h, n,
               ctx.last_histogram_reports(layer, bank), rt ? rt->top_k : 0);
}

/* The drain alone, for the tally and the miss log, where the heat engine is off or the engine is
 * stopping (`before_step` INT_MAX once the streams are drained). */
void Engine::xstats_drain(Rank& r, XsTally* xs, MissRank* ml, int before_step) {
    find_histograms(r, before_step);
    std::unique_lock<std::mutex> lk;
    if (xs) lk = std::unique_lock<std::mutex>(xs->mutex());
    for (const Rank::HeatRow& hr : r.heat_rows) {
        if (xs) xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        if (ml) missl_credit(r, *ml, hr.layer, hr.bank, hr.h, before_step == INT_MAX ? -1 : before_step);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    if (xs) xs->note_dropped(r.ctx.route_dropped());
    if (ml) ml->end_drain();
}

/* RADIANCE_DEBUG_MISS_LOG (place/misslog.h): a unit's tier as the run phase reads it, the heat
 * engine's where it runs and the plan's where the plan is static. Both on the rank thread. */
void Engine::missl_credit(Rank& r, MissRank& ml, int layer, int bank, const int32_t* h,
                          int now_step) {
    const RadRouting* rt = r.ctx.last_routing(layer);
    const int64_t n = rt ? std::min<int64_t>(rt->n_expert, r.ctx.route_n_expert())
                         : r.ctx.route_n_expert();
    const bool live = r.heat.enabled();
    ml.credit(layer, r.ctx.last_histogram_step(layer, bank), h, n,
              r.ctx.last_histogram_reports(layer, bank), now_step,
              [&r, live](int32_t u) { return live ? r.heat.tier(u) : r.plan.units[(size_t)u].tier; });
}

void Engine::missl_issued(Rank& r, MissRank& ml, const RadBatch& b) {
    const bool live = r.heat.enabled();
    ml.issued(b.step, b.draft_pass, b.n_seq, b.n_seq_decode, b.n_tok,
              [&r, live](int32_t u) { return live ? r.heat.tier(u) : r.plan.units[(size_t)u].tier; });
}

/* How much of a step a trunk histogram of step `step` counts as (HeatParams::prefill_share): its
 * decode rows in full and its prefill rows at the share, over its rows. 1 where the share is 1, for
 * a draft head's layers (past the model's layers; xstats files them the same way), and for a step
 * the ring no longer holds. Under dual heat (HeatParams::prefill_decay) the decode share is the
 * decode rows' fraction and *pshare the prefill rows'; elsewhere *pshare is 0. */
float Engine::heat_share(const Rank& r, int layer, int step, float* pshare) const {
    if (pshare) *pshare = 0.0f;
    const float p = heat_dual_ ? 0.0f : heat_prefill_share_;
    if (!(p < 1.0f) || step < 0 || layer >= (int)meta_.n_layers || r.heat_steps.empty()) return 1.0f;
    const Rank::HeatStepRows& s = r.heat_steps[(size_t)(step % Rank::kHeatStepRing)];
    if (s.step != step) return 1.0f;
    const float sd = heat_step_share(p, s.n_tok, s.n_tok_decode);
    if (heat_dual_ && pshare) *pshare = 1.0f - sd;
    return sd;
}

/* The tokens of trunk step `step` as this rank issued it (Rank::heat_steps), or -1 when the ring no longer holds it. */
int64_t Engine::step_rows(const Rank& r, int step) const {
    if (step < 0 || r.heat_steps.empty()) return -1;
    const Rank::HeatStepRows& s = r.heat_steps[(size_t)(step % Rank::kHeatStepRing)];
    return s.step == step ? s.n_tok : -1;
}

/* Lever SA / HB's live counters (GET "sahb"), every step release with every rank parked. */
void Engine::sahb_note() {
    for (auto& r : ranks_) {
        if (r->index >= fn4::kSahbRanks) continue;
        const PrefillStager::SahbStats& a = r->stager.sahb();
        const HeatEngine::HbStats h = r->heat.enabled() ? r->heat.hb_stats() : HeatEngine::HbStats{};
        const int64_t v[fn4::kSahbN] = { a.short_steps, a.short_layers, a.short_units, a.short_bytes, a.pick_kept,
                                         a.pick_dropped, a.big_steps, a.expect_units, a.expect_bytes,
                                         a.expect_sum_units, a.expect_n,
                                         r->heat.enabled() ? (int64_t)r->heat.hb_reserve() : 0, h.reserved,
                                         h.resident, h.promotions, r->sa_recall_bytes };
        fn4::note_sahb(r->index, v);
        /* Lever SP (ds41-int9): GET "sp". */
        const PrefillStager::SpStats& p = r->stager.sp();
        const int64_t w[fn4::kSpN] = { p.full_steps, p.full_rows, p.full_layers, p.full_units, p.full_bytes,
                                       p.full_pick_kept, p.full_pick_dropped, p.stream_steps, p.stream_rows };
        fn4::note_sp(r->index, w);
    }
}

void Engine::tiering_dispatch(Rank& r, int step) {
    XsTally* const xs = xstats_ ? xstats_->tally(r.index) : nullptr;
    MissRank* const ml = missl_ ? missl_->rank(r.index) : nullptr;
    if (!r.heat.enabled()) {
        if (xs || ml) xstats_drain(r, xs, ml, step);
        return;
    }

    r.mover.begin_dispatch(step, &r.heat);

    find_histograms(r, step);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    const int32_t n_ex = (int32_t)r.ctx.route_n_expert();
    constexpr size_t kAhead = 2;
    std::unique_lock<std::mutex> xl;
    if (xs) xl = std::unique_lock<std::mutex>(xs->mutex());
    for (size_t i = 0; i < rows.size() && i < kAhead; ++i) r.heat.prefetch(rows[i].h, n_ex);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i + kAhead < rows.size()) r.heat.prefetch(rows[i + kAhead].h, n_ex);
        const Rank::HeatRow& hr = rows[i];
        /* A bank can hold several passes (a draft head reports once per pass into one bank), so
         * weight it by the report count, or the layer's experts are underpriced and drained. */
        const int reps = r.ctx.last_histogram_reports(hr.layer, hr.bank);
        float pshare = 0.0f;
        const float share = heat_share(r, hr.layer, r.ctx.last_histogram_step(hr.layer, hr.bank), &pshare);
        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f, share, pshare);
        /* Lever SA's pick (stage_pick): the routing of a trunk step of the stager's size, by unit. */
        if (r.stager.enabled()) {
            const int hs = r.ctx.last_histogram_step(hr.layer, hr.bank);
            if (step_rows(r, hs) >= r.stager.min_rows()) r.stager.note_routed(hr.layer, hr.h, n_ex, hs);
        }
        /* The row is in cache now. */
        if (xs) xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        if (ml) missl_credit(r, *ml, hr.layer, hr.bank, hr.h, step);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    if (xs) {
        xs->note_dropped(r.ctx.route_dropped());
        xl.unlock();
    }
    if (ml) ml->end_drain();

    /* No swaps behind a pass the stager armed: that step is bound by its own copies on the same
     * transfer stream, and the turnover slots are filled for it (below). Histograms are still
     * credited; the next unstaged step swaps on them. */
    std::vector<Swap> swaps;
    if (!r.stager.staged() && r.heat.step(&swaps) < 0) return;
    for (const Swap& s : swaps) {
        /* Contract: every proposed unit is busy until `issue` takes it or `abandon` returns it;
         * a dropped proposal stays busy forever. */
        if (r.mover.issue(s, &r.heat) < 0) r.heat.abandon(s);
    }

    /* Fill after the swaps: swaps are the policy's decisions, fills only use spare memory, and a
     * fill must not take a move record the next swap needs.
     *
     * Behind a staged pass the turnover slots are filled too, since that step swaps nothing; left
     * free, the stager would copy those residents instead (at TP2 a 160K-token prompt staged 9.6%
     * more and ran 3-5% slower).
     *
     * They stay filled until kTurnoverAfter consecutive unstaged steps (idle ticks included).
     * Otherwise a short answer or a pause drops them and the next prompt's first chunk copies them
     * back, scattering the lent residents through the pool runs the stager coalesces on (at TP2,
     * back-to-back 26K-token prompts: 33 copies per staged layer instead of 16). Decode reaches the
     * count in a few steps. */
    constexpr int kTurnoverAfter = 4;
    r.unstaged_steps = r.stager.staged() ? 0 : r.unstaged_steps + 1;
    const bool hold = r.unstaged_steps < kTurnoverAfter;
    r.mover.hold_turnover(hold);
    (void)r.mover.balance(&r.heat, !hold);
}

/* ------------------------------------------------------------------ --expert-stats
 *
 * Which model-wide expert each index of each rank's histogram is (place/xstats.h, XsMap): index e
 * is the rank's unit with group expert e, and the container's directory entry for that unit's
 * weight names the expert in the model's numbering. A checkpoint served directly has no such entry
 * and the map falls back to rank order. */
int Engine::xstats_open() {
    if (cfg_.expert_stats.empty()) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    if (n_layer <= 0) {
        RAD_WARN("--expert-stats: '%s' routes no experts; there is nothing to count and %s is not "
                 "written", meta_.name ? meta_.name : "the model", cfg_.expert_stats.c_str());
        return RAD_OK;
    }
    constexpr int32_t kUnset = INT32_MIN, kClash = -3;
    std::vector<std::vector<std::vector<int32_t>>> ids(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const Program& P = ranks_[ri]->program;
        auto& layers = ids[ri];
        layers.assign((size_t)n_layer, {});
        for (size_t w = 1; w < P.weights.size(); ++w) {
            const WeightInfo& wi = P.weights[w];
            const int32_t l = wi.decl.group.layer, e = wi.decl.group.expert;
            if (l < 0 || l >= n_layer || e < 0) continue;
            std::vector<int32_t>& row = layers[(size_t)l];
            if ((size_t)e >= row.size()) row.resize((size_t)e + 1, kUnset);
            const RadFileEntry* fe = file_ ? file_->find(wi.source) : nullptr;
            const int32_t g = fe && fe->layer == l && fe->expert >= 0 ? fe->expert : -1;
            int32_t& at = row[(size_t)e];
            /* Every weight of one unit must name the same expert. */
            at = at == kUnset ? g : at == g ? at : kClash;
        }
        for (auto& row : layers)
            for (int32_t& v : row) if (v == kUnset || v < 0) v = -1;
    }
    std::vector<int32_t> n_model((size_t)n_layer, 0);
    for (int l = 0; l < n_layer && l < meta_.n_layers; ++l) n_model[(size_t)l] = (int32_t)meta_.n_expert;
    XsMap map;
    RAD_TRY(xs_map_build(ids, n_model, (int32_t)meta_.n_layers, &map));

    XsSnapshot info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.container = cfg_.model;
    xstats_ = std::make_unique<ExpertStats>();
    if (const int st = xstats_->init(cfg_.expert_stats, map, std::move(info)); st < 0) {
        RAD_ERR("--expert-stats: cannot write %s", cfg_.expert_stats.c_str());
        xstats_.reset();
        return st;
    }
    std::map<std::string, int> how;
    int32_t mx = 0;
    for (int l = 0; l < n_layer; ++l) {
        if (map.n_expert[(size_t)l] <= 0) continue;
        ++how[map.how[(size_t)l]];
        mx = std::max(mx, map.n_expert[(size_t)l]);
    }
    std::string hs;
    for (const auto& [k, v] : how) hs += fmt("%s%d by %s", hs.empty() ? "" : ", ", v, k.c_str());
    int counting = 0;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) counting += xstats_->tally((int)ri) != nullptr;
    RAD_INFO("expert stats: %d routed layers (up to %d experts; ids %s), counted on %d of %d "
             "rank%s, written to %s every 30 s and at shutdown",
             n_layer, (int)mx, hs.c_str(), counting, cfg_.tp, cfg_.tp == 1 ? "" : "s",
             cfg_.expert_stats.c_str());
    xstats_->start();
    return RAD_OK;
}

void Engine::xstats_close() {
    if (!xstats_) return;
    xstats_->stop();
    /* The banks of the last steps are still in the ring: drain each counting rank's stream, then
     * credit them. Not after a step-loop error, where a stream may never drain. */
    if (loop_status_.load(std::memory_order_acquire) >= 0) {
        for (auto& r : ranks_) {
            XsTally* xs = xstats_->tally(r->index);
            if (!xs) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) continue;
            xstats_drain(*r, xs, nullptr, INT_MAX);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    (void)xstats_->write(true);
}

/* ------------------------------------------------------------------ RADIANCE_DEBUG_MISS_LOG
 *
 * Each rank's expert units by (routed layer, the rank's expert index): the histogram row's index
 * (place/xstats.h), which is the unit's group expert. A debug log: a file that cannot be written
 * is warned about and the engine serves without it. */
int Engine::missl_open() {
    const char* path = miss_log_path();
    if (!path) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    const int64_t n_ex = ranks_[0]->ctx.route_n_expert();
    if (n_layer <= 0 || n_ex <= 0) {
        RAD_WARN("%s: '%s' routes no experts; %s is not written", kMissLogEnv,
                 meta_.name ? meta_.name : "the model", path);
        return RAD_OK;
    }
    MlInfo info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.tp = (int)ranks_.size();
    info.n_layer = n_layer;
    info.n_trunk = (int)std::min<int64_t>(meta_.n_layers, n_layer);
    info.n_expert = n_ex;
    missl_ = std::make_unique<MissLog>();
    missl_->init(path, info);
    for (auto& rk : ranks_) {
        const Plan& p = rk->plan;
        const int64_t E = rk->ctx.route_n_expert();
        const int L = rk->ctx.n_route_layers();
        std::vector<int32_t> unit_of((size_t)std::max(L, 0) * (size_t)std::max<int64_t>(E, 0), -1);
        std::vector<int64_t> bytes(p.units.size(), 0);
        std::vector<uint8_t> cls(p.units.size(), (uint8_t)kMlOther);
        const bool live = rk->heat.enabled();
        for (size_t u = 0; u < p.units.size(); ++u) {
            const MoveUnit& mu = p.units[u];
            bytes[u] = mu.bytes;
            cls[u] = ml_class(live ? rk->heat.tier((int32_t)u) : mu.tier);
            /* Two units naming one (layer, expert): the later is the expert, as in the heat
             * engine's index. */
            if (mu.layer >= 0 && mu.layer < L && mu.expert >= 0 && mu.expert < E)
                unit_of[(size_t)mu.layer * (size_t)E + (size_t)mu.expert] = (int32_t)u;
        }
        missl_->rank(rk->index)->init(rk->index, L, info.n_trunk, E, std::move(unit_of),
                                      std::move(bytes), cls);
    }
    if (missl_->start() < 0) {
        missl_.reset();
        return RAD_OK;
    }
    RAD_INFO("miss log: %d routed layers (%d trunk), %lld experts a rank's row, %d rank%s, written "
             "to %s every second and at shutdown", n_layer, info.n_trunk, (long long)n_ex,
             info.tp, info.tp == 1 ? "" : "s", path);
    return RAD_OK;
}

/* After the rank threads stop and before xstats_close: the banks still in the ring, read without
 * crediting them, so xstats_close still finds them. */
void Engine::missl_close() {
    if (!missl_) return;
    if (loop_status_.load(std::memory_order_acquire) >= 0) {
        for (auto& r : ranks_) {
            MissRank* ml = missl_->rank(r->index);
            if (!ml) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) continue;
            find_histograms(*r, INT_MAX);
            for (const Rank::HeatRow& hr : r->heat_rows)
                missl_credit(*r, *ml, hr.layer, hr.bank, hr.h, -1);
            ml->end_drain();
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    /* The heat engine's own pricing (/stats), beside the log's. */
    std::string tail;
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        const HeatStats hs = r->heat.stats();
        tail += fmt("# heat rank %d dispatches %llu routed %llu routed_resident %llu "
                    "stream_bytes %llu route_dropped %llu\n", r->index,
                    (unsigned long long)hs.dispatches, (unsigned long long)hs.routed,
                    (unsigned long long)hs.routed_resident, (unsigned long long)hs.stream_bytes,
                    (unsigned long long)r->ctx.route_dropped());
    }
    /* ~Engine prints --profile-ops' final table set. */
    if (cfg_.profile_ops) missl_->profile_mark(missl_->last_step(), true);
    missl_->close(tail);
    missl_.reset();
}

/* qwen-mem profiling kit GO22 (RADIANCE_HOST_TL): the step the step thread is on, for its phase events (that thread's only) */
static thread_local int t_htl_step = -1;
static inline bool htl() { return rad_dev_htl_on() != 0; }

/* ------------------------------------------------------------------ the rank thread */
void Engine::rank_loop(int index) {
    Rank& r = *ranks_[(size_t)index];
    MissRank* const ml = missl_ ? missl_->rank(index) : nullptr;
    if (r.ctx.bind_thread() < 0 || (r.bg_ready && r.bg_ctx.bind_thread() < 0)) {
        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
        barrier_->abort();
    }

    for (;;) {
        if (htl()) rad_dev_htl(RAD_HTL_RK_PARK, index, 0, 0);   /* qwen-mem profiling kit GO22 */
        barrier_->arrive_and_wait();                    /* released against this step's batch */
        if (htl()) rad_dev_htl(RAD_HTL_RK_WAKE, index, 0, 0);
        if (stopping_.load(std::memory_order_acquire)) break;

        const RadBatch* b = step_batch_.load(std::memory_order_acquire);
        if (b) {
            /* This rank's view of the step, pointing at this card's staging. Its upload was issued
             * on this rank's stream, so no cross-rank fence is needed. */
            /* tp8 S5: the lane whose batch this release issues (sched_ on one lane) */
            const RadBatch* mine = gen_ ? gen_->batch_for(index)
                                        : issue_sched_.load(std::memory_order_acquire)->batch_for(index);
            if (!mine) {
                RAD_ERR("rank %d: the builder has no batch for this rank", index);
                step_status_.store(RAD_E_STATE, std::memory_order_release);
                barrier_->abort();   /* loud: the step thread reports it instead of joining */
                barrier_->arrive_and_wait();
                continue;
            }
            b = mine;
            const int what = issue_what_.load(std::memory_order_acquire);
            /* --expert-stats files each pass's step kind for the drain, which reads it a step or
             * more later. An encoder pass is not a step of the token stream. */
            if (xstats_ && what != kIssueSampler && b->enc == 0)
                if (XsTally* xs = xstats_->tally(index)) xs->issued(*b);
            /* The heat engine's prefill share reads each trunk step's rows at its drain. */
            if ((heat_prefill_share_ < 1.0f || heat_dual_ || r.stager.enabled()) && what != kIssueSampler &&
                b->enc == 0 && b->draft_pass == 0 && b->step >= 0) {
                if (r.heat_steps.empty()) r.heat_steps.resize(Rank::kHeatStepRing);
                Rank::HeatStepRows& hs = r.heat_steps[(size_t)(b->step % Rank::kHeatStepRing)];
                hs.step = b->step;
                hs.n_tok = b->n_tok;
                hs.n_tok_decode = b->n_tok_decode;
            }
            /* RADIANCE_DEBUG_MISS_LOG: the tiers this pass will read. The mover publishes only
             * between passes on this thread, so they are the ones run_step resolves. */
            const bool ml_pass = ml && what != kIssueSampler && b->enc == 0;
            if (ml_pass) missl_issued(r, *ml, *b);
            const bool hiss = index == 0 && hiss_want_ && what != kIssueSampler;   /* tp8 loop D37 */
            if (hiss) hiss_t0_ = rad_mono_ns();
            /* qfn-on-ds lever TIP: the step's snapshot row inside it, named to the plugin for this issue only */
            int64_t tip_row = 0;
            /* Only a fresh prefill step of one sequence: a step issued ahead (Scheduler::step_next, always decode) is built in
             * plan_next_ while plan() is still the previous step's (test tip4: the TIP step's row named to the decode step
             * issued ahead behind it); the plan must be this batch's (rows and phase agree). */
            /* lever NCA: a newcomer's piece issued ahead is plan_next()'s (plan() is still the step in flight's) */
            const StepPlan* tpl = !tip_on_ ? nullptr
                                : nca_issue_.load(std::memory_order_acquire) ? &issue_sched_.load(std::memory_order_acquire)->plan_next()
                                                                             : &issue_sched_.load(std::memory_order_acquire)->plan();
            if (tpl && what != kIssueSampler && b->draft_pass == 0 && b->enc == 0 && (size_t)index < tip_.size() &&
                b->phase == RAD_PHASE_PREFILL && b->n_seq == 1 && tpl->e.size() == 1 && tpl->n_tok == b->n_tok &&
                tpl->e[0].is_prefill) {
                TipRank& t = tip_[(size_t)index];
                const StepEntry* te = nullptr;
                tip_row = tip_row_of(*tpl, &te);
                if (tip_row > 0 && te) {
                    t.row = tip_row;
                    t.seq = te->seq;
                    t.ck = te->ckpt_slot;
                    t.fail = 0;
                    /* the sequence's slots are rank 0's (it hands out the ids; every rank's pools are laid out alike:
                     * state_slots_of, as save_checkpoints takes them -- a follower's own manager does not hold the sequence) */
                    const KVManager& kv = r.kv;
                    if (!state_slots_of(te->seq, &t.slots)) t.slots.assign((size_t)kv.n_groups(), -1);
                    t.slots.resize((size_t)kv.n_groups(), -1);
                    t.staged.assign((size_t)kv.n_groups(), {});
                    for (int32_t g = 0; g < kv.n_groups(); ++g) {
                        const KVGroupPlan* p = kv.plan(g);
                        if (!p || !p->stateful()) continue;
                        t.staged[(size_t)g].assign((size_t)std::max<int64_t>(p->n_layers, 0), 0);
                    }
                    if (fn4::tip_set(index, (long long)tip_row, &Engine::tip_stage, &t) <= 0) {
                        RAD_ERR("rank %d step %d: lever TIP: the plugin refused the snapshot row %lld", index, b->step,
                                (long long)tip_row);
                        step_status_.store(RAD_E_STATE, std::memory_order_release);
                        tip_row = 0;
                    }
                } else {
                    tip_row = 0;
                }
            }
            /* qfn-on-ds Qwen tp8 S7b: a leader's HEAD part of a step whose entries take a snapshot at their chunk's END
             * (RADIANCE_PP_HEAD_SNAP=1): the plugin stages their head layers' rows before X1's send (head_stage) */
            bool hs_named = false;
            if (head_snap_ && what == kIssueModel && b->draft_pass == 0 && b->enc == 0 && tip_row == 0 &&
                (size_t)index < hs_.size() && pp_head_now()) {
                const StepPlan* hp = &issue_sched_.load(std::memory_order_acquire)->plan();
                HsRank& h = hs_[(size_t)index];
                h.cur.clear();
                h.fail = 0;
                if (hp->n_tok == b->n_tok) {
                    const KVManager& kv = r.kv;
                    for (const StepEntry& e : hp->e) {
                        if (e.ckpt_slot < 0 || e.ckpt_tok < 0 || e.ckpt_tok != e.n_tokens - 1) continue;
                        HsEntry x;
                        x.seq = e.seq;
                        x.ck = e.ckpt_slot;
                        if (!state_slots_of(e.seq, &x.slots)) continue;
                        x.slots.resize((size_t)kv.n_groups(), -1);
                        x.staged.assign((size_t)kv.n_groups(), {});
                        for (int32_t g = 0; g < kv.n_groups(); ++g) {
                            const KVGroupPlan* p = kv.plan(g);
                            if (!p || !p->stateful()) continue;
                            x.staged[(size_t)g].assign((size_t)std::max<int64_t>(p->n_layers, 0), 0);
                        }
                        h.cur.push_back(std::move(x));
                    }
                }
                if (!h.cur.empty()) {
                    if (fn4::tip_set(index, -1, &Engine::head_stage, &h) <= 0) {
                        RAD_ERR("rank %d step %d: Qwen tp8 S7b: the plugin refused the head part's snapshot staging "
                                "(RADIANCE_PP_HEAD_SNAP=1 needs a cut whose head layers hold no attention)", index, b->step);
                        step_status_.store(RAD_E_STATE, std::memory_order_release);
                        h.cur.clear();
                    } else {
                        hs_named = true;
                    }
                }
            }
            if (htl() && what != kIssueSampler)   /* qwen-mem profiling kit GO22: this rank's issue window */
                rad_dev_htl(RAD_HTL_RK_ISSUE_B, index, b->step, (long long)b->n_tok | ((long long)(b->draft_pass & 0xff) << 32) |
                                                                 ((long long)b->phase << 40));
            int s = what == kIssueSampler ? RAD_OK : r.cx().run_step(b);
            if (htl() && what != kIssueSampler) rad_dev_htl(RAD_HTL_RK_ISSUE_E, index, b->step, 0);
            if (tip_row > 0) (void)fn4::tip_set(index, 0, nullptr, nullptr);
            if (hs_named) {
                (void)fn4::tip_set(index, 0, nullptr, nullptr);
                HsRank& h = hs_[(size_t)index];
                std::lock_guard<std::mutex> lk(hs_mu_);
                for (HsEntry& x : h.cur) h.done.push_back(std::move(x));
                h.cur.clear();
            }
            if (hiss) hiss_t1_ = rad_mono_ns();
            if (ml_pass && s >= 0) ml->ran(b->step, b->draft_pass, r.stager.staged());
            if (s < 0) {
                RAD_ERR("rank %d step %d: %s", index, b->step, r.cx().step_error());
                step_status_.store(s, std::memory_order_release);
                barrier_->abort();   /* loud: a stopped issuer must not leave its peers in a collective */
            } else if (b->n_out > 0 && what != kIssueModel && what != kIssueFollower) {
                /* Wait for the scheduler's sampler staging, which runs while the device executes
                 * the forward pass enqueued above, so the wait is hidden behind device work. */
                int bst = RAD_OK;
                if (htl()) rad_dev_htl(RAD_HTL_RK_BWAIT_B, index, b->step, 0);   /* qwen-mem profiling kit GO22 */
                {
                    std::unique_lock<std::mutex> lk(build_mu_);
                    build_cv_.wait(lk, [this] { return build_ready_; });
                    bst = build_status_;
                }
                if (htl()) rad_dev_htl(RAD_HTL_RK_BWAIT_E, index, b->step, 0);
                /* The sampler chain goes on the same stream behind the model with no host sync
                 * (spec §13). */
                if (bst >= 0) {
                    /* qwen-amd decode-fusion lane PROBE TC (RADIANCE_AQL_STAMP_CORE=1, measurement only): card 0's sampler chain in a
                     * stamp window of its own (phase 89); unset: nothing */
                    static const bool tc_on = [] { const char* e = std::getenv("RADIANCE_AQL_STAMP_CORE"); return e && *e && *e != '0'; }();
                    /* with RADIANCE_AQL_STAMP_RANKS=1 every rank's sampler chain on its own card (the gather's skew vs its bytes) */
                    static const bool tc_ranks = [] { const char* e = std::getenv("RADIANCE_AQL_STAMP_RANKS"); return e && *e && *e != '0'; }();
                    const bool tcw = tc_on && (index == 0 || tc_ranks);
                    if (htl()) rad_dev_htl(RAD_HTL_RK_SMP_B, index, b->step, 0);   /* qwen-mem profiling kit GO22 */
                    if (tcw) rad_dev_stamp_live(1, 89, (int)b->n_seq, (int)b->n_tok);
                    /* The scored rows first: the sampler may rewrite a row in place. */
                    if (b->draft_pass == 0 && !score_rows_.empty()) s = issue_scored_rows(r);
                    if (s >= 0) s = r.smp().run(&r.cx(), r.program.logits_buf, r.tok_buf);
                    if (tcw) rad_dev_stamp_live(0, 0, 0, 0);
                    if (htl()) rad_dev_htl(RAD_HTL_RK_SMP_E, index, b->step, 0);
                    if (s < 0) {
                        RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
                        step_status_.store(s, std::memory_order_release);
                        barrier_->abort();
                    }
                }
            }
            /* Behind the pass, once a step: see tiering_dispatch. */
            if (s >= 0 && b->draft_pass == 0 && what != kIssueModel) tiering_dispatch(r, b->step);

        }
        if (htl()) rad_dev_htl(RAD_HTL_RK_PARK, index, 1, 0);   /* qwen-mem profiling kit GO22 */
        barrier_->arrive_and_wait();                    /* joined; the scheduler may read */
        if (htl()) rad_dev_htl(RAD_HTL_RK_WAKE, index, 1, 0);
    }
}

/* ------------------------------------------------------------------ the scheduler thread */
/* lever CST (RADIANCE_FN4_KVS_CST, core/kvstream/cst.h): after the scheduler's builder carved its slab. start() checked the
 * group and the capacity; the builder must translate the same group, and every rank's binding learns its translated arrays. */
int Engine::kvcst_bind() {
    if (cst_group_ < 0) return RAD_OK;
    if (sched_.cst_group() != cst_group_) {
        RAD_ERR("lever CST (RADIANCE_FN4_KVS_CST) refused: the step builder translates group %d, the streamed group is %d",
                (int)sched_.cst_group(), (int)cst_group_);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
        KVPoolBinding* kb = ranks_[i]->ctx.kv_binding(cst_group_);
        int32_t* t = sched_.cst_table_dev((int)i);
        int32_t* f = sched_.cst_flat_dev((int)i);
        if (!kb || !t || !f) {
            RAD_ERR("lever CST (RADIANCE_FN4_KVS_CST) refused: rank %zu has no translated arrays in its step slab", i);
            return RAD_E_STATE;
        }
        kb->has_cst = true;
        kb->cst_on = false;
        kb->cst_table = t;
        kb->cst_flat = f;
    }
    kvcst().group = cst_group_;
    return RAD_OK;
}

int Engine::prepare_release(const RadBatch* b, bool switches) {
    /* fn4: runtime switch changes (POST /admin/fn4) land here, with every rank thread parked, so
     * every rank issues this step under one setting (runtime/fn4_switch.h). Nothing queued: one
     * atomic load, no lock. tp8 S5: a lane step's tail release (switches false) takes none, so its
     * two leader passes run under the setting its head ran (and shipped to the follower) under. */
    if (switches) {
        int sw[fn4::kSwitches];
        const bool fn4_changed = fn4::apply_pending(b ? b->step : -1, sw);
        if (fn4_changed) fn4_apply_changes(sw);
        /* Lever PSK design 2: the plugin's ds41_psk as the scheduler plans by it (2 / 3 anchors), read once and after
         * every change (a request takes it at admission) */
        if (fn4_changed || !psk_mode_read_) {
            psk_mode_read_ = true;
            sched_.set_psk_mode(fn4::value(fn4::kDs41Psk));
            /* lever PSK-CR (ds41-pskcr): the plugin's ds41_psk_cr and the replay's reach, read with the mode */
            sched_.set_psk_cr(fn4::value(fn4::kDs41PskCr), fn4::psk_cr_reach());
            for (auto& ls : lane_sched_) {   /* tp8 S5: every lane's scheduler (none on one lane) */
                ls->set_psk_mode(fn4::value(fn4::kDs41Psk));
                ls->set_psk_cr(fn4::value(fn4::kDs41PskCr), fn4::psk_cr_reach());
            }
        }
    }
    psk_release(b);
    /* Lever DL: the lend's target for this step, to every rank's mover (each moves its slab in its
     * own balance(), behind the step's trunk pass); and the report. Nothing when undeclared. */
    if (dl_capable_) {
        const bool want = lsched().draft_lend_wanted();
        for (auto& r : ranks_) r->mover.set_draft_lend(want);
        uint64_t ch = 0;
        const int state = draft_lend_state(&ch);
        const Mover& m0 = ranks_[0]->mover;
        fn4::note_lend_engine(state, (int64_t)m0.draft_lends(), (int64_t)m0.draft_reclaims(), m0.draft_lent_units(),
                              m0.draft_resident(), m0.draft_units(), m0.draft_slab_bytes() >> 20);
    }
    /* Lever Z0-W: the drafter's query-pass weights lent while the slab's lend is wanted and this step runs no
     * head; recalled (and copied back) before a step whose head runs. Every rank thread is parked. */
    if (const int ws = draft_w_step(); ws < 0) return ws;
    /* The arena level, recalling lent arena memory if this step needs it. Every rank thread is
     * parked, so the level can change and a recall can drain both streams. */
    if (const int as = arena_step(b); as < 0) return as;
    sahb_note();
    /* Grow the followers' pools to match rank 0's before the step's block table is used:
     * admission grew rank 0's cache and the new ids are already in the table. Done here, not on
     * the 100 ms arbiter tick, because the step is about to run; safe because every rank thread is
     * parked. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        /* A rank that cannot bind its card or follow rank 0's pool cannot run this step: fail the
         * GROUP before the release (07.12. audit) instead of continuing with a rank that will fault
         * mid-pass. */
        if (rad_dev_set(ranks_[i]->device) < 0) {
            RAD_ERR("prepare_release: rank %zu could not bind its device; the step fails before the "
                    "release", i);
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_DEVICE;
        }
        if (ranks_[i]->kv.follow(ranks_[0]->kv) < 0) {
            RAD_ERR("prepare_release: rank %zu could not follow rank 0's KV pool; the step fails "
                    "before the release", i);
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            return RAD_E_NOMEM;
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    /* The stage's ranges for every rank (kvstream/stage.h, "Volume"): the blocks the step's own
     * tables name. Rank 0's allocator hands out the block ids every rank uses, and the ranks are
     * parked, so no allocation races the read. */
    /* lever RIDE (RADIANCE_FN4_KVS_RIDE): a trunk MIXED step also gets the prefill sequences' ranges (kvstream_ride_step) */
    const bool ride = kvstream_ride_step(b);
    kvstream_step_runs(ranks_[0]->kv, b, lsched().step_seqs(b), &stage_runs_, ride ? &ride_runs_ : nullptr);
    for (auto& rk : ranks_) kvstream_bound_live(&rk->ctx, stage_runs_, ride ? &ride_runs_ : nullptr);
    return RAD_OK;
}

/* kv nvme S6: the stage's runs fetched into every rank's tier rows, ONCE for the group, before the
 * pass is released (design/NVME-KV-DESIGN-1206.md §2 "Host cache"; kvstream/stage.h's seam). The
 * runs are the seam's own choice (kvstream_pass_stage_runs), so the engine and the seam name
 * exactly the blocks the fill will read. One verdict for the whole group: under NOMIRROR every
 * rank's resolve and stage read their own rows, and the store is rank 0's, so a fetch can succeed
 * on one rank and fail on another; decided per rank inside the pass, the failing rank would skip
 * the group's setup while its peers issue their kernels and wait on the device collectives for
 * the kernels it never launches -- the 07.12 NOMIRROR stop's hang (a futexed step thread in
 * RankBarrier::arrive_and_wait beside two ranks in kfd_wait_on_events). Failing here fails the
 * step on every rank: none is released into the pass. Mirror mode fetches nothing: there a miss is
 * a cache event (the kernel reads the mirror), never a step failure, so the mode stays byte for
 * byte. */
int Engine::kvstream_stage_fetch(Scheduler& q, const RadBatch* b) {
    if (!b || ranks_.empty() || !nvmetier_rows_mode()) return RAD_OK;
    /* The group is only a group when every rank really has the same batch shape and the same view:
     * a null batch or a different n_kv_groups used to be skipped silently (07.12. audit), which
     * would fetch for some ranks and fail the step for none. */
    std::vector<const RadBatch*> rb(ranks_.size(), nullptr);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        rb[r] = q.batch_for((int)r);
        if (!rb[r]) {
            RAD_ERR("kv streaming: rank %zu has no batch for step %d, so the group fetch cannot be "
                    "taken for every rank; the step fails by name before the release", r + 0, b->step);
            return RAD_E_STATE;
        }
        if (rb[r]->n_kv_groups != b->n_kv_groups) {
            RAD_ERR("kv streaming: rank %zu has %d KV group(s) and rank 0's batch %d: the group fetch "
                    "names ids for a group some rank does not hold; the step fails by name", r + 0,
                    rb[r]->n_kv_groups, b->n_kv_groups);
            return RAD_E_STATE;
        }
    }
    std::vector<int32_t> ids;
    std::vector<const RadKVStream*> sv(ranks_.size(), nullptr);
    for (int i = 0; i < b->n_kv_groups; ++i) {
        const std::vector<KVStageRun>* runs = kvstream_pass_stage_runs(&ranks_[0]->ctx, b, i);
        if (!runs || runs->empty()) continue;
        /* The seam's run choice must be the SAME on every rank (every rank's binding was installed
         * by kvstream_bound_live; the pass fields are the same), or the fill would read blocks the
         * fetch did not name. */
        for (size_t r = 1; r < ranks_.size(); ++r) {
            const std::vector<KVStageRun>* rr = kvstream_pass_stage_runs(&ranks_[r]->ctx, rb[r], i);
            const bool same = rr && rr->size() == runs->size() &&
                              (runs->empty() ||
                               std::memcmp(rr->data(), runs->data(), runs->size() * sizeof(KVStageRun)) == 0);
            if (!same) {
                RAD_ERR("kv streaming: the stage run choice differs between rank 0 and rank %zu "
                        "(group %d, step %d): the seam would fetch different blocks per rank; the "
                        "step fails by name", r, i, b->step);
                return RAD_E_STATE;
            }
        }
        const int64_t bb = b->kv[i].stream ? b->kv[i].stream->block_bytes : 0;
        kvstream_run_ids(*runs, bb, &ids);
        if (ids.empty()) continue;
        /* Each rank's own view of the group: its rows and (S6) its resolve's copy source. */
        for (size_t r = 0; r < ranks_.size(); ++r) {
            sv[r] = rb[r]->kv[i].stream;
            if (!sv[r]) {
                RAD_ERR("kv streaming: rank %zu has no view of group %d, whose runs the group fetch "
                        "names; the step fails by name", r, i);
                return RAD_E_STATE;
            }
        }
        int64_t f = 0, m = 0;
        int bad_rank = -1;
        int32_t bad_block = -1;
        const int rc = nvmetier_fetch_group(sv.data(), (int)sv.size(), ids.data(),
                                            (int64_t)ids.size(), &f, &m, &bad_rank, &bad_block);
        if (rc != RAD_OK) {
            /* BLKDBG: the refused block's whole row-map history (reserve/fill/forget/evict with the
             * actor), then the group's failure by name. The same message every rank sees. */
            if (bad_rank >= 0 && (size_t)bad_rank < sv.size() && sv[(size_t)bad_rank] && bad_block >= 0)
                rad_kv_nvme_dump_block((const void*)sv[(size_t)bad_rank], (long long)bad_block);
            /* THE CAUSE, named: the block's store extent was refused by the checksum (a condemned
             * block), belongs to an earlier incarnation of the id (a stale read), the driver refused
             * the read of it, or nothing holds it at all. The phase label said none of them, and the
             * old two-arm text named class 1 vs everything else, so classes 3 and 4 were printed as
             * "no row and no extent" (core/kvstream/nvmetier.h, block_verdict_text). */
            const int ver = (bad_rank >= 0 && (size_t)bad_rank < sv.size() && sv[(size_t)bad_rank] &&
                             rad_kv_nvme_block_verdict)
                                ? rad_kv_nvme_block_verdict((const void*)sv[(size_t)bad_rank], bad_block)
                                : -1;
            const char* why = kvstream::block_verdict_text(ver);
            RAD_ERR("kv streaming: the stage's runs name a block the NVMe store cannot serve (NOMIRROR): "
                    "rank %d block %d: %s, so step %d fails by name on every rank before its pass is "
                    "released (group %d: %lld block(s), %lld row(s) filled, %lld left with no row)",
                    bad_rank, bad_block, why, b->step, i, (long long)ids.size(), (long long)f,
                    (long long)m);
            return rc;
        }
    }
    return RAD_OK;
}

/* fn4: the switch values apply_pending handed over (kNoChange where none), to their owners -- the
 * scheduler's setters, the engine's own levers, every rank's mover and heat engine. Every rank thread
 * is parked. A pipeline's follower runs the same (tp8 S4: its placement levers). */
void Engine::fn4_apply_changes(const int* sw) {
    /* tp8 S5: a scheduler switch reaches every lane's scheduler; the value noted is lane 0's (each
     * lane runs the same setter on the same value). One lane: the call below is sched_'s alone. */
    const auto each_lane = [this](const auto& set) {
        auto v = set(sched_);
        for (auto& ls : lane_sched_) (void)set(*ls);
        return v;
    };
    {
        {
            /* Lever PSK design 2: the scheduler's anchor stride */
            if (sw[fn4::kDs41PskK] != fn4::kNoChange)
                fn4::note_sched(fn4::kDs41PskK, each_lane([&](Scheduler& q) { return q.set_psk_k(sw[fn4::kDs41PskK]); }));
            if (sw[fn4::kDraftAdaptive] != fn4::kNoChange)
                fn4::note_draft_adaptive(each_lane([&](Scheduler& q) { return q.set_draft_adaptive(sw[fn4::kDraftAdaptive]); }));
            if (sw[fn4::kDraftDepth0] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftDepth0, each_lane([&](Scheduler& q) { return q.set_draft_depth0(sw[fn4::kDraftDepth0]); }));
            if (sw[fn4::kDraftProbe] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftProbe, each_lane([&](Scheduler& q) { return q.set_draft_probe(sw[fn4::kDraftProbe]); }));
            if (sw[fn4::kDraftHybrid] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftHybrid, each_lane([&](Scheduler& q) { return q.set_draft_hybrid(sw[fn4::kDraftHybrid]); }));
            if (sw[fn4::kDraftHybridMatch] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftHybridMatch,
                                each_lane([&](Scheduler& q) { return q.set_draft_hybrid_match(sw[fn4::kDraftHybridMatch]); }));
            if (sw[fn4::kDraftProbeBackoff] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftProbeBackoff,
                                each_lane([&](Scheduler& q) { return q.set_draft_probe_backoff(sw[fn4::kDraftProbeBackoff]); }));
            if (sw[fn4::kDraftLend] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftLend, each_lane([&](Scheduler& q) { return q.set_draft_lend(sw[fn4::kDraftLend]); }));
            if (sw[fn4::kDraftLendBorrow] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftLendBorrow, each_lane([&](Scheduler& q) { return q.set_draft_lend_borrow(sw[fn4::kDraftLendBorrow]); }));
            if (sw[fn4::kDraftLendHyst] != fn4::kNoChange)   /* lever Z0-H */
                fn4::note_sched(fn4::kDraftLendHyst, each_lane([&](Scheduler& q) { return q.set_draft_lend_hyst(sw[fn4::kDraftLendHyst]); }));
            if (sw[fn4::kDraftOcc] != fn4::kNoChange)        /* lever Z0-O */
                fn4::note_sched(fn4::kDraftOcc, each_lane([&](Scheduler& q) { return q.set_draft_occ(sw[fn4::kDraftOcc]); }));
            if (sw[fn4::kDraftOccK] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftOccK, each_lane([&](Scheduler& q) { return q.set_draft_occ_k(sw[fn4::kDraftOccK]); }));
            if (sw[fn4::kDraftDcap] != fn4::kNoChange)       /* SPB */
                fn4::note_sched(fn4::kDraftDcap, each_lane([&](Scheduler& q) { return q.set_draft_dcap(sw[fn4::kDraftDcap]); }));
            if (sw[fn4::kDraftDcapN] != fn4::kNoChange)
                fn4::note_sched(fn4::kDraftDcapN, each_lane([&](Scheduler& q) { return q.set_draft_dcap_n(sw[fn4::kDraftDcapN]); }));
            if (sw[fn4::kDraftCostAge] != fn4::kNoChange)   /* DCA */
                fn4::note_sched(fn4::kDraftCostAge, each_lane([&](Scheduler& q) { return q.set_draft_cost_age(sw[fn4::kDraftCostAge]); }));
            /* The depth-0 context skip: the engine's own (block_context_pass); 1 only where set up (fn4 refuses
             * it otherwise). */
            if (sw[fn4::kDraftCtxSkip] != fn4::kNoChange) {
                /* tp8 S5: not under lanes, which interleave the steps its ring keeps (engine_lanes.cpp) */
                /* tp8 dev D4: taken under lanes when the ring is one region a lane (RADIANCE_PP_CTXSKIP_LANES=1) */
                if (ctxs_.ready) ctxs_.on = sw[fn4::kDraftCtxSkip] == 1 && (lane_sched_.empty() || ctxs_.lanes > 1) ? 1 : 0;
                fn4::note_sched(fn4::kDraftCtxSkip, ctxs_.ready ? ctxs_.on : 0);
            }
            /* Lever Z0-W: the engine's own, acted on at the next release (draft_w_step; fn4 refuses 1 unless set up). */
            if (sw[fn4::kDraftLendW] != fn4::kNoChange) {
                dw_on_.store(sw[fn4::kDraftLendW] == 1 && dw_capable_ ? 1 : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kDraftLendW, dw_on_.load(std::memory_order_relaxed));
            }
            /* Lever Z0-A: the engine's own, read by the next arena_step (fn4 refuses 1 unless set up). */
            if (sw[fn4::kArenaD0] != fn4::kNoChange) {
                arena_d0_.store(sw[fn4::kArenaD0] == 1 ? 1 : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kArenaD0, arena_d0_.load(std::memory_order_relaxed));
            }
            /* Lever LF: every rank's mover, read by its next fill (fn4 refuses 1 unless every rank places
             * dynamically). The slots already filled keep their units. */
            if (sw[fn4::kPlaceLf] != fn4::kNoChange) {
                const int on = sw[fn4::kPlaceLf] == 1 && lf_capable_ ? 1 : 0;
                lf_on_.store(on, std::memory_order_relaxed);
                for (auto& r : ranks_) r->mover.set_place_lf(on == 1);
                fn4::note_sched(fn4::kPlaceLf, on);
            }
            /* Levers SWL / L2 (ds41-swl): every rank's mover (read by its next issue()) and heat engine (read by its
             * next step()), every rank thread parked; fn4 refuses a change unless every rank places dynamically. The
             * slots already taken and the units already resident stay where they are. */
            if (sw[fn4::kPlaceSwapLent] != fn4::kNoChange) {
                const int on = sw[fn4::kPlaceSwapLent] == 1 && swl_capable_ ? 1 : 0;
                swl_on_.store(on, std::memory_order_relaxed);
                for (auto& r : ranks_) r->mover.set_swap_lent(on == 1);
                fn4::note_sched(fn4::kPlaceSwapLent, on);
            }
            if (sw[fn4::kHeatMinGainX100] != fn4::kNoChange) {
                if (swl_capable_) {
                    const int v = std::min(std::max(sw[fn4::kHeatMinGainX100], 0), kHeatMinGainX100Max);
                    for (auto& r : ranks_)
                        if (r->heat.enabled()) r->heat.set_min_gain(heat_x100(v));
                }
                fn4::note_sched(fn4::kHeatMinGainX100, (int)ranks_[0]->heat.min_gain_x100());
            }
            if (sw[fn4::kHeatHystX100] != fn4::kNoChange) {
                if (swl_capable_) {
                    const int v = std::min(std::max(sw[fn4::kHeatHystX100], kHeatHystX100Min), kHeatHystX100Max);
                    for (auto& r : ranks_)
                        if (r->heat.enabled()) r->heat.set_hysteresis(heat_x100(v));
                }
                fn4::note_sched(fn4::kHeatHystX100, (int)ranks_[0]->heat.hysteresis_x100());
            }
            /* Lever SA (ds41-sahb): read by the next arena_step (fn4 refuses stage_short > 0 unless set up). */
            if (sw[fn4::kStageShort] != fn4::kNoChange) {
                stage_short_.store(sa_capable_ ? std::max(0, sw[fn4::kStageShort]) : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kStageShort, stage_short_.load(std::memory_order_relaxed));
            }
            if (sw[fn4::kStagePick] != fn4::kNoChange) {
                stage_pick_.store(std::max(0, sw[fn4::kStagePick]), std::memory_order_relaxed);
                fn4::note_sched(fn4::kStagePick, stage_pick_.load(std::memory_order_relaxed));
            }
            /* Lever SAL (ds41-pf2): stage_short only on a step with no decode rows; read by the next arena_step. */
            /* tp8 loop D23: the engine's own, read by the next drafter cycle's block_shape (fn4 refuses a length the
             * drafter did not declare) */
            if (sw[fn4::kDraftShortBlk] != fn4::kNoChange) {
                short_blk_.store(sw[fn4::kDraftShortBlk] > 0 ? sw[fn4::kDraftShortBlk] : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kDraftShortBlk, short_blk_.load(std::memory_order_relaxed));
            }
            if (sw[fn4::kStageLone] != fn4::kNoChange) {
                stage_lone_.store(sw[fn4::kStageLone] == 1 ? 1 : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kStageLone, stage_lone_.load(std::memory_order_relaxed));
            }
            /* tp8 loop P23s: the BG lanes' inbox room / join window (RADIANCE_PP_BG_ROOM / _JOIN_MS in process), read by the
             * next plan's lane_split_bg on this thread; only with a BG lane (else 0). The follower plans nothing: leader-only. */
            if (sw[fn4::kPpBgRoom] != fn4::kNoChange) {
                if (lanes_.bg_lane() >= 0) lanes_.set_bg_room(sw[fn4::kPpBgRoom]);
                fn4::note_sched(fn4::kPpBgRoom, (int)lanes_.bg_room());
            }
            if (sw[fn4::kPpBgJoinMs] != fn4::kNoChange) {
                if (lanes_.bg_lane() >= 0) lanes_.set_bg_join_ms(sw[fn4::kPpBgJoinMs]);
                fn4::note_sched(fn4::kPpBgJoinMs, lanes_.bg_lane() >= 0 ? (int)lanes_.bg_join_ms() : 0);
            }
            /* tp8 MERGE: the decode lanes' merge (core/sched/lanes.h), read by step_loop_lanes at its next round on this thread;
             * only with two decode lanes or more (else 0). The follower plans nothing: it notes the value and does nothing. */
            if (sw[fn4::kPpMerge] != fn4::kNoChange) {
                const bool can = n_lanes_ > 1 && n_lanes_ - lanes_.bg_n() >= 2;
                pp_merge_.store(can ? std::max(0, std::min(127, sw[fn4::kPpMerge])) : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kPpMerge, pp_merge_.load(std::memory_order_relaxed));
            }
            if (sw[fn4::kPpMergeMs] != fn4::kNoChange) {
                pp_merge_ms_.store(std::max(0, std::min(60000, sw[fn4::kPpMergeMs])), std::memory_order_relaxed);
                fn4::note_sched(fn4::kPpMergeMs, pp_merge_ms_.load(std::memory_order_relaxed));
            }
            /* Lever SP (ds41-int9): read by the next arena_step (fn4 refuses either > 0 unless set up). */
            if (sw[fn4::kStageFullMin] != fn4::kNoChange) {
                stage_full_min_.store(sp_capable_ ? std::max(0, sw[fn4::kStageFullMin]) : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kStageFullMin, stage_full_min_.load(std::memory_order_relaxed));
            }
            if (sw[fn4::kStageFullPick] != fn4::kNoChange) {
                stage_full_pick_.store(sp_capable_ ? std::max(0, sw[fn4::kStageFullPick]) : 0, std::memory_order_relaxed);
                fn4::note_sched(fn4::kStageFullPick, stage_full_pick_.load(std::memory_order_relaxed));
            }
            /* Lever HB: every named rank's heat engine, read by its next step() (every rank thread parked). */
            if (sw[fn4::kPlaceHb] != fn4::kNoChange) {
                const int R = hb_capable_ ? std::max(0, sw[fn4::kPlaceHb]) : 0;
                place_hb_.store(R, std::memory_order_relaxed);
                for (auto& r : ranks_)
                    if (r->heat.enabled())
                        r->heat.set_hb_reserve(r->index < 64 && ((hb_mask_ >> r->index) & 1) ? R : 0);
                fn4::note_sched(fn4::kPlaceHb, R);
            }
        }
    }
}

void Engine::psk_release(const RadBatch* b) {
    int32_t end = INT32_MAX;
    int64_t dec = 0;
    psk_last_valid_ = false;
    if (b && b->draft_pass == 0 && lsched().psk_plan(b->step, &psk_ahead_, &psk_rows_, &dec, &psk_flags_)) {
        /* tp8 S4: the follower of a two-node pipeline hands its plugin the same plan. */
        psk_last_valid_ = true;
        psk_last_dec_ = dec;
        const int l = fn4::psk_plan(b->step, dec, (int)psk_ahead_.size(), psk_ahead_.data(), psk_rows_.data(),
                                    psk_flags_.data());
        if (l >= 0) end = l;
        ++psk_planned_;
        if (l >= 0 && l < (int)meta_.n_layers) ++psk_cut_passes_;
        if (psk_planned_ == 1 || psk_planned_ % 256 == 0)
            RAD_INFO("lever PSK design 2: %lld planned passes, %lld of them ended before the last layer; step %d: %zu "
                     "prefill sequence(s) (the first's next target %d rows past its chunk), %lld decode rows -> the pass "
                     "ends at layer %d", (long long)psk_planned_, (long long)psk_cut_passes_, b->step, psk_ahead_.size(),
                     psk_ahead_.empty() ? 0 : psk_ahead_[0], (long long)dec, l);
    }
    for (auto& r : ranks_) r->stager.set_layer_end(end);
    /* lever PSK's live counters (/stats "psk"): rank 0's stager counts what its armed passes did not stage */
    if (psk_planned_ > 0)
        fn4::note_psk_engine(psk_planned_, psk_cut_passes_, ranks_.empty() ? 0 : ranks_[0]->stager.layers_skipped());
}

/* Lever DL: the drafter's lend over every rank, as DraftController::LendSample counts it -- resident
 * when every rank's drafter is home, lent when every rank's slab is lent, a transition otherwise --
 * and the transitions so far. Any thread: the movers' state is atomic. */
int Engine::draft_lend_state(uint64_t* changes) const {
    uint64_t ch = 0;
    bool home = true, lent = true;
    for (const auto& r : ranks_) {
        const int st = r->mover.draft_lend_state();
        ch += r->mover.draft_lend_changes();
        home = home && st == Mover::kDlResident;
        lent = lent && st == Mover::kDlLent;
    }
    if (changes) *changes = ch;
    return home ? DraftController::kLendResident : lent ? DraftController::kLendLent
                                                       : DraftController::kLendTransit;
}

int Engine::issue_ahead(const RadBatch** out) {
    *out = nullptr;
    if (!pipelining_) return RAD_OK;
    /* lever BGL stage 2b + RADIANCE_BGL_AHEAD=1: lane 0 issues ahead beside lane 1's step on the second Ctx, but not when the loop top
     * has lane-1 work -- a lane-1 step whose end event has completed (finished there, so its newcomer joins lane 0's next fresh plan;
     * a step issued ahead copies the plan before it and would leave the newcomer out) or a lent newcomer in lane 1's inbox with lane 1
     * idle (issued there). Lane 1 itself never issues ahead (its step returns to the loop top before this). */
    if (bgl_ahead_) {
        if (cur_sched_ != &sched_) return RAD_OK;
        if (bgf_.on) {
            const int q = rad_event_query(bgio_in_ ? step_end_ : bgio_.step_end);
            if (q != 0) return q < 0 ? q : RAD_OK;
        } else if (lanes_.inbox_n(1) > 0) {
            return RAD_OK;
        }
    }
    for (int i = 0; i < serial_rows_ && serial_done_ > 0; ++i)
        sched_.expect_draft(serial_row_[(size_t)i].seq, serial_done_);
    /* Qwen loop round 87 lever VCF (draft_vconf 1): the step built next values its verify rows by this step's round scores */
    if (serial_rows_ > 0 && serial_done_ > 0) RAD_TRY(sconf_gate());
    /* ds41-acc: a confidence gate waits for the query pass here, so the step built next verifies
     * each row's confident prefix (conf_gate); without one nothing waits. */
    if (block_rows_ > 0) RAD_TRY(conf_gate());
    for (int i = 0; i < block_rows_; ++i) {
        const int cut = (size_t)i < conf_cut_.size() ? conf_cut_[(size_t)i] : -1;
        sched_.expect_draft(block_row_[(size_t)i].seq, cut >= 0 ? std::min(block_steps_, cut) : block_steps_);
    }
    const RadBatch* nb = sched_.step_next();
    if (!nb) return RAD_OK;
    /* lever NCA (Scheduler::nca_ahead_locked): a newcomer's first lone piece -- host rows, no device row to advance; its fresh
     * states cleared and its prefix hit's recurrent half restored before its release, as the loop top does for a step it plans
     * (the loop top then skips the restore: nca_restored_) */
    const bool nca = sched_.next_is_newcomer();
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    kv_test_prepare(nca ? sched_.plan_next() : sched_.plan(), nb->step, ranks_);
#endif
    if (nca) {
        clear_fresh_states();
        RAD_TRY(restore_checkpoints(&sched_.plan_next()));
        nca_restored_ = true;
        ++nca_issued_;
    } else {
    /* Its rows' tokens, positions and slots, advanced on the card behind this step's acceptance
     * and drafts. */
    RAD_TRY(advance_all(ADV_TRUNK, 0, false));
    }
    RAD_TRY(prepare_release(nb));
    /* kv nvme S6: the step issued ahead is released below; its stage ranges are fetched into every
     * rank's rows first, as the trunk's (kvstream_stage_fetch). */
    if (const int fs = kvstream_stage_fetch(sched_, nb); fs < 0) return fs;
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(nb, std::memory_order_release);
    const int pf1_ci = pf1_mark_a(nb, nca ? &sched_.plan_next() : nullptr);   /* qfn-on-ds RADIANCE_PF_TIMELINE (the ranks are parked) */
    const uint64_t pf1_t = pf1_ci >= 0 ? rad_mono_ns() : 0;
    if (nca) nca_issue_.store(true, std::memory_order_release);   /* lever TIP reads plan_next() for this issue */
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    if (nca) nca_issue_.store(false, std::memory_order_release);
    pf1_mark_b(nb, pf1_ci, pf1_t);
    const int st = rank_fault(step_status_.load(std::memory_order_acquire));
    if (st < 0) {
        RAD_ERR("step %d, issued ahead, failed: %s -- the engine cannot continue", nb->step,
                rad_strerror(st));
        return st;
    }
    *out = nb;
    if (bgl_ahead_) {
        ++bgl_ahead_steps_;
        if (bgf_.on) { ++bgl_ahead_beside_; ++bgl_overlap_steps_; }
    }
    return RAD_OK;
}

void Engine::phase_mark(int p) {
    if (htl()) rad_dev_htl(RAD_HTL_ENG_PHASE, p, t_htl_step, 0);   /* qwen-mem profiling kit GO22: phase p ends here */
    const auto now = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(now - phase_t_).count();
    phase_us_[p] += us;
    phase_step_us_[p] += us;   /* qfn-on-ds Q92: this step's, for RADIANCE_LOG_STEP_HOST (zeroed by step_host_line) */
    phase_t_ = now;
}

/* qfn-on-ds Q92 (FINDINGS F78): RADIANCE_LOG_STEP_HOST's line for a step of at least step_host_ms_ -- where the step
 * thread's time went between this step's plan and the next: the engine's phases (plan = the scheduler's step() and what
 * precedes it; collect = the device wait), the scheduler's own split of plan (its lock wait, the admission walk, the
 * restores, every prefix-cache eviction by call site), and the tail after the draft (tier pump, the ticks, publish). */
void Engine::step_host_line(const RadBatch* b) {
    double tot = 0;
    for (int i = 0; i < PH_N; ++i) tot += phase_step_us_[i];
    if (tot / 1000.0 >= step_host_ms_) {
        const Scheduler::HostNote& h = lsched().host_note();
        static const char* const site[Scheduler::kEvSites] = { "prewait", "gate", "ensure", "overdue", "grow", "noa" };
        std::string ev;
        for (int k = 0; k < Scheduler::kEvSites; ++k)
            if (h.ev_n[k] > 0)
                ev += fmt(" %s %lld/%lld/%.2f", site[k], (long long)h.ev_n[k], (long long)h.ev_got[k], h.ev_ms[k]);
        RAD_INFO("step-host %d %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f ranks %.2f save %.2f collect %.2f "
                 "commit %.2f wac %.2f fetch %.2f draft+tail %.2f (tier %.2f ticks %.2f publish %.2f) | sched %.2f ms: lock %.2f walk %.2f asked %lld "
                 "restores %lld / %.2f ms; evict calls/entries/ms:%s | waiting %lld running %lld | agr refused %lld stops %lld "
                 "on %lld",
                 b ? b->step : -1, !b ? "-" : b->phase == RAD_PHASE_PREFILL ? "prefill" : b->phase == RAD_PHASE_DECODE ? "decode" : "MIXED",
                 tot / 1000.0, phase_step_us_[PH_PLAN] / 1000.0, phase_step_us_[PH_BEGIN] / 1000.0,
                 phase_step_us_[PH_BUILD] / 1000.0, phase_step_us_[PH_PRE] / 1000.0, phase_step_us_[PH_RANKS] / 1000.0,
                 phase_step_us_[PH_SAVE] / 1000.0, phase_step_us_[PH_COLLECT] / 1000.0, phase_step_us_[PH_COMMIT] / 1000.0,
                 phase_step_us_[PH_WAC] / 1000.0, phase_step_us_[PH_FETCH] / 1000.0,
                 phase_step_us_[PH_DRAFT] / 1000.0, tail_ms_[0], tail_ms_[1], tail_ms_[2],
                 h.step_ms, h.lock_ms, h.walk_ms, (long long)h.asked, (long long)h.restores, h.restore_ms,
                 ev.empty() ? " none" : ev.c_str(), (long long)h.waiting, (long long)h.running,
                 (long long)h.agr[0], (long long)h.agr[1], (long long)h.agr[2]);
    }
    for (int i = 0; i < PH_N; ++i) phase_step_us_[i] = 0;
    tail_ms_[0] = tail_ms_[1] = tail_ms_[2] = 0;
}

/* Every error exit from the step loop goes through here, which does three things:
 *
 *   - aborts the barrier, so the parked rank threads see `stopping_`;
 *   - fails every queued or running request and answers its connection; the scheduler then
 *     refuses new submissions;
 *   - sets `loop_status_`, which run_server watches to stop HTTP, so the process exits with the
 *     error instead of queueing requests nothing will drain (spec §17). */
/* A rank fault aborted the barrier (see Ctx::step_fail): the join returns early, so a step status
 * may not be stored yet. Name the fault from the rank that recorded it and fail the step. */
int Engine::rank_fault(int st) {
    if (st >= 0 && barrier_ && barrier_->aborted() && !stopping_.load(std::memory_order_acquire)) {
        for (auto& rk : ranks_) {
            const char* e = rk->cx().step_error();
            if (e && *e) { rank_fault_why_ = e; break; }
        }
        RAD_ERR("a rank faulted mid-pass and aborted the barrier; the step fails by name: %s",
                rank_fault_why_.empty() ? "the rank's message was not recorded" : rank_fault_why_.c_str());
        rank_fault_ = true;
        return RAD_E_STATE;
    }
    return st;
}

int Engine::fail_loop(int st) {
    /* kv nvme S5: the run can halt before the next 60-s tier report, so print the tier's counters
     * here -- they are the only record of where it stopped (the gate's first two halts read them
     * from a report that never came). */
    if (nvmetier_on()) RAD_ERR("%s", rad::nvmetier_report().c_str());
    /* tp8 S4: the other node of a pipeline goes down with this one (node_link.h). */
    if (pp_link_ && pp_link_->alive())
        pp_link_->fail(fmt("the %s stopped on an error: %s", pp_leader() ? "leader" : "follower",
                           rad_strerror(st < 0 ? st : RAD_E_STATE)));
    stopping_.store(true, std::memory_order_release);
    if (barrier_) barrier_->abort();
    sched_.shutdown("the engine stopped on an error and is not serving", st < 0 ? st : RAD_E_STATE);
    for (auto& ls : lane_sched_) ls->shutdown("the engine stopped on an error and is not serving", st < 0 ? st : RAD_E_STATE);
    loop_status_.store(st < 0 ? st : RAD_E_STATE, std::memory_order_release);
    /* A rank fault leaves its peers inside a device collective that may never complete: exit with a
     * code instead of hanging in a shutdown that syncs the wedged queues. The message is the rank's
     * own, already logged; this line makes the exit reason explicit. */
    if (rank_fault_)
        rad::fatal("a rank faulted mid-pass: %s -- exiting (a wedged peer kernel cannot be unwound)",
                   rank_fault_why_.empty() ? "no rank message" : rank_fault_why_.c_str());
    return st;
}

int Engine::step_loop() {
    /* tp8 S5: a two-node pipeline's leader with lanes runs their loop (engine_lanes.cpp) */
    if (pp_leader() && n_lanes_ > 1) return step_loop_lanes();
    /* The batch is built on rank 0's stream into rank 0's memory, so this thread binds rank 0's
     * device; the backend's current device is thread-local and starts at device 0. */
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("step loop: could not bind rank 0's device");
    StepOut so;
    int idle = 0;
    std::vector<uint64_t> cancel;
    /* Not in KL mode: its scored rows are copied out of the logits buffer after collection, and a
     * pass issued ahead would overwrite them.
     *
     * Nor under --debug-draft-oracle beside a draft head, which replaces each proposal the head
     * publishes (Scheduler::set_draft) and so needs the proposal on the host before the verify is
     * built: a step issued ahead verifies the head's tokens straight from the card (ADV_TRUNK),
     * before the host has committed and so before it knows where the harness's ids start. Under
     * the harness every step is built from the host's plan after the commit; the head's passes run
     * as they do otherwise, behind the step, positioned by the card's acceptance. A tree drafter
     * proposes a chain under the harness (Engine::declare asks for no trees). */
    const bool oracle_head = sched_.debug_oracle_on() && (serial_drafting() || block_drafting());
    pipelining_ = !cfg_.kld() && !cfg_.calib() && !embedding_ && !oracle_head &&
                  (serial_drafting() || block_drafting() || cfg_.n_spec <= 0);
    /* tp8 S4: the leader of a two-node pipeline builds every step on the host after the previous
     * one committed: a step issued ahead takes its rows from the leader's cards, which the follower
     * does not have (engine_node.cpp). */
    if (pp_on()) pipelining_ = false;
    /* qfn-on-ds lever BGL stage 1: lane 1's steps run between lane 0's, so nothing is issued ahead (a step issued ahead is
     * lane 0's, and lane 1's step would have to wait for its commit) */
    /* lever BGL stage 2b + RADIANCE_BGL_AHEAD=1 (Qwen loop round 25, QUEUE Q5b): lane 1's steps go out on each rank's second Ctx,
     * so lane 0's step issued ahead orders against nothing of lane 1's; issue_ahead declines where the loop top has lane-1 work. */
    {
        const char* ah = std::getenv("RADIANCE_BGL_AHEAD");
        bgl_ahead_ = bgl2b_ && ah && !std::strcmp(ah, "1");
    }
    if (bgl1m_ && !bgl_ahead_) pipelining_ = false;
    if (bgl_ahead_ && pipelining_)
        RAD_INFO("lever BGL stage 2b ahead (RADIANCE_BGL_AHEAD=1): lane 0 issues its decode steps ahead beside lane 1's steps on the "
                 "second Ctx; none while a finished lane-1 step or a lent newcomer waits at the loop top");
    /* lever NCA (fn4 sched_ahead_all bit 2): this loop can issue a newcomer's first lone piece ahead (issue_ahead) -- one lane, no
     * pipeline node, no block drafter (its context pass mirrors the trunk step on the host's plan), no tree */
    sched_.set_newcomer_ahead_capable(pipelining_ && !pp_on() && !bgl1m_ && !block_drafting() && !tree_ && lane_sched_.empty());
    if (oracle_head)
        RAD_WARN("--debug-draft-oracle beside the draft head '%s': no step is issued ahead of its "
                 "commit, so the harness's ids replace the head's proposals before each verify is "
                 "built (a verify-path test at the head's own shape, not a speed)", drafter_.name);
    early_ids_ = !cfg_.kld() && !embedding_;
    /* qfn-on-ds (Qwen loop round 18): RADIANCE_PF_TIMELINE=1, a lone prefill's chunks on rank 0's card (engine_lanes.cpp) */
    pf1_open();
    struct Pf1Close { Engine* e; ~Pf1Close() { e->pf1_close(); } } pf1_close_at_return{ this };
    /* A tree's acceptance moves K and V on the card behind the step issued ahead. The KL mode
     * drafts nothing and an embedding model declares no drafter, so no server reaches this today;
     * it keeps a tree from running unverified should another path turn pipelining off. */
    if (tree_ && !pipelining_) {
        RAD_ERR("speculation: drafter '%s' proposes trees, which are verified only on steps issued "
                "ahead, and this server issues none; ask the plugin for a chain", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    {   /* qfn-on-ds Q92: RADIANCE_LOG_STEP_HOST=<ms> turns the phase marks on and prints a step's split (step_host_line) */
        const char* e = std::getenv("RADIANCE_LOG_STEP_HOST");
        step_host_ms_ = e ? std::max(0.0, std::atof(e)) : -1;
        if (step_host_ms_ >= 0)
            RAD_INFO("RADIANCE_LOG_STEP_HOST=%g (qfn-on-ds Q92): a 'step-host' line for every step of at least %g ms -- the "
                     "engine's phases, the scheduler's lock / admission walk / restores / evictions by site, the step's tail",
                     step_host_ms_, step_host_ms_);
    }
    const bool t_on = (int)log_level() >= (int)Log::Debug || step_host_ms_ >= 0 || htl();   /* GO22: + RADIANCE_HOST_TL */
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    if (std::getenv("RADIANCE_TEST_KV_ROLLBACK_REPORT")) {
        sched_.set_kv_rollback_test_hook([this](uint64_t seq, int proposals, int accepted,
                                                int64_t valid, bool before) {
            if (!ranks_.empty()) kv_test_rollback(seq, proposals, accepted, valid, before,
                                                   *ranks_[0]);
        });
    }
#endif
    /* The next step's forward pass when already issued behind the previous step, before its
     * readback (Scheduler::step_next). */
    const RadBatch* ahead = nullptr;
    /* A step that runs for 20 s reports where the step loop waits: its syscall and its stack.
     * Every iteration, idle or not, marks progress, so only a stuck step is reported. */
    rad::StallWatch step_watch("step", 20000);
    while (!stopping_.load(std::memory_order_acquire)) {
        step_watch.progress();
        if (pp_link_ && !pp_link_->alive()) {
            RAD_ERR("two-node pipeline: the link to the follower is down (%s): failing every request",
                    pp_link_->why().c_str());
            return fail_loop(RAD_E_IO);
        }
        lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
        phase_t_ = std::chrono::steady_clock::now();
        /* Encode media for waiting requests while nothing is in flight. The scheduler issues no
         * step ahead while a request waits, and a request with unencoded media waits. */
        if (!ahead && sched_.encodes_pending()) {
            if (const int es = run_encodes(); es < 0) return fail_loop(es);
        }
        const bool issued = ahead != nullptr;
        const RadBatch* b = ahead;
        ahead = nullptr;
        /* qfn-on-ds lever BGL: lane 1 (the BG lane) steps when lane 0 lent it a newcomer; else lane 0, which may lend the next
         * one to lane 1 (the planners: lane 1 plans before lane 0 plans again) */
        /* lever BGL stage 2b: a lane-1 step in flight whose end event (stashed while lane 0 is selected) has completed is finished
         * now -- every rank's first Ctx first waits for its second Ctx's end (bg_done_), so lane 0's next step reads the newcomer
         * behind it */
        if (bgl2b_ && bgf_.on && !issued) {
            const int q = rad_event_query(bgio_in_ ? step_end_ : bgio_.step_end);
            if (q < 0) return fail_loop(q);
            if (q == 1) {
                lane_select(1);
                for (size_t r = 0; r < ranks_.size(); ++r)
                    if (const int ws = rad_event_wait(ranks_[r]->ctx.stream(), bg_done_[r]); ws < 0) return fail_loop(ws);
                StepOut so1 = std::move(bgf_.so);
                bgf_.so = StepOut{};
                bgf_.on = false;
                bgl_flight_ms_ += (double)(rad_mono_ns() - bgf_.t0) / 1e6;
                if (const int fs = finish_step(bgf_.b, so1, lsched().plan(), bgf_.pf1_tok, t_on); fs < 0) return fail_loop(fs);
                continue;
            }
        }
        if (bgl1m_ && !issued) {
            const int lane = (!bgf_.on && lanes_.inbox_n(1) > 0) ? 1 : 0;
            lanes_.set_planners({ 1 - lane });
            if (lane == 1 && bgl2b_) {
                /* stage 2b: the second Ctx waits on the card for everything the first issued so far (a block the commit just freed
                 * may still be written behind a lane-0 step on a follower rank) -- no host wait */
                for (size_t r = 0; r < ranks_.size(); ++r) {
                    if (const int es = rad_event_record(bg_gate_[r], ranks_[r]->ctx.stream()); es < 0) return fail_loop(es);
                    if (const int ws = rad_event_wait(ranks_[r]->bg_ctx.stream(), bg_gate_[r]); ws < 0) return fail_loop(ws);
                }
            } else if (lane == 1 && ranks_[0]->bg_ready) {
                /* stage 2a (serial): every rank's first Ctx drained before a lane-1 step starts on its second */
                for (auto& rk : ranks_) (void)rk->ctx.sync_all();
            }
            if (lane == 0 && bgf_.on) ++bgl_overlap_steps_;
            lane_select(lane);
        }
        if (issued) lsched().promote_next();
        else        b = lsched().step();
        if (b && bgl1m_ && cur_sched_ != &sched_) ++bgl_steps_;
        if (!b && bgl1m_ && cur_sched_ != &sched_) {
            /* the BG lane planned nothing from its inbox (its newcomer was cancelled): back to lane 0 */
            lanes_.set_planners({ 1 });
            lane_select(0);
            b = sched_.step();
        }
        if (!b) {
            /* Idle: back off in small steps instead of spinning; the first wait is short so a new
             * request into an empty engine is not delayed. */
            step_batch_.store(nullptr, std::memory_order_release);
            drain_completed();
            sched_.publish(/*idle=*/true);
            if (bgl1m_) sched_of(1).publish(/*idle=*/true);   /* lever BGL: the lanes' sum is what /metrics reads */
            /* Work is waiting only on the encoder: loop immediately. */
            if (sched_.encodes_pending()) { idle = 0; continue; }
            /* Release deferred by the last step. A request cancelled while a drafter pass was being
             * built keeps its blocks until the passes naming them run (Scheduler::cancel), and
             * commit() normally releases them; an idle engine makes no commit, and those blocks
             * may be what blocks the next admission. Drain the streams first so no in-flight pass
             * still reads them. */
            if (sched_.has_deferred()) {
                for (auto& rk : ranks_) (void)rad_stream_sync(rk->cx().stream());
                sched_.release_deferred();
            }
            tier_tick();
            expire_tick(rad_mono_ns());
            loan_tick(/*idle=*/true);
            if (idle < 200) ++idle;
            std::this_thread::sleep_for(std::chrono::microseconds(idle * 5));
            continue;
        }
        idle = 0;
        if (htl()) {   /* qwen-mem profiling kit GO22: the planned step */
            t_htl_step = b->step;
            rad_dev_htl(RAD_HTL_ENG_STEP, (int)b->phase, b->step, (long long)b->n_tok | ((long long)b->n_seq << 32));
        }
        if (t_on) phase_mark(PH_PLAN);

        clear_fresh_states();

        /* Entries that want logits rows, in BatchBuilder's out_ids order: those with
         * produces_token, 1 + n_spec rows each. Row and sequence indices differ (a mid-prompt
         * chunk produces no row). */
        const StepPlan& plan = lsched().plan();
        /* qfn-on-ds RADIANCE_PF_TIMELINE: this step is a lone prefill chunk with its prompt's first token (the plan is b's here) */
        const bool pf1_tok = pf_tl_ && b->phase == RAD_PHASE_PREFILL && plan.e.size() == 1 && plan.e[0].is_prefill &&
                             plan.e[0].produces_token;
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
        kv_test_prepare(plan, b->step, ranks_);
#endif
        /* One entry per request; Sampler::build_step expands each into 1 + n_draft rows itself
         * (giving each position its RNG coordinate), so one push per row would stage (1+n)^2 rows.
         * `first_row` indexes sampled tokens, so it counts rows. */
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
        if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return fail_loop(ss);

        /* The sampler's host work, run while the ranks enqueue (see build_mu_ in engine.h). It
         * touches only request state and host grammar automata; Sampler::run issues the uploads
         * after the gate opens.
         *
         * Cancellations are collected, not applied: the rank threads read scheduler state through
         * batch_for() meanwhile. They are applied after the join, before collect_step. */
        auto stage_sampler = [&]() -> int {
        if (!so.reqs.empty() && !embedding_) {
            /* Per-request sampler state is built on first sight: the grammar (compiled at
             * admission) is positioned and DRY sequence breakers are resolved against the
             * vocabulary. Without this, `grammar` and `dry_sequence_breakers` would silently do
             * nothing. Every rank does it, since each masks its own vocabulary shard.
             *
             * A failure (e.g. a left-recursive grammar) cancels the request, not the engine. The
             * server compiles at admission, so this should be unreachable. */
            for (Request* rq : so.reqs) {
                if (!rq) continue;
                bool failed = false;
                for (auto& rk : ranks_) {
                    if (rk->smp().has_request(rq->id)) continue;
                    std::string err;
                    if (rk->smp().begin_request(rq->id, rq->sp, &err) < 0) {
                        RAD_ERR("sampler: request %llu could not be started: %s; cancelling it",
                                (unsigned long long)rq->id, err.c_str());
                        failed = true;
                        break;
                    }
                }
                if (failed) {
                    for (auto& rk : ranks_) rk->smp().end_request(rq->id);
                    cancel.push_back(rq->id);
                    continue;
                }
                rq->speculation_fixed = ranks_[0]->smp().speculation_fixed(rq->id);
            }
            if (t_on) phase_mark(PH_BEGIN);
            /* Lever SD: a prompt-lookup proposal (the hybrid's, or the lookup filling an empty one) was not drawn
             * from the head's Q, so no coupled state may be applied to it, even one whose round and token happen to
             * match: the verify keeps the agreement rule there. */
            if (mtp_couple_)
                for (const StepEntry& e : plan.e) {
                    if (!e.produces_token || !e.ngram || e.n_spec <= 0) continue;
                    ++couple_n_lookup_;
                    for (auto& rk : ranks_) {
                        const int cs = rk->smp().set_mtp_couple(e.seq, nullptr, 0);
                        if (cs < 0 && cs != RAD_E_NOTFOUND) return cs;
                    }
                }
            for (auto& rk : ranks_) {
                const int s = rk->smp().build_step(so.reqs, b->step);
                if (s < 0) { RAD_ERR("sampler build_step: %s", rad_strerror(s)); return s; }
                /* A request the sampler could not serve is cancelled; the step goes on. */
                for (uint64_t id : rk->smp().take_failed()) cancel.push_back(id);
            }
            if (t_on) phase_mark(PH_BUILD);
        }
        return RAD_OK;
        };

        /* No clear here: `cancel` is empty when the step's staging begins (applied and cleared at
         * the join below), and stage_scored_rows may already have filled it — a scored request
         * whose pinned rows could not be allocated rides the same deferred path. */
        int bst = RAD_OK;

        /* RADIANCE_LOG_STEPS: one line per step with its phase and each sequence's slot, query
         * length and context. Off by default (one line per decode step). */
        static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
        if (log_steps) {
            std::string s = fmt("step %d %s n_seq=%lld n_tok=%lld", b->step,
                                b->phase == RAD_PHASE_PREFILL ? "prefill" :
                                b->phase == RAD_PHASE_DECODE  ? "decode"  : "MIXED",
                                (long long)b->n_seq, (long long)b->n_tok);
            for (int i = 0; i < b->n_seq && i < 8; ++i)
                s += fmt("  [%d] slot=%d q=%d ctx=%d", i, plan.e[(size_t)i].slot,
                         plan.e[(size_t)i].n_tokens, plan.e[(size_t)i].ctx_len);
            RAD_INFO("%s", s.c_str());
        }

        /* Restore the recurrent half of a prefix hit before the step that reads it (restore_checkpoints) -- lever NCA: a
         * newcomer's piece issued ahead had it before its release (issue_ahead) */
        const bool nca_restored = issued && nca_restored_;
        nca_restored_ = false;
        if (!nca_restored)
            if (const int rs = restore_checkpoints(); rs < 0) return fail_loop(rs);

        /* Host time before the release, with the device idle; time between the two arrivals is
         * the ranks enqueueing. The split separates host-bound from device-bound steps. */
        if (t_on) phase_mark(PH_PRE);

        if (!issued) {
            /* Reset the gate while every rank is parked, so none sees a stale ready flag. */
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = false;
                build_status_ = RAD_OK;
            }
            if (const int ps = prepare_release(b); ps < 0) return fail_loop(ps);
            /* kv nvme S6: the pass's stage ranges into every rank's rows, one verdict for the group
             * (kvstream_stage_fetch). Fails here, with every rank still parked, or not at all. */
            if (const int fs = kvstream_stage_fetch(lsched(), b); fs < 0) return fail_loop(fs);
            /* tp8 S4: the follower runs this step's other layers from the same staging. */
            if (pp_link_) {
                if (!pp_trunk_pending_[0]) {
                    RAD_ERR("two-node pipeline: step %d was released without its build", b->step);
                    return fail_loop(RAD_E_STATE);
                }
                pp_trunk_pending_[0] = false;
                if (const int ss = pp_ship(b, true); ss < 0) return fail_loop(ss);
            }
            /* An embedding program has no sampler to issue behind its pass. */
            issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            /* tp8 S5: the stage busy stamps (RADIANCE_PP_STAMPS on a pipeline node; null otherwise) */
            const uint64_t pp_t0 = pp_stamps_ ? rad_mono_ns() : 0;
            const int pf1_ci = pf1_mark_a(b);   /* qfn-on-ds RADIANCE_PF_TIMELINE (the ranks are parked) */
            const uint64_t pf1_t = pf1_ci >= 0 ? rad_mono_ns() : 0;
            if (htl()) rad_dev_htl(RAD_HTL_ENG_REL_B, 0, b->step, 0);   /* qwen-mem profiling kit GO22 */
            barrier_->arrive_and_wait();      /* release the ranks */
            if (htl()) rad_dev_htl(RAD_HTL_ENG_REL_E, 0, b->step, 0);
            {
                /* Stage the sampler while the ranks enqueue and the device runs the pass. */
                bst = stage_sampler();
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    build_ready_  = true;
                    build_status_ = bst;
                }
                build_cv_.notify_all();
            }
            if (htl()) rad_dev_htl(RAD_HTL_ENG_JOIN_B, 0, b->step, 0);   /* qwen-mem profiling kit GO22 */
            barrier_->arrive_and_wait();      /* wait for them */
            if (htl()) rad_dev_htl(RAD_HTL_ENG_JOIN_E, 0, b->step, 0);
            pf1_mark_b(b, pf1_ci, pf1_t);
            if (pp_stamps_) {
                /* one lane: the pass is the head (to X1's publish) and the tail (from X2's arrival) */
                const uint64_t t1 = rad_mono_ns();
                const RadPpRing* x1 = pp_send_[RAD_PP_X1];
                const RadPpRing* x2 = pp_recv_[RAD_PP_X2];
                pp_stamp("head", 0, b->step, pp_t0, x1 && x1->ready_ns ? x1->ready_ns : t1);
                pp_stamp("tail", 0, b->step, x2 && x2->taken_ns > pp_t0 ? x2->taken_ns : pp_t0, t1);
            }
        } else {
            /* The forward pass was issued ahead and the previous step has now committed, so the
             * sampler is staged from the correct state and its chain queued behind the running
             * pass. */
            bst = stage_sampler();
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = true;
                build_status_ = bst;
            }
            issue_what_.store(kIssueSampler, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            if (htl()) rad_dev_htl(RAD_HTL_ENG_REL_B, 1, b->step, 0);   /* qwen-mem profiling kit GO22 */
            barrier_->arrive_and_wait();
            if (htl()) rad_dev_htl(RAD_HTL_ENG_REL_E, 1, b->step, 0);
            if (htl()) rad_dev_htl(RAD_HTL_ENG_JOIN_B, 1, b->step, 0);
            barrier_->arrive_and_wait();
            if (htl()) rad_dev_htl(RAD_HTL_ENG_JOIN_E, 1, b->step, 0);
        }
        if (t_on) phase_mark(PH_RANKS);

        /* Deferred out of the staging, where the rank threads were reading the scheduler. */
        for (uint64_t id : cancel) sched_.cancel(id);
        cancel.clear();

        /* A staging failure is known only after the ranks were released; the gate passed it to
         * them, so they skipped the sampler and reached the join. */
        if (bst < 0) return fail_loop(bst);

        int st = rank_fault(step_status_.load(std::memory_order_acquire));
        if (st < 0) {
            /* A device fault is not recoverable in-process (spec §17). */
            RAD_ERR("step %d failed: %s -- the engine cannot continue", b->step, rad_strerror(st));
            return fail_loop(st);
        }

        /* Snapshot after the step that produced the state (save_checkpoints). Where a block
         * drafter's window rides in the snapshot, its context pass must store the step's rows
         * first, so the card's driver saves right behind that pass instead. */
        if (!(block_drafting() && drafter_snap_)) {
            const int ss = save_checkpoints();
            if (ss < 0) return fail_loop(ss);
        }

        if (t_on) phase_mark(PH_SAVE);
        /* Queue the drafter's passes behind the step before waiting: the card computes acceptance
         * itself and every pass reads it there (sched/advance.h), so one wait covers the whole
         * step. */
        if (htl()) rad_dev_htl(RAD_HTL_ENG_DRAFT_B, 0, b->step, 0);   /* qwen-mem profiling kit GO22 */
        st = block_drafting() ? issue_block_drafter(b->step, so)
                              : issue_serial_drafter(b->step, so);
        if (htl()) rad_dev_htl(RAD_HTL_ENG_DRAFT_E, 0, b->step, 0);
        if (st < 0) return fail_loop(st);
        /* Behind the step's last resolve and before its end event, so collect_step's wait covers it.
         * The gate is the take's own (finish_step's `so.n_rows > 0`): without a row this step has no
         * take, so its ctl copies are cleared only by the step that finally reads them. */
        st = stream_probe_issue(b, so.n_rows > 0);
        if (st < 0) return fail_loop(st);
        pf1_mark_c(b);   /* qfn-on-ds RADIANCE_PF_TIMELINE: the step's own sampler / snapshots / drafter passes end here */
        st = mark_step_end(b, so);
        if (st < 0) return fail_loop(st);
        /* Then the next step's forward pass, before this step is read back. Its rows continue from
         * the card's acceptance and verify the new drafts; its sampler waits for this step's
         * commit. The card runs straight on while the host waits, commits and stages. */
        /* lever BGL stage 2b: lane 1's step goes out whole on the second Ctx and is finished by its event at the loop's top
         * (finish_step), while lane 0 steps on */
        if (bgl2b_ && cur_sched_ != &sched_) {
            for (size_t r = 0; r < ranks_.size(); ++r) {
                st = rad_event_record(bg_done_[r], ranks_[r]->bg_ctx.stream());
                if (st < 0) return fail_loop(st);
            }
            bgf_.b = b;
            bgf_.so = std::move(so);
            so = StepOut{};
            bgf_.pf1_tok = pf1_tok;
            bgf_.on = true;
            bgf_.t0 = rad_mono_ns();
            lane_select(0);
            continue;
        }
        if (htl()) rad_dev_htl(RAD_HTL_ENG_AHEAD_B, 0, b->step, 0);   /* qwen-mem profiling kit GO22 */
        st = issue_ahead(&ahead);
        if (htl()) rad_dev_htl(RAD_HTL_ENG_AHEAD_E, ahead ? 1 : 0, b->step, ahead ? ahead->step : -1);
        if (st < 0) return fail_loop(st);
        if (htl()) rad_dev_htl(RAD_HTL_ENG_FIN_B, 0, b->step, 0);
        const int fs_htl = finish_step(b, so, plan, pf1_tok, t_on);
        if (htl()) rad_dev_htl(RAD_HTL_ENG_FIN_E, 0, b->step, 0);
        if (fs_htl < 0) return fail_loop(fs_htl);
    }
    if (fal_.on) fal_note(true);   /* RADIANCE_DRAFT_FORCE_AL: the realized AL by depth at the stop */
    {   /* lever NCA (fn4 sched_ahead_all bit 2): what it issued and declined, at the stop (once it was asked) */
        int64_t asked = 0;
        for (int i = 0; i <= 9; ++i) asked += sched_.newcomer_ahead_count(i);
        if (asked > 0)
            RAD_INFO("lever NCA at the stop: %lld newcomers' first pieces issued ahead (%lld released by the step loop); declined: "
                     "form %lld, turn %lld, no-token step %lld, prefill %lld, room %lld, queue %lld, admit %lld, evict %lld, build %lld",
                     (long long)sched_.newcomer_ahead_count(0), (long long)nca_issued_,
                     (long long)sched_.newcomer_ahead_count(1), (long long)sched_.newcomer_ahead_count(2),
                     (long long)sched_.newcomer_ahead_count(3), (long long)sched_.newcomer_ahead_count(4),
                     (long long)sched_.newcomer_ahead_count(5), (long long)sched_.newcomer_ahead_count(6),
                     (long long)sched_.newcomer_ahead_count(7), (long long)sched_.newcomer_ahead_count(8),
                     (long long)sched_.newcomer_ahead_count(9));
    }
    {   /* audit #9: the overflow latch's own counters, at the stop -- the first card run reads the
         * follower fix from this line, without a debugger. A HOLD is a step whose take was skipped
         * (a prefill chunk with no row): its ctl[3] stayed latched for the next step's take, so a
         * non-zero count here with 0 clears on those steps is the intended path, not a leak. */
        if (stream_overflow_rank_ > 0 || stream_overflow_sym_ > 0 || stream_ovf_clear_n_ > 0 ||
            stream_ovf_hold_n_ > 0)
            RAD_INFO("kv streaming: %lld follower overflow latch(es) failed a step; %lld step(s) had "
                     "rank 0 and a follower latched together (recoverable path); %lld ctl[3] clear(s) "
                     "enqueued, %lld held back for a take that has not read the latch yet",
                     (long long)stream_overflow_rank_, (long long)stream_overflow_sym_,
                     (long long)stream_ovf_clear_n_, (long long)stream_ovf_hold_n_);
    }
    if (bgl1m_) {   /* qfn-on-ds lever BGL: what the BG lane took (the test side reads this line at the stop) */
        const LaneSet::Counts c = lanes_.counts();
        RAD_INFO("lever BGL: %lld newcomer(s) lent whole to the BG lane (%lld rows), %lld BG step(s); kept home: a prefix restore "
                 "%lld, no room %lld, not a planner %lld", (long long)c.bg, (long long)c.bg_rows, (long long)bgl_steps_,
                 (long long)c.bg_skip[LaneSet::kBgRestore], (long long)c.bg_skip[LaneSet::kBgRoom],
                 (long long)c.bg_skip[LaneSet::kBgOrder]);
        if (bgl2b_)
            RAD_INFO("lever BGL stage 2b: %lld lane-0 step(s) issued while a lane-1 step was in flight; lane-1 steps %.1f ms issue to "
                     "finish on average", (long long)bgl_overlap_steps_, bgl_steps_ > 0 ? bgl_flight_ms_ / (double)bgl_steps_ : 0.0);
        if (bgl_ahead_)
            RAD_INFO("lever BGL stage 2b ahead (RADIANCE_BGL_AHEAD=1): %lld lane-0 step(s) issued ahead, %lld of them while a lane-1 step "
                     "was in flight", (long long)bgl_ahead_steps_, (long long)bgl_ahead_beside_);
    }
    return RAD_OK;
}

/* The step's second half: its readback, commit and drafter's finish (step_loop; lever BGL stage 2b: a lane-1 step finished by event).
 * Returns RAD_OK or the status step_loop fails on. */
int Engine::finish_step(const RadBatch* b, StepOut& so, const StepPlan& plan, bool pf1_tok, bool t_on) {
    int st = RAD_OK;
        const uint64_t pf1_f0 = pf_tl_ ? rad_mono_ns() : 0;
        st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
        if (t_on) phase_mark(PH_COLLECT);
        if (st < 0) return st;
        /* tp8 S4: a card's stage op that gave up leaves its ring's abort word set and its pass
         * computed from nothing; the step's tokens are not read. */
        if (pp_link_)
            for (int k = 0; k < RAD_PP_N_RINGS; ++k)
                for (RadPpRing* q : { pp_send_[k], pp_recv_[k] })
                    if (q && __atomic_load_n(&q->abort, __ATOMIC_ACQUIRE)) {
                        RAD_ERR("two-node pipeline: step %d: crossing X%d was aborted (%s): the step's "
                                "tokens are not used", b->step, k + 1, pp_link_->alive() ? "a stage op gave up"
                                                                                         : pp_link_->why().c_str());
                        return RAD_E_IO;
                    }
        /* The step's sampler chain, verify op included, has returned: one line at the first
         * coupled verify that actually completed. */
        couple_verify_evidence(b->step);
        if (cfg_.kld()) {
            st = score_rows(b, so);
            if (st < 0) return st;
        }

        /* Buffer probe after the trunk step; drafters dump after their own passes. */
        dump_buffers(ranks_[0]->cx(), b->step);

        /* --profile-ops also prints during the run. Counters are cumulative, so each dump covers
         * the run so far. Every 32 steps by default (RADIANCE_PROFILE_EVERY): per-op timing
         * synchronises around every launch (over a thousand per step on a large model), so a
         * profiled step is several times slower. */
        static const int prof_every = [] {
            const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
            const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
            return n > 0 ? n : 32;
        }();
        if (cfg_.profile_ops && b->step > 0 && (b->step % prof_every) == 0) {
            for (auto& rk : ranks_) rk->cx().dump_profile();
            /* RADIANCE_DEBUG_MISS_LOG: which step this table set stands behind. */
            if (missl_) missl_->profile_mark(b->step, false);
        }

        /* One line per step at -vv, the only log view of the loop itself. */
        RAD_TRACE("step %d: %lld tok / %lld seq, %lld logit row(s) -> tokens %s", b->step,
                  (long long)b->n_tok, (long long)b->n_seq, (long long)b->n_out,
                  so.token.empty() ? "(none)" : fmt("%d%s", so.token[0],
                                                    so.token.size() > 1 ? " ..." : "").c_str());
        /* And the input ids (first 32): wrong ids look like a wrong forward pass from the logits
         * alone. */
        if ((int)log_level() >= (int)Log::Trace && b->n_tok > 0 && b->token_ids) {
            std::string ids;
            const int64_t n = std::min<int64_t>(b->n_tok, 32);
            std::vector<int32_t> host((size_t)n);
            if (rad_memcpy_async(host.data(), b->token_ids, n * 4, ranks_[0]->cx().stream()) >= 0 &&
                rad_stream_sync(ranks_[0]->cx().stream()) >= 0) {
                for (int64_t i = 0; i < n; ++i) ids += fmt("%s%d", i ? " " : "", host[(size_t)i]);
                RAD_TRACE("step %d in: [%s%s]", b->step, ids.c_str(),
                          b->n_tok > n ? " ..." : "");
            }
        }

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
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
        kv_test_before_commit(plan, so, b->step, ranks_);
#endif
        /* kv nvme S5: the per-commit seam's "before" (core/kvstream/nvmetier.h). A sequence's
         * committed length before the commit is its committed end at the step's start; after the
         * commit it is the end the commit publishes (the accepted prefix, never a rejected draft's
         * positions), so the whole blocks in [before, after) are exactly the ones this step
         * completed. Captured whenever the tier is on: the completion is what marks a block's bytes
         * final, and only a final block may be copied into a row (the 07.12 gate A exactness
         * defect; the store write inside is still the WRITE_AT_COMPLETION switch). */
        const bool tier_on = nvmetier_on();
        if (tier_on) {
            stream_before_.resize(plan.e.size());
            for (size_t i = 0; i < plan.e.size(); ++i)
                stream_before_[i] = plan.e[i].req ? plan.e[i].req->n_computed : -1;
        }
        st = lsched().commit(res);
        if (t_on) phase_mark(PH_COMMIT);
        if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return st; }
        /* The step's completed blocks are marked final now (and, under WRITE_AT_COMPLETION, written
         * to the group's store and published before this returns). */
        if (tier_on) {
            /* THE COMPLETION WRITE'S ORDER (14.12., the VERIFY audit's wrong write): the gather
             * copies each block's bytes out of the host mirror, so the step that computed them must
             * have COMPLETED -- all of it, on every rank -- before the first byte is copied. The
             * wait is the step's own end event (engine.h, complete_order_wait); for a step with a
             * logits row it is the wait the loop performs a few lines below, moved ahead. */
            if (nvmetier_write_at_completion()) {
                st = complete_order_wait();
                if (st < 0) return st;
            }
            st = stream_complete_blocks(b, plan);
            if (st < 0) return st;
        }
        if (t_on) phase_mark(PH_WAC);   /* S4-TRACE: the completion's store writes, named */
        pf1_finish(b, pf1_f0, pf1_tok);   /* qfn-on-ds RADIANCE_PF_TIMELINE: a prompt's line at its first token */
        /* ds41-acc: the verifies against the confidence plane and the shadow tree's branches. */
        dconf_commit(plan, so, b->step);
        /* The step has drained, so its counters are readable. A chunk that produced no row did not
         * wait, so its copy is read on a later step; a finished prompt or request always produced
         * a row. */
        if (so.n_rows > 0) {
            st = stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0);
            if (st < 0) return st;
        }
        if (t_on) phase_mark(PH_FETCH);   /* S4-TRACE: the fetch driver's walk, named */

        /* With the ids read ahead of the drafter's passes, the commit streamed the tokens while
         * the card ran them. Wait for the passes now, before the slots below are read and before
         * anything reuses what the commit released. */
        if (so.early) {
            st = rad_event_sync(step_end_);
            if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step,
                                  rad_strerror(st)); return st; }
            so.early = false;
        }

        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. */
        st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
        if (st < 0) return st;
        /* The step ends here, after its draft rounds, so step timing includes them
         * (Scheduler::step_finished). */
        lsched().step_finished();
        const uint64_t th0 = step_host_ms_ >= 0 ? rad_mono_ns() : 0;   /* qfn-on-ds Q92: the tail's split */
        tier_tick();
        const uint64_t th1 = th0 ? rad_mono_ns() : 0;
        loan_tick(/*idle=*/false);
        const uint64_t now = rad_mono_ns();
        arena_tick(now);
        expire_tick(now);
        const uint64_t th2 = th0 ? rad_mono_ns() : 0;
        drain_completed();
        lsched().publish(/*idle=*/false);
        if (th0) {
            const uint64_t th3 = rad_mono_ns();
            tail_ms_[0] = (double)(th1 - th0) / 1e6;
            tail_ms_[1] = (double)(th2 - th1) / 1e6;
            tail_ms_[2] = (double)(th3 - th2) / 1e6;
        }
        /* lever BGL: back to lane 0 between steps (the HTTP side's reads go to the lane set; lane_select only names the lane the
         * step loop works on) */
        if (bgl1m_ && cur_sched_ != &sched_) {
            /* stage 2 (WIP, serial): the lane-1 step drained on every rank's second Ctx before lane 0 reads its newcomer */
            if (ranks_[0]->bg_ready && !bgl2b_)
                for (auto& rk : ranks_) (void)rk->bg_ctx.sync_all();
            lane_select(0);
        }

        /* One line every 128 steps; the phases sum to the step. `ranks` is the enqueue; device time
         * shows up in `collect`, the step's only host synchronisation. */
        if (t_on) {
            phase_mark(PH_DRAFT);
            if (step_host_ms_ >= 0) step_host_line(b);
            if (++phase_n_ == 128) {
                double tot = 0;
                for (int i = 0; i < PH_N; ++i) tot += phase_us_[i];
                RAD_DEBUG("step %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f "
                          "ranks %.2f save %.2f collect %.2f commit %.2f wac %.2f fetch %.2f draft %.2f (mean/128)",
                          b->phase == RAD_PHASE_DECODE ? "decode" : "other", tot / 128000.0,
                          phase_us_[PH_PLAN] / 128000.0,  phase_us_[PH_BEGIN] / 128000.0,
                          phase_us_[PH_BUILD] / 128000.0, phase_us_[PH_PRE] / 128000.0,
                          phase_us_[PH_RANKS] / 128000.0, phase_us_[PH_SAVE] / 128000.0,
                          phase_us_[PH_COLLECT] / 128000.0, phase_us_[PH_COMMIT] / 128000.0,
                          phase_us_[PH_WAC] / 128000.0, phase_us_[PH_FETCH] / 128000.0,
                          phase_us_[PH_DRAFT] / 128000.0);
                for (int i = 0; i < PH_N; ++i) phase_us_[i] = 0;
                phase_n_ = 0;
            }
        }
    return RAD_OK;
}

/* Issue the copy of the sampled ids into pinned memory behind the sampler, without waiting.
 * Issued by a drafter before its passes (a head sampling through the sampler's buffer overwrites
 * the ids), otherwise just before the wait.
 *
 * With `fence` (a drafter queueing its passes behind the step) the copy records tok_end_, so
 * collect_step waits for the ids alone (StepOut::early). Not at -vv, whose logits row is a
 * pageable copy read in collect_step. */
int Engine::collect_issue(StepOut& so, bool fence) {
    so.rb = nullptr;
    so.lg.clear();
    so.early = false;
    if (so.n_rows <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    void* src = r0.cx().buf_ptr(r0.tok_buf);
    if (!src) {
        RAD_ERR("the sampler's token buffer has no address -- it was declared but never planned");
        return RAD_E_STATE;
    }
    so.rb = readback_.reserve(so.n_rows);
    if (!so.rb) return RAD_E_NOMEM;
    /* qwen-amd decode-fusion lane fix TC-a (fn4 core_form bit 1): the ids' copy carries tok_end_'s record itself -- no barrier packet
     * with a system release behind it (GO-F2: +27 us before the history pass's advance at every decode load). The same order: the
     * copy's packet keeps its barrier bit. Only where the record would follow the copy directly (fence, early ids, no -vv row). */
    const int64_t nv0 = meta_.n_vocab;
    if (fence && early_ids_ && (fn4::core_form() & 1) && !((int)log_level() >= (int)Log::Trace && nv0 > 0)) {
        RAD_TRY(rad_memcpy_async_rec(so.rb, src, (int64_t)so.n_rows * 4, r0.cx().stream(), tok_end_));
        so.early = true;
        return RAD_OK;
    }
    RAD_TRY(rad_memcpy_async(so.rb, src, (int64_t)so.n_rows * 4, r0.cx().stream()));

    /* The first logits row at -vv, the only direct view of the forward pass's output (rad-kbench
     * checks single ops, not whole layers). */
    const int64_t nv = meta_.n_vocab;
    if ((int)log_level() >= (int)Log::Trace && nv > 0) {
        void* lp = r0.cx().buf_ptr(r0.program.logits_buf);
        if (lp) {
            so.lg.resize((size_t)nv);
            rad_memcpy_async(so.lg.data(), lp, nv * 4, r0.cx().stream());
        }
        return RAD_OK;
    }
    if (fence && early_ids_) {
        RAD_TRY(rad_event_record(tok_end_, r0.cx().stream()));
        so.early = true;
    }
    return RAD_OK;
}

/* ================================================================== KV streaming's counters
 *
 * Each streamed group's device control block holds the resolve's cumulative counters, the largest
 * union, misses and claims of one launch, and the overflow latch (libref/ref_kvstream.cpp, "The
 * control block"). They show at run time whether the ring's depth holds; a launch that overflowed
 * is failed, not served (docs/KV-STREAMING.md §3.4).
 *
 * The take waits in the READER: each group's 64-byte copy is enqueued on its rank's compute stream
 * behind that rank's last resolve and before the step's end event, and stream_probe_take syncs that
 * event before it reads a word (a free reorder on a step whose collect already waited it). Every
 * rank's counters are read -- rank 0's off its own stream, each follower's off its own (the take's
 * wac_end_[r] wait) -- because a latch on one rank does not show on another. The counters are
 * cumulative, so the metrics are charged the deltas. */
int Engine::stream_probe_issue(const RadBatch* b, bool take) {
    if (!b || b->n_kv_groups <= 0 || ranks_.empty()) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    /* THE SKIPPED-TAKE STEP (review fix 17.12.): the take runs only for a step that produced a row
     * (finish_step's `so.n_rows > 0`), so a prefill chunk that finishes no prompt never reads the
     * copies enqueued here. Clearing ctl[3] after such a step's copy would wipe its overflow latch
     * unread -- the chunk served on slot-0-rewritten KV with no counter moving. So the clear is
     * enqueued only when this step's own take will read the copy (latch_clear_after_copy); a step
     * without one leaves the word latched ON THE CARD, and the next step's copy carries it forward
     * to the first take that does run, which fails that step by name (rank 0's documented
     * fail_prefilling, a follower's fatal check). `take` is `so.n_rows > 0`, the very gate the
     * caller's finish_step takes the probe with, and `so.n_rows` is already set by the step's own
     * staging when this runs. */
    const bool clear = kvstream::latch_clear_after_copy(take);
    if (stream_ctl_n_ < n) {
        if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
        stream_ctl_p_ = static_cast<int32_t*>(
            rad_dev_alloc((int64_t)n * 16 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
        stream_ctl_n_ = stream_ctl_p_ ? n : 0;
        if (!stream_ctl_p_) {
            RAD_ERR("kv streaming: no pinned host memory for the resolve's counters");
            return RAD_E_NOMEM;
        }
        /* Zeroed, so a group whose first copy has not landed reads as no calls yet. */
        std::memset(stream_ctl_p_, 0, n * 16 * sizeof(int32_t));
    }
    RadStream st = ranks_[0]->cx().stream();
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;
        if (rad_memcpy_async(stream_ctl_p_ + i * 16, sv->ctl, 16 * 4, st) < 0) {
            RAD_ERR("kv streaming: the resolve's counters could not be copied to the host: %s",
                    rad_dev_last_error());
            return RAD_E_STATE;
        }
        /* audit #9: the resolve latches ctl[3] and nothing on the card clears it, so the host does --
         * after THIS step's copy (which must see this step's latch) and before the next step's
         * resolve, which issue_ahead or the loop-top release enqueue after this function returns, on
         * this same stream. REVIEW FIX: only on a step whose own take will read the copy (`clear`);
         * a skipped take leaves the word latched, the next copy carries it, and the first take that
         * runs reports it -- so a word of 1 is either this step's latch or an earlier rowless
         * step's still-unread one, and either way this step must fail by name (the take's arm). */
        if (clear) {
            if (rad_memset_async(sv->ctl + 3, 0, 4, st) < 0) {
                RAD_ERR("kv streaming: the resolve's overflow latch could not be cleared: %s",
                        rad_dev_last_error());
                return RAD_E_STATE;
            }
            ++stream_ovf_clear_n_;
        } else {
            ++stream_ovf_hold_n_;
        }
    }
    /* (a) The follower ranks' counters, copied on EACH RANK'S OWN STREAM behind its own resolve:
     * rank 0's stream cannot order a follower's resolve (audit #9), and each rank's copy and ctl[3]
     * clear are then FIFO with that rank's next resolve. Read in stream_probe_take after a wait on
     * that rank's own end event (wac_end_[r], mark_step_end). */
    const size_t nr_all = ranks_.size();
    if (nr_all > 1) {
        if (!stream_ctlr_p_ || stream_ctlr_n_ < n || stream_ctlr_r_ < nr_all) {
            if (stream_ctlr_p_) rad_dev_free(stream_ctlr_p_, RAD_MEM_HOST_PINNED);
            stream_ctlr_p_ = static_cast<int32_t*>(rad_dev_alloc(
                (int64_t)nr_all * (int64_t)n * 16 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
            stream_ctlr_n_ = stream_ctlr_p_ ? n : 0;
            stream_ctlr_r_ = stream_ctlr_p_ ? nr_all : 0;
            if (!stream_ctlr_p_) {
                RAD_ERR("kv streaming: no pinned host memory for the follower ranks' resolve counters");
                return RAD_E_NOMEM;
            }
        }
        /* No host memset here: with the ctl guard below and in the take, a word no copy wrote is
         * never read, and a memset could race a follower copy left in flight by a step whose take
         * was skipped (so.n_rows == 0). */
        for (size_t r = 1; r < nr_all; ++r) {
            const RadBatch* br = lsched().batch_for((int)r);
            if (!br || br->n_kv_groups <= 0) continue;
            if (rad_dev_set(ranks_[r]->device) < 0) {
                (void)rad_dev_set(ranks_[0]->device);
                RAD_ERR("kv streaming: rank %zu's device could not be bound for its resolve counters", r);
                return RAD_E_DEVICE;
            }
            RadStream sr_st = ranks_[r]->cx().stream();
            for (size_t i = 0; i < n && i < (size_t)br->n_kv_groups; ++i) {
                const RadKVStream* sr = br->kv[i].stream;
                if (!sr || !sr->ctl) continue;
                if (rad_memcpy_async(stream_ctlr_p_ + (r * n + i) * 16, sr->ctl, 16 * 4, sr_st) < 0) {
                    (void)rad_dev_set(ranks_[0]->device);
                    RAD_ERR("kv streaming: a follower rank's resolve counters could not be copied to "
                            "the host: %s", rad_dev_last_error());
                    return RAD_E_STATE;
                }
                /* Audit #9: same clear as rank 0's, on this rank's own stream, for this rank's ctl --
                 * and, as rank 0's, only when this step's take will read the copy (the follower's
                 * latch is checked there too). */
                if (clear) {
                    if (rad_memset_async(sr->ctl + 3, 0, 4, sr_st) < 0) {
                        (void)rad_dev_set(ranks_[0]->device);
                        RAD_ERR("kv streaming: a follower rank's overflow latch could not be cleared: %s",
                                rad_dev_last_error());
                        return RAD_E_STATE;
                    }
                    ++stream_ovf_clear_n_;
                } else {
                    ++stream_ovf_hold_n_;
                }
            }
        }
        (void)rad_dev_set(ranks_[0]->device);   /* as complete_order_mark and lanes_init do */
    }
    /* The NVMe KV tier's fetch driver (RADIANCE_KV_NVME, core/kvstream/nvmetier.h): each streamed
     * group's ring contents (slot_block) land beside the counters, on the same stream, and the commit
     * hands them to the group's tier -- the blocks this step's resolve placed become rows, so the
     * NEXT step reads them from there. Nothing here predicts a selection: the tier only moves bytes
     * of a selection that has already run, so a step's own reads never depend on it. */
    if (nvmetier_on()) {
        int64_t stride = 0;
        for (size_t i = 0; i < n; ++i) {
            const RadKVStream* sv = b->kv[i].stream;
            if (!sv || !sv->slot_block || sv->slots <= 0 || sv->host_layer_stride <= 0) continue;
            const int64_t w = sv->slots * (sv->host_bytes / sv->host_layer_stride);
            if (w > stride) stride = w;
        }
        if (stride > 0 && (stream_sel_stride_ < stride || stream_sel_n_ < n)) {
            if (stream_sel_p_) rad_dev_free(stream_sel_p_, RAD_MEM_HOST_PINNED);
            stream_sel_n_ = 0;
            stream_sel_stride_ = 0;
            stream_sel_p_ = static_cast<int32_t*>(
                rad_dev_alloc((int64_t)n * stride * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
            if (!stream_sel_p_) {
                RAD_ERR("kv streaming: no pinned host memory for the NVMe tier's fetch driver");
                return RAD_E_NOMEM;
            }
            std::memset(stream_sel_p_, 0, n * (size_t)stride * sizeof(int32_t));
            stream_sel_n_ = n;
            stream_sel_stride_ = stride;
        }
        if (stream_sel_stride_ > 0) {
            for (size_t i = 0; i < n && i < stream_sel_n_; ++i) {
                const RadKVStream* sv = b->kv[i].stream;
                if (!sv || !sv->slot_block || sv->slots <= 0 || sv->host_layer_stride <= 0) continue;
                const int64_t w = sv->slots * (sv->host_bytes / sv->host_layer_stride);
                if (rad_memcpy_async(stream_sel_p_ + i * stream_sel_stride_, sv->slot_block, w * 4, st) < 0) {
                    RAD_ERR("kv streaming: the ring's contents could not be copied to the host: %s",
                            rad_dev_last_error());
                    return RAD_E_STATE;
                }
            }
        }
    }
    return RAD_OK;
}

/* Read what stream_probe_issue() enqueued, charge the metrics and, at a prompt's or request's
 * end, log the group's line. A rank-0 overflow fails every request prefilling in the step just
 * committed (the clear rides with the copies at issue -- and only on a step whose take reads them,
 * so a rowless step's latch reaches this arm at the next step that does: a word carried from an
 * earlier chunk is this take's to fail), a follower rank's overflow fails the step by name, and a
 * follower's strict latch does too; the map stays consistent, because the resolve reverts a claim
 * it could not place. */
int Engine::stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end) {
    if (!b || !stream_ctl_p_ || b->n_kv_groups <= 0) return RAD_OK;
    /* Audit #4: every word read below was filled by copies stream_probe_issue enqueued on the step's
     * own streams, and step_end_ is recorded on rank 0's stream behind them (mark_step_end). Wait
     * HERE, in the reader, so no caller's order can bypass it: finish_step and lane_tail_finish. On
     * the non-early path collect_step has already waited this very event, so this returns at once;
     * on the early path it is the wait that used to run after the fetch driver had already read the
     * buffers. */
    RAD_TRY(rad_event_sync(step_end_));
    /* Audit #9: each follower's ctl words were copied on its own stream, so its end event covers
     * them (mark_step_end recorded it after the copies). */
    for (size_t r = 1; r < ranks_.size(); ++r)
        if (stream_probe_rank_has(lsched().batch_for((int)r)) && r < wac_end_.size() && wac_end_[r])
            RAD_TRY(rad_event_sync(wac_end_[r]));
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_prev_.size() < n) stream_prev_.assign(n, StreamRead{});
    bool       overflowed = false;
    std::string overflow_why;
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;   /* a group with a stream but no ctl was copied by nobody */
        const int32_t* c = stream_ctl_p_ + i * 16;
        /* The counters are three u64s from ctl[4], hence the 8-byte alignment. */
        const uint64_t* ctr = (const uint64_t*)(c + 4);
        StreamRead r;
        r.group       = (int32_t)b->kv[i].group;
        r.misses      = (int64_t)ctr[0];
        r.lookups     = (int64_t)ctr[1];
        r.resolves    = (int64_t)ctr[2];
        r.overflow    = kvstream::latch_overflow(c);
        r.row_miss    = kvstream::latch_strict(c);   /* S6: the strict resolve refused a block with no row */
        r.max_union   = c[10];
        r.max_misses  = c[11];
        r.max_claims  = c[12];
        r.slots       = sv->slots;
        r.block_bytes = sv->block_bytes;
        const StreamRead& p = stream_prev_[i];
        const int64_t dm = r.misses - p.misses;
        ranks_[0]->kv.note_stream_traffic(dm, dm * r.block_bytes);
        if (request_end || prefill_done) stream_report(request_end ? "request end" : "prefill complete", r, p);
        if (r.overflow && !overflowed) {
            /* The clear after each copy (stream_probe_issue) runs only on a step whose take reads
             * it, so a word of 1 is either this step's latch or one an earlier rowless step left
             * unread: either way this take is the first reader and the step fails here by name (rank
             * 0's fail_prefilling below, a follower's fatal check above). No edge is detected: an
             * edge (&& !p.overflow) would miss the carried word, and it read stream_prev_ after the
             * copy had already been cleared for it. */
            overflowed = true;
            const KVGroupPlan* gp = ranks_[0]->kv.plan(r.group);
            const int64_t bs = gp && gp->block_size > 0 ? gp->block_size : 1;
            /* The largest union since bring-up, which for the failing request is the launch that
             * overflowed. */
            overflow_why = fmt(
                "kv streaming overflow: group '%s' ring holds %lld blocks (%lld tokens) and one "
                "resolve launch selected %lld distinct blocks, %lld of them not resident, so the "
                "request is failed; raise --kv-resident above %lld tokens",
                gp ? gp->name.c_str() : "?", (long long)r.slots, (long long)(r.slots * bs),
                (long long)r.max_union, (long long)r.max_misses,
                (long long)(r.max_union * bs));
            RAD_ERR("%s", overflow_why.c_str());
        }
        stream_prev_[i] = r;
        /* The tier's fetch driver, S2's read path and S3's hot step (RADIANCE_KV_NVME, and
         * RADIANCE_KV_NVME_HOT for the policy: core/kvstream/nvmetier.h). The blocks the ring holds
         * get a row now. A payload the store refuses marks its block bad and logs it by name; the
         * block never gets a row, so no step can read it from one.
         *
         * THE GUARD (why this cannot corrupt a step that is already in flight, which the engine allows:
         * this commit runs while the card may have issued the next step): the driver only ever fills a
         * FREE row, and a row is reused only on the caller's statement that nothing reads its block.
         * With the policy off nothing on this side calls evict(), so no row a launch can name is ever
         * rewritten. With it on, this call IS the statement -- it runs at the quiesce point the tier's
         * policy requires (all launches that could name a row of an earlier step have completed: the
         * copies read here were enqueued behind the step's last resolve) -- and the tier re-hands a
         * lowered row no earlier than its next call, so a plane with no room answers "no row" (the
         * block is read from the mirror) instead of rewriting a row a launch may name. */
        if (nvmetier_on() && sv->slot_block && stream_sel_stride_ > 0 && (int64_t)i < (int64_t)stream_sel_n_) {
            const int64_t w = sv->host_layer_stride > 0
                                  ? sv->slots * (sv->host_bytes / sv->host_layer_stride) : 0;
            if (w > 0 && w <= stream_sel_stride_) {
                int64_t f = 0, miss = 0;
                /* S4: the policy's sink and local ids come from the scheduler's own block tables
                 * (KVManager::block_table / seq_tokens / first_block_pos), the smallest source there
                 * is -- the commit already has the build's sequence list and the group handle, so no
                 * scheduler change and no new lock. The sink is each sequence's block at position 0,
                 * the local ids its last cfg.local COMPLETE blocks; a partial tail is never pinned
                 * (a pinned row is a clean copy). The tier dedupes them against the selection. */
                NVMeTierFeed feed;
                const NVMeTierHotCfg hc = nvmetier_hot_cfg();
                if (hc.on && (hc.sink > 0 || hc.local > 0)) {
                    const std::vector<uint64_t>* seqs = lsched().step_seqs(b);
                    const int32_t g = (int32_t)b->kv[i].group;
                    const KVGroupPlan* gp = ranks_[0]->kv.plan(g);
                    const int64_t bs = gp ? gp->block_size : 0;
                    if (seqs && bs > 0) {
                        for (uint64_t q : *seqs)
                            nvmetier_feed_seq(ranks_[0]->kv.block_table(q, g), bs,
                                              ranks_[0]->kv.seq_tokens(q),
                                              ranks_[0]->kv.first_block_pos(q, g),
                                              hc.sink, hc.local, &feed);
                    }
                }
                /* A refused payload (or, with NOMIRROR, an absent block) is logged by name inside
                 * nvmetier_fetch, and the block is left with no row, so no launch can read it from
                 * one. With the mirror the kernel's own fallback still holds the same bytes, which
                 * is why S2/S3 continue; with NOMIRROR there is no fallback, so the step fails. */
                std::vector<int32_t> filled;
                /* S4-LRUO4: THE SELECTION TABLE'S CALL -- the tier's incremental table walk. */
                const int frc = nvmetier_fetch_table(sv, stream_sel_p_ + i * stream_sel_stride_, w, &f, &miss,
                                                     hc.on ? &feed : nullptr, &filled);
                stream_tier_fetched_ += f;
                stream_tier_missing_ += miss;
                if (frc != RAD_OK && nvmetier_nomirror()) return frc;
                /* S3: every rank's tier is a cache of the SAME selection, so the blocks rank 0's
                 * fetch just moved are the list the group's other ranks want (their planes are their
                 * own allocations; a rank's misses past the list ring that rank's own doorbell).
                 * Without this the non-owner ranks' planes would hold only their write sets and their
                 * resolves would fetch every selected block through the bell. */
                if (!filled.empty() && nvmetier_nomirror()) {
                    for (size_t r = 1; r < ranks_.size(); ++r) {
                        const RadBatch* br = lsched().batch_for((int)r);
                        const RadKVStream* s_r =
                            br && (size_t)i < (size_t)br->n_kv_groups ? br->kv[i].stream : nullptr;
                        if (!s_r) continue;
                        const int prc = nvmetier_fetch_ids(s_r, filled.data(), (int64_t)filled.size());
                        if (prc != RAD_OK) return prc;
                    }
                }
            }
        }
    }
    /* The tier's report prints whenever the tier is ON, whatever this step's driver fetched: with the
     * mirror a step can fetch nothing and still need the line -- the store's own counters (`nvme kv
     * tier store: N write(s), N read(s) absent, N CRC refused, ...`) are the READ PATH's evidence in
     * that form, and a `from store 0` start is exactly the case they diagnose (14.12.: the mirror
     * form's line was behind the row cache's and the cell could not tell absent from CRC refused).
     * Under NOMIRROR the doorbell's counters (fetched / refused / retried) move independently of the
     * driver for the same reason. A PRINT ONLY. */
    if ((stream_tier_fetched_ > 0 || nvmetier_on()) && (request_end || prefill_done)) {
        /* A REPORT, not a step log: at a served rate this fired twice a request and drowned the
         * engine log (the 07.12 AgentX: ~2 lines a request). Once a minute, or every request under
         * RADIANCE_KV_NVME_VERBOSE=1; the counters are cumulative, so a quiet run still reports
         * them at that cadence. The fetch counts accumulate until the line is printed ("since the
         * last report" stays true). */
        static const bool tier_verbose = [] {
            const char* e = std::getenv("RADIANCE_KV_NVME_VERBOSE");
            return e && *e && std::atoi(e) > 0;
        }();
        static auto tier_report_t = std::chrono::steady_clock::time_point{};
        const auto tier_now = std::chrono::steady_clock::now();
        if (tier_verbose || tier_now - tier_report_t >= std::chrono::seconds(60)) {
            tier_report_t = tier_now;
            const std::string rep = rad::nvmetier_report();
            /* No group opened (the switch is on, nothing streams): nothing to report yet. */
            if (stream_tier_fetched_ > 0 || !rep.empty()) {
                RAD_INFO("nvme kv tier: %lld block(s) fetched into host rows since the last report (%lld hot "
                         "block(s) had no row); %s",
                         (long long)stream_tier_fetched_, (long long)stream_tier_missing_,
                         rep.c_str());
                stream_tier_fetched_ = 0;
                stream_tier_missing_ = 0;
            }
        }
    }
    /* S6 STRICT: a selected block the tier could hold neither in a row nor from the store. The
     * kernel copied nothing for it (ctl[13]); the step's tokens were computed from a selection it
     * could not read, so the step must FAIL by name -- never be served. The latch stays set on the
     * card, so a run that reaches this stops at the first occurrence. The only expected causes are a
     * block with no row at all (an adopted prefix block, which the store does not back yet) and a
     * row the policy took before the fetch refilled it; both are excluded by the NOMIRROR start's
     * preconditions and by RADIANCE_KV_NVME_ROWS >= ring + --max-num-seqs. */
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;
        const int32_t* c = stream_ctl_p_ + i * 16;
        if (kvstream::latch_strict(c)) {
            const KVGroupPlan* gp = ranks_[0]->kv.plan((int32_t)b->kv[i].group);
            /* The block the kernel named: the doorbell's header under NOMIRROR (the kernel writes it
             * there, not into ctl[14] -- that word is kvs_flat's claim counter), the ctl word for a
             * launch with no bell. */
            int32_t refused = c[14];
            if (rad_kv_nvme_refused_block) {
                const int32_t b2 = rad_kv_nvme_refused_block((const void*)sv);
                if (b2 >= 0) refused = b2;
            }
            /* BLKDBG: the refused block's history with the actor of every transition. */
            if (rad_kv_nvme_dump_block) rad_kv_nvme_dump_block((const void*)sv, (long long)refused);
            const int ver0 = rad_kv_nvme_block_verdict
                                  ? rad_kv_nvme_block_verdict((const void*)sv, refused) : -1;
            /* The tier's four classes, named (g5's hand-off, core/kvstream/nvmetier.h
             * block_verdict_text): classes 0/1/2 keep this site's text -- class 2 carries the
             * adoption note -- and a stale (3) or driver-refused (4) read names its own cause. */
            const char* why0 = kvstream::block_verdict_text(ver0, /*adoption_hint=*/true);
            RAD_ERR("nvme kv tier: rank 0's strict resolve refused block %d with no row (group '%s', step "
                    "%d): %s, so the step is served from neither and fails by name. Check "
                    "RADIANCE_KV_NVME_ROWS >= the ring's slots + --max-num-seqs, and that the prefix "
                    "cache's adoption is off", refused, gp ? gp->name.c_str() : "?", b->step, why0);
            return RAD_E_STATE;
        }
    }
    /* (a) EVERY RANK'S LATCH FAILS THE STEP. The strict resolve runs on every rank with its own ctl;
     * the check above sees rank 0's alone. A follower that refused a block served its rows on that
     * rank from neither a row nor the store -- its tokens are wrong -- so the step must fail by name
     * here, naming the rank and the block, before anything it computed is published. The latch stays
     * set on the card, as rank 0's does, so a run that reaches this stops at the first occurrence. */
    if (ranks_.size() > 1 && stream_ctlr_p_) {
        const size_t nr = ranks_.size();
        for (size_t r = 1; r < nr; ++r) {
            const RadBatch* br = lsched().batch_for((int)r);
            if (!br || br->n_kv_groups <= 0) continue;
            for (size_t i = 0; i < n && i < (size_t)br->n_kv_groups; ++i) {
                const RadKVStream* sr = br->kv[i].stream;
                /* The same guard as the copy: a group this rank never copied kept last step's word. */
                if (!sr || !sr->ctl) continue;
                const int32_t* cx = stream_ctlr_p_ + (r * n + i) * 16;
                if (!kvstream::latch_strict(cx)) continue;
                const KVGroupPlan* gp = ranks_[0]->kv.plan((int32_t)br->kv[i].group);
                int32_t refused = cx[14];
                if (rad_kv_nvme_refused_block && sr) {
                    const int32_t b2 = rad_kv_nvme_refused_block((const void*)sr);
                    if (b2 >= 0) refused = b2;
                }
                if (rad_kv_nvme_bell_dump && sr) rad_kv_nvme_bell_dump((const void*)sr);
                if (rad_kv_nvme_dump_block && sr)
                    rad_kv_nvme_dump_block((const void*)sr, (long long)refused);
                const int verf = (rad_kv_nvme_block_verdict && sr)
                                     ? rad_kv_nvme_block_verdict((const void*)sr, refused) : -1;
                /* The same four classes as rank 0's site (core/kvstream/nvmetier.h). */
                const char* whyf = kvstream::block_verdict_text(verf);
                RAD_ERR("nvme kv tier: rank %zu's strict resolve refused block %d with no row (group "
                        "'%s', step %d): %s, so the step is served from neither on that rank and fails "
                        "by name (every rank's ctl is checked at the step's end)",
                        r, refused, gp ? gp->name.c_str() : "?", b->step, whyf);
                return RAD_E_STATE;
            }
        }
    }
    /* audit #9: the resolve's overflow latch on a follower rank. A rank that could not place a claim
     * rewrote that entry as slot 0 (libr4d/r4d_kv_resolve.hip:1130/1239/1282), so every row that rank
     * served for the group is another block's KV and its tokens are wrong. Rank 0's case keeps its
     * documented recovery (fail_prefilling below); a follower's latch that rank 0 did not also hold
     * had NO path at all before this check. Placed after both strict loops, so a follower holding
     * both latches is failed by the stricter one. */
    if (ranks_.size() > 1 && stream_ctlr_p_) {
        bool sym = false;
        for (size_t r = 1; r < ranks_.size(); ++r) {
            const RadBatch* br = lsched().batch_for((int)r);
            if (!stream_probe_rank_has(br)) continue;
            for (size_t i = 0; i < n && i < (size_t)br->n_kv_groups; ++i) {
                const RadKVStream* sr = br->kv[i].stream;
                if (!sr || !sr->ctl) continue;
                const int32_t* cx = stream_ctlr_p_ + (r * n + i) * 16;
                if (!kvstream::latch_overflow(cx)) continue;
                const bool r0 = b->kv[i].stream && b->kv[i].stream->ctl &&
                                kvstream::latch_overflow(stream_ctl_p_ + i * 16);
                if (!kvstream::follower_overflow_is_fatal(r0)) { sym = true; continue; }
                ++stream_overflow_rank_;
                const KVGroupPlan* gp = ranks_[0]->kv.plan((int32_t)br->kv[i].group);
                RAD_ERR("nvme kv tier: rank %zu's resolve could not place a claim and latched its "
                        "overflow word (ctl[3], group '%s', step %d): its entries for the unplaced "
                        "blocks were rewritten as slot 0, so that rank's rows of this step are "
                        "another block's KV. The commit has already published this step's tokens "
                        "(the latch is read after it), so this STOPS THE RUN and the next step is "
                        "not served; rank 0 did not latch, so no other path fails this step",
                        r, gp ? gp->name.c_str() : "?", b->step);
                return RAD_E_STATE;
            }
        }
        if (sym) ++stream_overflow_sym_;
    }
    if (overflowed) {
        /* No clear here any more: the clear rides with each step's copy at issue (audit #9), and one
         * enqueued now (issue_ahead already enqueued the next step's resolve) would wipe the latch
         * that step set rather than this one's. */
        (void)lsched().fail_prefilling(overflow_why.c_str());
    }
    return RAD_OK;
}

/* kv nvme S5: report the blocks a step COMPLETED to their streamed group's tier
 * (design/NVME-KV-DESIGN-1206.md §2 "Ownership", §4 S4's gap). The engine's only host-side completion
 * point is the commit: a block's last token's KV is in the mirror once the step that wrote it has
 * drained (the commit already waited for that event), and the committed length the commit publishes
 * says which whole blocks became complete. `stream_before_` holds each entry's committed length from
 * just before the commit, so the range [before, after) is exact: it excludes a rejected draft's
 * positions (after is the accepted end, not the step's staged reach) and covers a prefill chunk's
 * many blocks as well as a decode step's zero or one.
 *
 * The tier marks each block FINAL (KVNvmeTier::complete_blocks), which is the precondition for a row:
 * the ring's ids include blocks that left every sequence's history and ids the allocator reuses, and
 * a row of a partial or reused block would serve another block's bytes -- the 07.12 gate A rule-A
 * defect. Under RADIANCE_KV_NVME_WRITE_AT_COMPLETION it also writes each block's bytes to the store
 * and publishes them before returning (the store's index resident, the release fence S2 uses), so a
 * first-seen block has an extent before any later host call names it. See the S5 commit for the
 * ordering argument and for what is still open for the step the engine issues ahead of the commit.
 *
 * Groups: only a streamed group (a RAD_KV_FULL group with a streamed view, which is what --kv-resident
 * picks) and only a full group's table (a window group recycles its prefix, so position/block is not
 * the table's index). Entries another lane owns (e.home >= 0) are skipped here: that lane's commit
 * is the one that publishes their blocks. */
int Engine::stream_complete_blocks(const RadBatch* b, const StepPlan& plan) {
    if (!b || b->n_kv_groups <= 0 || ranks_.empty()) return RAD_OK;
    for (size_t i = 0; i < (size_t)b->n_kv_groups; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv) continue;
        const int32_t g = (int32_t)b->kv[i].group;
        const KVGroupPlan* gp = ranks_[0]->kv.plan(g);
        if (!gp || gp->kind != RAD_KV_FULL || gp->block_size <= 0) continue;
        const int64_t bs = gp->block_size;
        std::vector<int32_t> ids, tails;
        for (size_t j = 0; j < plan.e.size() && j < stream_before_.size(); ++j) {
            const StepEntry& e = plan.e[j];
            if (!e.req || e.home >= 0) continue;
            const int64_t before = stream_before_[j];
            const int64_t after  = e.req->n_computed;
            if (before < 0) continue;
            if (ranks_[0]->kv.first_block_pos(e.seq, g) != 0) continue;   /* a window group recycles */
            const std::vector<int32_t>& t = ranks_[0]->kv.block_table(e.seq, g);
            /* THE TAIL: the partial block holding the next token (1..bs-1 committed tokens), written
             * whether or not this step committed anything. Every decode selection names it and its
             * bytes change every step, so under NOMIRROR the store must hold it or the fetch of its
             * first placement has no source -- the 07.12 gate C stop. Written below, never marked
             * final (complete_blocks) and never rowed. */
            if (after > 0 && (after % bs) != 0) {
                const int64_t k = after / bs;
                if (k < (int64_t)t.size() && t[(size_t)k] >= 0) tails.push_back(t[(size_t)k]);
            }
            if (after <= before) continue;               /* nothing completed this step */
            const int64_t k0 = before / bs, k1 = after / bs;
            for (int64_t k = k0; k < k1 && k < (int64_t)t.size(); ++k)
                if (t[(size_t)k] >= 0) ids.push_back(t[(size_t)k]);
        }
        /* Called even with nothing completed: the tier marks what the step did complete, and
         * re-hands the rows it parked at the previous commit (THE GUARD's one-step delay). */
        int64_t queued = 0, failed = 0;
        int rc = nvmetier_complete(sv, ids.empty() ? nullptr : ids.data(),
                                   (int64_t)ids.size(), &queued, &failed);
        /* S3: under NOMIRROR EVERY rank's tier writes its OWN extents, into its own store file. The
         * resolve on a rank may find a FINAL block with no row -- the plane is a cache there too --
         * and the doorbell fetches it from that rank's own bytes (the rows the device wrote, which
         * are this rank's KV shard, not rank 0's). The S6 form's note-only path for the other ranks
         * is what the row cache replaces: a rank that owns no extent could never serve a miss. With
         * the mirror the store is rank 0's one cache: the same call on a peer's tier is the
         * note-only bookkeeping (nvmetier_complete decides by the rank the batch stated), so no
         * peer ever writes an extent. */
        if (rc == RAD_OK && !ids.empty())
            for (size_t r = 1; r < ranks_.size(); ++r) {
                const RadBatch* br = lsched().batch_for((int)r);
                const RadKVStream* s_r = br && i < (size_t)br->n_kv_groups ? br->kv[i].stream : nullptr;
                if (!s_r) continue;
                const int rr = nvmetier_complete(s_r, ids.data(), (int64_t)ids.size());
                if (rr != RAD_OK) { rc = rr; break; }
            }
        if (rc == RAD_OK && !tails.empty())
            rc = nvmetier_write_partials(sv, tails.data(), (int64_t)tails.size());
        /* The peers' tails reach no store with the mirror (nvmetier_write_partials, owner rule). */
        for (size_t r = 1; rc == RAD_OK && !tails.empty() && r < ranks_.size(); ++r) {
            const RadBatch* br = lsched().batch_for((int)r);
            const RadKVStream* s_r = br && i < (size_t)br->n_kv_groups ? br->kv[i].stream : nullptr;
            if (s_r) rc = nvmetier_write_partials(s_r, tails.data(), (int64_t)tails.size());
        }
        if (rc != RAD_OK) {
            RAD_ERR("nvme kv tier: step %d completed %lld block(s) in group '%s' and %lld could not be "
                    "written to the store (%s): the step cannot be served from it",
                    b->step, (long long)ids.size(), gp->name.c_str(), (long long)failed,
                    rad_strerror(rc));
            return rc;
        }
    }
    return RAD_OK;
}

/* One line per group: the cumulative counters, the misses since the previous report and the three
 * largest-launch figures a ring and a claim list are sized from. A launch claims at most
 * `max_seqs * sel_pitch` blocks; a larger `largest launch claims` means that derivation is wrong. */
void Engine::stream_report(const char* when, const StreamRead& r, const StreamRead& prev) {
    const KVGroupPlan* gp = ranks_.empty() ? nullptr : ranks_[0]->kv.plan(r.group);
    RAD_INFO("kv streaming: group '%s' %s: %lld resolves, %lld lookups, %lld misses (+%lld this "
             "interval); ring %lld blocks, largest launch union %lld distinct blocks, largest "
             "launch misses %lld, largest launch claims %lld, overflow %s",
             gp ? gp->name.c_str() : "?", when, (long long)r.resolves, (long long)r.lookups,
             (long long)r.misses, (long long)(r.misses - prev.misses), (long long)r.slots,
             (long long)r.max_union, (long long)r.max_misses, (long long)r.max_claims,
             r.overflow ? "LATCHED" : "no");
}

/* Whether this rank's batch carries a resolve control block (a streamed group): only such a rank's
 * ctl was copied, so only such a rank has an end event to wait on and a word to read. */
bool Engine::stream_probe_rank_has(const RadBatch* br) const {
    if (!br || br->n_kv_groups <= 0) return false;
    for (size_t i = 0; i < (size_t)br->n_kv_groups; ++i)
        if (br->kv[i].stream && br->kv[i].stream->ctl) return true;
    return false;
}

int Engine::mark_step_end(const RadBatch* b, StepOut& so) {
    if (embedding_) RAD_TRY(collect_pooled_issue(b, so));
    else if (so.n_rows > 0 && !so.rb) RAD_TRY(collect_issue(so));
    RAD_TRY(rad_event_record(step_end_, ranks_[0]->cx().stream()));
    /* The completion write's order: the same point on every rank (see complete_order_wait).
     * Audit #9: the follower ranks' ctl copies are enqueued on their OWN streams (stream_probe_issue),
     * so the step's end must be recorded there too for the take to have something to wait on; a rank
     * with no streamed group gets neither a record nor a sync. */
    const bool wac = nvmetier_write_at_completion();
    uint32_t rm = 0;
    if (ranks_.size() > 1)
        for (size_t r = 1; r < ranks_.size(); ++r)
            if (stream_probe_rank_has(lsched().batch_for((int)r))) rm |= (1u << r);
    if (wac || rm != 0) RAD_TRY(complete_order_mark(wac ? 0xFFFFFFFFu : rm));
    return RAD_OK;
}

int Engine::complete_order_mark(uint32_t rank_mask) {
    /* The per-rank events, made once (the bgl2b_setup pattern: an event belongs to the device it was
     * created on, so each rank's is created with that rank selected). */
    if (wac_end_.size() != ranks_.size()) {
        for (RadEvent e : wac_end_) if (e) rad_event_destroy(e);
        wac_end_.assign(ranks_.size(), nullptr);
        int rc = RAD_OK;
        for (size_t r = 0; r < ranks_.size() && rc == RAD_OK; ++r) {
            if ((rc = rad_dev_set(ranks_[r]->device)) < 0) break;
            rc = rad_event_create_as(&wac_end_[r], RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT);
        }
        if (!ranks_.empty() && rad_dev_set(ranks_[0]->device) < 0 && rc == RAD_OK) rc = RAD_E_DEVICE;
        if (rc < 0) {
            for (RadEvent& e : wac_end_) { if (e) rad_event_destroy(e); e = nullptr; }
            wac_end_.clear();
            return rc;
        }
    }
    /* Only the masked ranks are recorded, on their own streams (the caller's mask: every rank under
     * the completion write, the follower ranks that carry a streamed group otherwise). */
    for (size_t r = 0; r < ranks_.size() && r < wac_end_.size(); ++r)
        if (((rank_mask >> r) & 1u) && wac_end_[r])
            RAD_TRY(rad_event_record(wac_end_[r], ranks_[r]->cx().stream()));
    return RAD_OK;
}

int Engine::complete_order_wait() {
    /* THE STEP'S OWN END, BEFORE ITS COMPLETED BLOCKS ARE GATHERED (see complete_order_wait in
     * engine.h). A FREE reordering for a step that produces a row -- the step loop waits this very
     * event one line later (finish_step, `if (so.early)`) -- and a real wait for a prefill chunk
     * that produces none, which is exactly the step whose completion writes carry a whole chunk's
     * blocks. Only under the write-at-completion switch (off by default). */
    for (RadEvent e : wac_end_)
        if (e) RAD_TRY(rad_event_sync(e));
    return RAD_OK;
}

/* Issue the copy of an embedding step's pooled rows (the first n_seq) into pinned memory on rank
 * 0's stream; every rank holds the same vectors. collect_pooled waits. */
int Engine::collect_pooled_issue(const RadBatch* b, StepOut& /*so*/) {
    if (b->n_seq <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    const void* src = r0.cx().buf_ptr(r0.program.pooled_buf);
    if (!src) {
        RAD_ERR("the pooled output was declared but never planned");
        return RAD_E_STATE;
    }
    return rad_memcpy_async(pooled_host_, src,
                            (int64_t)b->n_seq * pooled_dim_ * (int64_t)sizeof(float),
                            r0.cx().stream());
}

/* Hand each sequence's vector to its sink, and set eos for every sequence so the commit finishes
 * it: an embedding request is one step long. The token is never emitted (Request::embed). */
int Engine::collect_pooled(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = lsched().plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 1);
    if (plan.e.empty()) return RAD_OK;
    RAD_TRY(rad_event_sync(step_end_));
    if ((int64_t)plan.e.size() != (int64_t)b->n_seq) {
        RAD_ERR("an embedding step planned %zu sequences and its batch carries %lld",
                plan.e.size(), (long long)b->n_seq);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        if (!e.produces_token) {
            RAD_ERR("an embedding step carried part of request %llu's input; an encoder must see "
                    "the whole of it in one step", (unsigned long long)e.req->id);
            return RAD_E_STATE;
        }
        const float* row = pooled_host_ + (int64_t)i * pooled_dim_;
        server::sink_embedding(e.req->sink, row, pooled_dim_);
    }
    return RAD_OK;
}

/* Restore the recurrent half of a prefix hit before the step that reads it (Engine::step_loop; tp8 S5 + S6: a lane step's
 * head, lsched() its lane): enqueued on each rank's stream before the release. */
int Engine::restore_checkpoints(const StepPlan* of) {
    /* Restore the recurrent half of a prefix hit before the step that reads it (the adopted
     * blocks carry the attention layers), copying from the snapshot's host slot. Enqueued on
     * each rank's stream before the release, so no synchronisation is needed.
     *
     * Under the scheduler's lock, because an HTTP thread's cancel mutates the sequence table.
     * Taken only when the step has a restore. `of` (lever NCA): the step issued ahead's plan, else the step's own. */
    const StepPlan& plan = of ? *of : lsched().plan();
    bool any_restore = false;
    for (const StepEntry& e : plan.e) if (e.ckpt_restore >= 0) { any_restore = true; break; }
    if (!any_restore) return RAD_OK;
    return lsched().locked([&]() -> int {
        for (const StepEntry& e : plan.e) {
            if (e.ckpt_restore < 0) continue;
            if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
            /* The window behind the hit, in the blocks admit_one seeded. */
            if (ranks_[0]->kv.has_window_snapshot() &&
                !ranks_[0]->kv.window_rows(e.seq, e.ctx_len, &ckpt_win_)) {
                RAD_ERR("sequence %llu: no window rows at %d to restore into",
                        (unsigned long long)e.seq, (int)e.ctx_len);
                return RAD_E_STATE;
            }
            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                auto& rk = ranks_[ri];
                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                const int s = rk->kv.checkpoint_restore(ckpt_slots_.data(),
                                                        (int)ckpt_slots_.size(),
                                                        e.ckpt_restore, rk->cx().stream(),
                                                        &ckpt_win_);
                if (s < 0) {
                    RAD_ERR("could not restore sequence %llu from checkpoint slot %d on "
                            "rank %d: %s", (unsigned long long)e.seq,
                            (int)e.ckpt_restore, (int)ri, rad_strerror(s));
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                    return s;
                }
            }
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        }
        return RAD_OK;
    });
}

/* Snapshot after the step that produced the state. Linear state is what the chunk's last token
 * leaves, so the chunker ended the chunk at the checkpoint and copy 0 holds exactly that state; a
 * window snapshot is the window's rows behind the checkpoint, which may lie inside the chunk
 * (plan_chunk) and are still held when it ends. The copy to the host slot is issued before
 * collect_step's readback and before any step issued ahead, which orders the next write of the
 * state after it. Under the scheduler's lock, as the restore. A block drafter's window in the
 * snapshot (drafter_snap_) is saved behind the drafter's context pass (issue_block_drafter),
 * which writes only the drafter's groups. */
int Engine::save_checkpoints() {
    const StepPlan& plan = lsched().plan();
    bool any_save = false;
    for (const StepEntry& e : plan.e)
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) { any_save = true; break; }
    if (any_save) {
        const int ss = lsched().locked([&]() -> int {
            for (const StepEntry& e : plan.e) {
                if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
                if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
                /* The window behind the checkpoint position. This step's chunk reaches it, and
                 * a window slides only from a step's first query, so a miss is a broken
                 * invariant; skipping would commit a slot holding another sequence's pages. */
                if (ranks_[0]->kv.has_window_snapshot() &&
                    !ranks_[0]->kv.window_rows(e.seq, e.ctx_len + e.ckpt_tok + 1,
                                               &ckpt_win_)) {
                    RAD_ERR("sequence %llu: the window behind checkpoint %d is not held",
                            (unsigned long long)e.seq, (int)(e.ctx_len + e.ckpt_tok + 1));
                    return RAD_E_STATE;
                }
                /* lever DF2S: whether the drafter's window this slot carries is real -- its saver's drafter cache holds the
                 * whole window behind the position (a sequence resumed from a slot without one has a floor above it) */
                if (ranks_[0]->kv.drafter_window_ck_bytes() > 0)
                    ranks_[0]->kv.set_ckpt_drafter_window(
                        e.ckpt_slot, ranks_[0]->kv.drafter_window_valid(e.seq, e.ctx_len + e.ckpt_tok + 1));
                /* Lever TI (ds41-pf2, fn4 sched_tail_inner): a snapshot at a row inside the entry (lever G's fine tail
                 * taken inside the prompt's last chunk). Its window rows are held through the chunk (above); a CONV
                 * window is the chunk end's after the save, so it is patched with the plugin's mapped ids of the rows
                 * ending at the snapshot (rad_ckpt_conv_src: this step's, overwritten only by the next step, which the
                 * stream orders behind these copies); a LINEAR state stays the chunk end's, which a resume at the tail
                 * grid never reads (the plugin's declaration: the export exists only where that holds). */
                const bool inside = e.ckpt_tok < e.n_tokens - 1;
                /* qfn-on-ds lever TIP: the plugin staged the rows it reads at a piece start into this slot from inside the
                 * step (tip_stage); the groups it lists free are saved as the step leaves them; any other row unstaged is
                 * refused, since the step end's state would be saved under the snapshot's position */
                if (inside && tip_on_) {
                    for (auto& rk : ranks_) {
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        TipRank& t = tip_[(size_t)rk->index];
                        int st = RAD_OK;
                        if (t.ck != e.ckpt_slot || t.seq != e.seq || t.fail) {
                            RAD_ERR("rank %d: lever TIP: sequence %llu's snapshot (slot %d, row %d) was not staged by its step "
                                    "(staged slot %d, sequence %llu, %d failed copies)", rk->index, (unsigned long long)e.seq,
                                    (int)e.ckpt_slot, (int)e.ckpt_tok + 1, (int)t.ck, (unsigned long long)t.seq, t.fail);
                            st = RAD_E_STATE;
                        }
                        const KVManager& kv = rk->kv;
                        for (int32_t g = 0; st >= 0 && g < kv.n_groups(); ++g) {
                            const KVGroupPlan* p = kv.plan(g);
                            if (!p || !p->stateful()) continue;
                            const bool fr = std::find(t.free_groups.begin(), t.free_groups.end(), (int)g) != t.free_groups.end();
                            for (int64_t l = 0; st >= 0 && l < p->n_layers; ++l) {
                                if ((size_t)g < t.staged.size() && (size_t)l < t.staged[(size_t)g].size() &&
                                    t.staged[(size_t)g][(size_t)l]) continue;
                                if (!fr) {
                                    RAD_ERR("rank %d: lever TIP: group %d layer %lld of sequence %llu was not staged inside its "
                                            "step (no plugin op staged it); the step end's state would be saved under the "
                                            "snapshot's position", rk->index, (int)g, (long long)l, (unsigned long long)e.seq);
                                    st = RAD_E_STATE;
                                    break;
                                }
                                st = kv.stage_state_row(g, (int32_t)l, ckpt_slots_[(size_t)g], e.ckpt_slot, rk->cx().stream());
                            }
                        }
                        t.row = 0; t.ck = -1;
                        if (st < 0) {
                            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                            return st;
                        }
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                    ++tip_saves_;
                    ++ti_saves_;
                    RAD_INFO("lever TIP: sequence %llu's snapshot at position %lld saved from inside its %d-row step (row %d; "
                             "%llu state rows staged on rank 0 so far, %llu snapshots)", (unsigned long long)e.seq,
                             (long long)(e.ctx_len + e.ckpt_tok + 1), (int)e.n_tokens, (int)e.ckpt_tok + 1,
                             (unsigned long long)tip_[0].rows, (unsigned long long)tip_saves_);
                    continue;
                }
                /* qfn-on-ds Qwen tp8 S7b (RADIANCE_PP_HEAD_SNAP=1, a leader): a chunk-end snapshot whose head layers' rows its HEAD
                 * part staged (head_stage); the rest -- the tail layers, which no other lane's pass wrote since -- saved as the step
                 * leaves them. Not staged in its head part: refused (the head layers' state may be another chunk's by now). */
                if (head_snap_ && !inside) {
                    for (auto& rk : ranks_) {
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        HsEntry x;
                        bool found = false;
                        {
                            std::lock_guard<std::mutex> lk(hs_mu_);
                            std::vector<HsEntry>& dn = hs_[(size_t)rk->index].done;
                            for (size_t i = 0; i < dn.size(); ++i)
                                if (dn[i].seq == e.seq && dn[i].ck == e.ckpt_slot) {
                                    x = std::move(dn[i]);
                                    dn.erase(dn.begin() + (ptrdiff_t)i);
                                    found = true;
                                    break;
                                }
                        }
                        int st = RAD_OK;
                        if (!found || x.rows <= 0) {
                            RAD_ERR("rank %d: Qwen tp8 S7b: sequence %llu's snapshot (slot %d, position %lld) was not staged in its head "
                                    "part; the head layers' state may be a later chunk's", rk->index, (unsigned long long)e.seq,
                                    (int)e.ckpt_slot, (long long)(e.ctx_len + e.ckpt_tok + 1));
                            st = RAD_E_STATE;
                        }
                        const KVManager& kv = rk->kv;
                        for (int32_t g = 0; st >= 0 && g < kv.n_groups(); ++g) {
                            const KVGroupPlan* p = kv.plan(g);
                            if (!p || !p->stateful()) continue;
                            for (int64_t l = 0; st >= 0 && l < p->n_layers; ++l) {
                                if ((size_t)g < x.staged.size() && (size_t)l < x.staged[(size_t)g].size() &&
                                    x.staged[(size_t)g][(size_t)l]) continue;
                                st = kv.stage_state_row(g, (int32_t)l, ckpt_slots_[(size_t)g], e.ckpt_slot, rk->cx().stream());
                            }
                        }
                        if (st < 0) {
                            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                            return st;
                        }
                        hs_rows_ += (uint64_t)x.rows;
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                    if (++hs_saves_ == 1 || hs_saves_ % 256 == 0)
                        RAD_INFO("Qwen tp8 S7b: %llu chunk-end snapshots saved with their head layers staged in the head part "
                                 "(%llu head rows staged over the ranks)", (unsigned long long)hs_saves_,
                                 (unsigned long long)hs_rows_);
                    continue;
                }
                int64_t row0 = 0;
                if (inside) {
                    if (!ti_capable_ && ranks_[0]->kv.has_conv_state()) {
                        RAD_ERR("sequence %llu: a snapshot inside its chunk (row %d of %d) and no source of its CONV "
                                "window there", (unsigned long long)e.seq, (int)e.ckpt_tok, (int)e.n_tokens);
                        return RAD_E_STATE;
                    }
                    for (const StepEntry& o : plan.e) {
                        if (&o == &e) break;
                        row0 += o.n_tokens;
                    }
                    ++ti_saves_;
                }
                for (auto& rk : ranks_) {
                    if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                    const int s = rk->kv.checkpoint_save(ckpt_slots_.data(),
                                                         (int)ckpt_slots_.size(),
                                                         e.ckpt_slot, rk->cx().stream(),
                                                         &ckpt_win_);
                    if (s < 0) {
                        RAD_ERR("rank %d could not snapshot sequence %llu into checkpoint slot "
                                "%d: %s", rk->index, (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(s));
                        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                    if (inside && rk->kv.has_conv_state()) {
                        const void* ids = nullptr;
                        int ctx = 0;
                        const int64_t first = row0 + e.ckpt_tok + 1;
                        if (fn4::ckpt_conv_src(rk->index, &ids, &ctx) <= 0 || !ids || ctx <= 0 || first < ctx) {
                            RAD_ERR("rank %d: no source of sequence %llu's CONV window at row %lld for its snapshot "
                                    "inside the chunk", rk->index, (unsigned long long)e.seq, (long long)first);
                            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                            return RAD_E_STATE;
                        }
                        const int ps = rk->kv.checkpoint_patch_conv(
                            e.ckpt_slot, (const char*)ids + (first - ctx) * 4, ctx, rk->cx().stream());
                        if (ps < 0) {
                            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                            return ps;
                        }
                    }
                }
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            }
            return RAD_OK;
        });
        if (ss < 0) return ss;
    }
    return RAD_OK;
}

/* qfn-on-ds lever TIP: the plugin's staging callback (rad_arch.h TipStage::put), on the rank's thread inside its issue: copy
 * the sequence's (group, model layer) state row into the snapshot's checkpoint slot on the stream the plugin issues on. */
int Engine::tip_stage(void* u, int group, int layer, void* stream) {
    TipRank* t = static_cast<TipRank*>(u);
    if (!t || !t->e || t->row <= 0 || t->ck < 0) return RAD_E_STATE;
    Rank& rk = *t->e->ranks_[(size_t)t->rank];
    const int64_t li = rk.cx().kv_layer_index((rad_kvgroup)group, layer);
    if (group < 0 || (size_t)group >= t->slots.size() || t->slots[(size_t)group] < 0 || li < 0 ||
        (size_t)li >= t->staged[(size_t)group].size()) {
        ++t->fail;
        RAD_ERR("rank %d: lever TIP: no state row for group %d layer %d (layer row %lld)", t->rank, group, layer, (long long)li);
        return RAD_E_STATE;
    }
    const int s = rk.kv.stage_state_row((int32_t)group, (int32_t)li, t->slots[(size_t)group], t->ck, (RadStream)stream);
    if (s < 0) { ++t->fail; return s; }
    t->staged[(size_t)group][(size_t)li] = 1;
    ++t->rows;
    return RAD_OK;
}

/* qfn-on-ds Qwen tp8 S7b: the plugin's staging callback in a leader's HEAD part (rad_tip_set row -1), on the rank's thread
 * inside its issue: copy (group, model layer)'s state row of every chunk-end snapshot entry of the issue into its slot. */
int Engine::head_stage(void* u, int group, int layer, void* stream) {
    HsRank* h = static_cast<HsRank*>(u);
    if (!h || !h->e || h->cur.empty()) return RAD_E_STATE;
    Rank& rk = *h->e->ranks_[(size_t)h->rank];
    const int64_t li = rk.cx().kv_layer_index((rad_kvgroup)group, layer);
    for (HsEntry& x : h->cur) {
        if (group < 0 || (size_t)group >= x.slots.size() || x.slots[(size_t)group] < 0 || li < 0 ||
            (size_t)li >= x.staged[(size_t)group].size()) {
            ++h->fail;
            RAD_ERR("rank %d: Qwen tp8 S7b: no state row for group %d layer %d (layer row %lld)", h->rank, group, layer,
                    (long long)li);
            return RAD_E_STATE;
        }
        const int s = rk.kv.stage_state_row((int32_t)group, (int32_t)li, x.slots[(size_t)group], x.ck, (RadStream)stream);
        if (s < 0) { ++h->fail; return s; }
        x.staged[(size_t)group][(size_t)li] = 1;
        ++x.rows;
    }
    return RAD_OK;
}

int64_t Engine::tip_row_of(const StepPlan& plan, const StepEntry** out) const {
    *out = nullptr;
    const StepEntry* hit = nullptr;
    int64_t row0 = 0, at = 0;
    for (const StepEntry& e : plan.e) {
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok < e.n_tokens - 1) {
            if (hit) return 0;   /* two inside snapshots in one step: never planned (one prefill a TI step) */
            hit = &e;
            at = row0 + e.ckpt_tok + 1;
        }
        row0 += e.n_tokens;
    }
    if (!hit || plan.e.size() != 1) return 0;
    *out = hit;
    return at;
}

/* Scored rows (Request::token_scores): the logits row at a scored prompt's last position, copied
 * to the host before the sampler can rewrite it in place. stage_scored_rows picks the rows while
 * every rank is parked; issue_scored_rows copies one row per rank stream ahead of its sampler;
 * collect_scored_rows reads each request's ids after the step's wait, before the commit. A whole
 * row is copied (512 KB at a 128K vocabulary), which is cheaper than one copy per id.
 *
 * The pinned host buffer is grow-only and its growth is the one part of staging that can fail
 * on resources rather than on a broken program: then the scored requests are the ones cancelled
 * (into `cancel`, applied the way the sampler's cancellations are), not the engine — a request
 * whose scores the box cannot hold is that request's failure, and every other row on this step
 * and every other connection on the server keeps running. */
int Engine::stage_scored_rows(const StepPlan& plan, const StepOut& so,
                              std::vector<uint64_t>& cancel) {
    score_rows_.clear();
    score_only_ = false;
    score_ids_.clear();
    if (embedding_) return RAD_OK;
    std::vector<uint64_t> scored;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const Request* r = plan.e[i].req;
        if (so.first_row[i] < 0 || !r || !r->token_scores || !r->output.empty()) continue;
        score_rows_.push_back({ so.first_row[i], r->token_scores.get() });
        scored.push_back(r->id);
    }
    if (score_rows_.empty()) return RAD_OK;
    const int64_t n = (int64_t)score_rows_.size();

    /* A scored step reads back the hidden rows and the candidates' table rows instead of whole
     * logits rows (BatchBuilder set the flag on the same facts). */
    const RadBatch* b0 = lsched().batch_for(0);
    score_only_ = b0 && b0->score_only;
    if (score_only_) {
        const Program& p = ranks_[0]->program;
        score_embd_ = p.buffers[p.score_hidden].decl.shape[1];
        for (const auto& sr : score_rows_)
            for (int32_t t : sr.second->tokens) score_ids_.push_back(t);
        std::sort(score_ids_.begin(), score_ids_.end());
        score_ids_.erase(std::unique(score_ids_.begin(), score_ids_.end()), score_ids_.end());
    }
    bool host_failed = false;
    int64_t failed_rows = 0;
    for (auto& rk : ranks_) {
        const int64_t width = rk->smp().config().n_vocab_local;
        /* In floats: n logits rows, or the bf16 hidden and table rows of a scored step. */
        int64_t rows = n;
        if (score_only_) {
            const int64_t need = ((n + (int64_t)score_ids_.size()) * score_embd_ + 1) / 2;
            rows = std::max(rows, (need + width - 1) / width);
        }
        if (rows <= rk->score_rows_cap) continue;
        if (ranks_.size() > 1) RAD_TRY(rad_dev_set(rk->device));
        if (rk->score_host) rad_dev_free(rk->score_host, RAD_MEM_HOST_PINNED);
        rk->score_host = static_cast<float*>(
            rad_dev_alloc(rows * width * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        rk->score_rows_cap = rk->score_host ? rows : 0;
        if (!rk->score_host) { host_failed = true; failed_rows = rows; break; }
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (host_failed) {
        RAD_ERR("scored rows: no pinned memory for %lld logits rows; cancelling the scored "
                "requests, not the engine", (long long)failed_rows);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
    }
    return RAD_OK;
}

int Engine::issue_scored_rows(Rank& r) {
    const int64_t width = r.smp().config().n_vocab_local;
    char* const logits = static_cast<char*>(r.cx().buf_ptr(r.program.logits_buf));
    if (!logits || !r.score_host) return RAD_E_STATE;
    if (score_only_) {
        /* The plugin left the hidden rows and ran no lm_head: read back each scored row's hidden
         * state and the table rows its candidates name, then zero the logits rows the sampler is
         * about to read, so the token it draws (and the caller discards) is drawn from defined
         * values. One rank (BatchBuilder). */
        const int64_t rb = score_embd_ * (int64_t)sizeof(uint16_t);
        const char* hid = static_cast<const char*>(r.cx().buf_ptr(r.program.score_hidden));
        const char* tab = static_cast<const char*>(r.cx().weight_ptr(r.program.score_table));
        if (!hid || !tab) return RAD_E_STATE;
        char* host = reinterpret_cast<char*>(r.score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k)
            RAD_TRY(rad_memcpy_async(host + k * rb, hid + (int64_t)score_rows_[(size_t)k].first * rb,
                                     rb, r.cx().stream()));
        for (size_t j = 0; j < score_ids_.size(); ++j)
            RAD_TRY(rad_memcpy_async(host + (n + (int64_t)j) * rb, tab + (int64_t)score_ids_[j] * rb,
                                     rb, r.cx().stream()));
        return rad_memset_async(logits, 0, n * width * (int64_t)sizeof(float), r.cx().stream());
    }
    for (size_t k = 0; k < score_rows_.size(); ++k)
        RAD_TRY(rad_memcpy_async(r.score_host + (int64_t)k * width,
                                 logits + (int64_t)score_rows_[k].first * width * 4,
                                 width * 4, r.cx().stream()));
    return RAD_OK;
}

/* A scored step's logits: the dot product of a row's hidden state with each candidate's table row,
 * bf16 operands widened exactly and summed in f64, then rounded once to f32. */
static float score_dot(const uint16_t* h, const uint16_t* w, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = __builtin_bit_cast(float, (uint32_t)h[i] << 16);
        const float b = __builtin_bit_cast(float, (uint32_t)w[i] << 16);
        acc += (double)a * (double)b;
    }
    return (float)acc;
}

int Engine::collect_scored_rows() {
    if (score_rows_.empty()) return RAD_OK;
    /* collect_step's wait fences rank 0's stream; every other rank's copies are fenced here. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        RAD_TRY(rad_dev_set(ranks_[i]->device));
        RAD_TRY(rad_stream_sync(ranks_[i]->ctx.stream()));
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (score_only_) {
        const uint16_t* host = reinterpret_cast<const uint16_t*>(ranks_[0]->score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k) {
            TokenScores& ts = *score_rows_[(size_t)k].second;
            ts.logits.assign(ts.tokens.size(), 0.0f);
            for (size_t j = 0; j < ts.tokens.size(); ++j) {
                const auto it = std::lower_bound(score_ids_.begin(), score_ids_.end(), ts.tokens[j]);
                const int64_t c = it - score_ids_.begin();
                ts.logits[j] = score_dot(host + k * score_embd_, host + (n + c) * score_embd_,
                                         score_embd_);
            }
        }
        score_rows_.clear();
        score_only_ = false;
        return RAD_OK;
    }
    for (size_t k = 0; k < score_rows_.size(); ++k) {
        TokenScores& ts = *score_rows_[k].second;
        ts.logits.assign(ts.tokens.size(), 0.0f);
        for (size_t j = 0; j < ts.tokens.size(); ++j) {
            const int64_t t = ts.tokens[j];
            for (auto& rk : ranks_) {
                const SamplerConfig& sc = rk->smp().config();
                if (t < sc.vocab_off || t >= sc.vocab_off + sc.n_vocab_local) continue;
                ts.logits[j] = rk->score_host[(int64_t)k * sc.n_vocab_local + (t - sc.vocab_off)];
                break;
            }
        }
    }
    score_rows_.clear();
    return RAD_OK;
}

/* One sampled row's logprobs into the step's table, sized on first use. A non-finite row
 * (RAD_E_INVAL) is left at token -1, and the scheduler fails only that request. A row outside the
 * step, or never staged for logprobs, is an engine error. */
int Engine::row_logprobs(StepOut& so, int32_t row, int32_t token, int32_t at) {
    if (so.lp.empty()) so.lp.resize((size_t)so.n_rows);
    if (at < 0) at = row;
    if (row < 0 || row >= so.n_rows || at >= so.n_rows) return RAD_E_STATE;
    TokenLogprobs& lp = so.lp[(size_t)at];
    const int s = ranks_[0]->smp().logprobs_for(row, token, &lp);
    if (s == RAD_E_INVAL) { lp = TokenLogprobs{}; return RAD_OK; }
    return s;
}

/* Wait for the sampled ids and build the scheduler's per-sequence arrays. The step path's only
 * host synchronisation: the host needs the tokens to commit and stream them (spec §5.4). */
int Engine::collect_step(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = lsched().plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 0);
    so.lp.clear();
    so.path.clear();
    if (so.n_rows <= 0) return RAD_OK;

    so.rows.resize((size_t)so.n_rows);
    /* Wait on an event, not the stream: a step issued ahead is queued behind it. With early ids
     * that is the ids' own copy; the step loop waits for the rest after the commit. */
    RAD_TRY(rad_event_sync(so.early ? tok_end_ : step_end_));
    std::memcpy(so.rows.data(), so.rb, (size_t)so.n_rows * sizeof(int32_t));
    so.rb = nullptr;
    RAD_TRY(collect_scored_rows());
    const std::vector<float>& lg = so.lg;
    const int64_t nv = meta_.n_vocab;
    if (!lg.empty()) {
        /* Top three of the first sampled row, to tell a fixed spike in the distribution from a
         * sampler that ignores it. */
        int64_t i0 = 0, i1 = 0, i2 = 0;
        for (int64_t i = 1; i < nv; ++i) {
            if (lg[(size_t)i] > lg[(size_t)i0])      { i2 = i1; i1 = i0; i0 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i1]) { i2 = i1; i1 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i2]) { i2 = i; }
        }
        double sum = 0, amax = 0;
        for (int64_t i = 0; i < nv; ++i) { sum += lg[(size_t)i]; amax = std::max(amax, (double)std::fabs(lg[(size_t)i])); }
        RAD_TRACE("step %d logits: top %lld=%.4f  %lld=%.4f  %lld=%.4f   mean %.4f  amax %.4f",
                  b->step, (long long)i0, (double)lg[(size_t)i0], (long long)i1,
                  (double)lg[(size_t)i1], (long long)i2, (double)lg[(size_t)i2],
                  sum / (double)nv, amax);
    }

    for (size_t i = 0; i < plan.e.size(); ++i) {
        if (so.first_row[i] < 0) continue;
        const StepEntry& e = plan.e[i];

        if (e.n_spec > 0) {
            /* Accept draft[k] when it equals the token the target itself drew at position k. This
             * is exact at any temperature without rejection sampling or probability planes,
             * because the sampler gives every verified position its own RNG coordinate
             * (`p.pos = n_out + k`, sampler.cpp): y_k is the target's own draw at that output
             * position, and each later token is conditioned on a prefix accepted only because it
             * matched. The output is a draw from the target.
             *
             * It is not byte-identical to non-speculative decoding above temperature 0: a verify
             * step computes 1 + n_spec rows and split-K depends on M, so logits differ slightly
             * and a pick near a CDF boundary can flip. Greedy output matches exactly; both are
             * deterministic.
             *
             * The cost is a lower acceptance rate than rejection sampling (P(y == x) instead of
             * min(1, p/q)). `so.rows` holds the sampled tokens (the argmax at temperature 0). */
            if (!e.req) continue;
            int32_t out[RAD_SCHED_MAX_SPEC + 1] = { 0 };
            int32_t acc = 0;
            /* A tree step verifies every proposal as a tree (a chain one as the chain-shaped
             * tree), as the card's acceptance does; `path` names the accepted nodes. */
            int32_t path[RAD_SCHED_MAX_SPEC] = { 0 };
            const bool tree = plan.spec_is_tree;
            int32_t fal_drawn = -1;   /* RADIANCE_DRAFT_FORCE_AL: the draw's count before the cut */
            if (tree)
                RAD_TRY(accept_tree(e.draft, e.draft_parent, e.n_spec,
                                    &so.rows[(size_t)so.first_row[i]], out, path, &acc));
            else if (fal_.on) {
                /* RADIANCE_DRAFT_FORCE_AL (sched/force_al.h, measurement only): the card's count from the same draw
                 * (its ADV_ACCEPT ran with so.fal_key; without one, nothing on the card to agree with: the step). */
                fal_drawn = fal_count(fal_, so.fal_has ? so.fal_key : (uint32_t)b->step, e.card, e.n_spec);
                RAD_TRY(accept_forced(e.draft, e.n_spec, &so.rows[(size_t)so.first_row[i]], fal_drawn, out, &acc));
            } else
                RAD_TRY(accept_greedy(e.draft, e.n_spec, &so.rows[(size_t)so.first_row[i]], out,
                                      &acc));

            /* Truncated at the first end-of-generation token, so `accepted` and `token` (which
             * drive the KV rollback, the conv cursor and the emitted text) say how far the step
             * really got. */
            /* RADIANCE_DRAFT_FORCE_AL: a drafted stop token cuts the count only where it would end the request -- not under
             * ignore_eos (the card's row carries kAdvAuxKeepEos), nor with RADIANCE_DRAFT_FORCE_AL_CUT=0 (FINDINGS F77). */
            if (fal_drawn < 0 || !(fal_.nocut || e.req->ignore_eos))
                acc = accept_cut_at_eog(out, acc,
                                        [&](int32_t t) { return vocab_ && vocab_->is_eog(t); });

            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
            if (fal_drawn >= 0) {
                const int dq = e.n_spec < (int32_t)kFalDepths ? e.n_spec : (int32_t)kFalDepths - 1;
                ++fal_n_[dq];
                fal_a_[dq] += acc;
                fal_cut_ += acc < fal_drawn;
                if ((++fal_rows_ & 16383) == 0) fal_note(false);
            }
            if (tree) {
                if (so.path.empty()) so.path.assign(plan.e.size() * RAD_SCHED_MAX_SPEC, 0);
                for (int32_t t = 0; t < acc; ++t) so.path[i * RAD_SCHED_MAX_SPEC + t] = path[t];
            }
            /* Each emitted token's logprobs come from its own row, the distribution it was drawn
             * from: on a tree, the row of the node it follows. They are filed as the entry's j-th
             * emitted token (StepResult::lp), whichever row they came from. */
            if (e.req && e.req->sp.n_probs >= 0)
                for (int32_t j = 0; j <= acc; ++j) {
                    const int32_t from = tree && j > 0 ? path[j - 1] : j;
                    RAD_TRY(row_logprobs(so, so.first_row[i] + from, out[j],
                                         so.first_row[i] + j));
                }
            /* Advance the grammar over every emitted token, accepted drafts included, up to the
             * truncated `acc`, so it sees exactly what the client sees. */
            if (e.req)
                for (auto& rk : ranks_)
                    for (int32_t j = 0; j <= acc; ++j) {
                        const int as = rk->smp().accept_token(e.req->id, out[j]);
                        /* A parse that outgrew the grammar's bounds fails the request at its next
                         * mask; not an engine defect. */
                        if (as == RAD_E_FULL || as == RAD_E_NOMEM)
                            RAD_WARN("engine: req %llu: its grammar's parse outgrew the bounds a "
                                     "grammar may use at token %d; the request fails at its next "
                                     "step", (unsigned long long)e.req->id, out[j]);
                        else if (as < 0)
                            RAD_ERR("engine: req %llu emitted token %d (position %d of %d "
                                    "accepted, n_spec %d) that its grammar forbids -- the mask and "
                                    "the pick disagree. The same condition on the speculative WALK "
                                    "is expected and is a debug line in gbnf.cpp; only this one, "
                                    "on an ACCEPTED token, is a defect.",
                                    (unsigned long long)e.req->id, out[j], j, acc, e.n_spec);
                    }
            continue;
        }
        so.token[i] = so.rows[(size_t)so.first_row[i]];
        so.eos[i]   = vocab_ && vocab_->is_eog(so.token[i]) ? 1 : 0;
        if (e.req && e.req->sp.n_probs >= 0)
            RAD_TRY(row_logprobs(so, so.first_row[i], so.token[i]));
        /* Advance the grammar on every rank: each builds the mask for its own vocabulary shard from
         * its own automaton. */
        if (e.req)
            for (auto& rk : ranks_) rk->smp().accept_token(e.req->id, so.token[i]);
    }

    so.fal_has = false;   /* RADIANCE_DRAFT_FORCE_AL: the next step's ADV_ACCEPT arms its own key */

    /* Update may_speculate here, because a lazy grammar becomes constraining inside accept_token
     * above; a stale value would give a constrained request a draft the sampler refuses. */
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        Request* r = const_cast<Request*>(e.req);
        r->may_speculate = ranks_[0]->smp().allows_speculation(r->id);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the KV loan */
/* The only place the boundary between the KV cache and the expert slab moves.
 *
 * The budget divides the card once at startup, so an unused KV block is VRAM no expert can use.
 * The cache therefore lends what it does not hold at addresses it already owns: no allocation,
 * mapping or driver call. There is exactly one lender, so the same memory is never in two pools.
 *
 * The order is the safety argument:
 *
 *   1. the cache reports what it can spare (above its highest held block, less its buffer);
 *   2. the cache's mark is set to the larger of that and what any rank's slab actually holds, so
 *      a shrink completes only as units leave the slots;
 *   3. only then are the slabs told the offer, which they fill into or drain out of.
 *
 * A request that cannot wait for a shrink takes the blocks at once through a callback into every
 * slab (KVManager::set_reclaim, installed in start()). */
void Engine::loan_tick(bool idle) {
    if (!lending_) return;
    const uint64_t now = rad_mono_ns();
    if (now - loan_last_ns_ < 100000000ull) return;    /* 100 ms */
    loan_last_ns_ = now;

    /* Under the scheduler's lock: the loan moves rank 0's live mark and free count, which an HTTP
     * thread's cancel changes and /metrics reads under that lock. */
    const auto lk = sched_.hold();
    Rank& lead = *ranks_[0];

    /* tier_tick has already released every entry whose host copy landed, so `spare` counts
     * finished conversations. The loan grows only in steps of at least a prefill chunk, so small
     * fluctuations do not move the boundary; it shrinks at once, the cache regaining blocks as the
     * slabs vacate them. */
    const int64_t cur   = lead.kv.loan_tokens();
    const int64_t spare = lead.kv.spare_tokens();
    const int64_t chunk = std::max<int64_t>(cfg_.max_tok, 1);
    int64_t offer = cur;
    if (spare < cur || spare >= cur + chunk) offer = spare;
    int64_t held = 0;
    for (auto& r : ranks_) held = std::max(held, r->mover.loan_held(Mover::kLendKV));

    /* The cache moves first when the loan grows, the slabs first when it shrinks, so no block is
     * ever both a cache block and a slab slot. */
    if (lead.kv.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        lending_ = false;
        return;
    }
    for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.follow(lead.kv);
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendKV, offer);
        if (idle) {
            const int st = r->mover.idle_tick(&r->heat);
            if (st < 0) RAD_WARN("rank %d: filling the lent slots while idle: %s", r->index,
                                 rad_strerror(st));
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the arena's level */
/* Pick the step's arena level and how much of the arena the slab may keep. A step's rows are its
 * tokens or, for the drafter's passes, one per drafted position per sequence; the smallest level
 * serving that many is used, else the full plan, which lends nothing.
 *
 * If the level needs memory the slab holds, it is reclaimed synchronously before the step: units
 * in those slots revert to their host copies (an address change, not a copy) and both streams
 * that can read a slot are drained. A prefill pays this on its first chunk only, since the loan
 * does not regrow until steps have been small for a while (arena_tick). */
/* RADIANCE_STAGE_MIXED: which passes that carry decode rows the prefill stager may arm for (a lone
 * prefill pass is armed by the size rule alone, stager.h).
 *   unset / 1  any pass the size rule admits
 *   0          none: a mixed step's routed GEMMs read the pool in place, as without the stager
 *   2          only one whose prefill chunk leaves at least the stager's smallest pass of its prompt
 *              for a later step (a long prompt beside decoding sequences), not a prompt's last or only
 *              chunk
 * On DeepSeek-V4.1 EXL3 at four ranks (79, 7.11.) a lone chunk staged ran 42 % faster at 2.9 bpw,
 * a one-chunk prompt beside four decoders 8-12 % slower at both widths (the whole pooled set, 9-21
 * GB a rank, crosses the link by DMA for a ~1-2k-row step whose compute cannot hide it), and the
 * chunks of a 31k prompt beside four decoders 3.8 % faster at 2.25 bpw, 5.8 % slower at 2.9. */
static int stage_mixed_mode() {
    static const int mode = [] {
        const char* e = getenv("RADIANCE_STAGE_MIXED");
        if (!e || !*e) return 1;
        if (!std::strcmp(e, "0") || !std::strcmp(e, "off")) return 0;
        if (!std::strcmp(e, "2") || !std::strcmp(e, "continues")) return 2;
        return 1;
    }();
    /* Said once, at the first step that asks, so a serve log shows which rule ran. */
    static const bool said = [] {
        if (mode != 1)
            RAD_INFO("prefill staging: a pass with decode rows is %s (RADIANCE_STAGE_MIXED=%d)",
                     mode == 0 ? "never staged" : "staged only while its prompt continues", mode);
        return true;
    }();
    (void)said;
    return mode;
}

int Engine::arena_step(const RadBatch* b) {
    if (arena_rows_.size() <= 1 || !b) return RAD_OK;
    /* An encoder pass needs the full plan: its activations are sized by the pass, and a plugin
     * declares them small under shape_probe. */
    int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(
        b->n_tok, (int64_t)b->n_seq * (1 + std::max(cfg_.n_spec, 0)));
    /* Lever Z0-A (fn4 arena_d0): with decode rungs declared below the one today's steps take
     * (RADIANCE_DS41_ARENA_DECODE_ROWS=8,48), off every decode and verify step takes at least that one, as
     * today; on, a decode step that verifies nothing and runs no head (one row a sequence, depth 0 or a
     * plain probe) takes the smallest rung holding its own rows, as an NST 0 step does, unless the context
     * skip refills in it (ctx_refill_due: refills are cut to the step's rung, 8-row passes would multiply
     * them); under arena_d0 1 the skip keeps rows to the end of its ring (ctx_limit, RADIANCE_DRAFT_CTXSKIP_
     * SLOTS), so refills come at probes and prefills. Placement only: plan_level gives a smaller rung only
     * fewer rows of the same buffers. */
    if (!b->enc && arena_dec_max_ > 0) {
        const bool d0 = arena_d0_.load(std::memory_order_relaxed) == 1;
        if (d0 && b->phase == RAD_PHASE_DECODE && b->n_tok == b->n_seq && !lsched().draft().head_runs() &&
            !ctx_refill_due())
            need = b->n_tok;
        else   /* every other step, under either value, at least today's rung: the head never runs below it */
            need = std::max<int64_t>(need, arena_dec_max_);
    }
    const int level = arena_level(need);
    const uint64_t now = rad_mono_ns();
    arena_last_ = arena_rows_[(size_t)level];
    if (arena_last_ >= arena_floor_) { arena_floor_ = arena_last_; arena_floor_ns_ = now; }
    /* Whether the next step continues a prompt, so the stager stages its first layers at this
     * step's end. Never for a step issued ahead (a decode step whose plan the scheduler does not
     * hold). */
    const bool more = b->phase != RAD_PHASE_DECODE && lsched().prefill_continues();
    /* A mixed step (decode rows [0, n_tok_decode)) is staged only where RADIANCE_STAGE_MIXED allows
     * (stage_mixed_mode). */
    const int smode = stage_mixed_mode();
    const bool lone = b->phase == RAD_PHASE_PREFILL || (b->phase != RAD_PHASE_DECODE && b->n_tok_decode == 0);
    const bool mixed_ok = smode == 1 || lone ||
                          (smode == 2 && b->phase != RAD_PHASE_DECODE && lsched().prefill_has_more());
    /* Lever SA (ds41-sahb, fn4 stage_short N): a step with prefill rows and at least N tokens at the span's shared
     * level arms the stager with its ring at lever SA's place (sahb_arms); the step's loan stops below it
     * (arena_lent_sa), and arena_tick lends it again after the step. 0: today's rule exactly. */
    const int ssh = stage_short_.load(std::memory_order_relaxed);
    /* Lever SAL (fn4 stage_lone 1): only a step with no decode rows (lone) arms through stage_short. */
    const bool sal_ok = stage_lone_.load(std::memory_order_relaxed) == 0 || lone;
    const bool sa = sal_ok && sahb_arms(ssh, sa_capable_, b->enc != 0, b->phase != RAD_PHASE_DECODE, b->n_tok, level,
                                        arena_last_, arena_span_rows_, mixed_ok);
    const int spick = stage_pick_.load(std::memory_order_relaxed);
    /* Lever SP (ds41-int9, fn4 stage_full_min N / stage_full_pick K): a full-plan step of fewer than N tokens gets no
     * ring (sp_full_streams: its pooled experts are read in place, as at every other level); an armed full-plan step
     * copies only the pooled units the last K stager-size steps routed. Both 0: today's rule exactly. */
    const bool sp_stream = sp_full_streams(stage_full_min_.load(std::memory_order_relaxed), b->enc != 0, b->n_tok, level);
    const int fpick = stage_full_pick_.load(std::memory_order_relaxed);
    for (auto& r : ranks_) {
        const int64_t allow = sa ? r->arena_lent_sa[(size_t)level] : r->arena_lent[(size_t)level];
        /* Lever SA's VRAM price: the loan its step takes back beyond what the level itself would. */
        if (sa)
            r->sa_recall_bytes += std::max<int64_t>(
                0, std::min(r->mover.loan(Mover::kLendArena), r->arena_lent[(size_t)level]) - allow);
        if (r->mover.loan(Mover::kLendArena) > allow ||
            r->mover.loan_held(Mover::kLendArena) > allow) {
            RAD_TRY(rad_dev_set(r->device));
            const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
            if (st < 0) {
                RAD_ERR("rank %d: taking the arena back from the expert slab for a %lld-token step: "
                        "%s", r->index, (long long)b->n_tok, rad_strerror(st));
                return st;
            }
        }
        RAD_TRY(r->ctx.set_level(level));
        /* The full plan lends nothing, so its top (the staging region) is the step's ring; the
         * span's shared level keeps a place of its own for it (stager.h); every other level
         * lends both. */
        char* const ring = !mixed_ok || sp_stream ? nullptr
                         : level == 0 ? r->stager.ring_full()
                         : arena_last_ == arena_span_rows_ && (r->arena_low_off >= 0 || sa)
                               ? r->stager.ring_low() : nullptr;
        r->stager.set_ring(ring);
        /* Lever SA: this step's pick (stage_pick) applies to a stage_short step only. */
        r->stager.set_short(sa, spick);
        /* Lever SP: this step's full pick (stage_full_pick) applies to a full-plan step with its ring only; the counter
         * of full-plan steps stage_full_min left unarmed. */
        r->stager.set_full(level == 0 && ring != nullptr, fpick, sp_stream && mixed_ok);
        /* The next step's first layers go ahead only from the full plan, into the region at the
         * top that no level's buffers use. At the shared level the ring is memory the full plan
         * computes in, and a copy still going there when such a step starts would race it; a
         * pass's own copies are behind its own ops, which wait for them. */
        r->stager.set_next_prefill(more && level == 0);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

int Engine::arena_level(int64_t rows) const { return arena_level_for(arena_rows_, rows); }

/* Lever Z0-W (Mover::draft_w_lend / draft_w_reclaim), at a step's release with every rank parked: lent while
 * fn4 draft_lend_w is 1, the scheduler wants the slab lent (depth 0 held, probes far apart) and this step's head
 * does not run; otherwise recalled, which copies the weights back before the step is issued. A probe's first
 * step (its head proposes) therefore pays one recall: ~0.3 GiB a rank over the link, the price DL's reload
 * pays for the slab, at the steps D7 already leaves unsampled under the lend. */
int Engine::draft_w_step() {
    if (!dw_capable_) return RAD_OK;
    const bool want = dw_on_.load(std::memory_order_relaxed) == 1 && lsched().draft_lend_wanted() &&
                      !lsched().draft().head_runs();
    if (want == dw_lent_) {
        const Mover& m0 = ranks_[0]->mover;
        fn4::note_lend_w(dw_lent_ ? 1 : 0, (int64_t)m0.draft_w_lends(), (int64_t)m0.draft_w_reclaims(),
                         m0.draft_w_lent_units(), m0.draft_w_bytes() >> 20);
        return RAD_OK;
    }
    for (auto& r : ranks_) {
        RAD_TRY(rad_dev_set(r->device));
        const int st = want ? r->mover.draft_w_lend() : r->mover.draft_w_reclaim(&r->heat);
        if (st < 0) {
            RAD_ERR("rank %d: %s the drafter's query-pass weights: %s", r->index, want ? "lending" : "recalling",
                    rad_strerror(st));
            return st;
        }
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    dw_lent_ = want;
    return RAD_OK;
}

/* The arena loan grows only after large steps stop. A prefill is chunks with decode steps between,
 * and lending after every chunk would refill and recall the slab each time. So the floor (the
 * largest step seen) holds for two seconds after it was last reached, then falls to the latest
 * step's size. RADIANCE_ARENA_HOLD_MS sets the hold (unset: 2000): longer recalls the slab less
 * often under steady prefill traffic (each recall drains both streams), at the price of decode steps
 * that run without the loan for that long after a prompt. */
static uint64_t arena_hold_ns() {
    static const uint64_t ns = [] {
        const char* e = getenv("RADIANCE_ARENA_HOLD_MS");
        const long long ms = e && *e ? std::atoll(e) : 2000;
        return (uint64_t)(ms > 0 ? ms : 2000) * 1000000ull;
    }();
    return ns;
}

void Engine::arena_tick(uint64_t now_ns) {
    if (arena_rows_.size() <= 1) return;
    if (arena_last_ < arena_floor_ && now_ns - arena_floor_ns_ > arena_hold_ns()) {
        arena_floor_ = arena_last_;
        arena_floor_ns_ = now_ns;
    }
    const int level = arena_level(arena_floor_);
    for (auto& r : ranks_) {
        const int64_t want = r->arena_lent[(size_t)level];
        if (want <= r->mover.loan(Mover::kLendArena)) continue;
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendArena, want);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the idle-tier tick */
/* Runs every iteration, busy or idle. A host copy is reported once its event signals, so the
 * first tick after it lands collects it and hands out the next; a slower clock would only delay
 * releasing a finished conversation's VRAM. When the host tier has refused a copy for lack of
 * arena room, room is made at once.
 *
 * The scheduler's lock covers only the bookkeeping (planning and reporting touch rank 0's
 * manager, the prefix cache and the index an HTTP cancel changes). Issuing and polling touch none
 * of that, and a transfer's records stay pending while it is out. */
void Engine::tier_tick() {
    Rank& lead = *ranks_[0];
    if (!pump_ || !lead.tierx.enabled()) return;
    TierPump& P = *pump_;
    const uint64_t now = rad_mono_ns();

    /* ---- a copy that has landed on every rank is reported ---------------------------------- */
    if (!P.copy.empty()) {
        bool all = true, good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = ranks_[i]->tierx.copy_state();
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        if (all) {
            /* RADIANCE_DEBUG_TIER_VERIFY: now that every rank's window has landed, each
             * follower's hash of the replicated groups it gathered is held against the window
             * the leader wrote (rad_kv_group_replicated's claim). The sums are taken either way,
             * so a failed batch leaves none behind. */
            if (lead.tierx.verifying_replicated()) {
                for (size_t i = 1; i < ranks_.size(); ++i)
                    for (const TierJob& j : P.copy) {
                        uint64_t sum = 0;
                        if (ranks_[i]->tierx.take_replicated_sum(j.key, &sum) && good)
                            (void)lead.tierx.verify_replicated(j, (int)i, sum);
                    }
            }
            /* A copy is good only if every rank's shard landed; otherwise the host copy is
             * partly stale, so the whole batch fails and every slot goes back. */
            const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
            {
                const auto lk = sched_.hold();
                lead.tierx.report_pass(P.copy, ok, now);
            }
            P.copy.clear();
        }
    }

    /* ---- the next copy ---------------------------------------------------------------------- */
    if (P.copy.empty() && lead.tiers.writeback_waiting()) {
        {
            const auto lk = sched_.hold();
            lead.tiers.plan_writeback(P.max_copy, &P.copy);
        }
        if (!P.copy.empty()) {
            P.copy_st.assign(ranks_.size(), 0);
            for (size_t i = 0; i < ranks_.size(); ++i) {
                const int st = ranks_[i]->tierx.issue_copy(P.copy, ranks_[i]->ctx.stream());
                if (st < 0) P.copy_st[i] = st;
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        }
    }

    /* ---- what is not live leaves VRAM -------------------------------------------------------- */
    /* Release an entry once its host copy has landed, if the expert slab can use the blocks; a
     * later turn restores it with a copy. Otherwise (no lending, or the loan already covers every
     * slab slot) it stays in VRAM, and a request needing room takes it through trim. Snapshots
     * are already in host memory. */
    if (lending_) {
        int64_t ceiling = 0;
        for (auto& r : ranks_) ceiling = std::max(ceiling, r->mover.loan_ceiling(Mover::kLendKV));
        const auto lk = sched_.hold();
        if (lead.kv.loan_tokens() < ceiling) (void)lead.prefix.drop_clean();
    }

    /* ---- capacity ---------------------------------------------------------------------------- */
    /* When the host arena refused copies, drop host-only entries worth less than them to make
     * room (IdleTiers::plan). Drops move no bytes, so the plan is reported at once. */
    if (lead.tiers.starved()) {
        std::vector<TierJob> jobs;
        lead.tiers.plan(P.slow_budget, &jobs);
        if (!jobs.empty()) {
            const std::vector<char> ok(jobs.size(), 1);
            const auto lk = sched_.hold();
            lead.tierx.report_pass(jobs, ok, now);
        }
    }
}

void Engine::expire_tick(uint64_t now_ns) {
    if (cfg_.prefix_cache_ttl <= 0 || now_ns - expire_last_ns_ < 1000000000ull) return;
    expire_last_ns_ = now_ns;
    PrefixCache& pc = ranks_[0]->prefix;
    if (!pc.enabled()) return;
    const auto lk = sched_.hold();
    (void)pc.expire(now_ns, (uint64_t)cfg_.prefix_cache_ttl * 1000000000ull);
}

/* qfn-on-ds F79 (Qwen loop round 53, QUEUE Q102; RADIANCE_PREFIX_UNREST=2): PrefixCache::same_bytes_fn. How many leading
 * entries of `a` and `b` (n entries' block ids each, entry-major in the cache's entry_groups() order) hold the same bytes
 * on every rank, in every layer of every cached group; -1 on a failure (then nothing counts as equal, and the F72 rule
 * retires as it always did). A streamed group's rows are its pinned host mirror, read in place. A resident group's
 * fragments come to the host in runs of consecutive block ids, every layer in one 2-D copy a run and side, on the mover's
 * transfer stream (the compute stream on a rank without one), a chunk of entries at a time. Both copies are finished
 * when this runs: the cache's was published by an earlier request, and this request publishes its blocks after the step
 * that wrote them was collected; a copy still in flight could only read as different, never as equal. */
int64_t Engine::prefix_same_bytes(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int64_t n) {
    if (n <= 0) return 0;
    const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
    const size_t W = cg.size();
    if (W == 0 || a.size() < (size_t)n * W || b.size() < (size_t)n * W) return -1;
    int64_t eq = n;
    constexpr int64_t kChunk = 2048;             /* entries a host buffer holds, every layer */
    std::vector<char> ha, hb;
    std::vector<std::pair<int64_t, int64_t>> runs;   /* (first entry, entries) of consecutive ids, one side */
    int st = RAD_OK;
    for (auto& r : ranks_) {
        for (size_t k = 0; k < W && eq > 0 && st == RAD_OK; ++k) {
            const KVGroupPlan* p = r->kv.plan(cg[k]);
            if (!p) { st = RAD_E_STATE; break; }
            if (p->zero || !p->paged()) continue;    /* no bytes of this group on this rank */
            /* lever BKS: the group's bytes are at slots, not ids (the lever refuses RADIANCE_PREFIX_UNREST=2 at start) */
            if (p->bks) { st = RAD_E_STATE; break; }
            const int64_t L = std::max<int64_t>(1, p->n_layers);
            auto bad_id = [&](int32_t x) { return x < 0 || (int64_t)x >= p->n_blocks; };
            if (p->streamed()) {
                const RadKVStream* v = r->kv.stream_view(cg[k]);
                if (!v || !v->host || v->block_bytes <= 0) { st = RAD_E_STATE; break; }
                for (int64_t i = 0; i < eq; ++i) {
                    const int32_t x = a[(size_t)i * W + k], y = b[(size_t)i * W + k];
                    if (x == y) continue;
                    if (bad_id(x) || bad_id(y)) { eq = i; break; }
                    bool same = true;
                    for (int64_t l = 0; l < L && same; ++l) {
                        const uint8_t* lb = v->host + l * v->host_layer_stride;
                        same = std::memcmp(lb + (int64_t)x * v->block_bytes, lb + (int64_t)y * v->block_bytes,
                                           (size_t)v->block_bytes) == 0;
                    }
                    if (!same) { eq = i; break; }
                }
                continue;
            }
            const int64_t frag = p->layer_bytes_per_block(), stride = p->layer_stride();
            const char* base = static_cast<const char*>(p->base);
            if (!base || frag <= 0) { st = RAD_E_STATE; break; }
            if ((st = rad_dev_set(r->device)) != RAD_OK) break;
            RadStream s = r->mover.transfer_stream();
            if (!s) s = r->ctx.stream();
            for (int64_t c0 = 0; c0 < eq && st == RAD_OK; c0 += kChunk) {
                const int64_t cn = std::min<int64_t>(kChunk, eq - c0);
                ha.resize((size_t)(L * cn * frag));
                hb.resize((size_t)(L * cn * frag));
                for (int side = 0; side < 2 && st == RAD_OK; ++side) {
                    const std::vector<int32_t>& ids = side ? b : a;
                    char* h = side ? hb.data() : ha.data();
                    runs.clear();
                    for (int64_t i = c0; i < c0 + cn; ++i) {
                        const int32_t x = ids[(size_t)i * W + k];
                        if (bad_id(x)) { st = RAD_E_INVAL; break; }
                        if (!runs.empty() && ids[(size_t)(runs.back().first + runs.back().second - 1) * W + k] + 1 == x)
                            ++runs.back().second;
                        else
                            runs.push_back({ i, 1 });
                    }
                    /* layer l of entry i lands at h + l * cn * frag + (i - c0) * frag */
                    for (size_t q = 0; q < runs.size() && st == RAD_OK; ++q) {
                        const int64_t i0 = runs[q].first, m = runs[q].second;
                        const int32_t id0 = ids[(size_t)i0 * W + k];
                        st = rad_memcpy_2d_async(h + (i0 - c0) * frag, cn * frag, base + (int64_t)id0 * frag, stride,
                                                 m * frag, L, s);
                    }
                }
                if (st == RAD_OK) st = rad_stream_sync(s);
                if (st != RAD_OK) break;
                for (int64_t i = c0; i < c0 + cn; ++i) {
                    bool same = true;
                    for (int64_t l = 0; l < L && same; ++l) {
                        const int64_t off = l * cn * frag + (i - c0) * frag;
                        same = std::memcmp(ha.data() + off, hb.data() + off, (size_t)frag) == 0;
                    }
                    if (!same) { eq = i; break; }
                }
            }
        }
        if (st != RAD_OK || eq == 0) break;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    if (st != RAD_OK) {
        RAD_WARN("prefix cache: comparing %lld entries' two copies failed (%s): F72's rule retires as written",
                 (long long)n, rad_strerror(st));
        return -1;
    }
    return eq;
}

bool Engine::flush_copies() {
    if (!pump_ || !ranks_[0]->tierx.enabled()) return false;
    TierPump& P = *pump_;
    Rank& lead = *ranks_[0];
    bool landed = false;
    const uint64_t t0 = rad_mono_ns();
    /* Counted only when something was in flight or waiting. */
    struct Note {
        IdleTiers& t; uint64_t t0; bool worked = false;
        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }
    } note{lead.tiers, t0};
    /* Bounded: each round lands one batch of P.max_copy entries; a larger shortfall cannot be
     * relieved in one step. */
    for (int round = 0; round < 64; ++round) {
        if (!P.copy.empty()) {
            note.worked = true;
            bool good = true;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (P.copy_st[i] == 0) P.copy_st[i] = ranks_[i]->tierx.wait_copy();
                if (P.copy_st[i] < 0) good = false;
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
            const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
            lead.tierx.report_pass(P.copy, ok, rad_mono_ns());
            P.copy.clear();
            landed = landed || good;
        }
        if (!lead.tiers.writeback_waiting()) break;
        lead.tiers.plan_writeback(P.max_copy, &P.copy);
        if (P.copy.empty()) break;
        P.copy_st.assign(ranks_.size(), 0);
        for (size_t i = 0; i < ranks_.size(); ++i) {
            const int st = ranks_[i]->tierx.issue_copy(P.copy, ranks_[i]->ctx.stream());
            if (st < 0) P.copy_st[i] = st;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
    }
    return landed;
}

/* Drop the sampler's per-request state for requests that reached a terminal state. The server
 * drains their text through the sink and calls reap(), which releases the Request; only the HTTP
 * thread knows when it has stopped writing. */
void Engine::drain_completed() {
    /* Taken, not read: HTTP cancels append to the list, and nothing else consumes it, so each id
     * is seen exactly once. */
    sched_.take_completed(&done_);
    for (uint64_t id : done_) for (auto& rk : ranks_) { rk->sampler.end_request(id); if (rk->bg_ready) rk->bg_sampler.end_request(id); }
    /* tp8 S5: every lane's (none on one lane) */
    for (auto& ls : lane_sched_) {
        ls->take_completed(&done_);
        for (uint64_t id : done_) for (auto& rk : ranks_) { rk->sampler.end_request(id); if (rk->bg_ready) rk->bg_sampler.end_request(id); }
    }
}

/* Zero freshly assigned recurrent slots before the step that reads them. The manager records the
 * grab but cannot write (StateClear in core/mem/kv.h); the list is empty except on a sequence's
 * first step. Each rank clears by its own plan: the slot number is the scheduler's, but the state
 * size depends on the heads this rank holds, which can differ per rank (rad_arch.h
 * remainder_place). */
void Engine::clear_fresh_states() {
    for (const StateClear& c : ranks_[0]->kv.state_clears()) {
        /* tp8 S4 (review F4): a pipeline's follower zeroes the same slots of its own groups before the
         * step (shipped with it); nothing on one machine. */
        if (pp_link_) pp_clears_.emplace_back(c.group, c.slot);
        for (auto& rk : ranks_) {
            const KVGroupPlan* gp = rk->kv.plan(c.group);
            if (!gp || !gp->stateful()) continue;
            const int64_t bytes = gp->layer_bytes_per_state();
            for (int64_t l = 0; l < gp->n_layers; ++l)
                if (void* p = rk->kv.state_ptr(c.group, (int32_t)l, c.slot))
                    rad_memset_async(p, 0, bytes, rk->ctx.stream());
        }
    }
    ranks_[0]->kv.clear_state_clears();
}

namespace { void install_follower_stop_signals(); }

/* qfn hero image (Qwen loop round 26, COORD 10:35): the image's runtime switch values -- the file RADIANCE_IMAGE_SWITCHES names,
 * else radiance_home + "/switches.json"; no file = nothing (today). The same body POST /admin/fn4 takes ({"<switch>": n, ...};
 * "epoch_bump" skipped), every key checked before any is queued, queued for the first step exactly as a POST right after start
 * is (the published start's switches.sh). A refused key stops the start with the reason: an image whose defaults do not take
 * would serve something else than it says. */
int Engine::image_switch_defaults() {
    std::string path;
    if (const char* e = std::getenv("RADIANCE_IMAGE_SWITCHES")) {
        if (!*e) return RAD_OK;
        path = e;
    } else {
        path = cfg_.radiance_home + "/switches.json";
    }
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return RAD_OK;
    std::string body;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) body.append(buf, n);
    std::fclose(f);
    std::vector<std::pair<std::string, int>> sets;
    std::string list;
    /* a flat {"name": int|bool, ...} object: no nesting, no strings as values */
    size_t i = body.find('{');
    while (i != std::string::npos) {
        const size_t q0 = body.find('"', i);
        if (q0 == std::string::npos) break;
        const size_t q1 = body.find('"', q0 + 1);
        const size_t c = q1 == std::string::npos ? q1 : body.find(':', q1);
        if (c == std::string::npos) break;
        size_t v = body.find_first_not_of(" \t\r\n", c + 1);
        if (v == std::string::npos) break;
        const std::string k = body.substr(q0 + 1, q1 - q0 - 1);
        int val = 0;
        size_t e = v;
        if (body.compare(v, 4, "true") == 0) { val = 1; e = v + 4; }
        else if (body.compare(v, 5, "false") == 0) { val = 0; e = v + 5; }
        else {
            char* end = nullptr;
            const long x = std::strtol(body.c_str() + v, &end, 10);
            if (end == body.c_str() + v) {
                RAD_ERR("image defaults: %s: switch '%s' has no integer or boolean value", path.c_str(), k.c_str());
                return RAD_E_INVAL;
            }
            val = (int)x;
            e = (size_t)(end - body.c_str());
        }
        if (k != "epoch_bump") {
            std::string why;
            if (!fn4::check(k, val, &why)) {
                RAD_ERR("image defaults: %s: switch '%s' = %d refused: %s", path.c_str(), k.c_str(), val, why.c_str());
                return RAD_E_INVAL;
            }
            sets.emplace_back(k, val);
            list += (list.empty() ? "" : ", ") + k + " " + std::to_string(val);
        }
        i = body.find(',', e);
    }
    for (const auto& kv : sets) {
        std::string why;
        if (!fn4::request(kv.first, kv.second, &why)) {
            RAD_ERR("image defaults: %s: switch '%s' = %d not queued: %s", path.c_str(), kv.first.c_str(), kv.second, why.c_str());
            return RAD_E_INVAL;
        }
    }
    RAD_INFO("image defaults (%s): %zu switches queued for the first step [%s]", path.c_str(), sets.size(), list.c_str());
    return RAD_OK;
}

int Engine::serve(std::unique_ptr<StallWatch> watch) {
    startup_watch_ = std::move(watch);
    if (ranks_.empty() || !ranks_[0]->ctx.program()) {
        RAD_ERR("serve: start() has not run, or stopped at --debug-graph");
        return RAD_E_STATE;
    }
    embedding_ = ranks_[0]->program.pooled_buf != RAD_NULL_HANDLE;
    const bool audio_gen = ranks_[0]->program.is_audio_generator();
    const bool video_gen = ranks_[0]->program.is_video_generator();
    const bool shape_gen = ranks_[0]->program.is_shape_generator();
    const bool generator = ranks_[0]->program.is_pass_driven();
    if (ranks_[0]->program.logits_buf == RAD_NULL_HANDLE && !embedding_ && !generator && !pp_follower()) {
        RAD_ERR("the '%s' plugin declared no logits buffer (rad_declare_logits), no pooled output "
                "(rad_declare_pooled) and no generator (rad_declare_generator, "
                "rad_declare_audio_generator, rad_declare_video_generator, "
                "rad_declare_shape_generator), so a step produces "
                "nothing anyone can read. An encoder-only plugin cannot serve.",
                plugins_.arch_plugin.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (generator) {
        const char* const what = audio_gen ? "audio" : video_gen ? "video"
                               : shape_gen ? "shapes" : "images";
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin makes %s: --kld and speculative decoding have no tokens to "
                    "work on", plugins_.arch_plugin.c_str(), what);
            return RAD_E_UNSUPPORTED;
        }
        for (size_t i = 1; i < ranks_.size(); ++i)
            if (ranks_[i]->program.is_audio_generator() != audio_gen ||
                ranks_[i]->program.is_video_generator() != video_gen ||
                ranks_[i]->program.is_shape_generator() != shape_gen ||
                !ranks_[i]->program.is_pass_driven()) {
                RAD_ERR("rank %zu declared a different generator from rank 0's", i);
                return RAD_E_STATE;
            }
        cfg_.prefix_cache = false;
        prefix_off_why_ = audio_gen
            ? "an audio generator: a prompt is read by its own request's frames and by nothing "
              "after them"
            : video_gen
            ? "a video generator: a prompt is read by its own request's steps and keeps no KV"
            : shape_gen
            ? "a shape generator: a picture is read by its own request's steps and keeps no KV"
            : "an image generator: a conditioning is read by its own request's images and by "
              "nothing after them";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    if (embedding_) {
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin is an embedding model: it generates nothing, so --kld and "
                    "speculative decoding have nothing to work on", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const Program& p0 = ranks_[0]->program;
        pooled_dim_ = p0.buffers[p0.pooled_buf].decl.shape[1];
        for (size_t i = 1; i < ranks_.size(); ++i) {
            const Program& pi = ranks_[i]->program;
            if (pi.pooled_buf == RAD_NULL_HANDLE ||
                pi.buffers[pi.pooled_buf].decl.shape[1] != pooled_dim_) {
                RAD_ERR("rank %zu declared a different pooled output from rank 0's", i);
                return RAD_E_STATE;
            }
        }
        pooled_host_ = static_cast<float*>(
            rad_dev_alloc(cfg_.max_seqs * pooled_dim_ * (int64_t)sizeof(float),
                          RAD_MEM_HOST_PINNED));
        if (!pooled_host_) {
            RAD_ERR("no pinned host memory for a step's pooled rows (%lld x %lld f32)",
                    (long long)cfg_.max_seqs, (long long)pooled_dim_);
            return RAD_E_NOMEM;
        }
        /* No prefix cache: an encoder keeps no KV, and with bidirectional attention a shared
         * prefix does not compute to the same rows. */
        cfg_.prefix_cache = false;
        prefix_off_why_ = "an embedding model: an encoder keeps no KV to reuse, and attending both "
                          "ways means a shared prefix does not compute to the same rows";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        RAD_INFO("embedding model: %lld-wide pooled vectors, one step an input, up to %lld "
                 "tokens an input", (long long)pooled_dim_, (long long)cfg_.max_tok);
    }

    /* The scheduler drives one block manager, rank 0's. Block ids are identical on every rank:
     * all carve the same block count (Engine::configure_kv caps each at the smallest rank's), even
     * where a group's share differs in bytes or is zero (rad_kv_group_zero). Only the pool base
     * differs per rank (KVPoolBinding). Check the counts, since a mismatch would make one block
     * table mean different things on different cards. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        const auto& a = ranks_[0]->kv.plans();
        const auto& c = ranks_[i]->kv.plans();
        if (a.size() != c.size()) {
            RAD_ERR("rank %zu carved %zu KV groups and rank 0 carved %zu", i, c.size(), a.size());
            return RAD_E_STATE;
        }
        for (size_t g = 0; g < a.size(); ++g) {
            if (a[g].n_blocks == c[g].n_blocks && a[g].n_states == c[g].n_states) continue;
            RAD_ERR("KV group '%s': rank 0 carved %lld blocks / %lld states, rank %zu carved "
                    "%lld / %lld. One block table serves every rank, so they must agree.",
                    a[g].name.c_str(), (long long)a[g].n_blocks, (long long)a[g].n_states,
                    i, (long long)c[g].n_blocks, (long long)c[g].n_states);
            return RAD_E_STATE;
        }
    }

    /* Back to rank 0's device before building the scheduler: the loops above left this thread on
     * the last rank's device, and the scheduler's staging buffers and event must live on rank 0,
     * whose stream it is given (spec §1). */
    RAD_TRY(rad_dev_set(ranks_[0]->device));

    kv_iface_ = std::make_unique<KVBinding<KVManager>>(&ranks_[0]->kv);
    pc_iface_ = std::make_unique<PCBinding<PrefixCache>>(&ranks_[0]->prefix);
    /* The control vector's identity partitions the block cache (PCBinding::salt_id): a request
     * that runs with the projection on never adopts a block or a linear-state snapshot produced
     * without it, or the other way round. Zero with no vector loaded, and then every chain hashes
     * exactly as it did before the feature existed. */
    static_cast<PCBinding<PrefixCache>*>(pc_iface_.get())->salt_id = cvec_salt_;
    /* qfn-on-ds F79 (RADIANCE_PREFIX_UNREST=2): the comparer F72's rule asks before it retires a publisher's snapshots
     * over an entry the cache keeps another copy of (PrefixCache::same_bytes_fn). Called inside insert(), on the step
     * thread under the scheduler's lock, like restore_fn below. */
    /* Not on a two-node pipeline: the other node's layers are not here to compare, so mode 2 retires as mode 1 there. */
    if (ranks_[0]->prefix.unrest_mode() == 2 && cfg_.pp_nodes > 1) {
        RAD_WARN("prefix cache: RADIANCE_PREFIX_UNREST=2 compares the copies on this node only; on a two-node pipeline it "
                 "retires as =1 does");
    } else if (ranks_[0]->prefix.unrest_mode() == 2) {
        ranks_[0]->prefix.same_bytes_fn = [this](const std::vector<int32_t>& a, const std::vector<int32_t>& b,
                                                 int64_t n) { return prefix_same_bytes(a, b, n); };
        RAD_INFO("prefix cache: RADIANCE_PREFIX_UNREST=2 (Qwen loop F79) -- a publisher's snapshots over an entry the cache "
                 "keeps another publisher's copy of are retired only from the first entry whose two copies' bytes differ "
                 "(every rank, every layer of every cached group, compared at the publish)");
    } else if (ranks_[0]->prefix.unrest_mode() == 3) {
        const char* pe = std::getenv("RADIANCE_PREFIX_UNREST3_PCT");
        RAD_INFO("prefix cache: RADIANCE_PREFIX_UNREST=3 (Qwen loop F81, lever UNR3) -- where the cache keeps another "
                 "publisher's copy of an entry a request's snapshots rest on, the request's own copy stays beside it as an "
                 "overlay of those snapshots and a hit resuming one of them adopts it; no snapshot is retired for it, nothing "
                 "is compared; overlays capped at %s %% of the cached pool's entries",
                 pe && *pe ? pe : "10");
    }
    if (const char* re = std::getenv("RADIANCE_FN4_KVS_RIDE"); re && *re && *re != '0') {
        if (kvstream_ride())
            RAD_INFO("kv streaming: RADIANCE_FN4_KVS_RIDE=1 (Qwen loop round 56, Form A step (1), lever RIDE) -- a trunk MIXED "
                     "pass stages only its prefill sequences' blocks; its decode rows resolve and attend on the ring (needs "
                     "fn4 att_bi >= 1: a riding pass the plugin cannot serve so fails its step)");
        else
            RAD_WARN("kv streaming: RADIANCE_FN4_KVS_RIDE=1 needs RADIANCE_FN4_KVS_APART=1 (the ring must stay valid in a "
                     "staged pass): inert");
    }
    if (const int ex = ranks_[0]->prefix.exact())
        RAD_INFO("prefix cache: RADIANCE_PREFIX_EXACT=%d (Qwen loop round 56)%s%s", ex,
                 (ex & 1) ? " -- lever EGN: no snapshot is resumed over an entry indexed again since its owner published "
                            "(evicted under it, re-published with other bytes); insert retires such snapshots" : "",
                 (ex & 2) ? " -- lever KOW: a request fn4 preempt_keep parks keeps its own copies of the entries the cache "
                            "holds another publisher's copy of, and its rejoin stops at an entry indexed again since" : "");
    /* The restore path, installed only when the tiers are on. The scheduler calls it before the
     * admission lookup without knowing about tiers, so it is a callable rather than an include in
     * core/sched.
     *
     * Every rank restores its own shard. Rank 0's TierExec holds the policy: it allocates the
     * blocks and reports the job, and the others follow into the same block ids. A failure only
     * shortens the prefix, so no error is returned. */
    if (ranks_[0]->tierx.enabled()) {
        auto* b = static_cast<PCBinding<PrefixCache>*>(pc_iface_.get());
        /* Called inside Scheduler::step() under its lock, which makes touching the cache and rank
         * 0's manager safe; nothing here may call back into the scheduler. */
        b->restore_fn = [this, b](const Request& req, bool whole_only) -> RestoreResult {
            const uint64_t t0 = rad_mono_ns();
            PrefixCache& pc = ranks_[0]->prefix;
            /* Room is made before anything is planned (PCBinding::restore_plan): a chain the free
             * list cannot hold would otherwise come back only as far as it reaches. One block
             * table serves every rank, so what rank 0's cache gives up is room on every rank. */
            RestoreResult res = RestoreResult::Whole;
            const std::vector<BlockHash> want = b->restore_plan(
                req, cvec_salt_for(req.sp.use_control_vector), whole_only, &res);
            if (want.empty()) return res;
            /* The whole chain in one restore. With 4-token blocks a long conversation is tens of
             * thousands of entries; batched, it is one launch per (group, layer) per staging batch
             * and one copy per run of arena slots instead of a round trip per entry. */
            std::vector<TierJob> jobs;
            jobs.reserve(want.size());
            for (const BlockHash& h : want) {
                TierJob j;
                if (!ranks_[0]->tierx.plan_promote(h, &j)) break;
                jobs.push_back(std::move(j));
            }
            /* A record still in flight ends the chain here, as a short reservation does below. */
            if (jobs.size() < want.size()) res = RestoreResult::Cut;
            if (jobs.empty()) return res;
            std::vector<char> ok(jobs.size(), 1);
            for (auto& r : ranks_) {
                std::vector<char> mine;
                (void)r->tierx.issue_restore(jobs, r->ctx.stream(), &mine);
                for (size_t i = 0; i < ok.size(); ++i) ok[i] = ok[i] && i < mine.size() && mine[i];
            }
            /* Back to rank 0's device: the admission continues by growing rank 0's pool. */
            if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            ranks_[0]->tierx.report_pass(jobs, ok, rad_mono_ns());
            /* Rebind every entry that came back, not only the leading run: the tiers already
             * marked each resident at its new blocks. A job's blocks are one per entry slot. */
            const std::vector<int32_t>& cg = pc.entry_groups();
            for (size_t i = 0; i < jobs.size(); ++i) {
                TierJob& j = jobs[i];
                if (!ok[i]) { res = RestoreResult::Cut; continue; }
                const int rb = pc.rebind(j.key, j.blocks);
                if (rb != RAD_OK) {
                    /* No entry to land in: release the reserved blocks and forget the tier record,
                     * which would otherwise release them later from under their next owner. */
                    ranks_[0]->tierx.quiesce();
                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                        if (j.blocks[k] >= 0) ranks_[0]->kv.release_block(cg[k], j.blocks[k]);
                    ranks_[0]->tiers.forget(j.key);
                }
            }
            ranks_[0]->tiers.note_restore((int64_t)(rad_mono_ns() - t0));
            return res;
        };
        /* An eviction that would lose an entry waits for its copy instead. Called by the prefix
         * cache binding under the scheduler's lock when dropping already-copied entries did not
         * free enough: all waiting copies are landed now, so those entries can leave VRAM. */
        b->flush_fn = [this]() -> bool { return flush_copies(); };
    }
    /* Per-rank card, stream and program. The batch is built once and shared by pointer on the
     * host (spec §1), but its device side is staged per rank: reading another card's staging is a
     * PCIe read and unordered against the copies that fill it (see Set in batch.h). */
    std::vector<BatchBuilder::RankIO> rio;
    rio.reserve(ranks_.size());
    rank_stream_views_.assign(ranks_.size(), {});
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const size_t ng = ranks_[r]->program.kv_groups.size();
        rank_stream_views_[r].resize(ng, nullptr);
        for (size_t g = 0; g < ng; ++g)
            rank_stream_views_[r][g] = ranks_[r]->kv.stream_view((int32_t)g);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto& rk = ranks_[r];
        rio.push_back({ rk->device, rk->ctx.stream(), &rk->program, rk->pools.kv().base(),
                        rank_stream_views_[r].data() });
    }
    if (shape_gen) {
        /* As for the image generator below. */
        std::vector<gen::ShapeDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::ShapeDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        shp_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (video_gen) {
        /* As for the image generator below; the plugin lays out each request's rows. */
        std::vector<gen::VideoDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::VideoDriver>();
        RAD_TRY(d->init(ranks_[0]->program, rad_tools_video_positions(plugins_), gio,
                        rad_tools_video_pack(plugins_), rad_tools_encode_geom(plugins_)));
        vid_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (audio_gen) {
        /* As for the image generator below. */
        std::vector<gen::AudioDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::AudioDriver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        aud_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (generator) {
        /* The generator's driver replaces the scheduler, which is never initialised, so its
         * token-step staging is never allocated. */
        std::vector<gen::Driver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::Driver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        img_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else {
    /* qfn-on-ds lever BGL (RADIANCE_BG_LANE_1M=1, Qwen loop round 24): two lanes on one machine, lane 1 the BG lane */
    if (!pp_on() && LaneSet::bg1m_env()) {
        if (embedding_ || cfg_.kld() || cfg_.calib() || block_drafting() || tree_ || cfg_.draft_coupling) {
            RAD_ERR("RADIANCE_BG_LANE_1M=1 (lever BGL): a text model with a serial drafter or none, not an embedding model, "
                    "the KL / calibration modes, a block drafter, a tree drafter or --draft-coupling");
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.max_seqs < 2) {
            RAD_ERR("RADIANCE_BG_LANE_1M=1 (lever BGL): --max-num-seqs %lld leaves no card for the decode lane",
                    (long long)cfg_.max_seqs);
            return RAD_E_INVAL;
        }
        if (LaneSet::bg1m2_env()) {
            const char* as = std::getenv("RADIANCE_AR_SETS");
            if (!as || std::strcmp(as, "all")) {
                RAD_ERR("RADIANCE_BG_LANE_1M=2 (lever BGL stage 2) needs RADIANCE_AR_SETS=all: a kernel instance holding device "
                        "counters must not be shared by the two Ctx");
                return RAD_E_INVAL;
            }
        }
        n_lanes_ = 2;
        bgl1m_ = true;
        bgl2b_ = LaneSet::bg1m3_env();
        if (bgl2b_) RAD_TRY(bgl2b_setup());
    }
    /* tp8 S5: lane 0 takes its share of the cards before init */
    if ((pp_on() || bgl1m_) && n_lanes_ > 1) sched_.set_lanes(n_lanes_, &lanes_);
    RAD_TRY(sched_.init(ranks_[0]->program, cfg_, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
    /* lever CST: every rank's binding names its translated arrays in the step slab, and the builder starts translating */
    RAD_TRY(kvcst_bind());
    /* tp8 S5: the other lanes' schedulers (engine_lanes.cpp) */
    if ((pp_on() || bgl1m_) && n_lanes_ > 1) RAD_TRY(lanes_init(rio));
    /* qfn hero image: the image's switch values, queued for the first step. After the schedulers' init (Qwen loop round 44, FINDINGS
     * F76): fn4::check refuses the drafter's switches (draft_dcap / draft_dcap_n / ...) until Scheduler::init has registered its drafter
     * (fn4::draft_register, core/sched/scheduler.cpp), so at serve()'s top the hero image R60 stopped on its own draft_dcap 3. */
    if (int r = image_switch_defaults(); r < 0) return r;
    /* tp8 S4: the rings, the second rendezvous and the link's threads. */
    if (pp_on()) {
        if (embedding_ || generator) {
            RAD_ERR("two-node pipeline (tp8 S4): a text model only, not an embedding model or a generator");
            return RAD_E_UNSUPPORTED;
        }
        RAD_TRY(pp_serve_setup());
    }
    /* Lever DL: the scheduler sees the drafter's lend once it was declared (start()). */
    if (dl_declared_)
        sched_.set_lend_view([this](uint64_t* ch) { return draft_lend_state(ch); }, dl_capable_);
    }
    /* The smallest step the prefill stager overlaps. A chunk held back for other work
     * (--busy-prefill-chunk) stays at or above it; below it every routed layer reads its pooled
     * experts synchronously, which costs far more than sharing the step saves. The maximum over
     * ranks, since the step waits for the slowest. */
    {
        int64_t stage_rows = 0;
        for (auto& rk : ranks_)
            if (rk->stager.enabled()) stage_rows = std::max(stage_rows, rk->stager.min_rows());
        sched_.set_stage_rows(stage_rows);
        for (auto& ls : lane_sched_) ls->set_stage_rows(stage_rows);   /* tp8 S5 */
        /* The shortest prompt a span pays for where routed experts are read from host memory: a
         * spanned step runs at the full plan, which lends the expert slab nothing, while every
         * other step runs at the span's shared level and lends it the span's extra rows. On
         * Qwen3.8-Flash-Next at TP2 (two R9700, 12 GiB host pool) the span loses to one-interval
         * steps up to 12K tokens and wins from 18K, hence eight intervals. With every expert on
         * the card there is no such cost and every lone prefill spans. */
        sched_.set_span_min(stage_rows > 0 && arena_span_rows_ > 0
                                ? 8 * std::max<int64_t>(geo_.checkpoint_interval, 0) : 0);
        for (auto& ls : lane_sched_)   /* tp8 S5 */
            ls->set_span_min(stage_rows > 0 && arena_span_rows_ > 0 ? 8 * std::max<int64_t>(geo_.checkpoint_interval, 0)
                                                                     : 0);
    }
    /* Lever TI (ds41-pf2): a plugin serving rad_ckpt_conv_src declares that a snapshot inside a step can be saved whole --
     * its LINEAR states at lever G's tail grid are never read by the chunk a resume starts there, and its CONV window is
     * read back from the step's mapped ids (save_checkpoints). Without it fn4 sched_tail_inner acts as 0. */
    {
        const void* ids = nullptr;
        int ctx = 0;
        ti_capable_ = fn4::ckpt_conv_src(-1, &ids, &ctx) > 0;
        /* qfn-on-ds lever TIP (RADIANCE_FN4_TIP=1): a plugin serving rad_tip_set stages every state row it reads at a piece
         * start from inside the step (straight into the checkpoint slot), the rest (rad_tip_free) as the step leaves them */
        if (const char* tv = std::getenv("RADIANCE_FN4_TIP"); tv && *tv && *tv != '0') {
            std::vector<TipRank> t(ranks_.size());
            bool ok = cfg_.prefix_cache && !ranks_[0]->kv.has_window_snapshot();
            for (size_t i = 0; ok && i < ranks_.size(); ++i) {
                int fg[16];
                const int nf = fn4::tip_free((int)i, fg, 16);
                if (nf < 0) { ok = false; break; }
                t[i].e = this;
                t[i].rank = (int)i;
                t[i].free_groups.assign(fg, fg + nf);
            }
            tip_on_ = ok;
            if (ok) tip_ = std::move(t);
            RAD_INFO("lever TIP (RADIANCE_FN4_TIP): %s", ok
                     ? "on -- lever G's tail snapshot inside the prompt's last step at the start of its last piece, the plugin "
                       "staging each state row between its op's two launches (with sched_tail_grid 2048 + sched_tail_inner 1)"
                     : "NOT served (no plugin serves rad_tip_set on every rank, no prefix cache, or the model snapshots a "
                       "window): lever TI acts as without it");
        }
        /* lever TIP alone (no plugin serving a CONV window's ids): lever TI takes a snapshot inside a step only where TIP
         * stages it, at a piece start; elsewhere it cuts as lever G (a row the plugin refuses would fail the step) */
        const bool tip_pieces = tip_on_ && !ti_capable_;
        ti_capable_ = ti_capable_ || tip_on_;
        sched_.set_tail_inner_pieces(tip_pieces);
        for (auto& ls : lane_sched_) ls->set_tail_inner_pieces(tip_pieces);
        sched_.set_tail_inner_capable(ti_capable_);
        for (auto& ls : lane_sched_) ls->set_tail_inner_capable(ti_capable_);   /* tp8 S5 */
    }

    for (auto& r : ranks_) {
        r->sampler.attach_vocab(vocab_view_.get());
        if (r->bg_ready) r->bg_sampler.attach_vocab(vocab_view_.get());   /* qfn-on-ds lever BGL stage 2 */
    }

    if (const int xs = xstats_open(); xs < 0) return xs;
    (void)missl_open();

    barrier_ = std::make_unique<RankBarrier>(cfg_.tp + 1);
    /* Every rank's Ctx aborts this barrier on a mid-pass fault (Ctx::step_fail/abort_step*):
     * the step thread leaves its join and reports by name (07.12. audit). */
    if (!ranks_.empty()) for (auto& rk : ranks_) rk->cx().set_barrier(barrier_.get());
    stopping_.store(false, std::memory_order_release);
    step_status_.store(RAD_OK, std::memory_order_release);
    loop_status_.store(RAD_OK, std::memory_order_release);
    done_.reserve((size_t)cfg_.max_seqs);

    rank_threads_.clear();
    for (int i = 0; i < cfg_.tp; ++i) rank_threads_.emplace_back([this, i] { rank_loop(i); });
    /* tp8 S4 (robustness 5): a pipeline's follower serves no HTTP, so run_server's handler is not
     * installed there; a stop signal ends its loop and tells the leader (kBye). */
    if (pp_follower()) install_follower_stop_signals();
    std::thread stepper([this] {
        if (gen_) gen_loop();
        else if (pp_follower()) (void)follower_loop();
        else step_loop();
    });

    if (cfg_.kld() || cfg_.calib() || pp_follower()) {
        print_startup_report(RAD_OK);
        startup_watch_.reset();
    }
    /* A pipeline's follower serves only the leader: no HTTP, no requests; it runs until the leader
     * stops or the link fails (follower_loop). */
    int s = pp_follower() ? RAD_OK : cfg_.kld() ? run_kld() : cfg_.calib() ? run_calib() : run_server();
    if (pp_follower() && stepper.joinable()) stepper.join();
    startup_watch_.reset();

    /* Stop the step loop before the server's storage is destroyed: Request::sink points into it,
     * and an unfinished request still writes there (server.h). */
    stopping_.store(true, std::memory_order_release);
    barrier_->abort();
    if (stepper.joinable()) stepper.join();
    for (auto& t : rank_threads_) if (t.joinable()) t.join();
    rank_threads_.clear();
    pp_close(pp_follower() ? "the follower is stopping" : "the leader is stopping");
    missl_close();
    xstats_close();
    /* A step-loop error takes precedence over the transport's status. */
    const int ls = loop_status_.load(std::memory_order_acquire);
    return ls < 0 ? ls : s;
}

/* The state slots a sequence owns, one per KV group, -1 where the group is not stateful. Read from
 * rank 0 and applied to every rank: only rank 0's KVManager tracks sequences (kv_iface_), and
 * every rank's pool has identical geometry, so a slot index means the same offset everywhere. */
bool Engine::state_slots_of(uint64_t seq, std::vector<int32_t>* out) const {
    const KVManager& kv = ranks_[0]->kv;
    out->assign((size_t)kv.n_groups(), -1);
    bool any = false;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->stateful()) continue;
        const int32_t s = kv.state_slot(seq, g);
        if (s < 0) return false;      /* the sequence is gone, or holds no state to copy */
        (*out)[(size_t)g] = s;
        any = true;
    }
    /* A window snapshot is a snapshot with no state slots (KVManager::has_window_snapshot). */
    return any || (kv.has_window_snapshot() && kv.has_sequence(seq));
}

/* ------------------------------------------------------------------ the HTTP frontend */
/* The control vector, for /stats and /server_info. `available` is
 * what a client should test before sending the field: without a loaded vector a request that asks
 * for it is refused, so a UI can hide the control rather than offer a switch that fails. */
std::string Engine::cvec_json() const {
    nlohmann::ordered_json o;
    o["available"] = cvec_.loaded();
    o["default"]   = cvec_default_.load();
    if (cvec_.loaded()) {
        /* The family the file was validated against, not a label the UI supplies: this is the same
         * `meta_.arch_id` the loader compared against the file's own model_hint. */
        o["arch"]    = meta_.arch_id ? meta_.arch_id : "";
        o["first"]   = cvec_.first;
        o["last"]    = cvec_.last;
        o["n_embd"]  = cvec_.n_embd;
        o["n_layers"] = cvec_.n_layers;
        o["scale"]   = cvec_.user_scale;
        o["file"]    = cvec_.path;
        o["mode"]    = "project";
    }
    return o.dump();
}

/* The engine's part of /server_info: model, cards, KV, drafting and wire, for a running process.
 * The server holds only interfaces, so the engine renders this object and the server splices it in
 * verbatim. */
std::string Engine::engine_info() const {
    nlohmann::ordered_json e;
    e["arch"]        = meta_.arch_id ? meta_.arch_id : "";
    e["quant"]       = meta_.quant ? meta_.quant : "";
    e["n_layers"]    = meta_.n_layers;
    e["n_embd"]      = meta_.n_embd;
    e["n_vocab"]     = meta_.n_vocab;
    e["n_ctx_train"] = meta_.n_ctx_train;
    e["container"]   = cfg_.model;

    e["tensor_parallel"]        = cfg_.tp;
    e["tp_wire"]                = cfg_.tp > 1 ? (cfg_.tp_wire_exact ? "exact" : "wht6") : "n/a";
    e["tp_wire_min_kb"]         = cfg_.tp_wire_exact ? 0 : cfg_.tp_wire_min_kb;
    e["attn_prefill_fp8"]       = attn_prefill_fp8_name(cfg_.attn_prefill_fp8);
    e["tp_attn_split"]          = cfg_.tp_attn_rows ? "rows" : "heads";
    e["weight_prefetch"]        = cfg_.weight_prefetch;
    e["max_num_batched_tokens"] = cfg_.max_tok;
    e["placement"]              = cfg_.placement;
    /* Each lookup table's requested and resolved placement. */
    e["embedding_placement"]    = { { "asked", table_placement_name(cfg_.embedding_placement) },
                                    { "resolved", table_placement_name(cfg_.embedding_resolved) } };
    e["ngram_placement"]        = { { "asked", table_placement_name(cfg_.ngram_placement) },
                                    { "resolved", table_placement_name(cfg_.ngram_resolved) } };
    e["vision_tower_placement"] = { { "asked", table_placement_name(cfg_.tower_placement) },
                                    { "resolved", table_placement_name(cfg_.tower_resolved) } };
    e["prefix_cache"]           = cfg_.prefix_cache;
    e["control_vector"]         = nlohmann::ordered_json::parse(cvec_json());
    e["checkpoint_slots"]       = cfg_.checkpoint_slots;
    e["deterministic"]          = cfg_.deterministic;

    nlohmann::ordered_json devs = nlohmann::ordered_json::array();
    for (const auto& r : ranks_) {
        RadDeviceProps p{};
        if (rad_dev_props(r->device, &p) < 0) continue;
        nlohmann::ordered_json d;
        d["rank"]       = r->index;
        d["device"]     = r->device;
        d["name"]       = p.name;
        d["arch"]       = p.arch;
        d["vram_bytes"] = p.vram_bytes;
        d["vram_free"]  = p.vram_free;
        devs.push_back(std::move(d));
    }
    e["devices"] = std::move(devs);

    /* Rank 0's; every rank declares the same graph (see the miss report in
     * engine_bringup.cpp). */
    const Program& p0 = ranks_[0]->program;
    e["ops"]     = (int64_t)p0.ops.size() - 1;
    e["weights"] = (int64_t)p0.weights.size() - 1;

    nlohmann::ordered_json kvs = nlohmann::ordered_json::array();
    const KVManager& kv = ranks_[0]->kv;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* pl = kv.plan(g);
        /* Skip group 0, the sentinel that makes handle 0 mean "none". */
        if (!pl || pl->name.empty() || pl->n_layers <= 0) continue;
        nlohmann::ordered_json k;
        k["name"]     = pl->name;
        k["kind"]     = bld_kv_kind_name(pl->kind);
        k["n_layers"] = pl->n_layers;
        k["bytes"]    = pl->pool_bytes;
        if (pl->paged()) {
            k["block_size"] = pl->block_size;
            k["blocks"]     = pl->n_blocks;
            k["tokens"]     = pl->n_blocks * pl->block_size;
        } else {
            k["states"] = pl->n_seq_states();
        }
        kvs.push_back(std::move(k));
    }
    e["kv_groups"] = std::move(kvs);

    nlohmann::ordered_json sp;
    if (drafter_.kind == RAD_DRAFT_NONE) {
        sp["enabled"] = false;
    } else {
        sp["enabled"] = true;
        sp["drafter"] = drafter_name_;
        sp["kind"]    = drafter_.kind == RAD_DRAFT_BLOCK ? "block" : "serial";
        sp["depth"]   = drafter_.depth;
    }
    e["speculation"] = std::move(sp);
    /* --expert-stats: where the counts are, for a client that reads them. */
    if (xstats_) e["expert_stats"] = { { "file", xstats_->path() }, { "interval_s", 30 } };
    return e.dump();
}

/* ------------------------------------------------------------------ a clean stop
 *
 * SIGINT and SIGTERM are handled so `~Engine` runs: --profile-ops prints its table, the placement
 * summary prints, and in-flight requests drain instead of being cut.
 *
 * The handler only stores to a lock-free atomic; a watcher thread does the work, because
 * `Server::stop` takes locks and joins threads, which is not async-signal-safe. A second signal
 * gets the default disposition, so the operator can still force an immediate kill.
 */
namespace {
std::atomic<bool> g_signalled{false};
void on_signal(int) { g_signalled.store(true, std::memory_order_relaxed); }
/* tp8 S4: the same handler on a pipeline's follower (Engine::follower_loop polls it). */
void install_follower_stop_signals() {
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}
}  /* namespace */
bool Engine::pp_stop_requested() const { return g_signalled.load(std::memory_order_relaxed); }
namespace {

/* ================================================================== sampling defaults */
/* The sampler for a request that sends no sampler settings. Parsing and range checks live in
 * core/gen_config.h; this is the precedence order and the container lookup:
 *
 *   --temp / --top-k / --top-p / --min-p    an operator overriding, field by field, and last
 *   --generation-config PATH                a generation_config.json named outright
 *   <model>.generation.json                 one placed beside the container
 *   the model's `generation.*` metadata     generation_config.json, as the container or the
 *                                          checkpoint carries it
 *   SamplingParams' own defaults            the untruncated floor
 *
 * The flags override field by field. Of the file sources, the first that states anything is used
 * whole, never blended with a lower one.
 *
 * `stated` and `source`, when given, receive what the source in force read and its name ("" for
 * none), which gen_sampling_sources turns into a reason per field. */
SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated = nullptr,
                                         std::string* source = nullptr) {
    GenSampling g;
    std::string src;

    if (!cfg.generation_config.empty() &&
        gen_sampling_from_file(cfg.generation_config, /*required=*/true, &g))
        src = cfg.generation_config;

    if (!g.any()) {
        const std::string side = gen_sidecar_path(cfg.model);
        if (gen_sampling_from_file(side, /*required=*/false, &g)) src = side;
    }
    if (!g.any()) {
        auto get = [&meta](const char* field) {
            return rad_meta_gets(&meta, (std::string("generation.") + field).c_str(), nullptr);
        };
        if (gen_sampling_from_kv(get, &g)) src = container ? "the container" : "the checkpoint";
    }

    SamplingParams sp = g.onto(SamplingParams{});

    std::string over;
    if (cfg.sample_temp  >= 0.0f) { sp.temp  = cfg.sample_temp;  over += " --temp"; }
    if (cfg.sample_top_p >= 0.0f) { sp.top_p = cfg.sample_top_p; over += " --top-p"; }
    if (cfg.sample_min_p >= 0.0f) { sp.min_p = cfg.sample_min_p; over += " --min-p"; }
    if (cfg.sample_top_k >= 0)    { sp.top_k = cfg.sample_top_k; over += " --top-k"; }

    /* The remaining fields have no file source (generation_config.json supplies only the four
     * above): SamplingParams' defaults unless a flag sets them; request_overrides() logs those. */
    if (cfg.sample_typical_p)          sp.typical_p          = *cfg.sample_typical_p;
    if (cfg.sample_rep_penalty)        sp.rep_penalty        = *cfg.sample_rep_penalty;
    if (cfg.sample_pres_penalty)       sp.pres_penalty       = *cfg.sample_pres_penalty;
    if (cfg.sample_freq_penalty)       sp.freq_penalty       = *cfg.sample_freq_penalty;
    if (cfg.sample_penalty_last_n)     sp.penalty_last_n     = *cfg.sample_penalty_last_n;
    if (cfg.sample_dry_multiplier)     sp.dry_multiplier     = *cfg.sample_dry_multiplier;
    if (cfg.sample_dry_base)           sp.dry_base           = *cfg.sample_dry_base;
    if (cfg.sample_dry_allowed_length) sp.dry_allowed_length = *cfg.sample_dry_allowed_length;
    if (cfg.sample_dry_penalty_last_n) sp.dry_penalty_last_n = *cfg.sample_dry_penalty_last_n;
    if (cfg.sample_dry_seq_breakers)   sp.dry_seq_breakers   = *cfg.sample_dry_seq_breakers;
    if (cfg.sample_xtc_probability)    sp.xtc_probability    = *cfg.sample_xtc_probability;
    if (cfg.sample_xtc_threshold)      sp.xtc_threshold      = *cfg.sample_xtc_threshold;

    const std::string from = src.empty() ? (over.empty() ? "nothing stated it" : "the command line")
                                         : src;
    if (stated) *stated = g;
    if (source) *source = src;
    RAD_INFO("sampling defaults for requests that send none: %s (from %s%s%s)",
             GenSampling::describe(sp).c_str(), from.c_str(),
             over.empty() || src.empty() ? "" : ", overridden by", over.c_str());
    if (src.empty() && over.empty())
        RAD_WARN("this checkpoint states no sampling of its own and none was given, so a request "
                 "that sends no sampler fields is served with the whole vocabulary live at "
                 "temperature 1 -- which ends a reply early often enough to notice. Pass "
                 "--generation-config, or put the checkpoint's generation_config.json beside the "
                 "container as %s.", gen_sidecar_path(cfg.model).c_str());
    return sp;
}

/* "presence_penalty 1.5, max_tokens auto, ...": every request default or bound the command line
 * changed, in the request's field names; "" if none. Excludes the four fields
 * resolve_sampling_defaults reports. */
std::string request_overrides(const Config& c) {
    std::string out;
    auto add = [&out](const std::string& s) { out += (out.empty() ? "" : ", ") + s; };
    char b[64];
    auto f = [&](const char* k, const std::optional<float>& v) {
        if (v) { snprintf(b, sizeof b, "%s %g", k, (double)*v); add(b); }
    };
    auto i = [&](const char* k, const std::optional<int>& v) {
        if (v) add(std::string(k) + " " + std::to_string(*v));
    };
    f("typical_p", c.sample_typical_p);
    f("presence_penalty", c.sample_pres_penalty);
    f("frequency_penalty", c.sample_freq_penalty);
    f("repetition_penalty", c.sample_rep_penalty);
    i("repeat_last_n", c.sample_penalty_last_n);
    f("dry_multiplier", c.sample_dry_multiplier);
    f("dry_base", c.sample_dry_base);
    i("dry_allowed_length", c.sample_dry_allowed_length);
    i("dry_penalty_last_n", c.sample_dry_penalty_last_n);
    if (c.sample_dry_seq_breakers)
        add("dry_sequence_breakers " + std::to_string(c.sample_dry_seq_breakers->size()) +
            " strings");
    f("xtc_probability", c.sample_xtc_probability);
    f("xtc_threshold", c.sample_xtc_threshold);
    if (c.default_max_tokens == 0) add("max_tokens auto");
    else if (c.default_max_tokens > 0) add("max_tokens " + std::to_string(c.default_max_tokens));
    if (c.max_tokens_cap > 0) add("max_tokens capped at " + std::to_string(c.max_tokens_cap));
    if (c.max_n > 0) add("n up to " + std::to_string(c.max_n));
    if (c.max_stop_strings != 64 || c.max_stop_bytes != 4096)
        add("stop up to " + std::to_string(c.max_stop_strings) + " strings of " +
            std::to_string(c.max_stop_bytes) + " bytes");
    for (const auto& [k, v] : c.chat_template_kwargs) add("template " + k + "=" + v);
    if (c.reasoning_format != "auto") add("reasoning_format " + c.reasoning_format);
    if (c.thinking_token_budget >= 0)
        add("thinking_token_budget " + std::to_string(c.thinking_token_budget));
    return out;
}
}  /* namespace */
/* The HTTP server over the engine. `/v1/completions`, `/v1/chat/completions`, `/v1/models`,
 * `/metrics` and `/health` are live. `/v1/embeddings` answers 501 unless the program is an
 * embedding program, and so do image, video and audio content parts unless the program declared an
 * encoder that accepts them (MEDIA, below). The chat endpoint answers 501 only when the model has
 * no chat template: a guessed template is a guessed prompt format. With one, the template's
 * grammar and lazy triggers reach the sampler and its derived reply parser comes back through
 * IChatTemplate::apply. */
int Engine::run_server() {
    /* The rank-0 sampler lets admission refuse, by name, a request whose sampling stage has no
     * kernel (IScheduler::admit). The tiers are passed even when they move nothing, because they
     * hold the session table the sessions view reads. */
    server::SchedulerBridge sched_bridge(&sched_, ranks_.empty() ? nullptr : &ranks_[0]->sampler,
                                        ranks_.empty() ? nullptr : &ranks_[0]->tiers);
    /* tp8 S5: a pipeline leader with lanes routes requests over them (core/sched/lanes.h) */
    if (!lane_sched_.empty()) sched_bridge.set_lanes(&lanes_);
    server::TokenizerBridge tok_bridge(vocab_);
    server::ChatTemplateBridge chat_bridge;
    server::GrammarBridge grammar_bridge(vocab_view_.get());

    /* One snapshot function feeds both the live view (spec §16) and the web dashboard, so they
     * cannot disagree. It runs on the drawing thread and must not slow the engine: it reads the
     * scheduler's published copy (Scheduler::publish), the driver's VRAM counter, and rank 0's
     * plan, immutable after start().
     *
     * The cards' fixed facts are read once here, before serving: rad_dev_props enters the device
     * runtime (properties, device switch, free-memory query, peer walk) and also opens the counter
     * dev_vram_used reads. */
    std::vector<server::CardStat> card_facts;
    for (const auto& r : ranks_) {
        RadDeviceProps pr{};
        if (rad_dev_props(r->device, &pr) < 0) continue;
        server::CardStat c;
        c.index      = r->device;
        c.name       = pr.name;
        c.vram_total = pr.vram_bytes;
        card_facts.push_back(std::move(c));
    }
    server::LiveView::Source snap = [this, &sched_bridge, card_facts](server::LiveSnapshot& s) {
        server::snapshot_from(sched_bridge.metrics(), &s);
        s.model = meta_.name && *meta_.name ? meta_.name : "radiance";

        s.cards.clear();
        for (const server::CardStat& f : card_facts) {
            /* vram_used is sampled per call. A card whose counter cannot be read is left out.
             * Utilisation, power and temperature stay 0 ("not sampled"): the device layer does
             * not expose them. */
            int64_t used = 0;
            if (dev_vram_used(f.index, &used) != RAD_OK) continue;
            server::CardStat c = f;
            c.vram_used = used;
            s.cards.push_back(std::move(c));
        }

        /* The expert plane from rank 0's placement plan; empty for a dense model, and the
         * renderers then omit the panel. */
        s.experts = server::ExpertPlane{};
        if (!ranks_.empty()) {
            const Plan& p = ranks_[0]->plan;
            /* Read once for both the expert and link halves of the panel, so they agree. */
            const MoverStats ms = ranks_[0]->mover.stats();
            int32_t n_layer = 0, n_expert = 0;
            for (const MoveUnit& mu : p.units)
                if (mu.expert >= 0) {
                    n_layer  = std::max(n_layer,  mu.layer + 1);
                    n_expert = std::max(n_expert, mu.expert + 1);
                }
            if (n_layer > 0 && n_expert > 0) {
                s.experts.n_layers  = n_layer;
                s.experts.n_experts = n_expert;
                s.experts.tier.assign((size_t)n_layer * (size_t)n_expert, (uint8_t)Tier::VRAM);
                /* The live tier when the heat engine runs, else the plan's (where a unit started).
                 * tier_published is the HTTP-readable mirror HeatEngine::set_tier keeps; reading
                 * the dispatch thread's own tier_ here would be a data race. */
                const HeatEngine& heat = ranks_[0]->heat;
                const bool live_tier = heat.enabled();
                s.experts.heat_enabled = live_tier;
                s.experts.layer_units.assign((size_t)n_layer, 0);
                s.experts.layer_resident.assign((size_t)n_layer, 0);
                for (size_t u = 0; u < p.units.size(); ++u) {
                    const MoveUnit& mu = p.units[u];
                    if (mu.expert < 0 || mu.layer < 0) continue;
                    const Tier t = live_tier ? heat.tier_published((int32_t)u) : mu.tier;
                    s.experts.tier[(size_t)mu.layer * (size_t)n_expert + (size_t)mu.expert]
                        = (uint8_t)t;
                    /* Count residency over units, not plane cells: the plane is a rectangle a
                     * model need not fill (a draft head's expert count can differ), and empty
                     * cells default to VRAM. */
                    const int ti = (int)t >= 0 && (int)t < kTierCount ? (int)t : (int)Tier::SSD;
                    s.experts.units[ti]++;
                    s.experts.bytes[ti] += mu.bytes;
                    s.experts.n_units++;
                    s.experts.total_bytes += mu.bytes;
                    if (mu.movable) s.experts.movable++;
                    s.experts.layer_units[(size_t)mu.layer]++;
                    if (t == Tier::VRAM) s.experts.layer_resident[(size_t)mu.layer]++;
                }
                s.experts.promotions   = (int64_t)ms.promotions;
                s.experts.demotions    = (int64_t)ms.demotions;
                s.experts.no_record    = (int64_t)ms.no_record;
                s.experts.starved_slab = (int64_t)ms.starved_slab;
                s.experts.starved_pool = (int64_t)ms.starved_pool;
                s.experts.quarantined  = (int64_t)ms.quarantined;
                s.experts.stage_layers   = (int64_t)ms.stage_layers;
                s.experts.staged_units   = (int64_t)ms.staged_units;
                s.experts.staged_bytes   = (int64_t)ms.staged_bytes;
                s.experts.stage_overflow = (int64_t)ms.stage_overflow;
                s.experts.stage_copies   = (int64_t)ms.stage_copies;
                s.experts.flex_bytes    = ranks_[0]->mover.flex_used_bytes();
                s.experts.flex_capacity = ranks_[0]->mover.flex_offered_bytes();
                /* The heat engine's decision counts (the mover counts bytes): dispatches that
                 * proposed nothing and why, and whether a promotion was a first (investment) or a
                 * readmit of a just-demoted unit (pure loss). */
                const HeatStats hs = heat.stats();
                s.experts.dispatches        = (int64_t)hs.dispatches;
                s.experts.refused           = (int64_t)hs.refused;
                s.experts.no_candidate      = (int64_t)hs.no_candidate;
                s.experts.distinct_promoted = (int64_t)hs.distinct_promoted;
                s.experts.readmits          = (int64_t)hs.readmits;
                /* The routed hit rate: residency describes the plan, this describes the traffic. */
                s.experts.routed            = (int64_t)hs.routed;
                s.experts.routed_resident   = (int64_t)hs.routed_resident;

                /* Every rank's own (ranks[]): the published tiers and the heat engine's counters, as for rank 0
                 * above, and the drafter's lent trunk units (an atomic). */
                const int32_t n_trunk = meta_.n_layers > 0 ? (int32_t)meta_.n_layers : n_layer;
                for (const auto& rk : ranks_) {
                    server::ExpertPlane::Rank er;
                    er.rank = rk->index;
                    const HeatEngine& rh = rk->heat;
                    const bool rlive = rh.enabled();
                    const Plan& rp = rk->plan;
                    for (size_t u = 0; u < rp.units.size(); ++u) {
                        const MoveUnit& mu = rp.units[u];
                        if (mu.expert < 0 || mu.layer < 0) continue;
                        const Tier t = rlive ? rh.tier_published((int32_t)u) : mu.tier;
                        if (t == Tier::VRAM) {
                            ++er.vram_units;
                            if (mu.layer < n_trunk) ++er.trunk_vram_units; else ++er.draft_vram_units;
                        } else if (t == Tier::HostPinned) {
                            ++er.pinned_units;
                        } else {
                            ++er.other_units;
                        }
                    }
                    const HeatStats rs = rh.stats();
                    er.routed           = (int64_t)rs.routed;
                    er.routed_resident  = (int64_t)rs.routed_resident;
                    er.stream_bytes     = (int64_t)rs.stream_bytes;
                    er.draft_lent_units = rk->mover.draft_lent_units();
                    er.flex_bytes       = rk->mover.flex_used_bytes();
                    /* ds41-lf: the slot classes' hits / misses and each lender's slots (relaxed counters). */
                    if (rlive) {
                        er.slots = true;
                        const SlotStats ss = rh.slot_stats();
                        for (int c = 0; c < kSlotClasses && c < server::ExpertPlane::Rank::kClasses; ++c) {
                            er.slot_hit[c]  = (int64_t)ss.hit[c];
                            er.slot_miss[c] = (int64_t)ss.miss[c];
                        }
                        const LentStats ls = rk->mover.lent_stats();
                        for (int k = 0; k < LentStats::kN && k < server::ExpertPlane::Rank::kLenders; ++k) {
                            er.lent_covered[k]      = ls.covered[k];
                            er.lent_held[k]         = ls.held[k];
                            er.lent_fills[k]        = (int64_t)ls.fills[k];
                            er.lent_fills_lf[k]     = (int64_t)ls.fills_lf[k];
                            er.lent_fills_hot[k]    = (int64_t)ls.fills_hot[k];
                            er.lent_drop_victim[k]  = (int64_t)ls.drop_victim[k];
                            er.lent_drop_reserve[k] = (int64_t)ls.drop_reserve[k];
                            er.lent_drop_recall[k]  = (int64_t)ls.drop_recall[k];
                        }
                        er.place_lf = lf_on_.load(std::memory_order_relaxed);
                        /* ds41-swl: each rank's own SWL / L2 state and its heat promotions into lent slots */
                        er.place_swl = rk->mover.swap_lent() ? 1 : 0;
                        er.heat_min_gain_x100 = (int)rh.min_gain_x100();
                        er.heat_hyst_x100 = (int)rh.hysteresis_x100();
                        for (int k = 0; k < LentStats::kN && k < server::ExpertPlane::Rank::kLenders; ++k)
                            er.lent_swaps[k] = (int64_t)ls.swaps[k];
                    }
                    s.experts.ranks.push_back(er);
                }
            }

            /* The link panel. All-reduce counts come from rank 0 only: the ranks are symmetric,
             * so summing would double them. Moves and streamed experts are summed over ranks:
             * each rank moves its own shard over its own link. `world` lets a reader recover the
             * per-card figure to compare against one link's ceiling. */
            s.passes.present = true;
            for (const auto& rk : ranks_) {
                const Ctx::PassCounts pc = rk->ctx.pass_counts();
                s.passes.played         += pc.played;
                s.passes.recorded       += pc.recorded;
                s.passes.audited        += pc.audited;
                s.passes.issued_unkeyed += pc.issued_unkeyed;
                s.passes.issued_refused += pc.issued_refused;
                s.passes.issued_first   += pc.issued_first;
                s.passes.dispatched     += pc.dispatched;
                s.passes.unordered      += pc.unordered;
            }

            s.link.present        = true;
            s.link.world          = (int)ranks_.size();
            s.link.ar_calls       = ranks_[0]->ctx.ar_calls();
            s.link.ar_bytes       = ranks_[0]->ctx.ar_bytes();
            s.link.h2d_bytes = s.link.d2h_bytes = s.link.ssd_reads = 0;
            s.link.ssd_bytes = s.link.prefetched = s.link.prefetch_bytes = 0;
            s.link.stream_bytes = s.link.staged_bytes = 0;
            s.link.ssd_staging_bytes = s.link.ssd_promoted_bytes = 0;
            s.link.ssd_deposits = s.link.ssd_deposit_bytes = 0;
            s.link.pool_evictions = 0;
            s.link.kv_stream_bytes = 0;
            s.link.kv_streaming = cfg_.kv_resident > 0;   /* zeroed here if the arch refused it */
            /* The ring's depth, not the flag: KVStreamStats::resident_blocks sums the device pool
             * of every group that really runs a window under its context, so this is zero when
             * --kv-resident was asked for and nothing streams anyway. */
            s.link.kv_stream_active = ranks_[0]->kv.stream_stats().resident_blocks > 0;
            for (const auto& rk : ranks_) {
                const MoverStats rms = rk->mover.stats();
                s.link.h2d_bytes      += (int64_t)rms.h2d_bytes;
                s.link.d2h_bytes      += (int64_t)rms.d2h_bytes;
                s.link.ssd_reads      += (int64_t)rms.ssd_reads;
                s.link.ssd_bytes      += (int64_t)rms.ssd_bytes;
                s.link.ssd_staging_bytes += (int64_t)rms.ssd_staging_bytes;
                s.link.ssd_promoted_bytes += (int64_t)rms.ssd_promoted_bytes;
                s.link.ssd_deposits    += (int64_t)rms.ssd_deposits;
                s.link.ssd_deposit_bytes += (int64_t)rms.ssd_deposit_bytes;
                s.link.pool_evictions   += (int64_t)rms.pool_evictions;
                s.link.prefetched     += (int64_t)rms.prefetched;
                s.link.prefetch_bytes += (int64_t)rms.prefetch_bytes;
                s.link.staged_bytes   += (int64_t)rms.staged_bytes;
                if (rk->heat.enabled()) s.link.stream_bytes += (int64_t)rk->heat.stats().stream_bytes;
            }
            /* KV streaming: only rank 0's resolve counters are read -- every rank sees the same
             * misses by design -- so the figure takes the world factor to reach all cards, the
             * way the summed move rows sit there. The counters ride the step's ctl read; nothing
             * here costs a step. */
            if (s.link.kv_streaming)
                s.link.kv_stream_bytes =
                    (int64_t)ranks_[0]->kv.stream_stats().bytes_in * (int64_t)ranks_.size();
        }
    };

    server::Deps d{};
    d.sched = &sched_bridge;
    d.tok   = &tok_bridge;
    d.grammar = &grammar_bridge;
    d.live  = snap;
    d.stuck_ms = [] { return dev_stuck_ms(); };
    /* The control vector, when one was found. The admin endpoint flips the
     * default through this; nothing rebuilds a graph, so a toggle takes effect on the next request
     * and leaves the running ones alone. */
    if (cvec_.loaded()) {
        d.control_vector.available  = [this] { return cvec_loaded(); };
        d.control_vector.get_default = [this] { return cvec_default_on(); };
        d.control_vector.set_default = [this](bool on) { set_cvec_default(on); };
        d.control_vector.json        = [this] { return cvec_json(); };
    }

    /* An embedding model serves /v1/embeddings and no chat. Its named prompts are the checkpoint's
     * sentence-transformers configuration (`sentence_transformers.prompts.*`); a `messages` input
     * renders through its chat template. */
    struct EmbedInfo final : server::IEmbedder {
        int64_t d = 0, n = 0;
        const RadModelMeta* meta = nullptr;
        server::IChatTemplate* tpl = nullptr;
        int64_t dim() const override { return d; }
        int64_t max_input() const override { return n; }
        bool prompt(const std::string& name, std::string* text) const override {
            const std::string key = "sentence_transformers.prompts." + name;
            const char* v = rad_meta_gets(meta, key.c_str(), nullptr);
            if (!v) return false;
            *text = v;
            return true;
        }
        std::string default_prompt() const override {
            const char* v = rad_meta_gets(meta, "sentence_transformers.default_prompt_name", "");
            return v ? std::string(v) : std::string();
        }
        server::IChatTemplate* message_template() const override { return tpl; }
        const RadModelMeta* metadata() const override { return meta; }
    } embed_info;
    embed_info.d = pooled_dim_;
    embed_info.n = cfg_.max_tok;
    embed_info.meta = &meta_;
    if (embedding_) d.embed = &embed_info;
    std::string embed_why;
    const int embed_rc = server::check_embedding_template(
        d.embed, !cfg_.override_chat_template.empty(), &embed_why);
    if (embed_rc < 0) {
        RAD_ERR("%s", embed_why.c_str());
        return embed_rc;
    }

    /* The template loader warns on its own about a missing or broken template; this only decides
     * whether the chat endpoint exists. The reply format is the architecture plugin's when it
     * declares one, else derived from the template. */
    const RadChatFormat* declared_format = rad_tools_chat_format(plugins_, meta_);
    /* An image model's template is its conditioning network's; nothing is served as chat. */
    const bool have_tpl = !gen_ && vocab_ && !vocab_->chat_template().empty() &&
                          chat_bridge.init(*vocab_, declared_format, plugins_.arch_plugin) >= 0 &&
                          chat_bridge.ready();
    if (embedding_) {
        /* No chat endpoint: the model's template, when it has one, renders a `messages` input. */
        if (have_tpl) embed_info.tpl = &chat_bridge;
    } else if (have_tpl) {
        d.chat = &chat_bridge;
    } else if (!gen_) {
        RAD_WARN("no chat template in this container; /v1/chat/completions will answer 501 and "
                 "/v1/completions is the endpoint to use");
    }

    server::ServerOptions o{};
    o.embedding_model = embedding_;
    o.image_model = img_gen_ != nullptr;
    o.audio_model = aud_gen_ != nullptr;
    o.video_model = vid_gen_ != nullptr;
    o.shape_model = shp_gen_ != nullptr;
    o.decision_type = rad_meta_gets(&meta_, "decision.type", "");
    /* clef's learned scalars, which the server applies to what the head returns (server/clef.h);
     * rad-convert writes them beside decision.type. */
    if (o.decision_type == "clef") {
        const char* const keys[3] = { "decision.clef.prior_logit_scale",
                                      "decision.clef.joint_logit_scale",
                                      "decision.clef.residual_gate" };
        o.clef_scalars = true;
        for (const char* k : keys) o.clef_scalars = o.clef_scalars && rad_meta_gets(&meta_, k, nullptr);
        o.clef_prior_logit_scale = rad_meta_getf(&meta_, keys[0], 0.0);
        o.clef_joint_logit_scale = rad_meta_getf(&meta_, keys[1], 0.0);
        o.clef_residual_gate     = rad_meta_getf(&meta_, keys[2], 0.0);
    }
    /* Laya's sequence lengths, special tokens and fitted temperatures, which the server builds
     * and reads each question with (server/laya.h); rad-convert writes them from the checkpoint's
     * rl_agent_config.json and tokenizer/. */
    /* Mica's calibration: one temperature, and a bias on a noul's true logit (server/mica.h). */
    if (o.decision_type == "mica") {
        o.mica.temperature     = rad_meta_getf(&meta_, "decision.mica.temperature", 1.0);
        o.mica.noul_logit_bias = rad_meta_getf(&meta_, "decision.mica.noul_logit_bias", 0.0);
    }
    if (o.decision_type == "laya") {
        server::LayaSettings& l = o.laya;
        l.max_len      = rad_meta_geti(&meta_, "decision.laya.max_len", 0);
        l.head_max_len = rad_meta_geti(&meta_, "decision.laya.head_max_len", 0);
        l.cls  = (int32_t)rad_meta_geti(&meta_, "decision.laya.cls", -1);
        l.sep  = (int32_t)rad_meta_geti(&meta_, "decision.laya.sep", -1);
        l.mask = (int32_t)rad_meta_geti(&meta_, "decision.laya.mask", -1);
        l.mask_token = rad_meta_gets(&meta_, "decision.laya.mask_token", "");
        std::sscanf(rad_meta_gets(&meta_, "decision.laya.temperature", "1 1 1"), "%lf %lf %lf",
                    &l.temperature[0], &l.temperature[1], &l.temperature[2]);
        const std::string tbo = "decision.laya.temperature_by_options.";
        for (int i = 0; i < meta_.n_kv; ++i)
            if (std::strncmp(meta_.kv_key[i], tbo.c_str(), tbo.size()) == 0)
                l.temperature_by_options[meta_.kv_key[i] + tbo.size()] = std::strtod(meta_.kv_val[i], nullptr);
    }
    o.plugin_words = ranks_.empty() ? 0 : ranks_[0]->program.plugin_words;
    o.model_id = !cfg_.served_model_name.empty() ? cfg_.served_model_name
               : meta_.name && *meta_.name       ? meta_.name : "radiance";
    o.host     = cfg_.host;
    o.port     = cfg_.port;
    o.api_key  = cfg_.api_key;
    o.local_hosts = cfg_.allow_hosts;
    o.trusted_proxies = cfg_.trusted_proxies;
    o.max_seqs = cfg_.max_seqs;
    /* `n` fans one request out over the batch, so the default scales with --max-num-seqs; the
     * floor of 8 keeps a small batch from refusing what it would queue. */
    o.max_n    = cfg_.max_n > 0 ? (int)cfg_.max_n : (int)std::max<int64_t>(o.max_n, cfg_.max_seqs);
    if (cfg_.max_n <= 0)
        decide("--max-n", std::to_string(o.max_n), "the larger of 8 and --max-num-seqs");
    o.max_ctx  = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    o.model_path = cfg_.model;
    o.default_reasoning_effort = cfg_.reasoning_effort;
    o.reasoning_effort_map = cfg_.reasoning_effort_map;
    o.default_thinking_budget = cfg_.thinking_token_budget;
    if (!gen_) {
        /* The four sampler defaults a file can state: the served value and, per field, its
         * source. A generator samples by its own rules and serves no text requests. */
        GenSampling stated;
        std::string src;
        o.default_sampling =
            resolve_sampling_defaults(meta_, file_ != nullptr, cfg_, &stated, &src);
        for (const GenFieldSource& f : gen_sampling_sources(stated, src, o.default_sampling, cfg_))
            decide(f.flag, f.value, f.why);
    }
    if (cfg_.served_model_name.empty())
        decide("--served-model-name", o.model_id,
               meta_.name && *meta_.name ? "the name the container states"
                                         : "the container states no name");
    o.default_dry_breakers_set = cfg_.sample_dry_seq_breakers.has_value();
    /* An embedding model samples nothing, so it has no logprobs to give. */
    o.supports_logprobs = !embedding_ && ranks_[0]->sampler.has_logprobs();
    /* -1 keeps ServerOptions' default, `auto` (0), resolved per request against the context, so
     * it needs a known context. */
    if (cfg_.default_max_tokens >= 0) o.default_max_tokens = cfg_.default_max_tokens;
    if (o.default_max_tokens == 0 && o.max_ctx <= 0) {
        RAD_ERR("a request that names no max_tokens gets what the context leaves after its prompt "
                "(--default-max-tokens auto), and this model states no context; pass "
                "--max-model-len, or --default-max-tokens N");
        return RAD_E_INVAL;
    }
    o.max_tokens_cap  = cfg_.max_tokens_cap;
    o.queue_depth     = cfg_.max_queued_requests;      /* 0: the server's 8 x max_seqs */
    o.max_stops       = cfg_.max_stop_strings;
    o.max_stop_bytes  = cfg_.max_stop_bytes;
    o.default_template_kwargs = cfg_.chat_template_kwargs;
    o.reasoning_format = cfg_.reasoning_format;
    o.n_threads       = server::idle_workers(cfg_.http_threads);
    if (cfg_.http_threads <= 0)
        decide("--http-threads", std::to_string(o.n_threads),
               "one a hardware thread, at least 4");
    o.read_timeout_s  = cfg_.http_read_timeout_s;
    o.write_timeout_s = cfg_.http_write_timeout_s;
    o.keep_alive_timeout_s = cfg_.http_keep_alive_timeout_s;
    o.max_body_bytes  = (size_t)cfg_.http_max_body_mib << 20;
    o.retry_after_s   = cfg_.retry_after_s;
    o.cors            = cfg_.cors;
    {
        const std::string moved = request_overrides(cfg_);
        if (!moved.empty()) RAD_INFO("request defaults and bounds from the command line: %s",
                                     moved.c_str());
    }
    o.engine_info = engine_info();
    /* Per request, since OpInfo::issued changes once the run phase runs
     * (ServerOptions::graph_json). */
    o.graph_json  = [this] { return dump_graph_json(ranks_[0]->program); };
    /* Per request, from a reading at most a second old (Engine::diagnostics_json). */
    o.diagnostics_json = [this] { return diagnostics_json(); };
    if (cfg_.lora.enabled() && ranks_[0]->program.is_pass_driven()) {
        /* A generator's request names its adapters in `loras`; `model` stays the model. */
        o.gen_lora_acquire = [this](const std::vector<std::pair<std::string, double>>& u,
                                    int32_t* slot, std::shared_ptr<void>* hold, std::string* note,
                                    std::string* e) {
            std::vector<LoraUse> uses;
            for (const auto& [n, w] : u) uses.push_back({ n, w });
            return gen_lora_acquire(uses, slot, hold, note, e);
        };
        o.gen_lora_names = [this] { return gen_lora_names(); };
        o.lora_load = [this](const std::string& n, const std::string& d, std::string* e) {
            return lora_load(n, d, e);
        };
        o.lora_unload = [this](const std::string& n, std::string* e, int* in_flight) {
            return lora_unload(n, e, in_flight);
        };
    } else if (cfg_.lora.enabled()) {
        /* `model` picks the adapter, and the served model's own name picks the base. */
        for (const auto& [name, dir] : cfg_.lora.adapters)
            if (name == o.model_id) {
                RAD_ERR("lora: the adapter '%s' has the served model's own name, so a request "
                        "naming it would run the base; rename it or give --served-model-name",
                        name.c_str());
                return RAD_E_INVAL;
            }
        o.lora_acquire = [this](const std::string& m, int32_t* slot, uint64_t* uid,
                                std::shared_ptr<void>* hold) {
            return lora_acquire(m, slot, uid, hold);
        };
        o.lora_names = [this] { return lora_names(); };
        o.lora_load = [this](const std::string& n, const std::string& d, std::string* e) {
            return lora_load(n, d, e);
        };
        o.lora_unload = [this](const std::string& n, std::string* e, int* in_flight) {
            return lora_unload(n, e, in_flight);
        };
    }

    /* Media, when the program declared an encoder. The processor's geometry comes from the
     * container and the encoder states its own; patch width and merge must agree, checked here
     * rather than found as garbage rows. */
    std::unique_ptr<mm::Processor> mm_proc;
    std::unique_ptr<server::MultimodalBridge> mm_bridge;
    /* How the model hears, for the speech routes: the plugin's RadAudioFormat copied out. */
    server::SpeechFormat speech_fmt;
    const RadEncoderDecl& encd = ranks_[0]->program.encoder;
    if (encd.modalities != 0) {
        mm::VisionConfig vc;
        std::string why;
        if (vc.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no processor: %s", ranks_[0]->program.encoder_name.c_str(),
                    why.c_str());
            return RAD_E_INVAL;
        }
        vc.max_patches = encd.max_patches;
        /* Flags override the container field by field, and the result is checked as a whole (a
         * minimum given alone can exceed the container's maximum). Flags a processor would ignore
         * are refused by name: LFM2-VL takes pictures only, and a token-budget processor (Gemma
         * 4's) sizes by soft tokens (--image-tokens, --video-max-frame-tokens), not pixel
         * bands. */
        if ((vc.family == mm::Family::Lfm2 || vc.family == mm::Family::Glm5Next ||
             vc.family == mm::Family::DeepSeek41) &&
            (cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_min_frames ||
             cfg_.video_max_frames || cfg_.video_fps || cfg_.video_max_frame_tokens)) {
            RAD_ERR("media: this model's processor takes pictures, not video, so the --video-* "
                    "flags do nothing on it");
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4) {
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.video_min_pixels ||
                cfg_.video_max_pixels || cfg_.video_min_frames) {
                RAD_ERR("media: this model's processor sizes images and video frames by a token "
                        "budget, so --image-min/max-pixels, --video-min/max-pixels and "
                        "--video-min-frames do nothing; use --image-tokens and "
                        "--video-max-frame-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens)           vc.image_soft_tokens = *cfg_.image_tokens;
            if (cfg_.video_max_frame_tokens) vc.video_soft_tokens = *cfg_.video_max_frame_tokens;
        } else if (vc.family == mm::Family::Glm5Next || vc.family == mm::Family::DeepSeek41) {
            /* GLM-5.3 and DeepSeek-V4.1 budget an image in tokens (max_image_tokens), so
             * --image-tokens is its ceiling and the pixel bands do not apply. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels) {
                RAD_ERR("media: this model's processor sizes images by a token budget, so "
                        "--image-min-pixels and --image-max-pixels do nothing; use "
                        "--image-tokens");
                return RAD_E_INVAL;
            }
            if (cfg_.image_tokens) vc.max_image_tokens = *cfg_.image_tokens;
        } else if (vc.family == mm::Family::Radio) {
            /* NVIDIA's processor sizes a picture and a video frame by patch budgets
             * (min_num_patches..max_num_patches, video_target_num_patches), not pixel bands. */
            if (cfg_.image_min_pixels || cfg_.image_max_pixels || cfg_.image_tokens ||
                cfg_.video_min_pixels || cfg_.video_max_pixels || cfg_.video_max_frame_tokens) {
                RAD_ERR("media: this model's processor sizes images and video frames by its patch "
                        "budgets (min_num_patches, max_num_patches, video_target_num_patches), so "
                        "--image-min/max-pixels, --image-tokens, --video-min/max-pixels and "
                        "--video-max-frame-tokens do nothing on it");
                return RAD_E_INVAL;
            }
            if (cfg_.video_min_frames) vc.min_frames = *cfg_.video_min_frames;
        } else {
            if (cfg_.image_tokens) {
                RAD_ERR("media: --image-tokens is a token budget, and this model's processor "
                        "sizes images by pixels (--image-min-pixels, --image-max-pixels)");
                return RAD_E_INVAL;
            }
            if (cfg_.image_min_pixels)       vc.image_min_pixels  = *cfg_.image_min_pixels;
            if (cfg_.image_max_pixels)       vc.image_max_pixels  = *cfg_.image_max_pixels;
            if (cfg_.video_min_pixels)       vc.video_min_pixels  = *cfg_.video_min_pixels;
            if (cfg_.video_max_pixels)       vc.video_max_pixels  = *cfg_.video_max_pixels;
            if (cfg_.video_min_frames)       vc.min_frames        = *cfg_.video_min_frames;
            if (cfg_.video_max_frame_tokens) vc.max_frame_rows    = *cfg_.video_max_frame_tokens;
        }
        if (cfg_.video_fps)              vc.fps               = *cfg_.video_fps;
        if (cfg_.video_max_frames)       vc.max_frames        = *cfg_.video_max_frames;
        if (cfg_.max_source_pixels)      vc.max_source_pixels = *cfg_.max_source_pixels;
        if (cfg_.media_flags_set() && vc.check(&why) < 0) {
            RAD_ERR("media: the media flags and what the container states disagree: %s",
                    why.c_str());
            return RAD_E_INVAL;
        }
        /* The processor caps the image band at one encoder pass; warn if more was asked for. */
        const int64_t pass_px = encd.max_patches * vc.patch * vc.patch;
        if (cfg_.image_max_pixels && *cfg_.image_max_pixels > pass_px)
            RAD_WARN("media: --image-max-pixels %lld is above what one encoder pass takes (%lld "
                     "pixels at --mm-max-patches %lld); images are resized to at most that",
                     (long long)*cfg_.image_max_pixels, (long long)pass_px,
                     (long long)encd.max_patches);
        if (vc.patch_dim() != encd.patch_dim || (int64_t)vc.merge * vc.merge != encd.merge) {
            RAD_ERR("the container's processor cuts %lld-element patches merged %lld to a row; the "
                    "'%s' encoder takes %lld-element patches merged %lld", (long long)vc.patch_dim(),
                    (long long)vc.merge * vc.merge, ranks_[0]->program.encoder_name.c_str(),
                    (long long)encd.patch_dim, (long long)encd.merge);
            return RAD_E_INVAL;
        }
        /* An explicit budget past one pass is refused; the container's is lowered to fit
         * (Processor::init), as a pixel band is. */
        if (vc.family == mm::Family::Glm5Next && cfg_.image_tokens &&
            (int64_t)*cfg_.image_tokens * vc.merge * vc.merge > encd.max_patches) {
            RAD_ERR("media: --image-tokens %d is more patches than one encoder pass holds "
                    "(--mm-max-patches %lld, %lld tokens)", *cfg_.image_tokens,
                    (long long)encd.max_patches,
                    (long long)(encd.max_patches / ((int64_t)vc.merge * vc.merge)));
            return RAD_E_INVAL;
        }
        if (vc.family == mm::Family::Gemma4 &&
            (int64_t)std::max(vc.image_soft_tokens, vc.video_soft_tokens) * vc.merge * vc.merge >
                encd.max_patches) {
            RAD_ERR("media: an image of %d soft tokens or a video frame of %d is more patches than "
                    "one encoder pass holds (--mm-max-patches %lld)", vc.image_soft_tokens,
                    vc.video_soft_tokens, (long long)encd.max_patches);
            return RAD_E_INVAL;
        }
        mm_proc = std::make_unique<mm::Processor>();
        const int pi = mm_proc->init(
            vc,
            [&tok_bridge](const std::string& t) {
                return tok_bridge.encode(t, /*add_special=*/false, /*parse_special=*/false);
            },
            [this](const std::string& t) { return vocab_->find(t); });
        if (pi < 0) {
            RAD_ERR("media: the container's processor configuration does not fit this deployment "
                    "or this vocabulary (a marker it names is missing, or a segment is larger "
                    "than one encoder pass): %s", rad_strerror(pi));
            return pi;
        }
        o.allow_image = (encd.modalities & RAD_MM_IMAGE) != 0;
        o.allow_video = (encd.modalities & RAD_MM_VIDEO) != 0;
        if (!mm::decoder_available())
            RAD_WARN("media: the '%s' encoder is loaded but this build has no media decoder "
                     "(RAD_WITH_FFMPEG), so every media part will be refused",
                     ranks_[0]->program.encoder_name.c_str());
        else if (mm_proc->config().family == mm::Family::Lfm2)
            RAD_INFO("media: images through '%s'; a picture resizes to %lld..%lld pixels, or one "
                     "past %g times that is cut into %d..%d tiles of %d pixels a side plus a "
                     "thumbnail; %lld patches a pass", ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_min_pixels,
                     (long long)mm_proc->config().image_max_pixels,
                     mm_proc->config().max_pixels_tolerance, mm_proc->config().min_tiles,
                     mm_proc->config().max_tiles, mm_proc->config().tile,
                     (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Glm5Next) {
            RAD_INFO("media: images through '%s'; an image becomes %d..%d tokens, padded to its "
                     "canvas rather than stretched; %lld patches a pass",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().min_image_tokens,
                     mm_proc->config().max_image_tokens, (long long)encd.max_patches);
            if (mm_proc->config().max_image_tokens < vc.max_image_tokens)
                RAD_INFO("media: the budget of %d tokens an image is lowered to %d, what one "
                         "encoder pass holds; --mm-max-patches %lld serves it whole",
                         vc.max_image_tokens, mm_proc->config().max_image_tokens,
                         (long long)vc.max_image_tokens * vc.merge * vc.merge);
        }
        else if (mm_proc->config().family == mm::Family::DeepSeek41)
            RAD_INFO("media: images through '%s'; an image becomes a span of at most %d tokens "
                     "(start, rows of up to %d x %d patches each ending in a newline, end), "
                     "padded to its canvas rather than stretched; %lld patches a pass",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().max_image_tokens,
                     mm_proc->config().merge, mm_proc->config().merge, (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Gemma4)
            RAD_INFO("media: %s%s through '%s'; an image becomes at most %d soft tokens (a "
                     "request's image_tokens may ask for 70..1120), a video %d a frame at %.3g "
                     "frames a second, at most %d frames; %lld patches a pass",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(), mm_proc->config().image_soft_tokens,
                     mm_proc->config().video_soft_tokens, mm_proc->config().fps,
                     mm_proc->config().max_frames, (long long)encd.max_patches);
        else if (mm_proc->config().family == mm::Family::Radio)
            RAD_INFO("media: %s%s through '%s'; an image becomes one tile of %d..%d patches "
                     "(a quarter as many tokens), a video frame about %d patches, %d frames a "
                     "tubelet at %.3g frames a second, at most %d frames, no pruning; %lld "
                     "patches a pass", o.allow_image ? "images" : "",
                     o.allow_video ? " and video" : "", ranks_[0]->program.encoder_name.c_str(),
                     mm_proc->config().radio_min_patches, mm_proc->config().radio_max_patches,
                     mm_proc->config().radio_video_patches, mm_proc->config().radio_tubelet,
                     mm_proc->config().fps, mm_proc->config().max_frames,
                     (long long)encd.max_patches);
        else
            RAD_INFO("media: %s%s through '%s'; an image resizes to at most %lld pixels (%lld "
                     "patches a pass), a video to %lld pixels over all its frames",
                     o.allow_image ? "images" : "", o.allow_video ? " and video" : "",
                     ranks_[0]->program.encoder_name.c_str(),
                     (long long)mm_proc->config().image_max_pixels, (long long)encd.max_patches,
                     (long long)mm_proc->config().video_max_pixels);
    }
    /* Audio, when the program declared an audio encoder: framing comes from the container; the
     * encoder states the frame width and frames per output row. */
    const RadEncoderDecl& aend = ranks_[0]->program.audio_encoder;
    if (aend.modalities != 0) {
        mm::AudioConfig ac;
        std::string why;
        if (ac.from_meta(meta_, &why) < 0) {
            RAD_ERR("the '%s' encoder has no feature extractor: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        if (ac.n_mels != aend.patch_dim) {
            RAD_ERR("the container's feature extractor makes %d-bin frames; the '%s' encoder takes "
                    "%lld", ac.n_mels, ranks_[0]->program.audio_encoder_name.c_str(),
                    (long long)aend.patch_dim);
            return RAD_E_INVAL;
        }
        /* The tokens around a clip: the config's ids where it names them (Gemma 4's boa/eoa),
         * else the spellings the architecture plugin states (RadAudioFormat). Each must be one
         * token of this vocabulary, or the prompt would carry text where the model was trained on
         * a marker. */
        const RadAudioFormat* afmt = rad_tools_audio_format(plugins_, meta_);
        auto one_token = [&](const char* spell, int32_t* id) -> int {
            if (*id >= 0 || !spell || !*spell) return RAD_OK;
            const std::vector<int32_t> t = tok_bridge.encode(spell, /*add_special=*/false,
                                                             /*parse_special=*/true);
            if (t.size() != 1) {
                RAD_ERR("the architecture plugin spells a clip's marker '%s', which this "
                        "vocabulary reads as %zu tokens rather than one", spell, t.size());
                return RAD_E_INVAL;
            }
            *id = t[0];
            return RAD_OK;
        };
        if (afmt) {
            RAD_TRY(one_token(afmt->audio_open, &ac.tok_start));
            RAD_TRY(one_token(afmt->audio_close, &ac.tok_end));
            auto str = [](const char* p) { return std::string(p ? p : ""); };
            speech_fmt.transcribe_prompt = str(afmt->transcribe_prompt);
            speech_fmt.language_prompt   = str(afmt->language_prompt);
            speech_fmt.transcript_open   = str(afmt->transcript_open);
            speech_fmt.language_lead     = str(afmt->language_lead);
            for (uint32_t i = 0; afmt->languages && i < afmt->n_languages; ++i)
                speech_fmt.languages.emplace_back(str(afmt->languages[2 * i]),
                                                  str(afmt->languages[2 * i + 1]));
        }
        if (ac.tok_start < 0 || ac.tok_end < 0) {
            RAD_ERR("the '%s' encoder's clips have no opening or closing token: the container "
                    "names none and the architecture plugin states none (rad_arch_audio_format)",
                    ranks_[0]->program.audio_encoder_name.c_str());
            return RAD_E_INVAL;
        }
        ac.merge = (int32_t)aend.merge;
        ac.max_frames = aend.max_patches;
        if (!mm_proc) mm_proc = std::make_unique<mm::Processor>();
        if (const int rc = mm_proc->init_audio(ac, &why); rc < 0) {
            RAD_ERR("the '%s' encoder's audio front end cannot be built: %s",
                    ranks_[0]->program.audio_encoder_name.c_str(), why.c_str());
            return rc;
        }
        o.allow_audio = true;
        if (mm::decoder_available() && ac.family == mm::AudioFamily::Gemma4Unified)
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, a token is a frame of %d "
                     "samples (%d ms); %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.frame_length,
                     ac.frame_length * 1000 / ac.rate, (long long)aend.max_patches);
        else if (mm::decoder_available())
            RAD_INFO("media: audio through '%s'; a clip is cut at %.3g s, %d mel bins a %d ms frame, "
                     "%d frames a token; %lld frames a pass",
                     ranks_[0]->program.audio_encoder_name.c_str(),
                     (double)mm_proc->audio_config().max_samples / (double)ac.rate, ac.n_mels,
                     ac.hop * 1000 / ac.rate, ac.merge, (long long)aend.max_patches);
    }
    if (mm_proc) {
        mm_bridge = std::make_unique<server::MultimodalBridge>(
            mm_proc.get(), encd.modalities | aend.modalities);
        d.mm = mm_bridge.get();
        if (speech_fmt.transcribes() && o.allow_audio) {
            d.speech = &speech_fmt;
            RAD_INFO("speech: /v1/audio/transcriptions through '%s', %zu languages",
                     ranks_[0]->program.audio_encoder_name.c_str(), speech_fmt.languages.size());
        }
    }

    /* An image generator's endpoints: the driver's queue, the declared prompts and sizes, and the
     * processor that prepares a reference picture for the conditioning network. */
    struct ImageBridge final : server::IImageGen {
        gen::Driver*         drv = nullptr;
        const mm::Processor* proc = nullptr;
        server::ImageGenInfo inf;
        Tokenizer            aux;
        bool                 has_aux = false;
        const server::ImageGenInfo& info() const override { return inf; }
        int encode_aux(const std::string& text, std::vector<int32_t>* out) const override {
            if (!has_aux) return RAD_E_UNSUPPORTED;
            out->clear();
            return aux.encode(text, *out, /*add_special=*/true, /*parse_special=*/true);
        }
        int submit(std::unique_ptr<gen::Request> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int picture(const mm::Frame& f, std::shared_ptr<mm::Item>* out, std::string* why) override {
            if (!proc) {
                if (why) *why = "this model reads no pictures";
                return RAD_E_UNSUPPORTED;
            }
            return proc->image_from(f, out, why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } image_bridge;
    if (!img_gen_ && (cfg_.image_gen_max_pixels > 0 || cfg_.image_gen_max_refs > 0))
        RAD_WARN("--image-gen-max-pixels / --image-gen-max-refs: this model makes no images; "
                 "ignored");
    if (img_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadGeneratorDecl& gd = pg.generator;
        server::ImageGenInfo& in = image_bridge.inf;
        /* The bounds are the plugin's to apply: one that keeps fixed buffers is named. */
        const int64_t px = gd.max_tokens * gd.latent_scale * gd.latent_scale;
        if (cfg_.image_gen_max_pixels > 0 && px > cfg_.image_gen_max_pixels)
            RAD_WARN("--image-gen-max-pixels %lld: '%s' sizes its buffers for %lld pixels and does "
                     "not take the bound", (long long)cfg_.image_gen_max_pixels,
                     pg.gen_str.name.c_str(), (long long)px);
        if (cfg_.image_gen_max_refs > 0 && gd.max_refs > cfg_.image_gen_max_refs)
            RAD_WARN("--image-gen-max-refs %lld: '%s' takes %lld reference pictures and does not "
                     "take the bound", (long long)cfg_.image_gen_max_refs, pg.gen_str.name.c_str(),
                     (long long)gd.max_refs);
        in.name = pg.gen_str.name;
        in.tmpl_text = pg.gen_str.tmpl_text;
        in.tmpl_edit = pg.gen_str.tmpl_edit;
        in.tmpl_image = pg.gen_str.tmpl_image;
        in.tmpl_image_sep = pg.gen_str.tmpl_image_sep;
        in.drop_prefix = pg.gen_str.drop_prefix;
        in.tmpl_transparent = pg.gen_str.tmpl_transparent;
        in.latent_scale = gd.latent_scale;
        in.size_multiple = gd.size_multiple;
        in.pixel_channels = gd.pixel_channels;
        in.max_tokens = gd.max_tokens;
        /* Edits need the conditioning network to read pictures, unless only the generator's
         * own encoder reads them. */
        in.refs_encoder_only = gd.layout == RAD_GEN_LAYOUT_JOINT_STEP;
        in.max_refs = mm_proc || in.refs_encoder_only ? gd.max_refs : 0;
        in.ref_shrink_only = gd.ref_shrink_only != 0;
        in.ref_area = gd.ref_area;
        in.default_width = gd.default_width;
        in.default_height = gd.default_height;
        in.default_steps = gd.default_steps;
        in.max_lanes = gd.max_lanes;
        in.max_cond_tokens = img_gen_->max_cond_tokens();
        in.fixed_schedule = !pg.gen_str.sigmas.empty();
        in.fixed_steps = (int64_t)pg.gen_str.sigmas.size();
        in.default_cfg = gd.default_cfg;
        in.cfg_original = gd.cfg_original != 0;
        in.has_default_negative = pg.gen_str.has_default_negative;
        in.default_negative = pg.gen_str.default_negative;
        in.min_tokens = gd.min_tokens;
        in.pad_token = gd.pad_token;
        in.aux_tokens = gd.aux_tokens != 0;
        in.aux_max_tokens = gd.aux_max_tokens;
        if (in.aux_tokens) {
            if (!aux_vocab_) {
                RAD_ERR("images: '%s' reads its prompt through a second tokenizer and %s carries "
                        "none; convert it with rad-convert --tokenizer2", in.name.c_str(),
                        cfg_.model.c_str());
                return RAD_E_FORMAT;
            }
            RAD_TRY(image_bridge.aux.init(aux_vocab_));
            image_bridge.has_aux = true;
        }
        in.samplers = gd.train_steps > 0 ? gd.samplers : 0;
        in.default_sampler = gd.default_sampler;
        in.default_scheduler = gd.default_scheduler;
        in.chunk_tokens = gd.chunk_tokens;
        in.chunk_bos = gd.chunk_bos;
        in.chunk_eos = gd.chunk_eos;
        in.chunk_pad = gd.pad_token;
        in.cond_opts = gd.cond_opts;
        image_bridge.drv = img_gen_;
        image_bridge.proc = mm_proc.get();
        d.images = &image_bridge;
        /* The served model id is the generator's own name (qwen-image-2.1), not the container's
         * architecture name. */
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an image generator: its own name");
        }
        RAD_INFO("images: '%s', %lldx%lld by default, up to %lld latent tokens, %lld picture(s) an "
                 "edit, %s", in.name.c_str(), (long long)in.default_width,
                 (long long)in.default_height, (long long)in.max_tokens, (long long)in.max_refs,
                 in.fixed_schedule ? (std::to_string(in.fixed_steps) + " fixed steps").c_str()
                                   : (std::to_string(in.default_steps) + " steps by default").c_str());
        if (in.samplers)
            RAD_INFO("images: sampler %s, scheduler %s by default", gen::sampler_name(in.default_sampler),
                     gen::scheduler_name(in.default_scheduler));
    }

    /* An audio generator's endpoint: the driver's queue, the declared prompt and limits, and the
     * plugin's rewrite of a request's texts. */
    struct AudioBridge final : server::IAudioGen {
        gen::AudioDriver*      drv = nullptr;
        const LoadedPlugins*   plugins = nullptr;
        server::AudioGenInfo   inf;
        const server::AudioGenInfo& info() const override { return inf; }
        int prepare(int field, const std::string& in, std::string* out,
                    std::string* why) const override {
            const int s = rad_tools_text_prepare(*plugins, field, in, out);
            if (s < 0 && why)
                *why = !out->empty()       ? *out
                       : s == RAD_E_INVAL ? "the model cannot take this text"
                                          : std::string(rad_strerror(s));
            return s;
        }
        int submit(std::unique_ptr<gen::AudioRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } audio_bridge;
    if (aud_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadAudioGenDecl& ad = pg.audio_gen;
        server::AudioGenInfo& in = audio_bridge.inf;
        in.name = pg.agen_str.name;
        in.tmpl = pg.agen_str.tmpl;
        in.tmpl_plain = pg.agen_str.tmpl_plain;
        in.neg_tmpl = pg.agen_str.neg_tmpl;
        in.max_prompt = ad.max_prompt;
        in.max_frames = ad.max_frames;
        in.frame_rate_num = ad.frame_rate_num;
        in.frame_rate_den = ad.frame_rate_den;
        in.sample_rate = ad.sample_rate;
        in.channels = ad.channels;
        in.default_steps = ad.voc_chunk > 0 ? 0 : ad.default_steps;
        in.default_cfg = ad.default_cfg;
        in.max_lanes = ad.max_lanes;
        in.branches = ad.branches == 1 ? 1 : 2;
        in.input_special = ad.input_special != 0;
        in.tmpl_ref = pg.agen_str.tmpl_ref;
        in.ref_item = pg.agen_str.ref_item;
        in.ref_rate = ad.ref_rate;
        in.ref_hop = ad.ref_hop;
        in.ref_max_samples = ad.ref_max_samples;
        in.ref_max = ad.ref_max;
        audio_bridge.drv = aud_gen_;
        audio_bridge.plugins = &plugins_;
        d.audio = &audio_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "an audio generator: its own name");
        }
        RAD_INFO("audio: '%s', %lld Hz x %lld, up to %lld frames (%lld s), %lld at once, %s",
                 in.name.c_str(), (long long)in.sample_rate, (long long)in.channels,
                 (long long)in.max_frames,
                 (long long)(in.max_frames * in.frame_rate_den / in.frame_rate_num),
                 (long long)in.max_lanes,
                 ad.voc_chunk > 0
                     ? fmt("played %lld frames at a time as they are made",
                           (long long)ad.voc_chunk).c_str()
                     : fmt("%lld steps a window by default", (long long)in.default_steps).c_str());
    }

    /* A video generator's endpoints: the driver's queue and the declared prompt, sizes and
     * lengths. */
    struct ShapeBridge final : server::IShapeGen {
        gen::ShapeDriver* drv = nullptr;
        const gen::ShapeGenInfo& info() const override { return drv->info(); }
        int submit(std::unique_ptr<gen::ShapeRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } shape_bridge;
    if (shp_gen_) {
        shape_bridge.drv = shp_gen_;
        d.shapes = &shape_bridge;
        const gen::ShapeGenInfo& in = shp_gen_->info();
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a shape generator: its own name");
        }
        RAD_INFO("shape: '%s', a %lldx%lld picture to a field sampled at %lld cells a side by "
                 "default (%lld..%lld), %lld steps by default at guidance %g",
                 in.name.c_str(), (long long)in.canvas, (long long)in.canvas,
                 (long long)in.default_resolution, (long long)in.min_resolution,
                 (long long)in.max_resolution, (long long)in.default_steps, in.default_guidance);
    }
    struct VideoBridge final : server::IVideoGen {
        gen::VideoDriver*    drv = nullptr;
        server::VideoGenInfo inf;
        const server::VideoGenInfo& info() const override { return inf; }
        int submit(std::unique_ptr<gen::VideoRequest> r, std::string* why) override {
            return drv->submit(std::move(r), why);
        }
        int64_t queued() const override { return drv->queued(); }
        int64_t running() const override { return drv->running(); }
    } video_bridge;
    if (vid_gen_) {
        const Program& pg = ranks_[0]->program;
        const RadVideoGenDecl& vd = pg.video_gen;
        server::VideoGenInfo& in = video_bridge.inf;
        in.name = pg.vgen_str.name;
        in.tmpl = pg.vgen_str.tmpl;
        in.max_text = vd.max_text;
        in.fps_num = vd.fps_num;
        in.fps_den = vd.fps_den;
        in.frames_per_chunk = vd.frames_per_chunk;
        in.frames_tail = vd.frames_tail;
        in.min_chunks = vd.min_chunks;
        in.max_chunks = vd.max_chunks;
        in.size_multiple = vd.size_multiple;
        in.min_side = vd.min_side;
        in.max_area = vd.max_area;
        in.max_aspect = vd.max_aspect;
        in.default_width = vd.default_width;
        in.default_height = vd.default_height;
        in.default_chunks = vd.default_chunks;
        in.sample_rate = vd.sample_rate;
        in.channels = vd.audio_channels;
        in.default_steps = vd.default_steps;
        in.max_steps = vd.max_steps;
        in.fixed_steps = vd.n_rungs > 0;
        in.shift_video = vd.shift_video;
        in.shift_audio = vd.shift_audio;
        in.upscale_max = vd.upscale_max;
        in.upscale_refine = vd.upscale_refine;
        in.step_evals = vd.sched_kind == 1;
        in.guidance = vd.guidance != 0;
        for (int i = 0; i < 8; ++i) in.guidance_default[i] = vd.guidance_default[i];
        in.default_negative = pg.vgen_str.default_negative;
        in.image_cond = vd.image_cond != 0;
        in.image_crf = vd.image_crf;
        in.length_head = vd.duration_out != RAD_NULL_HANDLE;
        in.decoders = pg.vgen_str.decoders;
        in.decoder_max_area = pg.vgen_str.decoder_max_area;
        if (in.image_cond && in.image_crf > 0 && !mm::h264_roundtrip_available())
            RAD_WARN("video: '%s' prepares a first frame with an H.264 round trip at crf %d, which "
                     "needs an H.264 encoder and decoder; this build's libavcodec lacks one, so "
                     "input_reference is refused", in.name.c_str(), (int)in.image_crf);
        in.max_lanes = vd.max_lanes;
        in.max_ref_images = vd.max_ref_images;
        in.max_ref_videos = vd.max_ref_videos;
        in.max_ref_audios = vd.max_ref_audios;
        in.max_enc_frames = vd.max_enc_frames;
        in.max_enc_side = vd.max_enc_side;
        in.max_enc_samples = vd.max_enc_samples;
        in.enc_ratio = vd.enc_ratio;
        video_bridge.drv = vid_gen_;
        d.videos = &video_bridge;
        if (cfg_.served_model_name.empty() && !in.name.empty()) {
            o.model_id = in.name;
            decide("--served-model-name", o.model_id, "a video generator: its own name");
        }
        const double fps = (double)in.fps_num / (double)in.fps_den;
        RAD_INFO("video: '%s', %lldx%lld by default (up to %lld pixels), %.2f to %.2f s at %g fps "
                 "with %lld Hz x %lld sound, %lld steps by default",
                 in.name.c_str(), (long long)in.default_width, (long long)in.default_height,
                 (long long)in.max_area,
                 (double)(in.frames_per_chunk * in.min_chunks + in.frames_tail) / fps,
                 (double)(in.frames_per_chunk * in.max_chunks + in.frames_tail) / fps, fps,
                 (long long)in.sample_rate, (long long)in.channels, (long long)in.default_steps);
        if (in.upscale_max > 0.0)
            RAD_INFO("video: latent upscaling up to %gx, the last %lld evaluations at the full size "
                     "by default", in.upscale_max, (long long)in.upscale_refine);
    }

    if (encd.modalities == 0 && aend.modalities == 0 && cfg_.media_flags_set())
        RAD_WARN("media: the media flags do nothing here -- this model %s",
                 cfg_.mm_max_patches == 0 ? "is served text only (--mm-max-patches 0)"
                                          : "takes no images or video");

    server::Server srv(d, o);
    if (cfg_.max_queued_requests <= 0)
        decide("--max-queued-requests", std::to_string(srv.queue_cap()), "8 x --max-num-seqs");

    /* A default the template refuses would 400 every chat request that relies on it. Bad
     * --chat-template-kwargs stop startup; --reasoning-effort only warns, since clients that send
     * their own effort are unaffected. */
    if (d.chat && (!cfg_.chat_template_kwargs.empty() || !cfg_.reasoning_effort.empty())) {
        std::string kw_why, eff_why;
        srv.check_template_defaults(&kw_why, &eff_why);
        if (!kw_why.empty()) {
            RAD_ERR("--chat-template-kwargs: the chat template refuses a request carrying them: %s",
                    kw_why.c_str());
            return RAD_E_INVAL;
        }
        if (!eff_why.empty())
            RAD_WARN("--reasoning-effort %s: the chat template refuses it, so every chat request "
                     "that sends no reasoning effort of its own will be answered 400: %s",
                     cfg_.reasoning_effort.c_str(), eff_why.c_str());
        /* qwen4-prelim (04.12.2026): Qwen 4's template raises on thinking off beside a level, so a
         * thinking-off request (chat_template_kwargs enable_thinking false) would 400 under a level
         * default. Found here; such a request then gets no level default. */
        if (srv.probe_effort_thinking_off())
            RAD_INFO("chat: the template refuses enable_thinking=false beside a reasoning_effort "
                     "level, so a request turning thinking off drops the deployment's level default");
    }
    /* Log the efforts the template accepts (a client sending another gets this set in its 400,
     * and /server_info shows it). A map target the template refuses stops startup. */
    if (d.chat) {
        const std::vector<std::string> efforts = srv.probe_reasoning_efforts();
        std::string mapped;
        for (const auto& [from, to] : cfg_.reasoning_effort_map)
            mapped += fmt("%s%s -> %s", mapped.empty() ? "" : ", ", from.c_str(), to.c_str());
        if (!efforts.empty()) {
            std::string list;
            for (const std::string& e : efforts) list += (list.empty() ? "" : ", ") + e;
            RAD_INFO("chat: the template takes reasoning_effort %s, and none or minimal turn "
                     "thinking off%s%s", list.c_str(), mapped.empty() ? "" : "; mapped: ",
                     mapped.c_str());
            /* What a request naming no effort gets, which a client cannot see: a template may
             * render a level into a system prompt (Qwen3.8's renders xhigh). */
            const std::string& dflt = srv.template_default_effort();
            if (cfg_.reasoning_effort.empty() && !dflt.empty())
                RAD_INFO("chat: a request naming no reasoning_effort renders as '%s', the "
                         "template's own default (--reasoning-effort sets another)", dflt.c_str());
        } else if (!mapped.empty()) {
            RAD_INFO("chat: reasoning_effort mapped: %s", mapped.c_str());
        }
        if (const std::string why = srv.check_reasoning_effort_map(); !why.empty()) {
            RAD_ERR("--reasoning-effort-map %s", why.c_str());
            return RAD_E_INVAL;
        }
    }
    /* A thinking budget the model cannot hold stops startup; it would silently apply to no
     * request. */
    if (const std::string why = srv.check_thinking_budget(); !why.empty()) {
        RAD_ERR("--thinking-token-budget %lld: %s", (long long)cfg_.thinking_token_budget,
                why.c_str());
        return RAD_E_INVAL;
    }
    print_startup_report(RAD_OK);
    const char* const keyed = o.api_key.empty() ? "" : "; a bearer key is required";
    if (embedding_)
        RAD_INFO("serving on http://%s:%d  (/v1/embeddings; completions and chat are 501%s)",
                 o.host.c_str(), o.port, keyed);
    else if (aud_gen_)
        RAD_INFO("serving on http://%s:%d  (/v1/audio/speech; completions and chat are 501%s)",
                 o.host.c_str(), o.port, keyed);
    else if (vid_gen_)
        RAD_INFO("serving on http://%s:%d  (/v1/videos; completions and chat are 501%s)",
                 o.host.c_str(), o.port, keyed);
    else if (shp_gen_)
        RAD_INFO("serving on http://%s:%d  (/generate, /send and /status/{uid}; completions and "
                 "chat are 501%s)", o.host.c_str(), o.port, keyed);
    else if (gen_)
        RAD_INFO("serving on http://%s:%d  (/v1/images/generations%s; completions and chat are "
                 "501%s)", o.host.c_str(), o.port,
                 d.images && d.images->info().max_refs > 0 ? " and /v1/images/edits" : "", keyed);
    else
        RAD_INFO("serving on http://%s:%d  (/v1/completions%s%s)", o.host.c_str(), o.port,
                 d.chat ? "; /v1/chat/completions with tools and reasoning" : "; chat is 501",
                 keyed);

    /* The live view (spec §16, off by default): the console's throughput heartbeat
     * (core/server/liveview.h). Redirected, it prints one key=value line per interval with no
     * escape sequences; the renderer is chosen once by isatty(). LiveView holds no data and only
     * calls `snap`. Scoped here so its thread is joined before Deps goes out of scope. */
    std::unique_ptr<server::LiveView> live;
    if (cfg_.live_view) {
        live = std::make_unique<server::LiveView>(snap);
        live->start();
    }

    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;      /* a second one takes the default disposition and kills */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::atomic<bool> watching{true};
    std::thread watcher([&] {
        while (watching.load(std::memory_order_relaxed)) {
            if (g_signalled.load(std::memory_order_relaxed)) {
                RAD_INFO("stopping: draining in-flight requests");
                srv.stop();
                return;
            }
            /* The step loop died and its requests were already failed (Engine::fail_loop); stop
             * the transport so no new request is queued. */
            if (loop_status_.load(std::memory_order_acquire) < 0) {
                RAD_ERR("stopping: the step loop failed with %s",
                        rad_strerror(loop_status_.load(std::memory_order_acquire)));
                srv.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    /* Startup ends here; a quiet server from now on is an idle one. */
    startup_watch_.reset();
    srv.note_ready(startup_begin_ns_);
    const int rc = srv.run();
    /* The watcher tests `watching` first, so clearing it ends the thread without a second stop;
     * run() has already torn the transport down. Joining costs up to one sleep interval. */
    watching.store(false, std::memory_order_relaxed);
    watcher.join();
    if (live) live->stop();
    return rc;
}

}  /* namespace rad */
