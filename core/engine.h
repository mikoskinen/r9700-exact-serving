/* engine.h -- the startup sequence and the step loop: what happens, in order, between a command
 * line and a served token. Kept thin; each step is one component doing its own job.
 *
 * Startup, per spec §1:
 *
 *   1. Load kernel plugins from $RADIANCE_HOME/kernels/, in the configured hierarchy order.
 *   2. Load the model's metadata only: architecture id, dimensions, quantisation, vocab.
 *   3. Look up the architecture id in $RADIANCE_HOME/architectures/. No match, no model.
 *   4. Declare. The architecture plugin enumerates every weight, buffer and op it will ever
 *      issue, and the core resolves each op against the kernel hierarchy. This phase always
 *      completes and reports every resolution failure, not just the first.
 *   5. Plan. The placement planner assigns every weight a tier and an execution site against
 *      explicit pool budgets.
 *   6. Load. Weights are mapped and staged according to the plan.
 *   7. Serve.
 *
 * After step 4 the whole model is known statically: every op, its kernel, the weights it touches,
 * and the order. The rest of the engine relies on that.
 */
#pragma once
#include "rad_core.h"
#include "rad_spechub.h"   /* RadMtpCoupleDraw/State: the coupled MTP wire rows */
#include "rad_pp.h"       /* tp8 S4: the two-node pipeline */
#include "cvec.h"
#include <map>
#include <set>
#include "build/startup.h"
#include "diag/diag.h"
#include "mem/hostarena.h"
#include "runtime/ctx.h"   /* KVStageRun */
#include "kvram/residency.h"   /* KVRAM: host-backed KV groups' residency (24.11.2026) */
#include "sched/mem_iface.h"
#include "sched/scheduler.h"
#include "sched/lanes.h"   /* tp8 S5 */
#include "sample/vocab_view.h"
#include "runtime/rank_barrier.h"
#include "text/tokenizer.h"
#include "format/radfile.h"
#include "format/table_copy.h"
#include "format/table_share.h"
#include "lora/adapter.h"
#include "lora/slots.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace rad {

class Kld;
class StallWatch;
class StuckExit;
namespace gen { class Driver; class AudioDriver; class VideoDriver; class ShapeDriver; struct IPassDriver; }
namespace server { class Sink; }
namespace net { class NodeLink; }
struct TierPump;
struct TierJob;
struct StepSlot;
class ExpertStats;   /* place/xstats.h */
class XsTally;
class MissLog;       /* place/misslog.h */
class MissRank;

struct VramFacts;   /* mem/vram_budget.h */
struct WeightFootprint;   /* place/planner.h */

class Engine {
public:
    explicit Engine(Config cfg);
    ~Engine();

    /* Steps 1..6. Returns negative after printing what failed and why; missing kernels are
     * reported as a full list. */
    int start();

    /* Step 7. Blocks until the server is asked to stop. A device fault is not recoverable
     * in-process, so it exits non-zero rather than serving from a wedged queue (spec §17).
     * `watch`, when given, is the startup's stall watch (util/stallwatch.h): held until the
     * server listens, or the KL mode starts scoring, so the stretch from start() to there
     * reports where it waits like start() itself. */
    int serve(std::unique_ptr<StallWatch> watch);

    /* --debug-graph and friends: print everything declare and plan learned, without serving. A
     * first-class mode rather than a verbose-flag side effect, so what runs is always visible. */
    int dump();

    const Program& program() const;
    const Config&  config()  const { return cfg_; }

    /* The startup report (core/diag/diag.h): every option with its value and source, the
     * machine, and what on it costs speed or correctness. serve() prints it with RAD_OK before
     * listening; main prints it with the error start() or serve() failed with, so a server that
     * never came up still logs its setup. The report then repeats the error on an E line, so the
     * log's tail shows it. */
    void print_startup_report(int status);
    /* The report as JSON, with the hardware re-read, since link and clock state only mean
     * something under load (/diagnostics). The reading is reused for a second and covers only the
     * serving cards' power-management files (hardware_facts). */
    std::string diagnostics_json() const;
    bool startup_report_printed() const { return report_printed_; }
    /* --proceed-with-incompatible-configuration's banner (diag::unsupported_banner) on W lines;
     * main prints it before anything else, so it heads the log. */
    static void print_unsupported_banner();

    /* ---- the control vector's public surface (core/cvec.h).
     *
     * `cvec_loaded` is whether a vector was found and validated for this container; a request
     * asking for the feature on a deployment without one is refused by name rather than silently
     * served unprojected. `cvec_default_on` is the runtime default for requests that name no
     * choice, and the setter is what POST /admin/control-vector calls: it flips a flag, builds
     * nothing, reloads nothing, and leaves every running request alone. */
    bool cvec_loaded() const { return cvec_.loaded(); }
    bool cvec_default_on() const { return cvec_default_.load(); }
    void set_cvec_default(bool on) { cvec_default_.store(on); }
    /* {available, default, mode, first, last, n_embd, n_layers, scale, file} for /stats, the
     * admin route and the dashboard. */
    std::string cvec_json() const;
    /* The value the block cache is keyed by for a step with this mode: the vector's identity when
     * on, 0 when off. Zero with no vector loaded, so a deployment without the feature hashes
     * exactly as before. */
    uint64_t cvec_salt_for(bool on) const { return on ? cvec_salt_ : 0; }

private:
    /* One thread per tensor-parallel rank, each owning one device. Ranks share the address
     * space, so there is no IPC or serialisation and the step batch is shared by pointer rather
     * than broadcast (spec §1). */
    struct Rank;
    std::vector<std::unique_ptr<Rank>> ranks_;
    /* Per rank and KV group, that rank's stream view or null; the batch builder takes these, since it
     * cannot reach each rank's manager. */
    std::vector<std::vector<const RadKVStream*>> rank_stream_views_;
    /* Per KV group, the ranges a staged pass of the next step copies (kvstream_step_runs), refilled
     * in place each step. */
    std::vector<std::vector<KVStageRun>> stage_runs_;
    /* The tiers' work in flight: the host-memory copies the transfer streams are running. */
    std::unique_ptr<TierPump> pump_;
    /* serve()'s startup stall watch, released when the server listens (run_server) or the KL
     * mode starts (run_kld). */
    std::unique_ptr<StallWatch> startup_watch_;
    /* rad_mono_ns at the top of start(), so serve() can report how long bringup took. The same
     * span the startup watch covers (main.cpp creates it here and ends it at the listen). */
    uint64_t              startup_begin_ns_ = 0;
    std::vector<std::thread>           rank_threads_;

    Config cfg_;
    /* The VRAM split each rank actually takes, filled by Engine::plan. Equal to cfg_ on every
     * rank whose cache costs as much per token as the dearest rank's. A cheaper rank (an
     * attention-zero rank) gets a KV pool sized for the common token count and the difference in
     * its weights pool. Pools::configure and the planner must read the rank's entry, never cfg_;
     * plan() refuses a rank whose plan and weights pool disagree. */
    std::vector<Config> rank_cfg_;
    int64_t kv_planned_tokens_ = 0;   /* the common token count plan() sized the re-split pools for */

    /* The model's source, one of the two. A container stays mapped for the engine's life because
     * the mapped and file tiers read it in place (spec §4.3). A checkpoint served directly also
     * stays mapped and is read once, at load (spec §4.3). */
    std::unique_ptr<RadFile> file_;
    std::unique_ptr<Checkpoint> ckpt_;
    std::unique_ptr<CheckpointSources> ckpt_src_;
    /* Lever DLW (ds41-dlw, 11.11.2026): RADIANCE_WEIGHT_SIDECAR=FILE -- a second, small container
     * (written by rad-sidecar) whose entries replace the container's entries of the same name and
     * logical shape in another encoding: declare sees the sidecar's encoding, the load reads its
     * planes. Null unset (open_weight_sidecar). */
    std::unique_ptr<RadFile> side_;
    int open_weight_sidecar();
    /* The source rad_weight_encoding answers from: container entries (or a sidecar's in their
     * place) or checkpoint tensors. */
    WeightSourceFn sources() const;

    /* --expert-stats FILE (place/xstats.h); null without the flag. */
    std::unique_ptr<ExpertStats> xstats_;
    /* RADIANCE_DEBUG_MISS_LOG=FILE (place/misslog.h); null without it. */
    std::unique_ptr<MissLog> missl_;
    /* HeatParams::prefill_share as bring-up read it (RADIANCE_HEAT_PREFILL); 1 records nothing. */
    float heat_prefill_share_ = 1.0f;
    /* HeatParams::prefill_decay in (0, 1): dual heat, which also records each step's rows. */
    bool heat_dual_ = false;

    RadModelMeta   meta_{};
    LoadedPlugins  plugins_;

    /* RadModelMeta holds bare char*, so the strings behind its key/value table must outlive
     * every declare. */
    std::vector<std::string> meta_kv_k_, meta_kv_v_;
    std::vector<const char*> meta_kv_kp_, meta_kv_vp_;

    void (*arch_step_)(RadCtx*, const RadBatch*) = nullptr;
    uint64_t (*arch_pass_key_)(RadCtx*, const RadBatch*, const int32_t*) = nullptr;

    int load_plugins();
    int read_metadata();
    int read_checkpoint_metadata();
    /* --rope-scaling over the free-form keys, then the startup line and the context checks;
     * runs on meta_kv_k_/meta_kv_v_ before their pointer arrays are built. */
    int apply_rope_scaling();
    int declare();
    int plan();
    /* Runtime LoRA (core/engine_lora.cpp). Targets are fixed before declare; adapters are loaded
     * into slots after every rank's Ctx is bound, and a request's `model` names one. */
    int lora_targets();
    int lora_start();
public:
    int lora_load(const std::string& name, const std::string& dir, std::string* err);
    /* Unpublish an adapter (lora::SlotTable::unload). Idle, its slot is freed at once; in use, it
     * drains: *in_flight says how many requests still hold it, no new request may name it, and the
     * last of them frees the slot, which cools before reuse (lora/slots.h). */
    int lora_unload(const std::string& name, std::string* err, int* in_flight);
    /* RAD_OK with the slot, the uid of its load and a hold: the adapter is not freed while the
     * hold lives (the server keeps it in the request's Generation). RAD_E_NOTFOUND for a name no
     * slot holds, or one that is draining. */
    int lora_acquire(const std::string& name, int32_t* slot, uint64_t* uid,
                     std::shared_ptr<void>* hold);
    std::vector<std::string> lora_names() const;
    /* A generator's adapters: a request names one or more adapter files at their strengths, and
     * gets the slot holding exactly that combination, composed into a free (or the least recently
     * used idle) slot when none holds it yet. `note` says what the composition left out or
     * approximated, for the reply. RAD_E_NOTFOUND names an adapter neither --lora nor --lora-dir
     * provides; RAD_E_FULL means every slot is held by running requests. */
    struct LoraUse { std::string name; double weight = 1.0; };
    int gen_lora_acquire(const std::vector<LoraUse>& uses, int32_t* slot,
                         std::shared_ptr<void>* hold, std::string* note, std::string* err);
    /* The adapter files a generator request may name: --lora's and those under --lora-dir. */
    std::vector<std::string> gen_lora_names() const;
private:
    /* A generator's adapter files by name (--lora, POST /v1/load_lora_adapter, --lora-dir), opened
     * once and kept mapped; compositions read them when a combination is put in a slot. */
    int gen_lora_open(const std::string& name, std::shared_ptr<const lora::AdapterFile>* out,
                      std::string* err);
    int gen_lora_start();
    /* Every rank's packed bytes into `slot` of its pools, each rank on a stream of its own. */
    int lora_copy(int slot, const std::vector<std::vector<lora::PackedSite>>& packed,
                  std::string* err);
    bool                        lora_gen_ = false;
    std::unique_ptr<lora::KeyMap> lora_keys_;
    mutable std::mutex          lora_lib_mu_;
    std::map<std::string, std::pair<std::string, std::shared_ptr<const lora::AdapterFile>>> lora_lib_;
private:
    std::atomic<uint64_t>      lora_epoch_{0};   /* step-loop iterations, for slot reuse */
    lora::SlotTable            lora_table_;      /* reads lora_epoch_, so declared after it */
    /* Serialises loads: a slot is reserved, filled on every rank and published by one load at a
     * time. Requests and unloads go to the table alone and never wait for a load's copy. */
    std::mutex                 lora_mu_;
    std::set<std::string>      lora_targets_;
    /* --host-headroom-mib in bytes: the host RAM startup leaves free for the system when it
     * pins host memory (engine_bringup.cpp). 4 GiB suits a busy server; a small host wants to
     * leave less to make room for its tiers, which is why it is a flag and not a constant. */
    int64_t host_headroom_bytes() const { return cfg_.host_headroom_mib * ((int64_t)1 << 20); }
    /* Resolves --embedding-placement, --vision-tower-placement and --ngram-placement into Config
     * before the card is split (engine_bringup.cpp describes how auto chooses). `wfs` is every
     * rank's footprint, read for its towers. `host_late` is the pinned host memory startup
     * allocates after the tables and outside every pool (the checkpoint store, the host
     * activation arenas), which a table pinned in host memory must leave room for. */
    int resolve_table_placement(const std::vector<VramFacts>& facts,
                                const std::vector<int64_t>& emb_bytes,
                                const std::vector<WeightFootprint>& wfs, int64_t kv_floor,
                                int64_t ngram_bytes, bool ngram_device, bool ngram_host,
                                int64_t host_late);
    /* --ngram-placement ram: one copy of the container's [src, src + n) at file offset `foff`,
     * shared by every rank. Locked for the host gather, or pinned for a device kernel to read
     * over the link (`card`); with ram=DIR the pinned copy is a file other engines map too. */
    int copy_table(const uint8_t* src, int64_t n, int64_t foff, bool card, void** out,
                   std::string* why);
    /* An auto-chosen pinned copy failed: move every rank's n-gram gather to the host. */
    bool ngram_gather_to_host();
    /* The table copies: locked ones as [base, base + bytes), pinned ones as rad_dev_alloc
     * RAD_MEM_HOST_MAPPED ranges, and the container address each copies. Freed in ~Engine after
     * the ranks that read them are gone. */
    std::vector<TableCopy> table_copies_;
    std::vector<void*> card_copies_;
    /* The files behind the card copies made under --ngram-placement ram=DIR. Closed after the
     * copies are freed, because the holder that leaves last deletes the file. */
    std::vector<TableShare> table_shares_;
    std::vector<std::pair<const void*, void*>> table_copy_of_;
    /* --ngram-placement disk=DIR: the table's own file, mapped read-only in place of the
     * container's range (table_file_map); unmapped in ~Engine. */
    std::vector<TableCopy> table_files_;
    std::vector<const void*> table_file_src_;   /* the container address each of table_files_ replaces */
    int table_file_map(const uint8_t* src, int64_t n, int64_t foff, void** out, std::string* why);
    /* --expert-profile: the decode ranking loaded once, before any rank plans, and handed to every
     * rank's planner in place of the container's activation profile. */
    std::vector<RadFileProfile> expert_profile_;
    int load_weights();
    int configure_kv();
    /* Resolves --checkpoint-slots auto for snapshots of `slot` bytes (`what` names their kind). */
    int size_checkpoint_store(int64_t slot, const char* what);
    /* Maps the step's logits rows back to the sequences that wanted them. Not the identity: a
     * mid-prompt prefill chunk produces no row, and a speculative verify produces 1 + n_spec. */
    struct StepOut {
        std::vector<Request*> reqs;       /* the requests that wanted a row, in row order */
        std::vector<int32_t>  first_row;  /* [n_seq] that entry's first row, or -1 */
        /* Leading logits rows the sampler reads. RadBatch::n_out also counts the KL mode's scored
         * rows after them (Request::score). */
        int32_t               n_rows = 0;
        std::vector<int32_t>  rows;       /* [n_out] the device's answer, copied back */
        int32_t*              rb = nullptr;   /* the pinned readback collect_issue filled */
        std::vector<float>    lg;         /* the first row's logits, at -vv */
        std::vector<int32_t>  token;      /* [n_seq] */
        std::vector<int32_t>  accepted;   /* [n_seq] */
        std::vector<uint8_t>  eos;        /* [n_seq] */
        /* [n_rows] each sampled row's logprobs, for the rows of requests that asked for them;
         * empty on a step with none. */
        std::vector<TokenLogprobs> lp;
        /* The ids' copy recorded tok_end_ ahead of the drafter's passes: collect_step waits for
         * it alone, and the step loop for step_end_ after the commit. */
        bool                  early = false;
        /* [n_seq][RAD_SCHED_MAX_SPEC] on a tree step (StepPlan::spec_is_tree): each entry's
         * accepted nodes in commit order (accept_tree's path). Empty on a chain step. */
        std::vector<int32_t> path;
        /* RADIANCE_DRAFT_FORCE_AL (sched/force_al.h): the draw key the step's ADV_ACCEPT ran with (its RadBatch::step),
         * which collect_step reads so the host's forced count is the card's; fal_has false = no ADV_ACCEPT was issued. */
        uint32_t             fal_key = 0;
        bool                 fal_has = false;
    };

    /* The text frontend, loaded from the container. The sampler's grammars walk `vocab_view_`,
     * which references `vocab_` and must not outlive it. */
    std::shared_ptr<const Vocab> vocab_;
    std::unique_ptr<VocabView>   vocab_view_;
    /* The container's second vocabulary (rad-convert --tokenizer2), which an image generator that
     * declares `aux_tokens` reads its prompt through; null without one. */
    std::shared_ptr<const Vocab> aux_vocab_;

    /* The chunk geometry, resolved once and shared: the prefix cache needs the checkpoint interval
     * at configure time and the scheduler the whole geometry at init. Resolving it separately
     * would let the cache use the raw interval while the scheduler uses the rounded one. */
    ChunkGeometry                 geo_;

    /* One scheduler for every rank: one decision per step, one batch, shared by pointer. */
    Scheduler                     sched_;
    /* tp8 S5: a two-node pipeline's lanes (core/sched/lanes.h, engine_lanes.cpp): lane 0 is sched_,
     * lanes 1.. these, each with its own builder and slab; empty on one lane. `lsched()` is the lane
     * the step loop is working on (the trunk step, its drafter passes, its commit), `issue_sched_`
     * the lane whose batch the ranks issue (rank_loop's batch_for). Both are sched_ on one lane. */
    std::vector<std::unique_ptr<Scheduler>> lane_sched_;
    LaneSet                       lanes_;
    int                           n_lanes_ = 1;
    Scheduler*                    cur_sched_ = &sched_;
    std::atomic<Scheduler*>       issue_sched_{ &sched_ };
    Scheduler& lsched() { return *cur_sched_; }
    const Scheduler& lsched() const { return *cur_sched_; }
    Scheduler& sched_of(int lane) { return lane <= 0 ? sched_ : *lane_sched_[(size_t)(lane - 1)]; }
    /* The step loop works on lane `l` (lsched, the plugin's view of the pass: rad_pp_info). */
    void lane_select(int l);
    std::unique_ptr<IKVManager>   kv_iface_;
    std::unique_ptr<IPrefixCache> pc_iface_;

    /* The release point. Width is tp + 1: the scheduler thread also takes part. */
    std::unique_ptr<RankBarrier>  barrier_;
    std::atomic<const RadBatch*>  step_batch_{nullptr};
    /* What a release asks the ranks to issue: the forward pass and its sampler (kIssueAll), the
     * forward pass alone (kIssueModel: the next step's, issued before this one is read back), or
     * that pass's sampler alone (kIssueSampler, once the host has committed its inputs). Every
     * release must set it; a stale value would make a draft pass issue only its sampler. */
    enum { kIssueAll = 0, kIssueModel = 1, kIssueSampler = 2,
           /* tp8 S4: a pipeline follower's pass: the model and the tiering behind it, no sampler */
           kIssueFollower = 3 };
    std::atomic<int>              issue_what_{kIssueAll};
    std::atomic<int>              step_status_{RAD_OK};
    std::atomic<bool>             stopping_{false};
    /* The error the step loop ended on; RAD_OK while running or after a clean stop. Written once
     * by fail_loop(); read by the server watcher to stop HTTP and by serve() to return it. */
    std::atomic<int>              loop_status_{RAD_OK};
    int  fail_loop(int st);

    /* This step's scored rows (Request::token_scores): a logits row and the result it fills.
     * Written by the scheduler thread while the ranks are parked, read by them during the step,
     * consumed by collect_step. */
    std::vector<std::pair<int32_t, TokenScores*>> score_rows_;
    /* A scored step (RadBatch::score_only): the plugin ran no lm_head, and the candidates' logits
     * come from the hidden rows and the head table's rows at `score_ids_` (every scored row's
     * candidates, sorted and unique), both read back into `score_host`. */
    bool                 score_only_ = false;
    std::vector<int32_t> score_ids_;
    int64_t              score_embd_ = 0;
    int  stage_scored_rows(const StepPlan& plan, const StepOut& so, std::vector<uint64_t>& cancel);
    int  issue_scored_rows(Rank& r);
    int  collect_scored_rows();

    /* Gate for the sampler's host work, which runs while the device executes the model.
     * Staging sampler parameters (and, with a grammar, a whole-vocabulary mask per draft
     * position) touches no stream: Sampler::run issues every upload on the rank thread. So the
     * ranks enqueue the model first, the scheduler runs build_step meanwhile, and the ranks wait
     * here before enqueueing the sampler chain. One-shot per step, reset while the ranks are
     * parked at the release, so no rank can see a stale ready flag. */
    std::mutex                    build_mu_;
    std::condition_variable       build_cv_;
    bool                          build_ready_  = false;
    int                           build_status_ = RAD_OK;

    /* Scratch for the checkpoint copies: one sequence's state slots, reused so the step path
     * does not allocate. See state_slots_of. */
    std::vector<int32_t>          ckpt_slots_;
    std::vector<int32_t>          ckpt_win_;    /* KVManager::window_rows, same reuse */
    bool state_slots_of(uint64_t seq, std::vector<int32_t>* out) const;

    int  load_vocab();
    int  declare_sampler(int rank, RadBuilder* b, int64_t logits_width, bool sizing = false);
    /* The build context for every declare of rank `rank` at `max_tok`; the real declare and the
     * arena's sizing declares differ only in max_tok. */
    RadBuildCtx build_ctx(int rank, int64_t max_tok) const;
    void probe_arena_levels();
    int  step_loop();

    /* ---- tp8 S4: the two-node pipeline (engine_node.cpp, abi/rad_pp.h). Unused on one machine
     * (Config::pp_nodes 1): every member is null or zero and no line below runs. */
    std::unique_ptr<net::NodeLink> pp_link_;
    /* this node's rings, by ring index (lane * RAD_PP_N_RINGS + crossing; tp8 S5) and role */
    RadPpRing* pp_send_[RAD_PP_MAX_RING_IX] = {};
    RadPpRing* pp_recv_[RAD_PP_MAX_RING_IX] = {};
    int64_t    pp_ring_cap_[RAD_PP_MAX_RING_IX] = {};
    /* The leader: a trunk build made and not yet shipped (it crosses at its release, with the
     * switches and the PSK plan prepare_release applied). One a lane (tp8 S5); [0] on one lane. */
    bool       pp_trunk_pending_[RAD_PP_MAX_LANES] = {};
    int64_t    pp_steps_shipped_ = 0, pp_builds_shipped_ = 0;
    /* tp8 loop D35 (DECODE round 26; counters only): the leader host's part of a decode lane's chain -- a decode step's collect
     * returned -> the lane's next decode step shipped (commit, drafter finish, plan, release, head issue: the time no part of
     * this lane's chain is on either card), and the collect's own wait for the card; a 0.1-ms histogram for the p50 */
    uint64_t   dch_collect_ns_[RAD_PP_MAX_LANES] = {};
    int64_t    dch_n_ = 0, dch_wait_n_ = 0;
    double     dch_ms_ = 0, dch_max_ms_ = 0, dch_wait_ms_ = 0;
    uint32_t   dch_hist_[512] = {};
    void       dch_note_head(int lane, const RadBatch* b);
    std::string dch_text() const;
    /* tp8 loop D60 (RADIANCE_PP_POST_PHASES=1, the leader's lane loop; a log line only -- unset: nothing is timed, no line): D35's
     * chain by phase, from a decode lane's collect to its next decode head's issue (engine_lanes.cpp pph_*), and how often another
     * lane's X2 had landed when this lane's drafter ended (that lane's tail then waits behind the whole host path; the ms from the
     * drafter's end to the head's issue = the leader card's gap if nothing else was queued) */
    struct PostPhases {
        enum { kCommit, kDwait, kFinish, kBook, kLoop, kPlan, kShip, kIssue, kHost, kAll, kN };
        static constexpr int kBins = 1000;   /* 0.01-ms bins; the last one holds >= 9.99 ms */
        struct Acc {
            int64_t  n = 0, n_dend = 0, n_x2w = 0;
            double   ms[kN] = {}, x2w_ms = 0;
            uint32_t hist[kN][kBins] = {};
            void add(const double* v, bool dend, bool x2w);
            double p50(int k) const;
        };
        /* a lane's open chain (ns): 0 collect, 1 commit, 2 the drafter's end seen, 3 drafter finish, 4 bookkeeping, 5 plan start,
         * 6 plan end, 7 shipped; 0 = no chain open */
        uint64_t t[RAD_PP_MAX_LANES][8] = {};
        bool     dend[RAD_PP_MAX_LANES] = {}, x2w[RAD_PP_MAX_LANES] = {};
        Acc      win, run;
        int64_t  win_drop = 0, run_drop = 0;   /* chains opened and not closed (the lane's plan found nothing, a BG step's head) */
        uint64_t win_t0 = 0;
        /* tp8 loop D78 (RADIANCE_PP_POST_PHASES=2): D60's 'release + ship' (t[6] plan end -> t[7] shipped) by part -- each part's END
         * mark on the engine thread: the lane loop after the plan, select + clears, the fn4 switches, psk_release, the draft lend / W,
         * the arena, the ranks' kv.follow, kvstream runs + bound (prepare_release), checkpoint restores, the band choice, the drafter
         * builds sent, the frame made, the frame sent (pp_ship), the notes up to the ship mark. The parts telescope to t[7] - t[6]. */
        enum { kRLoop, kRSel, kRSw, kRPsk, kRLend, kRArena, kRFollow, kRKvs, kRRestore, kRBand, kRDraftQ, kRFrame, kRSend, kRNote, kRN };
        struct RAcc {
            int64_t  n = 0, draft_frames = 0, frame_bytes = 0;
            double   ms[kRN] = {};
            uint32_t hist[kRN][kBins] = {};
            double   p50(int k) const;
        };
        int      level = 1;
        uint64_t rm[kRN] = {};                          /* the head being issued */
        int64_t  rm_draft = 0, rm_bytes = 0;
        uint64_t rl[RAD_PP_MAX_LANES][kRN] = {};        /* its lane's copy at the ship mark, read at the chain's close */
        int64_t  rl_draft[RAD_PP_MAX_LANES] = {}, rl_bytes[RAD_PP_MAX_LANES] = {};
        bool     rl_on[RAD_PP_MAX_LANES] = {};
        RAcc     rwin, rrun;
    };
    std::unique_ptr<PostPhases> pph_;
    uint64_t*   pph_rm_ = nullptr;                   /* tp8 loop D78: PostPhases::rm while a decode head with an open chain issues */
    void        pph_close(int lane);                 /* after the lane's head was issued */
    std::string pph_text(const PostPhases::Acc& a, int64_t drops, const char* when, double window_s) const;
    std::string pph_rtext(const PostPhases::RAcc& a, const char* when) const;   /* tp8 loop D78 */
    bool       pp_closed_ = false;
    /* tp8 dev D10 round 2: the step being shipped was issued ahead of its lane's collect (its frame's flags bit 1): its X1
     * lands only after the leader's tail of the step before it, so the follower issues its pass once X1 has landed */
    bool       pp_ship_ahead_ = false;
    /* The PSK plan psk_release handed the plugin for the step being released, for the follower. */
    bool       psk_last_valid_ = false;
    int64_t    psk_last_dec_ = 0;
    /* Lever PRB (PREFILL TEAM 1126 build round 1, RADIANCE_PP_PRB=1 at start): the prompt-resident body. While a lone prompt
     * has PSK body passes left (at least RADIANCE_PP_PRB_ROWS rows still to come), every rank of this node holds the routed
     * units of the layers below prb_layers_ in its slab: entered with one bulk Mover::prompt_swap (the coldest non-body
     * trunk units drop to their host copies, the body's pooled units are copied into their slots), left with the reverse
     * swap behind the prompt's last body pass (leader: at the last chunk's tail release, so the tail layers' units land
     * while the follower runs; follower: behind its last pass). Heat swaps are held meanwhile. Placement only. */
    int        prb_mode_ = 0;
    int64_t    prb_rows_ = 8192, prb_min_tok_ = 2048;
    int32_t    prb_layers_ = 0;
    int32_t    prb_end_ = INT32_MAX;     /* psk_release's pass end for the release being prepared */
    bool       prb_on_ = false;
    int        prb_exit_step_ = -1;      /* leader: the step whose tail release leaves */
    bool       prb_tail_rel_ = false;    /* leader: set by the lane tail releases around prepare_release */
    bool       prb_exit_now_ = false;    /* follower: leave behind the pass just issued */
    uint64_t   prb_last_ns_ = 0, prb_enter_ns_ = 0;
    struct PrbAcc { int64_t enters = 0, exits = 0, units_in = 0, units_out = 0, bytes_in = 0, bytes_out = 0, skips = 0;
                    double ms_in = 0, ms_out = 0;
                    int64_t topups = 0, topup_units = 0, topup_bytes = 0; double topup_ms = 0; } prb_acc_;
    /* Lever PTU (PREFILL TEAM 1126 build round 2, fn4 pp_prb_x bit 2): while PRB holds the body, the body units that went back
     * to the host since ENTER (the arena loan taken back from its lent slots at the first full-level pass) are swapped in again
     * at the next body release, the coldest non-body units the victims; both join the prompt's in / out lists, so LEAVE
     * restores the victims. Every rank parked. */
    int        prb_topup();
    int64_t    prb_topup_prompt_ = 0;    /* units topped up for the prompt being held (logged at LEAVE) */
    /* prefill15 lever PBS (RADIANCE_PP_PRB_STREAM_MIB=N, either node; unset / 0 = off): a PRB entry leaves up to N MiB a rank of the body's
     * pooled units pooled -- picked round-robin over the body layers, coldest first in a layer, so no layer leaves more than its share --
     * and drops that many fewer non-body units, which stay resident for the prompt's end (the follower's cone / the leader's tail). The
     * prefill stager streams the left units in each armed body pass; an unarmed pass reads them in place. Placement only. */
    int64_t    pbs_bytes_ = 0;
    struct PbsAcc { int64_t enters = 0, units = 0, bytes = 0; } pbs_acc_;
    /* Lever VHI (tp8 loop P161, fn4 pp_prb_x + 524288, the follower's): entries whose victims' line was printed, and how many with VHI on */
    struct VhiAcc { int64_t entries = 0, on = 0; } vhi_acc_;
    int        prb_bringup();
    int        prb_bringup_body();
    void       lrl_bringup();   /* lever LRL (tp8 loop P163 (e)): the leader's cuts, link hold and start line, behind PRB's bring-up */
    int        prb_release(const RadBatch* b, bool switches);
    int        prb_follow(const RadBatch* b, int32_t end, bool keep);
    int        prb_enter(const RadBatch* b, int64_t ahead, int how = 0);   /* how: 0 a head release, 1 PIE's idle entry, 2 PIE's top-up */
    int        prb_leave(const char* why, int fill_step = -1);   /* fill_step >= 0: lever TFL's fill, back behind that step's tail */
    /* Lever PIE (tp8 loop P132, core/place/prb_pie.h; RADIANCE_PP_PRB_IDLE_MS=N on the leader with RADIANCE_PP_PRB=1): the body
     * entered after N ms with nothing in flight (step_loop_lanes' idle branch); the next head release adopts it (a long prompt's
     * body pass, the body units the arena's recall dropped since topped up) or leaves first. And the swaps' copy line: rank 0's
     * transfer-stream ms and GB/s of each swap (Mover::prb_copy_time), read at the next release or idle tick. */
    uint64_t   pie_idle_ns_ = 0;          /* N ms in ns; 0 = off */
    uint64_t   pie_since_ = 0;            /* the current idle stretch's start (0: work in flight) */
    bool       pie_on_ = false;           /* the body is in from an idle entry, not yet adopted */
    const char* prb_copy_what_ = nullptr; /* the swap whose copy line is still to be read on rank 0 */
    struct PieAcc { int64_t enters = 0, adopted = 0, left = 0, topup_units = 0, copy_lines = 0, untimed = 0; double copy_ms = 0, copy_gib = 0; } pie_acc_;
    /* Lever PLG (tp8 loop D203, DECODE round 147; core/place/prb_pie.h; fn4 pp_prb_x + 67108864 x K, + 1073741824, the leader's):
     * PRB's body enters only while at most 2 x (K - 1) requests decode over the lanes (LaneSet::decoding); PLG-L also leaves a held
     * body above that + 2. The counts and the line (the first refusal at once, then at most one a 30 s, and at the stop). */
    struct PlgAcc { int64_t refused = 0, pie_left = 0, leaves = 0, max_dec = 0, last_dec = 0, printed = 0; uint64_t line_ns = 0; } plg_acc_;
    bool       plg_gate(int64_t* decoding);   /* true: PRB may enter now (off: always, no count taken) */
    void       plg_line(const char* why, bool force);
    /* Lever FPIE (tp8 loop R113, prb_pie.h fpie_idle_ns): PIE on the follower -- RADIANCE_PP_FOL_PRB_IDLE_MS=N at its start (ns
     * here; 0 = unset), else fn4 pp_prb_x bit 32 at 3,000 ms; follower_loop ticks prb_idle_tick between frames, prb_follow
     * adopts / leaves at the next run frame. */
    uint64_t   fpie_env_ns_ = 0;
    uint64_t   pie_idle_now() const;      /* the idle time in force on this node (the leader's PIE or the follower's FPIE) */
    /* Lever FEL (tp8 loop R113, prb_pie.h fel_mode / fel_splits): the follower's early leave between its last pass's body and
     * cone segments; RADIANCE_PP_FOL_EARLY_LEAVE=1 / 2 (+ the cone fill) at its start, else fn4 pp_prb_x bits 64 / 128. */
    int        fel_env_ = 0;
    int64_t    fel_n_ = 0, fel_fill_n_ = 0, fel_skip_n_ = 0;
    /* Lever IFL (tp8 loop R114, prb_pie.h ifl_on / ifl_act): the follower's idle fill -- at FPIE's idle entry its arena loan goes to
     * the allowance of the level a PRB body pass takes (ifl_loan, before the entry picks its victims) and the lent slots are
     * filled behind the entry's copies (ifl_fill), so the next cold's passes neither recall nor regrow the loan nor fill behind
     * themselves. fn4 pp_prb_x bit 512 (with FPIE); a leader ignores it. */
    struct IflAcc { int64_t entries = 0, grows = 0, shrinks = 0, units = 0, bytes = 0; double ms = 0; } ifl_acc_;
    /* Lever FRL (tp8 loop R114, prb_pie.h kFelRoll / fel_parts): FEL's leave rolled over the last pass's body segments -- behind
     * each body segment but the last, its layers' body units leave and victims (lowest cone layer first) take their slots. */
    struct FrlAcc { int64_t passes = 0, parts = 0, dropped = 0, back = 0, bytes = 0; double ms = 0; } frl_acc_;
    int64_t    frl_pass_back_ = 0, frl_pass_bytes_ = 0, frl_pass_parts_ = 0;   /* this pass's partial leaves (the FRL line) */
    /* Lever BVD (tp8 loop P170 step 2, prb_pie.h kPrbXBvd; the follower's): bvd_t_ = the band's first layer t - j while a tail band
     * last pass runs FEL / FRL's leaves with the bit on (INT32_MAX otherwise: every leave as before); this pass's held body units
     * (all ranks) and their bytes; the run's sums (the BVD line). */
    int32_t    bvd_t_ = INT32_MAX;
    int64_t    bvd_pass_held_ = 0, bvd_pass_bytes_ = 0;
    struct BvdAcc { int64_t passes = 0, held = 0, bytes = 0, back = 0, back_bytes = 0; } bvd_acc_;
    /* Lever FLH (tp8 loop R115, prb_pie.h kPrbXFlh): this pass's segments sent with the link hold word, the run's sums, rank 0's
     * unarmed holds at the last line (the FLH line) */
    int64_t    flh_pass_parts_ = 0, flh_acc_passes_ = 0, flh_acc_parts_ = 0, flh_holds0_ = 0;
    int        prb_leave_part(int32_t lo, int32_t hi, const char* why);
    int64_t    ifl_loan0_ = -1, ifl_loan1_ = -1;   /* rank 0's arena loan before / after the last IFL step (log) */
    int        ifl_loan();
    int        ifl_fill();
    /* Lever LIR (tp8 loop P153, PREFILL round 120, prb_pie.h lir_on; fn4 pp_prb_x + 262144 on the leader): at PIE's idle entry every
     * rank's arena loan is recalled to 0 (the full plan's allowance) before the entry picks its victims, so no body unit is placed in
     * (or left in) a lent slot that the cold's first head's arena_step would recall -- the decode before an idle gap leaves the leader's
     * loan at the decode level and that recall pooled body units PIE's ADOPT then topped up on the first head (DRIFT mxD1: 16k W16b
     * 772 units / 3.38 GiB, rank 0 38.7 ms of copies, chunk 0 134.9 vs 95.1 ms; 131k 3.43-5.43 GiB, chunk 0 128.5-186.0 vs 105.3 at
     * 0 B). The entries that recalled (rank 0's loan before, the bytes recalled on rank 0, all ranks), for the LIR line. */
    struct LirAcc { int64_t entries = 0, recalls = 0, bytes0 = 0, bytes = 0; double ms = 0; } lir_acc_;
    int64_t    lir_loan0_ = -1, lir_bytes_ = 0;   /* this entry's rank-0 loan before the recall, the bytes recalled over all ranks */
    double     lir_ms_ = 0;
    int        lir_loan();
    int        fel_now() const;
    bool       fol_would_arm(const RadBatch* b) const;   /* engine_node.cpp: fol_arena_step's arming rule, read only */
    int        prb_idle_tick(uint64_t now);
    void       prb_copy_line();
    /* prefill15 T2 (RADIANCE_PP_PRB_WINDOW, core/place/prb_window.h; 0 = off, the default): each PRB swap's copies on every rank's card
     * timeline with the passes that follow it (their span and their waits on its layer copies); one line a swap a rank once landed. */
    int        prbw_passes_ = 0;
    uint64_t   prbw_serial_ = 0;
    void       prbw_note(Rank& r, const std::string& what, int step);   /* behind each prompt_swap, ranks parked */
    bool       prbw_pass_begin(Rank& r, const RadBatch* b);            /* the rank thread, around run_step */
    void       prbw_pass_end(Rank& r);
    void       prbw_poll(Rank& r);                                     /* the rank thread: print what landed */
    /* Lever PEL (tp8 loop P133, RADIANCE_PP_PRB_EARLY_LEAVE=1 on the leader with RADIANCE_PP_PRB=1): the leader leaves right behind the
     * last chunk's HEAD (its issue returned; the restore copies gated behind the head's kernels) instead of at that chunk's tail
     * release, so the tail layers' victims land during the follower's last pass. */
    bool       pel_on_ = false;
    int64_t    pel_n_ = 0;
    int        prb_head_issued(const RadBatch* b);
    /* Lever HLE (tp8 loop P150, PREFILL round 119; fn4 pp_prb_x + 65536 on the leader): lane_head gives a plain head part's
     * prefill stager the layer end pp_cut_h (stager.h hle_head_layer_end) for that part's issue, then PSK's again; the prefill /
     * MIXED heads given the cut's end in place of a later PSK end (a body chunk's 21 too, where no routed layer lies between) and
     * their rows, for its line. */
    int64_t    hle_n_ = 0;
    int64_t    hle_rows_ = 0;
    /* Lever RGH (tp8 loop P152, PREFILL round 119; fn4 pp_prb_x + 131072 on the leader): arena_tick holds the activation arena's
     * loan where it is while lever PRB holds the body for a cold prompt -- the leader ticks the lend rule only after a step, so after a
     * long prompt the loan regrew inside the next 2,048-row-piece cold and its lent-slot fills shared the link with its body heads
     * (START 100: rank 0 175 units / 783.93 MiB every 16k cold, heads 1-3 +27..+64 ms over the steady 105.8 ms; the last head's
     * full-plan recall dropped them again). The regrows held this prompt (ticks, rank 0's most bytes held), for prb_leave's line;
     * the regrows held so far. */
    int64_t    rgh_ticks_ = 0;
    int64_t    rgh_bytes_ = 0;
    int64_t    rgh_prompts_ = 0;
    /* Lever TFL (tp8 loop P134, RADIANCE_PP_PRB_TAIL_FILL=1 on the leader, with PEL): PEL's leave also copies in the tail
     * layers' units that were pooled before the entry (PRB's leave restores only its victims), each class's coldest resident
     * body units dropped for them, so the prompt's last tail reads layers >= prb_layers_ from the card; the fill swaps back
     * at the first release or idle tick after that tail's issue (lane_tail_issue -> prb_tail_issued; the swap's gate orders
     * its copies behind the tail's kernels) once the leave's copy line is read, at the next entry, or 3 s idle after it. */
    bool       tfl_on_ = false;
    /* Lever TFL's picks for one rank (prb_leave's fill, lever LRL's arm); returns the tail candidates' count */
    int64_t    tfl_cands(Rank& r, int32_t nl, std::vector<int32_t>* fin, std::vector<int32_t>* fout);
    /* Lever LRL (tp8 loop P163 (e), PREFILL round 128, prb_pie.h lrl_on; fn4 pp_prb_x + 33554432 on the leader): PEL's leave + TFL's fill
     * rolled under the prompt's last head -- lane_head arms each rank's mover with the leave's parts at RADIANCE_PP_LRL_CUTS before the
     * ranks issue the head (lrl_arm_head) and takes their results behind it (lrl_disarm_head); the cuts (parsed at start), whether
     * the head's collectives take the link hold (RADIANCE_PP_LRL_HOLD, default on), the run's counts (the LRL line). */
    std::vector<int32_t> lrl_cuts_;
    bool       lrl_hold_ = true;
    bool       lrl_armed_ = false;
    struct LrlAcc { int64_t heads = 0, parts = 0, fired = 0, dropped = 0, placed = 0, bytes = 0, skipped = 0; } lrl_acc_;
    int        lrl_arm_head(const RadBatch* b, int band, int rband, bool snaph);
    int        lrl_disarm_head(const RadBatch* b);
    /* Lever CBL (tp8 loop P172, PREFILL round 128; COORDINATOR 05:43 28.11.; RADIANCE_PP_BAND_LEND=1 on the two-node leader with the
     * plugin's tail band declared): the static weights of the leader's band layers [t - j, t) (lever CBD's: decode at W(h, t) never
     * reads them) lent to the expert slab (Mover kLendBandW) while no band pass is in flight -- recalled (their bytes copied back) at
     * PIE's idle entry under pp_tband 6 and before any band head's ranks issue; lent again at a non-band head once every rank's
     * last band tail has completed (an event behind it) and no banded prompt is in progress. The run's counts (the CBL line). */
    bool       bw_capable_ = false;
    bool       bw_lent_ = false;
    int64_t    bw_inflight_ = 0;
    std::vector<char> bw_lane_;   /* a lane's step in flight is a band step (head issued, tail not yet) */
    uint64_t   bw_band_ns_ = 0;      /* the last band head's time: no lend within RADIANCE_PP_BAND_LEND_HOLD_MS of it (a cold's next chunk) */
    uint64_t   bw_hold_ns_ = 500000000ull;
    struct BwAcc { int64_t lends = 0, reclaims = 0, at_idle = 0, at_head = 0; double ms = 0; } bw_acc_;
    void       bw_bringup();
    int        bw_lend(const char* why);
    int        bw_reclaim(const char* why, bool at_idle);
    int        bw_head(int lane, int tband);   /* lane_head, every rank parked, before the ranks issue */
    int        bw_tail_issued(int lane);       /* lane_tail_issue, the ranks issued the tail */
    int        tfl_step_ = -1;            /* the step whose tail issue swaps the fill back; -1 = no fill out */
    uint64_t   tfl_ns_ = 0;               /* when the fill went out (an idle tick 3 s later swaps it back: an aborted prompt) */
    bool       tfl_tail_ = false;         /* that step's tail is issued: the next release / idle tick swaps the fill back */
    struct TflAcc { int64_t fills = 0, backs = 0, units_in = 0, units_back = 0, bytes_in = 0, bytes_back = 0; } tfl_acc_;
    int        prb_tail_issued(const RadBatch* b);
    int        tfl_back(const char* why);
    int        tfl_tick(bool force, const char* why);
    int        prb_tick_settle();
    /* Review F2 / F3: the follower's count of the leader's switch requests it took (fn4::follow);
     * the leader's ask of the follower (fn4::set_peer_check), one at a time. */
    uint32_t   pp_fn4_taken_[256] = {};
    std::mutex pp_ask_mu_, pp_ans_mu_;
    std::condition_variable pp_ans_cv_;
    uint64_t   pp_ask_seq_ = 0, pp_ans_seq_ = 0;
    int        pp_ans_verdict_ = 0;
    std::string pp_ans_why_;
    int  pp_peer_check(const std::string& name, int v, std::string* why);
    void pp_send_fn4_state();
    /* Review F4: the state slots the leader zeroed since its last trunk ship (group, slot); the
     * follower zeroes the same before the pass. */
    std::vector<std::pair<int32_t, int32_t>> pp_clears_;
    /* Review robustness 1(e): the drafter builds made since the last trunk ship, as their frames,
     * sent from the step loop before the next trunk (outside the scheduler's lock). */
    std::vector<std::tuple<int32_t, int32_t, std::vector<uint8_t>>> pp_draft_q_;   /* (step, lane, frame) */
    /* The step frame of build `b`: header + PSK plan + clears + wire in `out`, the span (the
     * builder's until its next build) in `span` / `span_n`. */
    int  pp_frame(const RadBatch* b, bool run, std::vector<uint8_t>* out, const char** span, int64_t* span_n,
                  int lane = 0);
    /* tp8 S6: the step's checkpoint restores (before the pass) and saves (after it) for the follower's
     * own state groups (the prefix cache's snapshots), and the KV-copy check (RADIANCE_PP_KV_CHECK). */
    int  pp_ck_list(std::vector<int32_t>* out, int lane = 0);
    /* P3 round 2 (review F1): `rows` = a save of only those layer rows of every group (KVManager's P70 row parts; null = the whole
     * save), `whole` = false for a part save before the frame's last one (no CONV patch, not counted as a save) */
    int  pp_ck_apply(const int32_t* q, int32_t n, bool save, const KVManager::RowParts* rows = nullptr, bool whole = true);
    /* ---- KVRAM (core/kvram): the leader's / one process's residency for the host-backed groups. kvram_step(lane)
     * runs beside restore_checkpoints: plans the lane's step (rank 0's tables, under the scheduler's lock), issues the
     * records on every rank's stream before the pass and keeps them for the lane's frame (pp_ck_list kind 2, which the
     * follower applies before its pass: kvram_apply_words). No-op when no group is host-backed. */
    int  kvram_step(int lane);
    int  kvram_apply_lists(const std::vector<KvramList>& lists);
    int  kvram_apply_words(const int32_t* q, int32_t n);
    int  kvram_configure();   /* after the carve: mirrors, maps, the kernel libraries' table, the residency plan */
    int  kvram_slot_agree(int64_t* tokens, int64_t* ix_tokens = nullptr);   /* tp8 pair: both nodes the smaller slot cache (net kKvramCap); KVIX's beside it */
    void kvram_verify(const char* when);
    /* VRAM audit 26.11. (track K, RADIANCE_KVRAM_LEND_PAIR=1): lever KSL's loan tick on a pipeline node, where loan_tick lends
     * nothing (a pipeline node lends no KV, lending_ stays false): the leader from its plan, the follower from the records it
     * followed; the mark first when the loan grows, the slabs first when it shrinks. The step thread, rank threads parked. */
    void kvram_pair_lend_tick();
    uint64_t kvram_lend_last_ns_ = 0;
    int64_t  kvram_follow_bad_ = 0, kvram_follow_checked_ = 0;   /* the follower's view vs its card's maps (verify) */
    KvramResidency kvram_;
    /* tp8 loop D143 (FINDINGS DECODE NOTE 11:08 26.11.): the leader's residency records not yet in a SENT frame, in kvram_step
     * order (the order the leader applied them). Every frame takes all of them when it is sent -- a held frame (a leader head in
     * segments, pp_ship_hold) at its release, not when it was made -- so the follower applies them in the leader's order: a
     * whole head issued between a segmented head's segments carries that step's records ahead of its own. Each list's spare
     * header word carries its step's order (seq) for the follower's count. RADIANCE_KVRAM_TEST_MUT=5 (tests only): the order
     * before -- each frame its own lane's records, a held frame its own at its first segment. */
    struct KvramWords { int64_t seq = 0; int lane = 0; std::vector<int32_t> w; };
    std::deque<KvramWords> kvram_q_;
    int64_t kvram_seq_ = 0;
    int64_t kvram_q_frames_ = 0, kvram_q_steps_ = 0, kvram_q_moved_ = 0;   /* leader: frames with records, steps' records sent, of
                                                                              them in another lane's (earlier) frame */
    int64_t kvram_fol_seq_ = 0, kvram_fol_lists_ = 0, kvram_fol_ooo_ = 0;  /* follower: newest seq applied, lists applied, lists
                                                                              older than one applied before them */
    bool    pp_frame_held_ = false;   /* pp_frame builds a held frame (pp_ship_hold): no records taken there (D143) */
    /* the leader: the records a frame of `lane` carries, appended to `out` in the leader's order (D143) */
    void kvram_take_words(int lane, std::vector<int32_t>* out);
    int64_t kvram_steps_ = 0, kvram_bad_ = 0, kvram_verified_ = 0;
    /* tp8 loop D138 (reads only): the step thread's KVRAM work (kvram_step: the records' walk + their launches on every rank) */
    int64_t kvram_host_ns_ = 0, kvram_host_max_ns_ = 0, kvram_host_n_ = 0;
    void pp_kv_check_send();
    int  pp_kv_check_recv(const std::vector<uint8_t>& body, uint64_t step, uint64_t form = 0);
    /* CRC-32C of a copied layer's blocks [first, first + count) on rank 0 */
    int  pp_kv_crc(int32_t group, int32_t slot, int64_t first, int64_t count, uint32_t* crc, int64_t* bytes);
    int  pp_kv_check_every_ = 0;
    int64_t pp_kv_checks_ = 0, pp_kv_bad_ = 0;
    /* tp8 build lane (lever KVF, fn4 pp_kvf N): the CRC over N threads -- a card group's bytes through two pinned staging buffers
     * (taken at the first such check, freed with the engine; a refused allocation keeps the pageable form), the CRC time kept by
     * the form that ran (0 serial, 1 KVF) for the line every 64 CRCs; nothing is kept or printed while pp_kvf is 0 */
    struct KvfStage {
        void* buf[2] = { nullptr, nullptr };
        int64_t bytes = 0;
        bool tried = false;
        ~KvfStage();
    } kvf_stage_;
    double kvf_ms_[2] = { 0, 0 }, kvf_max_ms_[2] = { 0, 0 };
    int64_t kvf_n_[2] = { 0, 0 }, kvf_bytes_[2] = { 0, 0 }, kvf_line_n_ = 0, kvf_hb_n_ = 0;
    bool kvf_seen_ = false;
    int  pp_kv_crc_kvf(int threads, bool hb, const char* base, RadStream s, int64_t bytes, uint32_t* crc);
    /* tp8 loop P97 (RADIANCE_PP_KV_CHECK_DUMP_KEEP=N beside RADIANCE_PP_KV_CHECK_DUMP=dir, debug): each (group, slot)'s last N dump
     * files kept, older ones removed; the follower also keeps the files of its LATEST differing check of each (group, slot)
     * (pp_kv_dump_held_). Unset: every dump file stays, as before. */
    int pp_kv_dump_keep_ = -1;   /* -1 unread, 0 off */
    std::map<std::pair<int32_t, int32_t>, std::vector<std::string>> pp_kv_dump_ring_;
    std::map<std::pair<int32_t, int32_t>, std::string> pp_kv_dump_held_;
    std::string pp_kv_dump_last_;   /* the file the last pp_kv_crc wrote ("" none) */
    /* tp8 loop P97 round 90 (debug, beside RADIANCE_PP_KV_CHECK_DUMP on the leader): each dump file gets a sibling .ref -- one byte a
     * block of the checked range, the block's class on the leader at the check (0 free, 1 held by a sequence only, 2 held by the
     * prefix cache only, 3 the cache's and a sequence's) -- so a differing block is named free (a check artefact) or live */
    void pp_kv_dump_ref(int32_t group, int64_t first, int64_t count, const std::string& bin);
    /* tp8 loop P97 round 90 (RADIANCE_PP_TIER_JOURNAL=path, either node, debug): every kTier frame this node sends / runs and every
     * KV-copy check it sends / compares, appended in order (kit/kvdumpdiff.py --journal reads it: which restore last wrote a
     * differing block, which write-back last read it). Unset: no file. */
    void pp_tier_journal(int64_t tag, int64_t seq, int64_t step, const int32_t* w, int64_t nw);
    /* tp8 loop P97 round 91 (RADIANCE_DEBUG_PP_INFLIGHT=1, the leader of a pipeline with lanes; debug): which blocks of the prefix
     * cache's groups each lane step in flight writes (its entries' rows [ctx_len, ctx_len + n_tokens), recorded at its head's
     * issue, dropped at its collect, before the commit), and two counts against them: blocks whose last reference went while
     * a step in flight writes them (KVManager's free hook, by entry point), and blocks a host-tier restore chain wrote while a
     * step in flight writes them. Either is F88's shape: a restore (unordered with the compute stream) into a block a pass
     * still in flight stores into. =2 is the control: a step's blocks are never dropped (every reuse counts). Unset: nothing. */
    int  dbg_inf_mode_ = -1;   /* -1 unread, 0 off, 1 on, 2 the control */
    std::mutex dbg_inf_mu_;
    std::vector<int32_t> dbg_inf_gi_;                     /* KV group -> its index below, -1 when no entry holds it */
    std::vector<int32_t> dbg_inf_g_;                      /* the cached groups (PrefixCache::entry_groups, distinct) */
    std::vector<std::vector<uint16_t>> dbg_inf_cnt_;      /* [group index][block]: steps in flight writing it */
    std::unordered_map<int64_t, std::vector<std::pair<int32_t, int32_t>>> dbg_inf_step_;   /* step -> (group index, block) */
    std::unordered_map<int64_t, std::string> dbg_inf_who_;                                    /* step -> lane / requests */
    int64_t dbg_inf_freed_ = 0, dbg_inf_restored_ = 0, dbg_inf_steps_ = 0, dbg_inf_max_ = 0, dbg_inf_logged_ = 0;
    std::map<std::string, int64_t> dbg_inf_sites_;
    void dbg_inf_init();
    void dbg_inf_record(int lane, const RadBatch* b);
    void dbg_inf_release(const RadBatch* b);
    void dbg_inf_restore_check(const std::vector<TierJob>& jobs, const std::vector<char>& ok);
    /* tp8 loop P97 round 91b: a write-back batch rank 0 is about to gather (its jobs' block ids) -- the blocks a step in flight writes
     * (F88 shape A: the leader's copy gathered before an in-flight piece's tail stored it) */
    /* tp8 loop P97 round 92 (RADIANCE_KV_TIER_WB_DEFER=1 / 2, leader): with `deferred`, the jobs whose blocks a step in flight writes
     * (=2: every entry's first write-back, the host control) move there instead of being counted -- the caller reports them back
     * unmoved, so the tier plans them again at a later tick */
    void dbg_inf_writeback_check(std::vector<TierJob>& jobs, std::vector<TierJob>* deferred = nullptr);
    int64_t dbg_inf_wb_ = 0;
    int     dbg_inf_defer_ = 0;            /* RADIANCE_KV_TIER_WB_DEFER (0 off, 1 on, 2 the host control) */
    int64_t dbg_inf_deferred_ = 0, dbg_inf_defer_ticks_ = 0;
    std::unordered_set<uint64_t> dbg_inf_ctl_;   /* =2: the entries deferred once */
    /* `locked`: the caller holds the scheduler's lock (flush_copies runs under it, as the prefix cache's flush_fn) */
    void dbg_inf_defer_report(std::vector<TierJob>& deferred, bool locked = false);
    /* tp8 loop P97 round 92 (debug, with the check on): the blocks of the write-back batch issued and not yet landed -- a lane step whose
     * write set holds one is counted at its head (W2: a later pass writes what the unfenced leader gather may still read) */
    std::vector<std::vector<uint16_t>> dbg_inf_wbp_;
    int64_t dbg_inf_wb2_ = 0;
    void dbg_inf_wb_landed(const std::vector<TierJob>& jobs);
    /* tp8 loop P97 round 92 (RADIANCE_KV_TIER_WB_FENCE=1, the node that plans write-backs; a switch, unset = today): every rank's compute
     * stream waits for its write-back gather as the follower's does (TierExec::fence_copy), so no later pass writes a block before the
     * gather read it; and the pending-block marks for the check */
    int     wb_fence_ = -1;   /* -1 unread, 0 off, 1 on */
    int64_t wb_fenced_ = 0;
    void wb_fence_issued(const std::vector<TierJob>& jobs, const std::vector<int>& st);
    std::string dbg_inf_owner(int32_t gi, int32_t block);   /* under dbg_inf_mu_ */
    static void dbg_inf_free_cb(void* ctx, int32_t group, int32_t block, const char* site);
    FILE* pp_tj_ = nullptr;
    int   pp_tj_state_ = -1;   /* -1 unread, 0 off, 1 on, 2 full (RADIANCE_PP_TIER_JOURNAL_MAX_MB reached) */
    int64_t pp_tj_bytes_ = 0, pp_tj_cap_ = 0;
    /* tp8 loop H1: the leader's checkpoint restores [0] / saves [1] this follower mirrored (pp_ck_apply) and their window rows,
     * named in its stop line */
    int64_t pp_ck_done_[2] = { 0, 0 }, pp_ck_rows_ = 0;
    /* tp8 loop P85 (lever HKT, RADIANCE_KV_TIER_PAIR=1 on both nodes with --prefix-cache-mib): the prefix cache's host KV tier
     * on a pipeline node. The leader plans as on one machine; each copy its ranks issue (a write-back batch, a restore chain)
     * crosses as a kTier frame in issue order (pp_tier_send) and the follower runs it on its own ranks at receipt
     * (pp_tier_apply). pp_tier_agree: both nodes pin the same slot count (the least) and copy batch. Off = today (the tier off
     * on a pipeline node). [0] write-back batches / [1] restore chains: frames, jobs (sent on the leader, run on the follower). */
    bool pp_kv_tier_ = false;
    int64_t pp_tier_frames_[2] = { 0, 0 }, pp_tier_jobs_[2] = { 0, 0 };
    int  pp_tier_agree(int64_t* slots, int64_t* max_copy);
    int  pp_tier_send(bool restore, const std::vector<TierJob>& jobs, const std::vector<char>* ok);
    int  pp_tier_apply(const std::vector<uint8_t>& body, uint64_t seq);
    void pp_tier_fence_line();
    /* tp8 loop P97 round 93 (the follower; lever HKT beside lever KVR): a slot's replicated window is written by rank 0's write-back
     * alone and read back by EVERY rank's restore, while each rank orders a restore only behind its own copies -- so ranks 1.. may
     * read a slot whose rank-0 gather has not landed (the leader reports a batch once its own ranks landed, then may drop and
     * restore the entry). pp_tier_wb_last_: the slots of the last write-back frame (rank 0 holds at most one batch out).
     * RADIANCE_PP_TIER_REP_WAIT (this node): unset / 0 = today, the hazard only counted (H, the stop line); 1 = such a restore
     * frame first waits for rank 0's copy to land; 2 = the host control: every restore of a slot of the last write-back frame
     * counts, landed or not, on any rank count (no wait). */
    std::unordered_set<int32_t> pp_tier_wb_last_;
    int     pp_tier_rep_wait_ = -1;
    int64_t pp_tier_hz_jobs_ = 0, pp_tier_hz_frames_ = 0, pp_tier_hz_waits_ = 0, pp_tier_rep_jobs_ = 0;
    double  pp_tier_hz_ms_ = 0;
    /* tp8 loop D85 (RADIANCE_PP_KV_CHECK_ROLL=K, leader env, with RADIANCE_PP_KV_CHECK=N): each check covers one K-th of every
     * copied layer's held blocks, a cursor a layer (pp_kv_roll_cur_, by kv_copies' order) walking [0, held top), so the whole
     * pool is compared every K checks at a K-th of the cost; the frame names the range (form 1) and the follower CRCs that
     * range. 0 = today's check of [0, held top) every time (form 0). */
    int pp_kv_check_roll_ = 0;
    std::vector<int64_t> pp_kv_roll_cur_;
    /* tp8 loop D85b (RADIANCE_PP_KV_CHECK_ROLL_PACE=1, leader env, with ROLL): each check also takes the blocks the layer's held
     * top grew by since its last check (pp_kv_roll_top_, -1 = none yet), so the cursor gains ceil(top / K) a check on the top and
     * a sweep ends within K checks however fast the pool grows (lq287: 0 full sweeps in 348 checks without it). 0 = D85's cursor. */
    bool pp_kv_roll_pace_ = false;
    std::vector<int64_t> pp_kv_roll_top_;
    /* tp8 loop P37 (RADIANCE_PP_KV_CHECK_DEFER=1, with RADIANCE_PP_KV_CHECK=N): under lanes a due check waits for a round
     * with no prompt rows in flight or waiting, up to N more trunk steps (engine_lanes.cpp), instead of draining the
     * pipeline inside a prompt. Off (0) = today's drain at once. */
    bool pp_kv_check_defer_ = false;
    /* Robustness 5: SIGTERM / SIGINT reached a follower (serve() installs the handler there). */
    bool pp_stop_requested() const;
    /* P3 (--pp-stages): 2..RAD_PP_MAX_NODES nodes; every rank > 0 is a follower stage (its loop: chain_loop on a chain) */
    bool pp_on() const { return cfg_.pp_nodes >= 2; }
    bool pp_leader() const { return cfg_.pp_nodes >= 2 && cfg_.pp_rank == 0; }
    bool pp_follower() const { return cfg_.pp_nodes >= 2 && cfg_.pp_rank != 0; }
    bool pp_chain() const { return cfg_.pp_nodes >= 2 && cfg_.pp_chain(); }
    /* ---- P3 (twelve cards, 26.11.2026; --pp-stages, abi/rad_pp.h RadPpChain): the chain of hops, its crossings, a link to
     * every other node (a mesh: the leader's control frames reach every stage directly; the crossings ride the link between
     * their two nodes). Empty on one machine and on --pp-cut's two nodes. */
    struct PpXing {                 /* crossing j (1 .. hops - 1): hop j - 1's node -> hop j's node, into layer `at` */
        int j = 0, at = 0, from = 0, to = 0;
        int peer = -1;              /* the other node, -1 when this node is neither end */
        int local = 0;              /* its index among the crossings of the link between its two nodes */
        int64_t row_bytes = 0;      /* the plugin's rad_pp_crossing_at (the leader's: X1 / X2) */
        int parts = 0;
        int64_t cap = 0;            /* the ring's payload capacity */
        RadPpRing* ring[RAD_PP_MAX_LANES] = {};   /* this node's ring of it a lane (send or receive), null where not an end */
    };
    std::vector<PpXing> pp_xing_;   /* by j - 1 */
    struct PpPeer {
        int peer = -1;
        net::NodeLink* link = nullptr;            /* pp_link_ (the leader's link to its first follower, a follower's to the leader) or own */
        std::unique_ptr<net::NodeLink> own;
        std::vector<int> xing;                    /* pp_xing_ indices it carries, in chain order (its local indices) */
        std::vector<RadPpRing*> send, recv;       /* by ring id lane * pp_link_k_ + local */
    };
    std::vector<PpPeer> pp_peers_;  /* one a other node, by its rank */
    int  pp_link_k_ = RAD_PP_N_RINGS;   /* ring ids a lane on every link: the most crossings any link carries (>= 2) */
    /* P3 round 2 (RADIANCE_PP_CHAIN_LINK=shm, two follower stages on one host): the receiver's ring files in
     * RADIANCE_PP_CHAIN_SHM_DIR, named by its nonce (rendezvous 2's own fact 'shm rings'); unlinked once every link is ready */
    uint64_t pp_shm_nonce_ = 0;
    std::string pp_shm_dir_;
    std::vector<std::string> pp_shm_files_;
    int  pp_chain_link_mode(int peer) const;   /* the data path to `peer`: 0 kernel TCP, 1 verbs, 2 a shared ring (P3 round 2) */
    /* P3 round 2 (the dry check's finding 19:55): stages sharing cards size their VRAM one after another -- RADIANCE_PP_COLOC_DIR (a
     * directory both see) + RADIANCE_PP_COLOC_AFTER=k[,k..] (the stages that size first): before its budget's reading a stage
     * waits for theirs to have allocated their pools (a marker each writes in the directory after plan()) */
    int  pp_coloc_wait();
    void pp_coloc_mark();
    void pp_coloc_unmark();
    /* the dry check's finding 20:48: everything this stage allocates on its cards after plan() -- the budget's fixed terms (arena
     * + its stage, the step slabs / staging incl. the lazy tier copies, queues, prefetch, drift) -- is held as one block a card
     * from before the marker until configure_kv is done, so a stage that sizes after the marker sees it as taken */
    int64_t coloc_later_ = 0;
    std::vector<void*> coloc_hold_;
    int64_t coloc_dev_at_mark_ = -1;
    void pp_coloc_release();
    int  pp_coloc_check();   /* at ready: this process's card bytes now against at the marker (RADIANCE_PP_COLOC_STRICT=1: over = refuse) */
    /* review round 2 R2-C: the run's id -- the leader's nonce, sent in its rendezvous-1 facts ('run nonce', node-own): the COLOC
     * markers are named by it (per chain, per run) */
    uint64_t pp_run_nonce_ = 0;
    /* review round 2 R2-B: the ring files this node made, each held open under LOCK_SH for the process's life, so a start's sweep
     * (pp_shm_sweep) removes only the files of a process that is gone */
    std::vector<int> pp_shm_fds_;
    void pp_shm_sweep(const std::string& dir);
    int  pp_chain_map_peer(PpPeer& P, const std::string* fact);   /* a shared link: map the peer's ring files as this node's send rings */
    PpPeer* pp_peer_of(int node);
    int  pp_chain_check();          /* pp_check's part for a chain */
    int  pp_chain_connect(const void* facts);   /* pp_connect's mesh and rendezvous 1 */
    int  pp_chain_rings();          /* pp_serve_setup's first part: the crossings and their rings */
    int  pp_chain_setup();          /* pp_serve_setup's rest: rendezvous 2, data paths, start, ready */
    std::map<uint64_t, std::vector<std::pair<int, std::string>>> pp_ans_multi_;   /* P3: every stage's answer to an ask (pp_ans_mu_) */
    int  pp_agree_min(uint16_t kind, const char* key, int64_t* value, const char* what);   /* every link: the least */
    int  chain_loop();              /* a follower stage of a chain: its ranges as passes, issued when their input landed */
    int64_t pp_chain_lanes_shipped_ = 0;
    /* The options a two-node node refuses or changes, before the devices are opened. */
    int  pp_check();
    /* The link and the first rendezvous, after the plugins load and before declare. */
    int  pp_connect();
    /* configure_kv, before any rank carves (review F1): both nodes send the tokens their ranks can
     * page and cap at the least, so every KV group holds the same block count on both. */
    int  pp_kv_agree(int64_t* least);
    /* After the scheduler's init in serve(): the rings, the second rendezvous (KV, the step
     * batch's layout, the crossings), the verbs path, the link's threads, the leader's build hook. */
    int  pp_serve_setup();
    /* The leader: every build crosses (BatchBuilder::Wire); a trunk step with `run`, at its
     * release. */
    int  pp_ship(const RadBatch* b, bool run, int lane = 0);
    int  pp_draft_flush();   /* the drafter builds queued since the last frame onto the link, in order (pp_ship's first part) */
    /* tp8 loop D79 (RADIANCE_PP_DRAFT_SHIP=1, the leader): pp_draft_flush also at a lane's drafter wait (lane_tail_finish), while the
     * host would idle on the card, not on the next head's path; the link's message order is the same (no frame goes out between a
     * drafter build and either point). Counted: flushes, builds sent there, ms in those sends */
    bool    pp_draft_ship_ = false;
    int64_t pp_dship_n_ = 0, pp_dship_builds_ = 0;
    double  pp_dship_ms_ = 0;
    /* tp8 loop D80 (RADIANCE_PP_POST_AHEAD=1, the leader, with RADIANCE_PP_ISSUE_AHEAD=1 on both nodes): a drafted decode lane's
     * next step planned right after its commit (Scheduler::step_next_post), its head released and its frame shipped while the
     * card still runs the step's drafter passes -- lane_tail_finish does it when the loop asks (pp_post_want_) and hands the
     * step back in pp_post_nb_. Counted: heads issued so, and why a tail went without (kPostWhy). */
    enum { kPostConf, kPostDraft, kPostEarly, kPostNext, kPostWhy };
    bool            pp_post_want_ = false;
    const RadBatch* pp_post_nb_ = nullptr;
    int64_t         pp_post_n_ = 0, pp_post_why_[kPostWhy] = {};
    double          pp_post_lead_ms_ = 0;   /* the head issued -> the drafter's end, as the host sees it (summed) */
    void pp_on_build(const RadBatch* b, int lane);
    /* tp8 S5: the plugin's view of the pass the ranks issue next (rad_pp_info): its lane and part. */
    void pp_set_pass(int lane, int part, int seg_l0 = 0, int seg_l1 = 0, int band = 0, int lflags = 0, int tband = 0, int rband = 0,
                     int rkeys = 0);
    /* tp8 loop P28 (RADIANCE_PP_BAND=1 on the leader, with the plugin's rad_pp_band k): whether a lane step's head runs as a
     * band pass -- a BG lane's step whose prompts are all fresh (ctx 0, no snapshot restore), run whole; its frame says so
     * (StepHdr flags bit 2), the follower's parts start at h + k */
    bool pp_band_on_ = false;
    int  pp_ship_band_ = 0;      /* the frame pp_frame makes now is a band pass's (flags bit 2) */
    int64_t pp_band_n_ = 0;
    int64_t pp_band_max_rows_ = 2047;   /* RADIANCE_PP_BAND_MAX_ROWS: a band step's rows at most */
    int  pp_band_step(int lane, const RadBatch* b);
    /* tp8 loop D36: the band the lane loop already chose for the step lane_head releases next (-1: lane_head asks
     * pp_band_step itself), so a step's band is decided once -- RADIANCE_PP_BAND_MIN_SEQS's count stays one a step */
    int  pp_band_pre_ = -1;
    int64_t pp_band_seg_n_ = 0;   /* tp8 loop D36: band steps whose head ran in segments (RADIANCE_PP_LEAD_SEG_BAND=1) */
    bool pp_band_off_ = false;    /* tp8 loop D36: fn4 pp_lead_seg + 256 at the step being planned -- no band pass */
    /* tp8 loop D39 (RADIANCE_PP_TAIL_BAND=1 on the leader, with the plugin's rad_pp_tail_band j; unset: nothing): the TAIL
     * band -- a BG lane's step of fresh prompts runs the follower over [h, t - j) (then only the band layers' window / KV
     * stores from its own last rows) and the leader's tail from t - j; its frame says so (StepHdr flags bit 3). The step's
     * j is kept by lane for its tail part (pp_tband_lane_). */
    bool pp_tband_on_ = false;
    int  pp_ship_tband_ = 0;     /* the frame pp_frame makes now is a tail band pass's (flags bit 3) */
    int64_t pp_tband_n_ = 0;
    int64_t pp_tband_off_n_ = 0;   /* step 2c: fresh BG steps fn4 pp_tband 0 kept W(h, t)'s */
    std::vector<int> pp_tband_lane_;
    int  pp_tband_step(int lane, const RadBatch* b, bool count = false);
    /* tp8 loop D39b (fn4 pp_tband 2 / RADIANCE_PP_TAIL_BAND=2): a prompt's LATER chunks run as tail band passes too while every
     * chunk of it so far did -- the leader then holds the band layers' keys of all its rows (its own band layer wrote them), the
     * follower its own (its key chain): pp_tband_seq_ = the sequences (KV keys) whose every chunk so far ran as one; pp_tband_note
     * keeps it at each step's head (any prefill entry of a step that is not a tail band pass, and every decode entry, drops its
     * sequence: safe both ways -- a dropped sequence only runs W(h, t)'s) */
    int  pp_tband_start_ = 1;
    int64_t pp_tband_cont_n_ = 0;   /* tail band passes with a later chunk (ctx > 0) in them */
    /* tp8 loop P170 (lever CBD, fn4 pp_tband 6 / RADIANCE_PP_TAIL_BAND=6): only a LONG COLD prompt's chunks band -- a prompt-only
     * step whose first-chunk entries belong to prompts of more than one chunk and at least RADIANCE_PP_TBAND_COLD_MIN rows
     * (default 8192), later chunks while every chunk so far banded (D39b's rule); single-chunk newcomers and decode never band */
    int64_t pp_tband_cold_min_ = 8192;
    int64_t pp_tband_cold_n_ = 0;      /* pp_tband 6: steps that ran as tail band passes */
    int64_t pp_tband_cold_keep_ = 0;   /* pp_tband 6: prompt-only steps kept W(h, t)'s (a short / one-chunk prompt among them) */
    std::unordered_map<uint64_t, uint8_t> pp_tband_seq_;
    void pp_tband_note(int lane, int tband);
    /* tp8 loop P41 (fn4 pp_rband / RADIANCE_PP_RBAND_EVERY on the leader, with the plugin's reverse band, rad_pp_rband l = h - 1;
     * unset: nothing): a lone prompt chunk's head may run as a REVERSE pass -- the leader's head over [0, l) (+ layer l's key chain),
     * the follower from l (its frame says so: StepHdr flags bit 5). Only a chunk whose every earlier row of its sequence crossed X1
     * in a prompt pass (the plugin's keys form) or ran a reverse pass, so the follower's copy of layer l's window is whole:
     * pp_rband_seq_ = such sequences (KV keys) and their chunk count; a decode entry or a prefix restore drops one. */
    int  pp_ship_rband_ = 0;      /* the frame pp_frame makes now is a reverse pass's (flags bit 5) */
    int  pp_ship_rkeys_ = 0;      /* step 5: ... crosses X1 in the keys form (flags bit 6) */
    int64_t pp_rkeys_n_ = 0;      /* step 5: lane steps that crossed X1 in the keys form */
    int  pp_rband_start_ = 0;     /* RADIANCE_PP_RBAND_EVERY's value (fn4 pp_rband -1 reads it) */
    int64_t pp_rband_n_ = 0, pp_rband_rows_ = 0, pp_rband_unclean_ = 0, pp_rband_end_ = 0;
    std::unordered_map<uint64_t, int32_t> pp_rband_seq_;
    int  pp_rband_step(int lane, const RadBatch* b, int* keys = nullptr);
    void pp_rband_note(int lane, int rband, int rkeys);
    int  pp_tband_of(int lane) const { return lane >= 0 && (size_t)lane < pp_tband_lane_.size() ? pp_tband_lane_[(size_t)lane] : 0; }
    int64_t pp_band_off_n_ = 0;   /* ... and the fresh BG steps it kept W(h, t)'s */
    /* tp8 loop D46 (fn4 pp_tband 3 / RADIANCE_PP_TAIL_BAND=3, with the plugin's tail COPY, rad_pp_tail_copy): the leader holds the
     * tail band layers' per-sequence state of EVERY sequence (each pass that is no tail band pass carries the band layers' KV rows
     * in X2 and the leader stores them), so a DECODE lane's step runs as a tail band pass too while a BG step is in flight
     * (pp_tband_bg_, set by the lane loop before each plan's head: a BG lane busy or holding a newcomer, D32 / D45's stretch) --
     * the follower's decode passes one band lighter in the follower-bound stretches, W(h, t)'s in the leader-bound clean ones.
     * pp_tcopy_seq_ = per sequence (KV key) its last row NOT written on the leader (core/sched/tcopy.h: -1 none; a snapshot
     * restore / cone replay is one); a decode lane's step runs as such a band pass only when every sequence of it is held. */
    int  pp_tband_copy_ = 0;         /* the plugin's copy form (rad_pp_tail_copy): 0 none, 1 every pass, R >= 2 a window */
    bool pp_tband_bg_ = false;
    int64_t pp_tband_dec_n_ = 0;     /* decode lanes' steps that ran as tail band passes (pp_tband 3) */
    int64_t pp_tband_dec_skip_ = 0;  /* ... and those a BG step was in flight for that a sequence of kept W(h, t)'s */
    /* tp8 loop D50 (fn4 pp_tband 4 / 4 + 1024 x N): a held decode step bands in a CLEAN stretch too (4), or only above N decoded
     * sequences there (4 + 1024 x N) -- at --pp-cut h,t+1 the band = W(h, t)'s decode, so where layer t runs follows the stretch
     * and the load */
    int64_t pp_tband_dec_clean_ = 0; /* decode lanes' band passes with no BG step in flight (pp_tband 4) */
    int64_t pp_tband_dec_low_ = 0;   /* clean-stretch decode steps 4 + 1024 x N kept W(h, t)'s at a load <= N */
    int64_t pp_tband_dec_seen_ = 0;  /* decode lanes' steps pp_tband_step judged (the cell's denominator) */
    std::string tband_text(const char* when) const;   /* the periodic / run-end counters line */
    /* tp8 loop D51 (fn4 pp_tband 5): the decode band follows the MEASURED bound -- the follower's recent card working share (its
     * heartbeat load report, RADIANCE_PP_LOAD_REPORT_MS on the follower) against the leader's own (RADIANCE_PP_NODE_IDLE on both):
     * band once the follower works more by > pp_bound_h_ permille over the last pp_bound_ms_, keep the layer on the follower once
     * the leader does, else the last decision; no fresh report -> 3's rule */
    int  pp_bound_ms_ = 200, pp_bound_h_ = 20;   /* RADIANCE_PP_TBAND_BOUND_MS / _H */
    int  pp_t5_wms_ = 200, pp_t5_wh_ = 20;       /* tp8 loop D65: the window / hysteresis the last judge used (the line's) */
    bool pp_t5_sw_ = false;                      /* ... from fn4 pp_tband_bound (else the start's) */
    int  pp_load_ms_ = 0;                        /* the follower: RADIANCE_PP_LOAD_REPORT_MS (0 = no report) */
    bool pp_t5_on_ = false;
    int64_t pp_t5_band_ = 0, pp_t5_keep_ = 0, pp_t5_fb_ = 0;
    double  pp_t5_lsum_ = 0, pp_t5_fsum_ = 0;
    bool pp_tband_by_bound(bool count);
    std::string t5_text(const char* when) const;
    std::unordered_map<uint64_t, int64_t> pp_tcopy_seq_;   /* core/sched/tcopy.h Gap: -1 all written, p the last gap */
    /* tp8 S5: the leader's step loop over lanes (engine_lanes.cpp), and its pieces. */
    int  step_loop_lanes();
    int  lane_head(int lane, const RadBatch* b);
    int  lane_tail(int lane, const RadBatch* b, StepOut& so, std::vector<uint64_t>& cancel, bool t_on);
    /* tp8 dev 1b (RADIANCE_PP_TAIL_AHEAD=1 with RADIANCE_PP_FOLLOWER_EMBED=1 at W(0, t)): a lane step's tail in three
     * releases -- its model part (X2's receive .. the head's logits, kIssueModel), issued while the lane before it is
     * still being collected; its sampler + drafter + step end (kIssueSampler once the model went ahead); its collect,
     * commit and drafter finish. lane_tail is the issue and the finish back to back, as before. */
    int  lane_tail_model(int lane, const RadBatch* b);
    int  lane_tail_issue(int lane, const RadBatch* b, StepOut& so, std::vector<uint64_t>& cancel, bool t_on,
                         bool model_done);
    int  lane_tail_finish(int lane, const RadBatch* b, StepOut& so, bool t_on);
    /* tp8 dev M9 (RADIANCE_PP_LEAD_SEG=k, the leader; the plugin declares the boundaries): a BG lane's step's leader parts in
     * layer segments with other lanes' parts between them -- its head [0, h) as segments [s0, s1) (the first takes the
     * release, the restores and holds the frame; the last ships it, then X1), its tail [t, n) as model-part segments, the
     * last one with the sampler, drafter and step end (lane_tail_issue from `tail_seg0_`, RAD_PP_SEG_END). */
    /* tp8 loop D64 (fn4 pp_lead_seg + 131072): `tband` = the step's tail band j decided by the lane loop (0 none): its frame
     * carries the tail band flag and its tail (whole) runs from t - j, as a whole head's step (lane_head) would. */
    int  lane_head_seg(int lane, const RadBatch* b, int s0, int s1, bool first, bool last, int band = 0, int lflags = 0,
                       int tband = 0);
    int  lane_tail_seg(int lane, const RadBatch* b, int s0, int s1);
    int  tail_seg0_ = 0;
    /* ... the held frame of the lane's step (pp_ship's bytes, built at its first head segment so it carries that release's
     * PSK plan and clears), sent at its last head segment */
    struct PpHeld { bool on = false; int32_t step = 0; std::vector<uint8_t> head, span; };
    PpHeld pp_held_[RAD_PP_MAX_LANES];
    /* tp8 loop P27 (RADIANCE_PP_LEAD_SEG_SHIP=1, with LEAD_SEG): the last head segment does not ship the held frame; the lane
     * loop ships it once that segment has run on rank 0's card (its X1 sent), so the follower never issues the pass into an X1
     * that is not sent yet and the decode frames issued between the head's segments reach it first */
    bool lseg_ship_ = false;
    int  pp_ship_hold(const RadBatch* b, int lane);
    int  pp_ship_release(int lane);
    /* tp8 loop D91 (lever SAI, fn4 host_spin + 4096, the leader): pp_ship(b, true, lane) around a whole head's issue -- the frame
     * made before the ranks are released (pp_ship_make: pp_frame where pp_ship calls it; the span stays in the lane builder's
     * ring, which nothing writes before this lane's next build), the drafter builds queued and the frame sent once they are back
     * (pp_ship_after), in pp_ship's message order. Counted: heads so issued, the ms the sends took after the issue (summed), the
     * builds sent there, and heads that shipped first because pp_ship owed a KV-copy check before the frame. */
    struct PpSai { bool on = false; int32_t step = 0; std::vector<uint8_t> head; const char* span = nullptr; int64_t span_n = 0; };
    PpSai   pp_sai_;
    int64_t pp_sai_n_ = 0, pp_sai_builds_ = 0, pp_sai_kv_ = 0;
    int64_t pp_sai_over_ = 0;   /* tp8 loop D91b: heads shipped first with the decode load over SAI's bound L */
    double  pp_sai_ms_ = 0;
    uint64_t pph_issued_ns_[RAD_PP_MAX_LANES] = {};   /* D60's issue mark of a lane's last head under SAI (0: the chain's close) */
    bool pp_ship_kv_due(bool run) const;
    int  pp_ship_make(const RadBatch* b, int lane);
    int  pp_ship_after();
    bool pp_sai_load_ok();   /* tp8 loop D91b: SAI's load bound (fn4 host_spin + 8192 x L) lets this head ship after its issue */
    std::string pp_sai_text() const;
    bool tail_ahead_ = false;
    int64_t tail_ahead_n_ = 0;   /* model parts issued ahead */
    /* tp8 MERGE (fn4 pp_merge, the leader's; RADIANCE_PP_MERGE its start value; core/sched/lanes.h merge_into / split_from):
     * bit 1 the decode lanes run as ONE lane (lane 0) while a BG lane has a step in flight or a newcomer in its inbox, split
     * back when none; bit 2 merged always; bit 4 with RADIANCE_PP_LEAD_SEG, BG steps run their leader parts in segments only
     * with the merge on; bit 8 no BG leader segments at all; bit 16 hold kept-home newcomers while merged. 0 = today. Read by step_loop_lanes at the top of every round. */
    std::atomic<int> pp_merge_{0};
    /* tp8 MERGE: fn4 pp_merge_ms (RADIANCE_PP_MERGE_MS) -- the lanes stay merged this many ms after the last BG work; bit 16 of
     * pp_merge: while merged, D11's hold (RADIANCE_PP_MERGE_HOLD_MS, default 1500) for a newcomer the BG lanes have no room for */
    std::atomic<int> pp_merge_ms_{0};
    /* tp8 MERGE bit 32: the lanes whose steps run as relay (BG) steps now -- their frames carry StepHdr flags bit 8, and the
     * follower runs such a pass in segments as a BG lane's */
    uint32_t pp_relay_mask_ = 0;
    int  lanes_init(const std::vector<BatchBuilder::RankIO>& rio);
    void lanes_note(int64_t lane_steps, int64_t rounds_two);
    /* Stage busy stamps (RADIANCE_PP_STAMPS=path): every pass's host issue-to-done interval on this
     * node, for the throughput check (both stages busy at once). Host backend only: there a pass runs
     * on its rank threads, so issue..join is its run. */
    FILE* pp_stamps_ = nullptr;
    uint64_t pp_stamp_n_ = 0;
    /* tp8 loop D37 (with RADIANCE_PP_STAMPS, the leader): a whole head part's issue on rank 0's thread -- set by lane_head before
     * the release, the times written by rank 0 (its run_step's entry and return), read after the join (the barrier orders
     * both); lane_head stamps them as 'hiss LANE STEP entry return' beside the 'head' stamp (release .. X1) */
    bool hiss_want_ = false;
    uint64_t hiss_t0_ = 0, hiss_t1_ = 0;
    void  pp_stamp(const char* what, int lane, int step, uint64_t t0, uint64_t t1);
    /* tp8 loop P7 (RADIANCE_PP_PF_TIMELINE=1, the leader): a lone prefill's chunks on rank 0's card -- card-local event
     * times around every head and tail part, the host's time a chunk -- one line a prompt at its first token
     * (engine_lanes.cpp). Owned by step_loop_lanes; null when off. */
    struct PfTimeline* pf_tl_ = nullptr;
    /* tp8 dev D8 (RADIANCE_PP_NODE_IDLE=1, either node): rank 0's card in parts / between parts / waiting for the other
     * node's crossing, a line a minute (core/pp_nodeidle.h). Owned by the node's step loop; null when off. */
    struct PpNodeIdle* pp_ni_ = nullptr;
    int  pp_node_idle_open(std::unique_ptr<struct PpNodeIdle>* own);
    /* The follower's step loop: replay the leader's builds, run the trunk steps, until the leader
     * stops (0) or the link fails (negative). */
    int  follower_loop();
    void pp_close(const char* why);
    /* tp8 loop P8: RADIANCE_PP_SEND_SPLIT's mode (0 / 1 / 2) and, at close, mode 2's check of the shares */
    static int pp_send_split();
    /* tp8 loop P10 (RADIANCE_PP_SEND_ASYNC): the row floor of a payload that crosses from a side stream (0 = off), and
     * the card staging buffer it needs on this node's sending rank (0 when off) */
    static int64_t pp_send_async_rows();
    int64_t pp_send_async_bytes() const;
    void* pp_stage_dev_ = nullptr;
    /* tp8 loop P10b (RADIANCE_PP_RECV_ASYNC): the row floor of a payload taken through a card staging buffer from a side
     * stream (0 = off), and the staging buffer every rank of this node needs for it (0 when off) */
    static int64_t pp_recv_async_rows();
    int64_t pp_recv_async_bytes() const;
    /* tp8 loop P46 (RADIANCE_PP_SEND_ASH): the row floor of a row-sharded share that crosses from a side stream through its
     * rank's card staging buffer (0 = off), that buffer's bytes (every rank of this node; 0 when off), and fn4 pp_send_ash's
     * value written into this node's send rings (between steps) */
    static int64_t pp_send_ash_rows();
    int64_t pp_send_ash_bytes() const;
    void pp_ash_apply();
    int pp_ash_on_ = -1;
    void pp_split_note();
    /* P3 round 2: the async paths on a chain stage -- this node's send / receive rings whatever the form (two nodes: the X1 / X2
     * arrays; a chain stage: every crossing it sends / receives, every lane), the largest of its crossings in one direction (the
     * staging buffers' size), and the send-side words written into its send rings (a shared ring's sender maps it only after
     * rendezvous 2, so a chain stage writes them again then) */
    std::vector<RadPpRing*> pp_my_rings(bool sends) const;
    bool pp_dir_max(bool sends, int64_t* row_bytes, int* parts) const;
    void pp_async_fill_sends();
    std::vector<void*> pp_ash_stage_;
    int64_t pp_ash_stage_bytes_ = 0, pp_stage_dev_bytes_ = 0;
    /* Issue the copy of the step's sampled ids to the host, then wait for and interpret them.
     * Split so the copy is issued before draft passes overwrite the ids. With `fence` the copy
     * records tok_end_, so the wait for the ids skips the passes (StepOut::early). */
    int  collect_issue(StepOut& so, bool fence = false);
    int  collect_step(const RadBatch* b, StepOut& so);
    /* `row`'s logprobs for `token`, filed at `at` (default `row`): a tree verify emits a token from
     * its parent node's row but files it as the entry's j-th emitted token. */
    int  row_logprobs(StepOut& so, int32_t row, int32_t token, int32_t at = -1);
    /* The step's end on the card: after its last draft pass and the host readbacks, before the
     * step issued ahead. The engine waits on this event, not the stream, so the card runs the
     * next step while the host commits this one. */
    int  mark_step_end(const RadBatch* b, StepOut& so);
    RadEvent step_end_ = nullptr;
    /* The sampled ids' copy, ahead of the drafter's passes (collect_issue's `fence`). */
    RadEvent tok_end_ = nullptr;
    /* Whether the ids may be read before the drafter's passes end: not in KL mode, whose scored
     * rows are read from the logits after collection, nor for an embedding program. */
    bool     early_ids_ = false;

    /* ---- KV streaming's counters (engine.cpp, "KV streaming's counters"). Pinned, because a
     * device-to-host copy into pageable memory blocks the stream. */
    struct StreamRead {
        int64_t  resolves = 0, lookups = 0, misses = 0;
        int64_t  max_union = 0, max_misses = 0, max_claims = 0;
        int64_t  slots = 0, block_bytes = 0;
        bool     overflow = false;
        int32_t  group = -1;
    };
    std::vector<StreamRead> stream_prev_;   /* what metrics have already been charged */
    /* Pinned landing area for the copies: [n_kv_groups][16] i32, grown on first use. */
    int32_t*                stream_ctl_p_ = nullptr;
    size_t                  stream_ctl_n_ = 0;
    int  stream_probe_issue(const RadBatch* b);
    int  stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end);
    void stream_report(const char* when, const StreamRead& r, const StreamRead& prev);

    /* The draft head as declared (rad_declare_drafter), zeroed when no speculative window was
     * asked for. `kind` selects which of the two drivers below runs. `drafter_name_` owns the
     * string because RadDrafterDecl::name points into the Program. */
    RadDrafterDecl       drafter_{};
    std::string          drafter_name_;
    /* The block drafter's shorter block (rad_drafter_short_block), 0 when it has none or will not
     * run it (--draft-short-from 0, or auto for a chain). */
    int64_t              drafter_short_ = 0;
    bool                 short_on_ = false;     /* the short block runs now (block_shape) */
    /* --draft-short-from resolved at bring-up (auto: 0 for a chain, 2 for a tree). */
    int64_t              short_from_ = 0;
    /* tp8 loop D18: query passes (and their rows) at the short block and at the drafter's own, counted while a short block
     * is served (drafter_short_ > 0); the two-node pipeline's minute and stop lines print them. */
    int64_t              short_q_n_ = 0, short_q_rows_ = 0, long_q_n_ = 0, long_q_rows_ = 0;
    void                 short_block_line(const char* when) const;
    /* tp8 loop D19: the short block tiers (RADIANCE_DRAFT_SHORT_TIERS=N:S,..., leader env), from the highest load down: a
     * step that decoded >= `from` sequences (short_block_on's hysteresis, a state a tier) runs `block`; empty without the
     * env (then drafter_short_ / short_from_ / short_on_ serve as before). drafter_short_ is the first tier's block. */
    struct ShortTier {
        int64_t from = 0, block = 0, q_n = 0, q_rows = 0;
        bool    on = false;
    };
    std::vector<ShortTier> short_tiers_;
    /* tp8 loop D23 (fn4 draft_short_blk, leader): the short block of this many rows a sequence runs wherever the top choice
     * (--draft-short-from's tier, or the highest-load tier) would run its own; 0 = the start's. Query passes at it counted. */
    std::atomic<int>     short_blk_{0};
    int64_t              forced_q_n_ = 0, forced_q_rows_ = 0;
    /* DRAFTER track round 11, lever DHD (RADIANCE_DRAFT_HEAD_CUT=1, leader env, + fn4 draft_head_cut 1): the query pass at the drafter's own block
     * reads only the first D rows a block into its head (D = the head depth in force, below the block); the cut passes
     * and the head rows they left out, for the minute / stop lines (short_block_line). */
    bool                 head_cut_ = false;
    int64_t              head_cut_n_ = 0, head_cut_rows_ = 0;
    int64_t              head_cut_budget_ = 0;   /* lever VLH3 (DRAFTER round 128): cycles the budget kept from the cut */

    /* Serial driver (spec §10): `depth` dependent passes after the step commits, each embedding
     * the previous proposal. MTP, EAGLE and Medusa-serial have this shape. */
    std::vector<int32_t> draft_out_;   /* [rows][depth], what each pass proposed */

    /* Host side of every step-path readback (sampled tokens, draft proposals). Pinned, because a
     * device-to-host copy into pageable memory bounces synchronously through a staging buffer and
     * blocks on the whole stream; into pinned memory it is one more stream packet and the step's
     * own wait is the only wait. Grown on first use to the largest readback requested. */
    struct Readback {
        int32_t* p = nullptr;
        int64_t  n = 0;
        int32_t* reserve(int64_t count);
        ~Readback();
    };
    Readback             readback_;
    /* Embedding program (rad_declare_pooled): no sampler; a step's answer is the pooled buffer's
     * first n_seq rows. `pooled_host_` is their pinned landing area, [max_seqs, pooled_dim_] f32;
     * collect_pooled copies them behind the step and hands each row to its sink after the
     * step's one wait. */
    bool                 embedding_ = false;
    int64_t              pooled_dim_ = 0;
    float*               pooled_host_ = nullptr;
    int  collect_pooled_issue(const RadBatch* b, StepOut& so);
    int  collect_pooled(const RadBatch* b, StepOut& so);
    /* A generator (rad_declare_generator, rad_declare_audio_generator,
     * rad_declare_video_generator, rad_declare_shape_generator): the driver that turns requests
     * into passes and the loop that runs them, replacing the scheduler and step loop
     * (engine_gen.cpp). Null for every other program. `img_gen_`, `aud_gen_`, `vid_gen_` and
     * `shp_gen_` are the same driver by its kind, for the endpoints; one of them is set when
     * `gen_` is. */
    std::unique_ptr<gen::IPassDriver> gen_;
    gen::Driver*                      img_gen_ = nullptr;
    gen::AudioDriver*                 aud_gen_ = nullptr;
    gen::VideoDriver*                 vid_gen_ = nullptr;
    gen::ShapeDriver*                 shp_gen_ = nullptr;
    int  gen_loop();
    /* Zeroes the state slots the KV manager granted since the last step, on every rank's stream,
     * before the step or pass that first reads them. */
    void clear_fresh_states();
    bool serial_drafting() const;
    int  advance_all(int mode, int round, bool from_proposal, int rows = -1);
    /* RADIANCE_DRAFT_FORCE_AL (sched/force_al.h; Qwen loop round 46, QUEUE Q88): MEASUREMENT ONLY -- a chain verify
     * accepts AL - 1 drafts on average (vLLM's minimum-variance schedule) instead of the agreed ones. fal_.on 0 = unset.
     * fal_key_ is the step number the next ADV_ACCEPT draws with (set by issue_*_drafter from the step, also stored in
     * its StepOut); fal_n_ / fal_a_ count verifies and forced drafts by the row's draft count (the host's, after the
     * cut), fal_cut_ the verifies a stop token cut below their draw; logged every 16,384 verifies and at the stop. */
    ForceAl  fal_{};
    uint32_t fal_key_ = 0;
    int64_t  fal_n_[kFalDepths] = {}, fal_a_[kFalDepths] = {}, fal_rows_ = 0, fal_cut_ = 0;
    void     fal_note(bool final_line);
    /* Before an ADV_ACCEPT: the key it and the step's collect_step draw with. */
    void     fal_arm(uint32_t step, StepOut& so) { fal_key_ = step; so.fal_key = step; so.fal_has = true; }
    int  issue_serial_drafter(int step, StepOut& so);
    /* The next step's forward pass, issued before this one is read back; null when the scheduler
     * wants this step committed first. See Scheduler::step_next. */
    int  issue_ahead(const RadBatch** out);
    /* The arena level and the followers' pools, before any release that runs a forward pass. */
    int  prepare_release(const RadBatch* b, bool switches = true);
    /* The fn4 values apply_pending handed over, to their owners (prepare_release; a pipeline's
     * follower after it applied the leader's requests). */
    void fn4_apply_changes(const int* sw);
    /* Lever PSK design 2 (ds41-psk2), at a step's release with every rank parked: the scheduler's plan for the step's
     * trunk pass to the plugin (fn4::psk_plan), and the pass's layer end to every rank's stager (INT32_MAX: every
     * layer, the default and every pass without a plan). */
    void psk_release(const RadBatch* b);
    /* Whether a step may be issued ahead: requires that the drafter, if any, runs on the card (the
     * prompt-lookup drafter reads the committed sequence). */
    bool pipelining_ = false;
    int  finish_serial_drafter(const StepOut& so);
    /* Handed from issue_serial_drafter to finish_serial_drafter: the drafting rows, the rounds
     * asked for, and the rounds that ran. */
    std::vector<Scheduler::SerialRow> serial_row_;
    int  serial_rounds_ = 0, serial_rows_ = 0, serial_done_ = 0;
    /* The StepSlots and end-of-generation ids on every rank, and the pinned host copy of rank 0's
     * slots the step reads back (sched/advance.h). */
    int  step_state_init();
    void step_state_fini();
    StepSlot*            slots_host_ = nullptr;

    /* --draft-coupling (engine_draft.cpp). The head declares `mtp_couple_draws` and
     * `mtp_couple_state`; the engine stages one draw per drafting row before the serial passes and
     * reads the states back once, then binds each to the verify row it will be coupled at. */
    bool     mtp_couple_ = false;
    rad_buf  couple_draws_buf_ = 0, couple_state_buf_ = 0;   /* rank 0's handles */
    std::vector<rad_buf> couple_draws_rank_;           /* the draws plane, by rank */
    int64_t  couple_rows_ = 0;                       /* the state plane's rows per round */
    RadMtpCoupleDraw*  couple_draw_stage_ = nullptr;   /* pinned [max_seqs] */
    RadMtpCoupleState* couple_readback_  = nullptr;    /* pinned [rounds, couple_rows_] */
    std::vector<RadMtpCoupleDraw> couple_by_card_;      /* the plan's draw per card slot */
    RadMtpCoupleState  couple_bound_[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
    bool couple_evidence_ = false;   /* the completed-verify line was written (once a process) */
    bool couple_host_note_ = false;  /* the host-domain counterpart was written (once) */
    bool couple_malformed_note_ = false;   /* a status -1 round was reported (once) */
    /* Lever SD (fn4 draft_sample; engine_draft.cpp). `couple_cycle_`: the drafter cycle in flight staged its draws
     * (draft_sample >= 1 when it was issued), so its states are read back and bound; otherwise nothing is staged,
     * read or bound, and a verify carries no coupled row (today's passes). The q_temp column a drafter may declare
     * (`mtp_couple_qtemp`, [rows, 1] f32: the request's temperature x the switch's scale), by rank, and its pinned
     * staging. The counters go to fn4::note_sample. */
    bool couple_cycle_ = false;
    bool couple_bind_note_ = false;        /* a readback that could not bind was reported (once) */
    std::vector<rad_buf> couple_qt_rank_;
    float* couple_qt_stage_ = nullptr;     /* pinned [max_seqs] */
    int64_t couple_n_samp_ = 0, couple_n_greedy_ = 0, couple_n_bound_ = 0, couple_n_malf_ = 0,
            couple_n_fallback_ = 0, couple_n_lookup_ = 0;
    void couple_note();
    /* `rows` are serial_row_ or block_row_ (Scheduler::SerialRow / BlockRow). */
    template <class Row> int stage_couple_draws(const Row* rows, int n);
    int  bind_couple(uint64_t seq, int i, int done, bool drafted, int32_t card);
    /* One INFO line at the first coupled verify that completed: the step, the live requests whose
     * rows carried a bound state, the kernel and its domain. Read from the sampler's build
     * snapshot after collect_step's wait, so it reports a finished verify, not an enqueue. */
    void couple_verify_evidence(int step);

    /* Step-time attribution, Debug only (see the barrier in step_loop): time per scheduler phase.
     * The nine phases sum to the whole step, including the readback, commit and drafter after the
     * join. */
    enum Ph { PH_PLAN, PH_BEGIN, PH_BUILD, PH_PRE, PH_RANKS, PH_SAVE, PH_COLLECT, PH_COMMIT,
              PH_DRAFT, PH_N };
    double phase_us_[PH_N] = {};
    int    phase_n_ = 0;
    std::chrono::steady_clock::time_point phase_t_{};
    void   phase_mark(int p);
    /* qfn-on-ds Q92 (FINDINGS F78): RADIANCE_LOG_STEP_HOST=<ms> -- one line a step of at least <ms> (0: every step) with this
     * step's phases, the scheduler's host note (Scheduler::HostNote) and the step's tail (tier pump, the ticks, the
     * publish) split; -1 off. engine.cpp's step loop only (not the lanes' loop). */
    double  phase_step_us_[PH_N] = {};
    double  step_host_ms_ = -1;
    double  tail_ms_[3] = {};
    void    step_host_line(const RadBatch* b);

    /* Block driver (spec §10): a context pass mirroring the step just run, then one pass that
     * fills every drafted position at once. DFlash2 has this shape. issue_block_drafter queues
     * both behind the step before its readback and finish_block_drafter publishes the proposals
     * after the commit, so the step can be issued ahead. */
    bool block_drafting() const;
    /* RadBuildCtx::draft_tree for every declare: decided once in declare() from the plugin's probe
     * (RadArchProbe::tree_pays). */
    bool draft_tree_ = false;
    int  block_pass(const RadBatch* db, const char* what, int step);
    /* A program's block drafter rides its window in the window snapshot: it stores its context
     * in the context pass right behind the trunk step, and the snapshot is saved after that. Only
     * where the trunk's window is snapshotted at all (window_snapshots): a full-attention trunk
     * takes no snapshot for a drafter's window alone. */
    bool drafter_window_snap(const Program& p) const {
        return cfg_.n_spec > 0 && p.drafter.kind == RAD_DRAFT_BLOCK && p.drafter.depth > 0 &&
               window_snapshots(p, cfg_);
    }
    /* The drafter's window rides in the window snapshot (KVManager::drafter_window_snapshot), so
     * the checkpoint save waits for its context pass (save_checkpoints). */
    bool drafter_snap_ = false;
    /* tp8 loop P70 (fn4 pp_snap_head, StepEntry::snap_head): `part` 0 = every snapshot of the step, whole (today); 1 = behind the
     * HEAD: only the snap_head entries, their head-layer rows ([0, h) of each group); 2 = behind the tail: the snap_head entries'
     * other rows, every other entry whole. Parts 1 + 2 write the whole save's bytes (KVManager row parts). */
    int  save_checkpoints(int part = 0);
    /* tp8 loop P70: the leader's head-layer rows ([0, pp_cut_h)) of each group by handle, and their complement; built once */
    KVManager::RowParts snap_rows_head_, snap_rows_tail_;
    int64_t snap_head_saves_ = 0;   /* head-part saves issued (entries), for the run's lanes line */
    int  snap_rows_build();
    int  restore_checkpoints();   /* a prefix hit's snapshot restores, before the release (lsched()'s plan) */
    /* A tree drafter (rad_drafter_tree), driven on the card only: ADV_BTAKE takes its parents,
     * ADV_COMPACT moves the accepted path's K and V after the acceptance, and ADV_CTXTREE stages
     * the context pass by that path. */
    bool    tree_ = false;
    rad_buf tree_parents_ = 0;
    int     tree_compact(int rows);
    /* ds41-acc: a chain block drafter's confidence plane and alternative branches
     * (rad_drafter_confidence / rad_drafter_alternatives, core/sched/draft_conf.h), rank 0's
     * handles, copied to the pinned planes behind the query pass while the switches ask for them
     * (dspark_conf / dspark_alt). A gate (dspark_conf 1, 5..95, 101..195, 300..399) waits for conf_ev_ before
     * the next verify is built, once a step (conf_gate), and leaves each block row's count in
     * conf_cut_ (-1: none); dconf_commit holds the step's verifies to them (draft_conf.h Tracker). */
    rad_buf  conf_buf_ = 0, alt_buf_ = 0;
    int64_t  conf_pitch_ = 0, n_alt_ = 0, alt_pitch_ = 0;
    float*   conf_host_ = nullptr;
    int32_t* alt_host_ = nullptr;
    RadEvent conf_ev_ = nullptr;
    int      conf_val_ = 0;
    bool     alt_on_ = false, conf_cut_done_ = false;
    bool     conf_dbg_ = false;   /* RADIANCE_DEBUG_DRAFT_CONF: hashed logits on the host (tests) */
    int      dconf_step_ = 0;
    std::vector<int32_t> conf_cut_;
    std::vector<int>     conf_k_;    /* lever VLV form 2: budget_counts' counts and scratch (grown, never shrunk) */
    std::vector<double>  conf_pn_;
    /* Lever FAC (DRAFTER round 189; draft_conf.h): this cycle's dspark_conf carried + dconf::kFac and
     * RADIANCE_DRAFT_FORCE_AL is set -> conf_gate reads conf_facl_ (the forced table's logits, rows x conf_pitch_,
     * NaN kept where the plane has none) in place of conf_host_. Counts for the stop line: cycles read so, budget
     * cycles, and budget cycles whose rows' counts differ by more than one (the self-check: only rows that ran out of
     * candidates may); conf_fac_noal_ = cycles that asked FAC without FORCE_AL (the base value ran). */
    bool     conf_fac_ = false;
    std::vector<float> conf_facl_;
    std::vector<int>   conf_fac_k_;   /* the budget the plane's own logits would have set (counted only) */
    int64_t  conf_fac_n_ = 0, conf_fac_budget_ = 0, conf_fac_uneven_ = 0, conf_fac_plane_uneven_ = 0, conf_fac_noal_ = 0;
    /* FAC's no-plane cycles (dspark_conf_rows above its bound): cycles re-spread, rows whose count moved, drafts */
    int64_t  conf_fac_np_ = 0, conf_fac_np_moved_ = 0, conf_fac_np_drafts_ = 0;
    std::vector<uint64_t> conf_fac_ids_;
    int  conf_gate();
    void dconf_commit(const StepPlan& plan, const StepOut& so, int step);
    int  issue_block_drafter(int step, StepOut& so);
    int  finish_block_drafter(const StepOut& so);
    /* The block and proposal count this step's query pass runs at: the drafter's own, or its short
     * block once --draft-short-from sequences decode, back to its own two below or at one sequence
     * (Scheduler::short_block_on). */
    void block_shape(int* block, int* steps);
    /* Handed from issue_block_drafter to finish_block_drafter and issue_ahead: the drafting rows,
     * in the query pass's order, and how many there are (0 when no query pass ran). */
    std::vector<Scheduler::BlockRow> block_row_;
    int  block_rows_ = 0;
    /* The proposals a row of the query pass took (block_shape), for finish_block_drafter and
     * issue_ahead's expect_draft. */
    int  block_steps_ = 0;
    /* The depth-0 context skip (fn4 draft_ctxskip; engine_draft.cpp, "the depth-0 context skip").
     * RADIANCE_DRAFT_CTXSKIP=0 | 1 at start declares it for a windowed block drafter drafting: the
     * budget reserves the ring (ctxskip_bytes), step_state_init allocates it on every rank that taps
     * rows for the drafter (its buffer named "dspark_src"), and block_context_pass then keeps a plain
     * step's tapped rows in it instead of passing them while the head does not run, and refills the
     * drafter's window from them before it runs again. Unset: nothing declared, allocated or
     * logged, and block_context_pass is today's context pass. */
    struct CtxSkip {
        bool    declared = false;
        bool    ready = false;           /* the ring on every rank that taps */
        int     start = 0;               /* RADIANCE_DRAFT_CTXSKIP's value */
        int     on = 0;                  /* the switch */
        int     slots = 0;               /* step slots kept between refills; slot `slots` is the stash */
        int     used = 0;                /* slots holding kept rows */
        int64_t pitch = 0;               /* bytes a tapped row */
        int64_t ring_bytes = 0;          /* a rank */
        std::vector<rad_buf> src;        /* a rank's tapped rows buffer; 0 where it taps none */
        std::vector<char*>   ring;
        int64_t skipped = 0, refills = 0, refill_rows = 0, dropped = 0, ring_full = 0;
        std::vector<Scheduler::CtxRun> runs;
        /* tp8 dev D4 (RADIANCE_PP_CTXSKIP_LANES=1 on a leader with lanes; else 1 / max_seqs / unused): the ring cut into
         * one region a lane -- rows [lane x lane_rows, (lane + 1) x lane_rows) of every step slot -- and a slot count a
         * lane (used_l), so each lane keeps and refills its own consecutive steps */
        int     lanes = 1;
        int64_t lane_rows = 0;           /* rows a lane's region holds (a lane's cards) */
        int64_t ring_rows = 0;           /* rows a step slot holds: max_seqs, or lanes x lane_rows */
        std::vector<int> used_l;
    } ctxs_;
    /* tp8 dev D4: the current lane's slot count, and its region's first ring row */
    int&    ctx_used();
    int64_t ctx_row0() const;
    /* The ring's bytes a rank for `p` (0 when the skip is not declared or `p` taps nothing for a
     * windowed block drafter); `src`, `pitch`, `slots` as found. */
    int64_t ctxskip_bytes(const Program& p, rad_buf* src = nullptr, int64_t* pitch = nullptr,
                          int* slots = nullptr) const;
    int  ctxskip_setup();
    void ctxskip_fini();
    int  ctx_limit() const;      /* lever Z0-A */
    bool ctx_refill_due();       /* lever Z0-A */
    /* The context pass of issue_block_drafter: today's, or under the skip a kept step / a refill. */
    int  block_context_pass(int step);
    int  ctx_copy_rows(int slot, int64_t rows, bool to_ring);
    int  ctx_refill_all(int step);
    void ctx_note() const;
    /* Encoder driver (spec §11, core/engine_mm.cpp): encodes every media item the scheduler waits
     * on, in passes of whole segments, and reads it back into the item. Runs between steps, never
     * inside one. */
    int  run_encodes();
    int32_t enc_step_ = 0;
    void drain_completed();
    /* Terminal ids drain_completed() took, reused so steady state allocates nothing. */
    std::vector<uint64_t> done_;
    /* The tiers' per-iteration work: collect a landed copy, start the next, make room in a full
     * arena. Never waits on the device; the scheduler's lock covers only the bookkeeping. */
    void tier_tick();
    /* --prefix-cache-ttl, once a second, with or without the tiers (PrefixCache::expire). */
    void expire_tick(uint64_t now_ns);
    uint64_t expire_last_ns_ = 0;
    /* Issue and land every waiting host copy now. Called under the scheduler's lock by an
     * eviction that would otherwise erase what the copies cover. True when any landed. */
    bool flush_copies();
    /* The KV loan: what the cache is not using, lent to every rank's expert slab at addresses the
     * cache already owns (KVManager, the loan block). Lives here, not in the scheduler, because
     * rank 0's cache sets the amount while every rank's mover fills or empties slots, and a mover
     * may only be driven while its rank thread is parked, which this thread knows. `idle` also
     * runs each mover's own fill, which a busy engine gets from the step. */
    void loan_tick(bool idle);
    bool     lending_ = false;
    uint64_t loan_last_ns_ = 0;
    /* lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): the KVRAM slot cache lends to the expert slab (one process; some
     * rank's mover carved slots from it); the free tokens it keeps below the loan */
    bool     kvram_lend_ = false;
    int64_t  kvram_lend_keep_ = 0;
    /* Lever DL (place/mover.h, the drafter's lend): RADIANCE_DRAFT_LEND set at start declares it
     * (every drafter unit keeps a host copy; Engine::load_weights); set up in start() once the
     * loans are carved, where `dl_capable_` says whether any rank has a drafter slab to lend. The
     * scheduler sees it through set_lend_view (serve); prepare_release hands its target to every
     * rank's mover. */
    bool     dl_declared_ = false;
    bool     dl_capable_ = false;
    int      draft_lend_state(uint64_t* changes) const;
    /* The activation arena's loan (Engine::arena_step). `arena_rows_[k]` is the largest step Ctx
     * level k serves (level 0 is the full plan); empty when the arena lends nothing. The floor is
     * the largest recent step: the loan grows past it only after no step that large has run for a
     * while, so a run of prefill chunks does not refill and recall the slab between chunks. */
    int  arena_step(const RadBatch* b);
    void arena_tick(uint64_t now_ns);
    void alh_note(uint64_t now_ns);   /* lever ALH's loan line (tp8 loop D151) */
    /* lever COU (tp8 loop D165, RADIANCE_AQL_CODE_USE=1; log only, engine_bringup.cpp): every card's code objects by load and use,
     * at most once a minute from arena_tick; the node's never-launched modules as a RADIANCE_AQL_PRELOAD_SKIP line when they change */
    void cou_note(uint64_t now_ns);
    void cou_line(const char* when);
    int      cou_mode_ = 0;
    uint64_t cou_line_ns_ = 0, cou_sig_ = 0;
    int  arena_level(int64_t rows) const;
    std::vector<int64_t> arena_rows_;
    /* tp8 loop R109 (lever FAL, RADIANCE_PP_FOL_ARENA=bits at a follower's start; 0 / unset = today: the follower's passes
     * all run at level 0 and its arena is never lent, its prefill stager never armed). Bit 1: every follower pass takes the
     * leader's level rule (arena_step's: its rows, the decode rung) with the lent arena taken back first, and the follower's
     * loop lends it again (arena_tick) after its passes, so the arena's top holds expert units while passes are small. Bit 2
     * (with bit 1): a lone prefill pass run whole (no decode rows, not split in segments) arms the prefill stager with the
     * level's ring, as the leader's full-plan / span-level steps do. Placement only: which buffers a pass's activations use
     * and where its pooled experts are read from, never a byte of its arithmetic. */
    int     fola_ = 0;
    int64_t fola_passes_ = 0, fola_small_ = 0, fola_reclaims_ = 0, fola_armed_ = 0, fola_ticks_ = 0;
    /* Lever RKL (tp8 loop P162, fn4 pp_prb_x + 1048576, prb_pie.h): follower full-plan passes that kept the ring region lent (`kept`:
     * of them `unarmed` would not have armed today, the rest armed with nothing to stage), that tried and took it back for a pooled
     * unit (`back`); PRB victims found resident at a leave (FRL's parts and the final leave skip them: `vres` all ranks, `vres0` rank 0),
     * per prompt (`p*`) and over the run (log only). */
    /* Lever RKR (tp8 loop P164, + 2097152 with RKL): kept passes run at a RUNGS_HIGH rung (`rung`), those that grew the loan (`grows`),
     * the bytes rank 0's loan grew by (`grow0`) and its loan after the last such pass (`loan0`, -1 = none) */
    struct RklAcc { int64_t kept = 0, unarmed = 0, back = 0, vres = 0, vres0 = 0, rung = 0, grows = 0, grow0 = 0, loan0 = -1,
                    gheld = 0; /* tp8 loop P169 (lever RKG): kept rung passes RKG left ungrown after an RKL fallback */ };
    RklAcc  rkl_acc_, rkl_prompt_;
    /* tp8 loop D163 (lever BRG, RADIANCE_PP_ARENA_RUNGS at a follower's start; empty = today): the rungs it added between the
     * ladder's (Engine::probe_arena_levels), and the follower passes that ran at one of them (fol_arena_step; log only). */
    std::vector<int64_t> arena_brg_rows_;
    int64_t brg_passes_ = 0;
    /* tp8 loop D172 (lever BRP, RADIANCE_PP_ARENA_RUNGS_HIGH at a follower's start + fn4 arena_hold + 100000; empty / below 100000
     * = today): the rungs above the span's shared level (Engine::probe_arena_levels), which only a split pass takes (fol_level),
     * the follower passes that ran at one (fol_arena_step) and the split passes above the span's level that the switch left at the
     * full plan (log only). */
    std::vector<int64_t> arena_brp_rows_;
    int64_t brp_passes_ = 0, brp_full_ = 0;
    /* tp8 loop D173 (lever BRL, the same variable on the LEADER + fn4 arena_hold + 200000): the rungs a leader step may NOT take
     * (those whose stager place does not fit on some rank), and the leader's lone multi-prompt steps that ran at a rung (log only). */
    std::vector<int64_t> arena_brl_skip_;
    int64_t brl_steps_ = 0, brl_full_ = 0;
    /* The follower's level for a pass of `need` rows: arena_level's rule over every level but lever BRP's rungs, which a pass
     * takes only when `brp_ok` (a split pass the stager does not arm) and fn4 arena_hold carries + 100000 (tp8 loop D172). */
    int  fol_level(int64_t need, bool brp_ok) const;
    /* tp8 loop D154 (lever FSA, fn4 stage_noyield + 8, DECODE round 124): with bit 2, a lone prefill pass the follower runs in
     * segments (a BG newcomer's body) at the span's shared level, of at least the stager's rows, arms the prefill stager at
     * lever SA's place with SA's loan (arena_lent_sa) on every segment, `fsa_id` (> 0) naming the split pass and `fsa_more`
     * whether segments follow (PrefillStager::set_cont). 0: today's rule. The split passes armed so, their segments, the
     * passes whose level reached the held ring (the stager withdrew its held places first). */
    int64_t fsa_passes_ = 0, fsa_segs_ = 0, fsa_level_drops_ = 0, fsa_seq_ = 0, fsa_last_id_ = 0;
    int64_t fsa_multi_unarmed_ = 0;   /* tp8 loop D160 (lever FS1): split passes of 2+ prompts left unarmed under stage_noyield + 32 */
    int64_t fsk_segs_ = 0;            /* tp8 loop D181 (lever FSK): FSA segments armed with a routing pick (stage_noyield + 64 x K) */
    std::atomic<int> fsk_live_step_{-1};   /* D181: the split body whose segments are in flight (its rows stamp, not yet a step) */
    int64_t fsw_armed_ = 0, fsw_unarmed_ = 0;   /* tp8 loop D186 (lever FSW): bodies FSK armed with their X1 not landed / left unarmed */
    /* tp8 loop D171 (lever FSB, fn4 pp_xo_skip + 8 x K, DECODE round 135): behind segment k of a BG newcomer body (every rank
     * parked), up to `budget` pooled units a rank of the next segment's layers [l0, l1) go into the slots of as many resident units of
     * the layers the body has passed [h, done) (place/fsb_pick.h, Mover::fsb_swap); fsb_publish_all() publishes them right before
     * the next segment goes out. Rank 0's counters for the follower's FSB line (fola_line): gaps swapped, units copied in and their
     * bytes, pooled candidates, units landed / still in flight when published, units left pooled for want of a victim. */
    int  fsb_issue(int32_t h, int32_t done, int32_t l0, int32_t l1, int64_t budget, bool pre = false);
    int  fsb_publish_all(bool pre = false);   /* `pre` (D176): the units are FSP's (its landed / in-flight counters) */
    /* tp8 loop D176 (lever FSP, fn4 pp_xo_skip + 256 x J, DECODE round 136): fsb_issue's `pre` = the swap made before an idle follower
     * issues a BG body whose X1 has not landed (the body's first kFspLayers layers in, its other layers' coldest out); rank 0's
     * counters: swaps, units copied in and their bytes, pooled candidates, units left pooled for want of a victim; frames it skipped
     * because their X1 had landed already / a split pass was in flight / PRB held a body. fsp_unpub_: a pre-swap waits for its
     * pass's first segment (published there, whatever the pass). */
    int64_t fsp_swaps_ = 0, fsp_in_ = 0, fsp_bytes_ = 0, fsp_cand_ = 0, fsp_short_ = 0, fsp_in_all_ = 0;
    int64_t fsp_skip_landed_ = 0, fsp_skip_busy_ = 0, fsp_landed_ = 0, fsp_late_ = 0;
    bool    fsp_unpub_ = false;
    int64_t fsb_gaps_ = 0, fsb_in_ = 0, fsb_bytes_ = 0, fsb_cand_ = 0, fsb_landed_ = 0, fsb_late_ = 0, fsb_short_ = 0;
    int64_t fsb_in_all_ = 0;   /* every rank's units copied in */
    int64_t fsb_nopass_ = 0;   /* + 128 (a swap before each pass in the gap): gaps no pass ran in, nothing swapped */
    /* lever FSA: the last armed segment's time (0: never); within the hold after it (fn4 arena_hold's, else today's) arena_tick
     * regrows the loan only to lever SA's (arena_lent_sa at the span's level), so the next newcomer's body takes nothing back */
    uint64_t fsa_last_ns_ = 0;
    /* tp8 loop D157 (DECODE round 126): `fsa_seg_first`, the segment's first model layer (the stager's walk starts there:
     * PrefillStager::set_seg_first); under the switch, a pass whose level's buffers reach lever SA's place and that does not
     * arm there marks it (PrefillStager::note_written: the next armed segment there waits for that pass's compute) */
    /* `brp_ok` (tp8 loop D172, lever BRP): the pass is a split pass the stager does not arm (no FSA segment), so it may take a
     * RADIANCE_PP_ARENA_RUNGS_HIGH rung under fn4 arena_hold + 100000 (fol_level) */
    int  fol_arena_step(const RadBatch* b, bool stage, int64_t fsa_id = 0, bool fsa_more = false,
                        int32_t fsa_seg_first = INT32_MIN, bool brp_ok = false);
    void fola_line(const char* when);
    /* tp8 loop D171 (lever FSB): its counters line (once it swapped, or `always`); the follower prints it with FAL's line and at every
     * change of fn4 pp_xo_skip that turns FSB on, off or to another budget (the arms of an in-process A/B), so a reader can difference
     * consecutive lines by arm; fsb_sw_seen_ = the value last seen (-1: none yet) */
    void fsb_line(const char* when, bool always = false);
    int  fsb_sw_seen_ = -1;
    /* Lever Z0-A (RADIANCE_DS41_ARENA_DECODE_ROWS as a list, fn4 arena_d0): the largest decode rung declared
     * (the one today's decode and verify steps take), how many were accepted, and the switch. */
    int64_t          arena_dec_max_ = 0;
    /* Lever Z0-W (RADIANCE_DRAFT_LEND_WEIGHTS at start, fn4 draft_lend_w): set up on every rank, the switch,
     * and whether the drafter's query-pass weights are lent now. */
    bool             dw_capable_ = false;
    std::atomic<int> dw_on_{0};
    bool             dw_lent_ = false;
    int  draft_w_step();
    /* Lever LF (ds41-lf, fn4 place_lf; RADIANCE_PLACE_LF=1 at start): every rank places dynamically, and the switch
     * (Mover::set_place_lf on every rank). */
    bool             lf_capable_ = false;
    std::atomic<int> lf_on_{0};
    /* Levers SWL / L2 (ds41-swl; fn4 place_swap_lent, heat_min_gain_x100, heat_hyst_x100): every rank places dynamically
     * (lf_capable_'s condition), and SWL as applied (Mover::set_swap_lent on every rank); L2 lives in each rank's
     * heat engine (HeatEngine::set_min_gain / set_hysteresis). */
    bool             swl_capable_ = false;
    std::atomic<int> swl_on_{0};
    /* Lever SA / HB (ds41-sahb; fn4 stage_short / stage_pick / place_hb): whether each can act (Engine::sahb_setup),
     * the switches as applied, and the ranks place_hb acts on (RADIANCE_PLACE_HB_RANKS, a bit a rank; all unset). */
    bool             sa_capable_ = false, hb_capable_ = false;
    std::atomic<int> stage_short_{0}, stage_pick_{0}, place_hb_{0};
    std::atomic<int> stage_lone_{0};   /* lever SAL (ds41-pf2, fn4 stage_lone) */
    /* Lever SP (ds41-int9; fn4 stage_full_min / stage_full_pick): whether it can act (a prefill stager on every rank,
     * Engine::sahb_setup), the switches as applied (read by arena_step). */
    bool             sp_capable_ = false;
    std::atomic<int> stage_full_min_{0}, stage_full_pick_{0};
    uint64_t         hb_mask_ = ~(uint64_t)0;
    void sahb_setup();
    void sahb_note();
    int64_t step_rows(const Rank& r, int step) const;
    int              arena_dec_rungs_ = 0;
    std::atomic<int> arena_d0_{0};
    /* Lever PSK design 2: whether the plugin's ds41_psk has been read for the scheduler (first release, then after every
     * fn4 change), the plan's buffers, the planned passes and the ones whose layers past an end were not staged. */
    bool psk_mode_read_ = false;
    std::vector<int32_t> psk_ahead_, psk_rows_, psk_flags_;   /* flags: lever PSK-CR's replay bit per entry */
    int64_t psk_planned_ = 0, psk_cut_passes_ = 0;
    /* The span's shared level (Engine::probe_arena_levels): the rows of the level a step of one
     * interval runs at under --prefill-span, where the prefill stager's ring is the level's own
     * (stager.h); 0 without one. */
    int64_t  arena_span_rows_ = 0;
    /* Lever TI (ds41-pf2): a plugin serves a CONV window at a row inside a step (fn4::ckpt_conv_src), and the snapshots
     * saved inside a step so far (save_checkpoints). */
    bool     ti_capable_ = false;
    uint64_t ti_saves_ = 0;
    int64_t  arena_floor_ = 0;
    int64_t  arena_last_ = 0;
    uint64_t arena_floor_ns_ = 0;
    /* lever ALH (tp8 loop D151, fn4 arena_hold): whether the floor was set by a step whose prompt continues (that floor keeps today's
     * hold), when such a step last set it, and the loan line's sums for rank 0 (arena_tick): ns at each loan value since the last line,
     * regrows and recalls since then */
    bool     arena_floor_more_ = false;
    uint64_t arena_floor_more_ns_ = 0;
    std::map<int64_t, uint64_t> alh_ns_;
    uint64_t alh_last_ns_ = 0, alh_line_ns_ = 0;
    int64_t  alh_loan_ = -1, alh_regrows_ = 0, alh_recalls_ = 0;
    /* lever EKP (tp8 loop D148): the counters line's last sum and time (arena_tick) */
    int64_t  ekp_line_sig_ = 0;
    uint64_t ekp_line_ns_ = 0;
    /* Lever PHS (tp8 loop D179, DECODE round 145; fn4 stage_noyield + 512 or RADIANCE_STAGE_PHS=1 at start, a pipeline LEADER's): while
     * BGH holds a BG lane's one whole newcomer for company, a step's release that arms nothing and runs at or below the span's shared
     * level pre-stages that newcomer's head's first routed layers at lever SA's place on every rank (PrefillStager::prestage_early),
     * the arena's loan taken to lever SA's allowance first and held there by arena_tick while the hold lasts (its window: BGH's H +
     * 1 s from the pre-staging); one pre-staging a hold episode (the BG lane and its inbox's first lend time). phs_step's conditions
     * and its counters: hold episodes seen, tries by outcome, the recalls it made; the counters line's last sum and time. */
    bool     phs_on() const;
    int      phs_step(const RadBatch* b, int level);
    int      phs_ep_lane_ = -1;
    int64_t  phs_ep_t0_ = 0;
    uint64_t phs_t0_ns_ = 0;
    int64_t  phs_eps_ = 0, phs_made_ = 0, phs_rows_out_ = 0, phs_busy_ = 0, phs_recalls_ = 0;
    int64_t  phs_line_sig_ = 0;
    uint64_t phs_line_ns_ = 0;
    /* VRAM the budget reserves for allocations after start(), on top of --gpu-headroom-mib: the
     * step batch's staging (allocated by serve()) and what is built on first use, if ever (the KV
     * tiers' copy staging, the second compute lane's queue). Bring-up's final VRAM reading is
     * checked against both. */
    int64_t  late_step_bytes_ = 0;
    int64_t  late_lazy_bytes_ = 0;
    /* tp8 loop F66 (lever KVP, RADIANCE_KV_PLACED=1; core/mem/vram_budget.h kv_placed): each rank's card at
     * the budget's reading -- its free VRAM, the engine's device bytes and live streams there
     * (rad_dev_ledger_of), one hardware queue's bytes -- and the least free the split was sized on.
     * configure_kv measures against it what the budget never saw (kvp_unseen_), and under the switch
     * each KV pool gives it back before the agreement (kvp_trim_) and returns its pages past the agreed
     * cap after it (kvp_back_). Unset: measured and printed on a pipeline node only, nothing moved. */
    struct KvpRead { int64_t free = -1, dev_bytes = 0, streams = 0, queue_bytes = 0; };
    std::vector<KvpRead> kvp_read_;
    int64_t kvp_least_free_ = -1;
    int64_t kvp_claimable_ = -1;   /* the budget's claimable: what the split left beside its pools is spare too */
    std::vector<int64_t> kvp_unseen_, kvp_trim_, kvp_back_;
    int kv_placed_measure();
    int kv_placed_return(size_t ri, int64_t least);
    /* Linear-state snapshot store: pinned host memory, --checkpoint-slots slots, each holding every
     * rank's shard of one snapshot (KVManager::set_checkpoint_store). Off the card because no
     * kernel reads a snapshot; it is only copied back into a sequence's state. */
    HostArena ck_store_;
    int  run_server();
    /* KL mode (core/kld.h), replacing run_server: submits the corpus documents as scoring
     * requests and hands every step's scored rows, copied to the host, to `kld_`. One pinned
     * block per rank, holding a step's tokens of that rank's logits columns. */
    int  run_kld();
    int  run_docs(std::vector<std::unique_ptr<Request>>& reqs,
                  std::vector<std::unique_ptr<server::Sink>>& sinks, bool fit_pool,
                  const char* tag, int every_s,
                  const std::function<void(size_t, double)>& progress, int* bad);
    int  score_rows(const RadBatch* b, const StepOut& so);
    int  score_rows_issue(const RadBatch* b, const StepOut& so);   /* tp8 dev 1b: score_rows' copies ... */
    int  score_rows_take(const RadBatch* b, const StepOut& so);    /* ... and its wait + scoring */
    std::unique_ptr<Kld> kld_;
    std::vector<float*>  kld_host_;
    std::vector<int64_t> kld_vocab0_, kld_width_;   /* per rank read: its logits columns */
    /* --calib-corpus, replacing run_server: the corpus, loaded before declare so the plugin is told
     * its token count (RadBuildCtx::calib_tokens), submitted as plain prefill requests. */
    int  run_calib();
    std::unique_ptr<Kld> calib_;
    /* --kld-record beside --calib-dir: the KL corpus's tokens, which the plugins record over. */
    long long calib_tokens_ = 0;
    /* The engine half of /server_info, as a JSON object. See the definition in engine.cpp. */
    std::string engine_info() const;

    /* ---- startup report inputs (engine_diag.cpp). `decisions_` holds each value startup resolved
     * and why, recorded where it was resolved; the rest are facts only startup saw. */
    std::vector<diag::Decision> decisions_;
    void decide(const std::string& key, const std::string& value, const std::string& why) {
        diag::decide(&decisions_, key, value, why);
    }
    /* The architecture's RadArchProbe, asked once in declare(): a property of the model, so every
     * RadBuildCtx carries the same answer (RadBuildCtx::kv_stream_ok). */
    RadArchProbe arch_probe_{};
    std::string devnote_;            /* the devices usable_devices left out, and why */
    int         p2p_measured_ = -1;  /* 1 peer to peer, 0 through host memory, -1 not asked */
    std::string p2p_blocked_;
    bool        has_ngram_ = false;  /* the model carries an n-gram table */
    std::string prefix_off_why_;     /* why the engine itself turned prefix caching off, or "" */

    /* ---- control vectors (core/cvec.h). `cvec_` is the host table, loaded
     * once at bringup and empty when the feature is off; `cvec_views_` is, per rank, that table
     * uploaded to the rank's card and the ABI view build_ctx hands to a declaring plugin (the
     * view's `dir` is the allocation, so one vector holds both). `cvec_salt_` partitions the
     * prefix cache between the mode on and off, so a conversation's KV and linear state are never
     * reused by a step that would compute different hidden states from the same tokens. */
    ControlVector                  cvec_;
    std::vector<RadControlVector>  cvec_views_;
    uint64_t                       cvec_salt_ = 0;
    /* Runtime default for requests that name no choice (flippable through
     * POST /admin/control-vector). Atomic: the server's admin thread writes it while
     * request threads read it; nothing about the graph changes with it. */
    std::atomic<bool>              cvec_default_{false};
    std::vector<std::string> env_set_;   /* the RADIANCE_* names set when the engine was made */
    bool        report_printed_ = false;
    /* Runtime device identity (PCI address, name, integrated flag, runtime version), read once in
     * start() beside usable_devices. Later reports make no runtime call: after a failed start
     * there may have been a device fault, and on an HTTP thread (/diagnostics) a runtime call can
     * wait on a lock the launch path holds (see DeviceBackend::vram_used). */
    struct DevId { int device = -1; std::string bdf, name; bool integrated = false; };
    std::vector<DevId> dev_ids_;
    std::string        runtime_version_;
    void identify_devices(const std::vector<std::string>& names);
    /* The machine settings startup refuses (diag::incompatible) for the cards the ranks take, asked
     * before anything loads: RAD_E_UNSUPPORTED with each one and its fix on an E line, or under
     * --proceed-with-incompatible-configuration each on a W line and the start goes on. */
    int check_configuration(const std::vector<int>& devs);
    /* Syscall-only facts (diag::probe_process), read once at the first report: the memlock limit
     * cannot change under a running process, and the io_uring probe need not repeat per
     * /diagnostics request. */
    bool        probed_ = false;
    int64_t     memlock_soft_ = -1;
    std::string io_uring_;
    /* The last /diagnostics hardware reading, reused for kDiagReuseNs. The SMU answers the card
     * files under the driver's power-management lock, so a polling client must not become a
     * stream of SMU requests beside the server. */
    mutable std::mutex  diag_mu_;
    mutable diag::Facts diag_facts_;
    mutable uint64_t    diag_read_ns_ = 0;
    /* `serving`: read power-management files only for the cards the ranks serve on
     * (diag::collect's `managed`). */
    diag::Facts    hardware_facts(bool serving) const;
    diag::RunFacts run_facts(bool failed) const;

    /* One dispatch of the tiering seam: retire what landed, credit last step's routing, issue
     * what the heat engine proposes. A member because Rank is private; a no-op on a static plan.
     * The definition explains why a step is the unit. */
    void tiering_dispatch(Rank& r, int step);
    /* The share of a step a trunk histogram of `step` is credited at (HeatParams::prefill_share,
     * RADIANCE_HEAT_PREFILL); 1 unless the share is below one and the step had prefill rows. */
    float heat_share(const Rank& r, int layer, int step, float* pshare) const;
    /* The routing histograms landed since the last drain (tiering_dispatch), and the drain alone
     * for --expert-stats where the heat engine is off. */
    void find_histograms(Rank& r, int before_step);
    void xstats_drain(Rank& r, XsTally* xs, MissRank* ml, int before_step);
    /* --expert-stats: the map and the file, opened before the rank threads start; closed after they
     * stop, crediting what the ring still holds once the streams are drained. */
    int  xstats_open();
    void xstats_close();
    /* RADIANCE_DEBUG_MISS_LOG: the same life as --expert-stats; one found histogram into the rank's
     * log, classed by the tier of each live expert (`now_step` the draining dispatch, -1 at
     * shutdown); the snapshot of the tiers a pass reads, taken at its issue. */
    int  missl_open();
    void missl_close();
    void missl_credit(Rank& r, MissRank& ml, int layer, int bank, const int32_t* h, int now_step);
    void missl_issued(Rank& r, MissRank& ml, const RadBatch& b);
    void rank_loop(int rank);
    /* tp8 loop D157 / D158 (RADIANCE_FAULT_MARKS=1, DECODE round 127; engine_fmark.cpp): rank r's pass `b` marked at its stream's
     * queue position before it is issued (device/fault_marks.h) -- what it is, its pipeline part, arena level, stager ring,
     * arena loan and the switches that touch them; log only, read by a GPU memory fault's report */
    void fault_mark_pass(Rank& r, const RadBatch& b, int what);

    /* ---- tp8 loop item 7 (RADIANCE_STUCK_EXIT_S=N, 1 .. 86400 s; unset / 0 = today: no watchdog): the step / follower
     * loop's watchdog (util/stallwatch.h StuckExit). No loop iteration for N s ends the process with exit 70 after failing
     * a pipeline's link, so the other node goes down with it and a supervisor restarts both: a loop that waits forever on
     * its card keeps the HTTP server and the link's heartbeat alive, so nothing else would ever see it down (FINDINGS F66,
     * lq176). Made by serve() before the loop starts (not for a generator); disarmed after a clean loop end, kept after a
     * failed one (that teardown is bounded too). Declared last: destroyed before pp_link_ and the ranks. */
    std::unique_ptr<StuckExit> stuck_;
    int  stuck_exit_s_ = 0;
    void stuck_beat() { if (stuck_) stuck_beat_on(); }
    void stuck_beat_on();
    void stuck_open();
    /* Its test hook (RADIANCE_DEBUG_HANG_STEP=K, 0 = off): a loop that has run K steps stops for good at the top of its
     * next iteration -- the stand-in for a card wait that never returns (pp_e2e stuck_exit cases). Read by serve(). */
    int64_t debug_hang_k_ = 0;
    void debug_hang_at(int64_t n, const char* loop);
};

}  /* namespace rad */
