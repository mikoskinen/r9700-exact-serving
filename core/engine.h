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
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace rad {

class Kld;
class StallWatch;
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
    /* qfn hero image: radiance_home/switches.json (or RADIANCE_IMAGE_SWITCHES) queued for the first step; engine.cpp */
    int image_switch_defaults();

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
    std::vector<std::vector<KVStageRun>> ride_runs_;   /* lever RIDE: the prefill sequences' ranges of a riding step */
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
    /* qfn-on-ds lever BGL (RADIANCE_BG_LANE_1M=1): lanes on ONE machine -- lane 0 every sequence, lane 1 M8's BG lane whose
     * steps the step loop runs between lane 0's (stage 1: one queue; Engine::step_loop) */
    bool                          bgl1m_ = false;
    /* lever CST (RADIANCE_FN4_KVS_CST, core/kvstream/cst.h): the streamed group start() checked, bound by kvcst_bind; -1 off */
    int32_t                       cst_group_ = -1;
    int                           kvcst_bind();
    int64_t                       bgl_steps_ = 0;   /* lane-1 steps run (lever BGL) */
    /* lever BGL stage 2b (RADIANCE_BG_LANE_1M=3): lane 1's per-step single copies, swapped with the engine's own by lane_select (so
     * every helper acts on the selected lane's), lane 1's step in flight, and the cross-Ctx events (bg_gate_: a rank's first Ctx
     * before a lane-1 step; bg_done_: a rank's second Ctx at the end of one) */
    bool                          bgl2b_ = false;
    bool                          bgio_in_ = false;
    struct BgLaneIO {
        RadEvent step_end = nullptr, tok_end = nullptr;
        /* lever BGL stage 2b: each lane's probe landing areas (audit #4). Two lanes overlapping
         * write and read one pinned buffer otherwise -- and with #9 the word read decides a run
         * kill -- so the three buffers and their sizes follow the lane with the copies above. */
        int32_t* ctl_p = nullptr;
        int32_t* ctlr_p = nullptr;
        int32_t* sel_p = nullptr;
        size_t   ctl_n = 0, ctlr_n = 0, ctlr_r = 0;
        int64_t  sel_stride = 0, sel_n = 0;
        int32_t* rb_p = nullptr;
        int64_t  rb_n = 0;
        StepSlot* slots_host = nullptr;
        std::vector<Scheduler::SerialRow> serial_row;
        int serial_rounds = 0, serial_rows = 0, serial_done = 0;
        std::vector<int32_t> draft_out;
    } bgio_;
    struct BgFlight {
        bool on = false;
        const RadBatch* b = nullptr;
        StepOut so;
        bool pf1_tok = false;
        uint64_t t0 = 0;
    } bgf_;
    std::vector<RadEvent>         bg_gate_, bg_done_;
    int64_t                       bgl_overlap_steps_ = 0;   /* lane-0 steps issued while a lane-1 step was in flight */
    /* lever BGL stage 2b + RADIANCE_BGL_AHEAD=1 (Qwen loop round 25): lane 0 issues its decode steps ahead (pipelining) beside
     * lane 1's steps; the steps so issued, and those of them issued while a lane-1 step was in flight */
    bool                          bgl_ahead_ = false;
    int64_t                       bgl_ahead_steps_ = 0, bgl_ahead_beside_ = 0;
    double                        bgl_flight_ms_ = 0;       /* lane-1 steps' issue-to-finish ms, summed */
    int  bgl2b_setup();
    int  finish_step(const RadBatch* b, StepOut& so, const StepPlan& plan, bool pf1_tok, bool t_on);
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
    /* A rank-thread fault aborted the barrier mid-pass (Ctx::step_fail/abort_step*): its peers
     * may be wedged in a device collective, so the step thread reports the rank's message by
     * name and the failure path exits the process instead of hanging at shutdown (07.12. audit). */
    int  rank_fault(int st);
    bool rank_fault_ = false;
    std::string rank_fault_why_;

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
    bool       pp_closed_ = false;
    /* tp8 dev D10 round 2: the step being shipped was issued ahead of its lane's collect (its frame's flags bit 1): its X1
     * lands only after the leader's tail of the step before it, so the follower issues its pass once X1 has landed */
    bool       pp_ship_ahead_ = false;
    /* The PSK plan psk_release handed the plugin for the step being released, for the follower. */
    bool       psk_last_valid_ = false;
    int64_t    psk_last_dec_ = 0;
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
    int  pp_ck_apply(const int32_t* q, int32_t n, bool save);
    void pp_kv_check_send();
    int  pp_kv_check_recv(const std::vector<uint8_t>& body, uint64_t step);
    int  pp_kv_crc(int32_t group, int32_t slot, int64_t top, uint32_t* crc, int64_t* bytes);
    /* qfn-on-ds F79 (Qwen loop round 53, QUEUE Q102; RADIANCE_PREFIX_UNREST=2): PrefixCache::same_bytes_fn -- how many
     * leading entries of `a` and `b` hold the same bytes on every rank, every layer of every cached group (engine.cpp). */
    int64_t prefix_same_bytes(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int64_t n);
    int  pp_kv_check_every_ = 0;
    int64_t pp_kv_checks_ = 0, pp_kv_bad_ = 0;
    /* tp8 loop P37 (RADIANCE_PP_KV_CHECK_DEFER=1, with RADIANCE_PP_KV_CHECK=N): under lanes a due check waits for a round
     * with no prompt rows in flight or waiting, up to N more trunk steps (engine_lanes.cpp), instead of draining the
     * pipeline inside a prompt. Off (0) = today's drain at once. */
    bool pp_kv_check_defer_ = false;
    /* Robustness 5: SIGTERM / SIGINT reached a follower (serve() installs the handler there). */
    bool pp_stop_requested() const;
    bool pp_on() const { return cfg_.pp_nodes == 2; }
    bool pp_leader() const { return cfg_.pp_nodes == 2 && cfg_.pp_rank == 0; }
    bool pp_follower() const { return cfg_.pp_nodes == 2 && cfg_.pp_rank == 1; }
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
    int  lane_head_seg(int lane, const RadBatch* b, int s0, int s1, bool first, bool last, int band = 0, int lflags = 0);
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
    /* qfn-on-ds (Qwen loop round 18): the same timeline in the one-machine step loop (RADIANCE_PF_TIMELINE=1; off = nothing
     * recorded): per lone-prefill chunk on rank 0's stream, before its model pass is released (A), after the ranks issued it
     * (B) and after the step's own sampler / snapshots / drafter passes (C); one line a prompt at its first token
     * (engine_lanes.cpp). Owned by step_loop. */
    void pf1_open();
    void pf1_close();
    int  pf1_mark_a(const RadBatch* b, const StepPlan* of = nullptr);   /* lever NCA: `of` = the step issued ahead's plan */
    void pf1_mark_b(const RadBatch* b, int ci, uint64_t t_release);
    void pf1_mark_c(const RadBatch* b);
    void pf1_finish(const RadBatch* b, uint64_t t_collect, bool tok);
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
    void pp_split_note();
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
    /* THE COMPLETION WRITE'S ORDER (kv nvme S5/S3, 14.12.2026). Under RADIANCE_KV_NVME_WRITE_AT_
     * COMPLETION the commit copies every block it completed out of the host mirror
     * (stream_complete_blocks), and a block's bytes are final only once the step that computed them
     * has COMPLETED on the card. The host's only wait before the commit is the sampled ids'
     * (tok_end_, collect_step) -- and a step that produces no logits row (a mid-prompt prefill
     * chunk) waits for nothing at all -- so without this the gather can copy a mirror row the
     * device has not written yet (the 13.12. mirror+HOT+WAC cell's VERIFY audit: an extent whose
     * index, CRC and incarnation all matched, holding bytes that were never the block's). These are
     * the step's own end on EVERY rank (each rank's tier gathers that rank's own mirror), recorded
     * by mark_step_end BEFORE the step is issued ahead, and waited before the completion writes.
     * complete_order_mark() creates the events on first use; complete_order_wait() is a no-op
     * without them (the switch off).
     *
     * `rank_mask` records only those ranks: audit #9's follower copies are enqueued on each
     * follower's OWN stream, so the take must wait on that rank's event and no other, and a rank
     * with no streamed group gets neither a record nor a sync. The default keeps every existing
     * caller as it was. */
    int  complete_order_mark(uint32_t rank_mask = 0xFFFFFFFFu);
    int  complete_order_wait();
    std::vector<RadEvent> wac_end_;          /* the step's end, one a rank (created on first use) */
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
        bool     row_miss = false;   /* S6 strict resolve: a selected block had no row and no mirror */
        int32_t  group = -1;
    };
    std::vector<StreamRead> stream_prev_;   /* what metrics have already been charged */
    /* Pinned landing area for the copies: [n_kv_groups][16] i32, grown on first use. */
    int32_t*                stream_ctl_p_ = nullptr;
    size_t                  stream_ctl_n_ = 0;
    /* (a) THE FOLLOWER RANKS' RESOLVE COUNTERS. The strict resolve runs on every rank with its own
     * ctl; a latch (ctl[13]) on a follower is a step whose rows on that rank were served from
     * neither a row nor the store. Copied beside rank 0's in stream_probe_issue (same stream, same
     * step) and checked in stream_probe_take, so a step fails by name whichever rank refused. */
    int32_t*                stream_ctlr_p_ = nullptr;
    size_t                  stream_ctlr_n_ = 0;
    size_t                  stream_ctlr_r_ = 0;
    /* audit #9: the resolve's overflow latch (ctl[3], core/kvstream/latch.h), read for every rank.
     * The clear rides with the copies (stream_probe_issue) and is enqueued only on a step whose own
     * take will read them (latch_clear_after_copy), so the first counter counts clears enqueued, not
     * steps that latched, and the second counts copies left latched on the card for a later take. */
    int64_t                 stream_overflow_rank_ = 0;  /* follower latches that failed a step */
    int64_t                 stream_overflow_sym_  = 0;  /* steps where rank 0 and a follower latched together */
    int64_t                 stream_ovf_clear_n_   = 0;   /* ctl[3] clears enqueued */
    int64_t                 stream_ovf_hold_n_    = 0;   /* ctl[3] clears held back (this step's take is skipped) */
    /* The NVMe KV tier's fetch driver (RADIANCE_KV_NVME=1, core/kvstream/nvmetier.h): each streamed
     * group's ring contents (slot_block: `slots` x layers i32) land in pinned memory with the
     * counters, and the commit hands them to the group's tier, which makes those blocks resident in
     * host rows. The next step's resolve then reads them from a row; nothing here predicts a
     * selection, so no byte a step reads depends on this. With RADIANCE_KV_NVME_HOT=1 the same call
     * is the tier's hot step: the ids are pinned (the selection that just ran) and the rest of the
     * plane is LRU, at the quiesce point that call requires.
     * [n_kv_groups][stream_sel_stride_] i32. */
    int32_t*                stream_sel_p_ = nullptr;
    int64_t                 stream_sel_stride_ = 0;   /* i32 a group in stream_sel_p_ */
    int64_t                 stream_sel_n_ = 0;        /* groups in stream_sel_p_ (a selection that needs more is re-allocated) */
    int64_t                 stream_tier_fetched_ = 0; /* rows the tier filled since the last report */
    int64_t                 stream_tier_missing_ = 0; /* hot ids that had no row since the last report */
    /* Whether this rank's batch carries a resolve control block (a streamed group): what decides
     * which ranks' copies and end events the probe touches. A pure function of the batch, so no
     * per-lane state is needed to read it back in mark_step_end and the take. */
    bool stream_probe_rank_has(const RadBatch* br) const;
    /* `take` is this step's own gate (so.n_rows > 0): its copy is cleared after issue only when a
     * take will read it (core/kvstream/latch.h, latch_clear_after_copy). */
    int  stream_probe_issue(const RadBatch* b, bool take);
    int  stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end);
    /* kv nvme S5: the per-commit completion seam (core/kvstream/nvmetier.h). `stream_before_` is
     * each entry's committed length captured just before lsched().commit; after the commit this
     * reports every whole block whose last token the commit made visible (the engine's only host-side
     * completion point), which marks its bytes FINAL -- the precondition for a row -- and, under
     * RADIANCE_KV_NVME_WRITE_AT_COMPLETION, writes it to the group's store and publishes it, so the
     * block has an extent before any later call can name it. Called from finish_step whenever the
     * tier is on; a no-op with the tier off. */
    std::vector<int64_t> stream_before_;
    int  stream_complete_blocks(const RadBatch* b, const StepPlan& plan);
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
    /* kv nvme S6: the pass's stage ranges fetched into EVERY rank's tier rows, before its release
     * (rows mode only). One verdict for the group: a block no rank can serve fails the step here,
     * with the rank, the block and its BLKDBG history, so no rank enters the pass and no rank takes
     * an early exit its peers' device collectives wait for. Called with every rank parked, after
     * prepare_release (which installed the runs) and before the release barrier. */
    int  kvstream_stage_fetch(Scheduler& q, const RadBatch* b);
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
    /* Qwen loop round 87 lever VCF (fn4 draft_vconf; rad_drafter_round_scores): rank 0's round-score plane, copied behind every
     * draft round into sconf_host_ ([round][max_seqs][pitch] f32) while the switch asks (sconf_mode_, latched at the drafter's
     * issue); sconf_ev_ after the last copy. sconf_apply hands each drafting row's per-position probabilities to the scheduler
     * once a step: in issue_ahead behind a wait for sconf_ev_ under 1 (sconf_gate), at finish_serial_drafter otherwise. */
    rad_buf  sconf_buf_ = 0;
    int64_t  sconf_pitch_ = 0;
    float*   sconf_host_ = nullptr;
    RadEvent sconf_ev_ = nullptr;
    int      sconf_mode_ = 0, sconf_rows_ = 0, sconf_rounds_ = 0;
    bool     sconf_applied_ = true;
    int64_t  sconf_n_[3] = {};   /* gates waited, score sets handed over, rows */
    double   sconf_wait_ms_ = 0.0;
    int  sconf_gate();
    void sconf_apply();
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
              PH_WAC, PH_FETCH,   /* S4-TRACE: the completion's store writes, and the fetch driver */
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
               (window_snapshots(p, cfg_) || df2_hybrid_snap(p));
    }
    /* lever DF2S (qwen4-df2s, 05.12.2026): under RADIANCE_FN4_DF2=1 (the Qwen 4 plugin's DFlash2 word, read by lever DF2's
     * core too) a windowed block drafter's window rides in the snapshot on a model WITH linear state as well -- beside the
     * state (KVManager::set_drafter_window_snapshot(on, true)), saved behind the drafter's context pass as above -- so a
     * prefix hit resumes the drafter at the snapshot instead of recomputing its window (draft refill and lever DF2's
     * give-back, which stay the fallback for a slot without it). RADIANCE_FN4_DF2_SNAP=0 at start keeps the refill form.
     * Only where the prefix cache takes snapshots (an interval). */
    bool df2_hybrid_snap(const Program& p) const {
        const char* e = std::getenv("RADIANCE_FN4_DF2");
        const char* x = std::getenv("RADIANCE_FN4_DF2_SNAP");
        return e && *e && *e != '0' && !(x && *x == '0') && cfg_.prefix_cache && cfg_.checkpoint_interval > 0 &&
               p.drafter.window > 0 && program_linear_state(p);
    }
    /* The drafter's window rides in the window snapshot (KVManager::drafter_window_snapshot), so
     * the checkpoint save waits for its context pass (save_checkpoints). */
    bool drafter_snap_ = false;
    int  save_checkpoints();
    int  restore_checkpoints(const StepPlan* of = nullptr);   /* a prefix hit's snapshot restores, before the release (lsched()'s
                                                               * plan; lever NCA: the step issued ahead's) */
    /* A tree drafter (rad_drafter_tree), driven on the card only: ADV_BTAKE takes its parents,
     * ADV_COMPACT moves the accepted path's K and V after the acceptance, and ADV_CTXTREE stages
     * the context pass by that path. */
    bool    tree_ = false;
    rad_buf tree_parents_ = 0;
    int     tree_compact(int rows);
    /* ds41-acc: a chain block drafter's confidence plane and alternative branches
     * (rad_drafter_confidence / rad_drafter_alternatives, core/sched/draft_conf.h), rank 0's
     * handles, copied to the pinned planes behind the query pass while the switches ask for them
     * (dspark_conf / dspark_alt). A gate (dspark_conf 1, 5..95, 101..195) waits for conf_ev_ before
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
    int  arena_level(int64_t rows) const;
    std::vector<int64_t> arena_rows_;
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
    /* qfn-on-ds lever TIP (Qwen loop round 21; RADIANCE_FN4_TIP=1, a plugin serving rad_tip_set): lever TI's snapshot at the
     * start of the step's last piece, its state rows staged by the plugin straight into the checkpoint slot from between a
     * state op's two launches (tip_stage). One per rank, set on the rank's thread around its issue (rank_loop) and read
     * by save_checkpoints: the step's row, sequence, slot, the rows staged and the groups the plugin leaves as the step
     * leaves them (rad_tip_free: not read by a resume at a piece start). */
    struct TipRank {
        Engine*  e = nullptr;
        int      rank = 0;
        int64_t  row = 0;
        uint64_t seq = 0;
        int32_t  ck = -1;
        std::vector<int32_t> slots;                /* the sequence's state slot a group (state_slots_of) */
        std::vector<std::vector<uint8_t>> staged;  /* [group][layer] */
        std::vector<int32_t> free_groups;
        int      fail = 0;
        uint64_t rows = 0;                         /* rows staged, this rank's (read for the engine's line) */
    };
    bool     tip_on_ = false;
    /* lever NCA (fn4 sched_ahead_all bit 2): the step issue_ahead is releasing is a newcomer's lone piece (rank threads: lever
     * TIP's plan is plan_next()); its restore ran there (the loop top skips it); pieces issued so far */
    std::atomic<bool> nca_issue_{false};
    bool     nca_restored_ = false;
    int64_t  nca_issued_ = 0;
    std::vector<TipRank> tip_;
    uint64_t tip_saves_ = 0;
    static int tip_stage(void* u, int group, int layer, void* stream);
    /* The step's TIP snapshot (an entry whose snapshot lies inside it, on the only prefill sequence): its row in the step,
     * or 0 (none); `e` the entry. */
    int64_t tip_row_of(const StepPlan& plan, const StepEntry** e) const;
    /* qfn-on-ds Qwen tp8 S7b (round 43; RADIANCE_PP_HEAD_SNAP=1 on a leader at W(h > 0, t), engine_lanes.cpp lanes_init): a
     * chunk-END snapshot's head layers [0, h) staged inside the chunk's HEAD part -- the rank thread names it to the plugin
     * around the head issue (rank_loop: rad_tip_set row -1), the plugin hands every head layer's state rows to head_stage
     * before X1's send, which copies them into the snapshot's checkpoint slot of every such entry of the issue; the entry
     * waits in `done` (another lane's head may be issued before its save) and save_checkpoints saves the rest of its rows
     * (the tail layers, as the step leaves them). One HsRank a rank. */
    struct HsEntry {
        uint64_t seq = 0;
        int32_t  ck = -1;
        std::vector<int32_t> slots;                /* the sequence's state slot a group (state_slots_of) */
        std::vector<std::vector<uint8_t>> staged;  /* [group][layer row] */
        int64_t  rows = 0;
    };
    struct HsRank {
        Engine* e = nullptr;
        int     rank = 0;
        int     fail = 0;
        std::vector<HsEntry> cur;    /* this head issue's entries (head_stage copies each one's row) */
        std::vector<HsEntry> done;   /* staged, waiting for their save */
    };
    bool     head_snap_ = false;
    std::vector<HsRank> hs_;
    std::mutex hs_mu_;
    uint64_t hs_saves_ = 0, hs_rows_ = 0;
    static int head_stage(void* u, int group, int layer, void* stream);
    bool     pp_head_now() const;   /* the pass the ranks issue now is a leader's HEAD part (engine_node.cpp) */
    int64_t  arena_floor_ = 0;
    int64_t  arena_last_ = 0;
    uint64_t arena_floor_ns_ = 0;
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
};

}  /* namespace rad */
