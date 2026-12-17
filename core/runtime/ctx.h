/* ctx.h -- the run phase. Ordinary C++ with one rule: it may only issue handles obtained during
 * declare (spec §3.2).
 *
 * Declare already resolved every op against the kernel hierarchy per band and domain, the buffer
 * plan sized one arena for the worst step, and the planner assigned every weight a tier and site.
 * A step indexes a bucket table, copies a tensor template per operand, patches in pointers and
 * launches.
 *
 * Cost: an issue is single-digit nanoseconds, mostly the 112-byte RadTensor template copies.
 * tests/runtime_test.cpp times it; a hundredfold miss means an allocation or map lookup got onto
 * this path. A 64-layer model issues ~1280 ops a decode step, ~10 us of core time; launching them
 * through hipLaunchKernel would cost 1-2 ms of driver time, which the device backend avoids by
 * writing AQL packets itself (spec §3.2).
 *
 * A pending residency event adds one rad_event_wait per weight per generation, not per issue
 * (residency.h).
 */
#pragma once
#include "../rad_core.h"
#include "arena.h"
#include "rank_barrier.h"
#include "residency.h"
#include "rowprefetch.h"
#include "stager.h"
#include "device/device.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <string>
#include <deque>
#include <vector>
#include <unordered_map>

/* RadCtx is opaque in the ABI (rad_runtime.h only forward-declares it). Completing it as an empty
 * base makes the C handle to C++ object conversion a well-defined static_cast. */
struct RadCtx { };

namespace rad {

class RankBarrier;   /* runtime/rank_barrier.h: a rank fault aborts it (Ctx::step_fail) */

class Registry;
struct XpState;
struct XpLayer;

typedef void (*ArchStepFn)(RadCtx*, const RadBatch*);

/* "[shape]/[stride]" of a tensor's live dimensions, for diagnostics. */
std::string tensor_shape_str(const RadTensor& t);

/* fn4 (15.11.2026, qwen/build2/STALL.md): whether a program that declares a second lane (Program::scratch_regions > 1)
 * gets that lane's stream at Ctx::init instead of on its first use mid-run. On unless RADIANCE_FN4_LANE_EAGER=0 at start
 * (today's lazy build, for comparison). Read once; the VRAM budget's settle check reads it too. */
bool ctx_lane_eager();

/* ------------------------------------------------------------------ the issue plan */
/* One resolved (op, band, domain) with everything that does not change per issue filled in: the
 * geometry view, the scratch pointer, the instance init() returned, rank and world size. Per issue
 * we set `t` and `n_t` and call `launch`.
 *
 * `launch` is hoisted out of row->info to save a pointer chase; `row` is read only when a launch
 * fails. */
struct IssuePlan {
    RadArgs          args{};
    RadLaunchFn      launch = nullptr;
    const KernelRow* row    = nullptr;
    /* For a row that ends the link hold itself: the geometry's parameters plus `link_gate`. Null
     * for every other row, so a step that holds nothing (every decode step) never reads the word. */
    const RadParam*  gate_p = nullptr;
    int              gate_n_p = 0;
    /* Resolved::ranged_div: an issued value this does not divide is refused. 0 for most rows. */
    int64_t          ranged_div = 0;
    /* tp8 loop M6F (RADIANCE_AR_SETS=2): a collective row's second instance, taken in place of args.instance by an
     * issue from a Ctx whose pass slot is 1 (qfn-on-ds Q5b S0: Ctx::set_ar_set; the DS side branch picked it by lane 1)
     * (Resolved::instance1); null for every other row and without the env. */
    void*            instance1 = nullptr;
};

/* Per declared op. Trivially copyable: it holds offsets into two flat Ctx-owned arrays (bucket
 * table, issue plans), so a step touches one small dense record per op. */
struct OpPlan {
    const OpInfo* info     = nullptr;
    int32_t       band_off = 0;      /* into Ctx::band_table_ */
    int32_t       n_bands  = 0;
    int32_t       plan_off = 0;      /* into Ctx::issue_table_, band * RAD_N_DOMAINS + domain */
    /* The schema's operand count, cached so the arity check avoids a cold OpInfo, -1 when the op
     * has no schema; and the count without its trailing optional operands, which an issue may
     * leave out. */
    int32_t       n_opd_schema   = -1;
    int32_t       n_opd_required = -1;
    bool          issued   = false;  /* did the run phase ever issue it (spec §16's graph dump);
                                        the step path and the HTTP graph dump meet on it through
                                        std::atomic_ref (Ctx::flush_issued, rad_graph.cpp) */
    /* Whether issuing it puts bytes on the interconnect. Set at bind from the resolved rows
     * (rad_kernel_collective) and the conventional all_reduce. The weight stager's copies share
     * the link and give way to it while it runs (Ctx::issue_body). */
    bool          collective = false;
    /* The conventional all_reduce, whose `n` is the message's element count, so its link bytes
     * can be counted (ar_bytes) apart from the expert mover's. */
    bool          billed = false;
    /* Runtime LoRA: this gemm's row in Program::lora_sites, -1 for every op that is not one. */
    int32_t       lora_site = -1;
    /* Its position in the declared order, or its anchor's for a core-appended op: what the second
     * lane's window (Program::lane1_w0..lane1_w1) is checked against. */
    int32_t       order = 0;
    /* A row gather (runtime/rowprefetch.h): on the host, its rows on the mapped tier are read
     * ahead before the kernel runs. Matched by name once here, like `billed`. */
    bool          row_gather = false;
};

/* ------------------------------------------------------------------ routing handoff */
/* A ring of routing-histogram staging banks, indexed by step, so the heat engine reads histograms
 * the device has actually written.
 *
 * The ring must be as deep as the host's run-ahead. Issue returns immediately, so on a long
 * prefill the host can be many steps ahead of the card; a shallow ring overwrites a bank before
 * its copy lands, and the layer's evidence is lost. The drain credits every landed bank, not only
 * the newest.
 *
 * Cost is one int32 per expert per layer per bank (~50 KiB a bank for 49 layers x 254 experts).
 * Losses still happen past the ring's depth and are counted (route_dropped) and printed at
 * shutdown. */
static const int kRouteBanks = 32;

struct RouteSlot {
    RadRouting routing{};
    int32_t*   staging[kRouteBanks] = {};   /* this layer's row of the bank's host copy */
    int        step[kRouteBanks]    = {};
    /* How many times this layer reported into that bank. A draft head reports once per draft
     * pass (n_spec times a step) into the same step's bank, each overwriting the last. The
     * histograms arrive by async copy and cannot be summed here, so the bank is credited `reports`
     * times, which is right when the passes route from the same distribution. Without it the heat
     * engine undercounts the draft head's routing and starves its resident set. */
    int        reports[kRouteBanks] = {};
    /* Whether the drain has taken this bank. A bank recycled while this is false is an exact
     * count of one lost histogram. */
    bool       credited[kRouteBanks] = {};
    int        reported   = -1;      /* the last step this layer reported at all */
};

/* ------------------------------------------------------------------ construction */
/* Where a KV group's pool lives, bound at load; RAD_OPK_KV resolves through it. The per-step
 * RadKVGroupBatch carries slot mapping, block table and lengths; the pool base belongs to the
 * block manager and does not change between steps.
 *
 * One cache per bound layer: the operand's `offset` is the layer, `layer_stride` separates layers.
 * The builder refuses a group with no bound layers at declare.
 *
 * The shape lives here because the core holds every number in it (RadKVGroupDecl plus the block
 * manager's sizes); a kernel cannot rebuild it from op parameters, since the conv window depth
 * (`conv_width - 1 + n_spec`) and slot count (`max_num_seqs`) are in none. Shims refuse a cache
 * operand that is not rank 4 (paged) or rank 3 (conv), so it never arrives as a flat span.
 * Layouts, as libref/ref_ops.h defines them:
 *
 *     FULL / WINDOW  [n_blocks, n_head_kv, block_size, 2 * head_dim]   K then V inside a slot
 *     LINEAR         [n_states, n_head_kv, state_dim[0], state_dim[1]]
 *     CONV           [n_states, n_head_kv * head_dim, conv_slots]      channel-major, then time
 */
/* One of a streamed group's two views of its allocation (kvstream/bind.h). `depth` is the stripe
 * count it presents: 0 for the ring's `n_layers`, 1 for the stage, where every layer aliases
 * offset 0. */
struct KVViewState {
    int64_t layer_stride = 0;
    int64_t bytes = 0;
    int64_t depth = 0;             /* 0: n_layers; 1: every layer at offset 0 */
    int64_t shape0 = 0;            /* the operand's [blocks] extent for this view */
    int64_t base_off = 0;          /* fn4 kvs_apart: the view's offset from the pool's base (the stage past the ring) */
};

/* A byte range of one layer's row in a streamed group's mirror and stage (kvstream/stage.h,
 * "Volume"): both are laid out by block id, so one range is the same offsets in either. */
struct KVStageRun {
    int64_t off   = 0;
    int64_t bytes = 0;
    /* lever CST (kvstream/cst.h): the range's offset in the stage when it is not `off` (a translated slot run: mirror
     * block b at stage slot s(b)); -1 = identity, today's every range. */
    int64_t dst   = -1;
};

struct KVPoolBinding {
    void*    base = nullptr;
    int64_t  layer_stride = 0;      /* bytes between one layer's cache and the next */
    /* qwen4-bksh lever BKSH (kvstream/plan.h): the group's compact view, RAD_KV cols -2 -- `shard_off` bytes past a layer's start, its
     * `shard_rows` rows (the rank's compact rows of a sharded dense-read group); -1 = the group has none */
    int64_t  shard_off = -1;
    int64_t  shard_rows = 0;
    int64_t  bytes = 0;             /* the whole group's pool, for the bounds check */
    uint32_t dtype = RAD_DT_INVALID;
    /* Absolute model layer -> cache slot in this group. A lookup, not a subtraction, because a
     * group's layers need not be contiguous. -1: the group does not hold that layer (a caller
     * bug). */
    std::vector<int32_t> layer_slot;
    uint32_t rank = 0;              /* 0 when the group has no plan: the operand stays a flat span */
    int64_t  shape[RAD_MAX_RANK] = {0};
    /* The active view's stripe count, as KVViewState::depth. */
    int64_t  depth = 0;
    /* Both views of a streamed group's allocation; the stage only when the plan's depth is 1. The
     * active fields above are set from one of them before each pass (kvstream_enter). */
    KVViewState ring;
    KVViewState stage;
    bool        has_stage = false;
    /* fn4 kvs_apart (RADIANCE_FN4_KVS_APART=1 at start, qwen/KV-STREAM-EXACT.md): the stage is funded beside the ring
     * (pool = ring + stage, the stage at pool_base + ring bytes) instead of aliasing it, so a staged pass leaves the ring's
     * bytes and maps valid; pool_base is the allocation's start, `base` the active view's. */
    bool        stage_apart = false;
    void*       pool_base = nullptr;
    /* The ranges of a layer's mirror row a staged pass copies (kvstream/stage.h, "Volume"), set
     * each step. Empty copies the whole row. */
    std::vector<KVStageRun> stage_runs;
    /* Qwen loop Form A step (1), lever RIDE (RADIANCE_FN4_KVS_RIDE=1 with kvs_apart): the step's ranges in full
     * (stage_runs_full: every sequence's tables) and for a trunk MIXED pass whose decode rows ride the ring
     * (stage_runs_ride: the prefill sequences' tables only); kvstream_enter makes one of them stage_runs for each pass and
     * sets `ride` for a pass whose decode rows attend on the ring (rad_kv_stage_layer then answers 3). */
    std::vector<KVStageRun> stage_runs_full, stage_runs_ride;
    bool        has_ride_runs = false;
    bool        ride = false;
    /* Qwen build lane, lever KVSC (RADIANCE_FN4_KVS_SLOT, core/kvstream/slotc.h): the stage's allocation as a slot cache --
     * `slots` = every bound layer for `slot_n` whole blocks (layer i at stage base + i * slot_n * block bytes), and this
     * rank's translated arrays past them. A pass whose batch names `slot_table` as the group's block table takes this view
     * (kvstream_enter sets `slot_on`); its stores wait for the rank's promotion copies of the step (`slot_ev`, one a bound
     * layer) instead of staging. Unset: has_slots false and nothing below is read. */
    KVViewState slots;
    bool        has_slots = false;
    bool        slot_on = false;
    int64_t     slot_n = 0;
    int32_t*    slot_table = nullptr;    /* device: [rows, pitch] the build's block table with slots for ids */
    int32_t*    slot_flat = nullptr;     /* device: [max_tok] the build's flat slots, translated (the identity store's) */
    std::vector<RadEvent> slot_ev;       /* per bound layer: the last promotion list of that layer on this rank */
    std::vector<uint8_t>  slot_ev_live;  /* per bound layer: a list was handed over since bring-up */
    /* Qwen CORUN-STRUCT lane, lever CST (RADIANCE_FN4_KVS_CST, core/kvstream/cst.h): the stage is a fixed capacity of
     * translated slots. Every staged pass must name `cst_table` (this rank's translated block table in the step slab) as the
     * group's block table; kvstream_enter then takes the stage with the build's translated ranges (cst_on), and the identity
     * store takes `cst_flat` (rad_kv_stage_slots). A staged pass naming another table fails its step. Unset: has_cst false. */
    bool        has_cst = false;
    bool        cst_on = false;
    int32_t*    cst_table = nullptr;     /* device: [rows, pitch] the build's block table, stage slots for staged rows */
    int32_t*    cst_flat = nullptr;      /* device: [max_tok] the build's flat slots, translated (the identity store's) */
};

/* The KV stage's driver (kvstream/stage.cpp), declared here for Ctx::tape_kv_stage. */
int kvstage_run(Ctx* c, int group, int layer, bool after);

struct CtxDesc {
    Program*        program     = nullptr;
    int             rank        = 0;
    int             world_size  = 1;
    int             device      = 0;        /* the one device this rank owns */
    /* The engine's rank barrier: a step failure taken on this rank's thread aborts it, so the
     * step thread leaves its join and reports by name instead of waiting for a rank that has
     * stopped issuing (07.12. audit). Null in a test with no barrier. */
    RankBarrier*    barrier     = nullptr;
    RadStream       stream      = nullptr;  /* null: the Ctx creates its own compute stream */
    ResidencyTable* residency   = nullptr;  /* null in the all-in-VRAM case */
    ArchStepFn      arch_step   = nullptr;  /* the architecture plugin's rad_arch_step */
    uint64_t        (*arch_pass_key)(RadCtx*, const RadBatch*, const int32_t*) = nullptr;
    bool            profile_ops = false;    /* spec §16, and it changes what you measure */
    /* --row-prefetch: a host gather's rows on the mapped tier are read ahead of (or beside) its
     * kernel (runtime/rowprefetch.h). */
    bool            row_prefetch = true;
    /* --debug-tape-dump: the first recording of each draft pass kind lists its dispatches on
     * stderr (TAPEDUMP lines) and which of them start unordered behind the one before. */
    bool            tape_dump = false;
    /* Whether a repeated pass may be recorded and played back. False for a caller whose pass
     * issues work the batch does not describe (e.g. a test driving another component through
     * run_step), since a recording keyed on the batch would replay the wrong pass. */
    bool            record_passes = true;

    /* By rad_kvgroup. Bound rather than derived because the pools may not exist yet when the Ctx
     * is built. */
    std::vector<KVPoolBinding> kv;

    /* The kernel registry, read only by the op oracle (RADIANCE_OP_ORACLE) to resolve the
     * reference library's host rows. Null: the oracle checks a band only where the reference
     * library won its host row. */
    Registry*       registry    = nullptr;
    /* qfn-on-ds F65 (lever BGL stage 2b): CUs every queue this Ctx creates leaves to the card's other queues
     * (rad_stream_cu_keep; 0 = the whole card). A second Ctx a rank whose passes run beside the first's: its collectives
     * and chained launches spin on peer cards, so without a region it cannot enter, its spinners can hold every slot a
     * first-Ctx collective's blocks need while their twins on a peer wait behind the second Ctx (FINDINGS F65). */
    int             cu_keep     = 0;
};

/* tp8 loop P31 (issue.cpp): RADIANCE_SLOW_ISSUE_MS's value (0 = off), and the process's pass-line budget (the count so far) */
double  slow_issue_ms();
int64_t slow_issue_rows();   /* RADIANCE_SLOW_ISSUE_ROWS: the smallest pass that prints (default 512) */
int     slow_pass_line_take();

/* ------------------------------------------------------------------ Ctx */
class Ctx : public RadCtx {
public:
    Ctx();   /* out of line, beside ~Ctx: xp_ points to a type this header only names */
    ~Ctx();
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;

    int  init(const CtxDesc& d);
    void shutdown();

    /* ---------------------------------------------------------- the hot path */
    int issue(rad_op h, const RadOperand* opd, int n_opd, int64_t n);
    /* A weight stager for the passes it arms for (runtime/stager.h); null for none. */
    void set_stager(OpStager* s) { stager_ = s; }
    /* The engine's rank barrier, for the loud failure path (Ctx::step_fail aborts it). */
    void set_barrier(RankBarrier* b) { barrier_ = b; }

    /* ---------------------------------------------------------- the step driver */
    /* Sets the batch and calls the architecture plugin's rad_arch_step. Under tensor parallel each
     * rank thread owns one Ctx and device, and all share the same const RadBatch by pointer
     * (spec §1). Returns RAD_OK or the first refusing kernel's status, latched because
     * rad_arch_step is void. */
    int run_step(const RadBatch* b);

    /* Call once on the rank thread before its first run_step: the backend's current device is
     * thread-local, and init may have run on another thread. */
    int bind_thread();
    /* The runtime LoRA slot every row of the generator passes that follow runs with, -1 for none
     * (Ctx::issue_lora). Set by the pass loop before it releases the rank for a pass. */
    void set_gen_lora_slot(int32_t s) { gen_lora_slot_ = s; }

    /* ---------------------------------------------------------- run-phase queries */
    const RadBatch* batch()      const { return batch_; }
    int             rank()       const { return rank_; }
    /* Whether repeated passes are recorded and played back (prepare() says when they are not). */
    bool            records_passes() const { return tape_on_; }
    /* Whether the pass being issued is being recorded. */
    bool            recording()  const { return rec_ != nullptr; }
    /* A KV stage call while recording: a host step that re-runs at every play, because its DMA
     * list is not a queue packet (kvstream/stage.cpp; xprefetch.cpp does the same). */
    int tape_kv_stage(bool after, int group, int layer) {
        TapeStep st;
        st.kind = (uint8_t)(after ? kTapeKvStageAfter : kTapeKvStage);
        st.a = group;
        st.b = layer;
        return tape_host(st, [&] { return kvstage_run(this, group, layer, after); });
    }
    /* This rank's device ordinal, for the calls that name a card rather than a stream. */
    int             device()     const { return device_; }
    int             wgp_count() const { return wgp_count_; }
    int             world_size() const { return world_size_; }
    RadStream       stream()     const { return stream_; }
    /* qfn-on-ds lever BGL stage 2 (WIP): every stream this Ctx issues on, drained (the compute stream and the second lane's) */
    int             sync_all() const {
        int s = stream_ ? rad_stream_sync(stream_) : 0;
        if (s >= 0 && lane1_) s = rad_stream_sync(lane1_);
        if (s >= 0 && lane1_spare_) s = rad_stream_sync(lane1_spare_);
        return s;
    }
    Program*        program()    const { return program_; }

    /* The lane subsequent issues launch on, and its stream. Lane 0 is `stream_`. See lane1_ for
     * the constraints on a second lane. */
    RadStream       cur_stream() const { return lane_ ? lane1_ : stream_; }
    int             lane()       const { return lane_; }
    long long       ar_set1_issues() const { return ar_set1_issues_; }   /* tp8 loop M6F */
    /* qfn-on-ds Q5b S0 (Qwen loop round 22): the pass slot whose collective set this Ctx's issues take -- 0 = the first set
     * (every pass today), 1 = the second (Resolved::instance1 where RADIANCE_AR_SETS=2 built it): a newcomer's prefill pass on a
     * rank's second Ctx beside its decode passes. By slot, not by lane: the Qwen line's lane 1 is a pass's own comm lane
     * (step_pipelined's on1, the delta net's a|b at decode), whose collectives belong to the pass's set. */
    int             ar_set() const { return ar_set_; }
    void            set_ar_set(int s) { ar_set_ = s == 1 ? 1 : 0; }
    int             set_lane(int lane);
    /* Builds the second stream and its events on first use; free when no lane is asked for. */
    int             lane_init();
    /* Order `to` behind everything already issued on `from` (event record + stream wait). The
     * host does not block and neither stream is drained. */
    int             lane_join(int from, int to);

    void* weight_ptr(rad_weight w);
    void* buf_ptr(rad_buf b);
    /* The group-local position of model layer `layer` in the binding's layer_slot, or -1: the
     * index of its host mirror row (rad_kv_layer_index). */
    int64_t kv_layer_index(rad_kvgroup g, int layer) const;
    /* The group's pool binding, for the view switch and the stage. */
    const KVPoolBinding* kv_binding(rad_kvgroup g) const {
        return g < kv_.size() ? &kv_[(size_t)g] : nullptr;
    }
    KVPoolBinding* kv_binding(rad_kvgroup g) {
        return g < kv_.size() ? &kv_[(size_t)g] : nullptr;
    }

    /* ---------------------------------------------------------- routing (spec §5.5) */
    int route_report(int layer, const RadRouting* r);
    /* Layer `layer`'s row of the card-side histogram, when it holds `n_expert` counts; null
     * otherwise. A report naming this row is taken in place (see rad_route_counts). */
    int32_t* route_counts(int layer, int64_t n_expert) const {
        if (!route_dev_ || layer < 0 || (size_t)layer >= route_.size() || n_expert <= 0 ||
            n_expert > route_n_expert_)
            return nullptr;
        return route_dev_ + (int64_t)layer * route_n_expert_;
    }
    /* How many layers report routing (the heat engine's sweep). Zero on a dense model. */
    int               n_route_layers() const { return (int)route_.size(); }
    int64_t           route_n_expert() const { return route_n_expert_; }
    /* Layer `layer`'s card-side counts row when the layer's last report named that row, i.e. its
     * router writes this pass's counts there in stream order (rad_route_counts); null otherwise,
     * including before the layer's first report. `n_expert` and `top_k` are that report's. The
     * file stager reads it to fetch only the experts a small pass routes to. */
    const int32_t* route_counts_live(int layer, int64_t* n_expert, int64_t* top_k) const {
        if (!route_dev_ || layer < 0 || (size_t)layer >= route_.size()) return nullptr;
        const int32_t* row = route_dev_ + (int64_t)layer * route_n_expert_;
        const RadRouting& r = route_[(size_t)layer].routing;
        if (r.expert_count != row || r.n_expert <= 0 || r.n_expert > route_n_expert_ ||
            r.top_k <= 0)
            return nullptr;
        if (n_expert) *n_expert = r.n_expert;
        if (top_k) *top_k = r.top_k;
        return row;
    }

    /* ---------------------------------------------------- the next-layer expert prefetch
     * (xprefetch.h). xp_open at bringup, after placement has made its pinned pools, with their
     * device ranges and unit strides. Where there is nothing to do it stays off and the three
     * calls are no-ops. */
    void xp_open(const uint64_t* lo, const uint64_t* hi, const uint64_t* stride, int n);
    void xp_close();
    int  xp_predict(const RadPrefetchNext* next, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd);
    int  xp_mark();
    int  xp_step(int layer);
    /* Drain, do not sample. `next_histogram` returns the oldest bank holding a landed histogram
     * for a step in (`after_step`, `before_step`), or -1. A caller loops on it with the step it
     * last credited, so it sees every histogram in order -- and it is never handed a newer bank
     * while an older one in range is still in flight: that -1 means "come back", so the older
     * histogram is not passed over. The readers below take that bank; they return null / -1 / 0
     * for a layer that never reported.
     *
     * `before_step` is the step about to be issued; its bank is unfinished, because a drafting
     * step runs several passes into one bank and the drain runs before each.
     *
     * `landed`, when given, is kRouteBanks entries initialised to -1 and filled in as banks are
     * queried, so a sweep over all layers queries each bank's event once. */
    int               next_histogram(int layer, int after_step, int before_step,
                                     int8_t* landed = nullptr) const;
    const int32_t*    last_histogram(int layer, int bank) const;
    int               last_histogram_step(int layer, int bank) const;
    /* Reports into that bank: 1 normally, n_spec for a draft head. See RouteSlot::reports. */
    int               last_histogram_reports(int layer, int bank) const;
    /* Histograms the ring lost: banks recycled for a later step while still uncredited, i.e. the
     * ring is shallower than the host's run-ahead. Another pass of the same step reporting into
     * its bank is not a loss (it counts in `reports`). */
    uint64_t          route_dropped() const { return route_dropped_; }
    /* Called by the drain, so the ring knows which banks are still unread. */
    void              mark_credited(int layer, int bank);
    const RadRouting* last_routing(int layer) const;
    /* The device pointer of the buffer `layer`'s router writes its expert counts to, as the
     * layer last reported it, with `n_expert` set; null when the layer has not reported yet, or
     * when the buffer is a transient one (a routing-aware file stager then reads the layer
     * whole). The router rewrites it every pass before the layer's first expert op, so a copy on
     * the compute stream at the stager's trigger sees the counts of the rows about to run. */
    const int32_t*    route_counts_device(int layer, int64_t* n_expert) const;

    /* ---------------------------------------------------------- the placement seam */
    /* Change an op's execution site. Refuses with RAD_E_NOKERNEL, naming op and band, if the
     * domain has a hole in its bucket table: the planner knew the unavailable sites at declare
     * (§5.1), so this is a planner bug. */
    int  set_op_domain(rad_op h, int domain);
    int  op_domain(rad_op h) const;
    /* ---------------------------------------------------------- diagnostics */
    /* OpPlan::issued -> Program::ops[i].issued, which /graph publishes. Must run at the end of
     * every step, or the graph dump reports every op as never issued. */
    void        flush_issued();
    void        dump_profile() const;      /* spec §16, opt-in, with its caveat printed */
    const char* step_error() const { return step_fail_.c_str(); }
    int64_t     stream_waits() const { return n_stream_waits_; }
    /* Lane 1 has work lane 0 has not joined (lane1_pending_). */
    bool        lane1_pending() const { return lane1_pending_; }
    /* Host synchronisations on the step path. Always zero unless per-op timing is on (spec §16);
     * tests read it. Teardown's drain is not counted. */
    int64_t     host_syncs()   const { return n_host_syncs_; }
    /* Of those, the host-op joins that drained the stream because an operand is untracked by the
     * host arena (host_join_drains); tests read it. */
    int64_t     host_drains()  const { return n_host_drains_; }
    /* Host gathers whose rows were read ahead from the mapped tier, and the pages they advised
     * (runtime/rowprefetch.h); tests read them. */
    int64_t     row_prefetch_calls() const { return rowpf_calls_; }
    int64_t     row_prefetch_pages() const { return rowpf_pages_; }
    /* Of the calls, those whose read-ahead ran beside the kernel (runtime/rowprefetch.h). */
    int64_t     row_prefetch_beside_calls() const { return rowpf_beside_calls_; }
    bool        row_prefetch_busy() const { return rowpf_worker_ && rowpf_worker_->busy(); }
    /* This rank's all-reduce traffic. The inter-card link carries both the tensor-parallel
     * all-reduce and the expert mover's transfers; the mover counts its own (MoverStats), so the
     * two can be told apart.
     *
     * `ar_bytes` is the message payload, numel * element size, summed over issues. At two ranks
     * that equals the bytes pushed across the link (one-shot and two-shot alike); at more ranks it
     * is a floor. A lossy wire (--tp-wire) still counts the uncompressed payload.
     *
     * Relaxed atomics: written by this rank's step thread, read by any thread. */
    int64_t     ar_calls() const { return ar_calls_.load(std::memory_order_relaxed); }
    int64_t     ar_bytes() const { return ar_bytes_.load(std::memory_order_relaxed); }

    /* How each pass was run. A play writes recorded packets; every other outcome walks the issue
     * path. `issued_*` split unplayed passes by cause: no key, key refused, key seen first time.
     * `audited` counts plays re-issued to check the tape. `dispatched` is the kernels plays wrote,
     * `unordered` those without the barrier bit (haz_mark). Same threading as ar_calls. */
    struct PassCounts {
        int64_t played = 0, recorded = 0, audited = 0;
        int64_t issued_unkeyed = 0, issued_refused = 0, issued_first = 0;
        int64_t dispatched = 0, unordered = 0;
    };
    PassCounts  pass_counts() const {
        PassCounts c;
        c.played         = pc_played_.load(std::memory_order_relaxed);
        c.recorded       = pc_recorded_.load(std::memory_order_relaxed);
        c.audited        = pc_audited_.load(std::memory_order_relaxed);
        c.issued_unkeyed = pc_unkeyed_.load(std::memory_order_relaxed);
        c.issued_refused = pc_refused_.load(std::memory_order_relaxed);
        c.issued_first   = pc_first_.load(std::memory_order_relaxed);
        c.dispatched     = pc_dispatched_.load(std::memory_order_relaxed);
        c.unordered      = pc_unordered_.load(std::memory_order_relaxed);
        return c;
    }
    void*       arena_base()   const { return arena_.base(); }
    void*       scratch()      const { return arena_.scratch(); }

    /* ---- the arena's levels ------------------------------------------------------------------
     *
     * Level 0 is the plan the arena was built for, every buffer sized for the largest step. A
     * later level packs the same buffers for steps of at most `rows` tokens (ArenaLevel,
     * core/build/rad_bufplan.cpp); the arena past its `end` is then lent to the expert slab. The
     * fixed region has the same address in every level, so persistent buffers survive a change.
     *
     * Invariant: the level changes only between steps, while this rank's thread is parked. The
     * operand guard in issue checks the active level's extents, so a step larger than its level
     * is refused instead of writing into lent memory. */
    int         add_level(int64_t rows, const std::vector<int64_t>& offset,
                          const std::vector<RadBufDecl>& decl);
    int         set_level(int level);
    int         level() const { return level_; }

    /* The key a pass over `b` is recorded and played under (see "recorded passes" below); 0 for a
     * pass that is never recorded. Public so tests can check that it reads every dependency. */
    uint64_t    pass_key(const RadBatch* b) const { return pass_key(b, nullptr, nullptr); }
    /* Qwen loop round 73 (RADIANCE_LOG_PASS_CAUSE): the same key, and -- for the cause log only -- why it is 0 (`why`:
     * kPassWhy* below) and the running hash at the end of each of its kPassKeyParts sections (`parts`: shape scalars,
     * pointers, KV groups, the architecture's geometry, level + epochs, arena + lane / touch flags), so two sightings of
     * one shape show the first section that differs. Either may be null; the key does not depend on them. */
    static constexpr int kPassKeyParts = 6;
    enum : int { kPassWhyKeyed = 0, kPassWhyEnc = 1, kPassWhyDynSplit = 2, kPassWhyWords = 3, kPassWhyGen = 4,
                 kPassWhyPpLive = 5, kPassWhyArch = 6 };
    uint64_t    pass_key(const RadBatch* b, uint64_t* parts, int* why) const;

private:
    int  prepare();
    int  bind_arena();
    int  bind_buffers();
    int  bind_weights();
    int  bind_ops();
    int  issue_lora(rad_op h, const RadOperand* opd, int n_opd, int64_t n);
    int32_t gen_lora_slot_ = -1;
    int  bind_routing();
    int  bind_profiling();
    int  check_domain(rad_op h, int domain) const;
    /* Whether the kernel serving this op on `domain` reads the layout the weights are stored in.
     * A weight is stored once, in the claiming device row's arrangement, so a domain move can hand
     * a kernel a plane of the right size in the wrong order. Fills `why`; the caller picks the
     * severity. */
    int  check_domain_layout(rad_op h, int domain, std::string* why) const;
    void profile_collect();
    uint64_t route_dropped_ = 0;

    /* Handle-to-pointer resolution for the issue path and rad_weight_ptr. Waits on a pending mover
     * event on the stream, never on the host. */
    void* resolve_weight(rad_weight w);

    /* ---- weight tables (RAD_OPK_WTAB), issued by routed mixture-of-experts layers.
     *
     * A run of consecutively declared weights becomes a device array of pointers, because after
     * placement a layer's experts are not contiguous. One table per (op, operand position), bound
     * at prepare.
     *
     * The first issue resolves every entry and uploads the array from `host` (pinned, since the
     * copy is async). After that the device array changes only by patch (runtime/wtab.h):
     * sync_residency queues ResidencyTable::changes against the tables holding each weight, and
     * the next issue resolves those entries and writes the ones that differ from `cur`. */
    struct WeightTable {
        uint64_t   key   = 0;         /* (op << 32) | operand position */
        rad_weight first = 0;
        int64_t    n     = 0;
        void**     host  = nullptr;
        void*      dev   = nullptr;
        /* Entries' dtype, rank, shape and stride are checked against entry 0 once, at the first
         * issue; they are declaration facts and cannot change. */
        bool       checked = false;
        std::vector<void*>   cur;     /* what the device array holds, entry for entry */
        std::vector<int32_t> pend;    /* entries a residency change named since the last issue */
        bool                 full = false;   /* every entry: the templates were rebound */
    };
    /* Which tables hold a weight, as a linked list per weight: `wmemb_head_[w]` indexes `wmemb_`,
     * -1 means none. Two ops may share a run, so a weight can be in several tables. */
    struct WMemb { int32_t slot, entry, next; };
    std::vector<int32_t>  wmemb_head_;
    std::vector<WMemb>    wmemb_;
    /* Whether a weight was ever resolved directly into an operand (RAD_W, rad_weight_ptr) rather
     * than through a table. Such a pointer is in the pass's arguments, so moving it bumps
     * `dense_epoch_`; moving a table-only weight changes one device entry. */
    std::vector<uint8_t>  w_direct_;
    uint64_t              dense_epoch_ = 0;
    /* Queues the residency table's changes against the tables they touch. Once per pass, before
     * anything is issued. */
    void sync_residency();
    /* Brings the table's device array up to date on the current stream: every entry on the first
     * issue, afterwards the queued ones. */
    int  table_refresh(rad_op h, int operand, WeightTable& t);
    /* ------------------------------------------------------------------ recorded passes
     *
     * A decode pass repeats step after step: same kernels, arguments and queues. The host work
     * that produces it (block code, operand resolution, argument packing, dispatch) is most of a
     * rank thread's time, so a pass is recorded once (DeviceBackend::tape_begin keeps the finished
     * packets and argument blocks) and then written straight into the queues.
     *
     * Key: every batch field a pass's shape or arguments can depend on (counts, host-side bounds,
     * device pointers, KV group geometry) plus the runtime state the issue path reads (arena
     * level, weight templates, dense_epoch_, op domains, lane and host-arena bookkeeping). The
     * batch builder rounds the context-growing bounds (batch.cpp, bound_bucket) so a key holds for
     * many steps. The step number is excluded; only the host-side routing bank depends on it.
     *
     * Host work inside a pass is cut out of the tape and replayed: host-site ops (rerun on their
     * recorded operands), routed-layer reports (host bookkeeping; the copy is in the tape) and
     * weight-table refreshes (table_refresh). An untouched table costs a flag test.
     *
     * Verification: a key is recorded on its second sighting (first, for decode), recorded again
     * and compared on the next, and only then played. Every kAuditPlays plays the tape is compared against a fresh
     * issue. A difference means the key misses a dependency; the step fails, naming the first
     * differing dispatch. */
    enum TapeKind : uint8_t { kTapePlay = 0, kTapeTable = 1, kTapeHost = 2, kTapeRoute = 3,
                              kTapeXp = 4, kTapeXpMark = 5, kTapeXpStep = 6,
                              kTapeKvStage = 7, kTapeKvStageAfter = 8 };
    /* A prefetch call (Ctx::xp_predict), run again where the pass made it. */
    struct TapeXp {
        RadPrefetchNext next{};
        rad_buf         h = 0;
        int64_t         r0 = 0, rows = 0, n_embd = 0;
    };
    struct TapeStep {
        uint8_t kind = kTapePlay;
        uint8_t lane = 0;        /* the lane the host work ran on */
        int16_t opd = 0;         /* kTapeTable: the operand position, for its error message */
        int32_t a = 0, b = 0;    /* play [a, b) | table slot, op | host op index | route index */
    };
    struct TapeHost {
        rad_op           h = 0;
        RadLaunchFn      launch = nullptr;
        RadArgs          args{};           /* as it ran; `t` points at `t` below */
        RadTensor        t[MAX_OPERANDS] = {};
        int64_t          n = 0;
        bool             drain = false;    /* an operand the arena does not track: drain instead */
        /* The lanes whose last host-arena toucher its join waited on when recorded. A play
         * re-records those events in the played stretches, but only the issue path raises
         * host_touch_pending_, so a pass with two host ops would run the second unjoined. */
        bool             touch[2] = { false, false };
        RowPrefetch      rp{};             /* its rows read ahead at every play (rowprefetch.h) */
    };
    struct PassTape {
        uint64_t key = 0;
        RadTape  dev = nullptr;
        std::vector<TapeStep>  steps;
        std::vector<TapeHost>  host;
        std::vector<std::pair<int, RadRouting>> route;
        std::vector<TapeXp> xp;
        /* What the recording added to the Ctx's counters, and the bookkeeping it ended on. */
        int64_t  issues = 0, ar_calls = 0, ar_bytes = 0, stream_waits = 0, host_syncs = 0;
        bool     touch_pending[2] = {};
        bool     scratch_open[2] = {};
        int64_t  plays = 0;
        uint64_t used = 0;
        int32_t  dispatches = 0, unordered = 0;   /* its kernels, and those haz_mark left unordered */
        int32_t  noacq = 0, noacq_ordered = 0;    /* those the acquire rule plays without their acquire */
        int32_t  ika_noacq = 0;                    /* lever IKA: self-acquiring kernels played without it besides */
        int32_t  rco_copies = 0, rco_freed = 0;   /* lever RCO: routing copies tracked, dispatches after one unordered */
    };
    /* The byte ranges each device op of a recorded pass reads and writes, so haz_mark can leave
     * dispatches that depend on nothing still running without the barrier bit. Otherwise the
     * packet processor waits for each kernel to finish before launching the next.
     *
     * Ranges come from the issued operands and their schema roles (weights are never written in a
     * pass; table entries only between played stretches); scratch is a range like any other. An
     * op is opaque, ordered on both sides, if it cannot be bounded: a kernel not marked
     * rad_kernel_concurrent, a collective (its flags are outside every operand), an op with no
     * schema, or an operand with no extent. */
    struct HazOp {
        int32_t  rec0 = 0, rec1 = 0;      /* its dispatches in the tape */
        uint32_t op = 0;
        bool     opaque = false;
        /* Lever RCO (fn4 route_copy_ov): a routing report's copy, the core's own dispatch with no op (`op` names
         * none): its ranges are known, and the acquire rule treats it as it treats every op-less dispatch. */
        bool     route_copy = false;
        const KernelRow* row = nullptr;   /* for --debug-tape-dump only */
        uint32_t rd = 0, n_rd = 0, wr = 0, n_wr = 0;   /* into haz_rng_ */
    };
    std::vector<HazOp> haz_ops_;
    std::vector<std::pair<uintptr_t, uintptr_t>> haz_rng_;
    void haz_note(const OpPlan& p, const IssuePlan& ip, const RadTensor* t, int n_opd, int rec0,
                  int rec1);
    /* Lever RCO: a routing report's copy of `bytes` from `src` to `dst`, recorded as tape records [rec0, rec1). */
    void haz_note_route_copy(const void* src, void* dst, int64_t bytes, int rec0, int rec1);
    uint64_t rco_told_ = 0;   /* draft pass kinds whose first recording under route_copy_ov was logged */
    int  haz_mark(PassTape& t);
    bool tape_dump_ = false;  /* --debug-tape-dump (CtxDesc::tape_dump) */
    bool haz_dump_ = false;   /* haz_mark lists this recording's dispatches (tape_dump_) */

    static constexpr size_t  kTapes      = 24;     /* recorded passes kept, least recently used out */
    /* tp8 S5: a two-node pipeline node with lanes keeps kTapes a lane (each lane's batch is its own set
     * of recordings, and the leader's lane step two: its head, a few dispatches, and its tail); kTapes
     * everywhere else. */
    /* qfn-on-ds lever TCAP (Qwen loop Q117; staged round 58, built round 59): RADIANCE_TAPE_CAP=N (8..1024; read when a Ctx is
     * made) keeps N recorded passes a lane instead of kTapes -- the AgentX decode step after a prefill piece is ISSUED LIVE (the
     * 50-ms step-host rider on agx23: its ranks phase p50 114.85 ms vs 0.12 for a decode step after a decode), i.e. recorded again,
     * when the pieces' own tapes and a moved n_seq push its passes out of the 24; a play writes the recorded dispatches, so the
     * cap moves no byte. Anything else (unset, out of range) = kTapes. */
    static size_t tape_base() {
        const char* e = std::getenv("RADIANCE_TAPE_CAP");
        const long v = e && *e ? std::atol(e) : 0;
        return v >= 8 && v <= 1024 ? (size_t)v : kTapes;
    }
    size_t                   tape_cap_   = tape_base();
public:
    void set_tape_lanes(int lanes) { tape_cap_ = tape_base() * (size_t)(lanes > 1 ? lanes : 1); }
    size_t tape_cap() const { return tape_cap_; }
private:
    static constexpr int64_t kAuditPlays = 1024;

    std::vector<PassTape> tapes_;
    uint64_t              tape_clock_ = 0;
    /* Keys seen once, and keys recorded once and not yet verified. */
    uint64_t              tape_seen_[32] = {};
    size_t                tape_seen_at_ = 0;
    std::vector<uint64_t> tape_refused_;       /* keys whose pass could not be recorded */
    uint64_t              tape_told_ = 0;      /* draft passes whose first recording was logged */
    uint64_t              tape_told_epoch_ = 0; /* the fn4 epoch tape_told_ is for: a switch change logs each kind again */
    bool                  tape_on_ = false;    /* the backend can, and nothing needs every issue */
    bool                  record_passes_ = true;   /* CtxDesc::record_passes */
    PassTape*             rec_ = nullptr;      /* the tape being recorded, while one is */
    int                   rec_mark_ = 0;       /* the backend record its current play step starts at */
    std::atomic<uint64_t> domain_epoch_{0};    /* bumped by set_op_domain */

    int      run_pass(const RadBatch* b);
    int      record_pass(const RadBatch* b, uint64_t key, PassTape* out);
    int      play_pass(PassTape& t);
    void     tape_cut();                        /* while recording: close the current play step */
    /* While recording: `st` becomes a host step that re-runs at every play. Closes the current
     * play step, appends `st` on this lane, and runs `run` with the device tape paused. */
    template <class F> int tape_host(TapeStep st, F&& run) {
        tape_cut();
        st.lane = (uint8_t)lane_;
        rec_->steps.push_back(st);
        tape_pause(true);
        const int rc = run();
        tape_pause(false);
        return rc;
    }
    void     tape_drop(PassTape& t);
    static bool tapes_agree(const PassTape& a, const PassTape& b, std::string* why);
    bool     tape_seen(uint64_t key);           /* true the second time a key is asked about */
    /* Qwen loop round 73 (RADIANCE_LOG_PASS_CAUSE): one 'pass-cause' line (ctx.cpp run_pass) */
    void     pass_cause_log(const RadBatch* b, const char* cause, uint64_t key, const uint64_t* parts);
    bool     pcl_prev_nd_ = false;              /* the last non-draft pass was not a decode pass (cause log only) */
    /* A routed layer's report. `copy` false runs only the host bookkeeping, as a replay does; the
     * copy is in the tape. */
    int      route_report_impl(int layer, const RadRouting* r, bool copy);

    std::vector<WeightTable>              wtabs_;
    std::unordered_map<uint64_t, size_t>  wtab_of_;

    /* Resolves the run, refreshes the table if it moved, and fills `out` with the tensor the
     * kernel sees: entry 0's dtype and trailing extents, `shape[0]` = n, `stride[0]` = 0.
     * Returns RAD_OK, or aborts the step and returns its status. */
    int ensure_weight_table(uint64_t key, rad_weight first, int64_t n, size_t* slot_out);
    int bind_weight_tables();
    int resolve_weight_table(rad_op h, int operand, rad_weight first, int64_t n, RadTensor* out);
    int weight_table_tensor(rad_op h, int operand, const WeightTable& t, const RadTensor& e0,
                            RadTensor* out);
    void free_weight_tables();

    /* Cold, noinline paths, kept out of issue(). */
    int  abort_step(rad_op h, int band, int dom, const IssuePlan& ip, int64_t n, int status);
    int  abort_step_msg(rad_op h, int status, std::string what);

public:
    /* Backs rad_step_fail(): stops the step like an operand rejection, with the caller's
     * message. */
    int  step_fail(const char* what);
    /* The device kernel `h` resolved to on this rank ("?" if it resolved none). For log
     * attribution only. */
    const char* ip_kernel_name(rad_op h) const;
private:
    [[noreturn]] void fatal_issue(rad_op h, int64_t n, const char* why) const;

    /* ---- the op oracle (runtime/oracle.cpp), inert unless RADIANCE_OP_ORACLE names an op. Runs
     * the host kernel for the same (op, band) on a host copy of the device kernel's operands and
     * compares. `oracle_` is null otherwise, so the hot path pays one not-taken branch. */
    struct OracleState;
    OracleState* oracle_ = nullptr;
    void  oracle_open();
    void  oracle_close();
    bool  oracle_arm(rad_op h) const;
    /* Extents, aliasing and per-operand byte counts for one issue. Separate from the copy because
     * a weight-table operand's snapshot is the stacked plane behind its pointers, a size the
     * operand does not state. */
    void  oracle_size(rad_op h, int n_opd);
    int64_t oracle_opd_bytes(int i) const;
    void  oracle_snap(int n_opd, bool post);
    void  oracle_run(rad_op h, const IssuePlan& hip, int64_t seq, int n_opd);
    /* Converts a re-laid weight back, through the device row's inverse, into the logical form the
     * host row reads. False (a named skip) when no valid comparison is possible. */
    bool  oracle_unrelayout(rad_op h, const IssuePlan& hip, const IssuePlan& dip, int64_t seq,
                          int n_opd);
    /* Repeat mode (RADIANCE_OP_REPEAT): re-launches the device plan on the restored inputs and
     * byte-compares the two results, finding kernels that are not a function of their inputs,
     * which a host-vs-device comparison cannot detect. */
    void  oracle_repeat(rad_op h, const IssuePlan& dip, int64_t seq, int n_opd);
    /* The reference library's host plan for (op, band): the band's own host plan when a reference
     * library won it, else one resolved from `registry_` on first use. Null when none exists. */
    const IssuePlan* oracle_reference(rad_op h, int band);
    const IssuePlan* oracle_before(rad_op h, int band, int n_opd);
    void  oracle_after(rad_op h, const IssuePlan& hip, const IssuePlan& dip, int n_opd);

    Program*        program_   = nullptr;
    Registry*       registry_  = nullptr;   /* CtxDesc::registry */
    std::vector<KVPoolBinding> kv_;   /* by rad_kvgroup; RAD_OPK_KV resolves through it */
    ResidencyTable* residency_ = nullptr;
    OpStager*       stager_ = nullptr;
    bool            staging_ = false;     /* the stager armed for the pass being issued */
    int issue_body(rad_op h, const RadOperand* opd, int n_opd, int64_t n);
    ArchStepFn      arch_step_ = nullptr;
    uint64_t        (*arch_pass_key_)(RadCtx*, const RadBatch*, const int32_t*) = nullptr;
    int             wgp_count_ = 32;

    /* The expert prefetch's state (xp_state.h), null while it is off. */
    std::unique_ptr<XpState> xp_;
    void xp_free(XpState& x);
    void xp_serve(XpState& x);
    void xp_judge(XpState& x);
    bool xp_bind(XpLayer& L, int layer);
    int  xp_predict_run(const RadPrefetchNext& next, rad_buf h, int64_t r0, int64_t rows, int64_t n_embd);
    int  xp_mark_run();
    int  xp_step_run(int layer);

    int       rank_       = 0;
    int       world_size_ = 1;
    int       device_     = 0;
    RadStream stream_     = nullptr;
    bool      own_stream_ = false;

    /* ---- The second lane: overlaps the tensor-parallel all-reduce with compute at prefill
     * (order of 15% prefill throughput). Any use must respect these constraints:
     *
     * 1. Every collective rides the same lane. The all-reduce double-buffers its scratch on a
     *    per-block `seq & 1`, so collectives that race differently on two ranks pick different
     *    slots for the same message and deadlock or corrupt.
     *
     * 2. A device-wide arrival counter must be per stream. `split_ctr` in r4d_gemm_fp8a8.hip (the
     *    self-resetting split-K finisher counter) is sound only because its launches are ordered
     *    by one stream, so there is one counter block per stream. Any other plugin kernel with a
     *    device-wide counter must do the same or stay off lane 1; nothing here can check it.
     *
     * 3. The buffer planner packs from one linear order, so two lanes can alias arena bytes
     *    through buffers with disjoint declared lifetimes. The architecture passes every buffer
     *    its second lane touches to `rad_buf_concurrent`, which makes it live for the whole
     *    program, or, where the architecture declares the second lane's window
     *    (rad_lane1_window_begin / _end), across the window and its own declared uses.
     *
     * 4. A slice must land in the same bucket-table band as the whole, or it picks a kernel with
     *    a different summation order and silently changes output. `--debug-graph` prints a model's
     *    band boundaries; a representative set is
     *
     *        8   16   56   64   256   1024   4096   8192   16384   49152   65536
     *
     *    Halving a 4096-token chunk gives 2048 + 2048, inside (1024, 4096]; quartering gives
     *    1024, the top of the band below. A ragged last chunk of 65 halves across 64 and 56. Every
     *    slice must sit strictly above the largest boundary below T, which at 4096 means at most
     *    two slices. The architecture's own T-dependent selections hold at two slices:
     *    `ar_wire_is_exact` flips only below T = 13, and the gated-GEMM fold and fused attention
     *    prologue band at T <= 64.
     *
     * The overlap works because a many-block spinning kernel on one stream does not starve a
     * bandwidth-bound kernel on another: the all-reduce's min(M, 256) blocks spin on a peer flag,
     * and a spinner plus a large copy on two streams cost the max of the two, not the sum. */
    RadStream lane1_      = nullptr;
    bool      own_lane1_  = false;
    /* fn4 (15.11.2026, qwen/build2/STALL.md): the second lane's stream built at init (ctx_lane_eager()), kept aside until
     * lane_init adopts it. Building a hardware queue later, mid-run, needs ~35 MiB of VRAM (its context save area and
     * kernel-argument ring) when the card is full to its headroom, and the driver makes that room by evicting the
     * process's SVM buffers: 46-231 s on the first prefill step that takes lane 1. Until adopted it is not lane1_, so
     * every step that does not ask for lane 1 runs exactly the single-lane path (lane_join, pass_key). */
    RadStream lane1_spare_ = nullptr;
    int       cu_keep_     = 0;         /* qfn-on-ds F65: CtxDesc::cu_keep */
    int       keep_cus(RadStream s);    /* applies cu_keep_ to a stream this Ctx made (said once a Ctx) */
    bool      cu_keep_said_ = false;
    int       lane_       = 0;
    /* tp8 loop M6F: collectives issued with the row's second instance set (RADIANCE_AR_SETS=2) */
    long long ar_set1_issues_ = 0;
    int       ar_set_ = 0;   /* qfn-on-ds Q5b S0: this Ctx's pass slot (set_ar_set) */
    RadEvent  lane_ev_[2] = { nullptr, nullptr };
    /* fn4 PF marks (16.11.2026, qwen/prefill): lane_join(from, 0x100 + k) records mark k on lane `from`'s stream at its
     * current tail; lane_join(0x200 + k, to) makes lane `to` wait for that point only (not for everything issued on the
     * other lane since). A wait on a mark never recorded joins the whole other lane instead. */
    static constexpr int kLaneMarks = 16;
    RadEvent  mark_ev_[kLaneMarks] = {};
    int       mark_lane_[kLaneMarks] = {};
    bool      mark_on_[kLaneMarks] = {};
    /* An op was issued on lane 1 since lane 1 was last joined into lane 0; lane 0 joins it before
     * an op outside the second lane's window (Ctx::issue_body). */
    bool      lane1_pending_ = false;
    /* The last device op on each lane that touched host-domain memory. A host op runs at issue on
     * this thread and must be ordered behind every earlier device op that touched the host arena;
     * on each lane those complete no later than the last one. So a device op with a host-domain
     * operand re-records its lane's event, and a host op waits on those events instead of draining
     * the streams (see the host join in Ctx::issue). */
    RadEvent  host_touch_ev_[2]      = { nullptr, nullptr };
    bool      host_touch_pending_[2] = { false, false };
    int       host_join(const RadOperand* opd, int n_opd);
    bool      host_join_drains(const RadOperand* opd, int n_opd) const;
    int       host_join_wait(bool drain);
    /* Read ahead a host gather's rows on the mapped tier (runtime/rowprefetch.h): which tables
     * this issue reads there, then the madvise over the rows `t[0]` names -- in front of the
     * kernel, or beside it on rowpf_worker_ when longer than kRowAheadInline and its sampled rows
     * are resident; row_prefetch_done() after the kernel returns stops and joins that. Off with
     * --row-prefetch off (CtxDesc::row_prefetch). */
    bool      row_prefetch_on_ = true;
    RowPrefetchScratch rowpf_;
    int64_t   rowpf_calls_ = 0, rowpf_pages_ = 0, rowpf_beside_calls_ = 0;
    std::unique_ptr<RowPrefetchWorker> rowpf_worker_;
    bool      rowpf_beside_ = false;   /* a read-ahead runs beside the kernel being launched */
    void      row_prefetch_plan(const RadArgs& a, const RadOperand* opd, int n_opd,
                                const RadTensor* t, RowPrefetch* out) const;
    void      row_prefetch_run(const RowPrefetch& rp, const RadTensor* t, int64_t n);
    void      row_prefetch_done();
    /* A lane issued a scratch user and the other lane has not been joined behind it since. Keeps
     * two lanes off the shared region at once; lane_join clears its `from` side. See the scratch
     * block in Ctx::issue. */
    bool      scratch_open_[2]    = { false, false };
    bool      scratch_join_warned_ = false;
    /* Where in its region the next scratch user starts. Consecutive users get consecutive slices,
     * wrapping when one does not fit, so independent users share no bytes and may overlap
     * (haz_mark). Reset every pass, so a re-issued pass gets the same slices as its recording. */
    int64_t   scratch_cur_[2]     = { 0, 0 };
    void*     scratch_take(int region, int64_t bytes);
    /* The kernel that last opened each lane's scratch, and its row count, for the warning. */
    const char* scratch_kernel_[2] = { nullptr, nullptr };
    int64_t     scratch_n_[2]      = { 0, 0 };

    Arena arena_;        /* device: the buffer plan plus the shared scratch region */
    Arena host_arena_;   /* only if the program declares RAD_DOMAIN_HOST buffers */

    const RadBatch* batch_ = nullptr;

    /* Per-issue tensor storage, bound into every IssuePlan::args.t at prepare. One array, because
     * issues do not nest. */
    RadTensor tbuf_[MAX_OPERANDS];

    /* Prebuilt tensor templates by handle: a buffer's carries its arena pointer, dtype, shape and
     * packed strides; a weight's carries WeightInfo::ptr. An issue copies one and patches at most
     * the data pointer and dim 0. */
    std::vector<RadTensor> buf_tmpl_;
    std::vector<int32_t>   buf_bits_;
    std::vector<uint8_t>   buf_host_;   /* per handle: a RAD_DOMAIN_HOST buffer */
    /* Every level's templates; `buf_tmpl_` is a copy of the active one. */
    std::vector<std::vector<RadTensor>> level_tmpl_;
    int                    level_ = 0;
    std::vector<RadTensor> w_tmpl_;
    std::vector<int32_t>   w_bits_;
    /* The generation each lane's stream was last made to wait on, a weight. Per lane: the wait
     * orders only the stream it is put on, so a weight resolved on lane 1 (the Gemma 4 26B-A4B's
     * dense arm, which a decode step issues on lane 1 and an overlapped prefill on lane 0) must
     * still be waited on when lane 0 resolves it. Indexed by lane_, like the other per-lane state
     * here: set_lane admits lanes 0 and 1 only. */
    std::vector<uint32_t>  waited_gen_[2];

    std::vector<OpPlan>                 plans_;
    /* Ops not yet seen issued. flush_issued walks only these and drops each once it fires. */
    std::vector<uint32_t>               unflushed_;
    std::vector<int64_t>                band_table_;
    std::vector<IssuePlan>              issue_table_;
    /* Parameter lists (geometry plus `link_gate`) for the launches that take the gate. A deque,
     * so IssuePlan::gate_p stays valid as entries are added. */
    std::deque<std::vector<RadParam>>   gate_params_;
    std::vector<std::atomic<uint8_t>>   op_domain_;   /* sized once, never resized */

    std::vector<RouteSlot> route_;
    int64_t                route_n_expert_ = 0;
    /* route_counts_device has said once that a layer's counts are a transient buffer. */
    mutable bool           route_transient_noted_ = false;
    /* A bank is one step's histograms for every layer: [kRouteBanks][n_layer][n_expert] in pinned
     * host memory. A report copies a layer's counts into its row of the card-side
     * [n_layer][n_expert] (an on-card copy that orders nothing else); the end of the pass copies
     * the touched rows into the step's bank in one transfer and records the bank's event. See
     * route_report. */
    int32_t*               route_pool_     = nullptr;   /* host */
    int32_t*               route_dev_      = nullptr;   /* card */
    RadEvent               route_done_[kRouteBanks] = {};
    /* The layers this pass reported into `route_bank_`, as [lo, hi]; lo > hi when none. */
    int                    route_bank_ = -1, route_lo_ = 1, route_hi_ = 0;
    int                    route_flush();

    /* Profiling. Off by default; when on it adds synchronisations that change the mover's slot
     * supply, so profiled and unprofiled runs are not comparable (spec §16). */
    bool                 profiling_ = false;
    struct ProfSlot { RadEvent a = nullptr, b = nullptr; int32_t op = 0; uint8_t lane = 0; };
    std::vector<ProfSlot> prof_ring_;
    size_t                prof_n_ = 0;
    bool                  prof_overflowed_ = false;
    std::vector<double>   prof_ms_;
    std::vector<int64_t>  prof_calls_;
    /* Rows timed on the host clock rather than by a device event pair. A host row includes page
     * faults and link reads, a device row is kernel time, so the table labels each. */
    std::vector<uint8_t>  prof_host_;
    /* The stream drain a host-site op forces, timed apart from the op: it is the cost of stopping
     * the pipeline, which can exceed the op itself by 100x (PLE gather). */
    std::vector<double>   prof_join_ms_;
    /* Lane idle time before each op: previous op's end on that lane to this one's start. Stream
     * waits (staged copies, the other lane, a host op) and late host issue land here, accounting
     * for wall time the ops' own times do not cover. */
    std::vector<double>   prof_wait_ms_;

    int         step_status_ = RAD_OK;
    std::string step_fail_;
    RankBarrier* barrier_ = nullptr;   /* see set_barrier; a fault aborts it at once */

    int64_t n_issues_ = 0;
    int64_t n_stream_waits_ = 0;
    int64_t n_host_syncs_ = 0;
    int64_t n_host_drains_ = 0;
    /* tp8 loop P31 (RADIANCE_SLOW_ISSUE_MS, issue.cpp): this pass's issue_body time, issues, first-launch resolves and the
     * slowest issue's op, summed by issue_body and read by run_step */
    double   slow_in_ms_ = 0, slow_max_ms_ = 0;
    int64_t  slow_n_ = 0, slow_res_n_ = 0;
    uint64_t slow_res_ns_ = 0;
    int32_t  slow_max_op_ = -1;
    void slow_issue_note(rad_op h, int band, int dom, const IssuePlan& ip, int64_t n, double own_ms,
                         double launch_ms, uint64_t res_ns, uint64_t res_n);
    std::atomic<int64_t> ar_calls_{0}, ar_bytes_{0};
    /* tp8 loop D41 (RADIANCE_PP_HEAD_PHASES=N, a pipeline leader's rank 0; ctx.cpp): a decode HEAD part's run_step by phase,
     * summed over N heads, then one line. ph_on_: this pass is one; ph_t_: the phase marks run_pass / play_pass set. */
    bool     ph_on_ = false;
    uint64_t ph_t_[8] = {};
    uint64_t ph_ns_[8] = {}, ph_n_ = 0, ph_played_ = 0, ph_slow_ = 0, ph_pk_ = 0, ph_entry_ns_ = 0;
    /* tp8 loop D41b: phase 0 split (the stager's begin_pass / the residency sync) and the host steps a play runs before
     * its first recorded stretch by kind (0 table refresh, 1 host op, 2 route report, 3 expert prefetch, 4 KV stage):
     * summed time and count over the same N heads */
    uint64_t ph_stager_ns_ = 0, ph_sg_ns_ = 0, ph_k_ns_[5] = {}, ph_k_n_[5] = {};
    void head_phase_line();
    std::atomic<int64_t> pc_played_{0}, pc_recorded_{0}, pc_audited_{0};
    std::atomic<int64_t> pc_unkeyed_{0}, pc_refused_{0}, pc_first_{0};
    std::atomic<int64_t> pc_dispatched_{0}, pc_unordered_{0};
};

}  /* namespace rad */
