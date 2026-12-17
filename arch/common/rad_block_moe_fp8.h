/* rad_block_moe_fp8.h -- the routed feed-forward block with block-scaled FP8 experts.
 *
 *   rmsnorm -> quant_act_fp8 -> router gemm -> router_topk -> moe_scatter
 *                            -> gate_up moe_gemm_q -> silu_mul + quant -> down moe_gemm_q
 *                            -> moe_gather
 *                            -> [shared expert: gate_up -> silu_mul + quant -> down -> gate]
 *                            -> add -> [all_reduce] -> residual add
 *
 * rad_block_mlp_fp8.h with the feed-forward routed; that header covers the gate/up fusion, the
 * fused norm/residual/collective and the bf16 activations. This one covers what routing changes.
 *
 * ============================== THE SHARED EXPERT ==============================
 *
 * Qwen3.5-MoE runs a dense expert beside the routed ones on every token, gated by a one-output
 * projection: `y = routed(x) + sigmoid(shared_gate(x)) * shared(x)` (`mlp.shared_expert.*` and
 * `mlp.shared_expert_gate.weight`). `moe_gather` applies the gate to the scalar and multiplies as
 * it sums the routed slots (docs/OPS.md's `scale_rows` says why `mul` cannot). A family without
 * one passes `Src::shared` null and the arm, buffers included, is not declared.
 *
 * ============================== ROW SLICING ==============================
 *
 * The expert intermediates are `top_k` times as tall as the step: at an 8192-token chunk and
 * top_k 8 the down projection's input is 65536 rows, 256 MiB at n_embd 2048. So the block runs in
 * passes of at most `Config::rows` tokens and declares those buffers at that height. Routing is
 * per pass (`expert_offset` and `sorted_tok` describe one pass), which is exact because a token's
 * routing depends only on that token.
 *
 * The default is 2048, the prefill chunk: core/sched/geometry.cpp clamps the chunk to the
 * linear-state checkpoint interval (2048 on this family), so the shipped configuration is one
 * pass. Slicing serves deployments with a larger chunk.
 *
 * ============================== EXPERT WEIGHT RUNS ==============================
 *
 * `moe_gemm_q` takes weights as tables (RAD_OPD_WTAB): a run of consecutively declared handles,
 * `RAD_WTAB(first, n)`. Each projection's experts are two tables by parity, because all entries of
 * a table share one geometry and a rank holding an uneven slice of each expert has two (see
 * Config::ff_lo). So the arrays are declared in separate loops (gate_up codes, gate_up scales,
 * down codes, down scales, each even then odd), never grouped per expert, which would give strided
 * runs the operand cannot express. When four ranks split every expert there are four classes by
 * number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4), declared the same way class by class.
 *
 * A projection's codes run and scale run are two views of one stored weight
 * (RadWeightDecl::source). Each expert holds two logical weights, gate_up and down, and is its own
 * movement unit (`grp_expert_slot`, slots 0 and 1) with RAD_ACCESS_CONDITIONAL, so the placement
 * planner can tier experts and the heat engine can promote hot ones.
 */
#ifndef RAD_BLOCK_MOE_FP8_H
#define RAD_BLOCK_MOE_FP8_H
/* qwen-amd lever P4J: MoeFP8::join_ok / join_why / join_routed_at exist (a test built against an older tree sees 0) */
#define RAD_MOE_HAS_JOIN 1
/* qwen-amd lever GRFP: join_routed_at takes routed_first (pf_hide bit 4's group form under P4J) */
#define RAD_MOE_HAS_GRFP 1

#include "rad_fp8.h"
#include "rad_block_glm_router.h"
#include "rad_device.h"
#include "exl3/exl3_abi.h"   /* EXL3 experts (radiance-exl3): the encoding, op schemas, operand positions */

#include <cmath>     /* HUGE_VAL: the MXF epilogue's unclamped SwiGLU (qwen-amd) */
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>     /* lever EPS's file cache */
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace rad {
namespace arch {

/* Most routing slots the sort serves in one workgroup, bounding `router_topk_scatter` (libr4d's
 * `kScatterSmall`). Fixed here so every rank decides identically at declare whether the op
 * exists. */
static const int64_t kMoeSortRows = 1024;

/* The skinny bf16 GEMM's decode band, within which the fused router op reproduces that GEMM's
 * arithmetic; above it the router uses the tiled kernel and the unfused pair. */
static const int64_t kMoeRouterFusedRows = 64;

/* ---- RADIANCE_DEBUG_ROUTING: prints token 0's routing weights once per layer.
 *
 * The core's histogram (core/runtime/ctx.cpp) shows which experts were chosen and dbg_resid shows
 * each arm's magnitude; neither shows the weights, so a top-k that sums to 0.4 instead of 1 would
 * go unnoticed. Synchronises the stream. Off unless set: a layer number, or negative for all.
 * `f32`: the weights are f32 rather than bf16 (the sigmoid router). */
inline void moe_debug_weights(RadCtx* c_, int layer, int64_t top_k, rad_buf ids, rad_buf ew,
                              bool f32 = false) {
    static const char* dbg = std::getenv("RADIANCE_DEBUG_ROUTING");
    if (!dbg || !ids || !ew) return;
    static const int want = (int)std::strtol(dbg, nullptr, 10);
    if ((want >= 0 && layer != want) || !dbg_first(layer, "moe")) return;

    void* pi = rad_buf_ptr(c_, ids);
    void* pw = rad_buf_ptr(c_, ew);
    if (!pi || !pw) return;
    RadStream s = rad_stream(c_);
    std::vector<int32_t>  vi((size_t)top_k);
    std::vector<uint16_t> vw((size_t)top_k);
    std::vector<float> vf((size_t)top_k);
    rad_memcpy_async(vi.data(), pi, top_k * 4, s);
    rad_memcpy_async(f32?(void*)vf.data():(void*)vw.data(), pw, top_k * (f32?4:2), s);
    rad_stream_sync(s);

    std::string line;
    double sum = 0.0;
    for (int64_t r = 0; r < top_k; ++r) {
        const uint32_t u = (uint32_t)vw[(size_t)r] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        if (f32) f = vf[(size_t)r];
        sum += f;
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%.4f", r ? " " : "", vi[(size_t)r], f);
        line += b;
    }
    std::fprintf(stderr, "D moe layer %d token 0 top_k = %s  (sum %.4f)\n",
                 layer, line.c_str(), sum);
}

/* Most experts a layer protects on one rank (MoeFP8::prot): libr4d's sort takes at most eight in
 * its `protect` list. */
constexpr int64_t kMaxProtected = 8;

/* The most rows a step may have for MoeFP8::shexp_lane to put the shared arm on the second lane:
 * decode and verify heights. A wider step (prefill, a mixed step) keeps the one-lane issue, where
 * both arms are GEMM-bound and a recorded pass already overlaps their stages (haz_mark). */
static const int64_t kMoeShexpLaneRows = 64;

/* tp8 loop D42 (SDF, shared down first): bit 2 of MoeFP8::shexp_lane's word. At a decode-height pass (T <=
 * kMoeShexpLaneRows) whose shared arm is on lane 0, the arm's down (sh_fold / sh_down / its twin) is issued right behind
 * the arm's quantiser, AHEAD of the routed down, instead of after the routed down and the protected experts. Both are
 * unordered behind the last ordered launch before them, so the queue dispatches the second one's blocks only when the
 * first one's last blocks go: issued second, the shared down (~20 us alone) starts in the routed down's tail and the
 * ordered gather waits ~10 us past the routed down for it (loop FINDINGS DRAFTER 21:59 addendum, lq198 leader stamps);
 * issued first it runs at the routed down's start. The same ops over the same operands: the bytes do not move. */
static const int kMoeSdfBit = 4;

/* Qwen loop round 101 (lever SAF, shared arm first): bit 3 of MoeFP8::shexp_lane's word. At a pass of T <= the lane row cap
 * (MoeFP8::shexp_lane_rows) whose shared arm stays on lane 0, the WHOLE arm (its gate unless the fused router writes it,
 * gate_up, the activation / quantiser, down) is issued right behind the block's input, AHEAD of the router, the sort and
 * the routed experts, instead of after them. Why (Qwen loop round 101, q5m1s live stamps at 1 sequence, card 0): the int8
 * arm runs ~13 us of chained launches a layer behind the plain EXL3 routed kernel, its gate_up paying the barrier gap
 * (4.5-10.6 us) a plain predecessor leaves; issued first it chains behind the block input's producer. The arm's buffers are
 * rad_buf_concurrent (declare), so issuing them ahead of their declared position is safe; the same ops over the same
 * operands: the bytes do not move. */
static const int kMoeSafBit = 8;

/* fn4 F2a as a runtime switch (the core's runtime/fn4_switch.h, through the architecture's
 * rad_fn4_switch): -1 = not switchable (the declare-time choice stands), 0 / 1 = the plain or the
 * inverse path, read at every issue of a block declared with `inv_switchable`. */
inline std::atomic<int>& fn4_gather_inv_flag() {
    static std::atomic<int> f{-1};
    return f;
}

/* fn4 (10.11.2026) EXL3's shared routing map (exl3/exl3_abi.h v10) as a runtime switch: 1 = issue the layer's
 * moe_exl3_gate_up and moe_exl3_down with the pass's `map` buffer (gate_up writes it, down reads it in place of its
 * own map kernel), 0 = without (each op as at v8). The core switch "exl3_mapshare" reaches it through the
 * architecture's rad_fn4_switch (qwen4exp_x3); RADIANCE_FN4_X3MAP=1 at start sets it on. Read at every issue. */
/* fn4 E10 (10.11.2026): EXL3's decode chain as ONE op (interface v5 moe_exl3_gate_up_down) for passes of
 * EXL3_GD_MIN_ROWS..16 tokens, 1 = issue it in place of the split gate_up / down, 0 = the split ops. The core switch
 * "exl3_gd" reaches it through qwen4exp_x3's rad_fn4_switch; RADIANCE_FN4_X3GD=1 at start sets it on. Read at every
 * issue. From 3 tokens up both forms are split-K 1, so the fused op's y is the split chain's bits (perfmoe GD-CHECK). */
inline std::atomic<int>& fn4_exl3_gd_flag() {
    static std::atomic<int> f{[] {
        const char* e = std::getenv("RADIANCE_FN4_X3GD");
        return e && *e && std::strcmp(e, "0") != 0 ? 1 : 0;
    }()};
    return f;
}
/* fn4 PF probe X3P (Qwen loop round 11, 21.11.2026; qwen4exp switch sp_route bit 128): the routed EXL3 experts of a pass of at
 * least kX3ProbeRows rows (prefill pieces, a mixed step's prompt rows) issued twice -- gate_up (with the shared routing map it
 * rebuilds) and down each re-run over the same inputs, rewriting the same h and edn, so the bytes are today's -- to read the
 * experts' marginal cost on the prefill critical path (PF probe ATP's form, rad_block_attn_gated_fp8.h). 0 = today. */
inline std::atomic<int>& fn4_x3probe_flag() {
    static std::atomic<int> f{0};
    return f;
}
constexpr int64_t kX3ProbeRows = 512;
/* qfn-on-ds DECODE probe DLA (Qwen loop round 97, QUEUE Q194 = COORD 10:43's decode launch gaps; qwen4exp switch pf_hide bits 64 /
 * 128): a pass of at most kDlaProbeRows rows (decode, verify and draft heights) issues one of two tiny launches of every MoE
 * layer kDlaProbeExtra more times right after itself, each re-run over the same inputs into the same outputs, so the bytes are
 * today's (kDlaProbeExtra x 48 trunk launches a pass + the draft passes' MTP layer: the step's growth stands well above the
 * between-block band of the step p50, ~0.1-0.3 ms) -- bit 1 (pf_hide 64) the routed
 * experts' gather (moe_gather / moe_gather_inv; the plain, unchained ~3-us launch with a ~4-us gap before it on the AgentX
 * c32 pass, FINDINGS DEV note 09:48), bit 2 (pf_hide 128) the shared arm's gated quant (GateQuantFP8::step; the chained one).
 * The step's growth per added launch is the price of one such launch on the step's path = what deleting one by a fold earns
 * (the ADD form of PF probe CGB, rad_block_attn_gated_fp8.h ATP / X3P above at prefill heights). Measurement only. 0 = today. */
inline std::atomic<int>& fn4_dlaprobe_flag() {
    static std::atomic<int> f{0};
    return f;
}
constexpr int64_t kDlaProbeRows = 256;
constexpr int kDlaProbeExtra = 4;
/* qfn-on-ds lever X3GD (Qwen loop round 5, 21.11.2026; QUEUE Q24): the fused decode chain past 16 rows. At 16 -> 20 rows
 * the trunk's EXL3 cost goes from the chain's 108.4 us a layer to the M > 16 band's gate_up 117.7 + down 54.7 us (prof4,
 * LEVERS QFN-TP4-EDGE). RADIANCE_FN4_X3GD_HI=N (17..32, read at declare) declares the chain over EXL3_GD_MIN_ROWS..N
 * (an exl3r4d whose chain row reaches N: EXL3R4D_GD_M_MAX); the chain then also takes a pass of 17..N rows when every
 * sequence of the step has at most 16 rows (the step's max_q_len, set_qmax) -- exactly the rows fn4 BI-dual's bi_band
 * gives the M <= 16 band's arithmetic in today's M > 16 launch, so each row keeps its band. Unset / out of range = 16
 * (today's declare). */
inline int64_t fn4_x3gd_hi_env() {   /* read at every declare (twice a layer), so a host test can set it (Qwen loop round 45) */
    const char* e = std::getenv("RADIANCE_FN4_X3GD_HI");
    const long n = e && *e ? std::strtol(e, nullptr, 10) : 16;
    return (int64_t)(n >= 17 && n <= 32 ? n : 16);
}
/* qfn-on-ds lever DRZ-K (Qwen loop round 18, FINDINGS F49 / F51): DRZ (exl3_drz 1) moves answers only through the layers that
 * keep protected bf16 experts (BITRACE: h_ffn of L34 / L44 / L46 / L47 first, never L00-L33; `rad-info --recipe`: exactly
 * those keep bf16 experts), with the fused chain and with the split decode band alike. RADIANCE_FN4_DRZ_KEEP, read at
 * declare: "prot" = every layer with a protected expert on ANY rank, or a comma list of layer numbers ("44", "34,44,46,47")
 * -- those layers' EXL3 ops are declared with drz_keep 1 and keep their dead-row stores under exl3_drz 1 (exl3r4d: fill()
 * clears dz bit 2, the prefill band runs drz 0); every other layer takes the switch. Unset = no parameter: today's
 * declares. */
inline const char* fn4_drz_keep_env() {   /* read at every declare (once a layer), so a host test can set it */
    const char* e = std::getenv("RADIANCE_FN4_DRZ_KEEP");
    return e && *e ? e : nullptr;
}
inline bool fn4_drz_keep_listed(int l) {
    const char* e = fn4_drz_keep_env();
    if (!e || std::strcmp(e, "prot") == 0) return false;
    for (const char* s = e; *s;) {
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s) { ++s; continue; }
        if (v == l) return true;
        s = end;
    }
    return false;
}
/* qfn-on-ds lever EPS (Qwen loop round 98, QUEUE Q179's EXPERT-PARALLEL form): the served Qwen EXL3 experts are expert
 * parallel at four ranks (qwen4exp_fp8.cpp: rank r owns model experts [r E/4, (r+1) E/4) whole, declare_exl3_q), so a
 * layer's MoE-output all-reduce waits for the rank whose experts took the most routed rows. RADIANCE_FN4_EPSWAP=<file>
 * names pairs of model experts that trade places, a layer at a time: lines '<layer> <a>:<b> [<a>:<b> ...]', '#' to the
 * end of a line a comment, at most r4d_moesort::kMaxSwap (16) pairs a layer, each id once. The plugin declares expert b's
 * weights at a's local index on a's rank and the reverse (MoeFP8::gx), and hands the pairs to the scatter family as its
 * `swap` parameter (libr4d ep_swap: a slot the router gives a is sorted as b's), so every slot still reaches its own
 * expert's weights. A static table: deterministic and batch-invariant; the bytes change once (which rank's partial
 * holds which expert), so the test side re-takes the reference. Read at every declare (a host test may change it); the
 * file is parsed once a path. Unset: nothing read, today's declares. */
inline const std::vector<std::pair<int64_t, int64_t>>* fn4_epswap_layer(int l, std::string* err) {
    const char* path = std::getenv("RADIANCE_FN4_EPSWAP");
    if (!path || !*path) return nullptr;
    struct Tab { std::string bad; std::vector<std::vector<std::pair<int64_t, int64_t>>> by_layer; };
    static std::mutex mu;
    static std::deque<std::pair<std::string, Tab>> cache;   /* a deque: a pointer handed out stays valid past a later path */
    std::lock_guard<std::mutex> lk(mu);
    Tab* t = nullptr;
    for (auto& [p, v] : cache) if (p == path) t = &v;
    if (!t) {
        cache.push_back({ path, Tab{} });
        t = &cache.back().second;
        FILE* f = std::fopen(path, "r");
        if (!f) t->bad = std::string("cannot open ") + path;
        char line[8192];
        int ln = 0;
        while (f && t->bad.empty() && std::fgets(line, sizeof line, f)) {
            ++ln;
            if (char* h = std::strchr(line, '#')) *h = 0;
            char* s = line;
            char* end = nullptr;
            while (*s == ' ' || *s == '\t') ++s;
            if (!*s || *s == '\n' || *s == '\r') continue;
            const long lay = std::strtol(s, &end, 10);
            if (end == s || lay < 0 || lay > 4096) { t->bad = "line " + std::to_string(ln) + ": no layer number"; break; }
            s = end;
            if ((size_t)lay >= t->by_layer.size()) t->by_layer.resize((size_t)lay + 1);
            auto& v = t->by_layer[(size_t)lay];
            for (;;) {
                while (*s == ' ' || *s == '\t' || *s == ',') ++s;
                if (!*s || *s == '\n' || *s == '\r') break;
                const long a = std::strtol(s, &end, 10);
                if (end == s || *end != ':') { t->bad = "line " + std::to_string(ln) + ": a pair is 'a:b'"; break; }
                s = end + 1;
                const long bb = std::strtol(s, &end, 10);
                if (end == s) { t->bad = "line " + std::to_string(ln) + ": a pair is 'a:b'"; break; }
                s = end;
                v.push_back({ (int64_t)a, (int64_t)bb });
            }
        }
        if (f) std::fclose(f);
    }
    if (!t->bad.empty()) {
        if (err) *err = t->bad;
        return nullptr;
    }
    static const std::vector<std::pair<int64_t, int64_t>> none;
    return (size_t)l < t->by_layer.size() ? &t->by_layer[(size_t)l] : &none;
}
inline std::atomic<int>& fn4_exl3_map_flag() {
    static std::atomic<int> f{[] {
        const char* e = std::getenv("RADIANCE_FN4_X3MAP");
        return e && *e && std::strcmp(e, "0") != 0 ? 1 : 0;
    }()};
    return f;
}

struct MoeFP8 {
    struct Config {
        /* Routed experts this rank owns. Equal to `n_expert_all` unless experts are split across
         * ranks, which only a calibration run does (a Hessian spans an expert's whole K); otherwise
         * each rank holds a slice of every expert (see ff_lo). */
        int64_t n_expert     = 0;
        /* The model's expert count: the router's width and what top_k picks from. 0 means
         * n_expert.
         *
         * The router stays replicated under expert parallelism: every rank scores every expert from
         * the same residual stream and picks the same top_k, so ranks agree on routing without a
         * collective. Each sorts only the slots in its own range and the end-of-block all-reduce
         * sums the partials. */
        int64_t n_expert_all = 0;
        /* This rank's first expert id in the model's numbering. moe_scatter subtracts it so the
         * offsets, counts and weight table are local. */
        int64_t expert_base  = 0;
        int64_t top_k        = 0;
        int64_t n_ff_exp     = 0;   /* one expert's intermediate width, per rank */
        /* This rank's slice of each routed expert when the width does not halve into whole fp8
         * scale blocks: expert e's intermediate columns [ff_lo[e % 2], ff_hi[e % 2]) in model
         * numbering, by parity. hi 0 is the even split (or none). `n_ff_exp` is then the wider
         * slice, the width of the buffers between the two grouped GEMMs.
         *
         * This family's expert is 640 columns (five 128-blocks), so two ranks split each expert
         * three blocks and two. Alternating by parity balances the ranks on average; the imbalance
         * is a fifth of an expert per unit of even/odd difference, versus whole experts under
         * expert parallelism, which the all-reduce turns into waiting (about 1 ms a step at one
         * sequence).
         *
         * Each rank computes its gate/up rows and its K slice of down for every routed expert; the
         * routing weight scales each partial and the all-reduce sums them. Rounding differs (two
         * partial sums), so this is checked by agreement, not bytes. */
        int64_t ff_lo[2] = { 0, 0 }, ff_hi[2] = { 0, 0 };
        /* Lever XR (DeepSeek-V4.1 ds41-etp-xr, with the ETP slices above): MiB of copy ring the EXL3 gate_up declares in
         * its prefill scratch (interface v10's `xring`); 0 declares none (today's op). */
        int64_t exl3_xring = 0;
        /* Or by number mod 4 when four ranks split each expert: expert e's columns
         * [ff_lo4[e % 4], ff_hi4[e % 4]), served by `moe_gemm_q_mod4`, taking precedence over the
         * parity slices. hi 0 offers none.
         *
         * By parity at four ranks, two ranks would carry three blocks of every even/odd pair and
         * two would carry two. With four classes each rank takes two blocks of one class and one of
         * each other: five per four experts. Any expert count works; with 510 quantised experts
         * (two kept bf16) the first two classes hold one more (the first tables of a table op take
         * the remainder). `n_ff_exp` is the widest slice; "e" is the expert's place in the sort. */
        int64_t ff_lo4[4] = { 0, 0, 0, 0 }, ff_hi4[4] = { 0, 0, 0, 0 };
        int64_t n_ff_shared  = 0;   /* the shared expert's, per rank; 0 = no shared expert */
        /* The shared arm's slice on this rank when its width does not halve into whole fp8 scale
         * blocks: columns [shared_lo, shared_hi) in model numbering, `n_ff_shared` its width. hi 0
         * is the even split (or none at world 1); an empty slice declares no arm on this rank.
         *
         * The 640-column shared expert is split three blocks and two rather than run on one rank,
         * which would leave the other waiting at the all-reduce (about 20 us a layer at one
         * sequence). Each rank computes its gate/up columns and K slice of down, scales the partial
         * by the replicated per-token gate, and the all-reduce sums them:
         * `sgate * (down_0 + down_1)`. Checked by agreement, not bytes.
         *
         * The arm runs behind the routed stages on the same queue (see pass()), filling compute
         * units a routed GEMM's tail leaves idle. */
        int64_t shared_lo = 0, shared_hi = 0;
        int     norm_topk    = 1;   /* renormalise the kept routing weights to sum to one */
        /* GLM routing (GlmRouter): sigmoid scores with a correction bias, top-k, `route_scale` on
         * the kept weights, which are then f32 in `ew`. */
        int     sigmoid_router = 0;
        /* With `sigmoid_router`: the score function by name instead of the sigmoid
         * (GlmRouter::Config::score, router_scored_topk); null keeps the sigmoid. */
        const char* router_score = nullptr;
        /* With `sigmoid_router`: the projection stored as bf16 (GlmRouter::Config::bf16), for a
         * BF16 checkpoint router; 0 keeps f32. */
        int     router_bf16 = 0;
        /* With `sigmoid_router`: the selection, the scatter and an ungated shared arm's gate fill in
         * one launch (`router_sigmoid_topk_scatter`) wherever the pass fits the sort's one
         * workgroup; the separate ops otherwise. Byte-identical either way. */
        int     router_fuse = 0;
        /* Block-fp8 experts whose scale plane is f32 (format 9, dtype fp8a8f32). */
        int     expert_f32_scale = 0;
        double  route_scale = 1.0;
        /* With `sigmoid_router`: group-limited selection over `n_group` groups, `topk_group` kept
         * (router_sigmoid_group_topk; Ling-3.0). 1 is GLM's single group. The fused selection and
         * sort is single-group, so a grouped router runs the separate pair. */
        int64_t n_group = 1, topk_group = 1;
        /* Clamp of the SwiGLU product (swiglu_clamped); 0 is none. */
        double  swiglu_limit = 0.0;
        /* The shared arm's clamp where it differs from the routed one (Ling-3.0 clamps its shared
         * expert at 5 or 7 and its routed ones at 4, in different layers); negative: the routed
         * arm's. */
        double  shared_swiglu_limit = -1.0;
        /* Clip after the SiLU (`swiglu_step`) rather than before it (`swiglu_clamped`), for both
         * arms. */
        int     swiglu_step = 0;
        /* With `swiglu_limit`: the clamped product and its quantiser as one launch
         * (GateQuantFP8::fuse_clamped), for the routed and the shared arm. */
        int     swiglu_quant = 0;
        /* A shared arm without its sigmoid gate: the gate plane is filled with 1. */
        int     shared_ungated = 0;
        /* The caller may fill the ungated arm's ones plane once for the whole step, rather than
         * each layer/pass filling the same plane again: at TP1 (HYV3), and at any TP where the gather
         * folds the shared arm (no separate FP32 combine; DeepSeek-V4.1's fold f, switched by
         * `sone_live`). */
        int     shared_one_external = 0;
        /* DeepSeek-V4.1's lever K1 fold e: declare the shared arm's clamped SwiGLU and its GGUF down projection
         * also as one op (swiglu_clamped_gemm_nt_ggml, `op_swfold`) where a library serves it, issued in their
         * place while `swfold_live` > 0. 0 (every other caller): nothing more declared. */
        int     shared_swfold = 0;
        /* tp8 loop P30t (DeepSeek-V4.1, RADIANCE_DS41_TWIN bit 16): declare the shared arm's int8 TWIN where a weight sidecar
         * holds '<gate_up>.weight#pf' and '<down>.weight#pf' (plain int8, beside the GGUF weights): sh_gate_up_tw / sh_down_tw
         * over the same input / swiglu plane / output, issued in place of the GGUF pair for a pass `twin_now` answers true
         * (the architecture's: a prompt segment's rows). 0 (every other caller): nothing more declared. */
        int     shared_twin = 0;
        /* DeepSeek-V4.1's lever FUSE-R (ds41-fuse): with `sigmoid_router` and a named score, declare the router chain's
         * fused forms beside the separate ops -- router_scored_topk_scatter without a gate (the selection and the sort,
         * `op_rs_fused`) and router_gemm_f32_scored_topk_scatter (the projection too, `op_rgs_fused`) -- where a library
         * serves them, picked per pass by `rfuse_live` (1 / 2). 0 (every other caller): nothing more declared. */
        int     rfuse_decl = 0;
        /* At four ranks, exact: the gather and the block's all-reduce as one kernel
         * (moe_gather_all_reduce) for a single-pass step of at most this many tokens; 0 is the two
         * kernels. Its transport is the one-shot, so keep it to decode heights (the unfused
         * all-reduce goes two-shot from ts_min, 32768 elements). Byte-identical either way. */
        int64_t gather_ar_rows = 0;
        /* Add the already-rounded routed and shared BF16 outputs in FP32, then round to BF16.
         * At TP1 the ungated gather preserves both roundings; TP>1 reduces each arm separately
         * before combining, so its gather cannot fold the shared output. */
        int     shared_fp32_combine = 0;
        /* Experts without a gate (Nemotron-H): one projection up (`up_proj`), relu(x)^2, and down,
         * so the first GEMM is n_ff_exp wide rather than 2 * n_ff_exp and the quantiser between
         * the GEMMs squares rather than gates (GateQuantFP8's "relu2"). The routed arm only: such a
         * family's shared expert is the caller's. */
        int     ungated = 0;
        /* The router's input width when it is not the experts' (Nemotron-H's latent experts: the
         * router scores the full hidden state, the experts read a narrower projection of it, and
         * this block's Geom is the experts'). 0 means n_embd. With it the router reads
         * Wire::route. The sigmoid router only. */
        int64_t router_k = 0;
        /* The caller reduces the block's delta across ranks, because it applies more linear work
         * to it first (Nemotron-H's latent up-projection); no all-reduce is declared. */
        int     no_reduce = 0;
        /* 4-bit experts (`i4*bf16[1x128]`) rather than E4M3 (`fp8_e4m3*bf16[128x128]`); for
         * Qwen3.8-Flash-Next this decides whether the model fits two cards (see the `moe_gemm_w4a8`
         * registry row). It is the stored encoding: probe() reads it from the first expert's
         * encoding (container, checkpoint or rad-convert recipe) and declare() refuses an expert
         * whose encoding differs.
         *
         * A packed 4-bit row is K/2 bytes, so a width shard must fall on a scale group; declare()
         * checks this per rank. */
        int     expert_w4    = 0;
        /* OCP E2M1 codes with E8M0 scales per 32 of K; kept canonical for host-tier reads. */
        int     expert_mx    = 0;
        /* Set before probe (deepseek41 RADIANCE_DS41_MX_A8, MXFP4 TP8 (b) 26.11.2026): an OCP-MXFP4 expert weight whose
         * encoding is also llama.cpp's mxfp4 block type (a GGUF import's planes are exactly linear_is_mxfp4's) is served
         * at format 8 (moe_gemm_mxfp4a8, the canonical planes as stored) instead of 10 (moe_gemm_ggml's 17-byte relayout).
         * In a bf16 trunk (Geom::w_bf16) the block then quantises its own E4M3 pairs: quant_act_fp8 over the routed input
         * and the gated quantiser's E4M3 codes for down (`mx_a`, `mx_d`). 0: format_of's order, today's declares. */
        int     expert_mx_a8 = 0;
        /* MXF ENGINE (mxfi-arch 26.11.2026; deepseek41 RADIANCE_DS41_MXF=1, with expert_mx_a8 in a bf16 trunk at two classes): the
         * routed experts through libr4d's MXF2 ops instead of quant_act_fp8 + moe_gemm_q (mxfp4a8) + swiglu_clamped_quant_fp8 +
         * moe_gemm_q: moe_mxf_quant_items (the same quantiser + the 64-row work list `mxf_items`), moe_mxf_gate_up (the SwiGLU +
         * quant fused: it writes `mx_d`'s E4M3 pair, no bf16 gate_up plane) and moe_mxf_down. Their weights are relaid once at
         * load by libr4d's layout hooks (the release's byte count). Rule B against its own reference. 0: today's declares. */
        int     expert_mxf   = 0;
        /* qwen-amd 28.11.: with expert_mxf, the block's own E4M3 pair (mx_own) also in a non-bf16 trunk (Qwen's int8 trunk: the
         * routed input's bf16 plane w.h.x is always declared, rad_block_hc.h's hc_read writes it). 0: bf16 trunks only. */
        int     mx_any_trunk = 0;
        /* qwen-amd 28.11. (route a', AMD-MXFP4-SURVEY.md 9.7): with expert_mxf, libquant's w4nl / w5nl codebooks under an E8M0
         * scale a 32 (rule=pow2: format 13 = u4 into the 16-entry w4nl table, 14 = u5 into the 32-entry w5nl), served by the
         * same MXF2 ops at dtype mxf2nl4 / mxf2nl5 (the table folded into the d rows of the decode); each layer and projection
         * may take either. `expert_mxrot`: the weights carry /fwht128, so the ops rotate the routed input and the gate product
         * before their E4M3 quantisation. Set by probe. */
        int     expert_mxnl  = 0;
        int     expert_mxrot = 0;
        /* MXF ENGINE hand-over 3 (deepseek41 RADIANCE_DS41_MXF_CHAIN, routed rows, default 192): a pass of at most this many routed rows
         * that lever XO does not stage runs the layer-chain in ONE launch (libr4d moe_mxf_down's chain mode: moe_mxf_gate_up issued with
         * its chain_x leaves its arguments, moe_mxf_down launches quant + items, the fused gate_up and down together). 0: three ops. */
        int     expert_mxf_chain = 0;
        /* Rotated: a 128-wide Walsh-Hadamard along K baked into the stored expert weight and the
         * activation meeting it (the encoding's `fwht128` transform, dtype `w4a8h`; only with
         * `expert_w4`).
         *
         * Runtime cost: the rotation rides in the quantiser's registers. The down projection's
         * input comes from this block's own gated quantiser, which simply becomes the rotated one.
         * The gate_up input is the normed activation, which the shared expert also reads and which
         * must stay unrotated, so it costs a second (q, scale) pair and one `had_quant_act_fp8`
         * launch per layer.
         *
         * Alone, rotation is worse for round-to-nearest (2x for RTN int4 on the 27B; group-128
         * absmax already handles range). It is the basis GPTQ's error feedback quantises in. */
        int     expert_rot   = 0;
        /* Codebook: the rotated codes index a sixteen-entry `table` plane (libquant's
         * `table=w4nl`, non-uniform levels) instead of -8..7 (dtype `w4nla8h`). Only with
         * `expert_rot`. The codes view selects the table beside the codes so the kernel's relayout
         * can check it. */
        int     expert_nl    = 0;
        /* Scales per 64 of K: one E4M3 byte under a fixed 2^-13 (dtype `w4nl64a8h`, libr4d's
         * kW4G64Scale), the same bytes as one bf16 per 128. Only with `expert_nl`. The scale views
         * select the fixed second level, which the relayout checks against the kernel's constant.
         * The value is scale groups per 128 of K: 2 for 64, 4 for 32 (`w4nl32a8h`). */
        int     expert_g64   = 0;
        /* 5-bit codes: libquant's 32-level `table=w5nl` at w4nl64a8h's scales (dtype
         * `w5nl64a8h`), sign in the high bit. Only with `expert_g64` 2. This is the probed
         * layer's; the 64-group codebook forms may differ by layer and projection, and declare()
         * resolves each layer's (MoeFP8::fmt). */
        int     expert_w5    = 0;
        /* Plain bf16 experts (no quantising recipe). Both GEMMs are `moe_gemm` over one table of
         * whole experts with `silu_mul` between, and the shared arm follows the trunk
         * (Geom::w_bf16). Not sliced by parity: each expert is served whole on its rank, which
         * also keeps it one container run for the file tier. */
        int     expert_bf16  = 0;
        /* llama.cpp's blocks (a GGUF's experts, imported as their type's planes; rad_ggml.h):
         * whole experts like bf16, read by moe_gemm_ggml. The type is each layer's and
         * projection's own (declare reads it), since a GGUF mixes them. */
        int     expert_ggml  = 0;
        /* expert_ggml's op name for MXFP4 projections, null = moe_gemm_ggml. Lever WIL (deepseek41's DSpark
         * drafter, RADIANCE_DS41_DSPARK_WIL=1): "moe_gemm_mxil", the same values over libr4d's tile-interleaved
         * stored form (its own layout hook, so these weights are read by that op alone). */
        const char* expert_ggml_op = nullptr;
        /* The routed experts are IQR trellis planes (r4d_iqr.h; format 11): `moe_gemm_iqr` over one
         * table in expert order, the codes/trellis/mad planes and the kRowF32 scale pair. */
        int     expert_iqr   = 0;
        /* EXL3 trellis experts (the radiance-exl3 extension's canonical `exl3` encoding, imported from
         * an exllamav3 checkpoint): whole experts like bf16, read by moe_exl3_gate_up / moe_exl3_down
         * (exl3/exl3_abi.h), which take the bf16 activation and do the rotations and silu(gate) * up
         * (with swiglu_limit) themselves. K and the codebook are each layer's and projection's own. */
        int     expert_exl3  = 0;
        /* Lever P (ds41-p1pass): with expert_exl3, also declare moe_exl3_gate_up_dk / moe_exl3_down_dk (exl3/exl3_abi.h:
         * the decode band's bytes per (token, slot) at more than 16 tokens) over 17 .. this many tokens a pass, where a
         * loaded library serves them; 0 declares nothing. pass(..., dk = true) issues them. */
        int64_t exl3_dk_rows = 0;
        /* A sizing declare (RadBuildCtx::shape_probe, the arena's levels): exl3_dk_rows is what the REAL declare's layer
         * asked the pair for (its dk_asked, 0 where it asked for none) and the pair is asked for exactly there, whatever
         * this declare's rows -- a level of fewer than 17 rows (the 8-row decode rung) must declare the same ops at the
         * same positions as the real program (Builder::set_reference; an unresolved op is in the list by name too), or
         * the level is refused. It is never issued there. */
        int     exl3_dk_probe = 0;
        /* qfn-on-ds (20.11.2026): with expert_exl3, which line's EXL3 declare the layer takes. 0 = the DeepSeek line's
         * (declare_exl3: ETP slices, lever P's dk pair, interface v9 `bi` / v10 `xring`; no protected experts, an even
         * count), 1 = the Qwen Flash-Next line's (declare_exl3_q: protected bf16 experts by place in the sort, the v10
         * shared routing map buffer, the E10 fused decode chain, the v12 band). Each line's exl3r4d serves its own form;
         * the architecture that serves the Qwen model sets 1 after probe(). */
        int     exl3_v12 = 0;
        /* The layer and global expert whose gate_up probe() read the format from (and so mapped);
         * declare() maps the rest. Layer -1: none. */
        int64_t probed_layer = -1;
        int64_t probed_expert = 0;
        /* Experts from `probed_expert` on that probe() mapped: it skips experts a quantised layer
         * keeps bf16 (see `prot`) to reach the first in the layer's format. */
        int64_t probed_count = 1;
        /* The GPTQ calibration tap (rad_arch.h). On, the block declares an f32 [K, K] PERSIST
         * accumulator and a `gram_accum` for each expert projection, runs until
         * RADIANCE_CALIB_TOKENS tokens, writes them to RADIANCE_CALIB_DIR and switches off.
         *
         * A separate run, not a serving mode: the accumulators are 1.34 GB over 48 layers at this
         * model's widths and the dump synchronises the stream. rad-convert reads the files.
         *
         * It taps the quantiser's output, the operand the expert GEMM contracts; under
         * `expert_rot` that is rotated, the same basis the packer quantises in. */
        int     calib        = 0;
        int64_t rows         = 0;   /* tokens per pass; 0 means the whole step */
    };

    /* Only the four planes with one row per (token, slot) are a pass tall; everything else has one
     * row per token, is sized at max_tok and sliced by the pass offset. This is required, not an
     * optimisation: LinearFP8 and GateQuantFP8 slice input and output with the same `r0`, so a
     * pass-tall shared-expert output would be overrun on the second pass. */
    struct Wire {
        rad_buf x       = 0;   /* [max_tok, n_embd]  the residual stream */
        ActFP8  h{};           /* [max_tok, n_embd]  normed input, then the block's delta */
        /* The router's input when Config::router_k is set; `h` otherwise. */
        rad_buf route   = 0;   /* [max_tok, router_k]  bf16 */
        /* Rotated codes of the same input (only `q` and `s`; `x` is `h`'s). Declared only with
         * `expert_rot`: the routed gate_up reads them, the shared expert reads `h`'s. */
        ActFP8  hr{};          /* [max_tok, n_embd]  q + scale only */
        /* the routing, one row per token */
        rad_buf logits  = 0;   /* [max_tok, n_expert_all] bf16, the model's expert count */
        rad_buf ids     = 0;   /* [max_tok, top_k]      i32 */
        rad_buf ew      = 0;   /* [max_tok, top_k]      F32 for sigmoid_router, BF16 otherwise */
        rad_buf eoff    = 0;   /* [n_expert + 1]        i32 */
        rad_buf ecnt    = 0;   /* [n_expert]            i32 */
        /* the expert planes, one row per (token, slot), a pass tall */
        rad_buf sorted  = 0;   /* [rows * top_k]               i32, pass-relative slot indices */
        /* Each slot's row in `sorted`, -1 when dropped; with it the sort writes the gather's slot
         * table (moe_scatter_inv, moe_gather_inv). Optional. */
        rad_buf inv     = 0;   /* [rows * top_k]               i32 */
        rad_buf egu     = 0;   /* [rows * top_k, 2 * n_ff_exp] bf16 */
        ActFP8  eff{};         /* [rows * top_k, n_ff_exp] */
        rad_buf edn     = 0;   /* [rows * top_k, n_embd]       bf16, in sorted order */
        /* back in token order, and the shared expert, one row per token */
        rad_buf moe     = 0;   /* [max_tok, n_embd]           bf16; separate routed output if needed */
        rad_buf sgu     = 0;   /* [max_tok, 2 * n_ff_shared]  bf16 */
        ActFP8  sff{};         /* [max_tok, n_ff_shared] */
        rad_buf sout    = 0;   /* [max_tok, n_embd]           bf16 */
        rad_buf sgate   = 0;   /* [max_tok, 1]                bf16 */
    };

    /* Checkpoint names. `experts` is a prefix ("....mlp.experts") from which per-expert names are
     * built; `shared` likewise for the dense expert, null when the family has none (then
     * `shared_gate` must be null too).
     *
     * The config travels here, not as a declare() argument, so declare() has the same signature
     * as MlpFP8's and MtpBlockFP8 can be a template over both. */
    struct Src {
        Config      cfg{};
        const char* norm        = nullptr;
        const char* router      = nullptr;   /* mlp.gate.weight, [n_expert, n_embd] bf16 */
        const char* router_bias = nullptr;   /* GLM noaux_tc correction bias */
        const char* experts     = nullptr;   /* prefix; ".<e>.{gate,up,down}_proj.weight" */
        /* The per-expert tensors' names under `experts` (".<e>.<name>.weight"): Hugging Face's
         * spelling unless a family ships its own (DeepSeek's release: w1, w3, w2). */
        const char* expert_gate = "gate_proj";
        const char* expert_up   = "up_proj";
        const char* expert_down = "down_proj";
        const char* shared      = nullptr;   /* prefix; ".{gate,up,down}_proj.weight" */
        /* Stacked checkpoints (recent releases) store all experts in two tensors:
         * `mlp.experts.gate_up_proj` [n_expert, 2*n_ff, n_embd] and `mlp.experts.down_proj`
         * [n_expert, n_embd, n_ff]. Set these instead of `experts`; each expert maps to a dim-0
         * slice (rad_arch.h: map_slice; core/format/checkpoint.cpp takes it as a view, with a
         * block-fp8 checkpoint's stacked `_scale_inv` at the same index). The stacked gate_up is
         * already fused gate rows first, as this block wants. */
        const char* experts_gate_up = nullptr;
        const char* experts_down    = nullptr;
        /* Some GGUF writers retain gate and up as separate stacked tensors. These three fields
         * describe that layout; each expert's gate/up slices are fused at conversion. */
        const char* experts_gate = nullptr;
        const char* experts_up   = nullptr;
        const char* shared_mlp_gate = nullptr;
        const char* shared_mlp_up   = nullptr;
        const char* shared_mlp_down = nullptr;
        const char* shared_gate = nullptr;   /* mlp.shared_expert_gate.weight, [1, n_embd] */
    };

    Geom   g{};
    Config c{};
    Wire   w{};
    int    layer = 0;

    rad_weight w_norm = 0, w_router = 0, w_sgate = 0;
    GlmRouter glm_router{};
    /* The input was normed and quantised by the caller; this block declares no norm. */
    bool       ext_in = false;
    /* The weight runs. Only the first handle and the count reach an issue (RAD_WTAB); the rest are
     * kept so a declaration failure can name its expert. */
    std::vector<rad_weight> w_gu, w_gus, w_dn, w_dns;

    NormQuantFP8 nq_h{};
    GateQuantFP8 gq_exp{}, gq_sh{};
    /* Phase 3a: the IQR experts read int8 activations rotated by had_quant_act_i8g. `iqr_a` is
     * the gate_up input pair, `iqr_d` the gate product's rotated pair; both transient. */
    ActFP8 iqr_a{}, iqr_d{};
    /* Config::expert_mx_a8 in a bf16 trunk (mx_own): the E4M3 pair of the routed input (quant_act_fp8, `op_mxq`) and of the
     * gate product (the gated quantiser's codes, `x` = the wire's eff.x), transient; the format-8 GEMMs read these. */
    ActFP8 mx_a{}, mx_d{};
    rad_op op_mxq = 0;
    /* MXF ENGINE (Config::expert_mxf; qwen-amd 28.11. port of mxfi-arch ec888951): the work list the three MXF ops share
     * ([2 + 2 cap] i32), transient; `mxf` = this layer declared them. */
    rad_buf mxf_items = 0;
    bool    mxf = false;
    bool   mx_own = false;
    GateQuantFP8 gq_iqr{};
    rad_op op_aq = 0;
    LinearFP8    sh_gate_up{}, sh_down{};
    /* Config::shared_twin: the arm's int8 twins (sh_tw: both declared), the twin down's own int8 pair over the swiglu's bf16
     * plane (sff_tw), and the architecture's per-pass answer (null: never) */
    LinearFP8    sh_gate_up_tw{}, sh_down_tw{};
    ActFP8       sff_tw{};
    bool         sh_tw = false;
    bool       (*twin_now)() = nullptr;
    rad_op op_router = 0, op_topk = 0, op_scatter = 0;
    /* `op_scatter` is moe_scatter_inv and `op_gather` moe_gather_inv: the sort writes `w.inv` and
     * the gather reads it (Wire::inv). */
    bool   scatter_inv = false, gather_inv = false;
    /* `router_topk_scatter`, if it resolves: topk and scatter in one launch. The pair is declared
     * either way, since the fused form is bounded by the sort's single workgroup and a prefill
     * chunk exceeds it. */
    rad_op  op_topk_scatter = 0;
    int64_t topk_scatter_rows = 0;
    /* `router_gemm_topk_scatter`, if it resolves: the router GEMM fused in front, up to
     * `router_fused_rows` tokens, plus the shared expert's gate (`op_sgate`) when
     * `router_fused_gate`. Otherwise, or for larger passes, the separate ops run. */
    rad_op  op_router_fused = 0;
    bool    router_fused_inv = false;   /* fn4 F2a: op_router_fused is router_gemm_topk_scatter_inv */
    /* fn4 F2a switchable (set before declare, with `w.inv`): both paths declared -- the plain ops
     * above serve, and these inverse twins when fn4_gather_inv_flag() is 1 -- so the buffer plan is
     * the same whichever runs. `inv_ok`: every twin the block needs resolved. */
    bool    inv_switchable = false, inv_ok = false;
    rad_op  op_scatter_inv2 = 0, op_gather_inv2 = 0, op_router_fused_inv2 = 0;
    int64_t router_fused_rows = 0;
    /* fn4 BI wide bit 4 at start: router_fused_rows up to kBiWideRows (libr4d's sort capacity kScatterCap 2048 slots);
     * router_fused_std the band today's declaration has (the pair's sort bound and the skinny GEMM's 64). The step takes
     * the wide band while the switch's bit 4 is on (the fused op is the separate ops' bytes at any height). */
    int64_t router_fused_std = 0;
    int64_t router_fused_now() const { return router_fused_rows > router_fused_std && !fn4_biwide(4) ? router_fused_std : router_fused_rows; }
    bool    router_fused_gate = false;
    /* `router_sigmoid_topk_scatter` (Config::router_fuse), up to `sigmoid_scatter_rows` tokens,
     * writing the shared gate's fill too when `sigmoid_scatter_gate`. */
    rad_op  op_sigmoid_scatter = 0;
    int64_t sigmoid_scatter_rows = 0;
    bool    sigmoid_scatter_gate = false;
    /* The rotated re-quantisation of the block input, declared only when `expert_rot` is set and
     * the caller does not already write `w.hr`. */
    rad_op op_hq = 0;
    /* The caller's read writes the rotated pair (HyperConn::Config::rotate), so this block declares
     * no quantiser for it. Set before declare. */
    bool   hr_in = false;
    rad_op op_gu = 0, op_dn = 0, op_gather = 0;
    /* Digest 17.12. items 5 + 7: the gate_up GEMM with the gated quantiser's pass in its epilogue
     * for the plain IQR code forms (moe_gemm_iqr_gq), issued in place of op_gu and gq_iqr.step
     * over a run of at least 64 sorted rows; 0 = the pair, as before. */
    rad_op op_gu_gq = 0;
    /* Config::exl3_dk_rows (lever P): the decode-band-bytes ops over 17 .. dk_rows tokens, 0 where not declared or not
     * served. dk_takes: a pass of `rows` tokens may be issued with them (pass's `dk`). */
    rad_op op_gu_dk = 0, op_dn_dk = 0;
    int64_t dk_rows = 0;
    int64_t dk_asked = 0;   /* the rows the pair was declared over (resolved or not): what a sizing declare repeats */
    bool dk_takes(int64_t rows) const { return op_gu_dk && op_dn_dk && rows > 16 && rows <= dk_rows; }
    /* Config::gather_ar_rows: moe_gather_all_reduce over at most `gar_rows` tokens, or 0. */
    rad_op op_gar = 0;
    int64_t gar_rows = 0;
    /* Optional, set by the architecture: a live bound on the fused gather's rows (an in-process
     * switch, read at every pass), capped by `gar_rows`; negative = `gar_rows`. The issue then takes
     * the fused op at T <= min(gar_rows, live) and the gather + all-reduce above, both declared,
     * byte-identical either way. Null: `gar_rows` alone, as before. */
    const std::atomic<int>* gar_live = nullptr;
    /* Optional, set by the architecture: the shared arm on the second lane (rad_lane 1) beside the
     * routed arm at a decode or verify step of one pass (T <= kMoeShexpLaneRows), joined back before
     * the gather; read at every pass, > 0 = on. The two arms share nothing but their read of the
     * normed input until the gather (the arm's buffers are rad_buf_concurrent, see declare), and the
     * gather combines them exactly as before, so the bytes are the same. Taken only where declare
     * found the arm lane-safe (`shexp_lane_ok`: every op of the arm reads the bf16 input or its own
     * concurrent buffers, none a quantiser of the block's input). Null: one lane, as before.
     * The word's low two bits are that lane form (0 / 1 / 2, below in pass()); bit 2 (+ 4, tp8 loop D42 SDF) issues
     * the shared arm's down AHEAD of the routed down at a pass of T <= kMoeShexpLaneRows whose arm stays on lane 0
     * (kMoeSdfBit): the same ops over the same operands, only their queue order (the hazard marks order them). */
    const std::atomic<int>* shexp_lane = nullptr;
    bool shexp_lane_ok = false;
    /* Qwen loop round 101 (lever SXL), set by the architecture BEFORE declare: the lane-safety rule (shexp_lane_ok) also
     * takes an arm whose linears read the block input's code pair as its producer wrote it before the fork (an int8 gate_up
     * with no quantiser of its own -- Qwen's X3CODES hc read writes the codes -- or a plain block-fp8 one) and a down whose
     * own quantiser, if any, writes the arm's concurrent activation pair; nothing else of the arm touches a buffer the
     * routed arm's lane could share. False (the DS line, every other caller): the rule as before, GGUF / bf16 arms only. */
    bool shexp_lane_codes = false;
    /* Qwen loop round 101 (levers SXL / SAF): the most rows a pass may have for lane form 1 (the arm on lane 1) and for SAF
     * (kMoeSafBit, the arm first on lane 0); 0 = kMoeShexpLaneRows (64, as before). Qwen's decode passes reach 128-160
     * rows at 32 sequences, so its plugin sets 256 (RADIANCE_FN4_SXL_ROWS overrides at start). */
    int64_t shexp_lane_rows = 0;
    /* Qwen loop round 64 (lever SDF on the Qwen line): the most rows a pass may have for SDF (kMoeSdfBit) to move the shared
     * down ahead of the routed down; 0 = kMoeShexpLaneRows (64, the DS line's band, as before). Qwen's decode passes reach 128
     * rows at 32 sequences (160 at depth 4), so its plugin sets 256. Issue order only: the same ops over the same operands. */
    int64_t sdf_rows = 0;
    /* Optional, set by the architecture with Config::shared_one_external: read at every pass, > 0 =
     * the caller filled the step's ones plane (the layer issues no fill), 0 = the layer fills its
     * pass's rows itself (op_sgate, declared either way). The gather reads the same ones. Null with
     * shared_one_external: always the caller's, as before. */
    const std::atomic<int>* sone_live = nullptr;
    /* Config::shared_swfold: the fused swiglu_clamped + down (declared only where asked and served; 0 otherwise) and
     * the architecture's in-process switch for it (read at every pass, > 0 = the fused op at the down's point and no
     * separate activation; null or 0 = the two ops). The fused op writes the activation plane too, with its bytes. */
    rad_op op_swfold = 0;
    const std::atomic<int>* swfold_live = nullptr;
    /* Config::rfuse_decl (lever FUSE-R): the fused router forms (0 where not declared or not served), their row bounds,
     * and the architecture's in-process switch (read at every pass: 1 = the selection and the sort as op_rs_fused, 2 =
     * the projection, the selection and the sort as op_rgs_fused where the pass fits it, else op_rs_fused; null or 0 =
     * the separate ops). Every form writes the separate ops' bytes. `rf_count` (optional, rank 0 counts): [0] passes
     * issued as op_rs_fused, [1] as op_rgs_fused. */
    rad_op  op_rs_fused = 0, op_rgs_fused = 0;
    int64_t rs_fused_rows = 0, rgs_fused_rows = 0;
    const std::atomic<int>* rfuse_live = nullptr;
    std::atomic<long long>* rf_count = nullptr;
    /* A second correction bias for some rows (DeepSeek-V4.1's `bias_vl`, model.py Gate: the rows of an image span pick
     * their experts with it; the weights still come from the raw scores). The architecture declares `select` (the
     * sigmoid router's selection with `bias` as its correction) and three byte copies (gather_rows / scatter_rows u8)
     * and sets `rows` / `n` for each step that has such rows (`n` 0 otherwise). A pass with them runs the separate
     * router ops: the projection and the selection as always, then the selection again over the step's rows with the
     * second bias into `ids` / `ew`, those rows' picks copied over the router's (`tid` / `tew` the gathered rows), and
     * only then the sort. Every row's logits are its own and each selection is per row, so the rows a pass covers get
     * exactly the picks the model makes; rows another pass covers are written again with the same values (passed) or
     * overwritten by their own pass (to come). Steps without such rows issue nothing new. */
    struct Vl {
        rad_weight bias = 0;
        rad_op select = 0, gather = 0, scatter = 0;
        rad_buf ids = 0, ew = 0, tid = 0, tew = 0;
    } vl{};
    mutable const int32_t* vl_rows = nullptr;
    mutable int64_t vl_n = 0;
    void vl_fix(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const;
    /* Protected experts: local experts a quantised layer keeps bf16, the few whose output dwarfs
     * the rest (docs/MOE-W4.md). The scatter sorts them last (`protect`, `prot_list`), the
     * quantised GEMMs serve the other `n_reg`, and a bf16 grouped GEMM pair serves these over the
     * trailing offsets: gate_up into `b_pgu`, the gate into `pff`, down into the `edn` rows the
     * quantised down left zero. */
    std::vector<int64_t>    prot;
    const char*             prot_list = nullptr;
    /* Lever EPS (fn4_epswap_layer): this layer's pairs of model experts that trade places, and the scatter family's
     * `swap` parameter ("a:b,..."); empty / null = today. gx(e): the model expert this rank declares at local index e. */
    std::vector<std::pair<int64_t, int64_t>> eps;
    const char*             eps_list = nullptr;
    int64_t gx(int64_t e) const {
        const int64_t id = c.expert_base + e;
        for (const auto& pr : eps) {
            if (id == pr.first) return pr.second;
            if (id == pr.second) return pr.first;
        }
        return id;
    }
    /* Next-layer expert prefetch (rad_expert_prefetch). `xp_next` is the next routed layer, which
     * this one predicts for from its router input; the architecture links them after declare.
     * `xp` describes this layer to its predecessor: its router and, per model expert, the four
     * handles its table entries hold and its place in the routing counts. Quantised experts only;
     * a layer without a description gets no prediction. */
    const MoeFP8*           xp_next = nullptr;
    RadPrefetchNext         xp{};
    std::vector<rad_weight> xp_parts;
    std::vector<int32_t>    xp_count_at;
    int64_t                 n_reg = 0;
    /* How many weight-table classes the quantised GEMMs take: 2 by parity (`moe_gemm_q`), or 4 by
     * number mod 4 (`moe_gemm_q_mod4`, Config::ff_lo4). */
    int                     ncls = 2;
    /* This layer's gate_up and down formats (format_of's numbers), resolved by declare(): the
     * probed layer's, except that among the codebook forms at E4M3 scales (w4nl64a8h, w4nl32a8h,
     * w5nl64a8h) each projection of each layer takes its own experts'. */
    int                     fmt[2] = { 0, 0 };
    std::vector<rad_weight> w_pgu, w_pdn;
    rad_buf                 b_pgu = 0;
    ActFP8                  pff{};
    GateQuantFP8            gq_prot{};
    rad_op                  op_pgu = 0, op_pdn = 0;
    /* The gather folds in the shared arm when there is one, reading `sout` and `sgate` and writing
     * the block's delta straight into `h.x`; `w.moe` is then unused. */
    bool   gfold = false;
    /* The following write performs the gather up to this many tokens, per wire (HyperConn's
     * gather_rows / gather_rows6, set by the architecture after that write is declared; 0 where
     * not). Where gather_taken() agrees, the block leaves its routed rows unsummed. */
    int64_t gather_out_rows = 0;
    int64_t gather_out_rows6 = 0;
    /* The calibration tap's accumulators and ops; zero unless `Config::calib`. `calib_rows` and
     * `calib_done` are mutable because `pass` is const. The count is per block, so every block
     * reaches its target on the same pass. */
    rad_buf b_gram_gu = 0, b_gram_dn = 0;
    rad_op  op_gram_gu = 0, op_gram_dn = 0;
    /* The domain the tap sums in, recorded in its files (calib_write): the rotation width when the
     * GEMMs read rotated codes, else 0. */
    uint32_t gram_domain = 0;
    /* Files are named after the weight they will pack, minus the expert index. That is the whole
     * protocol with the GPTQ quantiser: the recipe gives the directory (`calib=`), rad-convert the
     * weight's logical name, and libquant strips `.<e>.weight` to find the file. */
    const char* gram_gu_stem = nullptr;
    const char* gram_dn_stem = nullptr;
    mutable long long calib_rows = 0;
    mutable bool      calib_done = false;
    /* Per-expert down-projection Hessians (rad_arch.h: CalibExperts), beside the pooled one: a
     * layer-sized scratch of `ne` [n_ff_exp, n_ff_exp] squares, a `gram_accum` into each over that
     * expert's rows, summed on the host. */
    rad_buf b_gram_dne = 0;
    rad_op  op_gram_dne = 0;
    mutable CalibExperts calib_dne;
    mutable bool         calib_dne_failed = false;
    void calib_experts_pass(RadCtx* c_, int64_t slots) const;
    rad_op op_sgate = 0;
    rad_op op_combine = 0; /* BF16 inputs, FP32 addition, one BF16 rounding */
    rad_op op_moe_ar = 0, op_shared_ar = 0;
    rad_op op_ar = 0, op_add = 0;
    bool   ar_out = false;
    /* Which wires the consumer of this block's all-reduce takes. Set before declare; see
     * AttnGatedFP8::ar_out_take. */
    int    ar_out_take = kArOutNorm;

    /* Reads the stored expert format from layer `l`'s first expert's gate_up encoding into `cfg`
     * (expert_w4, expert_rot, ...). That name map is declared here and skipped by declare(). Called
     * before any layer is declared, because the architecture sizes the rotated activation and
     * tells the preceding connection to write it. An unknown encoding (no model behind the
     * builder) means block fp8. */
    static int probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg);
    /* The format `e` names: 0 block fp8, 1 four-bit, 2 four-bit rotated, 3 plain bf16, 4 the
     * rotated w4nl codebook, 5 and 6 that codebook at E4M3 scales per 64 and 32 of K, 7 its
     * five-bit form per 64, 8 OCP MXFP4, 9 block fp8 at f32 scales, 10 llama.cpp's blocks of any
     * GGUF type moe_gemm_ggml reads; RAD_E_DTYPE otherwise. */
    static int format_of(const RadEncoding& e);
    /* format_of, with OCP MXFP4 named 8 ahead of the GGUF block types when `mx_a8` (Config::expert_mx_a8). */
    static int format_of(const RadEncoding& e, bool mx_a8) {
        if (mx_a8) {
            const int f = mxnl_format(e);
            if (f) return f;
        }
        return mx_a8 && linear_is_mxfp4(e) ? 8 : format_of(e);
    }
    /* qwen-amd route a': 13 = u4 codes into a 16-entry f32 table under E8M0 [1x32], 14 = u5 into 32 entries; optionally
     * /fwht128. 0 otherwise. The values of the table are compared with libr4d's by its layout hook. */
    static int mxnl_format(const RadEncoding& e) {
        if (!rad_enc_is(&e, "affine") || e.n_planes != 3) return 0;
        const RadEncPlane* sc = rad_enc_plane(&e, "scale");
        const RadEncPlane* t  = rad_enc_plane(&e, "table");
        if (!sc || sc->dtype != RAD_E8M0 || sc->block[0] != 1 || sc->block[1] != RAD_MX_GROUP || !t ||
            t->kind != RAD_PLANE_TABLE || t->dtype != RAD_F32 || t->extent[0] != 1 ||
            (e.transform[0] && std::strcmp(e.transform, "fwht128") != 0))
            return 0;
        if (e.plane[0].dtype == RAD_U4 && t->extent[1] == 16) return 13;
        if (e.plane[0].dtype == RAD_U5 && t->extent[1] == 32) return 14;
        return 0;
    }
    /* format_of's numbers as the grouped GEMMs' dtype strings; 10, llama.cpp's blocks, names the
     * family (moe_gemm_ggml takes the type itself). */
    static constexpr const char* kServed[15] = { "fp8a8", "w4a8", "w4a8h", "bf16", "w4nla8h",
                                                "w4nl64a8h", "w4nl32a8h", "w5nl64a8h", "mxfp4a8", "fp8a8f32",
                                                "ggml", "i8a8", "exl3", "mxf2nl4", "mxf2nl5" };
    /* Per projection (gate_up, down) under expert_exl3: the op's dtype ("exl3k2" ...), codebook ("mul1"),
     * K and the codes plane's columns per element (1, or 2 for a half-bit pair plane), and the runs: one
     * run a plane, each the even experts then the odd ones, declared in that order so a (plane, parity)
     * table is RAD_WTAB(first, ne / 2). */
    const char* x3_dtype[2] = { nullptr, nullptr };
    const char* x3_cb[2]    = { nullptr, nullptr };
    int         x3_bits[2]  = { 0, 0 };
    int64_t     x3_cpe[2]   = { 1, 1 };
    uint32_t    x3_cdt[2]   = { 0, 0 };
    std::vector<rad_weight> x3_gu[4], x3_dn[3];
    rad_buf     b_x3h = 0;      /* gate_up's f16 h (rotated for down, h_rot 1), [rows * top_k, n_ff_exp] */
    rad_buf     b_x3map = 0;    /* fn4 v10: the pass's shared routing map, i32 [exl3_map_words(rows * top_k, n_reg)] */
    rad_op      op_x3gd = 0;    /* fn4 E10: moe_exl3_gate_up_down over the decode band, or 0 */
    int64_t     x3gd_hi = 0;    /* ...its declared top (min(16, rows); lever X3GD: min(RADIANCE_FN4_X3GD_HI, rows)) */
    int64_t     x3gd_hi16 = 0;  /* lever X3GD: the top a pass with a sequence of more than 16 rows keeps (min(16, rows)) */
    /* lever X3GD: the step's longest sequence in rows (the architecture's set_qmax before each trunk step); a block it is
     * never set for (the MTP head) keeps the chain to 16 rows */
    mutable int32_t step_qmax = INT32_MAX;
    void set_qmax(int32_t q) const { step_qmax = q; }
    /* The DeepSeek line's EXL3 declare (Config::exl3_v12 0: ETP slices, lever P's dk pair, interface v9 `bi` / v10 `xring`)
     * and the Qwen line's (exl3_v12 1: protected bf16 experts by place in the sort, the shared routing map, the fused decode
     * chain). Kept as two functions so each line declares exactly what it declared before the merge (qfn-on-ds). */
    int declare_exl3(RadBuilder* b, Names& nm, int l);
    int declare_exl3_q(RadBuilder* b, Names& nm, int l, const std::vector<int64_t>& reg);
    void issue_exl3(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in, RadOperand out,
                    int64_t r0 = -1) const;
    /* fn4 BI-dual (exl3 interface v12, 11.11.2026): the step's token bands for the EXL3 down's `band` operand, i32
     * [>= T], or 0. While set (set_band), every EXL3 down this block issues passes its rows [r0, r0 + rows) of it: a
     * row marked non-zero gets the M <= 16 band's down arithmetic (EPIC's paired tile sums) in an M > 16 launch, so a
     * mixed step's decode rows get their decode-band bytes and its prefill rows their prefill-band bytes in one pass.
     * 0 (the default): the operand is not passed (a v10 plugin's schema serves it). The architecture owns the buffer
     * (PERSIST, written each step by libr4d's bi_band) and the switch (exl3_dual). */
    mutable rad_buf x3band = 0;
    void set_band(rad_buf b) const { x3band = b; }
    /* Per projection (gate_up, down), the GGUF type and its block along K of this layer's experts
     * under expert_ggml. */
    const char* ggml_ty[2] = { nullptr, nullptr };
    int64_t     ggml_blk[2] = { 0, 0 };
    /* bf16, GGUF-block and EXL3 experts all read the bf16 activation, whole on their rank. */
    bool act_bf16() const { return c.expert_bf16 || c.expert_ggml || c.expert_exl3; }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                 const Wire& wire, const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    void step(RadCtx* c, const RadBatch* batch) const;
    /* Opt-in: work the caller issues inside the block, behind the first pass's routed gate_up and
     * the shared arm's gate_up, so a recorded pass can overlap it with those GEMMs
     * (Ctx::haz_mark). It must touch nothing the block reads or writes. Without it (every other
     * caller) the block issues exactly as before. */
    struct Beside {
        void (*fn)(RadCtx*, void*) = nullptr;
        void* arg = nullptr;
        /* Opt-in too (deepseek41, tp8 loop D24): work the caller issues right before the gather and the all-reduce of the
         * pass that reduces the step's last rows itself (own_ar, r0 + rows == T, issues_ar) -- a weight read on the second
         * lane beside the collective. It must touch nothing the block reads or writes. */
        void (*before_ar)(RadCtx*, void*) = nullptr;
        void* ar_arg = nullptr;
    };
    void step(RadCtx* c, const RadBatch* batch, const Beside& beside) const;
    /* The block over the first `T` rows of its buffers, for passes that need fewer rows than the
     * batch (the MTP head's history pass reads its output only at drafting rows). */
    void step_rows(RadCtx* c, int64_t T, const Beside* beside = nullptr) const;
    /* One pass of at most `c.rows` tokens. `own_ar` false: the caller issues the pass's
     * all-reduce itself (issue_ar), as GdnFP8::step describes. `dk` (lever P; only where dk_takes(rows)): the routed
     * EXL3 experts through moe_exl3_gate_up_dk / moe_exl3_down_dk, the decode band's bytes per row. `routed` (fn4
     * SP-route, the Qwen line): the caller already issued the router GEMM (route_rows) and gathered the logits. */
    void pass(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool own_ar = true,
              const Beside* beside = nullptr, bool dk = false, bool projected = false,
              bool piece = false, bool routed = false) const;
    /* The Qwen line's call form pass(c, T, r0, rows, own_ar, routed) (fn4 SP-route). */
    void pass(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool own_ar, bool routed) const {
        pass(c, T, r0, rows, own_ar, nullptr, false, false, false, routed);
    }
    /* `projected` true (deepseek41's RADIANCE_DS41_PIPE2): the caller already issued the sigmoid
     * router's projection of these rows into the logits (route_part + route_gather), so the pass
     * starts at the selection -- the same ops on the same operands as pass() issues them. `piece`
     * true: the pass is one of a prefill pass's row pieces, which counts as the whole pass for the
     * shared arm's lane (shexp_lane 2, lever F4P). */
    bool route_splits(int64_t rows) const {
        return c.sigmoid_router && glm_router.split.takes(rows);
    }
    void route_part(RadCtx* c_, int64_t r0, int64_t rows) const {
        glm_router.project_part(c_, r0, rows);
    }
    void route_gather(RadCtx* c_, int64_t r0, int64_t rows) const {
        glm_router.project_gather(c_, rows, r0);
    }
    /* fn4 SP-route (16.11.2026, qwen/prefill; switch sp_route): the router GEMM alone over rows [r0, r0 + rows) of a pass of
     * `pass_rows` rows -- an SP-hc piece's quarter on its rank, before the piece's all-gather -- where pass() at that height
     * issues the separate router (no fused router, no sigmoid form, an external norm, no expert prefetch); the caller then
     * gathers the logits rows to every rank (raw) and calls pass(..., routed = true), which skips the GEMM and runs the
     * top-k and everything after it over the whole piece. A row's logits do not depend on the launch's other rows
     * (gemm_bf16_nt_tiled: the same WMMA chain and split count at every M, BYTE-IDENTICAL to the skinny row), so the
     * gathered rows are the bytes today's whole-piece GEMM writes. False when the form does not apply. */
    bool route_rows(RadCtx* c, int64_t pass_rows, int64_t r0, int64_t rows) const;
    rad_buf logits_buf() const { return w.logits; }
    /* fn4 P2x (10.11.2026; ported from fn4-c16 3b88be82 with the EXL3 and protected-expert forms): the routed experts
     * of a pipelined step's pieces [0, R) and [R, T) in ONE pass (every touched expert read and decoded once for both),
     * the rest a piece at a time as pass() issues it. pair_routed: per piece the router and the top-k (pass()'s forms
     * at a piece's rows), then over [0, T) the scatter, the expert GEMMs (EXL3: gate_up -> b_x3h -> down; the protected
     * bf16 experts after them) and the quantiser between them; with `shared_in` each piece's shared arm interleaved
     * there as pass() interleaves it. pair_finish: a piece's shared arm (`shared_here`) and its gather, which reads the
     * joint pass's slots through the inverse table. A sorted row's GEMM output does not depend on the pass's other
     * rows (162, 10.11.: 4096 vs 2048 rows byte-identical, libr4d and exl3r4d incl. EP4). The caller issues the
     * all-reduces. */
    bool pair_ok(int64_t T, int64_t R) const;
    /* qfn-on-ds P2S: the first of pair_ok's conditions that refuses (for the engine's note), or nullptr */
    const char* pair_why(int64_t T, int64_t R) const;
    void pair_routed(RadCtx* c, int64_t T, int64_t R, bool shared_in) const { pair_routed_at(c, T, 0, T, R, shared_in); }
    /* qfn-on-ds lever P2S (Qwen loop round 17, QUEUE Q38): the pair at rows [P0, P0 + N) of a T-row step (pieces [P0, P0 + R)
     * and [P0 + R, P0 + N)), so a four-piece step runs two pairs. The step-tall buffers (h.x, logits, ids, ew, the shared
     * arm's) are sliced at the pair's rows; the pass scratch (sorted, eoff, inv, x3h, edn) starts at 0 as in pass(); down's
     * band operand at P0 (pass()'s r0). P0 0, N T = the K = 2 form above, word for word. */
    void pair_routed_at(RadCtx* c, int64_t T, int64_t P0, int64_t N, int64_t R, bool shared_in, bool first_routed = false) const;
    /* qfn-on-ds lever PFH bit 4 (RFP, Qwen loop round 69): the pair's FIRST piece [P0, P0 + R)'s router GEMM + top-k (pair_routed_at's
     * q = 0 issues, word for word) and, with `shared`, its shared arm (pair_finish's, word for word), issued ahead -- right after the
     * piece's codes, beside the second piece's gather; the caller then passes first_routed to pair_routed_at and shared_here false to
     * the first piece's pair_finish. The same ops over the same operands; only their place in lane 0's order moves. */
    void pair_route_first(RadCtx* c, int64_t T, int64_t P0, int64_t R, bool shared) const;
    /* P0 / N: the pair's first row and its rows (0 / 0 = the K = 2 form: the pair at [0, T)) -- the inverse table and edn are
     * pass scratch from the pair's first row */
    void pair_finish(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool shared_here, int64_t P0 = 0, int64_t N = 0) const;
    /* qwen-amd lever P4J (30.11.2026): P2S's joint routed pass widened from a pair to a GROUP of up to kMoeJoinMax consecutive
     * pieces of a pipelined step (the whole 8,192-row step's four 2,048-row pieces in ONE routed pass, where the MoE is
     * declared that tall: RADIANCE_FN4_P4X=1), for the MXF engine's blocks only (route a'0 / a'1). join_ok(N, small): the
     * group's N rows fit the MoE's rows and its smallest piece (`small`, the partial last one under lever PSP) is wider
     * than every fused router / top-k form, so pass() would take the separate ops at each piece -- pair_ok's conditions with
     * the group in place of the pair, plus the MXF engine; join_why names the first that refuses (nullptr = allowed).
     * join_routed_at: per piece the router and the top-k (pass()'s forms at a piece's rows, as pair_routed_at), then over
     * [P0, P0 + N) the scatter, the MXF chain (moe_mxf_quant_items, the fused gate_up with the parity tables (n_reg + 1) /
     * 2 + n_reg / 2 -- an odd count at EP4 as pass() since the EP4 fix -- and the down, no chain operand) and the protected
     * experts; the shared arm and the gather stay a piece at a time (pair_finish with the group's P0 / N). A routed row's
     * bytes do not depend on the call's other rows (P2M's tests; for four pieces scripts/mxp4_card.cpp on the card). */
    static constexpr int kMoeJoinMax = 4;
    bool join_ok(int64_t N, int64_t small) const;
    const char* join_why(int64_t N, int64_t small) const;
    /* qwen-amd lever GRFP (01.12.2026; pf_hide bit 4 under P4J): routed_first > 0 = the group's first routed_first pieces' router
     * GEMM + top-k already went out (pair_route_first, word for word); the call issues the other pieces' only */
    void join_routed_at(RadCtx* c, int64_t T, int64_t P0, int np, const int64_t* prn, int routed_first = 0) const;
    /* The heat engine's handoff, after a step's last pass (step() says what it reports). */
    void route_report(RadCtx* c) const;
    bool issues_ar(int64_t T, int64_t rows) const {
        return op_ar && !ar_taken(g, ar_out_take != kArOutNorm ? T : rows, ar_out, ar_out_take);
    }
    /* `beside` false: the collective runs on its own (a pass that owns it), so it takes the
     * size-chosen block count and not the overlap cap, which only pays beside other work. */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows, bool beside = true) const {
        RAD_ISSUE_N(c, beside && op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;
    void shared_up(RadCtx* c, int64_t T, int64_t r0, int64_t rows, bool gate_done = false) const;
};

/* ---- the IQR expert encodings (format 11; r4d_iqr.h) ----------------------------------------
 *
 * Three encodings declare format-11 experts: a container that already holds the GEMM's lane
 * order ("stored": a lane table, a scale table and a form word), a natural computed trellis
 * (codes, a trellis table, trellis.mad, and the kRowF32 scale pair), and a natural plain code
 * form (affine codes with a scalar table, a 4-vector grid or a zero plane, a bf16 scale a
 * (row, 128), /fwht128) -- R4D_IQR_PLAIN_FORMS, the forms moe_gemm_iqr_gq builds. Each view is
 * declared by what its encoding holds: the codes with their table/grid/zero plane, and the
 * scale plane(s) at their own extents (one plane) or at the weight's logical [rows, K] (several
 * planes: scale with codes for stored, scale with scale.col for a trellis). */
struct MoeIqrEnc {
    int      kind = 0;             /* 0 not an IQR encoding, 1 stored, 2 natural trellis, 3 plain */
    bool     plain = false;        /* a plain code form (table, grid, zero) moe_gemm_iqr_gq builds */
    uint32_t codes_dtype = 0;      /* the weight view's dtype (the first selected plane's) */
    const char* codes_planes = nullptr;
    const char* scale_planes = nullptr;
    uint32_t scale_dtype = 0;
    bool     scale_logical = false;/* the scale view is declared at the weight's [rows, K]
                                    * (several planes), not its own [rows, K/128] */
};

inline int moe_iqr_ubits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}

/* Whether a form word (r4d_iqr.h's layout) is one of R4D_IQR_PLAIN_FORMS: table u2..u5, grid
 * u8/u9/u10/u12 at 4-vectors, zero u6, all at a bf16 scale a (row, 128), unrotated. */
inline bool moe_iqr_plain_word(uint32_t w) {
    w &= ~(15u << 22);                                    /* the run bits are a kernel argument */
    const uint32_t kind = w & 15u, bits = (w >> 4) & 31u, lv = (w >> 9) & 7u;
    if (((w >> 12) & 31u) || ((w >> 17) & 7u) || ((w >> 20) & 3u) || ((w >> 26) & 1u)) return false;
    if (kind == 2u) return bits == 6u && lv == 0u;                              /* kZero */
    if (kind == 3u) return bits >= 2u && bits <= 5u && lv == 0u;                /* kTable */
    if (kind == 4u) return lv == 2u && (bits == 8u || bits == 9u || bits == 10u || bits == 12u);
    return false;                                                               /* kGrid */
}

inline MoeIqrEnc moe_iqr_enc(const RadEncoding& e) {
    MoeIqrEnc r;
    if (e.n_planes <= 0) return r;
    if (rad_enc_is(&e, "stored")) {
        const RadEncPlane* lane = rad_enc_plane(&e, "lane");
        const RadEncPlane* fp = rad_enc_plane(&e, "form");
        const RadEncPlane* scs = rad_enc_plane(&e, "scale");
        if (!lane || lane->kind != RAD_PLANE_TABLE || !fp || !scs) return r;
        r.kind = 1;
        r.plain = moe_iqr_plain_word((uint32_t)fp->block[0]);
        r.codes_dtype = RAD_U8;
        r.codes_planes = "lane,codes";
        r.scale_planes = "scale,codes";
        r.scale_dtype = RAD_U8;
        r.scale_logical = true;
        return r;
    }
    if (rad_enc_is(&e, "trellis")) {
        const RadEncPlane* cp = rad_enc_plane(&e, "codes");
        if (!cp || !rad_enc_plane(&e, "trellis.mad")) return r;
        r.kind = 2;
        r.codes_dtype = cp->dtype;
        r.codes_planes = "codes,trellis,trellis.mad";
        r.scale_planes = "scale,scale.col";
        r.scale_dtype = RAD_F32;
        r.scale_logical = true;
        return r;
    }
    if (!rad_enc_is(&e, "affine") || e.n_planes != 3 ||
        std::strcmp(e.transform, "fwht128") != 0)
        return r;
    const RadEncPlane* cp = &e.plane[0];
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    if (std::strncmp(cp->role, "codes", RAD_ENC_STR) != 0 || cp->block[0] != 1) return r;
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128 ||
        sc->dtype != RAD_BF16)
        return r;
    const RadEncPlane* tp = rad_enc_plane(&e, "table");
    const RadEncPlane* gp = rad_enc_plane(&e, "grid");
    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
    if ((tp ? 1 : 0) + (gp ? 1 : 0) + (zp ? 1 : 0) != 1) return r;
    int bits = 0, lv = 0;
    const char* planes = nullptr;
    if (tp) {                                              /* scalar codebook */
        bits = moe_iqr_ubits(cp->dtype);
        if (bits < 1 || bits > 7 || cp->block[1] != 1) return r;
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[0] != 1 ||
            tp->extent[1] < 2 || tp->extent[1] > ((int64_t)1 << bits))
            return r;
        planes = "codes,table";
    } else if (gp) {                                       /* vector codebook, 4-vectors */
        const int b = cp->dtype == RAD_U9 ? 9 : cp->dtype == RAD_U10 ? 10
                    : cp->dtype == RAD_U11 ? 11 : cp->dtype == RAD_U12 ? 12 : moe_iqr_ubits(cp->dtype);
        if (b < 8 || b > 12 || cp->block[1] != 4) return r;
        if (gp->kind != RAD_PLANE_TABLE || gp->dtype != RAD_I8 || gp->extent[1] != 4 ||
            gp->extent[0] < 1 || gp->extent[0] > ((int64_t)1 << b) ||
            (((int64_t)1 << b) << 2) > 16384)
            return r;
        bits = b; lv = 2;
        planes = "codes,grid";
    } else {                                               /* unsigned codes under a zero */
        if (zp->kind != RAD_PLANE_TILED || zp->block[0] != 1 || zp->block[1] != 128 ||
            !moe_iqr_ubits(zp->dtype))
            return r;
        bits = moe_iqr_ubits(cp->dtype);
        if (bits < 1 || bits > 8 || cp->block[1] != 1) return r;
        planes = "codes,zero";
    }
    const uint32_t word = (uint32_t)(tp ? 3 : gp ? 4 : 2) | ((uint32_t)bits << 4) | ((uint32_t)lv << 9);
    r.kind = 3;
    r.plain = moe_iqr_plain_word(word);
    r.codes_dtype = cp->dtype;
    r.codes_planes = planes;
    r.scale_planes = "scale";
    r.scale_dtype = RAD_BF16;
    r.scale_logical = false;
    return r;
}

inline int MoeFP8::format_of(const RadEncoding& e) {
    if (rad_enc_is(&e, EXL3_SCHEME)) return 12;
    if (ggml_type_of(e)) return 10;
    /* An IQR trellis (r4d_iqr.h): codes at their width, an f32 row scale (kRowF32) with its
     * block factors, a trellis table (a computed one adds its mad plane). The kernel's word
     * carries the form; here only the planes are checked. */
    if (rad_enc_is(&e, "trellis") || rad_enc_is(&e, "stored")) {
        if (rad_enc_is(&e, "stored")) {
            const RadEncPlane* lane = rad_enc_plane(&e, "lane");
            const RadEncPlane* fp = rad_enc_plane(&e, "form");
            const RadEncPlane* scs = rad_enc_plane(&e, "scale");
            if (!lane || lane->kind != RAD_PLANE_TABLE || !fp || !scs) return RAD_E_DTYPE;
            return 11;
        }
        const RadEncPlane* cp = rad_enc_plane(&e, "codes");
        const RadEncPlane* sc = rad_enc_plane(&e, "scale");
        const RadEncPlane* cf = rad_enc_plane(&e, "scale.col");
        const RadEncPlane* tp = rad_enc_plane(&e, "trellis");
        const RadEncPlane* mp = rad_enc_plane(&e, "trellis.mad");
        const bool bits = cp && (cp->dtype == RAD_U2 || cp->dtype == RAD_U3 || cp->dtype == RAD_U4 ||
                                 cp->dtype == RAD_U5 || cp->dtype == RAD_U6);
        if (!bits || !sc || sc->dtype != RAD_F32 || sc->block[0] != 1 || sc->block[1] != 0 ||
            !cf || cf->dtype != RAD_F32 || cf->block[0] != 0 || cf->block[1] != 128 ||
            !tp || tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1)
            return RAD_E_DTYPE;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return RAD_E_DTYPE;
        return 11;
    }
    /* A plain IQR code form (r4d_iqr.h): affine codes with a table, a 4-vector grid or a zero
     * plane, a bf16 scale a (row, 128), /fwht128. Its views and the fused gate_up are declared
     * like the trellis's (moe_iqr_enc). Only a form libr4d actually builds (`plain`, one of
     * R4D_IQR_PLAIN_FORMS) is served: a table u6, a grid u11 or a zero of another width is an
     * affine IQR container no kernel reads, so it is refused here (a clean dtype error) rather
     * than declared and then crashing on its first issue. */
    const MoeIqrEnc qi = moe_iqr_enc(e);
    if (qi.kind == 3) return qi.plain ? 11 : RAD_E_DTYPE;
    if (linear_is_mxfp4(e)) return 8;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return 3;
    if (!rad_enc_is(&e, "affine")) return RAD_E_DTYPE;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    /* The codebook at E4M3 scales per 64 or 32 of K under one fixed f32 (w4nl64a8h, w4nl32a8h),
     * and its five-bit form per 64 (w5nl64a8h). */
    if (e.n_planes == 4 && sc && sc->dtype == RAD_F8E4M3) {
        const RadEncPlane* s2 = rad_enc_plane(&e, "scale.1");
        const RadEncPlane* t  = rad_enc_plane(&e, "table");
        if (!(s2 && s2->dtype == RAD_F32 && s2->block[0] == 0 && s2->block[1] == 0 && t &&
              t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
              sc->block[0] == 1 && std::strcmp(e.transform, "fwht128") == 0))
            return RAD_E_DTYPE;
        if (t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 &&
            (sc->block[1] == RAD_FP8_BLOCK / 2 || sc->block[1] == RAD_FP8_BLOCK / 4))
            return sc->block[1] == RAD_FP8_BLOCK / 2 ? 5 : 6;
        if (t->extent[1] == 32 && e.plane[0].dtype == RAD_U5 && sc->block[1] == RAD_FP8_BLOCK / 2)
            return 7;
        return RAD_E_DTYPE;
    }
    if (!sc) return RAD_E_DTYPE;
    if (e.n_planes == 2 && e.plane[0].dtype == RAD_F8E4M3 && sc->dtype == RAD_F32 &&
        !e.transform[0] && sc->block[0] == 128 && sc->block[1] == 128)
        return 9;
    if (sc->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (e.n_planes == 3) {
        const RadEncPlane* t = rad_enc_plane(&e, "table");
        if (t && t->kind == RAD_PLANE_TABLE && t->dtype == RAD_F32 && t->extent[0] == 1 &&
            t->extent[1] == 16 && e.plane[0].dtype == RAD_U4 && sc->block[0] == 1 &&
            sc->block[1] == RAD_FP8_BLOCK && std::strcmp(e.transform, "fwht128") == 0)
            return 4;
        return RAD_E_DTYPE;
    }
    if (e.n_planes != 2) return RAD_E_DTYPE;
    if (e.plane[0].dtype == RAD_F8E4M3 && !e.transform[0] && sc->block[0] == RAD_FP8_BLOCK &&
        sc->block[1] == RAD_FP8_BLOCK)
        return 0;
    if (e.plane[0].dtype == RAD_I4 && sc->block[0] == 1 && sc->block[1] == RAD_FP8_BLOCK) {
        if (!e.transform[0]) return 1;
        if (std::strcmp(e.transform, "fwht128") == 0) return 2;
    }
    return RAD_E_DTYPE;
}

/* Fills `src` with whether the checkpoint stores a layer's experts stacked
 * (`<prefix>.gate_up_proj`, `<prefix>.down_proj`; recent releases) or one by one
 * (`<prefix>.<e>.{gate,up,down}_proj`; e.g. AutoRound exports), by probing a name mapped to the
 * per-expert form's first expert. Defaults to stacked: a container is read by declared name, the
 * same under both maps. `tag` keeps different callers' probe names apart. */
inline int moe_expert_sources(RadBuilder* b, Names& nm, const char* tag, const char* prefix,
                              MoeFP8::Src* src) {
    const char* gu = nm.ckpt("%s.gate_up_proj", prefix);
    const char* probe = nm.f("probe.%s.%s.0", tag, prefix);
    RadEncoding e{};
    RAD_ARCH_TRY(map_concat(b, probe, { nm.ckpt("%s.0.gate_proj.weight", prefix),
                                        nm.ckpt("%s.0.up_proj.weight", prefix) }));
    if (weight_enc(b, probe, &e)) {
        src->experts = nm.ckpt("%s", prefix);
        src->experts_gate_up = src->experts_down = nullptr;
    } else {
        src->experts = nullptr;
        src->experts_gate_up = gu;
        src->experts_down    = nm.ckpt("%s.down_proj", prefix);
    }
    return RAD_OK;
}

/* The gate_up and down name maps of one expert: a dim-0 slice of the stacked tensors, or the
 * checkpoint's per-expert gate and up joined along rows. `gate_up` false maps down alone. */
inline int moe_map_gate_up(RadBuilder* b, Names& nm, const MoeFP8::Src& src, const char* guw,
                           long long ge, bool ungated = false) {
    if (src.experts_gate_up) return map_slice(b, guw, src.experts_gate_up, (int)ge);
    if (src.experts_gate && src.experts_up)
        return map_slice_concat(b, guw, {src.experts_gate, src.experts_up}, (int)ge);
    /* Ungated experts (Nemotron-H) have no gate_proj: the first GEMM is up_proj alone. */
    if (ungated) return map_copy(b, guw, nm.ckpt("%s.%lld.up_proj.weight", src.experts, ge));
    return map_concat(b, guw, {nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_gate),
                                nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_up)});
}

inline int moe_map_expert(RadBuilder* b, Names& nm, const MoeFP8::Src& src, const char* guw,
                          const char* dnw, long long ge, bool gate_up) {
    if (gate_up) RAD_ARCH_TRY(moe_map_gate_up(b, nm, src, guw, ge, src.cfg.ungated));
    if (src.experts_gate_up || src.experts_gate)
        return map_slice(b, dnw, src.experts_down, (int)ge);
    return map_copy(b, dnw, nm.ckpt("%s.%lld.%s.weight", src.experts, ge, src.expert_down));
}

inline int MoeFP8::probe(RadBuilder* b, Names& nm, int l, const Src& src, Config* cfg) {
    if (!cfg || (!src.experts && !src.experts_gate_up && !src.experts_gate)) return RAD_E_INVAL;
    const bool split_stack = src.experts_gate || src.experts_up;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up || !src.experts_down ||
                         src.experts)) ||
        (src.experts_gate_up && (!src.experts_down || src.experts))) return RAD_E_INVAL;
    /* The caller names the expert in model numbering (the first this rank owns under expert
     * parallelism); declare() skips the ones mapped here.
     *
     * A bf16 expert does not settle the format: a quantised layer keeps up to kMaxProtected
     * experts bf16, so the probe reads on to the first expert in another format, and only a longer
     * run of bf16 ones means the model is bf16. */
    const long long g0 = (long long)cfg->probed_expert;
    const long long all = cfg->n_expert_all > 0 ? (long long)cfg->n_expert_all
                                                : (long long)cfg->n_expert;
    const long long gn = all > g0 ? all : g0 + 1;
    cfg->probed_layer = l;
    int f = 0;
    for (long long ge = g0; ge < gn && ge <= g0 + kMaxProtected; ++ge) {
        const char* guw = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge);
        RAD_ARCH_TRY(moe_map_gate_up(b, nm, src, guw, ge, cfg->ungated));
        cfg->probed_count = ge - g0 + 1;
        RadEncoding e{};
        f = 0;
        if (weight_enc(b, guw, &e) && (f = format_of(e, cfg->expert_mx_a8 != 0)) < 0) {
            char en[256];
            rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, and the routed experts are served as block fp8 "
                            "(fp8_e4m3*bf16[128x128]), four-bit (i4*bf16[1x128], optionally "
                            "/fwht128; or u4 codes into a 16-entry f32 table, /fwht128) or plain "
                            "bf16; or the codebook at E4M3 scales a 64 or 32 of K under a fixed "
                            "f32, or its 32-entry five-bit form at a 64, or OCP MXFP4 "
                            "(fp4_e2m1*e8m0[1x32]), or a GGUF's llama.cpp blocks, or EXL3 trellis codes. "
                            "Convert it with a recipe that makes one of them.\n", guw, en);
            return RAD_E_DTYPE;
        }
        if (f != 3) break;
    }
    cfg->expert_w4   = (f == 1 || f == 2 || f == 4 || f == 5 || f == 6 || f == 7) ? 1 : 0;
    cfg->expert_rot  = (f == 2 || f == 4 || f == 5 || f == 6 || f == 7) ? 1 : 0;
    cfg->expert_nl   = (f == 4 || f == 5 || f == 6 || f == 7) ? 1 : 0;
    cfg->expert_g64  = (f == 5 || f == 7) ? 2 : f == 6 ? 4 : 0;
    cfg->expert_w5   = f == 7 ? 1 : 0;
    cfg->expert_bf16 = f == 3 ? 1 : 0;
    cfg->expert_mx   = (f == 8 || f == 13 || f == 14) ? 1 : 0;
    cfg->expert_mxnl = (f == 13 || f == 14) ? 1 : 0;
    cfg->expert_mxrot = 0;
    if (cfg->expert_mxnl) {   /* the probed expert's transform: every expert of the model is checked against it by the layout hooks */
        RadEncoding e{};
        for (long long ge = g0; ge < gn && ge <= g0 + kMaxProtected; ++ge)
            if (weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge), &e) && mxnl_format(e)) {
                cfg->expert_mxrot = std::strcmp(e.transform, "fwht128") == 0 ? 1 : 0;
                break;
            }
    }
    cfg->expert_f32_scale = f == 9 ? 1 : 0;
    cfg->expert_ggml = f == 10 ? 1 : 0;
    cfg->expert_iqr  = f == 11 ? 1 : 0;
    cfg->expert_exl3 = f == 12 ? 1 : 0;
    return RAD_OK;
}

inline int MoeFP8::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                           const Wire& wire, const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_) {
    g = geom; c = src.cfg; w = wire; layer = l;
    ar_out = ar_out_;
    if (c.n_group > 1) c.router_fuse = 0;
    const double sh_limit = c.shared_swiglu_limit < 0 ? c.swiglu_limit : c.shared_swiglu_limit;
    /* 0 means not expert-parallel: this rank owns every expert. */
    if (c.n_expert_all <= 0) c.n_expert_all = c.n_expert;
    if (c.n_expert <= 0 || c.top_k <= 0 || c.top_k > c.n_expert_all || c.n_ff_exp <= 0)
        return RAD_E_INVAL;
    /* The expert slice must lie inside the model, or tokens routed past it are silently dropped. */
    if (c.expert_base < 0 || c.expert_base + c.n_expert > c.n_expert_all) return RAD_E_INVAL;
    /* Lever EPS (fn4_epswap_layer): this layer's pairs, checked before any expert is named by them. */
    eps.clear();
    eps_list = nullptr;
    {
        std::string why;
        const auto* pl = fn4_epswap_layer(l, &why);
        if (!pl && !why.empty()) {
            fprintf(stderr, "radiance: lever EPS (RADIANCE_FN4_EPSWAP): %s\n", why.c_str());
            return RAD_E_INVAL;
        }
        if (pl && !pl->empty()) {
            const bool ep_x3 = c.expert_exl3 && c.exl3_v12 && c.n_expert != c.n_expert_all && !c.sigmoid_router;
            /* qwen-amd 01.12.2026 (lever EPS on the MXF line): the expert-parallel MXF / w4nl class runs take gx() too */
            const bool ep_mx = (c.expert_mxf || c.expert_mxnl) && c.n_expert != c.n_expert_all && !c.sigmoid_router;
            if (!(ep_x3 || ep_mx) || c.probed_layer == l || pl->size() > 16 /* r4d_moesort::kMaxSwap */) {
                fprintf(stderr, "radiance: lever EPS (RADIANCE_FN4_EPSWAP): layer %d names %zu pair(s); the swap serves the "
                                "expert-parallel EXL3 or MXF form (the Qwen lines') at up to 16 pairs a layer, never the layer "
                                "probe() mapped first (%lld)\n", l, pl->size(), (long long)c.probed_layer);
                return RAD_E_INVAL;
            }
            std::vector<int64_t> seen;
            std::string lst;
            for (const auto& pr : *pl) {
                const int64_t a = pr.first, bb = pr.second;
                if (a < 0 || bb < 0 || a >= c.n_expert_all || bb >= c.n_expert_all || a == bb ||
                    std::find(seen.begin(), seen.end(), a) != seen.end() ||
                    std::find(seen.begin(), seen.end(), bb) != seen.end()) {
                    fprintf(stderr, "radiance: lever EPS (RADIANCE_FN4_EPSWAP): layer %d: pair %lld:%lld -- ids are the "
                                    "model's [0, %lld), two different, each once a layer\n", l, (long long)a,
                            (long long)bb, (long long)c.n_expert_all);
                    return RAD_E_INVAL;
                }
                seen.push_back(a);
                seen.push_back(bb);
                eps.push_back(pr);
                lst += (lst.empty() ? "" : ",") + std::to_string(a) + ":" + std::to_string(bb);
            }
            eps_list = nm.ckpt("%s", lst.c_str());
            int64_t in = 0;
            for (int64_t e = 0; e < c.n_expert; ++e) in += gx(e) != c.expert_base + e;
            if (g.rank == 0) {
                rad_note(b, "lever EPS (RADIANCE_FN4_EPSWAP): layer %d: %zu pair(s) of experts trade places; rank 0 "
                            "holds %lld expert(s) of another rank's run (the scatter's `swap` %s)", l, eps.size(),
                         (long long)in, eps_list);
                /* the served log (plugin notes do not reach it): one line a layer with pairs, rank 0 */
                fprintf(stderr, "radiance: MoE: lever EPS (RADIANCE_FN4_EPSWAP): layer %d: %zu pair(s) trade places, "
                                "rank 0 holds %lld expert(s) of another rank's run\n", l, eps.size(), (long long)in);
            }
        }
    }
    if (c.rows <= 0) c.rows = g.max_tok;
    /* A rank whose slice of the shared arm is empty (see Config) declares no arm, and the
     * all-reduce carries the others' share. */
    const bool split_shared = src.shared_mlp_gate || src.shared_mlp_up || src.shared_mlp_down;
    if (split_shared && (!src.shared_mlp_gate || !src.shared_mlp_up || !src.shared_mlp_down ||
                         src.shared)) return RAD_E_INVAL;
    const bool shared = c.n_ff_shared > 0 && (src.shared || src.shared_mlp_gate);
    if (shared && c.shared_ungated && src.shared_gate) return RAD_E_INVAL;
    if (c.shared_one_external &&
        (!shared || !c.shared_ungated || !w.sgate || (g.world != 1 && c.shared_fp32_combine)))
        return RAD_E_INVAL;
    if (c.shared_fp32_combine && (!shared || !w.moe || std::strcmp(g.dtype, "bf16"))) {
        fprintf(stderr, "radiance: layer %d requests an FP32 shared/routed combine without its "
                        "BF16 shared arm and routed output\n", l);
        return RAD_E_INVAL;
    }
    /* The first GEMM's rows per intermediate column (gate and up, or up alone) and the activation
     * between the GEMMs. */
    const int64_t gu = c.ungated ? 1 : 2;
    const char* const gact = c.ungated ? "relu2" : "silu";
    if (c.ungated && (shared || src.experts_gate_up || src.experts_gate ||
                      c.swiglu_limit > 0)) {
        fprintf(stderr, "radiance: ungated experts are served one by one (`up_proj`), unclamped and "
                        "without a shared arm in this block\n");
        return RAD_E_INVAL;
    }
    if (c.router_k && (!c.sigmoid_router || !w.route)) {
        fprintf(stderr, "radiance: a router over another input than the experts' is the sigmoid "
                        "router reading Wire::route\n");
        return RAD_E_INVAL;
    }
    /* Whether `w.sgate` is excluded from buffer sharing; set with the shared arm and required by
     * the fused router's gate write (see there). */
    bool sgate_concurrent = false;

    /* `src.norm == nullptr`: the architecture prepares the input (rad_block_hc.h's `hc_read`), so
     * `wire.h` is already normed and quantised and no norm weight is declared. `ar_in` is then
     * refused, since the fused all-reduce lives inside the norm. See rad_block_attn_gated_fp8.h. */
    ext_in = (src.norm == nullptr);
    if (ext_in) {
        if (!w.h.x || (!g.w_bf16 && (!w.h.q || !w.h.s)) || ar_in != kArNone) return RAD_E_INVAL;
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
        w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }

    /* ---- The experts' name maps (one per logical weight, gate_up and down; scale views have
     * none; the probed experts' gate_up is already mapped), and from their encodings the experts
     * this layer protects. One table takes one encoding, but a quantised layer may keep a few
     * whole experts bf16: those whose output dwarfs the rest, where the same relative rounding
     * error is large in absolute terms (docs/MOE-W4.md). They are sorted last and served by their
     * own bf16 GEMM pair, so they must be known before the sort is declared. */
    const int64_t ne = c.n_expert;
    for (int64_t e = 0; e < ne; ++e) {
        const long long ge = (long long)gx(e);   /* the checkpoint's numbering (lever EPS: the pair's partner) */
        const bool probed = c.probed_layer == l && ge >= (long long)c.probed_expert &&
                            ge < (long long)(c.probed_expert + c.probed_count);
        RAD_ARCH_TRY(moe_map_expert(b, nm, src, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge),
                                    nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge), ge, !probed));
    }
    prot.clear();
    {
        const int want = c.expert_exl3 ? 12 : c.expert_iqr ? 11 : c.expert_ggml ? 10 : c.expert_f32_scale ? 9 : c.expert_mx ? (c.expert_mxnl ? 13 : 8) : c.expert_bf16 ? 3 : c.expert_w5 ? 7 : c.expert_g64 == 4 ? 6
                       : c.expert_g64 ? 5 : c.expert_nl ? 4
                       : c.expert_w4 ? (c.expert_rot ? 2 : 1) : 0;
        auto fmt_of = [&](int64_t e, RadEncoding (&enc)[2], int (&fe)[2], const char* (&nmv)[2]) {
            const long long ge = (long long)gx(e);   /* lever EPS: the expert this local index holds */
            nmv[0] = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge);
            nmv[1] = nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge);
            for (int i = 0; i < 2; ++i) {
                fe[i] = want;
                if (weight_enc(b, nmv[i], &enc[i])) fe[i] = format_of(enc[i], c.expert_mx_a8 != 0);
            }
        };
        /* The codebook forms at E4M3 scales differ only in the GEMM's dtype (same rotated input,
         * scale views, fixed second level, accumulators), so each layer and projection may use any
         * of them. The layer's first non-bf16 expert decides both; every other must match. Outside
         * that family a layer uses the probed layer's form. */
        /* qwen-amd route a': the two MXF2 codebook forms (13, 14) likewise, per layer and projection. */
        auto family = [&](int f) { return want == 13 ? (f == 13 || f == 14) : (f == 5 || f == 6 || f == 7); };
        fmt[0] = fmt[1] = want;
        if (family(want))
            for (int64_t e = 0; e < ne; ++e) {
                RadEncoding enc[2]{};
                int fe[2];
                const char* nmv[2];
                fmt_of(e, enc, fe, nmv);
                if (fe[0] == 3 && fe[1] == 3) continue;
                for (int i = 0; i < 2; ++i)
                    if (family(fe[i])) fmt[i] = fe[i];
                break;
            }
        for (int64_t e = 0; e < ne; ++e) {
            RadEncoding enc[2]{};
            int fe[2];
            const char* names[2];
            fmt_of(e, enc, fe, names);
            if (fe[0] == 12 && fe[1] == 12 && want == 12) {
                /* One K and codebook per projection across the layer's experts (a table of experts
                 * takes one encoding); gate_up stacked (suh.1), down not. */
                for (int i = 0; i < 2; ++i) {
                    int bits = 0, cb = 0, st = 0;
                    const char* dt = nullptr;
                    if (exl3_encoding_read(&enc[i], &bits, &cb, &st) != RAD_OK || st != (i == 0) ||
                        !(dt = exl3_gemm_dtype(bits)) || !exl3_codebook_name(cb)) {
                        char en[256];
                        rad_enc_format(&enc[i], en, sizeof en);
                        fprintf(stderr, "radiance: '%s' is %s, which the EXL3 expert ops do not read (a %s "
                                        "projection, K the ops name, a known codebook)\n", names[i], en,
                                i ? "plain down" : "stacked gate_up");
                        return RAD_E_DTYPE;
                    }
                    if (!x3_dtype[i]) {
                        x3_dtype[i] = dt;
                        x3_cb[i] = exl3_codebook_name(cb);
                        x3_bits[i] = bits;
                        x3_cdt[i] = enc[i].plane[EXL3_PLANE_CODES].dtype;
                        x3_cpe[i] = enc[i].plane[EXL3_PLANE_CODES].block[1] > 0
                                        ? enc[i].plane[EXL3_PLANE_CODES].block[1] : 1;
                    } else if (std::strcmp(dt, x3_dtype[i]) != 0 ||
                               std::strcmp(exl3_codebook_name(cb), x3_cb[i]) != 0) {
                        fprintf(stderr, "radiance: '%s' is %s/%s and the layer's first expert %s/%s; one "
                                        "table of experts takes one encoding\n", names[i], dt,
                                exl3_codebook_name(cb), x3_dtype[i], x3_cb[i]);
                        return RAD_E_DTYPE;
                    }
                }
                continue;
            }
            if (fe[0] == 10 && fe[1] == 10 && want == 10) {
                /* One GGUF type per projection across the layer's experts: the first expert's
                 * sets it, every other must match (a table of experts takes one type). */
                for (int i = 0; i < 2; ++i) {
                    int64_t blk = 0;
                    const char* t = ggml_type_of(enc[i], &blk);
                    if (!ggml_ty[i]) {
                        ggml_ty[i] = t;
                        ggml_blk[i] = blk;
                    } else if (!t || std::strcmp(t, ggml_ty[i]) != 0) {
                        fprintf(stderr, "radiance: '%s' is GGUF %s and the layer's first expert %s; "
                                        "one table of experts takes one type\n", names[i],
                                t ? t : "?", ggml_ty[i]);
                        return RAD_E_DTYPE;
                    }
                }
                continue;
            }
            if (fe[0] == fmt[0] && fe[1] == fmt[1]) continue;
            if (want != 3 && want != 10 && fe[0] == 3 && fe[1] == 3) { prot.push_back(e); continue; }
            const int i = fe[0] != fmt[0] ? 0 : 1;
            char en[256];
            rad_enc_format(&enc[i], en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, and this layer's experts are served as %s -- one "
                            "table of experts takes one encoding, and only a whole expert kept "
                            "plain bf16 is served beside it.\n", names[i], en, kServed[fmt[i]]);
            return RAD_E_DTYPE;
        }
    }
    n_reg = ne - (int64_t)prot.size();
    if (!prot.empty()) {
        if ((int64_t)prot.size() > kMaxProtected) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank; the sort "
                            "places at most %lld last\n", l, prot.size(), (long long)kMaxProtected);
            return RAD_E_INVAL;
        }
        /* The quantised GEMM takes two equal tables by parity; with four classes
         * (Config::ff_lo4), four tables with the first n_reg % 4 one longer, so any count works.
         * EXL3's ops take any count too: class c holds ceil((n - c) / 2) entries
         * (exl3_class_entries), and declare_exl3 splits its tables so -- an odd count is what a
         * rank gets at expert parallel four when one of its 128 experts is kept plain bf16.
         * qwen-amd 30.11. (a'0 at EP4, layers 46 / 47): the MXF engine's ops take any count as well --
         * libr4d's moe_mxf_gate_up / moe_mxf_down size the even table (n + 1) / 2 and the odd n / 2
         * (mxf_shape_gemm, mxf_tab) and read place e at entry e >> 1 of table e & 1 -- so under
         * Config::expert_mxf an odd count is let through here, and the table op the block then
         * takes decides (refused below, after `mxf`, for every other two-table op). */
        if (!c.expert_exl3 && !(c.ff_hi[0] > 0 && c.ff_hi4[0] > 0) && n_reg % 2 && !c.expert_mxf) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank, which "
                            "leaves %lld quantised; they come in pairs on a rank so the rest split "
                            "into two equal tables by parity\n", l, prot.size(), (long long)n_reg);
            return RAD_E_INVAL;
        }
        /* The tap's per-expert files are named by expert, but this sort numbers by place. */
        if (c.calib) {
            fprintf(stderr, "radiance: calibrate the bf16 container: layer %d of this one keeps "
                            "experts plain bf16 and sorts them out of order\n", l);
            return RAD_E_INVAL;
        }
        std::string lst;
        for (int64_t e : prot) lst += (lst.empty() ? "" : ",") + std::to_string(e);
        prot_list = nm.ckpt("%s", lst.c_str());
    }

    /* The router is replicated (see Config::n_expert_all): every rank computes the same routing
     * from the full residual stream, so `sorted_tok` and `expert_offset` agree across ranks
     * without a collective. The sigmoid router (GlmRouter) declares its own projection. */
    if (!c.sigmoid_router) {
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_inp.weight", l), src.router));
    w_router = decl_w(b, nm.f("blk.%d.ffn_gate_inp.weight", l), RAD_BF16,
                      {c.n_expert_all, g.n_embd},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }

    if (!ext_in)
        RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                                  fold ? w.x : 0, 0, ar_in));

    if (c.sigmoid_router) {
        GlmRouter::Config rc;
        rc.experts = c.n_expert_all;
        rc.top_k = c.top_k;
        rc.rows = c.rows;
        rc.norm = c.norm_topk;
        rc.route_scale = c.route_scale;
        rc.score = c.router_score;
        rc.bf16 = c.router_bf16;
        rc.groups = c.n_group;
        rc.topk_groups = c.topk_group;
        const GlmRouter::Wire wire{ c.router_k ? w.route : w.h.x, w.logits, w.ids, w.ew };
        const GlmRouter::Src rs{ src.router, src.router_bias };
        Geom rg = g;
        if (c.router_k) rg.n_embd = c.router_k;
        RAD_ARCH_TRY(glm_router.declare(b, nm, rg, l, nm.f("blk.%d.glm_router", l), rc, wire, rs));
        w_router = glm_router.projection;
        op_router = glm_router.op_project;
        op_topk = glm_router.op_select;
    } else {
    op_router = rw(b, RAD_OP(b, "gemm_nt",
                      RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", c.n_expert_all),
                                 RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_router)),
                  {w.h.x}, {w.logits});
    op_topk = rw(b, RAD_OP(b, "router_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert_all),
                               RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.logits}, {w.ids, w.ew});
    }
    /* Protected experts are sorted last (`protect`); layers without them declare no protect
     * list, so it is the last parameter and cut off. */
    const int n_prot = prot_list ? 1 : 0;
    const int n_eps = eps_list ? 1 : 0;   /* lever EPS */
    {
        RadParam ps[] = { RAD_RANGE("M", 1, c.rows), RAD_INT("n_expert", c.n_expert),
                          RAD_INT("top_k", c.top_k), RAD_INT("expert_base", c.expert_base),
                          RAD_STR("protect", prot_list), RAD_STR("swap", eps_list) };
        /* lever EPS: `swap` after `protect` (or in its place without a list); 4 + n_prot + n_eps */
        if (eps_list && !prot_list) ps[4] = ps[5];
        /* With `w.inv` the sort also writes the gather's slot table. It writes everything
         * moe_scatter does, so a moe_gather_inv that does not resolve leaves moe_gather to serve. */
        const bool inv_decl = w.inv && rad_op_declared(b, "moe_scatter_inv") &&
                              rad_op_declared(b, "moe_gather_inv");
        if (inv_decl && inv_switchable && !c.sigmoid_router)   /* fn4: the twin; the plain sort serves */
            op_scatter_inv2 = rw(b, rad_decl_op(b, "moe_scatter_inv", ps, 4 + n_prot + n_eps, RAD_NOWEIGHTS),
                                 {w.ids}, {w.sorted, w.eoff, w.ecnt, w.inv});
        else if (inv_decl)
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter_inv", ps, 4 + n_prot + n_eps, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt, w.inv});
        scatter_inv = op_scatter != 0;
        if (!op_scatter)
            op_scatter = rw(b, rad_decl_op(b, "moe_scatter", ps, 4 + n_prot + n_eps, RAD_NOWEIGHTS),
                            {w.ids}, {w.sorted, w.eoff, w.ecnt});
    }

    /* topk and scatter in one launch. At decode each is a single 256-thread workgroup ranking
     * about a kilobyte, so each is a dispatch with almost no work, and the sort reads only what
     * the selection writes.
     *
     * Bounded by the sort's single-workgroup form: `moe_scatter` is one launch at
     * M*top_k <= 1024 and three above (for a stable sort without atomics), and only the first is
     * fusible. That covers decode (eight sequences at depth 3 and top_k 10 is 320); prefill
     * chunks exceed it. The pair is declared either way, so the graph and buffer plan do not
     * depend on it. The sigmoid router selects in its own op and takes no fused pair. */
    topk_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeSortRows ? c.rows
                                                                   : kMoeSortRows / c.top_k;
    /* fn4 F2a: with the inverse, the fused router can still serve -- router_gemm_topk_scatter_inv
     * writes it -- so the rows stay (the plain topk + scatter pair is then not issued, below). */
    const bool inv_router = scatter_inv && !c.sigmoid_router &&
                            rad_op_declared(b, "router_gemm_topk_scatter_inv");
    if (c.sigmoid_router || (scatter_inv && !inv_router)) topk_scatter_rows = 0;
    /* Asked for only where a loaded library declares it: a CPU-only engine would refuse the
     * declare, and the two separate ops serve without it. */
    if (topk_scatter_rows > 0 && rad_op_declared(b, "router_topk_scatter")) {
        RadParam ps[] = { RAD_RANGE("M", 1, topk_scatter_rows),
                          RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
                          RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                          RAD_STR("dtype", g.dtype), RAD_INT("expert_base", c.expert_base),
                          RAD_STR("protect", prot_list), RAD_STR("swap", eps_list) };
        if (eps_list && !prot_list) ps[7] = ps[8];   /* lever EPS */
        op_topk_scatter = rw(b, rad_decl_op(b, "router_topk_scatter", ps, 7 + n_prot + n_eps,
                                            RAD_NOWEIGHTS),
                             {w.logits}, {w.ids, w.ew, w.sorted, w.eoff, w.ecnt});
    }

    /* Exactly one of a per-expert prefix, fused stacked gate_up, or separate stacked gate/up. */
    const bool split_stack = src.experts_gate || src.experts_up;
    const bool stacked = src.experts_gate_up || split_stack;
    if ((src.experts_gate_up && split_stack) ||
        (split_stack && (!src.experts_gate || !src.experts_up)) ||
        stacked != (src.experts_down != nullptr) || (stacked == (src.experts != nullptr))) {
        fprintf(stderr, "radiance: a routed feed-forward needs a per-expert prefix or complete "
                        "stacked expert tensors; prefix %s, gate_up %s, gate %s, up %s, down %s\n",
                src.experts ? "yes" : "no", src.experts_gate_up ? "yes" : "no",
                src.experts_gate ? "yes" : "no", src.experts_up ? "yes" : "no",
                src.experts_down ? "yes" : "no");
        return RAD_E_INVAL;
    }

    /* ---- the expert weights, as runs: gate_up codes, gate_up scales, down codes, down scales,
     * each per class (even then odd; entry e / 2 of class e % 2). A weight table is a run of
     * consecutive handles (see the header), so these loops must not be merged. */
    if (ne % 2) {
        fprintf(stderr, "radiance: %lld routed experts on this rank; the grouped GEMM takes them as "
                        "two equal tables by parity, so the count must be even\n", (long long)ne);
        return RAD_E_INVAL;
    }
    /* The quantised experts by place in the sort (protected ones excluded). Each is declared in
     * its place's slot, so routing counts written in place order credit the right unit. */
    std::vector<int64_t> reg;
    reg.reserve((size_t)n_reg);
    for (int64_t e = 0; e < ne; ++e)
        if (std::find(prot.begin(), prot.end(), e) == prot.end()) reg.push_back(e);
    w_gu.resize((size_t)ne); w_gus.resize((size_t)ne);
    w_dn.resize((size_t)ne); w_dns.resize((size_t)ne);
    /* Each class's width on this rank: the Config's slice when split unevenly, else `n_ff_exp`.
     * The buffers between the GEMMs take the widest. Four classes when Config::ff_lo4 is set, else
     * the parity classes. */
    const bool split = c.ff_hi[0] > 0 || c.ff_hi4[0] > 0;
    ncls = c.ff_hi4[0] > 0 ? 4 : 2;
    if (c.expert_mx && ncls == 4) {
        fprintf(stderr, "radiance: MXFP4 experts use two parity tables; use equal TP width slices\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ncls == 4 && n_reg < 4) {
        fprintf(stderr, "radiance: layer %d serves %lld quantised experts on this rank; four "
                        "classes need at least one each\n", l, (long long)n_reg);
        return RAD_E_INVAL;
    }
    int64_t qlo[4] = { 0, 0, 0, 0 }, qhi[4] = { 0, 0, 0, 0 };
    int64_t wq[4] = { c.n_ff_exp, c.n_ff_exp, c.n_ff_exp, c.n_ff_exp };
    if (split)
        for (int q = 0; q < ncls; ++q) {
            qlo[q] = ncls == 4 ? c.ff_lo4[q] : c.ff_lo[q];
            qhi[q] = ncls == 4 ? c.ff_hi4[q] : c.ff_hi[q];
            wq[q]  = qhi[q] - qlo[q];
        }
    if (split) {
        int64_t widest = 0;
        bool    bad = false;
        for (int q = 0; q < ncls; ++q) {
            bad = bad || wq[q] <= 0;
            widest = wq[q] > widest ? wq[q] : widest;
        }
        if (bad || c.n_ff_exp != widest) {
            fprintf(stderr, "radiance: the routed experts' %d class slices, the first [%lld, %lld) "
                            "and [%lld, %lld), do not describe a width of %lld\n", ncls,
                    (long long)qlo[0], (long long)qhi[0], (long long)qlo[1], (long long)qhi[1],
                    (long long)c.n_ff_exp);
            return RAD_E_INVAL;
        }
    }
    /* GGUF-block experts (expert_ggml) have no 128 x 128 scale grid: their K's are held to whole GGUF blocks of the type
     * below (moe_gemm_ggml's own unit), so an even tensor-parallel slice of 576 = 18 MXFP4 blocks is served (deepseek41
     * lever DEP, the DSpark drafter's experts; DRAFTER track 19.11.2026). Every other format keeps the 128 rule. */
    for (int q = 0; q < ncls; ++q)
        if (!c.expert_ggml && (wq[q] % RAD_FP8_BLOCK || g.n_embd % RAD_FP8_BLOCK ||
            (split && qlo[q] % RAD_FP8_BLOCK))) {
            fprintf(stderr, "radiance: an expert is %lldx%lld per rank, which is not a whole number "
                            "of %dx%d scale blocks\n",
                    (long long)wq[q], (long long)g.n_embd, RAD_FP8_BLOCK, RAD_FP8_BLOCK);
            return RAD_E_INVAL;
        }
    /* The codes view's dtype and planes; a codebook's table is selected with its codes so the
     * relayout sees it. */
    auto edt_of = [&](int f) {
        return f == 8 ? (uint32_t)RAD_FP4E2M1 : f == 13 ? (uint32_t)RAD_U4 : f == 14 ? (uint32_t)RAD_U5
             : f == 7 ? (uint32_t)RAD_U5 : c.expert_nl ? (uint32_t)RAD_U4
             : c.expert_w4 ? (uint32_t)RAD_I4 : (uint32_t)RAD_F8E4M3;
    };
    const uint32_t edt[2] = { edt_of(fmt[0]), edt_of(fmt[1]) };
    const char* const ecodes = (c.expert_nl || c.expert_mxnl) ? "codes,table" : "codes";
    /* Under expert parallelism each owned expert is whole, so its weights are not sharded;
     * RAD_SHARD_ROW would make the loader slice it again (and refuse). */
    const bool ep = c.n_expert != c.n_expert_all;
    if (ep && split) {
        fprintf(stderr, "radiance: a rank either owns whole experts or a slice of every one; this "
                        "configuration asks for both\n");
        return RAD_E_INVAL;
    }
    /* A packed 4-bit row (K/2 bytes, eight codes per dword) shards along K only on 128-groups,
     * which the check above requires; row shards are whole rows. The 128-wide rotation lies within
     * a group, so neither cuts it.
     *
     * Rotation exists only for the 4-bit plane (the fp8 layout hook has no rotated form), and the
     * codebook only with rotation; other combinations are refused. */
    if ((c.expert_rot && !c.expert_w4) || (c.expert_nl && !c.expert_rot)) {
        fprintf(stderr, "radiance: rotated experts (expert_rot) require the 4-bit expert format, "
                        "and a codebook (expert_nl) the rotated one; there is no rotated E4M3 "
                        "expert plane and no unrotated codebook\n");
        return RAD_E_INVAL;
    }
    const int  sh_row = ep ? RAD_SHARD_NONE : RAD_SHARD_ROW;
    const int  sh_col = ep ? RAD_SHARD_NONE : RAD_SHARD_COL;
    const int  n_parts = ep ? 0 : (int)gu;
    /* The scale grid: one per 128x128 tile for E4M3, one per row per 128 of K for 4-bit (per 32
     * for MXFP4). `sdiv` is how many weight rows or columns one scale covers along the split
     * dimension. */
    const int64_t sdiv = (c.expert_w4 || c.expert_mx) ? 1 : RAD_FP8_BLOCK;
    /* The dtype string per projection selects the grouped GEMM; its layout hook then accepts the
     * experts' encoding or the kernel is not a candidate. */
    const char* const edtype[2] = { kServed[fmt[0]], kServed[fmt[1]] };
    /* The scale views: bf16 per (row, 128 of K) or per 128x128 tile for E4M3, or for the 64-group
     * forms E4M3 per (row, 64 of K) selected with the fixed second level; f32 per 128x128 tile
     * (expert_f32_scale) or E8M0 per (row, 32 of K) for MXFP4. With two planes it is a
     * view of the logical weight, like the codes view (rad_builder.cpp): declared at the weight's
     * extents and sliced in its columns, with the stored [rows, K/64] plane left to the layout
     * hook. `sgk` is the K one declared scale column covers. */
    const uint32_t sdt    = c.expert_f32_scale ? (uint32_t)RAD_F32
                          : c.expert_mx        ? (uint32_t)RAD_E8M0
                          : c.expert_g64       ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16;
    const int64_t  sgk    = c.expert_mx ? RAD_MX_GROUP : c.expert_g64 ? 1 : RAD_FP8_BLOCK;
    const char*    escale = c.expert_g64 ? "scale,scale.1" : "scale";
    /* This class's slice of each expert: gate and up rows [lo, hi), down columns [lo, hi), scale
     * planes the same in their own units. */
    auto span = [&](rad_weight h, int q, int64_t unit) -> int {
        if (!split || !h) return RAD_OK;
        return rad_weight_shard_span(b, h, qlo[q] / unit, qhi[q] / unit);
    };
    const bool rot = c.expert_rot != 0;
    if (c.expert_exl3) {
        RAD_ARCH_TRY(c.exl3_v12 ? declare_exl3_q(b, nm, l, reg) : declare_exl3(b, nm, l));
    } else if (act_bf16() && !c.expert_iqr) {
        /* ---- Plain bf16 experts: one table per projection of whole experts in expert order
         * (`moe_gemm`, expert e at entry e), so the two loops must not be merged. Each expert is
         * its own movement unit, and its container bytes are what the kernel reads, so the file
         * tier can serve it directly.
         *
         * GGUF-block experts (expert_ggml) take the same tables declared at their codes' dtype and
         * logical extents, every plane selected, and `moe_gemm_ggml` with the projection's type:
         * the kernel's layout hook packs the planes into llama.cpp's blocks at load. A block's
         * values run along K, so both projections' K must be whole blocks. */
        const bool gg = c.expert_ggml != 0;
        if (split || rot || c.expert_w4) {
            fprintf(stderr, "radiance: %s experts are whole on their rank (expert parallel, or "
                            "one rank) and unrotated; this configuration %s\n",
                    gg ? "GGUF-block" : "bf16",
                    split ? "slices every expert" : "rotates or packs them");
            return RAD_E_INVAL;
        }
        uint32_t edt[2] = { RAD_BF16, RAD_BF16 };
        if (gg) {
            const int64_t kk[2] = { g.n_embd, c.n_ff_exp };
            for (int i = 0; i < 2; ++i) {
                if (!ggml_ty[i] || ggml_blk[i] <= 0 || kk[i] % ggml_blk[i]) {
                    fprintf(stderr, "radiance: layer %d's %s experts are GGUF %s, whose blocks cover "
                                    "%lld of K, and K is %lld\n", l, i ? "down" : "gate_up",
                            ggml_ty[i] ? ggml_ty[i] : "?", (long long)ggml_blk[i], (long long)kk[i]);
                    return RAD_E_SHAPE;
                }
                RadEncoding e0{};
                const long long ge = (long long)c.expert_base;
                if (!weight_enc(b, i ? nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge)
                                     : nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge), &e0))
                    return RAD_E_INVAL;
                edt[i] = ggml_codes_dtype(e0);
            }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t parts[2] = { c.n_ff_exp, c.n_ff_exp };   /* gate, up (up alone: one) */
            w_gu[(size_t)e] = decl_w_n(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                               (long long)(c.expert_base + e)),
                                       edt[0], {gu * c.n_ff_exp, g.n_embd}, RAD_ACCESS_CONDITIONAL,
                                       sh_row, grp_expert_slot(l, (int)e, 0), 0, parts, n_parts);
            if (!w_gu[(size_t)e]) return RAD_E_INVAL;
        }
        for (int64_t e = 0; e < ne; ++e) {
            w_dn[(size_t)e] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                             (long long)(c.expert_base + e)),
                                     edt[1], {g.n_embd, c.n_ff_exp}, RAD_ACCESS_CONDITIONAL,
                                     sh_col, grp_expert_slot(l, (int)e, 1));
            if (!w_dn[(size_t)e]) return RAD_E_INVAL;
        }
        /* Row orders as for the quantised GEMMs (see `a_order` below): gate_up gathers token rows,
         * down reads sorted rows. */
        auto grouped = [&](int i, int64_t N, int64_t K, const char* order, rad_weight* tab) {
            if (!gg)
                return rad_decl_op(b, "moe_gemm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                              RAD_INT("K", K), RAD_INT("n_expert", ne),
                                              RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                              RAD_STR("dtype", "bf16")),
                                   tab, (int)ne);
            const bool il_op = c.expert_ggml_op && ggml_ty[i] && !strcmp(ggml_ty[i], "mxfp4");
            return rad_decl_op(b, il_op ? c.expert_ggml_op : "moe_gemm_ggml",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", N),
                                          RAD_INT("K", K), RAD_INT("n_expert", ne),
                                          RAD_INT("top_k", c.top_k), RAD_STR("a_order", order),
                                          RAD_STR("type", ggml_ty[i]), RAD_STR("dtype", "bf16")),
                               tab, (int)ne);
        };
        op_gu = rw(b, grouped(0, gu * c.n_ff_exp, g.n_embd, "token", w_gu.data()),
                   {w.h.x, w.sorted, w.eoff}, {w.egu});
        /* silu(gate) * up into the bf16 plane the down GEMM reads, regardless of the trunk's format
         * (rad_fp8.h: GateQuantFP8). */
        Geom gx = g;
        gx.w_bf16 = true;
        RAD_ARCH_TRY(gq_exp.declare(b, gx, w.egu, w.eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                    true, false, c.swiglu_limit, c.swiglu_step != 0));
        op_dn = rw(b, grouped(1, g.n_embd, c.n_ff_exp, "sorted", w_dn.data()),
                   {w.eff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_gu || !op_dn) return RAD_E_INVAL;
    } else if (c.expert_iqr) {
        /* ---- IQR experts (format 11): one weight and scale table per projection in EXPERT
         * order, read by `moe_gemm_iqr`. Phase 3a: experts whole on their rank (no width
         * slicing; TP1 or expert parallel). The encodings: a stored lane form; a computed trellis
         * (codes, trellis, trellis.mad) with the kRowF32 scale pair; or a plain code form (table,
         * grid or zero at a bf16 scale, /fwht128) -- the last also declares the fused gate_up and
         * gated quantiser (moe_gemm_iqr_gq) where libr4d serves it. Each projection's views are
         * declared from its own encoding (moe_iqr_enc). */
        const bool ep = c.n_expert != c.n_expert_all;
        if (split) {
            fprintf(stderr, "radiance: IQR experts sliced by width land in phase 3b (N aligned to "
                            "the trellis run); use expert parallelism or TP1\\n");
            return RAD_E_UNSUPPORTED;
        }
        if (rot || c.expert_w4 || c.expert_mx || !c.expert_iqr) {
            fprintf(stderr, "radiance: IQR experts are plane codes, not w4/mx rotations\\n");
            return RAD_E_UNSUPPORTED;
        }
        const long long g0 = (long long)c.expert_base;
        auto enc_at = [&](bool down) {
            RadEncoding e{};
            const char* nmv = down ? nm.f("blk.%d.ffn_down_exps.%lld.weight", l, g0)
                                   : nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, g0);
            MoeIqrEnc q;
            if (weight_enc(b, nmv, &e)) q = moe_iqr_enc(e);
            return q;
        };
        const MoeIqrEnc qgu = enc_at(false), qdn = enc_at(true);
        const uint32_t dtq[2] = { qgu.codes_dtype, qdn.codes_dtype };
        if (!dtq[0] || !dtq[1]) {
            fprintf(stderr, "radiance: layer %d's IQR experts are not a stored IQR plane, a computed "
                            "trellis (trellis.mad) or a plain code form (table, grid, zero) at a "
                            "bf16 scale\n", l);
            return RAD_E_DTYPE;
        }
        /* The activation pair the gate_up GEMM reads: had_quant_act_i8g over the block input into
         * a transient int8 plane (g.w_bf16 is the trunk's dtype, not this op's). */
        Geom ga = g;
        ga.w_bf16 = false;
        iqr_a.x = w.h.x;
        const int laq = iqr_a.declare_qs(b, nm, ga, nm.f("blk.%d.moe_iqr_a", l), g.n_embd, c.rows, true, false);
        op_aq = rw(b, RAD_OP(b, "had_quant_act_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                       RAD_INT("group", 128), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                    {w.h.x}, {iqr_a.q8, iqr_a.s8});
        /* The gate product's rotated pair: the gate_up output is one row per (token, slot), so
         * its product and codes cover rows * top_k. */
        iqr_d.x = decl_b(b, nm.f("blk.%d.moe_iqr_eff", l), RAD_BF16,
                         {c.rows * c.top_k, c.n_ff_exp});
        iqr_d.q8_fed = true;
        iqr_d.q8_rot = true;
        const int ldd = iqr_d.declare_qs(b, nm, ga, nm.f("blk.%d.moe_iqr_d", l), c.n_ff_exp,
                                         c.rows * c.top_k, true, false);
        const int lgg = gq_iqr.declare(b, ga, w.egu, iqr_d, c.n_ff_exp, "silu",
                                       c.rows * c.top_k, true, true);
        /* The scale views: a single scale plane is declared at its own extents [rows, K/128]; a
         * multi-plane view (stored, trellis) at the weight's logical [rows, K]. */
        const int64_t gusr = qgu.scale_logical ? g.n_embd : g.n_embd / RAD_FP8_BLOCK;
        const int64_t dnsr = qdn.scale_logical ? c.n_ff_exp : c.n_ff_exp / RAD_FP8_BLOCK;
        const int   sh = ep ? RAD_SHARD_NONE : RAD_SHARD_COL;
        const int   shg = ep ? RAD_SHARD_NONE : RAD_SHARD_ROW;
        /* Declared in separate loops, never grouped per expert: a table is a run of consecutive
         * weight handles, and the scale view is its own handle. Interleaving weight and scale per
         * expert would give the gate_up run (w_gu then w_gus) a stride of four, which the kernel
         * cannot express. */
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t ge = (long long)(c.expert_base + e);
            w_gu[(size_t)e] = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge),
                                        nullptr, qgu.codes_planes, dtq[0],
                                        {2 * c.n_ff_exp, g.n_embd},
                                        RAD_ACCESS_CONDITIONAL, shg, grp_expert_slot(l, (int)e, 0),
                                        nullptr, 0);
            if (!w_gu[(size_t)e]) { fprintf(stderr, "iqr decl l=%d e=%lld: gate_up weight view failed\n", l, (long long)e); return RAD_E_INVAL; }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t ge = (long long)(c.expert_base + e);
            w_gus[(size_t)e] = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.scale", l, ge),
                                         nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, ge),
                                         qgu.scale_planes, qgu.scale_dtype,
                                         {2 * c.n_ff_exp, gusr},
                                         RAD_ACCESS_CONDITIONAL, shg, grp_expert_slot(l, (int)e, 0),
                                         nullptr, 0);
            if (!w_gus[(size_t)e]) { fprintf(stderr, "iqr decl l=%d e=%lld: gate_up scale view failed\n", l, (long long)e); return RAD_E_INVAL; }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t ge = (long long)(c.expert_base + e);
            w_dn[(size_t)e] = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge),
                                        nullptr, qdn.codes_planes, dtq[1],
                                        {g.n_embd, c.n_ff_exp},
                                        RAD_ACCESS_CONDITIONAL, sh, grp_expert_slot(l, (int)e, 1),
                                        nullptr, 0);
            if (!w_dn[(size_t)e]) { fprintf(stderr, "iqr decl l=%d e=%lld: down weight view failed\n", l, (long long)e); return RAD_E_INVAL; }
        }
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t ge = (long long)(c.expert_base + e);
            w_dns[(size_t)e] = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.scale", l, ge),
                                         nm.f("blk.%d.ffn_down_exps.%lld.weight", l, ge),
                                         qdn.scale_planes, qdn.scale_dtype,
                                         {g.n_embd, dnsr},
                                         RAD_ACCESS_CONDITIONAL, sh, grp_expert_slot(l, (int)e, 1),
                                         nullptr, 0);
            if (!w_dns[(size_t)e]) { fprintf(stderr, "iqr decl l=%d e=%lld: down scale view failed\n", l, (long long)e); return RAD_E_INVAL; }
        }
        std::vector<rad_weight> tab_g = w_gu, tab_d = w_dn;
        tab_g.insert(tab_g.end(), w_gus.begin(), w_gus.end());
        tab_d.insert(tab_d.end(), w_dns.begin(), w_dns.end());
        rad_op hgu = rad_decl_op(b, "moe_gemm_iqr",
                                 RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", 2 * c.n_ff_exp),
                                 RAD_INT("K", g.n_embd), RAD_INT("n_expert", ne),
                                 RAD_INT("top_k", c.top_k), RAD_INT("group", 128),
                                 RAD_STR("a_order", "token"), RAD_STR("dtype", "i8a8h"),
                                 RAD_INT("parts", 2)),
                                 tab_g.data(), (int)tab_g.size());
        rad_op hdn = rad_decl_op(b, "moe_gemm_iqr",
                                 RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                            RAD_INT("K", c.n_ff_exp), RAD_INT("n_expert", ne),
                                            RAD_INT("top_k", c.top_k), RAD_INT("group", 128),
                                            RAD_STR("a_order", "sorted"), RAD_STR("dtype", "i8a8h"),
                                            RAD_INT("parts", 1)),
                                 tab_d.data(), (int)tab_d.size());
        op_gu = rw(b, hgu, {iqr_a.q8, iqr_a.s8, w.sorted, w.eoff}, {w.egu});
        op_dn = rw(b, hdn, {iqr_d.q8, iqr_d.s8, w.sorted, w.eoff}, {w.edn});
        /* A container whose layout hook refuses the form (an IQR word outside R4D_IQR_FORMS, e.g.
         * a stored table that names none) resolves neither op: refuse it here at declare with a
         * dtype error, as the bf16 branch does, rather than at the first issue. */
        if (!op_gu || !op_dn) return RAD_E_DTYPE;
        /* Digest 17.12. items 5 + 7, one landing: where libr4d declares it, the gate_up GEMM and
         * the gated quantiser run as ONE launch (moe_gemm_iqr_gq: both parts, the SwiGLU, the
         * width-128 Hadamard and the int8 codes, the pair's bytes, with no bf16 gate_up plane).
         * Declared for the PLAIN code forms only (qgu.plain: table, grid or zero, a natural
         * encoding or a stored one): a computed trellis keeps the pair (the fused kernel does not
         * carry its decoder, and a trellis container must still start), and not under the
         * calibration tap, which sums the bf16 product plane the fused kernel does not write.
         * `N` is the weight table's rows, the same N as the pair's gate_up op (twice the gated
         * width), so both ops' layout hooks describe the one stored weight; the fused tile's K
         * loop is whole 256-K chunks. Declared even though the engine keeps the pair for now (see
         * the issue gate): its resolve is what proves the declare/layout path coherent. N (the
         * table rows) must be whole 256 too, matching the kernel's 128-column groups. */
        if (qgu.plain && !c.calib && g.n_embd % (2 * RAD_FP8_BLOCK) == 0 &&
            c.n_ff_exp % RAD_FP8_BLOCK == 0 && rad_op_declared(b, "moe_gemm_iqr_gq"))
            op_gu_gq = rw(b, rad_decl_op(b, "moe_gemm_iqr_gq",
                                         RAD_PARAMS(RAD_RANGE("M", 1, c.rows),
                                                    RAD_INT("N", 2 * c.n_ff_exp), RAD_INT("K", g.n_embd),
                                                    RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                                    RAD_INT("group", 128),
                                                    RAD_STR("a_order", "token"),
                                                    RAD_STR("dtype", "i8a8h")),
                                         tab_g.data(), (int)tab_g.size()),
                          {iqr_a.q8, iqr_a.s8, w.sorted, w.eoff}, {iqr_d.q8, iqr_d.s8});
    } else {
    /* Config::expert_mx_a8 (format 8) in a bf16 trunk: the block quantises the routed input itself, one f32 scale a 128 of
     * K (quant_act_fp8: E4M3, as the trunk's fp8 models' norm quantiser writes it), and the gate product's codes. */
    mx_own = c.expert_mx_a8 && c.expert_mx && (g.w_bf16 || (c.mx_any_trunk && c.expert_mxf));
    if (mx_own) {
        if (rot || c.calib || ncls != 2) {
            fprintf(stderr, "radiance: MXFP4 experts at mxfp4a8 in a bf16 trunk are unrotated, two-class and not "
                            "calibrated here\n");
            return RAD_E_UNSUPPORTED;
        }
        Geom ga = g;
        ga.w_bf16 = false;
        mx_a.x = w.h.x;
        /* qwen-amd 28.11.: one row a TOKEN, so max_tok tall and sliced by the pass offset like the block's other per-token
         * planes (a step of several c.rows passes -- Qwen's MNBT 8192 -- issued r0 past a c.rows-tall pair) */
        RAD_ARCH_TRY(mx_a.declare_qs(b, nm, ga, nm.f("blk.%d.moe_mx_a", l), g.n_embd, std::max<int64_t>(c.rows, g.max_tok)));
        /* MXF ENGINE: the quantiser + the work list in one launch (the same codes and scales) where libr4d declares the MXF ops */
        mxf = c.expert_mxf && ncls == 2 && c.swiglu_limit >= 0 && !c.swiglu_step && rad_op_declared(b, "moe_mxf_quant_items") &&
              rad_op_declared(b, "moe_mxf_gate_up") && rad_op_declared(b, "moe_mxf_down");
        if ((c.expert_mxf || c.expert_mxnl) && !mxf) {
            fprintf(stderr, "radiance: layer %d: the MXF experts (Config::expert_mxf%s) need two classes, a clamped SwiGLU and libr4d's "
                            "moe_mxf_* ops; none of them here\n", l, c.expert_mxnl ? ", the w4nl / w5nl codebooks at E8M0" : "");
            return RAD_E_UNSUPPORTED;
        }
        if (mxf) {
            const int64_t tr = c.rows * c.top_k;
            mxf_items = decl_b(b, nm.f("blk.%d.moe_mxf_items", l), RAD_I32, {2 + 2 * (std::min<int64_t>(n_reg, tr) + (tr + 63) / 64)});
            if (!mxf_items) return RAD_E_INVAL;
            op_mxq = rw(b, RAD_OP(b, "moe_mxf_quant_items",
                                  RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd), RAD_INT("n_expert", n_reg),
                                             RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                             /* qwen-amd route a': FWHT-128 of the routed input before its quantisation */
                                             RAD_INT("rot", c.expert_mxrot)),
                                  RAD_NOWEIGHTS),
                        {w.h.x, w.eoff}, {mx_a.q, mx_a.s, mxf_items});
        } else
        op_mxq = rw(b, RAD_OP(b, "quant_act_fp8",
                              RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                         RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                    {w.h.x}, {mx_a.q, mx_a.s});
        if (!op_mxq) return RAD_E_INVAL;
        mx_d.x = w.eff.x;
        if (mxf) mx_d.x = 0;   /* MXF ENGINE: no bf16 gate product (the fused gate_up writes the E4M3 pair) */
        RAD_ARCH_TRY(mx_d.declare_qs(b, nm, ga, nm.f("blk.%d.moe_mx_d", l), c.n_ff_exp, c.rows * c.top_k));
    }
    /* qwen-amd 30.11.: an odd quantised count (the parity check above let it through under Config::expert_mxf) only where
     * the MXF engine takes the tables, whose even table is then one entry longer; moe_gemm_q's two tables stay equal. */
    if (ncls == 2 && n_reg % 2) {
        if (!mxf) {
            fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank, which "
                            "leaves %lld quantised; they come in pairs on a rank so the rest split "
                            "into two equal tables by parity\n", l, prot.size(), (long long)n_reg);
            return RAD_E_INVAL;
        }
        fprintf(stderr, "radiance: layer %d keeps %zu experts plain bf16 on this rank, which leaves %lld quantised: the MXF "
                        "engine's parity tables hold %lld (even places) + %lld (odd places)\n", l, prot.size(),
                (long long)n_reg, (long long)((n_reg + 1) / 2), (long long)(n_reg / 2));
    }
    /* ---- the runs (eight, or sixteen at four classes), declared as views class by class. */
    for (int q = 0; q < ncls; ++q)
        for (int64_t s = q; s < n_reg; s += ncls) {
            const int64_t e = reg[(size_t)s];
            const int64_t parts[2] = { wq[q], wq[q] };
            rad_weight& h = w_gu[(size_t)s];
            h = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                  (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          nullptr, ecodes, edt[0], {gu * wq[q], g.n_embd},
                          RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                          parts, n_parts);
            if (!h) return RAD_E_INVAL;
            RAD_ARCH_TRY(span(h, q, 1));
        }
    for (int q = 0; q < ncls; ++q)
        for (int64_t s = q; s < n_reg; s += ncls) {
            const int64_t e = reg[(size_t)s];
            const int64_t parts[2] = { wq[q] / sdiv, wq[q] / sdiv };
            rad_weight& h = w_gus[(size_t)s];
            h = decl_view(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.scale", l,
                                  (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                               (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          escale, sdt,
                          {(c.expert_w4 || c.expert_mx) ? gu * wq[q] : fp8_blocks(gu * wq[q]),
                           (c.expert_w4 || c.expert_mx) ? g.n_embd / sgk : fp8_blocks(g.n_embd)},
                          RAD_ACCESS_CONDITIONAL, sh_row, grp_expert_slot(l, (int)s, 0),
                          parts, n_parts);
            if (!h) return RAD_E_INVAL;
            RAD_ARCH_TRY(span(h, q, sdiv));
        }
    for (int q = 0; q < ncls; ++q)
        for (int64_t s = q; s < n_reg; s += ncls) {
            const int64_t e = reg[(size_t)s];
            rad_weight& h = w_dn[(size_t)s];
            h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                  (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          nullptr, ecodes, edt[1], {g.n_embd, wq[q]},
                          RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
            if (!h) return RAD_E_INVAL;
            RAD_ARCH_TRY(span(h, q, 1));
        }
    for (int q = 0; q < ncls; ++q)
        for (int64_t s = q; s < n_reg; s += ncls) {
            const int64_t e = reg[(size_t)s];
            rad_weight& h = w_dns[(size_t)s];
            h = decl_view(b, nm.f("blk.%d.ffn_down_exps.%lld.scale", l,
                                  (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                               (long long)gx(e) /* lever EPS on the class runs (MXF): the expert local index e holds */),
                          escale, sdt,
                          {(c.expert_w4 || c.expert_mx) ? g.n_embd : fp8_blocks(g.n_embd), wq[q] / sgk},
                          RAD_ACCESS_CONDITIONAL, sh_col, grp_expert_slot(l, (int)s, 1));
            if (!h) return RAD_E_INVAL;
            RAD_ARCH_TRY(span(h, q, sgk));
        }

    /* ---- the two grouped GEMMs. `M` is a pass's token count, not the sorted row count: kernels
     * read the row count from `y`, and the scratch hook and operand descriptions size from `M`.
     *
     * `a_order` differs between them. gate_up reads the normed input, one row per token, so sorted
     * row i gathers `a[sorted_tok[i] / top_k]`. down reads the gated quantiser's output, already
     * one row per (token, slot) in sorted order, so row i is row i. Gathering there too would give
     * every slot the first slot's intermediate (at decode, all top_k experts read slot 0), and a
     * reference that made the same mistake would agree; the parameter states which order is
     * meant. */
    /* The routed arm's rotated copy of the input. Not in place: the shared expert also reads
     * `w.h.q` with an unrotated weight (see Config::expert_rot). Declared just before its one
     * consumer so graph and issue order agree. */
    if (rot) {
        if (!w.hr.q || !w.hr.s) {
            fprintf(stderr, "radiance: rotated experts need the `hr` (q, scale) pair on the wire; "
                            "the architecture declares the buffers\n");
            return RAD_E_INVAL;
        }
        if (!hr_in)
            op_hq = rw(b, RAD_OP(b, "had_quant_act_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                     RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {w.hr.q, w.hr.s});
    }
    /* A table op's weights in operand order: even experts' codes and scales, then odd experts'
     * (`w`, `w_scale`, `w_odd`, `w_odd_scale`), or at four classes classes 0 to 3. */
    auto tables = [&](const std::vector<rad_weight>& wc, const std::vector<rad_weight>& ws) {
        std::vector<rad_weight> tab;
        tab.reserve((size_t)n_reg * 2);
        for (int q = 0; q < ncls; ++q) {
            for (int64_t s = q; s < n_reg; s += ncls) tab.push_back(wc[(size_t)s]);
            for (int64_t s = q; s < n_reg; s += ncls) tab.push_back(ws[(size_t)s]);
        }
        return tab;
    };
    /* The gate_up output is two parts (gate, up) of the widest class's width. A narrower class
     * fills each part's leading columns and zeros the rest, so the gated quantiser reads one layout
     * and the zeros past the width are never read by that class's down projection. */
    if (mxf) {   /* MXF ENGINE: MXF2's fused gate_up (writes mx_d's E4M3 pair) and down, the same parity tables */
        const std::vector<rad_weight> tgu = tables(w_gu, w_gus), tdn = tables(w_dn, w_dns);
        op_gu = rw(b, rad_decl_op(b, "moe_mxf_gate_up",
                                  RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]), RAD_INT("K", g.n_embd),
                                             RAD_INT("n_expert", n_reg), RAD_INT("top_k", c.top_k),
                                             /* qwen-amd route a': mxf2nl4 / mxf2nl5 for the codebooks (format 13 / 14) */
                                             RAD_STR("dtype", c.expert_mxnl ? kServed[fmt[0]] : "mxf2a8"),
                                             RAD_INT("N_odd", gu * wq[1]), RAD_INT("K_odd", g.n_embd),
                                             /* qwen-amd: an unclamped SwiGLU (limit 0) = the clamp at +inf, the same bits */
                                             RAD_F64("limit", c.swiglu_limit > 0 ? (double)c.swiglu_limit : HUGE_VAL),
                                             /* route a': its weights /fwht128 (rot_in) and the gate product rotated before its quant (rot) */
                                             RAD_INT("rot_in", c.expert_mxrot), RAD_INT("rot", c.expert_mxrot)),
                                  tgu.data(), (int)tgu.size()),
                   {mx_a.q, mx_a.s, w.sorted, w.eoff, mxf_items, w.h.x}, {mx_d.q, mx_d.s});
        op_dn = rw(b, rad_decl_op(b, "moe_mxf_down",
                                  RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd), RAD_INT("K", wq[0]),
                                             RAD_INT("n_expert", n_reg), RAD_INT("top_k", c.top_k),
                                             RAD_STR("dtype", c.expert_mxnl ? kServed[fmt[1]] : "mxf2a8"),
                                             RAD_INT("N_odd", g.n_embd), RAD_INT("K_odd", wq[1]), RAD_INT("rot_in", c.expert_mxrot)),
                                  tdn.data(), (int)tdn.size()),
                   {mx_d.q, mx_d.s, w.sorted, w.eoff, mxf_items, w.h.x}, {w.edn});
        if (!op_gu || !op_dn) return RAD_E_INVAL;
    }
    if (!mxf) {
        const std::vector<rad_weight> tab = tables(w_gu, w_gus);
        rad_op h = ncls == 4
            ? rad_decl_op(b, "moe_gemm_q_mod4",
                  RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                             RAD_INT("K", g.n_embd), RAD_INT("n_expert", n_reg),
                             RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_FP8_BLOCK),
                             RAD_STR("a_order", "token"), RAD_STR("dtype", edtype[0]),
                             RAD_INT("N_1", gu * wq[1]), RAD_INT("K_1", g.n_embd),
                             RAD_INT("N_2", gu * wq[2]), RAD_INT("K_2", g.n_embd),
                             RAD_INT("N_3", gu * wq[3]), RAD_INT("K_3", g.n_embd),
                             RAD_INT("parts", gu)),
                  tab.data(), (int)tab.size())
            : rad_decl_op(b, "moe_gemm_q",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wq[0]),
                                  RAD_INT("K", g.n_embd), RAD_INT("n_expert", n_reg),
                                  RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_FP8_BLOCK),
                                  RAD_STR("a_order", "token"), RAD_STR("dtype", edtype[0]),
                                  RAD_INT("N_odd", gu * wq[1]), RAD_INT("K_odd", g.n_embd),
                                  RAD_INT("parts", gu)),
                       tab.data(), (int)tab.size());
        op_gu = mx_own ? rw(b, h, {mx_a.q, mx_a.s, w.sorted, w.eoff}, {w.egu})
                       : rw(b, h, {rot ? w.hr.q : w.h.q, rot ? w.hr.s : w.h.s, w.sorted, w.eoff}, {w.egu});
    }
    /* The down projection's input can be rotated in place: `w.eff` is read only by the down GEMM,
     * which takes the codes alone (no bf16 product is written), so the gated quantiser resolves to
     * the rotated op at no extra launch. */
    gq_exp.fuse_clamped = c.swiglu_quant != 0 || mx_own;   /* mx_own: one launch where libr4d declares it, the pair's bytes */
    if (mxf) {
        /* MXF ENGINE: the gated quantiser is inside moe_mxf_gate_up */
    } else if (mx_own) {
        Geom ga = g;
        ga.w_bf16 = false;
        RAD_ARCH_TRY(gq_exp.declare(b, ga, w.egu, mx_d, c.n_ff_exp, gact, c.rows * c.top_k,
                                    false, false, c.swiglu_limit, c.swiglu_step != 0));
    } else
    RAD_ARCH_TRY(gq_exp.declare(b, g, w.egu, w.eff, c.n_ff_exp, gact, c.rows * c.top_k,
                                false, rot, c.swiglu_limit, c.swiglu_step != 0));
    if (!mxf) {
        const std::vector<rad_weight> tab = tables(w_dn, w_dns);
        rad_op h = ncls == 4
            ? rad_decl_op(b, "moe_gemm_q_mod4",
                  RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                             RAD_INT("K", wq[0]), RAD_INT("n_expert", n_reg),
                             RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_FP8_BLOCK),
                             RAD_STR("a_order", "sorted"), RAD_STR("dtype", edtype[1]),
                             RAD_INT("N_1", g.n_embd), RAD_INT("K_1", wq[1]),
                             RAD_INT("N_2", g.n_embd), RAD_INT("K_2", wq[2]),
                             RAD_INT("N_3", g.n_embd), RAD_INT("K_3", wq[3]),
                             RAD_INT("parts", 1)),
                  tab.data(), (int)tab.size())
            : rad_decl_op(b, "moe_gemm_q",
                       RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                  RAD_INT("K", wq[0]), RAD_INT("n_expert", n_reg),
                                  RAD_INT("top_k", c.top_k), RAD_INT("group", RAD_FP8_BLOCK),
                                  RAD_STR("a_order", "sorted"), RAD_STR("dtype", edtype[1]),
                                  RAD_INT("N_odd", g.n_embd), RAD_INT("K_odd", wq[1]),
                                  RAD_INT("parts", 1)),
                       tab.data(), (int)tab.size());
        op_dn = rw(b, h, {mx_own ? mx_d.q : w.eff.q, mx_own ? mx_d.s : w.eff.s, w.sorted, w.eoff}, {w.edn});
    }
    /* ---- The protected experts' own GEMM pair. Their weights belong to the layer group, not to
     * expert slots: each container expert unit has a fixed size and these are four times larger, so
     * they are static and resident with the router. One run per projection, a table of
     * `prot.size()`; the GEMMs take the trailing offsets, the rows the quantised down GEMM left
     * zero.
     *
     * When every rank holds a slice of every expert, it holds a slice of these too. A bf16 expert
     * has no scale blocks, so the slice is even where possible (rank r takes intermediate units
     * [r*w, (r+1)*w)), and the all-reduce sums the partials as for the other experts. */
    if (!prot.empty()) {
        const int64_t np = (int64_t)prot.size();
        int64_t wp = c.n_ff_exp;
        int     psh_row = RAD_SHARD_NONE, psh_col = RAD_SHARD_NONE, pparts = 0;
        /* This rank's range within one plain expert, in model numbering; `phi` 0 is the even split,
         * which the loader divides itself. */
        int64_t plo = 0, phi = 0;
        if (split) {
            /* The expert's whole width: `n_ff_all` (the max of `ff_hi` is the whole width only at
             * two ranks). A plain expert has no scale blocks, so the unit is the GEMM's 64-wide
             * output tile. */
            const int64_t full = g.n_ff_all > 0 ? g.n_ff_all
                                                : (c.ff_hi[0] > c.ff_hi[1] ? c.ff_hi[0]
                                                                          : c.ff_hi[1]);
            /* One slice per rank, possibly uneven in whole 64-wide tiles: 640 columns are ten
             * tiles, which four ranks take as 3, 3, 2, 2 (lower ranks take the extra). Each tile
             * has one owner and the all-reduce sums the partials. An evenly divisible width uses
             * the plain even split with no span. */
            psh_row = RAD_SHARD_ROW;
            psh_col = RAD_SHARD_COL;
            pparts  = (int)gu;
            if (full % g.world == 0 && (full / g.world) % 64 == 0) {
                wp = full / g.world;
            } else if (full % 64 || full / 64 < g.world) {
                fprintf(stderr, "radiance: layer %d's plain experts are %lld wide, which %d ranks "
                                "cannot share in 64-wide tiles\n", l, (long long)full, g.world);
                return RAD_E_INVAL;
            } else {
                const int64_t nt = full / 64, base = nt / g.world, extra = nt % g.world;
                const int64_t t0 = (int64_t)g.rank * base + std::min<int64_t>(g.rank, extra);
                const int64_t t1 = t0 + base + ((int64_t)g.rank < extra ? 1 : 0);
                plo = t0 * 64;
                phi = t1 * 64;
                wp  = phi - plo;
            }
        }
        w_pgu.assign((size_t)np, 0);
        w_pdn.assign((size_t)np, 0);
        for (int64_t j = 0; j < np; ++j) {
            const int64_t parts[2] = { wp, wp };
            w_pgu[(size_t)j] = decl_w_n(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                                (long long)gx(prot[(size_t)j])),
                                        RAD_BF16, {gu * wp, g.n_embd}, RAD_ACCESS_PER_TOKEN,
                                        psh_row, grp_layer(l), 0, parts, pparts);
            if (!w_pgu[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pgu[(size_t)j], plo, phi));
        }
        for (int64_t j = 0; j < np; ++j) {
            w_pdn[(size_t)j] = decl_w(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l,
                                              (long long)gx(prot[(size_t)j])),
                                      RAD_BF16, {g.n_embd, wp}, RAD_ACCESS_PER_TOKEN, psh_col,
                                      grp_layer(l));
            if (!w_pdn[(size_t)j]) return RAD_E_INVAL;
            if (phi > 0) RAD_ARCH_TRY(rad_weight_shard_span(b, w_pdn[(size_t)j], plo, phi));
        }
        /* The gate_up and gate outputs, bf16, one sorted row each; regular experts' rows are
         * unused. */
        b_pgu = decl_b(b, nm.f("blk.%d.moe_prot_gu", l), RAD_BF16, {c.rows * c.top_k, gu * wp});
        pff.x = decl_b(b, nm.f("blk.%d.moe_prot_ff", l), RAD_BF16, {c.rows * c.top_k, wp});
        if (!b_pgu || !pff.x) return RAD_E_INVAL;
        op_pgu = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", gu * wp),
                                      RAD_INT("K", g.n_embd), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "token"),
                                      RAD_STR("dtype", "bf16")),
                           w_pgu.data(), (int)np),
                    {w.h.x, w.sorted, w.eoff}, {b_pgu});
        Geom gx = g;
        gx.w_bf16 = true;
        RAD_ARCH_TRY(gq_prot.declare(b, gx, b_pgu, pff, wp, gact, c.rows * c.top_k, true,
                                     false, c.swiglu_limit, c.swiglu_step != 0));
        op_pdn = rw(b, rad_decl_op(b, "moe_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", g.n_embd),
                                      RAD_INT("K", wp), RAD_INT("n_expert", np),
                                      RAD_INT("top_k", c.top_k), RAD_STR("a_order", "sorted"),
                                      RAD_STR("dtype", "bf16")),
                           w_pdn.data(), (int)np),
                    {pff.x, w.sorted, w.eoff}, {w.edn});
        if (!op_pgu || !op_pdn) return RAD_E_INVAL;
    }
    }
    /* ---- the calibration tap, declared after the routed arm. Its PERSIST buffers would not be
     * aliased anyway, but declaration order is the buffer plan, so keep it last. */
    if (c.calib) {
        /* A rank holding a slice of each expert sees a slice of K, and the packer needs the full
         * Hessian, so calibration runs without expert slicing. */
        if (split) {
            fprintf(stderr, "radiance: calibration runs at one rank; this rank holds a slice of "
                            "every expert's width, and its Hessians would be of the slice\n");
            return RAD_E_INVAL;
        }
        if (!calib_dir()) {
            fprintf(stderr, "radiance: calibration is configured but RADIANCE_CALIB_DIR is not "
                            "set; there is nowhere to write the Hessians\n");
            return RAD_E_INVAL;
        }
        /* Both K must be multiples of 128 (as `expert_rot` also requires). gram_accum needs only a
         * multiple of four, but 128 keeps each 64-wide output tile inside one scale group. */
        if (!act_bf16() && ((g.n_embd % RAD_FP8_BLOCK) || (c.n_ff_exp % RAD_FP8_BLOCK)))
            return RAD_E_SHAPE;
        gram_gu_stem = nm.f("blk.%d.ffn_gate_up_exps", l);
        gram_dn_stem = nm.f("blk.%d.ffn_down_exps", l);
        b_gram_gu = decl_b(b, nm.f("blk.%d.gram_gu", l), RAD_F32, {g.n_embd, g.n_embd},
                           RAD_BUF_PERSIST);
        b_gram_dn = decl_b(b, nm.f("blk.%d.gram_dn", l), RAD_F32, {c.n_ff_exp, c.n_ff_exp},
                           RAD_BUF_PERSIST);
        /* bf16 experts read the model's activation and the tap sums that; quantised ones read
         * codes, rotated when the plane is; the files record which. */
        gram_domain = rot ? (uint32_t)RAD_FP8_BLOCK : 0u;
        if (c.expert_iqr) {
            /* IQR multiplies int8. gram_accum has no int8 form. Record the bf16 the quantiser
             * reads (block input, gated expert input). domain 0: libquant rotates into fwht128. */
            gram_domain = 0;
            op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.h.x, b_gram_gu}, {b_gram_gu});
            op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                          RAD_INT("n", c.n_ff_exp), RAD_INT("group", RAD_FP8_BLOCK),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {iqr_d.x, b_gram_dn}, {b_gram_dn});
        } else if (act_bf16()) {
            op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.h.x, b_gram_gu}, {b_gram_gu});
            op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                          RAD_INT("n", c.n_ff_exp), RAD_INT("group", RAD_FP8_BLOCK),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                           {w.eff.x, b_gram_dn}, {b_gram_dn});
        } else {
        op_gram_gu = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                      RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {rot ? w.hr.q : w.h.q, rot ? w.hr.s : w.h.s, b_gram_gu}, {b_gram_gu});
        /* The down tap's M is the sorted height `rows * top_k` (one row per (token, slot)).
         * gate_up's is the token height: every token goes to exactly top_k experts, so the gathered
         * distribution is the token distribution scaled by top_k, and H is used only up to scale. */
        op_gram_dn = rw(b, RAD_OP(b, "gram_accum",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                      RAD_INT("n", c.n_ff_exp),
                                      RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "fp8a8")),
                           RAD_NOWEIGHTS),
                       {w.eff.q, w.eff.s, b_gram_dn}, {b_gram_dn});
        }
        /* Per-expert down Grams. Skipped for IQR: 96 experts * K^2 f32 is ~2 GiB a rank on the
         * device and another GiB on the host, and the 50 GiB cgroup (40 GiB already pinned) OOM-kills
         * the process. The pooled down Gram still records. */
        if (!c.expert_iqr) {
        b_gram_dne = decl_b(b, nm.f("blk.%d.gram_dn_experts", l), RAD_F32,
                            {c.n_expert * c.n_ff_exp, c.n_ff_exp});
        if (act_bf16())
            op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                           RAD_INT("n", c.n_ff_exp),
                                           RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                             {w.eff.x, b_gram_dne}, {b_gram_dne});
        else if (c.expert_iqr)
            op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                           RAD_INT("n", c.n_ff_exp),
                                           RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                             {iqr_d.x, b_gram_dne}, {b_gram_dne});
        else
            op_gram_dne = rw(b, RAD_OP(b, "gram_accum",
                                RAD_PARAMS(RAD_RANGE("M", 1, c.rows * c.top_k),
                                           RAD_INT("n", c.n_ff_exp),
                                           RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("dtype", "fp8a8")),
                                RAD_NOWEIGHTS),
                             {w.eff.q, w.eff.s, b_gram_dne}, {b_gram_dne});
        if (!b_gram_dne || !op_gram_dne) return RAD_E_INVAL;
        }
    }

    /* The gather rounds the routed sum to BF16 before adding the rounded shared product.
     * At TP1 a unity gate therefore preserves HYV3's FP32 combine exactly. TP>1 must first
     * reduce each arm independently, and cannot combine them inside the local gather. */
    const bool separate_fp32_combine = shared && c.shared_fp32_combine &&
                                       (g.world > 1 || !c.shared_ungated);
    gfold = shared && !separate_fp32_combine;
    for (int form = scatter_inv ? 0 : 1; form < 2 && !op_gather; ++form) {
        rad_buf grd[5] = { w.edn, w.ew, form ? w.sorted : w.inv, w.sout, w.sgate };
        rad_buf gwr[1] = { separate_fp32_combine ? w.moe : w.h.x };
        op_gather = RAD_OP(b, form ? "moe_gather" : "moe_gather_inv",
                           RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                      RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                      RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                           RAD_NOWEIGHTS);
        if (!op_gather) continue;
        gather_inv = !form;
        rad_op_reads (b, op_gather, grd, gfold ? 5 : 3);
        rad_op_writes(b, op_gather, gwr, 1);
    }
    if (!op_gather) return RAD_E_INVAL;
    if (op_scatter_inv2) {   /* fn4: the inverse gather's twin */
        rad_buf grd[5] = { w.edn, w.ew, w.inv, w.sout, w.sgate };
        rad_buf gwr[1] = { separate_fp32_combine ? w.moe : w.h.x };
        op_gather_inv2 = RAD_OP(b, "moe_gather_inv",
                                RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                           RAD_INT("top_k", c.top_k), RAD_STR("dtype", g.dtype),
                                           RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                                RAD_NOWEIGHTS);
        if (op_gather_inv2) {
            rad_op_reads (b, op_gather_inv2, grd, gfold ? 5 : 3);
            rad_op_writes(b, op_gather_inv2, gwr, 1);
        }
    }

    /* ---- the shared expert. Ordinary dense linears over the same normed input. */
    if (shared) {
        /* The shared arm runs concurrently with the routed GEMMs, so its buffers are excluded from
         * sharing (rad_buf_concurrent). Otherwise the linear order would allow `sgu` over `egu`,
         * two streams writing the same bytes. Costs a few MiB of arena. */
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgu));
        /* Probe the down projection first: what it reads (codes, or the bf16 plane for a plain
         * weight) decides what the gate writes. */
        const char* down_base = nm.f("blk.%d.ffn_down_shexp", l);
        const char* shared_down = src.shared_mlp_down
                                      ? src.shared_mlp_down
                                      : nm.ckpt("%s.down_proj.weight", src.shared);
        const char* shared_gate = src.shared_mlp_gate
                                      ? src.shared_mlp_gate
                                      : nm.ckpt("%s.gate_proj.weight", src.shared);
        const char* shared_up = src.shared_mlp_up
                                    ? src.shared_mlp_up
                                    : nm.ckpt("%s.up_proj.weight", src.shared);
        RAD_ARCH_TRY(sh_down.probe(b, nm, g, down_base, { shared_down }));
        /* An IQR down weight quantises its own input. A bf16 trunk never asked for that
         * pair (declare_qs drops it when Geom::w_bf16), and the probe is the first point
         * that knows the weight is int8. Declare the pair here; the linear writes it. */
        if (sh_down.probed_i8 && !w.sff.q8) {
            if (!w.sff.x) return RAD_E_DTYPE;
            const int64_t n = c.n_ff_shared;
            const int64_t m = c.rows > 0 ? c.rows : g.max_tok;
            w.sff.q8 = decl_b(b, nm.f("blk.%d.shared_ff.q8", l), RAD_I8, { m, n });
            w.sff.s8 = decl_b(b, nm.f("blk.%d.shared_ff.s8", l), RAD_F32, { m, fp8_blocks(n) });
            if (!w.sff.q8 || !w.sff.s8) return RAD_E_INVAL;
        }
        /* The code pair the gate writes, E4M3 or int8 (ActFP8::q8_fed); an int8 down projection
         * that quantises for itself also writes the int8 pair on this lane. */
        if (w.sff.cq()) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cq()));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.cs()));
        }
        if (w.sff.q8 && !w.sff.q8_fed && sh_down.probed_i8) {
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.q8));
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.s8));
        }
        if (!w.sff.q || sh_limit>0 || (sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8)))
            RAD_ARCH_TRY(rad_buf_concurrent(b, w.sff.x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sout));
        RAD_ARCH_TRY(rad_buf_concurrent(b, w.sgate));
        sgate_concurrent = true;
        /* gate/up rows and down columns of this rank's slice (even, or Config's uneven split); the
         * gate/up row parts stay, as a property of the stacked checkpoint tensor. */
        RAD_ARCH_TRY(sh_gate_up.probe(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                      { shared_gate, shared_up }));
        /* Same gap as the down projection: a bf16 trunk's hidden state has no int8 pair until a
         * weight asks for one. The main trunk aliases its pair; a drafter stage does not. */
        if (sh_gate_up.probed_i8 && !w.h.q8) {
            if (!w.h.x) return RAD_E_DTYPE;
            const int64_t hn = g.n_embd;
            const int64_t hm = c.rows > 0 ? c.rows : g.max_tok;
            w.h.q8 = decl_b(b, nm.f("blk.%d.shared_h.q8", l), RAD_I8, { hm, hn });
            w.h.s8 = decl_b(b, nm.f("blk.%d.shared_h.s8", l), RAD_F32, { hm, fp8_blocks(hn) });
            if (!w.h.q8 || !w.h.s8) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(sh_gate_up.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                        2 * c.n_ff_shared, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                        { shared_gate, shared_up },
                                        w.h, w.sgu, c.rows,
                                        { c.n_ff_shared, c.n_ff_shared },
                                        c.shared_lo, c.shared_hi));
        /* An int8 down projection fed the int8 pair reads no bf16 plane, so none is written. */
        gq_sh.fuse_clamped = c.swiglu_quant != 0;
        RAD_ARCH_TRY(gq_sh.declare(b, g, w.sgu, w.sff, c.n_ff_shared, "silu", c.rows,
                                   sh_down.reads_x && !(w.sff.q8_fed && sh_down.probed_i8), false,
                                   sh_limit, c.swiglu_step != 0));
        RAD_ARCH_TRY(sh_down.declare(b, nm, g, down_base,
                                     g.n_embd, c.n_ff_shared, RAD_SHARD_COL, grp_layer(l),
                                     { shared_down },
                                     w.sff, w.sout, c.rows, {},
                                     c.shared_lo, c.shared_hi));
        /* tp8 loop P30t: the twins, both or neither; the GGUF arm's swiglu writes the bf16 plane the twin down quantises */
        sh_tw = false;
        if (c.shared_twin && !sh_gate_up.i8 && !sh_down.i8 && w.sff.x && w.h.x && w.h.q8 && w.h.s8 && !w.h.q8_fed) {
            const char* gst = nm.ckpt("%s.weight#pf", nm.f("blk.%d.ffn_gate_up_shexp", l));
            const char* dst = nm.ckpt("%s.weight#pf", down_base);
            RadEncoding e1{}, e2{};
            if (weight_enc(b, gst, &e1) && weight_enc(b, dst, &e2)) {
                /* tp8 loop P30o r2 (c): or the release's block FP8 (fp8_e4m3*e8m0[32x32]), each linear over its own E4M3 pair
                 * from the bf16 plane (LinearFP8 e8) */
                const auto e8of = [](const RadEncoding& e) {
                    const RadEncPlane* sp = rad_enc_plane(&e, "scale");
                    return rad_enc_is(&e, "affine") && e.n_planes == 2 && e.plane[0].dtype == RAD_F8E4M3 && sp &&
                           sp->dtype == RAD_E8M0 && sp->block[0] == 32 && sp->block[1] == 32;
                };
                const bool tw8 = linear_is_w8(e1) && linear_is_w8(e2), twe8 = e8of(e1) && e8of(e2);
                if (!tw8 && !twe8) {
                    fprintf(stderr, "radiance: layer %d's shared-expert twins %s / %s are not plain int8 (i8*bf16[1x128]) nor "
                                    "the release's block FP8 (fp8_e4m3*e8m0[32x32]), both alike\n", l, gst, dst);
                    return RAD_E_DTYPE;
                }
                const int64_t n = c.n_ff_shared, m = c.rows > 0 ? c.rows : g.max_tok;
                sff_tw = ActFP8{};
                sff_tw.x = w.sff.x;
                if (tw8) {
                    sff_tw.q8 = decl_b(b, nm.f("blk.%d.shared_ff_tw.q8", l), RAD_I8, { m, n });
                    sff_tw.s8 = decl_b(b, nm.f("blk.%d.shared_ff_tw.s8", l), RAD_F32, { m, fp8_blocks(n) });
                    if (!sff_tw.q8 || !sff_tw.s8) return RAD_E_INVAL;
                    RAD_ARCH_TRY(rad_buf_concurrent(b, sff_tw.q8));
                    RAD_ARCH_TRY(rad_buf_concurrent(b, sff_tw.s8));
                }
                sh_gate_up_tw.stored = gst;
                sh_down_tw.stored = dst;
                RAD_ARCH_TRY(sh_gate_up_tw.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up_shexp_tw", l),
                                                   2 * c.n_ff_shared, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                                   { gst }, w.h, w.sgu, c.rows,
                                                   { c.n_ff_shared, c.n_ff_shared },
                                                   c.shared_lo, c.shared_hi));
                RAD_ARCH_TRY(sh_down_tw.declare(b, nm, g, nm.f("blk.%d.ffn_down_shexp_tw", l),
                                                g.n_embd, c.n_ff_shared, RAD_SHARD_COL, grp_layer(l),
                                                { dst }, sff_tw, w.sout, c.rows, {},
                                                c.shared_lo, c.shared_hi));
                sh_tw = (sh_gate_up_tw.i8 && sh_down_tw.i8) || (sh_gate_up_tw.e8 && sh_down_tw.e8);
                if (!sh_tw) return RAD_E_DTYPE;
            }
        }
        /* Fold e: the clamped SwiGLU (its bf16 product alone, no quantiser) and a GGUF down over it, as one op. */
        op_swfold = 0;
        if (c.shared_swfold && sh_down.ggml && gq_sh.clipped && !c.swiglu_step && gq_sh.op && !gq_sh.op_quant &&
            !gq_sh.clamped_fused && gq_sh.want_x && w.sff.x && sh_down.K == gq_sh.n &&
            rad_op_declared(b, "swiglu_clamped_gemm_nt_ggml")) {
            const rad_op h = RAD_OP(b, "swiglu_clamped_gemm_nt_ggml",
                                    RAD_PARAMS(RAD_RANGE("M", 1, c.rows > 0 ? c.rows : g.max_tok),
                                               RAD_INT("N", sh_down.N), RAD_INT("K", sh_down.K),
                                               RAD_STR("type", sh_down.ggml), RAD_STR("dtype", g.dtype),
                                               RAD_F64("limit", sh_limit)),
                                    RAD_WEIGHTS(sh_down.w));
            if (h && rad_op_resolved(b, h)) op_swfold = rw(b, h, { w.sgu }, { w.sff.x, w.sout });
        }
        /* The shared gate, replicated like the router so every rank computes the same gate. One
         * output column: the skinny GEMM kernel clamps its N tile rather than masking, so N = 1 is
         * legal. An ungated arm (shared_ungated) fills the gate with 1 instead. */
        if (c.shared_ungated) {
            op_sgate = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", 1),
                                        RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                             RAD_NOWEIGHTS),
                         {}, {w.sgate});
        } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), src.shared_gate));
        w_sgate = decl_w(b, nm.f("blk.%d.ffn_gate_shexp.weight", l), RAD_BF16, {1, g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        op_sgate = rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("N", 1),
                                    RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_sgate)),
                     {w.h.x}, {w.sgate});
        }
    }

    if (separate_fp32_combine) {
        /* BF16 add widens both inputs to FP32, adds, then rounds once to BF16: the same bytes as
         * cast + cast + F32 add + cast. The routed gather's BF16 rounding and the separate TP
         * reductions stay; a local gather cannot fold those reductions. */
        op_combine = rw(b, RAD_OP(b, "add",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                       {w.moe, w.sout}, {w.h.x});
        if (!op_combine) return RAD_E_INVAL;
    }

    /* ---- The router GEMM and `router_topk_scatter` as one op, plus the shared gate when the
     * layer has one; up to the pair's row bound and the skinny GEMM's decode band. Unresolved, the
     * separate ops run. Declared here, after the gate weight, because it names both weights;
     * declaring late only lengthens its buffers' planned lifetimes, since each is also declared by
     * the op it replaces.
     *
     * Exception: it writes `w.sgate` before `op_sgate`'s declared index, so the planner could lend
     * those bytes to a buffer live in between. That is safe only because the shared arm excluded
     * `w.sgate` from sharing (rad_buf_concurrent); otherwise the fused gate is refused.
     *
     * The parameter list, weights and write set are conditional, so each is an array cut to
     * length. */
    if (op_topk_scatter && !c.shared_ungated &&
        rad_op_declared(b, inv_router ? "router_gemm_topk_scatter_inv" : "router_gemm_topk_scatter")) {
        router_fused_rows = topk_scatter_rows < kMoeRouterFusedRows ? topk_scatter_rows
                                                                    : kMoeRouterFusedRows;
        router_fused_std = router_fused_rows;
        if (fn4_biwide_start() & 4) {   /* fn4 BI wide: to kBiWideRows, within libr4d's sort capacity (2048 slots) */
            const int64_t wr = std::min<int64_t>(std::min<int64_t>(kBiWideRows, c.rows), 2048 / c.top_k);
            if (wr > router_fused_rows) router_fused_rows = wr;
        }
        const bool gate = op_sgate != 0;
        if (gate && !sgate_concurrent) {
            fprintf(stderr, "radiance: layer %d: the fused router writes the shared gate ahead of "
                            "its declared writer, which needs `sgate` out of the sharing pool, "
                            "and it is not\n", l);
            return RAD_E_STATE;
        }
        RadParam fp[] = {
            RAD_RANGE("M", 1, router_fused_rows), RAD_INT("K", g.n_embd),
            RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
            RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
            RAD_STR("dtype", g.dtype), RAD_INT("expert_base", c.expert_base),
            RAD_STR("protect", prot_list), RAD_STR("swap", eps_list),
        };
        if (eps_list && !prot_list) fp[8] = fp[9];   /* lever EPS: `swap` after `protect`, or in its place */
        const int n_fp = 8 + (prot_list ? 1 : 0) + (eps_list ? 1 : 0);
        const rad_weight fw[2] = { w_router, w_sgate };
        op_router_fused = rad_decl_op(b, inv_router ? "router_gemm_topk_scatter_inv"
                                                    : "router_gemm_topk_scatter",
                                      fp, n_fp, fw, gate ? 2 : 1);
        if (op_router_fused) {
            const rad_buf rd[1] = { w.h.x };
            rad_buf wr[8] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
            int n_wr = 6;
            if (gate) wr[n_wr++] = w.sgate;
            if (inv_router) wr[n_wr++] = w.inv;
            rad_op_reads (b, op_router_fused, rd, 1);
            rad_op_writes(b, op_router_fused, wr, n_wr);
        }
        router_fused_inv = op_router_fused && inv_router;
        router_fused_gate = op_router_fused && gate;
        /* fn4: the inverse fused router's twin, same rows, parameters, weights and writes plus `inv` */
        if (op_router_fused && op_scatter_inv2 && rad_op_declared(b, "router_gemm_topk_scatter_inv")) {
            op_router_fused_inv2 = rad_decl_op(b, "router_gemm_topk_scatter_inv", fp, n_fp, fw,
                                               gate ? 2 : 1);
            if (op_router_fused_inv2) {
                const rad_buf rd[1] = { w.h.x };
                rad_buf wr[8] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 6;
                if (gate) wr[n_wr++] = w.sgate;
                wr[n_wr++] = w.inv;
                rad_op_reads (b, op_router_fused_inv2, rd, 1);
                rad_op_writes(b, op_router_fused_inv2, wr, n_wr);
            }
        }
    }
    inv_ok = op_scatter_inv2 && op_gather_inv2 && (!op_router_fused || op_router_fused_inv2);

    /* GLM's selection and the sort as one op, plus the ungated shared arm's gate fill. Declared
     * here for the reason the fused router above is: it writes `w.sgate` ahead of `op_sgate`'s
     * declared index, which is safe only with `sgate` out of the sharing pool. Its other outputs
     * and its input are also declared by the ops it replaces, so their planned lifetimes cover it.
     * Undeclared or unresolved, the separate ops serve. */
    /* A named score (DeepSeek-V4.1's sqrtsoftplus) takes router_scored_topk_scatter, the same op with
     * `score`; the sigmoid keeps router_sigmoid_topk_scatter. */
    const char* const fused_sel = c.router_score ? "router_scored_topk_scatter" : "router_sigmoid_topk_scatter";
    if (c.sigmoid_router && c.router_fuse) {
        if (!rad_op_declared(b, fused_sel)) {
            static bool told = false;
            if (!told) rad_note(b, "no loaded library declares %s; the selection and the sort stay "
                                   "separate launches", fused_sel);
            told = true;
        } else {
            sigmoid_scatter_rows = (int64_t)c.rows * c.top_k <= kMoeSortRows
                                       ? c.rows : kMoeSortRows / c.top_k;
            const bool gate = op_sgate != 0 && c.shared_ungated && !c.shared_fp32_combine;
            if (gate && !sgate_concurrent) {
                fprintf(stderr, "radiance: layer %d: the fused selection writes the shared gate "
                                "ahead of its declared writer, which needs `sgate` out of the "
                                "sharing pool, and it is not\n", l);
                return RAD_E_STATE;
            }
            const RadParam sp[] = {
                RAD_RANGE("M", 1, sigmoid_scatter_rows), RAD_INT("n_expert", c.n_expert_all),
                RAD_INT("n_local", c.n_expert), RAD_INT("top_k", c.top_k),
                RAD_INT("norm", c.norm_topk), RAD_F64("route_scale", c.route_scale),
                RAD_STR("dtype", "f32"), RAD_INT("expert_base", c.expert_base),
                RAD_STR("score", c.router_score ? c.router_score : "sigmoid"),
                RAD_STR("protect", prot_list),
            };
            /* `score` only for the scored op; `protect` last, cut off without a list */
            RadParam spv[10];
            int n_sp = 0;
            for (const RadParam& q : sp) {
                if (!c.router_score && !std::strcmp(q.key, "score")) continue;
                if (!prot_list && !std::strcmp(q.key, "protect")) continue;
                spv[n_sp++] = q;
            }
            op_sigmoid_scatter = rad_decl_op(b, fused_sel, spv, n_sp, &glm_router.correction, 1);
            if (op_sigmoid_scatter) {
                const rad_buf rd[1] = { w.logits };
                rad_buf wr[7] = { w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 5;
                if (gate) wr[n_wr++] = w.sgate;
                if (scatter_inv) wr[n_wr++] = w.inv;
                rad_op_reads (b, op_sigmoid_scatter, rd, 1);
                rad_op_writes(b, op_sigmoid_scatter, wr, n_wr);
            }
            sigmoid_scatter_gate = op_sigmoid_scatter && gate;
        }
    }

    /* Lever FUSE-R (Config::rfuse_decl): the router chain's fused forms beside the separate ops, no gate (the gate keeps
     * its own fill or the caller's ones plane, so `gate_done` is untouched). Each writes what the ops it replaces write
     * (those ops declare the same buffers earlier, so their planned lifetimes cover it). */
    if (c.rfuse_decl && c.sigmoid_router && c.router_score && c.n_group <= 1 && op_router && op_topk && op_scatter) {
        const int64_t sort_rows = (int64_t)c.rows * c.top_k <= kMoeSortRows ? c.rows : kMoeSortRows / c.top_k;
        if (rad_op_declared(b, "router_scored_topk_scatter")) {
            rs_fused_rows = sort_rows;
            const RadParam sp[] = {
                RAD_RANGE("M", 1, rs_fused_rows), RAD_INT("n_expert", c.n_expert_all), RAD_INT("n_local", c.n_expert),
                RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk), RAD_F64("route_scale", c.route_scale),
                RAD_STR("dtype", "f32"), RAD_INT("expert_base", c.expert_base), RAD_STR("score", c.router_score),
                RAD_STR("protect", prot_list),
            };
            const int n_sp = (int)(sizeof(sp) / sizeof(sp[0])) - (prot_list ? 0 : 1);
            op_rs_fused = rad_decl_op(b, "router_scored_topk_scatter", sp, n_sp, &glm_router.correction, 1);
            if (op_rs_fused) {
                const rad_buf rd[1] = { w.logits };
                rad_buf wr[6] = { w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 5;
                if (scatter_inv) wr[n_wr++] = w.inv;
                rad_op_reads (b, op_rs_fused, rd, 1);
                rad_op_writes(b, op_rs_fused, wr, n_wr);
            }
        }
        if (rad_op_declared(b, "router_gemm_f32_scored_topk_scatter")) {
            /* 48 rows (lever FUSE-R's band); RADIANCE_RGS_ROWS=64 at load (lever RGP, DRAFTER track round 17: a library whose
             * fused router takes 64 rows) declares it to 64, so a 49..64-row pass is one launch instead of the projection +
             * router_scored_topk_scatter pair. Any other value: 48. */
            const char* rgs_env = std::getenv("RADIANCE_RGS_ROWS");
            const int64_t rgs_cap = rgs_env && std::atoi(rgs_env) == 64 ? 64 : 48;
            rgs_fused_rows = sort_rows < rgs_cap ? sort_rows : rgs_cap;
            const RadParam fp[] = {
                RAD_RANGE("M", 1, rgs_fused_rows), RAD_INT("K", glm_router.g.n_embd), RAD_INT("n_expert", c.n_expert_all),
                RAD_INT("n_local", c.n_expert), RAD_INT("top_k", c.top_k), RAD_INT("norm", c.norm_topk),
                RAD_F64("route_scale", c.route_scale), RAD_STR("score", c.router_score), RAD_STR("dtype", "bf16"),
                RAD_INT("expert_base", c.expert_base), RAD_STR("protect", prot_list),
            };
            const int n_fp = (int)(sizeof(fp) / sizeof(fp[0])) - (prot_list ? 0 : 1);
            const rad_weight fw[2] = { glm_router.projection, glm_router.correction };
            op_rgs_fused = rad_decl_op(b, "router_gemm_f32_scored_topk_scatter", fp, n_fp, fw, 2);
            if (op_rgs_fused) {
                const rad_buf rd[1] = { glm_router.w.input };
                rad_buf wr[7] = { w.logits, w.ids, w.ew, w.sorted, w.eoff, w.ecnt };
                int n_wr = 6;
                if (scatter_inv) wr[n_wr++] = w.inv;
                rad_op_reads (b, op_rgs_fused, rd, 1);
                rad_op_writes(b, op_rgs_fused, wr, n_wr);
            }
        }
    }

    if (g.world > 1 && !c.no_reduce) {
        const auto all_reduce = [&](const char* dtype, rad_buf buffer) {
            return rw(b, RAD_OP(b, "all_reduce",
                         RAD_PARAMS(RAD_INT("world_size", g.world),
                                    RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                    RAD_STR("dtype", dtype), RAD_INT("exact", g.wire_exact),
                                    RAD_INT("min_bytes", g.wire_min_bytes)),
                         RAD_NOWEIGHTS),
                     {buffer}, {buffer});
        };
        if (separate_fp32_combine) {
            /* Each arm is a tensor-parallel partial. Reduce the BF16 arm outputs independently,
             * then perform HYV3's shared+routed addition in F32 before the final BF16 cast. */
            op_moe_ar = all_reduce(g.dtype, w.moe);
            op_shared_ar = all_reduce(g.dtype, w.sout);
        } else {
            op_ar = all_reduce(g.dtype, w.h.x);
        }
    }
    /* The gather and the all-reduce as one kernel (Config::gather_ar_rows), where its op is
     * declared at all (an older kernel set keeps the two) and resolves (an unresolved handle is 0:
     * the block keeps both). The plain gather form only: its slot table is built from `sorted`. */
    if (g.world == 4 && g.wire_exact && op_ar && !separate_fp32_combine && !gather_inv &&
        c.gather_ar_rows > 0 && rad_op_declared(b, "moe_gather_all_reduce")) {
        const int64_t mf = std::min<int64_t>(c.gather_ar_rows, c.rows);
        const rad_buf grd[6] = { w.edn, w.ew, w.sorted, w.h.x, w.sout, w.sgate };
        const rad_buf gwr[1] = { w.h.x };
        op_gar = RAD_OP(b, "moe_gather_all_reduce",
                        RAD_PARAMS(RAD_RANGE("M", 1, mf), RAD_INT("n", g.n_embd),
                                   RAD_INT("top_k", c.top_k), RAD_INT("world_size", g.world),
                                   RAD_STR("dtype", g.dtype),
                                   RAD_STR("act", gfold && !c.shared_ungated ? "sigmoid" : "none")),
                        RAD_NOWEIGHTS);
        if (op_gar) {
            RAD_ARCH_TRY(rad_op_reads (b, op_gar, grd, gfold ? 6 : 4));
            RAD_ARCH_TRY(rad_op_writes(b, op_gar, gwr, 1));
            gar_rows = mf;
        }
    }
    /* The same collective for a caller that runs it beside other work (issue_ar, a pipelined
     * prefill): at `overlap` 1 it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && !c.no_reduce && ar_overlap > 0)
        op_ar_ov = rw(b, RAD_OP(b, "all_reduce",
                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                     RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                     RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                     RAD_INT("min_bytes", g.wire_min_bytes),
                                     RAD_INT("overlap", ar_overlap)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {w.h.x});

    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});

    /* Whether the shared arm may run on the second lane (shexp_lane): it is folded into the gather
     * (no separate combine), no calibration tap reads it, and each of its linears is one op over the
     * bf16 input (a GGUF or bf16 weight; an int8 one quantises the input into a buffer the routed
     * arm's lane could share). Its other buffers are rad_buf_concurrent above. Nothing is declared
     * for it: the same ops serve both lanes. */
    /* Qwen loop round 101 (lever SXL, shexp_lane_codes): or each linear one GEMM over a code pair written before the fork
     * (the block input's, by its producer) or by the arm itself into its concurrent planes: a gate_up that quantises
     * nothing (int8 with no op_q, or plain block fp8 over the producer's E4M3 pair) and a down whose op_q, if any, writes
     * w.sff's pair. The rotated / four-bit / MX / e8 forms write a copy of the block input of their own: refused. */
    const auto codes_gemm = [](const LinearFP8& L) {
        return L.op != 0 && !L.bf16 && !L.ggml && !L.e8 && !L.w4 && !L.paro && !L.paro5 && !L.mx && !L.m2x && !L.iqr;
    };
    const bool codes_ok = shexp_lane_codes && !sh_tw && codes_gemm(sh_gate_up) && !sh_gate_up.op_q && codes_gemm(sh_down);
    shexp_lane_ok = op_sgate != 0 && gfold && !op_combine && !c.calib &&
                    (((sh_gate_up.ggml || sh_gate_up.bf16) && (sh_down.ggml || sh_down.bf16) &&
                      !sh_gate_up.probed_i8 && !sh_down.probed_i8) ||
                     codes_ok);

    /* The layer as the prefetch sees it, indexed by model expert number (what the router ranks). */
    if (!c.sigmoid_router && !act_bf16() && c.n_expert_all > 0 && n_reg > 0) {
        const int64_t na = c.n_expert_all;
        xp_parts.assign((size_t)(na * 4), 0);
        xp_count_at.assign((size_t)na, -1);
        for (int64_t s = 0; s < n_reg; ++s) {
            const int64_t e = gx(reg[(size_t)s]);   /* lever EPS: the model expert at this place */
            if (e < 0 || e >= na) continue;
            xp_parts[(size_t)(e * 4 + 0)] = w_gu[(size_t)s];
            xp_parts[(size_t)(e * 4 + 1)] = w_gus[(size_t)s];
            xp_parts[(size_t)(e * 4 + 2)] = w_dn[(size_t)s];
            xp_parts[(size_t)(e * 4 + 3)] = w_dns[(size_t)s];
            xp_count_at[(size_t)e] = (int32_t)s;
        }
        xp.layer = layer;
        xp.router = w_router;
        xp.n_expert = na;
        xp.top_k = c.top_k;
        xp.n_parts = 4;
        xp.parts = xp_parts.data();
        xp.count_at = xp_count_at.data();
    }
    return RAD_OK;
}

/* ---- EXL3 experts (expert_exl3): the radiance-exl3 extension's whole-expert ops over this rank's experts.
 *
 * Every expert is whole on its rank (expert parallel, or one rank), so the ops run at their "tp1" geometry:
 * gate_up [2 n_ff, n_embd] and down [n_embd, n_ff] for every expert, in two parity tables (expert e at entry
 * e / 2 of class e % 2), as the extension's own architecture issues them at one rank. One run a plane --
 * gate_up's codes, suh, suh.1, svh; down's codes, suh, svh -- each declared as the even experts then the odd
 * ones, so a (plane, class) table is RAD_WTAB(run[q * ne / 2], ne / 2). gate_up reads the bf16 normed input
 * (one row per token), writes f16 h already rotated for down (h_rot 1, with down's suh run as its dn_suh
 * table), applies silu(gate) * up with the model's swiglu_limit (interface v8 `limit`); down reads h in the
 * scatter's order and writes the bf16 `edn` rows the gather sums. The prefill stager keys a layer on its first
 * declared expert op: gate_up, declared first.
 *
 * Expert tensor parallel (DeepSeek-V4.1's lever 1U-ETP, ds41-etp): with Config::ff_lo / ff_hi set and every expert on
 * every rank (n_expert == n_expert_all, more than one rank), each rank holds class q's slice [ff_lo[q], ff_hi[q]) of
 * every expert of that parity: gate_up's gate rows and the same up rows of it (RAD_SHARD_ROW over the two stacked
 * halves, with svh), down's K columns of it (RAD_SHARD_COL, with its suh); gate_up's suh / suh.1 and down's svh stay
 * whole. The core cuts the canonical planes on load (core/format/share.cpp: whole 128-column blocks fall on whole
 * bytes at every K, half-integer K's pair symbols too); the ops take the two classes' widths as N / N_odd (gate_up)
 * and K / K_odd (down), the form the decode, lever P and prefill rows all serve. h is the widest class's width. */
inline int MoeFP8::declare_exl3(RadBuilder* b, Names& nm, int l) {
    const int64_t ne = c.n_expert;
    const bool ep = c.n_expert != c.n_expert_all;
    const bool etp = c.ff_hi[0] > 0;
    if (c.ff_hi4[0] > 0 || (etp && (ep || g.world < 2)) || (!etp && !ep && g.world > 1)) {
        fprintf(stderr, "radiance: layer %d's EXL3 experts are served whole on their rank (expert parallel, or "
                        "one rank) or as a parity-class width slice of every expert on every rank (expert tensor "
                        "parallel); this configuration is neither\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (!prot.empty() || c.calib || c.expert_rot || c.expert_w4) {
        fprintf(stderr, "radiance: layer %d: EXL3 experts take no protected bf16 experts, calibration tap or "
                        "rotated/four-bit form\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (ne < 2 || ne % 2) {
        fprintf(stderr, "radiance: layer %d holds %lld EXL3 experts on this rank; the ops take two equal "
                        "parity tables\n", l, (long long)ne);
        return RAD_E_INVAL;
    }
    if (!x3_dtype[0] || !x3_dtype[1] || std::strcmp(x3_cb[0], x3_cb[1]) != 0) {
        fprintf(stderr, "radiance: layer %d's EXL3 experts: encodings unknown (no model behind the builder) or "
                        "gate_up and down in different codebooks\n", l);
        return RAD_E_DTYPE;
    }
    if (g.n_embd % EXL3_HAD || c.n_ff_exp % EXL3_HAD || (2 * c.n_ff_exp) % 256) return RAD_E_SHAPE;
    const int64_t half = ne / 2, D = g.n_embd, F = c.n_ff_exp;
    /* each class's width and (expert tensor parallel) its span in the model's intermediate columns */
    int64_t wq[2] = { F, F }, qlo[2] = { 0, 0 }, qhi[2] = { F, F };
    if (etp)
        for (int q = 0; q < 2; ++q) {
            qlo[q] = c.ff_lo[q];
            qhi[q] = c.ff_hi[q];
            wq[q] = qhi[q] - qlo[q];
            if (wq[q] <= 0 || wq[q] > F || wq[q] % EXL3_HAD || qlo[q] % EXL3_HAD || (2 * wq[q]) % 256 ||
                qlo[q] % x3_cpe[1] || qhi[q] % x3_cpe[1]) {
                fprintf(stderr, "radiance: layer %d's EXL3 expert slice [%lld, %lld) of class %d is not whole %d-column "
                                "blocks\n", l, (long long)qlo[q], (long long)qhi[q], q, (int)EXL3_HAD);
                return RAD_E_SHAPE;
            }
        }
    if (etp && std::max(wq[0], wq[1]) != F) {
        fprintf(stderr, "radiance: layer %d's EXL3 expert slices are %lld and %lld wide and the block's width is %lld\n", l,
                (long long)wq[0], (long long)wq[1], (long long)F);
        return RAD_E_INVAL;
    }
    static const char* const gu_role[4] = { "codes", "suh", "suh.1", "svh" };
    static const char* const dn_role[3] = { "codes", "suh", "svh" };
    for (int proj = 0; proj < 2; ++proj) {
        const int np = proj == 0 ? 4 : 3;
        const char* stem = proj == 0 ? "ffn_gate_up_exps" : "ffn_down_exps";
        for (int p = 0; p < np; ++p) {
            const char* role = proj == 0 ? gu_role[p] : dn_role[p];
            const bool codes = p == 0, per_row = std::strcmp(role, "svh") == 0, per_col = !codes && !per_row;
            std::vector<rad_weight>& run = proj == 0 ? x3_gu[p] : x3_dn[p];
            run.clear();
            run.reserve((size_t)ne);
            for (int q = 0; q < 2; ++q) {
                const int64_t R = proj == 0 ? 2 * wq[q] : D, C = proj == 0 ? D : wq[q];
                const int64_t rows = per_col ? 1 : R;
                const int64_t cols = per_row ? 1 : codes ? C / x3_cpe[proj] : C;
                /* expert tensor parallel: what this rank takes of the plane (gate_up: rows of both halves; down: K) */
                const bool cut = etp && (proj == 0 ? !per_col : !per_row);
                const int shard = !cut ? RAD_SHARD_NONE : proj == 0 ? RAD_SHARD_ROW : RAD_SHARD_COL;
                const int64_t parts[2] = { wq[q], wq[q] };
                const int64_t unit = proj == 1 && codes ? x3_cpe[proj] : 1;   /* down's codes: pair symbols at K x.5 */
                for (int64_t e = q; e < ne; e += 2) {
                    const long long ge = (long long)(c.expert_base + e);
                    const char* weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                    const rad_weight h =
                        decl_view(b, codes ? weight : nm.f("blk.%d.%s.%lld.%s", l, stem, ge, role),
                                  codes ? nullptr : weight, role, codes ? x3_cdt[proj] : (uint32_t)RAD_F16,
                                  {rows, cols}, RAD_ACCESS_CONDITIONAL, shard,
                                  grp_expert_slot(l, (int)e, proj), cut && proj == 0 ? parts : nullptr,
                                  cut && proj == 0 ? 2 : 0);
                    if (!h) return RAD_E_INVAL;
                    if (cut) RAD_ARCH_TRY(rad_weight_shard_span(b, h, qlo[q] / unit, qhi[q] / unit));
                    run.push_back(h);
                }
            }
        }
    }
    b_x3h = decl_b(b, nm.f("blk.%d.moe_exl3_h", l), RAD_F16, {c.rows * c.top_k, F});
    /* the weights in each op's table-operand order: class 0's tables, then class 1's */
    std::vector<rad_weight> tab;
    const auto tables = [&](bool gate_up) {
        tab.clear();
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < (gate_up ? 5 : 3); ++t) {
                const std::vector<rad_weight>& run = gate_up ? (t < 4 ? x3_gu[t] : x3_dn[1]) : x3_dn[t];
                for (int64_t i = 0; i < half; ++i) tab.push_back(run[(size_t)(q * half + i)]);
            }
    };
    tables(true);
    std::vector<RadParam> gp = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", 2 * wq[0]), RAD_INT("K", D),
                                 RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                 RAD_STR("dtype", x3_dtype[0]), RAD_STR("codebook", x3_cb[0]),
                                 RAD_INT("N_odd", 2 * wq[1]), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                                 RAD_INT("a_rot", 0) };
    if (c.swiglu_limit > 0) gp.push_back(RAD_F64("limit", c.swiglu_limit));
    /* Expert tensor parallel: interface v9's `bi` -- the decode band's gate_up takes one form at every token count. A slice
     * is narrow enough (640 columns: 5 blocks x 6 or 12 rows at 1 / 2 tokens) that exl3r4d's few-token rule would sum
     * those launches in split-K 2's order and larger ones in split-K 1's, so a decode row's bytes would depend on how
     * many tokens its step carries (measured: 9 of 20 probes at 8 concurrent differed from alone without it). The whole
     * expert never takes that form (18 blocks x 6 rows > the 64 units that fit), so expert parallel needs nothing. */
    if (etp) gp.push_back(RAD_INT("bi", 1));
    /* Lever XR (interface v10's `xring`, expert tensor parallel only): the MiB of ring the prefill form's scratch keeps
     * for copying host-pool experts' codes onto the card inside the launch (exl3r4d, fn4 exl3_xr). The same bytes are
     * read either way; absent, the op is today's. */
    if (etp && c.exl3_xring > 0) gp.push_back(RAD_INT("xring", c.exl3_xring));
    op_gu = rw(b, rad_decl_op(b, "moe_exl3_gate_up", gp.data(), (int)gp.size(), tab.data(), (int)tab.size()),
               {w.h.x, w.sorted, w.eoff}, {b_x3h});
    /* Lever P (Config::exl3_dk_rows): the decode-band-bytes pair over 17 .. dk tokens, on the same tables and buffers.
     * Declared BETWEEN gate_up and down so the layer's expert units keep [gate_up, down] as their op span: the prefill
     * stager keys a layer on its first expert op (gate_up) and frees its copies behind its last (down), and a pass that
     * issues the dk pair (a decode step, never armed for staging) issues neither. A library that does not export the
     * names leaves both handles 0. */
    const int64_t dk = c.exl3_dk_probe ? c.exl3_dk_rows : std::min<int64_t>(c.exl3_dk_rows, c.rows);
    const bool dk_decl = dk > 16 && rad_op_declared(b, EXL3_OP_GATE_UP_DK) && rad_op_declared(b, EXL3_OP_DOWN_DK);
    if (dk_decl) {
        dk_asked = dk;
        std::vector<RadParam> gk = gp;
        gk[0] = RAD_RANGE("M", 17, dk);
        op_gu_dk = rad_decl_op(b, EXL3_OP_GATE_UP_DK, gk.data(), (int)gk.size(), tab.data(), (int)tab.size());
        if (op_gu_dk) rw(b, op_gu_dk, {w.h.x, w.sorted, w.eoff}, {b_x3h});
    }
    tables(false);
    std::vector<RadParam> dp = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", D), RAD_INT("K", wq[0]),
                                 RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                 RAD_STR("dtype", x3_dtype[1]), RAD_STR("codebook", x3_cb[1]),
                                 RAD_INT("N_odd", D), RAD_INT("K_odd", wq[1]), RAD_INT("h_rot", 1) };
    if (dk_decl && op_gu_dk) {
        std::vector<RadParam> dq = dp;
        dq[0] = RAD_RANGE("M", 17, dk);
        op_dn_dk = rad_decl_op(b, EXL3_OP_DOWN_DK, dq.data(), (int)dq.size(), tab.data(), (int)tab.size());
        if (op_dn_dk) rw(b, op_dn_dk, {b_x3h, w.sorted, w.eoff}, {w.edn});
        if (op_dn_dk) dk_rows = c.exl3_dk_probe ? std::min<int64_t>(dk, c.rows) : dk;   /* a level never takes more than its rows */
    }
    op_dn = rw(b, rad_decl_op(b, "moe_exl3_down", dp.data(), (int)dp.size(), tab.data(), (int)tab.size()),
               {b_x3h, w.sorted, w.eoff}, {w.edn});
    if (!op_gu || !op_dn) return RAD_E_INVAL;
    if (etp)
        rad_note(b, "layer %d: EXL3 experts gate_up %s / down %s (%s), all %lld a rank as slices [%lld, %lld) even / [%lld, %lld) "
                    "odd of %lld (expert tensor parallel), swiglu limit %g", l, x3_dtype[0], x3_dtype[1], x3_cb[0],
                 (long long)ne, (long long)qlo[0], (long long)qhi[0], (long long)qlo[1], (long long)qhi[1],
                 (long long)c.n_ff_exp, c.swiglu_limit);
    else
        rad_note(b, "layer %d: EXL3 experts gate_up %s / down %s (%s), %lld a rank, swiglu limit %g", l,
                 x3_dtype[0], x3_dtype[1], x3_cb[0], (long long)ne, c.swiglu_limit);
    return RAD_OK;
}

/* ---- EXL3 experts (expert_exl3): the radiance-exl3 extension's whole-expert ops over this rank's experts.
 *
 * Every expert is whole on its rank (expert parallel, or one rank), so the ops run at their "tp1" geometry:
 * gate_up [2 n_ff, n_embd] and down [n_embd, n_ff] for every expert, in two parity tables (expert e at entry
 * e / 2 of class e % 2), as the extension's own architecture issues them at one rank. One run a plane --
 * gate_up's codes, suh, suh.1, svh; down's codes, suh, svh -- each declared as the even experts then the odd
 * ones, so a (plane, class) table is RAD_WTAB(run[0], (ne + 1) / 2) for class 0 and RAD_WTAB(run[(ne + 1) / 2], ne / 2)
 * for class 1 (an odd count -- expert parallel four with one expert kept bf16 -- makes class 0 the longer). gate_up reads the bf16 normed input
 * (one row per token), writes f16 h already rotated for down (h_rot 1, with down's suh run as its dn_suh
 * table), applies silu(gate) * up with the model's swiglu_limit (interface v8 `limit`); down reads h in the
 * scatter's order and writes the bf16 `edn` rows the gather sums. The prefill stager keys a layer on its first
 * declared expert op: gate_up, declared first. */
inline int MoeFP8::declare_exl3_q(RadBuilder* b, Names& nm, int l, const std::vector<int64_t>& reg) {
    /* The EXL3 tables hold the layer's EXL3 experts by place in the sort (`reg`): with experts kept plain bf16
     * (`prot`, sorted last), those take the protected GEMM pair below declare() as for any other format, over the
     * trailing offsets, and the EXL3 ops see n_reg experts. */
    const int64_t ne = (int64_t)reg.size();
    const bool ep = c.n_expert != c.n_expert_all;
    if (c.ff_hi[0] > 0 || c.ff_hi4[0] > 0 || (!ep && g.world > 1)) {
        fprintf(stderr, "radiance: layer %d's EXL3 experts are served whole on their rank (expert parallel, or "
                        "one rank); this configuration slices every expert\n", l);
        return RAD_E_UNSUPPORTED;
    }
    if (c.calib || c.expert_rot || c.expert_w4) {
        fprintf(stderr, "radiance: layer %d: EXL3 experts take no calibration tap or rotated/four-bit form\n", l);
        return RAD_E_UNSUPPORTED;
    }
    /* Two parity tables, class 0 (even places) the longer by one when the count is odd: the
     * extension sizes class c at ceil((ne - c) / 2) entries (exl3_class_entries) and reads expert e
     * at entry e / 2 of class e % 2. `run` holds the even places, then the odd ones. */
    if (ne < 1) {
        fprintf(stderr, "radiance: layer %d holds no EXL3 expert on this rank\n", l);
        return RAD_E_INVAL;
    }
    if (!x3_dtype[0] || !x3_dtype[1] || std::strcmp(x3_cb[0], x3_cb[1]) != 0) {
        fprintf(stderr, "radiance: layer %d's EXL3 experts: encodings unknown (no model behind the builder) or "
                        "gate_up and down in different codebooks\n", l);
        return RAD_E_DTYPE;
    }
    if (g.n_embd % EXL3_HAD || c.n_ff_exp % EXL3_HAD || (2 * c.n_ff_exp) % 256) return RAD_E_SHAPE;
    const int64_t n0 = (ne + 1) / 2, D = g.n_embd, F = c.n_ff_exp;   /* class 0's entries; class 1 has ne / 2 */
    static const char* const gu_role[4] = { "codes", "suh", "suh.1", "svh" };
    static const char* const dn_role[3] = { "codes", "suh", "svh" };
    for (int proj = 0; proj < 2; ++proj) {
        const int np = proj == 0 ? 4 : 3;
        const char* stem = proj == 0 ? "ffn_gate_up_exps" : "ffn_down_exps";
        const int64_t R = proj == 0 ? 2 * F : D, C = proj == 0 ? D : F;
        for (int p = 0; p < np; ++p) {
            const char* role = proj == 0 ? gu_role[p] : dn_role[p];
            const bool codes = p == 0, per_row = std::strcmp(role, "svh") == 0, per_col = !codes && !per_row;
            const int64_t rows = per_col ? 1 : R;
            const int64_t cols = per_row ? 1 : codes ? C / x3_cpe[proj] : C;
            std::vector<rad_weight>& run = proj == 0 ? x3_gu[p] : x3_dn[p];
            run.clear();
            run.reserve((size_t)ne);
            for (int q = 0; q < 2; ++q)
                for (int64_t i = q; i < ne; i += 2) {
                    const int64_t e = reg[(size_t)i];   /* place i in the sort; its unit is the place's slot */
                    const long long ge = (long long)gx(e);   /* lever EPS: the expert local index e holds */
                    const char* weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                    const rad_weight h =
                        decl_view(b, codes ? weight : nm.f("blk.%d.%s.%lld.%s", l, stem, ge, role),
                                  codes ? nullptr : weight, role, codes ? x3_cdt[proj] : (uint32_t)RAD_F16,
                                  {rows, cols}, RAD_ACCESS_CONDITIONAL, RAD_SHARD_NONE,
                                  grp_expert_slot(l, (int)i, proj));
                    if (!h) return RAD_E_INVAL;
                    run.push_back(h);
                }
        }
    }
    /* qfn-on-ds lever DRZ-K: this layer keeps its dead-row stores under exl3_drz 1 (RADIANCE_FN4_DRZ_KEEP) */
    bool drz_keep = false;
    if (const char* ke = fn4_drz_keep_env()) {
        if (std::strcmp(ke, "prot") == 0) {
            drz_keep = !prot.empty();   /* this rank's; then every expert of the layer, any rank's */
            const int64_t nall = c.n_expert_all > 0 ? c.n_expert_all : c.n_expert;
            for (int64_t ge = 0; !drz_keep && ge < nall; ++ge) {
                RadEncoding e0{}, e1{};
                drz_keep = weight_enc(b, nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l, (long long)ge), &e0) &&
                           weight_enc(b, nm.f("blk.%d.ffn_down_exps.%lld.weight", l, (long long)ge), &e1) &&
                           format_of(e0) == 3 && format_of(e1) == 3;
            }
        } else {
            drz_keep = fn4_drz_keep_listed(l);
        }
        if (drz_keep)
            rad_note(b, "layer %d: lever DRZ-K: its EXL3 ops keep their dead-row stores under exl3_drz 1 "
                        "(RADIANCE_FN4_DRZ_KEEP=%s)", l, ke);
    }
    b_x3h = decl_b(b, nm.f("blk.%d.moe_exl3_h", l), RAD_F16, {c.rows * c.top_k, F});
    /* fn4 v10: declared whatever the switch says, so it can flip between steps; gate_up writes it, down reads it, and
     * nothing between them does (the shared expert's ops have their own buffers). */
    b_x3map = decl_b(b, nm.f("blk.%d.moe_exl3_map", l), RAD_I32, {exl3_map_words(c.rows * c.top_k, ne)});
    /* the weights in each op's table-operand order: class 0's tables, then class 1's */
    std::vector<rad_weight> tab;
    const auto tables = [&](bool gate_up) {
        tab.clear();
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < (gate_up ? 5 : 3); ++t) {
                const std::vector<rad_weight>& run = gate_up ? (t < 4 ? x3_gu[t] : x3_dn[1]) : x3_dn[t];
                for (int64_t i = 0, b0 = q ? n0 : 0, n = q ? ne / 2 : n0; i < n; ++i)
                    tab.push_back(run[(size_t)(b0 + i)]);
            }
    };
    tables(true);
    std::vector<RadParam> gp = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", 2 * F), RAD_INT("K", D),
                                 RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                 RAD_STR("dtype", x3_dtype[0]), RAD_STR("codebook", x3_cb[0]),
                                 RAD_INT("N_odd", 2 * F), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                                 RAD_INT("a_rot", 0) };
    if (c.swiglu_limit > 0) gp.push_back(RAD_F64("limit", c.swiglu_limit));
    if (drz_keep) gp.push_back(RAD_INT("drz_keep", 1));
    op_gu = rw(b, rad_decl_op(b, "moe_exl3_gate_up", gp.data(), (int)gp.size(), tab.data(), (int)tab.size()),
               {w.h.x, w.sorted, w.eoff}, {b_x3h, b_x3map});
    tables(false);
    std::vector<RadParam> dp = { RAD_RANGE("M", 1, c.rows), RAD_INT("N", D), RAD_INT("K", F),
                                 RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                 RAD_STR("dtype", x3_dtype[1]), RAD_STR("codebook", x3_cb[1]),
                                 RAD_INT("N_odd", D), RAD_INT("K_odd", F), RAD_INT("h_rot", 1) };
    if (drz_keep) dp.push_back(RAD_INT("drz_keep", 1));
    op_dn = rw(b, rad_decl_op(b, "moe_exl3_down", dp.data(), (int)dp.size(), tab.data(), (int)tab.size()),
               {b_x3h, w.sorted, w.eoff, b_x3map}, {w.edn});
    if (!op_gu || !op_dn) return RAD_E_INVAL;
    /* fn4 E10: the decode chain as one op over EXL3_GD_MIN_ROWS..16 tokens, when a row serves it, both projections
     * share a dtype and there is no swiglu limit (the fused op takes none). Its tables: each class's gate_up five, then
     * down's codes and svh (exl3_positions(EXL3_GU_DN)). */
    x3gd_hi16 = c.rows < 16 ? c.rows : 16;
    x3gd_hi = c.rows < fn4_x3gd_hi_env() ? c.rows : fn4_x3gd_hi_env();
    if (x3gd_hi >= EXL3_GD_MIN_ROWS && rad_op_declared(b, EXL3_OP_GU_DN) && std::strcmp(x3_dtype[0], x3_dtype[1]) == 0 &&
        !(c.swiglu_limit > 0)) {
        tab.clear();
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < 7; ++t) {
                const std::vector<rad_weight>& run = t < 4 ? x3_gu[t] : t == 4 ? x3_dn[1] : t == 5 ? x3_dn[0] : x3_dn[2];
                for (int64_t i = 0, b0 = q ? n0 : 0, n = q ? ne / 2 : n0; i < n; ++i) tab.push_back(run[(size_t)(b0 + i)]);
            }
        std::vector<RadParam> gdp = { RAD_RANGE("M", EXL3_GD_MIN_ROWS, x3gd_hi), RAD_INT("N", 2 * F), RAD_INT("K", D),
                                      RAD_INT("n_expert", ne), RAD_INT("top_k", c.top_k),
                                      RAD_STR("dtype", x3_dtype[0]), RAD_STR("codebook", x3_cb[0]),
                                      RAD_INT("N_odd", 2 * F), RAD_INT("K_odd", D) };
        if (drz_keep) gdp.push_back(RAD_INT("drz_keep", 1));
        op_x3gd = rw(b, rad_decl_op(b, EXL3_OP_GU_DN, gdp.data(), (int)gdp.size(), tab.data(), (int)tab.size()),
                     {w.h.x, w.sorted, w.eoff}, {w.edn});
    }
    if (!op_x3gd) x3gd_hi = x3gd_hi16 = 0;
    else if (x3gd_hi > 16)
        rad_note(b, "layer %d: lever X3GD: the fused EXL3 decode chain declared over %d..%lld rows (RADIANCE_FN4_X3GD_HI)", l,
                 (int)EXL3_GD_MIN_ROWS, (long long)x3gd_hi);
    rad_note(b, "layer %d: EXL3 experts gate_up %s / down %s (%s), %lld a rank (%zu more kept plain bf16), swiglu "
                "limit %g", l, x3_dtype[0], x3_dtype[1], x3_cb[0], (long long)ne, prot.size(), c.swiglu_limit);
    return RAD_OK;
}

/* One EXL3 op over this rank's tables, each operand where exl3_positions() puts it. */
inline void MoeFP8::issue_exl3(RadCtx* c_, rad_op op_h, int op, int64_t rows, RadOperand in,
                               RadOperand out, int64_t r0) const {
    const Exl3Positions& at = *exl3_positions(op);
    static const int slot_gu[5] = { EXL3_P_CODES, EXL3_P_SUH, EXL3_P_SUH1, EXL3_P_SVH, EXL3_P_DN_SUH };
    static const int slot_dn[3] = { EXL3_P_CODES, EXL3_P_SUH, EXL3_P_SVH };
    static const int slot_gd[7] = { EXL3_P_CODES, EXL3_P_SUH, EXL3_P_SUH1, EXL3_P_SVH, EXL3_P_DN_SUH, EXL3_P_DN_CODES,
                                    EXL3_P_DN_SVH };
    const bool gate_up = op == EXL3_GATE_UP, gd = op == EXL3_GU_DN;
    const int64_t ne = n_reg, n0 = (ne + 1) / 2, k = c.top_k;   /* the EXL3 experts (protected ones after them) */
    RadOperand opd[24];
    for (RadOperand& o : opd) o = RAD_NONE;
    opd[at.x] = in;
    opd[at.sorted] = brows(w.sorted, rows * k);
    opd[at.offset] = brows(w.eoff, ne + 1);
    opd[at.y] = out;
    if (at.map >= 0 && b_x3map && fn4_exl3_map_flag().load(std::memory_order_relaxed))   /* fn4 v10 */
        opd[at.map] = brows(b_x3map, exl3_map_words(rows * k, ne));
    for (int q = 0; q < 2; ++q)
        for (int t = 0; t < (gd ? 7 : gate_up ? 5 : 3); ++t) {
            const std::vector<rad_weight>& run = gd ? (t < 4 ? x3_gu[t] : t == 4 ? x3_dn[1] : t == 5 ? x3_dn[0] : x3_dn[2])
                                               : gate_up ? (t < 4 ? x3_gu[t] : x3_dn[1]) : x3_dn[t];
            /* class 0: the even places (n0 entries), class 1: the odd ones after them (ne / 2) */
            opd[at.plane[q][gd ? slot_gd[t] : gate_up ? slot_gu[t] : slot_dn[t]]] =
                RAD_WTAB(run[(size_t)(q ? n0 : 0)], q ? ne / 2 : n0);
        }
    /* fn4 BI-dual (v12): the pass's rows of the step's bands, or the operand left off (the trailing optional) */
    int n_opd = at.n_opd;
    if (at.band >= 0) {
        if (x3band && r0 >= 0) opd[at.band] = brow_slice(x3band, r0, rows, 1);
        else n_opd = at.band;
    }
    /* qfn-on-ds: a block declared in the DeepSeek line's form (Config::exl3_v12 0) never declares the shared map, and its
     * exl3r4d exports the pre-v10 operand lists (gate_up 14, down 10, down_mod4 16): the trailing map / band slots are left
     * off, which is exactly the operand list that line issued before the merge. */
    if (!b_x3map && at.map >= 0 && n_opd > at.map) n_opd = at.map;
    rad_issue(c_, op_h, opd, n_opd, rows);
}

/* The shared arm's first stage: its one-column gate and its gate_up over the normed input. Its
 * buffers are step-tall, so the pass offset applies as in an MlpFP8 slice. */
inline void MoeFP8::shared_up(RadCtx* c_, int64_t T, int64_t r0, int64_t rows,
                              bool gate_done) const {
    const bool tw = sh_tw && twin_now && twin_now();   /* tp8 loop P30t */
    /* `gate_done`: the fused router already wrote this pass's gate. A separate FP32 combine
     * reads no ones plane. At TP1 an ungated folded gather does, unless the caller prepared the
     * whole step's ones plane once (shared_one_external). */
    if (!gate_done && c.shared_ungated) {
        const bool external = c.shared_one_external &&
                              (!sone_live || sone_live->load(std::memory_order_relaxed) > 0);
        if (gfold && !external)
            RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.sgate, r0, rows, 1));
    } else if (!gate_done) {
        RAD_ISSUE_N(c_, op_sgate, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_sgate),
                    brow_slice(w.sgate, r0, rows, 1));
    }
    (tw ? sh_gate_up_tw : sh_gate_up).step(c_, w.h, w.sgu, T, r0, rows);
}

/* One pass of at most `c.rows` tokens. Every op is per row (norm and quantiser within a row,
 * router and top-k per row, per-sorted-row GEMM accumulation, the gather per token), so a pass
 * computes exactly its rows.
 *
 * The expert buffers are addressed from zero, not `r0`: they are a pass tall and `sorted_tok` is
 * pass-relative. Only step-tall operands (residual stream, normed input) carry the offset. */
inline bool MoeFP8::route_rows(RadCtx* c_, int64_t pass_rows, int64_t r0, int64_t rows) const {
    /* fn4 SP-route: why a call refuses, printed once a reason (rank 0) */
    const char* why = !op_router ? "no separate router op" : c.sigmoid_router ? "sigmoid router" : rows <= 0 ? "no rows"
                    : !ext_in ? "the block norms its own input" : (op_sigmoid_scatter && pass_rows <= sigmoid_scatter_rows) ? "fused sigmoid scatter"
                    : (op_router_fused && pass_rows <= router_fused_now()) ? "fused router at this height"
                    : (xp_next && xp_next->xp.n_parts > 0) ? "expert prefetch reads the router input" : nullptr;
    static std::atomic<int> said{0};
    if (why) {
        if (g.rank == 0 && !(said.fetch_or(1) & 1))
            fprintf(stderr, "radiance: fn4 SP-route: not taken (layer %d, %lld rows): %s\n", layer, (long long)pass_rows, why);
        return false;
    }
    if (g.rank == 0 && !(said.fetch_or(2) & 2))
        fprintf(stderr, "radiance: fn4 SP-route: taken (layer %d, a pass of %lld rows, this rank's rows %lld..%lld)\n", layer,
                (long long)pass_rows, (long long)r0, (long long)(r0 + rows));
    RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                brow_slice(w.logits, r0, rows, c.n_expert_all));
    return true;
}

inline void MoeFP8::pass(RadCtx* c_, int64_t T, int64_t r0, int64_t rows, bool own_ar,
                          const Beside* beside, bool dk, bool projected, bool piece, bool routed) const {
    /* lever P: the decode-band-bytes ops only where they are declared for this many rows */
    const bool xdk = dk && c.expert_exl3 && dk_takes(rows);
    /* `ne` is this rank's expert count, `ne_all` the model's: logits and top-k are model-wide,
     * everything after the scatter is this rank's slice. */
    const int64_t ne = c.n_expert, ne_all = c.n_expert_all, k = c.top_k;
    const bool shared = op_sgate != 0;
    /* The fused router when it resolved and the pass fits: router, topk + scatter and (with
     * `router_fused_gate`) the shared gate in one launch. Otherwise the separate ops. */
    /* rows with the second correction bias this step (Vl): the separate router ops, so the picks can be fixed before
     * the sort */
    const bool vlp = vl.select && vl_n > 0 && vl_rows && c.sigmoid_router;
    const bool rfused = op_router_fused && rows <= router_fused_now();   /* fn4 BI wide bit 4: up to 128 rows */
    const bool sfused = !vlp && op_sigmoid_scatter && rows <= sigmoid_scatter_rows;
    /* lever FUSE-R (rfuse_live): 2 = the projection, the selection and the sort in one launch where the pass fits it (and
     * the projection is not column-split), else 1 = the selection and the sort in one; the separate ops otherwise */
    const int rfl = rfuse_live && !rfused && !sfused && !vlp ? rfuse_live->load(std::memory_order_relaxed) : 0;
    const bool rgsf = rfl >= 2 && op_rgs_fused && rows <= rgs_fused_rows && !glm_router.split.takes(rows);
    const bool rsf = !rgsf && rfl >= 1 && op_rs_fused && rows <= rs_fused_rows;
    const bool gate_done = (rfused && router_fused_gate) || (sfused && sigmoid_scatter_gate);
    /* The shared arm on the second lane (shexp_lane): 1 = a decode or verify step of one pass; 2 (lever F4P, ds41-pf2) =
     * a prefill-height pass of one segment (more than kMoeShexpLaneRows rows, all of the step's), where the arm runs
     * beside the router, the sort and the routed experts instead of after each routed stage (a live prefill pass is not
     * recorded, so nothing overlaps them there today). Same ops, same operands, joined in front of the gather as at 1. */
    const int sl_w = shexp_lane ? shexp_lane->load(std::memory_order_relaxed) : 0;
    const int sl_v = sl_w & 3;   /* tp8 loop D42: bit 2 is SDF (kMoeSdfBit), not a lane form */
    /* tp8 loop P30t: a twin pass's shared arm stays on lane 0 (its int8 quantiser writes the block input's pair) */
    const bool sh_twin = shared && sh_tw && twin_now && twin_now();
    /* Qwen loop round 101: lane form 1's and SAF's row cap (shexp_lane_rows; 0 = kMoeShexpLaneRows, the DS line's 64) */
    const int64_t sl_cap = shexp_lane_rows > 0 ? shexp_lane_rows : kMoeShexpLaneRows;
    const bool want_lane1 = shared && shexp_lane_ok && shexp_lane && ((r0 == 0 && rows == T) || (piece && sl_v == 2)) &&
                            ((sl_v == 1 && T <= sl_cap) || (sl_v == 2 && T > kMoeShexpLaneRows)) && !sh_twin;
    /* DECODE probe DLA (pf_hide 64 / 128; see fn4_dlaprobe_flag): the gather / the shared gated quant 1 + kDlaProbeExtra
     * times, the same bytes */
    const int dla = T <= kDlaProbeRows ? fn4_dlaprobe_flag().load(std::memory_order_relaxed) : 0;
    if (dla) {   /* said once a process (a card run reads that the POST reached the serving plugin) */
        static std::atomic<int> said{0};
        if (!said.exchange(1))
            fprintf(stderr, "radiance: MoE: DECODE probe DLA (pf_hide bits 64 / 128 = %d): a %lld-row pass issues %s%s%s %d times a "
                            "layer, the same bytes (measurement only)\n", dla, (long long) T, (dla & 1) ? "the gather" : "",
                    dla == 3 ? " and " : "", (dla & 2) ? "the shared gated quant" : "", 1 + kDlaProbeExtra);
    }
    const auto gq_sh_step = [&] {
        for (int rep = 0; rep < ((dla & 2) ? 1 + kDlaProbeExtra : 1); ++rep) gq_sh.step(c_, w.sgu, T, r0, rows);
    };

    if (!ext_in) nq_h.step(c_, T, r0, rows);

    /* Lane 1, behind everything lane 0 has issued (the normed input is written): the whole shared
     * arm -- its gate (unless the fused selection writes it, on lane 0 ahead of the gather), gate_up,
     * the activation, down -- beside the router, the sort and the routed experts. Lane 0 joins it
     * back in front of the gather, which reads `sout` and `sgate` as before. The join-then-switch
     * order is GdnFP8's a|b lane; a lane that cannot be had leaves the arm on lane 0, as before. */
    const bool lane1 = want_lane1 && rad_lane_join(c_, 0, 1) == RAD_OK && rad_lane(c_, 1) == RAD_OK;
    /* Fold e (Config::shared_swfold, switched by swfold_live): the activation and the down as op_swfold, at the
     * down's point; nothing at the activation's. */
    const bool swf = shared && op_swfold && swfold_live && swfold_live->load(std::memory_order_relaxed) > 0 && !sh_twin;
    const auto sh_fold = [&] {
        RAD_ISSUE_N(c_, op_swfold, rows, brow_slice(w.sgu, r0, rows, 2 * gq_sh.n), RAD_W(sh_down.w),
                    brow_slice(w.sff.x, r0, rows, gq_sh.n), brow_slice(w.sout, r0, rows, sh_down.N));
    };
    /* Qwen loop round 101 lever SAF (kMoeSafBit): the arm on lane 0 issued whole right here, ahead of the router, the sort
     * and the routed experts, at a pass of at most sl_cap rows; the same ops over the same operands (the arm's buffers are
     * rad_buf_concurrent, see declare), only their queue order */
    const bool saf = shared && !lane1 && (sl_w & kMoeSafBit) && T <= sl_cap && !sh_twin;
    if (lane1) {
        shared_up(c_, T, r0, rows, gate_done);
        if (swf) {
            sh_fold();
        } else {
            gq_sh_step();
            sh_down.step(c_, w.sff, w.sout, T, r0, rows);
        }
        rad_lane(c_, 0);
    } else if (saf) {
        shared_up(c_, T, r0, rows, gate_done);
        if (swf) {
            sh_fold();
        } else {
            gq_sh_step();
            sh_down.step(c_, w.sff, w.sout, T, r0, rows);
        }
    }
    if ((lane1 && sl_v == 1 && shexp_lane_codes) || saf) {   /* said once a process (rank 0) a form, so a card run reads it took */
        static std::atomic<int> said{0};
        const int bit = lane1 ? 1 : 2;
        if (g.rank == 0 && !(said.fetch_or(bit) & bit))
            fprintf(stderr, "radiance: MoE: lever %s: the shared arm %s at a %lld-row pass (layer %d; cap %lld rows; the same "
                            "ops over the same operands)\n", lane1 ? "SXL (moe_sdf bit 2)" : "SAF (moe_sdf bit 4)",
                    lane1 ? "on the second lane beside the router and the routed experts, joined back before the gather"
                          : "issued ahead of the router on lane 0",
                    (long long)T, layer, (long long)sl_cap);
    }

    /* The shared arm is interleaved with the routed arm on the same queue. It reads the same
     * input and writes nothing the routed arm touches before the gather, so each of its stages
     * (gate + gate_up, quantiser, down) is issued right behind the matching routed stage. A
     * recorded pass leaves each such pair unordered (Ctx::haz_mark), so they overlap without a
     * second queue's fork/join cost. The arm's buffers are excluded from sharing (see declare), so
     * issuing them ahead of their declared position is safe. */

    /* The routed arm. */
    /* Predict the next routed layer's experts from this router's input, on the compute stream
     * (rad_expert_prefetch). A failure only loses the prediction. */
    if (xp_next && xp_next->xp.n_parts > 0)
        (void)rad_expert_prefetch(c_, &xp_next->xp, w.h.x, r0, rows, g.n_embd);
    /* Bind the block's own ecnt buffer, never the core's raw routing row: a raw-pointer operand
     * does not survive the step tape's replay (the decode path re-issues ops from the tape), so
     * the histogram the kernel writes there never lands, and a consumer reading the reported
     * counts -- the file stager, at the layer's trigger -- sees zeros and skips every expert's
     * weights. The declared buffer is stable across record and replay, and route_report hands
     * the same buffer on, so the stager's stream-ordered read sees this pass's counts. */
    const RadOperand ecnt = brows(w.ecnt, ne);
    /* fn4 F2a switchable: the inverse twins this issue (all of them, or none) */
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    if (rgsf) {
        RAD_ISSUE_N(c_, op_rgs_fused, rows, brow_slice(glm_router.w.input, r0, rows, glm_router.g.n_embd),
                    RAD_W(glm_router.projection), RAD_W(glm_router.correction),
                    brow_slice(w.logits, r0, rows, ne_all), brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k), brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
        if (rf_count && g.rank == 0) rf_count[1].fetch_add(1, std::memory_order_relaxed);
    } else if (rsf) {
        if (!projected) glm_router.project(c_, r0, rows, r0);
        RAD_ISSUE_N(c_, op_rs_fused, rows, brow_slice(w.logits, r0, rows, ne_all),
                    RAD_W(glm_router.correction), brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k), brows(w.sorted, rows * k),
                    brows(w.eoff, ne + 1), ecnt, RAD_NONE,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
        if (rf_count && g.rank == 0) rf_count[0].fetch_add(1, std::memory_order_relaxed);
    } else if (sfused) {
        if (!projected) glm_router.project(c_, r0, rows, r0);
        RAD_ISSUE_N(c_, op_sigmoid_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    RAD_W(glm_router.correction), brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k), brows(w.sorted, rows * k),
                    brows(w.eoff, ne + 1), ecnt,
                    sigmoid_scatter_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);
    } else if (c.sigmoid_router) {
        if (projected) glm_router.select(c_, rows, r0);
        else           glm_router.step(c_, r0, rows, r0);
    } else if (rfused && (router_fused_inv || inv_now))
        RAD_ISSUE_N(c_, inv_now ? op_router_fused_inv2 : op_router_fused, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_W(w_router), router_fused_gate ? RAD_W(w_sgate) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    router_fused_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    brows(w.inv, rows * k));
    else if (rfused)
        RAD_ISSUE_N(c_, op_router_fused, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_W(w_router), router_fused_gate ? RAD_W(w_sgate) : RAD_NONE,
                    brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                    router_fused_gate ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE);
    else if (!routed)   /* fn4 SP-route: the caller issued the GEMM on every rank's quarter and gathered the logits */
        RAD_ISSUE_N(c_, op_router, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_W(w_router),
                    brow_slice(w.logits, r0, rows, ne_all));
    /* topk + scatter fused, or the pair. In the fused op `w.ids` is an output. */
    if (rfused || sfused || rgsf || rsf) {
        /* the fused router wrote all five */
    } else if (op_topk_scatter && rows <= topk_scatter_rows && !scatter_inv && !inv_now) {   /* fn4: it writes no inverse */
        RAD_ISSUE_N(c_, op_topk_scatter, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    } else {
        if (!c.sigmoid_router)
        RAD_ISSUE_N(c_, op_topk, rows, brow_slice(w.logits, r0, rows, ne_all),
                    brow_slice(w.ids, r0, rows, k), brow_slice(w.ew, r0, rows, k));
        if (vlp) vl_fix(c_, T, r0, rows);
        if (scatter_inv || inv_now)
            RAD_ISSUE_N(c_, inv_now ? op_scatter_inv2 : op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt,
                        brows(w.inv, rows * k));
        else
            RAD_ISSUE_N(c_, op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1), ecnt);
    }

    /* The file stager reads this layer at the first expert-weight issue, below. It uses the
     * pointer the last route_report named. That report used to run after every pass, so the
     * first visit of each layer had no pointer and read every expert. Report now, after the
     * router and scatter are issued and before those weights are issued. The stager's copy is
     * ordered behind the router on this stream, so it reads this pass. The report at the end of
     * the step still samples the last pass for the heat engine. */
    if (r0 == 0) route_report(c_);

    /* The rotated quantisation of the input, when the experts are rotated and the caller did not
     * write it. Unrotated, the GEMM reads `h`'s pair. */
    const bool rot = c.expert_rot != 0;
    if (op_hq)
        RAD_ISSUE_N(c_, op_hq, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.hr.q, r0, rows, g.n_embd),
                    brow_slice(w.hr.s, r0, rows, g.n_embd / RAD_FP8_BLOCK));

    /* The grouped GEMMs. Each table is the first handle of its run and its length; runs are
     * contiguous (see declare), so `w_gu[q] + i` is expert 2 * i + q, or 4 * i + q at four
     * classes, where class q holds ceil((n_reg - q) / 4). */
    const int64_t n4[4] = { (n_reg + 3) / 4, (n_reg + 2) / 4, (n_reg + 1) / 4, n_reg / 4 };
    /* Apply the previous layer's prefetch prediction: substitute the copied experts into the
     * tables. */
    (void)rad_expert_prefetch_step(c_, layer);
    /* MXF ENGINE hand-over 3: chain mode for a pass of <= Config::expert_mxf_chain routed rows (no XO on this block) */
    const bool mxf_chain_now = mxf && c.expert_mxf_chain > 0 && rows * k <= c.expert_mxf_chain;
    if (c.expert_iqr && op_aq)
        RAD_ISSUE_N(c_, op_aq, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(iqr_a.q8, r0, rows, g.n_embd),
                    brow_slice(iqr_a.s8, r0, rows, g.n_embd / RAD_FP8_BLOCK));
    /* Digest 17.12. items 5 + 7: the fused gate_up + gated quantiser (moe_gemm_iqr_gq) was to serve
     * this pass's routed arm where it was declared and the run reaches the tile form (64 sorted
     * rows), in place of the gate_up op and the gated quantiser below. It stays OFF for now: its
     * block owns 16 sorted rows while the pair it replaces owns 64, so per sorted row it re-decodes
     * each expert weight four times as often as the pair. The only timing measured (the card run
     * that motivated the fix) came from the pre-fix kernel, whose dead grp>=1 waves read a quarter
     * of those weights, so it was not a fair before/after. The engine keeps the pair until a card
     * measurement at full work shows the fused total below the pair total; then set this true (and
     * the structural 64-row tile the review names would remove the gap in the first place). */
    constexpr bool kIqrGqFused = false;
    const bool gq_fused = kIqrGqFused && c.expert_iqr && op_gu_gq && rows * k >= 64;
    /* fn4 E10: the decode band's fused chain, in place of the split gate_up here and down below */
    const bool x3gd = c.expert_exl3 && op_x3gd && rows >= EXL3_GD_MIN_ROWS &&
                      (rows <= x3gd_hi16 || (rows <= x3gd_hi && step_qmax <= 16)) &&
                      fn4_exl3_gd_flag().load(std::memory_order_relaxed);
    /* fn4 PF probe X3P (sp_route bit 128): a prefill-height pass's EXL3 experts twice (the same bytes) */
    const int x3rep = c.expert_exl3 && rows >= kX3ProbeRows && fn4_x3probe_flag().load(std::memory_order_relaxed) ? 2 : 1;
    if (x3gd)
        issue_exl3(c_, op_x3gd, EXL3_GU_DN, rows, brow_slice(w.h.x, r0, rows, g.n_embd), brows(w.edn, rows * k));
    else if (c.expert_exl3)
        for (int rep = 0; rep < x3rep; ++rep)
            issue_exl3(c_, xdk ? op_gu_dk : op_gu, EXL3_GATE_UP, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                       brows(b_x3h, rows * k));
    else if (c.expert_iqr) {
        if (gq_fused)
            RAD_ISSUE_N(c_, op_gu_gq, rows, brow_slice(iqr_a.q8, r0, rows, g.n_embd),
                        brow_slice(iqr_a.s8, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                        RAD_WTAB(w_gu[0], ne), RAD_WTAB(w_gus[0], ne),
                        brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                        brows(iqr_d.q8, rows * k), brows(iqr_d.s8, rows * k));
        else
        RAD_ISSUE_N(c_, op_gu, rows, brow_slice(iqr_a.q8, r0, rows, g.n_embd),
                    brow_slice(iqr_a.s8, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], ne), RAD_WTAB(w_gus[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                    brows(w.egu, rows * k));
    }
    else if (act_bf16())
        RAD_ISSUE_N(c_, op_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_gu[0], ne), brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                    brows(w.egu, rows * k));
    else if (ncls == 4)
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, r0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], n4[0]), RAD_WTAB(w_gus[0], n4[0]),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n4[1]), RAD_WTAB(w_gus[1], n4[1]),
                    RAD_WTAB(w_gu[2], n4[2]), RAD_WTAB(w_gus[2], n4[2]),
                    RAD_WTAB(w_gu[3], n4[3]), RAD_WTAB(w_gus[3], n4[3]),
                    brows(w.egu, rows * k));
    else if (mx_own) {   /* Config::expert_mx_a8 in a bf16 trunk: the block's own E4M3 pair */
        if (mxf_chain_now)
            ;   /* MXF ENGINE chain mode: the quantiser and the work list run inside moe_mxf_down's one launch */
        else if (mxf)   /* MXF ENGINE: the same pair + this pass's work list (after the router's offsets) */
            RAD_ISSUE_N(c_, op_mxq, rows, brow_slice(w.h.x, r0, rows, g.n_embd), brows(w.eoff, n_reg + 1),
                        brow_slice(mx_a.q, r0, rows, g.n_embd),
                        brow_slice(mx_a.s, r0, rows, g.n_embd / RAD_FP8_BLOCK), RAD_B(mxf_items));
        else
        RAD_ISSUE_N(c_, op_mxq, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(mx_a.q, r0, rows, g.n_embd),
                    brow_slice(mx_a.s, r0, rows, g.n_embd / RAD_FP8_BLOCK));
        if (mxf)   /* MXF ENGINE: the fused gate_up writes the down's E4M3 pair (qwen-amd 30.11.: an odd count's even table is
                    * (n_reg + 1) / 2 long, the declare's run; the same lengths as before at an even count) */
            RAD_ISSUE_N(c_, op_gu, rows,
                        brow_slice(mx_a.q, r0, rows, g.n_embd),
                        brow_slice(mx_a.s, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                        RAD_WTAB(w_gu[0], (n_reg + 1) / 2), RAD_WTAB(w_gus[0], (n_reg + 1) / 2),
                        brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                        RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                        RAD_B(mxf_items), brows(mx_d.q, rows * k), brows(mx_d.s, rows * k),
                        mxf_chain_now ? brow_slice(w.h.x, r0, rows, g.n_embd) : RAD_NONE);
        else
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(mx_a.q, r0, rows, g.n_embd),
                    brow_slice(mx_a.s, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], n_reg / 2), RAD_WTAB(w_gus[0], n_reg / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                    brows(w.egu, rows * k));
    } else
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, r0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, r0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], n_reg / 2), RAD_WTAB(w_gus[0], n_reg / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                    brows(w.egu, rows * k));
    if (shared && !lane1 && !saf) shared_up(c_, T, r0, rows, gate_done);
    if (beside && beside->fn && r0 == 0) beside->fn(c_, beside->arg);
    if (gq_fused) {
        /* The gated quantiser ran inside the gate_up launch (moe_gemm_iqr_gq wrote iqr_d's pair). */
    } else if (c.expert_iqr)
        gq_iqr.step(c_, w.egu, rows * k, 0, rows * k);
    else if (!c.expert_exl3 && !mxf)   /* EXL3: inside gate_up; MXF: inside its gate_up */
        gq_exp.step(c_, w.egu, rows * k, 0, rows * k);
    if (shared && !lane1 && !saf && !swf) gq_sh_step();
    /* The shared arm's down: after the routed down and the protected experts (as before), or with SDF right here
     * (tp8 loop D42, kMoeSdfBit: a decode-height pass, the arm on lane 0) */
    const auto sh_down_issue = [&] {
        if (swf) sh_fold();
        else if (sh_twin) sh_down_tw.step(c_, sff_tw, w.sout, T, r0, rows);   /* tp8 loop P30t */
        else sh_down.step(c_, w.sff, w.sout, T, r0, rows);
    };
    const bool sdf = shared && !lane1 && !saf && (sl_w & kMoeSdfBit) && T <= (sdf_rows > 0 ? sdf_rows : kMoeShexpLaneRows);
    if (sdf) sh_down_issue();
    /* fn4 E10 fix (156, 10.11.): with the fused chain the down projection is already done -- before this, x3gd fell
     * through to the fp8 two-class branch and issued the EXL3 down handle with that branch's 9 operands (schema 11) */
    if (x3gd) {
        /* moe_exl3_gate_up_down wrote edn */
    } else if (c.expert_exl3)
        for (int rep = 0; rep < x3rep; ++rep)
            issue_exl3(c_, xdk ? op_dn_dk : op_dn, EXL3_DOWN, rows, brows(b_x3h, rows * k), brows(w.edn, rows * k), r0);
    else if (c.expert_iqr)
        RAD_ISSUE_N(c_, op_dn, rows, brows(iqr_d.q8, rows * k), brows(iqr_d.s8, rows * k),
                    RAD_WTAB(w_dn[0], ne), RAD_WTAB(w_dns[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), brows(w.edn, rows * k));
    else if (act_bf16())
        RAD_ISSUE_N(c_, op_dn, rows, brows(w.eff.x, rows * k), RAD_WTAB(w_dn[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), brows(w.edn, rows * k));
    else if (ncls == 4)
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    RAD_WTAB(w_dn[0], n4[0]), RAD_WTAB(w_dns[0], n4[0]),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n4[1]), RAD_WTAB(w_dns[1], n4[1]),
                    RAD_WTAB(w_dn[2], n4[2]), RAD_WTAB(w_dns[2], n4[2]),
                    RAD_WTAB(w_dn[3], n4[3]), RAD_WTAB(w_dns[3], n4[3]),
                    brows(w.edn, rows * k));
    else if (mxf)   /* MXF ENGINE (chain mode: the whole layer-chain from the gate_up's arguments, one launch at decode heights) */
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(mx_d.q, rows * k), brows(mx_d.s, rows * k),
                    RAD_WTAB(w_dn[0], (n_reg + 1) / 2), RAD_WTAB(w_dns[0], (n_reg + 1) / 2),   /* qwen-amd 30.11.: as gate_up's */
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n_reg / 2), RAD_WTAB(w_dns[1], n_reg / 2),
                    RAD_B(mxf_items), brows(w.edn, rows * k),
                    mxf_chain_now ? brow_slice(w.h.x, r0, rows, g.n_embd) : RAD_NONE);
    else
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(mx_own ? mx_d.q : w.eff.q, rows * k), brows(mx_own ? mx_d.s : w.eff.s, rows * k),
                    RAD_WTAB(w_dn[0], n_reg / 2), RAD_WTAB(w_dns[0], n_reg / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n_reg / 2), RAD_WTAB(w_dns[1], n_reg / 2),
                    brows(w.edn, rows * k));
    /* This layer's streamed experts are consumed; the next layer's copies may start. */
    (void)rad_expert_prefetch_mark(c_);
    /* The protected experts, over the trailing offsets: the quantised down GEMM zeroed their
     * sorted rows as past its live count, and this down GEMM writes them afterwards (ordered by
     * the shared `edn`). */
    if (op_pgu) {
        const int64_t np = (int64_t)prot.size();
        const RadOperand poff = brow_slice(w.eoff, n_reg, np + 1, 1);
        RAD_ISSUE_N(c_, op_pgu, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                    RAD_WTAB(w_pgu[0], np), brows(w.sorted, rows * k), poff,
                    brows(b_pgu, rows * k));
        gq_prot.step(c_, b_pgu, rows * k, 0, rows * k);
        RAD_ISSUE_N(c_, op_pdn, rows, brows(pff.x, rows * k), RAD_WTAB(w_pdn[0], np),
                    brows(w.sorted, rows * k), poff, brows(w.edn, rows * k));
    }
    if (shared && !lane1 && !saf && !sdf) sh_down_issue();
    /* The calibration tap reads the GEMMs' operands and writes nothing they touch, so it does not
     * change the model's output. */
    if (op_gram_gu && !calib_done) {
        if (calib_rows == 0) {
            /* The accumulators are arena memory, so zero them first. */
            rad_memset_async(rad_buf_ptr(c_, b_gram_gu), 0,
                             g.n_embd * g.n_embd * 4, rad_stream(c_));
            rad_memset_async(rad_buf_ptr(c_, b_gram_dn), 0,
                             c.n_ff_exp * c.n_ff_exp * 4, rad_stream(c_));
        }
        if (act_bf16()) {
            RAD_ISSUE_N(c_, op_gram_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE,
                        brows(b_gram_gu, g.n_embd));
            RAD_ISSUE_N(c_, op_gram_dn, rows * k, brows(w.eff.x, rows * k), RAD_NONE,
                        brows(b_gram_dn, c.n_ff_exp));
        } else if (c.expert_iqr) {
            RAD_ISSUE_N(c_, op_gram_gu, rows, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE,
                        brows(b_gram_gu, g.n_embd));
            RAD_ISSUE_N(c_, op_gram_dn, rows * k, brows(iqr_d.x, rows * k), RAD_NONE,
                        brows(b_gram_dn, c.n_ff_exp));
        } else {
        RAD_ISSUE_N(c_, op_gram_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, r0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, r0, rows,
                               g.n_embd / RAD_FP8_BLOCK),
                    brows(b_gram_gu, g.n_embd));
        RAD_ISSUE_N(c_, op_gram_dn, rows * k,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    brows(b_gram_dn, c.n_ff_exp));
        }
        if (op_gram_dne) calib_experts_pass(c_, rows * k);
        calib_rows += rows;
        if (calib_rows >= calib_target()) {
            const bool a = calib_write(c_, b_gram_gu, g.n_embd, calib_rows, gram_gu_stem,
                                       gram_domain);
            const bool bb = calib_write(c_, b_gram_dn, c.n_ff_exp, calib_rows * k,
                                        gram_dn_stem, gram_domain);
            const bool ce = !op_gram_dne ||
                            (!calib_dne_failed &&
                             calib_dne.write(gram_dn_stem, c.expert_base, gram_domain,
                                             rad_rank(c_)));
            /* Written: the host sums are done with (a layer's can be gigabytes). */
            calib_dne.acc = {};
            calib_dne.rows = {};
            calib_done = true;
            if (layer == 0)
                std::fprintf(stderr, "radiance: calibration wrote layer Hessians after %lld "
                                     "tokens to %s%s\n", calib_rows, calib_dir(),
                             (a && bb && ce) ? "" : ", with errors");
        }
    }

    /* The gather last, since with the fold it reads the shared arm (`sout`, `sgate`); it writes
     * the block's delta into `h.x`. With Config::gather_ar_rows a single-pass step this short
     * gathers and reduces in one kernel, byte for byte the two it replaces. */
    if (lane1) rad_lane_join(c_, 1, 0);
    if (beside && beside->before_ar && own_ar && r0 + rows == T && issues_ar(T, rows)) beside->before_ar(c_, beside->ar_arg);
    int64_t gar_lim = gar_rows;
    if (gar_live) {
        const int lv = gar_live->load(std::memory_order_relaxed);
        if (lv >= 0 && lv < gar_lim) gar_lim = lv;
    }
    const bool gar = op_gar && own_ar && r0 == 0 && rows == T && T <= gar_lim && !op_combine &&
                     issues_ar(T, rows) && !gather_taken(g, T, gather_out_rows, gather_out_rows6);
    if (gar)
        RAD_ISSUE_N(c_, op_gar, rows, brows(w.edn, rows * k), brow_slice(w.ew, r0, rows, k),
                    brows(w.sorted, rows * k),
                    gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                    gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    brow_slice(w.h.x, r0, rows, g.n_embd));
    else if (op_combine || !gather_taken(g, T, gather_out_rows, gather_out_rows6))
        for (int rep = 0; rep < ((dla & 1) ? 1 + kDlaProbeExtra : 1); ++rep)   /* DECODE probe DLA bit 1: the same gather again */
            RAD_ISSUE_N(c_, inv_now ? op_gather_inv2 : op_gather, rows, brows(w.edn, rows * k),
                        brow_slice(w.ew, r0, rows, k),
                        brows(gather_inv || inv_now ? w.inv : w.sorted, rows * k),
                        gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                        gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                        brow_slice(op_combine ? w.moe : w.h.x, r0, rows, g.n_embd));
    if (op_moe_ar)
        RAD_ISSUE_N(c_, op_moe_ar, rows * g.n_embd,
                    brow_slice(w.moe, r0, rows, g.n_embd), RAD_NONE);
    if (op_shared_ar)
        RAD_ISSUE_N(c_, op_shared_ar, rows * g.n_embd,
                    brow_slice(w.sout, r0, rows, g.n_embd), RAD_NONE);
    if (op_combine)
        RAD_ISSUE_N(c_, op_combine, rows, brow_slice(w.moe, r0, rows, g.n_embd),
                    brow_slice(w.sout, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd));

    /* A write that takes the all-reduce does it once for the whole step, deciding on T, so this
     * pass must ask with T, not its own rows. */
    if (own_ar && issues_ar(T, rows) && !gar) issue_ar(c_, r0, rows, false);
    if (op_add)
        RAD_ISSUE_N(c_, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.x, r0, rows, g.n_embd));
}

inline bool MoeFP8::pair_ok(int64_t T, int64_t R) const {
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    /* both pieces wider than every fused router / top-k form, so pass() would take the separate ops at each */
    const int64_t small = R < T - R ? R : T - R;
    /* qwen-amd 30.11.: not with the block's own E4M3 input pair outside the MXF engine (mx_own at the stock mxfp4a8 tables:
     * pair_routed_at has no form for them -- pass() serves those pieces). qwen-amd 30.11. lever P2M: the MXF engine's blocks
     * take the joint pass (pair_routed_at's MXF form: pass()'s quantiser + work list, fused gate_up and down at the pair's
     * rows), except where a piece alone would run the one-launch chain (Config::expert_mxf_chain; never at P2S's heights) */
    const bool mx_pair = !mx_own || (mxf && !(c.expert_mxf_chain > 0 && small * c.top_k <= c.expert_mxf_chain));
    return R > 0 && T > R && T <= c.rows && ext_in && mx_pair && !c.sigmoid_router && !op_sigmoid_scatter && op_router &&
           op_topk && small > router_fused_rows && small > topk_scatter_rows && small > sigmoid_scatter_rows &&
           small > x3gd_hi16 && (scatter_inv || inv_now) && (gather_inv || inv_now) &&
           (inv_now ? op_scatter_inv2 && op_gather_inv2 : op_scatter && op_gather) &&
           !op_gram_gu && !op_combine && !op_moe_ar && !op_shared_ar && !op_add &&
           !gather_taken(g, T, gather_out_rows, gather_out_rows6);
}

inline const char* MoeFP8::pair_why(int64_t T, int64_t R) const {
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    const int64_t small = R < T - R ? R : T - R;
    if (!(R > 0 && T > R)) return "rows";
    if (T > c.rows) return "T > the MoE's rows (RADIANCE_FN4_P2X=1 at start?)";
    if (!ext_in) return "ext_in";
    if (mx_own && !mxf) return "MXFP4 experts' own input pair (no joint routed form)";
    if (mxf && c.expert_mxf_chain > 0 && small * c.top_k <= c.expert_mxf_chain) return "MXF chain mode at a piece's rows";
    if (c.sigmoid_router || op_sigmoid_scatter) return "sigmoid router";
    if (!op_router || !op_topk) return "no separate router / top-k";
    if (small <= router_fused_rows) return "router_fused_rows";
    if (small <= topk_scatter_rows) return "topk_scatter_rows";
    if (small <= sigmoid_scatter_rows) return "sigmoid_scatter_rows";
    if (small <= x3gd_hi16) return "x3gd_hi16";
    if (!(scatter_inv || inv_now)) return "no inverse sort";
    if (!(gather_inv || inv_now)) return "no inverse gather";
    if (inv_now ? !(op_scatter_inv2 && op_gather_inv2) : !(op_scatter && op_gather)) return "sort / gather ops";
    if (op_gram_gu) return "calibration tap";
    if (op_combine) return "op_combine";
    if (op_moe_ar) return "op_moe_ar";
    if (op_shared_ar) return "op_shared_ar";
    if (op_add) return "op_add";
    if (gather_taken(g, T, gather_out_rows, gather_out_rows6)) return "gather taken by the hc write";
    return nullptr;
}

inline void MoeFP8::pair_route_first(RadCtx* c_, int64_t T, int64_t P0, int64_t R, bool shared) const {
    const int64_t ne_all = c.n_expert_all, k = c.top_k;
    RAD_ISSUE_N(c_, op_router, R, brow_slice(w.h.x, P0, R, g.n_embd), RAD_W(w_router), brow_slice(w.logits, P0, R, ne_all));
    RAD_ISSUE_N(c_, op_topk, R, brow_slice(w.logits, P0, R, ne_all), brow_slice(w.ids, P0, R, k), brow_slice(w.ew, P0, R, k));
    if (shared && op_sgate != 0) {
        shared_up(c_, T, P0, R, false);
        gq_sh.step(c_, w.sgu, T, P0, R);
        sh_down.step(c_, w.sff, w.sout, T, P0, R);
    }
}

inline void MoeFP8::pair_routed_at(RadCtx* c_, int64_t T, int64_t P0, int64_t N, int64_t R, bool shared_in,
                                   bool first_routed) const {
    const int64_t ne = c.n_expert, ne_all = c.n_expert_all, k = c.top_k;
    const bool shared = op_sgate != 0;
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    const int64_t pr0[2] = { P0, P0 + R }, prn[2] = { R, N - R };
    if (xp_next && xp_next->xp.n_parts > 0)
        (void)rad_expert_prefetch(c_, &xp_next->xp, w.h.x, P0, N, g.n_embd);
    const RadOperand ecnt = brows(w.ecnt, ne);
    for (int q = first_routed ? 1 : 0; q < 2; ++q) {   /* lever PFH bit 4 (RFP): piece 0's pair went out ahead (pair_route_first) */
        RAD_ISSUE_N(c_, op_router, prn[q], brow_slice(w.h.x, pr0[q], prn[q], g.n_embd), RAD_W(w_router),
                    brow_slice(w.logits, pr0[q], prn[q], ne_all));
        RAD_ISSUE_N(c_, op_topk, prn[q], brow_slice(w.logits, pr0[q], prn[q], ne_all),
                    brow_slice(w.ids, pr0[q], prn[q], k), brow_slice(w.ew, pr0[q], prn[q], k));
    }
    RAD_ISSUE_N(c_, inv_now ? op_scatter_inv2 : op_scatter, N, brow_slice(w.ids, P0, N, k),
                brows(w.sorted, N * k), brows(w.eoff, ne + 1), ecnt, brows(w.inv, N * k));
    const bool rot = c.expert_rot != 0;
    if (op_hq)
        for (int q = 0; q < 2; ++q)
            RAD_ISSUE_N(c_, op_hq, prn[q], brow_slice(w.h.x, pr0[q], prn[q], g.n_embd),
                        brow_slice(w.hr.q, pr0[q], prn[q], g.n_embd),
                        brow_slice(w.hr.s, pr0[q], prn[q], g.n_embd / RAD_FP8_BLOCK));
    const int64_t n4[4] = { (n_reg + 3) / 4, (n_reg + 2) / 4, (n_reg + 1) / 4, n_reg / 4 };
    (void)rad_expert_prefetch_step(c_, layer);
    const int64_t rows = N;
    /* fn4 PF probe X3P (sp_route bit 128): the pair's EXL3 experts twice (the same bytes), as pass() */
    const int x3rep = c.expert_exl3 && rows >= kX3ProbeRows && fn4_x3probe_flag().load(std::memory_order_relaxed) ? 2 : 1;
    if (c.expert_exl3)
        for (int rep = 0; rep < x3rep; ++rep)
            issue_exl3(c_, op_gu, EXL3_GATE_UP, rows, brow_slice(w.h.x, P0, rows, g.n_embd), brows(b_x3h, rows * k));
    else if (c.expert_bf16)
        RAD_ISSUE_N(c_, op_gu, rows, brow_slice(w.h.x, P0, rows, g.n_embd),
                    RAD_WTAB(w_gu[0], ne), brows(w.sorted, rows * k), brows(w.eoff, ne + 1),
                    brows(w.egu, rows * k));
    else if (ncls == 4)
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, P0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, P0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], n4[0]), RAD_WTAB(w_gus[0], n4[0]),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n4[1]), RAD_WTAB(w_gus[1], n4[1]),
                    RAD_WTAB(w_gu[2], n4[2]), RAD_WTAB(w_gus[2], n4[2]),
                    RAD_WTAB(w_gu[3], n4[3]), RAD_WTAB(w_gus[3], n4[3]),
                    brows(w.egu, rows * k));
    else if (mxf) {
        /* qwen-amd lever P2M (30.11.): the MXF engine at the pair's rows -- pass()'s three-launch MXF issues word for word with
         * its r0 / rows = P0 / N: the quantiser + work list (moe_mxf_quant_items) over the joined pieces' input rows after the
         * joint sort's offsets, then the fused gate_up (SwiGLU + E4M3 quant into mx_d) with the parity tables (n_reg + 1) / 2 +
         * n_reg / 2 (an odd count at EP4 as pass() since the EP4 fix). No chain operand: pair_ok refuses a block whose pieces
         * would take the one-launch chain. A routed row's bytes do not depend on the call's other rows: the quantiser is per
         * token, and MXF2's per-element sequence is the same for every tile, item split, row position and launch
         * (r4d_moe_mxf.hip header; checked for the Qwen form -- w4nl, /fwht128, an odd count, 640-wide experts -- by r4d_emu
         * test_mxfpair: a joined call's (token, choice) rows = each piece's call alone, byte for byte). */
        RAD_ISSUE_N(c_, op_mxq, rows, brow_slice(w.h.x, P0, rows, g.n_embd), brows(w.eoff, n_reg + 1),
                    brow_slice(mx_a.q, P0, rows, g.n_embd),
                    brow_slice(mx_a.s, P0, rows, g.n_embd / RAD_FP8_BLOCK), RAD_B(mxf_items));
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(mx_a.q, P0, rows, g.n_embd),
                    brow_slice(mx_a.s, P0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], (n_reg + 1) / 2), RAD_WTAB(w_gus[0], (n_reg + 1) / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                    RAD_B(mxf_items), brows(mx_d.q, rows * k), brows(mx_d.s, rows * k), RAD_NONE);
    } else
        RAD_ISSUE_N(c_, op_gu, rows,
                    brow_slice(rot ? w.hr.q : w.h.q, P0, rows, g.n_embd),
                    brow_slice(rot ? w.hr.s : w.h.s, P0, rows, g.n_embd / RAD_FP8_BLOCK),
                    RAD_WTAB(w_gu[0], n_reg / 2), RAD_WTAB(w_gus[0], n_reg / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                    brows(w.egu, rows * k));
    if (shared && shared_in)
        for (int q = 0; q < 2; ++q) shared_up(c_, T, pr0[q], prn[q], false);
    if (!c.expert_exl3 && !mxf)   /* EXL3: inside gate_up; MXF (lever P2M): inside its gate_up */
        gq_exp.step(c_, w.egu, rows * k, 0, rows * k);
    if (shared && shared_in)
        for (int q = 0; q < 2; ++q) gq_sh.step(c_, w.sgu, T, pr0[q], prn[q]);
    if (c.expert_exl3)
        for (int rep = 0; rep < x3rep; ++rep)
            issue_exl3(c_, op_dn, EXL3_DOWN, rows, brows(b_x3h, rows * k), brows(w.edn, rows * k), P0);
    else if (c.expert_bf16)
        RAD_ISSUE_N(c_, op_dn, rows, brows(w.eff.x, rows * k), RAD_WTAB(w_dn[0], ne),
                    brows(w.sorted, rows * k), brows(w.eoff, ne + 1), brows(w.edn, rows * k));
    else if (ncls == 4)
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    RAD_WTAB(w_dn[0], n4[0]), RAD_WTAB(w_dns[0], n4[0]),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n4[1]), RAD_WTAB(w_dns[1], n4[1]),
                    RAD_WTAB(w_dn[2], n4[2]), RAD_WTAB(w_dns[2], n4[2]),
                    RAD_WTAB(w_dn[3], n4[3]), RAD_WTAB(w_dns[3], n4[3]),
                    brows(w.edn, rows * k));
    else if (mxf)   /* qwen-amd lever P2M: pass()'s MXF down at the pair's rows (the tables as the gate_up's, no chain operand) */
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(mx_d.q, rows * k), brows(mx_d.s, rows * k),
                    RAD_WTAB(w_dn[0], (n_reg + 1) / 2), RAD_WTAB(w_dns[0], (n_reg + 1) / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n_reg / 2), RAD_WTAB(w_dns[1], n_reg / 2),
                    RAD_B(mxf_items), brows(w.edn, rows * k), RAD_NONE);
    else
        RAD_ISSUE_N(c_, op_dn, rows,
                    brows(w.eff.q, rows * k), brows(w.eff.s, rows * k),
                    RAD_WTAB(w_dn[0], n_reg / 2), RAD_WTAB(w_dns[0], n_reg / 2),
                    brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                    RAD_WTAB(w_dn[1], n_reg / 2), RAD_WTAB(w_dns[1], n_reg / 2),
                    brows(w.edn, rows * k));
    (void)rad_expert_prefetch_mark(c_);
    if (op_pgu) {   /* the protected experts over the trailing offsets, as pass() issues them, at the joint rows */
        const int64_t np = (int64_t)prot.size();
        const RadOperand poff = brow_slice(w.eoff, n_reg, np + 1, 1);
        RAD_ISSUE_N(c_, op_pgu, rows, brow_slice(w.h.x, P0, rows, g.n_embd),
                    RAD_WTAB(w_pgu[0], np), brows(w.sorted, rows * k), poff,
                    brows(b_pgu, rows * k));
        gq_prot.step(c_, b_pgu, rows * k, 0, rows * k);
        RAD_ISSUE_N(c_, op_pdn, rows, brows(pff.x, rows * k), RAD_WTAB(w_pdn[0], np),
                    brows(w.sorted, rows * k), poff, brows(w.edn, rows * k));
    }
    if (shared && shared_in)
        for (int q = 0; q < 2; ++q) sh_down.step(c_, w.sff, w.sout, T, pr0[q], prn[q]);
}

/* qwen-amd lever P4J: pair_ok's conditions for a group of pieces of N rows whose smallest piece has `small` rows, MXF engine only */
inline bool MoeFP8::join_ok(int64_t N, int64_t small) const {
    return join_why(N, small) == nullptr;
}

inline const char* MoeFP8::join_why(int64_t N, int64_t small) const {
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    if (!(small > 0 && N > small)) return "rows";
    if (N > c.rows) return "N > the MoE's rows (RADIANCE_FN4_P4X=1 at start?)";
    /* the branch pass() takes for this block is its MXF one (the earlier branches -- EXL3, IQR, bf16 / ggml, four classes -- first) */
    if (!mxf || !mx_own || c.expert_exl3 || c.expert_iqr || act_bf16() || ncls == 4)
        return "not an MXF engine block (the group form is MXF only)";
    if (c.expert_mxf_chain > 0 && small * c.top_k <= c.expert_mxf_chain) return "MXF chain mode at a piece's rows";
    if (!ext_in) return "ext_in";
    if (c.sigmoid_router || op_sigmoid_scatter) return "sigmoid router";
    if (!op_router || !op_topk) return "no separate router / top-k";
    if (small <= router_fused_rows) return "router_fused_rows";
    if (small <= topk_scatter_rows) return "topk_scatter_rows";
    if (small <= sigmoid_scatter_rows) return "sigmoid_scatter_rows";
    if (small <= x3gd_hi16) return "x3gd_hi16";
    if (!(scatter_inv || inv_now)) return "no inverse sort";
    if (!(gather_inv || inv_now)) return "no inverse gather";
    if (inv_now ? !(op_scatter_inv2 && op_gather_inv2) : !(op_scatter && op_gather)) return "sort / gather ops";
    if (op_gram_gu) return "calibration tap";
    if (op_combine) return "op_combine";
    if (op_moe_ar) return "op_moe_ar";
    if (op_shared_ar) return "op_shared_ar";
    if (op_add) return "op_add";
    if (gather_taken(g, N, gather_out_rows, gather_out_rows6)) return "gather taken by the hc write";
    return nullptr;
}

/* qwen-amd lever P4J: the routed experts of np consecutive pieces [P0, P0 + prn[0]), [.., .. + prn[1]), .. in ONE MXF pass --
 * pair_routed_at's MXF form (lever P2M) with the pair widened to the group, word for word otherwise: per piece the router GEMM
 * and the top-k at the piece's rows (pass()'s separate forms; join_ok holds every piece above the fused ones), one sort over
 * the group's N rows (ids sliced at P0; sorted / eoff / inv are pass scratch from 0 as in pass()), the rotated quantiser a
 * piece at a time where the block has one, the MXF quantiser + work list over the group's input rows, the fused gate_up into
 * mx_d with the parity tables, the down into edn, then the protected bf16 experts over the trailing offsets at the group's
 * rows. No shared arm here (each piece's goes in pair_finish, shared_here), no chain operand (join_ok refuses chain mode). */
inline void MoeFP8::join_routed_at(RadCtx* c_, int64_t T, int64_t P0, int np, const int64_t* prn, int routed_first) const {
    (void)T;
    const int64_t ne = c.n_expert, ne_all = c.n_expert_all, k = c.top_k;
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    int64_t pr0[kMoeJoinMax];
    int64_t N = 0;
    for (int q = 0; q < np; ++q) { pr0[q] = P0 + N; N += prn[q]; }
    if (xp_next && xp_next->xp.n_parts > 0)
        (void)rad_expert_prefetch(c_, &xp_next->xp, w.h.x, P0, N, g.n_embd);
    const RadOperand ecnt = brows(w.ecnt, ne);
    for (int q = routed_first; q < np; ++q) {   /* lever GRFP: pieces [0, routed_first) went out ahead (pair_route_first) */
        RAD_ISSUE_N(c_, op_router, prn[q], brow_slice(w.h.x, pr0[q], prn[q], g.n_embd), RAD_W(w_router),
                    brow_slice(w.logits, pr0[q], prn[q], ne_all));
        RAD_ISSUE_N(c_, op_topk, prn[q], brow_slice(w.logits, pr0[q], prn[q], ne_all),
                    brow_slice(w.ids, pr0[q], prn[q], k), brow_slice(w.ew, pr0[q], prn[q], k));
    }
    RAD_ISSUE_N(c_, inv_now ? op_scatter_inv2 : op_scatter, N, brow_slice(w.ids, P0, N, k),
                brows(w.sorted, N * k), brows(w.eoff, ne + 1), ecnt, brows(w.inv, N * k));
    if (op_hq)
        for (int q = 0; q < np; ++q)
            RAD_ISSUE_N(c_, op_hq, prn[q], brow_slice(w.h.x, pr0[q], prn[q], g.n_embd),
                        brow_slice(w.hr.q, pr0[q], prn[q], g.n_embd),
                        brow_slice(w.hr.s, pr0[q], prn[q], g.n_embd / RAD_FP8_BLOCK));
    (void)rad_expert_prefetch_step(c_, layer);
    const int64_t rows = N;
    RAD_ISSUE_N(c_, op_mxq, rows, brow_slice(w.h.x, P0, rows, g.n_embd), brows(w.eoff, n_reg + 1),
                brow_slice(mx_a.q, P0, rows, g.n_embd),
                brow_slice(mx_a.s, P0, rows, g.n_embd / RAD_FP8_BLOCK), RAD_B(mxf_items));
    RAD_ISSUE_N(c_, op_gu, rows,
                brow_slice(mx_a.q, P0, rows, g.n_embd),
                brow_slice(mx_a.s, P0, rows, g.n_embd / RAD_FP8_BLOCK),
                RAD_WTAB(w_gu[0], (n_reg + 1) / 2), RAD_WTAB(w_gus[0], (n_reg + 1) / 2),
                brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                RAD_WTAB(w_gu[1], n_reg / 2), RAD_WTAB(w_gus[1], n_reg / 2),
                RAD_B(mxf_items), brows(mx_d.q, rows * k), brows(mx_d.s, rows * k), RAD_NONE);
    RAD_ISSUE_N(c_, op_dn, rows,
                brows(mx_d.q, rows * k), brows(mx_d.s, rows * k),
                RAD_WTAB(w_dn[0], (n_reg + 1) / 2), RAD_WTAB(w_dns[0], (n_reg + 1) / 2),
                brows(w.sorted, rows * k), brows(w.eoff, n_reg + 1),
                RAD_WTAB(w_dn[1], n_reg / 2), RAD_WTAB(w_dns[1], n_reg / 2),
                RAD_B(mxf_items), brows(w.edn, rows * k), RAD_NONE);
    (void)rad_expert_prefetch_mark(c_);
    if (op_pgu) {   /* the protected experts over the trailing offsets, as pass() issues them, at the group's rows */
        const int64_t npr = (int64_t)prot.size();
        const RadOperand poff = brow_slice(w.eoff, n_reg, npr + 1, 1);
        RAD_ISSUE_N(c_, op_pgu, rows, brow_slice(w.h.x, P0, rows, g.n_embd),
                    RAD_WTAB(w_pgu[0], npr), brows(w.sorted, rows * k), poff,
                    brows(b_pgu, rows * k));
        gq_prot.step(c_, b_pgu, rows * k, 0, rows * k);
        RAD_ISSUE_N(c_, op_pdn, rows, brows(pff.x, rows * k), RAD_WTAB(w_pdn[0], npr),
                    brows(w.sorted, rows * k), poff, brows(w.edn, rows * k));
    }
}

inline void MoeFP8::pair_finish(RadCtx* c_, int64_t T, int64_t r0, int64_t rows, bool shared_here, int64_t P0,
                                int64_t N) const {
    const int64_t k = c.top_k;
    const int64_t NN = N > 0 ? N : T;   /* the pair's rows: edn's and the inverse table's extent (pass scratch from P0) */
    const bool inv_now = inv_ok && fn4_gather_inv_flag().load(std::memory_order_relaxed) == 1;
    if (op_sgate != 0 && shared_here) {
        shared_up(c_, T, r0, rows, false);
        gq_sh.step(c_, w.sgu, T, r0, rows);
        sh_down.step(c_, w.sff, w.sout, T, r0, rows);
    }
    RAD_ISSUE_N(c_, inv_now ? op_gather_inv2 : op_gather, rows, brows(w.edn, NN * k),
                brow_slice(w.ew, r0, rows, k),
                brow_slice(w.inv, (r0 - P0) * k, rows * k, 1),   /* fn4 P2x fix 12.11.: w.inv is 1-D [rows * k]; [rows][k] gave
                                                           * numel `rows` < M * top_k -> moe_gather_inv refused (189) */
                gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                brow_slice(w.h.x, r0, rows, g.n_embd));
}

/* One pass of the per-expert tap. The scatter's expert offsets are copied back first (they decide
 * the launches); then the scratch is zeroed, each expert's run of the `slots` sorted rows is summed
 * into its square, and the scratch is copied back and added on the host. Both syncs are on the
 * block's stream with nothing issued after the tap, so the transient scratch never overlaps a live
 * buffer's use. */
inline void MoeFP8::calib_experts_pass(RadCtx* c_, int64_t slots) const {
    if (calib_dne_failed) return;
    const int64_t ne = c.n_expert, K = c.n_ff_exp;
    const RadStream s = rad_stream(c_);
    if (calib_dne.ne == 0) calib_dne.init(ne, K);

    std::vector<int32_t> off((size_t)(ne + 1));
    rad_memcpy_async(off.data(), rad_buf_ptr(c_, w.eoff), (ne + 1) * 4, s);
    rad_stream_sync(s);
    if (off[0] != 0 || off[(size_t)ne] < 0 || off[(size_t)ne] > slots) {
        std::fprintf(stderr, "radiance: layer %d's expert offsets end at %d of %lld sorted rows; "
                             "the per-expert calibration stops\n",
                     layer, off[(size_t)ne], (long long)slots);
        calib_dne_failed = true;
        return;
    }

    const int64_t bytes = ne * K * K * 4;
    float* staging = calib_staging(c_, bytes);
    if (!staging) { calib_dne_failed = true; return; }
    void* scratch = rad_buf_ptr(c_, b_gram_dne);
    rad_memset_async(scratch, 0, bytes, s);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t r0 = off[(size_t)e], n = off[(size_t)e + 1] - r0;
        if (n <= 0) continue;
        if (act_bf16() || c.expert_iqr)
            RAD_ISSUE_N(c_, op_gram_dne, n,
                        brow_slice(c.expert_iqr ? iqr_d.x : w.eff.x, r0, n, K), RAD_NONE,
                        brow_slice(b_gram_dne, e * K, K, K));
        else
            RAD_ISSUE_N(c_, op_gram_dne, n, brow_slice(w.eff.q, r0, n, K),
                        brow_slice(w.eff.s, r0, n, K / RAD_FP8_BLOCK),
                        brow_slice(b_gram_dne, e * K, K, K));
        calib_dne.rows[(size_t)e] += n;
    }
    rad_memcpy_async(staging, scratch, bytes, s);
    rad_stream_sync(s);
    calib_dne.add(staging);
}

/* The rows with the second correction bias (Vl): the selection over this pass's rows with it, then those rows' picks
 * gathered and written over the router's. `w.ids` / `w.ew` are i32 / f32 rows of top_k, copied as bytes. */
inline void MoeFP8::vl_fix(RadCtx* c_, int64_t T, int64_t r0, int64_t rows) const {
    const int64_t k = c.top_k, ne_all = c.n_expert_all, n = vl_n;
    RAD_ISSUE_N(c_, vl.select, rows, brow_slice(w.logits, r0, rows, ne_all), RAD_W(vl.bias),
                brow_slice(vl.ids, r0, rows, k), brow_slice(vl.ew, r0, rows, k));
    void* ids  = rad_buf_ptr(c_, w.ids);
    void* ew   = rad_buf_ptr(c_, w.ew);
    void* vids = rad_buf_ptr(c_, vl.ids);
    void* vew  = rad_buf_ptr(c_, vl.ew);
    void* tid  = rad_buf_ptr(c_, vl.tid);
    void* tew  = rad_buf_ptr(c_, vl.tew);
    if (!ids || !ew || !vids || !vew || !tid || !tew) {
        rad_step_fail(c_, "moe: the second correction bias's rows have no buffers");
        return;
    }
    const RadOperand idx = praw(vl_rows, RAD_I32, n);
    RAD_ISSUE_N(c_, vl.gather, n, praw2(vids, RAD_U8, T, 4 * k), idx, praw2(tid, RAD_U8, n, 4 * k));
    RAD_ISSUE_N(c_, vl.gather, n, praw2(vew, RAD_U8, T, 4 * k), idx, praw2(tew, RAD_U8, n, 4 * k));
    RAD_ISSUE_N(c_, vl.scatter, n, praw2(tid, RAD_U8, n, 4 * k), idx, praw2(ids, RAD_U8, T, 4 * k));
    RAD_ISSUE_N(c_, vl.scatter, n, praw2(tew, RAD_U8, n, 4 * k), idx, praw2(ew, RAD_U8, T, 4 * k));
}

inline void MoeFP8::step(RadCtx* c_, const RadBatch* batch) const {
    step_rows(c_, batch->n_tok);
}

inline void MoeFP8::step(RadCtx* c_, const RadBatch* batch, const Beside& beside) const {
    step_rows(c_, batch->n_tok, &beside);
}

inline void MoeFP8::step_rows(RadCtx* c_, int64_t T, const Beside* beside) const {
    for (int64_t r0 = 0; r0 < T; r0 += c.rows) {
        const int64_t n = (T - r0 < c.rows) ? (T - r0) : c.rows;
        pass(c_, T, r0, n, true, beside);
    }
    route_report(c_);
}

inline void MoeFP8::route_report(RadCtx* c_) const {
    /* ---- Hand the routing to the heat engine. `rad_route_report` copies the histogram back
     * asynchronously and the engine consumes it next step, so the compute stream is not blocked
     * (spec §5.5). Without it, expert-tiered placement has nothing to promote on.
     *
     * It reports the last pass, which is the whole step by default (`c.rows` is the prefill
     * chunk). With more passes it is a sample, adequate for a popularity estimate.
     *
     * `expert_w` stays null: RadRouting declares it `const float*` but these weights are bf16
     * (f32 under the sigmoid router). Nothing in the core reads it (the heat engine uses
     * `expert_count`). */
    /* The router kernel writes the block's own ecnt buffer (w.ecnt) every pass, so report THAT
     * pointer: a consumer reading it stream-ordered (the file stager's trigger runs after this
     * layer's router on the same stream) sees this pass's counts. Reporting rad_route_counts'
     * row instead names a buffer the router never writes; the pointer then equals the report's
     * destination row, the copy here is skipped, and the row stays zero -- which the file stager
     * read as "no expert routed" and skipped every layer's weights (NaN logits, empty text).
     * Copying w.ecnt into the row (the pointers now differ) also feeds the heat engine real
     * histograms instead of the zeros it saw before. */
    moe_debug_weights(c_, layer, c.top_k, w.ids, w.ew, c.sigmoid_router != 0);
    RadRouting r{};
    r.expert_ids    = (const int32_t*)rad_buf_ptr(c_, w.ids);
    r.expert_w      = nullptr;
    r.expert_count  = (const int32_t*)rad_buf_ptr(c_, w.ecnt);
    r.sorted_tok    = (const int32_t*)rad_buf_ptr(c_, w.sorted);
    r.expert_offset = (const int32_t*)rad_buf_ptr(c_, w.eoff);
    r.top_k         = c.top_k;
    r.n_expert      = c.n_expert;
    rad_route_report(c_, layer, &r);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_MOE_FP8_H */
