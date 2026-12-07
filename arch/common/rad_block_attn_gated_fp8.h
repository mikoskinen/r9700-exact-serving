/* rad_block_attn_gated_fp8.h -- gated GQA attention with block-scaled FP8 projections.
 *
 * The architecture (interleaved q|gate projection, partial M-RoPE, separate k and v, sigmoid
 * gate) is documented in rad_block_attn_gated.h. What differs here:
 *
 *   - q|gate, k, v and o are LinearFP8: an E4M3 weight with a bf16 [N/128][K/128] scale plane,
 *     through `gemm_nt_q` at dtype fp8a8.
 *   - One input quantise feeds the three input projections (they all read the post-norm hidden
 *     state); the gate pass quantises the out-projection's input.
 *   - Per-head norms, rope, kv_store and attn_paged stay bf16.
 *   - The KV cache dtype is `g.kv_dtype`, not `g.dtype`: it is a deployment choice that selects
 *     libr4d's fp8kv attention family. The attention op and kv_store both take it, so they agree.
 *   - Optional fused prologue, QSA sparse attention and an attention-zero mode (see declare).
 *
 * The q|gate projection is [2*n_head*head_dim, n_embd] = [12288, 5120] at 27B, scale plane
 * [96, 40]. Row-sharding by head keeps whole 128-row scale blocks only because 2*head_dim = 512 is
 * a multiple of 128; LinearFP8 checks this.
 */
#ifndef RAD_BLOCK_ATTN_GATED_FP8_H
#define RAD_BLOCK_ATTN_GATED_FP8_H

#include "rad_fp8.h"

#include <cstring>
#include <atomic>
#include <cstdlib>
#include <vector>

namespace rad {
namespace arch {

/* fn4 BI (12.11.2026, switch att_bi / RADIANCE_FN4_ATT_BI): 1 = a step that holds a prefill sequence beside other
 * sequences issues each prefill sequence's dense attention in a launch of its own, shaped as its alone step's: band =
 * its query rows, q / out sliced to its rows, its own table row and seqused (so the host bound, the split law's units
 * and cap and the decode-band partials are its own), no cu (one sequence). The decode sequences keep one launch at their
 * band. 0 (default) = today's launches. fn4 180: L03.att first-differing in 19 of 40 probes, every one a prompt's rows in
 * a mixed step -- at 10 rows or fewer the alone step runs the split-KV decode row and the mixed step the query-tiled row
 * at the top band; above, the mixed launch's query bound / split cap moved with the step. */
/* 2 (12.11.2026, 199: att_bi costs 3.6 % ms/step at c16): as 1, the sparse decode sequences of a step in one launch
 * through op_attn_gq_bi, whose split law counts 1 + n_spec rows as its sequences (libr4d split_rows) -- each row's
 * keys split as in its own sequence's alone launch. */
/* 3 (13.11.2026, 220: att_bi 2 never engages on dense contexts -- the per-sequence dense attn_paged + gate_quant_fp8
 * are att_bi's cost): as 2, and a run of DENSE decode sequences in ONE attn_paged launch through op_attn_bi, whose split
 * law reads one sequence (split_rows 1: each sequence's alone launch is one sequence at its q_len), plus ONE gate_quant
 * over the run's rows (a row's quantisation is its own). Above q_len x gqa 32 the law reads the block table's depth (the
 * step's pitch), as the per-sequence launches of 1 / 2 do. */
/* 4 (15.11.2026, qwen/build2/LONGPROMPT.md: prompts of 1047-1699 tokens answered beside any longer sequence differ from
 * alone from their first decode step, L03.att): as 3, and a sequence of a sparse step takes the dense or sparse path its
 * ALONE step takes. That step's choice reads the step's context BOUND, not the context: core/sched/batch.cpp hands a step
 * max_ctx_len = bound_bucket(its longest ctx_len, 1024) (fn4_alone_ctx_bound below), so a sequence alone at ctx_len
 * 1025..2048 with 4 rows has reach 2048 + 4 > qsa_exact_to 2051 and decodes SPARSE, while 1..3 read its exact seqused
 * (<= 2051: dense). The two launches agree while a row's keys fit the sparse 4-row launch's 64 one-tile segments
 * (1024 keys) and part beyond. 4 reads the bound (fn4_attbi_sparse); 0..3 keep today's choice and bytes. */
/* 5 (20.11.2026, qwen-port round 3, s5-bt: L03.att first-differing in 16 of 20 probes, every one a DENSE step of 22
 * sequences x 2 rows): as 4, and a step with no sparse sequence (every bound + rows <= qsa_exact_to: reach 2050 at 2 rows
 * beside a 1025..2048 context, or every context <= 1024) takes the same per-sequence launches (att_bi 3's pinned runs of
 * dense decode sequences, each prefill sequence alone-shaped, a 1-row sequence sparse as alone). 1..4 enter only a
 * sparse step: a dense step issues ONE attn_paged over its n_seq sequences, whose split law (r4d_decode_splits: units =
 * kv_heads x n_seq, 256 / units segments at q_len x gqa <= 32, 128 / units above) gives a sequence of ctx > 16 x
 * (256 / units) keys other segments than its alone launch (2 KV heads a rank: 22 sequences -> 5 segments -> past 80
 * keys; 4 sequences at depth 3 -> 16 -> past 256). Steps without KV streaming only; the declares do not change. */
/* 6 (20.11.2026, qwen loop round 3, FINDINGS F4 / dep4 / dep5: 5 of 12 long prompts answer otherwise at depth 4 / 5 than
 * at depth 3, each depth stable in its own start): as 5, and every SPARSE decode row splits its selected keys by the law
 * of kGqBiPin (4) rows -- the published depth 3's -- at any verify depth 1 .. 1 + max_spec, in multi-sequence steps
 * (op_attn_gq_pin for runs of whole sequences) and in a sequence's alone sparse decode step (taken through the same
 * launches). The split law reads a launch's rows as sequences (r4d_decode_splits: 256 / (kv_heads x rows) segments;
 * 2 KV heads a rank, ~2,049 selected keys = 129 16-key tiles: 4 rows 32 segments of 5 tiles, 5 rows 25 of 6, 6 rows 21
 * of 7), so without the pin a row's bytes move with its sequence's depth. At a depth-3 start every full-depth row keeps
 * today's bytes; rows below depth 3 (a cut window) and above it take the depth-3 law (a new reference there). Dense rows
 * keep 5's launches (their law gives one-tile segments at any depth up to 4 at gqa 6). The enabler of a depth rule. */
/* 7 (24.11.2026, Qwen loop round 63, lever DSP; FINDINGS TEST notes 13:27 / 14:20, DEV note 14:26: the KOW cell's A beside
 * load differs from A alone at token 105 on the all-VRAM hero form; its BITRACE: L03.att, position 1,024, the same block):
 * as 6, and every DECODE sequence of an ordinary pass takes the SPARSE path through the pinned law at every context -- alone
 * (a dense one-sequence step too), beside load, in a dense step and in a staged MIXED pass whose reach is dense. Up to 6 the
 * HOST picks the path from the step's planned context: a step issued ahead plans ctx_len = n_computed + the previous step's
 * rows (scheduler.cpp, the furthest it can reach) while the card runs the real one, so a 5-row block run from 1,023 was sparse
 * alone (planned at 1,025) and dense beside load (planned at commit, 1,023); dense and sparse differ past 1,024 keys. The path
 * is also the BLOCK's (sparse iff q == 1 or bound(c) + q > qsa_exact_to). Under 7 no host-side context picks a decode row's
 * launch. Prefill sequences keep 4's alone choice; draft passes are unchanged (they keep the step's path). Changes the bytes
 * of decode rows the dense path served (alone too). */
inline std::atomic<int>& fn4_attbi_flag() {
    static std::atomic<int> f{[] { const char* e = std::getenv("RADIANCE_FN4_ATT_BI");
                                   const int v = e && *e ? std::atoi(e) : 0;
                                   return v >= 7 ? 7 : v >= 6 ? 6 : v >= 5 ? 5 : v >= 4 ? 4 : v >= 3 ? 3 : v >= 2 ? 2 : v > 0 ? 1 : 0; }()};
    return f;
}
/* fn4 PF probe ATP (Qwen loop round 9, 21.11.2026, QUEUE Q8's upper-bound read; qwen4exp switch sp_route bit 64): every
 * gated sparse attention launch of a PREFILL step (op_attn_gq over a chunk of prompt rows, the pipelined pieces' and the
 * plain form) issued twice -- the repeat reads the same q, KV, selection and gate and rewrites the same output, codes and
 * scales, so the bytes are today's -- to read the attention's marginal cost on the prefill critical path (QPF-PROBE's form
 * for the gathers / reads): what a P-2 union walk that removes part of its KV traffic can win at most. 0 = today. */
inline std::atomic<int>& fn4_attprobe_flag() {
    static std::atomic<int> f{0};
    return f;
}
/* fn4 kvs_bi (15.11.2026, qwen/KV-STREAM-EXACT.md; switch kvs_bi / RADIANCE_FN4_KVS_BI, a mask; 0 = today): KV streaming
 * (--kv-resident) exact under load. Bit 1 (this block): a decode sequence of a STREAMED group takes its alone step's attention
 * in every pass. Alone, a streamed decode step is ring-bound, so every context decodes sparse (the dense path cannot read
 * ring slots) in a launch of its own rows; today a ring-bound step of several sequences skips att_bi and issues one gated
 * launch over all its rows (the split law then reads the step's rows as its units), and a MIXED step (the stage view) takes
 * att_bi's per-sequence dense / sparse choice, dense below qsa_exact_to. With the bit, ring-bound and staged passes alike
 * issue each decode sequence sparse through att_bi's per-sequence launches (op_attn_gq_bi's pinned split law for runs of
 * whole verify sequences, else op_attn_gq at the sequence's rows), the resolve per launch. Bit 2 is the core's
 * (core/kvstream/stage.cpp: the residency maps reset when a staged pass begins on the aliased stage). */
inline std::atomic<int>& fn4_kvsbi_flag() {
    static std::atomic<int> f{[] { const char* e = std::getenv("RADIANCE_FN4_KVS_BI");
                                   const int v = e && *e ? std::atoi(e) : 0;
                                   return v < 0 ? 0 : v > 3 ? 3 : v; }()};
    return f;
}
/* lever RIDE's resolve destination (Qwen loop round 61, FINDINGS TEST note 10:58 -- agx38bt's BITRACE: a rider's first
 * divergence is L03.h_mix at the first row of a block first resolved IN a riding pass): a riding pass is staged, so
 * kv_cache() names the STAGE, and kv_resolve copied a missed block's mirror bytes to stage row `slot` while its maps named
 * the RING slot -- the rider (and every later ring pass) attended on that slot's previous bytes. The resolve now names the
 * ring (kv_cache_ring). RADIANCE_FN4_KVS_RIDE_STAGEDST=1 = the form before (the defect: host case negative control). */
inline std::atomic<int>& fn4_ride_stagedst_flag() {
    static std::atomic<int> f{[] { const char* e = std::getenv("RADIANCE_FN4_KVS_RIDE_STAGEDST");
                                   return e && *e && *e != '0' ? 1 : 0; }()};
    return f;
}
/* fn4 att_bi 4: the max_ctx_len a step of this one sequence would carry -- core/sched/batch.cpp's
 * `min(bound_bucket(ctx_len, k_bound_tokens), max_ctx_)`, k_bound_tokens 1024, copied (keep the two in step): rounded up
 * to a multiple of 1024, or above 64 to 1/32..1/64 of its power of two where that is coarser; 0 stays 0. */
inline int64_t fn4_alone_ctx_bound(int64_t ctx_len, int64_t max_ctx) {
    if (ctx_len <= 0) return ctx_len;
    int64_t q = 1024;
    if (ctx_len > 64) {
        const int lg = 63 - __builtin_clzll((unsigned long long)ctx_len);
        if (((int64_t)1 << (lg - 5)) > q) q = (int64_t)1 << (lg - 5);
    }
    int64_t b = (ctx_len + q - 1) / q * q;
    if (max_ctx > 0 && b > max_ctx) b = max_ctx;
    return b;
}
/* fn4 att_bi: whether a sequence of `rows` query rows ending at seqused `used` takes the sparse path under att_bi `mode`:
 * one row (its alone step has T == n_seq), else 1..3 its exact context past `ex` (qsa_exact_to), 4 its alone step's reach
 * (the bound of its ctx_len = used - rows, plus its rows) past `ex`, as step() decides that step. */
inline bool fn4_attbi_sparse(int mode, int64_t used, int64_t rows, int64_t ex, int64_t max_ctx) {
    if (rows == 1) return true;
    if (mode < 4) return used > ex;
    return fn4_alone_ctx_bound(used - rows, max_ctx) + rows > ex;
}
/* fn4 att_bi: the prefill sequences' row counts of a step, from the full-attention group's host seqused and the host
 * positions (a sequence's rows end at position seqused - 1); false when they do not tile rows [DT, T) exactly. */
inline bool attbi_rows(const RadBatch* b, const RadKVGroupBatch* kvb, int64_t D, int64_t DT, int64_t T,
                       std::vector<int64_t>& q) {
    q.clear();
    if (!b || !kvb || !kvb->seqused_h || !b->positions_h || D < 0 || DT < 0 || DT > T) return false;
    int64_t r = DT;
    for (int64_t s = D; s < b->n_seq; ++s) {
        if (r >= T) return false;
        const int64_t n = (int64_t)kvb->seqused_h[s] - (int64_t)b->positions_h[r];
        if (n < 1 || r + n > T) return false;
        if (b->positions_h[r + n - 1] != kvb->seqused_h[s] - 1) return false;
        q.push_back(n);
        r += n;
    }
    return r == T;
}

/* Whether the streamed store has a row for this cache layout: libr4d's are E4M3 and bf16 only. A
 * packed cache (fp8_v4, k6_v4) must not declare it, since a weightless op with no row is a hole
 * that refuses startup even with --kv-resident off; kvstream_configure then names the layout. */
inline bool kv_store_streamed_dtype(const char* kv_dtype) {
    return kv_dtype && (std::strcmp(kv_dtype, "fp8_e4m3") == 0 ||
                        std::strcmp(kv_dtype, "bf16") == 0);
}

struct AttnGatedFP8 {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd]              the residual stream */
        ActFP8  h{};        /* [max_tok, n_embd]              normed input, then the o output */
        rad_buf qg   = 0;   /* [max_tok, n_head, 2*head_dim]  query and gate, interleaved */
        rad_buf k    = 0;   /* [max_tok, kv_dim] */
        rad_buf v    = 0;   /* [max_tok, kv_dim] */
        rad_buf q    = 0;   /* [max_tok, q_dim]   de-interleaved, normed, rotated */
        /* [rope_table_rows, rot] f32 cos/sin table, shared by every layer, filled once a step. Zero
         * if the plugin builds none; the fused prologue is then not requested. */
        rad_buf cos_sin = 0;
        ActFP8  attn{};     /* [max_tok, q_dim]   attention output, then gated in place */
        /* [max_tok, q_dim] de-interleaved sigmoid gate, used only with bf16 linears
         * (Geom::w_bf16), where the gate is `sigmoid` then `mul`; the fused gate quantiser always
         * writes codes. */
        rad_buf gate = 0;
    };

    struct Src {
        const char* norm   = nullptr;
        const char* qg     = nullptr;   /* self_attn.q_proj.weight -- query AND gate */
        const char* k      = nullptr;
        const char* v      = nullptr;
        const char* q_norm = nullptr;
        const char* k_norm = nullptr;
        const char* o      = nullptr;
    };

    Geom        g{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv    = 0;
    int64_t     n_rot = 0;
    /* The KV page in tokens; 0 means RAD_KV_BLOCK (16). Qwen4-Exp's QSA selects 4-token blocks,
     * and a page of 4 turns the selected set into a paged block table, so no new attention kernel
     * is needed (docs/QSA.md). The attention kernel's rows must carry a matching
     * C_EQ("block_size", ...) or nothing resolves. */
    int64_t     kv_block = 0;
    /* The QSA selection, when this layer has an indexer (produced by arch/common/rad_qsa.h; see
     * docs/QSA.md). On a sparse step the attention is issued with these in place of each row's
     * block table and context length: same op, same kernel, different list. `sel` is `topk + 1`
     * wide and the kernel takes its block-table pitch from the operand. */
    rad_buf     qsa_sel  = 0;
    rad_buf     qsa_nsel = 0;   /* [max_tok] i32, the valid entries of each `qsa_sel` row */
    rad_buf     qsa_sequ = 0;
    /* Context length up to which dense attention gives the same result, `budget + ratio - 1`.
     * Below it every complete block is selected, the paths agree to the bit, and dense is cheaper
     * at prefill (it reads each key once per query tile, sparse reads a table per query). Zero
     * means always sparse. */
    int64_t     qsa_exact_to = 0;
    /* `sel`'s row pitch is `topk + 1`; the extra slot is the partial page
     * (r4d_qsa_select_bf16.hip). */
    int64_t     qsa_topk = 0;
    /* Query rows per sparse attention launch, a scratch budget. The decode kernel's split-KV
     * partials are sized at declare from `max_seqs` and `q_len`, so issuing more rows than
     * `max_seqs` means declaring a larger value, which grows the scratch arena (the maximum over
     * ops) by `rows * q_len_band * n_head * (head_dim + 2) * 4` bytes: about 32 MiB at 256 rows on
     * this model, 63 MiB at 512, 253 MiB at 2048. With max_seqs alone, `--max-num-seqs 4` would
     * split a 2048-token prefill chunk into 512 launches per layer; 256 makes it 8, past which
     * launch cost no longer matters. */
    static constexpr int64_t kQsaRows = 256;
    int64_t qsa_rows() const { return g.max_seqs > kQsaRows ? g.max_seqs : kQsaRows; }
    /* The gated form takes the whole step in one launch: its band is q_len 1, so partials are only
     * `rows * n_head * (2 * head_dim + 8)` bytes (12.8 MiB for 2048 rows on this model). One
     * 2048-row launch is about 2.16 ms per layer versus 3.0 ms for eight 256-row launches, each
     * with its own tail. */
    int64_t qsa_gq_rows() const { return g.max_tok > qsa_rows() ? g.max_tok : qsa_rows(); }
    /* The rotation's pairing. Halves (NeoX, HF's rotate_half over the partial rotary width) and
     * adjacent pairs (GPT-J) are both self-consistent and pass every per-op check, so it must be
     * stated. "mrope" over one position component per token is NeoX (rad_block_attn_gated.h).
     *
     * The q|gate order is fixed as well: q is the first half of each head's pair, the gate the
     * second (as vLLM chunks q_gate). The unfused q norm reads column 0 of each head, the gate
     * quantiser column head_dim, and the fused prologue splits the same way. A swap would pass
     * silently, since q_norm and the sigmoid accept either half. */
    const char* mode  = "mrope";

    rad_weight w_norm = 0, w_q_norm = 0, w_k_norm = 0;
    /* The input was normed and quantised by the caller; this block declares no norm. */
    bool       ext_in = false;
    LinearFP8  qg{}, kp{}, vp{}, o{};
    NormQuantFP8 nq_h{};

    rad_op     op_fused = 0;                                 /* qk_norm_rope_gate, if it resolves */
    rad_op     op_fused_kv = 0;                              /* the same with kv_store folded in */
    /* The same with the streamed store folded in, issued instead when the batch hands this group a
     * stream (its mirror and map are the batch's). */
    rad_op     op_fused_stream = 0;
    int64_t    fused_rows = 0;                               /* widest T the fused ops take */
    rad_op     op_q_norm = 0, op_k_norm = 0, op_rope_q = 0, op_rope_k = 0;
    rad_op     op_attn = 0, op_kv_store = 0, op_gq = 0;
    rad_op     op_attn_gq = 0;                               /* attn_paged + gate_quant_fp8 */
    /* fn4 att_bi 2: op_attn_gq with split_rows = 1 + max_spec (a decode sequence's alone rows), up to kGqBiRows rows a
     * launch; declared under RADIANCE_FN4_BIDEC (default RADIANCE_FN4_X3DUAL) with max_spec > 0. 0 otherwise. */
    static constexpr int64_t kGqBiRows = 64;
    rad_op     op_attn_gq_bi = 0;
    int64_t    gq_bi_qd = 0;
    /* fn4 att_bi 6 (qwen loop round 3, 20.11.2026): op_attn_gq with split_rows = kGqBiPin at EVERY verify depth, the alone
     * decode step included, so a sparse decode row's selected keys split as at the published depth 3 whatever its
     * sequence's depth is (= op_attn_gq_bi itself where 1 + max_spec == kGqBiPin). Declared beside op_attn_gq_bi. */
    static constexpr int64_t kGqBiPin = 4;
    rad_op     op_attn_gq_pin = 0;
    /* fn4 att_bi 3: op_attn as attn_paged_pin with split_rows = 1 (a dense decode sequence's alone launch is one sequence),
     * declared beside op_attn_gq_bi where a plugin declares attn_paged_pin (libr4d); 0 otherwise. */
    rad_op     op_attn_bi = 0;
    /* fn4 KVCAP C2 (15.11.2026, qwen/KV-BOUNDS.md): the most sequences one op_attn_bi launch carries, its declared
     * max_seqs. A launch is a run of the step's DENSE decode sequences (at most the step's n_seq <= g.max_seqs), each at
     * 1 + n_spec rows; the sparse path's row budget (qsa_rows(), 256: one row per query) never applies to it. libr4d sizes
     * its split-KV partials at declare as max_seqs x q_len band x n_head x the pinned split count (256 at max_ctx 262144)
     * x 520 B: 780 MiB a card at 256, 97.5 MiB at 32 -- the arena's scratch is the largest op's. step() checks every run
     * against it and fails the step loudly past it. */
    int64_t    bi_seqs = 0;
    /* kv_store_streamed: the host mirror always, the ring slot when `res` says the block is resident
     * (docs/OPS.md). Zero when no row serves it; a streamed group then fails the step. */
    rad_op     op_kv_stream = 0;
    /* The tier's store (design 1206 S6): the same launch, with the host copy written into this
     * layer's ROW PLANE through the id space's block -> row map instead of the mirror. Declared when
     * the core runs the NVMe tier with NOMIRROR (kv_store_rows_on) and the plugin has the row;
     * when it is set the fused prologue store is NOT used, so the standalone store can issue it.
     * Under it the mirror is never written, and the row is device-written before the resolve reads
     * it -- the ordering that makes the ahead-issued step exact. */
    rad_op     op_kv_stream_rows = 0;
    /* kv_resolve: this layer's selection made resident and rewritten as ring slots, issued before
     * each sparse launch. */
    rad_op     op_resolve = 0;
    /* The output gate as `sigmoid` then `mul`: the bf16-linear form (Geom::w_bf16), and with fp8
     * linears the chain gate_quant_fp8 fuses, where it is not served. `gate` is the sigmoid's
     * output (the wire's with bf16 linears, the block's own otherwise) and `q_gate` the chain's
     * quantiser (no op with bf16 linears). */
    rad_op     op_sig = 0, op_mul = 0;
    rad_buf    gate = 0;
    QuantFP8   q_gate{};
    rad_op     op_ar = 0, op_add = 0;
    rad_op     op_fill = 0;                                  /* the attention-zero rank: see declare */
    /* The next block absorbs this block's closing all-reduce, so this one must not issue it.
     * Counterpart of `ar_in` (this block's norm absorbs the predecessor's); separate because a
     * block is declared without knowing what follows. Both sides ask ar_fused_ok(g, T), so they
     * agree on whether the collective was issued. */
    bool ar_out = false;
    /* Which wires that consumer takes (ArOut, rad_fp8.h): the norm's by default, or a gated
     * residual's own (HyperConn::ar_take). Set before declare; both sides then ask
     * ar_taken(g, T, ar_out, ar_out_take). */
    int  ar_out_take = kArOutNorm;

    /* `fold`: the previous block left its delta in `w.h.x` for this norm to add. `add_out`: the
     * next block will not add, so this one issues the trailing add. See rad_fp8.h. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 int64_t rotary_dim, const Wire& wire, const Src& src,
                 bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    /* Stores the pass's K and V exactly as step() does, with no query, attention or output. Used
     * by passes that only leave layer state behind, such as the MTP head's history pass over a
     * prompt chunk with no drafting row. */
    void store_kv(RadCtx* c, const RadBatch* batch) const;
    /* The layer's cache store, before its resolve and attention: `kv_store`, or for a streamed
     * group the stage wait and `kv_store_streamed`. */
    void store_cache(RadCtx* c, const RadKVGroupBatch* kvb, const int32_t* slot, int64_t T) const;
    /* A staged pass reads the pool at block-id identity, while the streamed store writes only
     * where the residency map names a ring slot (none before the group's first decode). This
     * stores the same bytes at identity, after the mirror writer. */
    void store_stage_identity(RadCtx* c, const int32_t* slot, int64_t T) const;

    /* The block's tail, declared last by every rank: the all-reduce and the trailing add. */
    int  declare_out(RadBuilder* b, bool add_out);
    /* `own_ar` false: the caller issues the all-reduce itself (GdnFP8::step says when). */
    void step(RadCtx* c, const RadBatch* batch, bool own_ar = true,
              ArPieces* pieces = nullptr) const;
    bool issues_ar(int64_t T) const { return op_ar && !ar_taken(g, T, ar_out, ar_out_take); }
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;

    /* Whether step() with `own_ar` false runs the dense path a piece at a time over a caller's
     * normed pieces (ArPieces::in_ready): one prefill sequence in two pieces, each the chunk a
     * span of 1 makes, on the unfused prologue with one rotary component per token (every token's
     * components agree, so plane 0 of an M-RoPE batch's positions is each token's position) and
     * the gate quantised by gate_quant_fp8. A streamed group never takes it: the pieces path's
     * plain store never writes the host mirror. */
    bool takes_pieces(const RadBatch* batch, const ArPieces* pieces) const {
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        return pieces && pieces->in_ready && pieces->cu && pieces->cuts(T) && pieces->last_ok(T) &&
               T <= 2 * pieces->rows && !op_add && !op_fill && op_gq && !op_sig && !qsa_sel &&
               batch->n_seq == 1 && batch->phase == RAD_PHASE_PREFILL &&
               !(T <= qk_fuse_now(fused_rows)) && batch->positions && !rope_mixed(batch) &&
               kvb && !kvb->stream && kvb->slot_mapping && kvb->block_table && kvb->seqused;
    }
};

inline int AttnGatedFP8::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                 rad_kvgroup group, int64_t rotary_dim, const Wire& wire,
                                 const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_) {
    g = geom; w = wire; layer = l;
    ar_out = ar_out_; kv = group; n_rot = rotary_dim;

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();
    const int64_t qg_dim = 2 * q_dim;

    /* Row spans, in the container's unsharded rows, used where the even shard is the wrong cut.
     *
     * Above the KV head count geom_from replicates KV heads (rad_arch.h): with 2 KV heads at
     * head_dim 256 and 4 ranks, the k/v entry is 512 rows and ranks 0-1 take [0, 256), ranks 2-3
     * [256, 512), where the even shard would hand rank 2 half a head. The scale plane takes the
     * same span in 128-blocks; kv_off is a multiple of head_dim, so it never cuts a block. At
     * world <= n_head_kv_all the span stays 0/0 and the even shard applies.
     *
     * Under a smaller attention world (Geom::attn_world) q|gate and the output also take this
     * rank's heads [attn_rank * n_head, +n_head) as a span. An attention-zero rank declares none
     * of them (see the `fill` below). */
    const bool    a_spanned  = g.attn_world != g.world;
    const bool    kv_spanned = g.world > g.n_head_kv_all || a_spanned;
    const int64_t kv_span_lo = kv_spanned ? g.kv_off : 0;
    const int64_t kv_span_hi = kv_spanned ? g.kv_off + kv_dim : 0;
    const int64_t qg_span_lo = a_spanned ? g.attn_rank * qg_dim : 0;
    const int64_t qg_span_hi = a_spanned ? (g.attn_rank + 1) * qg_dim : 0;
    const int64_t o_span_lo  = a_spanned ? g.attn_rank * q_dim : 0;
    const int64_t o_span_hi  = a_spanned ? (g.attn_rank + 1) * q_dim : 0;

    if (n_rot <= 0 || n_rot > g.head_dim || (n_rot & 1)) {
        fprintf(stderr, "radiance: rotary_dim %lld is not an even width inside head_dim %lld\n",
                (long long)n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    /* `src.norm == nullptr`: the architecture prepares the input. A pre-norm block owns its norm
     * (rad_fp8.h's NormQuantFP8: add the previous delta, normalise, quantise). In a gated-residual
     * model, rad_block_hc.h's `hc_read` produces the block input from a 4x wider stream, so this
     * block takes `wire.h` as already normed and quantised and declares no norm weight.
     *
     * `ar_in` is refused in that mode: the fused all-reduce lives inside the norm, so it would be
     * silently dropped. The caller emits a standalone collective instead (`add_out`/`ar_out`). */
    ext_in = (src.norm == nullptr);
    if (ext_in) {
        if (!w.h.x || (!g.w_bf16 && (!w.h.q || !w.h.s)) || ar_in != kArNone) return RAD_E_INVAL;
        if (g.w_bf16 && !w.gate) return RAD_E_INVAL;
    } else {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src.norm));
        w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));
    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* One norm+quantise op feeds all three input projections (rad_fp8.h: NormQuantFP8). */
    if (!ext_in)
        RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                                  fold ? w.x : 0, 0, ar_in));

    /* An attention-zero rank holds no heads, so its output projection contributes zero to the
     * reduce. Its output wire is zeroed by one `fill` instead of running projections on zero
     * weights (and it keeps no KV pool, rad_kv_group_zero). The all-reduce and residual add run as
     * usual, and the norm above stays because a pre-norm block's `fold` and `ar_in` live in it. */
    if (g.attn_zero) {
        op_fill = rw(b, RAD_OP(b, "fill",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {}, {w.h.x});
        return declare_out(b, add_out);
    }
    RAD_ARCH_TRY(qg.declare(b, nm, g, nm.f("blk.%d.attn_qg", l), qg_dim, g.n_embd,
                            RAD_SHARD_ROW, grp_layer(l), { src.qg }, w.h, w.qg,
                            0, {}, qg_span_lo, qg_span_hi));
    RAD_ARCH_TRY(kp.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                            RAD_SHARD_ROW, grp_layer(l), { src.k }, w.h, w.k,
                            0, {}, kv_span_lo, kv_span_hi));
    RAD_ARCH_TRY(vp.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                            RAD_SHARD_ROW, grp_layer(l), { src.v }, w.h, w.v,
                            0, {}, kv_span_lo, kv_span_hi));

    /* The fused prologue (qk norms + rope + q|gate split) is a probe; the four unfused ops below
     * are declared either way and run when it does not resolve. Its schema takes a precomputed
     * cos/sin table instead of `theta`: `rope_table` fills `w.cos_sin` once a step for every
     * layer, and without a table the fusion is not requested.
     *
     * The kernel rotates NeoX pairs and has no `mode`. M-RoPE qualifies because the table is
     * filled at one component per token, which is exact when the components agree; step() takes
     * the fused path only then.
     *
     * No `gate_out` is passed: `gate_quant_fp8` reads the gate in place in the interleaved
     * projection.
     *
     * Bit-identical to the unfused ops, asserted in r4d_selftest: the kernel rounds the norm output
     * to bf16 before rotating and reproduces `r4d_rmsnorm_bf16`'s sum-of-squares order element by
     * element. A ULP-level difference would shift the engine's transcript within a few dozen
     * steps. */
    const bool rope_neox = !std::strcmp(mode, "neox") || !std::strcmp(mode, "mrope") || g.rope_mc;
    fused_rows = qk_fuse_rows(g);
    if (w.cos_sin && rope_neox && fused_rows > 0 && rad_op_declared(b, "qk_norm_rope_gate"))
        op_fused = rw(b, RAD_OP(b, "qk_norm_rope_gate",
                         RAD_PARAMS(RAD_RANGE("M", 1, fused_rows), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head", g.n_head),
                                    RAD_INT("n_head_kv", g.n_head_kv), RAD_INT("rot", n_rot),
                                    RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                    RAD_F64("wadd", g.wadd_qk), RAD_INT("cs_f32", 1)),
                         RAD_WEIGHTS(w_q_norm, w_k_norm)),
                     {w.qg, w.k, w.cos_sin}, {w.q, w.k});

    op_q_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_q_norm)),
                   {w.qg}, {w.q});
    op_k_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_k_norm)),
                   {w.k}, {w.k});
    op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                   {w.q}, {w.q});
    op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                   {w.k}, {w.k});

    /* Declared before kv_store, which reads back the resolved `block_size`
     * (rad_block_attn_gated.h). */
    op_attn = decl_attn(b, g, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", 0),
                                RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", kv_block > 0 ? kv_block : (int64_t)RAD_KV_BLOCK),
                                /* The sparse path issues one row per query, so the split-KV
                                 * scratch is sized for the widest launch (kQsaRows). */
                                RAD_INT("max_seqs", (qsa_sel && qsa_sequ) ? qsa_rows()
                                                                          : g.max_seqs),
                                RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS);
    /* The QSA selection buffers must be declared as reads of this op. Otherwise their last use is
     * `qsa_select`, the arena may overlay another buffer, and the attention reads garbage page
     * ids: an aperture violation outside the cache. rad_op_reads rather than rw() because the list
     * depends on whether the layer has an indexer. */
    if (op_attn) {
        const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, qsa_nsel };
        rad_op_reads(b, op_attn, rd,
                     (qsa_sel && qsa_sequ) ? (qsa_nsel ? 4 : 3) : 1);
        rad_op_writes(b, op_attn, &w.attn.x, 1);
    }
    {   /* fn4 att_bi 3: the dense decode twin (split_rows 1), under RADIANCE_FN4_BIDEC (default RADIANCE_FN4_X3DUAL) */
        const char* e = std::getenv("RADIANCE_FN4_BIDEC");
        if (!e || !*e) e = std::getenv("RADIANCE_FN4_X3DUAL");
        if (op_attn && e && *e && *e != '0' && g.max_spec > 0 && rad_op_declared(b, "attn_paged_pin")) {
            /* the decode band only (1 + n_spec rows a sequence): attn_paged_pin has decode rows alone */
            op_attn_bi = decl_attn(b, g, "attn_paged_pin",
                             RAD_PARAMS(RAD_RANGE("q_len", 1, 1 + g.max_spec), RAD_INT("head_dim", g.head_dim),
                                        RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                        RAD_INT("window", 0),
                                        RAD_INT("n_head", g.n_head),
                                        RAD_INT("block_size", kv_block > 0 ? kv_block : (int64_t)RAD_KV_BLOCK),
                                        RAD_INT("max_seqs", g.max_seqs),   /* fn4 KVCAP C2: a run of decode sequences */
                                        RAD_INT("max_ctx", g.max_ctx),
                                        RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype),
                                        RAD_INT("split_rows", 1)),
                             RAD_NOWEIGHTS);
            if (op_attn_bi) {
                bi_seqs = g.max_seqs;
                const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, qsa_nsel };
                rad_op_reads(b, op_attn_bi, rd,
                             (qsa_sel && qsa_sequ) ? (qsa_nsel ? 4 : 3) : 1);
                rad_op_writes(b, op_attn_bi, &w.attn.x, 1);
            }
        }
    }

    /* The resolve belongs here rather than in the indexer: it must follow this layer's store,
     * since a block copied in from the mirror has to carry this step's tokens. Its band is the
     * step's widest launch and its row `qsa_topk + 1` wide, as the attention declares. */
    if (qsa_sel && qsa_nsel)
        op_resolve = kv_resolve_declare(b, g, kv, qsa_sel, qsa_nsel, qsa_topk + 1);

    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    /* The streamed store: kv_store's operands and parameters plus the residency map and the layer's
     * mirror row, which the batch carries (store_cache). `block_size` does not bind the group;
     * `attn_paged` already has. Only for a layout with a row (kv_store_streamed_dtype). */
    if (kv_store_streamed_dtype(g.kv_dtype) && rad_op_declared(b, "kv_store_streamed"))
        op_kv_stream = rw(b, RAD_OP(b, "kv_store_streamed",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                        RAD_INT("head_dim", g.head_dim),
                                        RAD_INT("n_head_kv", g.n_head_kv),
                                        RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                        RAD_STR("kv_dtype", g.kv_dtype)),
                             RAD_NOWEIGHTS),
                         {w.k, w.v}, {});

    /* The fused prologue with the cache store folded in: a k head's block already holds its
     * token's rotated k, so it also writes k and v into the cache, byte-identical to kv_store.
     * Declared here because the cache block size is read back from the attention op above.
     * Resolves for E4M3 and bf16 caches. */
    if (op_fused && rad_op_declared(b, "qk_norm_rope_gate_kv_store"))
        op_fused_kv = rw(b, RAD_OP(b, "qk_norm_rope_gate_kv_store",
                            RAD_PARAMS(RAD_RANGE("M", 1, fused_rows),
                                       RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head),
                                       RAD_INT("n_head_kv", g.n_head_kv), RAD_INT("rot", n_rot),
                                       RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                       RAD_F64("wadd", g.wadd_qk), RAD_INT("cs_f32", 1),
                                       RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                       RAD_STR("kv_dtype", g.kv_dtype)),
                            RAD_WEIGHTS(w_q_norm, w_k_norm)),
                         {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});

    /* The tier's store (S6), when the core runs it: declared beside the mirror form so store_cache
     * can pick it. A plugin without the row leaves the mirror form, and the core's tier refuses to
     * run NOMIRROR without it (the mirror would be the only host copy). */
    if (kv_store_rows_on() && kv_store_streamed_dtype(g.kv_dtype) &&
        rad_op_declared(b, "kv_store_streamed_rows"))
        op_kv_stream_rows = rw(b, RAD_OP(b, "kv_store_streamed_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                         RAD_INT("head_dim", g.head_dim),
                                         RAD_INT("n_head_kv", g.n_head_kv),
                                         RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                         RAD_STR("kv_dtype", g.kv_dtype)),
                              RAD_NOWEIGHTS),
                           {w.k, w.v}, {});

    /* The fold for a streamed group: also writes the mirror and consults the residency map, whose
     * operands are added at issue. Gated on the same layouts, and NOT declared when the tier's row
     * store is armed: the fused form has no row operand, so using it would keep writing the mirror. */
    if (op_fused && !op_kv_stream_rows && kv_store_streamed_dtype(g.kv_dtype) &&
        rad_op_declared(b, "qk_norm_rope_gate_kv_store_streamed"))
        op_fused_stream = rw(b, RAD_OP(b, "qk_norm_rope_gate_kv_store_streamed",
                            RAD_PARAMS(RAD_RANGE("M", 1, fused_rows),
                                       RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head),
                                       RAD_INT("n_head_kv", g.n_head_kv), RAD_INT("rot", n_rot),
                                       RAD_STR("q_dtype", g.dtype), RAD_F64("eps", g.eps),
                                       RAD_F64("wadd", g.wadd_qk), RAD_INT("cs_f32", 1),
                                       RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                       RAD_STR("kv_dtype", g.kv_dtype)),
                            RAD_WEIGHTS(w_q_norm, w_k_norm)),
                         {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});

    /* Output gate, multiply and quantiser in one pass (`gate_quant_fp8`); at decode the dispatch
     * gaps between three small ops are comparable to the work. Each row is a (token, head) pair:
     * the gate is a fixed stride inside [q|gate], the attention output is contiguous, and the
     * [T * n_head, head_dim / 128] scale plane is byte-identical to the [T, q_dim / 128] the out
     * projection reads.
     *
     * The bf16 product is still written to `w.attn.x` and the codes are taken over it
     * (r4d_fused_quant_fp8.hip says why). The codes operand's dtype picks the quantiser, int8 when
     * the out projection is fed int8 (ActFP8::q8_fed). Serves prefill and decode: there is no
     * cross-row reduction.
     *
     * With bf16 linears (Geom::w_bf16) the gate is the plain `sigmoid` + `mul` pair instead.
     *
     * Where no loaded library declares gate_quant_fp8, or it does not resolve, the fp8 block runs
     * the chain it fuses: the gate into a buffer of its own, the multiply, then the activation
     * quantiser, which write what the fused op writes. A head of whole 128-column blocks makes
     * the quantiser's [T, q_dim / 128] scale plane the fused op's [T * n_head, head_dim / 128]. */
    auto gate_pair = [&](rad_buf out) {
        gate = out;
        op_sig = rw(b, RAD_OP(b, "sigmoid",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                   RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.qg}, {gate});
        op_mul = rw(b, RAD_OP(b, "mul",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.attn.x, gate}, {w.attn.x});
        return op_sig && op_mul ? RAD_OK : RAD_E_INVAL;
    };
    if (g.w_bf16) {
        RAD_ARCH_TRY(gate_pair(w.gate));
    } else {
        /* Rotated int8 codes (ActFP8::q8_rot): gate_had_quant_i8g, had_quant_act_i8g's codes. */
        const char* gq = w.attn.q8_rot ? "gate_had_quant_i8g" : "gate_quant_fp8";
        if (rad_op_declared(b, gq))
            op_gq = rw(b, RAD_OP(b, gq,
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                      RAD_INT("n", g.head_dim), RAD_INT("group", RAD_FP8_BLOCK),
                                      RAD_STR("dtype", g.dtype), RAD_STR("act", "sigmoid")),
                           RAD_NOWEIGHTS),
                       {w.qg, w.attn.x}, {w.attn.cq(), w.attn.cs(), w.attn.x});
        if (!op_gq && g.head_dim % RAD_FP8_BLOCK == 0) {
            RAD_ARCH_TRY(gate_pair(decl_b(b, nm.f("blk.%d.attn_gate", l), g.act_dtype,
                                          {g.max_tok, q_dim})));
            RAD_ARCH_TRY(q_gate.declare(b, g, w.attn, q_dim));
            if (!q_gate.op) return RAD_E_INVAL;
        }
    }

    /* On the sparse path the gate is applied inside the attention's split-KV merge: each launch
     * row is one (token, head) at q_len 1, and the merge already holds the head_dim values the gate
     * and quantiser read, so one op merges, gates, rounds and quantises (byte-identical to the
     * pair). Declared only with a selection: the dense path also uses the prefill kernel, which
     * has no merge. */
    if (op_attn && qsa_sel && qsa_sequ && !g.w_bf16 && !w.attn.q8_rot &&
        rad_op_declared(b, "attn_paged_gate_quant")) {
        op_attn_gq = RAD_OP(b, "attn_paged_gate_quant",
                            RAD_PARAMS(RAD_INT("q_len", 1), RAD_INT("head_dim", g.head_dim),
                                       RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                       RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                       RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                       RAD_INT("max_seqs", qsa_gq_rows()),
                                       RAD_INT("max_ctx", g.max_ctx),
                                       RAD_STR("q_dtype", g.dtype),
                                       RAD_STR("kv_dtype", g.kv_dtype),
                                       RAD_INT("group", RAD_FP8_BLOCK),
                                       RAD_STR("act", "sigmoid")),
                            RAD_NOWEIGHTS);
        if (op_attn_gq) {
            const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, w.qg };
            const rad_buf wr[3] = { w.attn.x, w.attn.cq(), w.attn.cs() };
            RAD_ARCH_TRY(rad_op_reads (b, op_attn_gq, rd, 4));
            RAD_ARCH_TRY(rad_op_writes(b, op_attn_gq, wr, 3));
        }
        const char* e = std::getenv("RADIANCE_FN4_BIDEC");
        if (!e || !*e) e = std::getenv("RADIANCE_FN4_X3DUAL");
        if (op_attn_gq && e && *e && *e != '0' && g.max_spec > 0) {
            gq_bi_qd = 1 + g.max_spec;
            op_attn_gq_bi = RAD_OP(b, "attn_paged_gate_quant",
                                RAD_PARAMS(RAD_INT("q_len", 1), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                           RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                           RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                           RAD_INT("max_seqs", kGqBiRows),
                                           RAD_INT("max_ctx", g.max_ctx),
                                           RAD_STR("q_dtype", g.dtype),
                                           RAD_STR("kv_dtype", g.kv_dtype),
                                           RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("act", "sigmoid"),
                                           RAD_INT("split_rows", gq_bi_qd)),
                                RAD_NOWEIGHTS);
            if (op_attn_gq_bi) {
                const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, w.qg };
                const rad_buf wr[3] = { w.attn.x, w.attn.cq(), w.attn.cs() };
                RAD_ARCH_TRY(rad_op_reads (b, op_attn_gq_bi, rd, 4));
                RAD_ARCH_TRY(rad_op_writes(b, op_attn_gq_bi, wr, 3));
            }
            /* att_bi 6: the depth-3 law at every depth (kGqBiPin); the same op where the start's depth is 3 */
            if (op_attn_gq_bi && gq_bi_qd == kGqBiPin) {
                op_attn_gq_pin = op_attn_gq_bi;
            } else if (op_attn_gq_bi) {
                op_attn_gq_pin = RAD_OP(b, "attn_paged_gate_quant",
                                    RAD_PARAMS(RAD_INT("q_len", 1), RAD_INT("head_dim", g.head_dim),
                                               RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                               RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                               RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                               RAD_INT("max_seqs", kGqBiRows),
                                               RAD_INT("max_ctx", g.max_ctx),
                                               RAD_STR("q_dtype", g.dtype),
                                               RAD_STR("kv_dtype", g.kv_dtype),
                                               RAD_INT("group", RAD_FP8_BLOCK),
                                               RAD_STR("act", "sigmoid"),
                                               RAD_INT("split_rows", kGqBiPin)),
                                    RAD_NOWEIGHTS);
                if (op_attn_gq_pin) {
                    const rad_buf rd[4] = { w.q, qsa_sel, qsa_sequ, w.qg };
                    const rad_buf wr[3] = { w.attn.x, w.attn.cq(), w.attn.cs() };
                    RAD_ARCH_TRY(rad_op_reads (b, op_attn_gq_pin, rd, 4));
                    RAD_ARCH_TRY(rad_op_writes(b, op_attn_gq_pin, wr, 3));
                }
            }
        }
    }

    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), { src.o }, w.attn, w.h.x,
                           0, {}, o_span_lo, o_span_hi));
    return declare_out(b, add_out);
}

inline int AttnGatedFP8::declare_out(RadBuilder* b, bool add_out) {
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h.x}, {w.h.x});
    /* The same collective for a caller that runs it beside other work (issue_ar, a pipelined
     * prefill): at `overlap` 1 it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && ar_overlap > 0)
        op_ar_ov = rw(b, RAD_OP(b, "all_reduce",
                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                     RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                     RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                     RAD_INT("min_bytes", g.wire_min_bytes),
                                     RAD_INT("overlap", ar_overlap)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {w.h.x});

    /* Only when the next block's norm will not add (rad_fp8.h: NormQuantFP8). */
    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h.x}, {w.x});

    return RAD_OK;
}

inline void AttnGatedFP8::store_stage_identity(RadCtx* c, const int32_t* slot, int64_t T) const {
    /* Qwen build lane, lever KVSC: on the slot view the pass's own tokens go where its attention reads them -- the slots the
     * core translated for this pass (rad_kv_stage_slots); null on every other pass: the batch's own slots, as before */
    const int32_t* ss = rad_kv_stage_slots(c, kv);
    RAD_ISSUE_N(c, op_kv_store, T, brows(w.k, T), brows(w.v, T), praw(ss ? ss : slot, RAD_I32, T),
                kv_cache(kv, layer));
}

inline void AttnGatedFP8::store_cache(RadCtx* c, const RadKVGroupBatch* kvb,
                                      const int32_t* slot, int64_t T) const {
    if (!kvb || !kvb->stream) {
        RAD_ISSUE(c, op_kv_store,
                  brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
        return;
    }
    /* A streamed group writes its host mirror, and the ring slot only where the block is resident
     * (docs/OPS.md "kv_store_streamed"). kv_store alone would treat a block id as a ring slot, so
     * a build without the streamed store fails the step. */
    const int sv = kv_stage_wait_view(c, kv, kvb, layer);
    const bool staged = sv != 0;
    const KVStreamLayer L = kv_stream_layer(c, kv, layer, kvb);
    if (!op_kv_stream || !L.host || L.blocks <= 0) {
        rad_step_fail(c, "kv streaming: this layer's KV group streams but the build has no "
                         "kv_store_streamed row to write its host mirror with");
        return;
    }
    /* The tier's row form (S6): the host copy is this layer's ROW PLANE, addressed through the id
     * space's block -> row map; the ring write and its ordering are the mirror form's. The engine
     * reserved a row for every block this step writes, so a -1 cannot occur for a written token;
     * if the view cannot answer, the step fails by name rather than writing nowhere. */
    if (op_kv_stream_rows) {
        int64_t n_rows = 0;
        const uint8_t* plane = nullptr;
        const int32_t* rowmap = kv_resolve_rows_view(L.st, L.li, &n_rows, &plane);
        if (!rowmap || !plane || n_rows <= 0) {
            rad_step_fail(c, "nvme kv tier: RADIANCE_KV_NVME_NOMIRROR is set and this layer has no "
                             "row plane: the step cannot write its KV");
            return;
        }
        RAD_ISSUE(c, op_kv_stream_rows,
                  brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  sv >= 2 ? kv_cache_ring(kv, layer) : kv_cache(kv, layer),
                  praw(L.res, RAD_I32, L.blocks), praw2(plane, RAD_U8, n_rows, L.bbytes),
                  praw(rowmap, RAD_I32, L.blocks));
        if (staged) store_stage_identity(c, slot, T);
        return;
    }
    /* fn4 kvs_apart: on a stage funded beside the ring the streamed store writes the RING (resident blocks) and the
     * mirror; the stage takes this step's tokens at identity below. Aliased (sv 1), the operand is the active view. */
    RAD_ISSUE(c, op_kv_stream,
              brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), sv >= 2 ? kv_cache_ring(kv, layer) : kv_cache(kv, layer),
              praw(L.res, RAD_I32, L.blocks), praw2(L.host, RAD_U8, L.blocks, L.bbytes));
    if (staged) store_stage_identity(c, slot, T);
}

inline void AttnGatedFP8::store_kv(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (!ext_in) nq_h.step(c, T);
    if (op_fill) return;                /* the attention-zero rank holds no heads to store */
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    kp.step(c, w.h, w.k, T);
    vp.step(c, w.h, w.v, T);
    RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
    RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    store_cache(c, kvb, slot, T);
}

inline void AttnGatedFP8::step(RadCtx* c, const RadBatch* batch, bool own_ar,
                               ArPieces* pieces) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;

    const int64_t T = batch->n_tok;

    /* One prefill sequence in two pieces over the caller's normed input (takes_pieces): the
     * projections, prologue, cache store, attention, gate and out projection of the first piece,
     * then the second's, so the first piece's reduction runs beside all of the second piece's
     * work. Each piece is the chunk a span of 1 makes: its rows, its positions, its slots, and an
     * attention over its own query bounds (ArPieces::cu) that sees the cache up to its own end --
     * the first piece's position after its last row, the step's seqused for the second, which
     * reads the first piece's keys from the cache as a later chunk would. */
    if (!own_ar && takes_pieces(batch, pieces)) {
        const int64_t R = pieces->rows, hd = g.head_dim, qw = g.q_dim();
        const int64_t qgw = g.n_head * 2 * hd, kvw = g.n_head_kv * hd;
        const int64_t tpitch = kvb->block_table_pitch;
        for (int64_t p = 0; p < 2; ++p) {
            const int64_t r0 = p == 0 ? 0 : R;
            const int64_t n  = p == 0 ? R : T - R;
            const int32_t* pos = (batch->rope_pos ? batch->rope_pos : batch->positions) + r0;
            qg.step(c, w.h, w.qg, T, r0, n);
            kp.step(c, w.h, w.k,  T, r0, n);
            vp.step(c, w.h, w.v,  T, r0, n);
            RAD_ISSUE_N(c, op_q_norm, n * g.n_head,
                        bcol_at(w.qg, r0, qgw, 0, hd, n), RAD_W(w_q_norm),
                        brow_slice(w.q, r0, n, qw));
            RAD_ISSUE_N(c, op_k_norm, n * g.n_head_kv,
                        brow_slice(w.k, r0, n, kvw), RAD_W(w_k_norm),
                        brow_slice(w.k, r0, n, kvw));
            RAD_ISSUE_N(c, op_rope_q, n, brow_slice(w.q, r0, n, qw), praw(pos, RAD_I32, n));
            RAD_ISSUE_N(c, op_rope_k, n, brow_slice(w.k, r0, n, kvw), praw(pos, RAD_I32, n));
            RAD_ISSUE_N(c, op_kv_store, n,
                        brow_slice(w.k, r0, n, kvw), brow_slice(w.v, r0, n, kvw),
                        praw(slot + r0, RAD_I32, n), kv_cache(kv, layer));
            RAD_ISSUE_N(c, op_attn, n,
                        brows(w.q, T), kv_cache(kv, layer), praw2(table, RAD_I32, 1, tpitch),
                        praw(p == 0 ? batch->positions + R : used, RAD_I32, 1),
                        RAD_NONE, RAD_NONE, praw(pieces->cu + p, RAD_I32, 2),
                        brows(w.attn.x, T));
            RAD_ISSUE_N(c, op_gq, n * g.n_head,
                        bcol_at(w.qg, r0, qgw, hd, hd, n), brow_slice(w.attn.x, r0, n, qw),
                        brow_slice(w.attn.cq(), r0, n, qw),
                        brow_slice(w.attn.cs(), r0, n, fp8_blocks(qw)),
                        brow_slice(w.attn.x, r0, n, qw));
            o.step(c, w.attn, w.h.x, T, r0, n);
            if (p == 0) pieces->hand(r0, n);
        }
        return;
    }

    if (!ext_in) nq_h.step(c, T);
    if (op_fill) {
        /* Attention-zero rank: zero output, then the reduce and the residual. */
        RAD_ISSUE_N(c, op_fill, T, brows(w.h.x, T));
        if (own_ar && op_ar && !ar_taken(g, T, ar_out, ar_out_take))
            RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
        if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
        return;
    }
    qg.step(c, w.h, w.qg, T);
    kp.step(c, w.h, w.k,  T);
    vp.step(c, w.h, w.v,  T);

    /* Fused or unfused prologue. The fused kernel takes the whole [q|gate] projection and splits it
     * itself, and rotates k in place like the unfused ops. It reads one rotary component per
     * token, so a pass with media tokens (differing components) takes the unfused path with the
     * full [3, T] positions. */
    const bool fuse_ok = T <= qk_fuse_now(fused_rows) && !rope_mixed(batch);   /* fn4 BI wide bit 8: the band now */
    /* A streamed group folds the streamed store into the prologue instead (op_fused_stream); one
     * whose layer has no mirror row leaves the store to store_cache, which fails the step. */
    const bool streamed = kvb && kvb->stream;
    const bool fused_kv = op_fused_kv && fuse_ok && !streamed;
    const KVStreamLayer L = streamed && op_fused_stream && fuse_ok
                                ? kv_stream_layer(c, kv, layer, kvb) : KVStreamLayer{};
    const bool folded_stream = L.host && L.blocks > 0;
    if (folded_stream) {
        /* The prologue is the store, so the stage copy must land before it (kv_stage_wait). */
        const int sv = kv_stage_wait_view(c, kv, kvb, layer);
        const bool staged = sv != 0;
        RAD_ISSUE_N(c, op_fused_stream, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), RAD_NONE,
                    brows(w.v, T), praw(slot, RAD_I32, T), sv >= 2 ? kv_cache_ring(kv, layer) : kv_cache(kv, layer),
                    praw(L.res, RAD_I32, L.blocks), praw2(L.host, RAD_U8, L.blocks, L.bbytes));
        if (staged) store_stage_identity(c, slot, T);
    } else if (fused_kv) {
        RAD_ISSUE_N(c, op_fused_kv, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), RAD_NONE,
                    brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else if (op_fused && fuse_ok) {
        RAD_ISSUE_N(c, op_fused, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), RAD_NONE);
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head,
                    bcol(w.qg, 0, g.head_dim, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv,
                    brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    }

    if (!fused_kv && !folded_stream) store_cache(c, kvb, slot, T);

    /* Sparse attention issues one row per query. `attn_paged` indexes its block table and length
     * by row, and a row need not be a sequence, so T queries issued as T rows of q_len 1, each with
     * its own selection and `seqused`, is per-query sparse attention; at decode T is the sequence
     * count.
     *
     * Below `qsa_exact_to` the dense path gives the same result more cheaply (see the field);
     * `max_ctx_len` is a host-side bound the batch already carries.
     *
     * Launches are chunked because the split-KV scratch is sized at declare from `max_seqs` and
     * `q_len` (rows = max_seqs * q_len_max * heads); more rows are refused as RAD_E_SCRATCH at
     * issue. Rows of q_len 1 up to the declared max_seqs always fit. */
    const int64_t reach  = (int64_t)batch->max_ctx_len + batch->max_q_len;
    /* A pass on a streamed group's ring (a ring smaller than the id space, and not staged) must
     * take the sparse path: on the ring a block id is not a pool address, so the dense path would
     * read ring slots as pages. `T == n_seq` alone misses a verify pass, whose T is
     * n_seq x (1 + n_spec), on a context under qsa_exact_to. A ring that covers the context keeps
     * the dense path, where ids and slots coincide. */
    const RadKVStream* st = kvb ? kvb->stream : nullptr;
    const int64_t st_blocks =
        (st && st->block_bytes > 0) ? st->host_layer_stride / st->block_bytes : 0;
    const bool ring_addressed = st && st->slots > 0 && st_blocks > 0 && st->slots < st_blocks;
    const bool ring_bound = ring_addressed && !kv_stage_layer(c, kv, kvb, layer);
    /* Qwen loop Form A step (1), lever RIDE (RADIANCE_FN4_KVS_RIDE, core/kvstream/plan.h): a staged MIXED pass whose stage
     * holds only the prefill sequences' blocks (rad_kv_stage_layer answers 3) -- its decode rows resolve their selection on
     * the ring and attend on the ring operand (kept current by the stores beside an apart stage), in their alone launches */
    const bool ride = ring_addressed && !ring_bound && kv_stage_wait_view(c, kv, kvb, layer) == 3;
    /* lever RIDE: a riding pass is sparse at every reach (its decode rows are ring-bound as alone; the per-sequence launches
     * below give each prefill sequence its alone path); the selection is emitted every step (QsaBlock emit_sel) */
    const bool    sparse = qsa_sel && qsa_sequ &&
                           (ring_bound || ride || T == batch->n_seq || qsa_exact_to <= 0 ||
                            reach > qsa_exact_to);
    const bool gated = sparse && op_attn_gq;
    /* A streamed group's selection, per launch: make the rows' blocks resident and rewrite `sel`
     * as ring slots, after this layer's store (a block copied in from the mirror must carry this
     * step's tokens) and before the attention. A pass on the stage view leaves `sel` as block ids
     * and never resolves, so a prefill cannot overflow the ring. */
    const KVStreamLayer res_l = op_resolve ? kv_stream_layer(c, kv, layer, kvb) : KVStreamLayer{};
    auto resolve_sel = [&](int64_t off, int64_t rows) {
        if (kv_stage_layer(c, kv, kvb, layer)) return;
        if (!res_l.host || res_l.blocks <= 0 || res_l.slots <= 0 || rows <= 0) return;
        kv_resolve_issue(c, op_resolve, res_l, brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                         brow_slice(qsa_nsel, off, rows, 1), kv, layer, rows);
    };
    /* lever RIDE: a decode sequence's rows of a riding pass, on the ring although the layer is staged -- a missed block is
     * copied into the RING (the pass's active view is the stage; fn4_ride_stagedst_flag 1 = the defect: into the stage) */
    auto resolve_ring = [&](int64_t off, int64_t rows) {
        if (!res_l.host || res_l.blocks <= 0 || res_l.slots <= 0 || rows <= 0) return;
        kv_resolve_issue(c, op_resolve, res_l, brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                         brow_slice(qsa_nsel, off, rows, 1), kv, layer, rows,
                         fn4_ride_stagedst_flag().load(std::memory_order_relaxed) == 0);
    };
    if (ride && (!op_resolve || !res_l.host || res_l.blocks <= 0 || res_l.slots <= 0 || !qsa_sel || !qsa_nsel)) {
        rad_step_fail(c, "kv streaming: lever RIDE (RADIANCE_FN4_KVS_RIDE): a riding pass's decode rows need the ring's "
                         "kv_resolve and the sparse selection, which this layer does not have");
        return;
    }
    /* fn4 att_bi (12.11.2026, 193's trace: L03.att first-differing in 12 of 20 pf probes): the sparse / dense choice is the
     * step's (reach = the longest sequence), so a short sequence beside a long one takes the sparse path where it alone takes
     * the dense one. Under att_bi each sequence takes the path its alone step would: sparse (gated, per row, its rows only)
     * when its own context passes qsa_exact_to or it has one row, else dense in a launch shaped as its alone step's, with
     * the gate over its rows. Only when the step mixes both; a pipelined piece pass and a ring-bound pass keep today's. */
    const int abf0 = fn4_attbi_flag().load(std::memory_order_relaxed);
    /* fn4 kvs_bi bit 1: a streamed group's decode sequences in their alone (sparse, own-launch) form, ring or stage */
    const bool kvs_alone = ring_addressed && ((fn4_kvsbi_flag().load(std::memory_order_relaxed) & 1) != 0 || ride);
    /* att_bi 5: a dense step through the same per-sequence launches (its 1-row sequences sparse, as alone; the selection
     * is computed every step); not with a streamed group (the dense path stages the layer itself) */
    const bool dense_bi = !sparse && abf0 >= 5 && qsa_sel && qsa_sequ && op_attn_gq && op_attn_bi &&
                          !(kvb && kvb->stream);
    /* att_bi 7 (lever DSP): a step the reach left dense that holds a decode sequence takes the per-sequence launches too --
     * a one-sequence decode step (through lone6 below), a dense step without op_attn_bi's declare, a staged MIXED pass of a
     * streamed group (staged once per pass by its store's kv_stage_wait: the launches read the stage at block ids, as a
     * staged sparse MIXED pass's do) -- where every decode sequence is sparse (sp below) */
    int64_t Ddsp = 0, DTdsp = 0;
    if (abf0 >= 7) batch_split(batch, &Ddsp, &DTdsp);
    const bool dsp = abf0 >= 7 && !sparse && Ddsp > 0 && qsa_sel && qsa_sequ && op_attn_gq && op_attn_gq_pin;
    /* att_bi 6: a SPARSE decode step of one sequence (alone) through the same launches, so its rows take the pinned law
     * as beside load; its dense steps and every prefill stay on today's path (7: its dense steps too) */
    const bool lone6 = abf0 >= 6 && batch->n_seq == 1 && (gated || dsp) && op_attn_gq_pin;
    if ((gated || dense_bi || dsp) && abf0 > 0 && (batch->n_seq > 1 || lone6) && batch->draft_pass == 0 &&
        table && used && kvb && kvb->seqused_h && (!ring_bound || kvs_alone) && qsa_exact_to > 0 && op_attn && op_gq &&
        !(pieces && pieces->cuts(T))) {
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        int64_t qd = D > 0 ? DT / D : 0;
        std::vector<int64_t> bq, vq;
        /* lever VBA (rad_arch.h vba_uneven): decode sequences at their own depths -- each takes its alone launches at its q */
        const bool vbu = vba_uneven(batch, D, DT, &vq);
        if (vbu) { qd = 0; for (int64_t x : vq) qd = std::max(qd, x); }
        if ((D == 0 || DT == D * qd || vbu) && (!lone6 || (D == 1 && DT == T)) && attbi_rows(batch, kvb, D, DT, T, bq)) {
            const int64_t ns = batch->n_seq;
            std::vector<int64_t> r0(ns), nr(ns);
            std::vector<char> sp(ns);
            int64_t at = 0;
            for (int64_t s2 = 0; s2 < ns; ++s2) {
                r0[s2] = at; nr[s2] = s2 < D ? (vbu ? vq[(size_t)s2] : qd) : bq[(size_t)(s2 - D)]; at += nr[s2];
                /* att_bi 4: the path of the sequence's alone step (its bound, fn4_attbi_sparse); 1..3 its exact context */
                sp[s2] = fn4_attbi_sparse(abf0, (int64_t)kvb->seqused_h[s2], nr[s2], qsa_exact_to, g.max_ctx);
                /* kvs_bi bit 1: alone, a streamed decode sequence is ring-bound, hence sparse at every context */
                if (kvs_alone && s2 < D) sp[s2] = 1;
                /* att_bi 6 alone: entered only where the step took the sparse path (7: or held a decode sequence) */
                if (lone6) sp[s2] = 1;
                /* att_bi 7 (lever DSP): a decode sequence sparse at every context, its path its rows' own */
                if (abf0 >= 7 && s2 < D) sp[s2] = 1;
            }
            /* every sequence in launches of its own (12.11. x04c: long prompts): a sparse launch's split law reads its
             * row count as the sequence count (r4d_decode_splits: units = kv_heads x rows), so a sequence's rows inside a
             * wider launch split their 2048 selected keys otherwise than alone -- all-sparse steps too, not only mixed ones */
            if (at == T) {
                const int64_t qw = g.q_dim(), hd = g.head_dim, chunk = qsa_gq_rows();
                const int64_t pitch = kvb->block_table_pitch;
                /* att_bi 2: a run of sparse decode sequences in launches of up to kGqBiRows rows (whole sequences) */
                const int abf = abf0;
                /* att_bi 6: the pinned law (kGqBiPin rows) at every verify depth 1 .. 1 + max_spec */
                const bool pin6 = abf >= 6 && op_attn_gq_pin && qd > 0 && qd <= 1 + g.max_spec && qd <= kGqBiRows;
                const bool one = pin6 || (!vbu && abf >= 2 && op_attn_gq_bi &&
                                          qd == gq_bi_qd && qd > 0 && qd <= kGqBiRows);
                const rad_op op_one = pin6 ? op_attn_gq_pin : op_attn_gq_bi;
                /* att_bi 3: a run of dense decode sequences in one op_attn_bi launch + one gate_quant (fn4_attbi_flag's note) */
                /* no q_len x gqa bound: above 32 the law reads the block table's depth, the step's pitch, which the
                 * per-sequence launches of att_bi 1 / 2 pass too (praw2(table + s2 * pitch, .., 1, pitch)) */
                const bool oned = abf >= 3 && op_attn_bi && qd > 0 && qd <= 1 + g.max_spec;
                for (int64_t s2 = 0; s2 < ns; ++s2) {
                    const int64_t a0 = r0[s2], n = nr[s2];
                    if (oned && s2 < D && !sp[s2]) {
                        /* lever VBA: a run of one depth (op_attn_bi's launch reads one q a sequence) */
                        const int64_t qr = vbu ? nr[s2] : qd;
                        int64_t e2 = s2 + 1;
                        while (e2 < D && !sp[e2] && (!vbu || nr[e2] == qr)) ++e2;
                        const int64_t k = e2 - s2, rows = k * qr;
                        if (k > bi_seqs) {   /* fn4 KVCAP C2: the run fits the partials op_attn_bi was declared for */
                            char why[320];
                            snprintf(why, sizeof why,
                                     "attention (gated fp8): fn4 KVCAP C2: a run of %lld dense decode sequences for the "
                                     "batch-invariant decode attention (op_attn_bi), past the %lld its split-KV partials "
                                     "are declared for (max_seqs)", (long long)k, (long long)bi_seqs);
                            rad_step_fail(c, why);
                            return;
                        }
                        RAD_ISSUE_N(c, op_attn_bi, qr,
                                    brow_slice(w.q, a0, rows, qw), kv_cache(kv, layer),
                                    praw2(table + s2 * pitch, RAD_I32, k, pitch), praw(used + s2, RAD_I32, k),
                                    RAD_NONE, RAD_NONE, RAD_NONE,
                                    brow_slice(w.attn.x, a0, rows, qw));
                        RAD_ISSUE_N(c, op_gq, rows * g.n_head,
                                    bcol_at(w.qg, a0, g.n_head * 2 * hd, hd, hd, rows), brow_slice(w.attn.x, a0, rows, qw),
                                    brow_slice(w.attn.cq(), a0, rows, qw), brow_slice(w.attn.cs(), a0, rows, fp8_blocks(qw)),
                                    brow_slice(w.attn.x, a0, rows, qw));
                        s2 = e2 - 1;
                        continue;
                    }
                    if (one && s2 < D && sp[s2]) {
                        int64_t e2 = s2 + 1;
                        /* (rows counted per sequence: the same as (e2 - s2 + 1) x qd at one depth; lever VBA's depths each their own) */
                        while (e2 < D && sp[e2] && r0[e2] + nr[e2] - a0 <= kGqBiRows) ++e2;
                        const int64_t rows = r0[e2 - 1] + nr[e2 - 1] - a0;
                        if (ride) resolve_ring(a0, rows); else resolve_sel(a0, rows);
                        RAD_ISSUE_N(c, op_one, 1,
                                    brow_slice(w.q, a0, rows, qw), ride ? kv_cache_ring(kv, layer) : kv_cache(kv, layer),
                                    brow_slice(qsa_sel, a0, rows, qsa_topk + 1),
                                    brow_slice(qsa_sequ, a0, rows, 1),
                                    RAD_NONE, RAD_NONE, RAD_NONE,
                                    brow_slice(w.attn.x, a0, rows, qw),
                                    bcol_at(w.qg, a0, g.n_head * 2 * hd, hd, hd, rows),
                                    brow_slice(w.attn.cq(), a0, rows, qw),
                                    brow_slice(w.attn.cs(), a0, rows, fp8_blocks(qw)));
                        s2 = e2 - 1;
                        continue;
                    }
                    if (sp[s2]) {
                        const bool on_ring = ride && s2 < D;   /* lever RIDE: a decode sequence of a riding pass */
                        for (int64_t off = a0; off < a0 + n; off += chunk) {
                            const int64_t rows = (a0 + n - off) < chunk ? (a0 + n - off) : chunk;
                            if (on_ring) resolve_ring(off, rows); else resolve_sel(off, rows);
                            RAD_ISSUE_N(c, op_attn_gq, 1,
                                        brow_slice(w.q, off, rows, qw), on_ring ? kv_cache_ring(kv, layer) : kv_cache(kv, layer),
                                        brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                                        brow_slice(qsa_sequ, off, rows, 1),
                                        RAD_NONE, RAD_NONE, RAD_NONE,
                                        brow_slice(w.attn.x, off, rows, qw),
                                        bcol_at(w.qg, off, g.n_head * 2 * hd, hd, hd, rows),
                                        brow_slice(w.attn.cq(), off, rows, qw),
                                        brow_slice(w.attn.cs(), off, rows, fp8_blocks(qw)));
                        }
                    } else {
                        RAD_ISSUE_N(c, op_attn, n,
                                    brow_slice(w.q, a0, n, qw), kv_cache(kv, layer),
                                    praw2(table + s2 * pitch, RAD_I32, 1, pitch), praw(used + s2, RAD_I32, 1),
                                    RAD_NONE, RAD_NONE, RAD_NONE,
                                    brow_slice(w.attn.x, a0, n, qw));
                        RAD_ISSUE_N(c, op_gq, n * g.n_head,
                                    bcol_at(w.qg, a0, g.n_head * 2 * hd, hd, hd, n), brow_slice(w.attn.x, a0, n, qw),
                                    brow_slice(w.attn.cq(), a0, n, qw), brow_slice(w.attn.cs(), a0, n, fp8_blocks(qw)),
                                    brow_slice(w.attn.x, a0, n, qw));
                    }
                }
                if (kvb->stream) kv_stage_next(c, kv, layer);
                o.step(c, w.attn, w.h.x, T);
                if (own_ar && op_ar && !ar_taken(g, T, ar_out, ar_out_take))
                    RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
                if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
                return;
            }
        }
    }
    /* lever RIDE fails closed: a riding pass's decode rows have no blocks on the stage, so every other path would read them
     * there */
    if (ride) {
        int64_t Dr = 0, DTr = 0;
        batch_split(batch, &Dr, &DTr);
        if (Dr > 0) {
            rad_step_fail(c, "kv streaming: lever RIDE (RADIANCE_FN4_KVS_RIDE): a riding pass did not take the per-sequence "
                             "attention (fn4 att_bi > 0 with the gated sparse path), so its decode rows would read unstaged "
                             "blocks");
            return;
        }
    }
    /* A piece at a time where the caller takes the all-reduce that way (ArPieces). On the gated
     * sparse path every query row is its own (q_len 1) and the gate rides in the merge, so the
     * attention and out projection can finish a piece's rows and hand off its reduction while the
     * next piece's attention runs. Each piece is launched as a step of the piece's width would
     * launch it. */
    /* fn4 PF probe ATP (sp_route bit 64): a prefill step's gated sparse launches issued twice (the same bytes) */
    const int atp_n = batch->phase == RAD_PHASE_PREFILL && batch->draft_pass == 0 &&
                      fn4_attprobe_flag().load(std::memory_order_relaxed) ? 2 : 1;
    if (gated && !own_ar && pieces && pieces->cuts(T) && !op_add) {
        const int64_t chunk = qsa_gq_rows();
        const int64_t qw = g.q_dim(), hd = g.head_dim;
        for (int64_t p0 = 0; p0 < T; p0 += pieces->rows) {
            const int64_t pn = T - p0 < pieces->rows ? T - p0 : pieces->rows;
            for (int64_t off = p0; off < p0 + pn; off += chunk) {
                const int64_t rows = (p0 + pn - off) < chunk ? (p0 + pn - off) : chunk;
                resolve_sel(off, rows);
                for (int rep = 0; rep < atp_n; ++rep)
                RAD_ISSUE_N(c, op_attn_gq, 1,
                            brow_slice(w.q, off, rows, qw),
                            kv_cache(kv, layer),
                            brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                            brow_slice(qsa_sequ, off, rows, 1),
                            RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(w.attn.x, off, rows, qw),
                            bcol_at(w.qg, off, g.n_head * 2 * hd, hd, hd, rows),
                            brow_slice(w.attn.cq(), off, rows, qw),
                            brow_slice(w.attn.cs(), off, rows, fp8_blocks(qw)));
            }
            o.step(c, w.attn, w.h.x, T, p0, pn);
            if (p0 + pn < T) pieces->hand(p0, pn);
        }
        /* Every attention launch of this layer is issued: start the next layer's stage copy. */
        if (kvb && kvb->stream) kv_stage_next(c, kv, layer);
        return;
    }
    if (gated) {
        const int64_t chunk = qsa_gq_rows();
        const int64_t qw = g.q_dim(), hd = g.head_dim;
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
            resolve_sel(off, rows);
            for (int rep = 0; rep < atp_n; ++rep)
            RAD_ISSUE_N(c, op_attn_gq, 1,
                        brow_slice(w.q, off, rows, qw),
                        kv_cache(kv, layer),
                        brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                        brow_slice(qsa_sequ, off, rows, 1),
                        RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.attn.x, off, rows, qw),
                        bcol_at(w.qg, off, g.n_head * 2 * hd, hd, hd, rows),
                        brow_slice(w.attn.cq(), off, rows, qw),
                        brow_slice(w.attn.cs(), off, rows, fp8_blocks(qw)));
        }
    } else if (sparse) {
        const int64_t chunk = qsa_rows();
        const int64_t qw = g.q_dim();
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
            resolve_sel(off, rows);
            RAD_ISSUE_N(c, op_attn, 1,
                        brow_slice(w.q, off, rows, qw),
                        kv_cache(kv, layer),
                        brow_slice(qsa_sel, off, rows, qsa_topk + 1),
                        brow_slice(qsa_sequ, off, rows, 1),
                        RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.attn.x, off, rows, qw));
        }
    } else {
        /* Below qsa_exact_to the dense path reads block ids straight from the table and never
         * resolves, so a staged pass stages this layer here (a no-op without a stage view). A
         * ring-bound pass with no selection to resolve cannot be served at all. */
        if (ring_bound) {
            rad_step_fail(c, "kv streaming: a pass on the streamed group's ring has no selection "
                             "to resolve, so its block ids are not pool addresses");
        } else if (kvb && kvb->stream) {
            (void)kv_stage_layer(c, kv, kvb, layer);
        }
        /* A mixed step issues its attention once per band, as the GDN blocks do: one launch at
         * the chunk's band would walk every decode sequence's whole context with one query-tiled
         * workgroup a KV head, the step's tail beside a long chunk. The decode half (sequences
         * [0, D), rows [0, DT)) is a prefix at its own band. The prefill half takes its
         * per-sequence arrays past the decode sequences and keeps q, out and cu at their absolute
         * rows, as the kernels index q and out by cu.
         *
         * The prefill half is issued at the op's top band, not at its own query length: a launch
         * over part of the step must be served by the query-tiled row, while a short chunk's band
         * (10 rows or fewer at gqa 6) is the split-KV decode row's, whose partials are sized at
         * declare for that band and would overflow the scratch. Kernels read exact lengths from
         * cu, so the loose band costs nothing. A chunk no longer than the verify blocks beside it
         * keeps one launch at their band: the whole step is decode-shaped then. */
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        const int64_t pitch = kvb ? kvb->block_table_pitch : 0;
        const int32_t qp = batch->max_q_len_prefill > 0 ? batch->max_q_len_prefill
                                                        : batch->max_q_len;
        std::vector<int64_t> bq;
        if (fn4_attbi_flag().load(std::memory_order_relaxed) > 0 && batch->n_seq > 1 && D < batch->n_seq &&
            table && used && batch->draft_pass == 0 && attbi_rows(batch, kvb, D, DT, T, bq)) {
            const int64_t qw = g.q_dim();
            if (D > 0)
                RAD_ISSUE_N(c, op_attn, batch->max_q_len_decode > 0 ? batch->max_q_len_decode : batch->max_q_len,
                            brows(w.q, DT), kv_cache(kv, layer),
                            praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                            RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                            brows(w.attn.x, DT));
            int64_t r0 = DT;
            for (size_t j = 0; j < bq.size(); ++j) {
                const int64_t s = D + (int64_t)j, n = bq[j];
                RAD_ISSUE_N(c, op_attn, n,
                            brow_slice(w.q, r0, n, qw), kv_cache(kv, layer),
                            praw2(table + s * pitch, RAD_I32, 1, pitch), praw(used + s, RAD_I32, 1),
                            RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(w.attn.x, r0, n, qw));
                r0 += n;
            }
        } else if (batch->phase == RAD_PHASE_MIXED && D > 0 && D < batch->n_seq &&
            batch->max_q_len_decode > 0 && qp > batch->max_q_len_decode) {
            const int64_t P = batch->n_seq - D;
            RAD_ISSUE_N(c, op_attn, batch->max_q_len_decode,
                        brows(w.q, DT), kv_cache(kv, layer),
                        praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                        brows(w.attn.x, DT));
            RAD_ISSUE_N(c, op_attn, g.max_tok,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table ? table + D * pitch : nullptr, RAD_I32, P, pitch),
                        praw(used ? used + D : nullptr, RAD_I32, P),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                        brows(w.attn.x, T));
        } else {
            RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table, RAD_I32, batch->n_seq, pitch),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        /* cu_seqlens: verify rows may be of different lengths. */
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(w.attn.x, T));
        }
    }

    /* Every attention launch of this layer is issued: start the next layer's stage copy, which
     * crosses the link under the out projection and the next layer's projections. */
    if (kvb && kvb->stream) kv_stage_next(c, kv, layer);
    if (gated) {
        /* the sparse attention gated and quantised in its merge */
    } else if (op_sig) {
        /* The gate is the strided second half of each head's [q|gate] pair. */
        RAD_ISSUE_N(c, op_sig, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(gate, T));
        RAD_ISSUE(c, op_mul, brows(w.attn.x, T), brows(gate, T), brows(w.attn.x, T));
        q_gate.step(c, T);
    } else {
        RAD_ISSUE_N(c, op_gq, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.attn.x, T),
                    brows(w.attn.cq(), T), brows(w.attn.cs(), T), brows(w.attn.x, T));
    }

    o.step(c, w.attn, w.h.x, T);
    if (own_ar && op_ar && !ar_taken(g, T, ar_out, ar_out_take))
        RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ATTN_GATED_FP8_H */
