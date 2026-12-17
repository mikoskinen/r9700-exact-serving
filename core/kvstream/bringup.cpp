/* bringup.cpp -- see bringup.h. */
#include "kvstream/bringup.h"

#include "device/device.h"
#include "engine_hostmem.h"
#include "kvstream/nvmetier.h"
#include "kvstream/plan.h"
#include "mem/kvnvme.h"

#include <algorithm>
#include <cstring>

namespace rad {

/* The ops whose only job is the host mirror or the ring. `kv_store` and the fused
 * `qk_norm_rope_gate_kv_store` serve resident groups too. */
static const char* const kStreamOnlyOps[] = {
    "kv_store_streamed",
    "qk_norm_rope_gate_kv_store_streamed",
    "kv_resolve",
    /* the NVMe KV tier's form of the same op (design 1206 S2) */
    "kv_resolve_rows",
};

bool kvstream_op_gated(const RadBuildCtx& ctx, const char* op) {
    if (!op) return false;
    if (ctx.kv_stream_ok != 0 && ctx.kv_resident_blocks > 0) return false; /* a ring is carved */
    for (const char* s : kStreamOnlyOps)
        if (std::strcmp(s, op) == 0) return true;
    return false;
}

int kvstream_configure(const Config& cfg, int64_t ctx, const std::vector<KVGroupInfo>& groups,
                       const Program& prog, KVStreamSetup* out) {
    *out = KVStreamSetup{};
    /* The NVMe KV tier's admission bound is a start's (core/kvstream/plan.h): cleared here so a
     * re-configure in one process never keeps a previous run's cap. The tests set it in place of
     * this computation (kvstream_store_admit_test). */
    kvstream_store_admit_set(0);
    if (cfg.kv_resident <= 0) return RAD_OK;
    /* On Flash-Next the group is `kv_attn`. The indexer's `kv_qsa_bkey` is full too, but qsa_score
     * reads it over the whole history every step, so it is dense-read and stays resident
     * (docs/KV-STREAMING.md §2). A model with only windowed groups has nothing to stream. */
    int32_t g = kv_stream_group(groups, &prog);
    /* With no streamed path anywhere, the widest full group is still chosen, so the warning below
     * can name it and the op it lacks. */
    if (g < 0) g = kv_stream_group(groups);
    if (g < 0) return RAD_OK;
    const KVGroupInfo& gi = groups[(size_t)g];
    const int64_t bs = gi.block_size > 0 ? gi.block_size : 1;
    /* A ring that covers the context is not a refusal: the group stays a resident pool. */
    const KVStreamRing shape = kvstream_ring_shape(cfg, ctx, bs);
    out->asked_tokens   = cfg.kv_resident;
    out->context_tokens = shape.ctx_blocks * bs;   /* fn4 kvs_ctx: the id space (the budget when it binds) */
    out->group_name     = gi.name;
    if (kvstream_ctx_budget_tokens() > 0 && shape.ctx_blocks * bs < ctx * (cfg.max_seqs > 0 ? cfg.max_seqs : 1))
        RAD_INFO("kv streaming: fn4 kvs_ctx: group '%s' addresses %lld tokens (RADIANCE_FN4_KVS_CTX %lld) shared by every "
                 "sequence, instead of %lld sequences x %lld tokens = %lld; one sequence still reaches %lld",
                 gi.name.c_str(), (long long)(shape.ctx_blocks * bs), (long long)kvstream_ctx_budget_tokens(),
                 (long long)(cfg.max_seqs > 0 ? cfg.max_seqs : 1), (long long)ctx,
                 (long long)(ctx * (cfg.max_seqs > 0 ? cfg.max_seqs : 1)), (long long)ctx);
    /* lever IDCAP (plan.h): the budget above the max_seqs contexts is the id space */
    if (kvstream_idcap_engaged(bs, ctx, cfg.max_seqs))
        RAD_INFO("kv streaming: fn4 kvs_ctx + lever IDCAP (RADIANCE_FN4_KVS_IDCAP=1): group '%s' addresses %lld tokens "
                 "(RADIANCE_FN4_KVS_CTX %lld) shared by every sequence, above %lld sequences x %lld tokens = %lld (the id space "
                 "without the lever); one sequence still reaches %lld, at most %lld run",
                 gi.name.c_str(), (long long)(shape.ctx_blocks * bs), (long long)kvstream_ctx_budget_tokens(),
                 (long long)(cfg.max_seqs > 0 ? cfg.max_seqs : 1), (long long)ctx,
                 (long long)(ctx * (cfg.max_seqs > 0 ? cfg.max_seqs : 1)), (long long)ctx,
                 (long long)(cfg.max_seqs > 0 ? cfg.max_seqs : 1));
    out->ring_blocks    = shape.ring_blocks;
    out->ring_tokens    = shape.ring_blocks * bs;
    out->block_size     = bs;
    out->ctx_blocks     = shape.ctx_blocks;
    if (!shape.streams()) return RAD_OK;
    /* Before anything is allocated: the group needs the ops its streamed path issues (KVStreamOps).
     * The gated fp8 attention (rad_block_attn_gated_fp8.h) and GLM-5.3's MLA block
     * (rad_block_glm_mla.h) declare both. Without them the flag is ignored and the configuration is
     * exactly the one without it. */
    const KVStreamOps ops = kvstream_ops(prog, &gi);
    if (!ops.streams()) {
        /* A packed cache (fp8_v4, k6_v4) is declared to the core as plain E4M3, so the dtype check
         * below cannot see it; its architecture declares the resolve but no store row. The
         * operator's answer is then the cache layout, not the model. */
        if ((cfg.kv_cache_dtype == "fp8_v4" || cfg.kv_cache_dtype == "k6_v4") && ops.resolve &&
            !ops.store && !ops.folded)
            RAD_WARN("--kv-resident %lld ignored: group '%s' has a %s cache, and the streamed store "
                     "has no writer for that layout (E4M3 and bf16 only); the group stays "
                     "resident",
                     (long long)cfg.kv_resident, gi.name.c_str(), cfg.kv_cache_dtype.c_str());
        else
            RAD_WARN("--kv-resident %lld ignored: architecture '%s' declares no %s for group '%s', "
                     "so the group stays resident",
                     (long long)cfg.kv_resident,
                     prog.meta.arch_id && *prog.meta.arch_id ? prog.meta.arch_id : "(unnamed)",
                     ops.missing(), gi.name.c_str());
        *out = KVStreamSetup{};
        return RAD_OK;
    }
    /* The streamed store has E4M3 and bf16 rows only. Packed layouts were ignored above; this
     * refuses a core dtype no architecture ships a full group in (f32, f16). */
    if (gi.decl.dtype != RAD_F8E4M3 && gi.decl.dtype != RAD_BF16) {
        RAD_ERR("--kv-resident %lld: group '%s' has a %s cache, and the streamed store has E4M3 "
                "and bf16 rows only (--kv-cache-dtype fp8 or bf16); leave --kv-resident off",
                (long long)cfg.kv_resident, out->group_name.c_str(),
                rad_dtype_name(gi.decl.dtype));
        return RAD_E_INVAL;
    }
    KVStreamRing ring;
    kvstream_ring(cfg, ctx, bs, ops.sel_pitch, &ring);
    if (ring.raised_blocks > 0) {
        /* The line names the floor that bound: one decode step's selection (a correctness bound) or
         * kStreamFloorTokens (a cost bound). */
        const int64_t asked_blocks = (out->asked_tokens + bs - 1) / bs;
        const int64_t step = kvstream_ceiling_blocks(cfg, ops.sel_pitch);
        if (ring.by_union && step > asked_blocks) {
            RAD_WARN("--kv-resident %lld raised to %lld tokens: one decode step can select %lld "
                     "blocks of %lld tokens (--max-num-seqs %lld x %lld rows x %lld), and the ring "
                     "must hold them",
                     (long long)out->asked_tokens, (long long)(ring.ring_blocks * bs),
                     (long long)step, (long long)bs,
                     (long long)(cfg.max_seqs > 0 ? cfg.max_seqs : 1),
                     (long long)(1 + (cfg.n_spec > 0 ? cfg.n_spec : 0)),
                     (long long)ops.sel_pitch);
        } else {
            RAD_WARN("--kv-resident %lld raised to %lld tokens: a ring under %lld tokens (%lld "
                     "blocks of %lld) misses more than it saves",
                     (long long)out->asked_tokens, (long long)(ring.ring_blocks * bs),
                     (long long)kStreamFloorTokens, (long long)ring.raised_blocks, (long long)bs);
        }
    }
    /* The raised ring may cover the whole context, which does not stream. */
    out->ring_blocks   = ring.ring_blocks;
    out->ring_tokens   = ring.ring_blocks * bs;
    out->raised_tokens = ring.raised_blocks > 0 ? ring.ring_blocks * bs : 0;
    out->raised_by_union = ring.raised_blocks > 0 && ring.by_union;
    out->group         = ring.streams() ? g : -1;
    /* kv nvme S5: the ADMISSION bound from the store (design §4 S4/S5; the rule is
     * core/kvstream/tierfit.h kv_tier_admission_tokens). With the tier on and the store the read
     * authority the ring, not host RAM, is what holds the KV, so the sessions a start may admit are
     * bounded by the store's own id space: tokens_store = store_bytes / pitch * block_tokens at the
     * streamed group's pitch, and the admission is min(the kit's host fit, tokens_store). It is set
     * here, before any group is carved, and KVManager::available_blocks enforces it (plan.h
     * kvstream_store_admit_tokens): the scheduler's admission then decides against the store. */
    if (out->group >= 0 && nvmetier_on() && nvmetier_nomirror()) {
        const int64_t admit = nvmetier_admit_tokens(gi.bytes_per_block, bs);
        kvstream_store_admit_set(admit);
        const int64_t host = kvstream_ctx_budget_host_tokens();
        if (admit > 0) {
            RAD_INFO("kv streaming: NVMe KV tier admission from the store: %lld tokens (%lld blocks of %lld tokens at a "
                     "%lld B extent) %s %lld token%s from the kit's host fit; the blocks above it stay carved and are "
                     "never handed out (a store-bound session count, refused at admission)",
                     (long long)admit, (long long)(admit / (bs > 0 ? bs : 1)), (long long)bs,
                     (long long)KVNvmeStore::row_pitch(gi.bytes_per_block),
                     admit == host || host <= 0 ? "instead of" : "against",
                     (long long)(host > 0 ? host : admit), host > 0 ? "" : " (the kit set none)");
        }
    }
    /* S6: NOMIRROR means NO MIRROR. Only a plugin that declares the tier's row store and the rows
     * resolve may run it, and the row plane must be able to hold the ring plus every sequence's tail
     * -- otherwise a selected block can reach the strict resolve with no row, which is fatal by
     * design. The mirror's host term also leaves the fit here (KVStreamStore::cost). */
    if (out->group >= 0 && nvmetier_on() && nvmetier_nomirror()) {
        bool store_rows = false, resolve_rows = false;
        for (const OpInfo& o : prog.ops) {
            if (o.op == "kv_store_streamed_rows") store_rows = true;
            else if (o.op == "kv_resolve_rows") resolve_rows = true;
        }
        if (!store_rows || !resolve_rows) {
            RAD_ERR("RADIANCE_KV_NVME_NOMIRROR refused: architecture '%s' declares %s, and NOMIRROR needs both a row store "
                    "(kv_store_streamed_rows) and the rows resolve (kv_resolve_rows) -- otherwise the mirror is the only host "
                    "copy of a block and the tier's rows are never written",
                    prog.meta.arch_id && *prog.meta.arch_id ? prog.meta.arch_id : "(unnamed)",
                    !store_rows ? "no kv_store_streamed_rows" : "no kv_resolve_rows");
            return RAD_E_INVAL;
        }
        const char* re = std::getenv("RADIANCE_KV_NVME_ROWS");
        const int64_t rows = re && *re ? std::atoll(re) : ring.ring_blocks + 128;
        const int64_t want = ring.ring_blocks + (cfg.max_seqs > 0 ? cfg.max_seqs : 1);
        if (rows < want) {
            RAD_ERR("RADIANCE_KV_NVME_NOMIRROR refused: RADIANCE_KV_NVME_ROWS %lld is below the ring's %lld block(s) plus "
                    "one row a sequence (%lld): a selected block could reach the strict resolve with no row. Raise it to at "
                    "least %lld", (long long)rows, (long long)ring.ring_blocks, (long long)cfg.max_seqs, (long long)want);
            return RAD_E_INVAL;
        }
        if (cfg.prefix_cache) {
            const char* pt = std::getenv("RADIANCE_KV_NVME_PREFIX_TIER");
            if (pt && *pt && std::atoi(pt) == 0)
                RAD_WARN("RADIANCE_KV_NVME_PREFIX_TIER=0: NOMIRROR refuses every prefix hit (PREFIX-NM); a hit "
                         "re-prefills the same tokens (rule A: the same bytes). hit_cut_nomirror names every refusal");
            else
                RAD_INFO("kv streaming: NOMIRROR prefix tier (S4-PFX): a prefix hit is taken up to the last block the "
                         "store backs (final + the id's extent resident, every rank), and the rest of its tokens is "
                         "recomputed -- the store is the adopted block's only host copy, so the hit can go no deeper "
                         "than it. hit_cut_tier and the hit-cut report name every cut");
        }
        RAD_INFO("kv streaming: NVMe tier NOMIRROR: the device store writes the rows (%lld rows, %lld ring blocks + %lld "
                 "sequences), the strict resolve refuses a block with no row, and the host mirror is not carved -- only a "
                 "placeholder keeps its geometry", (long long)rows, (long long)ring.ring_blocks, (long long)cfg.max_seqs);
        /* S3's build spare (13.12.): every block a step's tokens land in needs a row BEFORE the step is
         * released (S6), and a commit keeps free + parked rows at the reserve -- so a served plane needs
         * the reserve >= one step's write set: a chunk's whole blocks + a tail a sequence. State the
         * arithmetic the "N block(s) this step writes have no row" alarm is decided by. */
        {
            const char* rv = std::getenv("RADIANCE_KV_NVME_RESERVE");
            int64_t reserve = rv && *rv ? std::atoll(rv) : 16384;   /* kvnvmetier.cpp's default */
            if (reserve <= 0) reserve = 16384;
            if (reserve > rows / 2) reserve = rows / 2;            /* open()'s cap */
            const int64_t write_max = bs > 0 ? (cfg.max_tok + bs - 1) / bs + (cfg.max_seqs > 0 ? cfg.max_seqs : 1) : 0;
            RAD_INFO("kv streaming: NVMe tier build spare: the reserve %lld row(s) vs one step's write set <= %lld "
                     "(a %lld-token chunk's whole blocks + a tail a sequence); %s",
                     (long long)reserve, (long long)write_max, (long long)cfg.max_tok,
                     reserve >= write_max ? "the build's rows are covered by construction (free + parked at every commit)"
                                          : "SHORT: raise RADIANCE_KV_NVME_RESERVE or lower the chunk");
        }
    }
    /* Prefill takes the stage and never resolves: above `qsa_exact_to` a launch selects a chunk's
     * union, which no ring could hold. The stage is the group's context one layer deep, addressed
     * by block id (kvstream/bind.h says which passes take it). */
    /* lever CST (RADIANCE_FN4_KVS_CST, kvstream/cst.h): beside the ring the stage is its fixed capacity, addressed by
     * translated slots */
    out->stage_blocks = !ring.streams() ? 0
                      : kvstream_stage_apart() ? kvstream_stage_blocks(bs, ring.ctx_blocks) : ring.ctx_blocks;
    return RAD_OK;
}

void kvstream_host_add(KVStreamHostUse* use, const KVManager& kv) {
    const KVStreamCost c = kv.stream_cost();
    use->sum.groups     += c.groups;
    use->sum.host_bytes += c.host_bytes;
    use->sum.map_bytes  += c.map_bytes;
    use->sum.shared_bytes += c.shared_bytes;
    use->max_rank_bytes = std::max(use->max_rank_bytes, c.host_bytes);
}

int kvstream_host_gate(const KVStreamHostUse& use, int n_ranks, int64_t still, int64_t headroom) {
    if (use.sum.host_bytes <= 0) return RAD_OK;
    std::string why;
    if (lockable_room(use.sum.host_bytes, still, headroom, false, &why)) return RAD_OK;
    RAD_ERR("kv streaming: the host mirror for %lld streamed KV group(s) needs up to %s of "
            "pinned host memory a rank (%s over %d ranks), and %s. It holds one full context a "
            "sequence: lower --max-model-len or --max-num-seqs, or set --kv-resident 0 "
            "(--host-pool-mib sizes the experts' tier, not this one)%s",
            (long long)use.sum.groups, humanb(use.max_rank_bytes).c_str(),
            humanb(use.sum.host_bytes).c_str(), n_ranks, why.c_str(),
            kvstream_idcap() && kvstream_ctx_budget_tokens() > 0
                ? "; lever IDCAP (RADIANCE_FN4_KVS_IDCAP=1): RADIANCE_FN4_KVS_CTX sizes it, lower that" : "");
    return RAD_E_NOMEM;
}

int kvstream_fill(KVManager& kv) {
    /* After the carve, which backs an elastic pool's range; drained before the first pass reads the
     * maps. */
    RadStream st = nullptr;
    int rc = rad_stream_create(&st, 0);
    if (rc == RAD_OK) rc = kv.init_stream(st);
    if (rc == RAD_OK) rc = rad_stream_sync(st);
    rad_stream_destroy(st);
    return rc;
}

void kvstream_report(const KVStreamSetup& s, const KVStreamHostUse& host, int n_ranks) {
    const int64_t flag = s.raised_tokens > 0 ? s.raised_tokens : s.asked_tokens;
    if (s.raised_tokens > 0 && s.block_size > 0)
        RAD_INFO("kv streaming: --kv-resident %lld became %lld tokens (%lld -> %lld blocks of "
                 "%lld tokens), %s",
                 (long long)s.asked_tokens, (long long)s.raised_tokens,
                 (long long)((s.asked_tokens + s.block_size - 1) / s.block_size),
                 (long long)(s.raised_tokens / s.block_size), (long long)s.block_size,
                 s.raised_by_union ? "the blocks one decode step can select"
                                   : "the floor below which misses cost more than the ring saves");
    if (host.sum.groups > 0)
        RAD_INFO("kv streaming: %lld group(s) stream (%s): up to %s of pinned host mirror a "
                 "rank (%s over %d), %s of ring maps in the KV pools",
                 (long long)host.sum.groups, s.group_name.c_str(),
                 humanb(host.max_rank_bytes).c_str(), humanb(host.sum.host_bytes).c_str(), n_ranks,
                 humanb(host.sum.map_bytes).c_str());
    /* lever K3B (kvstream/plan.h kvstream_k3b) */
    if (host.sum.groups > 0 && kvstream_k3b())
        RAD_INFO("kv streaming: lever K3B (RADIANCE_FN4_KVS_K3B=1): one occupancy word a layer after each streamed group's "
                 "control block (in the %s of ring maps); kv_resolve keeps it instead of counting the ring's free slots on "
                 "every call with a miss", humanb(host.sum.map_bytes).c_str());
    /* lever HSHARE (kvstream/hshare.h): what the ranks read from another rank's copy instead of pinning it */
    if (host.sum.shared_bytes > 0)
        RAD_INFO("kv streaming: lever HSHARE (RADIANCE_FN4_KVS_HSHARE=%d): %s pinned over %d ranks for the host copies, %s "
                 "of them read from another rank's copy instead of pinned again (without the lever %s)",
                 kvstream_hshare(), humanb(host.sum.host_bytes).c_str(), n_ranks, humanb(host.sum.shared_bytes).c_str(),
                 humanb(host.sum.host_bytes + host.sum.shared_bytes).c_str());
    if (s.stage_blocks > 0 && s.stage_blocks < s.ctx_blocks)
        RAD_INFO("kv streaming: prefill staging, group '%s' ring %lld blocks, one-layer stage %lld "
                 "blocks (lever CST, RADIANCE_FN4_KVS_CST %lld tokens: a fixed capacity addressed by translated slots, "
                 "not its %lld-block context); decode passes use the ring",
                 s.group_name.c_str(), (long long)s.ring_blocks, (long long)s.stage_blocks,
                 (long long)kvstream_cst_tokens(), (long long)s.ctx_blocks);
    else if (s.stage_blocks > 0)
        RAD_INFO("kv streaming: prefill staging, group '%s' ring %lld blocks, one-layer stage %lld "
                 "blocks (one layer of its %lld-block context); decode passes use the ring",
                 s.group_name.c_str(), (long long)s.ring_blocks,
                 (long long)s.stage_blocks, (long long)s.ctx_blocks);
    if (s.group < 0 && s.asked_tokens > 0 && s.ctx_blocks > 0)
        RAD_INFO("kv streaming: nothing streams: --kv-resident %lld covers group '%s''s "
                 "%lld-token context (%lld blocks), so the group stays resident; below %lld "
                 "tokens it would stream",
                 (long long)flag, s.group_name.c_str(), (long long)s.context_tokens,
                 (long long)s.ctx_blocks, (long long)s.context_tokens);
}

}  /* namespace rad */
