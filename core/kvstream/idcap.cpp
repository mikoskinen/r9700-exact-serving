/* idcap.cpp -- see idcap.h. */
#include "kvstream/idcap.h"

#include "kvstream/plan.h"
#include "rad_core.h"

namespace rad {

int64_t kvstream_idcap_decl_blocks(const std::vector<KVGroupInfo>& groups, int64_t declared, int64_t block_bytes,
                                   int64_t max_ctx, int64_t max_seqs) {
    if (!kvstream_idcap() || block_bytes <= 0) return declared;
    for (size_t g = 1; g < groups.size(); ++g) {
        const KVGroupInfo& gi = groups[g];
        if (gi.decl.kind != RAD_KV_FULL || gi.block_size <= 0) continue;
        const int64_t nh = gi.decl.n_head_kv > 0 ? gi.decl.n_head_kv : 1;
        if (rad_dtype_bytes(gi.decl.dtype, 2 * gi.block_size * nh * gi.decl.head_dim) != block_bytes) continue;
        return kvstream_idcap_resolve_blocks(declared, gi.block_size, max_ctx, max_seqs);
    }
    return declared;
}

const char* kvstream_idcap_check(const Program& prog, const KVManager& kv, int32_t group, int64_t max_ctx, int64_t max_seqs,
                                 KVIdcapFacts* out) {
    KVIdcapFacts f;
    const KVGroupPlan* p = kv.plan(group);
    if (!p || !p->paged() || !p->streamed() || p->block_size <= 0) {
        if (out) *out = f;
        return "the group does not stream (--kv-resident): the lever sizes a streamed group's id space";
    }
    const int64_t bs = p->block_size;
    f.id_blocks = kv_context_blocks(bs, max_ctx, max_seqs);
    f.cap_blocks = kv_context_blocks_rule(bs, max_ctx, max_seqs, kvstream_ctx_budget_tokens(), false);
    const char* why = nullptr;
    if (!kvstream_idcap_engaged(bs, max_ctx, max_seqs))
        why = "RADIANCE_FN4_KVS_CTX is not above max_seqs x max_ctx: the lever changes nothing (an engine bug to check it)";
    else if (p->n_blocks != f.id_blocks)
        why = "the streamed group's carve (allocator, refcounts, prefix cache pool) is not the lifted id space";
    /* the host mirror and the ring's residency maps (the view every kernel gets) */
    const RadKVStream* v = why ? nullptr : kv.stream_view(group);
    if (!why && (!v || !v->host || !v->res || v->block_bytes != p->layer_bytes_per_block() ||
                 v->host_layer_stride != f.id_blocks * v->block_bytes || v->host_bytes != f.id_blocks * p->bytes_per_block))
        why = "the streamed group's host mirror / residency maps are not sized for the lifted id space";
    /* the dense-read siblings (the QSA block keys): the same ids are handed out to them */
    for (const KVGroupPlan& q : kv.plans()) {
        if (why) break;
        if (q.index == group || !q.paged() || q.zero || q.kind != RAD_KV_FULL || !q.dense_read || q.block_size != bs) continue;
        if (q.n_blocks != f.id_blocks) { why = "a dense-read sibling's id space is not the streamed group's"; break; }
        ++f.siblings;
        if (q.bks) {
            const KVBksHost* h = kv.bks_host(q.index);
            if (!h || !h->host || h->blocks != f.id_blocks) {
                why = "lever BKS's host copy of a dense-read sibling is not sized for the lifted id space";
                break;
            }
            ++f.bks_copies;
        }
    }
    /* every kv_resolve of the group: its declared id range, in the base and every resolved band */
    const int64_t lbb = p->layer_bytes_per_block();
    for (const OpInfo& o : prog.ops) {
        if (why) break;
        if (o.op != "kv_resolve" && o.op != "kv_resolve_rows") continue;   /* S2: the tier's form too */
        long long stated = 0, blocks = 0;
        if (!o.base.get_i("block_bytes", &stated) || stated != lbb) continue;   /* another group's resolve */
        bool resolved = false;
        for (const Band& b : o.bands)
            for (int d = 0; d < RAD_N_DOMAINS; ++d) resolved = resolved || (bool)b.dom[d];
        if (!resolved) continue;   /* never issued */
        if (!o.base.get_i("blocks", &blocks) || blocks != f.id_blocks) {
            why = "a kv_resolve declaration's 'blocks' is not the lifted id space (the architecture sized it by a rule the "
                  "builder does not know): libr4d would leave ids above it unresolved";
            break;
        }
        for (const Band& b : o.bands)
            for (int d = 0; d < RAD_N_DOMAINS && !why; ++d) {
                long long gb = 0;
                if (b.dom[d] && (!b.dom[d].geom.get_i("blocks", &gb) || gb != f.id_blocks))
                    why = "a kv_resolve kernel's frozen geometry carries another 'blocks' than its declaration";
            }
        if (!why) ++f.resolves;
    }
    if (!why && f.resolves == 0) why = "no resolved kv_resolve declaration states the streamed group's block bytes";
    if (out) *out = f;
    return why;
}

}  /* namespace rad */
