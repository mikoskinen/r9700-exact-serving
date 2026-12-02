/* bind.cpp -- see bind.h. */
#include "kvstream/bind.h"

#include "kvstream/plan.h"

namespace rad {

void kv_bind_views(const KVGroupPlan& p, KVPoolBinding* b) {
    if (!b || !p.paged()) return;
    b->base = p.base;
    b->pool_base = p.base;

    b->ring.layer_stride = p.layer_stride();
    b->ring.bytes        = kv_ring_bytes(p, p.pool_blocks());
    b->ring.depth        = 0;
    b->ring.shape0       = p.pool_blocks();
    b->ring.base_off     = 0;

    b->has_stage = p.depth == 1;
    if (b->has_stage) {
        /* lever CST (kvstream/cst.h): beside the ring the stage is its fixed capacity, addressed by translated slots; else
         * (and unset) the id space at block-id identity */
        const int64_t sb = kvstream_stage_apart() ? kvstream_stage_blocks(p.block_size, p.n_blocks) : p.n_blocks;
        b->stage.layer_stride = sb * p.layer_bytes_per_block();
        b->stage.bytes        = b->stage.layer_stride;
        b->stage.depth        = 1;
        b->stage.shape0       = sb;
        /* fn4 kvs_apart: the stage past the ring (kv_pool_bytes funds ring + stage) */
        b->stage_apart        = kvstream_stage_apart();
        b->stage.base_off     = b->stage_apart ? b->ring.bytes : 0;
    }

    kv_binding_enter(*b, KVView::Ring);
}

int64_t kv_binding_offset(const KVPoolBinding& b, int64_t layer) {
    return b.depth == 1 ? 0 : layer * b.layer_stride;
}

KVView kv_pass_view(int phase, int64_t n_tok, int64_t n_seq, int n_spec) {
    /* The serial drafter's history pass is labelled decode but runs over a prefill chunk's tokens,
     * whose union no ring bound covers, so it stages. */
    if (phase != RAD_PHASE_DECODE) return KVView::Stage;
    const int64_t rows = (int64_t)n_seq * (1 + (n_spec > 0 ? n_spec : 0));
    return n_tok > rows ? KVView::Stage : KVView::Ring;
}

void kv_binding_enter(KVPoolBinding& b, KVView view) {
    const KVViewState& v = (view == KVView::Stage && b.has_stage) ? b.stage : b.ring;
    if (b.pool_base) b.base = static_cast<char*>(b.pool_base) + v.base_off;
    b.layer_stride = v.layer_stride;
    b.bytes        = v.bytes;
    b.depth        = v.depth;
    b.shape[0]     = v.shape0;
}

int kv_bind_slots(KVPoolBinding* b, int layers, int64_t block_bytes, int64_t max_rows, int64_t max_blocks,
                  int64_t max_tok) {
    if (!b || !b->has_stage || !b->stage_apart || !b->pool_base || layers <= 0 || block_bytes <= 0 ||
        max_rows <= 0 || max_blocks <= 0 || max_tok <= 0)
        return RAD_E_STATE;
    auto up = [](int64_t x) { return (x + 255) & ~(int64_t)255; };
    const int64_t arrays = up(max_rows * max_blocks * (int64_t)sizeof(int32_t)) + up(max_tok * (int64_t)sizeof(int32_t));
    const int64_t room = b->stage.bytes - arrays;
    const int64_t n = room > 0 ? room / ((int64_t)layers * block_bytes) : 0;
    if (n <= 0) return RAD_E_NOMEM;
    b->slot_n = n;
    b->slots.layer_stride = n * block_bytes;
    b->slots.bytes        = (int64_t)layers * n * block_bytes;
    b->slots.depth        = 0;
    b->slots.shape0       = n;
    b->slots.base_off     = b->stage.base_off;
    char* const at = static_cast<char*>(b->pool_base) + b->stage.base_off + up(b->slots.bytes);
    b->slot_table = reinterpret_cast<int32_t*>(at);
    b->slot_flat  = reinterpret_cast<int32_t*>(at + up(max_rows * max_blocks * (int64_t)sizeof(int32_t)));
    if (up(b->slots.bytes) + arrays > b->stage.bytes) return RAD_E_NOMEM;
    /* the events are the engine's to make (kvslot_bringup): a layout caller links no device */
    b->slot_ev.assign((size_t)layers, nullptr);
    b->slot_ev_live.assign((size_t)layers, 0);
    b->has_slots = true;
    return RAD_OK;
}

void kv_binding_enter_slots(KVPoolBinding& b) {
    if (!b.has_slots) return;
    if (b.pool_base) b.base = static_cast<char*>(b.pool_base) + b.slots.base_off;
    b.layer_stride = b.slots.layer_stride;
    b.bytes        = b.slots.bytes;
    b.depth        = b.slots.depth;
    b.shape[0]     = b.slots.shape0;
}

namespace {
template <typename T>
T* on_rank(const void* base_r, const void* base_0, T* p0) {
    return p0 ? (T*)((char*)base_r + ((char*)p0 - (char*)base_0)) : nullptr;
}
}  /* namespace */

uint64_t kvstream_view_key(const RadKVStream* v) {
    if (!v) return 0;
    uint64_t h = 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t x) {
        h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
    };
    auto p = [&](const void* q) { mix((uint64_t)(uintptr_t)q); };
    p(v->host);       p(v->res);        p(v->slot_block);   p(v->slot_state);
    p(v->ctl);
    mix((uint64_t)v->block_bytes);      mix((uint64_t)v->host_layer_stride);
    mix((uint64_t)v->slots);            mix((uint64_t)v->host_bytes);
    return h | 1;
}

const RadKVStream* kvstream_step_view(RadKVStream* out, const RadKVStream* src, bool per_rank,
                                      const void* kv0, const void* kvr) {
    if (!src) return nullptr;
    *out = *src;
    /* Rebase a follower's maps into its own pool by the offset its arena buffers take. */
    if (!per_rank && kv0 && kvr) {
        out->res        = on_rank(kvr, kv0, src->res);
        out->slot_block = on_rank(kvr, kv0, src->slot_block);
        out->slot_state = on_rank(kvr, kv0, src->slot_state);
        out->ctl        = on_rank(kvr, kv0, src->ctl);
    }
    return out;
}

}  /* namespace rad */
