/* cst.cpp -- see cst.h, which states the translation and why a translated pass reads today's bytes. */
#include "kvstream/cst.h"

#include <algorithm>

namespace rad {

KVCstState& kvcst() {
    static KVCstState s;
    return s;
}

bool kvcst_on() { return kvcst().group >= 0 && kvcst().cap > 0; }

bool kvcst_fits(int64_t blocks) { return !kvcst_on() || blocks <= kvcst().cap; }

std::atomic<int>& KVCstMap::test_mutation() {
    static std::atomic<int> m{0};
    return m;
}

int KVCstMap::translate(const KVCstBuild& b, KVCstOut* o) {
    const int mut = test_mutation().load(std::memory_order_relaxed);
    o->table.clear(); o->flat.clear(); o->runs.clear(); o->pairs.clear();
    o->blocks = 0; o->staged_rows = 0;
    if (b.bs <= 0 || b.bb <= 0 || b.cap <= 0 || b.pitch <= 0 || b.n_blocks <= 0 || b.n_tok < 0) return RAD_E_INVAL;
    if ((int64_t)slot_of_.size() < b.n_blocks) {
        slot_of_.resize((size_t)b.n_blocks, -1);
        stamp_.resize((size_t)b.n_blocks, 0u);
    }
    if (++cur_ == 0) {
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        cur_ = 1;
    }
    /* the staged blocks: dense slots in row order, table order */
    int64_t next = 0;
    for (const KVCstRow& r : b.rows) {
        if (!r.table) continue;
        if ((int64_t)r.table->size() > b.pitch) return RAD_E_SHAPE;   /* the builder's pitch covers every table */
        if (!r.staged) continue;
        ++o->staged_rows;
        for (const int32_t id : *r.table) {
            if (id < 0) continue;
            if ((int64_t)id >= b.n_blocks) return RAD_E_INVAL;
            if (stamp_[(size_t)id] == cur_) continue;
            stamp_[(size_t)id] = cur_;
            slot_of_[(size_t)id] = (int32_t)next;
            o->pairs.emplace_back(id, (int32_t)next);
            ++next;
        }
    }
    o->blocks = next;
    if (next > b.cap && mut != 5) return 1;
    /* the table: a staged row's slots, another row's ids */
    const int64_t rows = (int64_t)b.rows.size();
    o->table.resize((size_t)(rows * b.pitch));
    for (int64_t i = 0; i < rows; ++i) {
        const KVCstRow& r = b.rows[(size_t)i];
        const bool tr = r.staged || mut == 3;
        if (!tr && !b.fill_riding) continue;
        int32_t* row = o->table.data() + i * b.pitch;
        std::fill(row, row + b.pitch, -1);
        if (!r.table) continue;
        for (size_t j = 0; j < r.table->size(); ++j) {
            const int32_t id = (*r.table)[j];
            if (id < 0) continue;
            row[j] = !tr ? id : stamp_[(size_t)id] == cur_ ? slot_of_[(size_t)id] : -1;
        }
    }
    if (mut == 1) {
        /* the last staged row's last entry names its neighbour's slot */
        for (int64_t i = rows - 1; i >= 0; --i) {
            const KVCstRow& r = b.rows[(size_t)i];
            if (!r.staged || !r.table || r.table->empty()) continue;
            int32_t& e = o->table[(size_t)(i * b.pitch + (int64_t)r.table->size() - 1)];
            if (e >= 0) e = e > 0 ? e - 1 : e + 1;
            break;
        }
    }
    /* the identity store's flat slots: a staged row's host tokens at their block's slot; the advance rewrites a card row's */
    o->flat.assign((size_t)b.n_tok, -1);
    for (const KVCstRow& r : b.rows) {
        if (!r.staged) continue;
        for (int64_t k = r.tok0; k < r.tok0 + r.n_tok && k < b.n_tok; ++k) {
            const int32_t s = b.slot ? b.slot[k] : -1;
            if (s < 0) continue;
            if (mut == 4) { o->flat[(size_t)k] = s; continue; }
            const int64_t blk = (int64_t)s / b.bs;
            if (blk >= b.n_blocks || stamp_[(size_t)blk] != cur_) {
                /* a card row's host slot is an upper bound past its table (advance.h): the advance writes the real one */
                if (r.dev) continue;
                return RAD_E_STATE;
            }
            o->flat[(size_t)k] = (int32_t)((int64_t)slot_of_[(size_t)blk] * b.bs + (int64_t)s % b.bs);
        }
    }
    /* the ranges: mirror block b -> stage slot s(b), consecutive pairs joined (slots ascend in assignment order) */
    for (const auto& pr : o->pairs) {
        const int64_t src = (int64_t)pr.first * b.bb, dst = (int64_t)pr.second * b.bb;
        if (!o->runs.empty()) {
            KVStageRun& l = o->runs.back();
            if (l.off + l.bytes == src && l.dst + l.bytes == dst) { l.bytes += b.bb; continue; }
        }
        o->runs.push_back(KVStageRun{ src, b.bb, dst });
    }
    if (mut == 2 && !o->runs.empty()) o->runs.pop_back();
    return 0;
}

}  /* namespace rad */
