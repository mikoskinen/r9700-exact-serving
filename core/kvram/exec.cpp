/* exec.cpp -- see exec.h. */
#include "kvram/exec.h"

#include "device/device.h"
#include "mem/kv.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstring>

namespace rad {

KvramExec::~KvramExec() {
    for (Buf& b : ring_) {
        if (b.pending && b.ev) (void)rad_event_sync(b.ev);
        if (b.ev) rad_event_destroy(b.ev);
        if (b.p) rad_dev_free(b.p, RAD_MEM_HOST_MAPPED);
    }
}

int KvramExec::configure(const KVManager& kv, int device) {
    desc_.clear();
    device_ = device;
    for (const KVGroupPlan& p : kv.plans()) {
        if (!p.kvram() || !p.hb_host || !p.hb_res || !p.base) continue;
        D d;
        d.g = p.index;
        d.d.res = p.hb_res;
        d.d.host = p.hb_host;
        d.d.slots = (uint8_t*)p.base;
        d.d.host_stride = p.hb_host_stride;
        d.d.slot_stride = p.layer_stride();
        d.d.row = p.layer_bytes_per_block();
        d.d.layers = (int32_t)p.n_layers;
        d.d.n_blocks = p.n_blocks;
        d.d.n_slots = p.n_slots;
        if (!device_is_host() && d.d.row % 16) {
            RAD_ERR("KV group '%s': a KVRAM row of %lld bytes is not a multiple of 16 (kvram_apply copies 16-byte words)",
                    p.name.c_str(), (long long)d.d.row);
            return RAD_E_SHAPE;
        }
        desc_.push_back(d);
    }
    ring_.assign(4, Buf{});
    for (Buf& b : ring_) RAD_TRY(rad_event_create(&b.ev));
    return RAD_OK;
}

const KvramDesc* KvramExec::desc(int32_t g) const {
    for (const D& d : desc_) if (d.g == g) return &d.d;
    return nullptr;
}

int KvramExec::init_maps(RadStream s) {
    for (const D& d : desc_)
        RAD_TRY(rad_memset_async(d.d.res, 0xff, d.d.n_blocks * (int64_t)sizeof(int32_t), s));
    return RAD_OK;
}

int32_t* KvramExec::take(int64_t words, RadStream s, Buf** used) {
    (void)s;
    Buf& b = ring_[next_];
    next_ = (next_ + 1) % ring_.size();
    if (b.pending) {   /* the launch that read this buffer must be done before it is written again */
        if (rad_event_sync(b.ev) < 0) return nullptr;
        b.pending = false;
    }
    if (b.cap < words) {
        if (b.p) rad_dev_free(b.p, RAD_MEM_HOST_MAPPED);
        const int64_t cap = std::max<int64_t>(words, (int64_t)1 << 16);
        b.p = (int32_t*)rad_dev_alloc(cap * (int64_t)sizeof(int32_t), RAD_MEM_HOST_MAPPED);
        b.cap = b.p ? cap : 0;
        if (!b.p) return nullptr;
    }
    *used = &b;
    return b.p;
}

int KvramExec::apply(const std::vector<KvramList>& lists, RadStream s) {
    const int mut = kvram_knobs().test_mut;
    for (const KvramList& L : lists) {
        const KvramDesc* d = desc(L.g);
        if (!d || L.rec.empty()) continue;
        const int64_t n = (int64_t)L.rec.size() / 2;
        if (device_is_host()) {
            /* the host backend's stream is a queue with a worker: apply after what it holds, as wtab does */
            RAD_TRY(rad_stream_sync(s));
            for (int phase = 0; phase < 2; ++phase)
                for (int64_t i = 0; i < n; ++i) {
                    const int32_t b = L.rec[(size_t)(2 * i)], sl = L.rec[(size_t)(2 * i + 1)];
                    if (b < 0 || b >= d->n_blocks) continue;
                    if (phase == 0 && sl < 0) d->res[b] = -1;
                    if (phase == 1 && sl >= 0 && sl < d->n_slots) {
                        if (mut != 1)
                            for (int32_t l = 0; l < d->layers; ++l)
                                std::memcpy(d->slots + l * d->slot_stride + (int64_t)sl * d->row,
                                            d->host + l * d->host_stride + (int64_t)b * d->row, (size_t)d->row);
                        d->res[b] = sl;
                    }
                }
            ++launches_;
            continue;
        }
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
        Buf* used = nullptr;
        int32_t* w = take((int64_t)L.rec.size(), s, &used);
        if (!w) {
            RAD_ERR("kvram: no pinned buffer for %lld residency records", (long long)n);
            return RAD_E_NOMEM;
        }
        std::memcpy(w, L.rec.data(), L.rec.size() * sizeof(int32_t));
        /* clears first, then promotions: a block cleared and promoted in one step ends promoted (residency.cpp) */
        if (rad_kvram_apply_launch(d, w, n, 0, 0, (void*)s) != 0 ||
            rad_kvram_apply_launch(d, w, n, 1, mut == 1 ? 1 : 0, (void*)s) != 0) {
            RAD_ERR("kvram: the residency launch failed on device %d", device_);
            return RAD_E_DEVICE;
        }
        RAD_TRY(rad_event_record(used->ev, s));
        used->pending = true;
        launches_ += 2;
#else
        (void)s;
        return RAD_E_UNSUPPORTED;
#endif
    }
    return RAD_OK;
}

int64_t KvramExec::verify(RadStream s, int64_t* checked) {
    if (checked) *checked = 0;
    if (rad_stream_sync(s) < 0) return -1;
    int64_t bad = 0;
    for (const D& x : desc_) {
        const KvramDesc& d = x.d;
        std::vector<int32_t> res((size_t)d.n_blocks);
        if (rad_memcpy_async(res.data(), d.res, d.n_blocks * (int64_t)sizeof(int32_t), s) < 0 || rad_stream_sync(s) < 0)
            return -1;
        std::vector<int32_t> blk((size_t)d.n_slots, -1);
        for (int64_t b = 0; b < d.n_blocks; ++b) {
            const int32_t sl = res[(size_t)b];
            if (sl < 0) continue;
            if (sl >= d.n_slots || blk[(size_t)sl] >= 0) { ++bad; continue; }   /* out of range, or two blocks one slot */
            blk[(size_t)sl] = (int32_t)b;
        }
        /* each layer's slot stripe in pieces of <= 256 MiB, every held slot against its block's mirror row */
        const int64_t per = std::max<int64_t>(1, ((int64_t)256 << 20) / d.row);
        std::vector<uint8_t> buf((size_t)(std::min(per, d.n_slots) * d.row));
        std::vector<char> diff((size_t)d.n_slots, 0);
        for (int32_t l = 0; l < d.layers; ++l)
            for (int64_t s0 = 0; s0 < d.n_slots; s0 += per) {
                const int64_t m = std::min(per, d.n_slots - s0);
                if (rad_memcpy_async(buf.data(), d.slots + l * d.slot_stride + s0 * d.row, m * d.row, s) < 0 ||
                    rad_stream_sync(s) < 0)
                    return -1;
                for (int64_t k = 0; k < m; ++k) {
                    const int32_t b = blk[(size_t)(s0 + k)];
                    if (b < 0) continue;
                    if (std::memcmp(buf.data() + k * d.row, d.host + l * d.host_stride + (int64_t)b * d.row, (size_t)d.row))
                        diff[(size_t)(s0 + k)] = 1;
                }
            }
        for (int64_t sl = 0; sl < d.n_slots; ++sl) {
            if (blk[(size_t)sl] < 0) continue;
            if (checked) ++*checked;
            if (diff[(size_t)sl]) ++bad;
        }
    }
    return bad;
}

}  /* namespace rad */
