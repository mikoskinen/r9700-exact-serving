/* xprefetch.h -- next-layer expert prefetch at decode: what the host half (xprefetch.cpp) and the
 * kernels (xprefetch.hip) share.
 *
 * Under expert-tiered placement, a routed layer's GEMMs read off-card experts from the pinned host
 * pool across the link. A layer's router input predicts the next routed layer's choice well, so at
 * each routed layer the prefetch applies the next layer's router to this layer's router input,
 * copies the likeliest pinned-pool experts onto the card with the DMA engine, and points the next
 * layer's weight tables at the copies just before its GEMMs.
 *
 * Results never change: a copy holds the bytes of the pool slot it came from, and an entry is
 * redirected only where it still names that slot (compare-and-swap; a heat-engine move wins) and
 * only once the copy has landed. Late copies go unused; nothing waits for them.
 *
 * Pieces, per routed layer l predicting l+1:
 *   - at l's router input (Ctx::xp_predict): on its own stream, riding behind the compute dispatch
 *     that reads the input, xp_logits applies l+1's router and xp_plan writes the chosen copies to
 *     a mailbox in pinned host memory;
 *   - after l's routed down GEMM (Ctx::xp_mark): a ride on the compute stream that the DMA list
 *     polls, so the copies cross the link under l+1's attention, not under l's streamed experts;
 *   - a host thread hands each mailbox to the prefetch DMA queue: wait for the mark, copy, then
 *     write the request number to the group's done word;
 *   - before l+1's routed GEMMs (Ctx::xp_step, compute stream): restore the previous layer's
 *     entries (its GEMMs are earlier in the stream) and redirect l+1's if the done word matches.
 * The ring holds kXpGroups layers of kXpSlots copies; a group is reused three layers later, after
 * the step that restored its entries. */
#pragma once
#include <cstdint>
#include <cstdlib>

namespace rad {

constexpr int kXpSlots    = 2;    /* copies a layer: the link fits about two units between the marks */
constexpr int kXpSlotsMax = 16;   /* RADIANCE_XP_SLOTS's / RADIANCE_XO_SLOTS's ceiling: records, mailboxes, done words */
constexpr int kXpGroups   = 3;
constexpr int kXpRows     = 16;   /* decode passes; a wider pass makes no prediction (RADIANCE_XP_ROWS raises it) */
constexpr int kXpMaxRows  = 64;   /* RADIANCE_XP_ROWS's ceiling: the logits buffer and the plan's candidates */
constexpr int kXpMaxK     = 16;
constexpr int kXpMaxNe    = 512;
constexpr int kXpMaxPools = 4;
constexpr int kXpParts    = 4;    /* the weights one expert's unit is made of */
/* tp8 loop D158 (fn4 pp_xo_skip bit 4, DECODE round 127): XO's gate_up copy job ends at the next multiple of this above the down
 * codes' start instead of at it, so the bytes right after the gate_up region (at R4D_MXF_D3=2 PAD4K=0 the down codes, from
 * +3,363,840 B) land with the gate_up part; the down job takes the rest. Placement only: the same bytes, two jobs. */
constexpr uint64_t kXoCutAlign = (uint64_t)1 << 16;
#if defined(__HIPCC__)
#define RAD_XO_HD __host__ __device__
#else
#define RAD_XO_HD
#endif
/* XO's cut of one unit's copy (xo_begin): `gu_end` = the larger gate_up part offset, `dn_lo` = the smaller down part offset, `st` =
 * the pool's stride, `have_gu` / `have_dn` = the unit has gate_up / down code entries. Returns the gate_up job's bytes; *split false
 * = one job of `st` bytes (the whole slot). `align` 0 = today's cut at the down codes' start; a power of two = that start rounded up
 * to it (tp8 loop D158), whole when the rounded cut reaches the stride. */
RAD_XO_HD inline uint64_t xo_cut(bool have_gu, bool have_dn, uint64_t gu_end, uint64_t dn_lo, uint64_t st, uint64_t align,
                                 bool* split) {
    bool sp = have_gu && have_dn && gu_end < dn_lo && dn_lo > 0 && dn_lo < st;
    uint64_t cut = sp ? dn_lo : st;
    if (sp && align) {
        const uint64_t c2 = (dn_lo + align - 1) / align * align;
        if (c2 < st) cut = c2;
        else { sp = false; cut = st; }
    }
    *split = sp;
    return cut;
}

/* One copied unit: its table entries, what they held and what they hold while patched, and where the
 * layer's routing counts say whether the step used it. */
struct XpRec {
    void**         ent[kXpParts];
    void*          oldv[kXpParts];
    void*          newv[kXpParts];
    const int32_t* cnt;
    int32_t        place;
    int32_t        pad;
};
struct XpJob {
    uint64_t src, dst, bytes, tag;    /* tag: the request's number, written after the rest */
};
/* A group's mailbox, in pinned host memory: xp_plan writes the jobs, then `seq`. */
struct XpBox {
    XpJob             jobs[kXpSlotsMax];
    int32_t           n;
    volatile uint32_t seq;
};
struct XpPools {
    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], stride[kXpMaxPools];
    int32_t  n;
};
/* Restored records: [0] units copied, [1] of them the step routed; [2] units planned. */
struct XpStats {
    unsigned int copied, routed, planned, pad;
};

/* Copies a layer: RADIANCE_XP_SLOTS=N (1..kXpSlotsMax, read once), unset = kXpSlots. The ring holds
 * kXpGroups x this many units. */
inline int xp_slots() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_XP_SLOTS");
        const int v = e && *e ? std::atoi(e) : 0;
        return v >= 1 && v <= kXpSlotsMax ? v : kXpSlots;
    }();
    return n;
}
/* Lever XO's units a layer (rad_expert_stage): RADIANCE_XO_SLOTS=N (read once; 1..kXpSlotsMax / 2, a larger N is taken as
 * kXpSlotsMax / 2, since a unit can be two copies: its gate_up and its down region); unset or 0 = XO off. The stage ring
 * holds this many units. */
inline int xo_slots() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_XO_SLOTS");
        const int v = e && *e ? std::atoi(e) : 0;
        return v >= 1 ? (v <= kXpSlotsMax / 2 ? v : kXpSlotsMax / 2) : 0;
    }();
    return n;
}
/* XO's counters: routed pooled units seen, units planned, units whose gate_up copy had landed at the pooled gate_up, units
 * whose down copy had landed at the pooled down. */
struct XoStats {
    unsigned int routed, planned, landed, landed_dn;
};
/* The widest pass that is predicted for: RADIANCE_XP_ROWS=N (1..kXpMaxRows, read once), unset = kXpRows. */
inline int xp_rows() {
    static const int n = [] {
        const char* e = std::getenv("RADIANCE_XP_ROWS");
        const int v = e && *e ? std::atoi(e) : 0;
        return v >= 1 && v <= kXpMaxRows ? v : kXpRows;
    }();
    return n;
}

/* Device bytes the prefetch takes for `layers` routed layers with largest expert unit `unit` bytes:
 * the ring and its side buffers (exactly what Ctx::xp_open allocates), each rounded to the card's
 * 2 MiB allocation grain. */
inline int64_t xp_device_bytes(int64_t unit, int64_t layers) {
    constexpr int64_t kGrain = (int64_t)2 << 20;
    auto grains = [](int64_t b) { return (b + kGrain - 1) / kGrain * kGrain; };
    const int64_t ring  = (int64_t)(kXpGroups * xp_slots() + xo_slots()) * unit;
    const int64_t small = (int64_t)sizeof(XpRec) * kXpGroups * kXpSlotsMax + 4 * kXpGroups * kXpSlotsMax + (int64_t)sizeof(XpStats) +
                          4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe + layers * kXpMaxNe * kXpParts * 8 +
                          layers * kXpMaxNe * 4 +
                          (xo_slots() ? (int64_t)sizeof(XpRec) * kXpSlotsMax + 4 + (int64_t)sizeof(XoStats) + kXpMaxNe * (4 + 8 * 4 + 4) : 0);
    return grains(ring) + grains(small);
}

}  /* namespace rad */

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream);
/* The wide form: rows <= kXpMaxRows, n_embd % 256 == 0 and <= 8192, the projection bf16 or f32 (w_f32). */
extern "C" int rad_xp_logits2_launch(const uint16_t* h, const void* w, int w_f32, float* logits, uint32_t rows,
                                     uint32_t n_embd, uint32_t ne, void* stream);
/* score: RAD_XP_SCORE_* (0 = softmax as before); bias: f32 [ne] added to the score for the choice, or
 * null; slots: copies to plan (1..kXpSlotsMax). */
extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  int score, const float* bias, int slots, void* stream);
/* Lever XO's three kernels (Ctx::xo_stage / xo_split). */
extern "C" int rad_xo_begin_launch(const int32_t* cnt, const int32_t* place, uint32_t ne, void** const* map,
                                   rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec, int32_t* nrec,
                                   rad::XpBox* box, uint32_t seq, int slots, int32_t* sidx, uint64_t* saved, int32_t* scls,
                                   rad::XoStats* stats, uint64_t cut_align, void* stream);   /* cut_align: tp8 loop D158 */
extern "C" int rad_xo_mid_launch(void** const* map, uint32_t ne, const rad::XpRec* rec, const uint32_t* done, uint32_t seq,
                                 const int32_t* sidx, uint64_t* saved, int32_t* scls, rad::XoStats* stats, int down,
                                 void* stream);
extern "C" int rad_xo_end_launch(void** const* map, uint32_t ne, const rad::XpRec* rec, const int32_t* sidx,
                                 const uint64_t* saved, const int32_t* scls, void* stream);
extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream);
