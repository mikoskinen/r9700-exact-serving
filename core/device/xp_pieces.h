/* xp_pieces.h -- the copy section of a prefetch-queue DMA list (core/device/aql.cpp a_xp_list), as packets handed to a callback.
 *
 * Qwen lane L2 lever KVX-T (03.12.2026): a gated list waits, before every piece of at most kXpGatePiece bytes, until the card's
 * SDMA-AR busy word (rad_kvx_busy_word; libr4d FENCEs 1 after a launch's first POLL and 0 after its done FENCE) reads 0, so the
 * KV stage's copies never share the copy engines' time with the collective copies (time separation). An ungated list is
 * today's: one COPY per at most kXpMaxCopy bytes of each range, nothing else. Either way the COPY packets cover the same source
 * and destination bytes in the same order (only the cut differs), which tests/kvx_pieces_test.cpp checks against this very
 * function on random range lists (with a control that must fail).
 *
 * Header-only and free of the backend, so the host test compiles it alone. */
#pragma once
#include <cstdint>

namespace rad {
namespace kvx {

constexpr uint32_t kXpSdmaCopy  = 1;            /* COPY, sub-op LINEAR (aql.cpp kSdmaCopy) */
constexpr uint32_t kXpSdmaPoll  = 8;            /* POLL_REGMEM (aql.cpp kSdmaPoll) */
constexpr uint64_t kXpMaxCopy   = 0x3fffe0;     /* the largest count a linear copy carries (aql.cpp kSdmaMaxCopy) */
constexpr uint64_t kXpGatePiece = (uint64_t)1 << 20;   /* a gated list's piece = the DMA lane's yield piece (aql.cpp kYieldBytes) */

/* emit(const uint32_t* dw, int n) for each packet in order: a gated list a 6-dword POLL (busy word & 1 == 0, retry forever)
 * before each piece; every piece one 7-dword COPY. Returns the first nonzero emit result (and stops), else 0. */
template <class Emit>
inline int xp_copy_section(int n, const uint64_t* src, const uint64_t* dst, const uint64_t* bytes, uint64_t busy_addr,
                           Emit&& emit) {
    const bool gated = busy_addr != 0;
    const uint64_t piece = gated ? kXpGatePiece : kXpMaxCopy;
    const uint32_t poll[6] = { kXpSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                               (uint32_t)busy_addr, (uint32_t)(busy_addr >> 32), 0u, 1u /* the low bit */,
                               10u /* interval */ | (0xfffu << 16) /* retry forever */ };
    for (int i = 0; i < n; ++i)
        for (uint64_t o = 0; o < bytes[i]; o += piece) {
            const uint64_t len = bytes[i] - o < piece ? bytes[i] - o : piece;
            const uint64_t sa = src[i] + o, da = dst[i] + o;
            if (gated) { const int rc = emit(poll, 6); if (rc) return rc; }
            const uint32_t cp[7] = { kXpSdmaCopy, (uint32_t)(len - 1), 0u, (uint32_t)sa, (uint32_t)(sa >> 32),
                                     (uint32_t)da, (uint32_t)(da >> 32) };
            const int rc = emit(cp, 7);
            if (rc) return rc;
        }
    return 0;
}

/* One ungated COPY packet's dwords (an xp_copy_section segment): 7. A list also carries a poll,
 * a fence and the finish word; the batch planner leaves kXpListSlack of those. */
constexpr int64_t kXpCopyDwords = 7;
constexpr int64_t kXpListSlack   = 64;

/* How many segments one list may carry for a ring of `ring_dwords`: the ring minus the slack,
 * one COPY a segment. At least 1 (a single segment is the smallest list there is). */
inline int64_t xp_seg_max(int64_t ring_dwords) {
    const int64_t room = ring_dwords - kXpListSlack;
    return room >= kXpCopyDwords ? room / kXpCopyDwords : 1;
}

/* The batches a fill of `n_segs` needs at `max_segs` a list (>= 1): the batch count, or 0 when n
 * is not positive. The caller submits this many bounded lists and waits for each before the next:
 * a list longer than the ring would block the submitting thread inside the engine's room check
 * while the engine waits for that list's own arm. */
inline int64_t xp_batches(int64_t n_segs, int64_t max_segs) {
    if (n_segs <= 0) return 0;
    if (max_segs < 1) max_segs = 1;
    return (n_segs + max_segs - 1) / max_segs;
}

/* ---- the batch size in DWORDS (07.12. review, M2): a segment is not one packet.
 *
 * `xp_copy_section` emits one 7-dword COPY a piece of at most kXpMaxCopy bytes, and a gated list a
 * 6-dword POLL before every piece of at most kXpGatePiece bytes. A plan that counted one 7-dword
 * packet a segment under-counted a gated list by up to 2x and a long range by kXpMaxCopy's worth,
 * so a "fits the ring" batch overran it, and `dma_put` then blocked the submitting thread in its
 * room wait while the ring waited for that list's own mark -- the mirror-mode stage wedge (mirror
 * stage ranges are multi-MiB; the 07.12 gate C jam is the same class at 1M). */
constexpr int64_t kXpPollDwords = 6;

/* The dwords one range of `bytes` costs in a list, its POLLs included. */
inline int64_t xp_range_dwords(uint64_t bytes, bool gated) {
    const uint64_t piece = gated ? kXpGatePiece : kXpMaxCopy;
    const int64_t n = (int64_t)((bytes + piece - 1) / piece);
    return n * (kXpCopyDwords + (gated ? kXpPollDwords : 0));
}

/* The ranges one list may carry from `n_segs` at `bytes` for a ring of `ring_dwords`: the longest
 * prefix whose dwords fit in ring - kXpListSlack, at least one (a single range is the smallest list
 * there is; a lone range larger than the room is refused by the caller by name, never waited on). */
inline int64_t xp_batch_segments(int64_t n_segs, const uint64_t* bytes, bool gated,
                                 int64_t ring_dwords) {
    if (n_segs <= 0 || !bytes) return 0;
    const int64_t room = ring_dwords - kXpListSlack;
    int64_t used = 0, k = 0;
    while (k < n_segs) {
        const int64_t d = xp_range_dwords(bytes[k], gated);
        if (used + d > room) {
            if (k == 0) ++k;   /* a single over-size range: its own list, refused by the caller */
            break;
        }
        used += d;
        ++k;
    }
    return k > 0 ? k : 1;
}

/* The number of lists a fill of `n_segs` ranges takes at this ring (>= 0). */
inline int64_t xp_batches_for(const uint64_t* bytes, int64_t n_segs, bool gated,
                              int64_t ring_dwords) {
    int64_t b = 0, i = 0;
    while (i < n_segs) {
        i += xp_batch_segments(n_segs - i, bytes + i, gated, ring_dwords);
        ++b;
    }
    return b;
}

}  // namespace kvx
}  // namespace rad
