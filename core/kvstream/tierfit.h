/* tierfit.h -- the KV fit with the NVMe tier on: from the STORE, not the mirror
 * (design/NVME-KV-DESIGN-1206.md §1 "Accounting and the kit", §4 S4, §5 "Sizing").
 *
 * With the mirror (RADIANCE_KV_NVME unset, or NOMIRROR unset) a streamed group keeps its whole id
 * space in pinned host memory AND, with the tier on, its row cache beside it, so a start's fit is
 *
 *     KVS_CTX = (MemAvailable - fixed - TIER_CACHE) / (mirror GiB a 1M + heap GiB a 1M)
 *
 * where the mirror is 13.17 GiB a 1M tokens on the DS line and 12.5 GiB a 1M on the Qwen 4 form
 * (the kit's HOSTGPM + HEAPGPM; run-q4comb1.sh hostfit). TIER_CACHE exists in BOTH modes -- the row
 * plane is the tier's read cache, not a NOMIRROR-only object (the 07.12 card gate measured 16.5 GiB
 * of row planes a start that priced them at 0.000) -- and it is a FIXED cost, not one a token:
 *
 *     TIER_CACHE = rows * row_bytes             the row plane (one row = one block, every layer)
 *                + 32 B * blocks                the store's host index (KvnvmeStore::Entry, 32 B)
 *
 * With RADIANCE_KV_NVME=1 and RADIANCE_KV_NVME_NOMIRROR=1 the mirror term leaves the host budget and
 * the store bounds the id space:
 *
 *     blocks = store_bytes / pitch
 *     tokens = blocks * block_tokens
 *     sessions x tokens a 1M <= tokens
 *
 * `row_bytes` is the plane's own bytes a row (`bytes_per_block`, one block every layer); `pitch` is
 * the store's padded extent. A start is sized against NVMe. The kit reads the numbers off the
 * "nvme kv tier fit:" line (core/kvstream/nvmetier.cpp, nvmetier_fit_report): TIER_CACHE_GiB, the
 * store's GiB a 1M (store_bytes_per_1m, the whole extent pitch a block), and the store's session
 * bound. Its host term always subtracts `TIER_CACHE_GiB` and, under NOMIRROR only, loses HOSTGPM
 * (the mirror); HEAPGPM -- the dense-read block keys, which do not move to NVMe -- stays.
 *
 * This header is arithmetic only: no allocation, no environment and no device, so the unit tests
 * drive it directly and a tool can price a start without one.
 *
 * What is NOT priced here, by design: the store's extent array and free list (another ~24 B an
 * extent, S1's ring), the row map / bad map (4 + 1 B an id) and the hot policy's mark (4 B an id).
 * They are engine-side, an order below the pitch term at the served shapes; S5's card round reads
 * the process's RSS to settle whether they belong. The 32 B an id this header names is the index
 * S1 measured (kvnvme.h "Entry ... ~32 B/id = 251 MB a rank at 7.86 M ids").
 */
#pragma once
#include <cstdint>
#include <limits>

namespace rad {

struct KVTierFitIn {
    int64_t mem_bytes = 0;            /* MemAvailable, or the budget's byte figure */
    int64_t fixed_bytes = 0;          /* everything not KV: the kit's 2 GiB + HFLOOR + OTHERG */
    int64_t token_unit = 1000000;     /* the kit's "1M": its hostfit multiplies by 1e6/1048576 */
    int64_t block_tokens = 0;         /* tokens a block (4 for the Qwen 4 page) */
    int64_t pitch = 0;                /* one extent: a block, every layer, rounded to 4 KiB */
    int64_t row_bytes = 0;            /* one row's own bytes (bytes_per_block, every layer); 0 = pitch */
    int64_t store_bytes = 0;          /* RADIANCE_KV_NVME_GIB << 30 */
    int64_t rows = 0;                 /* RADIANCE_KV_NVME_ROWS: the row plane */
    int64_t index_bytes_per_id = 32;  /* KVNvmeStore::Entry */
    bool    mirror = true;            /* false = RADIANCE_KV_NVME_NOMIRROR: the store is the authority */
    int64_t mirror_bytes_per_1m = 0;  /* today's mirror term a 1M tokens (the kit's HOSTGPM) */
    int64_t heap_bytes_per_1m = 0;    /* the per-session host cost that stays (the kit's HEAPGPM) */
};

struct KVTierFitOut {
    int64_t cache_bytes = 0;        /* TIER_CACHE: rows * row_bytes + index (the tier's row cache, mirror or not) */
    int64_t blocks = 0;             /* the id space the store holds */
    int64_t tokens_store = 0;       /* blocks * block_tokens */
    int64_t tokens_host = 0;        /* what the host pays, in tokens; INT64_MAX when it pays nothing */
    int64_t tokens = 0;             /* the start's KVS_CTX ceiling (min of the two with NOMIRROR) */
    int64_t store_bytes_per_1m = 0; /* pitch * ceil(1M / block_tokens): the store's GiB a 1M */
};

/* Blocks `bytes` of store holds at `pitch`; 0 for a non-positive pitch. */
inline int64_t kv_tier_blocks_for(int64_t bytes, int64_t pitch) {
    return pitch > 0 && bytes > 0 ? bytes / pitch : 0;
}

/* The ADMISSION bound with the store as the read authority: min(the host fit's tokens, the store's
 * tokens), where the store's tokens are `blocks x block_tokens` at this group's pitch. `host_tokens`
 * is what the kit's hostfit gave (RADIANCE_FN4_KVS_CTX in tokens; 0 = no host bound). This is the
 * number the scheduler's admission must decide against once the ring is what holds the KV: a session
 * the ring cannot hold is exactly what an over-admission is, and it must be refused BEFORE it runs,
 * never as a mid-sequence stall (design §2 "Failure modes", §4 S4). The fit above reports the same
 * number as `KVTierFitOut::tokens`; this form is what a caller that has only the budget and the
 * group's geometry needs (core/mem/kv.cpp's available_blocks, core/kvstream/bringup.cpp's start). */
inline int64_t kv_tier_admission_tokens(int64_t host_tokens, int64_t store_bytes, int64_t pitch,
                                        int64_t block_tokens) {
    if (pitch <= 0 || block_tokens <= 0 || store_bytes <= 0) return host_tokens;
    const int64_t store = kv_tier_blocks_for(store_bytes, pitch) * block_tokens;
    return host_tokens > 0 && host_tokens < store ? host_tokens : store;
}

/* The fit. With the mirror (today, or NOMIRROR unset) nothing about the tier enters the host term
 * and the store does not bound it (its capacity is still reported): the answer is the kit's current
 * one, in tokens. With NOMIRROR the mirror term leaves the host budget and TIER_CACHE takes its
 * place; the store's id space is a hard second bound. Fixed / per-session costs are taken as given:
 * the function never guesses a constant the kit owns. */
inline KVTierFitOut kv_tier_fit(const KVTierFitIn& in) {
    KVTierFitOut out;
    const int64_t unit = in.token_unit > 0 ? in.token_unit : 1000000;
    if (in.block_tokens > 0 && in.pitch > 0)
        out.store_bytes_per_1m = (unit + in.block_tokens - 1) / in.block_tokens * in.pitch;
    /* The store's own facts, whether or not it bounds the start today. */
    out.blocks = kv_tier_blocks_for(in.store_bytes, in.pitch);
    out.tokens_store = in.block_tokens > 0 ? out.blocks * in.block_tokens : 0;
    /* The row cache exists with the mirror on too (it is the tier's read cache) and costs this much:
     * price it either way. With the mirror the host term then keeps HOSTGPM *and* loses this, the
     * honest total -- the 07.12 card gate measured 16.5 GiB of row planes a start that this line
     * called 0.000. Under NOMIRROR the arithmetic is unchanged. */
    {
        const int64_t row_bytes = in.row_bytes > 0 ? in.row_bytes : in.pitch;
        out.cache_bytes = in.rows > 0 && row_bytes > 0 ? in.rows * row_bytes : 0;
        if (in.index_bytes_per_id > 0) out.cache_bytes += in.index_bytes_per_id * out.blocks;
    }
    const int64_t avail = in.mem_bytes - in.fixed_bytes - out.cache_bytes;
    const int64_t per_1m = (in.mirror ? in.mirror_bytes_per_1m : 0) + in.heap_bytes_per_1m;
    if (per_1m <= 0) {
        out.tokens_host = std::numeric_limits<int64_t>::max();   /* nothing a token costs the host */
    } else {
        out.tokens_host = avail <= 0 ? 0 : avail / per_1m * unit;
    }
    /* With the mirror the id space is the host's own (KVS_CTX); with NOMIRROR the store bounds it. */
    out.tokens = !in.mirror && out.tokens_store > 0 && out.tokens_store < out.tokens_host
                     ? out.tokens_store : out.tokens_host;
    return out;
}

}  /* namespace rad */
