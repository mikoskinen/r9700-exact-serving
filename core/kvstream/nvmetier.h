/* nvmetier.h -- the process's NVMe KV tiers, one per streamed group (design/NVME-KV-DESIGN-1206.md §2,
 * stage S2: the read path and the write-on-eviction path; stage S3: the hot-cache policy and the
 * prefetch -- both behind off-by-default switches).
 *
 * core/mem/kvnvmetier.h is the tier itself (rows, the store, the fetch and write-back paths, the
 * policy). This file is what the engine and the architecture see: the group's tier opened from the
 * start's switch and geometry on first use, the row map and the layer's row plane that the resolve's
 * copy step reads, and the per-step fetch driver.
 *
 * The switches, read once:
 *   RADIANCE_KV_NVME=1          the tier (KVNvmeTier::switch_on). Unset: nvmetier_on() is false, no
 *                               tier is opened, no memory is taken and the resolve keeps today's op
 *                               and today's source (the host mirror), byte for byte.
 *   RADIANCE_KV_NVME_HOT=1      the hot-cache policy on top of it (S3): the selection that just ran,
 *                               plus the caller's sink and local ids, stay pinned; the rest is LRU.
 *   RADIANCE_KV_NVME_PREFETCH=1 arm the prefetch within the policy; RADIANCE_KV_NVME_SINK /
 *                               _LOCAL / _PREFETCH_MAX size it. See KVNvmeTier::HotCfg.
 * With the tier on and the policy off, the fetch driver is S2's ensure_ids, line for line.
 *
 * Geometry, from the group's own view (RadKVStream), the same numbers the resolve is built on:
 *   block_bytes  st->block_bytes                  one layer's block bytes (the copy length)
 *   blocks       st->host_layer_stride / block_bytes   the id space a selection names
 *   n_layers     st->host_bytes / st->host_layer_stride
 *   rows         RADIANCE_KV_NVME_ROWS, else the ring's depth + slack: one decode step's union is at
 *                most the ring (OPS.md "kv_resolve"), and the fetch driver runs one step behind it
 *   store        RADIANCE_KV_NVME_PATH (default /data/kvnvme/kvnvme.ring; its directory must exist),
 *                RADIANCE_KV_NVME_GIB (default 8)
 *
 * The two hooks the architecture calls are extern "C" and weak on its side (arch/common/rad_arch.h),
 * so a core without this file still builds and links: the switch then answers off.
 */
#pragma once
#include "rad_runtime.h"

#include <cstdint>
#include <string>

namespace rad {

/* The switch, read once per process. */
bool nvmetier_on();

/* One layer's view of a group's tier: the i32 row map over the id space (what the resolve's copy
 * step indexes) and the layer's row plane ([rows][block_bytes]). Empty (null) when the tier is off
 * or could not open. */
struct NVMeTierView {
    const int32_t* rows  = nullptr;
    int64_t        n_rows = 0;
    const uint8_t* plane  = nullptr;   /* layer l's rows: plane_layer(l) */
    int64_t        block_bytes = 0;
};

/* The view for a group and a layer, opening the group's tier on first use. Never null-checked by
 * the caller: an empty view means the tier is off (the caller then reads the mirror) or that the
 * open failed (logged once, and the caller refuses the step). */
NVMeTierView nvmetier_view(const RadKVStream* st, int64_t layer);
bool         nvmetier_ready(const RadKVStream* st);

/* The fetch driver (S2's read path; S3's hot step when the policy is on): make every block the ring
 * holds resident in a row, so the next step reads it from there. With RADIANCE_KV_NVME_HOT=1 this is
 * the tier's hot_step -- the ring's ids are the selection that just ran (the same record lever PIN's
 * row would carry) and, since a selection's churn is slow, also this branch's only prediction for the
 * next one, so the prefetch fills what they do not already have in a row. `ids` comes from the
 * probe's copy of slot_block (`slots` x layers, -1 for a free slot; a repeat is one block). A block
 * whose payload the store refuses fails the call (RAD_E_STATE) -- a step must never run on bytes the
 * store did not vouch for. */
int nvmetier_fetch(const RadKVStream* st, const int32_t* ids, int64_t n, int64_t* fetched = nullptr,
                   int64_t* missing = nullptr);

/* One line a group, and every group's counters, for the engine's report. */
std::string nvmetier_report();

}  /* namespace rad */

/* The architecture's hooks (arch/common/rad_arch.h, weak there). */
extern "C" int         rad_kv_nvme_on(void);
extern "C" const int32_t* rad_kv_nvme_rows(const void* st, long long layer, long long* rows,
                                           const void** plane);
extern "C" int         rad_kv_nvme_fetch(const void* st, const int32_t* ids, long long n);
