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
 *
 * S4 adds three things:
 *   RADIANCE_KV_NVME_NOMIRROR=1   the store is the read authority: no mirror fallback in the tier,
 *                                 and a block with neither row nor extent fails loudly (see
 *                                 core/mem/kvnvmetier.h, "S4"). Off by default.
 *   the hot set's feed           each sequence's sink block and its last N complete blocks, read
 *                                 from the scheduler's own block tables (KVManager::block_table,
 *                                 seq_tokens, first_block_pos) at the step's commit -- the smallest
 *                                 correct source, no scheduler change.
 *   the fit                      nvmetier_fit_report(): the TIER_CACHE and the store's id-space
 *                                 bound, as one start line (core/kvstream/tierfit.h is the rule).
 */
#pragma once
#include "rad_runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class KVManager;

/* The switch, read once per process. */
bool nvmetier_on();
/* RADIANCE_KV_NVME_NOMIRROR=1 with the tier on: the store is the read authority, so a fetch the
 * tier could not serve must fail the step (there is no mirror fallback to make it exact). False
 * whenever the tier is off. */
bool nvmetier_nomirror();
/* RADIANCE_KV_NVME_WRITE_AT_COMPLETION=1 with the tier on: a block is written to the store the
 * moment the step that completes it commits (nvmetier_complete), not only when its row is evicted.
 * False whenever the tier is off; off by default. */
bool nvmetier_write_at_completion();

/* S4-PFX (14.12.2026) -- THE STORE-BACKED PREFIX TIER. Under NOMIRROR an adopted prefix block is
 * readable exactly when the store holds its extent for the id's current incarnation (every rank's
 * own store: the KV heads are sharded). A hit is now taken up to the first block the store does not
 * back, and the rest of its tokens are recomputed -- the design's S4 ("the prefix cache's host tier
 * becomes store-backed") in the form this line needs, since a streamed group's entries keep their
 * block ids and their bytes are the store's. Nothing is written here: the completion (S5,
 * write-at-completion) is what makes a block final AND resident, and the cache keeps the id's
 * reference alive so its extent is never released under it.
 *
 *   nvmetier_prefix_tier()        RADIANCE_KV_NVME_PREFIX_TIER, default ON: 0 restores PREFIX-NM
 *                                 (every hit refused under NOMIRROR, byte for byte). Only a NOMIRROR
 *                                 start is affected; false whenever the tier is off.
 *   nvmetier_prefix_unbacked()    the LEADING count of `blocks` every open NOMIRROR tier backs
 *                                 (n = all of them; the tier's prefix_backed_run states the rule).
 *                                 Called at admission, before adopt(): a read-only walk of the
 *                                 finality map and the store's index -- no row, no clock, no byte. */
bool    nvmetier_prefix_tier();
int64_t nvmetier_prefix_unbacked(const int32_t* blocks, int64_t n);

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

/* THE RANK A STEP VIEW BELONGS TO (the engine states it where it builds each rank's view, batch.cpp /
 * batch_wire.cpp: kvstream_step_view). A rank's tier keeps the STORE file of its own rank, in BOTH
 * forms -- `RADIANCE_KV_NVME_PATH` for rank 0, `<path>.r<rank>` above it: one writer, one ring, no
 * cross-rank lock (design §2 "Block format"). Under NOMIRROR each rank's block bytes are its own (the
 * KV heads are sharded; two head-mates hold the same span but each rank's rows are its own
 * allocation) and every rank's tier writes and reads its own file; with the mirror the store is one
 * cache beside rank 0 (its old role), so only rank 0's tier writes or reads an extent and a peer's
 * per-commit call is bookkeeping alone (the 04:35 defect: all four ranks on one file, overwriting
 * each other's extents). A view nobody stated is rank 0 (a host test, or a single-view caller: one
 * store, the path as given). The rank must be stated BEFORE the view's first call -- the batch build
 * does it before the resolve is issued -- or the tier opens against the wrong file. */
void nvmetier_view_rank(const RadKVStream* st, int rank);

/* The fetch driver (S2's read path; S3's hot step when the policy is on): make every block the ring
 * holds resident in a row, so the next step reads it from there. With RADIANCE_KV_NVME_HOT=1 this is
 * the tier's hot_step -- the ring's ids are the selection that just ran (the same record lever PIN's
 * row would carry) and, since a selection's churn is slow, also this branch's only prediction for the
 * next one, so the prefetch fills what they do not already have in a row. `ids` comes from the
 * probe's copy of slot_block (`slots` x layers, -1 for a free slot; a repeat is one block). A block
 * whose payload the store refuses fails the call (RAD_E_STATE) -- a step must never run on bytes the
 * store did not vouch for; with NOMIRROR a block the store does not hold at all fails it too (there
 * is no mirror fallback).
 *
 * `feed` (S4, optional) is the caller's sink and local ids, off the scheduler's block tables; the
 * policy pins them with the selection. It is ignored when the policy is off or the tier is off. */
struct NVMeTierFeed {
    std::vector<int32_t> sink;   /* each sequence's block at position 0 (the first `HotCfg.sink`) */
    std::vector<int32_t> local;  /* each sequence's last `HotCfg.local` COMPLETE blocks, oldest first */
};
int nvmetier_fetch(const RadKVStream* st, const int32_t* ids, int64_t n, int64_t* fetched = nullptr,
                   int64_t* missing = nullptr, const NVMeTierFeed* feed = nullptr,
                   std::vector<int32_t>* filled = nullptr);

/* S4-LRUO4 (15.12.): THE SELECTION TABLE'S CALL -- the same driver, but the non-hot path takes the
 * tier's incremental TABLE walk (ensure_ids_table): the table is diffed against the previous call
 * and only the changed ids are walked, while the blocks the table names are kept in the held LRU
 * list by a refcount. Only the engine's stream_probe_take (the ring's whole slot->block table) may
 * call this: every other caller (nvmetier_fetch, nvmetier_fetch_group's stage-run lists) keeps
 * the plain dedupe + ensure_ids path so a small list never replaces the table's state. */
int nvmetier_fetch_table(const RadKVStream* st, const int32_t* ids, int64_t n, int64_t* fetched = nullptr,
                         int64_t* missing = nullptr, const NVMeTierFeed* feed = nullptr,
                         std::vector<int32_t>* filled = nullptr);

/* S3's PEER PREFETCH: fetch `ids` on one rank's tier -- the list rank 0's fetch driver moved bytes
 * for -- so every rank's plane is a cache of the same selection. A rank's own misses the list does
 * not cover ring its own doorbell. Under NOMIRROR a refused payload fails (the step's rule); a full
 * plane defers, as in the driver. */
int nvmetier_fetch_ids(const RadKVStream* st, const int32_t* ids, int64_t n);

/* THE GROUP'S FETCH (the stage seam, S6 rows mode): make every id resident in EVERY rank's tier of
 * the group and answer ONE verdict for the whole group. Every rank's resolve and stage read their
 * own rows, so the fetch cannot be decided per rank: under NOMIRROR a rank that failed alone would
 * skip the pass's setup while its peers issue theirs and wait on the device collectives for kernels
 * it never launches (the 07.12 NOMIRROR stop's hang). RAD_OK only when every rank served every id;
 * otherwise the status of the FIRST rank (in the order given) that failed, with `*bad_rank` and
 * `*bad_block` naming it -- the same answer for every rank, so the engine fails the step once,
 * before any rank is released. `fetched` / `missing` sum the ranks. */
int nvmetier_fetch_group(const RadKVStream* const* sv, int n_ranks, const int32_t* ids, int64_t n,
                         int64_t* fetched = nullptr, int64_t* missing = nullptr,
                         int* bad_rank = nullptr, int32_t* bad_block = nullptr);

/* S3-P -- THE STAGED PASS'S ROW RETURN (core/mem/kvnvmetier.h, "the staged pass's row return").
 * RADIANCE_KV_NVME_STAGE_RETURN=0 turns it off; it is otherwise part of the rows mode (NOMIRROR +
 * the row cache) and does nothing when the tier is off or the mirror is the authority.
 *
 *   nvmetier_stage_pass(st, 1)  the host states that a STAGED pass of this group is about to fill its
 *                               stage (kvstream_enter): the tier re-adopts the rows the policy parked
 *                               (no byte moved) and stops lowering rows to keep the reserve until the
 *                               commit, so the pass's staged set is not evicted out from under it.
 *   nvmetier_stage_pass(st, 2)  the same for a STAGED RIDING pass (lever RIDE: the prefill ranges
 *                               stage, the decode rows resolve on the ring). Its window stays SHUT --
 *                               no live row may be lowered under a resolve on the card -- and the
 *                               fill is served from the parked reserve's own share instead
 *                               (core/mem/kvnvmetier.h, "THE RIDING FILL'S SHARE").
 *   nvmetier_stage_pass(st, 0)  the pass is over / this pass does not stage.
 *   nvmetier_stage_return(st)   the fill states that the blocks whose copies have LANDED (or, with an
 *                               empty list, that no list is in flight) may have their rows taken back
 *                               now: released inside the pass, not parked to the commit. The bytes are
 *                               not lost -- the extent is written first and a re-fetch is CRC- and
 *                               incarnation-checked -- so it is a cache event (rule A / rule B exact).
 *                               Returns the rows taken; pinned rows are never taken (the step's own
 *                               written blocks and its tails are its own).
 * The contract is the caller's: a row may be returned only when no launch of the pass can read its
 * block's bytes again. In a non-riding staged pass the only readers are the host-built stage lists
 * (the pass issues no resolve), and a list is waited for before the next fill -- which is exactly the
 * point stage_return() is called at (core/kvstream/stage.cpp). */
bool    nvmetier_stage_return_on();
void    nvmetier_stage_pass(const RadKVStream* st, int on);
/* 13.12.: a pass that ended WITHOUT its commit (its fill failed by name, the step was refused) left
 * the window open and the reserve un-parked; the next pass's enter settles it (closes the window and
 * runs maintain_reserve(), the commit's own reserve restore) so ONE failed fill cannot cascade into
 * every later build's "block(s) this step writes have no row". A pass that committed is a no-op. */
void    nvmetier_stage_settle(const RadKVStream* st);
int64_t nvmetier_stage_return(const RadKVStream* st, const int32_t* blocks, int64_t n);
int64_t nvmetier_stage_return_any(const RadKVStream* st, int64_t n);

/* THE PER-COMMIT CALL (S5): the blocks a step has just COMPLETED (whole blocks whose last token
 * this step committed). It marks them FINAL -- the precondition for a row, so a reused or partial
 * block id can never be served from another block's row (the 07.12 gate A exactness defect) -- and,
 * with RADIANCE_KV_NVME_WRITE_AT_COMPLETION, writes each one's bytes to the store and publishes them
 * before returning (the presence fence before anything may name them; the bytes are the mirror's and
 * the store CRC-32C checks them). It also re-hands the rows parked since the previous call. A no-op
 * when the tier is off; `blocks` may be null / `n` 0 (a step that completed nothing still parks
 * nothing and drains). RAD_E_STATE when a write could not be published: the step must fail. A rank
 * whose tier does not own the group's store (the mirror form's peers, nvmetier_view_rank) marks and
 * unpins only: no extent is written. */
int nvmetier_complete(const RadKVStream* st, const int32_t* blocks, int64_t n,
                      int64_t* queued = nullptr, int64_t* failed = nullptr);

/* The step's TAIL blocks (each sequence's current partial block, 1..block_tokens-1 committed
 * tokens): written to the group's store at every commit under write-at-completion, published before
 * the fetch driver runs in the same commit. They are never marked final and get no row (a row would
 * be a snapshot of a block still being written); the resolve's copy for a tail reads the current
 * bytes, which this stage takes from the mirror. A no-op when the tier is off or not writing at
 * completion; `blocks` may be null / `n` 0. A peer of the mirror form's store owner writes nothing
 * (its tail has no store copy; only the owner's extents are ever read). */
int nvmetier_write_partials(const RadKVStream* st, const int32_t* blocks, int64_t n,
                            int64_t* written = nullptr);

/* S6 -- THE DEVICE WRITES THE ROW. Under NOMIRROR the architecture's store writes each block's KV
 * into the tier's row plane (`plane + host_row[block]*block_bytes`) instead of the host mirror, in
 * the same pass and before the resolve reads it. The build must therefore give every block a step's
 * tokens land in a row BEFORE the step is released: this call takes a free row, publishes the
 * presence word (`row_map[block]`) and leaves the CONTENT to the device. A block already rowed costs
 * nothing (a sequence's tail keeps its row across steps); a full plane is RAD_E_NOMEM and the step
 * fails by name (raise RADIANCE_KV_NVME_ROWS) -- never a token whose bytes have nowhere to go.
 * `*reserved` is the rows this call handed out. No-op when the tier is off. */
int nvmetier_reserve_rows(const RadKVStream* st, const int32_t* blocks, int64_t n,
                          int64_t* reserved = nullptr);
/* The same per-commit bookkeeping for a rank that does not own the group's store (S6, and the
 * mirror form's peers): mark the completed blocks final and unpin their rows in THAT rank's tier, no
 * store work. nvmetier_complete takes this path for a tier whose store_owner is false. */
int nvmetier_note_complete(const RadKVStream* st, const int32_t* blocks, int64_t n);

/* What the KV manager calls when a block id's incarnation ends (its refcount reached 0): the tier's
 * row and store extent for that id are not its bytes any more, and a reused id must start clean.
 * Plain function pointers (the slot hook's pattern, kvstream/slotc.h), set when the first tier
 * opens, so core/mem/kv.cpp reaches the tier without linking it: a test binary that links the
 * manager but not the tier keeps them null. `freed` is called from the thread that freed the block
 * and applies to every open tier (there is one streamed group; a same-id block in another group's
 * tier would only cost a refill). */
struct NVMeTierHooks {
    void* self = nullptr;
    void (*freed)(void* self, int32_t block) = nullptr;
};
inline NVMeTierHooks& nvmetier_hooks() {
    static NVMeTierHooks h;
    return h;
}

/* S6: the tier runs with the DEVICE writing its rows and no host mirror as the authority (the tier
 * is on and RADIANCE_KV_NVME_NOMIRROR is set). Every path that used to read the mirror must read a
 * row instead; the start refuses NOMIRROR from a plugin that declares neither `kv_store_streamed_rows`
 * nor a strict `kv_resolve_rows` (core/kvstream/bringup.cpp), so this flag implies both. */
bool nvmetier_rows_mode();

/* The tier's row map (by block, -1 = none) and this BOUND LAYER's row plane, for a caller that must
 * read a block's bytes from its row (S6: the prefill stage's fill, one layer at a time). Null when
 * the tier is off or the group has no plane. `*rows` is the plane's row count. */
const int32_t* nvmetier_row_map(const RadKVStream* st);
const uint8_t* nvmetier_plane_layer(const RadKVStream* st, int64_t layer, int64_t* rows);

/* The admission bound from the store (design §4 S4/S5; the rule is core/kvstream/tierfit.h
 * kv_tier_admission_tokens): min(the kit's host fit, tokens_store) for a streamed group of
 * `block_bytes` a block (every layer) and `block_tokens` tokens a block, at the ring's size
 * (RADIANCE_KV_NVME_GIB, the same number the group's tier opens with). 0 when even one block does
 * not fit. The start stores it (core/kvstream/bringup.cpp) where KVManager::available_blocks reads
 * it; nothing here allocates or opens a tier. */
int64_t nvmetier_admit_tokens(int64_t block_bytes, int64_t block_tokens);

/* The policy's sizes (KVNvmeTier::HotCfg::from_env(), read once), for the caller that builds a feed:
 * `on` false means sink / local are not used. */
struct NVMeTierHotCfg {
    bool    on = false;
    int64_t sink = 0;
    int64_t local = 0;
};
NVMeTierHotCfg nvmetier_hot_cfg();

/* S4's feed rule, pure: append to `feed` the sink id and the last `want_local` COMPLETE blocks of ONE
 * sequence's block table. `seq_tokens` is the sequence's committed length, `first_block_pos` the
 * position `table[0]` covers (0 for a full group), `block_tokens` the group's page. Complete blocks
 * are `table[0 .. (seq_tokens - first_block_pos)/block_tokens)`; a partial tail is never pinned. The
 * sink (the block at position 0) is pinned once it is complete. A table entry below 0 or outside the
 * group's id space is skipped by the tier. `want_sink` > 0 takes this sequence's sink (there is one
 * such id), `want_local` is the per-sequence tail length; both are the configured counts, applied to
 * every sequence (the design's sink is every running sequence's block at position 0). */
void nvmetier_feed_seq(const std::vector<int32_t>& table, int64_t block_tokens, int64_t seq_tokens,
                       int64_t first_block_pos, int64_t want_sink, int64_t want_local,
                       NVMeTierFeed* feed);

/* S4's fit, as one start line per streamed group (design §4 S4; the rule is core/kvstream/tierfit.h):
 * TIER_CACHE (rows x pitch + the store's 32 B an id), the store's id space and what it holds in
 * tokens, and the store's GiB a 1M tokens. The kit's hostfit reads it; empty when the tier is off or
 * the rank has no streamed group. */
std::string nvmetier_fit_report(const KVManager& kv);

/* One line a group, and every group's counters, for the engine's report. */
std::string nvmetier_report();

namespace kvstream {

/* THE CAUSE a by-name refusal prints, from the tier's verdict class (KVNvmeTier::block_verdict,
 * core/mem/kvnvmetier.h, reached through the rad_kv_nvme_block_verdict shim below). The engine's
 * three refusal sites (the group fetch's stage run, rank 0's strict latch, a follower's) each read
 * it here, so no site can print a class it did not ask for: before this, all three rendered classes
 * 3 and 4 as the class-2 sentence -- a stale refusal or a driver read error was reported as "no row
 * and no extent", which is false and sends the operator to the wrong fix. Classes 0/1/2 keep the
 * text they had (the class-1 sentence is the checksum; the fallthrough is everything else,
 * including the shim's -1 with the tier off). `adoption_hint` is the S6 strict site's note: a block
 * the prefix cache adopted has no row until the store backs it (never true of a stale or IO
 * refusal, so it is added only to the fallthrough). */
inline const char* block_verdict_text(int verdict, bool adoption_hint = false) {
    return verdict == 1
               ? "its store extent was refused by the checksum (a condemned block)"
           : verdict == 3
               ? "its store extent belongs to an earlier incarnation of the id (the read was refused)"
           : verdict == 4
               ? "the driver refused the transfer of its store extent (a read error, retried)"
           : adoption_hint
               ? "it has neither a resident row nor a store extent (an adopted block has no row until "
                 "the store backs it)"
               : "it has neither a resident row nor a store extent";
}

}  /* namespace kvstream */

}  /* namespace rad */

/* The architecture's hooks (arch/common/rad_arch.h, weak there). */
extern "C" int         rad_kv_nvme_on(void);
extern "C" const int32_t* rad_kv_nvme_rows(const void* st, long long layer, long long* rows,
                                           const void** plane);
/* The tier's per-block finality map (1 = the block's bytes are final), PINNED host memory, for a
 * group's id space; `*blocks` is its length. The resolve's optional `final` operand
 * (arch/common/rad_arch.h kv_resolve_issue): under NOMIRROR a selected block that is not final is a
 * cache event -- its bytes belong to the ring -- not the strict refusal. Null when the tier is off. */
extern "C" const uint8_t* rad_kv_nvme_final_map(const void* st, long long* blocks);
extern "C" int         rad_kv_nvme_fetch(const void* st, const int32_t* ids, long long n);
/* The block is FINAL (its bytes are complete); false when it is still being written. */
extern "C" int         rad_kv_nvme_is_final(const void* st, long long block);
/* BLKDBG: dump one block's row-map history (the strict refusal calls it; weak in the engine). */
extern "C" void        rad_kv_nvme_dump_block(const void* st, long long block);
extern "C" void        rad_kv_nvme_bell_dump(const void* st);
extern "C" int         rad_kv_nvme_block_verdict(const void* st, int32_t block);
/* AUDIT #1: the staged fill's hold -- the rows a built-but-uncopied piece names are not lowered.
 * THE EXCLUSION LIST (17.12.): the hold is the piece set's lifetime, and stage_protect names the rows
 * one plane descriptor reads (the fill's walk calls it before the descriptor is pushed). A release
 * (on = 0) clears the whole set -- the same host proofs the scalar hold had (core/kvstream/stage.cpp).
 * Neither changes a served byte: every OTHER row stays available to the floor and to the step's build. */
extern "C" void        rad_kv_nvme_stage_hold(const void* st, int on);
extern "C" int         rad_kv_nvme_stage_hold_live(const void* st);   /* 1 while the tier's set is live */
/* THE PIECE'S DESCRIPTOR, REGISTERED BY BLOCK (17.12.). `first_block` is the block whose row is
 * `first_row`; the descriptor reads `n_rows` consecutive rows and, by the walk's merge rule, the
 * consecutive blocks before them. The tier verifies row_map_[first_block + k] == first_row + k for
 * every k under its own lock and names the rows only when they all hold: the fill's rowmap read and
 * this call are not one critical section, and a row re-scattered between them would be a descriptor
 * that copies another block's bytes. Returns the rows newly named, or -1 when a row is no longer its
 * block's (the fill then fails by name; counted `prot stale`, which must stay 0). */
extern "C" long long   rad_kv_nvme_stage_protect_run(const void* st, int32_t first_block,
                                                     int32_t first_row, long long n_rows);
/* The block the tier's strict resolve last refused (the doorbell header's word 1; the kernel does not
 * write it into ctl[14], which is kvs_flat's claim counter). -1 when the tier has no doorbell. */
extern "C" int32_t     rad_kv_nvme_refused_block(const void* st);
