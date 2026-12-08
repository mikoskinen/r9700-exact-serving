/* kvnvmetier.h -- the NVMe KV tier's host row cache (design/NVME-KV-DESIGN-1206.md §2, stage S2).
 *
 * S1 (core/mem/kvnvme.h) is the ring file and its host index: one extent = one block, every layer of
 * the group, one rank, payload only, CRC-32C in the index. This file is the half that reads and
 * writes it on behalf of the engine: a cache of block ROWS in pinned host memory, each row holding
 * one block's bytes for every layer, and the two paths that move bytes between a row and the store.
 *
 *   read path            ensure(): a block with a row is a hit; a block with an extent is read back
 *                        (the store's CRC-32C is checked on every read, so a torn or foreign extent
 *                        is ABSENT, never wrong) and scattered into a row; a block with neither is
 *                        copied from the group's host mirror, which is where its bytes are today.
 *                        A block whose extent is refused for its payload FAILS LOUDLY: it is marked
 *                        bad, the counters record it, and ensure() returns an error. The engine must
 *                        refuse the step -- there is no path from a failed read to a served byte.
 *   write-on-eviction    evict(): a row about to be reused first makes sure its block is in the
 *                        store, gathering the block's layers out of the host mirror into one aligned
 *                        pitch buffer and queueing the store's writer thread (never the step path,
 *                        CkDisk's shape). The rows are clean copies, so a block already in the store
 *                        costs nothing.
 *
 * Layout of a row. The ring's per-layer view is what a kernel reads, so the plane is LAYER-MAJOR BY
 * ROWS: layer l's rows start at plane + l * rows * block_bytes and row r is at +r * block_bytes, i.e.
 * a layer's plane is exactly today's mirror's addressing with `rows` blocks in place of `blocks`.
 * The resolve's copy step therefore needs a row map and nothing else: no stride change, no new byte
 * pitch, one index (`host_row[block]`) between today's source and a row. A fetched block's layers
 * are scattered out of the store's one contiguous extent; a write-back's are gathered into it.
 *
 * The switch. `RADIANCE_KV_NVME=1` arms the tier; unset or 0 is today, byte for byte: the tier takes
 * no memory, opens no file, and every seam function answers "no row" so the caller reads the mirror.
 * Geometry comes from the group at bind time, the path and the ring's size from
 * RADIANCE_KV_NVME_PATH / RADIANCE_KV_NVME_GIB, and the row count from RADIANCE_KV_NVME_ROWS (a
 * caller that knows its resolve's union bound passes it in). S2 keeps the host mirror allocated, so
 * a fetch that finds neither row nor extent still has the authority to copy from.
 *
 * S4 -- RADIANCE_KV_NVME_NOMIRROR=1 -- makes the STORE the authority. fill_row() then has no mirror
 * arm and source() no mirror fallback: a block with a row is served from the row, a block with an
 * extent from the store (CRC checked), and a block with NEITHER fails loudly with RAD_E_STATE,
 * counted `absent`, and gets no row -- never a stale or zero-filled row. (The block is NOT marked
 * bad: absent is not corruption, and a block written to the store later is readable again.) With
 * the switch unset every line of this file runs as S2's/S3's. The mirror is still the WRITE source
 * (write-on-eviction gathers a block out of it), so this switch changes the read path only.
 *
 * S5 -- RADIANCE_KV_NVME_WRITE_AT_COMPLETION=1 -- feeds the store at the other end: a block is
 * written the moment it completes (the engine's commit, one call a step: complete_blocks), not only
 * when its row is evicted, and the write is PUBLISHED (the store's index says resident, the release
 * fence S2 uses) before the call returns. That is what makes a block the fetch driver has never
 * seen -- a first-seen block, the one S4's `absent` was for -- have an extent under NOMIRROR. Off
 * by default; with it unset the store is fed exactly as S4 fed it, and the default does not change.
 *
 * The mirror is still allocated in S5 (this switch makes NOMIRROR safe, it does not remove it): the
 * write gathers from it, and the resolve kernel's `-1` row fallback still reads it (see
 * docs/OPS.md "kv_resolve"; the ordering argument, and what is still missing for the ahead-issued
 * step, are stated in the S5 commit and in the engine's stream_complete_blocks).
 *
 * READ POOL -- RADIANCE_KV_NVME_READ_POOL=<n> -- overlaps a step's store reads on n reader threads
 * (core/mem/kvnvmepool.h) instead of paying one pread latency after another on the step thread. Off
 * (0 / unset) is the sequential fetch driver, byte for byte. It moves bytes only: the same store
 * reads (index check and CRC), the same rows reserved in choose_row()'s order, the same publication
 * of the row map and the clock, so a pooled run leaves the tier in the state the sequential loop
 * would -- same served bytes (rule A), same rows for a given batch (rule B) -- and the host test
 * compares a pool-off tier against a pool-on one over one fixture.
 *
 * INCARNATION -- why a row may hold a block at all (the 07.12 gate A exactness defect). A row is a
 * COPY of a block's bytes, and rows are keyed by block id; an id is handed out again when its block
 * is freed, and the engine fills rows for the ids the ring still holds (which include blocks that
 * left every sequence's history). So a row is exact only if the block's bytes cannot change after the
 * copy: complete blocks are immutable (design §2 "Ownership"), a block still being written is not.
 * Two signals keep the invariant, both per commit:
 *
 *   final[b]          set by the step that completes the block (complete_blocks), cleared when the
 *                     allocator frees the id (forget_block). A row may be filled only for a final
 *                     block, so a partial block never gets a row and the kernel reads the mirror for
 *                     it -- the same bytes it would read without the tier. A reused id therefore has
 *                     no row from its previous block, and a pre-completion fill cannot persist.
 *   parked rows       a row lowered by forget_block (or by the policy) is re-handed no earlier than
 *                     the NEXT complete_blocks call: a launch that read the old presence word has
 *                     completed by then (THE GUARD below), so no copy can read a row another block
 *                     was scattered into.
 *   ext_inc[b]        the store incarnation of the extent THIS tier published for the id. A read
 *                     validates the extent against it as well as the payload's CRC, so an extent
 *                     another write produced for the same id (a reused id's previous block, a torn
 *                     re-write) is refused as absent instead of served: the store knows block ids
 *                     and its own claim counter, not the allocator's incarnation, so the tier is
 *                     the only place that can bind the two.
 *
 * With the switch off and the mirror the authority, forgetting an id also gives its store extent
 * back (the bytes are still in the mirror); with write-at-completion the extent is written at the
 * completion instead, so an id's extent is always its current block's.
 *
 * S3 (this file's "the hot-cache policy" below) adds the half the caller should not have to write: a
 * hot set -- the caller's sink and local ids plus the selection that just ran, pinned -- an LRU over
 * everything else in the plane, and a prefetch of the prediction into free rows, so the plane keeps
 * the blocks the next steps will read instead of filling once and answering RAD_E_NOMEM for ever.
 * Off unless RADIANCE_KV_NVME_HOT=1; off, every line of this file runs as S2's.
 *
 * S3, THE ROW CACHE (this file's "the doorbell" below) makes the plane a cache under NOMIRROR: the
 * rows no longer have to hold the whole live set. A block's row may be taken back between steps (the
 * plane keeps a free-row RESERVE for the next step's build and misses, and the least recently used
 * unpinned rows above it are lowered one step ahead, THE GUARD's rule); a resolve that then needs a
 * block's bytes with no row rings the tier's DOORBELL -- a pinned host area past the finality map
 * that the resolve kernel can write and poll -- and the tier's service fetches the block's extent
 * (CRC-32C + incarnation checked) into a free row, publishes the row map and answers the kernel,
 * which copies from the row exactly as if the device had put it there. The strict latch stays the
 * alarm: FINAL + no row + no extent (the store does not hold it either) still fails the step by
 * name, and so does a launch that rings past the bell's capacity or waits past its bound. The
 * mirror's path never arms any of this: with NOMIRROR unset every line here is S2's/S3's.
 *
 * S3-P, THE STAGED PASS'S ROW RETURN (09.12.), makes a staged pass work with a plane smaller than
 * the set it stages: at the pass's fill the parked rows are RE-ADOPTED (their blocks published again,
 * no byte moved) and the reserve is held until the commit, and a row whose block's copies have landed
 * is released INSIDE the pass so the fill can fetch the next block (see "the staged pass's row return"
 * below). It never changes a served byte: a taken row's extent stays valid in the store, so a later
 * layer's need is one CRC-checked re-fetch.
 *
 * Not here, by design: the scheduler's capacity accounting. The FIT is core/kvstream/tierfit.h and
 * the start line core/kvstream/nvmetier.cpp's nvmetier_fit_report (S4); admission still asks the
 * block manager, and no line of this file decides how many sessions fit. Rows are handed out
 * lowest-free-first and taken back by explicit evict(); `rows_pinned` rows are never evicted by this
 * file, and an evicted row is never re-handed while a launch could still name it (see "the
 * hot-cache policy").
 */
#pragma once
#include "mem/kvnvme.h"
#include "mem/kvnvmepool.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

/* One row of the plane: which block it holds, and whether the tier may take it back. */
struct KVNvmeRow {
    int32_t block = -1;        /* -1: free */
    uint8_t pinned = 0;        /* the caller's: never evicted by choose_victim() */
    uint64_t lru = 0;          /* the last use, for the victim choice */
    uint8_t kind = 0;          /* KVRowKind: the policy's class (S3); Free when no block */
    uint64_t res_epoch = 0;    /* S6: the reservation that last named this row (a re-reservation re-arms) */
};

class KVNvmeTier {
public:
    /* The group's geometry, the store's file and the row count. `blocks` is the id space a selection
     * can name (RadKVStream::host_layer_stride / block_bytes), `block_bytes` one layer's block bytes
     * (the resolve's copy length) and `n_layers` the layers the group binds; one row holds all of
     * them (the store's extent). `rows` 0 takes the smallest ring that still holds one decode step's
     * union (blocks); the engine passes the resolve's own bound. */
    struct Cfg {
        std::string path;        /* the ring file; the directory must exist */
        int64_t cap_bytes = 0;   /* the ring's size */
        int64_t blocks = 0;      /* the id space */
        int64_t block_bytes = 0; /* one layer's block bytes */
        int64_t n_layers = 0;
        int64_t rows = 0;
        uint32_t generation = 1; /* this process's store generation: a restart never reuses an extent */
        bool allow_buffered = false;  /* tests on tmpfs; the served form must get O_DIRECT */
        bool nomirror = false;   /* RADIANCE_KV_NVME_NOMIRROR=1: the store is the read authority */
        /* The bound host mirror is the NOMIRROR carve-skip PLACEHOLDER, not a payload source
         * (07.12. B3): the engine's NOMIRROR path sets it; a host test with a real mirror
         * leaves it false. */
        bool mirror_placeholder = false;
        bool verify = false;     /* RADIANCE_KV_NVME_VERIFY=1: compare every store fill with the
                                  * mirror (the truth in this stage) and count/log a mismatch */
        bool write_at_completion = false;  /* RADIANCE_KV_NVME_WRITE_AT_COMPLETION=1: a complete block
                                            * is written to the store at its completion (see
                                            * complete_blocks) instead of only at its eviction */
        int  read_threads = -1;  /* the O_DIRECT read pool (core/mem/kvnvmepool.h): -1 reads the
                                  * start-time switch RADIANCE_KV_NVME_READ_POOL (0 / unset = off, the
                                  * sequential path byte for byte); 0 is off; n in [1, 64] is n
                                  * readers. A pure accelerator: it changes no geometry and no byte. */
        /* S3's row cache ("the doorbell" below). Armed only when BOTH this and NOMIRROR are set; the
         * engine arms it for every NOMIRROR group (core/kvstream/nvmetier.cpp), so a start's
         * RADIANCE_KV_NVME_NOMIRROR is the switch a kit sees. A row is then a cache entry, not a
         * requirement -- the plane keeps `row_reserve` free rows for the next step's build and
         * misses, and a resolve's miss rings the doorbell. `row_reserve` 0 reads
         * RADIANCE_KV_NVME_RESERVE (default 16384). A direct caller (a test) that leaves this false
         * gets S4's plane of requirements, byte for byte. */
        bool    row_cache = false;
        int64_t row_reserve = 0;
        /* The free rows every CACHE FILL must leave (kFillFloor on a served plane, 0 = derive from
         * the plane: a host fixture's plane keeps the old exact fills). The build's reservation and
         * the doorbell are exempt: the floor is exactly theirs. */
        int64_t fill_floor = 0;
    };

    KVNvmeTier() = default;
    ~KVNvmeTier();
    KVNvmeTier(const KVNvmeTier&)            = delete;
    KVNvmeTier& operator=(const KVNvmeTier&) = delete;

    /* Tests: -1 = the environment, 0 / 1 = a scope's verdict (the kvstream_*_test pattern). */
    static int& test_tier();       /* RADIANCE_KV_NVME */
    static int& test_nomirror();   /* RADIANCE_KV_NVME_NOMIRROR */
    /* The switch, read once per process: RADIANCE_KV_NVME=1 arms the tier. */
    static bool switch_on();
    /* RADIANCE_KV_NVME_NOMIRROR=1, read once per process: with the tier on, the store is the read
     * authority and a block with neither row nor extent is RAD_E_STATE (`absent`), never the mirror.
     * A start that sets it without RADIANCE_KV_NVME changes nothing (the tier is not opened). */
    static bool nomirror_on();
    /* RADIANCE_KV_NVME_WRITE_AT_COMPLETION=1, read once per process: with the tier on, a block is
     * written to the store the moment it completes (the step that writes its last token has
     * committed), not only when its row is evicted. Off by default: with it unset the store is fed
     * exactly as S2/S3/S4 fed it. */
    static bool write_at_completion_on();
    /* RADIANCE_KV_NVME_VERIFY=1, read once: a DIAGNOSTIC. Every store fill is compared with the
     * host mirror's current bytes for the block -- the truth in this stage, where the mirror is
     * still the device's write target -- and a mismatch is counted `verify_fail` and logged with
     * the block. It answers the only question a rule-A divergence through the store leaves open:
     * was the extent's payload wrong when it was written, or did the read pick up another
     * incarnation (which the read invariant already refuses)? Off by default; it costs one compare
     * a fill. */
    static bool verify_on();

    /* RADIANCE_KV_NVME_READ_POOL=<n>: with the tier on, ensure_ids() reads a step's extents on a pool
     * of n reader threads (core/mem/kvnvmepool.h) instead of one synchronous pread a block on the step
     * thread. 0 (or unset) is the sequential path, byte for byte; a value outside [1, 64] is clamped.
     * Consulted by open() (the readers are built there and live for the tier's lifetime), so it is a
     * start-time knob in practice; it is read fresh so a host test can open a pool-off tier and a
     * pool-on tier in one process and compare what they serve. The pool moves bytes only -- the same
     * store reads, the same rows in the same order, the same publication -- so the switch changes
     * speed, never a served byte (rule A identity, rule B batch invariance). */
    static int read_pool_threads();

    /* Open the store and the plane's geometry. The plane itself is bound by the caller
     * (bind_plane: pinned host memory in the engine, a plain buffer in a test). Off by default:
     * open() is only called by a caller that saw switch_on(). */
    int  open(const Cfg& c);
    void close();
    bool on() const { return open_; }
    /* Whether this tier was opened without a mirror authority (Cfg::nomirror). */
    bool nomirror() const { return nomirror_; }
    /* Whether this tier writes a block at its completion (Cfg::write_at_completion). */
    bool write_at_completion() const { return wac_; }
    /* Whether this tier's read path runs on the O_DIRECT read pool (RADIANCE_KV_NVME_READ_POOL). */
    bool read_pool_armed() const { return pool_ != nullptr; }

    /* The group's host mirror: the byte authority of S2 (a fetch with no extent copies from here) and
     * the source of a write-back. `layer_stride` is RadKVStream::host_layer_stride; layer l's block b
     * is at mirror + l*layer_stride + b*block_bytes. */
    void bind_mirror(const uint8_t* mirror, int64_t layer_stride);

    /* The row plane: rows * n_layers * block_bytes, `block_bytes`-aligned. The engine passes pinned
     * host memory; a test passes posix_memalign. Returns RAD_E_INVAL on a short or null buffer. */
    int  bind_plane(uint8_t* plane, int64_t bytes);

    /* Geometry, fixed at open(). */
    int64_t blocks() const { return blocks_; }
    int64_t rows() const { return rows_; }
    int64_t block_bytes() const { return block_bytes_; }
    int64_t n_layers() const { return n_layers_; }
    int64_t pitch() const { return store_.pitch(); }          /* one block, every layer, rounded */
    int64_t plane_bytes() const { return rows_ * n_layers_ * block_bytes_; }
    /* The row map, by block (its row, or -1). PINNED HOST MEMORY: the resolve kernel reads it on the
     * card as kv_resolve_rows' `host_row` operand, so it takes the plane's allocation path; a pageable
     * buffer faults the first launch (found by the 07.12 card gate: the device read it at a host
     * address with no mapping). */
    const int32_t* row_map() const { return row_map_; }

    /* The block-finality map, by block (1 = the block's bytes are final). PINNED HOST MEMORY, for the
     * same reason as row_map(): the resolve kernel reads it on the card, as kv_resolve_rows' optional
     * `final` operand (arch/common/rad_arch.h), so that a block the step never completed -- its bytes
     * belong to the ring and the pass's mask -- is a cache event, not the strict refusal.
     *
     * S3: the allocation continues past the map with the DOORBELL (bell_bytes(), "the doorbell"
     * below), at final_map() + align_up(blocks, 64) -- which is where the resolve kernel looks for it
     * under STRICT. The operand's declared extent stays `blocks` bytes: the kernel READS only that
     * extent's map and WRITES the bell past it, into this same allocation -- deliberate, and the
     * reason only this tier may issue the STRICT form (a host that passed a `blocks`-byte map of its
     * own would be written past; an operand-extent checker would flag it). */
    const uint8_t* final_map() const { return final_; }

    /* Layer l's row plane: [rows][block_bytes]. Null when the plane is unbound. This is the pointer
     * the resolve's copy step reads a row from (the kernel's `plane` operand). */
    const uint8_t* plane_layer(int64_t layer) const;
    uint8_t*       plane_layer(int64_t layer);

    /* The seam, in the caller's terms: where block `block`'s bytes for `layer` are, and which row that
     * is (-1 = no row: with the mirror the caller reads the mirror as today; with NOMIRROR there is
     * no address and this returns null -- the caller must refuse the step, never read past it). The
     * kernel's copy step is this rule. */
    const uint8_t* source(int32_t block, int64_t layer, int32_t* row) const;

    /* ---- read path ---- */

    /* Make block `block` resident in a row. RAD_OK: it has one (a hit, a store read, or -- with the
     * mirror -- a copy from the mirror). RAD_OK WITH NO ROW: the block is not FINAL yet (see
     * "incarnation" below) -- nothing is copied, nothing counted, and the caller reads the mirror,
     * as today. RAD_E_STATE: the block is marked bad (a payload the store's CRC refused), or -- with
     * NOMIRROR -- a block that is final but in no row and no extent (`absent`; the step must refuse
     * it too, and the block is not condemned). RAD_E_IO: the driver refused a read. RAD_E_NOMEM:
     * every row is pinned and none is free. `*fetched` (optional) is 1 when this call moved bytes. */
    int  ensure(int32_t block, int64_t* fetched = nullptr);
    /* ensure() over the ids a selection named (the ring's contents, slot_block): the fetch driver.
     * With the mirror an absent block is not an error (nothing has been written back for it and the
     * mirror still has its bytes); with NOMIRROR it is (RAD_E_STATE, `absent`): the step must refuse
     * it. `*missing` counts the ids that have no row when the call returns (under the row cache, a
     * full plane's ids are deferred there, not failed). `filled` (S3, optional) collects the ids this
     * call moved bytes for: the engine hands the same list to the group's OTHER ranks, whose planes
     * are caches of the same selection (a rank's own misses the list does not cover ring its bell). */
    int  ensure_ids(const int32_t* ids, int64_t n, int64_t* fetched = nullptr, int64_t* missing = nullptr,
                    std::vector<int32_t>* filled = nullptr);

    /* Whether the block's payload was refused (its extent failed the CRC or the read). */
    bool bad(int32_t block) const;

    /* ---- write path ---- */

    /* Queue `block` into the store from the host mirror (gathering its layers into one aligned pitch
     * buffer). Nothing happens when the store already holds it. Returns RAD_OK when the bytes are
     * queued or already there; RAD_E_STATE when no extent could be claimed or the mirror holds no
     * such block. The buffer stays alive until the writer reports it (drain()). */
    int  write_back(int32_t block);
    /* THE PER-COMMIT ENTRY (one call a step, whatever the switches). `blocks` are the blocks the
     * step just completed: they are marked FINAL (the precondition for a row -- see "incarnation"),
     * and, under Cfg::write_at_completion, each one's bytes -- the mirror's, the same bytes the
     * mirror received, gathered exactly as write-on-eviction gathers them -- are queued as an extent
     * now, published before the call returns (the store's index says resident after flush+drain), so
     * a caller's next line may name the block. The call also re-hands the rows parked at the
     * previous call (THE GUARD's one-step delay, which forget_block's rows also keep), and an id that
     * completes for the first time in this incarnation loses any store extent an earlier incarnation
     * left resident (the mirror holds the current bytes; a stale extent must not be read as them).
     * `blocks` may be null or
     * `n` 0: a step that completed nothing still does that. `*queued` is the blocks written,
     * `*failed` the ones a write could not publish (RAD_E_STATE: the caller must refuse the step).
     * Without the switch the store is fed exactly as S4 fed it (write-on-eviction and the caller's
     * explicit write_back); the final mark is what every mode needs. Thread: the owner's (the step
     * that completes the blocks), like write_back(); it waits on the store's writer once a batch. */
    int  complete_blocks(const int32_t* blocks, int64_t n, int64_t* queued = nullptr,
                         int64_t* failed = nullptr);
    /* THE BLOCK ID'S INCARNATION ENDED: the allocator freed `block` (its refcount reached 0), so
     * whatever row or extent the tier holds for that id is not its bytes any more. Clear its final
     * mark and its refused-payload mark, lower its row (parked one commit: the launches in flight may
     * still have read its presence word) and give its store extent back. A no-op for an id the tier
     * never saw or one it holds nothing for. The KV manager calls this through nvmetier_hooks (the
     * slot hook's pattern); application: the id space is one per streamed group, so a free in the
     * group the tier serves is the only one it can see, and clearing a same-id block of another
     * group's tier would only cost a refill.
     *
     * WHY IT MATTERS (the 07.12 gate A exactness defect). Rows are keyed by BLOCK ID, and the engine
     * fills them from the ring's ids -- which include blocks that left every sequence's history (the
     * ring keeps a block resident until CLOCK evicts it), and a freed id is handed out again. Without
     * this call a row (or an extent) from the id's previous block survived into the next block and a
     * selection of the reused id read another block's bytes: the rule-A divergence the gate saw on
     * the long cells, from_mirror non-zero and from_store zero. */
    int  forget_block(int32_t block);
    /* Whether the block's bytes are final (it completed its last token in its current incarnation):
     * the precondition for a row, and so for a copied byte. */
    bool is_final(int32_t block) const;
    /* S6 -- THE DEVICE WRITES THE ROW. Under NOMIRROR the device store (`kv_store_streamed_rows`)
     * writes each block's KV into `plane + row * block_bytes` instead of the host mirror, in the
     * same pass and before the resolve reads it. The engine must give every block a step writes a
     * row BEFORE the step is released: this call takes a free row, publishes `row_map[block]` (the
     * presence word the resolve reads), and leaves the CONTENT to the device -- that is the whole
     * ordering: a host copy at the commit is one step behind the ahead-issued resolve, a device
     * write in the pass is not. A block already rowed costs nothing (a tail keeps its row across
     * steps). RAD_E_NOMEM when the plane has no free row: the step must fail by name (the caller
     * raises RADIANCE_KV_NVME_ROWS) -- never a token whose bytes have nowhere to go. `*reserved` is
     * the rows this call handed out. The row stays pinned until the block completes, when it becomes
     * an ordinary Selected row (immutable bytes, evictable by the policy, written to its extent
     * first by write-on-eviction). */
    int  reserve_rows(const int32_t* blocks, int64_t n, int64_t* reserved = nullptr);
    /* The block's row, or -1. */
    int32_t row_of(int32_t block) const;
    /* The per-commit BOOKKEEPING for a rank that does not own the store: mark the step's completed
     * blocks final and unpin their rows (they hold final, immutable bytes), without touching the
     * store. Under S6 only the rank the engine's fetch/completion names writes extents (one store a
     * group), but EVERY rank's tier serves the resolve from its own device-written rows, so every
     * rank must retire its tail rows or its plane fills with pinned ones. */
    int  note_complete(const int32_t* blocks, int64_t n);
    /* THE TAIL (the partial block of every sequence in the step: 1..block_tokens-1 committed
     * tokens). Its bytes change every step and every decode selection names it, so under
     * Cfg::write_at_completion the store must hold them too -- otherwise a NOMIRROR fetch of the
     * tail finds neither row nor extent (the 07.12 gate C stop). Called with the step's tails at
     * the per-commit call, AFTER complete_blocks: each id's current mirror bytes are force-written
     * (they changed), published, and the block is NOT marked final and gets NO row -- a row would
     * be a snapshot of a block still being written, and the resolve's copy for a tail (once per
     * incarnation, at its first placement) must read bytes that are current at ITS time, which this
     * stage takes from the mirror (the store's row form is the design's replacement; see
     * docs/OPS.md). No-op unless the tier is open and writing at completion. RAD_E_STATE when a
     * write could not be published. */
    int  write_partials(const int32_t* blocks, int64_t n, int64_t* written = nullptr);
    /* Give the row back. A block not yet in the store is written back first (write-on-eviction);
     * its row is then free. Nothing happens for a block with no row; RAD_E_STATE for a pinned one
     * (unpin first) -- this call is the ONLY way a row is ever reused, so the caller is stating that
     * nothing reads the block any more (the engine issues a step ahead; see choose_row). */
    int  evict(int32_t block);
    /* Mark a row the caller will not have taken back (the pinned tail and sink of a sequence). */
    int  pin(int32_t block);
    int  unpin(int32_t block);

    /* Apply the writer's completions and release their buffers (ensure(), evict(), flush() call it;
     * a caller with its own thread may call it directly). */
    int64_t drain();
    void    flush();

    /* The store, for a caller that wants its numbers (the S1 gate) or, in a test, a direct
     * read of what the completion wrote. */
    KVNvmeStore&       store()       { return store_; }
    const KVNvmeStore& store() const { return store_; }

    /* Counters. */
    std::atomic<int64_t> row_hits{0};          /* ensure() found a row */
    std::atomic<int64_t> from_store{0};        /* a row filled from an extent (CRC checked) */
    std::atomic<int64_t> from_mirror{0};       /* a row filled from the host mirror */
    std::atomic<int64_t> evictions{0};         /* rows given back by evict() (the policy's own victims are on the hot line) */
    std::atomic<int64_t> write_backs{0};       /* extents queued from a row */
    std::atomic<int64_t> bad_blocks{0};        /* payloads the store refused: a step must fail */
    std::atomic<int64_t> io_fail{0};           /* the driver refused a read */
    std::atomic<int64_t> fills_failed{0};      /* ensure() calls that returned an error */
    std::atomic<int64_t> rows_full{0};         /* ensure() found no free row (the caller must evict) */
    std::atomic<int64_t> absent{0};            /* NOMIRROR: a final block with neither row nor extent (RAD_E_STATE, not bad) */
    std::atomic<int64_t> not_final{0};         /* ensure() found a block whose bytes are not final yet: no row, the mirror is read */
    std::atomic<int64_t> completed{0};         /* blocks a step completed that this tier published to the store */
    std::atomic<int64_t> complete_fail{0};     /* ...whose write the store refused (RAD_E_STATE: the step must fail) */
    std::atomic<int64_t> forgotten{0};         /* block ids whose incarnation ended (a row or extent was taken back) */
    std::atomic<int64_t> partials{0};          /* tail blocks written to the store (their bytes change every step) */
    std::atomic<int64_t> rows_reserved{0};     /* rows handed to blocks the device store writes (S6) */
    std::atomic<int64_t> stale_extent{0};      /* store reads refused: the extent's incarnation is not the id's current one */
    std::atomic<int64_t> verify_fail{0};       /* VERIFY: a store fill differed from the mirror's current bytes */

    /* ================================================== the hot-cache policy (design §4 S3)
     *
     * THE RULE, in the caller's terms. The caller states one STEP's hot set at a QUIESCE point -- a
     * point where every launch that could have named ANY row of an earlier step has completed (the
     * engine's commit reads the copies enqueued behind the step's last resolve). One call a step:
     *
     *   hot_step():  sink + local + the selection that just ran   -> pinned  (never chosen as a victim)
     *                the prediction for the next step               -> prefetched into FREE rows, unpinned
     *                every other resident row                       -> Selected, LRU
     *   a hot id with no row     -> filled now (store's CRC-checked read, or the mirror)
     *   a hot id with no room    -> counted `hot_missing`, served by S2's path (store or mirror); it is
     *                               NOT an error, and ensure() keeps answering RAD_E_NOMEM as in S2
     *   the plane full           -> a victim is TAKEN from the LRU (unpinned rows only) and reused at
     *                               the NEXT hot_step, never in this one (THE GUARD, below)
     *
     * THE GUARD -- how this file knows a row may be rewritten. S2's contract is that a row comes back
     * into circulation only through the caller's statement that nothing reads its block any more. S3's
     * statement is the quiesce point, and one more condition this file keeps for itself:
     *
     *   a row lowered from the map at hot_step(e) (rowmap[b] = -1, published with a release fence) is
     *   re-handed no earlier than hot_step(e+1).
     *
     * Why that is enough. A launch can only be torn by a row if it read rowmap[b] = r BEFORE the row
     * was lowered and reads row r's bytes AFTER another block was scattered into r. The only launches
     * that can have read the pre-lowering value are those issued before hot_step(e); the caller's
     * quiesce at hot_step(e+1) proves they have completed (in the engine, the next commit's probe
     * copy is enqueued behind the step's last resolve and the commit waits for it before hot_step
     * runs). A launch issued after hot_step(e) reads the map at or after the lowering -- pinned host
     * memory is coherent over the link, the assumption the mirror itself is read under (design §2
     * "I/O path") -- so it serves the block from the mirror: the same bytes. A row FILLED at hot_step
     * has its bytes written before its presence word with the release fence S2 publishes them with, so
     * a launch sees either -1 (the mirror) or a complete row. Rows of the CURRENT hot set are pinned,
     * so they are never lowered. Nothing here waits on the card: the guard is an ordering statement,
     * not a synchronization, and the one-step lag is the whole price of it.
     *
     * What it costs: a block whose row was taken is read from the mirror for exactly one step. What it
     * cannot do: rewrite a row a launch in flight may name -- the only rows S3 ever takes are unpinned
     * rows of an earlier hot set, one step after their block left the map. A prefetched-but-unused row
     * is not a correctness problem (its bytes are the mirror's or the store's); a used-but-not-
     * prefetched block is fetched on demand, S2's path.
     */
    struct HotCfg {
        bool    on = false;          /* RADIANCE_KV_NVME_HOT=1: the policy runs */
        bool    prefetch = false;    /* RADIANCE_KV_NVME_PREFETCH=1: fill free rows with the prediction */
        int64_t sink = 1;            /* RADIANCE_KV_NVME_SINK: each sequence's sink pinned (0 = none; one such id a sequence) */
        int64_t local = 8;           /* RADIANCE_KV_NVME_LOCAL: the MOST RECENT local ids kept pinned */
        int64_t prefetch_max = 512;  /* RADIANCE_KV_NVME_PREFETCH_MAX: rows a step prefetch may fill */
        static HotCfg from_env();    /* the five switches above; all off by default */
    };
    /* One step's hot set, in block ids. Every list may be null or overlap another: ids outside the
     * id space are ignored, a repeat is one id. `local` is oldest to newest (the last `cfg.local` are
     * kept); `sel` is a selection that has already run; `next` is the caller's prediction for the
     * step after this one (the previous selection, whose churn is slow) and is only prefetched.
     * `sink_per_seq` / `local_per_seq` are S4's feed: the caller has already taken every sequence's
     * sink and the last `cfg.local` COMPLETE blocks of every sequence (one block table after
     * another), so every id in `sink` / `local` is pinned as given -- the counts' clamps below would
     * keep only the first / last sequence's. */
    struct HotSet {
        const int32_t* sink = nullptr;  int64_t n_sink = 0;
        const int32_t* local = nullptr; int64_t n_local = 0;
        const int32_t* sel = nullptr;   int64_t n_sel = 0;
        const int32_t* next = nullptr;  int64_t n_next = 0;
        bool sink_per_seq = false;      /* sink is already every sequence's and fully pinned */
        bool local_per_seq = false;     /* local is already per-sequence and fully pinned */
    };
    int  hot_cfg(const HotCfg& c);    /* arm the policy; KVHotCfg::from_env() is the switch family */
    bool hot_on() const { return hot_on_; }
    /* One step, at a quiesce point (the block above). RAD_OK, or RAD_E_STATE when a HOT id's payload
     * the store refuses (the caller must refuse the step, as with ensure()); a refused PREFETCH id is
     * skipped and never fails the call. `*fetched` is the rows this call filled, `*missing` the hot
     * ids that have no row when it returns. */
    int  hot_step(const HotSet& s, int64_t* fetched = nullptr, int64_t* missing = nullptr);
    /* The policy's view, for the tests and the report: the rows a launch can read because they are
     * pinned, and a block's row class (KVRowKind::Free when it has no row). */
    int64_t pinned_rows() const;
    uint8_t kind_of(int32_t block) const;

    std::atomic<int64_t> hot_pins{0};          /* rows the policy pinned */
    std::atomic<int64_t> hot_unpins{0};        /* ...and released to the LRU */
    std::atomic<int64_t> hot_evictions{0};     /* rows the LRU gave up (reused at the NEXT step) */
    std::atomic<int64_t> hot_missing{0};       /* hot ids that had no row (served by the mirror) */
    std::atomic<int64_t> prefetch_issued{0};   /* rows the prefetch filled */
    std::atomic<int64_t> prefetch_hit{0};      /* prefetched rows a read adopted (promoted) */
    std::atomic<int64_t> prefetch_drop{0};     /* prefetched rows the LRU took without a read */

    /* ================================================== S3: the row cache (NOMIRROR only)
     *
     * THE DOORBELL. Under NOMIRROR the resolve kernel can be asked for a block's bytes when the plane
     * has no row for it and the store does: the kernel appends (block, request) to a pinned host area
     * -- the DOORBELL, past the finality map in the same allocation, so no new operand is passed --
     * and polls the entry's answer. This side services it from a thread of its own (core/kvstream/
     * nvmetier.cpp starts it): the block's extent is read (CRC-32C and the incarnation checked, the
     * same read path ensure() uses), a FREE row is filled, the row map published, and the row number
     * answered. The kernel then copies from the row exactly as it copies from a row the device wrote:
     * the extent was written from that row at the block's completion (S5), so rule A's bytes are the
     * same ones the mirror would have held.
     *
     * WHY A FREE ROW AND NOT A VICTIM: the service runs while the step's launches are in flight, so a
     * row it takes back could still be named by a launch that read its presence word a moment earlier
     * (THE GUARD's hazard). The plane therefore keeps a reserve of free rows at every commit
     * (maintain_reserve(), below): the ones the previous commits lowered, one step old by THE GUARD.
     * A miss with no free row is answered FAILED and the kernel's strict latch fails the step by name
     * -- never a rewritten row.
     *
     * The layout, shared with libr4d's kv_resolve_kernel (r4d_kv_resolve.hip, "the doorbell"):
     *
     *   final_[blocks]                        the finality map (the resolve's `fin` operand)
     *   align_up(blocks, 64)                  the header: u32 n (nonzero once rung), i32 refused
     *                                         (word 1: the block the last strict refusal named)
     *   +64                                   entries[k], 16 B: { i32 block; u32 req; u32 ack; i32 row }
     *
     * The kernel writes block, then req = ack + 1 (a release), then raises n; the service finds every
     * entry with req != ack, answers row (>= 0) or a negative refusal, then ack = req. Streams order
     * the launches, so one entry has one writer at a time; a stale entry has req == ack and is
     * skipped. The kernel's raise of n is a lossy read-modify-write across warps, so this side scans
     * up to the largest n seen AND sweeps the whole capacity every 16th pass: a lost raise delays an
     * entry's service by a few ms, never loses it. */
    static constexpr int64_t kBellAlign  = 64;    /* the doorbell's offset alignment past the finality map */
    static constexpr int64_t kBellHeader = 64;    /* u32 n, then i32 refused, then spare */
    static constexpr int64_t kBellRefusedOff = 4; /* the header's word 1: the last refused block */
    static constexpr int64_t kBellCap    = 4096;  /* entries; a launch that needs more latches by name */
    static constexpr int64_t kBellEntry  = 16;
    /* The doorbell's bytes for an id space (`blocks`), as open() allocates them. 0 off. */
    static int64_t bell_bytes(int64_t blocks);
    /* Service every pending entry on the doorbell: read each block's extent into a FREE row, publish
     * the row map, answer. Returns the entries served. Thread: the service thread; takes mu_. An
     * entry whose extent is claimed but whose completion has not been applied yet (a write still in
     * flight) is left PENDING -- the next pass retries it -- so a just-completed block is never
     * answered FAILED; the kernel's spin bounds the wait. */
    int64_t bell_service();
    /* The block the last strict refusal named (the bell header's word 1), or -1. Read by the engine
     * when ctl[13] latches; the name is NOT ctl[14] (kvs_flat's claim counter). */
    int32_t last_refused_block() const;
    /* Whether this tier has a doorbell (NOMIRROR + the row cache). */
    bool bell_armed() const { return bell_n_ != nullptr; }
    /* The free rows the reserve must leave for the next step's build and misses (0 = the cache off). */
    int64_t row_reserve() const { return row_reserve_; }
    /* The rows a CACHE FILL must leave free: the next build's write rows plus the doorbell's margin.
     * 8,192 is the slack the 1M cold has by construction (262,144 staged blocks + 8,192 = 270,336
     * rows), and every write set the engine has measured is <= 2,048 (a 8,192-token chunk). A fill
     * stops at this line and the piece/commit machinery hands its rows back, so the build always
     * finds its rows. */
    static constexpr int64_t kFillFloor = 8192;
    int64_t free_above_floor() const {   /* rows a cache fill may still take (0 = none) */
        std::lock_guard<std::mutex> lk(mu_);
        return (int64_t)free_rows_.size() - row_fill_floor_;
    }
    /* Lower the least recently used unpinned rows (never the caller's pins) one step ahead -- THE
     * GUARD's delay -- so `row_reserve` rows are free for the next build and the doorbell. Called by
     * the per-commit seams (complete_blocks, and the end of the fetch driver under NOMIRROR). */
    int64_t maintain_reserve();
    int64_t free_rows() const;
    /* How many rows a launch may still take from the reserve without lowering anything: the caller's
     * view for a report. */
    int64_t cache_target() const { return row_cache_ ? row_reserve_ : 0; }

    /* ================================================== S3-P: the staged pass's row return (09.12.)
     *
     * WHY. A staged pass copies ONE layer of every staged block out of the rows into the device stage,
     * layer after layer, and the HOST builds each layer's DMA list (core/kvstream/stage.cpp). Its only
     * readers of a row are those lists: a pass on the stage view issues no resolve (arch/common/
     * rad_block_attn_gated_fp8.h, "a pass on the stage view leaves sel as block ids and never
     * resolves"), the store names only the step's own written blocks (whose rows the engine reserved
     * and PINNED -- reserve_rows), and a list is built and waited for on the host. So the moment the
     * fill of layer L+1 runs is a point where no launch can still name a row layer L's copy read --
     * the window this family exists for.
     *
     *   stage_open()    the fill begins. Every row the policy PARKED (lower_row) is RE-ADOPTED: its
     *                   block's presence word is published again, the bytes unmoved. Re-publishing the
     *                   same block into the same row is NOT the reuse THE GUARD forbids -- nothing was
     *                   scattered into a parked row, so a launch that read the old word and one that
     *                   reads the new one see one block's bytes (a row lowered because its id was
     *                   FREED, forget_row, is not re-adopted: it is not in the parked list). This is
     *                   what keeps a pass whose staged set fits the plane from losing it to the next
     *                   step's reserve (the 1M cold's NOMIRROR stop: 262,144 staged blocks + 16,384
     *                   reserve > 270,336 rows). While the window is open maintain_reserve() lowers
     *                   NOTHING: the free rows are the fill's own capacity, and the reserve is
     *                   restored at the commit, which closes the window.
     *   stage_return()  the fill states that the blocks whose copies have just LANDED may have their
     *                   rows taken back NOW (released inside the pass, not parked to the commit). The
     *                   caller's statement is that no launch of the pass can read them again; the
     *                   bytes are not lost -- store_block() writes the extent first and the read
     *                   invariant (CRC-32C + incarnation) makes a later re-fetch exact -- so the
     *                   taking is a CACHE event, never a data-path change (rule A, rule B).
     *   stage_return_any(n)  the same statement for the n least recently used unpinned rows (the fill
     *                   has not built the layer's list yet: an empty list names nothing).
     *   stage_close()   the window ends (a pass that does not stage, or the commit).
     * With the window shut every line of this file is S2's/S3's: a lowered row is parked one commit
     * and freed at it, and maintain_reserve() runs as before. */
    int64_t stage_open();
    void    stage_close();
    int64_t stage_return(const int32_t* blocks, int64_t n);
    int64_t stage_return_any(int64_t n);
    bool    stage_pass() const { return stage_pass_.load(); }
    std::atomic<int64_t> stage_readopts{0};   /* parked rows a staged fill re-adopted */
    std::atomic<int64_t> stage_returns{0};    /* rows the fill took back inside the pass (re-fetchable) */
    std::atomic<int64_t> stage_kept{0};       /* takings refused: the store held no copy (the row stays) */

    /* The service thread's lifetime guard (core/kvstream/nvmetier.cpp's bell registry): nonzero
     * while a pass may be inside bell_service(). close() deregisters and waits for it. */
    std::atomic<int> bell_refs{0};

    std::atomic<int64_t> bell_fetches{0};      /* blocks the doorbell fetched into rows */
    std::atomic<int64_t> bell_refused{0};      /* entries answered FAILED (no row: absent, bad, no room) */
    std::atomic<int64_t> bell_scans{0};        /* service passes that found a pending entry */
    std::atomic<int64_t> bell_retries{0};      /* entries left pending (an extent still being written) */
    std::atomic<int64_t> cache_evictions{0};   /* rows maintain_reserve() lowered to keep the reserve */
    std::atomic<int64_t> lower_kept{0};        /* lowerings refused: under NOMIRROR the store had no copy */
    std::atomic<int64_t> cache_hits{0};        /* ensure() hits on a row the cache kept */

    std::string report() const;

private:
    /* A write-back buffer: the source the store reads until done() reports it. */
    struct Wb {
        std::unique_ptr<uint8_t[]> buf;
        int32_t block = -1;
    };
    /* THE FILL FLOOR (08.12., the AgentX c32 stop). A free row, or -1: this file never reuses one.
     * `above_floor` is for a CACHE FILL (the fetch driver, the policy's prefetch/hot set, the staged
     * pass's fetch): it refuses when only the floor's rows are left. A fill that ate the floor left
     * the NEXT build's write rows (S6: every block a step's tokens land in needs a row before the
     * step is released) none -- and the build runs before the next commit can release a parked row
     * (THE GUARD), so the pool must never be drained to zero. The reserves' own consumers (the
     * build's reservation, the resolve's doorbell) pass false: the floor is exactly theirs. */
    int32_t choose_row(int32_t block, bool above_floor = false);
    void    scatter_row(int32_t row, const uint8_t* payload);   /* one extent -> the row's layers */
    /* The block's layers -> one extent: from the ROW when the tier holds one (the device wrote it,
     * S6), else from the host mirror. False when neither exists. Caller holds mu_ (or the tier is
     * quiescent). */
    bool    gather_block(int32_t block, uint8_t* payload) const;
    /* B3 (07.12. review): under NOMIRROR the ENGINE binds the carve-skip PLACEHOLDER (one block),
     * so the mirror is no payload source there: reading it copies bytes past the placeholder into a
     * row and publishes them as the block's. Cfg::mirror_placeholder says so (the module sets it
     * from the switch); a direct caller that binds a real mirror keeps the arms. */
    bool    has_payload_source(int32_t block) const {
        return row_of(block) >= 0 || (!mirror_ph_ && mirror_ != nullptr);
    }
    void    release_row(int32_t row);
    /* Make sure `block`'s bytes are in the store (write-on-eviction): RAD_OK when they are or a write
     * was queued. Shared by evict() and the policy's lowering. `force` writes even when the store
     * already holds an extent for the tag -- what completion needs, since a reused block id's
     * resident extent can be a previous incarnation's bytes (complete_blocks). */
    int     store_block(int32_t block, bool force = false);
    /* Fill `row` with `block`: the store's CRC-checked extent first; with the mirror otherwise; with
     * NOMIRROR a block with no extent is `absent` (RAD_E_STATE) and no row is made. RAD_OK,
     * RAD_E_IO (driver refused), RAD_E_STATE (payload refused / absent). Publishes the presence
     * word with the release fence S2 uses. `probe` (the prefetch) reports a refused payload without
     * marking the block bad and without counting `absent`: only the step that actually reads a
     * block may condemn it or record that it is missing. Caller holds mu_ and has already taken the
     * row. The caller has also checked final(): a non-final block is never copied into a row. */
    int     fill_row(int32_t row, int32_t block, int64_t* fetched, bool probe = false);
    /* The policy's victim: the least recently used row that is not pinned, or -1. */
    int32_t victim_row() const;
    /* Lower a row from the map (the reuse-delay half of THE GUARD): store the block, drop its
     * presence word, and park the row until the next complete_blocks/hot_step. Caller holds mu_. */
    /* Lower a row: its block's bytes to the store (write-on-eviction), then the presence word, then
     * the row is parked. False when the row was KEPT: under NOMIRROR the store refused the write, so
     * the row is the block's only copy and freeing it would lose the block (the mirror's mode keeps
     * today's behavior -- the mirror still holds the bytes). */
    bool    lower_row(int32_t row);
    /* Drop a row from the map WITHOUT writing its block anywhere: the bytes are not the block's
     * (another incarnation's or not final), so write-on-eviction would publish the wrong payload.
     * Publishes the lowered presence word and parks the row like lower_row. Caller holds mu_. */
    void    forget_row(int32_t row);
    /* Re-hand the rows parked since the previous call (THE GUARD's delay). Caller holds mu_. */
    void    release_parked();
    /* S3's row cache: lower unpinned rows until `row_reserve_` rows are free or parked. Caller holds mu_. */
    int64_t maintain_reserve_locked();
    /* One doorbell entry's fetch: the block's extent into a FREE row (never a victim: a launch in
     * flight may name one). RAD_OK with the row published; RAD_E_* otherwise, no row made. `*retry`
     * is set when the block's extent is still being written: the entry must stay PENDING (the next
     * pass retries), not be answered FAILED. Caller holds mu_. */
    int     bell_fetch(int32_t block, int32_t* row, bool* retry);
    /* The doorbell's state, null unless NOMIRROR + the row cache. */
    uint8_t*  bell_hdr_ = nullptr;    /* align_up(blocks, 64) past final_ */
    uint32_t* bell_n_ = nullptr;      /* the header's word 0 */
    int64_t   bell_scan_ = 0;         /* the largest entry count a launch has published (monotone) */
    int       bell_pass_ = 0;         /* passes since the last whole-capacity sweep (every 16th) */
    bool      row_cache_ = false;     /* Cfg::row_cache under NOMIRROR */
    int64_t   row_reserve_ = 0;       /* Cfg::row_reserve (or the default) when the cache is armed */
    /* kFillFloor on a served plane; 0 on a plane smaller than four floors (a host fixture's, whose
     * exact fills the S3 tests pin -- the floor is a cache policy, not a data-path rule). */
    int64_t   row_fill_floor_ = 0;
    /* maintain_reserve()'s scratch: (stamp, row), reused so a commit does not allocate. */
    std::vector<std::pair<uint64_t, int32_t>> reserve_cand_;
    /* ensure_ids() on the read pool: reserve the batch's rows in id order, read every extent on the
     * pool, then publish in id order. Leaves the tier in exactly the state the sequential loop would
     * (same rows, same clock, same counters); a failure is reported at the same position in the id
     * order. Used only when pool_ is armed and the batch has more than one id. */
    int     ensure_ids_pooled(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                              std::vector<int32_t>* filled);

    KVNvmeStore store_;
    bool open_ = false;
    bool nomirror_ = false;   /* the store is the read authority (RADIANCE_KV_NVME_NOMIRROR) */
    bool wac_ = false;        /* a block is written to the store at its completion (Cfg::write_at_completion) */
    bool verify_ = false;     /* every store fill is compared with the mirror (Cfg::verify) */
    int64_t blocks_ = 0, rows_ = 0, block_bytes_ = 0, n_layers_ = 0, layer_stride_ = 0;
    const uint8_t* mirror_ = nullptr;
    uint8_t* plane_ = nullptr;
    int64_t  plane_bytes_ = 0;

    /* The policy's state: inert unless hot_on_. */
    HotCfg   hot_;
    bool     hot_on_ = false;
    uint64_t hot_epoch_ = 0;
    std::vector<uint32_t> hot_mark_;   /* by block: the epoch that last named it (a step dedupes) */
    std::vector<int32_t>  hot_ids_;    /* the step's hot set, in pin order (sink, local, selection) */
    std::vector<int32_t>  retiring_;   /* rows lowered since the last per-commit call: free at this one */
    /* S3-P: the rows lower_row() lowered, as (block, row) -- the policy's parked rows are the ones a
     * staged pass's fill may re-adopt (stage_open). forget_row's rows are NOT here: their block's
     * incarnation ended, so their bytes are never published again. */
    std::vector<std::pair<int32_t, int32_t>> parked_;
    std::atomic<bool>     stage_pass_{false};     /* a staged pass's fill is running (S3-P) */
    /* S6: frees that landed on a RESERVED row (an ahead-issued step's plan, whose store has not run
     * yet). Applied one commit later, after the recorded step has read the row (this file's
     * forget_block); a re-reservation in between (res_epoch) cancels the free. */
    std::vector<std::pair<int32_t, uint64_t>> defer_apply_, defer_next_;
    uint64_t              reserve_epoch_ = 0;

    mutable std::mutex mu_;
    std::vector<KVNvmeRow> row_;      /* by row */
    int32_t*               row_map_ = nullptr;   /* by block: its row, or -1; pinned (see row_map()) */
    bool                   row_map_dev_ = false; /* row_map_ came from the device allocator (else rad_malloc's) */
    std::vector<uint8_t>   bad_;      /* by block: its payload was refused */
    /* By block: its bytes are final (completed; cleared when the id is freed). PINNED host memory and
     * an operand of the resolve (final_map()): the kernel reads a non-final block as a cache event. */
    uint8_t*               final_ = nullptr;
    int64_t                final_n_ = 0;
    bool                   final_dev_ = false;   /* final_ came from the device allocator (else rad_malloc's) */
    std::vector<uint64_t>  ext_inc_;  /* by block: the store incarnation of the extent this tier published for it (0 = none) */
    std::vector<int32_t>   free_rows_;
    std::deque<Wb>         wb_;
    uint64_t               clock_ = 0;
    int64_t                pending_ = 0;
    uint8_t*               stage_ = nullptr;   /* pitch bytes, 4 KiB-aligned: one extent */

    /* BLKDBG (RADIANCE_KV_NVME_BLKDBG): a ring of row-map transitions with the actor that made
     * each one, for naming the block a strict refusal stops on (design 1206, gate C). Off by
     * default: one branch a transition when unset. */
    struct Ev { uint64_t seq; int32_t block; int32_t row; int64_t a; int64_t b; const char* act; };
    std::vector<Ev> ev_;
    uint64_t        ev_seq_ = 0;
    bool            blkdbg_ = false;
    bool            mirror_ph_ = false;   /* Cfg::mirror_placeholder: the host pointer is the NOMIRROR carve skip */
    void note_ev(const char* act, int32_t block, int32_t row, int64_t a = 0, int64_t b = 0);
public:
    void dump_block(int32_t block) const;
private:

    /* The O_DIRECT read pool (RADIANCE_KV_NVME_READ_POOL). Null when off: every read path line is the
     * sequential one. Built in open() with the store's pitch; destroyed in close() before the store. */
    std::unique_ptr<KVDirectReadPool> pool_;
    std::atomic<int64_t> pool_batches{0};   /* ensure_ids batches that ran on the pool */
    std::atomic<int64_t> pool_fetched{0};   /* rows the pool's store reads filled */
};

/* The doorbell service registry's hook (core/kvstream/nvmetier.cpp installs it when a doorbell
 * tier opens): close() calls it BEFORE anything is torn down, so the service thread's pass on this
 * tier cannot be in flight; it deregisters the tier and waits for the pass. A plain function pointer
 * (the slot hook's pattern, kvstream/slotc.h), so core/mem never links core/kvstream: a test binary
 * that opens a tier without the module keeps it null and has no service thread to wait for. */
struct KVNvmeBellHooks {
    void (*detach)(KVNvmeTier*) = nullptr;
};
inline KVNvmeBellHooks& kvnvme_bell_hooks() {
    static KVNvmeBellHooks h;
    return h;
}

}  /* namespace rad */
