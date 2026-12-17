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
        /* reserve_rows' wait when no row is free: the served form keeps 4000; a test sets it small
         * so the bounded wait behind the piece's exclusion list can be exercised on the host. A take
         * whose every candidate is a piece's row extends the bound to the cap. */
        int64_t build_wait_ms = 4000;
    };

    KVNvmeTier() = default;
    ~KVNvmeTier();
    KVNvmeTier(const KVNvmeTier&)            = delete;
    KVNvmeTier& operator=(const KVNvmeTier&) = delete;

    /* Tests: -1 = the environment, 0 / 1 = a scope's verdict (the kvstream_*_test pattern). */
    static int& test_tier();       /* RADIANCE_KV_NVME */
    static int& test_nomirror();   /* RADIANCE_KV_NVME_NOMIRROR */

    /* A unit test's window into a completion write between its GATHER and its PUBLICATION (the
     * settle check's case, kvnvmes3_test: an id whose incarnation ends while its completion is still
     * writing must be refused, not served). Called with NO lock held, once a tranche, after the
     * gather and the claim and before store_.flush(). Null by default: no behaviour change, no
     * branch on a running start. The last installed hook is process-wide (one test at a time). */
    static void set_test_write_seam(void (*fn)(void* arg, const int32_t* blocks, int64_t n), void* arg);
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
    /* The pool's counters, for the tests and the report: the batches the fetch driver and the hot
     * policy's step handed it, the store reads it ran, the rows those reads published. */
    int64_t read_pool_batches() const { return pool_batches.load(); }
    int64_t read_pool_reads() const { return pool_ ? pool_->reads.load() : 0; }
    int64_t read_pool_fetched() const { return pool_fetched.load(); }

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
    /* S4-LRUO1 (15.12.): the ENGINES SELECTION TABLE's walk. The table (slots x layers, ~117k ints)
     * is handed in every step although a decode step changes ~2 blocks; this call diffs it against
     * the previous one and walks ONLY the changed ids, then stamps the PREVIOUS call's rows (still
     * mapped to their own blocks) in one batch so the context stays as hot as the old full walk made
     * it. Owner: the engine's fetch driver (the hot policy's and the peers' small lists keep
     * ensure_ids). */
    int  ensure_ids_table(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                          std::vector<int32_t>* filled);

    /* S4-FETCH (15.12.): THE DISTINCT BLOCKS OF A SELECTION, in first-occurrence order. The selection
     * is `slots` x layers of the ring's slot->block map and every layer names the same blocks at its
     * OWN slots (the 15.12. trace cell: the 11 maps are not identical arrays -- the layers place
     * independently -- so a layer-major list walk names each block about `layers` times). A row is
     * per block, and a repeat is a HIT that assigns no row, so naming each block once leaves the
     * rows, their order (choose_row takes misses in first-occurrence order) and every served byte
     * the same. `out` receives up to n ids, deduped; answers out->size() (n when every id is
     * distinct, 0 when the tier is not open). The walk is a per-call bit set over the id space (one
     * memset of blocks_/8 bytes, then a test-and-set an id), no lock of its own: the caller holds
     * the wrapper's lock, the one that already serialises every fetch (core/kvstream/nvmetier.cpp). */
    int64_t distinct_ids(const int32_t* ids, int64_t n, std::vector<int32_t>* out);

    /* Whether the block's payload was refused (its extent failed the CRC or the read). */
    bool bad(int32_t block) const;

    /* ---- the prefix hit's store-backing verdict (S4-PFX, 14.12.2026) ---- */

    /* THE PREFIX CACHE'S ADOPTED BLOCKS, AS THE RESOLVE WILL READ THEM. A prefix hit hands the
     * KV manager a run of block ids whose bytes it will NOT compute again, and every one of them is
     * read through this file (a row, or the store by the doorbell). Under the mirror that is always
     * possible -- the mirror holds every block -- but under NOMIRROR a block is readable only while
     * it is FINAL *and* this tier published its extent: the store's index must still name it for the
     * id's current incarnation (`ext_inc_`, the same word fill_row validates a read against). This
     * call is the admission-side statement of that, made BEFORE anything is adopted: it walks
     * `blocks` from the front and answers the length of the LEADING run the store backs (n when every
     * one is backed, 0 when the first is not). Nothing is allocated, no row is taken, no clock moves
     * and no byte is read -- a hit whose blocks are backed is served by the ordinary S3 paths (rows,
     * the doorbell's CRC- and incarnation-checked fetch), exactly as a selection is; the call only
     * states that those paths CAN serve it, so the strict resolve can never be the first to find out.
     * A block that is final but whose extent is gone (released with a reused id, or taken back by
     * the ring) stops the run: the bytes are not recoverable under NOMIRROR, so the hit must be cut
     * there and the tokens recomputed. `prefix_checked` / `prefix_unbacked` count the walk.
     *
     * Cost: one final-map and one incarnation read an id, no I/O, no scan of the plane. */
    int64_t prefix_backed_run(const int32_t* blocks, int64_t n);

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
    /* S4-DEFER2's predicate: the id's incarnation end is recorded and not yet applied
     * (defer_pending_). Its extent and final mark are kept ONLY so a step already recorded can still
     * be served from the store, so NO adoption path may turn it into a row; the doorbell (bell_fetch)
     * is the one intended reader. Takes no lock: every caller holds mu_ (the prefix walk, ensure,
     * ensure_ids_pooled, hot_step, hot_fill_pooled, stage_open) or is a quiesced host test. */
    bool free_pending(int32_t block) const;
    /* S4-DEFER3: the id's free is deferred one commit -- the same fact as free_pending(), stated under
     * the name this fix's gates and the host cases use (one body: defer_pending() delegates). */
    bool defer_pending(int32_t block) const;
    /* S6 -- THE DEVICE WRITES THE ROW. Under NOMIRROR the device store (`kv_store_streamed_rows`)
     * writes each block's KV into `plane + row * block_bytes` instead of the host mirror, in the
     * same pass and before the resolve reads it. The engine must give every block a step writes a
     * row BEFORE the step is released: this call takes a free row, publishes `row_map[block]` (the
     * presence word the resolve reads), and leaves the CONTENT to the device -- that is the whole
     * ordering: a host copy at the commit is one step behind the ahead-issued resolve, a device
     * write in the pass is not. A block already rowed costs nothing (a tail keeps its row across
     * steps), and a REUSED id's row is RE-ARMED AND PINNED exactly as a new one is: its bytes are
     * the previous incarnation's and only this step's device store replaces them, so no taker may
     * have it before then. RAD_E_NOMEM when the plane has no free row: the step must fail by name
     * (the caller raises RADIANCE_KV_NVME_ROWS) -- never a token whose bytes have nowhere to go.
     * `*reserved` is the rows this call HANDED OUT -- a row it took from a pool for the id (the free
     * pool, the parked reserve, a staged pass's live rows), i.e. a NEW claim. A RE-ARM hands out no
     * row (the id's row is already published and already this block's); it is a distinct act with
     * its own counter (rearm_pinned, the report's `re-armed N row(s)`), so a re-arm -- a reused id's
     * row, a tail's, a row a built piece names -- adds nothing to `*reserved`, and rows_reserved
     * counts new claims only (a stale presence word -- a row another block's -- is cleared and the
     * block takes a row exactly as a fresh one, so it is a claim). `*reserved` is 0 at entry, so a
     * refused call (RAD_E_NOMEM: no row in any pool) always reports 0 rows handed out. The row stays
     * pinned until the block completes (also when the id was re-armed), when it becomes an ordinary
     * Selected row (immutable bytes, evictable by the policy, written to its extent first by
     * write-on-eviction).
     *
     * A ROW A BUILT PIECE NAMES IS A DEFINED STATE FOR A RE-ARM (17.12., the exclusion-list
     * adjudication). The block a step writes is its sequence's current (partial) block, and the
     * fill's staged runs name every id of the block tables (core/kvstream/stage.cpp, kvstream_runs)
     * -- so a piece may name exactly the row this build wants for the step (the step continues the
     * block its own piece stages, or the previous pass's piece still holds it: the build runs before
     * the fill, and a fill's set outlives its step to the next boundary). The re-arm proceeds (pin,
     * kind, epoch: the row is the step's again) and the overlap is counted (stage_prot_overlap, the
     * report's `build/piece overlap(s)`) and logged -- never a refused step: the row holds the
     * block's own bytes before and after this step's store, so no staged byte depends on the two
     * launches' order. A NEW claim never takes a named row (the take skips one).
     *
     * THE BUILD'S ROWS COME FROM THE FREE POOL, THE PARKED ONE, OR A STAGED PASS'S LIVE ROWS
     * (13.12., the AgentX c32 wall). When the free pool is short this call takes rows PARKED by the
     * last commit's maintain_reserve() (the pool the staged fill would otherwise re-adopt); when the
     * parked pool is empty too -- the fill's stage_open re-adopted it all into the live plane -- it
     * takes the COLDEST UNPINNED LIVE ROW and lowers it now (write-on-eviction first), but only
     * while a STAGED, NON-RIDING pass's window is open (stage_pass_): that pass issues no resolve,
     * its row readers are the host-built stage lists (all landed before the build), so no launch can
     * miss the lowered block, and a resolving pass closes the window. The write that lands in such a
     * row is the DEVICE STORE of the step that took it -- a launch ordered on the rank's queue behind
     * every launch that could have read the row's previous presence word -- so THE GUARD's hazard (a
     * HOST fill rewriting a row a launch still reads) does not apply to it: no host fill ever writes
     * a row that is not in free_rows_, and the take removes the entry from parked_ (release_parked()
     * cannot free it twice, stage_open() cannot re-adopt it). This is what makes the "N block(s) this
     * step writes have no row" alarm impossible by construction on a served plane with one staged
     * pass in front of the build: a commit leaves free + parked >= the reserve, and the reserve is
     * priced above every write set the engine builds (a 8,192-token chunk is 2,048 blocks + a tail a
     * sequence). */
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
    std::atomic<int64_t> io_fail_write{0};     /* the driver refused a write completion (drain): not a read */
    std::atomic<int64_t> fills_failed{0};      /* ensure() calls that returned an error */
    std::atomic<int64_t> rows_full{0};         /* ensure() found no free row (the caller must evict) */
    std::atomic<int64_t> absent{0};            /* NOMIRROR: a final block with neither row nor extent (RAD_E_STATE, not bad) */
    std::atomic<int64_t> not_final{0};         /* a read was asked for a block whose bytes are not
                                            * final yet: ensure() gives no row and the mirror is read;
                                            * the doorbell is a FAILURE there (the kernel never rings
                                            * one) - answered FAILED, also counted bell_refused */
    std::atomic<int64_t> defer_skipped{0};     /* S4-DEFER2: adoption attempts left without a row because the id's free is pending (the gate); ATTEMPTS, not ids -- a selection naming a pending id twice charges it twice */
    std::atomic<int64_t> completed{0};         /* blocks a step completed that this tier published to the store */
    std::atomic<int64_t> complete_fail{0};     /* ...whose write the store refused (RAD_E_STATE: the step must fail) */
    std::atomic<int64_t> forgotten{0};         /* block ids whose incarnation ended (a row or extent was taken back) */
    std::atomic<int64_t> partials{0};          /* tail blocks written to the store (their bytes change every step) */
    std::atomic<int64_t> rows_reserved{0};     /* rows handed to blocks the device store writes (S6) */
    std::atomic<int64_t> build_from_parked{0}; /* ...of which this many came from the parked pool (the build's rows) */
    std::atomic<int64_t> build_from_live{0};   /* ...and this many were lowered live rows (a staged pass's window, the build's spare) */
    std::atomic<int64_t> rearm_pinned{0};      /* S6: a re-reservation found the id's row published and UNPINNED (a reused id's row, a tail's is already pinned) and pinned it for this step */
    std::atomic<int64_t> rearm_stale{0};       /* a re-reservation found the id's presence word on another block's row: cleared, a fresh row taken (must be 0) */
    std::atomic<int64_t> park_held{0};         /* rows a complete_blocks parked that a same-commit release would have freed: held to the next commit (AUDIT #8) */
    std::atomic<int64_t> stale_extent{0};      /* store reads refused: the extent's incarnation is not the id's current one */
    std::atomic<int64_t> verify_fail{0};       /* VERIFY: a store fill differed from the mirror's current bytes */
    std::atomic<int64_t> settle_refused{0};    /* completions refused at publish: the id's incarnation ended under the write */
    std::atomic<int64_t> prefix_checked{0};    /* S4-PFX: block ids an admission's hit walk examined */
    std::atomic<int64_t> prefix_unbacked{0};   /* ...of which the store did not back (the hit was cut there) */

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
     *
     * THE ONE EARLY RE-HAND, AND WHY IT IS SAFE. THE GUARD's delay exists because a lowered row may be
     * rewritten by a HOST copy while a launch still reads its old content. A DEVICE write is not that:
     * it is a launch of the step that took the row, ordered on the rank's queue behind every launch
     * that could have read the row's old presence word (and behind the gated second Ctx in the
     * two-lane form), so the reader completes first by the queue's own order. That is why reserve_rows()
     * -- the build, whose row's content is the device store's -- may take a PARKED row at the very next
     * build, while every HOST fill (ensure/ensure_ids/the doorbell/the staged fill's fetch) keeps the
     * full one-commit delay. (Header, "THE BUILD'S SHARE".)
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
    /* The policy's victim, for the tests and the diagnostics: the least recently used row that is not
     * pinned (the index's answer), and the pre-index full-plane scan it must equal byte for byte. */
    int32_t victim_row() const;        /* THE LRU INDEX: O(1), no sweep */
    int32_t victim_row_scan() const;   /* the reference rule by a sweep: the tests' oracle, never the tier */

    std::atomic<int64_t> hot_pins{0};          /* rows the policy pinned */
    std::atomic<int64_t> hot_carried{0};       /* hot ids the step carried over (pinned since the last step) */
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
     * (THE GUARD's hazard). The plane therefore keeps RADIANCE_KV_NVME_BELL_KEEP rows for the service
     * alone (the margin, 13.12.: "the doorbell's margin" in the members below), taken at a commit and
     * promoted one commit later, outside the free and the parked pools -- the fill's re-adoption and
     * the build's takes cannot reach them, which the 13.12. gate cell proved the old arrangement did
     * (a full plane left the service no free row and the kernel latched). A miss with neither the
     * margin nor a free row is answered FAILED and the kernel's strict latch fails the step by name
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
    static constexpr int64_t kBellSpinNs = 2000000000;  /* the kernel's spin bound (libr4d/r4d_kv_resolve.hip:508, kKvBellSpinNs) */
    static constexpr int64_t kBellEntry  = 16;
    /* THE POOLED PASS'S BATCH (15.12.2026, the AgentX c32 read path): the entries one pass takes when
     * the tier has a read pool -- a bound on how long the pass holds mu_ (256 x 24 KiB is 6 MiB, ~7 ms
     * at the pool's rate), not a service limit: the entries the pass leaves are the next pass's. The
     * sequential pass keeps its 16. RADIANCE_KV_NVME_BELL_BATCH overrides it (0 = the sequential cap
     * on the pooled arm too: one pread a block, the diagnosis switch). */
    static constexpr int64_t kBellBatch  = 256;
    /* The doorbell's bytes for an id space (`blocks`), as open() allocates them. 0 off. */
    static int64_t bell_bytes(int64_t blocks);
    /* Service every pending entry on the doorbell: read each block's extent into a FREE row, publish
     * the row map, answer. Returns the entries served. Thread: the service thread; takes mu_. An
     * entry whose extent is claimed but whose completion has not been applied yet (a write still in
     * flight) is left PENDING -- the next pass retries it -- so a just-completed block is never
     * answered FAILED; the kernel's spin bounds the wait.
     *
     * WITH A READ POOL the pass is bell_service_pooled(): the same entries, the same rows, the same
     * answers and counters, but the extents are read as ONE batch on the pool's readers instead of
     * one synchronous pread after another on this thread (the 15.12. finding: ~86 entries a decode
     * step served 16 a pass at 24 KiB a pread was the AgentX c32 step's ~200 ms). */
    int64_t bell_service();
    /* The pooled pass: reserve in entry order (take_bell_row, ext_inc_ captured), read the batch on
     * the pool, publish and answer in entry order. Caller (bell_service) has already drained and
     * discounted the empty bell; this takes mu_ itself, as the sequential pass does. */
    int64_t bell_service_pooled(int64_t lim, volatile uint32_t* ent);
    /* The sequential pass, unchanged (the pool-less tier's line for line). */
    int64_t bell_service_sequential(int64_t lim, volatile uint32_t* ent);
    /* The block the last strict refusal named (the bell header's word 1), or -1. Read by the engine
     * when ctl[13] latches; the name is NOT ctl[14] (kvs_flat's claim counter). */
    int32_t last_refused_block() const;
    /* The doorbell's whole state (debug: what a follower rank's latch was about). */
    void bell_dump() const;
    /* AUDIT #1 (16.12.), AS AN EXCLUSION LIST (17.12.): the staged fill names the ROWS a piece that is
     * BUILT but not yet copied reads, one interval a plane descriptor, and from then until the
     * release no path may lower or re-scatter one of those rows -- a lowered row is freed and
     * re-filled at once, and the piece's DMA descriptors point straight into it (silent wrong
     * bytes). EVERY OTHER ROW STAYS AVAILABLE, including to the step's own build reservation: the
     * 17.12. card gate's extreme cell (196,640 rows, 32 long sessions) showed the coarse form --
     * a scalar hold that stopped ALL lowering -- leaving the step's BUILD unable to reserve ("1024
     * block(s) this step writes have no row ... free 0, parked 0, the live take empty") and ending
     * in a rank-barrier timeout. Zero rows had been lowered under the hold (that part was right) and
     * nothing was served wrong; the rule was just too wide.
     *
     * THE SET. A bitmap over the plane's rows (one bit a row, rows/8 bytes: 70 KiB at the 565k-row
     * cell, 256 KiB at the 2M one) plus the list of the rows it names, so a release is O(named). A
     * piece registers each descriptor's run with stage_protect_run() from the fill, under mu_,
     * BEFORE the descriptor is pushed: one bit test-and-set a row, i.e. O(rows a descriptor touches)
     * -- the same O(blocks) the walk already pays to collect the piece's ids -- one lock a
     * descriptor, and one rowmap check a row (the run is verified to be still the blocks' -- rows
     * alone cannot see a re-scatter between the walk's read and this call). THE MECHANISM IS THE LRU
     * INDEX: lru_refresh() treats a named row as a non-candidate (exactly as it treats a pinned one),
     * so the registration UNLINKS each row and the release re-inserts it with its ORIGINAL stamp --
     * victim_row() stays O(1) however large the set is, which the plan's share cap requires (a
     * skip-walk would cost one pass over the named rows per victim). Every taker that does not go
     * through the index (choose_row, the bell/fill margins, the build's live scan, the park lists'
     * consumers, stage_open's re-adoption, stage_return, evict) tests the bit and refuses one.
     * lower_row_impl() is the net: a named row is never lowered there even if a caller missed its own
     * check (stage_named_lowered counts it -- it must stay 0).
     *
     * THE SET IS BOUNDED BY CONSTRUCTION (17.12., the review's finding 1). One piece can never name
     * the whole plane: the fill's walk stops at stage_piece_row_cap() (core/kvstream/stage.h), which
     * keeps room for the fill's make-room batch, the step's write set and the doorbell/fill margins
     * the commit parks for the build. Without it a warm layer (all hits, no miss) named essentially
     * every row and the step's build again found no unprotected row -- the exclusion list's goal
     * undone at its own scale. The rows beyond the cap are not unprotected: they are the NEXT
     * piece's, named after this one's copy has landed.
     *
     * THE OVERLAP: A NAMED ROW THE STEP ITSELF WRITES IS A DEFINED STATE (17.12., the adjudication
     * of the review's finding 12). The row a build wants for a block can BE a row a built piece
     * names -- the write set is the blocks the step's tokens land in, i.e. a sequence's current
     * (partial) block, and the staged runs come from the same sequences' block tables -- and the
     * re-arm must not refuse it: it is the same row, the same block, whose bytes the step's store
     * rewrites in place (the piece's copy is ordered before the layer's store -- stage.h's kv_stage_wait
     * sits immediately before it -- and the positions the store changes are exactly the positions the
     * staged pass re-writes into the stage at identity). reserve_rows() pins the row for the step and
     * counts the overlap (stage_prot_overlap, the report's `build/piece overlap(s)`); a tripwire there
     * would fail a prefill chunk that continues the very block its own piece stages. A NEW claim
     * never takes a named row -- the take skips it (take_lowered, choose_row) and the next coldest is
     * tried.
     *
     * THE LIFETIME (16.12. adjudication, unchanged). The stage releases the whole set only where a
     * landing is host-proven -- the fill's own rad_stream_sync (past the waits the caller enqueued),
     * a host-waited piece copy, the NEXT fill's sync of a tail this one armed, a take refused after
     * that sync, a fill's EXIT that leaves no piece (stage.cpp), or a new STEP's boundary (enqueued
     * wait + rad_stream_sync) -- and at the tier's own open()/close(). THE EXIT IS A RELEASE POINT
     * ONLY WHEN THE FILL LEAVES NO PIECE: a walk that succeeds leaves its last piece built for the
     * caller's own arm, and that arm is no host proof (a window's close is no proof either, and the
     * tier never clears a set at a window), so such a fill keeps it; a fill that FAILED keeps it too.
     * IF A FILL DIES the set stays until the next step's boundary: the rows it names are the only
     * cost (bounded by the piece's cap, stage.h, and at worst the plane less the build's room), and no
     * byte is ever served wrong -- the step boundary is the net. sets - released ==
     * (stage_hold_live() ? 1 : 0) holds at every point; the flag is 1 from the first named row until
     * the release. */
    void stage_hold(int on);
    bool stage_hold_live() const;   /* 1 while a set is live (the stage's step-boundary proof asks) */
    /* THE PIECE'S DESCRIPTOR: rows [first_row, first_row + n) are named by a built-but-uncopied
     * piece. Called by the fill's walk (core/kvstream/stage.cpp) with the run one descriptor's
     * payload spans, before the descriptor is pushed; sets the hold flag on the first call. Returns
     * the rows it newly named (0 for a repeat). Off without the row cache. */
    int64_t stage_protect_rows(int32_t first_row, int64_t n);
    /* THE FILL'S OWN ENTRY -- BY BLOCK (17.12., the review's finding 2). The fill's rowmap read and
     * the registration are not one critical section (the build runs on the scheduler's thread), so a
     * row can be re-scattered in between: rows alone then name a row holding another block's bytes.
     * Here the tier verifies row_map_[first_block + k] == first_row + k for every k under its lock
     * (the merge only joins consecutive blocks to consecutive rows), names them only if all hold, and
     * returns -1 on the first mismatch (counted `stage_prot_stale`, which must stay 0 -- the fill
     * fails by name rather than copy a stale descriptor). Otherwise as stage_protect_rows. */
    int64_t stage_protect_run(int32_t first_block, int32_t first_row, int64_t n);
    /* Whether the ROW a block currently maps to is named by a built-but-uncopied piece (the caller's
     * view of evict()'s refusal: RAD_E_STATE for a named row means "retry once the piece lands", not
     * "the row is pinned"). */
    bool block_protected(int32_t block) const;
    /* The rows the piece set names right now (the tests' and the report's view). */
    int64_t protected_rows() const;
    /* Whether `row` is named by a built-but-uncopied piece (the tests' predicate; the tier's own
     * paths test the bitmap directly). */
    bool row_protected(int32_t row) const;
    /* Why a block cannot be served (the refusal message's cause, RADIANCE_KV_NVME_CORRUPT's audit):
     * 1 = the store refused its extent (checksum), 2 = no row and no extent,
     * 3 = the store's bytes for the id are another incarnation's (a stale read),
     * 4 = the driver refused the transfer of its extent (RAD_E_IO),
     * 0 = none, -1 = unknown. 3 and 4 are gated on the live state, never on a mark alone. */
    int block_verdict(int32_t block) const;
    /* 16.12. DEBUG: RADIANCE_KV_NVME_CORRUPT's deliberate bad block (see open()). */
    void corrupt_block_extent(int32_t block);
    std::string path_;   /* Cfg::path: the store's own file (rank 0's base, rank k's <base>.r<k>) - the report's identity */
    std::string corrupt_path_;
    long long   corrupt_every_ = 0;
    long long   corrupt_n_     = 0;
    std::vector<int32_t> corrupt_todo_;   /* DEBUG CORRUPT: blocks of this completion to scramble after the write lands */
    /* Whether this tier has a doorbell (NOMIRROR + the row cache). */
    bool bell_armed() const { return bell_n_ != nullptr; }
    /* Entries unanswered RIGHT NOW (req != ack over the whole ring): the failure-time diagnosis -
     * a refusal answered FAILED leaves 0, a spin latch (or a service thread that stopped passing)
     * leaves > 0. Racy by design, as bell_dump() is. */
    int64_t bell_pending() const;
    /* THE RING READ BY THE HOST, NOT BY THE SERVICE (review finding #10): the entries unanswered right
     * now (req != ack over the whole ring), and in `*oldest_ms` how long the longest-unanswered of
     * them has been seen unanswered BY THIS SIDE -- stamped by this call's own first-seen table
     * (bell_rep_req_/bell_rep_ns_), so the service's peek (bell_seen_*) is not the only writer and a
     * service thread that stopped still leaves a growing age and an exact count. The ring carries no
     * timestamp and its writer is the kernel (r4d_kv_resolve.hip), so the clock can only start at the
     * host's first sighting of a request: the age is exact for every request a report (or this call)
     * has already seen unanswered and 0 on the pass that first sees it -- the closest the data allows,
     * and why a caller states the bound it reads the age against. A slot keeps its stamp only while
     * its req is the one unanswered (an ack or a new req clears it). Racy by design, as bell_pending
     * is; the report is its one production caller. */
    int64_t bell_unanswered(int64_t* oldest_ms) const;
    void    set_bell_timeout_ns(int64_t ns) { bell_timeout_ns_ = ns; }   /* Tests only */
    /* The free rows the reserve must leave for the next step's build and misses (0 = the cache off). */
    int64_t row_reserve() const { return row_reserve_; }
    /* Lower the least recently used unpinned rows (never the caller's pins) one step ahead -- THE
     * GUARD's delay -- so `row_reserve` rows are free for the next build and the doorbell. Called by
     * the per-commit seams (complete_blocks, and the end of the fetch driver under NOMIRROR). */
    int64_t maintain_reserve();
    int64_t free_rows() const;
    /* The rows parked since the last commit (lower_row()/maintain_reserve, not yet re-handed): the
     * build's spare beside free_rows() (reserve_rows, "THE BUILD'S SHARE"). A test's and a report's
     * view of the accounting, not a data-path input. */
    int64_t parked_rows() const;
    /* S4-DEFER3: the deferred-free ledger, the tests' and the report's view (frees_deferred itself
     * sits in the private section). `deferred_frees` is the count a cell's end must read as 0;
     * `stale_rows_taken` names the take-back arm (a row the doorbell filled for a pending id);
     * `frees_adopt_refused` counts the parked rows stage_open left parked for a pending id;
     * `frees_republished` counts the ends the completion path landed (S4-DEFER4: a commit whose own
     * blocks named the pending id) instead of a null-commit apply -- an apply either way, so it is
     * also inside `forgotten`. */
    int64_t deferred_frees() const      { return frees_deferred.load(std::memory_order_relaxed); }
    int64_t stale_rows_taken() const    { return defer_stale_row_taken.load(std::memory_order_relaxed); }
    int64_t frees_adopt_refused() const { return defer_adopt_refused.load(std::memory_order_relaxed); }
    int64_t frees_republished() const   { return defer_republished.load(std::memory_order_relaxed); }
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
     *                   FREED, forget_row, is not re-adopted: it is not in the parked list; and a row
     *                   whose id's free is PENDING stays parked -- its bytes are the dead
     *                   incarnation's, and the row is the apply's or the build's). The commit's own
     *                   parks (commit_parked_, AUDIT #8) are re-adopted on the same argument; the
     *                   build's floor is counted over both lists' sum. This is
     *                   what keeps a pass whose staged set fits the plane from losing it to the next
     *                   step's reserve (the 1M cold's NOMIRROR stop: 262,144 staged blocks + 16,384
     *                   reserve > 270,336 rows). While the window is open maintain_reserve() lowers
     *                   only rows NO built piece names (17.12.: the piece's exclusion list; the free
     *                   rows are the fill's own capacity, the rest of the plane the reserve's), and
     *                   the reserve is restored at the commit, which closes the window.
     *   stage_return()  the fill states that the blocks whose copies have just LANDED may have their
     *                   rows taken back NOW (released inside the pass, not parked to the commit). The
     *                   caller's statement is that no launch of the pass can read them again; the
     *                   bytes are not lost -- store_block() writes the extent first and the read
     *                   invariant (CRC-32C + incarnation) makes a later re-fetch exact -- so the
     *                   taking is a CACHE event, never a data-path change (rule A, rule B).
     *   stage_return_any(n)  the same statement for the n least recently used unpinned rows (the fill
     *                   has not built the layer's list yet: an empty list names nothing). The n are
     *                   picked in ONE scan of the plane (13.12.: the fill takes a batch a piece --
     *                   a walk a row cost more than the piece copies it makes room for).
     *   stage_close()   the window ends (a pass that does not stage, or the commit). It is NOT a
     *                   release point for a piece's row set (stage_hold): a window's close proves no
     *                   landing, so a set named before it stays.
     * With the window shut every line of this file is S2's/S3's: a lowered row is parked one commit
     * and freed at it, and maintain_reserve() runs as before.
     *
     * THE BUILD'S SHARE (13.12.). The parked pool is also the build's spare: reserve_rows() takes a
     * parked row when the free pool cannot cover a step's write set (the AgentX c32 wall: after a
     * staged fill that took the whole free pool, maintain_reserve() parks the reserve, and the next
     * build -- which runs before the next release_parked -- found nothing; no reserve value could fix
     * it). A parked row is safe for that consumer because the only write into it is the step's own
     * DEVICE store, a launch ordered behind every launch that could have read the row's old presence
     * word; the take removes the entry from the parked list, so neither release_parked() nor
     * stage_open() sees it again. The price is one cache event: the block whose row was taken is
     * re-fetched from its extent (CRC-32C + incarnation checked) when a later fill needs it.
     *
     * When the staged fill's stage_open has already re-adopted the whole parked pool (the engine's
     * ahead-issued build: free 0, parked 0 -- the 13.12. stop's exact state), the build takes the
     * COLDEST UNPINNED LIVE ROW instead, lowered in place (lower_row(..., park=false)) and
     * re-published for its own device store. The gate is stage_pass_: the open window is a staged,
     * NON-RIDING pass's (no resolve; its only row readers are the host-built lists, landed before the
     * build), so the lowering cannot strand a launch's row lookup; a resolving pass closes the window
     * and a build after one takes neither live rows nor the bell's free rows. */
    /* THE RIDING FILL'S SHARE (13.12., the gate cell's AgentX window, step 20269). Lever RIDE makes a
     * trunk MIXED pass stage ONLY its prefill sequences' ranges while its decode rows resolve and
     * attend on the ring; such a pass IS staged (its fill runs, core/kvstream/stage.cpp) but
     * stage_window keeps its window SHUT, because a live row must not be lowered under a resolve on
     * the card. A fill in it could then neither take a row (stage_return_any read !stage_pass_ as
     * "nothing to give") nor return one, so the first block of a prefilled context that had been
     * lowered earlier in the run failed the fill by name -- 28 min into the 20-min window:
     * "a prefill stage block 57292 has no row in the NVMe tier (NOMIRROR)", then the CST latch. The
     * riding pass gets its own, conservative share instead: the PARKED reserve (rows whose blocks are
     * final and already in the store, their presence word published nowhere -- no launch can name
     * them), never a live row, and never the build's floor (build_floor_ rows stay parked for the
     * step-ahead build, counted over the parked reserve and the commit's own parks together -- the
     * latter are a source of the share too, review fix 17.12.). The fill returns the rows of each
     * landed piece as in any staged pass
     * (stage_return's own gate: pinned rows are never taken), so the share is recycled, not drained.
     * The parked pool alone was not enough (cell 5, step 20034: the same step's other passes had
     * re-adopted it), so the fill's MARGIN below serves it first. A staged RIDING pass's fill
     * nevertheless returns each landed piece's rows (stage_return) and takes the fill's margin and
     * the parked reserve; it NEVER takes a live row -- its window is shut, so the ordinary scan the
     * non-riding form falls through to is closed for it (kvnvmetier.cpp, stage_return_any). Every
     * source it -- and every other taker -- is served from is also subject to the piece's exclusion
     * list (17.12.): a parked or free row a built-but-uncopied piece names stays where it is. */
    int64_t stage_ride_open();   /* a STAGED RIDING pass: the parked reserve is the fill's, no live row */
    void    stage_ride_close();
    int64_t stage_open();
    void    stage_close();
    int64_t stage_settle();   /* a pass that ended WITHOUT a commit: close and restore the reserve now */
    int64_t stage_return(const int32_t* blocks, int64_t n);
    int64_t stage_return_any(int64_t n);
    bool    stage_pass() const { return stage_pass_.load(); }
    std::atomic<int64_t> stage_readopts{0};   /* parked rows a staged fill re-adopted */
    std::atomic<int64_t> stage_returns{0};    /* rows the fill took back inside the pass (re-fetchable) */
    std::atomic<int64_t> stage_kept{0};       /* takings refused: the store held no copy (the row stays) */
    std::atomic<int64_t> stage_ride_takes{0}; /* parked rows a staged RIDING pass's fill took (the report) */
    std::atomic<int64_t> fill_kept{0};        /* rows taken into the fill's margin (free, or lowered for it) */
    std::atomic<int64_t> fill_margin{0};      /* fill takes served from the margin */
    std::atomic<int64_t> reserve_takes_fetch{0}; /* S4-RSV: rows the ORDINARY fetch took from the fill's margin */
    std::atomic<int64_t> reserve_topup_lower{0}; /* S4-RSV: reserve rows topped up by lowering (the policy's victims) */
    std::atomic<int64_t> reserve_empty{0};    /* S4-RSV: a reserved take found the margin empty (the old path) */
    std::atomic<int64_t> ride_opens{0};       /* staged RIDING passes opened (the report) */
    std::atomic<int64_t> stage_live_takes{0}; /* riding fills served by the ordinary (unpinned live) scan:
                                               * a ride NEVER falls through to it, so this must stay 0 */
    std::atomic<int64_t> stage_freed{0};      /* rows the reserve freed INSIDE a pass (maintain_reserve's
                                               * pass-time floor: lowered with the store write first, freed
                                               * now, never parked -- the fill's own capacity) */
    /* THE EXCLUSION LIST (17.12.): rows a built-but-uncopied piece names (lifetime); a TAKE the caller
     * named (a free-pool or margin hand-out, evict(), stage_return) that met one and refused -- a
     * named row in a free pool is the bug this catches, and an evict/stage_return of one is the
     * caller's own statement refused, so this is 0 on a run with neither; a named row KEPT PARKED (a
     * park path's defensive half -- legitimate when an id is freed while its row is named, so it may
     * be non-zero); and the rows the named set kept out of a victim call's reach (the rows are
     * unlinked from the LRU index, so a call that finds none counts them -- the walk's own skip
     * backstop is counted the same way when it fires, and it must not). */
    std::atomic<int64_t> stage_named_rows{0};
    std::atomic<int64_t> stage_prot_refused{0};
    std::atomic<int64_t> stage_park_kept{0};
    mutable std::atomic<int64_t> stage_prot_skipped{0};
    std::atomic<int64_t> stage_named_lowered{0}; /* rows lowered while a piece named them (must be 0) */
    std::atomic<int64_t> stage_prot_stale{0};    /* registrations refused: the row is no longer its
                                                  * block's (a re-scatter inside the fill's walk;
                                                  * must be 0 -- the fill fails by name) */
    std::atomic<int64_t> stage_prot_overlap{0};  /* a re-armed reservation found the id's row named by
                                                  * a built piece (17.12. adjudication: a DEFINED
                                                  * state -- the step continues the very block the
                                                  * piece stages -- so it may be non-zero; the re-arm
                                                  * proceeds, counted here and logged, never refused.
                                                  * One a re-arm, so a write set that names a block
                                                  * twice counts it twice. See reserve_rows and "the
                                                  * exclusion list") */
    /* The service thread's lifetime guard (core/kvstream/nvmetier.cpp's bell registry): nonzero
     * while a pass may be inside bell_service(). close() deregisters and waits for it. */
    std::atomic<int> bell_refs{0};

    /* THE READ PATH'S TIME (15.12., a report only): what the commit's walk and the doorbell's service
     * cost, so a cell names the next wall instead of guessing it. */
    std::atomic<int64_t> fetch_ns{0};          /* ensure_ids() on the step thread, wall time */
    std::atomic<int64_t> fetch_calls{0};
    std::atomic<int64_t> fetch_ids{0};         /* ids the calls named */
    std::atomic<int64_t> fetch_raw_ids{0};     /* ids the calls were OFFERED before the dedupe (S4-FETCH) */
    std::atomic<int64_t> complete_ns{0};       /* complete_blocks() on the step thread (S4-TRACE) */
    std::atomic<int64_t> complete_calls{0};
    std::atomic<int64_t> complete_blocks_n{0}; /* blocks the calls wrote (S4-TRACE: the WAC rate) */
    std::atomic<int64_t> maint_ns{0};          /* maintain_reserve() (the commit's lowering) */
    std::atomic<int64_t> maint_calls{0};
    std::atomic<int64_t> bell_ns{0};           /* bell_service() passes that found work */
    std::atomic<int64_t> bell_batches{0};      /* pooled batches the service ran */
    /* S4-LRUO4B (16.12., a report only): the selection-table walk's own accounting -- calls, changed
     * table entries, unique delta ids, and the linear steps lru_insert() walked inside the held /
     * ordinary lists (a stale-stamp insert is O(positions newer than the row)). */
    std::atomic<int64_t> table_calls{0};
    std::atomic<int64_t> table_changed{0};
    std::atomic<int64_t> table_delta{0};
    mutable std::atomic<int64_t> lru_walk_steps{0};
    /* S4-STAGEBATCH (16.12., a report only): the read path's batch size -- ensure_ids() calls with
     * n > 1 (the read pool's batch) against n == 1 (one synchronous O_DIRECT read a call). */
    std::atomic<int64_t> fetch_batch_calls{0};
    std::atomic<int64_t> fetch_batch_ids{0};
    std::atomic<int64_t> fetch_batch_max{0};
    std::atomic<int64_t> fetch_single_calls{0};
    std::atomic<int64_t> bell_fetches{0};      /* blocks the doorbell fetched into rows */
    std::atomic<int64_t> bell_kept{0};         /* rows taken into the margin (free, or lowered for it) */
    std::atomic<int64_t> bell_margin{0};       /* fetches served from the margin (not the free pool) */
    std::atomic<int64_t> bell_refused{0};      /* entries answered FAILED (no row: absent, bad, no room) */
    std::atomic<int64_t> bell_scans{0};        /* service passes that served at least one entry */
    std::atomic<int64_t> bell_retries{0};      /* entries left pending (an extent still being written) */
    std::atomic<int64_t> bell_timeouts{0};     /* entries still unanswered past the spin bound (once a streak) */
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
    int32_t choose_row(int32_t block);        /* a FREE row, or -1: this file never reuses one */
    /* A row PARKED by the last commit's maintain_reserve(), removed from the parked list (the build's
     * spare; see reserve_rows() and "THE BUILD'S SHARE"). -1 when the list is empty or every entry is
     * stale. Caller holds mu_. The row's bytes are the old block's only until the step's device store
     * writes it; no host path writes a row that is not in free_rows_. */
    int32_t take_parked_row();
    /* The doorbell's row: the margin's (bell_ready_), else a free row, else -1. Caller holds mu_ and
     * has stated the block (the fill writes the row's new bytes before publishing it). */
    int32_t take_bell_row(int32_t block);
    int32_t take_reserve_row(int32_t block);   /* S4-RSV: the fill/doorbell reserve for the ordinary fetch */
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
     * resident extent can be a previous incarnation's bytes (complete_blocks). `id_gen` (optional)
     * receives the id's incarnation generation AT THE GATHER and `ext_out` (optional) the extent the
     * claim took: the completion's settle check (complete_blocks) publishes only while the id's
     * generation is unchanged and takes its own extent back when it is not. */
    int     store_block(int32_t block, bool force = false, uint64_t* id_gen = nullptr,
                        int32_t* ext_out = nullptr);
    /* Fill `row` with `block`: the store's CRC-checked extent first; with the mirror otherwise; with
     * NOMIRROR a block with no extent is `absent` (RAD_E_STATE) and no row is made. RAD_OK,
     * RAD_E_IO (driver refused), RAD_E_STATE (payload refused / absent). Publishes the presence
     * word with the release fence S2 uses. `probe` (the prefetch) reports a refused payload without
     * marking the block bad and without counting `absent`: only the step that actually reads a
     * block may condemn it or record that it is missing. Caller holds mu_ and has already taken the
     * row. The caller has also checked final(): a non-final block is never copied into a row. */
    int     fill_row(int32_t row, int32_t block, int64_t* fetched, bool probe = false);
    /* Lower a row from the map (the reuse-delay half of THE GUARD): store the block, drop its
     * presence word, and park the row until the next complete_blocks/hot_step. Caller holds mu_. */
    /* Lower a row: its block's bytes to the store (write-on-eviction), then the presence word, then
     * the row is parked. False when the row was KEPT: under NOMIRROR the store refused the write, so
     * the row is the block's only copy and freeing it would lose the block (the mirror's mode keeps
     * today's behavior -- the mirror still holds the bytes). `park` false is the build's immediate
     * take (reserve_rows, "THE BUILD'S SHARE"): the row is re-published for the step's own device
     * store in the same call, so it does not enter the parked list. */
    bool    lower_row(int32_t row);
    bool    lower_row_impl(int32_t row, bool park);
    /* Drop a row from the map WITHOUT writing its block anywhere: the bytes are not the block's
     * (another incarnation's or not final), so write-on-eviction would publish the wrong payload.
     * Publishes the lowered presence word and parks the row like lower_row. Caller holds mu_. */
    void    forget_row(int32_t row);
    /* Re-hand the rows parked since the previous call -- every list, the commit's own parks too
     * (THE GUARD's delay; complete_blocks' entry is its one caller). Caller holds mu_. */
    void    release_parked();
    /* hot_step's step 1: retiring_ + parked_ only -- the parks made OUTSIDE a complete_blocks. The
     * commit's own parks wait for the next commit (release_parked). Caller holds mu_. */
    void    release_stepped();
    /* One list pair's rows -> free_rows_: a row re-handed by another path in the meantime is dropped,
     * never freed twice. `ret` is the plain list, `pk` the (block, row) one. Caller holds mu_. */
    void    release_lists(std::vector<int32_t>& ret,
                          std::vector<std::pair<int32_t, int32_t>>& pk);
    /* THE SELECTION DIFF (14.12.2026): an id's row was taken back (or never placed) since the call
     * that pinned it -- act on it again at the next hot_step. Called wherever a row the policy pinned
     * can lose its pin or its bytes (unpin / evict / an id's incarnation ending) and where a hot id
     * is counted missing. Caller holds mu_. */
    void    hot_invalidate(int32_t block);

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
    int64_t   bell_timeout_ns_ = kBellSpinNs;  /* an entry unanswered longer than this is a timeout */
    std::vector<uint32_t> bell_seen_req_;      /* by entry: the req the first-seen stamp belongs to */
    std::vector<int64_t>  bell_seen_ns_;       /* by entry: first seen (steady ns); 0 = none, -1 = counted for this req */
    /* THE REPORT'S OWN FIRST-SEEN TABLE (mutable: report() is const, but the host observation is a
     * write to this side's memory, never to the ring). By entry: the req this side first saw
     * unanswered, and when (steady ns; 0 = none). Written by bell_unanswered() alone -- so it does not
     * depend on the service thread running -- and cleared by an ack or by a new req in the slot. */
    mutable std::vector<uint32_t> bell_rep_req_;
    mutable std::vector<int64_t>  bell_rep_ns_;
    int       stage_hold_ = 0;        /* a piece is built and not yet copied: its rows are named in prot_ */
    mutable std::atomic<int64_t> stage_hold_denied{0};   /* lowering/take calls a named row blocked (at least one) */
    std::atomic<int64_t> stage_hold_sets{0};      /* 0->1 transitions of stage_hold_ */
    std::atomic<int64_t> stage_hold_released{0};  /* every 1->0 transition (stage release, open, close) */
    /* THE EXCLUSION LIST (17.12.). prot_ is the plane's rows as bits (rows/8 bytes); prot_rows_ is
     * every row a bit is set for, once, so the release is exact and costs O(named). A bit is set by
     * stage_protect_rows() and cleared only by the release (stage_hold(0), open(), close()). */
    std::vector<uint64_t> prot_;
    std::vector<int32_t>  prot_rows_;
    void clear_protected_locked() {
        if (prot_rows_.empty()) return;
        for (int32_t r : prot_rows_) {
            if (r < 0 || (size_t)r >> 6 >= prot_.size()) continue;
            prot_[(size_t)r >> 6] &= ~(1ull << ((size_t)r & 63));
        }
        /* THE MECHANISM'S OTHER HALF (lru_release_locked): a named row is out of the LRU index;
         * clearing the bit makes it a candidate again, and the whole released set is re-inserted in
         * ONE ordered merge per list with its ORIGINAL stamp (the release moved nothing), so recency
         * is unchanged. The old loop called lru_refresh(r) a row -- O(N x L) inside a stamp band
         * (17.12. lrufix: cell 6, 36,670 named rows, 1.13e9 walk steps in one release). Pinned/freed
         * rows stay out of the index; nothing is done to a tier whose index is gone (open/close). */
        lru_release_locked(prot_rows_);
        prot_rows_.clear();
    }
    /* The bit sets both registration entries end in (they hold mu_ and have already decided, by block
     * where the caller has blocks, that the run may be named). */
    int64_t protect_rows_locked(int32_t first_row, int64_t end);
    bool      row_cache_ = false;     /* Cfg::row_cache under NOMIRROR */
    int64_t   row_reserve_ = 0;       /* Cfg::row_reserve (or the default) when the cache is armed */
    int64_t   build_wait_ms_ = 4000;  /* Cfg::build_wait_ms: reserve_rows' ordinary wait */
    /* A piece is BUILT and not yet copied while a fill of this step runs: no lowering may take a row
     * its descriptors name (audit #1/#13). That is the bitmap's job now (row_protected); the flag is
     * only the stage's set/release ledger and survives a leaked fill to the next step's boundary. */
    /* maintain_reserve()'s scratch: (stamp, row), reused so a commit does not allocate. */
    std::vector<std::pair<uint64_t, int32_t>> reserve_cand_;
    /* ensure_ids() on the read pool: reserve the batch's rows in id order, read every extent on the
     * pool, then publish in id order. Leaves the tier in exactly the state the sequential loop would
     * (same rows, same clock, same counters); a failure is reported at the same position in the id
     * order. Used only when pool_ is armed and the batch has more than one id. */
    int     ensure_ids_pooled(const int32_t* ids, int64_t n, int64_t* fetched, int64_t* missing,
                              std::vector<int32_t>* filled);
    /* hot_step()'s step 5 on the read pool (used when pool_ is armed and the hot set has more than
     * one id): the reservations on the step thread in hot-set order (the same choose_row / victim_row
     * / lower_row calls in the same order), the extents on the pool's readers, then the publication
     * in hot-set order -- the same rows, the same ++clock_ stamps in the same order, the same
     * counters and the same error at the same position as the sequential loop. Caller holds mu_ and
     * has run steps 1-4 of hot_step (hot_ids_ is the set). */
    int     hot_fill_pooled(int64_t* fetched, int64_t* missing);

    KVNvmeStore store_;
    bool open_ = false;
    bool nomirror_ = false;   /* the store is the read authority (RADIANCE_KV_NVME_NOMIRROR) */
    bool wac_ = false;        /* a block is written to the store at its completion (Cfg::write_at_completion) */
    bool verify_ = false;     /* every store fill is compared with the mirror (Cfg::verify) */
    int64_t blocks_ = 0, rows_ = 0, block_bytes_ = 0, n_layers_ = 0, layer_stride_ = 0;
    const uint8_t* mirror_ = nullptr;
    uint8_t* plane_ = nullptr;
    int64_t  plane_bytes_ = 0;
    /* S4-FETCH: the per-call bit set distinct_ids() walks a selection with (one bit an id; 175 KiB
     * at the 1.4M id space). Cleared at every call, touched only by the caller that holds the
     * wrapper's lock. */
    std::vector<uint64_t> id_bits_;

    /* The policy's state: inert unless hot_on_. */
    HotCfg   hot_;
    bool     hot_on_ = false;
    uint64_t hot_epoch_ = 0;
    /* ============================================ THE SELECTION DIFF (14.12.2026)
     * hot_step()'s set used to be rebuilt by walking every entry of the selection every call (2.16M
     * entries at the 1M cell: 2,162,690 slot entries = 11 layers x 196,608 slots, ~3.9 ms a call at
     * the 1M shape and 5.6-6.2 ms at c32/c16), and step 3 found the rows that left it by scanning the
     * WHOLE plane (282,624 rows, every call, every shape). Here the caller's selection is kept entry
     * for entry (`sel_prev_`) and the call diffs against it: only the entries that changed are
     * touched, and `hot_ref_` counts how many entries name an id (one per layer at most), so an id
     * leaves the set -- and its row goes back to the LRU -- only when its LAST entry changes away.
     * The call's walk (`hot_ids_`) is then: the ids that ENTERED the set, the feed's ids, and the
     * retries `hot_invalidate()` recorded (a row taken back, an incarnation ended, a plane too full).
     * A member that stays is pinned from the call that pinned it (THE CARRY-OVER). The diff reads the
     * array once, sequentially; the previous copy is the price (8.65 MB at the 1M shape).
     * With THE PREFETCH armed the set is rebuilt every call instead: a prefetched row a read adopts
     * must be promoted, and an unused prediction must be stamped before the selection. */
    std::vector<int32_t>  sel_prev_;       /* the previous call's selection, entry for entry */
    int64_t               sel_prev_n_ = 0; /* its length (a different length rebuilds the set) */
    std::vector<uint16_t> hot_ref_;        /* by block: entries of the current selection naming it */
    std::vector<uint8_t>  hot_dirty_;      /* by block: act on it at the next call (a retry) */
    std::vector<int32_t>  hot_dirty_ids_;  /* the ids with hot_dirty_ set, each once */
    std::vector<int32_t>  hot_departed_;   /* ids whose last entry changed away at this call */
    std::vector<int32_t>  hot_feed_;       /* the feed lists' ids at this call (sink, then local) */
    std::vector<int32_t>  hot_feed_prev_;  /* ...and at the previous call (a feed id that leaves is unpinned) */
    int64_t               hot_members_ = 0;/* ids the current selection names */
    std::vector<int32_t>  hot_ids_;    /* the ids this call must act on, in hot-set order */
    std::vector<int32_t>  retiring_;   /* rows lowered since the last per-commit call: free at this one */
    /* S3-P: the rows lower_row() lowered, as (block, row) -- the policy's parked rows are the ones a
     * staged pass's fill may re-adopt (stage_open). forget_row's rows are NOT here: their block's
     * incarnation ended, so their bytes are never published again. */
    std::vector<std::pair<int32_t, int32_t>> parked_;
    /* AUDIT #8 (16.12.): rows parked INSIDE complete_blocks -- the deferred-free apply's forget_row and
     * the commit's maintain_reserve -- are held here and released only by the NEXT complete_blocks: a
     * row lowered in commit k is re-handed at commit k+1's entry, never by a hot_step (which runs TWICE
     * a step: issue engine.cpp:1458 and commit engine.cpp:2148). Rows parked anywhere else keep the
     * engine's documented per-call lag in retiring_/parked_. */
    std::vector<int32_t>                     commit_retiring_;
    std::vector<std::pair<int32_t, int32_t>> commit_parked_;
    /* complete_blocks is running, so its parks are classified into the two lists above. Set and
     * cleared under mu_ (every parker holds it), so no park reads it torn. */
    bool                                     in_commit_ = false;
    std::atomic<bool>     stage_pass_{false};     /* a staged pass's fill is running (S3-P) */
    /* 13.12. THE RIDING FILL'S SHARE: a STAGED RIDING pass's fill is running (lever RIDE: the prefill
     * ranges stage, the decode rows resolve on the ring). Its window is SHUT (no live row may be
     * lowered under a resolve), so stage_return_any serves it from the PARKED reserve (and the
     * commit's own parks) alone. */
    std::atomic<bool>     stage_ride_{false};
    /* 13.12.: the pass that most recently CLOSED its window was a staged, non-riding one -- the build
     * of the step ahead runs after that pass's commit, so its rows' only readers (host-built stage
     * lists) have landed and the build may lower a live row (reserve_rows' live take). Cleared when a
     * new pass opens and when a pass closes that did not stage. */
    std::atomic<bool>     last_staged_{false};
    int64_t               build_floor_ = 2048;   /* rows stage_open leaves parked for the build (env) */
    /* 13.12. THE FILL'S MARGIN (the second riding stop: cell 5's step 20034, block 64512 -- the riding
     * fill's parked share found only the build's floor left, because the SAME step's other passes had
     * re-adopted the parked pool first). The tier keeps RADIANCE_KV_NVME_FILL_KEEP rows (default
     * 4,096 = four kStageTake pieces' room; capped at an eighth of the plane; 0 = off) for the staged
     * fill's own take alone, OUTSIDE the free and the parked pools and one commit behind like the
     * doorbell's margin, so no other consumer (the fill's re-adoption, the build's takes, the policy's
     * lowering) can eat it. stage_return_any() serves them first; the parked reserve and then the
     * coldest unpinned rows follow when a pass needs more. */
    int64_t               fill_keep_ = 4096;     /* rows kept for the staged fill's take (env) */
    std::vector<int32_t>  fill_ready_;           /* the fill margin's usable rows (taken one commit ago) */
    std::vector<int32_t>  fill_next_;            /* taken at this commit: usable at the next one */
    /* 13.12. THE DOORBELL'S MARGIN (the AgentX c32 cell's strict-refusal stop). The staged fill's
     * fetch driver DEFERS a block when the free pool is empty and leaves it to the doorbell (ensure_
     * ids_pooled's ActDefer) -- and the doorbell then needs a FREE row of its own, which the fill has
     * just taken. At a full plane the service answered FAILED, the kernel's strict latch named the
     * step, and the engine stopped (block 33778, step 18296: "plane full" 2,014,187 on rank 0 with
     * 0 free). These rows are kept for the doorbell OUTSIDE the free pool and the parked pool: the
     * fill cannot re-adopt them and the build cannot take them, so no plane pressure reaches them.
     * They follow the parked reserve's ONE-COMMIT LAG: taken at a commit (from the free pool when it
     * has rows -- no store write -- else lowered from the coldest unpinned rows) into bell_next_,
     * promoted to bell_ready_ at the NEXT commit, so every row the service fills is a row whose old
     * presence word no launch in flight can still name (THE GUARD, one step). RADIANCE_KV_NVME_BELL_
     * KEEP=<rows> overrides the size; 0 = off, the old behaviour byte for byte. */
    int64_t               bell_keep_ = 4096;     /* rows kept for the doorbell (env) */
    int64_t               bell_batch_ = kBellBatch;  /* entries one POOLED service pass takes (env) */
    std::vector<int32_t>  bell_ready_;           /* the margin's usable rows (lowered one commit ago) */
    std::vector<int32_t>  bell_next_;            /* taken at this commit: usable at the next one */
    /* S6: frees that landed on a RESERVED row (an ahead-issued step's plan, whose store has not run
     * yet). Applied one commit later, after the recorded step has read the row (this file's
     * forget_block); a re-reservation in between (res_epoch) cancels the free. */
    /* S4-DEFER2 (15.12.): a NOMIRROR free deferred one commit. ROWED blocks keep the 07.12 form
     * (the row stays present until the apply). A ROWLESS block (the tier's plane full) has no row to
     * keep, so the WHOLE incarnation end is deferred -- final_ / ext_inc_ / inc_gen_ stay as they
     * were until the next commit, which is exactly what a recorded step's store resolve reads. The
     * entry carries the incarnation and extent seen at the free, so an id that moved on in between
     * cancels the clear (see the apply).
     *
     * S4-DEFER3 (16.12.): at the apply a row for the id is the next life's ONLY if it is PINNED
     * (reserve_rows' new claim or its re-arm); any UNPINNED row is the doorbell's fill of the old
     * incarnation and is taken back. The pin, not the epoch, is the discriminator: epochs are per
     * reserve CALL, so a free row a later reserve stamped carries a NEWER epoch without being the next
     * life's at all -- res_epoch is reported for a rowless entry, never compared.
     *
     * S4-DEFER4 (17.12.): a completion whose OWN block list names a pending id is that id's next life
     * and LANDS the free's whole end at that commit, before its own mark and gather -- the same body
     * the apply runs (defer_republished counts those ends). It is not a cancel: the old life's final_,
     * bad_, inc_gen_ and extent end there, the completion then publishes the new life's bytes. A
     * cancel would leave the old life's facts and the doorbell's row of the OLD extent standing past
     * the new publication (the gather is row-first: the old bytes would be fed to the store as the new
     * block's), and the later apply would clear the block that commit had just completed. */
    struct DeferEv {
        int32_t  block;
        int32_t  ext;
        int32_t  rowless;
        uint64_t res_epoch;
        uint64_t inc;
        uint32_t inc_gen;
    };
    std::vector<DeferEv> defer_apply_, defer_next_;
    /* S4-DEFER3 (15.12.): the pending frees as a REPORTED counter (the coordinator's condition: a
     * cell must end with 0). Incremented when a free is recorded, decremented when it applies or
     * cancels; close() applies what is left and names it. */
    std::atomic<int64_t> frees_deferred{0};
    /* S4-DEFER3's two ledger counters: a row found for a pending id at its apply that was NOT a live
     * build claim (unpinned: the doorbell served the old incarnation) -- taken back, so it must stay 0
     * on a run with no re-hand -- and the parked rows stage_open refused to re-publish for a pending
     * id (left parked for the build or the apply's release_parked). */
    std::atomic<int64_t> defer_stale_row_taken{0};
    std::atomic<int64_t> defer_adopt_refused{0};
    /* S4-DEFER4: the rowless ends landed by a republishing completion rather than by a null commit's
     * apply (a subset of `forgotten`: the report needs to say which exit ended them). */
    std::atomic<int64_t> defer_republished{0};
    uint64_t              reserve_epoch_ = 0;

    mutable std::mutex mu_;
    std::vector<KVNvmeRow> row_;      /* by row */
    int32_t*               row_map_ = nullptr;   /* by block: its row, or -1; pinned (see row_map()) */
    bool                   row_map_dev_ = false; /* row_map_ came from the device allocator (else rad_malloc's) */
    std::vector<uint8_t>   bad_;      /* by block: its payload was refused */
    /* By block: the class the LAST READ of it was refused with, when the live state alone cannot say:
     * 0 = none, kMarkStale = the extent is another incarnation's, kMarkIo = the driver refused the
     * transfer. Written by every read attempt (cleared at the attempt's start, set in the refusal
     * arm), so it always names the block's most recent read. One byte a block, as bad_. */
    std::vector<uint8_t>   refuse_mark_;
    static constexpr uint8_t kMarkStale = 3, kMarkIo = 4;
    /* S4-DEFER2: a block whose free is deferred (one commit): its incarnation-end has not been
     * applied yet, so a recorded step may still be served from the store -- but a NEW adoption
     * (the prefix walk) must NOT treat it as backed. Set by the ROWLESS free only, and cleared when
     * that entry ends -- at its own apply, at a completion that names the id and lands that end
     * first (S4-DEFER4), or at either site's cancel:moved-on (the id's inc_gen_ bumped by a newer
     * free since, which a ROWED free never sets or clears the mark for). */
    std::vector<uint8_t>   defer_pending_;
    /* By block: its bytes are final (completed; cleared when the id is freed). PINNED host memory and
     * an operand of the resolve (final_map()): the kernel reads a non-final block as a cache event. */
    uint8_t*               final_ = nullptr;
    int64_t                final_n_ = 0;
    bool                   final_dev_ = false;   /* final_ came from the device allocator (else rad_malloc's) */
    std::vector<uint64_t>  ext_inc_;  /* by block: the store incarnation of the extent this tier published for it (0 = none) */
    /* THE ID'S INCARNATION GENERATION (14.12.): one count a block id, bumped under mu_ by the only
     * event that ends an incarnation -- forget_block. A completion write captures it with its
     * payload (store_block) and publishes only while it is unchanged: a payload gathered for an
     * incarnation that has since ended is not the id's bytes any more, so its extent is taken back
     * and never armed as servable (complete_blocks' settle check, `settle_refused`). A re-reserved
     * id (reserve_rows re-arming a TAIL's row) is the same block and does NOT bump it. */
    std::vector<uint64_t>  inc_gen_;  /* by block: forget_block's count for the id */
    std::vector<int32_t>   free_rows_;
    std::deque<Wb>         wb_;
    uint64_t               clock_ = 0;
    /* ==================================================== THE LRU INDEX
     * 14.12.: a min-heap replaced the whole-plane scan (victim_row_scan) -- O(log n) per update,
     * O(1) victim. 15.12. S4-LRUO1: the heap's sift per hit was the decode step's fetch cost; the
     * intrusive list below has the same key and the same victim, with O(1) touches. */
    /* S4-LRUO1 (15.12.): THE HEAP'S SIFT PER HIT WAS THE DECODE STEP'S FETCH TERM. The fetch walks
     * the whole slot table every step (22 600 unique blocks = one sequence's context, only ~2 new a
     * step); each hit did lru_refresh() = a sift in the 565k-row heap (~1.5 us with cache misses),
     * 41-55 ms a step. The index is now an intrusive list with the SAME key (lru, row) -- head =
     * the newest (largest), tail = the victim (the smallest), ties by the lower row index nearer
     * the tail, exactly the scan's lru_less -- so a hit whose stamp is the newest is O(1) (unlink +
     * head), and a fetch's hits share ONE stamp and move to the head together (lru_refresh_batch:
     * equal stamps tie by row index, as the scan defines). victim_row() is the tail. Every write of
     * block / pinned / lru still ends in lru_refresh(row), which reconciles the list with the row's
     * current state; the randomized test (states_and_the_index_agree) still compares victim_row()
     * with victim_row_scan() after each operation. Memory: rows x 8 B + the scratch vector. */
    mutable std::vector<int32_t> lru_prev_;   /* by row: nearer the head, -1 = head, -2 = not in the list */
    mutable std::vector<int32_t> lru_next_;   /* by row: nearer the tail, -1 = tail */
    mutable std::vector<uint8_t> lru_held_;   /* the list the row is linked in: 0 = ordinary, 1 = held */
    mutable int32_t lru_head_ = -1;
    mutable int32_t lru_tail_ = -1;
    mutable int32_t held_head_ = -1;          /* S4-LRUO4: the held list (blocks the selection table names) */
    mutable int32_t held_tail_ = -1;
    mutable std::vector<int32_t> lru_scratch_;
    std::vector<int32_t>       lru_hits_;      /* the pooled fetch's hit rows this call (S4-LRUO1) */
    std::vector<int32_t>       tbl_prev_;      /* the selection TABLE of the previous ensure_ids_table call */
    std::vector<uint32_t>      held_ref_;      /* S4-LRUO4: by block, selection-table positions naming it */
    bool    lru_less(int32_t a, int32_t b) const;
    void    lru_unlink(int32_t row) const;
    void    lru_insert(int32_t row) const;
    void    lru_erase(int32_t row) const;
    void    lru_refresh(int32_t row) const;
    void    lru_refresh_batch(int32_t* rows, size_t n);
    /* THE EXCLUSION LIST'S RELEASE (17.12. lrufix): the rows clear_protected_locked() has just
     * cleared are candidates again and are re-inserted in ONE ordered merge per list (ordinary /
     * held, classified by held_ref_ exactly as lru_insert() does), with their ORIGINAL stamps -- the
     * index state the old lru_refresh(r) loop produced, without its O(N x L) walk. lru_release_locked
     * collects/unlinks the candidates; lru_merge_sorted sorts one list's batch by lru_less and
     * splices it with a single monotone cursor. Caller holds mu_ (or the tier is quiescent). */
    void    lru_release_locked(const std::vector<int32_t>& rows);
    void    lru_merge_sorted(std::vector<int32_t>& rows, bool held) const;
    void    lru_hold_locked(int32_t block);   /* 0 -> 1: the row joins the held list (caller holds mu_) */
    void    lru_unhold_locked(int32_t block); /* 1 -> 0: the row leaves it, stamped fresh (caller holds mu_) */
    int64_t                pending_ = 0;
    uint8_t*               stage_ = nullptr;   /* pitch bytes, 4 KiB-aligned: one extent */

    /* BLKDBG (RADIANCE_KV_NVME_BLKDBG): a ring of row-map transitions with the actor that made
     * each one, for naming the block a strict refusal stops on (design 1206, gate C). Off by
     * default: one branch a transition when unset. S4-DBG (15.12.): the per-event stderr lines
     * are behind a SECOND switch, RADIANCE_KV_NVME_BLKDBG_RAW -- the ring records with BLKDBG
     * alone, so a 3 M-block run keeps its history without writing a firehose to the log. */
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
    std::atomic<int64_t> pool_batches{0};   /* read batches that ran on the pool (the fetch driver's
                                             * ensure_ids batch and the hot policy's hot_step) */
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
