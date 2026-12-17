/* kvnvme.h -- the NVMe KV tier's block store (design/NVME-KV-DESIGN-1206.md §2 and §6, stage S1).
 *
 * The host mirror of a streamed group (core/kvstream/mirror.h) becomes a CACHE of block rows instead
 * of the whole id space; every complete block lives in a per-rank ring file on NVMe. This file is the
 * ring and its host index, nothing else: no engine line reads it until S2.
 *
 * Geometry. One extent is one block: every layer of the group, one rank, payload only. The block's
 * payload is `block_bytes` (KVGroupPlan::bytes_per_block; 26,624 B = 26.00 KiB at the Flash-Next TP2
 * geometry) and the extent is `pitch = align_up(block_bytes, 4096)` (28,672 B, 7 pages, +7.7 %). A
 * LAYER slice is 2 KiB, which is why the unit is the whole block and not the layer: an extent is one
 * DMA into one cache row.
 *
 * No on-disk header. The authority for an extent is the HOST INDEX, which is per block id inside the
 * id space (plan.h's one definition, `n_blocks`): the extent number, the store generation it was
 * written under, its incarnation (bumped by every claim, so a write that completes after its block
 * was re-claimed or released is dropped instead of marking another block's bytes resident), the
 * CRC-32C of its payload and the S3 LRU stamp. A 4 KiB on-disk header a block would cost +15 % of the
 * store and carry only what the index already has.
 *
 * Per-process, per rank. Its own file (`/data/kvnvme/r<k>.ring`), one writer, one ring, no cross-rank
 * lock: a pair of head-mates writes once (lever HSHARE's owner rule). open() truncates and the
 * generation makes an earlier run's extents unreadable: a restart never reuses a block (the argument
 * kvtier.h:24 makes for not having a disk tier holds for reuse; the capacity wall is the case it did
 * not cover).
 *
 * I/O. Every transfer goes through DirectFile (core/device/directio.h): O_DIRECT, exact transfers,
 * 4 KiB alignment, and pread_exact's `dio_progress`, which the stall watchdog counts as progress. The
 * store stages a payload into an aligned pitch buffer on the write side (the tail must be zeros and a
 * block is 6.5 pages, so there is always a rounding), and reads straight into a caller's row when it
 * is aligned (the S2 fast path: one pread a row) and through the same staging buffer otherwise. A
 * transfer the store would issue misaligned is refused and counted (`unaligned`), so the counter is a
 * check with teeth rather than a hope.
 *
 * Threads. The writer thread is the only one that writes; it is queued from a block's completion,
 * never from the step path (CkDisk's shape, ckdisk.h:1-8). read()/release()/extent_of() are called
 * from any thread (S2: a read pool of 8), claim()/write_async()/done() from the owner's one thread,
 * and close() only once no reader is inside read() (it frees the index the readers validate against).
 * A read validates its index entry under the lock, copies the entry, then does the pread; an extent
 * evicted and rewritten meanwhile fails the CRC and reads absent, never wrong: the bytes read back are
 * the bytes written for that tag or nothing (rule A, ckdisk.h:16-18).
 *
 * Not in S1, by design: the row cache's policy, the prefetch from the PIN row, the doorbell wait, the
 * scheduler's accounting. The types are here (KVRowMap, KVPinRow) so S2 fills them; nothing allocates
 * or reads one.
 */
#pragma once
#include "device/directio.h"
#include "rad_core.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rad {

class KVNvmeStore {
public:
    /* One block id's index entry (design §2 "Index in host"). Field order packs it to 32 B, which is
     * what S2's/S4's sizing of a 7.86 M-id space must use (251 MB a rank, not the design's ~25 MB). */
    struct Entry {
        int32_t  extent = -1;        /* the extent holding the payload, or -1 */
        uint32_t generation = 0;     /* the store generation it was written under */
        uint8_t  state = 0;          /* 0 absent, 1 writing (claimed; bytes in flight), 2 resident */
        uint32_t lru = 0;            /* S3's clock; unused here */
        uint64_t incarnation = 0;    /* bumped by every claim: a stale completion is dropped */
        uint64_t crc = 0;            /* CRC-32C of the payload, computed at the write */
    };
    /* A completed write, as done() reports it (CkDisk::Done's shape, plus the identity it was
     * queued with so a completion that lost its claim cannot land on another block). */
    struct Done {
        uint64_t tag;
        int32_t  ext;
        bool     ok;
    };

    KVNvmeStore() = default;
    ~KVNvmeStore();
    KVNvmeStore(const KVNvmeStore&)            = delete;
    KVNvmeStore& operator=(const KVNvmeStore&) = delete;

    /* The extent a block of `block_bytes` takes: the payload rounded up to DirectFile's alignment
     * (one DMA unit, one cache row's stride). 0 for a non-positive payload. */
    static int64_t row_pitch(int64_t block_bytes);

    /* `path` a file (created / truncated), `cap_bytes` the ring's size, `block_bytes` one block's
     * payload (KVGroupPlan::bytes_per_block), `id_space` the block ids the index covers
     * (KVGroupPlan::n_blocks: the allocator's, not the ring's), `generation` this process's store
     * generation. `allow_buffered` opens without O_DIRECT when the filesystem refuses it (tests on
     * tmpfs; the served form must get O_DIRECT -- direct() reports which). The pitch is
     * row_pitch(block_bytes). */
    int  open(const std::string& path, int64_t cap_bytes, int64_t block_bytes, int64_t id_space,
              uint32_t generation, bool allow_buffered = false);
    void close();
    bool enabled() const { return open_.load(std::memory_order_acquire); }

    /* The store's geometry, fixed at open(). */
    uint32_t generation() const { return generation_; }
    int64_t  extents() const { return extents_; }          /* the ring */
    int64_t  pitch() const { return pitch_; }              /* one extent's stride */
    int64_t  block_bytes() const { return block_bytes_; }  /* one block's payload */
    int64_t  id_space() const { return (int64_t)index_.size(); }
    /* Whether the open actually got O_DIRECT (false only under allow_buffered). */
    bool     direct() const;

    /* The extent the next write of `tag` takes: a free one, else the oldest RESIDENT one -- the ring's
     * order is the order writes completed, which for the one writer thread is claim order (its tag is
     * returned in *evicted_tag so the owner drops that block's index and row; kNoneTag = none -- not
     * 0, which is a valid block id). -1 when nothing is free and nothing resident yet (every extent is
     * being written: only done() makes one evictable), or `tag` is outside the id space. A tag that
     * already has an extent gives the old one up: a resident one returns to the free list, a writing
     * one keeps its claim and its completion is dropped. */
    static constexpr uint64_t kNoneTag = UINT64_MAX;
    int32_t claim(uint64_t tag, uint64_t* evicted_tag);
    /* Queue the copy of `src` (block_bytes, readable until done() reports it) into extent `ext` for
     * `tag`. Ignored unless claim() handed this (ext, tag) out and no later claim moved the tag. */
    void    write_async(int32_t ext, uint64_t tag, const void* src);
    /* Completed writes since the last call: (tag, extent, ok). The index entry is marked resident (or
     * freed) here, so a caller need not. */
    std::vector<Done> done();
    /* Block until every queued write has completed (tests, shutdown). */
    void    flush();

    /* Read extent `ext` (claimed for `tag`) into dst. *bytes is the destination's capacity going in
     * and the payload's length (block_bytes) coming out. Returns RAD_OK; RAD_E_STATE when the block
     * is absent -- evicted, released, another generation, another extent's bytes, or the payload's
     * CRC does not match (a torn or foreign extent is absent, never wrong); RAD_E_IO on a read
     * error; RAD_E_INVAL on bad arguments. Reads straight into dst when it is 4 KiB-aligned and holds
     * `pitch` bytes (the S2 row path), else through the store's staging buffer. `*incarnation`
     * (optional) is the incarnation of the index entry the bytes were validated against, on
     * RAD_OK: the tier compares it with the one it published for the id, so an extent rewritten
     * under it (a reused id's previous block, a torn re-write) is refused rather than served. */
    int     read(int32_t ext, uint64_t tag, void* dst, int64_t* bytes, uint64_t* incarnation = nullptr);
    /* ITEM 9 (17.12.): THE ADJACENT-BLOCK MERGE. Read n CONSECUTIVE extents (ext0 .. ext0+n-1) as ONE
     * pread of n*pitch bytes -- a cold step's blocks were written in id order, so their extents are
     * consecutive and the ring's per-22-KiB-block reads are one read of many blocks (vLLM #74129's
     * merge: 9,240 -> 70 transfers on its selection). `tags[i]` is the block id extent ext0+i is
     * expected to hold; `dst` holds n rows `pitch()` bytes apart (contiguous, 4 KiB-aligned), i.e. the
     * rows need not be the plane's.
     *
     * EXACTNESS is per BLOCK, exactly read()'s: every (extent, tag) pair is validated against the index
     * (generation, resident, the entry's own extent) under the lock, then each present block's payload
     * is CRC-32C checked against its entry after the transfer. A block that was evicted, is foreign or
     * is torn is ABSENT for that block (rc RAD_E_STATE), never served; its neighbours in the run are
     * unaffected. One transfer instead of n changes no byte a reader can see -- the same reads, the
     * same validation, the same counters.
     *
     * `rc[i]` / `bytes[i]` / `incarnation[i]` receive block i's result exactly as read() reports it
     * (RAD_OK with bytes == block_bytes(); RAD_E_STATE absent; RAD_E_IO the driver refused;
     * RAD_E_INVAL a tag outside the id space). The RETURN VALUE is the CALL's: RAD_OK when the
     * arguments were well-formed (the per-block answers are in rc[] even when some are absent),
     * RAD_E_IO when the transfer failed (every present block is rc RAD_E_IO), RAD_E_STATE when the
     * store is closed, RAD_E_INVAL for a bad argument (null pointers, n <= 0, ext0 < 0 or the span
     * running past the ring, a misaligned dst). A CALL refused that way (RAD_E_INVAL or a closed
     * store) leaves rc[] untouched and moves no counter.
     * The span is read whole even when some of its blocks are absent: the bytes of a non-present
     * extent are in the ring and are discarded, never served. */
    int     read_run(int32_t ext0, int64_t n, const uint64_t* tags, void* dst, int* rc, int64_t* bytes,
                     uint64_t* incarnation = nullptr);
    /* An extent no block names any more (its block retired): back to the free list. */
    void    release(int32_t ext, uint64_t tag);
    /* The extent naming `tag`, or -1 (absent / writing). */
    int32_t extent_of(uint64_t tag) const;
    /* The incarnation of `tag`'s resident index entry, or 0 when it has none. Every claim bumps the
     * store's counter, so two writes of one tag have different incarnations; the tier publishes the
     * one it wrote and refuses a read that validates against another. */
    uint64_t incarnation_of(uint64_t tag) const;
    bool    resident(uint64_t tag) const;
    /* Extents not claimed: what S4's admission will read. */
    int64_t free_extents() const;

    /* Counters (atomics: read() and the writer update them from several threads). */
    std::atomic<int64_t> writes{0};        /* extents written and indexed */
    std::atomic<int64_t> write_fail{0};    /* the driver refused / short write */
    std::atomic<int64_t> stale_write{0};   /* a completion whose claim was re-claimed or released*/
    std::atomic<int64_t> reads{0};         /* successful reads */
    std::atomic<int64_t> read_bytes{0};    /* their payload bytes */
    std::atomic<int64_t> read_absent{0};   /* no entry names this (ext, tag) */
    std::atomic<int64_t> read_io_fail{0};  /* the pread failed */
    std::atomic<int64_t> crc_fail{0};      /* the payload's CRC did not match the index */
    std::atomic<int64_t> generation_fail{0}; /* the entry belongs to another generation */
    std::atomic<int64_t> evicted{0};       /* resident extents overwritten by claim */
    std::atomic<int64_t> claim_scan{0};    /* S4-FIX: evictions found by the ring scan (the log's entries had run out) */
    std::atomic<int64_t> released{0};      /* extents returned by release() */
    std::atomic<int64_t> transfers{0};     /* DirectFile transfers the store issued */
    std::atomic<int64_t> unaligned{0};     /* ...refused because one was not 4 KiB-aligned (0, always) */
    std::atomic<int64_t> bounced{0};       /* reads through the staging buffer (unaligned dst) */
    std::atomic<int64_t> merged_reads{0};  /* item 9: read_run() transfers issued (one per pread) */
    std::atomic<int64_t> merged_blocks{0}; /* ...and the blocks those transfers served */

private:
    struct Ext {
        uint64_t tag = 0;
        uint8_t  state = 0;   /* 0 free, 1 writing, 2 resident */
        uint64_t seq = 0;     /* claim order, the ring's eviction order */
    };
    struct Job {
        int32_t  ext;
        uint64_t tag;
        uint64_t incarnation;
        uint64_t seq;
        const void* src;
    };
    /* What the writer thread hands done(): the Done it reports plus the identity it was queued with,
     * so a completion that lost its claim cannot land on another block. */
    struct Completion {
        int32_t  ext;
        uint64_t tag;
        uint64_t incarnation;
        uint64_t seq;
        uint32_t generation;
        uint64_t crc;
        bool     ok;
    };
    /* One DirectFile transfer through the alignment check. False (and `unaligned` counted) when the
     * request would break O_DIRECT: by construction never. */
    bool    transfer(bool write, void* buf, int64_t off, int64_t bytes);
    void    run();

    int64_t  extents_ = 0, pitch_ = 0, block_bytes_ = 0;
    uint32_t generation_ = 0;
    bool     direct_ = false;
    std::atomic<bool> open_{false};
    std::vector<Ext>   ext_;
    std::vector<Entry> index_;
    std::vector<int32_t> free_;     /* a stack: the next free extent */
    std::deque<std::pair<int32_t, uint64_t>> ready_;   /* (extent, seq) resident, in completion order: the eviction ring */

    mutable std::mutex      mu_;
    std::condition_variable cv_, cv_idle_;
    std::deque<Job>         q_;
    std::vector<Completion> done_;
    int64_t                 busy_ = 0;
    uint64_t                seq_ = 0, incarnation_ = 0;
    bool                    stop_ = false;
    std::thread             writer_;
    DirectFile              file_;
};

/* ------------------------------------------------------------------ S2's row cache: types only */
/* design §2 "Host cache (the new mirror)": R rows of `pitch` bytes, block-major so one extent is one
 * DMA, and a per-block row id for the resolve to read. Three classes as lever BKS already has
 * (kvstream/bks.h:1-20): the pinned tail and sink of every running sequence, the last decoded step's
 * selection (LRU), and the previous step's selection (prefetched, promoted on use). S1 defines the
 * shapes; nothing allocates or reads one until S2 wires the engine. */
inline constexpr int32_t kKVRowNone = -1;

enum class KVRowKind : uint8_t {
    Free       = 0,
    Pinned     = 1,   /* the incomplete tail of every sequence and its sink blocks: never evicted */
    Selected   = 2,   /* the last union a decoded step read: LRU */
    Prefetched = 3,   /* the previous step's union: promoted on use */
    Reserved   = 4,   /* S6: a row an ahead-issued step's plan reserved and its device store will
                       * write; the hot policy never takes it back (only the commit's completion,
                       * or a free deferred one commit, does) */
};

/* host_row[i32 blocks] = row or -1 (design §2). Sized to the id space, like the index. */
struct KVRowMap {
    std::vector<int32_t> host_row;
    void    resize(int64_t blocks) { host_row.assign((size_t)(blocks > 0 ? blocks : 0), kKVRowNone); }
    int64_t blocks() const { return (int64_t)host_row.size(); }
    int32_t row_of(uint64_t block) const {
        return block < host_row.size() ? host_row[(size_t)block] : kKVRowNone;
    }
    void    set(uint64_t block, int32_t row) {
        if (block < host_row.size()) host_row[(size_t)block] = row;
    }
};

/* Lever PIN's PERSIST pin row (src-l-kvpin/arch/common/rad_arch.h:1388-1470, libr4d
 * r4d_kv_resolve.hip:693-705): 16 header i32 (two magic words, then u64 counters from word 4), then
 * pinblk[slots] (the page a ring slot's lease was taken for) and pinlease[slots] (the epoch it holds
 * to), `16 + 2 * slots` words a layer. S3's prefetch reads it: the previous step's selection a
 * sequence a layer, one step late by design. S1 declares the shape only. */
struct KVPinRow {
    static constexpr int32_t kHeader = 16;
    static constexpr int32_t kMagic0 = 0x4B50494E;   /* "NIPK" */
    static constexpr int32_t kMagic1 = 0x31524F57;   /* "WRO1" */
    static constexpr int32_t kCounterCalls = 4, kCounterCand = 6, kCounterMiss = 8;
    static constexpr int32_t kCounterPlaced = 10, kCounterSkip = 12, kCounterClock = 14;

    std::vector<int32_t> words;   /* 16 + 2 * slots */

    int64_t slots() const { return words.size() > (size_t)kHeader ? ((int64_t)words.size() - kHeader) / 2 : 0; }
    void    resize(int64_t n) { words.assign((size_t)(n > 0 ? kHeader + 2 * n : 0), 0); }
    int32_t* pinblk()  { return words.empty() ? nullptr : words.data() + kHeader; }
    int32_t* pinlease() { return words.empty() ? nullptr : words.data() + kHeader + slots(); }
};

}  /* namespace rad */
