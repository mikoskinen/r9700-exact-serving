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
 * a fetch that finds neither row nor extent still has the authority to copy from; S4 is the stage
 * that shrinks the mirror and makes this path the only one.
 *
 * Not here, by design: the hot-cache policy and the prefetch from the PIN row (S3), the scheduler's
 * capacity accounting (S4). Rows are handed out lowest-free-first and taken back by explicit evict()
 * or by the caller's own policy; `rows_pinned` rows are never evicted by this file.
 */
#pragma once
#include "mem/kvnvme.h"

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
    };

    KVNvmeTier() = default;
    ~KVNvmeTier();
    KVNvmeTier(const KVNvmeTier&)            = delete;
    KVNvmeTier& operator=(const KVNvmeTier&) = delete;

    /* The switch, read once per process: RADIANCE_KV_NVME=1 arms the tier. */
    static bool switch_on();

    /* Open the store and the plane's geometry. The plane itself is bound by the caller
     * (bind_plane: pinned host memory in the engine, a plain buffer in a test). Off by default:
     * open() is only called by a caller that saw switch_on(). */
    int  open(const Cfg& c);
    void close();
    bool on() const { return open_; }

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
    const int32_t* row_map() const { return row_map_.empty() ? nullptr : row_map_.data(); }

    /* Layer l's row plane: [rows][block_bytes]. Null when the plane is unbound. This is the pointer
     * the resolve's copy step reads a row from (the kernel's `plane` operand). */
    const uint8_t* plane_layer(int64_t layer) const;
    uint8_t*       plane_layer(int64_t layer);

    /* The seam, in the caller's terms: where block `block`'s bytes for `layer` are, and which row that
     * is (-1 = no row: the caller reads the mirror as today). The kernel's copy step is this rule. */
    const uint8_t* source(int32_t block, int64_t layer, int32_t* row) const;

    /* ---- read path ---- */

    /* Make block `block` resident in a row. RAD_OK: it has one (a hit, a store read, or a copy from
     * the mirror). RAD_E_STATE: the block is marked bad (a payload the store's CRC refused) -- the
     * caller must refuse the step. RAD_E_IO: the driver refused a read. RAD_E_NOMEM: every row is
     * pinned and none is free. `*fetched` (optional) is 1 when this call moved bytes. */
    int  ensure(int32_t block, int64_t* fetched = nullptr);
    /* ensure() over the ids a selection named (the ring's contents, slot_block): the fetch driver.
     * Absent blocks are not errors (nothing has been written back for them yet). `*missing` counts
     * the ids that have no row when the call returns. */
    int  ensure_ids(const int32_t* ids, int64_t n, int64_t* fetched = nullptr, int64_t* missing = nullptr);

    /* Whether the block's payload was refused (its extent failed the CRC or the read). */
    bool bad(int32_t block) const;

    /* ---- write path ---- */

    /* Queue `block` into the store from the host mirror (gathering its layers into one aligned pitch
     * buffer). Nothing happens when the store already holds it. Returns RAD_OK when the bytes are
     * queued or already there; RAD_E_STATE when no extent could be claimed or the mirror holds no
     * such block. The buffer stays alive until the writer reports it (drain()). */
    int  write_back(int32_t block);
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

    /* The store, for a caller that wants its numbers (the S1 gate). */
    const KVNvmeStore& store() const { return store_; }

    /* Counters. */
    std::atomic<int64_t> row_hits{0};          /* ensure() found a row */
    std::atomic<int64_t> from_store{0};        /* a row filled from an extent (CRC checked) */
    std::atomic<int64_t> from_mirror{0};       /* a row filled from the host mirror */
    std::atomic<int64_t> evictions{0};         /* rows given back by evict() or a victim choice */
    std::atomic<int64_t> write_backs{0};       /* extents queued from a row */
    std::atomic<int64_t> bad_blocks{0};        /* payloads the store refused: a step must fail */
    std::atomic<int64_t> io_fail{0};           /* the driver refused a read */
    std::atomic<int64_t> fills_failed{0};      /* ensure() calls that returned an error */
    std::atomic<int64_t> rows_full{0};         /* ensure() found no free row (the caller must evict) */

    std::string report() const;

private:
    /* A write-back buffer: the source the store reads until done() reports it. */
    struct Wb {
        std::unique_ptr<uint8_t[]> buf;
        int32_t block = -1;
    };
    int32_t choose_row(int32_t block);        /* a FREE row, or -1: this file never reuses one */
    void    scatter_row(int32_t row, const uint8_t* payload);   /* one extent -> the row's layers */
    void    gather_block(int32_t block, uint8_t* payload) const; /* the mirror's layers -> one extent */
    void    release_row(int32_t row);

    KVNvmeStore store_;
    bool open_ = false;
    int64_t blocks_ = 0, rows_ = 0, block_bytes_ = 0, n_layers_ = 0, layer_stride_ = 0;
    const uint8_t* mirror_ = nullptr;
    uint8_t* plane_ = nullptr;
    int64_t  plane_bytes_ = 0;

    mutable std::mutex mu_;
    std::vector<KVNvmeRow> row_;      /* by row */
    std::vector<int32_t>   row_map_;  /* by block: its row, or -1 */
    std::vector<uint8_t>   bad_;      /* by block: its payload was refused */
    std::vector<int32_t>   free_rows_;
    std::deque<Wb>         wb_;
    uint64_t               clock_ = 0;
    int64_t                pending_ = 0;
    uint8_t*               stage_ = nullptr;   /* pitch bytes, 4 KiB-aligned: one extent */
};

}  /* namespace rad */
