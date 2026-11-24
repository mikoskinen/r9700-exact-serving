/* exec.h -- KVRAM on one rank: applying a step's residency records, and the debug verify (kvram.h).
 *
 * apply() enqueues on the rank's compute stream, before the step's pass, for each group with records:
 * one launch of the clears (res[b] = -1), then one of the promotions (each layer's mirror row of b
 * copied into slot s, then res[b] = s). Stream order puts it after every pass issued before (which
 * may still read the old map) and before every pass issued after; both maps name the same bytes.
 * The records are read by the kernel in place from a pinned ring of host buffers, each reused only
 * once the launch that read it completed (an event a buffer).
 */
#pragma once
#include "kvram/residency.h"
#include "rad_device.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class KVManager;
struct KVGroupPlan;

/* One host-backed group as the kernel sees it on one rank. */
struct KvramDesc {
    int32_t* res = nullptr;
    const uint8_t* host = nullptr;
    uint8_t* slots = nullptr;
    int64_t host_stride = 0, slot_stride = 0, row = 0;
    int32_t layers = 0, pad = 0;
    int64_t n_blocks = 0, n_slots = 0;
};

class KvramExec {
public:
    ~KvramExec();
    /* From this rank's plans after the carve and alloc_kvram(); `device` is the rank's card. */
    int  configure(const KVManager& kv, int device);
    bool on() const { return !desc_.empty(); }
    /* Every map entry -1 (no block resident) on `s`. */
    int  init_maps(RadStream s);
    int  apply(const std::vector<KvramList>& lists, RadStream s);
    /* Debug (RADIANCE_KVRAM_VERIFY): syncs `s`, then compares every resident block's slot rows with its
     * mirror rows. Returns the number of blocks that differ (0 = the copies agree); `*checked` blocks
     * compared. */
    int64_t verify(RadStream s, int64_t* checked);
    /* The group handle's descriptor or null. */
    const KvramDesc* desc(int32_t g) const;
    int64_t launches() const { return launches_; }

private:
    struct D { int32_t g; KvramDesc d; };
    std::vector<D> desc_;
    int device_ = -1;
    struct Buf { int32_t* p = nullptr; int64_t cap = 0; RadEvent ev = nullptr; bool pending = false; };
    std::vector<Buf> ring_;
    size_t next_ = 0;
    int64_t launches_ = 0;
    int32_t* take(int64_t words, RadStream s, Buf** used);
};

}  /* namespace rad */

/* The kernels (kvram_apply.hip): clears or promotions of `n` records (block, slot) of one group. */
extern "C" int rad_kvram_apply_launch(const rad::KvramDesc* d, const int32_t* rec, int64_t n, int promote,
                                      int skip_copy, void* stream);
