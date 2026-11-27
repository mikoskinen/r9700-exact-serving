/* fault_marks.h -- breadcrumbs for a GPU memory fault: which pass the packet in flight belongs to (tp8 loop D157 / D158,
 * DECODE round 127).
 *
 * A fault report names the queue, the packet in flight (its index) and its kernel's arguments, but not the pass that issued
 * it: START 65's follower fault was placed in a MIXED step only by reading the issue order back from the log. With
 * RADIANCE_FAULT_MARKS=1 the engine marks every pass a rank issues (Engine::rank_loop, before Ctx::run_step) with one line
 * of what the pass is, at the queue's write index at that moment -- the index its first packet takes -- and the backend's
 * fault report (aql.cpp on_system_event) prints, for each faulting queue, the marks around the packet in flight: the
 * newest ones at or before it (the pass it is in, and the ones before) and the first after it. Log only: nothing reads a
 * mark but the report. Thread-safe; a fixed ring, no allocation after construction. */
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

class FaultMarks {
public:
    static constexpr int    kCap  = 4096;   /* ~10 s of a four-rank pair node's passes at ~100 a rank a second */
    static constexpr size_t kText = 320;
    struct Mark {
        const void* queue = nullptr;
        uint64_t    at    = 0;   /* the queue's write index when the pass was marked: its first packet's index */
        uint64_t    ns    = 0;   /* steady-clock ns */
        uint64_t    seq   = 0;   /* 1-based order of marking; 0 = an empty slot */
        char        text[kText] = {};
    };
    FaultMarks() : ring_((size_t)kCap) {}
    void add(const void* queue, uint64_t at, uint64_t ns, const char* text);
    /* Lines naming the marks of `queue` around packet `pkt` (empty when the queue has none): up to `before` marks at or
     * before it, oldest first -- the last of them is the pass the packet is in -- then the first mark after it, if any.
     * `now_ns` dates each mark ("x ms before"). */
    std::vector<std::string> around(const void* queue, uint64_t pkt, uint64_t now_ns, int before) const;
    uint64_t marked() const;   /* marks made so far */

private:
    mutable std::mutex mu_;
    std::vector<Mark>  ring_;
    uint64_t           n_ = 0;
};

/* RADIANCE_FAULT_MARKS=1 (read once): the engine marks its passes. Unset or anything else: no marks (today). */
bool fault_marks_on();

}  /* namespace rad */
