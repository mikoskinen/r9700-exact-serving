/* cwsr_ram.h -- lever CWR (tp8 loop D200, DECODE round 144): a compute queue's context save area in host memory.
 *
 * Why: the thunk (libhsakmt queues.c, the served libhsa-runtime64's) backs every compute queue with a context save / restore area
 * (CWSR): anonymous host memory registered as an SVM range whose PREFETCH location is the card, so the driver migrates it into
 * VRAM when the queue is made. On an R9700 (gfx1201, 64 CUs, 64 KiB LDS) that is 64 x (0x60000 VGPR + 16 KiB SGPR + 64 KiB LDS +
 * 4 KiB HWREG) + the control stack + the debugger area = 30,765,056 B (29.34 MiB) of the 35.3 MiB a queue the budget measures; the
 * card writes it only when it preempts or evicts the queue. RADIANCE_QUEUE_CWSR_RAM=1 moves each new queue's area to host memory
 * (an SVM prefetch to the CPU agent), so the slab gets that VRAM. Where the area lives changes no kernel and no byte of a pass.
 *
 * This header is the backend-free part, so device_test can check it on the host: the switch, the /proc/self/maps parse, the
 * ranges a call mapped (an interval difference) and the size rule. The backend (aql.cpp a_stream_create) adds the SVM check: only
 * a range whose prefetch location is the card the queue is on is moved. */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad {
namespace cwr {

struct Range {
    uint64_t lo = 0, hi = 0;   /* [lo, hi) */
    uint64_t bytes() const { return hi > lo ? hi - lo : 0; }
};

/* RADIANCE_QUEUE_CWSR_RAM: "1" = on; unset, "" or "0" = off; anything else off, and *bad says it was not a value the switch takes. */
inline bool env_parse(const char* e, bool* bad = nullptr) {
    if (bad) *bad = false;
    if (!e || !*e || (e[0] == '0' && !e[1])) return false;
    if (e[0] == '1' && !e[1]) return true;
    if (bad) *bad = true;
    return false;
}

/* The private read-write anonymous mappings of a /proc/self/maps text (no path, device 00:00, inode 0), one range a VMA, sorted.
 * Touching VMAs stay apart: the thunk's save area is a VMA of its own (madvise DONTFORK sets flags its neighbours lack), and a range
 * joined with a neighbour would read as mixed SVM attributes; added() compares addresses, so a VMA that grew or split still
 * yields only its new addresses. */
inline std::vector<Range> anon_rw(const std::string& maps) {
    std::vector<Range> v;
    size_t p = 0;
    while (p < maps.size()) {
        size_t e = maps.find('\n', p);
        if (e == std::string::npos) e = maps.size();
        const std::string ln = maps.substr(p, e - p);
        p = e + 1;
        unsigned long long lo = 0, hi = 0, off = 0, ino = 0;
        char perm[8] = {}, dev[16] = {};
        int n = 0;
        if (std::sscanf(ln.c_str(), "%llx-%llx %7s %llx %15s %llu %n", &lo, &hi, perm, &off, dev, &ino, &n) < 6) continue;
        if (std::strcmp(perm, "rw-p") != 0 || std::strcmp(dev, "00:00") != 0 || ino != 0) continue;
        /* the path, if any: what follows the inode field */
        size_t q = (size_t)n;
        while (q < ln.size() && (ln[q] == ' ' || ln[q] == '\t')) ++q;
        if (q < ln.size()) continue;   /* [heap], [stack], [anon:...], a deleted file ...: not the thunk's plain mmap */
        if (hi <= lo) continue;
        v.push_back(Range{ (uint64_t)lo, (uint64_t)hi });
    }
    std::sort(v.begin(), v.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
    return v;
}

/* The addresses in `after` that are not in `before` (both sorted, non-overlapping, as anon_rw gives them; touching is fine). */
inline std::vector<Range> added(const std::vector<Range>& before, const std::vector<Range>& after) {
    std::vector<Range> out;
    size_t i = 0;
    for (const Range& a : after) {
        uint64_t lo = a.lo;
        while (i < before.size() && before[i].hi <= lo) ++i;
        size_t k = i;
        while (lo < a.hi) {
            if (k >= before.size() || before[k].lo >= a.hi) {
                out.push_back(Range{ lo, a.hi });
                break;
            }
            if (before[k].lo > lo) out.push_back(Range{ lo, before[k].lo });
            lo = std::max(lo, before[k].hi);
            ++k;
        }
    }
    return out;
}

/* The thunk maps a save area 2 MiB aligned (GPU_HUGE_PAGE_SIZE) at its page-rounded size: a candidate is a new range starting on
 * that grain whose size is in [16 MiB, 64 MiB] (29.34 MiB on an R9700; a card with 2-3x the CUs stays inside). */
constexpr uint64_t kAlign = 2ull << 20, kMin = 16ull << 20, kMax = 64ull << 20;
inline bool size_ok(const Range& r) { return r.lo % kAlign == 0 && r.bytes() >= kMin && r.bytes() <= kMax; }

/* The area's size as the thunk computes it (libhsakmt queues.c update_ctx_save_restore_size + the debugger area), for gfx >= 10.1:
 * cu = compute units of one XCC, lds_kb the LDS a CU, vgpr the VGPR file a CU (0x60000 on gfx1200 / gfx1201 / 1100 / 1101,
 * else 0x40000 or 0x80000), page 4 KiB. For the log line only: the move itself goes by the SVM attribute, not by this number. */
inline uint64_t expect_bytes(uint64_t cu, uint64_t lds_kb, uint64_t vgpr, uint64_t xcc = 1) {
    auto up = [](uint64_t x, uint64_t a) { return (x + a - 1) / a * a; };
    const uint64_t waves = cu * 32, ctl = waves * 12 + 8, hdr = 40;
    const uint64_t ctl_sz = up(hdr + ctl, 4096), wg = cu * (vgpr + 0x4000 + (lds_kb << 10) + 0x1000);
    const uint64_t dbg = up(waves * 32, 64);
    return up((ctl_sz + up(wg, 4096) + dbg) * (xcc ? xcc : 1), 4096);
}

}  // namespace cwr
}  // namespace rad
