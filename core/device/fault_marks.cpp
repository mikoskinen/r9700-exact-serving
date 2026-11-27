/* fault_marks.cpp -- see fault_marks.h (tp8 loop D157 / D158, DECODE round 127). */
#include "fault_marks.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {

void FaultMarks::add(const void* queue, uint64_t at, uint64_t ns, const char* text) {
    std::lock_guard<std::mutex> lk(mu_);
    Mark& m = ring_[(size_t)(n_ % (uint64_t)kCap)];
    m.queue = queue;
    m.at = at;
    m.ns = ns;
    m.seq = ++n_;
    std::snprintf(m.text, sizeof m.text, "%s", text ? text : "");
}

uint64_t FaultMarks::marked() const {
    std::lock_guard<std::mutex> lk(mu_);
    return n_;
}

std::vector<std::string> FaultMarks::around(const void* queue, uint64_t pkt, uint64_t now_ns, int before) const {
    std::vector<Mark> mine;
    uint64_t oldest = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Mark& m : ring_)
            if (m.seq > 0 && m.queue == queue) mine.push_back(m);
        oldest = n_ > (uint64_t)kCap ? n_ - (uint64_t)kCap + 1 : 1;
    }
    std::vector<std::string> out;
    if (mine.empty()) return out;
    /* marking order = issue order on one queue, and a queue's write index only grows: sort by it (seq breaks ties: two
     * marks with no packet between them) */
    std::sort(mine.begin(), mine.end(), [](const Mark& a, const Mark& b) { return a.at != b.at ? a.at < b.at : a.seq < b.seq; });
    size_t k = 0;   /* the first mark after the packet */
    while (k < mine.size() && mine[k].at <= pkt) ++k;
    const size_t lo = k > (size_t)std::max(before, 0) ? k - (size_t)std::max(before, 0) : 0;
    auto line = [&](const Mark& m, const char* what) {
        char b[kText + 160];
        const double ago = now_ns >= m.ns ? (double)(now_ns - m.ns) / 1e6 : -(double)(m.ns - now_ns) / 1e6;
        std::snprintf(b, sizeof b, "  %s (mark %" PRIu64 ", from packet %" PRIu64 ", %.1f ms before the report): %s", what, m.seq,
                      m.at, ago, m.text);
        out.emplace_back(b);
    };
    if (k == 0) {
        char b[200];
        std::snprintf(b, sizeof b, "  packet %" PRIu64 " is older than every mark of this queue kept (marks %" PRIu64 " .. on, %zu "
                      "of this queue); the first after it:", pkt, oldest, mine.size());
        out.emplace_back(b);
    }
    for (size_t i = lo; i < k; ++i) line(mine[i], i + 1 == k ? "IN THIS PASS" : "before it");
    if (k < mine.size()) line(mine[k], "next pass");
    return out;
}

bool fault_marks_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_FAULT_MARKS");
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

}  /* namespace rad */
