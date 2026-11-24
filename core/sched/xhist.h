/* xhist.h -- IDEAS track lever XCH (~/gpu/ds41/tp8/ideas/STATE.md item 8; HYPERFLARE-IDEAS row 13 'copy proposals from shared
 * decoded history merged into the drafts'): a ring of validated OUTPUT tokens across requests, with an 8- / 4-gram suffix index,
 * that the draft hybrid (Scheduler::hybrid_, scheduler.h) consults when a request's own prompt lookup has no long match. Only
 * outputs go in (prompt context is queried through the request's own index, never inserted). A request's tokens enter as RUNS
 * of its own consecutive output (each with up to 7 tokens of its own context before it), one sentinel between runs, so no
 * n-gram spans two requests. A proposal is the `depth` tokens that followed the matched n-gram inside its run -- the whole
 * window or nothing, so a verify block keeps the head's shape. Drafting only: a verify accepts a draft iff the target emits it.
 * Single-threaded: the scheduler's lock. */
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <iterator>
#include <vector>

namespace rad {

class DecodedHistory {
public:
    static constexpr int32_t kSep = -1;
    void configure(int64_t cap) {
        ring_.assign((size_t)(cap > 0 ? cap : 0), kSep);
        at_ = 0;
        written_ = 0;
        ix8_.clear();
        ix4_.clear();
    }
    bool on() const { return !ring_.empty(); }
    /* one run: `ctx` tokens of context (not indexed as starts) then the new tokens; indexes every 8- and 4-gram ending at a
     * new token */
    void append(const int32_t* t, int64_t n, int64_t ctx) {
        if (!on() || n <= 0) return;
        put(kSep);
        const int64_t base = written_;
        for (int64_t i = 0; i < n; ++i) put(t[i]);
        for (int64_t i = std::max<int64_t>(ctx, 3); i < n; ++i) {
            const int64_t end = base + i;   /* absolute position of the n-gram's last token */
            if (i >= 7) ix8_[hash(t + i - 7, 8)] = end;
            ix4_[hash(t + i - 3, 4)] = end;
        }
        ++runs;
    }
    /* the `depth` tokens after the latest occurrence of the suffix of seq (len tokens; 8-gram first, then 4-gram); match = the
     * verified match length (counted back up to cap); 0 = none */
    int propose(const int32_t* seq, int64_t len, int depth, int32_t* out, int* match, int cap) const {
        *match = 0;
        if (!on() || depth <= 0 || len < 4) return 0;
        for (int n : { 8, 4 }) {
            if (len < n) continue;
            const auto& ix = n == 8 ? ix8_ : ix4_;
            const auto f = ix.find(hash(seq + len - n, n));
            if (f == ix.end()) continue;
            const int64_t end = f->second;
            if (end + depth >= written_ || written_ - (end - n + 1) > (int64_t)ring_.size()) continue;   /* overwritten / short */
            int m = 0;
            while (m < cap && m < len && end - m >= 0 && written_ - (end - m) <= (int64_t)ring_.size() &&
                   get(end - m) == seq[len - 1 - m])
                ++m;
            if (m < n) continue;   /* a hash collision */
            bool ok = true;
            for (int d = 0; d < depth && ok; ++d) {
                const int32_t v = get(end + 1 + d);
                if (v == kSep) ok = false; else out[d] = v;
            }
            if (!ok) continue;
            *match = m;
            ++hits;
            return depth;
        }
        return 0;
    }
    int64_t runs = 0;
    mutable int64_t hits = 0;

private:
    std::vector<int32_t> ring_;
    int64_t at_ = 0, written_ = 0;
    std::unordered_map<uint64_t, int64_t> ix8_, ix4_;
    void put(int32_t v) {
        ring_[(size_t)at_] = v;
        at_ = (at_ + 1) % (int64_t)ring_.size();
        ++written_;
        if (written_ % (int64_t)ring_.size() == 0) {   /* a lap: drop the index entries the ring no longer holds */
            const int64_t lo = written_ - (int64_t)ring_.size();
            for (auto* ix : { &ix8_, &ix4_ })
                for (auto it = ix->begin(); it != ix->end();) it = it->second < lo ? ix->erase(it) : std::next(it);
        }
    }
    int32_t get(int64_t abs) const { return ring_[(size_t)(abs % (int64_t)ring_.size())]; }
    static uint64_t hash(const int32_t* t, int n) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
        for (int i = 0; i < n; ++i) { h ^= (uint64_t)(uint32_t)t[i]; h *= 0x100000001B3ull; h ^= h >> 29; }
        return h;
    }
};

}  /* namespace rad */
