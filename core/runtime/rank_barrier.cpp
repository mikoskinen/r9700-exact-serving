/* rank_barrier.cpp -- see rank_barrier.h for why this is a condvar and not an IPC handshake. */
#include "rank_barrier.h"

#include <chrono>
#include <cstdio>


namespace rad {

void RankBarrier::arrive_and_wait() {
    std::unique_lock<std::mutex> lk(m_);
    if (aborted_.load(std::memory_order_acquire)) return;

    const uint64_t my_gen = gen_;
    if (++waiting_ == n_) {
        /* Last one in resets the counter and flips the generation, so a rank that re-enters at
         * once waits on the new generation instead of racing through. */
        waiting_ = 0;
        ++gen_;
        lk.unlock();
        cv_.notify_all();
        return;
    }
    /* A join that never completes means a rank stopped issuing mid-pass (its peers are in a device
     * collective): report it BY NAME and abort instead of hanging the step thread silently. The
     * bound is minutes -- a 1M prefill's join is tens of seconds, and the stall watcher prints at
     * 20 s with the stacks. */
    static constexpr auto kWaitAbort = std::chrono::seconds(600);
    if (!cv_.wait_for(lk, kWaitAbort, [&] { return aborted_.load(std::memory_order_acquire) || gen_ != my_gen; })) {
        std::fprintf(stderr,
                     "radiance: RankBarrier: generation %llu did not complete for %lld s (%d of %d "
                     "arrived): a rank stopped mid-pass -- aborting, the step fails by name (see the "
                     "step stall lines for its stack)\n",
                     (unsigned long long)my_gen, (long long)std::chrono::duration_cast<std::chrono::seconds>(kWaitAbort).count(),
                     waiting_ + 1, n_);
        std::fflush(stderr);
        aborted_.store(true, std::memory_order_release);
        waiting_ = 0;
        ++gen_;
        lk.unlock();
        cv_.notify_all();
    }
}

void RankBarrier::abort() {
    {
        std::lock_guard<std::mutex> lk(m_);
        aborted_.store(true, std::memory_order_release);
        waiting_ = 0;
        ++gen_;
    }
    cv_.notify_all();
}

}  /* namespace rad */
