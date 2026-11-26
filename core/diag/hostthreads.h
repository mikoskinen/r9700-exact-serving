/* hostthreads.h -- tp8 loop D156 (DECODE round 125): the host side of a pass, timed (RADIANCE_PP_PLAY_HOST=S, log only).
 *
 * Why: START 60 (26.11.) read on its own stamps -- after the loadid32 blocks every c16 / c32 cell is LEADER-bound (leader rank 0 working
 * 95-97 %, never waiting on X2; the follower waits on X1 21-28 %), and the leader's c32 decode head pass grows 24.9 -> 33.4 ms with the
 * same kernel time (busy 22.5 / 22.2 ms): its gaps grow 2.4 -> 11.5 ms, 8.2 ms of them at the play-stretch boundaries (the host steps
 * between a tape's stretches) and 3.3 ms inside the stretches; the step thread's collect -> next step shipped grows ~2.5 -> ~6-8 ms
 * a step. The follower's gaps do not grow (5.0 / 4.8 ms). Nothing in the logs says which host work got slower, or whether the leader's
 * threads wait for a CPU: this file says both.
 *
 * Two parts, both only when RADIANCE_PP_PLAY_HOST is set (S seconds a window; 1 = 10 s; unset / 0 = nothing runs, nothing is timed):
 *   - per rank, the host ns of every tape step Ctx::play_pass runs, by kind (pht_add from ctx.cpp), and the passes played;
 *   - a monitor thread that every S s reads /proc/self/task/<tid>/{stat,schedstat,status} for every thread of the process: CPU
 *     time, time waiting on a run queue (schedstat's second field: a runnable thread no CPU took), involuntary switches -- by the
 *     role the thread registered with host_thread_role (rank threads, the step thread, the expert serve threads, the link's
 *     threads, HTTP workers ...; unregistered threads by tid), and the machine's busy share from /proc/stat.
 * Answers and the pass's issue order are unchanged: the timers read the clock around the steps, the monitor reads /proc. */
#pragma once
#include <cstdint>
#include <string>

namespace rad {

/* Step kinds of a played pass (ctx.cpp maps TapeStep kinds onto these). */
enum PhtKind : int {
    kPhtPlay = 0,     /* a recorded stretch submitted (tape_play) */
    kPhtTable,        /* a weight-table refresh */
    kPhtHostJoin,     /* a host op's join wait (waits for the card: not host work) */
    kPhtHostRun,      /* a host op's own launch */
    kPhtRoute,        /* route report */
    kPhtXp,           /* expert prefetch predict / mark / step */
    kPhtXo,           /* in-layer staging (xo stage / split) */
    kPhtKv,           /* kv stage */
    kPhtKinds
};

/* The window in seconds (RADIANCE_PP_PLAY_HOST, read once): 0 = off. */
int pht_window_s();
inline bool pht_on() { return pht_window_s() > 0; }
uint64_t pht_now_ns();

/* Ctx::play_pass: one step's host ns on `rank`'s thread, and one pass's host ns outside the join waits. */
void pht_add(int rank, int kind, uint64_t ns);
void pht_pass(int rank, uint64_t ns);

/* The calling thread's role for the monitor's lines (cheap; callable whether or not the monitor runs). index < 0: none. */
void host_thread_role(const char* role, int index = -1);

/* Starts the monitor thread once when on; `node` names the process in the lines ("leader", "follower", "one process"). */
void pht_start(const char* node);
/* Stops and joins it (idempotent). */
void pht_stop();

/* Tests (runtime_test d156): one /proc/self/task/<tid> reading of the calling thread; false when /proc cannot be read. */
struct PhtThreadSample {
    uint64_t cpu_ticks = 0;   /* utime + stime, clock ticks */
    uint64_t run_ns = 0;      /* schedstat: on a CPU */
    uint64_t wait_ns = 0;     /* schedstat: runnable, waiting for a CPU */
    uint64_t nvcsw = 0;       /* involuntary context switches */
    uint64_t vcsw = 0;
};
bool pht_sample_self(PhtThreadSample* out);
/* Tests: the window forced to `s` seconds (0 = off; -1 = back to the environment's). */
void pht_test_force(int s);
/* Tests: the step counters of `rank` summed so far (count, ns) for `kind`. */
void pht_counts(int rank, int kind, uint64_t* n, uint64_t* ns);
/* Tests: the monitor's last 'host threads' (0) / 'play host' (1) line, empty before the first. */
std::string pht_test_last_line(int which);

}  /* namespace rad */
