/* r4d_pfc.h -- qwen-amd lever PFC's switch rule (kept apart so the host emulator tests it: tests/r4d_emu/test_pfc.cpp). */
#pragma once
#include "r4d_chain.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
/* qwen-amd lever PFC (sched lane, 01.12.2026; DIRECTIONS-QWEN-1201 #6, LEVERS QAMD-SCHED-PFC): the PREFILL hc chain's chained
 * launches. The sched lane's own switch `sched_form` (a NEW core switch stacked after the qwen-mem lane's kMemForm: POST 0..255, start
 * env RADIANCE_FN4_SCHED_FORM; SWITCH MAP in qwen-port/QWEN-LANES-BRIEF-1201.md) bit 1. chain_rows is full (A1 64, AVR 128, ATC 256,
 * CRW 0-7), so PFC reads nothing there. Where the row carries `chain` and the launch is wider than kR4dChainWideRows (prefill only:
 * Qwen's decode passes are <= 256 rows), the PF2 read's prologue, down product, split-K reduce, up-mix and codes, the write with the
 * next read's scales (hc_write_ss) and the codes op (hc_codes) launch their r4dchain_ forms: the same bodies between r4d_chain_wait
 * and r4d_chain_done, so a hc launch behind another drops the packet barrier bit (the core: aql.cpp dispatch(), `keep`). Why (GO29 L8
 * stamps, card 2, next/qwen-sched/tools/frzacct.py): 24.7 ms a step of lane-0 launch gaps lie outside the push freeze windows, 10.5 ms
 * of them in the hc chain's pairs (5.6-9.1 us a gap). Read at every launch (a POST between steps turns it on / off); one stderr line at
 * the first use. */
constexpr int kSchedFormPfc = 1;
constexpr int kSchedFormMax = 255;
inline std::atomic<int>& r4d_sched_form() {
    static std::atomic<int> m{[] { const char* e = std::getenv("RADIANCE_FN4_SCHED_FORM");
                                   const int v = e && *e ? std::atoi(e) : 0; return v < 0 || v > kSchedFormMax ? 0 : v; }()};
    return m;
}
inline bool hc_pfc(long long rows) {
#if defined(R4D_PFC_RULE_MUT) && R4D_PFC_RULE_MUT
    const int m = r4d_chain_rows_mask().load(std::memory_order_relaxed);   /* the host test's CONTROL rule: chain_rows bit 64 (A1's) */
    if (!(m & 64) || rows <= kR4dChainWideRows) return false;
#else
    const int m = r4d_sched_form().load(std::memory_order_relaxed);
    if (!(m & kSchedFormPfc) || rows <= kR4dChainWideRows) return false;
#endif
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "radiance: libr4d: lever PFC (fn4 sched_form bit 1): prefill hc launches above %lld rows take their "
                             "chained forms (hc_write_ss, PF2 prologue / down / reduce / up-mix / codes, hc_codes; the same bodies)\n",
                     (long long)kR4dChainWideRows);
    return true;
}
#if defined(R4D_PFC_MUT) && R4D_PFC_MUT
/* PFC's control library only (-DR4D_PFC_MUT=1): the chained codes form also flips the low mantissa bit of its block's first
 * scale, so an engine read whose chained forms ran must answer otherwise (identity DIFFERENT); never in a served build. */
#define R4D_PFC_MUT_SCALE(qs_, srow_) do { if (blockIdx.x == 0 && threadIdx.x == 0) \
    (qs_)[0] = __uint_as_float(__float_as_uint((qs_)[0]) ^ 1u); } while (0)
#else
#define R4D_PFC_MUT_SCALE(qs_, srow_) ((void)0)
#endif
