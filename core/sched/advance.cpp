/* advance.cpp -- issuing an advance. See advance.h. */
#include "advance_impl.h"

#include "device/device.h"

#include <cstdio>
#include <cstdlib>

namespace rad {

/* tp8 loop D196 (DECODE round 143; RADIANCE_ADV_NOSPILL=1, start flag, default off = today's kernel): the advance as adv_row<true>,
 * whose tree branches keep no run-time-indexed table, so the kernel has no private segment. Why (M, mx187-scr's D195 scratch log):
 * today's rad_step_advance needs 544 B a work-item (ADV_TRUNK's dep[65] + at[65], ADV_CTXTREE's at[65]) and ROCr keeps
 * 544 x 32 slots x 64 lanes x 64 CUs = 68 MiB of scratch on every leader card's compute queue for the whole run, outside the budget;
 * every other kernel there needs <= 48 B (6 MiB). Same stores, so the same tokens (rule A); one line at the first advance. */
bool adv_nospill_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ADV_NOSPILL");
        const bool v = e && e[0] == '1' && !e[1];
        if (v)
            std::fprintf(stderr, "radiance: advance: RADIANCE_ADV_NOSPILL=1 -- the step advance without its private segment "
                                 "(no dep[] / at[] tables; same stores; tp8 loop D196)\n");
        else if (e && *e && !(e[0] == '0' && !e[1]))
            std::fprintf(stderr, "radiance: advance: RADIANCE_ADV_NOSPILL=%s is not 0 / 1: today's advance\n", e);
        return v;
    }();
    return on;
}

int step_advance(const AdvanceArgs& a, RadStream s) {
    if (a.n_seq <= 0) return RAD_OK;
    const bool ns = adv_nospill_on();
    /* Host backend streams are queues run by worker threads (device/host.cpp), and device memory
     * is host memory. Drain the stream first so the rows run where the kernel would in stream
     * order; otherwise they can read a sampled token or staged row whose copy is still queued. */
    if (device_is_host()) {
        RAD_TRY(rad_stream_sync(s));
        if (ns)
            for (int i = 0; i < a.n_seq; ++i) adv_row<true>(a, i);
        else
            for (int i = 0; i < a.n_seq; ++i) adv_row(a, i);
        return RAD_OK;
    }
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    return (ns ? rad_step_advance_ns_launch(&a, (void*)s) : rad_step_advance_launch(&a, (void*)s)) == 0 ? RAD_OK : RAD_E_DEVICE;
#else
    (void)s;
    return RAD_E_UNSUPPORTED;
#endif
}

int step_compact(const AdvanceArgs& a, RadStream s) {
    if (a.n_seq <= 0 || a.n_pool <= 0) return RAD_OK;
    if (device_is_host()) {
        RAD_TRY(rad_stream_sync(s));
        const int items = adv_compact_items(a);
        for (int i = 0; i < a.n_seq; ++i)
            for (int w = 0; w < items; ++w) {
                int p = 0, l = 0, h = 0;
                if (adv_compact_item(a, w, &p, &l, &h)) adv_compact(a, i, p, l, h, 0, 1);
            }
        return RAD_OK;
    }
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    return rad_step_compact_launch(&a, (void*)s) == 0 ? RAD_OK : RAD_E_DEVICE;
#else
    (void)s;
    return RAD_E_UNSUPPORTED;
#endif
}

}  /* namespace rad */
