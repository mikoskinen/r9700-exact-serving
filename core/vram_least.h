/* vram_least.h -- tp8 loop D134 (lever PMA's census; RADIANCE_VRAM_LEAST_S=N, 1..600; unset: nothing here runs).
 *
 * The one-process twin of the two-node pipeline's NODE_IDLE VRAM line (core/pp_nodeidle.h, DECODE round 20): every card of this
 * process's ranks, by the driver's counter (dev_vram_used: every process's bytes, as the budget read sees them), sampled at most once
 * a second between steps; a line every N s with the least free a card had over the last N s, and the run's at the loop's end. Why
 * (FINDINGS DECODE NOTE 04:28 26.11.): the pair's leader runs 117-141 MiB from full under AgentX at --gpu-headroom-mib 256 (~1.15 GiB a
 * card taken after the carve settles), but the one-node (tp4) form, which keeps --gpu-headroom-mib 1024 (the F82 rule), prints no
 * serving-time VRAM line: the lowest point it reaches, lever PMA's own quantity there, is unmeasured. Read-only: nothing here allocates
 * or waits; a card whose counter is not readable (the host backend) is named so. */
#pragma once

#include "rad_internal.h"   /* RAD_INFO, RAD_WARN, rad_mono_ns */
#include "device/device.h"  /* dev_vram_used, rad_dev_props */

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace rad {

struct VramLeast {
    int period_s = 0;                    /* 0 = off */
    std::vector<int> devs;
    std::vector<int64_t> totals, wmin, rmin;
    uint64_t sample_ns = 0, line_ns = 0;
    int64_t samples = 0;

    template <class Ranks>
    explicit VramLeast(const Ranks& ranks) {
        const char* v = std::getenv("RADIANCE_VRAM_LEAST_S");
        if (!v || !*v) return;
        const int n = std::atoi(v);
        if (n < 1 || n > 600) {
            RAD_WARN("RADIANCE_VRAM_LEAST_S=%s is not taken (1..600 s): no VRAM least-free line (tp8 loop D134)", v);
            return;
        }
        period_s = n;
        for (const auto& r : ranks) {
            RadDeviceProps pr{};
            devs.push_back(r->device);
            totals.push_back(rad_dev_props(r->device, &pr) >= 0 && pr.vram_bytes > 0 ? pr.vram_bytes : -1);
        }
        wmin.assign(devs.size(), -1);
        rmin.assign(devs.size(), -1);
        line_ns = rad_mono_ns();
        RAD_INFO("VRAM least free (RADIANCE_VRAM_LEAST_S=%d, tp8 loop D134): each card's least free VRAM by the driver's counter, sampled "
                 "at most once a second between steps, a line every %d s and the run's at the end", period_s, period_s);
    }
    ~VramLeast() {
        if (period_s > 0) note(rmin, "the run");
    }
    VramLeast(const VramLeast&) = delete;
    VramLeast& operator=(const VramLeast&) = delete;

    /* between two steps: a sample at most once a second, the window's line at the period */
    void tick() {
        if (period_s <= 0) return;
        const uint64_t now = rad_mono_ns();
        if (now - sample_ns >= 1000000000ull) {
            sample_ns = now;
            ++samples;
            for (size_t i = 0; i < devs.size(); ++i) {
                int64_t used = 0;
                if (totals[i] <= 0 || dev_vram_used(devs[i], &used) != RAD_OK) continue;
                const int64_t fr = totals[i] - used;
                if (wmin[i] < 0 || fr < wmin[i]) wmin[i] = fr;
                if (rmin[i] < 0 || fr < rmin[i]) rmin[i] = fr;
            }
        }
        if (now - line_ns >= (uint64_t)period_s * 1000000000ull) {
            line_ns = now;
            note(wmin, period_s == 60 ? "the last minute" : (std::string("the last ") + std::to_string(period_s) + " s").c_str());
            wmin.assign(devs.size(), -1);
        }
    }
    void note(const std::vector<int64_t>& m, const char* what) const {
        std::string per;
        int read = 0;
        for (size_t i = 0; i < devs.size(); ++i) {
            const int64_t v = i < m.size() ? m[i] : -1;
            per += (i ? ", card " : "card ") + std::to_string(devs[i]) + " " +
                   (v < 0 ? std::string("not readable") : std::to_string(v >> 20) + " MiB");
            read += v >= 0;
        }
        RAD_INFO("VRAM least free (RADIANCE_VRAM_LEAST_S, tp8 loop D134): the least free a card had over %s, by the driver's counter: %s%s",
                 what, per.c_str(), read ? "" : " (no card's counter readable here)");
    }
};

}  /* namespace rad */
