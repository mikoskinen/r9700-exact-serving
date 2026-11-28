/* xo_dev.h -- lever XOD's core side (tp8 loop D197, DECODE round 143; DRAFTER NOTE 04:07 28.11.): XO's in-layer staging done by
 * the kernel library's MXF launches instead of the expert prefetch's host serve thread and the SDMA queue.
 *
 * RADIANCE_XO_DEV=1 (read once; needs XO on, RADIANCE_XO_SLOTS >= 1): at xp_open every rank binds its XO mailbox, planned-unit
 * count and done words to the kernel library that exports
 *     extern "C" int r4d_mxf_xod_bind(int device, const void* box, const int32_t* nrec, uint32_t* done)
 * (libr4d with lever XOD: under R4D_MXF_XOD=XB its served MXF launches on a bound card carry XB copy blocks that stage the plan
 * xo_begin wrote and write each job's done word = the plan number), and xo_stage_run then hands no request to the serve thread
 * for it (xo_begin, the splits, xo_mid / xo_end unchanged: they read the done words, a unit whose word does not carry its plan
 * number is read in place, as today). The serve thread keeps serving the next-layer prefetch (XP). A library without the symbol,
 * a refused bind, or the env unset / 0 = today's XO (the serve thread and SDMA).
 */
#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <link.h>

namespace rad {

/* RADIANCE_XO_DEV's value: 1 on; unset, empty or "0" off; anything else off and named (*bad = true). */
inline bool xo_dev_parse(const char* e, bool* bad = nullptr) {
    if (bad) *bad = false;
    if (!e || !*e || (e[0] == '0' && !e[1])) return false;
    if (e[0] == '1' && !e[1]) return true;
    if (bad) *bad = true;
    return false;
}

using XodBindFn = int (*)(int device, const void* box, const int32_t* nrec, uint32_t* done);

/* The first loaded object exporting r4d_mxf_xod_bind (kernel plugins are dlopen'ed RTLD_LOCAL, so each loaded object is
 * reached through its own handle, as fn4_switch's hooks are); `where` gets its path. nullptr when none is loaded. */
inline XodBindFn xod_bind_find(std::string* where = nullptr) {
    std::vector<std::string> paths;
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            if (info->dlpi_name && *info->dlpi_name) static_cast<std::vector<std::string>*>(data)->emplace_back(info->dlpi_name);
            return 0;
        },
        &paths);
    for (const std::string& p : paths) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (!h) continue;
        dlerror();
        void* f = dlsym(h, "r4d_mxf_xod_bind");
        if (f && !dlerror()) {
            if (where) *where = p;
            XodBindFn fn = nullptr;
            static_assert(sizeof fn == sizeof f, "a function pointer is a data pointer here");
            __builtin_memcpy(&fn, &f, sizeof f);
            return fn;
        }
    }
    return nullptr;
}

}  /* namespace rad */
