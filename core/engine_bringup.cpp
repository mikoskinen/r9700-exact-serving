/* engine_bringup.cpp -- everything the Engine does once, in order: devices, the container's
 * metadata, the plugins, declare, the placement plan, the weights, the KV pools, the rank threads
 * and the vocabulary. Each numbered section is one component doing its own job.
 *
 * Separate from engine.cpp (the hot step loop), with which it shares only the Engine's fields.
 */
#include "engine_priv.h"
#include "rad_internal.h"
#include "rad_plugin.h"
/* The IQR stored form written on the card (r4d_iqr_relayout.hip), resolved from the loaded
 * kernel plugin. A missing symbol falls back to the host walk. */
using IqrGpuRelayout = int (*)(const void*, void*, int64_t, int64_t, uint32_t, uint32_t, uint32_t,
                               const void*, const void*, int64_t, void*);
#include <dlfcn.h>
#include "engine_hostmem.h"
#include "kvram/kvram.h"
#include "kld.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/shape_driver.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "device/aql.h"          /* tp8 loop D200 (lever CWR): rad::aql::cwsr_settle_sweep */
#include "device/directio.h"
#include "format/radfile.h"
#include "format/rope_override.h"
#include "format/share.h"
#include "format/table_copy.h"
#include "format/table_share.h"
#include "rad_plugin.h"
#include "mem/vram_budget.h"
#include "place/prb_pie.h"   /* tp8 loop P162 (lever RKL) */
#include "kvstream/bringup.h"
#include "kvstream/plan.h"
#include "runtime/arena.h"
#include "runtime/fn4_switch.h"
#include "runtime/kvbind.h"
#include "runtime/xprefetch.h"
#include "sample/gbnf.h"
#include "sched/scheduler.h"
#include "text/token_view.h"
#include "text/tokenizer.h"

#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <set>
#include <functional>
#include <utility>
#include <vector>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <chrono>

namespace rad {

/* P3K (29.11.2026): RADIANCE_HOST_BUDGET_ONLY=1 on the host backend with RADIANCE_HOST_DEVICES -- a start that prices the card budget
 * only (Engine::plan stops after the report; the kernel holes are said, not refused). Never on a card. */
static bool host_budget_only() {
    const char* v = std::getenv("RADIANCE_HOST_BUDGET_ONLY");
    const char* d = std::getenv("RADIANCE_HOST_DEVICES");
    return v && !std::strcmp(v, "1") && d && *d && device_is_host();
}


/* ================================================================== the miss report */
/* What did not resolve, in three classes reported differently:
 *
 *   - A device miss no host kernel stands in for is a hole (Program::device_holes). A request can
 *     land in it, so the engine refuses to start; each gets its own line with the geometry and
 *     refusing constraint.
 *   - A device miss a host kernel stands in for is not a hole: the planner runs the op on the host
 *     with its weights in the container's mapping (how `embed_lookup_q` serves a table too large
 *     for VRAM). An op with no weights has nothing to place, so on a card its host kernel cannot
 *     stand in (paged attention reads a VRAM cache).
 *   - A host miss only removes one placement option and is normal for a GPU library: one line for
 *     all of them.
 *
 * Printed alike, host misses would bury a real device hole in thousands of lines. */
struct MissReport {
    std::vector<std::string> device;   /* one line each; the engine does not start */
    std::string              host;     /* one line, or empty */
    /* Device misses covered by a host kernel (Tier::Mapped weights); informational. */
    std::string              host_only;
    /* A hole is an all-reduce declared on the lossy wire (`exact` 0, from --tp-wire;
     * rad_builder.h). The exact wire may be served at that world size, so the refusal names the
     * flag. */
    bool                     lossy_wire = false;

    bool operator==(const MissReport& o) const {
        return device == o.device && host == o.host && host_only == o.host_only &&
               lossy_wire == o.lossy_wire;
    }
};

/* VRAM audit 26.11. (lever VEF, RADIANCE_VRAM_EXPERTS_FIRST=1, read at each call: set at start): the budget takes its
 * non-lending branch -- experts first, the KV pool one --max-model-len sequence (or RADIANCE_KV_TOKENS) -- because
 * Pools::configure allocates the KV pool whole (core/mem/pools.cpp: kv_.init, never init_elastic, since 79380811), so no
 * idle block of it ever reaches the expert slab. Unset: today's split, where the cache is sized as a lender (elastic minus the
 * expert floor that --host-pool-mib sets). Placement only: which tier an expert's bytes are read from, never what a kernel
 * computes. */
static bool vef_env() {
    const char* v = std::getenv("RADIANCE_VRAM_EXPERTS_FIRST");
    return v && v[0] == '1' && v[1] == 0;
}

/* VRAM audit 26.11. (RADIANCE_KV_TOKENS=N, read at each call: set at start): the KV pool's floor is the pool that pages N tokens
 * (KVManager::pool_mib_for_tokens) instead of one --max-model-len sequence. Under lever VEF that floor IS the pool ("the size
 * asked"); without it the floor only rises or falls with N. N below --max-model-len is allowed: configure_kv then warns that a
 * longer prompt is refused (400), as for any pool shorter than the context limit. Unset / 0 / malformed: --max-model-len. */
static int64_t kv_tokens_env() {
    const char* v = std::getenv("RADIANCE_KV_TOKENS");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    return end && !*end && n >= 1024 && n <= ((long long)1 << 34) ? (int64_t)n : 0;
}

/* VRAM audit 26.11.: the one-sequence floor's slack over the exact pool (kv_one above; read at each call) */
static int64_t kv_one_slack_mib() {
    const char* v = std::getenv("RADIANCE_KV_ONE_SLACK_MIB");
    if (!v || !*v) return 32;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    return end && !*end && n >= 0 && n <= 1024 ? (int64_t)n : 32;
}

/* VRAM audit 26.11. (RADIANCE_VRAM_TRACE=1, log only): every card's free VRAM (the driver's counter) at each bringup milestone,
 * with the change since the last line, so an allocation that comes and goes around the budget's reading (the follower's
 * ~114 MiB 'already held' over the leader's, START 14 mx14-final) is named by where it happens. Unset: nothing. */
static void vram_trace(const char* where) {
    static const bool on = [] {
        const char* v = std::getenv("RADIANCE_VRAM_TRACE");
        return v && v[0] == '1' && v[1] == 0;
    }();
    if (!on) return;
    static std::vector<int64_t> last;
    const int n = rad_dev_count();
    if ((int)last.size() < n) last.resize((size_t)n, -1);
    std::string s;
    for (int d = 0; d < n; ++d) {
        RadDeviceProps p{};
        if (rad_dev_props(d, &p) < 0) continue;
        const int64_t mib = p.vram_free >> 20;
        s += fmt("%scard %d %lld MiB free", s.empty() ? "" : ", ", d, (long long)mib);
        if (last[(size_t)d] >= 0) s += fmt(" (%+lld)", (long long)(mib - last[(size_t)d]));
        last[(size_t)d] = mib;
    }
    RAD_INFO("VRAM trace (RADIANCE_VRAM_TRACE): %s: %s", where, s.c_str());
}

/* tp8 loop D133 (lever PCT): the prefix cache's entry in tokens as PrefixCache::configure takes RADIANCE_PREFIX_ENTRY_TOKENS (lever
 * PCE, tp8 loop D110: a multiple of the cached groups' lcm above it, at most 4096), else `lcm` -- what one host-tier slot holds, so the
 * VRAM budget's copy staging is sized by the entry the tier will move (core/mem/prefix.cpp at its start). `lcm` here is every paged
 * group's (a multiple of the cached groups'), so an entry is rounded UP to a multiple of it: an upper bound, never short. */
static int64_t pce_entry_tokens(int64_t lcm) {
    const char* e = std::getenv("RADIANCE_PREFIX_ENTRY_TOKENS");
    if (!e || !*e || lcm <= 0) return lcm;
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (!end || *end || v <= lcm || v > 4096) return lcm;
    return ((int64_t)v + lcm - 1) / lcm * lcm;
}

/* The kernels --attn-prefill-fp8 reached: the resolved rows, in any band and domain, that
 * constrain `prefill_fp8`. An exact kernel ignores the parameter and states no constraint on it. */
static std::vector<std::string> prefill_fp8_rows(const Program& p) {
    std::vector<std::string> names;
    for (const OpInfo& op : p.ops)
        for (const Band& band : op.bands)
            for (const Resolved& r : band.dom) {
                if (!r || !r.row->info) continue;
                const RadKernelInfo* k = r.row->info;
                bool takes = false;
                for (int c = 0; c < k->n_constraints; ++c)
                    if (k->constraints[c].key && !std::strcmp(k->constraints[c].key, "prefill_fp8"))
                        takes = true;
                if (takes && std::find(names.begin(), names.end(), k->name) == names.end())
                    names.push_back(k->name);
            }
    return names;
}

static MissReport miss_report(const Program& p, bool host_backend) {
    MissReport r;
    std::vector<std::string>              host_ops;    /* in first-seen order */
    std::map<std::string, std::string>    host_spans;  /* op -> "M <= 64, M in (64, 512]" */

    const std::vector<const Program::Miss*> holes = p.device_holes(host_backend);
    std::set<std::pair<int32_t, std::string>> no_host;   /* (instance, band) with no host kernel */
    for (const Program::Miss& m : p.misses)
        if (m.domain == RAD_DOMAIN_HOST) no_host.emplace(m.index, m.span);
    for (const Program::Miss* m : holes) {
        long long exact = 1;
        if (m->index > 0 && (size_t)m->index < p.ops.size() &&
            p.ops[(size_t)m->index].base.get_i("exact", &exact) && exact == 0)
            r.lossy_wire = true;
        r.device.push_back(m->line());
        if (!no_host.count(std::make_pair(m->index, m->span)))
            r.device.back() += " (its host kernel cannot stand in: the op has no weights for "
                               "the planner to place on the host)";
    }

    std::vector<std::string> host_only_ops;
    for (const Program::Miss& m : p.misses) {
        if (m.domain != RAD_DOMAIN_HOST) {
            if (std::find(holes.begin(), holes.end(), &m) == holes.end() &&
                std::find(host_only_ops.begin(), host_only_ops.end(), m.op) ==
                    host_only_ops.end()) host_only_ops.push_back(m.op);
            continue;
        }
        auto it = host_spans.find(m.op);
        if (it == host_spans.end()) {
            host_ops.push_back(m.op);
            host_spans.emplace(m.op, m.span);
        } else if (it->second.find(m.span) == std::string::npos) {
            it->second += ", " + m.span;
        }
    }
    if (!host_only_ops.empty()) {
        std::string names;
        for (size_t i = 0; i < host_only_ops.size(); ++i)
            names += (i ? ", " : "") + host_only_ops[i];
        r.host_only = fmt("host-only ops: %s resolved a host kernel and no device one, so the "
                          "planner places %s arithmetic on the host and its weights in the "
                          "container's mapping. Not a hole.",
                          names.c_str(), host_only_ops.size() == 1 ? "that op's" : "those ops'");
    }
    if (host_ops.empty()) return r;

    /* Op names, not bands (--debug-graph has those), up to 16. Whole-model host execution needs
     * every op covered, so the names are actionable; past 16 the list stops being useful. */
    std::string names;
    const size_t k_named = 16;
    for (size_t i = 0; i < host_ops.size() && i < k_named; ++i)
        names += (i ? ", " : "") + host_ops[i];
    if (host_ops.size() > k_named)
        names += fmt(", and %zu more", host_ops.size() - k_named);

    r.host = fmt("host-site execution: %zu of %zu declared ops have no host kernel (%s). Their "
                 "weights may still be tiered to host or SSD -- only the arithmetic is pinned to "
                 "the device. --debug-graph lists the bands.",
                 host_ops.size(), p.ops.size() - 1, names.c_str());
    return r;
}

/* ================================================================== 1. devices */
/* Choose the devices. An integrated GPU appears as its own HIP device with system RAM as VRAM, and
 * a rank placed on one runs slowly and wrongly. So the engine uses the discrete cards if any
 * (integrated only on an APU-only machine), restricted to the first one's arch, and reports only
 * what it skipped. ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES control what the runtime exposes.
 *
 * `names` receives every device's product name by index ("" if unreadable), for
 * Engine::identify_devices, so the properties are read only once. */
static int usable_devices(std::vector<int>* out, std::string* inventory, std::string* note,
                          std::vector<std::string>* names) {
    const int n = rad_dev_count();
    if (n <= 0) return RAD_E_DEVICE;
    names->assign((size_t)n, std::string());

    struct D { int i; std::string arch; bool igpu; };
    std::vector<D> all;
    bool any_discrete = false;
    std::string inv;
    for (int i = 0; i < n; ++i) {
        RadDeviceProps p{};
        if (rad_dev_props(i, &p) < 0) continue;
        (*names)[(size_t)i] = p.name;
        const bool igpu = dev_integrated(i);
        inv += fmt("%s%d:%s%s", i ? " " : "", i, p.arch, igpu ? "(integrated)" : "");
        all.push_back({ i, p.arch, igpu });
        any_discrete |= !igpu;
    }

    std::string want;              /* the first taken device's arch; all ranks must match */
    std::string use, skip;
    for (const D& d : all) {
        const bool take = (!any_discrete || !d.igpu) && (want.empty() || want == d.arch);
        if (take && want.empty()) want = d.arch;
        std::string& into = take ? use : skip;
        into += fmt("%s%d:%s", into.empty() ? "" : " ", d.i, d.arch.c_str());
        if (take) out->push_back(d.i);
    }
    *inventory = fmt("%s backend, %d device(s) [%s]", device_backend_name(), n, inv.c_str());

    /* The backend already printed the inventory (core/device/dispatch.cpp); note only devices
     * skipped by the filter. */
    *note = skip.empty()
          ? std::string()
          : fmt("using %zu of %d [%s], ignoring [%s]: integrated graphics beside a discrete card, "
                "or a different architecture from the first card used, and a rank placed on one "
                "runs slowly and wrongly. ROCR_VISIBLE_DEVICES chooses the devices explicitly",
                out->size(), n, use.c_str(), skip.c_str());
    return out->empty() ? RAD_E_DEVICE : RAD_OK;
}

/* A /proc/meminfo field ("MemTotal", "MemAvailable") in bytes, or -1 when absent. */
static int64_t meminfo_bytes(const char* key) {
    std::ifstream f("/proc/meminfo");
    const std::string want = std::string(key) + ": %lld kB";
    std::string line;
    long long kb = 0;
    while (std::getline(f, line))
        if (std::sscanf(line.c_str(), want.c_str(), &kb) == 1) return (int64_t)kb * 1024;
    return -1;
}

/* The amdgpu driver's cap on the memory every process together pins: RAM less 1/64 and 1.5 GiB
 * (half of RAM less 1/64 below 3 GiB), unless amdgpu.no_system_mem_limit lifts it;
 * ttm.pages_limit does not apply. -1 when lifted (`*lifted` set) or MemTotal is unreadable. */
static int64_t amdgpu_pin_cap(bool* lifted) {
    {
        std::ifstream f("/sys/module/amdgpu/parameters/no_system_mem_limit");
        std::string v;
        *lifted = (f >> v) && (v == "Y" || v == "1");
    }
    const int64_t total = meminfo_bytes("MemTotal");
    if (*lifted || total <= 0) return -1;
    const int64_t reserve = (int64_t)3 << 29;
    const int64_t cap = total - (total >> 6);
    return cap < 2 * reserve ? cap >> 1 : cap - reserve;
}

/* Explain a refused pool allocation from the machine's current state.
 *
 * A card pool refused after the budget was measured (once, before any rank allocates) usually
 * lost the memory to another process. A host pool is pinned, once per rank, and counts against
 * amdgpu_pin_cap. */
static void report_pool_refusal(int rank, int device, const Pools& pools, const Config& cfg) {
    bool card = false, host = false;
    for (const Shortfall& f : pools.shortfalls()) (f.pool == "host_pool" ? host : card) = true;
    if (card) {
        RadDeviceProps p{};
        if (rad_dev_props(device, &p) == RAD_OK)
            RAD_ERR("card %d has %s of %s free now. Its budget was measured before any rank "
                    "allocated, so memory gone since then is another process's; rocm-smi "
                    "--showpids names it", device, humanb(p.vram_free).c_str(),
                    humanb(p.vram_bytes).c_str());
    }
    if (host) {
        int64_t pinned = 0, mapped = 0;
        rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
        rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
        const int64_t avail = meminfo_bytes("MemAvailable");
        bool lifted = false;
        const int64_t cap = amdgpu_pin_cap(&lifted);
        /* With room under both limits the refusal is not about size; do not advise shrinking. */
        const int64_t pool = cfg.host_pool_total_mib() * 1024 * 1024;
        std::string tables, advice = "Lower --host-pool-mib";
        if (cfg.embedding_host_mib) {
            tables += fmt(" and the token embedding's %lld MiB", (long long)cfg.embedding_host_mib);
            advice += ", keep the embedding on the card with --embedding-placement vram";
        }
        if (cfg.tower_host_mib) {
            tables += fmt(" and the encoder towers' %lld MiB", (long long)cfg.tower_host_mib);
            advice += ", keep the encoder towers on the card with --vision-tower-placement vram";
        }
        const int64_t want = (int64_t)cfg.tp * pool + pinned + mapped;
        const bool fits = avail >= 0 && want <= avail && (lifted || (cap > 0 && want <= cap));
        RAD_ERR("host: --host-pool-mib %lld%s is pinned once per rank, so %d rank(s) pin %s; this "
                "process had taken %s of pinned host memory before rank %d's pool. The amdgpu "
                "driver caps what every process together pins at %s, and %s of RAM is available. %s",
                (long long)cfg.host_pool_mib, tables.c_str(), cfg.tp, humanb((int64_t)cfg.tp * pool).c_str(),
                humanb(pinned + mapped).c_str(), rank,
                lifted    ? "no limit (amdgpu.no_system_mem_limit)"
                : cap > 0 ? fmt("%s (RAM less 1/64 and 1.5 GiB)", humanb(cap).c_str()).c_str()
                          : "an unknown limit (MemTotal unreadable)",
                avail >= 0 ? humanb(avail).c_str() : "an unknown amount",
                fits ? "The pools fit under both, so the refusal is not one of size; the reason "
                       "the device gave is above"
                     : advice.c_str());
    }
}

/* ------------------------------------------------------------------ locked host memory */
/* The margin (--host-headroom-mib, Engine::host_headroom_bytes): host memory left free beside a
 * table locked whole -- the process's unpooled allocations, the load's staging windows, and the
 * page cache holding the container's hot pages. Without it the kernel reclaims the files the
 * engine reads, then the OOM killer runs. It is dead RAM by design; a host that can reclaim
 * cheaply trades it for pool, cache or slots. */

/* Every level of every memory cgroup the process is in, leaf first: `visit(dir, room)` until it
 * returns false (cgroup_levels). /proc/self/cgroup reads "0::/path" on v2 and "N:memory:/path"
 * (or a comma list naming memory) on v1; each level up to the visible root is a limit of its
 * own. */
static void memory_cgroups(const std::function<bool(const std::string&, int64_t)>& visit) {
    std::ifstream f("/proc/self/cgroup");
    std::string line;
    bool go = true;
    while (go && std::getline(f, line)) {
        const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        std::string path = line.substr(b + 1);
        const bool v2 = ctrl.empty();
        bool memory = v2;
        for (size_t i = 0; !memory && i < ctrl.size();) {
            const size_t j = std::min(ctrl.find(',', i), ctrl.size());
            memory = ctrl.compare(i, j - i, "memory") == 0;
            i = j + 1;
        }
        if (!memory) continue;
        const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        cgroup_levels(root, path, v2, [&](const std::string& dir, int64_t room) {
            return go = visit(dir, room);
        });
    }
}

/* See engine_hostmem.h. */
bool lockable_room(int64_t need, int64_t still, int64_t margin, bool mlocks,
                   std::string* why) {
    long long locked_kb = 0;
    unsigned long long caps = 0;
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            (void)std::sscanf(line.c_str(), "VmLck: %lld", &locked_kb);
            (void)std::sscanf(line.c_str(), "CapEff: %llx", &caps);
        }
    }
    struct rlimit rl {};
    if (mlocks && !((caps >> 14) & 1) && ::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 &&
        rl.rlim_cur != RLIM_INFINITY && (int64_t)rl.rlim_cur < locked_kb * 1024 + need) {
        *why = fmt("RLIMIT_MEMLOCK allows %s locked and the copy locks %s (Docker: --ulimit "
                   "memlock=-1; systemd: LimitMEMLOCK=infinity)", humanb((int64_t)rl.rlim_cur).c_str(),
                   humanb(need).c_str());
        return false;
    }
    if (const int64_t avail = meminfo_bytes("MemAvailable");
        avail >= 0 && avail - still - margin < need) {
        *why = fmt("%s of memory is available, %s more is still to be allocated (the pinned host "
                   "pools, the prefix cache's host tier, the checkpoint slots and the host "
                   "activation arenas), and this wants %s with %s to spare "
                   "(--host-headroom-mib)",
                   humanb(avail).c_str(), humanb(still).c_str(), humanb(need).c_str(),
                   humanb(margin).c_str());
        return false;
    }
    bool fits = true;
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin >= need) return true;
        *why = fmt("the memory cgroup at %s leaves %s, %s more is still to be allocated, "
                   "and this wants %s with %s to spare (--host-headroom-mib)", dir.c_str(),
                   humanb(room).c_str(), humanb(still).c_str(), humanb(need).c_str(),
                   humanb(margin).c_str());
        fits = false;
        return false;
    });
    return fits;
}

/* The most lockable_room(need, still, margin, false) admits, and in `limit` the bound that
 * decides it. INT64_MAX when no limit can be read. */
static int64_t lockable_bytes(int64_t still, int64_t margin, std::string* limit) {
    int64_t most = INT64_MAX;
    *limit = "no readable memory limit";
    if (const int64_t avail = meminfo_bytes("MemAvailable"); avail >= 0) {
        most = avail - still - margin;
        *limit = fmt("%s of memory available, less %s still to be allocated and %s to spare",
                     humanb(avail).c_str(), humanb(still).c_str(), humanb(margin).c_str());
    }
    memory_cgroups([&](const std::string& dir, int64_t room) {
        if (room - still - margin < most) {
            most = room - still - margin;
            *limit = fmt("the memory cgroup at %s, which leaves %s, less %s still to be allocated "
                         "and %s to spare", dir.c_str(), humanb(room).c_str(),
                         humanb(still).c_str(), humanb(margin).c_str());
        }
        return true;
    });
    return std::max<int64_t>(most, 0);
}

/* The copy is table_copy_make's (core/format/table_copy.h), or for a card, table_copy_fill into
 * pinned memory every card maps (rad_dev_alloc RAD_MEM_HOST_MAPPED, locked in pieces). With
 * --ngram-placement ram=DIR the pinned memory is a file in DIR mapped shared (core/format/
 * table_share.h): this engine fills it or, if another engine did, checks samples of it against the
 * container, and pins it either way. Only a table of kTableShareMin or more is shared: the gather's
 * scale is an n-gram weight too, since it moves with the table between gather sites, and as a file
 * its two bytes would cost the 2 MiB header and a 2 MiB page. One copy per container address,
 * shared by every rank; freed in ~Engine. */
int Engine::copy_table(const uint8_t* src, int64_t n, int64_t foff, bool card, void** out,
                       std::string* why) {
    for (const auto& c : table_copy_of_)
        if (c.first == src) { *out = c.second; return RAD_OK; }
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    void* base = nullptr;
    if (card && !cfg_.ngram_share_dir.empty() && n >= kTableShareMin) {
        const std::string id = table_share_id(file_->path(), foff, n);
        if (id.empty()) {
            *why = fmt("the container %s cannot be stat'ed, which names the shared table",
                       file_->path());
            return RAD_E_IO;
        }
        TableShare s;
        int rc = table_share_open(cfg_.ngram_share_dir, id, n, &s, why);
        if (rc != RAD_OK) return rc;
        base = rad_dev_map_file(s.fd, kTableShareHeader, n);
        if (!base) {
            *why = fmt("pinning %s of %s: %s", humanb(n).c_str(), s.path.c_str(),
                       rad_dev_last_error());
            table_share_close(&s);
            return RAD_E_NOMEM;
        }
        if (s.filler) {
            /* tp8 loop D159 (lever NTO, RADIANCE_NGRAM_ORPHAN=2): what a suspect file held, before
             * it is filled again. */
            if (s.suspect && table_share_orphan_mode() >= 2) {
                int64_t pg = 0, f0 = -1, f1 = -1, nb = 0;
                std::string dwhy;
                const auto d0 = std::chrono::steady_clock::now();
                const int drc = table_copy_diff(*file_, n, foff, static_cast<const uint8_t*>(base),
                                                &pg, &f0, &f1, &nb, &dwhy);
                const double ds = std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - d0).count();
                if (drc != RAD_OK)
                    RAD_WARN("lever NTO (RADIANCE_NGRAM_ORPHAN=2, tp8 loop D159): comparing the "
                             "suspect %s with the container failed (%s); filled again anyway",
                             s.path.c_str(), dwhy.c_str());
                else
                    RAD_INFO("lever NTO (RADIANCE_NGRAM_ORPHAN=2, tp8 loop D159): the suspect %s "
                             "held %lld of %lld pages of 4 KiB that differ from the container "
                             "(%lld bytes; first at +%lld, last at +%lld), compared in %.1f s",
                             s.path.c_str(), (long long)pg, (long long)((n + 4095) / 4096),
                             (long long)nb, (long long)f0, (long long)f1, ds);
            }
            rc = table_copy_fill(*file_, src, n, foff, static_cast<uint8_t*>(base), why);
            if (rc == RAD_OK) rc = table_share_mark_ready(&s, n, id, why);
        } else {
            rc = table_copy_check(src, n, static_cast<const uint8_t*>(base), why);
            if (rc != RAD_OK)
                *why = fmt("the shared file %s does not match the container (%s)", s.path.c_str(),
                           why->c_str());
        }
        if (rc != RAD_OK) {
            rad_dev_free(base, RAD_MEM_HOST_MAPPED);
            table_share_close(&s);
            return rc;
        }
        card_copies_.push_back(base);
        table_shares_.push_back(s);
        RAD_INFO("placement: n-gram table in pinned memory the cards read, %s in shared file %s, "
                 "%s in %.1f s", humanb(n).c_str(), s.path.c_str(),
                 !s.filler ? "reused (probes match)"
                 : !s.suspect ? "filled"
                 : s.suspect_why == 1
                     ? "filled again (lever NTO, RADIANCE_NGRAM_ORPHAN, tp8 loop D159: it was "
                       "left ready by an engine that never closed it -- no live engine held it)"
                     : "filled again (lever NTO, RADIANCE_NGRAM_ORPHAN, tp8 loop D159: a "
                       "holder's fatal exit had marked it suspect)",
                 since());
    } else if (card) {
        base = rad_dev_alloc(n, RAD_MEM_HOST_MAPPED);
        if (!base) {
            *why = fmt("pinning %s: %s", humanb(n).c_str(), rad_dev_last_error());
            return RAD_E_NOMEM;
        }
        const int rc = table_copy_fill(*file_, src, n, foff, static_cast<uint8_t*>(base), why);
        if (rc != RAD_OK) {
            rad_dev_free(base, RAD_MEM_HOST_MAPPED);
            return rc;
        }
        card_copies_.push_back(base);
        RAD_INFO("placement: n-gram table copied into pinned memory the cards read, %s in %.1f s",
                 humanb(n).c_str(), since());
    } else {
        TableCopy tc;
        const int rc = table_copy_make(*file_, src, n, foff, &tc, why);
        if (rc != RAD_OK) return rc;
        table_copies_.push_back(tc);
        base = tc.base;
        RAD_INFO("placement: n-gram table copied into locked memory, %s in %.1f s",
                 humanb(n).c_str(), since());
    }
    table_copy_of_.push_back({ src, base });
    *out = base;
    return RAD_OK;
}

/* --ngram-placement disk=DIR: the container's [src, src + n) at file offset `foff` read from its own
 * file, DIR/ngram-<id>.bin (the table's bytes and nothing else, the id table_share_id's: the
 * container's path, size and mtime and the table's place in it). The first start fills it from the
 * container through a temporary name and renames it, so a file under the real name is complete; a
 * later start checks samples of it against the container. Mapped read-only in place of the
 * container's range, which is all the disk gather needs: it finds the file behind the mapping and
 * reads it directly (libavx avx_ngram.cpp, table_file). */
int Engine::table_file_map(const uint8_t* src, int64_t n, int64_t foff, void** out,
                           std::string* why) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::string id = table_share_id(file_->path(), foff, n);
    if (id.empty()) {
        *why = fmt("the container %s cannot be stat'ed, which names the table's file", file_->path());
        return RAD_E_IO;
    }
    const std::string& dir = cfg_.ngram_disk_dir;
    const std::string path = dir + (dir.back() == '/' ? "" : "/") + "ngram-" + id + ".bin";
    TableCopy c;
    bool filled = false;
    const int rc = table_file_open(*file_, src, n, foff, path, &c, &filled, why);
    if (rc != RAD_OK) return rc;
    table_files_.push_back(c);
    RAD_INFO("placement: n-gram table read from %s (%s%s, %.1f s)", path.c_str(), humanb(n).c_str(),
             filled ? ", filled from the container" : "",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    *out = c.base;
    return RAD_OK;
}

/* When --ngram-placement auto chose a pinned copy for a card and it could not be made, move the
 * gather to the host. Every rank's n-gram weights take the host site, in both the WeightInfo
 * Ctx::init reads and the plan, so the gather and its scale move together; a copy already
 * published is host memory the host gather can read. False when no host kernel gathers the
 * table. */
bool Engine::ngram_gather_to_host() {
    for (auto& r : ranks_) {
        WeightFootprint f;
        weight_footprint(r->program, &f, TablePlacement::Vram, TablePlacement::Disk,
                         device_is_host(), file_ != nullptr);
        if (!f.ngram_host) return false;
    }
    for (auto& r : ranks_)
        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            if (!is_ngram_table(r->program, (rad_weight)i)) continue;
            r->program.weights[i].site = Site::Host;
            if (i < r->plan.weight.size()) r->plan.weight[i].site = Site::Host;
        }
    return true;
}

/* Resolve the lookup-table placements (--embedding-placement, --vision-tower-placement,
 * --ngram-placement) once for every rank before the card is split, into Config for the planner
 * and the load phase.
 *
 * Embedding: Ram (default) pins it in its own host memory beside --host-pool-mib
 * (Config::embedding_host_mib); the card reads its M rows per step over the link, freeing VRAM for
 * KV and experts. If impossible (an output head tied to the table reads it whole every step, or
 * the host lacks memory) the default falls back to the card with a reason, while an explicit `ram`
 * stops the server. There is no disk tier: the lookup writes device-domain activations.
 *
 * Encoder towers: Vram by default; Ram pins them beside the pool (Config::tower_host_mib), read
 * over the link once per image.
 *
 * N-gram table: Vram where a device kernel gathers it and it fits; Ram as a copy (pinned for the
 * device kernel, or locked for the host gather); Disk in the container, read by the host gather.
 * Each tier is refused where no kernel reads it. Auto takes the first that fits, in that order.
 * The card test: the fixed weights plus a KV pool for one --max-model-len sequence (`kv_floor`).
 * The RAM test: lockable_room after the pools still to be allocated. */
int Engine::resolve_table_placement(const std::vector<VramFacts>& facts,
                                    const std::vector<int64_t>& emb_bytes,
                                    const std::vector<WeightFootprint>& wfs, int64_t kv_floor,
                                    int64_t ngram_bytes, bool ngram_device, bool ngram_host,
                                    int64_t host_late) {
    const int64_t MiB = (int64_t)1 << 20;
    int64_t emb_max = 0;
    for (int64_t b : emb_bytes) emb_max = std::max(emb_max, b);

    TablePlacement emb = cfg_.embedding_placement;
    const bool emb_asked = cfg_.embedding_placement_given;
    std::string emb_why;
    /* Host memory the table would pin (each rank its shard) after the pools and the prefix cache's
     * host tier still to be allocated; no memlock check, since card-read pins are not charged. */
    const int64_t emb_pin = (int64_t)cfg_.tp * align_up(emb_max, (int64_t)MiB);
    const int64_t pools_still = (int64_t)cfg_.tp * cfg_.host_pool_mib * MiB +
                                cfg_.prefix_cache_mib * MiB + host_late;
    std::string emb_room_why;
    auto emb_room = [&]() {
        return lockable_room(emb_pin, pools_still, host_headroom_bytes(), false, &emb_room_why);
    };
    if (emb_max == 0) {
        if (emb == TablePlacement::Ram && emb_asked) {
            RAD_ERR("--embedding-placement ram: this model has no token embedding table that only "
                    "embed_lookup reads. An output head tied to the table reads it too, and would "
                    "stream it over the link every step.");
            return RAD_E_INVAL;
        }
        emb = TablePlacement::Vram;
        emb_why = "no table only embed_lookup reads (an output head tied to it reads it too, "
                  "whole, every step)";
    } else if (emb == TablePlacement::Ram) {
        if (!emb_room()) {
            if (emb_asked) {
                RAD_ERR("--embedding-placement ram: the token embedding (%s a rank, pinned on "
                        "every rank) cannot be held in host memory: %s. Use vram.",
                        humanb(emb_max).c_str(), emb_room_why.c_str());
                return RAD_E_NOMEM;
            }
            emb = TablePlacement::Vram;
            emb_why = "the host cannot pin it: " + emb_room_why;
        } else {
            emb_why = emb_asked ? "as asked"
                                : "pinned in host memory and read over the link in place, so its "
                                  "VRAM goes to the KV cache and the experts";
        }
    } else {
        emb_why = "as asked";
    }
    cfg_.embedding_resolved = emb;
    cfg_.embedding_host_mib = emb == TablePlacement::Ram ? align_up(emb_max, MiB) / MiB : 0;

    /* Encoder towers: on the card unless ram was named; then pinned or the server stops. Every rank
     * pins a whole tower (encoders are not sharded). Decided before the n-gram table, whose tests
     * need the final statics and the pools still to be allocated. A rank's tower bytes leave out
     * the lookup tables the embedding pins (tower_pin_bytes); the pin, the card test below and
     * the split in Engine::plan all read that figure. */
    std::vector<int64_t> tower_bytes;
    for (const WeightFootprint& wf : wfs) tower_bytes.push_back(tower_pin_bytes(wf, emb));
    int64_t tower_max = 0;
    for (int64_t b : tower_bytes) tower_max = std::max(tower_max, b);
    const TablePlacement tw = cfg_.tower_placement;
    if (tw == TablePlacement::Ram) {
        if (tower_max == 0) {
            if (cfg_.mm_max_patches == 0)
                RAD_ERR("--vision-tower-placement ram: --mm-max-patches 0 asked for no media, so "
                        "this server declares no encoder tower to place");
            else
                RAD_ERR("--vision-tower-placement ram: this model has no encoder tower (no weight "
                        "its architecture reads once per request)");
            return RAD_E_INVAL;
        }
        std::string why;
        const int64_t pin = (int64_t)cfg_.tp * align_up(tower_max, (int64_t)MiB);
        if (!lockable_room(pin, pools_still + (int64_t)cfg_.tp * cfg_.embedding_host_mib * MiB,
                           host_headroom_bytes(), false, &why)) {
            RAD_ERR("--vision-tower-placement ram: the encoder towers (%s a rank, pinned on every "
                    "rank) cannot be held in host memory: %s. Use vram.", humanb(tower_max).c_str(),
                    why.c_str());
            return RAD_E_NOMEM;
        }
    }
    cfg_.tower_resolved = tw;
    cfg_.tower_host_mib = tw == TablePlacement::Ram ? align_up(tower_max, MiB) / MiB : 0;

    TablePlacement ng = cfg_.ngram_placement;
    std::string ng_why;
    /* The fastest tier with room: the card (every rank holds the whole table), then a RAM copy,
     * then the container. */
    const int64_t still = (int64_t)cfg_.tp * cfg_.host_pool_total_mib() * MiB +
                          cfg_.prefix_cache_mib * MiB + host_late;
    int64_t need = align_up(ngram_bytes, (int64_t)2 << 20);
    const char* copy = ngram_device ? "a pinned copy the card reads" : "a locked copy";
    /* ram=DIR: the copy is a file other engines map too. One already complete costs this engine
     * no host memory for the table; a weight under kTableShareMin beside it (the scale) is a
     * private copy either way. */
    std::string share_note;
    if (!cfg_.ngram_share_dir.empty() && ngram_bytes > 0) {
        if (!ngram_device) {
            RAD_ERR("--ngram-placement ram=%s: only the pinned copy a card reads is shared, and no "
                    "loaded kernel plugin reads an n-gram table on a card (embed_lookup_q has host "
                    "kernels only), so the host gather would read a private locked copy. Use ram "
                    "or disk.", cfg_.ngram_share_dir.c_str());
            return RAD_E_INVAL;
        }
        share_note = fmt("a file in %s that other engines share", cfg_.ngram_share_dir.c_str());
        if (file_ && !ranks_.empty()) {
            const Program& prog = ranks_.front()->program;
            for (size_t i = 1; i < prog.weights.size(); ++i) {
                const WeightInfo& w = prog.weights[i];
                if (!is_ngram_table(prog, (rad_weight)i) || w.n_sel < 1) continue;
                const RadFileEntry* e = file_->find(w.source);
                if (!e) continue;
                const RadFilePlane& p0 = file_->plane(*e, w.sel[0]);
                if ((int64_t)p0.bytes < kTableShareMin) continue;
                const std::string id =
                    table_share_id(file_->path(), (int64_t)p0.offset, (int64_t)p0.bytes);
                if (table_share_is_ready(cfg_.ngram_share_dir, id, (int64_t)p0.bytes)) {
                    need = align_up(std::max<int64_t>(ngram_bytes - (int64_t)p0.bytes, 0),
                                    (int64_t)2 << 20);
                    share_note = fmt("a complete shared file in %s already holds it, which "
                                     "takes no memory of this engine's own for the table",
                                     cfg_.ngram_share_dir.c_str());
                }
                break;
            }
        }
    }
    auto card_holds = [&](std::string* why) {
        std::vector<VramFacts> with = facts;
        int64_t fixed = 0;
        for (size_t i = 0; i < with.size(); ++i) {
            VramFacts& f = with[i];
            f.statics += ngram_bytes;
            if (emb == TablePlacement::Ram) f.statics -= emb_bytes[i];
            if (tw == TablePlacement::Ram) f.statics -= tower_bytes[i];
            fixed = std::max(fixed, f.statics);
        }
        /* Use `fixed`, not the trial's statics: the split clamps those to the card and would
         * stream every expert, so the trial alone cannot report a misfit. */
        VramBudget tb;
        const int st = vram_budget_trial(cfg_, with, &tb);
        const bool over = st == RAD_OK && fixed >= tb.claimable;
        /* The experts must keep a tier: when the cache lends, those the host pool cannot hold
         * have only the card. */
        const bool starved = st == RAD_OK && tb.lends && tb.expert_ceiling > 0 &&
                             tb.experts < tb.expert_floor;
        if (st == RAD_OK && !over && !starved && tb.kv >= kv_floor)
            return true;
        if (st != RAD_OK)
            *why = "the card cannot hold the other weights with it";
        else if (over)
            *why = fmt("with it the fixed weights want %s of a card that has %s to give",
                       humanb(fixed).c_str(), humanb(tb.claimable).c_str());
        else if (starved)
            *why = fmt("with it on the card the experts get %s, short of the %s the pinned host "
                       "pool cannot hold", humanb(tb.experts).c_str(),
                       humanb(tb.expert_floor).c_str());
        else
            *why = fmt("with it on the card the KV pool is %s, short of the %s one "
                       "--max-model-len sequence needs", humanb(tb.kv).c_str(),
                       humanb(kv_floor).c_str());
        return false;
    };
    if (ngram_bytes == 0) {
        if (ng != TablePlacement::Auto)
            RAD_WARN("--ngram-placement %s: this model has no n-gram table, so there is nothing to "
                     "place", table_placement_name(ng));
        ng = TablePlacement::Disk;
    } else if (ng == TablePlacement::Vram) {
        std::string why;
        if (!ngram_device) {
            RAD_ERR("--ngram-placement vram: no loaded kernel plugin reads an n-gram table on a "
                    "card (embed_lookup_q has host kernels only), so it is read from host memory "
                    "or the container: ram or disk");
            return RAD_E_INVAL;
        }
        if (!card_holds(&why)) {
            RAD_ERR("--ngram-placement vram: the n-gram table (%s, all of it on every card) does "
                    "not fit: %s. Use ram, disk or auto.", humanb(ngram_bytes).c_str(),
                    why.c_str());
            return RAD_E_NOMEM;
        }
        ng_why = "as asked";
    } else if (ng == TablePlacement::Disk) {
        if (!ngram_host) {
            RAD_ERR("--ngram-placement disk: no loaded kernel plugin gathers an n-gram table on "
                    "the host, which is what reads it from the container. Use vram, ram or auto.");
            return RAD_E_INVAL;
        }
        ng_why = "as asked";
    } else {
        std::string card_why, ram_why;
        const bool card = ng == TablePlacement::Auto && ngram_device && card_holds(&card_why);
        const bool room =
            !card && lockable_room(need, still, host_headroom_bytes(), !ngram_device, &ram_why);
        if (ng == TablePlacement::Ram) {
            if (!room) {
                RAD_ERR("--ngram-placement ram: the n-gram table (%s) cannot be held in memory as "
                        "%s: %s", humanb(ngram_bytes).c_str(), copy, ram_why.c_str());
                return RAD_E_NOMEM;
            }
            ng_why = share_note.empty() ? std::string("as asked") : "as asked, as " + share_note;
        } else if (card) {
            ng = TablePlacement::Vram;
            ng_why = "the card holds it beside the other weights and a KV pool for one "
                     "--max-model-len sequence";
        } else if (room) {
            ng = TablePlacement::Ram;
            ng_why = fmt("%sthe memory%s and the cgroups allow %s",
                         ngram_device ? (card_why + "; ").c_str() : "",
                         ngram_device ? "" : ", the memlock limit", copy);
        } else if (ngram_host) {
            ng = TablePlacement::Disk;
            ng_why = fmt("%s%s does not fit: %s", ngram_device ? (card_why + "; ").c_str() : "",
                         copy, ram_why.c_str());
        } else {
            RAD_ERR("--ngram-placement auto: the n-gram table (%s) has nowhere to go: %s; %s does "
                    "not fit (%s); and no loaded kernel plugin gathers it on the host, which is "
                    "what reads it from the container", humanb(ngram_bytes).c_str(),
                    card_why.c_str(), copy, ram_why.c_str());
            return RAD_E_NOMEM;
        }
    }
    cfg_.ngram_resolved = ng;

    if (emb_max > 0)
        RAD_INFO("placement: token embedding (%s a rank) %s%s: %s", humanb(emb_max).c_str(),
                 table_placement_name(emb), emb_asked ? "" : " (default)", emb_why.c_str());
    if (ngram_bytes > 0)
        RAD_INFO("placement: n-gram table (%s) %s%s: %s", humanb(ngram_bytes).c_str(),
                 table_placement_name(ng),
                 cfg_.ngram_placement == TablePlacement::Auto ? " (auto)" : "", ng_why.c_str());
    decide("--embedding-placement", table_placement_name(emb),
           emb_max > 0 ? fmt("the table is %s a rank: %s", humanb(emb_max).c_str(), emb_why.c_str())
                       : emb_why);
    if (tower_max > 0)
        RAD_INFO("placement: encoder towers (%s a rank) %s%s", humanb(tower_max).c_str(),
                 table_placement_name(tw),
                 tw == TablePlacement::Ram ? ": pinned in host memory, read over the link once an "
                                             "image, their VRAM the KV cache's"
                                           : " (default)");
    decide("--vision-tower-placement", tower_max > 0 ? table_placement_name(tw) : "n/a",
           tower_max > 0 ? fmt("the towers are %s a rank", humanb(tower_max).c_str())
                         : std::string("this server declares no encoder tower"));
    has_ngram_ = ngram_bytes > 0;
    decide("--ngram-placement", ngram_bytes > 0 ? table_placement_name(ng) : "n/a",
           ngram_bytes > 0 ? fmt("the table is %s: %s", humanb(ngram_bytes).c_str(), ng_why.c_str())
                           : std::string("this model has no n-gram table"));
    return RAD_OK;
}

/* ================================================================== 2. metadata */
/* The model's metadata only: architecture id, dimensions, quantisation, vocab. Which weights exist
 * is the architecture plugin's answer at declare, not the container's. */
namespace {

/* tp8 loop P30t: a sidecar entry named '<base>' + this stands beside the container's <base> (open_weight_sidecar) */
constexpr const char kTwinSuffix[] = "#pf";
constexpr size_t kTwinSuffixLen = sizeof kTwinSuffix - 1;

/* tp8 loop P108 (lever SLC): a sidecar entry named '<base>@s<k>of<n><a>' (rad-sidecar --slice) stands beside the container's
 * <base> as the k-th of n equal slices of its rows (a = 'r': shape[0]) or columns (a = 'c': shape[1]), any encoding (a twin
 * of a slice is '<base>@s<k>of<n><a>#pf'), so an architecture can hold another rank's shard of a weight it declares sharded
 * (a name is declared once) -- deepseek41's row-sharded encoder attention. True and the parts when `name` ends so. */
bool slice_suffix(const std::string& name, std::string* base, int* k, int* n, char* axis) {
    const size_t at = name.rfind("@s");
    if (at == std::string::npos || at == 0) return false;
    int kk = -1, nn = 0, used = 0;
    char a = 0;
    if (std::sscanf(name.c_str() + at, "@s%dof%d%c%n", &kk, &nn, &a, &used) != 3) return false;
    if (at + (size_t)used != name.size() || (a != 'r' && a != 'c') || nn < 2 || nn > 64 || kk < 0 || kk >= nn) return false;
    if (name.compare(at, std::string::npos, "@s" + std::to_string(kk) + "of" + std::to_string(nn) + a) != 0) return false;
    *base = name.substr(0, at);
    *k = kk;
    *n = nn;
    *axis = a;
    return true;
}

/* A container is a file starting with the magic; anything else (a checkpoint directory, a
 * .safetensors, an index, a .gguf) is a checkpoint. A .rad path is always opened as a container,
 * so its reader reports what is wrong with it. */

bool is_container(const std::string& path) {
    if (path.size() > 4 && path.compare(path.size() - 4, 4, ".rad") == 0) return true;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint32_t magic = 0;
    const bool got = std::fread(&magic, 4, 1, f) == 1;
    std::fclose(f);
    return got && magic == RAD_MAGIC;
}

}  /* namespace */

WeightSourceFn Engine::sources() const {
    /* Lever DLW: a sidecar's entry answers before the container's of the same name. */
    if (file_ && side_) {
        const WeightSourceFn side = rad_container_sources(*side_), main = rad_container_sources(*file_);
        return [side, main](const std::string& name, const Program& prog, WeightSource* out) {
            const int st = side(name, prog, out);
            return st == RAD_E_NOTFOUND ? main(name, prog, out) : st;
        };
    }
    if (file_) return rad_container_sources(*file_);
    return ckpt_src_ ? ckpt_src_->fn() : WeightSourceFn{};
}

/* Lever DLW (ds41-dlw, 11.11.2026): RADIANCE_WEIGHT_SIDECAR=FILE, a container rad-sidecar wrote from
 * this one: each of its entries stands in for the container's entry of the same name -- the same
 * logical rank and shape, any encoding (a bf16 linear as llama.cpp's q8_0, say) -- so declare sees
 * the sidecar's encoding (rad_weight_encoding) and the load reads the sidecar's planes. Numbers are
 * chosen offline, by the quantiser rad-sidecar runs (abi/rad_abi.h: a lossy step is the quantiser's
 * job), and served as stored. Refused at open: a file that is not a container, a sidecar written
 * from a container of another size or architecture, an entry the container does not hold or holds
 * at another rank or shape, a routed expert's entry (experts sit at a fixed stride the container's
 * own expert directory addresses). Unset: no second file, the container answers alone. */
int Engine::open_weight_sidecar() {
    side_.reset();
    const char* path = std::getenv("RADIANCE_WEIGHT_SIDECAR");
    if (!path || !*path) return RAD_OK;
    if (!file_) {
        RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: a sidecar replaces entries of a .rad container, and %s is a "
                "checkpoint", path, cfg_.model.c_str());
        return RAD_E_INVAL;
    }
    auto side = std::make_unique<RadFile>();
    RAD_TRY(side->open(path));
    int64_t of_bytes = -1;
    if (!side->get_i("sidecar.container_bytes", &of_bytes) || of_bytes != file_->size()) {
        RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: it was written from a container of %lld bytes, and %s holds %lld; "
                "a sidecar serves only the container rad-sidecar read", path, (long long)of_bytes,
                cfg_.model.c_str(), (long long)file_->size());
        return RAD_E_FORMAT;
    }
    const std::string a_side = side->str(side->header().arch_id), a_main = file_->str(file_->header().arch_id);
    if (a_side != a_main) {
        RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: its architecture is '%s', the container's '%s'", path,
                a_side.c_str(), a_main.c_str());
        return RAD_E_FORMAT;
    }
    if (side->entry_count() <= 0) {
        RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s holds no entries", path);
        return RAD_E_FORMAT;
    }
    int64_t bytes = 0, replaced = 0, twins = 0, twin_bytes = 0, twin_on_replaced = 0, slices = 0, slice_bytes = 0;
    std::map<std::string, int> forms;
    for (int64_t i = 0; i < side->entry_count(); ++i) {
        const RadFileEntry& s = side->entry(i);
        const std::string name = side->str(s.name);
        /* tp8 loop P30t: '<base>#pf' (rad-sidecar --twin) stands BESIDE the container's entry <base> instead of in its place: a
         * second encoding of the same logical weight, served as its own weight under that name (sources() answers it from here;
         * nothing else holds the name), checked against <base>'s rank and shape. The container's <base> stays as it is. */
        const bool twin = name.size() > kTwinSuffixLen &&
                          name.compare(name.size() - kTwinSuffixLen, kTwinSuffixLen, kTwinSuffix) == 0;
        const std::string tbase = twin ? name.substr(0, name.size() - kTwinSuffixLen) : name;
        /* tp8 loop P108 (lever SLC): a slice of <base> (or a twin of one) stands beside the container's <base> */
        std::string base = tbase;
        int sl_k = -1, sl_n = 0;
        char sl_a = 0;
        const bool slice = slice_suffix(tbase, &base, &sl_k, &sl_n, &sl_a);
        const RadFileEntry* m = file_->find(base);
        if (!m) {
            RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: '%s' is not an entry of %s%s", path, base.c_str(), cfg_.model.c_str(),
                    slice ? " (a slice '<name>@s<k>of<n><r|c>' stands beside a container entry of that name)"
                    : twin ? " (a twin '<name>#pf' stands beside a container entry of that name)" : "");
            return RAD_E_NOTFOUND;
        }
        /* DRAFTER round 96 (lever A8K): a twin may also stand beside a base this sidecar REPLACES (the DSpark kv: the DLW's q8_0
         * in the container base's place for the context pass, an int8 twin '<name>#pf' for the query pass). Each name resolves to
         * its own entry (sources(): the sidecar answers both), so nothing is served twice under one name; counted on the line. */
        if (twin && !slice && side->find(base)) ++twin_on_replaced;
        bool same = s.rank == m->rank;
        const uint32_t sl_dim = sl_a == 'c' ? 1u : 0u;
        if (slice && (s.rank <= sl_dim || s.rank > RAD_MAX_RANK)) same = false;
        for (uint32_t k = 0; same && k < s.rank && k < RAD_MAX_RANK; ++k)
            same = slice && k == sl_dim ? s.shape[k] > 0 && s.shape[k] * sl_n == m->shape[k] : s.shape[k] == m->shape[k];
        if (!same && slice) {
            RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: '%s' is not the %d-th of %d equal %s slices of the container's rank-%u '%s'",
                    path, name.c_str(), sl_k, sl_n, sl_a == 'c' ? "column" : "row", (unsigned)m->rank, base.c_str());
            return RAD_E_SHAPE;
        }
        if (!same) {
            RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: '%s' is a rank-%u weight there and a rank-%u one of another "
                    "shape in the container; a sidecar re-encodes a weight, it does not reshape it", path,
                    name.c_str(), (unsigned)s.rank, (unsigned)m->rank);
            return RAD_E_SHAPE;
        }
        if (s.expert >= 0 || m->expert >= 0) {
            RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: '%s' is a routed expert's weight, which the container's expert "
                    "directory addresses at a fixed stride; a sidecar replaces only other weights", path,
                    name.c_str());
            return RAD_E_INVAL;
        }
        if (!rad_enc_valid(&side->encoding(s))) {
            RAD_ERR("RADIANCE_WEIGHT_SIDECAR=%s: '%s' carries a malformed encoding", path, name.c_str());
            return RAD_E_FORMAT;
        }
        char e[160];
        rad_enc_format(&side->encoding(s), e, sizeof e);
        ++forms[e];
        if (slice) {   /* tp8 loop P108: beside its base, like a twin */
            ++slices;
            slice_bytes += (int64_t)s.bytes;
            continue;
        }
        if (twin) {
            ++twins;
            twin_bytes += (int64_t)s.bytes;
            continue;
        }
        bytes += (int64_t)s.bytes;
        replaced += (int64_t)m->bytes;
    }
    std::string fl;
    for (const auto& [f, n] : forms) fl += fmt("%s%d x %s", fl.empty() ? "" : ", ", n, f.c_str());
    RAD_INFO("weight sidecar: %lld entries, %s in place of the container's %s%s, read from %s "
             "(RADIANCE_WEIGHT_SIDECAR): %s", (long long)side->entry_count(), humanb(bytes).c_str(),
             humanb(replaced).c_str(),
             twins ? fmt("; %lld twin(s) '<name>#pf', %s BESIDE the container's entries (tp8 loop P30t)%s", (long long)twins,
                         humanb(twin_bytes).c_str(),
                         twin_on_replaced ? fmt(", %lld of them beside a base this sidecar replaces (lever A8K)",
                                                (long long)twin_on_replaced).c_str() : "").c_str()
                   : "",
             path, fl.c_str());
    if (slices)
        RAD_INFO("weight sidecar: %lld slice(s) '<name>@s<k>of<n><r|c>' (a twin's too), %s BESIDE the container's entries "
                 "(tp8 loop P108, lever SLC)", (long long)slices, humanb(slice_bytes).c_str());
    side_ = std::move(side);
    return RAD_OK;
}

int Engine::read_metadata() {
    if (!is_container(cfg_.model)) {
        RAD_TRY(read_checkpoint_metadata());
        return open_weight_sidecar();   /* lever DLW: refused for a checkpoint when set; nothing unset */
    }
    file_ = std::make_unique<RadFile>();
    RAD_TRY(file_->open(cfg_.model.c_str()));

    const RadFileHeader& h = file_->header();
    meta_ = RadModelMeta{};
    meta_.arch_id = file_->str(h.arch_id);
    meta_.name    = file_->str(h.model_name);
    meta_.quant   = file_->str(h.quant);

    auto geti = [&](const char* k, int64_t d) { int64_t v = d; file_->get_i(k, &v); return v; };
    auto getf = [&](const char* k, double d) { double v = d; file_->get_f(k, &v); return (float)v; };

    /* Keys are RadModelMeta's field names, which rad-convert writes (normalising safetensors or
     * GGUF input) and rad-kbench and rad-tune read. GGUF spellings (`block_count`, ...) are not a
     * fallback: a file lacking these keys was not written by rad-convert and is refused below. */
    meta_.n_layers        = geti("n_layers", 0);
    meta_.n_embd          = geti("n_embd", 0);
    meta_.n_head          = geti("n_head", 0);
    meta_.n_head_kv       = geti("n_head_kv", 0);
    /* Read head_dim, never derive it: it need not equal n_embd/n_head (docs/ARCHITECTURES.md). */
    meta_.head_dim        = geti("head_dim", 0);
    meta_.n_ff            = geti("n_ff", 0);
    meta_.n_vocab         = geti("n_vocab", 0);
    meta_.n_ctx_train     = geti("n_ctx_train", 0);
    meta_.n_expert        = geti("n_expert", 0);
    meta_.n_expert_used   = geti("n_expert_used", 0);
    meta_.n_expert_shared = geti("n_expert_shared", 0);
    meta_.rms_eps         = getf("rms_eps", 1e-6);
    meta_.rope_theta      = getf("rope_theta", 10000.0);
    /* 1 (abi/rad_builder.h): rotary scaling and its type come from the free-form keys. A
     * `rope_scale` key (the factor alone) is not read. */
    meta_.rope_scale      = 1.0f;

    /* Refuse a container with no dimensions here, by name, rather than at declare. */
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s carries no model dimensions (n_layers=%lld n_embd=%lld n_head=%lld "
                "n_vocab=%lld). A .rad written by rad-convert always does; rad-info prints what "
                "this one holds.", cfg_.model.c_str(), (long long)meta_.n_layers,
                (long long)meta_.n_embd, (long long)meta_.n_head, (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }

    /* All other keys verbatim for the plugin. The vectors own the storage; RadModelMeta holds
     * bare pointers. */
    meta_kv_k_.clear(); meta_kv_v_.clear();
    for (int64_t i = 0; i < file_->meta_count(); ++i) {
        const RadFileKV& kv = file_->meta_at(i);
        meta_kv_k_.push_back(file_->str(kv.key));
        switch (kv.type) {
            case RAD_P_INT:  meta_kv_v_.push_back(fmt("%lld", (long long)kv.v.i)); break;
            case RAD_KV_F64: meta_kv_v_.push_back(fmt("%.17g", kv.v.f)); break;
            default:         meta_kv_v_.push_back(file_->str(kv.v.s)); break;
        }
    }
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& s : meta_kv_k_) meta_kv_kp_.push_back(s.c_str());
    for (auto& s : meta_kv_v_) meta_kv_vp_.push_back(s.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();

    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx",
             meta_.name && *meta_.name ? meta_.name : "(unnamed)",
             meta_.arch_id, meta_.quant && *meta_.quant ? meta_.quant : "bf16",
             (long long)meta_.n_layers, (long long)meta_.n_ctx_train);
    return open_weight_sidecar();   /* lever DLW: RADIANCE_WEIGHT_SIDECAR; unset = RAD_OK, nothing opened */
}

/* A checkpoint served directly (spec §4.3): config.json or the GGUF header is the metadata, read
 * as rad-convert reads it, and its tensors are the weights. Only encodings served as stored are
 * answered (CheckpointSources); weights needing quantisation are refused after declare. */
int Engine::read_checkpoint_metadata() {
    ckpt_ = std::make_unique<Checkpoint>();
    RAD_TRY(ckpt_->open(cfg_.model));
    ckpt_src_ = std::make_unique<CheckpointSources>(*ckpt_);
    const MetaOwn& mo = ckpt_->meta();
    meta_ = mo.m;
    if (!meta_.name || !*meta_.name) meta_.name = meta_.arch_id;
    if (meta_.n_layers <= 0 || meta_.n_embd <= 0 || meta_.n_head <= 0 || meta_.n_vocab <= 0) {
        RAD_ERR("%s: the checkpoint's configuration states no model dimensions (n_layers=%lld "
                "n_embd=%lld n_head=%lld n_vocab=%lld)", cfg_.model.c_str(),
                (long long)meta_.n_layers, (long long)meta_.n_embd, (long long)meta_.n_head,
                (long long)meta_.n_vocab);
        return RAD_E_FORMAT;
    }
    meta_kv_k_ = mo.keys;
    meta_kv_v_ = mo.vals;
    RAD_TRY(apply_rope_scaling());
    meta_kv_kp_.clear(); meta_kv_vp_.clear();
    for (auto& k : meta_kv_k_) meta_kv_kp_.push_back(k.c_str());
    for (auto& v : meta_kv_v_) meta_kv_vp_.push_back(v.c_str());
    meta_.n_kv    = (int)meta_kv_kp_.size();
    meta_.kv_key  = meta_kv_kp_.data();
    meta_.kv_val  = meta_kv_vp_.data();
    RAD_INFO("model: %s  arch=%s  quant=%s  %lld layers  %lld ctx  (checkpoint, %zu tensors, "
             "served as it stands)", meta_.name, meta_.arch_id,
             meta_.quant && *meta_.quant ? meta_.quant : "bf16", (long long)meta_.n_layers,
             (long long)meta_.n_ctx_train, ckpt_->tensors().size());
    return RAD_OK;
}

/* --rope-scaling (format/rope_override.h): write YaRN into the container's rotary keys at load,
 * where the architecture's reader takes them, so a container serves past its trained context
 * without reconversion. A drafter gets the same factor over its own trained length. Then log the
 * rotary and warn if the context exceeds its reach. */
int Engine::apply_rope_scaling() {
    RopeSpec spec;
    if (!rope_spec_parse(cfg_.rope_scaling.c_str(), &spec)) {
        RAD_ERR("--rope-scaling '%s': yarn:FACTOR (above 1) with an optional :ORIG, or none",
                cfg_.rope_scaling.c_str());
        return RAD_E_INVAL;
    }
    if (spec.kind != RopeSpec::Keep) {
        std::string why;
        if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "", meta_.n_ctx_train, &why)) {
            RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
            return RAD_E_INVAL;
        }
        RopeKeys kv{ meta_kv_k_, meta_kv_v_ };
        if (kv.any_prefix("draft.")) {
            int64_t dtrain = meta_.n_ctx_train;
            if (const std::string* t = kv.get("draft.max_position_embeddings"))
                dtrain = std::atoll(t->c_str());
            if (!rope_override_group(meta_kv_k_, meta_kv_v_, spec, "draft.", dtrain, &why)) {
                RAD_ERR("--rope-scaling %s: %s", cfg_.rope_scaling.c_str(), why.c_str());
                return RAD_E_INVAL;
            }
        }
    }

    const RopeResolved r = rope_resolve(meta_kv_k_, meta_kv_v_, "");
    const long long want = cfg_.max_ctx > 0 ? (long long)cfg_.max_ctx : (long long)meta_.n_ctx_train;
    if (r.type == "yarn" && r.factor > 1.0) {
        const long long reach = (long long)(r.orig * r.factor);
        RAD_INFO("rope: YaRN factor %g over %lld trained positions -- the rotary reaches %lld; "
                 "--max-model-len %lld%s", r.factor, (long long)r.orig, reach, want,
                 spec.kind == RopeSpec::Yarn ? " (--rope-scaling)" : " (the container's own)");
        if (want > reach)
            RAD_WARN("--max-model-len %lld is past the %lld positions YaRN factor %g covers; "
                     "positions beyond them are extrapolated", want, reach, r.factor);
    } else if (meta_.n_ctx_train > 0 && want > meta_.n_ctx_train &&
               !(r.type == "linear" && r.factor > 1.0)) {
        RAD_WARN("--max-model-len %lld is past the %lld positions the model was trained on and "
                 "nothing scales its rotary, so positions beyond them are extrapolated; a model "
                 "card's YaRN extension is --rope-scaling yarn:FACTOR (docs/YARN.md)", want,
                 (long long)meta_.n_ctx_train);
    }
    return RAD_OK;
}

/* RADIANCE_XPREFETCH=0 (or off; lever VA "xpoff", read once): no next-layer expert prefetch -- its
 * DMA queue is never opened, its stream, ring and buffers (xp_device_bytes) leave the VRAM budget, and
 * that VRAM goes to the split like any other. Exact: the prefetch only copies expert bytes early into
 * a ring the step may read them from instead of the pool. On DeepSeek-V4.1 it predicts nothing anyway
 * (Ctx::xp_predict_run takes a router input of at most 4096 columns; the model's is 5120). Unset: as
 * before. */
static bool xprefetch_env_off() {
    static const bool off = [] {
        const char* e = getenv("RADIANCE_XPREFETCH");
        const bool o = e && (!std::strcmp(e, "0") || !std::strcmp(e, "off"));
        if (o) RAD_INFO("expert prefetch: off (RADIANCE_XPREFETCH=%s): no DMA queue, ring or stream for it", e);
        return o;
    }();
    return off;
}

/* ================================================================== 3 + 4. plugins, declare */
int Engine::load_plugins() {
    int s = rad_tools_load_plugins(cfg_.radiance_home, cfg_.kernel_hierarchy,
                                   meta_.arch_id, meta_.quant ? meta_.quant : "", &plugins_,
                                   ckpt_ && ckpt_->imports() != Checkpoint::Import::None);
    if (s < 0) {
        /* rad_tools_load_plugins already logged why. A checkpoint whose quantisation the import
         * refused keeps the tool's descriptor, which no plugin claims; the refusal is the reason. */
        if (ckpt_ && !ckpt_->import_refusal().empty() && plugins_.arch_plugin.empty())
            RAD_ERR("quantisation '%s' cannot be imported: %s", meta_.quant ? meta_.quant : "",
                    ckpt_->import_refusal().c_str());
        RAD_ERR("the plugins under %s did not load (above)", cfg_.radiance_home.c_str());
        return s;
    }

    const Plugin* ap = rad_tools_registry().plugin(plugins_.arch_plugin);
    arch_step_ = ap ? ap->arch_step : nullptr;
    arch_pass_key_ = ap ? ap->arch_pass_key : nullptr;
    return RAD_OK;
}

RadBuildCtx Engine::build_ctx(int rank, int64_t max_tok) const {
    RadBuildCtx bc{};
    bc.rank       = rank;
    bc.world_size = cfg_.tp;
    bc.max_tok    = max_tok;
    bc.max_seqs   = cfg_.max_seqs;
    bc.max_ctx    = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    bc.max_spec   = cfg_.n_spec;
    bc.draft_tree = draft_tree_ ? 1 : 0;
    bc.tp_wire_lossy = cfg_.tp_wire_exact ? 0 : 1;
    /* The engine always states the KV dtype. RAD_DT_INVALID (zero) remains valid in the ABI for
     * other callers and means the plugin's default. */
    bc.kv_dtype = cfg_.kv_cache_dtype == "bf16" ? RAD_BF16 : RAD_F8E4M3;
    bc.kv_quant = cfg_.kv_cache_dtype == "fp8_v4" ? RAD_KVQ_V4
                : cfg_.kv_cache_dtype == "k6_v4"  ? RAD_KVQ_K6V4 : RAD_KVQ_NONE;
    bc.attn_prefill_fp8 = cfg_.attn_prefill_fp8;
    bc.tp_attn_rows = cfg_.tp_attn_rows;
    bc.weight_prefetch_off = cfg_.weight_prefetch ? 0 : 1;
    bc.calib_dir      = cfg_.calib_dir.empty() ? nullptr : cfg_.calib_dir.c_str();
    bc.calib_layer_lo = cfg_.calib_layer_lo;
    bc.calib_layer_hi = cfg_.calib_layer_hi;
    bc.calib_tokens   = calib_ ? calib_->n_tokens() : calib_tokens_;
    bc.gen_max_pixels = cfg_.image_gen_max_pixels;
    bc.gen_max_refs   = cfg_.image_gen_max_refs;
    bc.state_dtype = cfg_.state_cache_dtype == "f16" ? RAD_F16 : 0;
    bc.draft_coupling = cfg_.draft_coupling ? 1 : 0;
    /* --spec-ngram K: prompt lookup alone drafts; the plugin declares no draft head (so a head the
     * container carries is neither loaded nor placed) and sizes every verify buffer, state ring and
     * kernel band for max_spec = K as at any speculative serve (RadBuildCtx::draft_head_off). */
    bc.draft_head_off = cfg_.spec_ngram > 0 ? 1 : 0;
    bc.tp_wire_min_bytes = cfg_.tp_wire_min_kb * 1024;
    bc.expert_file_tier = cfg_.weights_disk_tier ? 1 : 0;
    bc.scope      = "";
    bc.max_enc_patches = cfg_.mm_max_patches > 0 ? cfg_.mm_max_patches : 0;
    bc.max_audio_frames = cfg_.mm_audio_frames > 0 ? cfg_.mm_audio_frames : 0;
    /* A row at every token of the step plus the sampler's one row per sequence before them
     * (core/kld.h); KL mode has no speculation. */
    bc.max_out_rows = cfg_.kld() ? max_tok + cfg_.max_seqs : 0;
    /* Under --prefill-span every step but a lone prefill is planned at the shared budget
     * (Scheduler::step), so a wider step is one sequence; 0 without a span. */
    bc.max_mixed_tok = cfg_.prefill_span > 1 ? std::min(max_tok, prefill_shared_tok(cfg_)) : 0;
    /* --kv-resident in tokens, raised to kStreamFloorTokens as kvstream_ring_shape raises it: the
     * arch declares kv_resolve's ring depth from this, and the kernel refuses a carve deeper than
     * the declared table. */
    bc.kv_resident_blocks = cfg_.kv_resident > 0 && cfg_.kv_resident < kStreamFloorTokens
                                ? kStreamFloorTokens
                                : cfg_.kv_resident;
    /* A streamed-only op is declared only when the architecture streams and the flag asks
     * (kvstream_op_gated). */
    bc.kv_stream_ok = arch_probe_.kv_stream_ok;
    /* The control vector, when one is loaded: this rank's view, or null. A plugin reads it at
     * declare only (the direction table never changes); the per-request switch rides the derived
     * mask, not this struct. */
    if (cvec_.loaded() && rank >= 0 && rank < (int) cvec_views_.size() &&
        cvec_views_[(size_t) rank].dir)
        bc.cvec = &cvec_views_[(size_t) rank];
    return bc;
}

static void debug_vram_report(const Program& P, const std::vector<ArenaLevel>& levels,
                              const Config& cfg);   /* lever VA's RADIANCE_DEBUG_VRAM, below */

int Engine::declare() {
    /* An architecture that declares no streamed ops cannot stream, so with --kv-resident set on one
     * the flag is turned off here, with the decision named, before anything is planned for it. */
    (void)rad_tools_probe(plugins_, meta_, &arch_probe_, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    if (cfg_.kv_resident > 0 && arch_probe_.kv_stream_ok == 0) {
        cfg_.kv_resident = 0;
        decide("--kv-resident", "0",
               std::string("architecture '") + (meta_.arch_id ? meta_.arch_id : "?") +
                   "' has no streamed KV path");
    }
    RAD_TRY(lora_targets());
    /* KL mode measures the trunk (core/kld.h): a drafter writes no scored rows and a prefix hit
     * would skip positions the reference holds, so both are off, and an explicit depth is refused
     * rather than ignored. The tower stays off the card; the corpus is text. */
    if (cfg_.kld()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: the KL mode scores the trunk's own rows and "
                    "drafts nothing; leave it at auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "the KL mode scores the trunk's own rows");
        prefix_off_why_ =
            "the KL mode: a prefix hit would start a document past positions the reference holds";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    /* --calib-corpus: every token of the corpus through prefill exactly once, so no prefix hit
     * skips any and no drafter adds rows; the corpus is loaded here, before the plugins declare,
     * because they are told its size. */
    if (cfg_.calib()) {
        if (cfg_.n_spec > 0) {
            RAD_ERR("--num-speculative-tokens %d: a calibration run drafts nothing; leave it at "
                    "auto or 0", cfg_.n_spec);
            return RAD_E_INVAL;
        }
        cfg_.n_spec = 0;
        cfg_.prefix_cache = false;
        if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
        decide("--num-speculative-tokens", "0", "a calibration run records the trunk's rows only");
        prefix_off_why_ = "a calibration run: a prefix hit would skip tokens the statistics must count";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        calib_ = std::make_unique<Kld>();
        RAD_TRY(calib_->load(cfg_.calib_corpus, vocab_));
        RAD_INFO("calib: %zu documents, %lld tokens from %s", calib_->n_docs(),
                 (long long)calib_->n_tokens(), cfg_.calib_corpus.c_str());
    }
    /* --kld-record beside --calib-dir: the reference's run records the statistics too, over the
     * KL corpus, whose size the plugins are told here; run_kld then feeds the documents so that
     * none is preempted. */
    if (!cfg_.kld_record.empty() && !cfg_.calib_dir.empty()) {
        Kld count;
        RAD_TRY(count.load(cfg_.kld_corpus, vocab_));
        calib_tokens_ = count.n_tokens();
        RAD_INFO("calib: recorded beside the reference, %zu documents, %lld tokens from %s",
                 count.n_docs(), (long long)calib_tokens_, cfg_.kld_corpus.c_str());
    }
    /* An image generator sizes the step itself (RadArchProbe::gen_rows): a denoise pass carries all
     * of an image's latent rows (twice with guidance), and a conditioning pass encodes every
     * reference picture of a request. Operator-given values are kept. No drafting (no tokens) and
     * no prefix cache (a conditioning is read only by its own request). */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (pb.gen_rows > 0 && pb.gen_audio) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an audio generator: a window's denoising step, both branches, and a "
                       "prompt chunk of half as many rows a branch");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 8;
                decide("--max-num-seqs", "8", "an audio generator: four requests at once, two "
                       "branches each");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_ctx > 0 ? pb.gen_ctx : pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an audio generator: the longest prompt and every frame of the longest "
                       "piece");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_shape) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "a shape generator: a denoising step's two branches or a query pass's "
                       "points, whichever is more");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a shape generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a shape generator: a pass's rows");
            }
            if (cfg_.mm_max_patches < 0) cfg_.mm_max_patches = 0;
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0 && pb.gen_video) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "a video generator: a denoising step carries the prompt, the soundtrack "
                       "and every patch of the largest, longest video");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 1;
                decide("--max-num-seqs", "1", "a video generator: a pass is one request's");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "a video generator: a step's rows");
            }
            /* A video generator with a vision tower takes a pass of its patches, the size its
             * plugin states. */
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "a video generator: every reference media patch of one conditioning, "
                       "the pass size the plugin states");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        } else if (pb.gen_rows > 0) {
            if (!cfg_.given.count("--max-num-batched-tokens")) {
                cfg_.max_tok = pb.gen_rows;
                decide("--max-num-batched-tokens", std::to_string(cfg_.max_tok),
                       "an image generator: a denoise pass carries the largest image's latent "
                       "rows twice (with guidance)");
            }
            if (!cfg_.given.count("--max-num-seqs")) {
                cfg_.max_seqs = 16;
                decide("--max-num-seqs", "16", "an image generator: images in one pass");
            }
            if (!cfg_.given.count("--max-model-len") && cfg_.max_ctx == 0) {
                cfg_.max_ctx = pb.gen_rows;
                decide("--max-model-len", std::to_string(cfg_.max_ctx),
                       "an image generator: the longest conditioning, a prompt and its pictures, "
                       "as the generator's rows");
            }
            if (cfg_.mm_max_patches < 0 && pb.gen_patches > 0) {
                cfg_.mm_max_patches = pb.gen_patches;
                decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
                       "an image generator: every reference picture of a request at once");
            }
            if (cfg_.n_spec < 0) cfg_.n_spec = 0;
            cfg_.prefix_cache = false;
        }
    }
    /* fp8_v4 and k6_v4 are layouts only the plugin and libr4d's rows for them know. A plugin that
     * does not say it serves one (RadArchProbe::kv_quant_ok) would store plain E4M3 under a name
     * that promised a smaller cache, so the flag is refused rather than ignored. */
    if (cfg_.kv_cache_dtype == "fp8_v4" || cfg_.kv_cache_dtype == "k6_v4") {
        const int q = cfg_.kv_cache_dtype == "fp8_v4" ? RAD_KVQ_V4 : RAD_KVQ_K6V4;
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!(pb.kv_quant_ok & (1 << q))) {
            RAD_ERR("--kv-cache-dtype %s: the '%s' plugin does not serve it for this model "
                    "(fp8 does)", cfg_.kv_cache_dtype.c_str(), plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    /* The row split is a graph only the plugin can declare, and it splits over ranks. A plugin
     * that does not say it serves it (RadArchProbe::tp_attn_rows_ok), or a single rank, would
     * serve the head split under a name that promised the other, so the flag is refused rather
     * than ignored. */
    if (cfg_.tp_attn_rows) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.tp_attn_rows_ok) {
            RAD_ERR("--tp-attn-split rows: the '%s' plugin does not split attention by rows for "
                    "this model (heads does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.tp < 2) {
            RAD_ERR("--tp-attn-split rows splits a prefill's attention over tensor-parallel ranks, "
                    "and --tp %d has none to split over (heads does)", cfg_.tp);
            return RAD_E_INVAL;
        }
        RAD_WARN("attention: a prefill-sized step splits by rows over the %d ranks "
                 "(--tp-attn-split rows): every card holds the attention's projections at full "
                 "width, and the result is not bit-identical to the head split", cfg_.tp);
    }
    /* Likewise an f16 recurrent state: a plugin that does not say it declares one would keep f32
     * under a flag that promised half the state memory. */
    if (cfg_.state_cache_dtype == "f16") {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.state_f16_ok) {
            RAD_ERR("--state-cache-dtype f16: the '%s' plugin does not declare its recurrent state "
                    "at f16 for this model (f32 does)", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        RAD_INFO("recurrent state cache: f16 (--state-cache-dtype), half the state memory; lossy, "
                 "the generated text differs from f32");
    }
    /* Resolved here, not at argument parsing: the plugin states its drafter's depth, and it is
     * selected only once the container is open. Every consumer of `n_spec` (buffer sizing, kernel
     * bands, the scheduler's window) runs after this. rad_arch_probe is the core's only source of
     * drafter configuration. */
    if (cfg_.n_spec < 0) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        cfg_.n_spec = pb.draft_depth > 0 ? pb.draft_depth : 0;
        if (cfg_.n_spec > 0)
            RAD_INFO("speculation: depth %d, this drafter's own operating point "
                     "(--num-speculative-tokens N overrides it)", cfg_.n_spec);
        else
            RAD_INFO("speculation: off -- this container carries no draft head");
        decide("--num-speculative-tokens", std::to_string(cfg_.n_spec),
               cfg_.n_spec > 0 ? "the depth the drafter in this container states as its operating point"
                               : "this container carries no draft head");
    }
    /* Chained launches pay on some speculative steps and cost plain decode (on 4x R9700 the 31B
     * with DFlash2 gained 13%, the 26B-A4B with DFlash 1%, Qwen3.8-27B with DFlash2 nothing, and
     * the 31B without a drafter lost 6.5%), so they are on only where the model's plugin measured a
     * gain with its speculative drafter (RadArchProbe::chain_pays) and that drafter decodes
     * speculatively. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        /* A head drafts: speculation on, and not prompt lookup alone (--spec-ngram leaves the head out). */
        const bool pays = cfg_.n_spec > 0 && cfg_.spec_ngram <= 0 && pb.chain_pays;
        rad_dev_chain_infer(pays);
        const bool on = rad_dev_chain_enabled() != 0;
        /* tp8 loop W8: RADIANCE_AQL_CIK=2 turns the decision on where nothing pays (lever CIK with the plugins' chained forms) */
        const char* why = on && !pays ? "RADIANCE_AQL_CIK=2 (lever CIK with the plugins' chained forms)"
                          : on        ? "the model's plugin measured a gain with its speculative drafter"
                          : pays      ? "the device backend does not chain"
                                 : "no drafter whose plugin measured a gain with them decodes "
                                   "speculatively";
        RAD_INFO("chained launches: %s -- %s", on ? "on" : "off", why);
        decide("chained launches", on ? "on" : "off", why);
    }
    /* Trees: a block drafter's proposals verified as a tree, where the model's plugin measured a
     * gain with one (RadArchProbe::tree_pays; the Gemma 4 31B with DFlash2: +7% single-stream
     * decode, +6-9% aggregate at 1-16 users on 4x R9700) and the drafter decodes speculatively.
     * A tree changes no token, only how many drafts land a step. */
    {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        /* A tree is verified only behind a step issued ahead (step_loop). The KL mode, which issues
         * none, drafts nothing either (n_spec is 0 there by now), so this never runs under it. */
        draft_tree_ = cfg_.n_spec > 0 && cfg_.spec_ngram <= 0 && pb.tree_pays != 0;
        if (draft_tree_ && std::getenv("RADIANCE_DEBUG_DRAFT_CONF")) {
            /* ds41-acc's test source of confidence logits (Engine::conf_gate) cuts a chain. */
            draft_tree_ = false;
            const char* why = "RADIANCE_DEBUG_DRAFT_CONF cuts a chain's proposals";
            RAD_INFO("draft trees: not asked -- %s", why);
            decide("draft trees", "not asked", why);
        }
        if (draft_tree_ && !cfg_.debug_draft_oracle.empty()) {
            /* --debug-draft-oracle replaces a head's proposal with a chain of fixed ids
             * (Scheduler::set_draft) and issues no step ahead (Engine::step_loop), which a tree
             * needs: the head proposes a chain under the harness. */
            draft_tree_ = false;
            const char* why = "--debug-draft-oracle replaces the head's proposals with a chain";
            RAD_INFO("draft trees: not asked -- %s", why);
            decide("draft trees", "not asked", why);
        }
        if (const char* fv = std::getenv("RADIANCE_DRAFT_FORCE_AL");
            draft_tree_ && fv && *fv && std::strcmp(fv, "0")) {
            /* Qwen loop round 46 (QUEUE Q88): the forced acceptance covers a chain verify only (measurement only). */
            draft_tree_ = false;
            const char* why = "RADIANCE_DRAFT_FORCE_AL forces a chain verify's acceptance (measurement only)";
            RAD_INFO("draft trees: not asked -- %s", why);
            decide("draft trees", "not asked", why);
        }
        if (draft_tree_) {
            const char* why = "the model's plugin measured a gain with them";
            RAD_INFO("draft trees: asked -- %s", why);
            decide("draft trees", "asked", why);
        }
    }
    /* The audio encoder's pass: the plugin's longest clip, when the model file carries an audio
     * encoder (`radiance.encoder` names one) and the deployment is not text-only. */
    if (cfg_.mm_audio_frames < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        const bool named = enc && std::strstr(enc, "audio") != nullptr;
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const bool text_only = cfg_.mm_max_patches == 0;
        cfg_.mm_audio_frames = !text_only && pb.audio_frames > 0 && (named || !file_)
                                   ? pb.audio_frames : 0;
    }
    /* The vision encoder's pass size. A container records its tower in `radiance.encoder` (written
     * when the tower's weights went in); a checkpoint served directly has one if it has a
     * vision_config. 16384 patches is a 2048 x 2048 image; the reference processor allows 16x that
     * area, which would need 16x the activation memory on every card. */
    if (cfg_.mm_max_patches < 0) {
        const char* enc = rad_meta_gets(&meta_, "radiance.encoder", "");
        /* A checkpoint's vision_config states a tower as a flat patch_size, or (Unlimited-OCR's
         * DeepEncoder) only the per-width tables under a `vision_config.image_size`. */
        const bool tower = rad_meta_geti(&meta_, "vision_config.patch_size", 0) > 0 ||
                           rad_meta_geti(&meta_, "vision_config.image_size", 0) > 0;
        cfg_.mm_max_patches = (enc && *enc) || (!file_ && tower) ? 16384 : 0;
        /* Whole output rows a pass: the plugin's merge, when it states one. */
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (cfg_.mm_max_patches > 0 && pb.enc_merge > 1)
            cfg_.mm_max_patches -= cfg_.mm_max_patches % pb.enc_merge;
        if (cfg_.mm_max_patches == 0 && tower)
            RAD_INFO("media: off -- the checkpoint has a vision tower but this container was "
                     "converted without its weights; convert again to serve images and video");
        decide("--mm-max-patches", std::to_string(cfg_.mm_max_patches),
               cfg_.mm_max_patches > 0
                   ? "the model carries a vision tower: 16384 patches is a 2048 x 2048 image, the "
                     "largest one encoder pass takes"
               : tower ? "the checkpoint has a vision tower but this container was converted "
                         "without its weights"
                       : "the model carries no vision tower");
    }

    /* --prefill-interleave not given: auto:1, decode-only steps for as long as a chunk step took,
     * so decoders keep about half their rate while prompts prefill (measured on Flash-Next: 8
     * decoders beside a 64K prefill, 12 -> 41 tokens/s each). Not where the schedule must not
     * follow timing (--deterministic) or nothing decodes beside a prefill (a generator's passes,
     * KL mode's scoring); an explicit N or auto[:SHARE] is kept as given. */
    if (!cfg_.prefill_interleave_set) {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        const char* none = pb.gen_rows > 0 ? "a generator: its passes carry no decode rows"
                         : cfg_.kld() ? "KL mode scores documents and decodes nothing" : nullptr;
        if (none || cfg_.deterministic) {
            decide("--prefill-interleave", "0", none ? none : "--deterministic keeps a "
                   "timing-independent schedule (--prefill-interleave N or auto overrides it)");
        } else {
            cfg_.prefill_interleave = -1;
            cfg_.prefill_interleave_share = 1.0;
            decide("--prefill-interleave", "auto:1", "decode-only steps for as long as a chunk "
                   "step took while prompts prefill beside decoding sequences");
        }
    }

    /* Control vectors are resolved before any rank declares, because the plugin reads the
     * direction table from RadBuildCtx. Only `--control-vector off|on` loads one; without it
     * nothing is looked for and the graph declares no projection op. With it, a plugin that does
     * not apply control vectors (RadArchProbe::control_vector_ok), no file found, or a file that
     * does not fit this model is refused: the operator asked for the feature. The operation's
     * parameters come from the package's own JSON. The flag's value is the request default. */
    if (cfg_.control_vector == "disabled") {
        RAD_INFO("control vectors: not loaded (no --control-vector); a request that asks for one is "
                 "refused");
    } else {
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        if (!pb.control_vector_ok) {
            RAD_ERR("--control-vector %s: the '%s' plugin does not apply control vectors for this "
                    "model", cfg_.control_vector.c_str(), plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const std::string arch = meta_.arch_id ? meta_.arch_id : "";
        std::string proj_path, tried;
        (void) control_vector_discover(cfg_.model, arch, cfg_.radiance_home, &proj_path, &tried);
        if (proj_path.empty()) {
            RAD_ERR("--control-vector %s: no control vector found for this model (looked at %s)",
                    cfg_.control_vector.c_str(), tried.c_str());
            return RAD_E_NOTFOUND;
        }
        std::string why;
        if (control_vector_load(proj_path, arch, meta_.n_embd, meta_.n_layers, &cvec_, &why) !=
            RAD_OK) {
            RAD_ERR("--control-vector %s: %s", cfg_.control_vector.c_str(), why.c_str());
            cvec_ = ControlVector{};
            return RAD_E_INVAL;
        }
    }
    if (cvec_.loaded()) {
        cvec_views_.assign(ranks_.size(), RadControlVector{});
        cvec_salt_ = control_vector_salt(cvec_);
        /* The request default; --kld-record / --kld-ref score documents with it, as they serve no
         * request that could carry the field. */
        const bool default_on = cfg_.control_vector == "on";
        cvec_default_.store(default_on);
        RAD_INFO("control vectors: %s: %lld directions of %lld, layers %d..%d, scale %.3f -- "
                 "default %s%s",
                 cvec_.path.c_str(), (long long) cvec_.n_dirs,
                 (long long) cvec_.n_embd, cvec_.first, cvec_.last, (double) cvec_.user_scale,
                 default_on ? "ON" : "off",
                 default_on ? " (--control-vector on; a request can still say false)"
                            : " until a request asks for it (the dashboard's switch, or a request's "
                              "`control_vector` field)");
        decide("control vectors", cvec_.path,
               "found beside the container, in its directory, or in $RADIANCE_HOME/vectors; "
               "requests opt in");
    } else {
        cvec_default_.store(false);
    }

    /* Declare once per rank (rank and world_size in RadBuildCtx; the plugin declares dimensions
     * already divided, spec §9), every rank concurrently on its own thread. Concurrency is
     * required: kernel init() runs during declare, and a collective's init is a rendezvous
     * (libr4d's all-reduce publishes its peer scratch pointer and waits for every other rank), so
     * a serial loop times out. Registry::select() and init_instance() share a mutex for this. Each
     * thread binds its device first, because the current device is thread-local and the init
     * allocates on it. */
    std::vector<int>         st(ranks_.size(), RAD_OK);
    std::vector<std::thread> th;
    th.reserve(ranks_.size());
    for (auto& rp : ranks_) {
        Rank* r = rp.get();
        th.emplace_back([this, r, &st] {
            const int ri = r->index;
            LogRank lr(ri);
            if (rad_dev_set(r->device) < 0) {
                RAD_ERR("rank %d: could not bind device %d to declare on", ri, r->device);
                st[(size_t)ri] = RAD_E_DEVICE;
                return;
            }
            /* This rank's copy of the control vector's directions, on the device the thread has
             * just bound. Uploaded outside the program's arena: it is not a weight (it is not in
             * the container) and not an activation (it lives for the deployment). */
            if (cvec_.loaded()) {
                const float* d = control_vector_upload(cvec_, ri);
                if (!d) {
                    st[(size_t)ri] = RAD_E_DEVICE;
                    return;
                }
                cvec_views_[(size_t)ri] = control_vector_view(cvec_, d);
            }
            const RadBuildCtx bc = build_ctx(ri, cfg_.max_tok);
            LoraDeclare ld;
            ld.cfg = &cfg_.lora;
            ld.targets = lora_targets_;
            ld.sites_out = &r->lora_sites;
            st[(size_t)ri] = rad_tools_declare(plugins_, meta_, bc, &r->program,
                                               [this, ri](RadBuilder* bb, int64_t lw) {
                                                   return declare_sampler(ri, bb, lw);
                                               },
                                               nullptr, sources(), true,
                                               cfg_.lora.enabled() ? &ld : nullptr);
        });
    }
    /* A message is a step's bf16 residual rows, so the floor is a row count: a decode step has
     * sequences x (1 + speculative depth) rows. */
    if (cfg_.tp > 1 && !cfg_.tp_wire_exact) {
        const int64_t row_bytes = meta_.n_embd > 0 ? meta_.n_embd * 2 : 1;
        const int64_t exact_rows = (cfg_.tp_wire_min_kb * 1024 + row_bytes - 1) / row_bytes - 1;
        RAD_WARN("tp wire: LOSSY (--tp-wire wht6) at %lld KiB a message and above. A cross-rank "
                 "all-reduce of that size carries a quantised payload instead of bf16 (libr4d's "
                 "is Walsh-Hadamard-rotated 6-bit at two ranks and tiered int8 at three and "
                 "four), so this process does not compute the same function the exact wire does. "
                 "Steps of at most %lld rows are exact: single-sequence decode, and a "
                 "decode step until sequences x (1 + speculative depth) passes that; prefill and "
                 "a busy decode step are lossy. --tp-wire-min-kb moves the floor.",
                 (long long)cfg_.tp_wire_min_kb, (long long)exact_rows);
    }

    for (auto& t : th) t.join();
    /* tp8 loop D163 (DECODE round 130, log only): the follower allocates ~116 MiB a card more than the leader between 'plugins
     * loaded' and 'declared' (START 91: -742 vs -626 MiB; the code objects come later, at the budget's reading) -- this point and
     * 'linked to the peer' split that span into the link, the plugin's declare + kernel init on every rank, and the rest */
    vram_trace("the plugin declared on every rank (kernels selected and initialised)");

    /* Declare always completes and reports the full miss list (spec §1 step 4), after the join and
     * in rank order so lists do not interleave. Printed once when all ranks agree (the normal
     * case); a rank that differs gets its own report. */
    {
        std::vector<MissReport> rep;
        for (auto& r : ranks_) rep.push_back(miss_report(r->program, device_is_host()));
        bool same = true;
        for (size_t i = 1; i < rep.size(); ++i) if (!(rep[i] == rep[0])) same = false;

        for (size_t i = 0; i < rep.size(); ++i) {
            if (same && i > 0) break;
            const std::string who = same && rep.size() > 1 ? fmt("all %zu ranks", rep.size())
                                                           : fmt("rank %d", ranks_[i]->index);
            if (!rep[i].device.empty()) {
                RAD_ERR("%s: %zu device band(s) resolved to no kernel -- a request that lands in "
                        "one of them cannot run:", who.c_str(), rep[i].device.size());
                for (const std::string& l : rep[i].device) RAD_ERR("    %s", l.c_str());
            }
            if (!rep[i].host_only.empty()) RAD_INFO("%s", rep[i].host_only.c_str());
            if (!rep[i].host.empty()) RAD_INFO("%s", rep[i].host.c_str());
        }
        /* A hole refuses startup: the bands come from this run's limits, so a request can land in
         * one, and that step would fail at issue and stop the engine. --debug-graph serves nothing,
         * so it continues to print the graph and reports the holes in its exit status
         * (Engine::dump). */
        /* P3K (29.11.2026, workstation only): RADIANCE_HOST_BUDGET_ONLY=1 on the host backend -- a start that only prices the card budget
         * (the stage layouts of a chain on fake devices of a card's size): the holes are said, not refused, and the start stops right
         * after the VRAM budget report (Engine::plan). Never on a card: device_is_host() and RADIANCE_HOST_DEVICES both required. */
        const bool budget_only = host_budget_only();
        for (const MissReport& m : rep)
            if (!m.device.empty() && !cfg_.debug_graph && !budget_only) {
                if (m.lossy_wire)
                    RAD_ERR("the band(s) above include the lossy wire --tp-wire wht6 asks for, "
                            "which the loaded kernel libraries do not implement at --tp %d; "
                            "--tp-wire exact asks for the exact one", cfg_.tp);
                RAD_ERR("not starting: the kernel libraries loaded have no kernel for the device "
                        "band(s) above, and this model needs them");
                return RAD_E_UNSUPPORTED;
            }
    }
    /* --attn-prefill-fp8 is a permission an exact kernel also satisfies, so whether it acts is
     * read off the resolution: a kernel that implements a lossy leg constrains `prefill_fp8`. A
     * flag nothing takes stops the start rather than serving the exact form under its name. */
    if (cfg_.attn_prefill_fp8 != 0) {
        const std::vector<std::string> rows = prefill_fp8_rows(ranks_[0]->program);
        const char* mode = attn_prefill_fp8_name(cfg_.attn_prefill_fp8);
        if (rows.empty() && !cfg_.debug_graph) {
            RAD_ERR("not starting: --attn-prefill-fp8 %s, but no attention kernel resolved for "
                    "this model takes e4m3 products at its geometry, cache (--kv-cache-dtype %s) "
                    "and kernel libraries; --attn-prefill-fp8 off serves it exactly", mode,
                    cfg_.kv_cache_dtype.c_str());
            return RAD_E_UNSUPPORTED;
        }
        std::string names;
        for (const std::string& r : rows) names += (names.empty() ? "" : ", ") + r;
        RAD_WARN("attention: LOSSY prefill (--attn-prefill-fp8 %s). %s rounded to e4m3 for fp8 "
                 "WMMA in %s, so this process does not compute the same function the exact "
                 "attention does; bands those kernels do not serve stay exact", mode,
                 cfg_.attn_prefill_fp8 == RAD_ATTN_FP8_QK ? "Q.K^T's query is"
                 : cfg_.attn_prefill_fp8 == RAD_ATTN_FP8_PV ? "P.V's probabilities are"
                 : "Q.K^T's query and P.V's probabilities are", names.c_str());
    }
    /* Checkpoint weights that cannot be served as stored cannot be loaded; name them all with the
     * remedy. */
    if (ckpt_src_) {
        const std::vector<std::string> no = ckpt_src_->refused();
        if (!no.empty()) {
            RAD_ERR("%zu weight(s) of %s are not in a form the engine serves as it stands -- "
                    "nothing is quantised at load. Convert the checkpoint to a container with a "
                    "recipe that says what they become (rad-convert --recipe):", no.size(),
                    cfg_.model.c_str());
            for (size_t i = 0; i < no.size() && i < 16; ++i) RAD_ERR("    %s", no[i].c_str());
            if (no.size() > 16) RAD_ERR("    ... and %zu more", no.size() - 16);
            return RAD_E_UNSUPPORTED;
        }
    }
    for (size_t i = 0; i < st.size(); ++i) if (st[i] < 0) return st[i];
    RAD_INFO("declare: %zu ops, %zu weights, %zu buffers, %zu KV groups",
             ranks_[0]->program.ops.size() - 1, ranks_[0]->program.weights.size() - 1,
             ranks_[0]->program.buffers.size() - 1, ranks_[0]->program.kv_groups.size());
    /* Lever VA "emb" (RADIANCE_DS41_EMB_RAM): name the table it makes placeable, at declare, so a
     * host start (--debug-graph) shows it before any placement runs. */
    if (embed_ggml_table()) {
        const Program& p0 = ranks_[0]->program;
        int n = 0;
        for (size_t w = 1; w < p0.weights.size(); ++w)
            if (read_only_by(p0, (rad_weight)w, "embed_lookup_ggml")) {
                ++n;
                RAD_INFO("embedding: '%s' (%s a rank) is read only by embed_lookup_ggml: a token "
                         "embedding table --embedding-placement places (RADIANCE_DS41_EMB_RAM)",
                         p0.weights[w].name.c_str(), humanb(p0.weights[w].stored_bytes).c_str());
            }
        if (!n)
            RAD_INFO("embedding: RADIANCE_DS41_EMB_RAM is set, and no weight is read only by "
                     "embed_lookup_ggml");
    }

    /* The draft head is exactly what the plugin declared (rad_declare_drafter). The core never
     * infers one from weight names or metadata, so third-party drafters need no core changes. */
    const Program& p0 = ranks_[0]->program;
    drafter_       = p0.drafter;
    drafter_name_  = p0.drafter_name;
    drafter_.name  = drafter_name_.c_str();
    if (cfg_.n_spec <= 0) drafter_ = RadDrafterDecl{};
    /* A tree drafter (rad_drafter_tree): its parents plane rides with the proposal. */
    tree_         = drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0 && p0.drafter_tree;
    tree_parents_ = tree_ ? p0.drafter_parents : 0;
    /* ds41-acc: a chain block drafter's confidence plane and alternative branches
     * (rad_drafter_confidence / rad_drafter_alternatives), read on rank 0 (step_state_init). */
    {
        const bool chain = drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0 && !tree_;
        conf_buf_   = chain ? p0.drafter_conf : 0;
        conf_pitch_ = conf_buf_ ? p0.drafter_conf_pitch : 0;
        alt_buf_    = chain ? p0.drafter_alt : 0;
        n_alt_      = alt_buf_ ? p0.drafter_n_alt : 0;
        alt_pitch_  = alt_buf_ ? p0.drafter_alt_pitch : 0;
        /* A test source of logits for a drafter that declares no plane: RADIANCE_DEBUG_DRAFT_CONF
         * (any value) gives every proposal a hashed logit on the host, so the gate's path -- the wait
         * before the step issued ahead, the cut, the publish -- runs on any chain block drafter. */
        conf_dbg_ = chain && !conf_buf_ && std::getenv("RADIANCE_DEBUG_DRAFT_CONF") != nullptr;
        if (conf_dbg_) {
            conf_pitch_ = drafter_.depth;
            RAD_WARN("RADIANCE_DEBUG_DRAFT_CONF: drafter '%s' proposals get hashed confidence logits "
                     "(a test of the dspark_conf gate's path, not a confidence head)", drafter_.name);
        }
    }
    /* --draft-short-from auto: a chain keeps its own block, a tree runs its short block from two
     * decoding sequences on. Its nodes are verify rows every drafting sequence pays for, which a
     * wide tree's extra nodes repay at one sequence and not at many. */
    short_from_    = cfg_.draft_short_from >= 0 ? cfg_.draft_short_from : (tree_ ? 2 : 0);
    drafter_short_ = drafter_.kind == RAD_DRAFT_BLOCK && short_from_ > 0
                   ? p0.drafter_short_block : 0;
    if (cfg_.draft_short_from > 0 && drafter_.kind == RAD_DRAFT_NONE)
        RAD_WARN("--draft-short-from %lld: this deployment runs no drafter, so there is no block "
                 "to shorten", (long long)cfg_.draft_short_from);
    else if (cfg_.draft_short_from > 0 && !drafter_short_)
        RAD_WARN("--draft-short-from %lld: '%s' %s", (long long)cfg_.draft_short_from,
                 drafter_name_.c_str(),
                 drafter_.kind == RAD_DRAFT_BLOCK ? "declares no shorter block, so it keeps its own"
                                                  : "is a serial head, which proposes no block");
    if (drafter_short_ && tree_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), a tree of %lld node(s) over it", (long long)short_from_,
                 drafter_name_.c_str(), (long long)drafter_short_,
                 (long long)std::min<int64_t>(drafter_.depth, drafter_short_ - 1));
    else if (drafter_short_)
        RAD_INFO("speculation: from %lld decoding sequences on, '%s' runs its short block of %lld "
                 "row(s), %lld token(s)", (long long)short_from_,
                 drafter_name_.c_str(),
                 (long long)drafter_short_,
                 (long long)(drafter_short_ - ((drafter_.block > 0 ? drafter_.block
                                                                   : drafter_.depth + 1) -
                                               drafter_.depth)));
    /* tp8 loop D19: RADIANCE_DRAFT_SHORT_TIERS=N:S[,N:S...] -- several short blocks, picked by load (Engine::block_shape):
     * each S one the drafter declared (rad_drafter_short_block, once a length); a chain block drafter only. It replaces
     * --draft-short-from's one tier; unset, nothing here changes. */
    short_tiers_.clear();
    if (const char* v = std::getenv("RADIANCE_DRAFT_SHORT_TIERS"); v && *v) {
        std::vector<std::pair<int64_t, int64_t>> tv;
        std::string why;
        if (drafter_.kind != RAD_DRAFT_BLOCK || tree_) {
            RAD_WARN("RADIANCE_DRAFT_SHORT_TIERS=%s: '%s' is not a chain block drafter; ignored (tp8 loop D19)", v,
                     drafter_name_.c_str());
        } else if (Scheduler::parse_short_tiers(v, &tv, &why) < 0) {
            RAD_WARN("RADIANCE_DRAFT_SHORT_TIERS=%s: %s; ignored (tp8 loop D19)", v, why.c_str());
        } else {
            std::string s;
            for (const auto& t : tv) {
                const auto& dl = p0.drafter_short_blocks;
                if (std::find(dl.begin(), dl.end(), t.second) == dl.end()) {
                    RAD_WARN("RADIANCE_DRAFT_SHORT_TIERS: '%s' declares no short block of %lld row(s); the tier from %lld "
                             "decoding sequences is dropped (tp8 loop D19)", drafter_name_.c_str(), (long long)t.second,
                             (long long)t.first);
                    continue;
                }
                ShortTier z;
                z.from = t.first;
                z.block = t.second;
                short_tiers_.push_back(z);
                s += fmt("%s%lld row(s) = %lld token(s) from %lld decoding sequences", s.empty() ? "" : ", ",
                         (long long)z.block,
                         (long long)(z.block - ((drafter_.block > 0 ? drafter_.block : drafter_.depth + 1) - drafter_.depth)),
                         (long long)z.from);
            }
            if (!short_tiers_.empty()) {
                drafter_short_ = short_tiers_.front().block;
                RAD_INFO("speculation: short block tiers (RADIANCE_DRAFT_SHORT_TIERS, tp8 loop D19): '%s' runs %s; below "
                         "them its own block of %lld (--draft-short-from is not read)", drafter_name_.c_str(), s.c_str(),
                         (long long)(drafter_.block > 0 ? drafter_.block : drafter_.depth + 1));
            } else {
                RAD_WARN("RADIANCE_DRAFT_SHORT_TIERS=%s: no tier left; --draft-short-from serves as before (tp8 loop D19)", v);
            }
        }
    }
    /* tp8 loop D23 (fn4 draft_short_blk): the short block lengths the switch may pick -- the drafter's declared ones, only
     * while a short block is served at all (a tier, or --draft-short-from); none otherwise, so every N > 0 is refused */
    {
        uint64_t m = 0;
        if (drafter_short_ > 0) {
            for (const int64_t sb : p0.drafter_short_blocks)
                if (sb >= 1 && sb < 63) m |= 1ull << sb;
            if (drafter_short_ < 63) m |= 1ull << drafter_short_;
        }
        fn4::short_register(m);
        if (m) {
            std::string l;
            for (int k = 1; k < 63; ++k)
                if ((m >> k) & 1) l += fmt("%s%d", l.empty() ? "" : ", ", k);
            RAD_INFO("speculation: fn4 draft_short_blk may run '%s''s short block of %s row(s) a sequence in place of the "
                     "start's %lld (tp8 loop D23; 0 = the start's)", drafter_name_.c_str(), l.c_str(),
                     (long long)drafter_short_);
        }
    }
    /* tp8 loop H1 (lever TI's source): the CONV window's source at a row inside a step is the SERVING architecture's
     * rad_ckpt_conv_src. fn4's hook scan took the first loaded object exporting rad_fn4_switch, so deepseek41.so loaded beside
     * another serving plugin answered the engine's probe 'capable' and then gave no ids (the host llama with a CONV group under
     * lever TI stopped at its first in-chunk snapshot); a serving plugin without the export now answers 0 (TI acts as 0). With
     * deepseek41 serving: the same function as before. */
    if (const Plugin* ap = rad_tools_registry().plugin(plugins_.arch_plugin); ap && ap->handle) {
        dlerror();
        void* f = dlsym(ap->handle, "rad_ckpt_conv_src");
        int (*fn)(int, const void**, int*) = nullptr;
        if (f && !dlerror()) std::memcpy(&fn, &f, sizeof f);
        fn4::set_ckpt_conv_arch(fn);
    }
    /* DRAFTER track round 11, lever DHD: RADIANCE_DRAFT_HEAD_CUT=1 -- a chain block drafter whose every row proposes
     * (block = depth, DSpark's convention) runs its head on the first D rows of each block only, D = the head depth in
     * force (Engine::issue_block_drafter); unset, nothing here changes. */
    head_cut_ = false;
    if (const char* v = std::getenv("RADIANCE_DRAFT_HEAD_CUT"); v && *v && std::strcmp(v, "0")) {
        /* tp8 loop D82: the cut query pass (n_out = sequences x D at the drafter's own block) is the ARCHITECTURE plugin's
         * to serve, so the env is taken only where that plugin says it serves one: it exports rad_draft_head_cut_ok()
         * and it returns > 0 after its declare (deepseek41: its DSpark). Any other plugin's block drafter (the llama arch's
         * DSpark of the host fixtures, gemma / qwen / nemotron's) would stop the engine at the first cut pass (the
         * reference dflash_select refuses M = sequences x D) -- one W line, no cut: the drafter runs whole blocks. */
        int cut_ok = -1;
        if (const Plugin* ap = rad_tools_registry().plugin(plugins_.arch_plugin); ap && ap->handle) {
            dlerror();
            void* f = dlsym(ap->handle, "rad_draft_head_cut_ok");
            if (f && !dlerror()) {
                int (*fn)(void) = nullptr;
                std::memcpy(&fn, &f, sizeof f);
                cut_ok = fn ? fn() : -1;
            }
        }
        if (drafter_.kind != RAD_DRAFT_BLOCK || tree_ || drafter_.block != drafter_.depth)
            RAD_WARN("RADIANCE_DRAFT_HEAD_CUT=%s: '%s' is not a chain block drafter whose every row proposes (block %lld, "
                     "depth %lld); ignored (lever DHD)", v, drafter_name_.c_str(), (long long)drafter_.block,
                     (long long)drafter_.depth);
        else if (cut_ok <= 0)
            RAD_WARN("RADIANCE_DRAFT_HEAD_CUT=%s: the architecture plugin '%s' %s; ignored, '%s' runs whole blocks (lever DHD, "
                     "tp8 loop D82)", v, plugins_.arch_plugin.c_str(),
                     cut_ok < 0 ? "serves no cut query pass (it exports no rad_draft_head_cut_ok)"
                                : "declared no cut query pass (rad_draft_head_cut_ok 0)",
                     drafter_name_.c_str());
        else {
            head_cut_ = true;
            RAD_INFO("speculation: lever DHD (RADIANCE_DRAFT_HEAD_CUT): while fn4 draft_head_cut is 1, '%s''s query pass at "
                     "its own block of %lld runs its head on the first D rows of each block, D = the head depth in force (no "
                     "cut while draft_sample >= 1, at a short block, or before the first depth is chosen)",
                     drafter_name_.c_str(), (long long)drafter_.block);
        }
    }
    /* RADIANCE_DRAFT_FORCE_AL (core/sched/force_al.h; Qwen loop round 46, QUEUE Q88, COORD 13:17 23.11.: AgentX's
     * synthetic acceptance): MEASUREMENT ONLY -- a chain verify accepts AL - 1 drafts on average instead of the agreed
     * ones; never a served form. Unset (or empty / "0"), nothing here or on the step path changes. */
    fal_ = ForceAl{};
    Scheduler::fal_eos_bit = false;
    if (const char* v = std::getenv("RADIANCE_DRAFT_FORCE_AL"); v && *v && std::strcmp(v, "0")) {
        ForceAl f;
        std::string why, desc;
        if (!fal_parse(v, &f, &why, &desc)) {
            RAD_ERR("RADIANCE_DRAFT_FORCE_AL=%s: %s (one AL for every depth, e.g. 2.47, or DEPTH:AL pairs, e.g. "
                    "1:1.65,2:2.06,3:2.32,4:2.47)", v, why.c_str());
            return RAD_E_INVAL;
        }
        if (tree_) {
            RAD_ERR("RADIANCE_DRAFT_FORCE_AL=%s: drafter '%s' proposes trees; the forced acceptance covers a chain "
                    "verify only", v, drafter_name_.c_str());
            return RAD_E_UNSUPPORTED;
        }
        /* tp8 DRAFTER round 157 (COORD 22:21, DS AGENTX IMAGE): the two-node pipeline takes it on the leader. Every
         * verify's count is decided there -- the leader's card (ADV_ACCEPT, which ADV_TRUNK and the drafter's query pass
         * continue from) and its host (collect_step), agreeing as one process's do (finish_*_drafter refuses a step where
         * they differ). The follower runs no advance and no acceptance (engine_node.cpp): its passes take the rows and the
         * X1 token ids the leader ships, as they do for the agreed count. */
        if (pp_follower()) {
            RAD_INFO("RADIANCE_DRAFT_FORCE_AL=%s: the leader's setting -- this follower runs no acceptance (every verify's "
                     "count is the leader's card's and host's; its passes take the rows the leader ships)", v);
        } else if (drafter_.kind == RAD_DRAFT_NONE && cfg_.spec_ngram <= 0) {
            RAD_WARN("RADIANCE_DRAFT_FORCE_AL=%s: this deployment drafts nothing (--num-speculative-tokens 0); ignored", v);
        } else {
            if (const char* sd = std::getenv("RADIANCE_DRAFT_FORCE_SEED"); sd && *sd)
                f.seed = (uint32_t)std::strtoul(sd, nullptr, 0);
            else
                f.seed = 0x51ed5eedu;
            if (const char* ct = std::getenv("RADIANCE_DRAFT_FORCE_AL_CUT"); ct && !std::strcmp(ct, "0")) f.nocut = 1;
            fal_ = f;
            Scheduler::fal_eos_bit = true;   /* F77: a request under ignore_eos is never cut at a drafted stop token */
            for (auto& rk : ranks_) {
                rk->sampler.set_no_spec_under_grammar(true);
            }
            RAD_WARN("RADIANCE_DRAFT_FORCE_AL=%s: MEASUREMENT ONLY, the answers are not the model's -- a chain verify of d "
                     "drafts accepts floor(AL - 1) of them and one more with probability frac(AL - 1) (vLLM's "
                     "minimum-variance schedule; at most d), as drafted, then the target's token after them; the draw "
                     "hashes (step, sequence slot, seed 0x%08x). AL by the verify's draft count: %s. %s A request "
                     "whose grammar constrains drafts nothing. The realized AL is logged every 16,384 verifies and at the stop",
                     v, f.seed, desc.c_str(),
                     f.nocut ? "RADIANCE_DRAFT_FORCE_AL_CUT=0: no stop-token cut inside a forced verify (every drawn draft "
                               "counts, as vLLM counts; a stop token inside the step does not end it)."
                             : "A stop token among the emitted tokens ends the verify there only where it ends the request (not "
                               "under ignore_eos; the cut is counted).");
        }
    }
    if (tree_)
        RAD_INFO("speculation: '%s' proposes a tree of %d node(s); each verify follows the deepest "
                 "path the target agrees with, and that path's K and V move into place",
                 drafter_.name, drafter_.depth);
    /* --spec-ngram asked the plugin to leave its head out (RadBuildCtx::draft_head_off). One that
     * declared it anyway would hold its weights and passes for nothing, so startup stops. */
    if (cfg_.spec_ngram > 0 && drafter_.kind != RAD_DRAFT_NONE) {
        RAD_ERR("--spec-ngram %d: the '%s' plugin declared its draft head '%s' although the "
                "deployment drafts by prompt lookup alone (it does not read "
                "RadBuildCtx::draft_head_off). Use --num-speculative-tokens N instead: the head "
                "drafts and prompt lookup fills in for any sequence it declines",
                cfg_.spec_ngram, plugins_.arch_plugin.c_str(), drafter_.name);
        return RAD_E_UNSUPPORTED;
    }
    if (drafter_.kind != RAD_DRAFT_NONE) {
        /* A zero proposal handle means the sampler's token buffer: the head's logits go through
         * the ordinary sampler chain. */
        RAD_INFO("speculation: %s",
                 drafter_.kind == RAD_DRAFT_BLOCK
                 ? fmt("'%s' proposes %d token(s) in ONE block pass over %lld row(s) (mask id %d, "
                       "window %lld); prompt lookup fills in for any sequence it declines",
                       drafter_.name, drafter_.depth, (long long)drafter_.block,
                       (int)drafter_.mask_token, (long long)drafter_.window).c_str()
                 : fmt("'%s' drafts %d token(s) a step in %d serial pass(es); prompt lookup fills "
                       "in for any sequence it declines",
                       drafter_.name, drafter_.depth, drafter_.depth).c_str());
    } else if (cfg_.n_spec > 0 && cfg_.spec_ngram > 0) {
        /* The probe still names the container's head (its stated depth) though nothing declared it. */
        RadArchProbe pb{};
        (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
        RAD_INFO("speculation: prompt lookup only (--spec-ngram %d) -- %s", cfg_.spec_ngram,
                 pb.draft_depth > 0 ? "the container's draft head is left out: not declared, loaded or placed"
                                    : "this container declares no draft head");
    } else if (cfg_.n_spec > 0) {
        RAD_INFO("speculation: prompt lookup only -- this container declares no draft head");
    }
    probe_arena_levels();
    if (!ranks_.empty()) debug_vram_report(ranks_[0]->program, ranks_[0]->arena_levels, cfg_);
    return RAD_OK;
}

/* RADIANCE_DEBUG_VRAM=1: rank 0's VRAM terms the VA levers move, in bytes, at the end of declare -- so a
 * host start (--debug-graph, no card) shows them: the activation arena's full plan and levels with
 * their largest transients ("arena"), the router and compressor projections' stored bytes ("bf16"),
 * the token table the embedding placement can move ("emb"), the expert floor's spare slab and the
 * shadow count it was sized with ("shadow"), and the expert prefetch's ring and buffers ("xpoff").
 * Nothing here is used by the engine. */
static void debug_vram_report(const Program& P, const std::vector<ArenaLevel>& levels, const Config& cfg) {
    /* RADIANCE_DEBUG_GRAPH_ALIAS=name[,name...] (a debug aid; unset: nothing here): at every arena level, each named
     * transient's bytes and the transients of disjoint live range that share them (--debug-graph prints the full plan's;
     * tp8 loop FINDINGS F43) */
    if (const char* al = getenv("RADIANCE_DEBUG_GRAPH_ALIAS"); al && *al) {
        const std::string want = std::string(",") + al + ",";
        for (const ArenaLevel& lv : levels)
            for (size_t i = 1; i < P.buffers.size() && i < lv.offset.size(); ++i) {
                const BufferInfo& a = P.buffers[i];
                if (want.find("," + a.name + ",") == std::string::npos || lv.offset[i] < 0) continue;
                const int64_t ao = lv.offset[i], ab = buffer_bytes(lv.decl[i]);
                std::string o;
                int n = 0;
                for (size_t j = 1; j < P.buffers.size() && j < lv.offset.size(); ++j) {
                    const BufferInfo& b = P.buffers[j];
                    if (j == i || lv.offset[j] < 0 || b.decl.domain != a.decl.domain) continue;
                    const int64_t bo = lv.offset[j], bb = buffer_bytes(lv.decl[j]);
                    if (bo + bb <= ao || ao + ab <= bo) continue;
                    o += fmt(" %s [%d,%d]", b.name.c_str(), b.first_def, b.last_use);
                    ++n;
                }
                RAD_INFO("alias (RADIANCE_DEBUG_GRAPH_ALIAS) level %lld rows: %s %lld B live [%d,%d] @ %lld shares its bytes "
                         "with %d:%s", (long long)lv.rows, a.name.c_str(), (long long)ab, a.first_def, a.last_use,
                         (long long)ao, n, o.c_str());
            }
    }
    const char* d = getenv("RADIANCE_DEBUG_VRAM");
    if (!(d && *d && std::strcmp(d, "0") != 0)) return;
    auto top = [&](const ArenaLevel* lv) {
        std::vector<std::pair<int64_t, size_t>> b;
        for (size_t i = 1; i < P.buffers.size(); ++i) {
            const BufferInfo& bi = P.buffers[i];
            if (bi.decl.kind != RAD_BUF_TRANSIENT || bi.decl.domain == RAD_DOMAIN_HOST) continue;
            b.emplace_back(lv ? buffer_bytes(lv->decl[i]) : bi.bytes, i);
        }
        std::sort(b.begin(), b.end(), [](const std::pair<int64_t, size_t>& x, const std::pair<int64_t, size_t>& y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
        int64_t sum = 0;
        for (const auto& e : b) sum += e.first;
        std::string o = fmt("%zu transients, %lld B unshared; largest:", b.size(), (long long)sum);
        for (size_t k = 0; k < b.size() && k < 8; ++k)
            o += fmt(" %s %lld", P.buffers[b[k].second].name.c_str(), (long long)b[k].first);
        return o;
    };
    RAD_INFO("vram (RADIANCE_DEBUG_VRAM) arena: full plan %lld rows, end %lld B, fixed %lld B; %s",
             (long long)cfg.max_tok, (long long)P.arena_bytes, (long long)P.arena_fixed_bytes, top(nullptr).c_str());
    for (const ArenaLevel& lv : levels)
        RAD_INFO("vram (RADIANCE_DEBUG_VRAM) arena: level %lld rows, end %lld B (%lld B below the full plan's end); %s",
                 (long long)lv.rows, (long long)lv.end, (long long)(P.arena_bytes - lv.end), top(&lv).c_str());
    int64_t router = 0, comp = 0, emb = 0;
    int n_router = 0, n_comp = 0, n_emb = 0;
    std::string emb_names;
    for (size_t w = 1; w < P.weights.size(); ++w) {
        const WeightInfo& wi = P.weights[w];
        if (wi.name.find(".glm_router.weight") != std::string::npos) { router += wi.stored_bytes; ++n_router; }
        if (wi.name.find("attn_compressor_kvg") != std::string::npos) { comp += wi.stored_bytes; ++n_comp; }
        if (is_embedding_table(P, (rad_weight)w)) {
            emb += wi.stored_bytes;
            ++n_emb;
            emb_names += (emb_names.empty() ? "" : ",") + wi.name;
        }
    }
    RAD_INFO("vram (RADIANCE_DEBUG_VRAM) bf16: %d router projections %lld B, %d compressor kv|gate projections %lld B",
             n_router, (long long)router, n_comp, (long long)comp);
    RAD_INFO("vram (RADIANCE_DEBUG_VRAM) emb: %d token embedding table(s) the placement flag moves, %lld B (%s)",
             n_emb, (long long)emb, emb_names.empty() ? "none" : emb_names.c_str());
    /* The expert slab classes as weight_footprint forms them -- a unit a (layer, expert), its weights
     * each aligned, the unit rounded to RAD_ALIGN_UNIT, a class a stride -- counted from the weights
     * themselves: on the host backend no device kernel reads an expert, so weight_footprint maps them
     * all and sees none. */
    std::map<std::pair<int32_t, int32_t>, int64_t> unit;
    int64_t nl = P.meta.n_layers;
    for (size_t w = 1; w < P.weights.size(); ++w) {
        const WeightInfo& wi = P.weights[w];
        if (wi.decl.group.expert < 0 || wi.decl.group.layer < 0) continue;
        nl = std::max(nl, (int64_t)wi.decl.group.layer + 1);
        int64_t& b = unit[{ wi.decl.group.layer, wi.decl.group.expert }];
        b = align_up(b, wi.align > 0 ? wi.align : (int64_t)RAD_ALIGN_UNIT) + weight_bytes(wi);
    }
    std::map<int64_t, int64_t> classes;   /* stride -> units */
    int64_t unit_max = 0;
    for (const auto& u : unit) {
        const int64_t st = align_up(u.second, (int64_t)RAD_ALIGN_UNIT);
        ++classes[st];
        unit_max = std::max(unit_max, st);
    }
    const int sh = place_shadow_slots();
    int64_t spare = 0, spare32 = 0;
    std::string cls;
    for (const auto& c : classes) {
        spare += (int64_t)(sh + RAD_PLACE_STAGE_RING) * c.first + RAD_ALIGN_UNIT;
        spare32 += (int64_t)(RAD_PLACE_SHADOW_SLOTS + RAD_PLACE_STAGE_RING) * c.first + RAD_ALIGN_UNIT;
        cls += fmt("%s%lld x %lld B", cls.empty() ? "" : ", ", (long long)c.second, (long long)c.first);
    }
    RAD_INFO("vram (RADIANCE_DEBUG_VRAM) shadow: %d shadow slots a class at most; %zu expert slab class(es) (%s); the expert "
             "floor's spare slab %lld B (%lld B at the shipped %d)",
             sh, classes.size(), cls.c_str(), (long long)spare, (long long)spare32, RAD_PLACE_SHADOW_SLOTS);
    const int64_t xp = unit_max > 0 && !xprefetch_env_off() ? xp_device_bytes(unit_max, nl) : 0;
    RAD_INFO("vram (RADIANCE_DEBUG_VRAM) xpoff: the expert prefetch's ring and buffers %lld B over %lld routed layers "
             "(the largest unit %lld B)%s",
             (long long)xp, (long long)nl, (long long)unit_max,
             xprefetch_env_off() ? " (RADIANCE_XPREFETCH off: none, and no DMA queue)" : "");
    /* Lever KVWIN: each fixed-window group's page and its pool on a card -- KVManager::window_pool_cap's blocks,
     * max_seqs x (window_blocks + 1) + ceil(max_tok / block), window_blocks = ceil(window / block) + 1 -- and the
     * window a checkpoint slot carries (window_blocks pages), from the declared group. */
    for (size_t g = 1; g < P.kv_groups.size(); ++g) {
        const KVGroupInfo& gi = P.kv_groups[g];
        if (gi.decl.kind != RAD_KV_WINDOW || gi.block_size <= 0 || gi.decl.window <= 0) continue;
        const int64_t bs = gi.block_size, wbl = (gi.decl.window + bs - 1) / bs + 1;
        const int64_t cap = (cfg.max_seqs > 0 ? cfg.max_seqs : 1) * (wbl + 1) +
                            KVManager::window_steps(cfg) * (cfg.max_tok > 0 ? (cfg.max_tok + bs - 1) / bs : 0);
        const int64_t slot = gi.layers.empty() ? 0 : gi.bytes_per_block / bs / (int64_t)gi.layers.size();
        RAD_INFO("vram (RADIANCE_DEBUG_VRAM) kvwin: group '%s' %zu layer(s), %lld B a key and layer, %lld B a block of %lld; "
                 "pool cap %lld blocks = %lld B a card%s; %lld B of window a checkpoint slot",
                 gi.name.c_str(), gi.layers.size(), (long long)slot, (long long)gi.bytes_per_block, (long long)bs,
                 (long long)cap, (long long)(cap * gi.bytes_per_block), gi.zero ? " (zero on this rank)" : "",
                 (long long)(wbl * gi.bytes_per_block));
    }
}

/* The mebibyte between a level's highest buffer and the memory above it, which is lent or holds
 * the stager's ring: what a kernel writes past the rows it was given lands there rather than in
 * an expert's weights. */
static constexpr int64_t kArenaGuard = 1ll << 20;

/* The activation arena's smaller levels, sized by the plugin itself.
 *
 * Activations are declared for the largest step, but a decode step uses a few dozen of a prefill
 * chunk's rows, leaving most of the arena idle. The plugin declares again at smaller step sizes
 * (RadBuildCtx::shape_probe), since only its shape rules know how each buffer scales; each answer
 * with the same buffers and fewer rows becomes a level: same fixed region, transients packed lower,
 * the arena above them free while steps stay that small.
 *
 * The smallest level is at least 256 rows. A tiled kernel may write padding rows of its last tile;
 * the real size is a multiple of every tile, and levels keep that property so padding never
 * reaches the next buffer or past the level's end. Each level is 4x the one below, up to the chunk.
 *
 * Under --prefill-span there is one level more, at the shared budget (prefill_shared_tok). The
 * full plan is sized for a spanned step, which only a prefill alone in its step takes; every other
 * step is at most the shared size, and at this level the span's extra rows are lent.
 *
 * A refused level is simply dropped. */
/* Lever COU (tp8 loop D165, RADIANCE_AQL_CODE_USE=1; log only): at most once a minute (arena_tick, both nodes), every card's
 * code objects by load and use (aql_code_use) and, when it changed, the node's modules that no card here has launched a kernel
 * of, as the RADIANCE_AQL_PRELOAD_SKIP value that would leave them unloaded at the next start of this form (per node: the leader
 * runs the drafter and the head, the follower neither). A module none of whose kernels ran in the cells so far may still be
 * needed by a cell not run yet: the list is a reading, and a skipped module that is used loads at its first launch and says so. */
void Engine::cou_note(uint64_t now_ns) {
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    if (cou_mode_ == 0) return;
    if (cou_line_ns_ == 0) { cou_line_ns_ = now_ns; return; }
    if (now_ns - cou_line_ns_ < 60ull * 1000000000ull) return;
    cou_line_ns_ = now_ns;
    cou_line("so far");
#else
    (void)now_ns;
#endif
}

void Engine::cou_line(const char* when) {
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    if (cou_mode_ == 0 || ranks_.empty()) return;
    std::string cards;
    std::map<uint64_t, std::pair<int, AqlModuleRef>> never;   /* key -> cards it is never-launched on, the module */
    int ncards = 0;
    for (auto& r : ranks_) {
        AqlCodeUse u;
        std::vector<AqlModuleRef> nv;
        if (aql_code_use(r->device, &u, &nv) != RAD_OK) continue;
        ++ncards;
        cards += fmt("%scard %d: %lld loaded (%s), %lld launched a kernel (%s), %lld never (%s)", cards.empty() ? "" : "; ",
                     r->device, (long long)u.loaded, humanb(u.loaded_bytes).c_str(), (long long)u.used, humanb(u.used_bytes).c_str(),
                     (long long)(u.loaded - u.used), humanb(u.loaded_bytes - u.used_bytes).c_str());
        if (u.skipped > 0)
            cards += fmt(", %lld skipped at start (%s), %lld of them loaded since", (long long)u.skipped,
                         humanb(u.skipped_bytes).c_str(), (long long)u.skipped_late);
        for (AqlModuleRef& m : nv) {
            auto it = never.find(m.key);
            if (it == never.end()) never.emplace(m.key, std::make_pair(1, std::move(m)));
            else ++it->second.first;
        }
    }
    if (ncards == 0) return;
    /* never launched on ANY card of this node (a module some card launched stays in the preload) */
    std::vector<const AqlModuleRef*> all;
    int64_t all_bytes = 0;
    uint64_t sig = 1469598103934665603ull;
    for (const auto& kv : never)
        if (kv.second.first == ncards) {
            all.push_back(&kv.second.second);
            all_bytes += kv.second.second.bytes;
            sig = (sig ^ kv.first) * 1099511628211ull;
        }
    std::sort(all.begin(), all.end(), [](const AqlModuleRef* a, const AqlModuleRef* b) {
        return a->bytes != b->bytes ? a->bytes > b->bytes : a->key < b->key;
    });
    RAD_INFO("code objects (lever COU, RADIANCE_AQL_CODE_USE=1, tp8 loop D165) %s: %s; never launched on any of this node's %d "
             "card(s): %lld module(s), %s a card", when, cards.c_str(), ncards, (long long)all.size(), humanb(all_bytes).c_str());
    if (sig == cou_sig_) return;
    cou_sig_ = sig;
    std::string keys, named;
    for (const AqlModuleRef* m : all) {
        keys += fmt("%s%012llx", keys.empty() ? "" : ",", (unsigned long long)m->key);
        named += fmt("%s%012llx %s %s", named.empty() ? "" : "; ", (unsigned long long)m->key, humanb(m->bytes).c_str(),
                     m->name.c_str());
    }
    RAD_INFO("code objects (lever COU) %s: the modules no card of this node has launched a kernel of, by size: %s", when,
             named.empty() ? "none" : named.c_str());
    if (!keys.empty())
        RAD_INFO("code objects (lever COU) %s: RADIANCE_AQL_PRELOAD_SKIP=%s (this node, %s a card; a reading of the cells so far)",
                 when, keys.c_str(), humanb(all_bytes).c_str());
#else
    (void)when;
#endif
}

void Engine::probe_arena_levels() {
    for (auto& r : ranks_) r->arena_levels.clear();
    RadArchProbe pb{};
    (void)rad_tools_probe(plugins_, meta_, &pb, cfg_.image_gen_max_pixels, cfg_.image_gen_max_refs);
    arena_brg_rows_.clear();
    arena_brp_rows_.clear();
    arena_brl_skip_.clear();   /* lever BRL (tp8 loop D173): filled with the levels' lends at start */
    const char* brg_env = getenv("RADIANCE_PP_ARENA_RUNGS");   /* lever BRG (tp8 loop D163), below */
    if (brg_env && !*brg_env) brg_env = nullptr;
    if (brg_env && (!pp_on() || pp_leader())) {
        RAD_WARN("RADIANCE_PP_ARENA_RUNGS=%s (lever BRG, tp8 loop D163) is a pipeline follower's: ignored on %s (lever SA's "
                 "place is the span level's there)", brg_env, pp_on() ? "the leader" : "one node");
        brg_env = nullptr;
    }
    const char* brp_env = getenv("RADIANCE_PP_ARENA_RUNGS_HIGH");   /* lever BRP (tp8 loop D172), below */
    if (brp_env && !*brp_env) brp_env = nullptr;
    if (brp_env && !pp_on()) {
        RAD_WARN("RADIANCE_PP_ARENA_RUNGS_HIGH=%s (levers BRP / BRL, tp8 loop D172 / D173) is a pipeline node's: ignored on one node",
                 brp_env);
        brp_env = nullptr;
    }
    if (!pb.shape_probe_ok) {
        RAD_INFO("activation arena: not lent -- the '%s' plugin does not declare at a smaller step "
                 "size (RadArchProbe::shape_probe_ok)", plugins_.arch_plugin.c_str());
        if (brg_env)
            RAD_INFO("RADIANCE_PP_ARENA_RUNGS=%s (lever BRG, tp8 loop D163) has nothing to do here: the arena has one level",
                     brg_env);
        if (brp_env)
            RAD_INFO("RADIANCE_PP_ARENA_RUNGS_HIGH=%s (lever BRP, tp8 loop D172) has nothing to do here: the arena has one level",
                     brp_env);
        return;
    }
    int64_t lo = 1;
    const int64_t rows_min = cfg_.max_seqs * (1 + std::max(cfg_.n_spec, 0));
    while (lo < rows_min) lo <<= 1;
    lo = std::max<int64_t>(lo, 256);
    std::vector<int64_t> want;
    /* RADIANCE_ARENA_LEVEL_MAX (rows; unset or 0: every rung): the ladder stops at that many rows,
     * the span's shared level apart. A rung just under the chunk (4096 at --max-num-batched-tokens
     * 4160) lends almost nothing more than the full plan, but its steps find the prefill stager's
     * ring lent (stager.h: the stager arms only above every smaller level), so the commonest lone
     * prefill chunk runs unstaged; without the rung such a step takes the full plan and is staged. */
    int64_t lv_max = 0;
    if (const char* e = getenv("RADIANCE_ARENA_LEVEL_MAX"); e && *e) lv_max = std::max<int64_t>(0, std::atoll(e));
    for (int64_t R = lo; R < cfg_.max_tok; R *= 4)
        if (lv_max <= 0 || R <= lv_max) want.push_back(R);
    /* RADIANCE_DS41_ARENA_DECODE_ROWS=<rows> (lever VA "arena"; unset: no such rung): one rung below
     * the 256-row floor, for decode and verify steps of at most <rows> rows (arena_step's need:
     * sequences x (1 + speculative depth) at decode), so the arena above it is lent to the expert
     * slab while steps stay that small. The floor guards against a kernel writing its last tile's
     * padding rows past a level; below it the rows must be proven per model, so the rung is offered
     * to deepseek41 only, at the rows its kernels were audited for (arena_decode_rows_ok: 8..64),
     * and the plugin sizes its indexer plane by the level (deepseek41.cpp ds41_arena_decode_rows). */
    /* Lever Z0-A (ds41-z0): the variable takes a list ("8,48"), one rung a value. The largest is the rung
     * today's decode and verify steps take (arena_dec_max_); a smaller one is chosen only under fn4
     * arena_d0 1, by a step that verifies nothing and runs no head (arena_step). One value = today. */
    arena_dec_max_ = 0;
    arena_dec_rungs_ = 0;
    if (const char* e = getenv("RADIANCE_DS41_ARENA_DECODE_ROWS"); e && *e) {
        std::string junk;
        const std::vector<int64_t> rs = arena_decode_rows_list(e, &junk);
        if (!junk.empty())
            RAD_WARN("activation arena: RADIANCE_DS41_ARENA_DECODE_ROWS=%s: '%s' is not a row count; ignored", e,
                     junk.c_str());
        for (const int64_t R : rs) {
            std::string bad;
            if (plugins_.arch_plugin != "deepseek41")
                bad = fmt("the '%s' plugin's kernels were not audited for it (deepseek41 only)",
                          plugins_.arch_plugin.c_str());
            else if (!arena_decode_rows_ok(R, lo, &bad)) {}
            else {
                if (std::find(want.begin(), want.end(), R) == want.end()) {
                    want.push_back(R);
                    std::sort(want.begin(), want.end());
                }
                arena_dec_max_ = std::max(arena_dec_max_, R);
                ++arena_dec_rungs_;
            }
            if (!bad.empty())
                RAD_WARN("activation arena: RADIANCE_DS41_ARENA_DECODE_ROWS=%s: %lld rows is not used -- %s", e,
                         (long long)R, bad.c_str());
        }
    }
    arena_span_rows_ = 0;
    const int64_t span_rows = cfg_.prefill_span > 1 ? prefill_shared_tok(cfg_) : 0;
    if (span_rows >= lo && span_rows < cfg_.max_tok &&
        std::find(want.begin(), want.end(), span_rows) == want.end()) {
        want.push_back(span_rows);
        std::sort(want.begin(), want.end());
    }
    /* tp8 loop D163 (lever BRG, DECODE round 130; RADIANCE_PP_ARENA_RUNGS=<rows>[,<rows>...] at a pipeline FOLLOWER's start, unset =
     * today): more rungs between the ladder's, each a multiple of 256 rows above the first rung and below the span's shared level
     * (else the chunk; arena_rung_rows_ok), so a pass of fewer rows than the next rung up runs at a smaller level and the arena lends the expert
     * slab what lies above it. Why (FINDINGS DECODE NOTE 07:5x 27.11., the follower's VRAM term by term on START 88 / 91): the
     * follower binds c16 / c32 in BG stretches and a BG newcomer's body reads its pooled units in place; 64 of START 88's 110
     * newcomers over 256 rows had 1,025 .. 2,112 rows and ran at the 2,112 level, whose loan on follower card 0 is 1.80 GiB against
     * 2.20 at 1,024 rows and 2.98 at <= 48 -- with rungs at 1,280 / 1,536 a body of 1,025 .. 1,536 rows keeps ~0.2-0.3 GiB a card more
     * of it (~50-70 units a rank). A leader ignores it: there lever SA's place is the span level's (stage_short steps of 1,025 ..
     * 2,112 rows), which a smaller rung would take those steps off; one node (no pipeline) ignores it too. Placement only (rule A):
     * a level is where a pass's transients sit and how much of the arena is lent, never a byte of its arithmetic -- the ladder's
     * own rungs and the span's shared level are levels the same way. */
    if (brg_env) {
        /* below the span's shared level where there is one: a pass above it runs at the full plan, where the stager arms */
        const int64_t arena_span_top = span_rows >= lo && span_rows < cfg_.max_tok ? span_rows : cfg_.max_tok;
        std::string junk, said;
        const std::vector<int64_t> rs = arena_decode_rows_list(brg_env, &junk);
        if (!junk.empty())
            RAD_WARN("activation arena: RADIANCE_PP_ARENA_RUNGS=%s: '%s' is not a row count; ignored", brg_env, junk.c_str());
        for (const int64_t R : rs) {
            std::string bad;
            if (!arena_rung_rows_ok(R, lo, arena_span_top, want, &bad)) {
                RAD_WARN("activation arena: RADIANCE_PP_ARENA_RUNGS=%s: %lld rows is not used -- %s", brg_env, (long long)R,
                         bad.c_str());
                continue;
            }
            want.push_back(R);
            std::sort(want.begin(), want.end());
            arena_brg_rows_.push_back(R);
            said += fmt("%s%lld", said.empty() ? "" : ", ", (long long)R);
        }
        if (!said.empty())
            RAD_INFO("RADIANCE_PP_ARENA_RUNGS=%s (lever BRG, tp8 loop D163): this follower's arena takes rungs at %s rows besides "
                     "the ladder's, so a pass of fewer rows than the next rung up keeps the arena above that rung lent to the "
                     "expert slab (the 'lends' line below; placement only)", brg_env, said.c_str());
    }
    /* tp8 loop D172 (lever BRP, DECODE round 134; RADIANCE_PP_ARENA_RUNGS_HIGH=<rows>[,<rows>...] at a pipeline FOLLOWER's start,
     * unset = today): rungs ABOVE the span's shared level, below the chunk (arena_high_rung_rows_ok). Only a SPLIT pass takes one
     * (fol_level; a BG newcomer's body, a pair of them under pairing, a MIXED step run in segments -- the follower arms the prefill
     * stager for none of them), and only under fn4 arena_hold + 100000, so with the switch below it every pass keeps today's level
     * and a pass that arms or may arm the stager never sits at one. Why (FINDINGS DECODE NOTE 07:00 (a) 27.11.): such a pass of
     * 2,113 .. 4,160 rows runs at the full plan today, so the follower takes its whole arena loan back for it (card 0 lends 1.80 GiB
     * at the span's level, 0 at the full plan) and ALH's hold keeps it back for the decode passes after -- the price pairing pays
     * (SPM + BGC / BGH's 2.0-3.2k-row passes). Placement only (rule A): a level is where a pass's transients sit and how much of the
     * arena is lent, never a byte of its arithmetic. */
    if (brp_env) {
        std::string junk, said;
        const std::vector<int64_t> rs = arena_decode_rows_list(brp_env, &junk);
        if (!junk.empty())
            RAD_WARN("activation arena: RADIANCE_PP_ARENA_RUNGS_HIGH=%s: '%s' is not a row count; ignored", brp_env, junk.c_str());
        const int64_t span_at = span_rows >= lo && span_rows < cfg_.max_tok ? span_rows : 0;
        for (const int64_t R : rs) {
            std::string bad;
            if (!arena_high_rung_rows_ok(R, span_at, cfg_.max_tok, want, &bad)) {
                RAD_WARN("activation arena: RADIANCE_PP_ARENA_RUNGS_HIGH=%s: %lld rows is not used -- %s", brp_env, (long long)R,
                         bad.c_str());
                continue;
            }
            want.push_back(R);
            std::sort(want.begin(), want.end());
            arena_brp_rows_.push_back(R);
            said += fmt("%s%lld", said.empty() ? "" : ", ", (long long)R);
        }
        if (!said.empty() && !pp_leader())
            RAD_INFO("RADIANCE_PP_ARENA_RUNGS_HIGH=%s (lever BRP, tp8 loop D172): this follower's arena takes rungs at %s rows above "
                     "the span's shared level; under fn4 arena_hold + 100000 a split pass of more rows than that level takes the "
                     "smallest that holds it instead of the full plan, so the arena above it stays lent to the expert slab (the "
                     "'lends' line below; every other pass keeps today's level; placement only)", brp_env, said.c_str());
        else if (!said.empty())
            RAD_INFO("RADIANCE_PP_ARENA_RUNGS_HIGH=%s (lever BRL, tp8 loop D173): this leader's arena takes rungs at %s rows above "
                     "the span's shared level; under fn4 arena_hold + 200000 a lone step of 2+ prompts that continues no prompt (a BG "
                     "pair's head / tail) of more rows than that level takes the smallest that holds it, with the prefill stager's "
                     "ring right above the rung's buffers, instead of the full plan (the 'lends' line below; every other step keeps "
                     "today's level; placement only)", brp_env, said.c_str());
    }

    /* One sizing declare per (level, rank), all in parallel: they select and initialise nothing,
     * so they share no state. */
    const size_t nl = want.size(), nr = ranks_.size();
    std::vector<ArenaLevel>  got(nl * nr);
    std::vector<std::string> why(nl * nr);
    std::vector<char>        ok(nl * nr, 0);
    {
        std::vector<std::thread> th;
        th.reserve(nl * nr);
        for (size_t l = 0; l < nl; ++l)
            for (size_t i = 0; i < nr; ++i)
                th.emplace_back([this, &want, &got, &why, &ok, l, i, nr] {
                    Rank& r = *ranks_[i];
                    LogRank lr(r.index);
                    const size_t k = l * nr + i;
                    if (rad_dev_set(r.device) < 0) {
                        why[k] = fmt("could not bind device %d", r.device);
                        return;
                    }
                    RadBuildCtx bc = build_ctx(r.index, want[l]);
                    bc.shape_probe = 1;
                    Program probe;
                    LoraDeclare ld;
                    ld.cfg = &cfg_.lora;
                    ld.targets = lora_targets_;
                    const int st = rad_tools_declare(plugins_, meta_, bc, &probe,
                                                     [this, &r](RadBuilder* bb, int64_t lw) {
                                                         return declare_sampler(r.index, bb, lw,
                                                                                true);
                                                     },
                                                     &r.program, sources(), true,
                                                     cfg_.lora.enabled() ? &ld : nullptr);
                    if (st < 0) why[k] = fmt("the sizing declare failed: %s", rad_strerror(st));
                    else if (plan_level(r.program, probe, want[l], &got[k], &why[k]) >= 0)
                        ok[k] = 1;
                });
        for (auto& t : th) t.join();
    }

    std::string said;
    for (size_t l = 0; l < nl; ++l) {
        const int64_t R = want[l];
        size_t bad = nr;
        for (size_t i = 0; i < nr && bad == nr; ++i) if (!ok[l * nr + i]) bad = i;
        if (bad < nr) {
            RAD_WARN("activation arena: no level for %lld-token steps on rank %d -- %s",
                     (long long)R, ranks_[bad]->index, why[l * nr + bad].c_str());
            continue;
        }
        for (size_t i = 0; i < nr; ++i)
            ranks_[i]->arena_levels.push_back(std::move(got[l * nr + i]));
        if (R == span_rows) arena_span_rows_ = R;
        said += fmt("%s%lld tokens use %s", said.empty() ? "" : ", ", (long long)R,
                    humanb(ranks_[0]->arena_levels.back().end).c_str());
    }
    if (!said.empty())
        RAD_INFO("activation arena: %s of %s (the fixed region is %s); the rest is lent to the "
                 "expert slab while the steps are that small", said.c_str(),
                 humanb(ranks_[0]->program.arena_bytes).c_str(),
                 humanb(ranks_[0]->program.arena_fixed_bytes).c_str());
}

/* ================================================================== 5. plan */

/* R-SWA: a RAD_KV_RING group names its ring's W in the declaration (`window`). Tell the manager
 * before it plans, so the group is planned for per-sequence windows: sized for the whole context
 * plus one ring a sequence (the ring in the fixed costs), never capped at the declare-time
 * window, never snapshotted. Every plan (each sizing probe and the real manager) goes through
 * here, so they all plan the same bytes. */
static int declare_ring_windows(KVManager& kv, const Program& prog) {
    for (size_t g = 1; g < prog.kv_groups.size(); ++g) {
        const RadKVGroupDecl& d = prog.kv_groups[g].decl;
        if (d.kind != RAD_KV_RING) continue;
        RAD_TRY(kv.declare_runtime_window((int32_t)g, d.window));
    }
    return RAD_OK;
}

int Engine::plan() {
    /* The budget is resolved once, for every rank, before any rank allocates. vram_budget_resolve
     * folds the smallest capacity with the largest program so one split fits every card, and
     * writes it into Config; per-rank resolution would let rank 1 measure a card rank 0 already
     * filled.
     *
     * All inputs exist by now: declare() has run (buffer plan, KV groups), and every kernel init
     * has run, so code objects are resident and free VRAM is the steady-state reading. */
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    /* tp8 loop F24 (RADIANCE_AQL_PRELOAD=1): the AQL backend loads a module's code object on a card at the first launch of one
     * of its kernels, so the modules no init launched (prefill forms, a first >= 1k-row pass's) load while serving and
     * outside this reading; on the two-node pipeline such a first use stalled both nodes ~46 s (FINDINGS F21 / F24 / F25).
     * With the switch every module is loaded on every card here, before the budget reads the cards. Default off. */
    /* tp8 loop P31: RADIANCE_AQL_MEMSET_OWNQ=1 (aql.cpp hipMemset) -- said once here */
    if (const char* mo = std::getenv("RADIANCE_AQL_MEMSET_OWNQ"); mo && !std::strcmp(mo, "1"))
        RAD_INFO("RADIANCE_AQL_MEMSET_OWNQ=1 (tp8 loop P31): a library's synchronous hipMemset fills on a queue made for the call and "
                 "waits for that queue only, not for a rank's compute stream (the same bytes, complete on return)");
    /* tp8 loop P31: RADIANCE_AQL_PRELOAD=2 = 1 + every registered kernel resolved on every card here (its first launch's
     * symbol lookup and argument layout), so a first >= 1k-row pass resolves nothing while it issues. */
    if (const char* pe = std::getenv("RADIANCE_AQL_PRELOAD"); pe && (!std::strcmp(pe, "1") || !std::strcmp(pe, "2"))) {
        const bool all = !std::strcmp(pe, "2");
        for (auto& r : ranks_) {
            AqlPreload p;
            const int st = aql_code_preload(r->device, &p);
            if (st == RAD_E_UNSUPPORTED) {
                RAD_INFO("RADIANCE_AQL_PRELOAD=%s: not the AQL backend here; nothing to load", pe);
                break;
            }
            RAD_TRY(st);
            RAD_INFO("RADIANCE_AQL_PRELOAD=%s (tp8 loop F24): card %d: %lld module(s) loaded now (%s of code objects, %.0f ms), "
                     "%lld loaded before, %lld with no code for this card, %lld refused", pe, r->device, (long long)p.loaded,
                     humanb(p.bytes).c_str(), p.ms, (long long)p.already, (long long)p.none, (long long)p.failed);
            if (p.skip_keys > 0)   /* lever COU (tp8 loop D165) */
                RAD_INFO("RADIANCE_AQL_PRELOAD_SKIP (lever COU, tp8 loop D165): card %d: %lld module(s) left unloaded (%s of code "
                         "objects) of the %lld key(s) given; a kernel of one loads it at its first launch and says so", r->device,
                         (long long)p.skipped, humanb(p.skipped_bytes).c_str(), (long long)p.skip_keys);
            if (all) {
                int64_t ok = 0, no = 0;
                double ms = 0, ams = -1;
                RAD_TRY(aql_code_resolve_all(r->device, &ok, &no, &ms, &ams));
                RAD_INFO("RADIANCE_AQL_PRELOAD=2 (tp8 loop P31): card %d: %lld kernel(s) resolved now (%.0f ms), %lld without "
                         "code for this card (their first launch reports it, as before); HIP's allocator's first use here %.1f ms",
                         r->device, (long long)ok, ms, (long long)no, ams);
            }
        }
    }
    /* Lever COU (tp8 loop D165): RADIANCE_AQL_CODE_USE=1 = every card's code objects by load and use, once a minute (cou_note);
     * RADIANCE_AQL_PRELOAD_SKIP without the preload has nothing to skip */
    {
        const char* pe = std::getenv("RADIANCE_AQL_PRELOAD");
        const bool pre = pe && (!std::strcmp(pe, "1") || !std::strcmp(pe, "2"));
        if (const char* sk = std::getenv("RADIANCE_AQL_PRELOAD_SKIP"); sk && *sk && !pre)
            RAD_WARN("RADIANCE_AQL_PRELOAD_SKIP is set without RADIANCE_AQL_PRELOAD=1 / 2: modules load at their first launch anyway, "
                     "so there is nothing to skip (lever COU, tp8 loop D165)");
        if (const char* cu = std::getenv("RADIANCE_AQL_CODE_USE"); cu && !std::strcmp(cu, "1") && !ranks_.empty()) {
            AqlCodeUse u;
            if (aql_code_use(ranks_[0]->device, &u, nullptr) == RAD_E_UNSUPPORTED) {
                RAD_INFO("RADIANCE_AQL_CODE_USE=1: not the AQL backend here; nothing to count (lever COU, tp8 loop D165)");
            } else {
                cou_mode_ = 1;
                RAD_INFO("RADIANCE_AQL_CODE_USE=1 (lever COU, tp8 loop D165; log only): every card's code objects by load and use "
                         "once a minute while steps run%s", pre ? "" : " (no preload: only launched modules load)");
            }
        }
    }
#endif
    vram_trace("the budget's reading (queues probed, levels sized)");
    {
        std::vector<VramFacts> facts;
        facts.reserve(ranks_.size());
        late_step_bytes_ = late_lazy_bytes_ = 0;
        /* The lookup tables' sizes: per rank where sharded (the embedding; the towers are read
         * from `wfs`), once where not (the n-gram table, read by every rank from one mapping). */
        std::vector<int64_t> emb_bytes;
        std::vector<WeightFootprint> wfs;
        int64_t ngram_bytes = 0, kv_floor = 0;
        /* One checkpoint slot (every rank's shard) and the ranks' host activation arenas: pinned
         * after the tables are placed, outside every pool. */
        int64_t ck_slot = 0, host_arenas = 0;
        bool ngram_device = false, ngram_host = false;
        const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            VramFacts f{};
            /* One hardware queue's VRAM, measured as the difference between creating the first and
             * the second queue (the runtime's one-time setup lands on the first, and is charged to
             * `already held`). The compute stream, the mover's and a second lane are created after
             * this reading, and the driver backs each with VRAM beyond its ring. */
            {
                RadStream q[2] = { nullptr, nullptr };
                RadDeviceProps a{}, b{};
                if (rad_stream_create(&q[0], 0) >= 0 && rad_dev_props(r->device, &a) >= 0 &&
                    rad_stream_create(&q[1], 0) >= 0 && rad_dev_props(r->device, &b) >= 0)
                    f.queue_bytes = std::max<int64_t>(a.vram_free - b.vram_free, 0);
                for (RadStream s : q) if (s) rad_stream_destroy(s);
            }
            f.n_queues = 2 + (r->program.scratch_regions > 1 ? 1 : 0);
            /* The weights' cost, split into the fixed floor and the elastic plane
             * (weight_footprint in core/place/planner.h). Per rank, so already this card's share
             * under TP. */
            WeightFootprint wf;
            weight_footprint(r->program, &wf, TablePlacement::Vram, TablePlacement::Disk,
                             device_is_host(), file_ != nullptr);
            /* The expert prefetch's stream, ring and buffers, when it can run: experts in a pinned
             * pool, not --deterministic, and a spare DMA engine (asked before the free reading
             * below, so its queue is already counted there). */
            if (wf.routed && wf.expert_unit_max > 0 && !cfg_.deterministic && !xprefetch_env_off() &&
                (cfg_.placement == "auto" || cfg_.placement == "expert_tiered") && rad_xp_supported(r->device)) {
                /* Routed layers counted as Ctx::bind_routing does, including a head past the trunk. */
                int64_t nl = r->program.meta.n_layers;
                for (const WeightInfo& w : r->program.weights)
                    if (w.decl.group.expert >= 0) nl = std::max(nl, (int64_t)w.decl.group.layer + 1);
                f.n_queues += 1;
                f.prefetch = xp_device_bytes(wf.expert_unit_max, nl);
            }
            RadDeviceProps props{};
            rad_dev_props(r->device, &props);
            f.capacity = props.vram_bytes;
            f.free     = props.vram_free;
            /* tp8 loop F66 (lever KVP): this card at the reading, for configure_kv's measurement */
            {
                if (kvp_read_.size() < ranks_.size()) kvp_read_.resize(ranks_.size());
                KvpRead& kr = kvp_read_[(size_t)r->index];
                kr.free = props.vram_free;
                rad_dev_ledger_of(r->device, &kr.dev_bytes, &kr.streams);
                kr.queue_bytes = f.queue_bytes;
                kvp_least_free_ = kvp_least_free_ < 0 ? kr.free : std::min(kvp_least_free_, kr.free);
            }
            /* Unified memory: the pinned host pool is the same RAM as the card, so the
             * budget charges it against the one ledger. */
            f.unified     = props.unified != 0;
            f.host_pinned = f.unified ? cfg_.host_pool_mib * ((int64_t)1 << 20) : 0;
            /* On integrated graphics an eighth of host memory stays the host's, on top of the free
             * figure's own bound (core/device/hip.cpp), so the OS is not driven to reclaim and
             * kill. */
            if (dev_integrated(r->device)) {
                const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page > 0) f.host_reserve = (int64_t)pages * page / 8;
            }
            arena_plan_bytes(r->program, nullptr, &f.arena);
            f.statics = wf.statics;
            f.experts = wf.experts;
            wfs.push_back(wf);
            /* The cache lends where units move and the pool can return blocks in place. VRAM audit 26.11. (lever VEF): the
             * pool is a whole allocation (Pools::configure), so under RADIANCE_VRAM_EXPERTS_FIRST=1 it is budgeted as what it
             * is, a non-lender. */
            f.lends = VMem::supported() && !cfg_.deterministic &&
                      (cfg_.placement == "auto" || cfg_.placement == "expert_tiered") && !vef_env();
            emb_bytes.push_back(wf.embedding);
            ngram_bytes = std::max(ngram_bytes, wf.ngram);
            ngram_device = ngram_device || wf.ngram_device;
            ngram_host = ngram_host || wf.ngram_host;
            /* The staging region is sized only where the arena lends its top: without smaller
             * levels nothing returns it to the slab at decode, and a deterministic plan moves
             * nothing. */
            if (!r->arena_levels.empty() && !cfg_.deterministic) f.expert_layer_max = wf.expert_layer_max;
            /* A throwaway manager: plan_groups is configure()'s pure-arithmetic half and touches no
             * memory, and the real pool does not exist yet. */
            KVManager probe;
            host_arenas += arena_host_bytes(r->program);
            probe.set_drafter_window_snapshot(drafter_window_snap(r->program));
            if (declare_ring_windows(probe, r->program) == RAD_OK &&
                probe.plan_groups(r->program.kv_groups, cfg_) == RAD_OK) {
                ck_slot += probe.checkpoint_bytes();
                /* The budget must see the streamed plan before it sizes the pool: a streamed group's
                 * ceiling is max(ring, one layer of its context), not its whole cache
                 * (docs/KV-STREAMING.md §4.1). */
                RAD_TRY(kvstream_cap_probe(probe, cfg_, r->program, ctx));
                /* No prefix-cache entry holding a streamed group can be demoted (its mirror is its only
                 * cold copy), so the host tier would be pinned and never used: turned off before
                 * the tables and the checkpoint store are sized. */
                if (const int64_t off = kvstream_prefix_host_off(cfg_)) {
                    RAD_INFO("a streamed KV group has no host cache: --prefix-cache-mib %lld is off, "
                             "since no entry holding the group could be demoted",
                             (long long)off);
                }
                f.kv_ceiling = probe.ceiling(ctx);
                f.kv_fixed   = probe.fixed_bytes();
                /* One --max-model-len sequence's pool, as the inverse of the real plan: its
                 * recurrent and conv slots stay allocated with one request active, which a
                 * separate one-sequence plan would leave out. */
                const int64_t MiB = 1ll << 20;
                /* VRAM audit 26.11. (RADIANCE_KV_TOKENS=N): N tokens' pool instead of one --max-model-len sequence */
                const int64_t kvt = kv_tokens_env();
                const int64_t need = probe.pool_mib_for_tokens(kvt > 0 ? kvt : ctx, (f.kv_ceiling + MiB - 1) / MiB);
                /* VRAM audit 26.11. (pair 13:20: the follower's carve paged 1,044,404 of 1,048,576 tokens from the exact pool):
                 * the pool the carve gets is smaller than the one sized here by the weights' MiB round-up taken from the cache,
                 * the MiB truncation and lever KVP's trim for VRAM the budget did not see (RADIANCE_KV_PLACED: ~3 MiB a card at
                 * START 14), so the floor carries kKvOneSlackMiB more (RADIANCE_KV_ONE_SLACK_MIB=0..1024 overrides; 32 MiB
                 * = ~200k tokens of index keys + maps at 166 B a token; the pair's follower came out 4-8k tokens = ~1.3 MiB
                 * short of RADIANCE_KV_TOKENS without slack, COORD 13:52, after KVP gave back ~3 MiB a card) */
                if (need >= 0) f.kv_one = (need + kv_one_slack_mib()) * MiB;
                if (kvt > 0 && r->index == 0)
                    RAD_INFO("VRAM budget: RADIANCE_KV_TOKENS=%lld (VRAM audit 26.11.): the KV floor is the pool that pages %lld "
                             "tokens, %s, instead of one --max-model-len %lld sequence%s", (long long)kvt, (long long)kvt,
                             need >= 0 ? humanb(need * MiB).c_str() : "(no pool up to the ceiling pages them)", (long long)ctx,
                             vef_env() ? "; under RADIANCE_VRAM_EXPERTS_FIRST=1 it is the pool" : "");
                kv_floor = std::max(kv_floor, f.kv_one);
            }
            /* The step batch's device staging, reserved by the scheduler after this split: block
             * tables for max_seqs sequences at max_ctx, media staging for max_tok encoder rows.
             * State-index widths come from the probe, as the scheduler takes them from the
             * configured manager. */
            KVGeom kg = KVGeom::of(r->program.kv_groups);
            for (size_t i = 0; i < kg.g.size(); ++i) {
                const int64_t w = probe.state_index_width((int32_t)i);
                if (w > 0) kg.g[i].sidx_width = w;
            }
            f.staging = r->program.is_generator()       ? gen::Driver::device_bytes(r->program)
                      : r->program.is_audio_generator() ? gen::AudioDriver::device_bytes(r->program)
                      : r->program.is_video_generator() ? gen::VideoDriver::device_bytes(r->program)
                      : r->program.is_shape_generator() ? gen::ShapeDriver::device_bytes(r->program)
                                                        : BatchBuilder::device_bytes(r->program, cfg_, kg);
            if (f.staging < 0) return RAD_E_INVAL;
            /* tp8 S5: every lane of a two-node pipeline has a builder (a slab) of its own */
            if (pp_on() && cfg_.pp_lanes_now() > 1 && !r->program.is_generator() && !r->program.is_audio_generator() &&
                !r->program.is_video_generator() && !r->program.is_shape_generator()) {
                /* tp8 loop D47 (RADIANCE_PP_BG_ROWS=N with RADIANCE_PP_BG_LANE=k): the k BG lanes' slabs carve N block-table
                 * rows (Scheduler::init); the other lanes' as before. Unset: every lane's slab, today. */
                const int nl = cfg_.pp_lanes_now(), kbg = LaneSet::bg_env() < nl ? LaneSet::bg_env() : 0;
                const int64_t bgr = LaneSet::bg_rows_env(), lm = LaneSet::lane_rows_env(), one = f.staging;
                int64_t sum = 0;
                for (int l = 0; l < nl; ++l) {   /* each lane's slab at the rows Scheduler::init gives it */
                    const bool bgl = kbg > 0 && l >= nl - kbg;
                    const int64_t nd = nl - kbg, cards = bgl ? 0 : ((int64_t)l + 1) * cfg_.max_seqs / nd - (int64_t)l * cfg_.max_seqs / nd;
                    /* lane 0 keeps --max-num-seqs rows (the MERGE target, Scheduler::init); VRAM audit 26.11.
                     * (RADIANCE_PP_LANE0_ROWS=1, LaneSet::lane0_rows_env): lane 0 too at its cards + M rows, MERGE off */
                    const int64_t rows = bgl ? (bgr > 0 && bgr < cfg_.max_seqs ? bgr : 0)
                                       : (l == 0 && !LaneSet::lane0_rows_env()) ? 0 : LaneSet::lane_rows(cards, lm, cfg_.max_seqs);
                    int64_t b = one;
                    /* PRB track 29.11. lever LLP-T (RADIANCE_STEP_BT_LANE_TOKENS): the lane's slab at its own T too (unset: -1) */
                    const int64_t lt = BatchBuilder::bt_lane_tokens_env(l);
                    if (((rows > 0 && rows < cfg_.max_seqs) || lt >= 0) &&
                        (b = BatchBuilder::device_bytes(r->program, cfg_, kg, rows, lt)) < 0)
                        return RAD_E_INVAL;
                    sum += b;
                }
                if (sum != one * nl && r->index == 0)
                    RAD_INFO("VRAM budget: the lanes' step slabs at their block-table rows (RADIANCE_PP_BG_ROWS %lld / RADIANCE_PP_LANE_ROWS "
                             "%lld, tp8 loop D47): %.1f MiB a card for %d lanes instead of %.1f MiB, %.1f MiB a card freed%s",
                             (long long)bgr, (long long)lm, (double)sum / (1 << 20), nl, (double)(one * nl) / (1 << 20),
                             (double)(one * nl - sum) / (1 << 20),
                             std::getenv("RADIANCE_STEP_BT_LANE_TOKENS") && *std::getenv("RADIANCE_STEP_BT_LANE_TOKENS")
                                 ? fmt("; lever LLP-T: each lane at its own T (RADIANCE_STEP_BT_LANE_TOKENS=%s)",
                                       std::getenv("RADIANCE_STEP_BT_LANE_TOKENS")).c_str() : "");
                f.staging = sum;
            }
            late_step_bytes_ = std::max(late_step_bytes_, f.staging);
            /* tp8 loop P10: RADIANCE_PP_SEND_ASYNC's card staging buffer, on the sending rank only (pp_serve_setup
             * allocates it after the carve, so the check below keeps it for later there). 0 when unset. */
            if (r->index == 0) f.staging += pp_send_async_bytes();
            f.staging += pp_recv_async_bytes();   /* tp8 loop P10b: every rank's (0 when unset) */
            f.staging += pp_send_ash_bytes();     /* tp8 loop P46: every rank's (0 when unset) */
            /* The depth-0 context skip's ring (RADIANCE_DRAFT_CTXSKIP): allocated at start beside the step
             * state (ctxskip_setup), so in the budget and not kept for later. 0 when unset. */
            f.staging += ctxskip_bytes(r->program);
            int64_t lazy = r->program.scratch_regions > 1 ? f.queue_bytes : 0;
            /* The KV tiers' copy staging, built by TierExec::device_init on the first copy out.
             * The cached groups are settled later, so every paged group is counted (an upper
             * bound), each with the blocks an entry at the lcm of their block sizes holds
             * (PrefixCache::entry_groups) -- tp8 loop D133 (lever PCT): or at lever PCE's coarse entry
             * (RADIANCE_PREFIX_ENTRY_TOKENS), the entry the tier then moves; unset: the lcm, as before. */
            if (cfg_.prefix_cache_mib > 0) {
                int64_t entry = 0, bs = 0;
                int ng = 0;
                for (size_t g = 0; g < r->program.kv_groups.size(); ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    bs = bs > 0 ? std::lcm<int64_t>(bs, p->block_size) : p->block_size;
                }
                bs = pce_entry_tokens(bs);   /* tp8 loop D133 */
                for (size_t g = 0; g < r->program.kv_groups.size() && bs > 0; ++g) {
                    const KVGroupPlan* p = probe.plan((int32_t)g);
                    if (!p || !p->paged() || p->bytes_per_block <= 0 || p->block_size <= 0) continue;
                    entry += p->bytes_per_block * (bs / p->block_size);
                    ng += (int)(bs / p->block_size);
                }
                const int64_t tier = TierExec::device_bytes(entry, ng, TierExec::sizes(entry, ctx, bs));
                f.staging += tier;
                lazy += tier;
            }
            late_lazy_bytes_ = std::max(late_lazy_bytes_, lazy);
            facts.push_back(f);
        }
        /* The pinned host pool is the experts' other home, less the file tier's staging, which
         * Planner::plan takes first. A host-placed embedding has its own room
         * (Config::embedding_host_mib). */
        for (size_t i = 0; i < facts.size(); ++i) {
            int64_t room = cfg_.host_pool_mib * ((int64_t)1 << 20);
            if (cfg_.weights_disk_tier)
                room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
            facts[i].expert_floor = expert_vram_floor(wfs[i], std::max<int64_t>(room, 0));
        }
        /* Capped well below overflow, so the sums it joins stay defined: a store that large is
         * refused by name in configure_kv. Under --checkpoint-slots auto the store is sized in
         * configure_kv from the memory the tables leave, and the tables leave room for the fewest
         * slots auto resolves to. */
        const int64_t ck_n =
            cfg_.checkpoint_slots < 0 ? kCheckpointSlotsFloor : cfg_.checkpoint_slots;
        const int64_t ck_cap = INT64_MAX / 8;
        const int64_t ck_store = !cfg_.prefix_cache || ck_slot <= 0 ? 0
                                 : ck_n > ck_cap / ck_slot ? ck_cap : ck_slot * ck_n;
        /* The direction table was allocated in declare(); it is not part of the program, and
         * claiming its bytes back keeps a deployment that offers a vector planning against the
         * same card as one that does not (VramFacts::held_out). */
        const int64_t cvec_bytes = cvec_.loaded() ? (int64_t) cvec_.dir.size() * 4 : 0;
        for (VramFacts& f : facts) f.held_out = cvec_bytes;
        RAD_TRY(resolve_table_placement(facts, emb_bytes, wfs, kv_floor, ngram_bytes,
                                        ngram_device, ngram_host, ck_store + host_arenas));
        /* --draft-expert-placement host: the drafter's experts are pinned in the host pool before
         * the strategy runs, so they leave the elastic plane the card must hold and the pool must
         * have room for them on top of the trunk's spill. The pool grows here, before the split,
         * so a drafter fits beside a trunk that already fills the card. */
        if (cfg_.draft_expert_placement == "host") {
            const int64_t MiB = (int64_t)1 << 20;
            int64_t draft_max = 0;
            for (const WeightFootprint& wf : wfs) draft_max = std::max(draft_max, wf.draft_experts);
            if (draft_max == 0 && cfg_.draft_expert_placement_given) {
                RAD_ERR("--draft-expert-placement host: this model declares no draft head with "
                        "routed experts");
                return RAD_E_INVAL;
            }
            if (draft_max > 0) {
                /* The pool grows by the drafter's bytes, and each rank's floor is recomputed
                 * against that room with the drafter out of the plane the card places. */
                const int64_t add = align_up(draft_max, MiB) / MiB;
                cfg_.host_pool_mib += add;
                for (size_t i = 0; i < facts.size(); ++i) {
                    int64_t room = cfg_.host_pool_mib * MiB;
                    if (cfg_.weights_disk_tier)
                        room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                    facts[i].expert_floor = expert_vram_floor_draft_hosted(
                        wfs[i], std::max<int64_t>(room - align_up(wfs[i].draft_experts, MiB), 0));
                    facts[i].experts = std::max<int64_t>(wfs[i].experts - wfs[i].draft_experts, 0);
                }
                RAD_INFO("placement: --draft-expert-placement host pins %s of drafter experts a "
                         "rank in the host pool; --host-pool-mib grows by %lld to hold them, and "
                         "the card places only the trunk's experts",
                         humanb(draft_max).c_str(), (long long)add);
            }
        } else if (draft_cold().bad) {
            return RAD_E_INVAL;   /* lever DCH: RADIANCE_DRAFT_COLD named a file it could not use (logged) */
        } else if (draft_cold().on) {
            /* Lever DCH: only the drafter's cold units (xstats.h DraftCold) are pinned in the host pool
             * (Planner::pin_draft_experts); the pool grows by them and the card's expert plane loses them,
             * the rest of the drafter staying in it, as above for all of them. */
            const int64_t MiB = (int64_t)1 << 20;
            int64_t cold_max = 0;
            for (const WeightFootprint& wf : wfs) cold_max = std::max(cold_max, wf.draft_cold);
            if (cold_max > 0) {
                const int64_t add = align_up(cold_max, MiB) / MiB;
                cfg_.host_pool_mib += add;
                for (size_t i = 0; i < facts.size(); ++i) {
                    if (wfs[i].draft_cold <= 0) continue;
                    int64_t room = cfg_.host_pool_mib * MiB;
                    if (cfg_.weights_disk_tier)
                        room -= file_stage_reserve(wfs[i].layer_unit_max, wfs[i].routed);
                    WeightFootprint t = wfs[i];
                    t.draft_experts = wfs[i].draft_cold;   /* the part out of the card's plane */
                    facts[i].expert_floor = expert_vram_floor_draft_hosted(
                        t, std::max<int64_t>(room - align_up(wfs[i].draft_cold, MiB), 0));
                    facts[i].experts = std::max<int64_t>(wfs[i].experts - wfs[i].draft_cold, 0);
                }
                RAD_INFO("placement: RADIANCE_DRAFT_COLD (lever DCH) pins %s of cold drafter experts a rank in the "
                         "host pool; --host-pool-mib grows by %lld to hold them, and the card places the trunk's "
                         "experts and the drafter's other ones", humanb(cold_max).c_str(), (long long)add);
            }
        }
        /* The n-gram table was counted off the card; on it, every rank holds the whole table. */
        if (cfg_.ngram_resolved == TablePlacement::Vram)
            for (VramFacts& f : facts) f.statics += ngram_bytes;
        if (cfg_.embedding_resolved == TablePlacement::Ram)
            for (size_t i = 0; i < facts.size(); ++i) facts[i].statics -= emb_bytes[i];
        if (cfg_.tower_resolved == TablePlacement::Ram)
            for (size_t i = 0; i < facts.size(); ++i)
                facts[i].statics -= tower_pin_bytes(wfs[i], cfg_.embedding_resolved);
        VramBudget vb;
        RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));
        kvp_claimable_ = vb.capacity > 0 ? vb.claimable : -1;   /* tp8 loop F66 (lever KVP) */
        /* P3 round 2b (the dry check's finding 20:48): what this node allocates a card after plan(), held at the COLOC marker */
        coloc_later_ = std::max<int64_t>(0, vb.arena + vb.stage + vb.staging + vb.queues + vb.prefetch + vb.drift);
        if (!vb.report.empty()) RAD_INFO("%s", vb.report.c_str());
        decide("vram split",
               fmt("weights %s (experts %s of it), KV cache %s, a card", humanb(vb.weights).c_str(),
                   humanb(vb.experts).c_str(), humanb(vb.kv).c_str()),
               vb.report);
        if (host_budget_only()) {   /* P3K: the price only (see the holes' rule above) */
            RAD_INFO("RADIANCE_HOST_BUDGET_ONLY=1 (host backend): the budget above is this start's whole job -- stopping before any pool "
                     "is allocated (experts %lld B, KV %lld B, arena %lld B, prefill staging %lld B a card)", (long long)vb.experts,
                     (long long)vb.kv, (long long)vb.arena, (long long)vb.stage);
            return RAD_E_STATE;
        }
        /* The staging region the budget took from the experts, placed above every planned buffer:
         * the arena top that smaller levels lend. */
        if (vb.stage > 0)
            for (auto& r : ranks_) {
                int64_t dev = 0;
                arena_plan_bytes(r->program, &dev, nullptr);
                r->program.arena_stage_off   = align_up(dev, RAD_ALIGN_UNIT);
                r->program.arena_stage_bytes = vb.stage;
                r->program.arena_bytes       = r->program.arena_stage_off + vb.stage;
            }

        /* ---- uneven worlds: each rank's own pools for the common token count ------------------
         *
         * The split above is the dearest rank's, applied to every card, and one block table serves
         * every rank (configure_kv caps each at the smallest paged token count). A rank whose cache
         * costs less per token (an attention-zero rank) would page only part of the common KV pool
         * while its extra experts sit in host memory. Such a rank gets a KV pool that pages exactly
         * the common token count, and the difference goes to its weights pool, up to all of its
         * weights resident. The token count, carve, loan and dearer ranks' pools are unchanged.
         *
         * Only expert_tiered re-splits: under `auto` a grown rank could pick all_vram while its
         * peers spill, and one strategy per world keeps the movers alike. A cache that does not
         * lend (--deterministic, or no virtual memory management) is still re-split, since its
         * unpaged bytes would otherwise be wasted. When all ranks cost the same, rank_cfg_ equals
         * cfg_. A qualifying rank that is not re-split is logged once with the reason. */
        rank_cfg_.assign(ranks_.size(), cfg_);
        kv_planned_tokens_ = 0;
        constexpr int64_t kMiB = (int64_t)1 << 20;
        int64_t kv_max = 0;
        for (const VramFacts& f : facts) kv_max = std::max(kv_max, f.kv_ceiling);
        std::vector<size_t> cheaper;
        for (size_t i = 0; i < facts.size() && i < ranks_.size(); ++i)
            if (facts[i].kv_ceiling < kv_max) cheaper.push_back(i);
        /* Why no cheaper rank is re-split, where the reason holds for the whole world. */
        std::string kept;
        std::vector<std::unique_ptr<KVManager>> probes(ranks_.size());
        int64_t T = -1;
        if (cheaper.empty()) {
            /* Every rank's cache costs the same per token: there is nothing to re-split. */
        } else if (cfg_.placement != "expert_tiered") {
            kept = fmt("--placement %s keeps one split for every card; only expert_tiered re-splits",
                       cfg_.placement.c_str());
        } else {
            /* The token count configure_kv will settle on: the least paged token count over ranks in
             * the common pool, from the same plan and bytes (nothing reserves from a KV pool before
             * its carve). */
            for (size_t i = 0; i < ranks_.size(); ++i) {
                probes[i] = std::make_unique<KVManager>();
                probes[i]->set_drafter_window_snapshot(drafter_window_snap(ranks_[i]->program));
                if (declare_ring_windows(*probes[i], ranks_[i]->program) != RAD_OK ||
                    probes[i]->plan_groups(ranks_[i]->program.kv_groups, cfg_) != RAD_OK) {
                    kept = fmt("rank %d's KV groups did not plan", ranks_[i]->index);
                    break;
                }
                const int64_t t = probes[i]->paged_tokens(cfg_.vram_kv_mib * kMiB);
                if (t == KVManager::kUnboundedTokens) continue;
                if (T < 0 || t < T) T = t;
            }
            if (kept.empty() && T <= 0)
                kept = "no rank's cache pages a bounded token count in the common pool";
        }
        for (size_t i : cheaper) {
            const std::string costs =
                fmt("kv: rank %d's cache costs %s at the worst case where its dearest peer's costs "
                    "%s", ranks_[i]->index, humanb(facts[i].kv_ceiling).c_str(),
                    humanb(kv_max).c_str());
            if (!kept.empty()) {
                RAD_INFO("%s; its pools stay the common split: %s", costs.c_str(), kept.c_str());
                continue;
            }
            /* Exact, no margin: paged_split is monotone in the budget, so the least whole MiB that
             * pages T here pages at least T in configure_kv (same plan, same arithmetic). The
             * pool's alignment is already among the plan's fixed costs. */
            const int64_t need = probes[i]->pool_mib_for_tokens(T, cfg_.vram_kv_mib);
            if (need < 0) {
                RAD_INFO("%s; its pools stay the common split: it does not page the common %lld "
                         "tokens in the common %lld MiB", costs.c_str(), (long long)T,
                         (long long)cfg_.vram_kv_mib);
                continue;
            }
            const int64_t cap = facts[i].statics + expert_vram_floor(wfs[i], 0);
            const RankSplit rs =
                vram_budget_rank_split(cfg_.vram_weights_mib, cfg_.vram_kv_mib, need, cap);
            if (!rs.resplit) {
                RAD_INFO("%s; its pools stay the common split: it needs all %lld MiB of the common "
                         "pool to page the common %lld tokens", costs.c_str(),
                         (long long)cfg_.vram_kv_mib, (long long)T);
                continue;
            }
            rank_cfg_[i].vram_kv_mib      = rs.kv_mib;
            rank_cfg_[i].vram_weights_mib = rs.weights_mib;
            kv_planned_tokens_ = T;
            RAD_INFO("%s, so its KV pool pages the common %lld tokens in %lld MiB instead of %lld; "
                     "its weights pool grows %lld -> %lld MiB (every weight resident wants %s)%s",
                     costs.c_str(), (long long)T, (long long)rs.kv_mib, (long long)cfg_.vram_kv_mib,
                     (long long)cfg_.vram_weights_mib, (long long)rs.weights_mib,
                     humanb(cap).c_str(),
                     rs.unusable_mib > 0
                         ? fmt(", and %lld MiB stay unclaimed", (long long)rs.unusable_mib).c_str()
                         : "");
        }
    }

    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        /* This rank's own split: cfg_ field for field unless the block above re-split it. */
        const Config& rc = rank_cfg_[ri];
        LogRank lr(r->index);
        /* This thread runs every rank's setup in turn, and rad_dev_alloc uses the current device,
         * so bind the rank's device before allocating anything for it. */
        RAD_TRY(rad_dev_set(r->device));
        RadDeviceProps props{};
        rad_dev_props(r->device, &props);

        /* Every pool is budgeted explicitly, with no profiling pass or utilisation fraction
         * (spec §6). Pools refuses by name and amount rather than shrinking anything. */
        int s = r->pools.configure(rc, props.vram_bytes);
        RAD_INFO("pools:\n%s", r->pools.fit_report().c_str());
        if (s < 0) {
            report_pool_refusal(r->index, r->device, r->pools, rc);
            return s;
        }

        /* Under TP the placement unit is a weight shard, so each rank plans against its own
         * card's budget (spec §5.3), the split its pools were given. */
        PlannerInput in{};
        in.program    = &r->program;
        in.config     = &rc;
        in.rank       = r->index;
        in.world_size = cfg_.tp;
        if (file_ && file_->header().prof_count) {
            in.profile   = file_->profile();
            in.n_profile = (int64_t)file_->header().prof_count;
        }
        /* --expert-profile replaces the container's activation profile, which is prefill-heavy
         * while decode-hot experts differ (--expert-pin-top keeps them resident). Loaded once, at
         * the first rank's plan, so every rank ranks the same way. */
        if (!cfg_.expert_profile.empty()) {
            if (expert_profile_.empty() && ri == 0) {
                int32_t trunk = -1;
                const int pr = xs_profile_load(cfg_.expert_profile, &expert_profile_, &trunk);
                if (pr < 0) return pr;
                /* A profile from another model would rank its layers onto this one's. */
                if (trunk >= 0 && trunk != (int32_t)meta_.n_layers) {
                    RAD_ERR("--expert-profile: %s counts %d trunk layers and this model has %d: "
                            "it was recorded on another model", cfg_.expert_profile.c_str(),
                            (int)trunk, (int)meta_.n_layers);
                    expert_profile_.clear();
                    return RAD_E_INVAL;
                }
            }
            if (!expert_profile_.empty()) {
                in.profile   = expert_profile_.data();
                in.n_profile = (int64_t)expert_profile_.size();
            }
        }
        in.container = file_ != nullptr;
        in.host_backend = device_is_host();
        in.file_relayout = true;    /* the mover relays on the read (Mover::set_file_relayout) */
        Planner planner(in);
        s = planner.plan(&r->plan);
        if (cfg_.debug_placement || s < 0)
            fputs(r->plan.report(r->program).c_str(), stderr);
        if (s < 0) return s;
        /* The planner's slab must match the weights pool the mover fills. */
        RAD_TRY(plan_check_weights_pool(r->plan, r->pools.weights().bytes()));
        if (r->index == 0) {
            decide("--placement", strategy_name(r->plan.strategy),
                   r->plan.strategy_why.empty() ? std::string("as asked") : r->plan.strategy_why);
            const int64_t host = r->plan.totals.bytes[(int)Tier::HostPinned] +
                                 r->plan.totals.bytes[(int)Tier::HostPageable];
            decide("weights by tier",
                   fmt("VRAM %s, host pool %s, container on disk %s, mapped %s (rank 0)",
                       humanb(r->plan.totals.bytes[(int)Tier::VRAM]).c_str(), humanb(host).c_str(),
                       humanb(r->plan.totals.bytes[(int)Tier::SSD]).c_str(),
                       humanb(r->plan.totals.bytes[(int)Tier::Mapped]).c_str()),
                   r->plan.forced_host_used > 0
                       ? fmt("the host pool holds the %s the placement flags put there (the token "
                             "embedding, the encoder towers, the drafter's experts) beside the "
                             "weights placed in it",
                             humanb(r->plan.forced_host_used).c_str())
                       : std::string());
        }
        /* --host-pool-mib is allocated whole on every rank, so a re-split rank whose weights all
         * fit its grown pool still holds an empty host pool; log it. */
        if (rc.vram_kv_mib < cfg_.vram_kv_mib && cfg_.host_pool_mib > 0 &&
            r->plan.totals.bytes[(int)Tier::HostPinned] == 0)
            RAD_INFO("kv: rank %d's weights all fit its grown weights pool, so its pinned host pool "
                     "holds no weights; its %lld MiB (--host-pool-mib) stay allocated, as on every "
                     "rank", r->index, (long long)cfg_.host_pool_mib);
    }
    return RAD_OK;
}

/* ================================================================== 6. load */
/* Weights are filled according to the plan. The mover has already reserved every slot and
 * published each weight's address, so this copies this rank's shard of each declared weight from
 * its container entry into place.
 *
 * The container holds whole weights (unless converted pre-sharded) and the plugin declared
 * dimensions already divided (spec §9), so slicing happens here, the only place that knows a
 * weight is part of a larger one. A row shard is a contiguous range of dim 0; a column shard
 * needs a 2D copy. */

/* One run of container bytes and its destination, emitted by the walk and consumed by the sweep.
 * `ny == 1` with `span == wb` is one contiguous range; otherwise a column share of `ny` pieces of
 * `wb` bytes every `sp`. With `stage >= 0` it fills that staged weight's input at offset `dst`
 * instead of the weight's home. */
struct LoadRun {
    int64_t  foff;      /* first container byte the run reads */
    int64_t  span;      /* container bytes it covers, its own internal gaps included */
    uint8_t* dst;       /* the destination, or the offset into the staged input */
    int64_t  wb;        /* bytes in one contiguous piece */
    int64_t  sp;        /* container bytes from the start of one piece to the next */
    int64_t  ny;        /* how many pieces */
    int32_t  rank;      /* which rank's stream carries the copy */
    int32_t  dev;       /* the destination is device memory; 0 is a host pool and a plain memcpy */
    int32_t  stage;     /* the staged weight it fills, or -1 */
};

/* ================================================================== the relayout pool
 *
 * Weights the loader must rearrange (spec §4.3): the resolved kernel stores something other than
 * the canonical planes (a fragment order, a per-row scale tail), or the declaration converts bf16
 * to f32, or f32 to bf16. The sweep copies the weight's planes into a host input; once all bytes
 * arrive, a worker produces the stored form, directly into its host pool slot or, for VRAM,
 * through the worker's pinned bounce buffers.
 *
 * It must keep pace with the disk (Qwen3.8-27B-FP8 rearranges 24 GiB of 29 per load; one thread
 * runs at a fraction of 7 GB/s), so it is a thread pool and the sweep only reads. The copies out
 * of sweep windows (into staged inputs or host pool slots) are also the pool's, done before any
 * relayout, because a window cannot be refilled until they finish.
 *
 * The pool holds a bounded amount, since staged inputs are host copies and a model exceeds host
 * memory. A new input waits for room only while finished work will free some (an incomplete
 * weight cannot be relaid, so waiting on it would deadlock); otherwise it is taken anyway. */
struct StagedWeight {
    const Program* prog = nullptr;
    size_t   wi = 0;
    int      device = 0;
    uint8_t* dst = nullptr;     /* where the stored form goes */
    bool     dev = false;       /* ...in device memory */
    int64_t  in_bytes = 0;
    int64_t  plane_off[RAD_ENC_MAX_PLANES] = {0};
    int64_t  remaining = 0;     /* bytes the sweep has yet to deliver */
    bool     reserved = false;  /* its input counts against the pool's budget */
    uint8_t* in = nullptr;      /* its input: in the pool's region, or its own allocation */
    bool     own = false;       /* ...its own, because the region had no hole that size */
    /* A checkpoint weight has no sweep: the worker fills its input from the mapped tensors
     * itself, so reads run on all workers in parallel. */
    std::function<int(uint8_t* in)> fill;
};

class RelayoutPool {
public:
    explicit RelayoutPool(std::vector<StagedWeight>& items)
        : items_(items), once_(new std::once_flag[items.size()]) {}
    ~RelayoutPool() {
        finish();
        for (StagedWeight& s : items_) if (s.own) delete[] s.in;
        if (region_) ::munmap(region_, (size_t)budget_);
    }

    /* Inputs share one budget-sized region, reused as weights finish: fresh memory per input
     * would page-fault every 4 KiB, which dominates load CPU time. An input with no hole its size
     * (larger than the budget, or fragmentation) gets its own allocation. */
    void start(int threads, int64_t budget) {
        budget_ = budget;
        void* p = ::mmap(nullptr, (size_t)budget_, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            region_ = (uint8_t*)p;
            ::madvise(p, (size_t)budget_, MADV_HUGEPAGE);
            holes_[0] = budget_;
        }
        int devs = 1;
        for (const StagedWeight& w : items_) if (w.dev && w.device + 1 > devs) devs = w.device + 1;
        uplinks_.reset(new Uplink[(size_t)devs]);
        n_uplinks_ = devs;
        for (int t = 0; t < threads; ++t) threads_.emplace_back([this] { worker(); });
    }

    /* Sweep thread: reserve budget for a staged weight's input when a run first reaches it. Only
     * the accounting happens here; input() allocates on a worker, because an mmap this size
     * contends with the workers' munmaps and faults and would stall the sweep. */
    void reserve(int i) {
        StagedWeight& s = items_[(size_t)i];
        if (s.reserved) return;
        std::unique_lock<std::mutex> lk(mu_);
        room_.wait(lk, [&] { return held_ + s.in_bytes <= budget_ || pending_ == 0 || failed_; });
        held_ += s.in_bytes;
        if (held_ > peak_) peak_ = held_;
        s.reserved = true;
    }

    /* `n` more bytes of input `i` arrived; called by any worker, so locked. */
    void arrived(int i, int64_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        StagedWeight& s = items_[(size_t)i];
        s.remaining -= n;
        if (s.remaining > 0) return;
        pending_ += s.in_bytes;
        queue_.push_back(i);
        work_.notify_one();
    }

    /* A copy out of sweep window `slot` (first byte at file offset `w0`): the part of run `q` in
     * file range [j0, j1). A staged run lands in its weight's input (reserved first); any other
     * run has a host destination. */
    struct Copy { const uint8_t* win; int64_t w0, j0, j1; LoadRun q; int slot; };

    /* Sweep thread: the number of windows it reads into. */
    void windows(int n) {
        std::lock_guard<std::mutex> lk(mu_);
        out_.assign((size_t)n, 0);
    }
    void copy(const Copy& c) {
        std::lock_guard<std::mutex> lk(mu_);
        ++out_[(size_t)c.slot];
        copies_.push_back(c);
        work_.notify_one();
    }
    /* Sweep thread: wait until no copy from window `slot` is outstanding. A failed pool still
     * retires its copies, so this always returns. */
    void drain(int slot) {
        std::unique_lock<std::mutex> lk(mu_);
        drained_.wait(lk, [&] { return out_[(size_t)slot] == 0; });
    }

    int finish() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            done_ = true;
        }
        work_.notify_all();
        for (std::thread& t : threads_) t.join();
        threads_.clear();
        for (int d = 0; d < n_uplinks_; ++d)
            if (uplinks_[(size_t)d].st) {
                rad_dev_set(d);
                rad_stream_destroy(uplinks_[(size_t)d].st);
                uplinks_[(size_t)d].st = nullptr;
            }
        /* Every staged weight must have been delivered; otherwise its slot holds whatever memory
         * held before (often zeros, so the bug can go unnoticed). */
        if (status_ == RAD_OK && !audited_) {
            audited_ = true;
            int64_t undelivered = 0;
            for (const StagedWeight& s : items_)
                if (s.remaining > 0) {
                    if (undelivered < 4)
                        RAD_ERR("load: '%s' was staged and nothing delivered its %s: its slot was "
                                "never written", s.prog->weights[s.wi].name.c_str(),
                                humanb(s.remaining).c_str());
                    ++undelivered;
                }
            if (undelivered) {
                RAD_ERR("load: %lld staged weight(s) were never delivered; the model cannot run",
                        (long long)undelivered);
                status_ = RAD_E_STATE;
            }
        }
        return status_;
    }

    bool failed() const { return failed_; }
    int64_t peak() const { return peak_; }

private:
    /* One stream per card shared by all workers. Each stream is a hardware queue on this backend,
     * and a stream per worker per card means ~20 time-sliced queues per card (workers spent three
     * quarters of a Flash-Next load waiting). One copy already saturates the link. */
    struct Uplink {
        std::mutex mu;
        RadStream  st = nullptr;
    };

    /* A worker's path to a card: a ring of pinned slots. A weight that fits is laid out directly
     * into a slot, a larger one goes up a slot at a time; a slot is waited for only when the ring
     * wraps back to it. */
    struct Bounce {
        static constexpr int     kSlots = 8;
        static constexpr int64_t kSlot  = 4ll << 20;
        explicit Bounce(Uplink* up) : up_(up) {}
        Uplink* up_;
        void* buf = nullptr;
        /* Relayout output for weights larger than a slot, reused across weights up to kKeep to
         * avoid page faults. */
        static constexpr int64_t kKeep = 256ll << 20;
        std::unique_ptr<uint8_t[]> out;
        int64_t out_cap = 0;
        /* One event per device (an event belongs to its device); `live` is the device of the
         * slot's last copy. */
        struct Slot { std::vector<RadEvent> ev; int live = -1; };
        Slot slot[kSlots];
        int  next = 0;
        ~Bounce() {
            (void)flush();
            for (Slot& s : slot)
                for (size_t d = 0; d < s.ev.size(); ++d)
                    if (s.ev[d]) { rad_dev_set((int)d); rad_event_destroy(s.ev[d]); }
            if (buf) rad_dev_free(buf, RAD_MEM_HOST_PINNED);
        }
        /* The next slot, once the copy made out of it last time round has run. */
        int acquire(uint8_t** p) {
            if (!buf) {
                buf = rad_dev_alloc(kSlots * kSlot, RAD_MEM_HOST_PINNED);
                if (!buf) return RAD_E_NOMEM;
            }
            Slot& s = slot[next];
            if (s.live >= 0) {
                RAD_TRY(rad_event_sync(s.ev[(size_t)s.live]));
                s.live = -1;
            }
            *p = (uint8_t*)buf + next * kSlot;
            return RAD_OK;
        }
        /* The first `n` bytes of the slot acquire() handed out, up to `dst` on `device`. */
        int send(uint8_t* dst, int64_t n, int device) {
            Slot& s = slot[next];
            RAD_TRY(rad_dev_set(device));
            if (s.ev.size() <= (size_t)device) s.ev.resize((size_t)device + 1, nullptr);
            if (!s.ev[(size_t)device]) RAD_TRY(rad_event_create(&s.ev[(size_t)device]));
            Uplink& u = up_[device];
            {
                std::lock_guard<std::mutex> lk(u.mu);
                if (!u.st) RAD_TRY(rad_stream_create(&u.st, 0));
                RAD_TRY(rad_memcpy_async(dst, (uint8_t*)buf + next * kSlot, n, u.st));
                RAD_TRY(rad_event_record(s.ev[(size_t)device], u.st));
            }
            s.live = device;
            next = (next + 1) % kSlots;
            return RAD_OK;
        }
        int upload(uint8_t* dst, const uint8_t* src, int64_t n, int device) {
            for (int64_t off = 0; off < n;) {
                const int64_t c = n - off < kSlot ? n - off : kSlot;
                uint8_t* p = nullptr;
                RAD_TRY(acquire(&p));
                std::memcpy(p, src + off, (size_t)c);
                RAD_TRY(send(dst + off, c, device));
                off += c;
            }
            return RAD_OK;
        }
        /* Every copy this worker made has landed. */
        int flush() {
            int st = RAD_OK;
            for (Slot& s : slot)
                if (s.live >= 0) {
                    const int w = rad_event_sync(s.ev[(size_t)s.live]);
                    if (w < 0 && st == RAD_OK) st = w;
                    s.live = -1;
                }
            return st;
        }
    };

    void worker() {
        Bounce b(uplinks_.get());
        for (;;) {
            int i = -1;
            Copy c{};
            bool cp = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_.wait(lk, [&] { return !copies_.empty() || !queue_.empty() || done_; });
                if (!copies_.empty()) {
                    c = copies_.front();
                    copies_.pop_front();
                    cp = true;
                } else if (!queue_.empty()) {
                    i = queue_.front();
                    queue_.pop_front();
                } else {
                    break;
                }
            }
            if (cp) {
                if (!failed_) take(c);
                std::lock_guard<std::mutex> lk(mu_);
                --out_[(size_t)c.slot];
                drained_.notify_all();
                continue;
            }
            StagedWeight& s = items_[(size_t)i];
            if (!failed_) input(i);
            const int st = failed_ ? RAD_E_STATE : run(s, b);
            if (s.own) { delete[] s.in; s.in = nullptr; s.own = false; }
            std::lock_guard<std::mutex> lk(mu_);
            if (s.in) give_back(s.in - region_, align_up(s.in_bytes, kHole));
            s.in = nullptr;
            held_    -= s.in_bytes;
            pending_ -= s.in_bytes;
            if (st < 0 && !failed_) { failed_ = true; status_ = st; }
            room_.notify_all();
        }
        /* Wait for this worker's copies still in flight. */
        const int fs = b.flush();
        std::lock_guard<std::mutex> lk(mu_);
        if (fs < 0 && !failed_) { failed_ = true; status_ = fs; }
    }

    /* A staged weight's input, created once by the first worker to need it, in the first region
     * hole that fits. */
    uint8_t* input(int i) {
        StagedWeight& s = items_[(size_t)i];
        std::call_once(once_[(size_t)i], [&] {
            const int64_t n = align_up(s.in_bytes, kHole);
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto it = holes_.begin(); it != holes_.end(); ++it) {
                    if (it->second < n) continue;
                    s.in = region_ + it->first;
                    if (it->second > n) holes_[it->first + n] = it->second - n;
                    holes_.erase(it);
                    return;
                }
            }
            s.in = new uint8_t[(size_t)s.in_bytes];
            s.own = true;
        });
        return s.in;
    }

    /* Under the lock: free [off, off + n) of the region, merging with adjacent holes. */
    void give_back(int64_t off, int64_t n) {
        auto next = holes_.lower_bound(off);
        if (next != holes_.end() && off + n == next->first) {
            n += next->second;
            next = holes_.erase(next);
        }
        if (next != holes_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) { prev->second += n; return; }
        }
        holes_[off] = n;
    }

    /* Copy each piece of the run that falls in the copy's file range: dense in the destination,
     * one row of a column share at a time. */
    void take(const Copy& c) {
        const LoadRun& q = c.q;
        uint8_t* base = q.stage >= 0 ? input(q.stage) + (intptr_t)q.dst : q.dst;
        int64_t got = 0;
        for (int64_t y = c.j0 > q.foff && q.sp > 0 ? (c.j0 - q.foff) / q.sp : 0; y < q.ny; ++y) {
            const int64_t ps = q.foff + y * q.sp;
            if (ps >= c.j1) break;
            const int64_t lo = ps > c.j0 ? ps : c.j0;
            const int64_t hi = ps + q.wb < c.j1 ? ps + q.wb : c.j1;
            if (hi <= lo) continue;
            std::memcpy(base + y * q.wb + (lo - ps), c.win + (lo - c.w0), (size_t)(hi - lo));
            got += hi - lo;
        }
        if (q.stage >= 0 && got) arrived(q.stage, got);
    }

    int run(StagedWeight& s, Bounce& b) {
        const WeightInfo& w = s.prog->weights[s.wi];
        if (s.fill) {
            const int fs = s.fill(s.in);
            if (fs < 0) return fs;
        }
        /* Stored as read (only reached by a weight with no sweep, no dtype conversion). */
        if (w.identity && !w.widen && !w.narrow) {
            const int64_t n = w.stored_bytes;
            if (!s.dev) { std::memcpy(s.dst, s.in, (size_t)n); return RAD_OK; }
            const int us = b.upload(s.dst, s.in, n, s.device);
            if (us < 0) RAD_ERR("load: '%s': the upload to device %d failed: %s", w.name.c_str(),
                                s.device, rad_strerror(us));
            return us;
        }
        RadTensor pt[RAD_ENC_MAX_PLANES];
        weight_planes(w, pt);
        for (int k = 0; k < w.n_sel; ++k) pt[k].data = s.in + s.plane_off[k];
        const int64_t n = w.stored_bytes;
        std::unique_ptr<uint8_t[]> tmp;
        uint8_t* out = s.dst;
        /* A weight that fits a slot is laid out in pinned memory the copy reads directly. */
        const bool in_slot = s.dev && n <= Bounce::kSlot;
        if (in_slot) {
            RAD_TRY(b.acquire(&out));
        } else if (s.dev && n > Bounce::kKeep) {
            tmp.reset(new uint8_t[(size_t)n]);
            out = tmp.get();
        } else if (s.dev) {
            if (b.out_cap < n) { b.out.reset(new uint8_t[(size_t)n]); b.out_cap = n; }
            out = b.out.get();
        }

        int st = RAD_OK;
        const char* who = "the loader";
        if (w.widen || w.narrow) {
            /* Exact: every bf16 and f16 value is representable in f32, and f32 rounds to bf16 to
             * nearest even. */
            const int64_t cnt = w.sel_rows[0] * w.sel_cols[0];
            const int64_t esz = (int64_t)rad_dtype_bytes(w.stored_dtype, 1);
            if (cnt * esz != n) st = RAD_E_SHAPE;
            else for (int64_t e = 0; e < cnt; ++e)
                rad_store_f32(out, w.stored_dtype, e,
                              rad_load_f32(pt[0].data, pt[0].dtype, e));
        } else {
            const Resolved& r = s.prog->ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
            const RadKernelInfo* ki = r.row->info;
            who = ki->name;
            st = ki->relayout ? ki->relayout(r.geom.params(), r.geom.n_params(), w.lay_operand,
                                             &w.enc, w.sel, pt, w.n_sel, out, n)
                              : RAD_E_UNSUPPORTED;
        }
        if (st < 0) {
            char e[256];
            rad_enc_format(&w.enc, e, sizeof e);
            RAD_ERR("load: %s could not produce '%s' (%s) from %s: %s", who, w.name.c_str(),
                    w.layout_tag.empty() ? "widened" : w.layout_tag.c_str(), e, rad_strerror(st));
            return st;
        }
        if (s.dev) {
            st = in_slot ? b.send(s.dst, n, s.device) : b.upload(s.dst, out, n, s.device);
            if (st < 0) RAD_ERR("load: '%s': the upload to device %d failed: %s", w.name.c_str(),
                                s.device, rad_strerror(st));
        }
        return st;
    }

    std::vector<StagedWeight>& items_;
    std::unique_ptr<std::once_flag[]> once_;   /* per item: its input is made once */
    std::unique_ptr<Uplink[]>  uplinks_;       /* indexed by device */
    int                        n_uplinks_ = 0;
    static constexpr int64_t kHole = 4096;     /* every input starts on a page of its own */
    uint8_t*                   region_ = nullptr;
    std::map<int64_t, int64_t> holes_;        /* the region's free ranges, offset -> bytes */
    std::vector<std::thread>   threads_;
    std::mutex                 mu_;
    std::condition_variable    work_, room_, drained_;
    std::deque<int>            queue_;
    std::deque<Copy>           copies_;
    std::vector<int>           out_;      /* copies outstanding out of each sweep window */
    int64_t budget_ = 0, held_ = 0, pending_ = 0, peak_ = 0;
    bool done_ = false;
    bool audited_ = false;   /* finish() runs its delivery audit once; the destructor calls it again */
    std::atomic<bool> failed_{false};
    int status_ = RAD_OK;
};

/* One pass over the container, serving every rank. The runs (declaration order, grouped by rank)
 * are sorted by file offset into one front-to-back sweep: read a window, hand it to every rank
 * that wants a piece, move on.
 *
 *   - The file is read once; replicated weights (gigabytes on a large container) are not read
 *     once per rank.
 *   - Reads are sequential, which one thread can sustain at the NVMe rate, provided they bypass
 *     the page cache: a buffered pread copies every byte on this thread and caps the rate at
 *     about two thirds (half with the relayout pool's copies). O_DIRECT DMAs into the window.
 *   - Copies overlap reads: a ring of pinned windows with one event per rank each, so reading one
 *     window overlaps the DMAs and pool memcpys out of the others. Serialising, or waiting on the
 *     stream instead of the event, costs about a fifth of the load rate.
 *
 * Pinned host memory is portable across devices in one process, so one window feeds every
 * card. */
static int sweep_container(RadFile* file, std::vector<LoadRun>& runs,
                           const std::vector<int>& devices, RelayoutPool* pool,
                           int64_t* read_out) {
    *read_out = 0;
    if (runs.empty()) return RAD_OK;

    /* Sort by file offset into a reading order; the span tie-break makes the order total, so the
     * same load always issues copies in the same sequence. */
    std::sort(runs.begin(), runs.end(), [](const LoadRun& a, const LoadRun& b) {
        if (a.foff != b.foff) return a.foff < b.foff;
        return a.span > b.span;
    });

    /* Bytes the sweep reads, for the progress line: the union of the runs (not their sum under TP,
     * nor the file size, since the mapped tier is excluded). */
    int64_t want_bytes = 0;
    {
        int64_t hi = -1;
        for (const LoadRun& q : runs) {
            const int64_t a = q.foff, b = a + q.span;
            if (a > hi)      { want_bytes += b - a; hi = b; }
            else if (b > hi) { want_bytes += b - hi; hi = b; }
        }
    }

    int64_t window = 64 << 20;
    /* Widen the window to hold the widest strided piece. Slicing is correct at any width (a cut
     * piece is copied in two halves), but a narrower window doubles the copies. In practice no
     * piece approaches 64 MiB. */
    int64_t widest = 0;
    for (const LoadRun& q : runs) if (q.ny > 1 && q.wb > widest) widest = q.wb;
    if (widest > window) window = align_up(widest, 4096);

    /* Read through gaps up to kGap instead of breaking the stream: on NVMe a megabyte of
     * sequential read costs about as much as starting a new read. Large gaps (a mapped n-gram
     * table, tens of gigabytes) are far above this bound. */
    const int64_t kGap = 4 << 20;

    /* Six windows: host copies out of a window are worker memcpys, so a window is free only once
     * the workers have taken their pieces, and the ring bounds how far reads run ahead. Copies are
     * cut at kPiece so one window spreads over several workers. */
    constexpr int     kWin   = 6;
    constexpr int64_t kPiece = 8 << 20;
    constexpr int64_t kBlk   = DirectFile::alignment();
    DirectFile dio;
    const size_t nr = devices.size();
    std::vector<RadStream> st(nr, nullptr);
    std::vector<RadEvent>  ev(kWin * nr, nullptr);
    std::vector<char>      live(kWin * nr, 0), touched(nr, 0);
    void*    buf[kWin] = {};
    pool->windows(kWin);
    int64_t  read_bytes = 0;
    double   read_s = 0;     /* the part of the sweep's wall time spent reading */

    const int rc = [&]() -> int {
        for (size_t k = 0; k < nr; ++k) {
            /* Streams and events belong to the device current at creation, so bind it here; the
             * copies themselves need no bind, since a stream carries its device. */
            RAD_TRY(rad_dev_set(devices[k]));
            RAD_TRY(rad_stream_create(&st[k], 0));
            for (int b = 0; b < kWin; ++b) RAD_TRY(rad_event_create(&ev[(size_t)b * nr + k]));
        }
        /* O_DIRECT needs block-aligned offset, length and buffer, while a chunk falls wherever its
         * runs do, so a window is read from the block below the chunk to the block above it (two
         * blocks wider). A filesystem that refuses O_DIRECT is read buffered. */
        RAD_TRY(dio.open(file->path(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
        for (int b = 0; b < kWin; ++b) {
            buf[b] = rad_dev_alloc(window + 2 * kBlk, RAD_MEM_HOST_PINNED);
            if (!buf[b]) {
                RAD_ERR("load: no %s pinned staging window (the load needs %d); free host memory",
                        humanb(window).c_str(), kWin);
                return RAD_E_NOMEM;
            }
        }

        int cur = 0;

        /* Read chunk [c0, c1) into window `b`; `*at` receives its first byte. Whole blocks up to
         * the file's last full block; only the tail past it uses DirectFile's bounce. When read
         * buffered, drop the window's pages afterwards, or tens of gigabytes of dead cache force
         * reclaim that the reads then wait on. */
        const int64_t whole = file->size() / kBlk * kBlk;
        auto fill = [&](int b, int64_t c0, int64_t c1, const uint8_t** at) -> int {
            const auto t = std::chrono::steady_clock::now();
            const int64_t a0 = c0 / kBlk * kBlk;
            const int64_t a1 = std::min(align_up(c1, kBlk), whole);
            uint8_t* w = (uint8_t*)buf[b];
            if (a1 > a0) RAD_TRY(dio.read_at(w, a0, a1 - a0));
            if (c1 > a1) RAD_TRY(dio.read_at(w + (a1 - a0), a1, c1 - a1));
            read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            read_bytes += c1 - c0;
            if (!dio.direct()) file->drop_range(c0, c1 - c0);
            *at = w + (c0 - a0);
            return RAD_OK;
        };

        /* Issue the part of a run that lies in chunk [c0, c1). Chunks are file ranges, not runs, so
         * runs over the same entry (a column-sharded weight's per-rank runs, half a row apart)
         * share one read. Pieces wholly inside the chunk go as one 2D copy; only a piece cut by a
         * chunk boundary is copied separately. */
        auto one = [&](const LoadRun& q, uint8_t* dst, const uint8_t* src, int64_t len) -> int {
            touched[(size_t)q.rank] = 1;
            return rad_memcpy_async(dst, src, len, st[(size_t)q.rank]);
        };
        auto many = [&](const LoadRun& q, uint8_t* dst, const uint8_t* src, int64_t n) -> int {
            touched[(size_t)q.rank] = 1;
            return rad_memcpy_2d_async(dst, q.wb, src, q.sp, q.wb, n, st[(size_t)q.rank]);
        };
        auto issue = [&](const LoadRun& q, const uint8_t* win, int64_t c0, int64_t c1,
                         int slot) -> int {
            /* Host destinations are memcpys done by the pool's workers: a staged run into its
             * weight's input (counted as arrived), any other into its host pool slot. */
            if (q.stage >= 0 || !q.dev) {
                if (pool->failed()) return RAD_E_STATE;
                if (q.stage >= 0) pool->reserve(q.stage);
                const int64_t a = q.foff > c0 ? q.foff : c0;
                const int64_t z = q.foff + q.span < c1 ? q.foff + q.span : c1;
                for (int64_t j0 = a; j0 < z; j0 += kPiece)
                    pool->copy({ win, c0, j0, j0 + kPiece < z ? j0 + kPiece : z, q, slot });
                return RAD_OK;
            }
            if (q.ny <= 1) {
                const int64_t lo = q.foff > c0 ? q.foff : c0;
                const int64_t hi = q.foff + q.wb < c1 ? q.foff + q.wb : c1;
                if (hi <= lo) return RAD_OK;
                return one(q, q.dst + (lo - q.foff), win + (lo - c0), hi - lo);
            }
            int64_t y = c0 > q.foff && q.sp > 0 ? (c0 - q.foff) / q.sp : 0;
            while (y < q.ny) {
                const int64_t ps = q.foff + y * q.sp;
                if (ps >= c1) break;
                const int64_t lo = ps > c0 ? ps : c0;
                const int64_t hi = ps + q.wb < c1 ? ps + q.wb : c1;
                if (hi <= lo) { ++y; continue; }
                if (lo == ps && hi == ps + q.wb) {
                    int64_t n = 1;
                    while (y + n < q.ny && q.foff + (y + n) * q.sp + q.wb <= c1) ++n;
                    RAD_TRY(many(q, q.dst + y * q.wb, win + (ps - c0), n));
                    y += n;
                } else {
                    RAD_TRY(one(q, q.dst + y * q.wb + (lo - ps), win + (lo - c0), hi - lo));
                    ++y;
                }
            }
            return RAD_OK;
        };
        /* Before reusing a window, wait for the copies issued from it a ring turn ago: by event,
         * not stream sync (the stream also holds the other windows' copies this read should
         * overlap), and for the pool's memcpys out of it. */
        auto acquire = [&](int b) -> int {
            for (size_t k = 0; k < nr; ++k)
                if (live[(size_t)b * nr + k]) {
                    RAD_TRY(rad_event_sync(ev[(size_t)b * nr + k]));
                    live[(size_t)b * nr + k] = 0;
                }
            pool->drain(b);
            return RAD_OK;
        };
        auto release = [&](int b) -> int {
            for (size_t k = 0; k < nr; ++k)
                if (touched[k]) {
                    RAD_TRY(rad_event_record(ev[(size_t)b * nr + k], st[k]));
                    live[(size_t)b * nr + k] = 1;
                    touched[k] = 0;
                }
            return RAD_OK;
        };

        const auto t0 = std::chrono::steady_clock::now();
        int64_t    last_note = 0;
        /* Progress lines name a container offset, which `rad-info -v` maps back to a weight, to
         * localise a stalled sweep. Every 8 GiB by default; RADIANCE_DEBUG_LOAD_EVERY_MIB sets a
         * finer interval. */
        int64_t kNoteEvery = 8LL << 30;
        if (const char* e = getenv("RADIANCE_DEBUG_LOAD_EVERY_MIB")) {
            const long long v = atoll(e);
            if (v > 0) kNoteEvery = (int64_t)v << 20;
        }
        size_t i = 0;
        while (i < runs.size()) {
            /* A group is a stretch of file: every run chaining to this one within kGap, across
             * ranks and weights, however long. A group larger than a window is read window by
             * window. */
            const int64_t g0 = runs[i].foff;
            int64_t g1 = g0 + runs[i].span;
            size_t  j  = i + 1;
            for (; j < runs.size(); ++j) {
                if (runs[j].foff - g1 > kGap) break;
                const int64_t end = runs[j].foff + runs[j].span;
                if (end > g1) g1 = end;
            }

            /* `lo` is the first unfinished run. Runs are sorted by offset, so one that ends before
             * the chunk is done for good and the scan never goes back. */
            size_t lo = i;
            for (int64_t c0 = g0; c0 < g1; ) {
                const int64_t c1 = g1 < c0 + window ? g1 : c0 + window;
                RAD_TRY(acquire(cur));
                const uint8_t* win = nullptr;
                RAD_TRY(fill(cur, c0, c1, &win));
                while (lo < j && runs[lo].foff + runs[lo].span <= c0) ++lo;
                for (size_t k = lo; k < j && runs[k].foff < c1; ++k)
                    RAD_TRY(issue(runs[k], win, c0, c1, cur));
                RAD_TRY(release(cur));
                cur = (cur + 1) % kWin;
                c0 = c1;

                if (read_bytes - last_note >= kNoteEvery) {
                    last_note = read_bytes;
                    const double s = std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - t0).count();
                    RAD_INFO("load: %s of %s read, %.1f GB/s, at container offset %lld",
                             humanb(read_bytes).c_str(), humanb(want_bytes).c_str(),
                             read_bytes / (s > 0 ? s : 1) / 1e9, (long long)c0);
                }
            }
            i = j;
        }

        /* The last host synchronisation before serving (spec §5.4). */
        for (size_t k = 0; k < nr; ++k) RAD_TRY(rad_stream_sync(st[k]));
        for (int b = 0; b < kWin; ++b) pool->drain(b);

        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
        /* Wall time vs disk time: when they match, the sweep is at the drive's ceiling; the
         * difference is copies that did not overlap a read (host memcpys, the issue loop). */
        RAD_INFO("load: one pass over the container, %s read in %.1f s (%.1f GB/s) for %zu "
                 "rank(s); %.1f s of that was the disk (%.1f GB/s)",
                 humanb(read_bytes).c_str(), s, read_bytes / (s > 0 ? s : 1) / 1e9, nr,
                 read_s, read_bytes / (read_s > 0 ? read_s : 1) / 1e9);
        return RAD_OK;
    }();

    /* Release the page cache of weights never read from the file again, leaving it to the mapped
     * tier (e.g. a mapped n-gram table, read from its mapping for the process lifetime). */
    file->drop_blob_cache();
    /* Drain before freeing: a sweep that failed part-way may have copies outstanding. */
    for (int b = 0; b < kWin; ++b) pool->drain(b);
    for (int b = 0; b < kWin; ++b) if (buf[b]) rad_dev_free(buf[b], RAD_MEM_HOST_PINNED);
    for (size_t k = 0; k < ev.size(); ++k) if (ev[k]) rad_event_destroy(ev[k]);
    for (size_t k = 0; k < nr; ++k) if (st[k]) rad_stream_destroy(st[k]);
    *read_out = read_bytes;
    return rc;
}

/* Read one rank's share of a checkpoint weight's selected planes from the mapped tensors into
 * `in` at the pool's offsets: whole rows in one read, a column share a block of rows at a time.
 * A reshaped whole plane has the same bytes, so it is read in the checkpoint's rows. */
static int fill_from_checkpoint(const CkptWeight& cw, const std::vector<PlaneShare>& shares,
                                const std::vector<int>& sel, const std::vector<int64_t>& offs,
                                const std::string& name, uint8_t* in) {
    std::vector<uint8_t> rows;
    std::string why;
    for (size_t k = 0; k < shares.size(); ++k) {
        const PlaneShare& sh = shares[k];
        uint8_t* at = in + offs[k];
        const RadEncPlane& p = cw.enc.plane[sel[k]];
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&p, cw.rows, cw.cols, &pr, &pc);
        const int64_t crb = rad_enc_row_bytes(p.dtype, pc);
        for (const PlaneShare::Rect& q : sh.rects) {
            if (q.byte0 == 0 && q.bytes == sh.row_bytes) {
                const int64_t off = q.row0 * sh.row_bytes, n = q.rows * sh.row_bytes;
                if (crb <= 0 || off % crb || n % crb) {
                    RAD_ERR("load: '%s': rows [%lld, %lld) of its '%s' plane do not fall on the "
                            "checkpoint's rows", name.c_str(), (long long)q.row0,
                            (long long)(q.row0 + q.rows), p.role);
                    return RAD_E_SHAPE;
                }
                if (ckpt_plane_rows(cw, sel[k], off / crb, n / crb, at, &why) != RAD_OK) {
                    RAD_ERR("load: '%s': %s", name.c_str(), why.c_str());
                    return RAD_E_FORMAT;
                }
                at += n;
                continue;
            }
            const int64_t step = std::max<int64_t>(1, (64ll << 20) / std::max<int64_t>(crb, 1));
            for (int64_t r0 = 0; r0 < q.rows; r0 += step) {
                const int64_t nr = std::min(step, q.rows - r0);
                rows.resize((size_t)(nr * crb));
                if (ckpt_plane_rows(cw, sel[k], q.row0 + r0, nr, rows.data(), &why) != RAD_OK) {
                    RAD_ERR("load: '%s': %s", name.c_str(), why.c_str());
                    return RAD_E_FORMAT;
                }
                for (int64_t r = 0; r < nr; ++r) {
                    std::memcpy(at, rows.data() + r * crb + q.byte0, (size_t)q.bytes);
                    at += q.bytes;
                }
            }
        }
    }
    return RAD_OK;
}

/* Lever DLW: this rank's share of a sidecar entry's selected planes, out of the sidecar's mapping, laid
 * out as the sweep lays a container entry's (each rectangle's rows packed, the planes at `offs`). */
static int fill_from_sidecar(const RadFile& side, const RadFileEntry& se, const std::vector<PlaneShare>& shares,
                             const std::vector<int>& sel, const std::vector<int64_t>& offs, const std::string& name,
                             uint8_t* in) {
    for (size_t k = 0; k < shares.size(); ++k) {
        const PlaneShare& sh = shares[k];
        const RadFilePlane& pk = side.plane(se, sel[k]);
        const uint8_t* base = side.data(pk);
        uint8_t* at = in + offs[k];
        for (const PlaneShare::Rect& q : sh.rects) {
            if (q.rows <= 0) continue;
            const int64_t a = q.row0 * sh.row_bytes + q.byte0, len = (q.rows - 1) * sh.row_bytes + q.bytes;
            if (a < 0 || a + len > (int64_t)pk.bytes) {
                RAD_ERR("load: '%s' would read [%lld, %lld) of a %llu-byte '%s' plane of the weight sidecar %s",
                        name.c_str(), (long long)a, (long long)(a + len), (unsigned long long)pk.bytes,
                        side.encoding(se).plane[sel[k]].role, side.path());
                return RAD_E_FORMAT;
            }
            if (q.byte0 == 0 && q.bytes == sh.row_bytes) {
                std::memcpy(at, base + a, (size_t)(q.rows * q.bytes));
                at += q.rows * q.bytes;
                continue;
            }
            for (int64_t y = 0; y < q.rows; ++y) {
                std::memcpy(at, base + a + y * sh.row_bytes, (size_t)q.bytes);
                at += q.bytes;
            }
        }
    }
    return RAD_OK;
}

/* The heat engine's parameters: the shipped HeatParams, with policy knobs from the environment
 * for A/B runs (docs/GUIDE.md section 8). RADIANCE_HEAT_PREFILL is HeatParams::prefill_share,
 * clamped to 0..1; RADIANCE_HEAT_CREDIT_CAP is HeatParams::credit_cap, taken when above 0;
 * RADIANCE_HEAT_MOVES is HeatParams::moves_per_step, 1..1024 (the mover's turnover slots follow
 * it, mover_turnover_from_env); RADIANCE_HEAT_PREFILL_DECAY (0..1, exclusive) turns on the dual
 * heat with that prefill decay, RADIANCE_HEAT_PREFILL_GAIN (> 0) scales its credit,
 * RADIANCE_HEAT_DECODE_PIN (0..0.99) protects that fraction of the resident set by decode heat. Unset, empty or not a number: the default, the latter with a
 * warning. Placement never changes an output, so none of them changes what a request returns,
 * only where its experts are read from. */
static HeatParams heat_params_from_env() {
    HeatParams hp;
    const auto num = [](const char* k, float* out) {
        const char* e = getenv(k);
        if (!e || !*e) return false;
        char* end = nullptr;
        const float v = std::strtof(e, &end);
        if (end == e || *end || !(v == v) || v > 3.0e38f || v < -3.0e38f) {
            RAD_WARN("%s=%s is not a number; the heat engine keeps its default", k, e);
            return false;
        }
        *out = v;
        return true;
    };
    float v = 0.0f;
    if (num("RADIANCE_HEAT_PREFILL", &v)) hp.prefill_share = std::min(1.0f, std::max(0.0f, v));
    if (num("RADIANCE_HEAT_CREDIT_CAP", &v) && v > 0.0f) hp.credit_cap = v;
    if (num("RADIANCE_HEAT_MOVES", &v) && v >= 1.0f) hp.moves_per_step = (int)std::min(v, 1024.0f);
    if (num("RADIANCE_HEAT_PREFILL_DECAY", &v) && v > 0.0f && v < 1.0f) hp.prefill_decay = v;
    if (num("RADIANCE_HEAT_PREFILL_GAIN", &v) && v > 0.0f) hp.prefill_gain = v;
    if (num("RADIANCE_HEAT_DECODE_PIN", &v) && v > 0.0f) hp.decode_pin = std::min(v, 0.99f);
    /* Lever LF (ds41-lf): the long-memory decode heat's decay (HeatParams::long_decay), read only by the lent
     * slots' fill under fn4 place_lf 1. */
    if (num("RADIANCE_PLACE_LF_DECAY", &v) && v > 0.0f && v < 1.0f) hp.long_decay = v;
    /* Lever HB (ds41-sahb): the long-memory prefill heat's decay (HeatParams::hb_decay), read only under fn4 place_hb. */
    if (num("RADIANCE_PLACE_HB_DECAY", &v) && v > 0.0f && v < 1.0f) hp.hb_decay = v;
    /* Lever L2 (ds41-swl): the swap guard's halves at start, in hundredths (heat_env_x100: "1.5", "0.75"); unset: the
     * shipped 1.5 / 1.25, untouched. fn4 heat_min_gain_x100 / heat_hyst_x100 change them between steps. */
    if (const char* e = getenv("RADIANCE_HEAT_MIN_GAIN"); e && *e) {
        const int x = heat_env_x100(e, 0, kHeatMinGainX100Max);
        if (x >= 0) hp.min_gain = heat_x100(x);
        else RAD_WARN("RADIANCE_HEAT_MIN_GAIN=%s is not 0 .. 100 (hundredths); the heat engine keeps min_gain %.2f", e,
                      (double)hp.min_gain);
    }
    if (const char* e = getenv("RADIANCE_HEAT_HYSTERESIS"); e && *e) {
        const int x = heat_env_x100(e, kHeatHystX100Min, kHeatHystX100Max);
        if (x >= 0) hp.hysteresis = heat_x100(x);
        else RAD_WARN("RADIANCE_HEAT_HYSTERESIS=%s is not 1 .. 10 (hundredths); the heat engine keeps hysteresis %.2f", e,
                      (double)hp.hysteresis);
    }
    hp.body_pin_layers = heat_body_pin_from_env();   /* tp8 loop P124 (lever BLP) */
    return hp;
}

/* The lent slots a slab class keeps free for swaps (MoverConfig::turnover_slots), from the move
 * budget as planner.h derives RAD_PLACE_TURNOVER_SLOTS: a swap holds a slot about three steps, so
 * 3 x moves, less the shadow slots the planner already gives. RADIANCE_PLACE_TURNOVER (>= 0) sets
 * it outright. The mover caps it at the shipped count scaled to the class's shadow slots, so it
 * only ever shrinks: a smaller budget hands those slots back to the loan's experts. */
static int mover_turnover_from_env(const HeatParams& hp) {
    int t = hp.moves_per_step == RAD_PLACE_MOVES_PER_STEP
                ? RAD_PLACE_TURNOVER_SLOTS
                : std::max(0, 3 * hp.moves_per_step - RAD_PLACE_SHADOW_SLOTS);
    if (const char* e = getenv("RADIANCE_PLACE_TURNOVER"); e && *e) {
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (end != e && !*end && n >= 0 && n <= 1 << 20) t = (int)n;
        else RAD_WARN("RADIANCE_PLACE_TURNOVER=%s is not a count; the mover keeps %d", e, t);
    }
    return t;
}

int Engine::load_weights() {
    int64_t total = 0, n_loaded = 0, n_missing = 0;
    /* Counted apart from `n_loaded`: mapped weights are published in place, not loaded. */
    int64_t n_mapped = 0, mapped_bytes = 0;
    /* Lever DLW: weights a sidecar's entry stands in for (also in n_loaded / total). */
    int64_t n_side = 0, side_bytes = 0;

    /* Two phases. The walk decides which rank wants which bytes, where they land, and what is
     * refused, without touching the disk; sweep_container then reads the container once in file
     * order (reading per rank in declaration order would run far below the sequential rate and
     * read replicated weights once per rank). */
    std::vector<LoadRun> runs;
    std::vector<StagedWeight> staged;
    int64_t n_out = 0;      /* destination overruns reported, capped */

    /* ============================================================== the walk */
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        /* Bind before allocating for this rank (as in plan()). */
        RAD_TRY(rad_dev_set(r->device));

        /* The container is the file tier (--weights-disk-tier places units on Tier::SSD), so the
         * mover needs its path. It reads the container with O_DIRECT: weights are RAD_ALIGN_UNIT-
         * aligned (rad_format.h), DirectFile's alignment, so stages take the no-bounce path. */
        const HeatParams hp = heat_params_from_env();
        MoverConfig mc{};
        mc.container_path = file_ ? cfg_.model : std::string();
        mc.turnover_slots = mover_turnover_from_env(hp);
        /* Lever PRB (RADIANCE_PP_PRB=1 at start): every routed trunk class keeps host copies (Mover::prompt_swap). */
        if (const char* e = std::getenv("RADIANCE_PP_PRB"); e && !std::strcmp(e, "1")) {
            mc.trunk_keep = true;
            mc.trunk_layers = r->program.meta.n_layers > 0 ? (int32_t)r->program.meta.n_layers : -1;
            /* Lever PHK (PRB track dev1129 29.11.): RADIANCE_PP_PRB_KEEP_FROM=L (1 .. n_layers) -- host copies only for the resident
             * units of layers >= L (MoverConfig::trunk_keep_from); unset / empty / 0 / not a whole number in range = every unit (today). */
            if (const char* k = std::getenv("RADIANCE_PP_PRB_KEEP_FROM"); k && *k) {
                char* end = nullptr;
                const long v = std::strtol(k, &end, 10);
                if (end && !*end && v >= 1 && (mc.trunk_layers < 0 || v <= mc.trunk_layers)) mc.trunk_keep_from = (int32_t)v;
                else if (std::strcmp(k, "0") != 0 && r->index == 0)
                    RAD_WARN("RADIANCE_PP_PRB_KEEP_FROM=%s is not a layer in 1 .. %d: lever PHK stays off (every unit keeps its host copy)",
                             k, (int)mc.trunk_layers);
            }
        }
        /* Lever DL: RADIANCE_DRAFT_LEND set at start (any value; it is the switch's start value)
         * declares the drafter's lend. Only a block drafter: its experts run in its query pass alone
         * (deepseek41.cpp dsp_declare), while a serial head's history pass runs every step. */
        if (const char* e = std::getenv("RADIANCE_DRAFT_LEND"); e && *e) {
            const RadDrafterDecl& dd = r->program.drafter;
            if (dd.kind == RAD_DRAFT_BLOCK && dd.depth > 0 && cfg_.n_spec > 0 && r->program.meta.n_layers > 0) {
                mc.draft_keep_from = (int32_t)r->program.meta.n_layers;
                dl_declared_ = true;
            } else if (r->index == 0) {
                RAD_INFO("RADIANCE_DRAFT_LEND=%s: this deployment has no block drafter drafting "
                         "(--num-speculative-tokens N with a DSpark-style head); nothing to lend", e);
            }
        }
        /* A file-tier weight the kernel relayouts is relaid on every read, by the kernel's own
         * relayout, as the relayout pool does once for a resident one. */
        {
            const Program* prog = &r->program;
            Mover* mv = &r->mover;
            r->mover.set_file_relayout([prog, mv](const WeightInfo& w, const RadTensor* planes,
                                              void* dst, int64_t dst_bytes) {
                const RadKernelInfo* ki = weight_layout_kernel(*prog, w);
                if (!ki || !ki->relayout) return (int)RAD_E_STATE;
                const Resolved& rs =
                    prog->ops[(size_t)w.lay_op].bands[(size_t)w.lay_band].dom[w.lay_dom];
                /* The trellis forms are the routed experts and the file-tier hot path: write the
                 * stored form on the card, not on the host. The host walk stays for the rest. */
                const RadEncPlane* tp = rad_enc_plane(&w.enc, "trellis");
                if (tp && tp->kind == RAD_PLANE_TABLE) {
                    uint32_t bits = 0;
                    const uint8_t* codes = nullptr;
                    const uint8_t* table = nullptr;
                    const uint32_t* mad = nullptr;
                    for (int i = 0; i < w.n_sel; ++i) {
                        const RadEncPlane& pk = w.enc.plane[w.sel[i]];
                        if (!std::strcmp(pk.role, "codes")) {
                            codes = (const uint8_t*)planes[i].data;
                            bits = pk.dtype == RAD_U2 ? 2u : pk.dtype == RAD_U3 ? 3u : 0u;
                        } else if (!std::strcmp(pk.role, "trellis")) {
                            table = (const uint8_t*)planes[i].data;
                        } else if (!std::strcmp(pk.role, "trellis.mad")) {
                            mad = (const uint32_t*)planes[i].data;
                        }
                    }
                    uint32_t L = 0;
                    for (int64_t e = tp->extent[0]; e > 1; e >>= 1) ++L;
                    const int64_t N = w.stored_shape[0] ? w.stored_shape[0] : w.sel_rows[0];
                    const int64_t K = w.stored_shape[1] ? w.stored_shape[1] : w.sel_cols[0];
                    const int64_t entries = tp->extent[0];
                    void* plug = nullptr;
                    if (const char* home = std::getenv("RADIANCE_HOME")) {
                        const std::string so = std::string(home) + "/kernels/libr4d.so";
                        plug = dlopen(so.c_str(), RTLD_NOW | RTLD_NOLOAD);
                        if (!plug) plug = dlopen(so.c_str(), RTLD_NOW);
                    }
                    auto* gpu = plug ? (IqrGpuRelayout)dlsym(plug, "r4d_iqr_relayout_gpu") : nullptr;
                    static int once = 0;
                    if (!once && !gpu) {
                        once = 1;
                        fprintf(stderr, "I iqr file relayout: gpu symbol missing (%s)\n",
                                plug ? "dlsym" : "dlopen");
                    }
                    if (bits && codes && table && gpu && gpu(codes, dst, N, K, bits, L,
                                                             (uint32_t)entries, table, mad, dst_bytes,
                                                             (void*)mv->transfer_stream()) == RAD_OK) {
                        if (!once) { once = 1; fprintf(stderr, "I iqr file relayout: gpu\n"); }
                        return (int)RAD_OK;
                    }
                }
                return ki->relayout(rs.geom.params(), rs.geom.n_params(), w.lay_operand, &w.enc,
                                    w.sel, planes, w.n_sel, dst, dst_bytes);
            });
        }
        RAD_TRY(r->mover.init(r->program, r->plan, mc, &r->pools));
        /* What the mover took, before the first copy. Its slabs are allocated in init, so the pool
         * is as full as it will get; a load stopping with zero free is a placement failure, not
         * a loader one. */
        RAD_INFO("load: rank %d, mover took %s, weights pool %s free of %s", r->index,
                 humanb(r->pools.weights().used()).c_str(),
                 humanb(r->pools.weights().avail()).c_str(),
                 humanb(r->pools.weights().used() + r->pools.weights().avail()).c_str());

        /* The heat engine, bound to the same plan. On a static plan (all_vram, --deterministic) it
         * returns RAD_OK with `enabled() == false`. */
        heat_prefill_share_ = hp.prefill_share;
        heat_dual_ = hp.prefill_decay > 0.0f && hp.prefill_decay < 1.0f;
        {
            /* ds41-lf: a draft head's units (layers past the trunk's) are counted apart by slot class. */
            HeatParams hpr = hp;
            hpr.trunk_layers = r->program.meta.n_layers > 0 ? (int32_t)r->program.meta.n_layers : -1;
            RAD_TRY(r->heat.init(r->plan, hpr));
            /* tp8 loop P124 (lever BLP): what the layer pin took, said once a rank (log only). */
            if (hpr.body_pin_layers > 0)
                RAD_INFO("[%d] heat engine: lever BLP (RADIANCE_HEAT_BODY_PIN=1, RADIANCE_PLACE_BODY_LAYERS=%d, tp8 loop P124): "
                         "%lld routed units of layers below %d are never a demotion victim, %lld of them on the card at start%s",
                         r->index, (int)hpr.body_pin_layers, (long long)r->heat.body_pinned(), (int)hpr.body_pin_layers,
                         (long long)r->heat.body_pinned_resident(),
                         r->heat.enabled() ? "" : " (the heat engine is off: a static plan moves nothing)");
        }

        /* Every destination must lie inside the weights pool. A copy past its end targets memory
         * the process does not own, which on this driver does not fault: the copy never completes
         * and the host spins in the runtime, like a hang. Checked for every copy before any
         * starts. */
        const uint8_t* wp_lo = (const uint8_t*)r->pools.weights().base();
        const uint8_t* wp_hi = wp_lo + r->pools.weights().bytes();
        auto dst_fits = [&](const void* p, int64_t len, const char* nm) {
            const uint8_t* q = (const uint8_t*)p;
            if (!wp_lo || (q >= wp_lo && q + len <= wp_hi)) return true;
            if (++n_out <= 8)
                RAD_ERR("rank %d: '%s' writes %lld bytes at %p, which is outside the %s weights "
                        "pool [%p, %p). The slot was carved from somewhere else, or past the end.",
                        r->index, nm, (long long)len, p,
                        humanb(r->pools.weights().bytes()).c_str(), (const void*)wp_lo,
                        (const void*)wp_hi);
            return false;
        };

        /* And every source range must lie inside its plane. Offsets depend on the rank index
         * (rank 0 always starts at the plane's start, so it never exercises the arithmetic), and
         * an overrun would read the wrong weight. */
        const int64_t file_bytes = file_ ? file_->size() : 0;

        for (size_t i = 1; i < r->program.weights.size(); ++i) {
            WeightInfo& w = r->program.weights[i];
            /* The planes' source: a container entry or the checkpoint tensors declare resolved,
             * giving the encoding and logical shape the share is cut in. Lever DLW: a weight
             * sidecar's entry stands in for the container's of the same name (open_weight_sidecar);
             * its planes are staged like a checkpoint's, read by the workers, not the sweep. */
            const RadFileEntry* se = side_ ? side_->find(w.source) : nullptr;
            const RadFileEntry* e = se ? nullptr : file_ ? file_->find(w.source) : nullptr;
            const CkptWeight* cw = ckpt_src_ ? ckpt_src_->find(w.source) : nullptr;
            if (!e && !cw && !se) {
                if (w.decl.optional) continue;
                const std::string why = ckpt_src_ ? ckpt_src_->missing(w.source) : std::string();
                if (!why.empty())
                    RAD_ERR("rank %d: '%s' was declared over '%s', and %s", r->index,
                            w.name.c_str(), w.source.c_str(), why.c_str());
                else
                    RAD_ERR("rank %d: '%s' was declared over '%s', which is not in %s",
                            r->index, w.name.c_str(), w.source.c_str(), cfg_.model.c_str());
                ++n_missing;
                continue;
            }
            const RadEncoding& src_enc = se ? side_->encoding(*se) : e ? file_->encoding(*e) : cw->enc;
            const uint32_t src_rank = se ? se->rank : e ? e->rank : cw->rank;
            const int64_t* src_shape = se ? se->shape : e ? e->shape : cw->shape;

            /* The source must hold the encoding declare saw (rad_weight_encoding) and every layout
             * hook answered for; otherwise refuse rather than relayout the wrong bytes. */
            if (!rad_enc_equal(&src_enc, &w.enc)) {
                char want[256], have[256];
                rad_enc_format(&w.enc, want, sizeof want);
                rad_enc_format(&src_enc, have, sizeof have);
                RAD_ERR("rank %d: '%s' was declared against '%s' as %s, and %s holds it as %s",
                        r->index, w.name.c_str(), w.source.c_str(), want,
                        se ? side_->path() : cfg_.model.c_str(), have);
                return RAD_E_FORMAT;
            }

            /* Copy the planner's decision (Plan::weight[], a parallel array) onto WeightInfo.
             * Ctx::bind_weights picks RAD_DOMAIN_HOST only when every weight operand has
             * Site::Host, so without this host-site execution is unreachable. file_offset (the
             * selected plane's) is what Mover::stage preads for a weight read in place
             * (weight_file_direct); unset, it would read the file header. Set before the residency
             * lookup, because a file-tier weight has no address yet and `continue`s below. */
            w.tier        = r->plan.weight[i].tier;
            w.site        = r->plan.weight[i].site;
            w.slab_slot   = r->plan.weight[i].slab_slot;
            w.file_offset = e ? file_->plane(*e, w.sel[0]).offset : 0;
            for (int k = 0; k < w.n_sel && e; ++k)
                w.file_plane_offset[k] = file_->plane(*e, w.sel[k]).offset;
            const bool direct = weight_file_direct(w, cfg_.tp);
            /* The file tier also serves a weight it relays on every read (weight_file_relaid):
             * each selected plane whole in the container, as many bytes as the plane holds. */
            const bool relaid = w.tier == Tier::SSD && e &&
                                weight_file_relaid(r->program, w, cfg_.tp);
            if (relaid)
                for (int k = 0; k < w.n_sel; ++k) {
                    const RadFilePlane& pk = file_->plane(*e, w.sel[k]);
                    const int64_t want = w.sel_rows[k] *
                        rad_dtype_bytes(file_->encoding(*e).plane[w.sel[k]].dtype, w.sel_cols[k]);
                    if ((int64_t)pk.bytes != want) {
                        RAD_ERR("rank %d: '%s' is relaid from the file tier, and its '%s' plane "
                                "holds %lld bytes where the whole plane is %lld", r->index,
                                w.name.c_str(), file_->encoding(*e).plane[w.sel[k]].role,
                                (long long)pk.bytes, (long long)want);
                        return RAD_E_FORMAT;
                    }
                }
            if (se && (w.tier == Tier::Mapped || w.tier == Tier::SSD)) {
                RAD_ERR("rank %d: '%s' comes from the weight sidecar %s (RADIANCE_WEIGHT_SIDECAR) and was "
                        "placed on the %s tier, which reads the container where it lies; a sidecar's "
                        "weight is loaded into a pool", r->index, w.name.c_str(), side_->path(),
                        tier_name(w.tier));
                return RAD_E_STATE;
            }
            if ((w.tier == Tier::Mapped || w.tier == Tier::SSD) && (!direct || !e) && !relaid) {
                RAD_ERR("rank %d: '%s' was placed on the %s tier, which reads the container where "
                        "it lies, and its stored form is not the container's (%s)", r->index,
                        w.name.c_str(), tier_name(w.tier),
                        w.widen ? "widened at load"
                                : w.narrow ? "narrowed at load"
                                           : w.identity ? "a shard of it"
                                                        : w.layout_tag.c_str());
                return RAD_E_STATE;
            }

            /* The mapped tier is published, not loaded: the container stays mmapped for the
             * engine's life (core/format/radfile.cpp), and the sweep never reads these bytes.
             * Publish through the residency table too, not only WeightInfo::ptr, because
             * Ctx::resolve_weight reads the table whenever a mover exists. */
            if (w.tier == Tier::Mapped) {
                const RadFilePlane& p0 = file_->plane(*e, w.sel[0]);
                const int64_t n = (int64_t)p0.bytes;
                if (n != w.stored_bytes) {
                    RAD_ERR("'%s': the container's '%s' plane has %lld bytes, the declaration "
                            "wants %lld", w.name.c_str(), file_->encoding(*e).plane[w.sel[0]].role,
                            (long long)n, (long long)w.stored_bytes);
                    return RAD_E_FORMAT;
                }
                w.ptr = (void*)file_->data(p0);
                w.host_ptr = w.ptr;
                /* --ngram-placement ram: the gather reads a copy instead of the mapping: pinned
                 * memory for a device kernel on the zero-copy site, or locked memory for the host
                 * gather. If auto's copy fails, the table stays in the container (a card's gather
                 * moves to the host); if `ram` was asked for, startup fails. */
                if (cfg_.ngram_resolved == TablePlacement::Ram &&
                    is_ngram_table(r->program, (rad_weight)i)) {
                    const bool card = w.site == Site::DeviceZeroCopy;
                    void* copy = nullptr;
                    std::string why;
                    const int cs = copy_table((const uint8_t*)w.ptr, n, (int64_t)p0.offset, card,
                                              &copy, &why);
                    if (cs == RAD_OK) {
                        void* on_card = card ? rad_dev_device_ptr(copy) : nullptr;
                        w.ptr = on_card ? on_card : copy;
                        w.host_ptr = copy;
                        r->mover.publish_mapped((rad_weight)i, w.ptr);
                        continue;   /* reported once, by copy_table, and not as mapped */
                    }
                    const char* into = card ? "pinned" : "locked";
                    if (cfg_.ngram_placement == TablePlacement::Ram) {
                        RAD_ERR("--ngram-placement ram: '%s' could not be copied into %s memory: "
                                "%s", w.name.c_str(), into, why.c_str());
                        return cs;
                    }
                    if (card && !ngram_gather_to_host()) {
                        RAD_ERR("--ngram-placement auto: '%s' could not be copied into pinned "
                                "memory (%s), and no loaded kernel plugin gathers it on the host, "
                                "which is what reads it from the container", w.name.c_str(),
                                why.c_str());
                        return cs;
                    }
                    RAD_WARN("--ngram-placement auto: '%s' could not be copied into %s memory "
                             "(%s); it is read from the container%s", w.name.c_str(), into,
                             why.c_str(), card ? " by the host gather" : "");
                    cfg_.ngram_resolved = TablePlacement::Disk;
                    decide("--ngram-placement", "disk",
                           fmt("auto chose a %s copy in RAM, which could not be made (%s); the "
                               "rows are read from the container%s", into, why.c_str(),
                               card ? " by the host gather" : ""));
                }
                /* --ngram-placement disk=DIR: the table's own file instead of the container. */
                if (cfg_.ngram_resolved == TablePlacement::Disk && !cfg_.ngram_disk_dir.empty() &&
                    is_ngram_table(r->program, (rad_weight)i) && n >= kTableShareMin) {
                    void* m = nullptr;
                    for (size_t k = 0; k < table_files_.size() && !m; ++k)
                        if (table_file_src_[k] == w.host_ptr) m = table_files_[k].base;
                    std::string why;
                    if (!m) {
                        const int fs = table_file_map((const uint8_t*)w.ptr, n, (int64_t)p0.offset,
                                                      &m, &why);
                        if (fs != RAD_OK) {
                            RAD_ERR("--ngram-placement disk=%s: '%s': %s",
                                    cfg_.ngram_disk_dir.c_str(), w.name.c_str(), why.c_str());
                            return fs;
                        }
                        table_file_src_.push_back(w.host_ptr);
                    }
                    w.ptr = m;
                    w.host_ptr = m;
                }
                /* No readahead on a mapped weight: a host kernel gathers a few rows from a table
                 * too large to be resident, so the default 128 KiB readahead would read 32 pages
                 * for a row of a few hundred bytes. MADV_RANDOM is per range, so the rest of the
                 * container keeps sequential readahead. The effect shows only with a cold cache. */
                posix_madvise(w.ptr, (size_t)n, POSIX_MADV_RANDOM);
                r->mover.publish_mapped((rad_weight)i, w.ptr);
                ++n_mapped;
                mapped_bytes += n;
                continue;
            }

            const WeightSlot* slot = r->mover.residency()->lookup((rad_weight)i);
            if (!slot || !slot->ptr) {
                /* A file-tier unit has no address until the mover stages it (spec §5.4). */
                if (w.tier == Tier::SSD) continue;
                RAD_ERR("rank %d: '%s' has no address after mover init", r->index, w.name.c_str());
                return RAD_E_STATE;
            }

            /* The address must also land on WeightInfo: with everything in VRAM, Ctx has no
             * residency table and Ctx::resolve_weight reads WeightInfo::ptr
             * (core/runtime/issue.cpp). `generation` is not bumped, since bind_weights first runs
             * after this, in Ctx::init. */
            w.ptr = slot->ptr;

            /* Host-pool destinations stay a memcpy. The pool is pinned and device-mapped
             * (core/mem/pools.cpp), but an async host-to-host copy on this stack is the same memcpy
             * behind a stream, not a DMA, so streaming it would not overlap it with reads. */
            const bool dev = w.tier == Tier::VRAM;
            if (dev && !dst_fits(slot->ptr, w.stored_bytes, w.name.c_str())) return RAD_E_STATE;

            /* This rank's share of the selected planes (format/share.h). */
            PlaneShare sh[RAD_ENC_MAX_PLANES];
            std::string why;
            if (weight_share(w, src_enc, src_rank, src_shape, cfg_.tp, r->index, sh, &why) !=
                RAD_OK) {
                RAD_ERR("rank %d: '%s' at --tp %d: %s", r->index, w.name.c_str(), cfg_.tp,
                        why.c_str());
                return RAD_E_SHAPE;
            }

            /* From a checkpoint every weight is staged and read by its worker (no sweep); the pool
             * stores it as is, widened, or relaid. So is a weight a sidecar's entry stands in for
             * (lever DLW): its worker copies this rank's share out of the sidecar's mapping, and
             * the sweep, which reads only the container, delivers it afterwards. */
            if (!e) {
                StagedWeight sw;
                sw.prog = &r->program;
                sw.wi = i;
                sw.device = r->device;
                sw.dst = (uint8_t*)slot->ptr;
                sw.dev = dev;
                int64_t in_bytes = 0;
                for (int k = 0; k < w.n_sel; ++k) {
                    sw.plane_off[k] = in_bytes;
                    in_bytes += align_up(sh[k].dense_bytes(), 64);
                    sw.remaining += sh[k].dense_bytes();
                    total += sh[k].dense_bytes();
                }
                sw.in_bytes = in_bytes;
                if (w.identity && !w.widen && !w.narrow &&
                    sh[0].dense_bytes() != w.stored_bytes) {
                    RAD_ERR("rank %d: '%s': this rank's share is %lld bytes and the slot %lld",
                            r->index, w.name.c_str(), (long long)sh[0].dense_bytes(),
                            (long long)w.stored_bytes);
                    return RAD_E_FORMAT;
                }
                std::vector<PlaneShare> shares(sh, sh + w.n_sel);
                std::vector<int> sel(w.sel, w.sel + w.n_sel);
                std::vector<int64_t> offs(sw.plane_off, sw.plane_off + w.n_sel);
                const std::string name = w.name;
                if (se) {
                    const RadFile* sf = side_.get();
                    sw.fill = [sf, se, shares, sel, offs, name](uint8_t* in) -> int {
                        return fill_from_sidecar(*sf, *se, shares, sel, offs, name, in);
                    };
                    ++n_side;
                    for (int k = 0; k < w.n_sel; ++k) side_bytes += sh[k].dense_bytes();
                } else {
                    sw.fill = [cw, shares, sel, offs, name](uint8_t* in) -> int {
                        return fill_from_checkpoint(*cw, shares, sel, offs, name, in);
                    };
                }
                staged.push_back(std::move(sw));
                ++n_loaded;
                continue;
            }

            /* Stored as is: the share goes from the file to the slot. Otherwise it is staged plane
             * by plane for the relayout pool, which writes the slot. */
            int32_t stage = -1;
            int64_t in_bytes = 0;
            if (!w.identity || w.widen || w.narrow) {
                stage = (int32_t)staged.size();
                staged.emplace_back();
                StagedWeight& sw = staged.back();
                sw.prog = &r->program;
                sw.wi = i;
                sw.device = r->device;
                sw.dst = (uint8_t*)slot->ptr;
                sw.dev = dev;
                for (int k = 0; k < w.n_sel; ++k) {
                    sw.plane_off[k] = in_bytes;
                    in_bytes += align_up(sh[k].dense_bytes(), 64);
                }
                sw.in_bytes = in_bytes;
                sw.remaining = 0;
                for (int k = 0; k < w.n_sel; ++k) sw.remaining += sh[k].dense_bytes();
            } else if (sh[0].dense_bytes() != w.stored_bytes) {
                RAD_ERR("rank %d: '%s': this rank's share is %lld bytes and the slot %lld",
                        r->index, w.name.c_str(), (long long)sh[0].dense_bytes(),
                        (long long)w.stored_bytes);
                return RAD_E_FORMAT;
            }
            for (int k = 0; k < w.n_sel; ++k) {
                const RadFilePlane& pk = file_->plane(*e, w.sel[k]);
                int64_t doff = stage >= 0 ? staged[(size_t)stage].plane_off[k] : 0;
                for (const PlaneShare::Rect& q : sh[k].rects) {
                    const int64_t foff = (int64_t)pk.offset + q.row0 * sh[k].row_bytes + q.byte0;
                    const int64_t len = (q.rows - 1) * sh[k].row_bytes + q.bytes;
                    if (q.rows <= 0) continue;
                    if (foff < 0 || foff + len > file_bytes ||
                        foff + len > (int64_t)(pk.offset + pk.bytes)) {
                        RAD_ERR("rank %d: '%s' would read [%lld, %lld), outside its '%s' plane "
                                "[%llu, %llu)", r->index, w.name.c_str(), (long long)foff,
                                (long long)(foff + len), file_->encoding(*e).plane[w.sel[k]].role,
                                (unsigned long long)pk.offset,
                                (unsigned long long)(pk.offset + pk.bytes));
                        return RAD_E_FORMAT;
                    }
                    uint8_t* dst = stage >= 0 ? (uint8_t*)(intptr_t)doff : (uint8_t*)slot->ptr + doff;
                    const bool dense = q.byte0 == 0 && q.bytes == sh[k].row_bytes;
                    if (dense)
                        runs.push_back(LoadRun{ foff, q.rows * q.bytes, dst, q.rows * q.bytes,
                                                q.rows * q.bytes, 1, r->index,
                                                stage >= 0 ? 0 : (dev ? 1 : 0), stage });
                    else
                        runs.push_back(LoadRun{ foff, len, dst, q.bytes, sh[k].row_bytes, q.rows,
                                                r->index, stage >= 0 ? 0 : (dev ? 1 : 0), stage });
                    total += q.rows * q.bytes;
                    doff += q.rows * q.bytes;
                }
            }
            ++n_loaded;
        }
    }

    if (n_missing) {
        RAD_ERR("%lld declared weights are absent from the container; the model cannot run",
                (long long)n_missing);
        return RAD_E_NOTFOUND;
    }

    /* ============================================================== the sweep */
    std::vector<int> devices;
    devices.reserve(ranks_.size());
    for (auto& r : ranks_) devices.push_back(r->device);
    int64_t read_bytes = 0;
    int64_t staged_bytes = 0;
    for (const StagedWeight& sw : staged) staged_bytes += sw.in_bytes;
    RelayoutPool pool(staged);
    const unsigned hw = std::thread::hardware_concurrency();
    /* Started even with nothing staged: the same workers fill host pool slots. */
    const int workers = (int)std::max(2u, std::min(16u, hw > 2 ? hw - 2 : 2u));
    pool.start(workers, 4ll << 30);
    const auto rt0 = std::chrono::steady_clock::now();
    int sw_st = RAD_OK;
    if (file_) {
        sw_st = sweep_container(file_.get(), runs, devices, &pool, &read_bytes);
        /* Lever DLW: the sidecar's weights, which no sweep run delivers (they alone carry a fill
         * in a container's load), to the workers once the container is read. */
        for (size_t k = 0; k < staged.size() && sw_st == RAD_OK && !pool.failed(); ++k) {
            if (!staged[k].fill) continue;
            const int64_t n = staged[k].remaining;
            pool.reserve((int)k);
            pool.arrived((int)k, n);
        }
    } else {
        /* Every weight to the workers in declaration order, as the budget allows. */
        for (size_t k = 0; k < staged.size() && !pool.failed(); ++k) {
            const int64_t n = staged[k].remaining;
            pool.reserve((int)k);
            pool.arrived((int)k, n);
            read_bytes += n;
        }
    }
    const int pool_st = pool.finish();
    RAD_TRY(sw_st);
    RAD_TRY(pool_st);
    if (!staged.empty() && file_)
        RAD_INFO("load: %zu weight(s), %s of planes, rearranged for their kernels by %d worker(s) "
                 "behind the read, %s held at most; done %.1f s after the read began",
                 staged.size(), humanb(staged_bytes).c_str(), workers, humanb(pool.peak()).c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count());
    else if (!staged.empty())
        RAD_INFO("load: %zu weight(s), %s, read out of the checkpoint and laid out for their "
                 "kernels by %d worker(s), %s held at most, in %.1f s", staged.size(),
                 humanb(staged_bytes).c_str(), workers, humanb(pool.peak()).c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count());

    RAD_INFO("load: %lld weights, %s placed from %s of %s read", (long long)n_loaded,
             humanb(total).c_str(), humanb(read_bytes).c_str(),
             file_ ? "container" : "checkpoint");
    if (side_)
        RAD_INFO("load: %lld weight share(s), %s, read from the weight sidecar %s instead of the container "
                 "(RADIANCE_WEIGHT_SIDECAR; summed over ranks)", (long long)n_side, humanb(side_bytes).c_str(),
                 side_->path());
    if (n_mapped)
        /* Summed over ranks, which map the same file, so under TP the resident bytes are this
         * divided by --tp; the message says so. */
        RAD_INFO("load: %lld weight(s), %s, read in place from the container's mapping -- not "
                 "copied and charged to no pool%s", (long long)n_mapped,
                 humanb(mapped_bytes).c_str(),
                 cfg_.tp > 1 ? " (summed over ranks, which map the same file: the resident bytes "
                               "are that divided by --tp)" : "");
    return RAD_OK;
}

/* ================================================================== 6b. KV pools */
/* The block manager owns all KV group memory (paged attention caches, GDN recurrent states, conv
 * windows), so one owner decides what a sequence holds and a freed state slot is never handed out
 * while still in use (spec §7.2).
 *
 * Runs after load, since it takes what the weight pool left, and before Ctx::init, which would
 * otherwise resolve every RAD_OPK_KV operand to null. */
/* --checkpoint-slots auto, resolved into cfg_.checkpoint_slots once a slot's size is known
 * (checkpoint_slots_auto in core/mem/prefix.h). The store is pinned for the life of the process,
 * so it takes at most an eighth of host memory, leaving the rest to the page cache a model's
 * mapped tables read through and to the host's other work. It is pinned before the host
 * activation arenas and the prefix cache's host tier, so their bytes count as still to come;
 * on a card the amdgpu pin cap bounds it too. */
int Engine::size_checkpoint_store(int64_t slot, const char* what) {
    if (slot <= 0 || !cfg_.prefix_cache) {
        cfg_.checkpoint_slots = 0;
        decide("--checkpoint-slots", "0",
               slot <= 0 ? "the model keeps no linear or sliding-window state to snapshot"
                         : "prefix caching is off (--no-prefix-cache)");
        return RAD_OK;
    }
    const int64_t ctx = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
    const int64_t interval = geo_.checkpoint_interval;
    const std::unique_ptr<CheckpointPolicy> pol =
        make_checkpoint_policy(cfg_.checkpoint_policy, interval);

    int64_t still = cfg_.prefix_cache_mib * ((int64_t)1 << 20);
    for (const auto& r : ranks_) still += arena_host_bytes(r->program);
    /* The fewest snapshots the store means to hold, in bytes: the count below which prefix reuse
     * is not worth the pinning. It is what the reserve below must not decide away, and it scales
     * with the model's own state -- any hybrid's linear layers, any KV encoding's mirror -- since
     * it is measured from this rank's slot and the host's own spare memory. */
    const int64_t floor_slots =
        std::min<int64_t>(checkpoint_slots_want(*pol, cfg_.max_seqs, ctx, interval),
                          kCheckpointSlotsFloor);
    const int64_t floor_bytes =
        slot > INT64_MAX / std::max<int64_t>(floor_slots, 1) ? INT64_MAX : floor_slots * slot;
    const int64_t asked = host_headroom_bytes();
    int64_t margin = asked;
    std::string limit, gave_way;
    /* What the host can pin with `marg` held free: spare memory (MemAvailable and every memory
     * cgroup), then the driver's own pin cap. Both are the host's own measurement, so a wider
     * mirror, a bigger pool or a larger slot never needs a second rule here. */
    auto room_with = [&](int64_t marg, std::string* why) {
        int64_t r = lockable_bytes(still, marg, why);
        if (!device_is_host()) {
            bool lifted = false;
            if (const int64_t cap = amdgpu_pin_cap(&lifted); cap > 0) {
                int64_t pinned = 0, mapped = 0;
                rad_dev_alloc_totals(RAD_MEM_HOST_PINNED, &pinned, nullptr);
                rad_dev_alloc_totals(RAD_MEM_HOST_MAPPED, &mapped, nullptr);
                const int64_t left = std::max<int64_t>(cap - pinned - mapped - still, 0);
                if (left < r) {
                    r = left;
                    *why = fmt("the amdgpu driver's pin cap of %s, of which this process holds %s "
                               "and still pins %s", humanb(cap).c_str(),
                               humanb(pinned + mapped).c_str(), humanb(still).c_str());
                }
            }
        }
        return r;
    };
    int64_t room = room_with(margin, &limit);
    if (const int64_t keep = host_reserve_for_floor(floor_bytes, room, margin); keep < margin) {
        /* The host has the bytes, but the reserve stood between them and a store that works.
         * Take back exactly the shortfall and say so; a host that cannot pin the floor even
         * then still gets the honest warning below. */
        const int64_t wider = room_with(keep, &limit);
        gave_way = fmt("; the host reserve gave back %s of its %s for the floor of %lld "
                       "snapshot(s), holding %s", humanb(margin - keep).c_str(),
                       humanb(asked).c_str(), (long long)floor_slots, humanb(keep).c_str());
        room = wider;
    }
    const int64_t total = meminfo_bytes("MemTotal");
    const int64_t share = total > 0 ? total / 8 : room;
    const CheckpointSlots c = checkpoint_slots_auto(*pol, cfg_.max_seqs, ctx, interval, slot,
                                                    share, room);
    cfg_.checkpoint_slots = c.slots;

    const std::string need =
        fmt("%lld a sequence for --max-num-seqs %lld: %s keeps %lld for a %lld-token session at "
            "a %lld-token interval, and one more for a running turn", (long long)c.per_seq,
            (long long)cfg_.max_seqs, pol->name(), (long long)(c.per_seq - 1), (long long)ctx,
            (long long)interval);
    std::string bound;
    if (c.bound == CheckpointSlots::Bound::Share)
        bound = fmt("; %lld wanted, held to an eighth of host memory (%s); --checkpoint-slots N "
                    "sets more", (long long)c.want, humanb(share).c_str());
    else if (c.bound == CheckpointSlots::Bound::Room)
        bound = fmt("; %lld wanted, held to what the host can pin: %s", (long long)c.want,
                    limit.c_str());
    decide("--checkpoint-slots", std::to_string(c.slots), need + bound + gave_way);
    if (c.slots == 0) {
        RAD_WARN("checkpoint slots: the host cannot pin one %s snapshot of %s: %s%s. Every prefix "
                 "hit on this model prefills from the start. Free host memory, or lower "
                 "--host-pool-mib, --prefix-cache-mib or --host-headroom-mib", what,
                 humanb(slot).c_str(), limit.c_str(), gave_way.c_str());
        return RAD_OK;
    }
    const std::string line =
        fmt("checkpoint slots: auto: %lld %s snapshot(s) of %s in pinned host memory (%s), none of "
            "it on the card; %s%s%s", (long long)c.slots, what, humanb(slot).c_str(),
            humanb(slot * c.slots).c_str(), need.c_str(), bound.c_str(), gave_way.c_str());
    if (c.slots < floor_slots || c.bound == CheckpointSlots::Bound::Room) RAD_WARN("%s", line.c_str());
    else RAD_INFO("%s", line.c_str());
    return RAD_OK;
}

/* tp8 loop F66 (lever KVP): RADIANCE_KV_PLACED=1 sizes the KV pool after what the budget does not see is
 * placed. Unset (or 0): today's pools; a pipeline node still prints the measurement. */
static bool kv_placed_on() {
    const char* e = std::getenv("RADIANCE_KV_PLACED");
    return e && !std::strcmp(e, "1");
}

/* tp8 loop F73 (lq189: the follower's rank 0 could not back 5.86 GiB right after freeing its 6.06 GiB pool -- 'out of memory', the
 * reason consumed by the pool's shortfall): a KV pool made again at `bytes` is tried for up to ~2 s (a freed backing the driver
 * releases late), then at the size it had (`was`, the same tries): 0 = made at `bytes`, 1 = kept at `was` (nothing given back), < 0 =
 * neither (the pool is empty; the caller stops, as at the carve). `why` gets the allocator's last reason. Test hook
 * RADIANCE_KV_PLACED_TEST_FAIL=N fails the first N tries at `bytes` (the host suites). */
static int kv_pool_remake(Pool& kp, int64_t bytes, int64_t was, std::string* why) {
    static int test_fail = -1;
    if (test_fail < 0) {
        const char* t = std::getenv("RADIANCE_KV_PLACED_TEST_FAIL");
        test_fail = t && *t ? std::max(0, std::atoi(t)) : 0;
    }
    auto reason = [&]() {
        const std::vector<Shortfall>& sf = kp.shortfalls();
        return sf.empty() ? std::string("the allocator gave no reason") : sf.back().str();
    };
    for (int t = 0; t < 40; ++t) {
        if (test_fail > 0) {
            --test_fail;
            if (why) *why = "a refusal of the test hook RADIANCE_KV_PLACED_TEST_FAIL";
        } else if (kp.resize(bytes) >= 0) {
            return 0;
        } else if (why) {
            *why = reason();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (int t = 0; t < 40; ++t) {
        if (kp.resize(was) >= 0) return 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (why) *why += "; at its old size too: " + reason();
    return RAD_E_NOMEM;
}

/* The budget (plan) read every card before the pools, the weights, the embedding and the n-gram table
 * were placed; it counts what the engine allocates, not what the driver backs beside it -- GPU page
 * tables for the host memory the cards map (about 4 KiB a 2 MiB of it: ~206 MiB a card for a 103 GiB
 * n-gram table), a plugin's own hipMalloc. Those came out of --gpu-headroom-mib (lq177: 196-208 MiB a
 * card, 52-60 MiB left of 256 at settle; F64 / F66: a card thrashing or out of memory under load).
 * Here, before the carve, each card's free-memory drop since the reading, less what the engine placed
 * there (rad_dev_ledger_of: device bytes, streams x one queue), is that unseen part; under the switch
 * a KV pool nothing was carved from gives it back (Pool::resize), so the agreed token count and the
 * card's headroom are both what the budget meant. RADIANCE_KV_PLACED_TEST_MIB=N adds N MiB to every
 * card's unseen part (the host suites). */
int Engine::kv_placed_measure() {
    kvp_unseen_.assign(ranks_.size(), 0);
    kvp_trim_.assign(ranks_.size(), 0);
    kvp_back_.assign(ranks_.size(), 0);
    const bool on = kv_placed_on();
    if (!on && !pp_on()) return RAD_OK;
    if (kvp_read_.size() < ranks_.size() || kvp_least_free_ < 0) return RAD_OK;
    const int64_t MiB = (int64_t)1 << 20;
    int64_t test = 0;
    if (const char* t = std::getenv("RADIANCE_KV_PLACED_TEST_MIB"); t && *t) test = std::max<int64_t>(std::atoll(t), 0) * MiB;
    std::string line;
    int64_t gave = 0;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        Rank& r = *ranks_[i];
        const KvpRead& a = kvp_read_[i];
        RadDeviceProps p{};
        if (a.free < 0 || rad_dev_props(r.device, &p) < 0) continue;
        int64_t db = 0, ns = 0;
        rad_dev_ledger_of(r.device, &db, &ns);
        /* Spare before the headroom: what this card had free above the least the split was sized on, and
         * what the split left beside its two pools (the budget's `unusable`, MiB rounding). */
        const int64_t pools = (rank_cfg_.size() > i ? rank_cfg_[i].vram_weights_mib + rank_cfg_[i].vram_kv_mib
                                                    : cfg_.vram_weights_mib + cfg_.vram_kv_mib) * MiB;
        const int64_t spare = (a.free - kvp_least_free_) + (kvp_claimable_ > pools ? kvp_claimable_ - pools : 0);
        const KvPlaced k = kv_placed(a.free, p.vram_free, db - a.dev_bytes, ns - a.streams, a.queue_bytes, spare, test);
        kvp_unseen_[i] = k.unseen;
        Pool& kp = r.pools.kv();
        const bool movable = on && k.trim > 0 && kp.used() == 0 && kp.bytes() > k.trim;
        line += fmt("%scard %d %s (free %s at the read, %s now; the engine placed %s and %+lld stream(s); spare %s)",
                    line.empty() ? "" : ", ", r.device, humanb(k.unseen).c_str(), humanb(a.free).c_str(),
                    humanb(p.vram_free).c_str(), humanb(db - a.dev_bytes).c_str(), (long long)(ns - a.streams),
                    humanb(spare).c_str());
        if (!movable) continue;
        RAD_TRY(rad_dev_set(r.device));
        const int64_t was = kp.bytes();
        std::string why;
        const int st = kv_pool_remake(kp, (was - k.trim) / MiB * MiB, was, &why);
        if (st < 0) {
            RAD_ERR("kv: rank %d's KV pool could not be made again at %s to give back the %s its card lost "
                    "beside the budget (RADIANCE_KV_PLACED=1), nor at its old %s: %s", r.index, humanb(was - k.trim).c_str(),
                    humanb(k.trim).c_str(), humanb(was).c_str(), why.c_str());
            return st;
        }
        if (st == 1) {   /* tp8 loop F73: kept as it was -- this card's headroom stays short by the unseen part */
            RAD_WARN("kv: rank %d's KV pool could not be made again at %s to give back the %s its card lost beside the "
                     "budget (RADIANCE_KV_PLACED=1): %s -- kept at %s; this card's --gpu-headroom-mib stays short by that "
                     "much (tp8 loop F73)", r.index, humanb(was - k.trim).c_str(), humanb(k.trim).c_str(), why.c_str(),
                     humanb(was).c_str());
            line += fmt("%scard %d: the pool kept at %s (F73)", line.empty() ? "" : ", ", r.device, humanb(was).c_str());
            continue;
        }
        kvp_trim_[i] = was - kp.bytes();
        gave += kvp_trim_[i];
        /* The card should show the difference at once (the old backing freed before the new one): say if it
         * did not, so a driver that keeps freed memory is named, not mistaken for a fix. */
        RadDeviceProps q{};
        if (rad_dev_props(r.device, &q) >= 0) {
            line += fmt(" -> pool %s, card free %s", humanb(kp.bytes()).c_str(), humanb(q.vram_free).c_str());
            if (q.vram_free < p.vram_free + kvp_trim_[i] / 2)
                RAD_WARN("kv: card %d's free memory rose by %s when its KV pool gave back %s (RADIANCE_KV_PLACED=1): the "
                         "driver kept the freed backing, so the headroom is not restored", r.device,
                         humanb(q.vram_free - p.vram_free).c_str(), humanb(kvp_trim_[i]).c_str());
        }
    }
    if (line.empty()) return RAD_OK;
    RAD_INFO("VRAM placed since the budget read the cards that the budget did not count (tp8 loop F66: page tables "
             "of mapped host memory, plugins' own allocations): %s%s", line.c_str(),
             !on ? "; RADIANCE_KV_PLACED=1 would give it back from the KV pool before the carve"
                 : gave > 0 ? fmt("; RADIANCE_KV_PLACED=1: the KV pool gave back %s over %zu card(s) before the carve, so "
                                  "--gpu-headroom-mib stays whole", humanb(gave).c_str(), ranks_.size()).c_str()
                            : "; RADIANCE_KV_PLACED=1: nothing to give back");
    return RAD_OK;
}

/* Under RADIANCE_KV_PLACED=1, after the agreement: a rank whose fixed KV pool pages more than the
 * agreed `least` tokens (a pipeline node capped by the other's count; a cheaper rank) is made again at
 * the pool that pages exactly `least` (KVManager::pool_mib_for_tokens + 1 MiB), so the pages it could
 * never hand out go back to the card. The carve's block counts are the cap's either way. */
int Engine::kv_placed_return(size_t ri, int64_t least) {
    if (!kv_placed_on() || least <= 0 || least == KVManager::kUnboundedTokens || ri >= ranks_.size()) return RAD_OK;
    Rank& r = *ranks_[ri];
    Pool& kp = r.pools.kv();
    if (kp.used() != 0 || kp.elastic() || r.kv.stream_cost().groups > 0) return RAD_OK;
    const int64_t MiB = (int64_t)1 << 20;
    const int64_t have = kp.bytes() / MiB;
    if (r.kv.paged_tokens(kp.avail()) <= least) return RAD_OK;
    const int64_t need = r.kv.pool_mib_for_tokens(least, have);
    if (need < 0 || need + 2 > have) return RAD_OK;
    const int64_t was = kp.bytes();
    RAD_TRY(rad_dev_set(r.device));
    std::string why;
    const int rs = kv_pool_remake(kp, (need + 1) * MiB, was, &why);   /* tp8 loop F73: retried, else back to `was` */
    if (rs < 0) {
        RAD_ERR("kv: rank %d's KV pool could not be made again at %s nor at its old %s: %s", r.index,
                humanb((need + 1) * MiB).c_str(), humanb(was).c_str(), why.c_str());
        return rs;
    }
    if (rs == 1) {
        RAD_WARN("kv: rank %d's KV pool could not be made again at %s for the agreed %lld tokens (RADIANCE_KV_PLACED=1): %s -- "
                 "kept at %s (tp8 loop F73)", r.index, humanb((need + 1) * MiB).c_str(), (long long)least, why.c_str(),
                 humanb(was).c_str());
        return RAD_OK;
    }
    if (r.kv.paged_tokens(kp.avail()) < least) {
        /* Not expected (pool_mib_for_tokens is exact): back to the pool it had. */
        if (kv_pool_remake(kp, was, was, &why) < 0) {
            RAD_ERR("kv: rank %d's KV pool could not be made again at %s: %s", r.index, humanb(was).c_str(), why.c_str());
            return RAD_E_NOMEM;
        }
        return RAD_OK;
    }
    kvp_back_[ri] = was - kp.bytes();
    RAD_INFO("kv: rank %d's KV pool paged more than the agreed %lld tokens: made again at %s, %s back to card %d "
             "(RADIANCE_KV_PLACED=1)", r.index, (long long)least, humanb(kp.bytes()).c_str(),
             humanb(kvp_back_[ri]).c_str(), r.device);
    return RAD_OK;
}

int Engine::configure_kv() {
    /* Resolved once, for the cache below and Scheduler::init later (see Engine::geo_). */
    RAD_TRY(chunk_geometry_resolve(ranks_[0]->program, cfg_, &geo_));
    if (geo_.checkpoint_interval != cfg_.checkpoint_interval)
        decide("--checkpoint-interval",
               geo_.checkpoint_interval ? std::to_string(geo_.checkpoint_interval) : "0 (none)",
               geo_.checkpoint_interval
                   ? fmt("rounded up to a multiple of %lld tokens, the step quantum (the attention "
                         "block and the linear-state chunk), so a checkpoint is a legal chunk split",
                         (long long)geo_.quantum)
                   : std::string("the model keeps no linear state to checkpoint"));
    /* KV streaming's policy, refusals and ring (kvstream/bringup.h), decided once from rank 0's
     * declarations: a streamed group must be the same group on every rank. */
    KVStreamSetup stream;
    if (!ranks_.empty())
        RAD_TRY(kvstream_configure(cfg_, cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train,
                                   ranks_[0]->program.kv_groups, ranks_[0]->program, &stream));
    if (stream.group >= 0)
        for (auto& r : ranks_) r->kv.cap_resident_tokens(stream.group, stream.ring_tokens);
    /* One block table serves every rank (serve() checks it), so every rank carves the same number
     * of paged blocks. Under an uneven split the pools differ (more delta-net heads, or zero
     * attention weights), so each rank is planned first and all are capped at the least before
     * any carves. */
    /* tp8 loop F66 (lever KVP): what the cards lost beside the budget, given back before the count */
    RAD_TRY(kv_placed_measure());
    int64_t least = -1;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = ranks_[i];
        LogRank lr(r->index);
        RAD_TRY(declare_ring_windows(r->kv, r->program));
        r->kv.set_drafter_window_snapshot(drafter_window_snap(r->program));
        RAD_TRY(r->kv.plan_groups(r->program.kv_groups, cfg_));
        if (i == 0) drafter_snap_ = r->kv.drafter_window_snapshot();
    }
    /* KVRAM (core/kvram): every rank (and both nodes of a pipeline) gives its host-backed groups the same slot
     * cache, the least any can carve at the switch's share, before the paged split that spends the rest */
    const bool kvram = !ranks_.empty() && ranks_[0]->kv.kvram_on();
    if (kvram) {
        if (stream.group >= 0) {
            RAD_ERR("kvram: RADIANCE_KVRAM=1 and --kv-resident are two answers to one question; give one");
            return RAD_E_INVAL;
        }
        int64_t slots = -1;
        for (auto& r : ranks_) {
            const int64_t w = r->kv.kvram_slot_want(r->pools.kv().avail());
            if (w == KVManager::kUnboundedTokens) continue;
            if (slots < 0 || w < slots) slots = w;
        }
        /* KVIX: the strict class's slot cache (RADIANCE_KVIX_SLOT_TOKENS, else the latent's), agreed beside it */
        const bool kvix = ranks_[0]->kv.kvram_ix_on();
        if (kvix && kvram_knobs().lend) {
            RAD_ERR("kvram: RADIANCE_KVRAM_LEND=1 (lever KSL) and KVIX's strict class (RADIANCE_KVIX=1) are not built together: "
                    "the slot cache's loan counts one slot depth in every group; leave one out");
            return RAD_E_UNSUPPORTED;
        }
        int64_t ix = kvix ? kvram_knobs().ix_slot_tokens : -1;
        if (kvix && slots < 0 && ix > 0) slots = ix;   /* every latent-class group zero here: the strict class's count stands for it */
        if (pp_link_) RAD_TRY(kvram_slot_agree(&slots, &ix));
        if (slots <= 0) {
            RAD_ERR("kvram: the slot cache comes out at %lld tokens; raise RADIANCE_KVRAM_SLOTS (or give "
                    "RADIANCE_KVRAM_SLOT_TOKENS)", (long long)slots);
            return RAD_E_NOMEM;
        }
        if (kvix && ix <= 0) ix = slots;
        for (auto& r : ranks_) {
            r->kv.cap_kvram_slots(slots);
            if (kvix) r->kv.cap_kvram_ix_slots(ix);
        }
        RAD_INFO("kvram: host-backed KV groups on (RADIANCE_KVRAM=1): a slot cache of %lld tokens on the card a group, "
                 "every block in a pinned host mirror a rank%s", (long long)slots,
                 kvix ? fmt("; KVIX: the strict class (rad_kv_group_host_backed_all: read over the whole history every step) "
                            "a slot cache of %lld tokens a group%s, every sequence of a step wholly resident before the pass",
                            (long long)ix, kvram_knobs().ix_slot_tokens > 0 ? " (RADIANCE_KVIX_SLOT_TOKENS)" : " (= the latent's)").c_str()
                      : "");
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = ranks_[i];
        LogRank lr(r->index);
        const int64_t t = r->kv.paged_tokens(r->pools.kv().avail());
        /* A rank plan() re-sized for the common token count must page at least that count (same
         * plan, same bytes); anything less is a broken invariant. KVRAM: plan() sized the pool before the slot
         * cache was agreed, so its count is not this one's. */
        if (!kvram && rank_cfg_[i].vram_kv_mib < cfg_.vram_kv_mib && t < kv_planned_tokens_ &&
            !(i < kvp_trim_.size() && kvp_trim_[i] > 0)) {   /* lever KVP gave some back on purpose */
            RAD_ERR("kv: rank %d's KV pool was sized at %lld MiB to page the common %lld tokens "
                    "and pages %lld: the pool and the plan that sized it disagree", r->index,
                    (long long)rank_cfg_[i].vram_kv_mib, (long long)kv_planned_tokens_,
                    (long long)t);
            return RAD_E_STATE;
        }
        if (t == KVManager::kUnboundedTokens) continue;   /* holds no cache; limits nobody */
        if (least < 0 || t < least) least = t;
    }
    /* tp8 S4 (review F1): one block table serves both nodes of a two-node pipeline, so both cap
     * at the smaller node's tokens before either carves -- every group, a zeroed one included,
     * then holds the same block count on both (rendezvous 2 compares them). Nothing on one
     * machine (no link). */
    if (pp_link_) RAD_TRY(pp_kv_agree(&least));
    /* The mirrors are checked once, before any rank pins one, against the host tiers still to be
     * pinned after them: the prefix cache's, the activation arenas and, when sized already, the
     * checkpoint store. */
    /* KVRAM: the host mirrors (every rank's, the whole id space) checked before any is pinned, against the same host tiers still to
     * come as the streamed mirrors' gate below */
    if (kvram && least > 0) {
        const int64_t tok = kvram_knobs().tokens_cap > 0 ? std::min<int64_t>(least, kvram_knobs().tokens_cap) : least;
        int64_t need = 0;
        for (auto& r : ranks_)
            for (const KVGroupPlan& p : r->kv.plans())
                if (p.paged() && p.host_backed && !p.zero && p.block_size > 0) need += (tok / p.block_size) * p.bytes_per_block;
        const int64_t MiB = (int64_t)1 << 20;
        int64_t still = cfg_.prefix_cache_mib * MiB;
        for (auto& r : ranks_) still += arena_host_bytes(r->program);
        std::string why;
        if (!lockable_room(need, still, host_headroom_bytes(), false, &why)) {
            RAD_ERR("kvram: the host mirrors of %lld tokens need %s of pinned host memory over %zu rank(s), and %s. Cap them with "
                    "RADIANCE_KVRAM_TOKENS=N, or raise RADIANCE_KVRAM_SLOTS (more of the card for the latent, fewer tokens)",
                    (long long)tok, humanb(need).c_str(), ranks_.size(), why.c_str());
            return RAD_E_NOMEM;
        }
        RAD_INFO("kvram: %lld tokens a rank's id space; the host mirrors take %s pinned over %zu rank(s)", (long long)tok,
                 humanb(need).c_str(), ranks_.size());
    }
    KVStreamHostUse stream_host;
    for (auto& r : ranks_) kvstream_host_add(&stream_host, r->kv);
    if (stream_host.sum.host_bytes > 0) {
        const int64_t MiB = (int64_t)1 << 20;
        int64_t still = cfg_.prefix_cache_mib * MiB;
        for (auto& r : ranks_) still += arena_host_bytes(r->program);
        if (cfg_.checkpoint_slots > 0) {
            int64_t slot = 0;
            for (auto& r : ranks_) slot += r->kv.checkpoint_bytes();
            still += slot * cfg_.checkpoint_slots;
        }
        RAD_TRY(kvstream_host_gate(stream_host, (int)ranks_.size(), still, host_headroom_bytes()));
    }
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));   /* allocates on the current device; see plan() */
        if (ranks_.size() > 1 || pp_link_) {
            const int64_t own = r->kv.paged_tokens(r->pools.kv().avail());
            if (own > least && own != KVManager::kUnboundedTokens)
                RAD_INFO("kv: rank %d could page %lld tokens and carves %lld, the least rank's, so "
                         "that one block table serves every rank", r->index, (long long)own,
                         (long long)least);
            /* tp8 loop F66 (lever KVP): the pages past the agreed count go back to the card */
            RAD_TRY(kv_placed_return((size_t)r->index, least));
            r->kv.cap_paged_tokens(least);
        }
        /* Before the carve, which refuses a streamed plan with no mirror and maps. The maps come out
         * of this rank's KV pool, so the paged split sees them taken. */
        const KVManager::StreamCost sc = r->kv.stream_cost();
        if (sc.groups > 0)
            RAD_TRY(r->kv.alloc_stream(rad_device_allocator(), r->pools.kv()));
        RAD_TRY(r->kv.carve(r->pools.kv()));
        if (sc.groups > 0) RAD_TRY(kvstream_fill(r->kv));   /* the maps, after the elastic pool */
        if (kvram) {   /* KVRAM: the host mirrors, this rank's records executor, its maps all -1 */
            RAD_TRY(r->kv.alloc_kvram(rad_device_allocator()));
            RAD_TRY(r->kvx.configure(r->kv, r->device));
            RadStream st = nullptr;
            int rc = rad_stream_create(&st, 0);
            if (rc == RAD_OK) rc = r->kvx.init_maps(st);
            if (rc == RAD_OK) rc = rad_stream_sync(st);
            if (st) rad_stream_destroy(st);
            RAD_TRY(rc);
        }
        /* Without virtual memory management the cache cannot lend: everything still works, but
         * the expert slab never grows, which no counter shows, so log it once. */
        /* VRAM audit 26.11.: the KV pool is a whole allocation on every device (Pools::configure), so this names which split
         * the budget took: lever VEF's (experts first) or the lender's (the cache = elastic minus the expert floor). */
        if (r->index == 0 && !r->pools.kv().elastic())
            RAD_WARN("the KV cache is one whole allocation (Pools::configure), so it holds its whole carve and lends nothing "
                     "to the expert slab. %s", vef_env()
                         ? "RADIANCE_VRAM_EXPERTS_FIRST=1: the experts were given the card first and the cache one "
                           "--max-model-len sequence (or RADIANCE_KV_TOKENS)."
                         : "The budget sized it as a lender (elastic minus the expert floor --host-pool-mib sets); "
                           "RADIANCE_VRAM_EXPERTS_FIRST=1 gives the experts the card first (VRAM audit 26.11.).");
        if (cfg_.debug_placement) fputs(r->kv.report().c_str(), stderr);
    }
    if (kvram) RAD_TRY(kvram_configure());

    /* ---------------- the linear-state snapshot store ---------------- */
    /* Pinned host memory, not VRAM: no kernel reads a snapshot; it is copied out after the step
     * that produced it and back before a resume, a few milliseconds over the link each. One slot
     * holds every rank's shard at its own offset; rank 0's manager hands out ids. Opened only when
     * there is state to snapshot and a prefix cache. */
    {
        /* Shards can differ in size (heads need not divide evenly), so a slot is the sum of the
         * ranks' shards, each starting where the previous ends. */
        std::vector<int64_t> shard_off(ranks_.size(), 0);
        int64_t slot = 0;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            shard_off[i] = slot;
            slot += ranks_[i]->kv.checkpoint_bytes();
        }
        /* A slot holds linear state, a trunk's window (KVGroupPlan::win_snap), or both; a block
         * drafter's window rides beside a trunk's window where the engine snapshots it. */
        bool linear = false;
        for (const KVGroupPlan& p : ranks_[0]->kv.plans()) linear = linear || p.stateful();
        const char* what = !ranks_[0]->kv.has_window_snapshot() ? "linear-state"
                           : linear ? "linear-state + sliding-window" : "sliding-window";
        const bool sized_auto = cfg_.checkpoint_slots < 0;
        if (sized_auto) RAD_TRY(size_checkpoint_store(slot, what));
        const int64_t n = cfg_.checkpoint_slots > 0 ? cfg_.checkpoint_slots : 0;
        if (slot > 0 && n > 0 && cfg_.prefix_cache) {
            /* Pinned all at once and outside every pool. A store larger than the memory left would
             * push the process into reclaim, which stalls it without a word; one that cannot be had
             * would leave every prefix hit on this model prefilling from the start, which no counter
             * makes visible. Either stops startup. */
            const bool sized = n <= INT64_MAX / slot;
            auto refuse = [&](const std::string& reason) {
                RAD_ERR("checkpoint slots: %lld %s snapshot(s)%s of %s are %s of pinned host "
                        "memory, which %s. Lower --checkpoint-slots (a larger "
                        "--checkpoint-interval needs fewer for the same context), or pass "
                        "--checkpoint-slots 0 to serve with no %s snapshot, every prefix hit on "
                        "this model then prefilling from the start", (long long)n, what,
                        sized_auto ? " (auto)" : "",
                        humanb(slot).c_str(), sized ? humanb(slot * n).c_str() : "more than 8 EiB",
                        reason.c_str(), what);
                return RAD_E_NOMEM;
            };
            if (!sized) return refuse("no host has");
            std::string why;
            /* The same reserve rule the sizing used, or a count that auto could fit by giving the
             * reserve back would be refused a few lines after it was chosen. */
            std::string guard_why;
            const int64_t want_bytes = slot * n;
            const int64_t marg = host_reserve_for_floor(
                want_bytes, lockable_bytes(0, host_headroom_bytes(), &guard_why),
                host_headroom_bytes());
            /* IDEAS track lever HSL (RADIANCE_CK_LAZY_MIB = a chunk's MiB; core/mem/hostarena.h open_lazy): the store pins
             * its first chunk now and grows a chunk at a time beside the steps while the host can pin one (the same rule as
             * here, read when the chunk is asked for), so the snapshots take what the mirror, the tier and the pools left,
             * as they fill it. Not on a pipeline node (a follower's store mirrors the leader's slot ids). Unset = today. */
            const char* lz = std::getenv("RADIANCE_CK_LAZY_MIB");
            const int64_t lazy_mib = lz && *lz ? std::max<int64_t>(0, std::atoll(lz)) : 0;
            if (lazy_mib > 0 && pp_on()) {
                RAD_WARN("checkpoint slots: RADIANCE_CK_LAZY_MIB (lever HSL) is not taken on a pipeline node: the store is "
                         "pinned whole at start, as without it");
            }
            if (lazy_mib > 0 && !pp_on()) {
                const int64_t chunk = std::max<int64_t>(slot, (lazy_mib << 20) / slot * slot);
                const int64_t first = std::min<int64_t>(chunk, want_bytes);
                if (!lockable_room(first, 0, marg, false, &why))
                    return refuse("does not fit (its first chunk under RADIANCE_CK_LAZY_MIB): " + why);
                const int64_t hr = host_headroom_bytes();
                if (ck_store_.open_lazy(slot, want_bytes, chunk, [hr](int64_t b) {
                        std::string w;
                        return lockable_room(b, 0, hr, false, &w);
                    }) != RAD_OK)
                    return refuse(std::string("the host did not pin its first chunk: ") + rad_dev_last_error());
                RAD_INFO("checkpoint slots (lever HSL, RADIANCE_CK_LAZY_MIB=%lld): up to %lld %s snapshot(s) of %s (%s), "
                         "pinned a chunk of %lld at a time while the host can pin one: %lld now (%s)",
                         (long long)lazy_mib, (long long)n, what, humanb(slot).c_str(), humanb(want_bytes).c_str(),
                         (long long)(chunk / slot), (long long)ck_store_.ready_slots(),
                         humanb(ck_store_.ready_slots() * slot).c_str());
            } else {
            if (!lockable_room(want_bytes, 0, marg, false, &why))
                return refuse("does not fit: " + why);
            if (ck_store_.open(slot, slot * n) != RAD_OK)
                return refuse(std::string("the host did not pin: ") + rad_dev_last_error());
            }
            if (!sized_auto && !ck_store_.lazy())
                RAD_INFO("checkpoint slots: %lld %s snapshot(s) of %s in pinned host memory (%s), "
                         "none of it on the card", (long long)n, what, humanb(slot).c_str(),
                         humanb(ck_store_.cap_bytes()).c_str());
        } else if (slot > 0 && cfg_.prefix_cache && !sized_auto) {
            RAD_INFO("checkpoint slots: --checkpoint-slots 0 keeps no %s snapshot, so every "
                     "prefix hit on this model prefills from the start", what);
        }
        for (auto& r : ranks_)
            r->kv.set_checkpoint_store(&ck_store_, shard_off[(size_t)(&r - &ranks_[0])]);
    }
    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(r->prefix.configure(cfg_, &r->kv, geo_.checkpoint_interval));
    }

    /* ---------------- the idle session tiers (spec §7.3) ---------------- */
    /* After the prefix cache, since the tiers are sized in cache entries and only the configured
     * cache knows which groups an entry covers. No memory is committed unless the host tier has a
     * size, but the tiers are configured anyway because they also hold the session record the
     * sessions view reads. The flags gate only the mover, below. */
    {
        const bool tier_asked = cfg_.prefix_cache_mib > 0;
        /* An entry's blocks, one group per block: a cached group whose blocks are shorter than
         * the entry appears once for each of its blocks (PrefixCache::entry_groups). */
        const std::vector<int32_t>& cg = ranks_[0]->prefix.entry_groups();
        /* One slot holds the whole engine's entry: the groups every rank holds alike
         * (rad_kv_group_replicated) once, at the front, then every rank's own shard in its own
         * window. Shards can differ or be empty (uneven heads, rad_kv_group_zero). The layout is
         * TierExec's, so the arithmetic here and the copies agree; TierExec::sizes takes the
         * largest rank's entry, since the staging ring is per rank. */
        std::vector<const KVManager*> rank_kv;
        for (auto& r : ranks_) rank_kv.push_back(&r->kv);
        TierExec::SlotLayout layout;
        RAD_TRY(TierExec::slot_layout(rank_kv, cg, &layout));
        const std::vector<int64_t>& entry_off = layout.own_off;
        const int64_t entry_bytes = layout.entry_bytes, slot_bytes = layout.slot_bytes;

        /* Snapshots live in the checkpoint store (--checkpoint-slots); --prefix-cache-mib is for
         * blocks only. */
        const int64_t ck_slot_bytes = ck_store_.enabled() ? ck_store_.slot_bytes() : 0;
        if (cg.empty() || entry_bytes <= 0) {
            /* Warn only when a tier was asked for. */
            if (tier_asked)
                RAD_WARN("kv tiers: the prefix cache indexes no paged group, so there is nothing "
                         "to move. --prefix-cache-mib does nothing here.");
        } else {
            IdleTiers::Config tc;
            /* Unified memory: the host tier is the same RAM as the device tier, so the
             * tiers collapse to resident -- no capacity on the host side, nothing moves. */
            RadDeviceProps tprops{};
            rad_dev_props(ranks_[0]->device, &tprops);
            tc.host_cap_bytes  = tprops.unified ? 0 : (cfg_.prefix_cache_mib << 20);
            tc.entry_bytes     = slot_bytes;
            tc.ckpt_bytes      = ck_slot_bytes;
            tc.ckpt_slots      = ck_store_.capacity();
            tc.block_tokens    = ranks_[0]->prefix.block_size();
            /* tp8 loop P85 (lever HKT): on a pipeline node both nodes pin the same slot count (the least of their
             * --prefix-cache-mib over their own slot bytes) and copy in the same batches (the least), so a slot id and a
             * batch the leader hands out are the follower's too */
            int64_t hkt_copy = 0;
            if (pp_link_ && pp_kv_tier_) {
                /* tp8 loop D110 (lever PCE): the pair's tier sizes a slot by the entry on both nodes, and the follower runs no
                 * prefix cache of its own (its entry is the groups' lcm): not with RADIANCE_PREFIX_ENTRY_TOKENS until a case exists */
                if (ranks_[0]->prefix.block_size() != ranks_[0]->prefix.entry_lcm()) {
                    RAD_ERR("two-node pipeline: the host KV tier (RADIANCE_KV_TIER_PAIR=1, tp8 loop P85) with "
                            "RADIANCE_PREFIX_ENTRY_TOKENS=%lld (tp8 loop D110, lever PCE) is not supported: start without one of them",
                            (long long)ranks_[0]->prefix.block_size());
                    return RAD_E_UNSUPPORTED;
                }
                int64_t slots = slot_bytes > 0 ? tc.host_cap_bytes / slot_bytes : 0;
                hkt_copy = TierExec::sizes(entry_bytes, cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train,
                                           ranks_[0]->prefix.block_size()).max_copy;
                RAD_TRY(pp_tier_agree(&slots, &hkt_copy));
                tc.host_cap_bytes = slots * slot_bytes;
            }

            /* Policy on rank 0 (a session is not sharded); every rank moves its own shard. */
            IdleTiers& T = ranks_[0]->tiers;
            RAD_TRY(T.configure(tc));
            if (pp_link_ && pp_kv_tier_ && !T.host_on()) {
                RAD_ERR("two-node pipeline: the host KV tier (RADIANCE_KV_TIER_PAIR=1, tp8 loop P85) could not pin %s on this "
                        "node; the other node's tier would copy into slots this one does not hold. Lower --prefix-cache-mib on "
                        "both nodes or start without RADIANCE_KV_TIER_PAIR", humanb(tc.host_cap_bytes).c_str());
                return RAD_E_NOMEM;
            }
            if (T.host_on() && ranks_[0]->prefix.block_size() != ranks_[0]->prefix.entry_lcm()) {
                /* tp8 loop D110 (lever PCE) refused this; tp8 loop D133 (lever PCT): the VRAM budget's copy staging is sized at this
                 * entry (pce_entry_tokens) and a slot holds one entry's blocks of every group (entry_groups: PCE's entry_lcm-many
                 * blocks a group), which the tier's copies move block by block as an lcm entry over mixed block sizes (mem_test
                 * d133). The pair's tier stays refused above (its follower runs no prefix cache: its slot is the lcm's). */
                RAD_INFO("kv tiers: a host tier with RADIANCE_PREFIX_ENTRY_TOKENS=%lld (tp8 loop D133, lever PCT; tp8 loop D110's PCE): a slot "
                         "holds one %lld-token entry (%zu cached group(s), %s a slot), the copy staging is budgeted at that entry",
                         (long long)ranks_[0]->prefix.block_size(), (long long)ranks_[0]->prefix.block_size(), cg.size(),
                         humanb(slot_bytes).c_str());
            }
            T.set_model(meta_.name && meta_.name[0] ? meta_.name : "(unnamed)");
            if (T.host_on()) {
                /* A conversation longer than the tier keeps only its start on the host; the rest
                 * is prefilled again once VRAM gives it up, which on a card whose experts do not
                 * fit is right after the turn. */
                const int64_t held = T.arena().capacity() * tc.block_tokens;
                const int64_t ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
                if (layout.rep_bytes > 0 && ranks_.size() > 1) {
                    /* What the slot would be with every rank's copy of the replicated groups. */
                    const int64_t each = slot_bytes + layout.rep_bytes * (int64_t)(ranks_.size() - 1);
                    std::string names;
                    for (const std::string& n : layout.replicated)
                        names += (names.empty() ? "" : ", ") + n;
                    RAD_INFO("kv tiers: %s (%s of each entry) is the same on every rank and held "
                             "once a slot: %s a slot rather than %s, so --prefix-cache-mib %lld "
                             "holds %lld tokens rather than %lld",
                             names.c_str(), humanb(layout.rep_bytes).c_str(),
                             humanb(slot_bytes).c_str(), humanb(each).c_str(),
                             (long long)cfg_.prefix_cache_mib, (long long)held,
                             (long long)(tc.host_cap_bytes / each * tc.block_tokens));
                }
                if (held < ctx)
                    RAD_WARN("kv tiers: --prefix-cache-mib %lld holds %lld tokens of context (%s "
                             "per %lld-token block), less than one --max-model-len %lld "
                             "conversation: a longer one keeps its first %lld tokens in host "
                             "memory and is prefilled again past them once VRAM gives it up. "
                             "%lld MiB would hold one.",
                             (long long)cfg_.prefix_cache_mib, (long long)held,
                             humanb(slot_bytes).c_str(), (long long)tc.block_tokens,
                             (long long)ctx, (long long)held,
                             (long long)((ctx + tc.block_tokens - 1) / tc.block_tokens *
                                         slot_bytes / (1 << 20) + 1));
                /* Pass sizes are in bytes, not entries: an entry (one block per cached group) is
                 * 29 KiB on a 4-token-block hybrid and 4x that at 16 tokens, and a fixed 64-entry
                 * batch would take ~13 minutes to move a 200K session. A batch is 16 MiB of device
                 * staging per rank (about 1 ms of PCIe per pass), one gather per (group, layer)
                 * regardless of entry count. A copy out is four batches (~64 MiB per rank); it
                 * shares the transfer stream with the expert mover, so promotions wait at most a
                 * few milliseconds behind it. A restore is a whole chain up to the longest
                 * context. TierExec::sizes holds the arithmetic, which the VRAM budget uses. */
                const TierExec::Sizes tz = TierExec::sizes(
                    entry_bytes, cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train,
                    ranks_[0]->prefix.block_size());
                const int max_batch = tz.max_batch;
                /* tp8 loop P85: the agreed copy batch on a pipeline node (<= this node's own) */
                const int64_t max_copy = hkt_copy > 0 ? std::min<int64_t>(hkt_copy, tz.max_copy) : tz.max_copy,
                              max_chain = tz.max_chain;
                bool all = true;
                for (auto& r : ranks_) {
                    /* Configure on the rank's own device (rad_dev_alloc uses the current one; a
                     * cross-card pointer fails as an opaque device error). The stream is the
                     * mover's: a fourth hardware queue costs an RDNA4 card 65% of its decode
                     * step (Mover::transfer_stream). */
                    RAD_TRY(rad_dev_set(r->device));
                    if (r->tierx.configure(&rad_tools_registry(), &r->kv, &T, cg,
                                           max_batch, max_copy, max_chain,
                                           /*leader=*/&r == &ranks_[0],
                                           r->device,
                                           entry_off[(size_t)(&r - &ranks_[0])],
                                           /*shared=*/r->mover.transfer_stream())
                            != RAD_OK) {
                        all = false;
                        break;
                    }
                }
                RAD_TRY(rad_dev_set(ranks_[0]->device));
                if (!all && pp_link_ && pp_kv_tier_) {
                    RAD_ERR("two-node pipeline: the host KV tier (RADIANCE_KV_TIER_PAIR=1, tp8 loop P85) has no transfer on "
                            "this node's ranks; start both nodes without RADIANCE_KV_TIER_PAIR");
                    return RAD_E_UNSUPPORTED;
                }
                if (all && pp_link_ && pp_kv_tier_ && !pp_leader()) {
                    /* tp8 loop P85: the follower node runs the leader's copies only (pp_tier_apply): its ranks write the
                     * block ids the leader reserved, and nothing here plans, reports or drops */
                    for (auto& r : ranks_) {
                        r->tierx.set_peer_ids(true);
                        r->tierx.set_time_copies(true);   /* the bound of the fence's wait, on the stop line */
                    }
                    RAD_INFO("%s", ranks_[0]->tierx.report().c_str());
                    RAD_INFO("two-node pipeline: this follower's host KV tier runs the leader's copies on its own layers' "
                             "blocks (%lld slots, tp8 loop P85)", (long long)T.arena().capacity());
                } else if (!all) {
                    /* The mover is off but the bookkeeping stays: close() forgets the entry and
                     * snapshot sizes that session sizes are computed from, so re-configure with
                     * zero caps. */
                    T.close();
                    tc.host_cap_bytes = 0;
                    RAD_TRY(T.configure(tc));
                } else {
                    /* The tiers can drop an entry on their own (capacity drop, failed promotion);
                     * the cache must hear of it or it would serve block ids it no longer owns. */
                    T.set_drop_sink([this](const BlockHash& h) {
                        ranks_[0]->prefix.drop_offdevice(h);
                    });
                    /* A capacity plan drops up to 512 MiB of the oldest host-only entries. */
                    pump_ = std::make_unique<TierPump>();
                    pump_->max_copy = max_copy;
                    pump_->slow_budget = (int)std::min<int64_t>(
                        1 << 20, std::max<int64_t>(64, (512ll << 20) / std::max<int64_t>(1, slot_bytes)));
                    RAD_INFO("%s", ranks_[0]->tierx.report().c_str());
                }
            }
            /* Attached even when nothing moves: a null `tiers_` would also disable the session
             * record. With zero caps every call is bookkeeping only. */
            ranks_[0]->prefix.set_tiers(&T);
            /* Logged whether the tiers are on or off. */
            RAD_INFO("%s", T.report().c_str());
        }
    }

    RAD_INFO("kv: %s", ranks_[0]->kv.report().c_str());
    kvstream_report(stream, stream_host, (int)ranks_.size());
    /* The prefix cache's report: on or off, groups covered and skipped. It names the two things
     * that silently disable caching on a hybrid model: a windowed group cannot be served a prefix,
     * and a linear model with no checkpoint interval replays from zero. */
    RAD_INFO("%s", ranks_[0]->prefix.report().c_str());

    /* Can the pool hold one max-length sequence? The context limit and KV pool come from unrelated
     * flags; otherwise such a request is accepted and then refused at admission with a message
     * about blocks. Only full paged groups apply: a window group costs the window, and a linear
     * group is O(1) in context. A runtime-window (RAD_KV_RING) group is not checked here either:
     * it is sized for the whole context plus one ring a sequence and its tokens are a per-sequence
     * reference rather than the pool's capacity, so the comparison would be about the wrong
     * number. */
    {
        const int64_t want = cfg_.max_ctx ? cfg_.max_ctx : meta_.n_ctx_train;
        const KVManager& kv = ranks_[0]->kv;
        /* VRAM audit 26.11.: the KV token cap stated at start -- the least full group's tokens -- and a cap below
         * --max-model-len (or below RADIANCE_KV_TOKENS where that is set) refused with the pool that would hold it, unless
         * RADIANCE_KV_CAP_SHORT_OK=1 (then the warning below, as before). MR-a's starts (26.11.) served a 262,144 context
         * from a 16-27k cap: every prompt past it was refused at 400. */
        {
            int64_t cap = -1;
            std::string capg;
            for (int32_t g = 0; g < kv.n_groups(); ++g) {
                const KVGroupPlan* p = kv.plan(g);
                if (!p || !p->paged() || p->window_blocks > 0 || p->runtime_win || p->zero) continue;
                const int64_t c = p->n_blocks * p->block_size;
                if (cap < 0 || c < cap) { cap = c; capg = p->name; }
            }
            const int64_t kvt = kv_tokens_env();
            const int64_t target = kvt > 0 ? kvt : want;
            const char* sk = std::getenv("RADIANCE_KV_CAP_SHORT_OK");
            const bool short_ok = sk && sk[0] == '1' && sk[1] == 0;
            if (cap >= 0 && !ranks_[0]->program.is_generator() && !ranks_[0]->program.is_audio_generator()) {
                const int64_t MiB = 1ll << 20;
                const int64_t have = cfg_.vram_kv_mib;
                int64_t need = kv.pool_mib_for_tokens(target, std::max<int64_t>(have, 1) * 64, true);
                if (need >= 0) need += kv_one_slack_mib();   /* what the carve loses on the way (kv_one's slack) */
                RAD_INFO("KV token cap (VRAM audit 26.11.): %lld tokens a sequence can reach (the least full group, '%s'); "
                         "--max-model-len %lld%s; the pool %s a card%s", (long long)cap, capg.c_str(), (long long)want,
                         kvt > 0 ? fmt(", RADIANCE_KV_TOKENS %lld", (long long)kvt).c_str() : "", humanb(have * MiB).c_str(),
                         need >= 0 ? fmt(" (%s would page %lld)", humanb(need * MiB).c_str(), (long long)target).c_str() : "");
                if (cap < target && !short_ok) {
                    RAD_ERR("KV token cap %lld is below %s %lld: a prompt past it is refused (400). A KV pool of %s a card "
                            "(now %s) would hold it -- %s; or lower --max-model-len to %lld, or set RADIANCE_KV_TOKENS=%lld, or "
                            "RADIANCE_KV_CAP_SHORT_OK=1 to serve the short cap anyway (VRAM audit 26.11.)",
                            (long long)cap, kvt > 0 ? "RADIANCE_KV_TOKENS" : "--max-model-len", (long long)target,
                            need >= 0 ? humanb(need * MiB).c_str() : "(none up to 64 x the pool)", humanb(have * MiB).c_str(),
                            vef_env() ? "RADIANCE_VRAM_EXPERTS_FIRST=1 sizes it so; check the budget's inputs"
                                      : need >= 0 ? fmt("raise --host-pool-mib by %lld (the cache takes what the expert floor "
                                                        "leaves) or give RADIANCE_VRAM_EXPERTS_FIRST=1",
                                                        (long long)(need - have)).c_str()
                                                  : "give RADIANCE_VRAM_EXPERTS_FIRST=1",
                            (long long)cap, (long long)cap);
                    return RAD_E_NOMEM;
                }
            }
        }
        for (int32_t g = 0; g < kv.n_groups(); ++g) {
            const KVGroupPlan* p = kv.plan(g);
            if (!p || !p->paged() || p->window_blocks > 0 || p->runtime_win) continue;
            const int64_t cap = p->n_blocks * p->block_size;
            if (cap >= want) continue;
            /* A hard limit, unlike the backing ratio (how much of every-sequence-at-max_ctx the
             * pool backs, a provisioning choice reported in vram_budget.cpp): a pool that cannot
             * hold one max-length sequence accepts requests that can never complete.
             *
             * For an image generator the sequence is a conditioning, which its driver refuses at
             * admission; warn in those terms. */
            if (ranks_[0]->program.is_audio_generator()) {
                RAD_WARN("kv group '%s' holds %lld rows: a request needs its prompt and every "
                         "frame it may make, both branches, up to %lld rows a branch, so a long "
                         "piece is refused at once rather than cut short. Ask for shorter "
                         "pieces, use --kv-cache-dtype fp8, or add ranks.",
                         p->name.c_str(), (long long)cap, (long long)want);
                continue;
            }
            if (ranks_[0]->program.is_generator()) {
                RAD_WARN("kv group '%s' holds %lld rows: a conditioning longer than that -- a "
                         "prompt with its pictures, up to %lld rows -- is refused. A picture "
                         "costs a latent row per 16x16 pixels of the reference area; more ranks "
                         "give the cache more room.",
                         p->name.c_str(), (long long)cap, (long long)want);
                continue;
            }
            RAD_WARN("kv group '%s' holds %lld tokens but the context limit is %lld, so a "
                     "prompt longer than %lld tokens is refused (400) and a reply that grows past "
                     "it fails (kv_exhausted). Give the cache about %lld MiB "
                     "more (a larger --host-pool-mib takes experts off the card), use "
                     "--kv-cache-dtype fp8, or lower --max-model-len to %lld",
                     p->name.c_str(), (long long)cap, (long long)want, (long long)cap,
                     (long long)(((want - cap) / p->block_size * p->bytes_per_block) >> 20),
                     (long long)cap);
        }
    }
    return RAD_OK;
}

/* ================================================================== start */
int Engine::start() {
    startup_begin_ns_ = rad_mono_ns();
    /* tp8 S4: a node of a two-node pipeline; nothing on one machine (--pp-nodes 1). */
    RAD_TRY(pp_check());
    std::vector<int> devs;
    std::string inventory;
    std::string devnote;
    /* Rank tags on log lines from here on (see LogRank). */
    log_rank_tags(cfg_.tp > 1);

    std::vector<std::string> dev_names;
    int s = usable_devices(&devs, &inventory, &devnote, &dev_names);
    /* Before any refusal, so a failed startup's report still identifies the cards. */
    identify_devices(dev_names);
    if (!devnote.empty()) RAD_WARN("device: %s", devnote.c_str());
    devnote_ = devnote;
    if (s < 0) { RAD_ERR("no usable device"); return s; }

    if ((int)devs.size() < cfg_.tp) {
        RAD_ERR("--tp %d needs %d devices of one architecture; %zu are usable [%s]",
                cfg_.tp, cfg_.tp, devs.size(), inventory.c_str());
        return RAD_E_DEVICE;
    }
    /* The machine before the model: a refusal here costs a second, after the load it costs the
     * load. */
    RAD_TRY(check_configuration(devs));

    RAD_TRY(read_metadata());
    if (cfg_.max_ctx == 0)
        decide("--max-model-len", std::to_string(meta_.n_ctx_train),
               "the model's training context (--max-model-len 0)");
    RAD_TRY(load_vocab());
    /* Check kernel libraries' device code against the cards the ranks use, not device 0. */
    rad_tools_registry().set_code_device(devs[0]);
    rad_tools_registry().set_no_device_code(device_is_host());
    RAD_TRY(load_plugins());
    vram_trace("plugins loaded");
    {
        /* The loaded libraries in selection order: as --kernels named them, or every library in
         * the home. */
        std::string libs;
        for (const PluginId& p : plugins_.kernels)
            libs += (libs.empty() ? "" : ",") + p.name + (p.version.empty() ? "" : "@" + p.version);
        decide("--kernels", libs.empty() ? "none" : libs,
               cfg_.kernel_hierarchy.empty()
                   ? "every kernel library under --radiance-home, in the loader's order (a reference "
                     "implementation last); architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version)
                   : "the libraries named, in that order; architecture plugin " + plugins_.arch_plugin +
                         (plugins_.arch_version.empty() ? "" : "@" + plugins_.arch_version));
    }

    /* tp8 S4: the other node, and the first rendezvous, before any weight is declared. */
    RAD_TRY(pp_connect());
    vram_trace("linked to the peer (pp_connect)");   /* tp8 loop D163, log only */

    ranks_.clear();
    for (int i = 0; i < cfg_.tp; ++i) {
        auto r = std::make_unique<Rank>();
        r->index  = i;
        r->device = devs[i];
        ranks_.push_back(std::move(r));
    }

    /* Peer access, measured before selection. Kernels that touch another card's memory constrain
     * device.p2p (rad_types.h); if any pair of the ranks' cards cannot reach each other, they are
     * not selected and a host-memory variant takes the op (or declare names the constraint),
     * rather than an all-reduce faulting or hanging. Every ordered pair is checked, since access is
     * granted one way at a time. --p2p off forces it off; --p2p on refuses to start without it. */
    {
        long long p2p = 1;
        std::string blocked;
        for (int i = 0; i < cfg_.tp; ++i)
            for (int j = 0; j < cfg_.tp; ++j) {
                if (i == j) continue;
                const int a = dev_peer_access(devs[i], devs[j]);
                if (a < 0) {
                    RAD_ERR("device: could not ask whether card %d can reach card %d's memory: %s",
                            devs[i], devs[j], rad_dev_last_error());
                    return a;
                }
                if (a == 0) {
                    p2p = 0;
                    blocked += fmt("%s%d->%d", blocked.empty() ? "" : ", ", devs[i], devs[j]);
                }
            }
        if (cfg_.tp > 1 && cfg_.p2p == RAD_P2P_ON && !p2p) {
            RAD_ERR("device: --p2p on, but the driver reports no peer-to-peer access between cards "
                    "%s. IOMMU settings and the PCIe topology decide this, not radiance; --p2p auto "
                    "serves through host memory instead", blocked.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const bool forced_off = cfg_.p2p == RAD_P2P_OFF;
        if (forced_off) p2p = 0;
        rad_tools_registry().set_device_fact(RAD_FACT_P2P, p2p);
        p2p_measured_ = (int)p2p;
        p2p_blocked_ = blocked;
        if (cfg_.tp > 1)
            decide("--p2p", p2p ? "peer to peer" : "through pinned host memory",
                   p2p ? "the driver reports every pair of the ranks' cards can reach the other's memory"
                   : forced_off ? "--p2p off"
                                : "the driver reports no peer access between cards " + blocked);
        else
            decide("--p2p", "n/a", "one rank: no collective crosses a card");
        if (cfg_.tp > 1) {
            if (p2p) RAD_INFO("device: the %d cards reach each other's memory directly (peer to "
                              "peer)", cfg_.tp);
            else if (forced_off)
                RAD_INFO("device: --p2p off: the collectives exchange through pinned host memory%s",
                         blocked.empty() ? " although the driver reports peer-to-peer access"
                                         : "");
            else RAD_WARN("device: no peer-to-peer access between cards %s. The collectives "
                          "exchange through pinned host memory instead, and a kernel that needs "
                          "peer access (device.p2p == 1) is not selected; if nothing else "
                          "implements its op, startup stops below naming it. IOMMU settings and "
                          "the PCIe topology decide this, not radiance", blocked.c_str());
        }
    }

    RAD_TRY(declare());
    vram_trace("declared (code objects resident)");

    /* --debug-graph stops here: everything it prints is known after declare, and it must work on
     * a machine where the model does not fit. */
    if (cfg_.debug_graph) return RAD_OK;

    /* Before anything is placed or loaded, so serving at reference speed is refused up front. */
    RAD_TRY(rad_gate_reference_kernels(ranks_[0]->program, cfg_.accept_reference_kernels, "serve"));
    {
        /* Selection summary for the report: op bands served per library, and the attention rows by
         * name (the family whose choice varies with card, head width and context). */
        std::map<std::string, int> by_lib;
        std::set<std::string> attn;
        for (const OpInfo& op : ranks_[0]->program.ops)
            for (const Band& b : op.bands)
                for (int dm = 0; dm < RAD_N_DOMAINS; ++dm) {
                    const KernelRow* row = b.dom[dm].row;
                    if (!row || !row->info) continue;
                    ++by_lib[row->plugin + (dm == RAD_DOMAIN_HOST ? " (host)" : "")];
                    if (row->info->family && !std::strcmp(row->info->family, "attn"))
                        attn.insert(op.op + " -> " + row->info->name);
                }
        std::string libs, rows;
        for (const auto& [lib, n] : by_lib) libs += fmt("%s%s %d", libs.empty() ? "" : ", ", lib.c_str(), n);
        for (const std::string& a : attn) rows += (rows.empty() ? "" : "\n") + a;
        decide("kernel selection", libs.empty() ? "none" : libs + " op bands",
               rows.empty() ? std::string() : "attention:\n" + rows);
    }

    RAD_TRY(pp_coloc_wait());   /* P3 round 2: a stage that shares its cards sizes after the stages named first */
    RAD_TRY(plan());
    vram_trace("planned (pools allocated)");
    pp_coloc_mark();
    RAD_TRY(load_weights());
    vram_trace("weights loaded");
    RAD_TRY(configure_kv());
    vram_trace("KV configured");
    pp_coloc_release();   /* P3 round 2b: the later terms' hold goes right before they are allocated */

    for (auto& r : ranks_) {
        LogRank lr(r->index);
        RAD_TRY(rad_dev_set(r->device));   /* allocates on the current device; see plan() */
        CtxDesc d{};
        d.program     = &r->program;
        d.rank        = r->index;
        d.world_size  = cfg_.tp;
        d.device      = r->device;
        /* Null for all-in-VRAM: the mover never runs and lookup uses WeightInfo::ptr. */
        d.residency   = r->plan.strategy == Strategy::AllVram ? nullptr : r->mover.residency();
        d.arch_step   = arch_step_;
        d.arch_pass_key = arch_pass_key_;
        d.profile_ops = cfg_.profile_ops;
        bind_kv_pools(r->program, [&](int32_t g) { return r->kv.plan(g); }, &d.kv);
        d.registry    = &rad_tools_registry();
        RAD_TRY(r->ctx.init(d));

        /* The mover orders every transfer against the kernels reading its slot via an event on the
         * compute stream (Mover::record_gate), which exists only after Ctx::init. Bound even for a
         * static plan, which may still stage file-tier weights on demand. */
        RAD_TRY(r->mover.bind_compute_stream(r->ctx.stream()));

        /* The prefill stager, where the budget made room. Only a step larger than every smaller
         * arena level finds the region unlent, so that is the smallest pass it arms for. */
        if (r->program.arena_stage_bytes > 0 && r->plan.dynamic && !r->arena_levels.empty()) {
            /* The smallest pass is one past every level that lends the ring. The span's shared
             * level does not: it keeps its own place for it, right above its buffers and the
             * guard, wherever that is below the region at the top (stager.h). */
            int64_t top_level = 0;
            r->arena_low_off = -1;
            r->arena_sa_off = -1;
            /* RADIANCE_STAGE_SPAN=0: no place at the span's shared level, so that level lends the ring's
             * room to the expert slab too and its steps (every mixed step at --prefill-span) are not
             * staged; only full-plan steps are. 79 (7.11.): with mixed steps unstaged (RADIANCE_STAGE_MIXED
             * =0) the reserved room alone left them 2.6-4.2 % slower than without levels. Unset: as before. */
            const char* sse = getenv("RADIANCE_STAGE_SPAN");
            const bool span_place = !(sse && (!std::strcmp(sse, "0") || !std::strcmp(sse, "off")));
            for (const ArenaLevel& lv : r->arena_levels) {
                /* lever BRG's rungs (tp8 loop D163, a follower's) leave the stager's smallest pass where the ladder puts it: a
                 * follower arms a pass of the ladder's sizes only at the full plan or at lever SA's place (FSA), neither of which
                 * a rung lends, so its rungs move no stager rule */
                if (std::find(arena_brg_rows_.begin(), arena_brg_rows_.end(), lv.rows) != arena_brg_rows_.end()) continue;
                /* lever BRP's rungs (tp8 loop D172, a follower's, above the span's level) likewise: only an unarmed split pass
                 * ever takes one */
                if (std::find(arena_brp_rows_.begin(), arena_brp_rows_.end(), lv.rows) != arena_brp_rows_.end()) continue;
                if (lv.rows != arena_span_rows_) { top_level = std::max(top_level, lv.rows); continue; }
                const int64_t off = (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) /
                                    RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                /* Lever SA: the place exists under RADIANCE_STAGE_SPAN=0 too; that level lends it unless a
                 * stage_short step keeps it (Engine::arena_step). */
                r->arena_sa_off = std::min(off, r->program.arena_stage_off);
                if (!span_place) continue;
                r->arena_low_off = r->arena_sa_off;
            }
            char* const base = (char*)r->ctx.arena_base();
            /* The ring's second place: the span's shared level's own (RADIANCE_STAGE_SPAN unset), else lever SA's
             * (the same offset; only a stage_short step uses it there). */
            const int64_t low_off = r->arena_low_off >= 0 ? r->arena_low_off : r->arena_sa_off;
            RAD_TRY(r->stager.init(r->program, r->plan, &r->mover,
                                   base + r->program.arena_stage_off,
                                   low_off >= 0 ? base + low_off : nullptr,
                                   r->program.arena_stage_bytes, top_level + 1));
            if (r->stager.enabled() && r->index == 0)
                RAD_INFO("prefill staging: a %s ring at the top of the arena; a step of more "
                         "than %lld tokens copies the pooled experts of %zu routed layers onto "
                         "the card up to %d layers ahead of the layers that read them",
                         humanb(r->stager.ring_bytes()).c_str(), (long long)top_level,
                         r->stager.n_layers(), (int)PrefillStager::lead());
            /* tp8 loop R106: RADIANCE_STAGE_LINE=1, one line an armed pass on every rank (stager.h, log only) */
            if (const char* sl = getenv("RADIANCE_STAGE_LINE"); sl && atoi(sl) > 0 && r->stager.enabled()) {
                r->stager.set_line(r->index);
                if (r->index == 0)
                    RAD_INFO("prefill stager line (RADIANCE_STAGE_LINE, tp8 loop R106) on: every rank prints one line an "
                             "armed pass of more than %lld tokens -- rows, layers staged, bytes / copies / units read in "
                             "place, the pass's card time, the copy lists' card time and rate, the compute stream's wait "
                             "at the layer starts (card events only; what is copied, where and when is unchanged)",
                             (long long)top_level);
            }
        }
        /* The file stager, wherever a routed expert is on the file tier (static or dynamic plan;
         * such a unit has no other address). Routing-aware reads take this
         * rank's routing reports: the trigger runs after the layer's router on the same stream. */
        RAD_TRY(r->fstager.init(r->program, r->plan, &r->mover,
                                [](void* ud, int32_t layer, int64_t* n) -> const int32_t* {
                                    return ((Ctx*)ud)->route_counts_device(layer, n);
                                },
                                &r->ctx));
        if (r->fstager.enabled() && r->index == 0)
            RAD_INFO("file stager: it covers %zu routed layers (a pool-cached unit of one may "
                     "be read from the container); each pass reads a layer's (up to %s) into one "
                     "of two VRAM buffers before its first expert op, so every step is paced by the drive%s",
                     r->fstager.n_layers(), humanb(r->plan.file_layer_max).c_str(),
                     r->fstager.whole_rows() > 0
                         ? fmt("; a pass of %lld tokens or more reads its layers whole, each "
                               "while the card computes the one before",
                               (long long)r->fstager.whole_rows()).c_str()
                         : "");
        if (r->stager.enabled() && r->fstager.enabled()) {
            r->stagers.set(&r->stager, &r->fstager);
            r->ctx.set_stager(&r->stagers);
        } else if (r->stager.enabled()) {
            r->ctx.set_stager(&r->stager);
        } else if (r->fstager.enabled()) {
            r->ctx.set_stager(&r->fstager);
        }

    }
    /* Runtime LoRA: the startup adapters, copied into their slots now that every rank's pools
     * have an address and before any step can read them. */
    RAD_TRY(lora_start());

    /* ---- the loan: the cache's idle blocks, lent to the expert slab in place -----------------
     *
     * Here because it needs the cache's carve (the addresses) and the mover's compute stream
     * (which a recall drains). Every rank lends its own pool, same geometry on every card; only a
     * plan that moves units borrows. A strip is one layer's stripe of one lendable group, lent
     * from the top, since a group's top blocks are the top of every layer's stripe. */
    for (auto& r : ranks_) {
        /* tp8 S4: a pipeline node lends no KV: its block ids are the leader's (engine_node.cpp). VRAM audit 26.11. (track K,
         * RADIANCE_KVRAM_LEND_PAIR=1): the KVRAM slot cache's stripes do lend there -- its slots are named by the leader's
         * records, which the follower mirrors (kvram/residency.h FOLLOW mode); the KV cache's own blocks still never do. */
        if (!r->heat.enabled() || (pp_on() && !kvram_.lend_on())) continue;
        RAD_TRY(rad_dev_set(r->device));
        if (!pp_on()) {
            std::vector<LoanStrip> strips;
            for (const KVGroupPlan& p : r->kv.plans()) {
                if (!r->kv.lendable(p.index) || !p.base) continue;
                const int64_t lbpb = p.layer_bytes_per_block(), stripe = p.layer_stride();
                for (int64_t L = 0; L < p.n_layers; ++L) {
                    LoanStrip st;
                    st.top = (char*)p.base + L * stripe + p.pool_blocks() * lbpb;
                    st.bytes = p.pool_blocks() * lbpb;
                    st.unit_bytes = lbpb;
                    st.unit_tokens = p.block_size;
                    strips.push_back(st);
                }
            }
            RAD_TRY(r->mover.lend_from(Mover::kLendKV, strips));
        }
        /* lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): the KVRAM slot cache's stripes, lent from the top the same way
         * (the residency keeps every block below the live mark, kvram/residency.h) */
        if (kvram_.lend_on()) {
            std::vector<LoanStrip> ss;
            for (const KVGroupPlan& p : r->kv.plans()) {
                if (!p.kvram() || !p.base) continue;
                const int64_t lbpb = p.layer_bytes_per_block(), stripe = p.layer_stride();
                for (int64_t L = 0; L < p.n_layers; ++L) {
                    LoanStrip st;
                    st.top = (char*)p.base + L * stripe + p.pool_blocks() * lbpb;
                    st.bytes = p.pool_blocks() * lbpb;
                    st.unit_bytes = lbpb;
                    st.unit_tokens = p.block_size;
                    ss.push_back(st);
                }
            }
            RAD_TRY(r->mover.lend_from(Mover::kLendSlots, ss));
            if (r->mover.loan_ceiling(Mover::kLendSlots) > 0) kvram_lend_ = true;
        }
        /* a pipeline node's loan tick is the slot cache's alone (kvram_pair_lend_tick): loan_tick would move the KV cache's mark */
        if (!pp_on() && r->mover.flex_capacity() > 0) lending_ = true;
    }
    if (kvram_.lend_on()) {
        kvram_lend_keep_ = kvram_knobs().lend_keep > 0 ? kvram_knobs().lend_keep : 2 * std::max<int64_t>(cfg_.max_tok, 1);
        kvram_.set_lend_step(kvram_lend_keep_);
        int64_t slots = 0, bytes = 0;
        for (auto& r : ranks_)
            for (const KVGroupPlan& p : r->kv.plans())
                if (p.kvram() && r == ranks_.front()) { slots += p.n_slots; bytes += p.pool_bytes; }
        if (kvram_lend_)
            RAD_INFO("lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): the KVRAM slot cache lends its free top slots to the expert "
                     "slab -- %lld slots (%s a rank) over the host-backed groups, up to %lld tokens a group, %lld tokens kept in "
                     "hand below the loan; slots are taken lowest first and a prompt takes lent slots back before any eviction%s",
                     (long long)slots, humanb(bytes).c_str(), (long long)kvram_.lend_ceiling(), (long long)kvram_lend_keep_,
                     !pp_on() ? ""
                     : kvram_.follow_mode() ? " (VRAM audit 26.11. track K, RADIANCE_KVRAM_LEND_PAIR=1: this follower mirrors the "
                                              "leader's records and drains its slabs below every slot a list promotes into first)"
                                            : " (VRAM audit 26.11. track K, RADIANCE_KVRAM_LEND_PAIR=1: the leader plans for both "
                                              "nodes; the follower lends its own free top)");
        else
            RAD_INFO("lever KSL (RADIANCE_KVRAM_LEND=1, tp8 loop D138): nothing borrows the slot cache here (no dynamic expert "
                     "slab on any rank): every slot stays the cache's; slots are taken lowest first");
    }
    /* The next-layer expert prefetch, wherever experts sit in a pinned pool for routed GEMMs to
     * read over the link (core/runtime/xprefetch.h). Its stream and ring are in the VRAM budget
     * (xp_device_bytes, Engine::plan). Off under --deterministic. */
    if (!cfg_.deterministic && !xprefetch_env_off())
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            uint64_t lo[kXpMaxPools], hi[kXpMaxPools], st[kXpMaxPools];
            const int n = r->mover.pool_ranges(lo, hi, st, kXpMaxPools);
            if (n > 0) r->ctx.xp_open(lo, hi, st, n);
        }
    /* Lever XR (ds41-etp-xr): every rank's pinned host pools, to the kernel plugins that place by them (exl3r4d's
     * gate_up map form reads them only under the fn4 switch exl3_xr; 0, the default, runs as before). The pools are
     * fixed from here on (Mover: allocated at load). Placement information only: no op changes what it computes. */
    {
        int told = 0, pools = 0;
        for (auto& r : ranks_) {
            if (!r->heat.enabled()) continue;
            RAD_TRY(rad_dev_set(r->device));
            uint64_t lo[16], hi[16], st[16];
            const int n = r->mover.pool_ranges(lo, hi, st, 16);
            if (n <= 0) continue;
            pools = n;
            told += fn4::host_pools(r->index, n, lo, hi) > 0 ? 1 : 0;
        }
        if (pools > 0)
            RAD_INFO("host pools: %d a rank named to the kernel plugins on %d of %zu ranks (lever XR's residency test)",
                     pools, told, ranks_.size());
    }
    (void)rad_dev_set(ranks_[0]->device);

    /* The most the cache can hold: the whole carve, including lent blocks (a request reclaims them
     * in the same step). Tokens are the smallest over the full paged groups; a fixed-window group
     * bounds history, not capacity. A runtime-window (RAD_KV_RING) group does hold its sequences'
     * references, so it counts like a full group. /stats and /metrics report the same numbers
     * (kv_tokens_max, radiance:kv_cache_max_tokens). */
    {
        const KVManager& kv = ranks_[0]->kv;
        int64_t bytes = 0, state = 0, tokens = 0;
        for (const KVGroupPlan& p : kv.plans()) {
            bytes += kv.pool_bytes_carved(p.index);
            if (p.stateful()) state += kv.pool_bytes_carved(p.index);
            if (!p.paged() || (p.kind == RAD_KV_WINDOW && !p.runtime_win) || p.block_size <= 0)
                continue;
            const int64_t t = p.n_blocks * p.block_size;
            if (tokens == 0 || t < tokens) tokens = t;
        }
        const int64_t mlen = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
        const int64_t lent = lending_ ? ranks_[0]->mover.flex_capacity() : 0;
        if (bytes > 0)
            decide("kv cache",
                   fmt("%s a card: %lld tokens, %.1f sessions at %lld", humanb(bytes).c_str(),
                       (long long)tokens, mlen > 0 ? (double)tokens / (double)mlen : 0.0,
                       (long long)mlen),
                   fmt("%s of it is per-sequence state; %s", humanb(state).c_str(),
                       lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                      humanb(lent).c_str()).c_str()
                                : "nothing is lent: it is all the cache's"));
        if (bytes > 0)
            RAD_INFO("kv: the cache can grow to %s a card -- %lld tokens of context, %.1f sessions at "
                     "%lld -- with every block it lends the experts taken back; %s of that is "
                     "per-sequence state, and %s",
                     humanb(bytes).c_str(), (long long)tokens,
                     mlen > 0 ? (double)tokens / (double)mlen : 0.0, (long long)mlen,
                     humanb(state).c_str(),
                     lent > 0 ? fmt("up to %s is lent to the experts while no request holds it",
                                    humanb(lent).c_str()).c_str()
                              : "nothing is lent: it is all the cache's");
    }

    /* ---- the top of the activation arena, lent while steps are small ----------------------
     *
     * One stretch per rank, from the arena top down to the smallest level's end plus a guard. Each
     * level lends everything above its end and guard, stated in bytes from the top. Ranks' plans
     * can differ, so each rank's amounts are its own.
     *
     * The guard (1 MiB) catches a kernel writing past its rows, which would otherwise corrupt a
     * resident expert's weights. */
    arena_rows_.clear();
    if (!ranks_.empty() && !ranks_[0]->arena_levels.empty() && ranks_[0]->heat.enabled()) {
        bool ok = true;
        for (auto& r : ranks_) {
            RAD_TRY(rad_dev_set(r->device));
            r->arena_lent.assign(1, 0);
            r->arena_lent_sa.assign(1, 0);
            r->arena_brl_off.assign(1, -1);   /* lever BRL (tp8 loop D173): level 0 has the full plan's ring */
            const Program& P = r->program;
            const int64_t top = P.arena_bytes;
            for (const ArenaLevel& lv : r->arena_levels) {
                if (r->ctx.add_level(lv.rows, lv.offset, lv.decl) < 0) { ok = false; break; }
                /* The span's shared level keeps the stager's ring above its buffers: it lends
                 * what is above the ring. */
                const bool ring = lv.rows == arena_span_rows_ && r->arena_low_off >= 0 &&
                                  r->stager.enabled();
                const int64_t edge = ring
                    ? (r->arena_low_off + P.arena_stage_bytes + RAD_ALIGN_UNIT - 1) /
                          RAD_ALIGN_UNIT * RAD_ALIGN_UNIT
                    : (lv.end + kArenaGuard + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                r->arena_lent.push_back(top > edge ? top - edge : 0);
                /* Lever SA: a stage_short step at that level keeps lever SA's place (below it, what the ring
                 * would lend); every other level and value lends as above. */
                int64_t sa = r->arena_lent.back();
                if (lv.rows == arena_span_rows_ && !ring && r->arena_sa_off >= 0 && r->stager.enabled()) {
                    const int64_t e2 = (r->arena_sa_off + P.arena_stage_bytes + RAD_ALIGN_UNIT - 1) /
                                       RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                    sa = std::min(sa, top > e2 ? top - e2 : (int64_t)0);
                }
                /* Lever BRL (tp8 loop D173): a LEADER's rung above the span's level keeps the stager's ring right above its own
                 * buffers while a lone multi-prompt step runs there (Engine::arena_step), and lends what lies above that ring;
                 * the floor after the step lends from the rung's end (arena_lent, as above). A place that would not lie below the
                 * full plan's ring is -1: the rung is not offered on this node (arena_brl_skip_). */
                int64_t brl_off = -1;
                if (pp_on() && pp_leader() &&
                    std::find(arena_brp_rows_.begin(), arena_brp_rows_.end(), lv.rows) != arena_brp_rows_.end()) {
                    brl_off = r->stager.enabled() ? brl_place(lv.end, kArenaGuard, RAD_ALIGN_UNIT, P.arena_stage_off) : -1;
                    if (brl_off >= 0) {
                        const int64_t e3 = (brl_off + P.arena_stage_bytes + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                        sa = std::min(sa, top > e3 ? top - e3 : (int64_t)0);
                    } else if (std::find(arena_brl_skip_.begin(), arena_brl_skip_.end(), lv.rows) == arena_brl_skip_.end()) {
                        arena_brl_skip_.push_back(lv.rows);
                    }
                }
                r->arena_lent_sa.push_back(sa);
                r->arena_brl_off.push_back(brl_off);
            }
            if (!ok) break;
            int64_t most = 0;
            for (int64_t b : r->arena_lent) most = std::max(most, b);
            /* Lever RKL (tp8 loop P162): the full plan's ring region, within what the strip lends at all */
            r->arena_lent_ring = r->stager.enabled()
                ? std::min(most, rkl_ring_lend(top, P.arena_stage_off, P.arena_stage_bytes, kArenaGuard, RAD_ALIGN_UNIT)) : 0;
            if (most <= 0) continue;
            LoanStrip st;
            st.top = (char*)r->ctx.arena_base() + top;
            st.bytes = most;
            st.unit_bytes = 1;
            st.unit_tokens = 1;
            RAD_TRY(r->mover.lend_from(Mover::kLendArena, { st }));
        }
        (void)rad_dev_set(ranks_[0]->device);
        if (ok) {
            arena_rows_.push_back(cfg_.max_tok);
            for (const ArenaLevel& lv : ranks_[0]->arena_levels) arena_rows_.push_back(lv.rows);
            std::string lv;
            for (size_t k = 1; k < arena_rows_.size(); ++k)
                lv += fmt("%s%s while steps are at most %lld tokens",
                          k > 1 ? ", " : "", humanb(ranks_[0]->arena_lent[k]).c_str(),
                          (long long)arena_rows_[k]);
            RAD_INFO("activation arena: lends %s", lv.c_str());
            /* lever RKL (tp8 loop P162, fn4 pp_prb_x + 1048576; log only here): what a follower's full-plan pass keeps lent under it */
            if (pp_on() && !pp_leader())
                RAD_INFO("activation arena (lever RKL, fn4 pp_prb_x + 1048576, tp8 loop P162): a full-plan pass the prefill stager would "
                         "stage nothing in keeps %s at the arena's top lent on rank 0 (the ring region, %s, above the full plan's buffers "
                         "and the guard; today 0); a pass that would stage a pooled unit takes it back as today",
                         humanb(ranks_[0]->arena_lent_ring).c_str(), humanb(ranks_[0]->program.arena_stage_bytes).c_str());
            /* lever RKR (tp8 loop P164, fn4 pp_prb_x + 2097152 with RKL; log only here): what such a pass keeps at each RUNGS_HIGH rung */
            if (pp_on() && !pp_leader() && !arena_brp_rows_.empty()) {
                std::string rr;
                for (size_t k = 1; k < arena_rows_.size() && k < ranks_[0]->arena_lent.size(); ++k)
                    if (std::find(arena_brp_rows_.begin(), arena_brp_rows_.end(), arena_rows_[k]) != arena_brp_rows_.end())
                        rr += fmt("%s%s at <= %lld rows%s", rr.empty() ? "" : ", ", humanb(ranks_[0]->arena_lent[k]).c_str(),
                                  (long long)arena_rows_[k], ranks_[0]->arena_lent[k] > ranks_[0]->arena_lent_ring ? "" : " (no more: not taken)");
                RAD_INFO("activation arena (lever RKR, fn4 pp_prb_x + 2097152 with RKL, tp8 loop P164): such a kept pass whose rows fit a "
                         "RUNGS_HIGH rung runs at the smallest one and keeps its whole lend on rank 0: %s",
                         rr.empty() ? "no rung" : rr.c_str());
            }
            /* lever BRL (tp8 loop D173): the leader's rungs, what an armed multi-prompt step there keeps lent (log only) */
            if (pp_on() && pp_leader() && !arena_brp_rows_.empty()) {
                std::string br;
                for (size_t k = 1; k < arena_rows_.size() && k < ranks_[0]->arena_brl_off.size(); ++k) {
                    if (std::find(arena_brp_rows_.begin(), arena_brp_rows_.end(), arena_rows_[k]) == arena_brp_rows_.end()) continue;
                    const bool skip = std::find(arena_brl_skip_.begin(), arena_brl_skip_.end(), arena_rows_[k]) != arena_brl_skip_.end();
                    br += fmt("%s%lld rows: %s", br.empty() ? "" : ", ", (long long)arena_rows_[k],
                              skip ? "not offered (its ring place would not lie below the full plan's ring)"
                                   : fmt("ring at +%s, %s lent while an armed step runs there", humanb(ranks_[0]->arena_brl_off[k]).c_str(),
                                         humanb(ranks_[0]->arena_lent_sa[k]).c_str()).c_str());
                }
                if (!br.empty()) RAD_INFO("activation arena (lever BRL, tp8 loop D173): the leader's rungs above the span's level -- %s", br.c_str());
            }
        } else {
            RAD_WARN("activation arena: a level would not bind; nothing is lent");
            for (auto& r : ranks_) r->arena_lent.clear();
        }
    }
    /* Lever Z0-A: arena_d0 can act only with a rung below the decode rung today's steps take. */
    {
        bool lower = false;
        for (size_t k = 1; k < arena_rows_.size(); ++k)
            if (arena_rows_[k] < arena_dec_max_) lower = true;
        const bool cap = arena_dec_max_ > 0 && arena_dec_rungs_ >= 2 && lower;
        fn4::arena_d0_register(cap);
        arena_d0_.store(0, std::memory_order_relaxed);
        fn4::note_sched(fn4::kArenaD0, 0);
        if (cap)
            RAD_INFO("activation arena: lever Z0-A set up (fn4 arena_d0, off): decode and verify steps take the "
                     "%lld-token rung; under arena_d0 1 a step that verifies nothing and runs no head (depth 0) "
                     "takes the smallest rung that holds its own rows", (long long)arena_dec_max_);
    }
    /* ---- lever DL: the drafter's expert slab, lent to the trunk while it does not draft --------
     *
     * Every rank's mover kept a host copy of each drafter unit (load_weights); here the copies are
     * filled from the VRAM slots the load wrote and the slab is carved for the trunk's classes. It
     * is lent only when the scheduler asks (Scheduler::draft_lend_wanted, at each step release). */
    dl_capable_ = false;
    if (dl_declared_) {
        bool all = true;
        for (auto& r : ranks_) {
            if (!r->heat.enabled()) { all = false; continue; }
            RAD_TRY(rad_dev_set(r->device));
            LogRank lr(r->index);
            RAD_TRY(r->mover.draft_lend_setup());
            all = all && r->mover.draft_lend_ready();
        }
        (void)rad_dev_set(ranks_[0]->device);
        dl_capable_ = all && !ranks_.empty();
        if (!dl_capable_)
            RAD_INFO("RADIANCE_DRAFT_LEND: the drafter's slab cannot be lent on every rank (a static plan, "
                     "or no drafter class of its own); the lend stays off");
    }
    /* Lever PRB (PREFILL TEAM 1126): the trunk classes' host copies, filled from the VRAM slots the load wrote. */
    RAD_TRY(prb_bringup());
    /* Lever Z0-W: RADIANCE_DRAFT_LEND_WEIGHTS (any value declares it; 1 starts it on) -- the drafter's static
     * weights only its query pass reads, lent with the slab (Mover::draft_w_setup). The context pass (and so
     * every refill) reads dspark.fc, dspark.enc.output_norm and each block's attn_kv / attn_kv_a_norm: those
     * stay (hy-z0prof2's depth-0 profile: the drafter ops there read no other weight). */
    dw_capable_ = false;
    dw_lent_ = false;
    dw_on_.store(0, std::memory_order_relaxed);
    if (const char* e = getenv("RADIANCE_DRAFT_LEND_WEIGHTS"); e) {
        if (!dl_capable_) {
            RAD_INFO("RADIANCE_DRAFT_LEND_WEIGHTS=%s: the drafter's slab lend (lever DL) is not set up; the weight "
                     "lend needs it and stays off", e);
        } else {
            bool all = true;
            int64_t lent_bytes = 0, kept = 0;
            for (auto& r : ranks_) {
                RAD_TRY(rad_dev_set(r->device));
                LogRank lr(r->index);
                const int32_t first = r->mover.draft_first_layer();
                RAD_TRY(r->mover.draft_w_setup([first](const std::string& n, int32_t layer) {
                    const bool drafter = n.rfind("dspark.", 0) == 0 || (first >= 0 && layer >= first);
                    if (!drafter) return false;
                    if (n == "dspark.fc.weight" || n == "dspark.enc.output_norm.weight") return false;
                    if (n.find(".attn_kv.") != std::string::npos || n.find(".attn_kv_a_norm.") != std::string::npos)
                        return false;
                    return true;
                }));
                all = all && r->mover.draft_w_ready();
                lent_bytes = std::max(lent_bytes, r->mover.draft_w_bytes());
                kept = std::max(kept, r->mover.draft_w_kept_bytes());
            }
            (void)rad_dev_set(ranks_[0]->device);
            dw_capable_ = all && !ranks_.empty();
            dw_on_.store(dw_capable_ && std::atoi(e) == 1 ? 1 : 0, std::memory_order_relaxed);
            RAD_INFO("draft weight lend (lever Z0-W, RADIANCE_DRAFT_LEND_WEIGHTS=%s, fn4 draft_lend_w): %s; %s of the "
                     "drafter's query-pass weights a rank lent with its slab while depth 0 holds, recalled and copied "
                     "back before its head next runs; the context pass's %s stay",
                     e, dw_capable_ ? (dw_on_.load() ? "on" : "set up, off") : "not set up on every rank",
                     humanb(lent_bytes).c_str(), humanb(kept).c_str());
        }
    }
    fn4::draft_w_register(dw_capable_);
    fn4::note_sched(fn4::kDraftLendW, dw_on_.load(std::memory_order_relaxed));

    /* Lever LF (ds41-lf, fn4 place_lf): the lent slots' fill ranks by the long-memory decode heat. It can act
     * wherever every rank places dynamically (a heat engine and a mover that move). RADIANCE_PLACE_LF=1 starts
     * it on; unset or 0: off (today's fill). */
    {
        bool all = !ranks_.empty();
        for (auto& r : ranks_) all = all && r->heat.enabled();
        lf_capable_ = all;
        const char* e = getenv("RADIANCE_PLACE_LF");
        const int on = lf_capable_ && e && std::atoi(e) == 1 ? 1 : 0;
        lf_on_.store(on, std::memory_order_relaxed);
        for (auto& r : ranks_) r->mover.set_place_lf(on == 1);
        if (e && *e)
            RAD_INFO("lent-slot fill (lever LF, RADIANCE_PLACE_LF=%s, fn4 place_lf): %s; the long-memory decode heat "
                     "decays %.4f a step", e, !lf_capable_ ? "not available (a static plan)" : on ? "on" : "off",
                     lf_capable_ ? (double)heat_params_from_env().long_decay : 0.0);
        fn4::place_lf_register(lf_capable_);
        fn4::note_sched(fn4::kPlaceLf, on);
    }
    /* Levers SWL / L2 (ds41-swl, fn4 place_swap_lent / heat_min_gain_x100 / heat_hyst_x100): heat promotions into free
     * lent slots, and the heat guard. They can act wherever every rank places dynamically (lever LF's condition).
     * RADIANCE_PLACE_SWAP_LENT=1 starts SWL on; RADIANCE_HEAT_MIN_GAIN / _HYSTERESIS set the guard at start
     * (heat_params_from_env; the heat engine's start line shows it). Unset: today's, and nothing is logged. */
    {
        swl_capable_ = lf_capable_;
        const char* e = getenv("RADIANCE_PLACE_SWAP_LENT");
        const int on = swl_capable_ && e && std::atoi(e) == 1 ? 1 : 0;
        swl_on_.store(on, std::memory_order_relaxed);
        for (auto& r : ranks_) r->mover.set_swap_lent(on == 1);
        if (e && *e)
            RAD_INFO("heat promotions into free lent slots (lever SWL, RADIANCE_PLACE_SWAP_LENT=%s, fn4 place_swap_lent): %s",
                     e, !swl_capable_ ? "not available (a static plan)" : on ? "on" : "off");
        fn4::swl_register(swl_capable_);
        fn4::note_sched(fn4::kPlaceSwapLent, on);
        const HeatParams hp0 = heat_params_from_env();
        const bool h0 = !ranks_.empty() && ranks_[0]->heat.enabled();
        fn4::note_sched(fn4::kHeatMinGainX100, h0 ? (int)ranks_[0]->heat.min_gain_x100()
                                                  : (int)std::lround((double)hp0.min_gain * 100.0));
        fn4::note_sched(fn4::kHeatHystX100, h0 ? (int)ranks_[0]->heat.hysteresis_x100()
                                               : (int)std::lround((double)hp0.hysteresis * 100.0));
    }
    /* Lever SA / HB (ds41-sahb). */
    sahb_setup();

    /* Immediate recall: when a request needs more cache than is in hand, rank 0's cache calls this
     * from the scheduler between dispatches, with every rank thread parked. Each rank's slab is
     * drained to the affordable loan before the blocks are handed out, and the followers' marks
     * move at once (a tier restore on a follower uses the id rank 0 just chose). */
    /* lever KSL: a prompt that needs a lent slot takes it back from every rank's slab before anything is evicted
     * (KvramResidency::take_slot, from kvram_step with every rank thread parked) */
    if (kvram_lend_ && !kvram_.follow_mode())   /* VRAM audit 26.11. (track K): a follower takes no slot, so it never reclaims there */
        kvram_.set_reclaim([this](int64_t tokens) -> int {
            int st = RAD_OK;
            for (auto& r : ranks_) {
                if (rad_dev_set(r->device) < 0) { st = RAD_E_DEVICE; break; }
                st = r->mover.reclaim(Mover::kLendSlots, tokens, &r->heat);
                if (st < 0) break;
            }
            (void)rad_dev_set(ranks_[0]->device);
            return st;
        });
    if (lending_)
        ranks_[0]->kv.set_reclaim([this](int64_t tokens) -> int {
            int st = RAD_OK;
            for (auto& r : ranks_) {
                if (rad_dev_set(r->device) < 0) { st = RAD_E_DEVICE; break; }
                st = r->mover.reclaim(Mover::kLendKV, tokens, &r->heat);
                if (st < 0) break;
            }
            if (st >= 0)
                for (size_t i = 1; i < ranks_.size(); ++i) {
                    KVManager& f = ranks_[i]->kv;
                    if (tokens < f.loan_tokens()) (void)f.set_loan(tokens);
                }
            (void)rad_dev_set(ranks_[0]->device);
            return st;
        });

    /* What the core allocated, to compare with the card's usage; the difference is the driver's
     * context and code objects and any plugin's own hipMalloc. */
    {
        int64_t dev_bytes = 0, dev_count = 0;
        rad_dev_alloc_totals(RAD_MEM_DEVICE, &dev_bytes, &dev_count);
        int64_t pooled = 0;
        for (auto& r : ranks_)
            pooled += r->pools.weights().bytes() + r->pools.kv().bytes();
        RAD_INFO("device allocations: %lld totalling %s, of which %s is the two pools -- the rest "
                 "is the activation arena and the step staging. Anything on the card past this is "
                 "the driver or a kernel plugin's own hipMalloc, which this cannot see.",
                 (long long)dev_count, humanb(dev_bytes).c_str(), humanb(pooled).c_str());
    }

    RAD_TRY(step_state_init());
    /* The depth-0 context skip's ring (RADIANCE_DRAFT_CTXSKIP; engine_draft.cpp), reserved by the budget
     * beside the step staging. Nothing when unset. */
    RAD_TRY(ctxskip_setup());

    /* ---- the budget, checked against the card --------------------------------------------
     *
     * Everything is allocated now (pools, arena, step staging, grouped-GEMM weight tables), so the
     * card should have --gpu-headroom-mib plus what the budget kept for later.
     *
     * Too little means memory taken after the budget's reading (another process, a late driver
     * allocation). It comes out of the room a kernel's first launch needs for its code object and
     * scratch, and running out faults inside the HIP runtime.
     *
     * The warning tests the room (free less what is kept for later) against the engine's own
     * first-launch allowance (the flag's default), not free memory against the flag, which would
     * move both sides equally. A short card is warned with the flag value that fixes it.
     *
     * Too much means VRAM left unused, costly when experts do not fit; up to 256 MiB of slack
     * (MiB rounding, plugin workspaces) is silent. */
    const int64_t MiB = 1024 * 1024;
    const int64_t headroom = std::max<int64_t>(cfg_.gpu_headroom_mib, 0) * MiB;
    const int64_t allowance = Config{}.gpu_headroom_mib * MiB;
    /* lever CWR (tp8 loop D200): the queues' save areas the runtime made since the first core queue, moved before the check */
    rad::aql::cwsr_settle_sweep();
    vram_trace("settled (arena, KV, lanes' slabs placed)");
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& r = ranks_[ri];
        LogRank lr(r->index);
        RadDeviceProps props{};
        if (rad_dev_props(r->device, &props) < 0 || props.vram_bytes <= 0) continue;

        /* Both the headroom and the later allocations are still free here: serve() allocates
         * the step staging; the KV tiers' staging and a second lane are built on first use. */
        const int64_t late = late_step_bytes_ + late_lazy_bytes_ + (r->index == 0 ? pp_send_async_bytes() : 0) +
                             pp_recv_async_bytes() + pp_send_ash_bytes();
        const int64_t want = headroom + late;
        const int64_t got  = props.vram_free;
        const int64_t room = got - late;
        const std::string asked =
            late > 0 ? fmt("%s (the %s --gpu-headroom-mib and %s kept for the step staging and "
                           "for what is built on first use)", humanb(want).c_str(),
                           humanb(headroom).c_str(), humanb(late).c_str())
                     : fmt("%s --gpu-headroom-mib", humanb(want).c_str());
        if (room < allowance) {
            const int64_t raise_mib = (allowance - room + MiB - 1) / MiB;
            const int64_t need_head = std::max<int64_t>(cfg_.gpu_headroom_mib, 0) + raise_mib;
            const std::string fix = cfg_.gpu_memory_mib > 0
                ? fmt("Set --gpu-memory-mib to at most %lld: what is left here falls with it one "
                      "for one.",
                      (long long)(props.vram_bytes / MiB - need_head))
                : fmt("Set --gpu-headroom-mib to at least %lld: what is left here rises with it "
                      "one for one.", (long long)need_head);
            RAD_WARN("card %d settled at %s free against %s, which leaves %s for a kernel's first "
                     "launch to load its code object and size its scratch in -- under the %s this "
                     "engine allows for its own. %s %s",
                     r->device, humanb(got).c_str(), asked.c_str(),
                     humanb(std::max<int64_t>(room, 0)).c_str(), humanb(allowance).c_str(),
                     got < want
                         ? fmt("%s of the headroom was taken after the budget read the card, by "
                               "another process on it or an allocation the budget does not "
                               "count.", humanb(want - got).c_str()).c_str()
                         : "",
                     fix.c_str());
        } else if (got < want) {
            RAD_INFO("card %d settled at %s free against %s: %s of the headroom was taken after "
                     "the budget read the card, by another process on it or an allocation the "
                     "budget does not count, and %s is left for first launches",
                     r->device, humanb(got).c_str(), asked.c_str(), humanb(want - got).c_str(),
                     humanb(room).c_str());
        } else if (got > want + 256 * MiB) {
            /* Not a fault: neither pool could use more (e.g. a small dense model at its largest
             * context), reported on vram_budget.cpp's `unusable` line, or a re-split rank's
             * unusable remainder (the `kv: rank N ...` line). */
            const int64_t unclaimed_mib =
                (cfg_.vram_weights_mib + cfg_.vram_kv_mib) -
                (rank_cfg_[ri].vram_weights_mib + rank_cfg_[ri].vram_kv_mib);
            if (unclaimed_mib > 0)
                RAD_INFO("card %d settled at %s free against %s. The split accounted for it: %lld "
                         "MiB are what rank %d's weights could not use of what its KV pool did not "
                         "need, on the `kv: rank %d ...` line above, and the rest is the `unusable` "
                         "line of the VRAM budget.",
                         r->device, humanb(got).c_str(), asked.c_str(), (long long)unclaimed_mib,
                         r->index, r->index);
            else
                RAD_INFO("card %d settled at %s free against %s. The split accounted for it: "
                         "neither pool could address another byte, which is the `unusable` line of "
                         "the VRAM budget above.",
                         r->device, humanb(got).c_str(), asked.c_str());
        } else
            RAD_INFO("card %d settled at %s free, against %s",
                     r->device, humanb(got).c_str(), asked.c_str());
        /* tp8 loop F66 (lever KVP): what this card's KV pool gave back, beside the line above */
        const int64_t kt = ri < kvp_trim_.size() ? kvp_trim_[ri] : 0, kb = ri < kvp_back_.size() ? kvp_back_[ri] : 0;
        if (kt > 0 || kb > 0)
            RAD_INFO("card %d: the KV pool gave back %s before the carve for the %s placed beside the budget, and %s "
                     "past the agreed token count (RADIANCE_KV_PLACED=1); free above is after both",
                     r->device, humanb(kt).c_str(), humanb(ri < kvp_unseen_.size() ? kvp_unseen_[ri] : 0).c_str(),
                     humanb(kb).c_str());
    }
    return RAD_OK;
}

const Program& Engine::program() const { return ranks_[0]->program; }

/* ================================================================== dump */
/* --debug-graph (spec §16); see Engine::dump in engine.h. */
/* Lever SA / HB (ds41-sahb): what fn4 stage_short / stage_pick / place_hb can act on, said once.
 *   SA: every rank has a prefill stager and lever SA's place at the span's shared level (arena_sa_off), so a
 *       stage_short step can keep the ring there (Engine::arena_step).
 *   HB: every rank runs the dual heat (RADIANCE_HEAT_PREFILL_DECAY). RADIANCE_PLACE_HB_RANKS (a comma list of rank
 *       indices; unset or empty: every rank) names the ranks place_hb reserves on.
 * Every switch starts at 0: nothing changes until a request sets one. */
void Engine::sahb_setup() {
    bool sa = !ranks_.empty() && arena_span_rows_ > 0;
    for (auto& r : ranks_)
        sa = sa && r->stager.enabled() && r->arena_sa_off >= 0 && !r->arena_lent.empty() &&
             r->arena_lent_sa.size() == r->arena_lent.size();
    bool hb = !ranks_.empty() && heat_dual_;
    for (auto& r : ranks_) hb = hb && r->heat.enabled() && r->heat.dual();
    sa_capable_ = sa;
    hb_capable_ = hb;
    hb_mask_ = ~(uint64_t)0;
    std::string named = "every rank";
    if (const char* e = getenv("RADIANCE_PLACE_HB_RANKS"); e && *e) {
        hb_mask_ = 0;
        named.clear();
        for (const char* p = e; *p;) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) { ++p; continue; }
            if (v >= 0 && v < 64) {
                hb_mask_ |= (uint64_t)1 << v;
                named += fmt("%s%ld", named.empty() ? "rank " : ", ", v);
            }
            p = end;
        }
        if (!hb_mask_) named = "none (RADIANCE_PLACE_HB_RANKS names no rank)";
    }
    stage_short_.store(0, std::memory_order_relaxed);
    stage_pick_.store(0, std::memory_order_relaxed);
    place_hb_.store(0, std::memory_order_relaxed);
    for (auto& r : ranks_) {
        r->stager.set_short(false, 0);
        if (r->heat.enabled()) r->heat.set_hb_reserve(0);
    }
    fn4::sahb_register(sa, hb);
    fn4::note_sched(fn4::kStageShort, 0);
    fn4::note_sched(fn4::kStagePick, 0);
    fn4::note_sched(fn4::kPlaceHb, 0);
    /* Lever SP (ds41-int9, fn4 stage_full_min / stage_full_pick): a prefill stager on every rank; both start at 0
     * (today's full-plan rule). Said nowhere at start: GET "sp" carries "capable"; fn4 logs every change it applies. */
    bool sp = !ranks_.empty();
    for (auto& r : ranks_) sp = sp && r->stager.enabled();
    sp_capable_ = sp;
    stage_full_min_.store(0, std::memory_order_relaxed);
    stage_full_pick_.store(0, std::memory_order_relaxed);
    for (auto& r : ranks_) r->stager.set_full(false, 0, false);
    fn4::sp_register(sp);
    fn4::note_sched(fn4::kStageFullMin, 0);
    fn4::note_sched(fn4::kStageFullPick, 0);
    const Rank& r0 = *ranks_[0];
    int64_t span_lent = 0, span_lent_sa = 0;
    for (size_t k = 1; k < arena_rows_.size() && k < r0.arena_lent.size() && k < r0.arena_lent_sa.size(); ++k)
        if (arena_rows_[k] == arena_span_rows_) { span_lent = r0.arena_lent[k]; span_lent_sa = r0.arena_lent_sa[k]; }
    RAD_INFO("lever SA / HB (ds41-sahb) set up, off: stage_short %s; place_hb %s",
             sa ? fmt("can arm the prefill stager for a step of %lld .. %lld tokens at the span's shared level (its ring "
                      "%s at %s of the arena; such a step's loan %s instead of %s)",
                      (long long)r0.stager.min_rows(), (long long)arena_span_rows_,
                      humanb(r0.stager.ring_bytes()).c_str(), humanb(r0.arena_sa_off).c_str(),
                      humanb(span_lent_sa).c_str(), humanb(span_lent).c_str()).c_str()
                : "not available (no prefill stager or no span's shared level on every rank)",
             hb ? fmt("can reserve on %s (long prefill heat decay %.2f)", named.c_str(),
                      (double)heat_params_from_env().hb_decay).c_str()
                : "not available (no dual heat on every rank)");
}

int Engine::dump() {
    Program& p = ranks_[0]->program;
    fputs(dump_graph_str(p, nullptr).c_str(), stdout);
    if (cfg_.debug_selection) fputs(rad_tools_registry().selection_table().c_str(), stdout);
    /* The exit code reports device holes by declare()'s rule (Program::device_holes). */
    for (auto& r : ranks_)
        if (!r->program.device_holes(device_is_host()).empty()) return RAD_E_NOKERNEL;
    return RAD_OK;
}

/* ================================================================== 6c. the vocabulary */

/* The vocabulary comes from the model source: the container's vocab section, a GGUF header, or
 * tokenizer.json beside a checkpoint. A missing one is refused here rather than at the first
 * request (spec §4.2, §12). */
int Engine::load_vocab() {
    VocabBuild vb;
    if (file_) {
        VocabSection vs = file_->vocab();
        if (!vs) {
            RAD_ERR("%s carries no vocabulary section. A safetensors checkpoint has none of its "
                    "own, so rad-convert needs --tokenizer tokenizer.json.", cfg_.model.c_str());
            return RAD_E_FORMAT;
        }
        RAD_TRY(vocab_deserialize(file_->base(), (uint64_t)file_->size(), vs.h, vb));
    } else if (meta_textless(rad_meta_gets(&meta_, "radiance.text", nullptr))) {
        vocab_textless(vb);
    } else if (ckpt_->is_gguf()) {
        /* GGUF names its pre-tokeniser; the chain is reconstructed from the name or refused (a
         * container converted with --tokenizer bakes in the declared one). */
        RAD_TRY(vocab_from_gguf(ckpt_->gguf(), vb));
    } else {
        /* With tokenizer_config.json and chat_template.jinja: beside config.json in a model
         * repository, in a diffusers pipeline's processor/ or tokenizer/ folder. */
        const std::string tj = ckpt_->tok_dir() + "/tokenizer.json";
        if (parse_tokenizer_json(tj.c_str(), vb) < 0) {
            RAD_ERR("%s: no readable tokenizer.json in %s", cfg_.model.c_str(),
                    ckpt_->tok_dir().c_str());
            return RAD_E_FORMAT;
        }
    }

    /* The operator's template replaces the container's before anything reads it, so the chat
     * endpoint and the derived reply format agree. An unreadable or empty file is refused rather
     * than silently falling back. */
    if (!cfg_.override_chat_template.empty()) {
        std::ifstream f(cfg_.override_chat_template);
        if (!f) {
            RAD_ERR("--override-chat-template %s: cannot read the file",
                    cfg_.override_chat_template.c_str());
            return RAD_E_IO;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string t = ss.str();
        /* Strip trailing newlines, as for a checkpoint's chat_template.jinja, so the same file
         * renders the same prompt either way. */
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        if (t.find_first_not_of(" \t\r\n") == std::string::npos) {
            RAD_ERR("--override-chat-template %s: the file is empty",
                    cfg_.override_chat_template.c_str());
            return RAD_E_INVAL;
        }
        RAD_INFO("chat: template from %s (%zu bytes), in place of the container's%s",
                 cfg_.override_chat_template.c_str(), t.size(),
                 vb.chat_template.empty() ? ", which carries none" : "");
        vb.chat_template = std::move(t);
    }

    /* The checkpoint's end-of-generation ids, flattened from generation_config.json into metadata
     * as a space-separated list or one id. */
    if (const char* ids = rad_meta_gets(&meta_, "generation.eos_token_id", nullptr)) {
        const char* q = ids;
        while (*q) {
            char* end = nullptr;
            const long v = std::strtol(q, &end, 10);
            if (end == q) break;
            if (v >= 0 && v <= INT32_MAX) vb.eos_ids.push_back((int32_t)v);
            q = end;
        }
    }

    auto v = std::make_shared<Vocab>();
    RAD_TRY(v->load(std::move(vb)));
    vocab_ = v;
    if (file_ && file_->aux_vocab()) {
        VocabBuild ab;
        RAD_TRY(vocab_deserialize(file_->base(), (uint64_t)file_->size(), file_->aux_vocab().h, ab));
        auto av = std::make_shared<Vocab>();
        RAD_TRY(av->load(std::move(ab)));
        aux_vocab_ = av;
        RAD_INFO("vocab: a second vocabulary of %d tokens", aux_vocab_->n_tokens());
    }

    auto view = std::make_unique<TokenView>();
    RAD_TRY(view->init(vocab_));
    vocab_view_ = std::move(view);

    RAD_INFO("vocab: %d tokens, bos=%d eos=%d%s", vocab_->n_tokens(), vocab_->bos(), vocab_->eos(),
             vocab_->chat_template().empty() ? ", no chat template" : "");

    /* Build the grammar engine's vocabulary index now rather than on the first grammar request
     * (nearly every tool-calling request has one), so admission pays only for its own grammar. */
    GbnfVocabInfo gi;
    const int gs = gbnf_prepare_vocab(vocab_view_.get(), &gi);
    if (gs < 0) {
        RAD_ERR("gbnf: the vocabulary index could not be built: %s", rad_strerror(gs));
        return gs;
    }
    RAD_INFO("gbnf: vocabulary index built in %.0f ms, %s", gi.build_ms,
             humanb((int64_t)gi.bytes).c_str());
    return RAD_OK;
}


/* ================================================================== KVRAM (core/kvram) */
int Engine::kvram_configure() {
    /* Every kernel library that can read a host-backed group learns its layers: the slot pool's base a RAD_KV operand
     * resolves to, the residency map and the mirror rows (rad_kernel_kv_host_rows). A run whose libraries cannot is
     * refused: a reader that took a block id as a slot would read another block's bytes. */
    using HostRowsFn = int (*)(const void*, const int32_t*, const void*, int64_t, int64_t);
    std::vector<std::pair<std::string, HostRowsFn>> libs;
    for (const Plugin& p : rad_tools_registry().plugins()) {
        if (p.kind != RAD_PLUGIN_KERNEL || !p.handle) continue;
        if (auto f = reinterpret_cast<HostRowsFn>(dlsym(p.handle, "rad_kernel_kv_host_rows"))) libs.emplace_back(p.name, f);
    }
    if (libs.empty()) {
        RAD_ERR("kvram: no loaded kernel library reads host-backed KV groups (rad_kernel_kv_host_rows): RADIANCE_KVRAM=1 "
                "needs one (libr4d on a card, libref on the host)");
        return RAD_E_UNSUPPORTED;
    }
    /* Every library that could serve a KV reader or writer in this run's domain must honour the map: a row of one that
     * does not would read a block id as a slot (another block's bytes). */
    {
        const int dom = device_is_host() ? RAD_DOMAIN_HOST : RAD_DOMAIN_DEVICE;
        static const char* kOps[] = { "attn_sparse_sink", "attn_sparse_sink_rope_roundtrip", "attn_sparse_sink_dqr",
                                      "attn_sparse_sink_unpacked", "attn_sparse_sink_rope_roundtrip_unpacked",
                                      "attn_sparse_sink_gathered", "attn_sparse_sink_rope_roundtrip_gathered", "latent_gather",
                                      "latent_unpack", "entry_store", "kv_store", "attn_paged", "attn_paged_sink",
                                      "attn_paged_anchor_window", "attn_paged_tree" };
        for (const char* op : kOps) {
            const std::vector<const KernelRow*>* rows = rad_tools_registry().rows_for(op);
            if (!rows) continue;
            for (const KernelRow* r : *rows) {
                if (!r || !r->info || !(r->info->domain & dom)) continue;
                bool hooked = false;
                for (auto& l : libs) hooked = hooked || l.first == r->plugin;
                if (!hooked) {
                    RAD_ERR("kvram: kernel library '%s' serves '%s' (row %s) and cannot read host-backed KV groups "
                            "(no rad_kernel_kv_host_rows): leave it out of --kernels / RADIANCE_HOME, or KVRAM off",
                            r->plugin.c_str(), op, r->info->name ? r->info->name : "?");
                    return RAD_E_UNSUPPORTED;
                }
            }
        }
    }
    int64_t layers = 0, host = 0;
    std::string names;
    for (auto& [name, f] : libs) {
        names += (names.empty() ? "" : ", ") + name;
        if (f(nullptr, nullptr, nullptr, 0, 0) != 0) return RAD_E_STATE;
        for (auto& r : ranks_)
            for (const KVGroupPlan& p : r->kv.plans()) {
                if (!p.kvram() || !p.hb_host || !p.hb_res || !p.base) continue;
                for (int64_t l = 0; l < p.n_layers; ++l)
                    if (f((const char*)p.base + l * p.layer_stride(), p.hb_res, p.hb_host + l * p.hb_host_stride, p.n_blocks,
                          p.layer_bytes_per_block()) != 0) {
                        RAD_ERR("kvram: kernel library '%s' refused KV group '%s' layer %lld on rank %d (its table is full?)",
                                name.c_str(), p.name.c_str(), (long long)l, r->index);
                        return RAD_E_STATE;
                    }
            }
    }
    for (auto& r : ranks_)
        for (const KVGroupPlan& p : r->kv.plans())
            if (p.kvram()) {
                layers += p.n_layers;
                host += p.hb_host_bytes;
            }
    /* the residency plan: rank 0's tables are every rank's and both nodes'; the follower takes the leader's lists */
    const KvramKnobs& k = kvram_knobs();
    /* lever KSL: a pipeline node lends no KV (the loan setup below), so the slot cache's loan is one process's only -- unless
     * RADIANCE_KVRAM_LEND_PAIR=1 (VRAM audit 26.11., track K): then the leader plans in lend mode and the follower follows its
     * records (FOLLOW mode), each node lending its own ranks' free top slots */
    const bool lend = k.lend && (!pp_on() || k.lend_pair);
    if (k.lend && pp_on() && !k.lend_pair)
        RAD_WARN("RADIANCE_KVRAM_LEND=1 ignored: a pipeline node lends no KV to its expert slab (tp8 loop D138 lever KSL is "
                 "one process's; RADIANCE_KVRAM_LEND_PAIR=1 on both nodes lends the slot cache on a pipeline, VRAM audit 26.11.)");
    if (k.lend_pair && !k.lend)
        RAD_WARN("RADIANCE_KVRAM_LEND_PAIR=1 ignored: it needs RADIANCE_KVRAM_LEND=1 (lever KSL) on both nodes");
    if (!pp_follower()) kvram_.configure(ranks_[0]->kv, lend);
    else if (lend) kvram_.configure(ranks_[0]->kv, true, /*follow=*/true);
    RAD_INFO("kvram: %lld host-backed layer stripes over %zu rank(s), %s of pinned host mirror (%s a rank), read by %s; "
             "slot share %d %%%s, tail batches of %lld blocks, decode promotions %s%s%s",
             (long long)layers, ranks_.size(), humanb(host).c_str(), humanb(ranks_.empty() ? 0 : host / (int64_t)ranks_.size()).c_str(),
             names.c_str(), k.slot_pct, k.slot_tokens > 0 ? fmt(" (slot tokens %lld given)", (long long)k.slot_tokens).c_str() : "",
             (long long)k.tail_blocks,
             k.psr ? "off (lever PSR, RADIANCE_KVRAM_PSR=1: the slot cache serves prompt steps only, decode rows read the rest in "
                     "place)" : (humanb(k.dec_bytes) + " a step").c_str(),
             k.verify_every > 0 ? fmt(", verify every %lld steps", (long long)k.verify_every).c_str() : "",
             k.test_mut ? fmt(", TEST MUTATION %d", k.test_mut).c_str() : "");
    /* lever PSG (dev1129 KVS round 2): the step-composition guard's start line, or why it is off */
    if (k.psr_guard && kvram_psg_tokens() > 0)
        RAD_INFO("kvram: lever PSG (RADIANCE_KVRAM_PSR_GUARD=1): a step's prompt sequences' histories stay inside the latent slot cache, "
                 "%lld tokens (rounded up to %lld-token blocks, one block more a sequence), unless the step has one prompt sequence: "
                 "a prompt row past it waits a step, a lent prompt piece past it goes back to its inbox (composition only)",
                 (long long)kvram_psg_tokens(), (long long)kvram_psg_block());
    else if (k.psr_guard && !pp_follower())   /* a follower plans nothing: the switch is the leader's there (silent) */
        RAD_WARN("RADIANCE_KVRAM_PSR_GUARD=1 ignored%s: lever PSG guards lever PSR's planner (RADIANCE_KVRAM_PSR=1 on the planning node)",
                 !k.psr ? " (RADIANCE_KVRAM_PSR is not 1)" : "");
    return RAD_OK;
}


}  /* namespace rad */
