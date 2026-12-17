/* aql.cpp -- the AQL device backend: every stream is an HSA queue the engine owns, and every
 * kernel, copy, fill and fence on it is an AQL packet written here.
 *
 * Why own packets: hipLaunchKernel costs 0.5-1.3 us of host time per dispatch versus 6 ns to
 * write the packet, and HIP fences every kernel at system scope, which costs ~0.5 us of device
 * time between dependent kernels that an agent-scope fence does not. At ~1600 dispatches per rank
 * per decode step both add up to milliseconds. HIP also retires a Command object per launch on its
 * own thread, most of a core under load.
 *
 * What stays with HIP: allocation, device properties, peer access, IPC, elastic memory, and
 * compiling and registering kernels. A kernel library is built by hipcc and calls hipLaunchKernel
 * as usual; this file defines hipLaunchKernel in the executable, so the dynamic linker binds every
 * plugin's reference here ahead of the HIP runtime, and it records __hipRegisterFatBinary and
 * __hipRegisterFunction so a host stub maps to its code object. A launch onto a stream this
 * backend did not create is forwarded to HIP unchanged.
 *
 * Fences: kernels on one queue see each other's writes through the L2 with an agent-scope fence.
 * System scope is needed only for memory the L2 does not see:
 *   - the kernel argument ring is written by the host: into VRAM through the BAR when the BAR
 *     spans the card's memory, into pinned host memory otherwise. The L2 caches neither without
 *     an invalidation. A slot is rewritten one lap after it was last read, so a system-scope
 *     acquire is placed at least once per half lap; without it every kernel after the first lap
 *     reads its predecessor's arguments. Slots are 1 KiB so no argument fetch shares a cache line
 *     with the next slot. No fence makes a write through the BAR arrive: fn4 aql_hdp 1 flushes the
 *     card's host data path in front of every doorbell (host_writes_out; upstream 8f2e511f);
 *   - host-written memory: the first dispatch after the host waits on any queue takes a
 *     system-scope acquire, since host writes for the next step follow such a wait;
 *   - copies touching host or peer memory carry the scope themselves, as do the barrier packets
 *     that implement events and synchronisation.
 */
#include "../runtime/fn4_switch.h"   /* fn4 aql_acq */
#include "device.h"
#include "xp_pieces.h"   /* Qwen lane L2 lever KVX-T: a prefetch list's copy section */

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP

/* The standard headers first: HIP's defines __noinline__, which <format> (reached through
 * <chrono>) uses as an attribute name. */
#include <dirent.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/kfd_ioctl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "aql.h"
#include "directio.h"
#include "rad_format.h"
#include "../rad_internal.h"

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>


namespace rad {

int aql_vmem_device_of(const void* addr, int* dev);

namespace {
void stamp_hold(hsa_signal_t h, bool on);
/* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE): the issuing side's hooks for aql::dispatch, defined with the stamps. */
bool         live_on(int ord);
hsa_signal_t live_sig_take();
void         live_sig_spare(hsa_signal_t h);
void         live_note(hsa_signal_t h, bool own, uint32_t queue, uint64_t kernel, bool ordered, bool chained,
                       uint64_t issue_ns);
void         live_miss();
uint64_t     live_sys_ns();
/* qwen-mem profiling kit GO22 (RADIANCE_HOST_TL=1): the host timeline's point events, defined with the stamps */
bool         htl_on();
void         htl_note(int kind, int a, int b, int64_t c);
}

namespace aql {
namespace {

constexpr uint64_t kStreamMagic = 0x5241442d41514c53ull;   /* "RAD-AQLS" */
constexpr uint64_t kEventMagic  = 0x5241442d41514c45ull;   /* "RAD-AQLE" */
constexpr uint64_t kTapeMagic   = 0x5241442d41514c54ull;   /* "RAD-AQLT" */
constexpr uint32_t kQueuePackets = 4096;
constexpr uint32_t kKargSlot     = 1024;
constexpr uint32_t kKargMax      = kKargSlot - 256;
constexpr int      kMaxDevices   = 64;
constexpr size_t   kBounceBytes  = 8u << 20;

/* ------------------------------------------------------------------ the HIP entry points */

struct Real {
    hipError_t (*launch)(const void*, dim3, dim3, void**, size_t, hipStream_t) = nullptr;
    hipError_t (*memcpy2d)(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind,
                           hipStream_t) = nullptr;
    hipError_t (*memcpy)(void*, const void*, size_t, hipMemcpyKind, hipStream_t) = nullptr;
    hipError_t (*memset)(void*, int, size_t, hipStream_t) = nullptr;
    hipError_t (*memset_sync)(void*, int, size_t) = nullptr;
    hipError_t (*sync)(hipStream_t) = nullptr;
    hipError_t (*last)(void) = nullptr;
    hipError_t (*peek)(void) = nullptr;
    hipError_t (*ev_record)(hipEvent_t, hipStream_t) = nullptr;
    hipError_t (*wait_ev)(hipStream_t, hipEvent_t, unsigned) = nullptr;
    void** (*reg_fat)(const void*) = nullptr;
    void (*reg_fn)(void**, const void*, char*, const char*, unsigned, void*, void*, void*, void*,
                   int*) = nullptr;
    void (*unreg_fat)(void**) = nullptr;
};

template <typename F> void bind(F*& f, const char* name) {
    if (!f) f = reinterpret_cast<F*>(dlsym(RTLD_NEXT, name));
}

Real& real() {
    static Real* r = [] {
        Real* x = new Real();
        bind(x->launch, "hipLaunchKernel");
        bind(x->memcpy2d, "hipMemcpy2DAsync");
        bind(x->memcpy, "hipMemcpyAsync");
        bind(x->memset, "hipMemsetAsync");
        bind(x->memset_sync, "hipMemset");
        bind(x->sync, "hipStreamSynchronize");
        bind(x->last, "hipGetLastError");
        bind(x->peek, "hipPeekAtLastError");
        bind(x->ev_record, "hipEventRecord");
        bind(x->wait_ev, "hipStreamWaitEvent");
        bind(x->reg_fat, "__hipRegisterFatBinary");
        bind(x->reg_fn, "__hipRegisterFunction");
        bind(x->unreg_fat, "__hipUnregisterFatBinary");
        return x;
    }();
    return *r;
}

/* HIP's per-thread last-error slot. Every HIP call overwrites it, success included, and a
 * plugin's `launch; if (hipGetLastError())` relies on that: an earlier call's error must not be
 * reported against the launch. An entry point handled here records its result and marks itself
 * as the thread's latest call; hipGetLastError answers from it while the mark stands. */
thread_local hipError_t t_err = hipSuccess;
thread_local bool       t_ours = false;

inline hipError_t ret(hipError_t e) { t_err = e; t_ours = true; return e; }
thread_local uint8_t    t_next_fence = 0;

/* Whether any work was forwarded to a HIP stream (a stream this backend does not own). Until
 * then HIP's default stream is empty and synchronising it is answered here; asking HIP would
 * make it create the stream's queue first. */
std::atomic<bool> g_hip_streams_used{false};

/* ------------------------------------------------------------------ kernels */

struct KernelRec {
    uint64_t    object = 0;
    uint32_t    kernarg_size = 0;
    uint32_t    group_size = 0;
    uint32_t    private_size = 0;
    uint16_t    n_explicit = 0;
    std::vector<uint32_t> ex_off, ex_size;
    int32_t     hid[16];                      /* offset of each Hidden kind, or -1 */
    uint8_t     hid_size[16];
    std::string name;
    /* A chained form (RadKernelChainFn): its name carries "r4dchain". Only such a kernel gets a
     * chain record and may lose its barrier bit; a row's other kernels keep the bit. */
    bool        chained = false;
    /* Lever IKA (RADIANCE_AQL_IKA=1): the kernel acquires and releases at agent scope ITSELF (libr4d R4D_IKA(): an agent
     * acquire fence at entry, an agent release fence at every exit), so a played packet may drop the packet processor's
     * acquire (when no line it reads can be stale in a scalar cache: Ctx::haz_mark) and its release. Set from the list
     * the kernel's own library exports (r4d_ika_kernels), never guessed from a name alone. */
    bool        ika = false;
    /* Lever IKA form B (Qwen loop round 8; libr4d r4d_ika.h, r4d_ika_protocol() == 2): the kernel fences itself only when its
     * hidden_global_offset_z reads non-zero; this is that argument's offset in the kernel's arguments (the tape's copy of a
     * played dispatch gets 1 there, tape_note_dispatch), or -1 for a protocol-1 library (fences in every dispatch). */
    int32_t     ika_flag = -1;
};

struct ModuleImage {
    const void* co = nullptr;
    size_t      size = 0;
    std::string err;
    std::unordered_map<std::string, KernelMeta> meta;
    bool        parsed = false;
};

struct Module {
    const void* bundle = nullptr;
    std::mutex  mu;
    std::unordered_map<std::string, ModuleImage> image;   /* by isa */
    hsa_executable_t exec[kMaxDevices] = {};
    bool        loaded[kMaxDevices] = {};
    std::string load_err[kMaxDevices];
};

struct Func {
    Module*     mod = nullptr;
    std::string name;
    std::atomic<KernelRec*> rec[kMaxDevices];
    std::string err[kMaxDevices];
    Func() { for (auto& r : rec) r.store(nullptr, std::memory_order_relaxed); }
};

struct Registry {
    std::mutex mu;
    std::unordered_map<void**, Module*> by_handle;
    std::unordered_map<const void*, Func*> by_stub;
    /* Registrations in order, so one dlopen's fat binaries form a contiguous run the plugin
     * loader can check against the card (a_code_runs). */
    std::vector<Module*> order;
};

Registry& reg() {
    static Registry* r = new Registry();   /* never destroyed: unregistration runs from atexit */
    return *r;
}

/* ------------------------------------------------------------------ devices */

struct Dev {
    hsa_agent_t agent{};
    std::string isa;                    /* the agent's name, "gfx1201": for messages */
    std::vector<std::string> isas;      /* the targets it accepts, preferred first; see agent_isas */
    hsa_amd_memory_pool_t vram{};
    bool        has_vram = false;
    uint32_t    kfd_id = 0;             /* the driver's gpu_id: its sysfs and ioctls name it so */
    bool        host_kargs = false;     /* no large BAR: the argument ring lives in host memory */
    /* The card's host data path flush register (HSA_AMD_AGENT_INFO_HDP_FLUSH), where the host
     * writes arguments into VRAM; see host_writes_out (tp8 loop U1, upstream 8f2e511f). */
    volatile uint32_t* hdp_flush = nullptr;
};

struct Global {
    bool ok = false;
    std::string why;
    hsa_agent_t cpu{};
    hsa_amd_memory_pool_t host_fine{};
    bool has_host_fine = false;
    std::vector<Dev> dev;                     /* by HIP ordinal */
    uint64_t ts_freq = 1;
    /* Bumped whenever the host has waited on a queue: the next dispatch on every queue takes a
     * system-scope acquire, because what the host writes for the next step follows such a wait. */
    std::atomic<uint64_t> host_epoch{1};
    std::mutex streams_mu;
    std::vector<struct Stream*> streams;
    /* Host waits; see "host waits". */
    int kfd = -1;                             /* the driver, for its event waits */
    hsa_signal_t fault{0};                    /* fired by a queue fault, to end every wait */
    std::atomic<bool> faulted{false};
};

Global& G() {
    static Global* g = new Global();
    return *g;
}

/* Set by aql_force_host_kargs before the backend starts. */
std::atomic<bool> g_force_host_kargs{false};

std::string agent_isa(hsa_agent_t a) {
    char name[64] = {0};
    hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
    return name;
}

hsa_status_t collect_isa(hsa_isa_t isa, void* data) {
    uint32_t len = 0;
    if (hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME_LENGTH, &len) != HSA_STATUS_SUCCESS || len == 0 ||
        len > 256)
        return HSA_STATUS_SUCCESS;
    std::vector<char> name((size_t)len + 1, '\0');
    if (hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME, name.data()) == HSA_STATUS_SUCCESS)
        static_cast<std::vector<std::string>*>(data)->emplace_back(name.data());
    return HSA_STATUS_SUCCESS;
}

/* The code-object targets an agent runs, in the runtime's order of preference: its own processor,
 * then its family's generic target, each with the agent's modes (an R9700: "gfx1201", then
 * "gfx12-generic"). Asking the runtime instead of keeping a family table means newer cards need
 * no edit here. */
std::vector<std::string> agent_isas(hsa_agent_t a) {
    std::vector<std::string> v;
    hsa_agent_iterate_isas(a, collect_isa, &v);
    if (v.empty()) v.push_back("amdgcn-amd-amdhsa--" + agent_isa(a));
    return v;
}

/* The driver's topology node of card `gpu_id`, -1 when no node names it. */
int topo_node(uint32_t gpu_id) {
    for (int n = 0; n < 256; ++n) {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/gpu_id", n);
        FILE* f = std::fopen(path, "r");
        if (!f) { if (n > 0) break; continue; }
        unsigned id = 0;
        const bool got = std::fscanf(f, "%u", &id) == 1;
        std::fclose(f);
        if (got && id == gpu_id) return n;
    }
    return -1;
}

/* Whether the CPU can write the card's VRAM: 1 yes, 0 no, -1 unknown. The driver maps VRAM for
 * the CPU only when the PCI BAR spans all of it. With a smaller BAR (Resizable BAR off or
 * unsupported) the topology reports a private frame buffer heap and the runtime maps every VRAM
 * allocation PROT_NONE, so argument rings go to host memory instead (init_devices). The heap type
 * is what the runtime itself decides from. */
int vram_host_writable(uint32_t gpu_id) {
    constexpr unsigned long long kHeapFbPrivate = 2;    /* HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE */
    const int n = gpu_id ? topo_node(gpu_id) : -1;
    if (n < 0) return -1;
    int banks = 0;
    bool priv = false;
    for (int b = 0; b < 64; ++b, ++banks) {
        char path[128];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/mem_banks/%d/properties",
                      n, b);
        FILE* f = std::fopen(path, "r");
        if (!f) break;
        char key[128];
        unsigned long long v = 0;
        while (std::fscanf(f, "%127s %llu", key, &v) == 2)
            if (!std::strcmp(key, "heap_type") && v == kHeapFbPrivate) priv = true;
        std::fclose(f);
    }
    return banks == 0 ? -1 : priv ? 0 : 1;
}

hsa_status_t collect_gpu(hsa_agent_t a, void* data) {
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    auto* v = static_cast<std::vector<hsa_agent_t>*>(data);
    if (t == HSA_DEVICE_TYPE_GPU) v->push_back(a);
    else if (t == HSA_DEVICE_TYPE_CPU && !G().cpu.handle) G().cpu = a;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t find_vram(hsa_amd_memory_pool_t p, void* data) {
    hsa_amd_segment_t seg;
    uint32_t flags = 0;
    bool alloc = false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    Dev* d = static_cast<Dev*>(data);
    if (alloc && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !d->has_vram) {
        d->vram = p;
        d->has_vram = true;
    }
    return HSA_STATUS_SUCCESS;
}

hsa_status_t find_host_fine(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg;
    uint32_t flags = 0;
    bool alloc = false;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
    if (alloc && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !G().has_host_fine) {
        G().host_fine = p;
        G().has_host_fine = true;
    }
    return HSA_STATUS_SUCCESS;
}

/* Whether a wait on the signal can block: the packet that completes it posts an event and raises
 * an interrupt. */
bool interrupts(hsa_signal_t s) {
    return s.handle && reinterpret_cast<const amd_signal_t*>(s.handle)->event_mailbox_ptr != 0;
}

hsa_status_t on_system_event(const hsa_amd_event_t* e, void*);   /* the memory-fault report */

/* HIP's ordinals and HSA's agents are matched by PCI address rather than by position: the CPU's
 * integrated graphics is an HSA agent too, and HIP's visible-device mask can hide any of them. */
bool init_devices() {
    Global& g = G();
    if (hsa_init() != HSA_STATUS_SUCCESS) { g.why = "hsa_init failed"; return false; }
    g.kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (g.kfd < 0) { g.why = fmt("/dev/kfd could not be opened: %s", std::strerror(errno)); return false; }
    if (hsa_signal_create(0, 0, nullptr, &g.fault) != HSA_STATUS_SUCCESS || !interrupts(g.fault)) {
        g.why = "the runtime makes no interrupt signals, and every host wait blocks on one";
        return false;
    }
    std::vector<hsa_agent_t> gpus;
    hsa_iterate_agents(collect_gpu, &gpus);
    if (!g.cpu.handle) { g.why = "no CPU agent"; return false; }
    hsa_amd_agent_iterate_memory_pools(g.cpu, find_host_fine, nullptr);
    if (!g.has_host_fine) { g.why = "no fine-grained host memory pool"; return false; }
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &g.ts_freq);
    if (!g.ts_freq) g.ts_freq = 1;

    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) { g.why = "no HIP devices"; return false; }
    if (n > kMaxDevices) { g.why = "more devices than the backend tracks"; return false; }
    g.dev.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        char bus[64] = {0};
        unsigned dom = 0, b = 0, d = 0, f = 0;
        if (hipDeviceGetPCIBusId(bus, (int)sizeof bus, i) != hipSuccess ||
            std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
            g.why = fmt("could not read the PCI address of HIP device %d", i);
            return false;
        }
        const uint32_t want = (b << 8) | (d << 3) | f;
        bool found = false;
        for (hsa_agent_t a : gpus) {
            uint32_t bdf = 0, adom = 0;
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
            hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &adom);
            if (bdf == want && adom == dom) {
                g.dev[(size_t)i].agent = a;
                g.dev[(size_t)i].isa = agent_isa(a);
                g.dev[(size_t)i].isas = agent_isas(a);
                hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DRIVER_UID,
                                   &g.dev[(size_t)i].kfd_id);
                hsa_amd_agent_iterate_memory_pools(a, find_vram, &g.dev[(size_t)i]);
                found = true;
                break;
            }
        }
        if (!found || !g.dev[(size_t)i].has_vram) {
            g.why = fmt("HIP device %d (%s) has no matching HSA agent with a VRAM pool", i, bus);
            return false;
        }
        /* The host writes every dispatch's arguments (a_stream_create), in VRAM when the BAR
         * spans it. A smaller BAR makes the runtime map VRAM for the CPU PROT_NONE, which would
         * fault at the first launch; the ring goes to pinned host memory instead, as HIP's own
         * launches do, at the cost of the card reading each dispatch's arguments over the link. */
        if (vram_host_writable(g.dev[(size_t)i].kfd_id) == 0) {
            g.dev[(size_t)i].host_kargs = true;
            RAD_WARN("device: card %d (%s) has a PCI BAR smaller than its VRAM (Resizable BAR "
                     "off, or the slot's window too small), so kernel arguments stay in pinned host "
                     "memory and every dispatch reads them across the link, which costs launch "
                     "rate. Above 4G Decoding and Resizable BAR in the firmware setup remove the "
                     "difference where the slot allows it",
                     i, bus);
        }
        if (g_force_host_kargs.load(std::memory_order_acquire) && !g.dev[(size_t)i].host_kargs) {
            g.dev[(size_t)i].host_kargs = true;
            RAD_INFO("device: card %d (%s) keeps kernel arguments in pinned host memory, as a "
                     "test asked", i, bus);
        }
        /* tp8 loop U1 (upstream 8f2e511f): the register fn4 aql_hdp 1 stores to in front of a
         * doorbell. Read for every card whose arguments are VRAM; used only while the switch is 1. */
        if (!g.dev[(size_t)i].host_kargs) {
            hsa_amd_hdp_flush_t hdp{};
            if (hsa_agent_get_info(g.dev[(size_t)i].agent,
                                   (hsa_agent_info_t)HSA_AMD_AGENT_INFO_HDP_FLUSH,
                                   &hdp) == HSA_STATUS_SUCCESS)
                g.dev[(size_t)i].hdp_flush = hdp.HDP_MEM_FLUSH_CNTL;
            if (!g.dev[(size_t)i].hdp_flush)
                RAD_INFO("device: card %d (%s) gives no host data path flush register, so fn4 "
                         "aql_hdp 1 flushes nothing there (tp8 loop U1)", i, bus);
        }
    }
    /* Without the handler a fault falls back to the runtime's own handling, which the
     * memory-fault report below replaces; warn at startup. */
    if (hsa_amd_register_system_event_handler(on_system_event, nullptr) != HSA_STATUS_SUCCESS)
        RAD_WARN("device: the runtime refused the memory-fault report's handler; a GPU memory "
                 "fault will not be reported, and may hang the server instead of ending it");
    return true;
}

/* ------------------------------------------------------------------ code object loading */

const KernelMeta* module_meta(Module* m, const std::vector<std::string>& isas,
                              const ModuleImage** img, const std::string& sym, std::string* why) {
    /* Keyed by the card's preferred target with its modes, which is what decides the choice. */
    ModuleImage& im = m->image[isas.front()];
    if (!im.parsed) {
        im.parsed = true;
        if (!bundle_code_object(m->bundle, isas, &im.co, &im.size, &im.err)) return nullptr;
        std::vector<KernelMeta> ks;
        if (!code_object_kernels(im.co, im.size, &ks, &im.err)) { im.co = nullptr; return nullptr; }
        for (KernelMeta& k : ks) im.meta.emplace(k.symbol, std::move(k));
    }
    *img = &im;
    if (!im.co) { *why = im.err; return nullptr; }
    auto it = im.meta.find(sym);
    if (it == im.meta.end()) { *why = "the code object has no metadata for " + sym; return nullptr; }
    return &it->second;
}

bool module_load(Module* m, int ord, const ModuleImage& im, std::string* why) {
    if (m->loaded[ord]) {
        if (!m->load_err[ord].empty()) { *why = m->load_err[ord]; return false; }
        return true;
    }
    m->loaded[ord] = true;
    const Dev& d = G().dev[(size_t)ord];
    hsa_code_object_reader_t rd;
    hsa_executable_t ex;
    if (hsa_code_object_reader_create_from_memory(im.co, im.size, &rd) != HSA_STATUS_SUCCESS ||
        hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr,
                                  &ex) != HSA_STATUS_SUCCESS) {
        m->load_err[ord] = "could not create an executable for the code object";
    } else if (hsa_executable_load_agent_code_object(ex, d.agent, rd, nullptr, nullptr) !=
                   HSA_STATUS_SUCCESS ||
               hsa_executable_freeze(ex, nullptr) != HSA_STATUS_SUCCESS) {
        m->load_err[ord] = "the code object did not load on " + d.isa;
    } else {
        m->exec[ord] = ex;
    }
    if (!m->load_err[ord].empty()) { *why = m->load_err[ord]; return false; }
    return true;
}

/* Kernel objects by name, for the queue dump: a stalled queue is read by what it is stuck on. */
std::mutex g_names_mu;
std::unordered_map<uint64_t, std::string> g_names;

/* tp8 loop P31 (RADIANCE_SLOW_ISSUE_MS, core/runtime/issue.cpp): this thread's time in a kernel's first-launch resolve on a
 * card (the module lock's wait included), and how many; the issue path reads and clears them around a launch. */
thread_local uint64_t t_resolve_ns = 0, t_resolve_n = 0;

struct ResolveClock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~ResolveClock() {
        t_resolve_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                            .count();
        ++t_resolve_n;
    }
};

/* ---- lever IKA (DRAFTER track round 50): in-kernel acquire / release
 *
 * A dependent packet's agent-scope acquire (the packet processor invalidating every CU's caches) and release cost
 * 1.2-2.2 us between two dependent kernels on this card (drafter/kit/mes/mesp.cpp: a 200-packet chain, host-timed, tiny
 * kernel acquire + release agent 3.86 / 4.84 (two modes) -> none / none 2.63 us; 64 x 256 blocks 6.05 / 7.09 -> 4.75). A
 * kernel that runs LLVM's agent acquire itself at entry (global_inv scope:SCOPE_DEV in each wave: only the CUs it runs
 * on) and an agent release at every exit (s_wait_storecnt 0) needs neither from the packet, except for the scalar cache,
 * which LLVM's acquire does not invalidate: the packet keeps its acquire where a line it reads was read and then written
 * since the last one (the plain rule's set; Ctx::haz_mark). cohbench3 (drafter/kit/mes): 0 stale elements in 300 trials
 * x 3 sizes with the kernel's own acquire and the packets' acquire + release none, vs 1.2 M - 1.9 G with none and no
 * kernel acquire. RADIANCE_AQL_IKA=1 at start: a kernel is IKA when the shared object holding its code exports
 * `const char* const* r4d_ika_kernels(int* n)` naming it (an identifier, matched against the kernel's OWN identifier in
 * its mangled name: aql.h ika_identifier; tp8 loop W3: the first form matched `<length><name>` behind a non-digit only,
 * so libr4d's anonymous-namespace kernels, `_ZN12_GLOBAL__N_1<length><name>..`, never matched -- 32 of the 1,634
 * kernels ds41-drafter-ika-f1349e59's libr4d names). */
bool ika_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_AQL_IKA");
        const bool v = e && e[0] == '1';
        if (v) RAD_INFO("aql: lever IKA on (RADIANCE_AQL_IKA=1): kernels their library names as self-acquiring play "
                        "without the packet's release, and without its acquire where Ctx::haz_mark allows");
        return v;
    }();
    return on;
}

/* 0: not listed; 1: listed by a library whose kernels fence in every dispatch (protocol 1); 2: listed by a library of form B
 * (r4d_ika_protocol() == 2: the kernel fences only when its hidden_global_offset_z is non-zero). */
int ika_kernel(const Module* m, const std::string& name) {
    if (!ika_on() || !m || !m->bundle) return 0;
    Dl_info di{};
    if (!dladdr(m->bundle, &di) || !di.dli_fbase) return 0;
    void* h = di.dli_fname ? dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    if (!h) h = dlopen(nullptr, RTLD_LAZY);
    if (!h) return 0;
    using ListFn = const char* const* (*)(int*);
    auto fn = reinterpret_cast<ListFn>(dlsym(h, "r4d_ika_kernels"));
    Dl_info fi{};
    /* the list must be the module's own object's, not a dependency's */
    if (!fn || !dladdr(reinterpret_cast<void*>(fn), &fi) || fi.dli_fbase != di.dli_fbase) return 0;
    int n = 0;
    const char* const* v = fn(&n);
    if (!ika_listed(name, v, n)) return 0;
    using ProtoFn = int (*)(void);
    auto pf = reinterpret_cast<ProtoFn>(dlsym(h, "r4d_ika_protocol"));
    Dl_info pi{};
    if (!pf || !dladdr(reinterpret_cast<void*>(pf), &pi) || pi.dli_fbase != di.dli_fbase) return 1;
    return pf() >= 2 ? 2 : 1;
}

KernelRec* resolve(Func* fn, int ord) {
    if (KernelRec* k = fn->rec[ord].load(std::memory_order_acquire)) return k;
    const ResolveClock rclk;   /* tp8 loop P31: from here on this is a first launch on the card (or a refused kernel) */
    Module* m = fn->mod;
    std::lock_guard<std::mutex> lk(m->mu);
    if (KernelRec* k = fn->rec[ord].load(std::memory_order_acquire)) return k;
    if (!fn->err[ord].empty()) return nullptr;

    const Dev& d = G().dev[(size_t)ord];
    const std::string sym = fn->name + ".kd";
    std::string why;
    const ModuleImage* im = nullptr;
    const KernelMeta* meta = module_meta(m, d.isas, &im, sym, &why);
    /* tp8 loop F24: a module's code object is loaded on a card at the first launch of any of its kernels, which may be in
     * the middle of serving (a prefill form's first >= 1k-row pass); one that takes long says so (RADIANCE_AQL_PRELOAD=1
     * loads every module at start instead) */
    const bool first_load = meta && !m->loaded[ord];
    const auto t_load = std::chrono::steady_clock::now();
    if (!meta || !module_load(m, ord, *im, &why)) {
        fn->err[ord] = why;
        return nullptr;
    }
    if (first_load) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
        if (ms >= 1000.0)
            RAD_WARN("device: card %d: the code object holding kernel %s took %.0f ms to load at that kernel's first launch "
                     "(the module's first use on this card; RADIANCE_AQL_PRELOAD=1 loads every module at start, tp8 loop F24)",
                     ord, fn->name.c_str(), ms);
    }
    hsa_executable_symbol_t s;
    if (hsa_executable_get_symbol_by_name(m->exec[ord], sym.c_str(), &d.agent, &s) !=
        HSA_STATUS_SUCCESS) {
        fn->err[ord] = "the loaded executable has no symbol " + sym;
        return nullptr;
    }
    auto k = std::make_unique<KernelRec>();
    k->name = fn->name;
    k->chained = k->name.find("r4dchain") != std::string::npos;
    const int ika_form = ika_kernel(m, k->name);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k->object);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                                   &k->kernarg_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                                   &k->group_size);
    hsa_executable_symbol_get_info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                                   &k->private_size);
    /* The argument slot is fixed at 1 KiB; a larger segment would eat into the guard the fence
     * scheme needs between slots. No kernel in this tree comes near it. */
    if (k->kernarg_size > kKargMax) {
        fn->err[ord] = fmt("its kernel argument segment is %u bytes and the backend's slot holds %u",
                           k->kernarg_size, kKargMax);
        return nullptr;
    }
    /* A dynamic stack needs a scratch size the kernel cannot state; HIP guesses one, this backend
     * refuses. No kernel in this tree has one. */
    if (meta->dynamic_stack) {
        fn->err[ord] = "it uses a dynamic stack, which the AQL backend does not size";
        return nullptr;
    }
    for (int h = 0; h < 16; ++h) { k->hid[h] = -1; k->hid_size[h] = 0; }
    for (const KernelArg& a : meta->args) {
        if (a.hidden == Hidden::None) {
            k->ex_off.push_back(a.offset);
            k->ex_size.push_back(a.size);
        } else if (a.hidden == Hidden::Unsupported) {
            fn->err[ord] = "it takes the implicit argument " + a.kind + ", which the AQL backend "
                           "does not provide";
            return nullptr;
        } else if (a.hidden != Hidden::Pad) {
            k->hid[(int)a.hidden] = (int32_t)a.offset;
            k->hid_size[(int)a.hidden] = (uint8_t)a.size;
        }
    }
    k->n_explicit = (uint16_t)k->ex_off.size();
    /* Lever IKA: a protocol-1 library's listed kernel fences in every dispatch; a form-B (protocol 2) one only when told through
     * its hidden_global_offset_z -- without that argument in its metadata it cannot be told, so it is not self-acquiring. */
    if (ika_form == 1) {
        k->ika = true;
    } else if (ika_form == 2) {
        const int32_t off = k->hid[(int)Hidden::GlobalOffsetZ];
        k->ika = off >= 0 && k->hid_size[(int)Hidden::GlobalOffsetZ] == 8 && (uint32_t)off + 8u <= k->kernarg_size;
        k->ika_flag = k->ika ? off : -1;
        if (!k->ika)
            RAD_WARN("aql: lever IKA: kernel %s is listed by a form-B library but takes no 8-byte hidden_global_offset_z: "
                     "it keeps every packet fence", k->name.c_str());
    }
    {
        std::lock_guard<std::mutex> nl(g_names_mu);
        g_names[k->object] = k->name;
    }
    KernelRec* out = k.release();
    fn->rec[ord].store(out, std::memory_order_release);
    return out;
}

/* One lookup per launch: a thread-local direct-mapped cache in front of the registry. */
struct CacheEnt { const void* stub; int ord; KernelRec* k; };
thread_local CacheEnt t_cache[512];

KernelRec* kernel_for(const void* stub, int ord, std::string* why) {
    const size_t h = (((uintptr_t)stub >> 4) ^ ((uintptr_t)stub >> 13) ^ (size_t)ord) & 511u;
    CacheEnt& c = t_cache[h];
    if (c.stub == stub && c.ord == ord && c.k) return c.k;
    Func* fn = nullptr;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.by_stub.find(stub);
        if (it != r.by_stub.end()) fn = it->second;
    }
    if (!fn) { *why = "the kernel was never registered with HIP"; return nullptr; }
    KernelRec* k = resolve(fn, ord);
    if (!k) { *why = fn->name + ": " + fn->err[ord]; return nullptr; }
    c = { stub, ord, k };
    return k;
}

/* ------------------------------------------------------------------ streams */

struct Stream {
    uint64_t        magic = kStreamMagic;
    int             ord = 0;
    uint32_t        id = 0;                   /* queue_of's key, never reused (see there) */
    hsa_agent_t     agent{};
    hsa_queue_t*    q = nullptr;
    uint64_t        mask = 0;
    char*           karg = nullptr;           /* VRAM the CPU writes through the BAR, or host memory */
    volatile uint32_t* hdp = nullptr;         /* Dev::hdp_flush where `karg` is VRAM (tp8 loop U1) */
    std::atomic<bool> busy{false};
    uint64_t        wr = 0;                   /* next packet index */
    uint64_t        rd = 0;                   /* last read index seen */
    int64_t         last_sys_acq = -(int64_t)kQueuePackets;
    /* Lever CHI (DRAFTER round 52, Qwen loop round 8): the latest packet that went out ORDERED (barrier bit) with an acquire of
     * agent scope or wider -- the packet processor ran its acquire after everything before it had completed, so no scalar cache
     * line of an argument slot written before it can survive it. */
    int64_t         last_oacq = -2 * (int64_t)kQueuePackets;
    uint64_t        epoch = 0;                /* host epoch at the last system acquire */
    hsa_signal_t    ride{};                   /* rad_ride: the next dispatch's completion signal */
    bool            ride_sys = false;         /* fix TC-a: the ride is an event record's at system scope: the carrier releases so */
    bool            agent_only = false;       /* rad_xp_stream_create: never a system-scope acquire */
    std::atomic<int> gates{0};                /* closed gates (rad_stream_gate) on this queue */
    std::atomic<int> fault{0};
    char*           bounce = nullptr;         /* pinned, for pageable copies */
    std::mutex      bounce_mu;
    /* Chained launches (RadKernelChainFn): the completion counter every block of a chained kernel
     * adds 1 to (in the slot after the argument ring), the blocks of chained kernels issued so
     * far, and whether the last packet on the queue was a chained kernel. */
    uint64_t*       chain_ctr = nullptr;
    uint64_t        chain_issued = 0;
    bool            prev_chained = false;
    /* Whether a packet that adds nothing to the counter (a plain kernel) may still be running: one
     * launched since the last packet whose barrier bit held it behind everything before. A chained
     * kernel's wait covers only chained blocks, so while this is set the next one keeps its bit. */
    bool            plain_inflight = false;

    void lock() {
        while (busy.exchange(true, std::memory_order_acquire))
            while (busy.load(std::memory_order_relaxed)) _mm_pause();
    }
    void unlock() { busy.store(false, std::memory_order_release); }
};

/* Every live queue, by an id that is never reused, so "packet i of queue n" stays meaningful after
 * the queue is destroyed: queue_of answers null for a destroyed queue's id, and everything it held
 * has been consumed. At most kMaxQueues are live at once; a destroyed queue's slot is taken again
 * under a new generation, id = generation * kMaxQueues + slot, so a stale id never names the
 * slot's next queue. */
constexpr uint32_t kMaxQueues = 1024;
std::atomic<hsa_queue_t*> g_queue_by_id[kMaxQueues];
std::atomic<uint32_t>     g_queue_id_at[kMaxQueues];   /* the id holding each slot now */
std::mutex                g_queue_slot_mu;
std::vector<uint32_t>     g_queue_free;               /* destroyed queues' slots */
uint32_t                  g_queue_next_slot = 0;
uint32_t                  g_queue_gen[kMaxQueues];

/* The queue an id names, or null once it is destroyed. The slot's id is stored before its queue
 * (release), so a queue read here that belongs to a later generation is seen with that
 * generation's id and refused. */
inline hsa_queue_t* queue_of(uint32_t id) {
    const uint32_t slot = id % kMaxQueues;
    hsa_queue_t* q = g_queue_by_id[slot].load(std::memory_order_acquire);
    return g_queue_id_at[slot].load(std::memory_order_acquire) == id ? q : nullptr;
}

inline Stream* ours(const void* s) {
    if ((uintptr_t)s < 4096) return nullptr;
    const Stream* p = static_cast<const Stream*>(s);
    return p->magic == kStreamMagic ? const_cast<Stream*>(p) : nullptr;
}

/* The device's stuck state, for dev_stuck_ms, in steady-clock ns (0: none). `g_stuck_at` is the
 * last moment anything advanced, set by the stall verdict (Stall::check) with the read-progress sum
 * it saw in `g_stuck_progress`; `g_fault_at` is when the first queue faulted. */
std::atomic<uint64_t> g_stuck_at{0};
std::atomic<uint64_t> g_stuck_progress{0};
std::atomic<uint64_t> g_fault_at{0};

inline uint64_t steady_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

void on_queue_error(hsa_status_t st, hsa_queue_t*, void* data) {
    Stream* s = static_cast<Stream*>(data);
    const char* m = nullptr;
    hsa_status_string(st, &m);
    s->fault.store((int)st, std::memory_order_release);
    uint64_t none = 0;
    g_fault_at.compare_exchange_strong(none, steady_ns(), std::memory_order_acq_rel);
    G().faulted.store(true, std::memory_order_release);
    hsa_signal_store_screlease(G().fault, 1);
    RAD_ERR("device %d: the AQL queue faulted: %s", s->ord, m ? m : "?");
}

/* Queue dump, printed once when a host wait has not returned for 5 s. Nothing on the step path
 * takes that long, so such a wait means a queue is stuck on a packet (a barrier on a signal
 * nothing will decrement, or a kernel that faulted silently); the packet at the read index says
 * which. */
/* Sum of every queue's read index. It only grows, so an unchanged sum means no queue moved. */
/* How long a host wait may see no progress before it reports the queues; see dump_queues. The
 * watchdog is progress-aware -- read_progress counts the drive reader's bytes beside the queues'
 * read indices -- so a period that moves nothing anywhere is a hang however slow the model's
 * drives are, and the threshold needs no tuning per deployment. */
constexpr uint32_t kStallMs = 5000;

uint64_t read_progress() {
    /* Queue read indices plus the drive reader's byte count: the file tier's reads legitimately
     * park every queue for seconds at a time (one rank spins at the all-reduce while the other is
     * still reading its layer off the drive), and the bytes coming back are the progress that
     * makes such a wait not a stall. */
    uint64_t n = rad::dio_progress.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(G().streams_mu);
    for (Stream* s : G().streams) n += hsa_queue_load_read_index_scacquire(s->q);
    return n;
}

/* The DMA lanes' part of the dump, set once a lane opens. */
void (*g_dump_lanes)() = nullptr;

void dump_queues(const char* where) {
    std::lock_guard<std::mutex> lk(G().streams_mu);
    RAD_ERR("device: %s has seen no queue advance for %u s; the queues:", where, kStallMs / 1000);
    for (Stream* s : G().streams) {
        const uint64_t rd = hsa_queue_load_read_index_scacquire(s->q);
        const uint64_t wr = hsa_queue_load_write_index_scacquire(s->q);
        std::string what = "idle";
        if (rd < wr) {
            auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) + (rd & s->mask);
            const uint16_t h = __atomic_load_n(&p->header, __ATOMIC_ACQUIRE);
            const int type = (h >> HSA_PACKET_HEADER_TYPE) & 0xff;
            if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
                std::lock_guard<std::mutex> nl(g_names_mu);
                auto it = g_names.find(p->kernel_object);
                what = "kernel " + (it != g_names.end() ? it->second : fmt("%#" PRIx64, p->kernel_object));
            } else if (type == HSA_PACKET_TYPE_BARRIER_AND) {
                auto* b = reinterpret_cast<hsa_barrier_and_packet_t*>(p);
                what = "barrier-and";
                for (int i = 0; i < 5; ++i)
                    if (b->dep_signal[i].handle)
                        what += fmt(" dep[%d]=%" PRId64, i, (int64_t)hsa_signal_load_relaxed(b->dep_signal[i]));
                if (b->completion_signal.handle)
                    what += fmt(" done=%" PRId64, (int64_t)hsa_signal_load_relaxed(b->completion_signal));
            } else {
                what = fmt("packet type %d", type);
            }
        }
        RAD_ERR("  device %d queue %p: written %" PRIu64 ", read %" PRIu64 " -> %s", s->ord,
                (void*)s->q, wr, rd, what.c_str());
    }
    if (g_dump_lanes) g_dump_lanes();
}

/* ------------------------------------------------------------------ the memory-fault report
 *
 * Explains a GPU memory fault in this process's terms. The runtime reports only the card and the
 * address, which cannot distinguish a use-after-free, an overrun of a live buffer, or a bogus
 * pointer. So every range this backend hands out is kept with its kind, size and order, along
 * with the latest frees, and on a fault the address and the running kernel's pointer arguments
 * are each located against both.
 *
 * The process then ends at once, without a core. A fault stops its queue for good, and the
 * runtime's next step depends on the core-size limit, uselessly either way. With no core limit,
 * HIP's handler claims the event (HIP_SKIP_ABORT_ON_GPU_ERROR defaults on) and holds the error
 * for a HIP call this backend never makes, so every wait spins on the stopped queue and the
 * server hangs. With a limit, the runtime writes a GPU core of every device mapping before
 * aborting, tens of GB for a served model. So the report is followed by fatal(): exit status 70,
 * no destructors (they would wait on that queue), no core; a supervisor restarts the server. */
struct AllocRec {
    uintptr_t base = 0;
    int64_t   bytes = 0;
    int       kind = 0;
    uint64_t  seq = 0;            /* the order it was handed out in, from 1 */
    uint64_t  freed_ns = 0;       /* when it was freed (CLOCK_MONOTONIC); 0 while it is live */
};
std::mutex                    g_alloc_mu;
std::map<uintptr_t, AllocRec> g_live;       /* by base */
std::deque<AllocRec>          g_freed;      /* the latest frees, oldest first */
uint64_t                      g_alloc_seq = 0;
constexpr size_t              kFreedKept = 1024;

uint64_t mono_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

const char* mem_kind(int kind) {
    switch (kind) {
        case RAD_MEM_DEVICE:      return "device";
        case RAD_MEM_HOST:        return "host";
        case RAD_MEM_HOST_PINNED: return "host-pinned";
        case RAD_MEM_HOST_MAPPED: return "host-mapped";
        default:                  return "backend";
    }
}

void note_alloc(const void* p, int64_t bytes, int kind) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    g_live[(uintptr_t)p] = AllocRec{(uintptr_t)p, bytes, kind, ++g_alloc_seq, 0};
}

void note_free(const void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_live.find((uintptr_t)p);
    if (it == g_live.end()) return;
    AllocRec r = it->second;
    g_live.erase(it);
    r.freed_ns = mono_ns();
    g_freed.push_back(r);
    if (g_freed.size() > kFreedKept) g_freed.pop_front();
}

std::string rec_str(const AllocRec& r, uintptr_t a) {
    return fmt("#%" PRIu64 " %s %s at %#" PRIxPTR " +%s", r.seq, mem_kind(r.kind),
               humanb(r.bytes).c_str(), r.base, humanb((int64_t)(a - r.base)).c_str());
}

/* Where address `a` lies: inside a live range, inside a freed one (newest first; a reallocated
 * range also holds it live), or in neither, with the live ranges on either side. Called with
 * g_alloc_mu held. */
std::string where_is(uintptr_t a) {
    auto it = g_live.upper_bound(a);
    if (it != g_live.begin()) {
        const AllocRec& r = std::prev(it)->second;
        if (a < r.base + (uintptr_t)r.bytes) return "inside live " + rec_str(r, a);
    }
    const uint64_t now = mono_ns();
    for (auto f = g_freed.rbegin(); f != g_freed.rend(); ++f)
        if (a >= f->base && a < f->base + (uintptr_t)f->bytes)
            return fmt("inside FREED %s, freed %.1f s ago", rec_str(*f, a).c_str(),
                       (double)(now - f->freed_ns) * 1e-9);
    std::string s = "in no range this process holds or recently freed";
    if (it != g_live.begin()) {
        const AllocRec& r = std::prev(it)->second;
        s += fmt("; %s past the end of #%" PRIu64 " %s %s at %#" PRIxPTR,
                 humanb((int64_t)(a - (r.base + (uintptr_t)r.bytes))).c_str(), r.seq,
                 mem_kind(r.kind), humanb(r.bytes).c_str(), r.base);
    }
    if (it != g_live.end())
        s += fmt("; %s before #%" PRIu64 " %s %s at %#" PRIxPTR,
                 humanb((int64_t)(it->second.base - a)).c_str(), it->second.seq,
                 mem_kind(it->second.kind), humanb(it->second.bytes).c_str(), it->second.base);
    return s;
}

/* The runtime allocation containing the address, if any. Covers what this backend did not
 * allocate (a kernel library's own hipMalloc, runtime internals). */
std::string runtime_view(uintptr_t a) {
    hsa_amd_pointer_info_t info{};
    info.size = sizeof info;
    if (hsa_amd_pointer_info((void*)a, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS)
        return "the runtime could not be asked";
    if (info.type == HSA_EXT_POINTER_TYPE_UNKNOWN) return "the runtime holds no allocation there";
    const char* t = info.type == HSA_EXT_POINTER_TYPE_HSA ? "runtime memory"
                  : info.type == HSA_EXT_POINTER_TYPE_LOCKED ? "a locked host range"
                  : info.type == HSA_EXT_POINTER_TYPE_IPC ? "an IPC import"
                  : info.type == HSA_EXT_POINTER_TYPE_GRAPHICS ? "a graphics interop range"
                  : "a runtime range";
    return fmt("the runtime has %s of %s at %p", t, humanb((int64_t)info.sizeInBytes).c_str(),
               info.agentBaseAddress);
}

/* A word that could be an address in this process: canonical user space, past the null page. */
bool looks_like_pointer(uint64_t w) { return w >= 0x10000 && w < 0x0000800000000000ull; }

hsa_status_t on_system_event(const hsa_amd_event_t* e, void*) {
    if (!e || e->event_type != HSA_AMD_GPU_MEMORY_FAULT_EVENT) return HSA_STATUS_ERROR;
    const hsa_amd_gpu_memory_fault_info_t& f = e->memory_fault;
    const uintptr_t va = (uintptr_t)f.virtual_address;
    int card = -1;
    for (size_t i = 0; i < G().dev.size(); ++i)
        if (G().dev[i].agent.handle == f.agent.handle) card = (int)i;
    std::string why;
    const uint32_t m = f.fault_reason_mask;
    if (m & HSA_AMD_MEMORY_FAULT_PAGE_NOT_PRESENT) why += " page-not-present";
    if (m & HSA_AMD_MEMORY_FAULT_READ_ONLY)        why += " write-to-read-only";
    if (m & HSA_AMD_MEMORY_FAULT_NX)               why += " execute";
    if (m & HSA_AMD_MEMORY_FAULT_HOST_ONLY)        why += " host-only";
    if (m & HSA_AMD_MEMORY_FAULT_IMPRECISE)        why += " imprecise-address";
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        RAD_ERR("device %d: GPU memory fault at %#" PRIxPTR " (%s ): %s; %s", card, va,
                why.empty() ? " ?" : why.c_str(), where_is(va).c_str(), runtime_view(va).c_str());
    }
    /* The running kernel and its arguments. A queue's read index stays on a packet until it
     * completes, so the packet there is in flight. Every pointer-shaped argument word is located
     * like the address, which names the operand that got a stale or short buffer. Only card
     * `card`'s queues; the host reads the arguments at the packet's kernarg_address. */
    std::lock_guard<std::mutex> sl(G().streams_mu);
    for (Stream* s : G().streams) {
        if (s->ord != card) continue;
        const uint64_t rd = hsa_queue_load_read_index_scacquire(s->q);
        const uint64_t wr = hsa_queue_load_write_index_scacquire(s->q);
        if (rd >= wr) continue;
        auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) + (rd & s->mask);
        const uint16_t h = __atomic_load_n(&p->header, __ATOMIC_ACQUIRE);
        if (((h >> HSA_PACKET_HEADER_TYPE) & 0xff) != HSA_PACKET_TYPE_KERNEL_DISPATCH) continue;
        std::string name;
        {
            std::lock_guard<std::mutex> nl(g_names_mu);
            auto it = g_names.find(p->kernel_object);
            name = it != g_names.end() ? it->second : fmt("%#" PRIx64, p->kernel_object);
        }
        RAD_ERR("device %d: queue %p packet %" PRIu64 " (of %" PRIu64 " written) ran kernel %s", card,
                (void*)s->q, rd, wr, name.c_str());
        const uint64_t* ka = static_cast<const uint64_t*>(p->kernarg_address);
        if (!ka) continue;
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        for (uint32_t i = 0; i < kKargMax / 8; ++i) {
            const uint64_t w = ka[i];
            if (!looks_like_pointer(w)) continue;
            RAD_ERR("  argument +%u = %#" PRIx64 ": %s", i * 8, w, where_is((uintptr_t)w).c_str());
        }
    }
    fatal("a GPU memory fault on device %d stopped its queue for good (the report is above); "
          "exiting so a restart can bring the server back", card);
}

/* Stall detector for a spin loop. tick() reads the clock every 64k iterations, a few thousand
 * times a second at most.
 *
 * A long wait is not a fault: a long prefill at deep context holds one wait for seconds, and a
 * video generator's denoising pass for tens of them. So the queues' read indices are sampled once
 * every stall period and only a period in which none advanced reports, with the packet each queue
 * is on: a hung kernel, or a queue the driver evicted and could not restore. A wait that keeps
 * moving says nothing. The drive reader's byte count is progress too (read_progress), so a wait
 * parked on the file tier's drive reads never reports. */
struct Stall {
    const char* where;
    uint32_t n = 0;
    bool told = false;
    bool sampled = false;
    uint64_t progress = 0;
    std::chrono::steady_clock::time_point next =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(kStallMs);
    explicit Stall(const char* w) : where(w) {}
    void tick() {
        if (told || (++n & 0xffff)) return;
        check();
    }
    /* Checks on every call, for a loop that sleeps between calls. */
    void check() {
        if (told) return;
        const auto now = std::chrono::steady_clock::now();
        if (now < next) return;
        next = now + std::chrono::milliseconds(kStallMs);
        const uint64_t p = read_progress();
        if (sampled && p == progress) {
            told = true;
            /* Nothing has advanced since the previous sample, a stall period ago. */
            g_stuck_progress.store(p, std::memory_order_relaxed);
            g_stuck_at.store(steady_ns() - (uint64_t)kStallMs * 1000000u, std::memory_order_release);
            dump_queues(where);
            RAD_ERR("device: nothing has advanced in the %u s since: the GPU is not running the "
                    "packet named above -- a hung kernel, or a queue the driver evicted and could "
                    "not restore (amdgpu cwsr_enable=0 is one cause)", kStallMs / 1000);
            return;
        }
        sampled = true;
        progress = p;
    }
};

/* dev_stuck_ms. A standing verdict is dropped as soon as the read progress moves again. */
int64_t stuck_ms() {
    const uint64_t now = steady_ns();
    if (G().faulted.load(std::memory_order_acquire)) {
        const uint64_t f = g_fault_at.load(std::memory_order_acquire);
        return f && now > f ? (int64_t)((now - f) / 1000000u) : 0;
    }
    uint64_t at = g_stuck_at.load(std::memory_order_acquire);
    if (!at) return 0;
    if (read_progress() != g_stuck_progress.load(std::memory_order_relaxed)) {
        g_stuck_at.compare_exchange_strong(at, 0, std::memory_order_acq_rel);
        return 0;
    }
    return now > at ? (int64_t)((now - at) / 1000000u) : 0;
}

/* Reserves packet `idx` once the packet processor has consumed far enough that its slot is free.
 * A launched barrier-bit packet means every packet before it has completed, which a kernel
 * argument slot (read for the kernel's whole run) needs. A played tape clears the bit on at most
 * kTapeOverlapRun consecutive packets (TapeRec::overlap), so the margin is that run plus one. */
constexpr uint64_t kReserveMargin = (uint64_t)kTapeOverlapRun + 2;

inline int reserve(Stream* s, uint64_t* out) {
    const uint64_t idx = s->wr;
    const uint64_t size = s->mask + 1;
    if (idx + kReserveMargin - s->rd > size) {
        Stall st("a full queue");
        for (;;) {
            s->rd = hsa_queue_load_read_index_scacquire(s->q);
            if (idx + kReserveMargin - s->rd <= size) break;
            if (s->fault.load(std::memory_order_relaxed)) return RAD_E_DEVICE;
            /* Behind a closed gate the queue drains only once the host opens it, and the host is
             * the one waiting here. */
            if (s->gates.load(std::memory_order_relaxed) > 0) {
                device_set_error("a submission onto a full queue behind a closed gate: open the "
                                 "gate (rad_gate_open) first");
                return RAD_E_STATE;
            }
            st.tick();
            _mm_pause();
        }
    }
    *out = idx;
    return RAD_OK;
}

/* What the host wrote for the card, on its way before the packets that read it are announced
 * (tp8 loop U1 = upstream 8f2e511f's first half, behind fn4 aql_hdp; 0 = the sfence alone, as before).
 *
 * An argument slot in VRAM is written through the BAR: the bytes sit in the processor's
 * write-combining buffers until a store fence, and behind the link in the card's host data path,
 * which hands them on to memory in its own time unless it is told to flush. Nothing orders that
 * against the doorbell. A kernel the card starts soon enough after its packet was announced reads
 * the slot as the launch a lap of the ring before left it. Upstream measured "soon enough" at a
 * microsecond or two on an R9700, with failures only once the packets went without the packet
 * processor's acquire (~0.9 us a launch): the margin is timing, not ordering. Here a live
 * dispatch keeps that acquire (acquire_scope never answers none), a played packet that drops it
 * (aql_acq rule / rule-w) reads an argument block written once at a_tape_end, and no launch
 * chains on the DeepSeek line ('chained launches: off'). The store goes to the driver's flush
 * register (HSA_AMD_AGENT_INFO_HDP_FLUSH), behind the slot's bytes and in front of the doorbell. */
inline void host_writes_out(Stream* s) {
    _mm_sfence();
    if (s->hdp && rad::fn4::aql_hdp() == 1) *s->hdp = 1;
}

inline void publish(Stream* s, uint64_t idx, uint16_t header, uint16_t setup) {
    if (((header >> HSA_PACKET_HEADER_BARRIER) & 1u) &&
        ((header >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3u) >= HSA_FENCE_SCOPE_AGENT)
        s->last_oacq = (int64_t)idx;   /* lever CHI */
    s->wr = idx + 1;
    hsa_queue_store_write_index_relaxed(s->q, idx + 1);
    host_writes_out(s);                 /* the argument slot, written before the header */
    __atomic_store_n(reinterpret_cast<uint32_t*>(
                         static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) +
                         (idx & s->mask)),
                     (uint32_t)header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
    hsa_signal_store_relaxed(s->q->doorbell_signal, (hsa_signal_value_t)idx);
}

/* ------------------------------------------------------------------ recorded passes
 *
 * A pass is recorded once and then written straight into the queues. The engine issues the same
 * kernels with the same arguments step after step, and nearly all of a dispatch's host cost is
 * producing it (block code, operand resolution, argument packing). A recorded dispatch is the
 * finished packet plus its argument block, kept in VRAM for the tape's lifetime, so playback is a
 * 60-byte copy into the queue and a header store.
 *
 * Recorded: what this thread submits while a capture is open -- dispatches (kernels and the
 * backend's own copies and fills) and event records and waits. Events are kept by event and
 * replayed through the ordinary calls, because each record takes a fresh signal (see "events").
 * A pageable copy stages through the host and waits, which a tape cannot reproduce, so it makes
 * the tape unusable. Other threads' submissions are not recorded. */
enum : uint8_t { kTapeDispatch = 0, kTapeRecord = 1, kTapeWait = 2 };

struct TapeRec {
    uint8_t  kind = kTapeDispatch;
    uint8_t  fence = 0;                 /* a dispatch's kFence* flags */
    uint32_t karg_off = 0;              /* a dispatch's argument block, in the tape's */
    uint32_t karg_len = 0;
    Stream*  s = nullptr;
    void*    ev = nullptr;              /* a record's or a wait's event */
    hsa_kernel_dispatch_packet_t pkt{}; /* a dispatch's packet, all but the header word */
    /* Play without the barrier bit, so the packet processor may launch it while earlier packets
     * on the queue still run. Set only where the dispatch touches nothing those packets write
     * (tape_set_overlap). */
    uint8_t  overlap = 0;
    /* May be played without its agent-scope acquire under RADIANCE_AQL_ACQ=rule: nothing it reads
     * can be stale in a CU cache (tape_set_noacq; Ctx::haz_mark's address rule). */
    uint8_t  noacq = 0;
    /* A chained kernel (RadKernelChainFn): played from the queue's own argument slot with a chain
     * record, and without the barrier bit behind another chained kernel. */
    uint8_t  chain = 0;
    /* Lever IKA: the kernel acquires / releases itself (KernelRec::ika, under RADIANCE_AQL_IKA=1), and haz_mark found no
     * line it reads that a scalar cache could hold stale (tape_set_noacq bit 1): it plays without the packet's acquire. */
    uint8_t  ika = 0;
    uint8_t  ikaok = 0;
};

struct Tape {
    uint64_t             magic = kTapeMagic;
    uint64_t             serial = 0;        /* qwen-mem kit GO22b: assigned when kept (a_tape_end), the played stamps' 'tape' column */
    std::vector<TapeRec> rec;
    std::vector<unsigned char> karg_host;   /* the argument blocks, kept to compare tapes by */
    char*                karg = nullptr;    /* placed at the end of the capture */
    std::string          bad;               /* why this tape cannot be played, if it cannot */
    /* Last packet the latest play wrote on each queue; the argument block is freed only after
     * all of them are consumed. */
    std::vector<std::pair<uint32_t, uint64_t>> last;
};

thread_local Tape* t_tape = nullptr;
thread_local int   t_tape_pause = 0;

inline bool capturing() { return t_tape && t_tape_pause == 0; }

/* A dispatch just written at `p` on `s`, with its argument block `ka`. */
void tape_note_dispatch(Stream* s, const hsa_kernel_dispatch_packet_t* p, uint16_t setup,
                        const unsigned char* ka, uint32_t n, uint8_t fence, bool chain, bool ika = false,
                        int32_t ika_flag = -1) {
    Tape* t = t_tape;
    TapeRec r;
    r.kind = kTapeDispatch;
    r.fence = fence;
    r.chain = chain ? 1 : 0;
    r.ika = ika ? 1 : 0;
    r.s = s;
    r.pkt = *p;
    r.pkt.header = 0;
    r.pkt.setup = setup;
    const size_t off = (t->karg_host.size() + 63) & ~size_t(63);
    t->karg_host.resize(off + n);
    std::memcpy(t->karg_host.data() + off, ka, n);
    /* Lever IKA form B: the played copy of a form-B kernel's arguments says "fence yourself" (the issued packet, written from
     * `ka`, keeps 0 and its packet fences) */
    if (ika && ika_flag >= 0 && (uint32_t)ika_flag + 8u <= n) {
        const uint64_t one = 1;
        std::memcpy(t->karg_host.data() + off + (uint32_t)ika_flag, &one, sizeof one);
    }
    r.karg_off = (uint32_t)off;
    r.karg_len = n;
    t->rec.push_back(r);
}

inline uint16_t header(hsa_packet_type_t type, int acq, int rel, bool barrier = true) {
    return (uint16_t)((type << HSA_PACKET_HEADER_TYPE) |
                      ((barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
                      (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

/* Whether the packet at `idx` must acquire at system scope, and the bookkeeping if it does. */
/* RADIANCE_AQL_ACQ: 0 unset, 1 rule or rule-w (Ctx::haz_mark marks the records), 2 none (PlayRun::put). */
/* fn4: rule / rule-w is the aql_acq runtime switch (runtime/fn4_switch.h), else the env at start; none is
 * start-time only, so it stays a constant here. */
inline bool aql_acq_none_() {
    static const bool none = rad::fn4::aql_acq_none();
    return none;
}
inline int aql_acq_mode() {
    return aql_acq_none_() ? 2 : rad::fn4::aql_acq_rule() != 0 ? 1 : 0;
}

inline int acquire_scope(Stream* s, uint64_t idx, bool forced) {
    const uint64_t ep = G().host_epoch.load(std::memory_order_acquire);
    const bool lap = (int64_t)idx - s->last_sys_acq >= (int64_t)(kQueuePackets / 2);
    if (forced || lap || s->epoch != ep) {
        s->last_sys_acq = (int64_t)idx;
        s->epoch = ep;
        /* The prefetch stream reads nothing the host writes; a system acquire there would only
         * invalidate the L2 under the compute stream. */
        if (s->agent_only && !forced) return HSA_FENCE_SCOPE_AGENT;
        return HSA_FENCE_SCOPE_SYSTEM;
    }
    return HSA_FENCE_SCOPE_AGENT;
}

/* The chain record of a chained launch (RadKernelChainFn) at `slot`: wait for every chained
 * block issued before it on `s`. `on` false writes a record no kernel accepts. */
inline void chain_record(Stream* s, char* slot, bool on) {
    uint64_t rec[4];
    rec[0] = on ? RAD_CHAIN_MAGIC : 0;
    rec[1] = s->chain_issued;
    rec[2] = (uint64_t)(uintptr_t)s->chain_ctr;
    rec[3] = rec[0] ^ rec[1] ^ rec[2] ^ RAD_CHAIN_CHECK;
    std::memcpy(slot + RAD_CHAIN_KARG_OFF, rec, sizeof rec);
}
inline uint64_t blocks_of(const hsa_kernel_dispatch_packet_t* p) {
    auto n = [](uint32_t g, uint16_t b) { return b ? (uint64_t)((g + b - 1u) / b) : 1u; };
    return n(p->grid_size_x, p->workgroup_size_x) * n(p->grid_size_y, p->workgroup_size_y) *
           n(p->grid_size_z, p->workgroup_size_z);
}
static_assert(RAD_CHAIN_KARG_OFF >= kKargMax && RAD_CHAIN_KARG_OFF + RAD_CHAIN_REC_BYTES <= kKargSlot,
              "the chain record sits in an argument slot's tail, past every kernel's arguments");

int barrier(Stream* s, hsa_signal_t dep, hsa_signal_t done, int acq, int rel,
            uint64_t* out_idx = nullptr) {
    s->lock();
    uint64_t idx = 0;
    const int rc = reserve(s, &idx);
    if (rc < 0) { s->unlock(); return rc; }
    s->prev_chained = false;
    s->plain_inflight = false;
    if (out_idx) *out_idx = idx;
    auto* p = reinterpret_cast<hsa_barrier_and_packet_t*>(
        static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) + (idx & s->mask));
    p->reserved0 = 0;
    p->reserved1 = 0;
    p->dep_signal[0] = dep;
    for (int i = 1; i < 5; ++i) p->dep_signal[i].handle = 0;
    p->reserved2 = 0;
    p->completion_signal = done;
    if (acq == HSA_FENCE_SCOPE_SYSTEM) {
        s->last_sys_acq = (int64_t)idx;
        s->epoch = G().host_epoch.load(std::memory_order_acquire);
    }
    publish(s, idx, header(HSA_PACKET_TYPE_BARRIER_AND, acq, rel), 0);
    s->unlock();
    return RAD_OK;
}

int dispatch(Stream* s, const KernelRec* k, dim3 g, dim3 b, void** args, size_t shm, uint8_t fence) {
    const uint64_t gx = (uint64_t)g.x * b.x, gy = (uint64_t)g.y * b.y, gz = (uint64_t)g.z * b.z;
    if (!gx || !gy || !gz) return RAD_OK;
    if (gx > UINT32_MAX || gy > UINT32_MAX || gz > UINT32_MAX) return RAD_E_INVAL;
    if ((uint64_t)k->group_size + shm > 65536) return RAD_E_INVAL;
    /* The packet's fields are 16 bits wide and the card runs at most 1024 work-items a group;
     * HIP refuses a larger block, and so does this. */
    if ((uint64_t)b.x * b.y * b.z > 1024) return RAD_E_INVAL;

    alignas(64) unsigned char ka[kKargMax];
    const uint32_t n = (k->kernarg_size + 15u) & ~15u;
    std::memset(ka, 0, n);
    for (uint16_t i = 0; i < k->n_explicit; ++i)
        std::memcpy(ka + k->ex_off[i], args[i], k->ex_size[i]);
    auto put = [&](Hidden h, uint64_t v) {
        const int32_t off = k->hid[(int)h];
        if (off >= 0) std::memcpy(ka + off, &v, k->hid_size[(int)h]);
    };
    put(Hidden::BlockCountX, g.x);  put(Hidden::BlockCountY, g.y);  put(Hidden::BlockCountZ, g.z);
    put(Hidden::GroupSizeX, b.x);   put(Hidden::GroupSizeY, b.y);   put(Hidden::GroupSizeZ, b.z);
    put(Hidden::GridDims, 3);
    put(Hidden::DynamicLds, shm);

    /* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE): a stamp signal for a dispatch card 0's thread issues in a stamped window */
    const bool lst = live_on(s->ord);
    hsa_signal_t lsig{};
    if (lst) {
        lsig = live_sig_take();
        if (!lsig.handle) live_miss();
    }

    s->lock();
    uint64_t idx = 0;
    const int rc = reserve(s, &idx);
    if (rc < 0) {
        s->unlock();
        if (lsig.handle) live_sig_spare(lsig);
        return rc;
    }
    char* slot = s->karg + (size_t)(idx & s->mask) * kKargSlot;
    std::memcpy(slot, ka, n);
    auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) + (idx & s->mask);
    p->workgroup_size_x = (uint16_t)b.x;
    p->workgroup_size_y = (uint16_t)b.y;
    p->workgroup_size_z = (uint16_t)b.z;
    p->reserved0 = 0;
    p->grid_size_x = (uint32_t)gx;
    p->grid_size_y = (uint32_t)gy;
    p->grid_size_z = (uint32_t)gz;
    p->private_segment_size = k->private_size;
    p->group_segment_size = k->group_size + (uint32_t)shm;
    p->kernel_object = k->object;
    p->kernarg_address = slot;
    p->reserved2 = 0;
    p->completion_signal.handle = 0;
    constexpr uint16_t setup = 3u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    /* A chained kernel (RadKernelChainFn, named r4dchain*): its record in the slot's tail. */
    const bool chain = k->chained && rad_dev_chain_enabled() && s->chain_ctr &&
                       n <= RAD_CHAIN_KARG_OFF;
    if (k->chained) chain_record(s, slot, chain);
    /* Lever CHI (fn4 aql_chi, under RADIANCE_AQL_IKA=1): a chained record (its record on) fences itself (r4d_chain.h: an agent
     * acquire after its wait, an agent release before its add), so it is recorded as self-acquiring; it is not a listed kernel
     * and gets no form-B flag. */
    if (capturing())
        tape_note_dispatch(s, p, setup, ka, n, fence, chain,
                           k->ika || (chain && ika_on() && rad::fn4::aql_chi() >= 1), k->ika ? k->ika_flag : -1);
    /* tp8 loop W1: an aside packet (kFenceAside, lever WAITK's wait kernel) carries no ride and leaves the acquire
     * bookkeeping to the next real packet; everything else as for any dispatch. */
    const bool aside = (fence & kFenceAside) != 0;
    /* Attach the ride after the tape copied the packet: a recorded packet carries no signal, and
     * a play attaches whichever ride is pending then (PlayRun::put). */
    bool ride_sys = false;
    if (s->ride.handle && !aside) {
        p->completion_signal = s->ride;
        s->ride.handle = 0;
        ride_sys = s->ride_sys;   /* fix TC-a: an event record riding here releases at its own scope */
        s->ride_sys = false;
    }
    const int acq = aside ? HSA_FENCE_SCOPE_AGENT : acquire_scope(s, idx, (fence & kFenceAcquireSystem) != 0);
    const int rel = ((fence & kFenceReleaseSystem) || ride_sys) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
    /* Behind another chained kernel a chained one waits in its prologue; a completion signal keeps
     * the bit, since its completion must cover everything before it. */
    const bool keep = !(chain && s->prev_chained && !s->plain_inflight && !p->completion_signal.handle);
    /* Qwen loop round 72: the stamp after the barrier bit is decided (as unstamped); a dispatch that carries a ride is stamped
     * from it (held out of the pool until its times are read), else from the window's signal. Before the header. */
    hsa_signal_t lh{};
    bool lown = false;
    if (lst) {
        if (p->completion_signal.handle) {
            lh = p->completion_signal;
            stamp_hold(lh, true);
            if (lsig.handle) live_sig_spare(lsig);
        } else if (lsig.handle) {
            p->completion_signal = lsig;
            lh = lsig;
            lown = true;
        }
    }
    const uint64_t lns = lh.handle ? live_sys_ns() : 0;
    publish(s, idx, header(HSA_PACKET_TYPE_KERNEL_DISPATCH, acq, rel, keep), setup);
    if (chain) s->chain_issued += blocks_of(p);
    s->prev_chained = chain;
    s->plain_inflight = keep ? !chain : s->plain_inflight || !chain;
    s->unlock();
    if (lh.handle) live_note(lh, lown, s->id, k->object, keep, chain, lns);
    return RAD_OK;
}

/* A run of recorded dispatches onto one queue, under one hold of the queue lock, ringing the
 * doorbell once per kPlayRing packets: the doorbell is an uncached write across the link and a
 * pass is over a thousand dispatches. Each body is copied as recorded; the header is decided now
 * as in dispatch(), since its acquire scope depends on host writes since recording. Argument
 * blocks were placed when the tape was made, so no fence precedes the header. Ring
 * before a reserve that would wait: the packet processor only takes announced packets. */
constexpr int kPlayRing = 64;

/* Where this thread's plays last left each queue. If a queue has moved since, it holds packets
 * no recording saw (a weight-table patch or mover wait between played stretches, another thread's
 * copy), so the next played packet keeps its barrier bit: the overlap analysis only proved it
 * independent of the recorded packets before it. A queue not in the list is treated the same. */
struct PlayLeft { uint32_t q = UINT32_MAX; uint64_t wr = 0; };
constexpr int kPlayLeft = 8;
thread_local PlayLeft t_left[kPlayLeft];

/* A dispatch played under RADIANCE_AQL_STAMP (see "dispatch timestamps"). `sig` goes in as the
 * stamp's own signal and comes out as the packet's completion signal, which is a record's or a
 * ride's where one rides on the dispatch. */
struct PlayStamp {
    hsa_signal_t sig{};
    bool         ordered = false;
    bool         chained = false;
    int8_t       acq = -1;        /* Qwen loop round 62 (RADIANCE_AQL_STAMP_SCOPE): the packet's acquire / release scope */
    int8_t       rel = -1;
    char         why = '-';       /* a system acquire's reason: f forced, l lap, e host epoch, ? none of them */
};

struct PlayRun {
    const Tape* tape = nullptr;   /* the tape played, for a chained record's argument bytes */
    Stream*  s = nullptr;
    uint64_t next = 0;        /* the write index after the last packet written */
    int      unrung = 0;
    bool     foreign = true;  /* the next packet's queue has packets this thread did not play */

    void ring() {
        if (!unrung) return;
        /* fn4 aql_hdp 1 (tp8 loop U1): the tape's argument blocks and any chained record put this
         * run, through the host data path before the packets are announced. 0: as before. */
        if (s->hdp && rad::fn4::aql_hdp() == 1) host_writes_out(s);
        hsa_queue_store_write_index_relaxed(s->q, next);
        hsa_signal_store_relaxed(s->q->doorbell_signal, (hsa_signal_value_t)(next - 1));
        unrung = 0;
    }
    void end() {
        if (!s) return;
        ring();
        int i = 0, empty = -1;
        while (i < kPlayLeft && t_left[i].q != s->id) {
            if (t_left[i].q == UINT32_MAX && empty < 0) empty = i;
            ++i;
        }
        if (i == kPlayLeft) i = empty >= 0 ? empty : (int)(s->id % kPlayLeft);
        t_left[i] = PlayLeft{ s->id, s->wr };
        s->unlock();
        s = nullptr;
    }
    static bool moved(const Stream* q) {
        for (int i = 0; i < kPlayLeft; ++i)
            if (t_left[i].q == q->id) return t_left[i].wr != q->wr;
        return true;
    }
    /* `done`, when set, is the packet's completion signal and `rel_min` its minimum release
     * scope, for a record riding on this dispatch (see a_tape_play). */
    int put(const TapeRec& r, uint64_t* out_idx, hsa_signal_t done = hsa_signal_t{0},
            int rel_min = HSA_FENCE_SCOPE_NONE, PlayStamp* stamp = nullptr) {
        if (s != r.s) {
            end();
            s = r.s;
            s->lock();
            foreign = moved(s);
        }
        const uint64_t idx = s->wr;
        if (idx + kReserveMargin - s->rd > s->mask + 1) {
            ring();
            uint64_t got = 0;
            const int rc = reserve(s, &got);
            if (rc < 0) return rc;
        }
        auto* p = static_cast<hsa_kernel_dispatch_packet_t*>(s->q->base_address) + (idx & s->mask);
        std::memcpy(reinterpret_cast<char*>(p) + 4, reinterpret_cast<const char*>(&r.pkt) + 4,
                    sizeof(hsa_kernel_dispatch_packet_t) - 4);
        /* A ride left pending by host work between played stretches (rad_ride) is completed by
         * the first played dispatch, as with an issued one. If a record already rides on this
         * dispatch, the ride waits for the next. */
        if (!done.handle && s->ride.handle) {
            done = s->ride;
            s->ride.handle = 0;
        }
        if (done.handle) p->completion_signal = done;
        if (stamp) {
            /* Before the header: once the packet completes, the signal may return to the pool. */
            if (done.handle) stamp_hold(done, true);
            else p->completion_signal = stamp->sig;
            stamp->sig = p->completion_signal;
        }
        /* A chained record plays from this queue's own argument slot, where its chain record goes:
         * the tape's copy is shared by every play, and the next step's play may be written while
         * this one runs. */
        bool chain = false;
        if (r.chain && tape) {
            char* slot = s->karg + (size_t)(idx & s->mask) * kKargSlot;
            chain = s->chain_ctr && r.karg_len <= RAD_CHAIN_KARG_OFF;
            if (chain) {
                std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);
                p->kernarg_address = slot;
                chain_record(s, slot, true);
            }
        }
        /* Qwen loop round 62 (RADIANCE_AQL_STAMP_SCOPE, a stamped play only): why acquire_scope answers what it does, read
         * before it moves the stream's epoch / lap marks -- forced (the record's own system fence), a lap of half the queue, or
         * a host epoch (a host wait or host write since the stream's last system acquire). Timing only: nothing below reads it. */
        char sys_why = '-';
        if (stamp) {
            if ((r.fence & kFenceAcquireSystem) != 0) sys_why = 'f';
            else if ((int64_t)idx - s->last_sys_acq >= (int64_t)(kQueuePackets / 2)) sys_why = 'l';
            else if (s->epoch != G().host_epoch.load(std::memory_order_acquire)) sys_why = 'e';
        }
        int acq = acquire_scope(s, idx, (r.fence & kFenceAcquireSystem) != 0);
        /* RADIANCE_AQL_ACQ: unset = every played packet keeps the acquire acquire_scope gives it.
         *   rule, rule-w  a packet haz_mark marked (TapeRec::noacq: no line it reads can be stale) plays its
         *         agent-scope acquire as none; a chained record (its argument slot is rewritten
         *         every play), the first packet behind packets this thread did not play (`foreign`)
         *         and a system acquire stay.
         *   none  EXPERIMENT ONLY, unsafe in general: every agent-scope acquire becomes none. */
        /* The rule is read only for a marked packet: only a pass recorded under it has marks, and a
         * change of the switch re-records (the epoch), so the stock replay costs one constant test. */
        /* Lever CHI (DRAFTER r53 form; fn4 aql_chi): a chained record that plays chained takes IKA's acquire drop too, when
         * haz_mark allows it (ikaok) and its argument slot's previous use (one ring ago) is older than the queue's last ordered
         * packet with an acquire (no scalar-cache line of the rewritten slot can be stale); the plain rule never drops a
         * chained record's acquire, as before. */
        const bool chi_ok = r.chain && chain && r.ika && r.ikaok && ika_on() && rad::fn4::aql_chi() >= 1 &&
                            (int64_t)idx - (int64_t)(s->mask + 1) < s->last_oacq;
        if (acq == HSA_FENCE_SCOPE_AGENT &&
            (aql_acq_none_() || (r.noacq && !r.chain && !foreign && aql_acq_mode() == 1) ||
             (r.ika && r.ikaok && (!r.chain || chi_ok) && !foreign && aql_acq_mode() == 1)))
            acq = HSA_FENCE_SCOPE_NONE;
        int rel = (r.fence & kFenceReleaseSystem) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
        /* Lever IKA: the kernel released its writes at agent scope before its waves ended, so the packet's own agent
         * release adds nothing; a packet a record or a ride completes keeps it (its signal orders other queues / the
         * host after it). */
        /* (lever CHI: a chained record fences itself only while its record is on, so only when it plays chained) */
        if (r.ika && rel == HSA_FENCE_SCOPE_AGENT && !done.handle && (!r.chain || chain)) rel = HSA_FENCE_SCOPE_NONE;
        if (rel < rel_min) rel = rel_min;
        /* A dispatch carrying a record keeps the bit: its completion must cover everything before
         * it on the queue, which an unordered dispatch's does not. A chained kernel behind another chained one
         * on this queue waits in its prologue instead. */
        bool ordered = foreign || !r.overlap || done.handle;
        /* Not while a plain packet may still run: a played plain kernel the overlap analysis let
         * start early (it touched nothing in flight) adds nothing to the counter, so a chained
         * kernel that reads its output and sits behind a chained one (a cache read beside a
         * collective, say) would wait for the chained blocks only. */
        if (chain && s->prev_chained && !s->plain_inflight && !foreign && !done.handle) ordered = false;
        if (stamp) {
            stamp->ordered = ordered;
            stamp->chained = chain;
            stamp->acq = (int8_t)acq;
            stamp->rel = (int8_t)rel;
            stamp->why = acq == HSA_FENCE_SCOPE_SYSTEM ? (sys_why == '-' ? '?' : sys_why) : '-';
        }
        const uint16_t h = header(HSA_PACKET_TYPE_KERNEL_DISPATCH, acq, rel, ordered);
        if (ordered && acq >= HSA_FENCE_SCOPE_AGENT) s->last_oacq = (int64_t)idx;   /* lever CHI */
        __atomic_store_n(reinterpret_cast<uint32_t*>(p), (uint32_t)h | ((uint32_t)r.pkt.setup << 16),
                         __ATOMIC_RELEASE);
        foreign = false;
        if (chain) s->chain_issued += blocks_of(p);
        s->prev_chained = chain;
        s->plain_inflight = ordered ? !chain : s->plain_inflight || !chain;
        s->wr = idx + 1;
        next = idx + 1;
        *out_idx = idx;
        if (++unrung >= kPlayRing) ring();
        return RAD_OK;
    }
};

/* One interrupt signal per thread for synchronous waits (see "host waits"). A signal is only
 * waited on by the thread that armed it, so two threads waiting on one queue do not share. */
hsa_signal_t thread_signal() {
    thread_local hsa_signal_t s{0};
    if (!s.handle && hsa_signal_create(0, 0, nullptr, &s) != HSA_STATUS_SUCCESS) s.handle = 0;
    return s;
}

/* ------------------------------------------------------------------ host waits
 *
 * A host wait blocks in the driver until the device completes. Every signal the host waits on is
 * an interrupt signal: when its packet completes, the packet processor posts the signal's event
 * and raises an interrupt, and the driver wakes the threads blocked on it. A wait costs one
 * syscall and one wake-up regardless of length, and never guesses the device's duration. The
 * cost is interrupt delivery, some tens of us; the engine hides it by keeping work queued behind
 * every point it waits on (the next step behind a step's end, independent layers behind a host
 * op's join), so the device is still busy when the host wakes.
 *
 * The wait goes to the driver directly. The runtime's blocking wait polls before it blocks,
 * burning a core for a short wait's whole length; the driver's event wait costs nothing until
 * the interrupt.
 *
 * No wake-up is lost. The driver counts each event's firings (its age), and a wait naming an age
 * returns at once if the event has fired since. Each thread keeps the age each event last woke it
 * at, so an interrupt between reading the signal and entering the driver ends the wait; a stale
 * age costs one early return.
 *
 * A fault ends every wait. A faulted queue never completes its signals, so every wait also names
 * the fault signal's event, which the queue-error callback fires. */

/* The age an event last woke this thread at; 1 is the driver's "never fired". */
uint64_t& seen_age(uint32_t ev) {
    thread_local std::vector<uint64_t> age;
    if (ev >= age.size()) age.resize((size_t)ev + 1, 1);
    return age[ev];
}

int host_wait(hsa_signal_t sig) {
    if (hsa_signal_load_scacquire(sig) != 0) {
        /* qwen-mem profiling kit GO22 (RADIANCE_HOST_TL): the thread blocks here (HW_ENTER) and wakes (HW_WAKE, after the loop) */
        const bool htl = htl_on();
        if (htl) htl_note(RAD_HTL_HW_ENTER, -1, 1, (int64_t)(sig.handle & 0x7fffffffffffull));
        struct HtlWake { bool on; uint64_t h; ~HtlWake() { if (on) htl_note(RAD_HTL_HW_WAKE, -1, 1, (int64_t)(h & 0x7fffffffffffull)); } } htl_wake{ htl, sig.handle };
        if (!interrupts(sig)) {
            device_set_error("a host wait on a signal that raises no interrupt");
            return RAD_E_DEVICE;
        }
        Stall st("a synchronisation");
        kfd_event_data ev[2] = {};
        ev[0].event_id = reinterpret_cast<const amd_signal_t*>(sig.handle)->event_id;
        ev[1].event_id = reinterpret_cast<const amd_signal_t*>(G().fault.handle)->event_id;
        do {
            if (G().faulted.load(std::memory_order_acquire)) return RAD_E_DEVICE;
            for (kfd_event_data& e : ev) e.signal_event_data.last_event_age = seen_age(e.event_id);
            kfd_ioctl_wait_events_args w{};
            w.events_ptr = (uint64_t)(uintptr_t)ev;
            w.num_events = 2;
            w.wait_for_all = 0;
            w.timeout = kStallMs;
            if (ioctl(G().kfd, AMDKFD_IOC_WAIT_EVENTS, &w) < 0) {
                if (errno == EINTR) continue;
                device_set_error("a host wait failed in the driver: %s", std::strerror(errno));
                return RAD_E_DEVICE;
            }
            for (const kfd_event_data& e : ev) seen_age(e.event_id) = e.signal_event_data.last_event_age;
            if (w.wait_result == KFD_IOC_WAIT_RESULT_TIMEOUT) st.check();
        } while (hsa_signal_load_scacquire(sig) != 0);
    }
    G().host_epoch.fetch_add(1, std::memory_order_acq_rel);
    return RAD_OK;
}

/* The arming store is silent: an ordinary store to an interrupt signal also fires its event,
 * which wakes nobody and costs a syscall. */
int stream_drain(Stream* s) {
    /* A pageable copy or a destroy behind a closed gate would wait for a barrier the host has not
     * released yet. */
    if (s->gates.load(std::memory_order_acquire) > 0) {
        device_set_error("a host wait on a queue at a closed gate: open the gate "
                         "(rad_gate_open) first");
        return RAD_E_STATE;
    }
    hsa_signal_t sig = thread_signal();
    if (!sig.handle) return RAD_E_DEVICE;
    hsa_signal_silent_store_relaxed(sig, 1);
    uint64_t idx = 0;
    RAD_TRY(barrier(s, hsa_signal_t{0}, sig, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, &idx));
    return host_wait(sig);
}

/* ------------------------------------------------------------------ where a pointer lives */

enum Loc : uint8_t { kDevLocal, kDevPeer, kHost, kPageable };

/* Per-thread cache of pointer locations. hsa_amd_pointer_info takes the runtime's global lock and
 * walks its allocation map; every copy asks about both ends, a few hundred queries per step on
 * the same dozen allocations, ~17 us of each rank thread's step.
 *
 * Only live allocations are cached, never "pageable": unknown memory may be registered later,
 * while a live allocation's kind cannot change. Which allocation an address belongs to changes
 * only by a free or unmap, and each of those in this backend bumps `g_loc_gen` first; entries of
 * an older generation are ignored. Ranges come from the runtime (sizeInBytes), so a hit equals the
 * call's answer. Reserved-but-unbacked addresses are not cached; their card is looked up per
 * page. */
struct LocHit {
    uintptr_t lo = 0, hi = 0;   /* the allocation's range, as the host addresses it */
    intptr_t  shift = 0;        /* agent address minus host address (pinned host memory) */
    uint64_t  owner = 0;        /* the owning card's agent handle; 0 for host memory */
    uint64_t  gen = 0;
};
constexpr int kLocWays = 16;
thread_local LocHit t_loc[kLocWays];
thread_local unsigned t_loc_next = 0;
std::atomic<uint64_t> g_loc_gen{1};

/* Invalidates every thread's cache. */
void loc_forget() { g_loc_gen.fetch_add(1, std::memory_order_acq_rel); }

void loc_keep(const void* host_base, size_t bytes, intptr_t shift, uint64_t owner, uint64_t gen) {
    if (!host_base || !bytes) return;
    LocHit& h = t_loc[t_loc_next++ % kLocWays];
    h.lo = (uintptr_t)host_base;
    h.hi = h.lo + bytes;
    h.shift = shift;
    h.owner = owner;
    h.gen = gen;
}

/* Host ranges this backend pinned itself (see "pinned host memory, in pieces"), ordered by base
 * so an interior address finds its range. `pool` is the host-pool allocation holding the range,
 * or null if it was locked in pieces. */
struct Pinned {
    int64_t len = 0;
    void* pool = nullptr;
};
std::mutex g_pinned_mu;
std::map<uintptr_t, Pinned> g_pinned;

bool pinned_range(const void* p, uintptr_t* lo, int64_t* len) {
    const uintptr_t a = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    auto it = g_pinned.upper_bound(a);
    if (it == g_pinned.begin()) return false;
    --it;
    if (a - it->first >= (uintptr_t)it->second.len) return false;
    if (lo) *lo = it->first;
    if (len) *len = it->second.len;
    return true;
}

Loc locate(const void* p, const Stream* s, const void** gpu) {
    *gpu = p;
    const uintptr_t a = (uintptr_t)p;
    const uint64_t gen = g_loc_gen.load(std::memory_order_acquire);
    for (const LocHit& h : t_loc) {
        if (h.gen != gen || a - h.lo >= h.hi - h.lo) continue;
        *gpu = (const void*)(a + (uintptr_t)h.shift);
        if (!h.owner) return kHost;
        return h.owner == s->agent.handle ? kDevLocal : kDevPeer;
    }
    /* Ranges pinned here are answered here: hsa_amd_pointer_info reports memory locked with
     * hsa_amd_memory_lock_to_pool as UNKNOWN (like pageable), although the lock mapped it on
     * every card at its own address. */
    uintptr_t plo = 0;
    int64_t plen = 0;
    if (pinned_range(p, &plo, &plen)) {
        loc_keep((const void*)plo, (size_t)plen, 0, 0, gen);
        return kHost;
    }
    hsa_amd_pointer_info_t info{};
    info.size = sizeof info;
    if (hsa_amd_pointer_info(const_cast<void*>(p), &info, nullptr, nullptr, nullptr) !=
        HSA_STATUS_SUCCESS)
        return kPageable;
    switch (info.type) {
        case HSA_EXT_POINTER_TYPE_LOCKED:
            *gpu = (const char*)info.agentBaseAddress + ((const char*)p - (const char*)info.hostBaseAddress);
            loc_keep(info.hostBaseAddress, info.sizeInBytes,
                     (intptr_t)((uintptr_t)info.agentBaseAddress - (uintptr_t)info.hostBaseAddress),
                     0, gen);
            return kHost;
        case HSA_EXT_POINTER_TYPE_HSA:
        case HSA_EXT_POINTER_TYPE_HSA_VMEM:
        case HSA_EXT_POINTER_TYPE_GRAPHICS: {
            hsa_device_type_t t;
            if (hsa_agent_get_info(info.agentOwner, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS)
                return kPageable;
            if (t == HSA_DEVICE_TYPE_CPU) {
                loc_keep(info.agentBaseAddress, info.sizeInBytes, 0, 0, gen);
                return kHost;
            }
            loc_keep(info.agentBaseAddress, info.sizeInBytes, 0, info.agentOwner.handle, gen);
            return info.agentOwner.handle == s->agent.handle ? kDevLocal : kDevPeer;
        }
        case HSA_EXT_POINTER_TYPE_IPC:
            return kDevPeer;
        case HSA_EXT_POINTER_TYPE_RESERVED_ADDR: {
            int d = 0;
            if (aql_vmem_device_of(p, &d) < 0) return kDevLocal;
            return d == s->ord ? kDevLocal : kDevPeer;
        }
        default:
            return kPageable;
    }
}

std::atomic<int64_t> g_pageable_bytes{0};

}  // namespace

void set_next_fence(uint8_t f) { t_next_fence = f; }

}  // namespace aql

/* ------------------------------------------------------------------ the backend */

namespace {

using namespace aql;

int a_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    int ord = 0;
    if (hipGetDevice(&ord) != hipSuccess || ord < 0 || ord >= (int)G().dev.size()) {
        device_set_error("rad_stream_create: no current device");
        return RAD_E_DEVICE;
    }
    const Dev& d = G().dev[(size_t)ord];
    auto s = std::make_unique<Stream>();
    s->ord = ord;
    s->agent = d.agent;
    /* fn4 (15.11.2026, qwen/build2/STALL.md): the build's phases timed; one built mid-run on a full card waited in the
     * driver for tens of seconds, so a build over a second names where. */
    const uint64_t t_q0 = steady_ns();
    if (hsa_queue_create(d.agent, kQueuePackets, HSA_QUEUE_TYPE_SINGLE, on_queue_error, s.get(),
                         UINT32_MAX, UINT32_MAX, &s->q) != HSA_STATUS_SUCCESS) {
        device_set_error("rad_stream_create: hsa_queue_create failed on device %d", ord);
        return RAD_E_DEVICE;
    }
    const uint64_t t_q1 = steady_ns();
    s->mask = s->q->size - 1;
    hsa_amd_profiling_set_profiler_enabled(s->q, 1);
    if (high_priority > 0) hsa_amd_queue_set_priority(s->q, HSA_AMD_QUEUE_PRIORITY_HIGH);
    else if (high_priority < 0) hsa_amd_queue_set_priority(s->q, HSA_AMD_QUEUE_PRIORITY_LOW);   /* fn4: a lane below compute */
    void* ka = nullptr;
    hsa_amd_memory_pool_t kpool = d.host_kargs ? G().host_fine : d.vram;
    hsa_agent_t kpeer = d.host_kargs ? d.agent : G().cpu;
    if (hsa_amd_memory_pool_allocate(kpool, (size_t)(s->mask + 2) * kKargSlot, 0, &ka) !=
            HSA_STATUS_SUCCESS ||
        hsa_amd_agents_allow_access(1, &kpeer, nullptr, ka) != HSA_STATUS_SUCCESS) {
        if (ka) hsa_amd_memory_pool_free(ka);   /* allocated, then refused access */
        hsa_queue_destroy(s->q);
        device_set_error("rad_stream_create: the kernel argument ring could not be placed in %s",
                         d.host_kargs ? "pinned host memory" : "VRAM the host can write");
        return RAD_E_DEVICE;
    }
    const uint64_t t_q2 = steady_ns();
    s->karg = static_cast<char*>(ka);
    s->hdp = d.host_kargs ? nullptr : d.hdp_flush;
    s->chain_ctr = reinterpret_cast<uint64_t*>(s->karg + (size_t)(s->mask + 1) * kKargSlot);
    *reinterpret_cast<volatile uint64_t*>(s->chain_ctr) = 0;
    _mm_sfence();
    void* bb = nullptr;
    if (hsa_amd_memory_pool_allocate(G().host_fine, kBounceBytes, 0, &bb) != HSA_STATUS_SUCCESS ||
        hsa_amd_agents_allow_access(1, &d.agent, nullptr, bb) != HSA_STATUS_SUCCESS) {
        hsa_amd_memory_pool_free(ka);
        hsa_queue_destroy(s->q);
        device_set_error("rad_stream_create: no pinned bounce buffer");
        return RAD_E_NOMEM;
    }
    s->bounce = static_cast<char*>(bb);
    {
        const uint64_t t_q3 = steady_ns();
        if (t_q3 - t_q0 > 1000000000ull)
            RAD_WARN("device: building a stream on device %d took %.1f s: the hardware queue %.1f s, its kernel-argument "
                     "ring (%s) %.1f s, its pinned bounce buffer %.1f s", ord, (double)(t_q3 - t_q0) / 1e9,
                     (double)(t_q1 - t_q0) / 1e9, d.host_kargs ? "pinned host memory" : "VRAM",
                     (double)(t_q2 - t_q1) / 1e9, (double)(t_q3 - t_q2) / 1e9);
    }
    note_alloc(ka, (int64_t)(s->mask + 2) * kKargSlot, -1);
    note_alloc(bb, kBounceBytes, -1);
    uint32_t slot = kMaxQueues;
    {
        std::lock_guard<std::mutex> lk(g_queue_slot_mu);
        if (!g_queue_free.empty()) {
            slot = g_queue_free.back();
            g_queue_free.pop_back();
        } else if (g_queue_next_slot < kMaxQueues) {
            slot = g_queue_next_slot++;
        }
        if (slot < kMaxQueues) s->id = g_queue_gen[slot]++ * kMaxQueues + slot;
    }
    if (slot >= kMaxQueues) {
        note_free(bb);
        note_free(ka);
        hsa_amd_memory_pool_free(bb);
        hsa_amd_memory_pool_free(ka);
        hsa_queue_destroy(s->q);
        device_set_error("rad_stream_create: more than %u streams live at once", kMaxQueues);
        return RAD_E_NOMEM;
    }
    g_queue_id_at[slot].store(s->id, std::memory_order_release);
    g_queue_by_id[slot].store(s->q, std::memory_order_release);
    size_t live = 0;
    {
        std::lock_guard<std::mutex> lk(G().streams_mu);
        G().streams.push_back(s.get());
        for (const Stream* x : G().streams) live += x->ord == ord ? 1 : 0;
    }
    /* lever WAITK's companion (DRAFTER round 49): RADIANCE_AQL_QLOG=1 logs each HSA queue the process creates, with the card's live
     * count (creation order decides which queues share a CP pipe: 4 a card map cleanly, 8 do not -- drafter/kit/mes r49d / r49g) */
    static const bool qlog = [] { const char* e = std::getenv("RADIANCE_AQL_QLOG"); return e && e[0] == '1'; }();
    if (qlog) std::fprintf(stderr, "aql: queue created card %d stream id %u slot %u hp %d (live on the card %zu)\n", ord, s->id, slot,
                           high_priority, live);
    *out = (RadStream)s.release();
    return RAD_OK;
}

void a_stream_destroy(RadStream rs) {
    Stream* s = ours(rs);
    if (!s) return;
    /* Undrained (a closed gate, a fault), the queue may still be read by the card, and so may its
     * kernel argument ring: both are left allocated rather than freed under it. */
    if (const int rc = stream_drain(s); rc < 0) {
        RAD_WARN("device: a stream was destroyed with work it could not drain (%s); its queue and "
                 "argument ring stay allocated", rad_strerror(rc));
        return;
    }
    {
        std::lock_guard<std::mutex> lk(G().streams_mu);
        auto& v = G().streams;
        for (size_t i = 0; i < v.size(); ++i) if (v[i] == s) { v.erase(v.begin() + (long)i); break; }
    }
    g_queue_by_id[s->id % kMaxQueues].store(nullptr, std::memory_order_release);
    hsa_queue_destroy(s->q);
    {
        std::lock_guard<std::mutex> lk(g_queue_slot_mu);
        g_queue_free.push_back(s->id % kMaxQueues);
    }
    note_free(s->karg);
    note_free(s->bounce);
    hsa_amd_memory_pool_free(s->karg);
    hsa_amd_memory_pool_free(s->bounce);
    s->magic = 0;
    delete s;
}

int a_stream_sync(RadStream rs) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_stream_sync: not a stream of this backend"); return RAD_E_INVAL; }
    if (s->gates.load(std::memory_order_acquire) > 0) {
        device_set_error("rad_stream_sync: the queue waits at a closed gate, which only "
                         "rad_gate_open releases");
        return RAD_E_STATE;
    }
    const int rc = stream_drain(s);
    if (rc < 0) device_set_error("rad_stream_sync: the queue on device %d faulted", s->ord);
    return rc;
}

/* ---- events.
 *
 * Each record takes a fresh signal. A signal is reused only when its record has completed and
 * every wait packet enqueued against it has been consumed. Reusing it earlier re-arms it under a
 * lagging waiter, which then waits on the newer record; that record can sit behind a wait on the
 * same lagging queue, a deadlock that two lanes joining each other every layer hit within a step.
 *
 * So each signal carries the (queue, packet index) of every wait naming it and returns to the
 * free list when both conditions hold. The host never blocks on this; the pool grows to the
 * number of records in flight. */
struct Sig {
    hsa_signal_t h{};
    bool         irq = false;                              /* an interrupt signal */
    hsa_agent_t  agent{};                                  /* where it was recorded */
    std::vector<std::pair<uint32_t, uint64_t>> waiters;    /* queue id, packet index */
    bool         stamped = false;                          /* its times not read yet (stamp_hold) */
    /* A prefetch DMA queue's list polls it (a_xp_list): the card whose queue, -1 for none, and the
     * list number the queue writes to its finish word once the engine is past the poll. A DMA
     * poll is no queue packet, so `waiters` cannot hold it. */
    std::atomic<int32_t>  xp_dev{-1};
    std::atomic<uint32_t> xp_list{0};
};

struct SigPool {
    std::mutex        mu;
    std::vector<Sig*> free[2];                             /* by irq */
    std::deque<Sig*>  retiring;                            /* in the order they were retired */
    std::unordered_map<uint64_t, Sig*> by_handle;
};

SigPool& pool() {
    static SigPool* p = new SigPool();
    return *p;
}

bool xp_list_finished(int ord, uint32_t k);

/* A signal at 0 can still be awaited: by a queue packet not yet consumed (`waiters`), or by a
 * prefetch DMA list that has not yet read it (`xp_dev`). Reused then, its next user's 1 would be
 * what that wait sees, and the wait would hang behind work that waits for it. */
bool reusable(const Sig* g) {
    if (g->stamped || hsa_signal_load_relaxed(g->h) != 0) return false;
    for (const auto& w : g->waiters) {
        hsa_queue_t* q = queue_of(w.first);
        if (q && hsa_queue_load_read_index_relaxed(q) <= w.second) return false;
    }
    const int32_t xd = g->xp_dev.load(std::memory_order_acquire);
    if (xd >= 0 && !xp_list_finished(xd, g->xp_list.load(std::memory_order_relaxed))) return false;
    return true;
}

/* Back to the free list: what held it is over. */
void sig_free(SigPool& p, Sig* g) {
    g->waiters.clear();
    g->xp_dev.store(-1, std::memory_order_relaxed);
    p.free[g->irq].push_back(g);
}

/* A signal for one record: an interrupt signal if the host waits on the event, else GPU_ONLY.
 * Only interrupt signals can end a host wait (see "host waits"), but each costs a driver event (a
 * process has a few thousand) and an interrupt per completion, wasted on events recorded dozens
 * of times a step and waited on only by queues. */
Sig* sig_get(bool irq) {
    SigPool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    /* Oldest first. Signals retire in record order, so the front is most likely done; popping
     * from the front costs a look or two, where a full walk reads every signal and waiter queue
     * from device-written memory. The walk is the fallback for when the front is not done (the
     * host plays a step while the card is still on the previous one). */
    while (p.free[irq].empty() && !p.retiring.empty() && reusable(p.retiring.front())) {
        Sig* g = p.retiring.front();
        p.retiring.pop_front();
        sig_free(p, g);
    }
    if (p.free[irq].empty()) {
        /* In place and in order, so the front stays the oldest. */
        size_t kept = 0;
        for (size_t i = 0; i < p.retiring.size(); ++i) {
            Sig* g = p.retiring[i];
            if (reusable(g)) {
                sig_free(p, g);
            } else {
                p.retiring[kept++] = g;
            }
        }
        p.retiring.resize(kept);
    }
    if (!p.free[irq].empty()) {
        Sig* g = p.free[irq].back();
        p.free[irq].pop_back();
        return g;
    }
    auto g = std::make_unique<Sig>();
    g->irq = irq;
    const hsa_status_t st = irq ? hsa_signal_create(0, 0, nullptr, &g->h)
                                : hsa_amd_signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &g->h);
    if (st != HSA_STATUS_SUCCESS || (irq && !interrupts(g->h))) return nullptr;
    p.by_handle[g->h.handle] = g.get();
    return g.release();
}

/* A stamp's times live in the signal until a reuse overwrites them, so a record's or a ride's
 * signal a stamp shares stays out of the free list until they are read. */
void stamp_hold(hsa_signal_t h, bool on) {
    SigPool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    auto it = p.by_handle.find(h.handle);
    if (it != p.by_handle.end()) it->second->stamped = on;
}

void sig_retire(Sig* g) {
    SigPool& p = pool();
    std::lock_guard<std::mutex> lk(p.mu);
    p.retiring.push_back(g);
}

struct Event {
    uint64_t   magic = kEventMagic;
    Sig*       cur = nullptr;           /* the latest record; null before the first */
    bool       local = false;           /* RAD_EVENT_LOCAL: the record releases card-wide */
    bool       host = false;            /* RAD_EVENT_HOST_WAIT: the host may synchronise on it */
    std::mutex mu;
};

inline Event* ev_of(RadEvent e) {
    Event* p = static_cast<Event*>(e);
    return (p && p->magic == kEventMagic) ? p : nullptr;
}

int a_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    Event* e = new (std::nothrow) Event();
    if (!e) return RAD_E_NOMEM;
    e->local = (flags & RAD_EVENT_LOCAL) != 0;
    e->host = (flags & RAD_EVENT_HOST_WAIT) != 0;
    *out = (RadEvent)e;
    return RAD_OK;
}

/* The signal stays in the pool until the waits naming it are consumed. */
void a_event_destroy(RadEvent re) {
    Event* e = ev_of(re);
    if (!e) return;
    Sig* g = nullptr;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        g = e->cur;
        e->cur = nullptr;
        e->magic = 0;
    }
    if (g) sig_retire(g);
    delete e;
}

/* A fresh signal armed for one record of `e` on `s`, plus the release scope the record needs. The
 * caller puts it on a packet, then passes it to record_adopt. */
Sig* record_arm(Event* e, Stream* s, int* rel) {
    Sig* g = sig_get(e->host);
    if (!g) return nullptr;
    hsa_signal_silent_store_relaxed(g->h, 1);
    g->agent = s->agent;
    /* A local event releases at agent scope, which its L2 already satisfies. System scope waits
     * for every in-flight write to host memory: up to tens of us while the link streams weights. */
    *rel = e->local ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_SYSTEM;
    return g;
}

/* The record carrying `g` is enqueued: it becomes the event's latest, and the previous signal
 * retires to the pool. */
void record_adopt(Event* e, Sig* g) {
    Sig* old = nullptr;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        old = e->cur;
        e->cur = g;
    }
    if (old) sig_retire(old);
}

int a_event_record(RadEvent re, RadStream rs) {
    Event* e = ev_of(re);
    Stream* s = ours(rs);
    if (!e || !s) { device_set_error("rad_event_record: null or foreign argument"); return RAD_E_INVAL; }
    if (capturing()) {
        TapeRec r;
        r.kind = kTapeRecord;
        r.s = s;
        r.ev = re;
        t_tape->rec.push_back(r);
    }
    int rel = HSA_FENCE_SCOPE_NONE;
    Sig* g = record_arm(e, s, &rel);
    if (!g) { device_set_error("rad_event_record: no signal could be made"); return RAD_E_DEVICE; }
    uint64_t idx = 0;
    const int rc = barrier(s, hsa_signal_t{0}, g->h, HSA_FENCE_SCOPE_NONE, rel, &idx);
    if (rc < 0) return rc;               /* the queue faulted; the signal stays armed and unused */
    record_adopt(e, g);
    return RAD_OK;
}

/* qwen-amd decode-fusion lane fix TC-a (rad_memcpy_async_rec): the event's armed signal rides on the copy's dispatch -- a blit kernel
 * on `rs` -- instead of a barrier packet behind it. Only where the copy is one plain dispatch onto `rs` (device / pinned memory, no
 * capture, no ride pending); the carrier keeps its barrier bit (a dispatch with a completion signal keeps it), so the signal covers
 * everything before it, as the barrier's would; its release goes to the record's scope (system for a host-waited event). Elsewhere, or
 * when the copy did not take the ride, the copy and today's record. */
int a_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream rs);
int a_memcpy_rec(void* dst, const void* src, int64_t bytes, RadStream rs, RadEvent re) {
    Event* e = ev_of(re);
    Stream* s = ours(rs);
    if (!e || !s) { device_set_error("rad_memcpy_async_rec: null or foreign argument"); return RAD_E_INVAL; }
    const void* gd = nullptr;
    const void* gs = nullptr;
    const bool plain = bytes > 0 && !capturing() && locate(dst, s, &gd) != kPageable && locate(src, s, &gs) != kPageable;
    if (plain) {
        int rel = HSA_FENCE_SCOPE_NONE;
        Sig* g = record_arm(e, s, &rel);
        if (g) {
            s->lock();
            const bool busy = s->ride.handle != 0;
            if (!busy) { s->ride = g->h; s->ride_sys = rel == HSA_FENCE_SCOPE_SYSTEM; }
            s->unlock();
            if (!busy) {
                const int rc = a_memcpy_async(dst, src, bytes, rs);
                s->lock();
                const bool taken = s->ride.handle != g->h.handle;
                if (!taken) { s->ride.handle = 0; s->ride_sys = false; }
                s->unlock();
                if (rc < 0) return rc;
                if (taken) {
                    record_adopt(e, g);
                    static std::atomic<int> said{0};
                    if (!said.exchange(1, std::memory_order_relaxed))
                        std::fprintf(stderr, "aql: fix TC-a: an event record rides on its copy's dispatch (no barrier packet; %s release)\n",
                                     rel == HSA_FENCE_SCOPE_SYSTEM ? "system" : "agent");
                    return RAD_OK;
                }
                /* the copy went out without the ride (another path): the record as today, behind it */
                hsa_signal_silent_store_relaxed(g->h, 0);
                sig_retire(g);
                return a_event_record(re, rs);
            }
            hsa_signal_silent_store_relaxed(g->h, 0);
            sig_retire(g);
        }
    }
    const int rc = a_memcpy_async(dst, src, bytes, rs);
    return rc < 0 ? rc : a_event_record(re, rs);
}

/* Lever WAITK (DRAFTER track 21.11.2026 round 49; RADIANCE_AQL_WAITK, read once: 0 / unset = off, 1 = event waits, 2 = + ride waits):
 * a wait whose signal is not yet 0 when it is enqueued gets a one-wave wait kernel (aql_blit.hip aql_wait_signal) on the same stream
 * AHEAD of its barrier-AND, which then stays exactly as without the lever (packet, acquire scope, `waiters`): the barrier is processed
 * after the kernel completes, so its dependency is already met. Why: a barrier-AND whose dependency is pending slows every packet of the
 * other queues on its CP pipe by ~+40 us (FINDINGS DRAFTER note 00:18 21.11.; drafter/kit/mes). Not while a tape is captured (the
 * recorded wait kernel would poll a retired signal at play; a played tape calls a_event_wait, which adds it then). Scheduling only:
 * every kernel's bytes are unchanged.
 * tp8 loop W1 (DECODE review): the kernel goes out as a kFenceAside packet (aql.h) -- without it, it was an ordinary dispatch, so
 * (a) it took the system acquire owed after a host wait / a lap (acquire_scope) from the next real packet, which then ran at agent
 * scope: host writes made between this wait's enqueue and that packet's were no longer covered; (b) it would complete a ride pending
 * on the stream (the reason for the round-49 form's skip, now dropped: an aside packet leaves the ride to the next real dispatch,
 * as the barrier does). One stderr line a minute (at most) counts what the lever did, so a card run can read that it acted. */
std::atomic<int> g_waitk_test{-1};
std::atomic<int64_t> g_waitk_kernels{0}, g_waitk_met{0}, g_waitk_captured{0};
int waitk_mode() {
    static const int m = [] {
        const char* e = std::getenv("RADIANCE_AQL_WAITK");
        const int v = waitk_mode_of(e);
        if (v > 0) std::fprintf(stderr, "aql: wait-ahead kernels on (RADIANCE_AQL_WAITK=%s: mode %d, %s)\n", e, v,
                                v >= 2 ? "event and ride waits" : "event waits");
        return v;
    }();
    const int t = g_waitk_test.load(std::memory_order_relaxed);
    if (t >= 0) return t;
    /* Qwen loop round 64: fn4 aql_waitk, read at every wait so a start A / Bs the lever in process (the DS line's tp8 loop W1s form);
     * it starts at RADIANCE_AQL_WAITK by this same parse (fn4_switch.cpp env_aql_waitk), so without a POST it is m. */
    (void)m;
    const int sw = rad::fn4::aql_waitk();
    return sw <= 0 ? 0 : sw >= 2 ? 2 : 1;
}
void waitk_line(int mode) {
    using clk = std::chrono::steady_clock;
    static std::atomic<int64_t> next_ms{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count();
    int64_t n = next_ms.load(std::memory_order_relaxed);
    if (now < n || !next_ms.compare_exchange_strong(n, now + 60000, std::memory_order_relaxed)) return;
    if (n == 0) return;                               /* the first wait arms the minute */
    std::fprintf(stderr, "aql: WAITK %d since start: %lld wait kernels, %lld waits met at enqueue, %lld in a tape capture (tp8 loop W1)\n",
                 mode, (long long)g_waitk_kernels.load(std::memory_order_relaxed),
                 (long long)g_waitk_met.load(std::memory_order_relaxed),
                 (long long)g_waitk_captured.load(std::memory_order_relaxed));
}
void wait_ahead(Stream* s, hsa_signal_t h, int need) {
    const int mode = waitk_mode();
    if (mode < need || !h.handle) return;
    const int plan = waitk_plan(mode, need, capturing(), (int64_t)hsa_signal_load_relaxed(h));
    if (plan == kWaitkOff) {
        g_waitk_captured.fetch_add(1, std::memory_order_relaxed);
    } else if (plan == kWaitkMet) {
        g_waitk_met.fetch_add(1, std::memory_order_relaxed);
    } else {
        const void* v = (const void*)&reinterpret_cast<const amd_signal_t*>(h.handle)->value;
        set_next_fence(kFenceAside);
        const int rc = rad_aql_blit_wait(v, s);
        set_next_fence(0);
        if (rc == 0) g_waitk_kernels.fetch_add(1, std::memory_order_relaxed);
    }
    waitk_line(mode);
}

/* The event lock is held across the enqueue so the signal cannot retire before this wait is
 * noted against it. */
int a_event_wait(RadStream rs, RadEvent re) {
    Event* e = ev_of(re);
    Stream* s = ours(rs);
    if (!e || !s) { device_set_error("rad_event_wait: null or foreign argument"); return RAD_E_INVAL; }
    if (capturing()) {
        TapeRec r;
        r.kind = kTapeWait;
        r.s = s;
        r.ev = re;
        t_tape->rec.push_back(r);
    }
    std::lock_guard<std::mutex> lk(e->mu);
    if (!e->cur) return RAD_OK;               /* never recorded: nothing to wait for */
    uint64_t idx = 0;
    /* A producer on this card wrote through the shared L2, so agent scope suffices; another card
     * or the host needs system scope. */
    const int acq = e->cur->agent.handle == s->agent.handle ? HSA_FENCE_SCOPE_AGENT
                                                            : HSA_FENCE_SCOPE_SYSTEM;
    wait_ahead(s, e->cur->h, 1);   /* lever WAITK */
    RAD_TRY(barrier(s, e->cur->h, hsa_signal_t{0}, acq, HSA_FENCE_SCOPE_NONE, &idx));
    e->cur->waiters.emplace_back(s->id, idx);
    return RAD_OK;
}

int a_event_query(RadEvent re) {
    Event* e = ev_of(re);
    if (!e) return RAD_E_INVAL;
    std::lock_guard<std::mutex> lk(e->mu);
    if (!e->cur) return 1;
    return hsa_signal_load_scacquire(e->cur->h) == 0 ? 1 : 0;
}

/* Only an event made for host waits can be synchronised: its records carry interrupt signals. */
int a_event_sync(RadEvent re) {
    Event* e = ev_of(re);
    if (!e) return RAD_E_INVAL;
    if (!e->host) {
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT, so its "
                         "records raise no interrupt a host wait could block on");
        return RAD_E_INVAL;
    }
    hsa_signal_t sig;
    {
        std::lock_guard<std::mutex> lk(e->mu);
        if (!e->cur) return RAD_OK;
        sig = e->cur->h;
    }
    return host_wait(sig);
}

/* The next dispatch on every queue acquires at system scope, as after a host wait. */
void a_host_wrote(void) { G().host_epoch.fetch_add(1, std::memory_order_acq_rel); }

/* ---- recorded passes: the calls. See "recorded passes" above. */

inline Tape* tape_of(RadTape t) {
    Tape* p = static_cast<Tape*>(t);
    return (p && p->magic == kTapeMagic) ? p : nullptr;
}

/* Destroyed tapes whose plays may still be queued. */
std::mutex         g_tape_mu;
std::vector<Tape*> g_tape_retired;

/* Whether every packet of the tape's latest play has completed (or its queue is gone): a packet
 * kReserveMargin past it has launched, which proves it as in reserve(). */
bool tape_idle(const Tape* t) {
    for (const auto& l : t->last) {
        hsa_queue_t* q = queue_of(l.first);
        if (q && hsa_queue_load_read_index_scacquire(q) < l.second + kReserveMargin) return false;
    }
    return true;
}

void tape_free(Tape* t) {
    note_free(t->karg);
    if (t->karg) hsa_amd_memory_pool_free(t->karg);
    t->magic = 0;
    delete t;
}

void tape_reap() {
    std::lock_guard<std::mutex> lk(g_tape_mu);
    for (size_t i = 0; i < g_tape_retired.size();) {
        if (tape_idle(g_tape_retired[i])) {
            tape_free(g_tape_retired[i]);
            g_tape_retired[i] = g_tape_retired.back();
            g_tape_retired.pop_back();
        } else {
            ++i;
        }
    }
}

int a_tape_begin(void) {
    if (t_tape) { device_set_error("rad tape: a capture is already open on this thread"); return RAD_E_STATE; }
    t_tape = new (std::nothrow) Tape();
    t_tape_pause = 0;
    if (htl_on()) htl_note(RAD_HTL_TAPE_B, -1, 0, 0);   /* qwen-mem kit GO22b */
    return t_tape ? RAD_OK : RAD_E_NOMEM;
}

int a_tape_mark(void) { return t_tape ? (int)t_tape->rec.size() : RAD_E_STATE; }

void a_tape_pause(int on) {
    if (on) ++t_tape_pause;
    else if (t_tape_pause > 0) --t_tape_pause;
}

/* Moves the argument blocks to the tape's card, into the memory the stream ring uses there: VRAM
 * the host writes through the BAR, or pinned host memory without one. The packets are then final
 * except for the header. */
RadTape a_tape_end(int keep) {
    Tape* t = t_tape;
    t_tape = nullptr;
    t_tape_pause = 0;
    tape_reap();
    if (!t) return nullptr;
    if (!keep) { tape_free(t); return nullptr; }
    if (!t->bad.empty()) {
        device_set_error("the pass cannot be recorded: %s", t->bad.c_str());
        tape_free(t);
        return nullptr;
    }
    int ord = -1;
    for (const TapeRec& r : t->rec) {
        if (ord < 0) ord = r.s->ord;
        else if (r.s->ord != ord) {
            device_set_error("the pass cannot be recorded: it submits to devices %d and %d", ord,
                             r.s->ord);
            tape_free(t);
            return nullptr;
        }
    }
    if (!t->karg_host.empty()) {
        const Dev& d = G().dev[(size_t)ord];
        void* ka = nullptr;
        /* Padded by a slot: a chained kernel played from here reads its record's place
         * (RAD_CHAIN_KARG_OFF) past its own arguments. */
        hsa_amd_memory_pool_t pool = d.host_kargs ? G().host_fine : d.vram;
        hsa_agent_t peer = d.host_kargs ? d.agent : G().cpu;
        bool placed = hsa_amd_memory_pool_allocate(pool, t->karg_host.size() + kKargSlot, 0, &ka) ==
                          HSA_STATUS_SUCCESS &&
                      hsa_amd_agents_allow_access(1, &peer, nullptr, ka) == HSA_STATUS_SUCCESS;
        /* Qwen loop round 72, lever TKH (RADIANCE_AQL_TAPE_KARG_HOST=1, QUEUE Q151): where VRAM has no room for a tape's
         * argument block, the block goes to pinned host memory -- the form every card without a large BAR uses for all of
         * them (Dev::host_kargs) -- instead of the pass being refused. Why (q4pf / q4r1, gpu02, the release twin, cold 64k):
         * every 4,096-row piece key's SECOND sighting is recorded (Ctx::run_pass), its 1,505,328-byte block then fails
         * here ('could not be placed in VRAM', 148 times a rank in q4pf), so that prompt pays the capture for nothing
         * (interior step 495 / 506 ms vs 465-473 for the first and third sightings at aql_waitk 1) and the key is never
         * played. The packets and their arguments are the same bytes; only where the block lives. Unset: as before. */
        static const bool tkh = [] {
            const char* v = std::getenv("RADIANCE_AQL_TAPE_KARG_HOST");
            const bool on = v && std::atoi(v) > 0;
            if (on) RAD_WARN("device: RADIANCE_AQL_TAPE_KARG_HOST=1 (lever TKH) -- a recorded pass whose argument block finds no "
                             "room in VRAM keeps it in pinned host memory instead of being refused");
            return on;
        }();
        bool in_host = d.host_kargs;
        if (!placed && tkh && !d.host_kargs) {
            if (ka) hsa_amd_memory_pool_free(ka);
            ka = nullptr;
            pool = G().host_fine;
            peer = d.agent;
            placed = hsa_amd_memory_pool_allocate(pool, t->karg_host.size() + kKargSlot, 0, &ka) == HSA_STATUS_SUCCESS &&
                     hsa_amd_agents_allow_access(1, &peer, nullptr, ka) == HSA_STATUS_SUCCESS;
            in_host = true;
            static std::atomic<int> told{0};
            if (placed && told.fetch_add(1, std::memory_order_relaxed) == 0)
                RAD_WARN("device: lever TKH: a recorded pass's %zu bytes of kernel arguments found no room in VRAM; kept in "
                         "pinned host memory (said once)", t->karg_host.size());
        }
        if (!placed) {
            if (ka) hsa_amd_memory_pool_free(ka);
            device_set_error("the pass cannot be recorded: %zu bytes of kernel arguments could "
                             "not be placed in %s", t->karg_host.size(),
                             in_host ? "pinned host memory" : "VRAM");
            tape_free(t);
            return nullptr;
        }
        std::memcpy(ka, t->karg_host.data(), t->karg_host.size());
        _mm_sfence();
        t->karg = static_cast<char*>(ka);
        note_alloc(ka, (int64_t)t->karg_host.size(), -1);
        for (TapeRec& r : t->rec)
            if (r.kind == kTapeDispatch) r.pkt.kernarg_address = t->karg + r.karg_off;
    }
    {   /* qwen-mem kit GO22b: the kept tape's serial (the played stamps' 'tape' column) and its close on the host timeline */
        static std::atomic<uint64_t> serials{0};
        t->serial = serials.fetch_add(1, std::memory_order_relaxed) + 1;
        if (htl_on()) htl_note(RAD_HTL_TAPE_E, ord, (int)t->rec.size(), (int64_t)t->serial);
    }
    return t;
}

int a_tape_len(RadTape rt) {
    const Tape* t = tape_of(rt);
    return t ? (int)t->rec.size() : RAD_E_INVAL;
}

int a_tape_record(RadTape rt, int i, int* kind, uint32_t* queue) {
    const Tape* t = tape_of(rt);
    if (!t || i < 0 || i >= (int)t->rec.size()) return RAD_E_INVAL;
    const TapeRec& r = t->rec[(size_t)i];
    if (kind) *kind = r.kind == kTapeDispatch ? 0 : 1;
    if (queue) *queue = r.s->id;
    return RAD_OK;
}

int a_tape_set_overlap(RadTape rt, int i, int on) {
    Tape* t = tape_of(rt);
    if (!t || i < 0 || i >= (int)t->rec.size() || t->rec[(size_t)i].kind != kTapeDispatch)
        return RAD_E_INVAL;
    t->rec[(size_t)i].overlap = on ? 1 : 0;
    return RAD_OK;
}

int a_tape_rec_ika(RadTape rt, int i) {
    const Tape* t = tape_of(rt);
    if (!t || i < 0 || i >= (int)t->rec.size()) return RAD_E_INVAL;
    const TapeRec& r = t->rec[(size_t)i];
    /* 2: a chained record recorded self-acquiring by lever CHI (fn4 aql_chi; callers test > 0) */
    return r.kind == kTapeDispatch && r.ika ? (r.chain ? 2 : 1) : 0;
}

int a_tape_set_noacq(RadTape rt, int i, int on) {
    Tape* t = tape_of(rt);
    if (!t || i < 0 || i >= (int)t->rec.size() || t->rec[(size_t)i].kind != kTapeDispatch)
        return RAD_E_INVAL;
    /* bit 0: the acquire rule's mark (any kernel); bit 1: lever IKA's (only a self-acquiring kernel, TapeRec::ika) */
    t->rec[(size_t)i].noacq = (on & 1) ? 1 : 0;
    t->rec[(size_t)i].ikaok = (on & 2) ? 1 : 0;
    return RAD_OK;
}

/* ---- dispatch timestamps (RADIANCE_AQL_STAMP)
 *
 * RADIANCE_AQL_STAMP=N gives every dispatch of every Nth pass played on card 0 a completion signal,
 * into which the packet processor writes the dispatch's start and end (profiling is on on every
 * queue). Nothing else changes: PlayRun::put decides the barrier bit and the chain as without the
 * signal, so the queues run the pass as unstamped. A pass is the plays of one tape from its record
 * 0 on: Ctx::play_pass plays a pass in stretches between its host ops, and counting plays would
 * time stretches rather than passes. A dispatch a record or a ride already rides on is stamped
 * from that signal, held out of the pool until its times are read (stamp_hold).
 *
 * Nothing waits for the card: a later play on card 0 reads the signals that reached 0, in issue
 * order, and appends a line per dispatch to RADIANCE_AQL_STAMP_OUT (default
 * /tmp/radiance-stamps-<pid>.csv); exit waits briefly for the rest. */
constexpr size_t kStampSignals = 8192;

struct StampRow {
    hsa_signal_t h{};
    bool     own = false;           /* the stamp's signal, not a record's or a ride's */
    bool     ordered = false;
    bool     chained = false;
    uint32_t queue = 0;
    int      seq = 0;               /* its record in the tape */
    uint32_t play = 0;              /* the play of the pass that issued it */
    uint32_t records = 0;           /* the tape's length, which tells kinds of pass apart */
    uint64_t pass = 0;
    uint64_t kernel = 0;
    int8_t   acq = -1;              /* Qwen loop round 62: PlayStamp's acquire / release scope and system-acquire reason */
    int8_t   rel = -1;
    char     why = '-';
    bool     live = false;          /* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE): an issued (not played) dispatch */
    uint64_t issue_ns = 0;          /* ... and when the host published it (system timestamp domain, ns) */
    int      card = 0;              /* Qwen loop round 91 (RADIANCE_AQL_STAMP_RANKS): the card an issued dispatch ran on */
    uint64_t tape = 0;              /* qwen-mem kit GO22b: a played row's tape serial */
};

/* Qwen loop round 91 (RADIANCE_AQL_STAMP_RANKS=1, with STAMP_LIVE): card 0's stamps cannot show the peers -- a gather's
 * length includes waiting for the latest peer (r4d_ar_sp_rows.hip: one handshake before the receive copy), the MoE-output
 * reduce-scatter waits for the slowest rank's experts -- so under RANKS EVERY rank's thread stamps the dispatches it issues
 * on its own card in every Nth of ITS step windows (each thread counts its own windows; rank 0's are today's). Card 0's lines
 * stay in <STAMP_OUT>.live.csv / .passes.csv word for word; card c's go to <STAMP_OUT>.c<c>.live.csv / .c<c>.passes.csv
 * (the same columns, so every reader runs on base = <STAMP_OUT>.c<c> unchanged). A window's card = the first card its
 * thread issues a dispatch to; the times of card c's rows are read through card c's agent (the system timestamp domain on
 * every card, so the cards' lines share one clock). The signal pool is 4x and the drain thread is on under RANKS. Align
 * windows across cards by begin_ns (host time), not by pass id: a rank may run windows the others do not. Timing only;
 * unset = rank 0 alone, as before. */
constexpr int kStampCards = 16;

/* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE=N, QUEUE Q150): the passes card 0's rank thread ISSUES (not played from a tape:
 * a MIXED pass -- pass_key 0 --, a staged / first-sighting / recording pass, the AgentX form's > 2,048-row prefill pieces, the
 * decode after a non-last piece) had no device timeline: RADIANCE_AQL_STAMP times played passes only. Under STAMP_LIVE every
 * Nth step window of card 0's rank thread (Ctx::run_step on rank 0, rad_dev_stamp_live) gives each dispatch it issues on card
 * 0 a completion signal from the stamps' pool (or the ride the dispatch already carries) and notes the host time of its
 * publish; the lines go to <STAMP_OUT>.live.csv (pass,seq,queue,kernel,ordered,chained,issue_ns,start_ns,end_ns) and one line a
 * window to <STAMP_OUT>.passes.csv (pass,phase,n_seq,n_tok,begin_ns,end_ns,stamped,unstamped: the window's host begin / end
 * and how many of its issued dispatches carry a stamp; a played pass's window has 0). Times are the system timestamp domain
 * of the dispatch times, so issue -> start is the card's lag behind the host. Live pass ids start at kLivePassBase. Nothing
 * else changes: the barrier bit and the chain are decided as without the signal. Timing only; unset = no signal, no line. */
constexpr uint64_t kLivePassBase = 1ull << 40;
struct LiveStamp {
    bool         on = false;
    uint64_t     pass = 0;
    int          seq = 0;
    int          unstamped = 0;
    uint64_t     t0 = 0;
    int          phase = 0, n_seq = 0, n_tok = 0;
    hsa_signal_t spare{};           /* a pool signal taken for a dispatch that turned out to carry a ride */
    int          card = 0;          /* Qwen loop round 91: the window's card (-1 under RANKS until its first dispatch) */
};
thread_local LiveStamp t_live;
thread_local uint64_t  t_live_windows = 0;   /* Qwen loop round 91 (RANKS): this thread's own step windows */

struct Stamps {
    std::mutex   mu;
    int          every = 0;
    int          live = 0;           /* Qwen loop round 72: RADIANCE_AQL_STAMP_LIVE (every Nth step window of card 0's thread) */
    uint64_t     live_windows = 0;
    std::string  lpath, ppath;       /* <STAMP_OUT>.live.csv / .passes.csv */
    FILE*        lout = nullptr;     /* the drain thread's (or, without it, under mu) as `out` */
    bool         lout_failed = false;
    FILE*        pout = nullptr;     /* under mu, written by the issuing threads at a window's end */
    bool         pout_failed = false;
    /* Qwen loop round 91 (RADIANCE_AQL_STAMP_RANKS=1): every rank's own card; card c > 0 into <STAMP_OUT>.c<c>.live.csv /
     * .c<c>.passes.csv (lout_c the drain thread's, pout_c under mu, as lout / pout) */
    bool         ranks = false;
    /* qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_ALLCARDS=1, with RADIANCE_AQL_STAMP=N): every card's played passes, each card
     * counting its own (card c > 0: passes_c / tape_c / play_c, into <STAMP_OUT>.c<c>.csv = out_c, the format of card 0's file) */
    bool         allcards = false;
    uint64_t     passes_c[kStampCards] = {};
    const Tape*  tape_c[kStampCards] = {};
    uint32_t     play_c[kStampCards] = {};
    FILE*        out_c[kStampCards] = {};
    bool         out_c_failed[kStampCards] = {};
    FILE*        lout_c[kStampCards] = {};
    bool         lout_c_failed[kStampCards] = {};
    FILE*        pout_c[kStampCards] = {};
    bool         pout_c_failed[kStampCards] = {};
    /* Qwen loop round 62 (RADIANCE_AQL_STAMP_SCOPE=1): three more columns at the end of every line -- acq, rel (the packet's
     * acquire / release fence scope as played: 0 none, 1 agent, 2 system) and why (a system acquire's reason: f the record's
     * own system fence, l a lap of half the queue, e a host epoch = a host wait or host write since the stream's last system
     * acquire; - otherwise). Unset: the line format as before (other readers parse it by position). */
    bool         scope = false;
    std::string  path;
    FILE*        out = nullptr;
    bool         out_failed = false;
    bool         full_told = false;
    uint64_t     passes = 0;         /* begun on card 0 */
    const Tape*  tape = nullptr;     /* the pass being stamped, if one is */
    uint32_t     play = 0;
    std::vector<hsa_signal_t> free;
    size_t       made = 0;
    std::deque<StampRow> rows;       /* issued, times not read yet */
    std::unordered_map<uint64_t, std::string> names;
    /* tp8 loop D43 (RADIANCE_AQL_STAMP_DRAIN=1): a thread of its own reads the signals and writes the lines; the plays on
     * card 0 then only take signals. Unset: a play reads them (as before), on the issuing rank thread, before its first
     * packet. With the thread, `names` and `out` are the thread's alone until stamps_at_exit has joined it. */
    bool         drain_th = false;
    std::atomic<bool> th_stop{ false };
    std::thread  th;
};

void stamps_at_exit();
void stamps_drain_loop(Stamps* st);

Stamps& stamps() {
    static Stamps* st = [] {
        Stamps* x = new Stamps();
        const char* n = std::getenv("RADIANCE_AQL_STAMP");
        x->every = n ? std::max(0, std::atoi(n)) : 0;
        const char* o = std::getenv("RADIANCE_AQL_STAMP_OUT");
        x->path = o && *o ? std::string(o) : fmt("/tmp/radiance-stamps-%d.csv", (int)getpid());
        const char* lv = std::getenv("RADIANCE_AQL_STAMP_LIVE");   /* Qwen loop round 72 */
        x->live = lv ? std::max(0, std::atoi(lv)) : 0;
        if (x->live) {
            x->lpath = x->path + ".live.csv";
            x->ppath = x->path + ".passes.csv";
            RAD_WARN("device: RADIANCE_AQL_STAMP_LIVE=%d (Qwen loop round 72) -- every dispatch card 0's rank thread ISSUES in one "
                     "step window in %d is stamped, into %s; the windows into %s", x->live, x->live, x->lpath.c_str(),
                     x->ppath.c_str());
            const char* rk = std::getenv("RADIANCE_AQL_STAMP_RANKS");   /* Qwen loop round 91 */
            x->ranks = rk && std::atoi(rk) > 0;
            if (x->ranks)
                RAD_WARN("device: RADIANCE_AQL_STAMP_RANKS=1 (Qwen loop round 91) -- EVERY rank's thread stamps the dispatches it "
                         "issues on its own card in one of its step windows in %d; card c > 0 into %s.c<c>.live.csv / "
                         ".c<c>.passes.csv (card 0's files as before); pool %zu signals, drain thread on",
                         x->live, x->path.c_str(), kStampSignals * 4);
        }
        if (x->every || x->live) {
            if (x->every)
                RAD_WARN("device: RADIANCE_AQL_STAMP times every dispatch of one pass in %d on card 0, "
                         "into %s", x->every, x->path.c_str());
            const char* ac = std::getenv("RADIANCE_AQL_STAMP_ALLCARDS");   /* qwen-mem profiling kit GO22 */
            x->allcards = x->every && ac && std::atoi(ac) > 0;
            if (x->allcards)
                RAD_WARN("device: RADIANCE_AQL_STAMP_ALLCARDS=1 (qwen-mem profiling kit GO22) -- EVERY card's played passes are "
                         "stamped (one in %d of each card's own), card c > 0 into %s.c<c>.csv (card 0's file as before); pool %zu "
                         "signals, drain thread on", x->every, x->path.c_str(), kStampSignals * 4);
            const char* sc = std::getenv("RADIANCE_AQL_STAMP_SCOPE");   /* Qwen loop round 62: before the drain thread */
            x->scope = sc && std::atoi(sc) > 0;
            if (x->scope)
                RAD_WARN("device: RADIANCE_AQL_STAMP_SCOPE=1 (Qwen loop round 62) -- every line ends with acq,rel,why: the "
                         "packet's acquire / release scope as played (0 none, 1 agent, 2 system) and a system acquire's "
                         "reason (f forced, l lap, e host epoch)");
            /* tp8 loop D43: the reading off the plays' thread (the thread never calls stamps(): it is given x) */
            const char* d = std::getenv("RADIANCE_AQL_STAMP_DRAIN");
            x->drain_th = (d && std::atoi(d) > 0) || x->ranks || x->allcards;   /* Qwen loop round 91: RANKS reads off every rank's thread */
            if (x->drain_th) {
                x->th = std::thread(stamps_drain_loop, x);
                RAD_WARN("device: RADIANCE_AQL_STAMP_DRAIN=1 -- a thread of its own reads the stamps' signals and writes the "
                         "lines; card 0's plays only take signals (tp8 loop D43)");
            }
            std::atexit(stamps_at_exit);
        }
        return x;
    }();
    return *st;
}

bool stamps_file(Stamps& st) {
    if (st.out) return true;
    if (st.out_failed) return false;
    st.out = std::fopen(st.path.c_str(), "a");
    if (!st.out) {
        st.out_failed = true;
        RAD_WARN("device: RADIANCE_AQL_STAMP: %s cannot be opened (%s); the times are dropped",
                 st.path.c_str(), std::strerror(errno));
        return false;
    }
    std::fseek(st.out, 0, SEEK_END);
    if (std::ftell(st.out) == 0)   /* qwen-mem kit GO22b: + tape (the tape's serial) */
        std::fputs(st.scope ? "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records,acq,rel,why,tape\n"
                            : "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records,tape\n", st.out);
    return true;
}

/* A line's end: play and records, + Qwen loop round 62's scope columns under RADIANCE_AQL_STAMP_SCOPE. */
void stamps_line_end(const Stamps& st, const StampRow& w, FILE* of) {   /* qwen-mem profiling kit GO22: card c's file too; GO22b: + tape */
    if (st.scope) std::fprintf(of, ",%u,%u,%d,%d,%c,%" PRIu64 "\n", w.play, w.records, (int)w.acq, (int)w.rel, w.why, w.tape);
    else std::fprintf(of, ",%u,%u,%" PRIu64 "\n", w.play, w.records, w.tape);
}

const std::string& stamps_kernel(Stamps& st, uint64_t obj) {
    auto it = st.names.find(obj);
    if (it != st.names.end()) return it->second;
    std::string n;
    {
        std::lock_guard<std::mutex> nl(g_names_mu);
        auto k = g_names.find(obj);
        n = k != g_names.end() ? k->second : fmt("%#" PRIx64, obj);
    }
    if (n.find_first_of(",\"") != std::string::npos) {
        std::string q = "\"";
        for (char c : n) {
            if (c == '"') q += '"';
            q += c;
        }
        n = q + "\"";
    }
    return st.names.emplace(obj, std::move(n)).first->second;
}

uint64_t stamps_ns(uint64_t t) {
    return (uint64_t)((unsigned __int128)t * 1000000000u / G().ts_freq);
}

/* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE): the issued dispatches' file, opened as `out` is. */
bool stamps_lfile(Stamps& st) {
    if (st.lout) return true;
    if (st.lout_failed) return false;
    st.lout = std::fopen(st.lpath.c_str(), "a");
    if (!st.lout) {
        st.lout_failed = true;
        RAD_WARN("device: RADIANCE_AQL_STAMP_LIVE: %s cannot be opened (%s); the times are dropped",
                 st.lpath.c_str(), std::strerror(errno));
        return false;
    }
    std::fseek(st.lout, 0, SEEK_END);
    if (std::ftell(st.lout) == 0)
        std::fputs("pass,seq,queue,kernel,ordered,chained,issue_ns,start_ns,end_ns\n", st.lout);
    return true;
}

/* Qwen loop round 91 (RANKS): card c > 0's issued dispatches' file <STAMP_OUT>.c<c>.live.csv, opened as lout is (the
 * drain thread's alone); null when it cannot be opened (said once a card). */
FILE* stamps_lfile_c(Stamps& st, int c) {
    if (c <= 0 || c >= kStampCards) return nullptr;
    if (st.lout_c[c]) return st.lout_c[c];
    if (st.lout_c_failed[c]) return nullptr;
    const std::string p = fmt("%s.c%d.live.csv", st.path.c_str(), c);
    FILE* f = std::fopen(p.c_str(), "a");
    if (!f) {
        st.lout_c_failed[c] = true;
        RAD_WARN("device: RADIANCE_AQL_STAMP_RANKS: %s cannot be opened (%s); card %d's times are dropped", p.c_str(),
                 std::strerror(errno), c);
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0) std::fputs("pass,seq,queue,kernel,ordered,chained,issue_ns,start_ns,end_ns\n", f);
    st.lout_c[c] = f;
    return f;
}

void stamps_lflush(Stamps& st) {   /* Qwen loop round 91: card 0's live file and every card's */
    if (st.lout) std::fflush(st.lout);
    for (int c = 1; c < kStampCards; ++c)
        if (st.lout_c[c]) std::fflush(st.lout_c[c]);
}

/* The agent whose clock a row's times are read through: an issued row's own card under RANKS (round 91), else card 0. */
hsa_agent_t stamps_agent(const StampRow& w) {
    /* qwen-mem profiling kit GO22: a played row's card is 0 unless ALLCARDS stamped it on card c */
    const size_t c = w.card > 0 && (size_t)w.card < G().dev.size() ? (size_t)w.card : 0;
    return G().dev[c].agent;
}

/* qwen-mem profiling kit GO22 (ALLCARDS): card c > 0's played file <STAMP_OUT>.c<c>.csv, opened as out is (the drain thread's alone) */
FILE* stamps_file_c(Stamps& st, int c) {
    if (c <= 0 || c >= kStampCards) return nullptr;
    if (st.out_c[c]) return st.out_c[c];
    if (st.out_c_failed[c]) return nullptr;
    const std::string p = fmt("%s.c%d.csv", st.path.c_str(), c);
    FILE* f = std::fopen(p.c_str(), "a");
    if (!f) {
        st.out_c_failed[c] = true;
        RAD_WARN("device: RADIANCE_AQL_STAMP_ALLCARDS: %s cannot be opened (%s); card %d's played times are dropped", p.c_str(),
                 std::strerror(errno), c);
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0)
        std::fputs(st.scope ? "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records,acq,rel,why,tape\n"
                            : "pass,seq,queue,kernel,ordered,chained,start_ns,end_ns,play,records,tape\n", f);
    st.out_c[c] = f;
    return f;
}
void stamps_pflush(Stamps& st) {   /* card 0's played file and every card's (GO22) */
    if (st.out) std::fflush(st.out);
    for (int c = 1; c < kStampCards; ++c)
        if (st.out_c[c]) std::fflush(st.out_c[c]);
}

/* One finished row's line: a played dispatch's into `out` (the format as before), an issued one's (round 72) into `lout`
 * (card c > 0's under RANKS, round 91: into its own file). 1 = written to `out`, 2 = to a live file, 0 = no file. */
int stamps_write(Stamps& st, const StampRow& w, bool timed, const hsa_amd_profiling_dispatch_time_t& t) {
    if (w.live) {
        FILE* lf = w.card > 0 ? stamps_lfile_c(st, w.card) : (stamps_lfile(st) ? st.lout : nullptr);
        if (!lf) return 0;
        std::fprintf(lf, "%" PRIu64 ",%d,%u,%s,%d,%d,%" PRIu64 ",", w.pass, w.seq, w.queue,
                     stamps_kernel(st, w.kernel).c_str(), (int)w.ordered, (int)w.chained, w.issue_ns);
        if (timed) std::fprintf(lf, "%" PRIu64 ",%" PRIu64 "\n", stamps_ns(t.start), stamps_ns(t.end));
        else std::fputs(",\n", lf);
        return 2;
    }
    FILE* of = nullptr;
    if (w.card > 0) {   /* qwen-mem profiling kit GO22 (ALLCARDS): card c's played row into its own file */
        of = stamps_file_c(st, w.card);
    } else {
        if (!stamps_file(st)) return 0;
        of = st.out;
    }
    if (!of) return 0;
    std::fprintf(of, "%" PRIu64 ",%d,%u,%s,%d,%d,", w.pass, w.seq, w.queue,
                 stamps_kernel(st, w.kernel).c_str(), (int)w.ordered, (int)w.chained);
    if (timed) std::fprintf(of, "%" PRIu64 ",%" PRIu64, stamps_ns(t.start), stamps_ns(t.end));
    else std::fputc(',', of);
    stamps_line_end(st, w, of);
    return 1;
}

/* With st.mu held. Rows are read in issue order, so one still running holds back the rows after
 * it, which a later call reads. */
void stamps_read(Stamps& st, bool wait) {
    bool wrote = false, lwrote = false;
    while (!st.rows.empty()) {
        const StampRow w = st.rows.front();
        if (hsa_signal_load_scacquire(w.h) != 0 &&
            (!wait || G().faulted.load(std::memory_order_acquire) ||
             hsa_signal_wait_scacquire(w.h, HSA_SIGNAL_CONDITION_EQ, 0, G().ts_freq / 10,
                                       HSA_WAIT_STATE_ACTIVE) != 0))
            break;
        hsa_amd_profiling_dispatch_time_t t{};
        const bool timed = hsa_amd_profiling_get_dispatch_time(stamps_agent(w), w.h, &t) ==
                           HSA_STATUS_SUCCESS;
        if (w.own) st.free.push_back(w.h);
        else stamp_hold(w.h, false);
        st.rows.pop_front();
        const int f = stamps_write(st, w, timed, t);
        wrote = wrote || f == 1;
        lwrote = lwrote || f == 2;
    }
    if (wrote) stamps_pflush(st);
    if (lwrote) stamps_lflush(st);
}

/* tp8 loop D43 (RADIANCE_AQL_STAMP_DRAIN=1): stamps_read's work on a thread of its own, every ~0.5 ms. Why (loop FINDINGS
 * DECODE note 23:5x 19.11.): under the lock, a play's StampRun::begin read every signal that had reached 0 since the last
 * play on card 0 -- a profiling-time call, a kernel-name lookup and a CSV line each -- on the rank thread that was about to
 * write its first packet, so a pass that followed a few hundred stamped dispatches (a decode head after the tail, the
 * drafter and the query pass) started on the card only after that read: the stamped runs' 'release -> the head's first
 * kernel' (0.68-0.73 ms p50, lq198) is most likely that read (H: RADIANCE_PP_HEAD_PHASES's line in a stamped and an
 * unstamped start tells), not the engine's issue. Here the lock is held only to take the
 * finished rows off the queue and to give their signals back; the times are read and the lines written outside it.
 * The same rows, in the same order, the same line format. */
void stamps_drain_loop(Stamps* sp) {
    Stamps& st = *sp;
    std::vector<StampRow> got;
    while (!st.th_stop.load(std::memory_order_acquire)) {
        got.clear();
        {
            std::lock_guard<std::mutex> lk(st.mu);
            while (!st.rows.empty() && hsa_signal_load_scacquire(st.rows.front().h) == 0) {
                got.push_back(st.rows.front());
                st.rows.pop_front();
            }
        }
        if (got.empty()) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }
        /* Out of the pool until handed back below, so no play can reuse a signal before its times are read. */
        bool wrote = false, lwrote = false;
        for (const StampRow& w : got) {
            hsa_amd_profiling_dispatch_time_t t{};
            const bool timed = hsa_amd_profiling_get_dispatch_time(stamps_agent(w), w.h, &t) ==
                               HSA_STATUS_SUCCESS;
            const int f = stamps_write(st, w, timed, t);   /* Qwen loop round 72: played -> out, issued -> lout */
            wrote = wrote || f == 1;
            lwrote = lwrote || f == 2;
        }
        {
            std::lock_guard<std::mutex> lk(st.mu);
            for (const StampRow& w : got)
                if (w.own) st.free.push_back(w.h);
        }
        for (const StampRow& w : got)
            if (!w.own) stamp_hold(w.h, false);
        if (wrote) stamps_pflush(st);
        if (lwrote) stamps_lflush(st);
    }
}

void stamps_at_exit() {
    Stamps& st = stamps();
    if (st.th.joinable()) {   /* tp8 loop D43: the thread's last lines first; then the rest as before */
        st.th_stop.store(true, std::memory_order_release);
        st.th.join();
    }
    std::lock_guard<std::mutex> lk(st.mu);
    stamps_read(st, true);
    if (st.out) std::fclose(st.out);
    st.out = nullptr;
    st.out_failed = true;
    if (st.lout) std::fclose(st.lout);   /* Qwen loop round 72 */
    st.lout = nullptr;
    st.lout_failed = true;
    if (st.pout) std::fclose(st.pout);
    st.pout = nullptr;
    st.pout_failed = true;
    for (int c = 1; c < kStampCards; ++c) {   /* Qwen loop round 91 (RANKS) */
        if (st.out_c[c]) std::fclose(st.out_c[c]);   /* qwen-mem profiling kit GO22 (ALLCARDS) */
        st.out_c[c] = nullptr;
        st.out_c_failed[c] = true;
        if (st.lout_c[c]) std::fclose(st.lout_c[c]);
        st.lout_c[c] = nullptr;
        st.lout_c_failed[c] = true;
        if (st.pout_c[c]) std::fclose(st.pout_c[c]);
        st.pout_c[c] = nullptr;
        st.pout_c_failed[c] = true;
    }
}

/* Qwen loop round 91 (RANKS): the signal pool's size (4x under RANKS: four cards' windows draw from one pool). */
size_t stamps_cap(const Stamps& st) { return st.ranks || st.allcards ? kStampSignals * 4 : kStampSignals; }

/* ---- Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE): the issuing side. */
uint64_t live_sys_ns() {
    uint64_t t = 0;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &t);
    return stamps_ns(t);
}

/* ---- qwen-mem profiling kit GO22 (RADIANCE_HOST_TL=1, measurement only): the host timeline. The engine's step thread and
 * rank threads (engine.cpp, through rad_dev_htl) and this backend's own host waits (host_wait) and copy issues note point
 * events -- a kind (RAD_HTL_*, device.h), two ints, one 64-bit argument -- stamped in the system timestamp domain in ns (the
 * AQL stamps' clock), into a thread-local block handed to the profiling writer thread when 512 events or 20 ms old. Lines go to
 * RADIANCE_HOST_TL_OUT (default <RADIANCE_AQL_STAMP_OUT>.host.csv, else /tmp/radiance-htl-<pid>.csv):  t_ns,tid,kind,a,b,c
 * Timing only; unset: no event, no thread. The profiling writer also drains RADIANCE_AQL_STAMP_DMA's rings (dts_drain). */
struct HtlEv { uint64_t t; int32_t tid, kind, a, b; int64_t c; };
struct HtlState {
    std::mutex mu;
    std::vector<std::vector<HtlEv>> full;
    FILE* f = nullptr;
    bool f_tried = false;
};
std::string htl_path() {
    const char* o = std::getenv("RADIANCE_HOST_TL_OUT");
    if (o && *o) return o;
    const char* s = std::getenv("RADIANCE_AQL_STAMP_OUT");
    return s && *s ? fmt("%s.host.csv", s) : fmt("/tmp/radiance-htl-%d.csv", (int)getpid());
}
bool htl_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_HOST_TL");
        const bool v = e && *e && std::atoi(e) > 0;
        if (v)
            RAD_WARN("device: RADIANCE_HOST_TL=1 (qwen-mem profiling kit GO22) -- the host timeline: the step / rank threads' phases, "
                     "barriers and issue windows, every host wait (enter / wake) and every issued copy's bytes, on the AQL stamps' "
                     "clock, into %s", htl_path().c_str());
        return v;
    }();
    return on;
}
HtlState& htl_state() { static HtlState* h = new HtlState(); return *h; }
void prof_writer_start();
struct HtlLocal {
    std::vector<HtlEv> ev;
    uint64_t t_push = 0;
    int32_t tid = 0;
    void push() {
        if (ev.empty()) return;
        HtlState& h = htl_state();
        std::lock_guard<std::mutex> lk(h.mu);
        h.full.emplace_back(std::move(ev));
        ev = std::vector<HtlEv>();
        ev.reserve(512);
    }
    ~HtlLocal() { push(); }
};
thread_local HtlLocal t_htl;
void htl_note(int kind, int a, int b, int64_t c) {
    if (!htl_on() || !G().ts_freq) return;
    const uint64_t t = live_sys_ns();
    HtlLocal& L = t_htl;
    if (!L.tid) {
        L.tid = (int32_t)syscall(SYS_gettid);
        L.ev.reserve(512);
        L.t_push = t;
        prof_writer_start();
    }
    L.ev.push_back(HtlEv{ t, L.tid, kind, a, b, c });
    if (L.ev.size() >= 512 || t - L.t_push > 20000000ull) {
        L.push();
        L.t_push = t;
    }
}
bool htl_write() {
    HtlState& h = htl_state();
    std::vector<std::vector<HtlEv>> got;
    {
        std::lock_guard<std::mutex> lk(h.mu);
        got.swap(h.full);
    }
    if (got.empty()) return false;
    if (!h.f && !h.f_tried) {
        h.f_tried = true;
        h.f = std::fopen(htl_path().c_str(), "a");
        if (!h.f) RAD_WARN("device: RADIANCE_HOST_TL: %s cannot be opened (%s); the events are dropped", htl_path().c_str(), std::strerror(errno));
        else {
            std::fseek(h.f, 0, SEEK_END);
            if (std::ftell(h.f) == 0) std::fputs("t_ns,tid,kind,a,b,c\n", h.f);
        }
    }
    if (!h.f) return true;
    for (const auto& v : got)
        for (const HtlEv& e : v)
            std::fprintf(h.f, "%" PRIu64 ",%d,%d,%d,%d,%" PRId64 "\n", e.t, e.tid, e.kind, e.a, e.b, e.c);
    std::fflush(h.f);
    return true;
}
bool dts_drain();
/* The profiling writer: one thread for the host timeline's blocks and the DMA stamps' rings, every ~2 ms. */
struct ProfW { std::mutex m; std::thread th; std::atomic<bool> stop{ false }; bool started = false; };
ProfW& profw() { static ProfW* w = new ProfW(); return *w; }
void prof_writer_loop() {
    ProfW& w = profw();
    while (!w.stop.load(std::memory_order_acquire)) {
        bool any = dts_drain();
        any = htl_write() || any;
        if (!any) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}
void prof_at_exit() {
    ProfW& w = profw();
    if (w.th.joinable()) {
        w.stop.store(true, std::memory_order_release);
        w.th.join();
    }
    (void)dts_drain();   /* the exiting thread's own block was handed over by its thread_local's destructor */
    (void)htl_write();
    HtlState& h = htl_state();
    if (h.f) std::fflush(h.f);
}
void prof_writer_start() {
    ProfW& w = profw();
    std::lock_guard<std::mutex> lk(w.m);
    if (w.started) return;
    w.started = true;
    w.th = std::thread(prof_writer_loop);
    std::atexit(prof_at_exit);
}

/* Unset RANKS: card 0's thread, card 0 only (t_live.card stays 0). Under RANKS (round 91) a window's card is the first card
 * its thread issues a dispatch to (-1 until then); a dispatch to another card in the window is not stamped. */
bool live_on(int ord) {
    if (!t_live.on) return false;
    if (t_live.card < 0) t_live.card = ord;
    return ord == t_live.card;
}
void live_sig_spare(hsa_signal_t h) { t_live.spare = h; }   /* already set to 1; the next issued dispatch takes it */
void live_miss() { ++t_live.unstamped; }

/* A pool signal set to 1 for an issued dispatch of a stamped window (the thread's spare first); handle 0 when the pool is
 * spent (the window is then stamped in part, said once). */
hsa_signal_t live_sig_take() {
    if (t_live.spare.handle) {
        const hsa_signal_t h = t_live.spare;
        t_live.spare.handle = 0;
        return h;
    }
    Stamps& st = stamps();
    hsa_signal_t h{};
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.free.empty()) {
            h = st.free.back();
            st.free.pop_back();
        } else if (st.made < stamps_cap(st) &&
                   hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &h) == HSA_STATUS_SUCCESS) {
            ++st.made;
        } else if (!st.full_told) {
            st.full_told = true;
            RAD_WARN("device: RADIANCE_AQL_STAMP_LIVE: %zu signals are in flight; a window that finds them so is stamped in "
                     "part", st.made);
        }
    }
    if (h.handle) hsa_signal_silent_store_relaxed(h, 1);
    return h;
}

/* The row of an issued dispatch whose packet carries `h` (`own`: a pool signal, else a ride's, held until read). */
void live_note(hsa_signal_t h, bool own, uint32_t queue, uint64_t kernel, bool ordered, bool chained, uint64_t issue_ns) {
    StampRow w;
    w.h = h;
    w.own = own;
    w.ordered = ordered;
    w.chained = chained;
    w.queue = queue;
    w.seq = t_live.seq++;
    w.pass = t_live.pass;
    w.kernel = kernel;
    w.live = true;
    w.issue_ns = issue_ns;
    w.card = t_live.card > 0 ? t_live.card : 0;   /* Qwen loop round 91 (RANKS) */
    Stamps& st = stamps();
    std::lock_guard<std::mutex> lk(st.mu);
    st.rows.push_back(w);
}

/* qwen-mem profiling kit GO22: rad_dev_htl (RADIANCE_HOST_TL) */
void a_htl(int kind, int a, int b, long long c) { htl_note(kind, a, b, (int64_t)c); }

/* rad_dev_stamp_live: a step window of the calling thread opens (begin 1: phase / n_seq / n_tok of its batch) or closes
 * (begin 0: its line in the passes file). Every Nth window is stamped. */
void a_stamp_live(int begin, int phase, int n_seq, int n_tok) {
    Stamps& st = stamps();
    if (!st.live) return;
    if (begin) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.drain_th) stamps_read(st, false);
        const hsa_signal_t spare = t_live.spare;
        t_live = LiveStamp{};
        t_live.spare = spare;
        /* Qwen loop round 91 (RANKS): each thread counts its own windows (unset: only rank 0's thread comes here, the global
         * count as before) */
        const uint64_t nw = st.ranks ? ++t_live_windows : ++st.live_windows;
        if (nw % (uint64_t)st.live != 0) return;
        t_live.on = true;
        t_live.pass = kLivePassBase + nw;
        t_live.card = st.ranks ? -1 : 0;
        t_live.t0 = live_sys_ns();
        t_live.phase = phase;
        t_live.n_seq = n_seq;
        t_live.n_tok = n_tok;
        return;
    }
    if (!t_live.on) return;
    t_live.on = false;
    const uint64_t t1 = live_sys_ns();
    std::lock_guard<std::mutex> lk(st.mu);
    FILE** pf = &st.pout;
    bool* pfail = &st.pout_failed;
    std::string pp = st.ppath;
    if (st.ranks) {   /* Qwen loop round 91: card c > 0's windows into <STAMP_OUT>.c<c>.passes.csv; a window that issued nothing: no line */
        if (t_live.card < 0 || t_live.card >= kStampCards) return;
        if (t_live.card > 0) {
            pf = &st.pout_c[t_live.card];
            pfail = &st.pout_c_failed[t_live.card];
            pp = fmt("%s.c%d.passes.csv", st.path.c_str(), t_live.card);
        }
    }
    if (!*pf && !*pfail) {
        *pf = std::fopen(pp.c_str(), "a");
        if (!*pf) {
            *pfail = true;
            RAD_WARN("device: RADIANCE_AQL_STAMP_LIVE: %s cannot be opened (%s); the windows are dropped",
                     pp.c_str(), std::strerror(errno));
        } else {
            std::fseek(*pf, 0, SEEK_END);
            if (std::ftell(*pf) == 0)
                std::fputs("pass,phase,n_seq,n_tok,begin_ns,end_ns,stamped,unstamped\n", *pf);
        }
    }
    if (*pf) {
        std::fprintf(*pf, "%" PRIu64 ",%d,%d,%d,%" PRIu64 ",%" PRIu64 ",%d,%d\n", t_live.pass, t_live.phase,
                     t_live.n_seq, t_live.n_tok, t_live.t0, t1, t_live.seq, t_live.unstamped);
        std::fflush(*pf);
    }
}

/* The stamping of one play: a signal for each of its dispatches, taken up front so the play
 * takes the lock twice rather than once a dispatch. */
struct StampRun {
    bool     on = false;
    uint64_t pass = 0;
    uint32_t play = 0;
    uint32_t records = 0;
    int      card = 0;   /* qwen-mem profiling kit GO22 (ALLCARDS): the card the tape plays on */
    uint64_t tser = 0;   /* qwen-mem kit GO22b: the tape's serial */
    std::vector<hsa_signal_t> sig;
    size_t   used = 0;
    std::vector<StampRow> rows;

    void begin(const Tape* t, int from, int to) {
        Stamps& st = stamps();
        if (!st.every || from >= to) return;
        /* qwen-mem profiling kit GO22 (ALLCARDS): card c > 0's tapes too, each card counting its own passes; unset: card 0 only */
        const int ord = t->rec[(size_t)from].s->ord;
        if (ord != 0 && !(st.allcards && ord > 0 && ord < kStampCards)) return;
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.drain_th) stamps_read(st, false);   /* tp8 loop D43: with the drain thread, the thread reads them */
        uint64_t& passes = ord ? st.passes_c[ord] : st.passes;
        const Tape*& tape = ord ? st.tape_c[ord] : st.tape;
        uint32_t& plays = ord ? st.play_c[ord] : st.play;
        if (from == 0) {
            tape = ++passes % (uint64_t)st.every == 0 ? t : nullptr;
            plays = 0;
        }
        if (!tape || tape != t) return;
        size_t n = 0;
        for (int i = from; i < to; ++i) n += t->rec[(size_t)i].kind == kTapeDispatch;
        while (sig.size() < n) {
            hsa_signal_t h{};
            if (!st.free.empty()) {
                h = st.free.back();
                st.free.pop_back();
            } else if (st.made < stamps_cap(st) &&
                       hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &h) ==
                           HSA_STATUS_SUCCESS) {
                ++st.made;
            } else {
                break;
            }
            hsa_signal_silent_store_relaxed(h, 1);
            sig.push_back(h);
        }
        if (sig.size() < n) {
            tape = nullptr;
            if (!st.full_told) {
                st.full_told = true;
                RAD_WARN("device: RADIANCE_AQL_STAMP: %zu signals are in flight, pass %" PRIu64
                         " and any pass that finds them so are stamped in part", st.made, passes);
            }
        }
        on = true;
        pass = passes;
        play = plays++;
        records = (uint32_t)t->rec.size();
        card = ord;
        tser = t->serial;
    }
    PlayStamp* take(PlayStamp& ps) {
        if (!on || used == sig.size()) return nullptr;
        ps = PlayStamp{};
        ps.sig = sig[used++];
        return &ps;
    }
    void drop() { --used; }
    void note(const TapeRec& r, int seq, const PlayStamp& ps) {
        StampRow w;
        w.h = ps.sig;
        w.own = ps.sig.handle == sig[used - 1].handle;
        if (!w.own) --used;
        w.ordered = ps.ordered;
        w.chained = ps.chained;
        w.acq = ps.acq;
        w.rel = ps.rel;
        w.why = ps.why;
        w.queue = r.s->id;
        w.seq = seq;
        w.play = play;
        w.records = records;
        w.pass = pass;
        w.kernel = r.pkt.kernel_object;
        w.card = card;   /* qwen-mem profiling kit GO22 (ALLCARDS) */
        w.tape = tser;   /* qwen-mem kit GO22b */
        rows.push_back(w);
    }
    void end() {
        if (sig.empty()) return;
        Stamps& st = stamps();
        std::lock_guard<std::mutex> lk(st.mu);
        st.free.insert(st.free.end(), sig.begin() + (std::ptrdiff_t)used, sig.end());
        st.rows.insert(st.rows.end(), rows.begin(), rows.end());
    }
};

int a_tape_play(RadTape rt, int from, int to) {
    Tape* t = tape_of(rt);
    if (!t || from < 0 || to > (int)t->rec.size() || from > to) {
        device_set_error("rad tape: play of a null tape or of records [%d, %d)", from, to);
        return RAD_E_INVAL;
    }
    ++t_tape_pause;
    int rc = RAD_OK;
    PlayRun run;
    run.tape = t;
    StampRun stamp;
    stamp.begin(t, from, to);
    for (int i = from; i < to && rc >= 0; ++i) {
        const TapeRec& r = t->rec[(size_t)i];
        if (r.kind == kTapeDispatch) {
            /* A record directly after a dispatch on the same queue rides on the dispatch. The
             * kernel packet has the barrier bit, so its completion already means everything before
             * it is done, which is all the record's barrier packet would say; the completion signal
             * is decremented after the release fence, raised here to the record's scope. This
             * saves a packet between two kernels and signals waiters sooner. */
            const TapeRec* nx = i + 1 < to ? &t->rec[(size_t)i + 1] : nullptr;
            Event* ne = (nx && nx->kind == kTapeRecord && nx->s == r.s) ? ev_of(nx->ev) : nullptr;
            Sig* g = nullptr;
            int rel = HSA_FENCE_SCOPE_NONE;
            if (ne && !(g = record_arm(ne, r.s, &rel))) {
                device_set_error("rad tape: no signal could be made for a record");
                rc = RAD_E_DEVICE;
                break;
            }
            uint64_t idx = 0;
            PlayStamp ps;
            PlayStamp* sp = stamp.take(ps);
            rc = run.put(r, &idx, g ? g->h : hsa_signal_t{0}, rel, sp);
            if (rc < 0) {
                if (sp) stamp.drop();
                break;
            }
            if (sp) stamp.note(r, i, ps);
            bool found = false;
            for (auto& l : t->last)
                if (l.first == r.s->id) { l.second = idx; found = true; break; }
            if (!found) t->last.emplace_back(r.s->id, idx);
            if (g) {
                /* Ring before the event names the signal, as a_event_record does, since another
                 * queue may wait on it next. The event lock is taken with no queue held. */
                run.end();
                record_adopt(ne, g);
                ++i;
            }
            continue;
        }
        /* Event calls take the queue lock themselves, and a wait on another queue must not sit
         * behind packets this run has written but not announced. */
        run.end();
        rc = r.kind == kTapeRecord ? a_event_record(r.ev, (RadStream)r.s)
                                   : a_event_wait((RadStream)r.s, r.ev);
    }
    run.end();
    stamp.end();
    --t_tape_pause;
    return rc;
}

int a_tape_diff(RadTape ra, RadTape rb, char* why, int cap) {
    const Tape* a = tape_of(ra);
    const Tape* b = tape_of(rb);
    auto say = [&](int at, const std::string& m) {
        if (why && cap > 0) std::snprintf(why, (size_t)cap, "record %d: %s", at, m.c_str());
        return at;
    };
    if (!a || !b) return say(0, "a null tape");
    const size_t n = std::min(a->rec.size(), b->rec.size());
    auto kname = [](uint64_t obj) {
        std::lock_guard<std::mutex> nl(g_names_mu);
        auto it = g_names.find(obj);
        return it != g_names.end() ? it->second : fmt("%#" PRIx64, obj);
    };
    for (size_t i = 0; i < n; ++i) {
        const TapeRec& x = a->rec[i];
        const TapeRec& y = b->rec[i];
        if (x.kind != y.kind || x.s != y.s || x.ev != y.ev || x.fence != y.fence)
            return say((int)i, fmt("kind %d on queue %u against kind %d on queue %u", x.kind,
                                   x.s->id, y.kind, y.s->id));
        if (x.kind != kTapeDispatch) continue;
        hsa_kernel_dispatch_packet_t px = x.pkt, py = y.pkt;
        px.kernarg_address = py.kernarg_address = nullptr;
        if (std::memcmp(&px, &py, sizeof px) != 0)
            return say((int)i, fmt("kernel %s against %s, grid %ux%ux%u against %ux%ux%u",
                                   kname(x.pkt.kernel_object).c_str(),
                                   kname(y.pkt.kernel_object).c_str(), x.pkt.grid_size_x,
                                   x.pkt.grid_size_y, x.pkt.grid_size_z, y.pkt.grid_size_x,
                                   y.pkt.grid_size_y, y.pkt.grid_size_z));
        const size_t len = x.karg_len;
        if (len != y.karg_len ||
            std::memcmp(a->karg_host.data() + x.karg_off, b->karg_host.data() + y.karg_off, len) != 0) {
            size_t k = 0;
            while (k < len && k < y.karg_len &&
                   a->karg_host[x.karg_off + k] == b->karg_host[y.karg_off + k]) ++k;
            return say((int)i, fmt("kernel %s: its arguments differ at byte %zu",
                                   kname(x.pkt.kernel_object).c_str(), k));
        }
    }
    if (a->rec.size() != b->rec.size())
        return say((int)n, fmt("%zu records against %zu", a->rec.size(), b->rec.size()));
    return -1;
}

void a_tape_destroy(RadTape rt) {
    Tape* t = tape_of(rt);
    if (!t) return;
    {
        std::lock_guard<std::mutex> lk(g_tape_mu);
        g_tape_retired.push_back(t);
    }
    tape_reap();
}

int a_event_elapsed_ms(RadEvent ra, RadEvent rb, float* out) {
    Event* a = ev_of(ra);
    Event* b = ev_of(rb);
    if (!a || !b || !out) return RAD_E_INVAL;
    if (a == b) { *out = 0.0f; return a->cur ? RAD_OK : RAD_E_INVAL; }
    hsa_amd_profiling_dispatch_time_t ta{}, tb{};
    {
        std::scoped_lock lk(a->mu, b->mu);
        if (!a->cur || !b->cur) return RAD_E_INVAL;
        if (hsa_amd_profiling_get_dispatch_time(a->cur->agent, a->cur->h, &ta) != HSA_STATUS_SUCCESS ||
            hsa_amd_profiling_get_dispatch_time(b->cur->agent, b->cur->h, &tb) != HSA_STATUS_SUCCESS) {
            device_set_error("rad_event_elapsed_ms: no timestamps on the event packets");
            return RAD_E_DEVICE;
        }
    }
    *out = (float)((double)((int64_t)tb.end - (int64_t)ta.end) * 1e3 / (double)G().ts_freq);
    return RAD_OK;
}

/* ---- copies and fills */

int blit_copy(Stream* s, void* dst, const void* src, int64_t bytes, uint8_t fence) {
    set_next_fence(fence);
    const bool link = (fence & (kFenceAcquireSystem | kFenceReleaseSystem)) != 0;
    const int rc = rad_aql_blit_copy(dst, src, (uint64_t)bytes, s, link);
    set_next_fence(0);
    return rc < 0 ? RAD_E_DEVICE : RAD_OK;
}

/* Pageable memory is bounced through pinned memory and waited for, one bounce buffer at a time,
 * as HIP does. The bytes are counted (aql_pageable_bytes) because a pageable copy on the step
 * path is a host wait mid-step. */
int pageable_copy(Stream* s, void* dst, Loc ld, const void* src, Loc ls, int64_t bytes) {
    g_pageable_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (capturing() && t_tape->bad.empty())
        t_tape->bad = fmt("a copy of %lld bytes to or from pageable memory, which stages through "
                          "the host and waits", (long long)bytes);
    std::lock_guard<std::mutex> lk(s->bounce_mu);
    for (int64_t off = 0; off < bytes; off += (int64_t)kBounceBytes) {
        const int64_t n = std::min<int64_t>((int64_t)kBounceBytes, bytes - off);
        if (ls == kPageable && ld == kPageable) {
            std::memcpy((char*)dst + off, (const char*)src + off, (size_t)n);
        } else if (ls == kPageable) {
            /* The previous chunk's copy out of the bounce buffer must finish before the host
             * overwrites it. */
            RAD_TRY(stream_drain(s));
            std::memcpy(s->bounce, (const char*)src + off, (size_t)n);
            RAD_TRY(blit_copy(s, (char*)dst + off, s->bounce, n,
                              kFenceAcquireSystem | (ld == kDevLocal ? 0 : kFenceReleaseSystem)));
        } else {
            RAD_TRY(blit_copy(s, s->bounce, (const char*)src + off, n,
                              kFenceReleaseSystem | (ls == kDevLocal ? 0 : kFenceAcquireSystem)));
            RAD_TRY(stream_drain(s));
            std::memcpy((char*)dst + off, s->bounce, (size_t)n);
        }
    }
    if (ls == kPageable) RAD_TRY(stream_drain(s));
    return RAD_OK;
}

int a_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream rs) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_memcpy_async: not a stream of this backend"); return RAD_E_INVAL; }
    if (bytes == 0) return RAD_OK;
    if (bytes < 0) return RAD_E_INVAL;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const Loc ld = locate(dst, s, &gd);
    const Loc ls = locate(src, s, &gs);
    if (htl_on()) htl_note(RAD_HTL_COPY, s->ord, (int)ls * 4 + (int)ld, bytes);   /* qwen-mem profiling kit GO22 */
    if (ld == kPageable || ls == kPageable)
        return pageable_copy(s, ld == kPageable ? dst : (void*)gd, ld,
                             ls == kPageable ? src : gs, ls, bytes);
    const uint8_t fence = (ls != kDevLocal ? kFenceAcquireSystem : 0) |
                          (ld != kDevLocal ? kFenceReleaseSystem : 0);
    return blit_copy(s, (void*)gd, gs, bytes, fence);
}

int a_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch, int64_t width,
                      int64_t height, RadStream rs) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_memcpy_2d_async: not a stream of this backend"); return RAD_E_INVAL; }
    if (width == 0 || height == 0) return RAD_OK;
    if (width < 0 || height < 0 || dpitch < width || spitch < width) return RAD_E_INVAL;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const Loc ld = locate(dst, s, &gd);
    const Loc ls = locate(src, s, &gs);
    if (ld == kPageable || ls == kPageable) {
        /* Row by row through the 1-D path; no step-path caller copies pitched pageable memory. */
        for (int64_t r = 0; r < height; ++r)
            RAD_TRY(a_memcpy_async((char*)dst + r * dpitch, (const char*)src + r * spitch, width, rs));
        return RAD_OK;
    }
    const uint8_t fence = (ls != kDevLocal ? kFenceAcquireSystem : 0) |
                          (ld != kDevLocal ? kFenceReleaseSystem : 0);
    if (htl_on()) htl_note(RAD_HTL_COPY, s->ord, 16 + (int)ls * 4 + (int)ld, width * height);   /* qwen-mem profiling kit GO22 (2-D) */
    set_next_fence(fence);
    const int rc = rad_aql_blit_copy2d((void*)gd, (uint64_t)dpitch, gs, (uint64_t)spitch,
                                       (uint64_t)width, (uint64_t)height, s);
    set_next_fence(0);
    return rc < 0 ? RAD_E_DEVICE : RAD_OK;
}

/* No pageable form: the kernel reads the range list and the source in place, so both must be
 * card-reachable; bouncing them would put a host wait inside the copy. */
int a_memcpy_ranges_async(void* dst, const void* src, int64_t prefix, const RadCopyRange* ranges,
                          int n, RadStream rs) {
    Stream* s = ours(rs);
    if (!s) {
        device_set_error("rad_memcpy_ranges_async: not a stream of this backend");
        return RAD_E_INVAL;
    }
    if (prefix < 0 || (prefix & 15) || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async: prefix %lld (a multiple of 16), %d ranges",
                         (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const void* gr = ranges;
    const Loc ld = locate(dst, s, &gd);
    const Loc ls = locate(src, s, &gs);
    const Loc lr = n > 0 ? locate(ranges, s, &gr) : kDevLocal;
    if (ld == kPageable || ls == kPageable || lr == kPageable ||
        (((uintptr_t)gd | (uintptr_t)gs) & 15)) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p, ranges %p): every address must be one "
                         "the card reaches, and both bases 16-byte aligned", dst, src,
                         (const void*)ranges);
        return RAD_E_UNSUPPORTED;
    }
    if (htl_on()) {   /* qwen-mem profiling kit GO22: the range list's bytes when the host can read it (else -1 - n) */
        int64_t b = prefix;
        if (lr == kHost) for (int i = 0; i < n; ++i) b += ranges[i].bytes;
        else if (n > 0) b = -1 - (int64_t)n;
        htl_note(RAD_HTL_COPY, s->ord, 32 + (int)ls * 4 + (int)ld, b);
    }
    set_next_fence((ls != kDevLocal || lr != kDevLocal ? kFenceAcquireSystem : 0) |
                   (ld != kDevLocal ? kFenceReleaseSystem : 0));
    const int rc = rad_aql_blit_ranges((void*)gd, gs, (uint64_t)prefix, (const RadCopyRange*)gr,
                                       n, s);
    set_next_fence(0);
    return rc < 0 ? RAD_E_DEVICE : RAD_OK;
}

/* ---- the DMA lane: a card's own SDMA queue ------------------------------------------------------
 *
 * Copy lists go to the card's DMA engine through this backend's own queue, not the runtime's copy
 * call. On gfx1201, 1.3 MB host->card copies beside a VRAM-saturating kernel stream: this queue
 * moves 28.7 GB/s (the link) at no cost to the kernels; the runtime's copy moves 22.0 GB/s and
 * slows them 8%; copy kernels get 2.3 GB/s. From gfx10 on the runtime brackets every copy with a
 * write-back and invalidation of the whole L2, two flushes per copy under the running GEMMs. Here
 * a list is one wait, its copies and one write; the two barriers ordering the list on its AQL
 * stream handle the caches.
 *
 * The queue is the driver's user-mode SDMA queue (AMDKFD_IOC_CREATE_QUEUE), whose buffers must
 * meet rules the runtime's allocations do not: the write pointer must start a one-page GTT buffer
 * of this card (the scheduler firmware pins it into the GART), and the ring must be a buffer of
 * exactly its own size. Both are allocated here with the thunk's driver calls, at an address
 * reserved in this process so CPU and card share it, and CPU-mapped through the render node the
 * thunk bound to the process's GPU address space (the only file the driver lets map such a
 * buffer).
 *
 * Engine 0 only: a second engine in the same direction adds nothing (the link is the bound) and
 * slowed a VRAM-bound kernel stream 40%. */
constexpr uint32_t kSdmaCopy     = 1;            /* COPY, sub-op LINEAR */
constexpr uint32_t kSdmaFence    = 5;
constexpr uint32_t kSdmaPoll     = 8;            /* POLL_REGMEM */
constexpr uint64_t kSdmaMaxCopy  = 0x3fffe0;     /* the largest count a linear copy carries */
constexpr uint64_t kDmaRingBytes = (uint64_t)1 << 20;
constexpr size_t   kDoorbellPage = 8192;         /* 1024 64-bit doorbells a process */
/* The link gate is a signal that only counts down: each hold and each release is a barrier packet
 * on the holding stream whose completion decrements it, so the value is odd exactly while held,
 * and the engine polls its low bit. Starts even and far from zero. */
constexpr int64_t  kGateStart    = (int64_t)1 << 62;
/* A yielding list checks the gate every 1 MiB. A check costs the engine ~2 us wherever the word
 * lives, 5% of its rate, and a hold starting mid-list shares the link for 36 us at most. 2 MiB
 * made prefill slower; 256 KiB made the checks cost 17%. */
constexpr uint64_t kYieldBytes   = (uint64_t)1 << 20;

/* The create-queue request in the current driver layout, not the build headers'. Selecting the
 * SDMA engine (queue type 4, sdma_engine_id) needs KFD ioctl 1.17, but build headers can be older
 * (Ubuntu 24.04's <linux/kfd_ioctl.h> is 1.14, which lacks both fields). The driver copies as many
 * bytes as the ioctl number encodes and zero-fills or drops the rest, so every driver gets this
 * form; one older than 1.17 refuses the queue type and the lane reports that. */
struct KfdCreateQueue {
    uint64_t ring_base_address, write_pointer_address, read_pointer_address, doorbell_offset;
    uint32_t ring_size, gpu_id, queue_type, queue_percentage, queue_priority, queue_id;
    uint64_t eop_buffer_address, eop_buffer_size, ctx_save_restore_address;
    uint32_t ctx_save_restore_size, ctl_stack_size, sdma_engine_id, metadata_ring_size;
};
static_assert(sizeof(KfdCreateQueue) == 96, "the KFD 1.22 create-queue layout");
constexpr uint32_t kKfdQueueSdmaByEngine = 0x4;
constexpr unsigned long kKfdCreateQueue = _IOWR(AMDKFD_IOCTL_BASE, 0x02, KfdCreateQueue);

struct DmaBo {
    char*    va = nullptr;
    size_t   size = 0;
    uint64_t handle = 0;
    char*    res = nullptr;                      /* the address reservation it sits in */
    size_t   res_size = 0;
};

struct DmaQueue {
    std::once_flag      once;
    std::mutex          mu;
    bool                ok = false;
    DmaBo               ring, ptrs;
    uint32_t*           rb = nullptr;
    volatile uint64_t*  rptr = nullptr;          /* bytes the engine has read, written by the engine */
    volatile uint64_t*  wptr = nullptr;          /* bytes written, for the firmware */
    volatile uint64_t*  db = nullptr;
    uint64_t            w = 0;                   /* bytes written, monotonic */
    uint32_t            qid = 0;
    std::once_flag      gate_once;
    hsa_signal_t        gate{};                  /* the link gate: odd while a stream holds the link */
    bool                held = false;            /* the last hold issued, for the alternation check */
    bool                ever_held = false;       /* a stream has held this card's link at least once */
    std::atomic<bool>   tried{false};            /* dma_open has run, for the startup report */
    std::string         why;                     /* why it failed */
    /* For a queue whose lists each end by writing their number to `fin` (the lane's and the
     * expert prefetch's), the room check uses the end of the last finished list as a lower bound
     * on what the engine has read. The engine's written-back read pointer can stop moving on such
     * a queue while the engine runs on, and a ring the host thinks full would wait forever. */
    volatile uint32_t*  fin = nullptr;
    uint32_t            lists = 0;               /* lists handed over; list k ends at ends[k % kDmaEnds] */
    uint64_t            seen = 0;                /* the most the room check has known read, under the lock */
    std::unique_ptr<uint64_t[]> ends;
    struct DmaTs*       ts = nullptr;            /* qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_DMA): null = off */
};
constexpr uint32_t kDmaEnds = 4096;
DmaQueue g_dma[kMaxDevices];
DmaQueue g_dma_xp[kMaxDevices];   /* the expert prefetch's, on the card's second engine */
/* Qwen lane L2 lever KVX (03.12.2026): the KV stage's lists on the card's FIRST engine when a list asks (RAD_XP_ENGINE0). The prefetch
 * queue shares engine 1 with libr4d's SDMA-AR queue (R4D_SDMA_ENGINE default 1): one engine round-robins the two queues a packet at a
 * time, so every collective copy piece beside a stage list waits for one 4-MiB stage packet (qprof22d S1: +233..+248 us a 2.62-MB piece).
 * Opened on first use only (never with the bit clear); the same packets as the prefetch queue's, written by a_xp_list. */
DmaQueue g_dma_kv0[kMaxDevices];

/* Minor of the render node (/dev/dri/renderD<minor>) a card's buffers are CPU-mapped through, from
 * the driver's topology entry for its gpu_id. */
int render_minor(uint32_t gpu_id) {
    const int n = topo_node(gpu_id);
    if (n < 0) return -1;
    char path[96];
    std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", n);
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    char key[128];
    unsigned long long v = 0;
    int minor = -1;
    while (std::fscanf(f, "%127s %llu", key, &v) == 2)
        if (!std::strcmp(key, "drm_render_minor")) minor = (int)v;
    std::fclose(f);
    return minor;
}

void dma_bo_free(uint32_t gpu_id, DmaBo* b) {
    if (b->handle) {
        uint32_t ids[1] = { gpu_id };
        kfd_ioctl_unmap_memory_from_gpu_args u{};
        u.handle = b->handle;
        u.device_ids_array_ptr = (uint64_t)(uintptr_t)ids;
        u.n_devices = 1;
        ioctl(G().kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
        kfd_ioctl_free_memory_of_gpu_args f{};
        f.handle = b->handle;
        ioctl(G().kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
    }
    if (b->res) munmap(b->res, b->res_size);
    *b = DmaBo{};
}

/* A GTT buffer of card `gpu_id`, at one address for the CPU and the card. */
bool dma_bo(uint32_t gpu_id, int minor, size_t size, DmaBo* b, std::string* why) {
    const size_t al = (size_t)2 << 20;
    b->res_size = size + al;
    void* r = mmap(nullptr, b->res_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) {
        b->res = nullptr;
        *why = fmt("no address range for a %zu-byte buffer: %s", size, std::strerror(errno));
        return false;
    }
    b->res = (char*)r;
    b->va = (char*)(((uintptr_t)r + al - 1) & ~(uintptr_t)(al - 1));
    b->size = size;
    kfd_ioctl_alloc_memory_of_gpu_args a{};
    a.va_addr = (uint64_t)(uintptr_t)b->va;
    a.size = size;
    a.gpu_id = gpu_id;
    a.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
              KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
              KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if (ioctl(G().kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) < 0) {
        *why = fmt("the driver refused a %zu-byte GTT buffer: %s", size, std::strerror(errno));
        dma_bo_free(gpu_id, b);
        return false;
    }
    b->handle = a.handle;
    uint32_t ids[1] = { gpu_id };
    kfd_ioctl_map_memory_to_gpu_args m{};
    m.handle = a.handle;
    m.device_ids_array_ptr = (uint64_t)(uintptr_t)ids;
    m.n_devices = 1;
    if (ioctl(G().kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) < 0) {
        *why = fmt("the driver would not map a GTT buffer to the card: %s", std::strerror(errno));
        dma_bo_free(gpu_id, b);
        return false;
    }
    char want[64];
    std::snprintf(want, sizeof want, "/dev/dri/renderD%d", minor);
    if (DIR* d = opendir("/proc/self/fd")) {
        while (dirent* e = readdir(d)) {
            char link[300], tgt[128];
            std::snprintf(link, sizeof link, "/proc/self/fd/%s", e->d_name);
            const ssize_t n = readlink(link, tgt, sizeof tgt - 1);
            if (n <= 0) continue;
            tgt[n] = 0;
            if (std::strcmp(tgt, want)) continue;
            const int fd = std::atoi(e->d_name);
            if (mmap(b->va, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, a.mmap_offset) !=
                MAP_FAILED) {
                closedir(d);
                return true;
            }
        }
        closedir(d);
    }
    *why = fmt("no file of this process maps a buffer of the card's address space (%s, the runtime's "
               "render node, is not open or refused)", want);
    dma_bo_free(gpu_id, b);
    return false;
}

/* The gate is created separately from the queue, on first use by either: a launch receives its
 * address when its op is bound, which must not open a DMA queue on a card nothing streams to. */
hsa_signal_t* gate_signal(int ord) {
    if (ord < 0 || ord >= kMaxDevices) return nullptr;
    DmaQueue& q = g_dma[ord];
    std::call_once(q.gate_once, [&] {
        if (hsa_amd_signal_create(kGateStart, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &q.gate) !=
            HSA_STATUS_SUCCESS)
            q.gate.handle = 0;
    });
    return q.gate.handle ? &q.gate : nullptr;
}

/* The card's queue if it has been opened and is usable; never opens it. */
DmaQueue* dma_queue_open(int ord) {
    if (ord < 0 || ord >= kMaxDevices) return nullptr;
    DmaQueue& q = g_dma[ord];
    return q.tried.load(std::memory_order_acquire) && q.ok ? &q : nullptr;
}

bool dma_open(int ord, DmaQueue* q, std::string* why, uint32_t engine = 0, bool gated = true) {
    const uint32_t gpu_id = G().dev[(size_t)ord].kfd_id;
    const int minor = gpu_id ? render_minor(gpu_id) : -1;
    if (G().kfd < 0 || !gpu_id || minor < 0) {
        *why = "the driver's topology does not name the card's render node";
        return false;
    }
    if (!dma_bo(gpu_id, minor, kDmaRingBytes, &q->ring, why)) return false;
    if (!dma_bo(gpu_id, minor, 4096, &q->ptrs, why)) { dma_bo_free(gpu_id, &q->ring); return false; }
    std::memset(q->ring.va, 0, kDmaRingBytes);
    std::memset(q->ptrs.va, 0, 4096);
    q->rb = (uint32_t*)q->ring.va;
    q->rptr = (volatile uint64_t*)q->ptrs.va;
    q->wptr = (volatile uint64_t*)(q->ptrs.va + 64);
    KfdCreateQueue a{};
    a.ring_base_address = (uint64_t)(uintptr_t)q->ring.va;
    a.ring_size = (uint32_t)kDmaRingBytes;
    a.read_pointer_address = (uint64_t)(uintptr_t)q->rptr;
    a.write_pointer_address = (uint64_t)(uintptr_t)q->wptr;
    a.gpu_id = gpu_id;
    a.queue_type = kKfdQueueSdmaByEngine;
    a.sdma_engine_id = engine;
    a.queue_percentage = KFD_MAX_QUEUE_PERCENTAGE;
    a.queue_priority = KFD_MAX_QUEUE_PRIORITY;
    if (ioctl(G().kfd, kKfdCreateQueue, &a) < 0) {
        *why = fmt("the driver refused an SDMA queue: %s", std::strerror(errno));
        dma_bo_free(gpu_id, &q->ptrs);
        dma_bo_free(gpu_id, &q->ring);
        return false;
    }
    q->qid = a.queue_id;
    /* The offset names the process's doorbell page and, in its low bits, this queue's doorbell in it. */
    void* m = mmap(nullptr, kDoorbellPage, PROT_READ | PROT_WRITE, MAP_SHARED, G().kfd,
                   (off_t)(a.doorbell_offset & ~(uint64_t)(kDoorbellPage - 1)));
    if (m == MAP_FAILED) {
        *why = fmt("the SDMA queue's doorbell could not be mapped: %s", std::strerror(errno));
        kfd_ioctl_destroy_queue_args d{};
        d.queue_id = q->qid;
        ioctl(G().kfd, AMDKFD_IOC_DESTROY_QUEUE, &d);
        dma_bo_free(gpu_id, &q->ptrs);
        dma_bo_free(gpu_id, &q->ring);
        return false;
    }
    q->db = (volatile uint64_t*)((char*)m + (a.doorbell_offset & (kDoorbellPage - 1)));
    q->w = 0;
    if (!gated) return true;
    if (!gate_signal(ord)) {
        /* The queue stays open and unused: a list without a gate would not know when to yield. */
        *why = "no signal could be made for the link gate";
        return false;
    }
    return true;
}

inline uint64_t dma_read(const DmaQueue* q);

/* The DMA lanes' part of dump_queues. A list stops at the gate while held, so a gate left odd
 * shows as a ring written past what was read. Read without the lane lock, which a stuck writer
 * may hold. */
void dump_dma_lanes() {
    for (int c = 0; c < kMaxDevices; ++c) {
        DmaQueue& q = g_dma[c];
        if (!q.tried.load(std::memory_order_acquire) || !q.ok) continue;
        RAD_ERR("  device %d DMA lane: ring written %" PRIu64 " B, read %" PRIu64 " B; %u lists handed "
                "over, %" PRIu32 " finished; link gate %" PRId64 " (%s), last hold issued %s",
                c, (uint64_t)q.w, dma_read(&q), q.lists, q.fin ? *q.fin : 0u,
                (int64_t)hsa_signal_load_relaxed(q.gate),
                (hsa_signal_load_relaxed(q.gate) & 1) ? "held" : "free", q.held ? "on" : "off");
    }
    for (int c = 0; c < kMaxDevices; ++c) {
        DmaQueue& q = g_dma_xp[c];
        if (!q.tried.load(std::memory_order_acquire) || !q.ok) continue;
        RAD_ERR("  device %d prefetch DMA queue: ring written %" PRIu64 " B, read %" PRIu64 " B; %u lists "
                "handed over, %u finished", c, (uint64_t)q.w, dma_read(&q), q.lists, q.fin ? *q.fin : 0u);
    }
}

/* Where the engine reads and writes a signal's value: the 64-bit word the CP decrements and polls. */
inline uint64_t sig_value_addr(const Sig* g) {
    return (uint64_t)g->h.handle + offsetof(amd_signal_t, value);
}

/* qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_DMA): defined with a_xp_list */
bool dts_declared();
DmaTs* dts_open(int ord, int kind, DmaQueue* q);

/* The card's queue, opened on first use; null (after one warning) if the driver refuses. */
DmaQueue* dma_queue(int ord) {
    if (ord < 0 || ord >= kMaxDevices || ord >= (int)G().dev.size()) return nullptr;
    DmaQueue& q = g_dma[ord];
    std::call_once(q.once, [&] {
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        q.ok = dma_open(ord, &q, &why);
        q.why = why;
        q.tried.store(true, std::memory_order_release);
        if (q.ok) aql::g_dump_lanes = dump_dma_lanes;
        if (q.ok) {
            /* The engine's written-back read pointer can stop moving while the engine runs on (the
             * expert prefetch's queue has the same quirk), and a ring the host thinks full would
             * wait forever -- a large pool's load fill wedged exactly there. So every list ends by
             * writing its number to a word the engine keeps advancing, which bounds the engine's
             * progress from below without trusting the read pointer (dma_read). */
            if (Sig* f = sig_get(false)) {
                hsa_signal_silent_store_relaxed(f->h, 0);
                q.ends.reset(new uint64_t[kDmaEnds]());
                q.fin = (volatile uint32_t*)(uintptr_t)sig_value_addr(f);
            }
        }
        if (q.ok && dts_declared()) q.ts = dts_open(ord, 0, &q);   /* qwen-mem profiling kit GO22 */
        if (q.ok)
            RAD_INFO("device: card %d copy lists go to DMA engine 0 on a queue of this process's own "
                     "(%.1f ms to open)", ord,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (!q.ok)
            RAD_WARN("device: card %d has no DMA queue of this process's own (%s); copy lists go as "
                     "copy kernels, which share the compute units with the running kernels and slow "
                     "the prefill stager down", ord, why.c_str());
    });
    return q.ok ? &q : nullptr;
}

/* Bytes the engine has read: its written-back read pointer, or the end of the last finished list
 * on a numbered queue if that is further (DmaQueue::fin). */
inline uint64_t dma_read(const DmaQueue* q) {
    uint64_t r = *q->rptr;
    if (q->fin) {
        const uint32_t k = *q->fin;
        /* ends[k % kDmaEnds] is list k's only while fewer than kDmaEnds lists are behind it. */
        if (k && q->lists - k < kDmaEnds) r = std::max(r, q->ends[k % kDmaEnds]);
    }
    return std::max(r, q->seen);
}

/* Writes `n` dwords to the ring; queue lock held. A packet never straddles the ring end: the tail
 * is padded with single-dword NOPs. The ring holds a few hundred layers' lists, so waiting for
 * room means the host is that far ahead of a stalled engine. */
int dma_put(DmaQueue* q, const uint32_t* dw, uint64_t n) {
    /* What was once known read stays read: a list number whose ends slot a later list has taken
     * cannot be used any more, and the read pointer alone may be behind it. */
    q->seen = dma_read(q);
    const uint64_t cap = kDmaRingBytes / 4;
    uint64_t at = (q->w / 4) & (cap - 1);
    const uint64_t pad = at + n > cap ? cap - at : 0;
    const uint64_t need = (pad + n) * 4;
    if (q->w + need - dma_read(q) > kDmaRingBytes) {
        Stall st("a full DMA ring");
        while (q->w + need - (q->seen = dma_read(q)) > kDmaRingBytes) {
            if (G().faulted.load(std::memory_order_relaxed)) {
                device_set_error("rad_memcpy_list_async: a queue faulted while the DMA ring was full");
                return RAD_E_DEVICE;
            }
            st.tick();
            _mm_pause();
        }
    }
    for (uint64_t i = 0; i < pad; ++i) q->rb[at + i] = 0;
    q->w += pad * 4;
    at = (q->w / 4) & (cap - 1);
    for (uint64_t i = 0; i < n; ++i) q->rb[at + i] = dw[i];
    q->w += n * 4;
    return RAD_OK;
}

void dma_kick(DmaQueue* q) {
    _mm_sfence();
    *q->wptr = q->w;
    _mm_sfence();
    *q->db = q->w;
}

/* ------------------------------------------------- the expert prefetch's device half (rad_xp_*) */

/* The card's prefetch queue on its second DMA engine (the lane has the first), opened on first
 * use; null if the driver refuses. Each list ends by writing its number to a signal's value,
 * which the room check and rad_xp_behind read. */
DmaQueue* xp_queue(int ord) {
    if (ord < 0 || ord >= kMaxDevices || ord >= (int)G().dev.size()) return nullptr;
    DmaQueue& q = g_dma_xp[ord];
    std::call_once(q.once, [&] {
        std::string why;
        Sig* g = sig_get(false);
        if (g) {
            hsa_signal_silent_store_relaxed(g->h, 0);
            q.ends.reset(new uint64_t[kDmaEnds]());
            q.ok = dma_open(ord, &q, &why, 1, false);
            if (q.ok) q.fin = (volatile uint32_t*)(uintptr_t)sig_value_addr(g);
            if (q.ok && dts_declared()) q.ts = dts_open(ord, 1, &q);   /* qwen-mem profiling kit GO22 */
        } else {
            why = "no signal could be made for its lists' numbers";
        }
        q.why = why;
        q.tried.store(true, std::memory_order_release);
        if (!q.ok)
            RAD_INFO("device: card %d has no DMA queue on the second engine for the expert "
                     "prefetch (%s)", ord, why.c_str());
    });
    return q.ok ? &q : nullptr;
}

/* lever KVX-T: card `ord`'s SDMA-AR busy word (64 bytes of host fine-grained memory every card may reach), allocated on the first
 * ask; libr4d FENCEs 1 into it after a launch's first POLL and 0 after the launch's done FENCE while rad_kvx_gate_on() says so, and a
 * gated KV stage list POLLs it before each piece. Null when it cannot be had (the list then runs ungated). */
std::mutex g_kvx_busy_mu;
uint32_t* g_kvx_busy[kMaxDevices] = { nullptr };
uint32_t* kvx_busy_word(int ord) {
    if (ord < 0 || ord >= kMaxDevices || ord >= (int)G().dev.size()) return nullptr;
    std::lock_guard<std::mutex> lk(g_kvx_busy_mu);
    if (!g_kvx_busy[ord]) {
        void* p = nullptr;
        std::vector<hsa_agent_t> ag;
        for (const auto& d : G().dev) ag.push_back(d.agent);
        if (hsa_amd_memory_pool_allocate(G().host_fine, 64, 0, &p) != HSA_STATUS_SUCCESS ||
            hsa_amd_agents_allow_access((uint32_t)ag.size(), ag.data(), nullptr, p) != HSA_STATUS_SUCCESS) {
            if (p) (void)hsa_amd_memory_pool_free(p);
            RAD_WARN("device: card %d: lever KVX-T: no busy word could be had; the KV stage lists run ungated", ord);
            return nullptr;
        }
        std::memset(p, 0, 64);
        g_kvx_busy[ord] = (uint32_t*)p;
        RAD_INFO("device: card %d: lever KVX-T: the SDMA-AR busy word at %p (gated KV stage lists poll it before each 1-MiB piece)", ord, p);
    }
    return g_kvx_busy[ord];
}

/* lever KVX: card `ord`'s engine-0 KV queue, opened on first use; null (after one line) if the driver refuses. Each list ends
 * by writing its number to a signal's value, as the prefetch queue's do. */
DmaQueue* kv0_queue(int ord) {
    if (ord < 0 || ord >= kMaxDevices || ord >= (int)G().dev.size()) return nullptr;
    DmaQueue& q = g_dma_kv0[ord];
    std::call_once(q.once, [&] {
        std::string why;
        Sig* g = sig_get(false);
        if (g) {
            hsa_signal_silent_store_relaxed(g->h, 0);
            q.ends.reset(new uint64_t[kDmaEnds]());
            q.ok = dma_open(ord, &q, &why, 0, false);
            if (q.ok) q.fin = (volatile uint32_t*)(uintptr_t)sig_value_addr(g);
            if (q.ok && dts_declared()) q.ts = dts_open(ord, 2, &q);   /* qwen-mem profiling kit GO22: queue 2 = this one */
        } else {
            why = "no signal could be made for its lists' numbers";
        }
        q.why = why;
        q.tried.store(true, std::memory_order_release);
        if (q.ok)
            RAD_INFO("device: card %d: lever KVX: a KV stage DMA queue of this process's own on DMA engine 0 (the prefetch queue "
                     "and the SDMA-AR copies keep engine 1)", ord);
        else
            RAD_WARN("device: card %d: lever KVX: no DMA queue on engine 0 (%s); the KV stage lists stay on the prefetch "
                     "queue (engine 1)", ord, why.c_str());
    });
    return q.ok ? &q : nullptr;
}

/* Whether card `ord`'s prefetch queue has finished list `k`, or a later one: its lists finish in
 * order, so the engine is then past every packet list `k` holds. */
bool xp_list_finished(int ord, uint32_t k) {
    if (ord < 0 || ord >= 2 * kMaxDevices) return true;
    const DmaQueue& q = ord < kMaxDevices ? g_dma_xp[ord] : g_dma_kv0[ord - kMaxDevices];   /* lever KVX: + kMaxDevices = engine 0 */
    if (!q.fin) return true;
    return (int32_t)(*q.fin - k) >= 0;
}

int a_xp_supported(int device) { return xp_queue(device) != nullptr; }

int a_xp_stream_create(RadStream* out) {
    const int rc = a_stream_create(out, 0);
    if (rc < 0) return rc;
    ours(*out)->agent_only = true;
    return RAD_OK;
}

/* Refused while another ride on the stream is still waiting for its dispatch. */
int a_ride(RadStream rs, void** token) {
    Stream* s = ours(rs);
    if (!s || !token) return RAD_E_INVAL;
    *token = nullptr;
    Sig* g = sig_get(false);
    if (!g) return RAD_E_DEVICE;
    hsa_signal_silent_store_relaxed(g->h, 1);
    s->lock();
    const bool busy = s->ride.handle != 0;
    if (!busy) s->ride = g->h;
    s->unlock();
    if (busy) {
        hsa_signal_silent_store_relaxed(g->h, 0);
        sig_retire(g);
        return RAD_E_STATE;
    }
    *token = g;
    return RAD_OK;
}

int a_ride_wait(RadStream rs, void* token) {
    Stream* s = ours(rs);
    Sig* g = (Sig*)token;
    if (!s || !g) return RAD_E_INVAL;
    uint64_t idx = 0;
    wait_ahead(s, g->h, 2);   /* lever WAITK */
    const int rc = barrier(s, g->h, hsa_signal_t{0}, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_NONE, &idx);
    if (rc == RAD_OK) g->waiters.emplace_back(s->id, idx);
    sig_retire(g);
    return rc;
}

void a_ride_release(void* token, RadStream after, int64_t packets) {
    Sig* g = (Sig*)token;
    if (!g) return;
    if (Stream* s = ours(after)) {
        s->lock();
        g->waiters.emplace_back(s->id, s->wr + (uint64_t)std::max<int64_t>(packets, 0));
        s->unlock();
    }
    sig_retire(g);
}

/* ---- gates (rad_stream_gate): a barrier on a signal only the host releases.
 *
 * The barrier acquires at system scope, which also takes the acquire the first dispatch after a
 * host wait would otherwise take (acquire_scope), so the packets behind it run at agent scope. The
 * signal is an interrupt signal from the event pool, the kind host-wait events record: created by
 * hsa_signal_create in host memory, where the host's store reaches the packet processor's poll as
 * any host write to fine-grained memory does. It returns to the pool once the barrier is
 * consumed. */
constexpr uint64_t kGateMagic = 0x5241442d41514c47ull;   /* "RAD-AQLG" */

struct Gate {
    uint64_t magic = kGateMagic;
    Stream*  s = nullptr;
    Sig*     g = nullptr;
};

int a_stream_gate(RadStream rs, void** out) {
    Stream* s = ours(rs);
    if (!s || !out) { device_set_error("rad_stream_gate: null or foreign argument"); return RAD_E_INVAL; }
    if (capturing()) {
        device_set_error("rad_stream_gate: a tape cannot record a gate");
        return RAD_E_STATE;
    }
    Sig* g = sig_get(true);
    if (!g) { device_set_error("rad_stream_gate: no signal could be made"); return RAD_E_DEVICE; }
    hsa_signal_silent_store_relaxed(g->h, 1);
    uint64_t idx = 0;
    const int rc = barrier(s, g->h, hsa_signal_t{0}, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_NONE,
                           &idx);
    if (rc < 0) {
        hsa_signal_silent_store_relaxed(g->h, 0);
        sig_retire(g);
        return rc;
    }
    g->waiters.emplace_back(s->id, idx);
    s->gates.fetch_add(1, std::memory_order_acq_rel);
    Gate* gt = new Gate();
    gt->s = s;
    gt->g = g;
    *out = gt;
    return RAD_OK;
}

int a_gate_open(void* p) {
    Gate* gt = static_cast<Gate*>(p);
    if (!gt || gt->magic != kGateMagic) return RAD_E_INVAL;
    hsa_signal_store_screlease(gt->g->h, 0);
    gt->s->gates.fetch_sub(1, std::memory_order_acq_rel);
    sig_retire(gt->g);
    gt->magic = 0;
    delete gt;
    return RAD_OK;
}

/* The packets that fit before reserve() would wait for the read index, and before a dispatch would
 * take the half-lap system-scope acquire (acquire_scope). Barriers count against both. */
int64_t a_gate_room(RadStream rs) {
    Stream* s = ours(rs);
    if (!s) return 0;
    s->lock();
    const uint64_t rd = hsa_queue_load_read_index_scacquire(s->q);
    const int64_t cap = (int64_t)(rd + s->mask + 1) - (int64_t)kReserveMargin - (int64_t)s->wr;
    const int64_t lap = s->last_sys_acq + (int64_t)(kQueuePackets / 2) - (int64_t)s->wr;
    s->unlock();
    return std::max<int64_t>(0, std::min(cap, lap));
}

/* ---- qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_DMA=1, measurement only): the DMA lane's and the expert prefetch's
 * own timelines. Their copies are SDMA packets, not kernels, so no dispatch stamp shows them. Each list carries three SDMA
 * TIMESTAMP packets (op 13, sub-op 2 GET_GLOBAL_TIMESTAMP): reach (before its first POLL: its turn on the engine), start (after
 * the POLL / the first gate: the copies may begin), end (after the last COPY). The stamps land in a host-pool ring a queue, a
 * record a list; the profiling writer converts them through the card's agent to the system timestamp domain in ns, less the
 * engine counter's offset (calibrated once on the fresh queue: 64 lone stamps bracketed by host time; libr4d-prof's xeon proof
 * found the counter ~8.9 ms ahead of the dispatch stamps after the agent's conversion) and writes a line a list into
 * <RADIANCE_AQL_STAMP_OUT>.dma.csv (default /tmp/radiance-dma-<pid>.csv):
 *   card,queue,list,nseg,bytes,h2d,d2h,d2d,submit_ns,reach_ns,start_ns,end_ns,drops   (queue 0 the lane, 1 the prefetch)
 * and the calibration into <...>.dma.cal. The copies, polls, fences and their order are today's. Unset: no packet, no ring. */
constexpr uint32_t kSdmaTimestamp = 13u | (2u << 8);   /* TIMESTAMP, sub-op GET_GLOBAL_TIMESTAMP */
constexpr int kDtsRecs = 4096, kDtsN = 3, kDtsWords = 4, kDtsCal = 64;
struct DtsMeta { uint32_t list = 0; int nseg = 0; uint64_t bytes = 0, h2d = 0, d2h = 0, d2d = 0, submit_ns = 0; bool bad = false; int gated = 0; };   /* gated: lever KVX-T (queue column + 10) */
struct DmaTs {
    int ord = 0, kind = 0;
    uint64_t* host = nullptr;                    /* (kDtsRecs * kDtsN + kDtsCal) * kDtsWords words in the host pool */
    DtsMeta* meta = nullptr;
    std::atomic<uint8_t>* state = nullptr;       /* 0 free, 1 being written, 2 submitted */
    std::atomic<uint64_t> head{ 0 };
    uint64_t tail = 0;
    std::atomic<uint64_t> drops{ 0 };
    bool cal_ok = false;
    int cal_n = 0;
    long long cal_bracket = -1, cal_off = 0;
};
bool dts_declared() {
    static const bool on = [] { const char* e = std::getenv("RADIANCE_AQL_STAMP_DMA"); return e && *e && std::atoi(e) > 0; }();
    return on;
}
std::string dts_path(const char* ext) {
    const char* o = std::getenv("RADIANCE_AQL_STAMP_OUT");
    return o && *o ? fmt("%s.%s", o, ext) : fmt("/tmp/radiance-dma-%d.%s", (int)getpid(), ext);
}
struct DtsAll { std::mutex m; std::vector<DmaTs*> rings; FILE* f = nullptr; bool f_tried = false; };
DtsAll& dts_all() { static DtsAll* a = new DtsAll(); return *a; }
void prof_writer_start();
uint64_t dts_conv(DmaTs* r, uint64_t tick, bool raw) {   /* a GPU tick -> system ns (less the calibrated offset unless raw); 0 = none */
    if (!tick || !G().ts_freq) return 0;
    uint64_t sys = 0;
    if (hsa_amd_profiling_convert_tick_to_system_domain(G().dev[(size_t)r->ord].agent, tick, &sys) != HSA_STATUS_SUCCESS) return 0;
    const uint64_t ns = (uint64_t)((unsigned __int128)sys * 1000000000u / G().ts_freq);
    return raw || !r->cal_ok ? ns : (uint64_t)((long long)ns - r->cal_off);
}
int dts_put_ts(DmaQueue* q, const uint64_t* addr) {
    const uint64_t a = (uint64_t)(uintptr_t)addr;
    const uint32_t p[3] = { kSdmaTimestamp, (uint32_t)a, (uint32_t)(a >> 32) };
    return dma_put(q, p, 3);
}
/* A fresh queue's ring (queue lock not needed: the queue is not handed out yet), calibrated on the idle engine. */
DmaTs* dts_open(int ord, int kind, DmaQueue* q) {
    const size_t bytes = ((size_t)kDtsRecs * kDtsN + kDtsCal) * kDtsWords * sizeof(uint64_t);
    void* p = nullptr;
    if (hsa_amd_memory_pool_allocate(G().host_fine, bytes, 0, &p) != HSA_STATUS_SUCCESS ||
        hsa_amd_agents_allow_access(1, &G().dev[(size_t)ord].agent, nullptr, p) != HSA_STATUS_SUCCESS) {
        if (p) (void)hsa_amd_memory_pool_free(p);
        RAD_WARN("device: RADIANCE_AQL_STAMP_DMA: card %d: no host ring for the %s queue's stamps", ord, kind == 2 ? "KVX engine-0" : kind ? "prefetch" : "lane");
        return nullptr;
    }
    DmaTs* r = new DmaTs();
    r->ord = ord; r->kind = kind;
    r->host = (uint64_t*)p;
    std::memset(r->host, 0, bytes);
    r->meta = new DtsMeta[kDtsRecs];
    r->state = new std::atomic<uint8_t>[kDtsRecs];
    for (int i = 0; i < kDtsRecs; ++i) r->state[i].store(0, std::memory_order_relaxed);
    uint64_t* cal = r->host + (size_t)kDtsRecs * kDtsN * kDtsWords;
    for (int i = 0; i < kDtsCal; ++i) {
        uint64_t* w = cal + (size_t)i * kDtsWords;
        __atomic_store_n(w, 0ull, __ATOMIC_RELEASE);
        const uint64_t h0 = live_sys_ns();
        {
            std::lock_guard<std::mutex> lk(q->mu);
            if (dts_put_ts(q, w) != RAD_OK) break;
            dma_kick(q);
        }
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(w, __ATOMIC_ACQUIRE) == 0 && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(50)) _mm_pause();
        const uint64_t h1 = live_sys_ns();
        const uint64_t s = dts_conv(r, __atomic_load_n(w, __ATOMIC_ACQUIRE), true);
        if (!s || !h0 || !h1) continue;
        ++r->cal_n;
        const long long br = (long long)(h1 - h0);
        if (r->cal_bracket < 0 || br < r->cal_bracket) { r->cal_bracket = br; r->cal_off = (long long)s - (long long)(h0 + (h1 - h0) / 2); }
    }
    r->cal_ok = r->cal_n > 0;
    if (FILE* f = std::fopen(dts_path("dma.cal").c_str(), "a")) {
        std::fprintf(f, "card,queue,samples,bracket_ns,offset_ns\n%d,%d,%d,%lld,%lld\n", ord, kind, r->cal_n, r->cal_bracket, r->cal_off);
        std::fclose(f);
    }
    RAD_WARN("device: RADIANCE_AQL_STAMP_DMA=1 (qwen-mem profiling kit GO22): card %d's %s queue stamps every list (reach / start / "
             "end) into %s; its engine clock calibrated: %d of %d samples, bracket %.1f us, offset %+.3f ms%s", ord,
             kind == 2 ? "KVX engine-0" : kind ? "prefetch" : "lane", dts_path("dma.csv").c_str(), r->cal_n, kDtsCal, r->cal_bracket / 1000.0, r->cal_off / 1e6,
             r->cal_ok ? "" : " -- NOT CALIBRATED");
    {
        DtsAll& a = dts_all();
        std::lock_guard<std::mutex> lk(a.m);
        a.rings.push_back(r);
    }
    prof_writer_start();
    return r;
}
int dts_take(DmaTs* r) {
    const uint64_t h = r->head.load(std::memory_order_relaxed);
    const size_t j = (size_t)(h % kDtsRecs);
    uint8_t want = 0;
    if (!r->state[j].compare_exchange_strong(want, 1, std::memory_order_acq_rel)) { r->drops.fetch_add(1, std::memory_order_relaxed); return -1; }
    r->meta[j] = DtsMeta{};
    return (int)j;
}
void dts_commit(DmaTs* r, int j, uint32_t list, bool bad) {
    r->meta[j].list = list;
    r->meta[j].bad = bad;
    r->meta[j].submit_ns = live_sys_ns();
    r->state[j].store(2, std::memory_order_release);
    r->head.fetch_add(1, std::memory_order_acq_rel);
}
/* every ring's finished lists in order (the profiling writer's) */
bool dts_drain() {
    DtsAll& a = dts_all();
    std::lock_guard<std::mutex> lk(a.m);
    bool wrote = false;
    for (DmaTs* r : a.rings) {
        const uint64_t hd = r->head.load(std::memory_order_acquire);
        while (r->tail < hd) {
            const size_t j = (size_t)(r->tail % kDtsRecs);
            if (r->state[j].load(std::memory_order_acquire) != 2) break;
            uint64_t* st = r->host + j * (size_t)kDtsN * kDtsWords;
            const DtsMeta& m = r->meta[j];
            const uint64_t t0 = __atomic_load_n(&st[0], __ATOMIC_ACQUIRE), t1 = __atomic_load_n(&st[kDtsWords], __ATOMIC_ACQUIRE),
                           t2 = __atomic_load_n(&st[2 * kDtsWords], __ATOMIC_ACQUIRE);
            if (!m.bad && (!t0 || !t1 || !t2)) break;
            if (!m.bad) {
                if (!a.f && !a.f_tried) {
                    a.f_tried = true;
                    a.f = std::fopen(dts_path("dma.csv").c_str(), "a");
                    if (a.f) {
                        std::fseek(a.f, 0, SEEK_END);
                        if (std::ftell(a.f) == 0) std::fputs("card,queue,list,nseg,bytes,h2d,d2h,d2d,submit_ns,reach_ns,start_ns,end_ns,drops\n", a.f);
                    }
                }
                if (a.f) {
                    std::fprintf(a.f, "%d,%d,%u,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                                 r->ord, r->kind + 10 * m.gated, m.list, m.nseg, m.bytes, m.h2d, m.d2h, m.d2d, m.submit_ns, dts_conv(r, t0, false),
                                 dts_conv(r, t1, false), dts_conv(r, t2, false), (uint64_t)r->drops.load(std::memory_order_relaxed));
                    wrote = true;
                }
            }
            std::memset(st, 0, (size_t)kDtsN * kDtsWords * sizeof(uint64_t));
            r->state[j].store(0, std::memory_order_release);
            ++r->tail;
        }
    }
    if (wrote) std::fflush(a.f);
    return wrote;
}

/* Waits for the mark, then for the card's link gate if a collective has ever held it (under TP
 * the all-reduce shares the link and the step waits on it, not on these copies), copies, writes
 * `done`, then the list's number. RAD_XP_NO_YIELD skips the gate (rad_xp_list). */
int a_xp_list(int ord, void* mark, int n, const uint64_t* src, const uint64_t* dst, const uint64_t* bytes,
              uint32_t* done, uint32_t done_val, unsigned flags) {
    /* lever KVX: RAD_XP_ENGINE0 = the card's engine-0 KV queue (the same packets below); refused there -> the prefetch queue */
    DmaQueue* dq = (flags & RAD_XP_ENGINE0) ? kv0_queue(ord) : nullptr;
    const bool kv0 = dq != nullptr;
    if (!dq) dq = xp_queue(ord);
    if (!dq) return RAD_E_UNSUPPORTED;
    Sig* in = (Sig*)mark;
    DmaQueue* lane = dma_queue_open(ord);
    std::lock_guard<std::mutex> lk(dq->mu);
    int rc = RAD_OK;
    /* qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_DMA): this list's record, -1 = not stamped */
    DmaTs* dts = dq->ts;
    const int drec = dts ? dts_take(dts) : -1;
    uint64_t* dtsp = drec >= 0 ? dts->host + (size_t)drec * kDtsN * kDtsWords : nullptr;
    /* lever KVX-T (RAD_XP_GATE_AR): every piece waits for the card's SDMA-AR busy word to read 0; no word -> today's list */
    const uint64_t busy = (flags & RAD_XP_GATE_AR) ? (uint64_t)(uintptr_t)kvx_busy_word(ord) : 0;
    if (dtsp) {
        DtsMeta& m = dts->meta[drec];
        m.nseg = n;
        m.gated = busy != 0;
        for (int i = 0; i < n; ++i) { m.bytes += bytes[i]; m.h2d += bytes[i]; }   /* the prefetch moves host experts to the card */
        rc = dts_put_ts(dq, dtsp);
    }
    if (in && rc == RAD_OK) {
        const uint64_t ia = sig_value_addr(in);
        const uint32_t poll[6] = { kSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                                   (uint32_t)ia, (uint32_t)(ia >> 32), 0u, 0xffffffffu,
                                   10u /* interval */ | (0xfffu << 16) /* retry forever */ };
        rc = dma_put(dq, poll, 6);
        /* The mark stays out of the pool until the engine is past this poll: the finish word
         * reaches lists + 1 only behind it, whether this list's own fence writes it or, if the
         * list below fails, the next list's. Returned earlier, a mark at 0 can be handed out and
         * set to 1 before the engine reads it, and the list then waits for whatever completes
         * the next use, which can sit behind the stream's wait for this list. */
        if (rc == RAD_OK) {
            in->xp_list.store(dq->lists + 1, std::memory_order_relaxed);
            in->xp_dev.store(kv0 ? ord + kMaxDevices : ord, std::memory_order_release);   /* lever KVX: which queue's number */
        }
    }
    if (rc == RAD_OK && n > 0 && lane && lane->ever_held && lane->gate.handle &&
        !(flags & RAD_XP_NO_YIELD)) {
        const uint64_t ga = (uint64_t)lane->gate.handle + offsetof(amd_signal_t, value);
        const uint32_t gate[6] = { kSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                                   (uint32_t)ga, (uint32_t)(ga >> 32), 0u, 1u /* the low bit */,
                                   10u /* interval */ | (0xfffu << 16) /* retry forever */ };
        rc = dma_put(dq, gate, 6);
    }
    if (dtsp && rc == RAD_OK) rc = dts_put_ts(dq, dtsp + kDtsWords);
    /* the copy section (xp_pieces.h; ungated = today's COPY packets one by one, byte for byte) */
    static_assert(kvx::kXpSdmaCopy == kSdmaCopy && kvx::kXpSdmaPoll == kSdmaPoll && kvx::kXpMaxCopy == kSdmaMaxCopy &&
                  kvx::kXpGatePiece == kYieldBytes, "xp_pieces.h's packet constants are aql.cpp's");
    if (rc == RAD_OK)
        rc = kvx::xp_copy_section(n, src, dst, bytes, busy, [&](const uint32_t* dw, int k) { return dma_put(dq, dw, (uint64_t)k); });
    if (dtsp && rc == RAD_OK) rc = dts_put_ts(dq, dtsp + 2 * kDtsWords);
    if (rc == RAD_OK && done) {
        const uint64_t a = (uint64_t)(uintptr_t)done;
        const uint32_t fence[4] = { kSdmaFence | (3u << 16) /* uncached */, (uint32_t)a, (uint32_t)(a >> 32),
                                    done_val };
        rc = dma_put(dq, fence, 4);
    }
    if (rc == RAD_OK) {
        const uint32_t k = dq->lists + 1;
        const uint64_t a = (uint64_t)(uintptr_t)dq->fin;
        const uint32_t fence[4] = { kSdmaFence | (3u << 16) /* uncached */, (uint32_t)a, (uint32_t)(a >> 32), k };
        rc = dma_put(dq, fence, 4);
        if (rc == RAD_OK) {
            dq->ends[k % kDmaEnds] = dq->w;
            dq->lists = k;
        }
    }
    dma_kick(dq);
    if (drec >= 0) dts_commit(dts, drec, dq->lists, rc != RAD_OK);
    return rc;
}

/* rad_event_dma: a fresh signal for the event, at 0. The caller arms it with a 1 written in stream
 * order: a host store could land ahead of a wait still queued for the previous copy, and an event
 * record completes by reaching 0, the value the wait looks for. A fresh signal each time keeps two
 * uses from sharing one word. */
int a_event_dma(RadEvent re, RadStream rs, uint32_t** word) {
    if (!word) { device_set_error("rad_event_dma: null word"); return RAD_E_INVAL; }
    if (capturing()) {
        device_set_error("rad_event_dma: a tape cannot record a DMA list; the caller must re-run "
                         "this call with the tape paused");
        return RAD_E_STATE;
    }
    Event* e = ev_of(re);
    Stream* s = ours(rs);
    if (!e || !s) { device_set_error("rad_event_dma: null or foreign argument"); return RAD_E_INVAL; }
    Sig* g = sig_get(e->host);
    if (!g) { device_set_error("rad_event_dma: no signal could be made"); return RAD_E_DEVICE; }
    hsa_signal_silent_store_relaxed(g->h, 0);
    g->agent = s->agent;
    record_adopt(e, g);
    *word = (uint32_t*)(uintptr_t)sig_value_addr(g);
    return RAD_OK;
}

int64_t a_xp_depth(int ord) {
    DmaQueue* dq = (ord >= 0 && ord < kMaxDevices) ? &g_dma_xp[ord] : nullptr;
    if (!dq || !dq->tried.load(std::memory_order_acquire) || !dq->ok) return 0;
    return (int64_t)(kDmaRingBytes / 4);
}

int64_t a_xp_behind(int ord) {
    DmaQueue* dq = (ord >= 0 && ord < kMaxDevices) ? &g_dma_xp[ord] : nullptr;
    if (!dq || !dq->tried.load(std::memory_order_acquire) || !dq->ok) return 0;
    std::lock_guard<std::mutex> lk(dq->mu);
    return (int64_t)(uint32_t)(dq->lists - *dq->fin);
}

bool card_has_room(int ord, int64_t bytes, const char* what);
void* a_alloc_uncached(int64_t bytes) {
    if (bytes <= 0) return nullptr;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || !card_has_room(dev, bytes, "rad_dev_alloc_uncached")) return nullptr;
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, (size_t)bytes, hipDeviceMallocUncached) != hipSuccess) return nullptr;
    return p;
}

void a_free_uncached(void* p) {
    if (p) (void)hipFree(p);
}

/* The engine waits for the stream, copies, and the stream waits for the engine (the two barriers
 * in `flush`). Copies the engine cannot take go as kernels, in list order: pageable memory
 * (bounced), a peer card's memory, and any copy while recording (a tape replays queue packets, and
 * a DMA submission is not one). Both signals retire behind the second barrier: once the engine
 * has written `out` it has stopped reading `in`. */
int a_memcpy_list_async(const RadCopySeg* segs, int n, unsigned flags, RadStream rs) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_memcpy_list_async: not a stream of this backend"); return RAD_E_INVAL; }
    if (n < 0 || (n > 0 && !segs)) {
        device_set_error("rad_memcpy_list_async: %d segments at %p", n, (const void*)segs);
        return RAD_E_INVAL;
    }
    if (n == 0) {   /* readies the card's queue; see device.h */
        (void)dma_queue(s->ord);
        return RAD_OK;
    }
    struct Dma { const RadCopySeg* seg; uint64_t dst, src; };
    std::vector<Dma> dma;
    dma.reserve((size_t)n);
    bool card = false;                       /* a copy reads or writes this card's memory */
    /* Stream order is kept by two barriers and a signal each way. The first barrier completes
     * `in` once everything before the list is done; the engine polls `in`, copies, and writes
     * `out`; the second barrier holds the stream on `out`. The first releases at system scope
     * when a copy touches this card's memory, so the engine sees kernel writes and no dirty L2
     * line is later written back over a copied destination. The second always acquires at system
     * scope: the engine writes past the L2, which may still hold the destination's old bytes. */
    auto flush = [&]() -> int {
        if (dma.empty()) return RAD_OK;
        DmaQueue* dq = dma_queue(s->ord);
        if (!dq) {
            for (const Dma& c : dma) RAD_TRY(a_memcpy_async(c.seg->dst, c.seg->src, c.seg->bytes, rs));
            dma.clear();
            card = false;
            return RAD_OK;
        }
        Sig* in  = sig_get(false);
        Sig* out = sig_get(false);
        if (!in || !out) {
            if (in) sig_retire(in);
            if (out) sig_retire(out);
            device_set_error("rad_memcpy_list_async: no signal could be made");
            return RAD_E_DEVICE;
        }
        hsa_signal_silent_store_relaxed(in->h, 1);
        hsa_signal_silent_store_relaxed(out->h, 1);
        int rc = barrier(s, hsa_signal_t{0}, in->h, HSA_FENCE_SCOPE_NONE,
                         card ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_NONE);
        if (rc != RAD_OK) {
            /* The queue has faulted and nothing was submitted: `in` will never complete. */
            sig_retire(in);
            sig_retire(out);
            dma.clear();
            return rc;
        }
        {
            std::lock_guard<std::mutex> lk(dq->mu);
            /* qwen-mem profiling kit GO22 (RADIANCE_AQL_STAMP_DMA): this list's record, -1 = not stamped */
            DmaTs* dts = dq->ts;
            const int drec = dts ? dts_take(dts) : -1;
            uint64_t* dtsp = drec >= 0 ? dts->host + (size_t)drec * kDtsN * kDtsWords : nullptr;
            const uint64_t ia = sig_value_addr(in), oa = sig_value_addr(out);
            const uint32_t poll[6] = { kSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                                       (uint32_t)ia, (uint32_t)(ia >> 32), 0u, 0xffffffffu,
                                       10u /* interval */ | (0xfffu << 16) /* retry forever */ };
            if (dtsp) {
                DtsMeta& m = dts->meta[drec];
                m.nseg = (int)dma.size();
                for (const Dma& c : dma) {
                    const uint64_t b = (uint64_t)c.seg->bytes;
                    m.bytes += b;
                    const void* g0 = nullptr;
                    const void* g1 = nullptr;
                    const Loc cd = locate(c.seg->dst, s, &g0), cs = locate(c.seg->src, s, &g1);
                    if (cs == kHost && cd == kDevLocal) m.h2d += b;
                    else if (cs == kDevLocal && cd == kHost) m.d2h += b;
                    else m.d2d += b;
                }
                rc = dts_put_ts(dq, dtsp);
            }
            if (rc == RAD_OK) rc = dma_put(dq, poll, 6);
            if (dtsp && rc == RAD_OK) rc = dts_put_ts(dq, dtsp + kDtsWords);
            /* A yielding list checks the gate before its first copy and after every piece (copies
             * are cut to piece size), so a hold starting mid-list shares the link for one piece at
             * most. Skipped on a card whose link was never held (no collective, e.g. one card
             * alone), where the checks would cost 5% of a link-bound prefill. */
            const bool yield = (flags & RAD_COPY_YIELD) != 0 && dq->ever_held;
            const uint64_t piece = yield ? std::min(kYieldBytes, kSdmaMaxCopy) : kSdmaMaxCopy;
            const uint64_t ga = (uint64_t)dq->gate.handle + offsetof(amd_signal_t, value);
            const uint32_t gate[6] = { kSdmaPoll | (3u << 28) /* equal */ | (1u << 31) /* memory */,
                                       (uint32_t)ga, (uint32_t)(ga >> 32), 0u, 1u /* the low bit */,
                                       10u /* interval */ | (0xfffu << 16) /* retry forever */ };
            uint64_t since = piece;
            for (size_t i = 0; rc == RAD_OK && i < dma.size(); ++i) {
                const uint64_t bytes = (uint64_t)dma[i].seg->bytes;
                for (uint64_t o = 0; rc == RAD_OK && o < bytes; o += piece) {
                    const uint64_t len = std::min(piece, bytes - o);
                    const uint64_t sa = dma[i].src + o, da = dma[i].dst + o;
                    if (yield && since >= piece) {
                        rc = dma_put(dq, gate, 6);
                        since = 0;
                        if (rc != RAD_OK) break;
                    }
                    const uint32_t cp[7] = { kSdmaCopy, (uint32_t)(len - 1), 0u,
                                             (uint32_t)sa, (uint32_t)(sa >> 32),
                                             (uint32_t)da, (uint32_t)(da >> 32) };
                    rc = dma_put(dq, cp, 7);
                    since += len;
                }
            }
            if (dtsp && rc == RAD_OK) rc = dts_put_ts(dq, dtsp + 2 * kDtsWords);
            if (rc == RAD_OK) {
                /* The low half of `out`'s value; the high half is already zero. */
                const uint32_t fence[4] = { kSdmaFence | (3u << 16) /* uncached */,
                                            (uint32_t)oa, (uint32_t)(oa >> 32), 0u };
                rc = dma_put(dq, fence, 4);
            }
            if (rc == RAD_OK && dq->fin) {
                /* Name the list: the engine writes the number when everything before it is done,
                 * which the room check trusts over the read pointer (see dma_read). */
                const uint32_t k = dq->lists + 1;
                const uint64_t fa = (uint64_t)(uintptr_t)dq->fin;
                const uint32_t finf[4] = { kSdmaFence | (3u << 16) /* uncached */,
                                           (uint32_t)fa, (uint32_t)(fa >> 32), k };
                rc = dma_put(dq, finf, 4);
                if (rc == RAD_OK) {
                    dq->ends[k % kDmaEnds] = dq->w;
                    dq->lists = k;
                }
            }
            dma_kick(dq);
            if (drec >= 0) dts_commit(dts, drec, dq->lists, rc != RAD_OK);
        }
        /* If the ring refused the list, release `out` so the stream does not wait on it forever. */
        if (rc != RAD_OK) hsa_signal_store_screlease(out->h, 0);
        uint64_t idx = 0;
        const int br = barrier(s, out->h, hsa_signal_t{0}, HSA_FENCE_SCOPE_SYSTEM,
                               HSA_FENCE_SCOPE_NONE, &idx);
        if (br == RAD_OK) {
            /* `in` is read by the engine, which is done with it once `out` is written. */
            in->waiters.emplace_back(s->id, idx);
            out->waiters.emplace_back(s->id, idx);
        }
        sig_retire(in);
        sig_retire(out);
        dma.clear();
        card = false;
        if (br != RAD_OK) return br;
        return rc;
    };
    for (int i = 0; i < n; ++i) {
        const RadCopySeg& g = segs[i];
        if (g.bytes == 0) continue;
        if (g.bytes < 0 || !g.src || !g.dst) {
            device_set_error("rad_memcpy_list_async: segment %d (%p <- %p, %lld)", i, g.dst, g.src,
                             (long long)g.bytes);
            return RAD_E_INVAL;
        }
        const void* gd = nullptr;
        const void* gs = nullptr;
        const Loc ld = locate(g.dst, s, &gd);
        const Loc ls = locate(g.src, s, &gs);
        /* The list stays on this card; a peer's memory is copied by kernel. */
        if (capturing() || ld == kPageable || ls == kPageable || ld == kDevPeer || ls == kDevPeer) {
            RAD_TRY(flush());
            RAD_TRY(a_memcpy_async(g.dst, g.src, g.bytes, rs));
            continue;
        }
        card = card || ld == kDevLocal || ls == kDevLocal;
        dma.push_back(Dma{&g, (uint64_t)(uintptr_t)gd, (uint64_t)(uintptr_t)gs});
    }
    return flush();
}

/* A hold or release is one barrier on the holding stream that decrements the gate. It takes
 * effect once everything before it on the stream is done: as the following collective starts, or
 * after the preceding one finishes. A recorded pass holds nothing; holds only pace lists, and a
 * play issues none. */
int a_link_hold(RadStream rs, int on) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_link_hold: not a stream of this backend"); return RAD_E_INVAL; }
    if (capturing()) return RAD_OK;
    /* Only the DMA engine polls the gate. */
    DmaQueue* dq = dma_queue_open(s->ord);
    if (!dq) return RAD_OK;
    std::lock_guard<std::mutex> lk(dq->mu);
    if (dq->held == (on == 1)) {
        device_set_error("rad_link_hold: card %d's link is %s held", s->ord,
                         on == 1 ? "already" : "not");
        return RAD_E_STATE;
    }
    /* Update the state only after the barrier is accepted. */
    if (on != 2)
        RAD_TRY(barrier(s, hsa_signal_t{0}, dq->gate, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_NONE));
    dq->held = on == 1;
    dq->ever_held = dq->ever_held || on == 1;
    return RAD_OK;
}

int a_dma_lane(int device, char* out, int cap) {
    if (device < 0 || device >= kMaxDevices || device >= (int)G().dev.size() || !out || cap <= 0)
        return RAD_E_INVAL;
    const DmaQueue& q = g_dma[device];
    if (!q.tried.load(std::memory_order_acquire))
        std::snprintf(out, (size_t)cap, "copy lists not used: nothing streams weights onto this card");
    else if (q.ok)
        std::snprintf(out, (size_t)cap, "copy lists on DMA engine 0, a queue of this process's own; "
                                        "they give way to the collectives");
    else
        std::snprintf(out, (size_t)cap, "copy lists as copy kernels: %s", q.why.c_str());
    return RAD_OK;
}

/* qfn-on-ds F65 (rad_stream_cu_keep): the queue dispatches only to the card's first n_cu - keep CUs, keep rounded up to
 * whole WGPs (pairs: "devices with work group processors must even-index contiguous pairwise CU enable",
 * hsa_amd_queue_cu_set_mask). The KFD spreads the mask's bits over the shader engines (consecutive pairs to consecutive
 * SE / SH), so the CUs left out are the last WGP slots of every engine, not one engine. Read back with
 * hsa_amd_queue_cu_get_mask; `out_cus` = the enabled CUs it reports. */
int a_stream_cu_keep(RadStream rs, int keep, int* out_cus) {
    Stream* s = ours(rs);
    if (out_cus) *out_cus = 0;
    if (!s || keep < 0) { device_set_error("rad_stream_cu_keep: null or foreign stream, or a negative count"); return RAD_E_INVAL; }
    uint32_t n_cu = 0;
    if (hsa_agent_get_info(s->agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &n_cu) != HSA_STATUS_SUCCESS ||
        n_cu < 4) {
        device_set_error("rad_stream_cu_keep: device %d reports %u compute units", s->ord, n_cu);
        return RAD_E_DEVICE;
    }
    keep = (keep + 1) & ~1;
    if (keep > (int)n_cu - 2) {
        device_set_error("rad_stream_cu_keep: keeping %d of %u CUs leaves this queue no WGP", keep, n_cu);
        return RAD_E_INVAL;
    }
    const uint32_t nbits = (n_cu + 31u) & ~31u;
    std::vector<uint32_t> m(nbits / 32u, 0u);
    const uint32_t on = n_cu - (uint32_t)keep;
    for (uint32_t i = 0; i < on; ++i) m[i / 32u] |= 1u << (i % 32u);
    const hsa_status_t st = keep ? hsa_amd_queue_cu_set_mask(s->q, nbits, m.data()) : hsa_amd_queue_cu_set_mask(s->q, 0, nullptr);
    if (st != HSA_STATUS_SUCCESS && st != HSA_STATUS_CU_MASK_REDUCED) {
        const char* why = nullptr;
        hsa_status_string(st, &why);
        device_set_error("rad_stream_cu_keep: hsa_amd_queue_cu_set_mask(%u of %u CUs) on device %d: %s", on, n_cu, s->ord,
                         why ? why : "?");
        return RAD_E_DEVICE;
    }
    std::vector<uint32_t> g(nbits / 32u, 0u);
    int got = -1;
    const hsa_status_t gs = hsa_amd_queue_cu_get_mask(s->q, nbits, g.data());
    if (gs == HSA_STATUS_SUCCESS) {
        got = 0;
        for (uint32_t w : g) got += __builtin_popcount(w);
    }
    if (out_cus) *out_cus = got;
    /* F66 (bgl4 / bgl5: the read-back counted 64 of 64): every word set and read back, the agent's CU count and both statuses,
     * once a device, so a mask the runtime did not keep is named from the log */
    {
        static std::atomic<uint32_t> said{0};
        const uint32_t bit = 1u << (s->ord & 31);
        if (!(said.fetch_or(bit) & bit)) {
            std::string ws, wg;
            for (size_t i = 0; i < m.size(); ++i) ws += fmt("%s%08x", i ? " " : "", m[i]);
            for (size_t i = 0; i < g.size(); ++i) wg += fmt("%s%08x", i ? " " : "", g[i]);
            RAD_INFO("device %d: CU keep %d of %u CUs: hsa_amd_queue_cu_set_mask(%u bits) = %d, set [%s], "
                     "hsa_amd_queue_cu_get_mask = %d, read back [%s] (%d bits on)", s->ord, keep, n_cu, nbits, (int)st, ws.c_str(),
                     (int)gs, wg.c_str(), got);
        }
    }
    return st == HSA_STATUS_CU_MASK_REDUCED ? 1 : RAD_OK;
}

void* a_link_gate(RadStream rs) {
    Stream* s = ours(rs);
    hsa_signal_t* g = s ? gate_signal(s->ord) : nullptr;
    return g ? (void*)(uintptr_t)(g->handle + offsetof(amd_signal_t, value)) : nullptr;
}

int a_memset_async(void* dst, int value, int64_t bytes, RadStream rs) {
    Stream* s = ours(rs);
    if (!s) { device_set_error("rad_memset_async: not a stream of this backend"); return RAD_E_INVAL; }
    if (bytes == 0) return RAD_OK;
    const void* gd = nullptr;
    const Loc ld = locate(dst, s, &gd);
    if (ld == kPageable) {
        device_set_error("rad_memset_async(%p, %lld): the destination is not device-accessible "
                         "-- RAD_MEM_HOST is pageable and the GPU has never seen it. Use "
                         "RAD_MEM_HOST_PINNED or RAD_MEM_HOST_MAPPED, or memset it on the host.",
                         dst, (long long)bytes);
        return RAD_E_UNSUPPORTED;
    }
    set_next_fence(ld != kDevLocal ? kFenceReleaseSystem : 0);
    const int rc = rad_aql_blit_fill((void*)gd, value, (uint64_t)bytes, s);
    set_next_fence(0);
    return rc < 0 ? RAD_E_DEVICE : RAD_OK;
}

/* ---- VRAM: the room check.
 *
 * In ROCm 7.2 a VRAM allocation the driver refuses kills the process once any queue has been
 * destroyed. On a refusal ROCr frees its caches and retries (GpuAgent::Trim), walking every queue
 * created on the card, but it never removes destroyed queues from that list
 * (GpuAgent::aql_queues_, amd_gpu_agent.cpp), so the walk touches freed memory and SIGSEGVs in
 * libhsa-runtime64.so. Startup destroys queues before its large allocations (the two that measure
 * a queue's cost, and the loader's), so a card short on memory would crash in hipMalloc instead of
 * refusing the arena. Until a ROCr release removes the queue on destroy (develop does), every
 * device allocation is checked here first against what the driver will still give, and refused
 * with what the card has and which processes hold it.
 *
 * The figure is the driver's own (AMDKFD_IOC_AVAILABLE_MEMORY), which its allocation check uses;
 * requests are rounded up to 2 MiB so one the driver rounds up does not slip past. It is a check,
 * not a reservation: memory another process takes in between still reaches the runtime. */

/* What the driver will still allocate on card `ord`, -1 when it will not say. */
int64_t card_available(int ord) {
    if (ord < 0 || ord >= (int)G().dev.size() || G().kfd < 0) return -1;
    kfd_ioctl_get_available_memory_args a{};
    a.gpu_id = G().dev[(size_t)ord].kfd_id;
    if (!a.gpu_id || ioctl(G().kfd, AMDKFD_IOC_AVAILABLE_MEMORY, &a) < 0) return -1;
    return (int64_t)a.available;
}

/* Processes holding VRAM on card `ord`, largest first. The driver lists host pids, which differ
 * from this process's numbering inside a container, so this process is named only when they
 * agree. */
std::string card_holders(int ord) {
    const uint32_t id = G().dev[(size_t)ord].kfd_id;
    std::vector<std::pair<int64_t, long>> held;
    if (DIR* d = opendir("/sys/class/kfd/kfd/proc")) {
        while (dirent* e = readdir(d)) {
            char* end = nullptr;
            const long pid = std::strtol(e->d_name, &end, 10);
            if (end == e->d_name || *end) continue;
            char path[128];
            std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/proc/%ld/vram_%u", pid, id);
            FILE* f = std::fopen(path, "r");
            if (!f) continue;
            long long v = 0;
            if (std::fscanf(f, "%lld", &v) == 1 && v > 0) held.push_back({ (int64_t)v, pid });
            std::fclose(f);
        }
        closedir(d);
    }
    if (held.empty()) return std::string();
    std::sort(held.begin(), held.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    std::string s = fmt(" %zu process(es) hold memory on it, by host process id:", held.size());
    bool self = false;
    for (size_t i = 0; i < held.size() && i < 8; ++i) {
        const bool me = held[i].second == (long)getpid();
        self = self || me;
        s += fmt("%s %ld %s%s", i ? "," : "", held[i].second, humanb(held[i].first).c_str(),
                 me ? " (this process)" : "");
    }
    if (held.size() > 8) s += fmt(", and %zu more", held.size() - 8);
    if (!self) s += "; this process is one of them under the host's numbering";
    return s + ".";
}

/* True when card `ord` can take `bytes` more; otherwise false with the refusal set, `what` naming
 * the call. If the driver gives no figure the allocation is allowed. */
bool card_has_room(int ord, int64_t bytes, const char* what) {
    const int64_t avail = card_available(ord);
    if (avail < 0) return true;
    constexpr int64_t kUnit = (int64_t)2 << 20;
    const int64_t need = (bytes + kUnit - 1) / kUnit * kUnit;
    if (need <= avail) return true;
    device_set_error("%s(%s) on card %d: the driver has %s left to give on it.%s Memory another "
                     "process took after the VRAM budget was measured is the usual cause: stop "
                     "that process, or start this one again once it has gone",
                     what, humanb(bytes).c_str(), ord, humanb(avail).c_str(),
                     card_holders(ord).c_str());
    return false;
}

/* ---- elastic memory, through HSA.
 *
 * HIP's virtual-memory calls create HIP's default-stream queue on the card the first time a range
 * is backed (hipMemCreate hands the pages to HIP's command machinery), a hardware queue this
 * process never submits to. Past a card's concurrent-queue limit it time-slices queues, every
 * kernel pays for the switch, and a rank's two lanes stop overlapping. The same operations through
 * HSA create no queue.
 *
 * A card whose pool reports no allocation granule reports granularity 0, and pools are then sized
 * once and allocated whole (VMem::supported()). A backed range is accessible only to its
 * reservation's card: each elastic pool belongs to one rank, and tensor parallel shares through
 * the all-reduce buffers, not these.
 *
 * The owning card is recorded at reserve time, because a commit must map pages on a device and
 * the vtable names none. Each rank reserves with its own card current, while the thread that later
 * grows a pool may have switched cards since. A mapping's handle is kept until the unmap releases
 * it. */
struct VRes { uintptr_t base; uintptr_t end; int ord; };
std::mutex                                                   g_vres_mu;
std::vector<VRes>                                            g_vres;
std::unordered_map<uintptr_t, hsa_amd_vmem_alloc_handle_t>   g_vmaps;

int vres_ord(const void* addr) {
    const uintptr_t a = (uintptr_t)addr;
    std::lock_guard<std::mutex> lk(g_vres_mu);
    for (const VRes& r : g_vres)
        if (a >= r.base && a < r.end) return r.ord;
    return -1;
}

/* The DRM interface version of card `gpu_id`'s render node, false when it cannot be read. */
bool drm_version(uint32_t gpu_id, int* major, int* minor, std::string* name) {
    /* struct drm_version, a layout fixed since DRM's first release. */
    struct DrmVersion {
        int    major, minor, patch;
        size_t name_len;
        char*  name;
        size_t date_len;
        char*  date;
        size_t desc_len;
        char*  desc;
    };
    const int rm = render_minor(gpu_id);
    if (rm < 0) return false;
    char path[64];
    std::snprintf(path, sizeof path, "/dev/dri/renderD%d", rm);
    const int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return false;
    char nm[32] = {0};
    DrmVersion v{};
    v.name = nm;
    v.name_len = sizeof nm - 1;
    const bool ok = ioctl(fd, _IOWR('d', 0x00, DrmVersion), &v) == 0;
    close(fd);
    if (!ok) return false;
    *major = v.major;
    *minor = v.minor;
    *name = std::string(nm, std::min(v.name_len, sizeof nm - 1));
    return true;
}

/* Whether hsa_amd_vmem mappings on card `dev` return. From HIP 7.16 (ROCm 10.1) the runtime maps
 * a vmem handle with DRM_AMDGPU_GEM_VA, asks the kernel to signal a VM timeline syncobj once the
 * page tables are written, and waits on that point with no timeout. amdgpu reads the timeline
 * fields of GEM_VA from interface 3.64 (Linux 6.16) on; an older kernel ignores them, never
 * signals the point, and the first commit waits forever in drm_syncobj_array_wait_timeout. The
 * ROCm 7.2 runtime maps through the KFD and has no such wait. A card that would hang this way
 * gets no virtual memory management: its pools are carved whole, as on a driver without it. */
bool vmem_maps_return(int dev) {
    static std::once_flag once[kMaxDevices];
    static bool ok[kMaxDevices];
    std::call_once(once[dev], [dev] {
        ok[dev] = true;
        int hip = 0;
        if (hipRuntimeGetVersion(&hip) != hipSuccess || hip < 71600000) return;
        int major = 0, minor = 0;
        std::string name;
        if (!drm_version(G().dev[(size_t)dev].kfd_id, &major, &minor, &name) || name != "amdgpu")
            return;
        if (major > 3 || (major == 3 && minor >= 64)) return;
        ok[dev] = false;
        RAD_WARN("device %d: this kernel's amdgpu interface is %d.%d, and the HIP %d.%d runtime "
                 "waits after every virtual-memory map for a page-table timeline that amdgpu "
                 "signals only from 3.64 (Linux 6.16) on, so a map here would never return. The "
                 "card runs without virtual memory management; a 6.16 or later kernel restores it",
                 dev, major, minor, hip / 10000000, hip / 100000 % 100);
    });
    return ok[dev];
}

int64_t a_vmem_granularity(void) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= (int)G().dev.size()) return 0;
    if (!vmem_maps_return(dev)) return 0;
    size_t gran = 0;
    if (hsa_amd_memory_pool_get_info(G().dev[(size_t)dev].vram,
                                     HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &gran) !=
            HSA_STATUS_SUCCESS || gran == 0)
        return 0;
    /* The pool's granule is only a floor: a map costs tens of us whatever its size. Every pool is
     * already aligned to RAD_ALIGN_POOL, and using it matches the host backend's granule. */
    const int64_t g = (int64_t)gran < (int64_t)RAD_ALIGN_POOL ? (int64_t)RAD_ALIGN_POOL : (int64_t)gran;
    return align_up(g, (int64_t)RAD_ALIGN_POOL);
}

void* a_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0) return nullptr;
    /* The reservation's card decides where a_vmem_commit maps its pages. */
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        device_set_error("vmem: no current device to reserve %lld bytes for", (long long)bytes);
        return nullptr;
    }
    void* p = nullptr;
    if (hsa_amd_vmem_address_reserve_align(&p, (size_t)bytes, 0,
                                           (uint64_t)(align > 0 ? align : 0), 0) !=
            HSA_STATUS_SUCCESS || !p) {
        device_set_error("vmem: %lld bytes of address space could not be reserved",
                         (long long)bytes);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_vres_mu);
    g_vres.push_back({ (uintptr_t)p, (uintptr_t)p + (uintptr_t)bytes, dev });
    return p;
}

void a_vmem_release(void* base, int64_t bytes) {
    if (!base || bytes <= 0) return;
    loc_forget();
    {
        std::lock_guard<std::mutex> lk(g_vres_mu);
        for (size_t i = 0; i < g_vres.size(); ++i)
            if (g_vres[i].base == (uintptr_t)base) { g_vres.erase(g_vres.begin() + (long)i); break; }
    }
    (void)hsa_amd_vmem_address_free(base, (size_t)bytes);
}

/* Backs the range and grants the reservation's card read/write access at once. HSA grants access
 * per mapping, so vmem_protect has nothing to add. */
int a_vmem_commit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    int dev = vres_ord(addr);
    if (dev < 0 && hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    if (dev < 0 || dev >= (int)G().dev.size()) return RAD_E_DEVICE;
    const Dev& d = G().dev[(size_t)dev];
    if (!card_has_room(dev, bytes, "vmem commit")) return RAD_E_NOMEM;
    hsa_amd_vmem_alloc_handle_t h{};
    const hsa_status_t hs = hsa_amd_vmem_handle_create(d.vram, (size_t)bytes, MEMORY_TYPE_NONE, 0, &h);
    if (hs != HSA_STATUS_SUCCESS) {
        device_set_error("vmem: %lld bytes could not be backed on device %d (hsa %d, card_avail %lld)",
                         (long long)bytes, dev, (int)hs, (long long)card_available(dev));
        return RAD_E_NOMEM;
    }
    if (hsa_amd_vmem_map(addr, (size_t)bytes, 0, h, 0) != HSA_STATUS_SUCCESS) {
        (void)hsa_amd_vmem_handle_release(h);
        device_set_error("vmem: a map of %lld bytes at %p failed", (long long)bytes, addr);
        return RAD_E_DEVICE;
    }
    const hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, d.agent };
    if (hsa_amd_vmem_set_access(addr, (size_t)bytes, &acc, 1) != HSA_STATUS_SUCCESS) {
        (void)hsa_amd_vmem_unmap(addr, (size_t)bytes);
        (void)hsa_amd_vmem_handle_release(h);
        device_set_error("vmem: device %d could not be given access to %p", dev, addr);
        return RAD_E_DEVICE;
    }
    std::lock_guard<std::mutex> lk(g_vres_mu);
    g_vmaps[(uintptr_t)addr] = h;
    loc_forget();   /* the range is backed, no longer only reserved */
    return RAD_OK;
}

int a_vmem_protect(void* addr, int64_t bytes) {
    return (!addr || bytes <= 0) ? RAD_E_INVAL : RAD_OK;
}

int a_vmem_decommit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    loc_forget();
    hsa_amd_vmem_alloc_handle_t h{};
    bool have = false;
    {
        std::lock_guard<std::mutex> lk(g_vres_mu);
        auto it = g_vmaps.find((uintptr_t)addr);
        if (it != g_vmaps.end()) { h = it->second; have = true; g_vmaps.erase(it); }
    }
    if (hsa_amd_vmem_unmap(addr, (size_t)bytes) != HSA_STATUS_SUCCESS) {
        device_set_error("vmem: an unmap of %lld bytes at %p failed", (long long)bytes, addr);
        return RAD_E_DEVICE;
    }
    if (have) (void)hsa_amd_vmem_handle_release(h);
    return RAD_OK;
}

/* ------------------------------------------------------------------ pinned host memory, in pieces
 *
 * Every pinned or mapped host allocation is one address range locked in pieces of at most
 * kPinPiece, because of the IOMMU. Card-reachable host memory is a userptr buffer object that the
 * kernel DMA-maps per card as one scatterlist. On Intel VT-d in scalable mode that mapping fails
 * for any single buffer over ~2.5 GiB, so a large host pool allocated whole is refused far below
 * the driver's pinned-memory cap. iommu=pt allows the large pin but removes peer access, which
 * every multi-rank kernel needs, so translation must stay on.
 *
 * The lock is ROCr's hsa_amd_memory_lock_to_pool, the same userptr pin hipHostMalloc makes, one
 * buffer object per call. hsa_amd_pointer_info does not report locked ranges, so locate() answers
 * from g_pinned and HIP is never asked. (hipHostRegister would record them in HIP, which the
 * copies do not read.)
 *
 * The cards still see one range: each piece is mapped at its host address, so the pieces are
 * contiguous on the card too. This is checked per piece, because the pools, the mover and the
 * activation arena all hand kernels base + offset.
 *
 * In-place mapping needs the KFD's SVM API, through which ROCr's thunk registers the range.
 * Without it (e.g. amdgpu could not register card memory with HMM, seen in a KVM guest with
 * passed-through cards) each lock becomes a userptr buffer object at an address from the thunk's
 * aperture: below the host address, with a guard page between pieces, so pieces are neither in
 * place nor contiguous. hsa_amd_vmem cannot join them (ROCm 7.2 refuses a vmem handle on the host
 * pool), but a host-pool allocation can: the thunk maps it for the CPU at the cards' address. It
 * is one buffer object, so a host whose IOMMU refuses large pins and whose driver lacks SVM has no
 * large pinned range at all; the refusal names both. The path is chosen by
 * HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, the capability the thunk uses, and logged once.
 *
 * Kept from hipHostMalloc: huge pages advised from 2 MiB up, preferred NUMA node nearest the
 * current card (ROCr allocates from that node's pool), fine-grained coherence (the pool locked
 * to), and access from every card. The memory is private anonymous, not hipHostMalloc's shared
 * kind: shared anonymous memory is shmem, whose huge pages follow
 * transparent_hugepage/shmem_enabled (`never` on stock Ubuntu), while private memory follows
 * transparent_hugepage/enabled (`madvise` there). Under IOMMU translation each page is its own
 * translation, and streaming from a 4 KiB-page pool made prefill 10-21% slower. MADV_DONTFORK
 * keeps a forked child from copying the pinned range whole.
 *
 * kPinPiece is a power of two well under the failing size; the cost is one buffer object per
 * piece per card, a few dozen for the largest pools. */
constexpr int64_t kPinPiece = (int64_t)1 << 30;

/* The NUMA node sysfs reports for the current card, -1 when it reports none. */
int current_card_numa_node() {
    int dev = 0;
    char bus[64] = {0};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != hipSuccess || !bus[0])
        return -1;
    for (char* c = bus; *c; ++c) *c = (char)std::tolower((unsigned char)*c);
    char path[160];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/numa_node", bus);
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}

/* MPOL_PREFERRED | MPOL_F_STATIC_NODES, the policy ROCr's host allocations use. On refusal (seccomp
 * blocking mbind, a node without memory) pages land on the first-touching node, a placement cost
 * only: warn once and continue. */
void prefer_numa_node(void* p, int64_t len, int node) {
    constexpr int kMaxNodes = 1024;
    constexpr int kBits = 8 * (int)sizeof(unsigned long);
    if (node < 0 || node >= kMaxNodes) return;
    unsigned long mask[kMaxNodes / kBits] = {};
    mask[node / kBits] |= 1ul << (node % kBits);
    constexpr int kMpolPreferred = 1, kMpolStaticNodes = 1 << 15;
    if (::syscall(SYS_mbind, p, (unsigned long)len, kMpolPreferred | kMpolStaticNodes, mask,
                  (unsigned long)kMaxNodes + 1, 0u) == 0)
        return;
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        RAD_WARN("device: pinned host memory could not prefer NUMA node %d, the one nearest the "
                 "card (mbind: %s); its pages land on whichever node touches them first", node,
                 std::strerror(errno));
}

/* With transparent huge pages off, pinned ranges get 4 KiB pages whatever they advise. Warned
 * once, because under IOMMU translation that slows streaming from the host pool and nothing else
 * in the log would explain it. */
void warn_if_no_huge_pages() {
    static std::atomic<bool> said{false};
    if (said.exchange(true)) return;
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string mode;
    if (!std::getline(f, mode) || mode.find("[never]") == std::string::npos) return;
    RAD_WARN("device: transparent huge pages are off (/sys/kernel/mm/transparent_hugepage/enabled "
             "is never), so pinned host memory gets 4 KiB pages; where an IOMMU translates the "
             "cards' reads, streaming from the host pool is slower. 'madvise' gives the pinned "
             "ranges huge pages and nothing else.");
}

const char* hsa_why(hsa_status_t st) {
    const char* m = nullptr;
    return hsa_status_string(st, &m) == HSA_STATUS_SUCCESS && m ? m : "unknown HSA status";
}

/* Whether the driver offers the SVM API, so a locked piece is mapped in place. */
bool svm_in_place() {
    static const bool on = [] {
        bool svm = false;
        if (hsa_system_get_info((hsa_system_info_t)HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm) !=
            HSA_STATUS_SUCCESS)
            svm = false;
        if (!svm)
            RAD_INFO("device: the kernel driver offers no SVM API, so a pinned host range is one "
                     "allocation of the host pool rather than locked in pieces of %s",
                     humanb(kPinPiece).c_str());
        return svm;
    }();
    return on;
}

/* The range as one host-pool allocation, for a driver without the SVM API. The pool aligns only
 * a buffer's end to 2 MiB, so one extra alignment is requested and the base rounded up within it. */
void* pin_whole(int64_t bytes, const std::vector<hsa_agent_t>& cards) {
    const int64_t align = RAD_ALIGN_POOL;
    const int64_t len = align_up(bytes, 4096);
    const int64_t ask = align_up(len, align) + align;
    void* q = nullptr;
    hsa_status_t st = hsa_amd_memory_pool_allocate(G().host_fine, (size_t)ask, 0, &q);
    if (st != HSA_STATUS_SUCCESS) {
        device_set_error("rad_dev_alloc(%s): the kernel driver offers no SVM API, so a pinned "
                         "range has to be one allocation of the host pool (locked pieces would "
                         "land apart on the cards), and the pool refused %s: %s",
                         humanb(bytes).c_str(), humanb(ask).c_str(), hsa_why(st));
        return nullptr;
    }
    st = hsa_amd_agents_allow_access((uint32_t)cards.size(), cards.data(), nullptr, q);
    if (st != HSA_STATUS_SUCCESS) {
        device_set_error("rad_dev_alloc(%s): giving the cards access to the host-pool range: %s",
                         humanb(bytes).c_str(), hsa_why(st));
        (void)hsa_amd_memory_pool_free(q);
        return nullptr;
    }
    char* const p = (char*)(((uintptr_t)q + (uintptr_t)align - 1) & ~((uintptr_t)align - 1));
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    g_pinned.emplace((uintptr_t)p, Pinned{len, q});
    return p;
}

/* Locks [p, p + len) in pieces of at most kPinPiece for every card, each mapped on the cards at
 * its host address. On failure sets the device error for `who` (asked for `bytes`), unlocks what
 * was locked and returns false; the mapping stays the caller's to unmap. */
bool lock_pieces(char* p, int64_t len, int64_t bytes, std::vector<hsa_agent_t>& cards,
                 const char* who) {
    const int pieces = (int)((len + kPinPiece - 1) / kPinPiece);
    int done = 0;
    for (; done < pieces; ++done) {
        const int64_t off = (int64_t)done * kPinPiece;
        const int64_t n = std::min(kPinPiece, len - off);
        void* on_card = nullptr;
        const hsa_status_t st = hsa_amd_memory_lock_to_pool(p + off, (size_t)n, cards.data(),
                                                            (int)cards.size(), G().host_fine, 0,
                                                            &on_card);
        if (st != HSA_STATUS_SUCCESS) {
            device_set_error("%s(%s): locking piece %d of %d (%s at +%s): %s", who,
                             humanb(bytes).c_str(), done + 1, pieces, humanb(n).c_str(),
                             humanb(off).c_str(), hsa_why(st));
            break;
        }
        if (on_card != p + off) {
            ++done;
            device_set_error("%s(%s): piece %d of %d is mapped on the cards at %p, not "
                             "at its host address %p, so the pieces are not one range there, "
                             "although the kernel driver reports the SVM API that maps a lock in "
                             "place",
                             who, humanb(bytes).c_str(), done, pieces, on_card, (void*)(p + off));
            break;
        }
    }
    if (done < pieces) {
        for (int i = 0; i < done; ++i) (void)hsa_amd_memory_unlock(p + (int64_t)i * kPinPiece);
        return false;
    }
    return true;
}

void* pin_pieces(int64_t bytes) {
    std::vector<hsa_agent_t> cards;
    for (const Dev& d : G().dev) cards.push_back(d.agent);
    if (!svm_in_place()) return pin_whole(bytes, cards);

    const int64_t align = RAD_ALIGN_POOL;
    const int64_t len = align_up(bytes, 4096);
    /* Map one alignment extra and trim both ends so the range starts on a 2 MiB boundary: a
     * pool's fixed-stride slots inherit its base alignment, and huge pages need it. */
    void* m = ::mmap(nullptr, (size_t)(len + align), PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        device_set_error("rad_dev_alloc(%s): mmap: %s", humanb(bytes).c_str(), std::strerror(errno));
        return nullptr;
    }
    const uintptr_t lo = (uintptr_t)m;
    const uintptr_t at = (lo + (uintptr_t)align - 1) & ~((uintptr_t)align - 1);
    if (at > lo) ::munmap(m, at - lo);
    if (lo + (uintptr_t)align > at) ::munmap((void*)(at + (uintptr_t)len), lo + (uintptr_t)align - at);
    char* const p = (char*)at;

    prefer_numa_node(p, len, current_card_numa_node());
    if (len >= ((int64_t)2 << 20)) {
        ::madvise(p, (size_t)len, MADV_HUGEPAGE);
        warn_if_no_huge_pages();
    }
    (void)::madvise(p, (size_t)len, MADV_DONTFORK);

    if (!lock_pieces(p, len, bytes, cards, "rad_dev_alloc")) {
        ::munmap(p, (size_t)len);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    g_pinned.emplace((uintptr_t)p, Pinned{len, nullptr});
    return p;
}

/* pin_pieces over a shared file mapping instead of private anonymous memory: the pages are the
 * file's (a tmpfs file other processes map too) and the lock takes them in place. The file maps
 * onto a 2 MiB boundary inside a reservation made with one alignment extra, then the ends are
 * trimmed. MADV_HUGEPAGE is advised but shmem follows shmem_enabled, not it. A tmpfs page is
 * swappable until the lock pins it, so MLOCK_ONFAULT keeps the pages in memory meanwhile; a
 * refusal (the memlock limit) costs only that. */
void* pin_pieces_file(int64_t bytes, int fd, int64_t foff) {
    std::vector<hsa_agent_t> cards;
    for (const Dev& d : G().dev) cards.push_back(d.agent);
    if (!svm_in_place()) {
        device_set_error("rad_dev_map_file(%s): a file range is pinned in place only through the "
                         "kernel driver's SVM API, which this host lacks, so ram=DIR needs it",
                         humanb(bytes).c_str());
        return nullptr;
    }

    const int64_t align = RAD_ALIGN_POOL;
    const int64_t len = align_up(bytes, 4096);
    void* m = ::mmap(nullptr, (size_t)(len + align), PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        device_set_error("rad_dev_map_file(%s): mmap: %s", humanb(bytes).c_str(),
                         std::strerror(errno));
        return nullptr;
    }
    const uintptr_t lo = (uintptr_t)m;
    const uintptr_t at = (lo + (uintptr_t)align - 1) & ~((uintptr_t)align - 1);
    if (::mmap((void*)at, (size_t)len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd,
               (off_t)foff) == MAP_FAILED) {
        device_set_error("rad_dev_map_file(%s): mmap of the file at +%s: %s", humanb(bytes).c_str(),
                         humanb(foff).c_str(), std::strerror(errno));
        ::munmap(m, (size_t)(len + align));
        return nullptr;
    }
    if (at > lo) ::munmap(m, at - lo);
    if (lo + (uintptr_t)align > at) ::munmap((void*)(at + (uintptr_t)len), lo + (uintptr_t)align - at);
    char* const p = (char*)at;

    if (len >= ((int64_t)2 << 20)) (void)::madvise(p, (size_t)len, MADV_HUGEPAGE);
    (void)::madvise(p, (size_t)len, MADV_DONTFORK);
    if (::mlock2(p, (size_t)len, MLOCK_ONFAULT) != 0)
        RAD_WARN("device: the shared file range %p (%s) could not be locked against swap (mlock2: "
                 "%s)", (void*)p, humanb(len).c_str(), std::strerror(errno));
    prefer_numa_node(p, len, current_card_numa_node());

    if (!lock_pieces(p, len, bytes, cards, "rad_dev_map_file")) {
        ::munmap(p, (size_t)len);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    g_pinned.emplace((uintptr_t)p, Pinned{len, nullptr});
    return p;
}

void unpin_pieces(void* p) {
    Pinned r;
    {
        std::lock_guard<std::mutex> lk(g_pinned_mu);
        auto it = g_pinned.find((uintptr_t)p);
        if (it == g_pinned.end()) {
            RAD_WARN("rad_dev_free(%p): not the base of a pinned range this backend handed out; "
                     "leaked rather than unpinned", p);
            return;
        }
        r = it->second;
        g_pinned.erase(it);
    }
    if (r.pool) {
        const hsa_status_t st = hsa_amd_memory_pool_free(r.pool);
        if (st != HSA_STATUS_SUCCESS)
            RAD_WARN("device: freeing pinned host-pool range %p: %s", r.pool, hsa_why(st));
        return;
    }
    const int64_t len = r.len;
    for (int64_t off = 0; off < len; off += kPinPiece) {
        const hsa_status_t st = hsa_amd_memory_unlock((char*)p + off);
        if (st != HSA_STATUS_SUCCESS)
            RAD_WARN("device: unlocking pinned piece %p: %s", (void*)((char*)p + off), hsa_why(st));
    }
    ::munmap(p, (size_t)len);
}

bool pinned_kind(int kind) { return kind == RAD_MEM_HOST_PINNED || kind == RAD_MEM_HOST_MAPPED; }

/* Device and pageable memory come from HIP's allocation calls; the pinned kinds are locked in
 * pieces. RAD_MEM_HOST_PINNED (mover staging and the O_DIRECT landing zone, spec §5.4) and
 * RAD_MEM_HOST_MAPPED (the zero-copy execution site, spec §5.1) are the same thing here: a locked
 * range every card addresses at its host address. */
void* (*g_hip_alloc)(int64_t, int) = nullptr;
void* a_alloc(int64_t bytes, int kind) {
    if (kind == RAD_MEM_DEVICE && bytes > 0) {
        int dev = -1;
        if (hipGetDevice(&dev) == hipSuccess && !card_has_room(dev, bytes, "rad_dev_alloc"))
            return nullptr;
    }
    if (!pinned_kind(kind)) {
        void* p = g_hip_alloc(bytes, kind);
        note_alloc(p, bytes, kind);
        return p;
    }
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    void* p = pin_pieces(bytes);
    note_alloc(p, bytes, kind);
    return p;
}

void* a_map_file(int fd, int64_t foff, int64_t bytes) {
    if (fd < 0 || foff < 0 || bytes <= 0) {
        device_set_error("rad_dev_map_file(%d, %lld, %lld): a file, a non-negative offset and a "
                         "positive size are needed", fd, (long long)foff, (long long)bytes);
        return nullptr;
    }
    void* p = pin_pieces_file(bytes, fd, foff);
    note_alloc(p, bytes, RAD_MEM_HOST_MAPPED);
    return p;
}

/* Every free invalidates locate()'s cache first. */
void (*g_hip_free)(void*, int) = nullptr;
void a_free(void* p, int kind) {
    loc_forget();
    if (!p) return;
    note_free(p);
    if (pinned_kind(kind)) unpin_pieces(p);
    else if (g_hip_free) g_hip_free(p, kind);
}

/* A pinned range has the same address on host and device, interior addresses included. */
void* (*g_hip_host_ptr)(void*) = nullptr;
void* (*g_hip_device_ptr)(void*) = nullptr;
void* a_host_ptr(void* p) { return pinned_range(p, nullptr, nullptr) ? p : g_hip_host_ptr(p); }
void* a_device_ptr(void* p) { return pinned_range(p, nullptr, nullptr) ? p : g_hip_device_ptr(p); }

/* ------------------------------------------------------------------ plugin device code */

size_t a_code_mark(void) {
    Registry& r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.order.size();
}

/* Whether every fat binary registered in [from, to) has a code object `device` runs. Makes the
 * same choice as the first launch (module_meta), early enough that a library with nothing for
 * this card is left out of selection instead of failing at its first launch. */
int a_code_runs(size_t from, size_t to, int device, char* why, int cap) {
    if (device < 0 || (size_t)device >= G().dev.size()) return RAD_E_INVAL;
    const std::vector<std::string>& isas = G().dev[(size_t)device].isas;
    std::vector<const void*> bundles;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        for (size_t i = from; i < to && i < r.order.size(); ++i) bundles.push_back(r.order[i]->bundle);
    }
    for (const void* b : bundles) {
        const void* co = nullptr;
        size_t size = 0;
        std::string err;
        if (!bundle_code_object(b, isas, &co, &size, &err)) {
            if (why && cap > 0) std::snprintf(why, (size_t)cap, "%s", err.c_str());
            return 0;
        }
    }
    return 1;
}

DeviceBackend g_aql;

}  // namespace

namespace aql {
bool ride_reusable(void* token) {
    Sig* g = static_cast<Sig*>(token);
    if (!g) return false;
    std::lock_guard<std::mutex> lk(pool().mu);
    return reusable(g);
}
WaitkCounts waitk_counts() {
    WaitkCounts c;
    c.kernels = g_waitk_kernels.load(std::memory_order_relaxed);
    c.met = g_waitk_met.load(std::memory_order_relaxed);
    c.captured = g_waitk_captured.load(std::memory_order_relaxed);
    return c;
}
void waitk_set_for_test(int mode) { g_waitk_test.store(mode < 0 ? -1 : mode >= 2 ? 2 : mode, std::memory_order_relaxed); }
int waitk_mode_now() { return waitk_mode(); }   /* Qwen loop round 64 (fn4 aql_waitk), as the DS line's tp8 loop W1s export */
}  // namespace aql

size_t aql_code_registered(void) { return a_code_mark(); }

/* tp8 loop F24: every registered fat binary's code object on card `device` now, as its first launch would load it (resolve ->
 * module_load: the same image choice, the same executable), so that no module is loaded while the engine serves. */
int aql_code_preload(int device, AqlPreload* out) {
    using namespace aql;
    if (out) *out = AqlPreload{};
    if (!G().ok || device < 0 || (size_t)device >= G().dev.size()) return RAD_E_UNSUPPORTED;
    std::vector<Module*> mods;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        for (const auto& kv : r.by_handle)
            if (kv.second && std::find(mods.begin(), mods.end(), kv.second) == mods.end()) mods.push_back(kv.second);
    }
    const std::vector<std::string>& isas = G().dev[(size_t)device].isas;
    if (isas.empty()) return RAD_E_UNSUPPORTED;
    const auto t0 = std::chrono::steady_clock::now();
    AqlPreload p;
    for (Module* m : mods) {
        std::lock_guard<std::mutex> lk(m->mu);
        if (m->loaded[device]) { ++p.already; continue; }
        ModuleImage& im = m->image[isas.front()];
        if (!im.parsed) {   /* as module_meta parses it */
            im.parsed = true;
            if (bundle_code_object(m->bundle, isas, &im.co, &im.size, &im.err)) {
                std::vector<KernelMeta> ks;
                if (!code_object_kernels(im.co, im.size, &ks, &im.err)) im.co = nullptr;
                else for (KernelMeta& k : ks) im.meta.emplace(k.symbol, std::move(k));
            } else {
                im.co = nullptr;
            }
        }
        if (!im.co) { ++p.none; continue; }   /* nothing for this card: its first launch reports it, as before */
        std::string why;
        if (module_load(m, device, im, &why)) { ++p.loaded; p.bytes += (int64_t)im.size; }
        else ++p.failed;
    }
    p.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out) *out = p;
    return RAD_OK;
}

/* tp8 loop P31 (RADIANCE_AQL_PRELOAD=2): every registered kernel resolved on card `device` now, as its first launch there
 * would (resolve: the module's code object, its symbol, the argument layout), so no first launch resolves while serving.
 * A kernel that cannot resolve keeps the reason its first launch reports, as before. */
int aql_code_resolve_all(int device, int64_t* resolved, int64_t* refused, double* ms, double* alloc_ms) {
    using namespace aql;
    if (resolved) *resolved = 0;
    if (refused) *refused = 0;
    if (ms) *ms = 0;
    if (alloc_ms) *alloc_ms = -1;
    if (!G().ok || device < 0 || (size_t)device >= G().dev.size()) return RAD_E_UNSUPPORTED;
    /* HIP's own allocator on this card, used first by a library's first-use block (hipMalloc in libr4d's split_ctr / the stage
     * ops' counter_for) -- once here, timed, so that first use is not inside a pass */
    {
        int prev = -1;
        (void)hipGetDevice(&prev);
        if (hipSetDevice(device) == hipSuccess) {
            const auto a0 = std::chrono::steady_clock::now();
            void* p = nullptr;
            if (hipMalloc(&p, 64) == hipSuccess && p) (void)hipFree(p);
            if (alloc_ms) *alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
        }
        if (prev >= 0) (void)hipSetDevice(prev);
    }
    std::vector<Func*> fns;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        fns.reserve(r.by_stub.size());
        for (const auto& kv : r.by_stub)
            if (kv.second) fns.push_back(kv.second);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int64_t ok = 0, no = 0;
    for (Func* fn : fns) {
        if (fn->rec[device].load(std::memory_order_acquire)) continue;
        if (resolve(fn, device)) ++ok;
        else ++no;
    }
    t_resolve_ns = t_resolve_n = 0;   /* bring-up's, not an issue's */
    if (resolved) *resolved = ok;
    if (refused) *refused = no;
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return RAD_OK;
}

/* tp8 loop P31: this thread's first-launch resolve time and count since the last call (RADIANCE_SLOW_ISSUE_MS) */
void aql_resolves_take(uint64_t* ns, uint64_t* n) {
    if (ns) *ns = aql::t_resolve_ns;
    if (n) *n = aql::t_resolve_n;
    aql::t_resolve_ns = aql::t_resolve_n = 0;
}

const DeviceBackend* aql_backend_if_present(void) {
    static const DeviceBackend* b = []() -> const DeviceBackend* {
        const DeviceBackend* hip = hip_backend_if_present();
        if (!hip) return nullptr;
        /* The interposition must be live, or plugin launches would hand HIP queues it does not
         * know. It is live when this executable exports hipLaunchKernel, as every target linking
         * the core does (core/CMakeLists.txt); otherwise it is a build error, reported as such. */
        void* bound = dlsym(RTLD_DEFAULT, "hipLaunchKernel");
        if (bound != reinterpret_cast<void*>(&::hipLaunchKernel)) {
            RAD_ERR("device: this executable does not export hipLaunchKernel, so kernel plugins "
                    "would launch through HIP onto queues HIP does not own. Link it with the "
                    "core's interface link options.");
            std::abort();
        }
        if (!init_devices()) {
            RAD_ERR("device: the AQL backend cannot start: %s", G().why.c_str());
            std::abort();
        }
        G().ok = true;
        g_aql = *hip;
        g_aql.name = "aql";
        g_hip_alloc = hip->alloc;
        g_hip_free = hip->free;
        g_hip_host_ptr = hip->host_ptr;
        g_hip_device_ptr = hip->device_ptr;
        g_aql.alloc = a_alloc;
        g_aql.map_file = a_map_file;
        g_aql.free = a_free;
        g_aql.host_ptr = a_host_ptr;
        g_aql.device_ptr = a_device_ptr;
        g_aql.stream_create = a_stream_create;
        g_aql.stream_destroy = a_stream_destroy;
        g_aql.stream_sync = a_stream_sync;
        g_aql.event_create = a_event_create;
        g_aql.event_destroy = a_event_destroy;
        g_aql.event_record = a_event_record;
        g_aql.event_wait = a_event_wait;
        g_aql.event_query = a_event_query;
        g_aql.event_sync = a_event_sync;
        g_aql.host_wrote = a_host_wrote;
        g_aql.stamp_live = a_stamp_live;   /* Qwen loop round 72 (RADIANCE_AQL_STAMP_LIVE) */
        g_aql.memcpy_rec = a_memcpy_rec;   /* qwen-amd decode-fusion lane fix TC-a */
        g_aql.htl = a_htl;                 /* qwen-mem profiling kit GO22 (RADIANCE_HOST_TL) */
        g_aql.event_elapsed_ms = a_event_elapsed_ms;
        g_aql.memcpy_async = a_memcpy_async;
        g_aql.memcpy_2d_async = a_memcpy_2d_async;
        g_aql.memset_async = a_memset_async;
        g_aql.memcpy_ranges_async = a_memcpy_ranges_async;
        g_aql.memcpy_list_async = a_memcpy_list_async;
        g_aql.link_hold = a_link_hold;
        g_aql.link_gate = a_link_gate;
        g_aql.xp_supported = a_xp_supported;
        g_aql.xp_stream_create = a_xp_stream_create;
        g_aql.ride = a_ride;
        g_aql.ride_wait = a_ride_wait;
        g_aql.ride_release = a_ride_release;
        g_aql.xp_list = a_xp_list;
        g_aql.xp_behind = a_xp_behind;
        g_aql.xp_depth  = a_xp_depth;
        g_aql.alloc_uncached = a_alloc_uncached;
        g_aql.free_uncached = a_free_uncached;
        g_aql.dma_lane = a_dma_lane;
        g_aql.stuck_ms = stuck_ms;
        g_aql.vmem_granularity = a_vmem_granularity;
        g_aql.vmem_reserve = a_vmem_reserve;
        g_aql.vmem_release = a_vmem_release;
        g_aql.vmem_commit = a_vmem_commit;
        g_aql.vmem_decommit = a_vmem_decommit;
        g_aql.vmem_protect = a_vmem_protect;
        g_aql.tape_begin = a_tape_begin;
        g_aql.tape_mark = a_tape_mark;
        g_aql.tape_pause = a_tape_pause;
        g_aql.tape_end = a_tape_end;
        g_aql.tape_len = a_tape_len;
        g_aql.tape_play = a_tape_play;
        g_aql.tape_diff = a_tape_diff;
        g_aql.tape_record = a_tape_record;
        g_aql.code_mark = a_code_mark;
        g_aql.code_runs = a_code_runs;
        g_aql.tape_set_overlap = a_tape_set_overlap;
        g_aql.tape_set_noacq = a_tape_set_noacq;
        g_aql.tape_rec_ika = a_tape_rec_ika;
        g_aql.tape_destroy = a_tape_destroy;
        g_aql.stream_gate = a_stream_gate;
        g_aql.gate_open = a_gate_open;
        g_aql.gate_room = a_gate_room;
        g_aql.event_dma = a_event_dma;
        g_aql.stream_cu_keep = a_stream_cu_keep;   /* qfn-on-ds F65 */
        return &g_aql;
    }();
    return b;
}

int64_t aql_pageable_bytes(void) { return aql::g_pageable_bytes.load(std::memory_order_relaxed); }

int aql_force_host_kargs(void) {
    if (aql::G().ok) return RAD_E_STATE;
    aql::g_force_host_kargs.store(true, std::memory_order_release);
    return RAD_OK;
}

int aql_vmem_device_of(const void* addr, int* dev) {
    const int d = vres_ord(addr);
    if (d < 0) return RAD_E_NOTFOUND;
    *dev = d;
    return RAD_OK;
}

}  // namespace rad

/* ================================================================== the HIP entry points
 *
 * Defined in the executable, so the dynamic linker binds plugin references here ahead of the HIP
 * runtime. Each forwards anything not on this backend's streams to HIP. */

using namespace rad::aql;

extern "C" {

void** __hipRegisterFatBinary(const void* data) {
    void** h = real().reg_fat ? real().reg_fat(data) : nullptr;
    /* The wrapper is { magic, version, binary, reserved }; `binary` is the offload bundle. */
    struct Wrapper { unsigned magic, version; const void* binary; void* reserved; };
    const Wrapper* w = static_cast<const Wrapper*>(data);
    if (w && w->binary) {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        /* HIP returns no handle for a fat binary with nothing for any visible device. It is still
         * recorded (unlaunchable) so the plugin loader's check (a_code_runs) can catch it. */
        if (!h) {
            Module* m = new Module();
            m->bundle = w->binary;
            r.order.push_back(m);
            return h;
        }
        Module*& m = r.by_handle[h];
        /* HIP may reuse a handle after a plugin is unloaded (the loader closes refused ones); it
         * then names a new fat binary, and the old record's code object points into an unmapped
         * image. Records are never freed (see __hipUnregisterFatBinary), so the old one is
         * abandoned. */
        if (!m || m->bundle != w->binary) m = new Module();
        m->bundle = w->binary;
        r.order.push_back(m);
    }
    return h;
}

void __hipRegisterFunction(void** modules, const void* host_fn, char* device_fn,
                           const char* device_name, unsigned thread_limit, void* tid, void* bid,
                           void* block_dim, void* grid_dim, int* wsize) {
    if (real().reg_fn)
        real().reg_fn(modules, host_fn, device_fn, device_name, thread_limit, tid, bid, block_dim,
                      grid_dim, wsize);
    Registry& r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.by_handle.find(modules);
    if (it == r.by_handle.end() || !host_fn || !device_name) return;
    Func*& f = r.by_stub[host_fn];
    if (!f) f = new Func();
    f->mod = it->second;
    f->name = device_name;
}

void __hipUnregisterFatBinary(void** modules) {
    /* The module's executables and records stay: a process unloading a kernel plugin is exiting,
     * and a late launch would dereference them. */
    if (real().unreg_fat) real().unreg_fat(modules);
}

hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t shm, hipStream_t st) {
    Stream* s = ours(st);
    if (!s) {
        g_hip_streams_used.store(true, std::memory_order_relaxed);
        return real().launch ? real().launch(f, g, b, args, shm, st) : hipErrorNotSupported;
    }
    const uint8_t fence = t_next_fence;
    t_next_fence = 0;
    std::string why;
    KernelRec* k = kernel_for(f, s->ord, &why);
    if (!k) {
        RAD_ERR("device %d: cannot dispatch a kernel: %s", s->ord, why.c_str());
        return ret(hipErrorInvalidDeviceFunction);
    }
    return ret(dispatch(s, k, g, b, args, shm, fence) < 0 ? hipErrorLaunchFailure : hipSuccess);
}

hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t st) {
    if (!ours(st)) {
        g_hip_streams_used.store(true, std::memory_order_relaxed);
        return real().memcpy2d ? real().memcpy2d(dst, dpitch, src, spitch, width, height, kind, st)
                               : hipErrorNotSupported;
    }
    return ret(rad_memcpy_2d_async(dst, (int64_t)dpitch, src, (int64_t)spitch, (int64_t)width,
                                   (int64_t)height, (RadStream)st) < 0 ? hipErrorInvalidValue
                                                                       : hipSuccess);
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t st) {
    if (!ours(st)) {
        g_hip_streams_used.store(true, std::memory_order_relaxed);
        return real().memcpy ? real().memcpy(dst, src, bytes, kind, st) : hipErrorNotSupported;
    }
    return ret(rad_memcpy_async(dst, src, (int64_t)bytes, (RadStream)st) < 0 ? hipErrorInvalidValue
                                                                             : hipSuccess);
}

hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t st) {
    if (!ours(st)) {
        g_hip_streams_used.store(true, std::memory_order_relaxed);
        return real().memset ? real().memset(dst, value, bytes, st) : hipErrorNotSupported;
    }
    return ret(rad_memset_async(dst, value, (int64_t)bytes, (RadStream)st) < 0 ? hipErrorInvalidValue
                                                                              : hipSuccess);
}

/* A synchronous fill on one of the backend's own queues for the current device. Kernel libraries
 * zero small private blocks this way (an all-reduce's flags at init, a split-K GEMM's arrival
 * counters on first use), and HIP would create its default-stream queues on the card to serve
 * them: extra hardware queues that make the card time-slice, so every kernel pays a switch and a
 * rank's two lanes stop overlapping.
 *
 * The fill runs on the first queue this process made on the device (the owning rank's compute
 * stream) and is waited for. A device with no queue yet (a peer's buffers set up before its rank
 * starts) gets a temporary one for the call. Never recorded into a tape: it runs once. */
/* tp8 loop P31: RADIANCE_AQL_MEMSET_OWNQ=1 runs every such fill on a queue of its own made for the call (as a device with no
 * queue gets today) and waits for that queue only: the same bytes, complete when it returns, without waiting for the compute
 * stream's backlog -- a library's first-use zeroing inside a launch (libr4d split_ctr / the stage ops' counter_for) otherwise
 * waits there for every part already issued on the card. With RADIANCE_SLOW_ISSUE_MS=X a fill that took >= X ms says so. */
static const bool g_memset_ownq = [] {
    const char* e = std::getenv("RADIANCE_AQL_MEMSET_OWNQ");
    return e && e[0] == '1' && !e[1];
}();
static std::atomic<int> g_memset_lines{0};
}  // extern "C"
namespace rad { double slow_issue_ms(); }
extern "C" {

hipError_t hipMemset(void* dst, int value, size_t bytes) {
    if (!G().ok) return real().memset_sync ? real().memset_sync(dst, value, bytes) : hipErrorNotSupported;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess) return ret(hipErrorInvalidDevice);
    const auto t0 = std::chrono::steady_clock::now();
    Stream* s = nullptr;
    if (!g_memset_ownq) {
        std::lock_guard<std::mutex> lk(G().streams_mu);
        for (Stream* x : G().streams)
            if (x->ord == dev) { s = x; break; }
    }
    RadStream own = nullptr;
    if (!s) {
        if (rad_stream_create(&own, 0) < 0) return ret(hipErrorOutOfMemory);
        s = ours(own);
    }
    ++t_tape_pause;
    int rc = rad_memset_async(dst, value, (int64_t)bytes, (RadStream)s);
    if (rc >= 0) rc = stream_drain(s);
    --t_tape_pause;
    if (own) rad_stream_destroy(own);
    const double sl = rad::slow_issue_ms();
    if (sl > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms >= sl) {
            const int k = g_memset_lines.fetch_add(1, std::memory_order_relaxed);
            if (k < 128)
                std::fprintf(stderr, "radiance: aql: a synchronous hipMemset of %zu bytes on card %d took %.2f ms (%s; RADIANCE_SLOW_ISSUE_MS, "
                                     "tp8 loop P31)%s\n", bytes, dev, ms,
                             g_memset_ownq ? "on a queue of its own, RADIANCE_AQL_MEMSET_OWNQ=1"
                                           : own ? "on a queue made for the call"
                                                 : "on the card's first queue = a rank's compute stream: its backlog waited for",
                             k == 127 ? " (the 128th: no more memset lines)" : "");
        }
    }
    return ret(rc < 0 ? hipErrorInvalidValue : hipSuccess);
}

hipError_t hipStreamSynchronize(hipStream_t st) {
    if (!st && !g_hip_streams_used.load(std::memory_order_relaxed)) return ret(hipSuccess);
    if (!ours(st)) return real().sync ? real().sync(st) : hipErrorNotSupported;
    return ret(rad_stream_sync((RadStream)st) < 0 ? hipErrorLaunchFailure : hipSuccess);
}

/* HIP events have no meaning on this backend's queues (events go through rad_event_*). Refused
 * instead of forwarded, since HIP would dereference the queue as one of its own streams. */
hipError_t hipEventRecord(hipEvent_t e, hipStream_t st) {
    if (!ours(st)) return real().ev_record ? real().ev_record(e, st) : hipErrorNotSupported;
    RAD_ERR("hipEventRecord on an engine stream: use rad_event_record");
    return ret(hipErrorNotSupported);
}

hipError_t hipStreamWaitEvent(hipStream_t st, hipEvent_t e, unsigned flags) {
    if (!ours(st)) return real().wait_ev ? real().wait_ev(st, e, flags) : hipErrorNotSupported;
    RAD_ERR("hipStreamWaitEvent on an engine stream: use rad_event_wait");
    return ret(hipErrorNotSupported);
}

hipError_t hipGetLastError(void) {
    if (t_ours) {
        const hipError_t e = t_err;
        t_ours = false;
        t_err = hipSuccess;
        /* Clear HIP's own slot: it holds an error from before this backend's call, which that
         * call superseded. */
        if (real().last) (void)real().last();
        return e;
    }
    return real().last ? real().last() : hipSuccess;
}

hipError_t hipPeekAtLastError(void) {
    if (t_ours) return t_err;
    return real().peek ? real().peek() : hipSuccess;
}


/* fn4 SDMA-AR (12.11.2026): for a kernel plugin whose launches a tape cannot replay (libr4d's copy-engine collectives
 * write SDMA packets from the host at launch). rad_tape_capturing: whether this thread's submissions are being recorded
 * now. rad_tape_refuse: marks the open tape unplayable with `why` -- the pass, which runs live as it records, then keeps
 * no tape and its key is issued in full every step (Ctx::record_pass) -- and returns whether one was open. The engine
 * binary exports them (ENABLE_EXPORTS); a plugin finds them with dlsym(RTLD_DEFAULT). */
int rad_tape_capturing(void) { return rad::aql::capturing() ? 1 : 0; }
int rad_tape_refuse(const char* why) {
    if (!rad::aql::capturing()) return 0;
    if (rad::aql::t_tape->bad.empty()) rad::aql::t_tape->bad = why && *why ? why : "a kernel plugin refused the tape";
    return 1;
}

/* qwen-amd CORUN-STRUCT form W2 (lever SDMA-WAITGAP, 02.12.2026): a stream wait that a kernel plugin's copy-engine list releases, with no
 * kernel resident while it waits (L15 stamps: while libr4d's k_sdma_wait spins on lane 1, lane 0's kernel-to-kernel gap is p50 11.6 us
 * vs 4.0; a longer nap in the spin or in the engine's POLL changed nothing -- GO-SW1 -- so the spinning kernel's mere residency costs).
 * The DMA lane's own form (rad_memcpy_list_async: the engine FENCEs `out` and the stream holds a barrier on it):
 *   rad_sdma_gate_open: a fresh signal at 1 and its value's address -- the plugin's copy-engine list writes 0 to its low half (an
 *     uncached FENCE) once the waited-for words are there;
 *   rad_sdma_gate_wait: `stream` (an engine stream) holds a barrier-AND on it, acquiring at system scope (the copies and the peers'
 *     engines wrote past this card's L2, which may hold the slot set's old bytes); the signal retires once that barrier has passed.
 * Returns RAD_OK / a RAD error; a gate that cannot be waited for is released (store 0) so nothing hangs on it. */
int rad_sdma_gate_open(void** gate, uint64_t* value_addr) {
    if (!gate || !value_addr) return RAD_E_INVAL;
    rad::Sig* g = rad::sig_get(false);
    if (!g) return RAD_E_DEVICE;
    hsa_signal_silent_store_relaxed(g->h, 1);
    *gate = g;
    *value_addr = rad::sig_value_addr(g);
    return RAD_OK;
}
int rad_sdma_gate_wait(void* stream, void* gate) {
    rad::Sig* g = static_cast<rad::Sig*>(gate);
    if (!g) return RAD_E_INVAL;
    rad::aql::Stream* s = rad::aql::ours(stream);
    if (!s) {
        hsa_signal_store_screlease(g->h, 0);
        rad::sig_retire(g);
        return RAD_E_INVAL;
    }
    uint64_t idx = 0;
    const int rc = rad::aql::barrier(s, g->h, hsa_signal_t{0}, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_NONE, &idx);
    if (rc == RAD_OK) g->waiters.emplace_back(s->id, idx);
    rad::sig_retire(g);
    return rc;
}

/* Qwen lane L2 lever KVX-T: the card's SDMA-AR busy word for libr4d (dlsym from the engine binary; HIP device = the backend's card) */
uint32_t* rad_kvx_busy_word(int device) { return rad::kvx_busy_word(device); }

}  // extern "C"

#else

#include <atomic>

#include "aql.h"

namespace rad {
namespace aql {
/* A build without the AQL backend hands out no ride. */
bool ride_reusable(void*) { return false; }
/* ... and issues no wait kernel (tp8 loop W1). */
WaitkCounts waitk_counts() { return WaitkCounts{}; }
/* The MODE is still answered the way the backend answers it -- the test value, else fn4 aql_waitk
 * (Qwen loop round 64) -- so a switch's POST reads back the same on a host build (tests/pp_switch_test.cpp);
 * nothing here waits, so the value only reports. */
static std::atomic<int> g_waitk_test{-1};
void waitk_set_for_test(int mode) {
    g_waitk_test.store(mode < 0 ? -1 : mode >= 2 ? 2 : mode, std::memory_order_relaxed);
}
int waitk_mode_now() {
    const int t = g_waitk_test.load(std::memory_order_relaxed);
    if (t >= 0) return t;
    const int sw = rad::fn4::aql_waitk();
    return sw <= 0 ? 0 : sw >= 2 ? 2 : 1;
}
}  // namespace aql
}  // namespace rad
/* Qwen lane L2 lever KVX-T: no AQL backend, no busy word (the lists run ungated) */
extern "C" uint32_t* rad_kvx_busy_word(int) { return nullptr; }

#endif /* RAD_HAVE_HIP */
